"""Reusable target-agnostic <= 1-2 ULP FP64 transcendental math ops via MLIR Python bindings.

Constructs pure upstream `arith` + `math.fma` + `math.sqrt` SSA sequences (zero target
intrinsics, zero libm calls) that vectorize cleanly across x86 AVX-512, x86 AVX2, ARM SVE,
and NVIDIA PTX (`sm_80`).

Prioritizes mathematical clarity, explicit IEEE-754 bit-layout provenance, and documented
domain/ULP contracts over code compression. Every operation order (especially Dekker
compensated FMA steps and Estrin/Horner groupings) is preserved explicitly so generated
FP64 results stay within <= 1-2 ULP of IEEE-754 libm / LibXC 7.0.0.

Shared across:
  - Region 2 vdW (`gen_vdw_payloads.py`): `vdw_q0_tile64` -> `cbrt_pos`, `log1p_f64`, `exp_expm1_f64`
  - Region 3 LibXC UKS (`gen_xc_payloads.py`): `xc_lda_c_pw_pol_tile64` -> `cbrt_pos`, `log1p_f64`;
    `xc_gga_x_optb86b_pol_tile64` -> `cbrt_pos`, `pow_m08_ge1`
  - Region 6 OT (`gen_ot_payloads.py`): `ot_p2m_b_row_tile64` -> `sinc_taylor_u2`, `cos_taylor_u2`
  - Region 7 PBE (`gen_pbe_payloads.py`): `xc_pbe_{lda,lsd}_d{0,1}_tile64` -> `cbrt_pos`, `log1p_f64`, `exp_expm1_f64`
  - Region 8 Core (`gen_core_payloads.py`): `core_ppl_aux_tile8` -> `exp_f64`
"""
from __future__ import annotations

from typing import Sequence, Tuple

import mlir.ir as ir
from mlir.dialects import arith, math as mlir_math

from mlir_ir import ConstPool, f64, i64

# ---------------------------------------------------------------------------
# IEEE-754 Binary64 Layout & Range-Reduction Constants (Provenance Documented)
# ---------------------------------------------------------------------------
F64_EXP_SHIFT = 52
F64_EXP_BIAS = 1023
F64_MANTISSA_MASK = 0x000FFFFFFFFFFFFF
F64_ONE_BITS = 0x3FF0000000000000           # 1.0  (exp = 1023, mant = 0)
F64_INT_TO_FP_MAGIC_BITS = 0x4330000000000000  # 2^52 (exact integer-to-f64 bit insertion)
F64_INT_TO_FP_MAGIC = float(1 << 52)        # 4503599627370496.0
F64_EXP_BIAS_PLUS_MAGIC = F64_INT_TO_FP_MAGIC + F64_EXP_BIAS  # 4503599627371519.0

# `log_pos` centering onto m in [sqrt(1/2), sqrt(2)):
#   sqrt(1/2) = 0.70710678118654752440... has IEEE-754 bits 0x3FE6A09E667F3BCD.
#   Adding LOG_SQRT2_OFFSET = 0x3FF0000000000000 - 0x3FE6A09E667F3BCD = 0x00095F619980C433
#   bumps the biased exponent by +1 whenever mantissa >= sqrt(2) - 1, mapping the
#   extracted mantissa + 0x3FE6A09E667F3BCD branchlessly into [sqrt(1/2), sqrt(2)).
LOG_SQRT_HALF_BITS = 0x3FE6A09E667F3BCD
LOG_SQRT2_OFFSET = F64_ONE_BITS - LOG_SQRT_HALF_BITS  # 0x00095F619980C433

# Cody-Waite split of ln(2) = LN2_HI + LN2_LO (exact to > 85 bits for range reduction):
LN2_HI = 6.93147180485539138e-01            # 0x3FE62E42FEFA0000 (low 20 bits zero)
LN2_LO = 7.44061711001239685e-11            # ln(2) - LN2_HI
INV_LN2 = 1.44269504088896339e+00           # 1 / ln(2)

# `exp_f64` IEEE-754 magic-number round-to-nearest-even:
#   Adding 1.5 * 2^52 (0x4338000000000000) rounds |z| <= 2^51 to the nearest even integer
#   with signed two's-complement k encoded directly in the low 52 bits — avoiding `roundeven`
#   and `fptosi` so the exact same IR lowers cleanly on x86, ARM SVE, and NVIDIA PTX.
EXP_ROUND_MAGIC_BITS = 0x4338000000000000
EXP_ROUND_MAGIC = 1.5 * F64_INT_TO_FP_MAGIC  # 6755399441055744.0

# Exact integer division by 3 and 5 for 11-bit exponents (0 <= eu <= 2047):
#   floor(eu * 21846 / 2^16) == eu // 3  since 21846 = ceil(2^16 / 3) and 2047 < 2^16
#   floor(e  * 13108 / 2^16) == e  // 5  since 13108 = ceil(2^16 / 5) and 2047 < 2^16
DIV3_RECIP_MUL = 21846
DIV5_RECIP_MUL = 13108
RECIP_DIV_SHIFT = 16

# Exact IEEE-754 exponent-rounding correction for LibXC's `pow(x, -0.8)`:
#   (double)0.8 - 4/5 = +4.440892098500626e-17, so
#   x^(-(double)0.8) = x^(-4/5) * (1 - ((double)0.8 - 4/5) * e * ln(2) + O(1e-32)).
#   POW_M08_EXP_CORR = ((double)0.8 - 4/5) * ln(2) = 3.07819175343062752e-17.
POW_M08_EXP_CORR = 3.07819175343062752e-17

# Chebyshev minimax coefficients for m^(1/3) on m in [1, 2) (max rel err ~3.6e-6 before Halley):
CBRT_POLY = (
    4.75146936240594231e-01,   # c0
    8.31743144241996801e-01,   # c1
    -4.60297726761411674e-01,  # c2
    1.96654797007998539e-01,   # c3
    -4.83183206797737838e-02,  # c4
    5.07295332502621932e-03,   # c5
)
# Compensated hi+lo split of 2^(r/3) for r in {0, 1, 2}:
CBRT_POW2_HI = (1.0, 1.25992104989487319e+00, 1.58740105196819958e+00)
CBRT_POW2_LO = (0.0, -2.58993337530050692e-17, -1.08690081941978230e-16)

# Minimax odd-power coefficients for log(m) = 2*s * (1 + s^2 * P(s^2)), s = (m-1)/(m+1),
# m in [sqrt(1/2), sqrt(2)) => |s| <= 3 - 2*sqrt(2) ~= 0.171573, s^2 <= 0.029437:
LOG_POLY = (
    3.33333333333333259e-01,  # ~ 1/3
    1.99999999999551148e-01,  # ~ 1/5
    1.42857143127516462e-01,  # ~ 1/7
    1.11111055182857757e-01,  # ~ 1/9
    9.09145090015862356e-02,  # ~ 1/11
    7.66560092188171838e-02,  # ~ 1/13
    7.31176284758713740e-02,  # minimax absorbed tail (~ 1/15 + ...)
)

# Degree-6 Chebyshev minimax coefficients for m^(-1/5) on m in [1, 2) (refined by 1 Dekker Halley step):
POW_M02_POLY = (
    1.48149490587367749e+00,   # c0
    -1.03806808941863871e+00,  # c1
    9.81887463829555274e-01,   # c2
    -6.18121297535013992e-01,  # c3
    2.40201171542580194e-01,   # c4
    -5.22703799745186451e-02,  # c5
    4.87571948838364834e-03,   # c6
)
# Compensated hi+lo split of 2^(-4*r/5) for r in {1, 2, 3, 4} (r=0 is exact 1.0 + 0.0):
POW_M08_REM_HI = (
    5.74349177498517549e-01,  # 2^(-4/5)
    3.29876977693223550e-01,  # 2^(-8/5)
    1.89464570813799749e-01,  # 2^(-12/5)
    1.08818820412015516e-01,  # 2^(-16/5)
)
POW_M08_REM_LO = (
    -4.56904269681701487e-17,
    1.50511220577214178e-17,
    1.16658480368445926e-17,
    1.80574340374735341e-18,
)


def _alternating_factorial_coeffs(n_terms: int, *, step_offset: int, start: float = 1.0) -> Tuple[float, ...]:
    """Generate exact alternating factorial series coefficients iteratively."""
    coeffs = [start]
    for k in range(1, n_terms):
        denom = float((2 * k + step_offset) * (2 * k + step_offset + 1))
        coeffs.append(-coeffs[-1] / denom)
    return tuple(coeffs)


# Exact Maclaurin coefficients in u^2 for sinc(u) = sin(u)/u = sum_{k=0}^{9} (-1)^k / (2k+1)! * u^{2k}
# Valid for |u| <= 0.5 (truncation error < 0.5^20 / 21! ~= 1.9e-26 << FP64 eps; matches CP2K qs_ot_sinc).
SINC_TAYLOR_COEFFS: Tuple[float, ...] = _alternating_factorial_coeffs(10, step_offset=0)

# Exact Maclaurin coefficients in u^2 for cos(u) = sum_{k=0}^{8} (-1)^k / (2k)! * u^{2k}
# Valid for |u| <= 0.5 (truncation error < 0.5^18 / 18! ~= 6.0e-22 << FP64 eps).
COS_TAYLOR_COEFFS: Tuple[float, ...] = _alternating_factorial_coeffs(9, step_offset=-1)

_CMPF = {
    "oeq": arith.CmpFPredicate.OEQ,
    "ogt": arith.CmpFPredicate.OGT,
    "oge": arith.CmpFPredicate.OGE,
    "olt": arith.CmpFPredicate.OLT,
    "ole": arith.CmpFPredicate.OLE,
    "one": arith.CmpFPredicate.ONE,
}
_CMPI = {
    "eq": arith.CmpIPredicate.eq,
    "ne": arith.CmpIPredicate.ne,
    "slt": arith.CmpIPredicate.slt,
    "sle": arith.CmpIPredicate.sle,
    "sgt": arith.CmpIPredicate.sgt,
    "sge": arith.CmpIPredicate.sge,
}


class ScalarMathBuilder:
    """Thin typed helper over upstream `arith` and `math` dialect ops."""

    def __init__(self, consts: ConstPool) -> None:
        self.consts = consts

    def fc(self, val: float) -> ir.Value: return self.consts.f64(val)
    def ic(self, val: int, ty: str = "i64") -> ir.Value: return self.consts.int(val, ty)
    def add(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.AddFOp(a, b).result
    def sub(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.SubFOp(a, b).result
    def mul(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.MulFOp(a, b).result
    def div(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.DivFOp(a, b).result
    def neg(self, a: ir.Value) -> ir.Value: return arith.NegFOp(a).result
    def sqrt(self, a: ir.Value) -> ir.Value: return mlir_math.SqrtOp(a).result
    def fma(self, a: ir.Value, b: ir.Value, c: ir.Value) -> ir.Value: return mlir_math.FmaOp(a, b, c).result
    def fms(self, a: ir.Value, b: ir.Value, c: ir.Value) -> ir.Value: return self.fma(a, b, self.neg(c))
    def fnma(self, a: ir.Value, b: ir.Value, c: ir.Value) -> ir.Value: return self.fma(self.neg(a), b, c)
    def cmpf(self, pred: str, a: ir.Value, b: ir.Value) -> ir.Value: return arith.CmpFOp(_CMPF[pred], a, b).result
    def cmpi(self, pred: str, a: ir.Value, b: ir.Value) -> ir.Value: return arith.CmpIOp(_CMPI[pred], a, b).result
    def addi(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.AddIOp(a, b).result
    def subi(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.SubIOp(a, b).result
    def muli(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.MulIOp(a, b).result
    def andi(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.AndIOp(a, b).result
    def ori(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.OrIOp(a, b).result
    def shli(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.ShLIOp(a, b).result
    def shrui(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.ShRUIOp(a, b).result
    def select(self, cond: ir.Value, t: ir.Value, f: ir.Value) -> ir.Value: return arith.SelectOp(cond, t, f).result
    def f64_to_i64(self, v: ir.Value) -> ir.Value: return arith.BitcastOp(i64(), v).result
    def i64_to_f64(self, v: ir.Value) -> ir.Value: return arith.BitcastOp(f64(), v).result

    def horner(self, x: ir.Value, coeffs: Sequence[float], *, fma: bool = False) -> ir.Value:
        """Evaluate sum_{k=0}^{n} coeffs[k] * x^k via Horner's scheme."""
        if not coeffs:
            raise ValueError("horner() requires at least one coefficient.")
        acc = self.fc(coeffs[-1])
        for c in reversed(coeffs[:-1]):
            acc = self.fma(x, acc, self.fc(c)) if fma else self.add(self.fc(c), self.mul(x, acc))
        return acc

    def sinc_taylor_u2(self, u2: ir.Value) -> ir.Value:
        """Evaluate sinc(u) = sin(u)/u for |u| <= 0.5 given u2 = u*u (< 1 ULP)."""
        return self.horner(u2, SINC_TAYLOR_COEFFS)

    def cos_taylor_u2(self, u2: ir.Value) -> ir.Value:
        """Evaluate cos(u) for |u| <= 0.5 given u2 = u*u (< 1 ULP)."""
        return self.horner(u2, COS_TAYLOR_COEFFS)

    # -------------------------------------------------------------------------
    # 1. cbrt_pos(x): <= 1 ULP for positive finite normal FP64 x
    #    Method: split x = m * 2^(eu - 1023) with m in [1, 2); evaluate deg-5
    #    Chebyshev initial guess y ~= m^(1/3); apply 1 Dekker-compensated Halley
    #    step (residual y^3 - m computed to double-double precision); reconstruct
    #    2^((eu - 1023)/3) via eu = 3*q + r (1023 = 3*341 => q + 682 = (q-341)+1023)
    #    and hi+lo scaling by 2^(r/3).
    # -------------------------------------------------------------------------
    def cbrt_pos(self, x: ir.Value) -> ir.Value:
        bits = self.f64_to_i64(x)
        eu = self.shrui(bits, self.ic(F64_EXP_SHIFT))
        m = self.i64_to_f64(
            self.ori(self.andi(bits, self.ic(F64_MANTISSA_MASK)), self.ic(F64_ONE_BITS))
        )

        # Estrin evaluation of deg-5 Chebyshev seed y ~= m^(1/3) on [1, 2)
        c0, c1, c2, c3, c4, c5 = (self.fc(c) for c in CBRT_POLY)
        m2 = self.mul(m, m)
        m4 = self.mul(m2, m2)
        p01 = self.fma(c1, m, c0)
        p23 = self.fma(c3, m, c2)
        p45 = self.fma(c5, m, c4)
        y = self.fma(m4, p45, self.fma(m2, p23, p01))

        # 1 Dekker-compensated Halley correction: corr = y * (y^3 - m) / (2*y^3 + m)
        y2 = self.mul(y, y)
        y2_lo = self.fms(y, y, y2)
        y3 = self.mul(y2, y)
        res_m = self.fma(y, y2_lo, self.fms(y2, y, m))
        corr = self.mul(y, self.div(res_m, self.fma(self.fc(2.0), y3, m)))

        # Exact eu = 3*q + r for 0 <= eu <= 2047; biased exponent of 2^(q - 341) is q + 682
        q = self.shrui(self.muli(eu, self.ic(DIV3_RECIP_MUL)), self.ic(RECIP_DIV_SHIFT))
        r = self.subi(eu, self.addi(self.shli(q, self.ic(1)), q))
        r0 = self.cmpi("eq", r, self.ic(0))
        r1 = self.cmpi("eq", r, self.ic(1))
        sr = self.select(
            r0, self.fc(CBRT_POW2_HI[0]),
            self.select(r1, self.fc(CBRT_POW2_HI[1]), self.fc(CBRT_POW2_HI[2])),
        )
        sr_lo = self.select(
            r0, self.fc(CBRT_POW2_LO[0]),
            self.select(r1, self.fc(CBRT_POW2_LO[1]), self.fc(CBRT_POW2_LO[2])),
        )
        p2 = self.i64_to_f64(self.shli(self.addi(q, self.ic(F64_EXP_BIAS - 341)), self.ic(F64_EXP_SHIFT)))

        # Compensated product (y - corr) * (sr + sr_lo) * 2^(q - 341)
        p_hi = self.mul(y, sr)
        p_lo = self.fms(y, sr, p_hi)
        scaled = self.add(p_hi, self.fma(y, sr_lo, self.fnma(corr, sr, p_lo)))
        return self.mul(scaled, p2)

    # -------------------------------------------------------------------------
    # 2. log_pos(u): <= 2 ULP for positive finite normal FP64 u
    #    Method: branchlessly reduce u = 2^e * m with m in [sqrt(1/2), sqrt(2));
    #    set s = (m - 1) / (m + 1), w = s^2, and evaluate
    #    log(u) = e * LN2_HI + (e * LN2_LO + 2*s + 2*s*w * P(w)).
    # -------------------------------------------------------------------------
    def log_pos(self, u: ir.Value) -> ir.Value:
        adj = self.addi(self.f64_to_i64(u), self.ic(LOG_SQRT2_OFFSET))
        ef = self.i64_to_f64(
            self.ori(self.shrui(adj, self.ic(F64_EXP_SHIFT)), self.ic(F64_INT_TO_FP_MAGIC_BITS))
        )
        ed = self.sub(ef, self.fc(F64_EXP_BIAS_PLUS_MAGIC))
        m = self.i64_to_f64(
            self.addi(self.andi(adj, self.ic(F64_MANTISSA_MASK)), self.ic(LOG_SQRT_HALF_BITS))
        )

        s = self.div(self.sub(m, self.fc(1.0)), self.add(m, self.fc(1.0)))
        w = self.mul(s, s)
        w2 = self.mul(w, w)
        w4 = self.mul(w2, w2)

        c0, c1, c2, c3, c4, c5, c6 = (self.fc(c) for c in LOG_POLY)
        q01 = self.fma(c1, w, c0)
        q23 = self.fma(c3, w, c2)
        q45 = self.fma(c5, w, c4)
        poly = self.fma(w4, self.fma(c6, w2, q45), self.fma(w2, q23, q01))

        s2 = self.add(s, s)
        lo = self.fma(ed, self.fc(LN2_LO), self.fma(self.mul(s2, w), poly, s2))
        return self.fma(ed, self.fc(LN2_HI), lo)

    # -------------------------------------------------------------------------
    # 2b. log1p_f64(u): <= 2.7 ULP for finite FP64 u > -1.0 (<= 1.8 ULP for |u| <= 0.4,
    #     exact 0.0 at u = 0, exact u as |u| -> 0; only +4 ops over `log_pos(1+u)`).
    #     Method: branchless range reduction of `x = 1 + u = 2^e * m` onto
    #     `m in [sqrt(1/2), sqrt(2))`. When `e == 0` (`u in [sqrt(1/2)-1, sqrt(2)-1)`),
    #     bypass `1 + u` cancellation completely using exact `s = u / (2 + u)`.
    #     When `e != 0` (`|ln(1+u)| >= ln(sqrt(2)) ~= 0.3466`), rounding `x = 1 + u`
    #     contributes at most `2^-53 / 0.3466 <= 1.44 ULP` (zero for `u < -0.5` by
    #     Sterbenz's Lemma), so `s = (m - 1) / (m + 1)` with the same deg-15 odd
    #     minimax polynomial and Cody-Waite `e * LN2_HI + (e * LN2_LO + ...)` keeps
    #     total error <= 2.7 ULP across all of (-1, DBL_MAX] with zero extra register
    #     pressure and zero extra divisions.
    # -------------------------------------------------------------------------
    def log1p_f64(self, u: ir.Value) -> ir.Value:
        one = self.fc(1.0)
        x = self.add(one, u)
        adj = self.addi(self.f64_to_i64(x), self.ic(LOG_SQRT2_OFFSET))
        e_biased = self.shrui(adj, self.ic(F64_EXP_SHIFT))
        ef = self.i64_to_f64(self.ori(e_biased, self.ic(F64_INT_TO_FP_MAGIC_BITS)))
        ed = self.sub(ef, self.fc(F64_EXP_BIAS_PLUS_MAGIC))
        m = self.i64_to_f64(
            self.addi(self.andi(adj, self.ic(F64_MANTISSA_MASK)), self.ic(LOG_SQRT_HALF_BITS))
        )

        is_e0 = self.cmpi("eq", e_biased, self.ic(F64_EXP_BIAS))
        num = self.select(is_e0, u, self.sub(m, one))
        den = self.select(is_e0, self.add(self.fc(2.0), u), self.add(m, one))
        s = self.div(num, den)

        w = self.mul(s, s)
        w2 = self.mul(w, w)
        w4 = self.mul(w2, w2)

        c0, c1, c2, c3, c4, c5, c6 = (self.fc(ci) for ci in LOG_POLY)
        q01 = self.fma(c1, w, c0)
        q23 = self.fma(c3, w, c2)
        q45 = self.fma(c5, w, c4)
        poly = self.fma(w4, self.fma(c6, w2, q45), self.fma(w2, q23, q01))

        s2 = self.add(s, s)
        lo = self.fma(ed, self.fc(LN2_LO), self.fma(self.mul(s2, w), poly, s2))
        return self.fma(ed, self.fc(LN2_HI), lo)

    # -------------------------------------------------------------------------
    # 3. exp_expm1_f64(x): simultaneous exp(x) (<= 1.0 ULP) & expm1(x) (<= 1.4 ULP)
    #    Returns `(exp_val, expm1_val, is_ok)` where
    #    `is_ok = (x <= -746.0) | (-708.0 <= x <= 708.0)`.
    #    - `exp_val`: <= 1.0 ULP on [-708, 708], exact 0.0 for x <= -746.
    #    - `expm1_val`: <= 1.4 ULP on [-708, 708], exact -1.0 for x <= -708,
    #      exact 0.0 at x = 0 and exact x for |x| -> 0.
    #    Method: Cody-Waite reduction x = k*ln(2) + r (|r| <= ln(2)/2) using
    #    1.5*2^52 magic rounding (portable across CPU & PTX), deg-13 Maclaurin
    #    polynomial split as FastTwoSum `poly_m1 + poly_m1_lo = r + tail`
    #    (|r| >= |tail| unconditionally on |r| <= 0.3466), IEEE-754 bit-packed
    #    `pw2 = 2^k`, and compensated reconstruction
    #    `expm1(x) = fma(pw2, poly_m1_lo, fma(pw2, poly_m1, pw2 - 1.0))`.
    # -------------------------------------------------------------------------
    def exp_expm1_f64(self, x: ir.Value) -> Tuple[ir.Value, ir.Value, ir.Value]:
        under = self.cmpf("ole", x, self.fc(-746.0))
        ge_lo = self.cmpf("oge", x, self.fc(-708.0))
        norm = self.andi(ge_lo, self.cmpf("ole", x, self.fc(708.0)))
        is_ok = self.ori(under, norm)

        xc = self.select(norm, x, self.fc(0.0))
        magic = self.fc(EXP_ROUND_MAGIC)
        z = self.fma(xc, self.fc(INV_LN2), magic)
        k = self.sub(z, magic)
        r = self.fnma(k, self.fc(LN2_LO), self.fnma(k, self.fc(LN2_HI), xc))

        # Degree-13 Maclaurin polynomial for exp(r) - 1 = r + tail on |r| <= 0.3466 (err < 2^-56)
        r2 = self.mul(r, r)
        r4 = self.mul(r2, r2)
        r8 = self.mul(r4, r4)
        p0_hi = self.fma(self.fc(1.0 / 6.0), r, self.fc(0.5))
        p1 = self.fma(
            r2,
            self.fma(self.fc(1.0 / 5040.0), r, self.fc(1.0 / 720.0)),
            self.fma(self.fc(1.0 / 120.0), r, self.fc(1.0 / 24.0)),
        )
        p2 = self.fma(
            r2,
            self.fma(self.fc(1.0 / 39916800.0), r, self.fc(1.0 / 3628800.0)),
            self.fma(self.fc(1.0 / 362880.0), r, self.fc(1.0 / 40320.0)),
        )
        p3 = self.fma(self.fc(1.0 / 6227020800.0), r, self.fc(1.0 / 479001600.0))
        tail = self.fma(r8, self.fma(r4, p3, p2), self.fma(r4, p1, self.mul(r2, p0_hi)))

        # FastTwoSum(r, tail) preserves full precision across k = +-1 boundary cancellation
        poly_m1 = self.add(r, tail)
        poly_m1_lo = self.add(self.sub(r, poly_m1), tail)

        # Low bits of z encode signed k relative to EXP_ROUND_MAGIC_BITS
        kp = self.subi(self.f64_to_i64(z), self.ic(EXP_ROUND_MAGIC_BITS - F64_EXP_BIAS))
        pw2 = self.i64_to_f64(self.shli(kp, self.ic(F64_EXP_SHIFT)))

        one = self.fc(1.0)
        e_val = self.select(under, self.fc(0.0), self.mul(self.add(one, poly_m1), pw2))
        em1_hi = self.fma(pw2, poly_m1, self.sub(pw2, one))
        em1_comp = self.fma(pw2, poly_m1_lo, em1_hi)
        em1_val = self.select(ge_lo, em1_comp, self.fc(-1.0))
        return e_val, em1_val, is_ok

    def exp_f64(self, x: ir.Value) -> Tuple[ir.Value, ir.Value]:
        """Evaluate exp(x) <= 1.0 ULP on [-708, 708], 0.0 for x <= -746 (unused expm1 DCE'd)."""
        e_val, _em1_val, is_ok = self.exp_expm1_f64(x)
        return e_val, is_ok

    def expm1_f64(self, x: ir.Value) -> Tuple[ir.Value, ir.Value]:
        """Evaluate expm1(x) <= 1.4 ULP for x <= 708 (exact -1.0 for x <= -708)."""
        _e_val, em1_val, _ = self.exp_expm1_f64(x)
        return em1_val, self.cmpf("ole", x, self.fc(708.0))

    # -------------------------------------------------------------------------
    # 4. pow_m08_ge1(x): <= 2 ULP vs `1.0 / pow(x, 0.8)` for x in [1.0, 1e30]
    #    Method: split x = m * 2^e (e >= 0, m in [1, 2)); evaluate deg-6 Chebyshev
    #    for y ~= m^(-1/5), refine with 1 Dekker-compensated Halley step on
    #    m*y^5 - 1 = 0, raise to 4th power (y1^4 ~= m^(-4/5)) in double-double,
    #    decompose e = 5*q + r for 2^(-4*e/5) = 2^(-4*q) * 2^(-4*r/5) (hi+lo),
    #    and apply exact ((double)0.8 - 4/5)*e*ln(2) correction.
    # -------------------------------------------------------------------------
    def pow_m08_ge1(self, x: ir.Value) -> ir.Value:
        bits = self.f64_to_i64(x)
        e = self.subi(self.shrui(bits, self.ic(F64_EXP_SHIFT)), self.ic(F64_EXP_BIAS))
        m = self.i64_to_f64(
            self.ori(self.andi(bits, self.ic(F64_MANTISSA_MASK)), self.ic(F64_ONE_BITS))
        )

        # Deg-6 Chebyshev seed y ~= m^(-1/5) on [1, 2)
        c0, c1, c2, c3, c4, c5, c6 = (self.fc(c) for c in POW_M02_POLY)
        m2 = self.mul(m, m)
        m4 = self.mul(m2, m2)
        p01 = self.fma(c1, m, c0)
        p23 = self.fma(c3, m, c2)
        p45 = self.fma(c5, m, c4)
        y = self.fma(m4, self.fma(c6, m2, p45), self.fma(m2, p23, p01))

        # Double-double residual res = m * y^5 - 1 and 1 Halley step: y1 = y - y * res / (5 + 3*res)
        y2_hi = self.mul(y, y)
        y2_lo = self.fms(y, y, y2_hi)
        y4_hi = self.mul(y2_hi, y2_hi)
        y4_lo = self.fma(self.add(y2_hi, y2_hi), y2_lo, self.fms(y2_hi, y2_hi, y4_hi))
        my_hi = self.mul(m, y)
        my_lo = self.fms(m, y, my_hi)
        ph = self.mul(y4_hi, my_hi)
        pl = self.fma(y4_hi, my_lo, self.fma(y4_lo, my_hi, self.fms(y4_hi, my_hi, ph)))
        res = self.add(self.sub(ph, self.fc(1.0)), pl)

        delta = self.mul(self.neg(y), self.div(res, self.fma(self.fc(3.0), res, self.fc(5.0))))
        y1 = self.add(y, delta)
        y1_lo = self.add(self.sub(y, y1), delta)

        # Double-double u = y1^4 ~= m^(-4/5)
        z_hi = self.mul(y1, y1)
        z_lo = self.fma(self.add(y1, y1), y1_lo, self.fms(y1, y1, z_hi))
        u_hi = self.mul(z_hi, z_hi)
        u_lo = self.fma(self.add(z_hi, z_hi), z_lo, self.fms(z_hi, z_hi, u_hi))

        # Exact e = 5*q + r for 0 <= e <= 2047; scale by 2^(-4*r/5) (hi+lo) and 2^(-4*q)
        q = self.shrui(self.muli(e, self.ic(DIV5_RECIP_MUL)), self.ic(RECIP_DIV_SHIFT))
        q4 = self.shli(q, self.ic(2))
        r = self.subi(e, self.addi(q4, q))

        conds = [self.cmpi("eq", r, self.ic(k)) for k in (1, 2, 3, 4)]
        sr_hi, sr_lo = self.fc(1.0), self.fc(0.0)
        for cond, v_hi, v_lo in zip(conds, POW_M08_REM_HI, POW_M08_REM_LO):
            sr_hi = self.select(cond, self.fc(v_hi), sr_hi)
            sr_lo = self.select(cond, self.fc(v_lo), sr_lo)

        s_hi = self.mul(u_hi, sr_hi)
        e_d = self.sub(
            self.i64_to_f64(self.ori(e, self.ic(F64_INT_TO_FP_MAGIC_BITS))),
            self.fc(F64_INT_TO_FP_MAGIC),
        )
        s_lo = self.fnma(
            self.mul(e_d, self.fc(POW_M08_EXP_CORR)),
            s_hi,
            self.fma(u_hi, sr_lo, self.fma(u_lo, sr_hi, self.fms(u_hi, sr_hi, s_hi))),
        )
        pow2 = self.i64_to_f64(self.shli(self.subi(self.ic(F64_EXP_BIAS), q4), self.ic(F64_EXP_SHIFT)))
        return self.mul(self.add(s_hi, s_lo), pow2)
