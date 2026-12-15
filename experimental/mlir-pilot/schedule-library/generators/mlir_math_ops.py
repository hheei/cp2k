#!/usr/bin/env python3
"""Reusable target-agnostic <= 1-2 ULP FP64 transcendental math ops for MLIR payloads.

Generates pure MLIR `arith` + `math.fma` + `math.sqrt` IR sequences (zero target
intrinsics, zero libm calls) that vectorize cleanly across all 4 Schedule Library
targets (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu` sm_80 PTX) with zero
custom C++ compiler passes.

Reused across:
  - Region 2 / non-local vdW (`gen_vdw_payloads.py`: `vdw_q0_tile64` -> cbrt, log, exp)
  - Region 3 / GPW XC LibXC (`gen_xc_payloads.py`: `xc_lda_c_pw_pol_tile64` -> cbrt, log;
    `xc_gga_x_optb86b_pol_tile64` -> cbrt, pow_m08)

Replaces ~2,110 LOC of duplicated handwritten AVX-512 + AVX2 C intrinsics across
`src/qs_dispersion_nonloc_kernels.c` and `src/xc/xc_libxc_kernels.c`.
"""
from __future__ import annotations

from typing import Dict, List, Tuple


class ScalarMathBuilder:
    """Minimal SSA IR emitter for `linalg.generic` scalar bodies with constant deduplication."""

    def __init__(self, indent: str = "      ", header_indent: str = "    ") -> None:
        self.indent = indent
        self.header_indent = header_indent
        self.header: List[str] = []
        self.lines: List[str] = []
        self._id = 0
        self._consts: Dict[Tuple[str, object], str] = {}

    def _tmp(self, prefix: str = "v") -> str:
        self._id += 1
        return f"%{prefix}{self._id}"

    def fc(self, val: float) -> str:
        fval = float(val)
        key = ("f64", fval)
        if key not in self._consts:
            v = self._tmp("fc")
            self.header.append(f"{self.header_indent}{v} = arith.constant {fval:.17e} : f64")
            self._consts[key] = v
        return self._consts[key]

    def ic(self, val: int, ty: str = "i64") -> str:
        ival = int(val)
        key = (ty, ival)
        if key not in self._consts:
            v = self._tmp("ic")
            self.header.append(f"{self.header_indent}{v} = arith.constant {ival} : {ty}")
            self._consts[key] = v
        return self._consts[key]

    def op(self, expr: str, prefix: str = "v") -> str:
        v = self._tmp(prefix)
        self.lines.append(f"{self.indent}{v} = {expr}")
        return v

    # Basic FP64 / bitwise ops
    def add(self, a: str, b: str) -> str: return self.op(f"arith.addf {a}, {b} : f64")
    def sub(self, a: str, b: str) -> str: return self.op(f"arith.subf {a}, {b} : f64")
    def mul(self, a: str, b: str) -> str: return self.op(f"arith.mulf {a}, {b} : f64")
    def div(self, a: str, b: str) -> str: return self.op(f"arith.divf {a}, {b} : f64")
    def neg(self, a: str) -> str: return self.op(f"arith.negf {a} : f64")
    def sqrt(self, a: str) -> str: return self.op(f"math.sqrt {a} : f64")
    def fma(self, a: str, b: str, c: str) -> str: return self.op(f"math.fma {a}, {b}, {c} : f64")
    def fms(self, a: str, b: str, c: str) -> str: return self.fma(a, b, self.neg(c))
    def fnma(self, a: str, b: str, c: str) -> str: return self.fma(self.neg(a), b, c)
    def cmpf(self, pred: str, a: str, b: str) -> str: return self.op(f"arith.cmpf {pred}, {a}, {b} : f64", "c")
    def cmpi(self, pred: str, a: str, b: str, ty: str = "i64") -> str: return self.op(f"arith.cmpi {pred}, {a}, {b} : {ty}", "c")
    def andi(self, a: str, b: str, ty: str = "i1") -> str: return self.op(f"arith.andi {a}, {b} : {ty}", "m")
    def ori(self, a: str, b: str, ty: str = "i1") -> str: return self.op(f"arith.ori {a}, {b} : {ty}", "m")
    def select(self, cond: str, tval: str, fval: str, ty: str = "f64") -> str:
        return self.op(f"arith.select {cond}, {tval}, {fval} : {ty}", "s")

    # -------------------------------------------------------------------------
    # 1. cbrt_pos(x): <= 1 ULP for positive finite normal FP64 x
    #    deg-5 Chebyshev on [1, 2) + 1 Dekker-compensated residual Halley step
    #    + hi+lo 2^(r/3) scaling.
    # -------------------------------------------------------------------------
    def cbrt_pos(self, x: str) -> str:
        bits = self.op(f"arith.bitcast {x} : f64 to i64", "cb")
        eu = self.op(f"arith.shrui {bits}, {self.ic(52)} : i64", "cb")
        ma = self.op(f"arith.andi {bits}, {self.ic(0x000FFFFFFFFFFFFF)} : i64", "cb")
        mb = self.op(f"arith.ori {ma}, {self.ic(0x3FF0000000000000)} : i64", "cb")
        m = self.op(f"arith.bitcast {mb} : i64 to f64", "cb")

        m2 = self.mul(m, m)
        m4 = self.mul(m2, m2)
        p01 = self.fma(self.fc(8.31743144241996801e-01), m, self.fc(4.75146936240594231e-01))
        p23 = self.fma(self.fc(1.96654797007998539e-01), m, self.fc(-4.60297726761411674e-01))
        p45 = self.fma(self.fc(5.07295332502621932e-03), m, self.fc(-4.83183206797737838e-02))
        y = self.fma(m4, p45, self.fma(m2, p23, p01))

        y2 = self.mul(y, y)
        y2_lo = self.fms(y, y, y2)
        y3 = self.mul(y2, y)
        res_m = self.fma(y, y2_lo, self.fms(y2, y, m))
        den = self.fma(self.fc(2.0), y3, m)
        corr = self.mul(y, self.div(res_m, den))

        # Exact eu = 3*q + r for 0 <= eu <= 2047 (1023 = 3 * 341)
        qm = self.op(f"arith.muli {eu}, {self.ic(21846)} : i64", "cb")
        q = self.op(f"arith.shrui {qm}, {self.ic(16)} : i64", "cb")
        q2 = self.op(f"arith.shli {q}, {self.ic(1)} : i64", "cb")
        q3 = self.op(f"arith.addi {q2}, {q} : i64", "cb")
        r = self.op(f"arith.subi {eu}, {q3} : i64", "cb")

        r0 = self.cmpi("eq", r, self.ic(0))
        r1 = self.cmpi("eq", r, self.ic(1))
        sr = self.select(r0, self.fc(1.0),
                         self.select(r1, self.fc(1.25992104989487319e+00), self.fc(1.58740105196819958e+00)))
        sr_lo = self.select(r0, self.fc(0.0),
                            self.select(r1, self.fc(-2.58993337530050692e-17), self.fc(-1.08690081941978230e-16)))

        qp = self.op(f"arith.addi {q}, {self.ic(682)} : i64", "cb")
        p2b = self.op(f"arith.shli {qp}, {self.ic(52)} : i64", "cb")
        p2 = self.op(f"arith.bitcast {p2b} : i64 to f64", "cb")

        p_hi = self.mul(y, sr)
        p_lo = self.fms(y, sr, p_hi)
        scaled = self.add(p_hi, self.fma(y, sr_lo, self.fnma(corr, sr, p_lo)))
        return self.mul(scaled, p2)

    # -------------------------------------------------------------------------
    # 2. log_pos(u): <= 2 ULP for positive finite normal FP64 u
    #    Branchless [sqrt(0.5), sqrt(2)] reduction + deg-6 Chebyshev in s^2.
    # -------------------------------------------------------------------------
    def log_pos(self, u: str) -> str:
        bits = self.op(f"arith.bitcast {u} : f64 to i64", "lg")
        adj = self.op(f"arith.addi {bits}, {self.ic(0x00095F619980C433)} : i64", "lg")
        ea = self.op(f"arith.shrui {adj}, {self.ic(52)} : i64", "lg")
        eb = self.op(f"arith.ori {ea}, {self.ic(0x4330000000000000)} : i64", "lg")
        ef = self.op(f"arith.bitcast {eb} : i64 to f64", "lg")
        ed = self.sub(ef, self.fc(4503599627371519.0))

        ma = self.op(f"arith.andi {adj}, {self.ic(0x000FFFFFFFFFFFFF)} : i64", "lg")
        mb = self.op(f"arith.addi {ma}, {self.ic(0x3FE6A09E667F3BCD)} : i64", "lg")
        m = self.op(f"arith.bitcast {mb} : i64 to f64", "lg")

        s = self.div(self.sub(m, self.fc(1.0)), self.add(m, self.fc(1.0)))
        w = self.mul(s, s)
        w2 = self.mul(w, w)
        w4 = self.mul(w2, w2)
        q01 = self.fma(self.fc(1.99999999999551148e-01), w, self.fc(3.33333333333333259e-01))
        q23 = self.fma(self.fc(1.11111055182857757e-01), w, self.fc(1.42857143127516462e-01))
        q45 = self.fma(self.fc(7.66560092188171838e-02), w, self.fc(9.09145090015862356e-02))
        q456 = self.fma(self.fc(7.31176284758713740e-02), w2, q45)
        poly = self.fma(w4, q456, self.fma(w2, q23, q01))

        s2 = self.add(s, s)
        lo = self.fma(ed, self.fc(7.44061711001239685e-11), self.fma(self.mul(s2, w), poly, s2))
        return self.fma(ed, self.fc(6.93147180485539138e-01), lo)

    # -------------------------------------------------------------------------
    # 3. exp_f64(x): <= 1 ULP for x in [-708, 708] and exact 0.0 for x <= -746.
    #    Returns (val, is_ok) where is_ok = (x <= -746) | (-708 <= x <= 708).
    #    Uses IEEE-754 magic-number rounding (1.5 * 2^52) so zero target-specific
    #    round/fptosi ops are needed (cleanly lowers on CPU AND NVIDIA PTX).
    # -------------------------------------------------------------------------
    def exp_f64(self, x: str) -> Tuple[str, str]:
        under = self.cmpf("ole", x, self.fc(-746.0))
        ge_lo = self.cmpf("oge", x, self.fc(-708.0))
        le_hi = self.cmpf("ole", x, self.fc(708.0))
        norm = self.andi(ge_lo, le_hi)
        is_ok = self.ori(under, norm)

        xc = self.select(norm, x, self.fc(0.0))
        # Magic-number round-to-nearest-even: k = roundeven(xc / ln2), exact for |k| <= 1022
        magic = self.fc(6755399441055744.0)  # 1.5 * 2^52 (0x4338000000000000)
        z = self.fma(xc, self.fc(1.44269504088896339e+00), magic)
        k = self.sub(z, magic)
        r = self.fnma(k, self.fc(7.44061711001239685e-11),
                      self.fnma(k, self.fc(6.93147180485539138e-01), xc))

        r2 = self.mul(r, r)
        r4 = self.mul(r2, r2)
        r8 = self.mul(r4, r4)
        p0 = self.fma(r2, self.fma(self.fc(1.0 / 6.0), r, self.fc(0.5)), r)
        p1 = self.fma(r2, self.fma(self.fc(1.0 / 5040.0), r, self.fc(1.0 / 720.0)),
                      self.fma(self.fc(1.0 / 120.0), r, self.fc(1.0 / 24.0)))
        p2 = self.fma(r2, self.fma(self.fc(1.0 / 39916800.0), r, self.fc(1.0 / 3628800.0)),
                      self.fma(self.fc(1.0 / 362880.0), r, self.fc(1.0 / 40320.0)))
        p3 = self.fma(self.fc(1.0 / 6227020800.0), r, self.fc(1.0 / 479001600.0))
        poly = self.add(self.fc(1.0), self.fma(r8, self.fma(r4, p3, p2), self.fma(r4, p1, p0)))

        # Low bits of z encode signed k in two's complement relative to 0x4338000000000000
        zb = self.op(f"arith.bitcast {z} : f64 to i64", "ex")
        kp = self.op(f"arith.subi {zb}, {self.ic(0x4338000000000000 - 1023)} : i64", "ex")
        pw2b = self.op(f"arith.shli {kp}, {self.ic(52)} : i64", "ex")
        pw2 = self.op(f"arith.bitcast {pw2b} : i64 to f64", "ex")
        val = self.select(under, self.fc(0.0), self.mul(poly, pw2))
        return val, is_ok

    # -------------------------------------------------------------------------
    # 4. pow_m08_ge1(x): x^(-4/5) for x >= 1.0, <= 2 ULP vs 1.0 / pow(x, 0.8)
    #    deg-6 Chebyshev for m^(-1/5) on [1, 2) + 1 Dekker Halley step + y^4
    #    + hi+lo 2^(-4*r/5) + exact (double)(4/5) - 4/5 correction up to 1e30.
    # -------------------------------------------------------------------------
    def pow_m08_ge1(self, x: str) -> str:
        bits = self.op(f"arith.bitcast {x} : f64 to i64", "p5")
        eu = self.op(f"arith.shrui {bits}, {self.ic(52)} : i64", "p5")
        e = self.op(f"arith.subi {eu}, {self.ic(1023)} : i64", "p5")
        ma = self.op(f"arith.andi {bits}, {self.ic(0x000FFFFFFFFFFFFF)} : i64", "p5")
        mb = self.op(f"arith.ori {ma}, {self.ic(0x3FF0000000000000)} : i64", "p5")
        m = self.op(f"arith.bitcast {mb} : i64 to f64", "p5")

        m2 = self.mul(m, m)
        m4 = self.mul(m2, m2)
        p01 = self.fma(self.fc(-1.03806808941863871e+00), m, self.fc(1.48149490587367749e+00))
        p23 = self.fma(self.fc(-6.18121297535013992e-01), m, self.fc(9.81887463829555274e-01))
        p45 = self.fma(self.fc(-5.22703799745186451e-02), m, self.fc(2.40201171542580194e-01))
        p456 = self.fma(self.fc(4.87571948838364834e-03), m2, p45)
        y = self.fma(m4, p456, self.fma(m2, p23, p01))

        y2_hi = self.mul(y, y)
        y2_lo = self.fms(y, y, y2_hi)
        y4_hi = self.mul(y2_hi, y2_hi)
        y4_lo = self.fma(self.add(y2_hi, y2_hi), y2_lo, self.fms(y2_hi, y2_hi, y4_hi))
        my_hi = self.mul(m, y)
        my_lo = self.fms(m, y, my_hi)
        ph = self.mul(y4_hi, my_hi)
        pl = self.fma(y4_hi, my_lo, self.fma(y4_lo, my_hi, self.fms(y4_hi, my_hi, ph)))
        res = self.add(self.sub(ph, self.fc(1.0)), pl)

        den = self.fma(self.fc(3.0), res, self.fc(5.0))
        delta = self.mul(self.neg(y), self.div(res, den))
        y1 = self.add(y, delta)
        y1_lo = self.add(self.sub(y, y1), delta)

        z_hi = self.mul(y1, y1)
        z_lo = self.fma(self.add(y1, y1), y1_lo, self.fms(y1, y1, z_hi))
        u_hi = self.mul(z_hi, z_hi)
        u_lo = self.fma(self.add(z_hi, z_hi), z_lo, self.fms(z_hi, z_hi, u_hi))

        # Exact e = 5*q + r for 0 <= e <= 2047
        qm = self.op(f"arith.muli {e}, {self.ic(13108)} : i64", "p5")
        q = self.op(f"arith.shrui {qm}, {self.ic(16)} : i64", "p5")
        q4 = self.op(f"arith.shli {q}, {self.ic(2)} : i64", "p5")
        q5 = self.op(f"arith.addi {q4}, {q} : i64", "p5")
        r = self.op(f"arith.subi {e}, {q5} : i64", "p5")

        r1 = self.cmpi("eq", r, self.ic(1))
        r2 = self.cmpi("eq", r, self.ic(2))
        r3 = self.cmpi("eq", r, self.ic(3))
        r4 = self.cmpi("eq", r, self.ic(4))
        sr_hi = self.fc(1.0)
        for cond, val in (
            (r1, 5.74349177498517549e-01),
            (r2, 3.29876977693223550e-01),
            (r3, 1.89464570813799749e-01),
            (r4, 1.08818820412015516e-01),
        ):
            sr_hi = self.select(cond, self.fc(val), sr_hi)
        sr_lo = self.fc(0.0)
        for cond, val in (
            (r1, -4.56904269681701487e-17),
            (r2, 1.50511220577214178e-17),
            (r3, 1.16658480368445926e-17),
            (r4, 1.80574340374735341e-18),
        ):
            sr_lo = self.select(cond, self.fc(val), sr_lo)

        s_hi = self.mul(u_hi, sr_hi)
        eb_o = self.op(f"arith.ori {e}, {self.ic(0x4330000000000000)} : i64", "p5")
        ef = self.op(f"arith.bitcast {eb_o} : i64 to f64", "p5")
        e_d = self.sub(ef, self.fc(4503599627370496.0))
        s_lo = self.fnma(
            self.mul(e_d, self.fc(3.07819175343062752e-17)),
            s_hi,
            self.fma(u_hi, sr_lo, self.fma(u_lo, sr_hi, self.fms(u_hi, sr_hi, s_hi))),
        )
        eb_i = self.op(f"arith.subi {self.ic(1023)}, {q4} : i64", "p5")
        eb_s = self.op(f"arith.shli {eb_i}, {self.ic(52)} : i64", "p5")
        pow2 = self.op(f"arith.bitcast {eb_s} : i64 to f64", "p5")
        return self.mul(self.add(s_hi, s_lo), pow2)
