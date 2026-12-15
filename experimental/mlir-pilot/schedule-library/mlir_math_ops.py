"""Reusable target-agnostic <= 1-2 ULP FP64 transcendental math ops via MLIR Python bindings.

Constructs upstream `arith` + `math.fma` + `math.sqrt` IR ops (zero textual IR,
zero target intrinsics, zero libm calls) shared across vdW (`vdw_q0_tile64`) and
LibXC UKS (`xc_lda_c_pw_pol_tile64`, `xc_gga_x_optb86b_pol_tile64`).
"""
from __future__ import annotations

from typing import Tuple

import mlir.ir as ir
from mlir.dialects import arith, math as mlir_math

from mlir_ir import ConstPool, f64, i64

_CMPF = {
    "oeq": arith.CmpFPredicate.OEQ, "ogt": arith.CmpFPredicate.OGT, "oge": arith.CmpFPredicate.OGE,
    "olt": arith.CmpFPredicate.OLT, "ole": arith.CmpFPredicate.OLE, "one": arith.CmpFPredicate.ONE,
}
_CMPI = {
    "eq": arith.CmpIPredicate.eq, "ne": arith.CmpIPredicate.ne, "slt": arith.CmpIPredicate.slt,
    "sle": arith.CmpIPredicate.sle, "sgt": arith.CmpIPredicate.sgt, "sge": arith.CmpIPredicate.sge,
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
    def cmpf(self, p: str, a: ir.Value, b: ir.Value) -> ir.Value: return arith.CmpFOp(_CMPF[p], a, b).result
    def cmpi(self, p: str, a: ir.Value, b: ir.Value) -> ir.Value: return arith.CmpIOp(_CMPI[p], a, b).result
    def addi(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.AddIOp(a, b).result
    def subi(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.SubIOp(a, b).result
    def muli(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.MulIOp(a, b).result
    def andi(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.AndIOp(a, b).result
    def ori(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.OrIOp(a, b).result
    def shli(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.ShLIOp(a, b).result
    def shrui(self, a: ir.Value, b: ir.Value) -> ir.Value: return arith.ShRUIOp(a, b).result
    def select(self, c: ir.Value, t: ir.Value, f: ir.Value) -> ir.Value: return arith.SelectOp(c, t, f).result
    def f64_to_i64(self, v: ir.Value) -> ir.Value: return arith.BitcastOp(i64(), v).result
    def i64_to_f64(self, v: ir.Value) -> ir.Value: return arith.BitcastOp(f64(), v).result

    def cbrt_pos(self, x: ir.Value) -> ir.Value:
        """<= 1 ULP cbrt(x) for positive finite normal FP64 x."""
        bits = self.f64_to_i64(x)
        eu = self.shrui(bits, self.ic(52))
        m = self.i64_to_f64(self.ori(self.andi(bits, self.ic(0x000FFFFFFFFFFFFF)), self.ic(0x3FF0000000000000)))
        m2 = self.mul(m, m)
        m4 = self.mul(m2, m2)
        p01 = self.fma(self.fc(8.31743144241996801e-01), m, self.fc(4.75146936240594231e-01))
        p23 = self.fma(self.fc(1.96654797007998539e-01), m, self.fc(-4.60297726761411674e-01))
        p45 = self.fma(self.fc(5.07295332502621932e-03), m, self.fc(-4.83183206797737838e-02))
        y = self.fma(m4, p45, self.fma(m2, p23, p01))

        y2 = self.mul(y, y)
        y2_lo = self.fms(y, y, y2)
        res_m = self.fma(y, y2_lo, self.fms(y2, y, m))
        corr = self.mul(y, self.div(res_m, self.fma(self.fc(2.0), self.mul(y2, y), m)))

        # Exact eu = 3*q + r for 0 <= eu <= 2047 (1023 = 3 * 341)
        q = self.shrui(self.muli(eu, self.ic(21846)), self.ic(16))
        r = self.subi(eu, self.addi(self.shli(q, self.ic(1)), q))
        r0, r1 = self.cmpi("eq", r, self.ic(0)), self.cmpi("eq", r, self.ic(1))
        sr = self.select(r0, self.fc(1.0), self.select(r1, self.fc(1.25992104989487319e+00), self.fc(1.58740105196819958e+00)))
        sr_lo = self.select(r0, self.fc(0.0), self.select(r1, self.fc(-2.58993337530050692e-17), self.fc(-1.08690081941978230e-16)))
        p2 = self.i64_to_f64(self.shli(self.addi(q, self.ic(682)), self.ic(52)))
        p_hi = self.mul(y, sr)
        scaled = self.add(p_hi, self.fma(y, sr_lo, self.fnma(corr, sr, self.fms(y, sr, p_hi))))
        return self.mul(scaled, p2)

    def log_pos(self, u: ir.Value) -> ir.Value:
        """<= 2 ULP log(u) for positive finite normal FP64 u."""
        adj = self.addi(self.f64_to_i64(u), self.ic(0x00095F619980C433))
        ed = self.sub(self.i64_to_f64(self.ori(self.shrui(adj, self.ic(52)), self.ic(0x4330000000000000))), self.fc(4503599627371519.0))
        m = self.i64_to_f64(self.addi(self.andi(adj, self.ic(0x000FFFFFFFFFFFFF)), self.ic(0x3FE6A09E667F3BCD)))
        s = self.div(self.sub(m, self.fc(1.0)), self.add(m, self.fc(1.0)))
        w = self.mul(s, s)
        w2 = self.mul(w, w)
        w4 = self.mul(w2, w2)
        q01 = self.fma(self.fc(1.99999999999551148e-01), w, self.fc(3.33333333333333259e-01))
        q23 = self.fma(self.fc(1.11111055182857757e-01), w, self.fc(1.42857143127516462e-01))
        q45 = self.fma(self.fc(7.66560092188171838e-02), w, self.fc(9.09145090015862356e-02))
        poly = self.fma(w4, self.fma(self.fc(7.31176284758713740e-02), w2, q45), self.fma(w2, q23, q01))
        s2 = self.add(s, s)
        lo = self.fma(ed, self.fc(7.44061711001239685e-11), self.fma(self.mul(s2, w), poly, s2))
        return self.fma(ed, self.fc(6.93147180485539138e-01), lo)

    def exp_f64(self, x: ir.Value) -> Tuple[ir.Value, ir.Value]:
        """<= 1 ULP exp(x) on [-708, 708] and exact 0.0 for x <= -746; returns (val, is_ok)."""
        under = self.cmpf("ole", x, self.fc(-746.0))
        norm = self.andi(self.cmpf("oge", x, self.fc(-708.0)), self.cmpf("ole", x, self.fc(708.0)))
        xc = self.select(norm, x, self.fc(0.0))
        magic = self.fc(6755399441055744.0)  # 1.5 * 2^52 (0x4338000000000000)
        z = self.fma(xc, self.fc(1.44269504088896339e+00), magic)
        k = self.sub(z, magic)
        r = self.fnma(k, self.fc(7.44061711001239685e-11), self.fnma(k, self.fc(6.93147180485539138e-01), xc))
        r2 = self.mul(r, r)
        r4 = self.mul(r2, r2)
        r8 = self.mul(r4, r4)
        p0 = self.fma(r2, self.fma(self.fc(1.0 / 6.0), r, self.fc(0.5)), r)
        p1 = self.fma(r2, self.fma(self.fc(1.0 / 5040.0), r, self.fc(1.0 / 720.0)), self.fma(self.fc(1.0 / 120.0), r, self.fc(1.0 / 24.0)))
        p2 = self.fma(r2, self.fma(self.fc(1.0 / 39916800.0), r, self.fc(1.0 / 3628800.0)), self.fma(self.fc(1.0 / 362880.0), r, self.fc(1.0 / 40320.0)))
        p3 = self.fma(self.fc(1.0 / 6227020800.0), r, self.fc(1.0 / 479001600.0))
        poly = self.add(self.fc(1.0), self.fma(r8, self.fma(r4, p3, p2), self.fma(r4, p1, p0)))
        pw2 = self.i64_to_f64(self.shli(self.subi(self.f64_to_i64(z), self.ic(0x4338000000000000 - 1023)), self.ic(52)))
        return self.select(under, self.fc(0.0), self.mul(poly, pw2)), self.ori(under, norm)

    def pow_m08_ge1(self, x: ir.Value) -> ir.Value:
        """<= 2 ULP x^(-4/5) for x >= 1.0 up to x = 1e30."""
        bits = self.f64_to_i64(x)
        e = self.subi(self.shrui(bits, self.ic(52)), self.ic(1023))
        m = self.i64_to_f64(self.ori(self.andi(bits, self.ic(0x000FFFFFFFFFFFFF)), self.ic(0x3FF0000000000000)))
        m2 = self.mul(m, m)
        m4 = self.mul(m2, m2)
        p01 = self.fma(self.fc(-1.03806808941863871e+00), m, self.fc(1.48149490587367749e+00))
        p23 = self.fma(self.fc(-6.18121297535013992e-01), m, self.fc(9.81887463829555274e-01))
        p45 = self.fma(self.fc(-5.22703799745186451e-02), m, self.fc(2.40201171542580194e-01))
        y = self.fma(m4, self.fma(self.fc(4.87571948838364834e-03), m2, p45), self.fma(m2, p23, p01))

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

        z_hi = self.mul(y1, y1)
        z_lo = self.fma(self.add(y1, y1), y1_lo, self.fms(y1, y1, z_hi))
        u_hi = self.mul(z_hi, z_hi)
        u_lo = self.fma(self.add(z_hi, z_hi), z_lo, self.fms(z_hi, z_hi, u_hi))

        # Exact e = 5*q + r for 0 <= e <= 2047
        q = self.shrui(self.muli(e, self.ic(13108)), self.ic(16))
        q4 = self.shli(q, self.ic(2))
        r = self.subi(e, self.addi(q4, q))
        conds = [self.cmpi("eq", r, self.ic(k)) for k in (1, 2, 3, 4)]
        sr_hi, sr_lo = self.fc(1.0), self.fc(0.0)
        for c, vh, vl in zip(
            conds,
            (5.74349177498517549e-01, 3.29876977693223550e-01, 1.89464570813799749e-01, 1.08818820412015516e-01),
            (-4.56904269681701487e-17, 1.50511220577214178e-17, 1.16658480368445926e-17, 1.80574340374735341e-18),
        ):
            sr_hi = self.select(c, self.fc(vh), sr_hi)
            sr_lo = self.select(c, self.fc(vl), sr_lo)

        s_hi = self.mul(u_hi, sr_hi)
        e_d = self.sub(self.i64_to_f64(self.ori(e, self.ic(0x4330000000000000))), self.fc(4503599627370496.0))
        s_lo = self.fnma(
            self.mul(e_d, self.fc(3.07819175343062752e-17)),
            s_hi,
            self.fma(u_hi, sr_lo, self.fma(u_lo, sr_hi, self.fms(u_hi, sr_hi, s_hi))),
        )
        pow2 = self.i64_to_f64(self.shli(self.subi(self.ic(1023), q4), self.ic(52)))
        return self.mul(self.add(s_hi, s_lo), pow2)
