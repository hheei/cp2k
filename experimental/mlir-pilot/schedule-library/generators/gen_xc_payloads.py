#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K GPW XC GGA & LibXC UKS kernels (Region 3)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, Dict, List

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

import mlir.ir as ir
from mlir.dialects import arith, func, linalg, math as mlir_math, tensor

from mlir_ir import (
    CONTRACT, ConstPool, c_f64, c_index, emit_func, emit_generic_1d,
    emit_interleave_2ch, f64, i8, i32, index, noalias_attr, run_generator_cli,
    tensor_t, writable_attr, writable_noalias_attr,
)
from mlir_math_ops import ScalarMathBuilder
from registry import TILE


def _norm_sq3(x: ir.Value, y: ir.Value, z: ir.Value) -> ir.Value:
    return arith.AddFOp(
        arith.AddFOp(arith.MulFOp(x, x, fastmath=CONTRACT).result, arith.MulFOp(y, y, fastmath=CONTRACT).result, fastmath=CONTRACT).result,
        arith.MulFOp(z, z, fastmath=CONTRACT).result, fastmath=CONTRACT,
    ).result


def _emit_grad_norm_lsd_tile(name: str, want_tot: bool, want_drho_tot: bool) -> None:
    t, w = tensor_t(TILE), writable_attr()
    need_sum = want_tot or want_drho_tot
    n_out = 2 + int(want_tot) + (3 if want_drho_tot else 0)

    with emit_func(name, [t] * 6 + [(t, w)] * n_out, [t] * n_out, pattern="mem_producer_consumer") as (_, a):
        e = tensor.EmptyOp([TILE], f64()).result

        def _prod(*vals):
            vx, vy, vz, wx, wy, wz = vals[:6]
            out = [_norm_sq3(vx, vy, vz), _norm_sq3(wx, wy, wz)]
            if need_sum:
                sx, sy, sz = arith.AddFOp(vx, wx).result, arith.AddFOp(vy, wy).result, arith.AddFOp(vz, wz).result
                out.extend([_norm_sq3(sx, sy, sz), sx, sy, sz])
            return out

        p = emit_generic_1d(a[:6], [e] * (6 if need_sum else 2), _prod, role="mem_producer")
        c_ins: List[ir.Value] = [p[0], p[1]] + ([p[2]] if want_tot else []) + (p[3:6] if want_drho_tot else [])

        def _cons(*vals):
            res = [mlir_math.SqrtOp(vals[0]).result, mlir_math.SqrtOp(vals[1]).result]
            pos = 2
            if want_tot:
                res.append(mlir_math.SqrtOp(vals[pos]).result)
                pos += 1
            if want_drho_tot:
                res.extend(vals[pos : pos + 3])
            return res

        func.ReturnOp(emit_generic_1d(c_ins, a[6:], _cons, role="mem_consumer"))


def _emit_grad_norm_rks_tile(name: str, want_drho_tot: bool) -> None:
    t, w, n_out = tensor_t(TILE), writable_attr(), 4 if want_drho_tot else 1
    with emit_func(name, [t] * 3 + [(t, w)] * n_out, [t] * n_out, pattern="mem_producer_consumer") as (_, a):
        sq = emit_generic_1d(a[:3], [tensor.EmptyOp([TILE], f64()).result], lambda x, y, z, _o: _norm_sq3(x, y, z), role="mem_producer")[0]
        c_ins = [sq, *a[:3]] if want_drho_tot else [sq]
        func.ReturnOp(emit_generic_1d(
            c_ins, a[3:],
            lambda *v: ([mlir_math.SqrtOp(v[0]).result, v[1], v[2], v[3]] if want_drho_tot else [mlir_math.SqrtOp(v[0]).result]),
            role="mem_consumer",
        ))


def _emit_div_norm_tile(name: str, has_tot: bool) -> None:
    t, w, n = tensor_t(TILE), writable_attr(), 3 if has_tot else 2
    with emit_func(name, [t] * n + [f64()] + [(t, w)] * n, [t] * n, pattern="mem_producer_consumer") as (_, a):
        norms, cut, derivs = a[:n], a[n], a[n + 1 :]
        dens = emit_generic_1d(
            norms, [tensor.EmptyOp([TILE], f64()).result] * n,
            lambda *v: [arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, x, cut).result, x, cut).result for x in v[:n]],
            role="mem_producer",
        )
        func.ReturnOp(emit_generic_1d(
            dens, derivs,
            lambda *v: [arith.DivFOp(arith.NegFOp(d).result, m).result for m, d in zip(v[:n], v[n:])],
            role="mem_consumer",
        ))


def _emit_post_mul_pack_tile(name: str, has_tot: bool) -> None:
    t, tc, n_in = tensor_t(TILE), tensor_t(TILE, 2), 5 if has_tot else 4
    with emit_func(name, [t] * n_in + [(tc, writable_attr())], [tc], pattern="mem_producer_consumer") as (_, a):
        e, c0 = tensor.EmptyOp([TILE], f64()).result, c_index(0)

        def _prod(*v):
            if has_tot:
                vfa, vfb, vft, va, vb = v[:5]
                tt = arith.MulFOp(vft, arith.AddFOp(va, vb).result, fastmath=CONTRACT).result
                return [
                    arith.AddFOp(arith.MulFOp(vfa, va, fastmath=CONTRACT).result, tt, fastmath=CONTRACT).result,
                    arith.AddFOp(arith.MulFOp(vfb, vb, fastmath=CONTRACT).result, tt, fastmath=CONTRACT).result,
                ]
            return [arith.MulFOp(v[0], v[2], fastmath=CONTRACT).result, arith.MulFOp(v[1], v[3], fastmath=CONTRACT).result]

        re, im = emit_generic_1d(a[:n_in], [e, e], _prod, role="mem_producer")
        func.ReturnOp([emit_interleave_2ch(re, im, a[n_in], c0)])


def _emit_post_div_pack_chunk64(has_tot: bool) -> None:
    t, tc, w = tensor_t(TILE), tensor_t(TILE, 2), writable_attr()
    n, tag = (3, "full") if has_tot else (2, "spin")
    args = [t] * n + [f64(), t, t] + [(t, w)] * n + [(tc, w)]
    with emit_func(f"xc_post_div_pack_{tag}_chunk64", args, [t] * n + [tc]) as (_, a):
        norms, cut, dra, drb, derivs, tmp_c = a[:n], a[n], a[n + 1], a[n + 2], a[n + 3 : 2 * n + 3], a[2 * n + 3]
        fs = list(func.CallOp([t] * n, f"xc_div_norm_{tag}_tile64", [*norms, cut, *derivs]).results)
        (rc,) = func.CallOp([tc], f"xc_post_mul_pack_{tag}_tile64", [*fs, dra, drb, tmp_c]).results
        func.ReturnOp([*fs, rc])


def _emit_post_div_scale_rks_tile() -> None:
    t, w = tensor_t(TILE), writable_attr()
    with emit_func("xc_post_div_scale_rks_tile64", [t, t, f64(), (t, w), (t, w), (t, w)], [t, t, t], pattern="mem_producer_consumer") as (_, a):
        dt, nt, cut, dx, dy, dz = a
        ft = emit_generic_1d(
            [dt, nt], [tensor.EmptyOp([TILE], f64()).result],
            lambda vd, vn, _o: arith.DivFOp(arith.NegFOp(vd).result, arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, vn, cut).result, vn, cut).result).result,
            role="mem_producer",
        )[0]
        func.ReturnOp(emit_generic_1d(
            [ft], [dx, dy, dz],
            lambda f, vx, vy, vz: [arith.MulFOp(v, f, fastmath=CONTRACT).result for v in (vx, vy, vz)],
            role="mem_consumer",
        ))


def _emit_ig_mul_ortho_tile(accum: bool) -> None:
    t, t2, tc, tg = tensor_t(TILE), tensor_t(TILE * 2), tensor_t(TILE, 2), tensor_t(TILE * 3, elem=i32())
    na, wna = noalias_attr(), writable_noalias_attr()
    name = "xc_ig_mul_ortho_accum_tile64" if accum else "xc_ig_mul_ortho_over_tile64"

    with emit_func(name, [(tg, na), (t2, na), index(), f64(), i32(), (tc, wna)], [tc], pattern="mem_interleaved") as (_, a):
        g_hat, z_in, dir_off, b_dir, nyq, z_out = a
        zero, c0, c1, c2, c3 = c_f64(0.0), c_index(0), c_index(1), c_index(2), c_index(3)
        e = tensor.EmptyOp([TILE], f64()).result

        def _prod(_o0, _o1):
            i = linalg.IndexOp(0).result
            k = tensor.ExtractOp(g_hat, [arith.AddIOp(arith.MulIOp(i, c3).result, dir_off).result]).result
            g = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, k, nyq).result, zero, arith.MulFOp(b_dir, arith.SIToFPOp(f64(), k).result).result).result
            i2 = arith.MulIOp(i, c2).result
            zr, zi = tensor.ExtractOp(z_in, [i2]).result, tensor.ExtractOp(z_in, [arith.AddIOp(i2, c1).result]).result
            return [arith.MulFOp(arith.NegFOp(g).result, zi).result, arith.MulFOp(g, zr).result]

        re, im = emit_generic_1d([], [e, e], _prod, role="mem_producer")
        func.ReturnOp([emit_interleave_2ch(re, im, z_out, c0, accum=accum)])


def build_xc_gga_kernels() -> None:
    for name, wt, wd in (("xc_grad_norm_lsd_full_tile64", True, True), ("xc_grad_norm_lsd_vdw_tile64", False, True),
                         ("xc_grad_norm_lsd_pbe_tile64", True, False), ("xc_grad_norm_lsd_spin_tile64", False, False)):
        _emit_grad_norm_lsd_tile(name, wt, wd)
    _emit_grad_norm_rks_tile("xc_grad_norm_rks_vdw_tile64", True)
    _emit_grad_norm_rks_tile("xc_grad_norm_rks_tile64", False)
    _emit_div_norm_tile("xc_div_norm_spin_tile64", False)
    _emit_div_norm_tile("xc_div_norm_full_tile64", True)
    _emit_post_mul_pack_tile("xc_post_mul_pack_spin_tile64", False)
    _emit_post_mul_pack_tile("xc_post_mul_pack_full_tile64", True)
    _emit_post_div_pack_chunk64(False)
    _emit_post_div_pack_chunk64(True)
    _emit_post_div_scale_rks_tile()
    _emit_ig_mul_ortho_tile(False)
    _emit_ig_mul_ortho_tile(True)


def _emit_xc_lda_c_pw_pol_tile() -> None:
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    with emit_func("xc_lda_c_pw_pol_tile64", [(t, na)] * 2 + [(t, wna)] * 3, [t] * 3, pattern="mem_producer_consumer") as (entry, a):
        b = ScalarMathBuilder(ConstPool(entry))
        pi = 3.141592653589793238462643383279502884197
        c_t3, c_t6, c_t8 = 1.442249570307408382321638310780109588392, math.cbrt(1.0 / pi), 1.587401051968199474751705639272308260391 ** 2
        c_t9, c_t20_t8 = c_t6 * c_t8, (c_t3 * c_t6) * c_t8
        c_t73, c_t134 = 1.0 / (2.0 * 1.259921049894873164767210607278228350570 - 2.0), 1.0 / 1.709921
        a0, a1, a2 = 0.031091, 0.015545, 0.016887
        al0, al1, al2 = 0.21370, 0.20548, 0.11125
        b10, b11, b12 = 7.5957, 14.1189, 10.357
        b20, b21, b22 = 3.5876, 6.1977, 3.6231
        b30, b31, b32 = 1.6382, 3.3662, 0.88026
        b40, b41, b42 = 0.49294, 0.62517, 0.49671

        def _body(ra, rb, _oz, _ova, _ovb):
            t10 = b.add(ra, rb)
            t12 = b.div(b.fc(1.0), b.cbrt_pos(t10))
            t13, t22 = b.mul(b.fc(c_t9), t12), b.mul(b.fc(c_t20_t8), t12)
            t23 = b.sqrt(t22)
            t35 = b.mul(b.fc(0.25), t22)
            t38 = b.mul(t35, t35)
            t13_q, t23_h, t31_e = b.mul(b.fc(0.25), t13), b.mul(b.fc(0.5), t23), b.mul(b.fc(0.125), b.mul(t22, t23))

            def pw_ch(aa, al, b1, b2, b3, b4):
                ti = b.fma(b.fc(al * c_t3), t13_q, b.fc(1.0))
                t4_term = b.mul(b.fc(b4), t38)
                td = b.fma(b.fc(b1), t23_h, b.fma(b.fc(b2 * c_t3), t13_q, b.fma(b.fc(b3), t31_e, t4_term)))
                tu = b.add(b.fc(1.0), b.div(b.fc(0.5 / aa), td))
                return ti, t4_term, td, tu, b.log_pos(tu)

            t16, t39, t40, t44, t45 = pw_ch(a0, al0, b10, b20, b30, b40)
            t46 = b.mul(b.fc(a0), b.mul(t16, t45))
            t47 = b.add(t46, t46)
            t80, t97, t98, t102, t103 = pw_ch(a1, al1, b11, b21, b31, b41)
            t110, t127, t128, t132, t133 = pw_ch(a2, al2, b12, b22, b32, b42)
            t135 = b.mul(t133, b.fc(c_t134))

            t48 = b.sub(ra, rb)
            t49 = b.mul(t48, t48)
            t51 = b.mul(t10, t10)
            t53 = b.div(b.fc(1.0), b.mul(t51, t51))
            t54 = b.mul(b.mul(t49, t49), t53)
            t55 = b.div(b.fc(1.0), t10)
            t56 = b.mul(t48, t55)
            t57, t64 = b.add(b.fc(1.0), t56), b.sub(b.fc(1.0), t56)
            t61, t66 = b.cbrt_pos(t57), b.cbrt_pos(t64)
            t74 = b.mul(b.sub(b.fma(t61, t57, b.mul(t66, t64)), b.fc(2.0)), b.fc(c_t73))

            t138 = b.fnma(b.fc(2.0 * a1), b.mul(t80, t103), b.fnma(b.fc(2.0 * a2), b.mul(t110, t135), t47))
            t139 = b.mul(t74, t138)
            t143 = b.mul(t110, t135)
            tzk0 = b.add(b.sub(b.mul(t54, t139), t47), b.mul(b.fc(2.0 * a2), b.mul(t74, t143)))

            t160 = b.mul(b.fc(c_t9), b.mul(t12, t55))
            t157, t160_12, t160_0625, t55_2_3 = b.div(b.fc(1.0), t23), b.mul(b.fc(1.0 / 12.0), t160), b.mul(b.fc(0.0625), t160), b.mul(b.fc(2.0 / 3.0), t55)

            def pw_dterm(b1, b2, b3, t4_term):
                return b.neg(b.fma(b.fc(b1 * c_t3), b.mul(t157, t160_12), b.fma(b.fc(b2 * c_t3), t160_12, b.fma(b.fc(b3 * c_t3), b.mul(t23, t160_0625), b.mul(t4_term, t55_2_3)))))

            t153 = b.mul(b.fc(a0 * al0 * c_t3), b.mul(t160, b.mul(t45, b.fc(1.0 / 6.0))))
            t176 = b.mul(b.div(t16, b.mul(t40, t40)), b.div(pw_dterm(b10, b20, b30, t39), t44))
            t208_224 = b.mul(b.div(t80, b.mul(t98, t98)), b.div(pw_dterm(b11, b21, b31, t97), t102))
            t234_251 = b.mul(t110, b.mul(b.mul(b.div(b.fc(1.0), b.mul(t128, t128)), pw_dterm(b12, b22, b32, t127)), b.div(b.fc(c_t134), t132)))

            t253_1 = b.fma(b.fc(a1 * al1 * c_t3), b.mul(t160, b.mul(t103, b.fc(1.0 / 6.0))), b.sub(t208_224, b.add(t153, t176)))
            t265_base = b.mul(b.fc(a2 * al2 * c_t3), b.mul(t160, b.mul(t135, b.fc(1.0 / 6.0))))
            t255 = b.mul(t54, b.mul(t74, b.add(b.add(t253_1, t265_base), t234_251)))
            t265, t270 = b.mul(t74, t265_base), b.mul(t74, t234_251)

            t180 = b.mul(b.fc(4.0), b.mul(b.mul(b.mul(t49, t48), t53), t139))
            t185 = b.mul(b.fc(4.0), b.mul(b.mul(t54, t55), t139))
            t187 = b.mul(t48, b.mul(t55, t55))
            df_dz = b.mul(b.mul(b.fc(4.0 / 3.0), b.sub(t61, t66)), b.fc(c_t73))
            t197, t282 = b.mul(df_dz, b.sub(t55, t187)), b.mul(df_dz, b.sub(b.neg(t55), t187))
            common = b.sub(b.add(b.sub(b.add(t153, t176), t185), t255), b.add(t265, t270))
            tvrho0 = b.fma(t10, b.add(b.add(common, t180), b.add(b.mul(t54, b.mul(t197, t138)), b.mul(b.fc(2.0 * a2), b.mul(t197, t143)))), tzk0)
            tvrho1 = b.fma(t10, b.add(b.sub(common, t180), b.add(b.mul(t54, b.mul(t282, t138)), b.mul(b.fc(2.0 * a2), b.mul(t282, t143)))), tzk0)
            return [tzk0, tvrho0, tvrho1]

        func.ReturnOp(emit_generic_1d(a[:2], a[2:], _body, role="mem_consumer"))


def _emit_xc_gga_x_optb86b_pol_tile() -> None:
    t, ti8 = tensor_t(TILE), tensor_t(TILE, elem=i8())
    na, wna = noalias_attr(), writable_noalias_attr()
    args = [(t, na)] * 4 + [(t, wna)] * 5 + [(ti8, wna)]

    with emit_func("xc_gga_x_optb86b_pol_tile64", args, [t] * 5 + [ti8], pattern="mem_producer_consumer") as (entry, a):
        b = ScalarMathBuilder(ConstPool(entry))
        beta = 0.1234567901234567901234567901234567901235 * (0.1282782438530421943003109254455883701296 ** 2)
        cx = -0.375 * (1.442249570307408382321638310780109588392 / 1.464591887561523263020142527263790391739) * 2.0 * 1.259921049894873164767210607278228350570
        cx_beta = cx * beta

        def _body(ra, rb, saa, sbb, *_outs):
            def spin_ch(r, s):
                c = b.cbrt_pos(r)
                r43 = b.mul(r, c)
                inv_r43 = b.div(b.fc(1.0), r43)
                u_raw = b.mul(b.mul(b.fc(beta), s), b.mul(inv_r43, inv_r43))
                u_ok = b.cmpf("olt", u_raw, b.fc(1e16))
                u = b.select(u_ok, u_raw, b.fc(0.0))
                x = b.add(b.fc(1.0), u)
                w = b.pow_m08_ge1(x)
                uw, inv_x = b.mul(u, w), b.div(b.fc(1.0), x)
                e = b.mul(b.mul(b.fc(cx), r43), b.add(b.fc(1.0), uw))
                fp = b.mul(b.mul(w, b.fma(b.fc(0.2), u, b.fc(1.0))), inv_x)
                vr = b.mul(b.mul(b.fc(cx), c), b.mul(b.fc(4.0 / 3.0), b.fma(uw, b.mul(b.fms(b.fc(0.6), u, b.fc(1.0)), inv_x), b.fc(1.0))))
                return e, vr, b.mul(b.mul(b.fc(cx_beta), inv_r43), fp), u_ok

            ea, vra, vsa, oka = spin_ch(ra, saa)
            eb, vrb, vsb, okb = spin_ch(rb, sbb)
            return [b.div(b.add(ea, eb), b.add(ra, rb)), vra, vrb, vsa, vsb, b.select(b.andi(oka, okb), b.ic(0, "i8"), b.ic(1, "i8"))]

        func.ReturnOp(emit_generic_1d(a[:4], a[4:], _body, role="mem_consumer"))


def build_xc_libxc_kernels() -> None:
    _emit_xc_lda_c_pw_pol_tile()
    _emit_xc_gga_x_optb86b_pol_tile()


BUILDERS: Dict[str, Callable[[], None]] = {"xc_gga_kernels": build_xc_gga_kernels, "xc_libxc_kernels": build_xc_libxc_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K XC GGA & LibXC MLIR payloads", BUILDERS)
