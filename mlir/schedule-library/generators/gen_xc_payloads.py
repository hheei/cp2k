#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K GPW XC GGA & LibXC UKS kernels."""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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
from schedules import TargetSpec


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


def _emit_xc_vdw_rks_fxc_tile() -> None:
    """RKS/total XC-vdW fused flux factor: out = dt / max(nt, cut) (positive sign for -iG)."""
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    with emit_func("xc_vdw_rks_fxc_tile64", [(t, na), (t, na), f64(), (t, wna)], [t], pattern="mem_producer_consumer") as (_, a):
        dt, nt, cut, out = a
        den = emit_generic_1d(
            [nt], [tensor.EmptyOp([TILE], f64()).result],
            lambda vn, _o: arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, vn, cut).result, vn, cut).result,
            role="mem_producer",
        )[0]
        func.ReturnOp(emit_generic_1d(
            [dt, den], [out],
            lambda vd, vm, _o: arith.DivFOp(vd, vm).result,
            role="mem_consumer",
        ))


def _emit_xc_vdw_uks_flux_tile() -> None:
    """UKS XC-vdW fused spin flux: dra *= da/max(na,cut), drb *= db/max(nb,cut) (positive sign for -iG)."""
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    args = [(t, na)] * 4 + [f64()] + [(t, wna)] * 6
    with emit_func("xc_vdw_uks_flux_tile64", args, [t] * 6, pattern="mem_producer_consumer") as (_, a):
        da, na_v, db, nb_v, cut = a[:5]
        e = tensor.EmptyOp([TILE], f64()).result
        fa, fb = emit_generic_1d(
            [da, na_v, db, nb_v], [e, e],
            lambda vda, vna, vdb, vnb, _o0, _o1: [
                arith.DivFOp(vda, arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, vna, cut).result, vna, cut).result).result,
                arith.DivFOp(vdb, arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, vnb, cut).result, vnb, cut).result).result,
            ],
            role="mem_producer",
        )
        func.ReturnOp(emit_generic_1d(
            [fa, fb], a[5:],
            lambda vfa, vfb, ax, ay, az, bx, by, bz: [
                arith.MulFOp(ax, vfa, fastmath=CONTRACT).result,
                arith.MulFOp(ay, vfa, fastmath=CONTRACT).result,
                arith.MulFOp(az, vfa, fastmath=CONTRACT).result,
                arith.MulFOp(bx, vfb, fastmath=CONTRACT).result,
                arith.MulFOp(by, vfb, fastmath=CONTRACT).result,
                arith.MulFOp(bz, vfb, fastmath=CONTRACT).result,
            ],
            role="mem_consumer",
        ))


def _emit_xc_vdw_fma_plane_tile() -> None:
    """Fused plane flux combine: out = hpot * drho + flux."""
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    with emit_func("xc_vdw_fma_plane_tile64", [(t, na), (t, na), (t, na), (t, wna)], [t], pattern="mem_producer_consumer") as (_, a):
        hpot, drho, flux, out = a
        prod = emit_generic_1d(
            [hpot, drho], [tensor.EmptyOp([TILE], f64()).result],
            lambda vh, vd, _o: arith.MulFOp(vh, vd, fastmath=CONTRACT).result,
            role="mem_producer",
        )[0]
        func.ReturnOp(emit_generic_1d(
            [prod, flux], [out],
            lambda vp, vf, _o: arith.AddFOp(vp, vf, fastmath=CONTRACT).result,
            role="mem_consumer",
        ))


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
    _emit_xc_vdw_rks_fxc_tile()
    _emit_xc_vdw_uks_flux_tile()
    _emit_xc_vdw_fma_plane_tile()


# ---------------------------------------------------------------------------
# Authoritative Single-Source PW92 & optB86b MLIR Expression Builders
# Shared by `gen_xc_payloads.py` (LibXC PW92/optB86b/fused) and `gen_pbe_payloads.py`.
# ---------------------------------------------------------------------------
PI = 3.141592653589793238462643383279502884197
C_RS = math.cbrt(3.0 / (4.0 * PI))
CBRT2 = math.cbrt(2.0)
F_DENOM_INV = 1.0 / (2.0 * CBRT2 - 2.0)

# Perdew-Wang 92 LDA correlation parameters: (A, alpha_1, beta_1, beta_2, beta_3, beta_4)
PW92_0 = (0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)   # unpolarized ec0
PW92_1 = (0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)  # polarized ec1
PW92_A = (0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)  # spin stiffness alpha_c
PW92_INV_FZ20_LIBXC = 1.0 / 1.709921                            # LibXC 7.0.0 Table I rounded f''(0)
PW92_INV_FZ20_EXACT = (9.0 / 8.0) / F_DENOM_INV                 # Exact 9/(8*(2^(1/3)-1)) for CP2K PBE

# LibXC 7.0.0 optB86b-vdW exchange constants
OPTB86B_BETA = 0.1234567901234567901234567901234567901235 * (0.1282782438530421943003109254455883701296 ** 2)
OPTB86B_CX = (
    -0.375
    * (1.442249570307408382321638310780109588392 / 1.464591887561523263020142527263790391739)
    * 2.0
    * 1.259921049894873164767210607278228350570
)
OPTB86B_CX_BETA = OPTB86B_CX * OPTB86B_BETA


@dataclass(frozen=True)
class RsTerms:
    rs: ir.Value
    rs_half: ir.Value
    inv_rsh: Optional[ir.Value]
    rs_32: ir.Value
    rs_sq: ir.Value


@dataclass(frozen=True)
class Pw92SpinTerms:
    r: ir.Value
    inv_r: ir.Value
    rs: Optional[ir.Value]
    op_chi: ir.Value
    om_chi: ir.Value
    ra13: ir.Value
    rb13: ir.Value
    a2: ir.Value
    b2: ir.Value
    d_ab: Optional[ir.Value]
    inv_3ab: Optional[ir.Value]
    ec: ir.Value
    dec_drs: Optional[ir.Value]
    dec_dchi: Optional[ir.Value]


def compute_rs_terms(b: ScalarMathBuilder, inv_r13: ir.Value, *, need_deriv: bool = True) -> RsTerms:
    rs = b.mul(b.fc(C_RS), inv_r13)
    rs_half = b.sqrt(rs)
    inv_rsh = b.div(b.fc(1.0), rs_half) if need_deriv else None
    rs_32 = b.mul(rs_half, rs)
    rs_sq = b.mul(rs, rs)
    return RsTerms(rs=rs, rs_half=rs_half, inv_rsh=inv_rsh, rs_32=rs_32, rs_sq=rs_sq)


def pw92_channel(
    b: ScalarMathBuilder,
    rs_t: RsTerms,
    params: Tuple[float, float, float, float, float, float],
    sign: float,
    *,
    need_deriv: bool = True,
) -> Tuple[ir.Value, Optional[ir.Value]]:
    """Compute PW92 g(rs) = sign * 2*A*(1 + a1*rs)*ln(1 + 1/(2*A*Q(rs))) and optional dg/drs."""
    a_i, a1_i, b1_i, b2_i, b3_i, b4_i = params
    one = b.fc(1.0)
    gp = b.fma(
        b.fc(b4_i),
        rs_t.rs_sq,
        b.fma(b.fc(b3_i), rs_t.rs_32, b.fma(b.fc(b2_i), rs_t.rs, b.mul(b.fc(b1_i), rs_t.rs_half))),
    )
    inv_gp = b.div(one, gp)
    u_pw = b.mul(b.fc(0.5 / a_i), inv_gp)
    lg = b.log1p_f64(u_pw)
    t_lin = b.fma(b.fc(a1_i), rs_t.rs, one)
    val = b.mul(b.mul(b.fc(sign * 2.0 * a_i), t_lin), lg)
    if not need_deriv:
        return val, None

    assert rs_t.inv_rsh is not None
    dgp = b.fma(
        b.fc(2.0 * b4_i),
        rs_t.rs,
        b.fma(b.fc(1.5 * b3_i), rs_t.rs_half, b.fma(b.fc(0.5 * b1_i), rs_t.inv_rsh, b.fc(b2_i))),
    )
    term_q = b.div(b.mul(b.mul(t_lin, b.mul(inv_gp, inv_gp)), dgp), b.add(one, u_pw))
    term_l = b.mul(b.fc(2.0 * a_i * a1_i), lg)
    dval_drs = b.sub(term_l, term_q) if sign > 0.0 else b.sub(term_q, term_l)
    return val, dval_drs


def pw92_unpol_exc_vxc(b: ScalarMathBuilder, rho: ir.Value) -> Tuple[ir.Value, ir.Value]:
    """Cancellation-free unpolarized PW92 correlation energy per particle and potential."""
    r13 = b.cbrt_pos(rho)
    inv_r13 = b.div(b.fc(1.0), r13)
    rs_t = compute_rs_terms(b, inv_r13, need_deriv=True)
    ec0, dec0_drs = pw92_channel(b, rs_t, PW92_0, -1.0, need_deriv=True)
    assert dec0_drs is not None
    vrho = b.fma(b.mul(b.fc(-1.0 / 3.0), rs_t.rs), dec0_drs, ec0)
    return ec0, vrho


def pw92_pol_channels(
    b: ScalarMathBuilder, ra: ir.Value, rb: ir.Value, *, need_deriv: bool = True
) -> List[ir.Value]:
    """Stage-1 polarized PW92 channels: [r13, ec0, (dec0_drs), ec1, (dec1_drs), alc, (dalc_drs)]."""
    r = b.add(ra, rb)
    r13 = b.cbrt_pos(r)
    inv_r13 = b.div(b.fc(1.0), r13)
    rs_t = compute_rs_terms(b, inv_r13, need_deriv=need_deriv)
    ec0, dec0_drs = pw92_channel(b, rs_t, PW92_0, -1.0, need_deriv=need_deriv)
    ec1, dec1_drs = pw92_channel(b, rs_t, PW92_1, -1.0, need_deriv=need_deriv)
    alc, dalc_drs = pw92_channel(b, rs_t, PW92_A, 1.0, need_deriv=need_deriv)
    if not need_deriv:
        return [r13, ec0, ec1, alc]
    assert dec0_drs is not None and dec1_drs is not None and dalc_drs is not None
    return [r13, ec0, dec0_drs, ec1, dec1_drs, alc, dalc_drs]


def pw92_pol_spin_interp(
    b: ScalarMathBuilder,
    ra: ir.Value,
    rb: ir.Value,
    r13: ir.Value,
    ec0: ir.Value,
    ec1: ir.Value,
    alc: ir.Value,
    *,
    inv_fz20: float,
    dec0_drs: Optional[ir.Value] = None,
    dec1_drs: Optional[ir.Value] = None,
    dalc_drs: Optional[ir.Value] = None,
    need_deriv: bool = True,
    need_inv_3ab: bool = False,
) -> Pw92SpinTerms:
    """Cancellation-free PW92 spin interpolation (shared by LibXC PW92, fused optB86b+PW92, and PBE LSD)."""
    one = b.fc(1.0)
    r = b.add(ra, rb)
    inv_r = b.div(one, r)
    inv_r13 = b.div(one, r13)
    chi = b.mul(b.sub(ra, rb), inv_r)
    op_chi = b.mul(b.mul(b.fc(2.0), ra), inv_r)
    om_chi = b.mul(b.mul(b.fc(2.0), rb), inv_r)
    ra13 = b.cbrt_pos(ra)
    rb13 = b.cbrt_pos(rb)
    ca = b.mul(b.fc(CBRT2), b.mul(ra13, inv_r13))
    cb = b.mul(b.fc(CBRT2), b.mul(rb13, inv_r13))
    a2, b2, ab = b.mul(ca, ca), b.mul(cb, cb), b.mul(ca, cb)
    d1 = b.add(b.add(a2, ab), b2)
    d2 = b.mul(b.add(b.add(a2, ca), one), b.add(b.add(b2, cb), one))
    d12 = b.mul(d1, d2)
    if need_inv_3ab:
        three_ab = b.mul(b.fc(3.0), ab)
        inv_all = b.div(one, b.mul(d12, three_ab))
        inv_d1d2 = b.mul(three_ab, inv_all)
        inv_3ab: Optional[ir.Value] = b.mul(d12, inv_all)
    else:
        inv_d1d2 = b.div(one, d12)
        inv_3ab = None
    chi2 = b.mul(chi, chi)
    chi4 = b.mul(chi2, chi2)
    f_mid = b.fma(ab, b.add(b.add(ab, b.add(ca, cb)), one), b.add(a2, b2))
    f_spin = b.mul(b.mul(b.fc(2.0 * F_DENOM_INV), chi2), b.mul(f_mid, inv_d1d2))
    om_chi4 = b.mul(b.mul(op_chi, om_chi), b.add(one, chi2))
    diff_ec = b.sub(ec1, ec0)
    ec = b.fma(
        b.mul(diff_ec, f_spin),
        chi4,
        b.fma(b.mul(b.mul(alc, f_spin), b.fc(inv_fz20)), om_chi4, ec0),
    )
    if not need_deriv:
        return Pw92SpinTerms(
            r=r, inv_r=inv_r, rs=None, op_chi=op_chi, om_chi=om_chi,
            ra13=ra13, rb13=rb13, a2=a2, b2=b2, d_ab=None, inv_3ab=inv_3ab,
            ec=ec, dec_drs=None, dec_dchi=None,
        )

    assert dec0_drs is not None and dec1_drs is not None and dalc_drs is not None
    rs = b.mul(b.fc(C_RS), inv_r13)
    chi3 = b.mul(chi2, chi)
    d_ab = b.mul(b.mul(b.fc(2.0), chi), b.mul(d2, inv_d1d2))
    df_dchi = b.mul(d_ab, b.fc((4.0 / 3.0) * F_DENOM_INV))
    dec_drs = b.fma(
        b.mul(b.sub(dec1_drs, dec0_drs), f_spin),
        chi4,
        b.fma(b.mul(b.mul(dalc_drs, f_spin), b.fc(inv_fz20)), om_chi4, dec0_drs),
    )
    dec_dchi = b.fma(
        diff_ec,
        b.fma(df_dchi, chi4, b.mul(b.fc(4.0), b.mul(f_spin, chi3))),
        b.mul(
            b.mul(alc, b.fc(inv_fz20)),
            b.fnma(b.fc(4.0), b.mul(f_spin, chi3), b.mul(df_dchi, om_chi4)),
        ),
    )
    return Pw92SpinTerms(
        r=r, inv_r=inv_r, rs=rs, op_chi=op_chi, om_chi=om_chi,
        ra13=ra13, rb13=rb13, a2=a2, b2=b2, d_ab=d_ab, inv_3ab=inv_3ab,
        ec=ec, dec_drs=dec_drs, dec_dchi=dec_dchi,
    )


def pw92_pol_potentials(b: ScalarMathBuilder, sp: Pw92SpinTerms) -> Tuple[ir.Value, ir.Value]:
    """Compute (vrho_a, vrho_b) from Pw92SpinTerms."""
    assert sp.rs is not None and sp.dec_drs is not None and sp.dec_dchi is not None
    v_common = b.fma(b.mul(b.fc(-1.0 / 3.0), sp.rs), sp.dec_drs, sp.ec)
    return b.fma(sp.dec_dchi, sp.om_chi, v_common), b.fnma(sp.dec_dchi, sp.op_chi, v_common)


def optb86b_exchange_channel(
    b: ScalarMathBuilder,
    r: ir.Value,
    c: ir.Value,
    sig: ir.Value,
    *,
    per_particle: bool = False,
    vsigma_scale: float = 1.0,
) -> Tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Single spin-channel optB86b-vdW exchange (returns e_x [density or per-particle], vrho, vsigma, u_ok)."""
    one = b.fc(1.0)
    r43 = b.mul(r, c)
    inv_r43 = b.div(one, r43)
    u_raw = b.mul(b.mul(b.fc(OPTB86B_BETA), sig), b.mul(inv_r43, inv_r43))
    u_ok = b.cmpf("olt", u_raw, b.fc(1e16))
    u = b.select(u_ok, u_raw, b.fc(0.0))
    x = b.add(one, u)
    w = b.pow_m08_ge1(x)
    uw, inv_x = b.mul(u, w), b.div(one, x)
    ex = b.mul(b.mul(b.fc(OPTB86B_CX), c if per_particle else r43), b.add(one, uw))
    fp = b.mul(b.mul(w, b.fma(b.fc(0.2), u, one)), inv_x)
    vrho = b.mul(b.mul(b.fc(OPTB86B_CX), c), b.mul(b.fc(4.0 / 3.0), b.fma(uw, b.mul(b.fms(b.fc(0.6), u, one), inv_x), one)))
    vsigma = b.mul(b.mul(b.fc(vsigma_scale * OPTB86B_CX_BETA), inv_r43), fp)
    return ex, vrho, vsigma, u_ok


def optb86b_unpol_exc_vxc(
    b: ScalarMathBuilder, rho: ir.Value, sig: ir.Value
) -> Tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Unpolarized optB86b-vdW exchange via exact spin-scaling (r = rho/2, s = sigma/4)."""
    r = b.mul(b.fc(0.5), rho)
    s = b.mul(b.fc(0.25), sig)
    return optb86b_exchange_channel(b, r, b.cbrt_pos(r), s, per_particle=True, vsigma_scale=0.5)


def _emit_xc_lda_c_pw_pol_tile(is_gpu: bool = False) -> None:
    """Cancellation-free polarized Perdew-Wang 92 LDA correlation (LibXC XC_LDA_C_PW)."""
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    with emit_func(
        "xc_lda_c_pw_pol_tile64",
        [(t, na)] * 2 + [(t, wna)] * 3,
        [t] * 3,
        pattern="mem_producer_consumer" if is_gpu else "mem_staged",
    ) as (entry, a):
        b = ScalarMathBuilder(ConstPool(entry))

        def _stage1_pw(ra, rb, *_outs):
            return pw92_pol_channels(b, ra, rb, need_deriv=True)

        def _stage2_interp(ra, rb, r13, ec0, dec0_drs, ec1, dec1_drs, alc, dalc_drs, *_outs):
            sp = pw92_pol_spin_interp(
                b, ra, rb, r13, ec0, ec1, alc,
                inv_fz20=PW92_INV_FZ20_LIBXC,
                dec0_drs=dec0_drs, dec1_drs=dec1_drs, dalc_drs=dalc_drs,
            )
            vrho0, vrho1 = pw92_pol_potentials(b, sp)
            return [sp.ec, vrho0, vrho1]

        if is_gpu:
            def _fused_gpu(ra, rb, *_outs):
                return _stage2_interp(ra, rb, *_stage1_pw(ra, rb))

            func.ReturnOp(emit_generic_1d(a[:2], a[2:], _fused_gpu, role="mem_consumer"))
        else:
            s1_init = [tensor.EmptyOp([TILE], f64()).result for _ in range(7)]
            s1_res = emit_generic_1d(a[:2], s1_init, _stage1_pw, role="mem_stage")
            func.ReturnOp(emit_generic_1d(list(a[:2]) + list(s1_res), a[2:], _stage2_interp, role="mem_consumer"))


def _emit_xc_gga_x_optb86b_pol_tile() -> None:
    t, ti8 = tensor_t(TILE), tensor_t(TILE, elem=i8())
    na, wna = noalias_attr(), writable_noalias_attr()
    args = [(t, na)] * 4 + [(t, wna)] * 5 + [(ti8, wna)]

    with emit_func("xc_gga_x_optb86b_pol_tile64", args, [t] * 5 + [ti8], pattern="mem_producer_consumer") as (entry, a):
        b = ScalarMathBuilder(ConstPool(entry))

        def _body(ra, rb, saa, sbb, *_outs):
            ea, vra, vsa, oka = optb86b_exchange_channel(b, ra, b.cbrt_pos(ra), saa)
            eb, vrb, vsb, okb = optb86b_exchange_channel(b, rb, b.cbrt_pos(rb), sbb)
            return [b.div(b.add(ea, eb), b.add(ra, rb)), vra, vrb, vsa, vsb, b.select(b.andi(oka, okb), b.ic(0, "i8"), b.ic(1, "i8"))]

        func.ReturnOp(emit_generic_1d(a[:4], a[4:], _body, role="mem_consumer"))


def _emit_xc_lda_c_pw_unpol_tile() -> None:
    """Cancellation-free unpolarized Perdew-Wang 92 LDA correlation (LibXC XC_LDA_C_PW)."""
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    with emit_func("xc_lda_c_pw_unpol_tile64", [(t, na)] + [(t, wna)] * 2, [t] * 2, pattern="mem_producer_consumer") as (entry, a):
        b = ScalarMathBuilder(ConstPool(entry))
        func.ReturnOp(emit_generic_1d(a[:1], a[1:], lambda r, _oz, _ov: list(pw92_unpol_exc_vxc(b, r)), role="mem_consumer"))


def _emit_xc_gga_x_optb86b_unpol_tile() -> None:
    """Unpolarized optB86b-vdW exchange (LibXC XC_GGA_X_OPTB86B_VDW, nspin=XC_UNPOLARIZED)."""
    t, ti8 = tensor_t(TILE), tensor_t(TILE, elem=i8())
    na, wna = noalias_attr(), writable_noalias_attr()
    args = [(t, na)] * 2 + [(t, wna)] * 3 + [(ti8, wna)]

    with emit_func("xc_gga_x_optb86b_unpol_tile64", args, [t] * 3 + [ti8], pattern="mem_producer_consumer") as (entry, a):
        b = ScalarMathBuilder(ConstPool(entry))

        def _body(rho, sig, *_outs):
            zk, vrho, vsigma, u_ok = optb86b_unpol_exc_vxc(b, rho, sig)
            return [zk, vrho, vsigma, b.select(u_ok, b.ic(0, "i8"), b.ic(1, "i8"))]

        func.ReturnOp(emit_generic_1d(a[:2], a[2:], _body, role="mem_consumer"))


def _emit_xc_fused_optb86b_pw92_unpol_tile() -> None:
    """Single-pass fused RKS (unpolarized) optB86b-vdW + PW92 kernel."""
    t, ti8 = tensor_t(TILE), tensor_t(TILE, elem=i8())
    na, wna = noalias_attr(), writable_noalias_attr()
    args = [(t, na)] * 4 + [f64()] + [(t, wna)] * 3 + [(ti8, wna)]

    with emit_func("xc_fused_optb86b_pw92_unpol_tile64", args, [t] * 3 + [ti8], pattern="mem_producer_consumer") as (entry, a):
        b = ScalarMathBuilder(ConstPool(entry))
        drho_cut = a[4]

        def _body(rho, drx, dry, drz, *_outs):
            sig = b.fma(drx, drx, b.fma(dry, dry, b.mul(drz, drz)))
            ec0, vc = pw92_unpol_exc_vxc(b, rho)
            ex, vx, vsigma, u_ok = optb86b_unpol_exc_vxc(b, rho, sig)
            e0 = b.mul(b.add(ec0, ex), rho)
            vxc = b.add(vc, vx)
            nd = b.sqrt(sig)
            two_vs = b.mul(b.fc(2.0), vsigma)
            f_tot = b.select(b.cmpf("ogt", nd, drho_cut), two_vs, b.div(b.mul(two_vs, nd), drho_cut))
            return [e0, vxc, f_tot, b.select(u_ok, b.ic(0, "i8"), b.ic(1, "i8"))]

        func.ReturnOp(emit_generic_1d(a[:4], a[5:], _body, role="mem_consumer"))


def _emit_xc_fused_optb86b_pw92_pol_tile(is_gpu: bool = False) -> None:
    """Single-pass fused UKS (polarized) optB86b-vdW + PW92 kernel."""
    t, ti8 = tensor_t(TILE), tensor_t(TILE, elem=i8())
    na, wna = noalias_attr(), writable_noalias_attr()
    args = [(t, na)] * 6 + [f64()] + [(t, wna)] * 5 + [(ti8, wna)]

    with emit_func(
        "xc_fused_optb86b_pw92_pol_tile64",
        args,
        [t] * 5 + [ti8],
        pattern="mem_producer_consumer" if is_gpu else "mem_staged",
    ) as (entry, a):
        b = ScalarMathBuilder(ConstPool(entry))
        drho_cut = a[6]

        def _stage1_pw_ch(ra, rb, *_outs):
            return pw92_pol_channels(b, ra, rb, need_deriv=True)

        def _stage2_pw_spin(ra, rb, r13, ec0, dec0_drs, ec1, dec1_drs, alc, dalc_drs, *_outs):
            sp = pw92_pol_spin_interp(
                b, ra, rb, r13, ec0, ec1, alc,
                inv_fz20=PW92_INV_FZ20_LIBXC,
                dec0_drs=dec0_drs, dec1_drs=dec1_drs, dalc_drs=dalc_drs,
            )
            vca, vcb = pw92_pol_potentials(b, sp)
            return [b.mul(sp.ec, sp.r), vca, vcb, sp.ra13, sp.rb13]

        def _stage3_optb86b(ra, rb, saa, sbb, nda, ndb, ra13, rb13, oe0, ovxa, ovxb, _ofa, _ofb, _oe):
            exa, vxa_x, vsa, oka = optb86b_exchange_channel(b, ra, ra13, saa)
            exb, vxb_x, vsb, okb = optb86b_exchange_channel(b, rb, rb13, sbb)
            e0 = b.add(oe0, b.add(exa, exb))
            vxa = b.add(ovxa, vxa_x)
            vxb = b.add(ovxb, vxb_x)
            two_vsa = b.mul(b.fc(2.0), vsa)
            two_vsb = b.mul(b.fc(2.0), vsb)
            fa = b.select(b.cmpf("ogt", nda, drho_cut), two_vsa, b.div(b.mul(two_vsa, nda), drho_cut))
            fb = b.select(b.cmpf("ogt", ndb, drho_cut), two_vsb, b.div(b.mul(two_vsb, ndb), drho_cut))
            edge = b.select(arith.AndIOp(oka, okb).result, b.ic(0, "i8"), b.ic(1, "i8"))
            return [e0, vxa, vxb, fa, fb, edge]

        if is_gpu:
            def _fused_gpu(ra, rb, saa, sbb, nda, ndb, _oe0, _ovxa, _ovxb, _ofa, _ofb, _oe):
                s1_vals = _stage1_pw_ch(ra, rb)
                ec_r, vca, vcb, ra13, rb13 = _stage2_pw_spin(ra, rb, *s1_vals)
                return _stage3_optb86b(ra, rb, saa, sbb, nda, ndb, ra13, rb13, ec_r, vca, vcb, _ofa, _ofb, _oe)

            func.ReturnOp(emit_generic_1d(list(a[:6]), list(a[7:]), _fused_gpu, role="mem_consumer"))
        else:
            s1_init = [tensor.EmptyOp([TILE], f64()).result for _ in range(7)]
            s1_res = emit_generic_1d([a[0], a[1]], s1_init, _stage1_pw_ch, role="mem_stage")
            ra13_init = tensor.EmptyOp([TILE], f64()).result
            rb13_init = tensor.EmptyOp([TILE], f64()).result
            s2_res = emit_generic_1d(
                [a[0], a[1]] + list(s1_res),
                [a[7], a[8], a[9], ra13_init, rb13_init],
                _stage2_pw_spin,
                role="mem_stage",
            )
            func.ReturnOp(
                emit_generic_1d(
                    list(a[:6]) + [s2_res[3], s2_res[4]],
                    [s2_res[0], s2_res[1], s2_res[2], a[10], a[11], a[12]],
                    _stage3_optb86b,
                    role="mem_consumer",
                )
            )


def build_xc_libxc_kernels(target: Optional[TargetSpec] = None) -> None:
    is_gpu = target is not None and target.kind == "gpu"
    _emit_xc_lda_c_pw_pol_tile(is_gpu)
    _emit_xc_gga_x_optb86b_pol_tile()
    _emit_xc_lda_c_pw_unpol_tile()
    _emit_xc_gga_x_optb86b_unpol_tile()
    _emit_xc_fused_optb86b_pw92_unpol_tile()
    _emit_xc_fused_optb86b_pw92_pol_tile(is_gpu)


BUILDERS: Dict[str, Callable[[], None]] = {"xc_gga_kernels": build_xc_gga_kernels, "xc_libxc_kernels": build_xc_libxc_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K XC GGA & LibXC MLIR payloads", BUILDERS)
