#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K GPW XC GGA & LibXC UKS kernels."""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
_GEN_DIR = str(Path(__file__).resolve().parent)
for _p in (_LIB_DIR, _GEN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlir.ir as ir
from mlir.dialects import arith, func, linalg, math as mlir_math, memref, tensor, vector

from gen_pw_payloads import extract_c128, mul_ig_c128

from mlir_ir import (
    CONTRACT, ConstPool, c_f64, c_index, c_int, emit_1d_vec_loop, emit_for,
    emit_func, emit_generic_1d, emit_if, emit_interleave_2ch, f64, i8, i32,
    index, materialize_in_dest, memref_t, noalias_attr, run_generator_cli,
    subview_1d, tensor_t, to_tensor_restrict, vec_t, vshuffle, writable_attr,
    writable_noalias_attr,
)
from mlir_math_ops import ScalarMathBuilder
from registry import GRID_MAX_1D, TILE
from schedules import TARGETS, TargetSpec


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
            zr, zi = extract_c128(z_in, i, c1, c2)
            return list(mul_ig_c128(g, zr, zi, sign=1))

        re, im = emit_generic_1d([], [e, e], _prod, role="mem_producer")
        func.ReturnOp([emit_interleave_2ch(re, im, z_out, c0, accum=accum)])


def _emit_xc_vdw_rks_fxc_tile() -> None:
    """RKS/total XC-vdW fused flux factor (in-place): dt /= max(nt, cut) (positive sign for -iG)."""
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    with emit_func("xc_vdw_rks_fxc_tile64", [(t, na), f64(), (t, wna)], [t], pattern="mem_producer_consumer") as (_, a):
        nt, cut, dt = a
        den = emit_generic_1d(
            [nt], [tensor.EmptyOp([TILE], f64()).result],
            lambda vn, _o: arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, vn, cut).result, vn, cut).result,
            role="mem_producer",
        )[0]
        func.ReturnOp(emit_generic_1d(
            [den], [dt],
            lambda vm, vd: arith.DivFOp(vd, vm).result,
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


def _emit_cpu_dynamic_xc_gga_kernels(tw: int) -> None:
    """Dynamic-length CPU XC GGA & XC-vdW pointwise kernels (`direct_vector`)."""
    m = memref_t(GRID_MAX_1D)
    m_i32 = memref_t(GRID_MAX_1D, elem=i32())
    na, wna = noalias_attr(), writable_noalias_attr()
    inter_4 = (0, 4, 1, 5, 2, 6, 3, 7)
    deint_re = (0, 2, 4, 6)
    deint_im = (1, 3, 5, 7)

    def _vl(buf: ir.Value, i: ir.Value, w: int = tw) -> ir.Value:
        return vector.LoadOp(vec_t(w, f64()), buf, [i]).result

    def _vs(val: ir.Value, buf: ir.Value, i: ir.Value) -> None:
        vector.StoreOp(val, buf, [i])

    def _sp(val: ir.Value, w: int = tw) -> ir.Value:
        return vector.SplatOp(vec_t(w, f64()), val).result

    def _max_cut(v: ir.Value, cut: ir.Value) -> ir.Value:
        return arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, v, cut).result, v, cut).result

    # 1. xc_vdw_rks_fxc(n, drho_cutoff, nt, dt)
    with emit_func("xc_vdw_rks_fxc", [index(), f64(), (m, na), (m, wna)], [], pattern="direct_vector") as (_, (n, cut, nt, dt)):
        vcut = _sp(cut)
        emit_1d_vec_loop(
            n, tw,
            lambda i: _vs(arith.DivFOp(_vl(dt, i), _max_cut(_vl(nt, i), vcut)).result, dt, i),
            lambda i: memref.StoreOp(arith.DivFOp(memref.LoadOp(dt, [i]).result, _max_cut(memref.LoadOp(nt, [i]).result, cut)).result, dt, [i]),
        )
        func.ReturnOp([])

    # 2. xc_vdw_uks_flux(n, drho_cutoff, da, na_, db, nb_, ax, ay, az, bx, by, bz)
    args = [index(), f64()] + [(m, na)] * 4 + [(m, wna)] * 6
    with emit_func("xc_vdw_uks_flux", args, [], pattern="direct_vector") as (_, a):
        n, cut, da, na_, db, nb_, ax, ay, az, bx, by, bz = a
        vcut = _sp(cut)

        def _v(i: ir.Value) -> None:
            fa = arith.DivFOp(_vl(da, i), _max_cut(_vl(na_, i), vcut)).result
            fb = arith.DivFOp(_vl(db, i), _max_cut(_vl(nb_, i), vcut)).result
            for buf in (ax, ay, az):
                _vs(arith.MulFOp(_vl(buf, i), fa).result, buf, i)
            for buf in (bx, by, bz):
                _vs(arith.MulFOp(_vl(buf, i), fb).result, buf, i)

        def _s(i: ir.Value) -> None:
            fa = arith.DivFOp(memref.LoadOp(da, [i]).result, _max_cut(memref.LoadOp(na_, [i]).result, cut)).result
            fb = arith.DivFOp(memref.LoadOp(db, [i]).result, _max_cut(memref.LoadOp(nb_, [i]).result, cut)).result
            for buf in (ax, ay, az):
                memref.StoreOp(arith.MulFOp(memref.LoadOp(buf, [i]).result, fa).result, buf, [i])
            for buf in (bx, by, bz):
                memref.StoreOp(arith.MulFOp(memref.LoadOp(buf, [i]).result, fb).result, buf, [i])

        emit_1d_vec_loop(n, tw, _v, _s)
        func.ReturnOp([])

    # 3. xc_vdw_fma_plane(n, hpot, drho, flux, out)
    with emit_func("xc_vdw_fma_plane", [index(), (m, na), (m, na), (m, na), (m, wna)], [], pattern="direct_vector") as (_, (n, hpot, drho, flux, out)):
        emit_1d_vec_loop(
            n, tw,
            lambda i: _vs(arith.AddFOp(arith.MulFOp(_vl(hpot, i), _vl(drho, i), fastmath=CONTRACT).result, _vl(flux, i), fastmath=CONTRACT).result, out, i),
            lambda i: memref.StoreOp(arith.AddFOp(arith.MulFOp(memref.LoadOp(hpot, [i]).result, memref.LoadOp(drho, [i]).result, fastmath=CONTRACT).result, memref.LoadOp(flux, [i]).result, fastmath=CONTRACT).result, out, [i]),
        )
        func.ReturnOp([])

    # 4. xc_grad_norm_lsd(n, has_nt, has_tot, ax, ay, az, bx, by, bz, na, nb, nt, tx, ty, tz)
    args = [index(), i32(), i32()] + [(m, na)] * 6 + [(m, wna)] * 6
    with emit_func("xc_grad_norm_lsd", args, [], pattern="direct_vector") as (_, a):
        n, has_nt_i, has_tot_i, ax, ay, az, bx, by, bz, na_o, nb_o, nt_o, tx, ty, tz = a
        c0_32 = c_int(0, i32())
        b_nt = arith.CmpIOp(arith.CmpIPredicate.ne, has_nt_i, c0_32).result
        b_tot = arith.CmpIOp(arith.CmpIPredicate.ne, has_tot_i, c0_32).result

        def _emit_lsd_case(want_nt: bool, want_tot: bool) -> None:
            def _v(i: ir.Value) -> None:
                vx, vy, vz = _vl(ax, i), _vl(ay, i), _vl(az, i)
                wx, wy, wz = _vl(bx, i), _vl(by, i), _vl(bz, i)
                _vs(mlir_math.SqrtOp(_norm_sq3(vx, vy, vz)).result, na_o, i)
                _vs(mlir_math.SqrtOp(_norm_sq3(wx, wy, wz)).result, nb_o, i)
                if want_nt or want_tot:
                    sx, sy, sz = arith.AddFOp(vx, wx).result, arith.AddFOp(vy, wy).result, arith.AddFOp(vz, wz).result
                    if want_nt:
                        _vs(mlir_math.SqrtOp(_norm_sq3(sx, sy, sz)).result, nt_o, i)
                    if want_tot:
                        _vs(sx, tx, i); _vs(sy, ty, i); _vs(sz, tz, i)

            def _s(i: ir.Value) -> None:
                vx, vy, vz = memref.LoadOp(ax, [i]).result, memref.LoadOp(ay, [i]).result, memref.LoadOp(az, [i]).result
                wx, wy, wz = memref.LoadOp(bx, [i]).result, memref.LoadOp(by, [i]).result, memref.LoadOp(bz, [i]).result
                memref.StoreOp(mlir_math.SqrtOp(_norm_sq3(vx, vy, vz)).result, na_o, [i])
                memref.StoreOp(mlir_math.SqrtOp(_norm_sq3(wx, wy, wz)).result, nb_o, [i])
                if want_nt or want_tot:
                    sx, sy, sz = arith.AddFOp(vx, wx).result, arith.AddFOp(vy, wy).result, arith.AddFOp(vz, wz).result
                    if want_nt:
                        memref.StoreOp(mlir_math.SqrtOp(_norm_sq3(sx, sy, sz)).result, nt_o, [i])
                    if want_tot:
                        memref.StoreOp(sx, tx, [i]); memref.StoreOp(sy, ty, [i]); memref.StoreOp(sz, tz, [i])

            emit_1d_vec_loop(n, tw, _v, _s)

        emit_if(
            b_nt, [],
            lambda: emit_if(b_tot, [], lambda: _emit_lsd_case(True, True), lambda: _emit_lsd_case(True, False)),
            lambda: emit_if(b_tot, [], lambda: _emit_lsd_case(False, True), lambda: _emit_lsd_case(False, False)),
        )
        func.ReturnOp([])

    # 5. xc_grad_norm_rks(n, has_tot, dx, dy, dz, nt, tx, ty, tz)
    args = [index(), i32()] + [(m, na)] * 3 + [(m, wna)] * 4
    with emit_func("xc_grad_norm_rks", args, [], pattern="direct_vector") as (_, (n, has_tot_i, dx, dy, dz, nt_o, tx, ty, tz)):
        b_tot = arith.CmpIOp(arith.CmpIPredicate.ne, has_tot_i, c_int(0, i32())).result

        def _emit_rks_case(want_tot: bool) -> None:
            def _v(i: ir.Value) -> None:
                vx, vy, vz = _vl(dx, i), _vl(dy, i), _vl(dz, i)
                _vs(mlir_math.SqrtOp(_norm_sq3(vx, vy, vz)).result, nt_o, i)
                if want_tot:
                    _vs(vx, tx, i); _vs(vy, ty, i); _vs(vz, tz, i)

            def _s(i: ir.Value) -> None:
                vx, vy, vz = memref.LoadOp(dx, [i]).result, memref.LoadOp(dy, [i]).result, memref.LoadOp(dz, [i]).result
                memref.StoreOp(mlir_math.SqrtOp(_norm_sq3(vx, vy, vz)).result, nt_o, [i])
                if want_tot:
                    memref.StoreOp(vx, tx, [i]); memref.StoreOp(vy, ty, [i]); memref.StoreOp(vz, tz, [i])

            emit_1d_vec_loop(n, tw, _v, _s)

        emit_if(b_tot, [], lambda: _emit_rks_case(True), lambda: _emit_rks_case(False))
        func.ReturnOp([])

    # 6. xc_post_div_pack_lsd(n, is_first, has_tot, cut, da, na, db, nb, dt, nt, dra, drb, tmp_c)
    args = [index(), i32(), i32(), f64(), (m, wna), (m, na), (m, wna), (m, na), (m, wna), (m, na), (m, na), (m, na), (m, wna)]
    with emit_func("xc_post_div_pack_lsd", args, [], pattern="direct_vector") as (_, a):
        n, first_i, tot_i, cut, da, na_, db, nb_, dt, nt_, dra, drb, tmp_c = a
        c0_32, c1, c2 = c_int(0, i32()), c_index(1), c_index(2)
        b_first = arith.CmpIOp(arith.CmpIPredicate.ne, first_i, c0_32).result
        b_tot = arith.CmpIOp(arith.CmpIPredicate.ne, tot_i, c0_32).result
        vcut4 = _sp(cut, 4)

        def _emit_case(is_first: bool, has_tot: bool) -> None:
            def _v(i: ir.Value) -> None:
                fa, fb = _vl(da, i, 4), _vl(db, i, 4)
                if is_first:
                    fa = arith.DivFOp(arith.NegFOp(fa).result, _max_cut(_vl(na_, i, 4), vcut4)).result
                    fb = arith.DivFOp(arith.NegFOp(fb).result, _max_cut(_vl(nb_, i, 4), vcut4)).result
                    _vs(fa, da, i); _vs(fb, db, i)
                va, vb = _vl(dra, i, 4), _vl(drb, i, 4)
                re, im = arith.MulFOp(fa, va).result, arith.MulFOp(fb, vb).result
                if has_tot:
                    ft = _vl(dt, i, 4)
                    if is_first:
                        ft = arith.DivFOp(arith.NegFOp(ft).result, _max_cut(_vl(nt_, i, 4), vcut4)).result
                        _vs(ft, dt, i)
                    tt = arith.MulFOp(ft, arith.AddFOp(va, vb).result).result
                    re, im = arith.AddFOp(re, tt).result, arith.AddFOp(im, tt).result
                _vs(vshuffle(re, im, inter_4), tmp_c, arith.MulIOp(i, c2).result)

            def _s(i: ir.Value) -> None:
                fa, fb = memref.LoadOp(da, [i]).result, memref.LoadOp(db, [i]).result
                if is_first:
                    fa = arith.DivFOp(arith.NegFOp(fa).result, _max_cut(memref.LoadOp(na_, [i]).result, cut)).result
                    fb = arith.DivFOp(arith.NegFOp(fb).result, _max_cut(memref.LoadOp(nb_, [i]).result, cut)).result
                    memref.StoreOp(fa, da, [i]); memref.StoreOp(fb, db, [i])
                va, vb = memref.LoadOp(dra, [i]).result, memref.LoadOp(drb, [i]).result
                re, im = arith.MulFOp(fa, va).result, arith.MulFOp(fb, vb).result
                if has_tot:
                    ft = memref.LoadOp(dt, [i]).result
                    if is_first:
                        ft = arith.DivFOp(arith.NegFOp(ft).result, _max_cut(memref.LoadOp(nt_, [i]).result, cut)).result
                        memref.StoreOp(ft, dt, [i])
                    tt = arith.MulFOp(ft, arith.AddFOp(va, vb).result).result
                    re, im = arith.AddFOp(re, tt).result, arith.AddFOp(im, tt).result
                i2 = arith.MulIOp(i, c2).result
                memref.StoreOp(re, tmp_c, [i2])
                memref.StoreOp(im, tmp_c, [arith.AddIOp(i2, c1).result])

            emit_1d_vec_loop(n, 4, _v, _s)

        emit_if(
            b_first, [],
            lambda: emit_if(b_tot, [], lambda: _emit_case(True, True), lambda: _emit_case(True, False)),
            lambda: emit_if(b_tot, [], lambda: _emit_case(False, True), lambda: _emit_case(False, False)),
        )
        func.ReturnOp([])

    # 7. xc_post_div_scale_rks(n, cut, dt, nt, dx, dy, dz)
    args = [index(), f64(), (m, na), (m, na), (m, wna), (m, wna), (m, wna)]
    with emit_func("xc_post_div_scale_rks", args, [], pattern="direct_vector") as (_, (n, cut, dt, nt_, dx, dy, dz)):
        vcut = _sp(cut)

        def _v(i: ir.Value) -> None:
            ft = arith.DivFOp(arith.NegFOp(_vl(dt, i)).result, _max_cut(_vl(nt_, i), vcut)).result
            for buf in (dx, dy, dz):
                _vs(arith.MulFOp(_vl(buf, i), ft).result, buf, i)

        def _s(i: ir.Value) -> None:
            ft = arith.DivFOp(arith.NegFOp(memref.LoadOp(dt, [i]).result).result, _max_cut(memref.LoadOp(nt_, [i]).result, cut)).result
            for buf in (dx, dy, dz):
                memref.StoreOp(arith.MulFOp(memref.LoadOp(buf, [i]).result, ft).result, buf, [i])

        emit_1d_vec_loop(n, tw, _v, _s)
        func.ReturnOp([])

    # 8. xc_ig_mul_ortho(ng, dir0, b_dir, nyq, g_hat, z_in, z_out, accum)
    args = [index(), i32(), f64(), i32(), (m_i32, na), (m, na), (m, wna), i32()]
    with emit_func("xc_ig_mul_ortho", args, [], pattern="direct_vector") as (_, (ng, dir0, b_dir, nyq, g_hat, z_in, z_out, accum_i)):
        c1, c2, c3 = c_index(1), c_index(2), c_index(3)
        d_idx = arith.IndexCastOp(index(), dir0).result
        z0 = c_f64(0.0)
        do_add = arith.CmpIOp(arith.CmpIPredicate.ne, accum_i, c_int(0, i32())).result

        def _run_ig(accum: bool) -> None:
            def _v(i: ir.Value) -> None:
                base = arith.AddIOp(arith.MulIOp(i, c3).result, d_idx).result
                gv = _sp(z0, 4)
                for k in range(4):
                    kv = memref.LoadOp(g_hat, [arith.AddIOp(base, c_index(3 * k)).result]).result
                    g = arith.SelectOp(
                        arith.CmpIOp(arith.CmpIPredicate.eq, kv, nyq).result,
                        z0,
                        arith.MulFOp(b_dir, arith.SIToFPOp(f64(), kv).result).result,
                    ).result
                    gv = vector.InsertOp(g, gv, [], [k]).result
                i2 = arith.MulIOp(i, c2).result
                z = _vl(z_in, i2, 8)
                zr, zi = vshuffle(z, z, deint_re), vshuffle(z, z, deint_im)
                out_z = vshuffle(arith.MulFOp(arith.NegFOp(gv).result, zi).result, arith.MulFOp(gv, zr).result, inter_4)
                if accum:
                    out_z = arith.AddFOp(_vl(z_out, i2, 8), out_z).result
                _vs(out_z, z_out, i2)

            def _s(i: ir.Value) -> None:
                kv = memref.LoadOp(g_hat, [arith.AddIOp(arith.MulIOp(i, c3).result, d_idx).result]).result
                g = arith.SelectOp(
                    arith.CmpIOp(arith.CmpIPredicate.eq, kv, nyq).result,
                    z0,
                    arith.MulFOp(b_dir, arith.SIToFPOp(f64(), kv).result).result,
                ).result
                i2 = arith.MulIOp(i, c2).result
                i2p1 = arith.AddIOp(i2, c1).result
                zr, zi = memref.LoadOp(z_in, [i2]).result, memref.LoadOp(z_in, [i2p1]).result
                re, im = arith.MulFOp(arith.NegFOp(g).result, zi).result, arith.MulFOp(g, zr).result
                if accum:
                    re = arith.AddFOp(memref.LoadOp(z_out, [i2]).result, re).result
                    im = arith.AddFOp(memref.LoadOp(z_out, [i2p1]).result, im).result
                memref.StoreOp(re, z_out, [i2])
                memref.StoreOp(im, z_out, [i2p1])

            emit_1d_vec_loop(ng, 4, _v, _s)

        emit_if(do_add, [], lambda: _run_ig(True), lambda: _run_ig(False))
        func.ReturnOp([])


def build_xc_gga_kernels(target: Optional[TargetSpec] = None) -> None:
    tgt = TARGETS["x86_avx512"] if target is None else target
    if tgt.kind == "cpu":
        _emit_cpu_dynamic_xc_gga_kernels(tgt.tile_w)
    else:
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


def _emit_cpu_dynamic_libxc_wrappers() -> None:
    """Dynamic-length CPU LibXC fast-path & fused optB86b+PW92 wrappers.

    Moves deinterleaving, domain/cutoff checks (NaN-safe, dens_thr, sigma_thr^2,
    _BETA 0.005), vacuum fast-skip, and edge-flag assembly into MLIR while
    invoking the 0-spill staged `*_tile64` kernels via `subview_1d` + `alloca`.
    Returns `i32` (`any_edge != 0`) so C++ only runs fallback callbacks on flagged
    lanes.
    """
    m = memref_t(GRID_MAX_1D)
    mi8 = memref_t(GRID_MAX_1D, elem=i8())
    m64 = memref_t(TILE)
    m64_i8 = memref_t(TILE, elem=i8())
    t64 = tensor_t(TILE)
    t64_i8 = tensor_t(TILE, elem=i8())
    na, wna = noalias_attr(), writable_noalias_attr()

    def _in_range(x: ir.Value, lo: ir.Value, hi: ir.Value, *, lo_ge: bool = False, hi_le: bool = False) -> ir.Value:
        p_lo = arith.CmpFPredicate.OGE if lo_ge else arith.CmpFPredicate.OGT
        p_hi = arith.CmpFPredicate.OLE if hi_le else arith.CmpFPredicate.OLT
        return arith.AndIOp(arith.CmpFOp(p_lo, x, lo).result, arith.CmpFOp(p_hi, x, hi).result).result

    def _beta_ok(a: ir.Value, b: ir.Value, c1e2: ir.Value) -> ir.Value:
        mn = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OLT, a, b).result, a, b).result
        return arith.CmpFOp(arith.CmpFPredicate.OGT, mn, arith.MulFOp(c1e2, arith.AddFOp(a, b).result).result).result

    def _is_finite(x: ir.Value, z0: ir.Value) -> ir.Value:
        return arith.CmpFOp(arith.CmpFPredicate.OEQ, arith.SubFOp(x, x).result, z0).result

    # 1. xc_lda_c_pw_pol_dyn(n, rho, zk, vrho, edge) -> i32
    with emit_func("xc_lda_c_pw_pol_dyn", [index(), (m, na), (m, wna), (m, wna), (mi8, wna)], [i32()], pattern="direct_vector") as (_, (n, rho, zk, vrho, edge)):
        c0, c1, c2, c64 = c_index(0), c_index(1), c_index(2), c_index(TILE)
        i0_32, i1_32 = c_int(0, i32()), c_int(1, i32())
        i0_8, i1_8 = c_int(0, i8()), c_int(1, i8())
        f1, f_lo, f_hi, f_b = c_f64(1.0), c_f64(1e-15), c_f64(1e50), c_f64(1e-2)
        n_vec = arith.MulIOp(arith.DivSIOp(n, c64).result, c64).result
        ra = memref.AllocaOp(m64, [], []).result
        rb = memref.AllocaOp(m64, [], []).result
        vra = memref.AllocaOp(m64, [], []).result
        vrb = memref.AllocaOp(m64, [], []).result
        ok_b = memref.AllocaOp(m64_i8, [], []).result

        def _tile(i: ir.Value, any_e: ir.Value):
            def _scan(l: ir.Value, a_ok: ir.Value):
                p = arith.MulIOp(arith.AddIOp(i, l).result, c2).result
                a = memref.LoadOp(rho, [p]).result
                b = memref.LoadOp(rho, [arith.AddIOp(p, c1).result]).result
                ok = arith.AndIOp(arith.AndIOp(_in_range(a, f_lo, f_hi), _in_range(b, f_lo, f_hi)).result, _beta_ok(a, b, f_b)).result
                memref.StoreOp(arith.SelectOp(ok, a, f1).result, ra, [l])
                memref.StoreOp(arith.SelectOp(ok, b, f1).result, rb, [l])
                memref.StoreOp(arith.SelectOp(ok, i0_8, i1_8).result, ok_b, [l])
                return [arith.OrIOp(a_ok, arith.SelectOp(ok, i1_32, i0_32).result).result]

            any_ok = emit_for(c0, c64, c1, [i0_32], _scan)[0]

            def _do_tile():
                sv_zk = subview_1d(zk, i, TILE)
                res = func.CallOp(
                    [t64, t64, t64], "xc_lda_c_pw_pol_tile64",
                    [to_tensor_restrict(ra), to_tensor_restrict(rb),
                     to_tensor_restrict(sv_zk, writable=True),
                     to_tensor_restrict(vra, writable=True), to_tensor_restrict(vrb, writable=True)],
                ).results
                materialize_in_dest(res[0], sv_zk)
                materialize_in_dest(res[1], vra)
                materialize_in_dest(res[2], vrb)

                def _store(l: ir.Value, ae: ir.Value):
                    idx_g = arith.AddIOp(i, l).result
                    p = arith.MulIOp(idx_g, c2).result
                    memref.StoreOp(memref.LoadOp(vra, [l]).result, vrho, [p])
                    memref.StoreOp(memref.LoadOp(vrb, [l]).result, vrho, [arith.AddIOp(p, c1).result])
                    eb = memref.LoadOp(ok_b, [l]).result
                    memref.StoreOp(eb, edge, [idx_g])
                    return [arith.OrIOp(ae, arith.ExtSIOp(i32(), eb).result).result]

                return emit_for(c0, c64, c1, [any_e], _store)

            def _all_edge():
                emit_for(c0, c64, c1, [], lambda l: memref.StoreOp(i1_8, edge, [arith.AddIOp(i, l).result]))
                return [i1_32]

            return emit_if(arith.CmpIOp(arith.CmpIPredicate.ne, any_ok, i0_32).result, [i32()], _do_tile, _all_edge)

        any_e = emit_for(c0, n_vec, c64, [i0_32], _tile)[0]

        def _tail(j: ir.Value, ae: ir.Value):
            memref.StoreOp(i1_8, edge, [j])
            return [i1_32]

        any_e = emit_for(n_vec, n, c1, [any_e], _tail)[0]
        func.ReturnOp([any_e])

    # 2. xc_lda_c_pw_unpol_dyn(n, rho, zk, vrho, edge) -> i32
    with emit_func("xc_lda_c_pw_unpol_dyn", [index(), (m, na), (m, wna), (m, wna), (mi8, wna)], [i32()], pattern="direct_vector") as (_, (n, rho, zk, vrho, edge)):
        c0, c1, c64 = c_index(0), c_index(1), c_index(TILE)
        i0_32, i1_32 = c_int(0, i32()), c_int(1, i32())
        i0_8, i1_8 = c_int(0, i8()), c_int(1, i8())
        f1, f_lo, f_hi = c_f64(1.0), c_f64(1e-15), c_f64(1e50)
        n_vec = arith.MulIOp(arith.DivSIOp(n, c64).result, c64).result
        r_b = memref.AllocaOp(m64, [], []).result

        def _tile(i: ir.Value, any_e: ir.Value):
            def _scan(l: ir.Value, a_ok: ir.Value, ae: ir.Value):
                idx_g = arith.AddIOp(i, l).result
                r = memref.LoadOp(rho, [idx_g]).result
                ok = _in_range(r, f_lo, f_hi)
                memref.StoreOp(arith.SelectOp(ok, r, f1).result, r_b, [l])
                eb = arith.SelectOp(ok, i0_8, i1_8).result
                memref.StoreOp(eb, edge, [idx_g])
                return [
                    arith.OrIOp(a_ok, arith.SelectOp(ok, i1_32, i0_32).result).result,
                    arith.OrIOp(ae, arith.SelectOp(ok, i0_32, i1_32).result).result,
                ]

            any_ok, ae_out = emit_for(c0, c64, c1, [i0_32, any_e], _scan)

            def _do_tile() -> None:
                sv_zk, sv_vr = subview_1d(zk, i, TILE), subview_1d(vrho, i, TILE)
                res = func.CallOp(
                    [t64, t64], "xc_lda_c_pw_unpol_tile64",
                    [to_tensor_restrict(r_b), to_tensor_restrict(sv_zk, writable=True), to_tensor_restrict(sv_vr, writable=True)],
                ).results
                materialize_in_dest(res[0], sv_zk)
                materialize_in_dest(res[1], sv_vr)

            emit_if(arith.CmpIOp(arith.CmpIPredicate.ne, any_ok, i0_32).result, [], _do_tile)
            return [ae_out]

        any_e = emit_for(c0, n_vec, c64, [i0_32], _tile)[0]
        any_e = emit_for(n_vec, n, c1, [any_e], lambda j, _ae: (memref.StoreOp(i1_8, edge, [j]), [i1_32])[1])[0]
        func.ReturnOp([any_e])

    # 3. xc_gga_x_optb86b_pol_dyn(n, rho, sigma, zk, vrho, vsigma, edge) -> i32
    args = [index(), (m, na), (m, na), (m, wna), (m, wna), (m, wna), (mi8, wna)]
    with emit_func("xc_gga_x_optb86b_pol_dyn", args, [i32()], pattern="direct_vector") as (_, (n, rho, sigma, zk, vrho, vsigma, edge)):
        c0, c1, c2, c3, c64 = c_index(0), c_index(1), c_index(2), c_index(3), c_index(TILE)
        i0_32, i1_32 = c_int(0, i32()), c_int(1, i32())
        i0_8, i1_8 = c_int(0, i8()), c_int(1, i8())
        z0, f1 = c_f64(0.0), c_f64(1.0)
        f_rlo, f_rhi, f_slo, f_shi, f_n300, f_p300, f_b = c_f64(1e-15), c_f64(1e50), c_f64(1e-38), c_f64(1e60), c_f64(-1e300), c_f64(1e300), c_f64(1e-2)
        n_vec = arith.MulIOp(arith.DivSIOp(n, c64).result, c64).result
        ra, rb, saa, sbb = [memref.AllocaOp(m64, [], []).result for _ in range(4)]
        vra, vrb, vsa, vsb = [memref.AllocaOp(m64, [], []).result for _ in range(4)]
        ok_b, e64 = memref.AllocaOp(m64_i8, [], []).result, memref.AllocaOp(m64_i8, [], []).result

        def _tile(i: ir.Value, any_e: ir.Value):
            def _scan(l: ir.Value, a_ok: ir.Value):
                idx_g = arith.AddIOp(i, l).result
                p2, p3 = arith.MulIOp(idx_g, c2).result, arith.MulIOp(idx_g, c3).result
                a = memref.LoadOp(rho, [p2]).result
                b = memref.LoadOp(rho, [arith.AddIOp(p2, c1).result]).result
                sa = memref.LoadOp(sigma, [p3]).result
                sab = memref.LoadOp(sigma, [arith.AddIOp(p3, c1).result]).result
                sb = memref.LoadOp(sigma, [arith.AddIOp(p3, c2).result]).result
                ok = arith.AndIOp(
                    arith.AndIOp(_in_range(a, f_rlo, f_rhi), _in_range(b, f_rlo, f_rhi)).result,
                    arith.AndIOp(
                        arith.AndIOp(_in_range(sa, f_slo, f_shi, lo_ge=True, hi_le=True), _in_range(sb, f_slo, f_shi, lo_ge=True, hi_le=True)).result,
                        arith.AndIOp(_in_range(sab, f_n300, f_p300, lo_ge=True, hi_le=True), _beta_ok(a, b, f_b)).result,
                    ).result,
                ).result
                memref.StoreOp(arith.SelectOp(ok, a, f1).result, ra, [l])
                memref.StoreOp(arith.SelectOp(ok, b, f1).result, rb, [l])
                memref.StoreOp(arith.SelectOp(ok, sa, f1).result, saa, [l])
                memref.StoreOp(arith.SelectOp(ok, sb, f1).result, sbb, [l])
                memref.StoreOp(arith.SelectOp(ok, i0_8, i1_8).result, ok_b, [l])
                return [arith.OrIOp(a_ok, arith.SelectOp(ok, i1_32, i0_32).result).result]

            any_ok = emit_for(c0, c64, c1, [i0_32], _scan)[0]

            def _do_tile():
                sv_zk = subview_1d(zk, i, TILE)
                res = func.CallOp(
                    [t64] * 5 + [t64_i8], "xc_gga_x_optb86b_pol_tile64",
                    [to_tensor_restrict(ra), to_tensor_restrict(rb), to_tensor_restrict(saa), to_tensor_restrict(sbb),
                     to_tensor_restrict(sv_zk, writable=True), to_tensor_restrict(vra, writable=True),
                     to_tensor_restrict(vrb, writable=True), to_tensor_restrict(vsa, writable=True),
                     to_tensor_restrict(vsb, writable=True), to_tensor_restrict(e64, writable=True)],
                ).results
                for r_v, dst_m in zip(res, (sv_zk, vra, vrb, vsa, vsb, e64)):
                    materialize_in_dest(r_v, dst_m)

                def _store(l: ir.Value, ae: ir.Value):
                    idx_g = arith.AddIOp(i, l).result
                    p2, p3 = arith.MulIOp(idx_g, c2).result, arith.MulIOp(idx_g, c3).result
                    memref.StoreOp(memref.LoadOp(vra, [l]).result, vrho, [p2])
                    memref.StoreOp(memref.LoadOp(vrb, [l]).result, vrho, [arith.AddIOp(p2, c1).result])
                    memref.StoreOp(memref.LoadOp(vsa, [l]).result, vsigma, [p3])
                    memref.StoreOp(z0, vsigma, [arith.AddIOp(p3, c1).result])
                    memref.StoreOp(memref.LoadOp(vsb, [l]).result, vsigma, [arith.AddIOp(p3, c2).result])
                    eb = arith.OrIOp(memref.LoadOp(ok_b, [l]).result, memref.LoadOp(e64, [l]).result).result
                    memref.StoreOp(eb, edge, [idx_g])
                    return [arith.OrIOp(ae, arith.ExtSIOp(i32(), eb).result).result]

                return emit_for(c0, c64, c1, [any_e], _store)

            def _all_edge():
                emit_for(c0, c64, c1, [], lambda l: memref.StoreOp(i1_8, edge, [arith.AddIOp(i, l).result]))
                return [i1_32]

            return emit_if(arith.CmpIOp(arith.CmpIPredicate.ne, any_ok, i0_32).result, [i32()], _do_tile, _all_edge)

        any_e = emit_for(c0, n_vec, c64, [i0_32], _tile)[0]
        any_e = emit_for(n_vec, n, c1, [any_e], lambda j, _ae: (memref.StoreOp(i1_8, edge, [j]), [i1_32])[1])[0]
        func.ReturnOp([any_e])

    # 4. xc_gga_x_optb86b_unpol_dyn(n, rho, sigma, zk, vrho, vsigma, edge) -> i32
    args = [index(), (m, na), (m, na), (m, wna), (m, wna), (m, wna), (mi8, wna)]
    with emit_func("xc_gga_x_optb86b_unpol_dyn", args, [i32()], pattern="direct_vector") as (_, (n, rho, sigma, zk, vrho, vsigma, edge)):
        c0, c1, c64 = c_index(0), c_index(1), c_index(TILE)
        i0_32, i1_32 = c_int(0, i32()), c_int(1, i32())
        i0_8, i1_8 = c_int(0, i8()), c_int(1, i8())
        f1, f_rlo, f_rhi, f_slo, f_shi = c_f64(1.0), c_f64(2e-15), c_f64(1e50), c_f64(1e-40), c_f64(1e60)
        n_vec = arith.MulIOp(arith.DivSIOp(n, c64).result, c64).result
        r_b, s_b = memref.AllocaOp(m64, [], []).result, memref.AllocaOp(m64, [], []).result
        ok_b, e64 = memref.AllocaOp(m64_i8, [], []).result, memref.AllocaOp(m64_i8, [], []).result

        def _tile(i: ir.Value, any_e: ir.Value):
            def _scan(l: ir.Value, a_ok: ir.Value):
                idx_g = arith.AddIOp(i, l).result
                r, s = memref.LoadOp(rho, [idx_g]).result, memref.LoadOp(sigma, [idx_g]).result
                ok = arith.AndIOp(_in_range(r, f_rlo, f_rhi), _in_range(s, f_slo, f_shi, hi_le=True)).result
                memref.StoreOp(arith.SelectOp(ok, r, f1).result, r_b, [l])
                memref.StoreOp(arith.SelectOp(ok, s, f1).result, s_b, [l])
                memref.StoreOp(arith.SelectOp(ok, i0_8, i1_8).result, ok_b, [l])
                return [arith.OrIOp(a_ok, arith.SelectOp(ok, i1_32, i0_32).result).result]

            any_ok = emit_for(c0, c64, c1, [i0_32], _scan)[0]

            def _do_tile():
                sv_zk, sv_vr, sv_vs = subview_1d(zk, i, TILE), subview_1d(vrho, i, TILE), subview_1d(vsigma, i, TILE)
                res = func.CallOp(
                    [t64, t64, t64, t64_i8], "xc_gga_x_optb86b_unpol_tile64",
                    [to_tensor_restrict(r_b), to_tensor_restrict(s_b),
                     to_tensor_restrict(sv_zk, writable=True), to_tensor_restrict(sv_vr, writable=True),
                     to_tensor_restrict(sv_vs, writable=True), to_tensor_restrict(e64, writable=True)],
                ).results
                for r_v, dst_m in zip(res, (sv_zk, sv_vr, sv_vs, e64)):
                    materialize_in_dest(r_v, dst_m)

                def _merge(l: ir.Value, ae: ir.Value):
                    eb = arith.OrIOp(memref.LoadOp(ok_b, [l]).result, memref.LoadOp(e64, [l]).result).result
                    memref.StoreOp(eb, edge, [arith.AddIOp(i, l).result])
                    return [arith.OrIOp(ae, arith.ExtSIOp(i32(), eb).result).result]

                return emit_for(c0, c64, c1, [any_e], _merge)

            def _all_edge():
                emit_for(c0, c64, c1, [], lambda l: memref.StoreOp(i1_8, edge, [arith.AddIOp(i, l).result]))
                return [i1_32]

            return emit_if(arith.CmpIOp(arith.CmpIPredicate.ne, any_ok, i0_32).result, [i32()], _do_tile, _all_edge)

        any_e = emit_for(c0, n_vec, c64, [i0_32], _tile)[0]
        any_e = emit_for(n_vec, n, c1, [any_e], lambda j, _ae: (memref.StoreOp(i1_8, edge, [j]), [i1_32])[1])[0]
        func.ReturnOp([any_e])

    # 5. xc_fused_optb86b_pw92_unpol_dyn(...) -> i32
    args = [
        index(), f64(), f64(), (m, na), (m, na), (m, na), (m, na),
        (m, wna), (m, wna), i32(), (m, wna), (m, wna), (m, wna), (m, wna), (mi8, wna),
    ]
    with emit_func("xc_fused_optb86b_pw92_unpol_dyn", args, [i32()], pattern="direct_vector") as (_, a):
        n, rho_cut, drho_cut, rho, drx, dry, drz, vxc, f_tot, want_tot, tot_x, tot_y, tot_z, e0_out, edge = a
        c0, c1, c64 = c_index(0), c_index(1), c_index(TILE)
        i0_32, i1_32 = c_int(0, i32()), c_int(1, i32())
        i0_8, i1_8 = c_int(0, i8()), c_int(1, i8())
        z0, f1, f_rlo, f_rhi, f_slo, f_shi = c_f64(0.0), c_f64(1.0), c_f64(2e-15), c_f64(1e50), c_f64(1e-40), c_f64(1e60)
        emit_if(
            arith.CmpIOp(arith.CmpIPredicate.ne, want_tot, i0_32).result, [],
            lambda: emit_for(c0, n, c1, [], lambda j: (
                memref.StoreOp(memref.LoadOp(drx, [j]).result, tot_x, [j]),
                memref.StoreOp(memref.LoadOp(dry, [j]).result, tot_y, [j]),
                memref.StoreOp(memref.LoadOp(drz, [j]).result, tot_z, [j]),
            ) and None),
        )
        n_vec = arith.MulIOp(arith.DivSIOp(n, c64).result, c64).result
        r_s, gx_s, gy_s, gz_s = [memref.AllocaOp(m64, [], []).result for _ in range(4)]
        ok_b, e64 = memref.AllocaOp(m64_i8, [], []).result, memref.AllocaOp(m64_i8, [], []).result

        def _tile(i: ir.Value, any_e: ir.Value):
            def _scan(l: ir.Value, a_act: ir.Value, a_ok: ir.Value):
                idx_g = arith.AddIOp(i, l).result
                r = memref.LoadOp(rho, [idx_g]).result
                gx, gy, gz = memref.LoadOp(drx, [idx_g]).result, memref.LoadOp(dry, [idx_g]).result, memref.LoadOp(drz, [idx_g]).result
                act = arith.CmpFOp(arith.CmpFPredicate.UGT, r, rho_cut).result  # !(r <= rho_cut), NaN-safe
                sig = _norm_sq3(gx, gy, gz)
                ok = arith.AndIOp(act, arith.AndIOp(_in_range(r, f_rlo, f_rhi), _in_range(sig, f_slo, f_shi, hi_le=True)).result).result
                memref.StoreOp(arith.SelectOp(ok, r, f1).result, r_s, [l])
                memref.StoreOp(arith.SelectOp(ok, gx, f1).result, gx_s, [l])
                memref.StoreOp(arith.SelectOp(ok, gy, z0).result, gy_s, [l])
                memref.StoreOp(arith.SelectOp(ok, gz, z0).result, gz_s, [l])
                memref.StoreOp(arith.SelectOp(ok, i0_8, i1_8).result, ok_b, [l])
                return [
                    arith.OrIOp(a_act, arith.SelectOp(act, i1_32, i0_32).result).result,
                    arith.OrIOp(a_ok, arith.SelectOp(ok, i1_32, i0_32).result).result,
                ]

            any_act, any_ok = emit_for(c0, c64, c1, [i0_32, i0_32], _scan)

            def _vac():
                def _z(l: ir.Value) -> None:
                    idx_g = arith.AddIOp(i, l).result
                    memref.StoreOp(z0, vxc, [idx_g])
                    memref.StoreOp(z0, f_tot, [idx_g])
                    memref.StoreOp(z0, e0_out, [idx_g])
                    memref.StoreOp(i0_8, edge, [idx_g])
                emit_for(c0, c64, c1, [], _z)
                return [any_e]

            def _act():
                def _do_tile():
                    sv_e0, sv_v, sv_f = subview_1d(e0_out, i, TILE), subview_1d(vxc, i, TILE), subview_1d(f_tot, i, TILE)
                    res = func.CallOp(
                        [t64, t64, t64, t64_i8], "xc_fused_optb86b_pw92_unpol_tile64",
                        [to_tensor_restrict(r_s), to_tensor_restrict(gx_s), to_tensor_restrict(gy_s), to_tensor_restrict(gz_s),
                         drho_cut, to_tensor_restrict(sv_e0, writable=True), to_tensor_restrict(sv_v, writable=True),
                         to_tensor_restrict(sv_f, writable=True), to_tensor_restrict(e64, writable=True)],
                    ).results
                    for r_v, dst_m in zip(res, (sv_e0, sv_v, sv_f, e64)):
                        materialize_in_dest(r_v, dst_m)

                    def _merge(l: ir.Value, ae: ir.Value):
                        eb = arith.OrIOp(memref.LoadOp(ok_b, [l]).result, memref.LoadOp(e64, [l]).result).result
                        memref.StoreOp(eb, edge, [arith.AddIOp(i, l).result])
                        return [arith.OrIOp(ae, arith.ExtSIOp(i32(), eb).result).result]

                    return emit_for(c0, c64, c1, [any_e], _merge)

                def _all_edge():
                    emit_for(c0, c64, c1, [], lambda l: memref.StoreOp(i1_8, edge, [arith.AddIOp(i, l).result]))
                    return [i1_32]

                return emit_if(arith.CmpIOp(arith.CmpIPredicate.ne, any_ok, i0_32).result, [i32()], _do_tile, _all_edge)

            return emit_if(arith.CmpIOp(arith.CmpIPredicate.eq, any_act, i0_32).result, [i32()], _vac, _act)

        any_e = emit_for(c0, n_vec, c64, [i0_32], _tile)[0]
        any_e = emit_for(n_vec, n, c1, [any_e], lambda j, _ae: (memref.StoreOp(i1_8, edge, [j]), [i1_32])[1])[0]
        func.ReturnOp([any_e])

    # 6. xc_fused_optb86b_pw92_pol_dyn(...) -> i32
    args = [
        index(), f64(), f64(), (m, na), (m, na),
        (m, wna), (m, wna), (m, wna), (m, wna), (m, wna), (m, wna),
        (m, wna), (m, wna), i32(), (m, wna), (m, wna), (m, wna), (m, wna), (mi8, wna),
    ]
    with emit_func("xc_fused_optb86b_pw92_pol_dyn", args, [i32()], pattern="direct_vector") as (_, a):
        n, rho_cut, drho_cut, rhoa, rhob, dra_x, dra_y, dra_z, drb_x, drb_y, drb_z, vxa, vxb, want_tot, tot_x, tot_y, tot_z, e0_out, edge = a
        c0, c1, c64 = c_index(0), c_index(1), c_index(TILE)
        i0_32, i1_32 = c_int(0, i32()), c_int(1, i32())
        i0_8, i1_8 = c_int(0, i8()), c_int(1, i8())
        z0, f1, f_eps = c_f64(0.0), c_f64(1.0), c_f64(2.220446049250313e-12)  # DBL_EPSILON * 1e4
        f_rlo, f_rhi, f_slo, f_shi, f_b = c_f64(1e-15), c_f64(1e50), c_f64(1e-38), c_f64(1e60), c_f64(1e-2)
        emit_if(
            arith.CmpIOp(arith.CmpIPredicate.ne, want_tot, i0_32).result, [],
            lambda: emit_for(c0, n, c1, [], lambda j: (
                memref.StoreOp(arith.AddFOp(memref.LoadOp(dra_x, [j]).result, memref.LoadOp(drb_x, [j]).result).result, tot_x, [j]),
                memref.StoreOp(arith.AddFOp(memref.LoadOp(dra_y, [j]).result, memref.LoadOp(drb_y, [j]).result).result, tot_y, [j]),
                memref.StoreOp(arith.AddFOp(memref.LoadOp(dra_z, [j]).result, memref.LoadOp(drb_z, [j]).result).result, tot_z, [j]),
            ) and None),
        )
        n_vec = arith.MulIOp(arith.DivSIOp(n, c64).result, c64).result
        ra_s, rb_s, saa_s, sbb_s, nda_s, ndb_s, fa_b, fb_b = [memref.AllocaOp(m64, [], []).result for _ in range(8)]
        ok_b, e64 = memref.AllocaOp(m64_i8, [], []).result, memref.AllocaOp(m64_i8, [], []).result

        def _tile(i: ir.Value, any_e: ir.Value):
            def _scan(l: ir.Value, a_act: ir.Value, a_ok: ir.Value):
                idx_g = arith.AddIOp(i, l).result
                ra_in, rb_in = memref.LoadOp(rhoa, [idx_g]).result, memref.LoadOp(rhob, [idx_g]).result
                ax, ay, az = memref.LoadOp(dra_x, [idx_g]).result, memref.LoadOp(dra_y, [idx_g]).result, memref.LoadOp(dra_z, [idx_g]).result
                bx, by, bz = memref.LoadOp(drb_x, [idx_g]).result, memref.LoadOp(drb_y, [idx_g]).result, memref.LoadOp(drb_z, [idx_g]).result
                fin = _is_finite(ra_in, z0)
                for v in (rb_in, ax, ay, az, bx, by, bz):
                    fin = arith.AndIOp(fin, _is_finite(v, z0)).result
                my_ra = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, ra_in, z0).result, ra_in, z0).result
                my_rb = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, rb_in, z0).result, rb_in, z0).result
                act_fin = arith.CmpFOp(arith.CmpFPredicate.OGT, arith.AddFOp(my_ra, my_rb).result, rho_cut).result
                act = arith.OrIOp(arith.XOrIOp(fin, c_int(1, ir.IntegerType.get_signless(1))).result, act_fin).result
                ra = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, my_ra, f_eps).result, my_ra, f_eps).result
                rb = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, my_rb, f_eps).result, my_rb, f_eps).result
                na_raw = mlir_math.SqrtOp(_norm_sq3(ax, ay, az)).result
                nb_raw = mlir_math.SqrtOp(_norm_sq3(bx, by, bz)).result
                nda = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, na_raw, f_eps).result, na_raw, f_eps).result
                ndb = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, nb_raw, f_eps).result, nb_raw, f_eps).result
                saa, sbb = arith.MulFOp(nda, nda).result, arith.MulFOp(ndb, ndb).result
                ok = arith.AndIOp(
                    arith.AndIOp(fin, act_fin).result,
                    arith.AndIOp(
                        arith.AndIOp(_in_range(ra, f_rlo, f_rhi), _in_range(rb, f_rlo, f_rhi)).result,
                        arith.AndIOp(
                            arith.AndIOp(_in_range(saa, f_slo, f_shi, lo_ge=True, hi_le=True), _in_range(sbb, f_slo, f_shi, lo_ge=True, hi_le=True)).result,
                            _beta_ok(ra, rb, f_b),
                        ).result,
                    ).result,
                ).result
                memref.StoreOp(arith.SelectOp(ok, ra, f1).result, ra_s, [l])
                memref.StoreOp(arith.SelectOp(ok, rb, f1).result, rb_s, [l])
                memref.StoreOp(arith.SelectOp(ok, saa, f1).result, saa_s, [l])
                memref.StoreOp(arith.SelectOp(ok, sbb, f1).result, sbb_s, [l])
                memref.StoreOp(arith.SelectOp(ok, nda, f1).result, nda_s, [l])
                memref.StoreOp(arith.SelectOp(ok, ndb, f1).result, ndb_s, [l])
                memref.StoreOp(arith.SelectOp(ok, i0_8, i1_8).result, ok_b, [l])
                return [
                    arith.OrIOp(a_act, arith.SelectOp(act, i1_32, i0_32).result).result,
                    arith.OrIOp(a_ok, arith.SelectOp(ok, i1_32, i0_32).result).result,
                ]

            any_act, any_ok = emit_for(c0, c64, c1, [i0_32, i0_32], _scan)

            def _vac():
                def _z(l: ir.Value) -> None:
                    idx_g = arith.AddIOp(i, l).result
                    for buf in (vxa, vxb, dra_x, dra_y, dra_z, drb_x, drb_y, drb_z, e0_out):
                        memref.StoreOp(z0, buf, [idx_g])
                    memref.StoreOp(i0_8, edge, [idx_g])
                emit_for(c0, c64, c1, [], _z)
                return [any_e]

            def _act():
                def _do_tile():
                    sv_e0, sv_va, sv_vb = subview_1d(e0_out, i, TILE), subview_1d(vxa, i, TILE), subview_1d(vxb, i, TILE)
                    res = func.CallOp(
                        [t64] * 5 + [t64_i8], "xc_fused_optb86b_pw92_pol_tile64",
                        [to_tensor_restrict(ra_s), to_tensor_restrict(rb_s), to_tensor_restrict(saa_s), to_tensor_restrict(sbb_s),
                         to_tensor_restrict(nda_s), to_tensor_restrict(ndb_s), drho_cut,
                         to_tensor_restrict(sv_e0, writable=True), to_tensor_restrict(sv_va, writable=True),
                         to_tensor_restrict(sv_vb, writable=True), to_tensor_restrict(fa_b, writable=True),
                         to_tensor_restrict(fb_b, writable=True), to_tensor_restrict(e64, writable=True)],
                    ).results
                    for r_v, dst_m in zip(res, (sv_e0, sv_va, sv_vb, fa_b, fb_b, e64)):
                        materialize_in_dest(r_v, dst_m)

                    def _merge(l: ir.Value, ae: ir.Value):
                        idx_g = arith.AddIOp(i, l).result
                        eb = arith.OrIOp(memref.LoadOp(ok_b, [l]).result, memref.LoadOp(e64, [l]).result).result
                        memref.StoreOp(eb, edge, [idx_g])
                        is_ok = arith.CmpIOp(arith.CmpIPredicate.eq, eb, i0_8).result

                        def _scale_dr() -> None:
                            fa_v, fb_v = memref.LoadOp(fa_b, [l]).result, memref.LoadOp(fb_b, [l]).result
                            for buf in (dra_x, dra_y, dra_z):
                                memref.StoreOp(arith.MulFOp(memref.LoadOp(buf, [idx_g]).result, fa_v).result, buf, [idx_g])
                            for buf in (drb_x, drb_y, drb_z):
                                memref.StoreOp(arith.MulFOp(memref.LoadOp(buf, [idx_g]).result, fb_v).result, buf, [idx_g])

                        emit_if(is_ok, [], _scale_dr)
                        return [arith.OrIOp(ae, arith.ExtSIOp(i32(), eb).result).result]

                    return emit_for(c0, c64, c1, [any_e], _merge)

                def _all_edge():
                    emit_for(c0, c64, c1, [], lambda l: memref.StoreOp(i1_8, edge, [arith.AddIOp(i, l).result]))
                    return [i1_32]

                return emit_if(arith.CmpIOp(arith.CmpIPredicate.ne, any_ok, i0_32).result, [i32()], _do_tile, _all_edge)

            return emit_if(arith.CmpIOp(arith.CmpIPredicate.eq, any_act, i0_32).result, [i32()], _vac, _act)

        any_e = emit_for(c0, n_vec, c64, [i0_32], _tile)[0]
        any_e = emit_for(n_vec, n, c1, [any_e], lambda j, _ae: (memref.StoreOp(i1_8, edge, [j]), [i1_32])[1])[0]
        func.ReturnOp([any_e])


def build_xc_libxc_kernels(target: Optional[TargetSpec] = None) -> None:
    is_gpu = target is not None and target.kind == "gpu"
    _emit_xc_lda_c_pw_pol_tile(is_gpu)
    _emit_xc_gga_x_optb86b_pol_tile()
    _emit_xc_lda_c_pw_unpol_tile()
    _emit_xc_gga_x_optb86b_unpol_tile()
    _emit_xc_fused_optb86b_pw92_unpol_tile()
    _emit_xc_fused_optb86b_pw92_pol_tile(is_gpu)
    if not is_gpu:
        _emit_cpu_dynamic_libxc_wrappers()


BUILDERS: Dict[str, Callable[[], None]] = {"xc_gga_kernels": build_xc_gga_kernels, "xc_libxc_kernels": build_xc_libxc_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K XC GGA & LibXC MLIR payloads", BUILDERS)
