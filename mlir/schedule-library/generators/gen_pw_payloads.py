#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K distributed FFT / PW transfer kernels."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
_GEN_DIR = str(Path(__file__).resolve().parent)
for _p in (_LIB_DIR, _GEN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlir.ir as ir
from mlir.dialects import arith, func, linalg, math, memref, scf, tensor, vector

from gen_linalg_payloads import emit_add_inplace_tile, emit_scale_tile
from mlir_ir import (
    c_f64, c_index, c_int, emit_1d_vec_loop, emit_for, emit_func, emit_generic, emit_generic_1d, emit_if,
    emit_interleave_2ch, emit_transpose_c128_4x4, emit_transpose_fp64_tile, f64, i32, index,
    map_id, map_proj, memref_t, noalias_attr, run_generator_cli, tensor_t, vec_t, vshuffle,
    writable_noalias_attr,
)
from registry import GRID_MAX_1D, TILE
from schedules import TARGETS, TargetSpec


def extract_c128(z_in: ir.Value, i: ir.Value, c1: ir.Value, c2: ir.Value):
    """Extract (re, im) from interleaved 1D f64 tensor at complex element index `i`."""
    i2 = arith.MulIOp(i, c2).result
    return tensor.ExtractOp(z_in, [i2]).result, tensor.ExtractOp(z_in, [arith.AddIOp(i2, c1).result]).result


def mul_ig_c128(g: ir.Value, zr: ir.Value, zi: ir.Value, *, sign: int = 1):
    """Reciprocal-space Fourier derivative `(sign * i * g) * (zr + i*zi)`.

    sign=+1: (-g * zi, +g * zr)   (PW/XC gradient & divergence)
    sign=-1: (+g * zi, -g * zr)   (vdW -iG dot F divergence)
    """
    if sign >= 0:
        return arith.MulFOp(arith.NegFOp(g).result, zi).result, arith.MulFOp(g, zr).result
    return arith.MulFOp(g, zi).result, arith.MulFOp(arith.NegFOp(g).result, zr).result


def _emit_ray_ig_tile(vec_g: bool, accum: bool) -> None:
    t, t2, tc = tensor_t(TILE), tensor_t(TILE * 2), tensor_t(TILE, 2)
    na, wna = noalias_attr(), writable_noalias_attr()
    name = f"pw_ray_ig_{'vec' if vec_g else 'const'}_{'accum' if accum else 'over'}_tile64"
    args = [(t, na), (t2, na), f64(), (tc, wna)] if vec_g else [(t2, na), f64(), (tc, wna)]

    with emit_func(name, args, [tc], pattern="mem_interleaved") as (_, a):
        c0, c1, c2 = c_index(0), c_index(1), c_index(2)
        e = tensor.EmptyOp([TILE], f64()).result
        if vec_g:
            g_vec, z_in, alpha, z_out = a
            def _prod(g0, _o0, _o1):
                g = arith.MulFOp(g0, alpha).result
                zr, zi = extract_c128(z_in, linalg.IndexOp(0).result, c1, c2)
                return list(mul_ig_c128(g, zr, zi, sign=1))
            re, im = emit_generic_1d([g_vec], [e, e], _prod, role="mem_producer")
        else:
            z_in, g_val, z_out = a
            def _prod(_o0, _o1):
                zr, zi = extract_c128(z_in, linalg.IndexOp(0).result, c1, c2)
                return list(mul_ig_c128(g_val, zr, zi, sign=1))
            re, im = emit_generic_1d([], [e, e], _prod, role="mem_producer")
        func.ReturnOp([emit_interleave_2ch(re, im, z_out, c0, accum=accum)])


def _emit_scale_complex_tile() -> None:
    emit_scale_tile(f"pw_scale_complex_tile{TILE}", tile=TILE * 2)


def _emit_halo_add_tile() -> None:
    emit_add_inplace_tile(f"pw_halo_add_tile{TILE}", tile=TILE)


def _emit_r2c_tile() -> None:
    t, tc, na, wna = tensor_t(TILE), tensor_t(TILE, 2), noalias_attr(), writable_noalias_attr()
    with emit_func("pw_r2c_tile64", [(t, na), (tc, wna)], [tc], pattern="mem_producer_consumer") as (_, (src, dst)):
        c0, zero = c_index(0), c_f64(0.0)
        re = emit_generic_1d([src], [tensor.EmptyOp([TILE], f64()).result], lambda v, _o: v, role="mem_producer")[0]
        res = emit_generic(
            [re], [dst], [map_proj(2, [0]), map_id(2)], ["parallel", "parallel"],
            lambda v, _o: arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, linalg.IndexOp(1).result, c0).result, v, zero).result,
            role="mem_consumer",
        )
        func.ReturnOp(res)


def _emit_c2r_tile() -> None:
    t, t2, na, wna = tensor_t(TILE), tensor_t(TILE * 2), noalias_attr(), writable_noalias_attr()
    with emit_func("pw_c2r_tile64", [(t2, na), (t, wna)], [t], pattern="mem_interleaved") as (_, (src, dst)):
        c2 = c_index(2)
        re = emit_generic_1d([], [tensor.EmptyOp([TILE], f64()).result], lambda _o: tensor.ExtractOp(src, [arith.MulIOp(linalg.IndexOp(0).result, c2).result]).result, role="mem_producer")[0]
        func.ReturnOp(emit_generic_1d([re], [dst], lambda v, _o: v, role="mem_consumer"))


def _emit_pack_pair_tile(scaled: bool) -> None:
    t, tc, na, wna = tensor_t(TILE), tensor_t(TILE, 2), noalias_attr(), writable_noalias_attr()
    name = "pw_pack_pair_scaled_tile64" if scaled else "pw_pack_pair_tile64"
    args = [(t, na)] * (4 if scaled else 2) + [f64(), f64(), (tc, wna)]
    with emit_func(name, args, [tc], pattern="mem_producer_consumer") as (_, a):
        e, c0 = tensor.EmptyOp([TILE], f64()).result, c_index(0)
        if scaled:
            va, vb, ska, skb, sa, sb, dst = a
            re, im = emit_generic_1d(
                [va, vb, ska, skb], [e, e],
                lambda x, y, kx, ky, _o0, _o1: [arith.MulFOp(sa, arith.MulFOp(kx, x).result).result, arith.MulFOp(sb, arith.MulFOp(ky, y).result).result],
                role="mem_producer",
            )
        else:
            va, vb, sa, sb, dst = a
            re, im = emit_generic_1d([va, vb], [e, e], lambda x, y, _o0, _o1: [arith.MulFOp(sa, x).result, arith.MulFOp(sb, y).result], role="mem_producer")
        func.ReturnOp([emit_interleave_2ch(re, im, dst, c0)])


def _emit_unpack_pair_tile(accum: bool) -> None:
    t, t2, na, wna = tensor_t(TILE), tensor_t(TILE * 2), noalias_attr(), writable_noalias_attr()
    name = "pw_unpack_pair_accum_tile64" if accum else "pw_unpack_pair_over_tile64"
    with emit_func(name, [(t2, na), (t, wna), (t, wna)], [t, t], pattern="mem_interleaved") as (_, (src, a_out, b_out)):
        c1, c2, e = c_index(1), c_index(2), tensor.EmptyOp([TILE], f64()).result
        re, im = emit_generic_1d([], [e, e], lambda _o0, _o1: list(extract_c128(src, linalg.IndexOp(0).result, c1, c2)), role="mem_producer")
        body = (lambda vr, vi, oa, ob: [arith.AddFOp(oa, vr).result, arith.AddFOp(ob, vi).result]) if accum else (lambda vr, vi, _oa, _ob: [vr, vi])
        func.ReturnOp(emit_generic_1d([re, im], [a_out, b_out], body, role="mem_consumer"))


def _vload(buf: ir.Value, off: ir.Value, w: int) -> ir.Value:
    return vector.LoadOp(vec_t(w), buf, [off]).result


def _vstore(val: ir.Value, buf: ir.Value, off: ir.Value) -> None:
    vector.StoreOp(val, buf, [off])


def _vsplat(val: ir.Value, w: int) -> ir.Value:
    return vector.SplatOp(vec_t(w), val).result


def _idx_add(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.AddIOp(a, b).result


def _idx_sub(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.SubIOp(a, b).result


def _idx_mul(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.MulIOp(a, b).result


def _idx_min(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.MinSIOp(a, b).result


def _emit_transpose_f64_2d(tw: int) -> None:
    """Cache-blocked 16x16 2D FP64 butterfly transpose with optional src2 sum and dst accum."""
    m = memref_t(GRID_MAX_1D)
    na, wna = noalias_attr(), writable_noalias_attr()
    args = [index(), index(), (m, na), (m, na), i32(), index(), (m, wna), index(), i32()]
    with emit_func("pw_transpose_f64_2d", args, [], pattern="direct_vector") as (_, a):
        nrows, ncols, src1, src2, has_src2, sld, dst, dld, add_dst = a
        c0, c1, c16, ctw = c_index(0), c_index(1), c_index(16), c_index(tw)
        c0_i32 = c_int(0, i32())
        use_s2 = arith.CmpIOp(arith.CmpIPredicate.ne, has_src2, c0_i32).result
        do_add = arith.CmpIOp(arith.CmpIPredicate.ne, add_dst, c0_i32).result

        def _store_scalar(dp_off: ir.Value, val: ir.Value) -> None:
            def _add() -> None:
                cur = memref.LoadOp(dst, [dp_off]).result
                memref.StoreOp(arith.AddFOp(cur, val).result, dst, [dp_off])
            def _ov() -> None:
                memref.StoreOp(val, dst, [dp_off])
            emit_if(do_add, [], _add, _ov)

        def _load_scalar(off: ir.Value) -> ir.Value:
            v1 = memref.LoadOp(src1, [off]).result
            def _s2() -> Sequence[ir.Value]:
                return [arith.AddFOp(v1, memref.LoadOp(src2, [off]).result).result]
            def _no_s2() -> Sequence[ir.Value]:
                return [v1]
            return emit_if(use_s2, [f64()], _s2, _no_s2)[0]

        def _c0_body(c0_v: ir.Value) -> None:
            nc = _idx_min(_idx_sub(ncols, c0_v), c16)
            c_vec_end = _idx_mul(arith.DivSIOp(nc, ctw).result, ctw)

            def _r0_body(r0_v: ir.Value) -> None:
                nr = _idx_min(_idx_sub(nrows, r0_v), c16)
                r_vec_end = _idx_mul(arith.DivSIOp(nr, ctw).result, ctw)

                def _c_vec(c: ir.Value) -> None:
                    sc0 = _idx_mul(_idx_add(c0_v, c), sld)
                    co = _idx_add(c0_v, c)

                    def _r_vec(r: ir.Value) -> None:
                        ro = _idx_add(r0_v, r)
                        rows = []
                        for k in range(tw):
                            off = _idx_add(_idx_add(sc0, _idx_mul(c_index(k), sld)), ro)
                            v1 = _vload(src1, off, tw)
                            def _s2(v1_=v1, off_=off) -> Sequence[ir.Value]:
                                return [arith.AddFOp(v1_, _vload(src2, off_, tw)).result]
                            def _no_s2(v1_=v1) -> Sequence[ir.Value]:
                                return [v1_]
                            rows.append(emit_if(use_s2, [vec_t(tw)], _s2, _no_s2)[0])
                        cols = emit_transpose_fp64_tile(rows, tw)
                        dp0 = _idx_add(_idx_mul(ro, dld), co)
                        for k in range(tw):
                            doff = _idx_add(dp0, _idx_mul(c_index(k), dld))
                            col_k = cols[k]
                            def _add(doff_=doff, ck_=col_k) -> None:
                                _vstore(arith.AddFOp(_vload(dst, doff_, tw), ck_).result, dst, doff_)
                            def _ov(doff_=doff, ck_=col_k) -> None:
                                _vstore(ck_, dst, doff_)
                            emit_if(do_add, [], _add, _ov)

                    emit_for(c0, r_vec_end, ctw, [], _r_vec)

                    def _r_tail(r: ir.Value) -> None:
                        ro = _idx_add(r0_v, r)
                        dp = _idx_add(_idx_mul(ro, dld), co)
                        for k in range(tw):
                            off = _idx_add(_idx_add(sc0, _idx_mul(c_index(k), sld)), ro)
                            _store_scalar(_idx_add(dp, c_index(k)), _load_scalar(off))

                    emit_for(r_vec_end, nr, c1, [], _r_tail)

                emit_for(c0, c_vec_end, ctw, [], _c_vec)

                def _c_tail(c: ir.Value) -> None:
                    co = _idx_add(c0_v, c)
                    sc = _idx_mul(co, sld)
                    def _r_all(r: ir.Value) -> None:
                        ro = _idx_add(r0_v, r)
                        _store_scalar(_idx_add(_idx_mul(ro, dld), co), _load_scalar(_idx_add(sc, ro)))
                    emit_for(c0, nr, c1, [], _r_all)

                emit_for(c_vec_end, nc, c1, [], _c_tail)

            emit_for(c0, nrows, c16, [], _r0_body)

        emit_for(c0, ncols, c16, [], _c0_body)
        func.ReturnOp([])


def _emit_transpose_c128_2d() -> None:
    """Cache-blocked 16x16 2D complex<double> 4x4 butterfly transpose."""
    m = memref_t(GRID_MAX_1D)
    na, wna = noalias_attr(), writable_noalias_attr()
    args = [index(), index(), (m, na), index(), (m, wna), index()]
    with emit_func("pw_transpose_c128_2d", args, [], pattern="direct_vector") as (_, a):
        nrows, ncols, src, sld, dst, dld = a
        c0, c1, c2, c4, c16 = c_index(0), c_index(1), c_index(2), c_index(4), c_index(16)
        sld2, dld2 = _idx_mul(sld, c2), _idx_mul(dld, c2)

        def _c0_body(c0_v: ir.Value) -> None:
            nc = _idx_min(_idx_sub(ncols, c0_v), c16)
            c_vec_end = _idx_mul(arith.DivSIOp(nc, c4).result, c4)

            def _r0_body(r0_v: ir.Value) -> None:
                nr = _idx_min(_idx_sub(nrows, r0_v), c16)
                r_vec_end = _idx_mul(arith.DivSIOp(nr, c4).result, c4)

                def _c_vec(c: ir.Value) -> None:
                    co = _idx_add(c0_v, c)
                    sc0 = _idx_mul(co, sld2)

                    def _r_vec(r: ir.Value) -> None:
                        ro = _idx_add(r0_v, r)
                        ro2 = _idx_mul(ro, c2)
                        rows = [_vload(src, _idx_add(_idx_add(sc0, _idx_mul(c_index(k), sld2)), ro2), 8) for k in range(4)]
                        cols = emit_transpose_c128_4x4(rows)
                        dp0 = _idx_add(_idx_mul(ro, dld2), _idx_mul(co, c2))
                        for k in range(4):
                            _vstore(cols[k], dst, _idx_add(dp0, _idx_mul(c_index(k), dld2)))

                    emit_for(c0, r_vec_end, c4, [], _r_vec)

                    def _r_tail(r: ir.Value) -> None:
                        ro = _idx_add(r0_v, r)
                        ro2 = _idx_mul(ro, c2)
                        dp = _idx_add(_idx_mul(ro, dld2), _idx_mul(co, c2))
                        for k in range(4):
                            soff = _idx_add(_idx_add(sc0, _idx_mul(c_index(k), sld2)), ro2)
                            doff = _idx_add(dp, c_index(2 * k))
                            memref.StoreOp(memref.LoadOp(src, [soff]).result, dst, [doff])
                            memref.StoreOp(memref.LoadOp(src, [_idx_add(soff, c1)]).result, dst, [_idx_add(doff, c1)])

                    emit_for(r_vec_end, nr, c1, [], _r_tail)

                emit_for(c0, c_vec_end, c4, [], _c_vec)

                def _c_tail(c: ir.Value) -> None:
                    co = _idx_add(c0_v, c)
                    sc = _idx_mul(co, sld2)
                    co2 = _idx_mul(co, c2)
                    def _r_all(r: ir.Value) -> None:
                        ro = _idx_add(r0_v, r)
                        soff = _idx_add(sc, _idx_mul(ro, c2))
                        doff = _idx_add(_idx_mul(ro, dld2), co2)
                        memref.StoreOp(memref.LoadOp(src, [soff]).result, dst, [doff])
                        memref.StoreOp(memref.LoadOp(src, [_idx_add(soff, c1)]).result, dst, [_idx_add(doff, c1)])
                    emit_for(c0, nr, c1, [], _r_all)

                emit_for(c_vec_end, nc, c1, [], _c_tail)

            emit_for(c0, nrows, c16, [], _r0_body)

        emit_for(c0, ncols, c16, [], _c0_body)
        func.ReturnOp([])


def _emit_r3d_strip_kernels(tw: int) -> None:
    """Real 3D slab <-> plane strip kernels using target-aware `tw x tw` butterfly transpose."""
    m = memref_t(GRID_MAX_1D)
    na, wna = noalias_attr(), writable_noalias_attr()

    # 1. pw_extract_r3d_strip
    args = [(m, na), index(), index(), index(), index(), index(), index(), (m, wna)]
    with emit_func("pw_extract_r3d_strip", args, [], pattern="direct_vector") as (_, a):
        r3d, nx_loc, ny, nz, x0, bx, ny_pad, r_pl = a
        c0, c1, ctw = c_index(0), c_index(1), c_index(tw)
        plane_sz = _idx_mul(nz, ny_pad)
        ny_nx = _idx_mul(ny, nx_loc)
        bx_vec_end = _idx_mul(arith.DivSIOp(bx, ctw).result, ctw)
        ny_vec_end = _idx_mul(arith.DivSIOp(ny, ctw).result, ctw)

        def _b_vec(b0: ir.Value) -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), _idx_add(x0, b0))
                z_pl = _idx_mul(iz, ny_pad)
                def _y_vec(iy: ir.Value) -> None:
                    rows = [_vload(r3d, _idx_add(zb, _idx_mul(_idx_add(iy, c_index(k)), nx_loc)), tw) for k in range(tw)]
                    cols = emit_transpose_fp64_tile(rows, tw)
                    off = _idx_add(z_pl, iy)
                    for k in range(tw):
                        _vstore(cols[k], r_pl, _idx_add(_idx_mul(_idx_add(b0, c_index(k)), plane_sz), off))
                emit_for(c0, ny_vec_end, ctw, [], _y_vec)
                def _y_tail(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx_loc))
                    off = _idx_add(z_pl, iy)
                    for k in range(tw):
                        v = memref.LoadOp(r3d, [_idx_add(roff, c_index(k))]).result
                        memref.StoreOp(v, r_pl, [_idx_add(_idx_mul(_idx_add(b0, c_index(k)), plane_sz), off)])
                emit_for(ny_vec_end, ny, c1, [], _y_tail)
            emit_for(c0, nz, c1, [], _z)
        emit_for(c0, bx_vec_end, ctw, [], _b_vec)

        def _b_tail(b: ir.Value) -> None:
            pb = _idx_mul(b, plane_sz)
            xb = _idx_add(x0, b)
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), xb)
                z_pl = _idx_add(pb, _idx_mul(iz, ny_pad))
                def _y(iy: ir.Value) -> None:
                    v = memref.LoadOp(r3d, [_idx_add(zb, _idx_mul(iy, nx_loc))]).result
                    memref.StoreOp(v, r_pl, [_idx_add(z_pl, iy)])
                emit_for(c0, ny, c1, [], _y)
            emit_for(c0, nz, c1, [], _z)
        emit_for(bx_vec_end, bx, c1, [], _b_tail)
        func.ReturnOp([])

    # 2. pw_scatter_r3d_strip (mode: 0=store, 1=scale, 2=add)
    args = [(m, na), index(), index(), index(), index(), index(), index(), f64(), i32(), (m, wna)]
    with emit_func("pw_scatter_r3d_strip", args, [], pattern="direct_vector") as (_, a):
        r_pl, nx_loc, ny, nz, x0, bx, ny_pad, scale, mode, r3d = a
        c0, c1, ctw = c_index(0), c_index(1), c_index(tw)
        plane_sz = _idx_mul(nz, ny_pad)
        ny_nx = _idx_mul(ny, nx_loc)
        bx_vec_end = _idx_mul(arith.DivSIOp(bx, ctw).result, ctw)
        ny_vec_end = _idx_mul(arith.DivSIOp(ny, ctw).result, ctw)
        is_scale = arith.CmpIOp(arith.CmpIPredicate.eq, mode, c_int(1, i32())).result
        is_add = arith.CmpIOp(arith.CmpIPredicate.eq, mode, c_int(2, i32())).result
        vscale = _vsplat(scale, tw)

        def _store_v(off: ir.Value, val: ir.Value) -> None:
            def _do_add() -> None:
                _vstore(arith.AddFOp(_vload(r3d, off, tw), val).result, r3d, off)
            def _not_add() -> None:
                def _do_sc() -> None:
                    _vstore(arith.MulFOp(val, vscale).result, r3d, off)
                def _do_ov() -> None:
                    _vstore(val, r3d, off)
                emit_if(is_scale, [], _do_sc, _do_ov)
            emit_if(is_add, [], _do_add, _not_add)

        def _store_s(off: ir.Value, val: ir.Value) -> None:
            def _do_add() -> None:
                memref.StoreOp(arith.AddFOp(memref.LoadOp(r3d, [off]).result, val).result, r3d, [off])
            def _not_add() -> None:
                def _do_sc() -> None:
                    memref.StoreOp(arith.MulFOp(val, scale).result, r3d, [off])
                def _do_ov() -> None:
                    memref.StoreOp(val, r3d, [off])
                emit_if(is_scale, [], _do_sc, _do_ov)
            emit_if(is_add, [], _do_add, _not_add)

        def _b_vec(b0: ir.Value) -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), _idx_add(x0, b0))
                z_pl = _idx_mul(iz, ny_pad)
                def _y_vec(iy: ir.Value) -> None:
                    off = _idx_add(z_pl, iy)
                    rows = [_vload(r_pl, _idx_add(_idx_mul(_idx_add(b0, c_index(k)), plane_sz), off), tw) for k in range(tw)]
                    cols = emit_transpose_fp64_tile(rows, tw)
                    for k in range(tw):
                        _store_v(_idx_add(zb, _idx_mul(_idx_add(iy, c_index(k)), nx_loc)), cols[k])
                emit_for(c0, ny_vec_end, ctw, [], _y_vec)
                def _y_tail(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx_loc))
                    off = _idx_add(z_pl, iy)
                    for k in range(tw):
                        v = memref.LoadOp(r_pl, [_idx_add(_idx_mul(_idx_add(b0, c_index(k)), plane_sz), off)]).result
                        _store_s(_idx_add(roff, c_index(k)), v)
                emit_for(ny_vec_end, ny, c1, [], _y_tail)
            emit_for(c0, nz, c1, [], _z)
        emit_for(c0, bx_vec_end, ctw, [], _b_vec)

        def _b_tail(b: ir.Value) -> None:
            pb = _idx_mul(b, plane_sz)
            xb = _idx_add(x0, b)
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), xb)
                z_pl = _idx_add(pb, _idx_mul(iz, ny_pad))
                def _y(iy: ir.Value) -> None:
                    v = memref.LoadOp(r_pl, [_idx_add(z_pl, iy)]).result
                    _store_s(_idx_add(zb, _idx_mul(iy, nx_loc)), v)
                emit_for(c0, ny, c1, [], _y)
            emit_for(c0, nz, c1, [], _z)
        emit_for(bx_vec_end, bx, c1, [], _b_tail)
        func.ReturnOp([])

    # 3. pw_extract_r3d_strip_div_post (replaces pw_xc_ray_ops.hpp)
    args = [i32(), f64(), (m, wna), (m, na), (m, na), index(), index(), index(), index(), index(), index(), (m, wna)]
    with emit_func("pw_extract_r3d_strip_div_post", args, [], pattern="direct_vector") as (_, a):
        is_first, cut, dt, nt, drho, nx_loc, ny, nz, x0, bx, ny_pad, r_pl = a
        c0, c1, ctw = c_index(0), c_index(1), c_index(tw)
        plane_sz = _idx_mul(nz, ny_pad)
        ny_nx = _idx_mul(ny, nx_loc)
        bx_vec_end = _idx_mul(arith.DivSIOp(bx, ctw).result, ctw)
        ny_vec_end = _idx_mul(arith.DivSIOp(ny, ctw).result, ctw)
        first_b = arith.CmpIOp(arith.CmpIPredicate.ne, is_first, c_int(0, i32())).result
        vcut = _vsplat(cut, tw)

        def _eval_s(roff: ir.Value) -> ir.Value:
            ft0 = memref.LoadOp(dt, [roff]).result
            def _f1() -> Sequence[ir.Value]:
                nv = memref.LoadOp(nt, [roff]).result
                den = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, nv, cut).result, nv, cut).result
                ft = arith.DivFOp(arith.NegFOp(ft0).result, den).result
                memref.StoreOp(ft, dt, [roff])
                return [ft]
            def _f0() -> Sequence[ir.Value]:
                return [ft0]
            ft = emit_if(first_b, [f64()], _f1, _f0)[0]
            return arith.MulFOp(ft, memref.LoadOp(drho, [roff]).result).result

        def _b_vec(b0: ir.Value) -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), _idx_add(x0, b0))
                z_pl = _idx_mul(iz, ny_pad)
                def _y_vec(iy: ir.Value) -> None:
                    rows = []
                    for k in range(tw):
                        roff = _idx_add(zb, _idx_mul(_idx_add(iy, c_index(k)), nx_loc))
                        vft0 = _vload(dt, roff, tw)
                        def _f1(vft0_=vft0, roff_=roff) -> Sequence[ir.Value]:
                            vn = _vload(nt, roff_, tw)
                            den = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, vn, vcut).result, vn, vcut).result
                            vft = arith.DivFOp(arith.NegFOp(vft0_).result, den).result
                            _vstore(vft, dt, roff_)
                            return [vft]
                        def _f0(vft0_=vft0) -> Sequence[ir.Value]:
                            return [vft0_]
                        vft = emit_if(first_b, [vec_t(tw)], _f1, _f0)[0]
                        rows.append(arith.MulFOp(vft, _vload(drho, roff, tw)).result)
                    cols = emit_transpose_fp64_tile(rows, tw)
                    off = _idx_add(z_pl, iy)
                    for k in range(tw):
                        _vstore(cols[k], r_pl, _idx_add(_idx_mul(_idx_add(b0, c_index(k)), plane_sz), off))
                emit_for(c0, ny_vec_end, ctw, [], _y_vec)
                def _y_tail(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx_loc))
                    off = _idx_add(z_pl, iy)
                    for k in range(tw):
                        memref.StoreOp(_eval_s(_idx_add(roff, c_index(k))), r_pl, [_idx_add(_idx_mul(_idx_add(b0, c_index(k)), plane_sz), off)])
                emit_for(ny_vec_end, ny, c1, [], _y_tail)
            emit_for(c0, nz, c1, [], _z)
        emit_for(c0, bx_vec_end, ctw, [], _b_vec)

        def _b_tail(b: ir.Value) -> None:
            pb = _idx_mul(b, plane_sz)
            xb = _idx_add(x0, b)
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), xb)
                z_pl = _idx_add(pb, _idx_mul(iz, ny_pad))
                def _y(iy: ir.Value) -> None:
                    memref.StoreOp(_eval_s(_idx_add(zb, _idx_mul(iy, nx_loc))), r_pl, [_idx_add(z_pl, iy)])
                emit_for(c0, ny, c1, [], _y)
            emit_for(c0, nz, c1, [], _z)
        emit_for(bx_vec_end, bx, c1, [], _b_tail)
        func.ReturnOp([])

    # 4. pw_scatter_r3d_strip_grad_norm (replaces pw_xc_ray_ops.hpp)
    args = [
        (m, na), index(), index(), index(), index(), index(), index(),
        (m, wna), (m, na), (m, na), (m, wna), i32(), (m, wna), (m, wna), (m, wna),
    ]
    with emit_func("pw_scatter_r3d_strip_grad_norm", args, [], pattern="direct_vector") as (_, a):
        r_pl, nx_loc, ny, nz, x0, bx, ny_pad, dz, dx, dy, norm_drho, has_tot, tx, ty, tz = a
        c0, c1, ctw = c_index(0), c_index(1), c_index(tw)
        plane_sz = _idx_mul(nz, ny_pad)
        ny_nx = _idx_mul(ny, nx_loc)
        bx_vec_end = _idx_mul(arith.DivSIOp(bx, ctw).result, ctw)
        ny_vec_end = _idx_mul(arith.DivSIOp(ny, ctw).result, ctw)
        tot_b = arith.CmpIOp(arith.CmpIPredicate.ne, has_tot, c_int(0, i32())).result

        def _store_s(roff: ir.Value, vz: ir.Value) -> None:
            vx = memref.LoadOp(dx, [roff]).result
            vy = memref.LoadOp(dy, [roff]).result
            memref.StoreOp(vz, dz, [roff])
            sq = arith.AddFOp(arith.AddFOp(arith.MulFOp(vx, vx).result, arith.MulFOp(vy, vy).result).result, arith.MulFOp(vz, vz).result).result
            memref.StoreOp(math.SqrtOp(sq).result, norm_drho, [roff])
            def _wt() -> None:
                memref.StoreOp(vx, tx, [roff])
                memref.StoreOp(vy, ty, [roff])
                memref.StoreOp(vz, tz, [roff])
            emit_if(tot_b, [], _wt, None)

        def _b_vec(b0: ir.Value) -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), _idx_add(x0, b0))
                z_pl = _idx_mul(iz, ny_pad)
                def _y_vec(iy: ir.Value) -> None:
                    off = _idx_add(z_pl, iy)
                    rows = [_vload(r_pl, _idx_add(_idx_mul(_idx_add(b0, c_index(k)), plane_sz), off), tw) for k in range(tw)]
                    cols = emit_transpose_fp64_tile(rows, tw)
                    for k in range(tw):
                        roff = _idx_add(zb, _idx_mul(_idx_add(iy, c_index(k)), nx_loc))
                        vz = cols[k]
                        vx = _vload(dx, roff, tw)
                        vy = _vload(dy, roff, tw)
                        _vstore(vz, dz, roff)
                        sq = arith.AddFOp(arith.AddFOp(arith.MulFOp(vx, vx).result, arith.MulFOp(vy, vy).result).result, arith.MulFOp(vz, vz).result).result
                        _vstore(math.SqrtOp(sq).result, norm_drho, roff)
                        def _wt(roff_=roff, vx_=vx, vy_=vy, vz_=vz) -> None:
                            _vstore(vx_, tx, roff_)
                            _vstore(vy_, ty, roff_)
                            _vstore(vz_, tz, roff_)
                        emit_if(tot_b, [], _wt, None)
                emit_for(c0, ny_vec_end, ctw, [], _y_vec)
                def _y_tail(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx_loc))
                    off = _idx_add(z_pl, iy)
                    for k in range(tw):
                        vz = memref.LoadOp(r_pl, [_idx_add(_idx_mul(_idx_add(b0, c_index(k)), plane_sz), off)]).result
                        _store_s(_idx_add(roff, c_index(k)), vz)
                emit_for(ny_vec_end, ny, c1, [], _y_tail)
            emit_for(c0, nz, c1, [], _z)
        emit_for(c0, bx_vec_end, ctw, [], _b_vec)

        def _b_tail(b: ir.Value) -> None:
            pb = _idx_mul(b, plane_sz)
            xb = _idx_add(x0, b)
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), xb)
                z_pl = _idx_add(pb, _idx_mul(iz, ny_pad))
                def _y(iy: ir.Value) -> None:
                    vz = memref.LoadOp(r_pl, [_idx_add(z_pl, iy)]).result
                    _store_s(_idx_add(zb, _idx_mul(iy, nx_loc)), vz)
                emit_for(c0, ny, c1, [], _y)
            emit_for(c0, nz, c1, [], _z)
        emit_for(bx_vec_end, bx, c1, [], _b_tail)
        func.ReturnOp([])


def _emit_c3d_and_pair_strip_kernels() -> None:
    """Complex 3D slab & spin-pair UKS strip kernels using 4x4 C128 butterfly transpose."""
    m = memref_t(GRID_MAX_1D)
    na, wna = noalias_attr(), writable_noalias_attr()
    interleave_4 = (0, 4, 1, 5, 2, 6, 3, 7)
    deint_re = (0, 2, 4, 6)
    deint_im = (1, 3, 5, 7)

    # 1. pw_extract_c3d_strip
    args = [(m, na), index(), index(), index(), index(), index(), index(), (m, wna)]
    with emit_func("pw_extract_c3d_strip", args, [], pattern="direct_vector") as (_, a):
        c3d, nx_loc, ny, nz, x0, bx, ny_pad, c_pl = a
        c0, c1, c2, c4 = c_index(0), c_index(1), c_index(2), c_index(4)
        plane_d = _idx_mul(c2, _idx_mul(nz, ny_pad))
        ny_nx = _idx_mul(ny, nx_loc)
        nx2 = _idx_mul(nx_loc, c2)
        is_b4 = arith.CmpIOp(arith.CmpIPredicate.eq, bx, c4).result
        ny_vec_end = _idx_mul(arith.DivSIOp(ny, c4).result, c4)

        def _fast4() -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_mul(c2, _idx_add(_idx_mul(iz, ny_nx), x0))
                z_pl = _idx_mul(c2, _idx_mul(iz, ny_pad))
                def _y_vec(iy: ir.Value) -> None:
                    rows = [_vload(c3d, _idx_add(zb, _idx_mul(_idx_add(iy, c_index(k)), nx2)), 8) for k in range(4)]
                    cols = emit_transpose_c128_4x4(rows)
                    off = _idx_add(z_pl, _idx_mul(iy, c2))
                    for k in range(4):
                        _vstore(cols[k], c_pl, _idx_add(_idx_mul(c_index(k), plane_d), off))
                emit_for(c0, ny_vec_end, c4, [], _y_vec)
                def _y_tail(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx2))
                    off = _idx_add(z_pl, _idx_mul(iy, c2))
                    for k in range(4):
                        doff = _idx_add(_idx_mul(c_index(k), plane_d), off)
                        memref.StoreOp(memref.LoadOp(c3d, [_idx_add(roff, c_index(2 * k))]).result, c_pl, [doff])
                        memref.StoreOp(memref.LoadOp(c3d, [_idx_add(roff, c_index(2 * k + 1))]).result, c_pl, [_idx_add(doff, c1)])
                emit_for(ny_vec_end, ny, c1, [], _y_tail)
            emit_for(c0, nz, c1, [], _z)

        def _slow() -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_mul(c2, _idx_add(_idx_mul(iz, ny_nx), x0))
                z_pl = _idx_mul(c2, _idx_mul(iz, ny_pad))
                def _y(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx2))
                    off = _idx_add(z_pl, _idx_mul(iy, c2))
                    def _b(b: ir.Value) -> None:
                        b2 = _idx_mul(b, c2)
                        doff = _idx_add(_idx_mul(b, plane_d), off)
                        memref.StoreOp(memref.LoadOp(c3d, [_idx_add(roff, b2)]).result, c_pl, [doff])
                        memref.StoreOp(memref.LoadOp(c3d, [_idx_add(_idx_add(roff, b2), c1)]).result, c_pl, [_idx_add(doff, c1)])
                    emit_for(c0, bx, c1, [], _b)
                emit_for(c0, ny, c1, [], _y)
            emit_for(c0, nz, c1, [], _z)

        emit_if(is_b4, [], _fast4, _slow)
        func.ReturnOp([])

    # 2. pw_scatter_c3d_strip
    args = [(m, na), index(), index(), index(), index(), index(), index(), (m, wna)]
    with emit_func("pw_scatter_c3d_strip", args, [], pattern="direct_vector") as (_, a):
        c_pl, nx_loc, ny, nz, x0, bx, ny_pad, c3d = a
        c0, c1, c2, c4 = c_index(0), c_index(1), c_index(2), c_index(4)
        plane_d = _idx_mul(c2, _idx_mul(nz, ny_pad))
        ny_nx = _idx_mul(ny, nx_loc)
        nx2 = _idx_mul(nx_loc, c2)
        is_b4 = arith.CmpIOp(arith.CmpIPredicate.eq, bx, c4).result
        ny_vec_end = _idx_mul(arith.DivSIOp(ny, c4).result, c4)

        def _fast4() -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_mul(c2, _idx_add(_idx_mul(iz, ny_nx), x0))
                z_pl = _idx_mul(c2, _idx_mul(iz, ny_pad))
                def _y_vec(iy: ir.Value) -> None:
                    off = _idx_add(z_pl, _idx_mul(iy, c2))
                    rows = [_vload(c_pl, _idx_add(_idx_mul(c_index(k), plane_d), off), 8) for k in range(4)]
                    cols = emit_transpose_c128_4x4(rows)
                    for k in range(4):
                        _vstore(cols[k], c3d, _idx_add(zb, _idx_mul(_idx_add(iy, c_index(k)), nx2)))
                emit_for(c0, ny_vec_end, c4, [], _y_vec)
                def _y_tail(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx2))
                    off = _idx_add(z_pl, _idx_mul(iy, c2))
                    for k in range(4):
                        soff = _idx_add(_idx_mul(c_index(k), plane_d), off)
                        memref.StoreOp(memref.LoadOp(c_pl, [soff]).result, c3d, [_idx_add(roff, c_index(2 * k))])
                        memref.StoreOp(memref.LoadOp(c_pl, [_idx_add(soff, c1)]).result, c3d, [_idx_add(roff, c_index(2 * k + 1))])
                emit_for(ny_vec_end, ny, c1, [], _y_tail)
            emit_for(c0, nz, c1, [], _z)

        def _slow() -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_mul(c2, _idx_add(_idx_mul(iz, ny_nx), x0))
                z_pl = _idx_mul(c2, _idx_mul(iz, ny_pad))
                def _y(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx2))
                    off = _idx_add(z_pl, _idx_mul(iy, c2))
                    def _b(b: ir.Value) -> None:
                        b2 = _idx_mul(b, c2)
                        soff = _idx_add(_idx_mul(b, plane_d), off)
                        memref.StoreOp(memref.LoadOp(c_pl, [soff]).result, c3d, [_idx_add(roff, b2)])
                        memref.StoreOp(memref.LoadOp(c_pl, [_idx_add(soff, c1)]).result, c3d, [_idx_add(_idx_add(roff, b2), c1)])
                    emit_for(c0, bx, c1, [], _b)
                emit_for(c0, ny, c1, [], _y)
            emit_for(c0, nz, c1, [], _z)

        emit_if(is_b4, [], _fast4, _slow)
        func.ReturnOp([])

    def _emit_pair_fw_shell(name: str, extra_args, make_vec_pair, make_scalar_pair) -> None:
        args = [*extra_args, index(), index(), index(), index(), index(), index(), (m, wna)]
        with emit_func(name, args, [], pattern="direct_vector") as (_, a):
            n_ex = len(extra_args)
            ex = a[:n_ex]
            nx_loc, ny, nz, x0, bx, ny_pad, c_pl = a[n_ex:]
            c0, c1, c2, c4 = c_index(0), c_index(1), c_index(2), c_index(4)
            plane_d = _idx_mul(c2, _idx_mul(nz, ny_pad))
            ny_nx = _idx_mul(ny, nx_loc)
            is_b4 = arith.CmpIOp(arith.CmpIPredicate.eq, bx, c4).result
            ny_vec_end = _idx_mul(arith.DivSIOp(ny, c4).result, c4)

            def _fast4() -> None:
                def _z(iz: ir.Value) -> None:
                    zb = _idx_add(_idx_mul(iz, ny_nx), x0)
                    z_pl = _idx_mul(c2, _idx_mul(iz, ny_pad))
                    def _y_vec(iy: ir.Value) -> None:
                        rows = []
                        for k in range(4):
                            roff = _idx_add(zb, _idx_mul(_idx_add(iy, c_index(k)), nx_loc))
                            va, vb = make_vec_pair(ex, roff)
                            rows.append(vshuffle(va, vb, interleave_4))
                        cols = emit_transpose_c128_4x4(rows)
                        off = _idx_add(z_pl, _idx_mul(iy, c2))
                        for k in range(4):
                            _vstore(cols[k], c_pl, _idx_add(_idx_mul(c_index(k), plane_d), off))
                    emit_for(c0, ny_vec_end, c4, [], _y_vec)
                    def _y_tail(iy: ir.Value) -> None:
                        roff = _idx_add(zb, _idx_mul(iy, nx_loc))
                        off = _idx_add(z_pl, _idx_mul(iy, c2))
                        for k in range(4):
                            re, im = make_scalar_pair(ex, _idx_add(roff, c_index(k)))
                            doff = _idx_add(_idx_mul(c_index(k), plane_d), off)
                            memref.StoreOp(re, c_pl, [doff])
                            memref.StoreOp(im, c_pl, [_idx_add(doff, c1)])
                    emit_for(ny_vec_end, ny, c1, [], _y_tail)
                emit_for(c0, nz, c1, [], _z)

            def _slow() -> None:
                def _z(iz: ir.Value) -> None:
                    zb = _idx_add(_idx_mul(iz, ny_nx), x0)
                    z_pl = _idx_mul(c2, _idx_mul(iz, ny_pad))
                    def _y(iy: ir.Value) -> None:
                        roff = _idx_add(zb, _idx_mul(iy, nx_loc))
                        off = _idx_add(z_pl, _idx_mul(iy, c2))
                        def _b(b: ir.Value) -> None:
                            re, im = make_scalar_pair(ex, _idx_add(roff, b))
                            doff = _idx_add(_idx_mul(b, plane_d), off)
                            memref.StoreOp(re, c_pl, [doff])
                            memref.StoreOp(im, c_pl, [_idx_add(doff, c1)])
                        emit_for(c0, bx, c1, [], _b)
                    emit_for(c0, ny, c1, [], _y)
                emit_for(c0, nz, c1, [], _z)

            emit_if(is_b4, [], _fast4, _slow)
            func.ReturnOp([])

    # 3. pw_pair_yz_fw_strip
    _emit_pair_fw_shell(
        "pw_pair_yz_fw_strip",
        [(m, na), (m, na), f64(), f64()],
        lambda ex, r: (
            arith.MulFOp(_vload(ex[0], r, 4), _vsplat(ex[2], 4)).result,
            arith.MulFOp(_vload(ex[1], r, 4), _vsplat(ex[3], 4)).result,
        ),
        lambda ex, r: (
            arith.MulFOp(memref.LoadOp(ex[0], [r]).result, ex[2]).result,
            arith.MulFOp(memref.LoadOp(ex[1], [r]).result, ex[3]).result,
        ),
    )

    # 4. pw_pair_scaled_yz_fw_strip
    _emit_pair_fw_shell(
        "pw_pair_scaled_yz_fw_strip",
        [(m, na), (m, na), (m, na), (m, na), f64(), f64()],
        lambda ex, r: (
            arith.MulFOp(_vsplat(ex[4], 4), arith.MulFOp(_vload(ex[2], r, 4), _vload(ex[0], r, 4)).result).result,
            arith.MulFOp(_vsplat(ex[5], 4), arith.MulFOp(_vload(ex[3], r, 4), _vload(ex[1], r, 4)).result).result,
        ),
        lambda ex, r: (
            arith.MulFOp(ex[4], arith.MulFOp(memref.LoadOp(ex[2], [r]).result, memref.LoadOp(ex[0], [r]).result).result).result,
            arith.MulFOp(ex[5], arith.MulFOp(memref.LoadOp(ex[3], [r]).result, memref.LoadOp(ex[1], [r]).result).result).result,
        ),
    )

    # 5. pw_xc_div_post_yz_fw_strip
    def _div_post_vec(ex, r):
        is_first, has_tot, cut, da, na_, db, nb_, dt, nt_, dra, drb = ex
        c0_i32 = c_int(0, i32())
        first_b = arith.CmpIOp(arith.CmpIPredicate.ne, is_first, c0_i32).result
        tot_b = arith.CmpIOp(arith.CmpIPredicate.ne, has_tot, c0_i32).result
        vcut = _vsplat(cut, 4)

        def _upd(d_buf, n_buf):
            vf0 = _vload(d_buf, r, 4)
            def _f1() -> Sequence[ir.Value]:
                vn = _vload(n_buf, r, 4)
                den = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, vn, vcut).result, vn, vcut).result
                vf = arith.DivFOp(arith.NegFOp(vf0).result, den).result
                _vstore(vf, d_buf, r)
                return [vf]
            return emit_if(first_b, [vec_t(4)], _f1, lambda: [vf0])[0]

        vfa, vfb = _upd(da, na_), _upd(db, nb_)
        vva, vvb = _vload(dra, r, 4), _vload(drb, r, 4)
        vre = arith.MulFOp(vfa, vva).result
        vim = arith.MulFOp(vfb, vvb).result

        def _t1() -> Sequence[ir.Value]:
            vft = _upd(dt, nt_)
            vtt = arith.MulFOp(vft, arith.AddFOp(vva, vvb).result).result
            return [arith.AddFOp(vre, vtt).result, arith.AddFOp(vim, vtt).result]
        res = emit_if(tot_b, [vec_t(4), vec_t(4)], _t1, lambda: [vre, vim])
        return res[0], res[1]

    def _div_post_scalar(ex, r):
        is_first, has_tot, cut, da, na_, db, nb_, dt, nt_, dra, drb = ex
        c0_i32 = c_int(0, i32())
        first_b = arith.CmpIOp(arith.CmpIPredicate.ne, is_first, c0_i32).result
        tot_b = arith.CmpIOp(arith.CmpIPredicate.ne, has_tot, c0_i32).result

        def _upd(d_buf, n_buf):
            f0 = memref.LoadOp(d_buf, [r]).result
            def _f1() -> Sequence[ir.Value]:
                nv = memref.LoadOp(n_buf, [r]).result
                den = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, nv, cut).result, nv, cut).result
                fv = arith.DivFOp(arith.NegFOp(f0).result, den).result
                memref.StoreOp(fv, d_buf, [r])
                return [fv]
            return emit_if(first_b, [f64()], _f1, lambda: [f0])[0]

        fa, fb = _upd(da, na_), _upd(db, nb_)
        va, vb = memref.LoadOp(dra, [r]).result, memref.LoadOp(drb, [r]).result
        re = arith.MulFOp(fa, va).result
        im = arith.MulFOp(fb, vb).result

        def _t1() -> Sequence[ir.Value]:
            ft = _upd(dt, nt_)
            tt = arith.MulFOp(ft, arith.AddFOp(va, vb).result).result
            return [arith.AddFOp(re, tt).result, arith.AddFOp(im, tt).result]
        res = emit_if(tot_b, [f64(), f64()], _t1, lambda: [re, im])
        return res[0], res[1]

    _emit_pair_fw_shell(
        "pw_xc_div_post_yz_fw_strip",
        [i32(), i32(), f64(), (m, wna), (m, na), (m, wna), (m, na), (m, wna), (m, na), (m, na), (m, na)],
        _div_post_vec,
        _div_post_scalar,
    )

    # 6. pw_pair_yz_bw_strip
    args = [(m, na), index(), index(), index(), index(), index(), index(), i32(), (m, wna), (m, wna)]
    with emit_func("pw_pair_yz_bw_strip", args, [], pattern="direct_vector") as (_, args_v):
        c_pl, nx_loc, ny, nz, x0, bx, ny_pad, add_mode, out_a, out_b = args_v
        c0, c1, c2, c4 = c_index(0), c_index(1), c_index(2), c_index(4)
        plane_d = _idx_mul(c2, _idx_mul(nz, ny_pad))
        ny_nx = _idx_mul(ny, nx_loc)
        is_b4 = arith.CmpIOp(arith.CmpIPredicate.eq, bx, c4).result
        do_add = arith.CmpIOp(arith.CmpIPredicate.ne, add_mode, c_int(0, i32())).result
        ny_vec_end = _idx_mul(arith.DivSIOp(ny, c4).result, c4)

        def _store_pair_s(roff: ir.Value, re: ir.Value, im: ir.Value) -> None:
            def _add() -> None:
                memref.StoreOp(arith.AddFOp(memref.LoadOp(out_a, [roff]).result, re).result, out_a, [roff])
                memref.StoreOp(arith.AddFOp(memref.LoadOp(out_b, [roff]).result, im).result, out_b, [roff])
            def _ov() -> None:
                memref.StoreOp(re, out_a, [roff])
                memref.StoreOp(im, out_b, [roff])
            emit_if(do_add, [], _add, _ov)

        def _fast4() -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), x0)
                z_pl = _idx_mul(c2, _idx_mul(iz, ny_pad))
                def _y_vec(iy: ir.Value) -> None:
                    off = _idx_add(z_pl, _idx_mul(iy, c2))
                    rows = [_vload(c_pl, _idx_add(_idx_mul(c_index(k), plane_d), off), 8) for k in range(4)]
                    cols = emit_transpose_c128_4x4(rows)
                    for k in range(4):
                        roff = _idx_add(zb, _idx_mul(_idx_add(iy, c_index(k)), nx_loc))
                        va = vshuffle(cols[k], cols[k], deint_re)
                        vb = vshuffle(cols[k], cols[k], deint_im)
                        def _add(roff_=roff, va_=va, vb_=vb) -> None:
                            _vstore(arith.AddFOp(_vload(out_a, roff_, 4), va_).result, out_a, roff_)
                            _vstore(arith.AddFOp(_vload(out_b, roff_, 4), vb_).result, out_b, roff_)
                        def _ov(roff_=roff, va_=va, vb_=vb) -> None:
                            _vstore(va_, out_a, roff_)
                            _vstore(vb_, out_b, roff_)
                        emit_if(do_add, [], _add, _ov)
                emit_for(c0, ny_vec_end, c4, [], _y_vec)
                def _y_tail(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx_loc))
                    off = _idx_add(z_pl, _idx_mul(iy, c2))
                    for k in range(4):
                        soff = _idx_add(_idx_mul(c_index(k), plane_d), off)
                        _store_pair_s(_idx_add(roff, c_index(k)), memref.LoadOp(c_pl, [soff]).result, memref.LoadOp(c_pl, [_idx_add(soff, c1)]).result)
                emit_for(ny_vec_end, ny, c1, [], _y_tail)
            emit_for(c0, nz, c1, [], _z)

        def _slow() -> None:
            def _z(iz: ir.Value) -> None:
                zb = _idx_add(_idx_mul(iz, ny_nx), x0)
                z_pl = _idx_mul(c2, _idx_mul(iz, ny_pad))
                def _y(iy: ir.Value) -> None:
                    roff = _idx_add(zb, _idx_mul(iy, nx_loc))
                    off = _idx_add(z_pl, _idx_mul(iy, c2))
                    def _b(b: ir.Value) -> None:
                        soff = _idx_add(_idx_mul(b, plane_d), off)
                        _store_pair_s(_idx_add(roff, b), memref.LoadOp(c_pl, [soff]).result, memref.LoadOp(c_pl, [_idx_add(soff, c1)]).result)
                    emit_for(c0, bx, c1, [], _b)
                emit_for(c0, ny, c1, [], _y)
            emit_for(c0, nz, c1, [], _z)

        emit_if(is_b4, [], _fast4, _slow)
        func.ReturnOp([])


def _emit_cpu_dynamic_pw_kernels() -> None:
    """Dynamic-length CPU PW real/complex pack, unpack, and i*G derivative kernels."""
    m = memref_t(GRID_MAX_1D)
    na, wna = noalias_attr(), writable_noalias_attr()
    inter_4 = (0, 4, 1, 5, 2, 6, 3, 7)
    deint_re = (0, 2, 4, 6)
    deint_im = (1, 3, 5, 7)

    # 1. pw_r2c(n, src, dst_ri)
    with emit_func("pw_r2c", [index(), (m, na), (m, wna)], [], pattern="direct_vector") as (_, (n, src, dst)):
        c1, c2 = c_index(1), c_index(2)
        v0 = _vsplat(c_f64(0.0), 4)
        z0 = c_f64(0.0)
        emit_1d_vec_loop(
            n, 4,
            lambda i: _vstore(vshuffle(_vload(src, i, 4), v0, inter_4), dst, _idx_mul(i, c2)),
            lambda i: (
                memref.StoreOp(memref.LoadOp(src, [i]).result, dst, [_idx_mul(i, c2)]),
                memref.StoreOp(z0, dst, [_idx_add(_idx_mul(i, c2), c1)]),
            ) and None,
        )
        func.ReturnOp([])

    # 2. pw_c2r(n, src_ri, dst)
    with emit_func("pw_c2r", [index(), (m, na), (m, wna)], [], pattern="direct_vector") as (_, (n, src, dst)):
        c2 = c_index(2)
        emit_1d_vec_loop(
            n, 4,
            lambda i: _vstore(vshuffle(_vload(src, _idx_mul(i, c2), 8), _vload(src, _idx_mul(i, c2), 8), deint_re), dst, i),
            lambda i: memref.StoreOp(memref.LoadOp(src, [_idx_mul(i, c2)]).result, dst, [i]),
        )
        func.ReturnOp([])

    # 3. pw_pack_pair(n, a, b, sa, sb, dst_ri)
    with emit_func("pw_pack_pair", [index(), (m, na), (m, na), f64(), f64(), (m, wna)], [], pattern="direct_vector") as (_, (n, a, b, sa, sb, dst)):
        c1, c2 = c_index(1), c_index(2)
        vsa, vsb = _vsplat(sa, 4), _vsplat(sb, 4)
        emit_1d_vec_loop(
            n, 4,
            lambda i: _vstore(
                vshuffle(arith.MulFOp(vsa, _vload(a, i, 4)).result, arith.MulFOp(vsb, _vload(b, i, 4)).result, inter_4),
                dst, _idx_mul(i, c2),
            ),
            lambda i: (
                memref.StoreOp(arith.MulFOp(sa, memref.LoadOp(a, [i]).result).result, dst, [_idx_mul(i, c2)]),
                memref.StoreOp(arith.MulFOp(sb, memref.LoadOp(b, [i]).result).result, dst, [_idx_add(_idx_mul(i, c2), c1)]),
            ) and None,
        )
        func.ReturnOp([])

    # 4. pw_pack_pair_scaled(n, a, b, scale_a, scale_b, sa, sb, dst_ri)
    args = [index(), (m, na), (m, na), (m, na), (m, na), f64(), f64(), (m, wna)]
    with emit_func("pw_pack_pair_scaled", args, [], pattern="direct_vector") as (_, (n, a, b, ska, skb, sa, sb, dst)):
        c1, c2 = c_index(1), c_index(2)
        vsa, vsb = _vsplat(sa, 4), _vsplat(sb, 4)
        emit_1d_vec_loop(
            n, 4,
            lambda i: _vstore(
                vshuffle(
                    arith.MulFOp(vsa, arith.MulFOp(_vload(ska, i, 4), _vload(a, i, 4)).result).result,
                    arith.MulFOp(vsb, arith.MulFOp(_vload(skb, i, 4), _vload(b, i, 4)).result).result,
                    inter_4,
                ),
                dst, _idx_mul(i, c2),
            ),
            lambda i: (
                memref.StoreOp(arith.MulFOp(sa, arith.MulFOp(memref.LoadOp(ska, [i]).result, memref.LoadOp(a, [i]).result).result).result, dst, [_idx_mul(i, c2)]),
                memref.StoreOp(arith.MulFOp(sb, arith.MulFOp(memref.LoadOp(skb, [i]).result, memref.LoadOp(b, [i]).result).result).result, dst, [_idx_add(_idx_mul(i, c2), c1)]),
            ) and None,
        )
        func.ReturnOp([])

    # 5. pw_unpack_pair(n, src_ri, a, b, add_mode)
    with emit_func("pw_unpack_pair", [index(), (m, na), (m, wna), (m, wna), i32()], [], pattern="direct_vector") as (_, (n, src, a, b, add_mode)):
        c1, c2 = c_index(1), c_index(2)
        do_add = arith.CmpIOp(arith.CmpIPredicate.ne, add_mode, c_int(0, i32())).result

        def _run_unpack(accum: bool) -> None:
            def _v(i: ir.Value) -> None:
                z = _vload(src, _idx_mul(i, c2), 8)
                re, im = vshuffle(z, z, deint_re), vshuffle(z, z, deint_im)
                if accum:
                    _vstore(arith.AddFOp(_vload(a, i, 4), re).result, a, i)
                    _vstore(arith.AddFOp(_vload(b, i, 4), im).result, b, i)
                else:
                    _vstore(re, a, i)
                    _vstore(im, b, i)

            def _s(i: ir.Value) -> None:
                i2 = _idx_mul(i, c2)
                re, im = memref.LoadOp(src, [i2]).result, memref.LoadOp(src, [_idx_add(i2, c1)]).result
                if accum:
                    memref.StoreOp(arith.AddFOp(memref.LoadOp(a, [i]).result, re).result, a, [i])
                    memref.StoreOp(arith.AddFOp(memref.LoadOp(b, [i]).result, im).result, b, [i])
                else:
                    memref.StoreOp(re, a, [i])
                    memref.StoreOp(im, b, [i])

            emit_1d_vec_loop(n, 4, _v, _s)

        emit_if(do_add, [], lambda: _run_unpack(True), lambda: _run_unpack(False))
        func.ReturnOp([])

    def _emit_ig_loop(n: ir.Value, z_in: ir.Value, z_out: ir.Value, accum_i32: ir.Value, get_gv, get_gs) -> None:
        c1, c2 = c_index(1), c_index(2)
        do_add = arith.CmpIOp(arith.CmpIPredicate.ne, accum_i32, c_int(0, i32())).result

        def _run_ig(accum: bool) -> None:
            def _v(i: ir.Value) -> None:
                i2 = _idx_mul(i, c2)
                g = get_gv(i)
                z = _vload(z_in, i2, 8)
                zr, zi = vshuffle(z, z, deint_re), vshuffle(z, z, deint_im)
                re, im = arith.MulFOp(arith.NegFOp(g).result, zi).result, arith.MulFOp(g, zr).result
                out_z = vshuffle(re, im, inter_4)
                if accum:
                    out_z = arith.AddFOp(_vload(z_out, i2, 8), out_z).result
                _vstore(out_z, z_out, i2)

            def _s(i: ir.Value) -> None:
                i2 = _idx_mul(i, c2)
                i2p1 = _idx_add(i2, c1)
                g = get_gs(i)
                zr, zi = memref.LoadOp(z_in, [i2]).result, memref.LoadOp(z_in, [i2p1]).result
                re, im = arith.MulFOp(arith.NegFOp(g).result, zi).result, arith.MulFOp(g, zr).result
                if accum:
                    re = arith.AddFOp(memref.LoadOp(z_out, [i2]).result, re).result
                    im = arith.AddFOp(memref.LoadOp(z_out, [i2p1]).result, im).result
                memref.StoreOp(re, z_out, [i2])
                memref.StoreOp(im, z_out, [i2p1])

            emit_1d_vec_loop(n, 4, _v, _s)

        emit_if(do_add, [], lambda: _run_ig(True), lambda: _run_ig(False))

    # 6. pw_ray_ig_vec(n, g_vec, z_in, alpha, z_out, accum)
    with emit_func("pw_ray_ig_vec", [index(), (m, na), (m, na), f64(), (m, wna), i32()], [], pattern="direct_vector") as (_, (n, g_vec, z_in, alpha, z_out, accum)):
        va = _vsplat(alpha, 4)
        _emit_ig_loop(
            n, z_in, z_out, accum,
            lambda i: arith.MulFOp(_vload(g_vec, i, 4), va).result,
            lambda i: arith.MulFOp(memref.LoadOp(g_vec, [i]).result, alpha).result,
        )
        func.ReturnOp([])

    # 7. pw_ig_mul_ortho(ng, g_nyq, z_in, z_out, accum) (direct Fortran BIND(C) target)
    with emit_func("pw_ig_mul_ortho", [index(), (m, na), (m, na), (m, wna), i32()], [], pattern="direct_vector") as (_, (n, g_nyq, z_in, z_out, accum)):
        _emit_ig_loop(
            n, z_in, z_out, accum,
            lambda i: _vload(g_nyq, i, 4),
            lambda i: memref.LoadOp(g_nyq, [i]).result,
        )
        func.ReturnOp([])

    # 8. pw_ray_ig_const(n, z_in, g_val, z_out, accum)
    with emit_func("pw_ray_ig_const", [index(), (m, na), f64(), (m, wna), i32()], [], pattern="direct_vector") as (_, (n, z_in, g_val, z_out, accum)):
        vg = _vsplat(g_val, 4)
        _emit_ig_loop(n, z_in, z_out, accum, lambda _i: vg, lambda _i: g_val)
        func.ReturnOp([])

    # 9. pw_derive_strided(n, dir0, g3, z_in, z_out, alpha, accum)
    with emit_func("pw_derive_strided", [index(), i32(), (m, na), (m, na), (m, wna), f64(), i32()], [], pattern="direct_vector") as (_, (n, dir0, g3, z_in, z_out, alpha, accum)):
        c3 = c_index(3)
        d_idx = arith.IndexCastOp(index(), dir0).result
        va = _vsplat(alpha, 4)

        def _gv(i: ir.Value) -> ir.Value:
            base = _idx_add(_idx_mul(i, c3), d_idx)
            v = _vsplat(c_f64(0.0), 4)
            for k in range(4):
                val = memref.LoadOp(g3, [_idx_add(base, c_index(3 * k))]).result
                v = vector.InsertOp(val, v, [], [k]).result
            return arith.MulFOp(v, va).result

        _emit_ig_loop(
            n, z_in, z_out, accum,
            _gv,
            lambda i: arith.MulFOp(memref.LoadOp(g3, [_idx_add(_idx_mul(i, c3), d_idx)]).result, alpha).result,
        )
        func.ReturnOp([])


def build_pw_kernels(target: TargetSpec = TARGETS["x86_avx512"]) -> None:
    if target.kind == "cpu":
        _emit_cpu_dynamic_pw_kernels()
        tw = target.tile_w if target.tile_w in (4, 8) else 4
        _emit_transpose_f64_2d(tw)
        _emit_transpose_c128_2d()
        _emit_r3d_strip_kernels(tw)
        _emit_c3d_and_pair_strip_kernels()
    else:
        for vec_g in (True, False):
            for accum in (False, True):
                _emit_ray_ig_tile(vec_g, accum)
        _emit_scale_complex_tile()
        _emit_halo_add_tile()
        _emit_r2c_tile()
        _emit_c2r_tile()
        _emit_pack_pair_tile(False)
        _emit_pack_pair_tile(True)
        _emit_unpack_pair_tile(False)
        _emit_unpack_pair_tile(True)


BUILDERS: Dict[str, Callable[[], None]] = {"pw_kernels": build_pw_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K PW/FFT MLIR payloads", BUILDERS)
