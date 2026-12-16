#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K realspace grid collocate/integrate kernels.

Constructs verified MLIR IR directly via official MLIR Python bindings:
  1. `grid_move_center`: O(l^7) Ruffini-Horner 3D center shift (l=1..4, fwd & adj).
  2. `grid_collocate`  : Triangular z->xy contraction (lp=0..6) + per-k1-plane fused
                         collocate (lp=0..5, periodic x-wrap, unmasked main + masked tail;
                         pure linalg when `target.kind == "gpu"`).
  3. `grid_integrate`  : Per-k1-plane fused masked integrate (lp=0..6, shared SIMD
                         accumulators across wrap segments; pure linalg when
                         `target.kind == "gpu"`) + exact adjoint xy->xyz contraction (lp=0..6).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

import mlir.ir as ir
from mlir.dialects import arith, func, linalg, tensor

from mlir_ir import (
    ATTR_NC,
    DYN,
    ConstPool,
    build_module,
    emit_fill,
    emit_for,
    emit_func,
    emit_generic,
    emit_generic_1d,
    emit_if,
    emit_while,
    extract_slice,
    f64,
    i32,
    i64,
    index,
    insert_slice,
    map_id,
    map_proj,
    noalias_attr,
    pad_1d,
    tensor_t,
    writable_noalias_attr,
)
from registry import GRID_MAX_1D, GRID_MC_STRIDE as MC_STRIDE, MAX_1D
from schedules import TARGETS, TargetSpec


@dataclass(frozen=True)
class PlaneGridCtx:
    """Shared per-k1-plane periodic-wrap traversal tensors, offsets, and vector width."""

    mapx: ir.Value
    mapy: ir.Value
    secx: ir.Value
    sb_lb: ir.Value
    jstart: ir.Value
    cmax: ir.Value
    nx: ir.Value
    p0_off: ir.Value
    p1_off: ir.Value
    vf: int
    consts: ConstPool


def ncoset(l: int) -> int:
    return (l + 1) * (l + 2) * (l + 3) // 6 if l >= 0 else 0


def coset(lx: int, ly: int, lz: int) -> int:
    L = lx + ly + lz
    return ncoset(L - 1) + (L - lx) * (L - lx + 1) // 2 + lz


def _idx_dir(axis: int, a: int, p: int, q: int) -> int:
    if axis == 0:
        return coset(a, p, q)
    if axis == 1:
        return coset(p, a, q)
    return coset(p, q, a)


def ruffini_steps(l: int, adjoint: bool = False) -> List[Tuple[int, int, int]]:
    steps = [
        (ax, _idx_dir(ax, j, p, q), _idx_dir(ax, j + 1, p, q))
        for ax in range(3)
        for p in range(l)
        for q in range(l - p)
        for i in range(l - p - q)
        for j in range(l - p - q - 1, i - 1, -1)
    ]
    return [(ax, src, dst) for (ax, dst, src) in reversed(steps)] if adjoint else steps


def _fma_add(acc: ir.Value, a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.AddFOp(acc, arith.MulFOp(a, b).result).result


def _make_poffs(lp1: int, stride: ir.Value, consts: ConstPool) -> List[ir.Value]:
    return [consts.index(0)] + [
        arith.MulIOp(consts.index(l), stride).result for l in range(1, lp1)
    ]


def _extract_pol_pair(
    pol: ir.Value, o1: ir.Value, o2: ir.Value, poffs: Sequence[ir.Value]
) -> Tuple[List[ir.Value], List[ir.Value]]:
    p1 = [tensor.ExtractOp(pol, [o1]).result] + [
        tensor.ExtractOp(pol, [arith.AddIOp(off, o1).result]).result for off in poffs[1:]
    ]
    p2 = [tensor.ExtractOp(pol, [o2]).result] + [
        tensor.ExtractOp(pol, [arith.AddIOp(off, o2).result]).result for off in poffs[1:]
    ]
    return p1, p2


def _compute_cx(
    cxy_vals: Dict[Tuple[int, int, int], ir.Value],
    py1: Sequence[ir.Value],
    py2: Sequence[ir.Value],
    lp1: int,
) -> List[List[ir.Value]]:
    cx: List[List[ir.Value]] = []
    for lxp in range(lp1):
        c0, c1 = cxy_vals[(0, lxp, 0)], cxy_vals[(0, lxp, 1)]
        cur = [
            arith.MulFOp(c0, py1[0]).result,
            arith.MulFOp(c1, py1[0]).result,
            arith.MulFOp(c0, py2[0]).result,
            arith.MulFOp(c1, py2[0]).result,
        ]
        for lyp in range(1, lp1 - lxp):
            a0, a1 = cxy_vals[(lyp, lxp, 0)], cxy_vals[(lyp, lxp, 1)]
            cur = [
                _fma_add(cur[0], a0, py1[lyp]),
                _fma_add(cur[1], a1, py1[lyp]),
                _fma_add(cur[2], a0, py2[lyp]),
                _fma_add(cur[3], a1, py2[lyp]),
            ]
        cx.append(cur)
    return cx


def _emit_virtual_view(
    vars_list: Sequence[ir.Value],
    dim: Optional[ir.Value],
    consts: ConstPool,
    *,
    role: Optional[str] = None,
) -> ir.Value:
    nrows = len(vars_list)
    col_extent = ir.RankedTensorType(vars_list[0].type).shape[0] if dim is None else dim
    empty = tensor.EmptyOp([nrows, col_extent], f64()).result

    def _body(*args: ir.Value) -> ir.Value:
        vs = args[:nrows]
        if nrows == 1:
            return vs[0]
        row = linalg.IndexOp(0).result
        sel = vs[0]
        for k in range(1, nrows):
            is_k = arith.CmpIOp(arith.CmpIPredicate.eq, row, consts.index(k)).result
            sel = arith.SelectOp(is_k, vs[k], sel).result
        return sel

    return emit_generic(
        vars_list,
        [empty],
        [map_proj(2, [1])] * nrows + [map_id(2)],
        ["parallel", "parallel"],
        _body,
        role=role,
    )[0]


def _extract_cxy_map(
    cxy: ir.Value, lp1: int, consts: ConstPool
) -> Dict[Tuple[int, int, int], ir.Value]:
    return {
        (lyp, lxp, s): tensor.ExtractOp(cxy, [consts.index(lyp * lp1 * 2 + lxp * 2 + s)]).result
        for lyp in range(lp1)
        for lxp in range(lp1 - lyp)
        for s in range(2)
    }


def _slice_or_pad_1d(
    src: ir.Value,
    off: ir.Value,
    vf: int,
    rem: Optional[ir.Value],
    consts: ConstPool,
    *,
    row: Optional[int] = None,
) -> ir.Value:
    """Extract a `vf`-wide strip (1D or 2D row) or zero-pad a dynamic `rem` tail to `vf`."""
    tv, tdyn = tensor_t(vf), tensor_t(DYN)
    prefix = [row] if row is not None else []
    unit_p = [1] if row is not None else []
    if rem is None:
        return extract_slice(src, prefix + [off], unit_p + [vf], tv)
    pad_hi = arith.SubIOp(consts.index(vf), rem).result
    return pad_1d(extract_slice(src, prefix + [off], unit_p + [rem], tdyn), pad_hi, consts.f64(0.0), tv)


def _emit_chunk_loop_with_tail(
    n: ir.Value,
    vf: int,
    init_vals: Sequence[ir.Value],
    on_chunk: Callable[[ir.Value, Sequence[ir.Value], Optional[ir.Value]], List[ir.Value]],
    consts: ConstPool,
    *,
    tail_result_idx: Optional[int] = None,
) -> List[ir.Value]:
    """Emit a `vf`-strided main scf.for loop followed by an optional dynamic remainder scf.if."""
    c0, cvf = consts.index(0), consts.index(vf)
    rem = arith.RemSIOp(n, cvf).result
    n_vec = arith.SubIOp(n, rem).result
    after_main = list(
        emit_for(c0, n_vec, cvf, list(init_vals), lambda idx, *cur: on_chunk(idx, cur, None))
    )
    if tail_result_idx is not None:
        res_ty = [after_main[tail_result_idx].type]
        return list(
            emit_if(
                arith.CmpIOp(arith.CmpIPredicate.sgt, rem, c0).result,
                res_ty,
                lambda: [on_chunk(n_vec, after_main, rem)[tail_result_idx]],
                lambda: [after_main[tail_result_idx]],
            )
        )
    return list(
        emit_if(
            arith.CmpIOp(arith.CmpIPredicate.sgt, rem, c0).result,
            [v.type for v in after_main],
            lambda: on_chunk(n_vec, after_main, rem),
            lambda: after_main,
        )
    )


def _plane_common_args(t1d: ir.Type, ti32: ir.Type) -> List[Any]:
    return [
        (t1d, noalias_attr()),
        (t1d, noalias_attr()),
        (ti32, noalias_attr()),
        (ti32, noalias_attr()),
        (ti32, noalias_attr()),
        (ti32, noalias_attr()),
        index(),
        index(),
        index(),
        index(),
        index(),
        index(),
    ]


def _emit_reduce_4xvf_rows(acc_final: ir.Value, lp1: int, vf: int) -> ir.Value:
    """Tree-reduce `[lp1, 4, vf]` vector accumulators down to `[lp1, 4]` without scalar vaddsd."""
    cx_r = tensor.EmptyOp([lp1, 4], f64()).result
    for lxp in range(lp1):
        red = extract_slice(acc_final, [lxp, 0, 0], [1, 4, vf], tensor_t(4, vf))
        w = vf
        while w > 1:
            hw = w // 2
            if hw == 1:
                lo1 = extract_slice(red, [0, 0], [4, 1], tensor_t(4))
                hi1 = extract_slice(red, [0, 1], [4, 1], tensor_t(4))
                red = emit_generic(
                    [lo1, hi1],
                    [tensor.EmptyOp([4], f64()).result],
                    [map_id(1), map_id(1), map_id(1)],
                    ["parallel"],
                    lambda a, b, _o: arith.AddFOp(a, b).result,
                )[0]
            else:
                t_hw = tensor_t(4, hw)
                lo = extract_slice(red, [0, 0], [4, hw], t_hw)
                hi = extract_slice(red, [0, hw], [4, hw], t_hw)
                red = emit_generic(
                    [lo, hi],
                    [tensor.EmptyOp([4, hw], f64()).result],
                    [map_id(2), map_id(2), map_id(2)],
                    ["parallel", "parallel"],
                    lambda a, b, _o: arith.AddFOp(a, b).result,
                )[0]
            w = hw
        row_v = extract_slice(red, [0, 0], [4, 1], tensor_t(4)) if vf == 1 else red
        cx_r = insert_slice(row_v, cx_r, [lxp, 0], [1, 4])
    return cx_r


def _emit_cxy_accum(
    cxy_in: ir.Value,
    cx_r: ir.Value,
    py1: Sequence[ir.Value],
    py2: Sequence[ir.Value],
    lp1: int,
    consts: ConstPool,
) -> ir.Value:
    cxv = [
        [tensor.ExtractOp(cx_r, [consts.index(lxp), consts.index(k)]).result for k in range(4)]
        for lxp in range(lp1)
    ]
    cur = cxy_in
    for lyp in range(lp1):
        for lxp in range(lp1 - lyp):
            base = lyp * lp1 * 2 + lxp * 2
            for s in range(2):
                ci = consts.index(base + s)
                v = _fma_add(
                    _fma_add(tensor.ExtractOp(cur, [ci]).result, cxv[lxp][s], py1[lyp]),
                    cxv[lxp][s + 2],
                    py2[lyp],
                )
                cur = tensor.InsertOp(v, cur, [ci]).result
    return cur


def _emit_plane_j_loop(
    ctx: PlaneGridCtx,
    init_outer: ir.Value,
    *,
    on_j_init: Callable[[ir.Value, ir.Value, ir.Value], Tuple[ir.Value, Any]],
    on_chunk: Callable[
        [ir.Value, ir.Value, Sequence[ir.Value], ir.Value, Optional[ir.Value], Any], ir.Value
    ],
    on_j_finish: Callable[[ir.Value, ir.Value, ir.Value, ir.Value, Any], ir.Value],
    unroll_2x: bool = False,
) -> ir.Value:
    """Shared per-k1-plane j-loop + periodic x-wrap while-loop + unmasked main / masked tail."""
    c0 = ctx.consts.index(0)
    c1 = ctx.consts.index(1)
    cvf = ctx.consts.index(ctx.vf)
    c2vf = ctx.consts.index(2 * ctx.vf) if unroll_2x else None
    nj = arith.SubIOp(c1, ctx.jstart).result

    def _j_body(ji: ir.Value, outer_cur: ir.Value) -> List[ir.Value]:
        j1 = arith.AddIOp(ctx.jstart, ji).result
        j2 = arith.SubIOp(c1, j1).result
        j1c = arith.AddIOp(j1, ctx.cmax).result
        j2c = arith.AddIOp(j2, ctx.cmax).result
        jg1 = arith.IndexCastOp(index(), tensor.ExtractOp(ctx.mapy, [j1c]).result).result
        jg2 = arith.IndexCastOp(index(), tensor.ExtractOp(ctx.mapy, [j2c]).result).result
        lb = arith.IndexCastOp(index(), tensor.ExtractOp(ctx.sb_lb, [ji]).result).result
        ub = arith.SubIOp(c1, lb).result
        jg1_nx = arith.MulIOp(jg1, ctx.nx).result
        jg2_nx = arith.MulIOp(jg2, ctx.nx).result
        gb = [
            arith.AddIOp(ctx.p0_off, jg1_nx).result,
            arith.AddIOp(ctx.p1_off, jg1_nx).result,
            arith.AddIOp(ctx.p0_off, jg2_nx).result,
            arith.AddIOp(ctx.p1_off, jg2_nx).result,
        ]
        seg_init, j_state = on_j_init(j1c, j2c, outer_cur)

        def _seg_after(ist: ir.Value, seg_cur: ir.Value) -> List[ir.Value]:
            isc = arith.AddIOp(ist, ctx.cmax).result
            secl = arith.IndexCastOp(index(), tensor.ExtractOp(ctx.secx, [isc]).result).result
            istop = arith.MinSIOp(ub, arith.AddIOp(ist, secl).result).result
            span = arith.AddIOp(arith.SubIOp(istop, ist).result, c1).result
            ig = arith.IndexCastOp(index(), tensor.ExtractOp(ctx.mapx, [isc]).result).result
            go = [arith.AddIOp(b, ig).result for b in gb]
            if unroll_2x:
                assert c2vf is not None
                rem2 = arith.RemSIOp(span, c2vf).result
                n_vec2 = arith.SubIOp(span, rem2).result

                def _body_2x(idx: ir.Value, cur: ir.Value) -> List[ir.Value]:
                    s1 = on_chunk(cur, arith.AddIOp(isc, idx).result, go, idx, None, j_state)
                    idx2 = arith.AddIOp(idx, cvf).result
                    s2 = on_chunk(s1, arith.AddIOp(isc, idx2).result, go, idx2, None, j_state)
                    return [s2]

                (after_main,) = emit_for(c0, n_vec2, c2vf, [seg_cur], _body_2x)
                after_mid, tail_off, rem_tail = emit_if(
                    arith.CmpIOp(arith.CmpIPredicate.sge, rem2, cvf).result,
                    [seg_cur.type, index(), index()],
                    lambda: [
                        on_chunk(
                            after_main, arith.AddIOp(isc, n_vec2).result, go, n_vec2, None, j_state
                        ),
                        arith.AddIOp(n_vec2, cvf).result,
                        arith.SubIOp(rem2, cvf).result,
                    ],
                    lambda: [after_main, n_vec2, rem2],
                )
                (after_tail,) = emit_if(
                    arith.CmpIOp(arith.CmpIPredicate.sgt, rem_tail, c0).result,
                    [seg_cur.type],
                    lambda: [
                        on_chunk(
                            after_mid,
                            arith.AddIOp(isc, tail_off).result,
                            go,
                            tail_off,
                            rem_tail,
                            j_state,
                        )
                    ],
                    lambda: [after_mid],
                )
                return [arith.AddIOp(istop, c1).result, after_tail]

            (after_tail,) = _emit_chunk_loop_with_tail(
                span,
                ctx.vf,
                [seg_cur],
                lambda idx, cur, rem: [
                    on_chunk(cur[0], arith.AddIOp(isc, idx).result, go, idx, rem, j_state)
                ],
                ctx.consts,
            )
            return [arith.AddIOp(istop, c1).result, after_tail]

        _, seg_final = emit_while(
            [lb, seg_init],
            lambda istart, st: (
                arith.CmpIOp(arith.CmpIPredicate.sle, istart, ub).result,
                [istart, st],
            ),
            _seg_after,
        )
        return [on_j_finish(outer_cur, seg_final, j1c, j2c, j_state)]

    return emit_for(c0, nj, c1, [init_outer], _j_body)[0]


# =============================================================================
# 1. Ruffini-Horner 3D Center Shift (l=1..4, fwd & adj)
# =============================================================================
def _emit_move_center_func(l: int, adjoint: bool) -> None:
    nc = ncoset(l)
    t_mat = tensor_t(nc, MC_STRIDE)
    t_row = tensor_t(DYN)
    t_dst = tensor_t(nc, DYN)
    steps = ruffini_steps(l, adjoint)

    with emit_func(
        f"mlir_grid_move_center_l{l}_{'adj' if adjoint else 'fwd'}",
        [t_mat, t_mat, index(), f64(), f64(), f64()],
        [t_mat],
        pattern="grid_masked_2d",
    ) as (entry, (inp, out, m, dx, dy, dz)):
        consts = ConstPool(entry)
        slices = [extract_slice(inp, [r, 0], [1, m], t_row) for r in range(nc)]
        dst = extract_slice(out, [0, 0], [nc, m], t_dst)
        d_vals = (dx, dy, dz)

        def _body(*args: ir.Value) -> ir.Value:
            cur = list(args[:nc])
            for axis, d_idx, s_idx in steps:
                cur[d_idx] = _fma_add(cur[d_idx], d_vals[axis], cur[s_idx])
            row = linalg.IndexOp(0).result
            sel = cur[0]
            for r in range(1, nc):
                is_r = arith.CmpIOp(arith.CmpIPredicate.eq, row, consts.index(r)).result
                sel = arith.SelectOp(is_r, cur[r], sel).result
            return sel

        res = emit_generic(
            slices,
            [dst],
            [map_proj(2, [1])] * nc + [map_id(2)],
            ["parallel", "parallel"],
            _body,
            role="masked_2d_op",
            extra_attrs={ATTR_NC: ir.IntegerAttr.get(i64(), nc)},
        )[0]
        func.ReturnOp([insert_slice(res, out, [0, 0], [nc, m])])


def _axis_chains(l: int, axis: int) -> List[List[int]]:
    """Partition all coset indices for `axis` into disjoint Ruffini chains (length 1..l+1)."""
    return [
        [_idx_dir(axis, a, p, q) for a in range(l + 1 - p - q)]
        for p in range(l + 1)
        for q in range(l + 1 - p)
    ]


def _emit_ruffini_axis_stage(
    l: int,
    vf: int,
    ax: int,
    all_steps: Sequence[Tuple[int, int, int]],
    d_ax: ir.Value,
    src_t: ir.Value,
    src_k: ir.Value,
    dst_t: ir.Value,
    dst_k: ir.Value,
    consts: ConstPool,
    *,
    pad_src_rem: Optional[ir.Value] = None,
    store_dst_rem: Optional[ir.Value] = None,
) -> ir.Value:
    """Apply all disjoint Ruffini-Horner chains along one axis on a `vf`-wide strip."""
    c0, c1 = consts.index(0), consts.index(1)
    ax_steps = [(d_i, s_i) for (a, d_i, s_i) in all_steps if a == ax]
    cur_dst = dst_t
    for ch in _axis_chains(l, ax):
        ins = [_slice_or_pad_1d(src_t, src_k, vf, pad_src_rem, consts, row=r) for r in ch]
        if len(ch) == 1:
            upd = ins
        else:
            cmap = {r: k for k, r in enumerate(ch)}
            c_steps = [(cmap[d_i], cmap[s_i]) for (d_i, s_i) in ax_steps if d_i in cmap]
            nb = len(ch)

            def _body(
                *args: ir.Value,
                _nb: int = nb,
                _st: Sequence[Tuple[int, int]] = c_steps,
                _d: ir.Value = d_ax,
            ) -> List[ir.Value]:
                v = list(args[:_nb])
                for d_k, s_k in _st:
                    v[d_k] = _fma_add(v[d_k], _d, v[s_k])
                return v

            er = tensor.EmptyOp([vf], f64()).result
            upd = emit_generic_1d(ins, [er] * nb, _body)
        for r, u in zip(ch, upd):
            if store_dst_rem is not None:
                (cur_dst,) = emit_for(
                    c0,
                    store_dst_rem,
                    c1,
                    [cur_dst],
                    lambda ti, cd, _r=r, _u=u: [
                        tensor.InsertOp(
                            tensor.ExtractOp(_u, [ti]).result,
                            cd,
                            [consts.index(_r), arith.AddIOp(dst_k, ti).result],
                        ).result
                    ],
                )
            else:
                cur_dst = insert_slice(u, cur_dst, [r, dst_k], [1, vf])
    return cur_dst


def _emit_move_center_l4_cpu(adjoint: bool, vf: int) -> None:
    l = 4
    nc = ncoset(l)
    t_mat = tensor_t(nc, MC_STRIDE)
    all_steps = ruffini_steps(l, adjoint)
    axes = (2, 1, 0) if adjoint else (0, 1, 2)

    with emit_func(
        f"mlir_grid_move_center_l{l}_{'adj' if adjoint else 'fwd'}",
        [(t_mat, noalias_attr()), (t_mat, writable_noalias_attr()), index(), f64(), f64(), f64()],
        [t_mat],
        pattern="grid_masked_red",
    ) as (entry, (inp, out, m, dx, dy, dz)):
        consts = ConstPool(entry)
        c0 = consts.index(0)
        d_vals = (dx, dy, dz)
        tmp0_init = tensor.EmptyOp([nc, vf], f64()).result
        tmp1_init = tensor.EmptyOp([nc, vf], f64()).result

        def _do_chunk(
            k_off: ir.Value, cur: Sequence[ir.Value], r_len: Optional[ir.Value]
        ) -> List[ir.Value]:
            cur_out, t0, t1 = cur
            s0 = _emit_ruffini_axis_stage(
                l, vf, axes[0], all_steps, d_vals[axes[0]], inp, k_off, t0, c0, consts,
                pad_src_rem=r_len,
            )
            s1 = _emit_ruffini_axis_stage(
                l, vf, axes[1], all_steps, d_vals[axes[1]], s0, c0, t1, c0, consts
            )
            o2 = _emit_ruffini_axis_stage(
                l, vf, axes[2], all_steps, d_vals[axes[2]], s1, c0, cur_out, k_off, consts,
                store_dst_rem=r_len,
            )
            return [o2, s0, s1]

        (after_tail,) = _emit_chunk_loop_with_tail(
            m, vf, [out, tmp0_init, tmp1_init], _do_chunk, consts, tail_result_idx=0
        )
        func.ReturnOp([after_tail])


def build_grid_move_center(target: TargetSpec = TARGETS["x86_avx512"]) -> None:
    for l in range(1, 5):
        for adj in (False, True):
            if l == 4 and target.kind != "gpu":
                _emit_move_center_l4_cpu(adj, target.tile_w)
            else:
                _emit_move_center_func(l, adj)


# =============================================================================
# 2. Triangular z <-> xy Contraction (lp=0..6, forward & adjoint)
# =============================================================================
def _emit_z2xy_func(lp: int, adjoint: bool) -> None:
    lp1 = lp + 1
    t_pol = tensor_t(MAX_1D)
    t_cxyz = tensor_t(lp1 ** 3)
    t_cxy = tensor_t(lp1 * lp1 * 2)
    name = f"mlir_grid_cxy_to_cxyz_int_lp{lp}" if adjoint else f"mlir_grid_cxyz_to_cxy_col_lp{lp}"
    args = [t_pol, index(), index(), index(), t_cxy if adjoint else t_cxyz, t_cxyz if adjoint else t_cxy]

    with emit_func(name, args, [t_cxyz if adjoint else t_cxy], pattern="grid_tri_static") as (entry, a):
        polz, k1_off, k2_off, pol_stride, src, dst = a
        consts = ConstPool(entry)
        pz1, pz2 = _extract_pol_pair(polz, k1_off, k2_off, _make_poffs(lp1, pol_stride, consts))
        cur = dst
        for lyp in range(lp1):
            for lxp in range(lp1 - lyp):
                cxy_i0 = lyp * lp1 * 2 + lxp * 2
                if not adjoint:
                    cv0 = tensor.ExtractOp(src, [consts.index(lyp * lp1 + lxp)]).result
                    s0 = arith.MulFOp(cv0, pz1[0]).result
                    s1 = arith.MulFOp(cv0, pz2[0]).result
                    for lzp in range(1, lp1 - lyp - lxp):
                        cv = tensor.ExtractOp(src, [consts.index(lzp * lp1 * lp1 + lyp * lp1 + lxp)]).result
                        s0 = _fma_add(s0, cv, pz1[lzp])
                        s1 = _fma_add(s1, cv, pz2[lzp])
                    cur = tensor.InsertOp(s0, cur, [consts.index(cxy_i0)]).result
                    cur = tensor.InsertOp(s1, cur, [consts.index(cxy_i0 + 1)]).result
                else:
                    v0 = tensor.ExtractOp(src, [consts.index(cxy_i0)]).result
                    v1 = tensor.ExtractOp(src, [consts.index(cxy_i0 + 1)]).result
                    for lzp in range(lp1 - lyp - lxp):
                        zi = consts.index(lzp * lp1 * lp1 + lyp * lp1 + lxp)
                        val = _fma_add(
                            _fma_add(tensor.ExtractOp(cur, [zi]).result, v0, pz1[lzp]),
                            v1,
                            pz2[lzp],
                        )
                        cur = tensor.InsertOp(val, cur, [zi]).result
        func.ReturnOp([cur])


# =============================================================================
# 3. Collocate (GPU pure linalg & CPU fused per-k1-plane)
# =============================================================================
def _emit_col_gpu_func(lp: int) -> None:
    lp1 = lp + 1
    t_cxy, t1d, tdyn = tensor_t(lp1 * lp1 * 2), tensor_t(MAX_1D), tensor_t(DYN)
    args = [t_cxy, t1d, index(), index(), t1d, index(), t1d, t1d, t1d, t1d, index()]

    with emit_func(f"mlir_grid_cxy_to_grid_col_lp{lp}", args, [t1d] * 4, pattern="grid_masked_1d") as (entry, a):
        cxy, poly, j1_off, j2_off, polx, pol_stride, g0, g1, g2, g3, n = a
        consts = ConstPool(entry)
        poffs = _make_poffs(lp1, pol_stride, consts)
        py1, py2 = _extract_pol_pair(poly, j1_off, j2_off, poffs)
        cxy_vals = _extract_cxy_map(cxy, lp1, consts)
        cx = _compute_cx(cxy_vals, py1, py2, lp1)
        gs = [g0, g1, g2, g3]

        def _body(*vals: ir.Value) -> List[ir.Value]:
            vp, vg = vals[:lp1], vals[lp1:]
            outs = []
            for k in range(4):
                acc = arith.MulFOp(vp[0], cx[0][k]).result
                for l in range(1, lp1):
                    acc = _fma_add(acc, vp[l], cx[l][k])
                outs.append(arith.AddFOp(vg[k], acc).result)
            return outs

        upd = emit_generic_1d(
            [extract_slice(polx, [poffs[l]], [n], tdyn) for l in range(lp1)],
            [extract_slice(g, [0], [n], tdyn) for g in gs],
            _body,
            role="masked_1d_op",
        )
        func.ReturnOp([insert_slice(u, g, [0], [n]) for u, g in zip(upd, gs)])


def _emit_plane_col_func(lp: int, vf: int) -> None:
    lp1 = lp + 1
    t_cxy = tensor_t(lp1 * lp1 * 2)
    t1d = tensor_t(MAX_1D)
    tg1d = tensor_t(GRID_MAX_1D)
    ti32 = tensor_t(MAX_1D, elem=i32())
    tv, tdyn = tensor_t(vf), tensor_t(DYN)
    args = [(t_cxy, noalias_attr()), *_plane_common_args(t1d, ti32), (tg1d, writable_noalias_attr())]

    with emit_func(f"mlir_grid_plane_col_lp{lp}", args, [tg1d], pattern="grid_plane_col") as (entry, a):
        cxy, polx, poly, mapx, mapy, secx, sb_lb, jstart, cmax, pol_stride, nx, p0_off, p1_off, grid = a
        consts = ConstPool(entry)
        poffs = _make_poffs(lp1, pol_stride, consts)

        def _j_init(j1c: ir.Value, j2c: ir.Value, g_cur: ir.Value) -> Tuple[ir.Value, List[List[ir.Value]]]:
            py1, py2 = _extract_pol_pair(poly, j1c, j2c, poffs)
            return g_cur, _compute_cx(_extract_cxy_map(cxy, lp1, consts), py1, py2, lp1)

        def _chunk(
            g_in: ir.Value,
            px_base: ir.Value,
            go: Sequence[ir.Value],
            x_off: ir.Value,
            rem: Optional[ir.Value],
            cx: List[List[ir.Value]],
        ) -> ir.Value:
            is_tail = rem is not None
            sz, sl_ty, role = (rem, tdyn, "tail_masked_op") if is_tail else (vf, tv, None)
            p_ins = [
                extract_slice(
                    polx,
                    [px_base if l == 0 else arith.AddIOp(poffs[l], px_base).result],
                    [sz],
                    sl_ty,
                )
                for l in range(lp1)
            ]
            er = tensor.EmptyOp([rem] if is_tail else [vf], f64()).result

            def _eval(*vals: ir.Value) -> List[ir.Value]:
                vp = vals[:lp1]
                res4 = []
                for k in range(4):
                    acc = arith.MulFOp(vp[0], cx[0][k]).result
                    for l in range(1, lp1):
                        acc = _fma_add(acc, vp[l], cx[l][k])
                    res4.append(acc)
                return res4

            r4 = emit_generic_1d(p_ins, [er] * 4, _eval, role=role)
            cur_g = g_in
            for k in range(4):
                gi = arith.AddIOp(go[k], x_off).result
                gu = emit_generic_1d(
                    [r4[k]],
                    [extract_slice(cur_g, [gi], [sz], sl_ty)],
                    lambda rv, gv: arith.AddFOp(gv, rv).result,
                    role=role,
                )[0]
                cur_g = insert_slice(gu, cur_g, [gi], [sz])
            return cur_g

        plane_ctx = PlaneGridCtx(
            mapx=mapx, mapy=mapy, secx=secx, sb_lb=sb_lb,
            jstart=jstart, cmax=cmax, nx=nx, p0_off=p0_off, p1_off=p1_off,
            vf=vf, consts=consts,
        )
        g_out = _emit_plane_j_loop(
            plane_ctx,
            grid,
            on_j_init=_j_init,
            on_chunk=_chunk,
            on_j_finish=lambda _outer, seg_final, _j1c, _j2c, _state: seg_final,
        )
        func.ReturnOp([g_out])


def build_grid_collocate(target: TargetSpec = TARGETS["x86_avx512"]) -> None:
    if target.kind == "gpu":
        for lp in range(6):
            _emit_col_gpu_func(lp)
    else:
        for lp in range(7):
            _emit_z2xy_func(lp, adjoint=False)
        for lp in range(6):
            _emit_plane_col_func(lp, target.tile_w)


# =============================================================================
# 4. Integrate (GPU pure linalg & CPU fused per-k1-plane masked reduction)
# =============================================================================
def _emit_int_gpu_func(lp: int) -> None:
    """GPU integrate: the (lp+1)x4 reduction tile lives in the caller-provided ``cx_acc`` buffer
    (device-visible), never in host stack scratch captured by the kernel."""
    lp1 = lp + 1
    t_cxy, t_cx, t1d, tdyn = tensor_t(lp1 * lp1 * 2), ir.RankedTensorType.get([lp1, 4], f64()), tensor_t(MAX_1D), tensor_t(DYN)
    args = [t1d, t1d, index(), index(), index(), t1d, t1d, t1d, t1d, index(), t_cxy, t_cx]

    with emit_func(f"mlir_grid_to_cxy_int_lp{lp}", args, [t_cxy, t_cx], pattern="grid_gpu_int") as (entry, a):
        polx, poly, j1_off, j2_off, pol_stride, g0, g1, g2, g3, n, cxy, cx_acc = a
        consts = ConstPool(entry)
        poffs = _make_poffs(lp1, pol_stride, consts)
        p_view = _emit_virtual_view(
            [extract_slice(polx, [poffs[l]], [n], tdyn) for l in range(lp1)],
            n,
            consts,
            role="grid_view_p",
        )
        g_view = _emit_virtual_view(
            [extract_slice(g, [0], [n], tdyn) for g in (g0, g1, g2, g3)],
            n,
            consts,
            role="grid_view_g",
        )
        cx_z = emit_fill(consts.f64(0.0), cx_acc)
        cx_r = emit_generic(
            [p_view, g_view],
            [cx_z],
            [map_proj(3, [0, 2]), map_proj(3, [1, 2]), map_proj(3, [0, 1])],
            ["parallel", "parallel", "reduction"],
            lambda pv, gv, acc: _fma_add(acc, pv, gv),
            role="grid_int_contract",
        )[0]
        py1, py2 = _extract_pol_pair(poly, j1_off, j2_off, poffs)
        func.ReturnOp([_emit_cxy_accum(cxy, cx_r, py1, py2, lp1, consts), cx_r])


def _emit_plane_int_func(lp: int, vf: int) -> None:
    lp1 = lp + 1
    t_cxy = tensor_t(lp1 * lp1 * 2)
    t1d = tensor_t(MAX_1D)
    tg1d = tensor_t(GRID_MAX_1D)
    ti32 = tensor_t(MAX_1D, elem=i32())
    t_acc_row = tensor_t(4, vf)
    use_int16 = 2 <= lp <= 5
    args = [*_plane_common_args(t1d, ti32), (tg1d, noalias_attr()), (t_cxy, writable_noalias_attr())]
    m_p, m_g, m_acc = map_proj(3, [0, 2]), map_proj(3, [1, 2]), map_id(3)
    m_p1d, m_g2d, m_acc2d = map_proj(2, [1]), map_id(2), map_id(2)

    with emit_func(f"mlir_grid_plane_int_lp{lp}", args, [t_cxy], pattern="grid_masked_red") as (entry, a):
        polx, poly, mapx, mapy, secx, sb_lb, jstart, cmax, pol_stride, nx, p0_off, p1_off, grid, cxy = a
        consts = ConstPool(entry)
        poffs = _make_poffs(lp1, pol_stride, consts)

        def _j_init(_j1c: ir.Value, _j2c: ir.Value, _outer: ir.Value) -> Tuple[ir.Value, None]:
            return emit_fill(consts.f64(0.0), tensor.EmptyOp([lp1, 4, vf], f64()).result), None

        def _chunk(
            acc_in: ir.Value,
            px_base: ir.Value,
            go: Sequence[ir.Value],
            x_off: ir.Value,
            rem: Optional[ir.Value],
            _state: Any,
        ) -> ir.Value:
            g_slices = [
                _slice_or_pad_1d(grid, arith.AddIOp(go[k], x_off).result, vf, rem, consts)
                for k in range(4)
            ]
            g_view = _emit_virtual_view(g_slices, None, consts)
            if use_int16:
                cur = acc_in
                for l in range(lp1):
                    p_l = _slice_or_pad_1d(
                        polx,
                        px_base if l == 0 else arith.AddIOp(poffs[l], px_base).result,
                        vf,
                        rem,
                        consts,
                    )
                    acc_l = extract_slice(cur, [l, 0, 0], [1, 4, vf], t_acc_row)
                    upd_l = emit_generic(
                        [p_l, g_view],
                        [acc_l],
                        [m_p1d, m_g2d, m_acc2d],
                        ["parallel", "parallel"],
                        lambda pv, gv, acc: _fma_add(acc, pv, gv),
                    )[0]
                    cur = insert_slice(upd_l, cur, [l, 0, 0], [1, 4, vf])
                return cur

            p_slices = [
                _slice_or_pad_1d(
                    polx,
                    px_base if l == 0 else arith.AddIOp(poffs[l], px_base).result,
                    vf,
                    rem,
                    consts,
                )
                for l in range(lp1)
            ]
            p_view = _emit_virtual_view(p_slices, None, consts)
            return emit_generic(
                [p_view, g_view],
                [acc_in],
                [m_p, m_g, m_acc],
                ["parallel", "parallel", "parallel"],
                lambda pv, gv, acc: _fma_add(acc, pv, gv),
            )[0]

        def _j_finish(
            cxy_cur: ir.Value,
            acc_final: ir.Value,
            j1c: ir.Value,
            j2c: ir.Value,
            _state: Any,
        ) -> ir.Value:
            cx_r = _emit_reduce_4xvf_rows(acc_final, lp1, vf)
            py1, py2 = _extract_pol_pair(poly, j1c, j2c, poffs)
            return _emit_cxy_accum(cxy_cur, cx_r, py1, py2, lp1, consts)

        plane_ctx = PlaneGridCtx(
            mapx=mapx, mapy=mapy, secx=secx, sb_lb=sb_lb,
            jstart=jstart, cmax=cmax, nx=nx, p0_off=p0_off, p1_off=p1_off,
            vf=vf, consts=consts,
        )
        cxy_out = _emit_plane_j_loop(
            plane_ctx,
            cxy,
            on_j_init=_j_init,
            on_chunk=_chunk,
            on_j_finish=_j_finish,
            unroll_2x=use_int16,
        )
        func.ReturnOp([cxy_out])


def build_grid_integrate(target: TargetSpec = TARGETS["x86_avx512"]) -> None:
    if target.kind == "gpu":
        for lp in range(7):
            _emit_int_gpu_func(lp)
    else:
        for lp in range(7):
            _emit_plane_int_func(lp, target.tile_w)
        for lp in range(7):
            _emit_z2xy_func(lp, adjoint=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate structured CP2K realspace grid MLIR payloads")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--payload",
        default="all",
        choices=["all", "grid_move_center", "grid_collocate", "grid_integrate"],
    )
    ap.add_argument("--target", default="x86_avx512", choices=list(TARGETS.keys()))
    args = ap.parse_args()
    target = TARGETS[args.target]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        "grid_move_center": lambda: build_grid_move_center(target),
        "grid_collocate": lambda: build_grid_collocate(target),
        "grid_integrate": lambda: build_grid_integrate(target),
    }
    names = list(builders.keys()) if args.payload == "all" else [args.payload]
    for name in names:
        with build_module() as mod:
            builders[name]()
        (args.out_dir / f"{name}.mlir").write_text(str(mod))


if __name__ == "__main__":
    main()
