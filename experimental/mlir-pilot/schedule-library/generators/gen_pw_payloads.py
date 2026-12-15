#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K Distributed FFT / PW Transfer Pipeline (Region 5+)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

import mlir.ir as ir
from mlir.dialects import arith, func, linalg, tensor

from mlir_ir import (
    c_f64, c_index, emit_func, emit_generic, emit_generic_1d, emit_interleave_2ch,
    f64, map_id, map_proj, noalias_attr, run_generator_cli, tensor_t, writable_noalias_attr,
)
from registry import TILE


def _extract_c128(z_in: ir.Value, i: ir.Value, c1: ir.Value, c2: ir.Value):
    i2 = arith.MulIOp(i, c2).result
    return tensor.ExtractOp(z_in, [i2]).result, tensor.ExtractOp(z_in, [arith.AddIOp(i2, c1).result]).result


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
                zr, zi = _extract_c128(z_in, linalg.IndexOp(0).result, c1, c2)
                return [arith.MulFOp(arith.NegFOp(g).result, zi).result, arith.MulFOp(g, zr).result]
            re, im = emit_generic_1d([g_vec], [e, e], _prod, role="mem_producer")
        else:
            z_in, g_val, z_out = a
            ng = arith.NegFOp(g_val).result
            def _prod(_o0, _o1):
                zr, zi = _extract_c128(z_in, linalg.IndexOp(0).result, c1, c2)
                return [arith.MulFOp(ng, zi).result, arith.MulFOp(g_val, zr).result]
            re, im = emit_generic_1d([], [e, e], _prod, role="mem_producer")
        func.ReturnOp([emit_interleave_2ch(re, im, z_out, c0, accum=accum)])


def _emit_scale_complex_tile() -> None:
    t2, na, wna = tensor_t(TILE * 2), noalias_attr(), writable_noalias_attr()
    with emit_func("pw_scale_complex_tile64", [(t2, na), f64(), (t2, wna)], [t2], pattern="mem_producer_consumer") as (_, (z_in, scale, z_out)):
        scaled = emit_generic_1d([z_in], [tensor.EmptyOp([TILE * 2], f64()).result], lambda v, _o: arith.MulFOp(v, scale).result, role="mem_producer")[0]
        func.ReturnOp(emit_generic_1d([scaled], [z_out], lambda p, _o: p, role="mem_consumer"))


def _emit_halo_add_tile() -> None:
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    with emit_func("pw_halo_add_tile64", [(t, na), (t, wna)], [t], pattern="mem_producer_consumer") as (_, (src, dst)):
        s = emit_generic_1d([src], [tensor.EmptyOp([TILE], f64()).result], lambda v, _o: v, role="mem_producer")[0]
        func.ReturnOp(emit_generic_1d([s], [dst], lambda v, cur: arith.AddFOp(cur, v).result, role="mem_consumer"))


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
        re, im = emit_generic_1d([], [e, e], lambda _o0, _o1: list(_extract_c128(src, linalg.IndexOp(0).result, c1, c2)), role="mem_producer")
        body = (lambda vr, vi, oa, ob: [arith.AddFOp(oa, vr).result, arith.AddFOp(ob, vi).result]) if accum else (lambda vr, vi, _oa, _ob: [vr, vi])
        func.ReturnOp(emit_generic_1d([re, im], [a_out, b_out], body, role="mem_consumer"))


def build_pw_kernels() -> None:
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
