#!/usr/bin/env python3
"""Structured MLIR generator for reusable domain-neutral 1D linear algebra kernels.

Owns generic BLAS-1 and fused streaming vector operations shared across CP2K regions
(e.g., SCF/OT, PW/FFT `pw_axpy`, XC, and future Krylov/DIIS solvers) so domain modules
do not own generic linear algebra primitives:
  1. `linalg_axpby_tile64`         : `y[i] = alpha * y[i] + beta * x[i]`
  2. `linalg_scale_tile64`         : `y[i] = alpha * x[i]` (overwrite, no load of `y`)
  3. `linalg_scale_dot_tile64`     : `y_out[i] = alpha * y_in[i]`; `dot_acc[i] += g[i] * y_in[i]`
  4. `linalg_cg_update_dot_tile64` : `d_out[i] = beta * d_in[i] - g[i]`; `dot_acc[i] += g[i] * d_out[i]`
  5. `linalg_hadamard_sum2_tile64` : `out[i] = a[i] * b[i] + c[i] * d[i]`

Also exports thin reusable MLIR IR builders (`emit_fused_dot_consumer`, `emit_scale_tile`,
`emit_add_inplace_tile`, `emit_*_tile`) for domain generators that compose specialized
producers with streaming linear-algebra operations.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

import mlir.ir as ir
from mlir.dialects import arith, func, memref, tensor, vector

from mlir_ir import (
    emit_1d_vec_kernel,
    emit_1d_vec_reduce,
    emit_func,
    emit_generic_1d,
    f64,
    index,
    memref_t,
    noalias_attr,
    run_generator_cli,
    tensor_t,
    writable_attr,
    writable_noalias_attr,
)
from registry import GRID_MAX_1D, TILE
from schedules import TARGETS, TargetSpec


# ---------------------------------------------------------------------------
# Reusable Fused Linear-Algebra IR Builders
# ---------------------------------------------------------------------------
def emit_fused_dot_consumer(
    val: ir.Value,
    dot_prod: ir.Value,
    val_out: ir.Value,
    dot_acc: ir.Value,
    *,
    role: str = "mem_consumer",
) -> List[ir.Value]:
    """Emit fused streaming writeback (`val_out = val`) + partial dot add (`dot_acc += dot_prod`)."""
    return emit_generic_1d(
        [val, dot_prod],
        [val_out, dot_acc],
        lambda v0, d0, _vo, da: [v0, arith.AddFOp(da, d0).result],
        role=role,
    )


def emit_axpby_tile(name: str = f"linalg_axpby_tile{TILE}", *, tile: int = TILE) -> None:
    """Emit `y[i] = alpha * y[i] + beta * x[i]` with parameter order `(x, alpha, beta, y)`."""
    t, na, wna = tensor_t(tile), noalias_attr(), writable_noalias_attr()
    args = [(t, na), f64(), f64(), (t, wna)]

    with emit_func(name, args, [t], pattern="mem_producer_consumer") as (_, (x, alpha, beta, y)):
        empty = tensor.EmptyOp([tile], f64()).result
        bx = emit_generic_1d(
            [x],
            [empty],
            lambda vx, _o: arith.MulFOp(beta, vx).result,
            role="mem_producer",
        )[0]
        res = emit_generic_1d(
            [bx],
            [y],
            lambda p, vy: arith.AddFOp(arith.MulFOp(alpha, vy).result, p).result,
            role="mem_consumer",
        )
        func.ReturnOp(res)


def emit_scale_tile(name: str = f"linalg_scale_tile{TILE}", *, tile: int = TILE) -> None:
    """Emit overwrite vector scale `y[i] = alpha * x[i]` (zero load of `y`, NaN-safe)."""
    t, na, wna = tensor_t(tile), noalias_attr(), writable_noalias_attr()
    args = [(t, na), f64(), (t, wna)]

    with emit_func(name, args, [t], pattern="mem_producer_consumer") as (_, (x, alpha, y)):
        scaled = emit_generic_1d(
            [x],
            [tensor.EmptyOp([tile], f64()).result],
            lambda vx, _o: arith.MulFOp(vx, alpha).result,
            role="mem_producer",
        )[0]
        func.ReturnOp(emit_generic_1d([scaled], [y], lambda p, _o: p, role="mem_consumer"))


def emit_add_inplace_tile(name: str = f"linalg_add_tile{TILE}", *, tile: int = TILE) -> None:
    """Emit in-place vector accumulation `dst[i] += src[i]`."""
    t, na, wna = tensor_t(tile), noalias_attr(), writable_noalias_attr()
    args = [(t, na), (t, wna)]

    with emit_func(name, args, [t], pattern="mem_producer_consumer") as (_, (src, dst)):
        s = emit_generic_1d(
            [src],
            [tensor.EmptyOp([tile], f64()).result],
            lambda v, _o: v,
            role="mem_producer",
        )[0]
        func.ReturnOp(
            emit_generic_1d([s], [dst], lambda v, cur: arith.AddFOp(cur, v).result, role="mem_consumer")
        )


def emit_scale_dot_tile(name: str = f"linalg_scale_dot_tile{TILE}", *, tile: int = TILE) -> None:
    """Emit fused `y_out[i] = alpha * y_in[i]` and `dot_acc[i] += g[i] * y_in[i]`."""
    t, na, wna = tensor_t(tile), noalias_attr(), writable_noalias_attr()
    args = [(t, na), (t, na), f64(), (t, wna), (t, wna)]

    with emit_func(
        name, args, [t, t], pattern="mem_producer_consumer"
    ) as (_, (g, y_in, alpha, y_out, dot_acc)):
        empty = tensor.EmptyOp([tile], f64()).result
        ys, dp = emit_generic_1d(
            [g, y_in],
            [empty, empty],
            lambda vg, vy, _o0, _o1: [
                arith.MulFOp(alpha, vy).result,
                arith.MulFOp(vg, vy).result,
            ],
            role="mem_producer",
        )
        func.ReturnOp(emit_fused_dot_consumer(ys, dp, y_out, dot_acc))


def emit_cg_update_dot_tile(
    name: str = f"linalg_cg_update_dot_tile{TILE}", *, tile: int = TILE
) -> None:
    """Emit fused `d_out[i] = beta * d_in[i] - g[i]` and `dot_acc[i] += g[i] * d_out[i]`."""
    t, na, wna = tensor_t(tile), noalias_attr(), writable_noalias_attr()
    args = [(t, na), (t, na), f64(), (t, wna), (t, wna)]

    with emit_func(
        name, args, [t, t], pattern="mem_producer_consumer"
    ) as (_, (g, d_in, beta, d_out, dot_acc)):
        empty = tensor.EmptyOp([tile], f64()).result

        def _prod(vg: ir.Value, vd: ir.Value, _o0: ir.Value, _o1: ir.Value) -> List[ir.Value]:
            nd = arith.SubFOp(arith.MulFOp(beta, vd).result, vg).result
            return [nd, arith.MulFOp(vg, nd).result]

        dn, dp = emit_generic_1d([g, d_in], [empty, empty], _prod, role="mem_producer")
        func.ReturnOp(emit_fused_dot_consumer(dn, dp, d_out, dot_acc))


def emit_hadamard_sum2_tile(
    name: str = f"linalg_hadamard_sum2_tile{TILE}", *, tile: int = TILE
) -> None:
    """Emit fused 2-term Hadamard combination `out[i] = a[i] * b[i] + c[i] * d[i]`."""
    t, na, wna = tensor_t(tile), noalias_attr(), writable_noalias_attr()
    args = [(t, na), (t, na), (t, na), (t, na), (t, wna)]

    with emit_func(
        name, args, [t], pattern="mem_producer_consumer"
    ) as (_, (a, b, c, d, out)):
        empty = tensor.EmptyOp([tile], f64()).result
        p1, p2 = emit_generic_1d(
            [a, b, c, d],
            [empty, empty],
            lambda va, vb, vc, vd, _o0, _o1: [
                arith.MulFOp(va, vb).result,
                arith.MulFOp(vc, vd).result,
            ],
            role="mem_producer",
        )
        res = emit_generic_1d(
            [p1, p2],
            [out],
            lambda m1, m2, _cur: arith.AddFOp(m1, m2).result,
            role="mem_consumer",
        )
        func.ReturnOp(res)


# ---------------------------------------------------------------------------
# Dynamic-Length CPU Array Kernels (`direct_vector`, zero tile64 wrapper)
# ---------------------------------------------------------------------------
def _emit_cpu_dynamic_linalg_kernels(tw: int) -> None:
    m = memref_t(GRID_MAX_1D)
    na, wna, wa = noalias_attr(), writable_noalias_attr(), writable_attr()

    with emit_func("linalg_axpby", [index(), (m, na), f64(), f64(), (m, wna)], [], pattern="direct_vector") as (_, (n, x, alpha, beta, y)):
        emit_1d_vec_kernel(n, tw, lambda c, i: c.store(arith.AddFOp(arith.MulFOp(c.splat(alpha), c.load(y, i)).result, arith.MulFOp(c.splat(beta), c.load(x, i)).result).result, y, i))
        func.ReturnOp([])

    with emit_func("linalg_scale", [index(), (m, na), f64(), (m, wna)], [], pattern="direct_vector") as (_, (n, x, alpha, y)):
        emit_1d_vec_kernel(n, tw, lambda c, i: c.store(arith.MulFOp(c.splat(alpha), c.load(x, i)).result, y, i))
        func.ReturnOp([])

    with emit_func("linalg_add_inplace", [index(), (m, na), (m, wna)], [], pattern="direct_vector") as (_, (n, src, dst)):
        emit_1d_vec_kernel(n, tw, lambda c, i: c.store(arith.AddFOp(c.load(dst, i), c.load(src, i)).result, dst, i))
        func.ReturnOp([])

    with emit_func("linalg_scale_dot", [index(), (m, na), m, f64(), (m, wa)], [f64()], pattern="direct_vector") as (_, (n, g, y_in, alpha, y_out)):
        def _sdot(c, i):
            vy = c.load(y_in, i)
            c.store(arith.MulFOp(c.splat(alpha), vy).result, y_out, i)
            return arith.MulFOp(c.load(g, i), vy).result
        func.ReturnOp([emit_1d_vec_reduce(n, tw, _sdot)])

    with emit_func("linalg_cg_update_dot", [index(), (m, na), m, f64(), (m, wa)], [f64()], pattern="direct_vector") as (_, (n, g, d_in, beta, d_out)):
        def _cgdot(c, i):
            vg = c.load(g, i)
            nd = arith.SubFOp(arith.MulFOp(c.splat(beta), c.load(d_in, i)).result, vg).result
            c.store(nd, d_out, i)
            return arith.MulFOp(vg, nd).result
        func.ReturnOp([emit_1d_vec_reduce(n, tw, _cgdot)])

    with emit_func("linalg_hadamard_sum2", [index(), (m, na), (m, na), (m, na), (m, na), (m, wna)], [], pattern="direct_vector") as (_, (n, a, b, c_buf, d, out)):
        emit_1d_vec_kernel(n, tw, lambda c, i: c.store(arith.AddFOp(arith.MulFOp(c.load(a, i), c.load(b, i)).result, arith.MulFOp(c.load(c_buf, i), c.load(d, i)).result).result, out, i))
        func.ReturnOp([])


# ---------------------------------------------------------------------------
# Canonical Production Payload Builder
# ---------------------------------------------------------------------------
def build_linalg_kernels(target: Optional[TargetSpec] = None) -> None:
    tgt = TARGETS["x86_avx512"] if target is None else target
    if tgt.kind == "cpu":
        _emit_cpu_dynamic_linalg_kernels(tgt.tile_w)
    else:
        emit_axpby_tile()
        emit_scale_tile()
        emit_scale_dot_tile()
        emit_cg_update_dot_tile()
        emit_hadamard_sum2_tile()


BUILDERS: Dict[str, Callable[[], None]] = {"linalg_kernels": build_linalg_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K reusable linear-algebra MLIR payloads", BUILDERS)
