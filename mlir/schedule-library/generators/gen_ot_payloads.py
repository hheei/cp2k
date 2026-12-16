#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K SCF / OT specialized kernels.

Owns ONLY domain-specific Orbital Transformation kernels (reusable BLAS-1 / streaming
linear-algebra primitives such as AXPY, scale+dot, CG update+dot, and Hadamard sum
live in `gen_linalg_payloads.py`):
  1. `ot_diis_comb_dot_m{1..7}_tile64`:
       Fuses paired OT-DIIS subspace combination `X[i] = sum_{r=0}^{M-1} c_r * (HE_r[i] + HX_r[i])`
       with safer-DIIS partial dot `dot_acc[i] += X[i] * GX[i]` into one streaming pass.
  2. `ot_p2m_b_row(n, ...)` (CPU public ABI; GPU/standalone: `ot_p2m_b_row_tile64`):
       Zero-libm, fully vectorized FP64 evaluation of `cosp_b(s_i, s_j)` and `sinp_b(s_i, s_j)`
       for `qs_ot_p2m` using precomputed O(k) half-angle trig tables (`sin(s/2)`, `cos(s/2)`,
       `sinc(s)`) plus exact degree-9/8 Taylor polynomials from `mlir_math_ops.ScalarMathBuilder`
       and the 10-term small-argument `qs_ot_sincf` series.
"""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional, Tuple

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
_GEN_DIR = str(Path(__file__).resolve().parent)
for _p in (_LIB_DIR, _GEN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlir.ir as ir
from mlir.dialects import arith, func, memref, tensor

from gen_linalg_payloads import emit_fused_dot_consumer
from mlir_ir import (
    ConstPool,
    c_f64,
    c_index,
    call_tile64,
    emit_dyn_chunk_driver,
    emit_for,
    emit_func,
    emit_generic_1d,
    f64,
    index,
    memref_t,
    noalias_attr,
    run_generator_cli,
    subview_1d,
    tensor_t,
    writable_noalias_attr,
)
from mlir_math_ops import ScalarMathBuilder
from registry import GRID_MAX_1D, OT_DIIS_MAX_M, TILE
from schedules import TargetSpec


def _make_sincf_series_coeffs(n_terms: int = 10) -> Tuple[float, ...]:
    """Exact coefficients `(-1)^m / (2m+1)!` for `m = 1..n_terms` in CP2K `qs_ot_sincf`."""
    coeffs = [-1.0 / 6.0]
    for m in range(2, n_terms + 1):
        coeffs.append(-coeffs[-1] / float((2 * m) * (2 * m + 1)))
    return tuple(coeffs)


OT_SINCF_SERIES_COEFFS: Tuple[float, ...] = _make_sincf_series_coeffs(10)


def _emit_diis_comb_dot(m: int) -> None:
    """Emit fused M-vector paired OT-DIIS linear combination + safer-DIIS dot accumulator."""
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    args = (
        [(t, na), (t, na)] * m
        + [f64()] * m
        + [(t, na), (t, wna), (t, wna)]
    )

    with emit_func(
        f"ot_diis_comb_dot_m{m}_tile{TILE}", args, [t, t], pattern="mem_producer_consumer"
    ) as (_, a):
        pair_tensors = a[: 2 * m]
        coeffs = a[2 * m : 3 * m]
        gx, x_out, dot_acc = a[3 * m : 3 * m + 3]
        empty = tensor.EmptyOp([TILE], f64()).result

        def _prod(*vals: ir.Value) -> List[ir.Value]:
            acc = arith.MulFOp(coeffs[0], arith.AddFOp(vals[0], vals[1]).result).result
            for r in range(1, m):
                sr = arith.AddFOp(vals[2 * r], vals[2 * r + 1]).result
                acc = arith.AddFOp(acc, arith.MulFOp(coeffs[r], sr).result).result
            dprod = arith.MulFOp(acc, vals[2 * m]).result
            return [acc, dprod]

        xv, dv = emit_generic_1d([*pair_tensors, gx], [empty, empty], _prod, role="mem_producer")
        func.ReturnOp(emit_fused_dot_consumer(xv, dv, x_out, dot_acc))


def _emit_p2m_b_row(private: bool) -> None:
    """Emit zero-libm vectorized row kernel for `cosp_b(i, j..j+63)` & `sinp_b(i, j..j+63)`.

    Given O(k) half-angle tables `s = sqrt(evals)`, `sinc_s = sinc(s)`,
    `sh = sin(s/2)`, `ch = cos(s/2)` and ordered pair `x = max(s_i, s_j)`, `y = min(s_i, s_j)`:
      a = (x + y)/2,  b = (x - y)/2
      sin(a) = sh_i*ch_j + ch_i*sh_j,  cos(a) = ch_i*ch_j - sh_i*sh_j
      sin(b) = |sh_i*ch_j - ch_i*sh_j|
      cosp_b = -0.5 * sinc(b) * sinc(a)
      sinp_b = qs_ot_sincf(s_i, s_j) (3 exact branches: x < 0.5, x-y > 0.1, x-y <= 0.1).
    """
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    args = [f64()] * 4 + [(t, na)] * 4 + [(t, wna)] * 2

    with emit_func(
        f"ot_p2m_b_row_tile{TILE}", args, [t, t], pattern="mem_producer_consumer", private=private
    ) as (entry, a):
        si, sinc_i, sh_i, ch_i, sj_arr, sinc_j_arr, sh_j_arr, ch_j_arr, cosp_out, sinp_out = a
        b = ScalarMathBuilder(ConstPool(entry))

        def _eval_sinc(u: ir.Value, u2: ir.Value, sin_u: ir.Value) -> ir.Value:
            poly = b.sinc_taylor_u2(u2)
            u_gt = b.cmpf("ogt", u, b.fc(0.5))
            u_safe = b.select(u_gt, u, b.fc(1.0))
            return b.select(u_gt, b.div(sin_u, u_safe), poly)

        def _eval_sincf_small(x: ir.Value, y: ir.Value) -> ir.Value:
            # 10-term exact series matching CP2K qs_ot_sincf for x < 0.5:
            #   (1 / (1 + r)) * sum_{m=0}^{9} sf[m] * rs_m * x^(2m) * (1 + r^(m+1))
            # where r = y/x (0 if x == 0) and rs_m = sum_{t=0}^{m} r^t.
            x_pos = b.cmpf("ogt", x, b.fc(0.0))
            r = b.select(x_pos, b.div(y, b.select(x_pos, x, b.fc(1.0))), b.fc(0.0))
            inv1pr = b.div(b.fc(1.0), b.add(b.fc(1.0), r))
            x2 = b.mul(x, x)

            rs = b.fc(1.0)
            rk = r
            xp = b.fc(1.0)
            sa = b.fc(0.0)
            last_idx = len(OT_SINCF_SERIES_COEFFS) - 1
            for m, coeff in enumerate(OT_SINCF_SERIES_COEFFS):
                term = b.mul(b.fc(coeff), b.mul(b.mul(rs, xp), b.add(b.fc(1.0), rk)))
                sa = b.add(sa, term)
                if m < last_idx:
                    rs = b.add(rs, rk)
                    rk = b.mul(rk, r)
                    xp = b.mul(xp, x2)
            return b.mul(sa, inv1pr)

        def _prod(
            sj: ir.Value,
            sinc_j: ir.Value,
            sh_j: ir.Value,
            ch_j: ir.Value,
            _o0: ir.Value,
            _o1: ir.Value,
        ) -> List[ir.Value]:
            i_ge_j = b.cmpf("oge", si, sj)
            x = b.select(i_ge_j, si, sj)
            y = b.select(i_ge_j, sj, si)
            sx = b.select(i_ge_j, sinc_i, sinc_j)
            sy = b.select(i_ge_j, sinc_j, sinc_i)

            sum_xy = b.add(x, y)
            dif_xy = b.sub(x, y)
            a_half = b.mul(sum_xy, b.fc(0.5))
            b_half = b.mul(dif_xy, b.fc(0.5))
            a2 = b.mul(a_half, a_half)
            b2 = b.mul(b_half, b_half)

            # Exact trig of a = (s_i + s_j)/2 and b = |s_i - s_j|/2 from O(k) half-angle tables
            sh_ich_j = b.mul(sh_i, ch_j)
            ch_ish_j = b.mul(ch_i, sh_j)
            ch_ich_j = b.mul(ch_i, ch_j)
            sh_ish_j = b.mul(sh_i, sh_j)
            sin_a = b.add(sh_ich_j, ch_ish_j)
            cos_a = b.sub(ch_ich_j, sh_ish_j)
            sin_b_signed = b.sub(sh_ich_j, ch_ish_j)
            sin_b = b.select(i_ge_j, sin_b_signed, b.neg(sin_b_signed))

            sinc_a = _eval_sinc(a_half, a2, sin_a)
            sinc_b = _eval_sinc(b_half, b2, sin_b)

            # cosp_b(i, j) = -0.5 * sinc(b) * sinc(a)
            cb_val = b.mul(b.fc(-0.5), b.mul(sinc_b, sinc_a))

            # sinp_b(i, j) = qs_ot_sincf(s_i, s_j) across all 3 exact branches
            sinp_small = _eval_sincf_small(x, y)

            x_ge05 = b.cmpf("oge", x, b.fc(0.5))
            dif_gt01 = b.cmpf("ogt", dif_xy, b.fc(0.1))
            use_norm = b.andi(x_ge05, dif_gt01)
            denom_n = b.select(use_norm, b.mul(sum_xy, dif_xy), b.fc(1.0))
            sinp_norm = b.div(b.sub(sx, sy), denom_n)

            cos_b = b.cos_taylor_u2(b2)
            num_c = b.sub(b.mul(sinc_b, cos_a), b.mul(sinc_a, cos_b))
            use_close = b.andi(x_ge05, b.cmpf("ole", dif_xy, b.fc(0.1)))
            two_xy = b.select(use_close, b.mul(b.fc(2.0), b.mul(x, y)), b.fc(1.0))
            sinp_close = b.div(num_c, two_xy)

            sinp_ge05 = b.select(dif_gt01, sinp_norm, sinp_close)
            sb_val = b.select(x_ge05, sinp_ge05, sinp_small)
            return [cb_val, sb_val]

        func.ReturnOp(emit_generic_1d(
            [sj_arr, sinc_j_arr, sh_j_arr, ch_j_arr], [cosp_out, sinp_out], _prod, role="mem_consumer"
        ))


def _emit_p2m_b_row_dyn() -> None:
    """Dynamic-length CPU `ot_p2m_b_row(n, s_i, sinc_i, sh_i, ch_i, s_j*, sinc_j*, sh_j*, ch_j*, cosp*, sinp*)`.

    Full 64-wide tiles run the private `tile64` kernel in place on zero-copy subviews; the
    `n % 64` tail is padded on the stack with the benign pair `(s, sinc, sh, ch) = (0, 1, 0, 1)`.
    """
    m, m64 = memref_t(GRID_MAX_1D), memref_t(TILE)
    na, wna = noalias_attr(), writable_noalias_attr()
    tile_fn = f"ot_p2m_b_row_tile{TILE}"
    args = [index()] + [f64()] * 4 + [(m, na)] * 4 + [(m, wna)] * 2
    with emit_func("ot_p2m_b_row", args, [], pattern="direct_vector") as (_, a):
        n, scalars, ins, outs = a[0], list(a[1:5]), list(a[5:9]), list(a[9:])
        c0, c1, c64 = c_index(0), c_index(1), c_index(TILE)

        def _tile(i: ir.Value) -> None:
            call_tile64(tile_fn, [subview_1d(b, i, TILE) for b in ins], [], [subview_1d(b, i, TILE) for b in outs], lead_args=scalars)

        def _tail(n_vec: ir.Value, rem: ir.Value) -> None:
            in_t = [memref.AllocaOp(m64, [], []).result for _ in ins]
            out_t = [memref.AllocaOp(m64, [], []).result for _ in outs]
            pads = [c_f64(v) for v in (0.0, 1.0, 0.0, 1.0)]
            emit_for(c0, c64, c1, [], lambda k: [memref.StoreOp(v, b, [k]) for v, b in zip(pads, in_t)] and None)
            emit_for(c0, rem, c1, [], lambda k: [
                memref.StoreOp(memref.LoadOp(s, [arith.AddIOp(n_vec, k).result]).result, d, [k]) for s, d in zip(ins, in_t)
            ] and None)
            call_tile64(tile_fn, in_t, [], out_t, lead_args=scalars)
            emit_for(c0, rem, c1, [], lambda k: [
                memref.StoreOp(memref.LoadOp(s, [k]).result, d, [arith.AddIOp(n_vec, k).result]) for s, d in zip(out_t, outs)
            ] and None)

        emit_dyn_chunk_driver(n, TILE, _tile, tail_block=_tail)
        func.ReturnOp([])


def build_ot_kernels(target: Optional[TargetSpec] = None) -> None:
    is_cpu = target is None or target.kind == "cpu"
    for m in range(1, OT_DIIS_MAX_M + 1):
        _emit_diis_comb_dot(m)
    _emit_p2m_b_row(private=is_cpu)
    if is_cpu:
        _emit_p2m_b_row_dyn()


BUILDERS: Dict[str, Callable[[], None]] = {"ot_kernels": build_ot_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K SCF/OT specialized MLIR payloads", BUILDERS)
