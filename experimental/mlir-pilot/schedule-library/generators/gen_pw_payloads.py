#!/usr/bin/env python3
"""Parametric MLIR payload generator for CP2K Distributed FFT / PW Transfer Pipeline (Region 5).

Generates `pw_kernels.mlir` covering reusable PW ray-space, G-space, and halo kernels:
  1. `pw_ray_ig_vec_{over,accum}_tile64`:
       z_out[i] (=|+=) (alpha * (-Im(z_in[i]) * g_vec[i]), alpha * (Re(z_in[i]) * g_vec[i]))
     Used inside L1-hot ray-space X-FFT chunks (idir=1) and general pw_copy_derive / pw_derive_axpy.
  2. `pw_ray_ig_const_{over,accum}_tile64`:
       z_out[i] (=|+=) (-Im(z_in[i]) * g_val, Re(z_in[i]) * g_val)
     Used inside L1-hot ray-space X-FFT chunks for Y/Z derivatives (g_val is constant per ray -> 0 g loads).
  3. `pw_scale_complex_tile64`:
       z_out[i] = scale * z_in[i] (fused 1/N normalization on L1-hot ray chunks).
  4. `pw_halo_add_tile64`:
       dst[i] += src[i] (vectorized RS<->PW halo accumulation).

All kernels compile through the SINGLE reusable Schedule Library (`cpu_memory_bound` on
x86_avx512/x86_avx2/arm_sve and `gpu_fused_compute` on nvidia_gpu sm_80) with ZERO
memref.alloc, ZERO custom C++ passes, and ZERO target-specific code in this generator.
"""
from __future__ import annotations

from typing import List

from mlir_gen_common import TILE, maps, run_generator_cli


def _emit_ray_ig_vec_tile(accum: bool) -> str:
    name = "pw_ray_ig_vec_accum_tile64" if accum else "pw_ray_ig_vec_over_tile64"
    t = f"tensor<{TILE}xf64>"
    tc = f"tensor<{TILE}x2xf64>"
    upd = "      %upd = arith.addf %cur, %d : f64\n      linalg.yield %upd : f64" if accum else "      linalg.yield %d : f64"
    return f"""  func.func @{name}(
      %g_vec: {t} {{llvm.noalias}},
      %z_in: tensor<{TILE * 2}xf64> {{llvm.noalias}},
      %alpha: f64,
      %z_out: {tc} {{bufferization.writable = true, llvm.noalias}}
  ) -> {tc} attributes {{pilot.pattern = "mem_interleaved"}} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %e = tensor.empty() : {t}
    %re, %im = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%g_vec : {t})
      outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%g0: f64, %o0: f64, %o1: f64):
      %i = linalg.index 0 : index
      %g = arith.mulf %g0, %alpha : f64
      %ng = arith.negf %g : f64
      %i2 = arith.muli %i, %c2 : index
      %i2p1 = arith.addi %i2, %c1 : index
      %zr = tensor.extract %z_in[%i2] : tensor<{TILE * 2}xf64>
      %zi = tensor.extract %z_in[%i2p1] : tensor<{TILE * 2}xf64>
      %dr = arith.mulf %ng, %zi : f64
      %di = arith.mulf %g, %zr : f64
      linalg.yield %dr, %di : f64, f64
    }} -> ({t}, {t})

    %res = linalg.generic {{
      indexing_maps = [#map_bcast, #map_bcast, #map_2d],
      iterator_types = ["parallel", "parallel"]
    }} ins(%re, %im : {t}, {t})
      outs(%z_out : {tc})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%dr: f64, %di: f64, %cur: f64):
      %j = linalg.index 1 : index
      %is0 = arith.cmpi eq, %j, %c0 : index
      %d = arith.select %is0, %dr, %di : f64
{upd}
    }} -> {tc}
    return %res : {tc}
  }}
"""


def _emit_ray_ig_const_tile(accum: bool) -> str:
    name = "pw_ray_ig_const_accum_tile64" if accum else "pw_ray_ig_const_over_tile64"
    t = f"tensor<{TILE}xf64>"
    tc = f"tensor<{TILE}x2xf64>"
    upd = "      %upd = arith.addf %cur, %d : f64\n      linalg.yield %upd : f64" if accum else "      linalg.yield %d : f64"
    return f"""  func.func @{name}(
      %z_in: tensor<{TILE * 2}xf64> {{llvm.noalias}},
      %g_val: f64,
      %z_out: {tc} {{bufferization.writable = true, llvm.noalias}}
  ) -> {tc} attributes {{pilot.pattern = "mem_interleaved"}} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %ng = arith.negf %g_val : f64
    %e = tensor.empty() : {t}
    %re, %im = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%o0: f64, %o1: f64):
      %i = linalg.index 0 : index
      %i2 = arith.muli %i, %c2 : index
      %i2p1 = arith.addi %i2, %c1 : index
      %zr = tensor.extract %z_in[%i2] : tensor<{TILE * 2}xf64>
      %zi = tensor.extract %z_in[%i2p1] : tensor<{TILE * 2}xf64>
      %dr = arith.mulf %ng, %zi : f64
      %di = arith.mulf %g_val, %zr : f64
      linalg.yield %dr, %di : f64, f64
    }} -> ({t}, {t})

    %res = linalg.generic {{
      indexing_maps = [#map_bcast, #map_bcast, #map_2d],
      iterator_types = ["parallel", "parallel"]
    }} ins(%re, %im : {t}, {t})
      outs(%z_out : {tc})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%dr: f64, %di: f64, %cur: f64):
      %j = linalg.index 1 : index
      %is0 = arith.cmpi eq, %j, %c0 : index
      %d = arith.select %is0, %dr, %di : f64
{upd}
    }} -> {tc}
    return %res : {tc}
  }}
"""


def _emit_scale_complex_tile() -> str:
    t = f"tensor<{TILE * 2}xf64>"
    return f"""  func.func @pw_scale_complex_tile64(
      %z_in: {t} {{llvm.noalias}},
      %scale: f64,
      %z_out: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> {t} attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %scaled = linalg.generic {{
      indexing_maps = [{maps(2)}],
      iterator_types = ["parallel"]
    }} ins(%z_in : {t})
      outs(%e : {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%v: f64, %o: f64):
      %p = arith.mulf %v, %scale : f64
      linalg.yield %p : f64
    }} -> {t}

    %res = linalg.generic {{
      indexing_maps = [{maps(2)}],
      iterator_types = ["parallel"]
    }} ins(%scaled : {t})
      outs(%z_out : {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%p: f64, %o: f64):
      linalg.yield %p : f64
    }} -> {t}
    return %res : {t}
  }}
"""


def _emit_halo_add_tile() -> str:
    t = f"tensor<{TILE}xf64>"
    return f"""  func.func @pw_halo_add_tile64(
      %src: {t} {{llvm.noalias}},
      %dst: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> {t} attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %s = linalg.generic {{
      indexing_maps = [{maps(2)}],
      iterator_types = ["parallel"]
    }} ins(%src : {t})
      outs(%e : {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%v: f64, %o: f64):
      linalg.yield %v : f64
    }} -> {t}

    %res = linalg.generic {{
      indexing_maps = [{maps(2)}],
      iterator_types = ["parallel"]
    }} ins(%s : {t})
      outs(%dst : {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%v: f64, %cur: f64):
      %sum = arith.addf %cur, %v : f64
      linalg.yield %sum : f64
    }} -> {t}
    return %res : {t}
  }}
"""


def gen_pw_kernels() -> str:
    parts: List[str] = [
        _emit_ray_ig_vec_tile(False),
        _emit_ray_ig_vec_tile(True),
        _emit_ray_ig_const_tile(False),
        _emit_ray_ig_const_tile(True),
        _emit_scale_complex_tile(),
        _emit_halo_add_tile(),
    ]
    header = (
        "// Generated by gen_pw_payloads.py — Region 5 Distributed PW / Ray-Space Kernels\n"
        "#map_1d = affine_map<(d0) -> (d0)>\n"
        "#map_2d = affine_map<(d0, d1) -> (d0, d1)>\n"
        "#map_bcast = affine_map<(d0, d1) -> (d0)>\n"
        "module {\n"
    )
    return header + "\n".join(parts) + "}\n"


GENERATORS = {
    "pw_kernels": gen_pw_kernels,
}


if __name__ == "__main__":
    run_generator_cli("Generate parametric CP2K PW/FFT MLIR payloads", GENERATORS)
