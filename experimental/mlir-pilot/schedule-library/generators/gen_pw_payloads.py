#!/usr/bin/env python3
"""Parametric MLIR payload generator for CP2K Distributed FFT / PW Transfer Pipeline (Region 5+).

Generates `pw_kernels.mlir` covering reusable PW ray-space, G-space, halo, and
real/complex pack-unpack kernels:
  1. `pw_ray_ig_vec_{over,accum}_tile64`:
       z_out[i] (=|+=) (alpha * (-Im(z_in[i]) * g_vec[i]), alpha * (Re(z_in[i]) * g_vec[i]))
     Reused by ray-space X-FFT chunks, pw_derive_axpy, AND cp2k_ig_mul_ortho_dp (alpha=1)!
  2. `pw_ray_ig_const_{over,accum}_tile64`:
       z_out[i] (=|+=) (-Im(z_in[i]) * g_val, Re(z_in[i]) * g_val)
  3. `pw_scale_complex_tile64`:
       z_out[i] = scale * z_in[i]
  4. `pw_halo_add_tile64`:
       dst[i] += src[i]
  5. `pw_r2c_tile64` & `pw_c2r_tile64`:
       dst[i] = (src[i], 0.0) and dst[i] = Re(src[i])
  6. `pw_pack_pair_tile64`, `pw_pack_pair_scaled_tile64`, `pw_unpack_pair_{over,accum}_tile64`:
       Replaces ~256 LOC of duplicated handwritten AVX-512/AVX2 intrinsics in `src/pw/pw_copy_kernels.c`.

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


def _emit_r2c_tile() -> str:
    t = f"tensor<{TILE}xf64>"
    tc = f"tensor<{TILE}x2xf64>"
    return f"""  func.func @pw_r2c_tile64(
      %src: {t} {{llvm.noalias}},
      %dst: {tc} {{bufferization.writable = true, llvm.noalias}}
  ) -> {tc} attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %c0 = arith.constant 0 : index
    %z = arith.constant 0.0 : f64
    %e = tensor.empty() : {t}
    %re = linalg.generic {{
      indexing_maps = [{maps(2)}],
      iterator_types = ["parallel"]
    }} ins(%src : {t})
      outs(%e : {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%v: f64, %o: f64):
      linalg.yield %v : f64
    }} -> {t}

    %res = linalg.generic {{
      indexing_maps = [#map_bcast, #map_2d],
      iterator_types = ["parallel", "parallel"]
    }} ins(%re : {t})
      outs(%dst : {tc})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%v: f64, %o: f64):
      %j = linalg.index 1 : index
      %is0 = arith.cmpi eq, %j, %c0 : index
      %d = arith.select %is0, %v, %z : f64
      linalg.yield %d : f64
    }} -> {tc}
    return %res : {tc}
  }}
"""


def _emit_c2r_tile() -> str:
    t = f"tensor<{TILE}xf64>"
    return f"""  func.func @pw_c2r_tile64(
      %src: tensor<{TILE * 2}xf64> {{llvm.noalias}},
      %dst: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> {t} attributes {{pilot.pattern = "mem_interleaved"}} {{
    %c2 = arith.constant 2 : index
    %e = tensor.empty() : {t}
    %re = linalg.generic {{
      indexing_maps = [#map_1d],
      iterator_types = ["parallel"]
    }} outs(%e : {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%o: f64):
      %i = linalg.index 0 : index
      %i2 = arith.muli %i, %c2 : index
      %zr = tensor.extract %src[%i2] : tensor<{TILE * 2}xf64>
      linalg.yield %zr : f64
    }} -> {t}

    %res = linalg.generic {{
      indexing_maps = [{maps(2)}],
      iterator_types = ["parallel"]
    }} ins(%re : {t})
      outs(%dst : {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%v: f64, %o: f64):
      linalg.yield %v : f64
    }} -> {t}
    return %res : {t}
  }}
"""


def _emit_pack_pair_tile(scaled: bool) -> str:
    t = f"tensor<{TILE}xf64>"
    tc = f"tensor<{TILE}x2xf64>"
    if scaled:
        name = "pw_pack_pair_scaled_tile64"
        sig = f"%a: {t} {{llvm.noalias}}, %b: {t} {{llvm.noalias}}, %ska: {t} {{llvm.noalias}}, %skb: {t} {{llvm.noalias}}, %sa: f64, %sb: f64"
        ins_v = "%a, %b, %ska, %skb"
        ins_t = f"{t}, {t}, {t}, {t}"
        n_m = 6
        bb = "%va: f64, %vb: f64, %vska: f64, %vskb: f64, %o0: f64, %o1: f64"
        body = """      %pa = arith.mulf %vska, %va : f64
      %pb = arith.mulf %vskb, %vb : f64
      %xa = arith.mulf %sa, %pa : f64
      %xb = arith.mulf %sb, %pb : f64"""
    else:
        name = "pw_pack_pair_tile64"
        sig = f"%a: {t} {{llvm.noalias}}, %b: {t} {{llvm.noalias}}, %sa: f64, %sb: f64"
        ins_v = "%a, %b"
        ins_t = f"{t}, {t}"
        n_m = 4
        bb = "%va: f64, %vb: f64, %o0: f64, %o1: f64"
        body = """      %xa = arith.mulf %sa, %va : f64
      %xb = arith.mulf %sb, %vb : f64"""
    return f"""  func.func @{name}(
      {sig},
      %dst: {tc} {{bufferization.writable = true, llvm.noalias}}
  ) -> {tc} attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %c0 = arith.constant 0 : index
    %e = tensor.empty() : {t}
    %re, %im = linalg.generic {{
      indexing_maps = [{maps(n_m)}],
      iterator_types = ["parallel"]
    }} ins({ins_v} : {ins_t})
      outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0({bb}):
{body}
      linalg.yield %xa, %xb : f64, f64
    }} -> ({t}, {t})

    %res = linalg.generic {{
      indexing_maps = [#map_bcast, #map_bcast, #map_2d],
      iterator_types = ["parallel", "parallel"]
    }} ins(%re, %im : {t}, {t})
      outs(%dst : {tc})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%vr: f64, %vi: f64, %o: f64):
      %j = linalg.index 1 : index
      %is0 = arith.cmpi eq, %j, %c0 : index
      %d = arith.select %is0, %vr, %vi : f64
      linalg.yield %d : f64
    }} -> {tc}
    return %res : {tc}
  }}
"""


def _emit_unpack_pair_tile(accum: bool) -> str:
    name = "pw_unpack_pair_accum_tile64" if accum else "pw_unpack_pair_over_tile64"
    t = f"tensor<{TILE}xf64>"
    upd = (
        "      %ra = arith.addf %oa, %vr : f64\n"
        "      %rb = arith.addf %ob, %vi : f64\n"
        "      linalg.yield %ra, %rb : f64, f64"
        if accum
        else "      linalg.yield %vr, %vi : f64, f64"
    )
    return f"""  func.func @{name}(
      %src: tensor<{TILE * 2}xf64> {{llvm.noalias}},
      %a_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %b_out: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> ({t}, {t}) attributes {{pilot.pattern = "mem_interleaved"}} {{
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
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
      %zr = tensor.extract %src[%i2] : tensor<{TILE * 2}xf64>
      %zi = tensor.extract %src[%i2p1] : tensor<{TILE * 2}xf64>
      linalg.yield %zr, %zi : f64, f64
    }} -> ({t}, {t})

    %ra, %rb = linalg.generic {{
      indexing_maps = [{maps(4)}],
      iterator_types = ["parallel"]
    }} ins(%re, %im : {t}, {t})
      outs(%a_out, %b_out : {t}, {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%vr: f64, %vi: f64, %oa: f64, %ob: f64):
{upd}
    }} -> ({t}, {t})
    return %ra, %rb : {t}, {t}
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
        _emit_r2c_tile(),
        _emit_c2r_tile(),
        _emit_pack_pair_tile(False),
        _emit_pack_pair_tile(True),
        _emit_unpack_pair_tile(False),
        _emit_unpack_pair_tile(True),
    ]
    header = (
        "// Generated by gen_pw_payloads.py — Distributed PW / Ray-Space / Pack-Unpack Kernels\n"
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
