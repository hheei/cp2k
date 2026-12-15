#!/usr/bin/env python3
"""Parametric MLIR payload generator for CP2K GPW XC GGA real-space/G-space pipeline (Region 3).

Generates `xc_gga_kernels.mlir` covering all 3 local XC GGA computational islands:
  1. Pre-LibXC fused gradient norms + total gradient (6 variants: 4 UKS + 2 RKS)
     - Eliminates 4-6 separate full-grid passes -> 1 fused SIMD pass (-35% to -50% traffic)
  2. Post-LibXC fused normalization + multiply + spin-pair complex pack (UKS) & fused
     div+scale (RKS)
     - Eliminates divide_by_norm_drho, pw_to_deriv_rho (3 grids = -67.5 MB/rank on PBE!),
       xc_mul_deriv, pw_axpy, pw_scale, and standalone xc_pack_r2c_pair (-39% to -64% traffic)
  3. G-space orthorhombic i*G multiplication without g_vec loads (overwrite & accumulate)
     - Uses `pilot.pattern = "mem_interleaved"` so LLVM InterleavedAccessPass emits contiguous
       loads + vpermt2d/vpermt2pd instead of slow gathers (-39% G-space traffic with dead
       pw_zero elimination)

All kernels compile through the SINGLE reusable Schedule Library (`cpu_memory_bound` on
x86_avx512/x86_avx2/arm_sve and `gpu_fused_compute` on nvidia_gpu sm_80) with ZERO
memref.alloc and ZERO target-specific code in this generator.
"""
from __future__ import annotations

import math
from typing import List

from mlir_gen_common import TILE, maps, run_generator_cli, types
from mlir_math_ops import ScalarMathBuilder


# =============================================================================
# 1. Pre-LibXC: Fused Gradient Norms (+ optional drho_tot = drhoa + drhob)
# =============================================================================
def _emit_grad_norm_lsd_tile(name: str, want_tot: bool, want_drho_tot: bool) -> str:
    need_sum = want_tot or want_drho_tot
    t = f"tensor<{TILE}xf64>"

    out_params = [
        f"%na_out: {t} {{bufferization.writable = true}}",
        f"%nb_out: {t} {{bufferization.writable = true}}",
    ]
    out_vars = ["%na_out", "%nb_out"]
    res_vars = ["%rna", "%rnb"]
    cons_outs_bb = ["%ona: f64", "%onb: f64"]
    cons_yield = ["%na", "%nb"]
    if want_tot:
        out_params.append(f"%nt_out: {t} {{bufferization.writable = true}}")
        out_vars.append("%nt_out")
        res_vars.append("%rnt")
        cons_outs_bb.append("%ont: f64")
        cons_yield.append("%nt")
    if want_drho_tot:
        for d in ("x", "y", "z"):
            out_params.append(f"%t{d}_out: {t} {{bufferization.writable = true}}")
            out_vars.append(f"%t{d}_out")
            res_vars.append(f"%rt{d}")
            cons_outs_bb.append(f"%ot{d}: f64")
            cons_yield.append(f"%s{d}")

    n_out = len(out_vars)
    prod_out_names = ["%sqa", "%sqb"] + (["%sqt", "%tx", "%ty", "%tz"] if need_sum else [])
    n_prod = len(prod_out_names)

    prod_extra = ""
    if need_sum:
        prod_extra = """      %sx = arith.addf %vx, %wx : f64
      %sy = arith.addf %vy, %wy : f64
      %sz = arith.addf %vz, %wz : f64
      %t0 = arith.mulf %sx, %sx fastmath<contract> : f64
      %t1 = arith.mulf %sy, %sy fastmath<contract> : f64
      %t2 = arith.mulf %sz, %sz fastmath<contract> : f64
      %ts0 = arith.addf %t0, %t1 fastmath<contract> : f64
      %ts1 = arith.addf %ts0, %t2 fastmath<contract> : f64
"""
    prod_yield_vals = "%as1, %bs1" + (", %ts1, %sx, %sy, %sz" if need_sum else "")
    prod_yield_tys = types(n_prod, "f64")
    prod_bb_outs = ", ".join(f"%po{k}: f64" for k in range(n_prod))

    cons_in_vars = ["%sqa", "%sqb"]
    cons_in_bb = ["%sa: f64", "%sb: f64"]
    cons_extra = ""
    if want_tot:
        cons_in_vars.append("%sqt")
        cons_in_bb.append("%st: f64")
        cons_extra += "      %nt = math.sqrt %st : f64\n"
    if want_drho_tot:
        cons_in_vars.extend(["%tx", "%ty", "%tz"])
        cons_in_bb.extend(["%sx: f64", "%sy: f64", "%sz: f64"])

    n_cons_in = len(cons_in_vars)

    return f"""  func.func @{name}(
      %ax: {t}, %ay: {t}, %az: {t},
      %bx: {t}, %by: {t}, %bz: {t},
      {", ".join(out_params)}
  ) -> ({types(n_out, t)}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    {", ".join(prod_out_names)} = linalg.generic {{
      indexing_maps = [{maps(6 + n_prod)}],
      iterator_types = ["parallel"]
    }} ins(%ax, %ay, %az, %bx, %by, %bz : {types(6, t)})
      outs({", ".join(["%e"] * n_prod)} : {types(n_prod, t)})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%vx: f64, %vy: f64, %vz: f64, %wx: f64, %wy: f64, %wz: f64, {prod_bb_outs}):
      %a0 = arith.mulf %vx, %vx fastmath<contract> : f64
      %a1 = arith.mulf %vy, %vy fastmath<contract> : f64
      %a2 = arith.mulf %vz, %vz fastmath<contract> : f64
      %as0 = arith.addf %a0, %a1 fastmath<contract> : f64
      %as1 = arith.addf %as0, %a2 fastmath<contract> : f64
      %b0 = arith.mulf %wx, %wx fastmath<contract> : f64
      %b1 = arith.mulf %wy, %wy fastmath<contract> : f64
      %b2 = arith.mulf %wz, %wz fastmath<contract> : f64
      %bs0 = arith.addf %b0, %b1 fastmath<contract> : f64
      %bs1 = arith.addf %bs0, %b2 fastmath<contract> : f64
{prod_extra}      linalg.yield {prod_yield_vals} : {prod_yield_tys}
    }} -> ({types(n_prod, t)})

    {", ".join(res_vars)} = linalg.generic {{
      indexing_maps = [{maps(n_cons_in + n_out)}],
      iterator_types = ["parallel"]
    }} ins({", ".join(cons_in_vars)} : {types(n_cons_in, t)})
      outs({", ".join(out_vars)} : {types(n_out, t)})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0({", ".join(cons_in_bb)}, {", ".join(cons_outs_bb)}):
      %na = math.sqrt %sa : f64
      %nb = math.sqrt %sb : f64
{cons_extra}      linalg.yield {", ".join(cons_yield)} : {types(n_out, "f64")}
    }} -> ({types(n_out, t)})
    return {", ".join(res_vars)} : {types(n_out, t)}
  }}
"""


def _emit_grad_norm_rks_tile(name: str, want_drho_tot: bool) -> str:
    t = f"tensor<{TILE}xf64>"
    out_params = [f"%nt_out: {t} {{bufferization.writable = true}}"]
    out_vars = ["%nt_out"]
    res_vars = ["%rnt"]
    cons_in_vars = ["%sq"]
    cons_in_bb = ["%s: f64"]
    cons_outs_bb = ["%ont: f64"]
    cons_yield = ["%nt"]
    if want_drho_tot:
        for d in ("x", "y", "z"):
            out_params.append(f"%t{d}_out: {t} {{bufferization.writable = true}}")
            out_vars.append(f"%t{d}_out")
            res_vars.append(f"%rt{d}")
            cons_in_vars.append(f"%d{d}")
            cons_in_bb.append(f"%v{d}: f64")
            cons_outs_bb.append(f"%ot{d}: f64")
            cons_yield.append(f"%v{d}")
    n_out = len(out_vars)
    n_in = len(cons_in_vars)
    ret_sig = f"({types(n_out, t)})" if n_out > 1 else t
    return f"""  func.func @{name}(
      %dx: {t}, %dy: {t}, %dz: {t},
      {", ".join(out_params)}
  ) -> {ret_sig} attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %sq = linalg.generic {{
      indexing_maps = [{maps(4)}],
      iterator_types = ["parallel"]
    }} ins(%dx, %dy, %dz : {types(3, t)})
      outs(%e : {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%vx: f64, %vy: f64, %vz: f64, %po0: f64):
      %s0 = arith.mulf %vx, %vx fastmath<contract> : f64
      %s1 = arith.mulf %vy, %vy fastmath<contract> : f64
      %s2 = arith.mulf %vz, %vz fastmath<contract> : f64
      %ss0 = arith.addf %s0, %s1 fastmath<contract> : f64
      %ss1 = arith.addf %ss0, %s2 fastmath<contract> : f64
      linalg.yield %ss1 : f64
    }} -> {t}

    {", ".join(res_vars)} = linalg.generic {{
      indexing_maps = [{maps(n_in + n_out)}],
      iterator_types = ["parallel"]
    }} ins({", ".join(cons_in_vars)} : {types(n_in, t)})
      outs({", ".join(out_vars)} : {types(n_out, t)})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0({", ".join(cons_in_bb)}, {", ".join(cons_outs_bb)}):
      %nt = math.sqrt %s : f64
      linalg.yield {", ".join(cons_yield)} : {types(n_out, "f64")}
    }} -> {ret_sig}
    return {", ".join(res_vars)} : {types(n_out, t)}
  }}
"""


# =============================================================================
# 2. Post-LibXC: Fused Normalization + Multiply + Complex Spin-Pair Pack & RKS
# =============================================================================
def _emit_div_norm_tile(name: str, has_tot: bool) -> str:
    """In-place negated normalization: d <- -d / max(n, drho_cutoff)."""
    t = f"tensor<{TILE}xf64>"
    n_ch = 3 if has_tot else 2
    tags = ("a", "b", "t") if has_tot else ("a", "b")
    in_params = ", ".join(f"%n{c}: {t}" for c in tags)
    out_params = ", ".join(f"%d{c}: {t} {{bufferization.writable = true}}" for c in tags)
    in_vars = ", ".join(f"%n{c}" for c in tags)
    out_vars = ", ".join(f"%d{c}" for c in tags)
    den_vars = ", ".join(f"%den{c}" for c in tags)
    res_vars = ", ".join(f"%r{c}" for c in tags)
    prod_bb_in = ", ".join(f"%vn{c}: f64" for c in tags)
    prod_bb_out = ", ".join(f"%po{c}: f64" for c in tags)
    prod_body = "\n".join(
        f"      %gt{c} = arith.cmpf ogt, %vn{c}, %cut : f64\n"
        f"      %m{c} = arith.select %gt{c}, %vn{c}, %cut : f64"
        for c in tags
    )
    prod_yield = ", ".join(f"%m{c}" for c in tags)
    cons_bb_in = ", ".join(f"%dm{c}: f64" for c in tags)
    cons_bb_out = ", ".join(f"%vd{c}: f64" for c in tags)
    cons_body = "\n".join(
        f"      %ng{c} = arith.negf %vd{c} : f64\n"
        f"      %q{c} = arith.divf %ng{c}, %dm{c} : f64"
        for c in tags
    )
    cons_yield = ", ".join(f"%q{c}" for c in tags)

    return f"""  func.func @{name}(
      {in_params}, %cut: f64,
      {out_params}
  ) -> ({types(n_ch, t)}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    {den_vars} = linalg.generic {{
      indexing_maps = [{maps(2 * n_ch)}],
      iterator_types = ["parallel"]
    }} ins({in_vars} : {types(n_ch, t)})
      outs({", ".join(["%e"] * n_ch)} : {types(n_ch, t)})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0({prod_bb_in}, {prod_bb_out}):
{prod_body}
      linalg.yield {prod_yield} : {types(n_ch, "f64")}
    }} -> ({types(n_ch, t)})

    {res_vars} = linalg.generic {{
      indexing_maps = [{maps(2 * n_ch)}],
      iterator_types = ["parallel"]
    }} ins({den_vars} : {types(n_ch, t)})
      outs({out_vars} : {types(n_ch, t)})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0({cons_bb_in}, {cons_bb_out}):
{cons_body}
      linalg.yield {cons_yield} : {types(n_ch, "f64")}
    }} -> ({types(n_ch, t)})
    return {res_vars} : {types(n_ch, t)}
  }}
"""


def _emit_post_mul_pack_tile(name: str, has_tot: bool) -> str:
    """Fused derivative*gradient (+ optional total term) -> interleaved complex tmp_c."""
    t = f"tensor<{TILE}xf64>"
    tc = f"tensor<{TILE}x2xf64>"
    if has_tot:
        sig = f"%fa: {t}, %fb: {t}, %ft: {t}, %dra: {t}, %drb: {t}"
        ins_vars = "%fa, %fb, %ft, %dra, %drb"
        n_in = 5
        bb_args = "%vfa: f64, %vfb: f64, %vft: f64, %va: f64, %vb: f64"
        body = """      %sum = arith.addf %va, %vb : f64
      %tt = arith.mulf %vft, %sum fastmath<contract> : f64
      %ra = arith.mulf %vfa, %va fastmath<contract> : f64
      %rb = arith.mulf %vfb, %vb fastmath<contract> : f64
      %r = arith.addf %ra, %tt fastmath<contract> : f64
      %m = arith.addf %rb, %tt fastmath<contract> : f64"""
    else:
        sig = f"%fa: {t}, %fb: {t}, %dra: {t}, %drb: {t}"
        ins_vars = "%fa, %fb, %dra, %drb"
        n_in = 4
        bb_args = "%vfa: f64, %vfb: f64, %va: f64, %vb: f64"
        body = """      %r = arith.mulf %vfa, %va fastmath<contract> : f64
      %m = arith.mulf %vfb, %vb fastmath<contract> : f64"""

    return f"""  func.func @{name}(
      {sig},
      %tmp_c: {tc} {{bufferization.writable = true}}
  ) -> {tc} attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %re, %im = linalg.generic {{
      indexing_maps = [{maps(n_in + 2)}],
      iterator_types = ["parallel"]
    }} ins({ins_vars} : {types(n_in, t)})
      outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0({bb_args}, %o0: f64, %o1: f64):
{body}
      linalg.yield %r, %m : f64, f64
    }} -> ({t}, {t})

    %c0 = arith.constant 0 : index
    %res = linalg.generic {{
      indexing_maps = [#map_bcast, #map_bcast, #map_2d],
      iterator_types = ["parallel", "parallel"]
    }} ins(%re, %im : {t}, {t})
      outs(%tmp_c : {tc})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%r: f64, %m: f64, %o: f64):
      %j = linalg.index 1 : index
      %is0 = arith.cmpi eq, %j, %c0 : index
      %val = arith.select %is0, %r, %m : f64
      linalg.yield %val : f64
    }} -> {tc}
    return %res : {tc}
  }}
"""


def _emit_post_div_pack_chunk64(has_tot: bool) -> str:
    """L1-hot 64-element fused driver: div_norm_tile64 immediately followed by mul_pack_tile64."""
    t = f"tensor<{TILE}xf64>"
    tc = f"tensor<{TILE}x2xf64>"
    if has_tot:
        return f"""  func.func @xc_post_div_pack_full_chunk64(
      %na: {t}, %nb: {t}, %nt: {t}, %cut: f64,
      %dra: {t}, %drb: {t},
      %da: {t} {{bufferization.writable = true}},
      %db: {t} {{bufferization.writable = true}},
      %dt: {t} {{bufferization.writable = true}},
      %tmp_c: {tc} {{bufferization.writable = true}}
  ) -> ({t}, {t}, {t}, {tc}) {{
    %fa, %fb, %ft = func.call @xc_div_norm_full_tile64(%na, %nb, %nt, %cut, %da, %db, %dt)
        : ({t}, {t}, {t}, f64, {t}, {t}, {t}) -> ({t}, {t}, {t})
    %rc = func.call @xc_post_mul_pack_full_tile64(%fa, %fb, %ft, %dra, %drb, %tmp_c)
        : ({t}, {t}, {t}, {t}, {t}, {tc}) -> {tc}
    return %fa, %fb, %ft, %rc : {t}, {t}, {t}, {tc}
  }}
"""
    return f"""  func.func @xc_post_div_pack_spin_chunk64(
      %na: {t}, %nb: {t}, %cut: f64,
      %dra: {t}, %drb: {t},
      %da: {t} {{bufferization.writable = true}},
      %db: {t} {{bufferization.writable = true}},
      %tmp_c: {tc} {{bufferization.writable = true}}
  ) -> ({t}, {t}, {tc}) {{
    %fa, %fb = func.call @xc_div_norm_spin_tile64(%na, %nb, %cut, %da, %db)
        : ({t}, {t}, f64, {t}, {t}) -> ({t}, {t})
    %rc = func.call @xc_post_mul_pack_spin_tile64(%fa, %fb, %dra, %drb, %tmp_c)
        : ({t}, {t}, {t}, {t}, {tc}) -> {tc}
    return %fa, %fb, %rc : {t}, {t}, {tc}
  }}
"""


def _emit_post_div_scale_rks_tile() -> str:
    """RKS single-pass fused post-LibXC: ft = -dt/max(nt, cut); dx,dy,dz *= ft (no dt writeback)."""
    t = f"tensor<{TILE}xf64>"
    return f"""  func.func @xc_post_div_scale_rks_tile64(
      %dt: {t}, %nt: {t}, %cut: f64,
      %dx: {t} {{bufferization.writable = true}},
      %dy: {t} {{bufferization.writable = true}},
      %dz: {t} {{bufferization.writable = true}}
  ) -> ({t}, {t}, {t}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %ft = linalg.generic {{
      indexing_maps = [{maps(3)}],
      iterator_types = ["parallel"]
    }} ins(%dt, %nt : {t}, {t})
      outs(%e : {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%vd: f64, %vn: f64, %po0: f64):
      %gt = arith.cmpf ogt, %vn, %cut : f64
      %den = arith.select %gt, %vn, %cut : f64
      %ng = arith.negf %vd : f64
      %q = arith.divf %ng, %den : f64
      linalg.yield %q : f64
    }} -> {t}

    %rx, %ry, %rz = linalg.generic {{
      indexing_maps = [{maps(4)}],
      iterator_types = ["parallel"]
    }} ins(%ft : {t})
      outs(%dx, %dy, %dz : {t}, {t}, {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%f: f64, %vx: f64, %vy: f64, %vz: f64):
      %px = arith.mulf %vx, %f fastmath<contract> : f64
      %py = arith.mulf %vy, %f fastmath<contract> : f64
      %pz = arith.mulf %vz, %f fastmath<contract> : f64
      linalg.yield %px, %py, %pz : f64, f64, f64
    }} -> ({t}, {t}, {t})
    return %rx, %ry, %rz : {t}, {t}, {t}
  }}
"""


# =============================================================================
# 3. G-space: Orthorhombic i*G Multiplication without g_vec (mem_interleaved)
# =============================================================================
def _emit_ig_mul_ortho_tile(accum: bool) -> str:
    name = "xc_ig_mul_ortho_accum_tile64" if accum else "xc_ig_mul_ortho_over_tile64"
    t = f"tensor<{TILE}xf64>"
    tc = f"tensor<{TILE}x2xf64>"
    upd_stmt = "      %upd = arith.addf %cur, %d : f64\n      linalg.yield %upd : f64" if accum else "      linalg.yield %d : f64"
    return f"""  func.func @{name}(
      %g_hat: tensor<{TILE * 3}xi32> {{llvm.noalias}},
      %z_in: tensor<{TILE * 2}xf64> {{llvm.noalias}},
      %dir_off: index, %b_dir: f64, %nyq: i32,
      %z_out: {tc} {{bufferization.writable = true, llvm.noalias}}
  ) -> {tc} attributes {{pilot.pattern = "mem_interleaved"}} {{
    %zero = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %e = tensor.empty() : {t}
    %re, %im = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%o0: f64, %o1: f64):
      %i = linalg.index 0 : index
      %i3 = arith.muli %i, %c3 : index
      %ig = arith.addi %i3, %dir_off : index
      %k = tensor.extract %g_hat[%ig] : tensor<{TILE * 3}xi32>
      %kf = arith.sitofp %k : i32 to f64
      %g_raw = arith.mulf %b_dir, %kf : f64
      %is_nyq = arith.cmpi eq, %k, %nyq : i32
      %g = arith.select %is_nyq, %zero, %g_raw : f64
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
{upd_stmt}
    }} -> {tc}
    return %res : {tc}
  }}
"""


def gen_xc_gga_kernels() -> str:
    parts: List[str] = [
        _emit_grad_norm_lsd_tile("xc_grad_norm_lsd_full_tile64", True, True),
        _emit_grad_norm_lsd_tile("xc_grad_norm_lsd_vdw_tile64", False, True),
        _emit_grad_norm_lsd_tile("xc_grad_norm_lsd_pbe_tile64", True, False),
        _emit_grad_norm_lsd_tile("xc_grad_norm_lsd_spin_tile64", False, False),
        _emit_grad_norm_rks_tile("xc_grad_norm_rks_vdw_tile64", True),
        _emit_grad_norm_rks_tile("xc_grad_norm_rks_tile64", False),
        _emit_div_norm_tile("xc_div_norm_spin_tile64", False),
        _emit_div_norm_tile("xc_div_norm_full_tile64", True),
        _emit_post_mul_pack_tile("xc_post_mul_pack_spin_tile64", False),
        _emit_post_mul_pack_tile("xc_post_mul_pack_full_tile64", True),
        _emit_post_div_pack_chunk64(False),
        _emit_post_div_pack_chunk64(True),
        _emit_post_div_scale_rks_tile(),
        _emit_ig_mul_ortho_tile(False),
        _emit_ig_mul_ortho_tile(True),
    ]
    header = (
        "// Generated by gen_xc_payloads.py — Region 3 GPW XC GGA Real-Space & G-Space Kernels\n"
        "#map_1d = affine_map<(d0) -> (d0)>\n"
        "#map_2d = affine_map<(d0, d1) -> (d0, d1)>\n"
        "#map_bcast = affine_map<(d0, d1) -> (d0)>\n"
        "module {\n"
    )
    return header + "\n".join(parts) + "}\n"


# =============================================================================
# 4. LibXC 7.0.0 UKS Fast-Path Kernels (LDA_C_PW id=12, GGA_X_OPTB86B_VDW id=171)
#    Built on reusable mlir_math_ops (cbrt_pos, log_pos, pow_m08_ge1); replaces
#    ~1,150 LOC of duplicated handwritten AVX-512/AVX2 intrinsics.
# =============================================================================
def _emit_xc_lda_c_pw_pol_tile() -> str:
    b = ScalarMathBuilder()
    pi = 3.141592653589793238462643383279502884197
    c_t3 = 1.442249570307408382321638310780109588392
    c_t6 = math.cbrt(1.0 / pi) if hasattr(math, "cbrt") else (1.0 / pi) ** (1.0 / 3.0)
    c_t8 = 1.587401051968199474751705639272308260391 ** 2
    c_t9 = c_t6 * c_t8
    c_t20_t8 = (c_t3 * c_t6) * c_t8
    c_t73 = 1.0 / (2.0 * 1.259921049894873164767210607278228350570 - 2.0)
    c_t134 = 1.0 / 1.709921
    a0, a1, a2 = 0.031091, 0.015545, 0.016887
    al0, al1, al2 = 0.21370, 0.20548, 0.11125
    b10, b11, b12 = 7.5957, 14.1189, 10.357
    b20, b21, b22 = 3.5876, 6.1977, 3.6231
    b30, b31, b32 = 1.6382, 3.3662, 0.88026
    b40, b41, b42 = 0.49294, 0.62517, 0.49671

    ra, rb = "%ra", "%rb"
    t10 = b.add(ra, rb)
    t11 = b.cbrt_pos(t10)
    t12 = b.div(b.fc(1.0), t11)
    t13 = b.mul(b.fc(c_t9), t12)
    t22 = b.mul(b.fc(c_t20_t8), t12)
    t23 = b.sqrt(t22)
    t31 = b.mul(t22, t23)
    t35 = b.mul(b.fc(0.25), t22)
    t38 = b.mul(t35, t35)
    t13_q = b.mul(b.fc(0.25), t13)
    t23_h = b.mul(b.fc(0.5), t23)
    t31_e = b.mul(b.fc(0.125), t31)

    def pw_ch(aa: float, al: float, b1: float, b2: float, b3: float, b4: float):
        ti = b.fma(b.fc(al * c_t3), t13_q, b.fc(1.0))
        t4_term = b.mul(b.fc(b4), t38)
        td = b.fma(b.fc(b1), t23_h, b.fma(b.fc(b2 * c_t3), t13_q, b.fma(b.fc(b3), t31_e, t4_term)))
        tu = b.add(b.fc(1.0), b.div(b.fc(0.5 / aa), td))
        tl = b.log_pos(tu)
        return ti, t4_term, td, tu, tl

    t16, t39, t40, t44, t45 = pw_ch(a0, al0, b10, b20, b30, b40)
    t46 = b.mul(b.fc(a0), b.mul(t16, t45))
    t47 = b.add(t46, t46)
    t80, t97, t98, t102, t103 = pw_ch(a1, al1, b11, b21, b31, b41)
    t110, t127, t128, t132, t133 = pw_ch(a2, al2, b12, b22, b32, b42)
    t135 = b.mul(t133, b.fc(c_t134))

    t48 = b.sub(ra, rb)
    t49 = b.mul(t48, t48)
    t50 = b.mul(t49, t49)
    t51 = b.mul(t10, t10)
    t52 = b.mul(t51, t51)
    t53 = b.div(b.fc(1.0), t52)
    t54 = b.mul(t50, t53)
    t55 = b.div(b.fc(1.0), t10)
    t56 = b.mul(t48, t55)
    t57 = b.add(b.fc(1.0), t56)
    t64 = b.sub(b.fc(1.0), t56)
    t61 = b.cbrt_pos(t57)
    t66 = b.cbrt_pos(t64)
    t69 = b.sub(b.fma(t61, t57, b.mul(t66, t64)), b.fc(2.0))
    t74 = b.mul(t69, b.fc(c_t73))

    t138 = b.fnma(b.fc(2.0 * a1), b.mul(t80, t103), b.fnma(b.fc(2.0 * a2), b.mul(t110, t135), t47))
    t139 = b.mul(t74, t138)
    t140 = b.mul(t54, t139)
    t143 = b.mul(t110, t135)
    t145 = b.mul(b.fc(2.0 * a2), b.mul(t74, t143))
    tzk0 = b.add(b.sub(t140, t47), t145)

    t149 = b.mul(t12, t55)
    t160 = b.mul(b.fc(c_t9), t149)
    t157 = b.div(b.fc(1.0), t23)
    t160_12 = b.mul(b.fc(1.0 / 12.0), t160)
    t160_0625 = b.mul(b.fc(0.0625), t160)
    t55_2_3 = b.mul(b.fc(2.0 / 3.0), t55)

    def pw_dterm(b1: float, b2: float, b3: float, t4_term: str) -> str:
        return b.neg(
            b.fma(
                b.fc(b1 * c_t3),
                b.mul(t157, t160_12),
                b.fma(
                    b.fc(b2 * c_t3),
                    t160_12,
                    b.fma(b.fc(b3 * c_t3), b.mul(t23, t160_0625), b.mul(t4_term, t55_2_3)),
                ),
            )
        )

    t153 = b.mul(b.fc(a0 * al0 * c_t3), b.mul(t160, b.mul(t45, b.fc(1.0 / 6.0))))
    t173 = pw_dterm(b10, b20, b30, t39)
    t176 = b.mul(b.div(t16, b.mul(t40, t40)), b.div(t173, t44))
    t222 = pw_dterm(b11, b21, b31, t97)
    t208_224 = b.mul(b.div(t80, b.mul(t98, t98)), b.div(t222, t102))
    t248 = pw_dterm(b12, b22, b32, t127)
    t233 = b.div(b.fc(1.0), b.mul(t128, t128))
    t268 = b.div(b.fc(c_t134), t132)
    t234_251 = b.mul(t110, b.mul(b.mul(t233, t248), t268))

    t253_1 = b.fma(
        b.fc(a1 * al1 * c_t3),
        b.mul(t160, b.mul(t103, b.fc(1.0 / 6.0))),
        b.sub(t208_224, b.add(t153, t176)),
    )
    t265_base = b.mul(b.fc(a2 * al2 * c_t3), b.mul(t160, b.mul(t135, b.fc(1.0 / 6.0))))
    t253 = b.add(b.add(t253_1, t265_base), t234_251)
    t255 = b.mul(t54, b.mul(t74, t253))
    t265 = b.mul(t74, t265_base)
    t270 = b.mul(t74, t234_251)

    t180 = b.mul(b.fc(4.0), b.mul(b.mul(b.mul(t49, t48), t53), t139))
    t185 = b.mul(b.fc(4.0), b.mul(b.mul(t54, t55), t139))
    t187 = b.mul(t48, b.mul(t55, t55))
    t188 = b.sub(t55, t187)
    t273 = b.sub(b.neg(t55), t187)
    df_dz = b.mul(b.mul(b.fc(4.0 / 3.0), b.sub(t61, t66)), b.fc(c_t73))
    t197 = b.mul(df_dz, t188)
    t282 = b.mul(df_dz, t273)
    t199 = b.mul(t54, b.mul(t197, t138))
    t258 = b.mul(b.fc(2.0 * a2), b.mul(t197, t143))
    t284 = b.mul(t54, b.mul(t282, t138))
    t287 = b.mul(b.fc(2.0 * a2), b.mul(t282, t143))

    common = b.sub(b.add(b.sub(b.add(t153, t176), t185), t255), b.add(t265, t270))
    tvrho0 = b.fma(t10, b.add(b.add(common, t180), b.add(t199, t258)), tzk0)
    tvrho1 = b.fma(t10, b.add(b.sub(common, t180), b.add(t284, t287)), tzk0)

    t = f"tensor<{TILE}xf64>"
    hdr = "\n".join(b.header)
    body = "\n".join(b.lines)
    return f"""  func.func @xc_lda_c_pw_pol_tile64(
      %ra_in: {t} {{llvm.noalias}}, %rb_in: {t} {{llvm.noalias}},
      %zk_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %vra_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %vrb_out: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> ({t}, {t}, {t}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
{hdr}
    %r0, %r1, %r2 = linalg.generic {{
      indexing_maps = [{maps(5)}],
      iterator_types = ["parallel"]
    }} ins(%ra_in, %rb_in : {t}, {t})
      outs(%zk_out, %vra_out, %vrb_out : {t}, {t}, {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%ra: f64, %rb: f64, %oz: f64, %ova: f64, %ovb: f64):
{body}
      linalg.yield {tzk0}, {tvrho0}, {tvrho1} : f64, f64, f64
    }} -> ({t}, {t}, {t})
    return %r0, %r1, %r2 : {t}, {t}, {t}
  }}
"""


def _emit_xc_gga_x_optb86b_pol_tile() -> str:
    b = ScalarMathBuilder()
    m_cbrtpi = 1.464591887561523263020142527263790391739
    m_cbrt2 = 1.259921049894873164767210607278228350570
    m_cbrt3 = 1.442249570307408382321638310780109588392
    mu_ge = 0.1234567901234567901234567901234567901235
    x2s = 0.1282782438530421943003109254455883701296
    beta = mu_ge * x2s * x2s
    cx = -0.375 * (m_cbrt3 / m_cbrtpi) * 2.0 * m_cbrt2
    cx_beta = cx * beta

    def spin_ch(r: str, s: str):
        c = b.cbrt_pos(r)
        r43 = b.mul(r, c)
        inv_r43 = b.div(b.fc(1.0), r43)
        inv_r83 = b.mul(inv_r43, inv_r43)
        u_raw = b.mul(b.mul(b.fc(beta), s), inv_r83)
        u_ok = b.cmpf("olt", u_raw, b.fc(1e16))
        u = b.select(u_ok, u_raw, b.fc(0.0))
        x = b.add(b.fc(1.0), u)
        w = b.pow_m08_ge1(x)
        uw = b.mul(u, w)
        e = b.mul(b.mul(b.fc(cx), r43), b.add(b.fc(1.0), uw))
        inv_x = b.div(b.fc(1.0), x)
        fp = b.mul(b.mul(w, b.fma(b.fc(0.2), u, b.fc(1.0))), inv_x)
        vr = b.mul(
            b.mul(b.fc(cx), c),
            b.mul(b.fc(4.0 / 3.0), b.fma(uw, b.mul(b.fms(b.fc(0.6), u, b.fc(1.0)), inv_x), b.fc(1.0))),
        )
        vs = b.mul(b.mul(b.fc(cx_beta), inv_r43), fp)
        return e, vr, vs, u_ok

    ea, vra, vsa, oka = spin_ch("%ra", "%saa")
    eb, vrb, vsb, okb = spin_ch("%rb", "%sbb")
    zk = b.div(b.add(ea, eb), b.add("%ra", "%rb"))
    edge = b.select(b.andi(oka, okb), b.ic(0, "i8"), b.ic(1, "i8"), "i8")

    t = f"tensor<{TILE}xf64>"
    ti8 = f"tensor<{TILE}xi8>"
    hdr = "\n".join(b.header)
    body = "\n".join(b.lines)
    return f"""  func.func @xc_gga_x_optb86b_pol_tile64(
      %ra_in: {t} {{llvm.noalias}}, %rb_in: {t} {{llvm.noalias}},
      %saa_in: {t} {{llvm.noalias}}, %sbb_in: {t} {{llvm.noalias}},
      %zk_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %vra_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %vrb_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %vsa_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %vsb_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %edge_out: {ti8} {{bufferization.writable = true, llvm.noalias}}
  ) -> ({t}, {t}, {t}, {t}, {t}, {ti8}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
{hdr}
    %r0, %r1, %r2, %r3, %r4, %r5 = linalg.generic {{
      indexing_maps = [{maps(10)}],
      iterator_types = ["parallel"]
    }} ins(%ra_in, %rb_in, %saa_in, %sbb_in : {types(4, t)})
      outs(%zk_out, %vra_out, %vrb_out, %vsa_out, %vsb_out, %edge_out : {types(5, t)}, {ti8})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%ra: f64, %rb: f64, %saa: f64, %sbb: f64, %oz: f64, %ova: f64, %ovb: f64, %osa: f64, %osb: f64, %oe: i8):
{body}
      linalg.yield {zk}, {vra}, {vrb}, {vsa}, {vsb}, {edge} : f64, f64, f64, f64, f64, i8
    }} -> ({t}, {t}, {t}, {t}, {t}, {ti8})
    return %r0, %r1, %r2, %r3, %r4, %r5 : {t}, {t}, {t}, {t}, {t}, {ti8}
  }}
"""


def gen_xc_libxc_kernels() -> str:
    return (
        "// Generated by gen_xc_payloads.py — Target-Agnostic MLIR LibXC 7.0.0 UKS Kernels\n"
        "#map_1d = affine_map<(d0) -> (d0)>\n"
        "module {\n"
        + _emit_xc_lda_c_pw_pol_tile()
        + "\n"
        + _emit_xc_gga_x_optb86b_pol_tile()
        + "}\n"
    )


GENERATORS = {
    "xc_gga_kernels": gen_xc_gga_kernels,
    "xc_libxc_kernels": gen_xc_libxc_kernels,
}


if __name__ == "__main__":
    run_generator_cli("Generate parametric CP2K XC GGA MLIR payloads", GENERATORS)
