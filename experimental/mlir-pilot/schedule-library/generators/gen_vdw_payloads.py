#!/usr/bin/env python3
"""Parametric MLIR payload generator for CP2K non-local vdW-DF (Regions 1, 2A, 2B).

Replaces ~3,295 LOC of hand-unrolled textual MLIR across 4 files with one
single source of mathematical truth per operator:
  1. vdw_spline_batch.mlir   : multi-channel forward cubic-spline theta (B in {4, 8})
  2. vdw_accum_batch.mlir    : multi-channel backward pot/hpot accum (B in {4, 8} x {first, add})
  3. vdw_energy_inplace.mlir : zero-pack WAR-safe in-place contraction (NQS_PAD in {20, 24})
  4. vdw_energy_packed.mlir  : Region 1 packed-ray contraction (unified on Schedule Library)

Zero external dependencies (Python 3 stdlib only). All target-specific vector
widths (VF, tile_q2) remain exclusively in schedule-library/targets/*.mlir.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

NQS = 20
TILE = 64
MAX_PLANE = 16777216
MAX_NX = 4096
MAX_KTAB_INPLACE = 1025
MAX_KTAB_PACKED = 65536


def _maps(n: int, name: str = "#map_1d") -> str:
    return ", ".join([name] * n)


def _types(n: int, ty: str) -> str:
    return ", ".join([ty] * n)


# =============================================================================
# 1. Region 2A (Forward): Multi-channel cubic-spline theta evaluation
# =============================================================================
def _emit_spline_tile(bcur: int) -> str:
    d2_len = bcur * NQS
    outs_sig = ",\n      ".join(
        f"%out{c}: tensor<{TILE}xf64> {{bufferization.writable = true}}" for c in range(bcur)
    )
    outs_ret = _types(bcur, f"tensor<{TILE}xf64>")
    c_consts = "\n    ".join(f"%c{c} = arith.constant {c} : i32" for c in range(bcur))
    off_consts = "\n    ".join(f"%off{c} = arith.constant {c * NQS} : i32" for c in range(1, bcur))
    ch_calc = "\n    ".join(f"%ch{c} = arith.addi %ch0, %c{c} : i32" for c in range(1, bcur))
    ve_calc = "\n    ".join(
        f"%il{c} = arith.cmpi eq, %ch{c}, %c19 : i32\n"
        f"    %ve{c} = arith.select %il{c}, %one, %zero : f64"
        for c in range(bcur)
    )
    out_vars = ", ".join(f"%out{c}" for c in range(bcur))
    res_vars = ", ".join(f"%r{c}" for c in range(bcur))
    bb_outs = ", ".join(f"%o{c}: f64" for c in range(bcur))
    yield_vars = ", ".join(f"%th{c}" for c in range(bcur))

    ch_blocks: List[str] = []
    for c in range(bcur):
        if c == 0:
            idx_block = (
                "      %l0 = arith.index_cast %lo0 : i32 to index\n"
                "      %h0 = arith.index_cast %hi0 : i32 to index"
            )
        else:
            idx_block = (
                f"      %i{c}l = arith.addi %lo0, %off{c} : i32\n"
                f"      %i{c}h = arith.addi %hi0, %off{c} : i32\n"
                f"      %l{c} = arith.index_cast %i{c}l : i32 to index\n"
                f"      %h{c} = arith.index_cast %i{c}h : i32 to index"
            )
        ch_blocks.append(f"""{idx_block}
      %d2l{c} = tensor.extract %d2y_blk[%l{c}] : tensor<{d2_len}xf64>
      %d2h{c} = tensor.extract %d2y_blk[%h{c}] : tensor<{d2_len}xf64>
      %ml{c} = arith.cmpi eq, %lo0, %ch{c} : i32
      %mh{c} = arith.cmpi eq, %hi0, %ch{c} : i32
      %yl{c} = arith.select %ml{c}, %one, %zero : f64
      %yh{c} = arith.select %mh{c}, %one, %zero : f64
      %ay{c} = arith.mulf %a, %yl{c} fastmath<contract> : f64
      %by{c} = arith.mulf %b, %yh{c} fastmath<contract> : f64
      %t1{c} = arith.addf %ay{c}, %by{c} fastmath<contract> : f64
      %cd{c} = arith.mulf %cw, %d2l{c} fastmath<contract> : f64
      %dd{c} = arith.mulf %dw, %d2h{c} fastmath<contract> : f64
      %t2{c} = arith.addf %cd{c}, %dd{c} fastmath<contract> : f64
      %p{c}  = arith.addf %t1{c}, %t2{c} fastmath<contract> : f64
      %v{c}  = arith.select %sat, %ve{c}, %p{c} : f64
      %th{c} = arith.mulf %v{c}, %rv : f64""")

    return f"""  func.func @vdw_spline_tile64_b{bcur}(
      %q_mesh: tensor<{NQS}xf64>, %d2y_blk: tensor<{d2_len}xf64>,
      %q0: tensor<{TILE}xf64>, %rho: tensor<{TILE}xf64>, %bin: tensor<{TILE}xi32>, %ch0: i32,
      {outs_sig}
  ) -> ({outs_ret}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    {c_consts}
    %c18 = arith.constant {NQS - 2} : i32
    %c19 = arith.constant {NQS - 1} : i32
    {off_consts}
    %c19_idx = arith.constant {NQS - 1} : index
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %six = arith.constant 6.0 : f64
    %x_end = tensor.extract %q_mesh[%c19_idx] : tensor<{NQS}xf64>
    %ef = tensor.empty() : tensor<{TILE}xf64>
    %ei = tensor.empty() : tensor<{TILE}xi32>
    %eb = tensor.empty() : tensor<{TILE}xi1>

    %a_t, %b_t, %cw_t, %dw_t, %lo_t, %sat_t = linalg.generic {{
      indexing_maps = [{_maps(8)}], iterator_types = ["parallel"]
    }} ins(%q0, %bin : tensor<{TILE}xf64>, tensor<{TILE}xi32>)
      outs(%ef, %ef, %ef, %ef, %ei, %eb : {_types(4, f"tensor<{TILE}xf64>")}, tensor<{TILE}xi32>, tensor<{TILE}xi1>)
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%qv: f64, %braw: i32, %oa: f64, %ob: f64, %oc: f64, %od: f64, %olo: i32, %osat: i1):
      %lo_sub = arith.subi %braw, %c1 : i32
      %lo_max = arith.maxsi %lo_sub, %c0 : i32
      %lo0 = arith.minsi %lo_max, %c18 : i32
      %hi0 = arith.addi %lo0, %c1 : i32
      %lo_idx = arith.index_cast %lo0 : i32 to index
      %hi_idx = arith.index_cast %hi0 : i32 to index
      %q_lo = tensor.extract %q_mesh[%lo_idx] : tensor<{NQS}xf64>
      %q_hi = tensor.extract %q_mesh[%hi_idx] : tensor<{NQS}xf64>
      %dx = arith.subf %q_hi, %q_lo : f64
      %dx2 = arith.mulf %dx, %dx : f64
      %cc = arith.divf %dx2, %six : f64
      %na = arith.subf %q_hi, %qv : f64
      %nb = arith.subf %qv, %q_lo : f64
      %a = arith.divf %na, %dx : f64
      %b = arith.divf %nb, %dx : f64
      %a2 = arith.mulf %a, %a : f64
      %a3 = arith.mulf %a2, %a : f64
      %am = arith.subf %a3, %a : f64
      %cw = arith.mulf %am, %cc : f64
      %b2 = arith.mulf %b, %b : f64
      %b3 = arith.mulf %b2, %b : f64
      %bm = arith.subf %b3, %b : f64
      %dw = arith.mulf %bm, %cc : f64
      %q_eq = arith.cmpf oeq, %qv, %x_end : f64
      %lo_eq = arith.cmpi eq, %lo0, %c18 : i32
      %sat = arith.andi %q_eq, %lo_eq : i1
      linalg.yield %a, %b, %cw, %dw, %lo0, %sat : f64, f64, f64, f64, i32, i1
    }} -> ({_types(4, f"tensor<{TILE}xf64>")}, tensor<{TILE}xi32>, tensor<{TILE}xi1>)

    {ch_calc}
    {ve_calc}

    {res_vars} = linalg.generic {{
      indexing_maps = [{_maps(7 + bcur)}], iterator_types = ["parallel"]
    }} ins(%a_t, %b_t, %cw_t, %dw_t, %lo_t, %sat_t, %rho :
          {_types(4, f"tensor<{TILE}xf64>")}, tensor<{TILE}xi32>, tensor<{TILE}xi1>, tensor<{TILE}xf64>)
      outs({out_vars} : {outs_ret})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%a: f64, %b: f64, %cw: f64, %dw: f64, %lo0: i32, %sat: i1, %rv: f64, {bb_outs}):
      %hi0 = arith.addi %lo0, %c1 : i32
{chr(10).join(ch_blocks)}
      linalg.yield {yield_vars} : {_types(bcur, "f64")}
    }} -> ({outs_ret})
    return {res_vars} : {outs_ret}
  }}
"""


def _emit_spline_plane(bcur: int) -> str:
    d2_len = bcur * NQS
    pt = f"tensor<{MAX_PLANE}xf64>"
    outs_sig = ",\n      ".join(f"%out{c}: {pt} {{bufferization.writable = true}}" for c in range(bcur))
    rets = _types(bcur, pt)
    r_vars = ", ".join(f"%r{c}" for c in range(bcur))
    iter_args = ", ".join(f"%o{c} = %out{c}" for c in range(bcur))
    extr = "\n      ".join(f"%o{c}_s = tensor.extract_slice %o{c}[%i0] [{TILE}] [1] : {pt} to tensor<{TILE}xf64>" for c in range(bcur))
    t_vars = ", ".join(f"%t{c}" for c in range(bcur))
    o_s_vars = ", ".join(f"%o{c}_s" for c in range(bcur))
    ins = "\n      ".join(f"%n{c} = tensor.insert_slice %t{c} into %o{c}[%i0] [{TILE}] [1] : tensor<{TILE}xf64> into {pt}" for c in range(bcur))
    n_vars = ", ".join(f"%n{c}" for c in range(bcur))
    return f"""  func.func @vdw_spline_theta_b{bcur}_plane(
      %n_vec: index, %q_mesh: tensor<{NQS}xf64>, %d2y_blk: tensor<{d2_len}xf64>,
      %q0: {pt}, %rho: {pt}, %bin: tensor<{MAX_PLANE}xi32>, %ch0: i32,
      {outs_sig}
  ) -> ({rets}) {{
    %c0 = arith.constant 0 : index
    %c64 = arith.constant {TILE} : index
    {r_vars} = scf.for %i0 = %c0 to %n_vec step %c64 iter_args({iter_args}) -> ({rets}) {{
      %q0_s  = tensor.extract_slice %q0[%i0] [{TILE}] [1] : {pt} to tensor<{TILE}xf64>
      %rho_s = tensor.extract_slice %rho[%i0] [{TILE}] [1] : {pt} to tensor<{TILE}xf64>
      %bin_s = tensor.extract_slice %bin[%i0] [{TILE}] [1] : tensor<{MAX_PLANE}xi32> to tensor<{TILE}xi32>
      {extr}
      {t_vars} = func.call @vdw_spline_tile64_b{bcur}(
          %q_mesh, %d2y_blk, %q0_s, %rho_s, %bin_s, %ch0, {o_s_vars})
          : (tensor<{NQS}xf64>, tensor<{d2_len}xf64>, tensor<{TILE}xf64>, tensor<{TILE}xf64>, tensor<{TILE}xi32>, i32, {_types(bcur, f"tensor<{TILE}xf64>")})
          -> ({_types(bcur, f"tensor<{TILE}xf64>")})
      {ins}
      scf.yield {n_vars} : {rets}
    }}
    return {r_vars} : {rets}
  }}
"""


def gen_vdw_spline_batch() -> str:
    body = "".join(_emit_spline_tile(b) + "\n" + _emit_spline_plane(b) + "\n" for b in (4, 8))
    return f"// Generated by gen_vdw_payloads.py — Region 2A Forward Multi-Channel Spline\n#map_1d = affine_map<(d0) -> (d0)>\nmodule {{\n{body}}}\n"


# =============================================================================
# 2. Region 2A (Backward): Multi-channel potential & hpot accumulation
# =============================================================================
def _emit_accum_tile(bcur: int, is_first: bool) -> str:
    mode = "first" if is_first else "add"
    d2_len = bcur * NQS
    u_sig = ", ".join(f"%u{c}: tensor<{TILE}xf64>" for c in range(bcur))
    u_vars = ", ".join(f"%u{c}" for c in range(bcur))
    uv_bb = ", ".join(f"%uv{c}: f64" for c in range(bcur))
    c_consts = "\n    ".join(f"%c{c} = arith.constant {c} : i32" for c in range(bcur))
    off_consts = "\n    ".join(f"%off{c} = arith.constant {c * NQS} : i32" for c in range(1, bcur))
    ch_calc = "\n    ".join(f"%ch{c} = arith.addi %ch0, %c{c} : i32" for c in range(1, bcur))
    il_calc = "\n    ".join(f"%is_last{c} = arith.cmpi eq, %ch{c}, %c19 : i32" for c in range(bcur))

    ch_blocks: List[str] = []
    for c in range(bcur):
        if c == 0:
            idx_block = (
                "      %l0 = arith.index_cast %lo0 : i32 to index\n"
                "      %h0 = arith.index_cast %hi0 : i32 to index"
            )
            acc_p_line = "      %acc_p0 = arith.addf %po, %pa0 : f64" if not is_first else "      %acc_p0 = arith.addf %zero, %pa0 : f64"
            acc_h_line = "      %acc_h0 = arith.addf %ho, %ha0 : f64" if not is_first else "      %acc_h0 = arith.addf %zero, %ha0 : f64"
            if is_first:
                # Overwrite: do NOT reference %po/%ho so bufferization eliminates pot/hpot loads!
                acc_p_line = ""
                acc_h_line = ""
        else:
            idx_block = (
                f"      %i{c}l = arith.addi %lo0, %off{c} : i32\n"
                f"      %i{c}h = arith.addi %hi0, %off{c} : i32\n"
                f"      %l{c} = arith.index_cast %i{c}l : i32 to index\n"
                f"      %h{c} = arith.index_cast %i{c}h : i32 to index"
            )
            prev_p = "%pa0" if (c == 1 and is_first) else f"%acc_p{c - 1}"
            prev_h = "%ha0" if (c == 1 and is_first) else f"%acc_h{c - 1}"
            acc_p_line = f"      %acc_p{c} = arith.addf {prev_p}, %pa{c} : f64"
            acc_h_line = f"      %acc_h{c} = arith.addf {prev_h}, %ha{c} : f64"

        tail_acc = f"\n{acc_p_line}\n{acc_h_line}" if acc_p_line else ""
        ch_blocks.append(f"""{idx_block}
      %d2l{c} = tensor.extract %d2y_blk[%l{c}] : tensor<{d2_len}xf64>
      %d2h{c} = tensor.extract %d2y_blk[%h{c}] : tensor<{d2_len}xf64>
      %ml{c} = arith.cmpi eq, %lo0, %ch{c} : i32
      %mh{c} = arith.cmpi eq, %hi0, %ch{c} : i32
      %yl{c} = arith.select %ml{c}, %one, %zero : f64
      %yh{c} = arith.select %mh{c}, %one, %zero : f64
      %yd{c} = arith.subf %yh{c}, %yl{c} : f64
      %dp{c}0 = arith.mulf %yd{c}, %idq : f64
      %ed{c} = arith.mulf %ew, %d2l{c} fastmath<contract> : f64
      %dp{c}1 = arith.subf %dp{c}0, %ed{c} fastmath<contract> : f64
      %fd{c} = arith.mulf %fw, %d2h{c} fastmath<contract> : f64
      %dP{c} = arith.addf %dp{c}1, %fd{c} fastmath<contract> : f64
      %ay{c} = arith.mulf %a, %yl{c} fastmath<contract> : f64
      %by{c} = arith.mulf %b, %yh{c} fastmath<contract> : f64
      %p{c}0 = arith.addf %ay{c}, %by{c} fastmath<contract> : f64
      %cd{c} = arith.mulf %cw, %d2l{c} fastmath<contract> : f64
      %p{c}1 = arith.addf %p{c}0, %cd{c} fastmath<contract> : f64
      %dd{c} = arith.mulf %dw, %d2h{c} fastmath<contract> : f64
      %P{c}  = arith.addf %p{c}1, %dd{c} fastmath<contract> : f64
      %dPdr{c} = arith.mulf %dP{c}, %drv fastmath<contract> : f64
      %pt{c} = arith.addf %P{c}, %dPdr{c} fastmath<contract> : f64
      %pn{c} = arith.mulf %uv{c}, %pt{c} fastmath<contract> : f64
      %ps{c} = arith.select %is_last{c}, %uv{c}, %zero : f64
      %pa{c} = arith.select %skip, %ps{c}, %pn{c} : f64
      %udp{c} = arith.mulf %uv{c}, %dP{c} : f64
      %pr{c} = arith.mulf %udp{c}, %dgv : f64
      %ha{c} = arith.select %do_h, %pr{c}, %zero : f64{tail_acc}""")

    return f"""  func.func @vdw_accum_tile64_b{bcur}_{mode}(
      %q_mesh: tensor<{NQS}xf64>, %d2y_blk: tensor<{d2_len}xf64>,
      %q0: tensor<{TILE}xf64>, %dr: tensor<{TILE}xf64>, %dg: tensor<{TILE}xf64>,
      %bin: tensor<{TILE}xi32>, %ch0: i32,
      {u_sig},
      %pot: tensor<{TILE}xf64> {{bufferization.writable = true}},
      %hpot: tensor<{TILE}xf64> {{bufferization.writable = true}}
  ) -> (tensor<{TILE}xf64>, tensor<{TILE}xf64>) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    {c_consts}
    %c18 = arith.constant {NQS - 2} : i32
    %c19 = arith.constant {NQS - 1} : i32
    {off_consts}
    %c19_idx = arith.constant {NQS - 1} : index
    %true_i1 = arith.constant true
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %three = arith.constant 3.0 : f64
    %six = arith.constant 6.0 : f64
    %x_end = tensor.extract %q_mesh[%c19_idx] : tensor<{NQS}xf64>
    %ef = tensor.empty() : tensor<{TILE}xf64>
    %ei = tensor.empty() : tensor<{TILE}xi32>
    %eb = tensor.empty() : tensor<{TILE}xi1>

    %a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t = linalg.generic {{
      indexing_maps = [{_maps(14)}], iterator_types = ["parallel"]
    }} ins(%q0, %dr, %dg, %bin : {_types(3, f"tensor<{TILE}xf64>")}, tensor<{TILE}xi32>)
      outs(%ef, %ef, %ef, %ef, %ef, %ef, %ef, %ei, %eb, %eb :
           {_types(7, f"tensor<{TILE}xf64>")}, tensor<{TILE}xi32>, tensor<{TILE}xi1>, tensor<{TILE}xi1>)
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%qv: f64, %drv: f64, %dgv: f64, %braw: i32,
         %oa: f64, %ob: f64, %oc: f64, %od: f64, %oe: f64, %of: f64, %oidq: f64,
         %olo: i32, %osk: i1, %omh: i1):
      %lo_sub = arith.subi %braw, %c1 : i32
      %lo_cl0 = arith.maxsi %lo_sub, %c0 : i32
      %lo_fw  = arith.minsi %lo_cl0, %c18 : i32
      %hi_fw  = arith.addi %lo_fw, %c1 : i32
      %hif_idx = arith.index_cast %hi_fw : i32 to index
      %x_hif  = tensor.extract %q_mesh[%hif_idx] : tensor<{NQS}xf64>
      %is_nan = arith.cmpf uno, %qv, %qv : f64
      %lt_max = arith.cmpi slt, %lo_fw, %c18 : i32
      %ge_nxt = arith.cmpf oge, %qv, %x_hif : f64
      %bump   = arith.andi %lt_max, %ge_nxt : i1
      %lo_bmp = arith.select %bump, %hi_fw, %lo_fw : i32
      %lo0    = arith.select %is_nan, %c18, %lo_bmp : i32
      %hi0    = arith.addi %lo0, %c1 : i32
      %lo_idx = arith.index_cast %lo0 : i32 to index
      %hi_idx = arith.index_cast %hi0 : i32 to index
      %q_lo   = tensor.extract %q_mesh[%lo_idx] : tensor<{NQS}xf64>
      %q_hi   = tensor.extract %q_mesh[%hi_idx] : tensor<{NQS}xf64>
      %dq     = arith.subf %q_hi, %q_lo : f64
      %dq_6   = arith.divf %dq, %six : f64
      %inv_dq = arith.divf %one, %dq : f64
      %na     = arith.subf %q_hi, %qv : f64
      %nb     = arith.subf %qv, %q_lo : f64
      %a      = arith.divf %na, %dq : f64
      %b      = arith.divf %nb, %dq : f64
      %a2     = arith.mulf %a, %a : f64
      %b2     = arith.mulf %b, %b : f64
      %a3     = arith.mulf %a2, %a : f64
      %b3     = arith.mulf %b2, %b : f64
      %am     = arith.subf %a3, %a : f64
      %bm     = arith.subf %b3, %b : f64
      %amdq   = arith.mulf %am, %dq : f64
      %bmdq   = arith.mulf %bm, %dq : f64
      %cw     = arith.mulf %amdq, %dq_6 : f64
      %dw     = arith.mulf %bmdq, %dq_6 : f64
      %ta2    = arith.mulf %three, %a2 : f64
      %tb2    = arith.mulf %three, %b2 : f64
      %em     = arith.subf %ta2, %one : f64
      %fm     = arith.subf %tb2, %one : f64
      %ew     = arith.mulf %em, %dq_6 : f64
      %fw     = arith.mulf %fm, %dq_6 : f64
      %q_eq   = arith.cmpf oeq, %qv, %x_end : f64
      %lo_eq  = arith.cmpi eq, %lo0, %c18 : i32
      %dr_eq  = arith.cmpf oeq, %drv, %zero : f64
      %dg_eq  = arith.cmpf oeq, %dgv, %zero : f64
      %s1     = arith.andi %q_eq, %lo_eq : i1
      %s2     = arith.andi %dr_eq, %dg_eq : i1
      %skip   = arith.andi %s1, %s2 : i1
      %mh     = arith.cmpf une, %qv, %x_end : f64
      linalg.yield %a, %b, %cw, %dw, %ew, %fw, %inv_dq, %lo0, %skip, %mh
        : f64, f64, f64, f64, f64, f64, f64, i32, i1, i1
    }} -> ({_types(7, f"tensor<{TILE}xf64>")}, tensor<{TILE}xi32>, tensor<{TILE}xi1>, tensor<{TILE}xi1>)

    {ch_calc}
    {il_calc}

    %p_out, %h_out = linalg.generic {{
      indexing_maps = [{_maps(14 + bcur)}], iterator_types = ["parallel"]
    }} ins(%a_t, %b_t, %cw_t, %dw_t, %ew_t, %fw_t, %idq_t, %lo_t, %sk_t, %mh_t, %dr, %dg, {u_vars} :
          {_types(7, f"tensor<{TILE}xf64>")}, tensor<{TILE}xi32>, tensor<{TILE}xi1>, tensor<{TILE}xi1>,
          {_types(2 + bcur, f"tensor<{TILE}xf64>")})
      outs(%pot, %hpot : tensor<{TILE}xf64>, tensor<{TILE}xf64>)
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%a: f64, %b: f64, %cw: f64, %dw: f64, %ew: f64, %fw: f64, %idq: f64,
         %lo0: i32, %skip: i1, %mh: i1, %drv: f64, %dgv: f64, {uv_bb}, %po: f64, %ho: f64):
      %hi0 = arith.addi %lo0, %c1 : i32
      %not_sk = arith.xori %skip, %true_i1 : i1
      %do_h = arith.andi %not_sk, %mh : i1
{chr(10).join(ch_blocks)}
      linalg.yield %acc_p{bcur - 1}, %acc_h{bcur - 1} : f64, f64
    }} -> (tensor<{TILE}xf64>, tensor<{TILE}xf64>)
    return %p_out, %h_out : tensor<{TILE}xf64>, tensor<{TILE}xf64>
  }}
"""


def _emit_accum_plane(bcur: int, is_first: bool) -> str:
    mode = "first" if is_first else "add"
    d2_len = bcur * NQS
    pt = f"tensor<{MAX_PLANE}xf64>"
    u_sig = ", ".join(f"%u{c}: {pt}" for c in range(bcur))
    u_extr = "\n      ".join(f"%u{c}_s = tensor.extract_slice %u{c}[%i0] [{TILE}] [1] : {pt} to tensor<{TILE}xf64>" for c in range(bcur))
    u_s_vars = ", ".join(f"%u{c}_s" for c in range(bcur))
    return f"""  func.func @vdw_accum_pot_b{bcur}_{mode}_plane(
      %n_vec: index, %q_mesh: tensor<{NQS}xf64>, %d2y_blk: tensor<{d2_len}xf64>,
      %q0: {pt}, %dr: {pt}, %dg: {pt}, %bin: tensor<{MAX_PLANE}xi32>, %ch0: i32,
      {u_sig},
      %pot: {pt} {{bufferization.writable = true}},
      %hpot: {pt} {{bufferization.writable = true}}
  ) -> ({pt}, {pt}) {{
    %c0 = arith.constant 0 : index
    %c64 = arith.constant {TILE} : index
    %pr, %hr = scf.for %i0 = %c0 to %n_vec step %c64 iter_args(%pc = %pot, %hc = %hpot) -> ({pt}, {pt}) {{
      %q0_s = tensor.extract_slice %q0[%i0] [{TILE}] [1] : {pt} to tensor<{TILE}xf64>
      %dr_s = tensor.extract_slice %dr[%i0] [{TILE}] [1] : {pt} to tensor<{TILE}xf64>
      %dg_s = tensor.extract_slice %dg[%i0] [{TILE}] [1] : {pt} to tensor<{TILE}xf64>
      %bn_s = tensor.extract_slice %bin[%i0] [{TILE}] [1] : tensor<{MAX_PLANE}xi32> to tensor<{TILE}xi32>
      {u_extr}
      %p_s  = tensor.extract_slice %pc[%i0] [{TILE}] [1] : {pt} to tensor<{TILE}xf64>
      %h_s  = tensor.extract_slice %hc[%i0] [{TILE}] [1] : {pt} to tensor<{TILE}xf64>
      %pn, %hn = func.call @vdw_accum_tile64_b{bcur}_{mode}(
          %q_mesh, %d2y_blk, %q0_s, %dr_s, %dg_s, %bn_s, %ch0, {u_s_vars}, %p_s, %h_s)
          : (tensor<{NQS}xf64>, tensor<{d2_len}xf64>, {_types(3, f"tensor<{TILE}xf64>")}, tensor<{TILE}xi32>, i32,
             {_types(bcur + 2, f"tensor<{TILE}xf64>")}) -> (tensor<{TILE}xf64>, tensor<{TILE}xf64>)
      %p_ins = tensor.insert_slice %pn into %pc[%i0] [{TILE}] [1] : tensor<{TILE}xf64> into {pt}
      %h_ins = tensor.insert_slice %hn into %hc[%i0] [{TILE}] [1] : tensor<{TILE}xf64> into {pt}
      scf.yield %p_ins, %h_ins : {pt}, {pt}
    }}
    return %pr, %hr : {pt}, {pt}
  }}
"""


def gen_vdw_accum_batch() -> str:
    blocks = [
        _emit_accum_tile(b, first) + "\n" + _emit_accum_plane(b, first) + "\n"
        for b in (4, 8)
        for first in (True, False)
    ]
    return f"// Generated by gen_vdw_payloads.py — Region 2A Backward Multi-Channel Potential Accum\n#map_1d = affine_map<(d0) -> (d0)>\nmodule {{\n{''.join(blocks)}}}\n"


# =============================================================================
# 3. Region 1 & Region 2B: Parametric Fused Contraction (Packed + In-Place)
# =============================================================================
def _emit_contraction_core(name: str, rows: int, pad: int, full: bool) -> str:
    k_ty = f"tensor<{NQS}x{pad}xf64>"
    t_ty = f"tensor<{rows}x{pad}xf64>"
    t20_ty = f"tensor<{rows}x{NQS}xf64>"
    p_ty = f"tensor<{pad}xf64>"
    pat = "contraction_2cons" if full else "contraction_1cons"
    y_arg = f"\n      %Y_init: {t_ty} {{bufferization.writable = true}}," if full else ""
    inv_arg = ", %inv_N: f64" if full else ""
    ret_ty = f"({t_ty}, f64)" if full else "f64"
    t_slice = (
        f"    %T_20 = tensor.extract_slice %T_snap[0, 0] [{rows}, {NQS}] [1, 1] : {t_ty} to {t20_ty}\n"
        if pad != NQS
        else ""
    )
    t_lhs = "%T_20" if pad != NQS else "%T_snap"
    scale_block = (
        f"""
    %Y = linalg.generic {{
      indexing_maps = [#map_2d, #map_2d], iterator_types = ["parallel", "parallel"]
    }} ins(%U : {t_ty}) outs(%Y_init : {t_ty}) attrs = {{pilot.role = "consumer_scale"}} {{
    ^bb0(%u: f64, %o: f64):
      %s = arith.mulf %inv_N, %u : f64
      linalg.yield %s : f64
    }} -> {t_ty}"""
        if full
        else ""
    )
    ret_stmt = f"return %Y, %E : {t_ty}, f64" if full else "return %E : f64"

    return f"""  func.func @{name}(
      %K0: {k_ty}, %K1: {k_ty}, %D0: {k_ty}, %D1: {k_ty},
      %T_snap: {t_ty},{y_arg}
      %A: f64, %B: f64, %C: f64, %D: f64{inv_arg}
  ) -> {ret_ty} attributes {{pilot.pattern = "{pat}"}} {{
    %zero = arith.constant 0.0 : f64
{t_slice}    %K_empty = tensor.empty() : {k_ty}
    %K = linalg.generic {{
      indexing_maps = [{_maps(5, "#map_2d")}], iterator_types = ["parallel", "parallel"]
    }} ins(%K0, %K1, %D0, %D1 : {_types(4, k_ty)}) outs(%K_empty : {k_ty}) attrs = {{pilot.role = "producer"}} {{
    ^bb0(%k0: f64, %k1: f64, %d0: f64, %d1: f64, %o: f64):
      %ak0 = arith.mulf %A, %k0 fastmath<contract> : f64
      %bk1 = arith.mulf %B, %k1 fastmath<contract> : f64
      %ab  = arith.addf %ak0, %bk1 fastmath<contract> : f64
      %cd0 = arith.mulf %C, %d0 fastmath<contract> : f64
      %dd1 = arith.mulf %D, %d1 fastmath<contract> : f64
      %cd  = arith.addf %cd0, %dd1 fastmath<contract> : f64
      %val = arith.addf %ab, %cd fastmath<contract> : f64
      linalg.yield %val : f64
    }} -> {k_ty}

    %U_empty = tensor.empty() : {t_ty}
    %U_zero = linalg.fill {{pilot.role = "fill_acc"}} ins(%zero : f64) outs(%U_empty : {t_ty}) -> {t_ty}
    %U = linalg.matmul {{pilot.role = "contraction"}} ins({t_lhs}, %K : {t20_ty}, {k_ty}) outs(%U_zero : {t_ty}) -> {t_ty}
{scale_block}
    %M_empty = tensor.empty() : {t_ty}
    %M = linalg.generic {{
      indexing_maps = [{_maps(3, "#map_2d")}], iterator_types = ["parallel", "parallel"]
    }} ins(%U, %T_snap : {t_ty}, {t_ty}) outs(%M_empty : {t_ty}) attrs = {{pilot.role = "consumer_dotmul"}} {{
    ^bb0(%u: f64, %t: f64, %o: f64):
      %p = arith.mulf %u, %t fastmath<contract> : f64
      linalg.yield %p : f64
    }} -> {t_ty}

    %P_empty = tensor.empty() : {p_ty}
    %P_zero = linalg.fill {{pilot.role = "fill_dotcol"}} ins(%zero : f64) outs(%P_empty : {p_ty}) -> {p_ty}
    %P = linalg.reduce {{ arith.addf }} ins(%M : {t_ty}) outs(%P_zero : {p_ty}) dimensions = [0] {{pilot.role = "consumer_dotcol"}}
    %E_empty = tensor.empty() : tensor<f64>
    %E_zero = linalg.fill ins(%zero : f64) outs(%E_empty : tensor<f64>) -> tensor<f64>
    %E_t = linalg.reduce {{ arith.addf }} ins(%P : {p_ty}) outs(%E_zero : tensor<f64>) dimensions = [0] {{pilot.role = "consumer_dotred"}}
    %E = tensor.extract %E_t[] : tensor<f64>
    {ret_stmt}
  }}
"""


def _emit_inplace_batch(pad: int, full: bool) -> str:
    kt = f"tensor<{MAX_KTAB_INPLACE}x{NQS}x{pad}xf64>"
    kp = f"tensor<{NQS}x{pad}xf64>"
    rt = f"tensor<{MAX_NX}x2x{pad}xf64>"
    t2 = f"tensor<2x{pad}xf64>"
    t4 = f"tensor<4x{pad}xf64>"
    name = f"vdw_batch_b2_inplace_pad{pad}" if full else f"vdw_batch_b2_eo_pad{pad}"
    wr = " {bufferization.writable = true}" if full else ""
    inv_sig = ", %inv_N: f64" if full else ""
    ret_ty = f"({rt}, f64)" if full else "f64"
    iter_decl = f"iter_args(%rc = %ray_ri, %ea = %z0) -> ({rt}, f64)" if full else "iter_args(%ea = %z0) -> (f64)"
    lhs_res = "%ray_out, %e_sum" if full else "%e_sum"
    ray_src = "%rc" if full else "%ray_ri"
    if full:
        call_block = f"""      %Y_e0 = tensor.empty() : {t4}
      %Y_res, %em = func.call @vdw_core_b2_full_pad{pad}(%K0, %K1, %D0, %D1, %T_sn, %Y_e0, %A, %B, %C, %D, %inv_N)
          : ({_types(4, kp)}, {t4}, {t4}, f64, f64, f64, f64, f64) -> ({t4}, f64)
      %Y1 = tensor.extract_slice %Y_res[0, 0] [2, {pad}] [1, 1] : {t4} to {t2}
      %Y2 = tensor.extract_slice %Y_res[2, 0] [2, {pad}] [1, 1] : {t4} to {t2}
      %rc1 = tensor.insert_slice %Y1 into %rc[%l1, 0, 0] [1, 2, {pad}] [1, 1, 1] : {t2} into {rt}
      %rc2 = tensor.insert_slice %Y2 into %rc1[%l2, 0, 0] [1, 2, {pad}] [1, 1, 1] : {t2} into {rt}"""
        yield_stmt = f"scf.yield %rc2, %en : {rt}, f64"
        ret_stmt = f"return %ray_out, %e_sum : {rt}, f64"
    else:
        call_block = f"""      %em = func.call @vdw_core_b2_eo_pad{pad}(%K0, %K1, %D0, %D1, %T_sn, %A, %B, %C, %D)
          : ({_types(4, kp)}, {t4}, f64, f64, f64, f64) -> f64"""
        yield_stmt = "scf.yield %en : f64"
        ret_stmt = "return %e_sum : f64"

    return f"""  func.func @{name}(
      %K_tab: {kt}, %D_tab: {kt}, %k_idx: tensor<16xi64>,
      %Av: tensor<16xf64>, %Bv: tensor<16xf64>, %Cv: tensor<16xf64>, %Dv: tensor<16xf64>,
      %ray_ri: {rt}{wr}, %nx: index, %l0: index, %nb: index{inv_sig}
  ) -> {ret_ty} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %z0 = arith.constant 0.0 : f64
    {lhs_res} = scf.for %m = %c0 to %nb step %c1 {iter_decl} {{
      %ki64 = tensor.extract %k_idx[%m] : tensor<16xi64>
      %ki   = arith.index_cast %ki64 : i64 to index
      %ki1  = arith.addi %ki, %c1 : index
      %A = tensor.extract %Av[%m] : tensor<16xf64>
      %B = tensor.extract %Bv[%m] : tensor<16xf64>
      %C = tensor.extract %Cv[%m] : tensor<16xf64>
      %D = tensor.extract %Dv[%m] : tensor<16xf64>
      %K0 = tensor.extract_slice %K_tab[%ki, 0, 0] [1, {NQS}, {pad}] [1, 1, 1] : {kt} to {kp}
      %K1 = tensor.extract_slice %K_tab[%ki1, 0, 0] [1, {NQS}, {pad}] [1, 1, 1] : {kt} to {kp}
      %D0 = tensor.extract_slice %D_tab[%ki, 0, 0] [1, {NQS}, {pad}] [1, 1, 1] : {kt} to {kp}
      %D1 = tensor.extract_slice %D_tab[%ki1, 0, 0] [1, {NQS}, {pad}] [1, 1, 1] : {kt} to {kp}
      %l1 = arith.addi %l0, %m : index
      %l2 = arith.subi %nx, %l1 : index
      %T1 = tensor.extract_slice {ray_src}[%l1, 0, 0] [1, 2, {pad}] [1, 1, 1] : {rt} to {t2}
      %T2 = tensor.extract_slice {ray_src}[%l2, 0, 0] [1, 2, {pad}] [1, 1, 1] : {rt} to {t2}
      %T_e0 = tensor.empty() : {t4}
      %T_s1 = tensor.insert_slice %T1 into %T_e0[0, 0] [2, {pad}] [1, 1] : {t2} into {t4}
      %T_sn = tensor.insert_slice %T2 into %T_s1[2, 0] [2, {pad}] [1, 1] : {t2} into {t4}
{call_block}
      %en  = arith.addf %ea, %em : f64
      {yield_stmt}
    }}
    {ret_stmt}
  }}
"""


def _emit_inplace_drivers(pad: int) -> str:
    kp = f"tensor<{NQS}x{pad}xf64>"
    rt = f"tensor<{MAX_NX}x2x{pad}xf64>"
    t2 = f"tensor<2x{pad}xf64>"
    single = f"""  func.func @vdw_single_b1_inplace_pad{pad}(
      %K0: {kp}, %K1: {kp}, %D0: {kp}, %D1: {kp},
      %ray_ri: {rt} {{bufferization.writable = true}}, %l_idx: index,
      %A: f64, %B: f64, %C: f64, %D: f64, %inv_N: f64
  ) -> ({rt}, f64) {{
    %T_s = tensor.extract_slice %ray_ri[%l_idx, 0, 0] [1, 2, {pad}] [1, 1, 1] : {rt} to {t2}
    %Y_e = tensor.empty() : {t2}
    %Y_res, %e = func.call @vdw_core_b1_full_pad{pad}(%K0, %K1, %D0, %D1, %T_s, %Y_e, %A, %B, %C, %D, %inv_N)
        : ({_types(4, kp)}, {t2}, {t2}, f64, f64, f64, f64, f64) -> ({t2}, f64)
    %ray_upd = tensor.insert_slice %Y_res into %ray_ri[%l_idx, 0, 0] [1, 2, {pad}] [1, 1, 1] : {t2} into {rt}
    return %ray_upd, %e : {rt}, f64
  }}
"""
    return _emit_inplace_batch(pad, True) + "\n" + _emit_inplace_batch(pad, False) + "\n" + single


def gen_vdw_energy_inplace() -> str:
    parts: List[str] = []
    for pad in (24, 20):
        for name, rows, full in [
            (f"vdw_core_b2_full_pad{pad}", 4, True),
            (f"vdw_core_b2_eo_pad{pad}", 4, False),
            (f"vdw_core_b1_full_pad{pad}", 2, True),
            (f"vdw_core_b1_eo_pad{pad}", 2, False),
        ]:
            parts.append(_emit_contraction_core(name, rows, pad, full))
        parts.append(_emit_inplace_drivers(pad))
    return f"// Generated by gen_vdw_payloads.py — Region 2B Zero-Pack In-Place Contraction\n#map_2d = affine_map<(d0, d1) -> (d0, d1)>\nmodule {{\n{''.join(parts)}}}\n"


def _emit_packed_batch(full: bool) -> str:
    kt = f"tensor<{MAX_KTAB_PACKED}x{NQS}x{NQS}xf64>"
    kp = f"tensor<{NQS}x{NQS}xf64>"
    bt = f"tensor<16x4x{NQS}xf64>"
    t4 = f"tensor<4x{NQS}xf64>"
    name = "vdw_batch_b2_full" if full else "vdw_batch_b2_eo"
    y_arg = f", %Y_batch: {bt} {{bufferization.writable = true}}" if full else ""
    inv_arg = ", %inv_N: f64" if full else ""
    ret_ty = f"({bt}, f64)" if full else "f64"
    lhs = "%Y_res, %E_res" if full else "%E_res"
    iter_decl = f"iter_args(%Y_cur = %Y_batch, %E_cur = %zero) -> ({bt}, f64)" if full else "iter_args(%E_cur = %zero) -> (f64)"
    if full:
        body_tail = f"""      %Y_m = tensor.extract_slice %Y_cur[%m, 0, 0] [1, 4, {NQS}] [1, 1, 1] : {bt} to {t4}
      %Y_out, %e_m = func.call @vdw_kernel_b2_full(%K0, %K1, %D0, %D1, %T_m, %Y_m, %A, %B, %C, %D, %inv_N)
          : ({_types(4, kp)}, {t4}, {t4}, f64, f64, f64, f64, f64) -> ({t4}, f64)
      %Y_next = tensor.insert_slice %Y_out into %Y_cur[%m, 0, 0] [1, 4, {NQS}] [1, 1, 1] : {t4} into {bt}
      %E_next = arith.addf %E_cur, %e_m : f64
      scf.yield %Y_next, %E_next : {bt}, f64"""
        ret_stmt = f"return %Y_res, %E_res : {bt}, f64"
    else:
        body_tail = f"""      %e_m = func.call @vdw_kernel_b2_eo(%K0, %K1, %D0, %D1, %T_m, %A, %B, %C, %D)
          : ({_types(4, kp)}, {t4}, f64, f64, f64, f64) -> f64
      %E_next = arith.addf %E_cur, %e_m : f64
      scf.yield %E_next : f64"""
        ret_stmt = "return %E_res : f64"

    return f"""  func.func @{name}(
      %K_tab: {kt}, %D_tab: {kt}, %k_idx: tensor<16xi64>,
      %Av: tensor<16xf64>, %Bv: tensor<16xf64>, %Cv: tensor<16xf64>, %Dv: tensor<16xf64>,
      %T_batch: {bt}{y_arg}, %n: index{inv_arg}
  ) -> {ret_ty} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant 0.0 : f64
    {lhs} = scf.for %m = %c0 to %n step %c1 {iter_decl} {{
      %ki64 = tensor.extract %k_idx[%m] : tensor<16xi64>
      %ki = arith.index_cast %ki64 : i64 to index
      %ki1 = arith.addi %ki, %c1 : index
      %K0 = tensor.extract_slice %K_tab[%ki, 0, 0] [1, {NQS}, {NQS}] [1, 1, 1] : {kt} to {kp}
      %K1 = tensor.extract_slice %K_tab[%ki1, 0, 0] [1, {NQS}, {NQS}] [1, 1, 1] : {kt} to {kp}
      %D0 = tensor.extract_slice %D_tab[%ki, 0, 0] [1, {NQS}, {NQS}] [1, 1, 1] : {kt} to {kp}
      %D1 = tensor.extract_slice %D_tab[%ki1, 0, 0] [1, {NQS}, {NQS}] [1, 1, 1] : {kt} to {kp}
      %T_m = tensor.extract_slice %T_batch[%m, 0, 0] [1, 4, {NQS}] [1, 1, 1] : {bt} to {t4}
      %A = tensor.extract %Av[%m] : tensor<16xf64>
      %B = tensor.extract %Bv[%m] : tensor<16xf64>
      %C = tensor.extract %Cv[%m] : tensor<16xf64>
      %D = tensor.extract %Dv[%m] : tensor<16xf64>
{body_tail}
    }}
    {ret_stmt}
  }}
"""


def gen_vdw_energy_packed() -> str:
    cores = "".join(
        _emit_contraction_core(name, rows, NQS, full)
        for name, rows, full in [
            ("vdw_kernel_b2_full", 4, True),
            ("vdw_kernel_b2_eo", 4, False),
            ("vdw_kernel_b1_full", 2, True),
            ("vdw_kernel_b1_eo", 2, False),
        ]
    )
    drivers = _emit_packed_batch(True) + "\n" + _emit_packed_batch(False)
    return f"// Generated by gen_vdw_payloads.py — Region 1 Packed-Ray Contraction (Schedule Library Unified)\n#map_2d = affine_map<(d0, d1) -> (d0, d1)>\nmodule {{\n{cores}{drivers}}}\n"


GENERATORS = {
    "vdw_spline_batch": gen_vdw_spline_batch,
    "vdw_accum_batch": gen_vdw_accum_batch,
    "vdw_energy_inplace": gen_vdw_energy_inplace,
    "vdw_energy_packed": gen_vdw_energy_packed,
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate parametric CP2K vdW MLIR payloads")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for generated .mlir files")
    ap.add_argument("--payload", default="all", choices=["all", *GENERATORS.keys()])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = list(GENERATORS.keys()) if args.payload == "all" else [args.payload]
    for name in names:
        (args.out_dir / f"{name}.mlir").write_text(GENERATORS[name]())


if __name__ == "__main__":
    main()
