#!/usr/bin/env python3
"""Parametric MLIR payload generator for CP2K non-local vdW-DF (Regions 1 & 2).

Generates two active production payloads through the reusable Schedule Library:
  1. `vdw_energy_packed.mlir` (`cpu_compute_bound` / `gpu_fused_compute`):
       Fused cubic-spline kernel interpolation + small contraction + energy reduction +
       scaled writeback (NQS = 20, B2 & B1, full & energy-only).
  2. `vdw_q0_kernels.mlir` (`cpu_memory_bound` / `gpu_fused_compute`):
       Target-agnostic vectorized `get_q0_on_grid_vdw` (Dion eqs. 11-12, Soler eq. 5)
       built on reusable `mlir_math_ops` (`cbrt_pos`, `log_pos`, `exp_f64`), replacing
       ~845 LOC of duplicated handwritten AVX-512/AVX2 intrinsics.

Superseded B=4/8 and pad24 payloads (vdw_spline_batch, vdw_accum_batch,
vdw_energy_inplace) were retired after Region 5 proved Hybrid B=2 + persistent WS
is 1.064x-1.088x faster with -209 to -410 MiB lower RSS.
"""
from __future__ import annotations

import math
from typing import List

from mlir_gen_common import TILE, maps as _maps, run_generator_cli, types as _types
from mlir_math_ops import ScalarMathBuilder

NQS = 20
MAX_KTAB_PACKED = 65536


# =============================================================================
# 1. Region 1: Parametric Fused Contraction (Packed-Ray, NQS = 20)
# =============================================================================
def _emit_contraction_core(name: str, rows: int, full: bool) -> str:
    k_ty = f"tensor<{NQS}x{NQS}xf64>"
    t_ty = f"tensor<{rows}x{NQS}xf64>"
    p_ty = f"tensor<{NQS}xf64>"
    pat = "contraction_2cons" if full else "contraction_1cons"
    y_arg = f"\n      %Y_init: {t_ty} {{bufferization.writable = true}}," if full else ""
    inv_arg = ", %inv_N: f64" if full else ""
    ret_ty = f"({t_ty}, f64)" if full else "f64"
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
    %K_empty = tensor.empty() : {k_ty}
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
    %U = linalg.matmul {{pilot.role = "contraction"}} ins(%T_snap, %K : {t_ty}, {k_ty}) outs(%U_zero : {t_ty}) -> {t_ty}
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
    iter_decl = (
        f"iter_args(%Y_cur = %Y_batch, %E_cur = %zero) -> ({bt}, f64)"
        if full
        else "iter_args(%E_cur = %zero) -> (f64)"
    )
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
        _emit_contraction_core(name, rows, full)
        for name, rows, full in (
            ("vdw_kernel_b2_full", 4, True),
            ("vdw_kernel_b2_eo", 4, False),
            ("vdw_kernel_b1_full", 2, True),
            ("vdw_kernel_b1_eo", 2, False),
        )
    )
    drivers = _emit_packed_batch(True) + "\n" + _emit_packed_batch(False)
    return (
        "// Generated by gen_vdw_payloads.py — Region 1 Packed-Ray Contraction (Schedule Library)\n"
        "#map_2d = affine_map<(d0, d1) -> (d0, d1)>\n"
        f"module {{\n{cores}{drivers}}}\n"
    )


# =============================================================================
# 2. Vectorized get_q0_on_grid_vdw (Dion eqs. 11-12, Soler eq. 5)
# =============================================================================
def gen_vdw_q0_kernels() -> str:
    b = ScalarMathBuilder()
    pi = 3.14159265358979323846264338
    lda_a = 0.031091
    lda_a1 = 0.2137
    b1, b2, b3, b4 = 7.5957, 3.5876, 1.6382, 0.49294
    c_kf = 3.09366772628013598e+00
    c_rs = 6.20350490899399976e-01
    c_lda1 = 8.0 * pi / 3.0 * lda_a
    c_dlda1 = 8.0 * pi / 9.0 * lda_a * lda_a1
    c_2a = 2.0 * lda_a

    # Input sanitization for vacuum lanes
    m_vac = b.cmpf("olt", "%vrho", "%epsr")
    rho_s = b.select(m_vac, b.fc(1.0), "%vrho")
    vgx = b.select(m_vac, b.fc(0.0), "%vgx_r")
    vgy = b.select(m_vac, b.fc(0.0), "%vgy_r")
    vgz = b.select(m_vac, b.fc(0.0), "%vgz_r")

    cbrt_rho = b.cbrt_pos(rho_s)
    kF = b.mul(b.fc(c_kf), cbrt_rho)
    r_s = b.div(b.fc(c_rs), cbrt_rho)
    sq_rs = b.sqrt(r_s)
    rs_32 = b.mul(r_s, sq_rs)
    rs2 = b.mul(r_s, r_s)

    g2 = b.fma(vgx, vgx, b.fma(vgy, vgy, b.mul(vgz, vgz)))
    den_g = b.mul(b.mul(b.fc(36.0), kF), b.mul(rho_s, rho_s))
    gpref = b.div("%neg_zab", den_g)
    gcorr = b.mul(gpref, g2)

    lda1 = b.mul(b.fc(c_lda1), b.fma(b.fc(lda_a1), r_s, b.fc(1.0)))
    lda2 = b.mul(
        b.fc(c_2a),
        b.fma(b.fc(b4), rs2, b.fma(b.fc(b3), rs_32, b.fma(b.fc(b2), r_s, b.mul(b.fc(b1), sq_rs)))),
    )
    inv_lda2 = b.div(b.fc(1.0), lda2)
    log_term = b.log_pos(b.add(b.fc(1.0), inv_lda2))

    q = b.add(kF, b.fma(lda1, log_term, gcorr))
    a = b.mul(q, "%inv_qcut")
    a_ok = b.andi(b.cmpf("ogt", a, b.fc(-1.0e24)), b.cmpf("olt", a, b.fc(1.0e24)))
    a_s = b.select(a_ok, a, b.fc(0.0))

    # Estrin evaluation of m_cut = 12 saturation polynomial + factored derivative
    a2 = b.mul(a_s, a_s)
    a4 = b.mul(a2, a2)
    a8 = b.mul(a4, a4)
    p0 = b.fma(a2, b.fma(b.fc(1.0 / 4.0), a_s, b.fc(1.0 / 3.0)), b.fma(b.fc(0.5), a_s, b.fc(1.0)))
    p1 = b.fma(a2, b.fma(b.fc(1.0 / 8.0), a_s, b.fc(1.0 / 7.0)), b.fma(b.fc(1.0 / 6.0), a_s, b.fc(1.0 / 5.0)))
    p2 = b.fma(a2, b.fma(b.fc(1.0 / 12.0), a_s, b.fc(1.0 / 11.0)), b.fma(b.fc(1.0 / 10.0), a_s, b.fc(1.0 / 9.0)))
    expon = b.mul(a_s, b.fma(a8, p2, b.fma(a4, p1, p0)))
    dq_poly = b.mul(b.mul(b.add(b.fc(1.0), a_s), b.add(b.fc(1.0), a2)), b.add(b.add(b.fc(1.0), a4), a8))

    exp_neg, exp_ok = b.exp_f64(b.neg(expon))
    vq0_raw = b.mul("%q_cut", b.sub(b.fc(1.0), exp_neg))
    dq0_dq = b.mul(dq_poly, exp_neg)
    vq0_c = b.select(b.cmpf("olt", vq0_raw, "%q_min"), "%q_min", vq0_raw)

    dlda2 = b.mul(
        b.fc(c_2a),
        b.fma(
            b.fc(2.0 * b4 / 3.0),
            rs2,
            b.fma(b.fc(b3 / 2.0), rs_32, b.fma(b.fc(b2 / 3.0), r_s, b.mul(b.fc(b1 / 6.0), sq_rs))),
        ),
    )
    t4 = b.div(b.mul(b.mul(lda1, dlda2), inv_lda2), b.add(b.fc(1.0), lda2))
    dq_dr = b.add(
        b.fnma(
            b.mul(b.fc(c_dlda1), r_s),
            log_term,
            b.fnma(b.fc(7.0 / 3.0), gcorr, b.mul(kF, b.fc(1.0 / 3.0))),
        ),
        t4,
    )
    vdr_c = b.mul(dq0_dq, dq_dr)
    vdg_c = b.mul(b.mul(b.mul(b.fc(2.0), rho_s), gpref), dq0_dq)

    q0_f = b.select(m_vac, "%q_cut", vq0_c)
    dr_f = b.select(m_vac, b.fc(0.0), vdr_c)
    dg_f = b.select(m_vac, b.fc(0.0), vdg_c)

    # Edge-lane bitmask for exact scalar fallback (exponent in [35,40], |a|>=1e24, exp subnormal/overflow)
    m_sat = b.andi(b.cmpf("oge", expon, b.fc(35.0)), b.cmpf("ole", expon, b.fc(40.0)))
    b0, b1i = b.ic(0, "i8"), b.ic(1, "i8")
    eb_a = b.select(a_ok, b0, b1i, "i8")
    eb_s = b.select(m_sat, b1i, b0, "i8")
    eb_e = b.select(exp_ok, b0, b1i, "i8")
    eb = b.select(m_vac, b0, b.ori(b.ori(eb_a, eb_s, "i8"), eb_e, "i8"), "i8")

    t = f"tensor<{TILE}xf64>"
    ti8 = f"tensor<{TILE}xi8>"
    hdr = "\n".join(b.header)
    body = "\n".join(b.lines)
    return f"""// Generated by gen_vdw_payloads.py — Target-Agnostic MLIR get_q0_on_grid_vdw
#map_1d = affine_map<(d0) -> (d0)>
module {{
  func.func @vdw_q0_tile64(
      %rho: {t} {{llvm.noalias}}, %gx: {t} {{llvm.noalias}},
      %gy: {t} {{llvm.noalias}}, %gz: {t} {{llvm.noalias}},
      %q_cut: f64, %q_min: f64, %Z_ab: f64, %epsr: f64,
      %q0_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %dr_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %dg_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %edge_out: {ti8} {{bufferization.writable = true, llvm.noalias}}
  ) -> ({t}, {t}, {t}, {ti8}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
{hdr}
    %inv_qcut = arith.divf {b.fc(1.0)}, %q_cut : f64
    %neg_zab = arith.negf %Z_ab : f64
    %r0, %r1, %r2, %r3 = linalg.generic {{
      indexing_maps = [{_maps(8)}],
      iterator_types = ["parallel"]
    }} ins(%rho, %gx, %gy, %gz : {_types(4, t)})
      outs(%q0_out, %dr_out, %dg_out, %edge_out : {_types(3, t)}, {ti8})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%vrho: f64, %vgx_r: f64, %vgy_r: f64, %vgz_r: f64, %oq: f64, %odr: f64, %odg: f64, %oe: i8):
{body}
      linalg.yield {q0_f}, {dr_f}, {dg_f}, {eb} : f64, f64, f64, i8
    }} -> ({t}, {t}, {t}, {ti8})
    return %r0, %r1, %r2, %r3 : {t}, {t}, {t}, {ti8}
  }}
}}
"""


GENERATORS = {
    "vdw_energy_packed": gen_vdw_energy_packed,
    "vdw_q0_kernels": gen_vdw_q0_kernels,
}


if __name__ == "__main__":
    run_generator_cli("Generate parametric CP2K vdW MLIR payloads", GENERATORS)
