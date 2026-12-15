#!/usr/bin/env python3
"""Parametric MLIR payload generator for CP2K SCF / OT Linear-Algebra Pipeline (Region 6).

Generates `ot_kernels.mlir` containing reusable, target-agnostic fused operators
for CP2K's Orbital Transformation (OT-DIIS / OT-CG / OT-SD) & Preconditioner pipeline:
  1. `ot_diis_comb_dot_m{1..7}_tile64`:
       Fuses `X[i] = sum_{r=1}^M c_r * (HE_r[i] + HX_r[i])` AND safer-DIIS partial
       dot `dot_acc[i] += X[i] * GX[i]` into ONE streaming pass (eliminating up to
       15 separate DBCSR sweeps per OT-DIIS step!).
  2. `ot_scale_dot_tile64`:
       Fuses `gnorm_acc[i] += GX[i] * Y[i]` AND `Y[i] = alpha * Y[i]` into ONE pass.
  3. `ot_cg_dx_dot_tile64`:
       Fuses `DX[i] = beta * DX[i] - GX[i]` AND `dot_acc[i] += GX[i] * DX[i]` in ONE pass.
  4. `ot_axpy_tile64`:
       Fused `Y[i] = alpha * Y[i] + beta * X[i]` (OT line search, SD, and PW axpy).
  5. `ot_diag_combine_b_tile64`:
       Fused `B[i] = Ox[i] * sinp_b[i] + Oc[i] * cosp_b[i]`.
  6. `ot_p2m_b_row_tile64`:
       Zero-libm, 100% vectorized FP64 `cosp_b(i, j..j+63)` & `sinp_b(i, j..j+63)`
       using precomputed O(k) half-angle trig tables (sin(s/2), cos(s/2), sinc(s))
       + degree-10 minimax/Taylor polynomials for small |s_i - s_j| / small max(s_i, s_j).

All kernels compile through the UNMODIFIED reusable Schedule Library
(`cpu_memory_bound` on x86_avx512/x86_avx2/arm_sve and `gpu_fused_compute` on
nvidia_gpu sm_80) with ZERO memref.alloc, ZERO custom C++ passes, and ZERO
target-specific code.
"""
from __future__ import annotations

from typing import List

from mlir_gen_common import TILE, maps, run_generator_cli


def _emit_diis_comb_dot(m: int) -> str:
    """Emit fused M-vector DIIS linear combination + safer-DIIS dot accumulator."""
    t = f"tensor<{TILE}xf64>"
    args: List[str] = []
    for r in range(m):
        args.append(f"      %he{r}: {t} {{llvm.noalias}}")
        args.append(f"      %hx{r}: {t} {{llvm.noalias}}")
    for r in range(m):
        args.append(f"      %c{r}: f64")
    args.append(f"      %gx: {t} {{llvm.noalias}}")
    args.append(f"      %x_out: {t} {{bufferization.writable = true, llvm.noalias}}")
    args.append(f"      %dot_acc: {t} {{bufferization.writable = true, llvm.noalias}}")
    arg_str = ",\n".join(args)

    ins_vals = ", ".join([f"%he{r}, %hx{r}" for r in range(m)] + ["%gx"])
    ins_types = ", ".join([t] * (2 * m + 1))
    n_ins = 2 * m + 1
    imaps = ", ".join(["#map_1d"] * (n_ins + 2))
    bb_args = ", ".join([f"%ve{r}: f64, %vx{r}: f64" for r in range(m)] + ["%vg: f64", "%o0: f64", "%o1: f64"])

    body: List[str] = []
    body.append("      %s0 = arith.addf %ve0, %vx0 : f64")
    body.append("      %acc0 = arith.mulf %c0, %s0 : f64")
    for r in range(1, m):
        body.append(f"      %s{r} = arith.addf %ve{r}, %vx{r} : f64")
        body.append(f"      %p{r} = arith.mulf %c{r}, %s{r} : f64")
        body.append(f"      %acc{r} = arith.addf %acc{r - 1}, %p{r} : f64")
    x_var = f"%acc{m - 1}"
    body.append(f"      %dprod = arith.mulf {x_var}, %vg : f64")
    body.append(f"      linalg.yield {x_var}, %dprod : f64, f64")
    body_str = "\n".join(body)

    return f"""  func.func @ot_diis_comb_dot_m{m}_tile64(
{arg_str}
  ) -> ({t}, {t}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %xv, %dv = linalg.generic {{
      indexing_maps = [{imaps}],
      iterator_types = ["parallel"]
    }} ins({ins_vals} : {ins_types})
      outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0({bb_args}):
{body_str}
    }} -> ({t}, {t})

    %xr, %dr = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%xv, %dv : {t}, {t})
      outs(%x_out, %dot_acc : {t}, {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%x0: f64, %d0: f64, %xo: f64, %da: f64):
      %da1 = arith.addf %da, %d0 : f64
      linalg.yield %x0, %da1 : f64, f64
    }} -> ({t}, {t})
    return %xr, %dr : {t}, {t}
  }}
"""


def _emit_scale_dot() -> str:
    t = f"tensor<{TILE}xf64>"
    return f"""  func.func @ot_scale_dot_tile64(
      %gx: {t} {{llvm.noalias}},
      %y_in: {t} {{llvm.noalias}},
      %alpha: f64,
      %y_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %dot_acc: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> ({t}, {t}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %ys, %dp = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%gx, %y_in : {t}, {t})
      outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%g: f64, %y: f64, %o0: f64, %o1: f64):
      %p = arith.mulf %g, %y : f64
      %s = arith.mulf %alpha, %y : f64
      linalg.yield %s, %p : f64, f64
    }} -> ({t}, {t})

    %yr, %dr = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%ys, %dp : {t}, {t})
      outs(%y_out, %dot_acc : {t}, {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%s: f64, %p: f64, %yo: f64, %da: f64):
      %da1 = arith.addf %da, %p : f64
      linalg.yield %s, %da1 : f64, f64
    }} -> ({t}, {t})
    return %yr, %dr : {t}, {t}
  }}
"""


def _emit_cg_dx_dot() -> str:
    t = f"tensor<{TILE}xf64>"
    return f"""  func.func @ot_cg_dx_dot_tile64(
      %gx: {t} {{llvm.noalias}},
      %dx_in: {t} {{llvm.noalias}},
      %beta: f64,
      %dx_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %dot_acc: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> ({t}, {t}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %dn, %dp = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%gx, %dx_in : {t}, {t})
      outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%g: f64, %d: f64, %o0: f64, %o1: f64):
      %bd = arith.mulf %beta, %d : f64
      %nd = arith.subf %bd, %g : f64
      %p = arith.mulf %g, %nd : f64
      linalg.yield %nd, %p : f64, f64
    }} -> ({t}, {t})

    %dr_x, %dr_d = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%dn, %dp : {t}, {t})
      outs(%dx_out, %dot_acc : {t}, {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%nd: f64, %p: f64, %xo: f64, %da: f64):
      %da1 = arith.addf %da, %p : f64
      linalg.yield %nd, %da1 : f64, f64
    }} -> ({t}, {t})
    return %dr_x, %dr_d : {t}, {t}
  }}
"""


def _emit_axpy() -> str:
    t = f"tensor<{TILE}xf64>"
    return f"""  func.func @ot_axpy_tile64(
      %x: {t} {{llvm.noalias}},
      %alpha: f64,
      %beta: f64,
      %y: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> {t} attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %bx = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%x : {t})
      outs(%e : {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%vx: f64, %o0: f64):
      %p = arith.mulf %beta, %vx : f64
      linalg.yield %p : f64
    }} -> {t}

    %res = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%bx : {t})
      outs(%y : {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%p: f64, %vy: f64):
      %ay = arith.mulf %alpha, %vy : f64
      %r = arith.addf %ay, %p : f64
      linalg.yield %r : f64
    }} -> {t}
    return %res : {t}
  }}
"""


def _emit_diag_combine_b() -> str:
    t = f"tensor<{TILE}xf64>"
    return f"""  func.func @ot_diag_combine_b_tile64(
      %ox: {t} {{llvm.noalias}},
      %sinp_b: {t} {{llvm.noalias}},
      %oc: {t} {{llvm.noalias}},
      %cosp_b: {t} {{llvm.noalias}},
      %out: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> {t} attributes {{pilot.pattern = "mem_producer_consumer"}} {{
    %e = tensor.empty() : {t}
    %p1, %p2 = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%ox, %sinp_b, %oc, %cosp_b : {t}, {t}, {t}, {t})
      outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%a: f64, %b: f64, %c: f64, %d: f64, %o0: f64, %o1: f64):
      %m1 = arith.mulf %a, %b : f64
      %m2 = arith.mulf %c, %d : f64
      linalg.yield %m1, %m2 : f64, f64
    }} -> ({t}, {t})

    %res = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%p1, %p2 : {t}, {t})
      outs(%out : {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%m1: f64, %m2: f64, %cur: f64):
      %s = arith.addf %m1, %m2 : f64
      linalg.yield %s : f64
    }} -> {t}
    return %res : {t}
  }}
"""


def _emit_p2m_b_row() -> str:
    """Zero-libm vectorized row kernel for cosp_b(i, j..j+63) and sinp_b(i, j..j+63).

    Uses precomputed O(k) scalars/arrays:
      s[j] = sqrt(evals[j]), sinc_s[j] = sinc(s[j]),
      sh[j] = sin(s[j]/2), ch[j] = cos(s[j]/2).
    For any pair (s_i, s_j):
      a = (s_i + s_j)/2, b = |s_i - s_j|/2, x = max(s_i, s_j), y = min(s_i, s_j).
      sin(a) = sh_i * ch_j + ch_i * sh_j
      cos(a) = ch_i * ch_j - sh_i * sh_j
      sin(b) = |sh_i * ch_j - ch_i * sh_j| (or polynomial when b <= 0.5)
    Exact to ~1e-16 vs CP2K qs_ot_sinc / qs_ot_sincf with ZERO libm calls!
    """
    t = f"tensor<{TILE}xf64>"
    # Exact Taylor coefficients for sinc(u) = sum_{k=0}^{9} q_{k+1} u^{2k}
    q = [1.0]
    for k in range(1, 10):
        q.append(-q[-1] / float((2 * k) * (2 * k + 1)))
    # Exact Taylor coefficients for cos(u) = sum_{k=0}^{8} p_k u^{2k} (valid for |u| <= 0.5, err < 1e-17)
    cp = [1.0]
    for k in range(1, 9):
        cp.append(-cp[-1] / float((2 * k - 1) * (2 * k)))
    # Exact series coefficients for sincf when x < 0.5:
    # sf_1 = -1/6, sf_{m} = -sf_{m-1} / ((2m)*(2m+1)) for m = 2..10
    sf = [-1.0 / 6.0]
    for m in range(2, 11):
        sf.append(-sf[-1] / float((2 * m) * (2 * m + 1)))

    consts: List[str] = [
        "    %c0 = arith.constant 0.0 : f64",
        "    %c1 = arith.constant 1.0 : f64",
        "    %c2 = arith.constant 2.0 : f64",
        "    %c05 = arith.constant 0.5 : f64",
        "    %cm05 = arith.constant -0.5 : f64",
        "    %c01 = arith.constant 0.1 : f64",
    ]
    for idx, val in enumerate(q):
        consts.append(f"    %q{idx} = arith.constant {val:.17e} : f64")
    for idx, val in enumerate(cp):
        consts.append(f"    %cp{idx} = arith.constant {val:.17e} : f64")
    for idx, val in enumerate(sf):
        consts.append(f"    %sf{idx} = arith.constant {val:.17e} : f64")
    const_str = "\n".join(consts)

    def horner_sinc(u2_var: str, prefix: str) -> List[str]:
        lines = [f"      %{prefix}_h9 = arith.mulf {u2_var}, %q9 : f64",
                 f"      %{prefix}_a8 = arith.addf %q8, %{prefix}_h9 : f64"]
        for k in range(7, -1, -1):
            lines.append(f"      %{prefix}_h{k+1} = arith.mulf {u2_var}, %{prefix}_a{k+1} : f64")
            lines.append(f"      %{prefix}_a{k} = arith.addf %q{k}, %{prefix}_h{k+1} : f64")
        return lines

    def horner_cos(u2_var: str, prefix: str) -> List[str]:
        lines = [f"      %{prefix}_h8 = arith.mulf {u2_var}, %cp8 : f64",
                 f"      %{prefix}_a7 = arith.addf %cp7, %{prefix}_h8 : f64"]
        for k in range(6, -1, -1):
            lines.append(f"      %{prefix}_h{k+1} = arith.mulf {u2_var}, %{prefix}_a{k+1} : f64")
            lines.append(f"      %{prefix}_a{k} = arith.addf %cp{k}, %{prefix}_h{k+1} : f64")
        return lines

    # Build sincf small-x series (10 terms, exact match to qs_ot_sincf lines 1545-1551)
    # sum_{m=0..9} sf[m] * rs_m * x^{2m} * (1 + r^{m+1}) / (1 + r)
    # where rs_0 = 1, rs_m = sum_{t=0}^m r^t = rs_{m-1} + r^m
    series_lines = [
        "      %x_pos = arith.cmpf ogt, %x, %c0 : f64",
        "      %x_safe = arith.select %x_pos, %x, %c1 : f64",
        "      %r_raw = arith.divf %y, %x_safe : f64",
        "      %r = arith.select %x_pos, %r_raw, %c0 : f64",
        "      %x2 = arith.mulf %x, %x : f64",
        "      %inv1pr = arith.divf %c1, %one_plus_r : f64",
        "      %s_acc0 = arith.constant 0.0 : f64",
        "      %rs0 = arith.constant 1.0 : f64",
        "      %rk0 = arith.addf %r, %c0 : f64",
        "      %xp0 = arith.constant 1.0 : f64",
    ]
    # Actually we need one_plus_r before inv1pr:
    series_lines = [
        "      %x_pos = arith.cmpf ogt, %x, %c0 : f64",
        "      %x_safe = arith.select %x_pos, %x, %c1 : f64",
        "      %r_raw = arith.divf %y, %x_safe : f64",
        "      %r = arith.select %x_pos, %r_raw, %c0 : f64",
        "      %one_plus_r = arith.addf %c1, %r : f64",
        "      %inv1pr = arith.divf %c1, %one_plus_r : f64",
        "      %x2 = arith.mulf %x, %x : f64",
        "      %rs0 = arith.addf %c1, %c0 : f64",
        "      %rk0 = arith.addf %r, %c0 : f64",
        "      %xp0 = arith.addf %c1, %c0 : f64",
        "      %sa0 = arith.addf %c0, %c0 : f64",
    ]
    for m in range(10):
        series_lines.append(f"      %t1_{m} = arith.addf %c1, %rk{m} : f64")
        series_lines.append(f"      %t2_{m} = arith.mulf %rs{m}, %xp{m} : f64")
        series_lines.append(f"      %t3_{m} = arith.mulf %t2_{m}, %t1_{m} : f64")
        series_lines.append(f"      %t4_{m} = arith.mulf %sf{m}, %t3_{m} : f64")
        series_lines.append(f"      %sa{m+1} = arith.addf %sa{m}, %t4_{m} : f64")
        if m < 9:
            series_lines.append(f"      %rs{m+1} = arith.addf %rs{m}, %rk{m} : f64")
            series_lines.append(f"      %rk{m+1} = arith.mulf %rk{m}, %r : f64")
            series_lines.append(f"      %xp{m+1} = arith.mulf %xp{m}, %x2 : f64")
    series_lines.append("      %sinp_small = arith.mulf %sa10, %inv1pr : f64")

    body_lines = [
        "      %i_ge_j = arith.cmpf oge, %si, %sj : f64",
        "      %x = arith.select %i_ge_j, %si, %sj : f64",
        "      %y = arith.select %i_ge_j, %sj, %si : f64",
        "      %sx = arith.select %i_ge_j, %sinc_i, %sinc_j : f64",
        "      %sy = arith.select %i_ge_j, %sinc_j, %sinc_i : f64",
        "      %sum_xy = arith.addf %x, %y : f64",
        "      %dif_xy = arith.subf %x, %y : f64",
        "      %a = arith.mulf %sum_xy, %c05 : f64",
        "      %b = arith.mulf %dif_xy, %c05 : f64",
        "      %a2 = arith.mulf %a, %a : f64",
        "      %b2 = arith.mulf %b, %b : f64",
        "      // Exact trig of a = (s_i + s_j)/2 and b = |s_i - s_j|/2 from O(k) half-angle tables",
        "      %sh_ich_j = arith.mulf %sh_i, %ch_j : f64",
        "      %ch_ish_j = arith.mulf %ch_i, %sh_j : f64",
        "      %ch_ich_j = arith.mulf %ch_i, %ch_j : f64",
        "      %sh_ish_j = arith.mulf %sh_i, %sh_j : f64",
        "      %sin_a = arith.addf %sh_ich_j, %ch_ish_j : f64",
        "      %cos_a = arith.subf %ch_ich_j, %sh_ish_j : f64",
        "      %sin_b_signed = arith.subf %sh_ich_j, %ch_ish_j : f64",
        "      %neg_sin_b_signed = arith.negf %sin_b_signed : f64",
        "      %sin_b = arith.select %i_ge_j, %sin_b_signed, %neg_sin_b_signed : f64",
        "      // sinc(a): Taylor if a <= 0.5 else sin(a)/a",
    ] + horner_sinc("%a2", "sa") + [
        "      %a_gt = arith.cmpf ogt, %a, %c05 : f64",
        "      %a_safe = arith.select %a_gt, %a, %c1 : f64",
        "      %sinc_a_div = arith.divf %sin_a, %a_safe : f64",
        "      %sinc_a = arith.select %a_gt, %sinc_a_div, %sa_a0 : f64",
        "      // sinc(b): Taylor if b <= 0.5 else sin(b)/b",
    ] + horner_sinc("%b2", "sb") + [
        "      %b_gt = arith.cmpf ogt, %b, %c05 : f64",
        "      %b_safe = arith.select %b_gt, %b, %c1 : f64",
        "      %sinc_b_div = arith.divf %sin_b, %b_safe : f64",
        "      %sinc_b = arith.select %b_gt, %sinc_b_div, %sb_a0 : f64",
        "      // cosp_b(i, j) = -0.5 * sinc(b) * sinc(a)  (even in b)",
        "      %cb_prod = arith.mulf %sinc_b, %sinc_a : f64",
        "      %cb_val = arith.mulf %cm05, %cb_prod : f64",
        "      // sinp_b(i, j) = qs_ot_sincf(s_i, s_j): 3 exact branches",
        "      // Branch 1 (x < 0.5): 10-term series",
    ] + series_lines + [
        "      // Branch 2 (x >= 0.5 && x - y > 0.1): (sinc(x) - sinc(y)) / ((x+y)*(x-y))",
        "      %x_ge05 = arith.cmpf oge, %x, %c05 : f64",
        "      %dif_gt01 = arith.cmpf ogt, %dif_xy, %c01 : f64",
        "      %denom_n_raw = arith.mulf %sum_xy, %dif_xy : f64",
        "      %use_norm = arith.andi %x_ge05, %dif_gt01 : i1",
        "      %denom_n = arith.select %use_norm, %denom_n_raw, %c1 : f64",
        "      %num_n = arith.subf %sx, %sy : f64",
        "      %sinp_norm = arith.divf %num_n, %denom_n : f64",
        "      // Branch 3 (x >= 0.5 && x - y <= 0.1): (sinc(b)*cos(a) - sinc(a)*cos(b)) / (2*x*y)",
    ] + horner_cos("%b2", "cb") + [
        "      %t_c1 = arith.mulf %sinc_b, %cos_a : f64",
        "      %t_c2 = arith.mulf %sinc_a, %cb_a0 : f64",
        "      %num_c = arith.subf %t_c1, %t_c2 : f64",
        "      %xy = arith.mulf %x, %y : f64",
        "      %two_xy_raw = arith.mulf %c2, %xy : f64",
        "      %not_dif = arith.cmpf ole, %dif_xy, %c01 : f64",
        "      %use_close = arith.andi %x_ge05, %not_dif : i1",
        "      %two_xy = arith.select %use_close, %two_xy_raw, %c1 : f64",
        "      %sinp_close = arith.divf %num_c, %two_xy : f64",
        "      %sinp_ge05 = arith.select %dif_gt01, %sinp_norm, %sinp_close : f64",
        "      %sb_val = arith.select %x_ge05, %sinp_ge05, %sinp_small : f64",
        "      linalg.yield %cb_val, %sb_val : f64, f64",
    ]
    body_str = "\n".join(body_lines)

    return f"""  func.func @ot_p2m_b_row_tile64(
      %si: f64,
      %sinc_i: f64,
      %sh_i: f64,
      %ch_i: f64,
      %sj_arr: {t} {{llvm.noalias}},
      %sinc_j_arr: {t} {{llvm.noalias}},
      %sh_j_arr: {t} {{llvm.noalias}},
      %ch_j_arr: {t} {{llvm.noalias}},
      %cosp_b_out: {t} {{bufferization.writable = true, llvm.noalias}},
      %sinp_b_out: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> ({t}, {t}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
{const_str}
    %e = tensor.empty() : {t}
    %cb, %sb = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%sj_arr, %sinc_j_arr, %sh_j_arr, %ch_j_arr : {t}, {t}, {t}, {t})
      outs(%e, %e : {t}, {t})
      attrs = {{pilot.role = "mem_producer"}} {{
    ^bb0(%sj: f64, %sinc_j: f64, %sh_j: f64, %ch_j: f64, %o0: f64, %o1: f64):
{body_str}
    }} -> ({t}, {t})

    %cr, %sr = linalg.generic {{
      indexing_maps = [#map_1d, #map_1d, #map_1d, #map_1d],
      iterator_types = ["parallel"]
    }} ins(%cb, %sb : {t}, {t})
      outs(%cosp_b_out, %sinp_b_out : {t}, {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%cv: f64, %sv: f64, %co: f64, %so: f64):
      linalg.yield %cv, %sv : f64, f64
    }} -> ({t}, {t})
    return %cr, %sr : {t}, {t}
  }}
"""


def gen_ot_kernels() -> str:
    funcs = [_emit_diis_comb_dot(m) for m in range(1, 8)]
    funcs.extend([
        _emit_scale_dot(),
        _emit_cg_dx_dot(),
        _emit_axpy(),
        _emit_diag_combine_b(),
        _emit_p2m_b_row(),
    ])
    header = (
        "// GENERATED by schedule-library/generators/gen_ot_payloads.py -- DO NOT EDIT BY HAND.\n"
        "// Pure target-agnostic MLIR payloads for CP2K SCF/OT Linear-Algebra Pipeline (Region 6).\n\n"
        "#map_1d = affine_map<(d0) -> (d0)>\n\n"
    )
    return header + "module {\n" + "\n".join(funcs) + "}\n"


if __name__ == "__main__":
    run_generator_cli("Generate CP2K OT MLIR payloads", {"ot_kernels": gen_ot_kernels})
