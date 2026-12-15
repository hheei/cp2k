#!/usr/bin/env python3
"""Parametric MLIR payload generator for CP2K Region 4 (Grid Collocate/Integrate).

Emits three cleanly factored MLIR modules from shared forward/adjoint mathematical
definitions (Python 3 stdlib only; reuses mlir_gen_common.py):
  1. grid_move_center.mlir : Upstream CP2K-style O(l^7) Ruffini-Horner 3D center
                             shift (l=1..4, forward & exact reverse-transpose adjoint),
                             fusing all 3 Cartesian axes into register-resident masked SIMD.
  2. grid_collocate.mlir   : Triangular z->xy contraction (lp=0..6, no memset(cxy)) +
                             per-k1-plane fused cxy->cx->grid collocate (lp=0..5,
                             zero cx[] buffer, alias-safe, native periodic x-wrap,
                             unmasked main loop + masked tail; pure linalg for GPU).
  3. grid_integrate.mlir   : Per-k1-plane fused zero-spill masked grid->cx->cxy
                             integrate (lp=0..6, zero memset(cx)/cx[], shared ZMM
                             accumulators across periodic wrap segments) + exact
                             adjoint xy->xyz triangular contraction (lp=0..6).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

from mlir_gen_common import MAX_1D, maps as _maps, types as _types

MC_STRIDE = 64        # Padded column stride for move_center (>= ncoset(5)=56, 8-ZMM aligned)
GRID_MAX_1D = 1073741824  # Virtual bare-ptr upper bound for local 3D grid (zero allocation)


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
    """Shared mathematical specification for 3D Ruffini-Horner center shift.

    Forward (Collocate): applies T^T along x, y, z via elementary FMAs c[dst] += dr * c[src].
    Adjoint (Integrate): exact mathematical transpose — reverse step order and swap (dst, src).
    """
    steps: List[Tuple[int, int, int]] = []
    for axis in range(3):
        for p in range(l):
            for q in range(l - p):
                length = l - p - q
                for i in range(length):
                    for j in range(length - 1, i - 1, -1):
                        steps.append((axis, _idx_dir(axis, j, p, q), _idx_dir(axis, j + 1, p, q)))
    if adjoint:
        return [(axis, src, dst) for (axis, dst, src) in reversed(steps)]
    return steps


def _emit_move_center_func(l: int, adjoint: bool) -> str:
    nc = ncoset(l)
    tag = "adj" if adjoint else "fwd"
    steps = ruffini_steps(l, adjoint)
    lines: List[str] = [
        f"  func.func @mlir_grid_move_center_l{l}_{tag}(",
        f"      %in: tensor<{nc}x{MC_STRIDE}xf64>,",
        f"      %out: tensor<{nc}x{MC_STRIDE}xf64>,",
        "      %m: index,",
        "      %dx: f64, %dy: f64, %dz: f64",
        f"  ) -> tensor<{nc}x{MC_STRIDE}xf64>",
        '    attributes {pilot.pattern = "grid_masked_2d"} {',
    ]
    for r in range(1, nc):
        lines.append(f"    %c{r} = arith.constant {r} : index")
    for r in range(nc):
        lines.append(
            f"    %s{r} = tensor.extract_slice %in[{r}, 0] [1, %m] [1, 1] "
            f": tensor<{nc}x{MC_STRIDE}xf64> to tensor<?xf64>"
        )
    lines.append(
        f"    %dst = tensor.extract_slice %out[0, 0] [{nc}, %m] [1, 1] "
        f": tensor<{nc}x{MC_STRIDE}xf64> to tensor<{nc}x?xf64>"
    )
    imaps = ", ".join(["#map_col"] * nc + ["#map_2d"])
    ins_str = ", ".join(f"%s{r}" for r in range(nc))
    in_tys = _types(nc, "tensor<?xf64>")
    bb_args = ", ".join([f"%v{r}: f64" for r in range(nc)] + ["%_o: f64"])
    lines.extend([
        "    %res = linalg.generic {",
        f"      indexing_maps = [{imaps}],",
        '      iterator_types = ["parallel", "parallel"]',
        f"    }} ins({ins_str} : {in_tys})",
        f"      outs(%dst : tensor<{nc}x?xf64>)",
        f'      attrs = {{pilot.role = "masked_2d_op", pilot.nc = {nc} : i64}} {{',
        f"    ^bb0({bb_args}):",
    ])
    cur = [f"%v{r}" for r in range(nc)]
    d_names = ("%dx", "%dy", "%dz")
    for idx, (axis, dst, src) in enumerate(steps):
        lines.append(f"      %m_{idx} = arith.mulf {d_names[axis]}, {cur[src]} : f64")
        lines.append(f"      %a_{idx} = arith.addf {cur[dst]}, %m_{idx} : f64")
        cur[dst] = f"%a_{idx}"
    lines.append("      %row = linalg.index 0 : index")
    sel = cur[0]
    for r in range(1, nc):
        lines.append(f"      %eq{r} = arith.cmpi eq, %row, %c{r} : index")
        lines.append(f"      %sel{r} = arith.select %eq{r}, {cur[r]}, {sel} : f64")
        sel = f"%sel{r}"
    lines.extend([
        f"      linalg.yield {sel} : f64",
        f"    }} -> tensor<{nc}x?xf64>",
        f"    %final = tensor.insert_slice %res into %out[0, 0] [{nc}, %m] [1, 1] "
        f": tensor<{nc}x?xf64> into tensor<{nc}x{MC_STRIDE}xf64>",
        f"    return %final : tensor<{nc}x{MC_STRIDE}xf64>",
        "  }",
    ])
    return "\n".join(lines)


def emit_grid_move_center() -> str:
    hdr = (
        "// Auto-generated by gen_grid_payloads.py — Factorized O(l^7) Ruffini-Horner 3D center shift.\n"
        "#map_col = affine_map<(d0, d1) -> (d1)>\n"
        "#map_2d  = affine_map<(d0, d1) -> (d0, d1)>\n\n"
        "module {\n"
    )
    funcs = [_emit_move_center_func(l, adj) for l in range(1, 5) for adj in (False, True)]
    return hdr + "\n\n".join(funcs) + "\n}\n"


def _emit_pol_extract(pol_var: str, o1: str, o2: str, stride: str, lp1: int,
                      prefix: str, indent: str = "    ", reuse_poff: bool = False) -> List[str]:
    lines: List[str] = [
        f"{indent}%{prefix}1_0 = tensor.extract {pol_var}[{o1}] : tensor<{MAX_1D}xf64>",
        f"{indent}%{prefix}2_0 = tensor.extract {pol_var}[{o2}] : tensor<{MAX_1D}xf64>",
    ]
    for l in range(1, lp1):
        off_var = f"%poff_{l}" if reuse_poff else f"%{prefix}off_{l}"
        if not reuse_poff:
            lines.append(f"{indent}%c_{prefix}_{l} = arith.constant {l} : index")
            lines.append(f"{indent}{off_var} = arith.muli %c_{prefix}_{l}, {stride} : index")
        lines.extend([
            f"{indent}%{prefix}i1_{l} = arith.addi {off_var}, {o1} : index",
            f"{indent}%{prefix}i2_{l} = arith.addi {off_var}, {o2} : index",
            f"{indent}%{prefix}1_{l} = tensor.extract {pol_var}[%{prefix}i1_{l}] : tensor<{MAX_1D}xf64>",
            f"{indent}%{prefix}2_{l} = tensor.extract {pol_var}[%{prefix}i2_{l}] : tensor<{MAX_1D}xf64>",
        ])
    return lines


def _emit_z2xy_func(lp: int, adjoint: bool) -> str:
    """Shared forward/adjoint triangular contraction cxyz[lz,ly,lx] <-> cxy[ly,lx,0..1]."""
    lp1 = lp + 1
    cxyz_len = lp1 * lp1 * lp1
    cxy_len = lp1 * lp1 * 2
    t1d = f"tensor<{MAX_1D}xf64>"
    if not adjoint:
        name = f"mlir_grid_cxyz_to_cxy_col_lp{lp}"
        sig = f"%polz: {t1d}, %k1_off: index, %k2_off: index, %pol_stride: index, %cxyz: tensor<{cxyz_len}xf64>, %cxy: tensor<{cxy_len}xf64>"
        ret_ty = f"tensor<{cxy_len}xf64>"
    else:
        name = f"mlir_grid_cxy_to_cxyz_int_lp{lp}"
        sig = f"%polz: {t1d}, %k1_off: index, %k2_off: index, %pol_stride: index, %cxy: tensor<{cxy_len}xf64>, %cxyz: tensor<{cxyz_len}xf64>"
        ret_ty = f"tensor<{cxyz_len}xf64>"

    lines: List[str] = [
        f"  func.func @{name}({sig}) -> {ret_ty}",
        '    attributes {pilot.pattern = "grid_tri_static"} {',
    ]
    lines.extend(_emit_pol_extract("%polz", "%k1_off", "%k2_off", "%pol_stride", lp1, "pz"))

    step = 0
    if not adjoint:
        cur = "%cxy"
        for lyp in range(lp1):
            for lxp in range(lp1 - lyp):
                idx0 = lyp * lp1 + lxp
                lines.extend([
                    f"    %ci_{step}_0 = arith.constant {idx0} : index",
                    f"    %cv_{step}_0 = tensor.extract %cxyz[%ci_{step}_0] : tensor<{cxyz_len}xf64>",
                    f"    %a0_{step}_0 = arith.mulf %cv_{step}_0, %pz1_0 : f64",
                    f"    %a1_{step}_0 = arith.mulf %cv_{step}_0, %pz2_0 : f64",
                ])
                s0, s1 = f"%a0_{step}_0", f"%a1_{step}_0"
                for lzp in range(1, lp1 - lyp - lxp):
                    idxz = lzp * lp1 * lp1 + lyp * lp1 + lxp
                    lines.extend([
                        f"    %ci_{step}_{lzp} = arith.constant {idxz} : index",
                        f"    %cv_{step}_{lzp} = tensor.extract %cxyz[%ci_{step}_{lzp}] : tensor<{cxyz_len}xf64>",
                        f"    %m0_{step}_{lzp} = arith.mulf %cv_{step}_{lzp}, %pz1_{lzp} : f64",
                        f"    %a0_{step}_{lzp} = arith.addf {s0}, %m0_{step}_{lzp} : f64",
                        f"    %m1_{step}_{lzp} = arith.mulf %cv_{step}_{lzp}, %pz2_{lzp} : f64",
                        f"    %a1_{step}_{lzp} = arith.addf {s1}, %m1_{step}_{lzp} : f64",
                    ])
                    s0, s1 = f"%a0_{step}_{lzp}", f"%a1_{step}_{lzp}"
                cxy_i0 = lyp * lp1 * 2 + lxp * 2
                lines.extend([
                    f"    %o0_{step} = arith.constant {cxy_i0} : index",
                    f"    %o1_{step} = arith.constant {cxy_i0 + 1} : index",
                    f"    %u0_{step} = tensor.insert {s0} into {cur}[%o0_{step}] : tensor<{cxy_len}xf64>",
                    f"    %u1_{step} = tensor.insert {s1} into %u0_{step}[%o1_{step}] : tensor<{cxy_len}xf64>",
                ])
                cur = f"%u1_{step}"
                step += 1
        lines.append(f"    return {cur} : {ret_ty}")
    else:
        cur = "%cxyz"
        for lyp in range(lp1):
            for lxp in range(lp1 - lyp):
                cxy_i0 = lyp * lp1 * 2 + lxp * 2
                lines.extend([
                    f"    %xi0_{lyp}_{lxp} = arith.constant {cxy_i0} : index",
                    f"    %xi1_{lyp}_{lxp} = arith.constant {cxy_i0 + 1} : index",
                    f"    %v0_{lyp}_{lxp} = tensor.extract %cxy[%xi0_{lyp}_{lxp}] : tensor<{cxy_len}xf64>",
                    f"    %v1_{lyp}_{lxp} = tensor.extract %cxy[%xi1_{lyp}_{lxp}] : tensor<{cxy_len}xf64>",
                ])
                for lzp in range(lp1 - lyp - lxp):
                    idxz = lzp * lp1 * lp1 + lyp * lp1 + lxp
                    lines.extend([
                        f"    %zi_{step} = arith.constant {idxz} : index",
                        f"    %old_{step} = tensor.extract {cur}[%zi_{step}] : tensor<{cxyz_len}xf64>",
                        f"    %t1_{step} = arith.mulf %v0_{lyp}_{lxp}, %pz1_{lzp} : f64",
                        f"    %s1_{step} = arith.addf %old_{step}, %t1_{step} : f64",
                        f"    %t2_{step} = arith.mulf %v1_{lyp}_{lxp}, %pz2_{lzp} : f64",
                        f"    %s2_{step} = arith.addf %s1_{step}, %t2_{step} : f64",
                        f"    %uz_{step} = tensor.insert %s2_{step} into {cur}[%zi_{step}] : tensor<{cxyz_len}xf64>",
                    ])
                    cur = f"%uz_{step}"
                    step += 1
        lines.append(f"    return {cur} : {ret_ty}")
    lines.append("  }")
    return "\n".join(lines)


def _emit_col_gpu_func(lp: int) -> str:
    """Target-agnostic pure linalg.generic collocate kernel for NVIDIA GPU scf.forall outlining."""
    lp1 = lp + 1
    cxy_len = lp1 * lp1 * 2
    t1d = f"tensor<{MAX_1D}xf64>"
    lines: List[str] = [
        f"  func.func @mlir_grid_cxy_to_grid_col_lp{lp}(",
        f"      %cxy: tensor<{cxy_len}xf64>, %poly: {t1d}, %j1_off: index, %j2_off: index,",
        f"      %polx: {t1d}, %pol_stride: index,",
        f"      %g0: {t1d}, %g1: {t1d}, %g2: {t1d}, %g3: {t1d}, %n: index",
        f"  ) -> ({_types(4, t1d)})",
        '    attributes {pilot.pattern = "grid_masked_1d"} {',
        "    %c0 = arith.constant 0 : index",
    ]
    lines.extend(_emit_pol_extract("%poly", "%j1_off", "%j2_off", "%pol_stride", lp1, "py"))
    cx_var: Dict[int, List[str]] = {}
    for lxp in range(lp1):
        idx0 = lxp * 2
        lines.extend([
            f"    %i_0_{lxp}_0 = arith.constant {idx0} : index",
            f"    %i_0_{lxp}_1 = arith.constant {idx0 + 1} : index",
            f"    %cxy_0_{lxp}_0 = tensor.extract %cxy[%i_0_{lxp}_0] : tensor<{cxy_len}xf64>",
            f"    %cxy_0_{lxp}_1 = tensor.extract %cxy[%i_0_{lxp}_1] : tensor<{cxy_len}xf64>",
            f"    %cx_{lxp}_0_0 = arith.mulf %cxy_0_{lxp}_0, %py1_0 : f64",
            f"    %cx_{lxp}_1_0 = arith.mulf %cxy_0_{lxp}_1, %py1_0 : f64",
            f"    %cx_{lxp}_2_0 = arith.mulf %cxy_0_{lxp}_0, %py2_0 : f64",
            f"    %cx_{lxp}_3_0 = arith.mulf %cxy_0_{lxp}_1, %py2_0 : f64",
        ])
        cur = [f"%cx_{lxp}_{k}_0" for k in range(4)]
        for lyp in range(1, lp1 - lxp):
            base = lyp * lp1 * 2 + lxp * 2
            lines.extend([
                f"    %i_{lyp}_{lxp}_0 = arith.constant {base} : index",
                f"    %i_{lyp}_{lxp}_1 = arith.constant {base + 1} : index",
                f"    %cxy_{lyp}_{lxp}_0 = tensor.extract %cxy[%i_{lyp}_{lxp}_0] : tensor<{cxy_len}xf64>",
                f"    %cxy_{lyp}_{lxp}_1 = tensor.extract %cxy[%i_{lyp}_{lxp}_1] : tensor<{cxy_len}xf64>",
            ])
            for k, (cv, pv) in enumerate((
                (f"%cxy_{lyp}_{lxp}_0", f"%py1_{lyp}"),
                (f"%cxy_{lyp}_{lxp}_1", f"%py1_{lyp}"),
                (f"%cxy_{lyp}_{lxp}_0", f"%py2_{lyp}"),
                (f"%cxy_{lyp}_{lxp}_1", f"%py2_{lyp}"),
            )):
                lines.append(f"    %tm_{lyp}_{lxp}_{k} = arith.mulf {cv}, {pv} : f64")
                lines.append(f"    %cx_{lxp}_{k}_{lyp} = arith.addf {cur[k]}, %tm_{lyp}_{lxp}_{k} : f64")
                cur[k] = f"%cx_{lxp}_{k}_{lyp}"
        cx_var[lxp] = cur

    for lxp in range(lp1):
        off = "%c0" if lxp == 0 else f"%pyoff_{lxp}"
        lines.append(f"    %p{lxp} = tensor.extract_slice %polx[{off}] [%n] [1] : {t1d} to tensor<?xf64>")
    for k in range(4):
        lines.append(f"    %s{k} = tensor.extract_slice %g{k}[%c0] [%n] [1] : {t1d} to tensor<?xf64>")
    bb_args = ", ".join([f"%vp{l}: f64" for l in range(lp1)] + [f"%vg{k}: f64" for k in range(4)])
    lines.extend([
        "    %u0, %u1, %u2, %u3 = linalg.generic {",
        f"      indexing_maps = [{_maps(lp1 + 4)}], iterator_types = [\"parallel\"]",
        f"    }} ins({', '.join(f'%p{l}' for l in range(lp1))} : {_types(lp1, 'tensor<?xf64>')})",
        f"      outs({', '.join(f'%s{k}' for k in range(4))} : {_types(4, 'tensor<?xf64>')})",
        '      attrs = {pilot.role = "masked_1d_op"} {',
        f"    ^bb0({bb_args}):",
    ])
    y_vars = []
    for k in range(4):
        lines.append(f"      %r{k}_0 = arith.mulf %vp0, {cx_var[0][k]} : f64")
        acc = f"%r{k}_0"
        for l in range(1, lp1):
            lines.append(f"      %pm{k}_{l} = arith.mulf %vp{l}, {cx_var[l][k]} : f64")
            lines.append(f"      %r{k}_{l} = arith.addf {acc}, %pm{k}_{l} : f64")
            acc = f"%r{k}_{l}"
        lines.append(f"      %y{k} = arith.addf %vg{k}, {acc} : f64")
        y_vars.append(f"%y{k}")
    lines.extend([
        f"      linalg.yield {', '.join(y_vars)} : f64, f64, f64, f64",
        f"    }} -> ({_types(4, 'tensor<?xf64>')})",
    ])
    for k in range(4):
        lines.append(f"    %o{k} = tensor.insert_slice %u{k} into %g{k}[%c0] [%n] [1] : tensor<?xf64> into {t1d}")
    lines.append(f"    return %o0, %o1, %o2, %o3 : {_types(4, t1d)}")
    lines.append("  }")
    return "\n".join(lines)


def _emit_plane_col_func(lp: int, vf: int) -> str:
    """Per-k1-plane fused Collocate (ALL j1 + periodic x-wrap + unmasked main + masked tail).

    100% alias-safe even when kg1==kg2 or jg1==jg2 (sequential grid-line updates per vector).
    Eliminates per-j1 call overhead, cx[] stack buffer, and wrap cx recomputation.
    """
    lp1 = lp + 1
    cxy_len = lp1 * lp1 * 2
    t1d = f"tensor<{MAX_1D}xf64>"
    tg1d = f"tensor<{GRID_MAX_1D}xf64>"
    ti32 = f"tensor<{MAX_1D}xi32>"
    imaps_eval = _maps(lp1 + 4)
    bb_eval = ", ".join([f"%vp{l}: f64" for l in range(lp1)] + [f"%_r{k}: f64" for k in range(4)])
    r_outs = ", ".join(f"%rr{k}_{lp}" for k in range(4))

    lines: List[str] = [
        f"  func.func @mlir_grid_plane_col_lp{lp}(",
        f"      %cxy: tensor<{cxy_len}xf64>, %polx: {t1d}, %poly: {t1d},",
        f"      %mapx: {ti32}, %mapy: {ti32}, %secx: {ti32}, %sb_lb: {ti32},",
        "      %jstart: index, %cmax: index, %pol_stride: index,",
        "      %nx: index, %p0_off: index, %p1_off: index,",
        f"      %grid: {tg1d}",
        f"  ) -> {tg1d}",
        '    attributes {pilot.pattern = "grid_plane_col"} {',
        "    %c0 = arith.constant 0 : index",
        "    %c1 = arith.constant 1 : index",
        f"    %cvf = arith.constant {vf} : index",
    ]
    for l in range(1, lp1):
        lines.append(f"    %cl_{l} = arith.constant {l} : index")
        lines.append(f"    %poff_{l} = arith.muli %cl_{l}, %pol_stride : index")
    # Hoist all triangular cxy entries ONCE for the entire k1 plane
    for lyp in range(lp1):
        for lxp in range(lp1 - lyp):
            base = lyp * lp1 * 2 + lxp * 2
            lines.extend([
                f"    %ci_{lyp}_{lxp}_0 = arith.constant {base} : index",
                f"    %ci_{lyp}_{lxp}_1 = arith.constant {base + 1} : index",
                f"    %cxy_{lyp}_{lxp}_0 = tensor.extract %cxy[%ci_{lyp}_{lxp}_0] : tensor<{cxy_len}xf64>",
                f"    %cxy_{lyp}_{lxp}_1 = tensor.extract %cxy[%ci_{lyp}_{lxp}_1] : tensor<{cxy_len}xf64>",
            ])

    lines.extend([
        "    %nj = arith.subi %c1, %jstart : index",
        f"    %g_out = scf.for %ji = %c0 to %nj step %c1 iter_args(%g_cur = %grid) -> ({tg1d}) {{",
        "      %j1 = arith.addi %jstart, %ji : index",
        "      %j2 = arith.subi %c1, %j1 : index",
        "      %j1c = arith.addi %j1, %cmax : index",
        "      %j2c = arith.addi %j2, %cmax : index",
        f"      %jg1_32 = tensor.extract %mapy[%j1c] : {ti32}",
        f"      %jg2_32 = tensor.extract %mapy[%j2c] : {ti32}",
        "      %jg1 = arith.index_cast %jg1_32 : i32 to index",
        "      %jg2 = arith.index_cast %jg2_32 : i32 to index",
        f"      %lb_32 = tensor.extract %sb_lb[%ji] : {ti32}",
        "      %lb = arith.index_cast %lb_32 : i32 to index",
        "      %ub = arith.subi %c1, %lb : index",
    ])
    lines.extend(_emit_pol_extract("%poly", "%j1c", "%j2c", "%pol_stride", lp1, "py", indent="      ", reuse_poff=True))
    cx_var: Dict[int, List[str]] = {}
    for lxp in range(lp1):
        lines.extend([
            f"      %cx_{lxp}_0_0 = arith.mulf %cxy_0_{lxp}_0, %py1_0 : f64",
            f"      %cx_{lxp}_1_0 = arith.mulf %cxy_0_{lxp}_1, %py1_0 : f64",
            f"      %cx_{lxp}_2_0 = arith.mulf %cxy_0_{lxp}_0, %py2_0 : f64",
            f"      %cx_{lxp}_3_0 = arith.mulf %cxy_0_{lxp}_1, %py2_0 : f64",
        ])
        cur = [f"%cx_{lxp}_{k}_0" for k in range(4)]
        for lyp in range(1, lp1 - lxp):
            for k, (cv, pv) in enumerate((
                (f"%cxy_{lyp}_{lxp}_0", f"%py1_{lyp}"),
                (f"%cxy_{lyp}_{lxp}_1", f"%py1_{lyp}"),
                (f"%cxy_{lyp}_{lxp}_0", f"%py2_{lyp}"),
                (f"%cxy_{lyp}_{lxp}_1", f"%py2_{lyp}"),
            )):
                lines.append(f"      %tm_{lyp}_{lxp}_{k} = arith.mulf {cv}, {pv} : f64")
                lines.append(f"      %cx_{lxp}_{k}_{lyp} = arith.addf {cur[k]}, %tm_{lyp}_{lxp}_{k} : f64")
                cur[k] = f"%cx_{lxp}_{k}_{lyp}"
        cx_var[lxp] = cur

    lines.extend([
        "      %jg1_nx = arith.muli %jg1, %nx : index",
        "      %jg2_nx = arith.muli %jg2, %nx : index",
        "      %gb0 = arith.addi %p0_off, %jg1_nx : index",
        "      %gb1 = arith.addi %p1_off, %jg1_nx : index",
        "      %gb2 = arith.addi %p0_off, %jg2_nx : index",
        "      %gb3 = arith.addi %p1_off, %jg2_nx : index",
        f"      %g_j:2 = scf.while (%istart = %lb, %gw = %g_cur) : (index, {tg1d}) -> (index, {tg1d}) {{",
        "        %cond = arith.cmpi sle, %istart, %ub : index",
        f"        scf.condition(%cond) %istart, %gw : index, {tg1d}",
        "      } do {",
        f"      ^bb0(%is: index, %gseg: {tg1d}):",
        "        %isc = arith.addi %is, %cmax : index",
        f"        %secl_32 = tensor.extract %secx[%isc] : {ti32}",
        "        %secl = arith.index_cast %secl_32 : i32 to index",
        "        %cand = arith.addi %is, %secl : index",
        "        %istop = arith.minsi %ub, %cand : index",
        "        %span0 = arith.subi %istop, %is : index",
        "        %span = arith.addi %span0, %c1 : index",
        f"        %ig_32 = tensor.extract %mapx[%isc] : {ti32}",
        "        %ig = arith.index_cast %ig_32 : i32 to index",
        "        %go0 = arith.addi %gb0, %ig : index",
        "        %go1 = arith.addi %gb1, %ig : index",
        "        %go2 = arith.addi %gb2, %ig : index",
        "        %go3 = arith.addi %gb3, %ig : index",
        "        %rem = arith.remsi %span, %cvf : index",
        "        %n_vec = arith.subi %span, %rem : index",
        f"        %g_main = scf.for %idx = %c0 to %n_vec step %cvf iter_args(%gm = %gseg) -> ({tg1d}) {{",
        "          %px0 = arith.addi %isc, %idx : index",
    ])
    p_ins = []
    for l in range(lp1):
        if l == 0:
            lines.append(f"          %p0 = tensor.extract_slice %polx[%px0] [{vf}] [1] : {t1d} to tensor<{vf}xf64>")
        else:
            lines.append(f"          %px{l} = arith.addi %poff_{l}, %px0 : index")
            lines.append(f"          %p{l} = tensor.extract_slice %polx[%px{l}] [{vf}] [1] : {t1d} to tensor<{vf}xf64>")
        p_ins.append(f"%p{l}")
    tv = f"tensor<{vf}xf64>"
    lines.extend([
        f"          %er = tensor.empty() : {tv}",
        f'          %r0, %r1, %r2, %r3 = linalg.generic {{indexing_maps = [{imaps_eval}], iterator_types = ["parallel"]}}',
        f"            ins({', '.join(p_ins)} : {_types(lp1, tv)}) outs(%er, %er, %er, %er : {_types(4, tv)}) {{",
        f"          ^bb0({bb_eval}):",
    ])
    for k in range(4):
        lines.append(f"            %rr{k}_0 = arith.mulf %vp0, {cx_var[0][k]} : f64")
        acc = f"%rr{k}_0"
        for l in range(1, lp1):
            lines.append(f"            %rm{k}_{l} = arith.mulf %vp{l}, {cx_var[l][k]} : f64")
            lines.append(f"            %rr{k}_{l} = arith.addf {acc}, %rm{k}_{l} : f64")
            acc = f"%rr{k}_{l}"
    lines.extend([
        f"            linalg.yield {r_outs} : f64, f64, f64, f64",
        f"          }} -> ({_types(4, tv)})",
    ])
    cur_g = "%gm"
    for k in range(4):
        lines.extend([
            f"          %gi{k} = arith.addi %go{k}, %idx : index",
            f"          %gs{k} = tensor.extract_slice {cur_g}[%gi{k}] [{vf}] [1] : {tg1d} to {tv}",
            f'          %gu{k} = linalg.generic {{indexing_maps = [#map_1d, #map_1d], iterator_types = ["parallel"]}} ins(%r{k} : {tv}) outs(%gs{k} : {tv}) {{',
            "          ^bb0(%rv: f64, %gv: f64): %nv = arith.addf %gv, %rv : f64",
            f"            linalg.yield %nv : f64 }} -> {tv}",
            f"          %gm_{k} = tensor.insert_slice %gu{k} into {cur_g}[%gi{k}] [{vf}] [1] : {tv} into {tg1d}",
        ])
        cur_g = f"%gm_{k}"
    lines.extend([
        f"          scf.yield {cur_g} : {tg1d}",
        "        }",
        "        %has_rem = arith.cmpi sgt, %rem, %c0 : index",
        f"        %g_after = scf.if %has_rem -> ({tg1d}) {{",
        "          %pxt0 = arith.addi %isc, %n_vec : index",
    ])
    pt_ins = []
    for l in range(lp1):
        if l == 0:
            lines.append(f"          %pt0 = tensor.extract_slice %polx[%pxt0] [%rem] [1] : {t1d} to tensor<?xf64>")
        else:
            lines.append(f"          %pxt{l} = arith.addi %poff_{l}, %pxt0 : index")
            lines.append(f"          %pt{l} = tensor.extract_slice %polx[%pxt{l}] [%rem] [1] : {t1d} to tensor<?xf64>")
        pt_ins.append(f"%pt{l}")
    lines.extend([
        "          %ert = tensor.empty(%rem) : tensor<?xf64>",
        f'          %rt0, %rt1, %rt2, %rt3 = linalg.generic {{indexing_maps = [{imaps_eval}], iterator_types = ["parallel"]}}',
        f"            ins({', '.join(pt_ins)} : {_types(lp1, 'tensor<?xf64>')}) outs(%ert, %ert, %ert, %ert : {_types(4, 'tensor<?xf64>')})",
        '            attrs = {pilot.role = "tail_masked_op"} {',
        f"          ^bb0({bb_eval}):",
    ])
    for k in range(4):
        lines.append(f"            %rr{k}_0 = arith.mulf %vp0, {cx_var[0][k]} : f64")
        acc = f"%rr{k}_0"
        for l in range(1, lp1):
            lines.append(f"            %rm{k}_{l} = arith.mulf %vp{l}, {cx_var[l][k]} : f64")
            lines.append(f"            %rr{k}_{l} = arith.addf {acc}, %rm{k}_{l} : f64")
            acc = f"%rr{k}_{l}"
    lines.extend([
        f"            linalg.yield {r_outs} : f64, f64, f64, f64",
        f"          }} -> ({_types(4, 'tensor<?xf64>')})",
    ])
    cur_gt = "%g_main"
    for k in range(4):
        lines.extend([
            f"          %git{k} = arith.addi %go{k}, %n_vec : index",
            f"          %gst{k} = tensor.extract_slice {cur_gt}[%git{k}] [%rem] [1] : {tg1d} to tensor<?xf64>",
            f'          %gut{k} = linalg.generic {{indexing_maps = [#map_1d, #map_1d], iterator_types = ["parallel"]}} ins(%rt{k} : tensor<?xf64>) outs(%gst{k} : tensor<?xf64>) attrs = {{pilot.role = "tail_masked_op"}} {{',
            "          ^bb0(%rv: f64, %gv: f64): %nv = arith.addf %gv, %rv : f64",
            "            linalg.yield %nv : f64 } -> tensor<?xf64>",
            f"          %gt_{k} = tensor.insert_slice %gut{k} into {cur_gt}[%git{k}] [%rem] [1] : tensor<?xf64> into {tg1d}",
        ])
        cur_gt = f"%gt_{k}"
    lines.extend([
        f"          scf.yield {cur_gt} : {tg1d}",
        "        } else {",
        f"          scf.yield %g_main : {tg1d}",
        "        }",
        "        %next_is = arith.addi %istop, %c1 : index",
        f"        scf.yield %next_is, %g_after : index, {tg1d}",
        "      }",
        f"      scf.yield %g_j#1 : {tg1d}",
        "    }",
        f"    return %g_out : {tg1d}",
        "  }",
    ])
    return "\n".join(lines)


def emit_grid_collocate(vf: int = 8) -> str:
    hdr = (
        f"// Auto-generated by gen_grid_payloads.py (vf={vf}) — Triangular cxyz->cxy (lp=0..6)\n"
        "// + per-k1-plane fused collocate (lp=0..5, alias-safe, zero cx[] buffer).\n"
        "#map_1d = affine_map<(d0) -> (d0)>\n\n"
        "module {\n"
    )
    if vf == 0:
        funcs = [_emit_col_gpu_func(lp) for lp in range(6)]
    else:
        funcs = [_emit_z2xy_func(lp, adjoint=False) for lp in range(7)]
        funcs.extend(_emit_plane_col_func(lp, vf) for lp in range(6))
    return hdr + "\n\n".join(funcs) + "\n}\n"


def _emit_virtual_view(prefix: str, vars_list: List[str], nrows: int, dim_str: str,
                       indent: str = "          ", role_attr: str = "") -> List[str]:
    imaps = ", ".join(["#map_idx"] * nrows + ["#map_2d"])
    in_ty = f"tensor<{dim_str}xf64>"
    out_ty = f"tensor<{nrows}x{dim_str}xf64>"
    empty_arg = "(%n)" if dim_str == "?" else "()"
    bb = ", ".join([f"%v{k}: f64" for k in range(nrows)] + ["%_o: f64"])
    attrs = f' attrs = {{pilot.role = "{role_attr}"}}' if role_attr else ""
    out = [
        f"{indent}%e{prefix} = tensor.empty{empty_arg} : {out_ty}",
        f"{indent}%{prefix} = linalg.generic {{indexing_maps = [{imaps}], iterator_types = [\"parallel\", \"parallel\"]}}",
        f"{indent}  ins({', '.join(vars_list)} : {_types(nrows, in_ty)}) outs(%e{prefix} : {out_ty}){attrs} {{",
        f"{indent}^bb0({bb}):",
    ]
    if nrows == 1:
        out.append(f"{indent}  linalg.yield %v0 : f64")
    else:
        out.append(f"{indent}  %r = linalg.index 0 : index")
        sel = "%v0"
        for k in range(1, nrows):
            out.append(f"{indent}  %b{k} = arith.cmpi eq, %r, %c{k} : index")
            out.append(f"{indent}  %x{k} = arith.select %b{k}, %v{k}, {sel} : f64")
            sel = f"%x{k}"
        out.append(f"{indent}  linalg.yield {sel} : f64")
    out.append(f"{indent}}} -> {out_ty}")
    return out


def _emit_int_gpu_func(lp: int) -> str:
    """Target-agnostic pure linalg.generic integrate kernel for NVIDIA GPU scf.forall outlining."""
    lp1 = lp + 1
    cxy_len = lp1 * lp1 * 2
    t1d = f"tensor<{MAX_1D}xf64>"
    lines: List[str] = [
        f"  func.func @mlir_grid_to_cxy_int_lp{lp}(",
        f"      %polx: {t1d}, %poly: {t1d}, %j1_off: index, %j2_off: index, %pol_stride: index,",
        f"      %g0: {t1d}, %g1: {t1d}, %g2: {t1d}, %g3: {t1d}, %n: index, %cxy: tensor<{cxy_len}xf64>",
        f"  ) -> tensor<{cxy_len}xf64>",
        '    attributes {pilot.pattern = "grid_gpu_int"} {',
        "    %c0 = arith.constant 0 : index",
    ]
    for k in range(1, max(lp1, 4)):
        lines.append(f"    %c{k} = arith.constant {k} : index")
    lines.append("    %cst0 = arith.constant 0.0 : f64")
    for l in range(1, lp1):
        lines.append(f"    %poff_{l} = arith.muli %c{l}, %pol_stride : index")
    p_vars = []
    for l in range(lp1):
        off = "%c0" if l == 0 else f"%poff_{l}"
        lines.append(f"    %p{l} = tensor.extract_slice %polx[{off}] [%n] [1] : {t1d} to tensor<?xf64>")
        p_vars.append(f"%p{l}")
    g_vars = [f"%s{k}" for k in range(4)]
    for k in range(4):
        lines.append(f"    %s{k} = tensor.extract_slice %g{k}[%c0] [%n] [1] : {t1d} to tensor<?xf64>")
    lines.extend(_emit_virtual_view("P", p_vars, lp1, "?", indent="    ", role_attr="grid_view_p"))
    lines.extend(_emit_virtual_view("G", g_vars, 4, "?", indent="    ", role_attr="grid_view_g"))
    lines.extend([
        f"    %cx_e = tensor.empty() : tensor<{lp1}x4xf64>",
        f"    %cx_z = linalg.fill ins(%cst0 : f64) outs(%cx_e : tensor<{lp1}x4xf64>) -> tensor<{lp1}x4xf64>",
        '    %cx_r = linalg.generic {indexing_maps = [#map_p, #map_g, #map_c], iterator_types = ["parallel", "parallel", "reduction"]}',
        f"      ins(%P, %G : tensor<{lp1}x?xf64>, tensor<4x?xf64>) outs(%cx_z : tensor<{lp1}x4xf64>)",
        '      attrs = {pilot.role = "grid_int_contract"} {',
        "    ^bb0(%pv: f64, %gv: f64, %a: f64): %m = arith.mulf %pv, %gv : f64",
        f"      %s = arith.addf %a, %m : f64  linalg.yield %s : f64 }} -> tensor<{lp1}x4xf64>",
    ])
    lines.extend(_emit_pol_extract("%poly", "%j1_off", "%j2_off", "%pol_stride", lp1, "py", indent="    ", reuse_poff=True))
    for lxp in range(lp1):
        il = "%c0" if lxp == 0 else f"%c{lxp}"
        for k in range(4):
            ik = "%c0" if k == 0 else f"%c{k}"
            lines.append(f"    %cxv_{lxp}_{k} = tensor.extract %cx_r[{il}, {ik}] : tensor<{lp1}x4xf64>")
    cur_cxy = "%cxy"
    step = 0
    for lyp in range(lp1):
        for lxp in range(lp1 - lyp):
            base = lyp * lp1 * 2 + lxp * 2
            for s in range(2):
                idx = base + s
                lines.extend([
                    f"    %ci_{step} = arith.constant {idx} : index",
                    f"    %old_{step} = tensor.extract {cur_cxy}[%ci_{step}] : tensor<{cxy_len}xf64>",
                    f"    %t1_{step} = arith.mulf %cxv_{lxp}_{s}, %py1_{lyp} : f64",
                    f"    %a1_{step} = arith.addf %old_{step}, %t1_{step} : f64",
                    f"    %t2_{step} = arith.mulf %cxv_{lxp}_{s + 2}, %py2_{lyp} : f64",
                    f"    %a2_{step} = arith.addf %a1_{step}, %t2_{step} : f64",
                    f"    %cxy_u_{step} = tensor.insert %a2_{step} into {cur_cxy}[%ci_{step}] : tensor<{cxy_len}xf64>",
                ])
                cur_cxy = f"%cxy_u_{step}"
                step += 1
    lines.append(f"    return {cur_cxy} : tensor<{cxy_len}xf64>")
    lines.append("  }")
    return "\n".join(lines)


def _emit_plane_int_func(lp: int, vf: int) -> str:
    """Per-k1-plane fused Integrate (ALL j1 + periodic wrap sharing ZMM accs + zero memset(cx))."""
    lp1 = lp + 1
    cxy_len = lp1 * lp1 * 2
    t1d = f"tensor<{MAX_1D}xf64>"
    tg1d = f"tensor<{GRID_MAX_1D}xf64>"
    ti32 = f"tensor<{MAX_1D}xi32>"
    lines: List[str] = [
        f"  func.func @mlir_grid_plane_int_lp{lp}(",
        f"      %polx: {t1d}, %poly: {t1d},",
        f"      %mapx: {ti32}, %mapy: {ti32}, %secx: {ti32}, %sb_lb: {ti32},",
        "      %jstart: index, %cmax: index, %pol_stride: index,",
        "      %nx: index, %p0_off: index, %p1_off: index,",
        f"      %grid: {tg1d}, %cxy: tensor<{cxy_len}xf64>",
        f"  ) -> tensor<{cxy_len}xf64>",
        '    attributes {pilot.pattern = "grid_masked_red"} {',
        "    %c0 = arith.constant 0 : index",
        f"    %cvf = arith.constant {vf} : index",
        "    %cst0 = arith.constant 0.0 : f64",
    ]
    for k in range(1, max(lp1, 4)):
        lines.append(f"    %c{k} = arith.constant {k} : index")
    for l in range(1, lp1):
        lines.append(f"    %poff_{l} = arith.muli %c{l}, %pol_stride : index")
    lines.extend([
        "    %nj = arith.subi %c1, %jstart : index",
        f"    %cxy_out = scf.for %ji = %c0 to %nj step %c1 iter_args(%cxy_cur = %cxy) -> (tensor<{cxy_len}xf64>) {{",
        "      %j1 = arith.addi %jstart, %ji : index",
        "      %j2 = arith.subi %c1, %j1 : index",
        "      %j1c = arith.addi %j1, %cmax : index",
        "      %j2c = arith.addi %j2, %cmax : index",
        f"      %jg1_32 = tensor.extract %mapy[%j1c] : {ti32}",
        f"      %jg2_32 = tensor.extract %mapy[%j2c] : {ti32}",
        "      %jg1 = arith.index_cast %jg1_32 : i32 to index",
        "      %jg2 = arith.index_cast %jg2_32 : i32 to index",
        f"      %lb_32 = tensor.extract %sb_lb[%ji] : {ti32}",
        "      %lb = arith.index_cast %lb_32 : i32 to index",
        "      %ub = arith.subi %c1, %lb : index",
        "      %jg1_nx = arith.muli %jg1, %nx : index",
        "      %jg2_nx = arith.muli %jg2, %nx : index",
        "      %gb0 = arith.addi %p0_off, %jg1_nx : index",
        "      %gb1 = arith.addi %p1_off, %jg1_nx : index",
        "      %gb2 = arith.addi %p0_off, %jg2_nx : index",
        "      %gb3 = arith.addi %p1_off, %jg2_nx : index",
        f"      %acc_e = tensor.empty() : tensor<{lp1}x4x{vf}xf64>",
        f"      %acc0 = linalg.fill ins(%cst0 : f64) outs(%acc_e : tensor<{lp1}x4x{vf}xf64>) -> tensor<{lp1}x4x{vf}xf64>",
        f"      %seg_res:2 = scf.while (%istart = %lb, %acc_w = %acc0) : (index, tensor<{lp1}x4x{vf}xf64>) -> (index, tensor<{lp1}x4x{vf}xf64>) {{",
        "        %cond = arith.cmpi sle, %istart, %ub : index",
        f"        scf.condition(%cond) %istart, %acc_w : index, tensor<{lp1}x4x{vf}xf64>",
        "      } do {",
        f"      ^bb0(%is: index, %acc_s: tensor<{lp1}x4x{vf}xf64>):",
        "        %isc = arith.addi %is, %cmax : index",
        f"        %secl_32 = tensor.extract %secx[%isc] : {ti32}",
        "        %secl = arith.index_cast %secl_32 : i32 to index",
        "        %cand = arith.addi %is, %secl : index",
        "        %istop = arith.minsi %ub, %cand : index",
        "        %span0 = arith.subi %istop, %is : index",
        "        %span = arith.addi %span0, %c1 : index",
        f"        %ig_32 = tensor.extract %mapx[%isc] : {ti32}",
        "        %ig = arith.index_cast %ig_32 : i32 to index",
        "        %go0 = arith.addi %gb0, %ig : index",
        "        %go1 = arith.addi %gb1, %ig : index",
        "        %go2 = arith.addi %gb2, %ig : index",
        "        %go3 = arith.addi %gb3, %ig : index",
        "        %rem = arith.remsi %span, %cvf : index",
        "        %n_vec = arith.subi %span, %rem : index",
        f"        %acc_m = scf.for %idx = %c0 to %n_vec step %cvf iter_args(%acc = %acc_s) -> (tensor<{lp1}x4x{vf}xf64>) {{",
        "          %px0 = arith.addi %isc, %idx : index",
    ])
    p_vars = []
    for l in range(lp1):
        if l == 0:
            lines.append(f"          %p0 = tensor.extract_slice %polx[%px0] [{vf}] [1] : {t1d} to tensor<{vf}xf64>")
        else:
            lines.append(f"          %px{l} = arith.addi %poff_{l}, %px0 : index")
            lines.append(f"          %p{l} = tensor.extract_slice %polx[%px{l}] [{vf}] [1] : {t1d} to tensor<{vf}xf64>")
        p_vars.append(f"%p{l}")
    g_vars = []
    for k in range(4):
        lines.append(f"          %gi{k} = arith.addi %go{k}, %idx : index")
        lines.append(f"          %s{k} = tensor.extract_slice %grid[%gi{k}] [{vf}] [1] : {tg1d} to tensor<{vf}xf64>")
        g_vars.append(f"%s{k}")
    lines.extend(_emit_virtual_view("P", p_vars, lp1, str(vf)))
    lines.extend(_emit_virtual_view("G", g_vars, 4, str(vf)))
    lines.extend([
        '          %next = linalg.generic {indexing_maps = [#map_p, #map_g, #map_acc], iterator_types = ["parallel", "parallel", "parallel"]}',
        f"            ins(%P, %G : tensor<{lp1}x{vf}xf64>, tensor<4x{vf}xf64>) outs(%acc : tensor<{lp1}x4x{vf}xf64>) {{",
        "          ^bb0(%pv: f64, %gv: f64, %a: f64): %m = arith.mulf %pv, %gv : f64",
        f"            %s = arith.addf %a, %m : f64  linalg.yield %s : f64 }} -> tensor<{lp1}x4x{vf}xf64>",
        f"          scf.yield %next : tensor<{lp1}x4x{vf}xf64>",
        "        }",
        "        %has_rem = arith.cmpi sgt, %rem, %c0 : index",
        f"        %acc_a = scf.if %has_rem -> (tensor<{lp1}x4x{vf}xf64>) {{",
        "          %pad_hi = arith.subi %cvf, %rem : index",
        "          %pxt0 = arith.addi %isc, %n_vec : index",
    ])
    pt_vars = []
    for l in range(lp1):
        if l == 0:
            lines.append(f"          %p0t = tensor.extract_slice %polx[%pxt0] [%rem] [1] : {t1d} to tensor<?xf64>")
        else:
            lines.append(f"          %pxt{l} = arith.addi %poff_{l}, %pxt0 : index")
            lines.append(f"          %p{l}t = tensor.extract_slice %polx[%pxt{l}] [%rem] [1] : {t1d} to tensor<?xf64>")
        lines.append(f"          %p{l}p = tensor.pad %p{l}t low[0] high[%pad_hi] {{ ^bb0(%ii: index): tensor.yield %cst0 : f64 }} : tensor<?xf64> to tensor<{vf}xf64>")
        pt_vars.append(f"%p{l}p")
    gt_vars = []
    for k in range(4):
        lines.append(f"          %git{k} = arith.addi %go{k}, %n_vec : index")
        lines.append(f"          %s{k}t = tensor.extract_slice %grid[%git{k}] [%rem] [1] : {tg1d} to tensor<?xf64>")
        lines.append(f"          %s{k}p = tensor.pad %s{k}t low[0] high[%pad_hi] {{ ^bb0(%ii: index): tensor.yield %cst0 : f64 }} : tensor<?xf64> to tensor<{vf}xf64>")
        gt_vars.append(f"%s{k}p")
    lines.extend(_emit_virtual_view("Pt", pt_vars, lp1, str(vf)))
    lines.extend(_emit_virtual_view("Gt", gt_vars, 4, str(vf)))
    lines.extend([
        '          %next_t = linalg.generic {indexing_maps = [#map_p, #map_g, #map_acc], iterator_types = ["parallel", "parallel", "parallel"]}',
        f"            ins(%Pt, %Gt : tensor<{lp1}x{vf}xf64>, tensor<4x{vf}xf64>) outs(%acc_m : tensor<{lp1}x4x{vf}xf64>) {{",
        "          ^bb0(%pv: f64, %gv: f64, %a: f64): %m = arith.mulf %pv, %gv : f64",
        f"            %s = arith.addf %a, %m : f64  linalg.yield %s : f64 }} -> tensor<{lp1}x4x{vf}xf64>",
        f"          scf.yield %next_t : tensor<{lp1}x4x{vf}xf64>",
        "        } else {",
        f"          scf.yield %acc_m : tensor<{lp1}x4x{vf}xf64>",
        "        }",
        "        %next_is = arith.addi %istop, %c1 : index",
        f"        scf.yield %next_is, %acc_a : index, tensor<{lp1}x4x{vf}xf64>",
        "      }",
        f"      %cx_e = tensor.empty() : tensor<{lp1}x4xf64>",
        f"      %cx_z = linalg.fill ins(%cst0 : f64) outs(%cx_e : tensor<{lp1}x4xf64>) -> tensor<{lp1}x4xf64>",
        '      %cx_r = linalg.generic {indexing_maps = [#map_acc, #map_c], iterator_types = ["parallel", "parallel", "reduction"]}',
        f"        ins(%seg_res#1 : tensor<{lp1}x4x{vf}xf64>) outs(%cx_z : tensor<{lp1}x4xf64>) {{",
        "      ^bb0(%v: f64, %c: f64): %s = arith.addf %c, %v : f64",
        f"        linalg.yield %s : f64 }} -> tensor<{lp1}x4xf64>",
    ])
    lines.extend(_emit_pol_extract("%poly", "%j1c", "%j2c", "%pol_stride", lp1, "py", indent="      ", reuse_poff=True))
    for lxp in range(lp1):
        il = "%c0" if lxp == 0 else f"%c{lxp}"
        for k in range(4):
            ik = "%c0" if k == 0 else f"%c{k}"
            lines.append(f"      %cxv_{lxp}_{k} = tensor.extract %cx_r[{il}, {ik}] : tensor<{lp1}x4xf64>")
    cur_cxy = "%cxy_cur"
    step = 0
    for lyp in range(lp1):
        for lxp in range(lp1 - lyp):
            base = lyp * lp1 * 2 + lxp * 2
            for s in range(2):
                idx = base + s
                lines.extend([
                    f"      %ci_{step} = arith.constant {idx} : index",
                    f"      %old_{step} = tensor.extract {cur_cxy}[%ci_{step}] : tensor<{cxy_len}xf64>",
                    f"      %t1_{step} = arith.mulf %cxv_{lxp}_{s}, %py1_{lyp} : f64",
                    f"      %a1_{step} = arith.addf %old_{step}, %t1_{step} : f64",
                    f"      %t2_{step} = arith.mulf %cxv_{lxp}_{s + 2}, %py2_{lyp} : f64",
                    f"      %a2_{step} = arith.addf %a1_{step}, %t2_{step} : f64",
                    f"      %cxy_u_{step} = tensor.insert %a2_{step} into {cur_cxy}[%ci_{step}] : tensor<{cxy_len}xf64>",
                ])
                cur_cxy = f"%cxy_u_{step}"
                step += 1
    lines.extend([
        f"      scf.yield {cur_cxy} : tensor<{cxy_len}xf64>",
        "    }",
        f"    return %cxy_out : tensor<{cxy_len}xf64>",
        "  }",
    ])
    return "\n".join(lines)


def emit_grid_integrate(vf: int = 8) -> str:
    hdr = (
        f"// Auto-generated by gen_grid_payloads.py (vf={vf}) — Per-k1-plane fused masked\n"
        "// grid->cx->cxy integrate (lp=0..6, zero cx[]/memset) + adjoint cxy->cxyz.\n"
        "#map_idx = affine_map<(d0, d1) -> (d1)>\n"
        "#map_2d  = affine_map<(d0, d1) -> (d0, d1)>\n"
        "#map_p   = affine_map<(d0, d1, d2) -> (d0, d2)>\n"
        "#map_g   = affine_map<(d0, d1, d2) -> (d1, d2)>\n"
        "#map_acc = affine_map<(d0, d1, d2) -> (d0, d1, d2)>\n"
        "#map_c   = affine_map<(d0, d1, d2) -> (d0, d1)>\n\n"
        "module {\n"
    )
    if vf == 0:
        funcs = [_emit_int_gpu_func(lp) for lp in range(7)]
    else:
        funcs = [_emit_plane_int_func(lp, vf) for lp in range(7)]
        funcs.extend(_emit_z2xy_func(lp, adjoint=True) for lp in range(7))
    return hdr + "\n\n".join(funcs) + "\n}\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate CP2K Region 4 Grid MLIR payloads")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--payload",
        default="all",
        choices=["all", "grid_move_center", "grid_collocate", "grid_integrate"],
    )
    ap.add_argument("--vf", type=int, default=8, choices=[0, 4, 8],
                    help="Vector width for CPU plane kernels (0 = GPU pure linalg)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    gens = {
        "grid_move_center": emit_grid_move_center,
        "grid_collocate": lambda: emit_grid_collocate(args.vf),
        "grid_integrate": lambda: emit_grid_integrate(args.vf),
    }
    names = list(gens.keys()) if args.payload == "all" else [args.payload]
    for name in names:
        (args.out_dir / f"{name}.mlir").write_text(gens[name]())


if __name__ == "__main__":
    main()
