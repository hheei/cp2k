#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K non-local vdW-DF kernels.

Constructs verified MLIR IR directly via official MLIR Python bindings:
  1. `vdw_energy_packed`: Fused cubic-spline interpolation + NQS=20 contraction +
     energy reduction + scaled writeback (B2 & B1, full & eo) + packed batch drivers.
  2. `vdw_q0_kernels`: Vectorized `get_q0_on_grid_vdw` built on `mlir_math_ops`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
_GEN_DIR = str(Path(__file__).resolve().parent)
for _p in (_LIB_DIR, _GEN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlir.ir as ir
from mlir.dialects import arith, func, linalg, llvm, math as mlir_math, memref, tensor, vector

from gen_pw_payloads import extract_c128, mul_ig_c128
from mlir_ir import (
    CONTRACT, ConstPool, _ensure_llvm_pure_intrinsic, c_f64, c_index, c_int, emit_fill, emit_for, emit_func,
    emit_generic, emit_generic_1d, emit_if, emit_interleave_2ch, emit_matmul,
    emit_reduce_add, emit_small_table_lookup24, extract_slice, f64, i1, i8,
    i32, i64, index, insert_slice, load_small_table24, map_id,
    materialize_in_dest, memref_t, noalias_attr, run_generator_cli, subview_1d,
    tensor_t, to_tensor_restrict, vec_t, writable_attr, writable_noalias_attr,
)
from mlir_math_ops import ScalarMathBuilder
from registry import (
    GRID_MAX_1D, TILE, VDW_MAX_KTAB_PACKED as MAX_KTAB_PACKED, VDW_NQS as NQS,
)
from schedules import TargetSpec


def _emit_contraction_core(name: str, rows: int, full: bool) -> None:
    k_ty, t_ty, m2 = tensor_t(NQS, NQS), tensor_t(rows, NQS), map_id(2)
    args = [k_ty] * 4 + [t_ty] + ([(t_ty, writable_attr())] if full else []) + [f64()] * (5 if full else 4)
    res_tys = [t_ty, f64()] if full else [f64()]

    with emit_func(name, args, res_tys, pattern="contraction_2cons" if full else "contraction_1cons") as (_, a):
        k0, k1, d0, d1, t_snap = a[:5]
        y_init, coeff_idx = (a[5], 6) if full else (None, 5)
        ca, cb, cc, cd = a[coeff_idx : coeff_idx + 4]
        inv_n = a[coeff_idx + 4] if full else None
        zero = c_f64(0.0)

        def _interp(vk0, vk1, vd0, vd1, _o):
            ab = arith.AddFOp(arith.MulFOp(ca, vk0, fastmath=CONTRACT).result, arith.MulFOp(cb, vk1, fastmath=CONTRACT).result, fastmath=CONTRACT).result
            cdv = arith.AddFOp(arith.MulFOp(cc, vd0, fastmath=CONTRACT).result, arith.MulFOp(cd, vd1, fastmath=CONTRACT).result, fastmath=CONTRACT).result
            return arith.AddFOp(ab, cdv, fastmath=CONTRACT).result

        k_mat = emit_generic([k0, k1, d0, d1], [tensor.EmptyOp([NQS, NQS], f64()).result], [m2] * 5, ["parallel", "parallel"], _interp, role="producer")[0]
        u_mat = emit_matmul(t_snap, k_mat, emit_fill(zero, tensor.EmptyOp([rows, NQS], f64()).result, role="fill_acc"), role="contraction")
        y_res = (
            emit_generic([u_mat], [y_init], [m2, m2], ["parallel", "parallel"], lambda u, _o: arith.MulFOp(inv_n, u).result, role="consumer_scale")[0]
            if full else None
        )
        m_mat = emit_generic([u_mat, t_snap], [tensor.EmptyOp([rows, NQS], f64()).result], [m2] * 3, ["parallel", "parallel"],
                             lambda u, t, _o: arith.MulFOp(u, t, fastmath=CONTRACT).result, role="consumer_dotmul")[0]
        p_vec = emit_reduce_add(m_mat, emit_fill(zero, tensor.EmptyOp([NQS], f64()).result, role="fill_dotcol"), [0], role="consumer_dotcol")
        e_val = tensor.ExtractOp(emit_reduce_add(p_vec, emit_fill(zero, tensor.EmptyOp([], f64()).result), [0], role="consumer_dotred"), []).result
        func.ReturnOp([y_res, e_val] if full else [e_val])


def _emit_packed_batch(full: bool) -> None:
    kt, kp, bt, t4 = tensor_t(MAX_KTAB_PACKED, NQS, NQS), tensor_t(NQS, NQS), tensor_t(16, 4, NQS), tensor_t(4, NQS)
    args = [kt, kt, tensor_t(16, elem=i64())] + [tensor_t(16)] * 4 + [bt] + ([(bt, writable_attr())] if full else []) + [index()] + ([f64()] if full else [])
    name = "vdw_batch_b2_full" if full else "vdw_batch_b2_eo"

    with emit_func(name, args, [bt, f64()] if full else [f64()]) as (_, a):
        k_tab, d_tab, k_idx, av, bv, cv, dv, t_batch = a[:8]
        y_batch, n, inv_n = (a[8], a[9], a[10]) if full else (None, a[8], None)
        c0, c1 = c_index(0), c_index(1)

        def _body(m: ir.Value, *carry: ir.Value) -> List[ir.Value]:
            ki = arith.IndexCastOp(index(), tensor.ExtractOp(k_idx, [m]).result).result
            ki1 = arith.AddIOp(ki, c1).result
            k0, k1 = extract_slice(k_tab, [ki, 0, 0], [1, NQS, NQS], kp), extract_slice(k_tab, [ki1, 0, 0], [1, NQS, NQS], kp)
            d0, d1 = extract_slice(d_tab, [ki, 0, 0], [1, NQS, NQS], kp), extract_slice(d_tab, [ki1, 0, 0], [1, NQS, NQS], kp)
            t_m = extract_slice(t_batch, [m, 0, 0], [1, 4, NQS], t4)
            cs = [tensor.ExtractOp(v, [m]).result for v in (av, bv, cv, dv)]
            if full:
                y_cur, e_cur = carry
                y_out, e_m = func.CallOp([t4, f64()], "vdw_kernel_b2_full", [k0, k1, d0, d1, t_m, extract_slice(y_cur, [m, 0, 0], [1, 4, NQS], t4), *cs, inv_n]).results
                return [insert_slice(y_out, y_cur, [m, 0, 0], [1, 4, NQS]), arith.AddFOp(e_cur, e_m).result]
            (e_m,) = func.CallOp([f64()], "vdw_kernel_b2_eo", [k0, k1, d0, d1, t_m, *cs]).results
            return [arith.AddFOp(carry[0], e_m).result]

        func.ReturnOp(emit_for(c0, n, c1, [y_batch, c_f64(0.0)] if full else [c_f64(0.0)], _body))


def build_vdw_energy_packed() -> None:
    for name, rows, full in (("vdw_kernel_b2_full", 4, True), ("vdw_kernel_b2_eo", 4, False),
                             ("vdw_kernel_b1_full", 2, True), ("vdw_kernel_b1_eo", 2, False)):
        _emit_contraction_core(name, rows, full)
    _emit_packed_batch(True)
    _emit_packed_batch(False)


def build_vdw_q0_kernels(target: Optional[TargetSpec] = None) -> None:
    is_gpu = target is not None and target.kind == "gpu"
    t, ti8 = tensor_t(TILE), tensor_t(TILE, elem=i8())
    na, wna = noalias_attr(), writable_noalias_attr()
    args = [(t, na)] * 4 + [f64()] * 4 + [(t, wna)] * 3 + [(ti8, wna)]

    with emit_func(
        "vdw_q0_tile64",
        args,
        [t, t, t, ti8],
        pattern="mem_producer_consumer" if is_gpu else "mem_staged",
    ) as (entry, a):
        rho, gx, gy, gz, q_cut, q_min, z_ab, epsr, q0_out, dr_out, dg_out, edge_out = a
        b = ScalarMathBuilder(ConstPool(entry))
        inv_qcut, neg_zab = b.div(b.fc(1.0), q_cut), b.neg(z_ab)
        pi, lda_a, lda_a1 = 3.14159265358979323846264338, 0.031091, 0.2137
        b1, b2, b3, b4 = 7.5957, 3.5876, 1.6382, 0.49294
        c_kf, c_rs = 3.09366772628013598e+00, 6.20350490899399976e-01
        c_lda1, c_dlda1, c_2a = 8.0 * pi / 3.0 * lda_a, 8.0 * pi / 9.0 * lda_a * lda_a1, 2.0 * lda_a

        def _stage1_q(vrho, vgx_r, vgy_r, vgz_r, _oq, _odr, _odg):
            m_vac = b.cmpf("olt", vrho, epsr)
            rho_s = b.select(m_vac, b.fc(1.0), vrho)
            vgx, vgy, vgz = (b.select(m_vac, b.fc(0.0), g) for g in (vgx_r, vgy_r, vgz_r))
            cbrt_rho = b.cbrt_pos(rho_s)
            kf, r_s = b.mul(b.fc(c_kf), cbrt_rho), b.div(b.fc(c_rs), cbrt_rho)
            sq_rs = b.sqrt(r_s)
            rs_32, rs2 = b.mul(r_s, sq_rs), b.mul(r_s, r_s)

            g2 = b.fma(vgx, vgx, b.fma(vgy, vgy, b.mul(vgz, vgz)))
            gpref = b.div(neg_zab, b.mul(b.mul(b.fc(36.0), kf), b.mul(rho_s, rho_s)))
            gcorr = b.mul(gpref, g2)
            lda1 = b.mul(b.fc(c_lda1), b.fma(b.fc(lda_a1), r_s, b.fc(1.0)))
            lda2 = b.mul(b.fc(c_2a), b.fma(b.fc(b4), rs2, b.fma(b.fc(b3), rs_32, b.fma(b.fc(b2), r_s, b.mul(b.fc(b1), sq_rs)))))
            inv_lda2 = b.div(b.fc(1.0), lda2)
            log_term = b.log1p_f64(inv_lda2)

            av = b.mul(b.add(kf, b.fma(lda1, log_term, gcorr)), inv_qcut)
            dlda2 = b.mul(b.fc(c_2a), b.fma(b.fc(2.0 * b4 / 3.0), rs2, b.fma(b.fc(b3 / 2.0), rs_32, b.fma(b.fc(b2 / 3.0), r_s, b.mul(b.fc(b1 / 6.0), sq_rs)))))
            t4 = b.div(b.mul(b.mul(lda1, dlda2), inv_lda2), b.add(b.fc(1.0), lda2))
            dq_dr = b.add(b.fnma(b.mul(b.fc(c_dlda1), r_s), log_term, b.fnma(b.fc(7.0 / 3.0), gcorr, b.mul(kf, b.fc(1.0 / 3.0)))), t4)
            dg_pref = b.mul(b.mul(b.fc(2.0), rho_s), gpref)
            return [av, dq_dr, dg_pref]

        def _stage2_sat(vrho, av, dq_dr, dg_pref, _oe):
            m_vac = b.cmpf("olt", vrho, epsr)
            a_ok = b.andi(b.cmpf("ogt", av, b.fc(-1.0e24)), b.cmpf("olt", av, b.fc(1.0e24)))
            a_s = b.select(a_ok, av, b.fc(0.0))
            a2 = b.mul(a_s, a_s)
            a4 = b.mul(a2, a2)
            a8 = b.mul(a4, a4)
            p0 = b.fma(a2, b.fma(b.fc(0.25), a_s, b.fc(1.0 / 3.0)), b.fma(b.fc(0.5), a_s, b.fc(1.0)))
            p1 = b.fma(a2, b.fma(b.fc(0.125), a_s, b.fc(1.0 / 7.0)), b.fma(b.fc(1.0 / 6.0), a_s, b.fc(0.2)))
            p2 = b.fma(a2, b.fma(b.fc(1.0 / 12.0), a_s, b.fc(1.0 / 11.0)), b.fma(b.fc(0.1), a_s, b.fc(1.0 / 9.0)))
            expon = b.mul(a_s, b.fma(a8, p2, b.fma(a4, p1, p0)))
            dq_poly = b.mul(b.mul(b.add(b.fc(1.0), a_s), b.add(b.fc(1.0), a2)), b.add(b.add(b.fc(1.0), a4), a8))

            exp_neg, expm1_neg, exp_ok = b.exp_expm1_f64(b.neg(expon))
            vq0_raw = b.mul(b.neg(q_cut), expm1_neg)
            dq0_dq = b.mul(dq_poly, exp_neg)
            vq0_c = b.select(b.cmpf("olt", vq0_raw, q_min), q_min, vq0_raw)

            q0_f = b.select(m_vac, q_cut, vq0_c)
            dr_f = b.select(m_vac, b.fc(0.0), b.mul(dq0_dq, dq_dr))
            dg_f = b.select(m_vac, b.fc(0.0), b.mul(dg_pref, dq0_dq))

            m_sat = b.andi(b.cmpf("oge", expon, b.fc(35.0)), b.cmpf("ole", expon, b.fc(40.0)))
            b0, b1i = b.ic(0, "i8"), b.ic(1, "i8")
            eb = b.select(m_vac, b0, b.ori(b.ori(b.select(a_ok, b0, b1i), b.select(m_sat, b1i, b0)), b.select(exp_ok, b0, b1i)))
            return [q0_f, dr_f, dg_f, eb]

        if is_gpu:
            def _fused_gpu(vrho, vgx_r, vgy_r, vgz_r, _oq, _odr, _odg, _oe):
                av, dq_dr, dg_pref = _stage1_q(vrho, vgx_r, vgy_r, vgz_r, _oq, _odr, _odg)
                return _stage2_sat(vrho, av, dq_dr, dg_pref, _oe)

            func.ReturnOp(emit_generic_1d([rho, gx, gy, gz], [q0_out, dr_out, dg_out, edge_out], _fused_gpu, role="mem_consumer"))
        else:
            s1 = emit_generic_1d([rho, gx, gy, gz], [q0_out, dr_out, dg_out], _stage1_q, role="mem_stage")
            func.ReturnOp(emit_generic_1d([rho], [s1[0], s1[1], s1[2], edge_out], _stage2_sat, role="mem_consumer"))

    # Separate L1-resident tile64 bin8 kernel (avoids adding ZMM spills to vdw_q0_tile64).
    t_qm = tensor_t(NQS)
    bin_args = [(t_qm, na), (t, na), (t, na), (t, na), (ti8, wna), (ti8, wna)]
    with emit_func("vdw_bin8_nqs20_tile64", bin_args, [ti8, ti8], pattern="mem_producer_consumer") as (entry, a):
        q_mesh, q0_in, dr_in, dg_in, fw_out, bw_out = a
        b = ScalarMathBuilder(ConstPool(entry))
        knots = [tensor.ExtractOp(q_mesh, [c_index(k)]).result for k in range(1, NQS)]
        q_end = knots[NQS - 2]

        def _bin_body(vq0, vdr, vdg, _ofw, _obw):
            i0, i1, i_last, i_neg1 = b.ic(0, "i8"), b.ic(1, "i8"), b.ic(NQS - 1, "i8"), b.ic(-1, "i8")
            z0 = b.fc(0.0)
            lo_fw, lo_bw = i1, i1
            for k in range(NQS - 2):
                lo_fw = arith.AddIOp(lo_fw, b.select(b.cmpf("ogt", vq0, knots[k]), i1, i0)).result
                lo_bw = arith.AddIOp(lo_bw, b.select(b.cmpf("oge", vq0, knots[k]), i1, i0)).result
            lo_bw = b.select(b.cmpf("oeq", vq0, vq0), lo_bw, i_last)
            at_end = b.cmpf("oeq", vq0, q_end)
            fw_sent = b.andi(at_end, arith.CmpIOp(arith.CmpIPredicate.eq, lo_fw, i_last).result)
            bw_zero = b.andi(b.cmpf("oeq", vdr, z0), b.cmpf("oeq", vdg, z0))
            bw_sent = b.andi(b.andi(at_end, arith.CmpIOp(arith.CmpIPredicate.eq, lo_bw, i_last).result), bw_zero)
            return [b.select(fw_sent, i_neg1, lo_fw), b.select(bw_sent, i_neg1, lo_bw)]

        func.ReturnOp(emit_generic_1d([q0_in, dr_in, dg_in], [fw_out, bw_out], _bin_body, role="mem_consumer"))

    # Reciprocal-space -iG . F divergence tile (shares mul_ig_c128 with PW & XC).
    t2, tc = tensor_t(TILE * 2), tensor_t(TILE, 2)
    div_args = [(t, na), (t2, na), (t2, na), (t2, na)] + [f64()] * 6 + [(tc, wna)]
    with emit_func("vdw_div_hpot_ray_tile64", div_args, [tc], pattern="mem_interleaved") as (_, a):
        kx_in, t0_in, t1_in, t2_in, c0_v, c1_v, c2_v, b00, b10, b20, dst = a
        c0_i, c1_i, c2_i = c_index(0), c_index(1), c_index(2)
        e = tensor.EmptyOp([TILE], f64()).result

        def _div_prod(kx, _o0, _o1):
            idx = linalg.IndexOp(0).result
            g0 = arith.AddFOp(c0_v, arith.MulFOp(kx, b00, fastmath=CONTRACT).result, fastmath=CONTRACT).result
            g1 = arith.AddFOp(c1_v, arith.MulFOp(kx, b10, fastmath=CONTRACT).result, fastmath=CONTRACT).result
            g2 = arith.AddFOp(c2_v, arith.MulFOp(kx, b20, fastmath=CONTRACT).result, fastmath=CONTRACT).result
            r0, i0 = extract_c128(t0_in, idx, c1_i, c2_i)
            r1, i1 = extract_c128(t1_in, idx, c1_i, c2_i)
            r2, i2 = extract_c128(t2_in, idx, c1_i, c2_i)
            re0, im0 = mul_ig_c128(g0, r0, i0, sign=-1)
            re1, im1 = mul_ig_c128(g1, r1, i1, sign=-1)
            re2, im2 = mul_ig_c128(g2, r2, i2, sign=-1)
            re = arith.AddFOp(arith.AddFOp(re0, re1).result, re2).result
            im = arith.AddFOp(arith.AddFOp(im0, im1).result, im2).result
            return [re, im]

        re_v, im_v = emit_generic_1d([kx_in], [e, e], _div_prod, role="mem_producer")
        func.ReturnOp([emit_interleave_2ch(re_v, im_v, dst, c0_i, accum=False)])

    if target is None or target.kind == "cpu":
        _emit_vdw_q0_dyn_wrappers()
        _emit_vdw_spline_and_accum_k2(target)


def _emit_vdw_q0_dyn_wrappers() -> None:
    """Dynamic-length CPU `vdw_q0_dyn` & `vdw_q0_bin_dyn` wrappers.

    Calls the 0-spill `vdw_q0_tile64` and `vdw_bin8_nqs20_tile64` kernels via
    zero-copy `subview_1d`, handles `NaN + 63 vacuum` safely (`UGE`), handles
    `n % 64` tails via stack-padded `memref.alloca`, and repairs cold edge
    lanes (`|alpha| >= 1e24`, `35 <= expon <= 40`, `NaN`) in-place via `math.*`.
    """
    m = memref_t(GRID_MAX_1D)
    mi8 = memref_t(GRID_MAX_1D, elem=i8())
    m64 = memref_t(TILE)
    m64_i8 = memref_t(TILE, elem=i8())
    t64 = tensor_t(TILE)
    t64_i8 = tensor_t(TILE, elem=i8())
    t_qm20 = tensor_t(NQS)
    na, wna = noalias_attr(), writable_noalias_attr()
    pi = 3.14159265358979323846
    lda_a, lda_a1 = 0.031091, 0.21370
    b1, b2, b3, b4 = 7.5957, 3.5876, 1.6382, 0.49294

    def _libm1(name: str, x: ir.Value) -> ir.Value:
        _ensure_llvm_pure_intrinsic(name, [f64()], f64())
        return llvm.CallOp(f64(), [x], [], ir.DenseI32ArrayAttr.get([]), callee=ir.FlatSymbolRefAttr.get(name)).result

    def _emit_exact_point(rho_v, gx_v, gy_v, gz_v, q_cut, q_min, z_ab, epsr):
        z0 = c_f64(0.0)
        is_vac = arith.CmpFOp(arith.CmpFPredicate.OLT, rho_v, epsr).result

        def _vac():
            return [q_cut, z0, z0]

        def _act():
            kf = _libm1("cbrt", arith.MulFOp(c_f64(3.0 * pi * pi), rho_v).result)
            rs = _libm1("cbrt", arith.DivFOp(c_f64(3.0), arith.MulFOp(c_f64(4.0 * pi), rho_v).result).result)
            sq_rs = mlir_math.SqrtOp(rs).result
            rs_32, rs2 = arith.MulFOp(rs, sq_rs).result, arith.MulFOp(rs, rs).result
            g2 = arith.AddFOp(arith.AddFOp(arith.MulFOp(gx_v, gx_v).result, arith.MulFOp(gy_v, gy_v).result).result, arith.MulFOp(gz_v, gz_v).result).result
            neg_zab = arith.NegFOp(z_ab).result
            denom_g = arith.MulFOp(arith.MulFOp(c_f64(36.0), kf).result, arith.MulFOp(rho_v, rho_v).result).result
            gcorr = arith.MulFOp(arith.DivFOp(neg_zab, denom_g).result, g2).result
            lda1 = arith.MulFOp(c_f64(8.0 * pi / 3.0), arith.MulFOp(c_f64(lda_a), arith.AddFOp(c_f64(1.0), arith.MulFOp(c_f64(lda_a1), rs).result).result).result).result
            lda2_s = arith.AddFOp(arith.MulFOp(c_f64(b1), sq_rs).result, arith.MulFOp(c_f64(b2), rs).result).result
            lda2_s = arith.AddFOp(lda2_s, arith.MulFOp(c_f64(b3), rs_32).result).result
            lda2_s = arith.AddFOp(lda2_s, arith.MulFOp(c_f64(b4), rs2).result).result
            lda2 = arith.MulFOp(c_f64(2.0 * lda_a), lda2_s).result
            log_t = _libm1("log1p", arith.DivFOp(c_f64(1.0), lda2).result)
            q = arith.AddFOp(arith.AddFOp(kf, arith.MulFOp(lda1, log_t).result).result, gcorr).result
            alpha = arith.DivFOp(q, q_cut).result
            deriv, mult, expon = z0, c_f64(1.0), z0
            for m_k in range(1, 13):
                deriv = arith.AddFOp(deriv, mult).result
                mult = arith.MulFOp(mult, alpha).result
                expon = arith.AddFOp(expon, arith.DivFOp(mult, c_f64(float(m_k))).result).result
            neg_exp = arith.NegFOp(expon).result
            exp_neg = _libm1("exp", neg_exp)
            q0_raw = arith.MulFOp(arith.NegFOp(q_cut).result, _libm1("expm1", neg_exp)).result
            q0_v = arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OLT, q0_raw, q_min).result, q_min, q0_raw).result
            dq0_dq = arith.MulFOp(deriv, exp_neg).result
            dlda2 = arith.MulFOp(
                c_f64(2.0 * lda_a),
                arith.AddFOp(
                    arith.AddFOp(arith.MulFOp(c_f64(b1 / 6.0), sq_rs).result, arith.MulFOp(c_f64(b2 / 3.0), rs).result).result,
                    arith.AddFOp(arith.MulFOp(c_f64(b3 / 2.0), rs_32).result, arith.MulFOp(c_f64(2.0 * b4 / 3.0), rs2).result).result,
                ).result,
            ).result
            t4 = arith.MulFOp(arith.DivFOp(lda1, arith.MulFOp(lda2, arith.AddFOp(c_f64(1.0), lda2).result).result).result, dlda2).result
            dq_dr = arith.AddFOp(
                arith.SubFOp(
                    arith.SubFOp(arith.DivFOp(kf, c_f64(3.0)).result, arith.MulFOp(c_f64(7.0 / 3.0), gcorr).result).result,
                    arith.MulFOp(arith.MulFOp(c_f64(8.0 * pi / 9.0 * lda_a * lda_a1), rs).result, log_t).result,
                ).result,
                t4,
            ).result
            dr_v = arith.MulFOp(dq0_dq, dq_dr).result
            dg_v = arith.DivFOp(arith.MulFOp(arith.MulFOp(arith.MulFOp(rho_v, dq0_dq).result, c_f64(2.0)).result, neg_zab).result, denom_g).result
            return [q0_v, dr_v, dg_v]

        return emit_if(is_vac, [f64(), f64(), f64()], _vac, _act)

    def _emit_bin8_point(nqs_idx, q_mesh, q0_v, dr_v, dg_v):
        c1, c1_32 = c_index(1), c_int(1, i32())
        z0 = c_f64(0.0)
        nqs_m1 = arith.SubIOp(nqs_idx, c1).result
        nqs_m1_32 = arith.IndexCastOp(i32(), nqs_m1).result
        is_nan = arith.CmpFOp(arith.CmpFPredicate.UNO, q0_v, q0_v).result

        def _nan_case():
            return [c1_32, nqs_m1_32]

        def _ord_case():
            def _k_body(k: ir.Value, lo_fw: ir.Value, lo_bw: ir.Value):
                xk = memref.LoadOp(q_mesh, [k]).result
                nf = arith.AddIOp(lo_fw, arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGT, q0_v, xk).result, c1_32, c_int(0, i32())).result).result
                nb = arith.AddIOp(lo_bw, arith.SelectOp(arith.CmpFOp(arith.CmpFPredicate.OGE, q0_v, xk).result, c1_32, c_int(0, i32())).result).result
                return [nf, nb]
            return emit_for(c1, nqs_m1, c1, [c1_32, c1_32], _k_body)

        lo_fw, lo_bw = emit_if(is_nan, [i32(), i32()], _nan_case, _ord_case)
        q_end = memref.LoadOp(q_mesh, [nqs_m1]).result
        at_end = arith.CmpFOp(arith.CmpFPredicate.OEQ, q0_v, q_end).result
        fw_sent = arith.AndIOp(at_end, arith.CmpIOp(arith.CmpIPredicate.eq, lo_fw, nqs_m1_32).result).result
        bw_zero = arith.AndIOp(arith.CmpFOp(arith.CmpFPredicate.OEQ, dr_v, z0).result, arith.CmpFOp(arith.CmpFPredicate.OEQ, dg_v, z0).result).result
        bw_sent = arith.AndIOp(arith.AndIOp(at_end, arith.CmpIOp(arith.CmpIPredicate.eq, lo_bw, nqs_m1_32).result).result, bw_zero).result
        i_neg1 = c_int(-1, i8())
        fw_b = arith.SelectOp(fw_sent, i_neg1, arith.TruncIOp(i8(), lo_fw).result).result
        bw_b = arith.SelectOp(bw_sent, i_neg1, arith.TruncIOp(i8(), lo_bw).result).result
        return fw_b, bw_b

    # 1. vdw_q0_dyn(n, q_cut, q_min, Z_ab, epsr, rho, gx, gy, gz, q0, dr, dg)
    q0_args = [index(), f64(), f64(), f64(), f64(), (m, na), (m, na), (m, na), (m, na), (m, wna), (m, wna), (m, wna)]
    with emit_func("vdw_q0_dyn", q0_args, [], pattern="direct_vector") as (_, a):
        n, q_cut, q_min, z_ab, epsr, rho, gx, gy, gz, q0, dr, dg = a
        c0, c1, c64 = c_index(0), c_index(1), c_index(TILE)
        i0_32, i1_32, i0_8 = c_int(0, i32()), c_int(1, i32()), c_int(0, i8())
        z0 = c_f64(0.0)
        n_vec = arith.MulIOp(arith.DivSIOp(n, c64).result, c64).result
        e64 = memref.AllocaOp(m64_i8, [], []).result

        def _tile(i: ir.Value) -> None:
            def _scan(k: ir.Value, act: ir.Value):
                r = memref.LoadOp(rho, [arith.AddIOp(i, k).result]).result
                # UGE: !(r < epsr), so NaN sets active=1!
                a1 = arith.CmpFOp(arith.CmpFPredicate.UGE, r, epsr).result
                return [arith.OrIOp(act, arith.SelectOp(a1, i1_32, i0_32).result).result]
            any_act = emit_for(c0, c64, c1, [i0_32], _scan)[0]

            def _vac() -> None:
                def _z(k: ir.Value) -> None:
                    g = arith.AddIOp(i, k).result
                    memref.StoreOp(q_cut, q0, [g])
                    memref.StoreOp(z0, dr, [g])
                    memref.StoreOp(z0, dg, [g])
                emit_for(c0, c64, c1, [], _z)

            def _act() -> None:
                sv_r, sv_x, sv_y, sv_z = subview_1d(rho, i, TILE), subview_1d(gx, i, TILE), subview_1d(gy, i, TILE), subview_1d(gz, i, TILE)
                sv_q, sv_dr, sv_dg = subview_1d(q0, i, TILE), subview_1d(dr, i, TILE), subview_1d(dg, i, TILE)
                res = func.CallOp(
                    [t64, t64, t64, t64_i8], "vdw_q0_tile64",
                    [to_tensor_restrict(sv_r), to_tensor_restrict(sv_x), to_tensor_restrict(sv_y), to_tensor_restrict(sv_z),
                     q_cut, q_min, z_ab, epsr,
                     to_tensor_restrict(sv_q, writable=True), to_tensor_restrict(sv_dr, writable=True),
                     to_tensor_restrict(sv_dg, writable=True), to_tensor_restrict(e64, writable=True)],
                ).results
                for r_v, dst_m in zip(res, (sv_q, sv_dr, sv_dg, e64)):
                    materialize_in_dest(r_v, dst_m)

                def _chk(k: ir.Value) -> None:
                    eb = memref.LoadOp(e64, [k]).result
                    def _fix() -> None:
                        g = arith.AddIOp(i, k).result
                        qv, drv, dgv = _emit_exact_point(
                            memref.LoadOp(rho, [g]).result, memref.LoadOp(gx, [g]).result,
                            memref.LoadOp(gy, [g]).result, memref.LoadOp(gz, [g]).result,
                            q_cut, q_min, z_ab, epsr,
                        )
                        memref.StoreOp(qv, q0, [g])
                        memref.StoreOp(drv, dr, [g])
                        memref.StoreOp(dgv, dg, [g])
                    emit_if(arith.CmpIOp(arith.CmpIPredicate.ne, eb, i0_8).result, [], _fix)
                emit_for(c0, c64, c1, [], _chk)

            emit_if(arith.CmpIOp(arith.CmpIPredicate.eq, any_act, i0_32).result, [], _vac, _act)

        emit_for(c0, n_vec, c64, [], _tile)

        def _tail() -> None:
            rem = arith.SubIOp(n, n_vec).result
            r_t, x_t, y_t, z_t, q_t, dr_t, dg_t = [memref.AllocaOp(m64, [], []).result for _ in range(7)]
            pad_r = arith.SubFOp(arith.MinimumFOp(z0, epsr).result, c_f64(1.0)).result
            emit_for(c0, c64, c1, [], lambda k: (
                memref.StoreOp(pad_r, r_t, [k]), memref.StoreOp(z0, x_t, [k]),
                memref.StoreOp(z0, y_t, [k]), memref.StoreOp(z0, z_t, [k]),
            ) and None)
            emit_for(c0, rem, c1, [], lambda k: (
                memref.StoreOp(memref.LoadOp(rho, [arith.AddIOp(n_vec, k).result]).result, r_t, [k]),
                memref.StoreOp(memref.LoadOp(gx, [arith.AddIOp(n_vec, k).result]).result, x_t, [k]),
                memref.StoreOp(memref.LoadOp(gy, [arith.AddIOp(n_vec, k).result]).result, y_t, [k]),
                memref.StoreOp(memref.LoadOp(gz, [arith.AddIOp(n_vec, k).result]).result, z_t, [k]),
            ) and None)
            res = func.CallOp(
                [t64, t64, t64, t64_i8], "vdw_q0_tile64",
                [to_tensor_restrict(r_t), to_tensor_restrict(x_t), to_tensor_restrict(y_t), to_tensor_restrict(z_t),
                 q_cut, q_min, z_ab, epsr,
                 to_tensor_restrict(q_t, writable=True), to_tensor_restrict(dr_t, writable=True),
                 to_tensor_restrict(dg_t, writable=True), to_tensor_restrict(e64, writable=True)],
            ).results
            for r_v, dst_m in zip(res, (q_t, dr_t, dg_t, e64)):
                materialize_in_dest(r_v, dst_m)

            def _cp(k: ir.Value) -> None:
                g = arith.AddIOp(n_vec, k).result
                eb = memref.LoadOp(e64, [k]).result

                def _fix() -> None:
                    qv, drv, dgv = _emit_exact_point(
                        memref.LoadOp(rho, [g]).result, memref.LoadOp(gx, [g]).result,
                        memref.LoadOp(gy, [g]).result, memref.LoadOp(gz, [g]).result,
                        q_cut, q_min, z_ab, epsr,
                    )
                    memref.StoreOp(qv, q0, [g]); memref.StoreOp(drv, dr, [g]); memref.StoreOp(dgv, dg, [g])

                def _ok() -> None:
                    memref.StoreOp(memref.LoadOp(q_t, [k]).result, q0, [g])
                    memref.StoreOp(memref.LoadOp(dr_t, [k]).result, dr, [g])
                    memref.StoreOp(memref.LoadOp(dg_t, [k]).result, dg, [g])

                emit_if(arith.CmpIOp(arith.CmpIPredicate.ne, eb, i0_8).result, [], _fix, _ok)

            emit_for(c0, rem, c1, [], _cp)

        emit_if(arith.CmpIOp(arith.CmpIPredicate.sgt, n, n_vec).result, [], _tail)
        func.ReturnOp([])

    # 2. vdw_q0_bin_dyn(n, nqs, compute_bw, q_cut, q_min, Z_ab, epsr, q_mesh, rho, gx, gy, gz, q0, dr, dg, bin8_fw, bin8_bw)
    bin_args = [
        index(), i32(), i32(), f64(), f64(), f64(), f64(),
        (m, na), (m, na), (m, na), (m, na), (m, na),
        (m, wna), (m, wna), (m, wna), (mi8, wna), (mi8, wna),
    ]
    with emit_func("vdw_q0_bin_dyn", bin_args, [], pattern="direct_vector") as (_, a):
        n, nqs_32, bw_32, q_cut, q_min, z_ab, epsr, q_mesh, rho, gx, gy, gz, q0, dr, dg, bin8_fw, bin8_bw = a
        c0, c1, c64 = c_index(0), c_index(1), c_index(TILE)
        i0_32, i1_32, i0_8 = c_int(0, i32()), c_int(1, i32()), c_int(0, i8())
        z0 = c_f64(0.0)
        nqs_idx = arith.IndexCastOp(index(), nqs_32).result
        do_bw = arith.CmpIOp(arith.CmpIPredicate.ne, bw_32, i0_32).result
        is_nqs20 = arith.CmpIOp(arith.CmpIPredicate.eq, nqs_32, c_int(NQS, i32())).result
        vac_fw, vac_bw = _emit_bin8_point(nqs_idx, q_mesh, q_cut, z0, z0)
        n_vec = arith.MulIOp(arith.DivSIOp(n, c64).result, c64).result
        e64 = memref.AllocaOp(m64_i8, [], []).result
        dr_s, dg_s = memref.AllocaOp(m64, [], []).result, memref.AllocaOp(m64, [], []).result
        bw_s = memref.AllocaOp(m64_i8, [], []).result

        def _tile(i: ir.Value) -> None:
            def _scan(k: ir.Value, act: ir.Value):
                r = memref.LoadOp(rho, [arith.AddIOp(i, k).result]).result
                a1 = arith.CmpFOp(arith.CmpFPredicate.UGE, r, epsr).result
                return [arith.OrIOp(act, arith.SelectOp(a1, i1_32, i0_32).result).result]
            any_act = emit_for(c0, c64, c1, [i0_32], _scan)[0]

            def _vac() -> None:
                def _z(k: ir.Value) -> None:
                    g = arith.AddIOp(i, k).result
                    memref.StoreOp(q_cut, q0, [g])
                    memref.StoreOp(vac_fw, bin8_fw, [g])
                emit_for(c0, c64, c1, [], _z)
                emit_if(
                    do_bw, [],
                    lambda: emit_for(c0, c64, c1, [], lambda k: (
                        memref.StoreOp(z0, dr, [arith.AddIOp(i, k).result]),
                        memref.StoreOp(z0, dg, [arith.AddIOp(i, k).result]),
                        memref.StoreOp(vac_bw, bin8_bw, [arith.AddIOp(i, k).result]),
                    ) and None),
                )

            def _run_active(with_bw: bool) -> None:
                sv_r, sv_x, sv_y, sv_z = subview_1d(rho, i, TILE), subview_1d(gx, i, TILE), subview_1d(gy, i, TILE), subview_1d(gz, i, TILE)
                sv_q = subview_1d(q0, i, TILE)
                sv_fw = subview_1d(bin8_fw, i, TILE, elem=i8())
                dr_m = subview_1d(dr, i, TILE) if with_bw else dr_s
                dg_m = subview_1d(dg, i, TILE) if with_bw else dg_s
                bw_m = subview_1d(bin8_bw, i, TILE, elem=i8()) if with_bw else bw_s
                res = func.CallOp(
                    [t64, t64, t64, t64_i8], "vdw_q0_tile64",
                    [to_tensor_restrict(sv_r), to_tensor_restrict(sv_x), to_tensor_restrict(sv_y), to_tensor_restrict(sv_z),
                     q_cut, q_min, z_ab, epsr,
                     to_tensor_restrict(sv_q, writable=True), to_tensor_restrict(dr_m, writable=True),
                     to_tensor_restrict(dg_m, writable=True), to_tensor_restrict(e64, writable=True)],
                ).results
                for r_v, dst_m in zip(res, (sv_q, dr_m, dg_m, e64)):
                    materialize_in_dest(r_v, dst_m)

                def _chk(k: ir.Value) -> None:
                    eb = memref.LoadOp(e64, [k]).result
                    def _fix() -> None:
                        g = arith.AddIOp(i, k).result
                        qv, drv, dgv = _emit_exact_point(
                            memref.LoadOp(rho, [g]).result, memref.LoadOp(gx, [g]).result,
                            memref.LoadOp(gy, [g]).result, memref.LoadOp(gz, [g]).result,
                            q_cut, q_min, z_ab, epsr,
                        )
                        memref.StoreOp(qv, sv_q, [k])
                        memref.StoreOp(drv, dr_m, [k])
                        memref.StoreOp(dgv, dg_m, [k])
                    emit_if(arith.CmpIOp(arith.CmpIPredicate.ne, eb, i0_8).result, [], _fix)
                emit_for(c0, c64, c1, [], _chk)

                def _bin20() -> None:
                    sv_qm = subview_1d(q_mesh, c0, NQS)
                    bres = func.CallOp(
                        [t64_i8, t64_i8], "vdw_bin8_nqs20_tile64",
                        [to_tensor_restrict(sv_qm), to_tensor_restrict(sv_q), to_tensor_restrict(dr_m), to_tensor_restrict(dg_m),
                         to_tensor_restrict(sv_fw, writable=True), to_tensor_restrict(bw_m, writable=True)],
                    ).results
                    materialize_in_dest(bres[0], sv_fw)
                    materialize_in_dest(bres[1], bw_m)

                def _bin_gen() -> None:
                    def _bk(k: ir.Value) -> None:
                        fw_b, bw_b = _emit_bin8_point(
                            nqs_idx, q_mesh,
                            memref.LoadOp(sv_q, [k]).result, memref.LoadOp(dr_m, [k]).result, memref.LoadOp(dg_m, [k]).result,
                        )
                        memref.StoreOp(fw_b, sv_fw, [k])
                        memref.StoreOp(bw_b, bw_m, [k])
                    emit_for(c0, c64, c1, [], _bk)

                emit_if(is_nqs20, [], _bin20, _bin_gen)

            emit_if(
                arith.CmpIOp(arith.CmpIPredicate.eq, any_act, i0_32).result, [],
                _vac,
                lambda: emit_if(do_bw, [], lambda: _run_active(True), lambda: _run_active(False)),
            )

        emit_for(c0, n_vec, c64, [], _tile)

        def _tail(j: ir.Value) -> None:
            qv, drv, dgv = _emit_exact_point(
                memref.LoadOp(rho, [j]).result, memref.LoadOp(gx, [j]).result,
                memref.LoadOp(gy, [j]).result, memref.LoadOp(gz, [j]).result,
                q_cut, q_min, z_ab, epsr,
            )
            fw_b, bw_b = _emit_bin8_point(nqs_idx, q_mesh, qv, drv, dgv)
            memref.StoreOp(qv, q0, [j])
            memref.StoreOp(fw_b, bin8_fw, [j])
            emit_if(
                do_bw, [],
                lambda: (
                    memref.StoreOp(drv, dr, [j]),
                    memref.StoreOp(dgv, dg, [j]),
                    memref.StoreOp(bw_b, bin8_bw, [j]),
                ) and None,
            )

        emit_for(n_vec, n, c1, [], _tail)
        func.ReturnOp([])


def _emit_vdw_spline_and_accum_k2(target: Optional[TargetSpec]) -> None:
    """Target-aware MLIR vdW spline theta & accum_pot k=2 plane kernels (nqs <= 24).

    Uses `emit_small_table_lookup24` (`vpermi2var`+`permvar` on `x86_avx512`,
    portable indexed loads on other CPU targets), preserving exact all-vacuum
    (`m_sent == all_true`) fast-skip, `q0 == q_end` sentinel handling, and
    bit-accurate FP64 cubic spline + derivative arithmetic.
    """
    tw = int(target.tile_w) if target is not None else 8
    m24 = memref_t(24)
    m_f64 = memref_t(GRID_MAX_1D)
    m_i8 = memref_t(GRID_MAX_1D, elem=i8())
    na, wna = noalias_attr(), writable_noalias_attr()
    vf = vec_t(tw, f64())
    vi64 = vec_t(tw, i64())
    vi8 = vec_t(tw, i8())
    vi1 = vec_t(tw, i1())

    def _splat_f(v: ir.Value) -> ir.Value:
        return vector.SplatOp(vf, v).result

    def _splat_i64(v: ir.Value) -> ir.Value:
        return vector.SplatOp(vi64, v).result

    def _vload_f(buf: ir.Value, idx: ir.Value) -> ir.Value:
        return vector.LoadOp(vf, buf, [idx]).result

    def _vstore_f(val: ir.Value, buf: ir.Value, idx: ir.Value) -> None:
        vector.StoreOp(val, buf, [idx])

    def _all_true(mask: ir.Value) -> ir.Value:
        return vector.ReductionOp(i1(), vector.CombiningKind.AND, mask).result

    def _any_true(mask: ir.Value) -> ir.Value:
        return vector.ReductionOp(i1(), vector.CombiningKind.OR, mask).result

    def _load_bin8_vec(bin8: ir.Value, i: ir.Value, v0_i: ir.Value, v1_i: ir.Value, v_max_lo0: ir.Value):
        b8 = vector.LoadOp(vi8, bin8, [i]).result
        b64 = arith.ExtSIOp(vi64, b8).result
        m_sent = arith.CmpIOp(arith.CmpIPredicate.slt, b64, v0_i).result
        lo0 = arith.SubIOp(b64, v1_i).result
        lo0 = arith.MinSIOp(arith.MaxSIOp(lo0, v0_i).result, v_max_lo0).result
        lo0 = arith.SelectOp(m_sent, v_max_lo0, lo0).result
        return lo0, m_sent

    # ------------------------------------------------------------------
    # 1. vdw_spline_theta_plane_b8_k2
    # ------------------------------------------------------------------
    sp_args = [
        index(), i64(), i64(),
        (m24, na), (m24, na), (m24, na), (m24, na), (m24, na),
        (m_f64, na), (m_f64, na), (m_i8, na), (m_f64, wna), (m_f64, wna),
    ]
    with emit_func("vdw_spline_theta_plane_b8_k2", sp_args, [], pattern="direct_vector") as (_, a):
        n_plane, nqs, ch0, q_mesh24, inv24, dq26_24, d2_0_24, d2_1_24, q0, rho, bin8, r_pl0, r_pl1 = a
        c0_idx, c1_idx, ctw_idx = c_index(0), c_index(1), c_index(tw)
        c0_i, c1_i, c2_i, c16_i = c_int(0, i64()), c_int(1, i64()), c_int(2, i64()), c_int(16, i64())
        c0_f, c1_f = c_f64(0.0), c_f64(1.0)
        nqs_m1 = arith.SubIOp(nqs, c1_i).result
        max_lo0 = arith.SubIOp(nqs, c2_i).result
        ch1 = arith.AddIOp(ch0, c1_i).result
        x_end = memref.LoadOp(q_mesh24, [arith.IndexCastOp(index(), nqs_m1).result]).result
        is_last_ch1 = arith.CmpIOp(arith.CmpIPredicate.eq, ch1, nqs_m1).result
        val_end1 = arith.SelectOp(is_last_ch1, c1_f, c0_f).result

        t_q = load_small_table24(target, q_mesh24)
        t_inv = load_small_table24(target, inv24)
        t_dq26 = load_small_table24(target, dq26_24)

        v0_i, v1_i, v16_i = _splat_i64(c0_i), _splat_i64(c1_i), _splat_i64(c16_i)
        v_max_lo0 = _splat_i64(max_lo0)
        v_ch0, v_ch1 = _splat_i64(ch0), _splat_i64(ch1)
        v_zero, v_one, v_x_end, v_val_end1 = _splat_f(c0_f), _splat_f(c1_f), _splat_f(x_end), _splat_f(val_end1)

        n_vec = arith.MulIOp(arith.DivSIOp(n_plane, ctw_idx).result, ctw_idx).result

        def _vec_body(i: ir.Value) -> None:
            lo0, m_sent = _load_bin8_vec(bin8, i, v0_i, v1_i, v_max_lo0)
            vrho = _vload_f(rho, i)

            def _store_end() -> None:
                _vstore_f(arith.MulFOp(v_zero, vrho).result, r_pl0, i)
                _vstore_f(arith.MulFOp(v_val_end1, vrho).result, r_pl1, i)

            def _not_all_sent() -> None:
                vq0 = _vload_f(q0, i)
                m_qend = arith.CmpFOp(arith.CmpFPredicate.OEQ, vq0, v_x_end).result
                m_at_max = arith.CmpIOp(arith.CmpIPredicate.eq, lo0, v_max_lo0).result
                m_end = arith.OrIOp(m_sent, arith.AndIOp(m_qend, m_at_max).result).result

                def _eval() -> None:
                    hi0 = arith.AddIOp(lo0, v1_i).result
                    m_lo16 = arith.CmpIOp(arith.CmpIPredicate.sge, lo0, v16_i).result
                    m_hi16 = arith.CmpIOp(arith.CmpIPredicate.sge, hi0, v16_i).result
                    q_lo = emit_small_table_lookup24(target, t_q, lo0, m_lo16)
                    q_hi = emit_small_table_lookup24(target, t_q, hi0, m_hi16)
                    inv = emit_small_table_lookup24(target, t_inv, lo0, m_lo16)
                    c26 = emit_small_table_lookup24(target, t_dq26, lo0, m_lo16)
                    va = arith.SelectOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, vq0, q_lo).result,
                        v_one,
                        arith.MulFOp(arith.SubFOp(q_hi, vq0).result, inv).result,
                    ).result
                    vb = arith.SelectOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, vq0, q_hi).result,
                        v_one,
                        arith.MulFOp(arith.SubFOp(vq0, q_lo).result, inv).result,
                    ).result
                    vc = arith.MulFOp(arith.SubFOp(arith.MulFOp(arith.MulFOp(va, va).result, va).result, va).result, c26).result
                    vd = arith.MulFOp(arith.SubFOp(arith.MulFOp(arith.MulFOp(vb, vb).result, vb).result, vb).result, c26).result

                    for d2_buf, v_ch, v_vend, r_out in (
                        (d2_0_24, v_ch0, v_zero, r_pl0),
                        (d2_1_24, v_ch1, v_val_end1, r_pl1),
                    ):
                        t_d2 = load_small_table24(target, d2_buf)
                        d2_lo = emit_small_table_lookup24(target, t_d2, lo0, m_lo16)
                        d2_hi = emit_small_table_lookup24(target, t_d2, hi0, m_hi16)
                        y_lo = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, lo0, v_ch).result, v_one, v_zero).result
                        y_hi = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, hi0, v_ch).result, v_one, v_zero).result
                        t1 = arith.AddFOp(arith.MulFOp(va, y_lo).result, arith.MulFOp(vb, y_hi).result).result
                        t2 = arith.AddFOp(arith.MulFOp(vc, d2_lo).result, arith.MulFOp(vd, d2_hi).result).result
                        val = arith.SelectOp(m_end, v_vend, arith.AddFOp(t1, t2).result).result
                        _vstore_f(arith.MulFOp(val, vrho).result, r_out, i)

                emit_if(_all_true(m_end), [], _store_end, _eval)

            emit_if(_all_true(m_sent), [], _store_end, _not_all_sent)

        emit_for(c0_idx, n_vec, ctw_idx, [], _vec_body)

        def _tail_body(i: ir.Value) -> None:
            b64 = arith.ExtSIOp(i64(), memref.LoadOp(bin8, [i]).result).result
            s_rho = memref.LoadOp(rho, [i]).result
            s_sent = arith.CmpIOp(arith.CmpIPredicate.slt, b64, c0_i).result

            def _s_end() -> None:
                memref.StoreOp(arith.MulFOp(c0_f, s_rho).result, r_pl0, [i])
                memref.StoreOp(arith.MulFOp(val_end1, s_rho).result, r_pl1, [i])

            def _s_active() -> None:
                s_lo0 = arith.MinSIOp(arith.MaxSIOp(arith.SubIOp(b64, c1_i).result, c0_i).result, max_lo0).result
                s_q0 = memref.LoadOp(q0, [i]).result
                s_end = arith.AndIOp(
                    arith.CmpFOp(arith.CmpFPredicate.OEQ, s_q0, x_end).result,
                    arith.CmpIOp(arith.CmpIPredicate.eq, s_lo0, max_lo0).result,
                ).result

                def _s_eval() -> None:
                    s_hi0 = arith.AddIOp(s_lo0, c1_i).result
                    lo_idx = arith.IndexCastOp(index(), s_lo0).result
                    hi_idx = arith.IndexCastOp(index(), s_hi0).result
                    q_lo = memref.LoadOp(q_mesh24, [lo_idx]).result
                    q_hi = memref.LoadOp(q_mesh24, [hi_idx]).result
                    inv = memref.LoadOp(inv24, [lo_idx]).result
                    c26 = memref.LoadOp(dq26_24, [lo_idx]).result
                    sa = arith.SelectOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, s_q0, q_lo).result,
                        c1_f,
                        arith.MulFOp(arith.SubFOp(q_hi, s_q0).result, inv).result,
                    ).result
                    sb = arith.SelectOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, s_q0, q_hi).result,
                        c1_f,
                        arith.MulFOp(arith.SubFOp(s_q0, q_lo).result, inv).result,
                    ).result
                    sc = arith.MulFOp(arith.SubFOp(arith.MulFOp(arith.MulFOp(sa, sa).result, sa).result, sa).result, c26).result
                    sd = arith.MulFOp(arith.SubFOp(arith.MulFOp(arith.MulFOp(sb, sb).result, sb).result, sb).result, c26).result
                    for d2_buf, s_ch, r_out in ((d2_0_24, ch0, r_pl0), (d2_1_24, ch1, r_pl1)):
                        d2_lo = memref.LoadOp(d2_buf, [lo_idx]).result
                        d2_hi = memref.LoadOp(d2_buf, [hi_idx]).result
                        y_lo = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, s_lo0, s_ch).result, c1_f, c0_f).result
                        y_hi = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, s_hi0, s_ch).result, c1_f, c0_f).result
                        t1 = arith.AddFOp(arith.MulFOp(sa, y_lo).result, arith.MulFOp(sb, y_hi).result).result
                        t2 = arith.AddFOp(arith.MulFOp(sc, d2_lo).result, arith.MulFOp(sd, d2_hi).result).result
                        memref.StoreOp(arith.MulFOp(arith.AddFOp(t1, t2).result, s_rho).result, r_out, [i])

                emit_if(s_end, [], _s_end, _s_eval)

            emit_if(s_sent, [], _s_end, _s_active)

        emit_for(n_vec, n_plane, c1_idx, [], _tail_body)
        func.ReturnOp([])

    # ------------------------------------------------------------------
    # 2. vdw_accum_pot_plane_b8_k2
    # ------------------------------------------------------------------
    ac_args = [
        index(), i64(), i64(),
        (m24, na), (m24, na), (m24, na), (m24, na), (m24, na), (m24, na),
        (m_f64, na), (m_f64, na), (m_f64, na), (m_i8, na),
        (m_f64, na), (m_f64, na), (m_f64, wna), (m_f64, wna),
    ]
    with emit_func("vdw_accum_pot_plane_b8_k2", ac_args, [], pattern="direct_vector") as (_, a):
        (
            n_plane, nqs, ch0,
            q_mesh24, inv24, dq6_24, dq26_24, d2_0_24, d2_1_24,
            q0, dq0_drho, dq0_dgradrho, bin8,
            u_pl0, u_pl1, potential, hpot,
        ) = a
        c0_idx, c1_idx, ctw_idx = c_index(0), c_index(1), c_index(tw)
        c0_i, c1_i, c2_i, c16_i = c_int(0, i64()), c_int(1, i64()), c_int(2, i64()), c_int(16, i64())
        c0_f, c1_f, c3_f = c_f64(0.0), c_f64(1.0), c_f64(3.0)
        nqs_m1 = arith.SubIOp(nqs, c1_i).result
        max_lo0 = arith.SubIOp(nqs, c2_i).result
        ch1 = arith.AddIOp(ch0, c1_i).result
        x_end = memref.LoadOp(q_mesh24, [arith.IndexCastOp(index(), nqs_m1).result]).result
        is_last_ch1 = arith.CmpIOp(arith.CmpIPredicate.eq, ch1, nqs_m1).result

        t_q = load_small_table24(target, q_mesh24)
        t_inv = load_small_table24(target, inv24)
        t_dq6 = load_small_table24(target, dq6_24)
        t_dq26 = load_small_table24(target, dq26_24)

        v0_i, v1_i, v16_i = _splat_i64(c0_i), _splat_i64(c1_i), _splat_i64(c16_i)
        v_max_lo0 = _splat_i64(max_lo0)
        v_ch0, v_ch1 = _splat_i64(ch0), _splat_i64(ch1)
        v_zero, v_one, v_three, v_x_end = _splat_f(c0_f), _splat_f(c1_f), _splat_f(c3_f), _splat_f(x_end)
        v_true = vector.SplatOp(vi1, c_int(1, i1())).result

        n_vec = arith.MulIOp(arith.DivSIOp(n_plane, ctw_idx).result, ctw_idx).result

        def _vec_body(i: ir.Value) -> None:
            lo0, m_sent = _load_bin8_vec(bin8, i, v0_i, v1_i, v_max_lo0)

            def _skip_store() -> None:
                def _add_last() -> None:
                    _vstore_f(arith.AddFOp(_vload_f(potential, i), _vload_f(u_pl1, i)).result, potential, i)
                emit_if(is_last_ch1, [], _add_last)

            def _not_all_sent() -> None:
                vq0 = _vload_f(q0, i)
                vdr = _vload_f(dq0_drho, i)
                vdg = _vload_f(dq0_dgradrho, i)
                m_qend = arith.CmpFOp(arith.CmpFPredicate.OEQ, vq0, v_x_end).result
                m_skip_extra = arith.AndIOp(
                    arith.AndIOp(m_qend, arith.CmpIOp(arith.CmpIPredicate.eq, lo0, v_max_lo0).result).result,
                    arith.AndIOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, vdr, v_zero).result,
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, vdg, v_zero).result,
                    ).result,
                ).result
                m_skip = arith.OrIOp(m_sent, m_skip_extra).result

                def _eval() -> None:
                    hi0 = arith.AddIOp(lo0, v1_i).result
                    m_lo16 = arith.CmpIOp(arith.CmpIPredicate.sge, lo0, v16_i).result
                    m_hi16 = arith.CmpIOp(arith.CmpIPredicate.sge, hi0, v16_i).result
                    q_lo = emit_small_table_lookup24(target, t_q, lo0, m_lo16)
                    q_hi = emit_small_table_lookup24(target, t_q, hi0, m_hi16)
                    inv = emit_small_table_lookup24(target, t_inv, lo0, m_lo16)
                    dq6v = emit_small_table_lookup24(target, t_dq6, lo0, m_lo16)
                    c26 = emit_small_table_lookup24(target, t_dq26, lo0, m_lo16)
                    va = arith.SelectOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, vq0, q_lo).result,
                        v_one,
                        arith.MulFOp(arith.SubFOp(q_hi, vq0).result, inv).result,
                    ).result
                    vb = arith.SelectOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, vq0, q_hi).result,
                        v_one,
                        arith.MulFOp(arith.SubFOp(vq0, q_lo).result, inv).result,
                    ).result
                    a2 = arith.MulFOp(va, va).result
                    b2 = arith.MulFOp(vb, vb).result
                    vc = arith.MulFOp(arith.SubFOp(arith.MulFOp(a2, va).result, va).result, c26).result
                    vd = arith.MulFOp(arith.SubFOp(arith.MulFOp(b2, vb).result, vb).result, c26).result
                    ve = arith.MulFOp(arith.SubFOp(arith.MulFOp(v_three, a2).result, v_one).result, dq6v).result
                    vf_c = arith.MulFOp(arith.SubFOp(arith.MulFOp(v_three, b2).result, v_one).result, dq6v).result

                    m_active = arith.XOrIOp(m_skip, v_true).result
                    m_hpot = arith.AndIOp(
                        arith.CmpFOp(arith.CmpFPredicate.UNE, vq0, v_x_end).result,
                        arith.XOrIOp(m_sent, v_true).result,
                    ).result
                    any_hpot = _any_true(m_hpot)
                    vpot = _vload_f(potential, i)
                    vhpot = emit_if(any_hpot, [vf], lambda: [_vload_f(hpot, i)], lambda: [v_zero])[0]

                    # Channel 0
                    t_d2_0 = load_small_table24(target, d2_0_24)
                    d2_lo0 = emit_small_table_lookup24(target, t_d2_0, lo0, m_lo16)
                    d2_hi0 = emit_small_table_lookup24(target, t_d2_0, hi0, m_hi16)
                    vu0 = _vload_f(u_pl0, i)
                    y_lo0 = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, lo0, v_ch0).result, v_one, v_zero).result
                    y_hi0 = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, hi0, v_ch0).result, v_one, v_zero).result
                    dp0 = arith.AddFOp(
                        arith.SubFOp(arith.MulFOp(arith.SubFOp(y_hi0, y_lo0).result, inv).result, arith.MulFOp(ve, d2_lo0).result).result,
                        arith.MulFOp(vf_c, d2_hi0).result,
                    ).result
                    p0 = arith.AddFOp(
                        arith.AddFOp(
                            arith.AddFOp(arith.MulFOp(va, y_lo0).result, arith.MulFOp(vb, y_hi0).result).result,
                            arith.MulFOp(vc, d2_lo0).result,
                        ).result,
                        arith.MulFOp(vd, d2_hi0).result,
                    ).result
                    pot_add0 = arith.MulFOp(vu0, arith.AddFOp(p0, arith.MulFOp(dp0, vdr).result).result).result
                    vpot = arith.SelectOp(m_active, arith.AddFOp(vpot, pot_add0).result, vpot).result
                    vhpot = emit_if(
                        any_hpot,
                        [vf],
                        lambda: [arith.SelectOp(m_hpot, arith.AddFOp(vhpot, arith.MulFOp(arith.MulFOp(vu0, dp0).result, vdg).result).result, vhpot).result],
                        lambda: [vhpot],
                    )[0]

                    # Channel 1
                    t_d2_1 = load_small_table24(target, d2_1_24)
                    d2_lo1 = emit_small_table_lookup24(target, t_d2_1, lo0, m_lo16)
                    d2_hi1 = emit_small_table_lookup24(target, t_d2_1, hi0, m_hi16)
                    vu1 = _vload_f(u_pl1, i)
                    y_lo1 = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, lo0, v_ch1).result, v_one, v_zero).result
                    y_hi1 = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, hi0, v_ch1).result, v_one, v_zero).result
                    dp1 = arith.AddFOp(
                        arith.SubFOp(arith.MulFOp(arith.SubFOp(y_hi1, y_lo1).result, inv).result, arith.MulFOp(ve, d2_lo1).result).result,
                        arith.MulFOp(vf_c, d2_hi1).result,
                    ).result
                    p1 = arith.AddFOp(
                        arith.AddFOp(
                            arith.AddFOp(arith.MulFOp(va, y_lo1).result, arith.MulFOp(vb, y_hi1).result).result,
                            arith.MulFOp(vc, d2_lo1).result,
                        ).result,
                        arith.MulFOp(vd, d2_hi1).result,
                    ).result
                    pot_add1 = arith.MulFOp(vu1, arith.AddFOp(p1, arith.MulFOp(dp1, vdr).result).result).result

                    def _store_pot_last() -> None:
                        upd = arith.SelectOp(m_skip, vu1, pot_add1).result
                        _vstore_f(arith.AddFOp(vpot, upd).result, potential, i)

                    def _store_pot_other() -> None:
                        _vstore_f(arith.SelectOp(m_active, arith.AddFOp(vpot, pot_add1).result, vpot).result, potential, i)

                    emit_if(is_last_ch1, [], _store_pot_last, _store_pot_other)

                    def _store_hpot() -> None:
                        pref1 = arith.MulFOp(arith.MulFOp(vu1, dp1).result, vdg).result
                        _vstore_f(arith.SelectOp(m_hpot, arith.AddFOp(vhpot, pref1).result, vhpot).result, hpot, i)

                    emit_if(any_hpot, [], _store_hpot)

                emit_if(_all_true(m_skip), [], _skip_store, _eval)

            emit_if(_all_true(m_sent), [], _skip_store, _not_all_sent)

        emit_for(c0_idx, n_vec, ctw_idx, [], _vec_body)

        def _tail_body(i: ir.Value) -> None:
            b64 = arith.ExtSIOp(i64(), memref.LoadOp(bin8, [i]).result).result
            s_sent = arith.CmpIOp(arith.CmpIPredicate.slt, b64, c0_i).result

            def _s_skip() -> None:
                def _add_last() -> None:
                    p_old = memref.LoadOp(potential, [i]).result
                    u1 = memref.LoadOp(u_pl1, [i]).result
                    memref.StoreOp(arith.AddFOp(p_old, u1).result, potential, [i])
                emit_if(is_last_ch1, [], _add_last)

            def _s_active() -> None:
                s_lo0 = arith.MinSIOp(arith.MaxSIOp(arith.SubIOp(b64, c1_i).result, c0_i).result, max_lo0).result
                s_q0 = memref.LoadOp(q0, [i]).result
                s_dr = memref.LoadOp(dq0_drho, [i]).result
                s_dg = memref.LoadOp(dq0_dgradrho, [i]).result
                s_qend = arith.CmpFOp(arith.CmpFPredicate.OEQ, s_q0, x_end).result
                s_skip = arith.AndIOp(
                    arith.AndIOp(s_qend, arith.CmpIOp(arith.CmpIPredicate.eq, s_lo0, max_lo0).result).result,
                    arith.AndIOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, s_dr, c0_f).result,
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, s_dg, c0_f).result,
                    ).result,
                ).result

                def _s_eval() -> None:
                    s_hi0 = arith.AddIOp(s_lo0, c1_i).result
                    lo_idx = arith.IndexCastOp(index(), s_lo0).result
                    hi_idx = arith.IndexCastOp(index(), s_hi0).result
                    q_lo = memref.LoadOp(q_mesh24, [lo_idx]).result
                    q_hi = memref.LoadOp(q_mesh24, [hi_idx]).result
                    inv = memref.LoadOp(inv24, [lo_idx]).result
                    dq6v = memref.LoadOp(dq6_24, [lo_idx]).result
                    c26 = memref.LoadOp(dq26_24, [lo_idx]).result
                    sa = arith.SelectOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, s_q0, q_lo).result,
                        c1_f,
                        arith.MulFOp(arith.SubFOp(q_hi, s_q0).result, inv).result,
                    ).result
                    sb = arith.SelectOp(
                        arith.CmpFOp(arith.CmpFPredicate.OEQ, s_q0, q_hi).result,
                        c1_f,
                        arith.MulFOp(arith.SubFOp(s_q0, q_lo).result, inv).result,
                    ).result
                    a2, b2 = arith.MulFOp(sa, sa).result, arith.MulFOp(sb, sb).result
                    sc = arith.MulFOp(arith.SubFOp(arith.MulFOp(a2, sa).result, sa).result, c26).result
                    sd = arith.MulFOp(arith.SubFOp(arith.MulFOp(b2, sb).result, sb).result, c26).result
                    se = arith.MulFOp(arith.SubFOp(arith.MulFOp(c3_f, a2).result, c1_f).result, dq6v).result
                    sf = arith.MulFOp(arith.SubFOp(arith.MulFOp(c3_f, b2).result, c1_f).result, dq6v).result

                    u0 = memref.LoadOp(u_pl0, [i]).result
                    u1 = memref.LoadOp(u_pl1, [i]).result
                    pot = memref.LoadOp(potential, [i]).result
                    dps = []
                    for d2_buf, s_ch, u_val in ((d2_0_24, ch0, u0), (d2_1_24, ch1, u1)):
                        d2_lo = memref.LoadOp(d2_buf, [lo_idx]).result
                        d2_hi = memref.LoadOp(d2_buf, [hi_idx]).result
                        y_lo = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, s_lo0, s_ch).result, c1_f, c0_f).result
                        y_hi = arith.SelectOp(arith.CmpIOp(arith.CmpIPredicate.eq, s_hi0, s_ch).result, c1_f, c0_f).result
                        dp = arith.AddFOp(
                            arith.SubFOp(arith.MulFOp(arith.SubFOp(y_hi, y_lo).result, inv).result, arith.MulFOp(se, d2_lo).result).result,
                            arith.MulFOp(sf, d2_hi).result,
                        ).result
                        p = arith.AddFOp(
                            arith.AddFOp(
                                arith.AddFOp(arith.MulFOp(sa, y_lo).result, arith.MulFOp(sb, y_hi).result).result,
                                arith.MulFOp(sc, d2_lo).result,
                            ).result,
                            arith.MulFOp(sd, d2_hi).result,
                        ).result
                        pot = arith.AddFOp(pot, arith.MulFOp(u_val, arith.AddFOp(p, arith.MulFOp(dp, s_dr).result).result).result).result
                        dps.append(dp)
                    memref.StoreOp(pot, potential, [i])

                    def _do_hpot() -> None:
                        hp = memref.LoadOp(hpot, [i]).result
                        hp = arith.AddFOp(hp, arith.MulFOp(arith.MulFOp(u0, dps[0]).result, s_dg).result).result
                        hp = arith.AddFOp(hp, arith.MulFOp(arith.MulFOp(u1, dps[1]).result, s_dg).result).result
                        memref.StoreOp(hp, hpot, [i])

                    emit_if(arith.CmpFOp(arith.CmpFPredicate.UNE, s_q0, x_end).result, [], _do_hpot)

                emit_if(s_skip, [], _s_skip, _s_eval)

            emit_if(s_sent, [], _s_skip, _s_active)

        emit_for(n_vec, n_plane, c1_idx, [], _tail_body)
        func.ReturnOp([])


BUILDERS: Dict[str, Callable[[], None]] = {"vdw_energy_packed": build_vdw_energy_packed, "vdw_q0_kernels": build_vdw_q0_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K vdW MLIR payloads", BUILDERS)
