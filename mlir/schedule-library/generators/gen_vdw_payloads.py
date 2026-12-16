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
from mlir.dialects import arith, func, linalg, tensor

from gen_pw_payloads import extract_c128, mul_ig_c128
from mlir_ir import (
    CONTRACT, ConstPool, c_f64, c_index, emit_fill, emit_for, emit_func,
    emit_generic, emit_generic_1d, emit_interleave_2ch, emit_matmul,
    emit_reduce_add, extract_slice, f64, i8, i64, index, insert_slice, map_id,
    noalias_attr, run_generator_cli, tensor_t, writable_attr,
    writable_noalias_attr,
)
from mlir_math_ops import ScalarMathBuilder
from registry import TILE, VDW_MAX_KTAB_PACKED as MAX_KTAB_PACKED, VDW_NQS as NQS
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


BUILDERS: Dict[str, Callable[[], None]] = {"vdw_energy_packed": build_vdw_energy_packed, "vdw_q0_kernels": build_vdw_q0_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K vdW MLIR payloads", BUILDERS)
