#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K built-in PBE XC kernels (RKS + UKS).

Constructs verified, zero-libm, target-agnostic FP64 MLIR kernels directly via official
MLIR Python bindings and `mlir_math_ops.ScalarMathBuilder` (`cbrt_pos`, `log1p_f64`,
`exp_expm1_f64`) for CP2K's built-in PBE / revPBE / PBEsol functional (`src/xc/xc_pbe.F`).

Consolidates RKS (`lda`), UKS (`lsd`), and derivative modes (`d1` energy + 1st derivs,
`d0` energy-only) around shared mathematical definitions:
  - `_pw92_channel`          : Perdew-Wang 92 LDA correlation g(rs) & dg/drs
  - `_pbe_corr_enhancement`  : PBE correlation enhancement H(ec_unif, t, phi, beta)
  - `_pbe_exchange_channel`  : PBE exchange enhancement F_x(s) (spin-scaled for UKS)

Emits 4 production kernels in `xc_pbe_kernels_mlir.o`:
  - `xc_pbe_lda_d1_tile64` / `xc_pbe_lda_d0_tile64` (RKS)
  - `xc_pbe_lsd_d1_tile64` / `xc_pbe_lsd_d0_tile64` (UKS)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional, Tuple

_LIB_DIR = str(Path(__file__).resolve().parent.parent)
if _LIB_DIR not in sys.path:
    sys.path.insert(0, _LIB_DIR)

import mlir.ir as ir
from mlir.dialects import arith, func, memref, tensor

from mlir_ir import (
    ConstPool,
    c_f64,
    c_index,
    c_int,
    emit_for,
    emit_func,
    emit_generic_1d,
    emit_if,
    f64,
    i32,
    index,
    materialize_in_dest,
    memref_t,
    noalias_attr,
    run_generator_cli,
    subview_1d,
    tensor_t,
    to_tensor_restrict,
    writable_noalias_attr,
)
from mlir_math_ops import ScalarMathBuilder
from registry import GRID_MAX_1D, TILE
from schedules import TARGETS, TargetSpec
from gen_xc_payloads import (
    CBRT2,
    PI,
    PW92_0,
    PW92_INV_FZ20_EXACT,
    compute_rs_terms,
    pw92_channel,
    pw92_pol_channels,
    pw92_pol_spin_interp,
)

# ---------------------------------------------------------------------------
# PBE Physical Constants (matching src/xc/xc_pbe.F)
# ---------------------------------------------------------------------------
INV_PI = 1.0 / PI
GAMMA_VAR = (1.0 - math.log(2.0)) / (PI * PI)
INV_GAMMA = 1.0 / GAMMA_VAR
C_KF = (3.0 * PI * PI) ** (1.0 / 3.0)
EPS_CLAMP = 2.2204460492503131e-16 * 1.0e4  # Fortran EPSILON(0.0_dp) * 1.e4_dp


@dataclass(frozen=True)
class _PhiTerms:
    phi: ir.Value
    phi2: ir.Value
    phi3: ir.Value
    inv_phi: ir.Value
    inv_phi3: ir.Value


@dataclass(frozen=True)
class _PbeCorrResult:
    ec_gga: ir.Value
    d_ecgga_decu: Optional[ir.Value]
    d_ecgga_dphi: Optional[ir.Value]
    dh_dt: Optional[ir.Value]


# ---------------------------------------------------------------------------
# Shared PBE Mathematical Building Blocks (RKS + UKS, d0 + d1)
# ---------------------------------------------------------------------------
def _pbe_corr_enhancement(
    b: ScalarMathBuilder,
    ec_unif: ir.Value,
    t_val: ir.Value,
    beta: ir.Value,
    *,
    phi_terms: Optional[_PhiTerms],
    need_deriv: bool,
) -> _PbeCorrResult:
    """Cancellation-free PBE GGA correlation ec_gga = ec_unif + H(ec_unif, t, phi, beta).

    Uses the exact identity `e^x * (1 + y + y^2) = O + em1` where `em1 = expm1(x)` and
    `O = 1 + e^x * (y + y^2)`, giving:
      ec_gga = -gamma * phi^3 * log1p(em1 / O)   (zero cancellation for all y >= 0!)
    For UKS `d1` (which also needs `log1p(u_h)` cleanly in `d_ecgga_dphi` at small `y`),
    a single `log1p_f64` call splits branchlessly at `y > 1.0` between `em1 * inv_o` and
    `u_h = em1 * (y + y^2) * inv_den_q` with zero extra divisions.
    Derivatives use `1 + u_h = O / den_q` so `d(ec_gga)/d(ec_unif)` is strictly positive
    and overflow-safe without forming `den_q * O`.
    """
    one = b.fc(1.0)
    beta_ov_g = b.mul(beta, b.fc(INV_GAMMA))
    gamma_phi3 = b.fc(GAMMA_VAR) if phi_terms is None else b.mul(b.fc(GAMMA_VAR), phi_terms.phi3)
    x_exp = b.mul(b.neg(ec_unif), b.fc(INV_GAMMA))
    if phi_terms is not None:
        x_exp = b.mul(x_exp, phi_terms.inv_phi3)
    e_val, em1, _ = b.exp_expm1_f64(x_exp)
    inv_em1 = b.div(one, em1)
    a_var = b.mul(beta_ov_g, inv_em1)

    t2 = b.mul(t_val, t_val)
    y = b.mul(a_var, t2)
    y2 = b.mul(y, y)
    y_p_y2 = b.add(y, y2)
    one_p_ev_yy = b.fma(e_val, y_p_y2, one)

    if not need_deriv:
        # Energy-only: only 2 divisions total (inv_em1 and em1 / O), zero branches!
        ec_gga = b.mul(b.neg(gamma_phi3), b.log1p_f64(b.div(em1, one_p_ev_yy)))
        return _PbeCorrResult(ec_gga, None, None, None)

    den_q = b.add(one, y_p_y2)
    inv_den_q = b.div(one, den_q)
    inv_o = b.div(one, one_p_ev_yy)
    one_p_2y_ov_o = b.mul(b.fma(b.fc(2.0), y, one), inv_o)
    d_ecgga_decu = b.fma(b.mul(e_val, b.mul(y, inv_den_q)), one_p_2y_ov_o, inv_o)
    beta_phi3 = beta if phi_terms is None else b.mul(beta, phi_terms.phi3)
    dh_dt = b.mul(b.mul(b.fc(2.0), beta_phi3), b.mul(b.mul(t_val, inv_den_q), one_p_2y_ov_o))

    if phi_terms is None:
        # RKS d1: unified branchless formula reuses inv_o (3 divisions total, same as baseline)
        ec_gga = b.mul(b.neg(gamma_phi3), b.log1p_f64(b.mul(em1, inv_o)))
        return _PbeCorrResult(ec_gga, d_ecgga_decu, None, dh_dt)

    # UKS d1: single log1p_f64 split at y > 1.0 gives both ec_gga and small-y log1p(u_h)
    use_tail = b.cmpf("ogt", y, one)
    u_h = b.mul(em1, b.mul(y_p_y2, inv_den_q))
    log_arg = b.select(use_tail, b.mul(em1, inv_o), u_h)
    lg_res = b.log1p_f64(log_arg)
    ec_gga = b.select(use_tail, b.mul(b.neg(gamma_phi3), lg_res), b.fma(gamma_phi3, lg_res, ec_unif))

    three_inv_phi = b.mul(b.fc(3.0), phi_terms.inv_phi)
    dphi_tail = b.mul(three_inv_phi, b.fnma(ec_unif, d_ecgga_decu, ec_gga))
    y2_ov_d = b.mul(y2, inv_den_q)
    twoy_p_y2_ov_o = b.mul(b.fma(b.fc(2.0), y, y2), inv_o)
    dphi_small = b.fma(
        b.mul(b.mul(three_inv_phi, ec_unif), e_val),
        b.mul(y2_ov_d, twoy_p_y2_ov_o),
        b.mul(b.mul(b.fc(3.0 * GAMMA_VAR), phi_terms.phi2), lg_res),
    )
    d_ecgga_dphi = b.select(use_tail, dphi_tail, dphi_small)
    return _PbeCorrResult(ec_gga, d_ecgga_decu, d_ecgga_dphi, dh_dt)


def _pbe_exchange_channel(
    b: ScalarMathBuilder,
    r_s: ir.Value,
    r_s13: ir.Value,
    nd_s: ir.Value,
    kappa: ir.Value,
    mu: ir.Value,
    mu_ov_k: ir.Value,
    *,
    kf_scale: float = 1.0,
    kf: Optional[ir.Value] = None,
    need_deriv: bool = True,
) -> Tuple[ir.Value, Optional[ir.Value], Optional[ir.Value]]:
    """Shared PBE exchange energy density & derivatives for RKS (`kf_scale=1`) and UKS (`CBRT2`)."""
    kf_s = b.mul(b.fc(C_KF * kf_scale), r_s13) if kf is None else kf
    ex_u = b.mul(b.fc(-0.75 * INV_PI), kf_s)
    s_nd = b.div(b.fc(0.5), b.mul(kf_s, r_s))
    s_val = b.mul(nd_s, s_nd)
    s2 = b.mul(s_val, s_val)
    den_x = b.fma(mu_ov_k, s2, b.fc(1.0))
    inv_dx = b.div(b.fc(1.0), den_x)
    fx = b.fma(b.mul(mu, s2), inv_dx, b.fc(1.0))
    r_ex = b.mul(r_s, ex_u)
    e0_x = b.mul(r_ex, fx)
    if not need_deriv:
        return e0_x, None, None

    dfx_ds = b.mul(b.mul(b.mul(b.fc(2.0), mu), s_val), b.mul(inv_dx, inv_dx))
    # d(r * ex_u * Fx)/dr = (4/3) * ex_u * (Fx - s * dFx/ds)  (r * (1/r) cancels analytically)
    er_x = b.mul(b.mul(b.fc(4.0 / 3.0), ex_u), b.fnma(s_val, dfx_ds, fx))
    end_x = b.mul(b.mul(r_ex, dfx_ds), s_nd)
    return e0_x, er_x, end_x


# ---------------------------------------------------------------------------
# Consolidated RKS (`lda`) & UKS (`lsd`) Kernels (`d1` and `d0`)
# ---------------------------------------------------------------------------
def _emit_pbe_lda_tile(*, need_deriv: bool) -> None:
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    n_out = 3 if need_deriv else 1
    tag = "d1" if need_deriv else "d0"
    args = [(t, na)] * 2 + [f64()] * 6 + [(t, wna)] * n_out

    pat = "mem_staged" if need_deriv else "mem_producer_consumer"
    with emit_func(
        f"xc_pbe_lda_{tag}_tile{TILE}", args, [t] * n_out, pattern=pat
    ) as (entry, a):
        rho_in, ndrho_in, eps_rho, kappa, beta, mu, scale_ex, scale_ec = a[:8]
        outs = a[8:]
        b = ScalarMathBuilder(ConstPool(entry))
        mu_ov_k = b.div(mu, kappa)

        if not need_deriv:
            def _body_d0(*vals: ir.Value) -> List[ir.Value]:
                rho, ndrho = vals[0], vals[1]
                oe = vals[2:]
                active = b.cmpf("ogt", rho, eps_rho)
                r = b.select(active, rho, b.fc(1.0))
                nd = b.select(active, ndrho, b.fc(0.0))

                r13 = b.cbrt_pos(r)
                inv_r = b.div(b.fc(1.0), r)
                inv_r13 = b.div(b.fc(1.0), r13)

                rs_t = compute_rs_terms(b, inv_r13, need_deriv=False)
                ec0, _ = pw92_channel(b, rs_t, PW92_0, -1.0, need_deriv=False)

                kf = b.mul(b.fc(C_KF), r13)
                ks = b.mul(b.fc(2.0), b.sqrt(b.mul(kf, b.fc(INV_PI))))
                inv_ks = b.div(b.fc(1.0), ks)
                t_val = b.mul(nd, b.mul(b.mul(b.fc(0.5), inv_ks), inv_r))

                corr = _pbe_corr_enhancement(b, ec0, t_val, beta, phi_terms=None, need_deriv=False)
                e0_x, _, _ = _pbe_exchange_channel(
                    b, r, r13, nd, kappa, mu, mu_ov_k, kf=kf, need_deriv=False
                )
                d_e0 = b.fma(scale_ec, b.mul(r, corr.ec_gga), b.mul(scale_ex, e0_x))
                return [b.add(oe[0], b.select(active, d_e0, b.fc(0.0)))]

            func.ReturnOp(emit_generic_1d([rho_in, ndrho_in], outs, _body_d0, role="mem_consumer"))
            return

        def _stage1_corr(rho, ndrho, oe0, oer, oend, _or13):
            active = b.cmpf("ogt", rho, eps_rho)
            r = b.select(active, rho, b.fc(1.0))
            nd = b.select(active, ndrho, b.fc(0.0))

            r13 = b.cbrt_pos(r)
            inv_r = b.div(b.fc(1.0), r)
            inv_r13 = b.div(b.fc(1.0), r13)

            rs_t = compute_rs_terms(b, inv_r13, need_deriv=True)
            ec0, dec0_drs = pw92_channel(b, rs_t, PW92_0, -1.0, need_deriv=True)

            kf = b.mul(b.fc(C_KF), r13)
            ks = b.mul(b.fc(2.0), b.sqrt(b.mul(kf, b.fc(INV_PI))))
            inv_ks = b.div(b.fc(1.0), ks)
            t_nd = b.mul(b.mul(b.fc(0.5), inv_ks), inv_r)
            t_val = b.mul(nd, t_nd)

            corr = _pbe_corr_enhancement(b, ec0, t_val, beta, phi_terms=None, need_deriv=True)
            assert dec0_drs is not None and corr.d_ecgga_decu is not None and corr.dh_dt is not None
            rs_rho = b.mul(b.mul(b.fc(-1.0 / 3.0), rs_t.rs), inv_r)
            ec0_rho = b.mul(dec0_drs, rs_rho)
            t_rho = b.mul(b.mul(b.fc(-7.0 / 6.0), t_val), inv_r)
            ec_gga_rho = b.fma(corr.d_ecgga_decu, ec0_rho, b.mul(corr.dh_dt, t_rho))
            h_ndrho = b.mul(corr.dh_dt, t_nd)
            ec_d_rho = b.fma(r, ec_gga_rho, corr.ec_gga)
            return [
                b.add(oe0, b.select(active, b.mul(scale_ec, b.mul(r, corr.ec_gga)), b.fc(0.0))),
                b.add(oer, b.select(active, b.mul(scale_ec, ec_d_rho), b.fc(0.0))),
                b.add(oend, b.select(active, b.mul(scale_ec, b.mul(r, h_ndrho)), b.fc(0.0))),
                r13,
            ]

        r13_init = tensor.EmptyOp([TILE], f64()).result
        s1 = emit_generic_1d([rho_in, ndrho_in], list(outs) + [r13_init], _stage1_corr, role="mem_stage")

        def _stage2_ex(rho, ndrho, r13, oe0, oer, oend):
            active = b.cmpf("ogt", rho, eps_rho)
            r = b.select(active, rho, b.fc(1.0))
            nd = b.select(active, ndrho, b.fc(0.0))
            kf = b.mul(b.fc(C_KF), r13)
            e0_x, er_x, end_x = _pbe_exchange_channel(
                b, r, r13, nd, kappa, mu, mu_ov_k, kf=kf, need_deriv=True
            )
            assert er_x is not None and end_x is not None
            return [
                b.add(oe0, b.select(active, b.mul(scale_ex, e0_x), b.fc(0.0))),
                b.add(oer, b.select(active, b.mul(scale_ex, er_x), b.fc(0.0))),
                b.add(oend, b.select(active, b.mul(scale_ex, end_x), b.fc(0.0))),
            ]

        func.ReturnOp(emit_generic_1d([rho_in, ndrho_in, s1[3]], list(s1[:3]), _stage2_ex, role="mem_consumer"))


def _emit_pbe_lsd_tile(*, need_deriv: bool, is_gpu: bool = False) -> None:
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    n_out = 6 if need_deriv else 1
    tag = "d1" if need_deriv else "d0"
    args = [(t, na)] * 5 + [f64()] * 6 + [(t, wna)] * n_out

    with emit_func(
        f"xc_pbe_lsd_{tag}_tile{TILE}",
        args,
        [t] * n_out,
        pattern="mem_producer_consumer" if is_gpu else "mem_staged",
    ) as (entry, a):
        rhoa_in, rhob_in, ndrho_in, ndrhoa_in, ndrhob_in = a[:5]
        eps_rho, kappa, beta, mu, scale_ex, scale_ec = a[5:11]
        outs = a[11:]
        b = ScalarMathBuilder(ConstPool(entry))
        mu_ov_k = b.div(mu, kappa)

        def _sanitize_ab(rhoa, rhob):
            ra_pos = b.select(b.cmpf("ogt", rhoa, b.fc(0.0)), rhoa, b.fc(0.0))
            rb_pos = b.select(b.cmpf("ogt", rhob, b.fc(0.0)), rhob, b.fc(0.0))
            active = b.cmpf("ogt", b.add(ra_pos, rb_pos), eps_rho)
            ra_cl = b.select(b.cmpf("ogt", ra_pos, b.fc(EPS_CLAMP)), ra_pos, b.fc(EPS_CLAMP))
            rb_cl = b.select(b.cmpf("ogt", rb_pos, b.fc(EPS_CLAMP)), rb_pos, b.fc(EPS_CLAMP))
            ra = b.select(active, ra_cl, b.fc(0.5))
            rb = b.select(active, rb_cl, b.fc(0.5))
            return active, ra, rb

        # Stage 1: PW92 uniform channels (ec0, ec1, alc [+ derivs] + r13)
        def _stage1_pw(rhoa, rhob, *_outs):
            _, ra, rb = _sanitize_ab(rhoa, rhob)
            return pw92_pol_channels(b, ra, rb, need_deriv=need_deriv)

        # Stage 2: PW92 spin-interp + PBE correlation H -> accumulate into outs & save ra13, rb13
        def _stage2_corr(*vals: ir.Value) -> List[ir.Value]:
            rhoa, rhob, ndrho = vals[0], vals[1], vals[2]
            if need_deriv:
                r13, ec0, dec0_drs, ec1, dec1_drs, alc, dalc_drs = vals[3:10]
                oe = vals[10:]
            else:
                r13, ec0, ec1, alc = vals[3:7]
                dec0_drs = dec1_drs = dalc_drs = None
                oe = vals[7:]

            active, ra, rb = _sanitize_ab(rhoa, rhob)
            ndt = b.select(active, ndrho, b.fc(0.0))
            one = b.fc(1.0)
            sp = pw92_pol_spin_interp(
                b, ra, rb, r13, ec0, ec1, alc,
                inv_fz20=PW92_INV_FZ20_EXACT,
                dec0_drs=dec0_drs, dec1_drs=dec1_drs, dalc_drs=dalc_drs,
                need_deriv=need_deriv, need_inv_3ab=need_deriv,
            )

            phi = b.mul(b.fc(0.5), b.add(sp.a2, sp.b2))
            phi2 = b.mul(phi, phi)
            phi3 = b.mul(phi2, phi)
            inv_phi = b.div(one, phi)
            inv_phi3 = b.mul(b.mul(inv_phi, inv_phi), inv_phi)
            phi_t = _PhiTerms(phi=phi, phi2=phi2, phi3=phi3, inv_phi=inv_phi, inv_phi3=inv_phi3)

            kf = b.mul(b.fc(C_KF), r13)
            ks = b.mul(b.fc(2.0), b.sqrt(b.mul(kf, b.fc(INV_PI))))
            inv_ks = b.div(one, ks)
            t_nd = b.mul(b.mul(b.fc(0.5), inv_phi), b.mul(inv_ks, sp.inv_r))
            t_val = b.mul(ndt, t_nd)

            corr = _pbe_corr_enhancement(
                b, sp.ec, t_val, beta, phi_terms=phi_t, need_deriv=need_deriv
            )
            out_e0 = b.add(oe[0], b.select(active, b.mul(scale_ec, b.mul(sp.r, corr.ec_gga)), b.fc(0.0)))
            if not need_deriv:
                return [out_e0, sp.ra13, sp.rb13]

            assert sp.rs is not None and sp.dec_drs is not None and sp.dec_dchi is not None
            assert sp.d_ab is not None and sp.inv_3ab is not None
            assert (
                corr.d_ecgga_decu is not None
                and corr.d_ecgga_dphi is not None
                and corr.dh_dt is not None
            )
            inv_r2 = b.mul(sp.inv_r, sp.inv_r)
            dchi_dra = b.mul(b.mul(b.fc(2.0), rb), inv_r2)
            dchi_drb = b.mul(b.mul(b.fc(-2.0), ra), inv_r2)
            rs_rho = b.mul(b.mul(b.fc(-1.0 / 3.0), sp.rs), sp.inv_r)

            dec_unif_dr = b.mul(sp.dec_drs, rs_rho)
            dec_unif_dra = b.fma(sp.dec_dchi, dchi_dra, dec_unif_dr)
            dec_unif_drb = b.fma(sp.dec_dchi, dchi_drb, dec_unif_dr)

            dphi_dchi = b.mul(b.neg(sp.d_ab), sp.inv_3ab)
            dphi_dra = b.mul(dphi_dchi, dchi_dra)
            dphi_drb = b.mul(dphi_dchi, dchi_drb)

            t_dr = b.mul(b.mul(b.fc(-7.0 / 6.0), t_val), sp.inv_r)
            dt_dphi = b.neg(b.mul(t_val, inv_phi))
            t_dra = b.fma(dt_dphi, dphi_dra, t_dr)
            t_drb = b.fma(dt_dphi, dphi_drb, t_dr)

            ec_gga_dra = b.fma(
                corr.d_ecgga_decu,
                dec_unif_dra,
                b.fma(corr.d_ecgga_dphi, dphi_dra, b.mul(corr.dh_dt, t_dra)),
            )
            ec_gga_drb = b.fma(
                corr.d_ecgga_decu,
                dec_unif_drb,
                b.fma(corr.d_ecgga_dphi, dphi_drb, b.mul(corr.dh_dt, t_drb)),
            )
            h_ndrho = b.mul(corr.dh_dt, t_nd)
            return [
                out_e0,
                b.add(oe[1], b.select(active, b.mul(scale_ec, b.fma(sp.r, ec_gga_dra, corr.ec_gga)), b.fc(0.0))),
                b.add(oe[2], b.select(active, b.mul(scale_ec, b.fma(sp.r, ec_gga_drb, corr.ec_gga)), b.fc(0.0))),
                b.add(oe[3], b.select(active, b.mul(scale_ec, b.mul(sp.r, h_ndrho)), b.fc(0.0))),
                sp.ra13,
                sp.rb13,
            ]

        # Stage 3: PBE exchange spin-a & spin-b (reuses ra13, rb13; 0 cbrt_pos)
        def _stage3_ex(*vals: ir.Value) -> List[ir.Value]:
            rhoa, rhob, ndrhoa, ndrhob, ra13, rb13 = vals[:6]
            oe = vals[6:]
            active, ra, rb = _sanitize_ab(rhoa, rhob)
            nda = b.select(active, ndrhoa, b.fc(0.0))
            ndb = b.select(active, ndrhob, b.fc(0.0))
            e0_xa, er_xa, end_xa = _pbe_exchange_channel(
                b, ra, ra13, nda, kappa, mu, mu_ov_k, kf_scale=CBRT2, need_deriv=need_deriv
            )
            e0_xb, er_xb, end_xb = _pbe_exchange_channel(
                b, rb, rb13, ndb, kappa, mu, mu_ov_k, kf_scale=CBRT2, need_deriv=need_deriv
            )
            out_e0 = b.add(oe[0], b.select(active, b.mul(scale_ex, b.add(e0_xa, e0_xb)), b.fc(0.0)))
            if not need_deriv:
                return [out_e0]
            assert er_xa is not None and er_xb is not None and end_xa is not None and end_xb is not None
            return [
                out_e0,
                b.add(oe[1], b.select(active, b.mul(scale_ex, er_xa), b.fc(0.0))),
                b.add(oe[2], b.select(active, b.mul(scale_ex, er_xb), b.fc(0.0))),
                b.add(oe[3], b.select(active, b.mul(scale_ex, end_xa), b.fc(0.0))),
                b.add(oe[4], b.select(active, b.mul(scale_ex, end_xb), b.fc(0.0))),
            ]

        if is_gpu:
            def _gpu_body(*vals: ir.Value) -> List[ir.Value]:
                rhoa, rhob, ndrho, ndrhoa, ndrhob = vals[:5]
                oe = vals[5:]
                s1_v = _stage1_pw(rhoa, rhob)
                if need_deriv:
                    s2_v = _stage2_corr(
                        rhoa, rhob, ndrho, *s1_v, oe[0], oe[1], oe[2], oe[3], b.fc(0.0), b.fc(0.0)
                    )
                    s3_v = _stage3_ex(
                        rhoa, rhob, ndrhoa, ndrhob, s2_v[4], s2_v[5],
                        s2_v[0], s2_v[1], s2_v[2], oe[4], oe[5],
                    )
                    return [s3_v[0], s3_v[1], s3_v[2], s2_v[3], s3_v[3], s3_v[4]]
                s2_v = _stage2_corr(rhoa, rhob, ndrho, *s1_v, oe[0], b.fc(0.0), b.fc(0.0))
                return _stage3_ex(rhoa, rhob, ndrhoa, ndrhob, s2_v[1], s2_v[2], s2_v[0])

            func.ReturnOp(
                emit_generic_1d(
                    [rhoa_in, rhob_in, ndrho_in, ndrhoa_in, ndrhob_in],
                    outs,
                    _gpu_body,
                    role="mem_consumer",
                )
            )
            return

        n_s1 = 7 if need_deriv else 4
        s1_init = [tensor.EmptyOp([TILE], f64()).result for _ in range(n_s1)]
        s1_res = emit_generic_1d([rhoa_in, rhob_in], s1_init, _stage1_pw, role="mem_stage")

        ra13_init = tensor.EmptyOp([TILE], f64()).result
        rb13_init = tensor.EmptyOp([TILE], f64()).result
        s2_outs = ([outs[0], outs[1], outs[2], outs[3]] if need_deriv else [outs[0]]) + [ra13_init, rb13_init]
        s2_res = emit_generic_1d(
            [rhoa_in, rhob_in, ndrho_in] + list(s1_res),
            s2_outs,
            _stage2_corr,
            role="mem_stage",
        )

        if need_deriv:
            s3_res = emit_generic_1d(
                [rhoa_in, rhob_in, ndrhoa_in, ndrhob_in, s2_res[4], s2_res[5]],
                [s2_res[0], s2_res[1], s2_res[2], outs[4], outs[5]],
                _stage3_ex,
                role="mem_consumer",
            )
            func.ReturnOp([s3_res[0], s3_res[1], s3_res[2], s2_res[3], s3_res[3], s3_res[4]])
        else:
            s3_res = emit_generic_1d(
                [rhoa_in, rhob_in, ndrhoa_in, ndrhob_in, s2_res[1], s2_res[2]],
                [s2_res[0]],
                _stage3_ex,
                role="mem_consumer",
            )
            func.ReturnOp(s3_res)


def _emit_pbe_dyn_wrapper(is_lsd: bool, need_deriv: bool) -> None:
    """Dynamic-length CPU PBE wrapper calling the 0-spill staged `tile64` kernel.

    Handles full 64-lane tiles via zero-copy `memref.subview` and `n % 64` tail
    via stack `memref.alloca` padded with `min(0, eps_rho)` / `0.0` (0 heap allocs).
    """
    m = memref_t(GRID_MAX_1D)
    m64 = memref_t(TILE)
    t64 = tensor_t(TILE)
    na, wna = noalias_attr(), writable_noalias_attr()
    n_in = 5 if is_lsd else 2
    n_out = (6 if is_lsd else 3) if need_deriv else 1
    tile_fn = f"xc_pbe_{'lsd' if is_lsd else 'lda'}_d{'1' if need_deriv else '0'}_tile64"
    dyn_name = f"xc_pbe_{'lsd' if is_lsd else 'lda'}_d{'1' if need_deriv else '0'}"
    # Args: (n, [do_e0 if need_deriv], eps_rho, kappa, beta, mu, scale_ex, scale_ec, ins..., outs...)
    args = [index()] + ([i32()] if need_deriv else []) + [f64()] * 6 + [(m, na)] * n_in + [(m, wna)] * n_out

    with emit_func(dyn_name, args, [], pattern="direct_vector") as (_, a):
        n = a[0]
        off = 1
        do_e0 = a[off] if need_deriv else None
        if need_deriv:
            off += 1
        scalars = list(a[off : off + 6])
        eps_rho = scalars[0]
        ins = list(a[off + 6 : off + 6 + n_in])
        outs = list(a[off + 6 + n_in :])

        c0, c1, c64 = c_index(0), c_index(1), c_index(TILE)
        z0 = c_f64(0.0)
        n_vec = arith.MulIOp(arith.DivSIOp(n, c64).result, c64).result
        rem = arith.SubIOp(n, n_vec).result
        has_rem = arith.CmpIOp(arith.CmpIPredicate.sgt, rem, c0).result
        write_e0 = arith.CmpIOp(arith.CmpIPredicate.ne, do_e0, c_int(0, i32())).result if need_deriv else None

        def _call_tile(in_svs: List[ir.Value], out_svs: List[ir.Value]) -> None:
            t_ins = [to_tensor_restrict(sv, writable=False) for sv in in_svs]
            t_outs = [to_tensor_restrict(sv, writable=True) for sv in out_svs]
            res = func.CallOp([t64] * n_out, tile_fn, t_ins + scalars + t_outs).results
            for r, sv in zip(res, out_svs):
                materialize_in_dest(r, sv)

        # Full 64-lane tiles
        def _run_tiles(use_e0: bool) -> None:
            s0 = None if use_e0 else memref.AllocaOp(m64, [], []).result
            if s0 is not None:
                emit_for(c0, c64, c1, [], lambda k: memref.StoreOp(z0, s0, [k]))

            def _tile_body(i: ir.Value) -> None:
                in_svs = [subview_1d(buf, i, TILE) for buf in ins]
                out_svs = [subview_1d(buf, i, TILE) for buf in outs] if use_e0 else [s0] + [subview_1d(buf, i, TILE) for buf in outs[1:]]
                _call_tile(in_svs, out_svs)

            emit_for(c0, n_vec, c64, [], _tile_body)

        if need_deriv:
            emit_if(write_e0, [], lambda: _run_tiles(True), lambda: _run_tiles(False))
        else:
            _run_tiles(True)

        # Tail (n % 64) via stack-padded 64-lane tile
        def _tail() -> None:
            in_t = [memref.AllocaOp(m64, [], []).result for _ in range(n_in)]
            out_t = [memref.AllocaOp(m64, [], []).result for _ in range(n_out)]
            pad_rho = arith.MinimumFOp(z0, arith.MulFOp(c_f64(0.5), eps_rho).result if is_lsd else eps_rho).result
            n_rho = 2 if is_lsd else 1

            def _init_pad(k: ir.Value) -> None:
                for idx_i, buf in enumerate(in_t):
                    memref.StoreOp(pad_rho if idx_i < n_rho else z0, buf, [k])
                for buf in out_t:
                    memref.StoreOp(z0, buf, [k])

            emit_for(c0, c64, c1, [], _init_pad)

            def _copy_in(k: ir.Value) -> None:
                src_i = arith.AddIOp(n_vec, k).result
                for src, dst in zip(ins, in_t):
                    memref.StoreOp(memref.LoadOp(src, [src_i]).result, dst, [k])

            emit_for(c0, rem, c1, [], _copy_in)
            _call_tile(in_t, out_t)

            def _accum_out(k: ir.Value) -> None:
                dst_i = arith.AddIOp(n_vec, k).result
                if need_deriv:
                    emit_if(
                        write_e0, [],
                        lambda: memref.StoreOp(
                            arith.AddFOp(memref.LoadOp(outs[0], [dst_i]).result, memref.LoadOp(out_t[0], [k]).result).result,
                            outs[0], [dst_i],
                        ),
                    )
                    for idx_o in range(1, n_out):
                        memref.StoreOp(
                            arith.AddFOp(memref.LoadOp(outs[idx_o], [dst_i]).result, memref.LoadOp(out_t[idx_o], [k]).result).result,
                            outs[idx_o], [dst_i],
                        )
                else:
                    memref.StoreOp(
                        arith.AddFOp(memref.LoadOp(outs[0], [dst_i]).result, memref.LoadOp(out_t[0], [k]).result).result,
                        outs[0], [dst_i],
                    )

            emit_for(c0, rem, c1, [], _accum_out)

        emit_if(has_rem, [], _tail)
        func.ReturnOp([])


def build_xc_pbe_kernels(target: TargetSpec = TARGETS["x86_avx512"]) -> None:
    is_gpu = target.kind == "gpu"
    _emit_pbe_lda_tile(need_deriv=True)
    _emit_pbe_lda_tile(need_deriv=False)
    _emit_pbe_lsd_tile(need_deriv=True, is_gpu=is_gpu)
    _emit_pbe_lsd_tile(need_deriv=False, is_gpu=is_gpu)
    if not is_gpu:
        _emit_pbe_dyn_wrapper(is_lsd=False, need_deriv=True)
        _emit_pbe_dyn_wrapper(is_lsd=False, need_deriv=False)
        _emit_pbe_dyn_wrapper(is_lsd=True, need_deriv=True)
        _emit_pbe_dyn_wrapper(is_lsd=True, need_deriv=False)


BUILDERS: Dict[str, Callable[[], None]] = {"xc_pbe_kernels": build_xc_pbe_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K built-in PBE XC MLIR payloads", BUILDERS)
