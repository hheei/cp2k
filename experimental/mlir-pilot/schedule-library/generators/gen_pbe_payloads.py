#!/usr/bin/env python3
"""Structured MLIR payload generator for CP2K built-in PBE XC (RKS + UKS, Region 7).

Constructs verified, zero-libm, target-agnostic FP64 MLIR kernels directly via official
MLIR Python bindings and `mlir_math_ops.ScalarMathBuilder` (`cbrt_pos`, `log_pos`, `exp_f64`)
for CP2K's built-in PBE / revPBE / PBEsol functional (`src/xc/xc_pbe.F`).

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
from mlir.dialects import func

from mlir_ir import (
    ConstPool,
    emit_func,
    emit_generic_1d,
    f64,
    noalias_attr,
    run_generator_cli,
    tensor_t,
    writable_noalias_attr,
)
from mlir_math_ops import ScalarMathBuilder
from registry import TILE

# ---------------------------------------------------------------------------
# PBE / PW92 Physical Constants (matching src/xc/xc_pbe.F)
# ---------------------------------------------------------------------------
PI = 3.141592653589793238462643383279502884197
INV_PI = 1.0 / PI
GAMMA_VAR = (1.0 - math.log(2.0)) / (PI * PI)
INV_GAMMA = 1.0 / GAMMA_VAR
C_RS = (3.0 / (4.0 * PI)) ** (1.0 / 3.0)
C_KF = (3.0 * PI * PI) ** (1.0 / 3.0)
CBRT2 = 2.0 ** (1.0 / 3.0)
EPS_CLAMP = 2.2204460492503131e-16 * 1.0e4  # Fortran EPSILON(0.0_dp) * 1.e4_dp

# Perdew-Wang 92 LDA correlation parameters: (A, alpha_1, beta_1, beta_2, beta_3, beta_4)
PW92_0 = (0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)   # unpolarized ec0
PW92_1 = (0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)  # polarized ec1
PW92_A = (0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)  # spin stiffness alpha_c


@dataclass(frozen=True)
class _RsTerms:
    rs: ir.Value
    rs_half: ir.Value
    inv_rsh: Optional[ir.Value]
    rs_32: ir.Value
    rs_sq: ir.Value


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
    dh_dt: Optional[ir.Value]
    dh_da: Optional[ir.Value]
    dh_dphi_expl: Optional[ir.Value]
    e_val: ir.Value
    inv_em1: ir.Value
    a_var: ir.Value


# ---------------------------------------------------------------------------
# Shared Mathematical Building Blocks (RKS + UKS, d0 + d1)
# ---------------------------------------------------------------------------
def _compute_rs_terms(b: ScalarMathBuilder, inv_r13: ir.Value, *, need_deriv: bool) -> _RsTerms:
    rs = b.mul(b.fc(C_RS), inv_r13)
    rs_half = b.sqrt(rs)
    inv_rsh = b.div(b.fc(1.0), rs_half) if need_deriv else None
    rs_32 = b.mul(rs_half, rs)
    rs_sq = b.mul(rs, rs)
    return _RsTerms(rs=rs, rs_half=rs_half, inv_rsh=inv_rsh, rs_32=rs_32, rs_sq=rs_sq)


def _pw92_channel(
    b: ScalarMathBuilder,
    rs_t: _RsTerms,
    params: Tuple[float, float, float, float, float, float],
    sign: float,
    *,
    need_deriv: bool,
) -> Tuple[ir.Value, Optional[ir.Value]]:
    """Compute PW92 g(rs) = sign * 2*A*(1 + a1*rs)*ln(1 + 1/(2*A*Q(rs))) and optional dg/drs."""
    a_i, a1_i, b1_i, b2_i, b3_i, b4_i = params
    gp = b.fma(
        b.fc(b4_i),
        rs_t.rs_sq,
        b.fma(b.fc(b3_i), rs_t.rs_32, b.fma(b.fc(b2_i), rs_t.rs, b.mul(b.fc(b1_i), rs_t.rs_half))),
    )
    inv_gp = b.div(b.fc(1.0), gp)
    arg = b.fma(b.fc(0.5 / a_i), inv_gp, b.fc(1.0))
    lg = b.log_pos(arg)
    t_lin = b.fma(b.fc(a1_i), rs_t.rs, b.fc(1.0))
    val = b.mul(b.mul(b.fc(sign * 2.0 * a_i), t_lin), lg)
    if not need_deriv:
        return val, None

    assert rs_t.inv_rsh is not None
    dgp = b.fma(
        b.fc(2.0 * b4_i),
        rs_t.rs,
        b.fma(b.fc(1.5 * b3_i), rs_t.rs_half, b.fma(b.fc(0.5 * b1_i), rs_t.inv_rsh, b.fc(b2_i))),
    )
    inv_gp2 = b.mul(inv_gp, inv_gp)
    term_q = b.div(b.mul(b.mul(t_lin, inv_gp2), dgp), arg)
    term_l = b.mul(b.fc(2.0 * a_i * a1_i), lg)
    dval_drs = b.sub(term_l, term_q) if sign > 0.0 else b.sub(term_q, term_l)
    return val, dval_drs


def _pbe_corr_enhancement(
    b: ScalarMathBuilder,
    ec_unif: ir.Value,
    t_val: ir.Value,
    beta: ir.Value,
    *,
    phi_terms: Optional[_PhiTerms],
    need_deriv: bool,
) -> _PbeCorrResult:
    """Shared PBE GGA correlation enhancement H(ec_unif, t, phi, beta) for RKS (`phi=1`) and UKS."""
    beta_ov_g = b.mul(beta, b.fc(INV_GAMMA))
    x_exp = b.mul(b.neg(ec_unif), b.fc(INV_GAMMA))
    if phi_terms is not None:
        x_exp = b.mul(x_exp, phi_terms.inv_phi3)
    e_val, _ = b.exp_f64(x_exp)
    inv_em1 = b.div(b.fc(1.0), b.sub(e_val, b.fc(1.0)))
    a_var = b.mul(beta_ov_g, inv_em1)

    t2 = b.mul(t_val, t_val)
    y = b.mul(a_var, t2)
    num_q = b.add(b.fc(1.0), y)
    den_q = b.fma(y, y, num_q)
    inv_den_q = b.div(b.fc(1.0), den_q)
    q_rat = b.mul(num_q, inv_den_q)
    arg_log = b.fma(b.mul(beta_ov_g, t2), q_rat, b.fc(1.0))
    lg_h = b.log_pos(arg_log)

    if phi_terms is None:
        ec_gga = b.fma(b.fc(GAMMA_VAR), lg_h, ec_unif)
    else:
        ec_gga = b.fma(b.mul(b.fc(GAMMA_VAR), phi_terms.phi3), lg_h, ec_unif)

    if not need_deriv:
        return _PbeCorrResult(ec_gga, None, None, None, e_val, inv_em1, a_var)

    inv_arg = b.div(b.fc(1.0), arg_log)
    b_pref = b.mul(beta, inv_arg) if phi_terms is None else b.mul(b.mul(beta, phi_terms.phi3), inv_arg)
    t_ov_d = b.mul(t_val, inv_den_q)
    one_p_2y_ov_d = b.mul(b.fma(b.fc(2.0), y, b.fc(1.0)), inv_den_q)
    dh_dt = b.mul(b.mul(b.fc(2.0), b_pref), b.mul(t_ov_d, one_p_2y_ov_d))
    y_ov_d = b.mul(y, inv_den_q)
    twop_y_ov_d = b.mul(b.add(b.fc(2.0), y), inv_den_q)
    dh_da = b.mul(b.neg(b_pref), b.mul(b.mul(t2, y_ov_d), b.mul(t2, twop_y_ov_d)))
    dh_dphi_expl = (
        None
        if phi_terms is None
        else b.mul(b.mul(b.fc(3.0 * GAMMA_VAR), phi_terms.phi2), lg_h)
    )
    return _PbeCorrResult(ec_gga, dh_dt, dh_da, dh_dphi_expl, e_val, inv_em1, a_var)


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
    inv_r: Optional[ir.Value] = None,
    need_deriv: bool = True,
) -> Tuple[ir.Value, Optional[ir.Value], Optional[ir.Value]]:
    """Shared PBE exchange energy density & derivatives for RKS (`kf_scale=1`) and UKS (`CBRT2`)."""
    inv_rs = b.div(b.fc(1.0), r_s) if inv_r is None else inv_r
    kf_s = b.mul(b.fc(C_KF * kf_scale), r_s13) if kf is None else kf
    inv_kf_s = b.div(b.fc(1.0), kf_s)
    ex_u = b.mul(b.fc(-0.75 * INV_PI), kf_s)
    s_nd = b.mul(b.mul(b.fc(0.5), inv_kf_s), inv_rs)
    s_val = b.mul(nd_s, s_nd)
    s2 = b.mul(s_val, s_val)
    den_x = b.fma(mu_ov_k, s2, b.fc(1.0))
    inv_dx = b.div(b.fc(1.0), den_x)
    fx = b.sub(b.add(b.fc(1.0), kappa), b.mul(kappa, inv_dx))
    r_ex = b.mul(r_s, ex_u)
    e0_x = b.mul(r_ex, fx)
    if not need_deriv:
        return e0_x, None, None

    s_drs = b.mul(b.mul(b.fc(-4.0 / 3.0), s_val), inv_rs)
    dfx_ds = b.mul(b.mul(b.mul(b.fc(2.0), mu), s_val), b.mul(inv_dx, inv_dx))
    er_x = b.fma(b.mul(r_ex, dfx_ds), s_drs, b.mul(b.mul(b.fc(4.0 / 3.0), ex_u), fx))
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

    with emit_func(
        f"xc_pbe_lda_{tag}_tile{TILE}", args, [t] * n_out, pattern="mem_producer_consumer"
    ) as (entry, a):
        rho_in, ndrho_in, eps_rho, kappa, beta, mu, scale_ex, scale_ec = a[:8]
        outs = a[8:]
        b = ScalarMathBuilder(ConstPool(entry))
        mu_ov_k = b.div(mu, kappa)

        def _body(*vals: ir.Value) -> List[ir.Value]:
            rho, ndrho = vals[0], vals[1]
            oe = vals[2:]
            active = b.cmpf("ogt", rho, eps_rho)
            r = b.select(active, rho, b.fc(1.0))
            nd = b.select(active, ndrho, b.fc(0.0))

            r13 = b.cbrt_pos(r)
            inv_r = b.div(b.fc(1.0), r)
            inv_r13 = b.div(b.fc(1.0), r13)

            rs_t = _compute_rs_terms(b, inv_r13, need_deriv=need_deriv)
            ec0, dec0_drs = _pw92_channel(b, rs_t, PW92_0, -1.0, need_deriv=need_deriv)

            kf = b.mul(b.fc(C_KF), r13)
            ks = b.mul(b.fc(2.0), b.sqrt(b.mul(kf, b.fc(INV_PI))))
            inv_ks = b.div(b.fc(1.0), ks)
            t_nd = b.mul(b.mul(b.fc(0.5), inv_ks), inv_r)
            t_val = b.mul(nd, t_nd)

            corr = _pbe_corr_enhancement(
                b, ec0, t_val, beta, phi_terms=None, need_deriv=need_deriv
            )
            e0_x, er_x, end_x = _pbe_exchange_channel(
                b, r, r13, nd, kappa, mu, mu_ov_k, kf=kf, inv_r=inv_r, need_deriv=need_deriv
            )

            d_e0 = b.fma(scale_ec, b.mul(r, corr.ec_gga), b.mul(scale_ex, e0_x))
            out_e0 = b.add(oe[0], b.select(active, d_e0, b.fc(0.0)))
            if not need_deriv:
                return [out_e0]

            assert dec0_drs is not None and corr.dh_dt is not None and corr.dh_da is not None
            assert er_x is not None and end_x is not None
            rs_rho = b.mul(b.mul(b.fc(-1.0 / 3.0), rs_t.rs), inv_r)
            ec0_rho = b.mul(dec0_drs, rs_rho)
            t_rho = b.mul(b.mul(b.fc(-7.0 / 6.0), t_val), inv_r)
            a_rho = b.mul(
                b.mul(b.mul(corr.a_var, b.fc(INV_GAMMA)), b.mul(corr.e_val, corr.inv_em1)),
                ec0_rho,
            )
            ec_gga_rho = b.fma(corr.dh_da, a_rho, b.fma(corr.dh_dt, t_rho, ec0_rho))
            h_ndrho = b.mul(corr.dh_dt, t_nd)
            ec_d_rho = b.fma(r, ec_gga_rho, corr.ec_gga)
            d_erho = b.fma(scale_ec, ec_d_rho, b.mul(scale_ex, er_x))
            d_endrho = b.fma(scale_ec, b.mul(r, h_ndrho), b.mul(scale_ex, end_x))
            return [
                out_e0,
                b.add(oe[1], b.select(active, d_erho, b.fc(0.0))),
                b.add(oe[2], b.select(active, d_endrho, b.fc(0.0))),
            ]

        func.ReturnOp(emit_generic_1d([rho_in, ndrho_in], outs, _body, role="mem_consumer"))


def _emit_pbe_lsd_tile(*, need_deriv: bool) -> None:
    t, na, wna = tensor_t(TILE), noalias_attr(), writable_noalias_attr()
    n_out = 6 if need_deriv else 1
    tag = "d1" if need_deriv else "d0"
    args = [(t, na)] * 5 + [f64()] * 6 + [(t, wna)] * n_out
    f_denom_inv = 1.0 / (2.0 * CBRT2 - 2.0)
    c_fpp0_inv = (9.0 / 8.0) / f_denom_inv

    with emit_func(
        f"xc_pbe_lsd_{tag}_tile{TILE}", args, [t] * n_out, pattern="mem_producer_consumer"
    ) as (entry, a):
        rhoa_in, rhob_in, ndrho_in, ndrhoa_in, ndrhob_in = a[:5]
        eps_rho, kappa, beta, mu, scale_ex, scale_ec = a[5:11]
        outs = a[11:]
        b = ScalarMathBuilder(ConstPool(entry))
        mu_ov_k = b.div(mu, kappa)

        def _body(*vals: ir.Value) -> List[ir.Value]:
            rhoa, rhob, ndrho, ndrhoa, ndrhob = vals[:5]
            oe = vals[5:]

            ra_pos = b.select(b.cmpf("ogt", rhoa, b.fc(0.0)), rhoa, b.fc(0.0))
            rb_pos = b.select(b.cmpf("ogt", rhob, b.fc(0.0)), rhob, b.fc(0.0))
            active = b.cmpf("ogt", b.add(ra_pos, rb_pos), eps_rho)

            ra_cl = b.select(b.cmpf("ogt", ra_pos, b.fc(EPS_CLAMP)), ra_pos, b.fc(EPS_CLAMP))
            rb_cl = b.select(b.cmpf("ogt", rb_pos, b.fc(EPS_CLAMP)), rb_pos, b.fc(EPS_CLAMP))
            ra = b.select(active, ra_cl, b.fc(0.5))
            rb = b.select(active, rb_cl, b.fc(0.5))
            ndt = b.select(active, ndrho, b.fc(0.0))
            nda = b.select(active, ndrhoa, b.fc(0.0))
            ndb = b.select(active, ndrhob, b.fc(0.0))

            r = b.add(ra, rb)
            inv_r = b.div(b.fc(1.0), r)
            chi = b.mul(b.sub(ra, rb), inv_r)

            r13 = b.cbrt_pos(r)
            ra13 = b.cbrt_pos(ra)
            rb13 = b.cbrt_pos(rb)
            inv_r13 = b.div(b.fc(1.0), r13)

            op_chi = b.mul(b.mul(b.fc(2.0), ra), inv_r)
            om_chi = b.mul(b.mul(b.fc(2.0), rb), inv_r)
            t71 = b.mul(b.fc(CBRT2), b.mul(ra13, inv_r13))
            t74 = b.mul(b.fc(CBRT2), b.mul(rb13, inv_r13))

            rs_t = _compute_rs_terms(b, inv_r13, need_deriv=need_deriv)
            ec0, dec0_drs = _pw92_channel(b, rs_t, PW92_0, -1.0, need_deriv=need_deriv)
            ec1, dec1_drs = _pw92_channel(b, rs_t, PW92_1, -1.0, need_deriv=need_deriv)
            alc, dalc_drs = _pw92_channel(b, rs_t, PW92_A, 1.0, need_deriv=need_deriv)

            f_spin = b.mul(
                b.sub(b.fma(t71, op_chi, b.mul(t74, om_chi)), b.fc(2.0)),
                b.fc(f_denom_inv),
            )
            chi2 = b.mul(chi, chi)
            chi4 = b.mul(chi2, chi2)
            om_chi4 = b.sub(b.fc(1.0), chi4)
            diff_ec = b.sub(ec1, ec0)
            ec_unif = b.fma(
                b.mul(diff_ec, f_spin),
                chi4,
                b.fma(b.mul(b.mul(alc, f_spin), b.fc(c_fpp0_inv)), om_chi4, ec0),
            )

            phi = b.mul(b.fc(0.5), b.fma(t71, t71, b.mul(t74, t74)))
            phi2 = b.mul(phi, phi)
            phi3 = b.mul(phi2, phi)
            inv_phi = b.div(b.fc(1.0), phi)
            inv_phi3 = b.div(b.fc(1.0), phi3)
            phi_t = _PhiTerms(phi=phi, phi2=phi2, phi3=phi3, inv_phi=inv_phi, inv_phi3=inv_phi3)

            kf = b.mul(b.fc(C_KF), r13)
            ks = b.mul(b.fc(2.0), b.sqrt(b.mul(kf, b.fc(INV_PI))))
            inv_ks = b.div(b.fc(1.0), ks)
            t_nd = b.mul(b.mul(b.fc(0.5), inv_phi), b.mul(inv_ks, inv_r))
            t_val = b.mul(ndt, t_nd)

            corr = _pbe_corr_enhancement(
                b, ec_unif, t_val, beta, phi_terms=phi_t, need_deriv=need_deriv
            )
            e0_xa, er_xa, end_xa = _pbe_exchange_channel(
                b, ra, ra13, nda, kappa, mu, mu_ov_k, kf_scale=CBRT2, need_deriv=need_deriv
            )
            e0_xb, er_xb, end_xb = _pbe_exchange_channel(
                b, rb, rb13, ndb, kappa, mu, mu_ov_k, kf_scale=CBRT2, need_deriv=need_deriv
            )

            d_e0 = b.fma(scale_ec, b.mul(r, corr.ec_gga), b.mul(scale_ex, b.add(e0_xa, e0_xb)))
            out_e0 = b.add(oe[0], b.select(active, d_e0, b.fc(0.0)))
            if not need_deriv:
                return [out_e0]

            assert dec0_drs is not None and dec1_drs is not None and dalc_drs is not None
            assert corr.dh_dt is not None and corr.dh_da is not None and corr.dh_dphi_expl is not None
            assert er_xa is not None and er_xb is not None and end_xa is not None and end_xb is not None
            inv_r2 = b.mul(inv_r, inv_r)
            dchi_dra = b.mul(b.mul(b.fc(2.0), rb), inv_r2)
            dchi_drb = b.mul(b.mul(b.fc(-2.0), ra), inv_r2)
            rs_rho = b.mul(b.mul(b.fc(-1.0 / 3.0), rs_t.rs), inv_r)

            df_dchi = b.mul(b.sub(t71, t74), b.fc((4.0 / 3.0) * f_denom_inv))
            chi3 = b.mul(chi2, chi)
            ddiff_drs = b.sub(dec1_drs, dec0_drs)
            dec_unif_drs = b.fma(
                b.mul(ddiff_drs, f_spin),
                chi4,
                b.fma(b.mul(b.mul(dalc_drs, f_spin), b.fc(c_fpp0_inv)), om_chi4, dec0_drs),
            )
            dec_unif_dchi = b.fma(
                diff_ec,
                b.fma(df_dchi, chi4, b.mul(b.fc(4.0), b.mul(f_spin, chi3))),
                b.mul(
                    b.mul(alc, b.fc(c_fpp0_inv)),
                    b.fnma(b.fc(4.0), b.mul(f_spin, chi3), b.mul(df_dchi, om_chi4)),
                ),
            )
            dec_unif_dr = b.mul(dec_unif_drs, rs_rho)
            dec_unif_dra = b.fma(dec_unif_dchi, dchi_dra, dec_unif_dr)
            dec_unif_drb = b.fma(dec_unif_dchi, dchi_drb, dec_unif_dr)

            dphi_dchi = b.mul(
                b.fc(1.0 / 3.0),
                b.sub(b.div(b.fc(1.0), t71), b.div(b.fc(1.0), t74)),
            )
            dphi_dra = b.mul(dphi_dchi, dchi_dra)
            dphi_drb = b.mul(dphi_dchi, dchi_drb)

            t_dr = b.mul(b.mul(b.fc(-7.0 / 6.0), t_val), inv_r)
            dt_dphi = b.neg(b.mul(t_val, inv_phi))
            t_dra = b.fma(dt_dphi, dphi_dra, t_dr)
            t_drb = b.fma(dt_dphi, dphi_drb, t_dr)

            da_dx = b.mul(b.neg(corr.a_var), b.mul(corr.e_val, corr.inv_em1))
            scale_x = b.mul(b.fc(-INV_GAMMA), inv_phi3)
            three_ec_inv_phi = b.mul(b.mul(b.fc(3.0), ec_unif), inv_phi)
            a_dra = b.mul(da_dx, b.mul(scale_x, b.fnma(three_ec_inv_phi, dphi_dra, dec_unif_dra)))
            a_drb = b.mul(da_dx, b.mul(scale_x, b.fnma(three_ec_inv_phi, dphi_drb, dec_unif_drb)))

            ec_gga_dra = b.fma(
                corr.dh_da,
                a_dra,
                b.fma(corr.dh_dt, t_dra, b.fma(corr.dh_dphi_expl, dphi_dra, dec_unif_dra)),
            )
            ec_gga_drb = b.fma(
                corr.dh_da,
                a_drb,
                b.fma(corr.dh_dt, t_drb, b.fma(corr.dh_dphi_expl, dphi_drb, dec_unif_drb)),
            )
            h_ndrho = b.mul(corr.dh_dt, t_nd)

            d_era = b.fma(scale_ec, b.fma(r, ec_gga_dra, corr.ec_gga), b.mul(scale_ex, er_xa))
            d_erb = b.fma(scale_ec, b.fma(r, ec_gga_drb, corr.ec_gga), b.mul(scale_ex, er_xb))
            d_endr = b.mul(scale_ec, b.mul(r, h_ndrho))
            d_endra = b.mul(scale_ex, end_xa)
            d_endrb = b.mul(scale_ex, end_xb)
            return [
                out_e0,
                b.add(oe[1], b.select(active, d_era, b.fc(0.0))),
                b.add(oe[2], b.select(active, d_erb, b.fc(0.0))),
                b.add(oe[3], b.select(active, d_endr, b.fc(0.0))),
                b.add(oe[4], b.select(active, d_endra, b.fc(0.0))),
                b.add(oe[5], b.select(active, d_endrb, b.fc(0.0))),
            ]

        func.ReturnOp(
            emit_generic_1d(
                [rhoa_in, rhob_in, ndrho_in, ndrhoa_in, ndrhob_in], outs, _body, role="mem_consumer"
            )
        )


def build_xc_pbe_kernels() -> None:
    _emit_pbe_lda_tile(need_deriv=True)
    _emit_pbe_lda_tile(need_deriv=False)
    _emit_pbe_lsd_tile(need_deriv=True)
    _emit_pbe_lsd_tile(need_deriv=False)


BUILDERS: Dict[str, Callable[[], None]] = {"xc_pbe_kernels": build_xc_pbe_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K built-in PBE XC MLIR payloads", BUILDERS)
