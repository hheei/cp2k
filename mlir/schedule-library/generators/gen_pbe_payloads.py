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
from mlir.dialects import func, tensor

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
from schedules import TARGETS, TargetSpec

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
    d_ecgga_decu: Optional[ir.Value]
    d_ecgga_dphi: Optional[ir.Value]
    dh_dt: Optional[ir.Value]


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
    u_pw = b.mul(b.fc(0.5 / a_i), inv_gp)
    lg = b.log1p_f64(u_pw)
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
    arg = b.add(b.fc(1.0), u_pw)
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

                rs_t = _compute_rs_terms(b, inv_r13, need_deriv=False)
                ec0, _ = _pw92_channel(b, rs_t, PW92_0, -1.0, need_deriv=False)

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

            rs_t = _compute_rs_terms(b, inv_r13, need_deriv=True)
            ec0, dec0_drs = _pw92_channel(b, rs_t, PW92_0, -1.0, need_deriv=True)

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
    f_denom_inv = 1.0 / (2.0 * CBRT2 - 2.0)
    c_fpp0_inv = (9.0 / 8.0) / f_denom_inv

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
            r = b.add(ra, rb)
            r13 = b.cbrt_pos(r)
            inv_r13 = b.div(b.fc(1.0), r13)
            rs_t = _compute_rs_terms(b, inv_r13, need_deriv=need_deriv)
            ec0, dec0_drs = _pw92_channel(b, rs_t, PW92_0, -1.0, need_deriv=need_deriv)
            ec1, dec1_drs = _pw92_channel(b, rs_t, PW92_1, -1.0, need_deriv=need_deriv)
            alc, dalc_drs = _pw92_channel(b, rs_t, PW92_A, 1.0, need_deriv=need_deriv)
            if not need_deriv:
                return [r13, ec0, ec1, alc]
            assert dec0_drs is not None and dec1_drs is not None and dalc_drs is not None
            return [r13, ec0, dec0_drs, ec1, dec1_drs, alc, dalc_drs]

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
            r = b.add(ra, rb)
            inv_r = b.div(one, r)
            inv_r13 = b.div(one, r13)
            chi = b.mul(b.sub(ra, rb), inv_r)
            ra13 = b.cbrt_pos(ra)
            rb13 = b.cbrt_pos(rb)

            op_chi = b.mul(b.mul(b.fc(2.0), ra), inv_r)
            om_chi = b.mul(b.mul(b.fc(2.0), rb), inv_r)
            t71 = b.mul(b.fc(CBRT2), b.mul(ra13, inv_r13))
            t74 = b.mul(b.fc(CBRT2), b.mul(rb13, inv_r13))

            a2 = b.mul(t71, t71)
            b2 = b.mul(t74, t74)
            ab = b.mul(t71, t74)
            d1 = b.add(b.add(a2, ab), b2)
            d2 = b.mul(b.add(b.add(a2, t71), one), b.add(b.add(b2, t74), one))
            d12 = b.mul(d1, d2)
            if need_deriv:
                three_ab = b.mul(b.fc(3.0), ab)
                inv_all = b.div(one, b.mul(d12, three_ab))
                inv_d1d2 = b.mul(three_ab, inv_all)
                inv_3ab = b.mul(d12, inv_all)
            else:
                inv_d1d2 = b.div(one, d12)
                inv_3ab = None
            chi2 = b.mul(chi, chi)
            chi4 = b.mul(chi2, chi2)
            f_mid = b.fma(ab, b.add(b.add(ab, b.add(t71, t74)), one), b.add(a2, b2))
            f_spin = b.mul(b.mul(b.fc(2.0 * f_denom_inv), chi2), b.mul(f_mid, inv_d1d2))
            om_chi4 = b.mul(b.mul(op_chi, om_chi), b.add(one, chi2))
            diff_ec = b.sub(ec1, ec0)
            ec_unif = b.fma(
                b.mul(diff_ec, f_spin),
                chi4,
                b.fma(b.mul(b.mul(alc, f_spin), b.fc(c_fpp0_inv)), om_chi4, ec0),
            )

            phi = b.mul(b.fc(0.5), b.add(a2, b2))
            phi2 = b.mul(phi, phi)
            phi3 = b.mul(phi2, phi)
            inv_phi = b.div(one, phi)
            inv_phi3 = b.mul(b.mul(inv_phi, inv_phi), inv_phi)
            phi_t = _PhiTerms(phi=phi, phi2=phi2, phi3=phi3, inv_phi=inv_phi, inv_phi3=inv_phi3)

            kf = b.mul(b.fc(C_KF), r13)
            ks = b.mul(b.fc(2.0), b.sqrt(b.mul(kf, b.fc(INV_PI))))
            inv_ks = b.div(one, ks)
            t_nd = b.mul(b.mul(b.fc(0.5), inv_phi), b.mul(inv_ks, inv_r))
            t_val = b.mul(ndt, t_nd)

            corr = _pbe_corr_enhancement(
                b, ec_unif, t_val, beta, phi_terms=phi_t, need_deriv=need_deriv
            )
            out_e0 = b.add(oe[0], b.select(active, b.mul(scale_ec, b.mul(r, corr.ec_gga)), b.fc(0.0)))
            if not need_deriv:
                return [out_e0, ra13, rb13]

            assert dec0_drs is not None and dec1_drs is not None and dalc_drs is not None
            assert (
                corr.d_ecgga_decu is not None
                and corr.d_ecgga_dphi is not None
                and corr.dh_dt is not None
            )
            rs = b.mul(b.fc(C_RS), inv_r13)
            inv_r2 = b.mul(inv_r, inv_r)
            dchi_dra = b.mul(b.mul(b.fc(2.0), rb), inv_r2)
            dchi_drb = b.mul(b.mul(b.fc(-2.0), ra), inv_r2)
            rs_rho = b.mul(b.mul(b.fc(-1.0 / 3.0), rs), inv_r)

            d_ab = b.mul(b.mul(b.fc(2.0), chi), b.mul(d2, inv_d1d2))
            df_dchi = b.mul(d_ab, b.fc((4.0 / 3.0) * f_denom_inv))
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

            assert inv_3ab is not None
            dphi_dchi = b.mul(b.neg(d_ab), inv_3ab)
            dphi_dra = b.mul(dphi_dchi, dchi_dra)
            dphi_drb = b.mul(dphi_dchi, dchi_drb)

            t_dr = b.mul(b.mul(b.fc(-7.0 / 6.0), t_val), inv_r)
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
                b.add(oe[1], b.select(active, b.mul(scale_ec, b.fma(r, ec_gga_dra, corr.ec_gga)), b.fc(0.0))),
                b.add(oe[2], b.select(active, b.mul(scale_ec, b.fma(r, ec_gga_drb, corr.ec_gga)), b.fc(0.0))),
                b.add(oe[3], b.select(active, b.mul(scale_ec, b.mul(r, h_ndrho)), b.fc(0.0))),
                ra13,
                rb13,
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


def build_xc_pbe_kernels(target: TargetSpec = TARGETS["x86_avx512"]) -> None:
    is_gpu = target.kind == "gpu"
    _emit_pbe_lda_tile(need_deriv=True)
    _emit_pbe_lda_tile(need_deriv=False)
    _emit_pbe_lsd_tile(need_deriv=True, is_gpu=is_gpu)
    _emit_pbe_lsd_tile(need_deriv=False, is_gpu=is_gpu)


BUILDERS: Dict[str, Callable[[], None]] = {"xc_pbe_kernels": build_xc_pbe_kernels}

if __name__ == "__main__":
    run_generator_cli("Generate structured CP2K built-in PBE XC MLIR payloads", BUILDERS)
