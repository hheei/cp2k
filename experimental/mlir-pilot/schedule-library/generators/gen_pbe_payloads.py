#!/usr/bin/env python3
"""Parametric MLIR payload generator for CP2K built-in PBE XC (RKS + UKS, Region 7).

Generates `xc_pbe_kernels.mlir` providing zero-libm, target-agnostic FP64 MLIR kernels
for CP2K's built-in Perdew-Burke-Ernzerhof (PBE, revPBE, PBEsol) functional (`src/xc/xc_pbe.F`):
  - `xc_pbe_lda_d1_tile64`: Spin-unpolarized (RKS) PBE energy + 1st derivatives
    (`grad_deriv in {0, 1, -1}`), collapsing 6 scalar libm calls + 30+ divisions +
    dead 2nd-derivative work in CP2K's Maple-generated `pbe_lda_calc` into 1 `cbrt_pos`,
    2 `log_pos`, 1 `exp_f64`, 2 `math.sqrt`, and algebraically simplified derivatives.
  - `xc_pbe_lsd_d1_tile64`: Spin-polarized (UKS) PBE energy + 1st derivatives
    (`grad_deriv in {0, 1, -1}`), collapsing 10+ scalar libm calls into 3 `cbrt_pos`,
    4 `log_pos`, 1 `exp_f64`, 2 `math.sqrt`, with cancellation-free spin-scaling.

Reuses `mlir_math_ops.ScalarMathBuilder` and compiles through the unmodified Schedule Library
(`cpu_memory_bound` on x86_avx512/x86_avx2/arm_sve and `gpu_fused_compute` on nvidia_gpu sm_80)
with ZERO `memref.alloc`, ZERO libm calls, and ZERO target-specific code.
"""
from __future__ import annotations

import math

from mlir_gen_common import TILE, maps, run_generator_cli, types
from mlir_math_ops import ScalarMathBuilder

PI = 3.141592653589793238462643383279502884197
INV_PI = 1.0 / PI
GAMMA_VAR = (1.0 - math.log(2.0)) / (PI * PI)
INV_GAMMA = 1.0 / GAMMA_VAR
C_RS = (3.0 / (4.0 * PI)) ** (1.0 / 3.0)
C_KF = (3.0 * PI * PI) ** (1.0 / 3.0)
CBRT2 = 2.0 ** (1.0 / 3.0)
EPS_CLAMP = 2.2204460492503131e-16 * 1.0e4  # Fortran EPSILON(0.0_dp) * 1.e4_dp

# Perdew-Wang 92 LDA correlation parameters matching src/xc/xc_pbe.F
PW92_0 = (0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294)   # unpolarized ec0
PW92_1 = (0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517)  # polarized ec1
PW92_A = (0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671)  # spin stiffness alpha_c


def _pw92_channel(
    b: ScalarMathBuilder,
    rs: str,
    rs_half: str,
    inv_rsh: str,
    rs_32: str,
    rs_sq: str,
    params: tuple[float, float, float, float, float, float],
    sign: float,
) -> tuple[str, str]:
    """Compute PW92 g(rs) = sign * 2*A*(1 + a1*rs)*ln(1 + 1/(2*A*Q(rs))) and dg/drs."""
    a_i, a1_i, b1_i, b2_i, b3_i, b4_i = params
    gp = b.fma(
        b.fc(b4_i),
        rs_sq,
        b.fma(b.fc(b3_i), rs_32, b.fma(b.fc(b2_i), rs, b.mul(b.fc(b1_i), rs_half))),
    )
    inv_gp = b.div(b.fc(1.0), gp)
    arg = b.fma(b.fc(0.5 / a_i), inv_gp, b.fc(1.0))
    lg = b.log_pos(arg)
    t_lin = b.fma(b.fc(a1_i), rs, b.fc(1.0))
    val = b.mul(b.mul(b.fc(sign * 2.0 * a_i), t_lin), lg)

    dgp = b.fma(
        b.fc(2.0 * b4_i),
        rs,
        b.fma(b.fc(1.5 * b3_i), rs_half, b.fma(b.fc(0.5 * b1_i), inv_rsh, b.fc(b2_i))),
    )
    inv_gp2 = b.mul(inv_gp, inv_gp)
    term_q = b.div(b.mul(b.mul(t_lin, inv_gp2), dgp), arg)
    term_l = b.mul(b.fc(2.0 * a_i * a1_i), lg)
    dval_drs = b.sub(term_l, term_q) if sign > 0.0 else b.sub(term_q, term_l)
    return val, dval_drs


def _emit_pbe_lda_d1_tile() -> str:
    b = ScalarMathBuilder()

    # Guard inactive lanes with r=1.0 so transcendentals never see <= 0
    active = b.cmpf("ogt", "%rho", "%eps_rho")
    r = b.select(active, "%rho", b.fc(1.0))
    nd = b.select(active, "%ndrho", b.fc(0.0))

    r13 = b.cbrt_pos(r)
    inv_r = b.div(b.fc(1.0), r)
    inv_r13 = b.div(b.fc(1.0), r13)

    # rs and PW92 unpolarized correlation
    rs = b.mul(b.fc(C_RS), inv_r13)
    rs_rho = b.mul(b.mul(b.fc(-1.0 / 3.0), rs), inv_r)
    rs_half = b.sqrt(rs)
    inv_rsh = b.div(b.fc(1.0), rs_half)
    rs_32 = b.mul(rs_half, rs)
    rs_sq = b.mul(rs, rs)

    ec0, dec0_drs = _pw92_channel(b, rs, rs_half, inv_rsh, rs_32, rs_sq, PW92_0, -1.0)
    ec0_rho = b.mul(dec0_drs, rs_rho)

    # k_f, k_s, reduced correlation gradient t
    kf = b.mul(b.fc(C_KF), r13)
    inv_kf = b.div(b.fc(1.0), kf)
    ks = b.mul(b.fc(2.0), b.sqrt(b.mul(kf, b.fc(INV_PI))))
    inv_ks = b.div(b.fc(1.0), ks)
    t_nd = b.mul(b.mul(b.fc(0.5), inv_ks), inv_r)
    t_val = b.mul(nd, t_nd)
    t_rho = b.mul(b.mul(b.fc(-7.0 / 6.0), t_val), inv_r)

    # PBE correlation enhancement H
    beta_ov_g = b.mul("%beta", b.fc(INV_GAMMA))
    x_exp = b.mul(b.neg(ec0), b.fc(INV_GAMMA))
    e_val, _ = b.exp_f64(x_exp)
    em1 = b.sub(e_val, b.fc(1.0))
    inv_em1 = b.div(b.fc(1.0), em1)
    a_var = b.mul(beta_ov_g, inv_em1)
    a_rho = b.mul(
        b.mul(b.mul(a_var, b.fc(INV_GAMMA)), b.mul(e_val, inv_em1)),
        ec0_rho,
    )

    t2 = b.mul(t_val, t_val)
    y = b.mul(a_var, t2)
    num_q = b.add(b.fc(1.0), y)
    den_q = b.fma(y, y, num_q)
    inv_den_q = b.div(b.fc(1.0), den_q)
    q_rat = b.mul(num_q, inv_den_q)
    t94 = b.fma(b.mul(beta_ov_g, t2), q_rat, b.fc(1.0))
    t95 = b.log_pos(t94)
    ec_gga = b.fma(b.fc(GAMMA_VAR), t95, ec0)

    inv_t94 = b.div(b.fc(1.0), t94)
    beta_inv_t94 = b.mul("%beta", inv_t94)
    t_ov_d = b.mul(t_val, inv_den_q)
    one_p_2y_ov_d = b.mul(b.fma(b.fc(2.0), y, b.fc(1.0)), inv_den_q)
    dh_dt = b.mul(b.mul(b.fc(2.0), beta_inv_t94), b.mul(t_ov_d, one_p_2y_ov_d))
    y_ov_d = b.mul(y, inv_den_q)
    twop_y_ov_d = b.mul(b.add(b.fc(2.0), y), inv_den_q)
    dh_da = b.mul(b.neg(beta_inv_t94), b.mul(b.mul(t2, y_ov_d), b.mul(t2, twop_y_ov_d)))
    ec_gga_rho = b.fma(dh_da, a_rho, b.fma(dh_dt, t_rho, ec0_rho))
    h_ndrho = b.mul(dh_dt, t_nd)

    # PBE exchange
    ex_unif = b.mul(b.fc(-0.75 * INV_PI), kf)
    s_nd = b.mul(b.mul(b.fc(0.5), inv_kf), inv_r)
    s_val = b.mul(nd, s_nd)
    s_rho = b.mul(b.mul(b.fc(-4.0 / 3.0), s_val), inv_r)
    s2 = b.mul(s_val, s_val)
    mu_ov_k = b.div("%mu", "%kappa")
    t105 = b.fma(mu_ov_k, s2, b.fc(1.0))
    inv_t105 = b.div(b.fc(1.0), t105)
    fx = b.sub(b.add(b.fc(1.0), "%kappa"), b.mul("%kappa", inv_t105))
    dfx_ds = b.mul(b.mul(b.mul(b.fc(2.0), "%mu"), s_val), b.mul(inv_t105, inv_t105))

    r_ex = b.mul(r, ex_unif)
    d_e0 = b.fma("%scale_ec", b.mul(r, ec_gga), b.mul("%scale_ex", b.mul(r_ex, fx)))
    ex_d_rho = b.fma(
        b.mul(r_ex, dfx_ds),
        s_rho,
        b.mul(b.mul(b.fc(4.0 / 3.0), ex_unif), fx),
    )
    ec_d_rho = b.fma(r, ec_gga_rho, ec_gga)
    d_erho = b.fma("%scale_ec", ec_d_rho, b.mul("%scale_ex", ex_d_rho))
    d_endrho = b.fma(
        "%scale_ec",
        b.mul(r, h_ndrho),
        b.mul("%scale_ex", b.mul(b.mul(r_ex, dfx_ds), s_nd)),
    )

    out_e0 = b.add("%oe0", b.select(active, d_e0, b.fc(0.0)))
    out_erho = b.add("%oer", b.select(active, d_erho, b.fc(0.0)))
    out_endrho = b.add("%oend", b.select(active, d_endrho, b.fc(0.0)))

    t = f"tensor<{TILE}xf64>"
    hdr = "\n".join(b.header)
    body = "\n".join(b.lines)
    return f"""  func.func @xc_pbe_lda_d1_tile64(
      %rho_in: {t} {{llvm.noalias}},
      %ndrho_in: {t} {{llvm.noalias}},
      %eps_rho: f64, %kappa: f64, %beta: f64, %mu: f64,
      %scale_ex: f64, %scale_ec: f64,
      %e0_io: {t} {{bufferization.writable = true, llvm.noalias}},
      %erho_io: {t} {{bufferization.writable = true, llvm.noalias}},
      %endrho_io: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> ({t}, {t}, {t}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
{hdr}
    %r0, %r1, %r2 = linalg.generic {{
      indexing_maps = [{maps(5)}],
      iterator_types = ["parallel"]
    }} ins(%rho_in, %ndrho_in : {t}, {t})
      outs(%e0_io, %erho_io, %endrho_io : {t}, {t}, {t})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%rho: f64, %ndrho: f64, %oe0: f64, %oer: f64, %oend: f64):
{body}
      linalg.yield {out_e0}, {out_erho}, {out_endrho} : f64, f64, f64
    }} -> ({t}, {t}, {t})
    return %r0, %r1, %r2 : {t}, {t}, {t}
  }}
"""


def _emit_pbe_lsd_d1_tile() -> str:
    b = ScalarMathBuilder()
    f_denom_inv = 1.0 / (2.0 * CBRT2 - 2.0)
    c_fpp0_inv = (9.0 / 8.0) / f_denom_inv

    ra_pos = b.select(b.cmpf("ogt", "%rhoa", b.fc(0.0)), "%rhoa", b.fc(0.0))
    rb_pos = b.select(b.cmpf("ogt", "%rhob", b.fc(0.0)), "%rhob", b.fc(0.0))
    r_raw = b.add(ra_pos, rb_pos)
    active = b.cmpf("ogt", r_raw, "%eps_rho")

    ra_cl = b.select(b.cmpf("ogt", ra_pos, b.fc(EPS_CLAMP)), ra_pos, b.fc(EPS_CLAMP))
    rb_cl = b.select(b.cmpf("ogt", rb_pos, b.fc(EPS_CLAMP)), rb_pos, b.fc(EPS_CLAMP))
    ra = b.select(active, ra_cl, b.fc(0.5))
    rb = b.select(active, rb_cl, b.fc(0.5))
    ndt = b.select(active, "%ndrho", b.fc(0.0))
    nda = b.select(active, "%ndrhoa", b.fc(0.0))
    ndb = b.select(active, "%ndrhob", b.fc(0.0))

    r = b.add(ra, rb)
    inv_r = b.div(b.fc(1.0), r)
    inv_r2 = b.mul(inv_r, inv_r)
    chi = b.mul(b.sub(ra, rb), inv_r)
    dchi_dra = b.mul(b.mul(b.fc(2.0), rb), inv_r2)
    dchi_drb = b.mul(b.mul(b.fc(-2.0), ra), inv_r2)

    # Only 3 cube roots for rs, (1+-chi)^(1/3), kf, kf_a, kf_b
    r13 = b.cbrt_pos(r)
    ra13 = b.cbrt_pos(ra)
    rb13 = b.cbrt_pos(rb)
    inv_r13 = b.div(b.fc(1.0), r13)

    op_chi = b.mul(b.mul(b.fc(2.0), ra), inv_r)
    om_chi = b.mul(b.mul(b.fc(2.0), rb), inv_r)
    t71 = b.mul(b.fc(CBRT2), b.mul(ra13, inv_r13))
    t74 = b.mul(b.fc(CBRT2), b.mul(rb13, inv_r13))

    # PW92 spin-interpolated uniform correlation
    rs = b.mul(b.fc(C_RS), inv_r13)
    rs_rho = b.mul(b.mul(b.fc(-1.0 / 3.0), rs), inv_r)
    rs_half = b.sqrt(rs)
    inv_rsh = b.div(b.fc(1.0), rs_half)
    rs_32 = b.mul(rs_half, rs)
    rs_sq = b.mul(rs, rs)

    ec0, dec0_drs = _pw92_channel(b, rs, rs_half, inv_rsh, rs_32, rs_sq, PW92_0, -1.0)
    ec1, dec1_drs = _pw92_channel(b, rs, rs_half, inv_rsh, rs_32, rs_sq, PW92_1, -1.0)
    alc, dalc_drs = _pw92_channel(b, rs, rs_half, inv_rsh, rs_32, rs_sq, PW92_A, 1.0)

    f_spin = b.mul(
        b.sub(b.fma(t71, op_chi, b.mul(t74, om_chi)), b.fc(2.0)),
        b.fc(f_denom_inv),
    )
    df_dchi = b.mul(b.sub(t71, t74), b.fc((4.0 / 3.0) * f_denom_inv))
    chi2 = b.mul(chi, chi)
    chi3 = b.mul(chi2, chi)
    chi4 = b.mul(chi2, chi2)
    om_chi4 = b.sub(b.fc(1.0), chi4)
    diff_ec = b.sub(ec1, ec0)
    ddiff_drs = b.sub(dec1_drs, dec0_drs)

    ec_unif = b.fma(
        b.mul(diff_ec, f_spin),
        chi4,
        b.fma(b.mul(b.mul(alc, f_spin), b.fc(c_fpp0_inv)), om_chi4, ec0),
    )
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

    # phi, k_s, reduced correlation gradient t
    phi = b.mul(b.fc(0.5), b.fma(t71, t71, b.mul(t74, t74)))
    dphi_dchi = b.mul(
        b.fc(1.0 / 3.0),
        b.sub(b.div(b.fc(1.0), t71), b.div(b.fc(1.0), t74)),
    )
    dphi_dra = b.mul(dphi_dchi, dchi_dra)
    dphi_drb = b.mul(dphi_dchi, dchi_drb)

    phi2 = b.mul(phi, phi)
    phi3 = b.mul(phi2, phi)
    inv_phi = b.div(b.fc(1.0), phi)
    inv_phi3 = b.div(b.fc(1.0), phi3)

    kf = b.mul(b.fc(C_KF), r13)
    ks = b.mul(b.fc(2.0), b.sqrt(b.mul(kf, b.fc(INV_PI))))
    inv_ks = b.div(b.fc(1.0), ks)
    t_nd = b.mul(b.mul(b.fc(0.5), inv_phi), b.mul(inv_ks, inv_r))
    t_val = b.mul(ndt, t_nd)
    t_dr = b.mul(b.mul(b.fc(-7.0 / 6.0), t_val), inv_r)
    dt_dphi = b.neg(b.mul(t_val, inv_phi))
    t_dra = b.fma(dt_dphi, dphi_dra, t_dr)
    t_drb = b.fma(dt_dphi, dphi_drb, t_dr)

    # Spin-polarized PBE correlation enhancement H
    beta_ov_g = b.mul("%beta", b.fc(INV_GAMMA))
    x_exp = b.mul(b.mul(b.neg(ec_unif), b.fc(INV_GAMMA)), inv_phi3)
    e_val, _ = b.exp_f64(x_exp)
    em1 = b.sub(e_val, b.fc(1.0))
    inv_em1 = b.div(b.fc(1.0), em1)
    a_var = b.mul(beta_ov_g, inv_em1)
    da_dx = b.mul(b.neg(a_var), b.mul(e_val, inv_em1))
    scale_x = b.mul(b.fc(-INV_GAMMA), inv_phi3)
    three_ec_inv_phi = b.mul(b.mul(b.fc(3.0), ec_unif), inv_phi)
    a_dra = b.mul(da_dx, b.mul(scale_x, b.fnma(three_ec_inv_phi, dphi_dra, dec_unif_dra)))
    a_drb = b.mul(da_dx, b.mul(scale_x, b.fnma(three_ec_inv_phi, dphi_drb, dec_unif_drb)))

    t2 = b.mul(t_val, t_val)
    y = b.mul(a_var, t2)
    num_q = b.add(b.fc(1.0), y)
    den_q = b.fma(y, y, num_q)
    inv_den_q = b.div(b.fc(1.0), den_q)
    q_rat = b.mul(num_q, inv_den_q)
    t122 = b.fma(b.mul(beta_ov_g, t2), q_rat, b.fc(1.0))
    t123 = b.log_pos(t122)
    g_phi3 = b.mul(b.fc(GAMMA_VAR), phi3)
    ec_gga = b.fma(g_phi3, t123, ec_unif)

    inv_t122 = b.div(b.fc(1.0), t122)
    b_phi3_inv_t122 = b.mul(b.mul("%beta", phi3), inv_t122)
    t_ov_d = b.mul(t_val, inv_den_q)
    one_p_2y_ov_d = b.mul(b.fma(b.fc(2.0), y, b.fc(1.0)), inv_den_q)
    dh_dt = b.mul(b.mul(b.fc(2.0), b_phi3_inv_t122), b.mul(t_ov_d, one_p_2y_ov_d))
    y_ov_d = b.mul(y, inv_den_q)
    twop_y_ov_d = b.mul(b.add(b.fc(2.0), y), inv_den_q)
    dh_da = b.mul(b.neg(b_phi3_inv_t122), b.mul(b.mul(t2, y_ov_d), b.mul(t2, twop_y_ov_d)))
    dh_dphi_expl = b.mul(b.mul(b.fc(3.0 * GAMMA_VAR), phi2), t123)

    ec_gga_dra = b.fma(
        dh_da, a_dra, b.fma(dh_dt, t_dra, b.fma(dh_dphi_expl, dphi_dra, dec_unif_dra))
    )
    ec_gga_drb = b.fma(
        dh_da, a_drb, b.fma(dh_dt, t_drb, b.fma(dh_dphi_expl, dphi_drb, dec_unif_drb))
    )
    h_ndrho = b.mul(dh_dt, t_nd)

    # Spin-scaled PBE exchange for alpha and beta channels
    mu_ov_k = b.div("%mu", "%kappa")

    def x_channel(rs_v: str, rs13_v: str, nd_v: str) -> tuple[str, str, str]:
        inv_rs = b.div(b.fc(1.0), rs_v)
        kf_s = b.mul(b.fc(C_KF * CBRT2), rs13_v)
        inv_kf_s = b.div(b.fc(1.0), kf_s)
        ex_u = b.mul(b.fc(-0.75 * INV_PI), kf_s)
        s_nd_s = b.mul(b.mul(b.fc(0.5), inv_kf_s), inv_rs)
        s_v = b.mul(nd_v, s_nd_s)
        s_drs = b.mul(b.mul(b.fc(-4.0 / 3.0), s_v), inv_rs)
        s2_v = b.mul(s_v, s_v)
        den_x = b.fma(mu_ov_k, s2_v, b.fc(1.0))
        inv_dx = b.div(b.fc(1.0), den_x)
        fx_s = b.sub(b.add(b.fc(1.0), "%kappa"), b.mul("%kappa", inv_dx))
        dfx_ds = b.mul(b.mul(b.mul(b.fc(2.0), "%mu"), s_v), b.mul(inv_dx, inv_dx))
        r_ex_s = b.mul(rs_v, ex_u)
        e0_x = b.mul(r_ex_s, fx_s)
        er_x = b.fma(b.mul(r_ex_s, dfx_ds), s_drs, b.mul(b.mul(b.fc(4.0 / 3.0), ex_u), fx_s))
        end_x = b.mul(b.mul(r_ex_s, dfx_ds), s_nd_s)
        return e0_x, er_x, end_x

    e0_xa, er_xa, end_xa = x_channel(ra, ra13, nda)
    e0_xb, er_xb, end_xb = x_channel(rb, rb13, ndb)

    d_e0 = b.fma("%scale_ec", b.mul(r, ec_gga), b.mul("%scale_ex", b.add(e0_xa, e0_xb)))
    d_era = b.fma("%scale_ec", b.fma(r, ec_gga_dra, ec_gga), b.mul("%scale_ex", er_xa))
    d_erb = b.fma("%scale_ec", b.fma(r, ec_gga_drb, ec_gga), b.mul("%scale_ex", er_xb))
    d_endr = b.mul("%scale_ec", b.mul(r, h_ndrho))
    d_endra = b.mul("%scale_ex", end_xa)
    d_endrb = b.mul("%scale_ex", end_xb)

    out_e0 = b.add("%oe0", b.select(active, d_e0, b.fc(0.0)))
    out_era = b.add("%oera", b.select(active, d_era, b.fc(0.0)))
    out_erb = b.add("%oerb", b.select(active, d_erb, b.fc(0.0)))
    out_endr = b.add("%oendr", b.select(active, d_endr, b.fc(0.0)))
    out_endra = b.add("%oendra", b.select(active, d_endra, b.fc(0.0)))
    out_endrb = b.add("%oendrb", b.select(active, d_endrb, b.fc(0.0)))

    t = f"tensor<{TILE}xf64>"
    hdr = "\n".join(b.header)
    body = "\n".join(b.lines)
    return f"""  func.func @xc_pbe_lsd_d1_tile64(
      %rhoa_in: {t} {{llvm.noalias}},
      %rhob_in: {t} {{llvm.noalias}},
      %ndrho_in: {t} {{llvm.noalias}},
      %ndrhoa_in: {t} {{llvm.noalias}},
      %ndrhob_in: {t} {{llvm.noalias}},
      %eps_rho: f64, %kappa: f64, %beta: f64, %mu: f64,
      %scale_ex: f64, %scale_ec: f64,
      %e0_io: {t} {{bufferization.writable = true, llvm.noalias}},
      %era_io: {t} {{bufferization.writable = true, llvm.noalias}},
      %erb_io: {t} {{bufferization.writable = true, llvm.noalias}},
      %endr_io: {t} {{bufferization.writable = true, llvm.noalias}},
      %endra_io: {t} {{bufferization.writable = true, llvm.noalias}},
      %endrb_io: {t} {{bufferization.writable = true, llvm.noalias}}
  ) -> ({types(6, t)}) attributes {{pilot.pattern = "mem_producer_consumer"}} {{
{hdr}
    %r0, %r1, %r2, %r3, %r4, %r5 = linalg.generic {{
      indexing_maps = [{maps(11)}],
      iterator_types = ["parallel"]
    }} ins(%rhoa_in, %rhob_in, %ndrho_in, %ndrhoa_in, %ndrhob_in : {types(5, t)})
      outs(%e0_io, %era_io, %erb_io, %endr_io, %endra_io, %endrb_io : {types(6, t)})
      attrs = {{pilot.role = "mem_consumer"}} {{
    ^bb0(%rhoa: f64, %rhob: f64, %ndrho: f64, %ndrhoa: f64, %ndrhob: f64,
         %oe0: f64, %oera: f64, %oerb: f64, %oendr: f64, %oendra: f64, %oendrb: f64):
{body}
      linalg.yield {out_e0}, {out_era}, {out_erb}, {out_endr}, {out_endra}, {out_endrb} : {types(6, "f64")}
    }} -> ({types(6, t)})
    return %r0, %r1, %r2, %r3, %r4, %r5 : {types(6, t)}
  }}
"""


def gen_xc_pbe_kernels() -> str:
    return (
        "// Generated by gen_pbe_payloads.py — Target-Agnostic MLIR Built-in PBE XC Kernels\n"
        "#map_1d = affine_map<(d0) -> (d0)>\n"
        "module {\n"
        + _emit_pbe_lda_d1_tile()
        + "\n"
        + _emit_pbe_lsd_d1_tile()
        + "}\n"
    )


GENERATORS = {
    "xc_pbe_kernels": gen_xc_pbe_kernels,
}


if __name__ == "__main__":
    run_generator_cli("Generate parametric CP2K built-in PBE XC MLIR payloads", GENERATORS)
