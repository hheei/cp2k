/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Built-in PBE / revPBE / PBEsol XC Kernels (RKS + UKS, d0/d1)   */
/*  Matches mlir/schedule-library/generators/gen_pbe_payloads.py to <1e-15.   */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_XC_PBE_KERNELS_HPP
#define CP2K_XC_PBE_KERNELS_HPP

#include "../common/cp2k_simd_math.hpp"
#include "xc_libxc_fast.hpp"

#include <cmath>
#include <cstdint>

namespace cp2k::xc {

namespace detail {

using cp2k::math::cbrt_pos;
using cp2k::math::exp_expm1_f64;
using cp2k::math::ExpExpm1;
using cp2k::math::log1p_f64;
using cp2k::math::select_bits;
using cp2k::math::zero_if_nonfinite;

inline constexpr double kInvPi = 3.18309886183790691e-01;
inline constexpr double kGammaVar = 3.10906908696549009e-02;
inline constexpr double kInvGamma = 3.21639684429148147e+01;
inline constexpr double kCkf = 3.09366772628013553e+00;
inline constexpr double kEpsClamp = 2.2204460492503131e-16 * 1.0e4;

struct PbeCorrResult {
  double ec_gga;
  double d_ecgga_decu;
  double d_ecgga_dphi;
  double dh_dt;
};

template <bool SpinPol, bool CalcDeriv>
[[gnu::always_inline]] inline PbeCorrResult pbe_corr_enhancement(
    double ec_unif, double t_val, double beta, double phi, double phi2,
    double phi3, double inv_phi, double inv_phi3) noexcept {
  PbeCorrResult out{};
  const double beta_ov_g = beta * kInvGamma;
  const double gamma_phi3 = SpinPol ? (kGammaVar * phi3) : kGammaVar;
  double x_exp = (-ec_unif) * kInvGamma;
  if constexpr (SpinPol) {
    x_exp *= inv_phi3;
  }
  const ExpExpm1 ee = exp_expm1_f64(x_exp);
  const double inv_em1 = 1.0 / ee.expm1_val;
  const double a_var = beta_ov_g * inv_em1;

  const double t2 = t_val * t_val;
  const double y = a_var * t2;
  const double y2 = y * y;
  const double y_p_y2 = y + y2;
  const double one_p_ev_yy = std::fma(ee.exp_val, y_p_y2, 1.0);

  if constexpr (!CalcDeriv) {
    out.ec_gga = (-gamma_phi3) * log1p_f64(ee.expm1_val / one_p_ev_yy);
    return out;
  }

  const double den_q = 1.0 + y_p_y2;
  const double inv_den_q = 1.0 / den_q;
  const double inv_o = 1.0 / one_p_ev_yy;
  const double one_p_2y_ov_o = std::fma(2.0, y, 1.0) * inv_o;
  out.d_ecgga_decu =
      std::fma(ee.exp_val * (y * inv_den_q), one_p_2y_ov_o, inv_o);
  const double beta_phi3 = SpinPol ? (beta * phi3) : beta;
  out.dh_dt = (2.0 * beta_phi3) * ((t_val * inv_den_q) * one_p_2y_ov_o);

  if constexpr (!SpinPol) {
    out.ec_gga = (-gamma_phi3) * log1p_f64(ee.expm1_val * inv_o);
    return out;
  }

  const bool use_tail = (y > 1.0);
  const double u_h = ee.expm1_val * (y_p_y2 * inv_den_q);
  const double log_arg = select_bits(use_tail, ee.expm1_val * inv_o, u_h);
  const double lg_res = log1p_f64(log_arg);
  out.ec_gga = select_bits(use_tail, (-gamma_phi3) * lg_res,
                           std::fma(gamma_phi3, lg_res, ec_unif));

  const double three_inv_phi = 3.0 * inv_phi;
  const double dphi_tail =
      three_inv_phi * std::fma(-ec_unif, out.d_ecgga_decu, out.ec_gga);
  const double y2_ov_d = y2 * inv_den_q;
  const double twoy_p_y2_ov_o = std::fma(2.0, y, y2) * inv_o;
  const double dphi_small = std::fma(
      (three_inv_phi * ec_unif) * ee.exp_val, y2_ov_d * twoy_p_y2_ov_o,
      ((3.0 * kGammaVar) * phi2) * lg_res);
  out.d_ecgga_dphi = select_bits(use_tail, dphi_tail, dphi_small);
  (void)phi;
  return out;
}

template <bool CalcDeriv>
[[gnu::always_inline]] inline void pbe_exchange_channel(
    double r_s, double r_s13, double nd_s, double mu, double mu_ov_k,
    double kf_scale, bool use_precomp_kf, double kf_in, double &e0_x,
    double &er_x, double &end_x) noexcept {
  const double kf_s = use_precomp_kf ? kf_in : ((kCkf * kf_scale) * r_s13);
  const double ex_u = (-0.75 * kInvPi) * kf_s;
  const double s_nd = 0.5 / (kf_s * r_s);
  const double s_val = nd_s * s_nd;
  const double s2 = s_val * s_val;
  const double den_x = std::fma(mu_ov_k, s2, 1.0);
  const double inv_dx = 1.0 / den_x;
  const double fx = std::fma(mu * s2, inv_dx, 1.0);
  const double r_ex = r_s * ex_u;
  e0_x = r_ex * fx;
  if constexpr (!CalcDeriv) {
    er_x = 0.0;
    end_x = 0.0;
    return;
  }
  const double dfx_ds = ((2.0 * mu) * s_val) * (inv_dx * inv_dx);
  er_x = ((4.0 / 3.0) * ex_u) * std::fma(-s_val, dfx_ds, fx);
  end_x = (r_ex * dfx_ds) * s_nd;
}

template <bool CalcDeriv, bool WriteE0>
[[gnu::noinline]] inline void pbe_lda_impl(
    int64_t n, double eps_rho, double kappa, double beta, double mu,
    double scale_ex, double scale_ec, const double *__restrict__ rho,
    const double *__restrict__ norm_drho, double *__restrict__ e_0,
    double *__restrict__ e_rho, double *__restrict__ e_ndrho) noexcept {
  const double mu_ov_k = mu / kappa;
  for (int64_t i = 0; i < n; ++i) {
    const double rho_v = rho[i];
    const double nd_v = zero_if_nonfinite(norm_drho[i]);
    const bool active = (rho_v > eps_rho);
    const double r = select_bits(active, rho_v, 1.0);
    const double nd = select_bits(active, nd_v, 0.0);

    const double r13 = cbrt_pos(r);
    const double inv_r = 1.0 / r;
    const double inv_r13 = 1.0 / r13;
    const RsTerms rs_t = compute_rs_terms<CalcDeriv>(inv_r13);
    double ec0 = 0.0, dec0_drs = 0.0;
    pw92_channel<false, CalcDeriv>(rs_t, kPw92_0, ec0, dec0_drs);

    const double kf = kCkf * r13;
    const double ks = 2.0 * std::sqrt(kf * kInvPi);
    const double inv_ks = 1.0 / ks;
    const double t_nd = (0.5 * inv_ks) * inv_r;
    const double t_val = nd * t_nd;

    const PbeCorrResult corr =
        pbe_corr_enhancement<false, CalcDeriv>(ec0, t_val, beta, 1.0, 1.0, 1.0, 1.0, 1.0);
    double e0_x = 0.0, er_x = 0.0, end_x = 0.0;
    pbe_exchange_channel<CalcDeriv>(r, r13, nd, mu, mu_ov_k, 1.0, true, kf,
                                    e0_x, er_x, end_x);

    if constexpr (WriteE0) {
      const double d_e0 = std::fma(scale_ec, r * corr.ec_gga, scale_ex * e0_x);
      e_0[i] += select_bits(active, d_e0, 0.0);
    }
    if constexpr (CalcDeriv) {
      const double rs_rho = ((-1.0 / 3.0) * rs_t.rs) * inv_r;
      const double ec0_rho = dec0_drs * rs_rho;
      const double t_rho = ((-7.0 / 6.0) * t_val) * inv_r;
      const double ec_gga_rho =
          std::fma(corr.d_ecgga_decu, ec0_rho, corr.dh_dt * t_rho);
      const double h_ndrho = corr.dh_dt * t_nd;
      const double ec_d_rho = std::fma(r, ec_gga_rho, corr.ec_gga);
      const double d_er = std::fma(scale_ec, ec_d_rho, scale_ex * er_x);
      const double d_end = std::fma(scale_ec, r * h_ndrho, scale_ex * end_x);
      e_rho[i] += select_bits(active, d_er, 0.0);
      e_ndrho[i] += select_bits(active, d_end, 0.0);
    }
  }
}

template <bool CalcDeriv, bool WriteE0>
[[gnu::noinline]] inline void pbe_lsd_impl(
    int64_t n, double eps_rho, double kappa, double beta, double mu,
    double scale_ex, double scale_ec, const double *__restrict__ rhoa,
    const double *__restrict__ rhob, const double *__restrict__ norm_drho,
    const double *__restrict__ norm_drhoa,
    const double *__restrict__ norm_drhob, double *__restrict__ e_0,
    double *__restrict__ e_ra, double *__restrict__ e_rb,
    double *__restrict__ e_ndr, double *__restrict__ e_ndra,
    double *__restrict__ e_ndrb) noexcept {
  const double mu_ov_k = mu / kappa;
  for (int64_t i = 0; i < n; ++i) {
    const double ra_raw = rhoa[i], rb_raw = rhob[i];
    const double ra_pos = select_bits(ra_raw > 0.0, ra_raw, 0.0);
    const double rb_pos = select_bits(rb_raw > 0.0, rb_raw, 0.0);
    const bool active = (ra_pos + rb_pos) > eps_rho;
    const double ra_cl = select_bits(ra_pos > kEpsClamp, ra_pos, kEpsClamp);
    const double rb_cl = select_bits(rb_pos > kEpsClamp, rb_pos, kEpsClamp);
    const double ra = select_bits(active, ra_cl, 0.5);
    const double rb = select_bits(active, rb_cl, 0.5);

    const double ndt = select_bits(active, zero_if_nonfinite(norm_drho[i]), 0.0);
    const double nda = select_bits(active, zero_if_nonfinite(norm_drhoa[i]), 0.0);
    const double ndb = select_bits(active, zero_if_nonfinite(norm_drhob[i]), 0.0);

    const Pw92PolChanOut ch = pw92_pol_channels<CalcDeriv>(ra, rb);
    const Pw92SpinTerms sp = pw92_pol_spin_interp<CalcDeriv, CalcDeriv>(
        ra, rb, ch, kPw92InvFz20Exact);

    const double phi = 0.5 * (sp.a2 + sp.b2);
    const double phi2 = phi * phi;
    const double phi3 = phi2 * phi;
    const double inv_phi = 1.0 / phi;
    const double inv_phi3 = (inv_phi * inv_phi) * inv_phi;

    const double kf = kCkf * ch.r13;
    const double ks = 2.0 * std::sqrt(kf * kInvPi);
    const double inv_ks = 1.0 / ks;
    const double t_nd = (0.5 * inv_phi) * (inv_ks * sp.inv_r);
    const double t_val = ndt * t_nd;

    const PbeCorrResult corr = pbe_corr_enhancement<true, CalcDeriv>(
        sp.ec, t_val, beta, phi, phi2, phi3, inv_phi, inv_phi3);

    double e0_xa = 0.0, er_xa = 0.0, end_xa = 0.0;
    double e0_xb = 0.0, er_xb = 0.0, end_xb = 0.0;
    pbe_exchange_channel<CalcDeriv>(ra, sp.ra13, nda, mu, mu_ov_k, kCbrt2,
                                    false, 0.0, e0_xa, er_xa, end_xa);
    pbe_exchange_channel<CalcDeriv>(rb, sp.rb13, ndb, mu, mu_ov_k, kCbrt2,
                                    false, 0.0, e0_xb, er_xb, end_xb);

    if constexpr (WriteE0) {
      const double d_e0 =
          std::fma(scale_ec, sp.r * corr.ec_gga, scale_ex * (e0_xa + e0_xb));
      e_0[i] += select_bits(active, d_e0, 0.0);
    }
    if constexpr (CalcDeriv) {
      const double inv_r2 = sp.inv_r * sp.inv_r;
      const double dchi_dra = (2.0 * rb) * inv_r2;
      const double dchi_drb = (-2.0 * ra) * inv_r2;
      const double rs_rho = ((-1.0 / 3.0) * sp.rs) * sp.inv_r;

      const double dec_unif_dr = sp.dec_drs * rs_rho;
      const double dec_unif_dra =
          std::fma(sp.dec_dchi, dchi_dra, dec_unif_dr);
      const double dec_unif_drb =
          std::fma(sp.dec_dchi, dchi_drb, dec_unif_dr);

      const double dphi_dchi = (-sp.d_ab) * sp.inv_3ab;
      const double dphi_dra = dphi_dchi * dchi_dra;
      const double dphi_drb = dphi_dchi * dchi_drb;

      const double t_dr = ((-7.0 / 6.0) * t_val) * sp.inv_r;
      const double dt_dphi = -(t_val * inv_phi);
      const double t_dra = std::fma(dt_dphi, dphi_dra, t_dr);
      const double t_drb = std::fma(dt_dphi, dphi_drb, t_dr);

      const double ec_gga_dra = std::fma(
          corr.d_ecgga_decu, dec_unif_dra,
          std::fma(corr.d_ecgga_dphi, dphi_dra, corr.dh_dt * t_dra));
      const double ec_gga_drb = std::fma(
          corr.d_ecgga_decu, dec_unif_drb,
          std::fma(corr.d_ecgga_dphi, dphi_drb, corr.dh_dt * t_drb));
      const double h_ndrho = corr.dh_dt * t_nd;

      const double d_era = std::fma(
          scale_ec, std::fma(sp.r, ec_gga_dra, corr.ec_gga), scale_ex * er_xa);
      const double d_erb = std::fma(
          scale_ec, std::fma(sp.r, ec_gga_drb, corr.ec_gga), scale_ex * er_xb);
      e_ra[i] += select_bits(active, d_era, 0.0);
      e_rb[i] += select_bits(active, d_erb, 0.0);
      e_ndr[i] += select_bits(active, scale_ec * (sp.r * h_ndrho), 0.0);
      e_ndra[i] += select_bits(active, scale_ex * end_xa, 0.0);
      e_ndrb[i] += select_bits(active, scale_ex * end_xb, 0.0);
    }
  }
}

}  // namespace detail

inline void xc_pbe_lda_d0(int64_t n, double eps_rho, double kappa, double beta,
                          double mu, double scale_ex, double scale_ec,
                          const double *rho, const double *norm_drho,
                          double *e_0) noexcept {
  detail::pbe_lda_impl<false, true>(n, eps_rho, kappa, beta, mu, scale_ex,
                                    scale_ec, rho, norm_drho, e_0, nullptr,
                                    nullptr);
}

inline void xc_pbe_lda_d1(int64_t n, int32_t write_e0, double eps_rho,
                          double kappa, double beta, double mu, double scale_ex,
                          double scale_ec, const double *rho,
                          const double *norm_drho, double *e_0, double *e_rho,
                          double *e_ndrho) noexcept {
  if (write_e0 != 0) {
    detail::pbe_lda_impl<true, true>(n, eps_rho, kappa, beta, mu, scale_ex,
                                     scale_ec, rho, norm_drho, e_0, e_rho,
                                     e_ndrho);
  } else {
    detail::pbe_lda_impl<true, false>(n, eps_rho, kappa, beta, mu, scale_ex,
                                      scale_ec, rho, norm_drho, e_0, e_rho,
                                      e_ndrho);
  }
}

inline void xc_pbe_lsd_d0(int64_t n, double eps_rho, double kappa, double beta,
                          double mu, double scale_ex, double scale_ec,
                          const double *rhoa, const double *rhob,
                          const double *norm_drho, const double *norm_drhoa,
                          const double *norm_drhob, double *e_0) noexcept {
  detail::pbe_lsd_impl<false, true>(
      n, eps_rho, kappa, beta, mu, scale_ex, scale_ec, rhoa, rhob, norm_drho,
      norm_drhoa, norm_drhob, e_0, nullptr, nullptr, nullptr, nullptr, nullptr);
}

inline void xc_pbe_lsd_d1(int64_t n, int32_t write_e0, double eps_rho,
                          double kappa, double beta, double mu, double scale_ex,
                          double scale_ec, const double *rhoa,
                          const double *rhob, const double *norm_drho,
                          const double *norm_drhoa, const double *norm_drhob,
                          double *e_0, double *e_ra, double *e_rb,
                          double *e_ndr, double *e_ndra,
                          double *e_ndrb) noexcept {
  if (write_e0 != 0) {
    detail::pbe_lsd_impl<true, true>(
        n, eps_rho, kappa, beta, mu, scale_ex, scale_ec, rhoa, rhob, norm_drho,
        norm_drhoa, norm_drhob, e_0, e_ra, e_rb, e_ndr, e_ndra, e_ndrb);
  } else {
    detail::pbe_lsd_impl<true, false>(
        n, eps_rho, kappa, beta, mu, scale_ex, scale_ec, rhoa, rhob, norm_drho,
        norm_drhoa, norm_drhob, e_0, e_ra, e_rb, e_ndr, e_ndra, e_ndrb);
  }
}

}  // namespace cp2k::xc

#endif  // CP2K_XC_PBE_KERNELS_HPP
