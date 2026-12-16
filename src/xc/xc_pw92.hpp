/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Shared Perdew-Wang 1992 (PW92) LDA Correlation Building Blocks            */
/*  Matches LibXC 7.0.0 and Maple/PBE reference evaluations to <1e-15.        */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_XC_PW92_HPP
#define CP2K_XC_PW92_HPP

#include "../common/cp2k_simd_math.hpp"

#include <cmath>

namespace cp2k::xc {

namespace detail {

using cp2k::math::cbrt_pos;
using cp2k::math::log1p_f64;

inline constexpr double kPi = 3.141592653589793238462643383279502884197;
inline constexpr double kCRs = 6.20350490899399976e-01;
inline constexpr double kCbrt2 = 1.25992104989487341e+00;
inline constexpr double kFDenomInv = 1.92366105093153439e+00;

struct Pw92Params {
  double a;
  double a1;
  double b1;
  double b2;
  double b3;
  double b4;
};

inline constexpr Pw92Params kPw92_0{0.031091, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294};
inline constexpr Pw92Params kPw92_1{0.015545, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517};
inline constexpr Pw92Params kPw92_A{0.016887, 0.11125, 10.357, 3.6231, 0.88026, 0.49671};

inline constexpr double kPw92InvFz20Libxc = 5.84822339745520448e-01;
inline constexpr double kPw92InvFz20Exact = 5.84822362263465179e-01;

struct RsTerms {
  double rs;
  double rs_half;
  double inv_rsh;
  double rs_32;
  double rs_sq;
};

template <bool NeedDeriv>
[[gnu::always_inline]] inline RsTerms compute_rs_terms(double inv_r13) noexcept {
  const double rs = kCRs * inv_r13;
  const double rs_half = std::sqrt(rs);
  const double inv_rsh = NeedDeriv ? (1.0 / rs_half) : 0.0;
  return {rs, rs_half, inv_rsh, rs_half * rs, rs * rs};
}

template <bool PositiveSign, bool NeedDeriv>
[[gnu::always_inline]] inline void pw92_channel(const RsTerms &rt,
                                                const Pw92Params &p,
                                                double &val_out,
                                                double &dval_drs_out) noexcept {
  const double gp = std::fma(
      p.b4, rt.rs_sq,
      std::fma(p.b3, rt.rs_32, std::fma(p.b2, rt.rs, p.b1 * rt.rs_half)));
  const double inv_gp = 1.0 / gp;
  const double u_pw = (0.5 / p.a) * inv_gp;
  const double lg = log1p_f64(u_pw);
  const double t_lin = std::fma(p.a1, rt.rs, 1.0);
  const double sgn2a = (PositiveSign ? 2.0 : -2.0) * p.a;
  val_out = (sgn2a * t_lin) * lg;
  if constexpr (!NeedDeriv) {
    dval_drs_out = 0.0;
    return;
  }
  const double dgp = std::fma(
      2.0 * p.b4, rt.rs,
      std::fma(1.5 * p.b3, rt.rs_half, std::fma(0.5 * p.b1, rt.inv_rsh, p.b2)));
  const double term_q = ((t_lin * (inv_gp * inv_gp)) * dgp) / (1.0 + u_pw);
  const double term_l = (2.0 * p.a * p.a1) * lg;
  if constexpr (PositiveSign) {
    dval_drs_out = term_l - term_q;
  } else {
    dval_drs_out = term_q - term_l;
  }
}

[[gnu::always_inline]] inline void pw92_unpol_exc_vxc(double rho, double &ec0,
                                                      double &vrho) noexcept {
  const double r13 = cbrt_pos(rho);
  const double inv_r13 = 1.0 / r13;
  const RsTerms rt = compute_rs_terms<true>(inv_r13);
  double dec0_drs = 0.0;
  pw92_channel<false, true>(rt, kPw92_0, ec0, dec0_drs);
  vrho = std::fma((-1.0 / 3.0) * rt.rs, dec0_drs, ec0);
}

struct Pw92PolChanOut {
  double r13;
  double ec0;
  double dec0_drs;
  double ec1;
  double dec1_drs;
  double alc;
  double dalc_drs;
};

template <bool NeedDeriv>
[[gnu::always_inline]] inline Pw92PolChanOut pw92_pol_channels(double ra,
                                                               double rb) noexcept {
  Pw92PolChanOut out{};
  const double r = ra + rb;
  out.r13 = cbrt_pos(r);
  const double inv_r13 = 1.0 / out.r13;
  const RsTerms rt = compute_rs_terms<NeedDeriv>(inv_r13);
  pw92_channel<false, NeedDeriv>(rt, kPw92_0, out.ec0, out.dec0_drs);
  pw92_channel<false, NeedDeriv>(rt, kPw92_1, out.ec1, out.dec1_drs);
  pw92_channel<true, NeedDeriv>(rt, kPw92_A, out.alc, out.dalc_drs);
  return out;
}

struct Pw92SpinTerms {
  double r;
  double inv_r;
  double rs;
  double op_chi;
  double om_chi;
  double ra13;
  double rb13;
  double a2;
  double b2;
  double d_ab;
  double inv_3ab;
  double ec;
  double dec_drs;
  double dec_dchi;
};

template <bool NeedDeriv, bool NeedInv3ab>
[[gnu::always_inline]] inline Pw92SpinTerms pw92_pol_spin_interp(
    double ra, double rb, const Pw92PolChanOut &ch, double inv_fz20) noexcept {
  Pw92SpinTerms sp{};
  sp.r = ra + rb;
  sp.inv_r = 1.0 / sp.r;
  const double inv_r13 = 1.0 / ch.r13;
  const double chi = (ra - rb) * sp.inv_r;
  sp.op_chi = (2.0 * ra) * sp.inv_r;
  sp.om_chi = (2.0 * rb) * sp.inv_r;
  sp.ra13 = cbrt_pos(ra);
  sp.rb13 = cbrt_pos(rb);
  const double ca = kCbrt2 * (sp.ra13 * inv_r13);
  const double cb = kCbrt2 * (sp.rb13 * inv_r13);
  sp.a2 = ca * ca;
  sp.b2 = cb * cb;
  const double ab = ca * cb;
  const double d1 = (sp.a2 + ab) + sp.b2;
  const double d2 = ((sp.a2 + ca) + 1.0) * ((sp.b2 + cb) + 1.0);
  const double d12 = d1 * d2;

  double inv_d1d2 = 0.0;
  if constexpr (NeedInv3ab) {
    const double three_ab = 3.0 * ab;
    const double inv_all = 1.0 / (d12 * three_ab);
    inv_d1d2 = three_ab * inv_all;
    sp.inv_3ab = d12 * inv_all;
  } else {
    inv_d1d2 = 1.0 / d12;
    sp.inv_3ab = 0.0;
  }

  const double chi2 = chi * chi;
  const double chi4 = chi2 * chi2;
  const double f_mid = std::fma(ab, (ab + (ca + cb)) + 1.0, sp.a2 + sp.b2);
  const double f_spin = ((2.0 * kFDenomInv) * chi2) * (f_mid * inv_d1d2);
  const double om_chi4 = (sp.op_chi * sp.om_chi) * (1.0 + chi2);
  const double diff_ec = ch.ec1 - ch.ec0;
  sp.ec = std::fma(diff_ec * f_spin, chi4,
                   std::fma((ch.alc * f_spin) * inv_fz20, om_chi4, ch.ec0));
  if constexpr (!NeedDeriv) {
    return sp;
  }

  sp.rs = kCRs * inv_r13;
  const double chi3 = chi2 * chi;
  sp.d_ab = (2.0 * chi) * (d2 * inv_d1d2);
  const double df_dchi = sp.d_ab * ((4.0 / 3.0) * kFDenomInv);
  sp.dec_drs = std::fma(
      (ch.dec1_drs - ch.dec0_drs) * f_spin, chi4,
      std::fma((ch.dalc_drs * f_spin) * inv_fz20, om_chi4, ch.dec0_drs));
  sp.dec_dchi = std::fma(
      diff_ec, std::fma(df_dchi, chi4, 4.0 * (f_spin * chi3)),
      (ch.alc * inv_fz20) *
          std::fma(-4.0, f_spin * chi3, df_dchi * om_chi4));
  return sp;
}

[[gnu::always_inline]] inline void pw92_pol_potentials(const Pw92SpinTerms &sp,
                                                       double &vrho0,
                                                       double &vrho1) noexcept {
  const double v_common = std::fma((-1.0 / 3.0) * sp.rs, sp.dec_drs, sp.ec);
  vrho0 = std::fma(sp.dec_dchi, sp.om_chi, v_common);
  vrho1 = std::fma(-sp.dec_dchi, sp.op_chi, v_common);
}

} // namespace detail

} // namespace cp2k::xc

#endif // CP2K_XC_PW92_HPP
