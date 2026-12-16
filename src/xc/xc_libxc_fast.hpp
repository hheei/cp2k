/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 LibXC Fast-Path (PW92 + optB86b) & Shared PW92 Building Blocks */
/*  Matches mlir/schedule-library/generators/gen_xc_payloads.py to <1e-15.    */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_XC_LIBXC_FAST_HPP
#define CP2K_XC_LIBXC_FAST_HPP

#include "../common/cp2k_simd_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cp2k::xc {

namespace detail {

using cp2k::math::cbrt_pos;
using cp2k::math::is_finite_bits;
using cp2k::math::log1p_f64;
using cp2k::math::pow_m08_ge1;
using cp2k::math::select_bits;
using cp2k::math::zero_if_nonfinite;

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

inline constexpr double kOptB86bBeta = 2.03151948716303200e-03;
inline constexpr double kOptB86bCx = -9.30525736349099963e-01;
inline constexpr double kOptB86bCxBeta = -1.89038116669992622e-03;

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

struct OptB86bOut {
  double ex;
  double vrho;
  double vsigma;
  bool u_ok;
};

template <bool PerParticle>
[[gnu::always_inline]] inline OptB86bOut optb86b_exchange_channel(
    double r, double c, double sig, double vsigma_scale) noexcept {
  const double r43 = r * c;
  const double inv_r43 = 1.0 / r43;
  const double u_raw = (kOptB86bBeta * sig) * (inv_r43 * inv_r43);
  const bool u_ok = (u_raw < 1.0e16);
  const double u = select_bits(u_ok, u_raw, 0.0);
  const double x = 1.0 + u;
  const double w = pow_m08_ge1(x);
  const double uw = u * w;
  const double inv_x = 1.0 / x;
  const double ex_base = kOptB86bCx * (PerParticle ? c : r43);
  const double ex = ex_base * (1.0 + uw);
  const double fp = (w * std::fma(0.2, u, 1.0)) * inv_x;
  const double vrho = (kOptB86bCx * c) *
                      ((4.0 / 3.0) *
                       std::fma(uw, std::fma(0.6, u, -1.0) * inv_x, 1.0));
  const double vsigma = ((vsigma_scale * kOptB86bCxBeta) * inv_r43) * fp;
  return {ex, vrho, vsigma, u_ok};
}

[[gnu::always_inline]] inline OptB86bOut optb86b_unpol_exc_vxc(double rho,
                                                               double sig) noexcept {
  const double r = 0.5 * rho;
  const double s = 0.25 * sig;
  return optb86b_exchange_channel<true>(r, cbrt_pos(r), s, 0.5);
}

[[gnu::always_inline]] inline uint64_t pack_edge64(
    int64_t len, const uint64_t *__restrict__ e64,
    int8_t *__restrict__ dst) noexcept {
  uint64_t any = 0;
  for (int64_t k = 0; k < len; ++k) {
    const uint64_t v = e64[k];
    dst[k] = static_cast<int8_t>(v);
    any |= v;
  }
  return any;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// 1. xc_lda_c_pw_unpol
// ---------------------------------------------------------------------------
[[gnu::noinline]] inline int32_t xc_lda_c_pw_unpol(
    int64_t n, const double *__restrict__ rho, double *__restrict__ zk,
    double *__restrict__ vrho, int8_t *__restrict__ fallback_mask) noexcept {
  uint64_t any_edge = 0;
  alignas(64) uint64_t e64[64];
  for (int64_t off = 0; off < n; off += 64) {
    const int64_t len = (n - off < 64) ? (n - off) : 64;
    for (int64_t k = 0; k < len; ++k) {
      const int64_t i = off + k;
      const double r_in = rho[i];
      const bool ok = (r_in > 1.0e-15) & (r_in < 1.0e50);
      const double r = detail::select_bits(ok, r_in, 1.0);
      double ec = 0.0, vr = 0.0;
      detail::pw92_unpol_exc_vxc(r, ec, vr);
      zk[i] = ec;
      vrho[i] = vr;
      e64[k] = ok ? 0ULL : 1ULL;
    }
    any_edge |= detail::pack_edge64(len, e64, fallback_mask + off);
  }
  return any_edge ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 2. xc_lda_c_pw_pol
// ---------------------------------------------------------------------------
[[gnu::noinline]] inline int32_t xc_lda_c_pw_pol(
    int64_t n, const double *__restrict__ rho, double *__restrict__ zk,
    double *__restrict__ vrho, int8_t *__restrict__ fallback_mask) noexcept {
  uint64_t any_edge = 0;
  alignas(64) uint64_t e64[64];
  for (int64_t off = 0; off < n; off += 64) {
    const int64_t len = (n - off < 64) ? (n - off) : 64;
    for (int64_t k = 0; k < len; ++k) {
      const int64_t i = off + k;
      const double a_in = rho[2 * i];
      const double b_in = rho[2 * i + 1];
      const double mn = detail::select_bits(a_in < b_in, a_in, b_in);
      const bool ok = (a_in > 1.0e-15) & (a_in < 1.0e50) & (b_in > 1.0e-15) &
                      (b_in < 1.0e50) & (mn > 1.0e-2 * (a_in + b_in));
      const double ra = detail::select_bits(ok, a_in, 1.0);
      const double rb = detail::select_bits(ok, b_in, 1.0);
      const auto ch = detail::pw92_pol_channels<true>(ra, rb);
      const auto sp = detail::pw92_pol_spin_interp<true, false>(
          ra, rb, ch, detail::kPw92InvFz20Libxc);
      double vr0 = 0.0, vr1 = 0.0;
      detail::pw92_pol_potentials(sp, vr0, vr1);
      zk[i] = sp.ec;
      vrho[2 * i] = vr0;
      vrho[2 * i + 1] = vr1;
      e64[k] = ok ? 0ULL : 1ULL;
    }
    any_edge |= detail::pack_edge64(len, e64, fallback_mask + off);
  }
  return any_edge ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 3. xc_gga_x_optb86b_unpol
// ---------------------------------------------------------------------------
[[gnu::noinline]] inline int32_t xc_gga_x_optb86b_unpol(
    int64_t n, const double *__restrict__ rho, const double *__restrict__ sigma,
    double *__restrict__ zk, double *__restrict__ vrho,
    double *__restrict__ vsigma, int8_t *__restrict__ fallback_mask) noexcept {
  uint64_t any_edge = 0;
  alignas(64) uint64_t e64[64];
  for (int64_t off = 0; off < n; off += 64) {
    const int64_t len = (n - off < 64) ? (n - off) : 64;
    for (int64_t k = 0; k < len; ++k) {
      const int64_t i = off + k;
      const double r_in = rho[i];
      const double s_in = sigma[i];
      const bool ok = (r_in > 2.0e-15) & (r_in < 1.0e50) & (s_in > 1.0e-40) &
                      (s_in <= 1.0e60);
      const double r = detail::select_bits(ok, r_in, 1.0);
      const double s = detail::select_bits(ok, s_in, 1.0);
      const auto xout = detail::optb86b_unpol_exc_vxc(r, s);
      zk[i] = xout.ex;
      vrho[i] = xout.vrho;
      vsigma[i] = xout.vsigma;
      e64[k] = (ok & xout.u_ok) ? 0ULL : 1ULL;
    }
    any_edge |= detail::pack_edge64(len, e64, fallback_mask + off);
  }
  return any_edge ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 4. xc_gga_x_optb86b_pol
// ---------------------------------------------------------------------------
[[gnu::noinline]] inline int32_t xc_gga_x_optb86b_pol(
    int64_t n, const double *__restrict__ rho, const double *__restrict__ sigma,
    double *__restrict__ zk, double *__restrict__ vrho,
    double *__restrict__ vsigma, int8_t *__restrict__ fallback_mask) noexcept {
  uint64_t any_edge = 0;
  alignas(64) uint64_t e64[64];
  for (int64_t off = 0; off < n; off += 64) {
    const int64_t len = (n - off < 64) ? (n - off) : 64;
    for (int64_t k = 0; k < len; ++k) {
      const int64_t i = off + k;
      const double a_in = rho[2 * i];
      const double b_in = rho[2 * i + 1];
      const double sa_in = sigma[3 * i];
      const double sab_in = sigma[3 * i + 1];
      const double sb_in = sigma[3 * i + 2];
      const double mn = detail::select_bits(a_in < b_in, a_in, b_in);
      const bool ok = (a_in > 1.0e-15) & (a_in < 1.0e50) & (b_in > 1.0e-15) &
                      (b_in < 1.0e50) & (sa_in >= 1.0e-38) & (sa_in <= 1.0e60) &
                      (sb_in >= 1.0e-38) & (sb_in <= 1.0e60) &
                      (sab_in >= -1.0e300) & (sab_in <= 1.0e300) &
                      (mn > 1.0e-2 * (a_in + b_in));
      const double ra = detail::select_bits(ok, a_in, 1.0);
      const double rb = detail::select_bits(ok, b_in, 1.0);
      const double sa = detail::select_bits(ok, sa_in, 1.0);
      const double sb = detail::select_bits(ok, sb_in, 1.0);
      const auto xa =
          detail::optb86b_exchange_channel<false>(ra, detail::cbrt_pos(ra), sa, 1.0);
      const auto xb =
          detail::optb86b_exchange_channel<false>(rb, detail::cbrt_pos(rb), sb, 1.0);
      zk[i] = (xa.ex + xb.ex) / (ra + rb);
      vrho[2 * i] = xa.vrho;
      vrho[2 * i + 1] = xb.vrho;
      vsigma[3 * i] = xa.vsigma;
      vsigma[3 * i + 1] = 0.0;
      vsigma[3 * i + 2] = xb.vsigma;
      e64[k] = (ok & xa.u_ok & xb.u_ok) ? 0ULL : 1ULL;
    }
    any_edge |= detail::pack_edge64(len, e64, fallback_mask + off);
  }
  return any_edge ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 5. xc_fused_optb86b_pw92_unpol
// ---------------------------------------------------------------------------
template <bool WantTot>
[[gnu::noinline]] inline int32_t xc_fused_optb86b_pw92_unpol_impl(
    int64_t n, double rho_cutoff, double drho_cutoff,
    const double *__restrict__ rho, const double *__restrict__ drx,
    const double *__restrict__ dry, const double *__restrict__ drz,
    double *__restrict__ vxc, double *__restrict__ f_tot,
    double *__restrict__ tot_x, double *__restrict__ tot_y,
    double *__restrict__ tot_z, double *__restrict__ e0_out,
    int8_t *__restrict__ fallback_mask) noexcept {
  if constexpr (WantTot) {
    for (int64_t i = 0; i < n; ++i) {
      tot_x[i] = drx[i];
      tot_y[i] = dry[i];
      tot_z[i] = drz[i];
    }
  }
  uint64_t any_edge = 0;
  const double safe_drho_cut =
      detail::select_bits(drho_cutoff > 0.0, drho_cutoff, 1.0);
  alignas(64) uint64_t e64[64];
  for (int64_t off = 0; off < n; off += 64) {
    const int64_t len = (n - off < 64) ? (n - off) : 64;
    for (int64_t k = 0; k < len; ++k) {
      const int64_t i = off + k;
      const double r_raw = rho[i];
      const double gx_raw = drx[i];
      const double gy_raw = dry[i];
      const double gz_raw = drz[i];
      const bool r_fin = detail::is_finite_bits(r_raw);
      const bool g_fin = detail::is_finite_bits(gx_raw) &
                         detail::is_finite_bits(gy_raw) &
                         detail::is_finite_bits(gz_raw);
      const bool vac = r_fin & (r_raw <= rho_cutoff);
      const double gx = detail::zero_if_nonfinite(gx_raw);
      const double gy = detail::zero_if_nonfinite(gy_raw);
      const double gz = detail::zero_if_nonfinite(gz_raw);
      const double sig_raw = std::fma(gx, gx, std::fma(gy, gy, gz * gz));

      const bool ok_in = r_fin & g_fin & (r_raw > rho_cutoff) &
                         (r_raw > 2.0e-15) & (r_raw < 1.0e50) &
                         (sig_raw > 1.0e-40) & (sig_raw <= 1.0e60);
      const double r = detail::select_bits(ok_in, r_raw, 1.0);
      const double sig = detail::select_bits(ok_in, sig_raw, 1.0);

      double ec0 = 0.0, vc = 0.0;
      detail::pw92_unpol_exc_vxc(r, ec0, vc);
      const auto xo = detail::optb86b_unpol_exc_vxc(r, sig);
      const double e0_v = (ec0 + xo.ex) * r;
      const double vxc_v = vc + xo.vrho;
      const double nd = std::sqrt(sig);
      const double two_vs = 2.0 * xo.vsigma;
      const double f_small = detail::select_bits(
          drho_cutoff > 0.0, (two_vs * nd) / safe_drho_cut, 0.0);
      const double f_v = detail::select_bits(nd > drho_cutoff, two_vs, f_small);

      const bool clean_ok = ok_in & xo.u_ok;
      e0_out[i] = detail::select_bits(vac, 0.0, e0_v);
      vxc[i] = detail::select_bits(vac, 0.0, vxc_v);
      f_tot[i] = detail::select_bits(vac, 0.0, f_v);
      e64[k] = (vac | clean_ok) ? 0ULL : 1ULL;
    }
    any_edge |= detail::pack_edge64(len, e64, fallback_mask + off);
  }
  return any_edge ? 1 : 0;
}

inline int32_t xc_fused_optb86b_pw92_unpol(
    int64_t n, double rho_cutoff, double drho_cutoff, const double *rho,
    const double *drx, const double *dry, const double *drz, double *vxc,
    double *f_tot, int32_t want_drho_tot, double *tot_x, double *tot_y,
    double *tot_z, double *e0_out, int8_t *fallback_mask) noexcept {
  if (want_drho_tot != 0) {
    return xc_fused_optb86b_pw92_unpol_impl<true>(
        n, rho_cutoff, drho_cutoff, rho, drx, dry, drz, vxc, f_tot, tot_x,
        tot_y, tot_z, e0_out, fallback_mask);
  }
  return xc_fused_optb86b_pw92_unpol_impl<false>(
      n, rho_cutoff, drho_cutoff, rho, drx, dry, drz, vxc, f_tot, tot_x, tot_y,
      tot_z, e0_out, fallback_mask);
}

// ---------------------------------------------------------------------------
// 6. xc_fused_optb86b_pw92_pol
// ---------------------------------------------------------------------------
template <bool WantTot>
[[gnu::noinline]] inline int32_t xc_fused_optb86b_pw92_pol_impl(
    int64_t n, double rho_cutoff, double drho_cutoff,
    const double *__restrict__ rhoa, const double *__restrict__ rhob,
    double *__restrict__ dra_x, double *__restrict__ dra_y,
    double *__restrict__ dra_z, double *__restrict__ drb_x,
    double *__restrict__ drb_y, double *__restrict__ drb_z,
    double *__restrict__ vxa, double *__restrict__ vxb,
    double *__restrict__ tot_x, double *__restrict__ tot_y,
    double *__restrict__ tot_z, double *__restrict__ e0_out,
    int8_t *__restrict__ fallback_mask) noexcept {
  constexpr double kEpsFloor = 2.220446049250313e-12;
  if constexpr (WantTot) {
    for (int64_t i = 0; i < n; ++i) {
      const double axv = dra_x[i], bxv = drb_x[i];
      const double ayv = dra_y[i], byv = drb_y[i];
      const double azv = dra_z[i], bzv = drb_z[i];
      const bool fx = detail::is_finite_bits(axv) & detail::is_finite_bits(bxv);
      const bool fy = detail::is_finite_bits(ayv) & detail::is_finite_bits(byv);
      const bool fz = detail::is_finite_bits(azv) & detail::is_finite_bits(bzv);
      tot_x[i] = detail::select_bits(fx, detail::zero_if_nonfinite(axv), 0.0) +
                 detail::select_bits(fx, detail::zero_if_nonfinite(bxv), 0.0);
      tot_y[i] = detail::select_bits(fy, detail::zero_if_nonfinite(ayv), 0.0) +
                 detail::select_bits(fy, detail::zero_if_nonfinite(byv), 0.0);
      tot_z[i] = detail::select_bits(fz, detail::zero_if_nonfinite(azv), 0.0) +
                 detail::select_bits(fz, detail::zero_if_nonfinite(bzv), 0.0);
    }
  }

  uint64_t any_edge = 0;
  const double safe_drho_cut =
      detail::select_bits(drho_cutoff > 0.0, drho_cutoff, 1.0);
  alignas(64) uint64_t e64[64];
  for (int64_t off = 0; off < n; off += 64) {
    const int64_t len = (n - off < 64) ? (n - off) : 64;
    for (int64_t k = 0; k < len; ++k) {
      const int64_t i = off + k;
      const double ra_raw = rhoa[i], rb_raw = rhob[i];
      const double ax_raw = dra_x[i], ay_raw = dra_y[i], az_raw = dra_z[i];
      const double bx_raw = drb_x[i], by_raw = drb_y[i], bz_raw = drb_z[i];

      const bool fin = detail::is_finite_bits(ra_raw) &
                       detail::is_finite_bits(rb_raw) &
                       detail::is_finite_bits(ax_raw) &
                       detail::is_finite_bits(ay_raw) &
                       detail::is_finite_bits(az_raw) &
                       detail::is_finite_bits(bx_raw) &
                       detail::is_finite_bits(by_raw) &
                       detail::is_finite_bits(bz_raw);

      const double ra_z = detail::zero_if_nonfinite(ra_raw);
      const double rb_z = detail::zero_if_nonfinite(rb_raw);
      const double ax_z = detail::zero_if_nonfinite(ax_raw);
      const double ay_z = detail::zero_if_nonfinite(ay_raw);
      const double az_z = detail::zero_if_nonfinite(az_raw);
      const double bx_z = detail::zero_if_nonfinite(bx_raw);
      const double by_z = detail::zero_if_nonfinite(by_raw);
      const double bz_z = detail::zero_if_nonfinite(bz_raw);

      const double my_ra = detail::select_bits(ra_z > 0.0, ra_z, 0.0);
      const double my_rb = detail::select_bits(rb_z > 0.0, rb_z, 0.0);
      const bool act_fin = (my_ra + my_rb) > rho_cutoff;
      const bool vac = fin & (!act_fin);

      const double ra_cl = detail::select_bits(my_ra > kEpsFloor, my_ra, kEpsFloor);
      const double rb_cl = detail::select_bits(my_rb > kEpsFloor, my_rb, kEpsFloor);
      const double na_r = std::sqrt(std::fma(ax_z, ax_z, std::fma(ay_z, ay_z, az_z * az_z)));
      const double nb_r = std::sqrt(std::fma(bx_z, bx_z, std::fma(by_z, by_z, bz_z * bz_z)));
      const double nda_cl = detail::select_bits(na_r > kEpsFloor, na_r, kEpsFloor);
      const double ndb_cl = detail::select_bits(nb_r > kEpsFloor, nb_r, kEpsFloor);
      const double saa_cl = nda_cl * nda_cl;
      const double sbb_cl = ndb_cl * ndb_cl;

      const double mn = detail::select_bits(ra_cl < rb_cl, ra_cl, rb_cl);
      const bool ok_in = fin & act_fin & (ra_cl > 1.0e-15) & (ra_cl < 1.0e50) &
                         (rb_cl > 1.0e-15) & (rb_cl < 1.0e50) &
                         (saa_cl >= 1.0e-38) & (saa_cl <= 1.0e60) &
                         (sbb_cl >= 1.0e-38) & (sbb_cl <= 1.0e60) &
                         (mn > 1.0e-2 * (ra_cl + rb_cl));

      const double ra = detail::select_bits(ok_in, ra_cl, 1.0);
      const double rb = detail::select_bits(ok_in, rb_cl, 1.0);
      const double saa = detail::select_bits(ok_in, saa_cl, 1.0);
      const double sbb = detail::select_bits(ok_in, sbb_cl, 1.0);
      const double nda = detail::select_bits(ok_in, nda_cl, 1.0);
      const double ndb = detail::select_bits(ok_in, ndb_cl, 1.0);

      const auto ch = detail::pw92_pol_channels<true>(ra, rb);
      const auto sp = detail::pw92_pol_spin_interp<true, false>(
          ra, rb, ch, detail::kPw92InvFz20Libxc);
      double vca = 0.0, vcb = 0.0;
      detail::pw92_pol_potentials(sp, vca, vcb);
      const auto xa = detail::optb86b_exchange_channel<false>(ra, sp.ra13, saa, 1.0);
      const auto xb = detail::optb86b_exchange_channel<false>(rb, sp.rb13, sbb, 1.0);

      const double e0_v = std::fma(sp.ec, sp.r, xa.ex + xb.ex);
      const double vxa_v = vca + xa.vrho;
      const double vxb_v = vcb + xb.vrho;
      const double two_vsa = 2.0 * xa.vsigma;
      const double two_vsb = 2.0 * xb.vsigma;
      const double fa_small = detail::select_bits(
          drho_cutoff > 0.0, (two_vsa * nda) / safe_drho_cut, 0.0);
      const double fb_small = detail::select_bits(
          drho_cutoff > 0.0, (two_vsb * ndb) / safe_drho_cut, 0.0);
      const double fa_v =
          detail::select_bits(nda > drho_cutoff, two_vsa, fa_small);
      const double fb_v =
          detail::select_bits(ndb > drho_cutoff, two_vsb, fb_small);

      const bool clean_ok = ok_in & xa.u_ok & xb.u_ok;
      const bool keep_orig = (!vac) & (!clean_ok);

      e0_out[i] = detail::select_bits(vac, 0.0, e0_v);
      vxa[i] = detail::select_bits(vac, 0.0, vxa_v);
      vxb[i] = detail::select_bits(vac, 0.0, vxb_v);
      dra_x[i] = detail::select_bits(keep_orig, ax_raw,
                                     detail::select_bits(vac, 0.0, ax_z * fa_v));
      dra_y[i] = detail::select_bits(keep_orig, ay_raw,
                                     detail::select_bits(vac, 0.0, ay_z * fa_v));
      dra_z[i] = detail::select_bits(keep_orig, az_raw,
                                     detail::select_bits(vac, 0.0, az_z * fa_v));
      drb_x[i] = detail::select_bits(keep_orig, bx_raw,
                                     detail::select_bits(vac, 0.0, bx_z * fb_v));
      drb_y[i] = detail::select_bits(keep_orig, by_raw,
                                     detail::select_bits(vac, 0.0, by_z * fb_v));
      drb_z[i] = detail::select_bits(keep_orig, bz_raw,
                                     detail::select_bits(vac, 0.0, bz_z * fb_v));

      e64[k] = (vac | clean_ok) ? 0ULL : 1ULL;
    }
    any_edge |= detail::pack_edge64(len, e64, fallback_mask + off);
  }
  return any_edge ? 1 : 0;
}

inline int32_t xc_fused_optb86b_pw92_pol(
    int64_t n, double rho_cutoff, double drho_cutoff, const double *rhoa,
    const double *rhob, double *dra_x, double *dra_y, double *dra_z,
    double *drb_x, double *drb_y, double *drb_z, double *vxa, double *vxb,
    int32_t want_drho_tot, double *tot_x, double *tot_y, double *tot_z,
    double *e0_out, int8_t *fallback_mask) noexcept {
  if (want_drho_tot != 0) {
    return xc_fused_optb86b_pw92_pol_impl<true>(
        n, rho_cutoff, drho_cutoff, rhoa, rhob, dra_x, dra_y, dra_z, drb_x,
        drb_y, drb_z, vxa, vxb, tot_x, tot_y, tot_z, e0_out, fallback_mask);
  }
  return xc_fused_optb86b_pw92_pol_impl<false>(
      n, rho_cutoff, drho_cutoff, rhoa, rhob, dra_x, dra_y, dra_z, drb_x,
      drb_y, drb_z, vxa, vxb, tot_x, tot_y, tot_z, e0_out, fallback_mask);
}

}  // namespace cp2k::xc

#endif  // CP2K_XC_LIBXC_FAST_HPP
