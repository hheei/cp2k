/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Non-Local vdW-DF Kernels & Orchestration                       */
/*  - Region 1: vdw_energy_packed (b1/b2 full & energy-only + energy_half)    */
/*  - Region 2: vdw_q0 (64-pt stack-staged q0 + bin8 + vdw_div_hpot_ray)      */
/*  - Region 3: vdw_spline_accum (24-entry LUT spline & potential accum)      */
/*----------------------------------------------------------------------------*/
#include "qs_dispersion_nonloc_ops.h"

#include "common/cp2k_hpc_runtime.hpp"
#include "common/cp2k_simd_math.hpp"
#include "pw/pw_transpose.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

constexpr int kVdwNqs = 20;
constexpr int kVdwPilotBatch = 16;
constexpr int kVdwQ0Tile = 64;

cp2k::hpc::CachedEnvFlag g_vdw_persist_ws("CP2K_VDW_PERSIST_WS", 1);
cp2k::hpc::CachedEnvFlag g_vdw_persist_thetas("CP2K_VDW_PERSIST_THETAS", 1);
std::atomic<int> g_vdw_batch{-1};

/* ============================================================================
 * Region 1: vdw_energy_packed
 * ============================================================================
 */
template <int Rows, bool EnergyOnly>
inline double vdw_contraction_core(
    const double *__restrict__ k0, const double *__restrict__ k1,
    const double *__restrict__ d0, const double *__restrict__ d1,
    const double *__restrict__ t_in, double *__restrict__ y_out, double ca,
    double cb, double cc, double cd, double inv_n) noexcept {
  alignas(64) double u_mat[Rows][kVdwNqs]{};
  for (int q1 = 0; q1 < kVdwNqs; ++q1) {
    const int row_off = q1 * kVdwNqs;
    const double *__restrict__ k0_r = k0 + row_off;
    const double *__restrict__ k1_r = k1 + row_off;
    const double *__restrict__ d0_r = d0 + row_off;
    const double *__restrict__ d1_r = d1 + row_off;
    alignas(64) double k_row[kVdwNqs];
    for (int q2 = 0; q2 < kVdwNqs; ++q2) {
      const double ab = std::fma(ca, k0_r[q2], cb * k1_r[q2]);
      const double cdv = std::fma(cc, d0_r[q2], cd * d1_r[q2]);
      k_row[q2] = ab + cdv;
    }
    for (int r = 0; r < Rows; ++r) {
      const double tr = t_in[r * kVdwNqs + q1];
      double *__restrict__ u_row = u_mat[r];
      for (int q2 = 0; q2 < kVdwNqs; ++q2) {
        u_row[q2] = std::fma(tr, k_row[q2], u_row[q2]);
      }
    }
  }

  if constexpr (!EnergyOnly) {
    for (int r = 0; r < Rows; ++r) {
      const double *__restrict__ u_row = u_mat[r];
      double *__restrict__ y_row = y_out + r * kVdwNqs;
      for (int q2 = 0; q2 < kVdwNqs; ++q2) {
        y_row[q2] = inv_n * u_row[q2];
      }
    }
  }

  alignas(64) double p_vec[kVdwNqs]{};
  for (int r = 0; r < Rows; ++r) {
    const double *__restrict__ u_row = u_mat[r];
    const double *__restrict__ t_row = t_in + r * kVdwNqs;
    for (int q2 = 0; q2 < kVdwNqs; ++q2) {
      p_vec[q2] = std::fma(u_row[q2], t_row[q2], p_vec[q2]);
    }
  }
  auto sum4 = [](const double *p) noexcept -> double {
    return (p[0] + p[2]) + (p[1] + p[3]);
  };
  auto sum8 = [&](const double *p) noexcept -> double {
    const double s0 = (p[0] + p[4]) + (p[2] + p[6]);
    const double s1 = (p[1] + p[5]) + (p[3] + p[7]);
    return s0 + s1;
  };
  return (sum8(p_vec) + sum8(p_vec + 8)) + sum4(p_vec + 16);
}

inline bool is_exact_grid_multiple(double g, double dk, int64_t k_i) noexcept {
  if (g == 0.0)
    return true;
  for (int64_t m = k_i; m <= k_i + 1; ++m) {
    const double md = static_cast<double>(m);
    const double p_hi = md * dk;
    const double p_lo = std::fma(md, dk, -p_hi);
    if (g == p_hi && p_lo == 0.0)
      return true;
  }
  return false;
}

inline int compute_spline_weights(double g, double dk, double inv_dk,
                                  double dk2_6, double nr_points_dk,
                                  int64_t nr_points, int64_t &k_i_out,
                                  double &A_out, double &B_out, double &C_out,
                                  double &D_out) noexcept {
  if (!(g < nr_points_dk))
    return 2;
  int64_t k_i = static_cast<int64_t>(g * inv_dk);
  if (k_i < 0)
    k_i = 0;
  if (k_i > nr_points - 1)
    k_i = nr_points - 1;
  if (__builtin_expect(g < dk * static_cast<double>(k_i) && k_i > 0, 0))
    --k_i;
  else if (__builtin_expect(g >= dk * static_cast<double>(k_i + 1) &&
                                k_i < nr_points - 1,
                            0))
    ++k_i;
  k_i_out = k_i;

  const double rem_lo = g - dk * static_cast<double>(k_i);
  const double rem_hi = dk * static_cast<double>(k_i + 1) - g;
  const double tol = 1e-12 * dk;
  if (__builtin_expect(std::fabs(rem_lo) <= tol || std::fabs(rem_hi) <= tol,
                       0)) {
    if (is_exact_grid_multiple(g, dk, k_i)) {
      A_out = 1.0;
      B_out = C_out = D_out = 0.0;
      return 0;
    }
  }
  const double A = rem_hi * inv_dk;
  const double B = rem_lo * inv_dk;
  A_out = A;
  B_out = B;
  C_out = ((A * A) * A - A) * dk2_6;
  D_out = ((B * B) * B - B) * dk2_6;
  return 0;
}

inline void compute_ray_yz(int64_t g_ray, int64_t ny, int64_t ny_half,
                           int64_t nz_h, int64_t nz_half, bool even_nz,
                           double b2_1, double b2_2, double &g2_yz_out,
                           double &w_out) noexcept {
  const int64_t iz_h0 = g_ray % nz_h;
  int64_t ky = g_ray / nz_h;
  if (ky > ny_half)
    ky -= ny;
  g2_yz_out = static_cast<double>(ky) * static_cast<double>(ky) * b2_1 +
              static_cast<double>(iz_h0) * static_cast<double>(iz_h0) * b2_2;
  w_out = (iz_h0 == 0 || (even_nz && iz_h0 == nz_half)) ? 1.0 : 2.0;
}

inline void pack_ray_outer(const double *__restrict__ thetas_h_ri,
                           size_t ch_stride, size_t ray_off, int64_t nx,
                           int64_t l_half, bool even_nx, int64_t nx_half,
                           double *__restrict__ t0_in,
                           double *__restrict__ pair_in,
                           double *__restrict__ tnyq_in) noexcept {
  for (int iq = 0; iq < kVdwNqs; ++iq) {
    const double *__restrict__ src =
        thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
    t0_in[iq] = src[0];
    t0_in[kVdwNqs + iq] = src[1];
    for (int64_t l = 1; l <= l_half; ++l) {
      double *__restrict__ dst =
          pair_in + static_cast<size_t>(l - 1) * (4U * kVdwNqs);
      const size_t p1 = static_cast<size_t>(l) * 2U;
      const size_t p2 = static_cast<size_t>(nx - l) * 2U;
      dst[iq] = src[p1];
      dst[kVdwNqs + iq] = src[p1 + 1U];
      dst[2 * kVdwNqs + iq] = src[p2];
      dst[3 * kVdwNqs + iq] = src[p2 + 1U];
    }
    if (even_nx) {
      const size_t pn = static_cast<size_t>(nx_half) * 2U;
      tnyq_in[iq] = src[pn];
      tnyq_in[kVdwNqs + iq] = src[pn + 1U];
    }
  }
}

inline void unpack_ray_outer(double *__restrict__ thetas_h_ri, size_t ch_stride,
                             size_t ray_off, int64_t nx, int64_t l_half,
                             bool even_nx, int64_t nx_half,
                             const double *__restrict__ t0_out,
                             const double *__restrict__ pair_out,
                             const double *__restrict__ tnyq_out) noexcept {
  for (int iq = 0; iq < kVdwNqs; ++iq) {
    double *__restrict__ dst =
        thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
    dst[0] = t0_out[iq];
    dst[1] = t0_out[kVdwNqs + iq];
    for (int64_t l = 1; l <= l_half; ++l) {
      const double *__restrict__ src =
          pair_out + static_cast<size_t>(l - 1) * (4U * kVdwNqs);
      const size_t p1 = static_cast<size_t>(l) * 2U;
      const size_t p2 = static_cast<size_t>(nx - l) * 2U;
      dst[p1] = src[iq];
      dst[p1 + 1U] = src[kVdwNqs + iq];
      dst[p2] = src[2 * kVdwNqs + iq];
      dst[p2 + 1U] = src[3 * kVdwNqs + iq];
    }
    if (even_nx) {
      const size_t pn = static_cast<size_t>(nx_half) * 2U;
      dst[pn] = tnyq_out[iq];
      dst[pn + 1U] = tnyq_out[kVdwNqs + iq];
    }
  }
}

/* ============================================================================
 * Region 2: vdw_q0 (Dion eqs. 11-12, Soler eq. 5) + 64-pt Stack Staging
 * ============================================================================
 */
inline constexpr double kVdwPi = 3.14159265358979323846264338;
inline constexpr double kVdwLdaA = 0.031091;
inline constexpr double kVdwLdaA1 = 0.2137;
inline constexpr double kVdwB1 = 7.5957;
inline constexpr double kVdwB2 = 3.5876;
inline constexpr double kVdwB3 = 1.6382;
inline constexpr double kVdwB4 = 0.49294;
inline constexpr double kVdwCKf = 3.09366772628013598e+00;
inline constexpr double kVdwCRs = 6.20350490899399976e-01;
inline constexpr double kVdwCLda1 = 8.0 * kVdwPi / 3.0 * kVdwLdaA;
inline constexpr double kVdwCDlda1 = 8.0 * kVdwPi / 9.0 * kVdwLdaA * kVdwLdaA1;
inline constexpr double kVdwC2a = 2.0 * kVdwLdaA;

inline double cbrt_pos_any(double x) noexcept {
  constexpr double kMinNormal = 2.2250738585072014e-308;
  if (x < kMinNormal) {
    constexpr double kPow2P150 =
        std::bit_cast<double>((1023ULL + 150ULL) << 52);
    constexpr double kPow2M50 = std::bit_cast<double>((1023ULL - 50ULL) << 52);
    return cp2k::math::cbrt_pos(x * kPow2P150) * kPow2M50;
  }
  return cp2k::math::cbrt_pos(x);
}

inline void vdw_q0_exact_point(double rho_v, double gx_v, double gy_v,
                               double gz_v, double q_cut, double q_min,
                               double z_ab, double epsr, double &q0_out,
                               double &dr_out, double &dg_out) noexcept {
  if (std::isless(rho_v, epsr)) {
    q0_out = q_cut;
    dr_out = 0.0;
    dg_out = 0.0;
    return;
  }
  if (!std::isfinite(rho_v) || rho_v <= 0.0) {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    q0_out = nan_v;
    dr_out = nan_v;
    dg_out = nan_v;
    return;
  }
  const double cr = cbrt_pos_any(rho_v);
  const double kf = kVdwCKf * cr;
  const double rs = kVdwCRs / cr;
  const double sq_rs = std::sqrt(rs);
  const double rs_32 = rs * sq_rs;
  const double rs2 = rs * rs;
  const double g2 = gx_v * gx_v + gy_v * gy_v + gz_v * gz_v;
  const double neg_zab = -z_ab;
  const double denom_g = (36.0 * kf) * (rho_v * rho_v);
  const double gcorr = (neg_zab / denom_g) * g2;
  const double lda1 = kVdwCLda1 * (1.0 + kVdwLdaA1 * rs);
  const double lda2 =
      kVdwC2a * (kVdwB1 * sq_rs + kVdwB2 * rs + kVdwB3 * rs_32 + kVdwB4 * rs2);
  const double log_t = cp2k::math::log1p_f64(1.0 / lda2);
  const double q = (kf + lda1 * log_t) + gcorr;
  const double alpha = q / q_cut;
  if (std::isnan(alpha)) {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    q0_out = nan_v;
    dr_out = nan_v;
    dg_out = nan_v;
    return;
  }
  if (alpha >= 30.0) {
    // At alpha >= 30, sum_{k=1}^{12} alpha^k/k > 4.4e16 >> 746, so exp(-expon)
    // underflows strictly to 0 and expm1(-expon) == -1 without overflowing alpha^11
    // into (+Inf) * 0.0 = NaN in deriv * exp_neg.
    q0_out = std::isless(q_cut, q_min) ? q_min : q_cut;
    dr_out = 0.0;
    dg_out = 0.0;
    return;
  }

  double deriv = 0.0;
  double mult = 1.0;
  double expon = 0.0;
  for (int m_k = 1; m_k <= 12; ++m_k) {
    deriv += mult;
    mult *= alpha;
    expon += mult / static_cast<double>(m_k);
  }

  double exp_neg = 0.0;
  double expm1_neg = -1.0;
  const double neg_exp = -expon;
  if (std::isnan(neg_exp)) {
    const double nan_v = std::numeric_limits<double>::quiet_NaN();
    q0_out = nan_v;
    dr_out = nan_v;
    dg_out = nan_v;
    return;
  } else if (neg_exp <= -746.0) {
    exp_neg = 0.0;
    expm1_neg = -1.0;
  } else if (neg_exp > 708.0) {
    exp_neg = std::numeric_limits<double>::infinity();
    expm1_neg = std::numeric_limits<double>::infinity();
  } else {
    exp_neg = std::exp(neg_exp);
    expm1_neg = std::expm1(neg_exp);
  }

  const double q0_raw = (-q_cut) * expm1_neg;
  q0_out = std::isless(q0_raw, q_min) ? q_min : q0_raw;
  const double dq0_dq = deriv * exp_neg;
  const double dlda2 =
      kVdwC2a * ((kVdwB1 / 6.0) * sq_rs + (kVdwB2 / 3.0) * rs +
                 (kVdwB3 / 2.0) * rs_32 + (2.0 * kVdwB4 / 3.0) * rs2);
  const double t4 = (lda1 / (lda2 * (1.0 + lda2))) * dlda2;
  const double dq_dr = ((kf / 3.0 - (7.0 / 3.0) * gcorr) -
                        (kVdwCDlda1 * rs) * log_t) +
                       t4;
  dr_out = dq0_dq * dq_dr;
  dg_out = (((rho_v * dq0_dq) * 2.0) * neg_zab) / denom_g;
}

inline void vdw_q0_tile64(const double *__restrict__ rho,
                          const double *__restrict__ gx,
                          const double *__restrict__ gy,
                          const double *__restrict__ gz, double q_cut,
                          double q_min, double z_ab, double epsr,
                          double *__restrict__ q0_out,
                          double *__restrict__ dr_out,
                          double *__restrict__ dg_out) noexcept {
  const double inv_qcut = 1.0 / q_cut;
  const double neg_zab = -z_ab;

  alignas(64) double av_s[kVdwQ0Tile];
  alignas(64) double dq_dr_s[kVdwQ0Tile];
  alignas(64) double dg_pref_s[kVdwQ0Tile];
  alignas(64) uint64_t edge_s[kVdwQ0Tile];

  // Stage 1: L1-resident density & gradient preprocessing.
  for (int k = 0; k < kVdwQ0Tile; ++k) {
    const double r = rho[k];
    const bool m_vac = std::isless(r, epsr);
    const double rho_s = cp2k::math::select_bits(m_vac, 1.0, r);
    const double vgx = cp2k::math::select_bits(m_vac, 0.0, gx[k]);
    const double vgy = cp2k::math::select_bits(m_vac, 0.0, gy[k]);
    const double vgz = cp2k::math::select_bits(m_vac, 0.0, gz[k]);

    const double cr = cp2k::math::cbrt_pos(rho_s);
    const double kf = kVdwCKf * cr;
    const double rs = kVdwCRs / cr;
    const double rs_safe = cp2k::math::select_bits(rs > 0.0, rs, 0.0);
    const double sq_rs = std::sqrt(rs_safe);
    const double rs_32 = rs * sq_rs;
    const double rs2 = rs * rs;

    const double g2 = std::fma(vgx, vgx, std::fma(vgy, vgy, vgz * vgz));
    const double gpref = neg_zab / ((36.0 * kf) * (rho_s * rho_s));
    const double gcorr = gpref * g2;
    const double lda1 = kVdwCLda1 * std::fma(kVdwLdaA1, rs, 1.0);
    const double lda2 =
        kVdwC2a *
        std::fma(kVdwB4, rs2,
                 std::fma(kVdwB3, rs_32, std::fma(kVdwB2, rs, kVdwB1 * sq_rs)));
    const double inv_lda2 = 1.0 / lda2;
    const double log_term = cp2k::math::log1p_f64(inv_lda2);

    const double av = (kf + std::fma(lda1, log_term, gcorr)) * inv_qcut;
    const double dlda2 =
        kVdwC2a * std::fma(2.0 * kVdwB4 / 3.0, rs2,
                           std::fma(kVdwB3 / 2.0, rs_32,
                                    std::fma(kVdwB2 / 3.0, rs,
                                             (kVdwB1 / 6.0) * sq_rs)));
    const double t4 = ((lda1 * dlda2) * inv_lda2) / (1.0 + lda2);
    const double dq_dr =
        std::fma(-(kVdwCDlda1 * rs), log_term,
                 std::fma(-(7.0 / 3.0), gcorr, kf * (1.0 / 3.0))) +
        t4;
    const double dg_pref = (2.0 * rho_s) * gpref;

    av_s[k] = av;
    dq_dr_s[k] = dq_dr;
    dg_pref_s[k] = dg_pref;
  }

  // Stage 2: Saturation polynomial + exp/expm1 + branchless edge detection.
  for (int k = 0; k < kVdwQ0Tile; ++k) {
    const double r = rho[k];
    const bool m_vac = std::isless(r, epsr);
    const double av = av_s[k];
    const uint64_t a_ok_u =
        static_cast<uint64_t>(av > -1.0e24) & static_cast<uint64_t>(av < 1.0e24);
    const double a_s = cp2k::math::select_bits(a_ok_u != 0, av, 0.0);
    const double a2 = a_s * a_s;
    const double a4 = a2 * a2;
    const double a8 = a4 * a4;
    const double p0 =
        std::fma(a2, std::fma(0.25, a_s, 1.0 / 3.0), std::fma(0.5, a_s, 1.0));
    const double p1 = std::fma(a2, std::fma(0.125, a_s, 1.0 / 7.0),
                               std::fma(1.0 / 6.0, a_s, 0.2));
    const double p2 = std::fma(a2, std::fma(1.0 / 12.0, a_s, 1.0 / 11.0),
                               std::fma(0.1, a_s, 1.0 / 9.0));
    const double expon = a_s * std::fma(a8, p2, std::fma(a4, p1, p0));
    const double dq_poly = ((1.0 + a_s) * (1.0 + a2)) * ((1.0 + a4) + a8);

    const cp2k::math::ExpExpm1 ee = cp2k::math::exp_expm1_f64(-expon);
    const double vq0_raw = (-q_cut) * ee.expm1_val;
    const double dq0_dq = dq_poly * ee.exp_val;
    const double vq0_c = cp2k::math::select_bits(vq0_raw < q_min, q_min, vq0_raw);

    q0_out[k] = cp2k::math::select_bits(m_vac, q_cut, vq0_c);
    dr_out[k] = cp2k::math::select_bits(m_vac, 0.0, dq0_dq * dq_dr_s[k]);
    dg_out[k] = cp2k::math::select_bits(m_vac, 0.0, dg_pref_s[k] * dq0_dq);

    const uint64_t m_sat_u = static_cast<uint64_t>(expon >= 35.0) &
                             static_cast<uint64_t>(expon <= 40.0);
    const uint64_t eb = (a_ok_u ^ 1ULL) | m_sat_u |
                        static_cast<uint64_t>(!ee.is_ok);
    edge_s[k] = static_cast<uint64_t>(!m_vac) & eb;
  }

  // Cold scalar edge repair (never executed on normal interior points).
  uint64_t any_edge = 0;
  for (int k = 0; k < kVdwQ0Tile; ++k)
    any_edge |= edge_s[k];
  if (__builtin_expect(any_edge != 0, 0)) {
    for (int k = 0; k < kVdwQ0Tile; ++k) {
      if (edge_s[k] != 0) {
        vdw_q0_exact_point(rho[k], gx[k], gy[k], gz[k], q_cut, q_min, z_ab,
                           epsr, q0_out[k], dr_out[k], dg_out[k]);
      }
    }
  }
}

inline void vdw_bin8_point(int32_t nqs, const double *__restrict__ q_mesh,
                           double q0_v, double dr_v, double dg_v,
                           int8_t &fw_out, int8_t &bw_out) noexcept {
  const int32_t nqs_m1 = nqs - 1;
  int32_t lo_fw = 1;
  int32_t lo_bw = 1;
  if (std::isnan(q0_v)) {
    lo_bw = nqs_m1;
  } else {
    for (int32_t k = 1; k < nqs_m1; ++k) {
      const double xk = q_mesh[k];
      lo_fw += (q0_v > xk) ? 1 : 0;
      lo_bw += (q0_v >= xk) ? 1 : 0;
    }
  }
  const double q_end = q_mesh[nqs_m1];
  const bool at_end = (q0_v == q_end);
  const bool fw_sent = at_end && (lo_fw == nqs_m1);
  const bool bw_sent =
      at_end && (lo_bw == nqs_m1) && (dr_v == 0.0) && (dg_v == 0.0);
  fw_out = fw_sent ? int8_t{-1} : static_cast<int8_t>(lo_fw);
  bw_out = bw_sent ? int8_t{-1} : static_cast<int8_t>(lo_bw);
}

template <bool ComputeBw>
inline void vdw_bin8_nqs20_tile64(const double *__restrict__ q_mesh,
                                   const double *__restrict__ q0_s,
                                   const double *__restrict__ dr_s,
                                   const double *__restrict__ dg_s,
                                   int8_t *__restrict__ bin8_fw,
                                   int8_t *__restrict__ bin8_bw) noexcept {
  double knots[kVdwNqs - 1];
  for (int k = 0; k < kVdwNqs - 1; ++k)
    knots[k] = q_mesh[k + 1];
  const double q_end = knots[kVdwNqs - 2];

  alignas(64) int64_t fw64[kVdwQ0Tile];
  alignas(64) int64_t bw64[kVdwQ0Tile];

  for (int k = 0; k < kVdwQ0Tile; ++k) {
    const double vq0 = q0_s[k];
    int64_t lo_fw = 1;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 20
#endif
    for (int j = 0; j < kVdwNqs - 2; ++j)
      lo_fw += static_cast<int64_t>(vq0 > knots[j]);
    const int64_t at_end = static_cast<int64_t>(vq0 == q_end);
    const int64_t fw_sent = at_end & static_cast<int64_t>(lo_fw == kVdwNqs - 1);
    fw64[k] = fw_sent * (-1) + (1 - fw_sent) * lo_fw;

    if constexpr (ComputeBw) {
      int64_t lo_bw = 1;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 20
#endif
      for (int j = 0; j < kVdwNqs - 2; ++j)
        lo_bw += static_cast<int64_t>(vq0 >= knots[j]);
      const int64_t is_ord = static_cast<int64_t>(vq0 == vq0);
      lo_bw = is_ord * lo_bw + (1 - is_ord) * (kVdwNqs - 1);
      const int64_t bw_zero = static_cast<int64_t>(dr_s[k] == 0.0) &
                              static_cast<int64_t>(dg_s[k] == 0.0);
      const int64_t bw_sent =
          at_end & static_cast<int64_t>(lo_bw == kVdwNqs - 1) & bw_zero;
      bw64[k] = bw_sent * (-1) + (1 - bw_sent) * lo_bw;
    }
  }

  for (int k = 0; k < kVdwQ0Tile; ++k)
    bin8_fw[k] = static_cast<int8_t>(fw64[k]);
  if constexpr (ComputeBw) {
    for (int k = 0; k < kVdwQ0Tile; ++k)
      bin8_bw[k] = static_cast<int8_t>(bw64[k]);
  }
}

/* ============================================================================
 * Region 3: vdw_spline_accum (24-entry LUT spline & potential accumulation)
 * ============================================================================
 */
inline int64_t vdw_bin8_to_lo0(int8_t b, int64_t max_lo0) noexcept {
  int64_t lo0 = static_cast<int64_t>(b) - 1;
  if (lo0 < 0)
    lo0 = 0;
  if (lo0 > max_lo0)
    lo0 = max_lo0;
  return lo0;
}

#if defined(__AVX512F__)
struct VdwTab24 {
  __m512d t0, t1, t2;
};

[[gnu::always_inline]] inline VdwTab24 load_tab24(const double *src) noexcept {
  return {_mm512_loadu_pd(src), _mm512_loadu_pd(src + 8),
          _mm512_loadu_pd(src + 16)};
}

[[gnu::always_inline]] inline __m512d lookup_tab24(const VdwTab24 &t,
                                                   __m512i idx) noexcept {
  const __mmask8 m_ge16 =
      _mm512_cmpgt_epi64_mask(idx, _mm512_set1_epi64(15));
  const __m512d lo = _mm512_permutex2var_pd(t.t0, idx, t.t1);
  return _mm512_mask_permutexvar_pd(lo, m_ge16, idx, t.t2);
}

[[gnu::always_inline]] inline __m512i
load_bin8_vec(const int8_t *bin8, __m512i v_max_lo0, __mmask8 &m_sent) noexcept {
  int64_t raw = 0;
  std::memcpy(&raw, bin8, sizeof(raw));
  const __m512i b64 = _mm512_cvtepi8_epi64(_mm_cvtsi64_si128(raw));
  m_sent = _mm512_cmpgt_epi64_mask(_mm512_setzero_si512(), b64);
  __m512i lo0 = _mm512_sub_epi64(b64, _mm512_set1_epi64(1));
  lo0 = _mm512_min_epi64(_mm512_max_epi64(lo0, _mm512_setzero_si512()),
                         v_max_lo0);
  return _mm512_mask_mov_epi64(lo0, m_sent, v_max_lo0);
}
#endif

} // namespace

namespace cp2k::vdw {

double vdw_kernel_b1_full(const double *k0, const double *k1, const double *d0,
                          const double *d1, const double *t_in, double *y_out,
                          double ca, double cb, double cc, double cd,
                          double inv_n) noexcept {
  return vdw_contraction_core<2, false>(k0, k1, d0, d1, t_in, y_out, ca, cb, cc,
                                        cd, inv_n);
}

double vdw_kernel_b1_eo(const double *k0, const double *k1, const double *d0,
                        const double *d1, const double *t_in, double ca,
                        double cb, double cc, double cd) noexcept {
  return vdw_contraction_core<2, true>(k0, k1, d0, d1, t_in, nullptr, ca, cb,
                                       cc, cd, 0.0);
}

double vdw_batch_b2_full(const double *k_tab, const double *d_tab,
                         const int64_t *k_idx, const double *av,
                         const double *bv, const double *cv, const double *dv,
                         const double *t_batch, double *y_batch, int64_t n,
                         double inv_n) noexcept {
  constexpr size_t kPlane = static_cast<size_t>(kVdwNqs) * kVdwNqs;
  double e_acc = 0.0;
  for (int64_t m = 0; m < n; ++m) {
    const size_t ki = static_cast<size_t>(k_idx[m]);
    const double *k0 = k_tab + ki * kPlane;
    const double *d0 = d_tab + ki * kPlane;
    e_acc += vdw_contraction_core<4, false>(
        k0, k0 + kPlane, d0, d0 + kPlane, t_batch + static_cast<size_t>(m) * 4U * kVdwNqs,
        y_batch + static_cast<size_t>(m) * 4U * kVdwNqs, av[m], bv[m], cv[m],
        dv[m], inv_n);
  }
  return e_acc;
}

double vdw_batch_b2_eo(const double *k_tab, const double *d_tab,
                       const int64_t *k_idx, const double *av, const double *bv,
                       const double *cv, const double *dv,
                       const double *t_batch, int64_t n) noexcept {
  constexpr size_t kPlane = static_cast<size_t>(kVdwNqs) * kVdwNqs;
  double e_acc = 0.0;
  for (int64_t m = 0; m < n; ++m) {
    const size_t ki = static_cast<size_t>(k_idx[m]);
    const double *k0 = k_tab + ki * kPlane;
    const double *d0 = d_tab + ki * kPlane;
    e_acc += vdw_contraction_core<4, true>(
        k0, k0 + kPlane, d0, d0 + kPlane, t_batch + static_cast<size_t>(m) * 4U * kVdwNqs,
        nullptr, av[m], bv[m], cv[m], dv[m], 0.0);
  }
  return e_acc;
}

} // namespace cp2k::vdw

extern "C" {

int32_t cp2k_mlir_vdw_get_persist_ws(void) {
  return g_vdw_persist_ws.get();
}

int32_t cp2k_mlir_vdw_get_persist_thetas(void) {
  if (!cp2k_mlir_vdw_get_persist_ws())
    return 0;
  return g_vdw_persist_thetas.get();
}

int32_t cp2k_mlir_vdw_get_batch(void) {
  if (!cp2k_mlir_vdw_get_persist_ws())
    return 1;
  int b = g_vdw_batch.load(std::memory_order_relaxed);
  if (b < 0) {
    b = (cp2k::hpc::parse_env_int("CP2K_VDW_BATCH", 2) == 1) ? 1 : 2;
    g_vdw_batch.store(b, std::memory_order_relaxed);
  }
  return b;
}

void vdw_q0_dyn(int64_t n, double q_cut, double q_min, double Z_ab, double epsr,
                const double *__restrict__ rho, const double *__restrict__ gx,
                const double *__restrict__ gy, const double *__restrict__ gz,
                double *__restrict__ q0, double *__restrict__ dq0_drho,
                double *__restrict__ dq0_dgradrho) {
  if (n <= 0)
    return;
  const int64_t n_vec = (n / kVdwQ0Tile) * kVdwQ0Tile;
  alignas(64) double q_s[kVdwQ0Tile];
  alignas(64) double dr_s[kVdwQ0Tile];
  alignas(64) double dg_s[kVdwQ0Tile];

  for (int64_t i = 0; i < n_vec; i += kVdwQ0Tile) {
    bool active = false;
    for (int k = 0; k < kVdwQ0Tile; ++k)
      active |= !std::isless(rho[i + k], epsr);
    if (!active) {
      for (int k = 0; k < kVdwQ0Tile; ++k) {
        q0[i + k] = q_cut;
        dq0_drho[i + k] = 0.0;
        dq0_dgradrho[i + k] = 0.0;
      }
      continue;
    }
    vdw_q0_tile64(rho + i, gx + i, gy + i, gz + i, q_cut, q_min, Z_ab, epsr,
                  q0 + i, dq0_drho + i, dq0_dgradrho + i);
  }

  const int64_t rem = n - n_vec;
  if (rem > 0) {
    const double pad_r = std::min(0.0, epsr) - 1.0;
    alignas(64) double r_t[kVdwQ0Tile], gx_t[kVdwQ0Tile], gy_t[kVdwQ0Tile],
        gz_t[kVdwQ0Tile];
    for (int64_t k = 0; k < rem; ++k) {
      r_t[k] = rho[n_vec + k];
      gx_t[k] = gx[n_vec + k];
      gy_t[k] = gy[n_vec + k];
      gz_t[k] = gz[n_vec + k];
    }
    for (int64_t k = rem; k < kVdwQ0Tile; ++k) {
      r_t[k] = pad_r;
      gx_t[k] = 0.0;
      gy_t[k] = 0.0;
      gz_t[k] = 0.0;
    }
    vdw_q0_tile64(r_t, gx_t, gy_t, gz_t, q_cut, q_min, Z_ab, epsr, q_s, dr_s,
                  dg_s);
    for (int64_t k = 0; k < rem; ++k) {
      q0[n_vec + k] = q_s[k];
      dq0_drho[n_vec + k] = dr_s[k];
      dq0_dgradrho[n_vec + k] = dg_s[k];
    }
  }
}

void vdw_q0_bin_dyn(int64_t n, int32_t nqs, int32_t compute_bw, double q_cut,
                    double q_min, double Z_ab, double epsr,
                    const double *__restrict__ q_mesh,
                    const double *__restrict__ rho,
                    const double *__restrict__ gx,
                    const double *__restrict__ gy,
                    const double *__restrict__ gz, double *__restrict__ q0,
                    double *__restrict__ dq0_drho,
                    double *__restrict__ dq0_dgradrho,
                    int8_t *__restrict__ bin8_fw,
                    int8_t *__restrict__ bin8_bw) {
  if (n <= 0 || nqs < 2 || nqs > 128)
    return;
  int8_t vac_fw = 0, vac_bw = 0;
  vdw_bin8_point(nqs, q_mesh, q_cut, 0.0, 0.0, vac_fw, vac_bw);

  const int64_t n_vec = (n / kVdwQ0Tile) * kVdwQ0Tile;
  alignas(64) double q_s[kVdwQ0Tile];
  alignas(64) double dr_s[kVdwQ0Tile];
  alignas(64) double dg_s[kVdwQ0Tile];

  auto run_tile = [&](int64_t i, int64_t cnt, const double *r_in,
                      const double *gx_in, const double *gy_in,
                      const double *gz_in) noexcept {
    double *q_dst = (cnt == kVdwQ0Tile) ? (q0 + i) : q_s;
    double *dr_dst =
        (compute_bw != 0 && cnt == kVdwQ0Tile) ? (dq0_drho + i) : dr_s;
    double *dg_dst =
        (compute_bw != 0 && cnt == kVdwQ0Tile) ? (dq0_dgradrho + i) : dg_s;
    vdw_q0_tile64(r_in, gx_in, gy_in, gz_in, q_cut, q_min, Z_ab, epsr, q_dst,
                  dr_dst, dg_dst);
    if (nqs == kVdwNqs && cnt == kVdwQ0Tile) {
      if (compute_bw != 0) {
        vdw_bin8_nqs20_tile64<true>(q_mesh, q_dst, dr_dst, dg_dst, bin8_fw + i,
                                    bin8_bw + i);
      } else {
        vdw_bin8_nqs20_tile64<false>(q_mesh, q_dst, dr_dst, dg_dst, bin8_fw + i,
                                     nullptr);
      }
    } else if (nqs == kVdwNqs) {
      alignas(64) int8_t fw_t[kVdwQ0Tile], bw_t[kVdwQ0Tile];
      if (compute_bw != 0) {
        vdw_bin8_nqs20_tile64<true>(q_mesh, q_dst, dr_dst, dg_dst, fw_t, bw_t);
        for (int64_t k = 0; k < cnt; ++k) {
          bin8_fw[i + k] = fw_t[k];
          bin8_bw[i + k] = bw_t[k];
        }
      } else {
        vdw_bin8_nqs20_tile64<false>(q_mesh, q_dst, dr_dst, dg_dst, fw_t,
                                     nullptr);
        for (int64_t k = 0; k < cnt; ++k)
          bin8_fw[i + k] = fw_t[k];
      }
    } else {
      for (int64_t k = 0; k < cnt; ++k) {
        int8_t fw_b = 0, bw_b = 0;
        vdw_bin8_point(nqs, q_mesh, q_dst[k], dr_dst[k], dg_dst[k], fw_b, bw_b);
        bin8_fw[i + k] = fw_b;
        if (compute_bw != 0)
          bin8_bw[i + k] = bw_b;
      }
    }
    if (cnt != kVdwQ0Tile) {
      for (int64_t k = 0; k < cnt; ++k)
        q0[i + k] = q_dst[k];
      if (compute_bw != 0) {
        for (int64_t k = 0; k < cnt; ++k) {
          dq0_drho[i + k] = dr_dst[k];
          dq0_dgradrho[i + k] = dg_dst[k];
        }
      }
    }
  };

  for (int64_t i = 0; i < n_vec; i += kVdwQ0Tile) {
    bool active = false;
    for (int k = 0; k < kVdwQ0Tile; ++k)
      active |= !std::isless(rho[i + k], epsr);
    if (!active) {
      for (int k = 0; k < kVdwQ0Tile; ++k) {
        q0[i + k] = q_cut;
        bin8_fw[i + k] = vac_fw;
      }
      if (compute_bw != 0) {
        for (int k = 0; k < kVdwQ0Tile; ++k) {
          dq0_drho[i + k] = 0.0;
          dq0_dgradrho[i + k] = 0.0;
          bin8_bw[i + k] = vac_bw;
        }
      }
      continue;
    }
    run_tile(i, kVdwQ0Tile, rho + i, gx + i, gy + i, gz + i);
  }

  const int64_t rem = n - n_vec;
  if (rem > 0) {
    const double pad_r = std::min(0.0, epsr) - 1.0;
    alignas(64) double r_t[kVdwQ0Tile], gx_t[kVdwQ0Tile], gy_t[kVdwQ0Tile],
        gz_t[kVdwQ0Tile];
    for (int64_t k = 0; k < rem; ++k) {
      r_t[k] = rho[n_vec + k];
      gx_t[k] = gx[n_vec + k];
      gy_t[k] = gy[n_vec + k];
      gz_t[k] = gz[n_vec + k];
    }
    for (int64_t k = rem; k < kVdwQ0Tile; ++k) {
      r_t[k] = pad_r;
      gx_t[k] = 0.0;
      gy_t[k] = 0.0;
      gz_t[k] = 0.0;
    }
    run_tile(n_vec, rem, r_t, gx_t, gy_t, gz_t);
  }
}

void vdw_div_hpot_ray(int64_t n, int64_t nyq_x, double c0, double c1,
                      double c2, double b00, double b10, double b20,
                      const double *__restrict__ t0,
                      const double *__restrict__ t1,
                      const double *__restrict__ t2,
                      double *__restrict__ dst) {
  if (n <= 0)
    return;
  const double half_f = static_cast<double>((n - 1) / 2);
  const double n_f = static_cast<double>(n);
  const double nyq_f = static_cast<double>(nyq_x);
  for (int64_t ix = 0; ix < n; ++ix) {
    const double ixf = static_cast<double>(ix);
    double kx = (ixf > half_f) ? (ixf - n_f) : ixf;
    if (kx == nyq_f)
      kx = 0.0;
    const double g0 = std::fma(kx, b00, c0);
    const double g1 = std::fma(kx, b10, c1);
    const double g2 = std::fma(kx, b20, c2);
    const double z0r = t0[2 * ix], z0i = t0[2 * ix + 1];
    const double z1r = t1[2 * ix], z1i = t1[2 * ix + 1];
    const double z2r = t2[2 * ix], z2i = t2[2 * ix + 1];
    const double re = (g0 * z0i + g1 * z1i) + g2 * z2i;
    const double im = ((-g0) * z0r + (-g1) * z1r) + (-g2) * z2r;
    dst[2 * ix] = re;
    dst[2 * ix + 1] = im;
  }
}

void vdw_spline_theta_plane_k2(
    int64_t n_plane, int64_t nqs, int64_t ch0,
    const double *__restrict__ q_mesh24, const double *__restrict__ inv24,
    const double *__restrict__ dq26_24, const double *__restrict__ d2_0_24,
    const double *__restrict__ d2_1_24, const double *__restrict__ q0,
    const double *__restrict__ rho, const int8_t *__restrict__ bin8,
    double *__restrict__ r_pl0, double *__restrict__ r_pl1) {
  if (n_plane <= 0 || nqs < 2 || nqs > 24 || ch0 < 0 || ch0 + 1 >= nqs)
    return;
  const int64_t nqs_m1 = nqs - 1;
  const int64_t max_lo0 = nqs - 2;
  const int64_t ch1 = ch0 + 1;
  const double x_end = q_mesh24[nqs_m1];
  const double val_end1 = (ch1 == nqs_m1) ? 1.0 : 0.0;

  int64_t i = 0;
#if defined(__AVX512F__)
  const VdwTab24 t_q = load_tab24(q_mesh24);
  const VdwTab24 t_inv = load_tab24(inv24);
  const VdwTab24 t_dq26 = load_tab24(dq26_24);
  const VdwTab24 t_d2_0 = load_tab24(d2_0_24);
  const VdwTab24 t_d2_1 = load_tab24(d2_1_24);

  const __m512i v1_i = _mm512_set1_epi64(1);
  const __m512i v_max_lo0 = _mm512_set1_epi64(max_lo0);
  const __m512i v_ch0 = _mm512_set1_epi64(ch0);
  const __m512i v_ch1 = _mm512_set1_epi64(ch1);
  const __m512d v_zero = _mm512_setzero_pd();
  const __m512d v_one = _mm512_set1_pd(1.0);
  const __m512d v_x_end = _mm512_set1_pd(x_end);
  const __m512d v_val_end1 = _mm512_set1_pd(val_end1);

  for (; i + 8 <= n_plane; i += 8) {
    __mmask8 m_sent = 0;
    const __m512i lo0 = load_bin8_vec(bin8 + i, v_max_lo0, m_sent);
    const __m512d vrho = _mm512_loadu_pd(rho + i);
    if (m_sent == __mmask8{0xFF}) {
      _mm512_storeu_pd(r_pl0 + i, _mm512_mul_pd(v_zero, vrho));
      _mm512_storeu_pd(r_pl1 + i, _mm512_mul_pd(v_val_end1, vrho));
      continue;
    }
    const __m512d vq0 = _mm512_loadu_pd(q0 + i);
    const __mmask8 m_end =
        m_sent | (_mm512_cmp_pd_mask(vq0, v_x_end, _CMP_EQ_OQ) &
                  _mm512_cmpeq_epi64_mask(lo0, v_max_lo0));
    if (m_end == __mmask8{0xFF}) {
      _mm512_storeu_pd(r_pl0 + i, _mm512_mul_pd(v_zero, vrho));
      _mm512_storeu_pd(r_pl1 + i, _mm512_mul_pd(v_val_end1, vrho));
      continue;
    }

    const __m512i hi0 = _mm512_add_epi64(lo0, v1_i);
    const __m512d q_lo = lookup_tab24(t_q, lo0);
    const __m512d q_hi = lookup_tab24(t_q, hi0);
    const __m512d inv = lookup_tab24(t_inv, lo0);
    const __m512d c26 = lookup_tab24(t_dq26, lo0);

    const __m512d va = _mm512_mask_mov_pd(
        _mm512_mul_pd(_mm512_sub_pd(q_hi, vq0), inv),
        _mm512_cmp_pd_mask(vq0, q_lo, _CMP_EQ_OQ), v_one);
    const __m512d vb = _mm512_mask_mov_pd(
        _mm512_mul_pd(_mm512_sub_pd(vq0, q_lo), inv),
        _mm512_cmp_pd_mask(vq0, q_hi, _CMP_EQ_OQ), v_one);
    const __m512d vc = _mm512_mul_pd(
        _mm512_sub_pd(_mm512_mul_pd(_mm512_mul_pd(va, va), va), va), c26);
    const __m512d vd = _mm512_mul_pd(
        _mm512_sub_pd(_mm512_mul_pd(_mm512_mul_pd(vb, vb), vb), vb), c26);

    auto eval_ch = [&](const VdwTab24 &t_d2, __m512i v_ch, __m512d v_vend,
                       double *__restrict__ r_out) noexcept {
      const __m512d d2_lo = lookup_tab24(t_d2, lo0);
      const __m512d d2_hi = lookup_tab24(t_d2, hi0);
      const __m512d y_lo =
          _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(lo0, v_ch), v_one);
      const __m512d y_hi =
          _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(hi0, v_ch), v_one);
      const __m512d t1 =
          _mm512_add_pd(_mm512_mul_pd(va, y_lo), _mm512_mul_pd(vb, y_hi));
      const __m512d t2 =
          _mm512_add_pd(_mm512_mul_pd(vc, d2_lo), _mm512_mul_pd(vd, d2_hi));
      const __m512d val =
          _mm512_mask_blend_pd(m_end, _mm512_add_pd(t1, t2), v_vend);
      _mm512_storeu_pd(r_out + i, _mm512_mul_pd(val, vrho));
    };
    eval_ch(t_d2_0, v_ch0, v_zero, r_pl0);
    eval_ch(t_d2_1, v_ch1, v_val_end1, r_pl1);
  }
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX512F__)
#pragma GCC novector
#endif
  for (; i < n_plane; ++i) {
    const double s_rho = rho[i];
    const int8_t b = bin8[i];
    if (b < 0) {
      r_pl0[i] = 0.0 * s_rho;
      r_pl1[i] = val_end1 * s_rho;
      continue;
    }
    const int64_t lo0 = vdw_bin8_to_lo0(b, max_lo0);
    const double s_q0 = q0[i];
    if (s_q0 == x_end && lo0 == max_lo0) {
      r_pl0[i] = 0.0 * s_rho;
      r_pl1[i] = val_end1 * s_rho;
      continue;
    }
    const int64_t hi0 = lo0 + 1;
    const double q_lo = q_mesh24[lo0];
    const double q_hi = q_mesh24[hi0];
    const double inv = inv24[lo0];
    const double c26 = dq26_24[lo0];
    const double sa = (s_q0 == q_lo) ? 1.0 : ((q_hi - s_q0) * inv);
    const double sb = (s_q0 == q_hi) ? 1.0 : ((s_q0 - q_lo) * inv);
    const double sc = ((sa * sa) * sa - sa) * c26;
    const double sd = ((sb * sb) * sb - sb) * c26;

    auto eval_s = [&](const double *d2_buf, int64_t ch) noexcept -> double {
      const double y_lo = (lo0 == ch) ? 1.0 : 0.0;
      const double y_hi = (hi0 == ch) ? 1.0 : 0.0;
      const double t1 = sa * y_lo + sb * y_hi;
      const double t2 = sc * d2_buf[lo0] + sd * d2_buf[hi0];
      return (t1 + t2) * s_rho;
    };
    r_pl0[i] = eval_s(d2_0_24, ch0);
    r_pl1[i] = eval_s(d2_1_24, ch1);
  }
}

void vdw_accum_pot_plane_k2(
    int64_t n_plane, int64_t nqs, int64_t ch0,
    const double *__restrict__ q_mesh24, const double *__restrict__ inv24,
    const double *__restrict__ dq6_24, const double *__restrict__ dq26_24,
    const double *__restrict__ d2_0_24, const double *__restrict__ d2_1_24,
    const double *__restrict__ q0, const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *__restrict__ u_pl0, const double *__restrict__ u_pl1,
    double *__restrict__ potential, double *__restrict__ hpot) {
  if (n_plane <= 0 || nqs < 2 || nqs > 24 || ch0 < 0 || ch0 + 1 >= nqs)
    return;
  const int64_t nqs_m1 = nqs - 1;
  const int64_t max_lo0 = nqs - 2;
  const int64_t ch1 = ch0 + 1;
  const double x_end = q_mesh24[nqs_m1];
  const bool is_last_ch1 = (ch1 == nqs_m1);

  int64_t i = 0;
#if defined(__AVX512F__)
  const VdwTab24 t_q = load_tab24(q_mesh24);
  const VdwTab24 t_inv = load_tab24(inv24);
  const VdwTab24 t_dq6 = load_tab24(dq6_24);
  const VdwTab24 t_dq26 = load_tab24(dq26_24);
  const VdwTab24 t_d2_0 = load_tab24(d2_0_24);
  const VdwTab24 t_d2_1 = load_tab24(d2_1_24);

  const __m512i v1_i = _mm512_set1_epi64(1);
  const __m512i v_max_lo0 = _mm512_set1_epi64(max_lo0);
  const __m512i v_ch0 = _mm512_set1_epi64(ch0);
  const __m512i v_ch1 = _mm512_set1_epi64(ch1);
  const __m512d v_zero = _mm512_setzero_pd();
  const __m512d v_one = _mm512_set1_pd(1.0);
  const __m512d v_three = _mm512_set1_pd(3.0);
  const __m512d v_x_end = _mm512_set1_pd(x_end);

  for (; i + 8 <= n_plane; i += 8) {
    __mmask8 m_sent = 0;
    const __m512i lo0 = load_bin8_vec(bin8 + i, v_max_lo0, m_sent);
    if (m_sent == __mmask8{0xFF}) {
      if (is_last_ch1) {
        _mm512_storeu_pd(potential + i,
                         _mm512_add_pd(_mm512_loadu_pd(potential + i),
                                       _mm512_loadu_pd(u_pl1 + i)));
      }
      continue;
    }

    const __m512d vq0 = _mm512_loadu_pd(q0 + i);
    const __m512d vdr = _mm512_loadu_pd(dq0_drho + i);
    const __m512d vdg = _mm512_loadu_pd(dq0_dgradrho + i);
    const __mmask8 m_qend = _mm512_cmp_pd_mask(vq0, v_x_end, _CMP_EQ_OQ);
    const __mmask8 m_skip =
        m_sent | (m_qend & _mm512_cmpeq_epi64_mask(lo0, v_max_lo0) &
                  _mm512_cmp_pd_mask(vdr, v_zero, _CMP_EQ_OQ) &
                  _mm512_cmp_pd_mask(vdg, v_zero, _CMP_EQ_OQ));
    if (m_skip == __mmask8{0xFF}) {
      if (is_last_ch1) {
        _mm512_storeu_pd(potential + i,
                         _mm512_add_pd(_mm512_loadu_pd(potential + i),
                                       _mm512_loadu_pd(u_pl1 + i)));
      }
      continue;
    }

    const __m512i hi0 = _mm512_add_epi64(lo0, v1_i);
    const __m512d q_lo = lookup_tab24(t_q, lo0);
    const __m512d q_hi = lookup_tab24(t_q, hi0);
    const __m512d inv = lookup_tab24(t_inv, lo0);
    const __m512d dq6v = lookup_tab24(t_dq6, lo0);
    const __m512d c26 = lookup_tab24(t_dq26, lo0);

    const __m512d va = _mm512_mask_mov_pd(
        _mm512_mul_pd(_mm512_sub_pd(q_hi, vq0), inv),
        _mm512_cmp_pd_mask(vq0, q_lo, _CMP_EQ_OQ), v_one);
    const __m512d vb = _mm512_mask_mov_pd(
        _mm512_mul_pd(_mm512_sub_pd(vq0, q_lo), inv),
        _mm512_cmp_pd_mask(vq0, q_hi, _CMP_EQ_OQ), v_one);
    const __m512d a2 = _mm512_mul_pd(va, va);
    const __m512d b2 = _mm512_mul_pd(vb, vb);
    const __m512d vc = _mm512_mul_pd(
        _mm512_sub_pd(_mm512_mul_pd(a2, va), va), c26);
    const __m512d vd = _mm512_mul_pd(
        _mm512_sub_pd(_mm512_mul_pd(b2, vb), vb), c26);
    const __m512d ve = _mm512_mul_pd(
        _mm512_sub_pd(_mm512_mul_pd(v_three, a2), v_one), dq6v);
    const __m512d vf = _mm512_mul_pd(
        _mm512_sub_pd(_mm512_mul_pd(v_three, b2), v_one), dq6v);

    const __mmask8 m_active = static_cast<__mmask8>(~m_skip);
    const __mmask8 m_hpot =
        _mm512_cmp_pd_mask(vq0, v_x_end, _CMP_NEQ_UQ) &
        static_cast<__mmask8>(~m_sent);

    __m512d vpot = _mm512_loadu_pd(potential + i);
    __m512d vhpot = (m_hpot != 0) ? _mm512_loadu_pd(hpot + i) : v_zero;

    auto eval_ch = [&](const VdwTab24 &t_d2, __m512i v_ch, __m512d vu,
                       __m512d &pot_add_out) noexcept {
      const __m512d d2_lo = lookup_tab24(t_d2, lo0);
      const __m512d d2_hi = lookup_tab24(t_d2, hi0);
      const __m512d y_lo =
          _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(lo0, v_ch), v_one);
      const __m512d y_hi =
          _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(hi0, v_ch), v_one);
      const __m512d dp = _mm512_add_pd(
          _mm512_sub_pd(_mm512_mul_pd(_mm512_sub_pd(y_hi, y_lo), inv),
                        _mm512_mul_pd(ve, d2_lo)),
          _mm512_mul_pd(vf, d2_hi));
      const __m512d p = _mm512_add_pd(
          _mm512_add_pd(
              _mm512_add_pd(_mm512_mul_pd(va, y_lo), _mm512_mul_pd(vb, y_hi)),
              _mm512_mul_pd(vc, d2_lo)),
          _mm512_mul_pd(vd, d2_hi));
      pot_add_out =
          _mm512_mul_pd(vu, _mm512_add_pd(p, _mm512_mul_pd(dp, vdr)));
      return dp;
    };

    const __m512d vu0 = _mm512_loadu_pd(u_pl0 + i);
    __m512d pot_add0;
    const __m512d dp0 = eval_ch(t_d2_0, v_ch0, vu0, pot_add0);
    vpot = _mm512_mask_add_pd(vpot, m_active, vpot, pot_add0);
    if (m_hpot != 0) {
      vhpot = _mm512_mask_add_pd(
          vhpot, m_hpot, vhpot,
          _mm512_mul_pd(_mm512_mul_pd(vu0, dp0), vdg));
    }

    const __m512d vu1 = _mm512_loadu_pd(u_pl1 + i);
    __m512d pot_add1;
    const __m512d dp1 = eval_ch(t_d2_1, v_ch1, vu1, pot_add1);
    if (is_last_ch1) {
      const __m512d upd = _mm512_mask_blend_pd(m_skip, pot_add1, vu1);
      _mm512_storeu_pd(potential + i, _mm512_add_pd(vpot, upd));
    } else {
      _mm512_storeu_pd(
          potential + i,
          _mm512_mask_add_pd(vpot, m_active, vpot, pot_add1));
    }
    if (m_hpot != 0) {
      vhpot = _mm512_mask_add_pd(
          vhpot, m_hpot, vhpot,
          _mm512_mul_pd(_mm512_mul_pd(vu1, dp1), vdg));
      _mm512_storeu_pd(hpot + i, vhpot);
    }
  }
#endif

#if defined(__GNUC__) && !defined(__clang__) && defined(__AVX512F__)
#pragma GCC novector
#endif
  for (; i < n_plane; ++i) {
    const int8_t b = bin8[i];
    if (b < 0) {
      if (is_last_ch1)
        potential[i] += u_pl1[i];
      continue;
    }
    const int64_t lo0 = vdw_bin8_to_lo0(b, max_lo0);
    const double s_q0 = q0[i];
    const double s_dr = dq0_drho[i];
    const double s_dg = dq0_dgradrho[i];
    if (s_q0 == x_end && lo0 == max_lo0 && s_dr == 0.0 && s_dg == 0.0) {
      if (is_last_ch1)
        potential[i] += u_pl1[i];
      continue;
    }

    const int64_t hi0 = lo0 + 1;
    const double q_lo = q_mesh24[lo0];
    const double q_hi = q_mesh24[hi0];
    const double inv = inv24[lo0];
    const double dq6v = dq6_24[lo0];
    const double c26 = dq26_24[lo0];
    const double sa = (s_q0 == q_lo) ? 1.0 : ((q_hi - s_q0) * inv);
    const double sb = (s_q0 == q_hi) ? 1.0 : ((s_q0 - q_lo) * inv);
    const double a2 = sa * sa;
    const double b2 = sb * sb;
    const double sc = (a2 * sa - sa) * c26;
    const double sd = (b2 * sb - sb) * c26;
    const double se = (3.0 * a2 - 1.0) * dq6v;
    const double sf = (3.0 * b2 - 1.0) * dq6v;

    const double u0 = u_pl0[i];
    const double u1 = u_pl1[i];
    double pot = potential[i];
    double dps[2];
    const double *d2_bufs[2] = {d2_0_24, d2_1_24};
    const int64_t chs[2] = {ch0, ch1};
    const double us[2] = {u0, u1};
    for (int c = 0; c < 2; ++c) {
      const double d2_lo = d2_bufs[c][lo0];
      const double d2_hi = d2_bufs[c][hi0];
      const double y_lo = (lo0 == chs[c]) ? 1.0 : 0.0;
      const double y_hi = (hi0 == chs[c]) ? 1.0 : 0.0;
      const double dp = (((y_hi - y_lo) * inv) - se * d2_lo) + sf * d2_hi;
      const double p =
          (((sa * y_lo) + (sb * y_hi)) + (sc * d2_lo)) + (sd * d2_hi);
      pot += us[c] * (p + dp * s_dr);
      dps[c] = dp;
    }
    potential[i] = pot;
    if (std::isunordered(s_q0, x_end) || s_q0 != x_end) {
      double hp = hpot[i];
      hp += (u0 * dps[0]) * s_dg;
      hp += (u1 * dps[1]) * s_dg;
      hpot[i] = hp;
    }
  }
}

void cp2k_mlir_vdw_q0(int32_t n, double q_cut, double q_min, double Z_ab,
                      double epsr, const double *rho, const double *gx,
                      const double *gy, const double *gz, double *q0,
                      double *dq0_drho, double *dq0_dgradrho) {
  if (n <= 0)
    return;
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().vdw_q0_calls.fetch_add(1,
                                                     std::memory_order_relaxed);
  vdw_q0_dyn(static_cast<int64_t>(n), q_cut, q_min, Z_ab, epsr, rho, gx, gy, gz,
             q0, dq0_drho, dq0_dgradrho);
}

void cp2k_mlir_vdw_q0_bin(int32_t n, int32_t nqs, int32_t compute_bw,
                          double q_cut, double q_min, double Z_ab, double epsr,
                          const double *q_mesh, const double *rho,
                          const double *gx, const double *gy, const double *gz,
                          double *q0, double *dq0_drho, double *dq0_dgradrho,
                          int8_t *bin8_fw, int8_t *bin8_bw) {
  if (n <= 0 || nqs < 2 || nqs > 128)
    return;
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().vdw_q0_calls.fetch_add(1,
                                                     std::memory_order_relaxed);
  vdw_q0_bin_dyn(static_cast<int64_t>(n), nqs, compute_bw, q_cut, q_min, Z_ab,
                 epsr, q_mesh, rho, gx, gy, gz, q0, dq0_drho, dq0_dgradrho,
                 bin8_fw, bin8_bw);
}

void cp2k_mlir_vdw_rtile_fw_gather(int32_t nx, int32_t nrt, int32_t it,
                                   int32_t bcur, int32_t r_tile,
                                   const double *__restrict__ sbuf_ri,
                                   double *__restrict__ tmp_a_ri) {
  const size_t ch_stride =
      static_cast<size_t>(nrt) * static_cast<size_t>(r_tile) * 2U;
  const size_t x_stride = static_cast<size_t>(bcur) * ch_stride;
  const size_t tile_off =
      static_cast<size_t>(it) * static_cast<size_t>(r_tile) * 2U;
  const int32_t nx4 = (nx / 4) * 4;
  for (int32_t c = 0; c < bcur; ++c) {
    const double *__restrict__ s_c =
        sbuf_ri + static_cast<size_t>(c) * ch_stride + tile_off;
    double *__restrict__ t_c = tmp_a_ri + static_cast<size_t>(c) *
                                              static_cast<size_t>(r_tile) *
                                              static_cast<size_t>(nx) * 2U;
    int32_t ix = 0;
    for (; ix < nx4; ix += 4) {
      const double *__restrict__ s0 =
          s_c + static_cast<size_t>(ix + 0) * x_stride;
      const double *__restrict__ s1 =
          s_c + static_cast<size_t>(ix + 1) * x_stride;
      const double *__restrict__ s2 =
          s_c + static_cast<size_t>(ix + 2) * x_stride;
      const double *__restrict__ s3 =
          s_c + static_cast<size_t>(ix + 3) * x_stride;
      for (int32_t r = 0; r < r_tile; ++r) {
        double *__restrict__ dst =
            t_c + (static_cast<size_t>(r) * static_cast<size_t>(nx) +
                   static_cast<size_t>(ix)) *
                      2U;
        const size_t ro = static_cast<size_t>(r) * 2U;
        dst[0] = s0[ro];
        dst[1] = s0[ro + 1U];
        dst[2] = s1[ro];
        dst[3] = s1[ro + 1U];
        dst[4] = s2[ro];
        dst[5] = s2[ro + 1U];
        dst[6] = s3[ro];
        dst[7] = s3[ro + 1U];
      }
    }
    for (; ix < nx; ++ix) {
      const double *__restrict__ src = s_c + static_cast<size_t>(ix) * x_stride;
      for (int32_t r = 0; r < r_tile; ++r) {
        double *__restrict__ dst =
            t_c + (static_cast<size_t>(r) * static_cast<size_t>(nx) +
                   static_cast<size_t>(ix)) *
                      2U;
        dst[0] = src[static_cast<size_t>(r) * 2U];
        dst[1] = src[static_cast<size_t>(r) * 2U + 1U];
      }
    }
  }
}

size_t cp2k_mlir_vdw_energy_half_workspace_bytes(int64_t nx, int64_t nqs,
                                                 int32_t nthreads) {
  if (nx <= 0 || nqs != kVdwNqs || nthreads <= 0)
    return 0;
  /* Per thread: pair_in + pair_out, each max(l_half, 1) * 4 * nqs doubles. */
  const size_t l_half = static_cast<size_t>(std::max<int64_t>((nx - 1) / 2, 1));
  size_t elems = 0, bytes = 0;
  if (__builtin_mul_overflow(l_half, 2U * 4U * static_cast<size_t>(nqs),
                             &elems) ||
      __builtin_mul_overflow(elems, static_cast<size_t>(nthreads), &elems) ||
      __builtin_mul_overflow(elems, sizeof(double), &bytes))
    return 0;
  return bytes;
}

int32_t cp2k_mlir_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2, double *thetas_h_ri,
    double *workspace, int64_t workspace_elems, double *e_acc_out) {
  constexpr int64_t kMaxKtabPacked = 65536;
  if (nqs != kVdwNqs || nr_points < 1 || nr_points >= kMaxKtabPacked ||
      nx <= 0 || ny <= 0 || nz <= 0 || nz_h <= 0 || nray_alloc < nray_loc)
    return 1;
  /* Caller-owned workspace sized for the current OpenMP team; validated before
   * thetas_h_ri is touched, so a failed call leaves every input unchanged. */
  const int nthr = std::max(cp2k::hpc::omp_max_threads(), 1);
  const size_t ws_bytes =
      cp2k_mlir_vdw_energy_half_workspace_bytes(nx, nqs, nthr);
  if (workspace == nullptr || ws_bytes == 0 || workspace_elems < 0 ||
      static_cast<size_t>(workspace_elems) < ws_bytes / sizeof(double))
    return 3;
  if (nray_loc <= 0) {
    *e_acc_out = 0.0;
    return 0;
  }
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().vdw_energy_calls.fetch_add(
        1, std::memory_order_relaxed);
  }

  const bool even_nx = ((nx & 1) == 0);
  const bool even_nz = ((nz & 1) == 0);
  const int64_t l_half = (nx - 1) / 2;
  const int64_t ny_half = (ny - 1) / 2;
  const int64_t nz_half = nz / 2;
  const int64_t nx_half = nx / 2;
  const double b2_0 = b2[0], b2_1 = b2[1], b2_2 = b2[2];
  const double inv_dk = 1.0 / dk;
  const double dk2_6 = (dk * dk) / 6.0;
  const double nr_points_dk = static_cast<double>(nr_points) * dk;
  const size_t ch_stride =
      static_cast<size_t>(nray_alloc) * static_cast<size_t>(nx) * 2U;
  const size_t k_plane = static_cast<size_t>(kVdwNqs) * kVdwNqs;

  const size_t pair_elems =
      static_cast<size_t>(std::max<int64_t>(l_half, 1)) * 4U * kVdwNqs;

  double e_acc = 0.0;
  int32_t err_flag = 0;

#if defined(_OPENMP)
#pragma omp parallel default(none) num_threads(nthr)                           \
    shared(nx, ny, nz_h, nray_loc, ray_off_loc, nr_points, dk, inv_dk, dk2_6,  \
               nr_points_dk, b2_0, b2_1, b2_2, inv_N, energy_only, kernel,     \
               d2phi_dk2, thetas_h_ri, even_nx, even_nz, l_half, ny_half,      \
               nz_half, nx_half, ch_stride, k_plane, pair_elems, workspace)    \
    reduction(+ : e_acc) reduction(| : err_flag)
#endif
  {
    const int tid = cp2k::hpc::omp_thread_num();
    double *pair_in = workspace + static_cast<size_t>(tid) * 2U * pair_elems;
    double *pair_out = energy_only ? nullptr : (pair_in + pair_elems);

    alignas(64) int64_t k_idx[kVdwPilotBatch];
    alignas(64) double Av[kVdwPilotBatch], Bv[kVdwPilotBatch],
        Cv[kVdwPilotBatch], Dv[kVdwPilotBatch];
    alignas(64) double t0_in[2 * kVdwNqs], t0_out[2 * kVdwNqs];
    alignas(64) double tnyq_in[2 * kVdwNqs], tnyq_out[2 * kVdwNqs];

    int32_t local_err = 0;
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
    for (int64_t iray = 0; iray < nray_loc; ++iray) {
      if (local_err != 0)
        continue;

      double g2_yz = 0.0, w = 1.0;
      compute_ray_yz(ray_off_loc + iray, ny, ny_half, nz_h, nz_half, even_nz,
                     b2_1, b2_2, g2_yz, w);
      const size_t ray_off =
          static_cast<size_t>(iray) * static_cast<size_t>(nx) * 2U;
      pack_ray_outer(thetas_h_ri, ch_stride, ray_off, nx, l_half, even_nx,
                     nx_half, t0_in, pair_in, tnyq_in);

      double e_ray = 0.0, A = 0.0, B = 0.0, C = 0.0, D = 0.0;
      int64_t k_i = 0;

      /* 1. Mode l = 0 */
      local_err =
          compute_spline_weights(std::sqrt(g2_yz), dk, inv_dk, dk2_6,
                                 nr_points_dk, nr_points, k_i, A, B, C, D);
      if (local_err != 0)
        continue;
      {
        const double *K0 = kernel + static_cast<size_t>(k_i) * k_plane;
        const double *D0 = d2phi_dk2 + static_cast<size_t>(k_i) * k_plane;
        e_ray += (!energy_only)
                     ? cp2k::vdw::vdw_kernel_b1_full(
                           K0, K0 + k_plane, D0, D0 + k_plane, t0_in, t0_out, A,
                           B, C, D, inv_N)
                     : cp2k::vdw::vdw_kernel_b1_eo(
                           K0, K0 + k_plane, D0, D0 + k_plane, t0_in, A, B, C,
                           D);
      }

      /* 2. Paired modes l = 1..l_half */
      for (int64_t l0 = 1; l0 <= l_half; l0 += kVdwPilotBatch) {
        const int64_t nb = (l_half - l0 + 1 < kVdwPilotBatch)
                               ? (l_half - l0 + 1)
                               : kVdwPilotBatch;
        for (int64_t m = 0; m < nb; ++m) {
          const double ld = static_cast<double>(l0 + m);
          local_err = compute_spline_weights(
              std::sqrt(ld * ld * b2_0 + g2_yz), dk, inv_dk, dk2_6,
              nr_points_dk, nr_points, k_idx[m], Av[m], Bv[m], Cv[m], Dv[m]);
          if (local_err != 0)
            break;
        }
        if (local_err != 0)
          break;
        const size_t batch_off =
            static_cast<size_t>(l0 - 1) * (4U * kVdwNqs);
        e_ray += (!energy_only)
                     ? cp2k::vdw::vdw_batch_b2_full(
                           kernel, d2phi_dk2, k_idx, Av, Bv, Cv, Dv,
                           pair_in + batch_off, pair_out + batch_off, nb, inv_N)
                     : cp2k::vdw::vdw_batch_b2_eo(kernel, d2phi_dk2, k_idx, Av,
                                                  Bv, Cv, Dv,
                                                  pair_in + batch_off, nb);
      }
      if (local_err != 0)
        continue;

      /* 3. Even-nx Nyquist mode l = nx/2 */
      if (even_nx) {
        const double ld = static_cast<double>(nx_half);
        local_err = compute_spline_weights(std::sqrt(ld * ld * b2_0 + g2_yz),
                                           dk, inv_dk, dk2_6, nr_points_dk,
                                           nr_points, k_i, A, B, C, D);
        if (local_err != 0)
          continue;
        const double *K0 = kernel + static_cast<size_t>(k_i) * k_plane;
        const double *D0 = d2phi_dk2 + static_cast<size_t>(k_i) * k_plane;
        e_ray += (!energy_only)
                     ? cp2k::vdw::vdw_kernel_b1_full(
                           K0, K0 + k_plane, D0, D0 + k_plane, tnyq_in,
                           tnyq_out, A, B, C, D, inv_N)
                     : cp2k::vdw::vdw_kernel_b1_eo(
                           K0, K0 + k_plane, D0, D0 + k_plane, tnyq_in, A, B, C,
                           D);
      }

      e_acc += w * e_ray;

      if (!energy_only) {
        unpack_ray_outer(thetas_h_ri, ch_stride, ray_off, nx, l_half, even_nx,
                         nx_half, t0_out, pair_out, tnyq_out);
      }
    }
    err_flag |= local_err;
  }

  if (err_flag != 0)
    return err_flag;
  *e_acc_out = e_acc;
  return 0;
}

void cp2k_mlir_vdw_div_hpot_accum_tile(int32_t nx, int32_t ny, int32_t nz_h,
                                       int32_t r_tile, int32_t rcur,
                                       int32_t ir0, int32_t ray_off_self,
                                       int32_t nyq_x, int32_t nyq_y,
                                       int32_t nyq_z, const double *b_vec,
                                       double inv_N, const double *tb_ri,
                                       double *div_h_ri) {
  if (nx <= 0 || ny <= 0 || nz_h <= 0 || r_tile <= 0 || rcur <= 0 ||
      rcur > r_tile || ir0 < 0 || ray_off_self < 0 || !b_vec || !tb_ri ||
      !div_h_ri)
    return;
  const double b00 = b_vec[0] * inv_N, b10 = b_vec[1] * inv_N,
               b20 = b_vec[2] * inv_N;
  const double b01 = b_vec[3] * inv_N, b11 = b_vec[4] * inv_N,
               b21 = b_vec[5] * inv_N;
  const double b02 = b_vec[6] * inv_N, b12 = b_vec[7] * inv_N,
               b22 = b_vec[8] * inv_N;
  const int32_t half_y = (ny - 1) / 2;
  const size_t dir_stride =
      static_cast<size_t>(r_tile) * static_cast<size_t>(nx) * 2U;

  for (int32_t r = 0; r < rcur; ++r) {
    const int32_t iray0 = ir0 + r;
    const int32_t g_ray0 = ray_off_self + iray0;
    const int32_t iz_h0 = g_ray0 % nz_h;
    const int32_t iy0 = g_ray0 / nz_h;
    const int32_t ky = (iy0 > half_y) ? (iy0 - ny) : iy0;
    const double ky_eff = static_cast<double>((ky == nyq_y) ? 0 : ky);
    const double kz_eff = static_cast<double>((iz_h0 == nyq_z) ? 0 : iz_h0);
    const double c0 = ky_eff * b01 + kz_eff * b02;
    const double c1 = ky_eff * b11 + kz_eff * b12;
    const double c2 = ky_eff * b21 + kz_eff * b22;

    const double *t0 =
        tb_ri + static_cast<size_t>(r) * static_cast<size_t>(nx) * 2U;
    const double *t1 = t0 + dir_stride;
    const double *t2 = t1 + dir_stride;
    double *dst =
        div_h_ri + static_cast<size_t>(iray0) * static_cast<size_t>(nx) * 2U;
    vdw_div_hpot_ray(nx, nyq_x, c0, c1, c2, b00, b10, b20, t0, t1, t2, dst);
  }
}

void pw_transpose_f64_2d(int64_t nrows, int64_t ncols, const double *src1,
                         const double *src2, int32_t has_src2, int64_t sld,
                         double *dst, int64_t dld, int32_t add_dst) {
  cp2k::pw::pw_transpose_f64_2d(nrows, ncols, src1, src2, has_src2, sld, dst,
                                dld, add_dst);
}

void pw_transpose_c128_2d(int64_t nrows, int64_t ncols, const double *src,
                          int64_t sld, double *dst, int64_t dld) {
  cp2k::pw::pw_transpose_c128_2d(nrows, ncols, src, sld, dst, dld);
}

} // extern "C"
