/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Non-Local vdW-DF Compute Kernels                               */
/*  - Region 1: vdw_energy_packed (b1/b2 full & energy-only contraction)      */
/*  - Region 2: vdw_q0 (64-pt stack-staged q0 + bin8 + vdw_div_hpot_ray)      */
/*  - Region 3: vdw_spline_accum (isolated VdwTab24 LUT + spline/accum)       */
/*----------------------------------------------------------------------------*/
#ifndef QS_DISPERSION_NONLOC_KERNELS_HPP
#define QS_DISPERSION_NONLOC_KERNELS_HPP

#include "common/cp2k_simd_math.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace cp2k::vdw::detail {

inline constexpr int kVdwNqs = 20;
inline constexpr int kVdwPilotBatch = 16;
inline constexpr int kVdwQ0Tile = 64;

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
  auto sum8 = [](const double *p) noexcept -> double {
    const double s0 = (p[0] + p[4]) + (p[2] + p[6]);
    const double s1 = (p[1] + p[5]) + (p[3] + p[7]);
    return s0 + s1;
  };
  return (sum8(p_vec) + sum8(p_vec + 8)) + sum4(p_vec + 16);
}

/* ============================================================================
 * Region 2: vdw_q0 (Dion eqs. 11-12, Soler eq. 5) + 64-pt Stack Staging
 * ============================================================================
 */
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
    const uint64_t eb =
        (a_ok_u ^ 1ULL) | m_sat_u | static_cast<uint64_t>(!ee.is_ok);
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

inline void vdw_q0_dyn_impl(int64_t n, double q_cut, double q_min, double Z_ab,
                            double epsr, const double *__restrict__ rho,
                            const double *__restrict__ gx,
                            const double *__restrict__ gy,
                            const double *__restrict__ gz,
                            double *__restrict__ q0,
                            double *__restrict__ dq0_drho,
                            double *__restrict__ dq0_dgradrho) noexcept {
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

inline void vdw_q0_bin_dyn_impl(
    int64_t n, int32_t nqs, int32_t compute_bw, double q_cut, double q_min,
    double Z_ab, double epsr, const double *__restrict__ q_mesh,
    const double *__restrict__ rho, const double *__restrict__ gx,
    const double *__restrict__ gy, const double *__restrict__ gz,
    double *__restrict__ q0, double *__restrict__ dq0_drho,
    double *__restrict__ dq0_dgradrho, int8_t *__restrict__ bin8_fw,
    int8_t *__restrict__ bin8_bw) noexcept {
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

inline void vdw_div_hpot_ray_impl(int64_t n, int64_t nyq_x, double c0,
                                  double c1, double c2, double b00, double b10,
                                  double b20, const double *__restrict__ t0,
                                  const double *__restrict__ t1,
                                  const double *__restrict__ t2,
                                  double *__restrict__ dst) noexcept {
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
    dst[2 * ix] = (g0 * z0i + g1 * z1i) + g2 * z2i;
    dst[2 * ix + 1] = ((-g0) * z0r + (-g1) * z1r) + (-g2) * z2r;
  }
}

/* ============================================================================
 * Region 3: vdw_spline_accum (Isolated VdwTab24 LUT + Pure C++20 Loops)
 * ============================================================================
 */
struct VdwTab24 {
#if defined(__AVX512F__)
  __m512d t0, t1, t2;

  [[gnu::always_inline]] inline void load(const double *src) noexcept {
    t0 = _mm512_loadu_pd(src);
    t1 = _mm512_loadu_pd(src + 8);
    t2 = _mm512_loadu_pd(src + 16);
  }

  [[gnu::always_inline]] inline void gather8(const int64_t idx[8],
                                             double out[8]) const noexcept {
    const __m512i vidx = _mm512_load_si512(idx);
    const __mmask8 m_ge16 =
        _mm512_cmpgt_epi64_mask(vidx, _mm512_set1_epi64(15));
    const __m512d lo = _mm512_permutex2var_pd(t0, vidx, t1);
    _mm512_store_pd(out, _mm512_mask_permutexvar_pd(lo, m_ge16, vidx, t2));
  }
#else
  double data[24]{};

  inline void load(const double *src) noexcept {
    for (int k = 0; k < 24; ++k)
      data[k] = src[k];
  }

  inline void gather8(const int64_t idx[8], double out[8]) const noexcept {
    for (int k = 0; k < 8; ++k)
      out[k] = data[idx[k]];
  }
#endif
};

inline int64_t vdw_bin8_to_lo0(int8_t b, int64_t max_lo0) noexcept {
  int64_t lo0 = static_cast<int64_t>(b) - 1;
  if (lo0 < 0)
    lo0 = 0;
  if (lo0 > max_lo0)
    lo0 = max_lo0;
  return lo0;
}

inline bool vdw_all_neg8(const int8_t *p) noexcept {
  uint64_t u = 0;
  std::memcpy(&u, p, sizeof(u));
  return (u & 0x8080808080808080ULL) == 0x8080808080808080ULL;
}

inline bool vdw_all_neg64(const int8_t *p) noexcept {
  uint64_t u = 0x8080808080808080ULL;
  for (int k = 0; k < 8; ++k) {
    uint64_t w = 0;
    std::memcpy(&w, p + k * 8, sizeof(w));
    u &= w;
  }
  return u == 0x8080808080808080ULL;
}

inline void vdw_spline_theta_plane_k2_impl(
    int64_t n_plane, int64_t nqs, int64_t ch0,
    const double *__restrict__ q_mesh24, const double *__restrict__ inv24,
    const double *__restrict__ dq26_24, const double *__restrict__ d2_0_24,
    const double *__restrict__ d2_1_24, const double *__restrict__ q0,
    const double *__restrict__ rho, const int8_t *__restrict__ bin8,
    double *__restrict__ r_pl0, double *__restrict__ r_pl1) noexcept {
  if (n_plane <= 0 || nqs < 2 || nqs > 24 || ch0 < 0 || ch0 + 1 >= nqs)
    return;
  const int64_t nqs_m1 = nqs - 1;
  const int64_t max_lo0 = nqs - 2;
  const int64_t ch1 = ch0 + 1;
  const double x_end = q_mesh24[nqs_m1];
  const double val_end1 = (ch1 == nqs_m1) ? 1.0 : 0.0;

  VdwTab24 t_q, t_inv, t_dq26, t_d2_0, t_d2_1;
  t_q.load(q_mesh24);
  t_inv.load(inv24);
  t_dq26.load(dq26_24);
  t_d2_0.load(d2_0_24);
  t_d2_1.load(d2_1_24);

  constexpr int kChunk = kVdwQ0Tile;
  int64_t i = 0;
  for (; i + kChunk <= n_plane; i += kChunk) {
    if (vdw_all_neg64(bin8 + i)) {
      for (int k = 0; k < kChunk; ++k) {
        const double vr = rho[i + k];
        r_pl0[i + k] = 0.0 * vr;
        r_pl1[i + k] = val_end1 * vr;
      }
      continue;
    }

    alignas(64) int64_t lo0[kChunk], hi0[kChunk], sent[kChunk];
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int k = 0; k < kChunk; ++k) {
      const int64_t b = static_cast<int64_t>(bin8[i + k]);
      sent[k] = (b < 0) ? 1 : 0;
      int64_t l = b - 1;
      l = (l < 0) ? 0 : l;
      l = (l > max_lo0) ? max_lo0 : l;
      lo0[k] = l;
      hi0[k] = l + 1;
    }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int base = 0; base < kChunk; base += 8) {
      if (vdw_all_neg8(bin8 + i + base)) {
        for (int k = 0; k < 8; ++k) {
          const int64_t idx = i + base + k;
          const double vr = rho[idx];
          r_pl0[idx] = 0.0 * vr;
          r_pl1[idx] = val_end1 * vr;
        }
        continue;
      }

      alignas(64) double q_lo[8], q_hi[8], inv[8], c26[8];
      alignas(64) double d2_lo0[8], d2_hi0[8], d2_lo1[8], d2_hi1[8];
      t_q.gather8(lo0 + base, q_lo);
      t_q.gather8(hi0 + base, q_hi);
      t_inv.gather8(lo0 + base, inv);
      t_dq26.gather8(lo0 + base, c26);
      t_d2_0.gather8(lo0 + base, d2_lo0);
      t_d2_0.gather8(hi0 + base, d2_hi0);
      t_d2_1.gather8(lo0 + base, d2_lo1);
      t_d2_1.gather8(hi0 + base, d2_hi1);

      for (int k = 0; k < 8; ++k) {
        const int64_t idx = i + base + k;
        const double vq0 = q0[idx];
        const double vr = rho[idx];
        const int64_t l = lo0[base + k];
        const int64_t h = hi0[base + k];
        const uint64_t at_end_u =
            static_cast<uint64_t>(sent[base + k] != 0) |
            (static_cast<uint64_t>(vq0 == x_end) &
             static_cast<uint64_t>(l == max_lo0));

        const double va = cp2k::math::select_bits(vq0 == q_lo[k], 1.0,
                                                  (q_hi[k] - vq0) * inv[k]);
        const double vb = cp2k::math::select_bits(vq0 == q_hi[k], 1.0,
                                                  (vq0 - q_lo[k]) * inv[k]);
        const double vc = ((va * va) * va - va) * c26[k];
        const double vd = ((vb * vb) * vb - vb) * c26[k];

        const double y_lo0 = cp2k::math::select_bits(l == ch0, 1.0, 0.0);
        const double y_hi0 = cp2k::math::select_bits(h == ch0, 1.0, 0.0);
        const double val0 =
            (va * y_lo0 + vb * y_hi0) + (vc * d2_lo0[k] + vd * d2_hi0[k]);
        r_pl0[idx] = cp2k::math::select_bits(at_end_u != 0, 0.0, val0) * vr;

        const double y_lo1 = cp2k::math::select_bits(l == ch1, 1.0, 0.0);
        const double y_hi1 = y_lo0;
        const double val1 =
            (va * y_lo1 + vb * y_hi1) + (vc * d2_lo1[k] + vd * d2_hi1[k]);
        r_pl1[idx] =
            cp2k::math::select_bits(at_end_u != 0, val_end1, val1) * vr;
      }
    }
  }

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14) && defined(__AVX512F__)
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
      return ((sa * y_lo + sb * y_hi) +
              (sc * d2_buf[lo0] + sd * d2_buf[hi0])) *
             s_rho;
    };
    r_pl0[i] = eval_s(d2_0_24, ch0);
    r_pl1[i] = eval_s(d2_1_24, ch1);
  }
}

template <bool IsLastCh1, bool CheckBound>
[[gnu::always_inline]] inline void vdw_accum_subchunk8(
    int64_t i_base, int64_t ch0, int64_t ch1, int64_t max_lo0, double x_end,
    const VdwTab24 &t_q, const VdwTab24 &t_inv, const VdwTab24 &t_dq6,
    const VdwTab24 &t_dq26, const VdwTab24 &t_d2_0, const VdwTab24 &t_d2_1,
    const int64_t *__restrict__ lo0_p, const int64_t *__restrict__ hi0_p,
    const int64_t *__restrict__ sent_p, const double *__restrict__ q0,
    const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *__restrict__ u_pl0, const double *__restrict__ u_pl1,
    double *__restrict__ potential, double *__restrict__ hpot) noexcept {
  if (vdw_all_neg8(bin8 + i_base)) {
    if constexpr (IsLastCh1) {
      for (int k = 0; k < 8; ++k)
        potential[i_base + k] += u_pl1[i_base + k];
    }
    return;
  }

  uint64_t any_dh = 1;
  if constexpr (CheckBound) {
    uint64_t all_sk = 1;
    any_dh = 0;
    for (int k = 0; k < 8; ++k) {
      const int64_t idx = i_base + k;
      const uint64_t s_u = static_cast<uint64_t>(sent_p[k] != 0);
      const double vq0 = q0[idx];
      all_sk &=
          s_u | (static_cast<uint64_t>(vq0 == x_end) &
                 static_cast<uint64_t>(lo0_p[k] == max_lo0) &
                 static_cast<uint64_t>(dq0_drho[idx] == 0.0) &
                 static_cast<uint64_t>(dq0_dgradrho[idx] == 0.0));
      any_dh |= (s_u ^ 1ULL) & static_cast<uint64_t>(!(vq0 == x_end));
    }
    if (all_sk != 0) {
      if constexpr (IsLastCh1) {
        for (int k = 0; k < 8; ++k)
          potential[i_base + k] += u_pl1[i_base + k];
      }
      return;
    }
  }

  alignas(64) double q_lo[8], q_hi[8], inv[8], dq6v[8], c26[8];
  alignas(64) double d2_lo0[8], d2_hi0[8], d2_lo1[8], d2_hi1[8];
  t_q.gather8(lo0_p, q_lo);
  t_q.gather8(hi0_p, q_hi);
  t_inv.gather8(lo0_p, inv);
  t_dq6.gather8(lo0_p, dq6v);
  t_dq26.gather8(lo0_p, c26);
  t_d2_0.gather8(lo0_p, d2_lo0);
  t_d2_0.gather8(hi0_p, d2_hi0);
  t_d2_1.gather8(lo0_p, d2_lo1);
  t_d2_1.gather8(hi0_p, d2_hi1);

  for (int k = 0; k < 8; ++k) {
    const int64_t idx = i_base + k;
    const double vq0 = q0[idx];
    const double vdr = dq0_drho[idx];
    const double vdg = dq0_dgradrho[idx];
    const int64_t l = lo0_p[k];
    const int64_t h = hi0_p[k];
    const uint64_t s_u = static_cast<uint64_t>(sent_p[k] != 0);
    const uint64_t skip_u =
        CheckBound
            ? (s_u | (static_cast<uint64_t>(vq0 == x_end) &
                      static_cast<uint64_t>(l == max_lo0) &
                      static_cast<uint64_t>(vdr == 0.0) &
                      static_cast<uint64_t>(vdg == 0.0)))
            : s_u;
    const uint64_t dh_u =
        CheckBound ? ((s_u ^ 1ULL) & static_cast<uint64_t>(!(vq0 == x_end)))
                   : (s_u ^ 1ULL);

    const double va = cp2k::math::select_bits(vq0 == q_lo[k], 1.0,
                                              (q_hi[k] - vq0) * inv[k]);
    const double vb = cp2k::math::select_bits(vq0 == q_hi[k], 1.0,
                                              (vq0 - q_lo[k]) * inv[k]);
    const double a2 = va * va;
    const double b2 = vb * vb;
    const double vc = (a2 * va - va) * c26[k];
    const double vd = (b2 * vb - vb) * c26[k];
    const double ve = (3.0 * a2 - 1.0) * dq6v[k];
    const double vf = (3.0 * b2 - 1.0) * dq6v[k];

    const double u0 = u_pl0[idx];
    const double u1 = u_pl1[idx];

    const double y_lo0 = cp2k::math::select_bits(l == ch0, 1.0, 0.0);
    const double y_hi0 = cp2k::math::select_bits(h == ch0, 1.0, 0.0);
    const double dp0 =
        (((y_hi0 - y_lo0) * inv[k]) - ve * d2_lo0[k]) + vf * d2_hi0[k];
    const double p0 =
        (((va * y_lo0) + (vb * y_hi0)) + (vc * d2_lo0[k])) + (vd * d2_hi0[k]);
    const double pot_add0 = u0 * (p0 + dp0 * vdr);

    const double y_lo1 = cp2k::math::select_bits(l == ch1, 1.0, 0.0);
    const double y_hi1 = y_lo0;
    const double dp1 =
        (((y_hi1 - y_lo1) * inv[k]) - ve * d2_lo1[k]) + vf * d2_hi1[k];
    const double p1 =
        (((va * y_lo1) + (vb * y_hi1)) + (vc * d2_lo1[k])) + (vd * d2_hi1[k]);
    const double pot_add1 = u1 * (p1 + dp1 * vdr);

    double vpot = potential[idx];
    if constexpr (IsLastCh1) {
      vpot = cp2k::math::select_bits(skip_u == 0, vpot + pot_add0, vpot);
      vpot += cp2k::math::select_bits(skip_u != 0, u1, pot_add1);
    } else {
      vpot = cp2k::math::select_bits(skip_u == 0,
                                     (vpot + pot_add0) + pot_add1, vpot);
    }
    potential[idx] = vpot;

    if (!CheckBound || any_dh != 0) {
      const double vh = hpot[idx];
      const double hp0 = (u0 * dp0) * vdg;
      const double hp1 = (u1 * dp1) * vdg;
      hpot[idx] = cp2k::math::select_bits(dh_u != 0, (vh + hp0) + hp1, vh);
    }
  }
}

template <bool IsLastCh1>
inline void vdw_accum_pot_plane_k2_body(
    int64_t n_plane, int64_t nqs, int64_t ch0,
    const double *__restrict__ q_mesh24, const double *__restrict__ inv24,
    const double *__restrict__ dq6_24, const double *__restrict__ dq26_24,
    const double *__restrict__ d2_0_24, const double *__restrict__ d2_1_24,
    const double *__restrict__ q0, const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *__restrict__ u_pl0, const double *__restrict__ u_pl1,
    double *__restrict__ potential, double *__restrict__ hpot) noexcept {
  const int64_t nqs_m1 = nqs - 1;
  const int64_t max_lo0 = nqs - 2;
  const int64_t ch1 = ch0 + 1;
  const double x_end = q_mesh24[nqs_m1];

  VdwTab24 t_q, t_inv, t_dq6, t_dq26, t_d2_0, t_d2_1;
  t_q.load(q_mesh24);
  t_inv.load(inv24);
  t_dq6.load(dq6_24);
  t_dq26.load(dq26_24);
  t_d2_0.load(d2_0_24);
  t_d2_1.load(d2_1_24);

  constexpr int kChunk = kVdwQ0Tile;
  int64_t i = 0;
  for (; i + kChunk <= n_plane; i += kChunk) {
    if (vdw_all_neg64(bin8 + i)) {
      if constexpr (IsLastCh1) {
        for (int k = 0; k < kChunk; ++k)
          potential[i + k] += u_pl1[i + k];
      }
      continue;
    }

    alignas(64) int64_t lo0[kChunk], hi0[kChunk], sent[kChunk];
    uint64_t any_xe = 0;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
    for (int k = 0; k < kChunk; ++k) {
      const int64_t b = static_cast<int64_t>(bin8[i + k]);
      sent[k] = (b < 0) ? 1 : 0;
      int64_t l = b - 1;
      l = (l < 0) ? 0 : l;
      l = (l > max_lo0) ? max_lo0 : l;
      lo0[k] = l;
      hi0[k] = l + 1;
      any_xe |= static_cast<uint64_t>(q0[i + k] == x_end);
    }

    if (__builtin_expect(any_xe == 0, 1)) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
      for (int base = 0; base < kChunk; base += 8) {
        vdw_accum_subchunk8<IsLastCh1, false>(
            i + base, ch0, ch1, max_lo0, x_end, t_q, t_inv, t_dq6, t_dq26,
            t_d2_0, t_d2_1, lo0 + base, hi0 + base, sent + base, q0, dq0_drho,
            dq0_dgradrho, bin8, u_pl0, u_pl1, potential, hpot);
      }
    } else {
      for (int base = 0; base < kChunk; base += 8) {
        vdw_accum_subchunk8<IsLastCh1, true>(
            i + base, ch0, ch1, max_lo0, x_end, t_q, t_inv, t_dq6, t_dq26,
            t_d2_0, t_d2_1, lo0 + base, hi0 + base, sent + base, q0, dq0_drho,
            dq0_dgradrho, bin8, u_pl0, u_pl1, potential, hpot);
      }
    }
  }

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14) && defined(__AVX512F__)
#pragma GCC novector
#endif
  for (; i < n_plane; ++i) {
    const int8_t b = bin8[i];
    if (b < 0) {
      if constexpr (IsLastCh1)
        potential[i] += u_pl1[i];
      continue;
    }
    const int64_t lo0 = vdw_bin8_to_lo0(b, max_lo0);
    const double s_q0 = q0[i];
    const double s_dr = dq0_drho[i];
    const double s_dg = dq0_dgradrho[i];
    if (s_q0 == x_end && lo0 == max_lo0 && s_dr == 0.0 && s_dg == 0.0) {
      if constexpr (IsLastCh1)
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

inline void vdw_accum_pot_plane_k2_impl(
    int64_t n_plane, int64_t nqs, int64_t ch0,
    const double *__restrict__ q_mesh24, const double *__restrict__ inv24,
    const double *__restrict__ dq6_24, const double *__restrict__ dq26_24,
    const double *__restrict__ d2_0_24, const double *__restrict__ d2_1_24,
    const double *__restrict__ q0, const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *__restrict__ u_pl0, const double *__restrict__ u_pl1,
    double *__restrict__ potential, double *__restrict__ hpot) noexcept {
  if (n_plane <= 0 || nqs < 2 || nqs > 24 || ch0 < 0 || ch0 + 1 >= nqs)
    return;
  if (ch0 + 1 == nqs - 1) {
    vdw_accum_pot_plane_k2_body<true>(
        n_plane, nqs, ch0, q_mesh24, inv24, dq6_24, dq26_24, d2_0_24, d2_1_24,
        q0, dq0_drho, dq0_dgradrho, bin8, u_pl0, u_pl1, potential, hpot);
  } else {
    vdw_accum_pot_plane_k2_body<false>(
        n_plane, nqs, ch0, q_mesh24, inv24, dq6_24, dq26_24, d2_0_24, d2_1_24,
        q0, dq0_drho, dq0_dgradrho, bin8, u_pl0, u_pl1, potential, hpot);
  }
}

} // namespace cp2k::vdw::detail

#endif /* QS_DISPERSION_NONLOC_KERNELS_HPP */
