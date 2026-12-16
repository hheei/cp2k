/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Non-Local vdW-DF Compute Kernels                               */
/*  - Region 1: vdw_energy_packed (b1/b2 full & energy-only contraction)      */
/*  - Region 2: vdw_q0 (direct variable-span q0 + bin8 + vdw_div_hpot_ray)    */
/*  - Region 3: vdw_spline_accum (VdwTab24 LUT + K=2/K=1/int32 splines)       */
/*  - Region 4: plane pack/unpack, X-FFT chunks (cp2k::pw::pw_transpose_*),   */
/*              3D XYZ<->ZYX transposes, and plane combines                   */
/*----------------------------------------------------------------------------*/
#ifndef QS_DISPERSION_NONLOC_KERNELS_HPP
#define QS_DISPERSION_NONLOC_KERNELS_HPP

#include "common/cp2k_simd_math.hpp"
#include "pw/pw_transpose.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__FFTW3)
#include <fftw3.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define CP2K_VDW_NO_FP_CONTRACT [[gnu::optimize("fp-contract=off")]]
#else
#define CP2K_VDW_NO_FP_CONTRACT
#endif

namespace cp2k::vdw {

inline constexpr int kVdwNqs = 20;
inline constexpr int kVdwPilotBatch = 16;
inline constexpr int kVdwQ0Tile = 64;

namespace detail {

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

inline double muladd_compat(double a, double b, double c) noexcept {
#if defined(__FMA__)
  return std::fma(a, b, c);
#else
  return c + a * b;
#endif
}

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
  double sum = 0.0;
  for (int q2 = 0; q2 < kVdwNqs; ++q2) {
    sum += p_vec[q2];
  }
  return sum;
}

/* ============================================================================
 * Region 2: vdw_q0 (Dion eqs. 11-12, Soler eq. 5) + Direct Variable Spans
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

template <int64_t FixedLen, bool WriteDeriv>
inline void vdw_q0_span(int64_t runtime_len, const double *__restrict__ rho,
                        const double *__restrict__ gx,
                        const double *__restrict__ gy,
                        const double *__restrict__ gz, double q_cut,
                        double q_min, double z_ab, double epsr,
                        double *__restrict__ q0_out,
                        double *__restrict__ dr_out,
                        double *__restrict__ dg_out) noexcept {
  const int64_t n = (FixedLen > 0) ? FixedLen : runtime_len;
  const double inv_qcut = 1.0 / q_cut;
  const double neg_zab = -z_ab;

  alignas(64) double av_s[kVdwQ0Tile];
  alignas(64) double dq_dr_s[kVdwQ0Tile];
  alignas(64) double dg_pref_s[kVdwQ0Tile];
  alignas(64) uint64_t edge_s[kVdwQ0Tile];

  // Stage 1: L1-resident density & gradient preprocessing.
  for (int64_t k = 0; k < n; ++k) {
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
    av_s[k] = av;
    if constexpr (WriteDeriv) {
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
      dq_dr_s[k] = dq_dr;
      dg_pref_s[k] = dg_pref;
    }
  }

  // Stage 2: Saturation polynomial + exp/expm1 + branchless edge detection.
  for (int64_t k = 0; k < n; ++k) {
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

    const cp2k::math::ExpExpm1 ee = cp2k::math::exp_expm1_f64(-expon);
    const double vq0_raw = (-q_cut) * ee.expm1_val;
    const double vq0_c = cp2k::math::select_bits(vq0_raw < q_min, q_min, vq0_raw);
    q0_out[k] = cp2k::math::select_bits(m_vac, q_cut, vq0_c);

    if constexpr (WriteDeriv) {
      const double dq_poly = ((1.0 + a_s) * (1.0 + a2)) * ((1.0 + a4) + a8);
      const double dq0_dq = dq_poly * ee.exp_val;
      dr_out[k] = cp2k::math::select_bits(m_vac, 0.0, dq0_dq * dq_dr_s[k]);
      dg_out[k] = cp2k::math::select_bits(m_vac, 0.0, dg_pref_s[k] * dq0_dq);
    }

    const uint64_t m_sat_u = static_cast<uint64_t>(expon >= 35.0) &
                             static_cast<uint64_t>(expon <= 40.0);
    const uint64_t eb =
        (a_ok_u ^ 1ULL) | m_sat_u | static_cast<uint64_t>(!ee.is_ok);
    edge_s[k] = static_cast<uint64_t>(!m_vac) & eb;
  }

  // Cold scalar edge repair (never executed on normal interior points).
  uint64_t any_edge = 0;
  for (int64_t k = 0; k < n; ++k)
    any_edge |= edge_s[k];
  if (__builtin_expect(any_edge != 0, 0)) {
    for (int64_t k = 0; k < n; ++k) {
      if (edge_s[k] != 0) {
        double tmp_dr = 0.0, tmp_dg = 0.0;
        double &dr_r = WriteDeriv ? dr_out[k] : tmp_dr;
        double &dg_r = WriteDeriv ? dg_out[k] : tmp_dg;
        vdw_q0_exact_point(rho[k], gx[k], gy[k], gz[k], q_cut, q_min, z_ab,
                           epsr, q0_out[k], dr_r, dg_r);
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

template <int64_t FixedLen, bool ComputeBw>
inline void vdw_bin8_nqs20_span(
    int64_t runtime_len, const double *__restrict__ q_mesh,
    const double *__restrict__ q0_s, const double *__restrict__ dr_s,
    const double *__restrict__ dg_s, int8_t *__restrict__ bin8_fw,
    int8_t *__restrict__ bin8_bw) noexcept {
  const int64_t n = (FixedLen > 0) ? FixedLen : runtime_len;
  double knots[kVdwNqs - 1];
  for (int k = 0; k < kVdwNqs - 1; ++k)
    knots[k] = q_mesh[k + 1];
  const double q_end = knots[kVdwNqs - 2];

  alignas(64) int64_t fw64[kVdwQ0Tile];
  alignas(64) int64_t bw64[kVdwQ0Tile];

  for (int64_t k = 0; k < n; ++k) {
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

  for (int64_t k = 0; k < n; ++k)
    bin8_fw[k] = static_cast<int8_t>(fw64[k]);
  if constexpr (ComputeBw) {
    for (int64_t k = 0; k < n; ++k)
      bin8_bw[k] = static_cast<int8_t>(bw64[k]);
  }
}

/* ============================================================================
 * Region 3: vdw_spline_accum (Isolated VdwTab24 LUT + Scalar Fallbacks)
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

inline constexpr int kVdwTabW = 4;
inline constexpr int kVdwMaxTabNqs = 128;

inline void vdw_interval_table(int nqs, const double *__restrict__ q_mesh,
                               double *__restrict__ tab) noexcept {
  for (int lo = 0; lo < nqs - 1; ++lo) {
    const double dq = q_mesh[lo + 1] - q_mesh[lo];
    tab[kVdwTabW * lo + 0] = 1.0 / dq;
    tab[kVdwTabW * lo + 1] = dq / 6.0;
    tab[kVdwTabW * lo + 2] = (dq * dq) / 6.0;
    tab[kVdwTabW * lo + 3] = 0.0;
  }
}

inline void vdw_pack_tab24(double dst[24], const double *src, int stride,
                           int n) noexcept {
  std::memset(dst, 0, 24U * sizeof(double));
  for (int k = 0; k < n; ++k)
    dst[k] = src[stride * k];
}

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

template <int K>
CP2K_VDW_NO_FP_CONTRACT inline void vdw_spline_theta_plane_kn_fast(
    int64_t n_plane, int64_t nqs, int64_t ch0,
    const double *__restrict__ q_mesh24, const double *__restrict__ inv24,
    const double *__restrict__ dq26_24, const double *const d2_24[K],
    const double *__restrict__ q0, const double *__restrict__ rho,
    const int8_t *__restrict__ bin8, double *const r_pl[K]) noexcept {
  if (n_plane <= 0 || nqs < K || nqs > 24 || ch0 < 0 || ch0 + K > nqs)
    return;
  const int64_t nqs_m1 = nqs - 1;
  const int64_t max_lo0 = nqs - 2;
  const double x_end = q_mesh24[nqs_m1];
  const double val_end_last = ((ch0 + K - 1) == nqs_m1) ? 1.0 : 0.0;

  VdwTab24 t_q, t_inv, t_dq26, t_d2[K];
  t_q.load(q_mesh24);
  t_inv.load(inv24);
  t_dq26.load(dq26_24);
  for (int c = 0; c < K; ++c)
    t_d2[c].load(d2_24[c]);

  constexpr int kChunk = kVdwQ0Tile;
  int64_t i = 0;
  for (; i + kChunk <= n_plane; i += kChunk) {
    if (vdw_all_neg64(bin8 + i)) {
      for (int k = 0; k < kChunk; ++k) {
        const double vr = rho[i + k];
        for (int c = 0; c < K - 1; ++c)
          r_pl[c][i + k] = 0.0 * vr;
        r_pl[K - 1][i + k] = val_end_last * vr;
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
          for (int c = 0; c < K - 1; ++c)
            r_pl[c][idx] = 0.0 * vr;
          r_pl[K - 1][idx] = val_end_last * vr;
        }
        continue;
      }

      alignas(64) double q_lo[8], q_hi[8], inv[8], c26[8];
      alignas(64) double d2_lo[K][8], d2_hi[K][8];
      t_q.gather8(lo0 + base, q_lo);
      t_q.gather8(hi0 + base, q_hi);
      t_inv.gather8(lo0 + base, inv);
      t_dq26.gather8(lo0 + base, c26);
      for (int c = 0; c < K; ++c) {
        t_d2[c].gather8(lo0 + base, d2_lo[c]);
        t_d2[c].gather8(hi0 + base, d2_hi[c]);
      }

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

        for (int c = 0; c < K; ++c) {
          const int64_t ch = ch0 + c;
          const double y_lo = cp2k::math::select_bits(l == ch, 1.0, 0.0);
          const double y_hi = cp2k::math::select_bits(h == ch, 1.0, 0.0);
          const double val =
              (va * y_lo + vb * y_hi) + (vc * d2_lo[c][k] + vd * d2_hi[c][k]);
          const double end_v = (c == K - 1) ? val_end_last : 0.0;
          r_pl[c][idx] = cp2k::math::select_bits(at_end_u != 0, end_v, val) * vr;
        }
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
      for (int c = 0; c < K - 1; ++c)
        r_pl[c][i] = 0.0 * s_rho;
      r_pl[K - 1][i] = val_end_last * s_rho;
      continue;
    }
    const int64_t lo0 = vdw_bin8_to_lo0(b, max_lo0);
    const double s_q0 = q0[i];
    if (s_q0 == x_end && lo0 == max_lo0) {
      for (int c = 0; c < K - 1; ++c)
        r_pl[c][i] = 0.0 * s_rho;
      r_pl[K - 1][i] = val_end_last * s_rho;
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

    for (int c = 0; c < K; ++c) {
      const int64_t ch = ch0 + c;
      const double y_lo = (lo0 == ch) ? 1.0 : 0.0;
      const double y_hi = (hi0 == ch) ? 1.0 : 0.0;
      r_pl[c][i] = ((sa * y_lo + sb * y_hi) +
                    (sc * d2_24[c][lo0] + sd * d2_24[c][hi0])) *
                   s_rho;
    }
  }
}

template <int K, bool IsLastTop, bool CheckBound>
[[gnu::always_inline]] inline void vdw_accum_subchunk8_kn(
    int64_t i_base, int64_t ch0, int64_t max_lo0, double x_end,
    const VdwTab24 &t_q, const VdwTab24 &t_inv, const VdwTab24 &t_dq6,
    const VdwTab24 &t_dq26, const VdwTab24 t_d2[K],
    const int64_t *__restrict__ lo0_p, const int64_t *__restrict__ hi0_p,
    const int64_t *__restrict__ sent_p, const double *__restrict__ q0,
    const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *const u_pl[K], double *__restrict__ potential,
    double *__restrict__ hpot) noexcept {
  if (vdw_all_neg8(bin8 + i_base)) {
    if constexpr (IsLastTop) {
      for (int k = 0; k < 8; ++k)
        potential[i_base + k] += u_pl[K - 1][i_base + k];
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
      if constexpr (IsLastTop) {
        for (int k = 0; k < 8; ++k)
          potential[i_base + k] += u_pl[K - 1][i_base + k];
      }
      return;
    }
  }

  alignas(64) double q_lo[8], q_hi[8], inv[8], dq6v[8], c26[8];
  alignas(64) double d2_lo[K][8], d2_hi[K][8];
  t_q.gather8(lo0_p, q_lo);
  t_q.gather8(hi0_p, q_hi);
  t_inv.gather8(lo0_p, inv);
  t_dq6.gather8(lo0_p, dq6v);
  t_dq26.gather8(lo0_p, c26);
  for (int c = 0; c < K; ++c) {
    t_d2[c].gather8(lo0_p, d2_lo[c]);
    t_d2[c].gather8(hi0_p, d2_hi[c]);
  }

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

    double pot_acc = 0.0;
    double hp_acc = 0.0;
    double u_last = 0.0;
    for (int c = 0; c < K; ++c) {
      const int64_t ch = ch0 + c;
      const double uc = u_pl[c][idx];
      if (c == K - 1)
        u_last = uc;
      const double y_lo = cp2k::math::select_bits(l == ch, 1.0, 0.0);
      const double y_hi = cp2k::math::select_bits(h == ch, 1.0, 0.0);
      const double dp =
          (((y_hi - y_lo) * inv[k]) - ve * d2_lo[c][k]) + vf * d2_hi[c][k];
      const double p =
          (((va * y_lo) + (vb * y_hi)) + (vc * d2_lo[c][k])) +
          (vd * d2_hi[c][k]);
      pot_acc += uc * (p + dp * vdr);
      hp_acc += (uc * dp) * vdg;
    }

    const double vpot = potential[idx];
    if constexpr (IsLastTop) {
      potential[idx] =
          vpot + cp2k::math::select_bits(skip_u != 0, u_last, pot_acc);
    } else {
      potential[idx] =
          cp2k::math::select_bits(skip_u == 0, vpot + pot_acc, vpot);
    }

    if (!CheckBound || any_dh != 0) {
      const double vh = hpot[idx];
      hpot[idx] = cp2k::math::select_bits(dh_u != 0, vh + hp_acc, vh);
    }
  }
}

template <int K, bool IsLastTop>
CP2K_VDW_NO_FP_CONTRACT inline void vdw_accum_pot_plane_kn_body(
    int64_t n_plane, int64_t nqs, int64_t ch0,
    const double *__restrict__ q_mesh24, const double *__restrict__ inv24,
    const double *__restrict__ dq6_24, const double *__restrict__ dq26_24,
    const double *const d2_24[K], const double *__restrict__ q0,
    const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *const u_pl[K], double *__restrict__ potential,
    double *__restrict__ hpot) noexcept {
  const int64_t nqs_m1 = nqs - 1;
  const int64_t max_lo0 = nqs - 2;
  const double x_end = q_mesh24[nqs_m1];

  VdwTab24 t_q, t_inv, t_dq6, t_dq26, t_d2[K];
  t_q.load(q_mesh24);
  t_inv.load(inv24);
  t_dq6.load(dq6_24);
  t_dq26.load(dq26_24);
  for (int c = 0; c < K; ++c)
    t_d2[c].load(d2_24[c]);

  constexpr int kChunk = kVdwQ0Tile;
  int64_t i = 0;
  for (; i + kChunk <= n_plane; i += kChunk) {
    if (vdw_all_neg64(bin8 + i)) {
      if constexpr (IsLastTop) {
        for (int k = 0; k < kChunk; ++k)
          potential[i + k] += u_pl[K - 1][i + k];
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
        vdw_accum_subchunk8_kn<K, IsLastTop, false>(
            i + base, ch0, max_lo0, x_end, t_q, t_inv, t_dq6, t_dq26, t_d2,
            lo0 + base, hi0 + base, sent + base, q0, dq0_drho, dq0_dgradrho,
            bin8, u_pl, potential, hpot);
      }
    } else {
      for (int base = 0; base < kChunk; base += 8) {
        vdw_accum_subchunk8_kn<K, IsLastTop, true>(
            i + base, ch0, max_lo0, x_end, t_q, t_inv, t_dq6, t_dq26, t_d2,
            lo0 + base, hi0 + base, sent + base, q0, dq0_drho, dq0_dgradrho,
            bin8, u_pl, potential, hpot);
      }
    }
  }

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 14) && defined(__AVX512F__)
#pragma GCC novector
#endif
  for (; i < n_plane; ++i) {
    const int8_t b = bin8[i];
    if (b < 0) {
      if constexpr (IsLastTop)
        potential[i] += u_pl[K - 1][i];
      continue;
    }
    const int64_t lo0 = vdw_bin8_to_lo0(b, max_lo0);
    const double s_q0 = q0[i];
    const double s_dr = dq0_drho[i];
    const double s_dg = dq0_dgradrho[i];
    if (s_q0 == x_end && lo0 == max_lo0 && s_dr == 0.0 && s_dg == 0.0) {
      if constexpr (IsLastTop)
        potential[i] += u_pl[K - 1][i];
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

    double pot = potential[i];
    double dps[K];
    double us[K];
    for (int c = 0; c < K; ++c) {
      const int64_t ch = ch0 + c;
      const double d2_lo = d2_24[c][lo0];
      const double d2_hi = d2_24[c][hi0];
      const double y_lo = (lo0 == ch) ? 1.0 : 0.0;
      const double y_hi = (hi0 == ch) ? 1.0 : 0.0;
      const double dp = (((y_hi - y_lo) * inv) - se * d2_lo) + sf * d2_hi;
      const double p =
          (((sa * y_lo) + (sb * y_hi)) + (sc * d2_lo)) + (sd * d2_hi);
      us[c] = u_pl[c][i];
      pot += us[c] * (p + dp * s_dr);
      dps[c] = dp;
    }
    potential[i] = pot;
    if (std::isunordered(s_q0, x_end) || s_q0 != x_end) {
      double hp = hpot[i];
      for (int c = 0; c < K; ++c)
        hp += (us[c] * dps[c]) * s_dg;
      hpot[i] = hp;
    }
  }
}

template <int K>
CP2K_VDW_NO_FP_CONTRACT inline void vdw_spline_theta_kn_scalar(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *const d2y_chs[K], const double *__restrict__ tab,
    const double *__restrict__ q0, const double *__restrict__ rho,
    const int8_t *__restrict__ bin8, double *const r_pls[K]) noexcept {
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const double val_end_last = ((ch0 + K - 1) == nqs - 1) ? 1.0 : 0.0;
  for (int i = 0; i < n_plane; ++i) {
    const int bin = bin8[i];
    if (bin < 0) {
      for (int c = 0; c < K - 1; ++c)
        r_pls[c][i] = 0.0 * rho[i];
      r_pls[K - 1][i] = val_end_last * rho[i];
      continue;
    }
    const int lo0 = static_cast<int>(vdw_bin8_to_lo0(bin8[i], max_lo0));
    const double q0_val = q0[i];
    if (q0_val == x_end && lo0 == max_lo0) {
      for (int c = 0; c < K - 1; ++c)
        r_pls[c][i] = 0.0 * rho[i];
      r_pls[K - 1][i] = val_end_last * rho[i];
      continue;
    }
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double inv = tab[kVdwTabW * lo0 + 0];
    const double c26 = tab[kVdwTabW * lo0 + 2];
    const double a = (q0_val == q_lo) ? 1.0 : (q_hi - q0_val) * inv;
    const double b = (q0_val == q_hi) ? 1.0 : (q0_val - q_lo) * inv;
    const double c = ((a * a) * a - a) * c26;
    const double d = ((b * b) * b - b) * c26;
    const double rv = rho[i];
    for (int k = 0; k < K; ++k) {
      const int ch = ch0 + k;
      const double y_lo = (ch == lo0) ? 1.0 : 0.0;
      const double y_hi = (ch == hi0) ? 1.0 : 0.0;
      const double val = (a * y_lo + b * y_hi) +
                         (c * d2y_chs[k][lo0] + d * d2y_chs[k][hi0]);
      r_pls[k][i] = val * rv;
    }
  }
}

template <int K>
CP2K_VDW_NO_FP_CONTRACT inline void vdw_accum_pot_kn_scalar(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *const d2y_chs[K], const double *__restrict__ tab,
    const double *__restrict__ q0, const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *const u_pls[K], double *__restrict__ potential,
    double *__restrict__ hpot) noexcept {
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const bool is_last_top = ((ch0 + K - 1) == nqs - 1);
  for (int i = 0; i < n_plane; ++i) {
    const int bin = bin8[i];
    if (bin < 0) {
      if (is_last_top)
        potential[i] = potential[i] + u_pls[K - 1][i];
      continue;
    }
    const int lo0 = static_cast<int>(vdw_bin8_to_lo0(bin8[i], max_lo0));
    const double q0_val = q0[i];
    const double dr = dq0_drho[i];
    const double dg = dq0_dgradrho[i];
    if (q0_val == x_end && lo0 == max_lo0 && dr == 0.0 && dg == 0.0) {
      if (is_last_top)
        potential[i] = potential[i] + u_pls[K - 1][i];
      continue;
    }
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double inv = tab[kVdwTabW * lo0 + 0];
    const double dq_6 = tab[kVdwTabW * lo0 + 1];
    const double c26 = tab[kVdwTabW * lo0 + 2];
    const double a = (q0_val == q_lo) ? 1.0 : (q_hi - q0_val) * inv;
    const double b = (q0_val == q_hi) ? 1.0 : (q0_val - q_lo) * inv;
    const double a2 = a * a;
    const double b2 = b * b;
    const double c = (a2 * a - a) * c26;
    const double d = (b2 * b - b) * c26;
    const double e = (3.0 * a2 - 1.0) * dq_6;
    const double f = (3.0 * b2 - 1.0) * dq_6;

    double pot = potential[i];
    double dps[K], us[K];
    for (int k = 0; k < K; ++k) {
      const int ch = ch0 + k;
      const double y_lo = (ch == lo0) ? 1.0 : 0.0;
      const double y_hi = (ch == hi0) ? 1.0 : 0.0;
      const double d2_lo = d2y_chs[k][lo0];
      const double d2_hi = d2y_chs[k][hi0];
      const double dP_dq0 = (((y_hi - y_lo) * inv) - e * d2_lo) + f * d2_hi;
      const double P = (((a * y_lo) + (b * y_hi)) + (c * d2_lo)) + (d * d2_hi);
      us[k] = u_pls[k][i];
      pot = pot + us[k] * (P + dP_dq0 * dr);
      dps[k] = dP_dq0;
    }
    potential[i] = pot;

    if (q0_val != x_end) {
      double hp = hpot[i];
      for (int k = 0; k < K; ++k)
        hp = hp + (us[k] * dps[k]) * dg;
      hpot[i] = hp;
    }
  }
}

inline void vdw_transpose_3d_driver(int nx_loc, int ny, int nz,
                                    const double *__restrict__ src1,
                                    const double *__restrict__ src2,
                                    double *__restrict__ dst, bool to_zyx,
                                    int add_dst) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0)
    return;
  const size_t nxy = static_cast<size_t>(nx_loc) * static_cast<size_t>(ny);
  const size_t nyz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
  const int64_t nrows = to_zyx ? nx_loc : nz;
  const int64_t ncols = to_zyx ? nz : nx_loc;
  const int64_t sld = static_cast<int64_t>(to_zyx ? nxy : nyz);
  const int64_t dld = static_cast<int64_t>(to_zyx ? nyz : nxy);
  const size_t s_ystride = static_cast<size_t>(to_zyx ? nx_loc : nz);
  const size_t d_ystride = static_cast<size_t>(to_zyx ? nz : nx_loc);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (static_cast<size_t>(nx_loc) * nyz >= 16384U)
#endif
  for (int iy = 0; iy < ny; ++iy) {
    const double *s2_y =
        (src2 != nullptr) ? (src2 + static_cast<size_t>(iy) * s_ystride) : nullptr;
    cp2k::pw::pw_transpose_f64_2d(
        nrows, ncols, src1 + static_cast<size_t>(iy) * s_ystride, s2_y,
        static_cast<int32_t>(src2 != nullptr), sld,
        dst + static_cast<size_t>(iy) * d_ystride, dld,
        static_cast<int32_t>(add_dst));
  }
}

inline void vdw_transpose_3d_driver3(
    int nx_loc, int ny, int nz, const double *__restrict__ s0,
    const double *__restrict__ s1, const double *__restrict__ s2,
    double *__restrict__ d0, double *__restrict__ d1, double *__restrict__ d2,
    bool to_zyx, int add_dst) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0)
    return;
  const size_t nxy = static_cast<size_t>(nx_loc) * static_cast<size_t>(ny);
  const size_t nyz = static_cast<size_t>(ny) * static_cast<size_t>(nz);
  const int64_t nrows = to_zyx ? nx_loc : nz;
  const int64_t ncols = to_zyx ? nz : nx_loc;
  const int64_t sld = static_cast<int64_t>(to_zyx ? nxy : nyz);
  const int64_t dld = static_cast<int64_t>(to_zyx ? nyz : nxy);
  const size_t s_ystride = static_cast<size_t>(to_zyx ? nx_loc : nz);
  const size_t d_ystride = static_cast<size_t>(to_zyx ? nz : nx_loc);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (static_cast<size_t>(nx_loc) * nyz >= 8192U)
#endif
  for (int iy = 0; iy < ny; ++iy) {
    const size_t sy = static_cast<size_t>(iy) * s_ystride;
    const size_t dy = static_cast<size_t>(iy) * d_ystride;
    if (s0 && d0)
      cp2k::pw::pw_transpose_f64_2d(nrows, ncols, s0 + sy, nullptr, 0, sld,
                                    d0 + dy, dld, add_dst);
    if (s1 && d1)
      cp2k::pw::pw_transpose_f64_2d(nrows, ncols, s1 + sy, nullptr, 0, sld,
                                    d1 + dy, dld, add_dst);
    if (s2 && d2)
      cp2k::pw::pw_transpose_f64_2d(nrows, ncols, s2 + sy, nullptr, 0, sld,
                                    d2 + dy, dld, add_dst);
  }
}

} // namespace detail

/* ============================================================================
 * Public Internal C++20 Kernels (called by qs_dispersion_nonloc_ops.cpp & tests)
 * ============================================================================
 */
inline double vdw_kernel_b1_full(const double *k0, const double *k1,
                                 const double *d0, const double *d1,
                                 const double *t_in, double *y_out, double ca,
                                 double cb, double cc, double cd,
                                 double inv_n) noexcept {
  return detail::vdw_contraction_core<2, false>(k0, k1, d0, d1, t_in, y_out, ca,
                                                cb, cc, cd, inv_n);
}

inline double vdw_kernel_b1_eo(const double *k0, const double *k1,
                               const double *d0, const double *d1,
                               const double *t_in, double ca, double cb,
                               double cc, double cd) noexcept {
  return detail::vdw_contraction_core<2, true>(k0, k1, d0, d1, t_in, nullptr,
                                               ca, cb, cc, cd, 0.0);
}

inline double vdw_batch_b2_full(const double *k_tab, const double *d_tab,
                                const int64_t *k_idx, const double *av,
                                const double *bv, const double *cv,
                                const double *dv, const double *t_batch,
                                double *y_batch, int64_t n,
                                double inv_n) noexcept {
  constexpr size_t kPlane = static_cast<size_t>(kVdwNqs) * kVdwNqs;
  double e_acc = 0.0;
  for (int64_t m = 0; m < n; ++m) {
    const size_t ki = static_cast<size_t>(k_idx[m]);
    const double *k0 = k_tab + ki * kPlane;
    const double *d0 = d_tab + ki * kPlane;
    e_acc += detail::vdw_contraction_core<4, false>(
        k0, k0 + kPlane, d0, d0 + kPlane,
        t_batch + static_cast<size_t>(m) * 4U * kVdwNqs,
        y_batch + static_cast<size_t>(m) * 4U * kVdwNqs, av[m], bv[m], cv[m],
        dv[m], inv_n);
  }
  return e_acc;
}

inline double vdw_batch_b2_eo(const double *k_tab, const double *d_tab,
                              const int64_t *k_idx, const double *av,
                              const double *bv, const double *cv,
                              const double *dv, const double *t_batch,
                              int64_t n) noexcept {
  constexpr size_t kPlane = static_cast<size_t>(kVdwNqs) * kVdwNqs;
  double e_acc = 0.0;
  for (int64_t m = 0; m < n; ++m) {
    const size_t ki = static_cast<size_t>(k_idx[m]);
    const double *k0 = k_tab + ki * kPlane;
    const double *d0 = d_tab + ki * kPlane;
    e_acc += detail::vdw_contraction_core<4, true>(
        k0, k0 + kPlane, d0, d0 + kPlane,
        t_batch + static_cast<size_t>(m) * 4U * kVdwNqs, nullptr, av[m], bv[m],
        cv[m], dv[m], 0.0);
  }
  return e_acc;
}

inline void vdw_q0(int64_t n, double q_cut, double q_min, double z_ab,
                   double epsr, const double *__restrict__ rho,
                   const double *__restrict__ gx,
                   const double *__restrict__ gy,
                   const double *__restrict__ gz, double *__restrict__ q0,
                   double *__restrict__ dq0_drho,
                   double *__restrict__ dq0_dgradrho) noexcept {
  if (n <= 0)
    return;
  int64_t i = 0;
  for (; i + kVdwQ0Tile <= n; i += kVdwQ0Tile) {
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
    detail::vdw_q0_span<kVdwQ0Tile, true>(
        kVdwQ0Tile, rho + i, gx + i, gy + i, gz + i, q_cut, q_min, z_ab, epsr,
        q0 + i, dq0_drho + i, dq0_dgradrho + i);
  }
  const int64_t rem = n - i;
  if (rem > 0) {
    detail::vdw_q0_span<0, true>(rem, rho + i, gx + i, gy + i, gz + i, q_cut,
                                 q_min, z_ab, epsr, q0 + i, dq0_drho + i,
                                 dq0_dgradrho + i);
  }
}

inline void vdw_q0_bin(int64_t n, int32_t nqs, int32_t compute_bw, double q_cut,
                       double q_min, double z_ab, double epsr,
                       const double *__restrict__ q_mesh,
                       const double *__restrict__ rho,
                       const double *__restrict__ gx,
                       const double *__restrict__ gy,
                       const double *__restrict__ gz, double *__restrict__ q0,
                       double *__restrict__ dq0_drho,
                       double *__restrict__ dq0_dgradrho,
                       int8_t *__restrict__ bin8_fw,
                       int8_t *__restrict__ bin8_bw) noexcept {
  if (n <= 0 || nqs < 2 || nqs > 128)
    return;
  int8_t vac_fw = 0, vac_bw = 0;
  detail::vdw_bin8_point(nqs, q_mesh, q_cut, 0.0, 0.0, vac_fw, vac_bw);

  auto run_span = [&](auto fixed_tag, int64_t i, int64_t len) noexcept {
    constexpr int64_t kFixed = decltype(fixed_tag)::value;
    if (compute_bw != 0) {
      detail::vdw_q0_span<kFixed, true>(len, rho + i, gx + i, gy + i, gz + i,
                                        q_cut, q_min, z_ab, epsr, q0 + i,
                                        dq0_drho + i, dq0_dgradrho + i);
      if (nqs == kVdwNqs) {
        detail::vdw_bin8_nqs20_span<kFixed, true>(
            len, q_mesh, q0 + i, dq0_drho + i, dq0_dgradrho + i, bin8_fw + i,
            bin8_bw + i);
      } else {
        for (int64_t k = 0; k < len; ++k) {
          detail::vdw_bin8_point(nqs, q_mesh, q0[i + k], dq0_drho[i + k],
                                 dq0_dgradrho[i + k], bin8_fw[i + k],
                                 bin8_bw[i + k]);
        }
      }
    } else {
      detail::vdw_q0_span<kFixed, false>(len, rho + i, gx + i, gy + i, gz + i,
                                         q_cut, q_min, z_ab, epsr, q0 + i,
                                         nullptr, nullptr);
      if (nqs == kVdwNqs) {
        detail::vdw_bin8_nqs20_span<kFixed, false>(len, q_mesh, q0 + i, nullptr,
                                                   nullptr, bin8_fw + i,
                                                   nullptr);
      } else {
        for (int64_t k = 0; k < len; ++k) {
          int8_t bw_tmp = 0;
          detail::vdw_bin8_point(nqs, q_mesh, q0[i + k], 0.0, 0.0,
                                 bin8_fw[i + k], bw_tmp);
        }
      }
    }
  };

  int64_t i = 0;
  for (; i + kVdwQ0Tile <= n; i += kVdwQ0Tile) {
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
    run_span(std::integral_constant<int64_t, kVdwQ0Tile>{}, i, kVdwQ0Tile);
  }
  const int64_t rem = n - i;
  if (rem > 0)
    run_span(std::integral_constant<int64_t, 0>{}, i, rem);
}

inline void vdw_div_hpot_ray(int64_t n, int64_t nyq_x, double c0, double c1,
                             double c2, double b00, double b10, double b20,
                             const double *__restrict__ t0,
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

inline void vdw_matvec_b2(int nqs, const double *__restrict__ kernel,
                          const double *__restrict__ t1_re,
                          const double *__restrict__ t1_im,
                          const double *__restrict__ t2_re,
                          const double *__restrict__ t2_im,
                          double *__restrict__ u1_re,
                          double *__restrict__ u1_im,
                          double *__restrict__ u2_re,
                          double *__restrict__ u2_im) noexcept {
  for (int q2 = 0; q2 < nqs; ++q2) {
    double s1_re = 0.0, s1_im = 0.0, s2_re = 0.0, s2_im = 0.0;
    for (int q1 = 0; q1 < nqs; ++q1) {
      const double k = kernel[static_cast<size_t>(nqs) * q1 + q2];
      s1_re = detail::muladd_compat(k, t1_re[q1], s1_re);
      s1_im = detail::muladd_compat(k, t1_im[q1], s1_im);
      s2_re = detail::muladd_compat(k, t2_re[q1], s2_re);
      s2_im = detail::muladd_compat(k, t2_im[q1], s2_im);
    }
    u1_re[q2] = s1_re;
    u1_im[q2] = s1_im;
    u2_re[q2] = s2_re;
    u2_im[q2] = s2_im;
  }
}

inline void vdw_matvec_b1(int nqs, const double *__restrict__ kernel,
                          const double *__restrict__ t_re,
                          const double *__restrict__ t_im,
                          double *__restrict__ u_re,
                          double *__restrict__ u_im) noexcept {
  for (int q2 = 0; q2 < nqs; ++q2) {
    double s_re = 0.0, s_im = 0.0;
    for (int q1 = 0; q1 < nqs; ++q1) {
      const double k = kernel[static_cast<size_t>(nqs) * q1 + q2];
      s_re = detail::muladd_compat(k, t_re[q1], s_re);
      s_im = detail::muladd_compat(k, t_im[q1], s_im);
    }
    u_re[q2] = s_re;
    u_im[q2] = s_im;
  }
}

CP2K_VDW_NO_FP_CONTRACT inline void vdw_interp_kernel(
    int n, double a, double b, double c, double d,
    const double *__restrict__ k_lo, const double *__restrict__ k_hi,
    const double *__restrict__ d2_lo, const double *__restrict__ d2_hi,
    double *__restrict__ out) noexcept {
  for (int i = 0; i < n; ++i) {
    out[i] = detail::muladd_compat(b, k_hi[i], a * k_lo[i]) +
             detail::muladd_compat(d, d2_hi[i], c * d2_lo[i]);
  }
}

CP2K_VDW_NO_FP_CONTRACT inline void vdw_spline_theta_plane(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *__restrict__ d2y_ch, const double *__restrict__ q0,
    const double *__restrict__ rho, const int *__restrict__ spline_bin,
    double *__restrict__ r_pl) noexcept {
  if (n_plane <= 0 || nqs < 2)
    return;
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const double val_end = (ch0 == nqs - 1) ? 1.0 : 0.0;
  for (int i = 0; i < n_plane; ++i) {
    int lo0 = spline_bin[i] - 1;
    if (lo0 < 0)
      lo0 = 0;
    if (lo0 > max_lo0)
      lo0 = max_lo0;
    const double q0_val = q0[i];
    if (q0_val == x_end && lo0 == max_lo0) {
      r_pl[i] = val_end * rho[i];
      continue;
    }
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double dx = q_hi - q_lo;
    const double c_const = (dx * dx) / 6.0;
    const double a = (q_hi - q0_val) / dx;
    const double b = (q0_val - q_lo) / dx;
    const double c = ((a * a) * a - a) * c_const;
    const double d = ((b * b) * b - b) * c_const;
    const double y_lo = (ch0 == lo0) ? 1.0 : 0.0;
    const double y_hi = (ch0 == hi0) ? 1.0 : 0.0;
    const double val =
        (a * y_lo + b * y_hi) + (c * d2y_ch[lo0] + d * d2y_ch[hi0]);
    r_pl[i] = val * rho[i];
  }
}

CP2K_VDW_NO_FP_CONTRACT inline void vdw_accum_pot_plane(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *__restrict__ d2y_ch, const double *__restrict__ q0,
    const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho,
    const int *__restrict__ spline_bin, const double *__restrict__ u_pl,
    double *__restrict__ potential, double *__restrict__ hpot) noexcept {
  if (n_plane <= 0 || nqs < 2)
    return;
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const int is_last_ch = (ch0 == nqs - 1);
  for (int i = 0; i < n_plane; ++i) {
    const double u_val = u_pl[i];
    int lo0 = spline_bin[i] - 1;
    if (lo0 < 0)
      lo0 = 0;
    if (lo0 > max_lo0)
      lo0 = max_lo0;
    const double q0_val = q0[i];
    const double dr = dq0_drho[i];
    const double dg = dq0_dgradrho[i];
    if (q0_val == x_end && lo0 == max_lo0 && dr == 0.0 && dg == 0.0) {
      if (is_last_ch)
        potential[i] = potential[i] + u_val;
      continue;
    }
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double dq = q_hi - q_lo;
    const double dq_6 = dq / 6.0;
    const double a = (q_hi - q0_val) / dq;
    const double b = (q0_val - q_lo) / dq;
    const double a2 = a * a;
    const double b2 = b * b;
    const double c = ((a2 * a - a) * dq) * dq_6;
    const double d = ((b2 * b - b) * dq) * dq_6;
    const double e = (3.0 * a2 - 1.0) * dq_6;
    const double f = (3.0 * b2 - 1.0) * dq_6;
    const double y_lo = (ch0 == lo0) ? 1.0 : 0.0;
    const double y_hi = (ch0 == hi0) ? 1.0 : 0.0;
    const double d2_lo = d2y_ch[lo0];
    const double d2_hi = d2y_ch[hi0];
    const double dP_dq0 = (((y_hi - y_lo) / dq) - e * d2_lo) + f * d2_hi;
    const double P = (((a * y_lo) + (b * y_hi)) + (c * d2_lo)) + (d * d2_hi);
    potential[i] = potential[i] + u_val * (P + dP_dq0 * dr);
    if (q0_val != x_end)
      hpot[i] = hpot[i] + (u_val * dP_dq0) * dg;
  }
}

CP2K_VDW_NO_FP_CONTRACT inline void vdw_spline_theta_plane_b8(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *__restrict__ d2y_ch, const double *__restrict__ q0,
    const double *__restrict__ rho, const int8_t *__restrict__ bin8,
    double *__restrict__ r_pl) noexcept {
  if (n_plane <= 0 || nqs < 2 || nqs > detail::kVdwMaxTabNqs)
    return;
  double tab[detail::kVdwTabW * (detail::kVdwMaxTabNqs - 1)];
  detail::vdw_interval_table(nqs, q_mesh, tab);
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const double val_end = (ch0 == nqs - 1) ? 1.0 : 0.0;
  for (int i = 0; i < n_plane; ++i) {
    const int bin = bin8[i];
    if (bin < 0) {
      r_pl[i] = val_end * rho[i];
      continue;
    }
    const int lo0 = static_cast<int>(detail::vdw_bin8_to_lo0(bin8[i], max_lo0));
    const double q0_val = q0[i];
    if (q0_val == x_end && lo0 == max_lo0) {
      r_pl[i] = val_end * rho[i];
      continue;
    }
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double inv = tab[detail::kVdwTabW * lo0 + 0];
    const double c26 = tab[detail::kVdwTabW * lo0 + 2];
    const double a = (q0_val == q_lo) ? 1.0 : (q_hi - q0_val) * inv;
    const double b = (q0_val == q_hi) ? 1.0 : (q0_val - q_lo) * inv;
    const double c = ((a * a) * a - a) * c26;
    const double d = ((b * b) * b - b) * c26;
    const double y_lo = (ch0 == lo0) ? 1.0 : 0.0;
    const double y_hi = (ch0 == hi0) ? 1.0 : 0.0;
    const double val =
        (a * y_lo + b * y_hi) + (c * d2y_ch[lo0] + d * d2y_ch[hi0]);
    r_pl[i] = val * rho[i];
  }
}

CP2K_VDW_NO_FP_CONTRACT inline void vdw_accum_pot_plane_b8(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *__restrict__ d2y_ch, const double *__restrict__ q0,
    const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *__restrict__ u_pl, double *__restrict__ potential,
    double *__restrict__ hpot) noexcept {
  if (n_plane <= 0 || nqs < 2 || nqs > detail::kVdwMaxTabNqs)
    return;
  double tab[detail::kVdwTabW * (detail::kVdwMaxTabNqs - 1)];
  detail::vdw_interval_table(nqs, q_mesh, tab);
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const int is_last_ch = (ch0 == nqs - 1);
  for (int i = 0; i < n_plane; ++i) {
    const double u_val = u_pl[i];
    const int bin = bin8[i];
    if (bin < 0) {
      if (is_last_ch)
        potential[i] = potential[i] + u_val;
      continue;
    }
    const int lo0 = static_cast<int>(detail::vdw_bin8_to_lo0(bin8[i], max_lo0));
    const double q0_val = q0[i];
    const double dr = dq0_drho[i];
    const double dg = dq0_dgradrho[i];
    if (q0_val == x_end && lo0 == max_lo0 && dr == 0.0 && dg == 0.0) {
      if (is_last_ch)
        potential[i] = potential[i] + u_val;
      continue;
    }
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double inv = tab[detail::kVdwTabW * lo0 + 0];
    const double dq_6 = tab[detail::kVdwTabW * lo0 + 1];
    const double c26 = tab[detail::kVdwTabW * lo0 + 2];
    const double a = (q0_val == q_lo) ? 1.0 : (q_hi - q0_val) * inv;
    const double b = (q0_val == q_hi) ? 1.0 : (q0_val - q_lo) * inv;
    const double a2 = a * a;
    const double b2 = b * b;
    const double c = (a2 * a - a) * c26;
    const double d = (b2 * b - b) * c26;
    const double e = (3.0 * a2 - 1.0) * dq_6;
    const double f = (3.0 * b2 - 1.0) * dq_6;
    const double y_lo = (ch0 == lo0) ? 1.0 : 0.0;
    const double y_hi = (ch0 == hi0) ? 1.0 : 0.0;
    const double d2_lo = d2y_ch[lo0];
    const double d2_hi = d2y_ch[hi0];
    const double dP_dq0 = (((y_hi - y_lo) * inv) - e * d2_lo) + f * d2_hi;
    const double P = (((a * y_lo) + (b * y_hi)) + (c * d2_lo)) + (d * d2_hi);
    potential[i] = potential[i] + u_val * (P + dP_dq0 * dr);
    if (q0_val != x_end)
      hpot[i] = hpot[i] + (u_val * dP_dq0) * dg;
  }
}

template <int K>
inline void vdw_spline_theta_plane_kn(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *const d2y_chs[K], const double *__restrict__ q0,
    const double *__restrict__ rho, const int8_t *__restrict__ bin8,
    double *const r_pls[K]) noexcept {
  if (n_plane <= 0 || nqs < K || nqs > detail::kVdwMaxTabNqs || ch0 < 0 ||
      ch0 + K > nqs)
    return;
  double tab[detail::kVdwTabW * (detail::kVdwMaxTabNqs - 1)];
  detail::vdw_interval_table(nqs, q_mesh, tab);
  if (nqs <= 24) {
    double q_mesh24[24], inv24[24], dq26_24[24];
    double d2_buf[K][24];
    const double *d2_24[K];
    detail::vdw_pack_tab24(q_mesh24, q_mesh, 1, nqs);
    detail::vdw_pack_tab24(inv24, tab + 0, detail::kVdwTabW, nqs - 1);
    detail::vdw_pack_tab24(dq26_24, tab + 2, detail::kVdwTabW, nqs - 1);
    for (int c = 0; c < K; ++c) {
      detail::vdw_pack_tab24(d2_buf[c], d2y_chs[c], 1, nqs);
      d2_24[c] = d2_buf[c];
    }
    detail::vdw_spline_theta_plane_kn_fast<K>(
        static_cast<int64_t>(n_plane), static_cast<int64_t>(nqs),
        static_cast<int64_t>(ch0), q_mesh24, inv24, dq26_24, d2_24, q0, rho,
        bin8, r_pls);
    return;
  }
  detail::vdw_spline_theta_kn_scalar<K>(n_plane, nqs, ch0, q_mesh, d2y_chs, tab,
                                        q0, rho, bin8, r_pls);
}

template <int K>
inline void vdw_accum_pot_plane_kn(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *const d2y_chs[K], const double *__restrict__ q0,
    const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *const u_pls[K], double *__restrict__ potential,
    double *__restrict__ hpot) noexcept {
  if (n_plane <= 0 || nqs < K || nqs > detail::kVdwMaxTabNqs || ch0 < 0 ||
      ch0 + K > nqs)
    return;
  double tab[detail::kVdwTabW * (detail::kVdwMaxTabNqs - 1)];
  detail::vdw_interval_table(nqs, q_mesh, tab);
  if (nqs <= 24) {
    double q_mesh24[24], inv24[24], dq6_24[24], dq26_24[24];
    double d2_buf[K][24];
    const double *d2_24[K];
    detail::vdw_pack_tab24(q_mesh24, q_mesh, 1, nqs);
    detail::vdw_pack_tab24(inv24, tab + 0, detail::kVdwTabW, nqs - 1);
    detail::vdw_pack_tab24(dq6_24, tab + 1, detail::kVdwTabW, nqs - 1);
    detail::vdw_pack_tab24(dq26_24, tab + 2, detail::kVdwTabW, nqs - 1);
    for (int c = 0; c < K; ++c) {
      detail::vdw_pack_tab24(d2_buf[c], d2y_chs[c], 1, nqs);
      d2_24[c] = d2_buf[c];
    }
    if (ch0 + K == nqs) {
      detail::vdw_accum_pot_plane_kn_body<K, true>(
          n_plane, nqs, ch0, q_mesh24, inv24, dq6_24, dq26_24, d2_24, q0,
          dq0_drho, dq0_dgradrho, bin8, u_pls, potential, hpot);
    } else {
      detail::vdw_accum_pot_plane_kn_body<K, false>(
          n_plane, nqs, ch0, q_mesh24, inv24, dq6_24, dq26_24, d2_24, q0,
          dq0_drho, dq0_dgradrho, bin8, u_pls, potential, hpot);
    }
    return;
  }
  detail::vdw_accum_pot_kn_scalar<K>(n_plane, nqs, ch0, q_mesh, d2y_chs, tab,
                                     q0, dq0_drho, dq0_dgradrho, bin8, u_pls,
                                     potential, hpot);
}

inline void vdw_spline_theta_plane_k2(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *__restrict__ d2y_ch0, const double *__restrict__ d2y_ch1,
    const double *__restrict__ q0, const double *__restrict__ rho,
    const int8_t *__restrict__ bin8, double *__restrict__ r_pl0,
    double *__restrict__ r_pl1) noexcept {
  const double *d2s[2] = {d2y_ch0, d2y_ch1};
  double *rpls[2] = {r_pl0, r_pl1};
  vdw_spline_theta_plane_kn<2>(n_plane, nqs, ch0, q_mesh, d2s, q0, rho, bin8,
                               rpls);
}

inline void vdw_accum_pot_plane_k2(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *__restrict__ d2y_ch0, const double *__restrict__ d2y_ch1,
    const double *__restrict__ q0, const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *__restrict__ u_pl0, const double *__restrict__ u_pl1,
    double *__restrict__ potential, double *__restrict__ hpot) noexcept {
  const double *d2s[2] = {d2y_ch0, d2y_ch1};
  const double *upls[2] = {u_pl0, u_pl1};
  vdw_accum_pot_plane_kn<2>(n_plane, nqs, ch0, q_mesh, d2s, q0, dq0_drho,
                            dq0_dgradrho, bin8, upls, potential, hpot);
}

inline void vdw_spline_theta_plane_k4(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *__restrict__ d2y_ch0, const double *__restrict__ d2y_ch1,
    const double *__restrict__ d2y_ch2, const double *__restrict__ d2y_ch3,
    const double *__restrict__ q0, const double *__restrict__ rho,
    const int8_t *__restrict__ bin8, double *__restrict__ r_pl0,
    double *__restrict__ r_pl1, double *__restrict__ r_pl2,
    double *__restrict__ r_pl3) noexcept {
  const double *d2s[4] = {d2y_ch0, d2y_ch1, d2y_ch2, d2y_ch3};
  double *rpls[4] = {r_pl0, r_pl1, r_pl2, r_pl3};
  vdw_spline_theta_plane_kn<4>(n_plane, nqs, ch0, q_mesh, d2s, q0, rho, bin8,
                               rpls);
}

inline void vdw_accum_pot_plane_k4(
    int n_plane, int nqs, int ch0, const double *__restrict__ q_mesh,
    const double *__restrict__ d2y_ch0, const double *__restrict__ d2y_ch1,
    const double *__restrict__ d2y_ch2, const double *__restrict__ d2y_ch3,
    const double *__restrict__ q0, const double *__restrict__ dq0_drho,
    const double *__restrict__ dq0_dgradrho, const int8_t *__restrict__ bin8,
    const double *__restrict__ u_pl0, const double *__restrict__ u_pl1,
    const double *__restrict__ u_pl2, const double *__restrict__ u_pl3,
    double *__restrict__ potential, double *__restrict__ hpot) noexcept {
  const double *d2s[4] = {d2y_ch0, d2y_ch1, d2y_ch2, d2y_ch3};
  const double *upls[4] = {u_pl0, u_pl1, u_pl2, u_pl3};
  vdw_accum_pot_plane_kn<4>(n_plane, nqs, ch0, q_mesh, d2s, q0, dq0_drho,
                            dq0_dgradrho, bin8, upls, potential, hpot);
}

/* ============================================================================
 * Region 4: X-FFT Chunks, Plane Pack/Unpack, 3D Transposes, Plane Combines
 * ============================================================================
 */
#if defined(__FFTW3)
inline void vdw_x_fft_fw_chunk(int nx, int pitch_loc, int r0, int nb,
                               void *plan, const double *__restrict__ sbuf_h,
                               double *__restrict__ g_2d,
                               double *__restrict__ scratch_a) noexcept {
  if (nx <= 0 || nb <= 0)
    return;
  const size_t r0_ri = static_cast<size_t>(r0) * 2U;
  double *g_chunk = g_2d + static_cast<size_t>(r0) * static_cast<size_t>(nx) * 2U;
  if (__builtin_expect((((reinterpret_cast<uintptr_t>(g_chunk) ^
                          reinterpret_cast<uintptr_t>(scratch_a)) &
                         63U) == 0U),
                       1)) {
    cp2k::pw::pw_transpose_c128_2d(
        static_cast<int64_t>(nb), static_cast<int64_t>(nx), sbuf_h + r0_ri,
        static_cast<int64_t>(pitch_loc), g_chunk, static_cast<int64_t>(nx));
    fftw_execute_dft(static_cast<fftw_plan>(plan),
                     reinterpret_cast<fftw_complex *>(g_chunk),
                     reinterpret_cast<fftw_complex *>(g_chunk));
  } else {
    cp2k::pw::pw_transpose_c128_2d(
        static_cast<int64_t>(nb), static_cast<int64_t>(nx), sbuf_h + r0_ri,
        static_cast<int64_t>(pitch_loc), scratch_a, static_cast<int64_t>(nx));
    fftw_execute_dft(static_cast<fftw_plan>(plan),
                     reinterpret_cast<fftw_complex *>(scratch_a),
                     reinterpret_cast<fftw_complex *>(scratch_a));
    std::memcpy(g_chunk, scratch_a,
                static_cast<size_t>(nb) * static_cast<size_t>(nx) * 2U *
                    sizeof(double));
  }
}

inline void vdw_x_fft_bw_chunk(int nx, int pitch_loc, int r0, int nb,
                               void *plan, const double *__restrict__ g_2d,
                               double *__restrict__ sbuf_h,
                               double *__restrict__ scratch_a,
                               double *__restrict__ scratch_b) noexcept {
  if (nx <= 0 || nb <= 0)
    return;
  const double *g_chunk =
      g_2d + static_cast<size_t>(r0) * static_cast<size_t>(nx) * 2U;
  const double *in_ptr = nullptr;
  if (__builtin_expect((((reinterpret_cast<uintptr_t>(g_chunk) ^
                          reinterpret_cast<uintptr_t>(scratch_b)) &
                         63U) == 0U),
                       1)) {
    in_ptr = g_chunk;
  } else {
    std::memcpy(scratch_b, g_chunk,
                static_cast<size_t>(nb) * static_cast<size_t>(nx) * 2U *
                    sizeof(double));
    in_ptr = scratch_b;
  }
  fftw_execute_dft(static_cast<fftw_plan>(plan),
                   reinterpret_cast<fftw_complex *>(const_cast<double *>(in_ptr)),
                   reinterpret_cast<fftw_complex *>(scratch_a));
  cp2k::pw::pw_transpose_c128_2d(
      static_cast<int64_t>(nx), static_cast<int64_t>(nb), scratch_a,
      static_cast<int64_t>(nx), sbuf_h + static_cast<size_t>(r0) * 2U,
      static_cast<int64_t>(pitch_loc));
}

inline void vdw_x_fft_fw_chunk_pe(
    int nx, int pitch_loc, int r0, int nb, int num_pe,
    const int *__restrict__ x_cnt, const int *__restrict__ x_off,
    const int *__restrict__ rcount, const int *__restrict__ rdispl, int kc,
    int k_ch, void *plan, const double *__restrict__ sbuf_h,
    double *__restrict__ g_2d, double *__restrict__ scratch_a) noexcept {
  if (nx <= 0 || nb <= 0)
    return;
  double *g_chunk =
      g_2d + static_cast<size_t>(r0) * static_cast<size_t>(nx) * 2U;
  const bool direct = (((reinterpret_cast<uintptr_t>(g_chunk) ^
                         reinterpret_cast<uintptr_t>(scratch_a)) &
                        63U) == 0U);
  double *dst = direct ? g_chunk : scratch_a;
  for (int ip = 0; ip < num_pe; ++ip) {
    const int xc = x_cnt[ip];
    if (xc <= 0)
      continue;
    const size_t pe_off =
        (static_cast<size_t>(kc) * static_cast<size_t>(rdispl[ip]) +
         static_cast<size_t>(k_ch) * static_cast<size_t>(rcount[ip])) *
        2U;
    cp2k::pw::pw_transpose_c128_2d(
        static_cast<int64_t>(nb), static_cast<int64_t>(xc),
        sbuf_h + pe_off + static_cast<size_t>(r0) * 2U,
        static_cast<int64_t>(pitch_loc),
        dst + static_cast<size_t>(x_off[ip]) * 2U, static_cast<int64_t>(nx));
  }
  fftw_execute_dft(static_cast<fftw_plan>(plan),
                   reinterpret_cast<fftw_complex *>(dst),
                   reinterpret_cast<fftw_complex *>(dst));
  if (!direct) {
    std::memcpy(g_chunk, scratch_a,
                static_cast<size_t>(nb) * static_cast<size_t>(nx) * 2U *
                    sizeof(double));
  }
}

inline void vdw_x_fft_bw_chunk_pe(
    int nx, int nray_loc, int pitch_loc, int r0, int nb, int num_pe,
    const int *__restrict__ x_cnt, const int *__restrict__ x_off,
    const int *__restrict__ rcount, const int *__restrict__ rdispl, int kc,
    int k_ch, void *plan, const double *__restrict__ g_2d,
    double *__restrict__ sbuf_h, double *__restrict__ scratch_a,
    double *__restrict__ scratch_b) noexcept {
  if (nx <= 0 || nb <= 0)
    return;
  const double *g_chunk =
      g_2d + static_cast<size_t>(r0) * static_cast<size_t>(nx) * 2U;
  const double *in_ptr = nullptr;
  if (__builtin_expect((((reinterpret_cast<uintptr_t>(g_chunk) ^
                          reinterpret_cast<uintptr_t>(scratch_b)) &
                         63U) == 0U),
                       1)) {
    in_ptr = g_chunk;
  } else {
    std::memcpy(scratch_b, g_chunk,
                static_cast<size_t>(nb) * static_cast<size_t>(nx) * 2U *
                    sizeof(double));
    in_ptr = scratch_b;
  }
  fftw_execute_dft(static_cast<fftw_plan>(plan),
                   reinterpret_cast<fftw_complex *>(const_cast<double *>(in_ptr)),
                   reinterpret_cast<fftw_complex *>(scratch_a));
  const int pad_tail =
      (r0 + nb == nray_loc && pitch_loc > nray_loc) ? (pitch_loc - nray_loc)
                                                    : 0;
  for (int ip = 0; ip < num_pe; ++ip) {
    const int xc = x_cnt[ip];
    if (xc <= 0)
      continue;
    const size_t pe_off =
        (static_cast<size_t>(kc) * static_cast<size_t>(rdispl[ip]) +
         static_cast<size_t>(k_ch) * static_cast<size_t>(rcount[ip])) *
        2U;
    cp2k::pw::pw_transpose_c128_2d(
        static_cast<int64_t>(xc), static_cast<int64_t>(nb),
        scratch_a + static_cast<size_t>(x_off[ip]) * 2U,
        static_cast<int64_t>(nx),
        sbuf_h + pe_off + static_cast<size_t>(r0) * 2U,
        static_cast<int64_t>(pitch_loc));
    if (pad_tail > 0) {
      const size_t pad_bytes = static_cast<size_t>(pad_tail) * 2U * sizeof(double);
      double *dst_pad = sbuf_h + pe_off + static_cast<size_t>(nray_loc) * 2U;
      for (int ix = 0; ix < xc; ++ix) {
        std::memset(dst_pad +
                        static_cast<size_t>(ix) * static_cast<size_t>(pitch_loc) *
                            2U,
                    0, pad_bytes);
      }
    }
  }
}

inline void vdw_x_fft_fw_chunk_pe_2ch(
    int nx, int pitch_loc, int r0, int nb, int num_pe,
    const int *__restrict__ x_cnt, const int *__restrict__ x_off,
    const int *__restrict__ rcount, const int *__restrict__ rdispl, void *plan,
    const double *__restrict__ sbuf_h, double *__restrict__ g_2d_0,
    double *__restrict__ g_2d_1, double *__restrict__ scratch_a) noexcept {
  if (nx <= 0 || nb <= 0)
    return;
  vdw_x_fft_fw_chunk_pe(nx, pitch_loc, r0, nb, num_pe, x_cnt, x_off, rcount,
                        rdispl, 2, 0, plan, sbuf_h, g_2d_0, scratch_a);
  vdw_x_fft_fw_chunk_pe(nx, pitch_loc, r0, nb, num_pe, x_cnt, x_off, rcount,
                        rdispl, 2, 1, plan, sbuf_h, g_2d_1, scratch_a);
}

inline void vdw_x_fft_bw_chunk_pe_2ch(
    int nx, int nray_loc, int pitch_loc, int r0, int nb, int num_pe,
    const int *__restrict__ x_cnt, const int *__restrict__ x_off,
    const int *__restrict__ rcount, const int *__restrict__ rdispl, void *plan,
    const double *__restrict__ g_2d_0, const double *__restrict__ g_2d_1,
    double *__restrict__ sbuf_h, double *__restrict__ scratch_a,
    double *__restrict__ scratch_b) noexcept {
  if (nx <= 0 || nb <= 0)
    return;
  vdw_x_fft_bw_chunk_pe(nx, nray_loc, pitch_loc, r0, nb, num_pe, x_cnt, x_off,
                        rcount, rdispl, 2, 0, plan, g_2d_0, sbuf_h, scratch_a,
                        scratch_b);
  vdw_x_fft_bw_chunk_pe(nx, nray_loc, pitch_loc, r0, nb, num_pe, x_cnt, x_off,
                        rcount, rdispl, 2, 1, plan, g_2d_1, sbuf_h, scratch_a,
                        scratch_b);
}

inline void vdw_x_fft_fw_chunk_contig(
    int nx, int pitch_loc, int r0, int nb, int kc, int k_ch, void *plan,
    const double *__restrict__ sbuf_h, double *__restrict__ g_2d,
    double *__restrict__ scratch_a) noexcept {
  if (nx <= 0 || nb <= 0 || kc <= 0 || k_ch < 0 || k_ch >= kc)
    return;
  double *g_chunk =
      g_2d + static_cast<size_t>(r0) * static_cast<size_t>(nx) * 2U;
  const bool direct = (((reinterpret_cast<uintptr_t>(g_chunk) ^
                         reinterpret_cast<uintptr_t>(scratch_a)) &
                        63U) == 0U);
  double *dst = direct ? g_chunk : scratch_a;
  const double *src =
      sbuf_h + (static_cast<size_t>(k_ch) * static_cast<size_t>(pitch_loc) +
                static_cast<size_t>(r0)) *
                   2U;
  cp2k::pw::pw_transpose_c128_2d(
      static_cast<int64_t>(nb), static_cast<int64_t>(nx), src,
      static_cast<int64_t>(kc) * static_cast<int64_t>(pitch_loc), dst,
      static_cast<int64_t>(nx));
  fftw_execute_dft(static_cast<fftw_plan>(plan),
                   reinterpret_cast<fftw_complex *>(dst),
                   reinterpret_cast<fftw_complex *>(dst));
  if (!direct) {
    std::memcpy(g_chunk, scratch_a,
                static_cast<size_t>(nb) * static_cast<size_t>(nx) * 2U *
                    sizeof(double));
  }
}

inline void vdw_x_fft_bw_chunk_contig(
    int nx, int nray_loc, int pitch_loc, int r0, int nb, int kc, int k_ch,
    void *plan, const double *__restrict__ g_2d, double *__restrict__ sbuf_h,
    double *__restrict__ scratch_a, double *__restrict__ scratch_b) noexcept {
  if (nx <= 0 || nb <= 0 || kc <= 0 || k_ch < 0 || k_ch >= kc)
    return;
  const double *g_chunk =
      g_2d + static_cast<size_t>(r0) * static_cast<size_t>(nx) * 2U;
  const double *in_ptr = nullptr;
  if (__builtin_expect((((reinterpret_cast<uintptr_t>(g_chunk) ^
                          reinterpret_cast<uintptr_t>(scratch_b)) &
                         63U) == 0U),
                       1)) {
    in_ptr = g_chunk;
  } else {
    std::memcpy(scratch_b, g_chunk,
                static_cast<size_t>(nb) * static_cast<size_t>(nx) * 2U *
                    sizeof(double));
    in_ptr = scratch_b;
  }
  fftw_execute_dft(static_cast<fftw_plan>(plan),
                   reinterpret_cast<fftw_complex *>(const_cast<double *>(in_ptr)),
                   reinterpret_cast<fftw_complex *>(scratch_a));
  const int64_t sld_c =
      static_cast<int64_t>(kc) * static_cast<int64_t>(pitch_loc);
  double *dst =
      sbuf_h + (static_cast<size_t>(k_ch) * static_cast<size_t>(pitch_loc) +
                static_cast<size_t>(r0)) *
                   2U;
  cp2k::pw::pw_transpose_c128_2d(
      static_cast<int64_t>(nx), static_cast<int64_t>(nb), scratch_a,
      static_cast<int64_t>(nx), dst, sld_c);
  if (r0 + nb == nray_loc && pitch_loc > nray_loc) {
    const size_t pad_bytes =
        static_cast<size_t>(pitch_loc - nray_loc) * 2U * sizeof(double);
    double *dst_pad =
        sbuf_h + (static_cast<size_t>(k_ch) * static_cast<size_t>(pitch_loc) +
                  static_cast<size_t>(nray_loc)) *
                     2U;
    for (int ix = 0; ix < nx; ++ix) {
      std::memset(dst_pad + static_cast<size_t>(ix) *
                                static_cast<size_t>(sld_c) * 2U,
                  0, pad_bytes);
    }
  }
}
#endif

inline void vdw_pack_plane_contig(int num_pe, int ix0, int kc, int k_ch,
                                  const int *__restrict__ nray_h,
                                  const int *__restrict__ pitch_h,
                                  const int *__restrict__ ray_off,
                                  const int *__restrict__ sdispl,
                                  const double *__restrict__ c_flat,
                                  double *__restrict__ rr_h) noexcept {
  const int slot = ix0 * kc + k_ch;
  for (int ip = 0; ip < num_pe; ++ip) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const int ph = pitch_h[ip];
    const size_t base = (static_cast<size_t>(kc) * static_cast<size_t>(sdispl[ip]) +
                         static_cast<size_t>(slot) * static_cast<size_t>(ph)) *
                        2U;
    std::memcpy(rr_h + base, c_flat + static_cast<size_t>(ray_off[ip]) * 2U,
                static_cast<size_t>(nr) * 2U * sizeof(double));
    if (ph > nr) {
      std::memset(rr_h + base + static_cast<size_t>(nr) * 2U, 0,
                  static_cast<size_t>(ph - nr) * 2U * sizeof(double));
    }
  }
}

inline void vdw_unpack_plane_contig(int num_pe, int ix0, int kc, int k_ch,
                                    const int *__restrict__ nray_h,
                                    const int *__restrict__ pitch_h,
                                    const int *__restrict__ ray_off,
                                    const int *__restrict__ sdispl,
                                    const double *__restrict__ rr_h,
                                    double *__restrict__ c_flat) noexcept {
  const int slot = ix0 * kc + k_ch;
  for (int ip = 0; ip < num_pe; ++ip) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const int ph = pitch_h[ip];
    const size_t base = (static_cast<size_t>(kc) * static_cast<size_t>(sdispl[ip]) +
                         static_cast<size_t>(slot) * static_cast<size_t>(ph)) *
                        2U;
    std::memcpy(c_flat + static_cast<size_t>(ray_off[ip]) * 2U, rr_h + base,
                static_cast<size_t>(nr) * 2U * sizeof(double));
  }
}

inline void vdw_pack_rtile_plane(
    int num_pe, int ix0, int idir0, const int *__restrict__ nray_h,
    const int *__restrict__ pitch_rt_h, const int *__restrict__ ray_off,
    const int *__restrict__ sd3, const double *__restrict__ c_flat,
    double *__restrict__ rr_h) noexcept {
  const int slot = ix0 * 3 + idir0;
  for (int ip = 0; ip < num_pe; ++ip) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const int nrt_ip = pitch_rt_h[ip];
    const size_t base =
        (static_cast<size_t>(sd3[ip]) +
         static_cast<size_t>(slot) * static_cast<size_t>(nrt_ip)) *
        2U;
    std::memcpy(rr_h + base, c_flat + static_cast<size_t>(ray_off[ip]) * 2U,
                static_cast<size_t>(nr) * 2U * sizeof(double));
    if (nrt_ip > nr) {
      std::memset(rr_h + base + static_cast<size_t>(nr) * 2U, 0,
                  static_cast<size_t>(nrt_ip - nr) * 2U * sizeof(double));
    }
  }
}

inline void vdw_unpack_plane(int num_pe, int ix0, const int *__restrict__ nray_h,
                             const int *__restrict__ pitch_h,
                             const int *__restrict__ ray_off,
                             const int *__restrict__ sdispl,
                             const double *__restrict__ rr_h,
                             double *__restrict__ c_flat) noexcept {
  for (int ip = 0; ip < num_pe; ++ip) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const size_t base =
        (static_cast<size_t>(sdispl[ip]) +
         static_cast<size_t>(pitch_h[ip]) * static_cast<size_t>(ix0)) *
        2U;
    std::memcpy(c_flat + static_cast<size_t>(ray_off[ip]) * 2U, rr_h + base,
                static_cast<size_t>(nr) * 2U * sizeof(double));
  }
}

inline void vdw_pack_plane_2ch(int num_pe, int ix0, int k_ch,
                               const int *__restrict__ nray_h,
                               const int *__restrict__ pitch_h,
                               const int *__restrict__ ray_off,
                               const int *__restrict__ scount,
                               const int *__restrict__ sdispl,
                               const double *__restrict__ c_flat,
                               double *__restrict__ rr_h) noexcept {
  for (int ip = 0; ip < num_pe; ++ip) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const int ph = pitch_h[ip];
    const size_t base =
        (2U * static_cast<size_t>(sdispl[ip]) +
         static_cast<size_t>(k_ch) * static_cast<size_t>(scount[ip]) +
         static_cast<size_t>(ph) * static_cast<size_t>(ix0)) *
        2U;
    std::memcpy(rr_h + base, c_flat + static_cast<size_t>(ray_off[ip]) * 2U,
                static_cast<size_t>(nr) * 2U * sizeof(double));
    if (ph > nr) {
      std::memset(rr_h + base + static_cast<size_t>(nr) * 2U, 0,
                  static_cast<size_t>(ph - nr) * 2U * sizeof(double));
    }
  }
}

inline void vdw_unpack_plane_2ch(
    int num_pe, int ix0, int k_ch, const int *__restrict__ nray_h,
    const int *__restrict__ pitch_h, const int *__restrict__ ray_off,
    const int *__restrict__ scount, const int *__restrict__ sdispl,
    const double *__restrict__ rr_h, double *__restrict__ c_flat) noexcept {
  for (int ip = 0; ip < num_pe; ++ip) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const size_t base =
        (2U * static_cast<size_t>(sdispl[ip]) +
         static_cast<size_t>(k_ch) * static_cast<size_t>(scount[ip]) +
         static_cast<size_t>(pitch_h[ip]) * static_cast<size_t>(ix0)) *
        2U;
    std::memcpy(c_flat + static_cast<size_t>(ray_off[ip]) * 2U, rr_h + base,
                static_cast<size_t>(nr) * 2U * sizeof(double));
  }
}

inline void vdw_transpose_xyz_to_zyx(int nx_loc, int ny, int nz,
                                     const double *__restrict__ src_xyz,
                                     double *__restrict__ dst_zyx) noexcept {
  detail::vdw_transpose_3d_driver(nx_loc, ny, nz, src_xyz, nullptr, dst_zyx,
                                  true, 0);
}

inline void vdw_transpose_xyz_sum2_to_zyx(
    int nx_loc, int ny, int nz, const double *__restrict__ src1_xyz,
    const double *__restrict__ src2_xyz, double *__restrict__ dst_zyx) noexcept {
  detail::vdw_transpose_3d_driver(nx_loc, ny, nz, src1_xyz, src2_xyz, dst_zyx,
                                  true, 0);
}

inline void vdw_transpose_xyz_add_to_zyx(int nx_loc, int ny, int nz,
                                         const double *__restrict__ src_xyz,
                                         double *__restrict__ dst_zyx) noexcept {
  detail::vdw_transpose_3d_driver(nx_loc, ny, nz, src_xyz, nullptr, dst_zyx,
                                  true, 1);
}

inline void vdw_transpose_zyx_to_xyz(int nx_loc, int ny, int nz,
                                     const double *__restrict__ src_zyx,
                                     double *__restrict__ dst_xyz) noexcept {
  detail::vdw_transpose_3d_driver(nx_loc, ny, nz, src_zyx, nullptr, dst_xyz,
                                  false, 0);
}

inline void vdw_transpose_zyx_add_to_xyz(int nx_loc, int ny, int nz,
                                         const double *__restrict__ src_zyx,
                                         double *__restrict__ dst_xyz) noexcept {
  detail::vdw_transpose_3d_driver(nx_loc, ny, nz, src_zyx, nullptr, dst_xyz,
                                  false, 1);
}

inline void vdw_transpose_xyz3_to_zyx3(int nx_loc, int ny, int nz,
                                       const double *__restrict__ src0_xyz,
                                       const double *__restrict__ src1_xyz,
                                       const double *__restrict__ src2_xyz,
                                       double *__restrict__ dst0_zyx,
                                       double *__restrict__ dst1_zyx,
                                       double *__restrict__ dst2_zyx) noexcept {
  detail::vdw_transpose_3d_driver3(nx_loc, ny, nz, src0_xyz, src1_xyz, src2_xyz,
                                   dst0_zyx, dst1_zyx, dst2_zyx, true, 0);
}

inline void vdw_transpose_zyx2_add_to_xyz(
    int nx_loc, int ny, int nz, const double *__restrict__ src0_zyx,
    const double *__restrict__ src1_zyx, double *__restrict__ dst0_xyz,
    double *__restrict__ dst1_xyz) noexcept {
  detail::vdw_transpose_3d_driver3(nx_loc, ny, nz, src0_zyx, src1_zyx, nullptr,
                                   dst0_xyz, dst1_xyz, nullptr, false, 1);
}

inline void vdw_add_out_plane(int n, const double *__restrict__ a,
                              const double *__restrict__ b,
                              double *__restrict__ out) noexcept {
  for (int i = 0; i < n; ++i)
    out[i] = a[i] + b[i];
}

inline void vdw_add_inplace_plane(int n, double *__restrict__ out,
                                  const double *__restrict__ src) noexcept {
  for (int i = 0; i < n; ++i)
    out[i] += src[i];
}

inline void vdw_mul_plane(int n, const double *__restrict__ a,
                          const double *__restrict__ b,
                          double *__restrict__ out) noexcept {
  for (int i = 0; i < n; ++i)
    out[i] = a[i] * b[i];
}

inline void vdw_fma_plane(int64_t n, const double *__restrict__ hpot,
                          const double *__restrict__ drho,
                          const double *__restrict__ flux,
                          double *__restrict__ out) noexcept {
  for (int64_t i = 0; i < n; ++i)
    out[i] = detail::muladd_compat(hpot[i], drho[i], flux[i]);
}

} // namespace cp2k::vdw

#endif /* QS_DISPERSION_NONLOC_KERNELS_HPP */
