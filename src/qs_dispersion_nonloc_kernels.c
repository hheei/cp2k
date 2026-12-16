/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/*******************************************************************************
 * \brief Non-local vdW-DF C kernels:
 *        - Portable C17 fallbacks for matvec, kernel interpolation, cold K=1 /
 *          int32 spline paths, energy_half, and scalar q0.
 *        - MLIR dispatch for get_q0_on_grid_vdw (__MLIR -> mlir_math_ops).
 *        - Evidence-justified native AVX-512 microkernels retained ONLY where
 *          hardware ISA primitives beat MLIR codegen on Zen 5:
 *            1) vpermi2pd 3-ZMM LUT for K=2 int8 spline_theta & accum_pot
 *               (2.1x-2.5x faster than MLIR vgatherdpd),
 *            2) 4x4 vshuff64x2 complex transpose for b16 X-FFT pack/unpack
 *               (4x fewer instructions than linalg.transpose).
 ******************************************************************************/

#if !defined(__GNUC__) || defined(__clang__) || defined(__INTEL_LLVM_COMPILER)
#pragma STDC FP_CONTRACT OFF
#endif

#include <complex.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__FFTW3)
#include <fftw3.h>
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#if defined(__MLIR)
#include "cp2k_mlir_vdw.h"
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define VDW_NO_FP_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define VDW_NO_FP_CONTRACT
#endif

#if defined(__FMA__)
#define MULADD(a, b, c) fma((a), (b), (c))
#else
#define MULADD(a, b, c) ((c) + (a) * (b))
#endif

/*******************************************************************************
 * \brief Portable C17 fallbacks for vdW_energy matvec & kernel interpolation
 *        (superseded on default __MLIR builds by cp2k_mlir_vdw_energy_half).
 ******************************************************************************/
void cp2k_vdw_matvec_b2(const int nqs, const double *restrict kernel,
                        const double *restrict t1_re,
                        const double *restrict t1_im,
                        const double *restrict t2_re,
                        const double *restrict t2_im, double *restrict u1_re,
                        double *restrict u1_im, double *restrict u2_re,
                        double *restrict u2_im) {
  for (int q2 = 0; q2 < nqs; q2++) {
    double s1_re = 0.0, s1_im = 0.0, s2_re = 0.0, s2_im = 0.0;
    for (int q1 = 0; q1 < nqs; q1++) {
      const double k = kernel[(size_t)nqs * (size_t)q1 + (size_t)q2];
      s1_re = MULADD(k, t1_re[q1], s1_re);
      s1_im = MULADD(k, t1_im[q1], s1_im);
      s2_re = MULADD(k, t2_re[q1], s2_re);
      s2_im = MULADD(k, t2_im[q1], s2_im);
    }
    u1_re[q2] = s1_re;
    u1_im[q2] = s1_im;
    u2_re[q2] = s2_re;
    u2_im[q2] = s2_im;
  }
}

void cp2k_vdw_matvec_b1(const int nqs, const double *restrict kernel,
                        const double *restrict t_re,
                        const double *restrict t_im, double *restrict u_re,
                        double *restrict u_im) {
  for (int q2 = 0; q2 < nqs; q2++) {
    double s_re = 0.0, s_im = 0.0;
    for (int q1 = 0; q1 < nqs; q1++) {
      const double k = kernel[(size_t)nqs * (size_t)q1 + (size_t)q2];
      s_re = MULADD(k, t_re[q1], s_re);
      s_im = MULADD(k, t_im[q1], s_im);
    }
    u_re[q2] = s_re;
    u_im[q2] = s_im;
  }
}

void cp2k_vdw_interp_kernel(const int n, const double a, const double b,
                            const double c, const double d,
                            const double *restrict k_lo,
                            const double *restrict k_hi,
                            const double *restrict d2_lo,
                            const double *restrict d2_hi,
                            double *restrict out) {
  for (int i = 0; i < n; i++) {
    out[i] =
        MULADD(b, k_hi[i], a * k_lo[i]) + MULADD(d, d2_hi[i], c * d2_lo[i]);
  }
}

/*******************************************************************************
 * \brief Cold int32-bin spline fallbacks (nqs > 128 or unbatched fallback).
 ******************************************************************************/
void cp2k_vdw_spline_theta_plane(const int n_plane, const int nqs,
                                 const int ch0, const double *restrict q_mesh,
                                 const double *restrict d2y_ch,
                                 const double *restrict q0,
                                 const double *restrict rho,
                                 const int *restrict spline_bin,
                                 double *restrict r_pl) {
  if (n_plane <= 0 || nqs < 2) {
    return;
  }
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const double val_end = (ch0 == nqs - 1) ? 1.0 : 0.0;
  for (int i = 0; i < n_plane; i++) {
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

void cp2k_vdw_accum_pot_plane(const int n_plane, const int nqs, const int ch0,
                              const double *restrict q_mesh,
                              const double *restrict d2y_ch,
                              const double *restrict q0,
                              const double *restrict dq0_drho,
                              const double *restrict dq0_dgradrho,
                              const int *restrict spline_bin,
                              const double *restrict u_pl,
                              double *restrict potential,
                              double *restrict hpot) {
  if (n_plane <= 0 || nqs < 2) {
    return;
  }
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const int is_last_ch = (ch0 == nqs - 1);
  for (int i = 0; i < n_plane; i++) {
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
      if (is_last_ch) {
        potential[i] = potential[i] + u_val;
      }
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
    if (q0_val != x_end) {
      hpot[i] = hpot[i] + (u_val * dP_dq0) * dg;
    }
  }
}

/*******************************************************************************
 * \brief Int8-bin spline interval helpers & K=1 fallbacks.
 ******************************************************************************/
#define VDW_TAB_W 4

static inline void vdw_interval_table(const int nqs,
                                      const double *restrict q_mesh,
                                      double *restrict tab) {
  for (int lo = 0; lo < nqs - 1; lo++) {
    const double dq = q_mesh[lo + 1] - q_mesh[lo];
    tab[VDW_TAB_W * lo + 0] = 1.0 / dq;
    tab[VDW_TAB_W * lo + 1] = dq / 6.0;
    tab[VDW_TAB_W * lo + 2] = (dq * dq) / 6.0;
    tab[VDW_TAB_W * lo + 3] = 0.0;
  }
}

static inline int vdw_bin8_lo0(const int bin, const int max_lo0) {
  int lo0 = bin - 1;
  if (lo0 < 0)
    lo0 = 0;
  if (lo0 > max_lo0)
    lo0 = max_lo0;
  return lo0;
}

void cp2k_vdw_spline_theta_plane_b8(
    const int n_plane, const int nqs, const int ch0,
    const double *restrict q_mesh, const double *restrict d2y_ch,
    const double *restrict q0, const double *restrict rho,
    const int8_t *restrict bin8, double *restrict r_pl) {
  if (n_plane <= 0 || nqs < 2) {
    return;
  }
  double tab[VDW_TAB_W * (nqs - 1)];
  vdw_interval_table(nqs, q_mesh, tab);
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const double val_end = (ch0 == nqs - 1) ? 1.0 : 0.0;
  for (int i = 0; i < n_plane; i++) {
    const int bin = bin8[i];
    if (bin < 0) {
      r_pl[i] = val_end * rho[i];
      continue;
    }
    const int lo0 = vdw_bin8_lo0(bin, max_lo0);
    const double q0_val = q0[i];
    if (q0_val == x_end && lo0 == max_lo0) {
      r_pl[i] = val_end * rho[i];
      continue;
    }
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double inv = tab[VDW_TAB_W * lo0 + 0];
    const double c26 = tab[VDW_TAB_W * lo0 + 2];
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

void cp2k_vdw_accum_pot_plane_b8(
    const int n_plane, const int nqs, const int ch0,
    const double *restrict q_mesh, const double *restrict d2y_ch,
    const double *restrict q0, const double *restrict dq0_drho,
    const double *restrict dq0_dgradrho, const int8_t *restrict bin8,
    const double *restrict u_pl, double *restrict potential,
    double *restrict hpot) {
  if (n_plane <= 0 || nqs < 2) {
    return;
  }
  double tab[VDW_TAB_W * (nqs - 1)];
  vdw_interval_table(nqs, q_mesh, tab);
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const int is_last_ch = (ch0 == nqs - 1);
  for (int i = 0; i < n_plane; i++) {
    const double u_val = u_pl[i];
    const int bin = bin8[i];
    if (bin < 0) {
      if (is_last_ch) {
        potential[i] = potential[i] + u_val;
      }
      continue;
    }
    const int lo0 = vdw_bin8_lo0(bin, max_lo0);
    const double q0_val = q0[i];
    const double dr = dq0_drho[i];
    const double dg = dq0_dgradrho[i];
    if (q0_val == x_end && lo0 == max_lo0 && dr == 0.0 && dg == 0.0) {
      if (is_last_ch) {
        potential[i] = potential[i] + u_val;
      }
      continue;
    }
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double inv = tab[VDW_TAB_W * lo0 + 0];
    const double dq_6 = tab[VDW_TAB_W * lo0 + 1];
    const double c26 = tab[VDW_TAB_W * lo0 + 2];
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
    if (q0_val != x_end) {
      hpot[i] = hpot[i] + (u_val * dP_dq0) * dg;
    }
  }
}

/*******************************************************************************
 * \brief K=2 int8-bin spline_theta & accum_pot:
 *        Retains evidence-justified AVX-512 vpermi2pd 3-ZMM LUT microkernel
 *        (nqs <= 24: 2.1x-2.5x faster than MLIR vgatherdpd on Zen 5) plus
 *        portable scalar tail / nqs > 24 path.
 ******************************************************************************/
static inline void vdw_spline_theta_b8_k2_scalar(
    const int n_start, const int n_plane, const int nqs, const int ch0,
    const double *restrict q_mesh, const double *restrict d2y_ch0,
    const double *restrict d2y_ch1, const double *restrict tab,
    const double *restrict q0, const double *restrict rho,
    const int8_t *restrict bin8, double *restrict r_pl0,
    double *restrict r_pl1) {
  const int ch1 = ch0 + 1;
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const double val_end1 = (ch1 == nqs - 1) ? 1.0 : 0.0;
  for (int i = n_start; i < n_plane; i++) {
    const int bin = bin8[i];
    if (bin < 0) {
      r_pl0[i] = 0.0 * rho[i];
      r_pl1[i] = val_end1 * rho[i];
      continue;
    }
    const int lo0 = vdw_bin8_lo0(bin, max_lo0);
    const double q0_val = q0[i];
    if (q0_val == x_end && lo0 == max_lo0) {
      r_pl0[i] = 0.0 * rho[i];
      r_pl1[i] = val_end1 * rho[i];
      continue;
    }
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double inv = tab[VDW_TAB_W * lo0 + 0];
    const double c26 = tab[VDW_TAB_W * lo0 + 2];
    const double a = (q0_val == q_lo) ? 1.0 : (q_hi - q0_val) * inv;
    const double b = (q0_val == q_hi) ? 1.0 : (q0_val - q_lo) * inv;
    const double c = ((a * a) * a - a) * c26;
    const double d = ((b * b) * b - b) * c26;
    const double rv = rho[i];
    const double y_lo0 = (ch0 == lo0) ? 1.0 : 0.0;
    const double y_hi0 = (ch0 == hi0) ? 1.0 : 0.0;
    const double val0 =
        (a * y_lo0 + b * y_hi0) + (c * d2y_ch0[lo0] + d * d2y_ch0[hi0]);
    r_pl0[i] = val0 * rv;
    const double y_lo1 = (ch1 == lo0) ? 1.0 : 0.0;
    const double y_hi1 = (ch1 == hi0) ? 1.0 : 0.0;
    const double val1 =
        (a * y_lo1 + b * y_hi1) + (c * d2y_ch1[lo0] + d * d2y_ch1[hi0]);
    r_pl1[i] = val1 * rv;
  }
}

static inline void vdw_accum_pot_b8_k2_scalar(
    const int n_start, const int n_plane, const int nqs, const int ch0,
    const double *restrict q_mesh, const double *restrict d2y_ch0,
    const double *restrict d2y_ch1, const double *restrict tab,
    const double *restrict q0, const double *restrict dq0_drho,
    const double *restrict dq0_dgradrho, const int8_t *restrict bin8,
    const double *restrict u_pl0, const double *restrict u_pl1,
    double *restrict potential, double *restrict hpot) {
  const int ch1 = ch0 + 1;
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const int is_last_ch1 = (ch1 == nqs - 1);
  for (int i = n_start; i < n_plane; i++) {
    const int bin = bin8[i];
    if (bin < 0) {
      if (is_last_ch1) {
        potential[i] = potential[i] + u_pl1[i];
      }
      continue;
    }
    const int lo0 = vdw_bin8_lo0(bin, max_lo0);
    const double q0_val = q0[i];
    const double dr = dq0_drho[i];
    const double dg = dq0_dgradrho[i];
    if (q0_val == x_end && lo0 == max_lo0 && dr == 0.0 && dg == 0.0) {
      if (is_last_ch1) {
        potential[i] = potential[i] + u_pl1[i];
      }
      continue;
    }
    const double u0 = u_pl0[i];
    const double u1 = u_pl1[i];
    const int hi0 = lo0 + 1;
    const double q_lo = q_mesh[lo0];
    const double q_hi = q_mesh[hi0];
    const double inv = tab[VDW_TAB_W * lo0 + 0];
    const double dq_6 = tab[VDW_TAB_W * lo0 + 1];
    const double c26 = tab[VDW_TAB_W * lo0 + 2];
    const double a = (q0_val == q_lo) ? 1.0 : (q_hi - q0_val) * inv;
    const double b = (q0_val == q_hi) ? 1.0 : (q0_val - q_lo) * inv;
    const double a2 = a * a;
    const double b2 = b * b;
    const double c = (a2 * a - a) * c26;
    const double d = (b2 * b - b) * c26;
    const double e = (3.0 * a2 - 1.0) * dq_6;
    const double f = (3.0 * b2 - 1.0) * dq_6;

    const double y_lo0 = (ch0 == lo0) ? 1.0 : 0.0;
    const double y_hi0 = (ch0 == hi0) ? 1.0 : 0.0;
    const double d2_lo0 = d2y_ch0[lo0];
    const double d2_hi0 = d2y_ch0[hi0];
    const double dP_dq0_0 = (((y_hi0 - y_lo0) * inv) - e * d2_lo0) + f * d2_hi0;
    const double P0 =
        (((a * y_lo0) + (b * y_hi0)) + (c * d2_lo0)) + (d * d2_hi0);
    double pot = potential[i] + u0 * (P0 + dP_dq0_0 * dr);

    const double y_lo1 = (ch1 == lo0) ? 1.0 : 0.0;
    const double y_hi1 = (ch1 == hi0) ? 1.0 : 0.0;
    const double d2_lo1 = d2y_ch1[lo0];
    const double d2_hi1 = d2y_ch1[hi0];
    const double dP_dq0_1 = (((y_hi1 - y_lo1) * inv) - e * d2_lo1) + f * d2_hi1;
    const double P1 =
        (((a * y_lo1) + (b * y_hi1)) + (c * d2_lo1)) + (d * d2_hi1);
    potential[i] = pot + u1 * (P1 + dP_dq0_1 * dr);

    if (q0_val != x_end) {
      double hp = hpot[i] + (u0 * dP_dq0_0) * dg;
      hpot[i] = hp + (u1 * dP_dq0_1) * dg;
    }
  }
}

#if defined(__AVX512F__) && defined(__AVX512VL__)
typedef struct {
  __m512d t0, t1, t2;
} vdw_tab24;

static inline vdw_tab24 vdw_tab24_load(const double *src, const int stride,
                                       const int n) {
  double buf[24] = {0.0};
  for (int k = 0; k < n; k++) {
    buf[k] = src[stride * k];
  }
  vdw_tab24 t;
  t.t0 = _mm512_loadu_pd(buf);
  t.t1 = _mm512_loadu_pd(buf + 8);
  t.t2 = _mm512_loadu_pd(buf + 16);
  return t;
}

static inline __m512d vdw_tab24_get(const vdw_tab24 *t, const __m512i idx,
                                    const __mmask8 m_hi) {
  const __m512d lo = _mm512_permutex2var_pd(t->t0, idx, t->t1);
  const __m512d hi = _mm512_permutexvar_pd(idx, t->t2);
  return _mm512_mask_blend_pd(m_hi, lo, hi);
}

static inline __m512i vdw_bin8_load8(const int8_t *bin8, const int max_lo0,
                                     __mmask8 *m_sent) {
  int64_t raw;
  memcpy(&raw, bin8, 8);
  const __m512i bin = _mm512_cvtepi8_epi64(_mm_cvtsi64_si128(raw));
  const __m512i v_max = _mm512_set1_epi64(max_lo0);
  *m_sent = _mm512_cmplt_epi64_mask(bin, _mm512_setzero_si512());
  __m512i lo0 = _mm512_sub_epi64(bin, _mm512_set1_epi64(1));
  lo0 = _mm512_min_epi64(_mm512_max_epi64(lo0, _mm512_setzero_si512()), v_max);
  return _mm512_mask_mov_epi64(lo0, *m_sent, v_max);
}

static inline void vdw_d2_lookup24(const double buf[24], const __m512i lo0,
                                   const __m512i hi0, const __mmask8 m_lo16,
                                   const __mmask8 m_hi16, __m512d *d2_lo,
                                   __m512d *d2_hi) {
  vdw_tab24 d2t;
  d2t.t0 = _mm512_loadu_pd(buf);
  d2t.t1 = _mm512_loadu_pd(buf + 8);
  d2t.t2 = _mm512_loadu_pd(buf + 16);
  *d2_lo = vdw_tab24_get(&d2t, lo0, m_lo16);
  *d2_hi = vdw_tab24_get(&d2t, hi0, m_hi16);
}
#endif

void cp2k_vdw_spline_theta_plane_b8_k2(
    const int n_plane, const int nqs, const int ch0,
    const double *restrict q_mesh, const double *restrict d2y_ch0,
    const double *restrict d2y_ch1, const double *restrict q0,
    const double *restrict rho, const int8_t *restrict bin8,
    double *restrict r_pl0, double *restrict r_pl1) {
  if (n_plane <= 0 || nqs < 2 || ch0 < 0 || ch0 + 1 >= nqs) {
    return;
  }
  double tab[VDW_TAB_W * (nqs - 1)];
  vdw_interval_table(nqs, q_mesh, tab);
  int i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
  if (nqs <= 24) {
    const int ch1 = ch0 + 1;
    const int max_lo0 = nqs - 2;
    const vdw_tab24 t_q = vdw_tab24_load(q_mesh, 1, nqs);
    const vdw_tab24 t_inv = vdw_tab24_load(tab + 0, VDW_TAB_W, nqs - 1);
    const vdw_tab24 t_dq2_6 = vdw_tab24_load(tab + 2, VDW_TAB_W, nqs - 1);
    double d2_buf0[24] = {0.0}, d2_buf1[24] = {0.0};
    for (int k = 0; k < nqs; k++) {
      d2_buf0[k] = d2y_ch0[k];
      d2_buf1[k] = d2y_ch1[k];
    }
    const __m512i v_max_lo0 = _mm512_set1_epi64(max_lo0);
    const __m512i v_ch0 = _mm512_set1_epi64(ch0);
    const __m512i v_ch1 = _mm512_set1_epi64(ch1);
    const __m512i v_one_i = _mm512_set1_epi64(1);
    const __m512i v_16 = _mm512_set1_epi64(16);
    const __m512d v_x_end = _mm512_set1_pd(q_mesh[nqs - 1]);
    const __m512d v_zero = _mm512_setzero_pd();
    const __m512d v_val_end1 = _mm512_set1_pd((ch1 == nqs - 1) ? 1.0 : 0.0);
    const __m512d v_one = _mm512_set1_pd(1.0);
    for (; i <= n_plane - 8; i += 8) {
      __mmask8 m_sent;
      const __m512i lo0 = vdw_bin8_load8(bin8 + i, max_lo0, &m_sent);
      const __m512d vrho = _mm512_loadu_pd(rho + i);
      if (m_sent == (__mmask8)0xFF) {
        _mm512_storeu_pd(r_pl0 + i, _mm512_mul_pd(v_zero, vrho));
        _mm512_storeu_pd(r_pl1 + i, _mm512_mul_pd(v_val_end1, vrho));
        continue;
      }
      const __m512d vq0 = _mm512_loadu_pd(q0 + i);
      const __mmask8 m_end =
          m_sent | (_mm512_cmp_pd_mask(vq0, v_x_end, _CMP_EQ_OQ) &
                    _mm512_cmpeq_epi64_mask(lo0, v_max_lo0));
      if (m_end == (__mmask8)0xFF) {
        _mm512_storeu_pd(r_pl0 + i, _mm512_mul_pd(v_zero, vrho));
        _mm512_storeu_pd(r_pl1 + i, _mm512_mul_pd(v_val_end1, vrho));
        continue;
      }
      const __m512i hi0 = _mm512_add_epi64(lo0, v_one_i);
      const __mmask8 m_lo16 = _mm512_cmpge_epi64_mask(lo0, v_16);
      const __mmask8 m_hi16 = _mm512_cmpge_epi64_mask(hi0, v_16);
      const __m512d q_lo = vdw_tab24_get(&t_q, lo0, m_lo16);
      const __m512d q_hi = vdw_tab24_get(&t_q, hi0, m_hi16);
      const __m512d inv = vdw_tab24_get(&t_inv, lo0, m_lo16);
      const __m512d c26 = vdw_tab24_get(&t_dq2_6, lo0, m_lo16);
      const __m512d a = _mm512_mask_mov_pd(
          _mm512_mul_pd(_mm512_sub_pd(q_hi, vq0), inv),
          _mm512_cmp_pd_mask(vq0, q_lo, _CMP_EQ_OQ), v_one);
      const __m512d b = _mm512_mask_mov_pd(
          _mm512_mul_pd(_mm512_sub_pd(vq0, q_lo), inv),
          _mm512_cmp_pd_mask(vq0, q_hi, _CMP_EQ_OQ), v_one);
      const __m512d c = _mm512_mul_pd(
          _mm512_sub_pd(_mm512_mul_pd(_mm512_mul_pd(a, a), a), a), c26);
      const __m512d d = _mm512_mul_pd(
          _mm512_sub_pd(_mm512_mul_pd(_mm512_mul_pd(b, b), b), b), c26);

      __m512d d2_lo, d2_hi;
      vdw_d2_lookup24(d2_buf0, lo0, hi0, m_lo16, m_hi16, &d2_lo, &d2_hi);
      {
        const __m512d y_lo =
            _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(lo0, v_ch0), v_one);
        const __m512d y_hi =
            _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(hi0, v_ch0), v_one);
        const __m512d t1 =
            _mm512_add_pd(_mm512_mul_pd(a, y_lo), _mm512_mul_pd(b, y_hi));
        const __m512d t2 =
            _mm512_add_pd(_mm512_mul_pd(c, d2_lo), _mm512_mul_pd(d, d2_hi));
        const __m512d val =
            _mm512_mask_blend_pd(m_end, _mm512_add_pd(t1, t2), v_zero);
        _mm512_storeu_pd(r_pl0 + i, _mm512_mul_pd(val, vrho));
      }

      vdw_d2_lookup24(d2_buf1, lo0, hi0, m_lo16, m_hi16, &d2_lo, &d2_hi);
      {
        const __m512d y_lo =
            _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(lo0, v_ch1), v_one);
        const __m512d y_hi =
            _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(hi0, v_ch1), v_one);
        const __m512d t1 =
            _mm512_add_pd(_mm512_mul_pd(a, y_lo), _mm512_mul_pd(b, y_hi));
        const __m512d t2 =
            _mm512_add_pd(_mm512_mul_pd(c, d2_lo), _mm512_mul_pd(d, d2_hi));
        const __m512d val =
            _mm512_mask_blend_pd(m_end, _mm512_add_pd(t1, t2), v_val_end1);
        _mm512_storeu_pd(r_pl1 + i, _mm512_mul_pd(val, vrho));
      }
    }
  }
#endif
  vdw_spline_theta_b8_k2_scalar(i, n_plane, nqs, ch0, q_mesh, d2y_ch0, d2y_ch1,
                                tab, q0, rho, bin8, r_pl0, r_pl1);
}

void cp2k_vdw_accum_pot_plane_b8_k2(
    const int n_plane, const int nqs, const int ch0,
    const double *restrict q_mesh, const double *restrict d2y_ch0,
    const double *restrict d2y_ch1, const double *restrict q0,
    const double *restrict dq0_drho, const double *restrict dq0_dgradrho,
    const int8_t *restrict bin8, const double *restrict u_pl0,
    const double *restrict u_pl1, double *restrict potential,
    double *restrict hpot) {
  if (n_plane <= 0 || nqs < 2 || ch0 < 0 || ch0 + 1 >= nqs) {
    return;
  }
  double tab[VDW_TAB_W * (nqs - 1)];
  vdw_interval_table(nqs, q_mesh, tab);
  int i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
  if (nqs <= 24) {
    const int ch1 = ch0 + 1;
    const int max_lo0 = nqs - 2;
    const int is_last_ch1 = (ch1 == nqs - 1);
    const vdw_tab24 t_q = vdw_tab24_load(q_mesh, 1, nqs);
    const vdw_tab24 t_inv = vdw_tab24_load(tab + 0, VDW_TAB_W, nqs - 1);
    const vdw_tab24 t_dq_6 = vdw_tab24_load(tab + 1, VDW_TAB_W, nqs - 1);
    const vdw_tab24 t_dq2_6 = vdw_tab24_load(tab + 2, VDW_TAB_W, nqs - 1);
    double d2_buf0[24] = {0.0}, d2_buf1[24] = {0.0};
    for (int k = 0; k < nqs; k++) {
      d2_buf0[k] = d2y_ch0[k];
      d2_buf1[k] = d2y_ch1[k];
    }
    const __m512i v_max_lo0 = _mm512_set1_epi64(max_lo0);
    const __m512i v_ch0 = _mm512_set1_epi64(ch0);
    const __m512i v_ch1 = _mm512_set1_epi64(ch1);
    const __m512i v_one_i = _mm512_set1_epi64(1);
    const __m512i v_16 = _mm512_set1_epi64(16);
    const __m512d v_zero = _mm512_setzero_pd();
    const __m512d v_one = _mm512_set1_pd(1.0);
    const __m512d v_three = _mm512_set1_pd(3.0);
    const __m512d v_x_end = _mm512_set1_pd(q_mesh[nqs - 1]);
    for (; i <= n_plane - 8; i += 8) {
      __mmask8 m_sent;
      const __m512i lo0 = vdw_bin8_load8(bin8 + i, max_lo0, &m_sent);
      if (m_sent == (__mmask8)0xFF) {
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
      if (m_skip == (__mmask8)0xFF) {
        if (is_last_ch1) {
          _mm512_storeu_pd(potential + i,
                           _mm512_add_pd(_mm512_loadu_pd(potential + i),
                                         _mm512_loadu_pd(u_pl1 + i)));
        }
        continue;
      }
      const __m512i hi0 = _mm512_add_epi64(lo0, v_one_i);
      const __mmask8 m_lo16 = _mm512_cmpge_epi64_mask(lo0, v_16);
      const __mmask8 m_hi16 = _mm512_cmpge_epi64_mask(hi0, v_16);
      const __m512d q_lo = vdw_tab24_get(&t_q, lo0, m_lo16);
      const __m512d q_hi = vdw_tab24_get(&t_q, hi0, m_hi16);
      const __m512d inv = vdw_tab24_get(&t_inv, lo0, m_lo16);
      const __m512d dq_6v = vdw_tab24_get(&t_dq_6, lo0, m_lo16);
      const __m512d c26 = vdw_tab24_get(&t_dq2_6, lo0, m_lo16);
      const __m512d a = _mm512_mask_mov_pd(
          _mm512_mul_pd(_mm512_sub_pd(q_hi, vq0), inv),
          _mm512_cmp_pd_mask(vq0, q_lo, _CMP_EQ_OQ), v_one);
      const __m512d b = _mm512_mask_mov_pd(
          _mm512_mul_pd(_mm512_sub_pd(vq0, q_lo), inv),
          _mm512_cmp_pd_mask(vq0, q_hi, _CMP_EQ_OQ), v_one);
      const __m512d a2 = _mm512_mul_pd(a, a);
      const __m512d b2 = _mm512_mul_pd(b, b);
      const __m512d c =
          _mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(a2, a), a), c26);
      const __m512d d =
          _mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(b2, b), b), c26);
      const __m512d e = _mm512_mul_pd(
          _mm512_sub_pd(_mm512_mul_pd(v_three, a2), v_one), dq_6v);
      const __m512d f = _mm512_mul_pd(
          _mm512_sub_pd(_mm512_mul_pd(v_three, b2), v_one), dq_6v);
      const __mmask8 m_active = (__mmask8)(~m_skip);
      const __mmask8 m_hpot =
          _mm512_cmp_pd_mask(vq0, v_x_end, _CMP_NEQ_UQ) & (__mmask8)(~m_sent);
      __m512d vpot = _mm512_loadu_pd(potential + i);
      __m512d vhpot = (m_hpot != 0) ? _mm512_loadu_pd(hpot + i) : v_zero;

      __m512d d2_lo, d2_hi;
      vdw_d2_lookup24(d2_buf0, lo0, hi0, m_lo16, m_hi16, &d2_lo, &d2_hi);
      {
        const __m512d vu0 = _mm512_loadu_pd(u_pl0 + i);
        const __m512d y_lo =
            _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(lo0, v_ch0), v_one);
        const __m512d y_hi =
            _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(hi0, v_ch0), v_one);
        const __m512d dP_dq0 = _mm512_add_pd(
            _mm512_sub_pd(_mm512_mul_pd(_mm512_sub_pd(y_hi, y_lo), inv),
                          _mm512_mul_pd(e, d2_lo)),
            _mm512_mul_pd(f, d2_hi));
        const __m512d P =
            _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(a, y_lo),
                                                      _mm512_mul_pd(b, y_hi)),
                                        _mm512_mul_pd(c, d2_lo)),
                          _mm512_mul_pd(d, d2_hi));
        const __m512d pot_add =
            _mm512_mul_pd(vu0, _mm512_add_pd(P, _mm512_mul_pd(dP_dq0, vdr)));
        vpot = _mm512_mask_add_pd(vpot, m_active, vpot, pot_add);
        if (m_hpot != 0) {
          const __m512d pref0 =
              _mm512_mul_pd(_mm512_mul_pd(vu0, dP_dq0), vdg);
          vhpot = _mm512_mask_add_pd(vhpot, m_hpot, vhpot, pref0);
        }
      }

      vdw_d2_lookup24(d2_buf1, lo0, hi0, m_lo16, m_hi16, &d2_lo, &d2_hi);
      {
        const __m512d vu1 = _mm512_loadu_pd(u_pl1 + i);
        const __m512d y_lo =
            _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(lo0, v_ch1), v_one);
        const __m512d y_hi =
            _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(hi0, v_ch1), v_one);
        const __m512d dP_dq0 = _mm512_add_pd(
            _mm512_sub_pd(_mm512_mul_pd(_mm512_sub_pd(y_hi, y_lo), inv),
                          _mm512_mul_pd(e, d2_lo)),
            _mm512_mul_pd(f, d2_hi));
        const __m512d P =
            _mm512_add_pd(_mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(a, y_lo),
                                                      _mm512_mul_pd(b, y_hi)),
                                        _mm512_mul_pd(c, d2_lo)),
                          _mm512_mul_pd(d, d2_hi));
        const __m512d pot_add =
            _mm512_mul_pd(vu1, _mm512_add_pd(P, _mm512_mul_pd(dP_dq0, vdr)));
        if (is_last_ch1) {
          const __m512d upd = _mm512_mask_blend_pd(m_skip, pot_add, vu1);
          _mm512_storeu_pd(potential + i, _mm512_add_pd(vpot, upd));
        } else {
          _mm512_storeu_pd(potential + i,
                           _mm512_mask_add_pd(vpot, m_active, vpot, pot_add));
        }
        if (m_hpot != 0) {
          const __m512d pref1 =
              _mm512_mul_pd(_mm512_mul_pd(vu1, dP_dq0), vdg);
          _mm512_storeu_pd(hpot + i,
                           _mm512_mask_add_pd(vhpot, m_hpot, vhpot, pref1));
        }
      }
    }
  }
#endif
  vdw_accum_pot_b8_k2_scalar(i, n_plane, nqs, ch0, q_mesh, d2y_ch0, d2y_ch1,
                             tab, q0, dq0_drho, dq0_dgradrho, bin8, u_pl0,
                             u_pl1, potential, hpot);
}

/*******************************************************************************
 * \brief get_q0_on_grid_vdw (Dion eqs. 11-12, Soler eq. 5):
 *        Dispatches to target-agnostic MLIR kernel (cp2k_mlir_vdw_q0) when
 *        built with __MLIR and enabled, else portable C17 fallback.
 ******************************************************************************/
#define VDW_PI 3.14159265358979323846264338
#define VDW_C_KF 3.09366772628013598e+00
#define VDW_C_RS 6.20350490899399976e-01
#define VDW_LDA_A 0.031091
#define VDW_LDA_A1 0.2137
#define VDW_LDA_B1 7.5957
#define VDW_LDA_B2 3.5876
#define VDW_LDA_B3 1.6382
#define VDW_LDA_B4 0.49294

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, cold, optimize("fp-contract=off")))
#elif defined(__GNUC__)
__attribute__((noinline, cold))
#endif
static void vdw_get_q0_vdw_exact_point(const double rho, const double gxi,
                                       const double gyi, const double gzi,
                                       const double q_cut, const double q_min,
                                       const double Z_ab, const double epsr,
                                       double *q0_out, double *dr_out,
                                       double *dg_out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp exceptions(strict)
#endif
  if (rho < epsr) {
    *q0_out = q_cut;
    *dr_out = 0.0;
    *dg_out = 0.0;
    return;
  }
  const double kF = pow(3.0 * VDW_PI * VDW_PI * rho, 1.0 / 3.0);
  const double r_s = pow(3.0 / (4.0 * VDW_PI * rho), 1.0 / 3.0);
  const double sqrt_r_s = sqrt(r_s);
  const double g2 = gxi * gxi + gyi * gyi + gzi * gzi;
  const double grad_corr = (-Z_ab) / (36.0 * kF * (rho * rho)) * g2;
  const double lda1 = 8.0 * VDW_PI / 3.0 * (VDW_LDA_A * (1.0 + VDW_LDA_A1 * r_s));
  const double lda2 =
      2.0 * VDW_LDA_A *
      (VDW_LDA_B1 * sqrt_r_s + VDW_LDA_B2 * r_s +
       VDW_LDA_B3 * r_s * sqrt_r_s + VDW_LDA_B4 * r_s * r_s);
  const double log_term = log(1.0 + 1.0 / lda2);
  const double q = kF + lda1 * log_term + grad_corr;
  const double alpha = q / q_cut;
  double deriv = 0.0, mult = 1.0, exponent = 0.0;
  for (int m = 1; m <= 12; m++) {
    deriv += mult;
    mult *= alpha;
    exponent += mult / (double)m;
  }
  const double exp_neg = exp(-exponent);
  double q0_val = q_cut * (1.0 - exp_neg);
  const double dq0_dq = deriv * exp_neg;
  if (q0_val < q_min) {
    q0_val = q_min;
  }
  *q0_out = q0_val;
  *dr_out = dq0_dq *
            (kF / 3.0 - 7.0 / 3.0 * grad_corr -
             8.0 * VDW_PI / 9.0 * VDW_LDA_A * VDW_LDA_A1 * r_s * log_term +
             lda1 / (lda2 * (1.0 + lda2)) *
                 (2.0 * VDW_LDA_A *
                  (VDW_LDA_B1 / 6.0 * sqrt_r_s + VDW_LDA_B2 / 3.0 * r_s +
                   VDW_LDA_B3 / 2.0 * r_s * sqrt_r_s +
                   2.0 * VDW_LDA_B4 / 3.0 * r_s * r_s)));
  *dg_out = rho * dq0_dq * 2.0 * (-Z_ab) / (36.0 * kF * (rho * rho));
}

void cp2k_vdw_get_q0_vdw(const int n, const double q_cut, const double q_min,
                         const double Z_ab, const double epsr,
                         const double *restrict total_rho,
                         const double *restrict gx, const double *restrict gy,
                         const double *restrict gz, double *restrict q0,
                         double *restrict dq0_drho,
                         double *restrict dq0_dgradrho) {
  if (n <= 0) {
    return;
  }
#if defined(__MLIR)
  if (cp2k_mlir_vdw_is_enabled()) {
    cp2k_mlir_vdw_q0(n, q_cut, q_min, Z_ab, epsr, total_rho, gx, gy, gz, q0,
                     dq0_drho, dq0_dgradrho);
    return;
  }
#endif
  const double c_lda1 = (8.0 * VDW_PI / 3.0) * VDW_LDA_A;
  const double c_2a = 2.0 * VDW_LDA_A;
  const double c_dlda1 = (8.0 * VDW_PI / 9.0) * VDW_LDA_A * VDW_LDA_A1;
  const double c_b1_6 = VDW_LDA_B1 / 6.0;
  const double c_b2_3 = VDW_LDA_B2 / 3.0;
  const double c_b3_2 = VDW_LDA_B3 / 2.0;
  const double c_2b4_3 = (2.0 * VDW_LDA_B4) / 3.0;
  const double inv_3 = 1.0 / 3.0;
  const double c_7_3 = 7.0 / 3.0;
  const double neg_zab = -Z_ab;
  const double inv_q_cut = 1.0 / q_cut;
  const double inv2 = 1.0 / 2.0, inv3 = 1.0 / 3.0, inv4 = 1.0 / 4.0;
  const double inv5 = 1.0 / 5.0, inv6 = 1.0 / 6.0, inv7 = 1.0 / 7.0;
  const double inv8 = 1.0 / 8.0, inv9 = 1.0 / 9.0, inv10 = 1.0 / 10.0;
  const double inv11 = 1.0 / 11.0, inv12 = 1.0 / 12.0;

  for (int i = 0; i < n; i++) {
    const double rho = total_rho[i];
    if (rho < epsr) {
      q0[i] = q_cut;
      dq0_drho[i] = 0.0;
      dq0_dgradrho[i] = 0.0;
      continue;
    }
    const double cbrt_rho = cbrt(rho);
    const double kF = VDW_C_KF * cbrt_rho;
    const double r_s = VDW_C_RS / cbrt_rho;
    const double sqrt_r_s = sqrt(r_s);
    const double r_s_32 = r_s * sqrt_r_s;
    const double r_s2 = r_s * r_s;

    const double gxi = gx[i], gyi = gy[i], gzi = gz[i];
    const double g2 = MULADD(gxi, gxi, MULADD(gyi, gyi, gzi * gzi));
    const double gpref = neg_zab / (36.0 * kF * (rho * rho));
    const double grad_corr = gpref * g2;

    const double lda1 = c_lda1 * MULADD(VDW_LDA_A1, r_s, 1.0);
    const double lda2 =
        c_2a * MULADD(VDW_LDA_B4, r_s2,
                      MULADD(VDW_LDA_B3, r_s_32,
                             MULADD(VDW_LDA_B2, r_s, VDW_LDA_B1 * sqrt_r_s)));
    const double inv_lda2 = 1.0 / lda2;
    const double log_term = log(1.0 + inv_lda2);

    const double q = kF + MULADD(lda1, log_term, grad_corr);
    const double a = q * inv_q_cut;
    if (__builtin_expect(!(fabs(a) < 1.0e24), 0)) {
      vdw_get_q0_vdw_exact_point(rho, gxi, gyi, gzi, q_cut, q_min, Z_ab, epsr,
                                 q0 + i, dq0_drho + i, dq0_dgradrho + i);
      continue;
    }
    const double a2 = a * a;
    const double a4 = a2 * a2;
    const double a8 = a4 * a4;
    const double p0 = MULADD(a2, MULADD(inv4, a, inv3), MULADD(inv2, a, 1.0));
    const double p1 = MULADD(a2, MULADD(inv8, a, inv7), MULADD(inv6, a, inv5));
    const double p2 =
        MULADD(a2, MULADD(inv12, a, inv11), MULADD(inv10, a, inv9));
    const double exponent = a * MULADD(a8, p2, MULADD(a4, p1, p0));
    if (__builtin_expect(exponent >= 35.0 && exponent <= 40.0, 0)) {
      vdw_get_q0_vdw_exact_point(rho, gxi, gyi, gzi, q_cut, q_min, Z_ab, epsr,
                                 q0 + i, dq0_drho + i, dq0_dgradrho + i);
      continue;
    }
    const double dq0_dq_poly = (1.0 + a) * (1.0 + a2) * (1.0 + a4 + a8);

    const double exp_neg = exp(-exponent);
    double q0_val = q_cut * (1.0 - exp_neg);
    const double dq0_dq = dq0_dq_poly * exp_neg;

    if (q0_val < q_min) {
      q0_val = q_min;
    }
    q0[i] = q0_val;

    const double dlda2 =
        c_2a * MULADD(c_2b4_3, r_s2,
                      MULADD(c_b3_2, r_s_32,
                             MULADD(c_b2_3, r_s, c_b1_6 * sqrt_r_s)));
    const double t4 = (lda1 * dlda2) * inv_lda2 / (1.0 + lda2);
    const double dq_drho_rho =
        kF * inv_3 - c_7_3 * grad_corr - c_dlda1 * r_s * log_term + t4;
    dq0_drho[i] = dq0_dq * dq_drho_rho;
    dq0_dgradrho[i] = (2.0 * rho * gpref) * dq0_dq;
  }
}

/*******************************************************************************
 * \brief Exact knot check & fallback vdW_energy_half_nqs20 (used only when
 *        __MLIR is disabled or CP2K_MLIR_VDW=0).
 ******************************************************************************/
int cp2k_vdw_k_knot_check(const double k, const double dk, const int nr_points,
                          int *k_i_out) {
  if (!(isfinite(k) && k >= 0.0 && isfinite(dk) && dk > 0.0 && nr_points > 0 &&
        k < (double)nr_points * dk)) {
    return -1;
  }
  const double q_div = k / dk;
  int k_i =
      (q_div >= (double)(nr_points - 1)) ? (nr_points - 1) : (int)q_div;
  if (k_i < 0)
    k_i = 0;

#if defined(__FMA__)
  if (__builtin_expect(dk >= 1e-280, 1)) {
    if (fma(-((double)k_i), dk, k) == 0.0) {
      *k_i_out = k_i;
      return 1;
    }
    if (fma(-((double)(k_i + 1)), dk, k) == 0.0) {
      *k_i_out = k_i + 1;
      return 1;
    }
    *k_i_out = k_i;
    return 0;
  }
#endif
  *k_i_out = k_i;
  return (fmod(k, dk) == 0.0) ? 1 : 0;
}

static inline double vdw_mul_no_fma(const double x, const double y) {
  double p = x * y;
#if defined(__clang__) && (defined(__x86_64__) || defined(__i386__))
  __asm__("" : "+x"(p));
#endif
  return p;
}

VDW_NO_FP_CONTRACT
static inline const double *
vdw_select_kernel_nqs20(const double k, const double dk, const double c_const,
                        const int nr_points, const double *kernel,
                        const double *d2phi_dk2, double *kernel_of_k,
                        int *status) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  int k_i = 0;
  const int kind = cp2k_vdw_k_knot_check(k, dk, nr_points, &k_i);
  if (__builtin_expect(kind < 0, 0)) {
    *status = -1;
    return NULL;
  }
  if (__builtin_expect(kind > 0, 0)) {
    return kernel + (size_t)k_i * 400U;
  }
  const double A = (vdw_mul_no_fma(dk, (double)k_i + 1.0) - k) / dk;
  const double B = (k - vdw_mul_no_fma(dk, (double)k_i)) / dk;
  const double C = (vdw_mul_no_fma(A * A, A) - A) * c_const;
  const double D = (vdw_mul_no_fma(B * B, B) - B) * c_const;
  cp2k_vdw_interp_kernel(400, A, B, C, D, kernel + (size_t)k_i * 400U,
                         kernel + (size_t)(k_i + 1) * 400U,
                         d2phi_dk2 + (size_t)k_i * 400U,
                         d2phi_dk2 + (size_t)(k_i + 1) * 400U, kernel_of_k);
  return kernel_of_k;
}

static inline double vdw_dot20_complex(const double *u_re, const double *u_im,
                                       const double *t_re, const double *t_im) {
  double s = 0.0;
  for (int iq = 0; iq < 20; iq++) {
    s += u_re[iq] * t_re[iq] + u_im[iq] * t_im[iq];
  }
  return s;
}

#define VDW_EH_R_BLK 4
#define VDW_EH_L_BLK 16

typedef struct {
  double t1_re[VDW_EH_R_BLK][VDW_EH_L_BLK][20];
  double t1_im[VDW_EH_R_BLK][VDW_EH_L_BLK][20];
  double t2_re[VDW_EH_R_BLK][VDW_EH_L_BLK][20];
  double t2_im[VDW_EH_R_BLK][VDW_EH_L_BLK][20];
  double kernel_of_k[400];
} vdw_eh_tile_t;

VDW_NO_FP_CONTRACT
int cp2k_vdw_energy_half_nqs20(const int nx, const int ny, const int nz,
                               const int nz_h, const int nray_alloc,
                               const int ray_off_loc, const int r_start,
                               const int r_end, const double b2_x,
                               const double b2_y, const double b2_z,
                               const double inv_N, const double dk,
                               const int nr_points, const int energy_only,
                               const double *kernel, const double *d2phi_dk2,
                               double _Complex *thetas_h, double *e_acc_out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  *e_acc_out = 0.0;
  if (r_start >= r_end || nx <= 0)
    return 0;

  vdw_eh_tile_t *ws = (vdw_eh_tile_t *)malloc(sizeof(vdw_eh_tile_t));
  if (!ws)
    return -2;

  const int even_nx = ((nx & 1) == 0);
  const int even_nz = ((nz & 1) == 0);
  const int l_half = (nx - 1) / 2;
  const int ny_half = (ny - 1) / 2;
  const int nz_half = nz / 2;
  const int nx_half = nx / 2;
  const double c_const = (dk * dk) / 6.0;
  const size_t ray_stride = (size_t)nx;
  const size_t ch_stride = (size_t)nray_alloc * ray_stride;

  double u1_re[20], u1_im[20], u2_re[20], u2_im[20];
  double g2_yz[VDW_EH_R_BLK];
  double w_ray[VDW_EH_R_BLK];
  double e_acc = 0.0;
  int status = 0;

  for (int r0 = r_start; r0 < r_end; r0 += VDW_EH_R_BLK) {
    const int nr =
        (r_end - r0 < VDW_EH_R_BLK) ? (r_end - r0) : VDW_EH_R_BLK;

    for (int r = 0; r < nr; r++) {
      const int g_ray0 = ray_off_loc + r0 + r;
      const int iz_h0 = g_ray0 % nz_h;
      const int iy0 = g_ray0 / nz_h;
      const int ky = (iy0 > ny_half) ? (iy0 - ny) : iy0;
      g2_yz[r] = (double)ky * (double)ky * b2_y +
                 (double)iz_h0 * (double)iz_h0 * b2_z;
      w_ray[r] = (iz_h0 == 0 || (even_nz && iz_h0 == nz_half)) ? 1.0 : 2.0;
    }

    for (int iq = 0; iq < 20; iq++) {
      const double _Complex *ch_base = thetas_h + (size_t)iq * ch_stride;
      for (int r = 0; r < nr; r++) {
        double c[2];
        memcpy(c, ch_base + (size_t)(r0 + r) * ray_stride, sizeof(c));
        ws->t1_re[r][0][iq] = c[0];
        ws->t1_im[r][0][iq] = c[1];
      }
    }
    for (int r = 0; r < nr; r++) {
      const double g = sqrt(g2_yz[r]);
      const double *kptr = vdw_select_kernel_nqs20(
          g, dk, c_const, nr_points, kernel, d2phi_dk2, ws->kernel_of_k,
          &status);
      if (__builtin_expect(status != 0, 0))
        goto cleanup;
      cp2k_vdw_matvec_b1(20, kptr, ws->t1_re[r][0], ws->t1_im[r][0], u1_re,
                         u1_im);
      e_acc += w_ray[r] *
               vdw_dot20_complex(u1_re, u1_im, ws->t1_re[r][0],
                                 ws->t1_im[r][0]);
      if (!energy_only) {
        for (int iq = 0; iq < 20; iq++) {
          ws->t1_re[r][0][iq] = inv_N * u1_re[iq];
          ws->t1_im[r][0][iq] = inv_N * u1_im[iq];
        }
      }
    }
    if (!energy_only) {
      for (int iq = 0; iq < 20; iq++) {
        double _Complex *ch_base = thetas_h + (size_t)iq * ch_stride;
        for (int r = 0; r < nr; r++) {
          const double c[2] = {ws->t1_re[r][0][iq], ws->t1_im[r][0][iq]};
          memcpy(ch_base + (size_t)(r0 + r) * ray_stride, c, sizeof(c));
        }
      }
    }

    for (int l0 = 1; l0 <= l_half; l0 += VDW_EH_L_BLK) {
      const int nl = (l_half - l0 + 1 < VDW_EH_L_BLK) ? (l_half - l0 + 1)
                                                      : VDW_EH_L_BLK;
      for (int iq = 0; iq < 20; iq++) {
        const double _Complex *ch_base = thetas_h + (size_t)iq * ch_stride;
        for (int r = 0; r < nr; r++) {
          const double _Complex *ray_base =
              ch_base + (size_t)(r0 + r) * ray_stride;
          for (int ll = 0; ll < nl; ll++) {
            double c1[2], c2[2];
            memcpy(c1, ray_base + (size_t)(l0 + ll), sizeof(c1));
            memcpy(c2, ray_base + (size_t)(nx - l0 - ll), sizeof(c2));
            ws->t1_re[r][ll][iq] = c1[0];
            ws->t1_im[r][ll][iq] = c1[1];
            ws->t2_re[r][ll][iq] = c2[0];
            ws->t2_im[r][ll][iq] = c2[1];
          }
        }
      }

      for (int r = 0; r < nr; r++) {
        const double wr = w_ray[r];
        const double g2r = g2_yz[r];
        for (int ll = 0; ll < nl; ll++) {
          const int l = l0 + ll;
          const double g = sqrt((double)l * (double)l * b2_x + g2r);
          const double *kptr = vdw_select_kernel_nqs20(
              g, dk, c_const, nr_points, kernel, d2phi_dk2, ws->kernel_of_k,
              &status);
          if (__builtin_expect(status != 0, 0))
            goto cleanup;
          cp2k_vdw_matvec_b2(20, kptr, ws->t1_re[r][ll], ws->t1_im[r][ll],
                             ws->t2_re[r][ll], ws->t2_im[r][ll], u1_re, u1_im,
                             u2_re, u2_im);
          e_acc += wr * vdw_dot20_complex(u1_re, u1_im, ws->t1_re[r][ll],
                                          ws->t1_im[r][ll]);
          e_acc += wr * vdw_dot20_complex(u2_re, u2_im, ws->t2_re[r][ll],
                                          ws->t2_im[r][ll]);
          if (!energy_only) {
            for (int iq = 0; iq < 20; iq++) {
              ws->t1_re[r][ll][iq] = inv_N * u1_re[iq];
              ws->t1_im[r][ll][iq] = inv_N * u1_im[iq];
              ws->t2_re[r][ll][iq] = inv_N * u2_re[iq];
              ws->t2_im[r][ll][iq] = inv_N * u2_im[iq];
            }
          }
        }
      }

      if (!energy_only) {
        for (int iq = 0; iq < 20; iq++) {
          double _Complex *ch_base = thetas_h + (size_t)iq * ch_stride;
          for (int r = 0; r < nr; r++) {
            double _Complex *ray_base =
                ch_base + (size_t)(r0 + r) * ray_stride;
            for (int ll = 0; ll < nl; ll++) {
              const double c1[2] = {ws->t1_re[r][ll][iq], ws->t1_im[r][ll][iq]};
              const double c2[2] = {ws->t2_re[r][ll][iq], ws->t2_im[r][ll][iq]};
              memcpy(ray_base + (size_t)(l0 + ll), c1, sizeof(c1));
              memcpy(ray_base + (size_t)(nx - l0 - ll), c2, sizeof(c2));
            }
          }
        }
      }
    }

    if (even_nx) {
      const size_t inyq = (size_t)nx_half;
      const double g2_x_nyq = (double)nx_half * (double)nx_half * b2_x;
      for (int iq = 0; iq < 20; iq++) {
        const double _Complex *ch_base = thetas_h + (size_t)iq * ch_stride;
        for (int r = 0; r < nr; r++) {
          double c[2];
          memcpy(c, ch_base + (size_t)(r0 + r) * ray_stride + inyq, sizeof(c));
          ws->t1_re[r][0][iq] = c[0];
          ws->t1_im[r][0][iq] = c[1];
        }
      }
      for (int r = 0; r < nr; r++) {
        const double g = sqrt(g2_x_nyq + g2_yz[r]);
        const double *kptr = vdw_select_kernel_nqs20(
            g, dk, c_const, nr_points, kernel, d2phi_dk2, ws->kernel_of_k,
            &status);
        if (__builtin_expect(status != 0, 0))
          goto cleanup;
        cp2k_vdw_matvec_b1(20, kptr, ws->t1_re[r][0], ws->t1_im[r][0], u1_re,
                           u1_im);
        e_acc += w_ray[r] *
                 vdw_dot20_complex(u1_re, u1_im, ws->t1_re[r][0],
                                   ws->t1_im[r][0]);
        if (!energy_only) {
          for (int iq = 0; iq < 20; iq++) {
            ws->t1_re[r][0][iq] = inv_N * u1_re[iq];
            ws->t1_im[r][0][iq] = inv_N * u1_im[iq];
          }
        }
      }
      if (!energy_only) {
        for (int iq = 0; iq < 20; iq++) {
          double _Complex *ch_base = thetas_h + (size_t)iq * ch_stride;
          for (int r = 0; r < nr; r++) {
            const double c[2] = {ws->t1_re[r][0][iq], ws->t1_im[r][0][iq]};
            memcpy(ch_base + (size_t)(r0 + r) * ray_stride + inyq, c,
                   sizeof(c));
          }
        }
      }
    }
  }

cleanup:
  free(ws);
  *e_acc_out = e_acc;
  return status;
}

/*******************************************************************************
 * \brief 16x16 L1-tiled transpose of Fortran column-major complex(dp) matrix:
 *        Retains evidence-justified AVX-512 4x4 vshuff64x2 block + scalar tail.
 ******************************************************************************/
static inline void vdw_transpose_c16(const int nrows, const int ncols,
                                     const double _Complex *restrict src,
                                     const int src_ld,
                                     double _Complex *restrict dst,
                                     const int dst_ld) {
  const size_t sld = (size_t)src_ld;
  const size_t dld = (size_t)dst_ld;

  for (int c0 = 0; c0 < ncols; c0 += 16) {
    const int nc = (ncols - c0 < 16) ? (ncols - c0) : 16;
    for (int r0 = 0; r0 < nrows; r0 += 16) {
      const int nr = (nrows - r0 < 16) ? (nrows - r0) : 16;
      int c = 0;
#if defined(__AVX512F__)
      for (; c <= nc - 4; c += 4) {
        const size_t sc0 = (size_t)(c0 + c) * sld;
        const size_t sc1 = sc0 + sld;
        const size_t sc2 = sc1 + sld;
        const size_t sc3 = sc2 + sld;
        int r = 0;
        for (; r <= nr - 4; r += 4) {
          const size_t ro = (size_t)(r0 + r);
          const __m512d x0 = _mm512_loadu_pd((const double *)(src + sc0 + ro));
          const __m512d x1 = _mm512_loadu_pd((const double *)(src + sc1 + ro));
          const __m512d x2 = _mm512_loadu_pd((const double *)(src + sc2 + ro));
          const __m512d x3 = _mm512_loadu_pd((const double *)(src + sc3 + ro));
          const __m512d t0 =
              _mm512_shuffle_f64x2(x0, x1, _MM_SHUFFLE(1, 0, 1, 0));
          const __m512d t1 =
              _mm512_shuffle_f64x2(x0, x1, _MM_SHUFFLE(3, 2, 3, 2));
          const __m512d t2 =
              _mm512_shuffle_f64x2(x2, x3, _MM_SHUFFLE(1, 0, 1, 0));
          const __m512d t3 =
              _mm512_shuffle_f64x2(x2, x3, _MM_SHUFFLE(3, 2, 3, 2));
          const __m512d y0 =
              _mm512_shuffle_f64x2(t0, t2, _MM_SHUFFLE(2, 0, 2, 0));
          const __m512d y1 =
              _mm512_shuffle_f64x2(t0, t2, _MM_SHUFFLE(3, 1, 3, 1));
          const __m512d y2 =
              _mm512_shuffle_f64x2(t1, t3, _MM_SHUFFLE(2, 0, 2, 0));
          const __m512d y3 =
              _mm512_shuffle_f64x2(t1, t3, _MM_SHUFFLE(3, 1, 3, 1));
          const size_t co = (size_t)(c0 + c);
          const size_t dr0 = (size_t)(r0 + r) * dld + co;
          _mm512_storeu_pd((double *)(dst + dr0), y0);
          _mm512_storeu_pd((double *)(dst + dr0 + dld), y1);
          _mm512_storeu_pd((double *)(dst + dr0 + 2U * dld), y2);
          _mm512_storeu_pd((double *)(dst + dr0 + 3U * dld), y3);
        }
        for (; r < nr; r++) {
          const size_t ro = (size_t)(r0 + r);
          const size_t dr = (size_t)(r0 + r) * dld + (size_t)(c0 + c);
          dst[dr] = src[sc0 + ro];
          dst[dr + 1U] = src[sc1 + ro];
          dst[dr + 2U] = src[sc2 + ro];
          dst[dr + 3U] = src[sc3 + ro];
        }
      }
#endif
      for (; c < nc; c++) {
        const size_t sc = (size_t)(c0 + c) * sld;
        const size_t co = (size_t)(c0 + c);
        for (int r = 0; r < nr; r++) {
          const size_t ro = (size_t)(r0 + r);
          const size_t dr = (size_t)(r0 + r) * dld + co;
          dst[dr] = src[sc + ro];
        }
      }
    }
  }
}

void cp2k_vdw_x_pack_b16(const int nx, const int pitch_loc, const int r0,
                         const int nb, const double _Complex *restrict sbuf_h,
                         double _Complex *restrict scratch) {
  if (nx <= 0 || nb <= 0)
    return;
  vdw_transpose_c16(nb, nx, sbuf_h + (size_t)r0, pitch_loc, scratch, nx);
}

void cp2k_vdw_x_unpack_b16(const int nx, const int pitch_loc, const int r0,
                           const int nb,
                           const double _Complex *restrict scratch,
                           double _Complex *restrict sbuf_h) {
  if (nx <= 0 || nb <= 0)
    return;
  vdw_transpose_c16(nx, nb, scratch, nx, sbuf_h + (size_t)r0, pitch_loc);
}

#if defined(__FFTW3)
void cp2k_vdw_x_fft_fw_chunk(const int nx, const int pitch_loc, const int r0,
                             const int nb, void *plan,
                             const double _Complex *restrict sbuf_h,
                             double _Complex *restrict g_2d,
                             double _Complex *restrict scratch_a) {
  if (nx <= 0 || nb <= 0)
    return;
  double _Complex *g_chunk = g_2d + (size_t)r0 * (size_t)nx;
  if (__builtin_expect((((uintptr_t)g_chunk ^ (uintptr_t)scratch_a) & 63U) == 0U,
                       1)) {
    cp2k_vdw_x_pack_b16(nx, pitch_loc, r0, nb, sbuf_h, g_chunk);
    fftw_execute_dft((fftw_plan)plan, (fftw_complex *)g_chunk,
                     (fftw_complex *)g_chunk);
  } else {
    cp2k_vdw_x_pack_b16(nx, pitch_loc, r0, nb, sbuf_h, scratch_a);
    fftw_execute_dft((fftw_plan)plan, (fftw_complex *)scratch_a,
                     (fftw_complex *)scratch_a);
    memcpy(g_chunk, scratch_a, (size_t)nb * (size_t)nx * sizeof(double _Complex));
  }
}

void cp2k_vdw_x_fft_bw_chunk(const int nx, const int pitch_loc, const int r0,
                             const int nb, void *plan,
                             const double _Complex *restrict g_2d,
                             double _Complex *restrict sbuf_h,
                             double _Complex *restrict scratch_a,
                             double _Complex *restrict scratch_b) {
  if (nx <= 0 || nb <= 0)
    return;
  const double _Complex *g_chunk = g_2d + (size_t)r0 * (size_t)nx;
  const double _Complex *in_ptr;
  if (__builtin_expect((((uintptr_t)g_chunk ^ (uintptr_t)scratch_b) & 63U) == 0U,
                       1)) {
    in_ptr = g_chunk;
  } else {
    memcpy(scratch_b, g_chunk,
           (size_t)nb * (size_t)nx * sizeof(double _Complex));
    in_ptr = scratch_b;
  }
  fftw_execute_dft((fftw_plan)plan, (fftw_complex *)in_ptr,
                   (fftw_complex *)scratch_a);
  cp2k_vdw_x_unpack_b16(nx, pitch_loc, r0, nb, scratch_a, sbuf_h);
}

void cp2k_vdw_x_fft_fw_chunk_pe(
    const int nx, const int pitch_loc, const int r0, const int nb,
    const int num_pe, const int *restrict x_cnt, const int *restrict x_off,
    const int *restrict rcount, const int *restrict rdispl, const int kc,
    const int k_ch, void *plan, const double _Complex *restrict sbuf_h,
    double _Complex *restrict g_2d, double _Complex *restrict scratch_a) {
  if (nx <= 0 || nb <= 0)
    return;
  double _Complex *g_chunk = g_2d + (size_t)r0 * (size_t)nx;
  const int direct =
      ((((uintptr_t)g_chunk ^ (uintptr_t)scratch_a) & 63U) == 0U);
  double _Complex *dst = direct ? g_chunk : scratch_a;
  for (int ip = 0; ip < num_pe; ip++) {
    const int xc = x_cnt[ip];
    if (xc <= 0)
      continue;
    const size_t pe_off =
        (size_t)kc * (size_t)rdispl[ip] + (size_t)k_ch * (size_t)rcount[ip];
    vdw_transpose_c16(nb, xc, sbuf_h + pe_off + (size_t)r0, pitch_loc,
                      dst + (size_t)x_off[ip], nx);
  }
  fftw_execute_dft((fftw_plan)plan, (fftw_complex *)dst, (fftw_complex *)dst);
  if (!direct) {
    memcpy(g_chunk, scratch_a,
           (size_t)nb * (size_t)nx * sizeof(double _Complex));
  }
}

void cp2k_vdw_x_fft_bw_chunk_pe(
    const int nx, const int nray_loc, const int pitch_loc, const int r0,
    const int nb, const int num_pe, const int *restrict x_cnt,
    const int *restrict x_off, const int *restrict rcount,
    const int *restrict rdispl, const int kc, const int k_ch, void *plan,
    const double _Complex *restrict g_2d, double _Complex *restrict sbuf_h,
    double _Complex *restrict scratch_a, double _Complex *restrict scratch_b) {
  if (nx <= 0 || nb <= 0)
    return;
  const double _Complex *g_chunk = g_2d + (size_t)r0 * (size_t)nx;
  const double _Complex *in_ptr;
  if (__builtin_expect((((uintptr_t)g_chunk ^ (uintptr_t)scratch_b) & 63U) == 0U,
                       1)) {
    in_ptr = g_chunk;
  } else {
    memcpy(scratch_b, g_chunk,
           (size_t)nb * (size_t)nx * sizeof(double _Complex));
    in_ptr = scratch_b;
  }
  fftw_execute_dft((fftw_plan)plan, (fftw_complex *)in_ptr,
                   (fftw_complex *)scratch_a);
  const int pad_tail =
      (r0 + nb == nray_loc && pitch_loc > nray_loc) ? (pitch_loc - nray_loc)
                                                    : 0;
  for (int ip = 0; ip < num_pe; ip++) {
    const int xc = x_cnt[ip];
    if (xc <= 0)
      continue;
    const size_t pe_off =
        (size_t)kc * (size_t)rdispl[ip] + (size_t)k_ch * (size_t)rcount[ip];
    vdw_transpose_c16(xc, nb, scratch_a + (size_t)x_off[ip], nx,
                      sbuf_h + pe_off + (size_t)r0, pitch_loc);
    if (pad_tail > 0) {
      const size_t pad_bytes = (size_t)pad_tail * sizeof(double _Complex);
      double _Complex *dst_pad = sbuf_h + pe_off + (size_t)nray_loc;
      for (int ix = 0; ix < xc; ix++) {
        memset(dst_pad + (size_t)ix * (size_t)pitch_loc, 0, pad_bytes);
      }
    }
  }
}

void cp2k_vdw_x_fft_fw_chunk_pe_2ch(
    const int nx, const int pitch_loc, const int r0, const int nb,
    const int num_pe, const int *restrict x_cnt, const int *restrict x_off,
    const int *restrict rcount, const int *restrict rdispl, void *plan,
    const double _Complex *restrict sbuf_h, double _Complex *restrict g_2d_0,
    double _Complex *restrict g_2d_1, double _Complex *restrict scratch_a) {
  if (nx <= 0 || nb <= 0)
    return;
  cp2k_vdw_x_fft_fw_chunk_pe(nx, pitch_loc, r0, nb, num_pe, x_cnt, x_off,
                             rcount, rdispl, 2, 0, plan, sbuf_h, g_2d_0,
                             scratch_a);
  cp2k_vdw_x_fft_fw_chunk_pe(nx, pitch_loc, r0, nb, num_pe, x_cnt, x_off,
                             rcount, rdispl, 2, 1, plan, sbuf_h, g_2d_1,
                             scratch_a);
}

void cp2k_vdw_x_fft_bw_chunk_pe_2ch(
    const int nx, const int nray_loc, const int pitch_loc, const int r0,
    const int nb, const int num_pe, const int *restrict x_cnt,
    const int *restrict x_off, const int *restrict rcount,
    const int *restrict rdispl, void *plan,
    const double _Complex *restrict g_2d_0,
    const double _Complex *restrict g_2d_1, double _Complex *restrict sbuf_h,
    double _Complex *restrict scratch_a, double _Complex *restrict scratch_b) {
  if (nx <= 0 || nb <= 0)
    return;
  cp2k_vdw_x_fft_bw_chunk_pe(nx, nray_loc, pitch_loc, r0, nb, num_pe, x_cnt,
                             x_off, rcount, rdispl, 2, 0, plan, g_2d_0, sbuf_h,
                             scratch_a, scratch_b);
  cp2k_vdw_x_fft_bw_chunk_pe(nx, nray_loc, pitch_loc, r0, nb, num_pe, x_cnt,
                             x_off, rcount, rdispl, 2, 1, plan, g_2d_1, sbuf_h,
                             scratch_a, scratch_b);
}
#endif

void cp2k_vdw_mul_plane(const int n, const double *restrict a,
                        const double *restrict b, double *restrict out) {
  for (int i = 0; i < n; i++) {
    out[i] = a[i] * b[i];
  }
}

void cp2k_vdw_add_plane(const int n, const double *restrict src,
                        double *restrict dst) {
  for (int i = 0; i < n; i++) {
    dst[i] += src[i];
  }
}

void cp2k_vdw_pack_rtile_plane(const int num_pe, const int ix0, const int idir0,
                               const int *restrict nray_h,
                               const int *restrict pitch_rt_h,
                               const int *restrict ray_off,
                               const int *restrict sd3,
                               const double _Complex *restrict c_flat,
                               double _Complex *restrict rr_h) {
  const int slot = ix0 * 3 + idir0;
  for (int ip = 0; ip < num_pe; ip++) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const int nrt_ip = pitch_rt_h[ip];
    const size_t base = (size_t)sd3[ip] + (size_t)slot * (size_t)nrt_ip;
    memcpy(rr_h + base, c_flat + (size_t)ray_off[ip],
           (size_t)nr * sizeof(double _Complex));
    if (nrt_ip > nr) {
      memset(rr_h + base + (size_t)nr, 0,
             (size_t)(nrt_ip - nr) * sizeof(double _Complex));
    }
  }
}

void cp2k_vdw_unpack_plane(const int num_pe, const int ix0,
                           const int *restrict nray_h,
                           const int *restrict pitch_h,
                           const int *restrict ray_off,
                           const int *restrict sdispl,
                           const double _Complex *restrict rr_h,
                           double _Complex *restrict c_flat) {
  for (int ip = 0; ip < num_pe; ip++) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const size_t base = (size_t)sdispl[ip] + (size_t)pitch_h[ip] * (size_t)ix0;
    memcpy(c_flat + (size_t)ray_off[ip], rr_h + base,
           (size_t)nr * sizeof(double _Complex));
  }
}

void cp2k_vdw_div_hpot_accum_tile(
    const int nx, const int ny, const int nz_h, const int r_tile,
    const int rcur, const int ir0, const int ray_off_self, const int nyq_x,
    const int nyq_y, const int nyq_z, const double *restrict b_vec,
    const double inv_N, const double *restrict tb_ri,
    double *restrict div_h_ri) {
  if (nx <= 0 || rcur <= 0)
    return;
  const double b00 = b_vec[0] * inv_N, b10 = b_vec[1] * inv_N,
               b20 = b_vec[2] * inv_N;
  const double b01 = b_vec[3] * inv_N, b11 = b_vec[4] * inv_N,
               b21 = b_vec[5] * inv_N;
  const double b02 = b_vec[6] * inv_N, b12 = b_vec[7] * inv_N,
               b22 = b_vec[8] * inv_N;
  const int half_x = (nx - 1) / 2;
  const int half_y = (ny - 1) / 2;
  const int nx_pos = half_x + 1;
  const int has_nyq_x = ((nx & 1) == 0 && (-nx / 2) == nyq_x) ? 1 : 0;
  const int nx_neg = nx_pos + has_nyq_x;
  const size_t dir_stride = (size_t)r_tile * (size_t)nx * 2U;

  for (int r = 0; r < rcur; r++) {
    const int iray0 = ir0 + r;
    const int g_ray0 = ray_off_self + iray0;
    const int iz_h0 = g_ray0 % nz_h;
    const int iy0 = g_ray0 / nz_h;
    const int ky = (iy0 > half_y) ? (iy0 - ny) : iy0;
    const double ky_eff = (double)((ky == nyq_y) ? 0 : ky);
    const double kz_eff = (double)((iz_h0 == nyq_z) ? 0 : iz_h0);
    const double c0 = ky_eff * b01 + kz_eff * b02;
    const double c1 = ky_eff * b11 + kz_eff * b12;
    const double c2 = ky_eff * b21 + kz_eff * b22;

    const double *restrict t0 = tb_ri + (size_t)r * (size_t)nx * 2U;
    const double *restrict t1 = t0 + dir_stride;
    const double *restrict t2 = t1 + dir_stride;
    double *restrict dst = div_h_ri + (size_t)iray0 * (size_t)nx * 2U;

    for (int ix = 0; ix < nx_pos; ix++) {
      const double kx = (double)ix;
      const double g0 = c0 + kx * b00;
      const double g1 = c1 + kx * b10;
      const double g2 = c2 + kx * b20;
      dst[2 * ix + 0] =
          t0[2 * ix + 1] * g0 + t1[2 * ix + 1] * g1 + t2[2 * ix + 1] * g2;
      dst[2 * ix + 1] =
          -(t0[2 * ix + 0] * g0 + t1[2 * ix + 0] * g1 + t2[2 * ix + 0] * g2);
    }
    if (has_nyq_x) {
      const int ix = nx_pos;
      dst[2 * ix + 0] =
          t0[2 * ix + 1] * c0 + t1[2 * ix + 1] * c1 + t2[2 * ix + 1] * c2;
      dst[2 * ix + 1] =
          -(t0[2 * ix + 0] * c0 + t1[2 * ix + 0] * c1 + t2[2 * ix + 0] * c2);
    }
    for (int ix = nx_neg; ix < nx; ix++) {
      const double kx = (double)(ix - nx);
      const double g0 = c0 + kx * b00;
      const double g1 = c1 + kx * b10;
      const double g2 = c2 + kx * b20;
      dst[2 * ix + 0] =
          t0[2 * ix + 1] * g0 + t1[2 * ix + 1] * g1 + t2[2 * ix + 1] * g2;
      dst[2 * ix + 1] =
          -(t0[2 * ix + 0] * g0 + t1[2 * ix + 0] * g1 + t2[2 * ix + 0] * g2);
    }
  }
}

void cp2k_vdw_pack_plane_2ch(const int num_pe, const int ix0, const int k_ch,
                             const int *restrict nray_h,
                             const int *restrict pitch_h,
                             const int *restrict ray_off,
                             const int *restrict scount,
                             const int *restrict sdispl,
                             const double _Complex *restrict c_flat,
                             double _Complex *restrict rr_h) {
  for (int ip = 0; ip < num_pe; ip++) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const int ph = pitch_h[ip];
    const size_t base = (size_t)2 * (size_t)sdispl[ip] +
                        (size_t)k_ch * (size_t)scount[ip] +
                        (size_t)ph * (size_t)ix0;
    memcpy(rr_h + base, c_flat + (size_t)ray_off[ip],
           (size_t)nr * sizeof(double _Complex));
    if (ph > nr) {
      memset(rr_h + base + (size_t)nr, 0,
             (size_t)(ph - nr) * sizeof(double _Complex));
    }
  }
}

void cp2k_vdw_unpack_plane_2ch(const int num_pe, const int ix0, const int k_ch,
                               const int *restrict nray_h,
                               const int *restrict pitch_h,
                               const int *restrict ray_off,
                               const int *restrict scount,
                               const int *restrict sdispl,
                               const double _Complex *restrict rr_h,
                               double _Complex *restrict c_flat) {
  for (int ip = 0; ip < num_pe; ip++) {
    const int nr = nray_h[ip];
    if (nr <= 0)
      continue;
    const size_t base = (size_t)2 * (size_t)sdispl[ip] +
                        (size_t)k_ch * (size_t)scount[ip] +
                        (size_t)pitch_h[ip] * (size_t)ix0;
    memcpy(c_flat + (size_t)ray_off[ip], rr_h + base,
           (size_t)nr * sizeof(double _Complex));
  }
}

#if defined(__AVX512F__)
static inline void vdw_transpose_8x8_pd(__m512d r0, __m512d r1, __m512d r2,
                                        __m512d r3, __m512d r4, __m512d r5,
                                        __m512d r6, __m512d r7, __m512d *c0,
                                        __m512d *c1, __m512d *c2, __m512d *c3,
                                        __m512d *c4, __m512d *c5, __m512d *c6,
                                        __m512d *c7) {
  const __m512d t0 = _mm512_unpacklo_pd(r0, r1);
  const __m512d t1 = _mm512_unpackhi_pd(r0, r1);
  const __m512d t2 = _mm512_unpacklo_pd(r2, r3);
  const __m512d t3 = _mm512_unpackhi_pd(r2, r3);
  const __m512d t4 = _mm512_unpacklo_pd(r4, r5);
  const __m512d t5 = _mm512_unpackhi_pd(r4, r5);
  const __m512d t6 = _mm512_unpacklo_pd(r6, r7);
  const __m512d t7 = _mm512_unpackhi_pd(r6, r7);

  const __m512d u0 = _mm512_shuffle_f64x2(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  const __m512d u1 = _mm512_shuffle_f64x2(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  const __m512d u2 = _mm512_shuffle_f64x2(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  const __m512d u3 = _mm512_shuffle_f64x2(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  const __m512d u4 = _mm512_shuffle_f64x2(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  const __m512d u5 = _mm512_shuffle_f64x2(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  const __m512d u6 = _mm512_shuffle_f64x2(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  const __m512d u7 = _mm512_shuffle_f64x2(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

  *c0 = _mm512_shuffle_f64x2(u0, u4, _MM_SHUFFLE(2, 0, 2, 0));
  *c1 = _mm512_shuffle_f64x2(u1, u5, _MM_SHUFFLE(2, 0, 2, 0));
  *c2 = _mm512_shuffle_f64x2(u0, u4, _MM_SHUFFLE(3, 1, 3, 1));
  *c3 = _mm512_shuffle_f64x2(u1, u5, _MM_SHUFFLE(3, 1, 3, 1));
  *c4 = _mm512_shuffle_f64x2(u2, u6, _MM_SHUFFLE(2, 0, 2, 0));
  *c5 = _mm512_shuffle_f64x2(u3, u7, _MM_SHUFFLE(2, 0, 2, 0));
  *c6 = _mm512_shuffle_f64x2(u2, u6, _MM_SHUFFLE(3, 1, 3, 1));
  *c7 = _mm512_shuffle_f64x2(u3, u7, _MM_SHUFFLE(3, 1, 3, 1));
}
#endif

static inline void vdw_transpose_2d_f64(const int nrows, const int ncols,
                                        const double *restrict src,
                                        const size_t sld, double *restrict dst,
                                        const size_t dld, const int add_dst) {
  for (int c0 = 0; c0 < ncols; c0 += 16) {
    const int nc = (ncols - c0 < 16) ? (ncols - c0) : 16;
    for (int r0 = 0; r0 < nrows; r0 += 16) {
      const int nr = (nrows - r0 < 16) ? (nrows - r0) : 16;
      int c = 0;
#if defined(__AVX512F__)
      for (; c <= nc - 8; c += 8) {
        const size_t sc0 = (size_t)(c0 + c) * sld;
        int r = 0;
        for (; r <= nr - 8; r += 8) {
          const double *sp = src + sc0 + (size_t)(r0 + r);
          const __m512d v0 = _mm512_loadu_pd(sp);
          const __m512d v1 = _mm512_loadu_pd(sp + sld);
          const __m512d v2 = _mm512_loadu_pd(sp + 2U * sld);
          const __m512d v3 = _mm512_loadu_pd(sp + 3U * sld);
          const __m512d v4 = _mm512_loadu_pd(sp + 4U * sld);
          const __m512d v5 = _mm512_loadu_pd(sp + 5U * sld);
          const __m512d v6 = _mm512_loadu_pd(sp + 6U * sld);
          const __m512d v7 = _mm512_loadu_pd(sp + 7U * sld);
          __m512d y0, y1, y2, y3, y4, y5, y6, y7;
          vdw_transpose_8x8_pd(v0, v1, v2, v3, v4, v5, v6, v7, &y0, &y1, &y2,
                               &y3, &y4, &y5, &y6, &y7);
          double *dp = dst + (size_t)(r0 + r) * dld + (size_t)(c0 + c);
          if (add_dst) {
            _mm512_storeu_pd(dp, _mm512_add_pd(_mm512_loadu_pd(dp), y0));
            _mm512_storeu_pd(dp + dld,
                             _mm512_add_pd(_mm512_loadu_pd(dp + dld), y1));
            _mm512_storeu_pd(
                dp + 2U * dld,
                _mm512_add_pd(_mm512_loadu_pd(dp + 2U * dld), y2));
            _mm512_storeu_pd(
                dp + 3U * dld,
                _mm512_add_pd(_mm512_loadu_pd(dp + 3U * dld), y3));
            _mm512_storeu_pd(
                dp + 4U * dld,
                _mm512_add_pd(_mm512_loadu_pd(dp + 4U * dld), y4));
            _mm512_storeu_pd(
                dp + 5U * dld,
                _mm512_add_pd(_mm512_loadu_pd(dp + 5U * dld), y5));
            _mm512_storeu_pd(
                dp + 6U * dld,
                _mm512_add_pd(_mm512_loadu_pd(dp + 6U * dld), y6));
            _mm512_storeu_pd(
                dp + 7U * dld,
                _mm512_add_pd(_mm512_loadu_pd(dp + 7U * dld), y7));
          } else {
            _mm512_storeu_pd(dp, y0);
            _mm512_storeu_pd(dp + dld, y1);
            _mm512_storeu_pd(dp + 2U * dld, y2);
            _mm512_storeu_pd(dp + 3U * dld, y3);
            _mm512_storeu_pd(dp + 4U * dld, y4);
            _mm512_storeu_pd(dp + 5U * dld, y5);
            _mm512_storeu_pd(dp + 6U * dld, y6);
            _mm512_storeu_pd(dp + 7U * dld, y7);
          }
        }
        for (; r < nr; r++) {
          const size_t ro = (size_t)(r0 + r);
          double *dp = dst + ro * dld + (size_t)(c0 + c);
          if (add_dst) {
            for (int k = 0; k < 8; k++)
              dp[k] += src[sc0 + (size_t)k * sld + ro];
          } else {
            for (int k = 0; k < 8; k++)
              dp[k] = src[sc0 + (size_t)k * sld + ro];
          }
        }
      }
#endif
      for (; c < nc; c++) {
        const size_t sc = (size_t)(c0 + c) * sld;
        const size_t co = (size_t)(c0 + c);
        if (add_dst) {
          for (int r = 0; r < nr; r++) {
            const size_t ro = (size_t)(r0 + r);
            dst[ro * dld + co] += src[sc + ro];
          }
        } else {
          for (int r = 0; r < nr; r++) {
            const size_t ro = (size_t)(r0 + r);
            dst[ro * dld + co] = src[sc + ro];
          }
        }
      }
    }
  }
}

static inline void vdw_transpose_2d_sum2_f64(
    const int nrows, const int ncols, const double *restrict src1,
    const double *restrict src2, const size_t sld, double *restrict dst,
    const size_t dld) {
  for (int c0 = 0; c0 < ncols; c0 += 16) {
    const int nc = (ncols - c0 < 16) ? (ncols - c0) : 16;
    for (int r0 = 0; r0 < nrows; r0 += 16) {
      const int nr = (nrows - r0 < 16) ? (nrows - r0) : 16;
      int c = 0;
#if defined(__AVX512F__)
      for (; c <= nc - 8; c += 8) {
        const size_t sc0 = (size_t)(c0 + c) * sld;
        int r = 0;
        for (; r <= nr - 8; r += 8) {
          const size_t off = sc0 + (size_t)(r0 + r);
          const double *s1 = src1 + off;
          const double *s2 = src2 + off;
          const __m512d v0 =
              _mm512_add_pd(_mm512_loadu_pd(s1), _mm512_loadu_pd(s2));
          const __m512d v1 = _mm512_add_pd(_mm512_loadu_pd(s1 + sld),
                                           _mm512_loadu_pd(s2 + sld));
          const __m512d v2 = _mm512_add_pd(_mm512_loadu_pd(s1 + 2U * sld),
                                           _mm512_loadu_pd(s2 + 2U * sld));
          const __m512d v3 = _mm512_add_pd(_mm512_loadu_pd(s1 + 3U * sld),
                                           _mm512_loadu_pd(s2 + 3U * sld));
          const __m512d v4 = _mm512_add_pd(_mm512_loadu_pd(s1 + 4U * sld),
                                           _mm512_loadu_pd(s2 + 4U * sld));
          const __m512d v5 = _mm512_add_pd(_mm512_loadu_pd(s1 + 5U * sld),
                                           _mm512_loadu_pd(s2 + 5U * sld));
          const __m512d v6 = _mm512_add_pd(_mm512_loadu_pd(s1 + 6U * sld),
                                           _mm512_loadu_pd(s2 + 6U * sld));
          const __m512d v7 = _mm512_add_pd(_mm512_loadu_pd(s1 + 7U * sld),
                                           _mm512_loadu_pd(s2 + 7U * sld));
          __m512d y0, y1, y2, y3, y4, y5, y6, y7;
          vdw_transpose_8x8_pd(v0, v1, v2, v3, v4, v5, v6, v7, &y0, &y1, &y2,
                               &y3, &y4, &y5, &y6, &y7);
          double *dp = dst + (size_t)(r0 + r) * dld + (size_t)(c0 + c);
          _mm512_storeu_pd(dp, y0);
          _mm512_storeu_pd(dp + dld, y1);
          _mm512_storeu_pd(dp + 2U * dld, y2);
          _mm512_storeu_pd(dp + 3U * dld, y3);
          _mm512_storeu_pd(dp + 4U * dld, y4);
          _mm512_storeu_pd(dp + 5U * dld, y5);
          _mm512_storeu_pd(dp + 6U * dld, y6);
          _mm512_storeu_pd(dp + 7U * dld, y7);
        }
        for (; r < nr; r++) {
          const size_t ro = (size_t)(r0 + r);
          double *dp = dst + ro * dld + (size_t)(c0 + c);
          for (int k = 0; k < 8; k++) {
            const size_t idx = sc0 + (size_t)k * sld + ro;
            dp[k] = src1[idx] + src2[idx];
          }
        }
      }
#endif
      for (; c < nc; c++) {
        const size_t sc = (size_t)(c0 + c) * sld;
        const size_t co = (size_t)(c0 + c);
        for (int r = 0; r < nr; r++) {
          const size_t ro = (size_t)(r0 + r);
          dst[ro * dld + co] = src1[sc + ro] + src2[sc + ro];
        }
      }
    }
  }
}

void cp2k_vdw_transpose_xyz_to_zyx(const int nx_loc, const int ny, const int nz,
                                   const double *restrict src_xyz,
                                   double *restrict dst_zyx) {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0)
    return;
  const size_t nxy = (size_t)nx_loc * (size_t)ny;
  const size_t nyz = (size_t)ny * (size_t)nz;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)nx_loc * nyz >= 16384U)
#endif
  for (int iy = 0; iy < ny; iy++) {
    vdw_transpose_2d_f64(nx_loc, nz, src_xyz + (size_t)iy * (size_t)nx_loc, nxy,
                         dst_zyx + (size_t)iy * (size_t)nz, nyz, 0);
  }
}

void cp2k_vdw_transpose_xyz_sum2_to_zyx(const int nx_loc, const int ny,
                                        const int nz,
                                        const double *restrict src1_xyz,
                                        const double *restrict src2_xyz,
                                        double *restrict dst_zyx) {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0)
    return;
  const size_t nxy = (size_t)nx_loc * (size_t)ny;
  const size_t nyz = (size_t)ny * (size_t)nz;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)nx_loc * nyz >= 16384U)
#endif
  for (int iy = 0; iy < ny; iy++) {
    vdw_transpose_2d_sum2_f64(nx_loc, nz,
                              src1_xyz + (size_t)iy * (size_t)nx_loc,
                              src2_xyz + (size_t)iy * (size_t)nx_loc, nxy,
                              dst_zyx + (size_t)iy * (size_t)nz, nyz);
  }
}

void cp2k_vdw_transpose_xyz_add_to_zyx(const int nx_loc, const int ny,
                                       const int nz,
                                       const double *restrict src_xyz,
                                       double *restrict dst_zyx) {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0)
    return;
  const size_t nxy = (size_t)nx_loc * (size_t)ny;
  const size_t nyz = (size_t)ny * (size_t)nz;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)nx_loc * nyz >= 16384U)
#endif
  for (int iy = 0; iy < ny; iy++) {
    vdw_transpose_2d_f64(nx_loc, nz, src_xyz + (size_t)iy * (size_t)nx_loc, nxy,
                         dst_zyx + (size_t)iy * (size_t)nz, nyz, 1);
  }
}

void cp2k_vdw_transpose_zyx_to_xyz(const int nx_loc, const int ny, const int nz,
                                   const double *restrict src_zyx,
                                   double *restrict dst_xyz) {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0)
    return;
  const size_t nxy = (size_t)nx_loc * (size_t)ny;
  const size_t nyz = (size_t)ny * (size_t)nz;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)nx_loc * nyz >= 16384U)
#endif
  for (int iy = 0; iy < ny; iy++) {
    vdw_transpose_2d_f64(nz, nx_loc, src_zyx + (size_t)iy * (size_t)nz, nyz,
                         dst_xyz + (size_t)iy * (size_t)nx_loc, nxy, 0);
  }
}

void cp2k_vdw_transpose_zyx_add_to_xyz(const int nx_loc, const int ny,
                                       const int nz,
                                       const double *restrict src_zyx,
                                       double *restrict dst_xyz) {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0)
    return;
  const size_t nxy = (size_t)nx_loc * (size_t)ny;
  const size_t nyz = (size_t)ny * (size_t)nz;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)nx_loc * nyz >= 16384U)
#endif
  for (int iy = 0; iy < ny; iy++) {
    vdw_transpose_2d_f64(nz, nx_loc, src_zyx + (size_t)iy * (size_t)nz, nyz,
                         dst_xyz + (size_t)iy * (size_t)nx_loc, nxy, 1);
  }
}

void cp2k_vdw_add_out_plane(const int n, const double *restrict a,
                            const double *restrict b, double *restrict out) {
  for (int i = 0; i < n; i++) {
    out[i] = a[i] + b[i];
  }
}

// EOF
