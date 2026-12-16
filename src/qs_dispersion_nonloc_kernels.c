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
 *        - MLIR dispatch for get_q0_on_grid_vdw (mlir_math_ops).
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

#include "cp2k_mlir_kernels_abi.h"
#include "cp2k_mlir_vdw.h"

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
 *        (superseded by cp2k_mlir_vdw_energy_half).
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

static inline void vdw_pack_tab24(double dst[24], const double *src,
                                  const int stride, const int n) {
  memset(dst, 0, 24U * sizeof(double));
  for (int k = 0; k < n; k++) {
    dst[k] = src[stride * k];
  }
}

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
  if (nqs <= 24) {
    double q_mesh24[24], inv24[24], dq26_24[24], d2_0_24[24], d2_1_24[24];
    vdw_pack_tab24(q_mesh24, q_mesh, 1, nqs);
    vdw_pack_tab24(inv24, tab + 0, VDW_TAB_W, nqs - 1);
    vdw_pack_tab24(dq26_24, tab + 2, VDW_TAB_W, nqs - 1);
    vdw_pack_tab24(d2_0_24, d2y_ch0, 1, nqs);
    vdw_pack_tab24(d2_1_24, d2y_ch1, 1, nqs);
    vdw_spline_theta_plane_b8_k2((int64_t)n_plane, (int64_t)nqs, (int64_t)ch0,
                                 q_mesh24, inv24, dq26_24, d2_0_24, d2_1_24, q0,
                                 rho, bin8, r_pl0, r_pl1);
    return;
  }
  vdw_spline_theta_b8_k2_scalar(0, n_plane, nqs, ch0, q_mesh, d2y_ch0, d2y_ch1,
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
  if (nqs <= 24) {
    double q_mesh24[24], inv24[24], dq6_24[24], dq26_24[24];
    double d2_0_24[24], d2_1_24[24];
    vdw_pack_tab24(q_mesh24, q_mesh, 1, nqs);
    vdw_pack_tab24(inv24, tab + 0, VDW_TAB_W, nqs - 1);
    vdw_pack_tab24(dq6_24, tab + 1, VDW_TAB_W, nqs - 1);
    vdw_pack_tab24(dq26_24, tab + 2, VDW_TAB_W, nqs - 1);
    vdw_pack_tab24(d2_0_24, d2y_ch0, 1, nqs);
    vdw_pack_tab24(d2_1_24, d2y_ch1, 1, nqs);
    vdw_accum_pot_plane_b8_k2((int64_t)n_plane, (int64_t)nqs, (int64_t)ch0,
                              q_mesh24, inv24, dq6_24, dq26_24, d2_0_24,
                              d2_1_24, q0, dq0_drho, dq0_dgradrho, bin8, u_pl0,
                              u_pl1, potential, hpot);
    return;
  }
  vdw_accum_pot_b8_k2_scalar(0, n_plane, nqs, ch0, q_mesh, d2y_ch0, d2y_ch1,
                             tab, q0, dq0_drho, dq0_dgradrho, bin8, u_pl0,
                             u_pl1, potential, hpot);
}

/*******************************************************************************
 * \brief get_q0_on_grid_vdw (Dion eqs. 11-12, Soler eq. 5):
 *        Dispatches unconditionally to target-agnostic MLIR kernel
 *        (cp2k_mlir_vdw_q0).
 ******************************************************************************/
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
  cp2k_mlir_vdw_q0(n, q_cut, q_min, Z_ab, epsr, total_rho, gx, gy, gz, q0,
                   dq0_drho, dq0_dgradrho);
}

/*******************************************************************************
 * \brief Exact knot check & C17 vdW_energy_half_nqs20 fallback.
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
 *        delegates to MLIR target-aware butterfly transpose (pw_transpose_c128_2d).
 ******************************************************************************/
static inline void vdw_transpose_c16(const int nrows, const int ncols,
                                     const double _Complex *restrict src,
                                     const int src_ld,
                                     double _Complex *restrict dst,
                                     const int dst_ld) {
  pw_transpose_c128_2d((int64_t)nrows, (int64_t)ncols, (const double *)src,
                       (int64_t)src_ld, (double *)dst, (int64_t)dst_ld);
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

static inline void vdw_transpose_2d_impl(const int nrows, const int ncols,
                                         const double *restrict src1,
                                         const double *restrict src2,
                                         const size_t sld, double *restrict dst,
                                         const size_t dld, const int add_dst) {
  pw_transpose_f64_2d((int64_t)nrows, (int64_t)ncols, src1, src2,
                      (int32_t)(src2 != NULL), (int64_t)sld, dst, (int64_t)dld,
                      (int32_t)add_dst);
}

static inline void vdw_transpose_3d_driver(const int nx_loc, const int ny,
                                           const int nz,
                                           const double *restrict src1,
                                           const double *restrict src2,
                                           double *restrict dst,
                                           const int to_zyx,
                                           const int add_dst) {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0)
    return;
  const size_t nxy = (size_t)nx_loc * (size_t)ny;
  const size_t nyz = (size_t)ny * (size_t)nz;
  const int nrows = to_zyx ? nx_loc : nz;
  const int ncols = to_zyx ? nz : nx_loc;
  const size_t sld = to_zyx ? nxy : nyz;
  const size_t dld = to_zyx ? nyz : nxy;
  const size_t s_ystride = (size_t)(to_zyx ? nx_loc : nz);
  const size_t d_ystride = (size_t)(to_zyx ? nz : nx_loc);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if ((size_t)nx_loc * nyz >= 16384U)
#endif
  for (int iy = 0; iy < ny; iy++) {
    const double *s2_y = (src2 != NULL) ? (src2 + (size_t)iy * s_ystride) : NULL;
    vdw_transpose_2d_impl(nrows, ncols, src1 + (size_t)iy * s_ystride, s2_y,
                          sld, dst + (size_t)iy * d_ystride, dld, add_dst);
  }
}

void cp2k_vdw_transpose_xyz_to_zyx(const int nx_loc, const int ny, const int nz,
                                   const double *restrict src_xyz,
                                   double *restrict dst_zyx) {
  vdw_transpose_3d_driver(nx_loc, ny, nz, src_xyz, NULL, dst_zyx, 1, 0);
}

void cp2k_vdw_transpose_xyz_sum2_to_zyx(const int nx_loc, const int ny,
                                        const int nz,
                                        const double *restrict src1_xyz,
                                        const double *restrict src2_xyz,
                                        double *restrict dst_zyx) {
  vdw_transpose_3d_driver(nx_loc, ny, nz, src1_xyz, src2_xyz, dst_zyx, 1, 0);
}

void cp2k_vdw_transpose_xyz_add_to_zyx(const int nx_loc, const int ny,
                                       const int nz,
                                       const double *restrict src_xyz,
                                       double *restrict dst_zyx) {
  vdw_transpose_3d_driver(nx_loc, ny, nz, src_xyz, NULL, dst_zyx, 1, 1);
}

void cp2k_vdw_transpose_zyx_to_xyz(const int nx_loc, const int ny, const int nz,
                                   const double *restrict src_zyx,
                                   double *restrict dst_xyz) {
  vdw_transpose_3d_driver(nx_loc, ny, nz, src_zyx, NULL, dst_xyz, 0, 0);
}

void cp2k_vdw_transpose_zyx_add_to_xyz(const int nx_loc, const int ny,
                                       const int nz,
                                       const double *restrict src_zyx,
                                       double *restrict dst_xyz) {
  vdw_transpose_3d_driver(nx_loc, ny, nz, src_zyx, NULL, dst_xyz, 0, 1);
}

void cp2k_vdw_add_out_plane(const int n, const double *restrict a,
                            const double *restrict b, double *restrict out) {
  for (int i = 0; i < n; i++) {
    out[i] = a[i] + b[i];
  }
}

// EOF
