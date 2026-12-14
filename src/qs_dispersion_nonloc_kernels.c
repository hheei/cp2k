/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/*******************************************************************************
 * \brief Kernel-theta products u = K*theta of vdW_energy.
 *        K is real, column-major (nqs, nqs). theta and u are complex,
 *        passed as separate real and imaginary parts. Each u(q2) is
 *        summed over q1 in increasing order.
 ******************************************************************************/

#include <math.h>
#include <stddef.h>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

// c + a*b, fused where the vector paths and the contracted loops use FMA
#if defined(__FMA__)
#define MULADD(a, b, c) fma((a), (b), (c))
#else
#define MULADD(a, b, c) ((c) + (a) * (b))
#endif

#if defined(__AVX512F__)

/*******************************************************************************
 * \brief Mask selecting the first n (0 < n <= 8) lanes.
 ******************************************************************************/
static inline __mmask8 lane_mask(const int n) {
  return (__mmask8)((1U << n) - 1U);
}

/*******************************************************************************
 * \brief Two theta vectors, nqs == 20: all outputs stay in 12 zmm registers.
 ******************************************************************************/
static void matvec_b2_nqs20(const double *restrict kernel,
                            const double *restrict t1_re,
                            const double *restrict t1_im,
                            const double *restrict t2_re,
                            const double *restrict t2_im,
                            double *restrict u1_re, double *restrict u1_im,
                            double *restrict u2_re, double *restrict u2_im) {
  const __mmask8 mask4 = 0x0F;
  __m512d u1r0 = _mm512_setzero_pd(), u1r1 = _mm512_setzero_pd(),
          u1r2 = _mm512_setzero_pd();
  __m512d u1i0 = _mm512_setzero_pd(), u1i1 = _mm512_setzero_pd(),
          u1i2 = _mm512_setzero_pd();
  __m512d u2r0 = _mm512_setzero_pd(), u2r1 = _mm512_setzero_pd(),
          u2r2 = _mm512_setzero_pd();
  __m512d u2i0 = _mm512_setzero_pd(), u2i1 = _mm512_setzero_pd(),
          u2i2 = _mm512_setzero_pd();
  for (int q1 = 0; q1 < 20; q1++) {
    const double *col = kernel + (size_t)20 * (size_t)q1;
    const __m512d k0 = _mm512_loadu_pd(col);
    const __m512d k1 = _mm512_loadu_pd(col + 8);
    const __m512d k2 = _mm512_maskz_loadu_pd(mask4, col + 16);
    const __m512d a_r = _mm512_set1_pd(t1_re[q1]);
    const __m512d a_i = _mm512_set1_pd(t1_im[q1]);
    const __m512d b_r = _mm512_set1_pd(t2_re[q1]);
    const __m512d b_i = _mm512_set1_pd(t2_im[q1]);
    u1r0 = _mm512_fmadd_pd(k0, a_r, u1r0);
    u1r1 = _mm512_fmadd_pd(k1, a_r, u1r1);
    u1r2 = _mm512_mask3_fmadd_pd(k2, a_r, u1r2, mask4);
    u1i0 = _mm512_fmadd_pd(k0, a_i, u1i0);
    u1i1 = _mm512_fmadd_pd(k1, a_i, u1i1);
    u1i2 = _mm512_mask3_fmadd_pd(k2, a_i, u1i2, mask4);
    u2r0 = _mm512_fmadd_pd(k0, b_r, u2r0);
    u2r1 = _mm512_fmadd_pd(k1, b_r, u2r1);
    u2r2 = _mm512_mask3_fmadd_pd(k2, b_r, u2r2, mask4);
    u2i0 = _mm512_fmadd_pd(k0, b_i, u2i0);
    u2i1 = _mm512_fmadd_pd(k1, b_i, u2i1);
    u2i2 = _mm512_mask3_fmadd_pd(k2, b_i, u2i2, mask4);
  }
  _mm512_storeu_pd(u1_re, u1r0);
  _mm512_storeu_pd(u1_re + 8, u1r1);
  _mm512_mask_storeu_pd(u1_re + 16, mask4, u1r2);
  _mm512_storeu_pd(u1_im, u1i0);
  _mm512_storeu_pd(u1_im + 8, u1i1);
  _mm512_mask_storeu_pd(u1_im + 16, mask4, u1i2);
  _mm512_storeu_pd(u2_re, u2r0);
  _mm512_storeu_pd(u2_re + 8, u2r1);
  _mm512_mask_storeu_pd(u2_re + 16, mask4, u2r2);
  _mm512_storeu_pd(u2_im, u2i0);
  _mm512_storeu_pd(u2_im + 8, u2i1);
  _mm512_mask_storeu_pd(u2_im + 16, mask4, u2i2);
}

/*******************************************************************************
 * \brief One theta vector, nqs == 20: all outputs stay in 6 zmm registers.
 ******************************************************************************/
static void matvec_b1_nqs20(const double *restrict kernel,
                            const double *restrict t_re,
                            const double *restrict t_im, double *restrict u_re,
                            double *restrict u_im) {
  const __mmask8 mask4 = 0x0F;
  __m512d ur0 = _mm512_setzero_pd(), ur1 = _mm512_setzero_pd(),
          ur2 = _mm512_setzero_pd();
  __m512d ui0 = _mm512_setzero_pd(), ui1 = _mm512_setzero_pd(),
          ui2 = _mm512_setzero_pd();
  for (int q1 = 0; q1 < 20; q1++) {
    const double *col = kernel + (size_t)20 * (size_t)q1;
    const __m512d k0 = _mm512_loadu_pd(col);
    const __m512d k1 = _mm512_loadu_pd(col + 8);
    const __m512d k2 = _mm512_maskz_loadu_pd(mask4, col + 16);
    const __m512d a_r = _mm512_set1_pd(t_re[q1]);
    const __m512d a_i = _mm512_set1_pd(t_im[q1]);
    ur0 = _mm512_fmadd_pd(k0, a_r, ur0);
    ur1 = _mm512_fmadd_pd(k1, a_r, ur1);
    ur2 = _mm512_mask3_fmadd_pd(k2, a_r, ur2, mask4);
    ui0 = _mm512_fmadd_pd(k0, a_i, ui0);
    ui1 = _mm512_fmadd_pd(k1, a_i, ui1);
    ui2 = _mm512_mask3_fmadd_pd(k2, a_i, ui2, mask4);
  }
  _mm512_storeu_pd(u_re, ur0);
  _mm512_storeu_pd(u_re + 8, ur1);
  _mm512_mask_storeu_pd(u_re + 16, mask4, ur2);
  _mm512_storeu_pd(u_im, ui0);
  _mm512_storeu_pd(u_im + 8, ui1);
  _mm512_mask_storeu_pd(u_im + 16, mask4, ui2);
}

#elif defined(__AVX2__) && defined(__FMA__)

/*******************************************************************************
 * \brief Two theta vectors, nqs == 20, in two sweeps over q1: outputs 0-11
 *        in 12 ymm accumulators, then outputs 12-19 in 8.
 ******************************************************************************/
static void matvec_b2_nqs20(const double *restrict kernel,
                            const double *restrict t1_re,
                            const double *restrict t1_im,
                            const double *restrict t2_re,
                            const double *restrict t2_im,
                            double *restrict u1_re, double *restrict u1_im,
                            double *restrict u2_re, double *restrict u2_im) {
  {
    __m256d u1r0 = _mm256_setzero_pd(), u1r1 = _mm256_setzero_pd(),
            u1r2 = _mm256_setzero_pd();
    __m256d u1i0 = _mm256_setzero_pd(), u1i1 = _mm256_setzero_pd(),
            u1i2 = _mm256_setzero_pd();
    __m256d u2r0 = _mm256_setzero_pd(), u2r1 = _mm256_setzero_pd(),
            u2r2 = _mm256_setzero_pd();
    __m256d u2i0 = _mm256_setzero_pd(), u2i1 = _mm256_setzero_pd(),
            u2i2 = _mm256_setzero_pd();
    // one theta component at a time: 12 accumulators, 3 kernel columns and
    // one broadcast fit in the 16 ymm registers
    for (int q1 = 0; q1 < 20; q1++) {
      const double *col = kernel + 20 * q1;
      __m256d t = _mm256_broadcast_sd(t1_re + q1);
      u1r0 = _mm256_fmadd_pd(_mm256_loadu_pd(col), t, u1r0);
      u1r1 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 4), t, u1r1);
      u1r2 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 8), t, u1r2);
      t = _mm256_broadcast_sd(t1_im + q1);
      u1i0 = _mm256_fmadd_pd(_mm256_loadu_pd(col), t, u1i0);
      u1i1 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 4), t, u1i1);
      u1i2 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 8), t, u1i2);
      t = _mm256_broadcast_sd(t2_re + q1);
      u2r0 = _mm256_fmadd_pd(_mm256_loadu_pd(col), t, u2r0);
      u2r1 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 4), t, u2r1);
      u2r2 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 8), t, u2r2);
      t = _mm256_broadcast_sd(t2_im + q1);
      u2i0 = _mm256_fmadd_pd(_mm256_loadu_pd(col), t, u2i0);
      u2i1 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 4), t, u2i1);
      u2i2 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 8), t, u2i2);
    }
    _mm256_storeu_pd(u1_re, u1r0);
    _mm256_storeu_pd(u1_re + 4, u1r1);
    _mm256_storeu_pd(u1_re + 8, u1r2);
    _mm256_storeu_pd(u1_im, u1i0);
    _mm256_storeu_pd(u1_im + 4, u1i1);
    _mm256_storeu_pd(u1_im + 8, u1i2);
    _mm256_storeu_pd(u2_re, u2r0);
    _mm256_storeu_pd(u2_re + 4, u2r1);
    _mm256_storeu_pd(u2_re + 8, u2r2);
    _mm256_storeu_pd(u2_im, u2i0);
    _mm256_storeu_pd(u2_im + 4, u2i1);
    _mm256_storeu_pd(u2_im + 8, u2i2);
  }
  {
    __m256d u1r3 = _mm256_setzero_pd(), u1r4 = _mm256_setzero_pd();
    __m256d u1i3 = _mm256_setzero_pd(), u1i4 = _mm256_setzero_pd();
    __m256d u2r3 = _mm256_setzero_pd(), u2r4 = _mm256_setzero_pd();
    __m256d u2i3 = _mm256_setzero_pd(), u2i4 = _mm256_setzero_pd();
    for (int q1 = 0; q1 < 20; q1++) {
      const double *col = kernel + 20 * q1 + 12;
      __m256d t = _mm256_broadcast_sd(t1_re + q1);
      u1r3 = _mm256_fmadd_pd(_mm256_loadu_pd(col), t, u1r3);
      u1r4 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 4), t, u1r4);
      t = _mm256_broadcast_sd(t1_im + q1);
      u1i3 = _mm256_fmadd_pd(_mm256_loadu_pd(col), t, u1i3);
      u1i4 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 4), t, u1i4);
      t = _mm256_broadcast_sd(t2_re + q1);
      u2r3 = _mm256_fmadd_pd(_mm256_loadu_pd(col), t, u2r3);
      u2r4 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 4), t, u2r4);
      t = _mm256_broadcast_sd(t2_im + q1);
      u2i3 = _mm256_fmadd_pd(_mm256_loadu_pd(col), t, u2i3);
      u2i4 = _mm256_fmadd_pd(_mm256_loadu_pd(col + 4), t, u2i4);
    }
    _mm256_storeu_pd(u1_re + 12, u1r3);
    _mm256_storeu_pd(u1_re + 16, u1r4);
    _mm256_storeu_pd(u1_im + 12, u1i3);
    _mm256_storeu_pd(u1_im + 16, u1i4);
    _mm256_storeu_pd(u2_re + 12, u2r3);
    _mm256_storeu_pd(u2_re + 16, u2r4);
    _mm256_storeu_pd(u2_im + 12, u2i3);
    _mm256_storeu_pd(u2_im + 16, u2i4);
  }
}

/*******************************************************************************
 * \brief One theta vector, nqs == 20: all outputs stay in 10 ymm registers.
 ******************************************************************************/
static void matvec_b1_nqs20(const double *restrict kernel,
                            const double *restrict t_re,
                            const double *restrict t_im, double *restrict u_re,
                            double *restrict u_im) {
  __m256d ur0 = _mm256_setzero_pd(), ur1 = _mm256_setzero_pd(),
          ur2 = _mm256_setzero_pd(), ur3 = _mm256_setzero_pd(),
          ur4 = _mm256_setzero_pd();
  __m256d ui0 = _mm256_setzero_pd(), ui1 = _mm256_setzero_pd(),
          ui2 = _mm256_setzero_pd(), ui3 = _mm256_setzero_pd(),
          ui4 = _mm256_setzero_pd();
  for (int q1 = 0; q1 < 20; q1++) {
    const double *col = kernel + 20 * q1;
    const __m256d a_r = _mm256_broadcast_sd(t_re + q1);
    const __m256d a_i = _mm256_broadcast_sd(t_im + q1);
    const __m256d k0 = _mm256_loadu_pd(col);
    const __m256d k1 = _mm256_loadu_pd(col + 4);
    const __m256d k2 = _mm256_loadu_pd(col + 8);
    const __m256d k3 = _mm256_loadu_pd(col + 12);
    const __m256d k4 = _mm256_loadu_pd(col + 16);
    ur0 = _mm256_fmadd_pd(k0, a_r, ur0);
    ur1 = _mm256_fmadd_pd(k1, a_r, ur1);
    ur2 = _mm256_fmadd_pd(k2, a_r, ur2);
    ur3 = _mm256_fmadd_pd(k3, a_r, ur3);
    ur4 = _mm256_fmadd_pd(k4, a_r, ur4);
    ui0 = _mm256_fmadd_pd(k0, a_i, ui0);
    ui1 = _mm256_fmadd_pd(k1, a_i, ui1);
    ui2 = _mm256_fmadd_pd(k2, a_i, ui2);
    ui3 = _mm256_fmadd_pd(k3, a_i, ui3);
    ui4 = _mm256_fmadd_pd(k4, a_i, ui4);
  }
  _mm256_storeu_pd(u_re, ur0);
  _mm256_storeu_pd(u_re + 4, ur1);
  _mm256_storeu_pd(u_re + 8, ur2);
  _mm256_storeu_pd(u_re + 12, ur3);
  _mm256_storeu_pd(u_re + 16, ur4);
  _mm256_storeu_pd(u_im, ui0);
  _mm256_storeu_pd(u_im + 4, ui1);
  _mm256_storeu_pd(u_im + 8, ui2);
  _mm256_storeu_pd(u_im + 12, ui3);
  _mm256_storeu_pd(u_im + 16, ui4);
}

#endif

/*******************************************************************************
 * \brief u1 = K*theta1 and u2 = K*theta2 in one sweep over K.
 ******************************************************************************/
void cp2k_vdw_matvec_b2(const int nqs, const double *restrict kernel,
                        const double *restrict t1_re,
                        const double *restrict t1_im,
                        const double *restrict t2_re,
                        const double *restrict t2_im, double *restrict u1_re,
                        double *restrict u1_im, double *restrict u2_re,
                        double *restrict u2_im) {
#if defined(__AVX512F__)
  if (nqs == 20) {
    matvec_b2_nqs20(kernel, t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re,
                    u2_im);
    return;
  }
  for (int q2 = 0; q2 < nqs; q2 += 8) {
    const int nlane = (nqs - q2 < 8) ? nqs - q2 : 8;
    const __mmask8 mask = lane_mask(nlane);
    __m512d u1r = _mm512_setzero_pd(), u1i = _mm512_setzero_pd();
    __m512d u2r = _mm512_setzero_pd(), u2i = _mm512_setzero_pd();
    for (int q1 = 0; q1 < nqs; q1++) {
      const __m512d k = _mm512_maskz_loadu_pd(
          mask, kernel + (size_t)nqs * (size_t)q1 + (size_t)q2);
      u1r = _mm512_mask3_fmadd_pd(k, _mm512_set1_pd(t1_re[q1]), u1r, mask);
      u1i = _mm512_mask3_fmadd_pd(k, _mm512_set1_pd(t1_im[q1]), u1i, mask);
      u2r = _mm512_mask3_fmadd_pd(k, _mm512_set1_pd(t2_re[q1]), u2r, mask);
      u2i = _mm512_mask3_fmadd_pd(k, _mm512_set1_pd(t2_im[q1]), u2i, mask);
    }
    _mm512_mask_storeu_pd(u1_re + q2, mask, u1r);
    _mm512_mask_storeu_pd(u1_im + q2, mask, u1i);
    _mm512_mask_storeu_pd(u2_re + q2, mask, u2r);
    _mm512_mask_storeu_pd(u2_im + q2, mask, u2i);
  }
#else
#if defined(__AVX2__) && defined(__FMA__)
  if (nqs == 20) {
    matvec_b2_nqs20(kernel, t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re,
                    u2_im);
    return;
  }
#endif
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
#endif
}

/*******************************************************************************
 * \brief u = K*theta.
 ******************************************************************************/
void cp2k_vdw_matvec_b1(const int nqs, const double *restrict kernel,
                        const double *restrict t_re,
                        const double *restrict t_im, double *restrict u_re,
                        double *restrict u_im) {
#if defined(__AVX512F__)
  if (nqs == 20) {
    matvec_b1_nqs20(kernel, t_re, t_im, u_re, u_im);
    return;
  }
  for (int q2 = 0; q2 < nqs; q2 += 8) {
    const int nlane = (nqs - q2 < 8) ? nqs - q2 : 8;
    const __mmask8 mask = lane_mask(nlane);
    __m512d ur = _mm512_setzero_pd(), ui = _mm512_setzero_pd();
    for (int q1 = 0; q1 < nqs; q1++) {
      const __m512d k = _mm512_maskz_loadu_pd(
          mask, kernel + (size_t)nqs * (size_t)q1 + (size_t)q2);
      ur = _mm512_mask3_fmadd_pd(k, _mm512_set1_pd(t_re[q1]), ur, mask);
      ui = _mm512_mask3_fmadd_pd(k, _mm512_set1_pd(t_im[q1]), ui, mask);
    }
    _mm512_mask_storeu_pd(u_re + q2, mask, ur);
    _mm512_mask_storeu_pd(u_im + q2, mask, ui);
  }
#else
#if defined(__AVX2__) && defined(__FMA__)
  if (nqs == 20) {
    matvec_b1_nqs20(kernel, t_re, t_im, u_re, u_im);
    return;
  }
#endif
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
#endif
}

/*******************************************************************************
 * \brief Scalar reference and SIMD tail for one plane of forward spline theta.
 ******************************************************************************/
static inline void
vdw_spline_theta_scalar(const int n_start, const int n_plane, const int nqs,
                        const int ch0, const double *restrict q_mesh,
                        const double *restrict d2y_ch,
                        const double *restrict q0, const double *restrict rho,
                        const int *restrict spline_bin, double *restrict r_pl) {
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const double val_end = (ch0 == nqs - 1) ? 1.0 : 0.0;
  for (int i = n_start; i < n_plane; i++) {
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

/*******************************************************************************
 * \brief Evaluate one contiguous plane of forward DRSLL/LMKLL spline theta
 *        directly into the 2D R2C FFT input buffer.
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
#if defined(__AVX512F__) && defined(__AVX512VL__)
  const int max_lo0 = nqs - 2;
  const __m256i v_zero_i = _mm256_setzero_si256();
  const __m256i v_one_i = _mm256_set1_epi32(1);
  const __m256i v_max_lo0_i = _mm256_set1_epi32(max_lo0);
  const __m256i v_ch0_i = _mm256_set1_epi32(ch0);
  const __m512d v_x_end = _mm512_set1_pd(q_mesh[nqs - 1]);
  const __m512d v_val_end = _mm512_set1_pd((ch0 == nqs - 1) ? 1.0 : 0.0);
  const __m512d v_one_d = _mm512_set1_pd(1.0);
  const __m512d v_six = _mm512_set1_pd(6.0);
  int i = 0;
  for (; i <= n_plane - 8; i += 8) {
    __m256i lo0 = _mm256_sub_epi32(
        _mm256_loadu_si256((const __m256i *)(spline_bin + i)), v_one_i);
    lo0 = _mm256_min_epi32(_mm256_max_epi32(lo0, v_zero_i), v_max_lo0_i);
    const __m512d vq0 = _mm512_loadu_pd(q0 + i);
    const __m512d vrho = _mm512_loadu_pd(rho + i);
    const __mmask8 m_qend = _mm512_cmp_pd_mask(vq0, v_x_end, _CMP_EQ_OQ);
    const __mmask8 m_loend = _mm256_cmpeq_epi32_mask(lo0, v_max_lo0_i);
    const __mmask8 m_end = m_qend & m_loend;
    if (m_end == (__mmask8)0xFF) {
      _mm512_storeu_pd(r_pl + i, _mm512_mul_pd(v_val_end, vrho));
      continue;
    }
    const __m256i hi0 = _mm256_add_epi32(lo0, v_one_i);
    const __m512d q_lo = _mm512_i32gather_pd(lo0, q_mesh, 8);
    const __m512d q_hi = _mm512_i32gather_pd(lo0, q_mesh + 1, 8);
    const __m512d d2_lo = _mm512_i32gather_pd(lo0, d2y_ch, 8);
    const __m512d d2_hi = _mm512_i32gather_pd(lo0, d2y_ch + 1, 8);
    const __m512d dx = _mm512_sub_pd(q_hi, q_lo);
    const __m512d c_const = _mm512_div_pd(_mm512_mul_pd(dx, dx), v_six);
    const __m512d a = _mm512_div_pd(_mm512_sub_pd(q_hi, vq0), dx);
    const __m512d b = _mm512_div_pd(_mm512_sub_pd(vq0, q_lo), dx);
    const __m512d a3 = _mm512_mul_pd(_mm512_mul_pd(a, a), a);
    const __m512d b3 = _mm512_mul_pd(_mm512_mul_pd(b, b), b);
    const __m512d c = _mm512_mul_pd(_mm512_sub_pd(a3, a), c_const);
    const __m512d d = _mm512_mul_pd(_mm512_sub_pd(b3, b), c_const);
    const __mmask8 m_ylo = _mm256_cmpeq_epi32_mask(lo0, v_ch0_i);
    const __mmask8 m_yhi = _mm256_cmpeq_epi32_mask(hi0, v_ch0_i);
    const __m512d y_lo = _mm512_maskz_mov_pd(m_ylo, v_one_d);
    const __m512d y_hi = _mm512_maskz_mov_pd(m_yhi, v_one_d);
    const __m512d t1 =
        _mm512_add_pd(_mm512_mul_pd(a, y_lo), _mm512_mul_pd(b, y_hi));
    const __m512d t2 =
        _mm512_add_pd(_mm512_mul_pd(c, d2_lo), _mm512_mul_pd(d, d2_hi));
    const __m512d val =
        _mm512_mask_blend_pd(m_end, _mm512_add_pd(t1, t2), v_val_end);
    _mm512_storeu_pd(r_pl + i, _mm512_mul_pd(val, vrho));
  }
  vdw_spline_theta_scalar(i, n_plane, nqs, ch0, q_mesh, d2y_ch, q0, rho,
                          spline_bin, r_pl);
#elif defined(__AVX2__) && defined(__FMA__)
  const int max_lo0 = nqs - 2;
  const __m128i v_zero_i = _mm_setzero_si128();
  const __m128i v_one_i = _mm_set1_epi32(1);
  const __m128i v_max_lo0_i = _mm_set1_epi32(max_lo0);
  const __m128i v_ch0_i = _mm_set1_epi32(ch0);
  const __m256d v_x_end = _mm256_set1_pd(q_mesh[nqs - 1]);
  const __m256d v_val_end = _mm256_set1_pd((ch0 == nqs - 1) ? 1.0 : 0.0);
  const __m256d v_one_d = _mm256_set1_pd(1.0);
  const __m256d v_six = _mm256_set1_pd(6.0);
  int i = 0;
  for (; i <= n_plane - 4; i += 4) {
    __m128i lo0 = _mm_sub_epi32(
        _mm_loadu_si128((const __m128i *)(spline_bin + i)), v_one_i);
    lo0 = _mm_min_epi32(_mm_max_epi32(lo0, v_zero_i), v_max_lo0_i);
    const __m256d vq0 = _mm256_loadu_pd(q0 + i);
    const __m256d vrho = _mm256_loadu_pd(rho + i);
    const __m256d m_qend = _mm256_cmp_pd(vq0, v_x_end, _CMP_EQ_OQ);
    const __m256d m_loend =
        _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm_cmpeq_epi32(lo0, v_max_lo0_i)));
    const __m256d m_end = _mm256_and_pd(m_qend, m_loend);
    if (_mm256_movemask_pd(m_end) == 0xF) {
      _mm256_storeu_pd(r_pl + i, _mm256_mul_pd(v_val_end, vrho));
      continue;
    }
    const __m128i hi0 = _mm_add_epi32(lo0, v_one_i);
    const __m256d q_lo = _mm256_i32gather_pd(q_mesh, lo0, 8);
    const __m256d q_hi = _mm256_i32gather_pd(q_mesh + 1, lo0, 8);
    const __m256d d2_lo = _mm256_i32gather_pd(d2y_ch, lo0, 8);
    const __m256d d2_hi = _mm256_i32gather_pd(d2y_ch + 1, lo0, 8);
    const __m256d dx = _mm256_sub_pd(q_hi, q_lo);
    const __m256d c_const = _mm256_div_pd(_mm256_mul_pd(dx, dx), v_six);
    const __m256d a = _mm256_div_pd(_mm256_sub_pd(q_hi, vq0), dx);
    const __m256d b = _mm256_div_pd(_mm256_sub_pd(vq0, q_lo), dx);
    const __m256d a3 = _mm256_mul_pd(_mm256_mul_pd(a, a), a);
    const __m256d b3 = _mm256_mul_pd(_mm256_mul_pd(b, b), b);
    const __m256d c = _mm256_mul_pd(_mm256_sub_pd(a3, a), c_const);
    const __m256d d = _mm256_mul_pd(_mm256_sub_pd(b3, b), c_const);
    const __m256d m_ylo =
        _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm_cmpeq_epi32(lo0, v_ch0_i)));
    const __m256d m_yhi =
        _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm_cmpeq_epi32(hi0, v_ch0_i)));
    const __m256d y_lo = _mm256_and_pd(m_ylo, v_one_d);
    const __m256d y_hi = _mm256_and_pd(m_yhi, v_one_d);
    const __m256d t1 =
        _mm256_add_pd(_mm256_mul_pd(a, y_lo), _mm256_mul_pd(b, y_hi));
    const __m256d t2 =
        _mm256_add_pd(_mm256_mul_pd(c, d2_lo), _mm256_mul_pd(d, d2_hi));
    const __m256d val =
        _mm256_blendv_pd(_mm256_add_pd(t1, t2), v_val_end, m_end);
    _mm256_storeu_pd(r_pl + i, _mm256_mul_pd(val, vrho));
  }
  vdw_spline_theta_scalar(i, n_plane, nqs, ch0, q_mesh, d2y_ch, q0, rho,
                          spline_bin, r_pl);
#else
  vdw_spline_theta_scalar(0, n_plane, nqs, ch0, q_mesh, d2y_ch, q0, rho,
                          spline_bin, r_pl);
#endif
}

/*******************************************************************************
 * \brief Scalar reference and SIMD tail for one plane of backward potential
 *        and gradient-prefactor accumulation.
 ******************************************************************************/
static inline void vdw_accum_pot_scalar(
    const int n_start, const int n_plane, const int nqs, const int ch0,
    const double *restrict q_mesh, const double *restrict d2y_ch,
    const double *restrict q0, const double *restrict dq0_drho,
    const double *restrict dq0_dgradrho, const int *restrict spline_bin,
    const double *restrict u_pl, double *restrict potential,
    double *restrict hpot) {
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const int is_last_ch = (ch0 == nqs - 1);
  for (int i = n_start; i < n_plane; i++) {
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
 * \brief Accumulate one contiguous plane of inverse-transformed DRSLL/LMKLL
 *        channel into potential and gradient-prefactor arrays.
 ******************************************************************************/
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
#if defined(__AVX512F__) && defined(__AVX512VL__)
  const int max_lo0 = nqs - 2;
  const int is_last_ch = (ch0 == nqs - 1);
  const __m256i v_zero_i = _mm256_setzero_si256();
  const __m256i v_one_i = _mm256_set1_epi32(1);
  const __m256i v_max_lo0_i = _mm256_set1_epi32(max_lo0);
  const __m256i v_ch0_i = _mm256_set1_epi32(ch0);
  const __m512d v_zero_d = _mm512_setzero_pd();
  const __m512d v_one_d = _mm512_set1_pd(1.0);
  const __m512d v_three = _mm512_set1_pd(3.0);
  const __m512d v_six = _mm512_set1_pd(6.0);
  const __m512d v_x_end = _mm512_set1_pd(q_mesh[nqs - 1]);
  int i = 0;
  for (; i <= n_plane - 8; i += 8) {
    __m256i lo0 = _mm256_sub_epi32(
        _mm256_loadu_si256((const __m256i *)(spline_bin + i)), v_one_i);
    lo0 = _mm256_min_epi32(_mm256_max_epi32(lo0, v_zero_i), v_max_lo0_i);
    const __m512d vq0 = _mm512_loadu_pd(q0 + i);
    const __m512d vdr = _mm512_loadu_pd(dq0_drho + i);
    const __m512d vdg = _mm512_loadu_pd(dq0_dgradrho + i);
    const __mmask8 m_qend = _mm512_cmp_pd_mask(vq0, v_x_end, _CMP_EQ_OQ);
    const __mmask8 m_loend = _mm256_cmpeq_epi32_mask(lo0, v_max_lo0_i);
    const __mmask8 m_dr0 = _mm512_cmp_pd_mask(vdr, v_zero_d, _CMP_EQ_OQ);
    const __mmask8 m_dg0 = _mm512_cmp_pd_mask(vdg, v_zero_d, _CMP_EQ_OQ);
    const __mmask8 m_skip = m_qend & m_loend & m_dr0 & m_dg0;
    const __m512d vu = _mm512_loadu_pd(u_pl + i);
    if (m_skip == (__mmask8)0xFF) {
      if (is_last_ch) {
        const __m512d vpot = _mm512_loadu_pd(potential + i);
        _mm512_storeu_pd(potential + i, _mm512_add_pd(vpot, vu));
      }
      continue;
    }
    const __m256i hi0 = _mm256_add_epi32(lo0, v_one_i);
    const __m512d q_lo = _mm512_i32gather_pd(lo0, q_mesh, 8);
    const __m512d q_hi = _mm512_i32gather_pd(lo0, q_mesh + 1, 8);
    const __m512d d2_lo = _mm512_i32gather_pd(lo0, d2y_ch, 8);
    const __m512d d2_hi = _mm512_i32gather_pd(lo0, d2y_ch + 1, 8);
    const __m512d dq = _mm512_sub_pd(q_hi, q_lo);
    const __m512d dq_6 = _mm512_div_pd(dq, v_six);
    const __m512d a = _mm512_div_pd(_mm512_sub_pd(q_hi, vq0), dq);
    const __m512d b = _mm512_div_pd(_mm512_sub_pd(vq0, q_lo), dq);
    const __m512d a2 = _mm512_mul_pd(a, a);
    const __m512d b2 = _mm512_mul_pd(b, b);
    const __m512d c = _mm512_mul_pd(
        _mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(a2, a), a), dq), dq_6);
    const __m512d d = _mm512_mul_pd(
        _mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(b2, b), b), dq), dq_6);
    const __m512d e =
        _mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(v_three, a2), v_one_d), dq_6);
    const __m512d f =
        _mm512_mul_pd(_mm512_sub_pd(_mm512_mul_pd(v_three, b2), v_one_d), dq_6);
    const __mmask8 m_ylo = _mm256_cmpeq_epi32_mask(lo0, v_ch0_i);
    const __mmask8 m_yhi = _mm256_cmpeq_epi32_mask(hi0, v_ch0_i);
    const __m512d y_lo = _mm512_maskz_mov_pd(m_ylo, v_one_d);
    const __m512d y_hi = _mm512_maskz_mov_pd(m_yhi, v_one_d);
    const __m512d dP_dq0 = _mm512_add_pd(
        _mm512_sub_pd(_mm512_div_pd(_mm512_sub_pd(y_hi, y_lo), dq),
                      _mm512_mul_pd(e, d2_lo)),
        _mm512_mul_pd(f, d2_hi));
    const __m512d P = _mm512_add_pd(
        _mm512_add_pd(
            _mm512_add_pd(_mm512_mul_pd(a, y_lo), _mm512_mul_pd(b, y_hi)),
            _mm512_mul_pd(c, d2_lo)),
        _mm512_mul_pd(d, d2_hi));
    const __m512d pot_add =
        _mm512_mul_pd(vu, _mm512_add_pd(P, _mm512_mul_pd(dP_dq0, vdr)));
    const __m512d vpot = _mm512_loadu_pd(potential + i);
    if (is_last_ch) {
      const __m512d upd = _mm512_mask_blend_pd(m_skip, pot_add, vu);
      _mm512_storeu_pd(potential + i, _mm512_add_pd(vpot, upd));
    } else {
      const __mmask8 m_upd = (__mmask8)(~m_skip);
      _mm512_storeu_pd(potential + i,
                       _mm512_mask_add_pd(vpot, m_upd, vpot, pot_add));
    }
    const __mmask8 m_hpot = _mm512_cmp_pd_mask(vq0, v_x_end, _CMP_NEQ_UQ);
    if (m_hpot != 0) {
      const __m512d prefactor = _mm512_mul_pd(_mm512_mul_pd(vu, dP_dq0), vdg);
      const __m512d vhpot = _mm512_loadu_pd(hpot + i);
      _mm512_storeu_pd(hpot + i,
                       _mm512_mask_add_pd(vhpot, m_hpot, vhpot, prefactor));
    }
  }
  vdw_accum_pot_scalar(i, n_plane, nqs, ch0, q_mesh, d2y_ch, q0, dq0_drho,
                       dq0_dgradrho, spline_bin, u_pl, potential, hpot);
#elif defined(__AVX2__) && defined(__FMA__)
  const int max_lo0 = nqs - 2;
  const int is_last_ch = (ch0 == nqs - 1);
  const __m128i v_zero_i = _mm_setzero_si128();
  const __m128i v_one_i = _mm_set1_epi32(1);
  const __m128i v_max_lo0_i = _mm_set1_epi32(max_lo0);
  const __m128i v_ch0_i = _mm_set1_epi32(ch0);
  const __m256d v_zero_d = _mm256_setzero_pd();
  const __m256d v_one_d = _mm256_set1_pd(1.0);
  const __m256d v_three = _mm256_set1_pd(3.0);
  const __m256d v_six = _mm256_set1_pd(6.0);
  const __m256d v_x_end = _mm256_set1_pd(q_mesh[nqs - 1]);
  int i = 0;
  for (; i <= n_plane - 4; i += 4) {
    __m128i lo0 = _mm_sub_epi32(
        _mm_loadu_si128((const __m128i *)(spline_bin + i)), v_one_i);
    lo0 = _mm_min_epi32(_mm_max_epi32(lo0, v_zero_i), v_max_lo0_i);
    const __m256d vq0 = _mm256_loadu_pd(q0 + i);
    const __m256d vdr = _mm256_loadu_pd(dq0_drho + i);
    const __m256d vdg = _mm256_loadu_pd(dq0_dgradrho + i);
    const __m256d m_qend = _mm256_cmp_pd(vq0, v_x_end, _CMP_EQ_OQ);
    const __m256d m_loend = _mm256_castsi256_pd(
        _mm256_cvtepi32_epi64(_mm_cmpeq_epi32(lo0, v_max_lo0_i)));
    const __m256d m_dr0 = _mm256_cmp_pd(vdr, v_zero_d, _CMP_EQ_OQ);
    const __m256d m_dg0 = _mm256_cmp_pd(vdg, v_zero_d, _CMP_EQ_OQ);
    const __m256d m_skip =
        _mm256_and_pd(_mm256_and_pd(m_qend, m_loend), _mm256_and_pd(m_dr0, m_dg0));
    const __m256d vu = _mm256_loadu_pd(u_pl + i);
    if (_mm256_movemask_pd(m_skip) == 0xF) {
      if (is_last_ch) {
        const __m256d vpot = _mm256_loadu_pd(potential + i);
        _mm256_storeu_pd(potential + i, _mm256_add_pd(vpot, vu));
      }
      continue;
    }
    const __m128i hi0 = _mm_add_epi32(lo0, v_one_i);
    const __m256d q_lo = _mm256_i32gather_pd(q_mesh, lo0, 8);
    const __m256d q_hi = _mm256_i32gather_pd(q_mesh + 1, lo0, 8);
    const __m256d d2_lo = _mm256_i32gather_pd(d2y_ch, lo0, 8);
    const __m256d d2_hi = _mm256_i32gather_pd(d2y_ch + 1, lo0, 8);
    const __m256d dq = _mm256_sub_pd(q_hi, q_lo);
    const __m256d dq_6 = _mm256_div_pd(dq, v_six);
    const __m256d a = _mm256_div_pd(_mm256_sub_pd(q_hi, vq0), dq);
    const __m256d b = _mm256_div_pd(_mm256_sub_pd(vq0, q_lo), dq);
    const __m256d a2 = _mm256_mul_pd(a, a);
    const __m256d b2 = _mm256_mul_pd(b, b);
    const __m256d c = _mm256_mul_pd(
        _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(a2, a), a), dq), dq_6);
    const __m256d d = _mm256_mul_pd(
        _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(b2, b), b), dq), dq_6);
    const __m256d e =
        _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(v_three, a2), v_one_d), dq_6);
    const __m256d f =
        _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(v_three, b2), v_one_d), dq_6);
    const __m256d m_ylo =
        _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm_cmpeq_epi32(lo0, v_ch0_i)));
    const __m256d m_yhi =
        _mm256_castsi256_pd(_mm256_cvtepi32_epi64(_mm_cmpeq_epi32(hi0, v_ch0_i)));
    const __m256d y_lo = _mm256_and_pd(m_ylo, v_one_d);
    const __m256d y_hi = _mm256_and_pd(m_yhi, v_one_d);
    const __m256d dP_dq0 = _mm256_add_pd(
        _mm256_sub_pd(_mm256_div_pd(_mm256_sub_pd(y_hi, y_lo), dq),
                      _mm256_mul_pd(e, d2_lo)),
        _mm256_mul_pd(f, d2_hi));
    const __m256d P = _mm256_add_pd(
        _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(a, y_lo), _mm256_mul_pd(b, y_hi)),
            _mm256_mul_pd(c, d2_lo)),
        _mm256_mul_pd(d, d2_hi));
    const __m256d pot_add =
        _mm256_mul_pd(vu, _mm256_add_pd(P, _mm256_mul_pd(dP_dq0, vdr)));
    const __m256d vpot = _mm256_loadu_pd(potential + i);
    if (is_last_ch) {
      const __m256d upd = _mm256_blendv_pd(pot_add, vu, m_skip);
      _mm256_storeu_pd(potential + i, _mm256_add_pd(vpot, upd));
    } else {
      _mm256_storeu_pd(
          potential + i,
          _mm256_blendv_pd(_mm256_add_pd(vpot, pot_add), vpot, m_skip));
    }
    const __m256d m_hpot = _mm256_cmp_pd(vq0, v_x_end, _CMP_NEQ_UQ);
    if (_mm256_movemask_pd(m_hpot) != 0) {
      const __m256d prefactor = _mm256_mul_pd(_mm256_mul_pd(vu, dP_dq0), vdg);
      const __m256d vhpot = _mm256_loadu_pd(hpot + i);
      _mm256_storeu_pd(
          hpot + i,
          _mm256_blendv_pd(vhpot, _mm256_add_pd(vhpot, prefactor), m_hpot));
    }
  }
  vdw_accum_pot_scalar(i, n_plane, nqs, ch0, q_mesh, d2y_ch, q0, dq0_drho,
                       dq0_dgradrho, spline_bin, u_pl, potential, hpot);
#else
  vdw_accum_pot_scalar(0, n_plane, nqs, ch0, q_mesh, d2y_ch, q0, dq0_drho,
                       dq0_dgradrho, spline_bin, u_pl, potential, hpot);
#endif
}

// EOF
