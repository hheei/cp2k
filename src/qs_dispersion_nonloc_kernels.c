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
    const double *col = kernel + 20 * q1;
    const __m512d k0 = _mm512_loadu_pd(col);
    const __m512d k1 = _mm512_loadu_pd(col + 8);
    const __m512d k2 = _mm512_maskz_loadu_pd(mask4, col + 16);
    const __m512d a_r = _mm512_set1_pd(t1_re[q1]);
    const __m512d a_i = _mm512_set1_pd(t1_im[q1]);
    const __m512d b_r = _mm512_set1_pd(t2_re[q1]);
    const __m512d b_i = _mm512_set1_pd(t2_im[q1]);
    u1r0 = _mm512_fmadd_pd(k0, a_r, u1r0);
    u1r1 = _mm512_fmadd_pd(k1, a_r, u1r1);
    u1r2 = _mm512_fmadd_pd(k2, a_r, u1r2);
    u1i0 = _mm512_fmadd_pd(k0, a_i, u1i0);
    u1i1 = _mm512_fmadd_pd(k1, a_i, u1i1);
    u1i2 = _mm512_fmadd_pd(k2, a_i, u1i2);
    u2r0 = _mm512_fmadd_pd(k0, b_r, u2r0);
    u2r1 = _mm512_fmadd_pd(k1, b_r, u2r1);
    u2r2 = _mm512_fmadd_pd(k2, b_r, u2r2);
    u2i0 = _mm512_fmadd_pd(k0, b_i, u2i0);
    u2i1 = _mm512_fmadd_pd(k1, b_i, u2i1);
    u2i2 = _mm512_fmadd_pd(k2, b_i, u2i2);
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
    const double *col = kernel + 20 * q1;
    const __m512d k0 = _mm512_loadu_pd(col);
    const __m512d k1 = _mm512_loadu_pd(col + 8);
    const __m512d k2 = _mm512_maskz_loadu_pd(mask4, col + 16);
    const __m512d a_r = _mm512_set1_pd(t_re[q1]);
    const __m512d a_i = _mm512_set1_pd(t_im[q1]);
    ur0 = _mm512_fmadd_pd(k0, a_r, ur0);
    ur1 = _mm512_fmadd_pd(k1, a_r, ur1);
    ur2 = _mm512_fmadd_pd(k2, a_r, ur2);
    ui0 = _mm512_fmadd_pd(k0, a_i, ui0);
    ui1 = _mm512_fmadd_pd(k1, a_i, ui1);
    ui2 = _mm512_fmadd_pd(k2, a_i, ui2);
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
      const __m512d k = _mm512_maskz_loadu_pd(mask, kernel + nqs * q1 + q2);
      u1r = _mm512_fmadd_pd(k, _mm512_set1_pd(t1_re[q1]), u1r);
      u1i = _mm512_fmadd_pd(k, _mm512_set1_pd(t1_im[q1]), u1i);
      u2r = _mm512_fmadd_pd(k, _mm512_set1_pd(t2_re[q1]), u2r);
      u2i = _mm512_fmadd_pd(k, _mm512_set1_pd(t2_im[q1]), u2i);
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
      const double k = kernel[nqs * q1 + q2];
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
      const __m512d k = _mm512_maskz_loadu_pd(mask, kernel + nqs * q1 + q2);
      ur = _mm512_fmadd_pd(k, _mm512_set1_pd(t_re[q1]), ur);
      ui = _mm512_fmadd_pd(k, _mm512_set1_pd(t_im[q1]), ui);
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
      const double k = kernel[nqs * q1 + q2];
      s_re = MULADD(k, t_re[q1], s_re);
      s_im = MULADD(k, t_im[q1], s_im);
    }
    u_re[q2] = s_re;
    u_im[q2] = s_im;
  }
#endif
}

// EOF
