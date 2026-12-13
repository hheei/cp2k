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

#if defined(__AVX512F__)
#include <immintrin.h>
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
  for (int q2 = 0; q2 < nqs; q2++) {
    u1_re[q2] = 0.0;
    u1_im[q2] = 0.0;
    u2_re[q2] = 0.0;
    u2_im[q2] = 0.0;
  }
  for (int q1 = 0; q1 < nqs; q1++) {
    const double *col = kernel + nqs * q1;
    const double a_r = t1_re[q1], a_i = t1_im[q1];
    const double b_r = t2_re[q1], b_i = t2_im[q1];
    for (int q2 = 0; q2 < nqs; q2++) {
      u1_re[q2] += col[q2] * a_r;
      u1_im[q2] += col[q2] * a_i;
      u2_re[q2] += col[q2] * b_r;
      u2_im[q2] += col[q2] * b_i;
    }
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
  for (int q2 = 0; q2 < nqs; q2++) {
    u_re[q2] = 0.0;
    u_im[q2] = 0.0;
  }
  for (int q1 = 0; q1 < nqs; q1++) {
    const double *col = kernel + nqs * q1;
    const double a_r = t_re[q1], a_i = t_im[q1];
    for (int q2 = 0; q2 < nqs; q2++) {
      u_re[q2] += col[q2] * a_r;
      u_im[q2] += col[q2] * a_i;
    }
  }
#endif
}

// EOF
