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

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define VDW_NO_FP_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define VDW_NO_FP_CONTRACT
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
 * \brief Cubic spline interpolation of the vdW kernel table between two
 *        neighboring k points, element by element over the full matrix:
 *        out = (a*k_lo + b*k_hi) + (c*d2_lo + d*d2_hi).
 *        The kernel table is stored symmetric, hence this equals the upper
 *        triangle interpolation mirrored to the lower triangle.
 ******************************************************************************/
void cp2k_vdw_interp_kernel(const int n, const double a, const double b,
                            const double c, const double d,
                            const double *restrict k_lo,
                            const double *restrict k_hi,
                            const double *restrict d2_lo,
                            const double *restrict d2_hi,
                            double *restrict out) {
  int i = 0;
#if defined(__AVX512F__)
  const __m512d va = _mm512_set1_pd(a), vb = _mm512_set1_pd(b);
  const __m512d vc = _mm512_set1_pd(c), vd = _mm512_set1_pd(d);
  for (; i <= n - 8; i += 8) {
    const __m512d t1 =
        _mm512_fmadd_pd(vb, _mm512_loadu_pd(k_hi + i),
                        _mm512_mul_pd(va, _mm512_loadu_pd(k_lo + i)));
    const __m512d t2 =
        _mm512_fmadd_pd(vd, _mm512_loadu_pd(d2_hi + i),
                        _mm512_mul_pd(vc, _mm512_loadu_pd(d2_lo + i)));
    _mm512_storeu_pd(out + i, _mm512_add_pd(t1, t2));
  }
  if (i < n) {
    const __mmask8 mask = lane_mask(n - i);
    const __m512d t1 = _mm512_fmadd_pd(
        vb, _mm512_maskz_loadu_pd(mask, k_hi + i),
        _mm512_mul_pd(va, _mm512_maskz_loadu_pd(mask, k_lo + i)));
    const __m512d t2 = _mm512_fmadd_pd(
        vd, _mm512_maskz_loadu_pd(mask, d2_hi + i),
        _mm512_mul_pd(vc, _mm512_maskz_loadu_pd(mask, d2_lo + i)));
    _mm512_mask_storeu_pd(out + i, mask, _mm512_add_pd(t1, t2));
  }
  return;
#elif defined(__AVX2__) && defined(__FMA__)
  const __m256d va = _mm256_set1_pd(a), vb = _mm256_set1_pd(b);
  const __m256d vc = _mm256_set1_pd(c), vd = _mm256_set1_pd(d);
  for (; i <= n - 4; i += 4) {
    const __m256d t1 =
        _mm256_fmadd_pd(vb, _mm256_loadu_pd(k_hi + i),
                        _mm256_mul_pd(va, _mm256_loadu_pd(k_lo + i)));
    const __m256d t2 =
        _mm256_fmadd_pd(vd, _mm256_loadu_pd(d2_hi + i),
                        _mm256_mul_pd(vc, _mm256_loadu_pd(d2_lo + i)));
    _mm256_storeu_pd(out + i, _mm256_add_pd(t1, t2));
  }
#endif
  for (; i < n; i++) {
    out[i] =
        MULADD(b, k_hi[i], a * k_lo[i]) + MULADD(d, d2_hi[i], c * d2_lo[i]);
  }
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

/*******************************************************************************
 * Int8 spline bins with vacuum sentinel (nqs <= 128)
 *
 * bin8[i] > 0 is the 1-based lower spline interval as for the int32 kernels.
 * bin8[i] == -1 marks points which take the saturated branch:
 *   forward:  q0 == q_mesh[nqs-1] and lower interval nqs-1,
 *             theta = (ch0 == nqs-1 ? 1 : 0) * rho  (rho of any sign kept),
 *   backward: additionally dq0_drho == 0 and dq0_dgradrho == 0,
 *             only the last channel adds u to the potential.
 * The sentinel is decoded before any interval is looked up, so that no lane
 * ever reads outside of the spline tables.
 *
 * Per interval lo the divisions of the int32 kernels are replaced by the row
 *   tab[4*lo + 0..2] = {1/dq, dq/6, dq**2/6},  dq = q[lo+1] - q[lo].
 * The SIMD paths look the tables up without gathers: AVX-512 keeps all tables
 * of nqs <= 24 in registers (vpermi2pd), otherwise the adjacent pairs
 * (q[lo], q[lo+1]), (d2y[lo], d2y[lo+1]) and the rows of tab are read with
 * 16/32-byte loads and transposed (4-wide AVX2, two halves on AVX-512).
 ******************************************************************************/

#if defined(__AVX2__) && (defined(__FMA__) || defined(__AVX512F__))
#define VDW_B8_AVX2 1
#endif

#define VDW_TAB_W 4

/*******************************************************************************
 * \brief Interval table of the spline knots, see above.
 ******************************************************************************/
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

/*******************************************************************************
 * \brief Decoded lower interval (0-based) of a non-sentinel bin.
 ******************************************************************************/
static inline int vdw_bin8_lo0(const int bin, const int max_lo0) {
  int lo0 = bin - 1;
  if (lo0 < 0)
    lo0 = 0;
  if (lo0 > max_lo0)
    lo0 = max_lo0;
  return lo0;
}

/*******************************************************************************
 * \brief Scalar reference and SIMD tail of cp2k_vdw_spline_theta_plane_b8.
 ******************************************************************************/
static inline void vdw_spline_theta_b8_scalar(
    const int n_start, const int n_plane, const int nqs, const int ch0,
    const double *restrict q_mesh, const double *restrict d2y_ch,
    const double *restrict tab, const double *restrict q0,
    const double *restrict rho, const int8_t *restrict bin8,
    double *restrict r_pl) {
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const double val_end = (ch0 == nqs - 1) ? 1.0 : 0.0;
  for (int i = n_start; i < n_plane; i++) {
    const int bin = bin8[i];
    if (bin < 0) { // sentinel: saturated q0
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

/*******************************************************************************
 * \brief Scalar reference and SIMD tail of cp2k_vdw_accum_pot_plane_b8.
 ******************************************************************************/
static inline void vdw_accum_pot_b8_scalar(
    const int n_start, const int n_plane, const int nqs, const int ch0,
    const double *restrict q_mesh, const double *restrict d2y_ch,
    const double *restrict tab, const double *restrict q0,
    const double *restrict dq0_drho, const double *restrict dq0_dgradrho,
    const int8_t *restrict bin8, const double *restrict u_pl,
    double *restrict potential, double *restrict hpot) {
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const int is_last_ch = (ch0 == nqs - 1);
  for (int i = n_start; i < n_plane; i++) {
    const double u_val = u_pl[i];
    const int bin = bin8[i];
    if (bin < 0) { // sentinel: saturated q0 with zero q0 derivatives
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

#if defined(VDW_B8_AVX2)

/*******************************************************************************
 * \brief Load 4 int8 bins, return the sentinel lanes and the decoded 0-based
 *        lower intervals (sentinel lanes decoded to the last interval).
 ******************************************************************************/
static inline __m128i vdw_bin8_load4(const int8_t *bin8,
                                     const __m128i v_max_lo0, __m128i *m_sent) {
  int32_t raw;
  memcpy(&raw, bin8, 4);
  const __m128i bin = _mm_cvtepi8_epi32(_mm_cvtsi32_si128(raw));
  const __m128i zero = _mm_setzero_si128();
  *m_sent = _mm_cmplt_epi32(bin, zero);
  __m128i lo0 = _mm_sub_epi32(bin, _mm_set1_epi32(1));
  lo0 = _mm_min_epi32(_mm_max_epi32(lo0, zero), v_max_lo0);
  return _mm_blendv_epi8(lo0, v_max_lo0, *m_sent);
}

/*******************************************************************************
 * \brief lo = (x[idx[0..3]]), hi = (x[idx[0..3] + 1]) from four 16-byte loads.
 ******************************************************************************/
static inline void vdw_pairs4(const double *x, const int *idx, __m256d *lo,
                              __m256d *hi) {
  const __m256d a =
      _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(x + idx[0])),
                           _mm_loadu_pd(x + idx[2]), 1);
  const __m256d b =
      _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(x + idx[1])),
                           _mm_loadu_pd(x + idx[3]), 1);
  *lo = _mm256_unpacklo_pd(a, b);
  *hi = _mm256_unpackhi_pd(a, b);
}

/*******************************************************************************
 * \brief Rows tab[4*idx[0..3] + 0..2] transposed to (1/dq, dq/6, dq**2/6).
 ******************************************************************************/
static inline void vdw_rows4(const double *tab, const int *idx, __m256d *inv,
                             __m256d *dq_6, __m256d *dq2_6) {
  const __m256d r0 = _mm256_loadu_pd(tab + VDW_TAB_W * idx[0]);
  const __m256d r1 = _mm256_loadu_pd(tab + VDW_TAB_W * idx[1]);
  const __m256d r2 = _mm256_loadu_pd(tab + VDW_TAB_W * idx[2]);
  const __m256d r3 = _mm256_loadu_pd(tab + VDW_TAB_W * idx[3]);
  const __m256d t0 = _mm256_unpacklo_pd(r0, r1);
  const __m256d t1 = _mm256_unpackhi_pd(r0, r1);
  const __m256d t2 = _mm256_unpacklo_pd(r2, r3);
  const __m256d t3 = _mm256_unpackhi_pd(r2, r3);
  *inv = _mm256_permute2f128_pd(t0, t2, 0x20);
  *dq_6 = _mm256_permute2f128_pd(t1, t3, 0x20);
  *dq2_6 = _mm256_permute2f128_pd(t0, t2, 0x31);
}

#endif

#if defined(__AVX512F__) && defined(__AVX512VL__)

/*******************************************************************************
 * \brief Lookup table of up to 24 doubles held in three zmm registers,
 *        element k = src[stride*k] for k < n, zero otherwise.
 ******************************************************************************/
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

/*******************************************************************************
 * \brief Table lookup for indices 0 <= idx < 24 (vpermi2pd + vpermpd), m_hi
 *        selects the lanes with idx >= 16.
 ******************************************************************************/
static inline __m512d vdw_tab24_get(const vdw_tab24 *t, const __m512i idx,
                                    const __mmask8 m_hi) {
  const __m512d lo = _mm512_permutex2var_pd(t->t0, idx, t->t1);
  const __m512d hi = _mm512_permutexvar_pd(idx, t->t2);
  return _mm512_mask_blend_pd(m_hi, lo, hi);
}

/*******************************************************************************
 * \brief Load 8 int8 bins, return the sentinel mask and the decoded 0-based
 *        lower intervals (sentinel lanes decoded to the last interval).
 ******************************************************************************/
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

/*******************************************************************************
 * \brief 8-lane versions of vdw_pairs4 / vdw_rows4 for tables that do not fit
 *        into registers (nqs > 24).
 ******************************************************************************/
static inline void vdw_pairs8(const double *x, const int *idx, __m512d *lo,
                              __m512d *hi) {
  __m256d lo0, hi0, lo1, hi1;
  vdw_pairs4(x, idx, &lo0, &hi0);
  vdw_pairs4(x, idx + 4, &lo1, &hi1);
  *lo = _mm512_insertf64x4(_mm512_castpd256_pd512(lo0), lo1, 1);
  *hi = _mm512_insertf64x4(_mm512_castpd256_pd512(hi0), hi1, 1);
}

static inline void vdw_rows8(const double *tab, const int *idx, __m512d *inv,
                             __m512d *dq_6, __m512d *dq2_6) {
  __m256d inv0, dq60, c260, inv1, dq61, c261;
  vdw_rows4(tab, idx, &inv0, &dq60, &c260);
  vdw_rows4(tab, idx + 4, &inv1, &dq61, &c261);
  *inv = _mm512_insertf64x4(_mm512_castpd256_pd512(inv0), inv1, 1);
  *dq_6 = _mm512_insertf64x4(_mm512_castpd256_pd512(dq60), dq61, 1);
  *dq2_6 = _mm512_insertf64x4(_mm512_castpd256_pd512(c260), c261, 1);
}

/*******************************************************************************
 * \brief Register tables of one channel for nqs <= 24, see vdw_tab24.
 ******************************************************************************/
typedef struct {
  vdw_tab24 q, d2, inv, dq_6, dq2_6;
} vdw_regtabs;

static inline void vdw_regtabs_init(vdw_regtabs *t, const int in_regs,
                                    const int nqs, const double *q_mesh,
                                    const double *d2y_ch, const double *tab) {
  if (in_regs) {
    t->q = vdw_tab24_load(q_mesh, 1, nqs);
    t->d2 = vdw_tab24_load(d2y_ch, 1, nqs);
    t->inv = vdw_tab24_load(tab + 0, VDW_TAB_W, nqs - 1);
    t->dq_6 = vdw_tab24_load(tab + 1, VDW_TAB_W, nqs - 1);
    t->dq2_6 = vdw_tab24_load(tab + 2, VDW_TAB_W, nqs - 1);
  } else {
    const vdw_tab24 zero = {_mm512_setzero_pd(), _mm512_setzero_pd(),
                            _mm512_setzero_pd()};
    t->q = t->d2 = t->inv = t->dq_6 = t->dq2_6 = zero;
  }
}

/*******************************************************************************
 * \brief Spline data of the intervals lo0 (8 lanes), from the register tables
 *        for nqs <= 24, from 16-byte pair and row loads otherwise.
 ******************************************************************************/
static inline void vdw_lookup8(const int in_regs, const vdw_regtabs *t,
                               const double *q_mesh, const double *d2y_ch,
                               const double *tab, const __m512i lo0,
                               __m512d *q_lo, __m512d *q_hi, __m512d *d2_lo,
                               __m512d *d2_hi, __m512d *inv, __m512d *dq_6,
                               __m512d *dq2_6) {
  if (in_regs) {
    const __m512i v_16 = _mm512_set1_epi64(16);
    const __m512i hi0 = _mm512_add_epi64(lo0, _mm512_set1_epi64(1));
    const __mmask8 m_lo16 = _mm512_cmpge_epi64_mask(lo0, v_16);
    const __mmask8 m_hi16 = _mm512_cmpge_epi64_mask(hi0, v_16);
    *q_lo = vdw_tab24_get(&t->q, lo0, m_lo16);
    *q_hi = vdw_tab24_get(&t->q, hi0, m_hi16);
    *d2_lo = vdw_tab24_get(&t->d2, lo0, m_lo16);
    *d2_hi = vdw_tab24_get(&t->d2, hi0, m_hi16);
    *inv = vdw_tab24_get(&t->inv, lo0, m_lo16);
    *dq_6 = vdw_tab24_get(&t->dq_6, lo0, m_lo16);
    *dq2_6 = vdw_tab24_get(&t->dq2_6, lo0, m_lo16);
  } else {
    int idx[8];
    _mm256_storeu_si256((__m256i *)idx, _mm512_cvtepi64_epi32(lo0));
    vdw_pairs8(q_mesh, idx, q_lo, q_hi);
    vdw_pairs8(d2y_ch, idx, d2_lo, d2_hi);
    vdw_rows8(tab, idx, inv, dq_6, dq2_6);
  }
}

#endif

/*******************************************************************************
 * \brief Forward spline theta of one plane, int8 bins with vacuum sentinel.
 ******************************************************************************/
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
  int i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
  {
    const int max_lo0 = nqs - 2;
    const int in_regs = (nqs <= 24);
    vdw_regtabs rt;
    vdw_regtabs_init(&rt, in_regs, nqs, q_mesh, d2y_ch, tab);
    const __m512i v_max_lo0 = _mm512_set1_epi64(max_lo0);
    const __m512i v_ch0 = _mm512_set1_epi64(ch0);
    const __m512i v_one_i = _mm512_set1_epi64(1);
    const __m512d v_x_end = _mm512_set1_pd(q_mesh[nqs - 1]);
    const __m512d v_val_end = _mm512_set1_pd((ch0 == nqs - 1) ? 1.0 : 0.0);
    const __m512d v_one = _mm512_set1_pd(1.0);
    for (; i <= n_plane - 8; i += 8) {
      __mmask8 m_sent;
      const __m512i lo0 = vdw_bin8_load8(bin8 + i, max_lo0, &m_sent);
      const __m512d vrho = _mm512_loadu_pd(rho + i);
      if (m_sent == (__mmask8)0xFF) {
        _mm512_storeu_pd(r_pl + i, _mm512_mul_pd(v_val_end, vrho));
        continue;
      }
      const __m512d vq0 = _mm512_loadu_pd(q0 + i);
      const __mmask8 m_end =
          m_sent | (_mm512_cmp_pd_mask(vq0, v_x_end, _CMP_EQ_OQ) &
                    _mm512_cmpeq_epi64_mask(lo0, v_max_lo0));
      if (m_end == (__mmask8)0xFF) {
        _mm512_storeu_pd(r_pl + i, _mm512_mul_pd(v_val_end, vrho));
        continue;
      }
      const __m512i hi0 = _mm512_add_epi64(lo0, v_one_i);
      __m512d q_lo, q_hi, d2_lo, d2_hi, inv, dq_6v, c26;
      vdw_lookup8(in_regs, &rt, q_mesh, d2y_ch, tab, lo0, &q_lo, &q_hi, &d2_lo,
                  &d2_hi, &inv, &dq_6v, &c26);
      (void)dq_6v;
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
      const __m512d y_lo =
          _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(lo0, v_ch0), v_one);
      const __m512d y_hi =
          _mm512_maskz_mov_pd(_mm512_cmpeq_epi64_mask(hi0, v_ch0), v_one);
      const __m512d t1 =
          _mm512_add_pd(_mm512_mul_pd(a, y_lo), _mm512_mul_pd(b, y_hi));
      const __m512d t2 =
          _mm512_add_pd(_mm512_mul_pd(c, d2_lo), _mm512_mul_pd(d, d2_hi));
      const __m512d val =
          _mm512_mask_blend_pd(m_end, _mm512_add_pd(t1, t2), v_val_end);
      _mm512_storeu_pd(r_pl + i, _mm512_mul_pd(val, vrho));
    }
  }
#endif
#if defined(VDW_B8_AVX2)
  {
    const int max_lo0 = nqs - 2;
    const __m128i v_one_i = _mm_set1_epi32(1);
    const __m128i v_max_lo0_i = _mm_set1_epi32(max_lo0);
    const __m128i v_ch0_i = _mm_set1_epi32(ch0);
    const __m256d v_x_end = _mm256_set1_pd(q_mesh[nqs - 1]);
    const __m256d v_val_end = _mm256_set1_pd((ch0 == nqs - 1) ? 1.0 : 0.0);
    const __m256d v_one_d = _mm256_set1_pd(1.0);
    for (; i <= n_plane - 4; i += 4) {
      __m128i m_sent_i;
      const __m128i lo0 = vdw_bin8_load4(bin8 + i, v_max_lo0_i, &m_sent_i);
      const __m256d vrho = _mm256_loadu_pd(rho + i);
      if (_mm_movemask_ps(_mm_castsi128_ps(m_sent_i)) == 0xF) {
        _mm256_storeu_pd(r_pl + i, _mm256_mul_pd(v_val_end, vrho));
        continue;
      }
      const __m256d m_sent =
          _mm256_castsi256_pd(_mm256_cvtepi32_epi64(m_sent_i));
      const __m256d vq0 = _mm256_loadu_pd(q0 + i);
      const __m256d m_loend = _mm256_castsi256_pd(
          _mm256_cvtepi32_epi64(_mm_cmpeq_epi32(lo0, v_max_lo0_i)));
      const __m256d m_end = _mm256_or_pd(
          m_sent,
          _mm256_and_pd(_mm256_cmp_pd(vq0, v_x_end, _CMP_EQ_OQ), m_loend));
      if (_mm256_movemask_pd(m_end) == 0xF) {
        _mm256_storeu_pd(r_pl + i, _mm256_mul_pd(v_val_end, vrho));
        continue;
      }
      int idx[4];
      _mm_storeu_si128((__m128i *)idx, lo0);
      __m256d q_lo, q_hi, d2_lo, d2_hi, inv, dq_6v, c26;
      vdw_pairs4(q_mesh, idx, &q_lo, &q_hi);
      vdw_pairs4(d2y_ch, idx, &d2_lo, &d2_hi);
      vdw_rows4(tab, idx, &inv, &dq_6v, &c26);
      (void)dq_6v;
      const __m128i hi0 = _mm_add_epi32(lo0, v_one_i);
      const __m256d a = _mm256_blendv_pd(
          _mm256_mul_pd(_mm256_sub_pd(q_hi, vq0), inv), v_one_d,
          _mm256_cmp_pd(vq0, q_lo, _CMP_EQ_OQ));
      const __m256d b = _mm256_blendv_pd(
          _mm256_mul_pd(_mm256_sub_pd(vq0, q_lo), inv), v_one_d,
          _mm256_cmp_pd(vq0, q_hi, _CMP_EQ_OQ));
      const __m256d c = _mm256_mul_pd(
          _mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(a, a), a), a), c26);
      const __m256d d = _mm256_mul_pd(
          _mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(b, b), b), b), c26);
      const __m256d y_lo =
          _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                            _mm_cmpeq_epi32(lo0, v_ch0_i))),
                        v_one_d);
      const __m256d y_hi =
          _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                            _mm_cmpeq_epi32(hi0, v_ch0_i))),
                        v_one_d);
      const __m256d t1 =
          _mm256_add_pd(_mm256_mul_pd(a, y_lo), _mm256_mul_pd(b, y_hi));
      const __m256d t2 =
          _mm256_add_pd(_mm256_mul_pd(c, d2_lo), _mm256_mul_pd(d, d2_hi));
      const __m256d val =
          _mm256_blendv_pd(_mm256_add_pd(t1, t2), v_val_end, m_end);
      _mm256_storeu_pd(r_pl + i, _mm256_mul_pd(val, vrho));
    }
  }
#endif
  vdw_spline_theta_b8_scalar(i, n_plane, nqs, ch0, q_mesh, d2y_ch, tab, q0, rho,
                             bin8, r_pl);
}

/*******************************************************************************
 * \brief Backward potential and gradient-prefactor accumulation of one plane,
 *        int8 bins with vacuum sentinel.
 ******************************************************************************/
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
  int i = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
  {
    const int max_lo0 = nqs - 2;
    const int is_last_ch = (ch0 == nqs - 1);
    const int in_regs = (nqs <= 24);
    vdw_regtabs rt;
    vdw_regtabs_init(&rt, in_regs, nqs, q_mesh, d2y_ch, tab);
    const __m512i v_max_lo0 = _mm512_set1_epi64(max_lo0);
    const __m512i v_ch0 = _mm512_set1_epi64(ch0);
    const __m512i v_one_i = _mm512_set1_epi64(1);
    const __m512d v_zero = _mm512_setzero_pd();
    const __m512d v_one = _mm512_set1_pd(1.0);
    const __m512d v_three = _mm512_set1_pd(3.0);
    const __m512d v_x_end = _mm512_set1_pd(q_mesh[nqs - 1]);
    for (; i <= n_plane - 8; i += 8) {
      __mmask8 m_sent;
      const __m512i lo0 = vdw_bin8_load8(bin8 + i, max_lo0, &m_sent);
      if (m_sent == (__mmask8)0xFF) { // all vacuum: q0 and derivatives unused
        if (is_last_ch) {
          _mm512_storeu_pd(potential + i,
                           _mm512_add_pd(_mm512_loadu_pd(potential + i),
                                         _mm512_loadu_pd(u_pl + i)));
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
      const __m512d vu = _mm512_loadu_pd(u_pl + i);
      if (m_skip == (__mmask8)0xFF) {
        if (is_last_ch) {
          _mm512_storeu_pd(potential + i,
                           _mm512_add_pd(_mm512_loadu_pd(potential + i), vu));
        }
        continue;
      }
      const __m512i hi0 = _mm512_add_epi64(lo0, v_one_i);
      __m512d q_lo, q_hi, d2_lo, d2_hi, inv, dq_6v, c26;
      vdw_lookup8(in_regs, &rt, q_mesh, d2y_ch, tab, lo0, &q_lo, &q_hi, &d2_lo,
                  &d2_hi, &inv, &dq_6v, &c26);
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
          _mm512_mul_pd(vu, _mm512_add_pd(P, _mm512_mul_pd(dP_dq0, vdr)));
      const __m512d vpot = _mm512_loadu_pd(potential + i);
      if (is_last_ch) {
        const __m512d upd = _mm512_mask_blend_pd(m_skip, pot_add, vu);
        _mm512_storeu_pd(potential + i, _mm512_add_pd(vpot, upd));
      } else {
        _mm512_storeu_pd(
            potential + i,
            _mm512_mask_add_pd(vpot, (__mmask8)(~m_skip), vpot, pot_add));
      }
      // hpot for q0 != q_cut (incl. NaN); sentinel lanes have q0 == q_cut
      const __mmask8 m_hpot =
          _mm512_cmp_pd_mask(vq0, v_x_end, _CMP_NEQ_UQ) & (__mmask8)(~m_sent);
      if (m_hpot != 0) {
        const __m512d prefactor = _mm512_mul_pd(_mm512_mul_pd(vu, dP_dq0), vdg);
        const __m512d vhpot = _mm512_loadu_pd(hpot + i);
        _mm512_storeu_pd(hpot + i,
                         _mm512_mask_add_pd(vhpot, m_hpot, vhpot, prefactor));
      }
    }
  }
#endif
#if defined(VDW_B8_AVX2)
  {
    const int max_lo0 = nqs - 2;
    const int is_last_ch = (ch0 == nqs - 1);
    const __m128i v_one_i = _mm_set1_epi32(1);
    const __m128i v_max_lo0_i = _mm_set1_epi32(max_lo0);
    const __m128i v_ch0_i = _mm_set1_epi32(ch0);
    const __m256d v_zero_d = _mm256_setzero_pd();
    const __m256d v_one_d = _mm256_set1_pd(1.0);
    const __m256d v_three = _mm256_set1_pd(3.0);
    const __m256d v_x_end = _mm256_set1_pd(q_mesh[nqs - 1]);
    for (; i <= n_plane - 4; i += 4) {
      __m128i m_sent_i;
      const __m128i lo0 = vdw_bin8_load4(bin8 + i, v_max_lo0_i, &m_sent_i);
      if (_mm_movemask_ps(_mm_castsi128_ps(m_sent_i)) == 0xF) {
        if (is_last_ch) {
          _mm256_storeu_pd(potential + i,
                           _mm256_add_pd(_mm256_loadu_pd(potential + i),
                                         _mm256_loadu_pd(u_pl + i)));
        }
        continue;
      }
      const __m256d m_sent =
          _mm256_castsi256_pd(_mm256_cvtepi32_epi64(m_sent_i));
      const __m256d vq0 = _mm256_loadu_pd(q0 + i);
      const __m256d vdr = _mm256_loadu_pd(dq0_drho + i);
      const __m256d vdg = _mm256_loadu_pd(dq0_dgradrho + i);
      const __m256d m_qend = _mm256_cmp_pd(vq0, v_x_end, _CMP_EQ_OQ);
      const __m256d m_loend = _mm256_castsi256_pd(
          _mm256_cvtepi32_epi64(_mm_cmpeq_epi32(lo0, v_max_lo0_i)));
      const __m256d m_skip = _mm256_or_pd(
          m_sent, _mm256_and_pd(
                      _mm256_and_pd(m_qend, m_loend),
                      _mm256_and_pd(_mm256_cmp_pd(vdr, v_zero_d, _CMP_EQ_OQ),
                                    _mm256_cmp_pd(vdg, v_zero_d, _CMP_EQ_OQ))));
      const __m256d vu = _mm256_loadu_pd(u_pl + i);
      if (_mm256_movemask_pd(m_skip) == 0xF) {
        if (is_last_ch) {
          _mm256_storeu_pd(potential + i,
                           _mm256_add_pd(_mm256_loadu_pd(potential + i), vu));
        }
        continue;
      }
      int idx[4];
      _mm_storeu_si128((__m128i *)idx, lo0);
      __m256d q_lo, q_hi, d2_lo, d2_hi, inv, dq_6v, c26;
      vdw_pairs4(q_mesh, idx, &q_lo, &q_hi);
      vdw_pairs4(d2y_ch, idx, &d2_lo, &d2_hi);
      vdw_rows4(tab, idx, &inv, &dq_6v, &c26);
      const __m128i hi0 = _mm_add_epi32(lo0, v_one_i);
      const __m256d a = _mm256_blendv_pd(
          _mm256_mul_pd(_mm256_sub_pd(q_hi, vq0), inv), v_one_d,
          _mm256_cmp_pd(vq0, q_lo, _CMP_EQ_OQ));
      const __m256d b = _mm256_blendv_pd(
          _mm256_mul_pd(_mm256_sub_pd(vq0, q_lo), inv), v_one_d,
          _mm256_cmp_pd(vq0, q_hi, _CMP_EQ_OQ));
      const __m256d a2 = _mm256_mul_pd(a, a);
      const __m256d b2 = _mm256_mul_pd(b, b);
      const __m256d c =
          _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(a2, a), a), c26);
      const __m256d d =
          _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(b2, b), b), c26);
      const __m256d e = _mm256_mul_pd(
          _mm256_sub_pd(_mm256_mul_pd(v_three, a2), v_one_d), dq_6v);
      const __m256d f = _mm256_mul_pd(
          _mm256_sub_pd(_mm256_mul_pd(v_three, b2), v_one_d), dq_6v);
      const __m256d y_lo =
          _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                            _mm_cmpeq_epi32(lo0, v_ch0_i))),
                        v_one_d);
      const __m256d y_hi =
          _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                            _mm_cmpeq_epi32(hi0, v_ch0_i))),
                        v_one_d);
      const __m256d dP_dq0 = _mm256_add_pd(
          _mm256_sub_pd(_mm256_mul_pd(_mm256_sub_pd(y_hi, y_lo), inv),
                        _mm256_mul_pd(e, d2_lo)),
          _mm256_mul_pd(f, d2_hi));
      const __m256d P =
          _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a, y_lo),
                                                    _mm256_mul_pd(b, y_hi)),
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
      // hpot for q0 != q_cut (incl. NaN); sentinel lanes have q0 == q_cut
      const __m256d m_hpot =
          _mm256_andnot_pd(m_sent, _mm256_cmp_pd(vq0, v_x_end, _CMP_NEQ_UQ));
      if (_mm256_movemask_pd(m_hpot) != 0) {
        const __m256d prefactor = _mm256_mul_pd(_mm256_mul_pd(vu, dP_dq0), vdg);
        const __m256d vhpot = _mm256_loadu_pd(hpot + i);
        _mm256_storeu_pd(
            hpot + i,
            _mm256_blendv_pd(vhpot, _mm256_add_pd(vhpot, prefactor), m_hpot));
      }
    }
  }
#endif
  vdw_accum_pot_b8_scalar(i, n_plane, nqs, ch0, q_mesh, d2y_ch, tab, q0,
                          dq0_drho, dq0_dgradrho, bin8, u_pl, potential, hpot);
}

/*******************************************************************************
 * \brief Scalar reference and SIMD tail of cp2k_vdw_spline_theta_plane_b8_k2
 *        for channel pair (ch0, ch0 + 1).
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

/*******************************************************************************
 * \brief Scalar reference and SIMD tail of cp2k_vdw_accum_pot_plane_b8_k2
 *        for channel pair (ch0, ch0 + 1) with exact sequential accumulation.
 ******************************************************************************/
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
static inline void vdw_d2_buf24_init(double buf[24], const int in_regs,
                                     const int nqs, const double *d2y_ch) {
  for (int k = 0; k < 24; k++) {
    buf[k] = (in_regs && k < nqs) ? d2y_ch[k] : 0.0;
  }
}

static inline void vdw_lookup8_d2_only(const int in_regs, const double buf[24],
                                       const double *d2y_ch, const __m512i lo0,
                                       const __m512i hi0, const __mmask8 m_lo16,
                                       const __mmask8 m_hi16, const int idx[8],
                                       __m512d *d2_lo, __m512d *d2_hi) {
  if (in_regs) {
    vdw_tab24 d2t;
    d2t.t0 = _mm512_loadu_pd(buf);
    d2t.t1 = _mm512_loadu_pd(buf + 8);
    d2t.t2 = _mm512_loadu_pd(buf + 16);
    *d2_lo = vdw_tab24_get(&d2t, lo0, m_lo16);
    *d2_hi = vdw_tab24_get(&d2t, hi0, m_hi16);
  } else {
    vdw_pairs8(d2y_ch, idx, d2_lo, d2_hi);
  }
}
#endif

/*******************************************************************************
 * \brief Forward spline theta of one plane for K=2 channels (ch0, ch0 + 1),
 *        int8 bins with vacuum sentinel. Bit-exact vs two 1-channel calls.
 ******************************************************************************/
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
  {
    const int ch1 = ch0 + 1;
    const int max_lo0 = nqs - 2;
    const int in_regs = (nqs <= 24);
    vdw_tab24 t_q, t_inv, t_dq2_6;
    if (in_regs) {
      t_q = vdw_tab24_load(q_mesh, 1, nqs);
      t_inv = vdw_tab24_load(tab + 0, VDW_TAB_W, nqs - 1);
      t_dq2_6 = vdw_tab24_load(tab + 2, VDW_TAB_W, nqs - 1);
    } else {
      const vdw_tab24 z = {_mm512_setzero_pd(), _mm512_setzero_pd(),
                           _mm512_setzero_pd()};
      t_q = t_inv = t_dq2_6 = z;
    }
    double d2_buf0[24], d2_buf1[24];
    vdw_d2_buf24_init(d2_buf0, in_regs, nqs, d2y_ch0);
    vdw_d2_buf24_init(d2_buf1, in_regs, nqs, d2y_ch1);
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
      __m512d q_lo, q_hi, inv, c26;
      __mmask8 m_lo16 = 0, m_hi16 = 0;
      int idx[8];
      if (in_regs) {
        m_lo16 = _mm512_cmpge_epi64_mask(lo0, v_16);
        m_hi16 = _mm512_cmpge_epi64_mask(hi0, v_16);
        q_lo = vdw_tab24_get(&t_q, lo0, m_lo16);
        q_hi = vdw_tab24_get(&t_q, hi0, m_hi16);
        inv = vdw_tab24_get(&t_inv, lo0, m_lo16);
        c26 = vdw_tab24_get(&t_dq2_6, lo0, m_lo16);
      } else {
        __m512d dq_6v;
        _mm256_storeu_si256((__m256i *)idx, _mm512_cvtepi64_epi32(lo0));
        vdw_pairs8(q_mesh, idx, &q_lo, &q_hi);
        vdw_rows8(tab, idx, &inv, &dq_6v, &c26);
        (void)dq_6v;
      }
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
      vdw_lookup8_d2_only(in_regs, d2_buf0, d2y_ch0, lo0, hi0, m_lo16, m_hi16,
                          idx, &d2_lo, &d2_hi);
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

      vdw_lookup8_d2_only(in_regs, d2_buf1, d2y_ch1, lo0, hi0, m_lo16, m_hi16,
                          idx, &d2_lo, &d2_hi);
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
#if defined(VDW_B8_AVX2)
  {
    const int ch1 = ch0 + 1;
    const int max_lo0 = nqs - 2;
    const __m128i v_one_i = _mm_set1_epi32(1);
    const __m128i v_max_lo0_i = _mm_set1_epi32(max_lo0);
    const __m128i v_ch0_i = _mm_set1_epi32(ch0);
    const __m128i v_ch1_i = _mm_set1_epi32(ch1);
    const __m256d v_x_end = _mm256_set1_pd(q_mesh[nqs - 1]);
    const __m256d v_zero_d = _mm256_setzero_pd();
    const __m256d v_val_end1 = _mm256_set1_pd((ch1 == nqs - 1) ? 1.0 : 0.0);
    const __m256d v_one_d = _mm256_set1_pd(1.0);
    for (; i <= n_plane - 4; i += 4) {
      __m128i m_sent_i;
      const __m128i lo0 = vdw_bin8_load4(bin8 + i, v_max_lo0_i, &m_sent_i);
      const __m256d vrho = _mm256_loadu_pd(rho + i);
      if (_mm_movemask_ps(_mm_castsi128_ps(m_sent_i)) == 0xF) {
        _mm256_storeu_pd(r_pl0 + i, _mm256_mul_pd(v_zero_d, vrho));
        _mm256_storeu_pd(r_pl1 + i, _mm256_mul_pd(v_val_end1, vrho));
        continue;
      }
      const __m256d m_sent =
          _mm256_castsi256_pd(_mm256_cvtepi32_epi64(m_sent_i));
      const __m256d vq0 = _mm256_loadu_pd(q0 + i);
      const __m256d m_loend = _mm256_castsi256_pd(
          _mm256_cvtepi32_epi64(_mm_cmpeq_epi32(lo0, v_max_lo0_i)));
      const __m256d m_end = _mm256_or_pd(
          m_sent,
          _mm256_and_pd(_mm256_cmp_pd(vq0, v_x_end, _CMP_EQ_OQ), m_loend));
      if (_mm256_movemask_pd(m_end) == 0xF) {
        _mm256_storeu_pd(r_pl0 + i, _mm256_mul_pd(v_zero_d, vrho));
        _mm256_storeu_pd(r_pl1 + i, _mm256_mul_pd(v_val_end1, vrho));
        continue;
      }
      int idx[4];
      _mm_storeu_si128((__m128i *)idx, lo0);
      __m256d q_lo, q_hi, inv, dq_6v, c26;
      vdw_pairs4(q_mesh, idx, &q_lo, &q_hi);
      vdw_rows4(tab, idx, &inv, &dq_6v, &c26);
      (void)dq_6v;
      const __m128i hi0 = _mm_add_epi32(lo0, v_one_i);
      const __m256d a = _mm256_blendv_pd(
          _mm256_mul_pd(_mm256_sub_pd(q_hi, vq0), inv), v_one_d,
          _mm256_cmp_pd(vq0, q_lo, _CMP_EQ_OQ));
      const __m256d b = _mm256_blendv_pd(
          _mm256_mul_pd(_mm256_sub_pd(vq0, q_lo), inv), v_one_d,
          _mm256_cmp_pd(vq0, q_hi, _CMP_EQ_OQ));
      const __m256d c = _mm256_mul_pd(
          _mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(a, a), a), a), c26);
      const __m256d d = _mm256_mul_pd(
          _mm256_sub_pd(_mm256_mul_pd(_mm256_mul_pd(b, b), b), b), c26);

      __m256d d2_lo, d2_hi;
      vdw_pairs4(d2y_ch0, idx, &d2_lo, &d2_hi);
      {
        const __m256d y_lo =
            _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                              _mm_cmpeq_epi32(lo0, v_ch0_i))),
                          v_one_d);
        const __m256d y_hi =
            _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                              _mm_cmpeq_epi32(hi0, v_ch0_i))),
                          v_one_d);
        const __m256d t1 =
            _mm256_add_pd(_mm256_mul_pd(a, y_lo), _mm256_mul_pd(b, y_hi));
        const __m256d t2 =
            _mm256_add_pd(_mm256_mul_pd(c, d2_lo), _mm256_mul_pd(d, d2_hi));
        const __m256d val =
            _mm256_blendv_pd(_mm256_add_pd(t1, t2), v_zero_d, m_end);
        _mm256_storeu_pd(r_pl0 + i, _mm256_mul_pd(val, vrho));
      }

      vdw_pairs4(d2y_ch1, idx, &d2_lo, &d2_hi);
      {
        const __m256d y_lo =
            _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                              _mm_cmpeq_epi32(lo0, v_ch1_i))),
                          v_one_d);
        const __m256d y_hi =
            _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                              _mm_cmpeq_epi32(hi0, v_ch1_i))),
                          v_one_d);
        const __m256d t1 =
            _mm256_add_pd(_mm256_mul_pd(a, y_lo), _mm256_mul_pd(b, y_hi));
        const __m256d t2 =
            _mm256_add_pd(_mm256_mul_pd(c, d2_lo), _mm256_mul_pd(d, d2_hi));
        const __m256d val =
            _mm256_blendv_pd(_mm256_add_pd(t1, t2), v_val_end1, m_end);
        _mm256_storeu_pd(r_pl1 + i, _mm256_mul_pd(val, vrho));
      }
    }
  }
#endif
  vdw_spline_theta_b8_k2_scalar(i, n_plane, nqs, ch0, q_mesh, d2y_ch0, d2y_ch1,
                                tab, q0, rho, bin8, r_pl0, r_pl1);
}

/*******************************************************************************
 * \brief Backward potential and gradient-prefactor accumulation of one plane
 *        for K=2 channels (ch0, ch0 + 1), int8 bins with vacuum sentinel.
 *        Sequential ch0 then ch1 accumulation: bit-exact vs two 1-ch calls.
 ******************************************************************************/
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
  {
    const int ch1 = ch0 + 1;
    const int max_lo0 = nqs - 2;
    const int is_last_ch1 = (ch1 == nqs - 1);
    const int in_regs = (nqs <= 24);
    vdw_tab24 t_q, t_inv, t_dq_6, t_dq2_6;
    if (in_regs) {
      t_q = vdw_tab24_load(q_mesh, 1, nqs);
      t_inv = vdw_tab24_load(tab + 0, VDW_TAB_W, nqs - 1);
      t_dq_6 = vdw_tab24_load(tab + 1, VDW_TAB_W, nqs - 1);
      t_dq2_6 = vdw_tab24_load(tab + 2, VDW_TAB_W, nqs - 1);
    } else {
      const vdw_tab24 z = {_mm512_setzero_pd(), _mm512_setzero_pd(),
                           _mm512_setzero_pd()};
      t_q = t_inv = t_dq_6 = t_dq2_6 = z;
    }
    double d2_buf0[24], d2_buf1[24];
    vdw_d2_buf24_init(d2_buf0, in_regs, nqs, d2y_ch0);
    vdw_d2_buf24_init(d2_buf1, in_regs, nqs, d2y_ch1);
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
      __m512d q_lo, q_hi, inv, dq_6v, c26;
      __mmask8 m_lo16 = 0, m_hi16 = 0;
      int idx[8];
      if (in_regs) {
        m_lo16 = _mm512_cmpge_epi64_mask(lo0, v_16);
        m_hi16 = _mm512_cmpge_epi64_mask(hi0, v_16);
        q_lo = vdw_tab24_get(&t_q, lo0, m_lo16);
        q_hi = vdw_tab24_get(&t_q, hi0, m_hi16);
        inv = vdw_tab24_get(&t_inv, lo0, m_lo16);
        dq_6v = vdw_tab24_get(&t_dq_6, lo0, m_lo16);
        c26 = vdw_tab24_get(&t_dq2_6, lo0, m_lo16);
      } else {
        _mm256_storeu_si256((__m256i *)idx, _mm512_cvtepi64_epi32(lo0));
        vdw_pairs8(q_mesh, idx, &q_lo, &q_hi);
        vdw_rows8(tab, idx, &inv, &dq_6v, &c26);
      }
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
      vdw_lookup8_d2_only(in_regs, d2_buf0, d2y_ch0, lo0, hi0, m_lo16, m_hi16,
                          idx, &d2_lo, &d2_hi);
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

      vdw_lookup8_d2_only(in_regs, d2_buf1, d2y_ch1, lo0, hi0, m_lo16, m_hi16,
                          idx, &d2_lo, &d2_hi);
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
#if defined(VDW_B8_AVX2)
  {
    const int ch1 = ch0 + 1;
    const int max_lo0 = nqs - 2;
    const int is_last_ch1 = (ch1 == nqs - 1);
    const __m128i v_one_i = _mm_set1_epi32(1);
    const __m128i v_max_lo0_i = _mm_set1_epi32(max_lo0);
    const __m128i v_ch0_i = _mm_set1_epi32(ch0);
    const __m128i v_ch1_i = _mm_set1_epi32(ch1);
    const __m256d v_zero_d = _mm256_setzero_pd();
    const __m256d v_one_d = _mm256_set1_pd(1.0);
    const __m256d v_three = _mm256_set1_pd(3.0);
    const __m256d v_x_end = _mm256_set1_pd(q_mesh[nqs - 1]);
    for (; i <= n_plane - 4; i += 4) {
      __m128i m_sent_i;
      const __m128i lo0 = vdw_bin8_load4(bin8 + i, v_max_lo0_i, &m_sent_i);
      if (_mm_movemask_ps(_mm_castsi128_ps(m_sent_i)) == 0xF) {
        if (is_last_ch1) {
          _mm256_storeu_pd(potential + i,
                           _mm256_add_pd(_mm256_loadu_pd(potential + i),
                                         _mm256_loadu_pd(u_pl1 + i)));
        }
        continue;
      }
      const __m256d m_sent =
          _mm256_castsi256_pd(_mm256_cvtepi32_epi64(m_sent_i));
      const __m256d vq0 = _mm256_loadu_pd(q0 + i);
      const __m256d vdr = _mm256_loadu_pd(dq0_drho + i);
      const __m256d vdg = _mm256_loadu_pd(dq0_dgradrho + i);
      const __m256d m_qend = _mm256_cmp_pd(vq0, v_x_end, _CMP_EQ_OQ);
      const __m256d m_loend = _mm256_castsi256_pd(
          _mm256_cvtepi32_epi64(_mm_cmpeq_epi32(lo0, v_max_lo0_i)));
      const __m256d m_skip = _mm256_or_pd(
          m_sent, _mm256_and_pd(
                      _mm256_and_pd(m_qend, m_loend),
                      _mm256_and_pd(_mm256_cmp_pd(vdr, v_zero_d, _CMP_EQ_OQ),
                                    _mm256_cmp_pd(vdg, v_zero_d, _CMP_EQ_OQ))));
      if (_mm256_movemask_pd(m_skip) == 0xF) {
        if (is_last_ch1) {
          _mm256_storeu_pd(potential + i,
                           _mm256_add_pd(_mm256_loadu_pd(potential + i),
                                         _mm256_loadu_pd(u_pl1 + i)));
        }
        continue;
      }
      int idx[4];
      _mm_storeu_si128((__m128i *)idx, lo0);
      __m256d q_lo, q_hi, inv, dq_6v, c26;
      vdw_pairs4(q_mesh, idx, &q_lo, &q_hi);
      vdw_rows4(tab, idx, &inv, &dq_6v, &c26);
      const __m128i hi0 = _mm_add_epi32(lo0, v_one_i);
      const __m256d a = _mm256_blendv_pd(
          _mm256_mul_pd(_mm256_sub_pd(q_hi, vq0), inv), v_one_d,
          _mm256_cmp_pd(vq0, q_lo, _CMP_EQ_OQ));
      const __m256d b = _mm256_blendv_pd(
          _mm256_mul_pd(_mm256_sub_pd(vq0, q_lo), inv), v_one_d,
          _mm256_cmp_pd(vq0, q_hi, _CMP_EQ_OQ));
      const __m256d a2 = _mm256_mul_pd(a, a);
      const __m256d b2 = _mm256_mul_pd(b, b);
      const __m256d c =
          _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(a2, a), a), c26);
      const __m256d d =
          _mm256_mul_pd(_mm256_sub_pd(_mm256_mul_pd(b2, b), b), c26);
      const __m256d e = _mm256_mul_pd(
          _mm256_sub_pd(_mm256_mul_pd(v_three, a2), v_one_d), dq_6v);
      const __m256d f = _mm256_mul_pd(
          _mm256_sub_pd(_mm256_mul_pd(v_three, b2), v_one_d), dq_6v);
      const __m256d m_hpot =
          _mm256_andnot_pd(m_sent, _mm256_cmp_pd(vq0, v_x_end, _CMP_NEQ_UQ));
      const int hpot_any = (_mm256_movemask_pd(m_hpot) != 0);
      __m256d vpot = _mm256_loadu_pd(potential + i);
      __m256d vhpot = hpot_any ? _mm256_loadu_pd(hpot + i) : v_zero_d;

      __m256d d2_lo, d2_hi;
      vdw_pairs4(d2y_ch0, idx, &d2_lo, &d2_hi);
      {
        const __m256d vu0 = _mm256_loadu_pd(u_pl0 + i);
        const __m256d y_lo =
            _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                              _mm_cmpeq_epi32(lo0, v_ch0_i))),
                          v_one_d);
        const __m256d y_hi =
            _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                              _mm_cmpeq_epi32(hi0, v_ch0_i))),
                          v_one_d);
        const __m256d dP_dq0 = _mm256_add_pd(
            _mm256_sub_pd(_mm256_mul_pd(_mm256_sub_pd(y_hi, y_lo), inv),
                          _mm256_mul_pd(e, d2_lo)),
            _mm256_mul_pd(f, d2_hi));
        const __m256d P =
            _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a, y_lo),
                                                      _mm256_mul_pd(b, y_hi)),
                                        _mm256_mul_pd(c, d2_lo)),
                          _mm256_mul_pd(d, d2_hi));
        const __m256d pot_add =
            _mm256_mul_pd(vu0, _mm256_add_pd(P, _mm256_mul_pd(dP_dq0, vdr)));
        vpot = _mm256_blendv_pd(_mm256_add_pd(vpot, pot_add), vpot, m_skip);
        if (hpot_any) {
          const __m256d pref0 =
              _mm256_mul_pd(_mm256_mul_pd(vu0, dP_dq0), vdg);
          vhpot = _mm256_blendv_pd(vhpot, _mm256_add_pd(vhpot, pref0), m_hpot);
        }
      }

      vdw_pairs4(d2y_ch1, idx, &d2_lo, &d2_hi);
      {
        const __m256d vu1 = _mm256_loadu_pd(u_pl1 + i);
        const __m256d y_lo =
            _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                              _mm_cmpeq_epi32(lo0, v_ch1_i))),
                          v_one_d);
        const __m256d y_hi =
            _mm256_and_pd(_mm256_castsi256_pd(_mm256_cvtepi32_epi64(
                              _mm_cmpeq_epi32(hi0, v_ch1_i))),
                          v_one_d);
        const __m256d dP_dq0 = _mm256_add_pd(
            _mm256_sub_pd(_mm256_mul_pd(_mm256_sub_pd(y_hi, y_lo), inv),
                          _mm256_mul_pd(e, d2_lo)),
            _mm256_mul_pd(f, d2_hi));
        const __m256d P =
            _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(a, y_lo),
                                                      _mm256_mul_pd(b, y_hi)),
                                        _mm256_mul_pd(c, d2_lo)),
                          _mm256_mul_pd(d, d2_hi));
        const __m256d pot_add =
            _mm256_mul_pd(vu1, _mm256_add_pd(P, _mm256_mul_pd(dP_dq0, vdr)));
        if (is_last_ch1) {
          const __m256d upd = _mm256_blendv_pd(pot_add, vu1, m_skip);
          _mm256_storeu_pd(potential + i, _mm256_add_pd(vpot, upd));
        } else {
          _mm256_storeu_pd(
              potential + i,
              _mm256_blendv_pd(_mm256_add_pd(vpot, pot_add), vpot, m_skip));
        }
        if (hpot_any) {
          const __m256d pref1 =
              _mm256_mul_pd(_mm256_mul_pd(vu1, dP_dq0), vdg);
          _mm256_storeu_pd(
              hpot + i,
              _mm256_blendv_pd(vhpot, _mm256_add_pd(vhpot, pref1), m_hpot));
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
 * \brief Vectorized get_q0_on_grid_vdw kernel (Dion eqs. 11-12, Soler eq. 5)
 *        for DRSLL and LMKLL non-local vdW-DF functionals.
 *
 *        Replaces 2x pow(..., 1/3) with 1x cbrt(rho) + exact r_s identity,
 *        reuses log(1 + 1/LDA_2) and exp(-exponent), eliminates all runtime
 *        divisions in the m_cut = 12 saturation polynomial, and skips all-
 *        vacuum vector chunks (rho < epsr) without loading gradients.
 ******************************************************************************/

#define VDW_PI 3.14159265358979323846264338
#define VDW_C_KF 3.09366772628013598e+00   // (3*pi^2)^(1/3)
#define VDW_C_RS 6.20350490899399976e-01   // (3/(4*pi))^(1/3)
#define VDW_CBRT2 1.25992104989487319e+00     // hi(2^(1/3))
#define VDW_CBRT2_LO (-2.58993337530050692e-17) // lo(2^(1/3))
#define VDW_CBRT4 1.58740105196819958e+00     // hi(4^(1/3))
#define VDW_CBRT4_LO (-1.08690081941978230e-16) // lo(4^(1/3))
#define VDW_INV_LN2 1.44269504088896339e+00
#define VDW_LN2_HI 6.93147180485539138e-01 // bottom 20 mantissa bits zero
#define VDW_LN2_LO 7.44061711001239685e-11
#define VDW_LDA_A 0.031091
#define VDW_LDA_A1 0.2137
#define VDW_LDA_B1 7.5957
#define VDW_LDA_B2 3.5876
#define VDW_LDA_B3 1.6382
#define VDW_LDA_B4 0.49294

// Degree-5 Chebyshev approximation of m^(1/3) on [1, 2]; max rel err < 1.8e-6,
// refined by one Dekker-compensated residual Halley iteration on m in [1, 2)
// and hi+lo 2^(r/3) scaling (measured max <= 1 ULP vs true x^(1/3) and <= 3 ULP
// vs glibc cbrt across 1,048,576 random normal doubles on AVX-512 and AVX2).
#define VDW_CBRT_P0 4.75146936240594231e-01
#define VDW_CBRT_P1 8.31743144241996801e-01
#define VDW_CBRT_P2 (-4.60297726761411674e-01)
#define VDW_CBRT_P3 1.96654797007998539e-01
#define VDW_CBRT_P4 (-4.83183206797737838e-02)
#define VDW_CBRT_P5 5.07295332502621932e-03

// Degree-6 Chebyshev approximation of (log((1+s)/(1-s))/(2*s) - 1)/w on
// w = s^2 in [0, (3 - 2*sqrt(2))^2]; max error <= 2 ULP on [sqrt(0.5), sqrt(2)].
#define VDW_LOG_P0 3.33333333333333259e-01
#define VDW_LOG_P1 1.99999999999551148e-01
#define VDW_LOG_P2 1.42857143127516462e-01
#define VDW_LOG_P3 1.11111055182857757e-01
#define VDW_LOG_P4 9.09145090015862356e-02
#define VDW_LOG_P5 7.66560092188171838e-02
#define VDW_LOG_P6 7.31176284758713740e-02

// Degree-13 Taylor polynomial of exp(r) on [-ln(2)/2, ln(2)/2]; max error <= 1 ULP.
#define VDW_EXP_C2 (1.0 / 2.0)
#define VDW_EXP_C3 (1.0 / 6.0)
#define VDW_EXP_C4 (1.0 / 24.0)
#define VDW_EXP_C5 (1.0 / 120.0)
#define VDW_EXP_C6 (1.0 / 720.0)
#define VDW_EXP_C7 (1.0 / 5040.0)
#define VDW_EXP_C8 (1.0 / 40320.0)
#define VDW_EXP_C9 (1.0 / 362880.0)
#define VDW_EXP_C10 (1.0 / 3628800.0)
#define VDW_EXP_C11 (1.0 / 39916800.0)
#define VDW_EXP_C12 (1.0 / 479001600.0)
#define VDW_EXP_C13 (1.0 / 6227020800.0)

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#if defined(__GNUC__)
__attribute__((noinline, cold))
#endif
static void vdw_math_fixup(const double *xin, double *rout,
                           const unsigned mask, const int nlane,
                           double (*fn)(double)) {
  for (int l = 0; l < nlane; l++) {
    if ((mask >> l) & 1U) {
      rout[l] = fn(xin[l]);
    }
  }
}
#endif

#if defined(__AVX512F__)

static inline __m512d vdw_cbrt_avx512(const __m512d x) {
  const __m512i bits = _mm512_castpd_si512(x);
  const __m512i eu = _mm512_srli_epi64(bits, 52);
  const __mmask8 m_ok =
      _mm512_cmpgt_epi64_mask(eu, _mm512_setzero_si512()) &
      _mm512_cmpgt_epi64_mask(_mm512_set1_epi64(2047), eu);
  const __mmask8 m_spec = (__mmask8)(~m_ok);

  // Mantissa m in [1, 2)
  const __m512i m_bits = _mm512_or_si512(
      _mm512_and_si512(bits, _mm512_set1_epi64(0x000FFFFFFFFFFFFFLL)),
      _mm512_set1_epi64(0x3FF0000000000000LL));
  const __m512d m = _mm512_castsi512_pd(m_bits);

  // Initial degree-5 polynomial on [1, 2)
  const __m512d m2 = _mm512_mul_pd(m, m);
  const __m512d m4 = _mm512_mul_pd(m2, m2);
  const __m512d p01 = _mm512_fmadd_pd(_mm512_set1_pd(VDW_CBRT_P1), m,
                                      _mm512_set1_pd(VDW_CBRT_P0));
  const __m512d p23 = _mm512_fmadd_pd(_mm512_set1_pd(VDW_CBRT_P3), m,
                                      _mm512_set1_pd(VDW_CBRT_P2));
  const __m512d p45 = _mm512_fmadd_pd(_mm512_set1_pd(VDW_CBRT_P5), m,
                                      _mm512_set1_pd(VDW_CBRT_P4));
  __m512d y = _mm512_fmadd_pd(m4, p45, _mm512_fmadd_pd(m2, p23, p01));

  // One Dekker-compensated residual Halley iteration on m in [1, 2):
  // corr = y * (y^3 - m) / (2*y^3 + m) with exact y^2 = y2 + y2_lo.
  const __m512d y2 = _mm512_mul_pd(y, y);
  const __m512d y2_lo = _mm512_fmsub_pd(y, y, y2);
  const __m512d y3 = _mm512_mul_pd(y2, y);
  const __m512d res_m = _mm512_fmadd_pd(y, y2_lo, _mm512_fmsub_pd(y2, y, m));
  const __m512d den = _mm512_fmadd_pd(_mm512_set1_pd(2.0), y3, m);
  const __m512d corr = _mm512_mul_pd(y, _mm512_div_pd(res_m, den));

  // Exact biased exponent division by 3 (1023 = 3 * 341): eu = 3*q + r
  const __m512i eu_safe = _mm512_mask_mov_epi64(_mm512_set1_epi64(1023), m_ok, eu);
  const __m512i q = _mm512_srli_epi64(
      _mm512_mullo_epi32(eu_safe, _mm512_set1_epi64(21846)), 16);
  const __m512i q3 = _mm512_add_epi64(_mm512_slli_epi64(q, 1), q);
  const __m512i r = _mm512_sub_epi64(eu_safe, q3);
  const __m512d scale_r = _mm512_permutexvar_pd(
      r, _mm512_setr_pd(1.0, VDW_CBRT2, VDW_CBRT4, 1.0, 1.0, 1.0, 1.0, 1.0));
  const __m512d scale_r_lo = _mm512_permutexvar_pd(
      r, _mm512_setr_pd(0.0, VDW_CBRT2_LO, VDW_CBRT4_LO, 0.0, 0.0, 0.0, 0.0, 0.0));
  const __m512d pow2q = _mm512_castsi512_pd(
      _mm512_slli_epi64(_mm512_add_epi64(q, _mm512_set1_epi64(682)), 52));
  const __m512d p_hi = _mm512_mul_pd(y, scale_r);
  const __m512d p_lo = _mm512_fmsub_pd(y, scale_r, p_hi);
  const __m512d scaled = _mm512_add_pd(
      p_hi, _mm512_fmadd_pd(y, scale_r_lo, _mm512_fnmadd_pd(corr, scale_r, p_lo)));
  __m512d res = _mm512_mul_pd(scaled, pow2q);

  if (__builtin_expect(m_spec != 0, 0)) {
    double xin[8], rout[8];
    _mm512_storeu_pd(xin, x);
    _mm512_storeu_pd(rout, res);
    vdw_math_fixup(xin, rout, (unsigned)m_spec, 8, cbrt);
    res = _mm512_loadu_pd(rout);
  }
  return res;
}

static inline __m512d vdw_log_avx512(const __m512d u) {
  const __m512i bits = _mm512_castpd_si512(u);
  const __m512i eu = _mm512_srli_epi64(bits, 52);
  const __mmask8 m_ok =
      _mm512_cmpgt_epi64_mask(eu, _mm512_setzero_si512()) &
      _mm512_cmpgt_epi64_mask(_mm512_set1_epi64(2047), eu);
  const __mmask8 m_spec = (__mmask8)(~m_ok);

  // Branchless range reduction to m in [sqrt(0.5), sqrt(2)]
  const __m512i adj =
      _mm512_add_epi64(bits, _mm512_set1_epi64(0x00095F619980C433LL));
  const __m512i e_adj = _mm512_srli_epi64(adj, 52);
  const __m512d e_d = _mm512_sub_pd(
      _mm512_castsi512_pd(
          _mm512_or_si512(e_adj, _mm512_set1_epi64(0x4330000000000000LL))),
      _mm512_set1_pd(4503599627371519.0)); // 2^52 + 1023
  const __m512d m = _mm512_castsi512_pd(_mm512_add_epi64(
      _mm512_and_si512(adj, _mm512_set1_epi64(0x000FFFFFFFFFFFFFLL)),
      _mm512_set1_epi64(0x3FE6A09E667F3BCDLL)));

  const __m512d one = _mm512_set1_pd(1.0);
  const __m512d s = _mm512_div_pd(_mm512_sub_pd(m, one), _mm512_add_pd(m, one));
  const __m512d w = _mm512_mul_pd(s, s);
  const __m512d w2 = _mm512_mul_pd(w, w);
  const __m512d w4 = _mm512_mul_pd(w2, w2);

  const __m512d q01 = _mm512_fmadd_pd(_mm512_set1_pd(VDW_LOG_P1), w,
                                      _mm512_set1_pd(VDW_LOG_P0));
  const __m512d q23 = _mm512_fmadd_pd(_mm512_set1_pd(VDW_LOG_P3), w,
                                      _mm512_set1_pd(VDW_LOG_P2));
  const __m512d q45 = _mm512_fmadd_pd(_mm512_set1_pd(VDW_LOG_P5), w,
                                      _mm512_set1_pd(VDW_LOG_P4));
  const __m512d q456 =
      _mm512_fmadd_pd(_mm512_set1_pd(VDW_LOG_P6), w2, q45);
  const __m512d poly =
      _mm512_fmadd_pd(w4, q456, _mm512_fmadd_pd(w2, q23, q01));

  const __m512d s2 = _mm512_add_pd(s, s);
  const __m512d lo = _mm512_fmadd_pd(
      e_d, _mm512_set1_pd(VDW_LN2_LO),
      _mm512_fmadd_pd(_mm512_mul_pd(s2, w), poly, s2));
  __m512d res = _mm512_fmadd_pd(e_d, _mm512_set1_pd(VDW_LN2_HI), lo);

  if (__builtin_expect(m_spec != 0, 0)) {
    double uin[8], rout[8];
    _mm512_storeu_pd(uin, u);
    _mm512_storeu_pd(rout, res);
    vdw_math_fixup(uin, rout, (unsigned)m_spec, 8, log);
    res = _mm512_loadu_pd(rout);
  }
  return res;
}

static inline __m512d vdw_exp_avx512(const __m512d x) {
  const __mmask8 m_under =
      _mm512_cmp_pd_mask(x, _mm512_set1_pd(-746.0), _CMP_LE_OQ);
  const __mmask8 m_norm =
      _mm512_cmp_pd_mask(x, _mm512_set1_pd(-708.0), _CMP_GE_OQ) &
      _mm512_cmp_pd_mask(x, _mm512_set1_pd(708.0), _CMP_LE_OQ);
  const __mmask8 m_spec = (__mmask8)(~(m_under | m_norm));

  // Zero out non-normal lanes so rounding/cvtpd_epi32 never sees out-of-range x
  const __m512d xc = _mm512_maskz_mov_pd(m_norm, x);
  const __m512d k = _mm512_roundscale_pd(
      _mm512_mul_pd(xc, _mm512_set1_pd(VDW_INV_LN2)),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512d r = _mm512_fnmadd_pd(k, _mm512_set1_pd(VDW_LN2_HI), xc);
  r = _mm512_fnmadd_pd(k, _mm512_set1_pd(VDW_LN2_LO), r);

  const __m512d r2 = _mm512_mul_pd(r, r);
  const __m512d r4 = _mm512_mul_pd(r2, r2);
  const __m512d r8 = _mm512_mul_pd(r4, r4);
  const __m512d p0 = _mm512_fmadd_pd(
      r2,
      _mm512_fmadd_pd(_mm512_set1_pd(VDW_EXP_C3), r, _mm512_set1_pd(VDW_EXP_C2)),
      r);
  const __m512d p1 = _mm512_fmadd_pd(
      r2,
      _mm512_fmadd_pd(_mm512_set1_pd(VDW_EXP_C7), r, _mm512_set1_pd(VDW_EXP_C6)),
      _mm512_fmadd_pd(_mm512_set1_pd(VDW_EXP_C5), r, _mm512_set1_pd(VDW_EXP_C4)));
  const __m512d p2 = _mm512_fmadd_pd(
      r2,
      _mm512_fmadd_pd(_mm512_set1_pd(VDW_EXP_C11), r, _mm512_set1_pd(VDW_EXP_C10)),
      _mm512_fmadd_pd(_mm512_set1_pd(VDW_EXP_C9), r, _mm512_set1_pd(VDW_EXP_C8)));
  const __m512d p3 = _mm512_fmadd_pd(_mm512_set1_pd(VDW_EXP_C13), r,
                                     _mm512_set1_pd(VDW_EXP_C12));
  const __m512d poly = _mm512_add_pd(
      _mm512_set1_pd(1.0),
      _mm512_fmadd_pd(r8, _mm512_fmadd_pd(r4, p3, p2),
                      _mm512_fmadd_pd(r4, p1, p0)));

  const __m512i ki = _mm512_cvtepi32_epi64(_mm512_cvtpd_epi32(k));
  const __m512d pow2k = _mm512_castsi512_pd(
      _mm512_slli_epi64(_mm512_add_epi64(ki, _mm512_set1_epi64(1023)), 52));
  __m512d res = _mm512_maskz_mov_pd((__mmask8)(~m_under),
                                    _mm512_mul_pd(poly, pow2k));

  if (__builtin_expect(m_spec != 0, 0)) {
    double xin[8], rout[8];
    _mm512_storeu_pd(xin, x);
    _mm512_storeu_pd(rout, res);
    vdw_math_fixup(xin, rout, (unsigned)m_spec, 8, exp);
    res = _mm512_loadu_pd(rout);
  }
  return res;
}

#elif defined(__AVX2__) && defined(__FMA__)

static inline __m256d vdw_cbrt_avx2(const __m256d x) {
  const __m256i bits = _mm256_castpd_si256(x);
  const __m256i eu = _mm256_srli_epi64(bits, 52);
  const __m256i m_ok_i = _mm256_and_si256(
      _mm256_cmpgt_epi64(eu, _mm256_setzero_si256()),
      _mm256_cmpgt_epi64(_mm256_set1_epi64x(2047), eu));
  const int ok_bits = _mm256_movemask_pd(_mm256_castsi256_pd(m_ok_i));

  const __m256i m_bits = _mm256_or_si256(
      _mm256_and_si256(bits, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
      _mm256_set1_epi64x(0x3FF0000000000000LL));
  const __m256d m = _mm256_castsi256_pd(m_bits);

  const __m256d m2 = _mm256_mul_pd(m, m);
  const __m256d m4 = _mm256_mul_pd(m2, m2);
  const __m256d p01 = _mm256_fmadd_pd(_mm256_set1_pd(VDW_CBRT_P1), m,
                                      _mm256_set1_pd(VDW_CBRT_P0));
  const __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(VDW_CBRT_P3), m,
                                      _mm256_set1_pd(VDW_CBRT_P2));
  const __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(VDW_CBRT_P5), m,
                                      _mm256_set1_pd(VDW_CBRT_P4));
  __m256d y = _mm256_fmadd_pd(m4, p45, _mm256_fmadd_pd(m2, p23, p01));

  // One Dekker-compensated residual Halley iteration on m in [1, 2):
  // corr = y * (y^3 - m) / (2*y^3 + m) with exact y^2 = y2 + y2_lo.
  const __m256d y2 = _mm256_mul_pd(y, y);
  const __m256d y2_lo = _mm256_fmsub_pd(y, y, y2);
  const __m256d y3 = _mm256_mul_pd(y2, y);
  const __m256d res_m = _mm256_fmadd_pd(y, y2_lo, _mm256_fmsub_pd(y2, y, m));
  const __m256d den = _mm256_fmadd_pd(_mm256_set1_pd(2.0), y3, m);
  const __m256d corr = _mm256_mul_pd(y, _mm256_div_pd(res_m, den));

  const __m256i eu_safe = _mm256_or_si256(
      _mm256_and_si256(m_ok_i, eu),
      _mm256_andnot_si256(m_ok_i, _mm256_set1_epi64x(1023)));
  const __m256i q = _mm256_srli_epi64(
      _mm256_mullo_epi32(eu_safe, _mm256_set1_epi64x(21846)), 16);
  const __m256i q3 = _mm256_add_epi64(_mm256_slli_epi64(q, 1), q);
  const __m256i r = _mm256_sub_epi64(eu_safe, q3);
  const __m256d m_r1 =
      _mm256_castsi256_pd(_mm256_cmpeq_epi64(r, _mm256_set1_epi64x(1)));
  const __m256d m_r2 =
      _mm256_castsi256_pd(_mm256_cmpeq_epi64(r, _mm256_set1_epi64x(2)));
  __m256d scale_r =
      _mm256_blendv_pd(_mm256_set1_pd(1.0), _mm256_set1_pd(VDW_CBRT2), m_r1);
  scale_r = _mm256_blendv_pd(scale_r, _mm256_set1_pd(VDW_CBRT4), m_r2);
  __m256d scale_r_lo =
      _mm256_blendv_pd(_mm256_setzero_pd(), _mm256_set1_pd(VDW_CBRT2_LO), m_r1);
  scale_r_lo = _mm256_blendv_pd(scale_r_lo, _mm256_set1_pd(VDW_CBRT4_LO), m_r2);
  const __m256d pow2q = _mm256_castsi256_pd(
      _mm256_slli_epi64(_mm256_add_epi64(q, _mm256_set1_epi64x(682)), 52));
  const __m256d p_hi = _mm256_mul_pd(y, scale_r);
  const __m256d p_lo = _mm256_fmsub_pd(y, scale_r, p_hi);
  const __m256d scaled = _mm256_add_pd(
      p_hi, _mm256_fmadd_pd(y, scale_r_lo, _mm256_fnmadd_pd(corr, scale_r, p_lo)));
  __m256d res = _mm256_mul_pd(scaled, pow2q);

  if (__builtin_expect(ok_bits != 0xF, 0)) {
    double xin[4], rout[4];
    _mm256_storeu_pd(xin, x);
    _mm256_storeu_pd(rout, res);
    vdw_math_fixup(xin, rout, (unsigned)(~ok_bits & 0xF), 4, cbrt);
    res = _mm256_loadu_pd(rout);
  }
  return res;
}

static inline __m256d vdw_log_avx2(const __m256d u) {
  const __m256i bits = _mm256_castpd_si256(u);
  const __m256i eu = _mm256_srli_epi64(bits, 52);
  const __m256i m_ok_i = _mm256_and_si256(
      _mm256_cmpgt_epi64(eu, _mm256_setzero_si256()),
      _mm256_cmpgt_epi64(_mm256_set1_epi64x(2047), eu));
  const int ok_bits = _mm256_movemask_pd(_mm256_castsi256_pd(m_ok_i));

  const __m256i adj =
      _mm256_add_epi64(bits, _mm256_set1_epi64x(0x00095F619980C433LL));
  const __m256i e_adj = _mm256_srli_epi64(adj, 52);
  const __m256d e_d = _mm256_sub_pd(
      _mm256_castsi256_pd(
          _mm256_or_si256(e_adj, _mm256_set1_epi64x(0x4330000000000000LL))),
      _mm256_set1_pd(4503599627371519.0));
  const __m256d m = _mm256_castsi256_pd(_mm256_add_epi64(
      _mm256_and_si256(adj, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
      _mm256_set1_epi64x(0x3FE6A09E667F3BCDLL)));

  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
  const __m256d w = _mm256_mul_pd(s, s);
  const __m256d w2 = _mm256_mul_pd(w, w);
  const __m256d w4 = _mm256_mul_pd(w2, w2);

  const __m256d q01 = _mm256_fmadd_pd(_mm256_set1_pd(VDW_LOG_P1), w,
                                      _mm256_set1_pd(VDW_LOG_P0));
  const __m256d q23 = _mm256_fmadd_pd(_mm256_set1_pd(VDW_LOG_P3), w,
                                      _mm256_set1_pd(VDW_LOG_P2));
  const __m256d q45 = _mm256_fmadd_pd(_mm256_set1_pd(VDW_LOG_P5), w,
                                      _mm256_set1_pd(VDW_LOG_P4));
  const __m256d q456 =
      _mm256_fmadd_pd(_mm256_set1_pd(VDW_LOG_P6), w2, q45);
  const __m256d poly =
      _mm256_fmadd_pd(w4, q456, _mm256_fmadd_pd(w2, q23, q01));

  const __m256d s2 = _mm256_add_pd(s, s);
  const __m256d lo = _mm256_fmadd_pd(
      e_d, _mm256_set1_pd(VDW_LN2_LO),
      _mm256_fmadd_pd(_mm256_mul_pd(s2, w), poly, s2));
  __m256d res = _mm256_fmadd_pd(e_d, _mm256_set1_pd(VDW_LN2_HI), lo);

  if (__builtin_expect(ok_bits != 0xF, 0)) {
    double uin[4], rout[4];
    _mm256_storeu_pd(uin, u);
    _mm256_storeu_pd(rout, res);
    vdw_math_fixup(uin, rout, (unsigned)(~ok_bits & 0xF), 4, log);
    res = _mm256_loadu_pd(rout);
  }
  return res;
}

static inline __m256d vdw_exp_avx2(const __m256d x) {
  const __m256d m_under =
      _mm256_cmp_pd(x, _mm256_set1_pd(-746.0), _CMP_LE_OQ);
  const __m256d m_norm = _mm256_and_pd(
      _mm256_cmp_pd(x, _mm256_set1_pd(-708.0), _CMP_GE_OQ),
      _mm256_cmp_pd(x, _mm256_set1_pd(708.0), _CMP_LE_OQ));
  const int ok_bits = _mm256_movemask_pd(_mm256_or_pd(m_under, m_norm));

  const __m256d xc = _mm256_and_pd(x, m_norm);
  const __m256d k = _mm256_round_pd(
      _mm256_mul_pd(xc, _mm256_set1_pd(VDW_INV_LN2)),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256d r = _mm256_fnmadd_pd(k, _mm256_set1_pd(VDW_LN2_HI), xc);
  r = _mm256_fnmadd_pd(k, _mm256_set1_pd(VDW_LN2_LO), r);

  const __m256d r2 = _mm256_mul_pd(r, r);
  const __m256d r4 = _mm256_mul_pd(r2, r2);
  const __m256d r8 = _mm256_mul_pd(r4, r4);
  const __m256d p0 = _mm256_fmadd_pd(
      r2,
      _mm256_fmadd_pd(_mm256_set1_pd(VDW_EXP_C3), r, _mm256_set1_pd(VDW_EXP_C2)),
      r);
  const __m256d p1 = _mm256_fmadd_pd(
      r2,
      _mm256_fmadd_pd(_mm256_set1_pd(VDW_EXP_C7), r, _mm256_set1_pd(VDW_EXP_C6)),
      _mm256_fmadd_pd(_mm256_set1_pd(VDW_EXP_C5), r, _mm256_set1_pd(VDW_EXP_C4)));
  const __m256d p2 = _mm256_fmadd_pd(
      r2,
      _mm256_fmadd_pd(_mm256_set1_pd(VDW_EXP_C11), r, _mm256_set1_pd(VDW_EXP_C10)),
      _mm256_fmadd_pd(_mm256_set1_pd(VDW_EXP_C9), r, _mm256_set1_pd(VDW_EXP_C8)));
  const __m256d p3 = _mm256_fmadd_pd(_mm256_set1_pd(VDW_EXP_C13), r,
                                     _mm256_set1_pd(VDW_EXP_C12));
  const __m256d poly = _mm256_add_pd(
      _mm256_set1_pd(1.0),
      _mm256_fmadd_pd(r8, _mm256_fmadd_pd(r4, p3, p2),
                      _mm256_fmadd_pd(r4, p1, p0)));

  const __m256i ki = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k));
  const __m256d pow2k = _mm256_castsi256_pd(
      _mm256_slli_epi64(_mm256_add_epi64(ki, _mm256_set1_epi64x(1023)), 52));
  __m256d res = _mm256_andnot_pd(m_under, _mm256_mul_pd(poly, pow2k));

  if (__builtin_expect(ok_bits != 0xF, 0)) {
    double xin[4], rout[4];
    _mm256_storeu_pd(xin, x);
    _mm256_storeu_pd(rout, res);
    vdw_math_fixup(xin, rout, (unsigned)(~ok_bits & 0xF), 4, exp);
    res = _mm256_loadu_pd(rout);
  }
  return res;
}

#endif

// Exact original Fortran sequence for rare boundary/extreme lanes:
// - saturation boundary exponent in [35, 40] (around 54*ln(2) ~ 37.43 where
//   1 - exp(-exponent) transitions to 1.0 and controls q0 /= q_cut for hpot),
// - |q / q_cut| >= 1e24 or non-finite (where factored (1+a)(1+a^2)(1+a^4+a^8)
//   could overflow earlier than the Fortran summation loop).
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

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#if defined(__GNUC__)
__attribute__((noinline, cold))
#endif
static void vdw_get_q0_vdw_exact_lanes(
    const unsigned mask, const int nlane, const double q_cut,
    const double q_min, const double Z_ab, const double epsr,
    const double *total_rho, const double *gx, const double *gy,
    const double *gz, double *q0, double *dq0_drho, double *dq0_dgradrho) {
  for (int l = 0; l < nlane; l++) {
    if ((mask >> l) & 1U) {
      vdw_get_q0_vdw_exact_point(total_rho[l], gx[l], gy[l], gz[l], q_cut,
                                 q_min, Z_ab, epsr, q0 + l, dq0_drho + l,
                                 dq0_dgradrho + l);
    }
  }
}
#endif

static inline void vdw_get_q0_vdw_scalar(
    int i, const int n, const double q_cut, const double q_min,
    const double Z_ab, const double epsr, const double *restrict total_rho,
    const double *restrict gx, const double *restrict gy,
    const double *restrict gz, double *restrict q0, double *restrict dq0_drho,
    double *restrict dq0_dgradrho) {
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

  for (; i < n; i++) {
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
  int i = 0;

#if defined(__AVX512F__)
  {
    const __m512d v_zero = _mm512_setzero_pd();
    const __m512d v_one = _mm512_set1_pd(1.0);
    const __m512d v_two = _mm512_set1_pd(2.0);
    const __m512d v_36 = _mm512_set1_pd(36.0);
    const __m512d v_epsr = _mm512_set1_pd(epsr);
    const __m512d v_qcut = _mm512_set1_pd(q_cut);
    const __m512d v_qmin = _mm512_set1_pd(q_min);
    const __m512d v_inv_qcut = _mm512_set1_pd(1.0 / q_cut);
    const __m512d v_neg_zab = _mm512_set1_pd(-Z_ab);
    const __m512d v_c_kf = _mm512_set1_pd(VDW_C_KF);
    const __m512d v_c_rs = _mm512_set1_pd(VDW_C_RS);
    const __m512d v_c_lda1 = _mm512_set1_pd((8.0 * VDW_PI / 3.0) * VDW_LDA_A);
    const __m512d v_a1 = _mm512_set1_pd(VDW_LDA_A1);
    const __m512d v_c_2a = _mm512_set1_pd(2.0 * VDW_LDA_A);
    const __m512d v_b1 = _mm512_set1_pd(VDW_LDA_B1);
    const __m512d v_b2 = _mm512_set1_pd(VDW_LDA_B2);
    const __m512d v_b3 = _mm512_set1_pd(VDW_LDA_B3);
    const __m512d v_b4 = _mm512_set1_pd(VDW_LDA_B4);
    const __m512d v_b1_6 = _mm512_set1_pd(VDW_LDA_B1 / 6.0);
    const __m512d v_b2_3 = _mm512_set1_pd(VDW_LDA_B2 / 3.0);
    const __m512d v_b3_2 = _mm512_set1_pd(VDW_LDA_B3 / 2.0);
    const __m512d v_2b4_3 = _mm512_set1_pd((2.0 * VDW_LDA_B4) / 3.0);
    const __m512d v_c_dlda1 =
        _mm512_set1_pd((8.0 * VDW_PI / 9.0) * VDW_LDA_A * VDW_LDA_A1);
    const __m512d v_inv3 = _mm512_set1_pd(1.0 / 3.0);
    const __m512d v_7_3 = _mm512_set1_pd(7.0 / 3.0);
    const __m512d v_inv2 = _mm512_set1_pd(1.0 / 2.0);
    const __m512d v_inv4 = _mm512_set1_pd(1.0 / 4.0);
    const __m512d v_inv5 = _mm512_set1_pd(1.0 / 5.0);
    const __m512d v_inv6 = _mm512_set1_pd(1.0 / 6.0);
    const __m512d v_inv7 = _mm512_set1_pd(1.0 / 7.0);
    const __m512d v_inv8 = _mm512_set1_pd(1.0 / 8.0);
    const __m512d v_inv9 = _mm512_set1_pd(1.0 / 9.0);
    const __m512d v_inv10 = _mm512_set1_pd(1.0 / 10.0);
    const __m512d v_inv11 = _mm512_set1_pd(1.0 / 11.0);
    const __m512d v_inv12 = _mm512_set1_pd(1.0 / 12.0);

    for (; i <= n - 8; i += 8) {
      const __m512d vrho = _mm512_loadu_pd(total_rho + i);
      const __mmask8 m_vac = _mm512_cmp_pd_mask(vrho, v_epsr, _CMP_LT_OQ);
      if (m_vac == (__mmask8)0xFF) {
        _mm512_storeu_pd(q0 + i, v_qcut);
        _mm512_storeu_pd(dq0_drho + i, v_zero);
        _mm512_storeu_pd(dq0_dgradrho + i, v_zero);
        continue;
      }
      const __mmask8 m_act = (__mmask8)(~m_vac);
      // Sanitize vacuum lanes before any math so negative/zero rho or Inf/NaN
      // gradients in masked-out lanes cannot trigger exceptions or poison output
      const __m512d rho_s = _mm512_mask_blend_pd(m_vac, vrho, v_one);
      const __m512d vgx = _mm512_maskz_loadu_pd(m_act, gx + i);
      const __m512d vgy = _mm512_maskz_loadu_pd(m_act, gy + i);
      const __m512d vgz = _mm512_maskz_loadu_pd(m_act, gz + i);

      const __m512d cbrt_rho = vdw_cbrt_avx512(rho_s);
      const __m512d kF = _mm512_mul_pd(v_c_kf, cbrt_rho);
      const __m512d r_s = _mm512_div_pd(v_c_rs, cbrt_rho);
      const __m512d sqrt_r_s = _mm512_sqrt_pd(r_s);
      const __m512d r_s_32 = _mm512_mul_pd(r_s, sqrt_r_s);
      const __m512d r_s2 = _mm512_mul_pd(r_s, r_s);

      const __m512d g2 = _mm512_fmadd_pd(
          vgx, vgx, _mm512_fmadd_pd(vgy, vgy, _mm512_mul_pd(vgz, vgz)));
      const __m512d rho2 = _mm512_mul_pd(rho_s, rho_s);
      const __m512d gpref =
          _mm512_div_pd(v_neg_zab, _mm512_mul_pd(_mm512_mul_pd(v_36, kF), rho2));
      const __m512d grad_corr = _mm512_mul_pd(gpref, g2);

      const __m512d lda1 =
          _mm512_mul_pd(v_c_lda1, _mm512_fmadd_pd(v_a1, r_s, v_one));
      const __m512d lda2 = _mm512_mul_pd(
          v_c_2a,
          _mm512_fmadd_pd(
              v_b4, r_s2,
              _mm512_fmadd_pd(
                  v_b3, r_s_32,
                  _mm512_fmadd_pd(v_b2, r_s, _mm512_mul_pd(v_b1, sqrt_r_s)))));
      const __m512d inv_lda2 = _mm512_div_pd(v_one, lda2);
      const __m512d log_term = vdw_log_avx512(_mm512_add_pd(v_one, inv_lda2));

      const __m512d q =
          _mm512_add_pd(kF, _mm512_fmadd_pd(lda1, log_term, grad_corr));
      const __m512d a = _mm512_mul_pd(q, v_inv_qcut);
      const __mmask8 m_a_ok =
          _mm512_cmp_pd_mask(a, _mm512_set1_pd(-1.0e24), _CMP_GT_OQ) &
          _mm512_cmp_pd_mask(a, _mm512_set1_pd(1.0e24), _CMP_LT_OQ);
      const __m512d a_safe = _mm512_maskz_mov_pd(m_a_ok, a);
      const __m512d a2 = _mm512_mul_pd(a_safe, a_safe);
      const __m512d a4 = _mm512_mul_pd(a2, a2);
      const __m512d a8 = _mm512_mul_pd(a4, a4);
      const __m512d p0 =
          _mm512_fmadd_pd(a2, _mm512_fmadd_pd(v_inv4, a_safe, v_inv3),
                          _mm512_fmadd_pd(v_inv2, a_safe, v_one));
      const __m512d p1 =
          _mm512_fmadd_pd(a2, _mm512_fmadd_pd(v_inv8, a_safe, v_inv7),
                          _mm512_fmadd_pd(v_inv6, a_safe, v_inv5));
      const __m512d p2 =
          _mm512_fmadd_pd(a2, _mm512_fmadd_pd(v_inv12, a_safe, v_inv11),
                          _mm512_fmadd_pd(v_inv10, a_safe, v_inv9));
      const __m512d exponent = _mm512_mul_pd(
          a_safe, _mm512_fmadd_pd(a8, p2, _mm512_fmadd_pd(a4, p1, p0)));
      const __m512d dq0_dq_poly = _mm512_mul_pd(
          _mm512_mul_pd(_mm512_add_pd(v_one, a_safe), _mm512_add_pd(v_one, a2)),
          _mm512_add_pd(_mm512_add_pd(v_one, a4), a8));

      const __m512d exp_neg = vdw_exp_avx512(_mm512_sub_pd(v_zero, exponent));
      __m512d vq0 = _mm512_mul_pd(v_qcut, _mm512_sub_pd(v_one, exp_neg));
      const __m512d dq0_dq = _mm512_mul_pd(dq0_dq_poly, exp_neg);
      vq0 = _mm512_mask_mov_pd(
          vq0, _mm512_cmp_pd_mask(vq0, v_qmin, _CMP_LT_OQ), v_qmin);

      const __m512d dlda2 = _mm512_mul_pd(
          v_c_2a,
          _mm512_fmadd_pd(
              v_2b4_3, r_s2,
              _mm512_fmadd_pd(
                  v_b3_2, r_s_32,
                  _mm512_fmadd_pd(v_b2_3, r_s,
                                  _mm512_mul_pd(v_b1_6, sqrt_r_s)))));
      const __m512d t4 = _mm512_div_pd(
          _mm512_mul_pd(_mm512_mul_pd(lda1, dlda2), inv_lda2),
          _mm512_add_pd(v_one, lda2));
      const __m512d dq_drho_rho = _mm512_add_pd(
          _mm512_fnmadd_pd(
              _mm512_mul_pd(v_c_dlda1, r_s), log_term,
              _mm512_fnmadd_pd(v_7_3, grad_corr, _mm512_mul_pd(kF, v_inv3))),
          t4);
      const __m512d vdr = _mm512_mul_pd(dq0_dq, dq_drho_rho);
      const __m512d vdg =
          _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(v_two, rho_s), gpref),
                        dq0_dq);

      _mm512_storeu_pd(q0 + i, _mm512_mask_blend_pd(m_vac, vq0, v_qcut));
      _mm512_storeu_pd(dq0_drho + i, _mm512_maskz_mov_pd(m_act, vdr));
      _mm512_storeu_pd(dq0_dgradrho + i, _mm512_maskz_mov_pd(m_act, vdg));

      const __mmask8 m_sat =
          _mm512_cmp_pd_mask(exponent, _mm512_set1_pd(35.0), _CMP_GE_OQ) &
          _mm512_cmp_pd_mask(exponent, _mm512_set1_pd(40.0), _CMP_LE_OQ);
      const __mmask8 m_edge = m_act & ((__mmask8)(~m_a_ok) | m_sat);
      if (__builtin_expect(m_edge != 0, 0)) {
        vdw_get_q0_vdw_exact_lanes((unsigned)m_edge, 8, q_cut, q_min, Z_ab,
                                   epsr, total_rho + i, gx + i, gy + i, gz + i,
                                   q0 + i, dq0_drho + i, dq0_dgradrho + i);
      }
    }
  }
#elif defined(__AVX2__) && defined(__FMA__)
  {
    const __m256d v_zero = _mm256_setzero_pd();
    const __m256d v_one = _mm256_set1_pd(1.0);
    const __m256d v_two = _mm256_set1_pd(2.0);
    const __m256d v_36 = _mm256_set1_pd(36.0);
    const __m256d v_epsr = _mm256_set1_pd(epsr);
    const __m256d v_qcut = _mm256_set1_pd(q_cut);
    const __m256d v_qmin = _mm256_set1_pd(q_min);
    const __m256d v_inv_qcut = _mm256_set1_pd(1.0 / q_cut);
    const __m256d v_neg_zab = _mm256_set1_pd(-Z_ab);
    const __m256d v_c_kf = _mm256_set1_pd(VDW_C_KF);
    const __m256d v_c_rs = _mm256_set1_pd(VDW_C_RS);
    const __m256d v_c_lda1 = _mm256_set1_pd((8.0 * VDW_PI / 3.0) * VDW_LDA_A);
    const __m256d v_a1 = _mm256_set1_pd(VDW_LDA_A1);
    const __m256d v_c_2a = _mm256_set1_pd(2.0 * VDW_LDA_A);
    const __m256d v_b1 = _mm256_set1_pd(VDW_LDA_B1);
    const __m256d v_b2 = _mm256_set1_pd(VDW_LDA_B2);
    const __m256d v_b3 = _mm256_set1_pd(VDW_LDA_B3);
    const __m256d v_b4 = _mm256_set1_pd(VDW_LDA_B4);
    const __m256d v_b1_6 = _mm256_set1_pd(VDW_LDA_B1 / 6.0);
    const __m256d v_b2_3 = _mm256_set1_pd(VDW_LDA_B2 / 3.0);
    const __m256d v_b3_2 = _mm256_set1_pd(VDW_LDA_B3 / 2.0);
    const __m256d v_2b4_3 = _mm256_set1_pd((2.0 * VDW_LDA_B4) / 3.0);
    const __m256d v_c_dlda1 =
        _mm256_set1_pd((8.0 * VDW_PI / 9.0) * VDW_LDA_A * VDW_LDA_A1);
    const __m256d v_inv3 = _mm256_set1_pd(1.0 / 3.0);
    const __m256d v_7_3 = _mm256_set1_pd(7.0 / 3.0);
    const __m256d v_inv2 = _mm256_set1_pd(1.0 / 2.0);
    const __m256d v_inv4 = _mm256_set1_pd(1.0 / 4.0);
    const __m256d v_inv5 = _mm256_set1_pd(1.0 / 5.0);
    const __m256d v_inv6 = _mm256_set1_pd(1.0 / 6.0);
    const __m256d v_inv7 = _mm256_set1_pd(1.0 / 7.0);
    const __m256d v_inv8 = _mm256_set1_pd(1.0 / 8.0);
    const __m256d v_inv9 = _mm256_set1_pd(1.0 / 9.0);
    const __m256d v_inv10 = _mm256_set1_pd(1.0 / 10.0);
    const __m256d v_inv11 = _mm256_set1_pd(1.0 / 11.0);
    const __m256d v_inv12 = _mm256_set1_pd(1.0 / 12.0);

    for (; i <= n - 4; i += 4) {
      const __m256d vrho = _mm256_loadu_pd(total_rho + i);
      const __m256d m_vac = _mm256_cmp_pd(vrho, v_epsr, _CMP_LT_OQ);
      if (_mm256_movemask_pd(m_vac) == 0xF) {
        _mm256_storeu_pd(q0 + i, v_qcut);
        _mm256_storeu_pd(dq0_drho + i, v_zero);
        _mm256_storeu_pd(dq0_dgradrho + i, v_zero);
        continue;
      }
      const __m256d rho_s = _mm256_blendv_pd(vrho, v_one, m_vac);
      const __m256d vgx = _mm256_andnot_pd(m_vac, _mm256_loadu_pd(gx + i));
      const __m256d vgy = _mm256_andnot_pd(m_vac, _mm256_loadu_pd(gy + i));
      const __m256d vgz = _mm256_andnot_pd(m_vac, _mm256_loadu_pd(gz + i));

      const __m256d cbrt_rho = vdw_cbrt_avx2(rho_s);
      const __m256d kF = _mm256_mul_pd(v_c_kf, cbrt_rho);
      const __m256d r_s = _mm256_div_pd(v_c_rs, cbrt_rho);
      const __m256d sqrt_r_s = _mm256_sqrt_pd(r_s);
      const __m256d r_s_32 = _mm256_mul_pd(r_s, sqrt_r_s);
      const __m256d r_s2 = _mm256_mul_pd(r_s, r_s);

      const __m256d g2 = _mm256_fmadd_pd(
          vgx, vgx, _mm256_fmadd_pd(vgy, vgy, _mm256_mul_pd(vgz, vgz)));
      const __m256d rho2 = _mm256_mul_pd(rho_s, rho_s);
      const __m256d gpref =
          _mm256_div_pd(v_neg_zab, _mm256_mul_pd(_mm256_mul_pd(v_36, kF), rho2));
      const __m256d grad_corr = _mm256_mul_pd(gpref, g2);

      const __m256d lda1 =
          _mm256_mul_pd(v_c_lda1, _mm256_fmadd_pd(v_a1, r_s, v_one));
      const __m256d lda2 = _mm256_mul_pd(
          v_c_2a,
          _mm256_fmadd_pd(
              v_b4, r_s2,
              _mm256_fmadd_pd(
                  v_b3, r_s_32,
                  _mm256_fmadd_pd(v_b2, r_s, _mm256_mul_pd(v_b1, sqrt_r_s)))));
      const __m256d inv_lda2 = _mm256_div_pd(v_one, lda2);
      const __m256d log_term = vdw_log_avx2(_mm256_add_pd(v_one, inv_lda2));

      const __m256d q =
          _mm256_add_pd(kF, _mm256_fmadd_pd(lda1, log_term, grad_corr));
      const __m256d a = _mm256_mul_pd(q, v_inv_qcut);
      const __m256d m_a_ok = _mm256_and_pd(
          _mm256_cmp_pd(a, _mm256_set1_pd(-1.0e24), _CMP_GT_OQ),
          _mm256_cmp_pd(a, _mm256_set1_pd(1.0e24), _CMP_LT_OQ));
      const __m256d a_safe = _mm256_and_pd(a, m_a_ok);
      const __m256d a2 = _mm256_mul_pd(a_safe, a_safe);
      const __m256d a4 = _mm256_mul_pd(a2, a2);
      const __m256d a8 = _mm256_mul_pd(a4, a4);
      const __m256d p0 =
          _mm256_fmadd_pd(a2, _mm256_fmadd_pd(v_inv4, a_safe, v_inv3),
                          _mm256_fmadd_pd(v_inv2, a_safe, v_one));
      const __m256d p1 =
          _mm256_fmadd_pd(a2, _mm256_fmadd_pd(v_inv8, a_safe, v_inv7),
                          _mm256_fmadd_pd(v_inv6, a_safe, v_inv5));
      const __m256d p2 =
          _mm256_fmadd_pd(a2, _mm256_fmadd_pd(v_inv12, a_safe, v_inv11),
                          _mm256_fmadd_pd(v_inv10, a_safe, v_inv9));
      const __m256d exponent = _mm256_mul_pd(
          a_safe, _mm256_fmadd_pd(a8, p2, _mm256_fmadd_pd(a4, p1, p0)));
      const __m256d dq0_dq_poly = _mm256_mul_pd(
          _mm256_mul_pd(_mm256_add_pd(v_one, a_safe), _mm256_add_pd(v_one, a2)),
          _mm256_add_pd(_mm256_add_pd(v_one, a4), a8));

      const __m256d exp_neg = vdw_exp_avx2(_mm256_sub_pd(v_zero, exponent));
      __m256d vq0 = _mm256_mul_pd(v_qcut, _mm256_sub_pd(v_one, exp_neg));
      const __m256d dq0_dq = _mm256_mul_pd(dq0_dq_poly, exp_neg);
      vq0 = _mm256_blendv_pd(vq0, v_qmin,
                             _mm256_cmp_pd(vq0, v_qmin, _CMP_LT_OQ));

      const __m256d dlda2 = _mm256_mul_pd(
          v_c_2a,
          _mm256_fmadd_pd(
              v_2b4_3, r_s2,
              _mm256_fmadd_pd(
                  v_b3_2, r_s_32,
                  _mm256_fmadd_pd(v_b2_3, r_s,
                                  _mm256_mul_pd(v_b1_6, sqrt_r_s)))));
      const __m256d t4 = _mm256_div_pd(
          _mm256_mul_pd(_mm256_mul_pd(lda1, dlda2), inv_lda2),
          _mm256_add_pd(v_one, lda2));
      const __m256d dq_drho_rho = _mm256_add_pd(
          _mm256_fnmadd_pd(
              _mm256_mul_pd(v_c_dlda1, r_s), log_term,
              _mm256_fnmadd_pd(v_7_3, grad_corr, _mm256_mul_pd(kF, v_inv3))),
          t4);
      const __m256d vdr = _mm256_mul_pd(dq0_dq, dq_drho_rho);
      const __m256d vdg =
          _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(v_two, rho_s), gpref),
                        dq0_dq);

      _mm256_storeu_pd(q0 + i, _mm256_blendv_pd(vq0, v_qcut, m_vac));
      _mm256_storeu_pd(dq0_drho + i, _mm256_andnot_pd(m_vac, vdr));
      _mm256_storeu_pd(dq0_dgradrho + i, _mm256_andnot_pd(m_vac, vdg));

      const __m256d m_sat = _mm256_and_pd(
          _mm256_cmp_pd(exponent, _mm256_set1_pd(35.0), _CMP_GE_OQ),
          _mm256_cmp_pd(exponent, _mm256_set1_pd(40.0), _CMP_LE_OQ));
      const int edge_bits =
          (~_mm256_movemask_pd(m_vac)) &
          ((~_mm256_movemask_pd(m_a_ok) | _mm256_movemask_pd(m_sat)) & 0xF);
      if (__builtin_expect(edge_bits != 0, 0)) {
        vdw_get_q0_vdw_exact_lanes((unsigned)edge_bits, 4, q_cut, q_min, Z_ab,
                                   epsr, total_rho + i, gx + i, gy + i, gz + i,
                                   q0 + i, dq0_drho + i, dq0_dgradrho + i);
      }
    }
  }
#endif
  vdw_get_q0_vdw_scalar(i, n, q_cut, q_min, Z_ab, epsr, total_rho, gx, gy, gz,
                        q0, dq0_drho, dq0_dgradrho);
}

/*******************************************************************************
 * \brief Bit-exact knot check for vdW kernel interpolation on uniform k grid.
 *        Returns:
 *          -1 if k or dk is non-finite/out of bounds (k >= nr_points * dk),
 *           1 if k lies on an exact grid knot (knot index in *k_i_out),
 *           0 otherwise (interval lower index k_i in *k_i_out).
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

#if defined(__AVX512F__)
#define VDW_EH_R_BLK 8
#else
#define VDW_EH_R_BLK 4
#endif
#define VDW_EH_L_BLK 16

typedef struct {
  double t1_re[VDW_EH_R_BLK][VDW_EH_L_BLK][20];
  double t1_im[VDW_EH_R_BLK][VDW_EH_L_BLK][20];
  double t2_re[VDW_EH_R_BLK][VDW_EH_L_BLK][20];
  double t2_im[VDW_EH_R_BLK][VDW_EH_L_BLK][20];
  double kernel_of_k[400];
} vdw_eh_tile_t;

/*******************************************************************************
 * \brief Tiled SoA vdW_energy_half kernel for nqs == 20 on rays [r_start, r_end).
 *        Uses 8-ray x 16-l tiles on AVX-512 and 4-ray x 16-l tiles on AVX2/scalar
 *        so active tile + kernel table fit inside Zen 2 512 KB L2.
 *        Hermitian weight w multiplies ONLY the energy dot product, never u_h.
 ******************************************************************************/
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

    // l = 0 (ix = 0, kx = 0): single-vector matvec_b1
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

    // l = 1 .. (nx - 1)/2 in L_BLK = 16 tiles: paired (+l, -l) via matvec_b2
    for (int l0 = 1; l0 <= l_half; l0 += VDW_EH_L_BLK) {
      const int nl = (l_half - l0 + 1 < VDW_EH_L_BLK) ? (l_half - l0 + 1)
                                                      : VDW_EH_L_BLK;

      // Contiguous channel-outer gather into SoA tile buffers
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

    // Even nx Nyquist mode: l = nx / 2 (ix = nx / 2)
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
 * \brief 16x16 L1-tiled transpose of a Fortran column-major complex(dp) matrix:
 *        src(nrows, ncols) with leading dim src_ld ->
 *        dst(ncols, nrows) with leading dim dst_ld.
 *        Strictly respects bounds (zero OOB reads/writes for guard-page safety).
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
          __m512d x0, x1, x2, x3;
          memcpy(&x0, src + sc0 + ro, sizeof(x0));
          memcpy(&x1, src + sc1 + ro, sizeof(x1));
          memcpy(&x2, src + sc2 + ro, sizeof(x2));
          memcpy(&x3, src + sc3 + ro, sizeof(x3));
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
          memcpy(dst + dr0, &y0, sizeof(y0));
          memcpy(dst + dr0 + dld, &y1, sizeof(y1));
          memcpy(dst + dr0 + 2U * dld, &y2, sizeof(y2));
          memcpy(dst + dr0 + 3U * dld, &y3, sizeof(y3));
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
#elif defined(__AVX2__) && defined(__FMA__)
      for (; c <= nc - 2; c += 2) {
        const size_t sc0 = (size_t)(c0 + c) * sld;
        const size_t sc1 = sc0 + sld;
        int r = 0;
        for (; r <= nr - 2; r += 2) {
          const size_t ro = (size_t)(r0 + r);
          __m256d x0, x1;
          memcpy(&x0, src + sc0 + ro, sizeof(x0));
          memcpy(&x1, src + sc1 + ro, sizeof(x1));
          const __m256d y0 = _mm256_permute2f128_pd(x0, x1, 0x20);
          const __m256d y1 = _mm256_permute2f128_pd(x0, x1, 0x31);
          const size_t dr0 = (size_t)(r0 + r) * dld + (size_t)(c0 + c);
          memcpy(dst + dr0, &y0, sizeof(y0));
          memcpy(dst + dr0 + dld, &y1, sizeof(y1));
        }
        for (; r < nr; r++) {
          const size_t ro = (size_t)(r0 + r);
          const size_t dr = (size_t)(r0 + r) * dld + (size_t)(c0 + c);
          dst[dr] = src[sc0 + ro];
          dst[dr + 1U] = src[sc1 + ro];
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

/*******************************************************************************
 * \brief Pack a chunk of nb <= 16 rays starting at r0 from sbuf_h(pitch_loc, nx)
 *        into contiguous scratch(nx, nb).
 ******************************************************************************/
void cp2k_vdw_x_pack_b16(const int nx, const int pitch_loc, const int r0,
                         const int nb, const double _Complex *restrict sbuf_h,
                         double _Complex *restrict scratch) {
  if (nx <= 0 || nb <= 0)
    return;
  vdw_transpose_c16(nb, nx, sbuf_h + (size_t)r0, pitch_loc, scratch, nx);
}

/*******************************************************************************
 * \brief Unpack a chunk of nb <= 16 rays from contiguous scratch(nx, nb) into
 *        sbuf_h(pitch_loc, nx) starting at ray offset r0.
 ******************************************************************************/
void cp2k_vdw_x_unpack_b16(const int nx, const int pitch_loc, const int r0,
                           const int nb,
                           const double _Complex *restrict scratch,
                           double _Complex *restrict sbuf_h) {
  if (nx <= 0 || nb <= 0)
    return;
  vdw_transpose_c16(nx, nb, scratch, nx, sbuf_h + (size_t)r0, pitch_loc);
}

#if defined(__FFTW3)
/*******************************************************************************
 * \brief Forward X-FFT for one ray chunk [r0, r0+nb):
 *        16x16 tiled transpose sbuf_h -> aligned target, in-place C2C FFT,
 *        linear copy to g_2d(:, r0+1:r0+nb) when g_chunk is unaligned.
 ******************************************************************************/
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

/*******************************************************************************
 * \brief Backward X-FFT for one ray chunk [r0, r0+nb):
 *        out-of-place C2C FFT keeping g_2d strictly read-only, followed by
 *        16x16 tiled transpose scratch_a -> sbuf_h. Preserves exact mod-64B
 *        plan alignment via scratch_b fallback if g_chunk is unaligned.
 ******************************************************************************/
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

/*******************************************************************************
 * \brief Forward X-FFT for one ray chunk [r0, r0+nb) reading directly from a
 *        peer-interleaved K-channel sbuf_h (zero de-interleave copy).
 ******************************************************************************/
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

/*******************************************************************************
 * \brief Backward X-FFT for one ray chunk [r0, r0+nb) writing directly into a
 *        peer-interleaved K-channel sbuf_h (zero de-interleave copy).
 ******************************************************************************/
void cp2k_vdw_x_fft_bw_chunk_pe(
    const int nx, const int pitch_loc, const int r0, const int nb,
    const int num_pe, const int *restrict x_cnt, const int *restrict x_off,
    const int *restrict rcount, const int *restrict rdispl, const int kc,
    const int k_ch, void *plan, const double _Complex *restrict g_2d,
    double _Complex *restrict sbuf_h, double _Complex *restrict scratch_a,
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
  for (int ip = 0; ip < num_pe; ip++) {
    const int xc = x_cnt[ip];
    if (xc <= 0)
      continue;
    const size_t pe_off =
        (size_t)kc * (size_t)rdispl[ip] + (size_t)k_ch * (size_t)rcount[ip];
    vdw_transpose_c16(xc, nb, scratch_a + (size_t)x_off[ip], nx,
                      sbuf_h + pe_off + (size_t)r0, pitch_loc);
  }
}
#endif

// EOF
