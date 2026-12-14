/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/*******************************************************************************
 * \brief Copies between real arrays and complex arrays (interleaved real and
 *        imaginary parts) for the real-space side of the plane-wave FFTs.
 ******************************************************************************/

#include <complex.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

/*******************************************************************************
 * \brief dst[i] = (src[i], 0.0) for i < n.
 ******************************************************************************/
void cp2k_real_to_complex_dp(const int64_t n, const double *restrict src,
                             double _Complex *restrict dst) {
  int64_t i = 0;
#if defined(__AVX512F__)
  const __m512d zero = _mm512_setzero_pd();
  const __m512i idx_lo = _mm512_setr_epi64(0, 8, 1, 8, 2, 8, 3, 8);
  const __m512i idx_hi = _mm512_setr_epi64(4, 8, 5, 8, 6, 8, 7, 8);
  for (; i + 8 <= n; i += 8) {
    const __m512d x = _mm512_loadu_pd(src + i);
    const __m512d lo = _mm512_permutex2var_pd(x, idx_lo, zero);
    const __m512d hi = _mm512_permutex2var_pd(x, idx_hi, zero);
    memcpy(dst + i, &lo, sizeof(lo));
    memcpy(dst + i + 4, &hi, sizeof(hi));
  }
#elif defined(__AVX2__)
  const __m256d zero = _mm256_setzero_pd();
  for (; i + 4 <= n; i += 4) {
    const __m256d x = _mm256_loadu_pd(src + i);
    const __m256d lo = _mm256_unpacklo_pd(x, zero); // x0 0 x2 0
    const __m256d hi = _mm256_unpackhi_pd(x, zero); // x1 0 x3 0
    const __m256d r0 = _mm256_permute2f128_pd(lo, hi, 0x20);
    const __m256d r1 = _mm256_permute2f128_pd(lo, hi, 0x31);
    memcpy(dst + i, &r0, sizeof(r0));
    memcpy(dst + i + 2, &r1, sizeof(r1));
  }
#endif
  for (; i < n; i++) {
    const double v[2] = {src[i], 0.0};
    memcpy(dst + i, v, sizeof(v));
  }
}

/*******************************************************************************
 * \brief dst[i] = real part of src[i] for i < n.
 ******************************************************************************/
void cp2k_complex_to_real_dp(const int64_t n,
                             const double _Complex *restrict src,
                             double *restrict dst) {
  int64_t i = 0;
#if defined(__AVX512F__)
  const __m512i idx = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
  for (; i + 8 <= n; i += 8) {
    __m512d a, b;
    memcpy(&a, src + i, sizeof(a));
    memcpy(&b, src + i + 4, sizeof(b));
    _mm512_storeu_pd(dst + i, _mm512_permutex2var_pd(a, idx, b));
  }
#elif defined(__AVX2__)
  for (; i + 4 <= n; i += 4) {
    __m256d a, b;
    memcpy(&a, src + i, sizeof(a));             // r0 i0 r1 i1
    memcpy(&b, src + i + 2, sizeof(b));         // r2 i2 r3 i3
    const __m256d r = _mm256_unpacklo_pd(a, b); // r0 r2 r1 r3
    _mm256_storeu_pd(dst + i, _mm256_permute4x64_pd(r, 0xD8));
  }
#endif
  for (; i < n; i++) {
    double v[2];
    memcpy(v, src + i, sizeof(v));
    dst[i] = v[0];
  }
}

// EOF
