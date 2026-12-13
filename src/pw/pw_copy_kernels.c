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

#include <stdint.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

/*******************************************************************************
 * \brief dst[i] = (src[i], 0.0) for i < n.
 ******************************************************************************/
void cp2k_real_to_complex_dp(const int64_t n, const double *restrict src,
                             double *restrict dst) {
  int64_t i = 0;
#if defined(__AVX512F__)
  const __m512d zero = _mm512_setzero_pd();
  const __m512i idx_lo = _mm512_setr_epi64(0, 8, 1, 8, 2, 8, 3, 8);
  const __m512i idx_hi = _mm512_setr_epi64(4, 8, 5, 8, 6, 8, 7, 8);
  for (; i + 8 <= n; i += 8) {
    const __m512d x = _mm512_loadu_pd(src + i);
    _mm512_storeu_pd(dst + 2 * i, _mm512_permutex2var_pd(x, idx_lo, zero));
    _mm512_storeu_pd(dst + 2 * i + 8, _mm512_permutex2var_pd(x, idx_hi, zero));
  }
#elif defined(__AVX2__)
  const __m256d zero = _mm256_setzero_pd();
  for (; i + 4 <= n; i += 4) {
    const __m256d x = _mm256_loadu_pd(src + i);
    const __m256d lo = _mm256_unpacklo_pd(x, zero); // x0 0 x2 0
    const __m256d hi = _mm256_unpackhi_pd(x, zero); // x1 0 x3 0
    _mm256_storeu_pd(dst + 2 * i, _mm256_permute2f128_pd(lo, hi, 0x20));
    _mm256_storeu_pd(dst + 2 * i + 4, _mm256_permute2f128_pd(lo, hi, 0x31));
  }
#endif
  for (; i < n; i++) {
    dst[2 * i] = src[i];
    dst[2 * i + 1] = 0.0;
  }
}

/*******************************************************************************
 * \brief dst[i] = real part of src[i] for i < n.
 ******************************************************************************/
void cp2k_complex_to_real_dp(const int64_t n, const double *restrict src,
                             double *restrict dst) {
  int64_t i = 0;
#if defined(__AVX512F__)
  const __m512i idx = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
  for (; i + 8 <= n; i += 8) {
    const __m512d a = _mm512_loadu_pd(src + 2 * i);
    const __m512d b = _mm512_loadu_pd(src + 2 * i + 8);
    _mm512_storeu_pd(dst + i, _mm512_permutex2var_pd(a, idx, b));
  }
#elif defined(__AVX2__)
  for (; i + 4 <= n; i += 4) {
    const __m256d a = _mm256_loadu_pd(src + 2 * i);     // r0 i0 r1 i1
    const __m256d b = _mm256_loadu_pd(src + 2 * i + 4); // r2 i2 r3 i3
    const __m256d r = _mm256_unpacklo_pd(a, b);         // r0 r2 r1 r3
    _mm256_storeu_pd(dst + i, _mm256_permute4x64_pd(r, 0xD8));
  }
#endif
  for (; i < n; i++) {
    dst[i] = src[2 * i];
  }
}

// EOF
