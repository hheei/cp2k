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

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#if !defined(__GNUC__) || defined(__clang__) || defined(__INTEL_LLVM_COMPILER)
#pragma STDC FP_CONTRACT OFF
#endif

#include <complex.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#include <xmmintrin.h>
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

/*******************************************************************************
 * \brief dst[i] = (sa * a[i], sb * b[i]) for i < n.
 ******************************************************************************/
void cp2k_pack_r2c_pair_dp(const int64_t n, const double *restrict a,
                           const double *restrict b, const double sa,
                           const double sb, double _Complex *restrict dst) {
  int64_t i = 0;
  const int unit_scale = (sa == 1.0 && sb == 1.0);
#if defined(__AVX512F__)
  const __m512i idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
  const __m512i idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
  if (unit_scale) {
    for (; i + 8 <= n; i += 8) {
      const __m512d xa = _mm512_loadu_pd(a + i);
      const __m512d xb = _mm512_loadu_pd(b + i);
      const __m512d lo = _mm512_permutex2var_pd(xa, idx_lo, xb);
      const __m512d hi = _mm512_permutex2var_pd(xa, idx_hi, xb);
      memcpy(dst + i, &lo, sizeof(lo));
      memcpy(dst + i + 4, &hi, sizeof(hi));
    }
  } else {
    const __m512d vsa = _mm512_set1_pd(sa);
    const __m512d vsb = _mm512_set1_pd(sb);
    for (; i + 8 <= n; i += 8) {
      const __m512d xa = _mm512_mul_pd(vsa, _mm512_loadu_pd(a + i));
      const __m512d xb = _mm512_mul_pd(vsb, _mm512_loadu_pd(b + i));
      const __m512d lo = _mm512_permutex2var_pd(xa, idx_lo, xb);
      const __m512d hi = _mm512_permutex2var_pd(xa, idx_hi, xb);
      memcpy(dst + i, &lo, sizeof(lo));
      memcpy(dst + i + 4, &hi, sizeof(hi));
    }
  }
#elif defined(__AVX2__)
  if (unit_scale) {
    for (; i + 4 <= n; i += 4) {
      const __m256d xa = _mm256_loadu_pd(a + i);
      const __m256d xb = _mm256_loadu_pd(b + i);
      const __m256d lo = _mm256_unpacklo_pd(xa, xb); // a0 b0 a2 b2
      const __m256d hi = _mm256_unpackhi_pd(xa, xb); // a1 b1 a3 b3
      const __m256d r0 = _mm256_permute2f128_pd(lo, hi, 0x20);
      const __m256d r1 = _mm256_permute2f128_pd(lo, hi, 0x31);
      memcpy(dst + i, &r0, sizeof(r0));
      memcpy(dst + i + 2, &r1, sizeof(r1));
    }
  } else {
    const __m256d vsa = _mm256_set1_pd(sa);
    const __m256d vsb = _mm256_set1_pd(sb);
    for (; i + 4 <= n; i += 4) {
      const __m256d xa = _mm256_mul_pd(vsa, _mm256_loadu_pd(a + i));
      const __m256d xb = _mm256_mul_pd(vsb, _mm256_loadu_pd(b + i));
      const __m256d lo = _mm256_unpacklo_pd(xa, xb);
      const __m256d hi = _mm256_unpackhi_pd(xa, xb);
      const __m256d r0 = _mm256_permute2f128_pd(lo, hi, 0x20);
      const __m256d r1 = _mm256_permute2f128_pd(lo, hi, 0x31);
      memcpy(dst + i, &r0, sizeof(r0));
      memcpy(dst + i + 2, &r1, sizeof(r1));
    }
  }
#endif
  if (unit_scale) {
    for (; i < n; i++) {
      const double v[2] = {a[i], b[i]};
      memcpy(dst + i, v, sizeof(v));
    }
  } else {
    for (; i < n; i++) {
      const double v[2] = {sa * a[i], sb * b[i]};
      memcpy(dst + i, v, sizeof(v));
    }
  }
}

/*******************************************************************************
 * \brief Unpack src[i] -> (a[i], b[i]) (add_mode==0) or accumulate (add_mode!=0).
 ******************************************************************************/
void cp2k_unpack_c2r_pair_dp(const int64_t n,
                             const double _Complex *restrict src,
                             double *restrict a, double *restrict b,
                             const int add_mode) {
  int64_t i = 0;
#if defined(__AVX512F__)
  const __m512i idx_re = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
  const __m512i idx_im = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
  if (add_mode) {
    for (; i + 8 <= n; i += 8) {
      __m512d c0, c1;
      memcpy(&c0, src + i, sizeof(c0));
      memcpy(&c1, src + i + 4, sizeof(c1));
      const __m512d re = _mm512_permutex2var_pd(c0, idx_re, c1);
      const __m512d im = _mm512_permutex2var_pd(c0, idx_im, c1);
      _mm512_storeu_pd(a + i, _mm512_add_pd(_mm512_loadu_pd(a + i), re));
      _mm512_storeu_pd(b + i, _mm512_add_pd(_mm512_loadu_pd(b + i), im));
    }
  } else {
    for (; i + 8 <= n; i += 8) {
      __m512d c0, c1;
      memcpy(&c0, src + i, sizeof(c0));
      memcpy(&c1, src + i + 4, sizeof(c1));
      _mm512_storeu_pd(a + i, _mm512_permutex2var_pd(c0, idx_re, c1));
      _mm512_storeu_pd(b + i, _mm512_permutex2var_pd(c0, idx_im, c1));
    }
  }
#elif defined(__AVX2__)
  if (add_mode) {
    for (; i + 4 <= n; i += 4) {
      __m256d c0, c1;
      memcpy(&c0, src + i, sizeof(c0));
      memcpy(&c1, src + i + 2, sizeof(c1));
      const __m256d re = _mm256_permute4x64_pd(_mm256_unpacklo_pd(c0, c1), 0xD8);
      const __m256d im = _mm256_permute4x64_pd(_mm256_unpackhi_pd(c0, c1), 0xD8);
      _mm256_storeu_pd(a + i, _mm256_add_pd(_mm256_loadu_pd(a + i), re));
      _mm256_storeu_pd(b + i, _mm256_add_pd(_mm256_loadu_pd(b + i), im));
    }
  } else {
    for (; i + 4 <= n; i += 4) {
      __m256d c0, c1;
      memcpy(&c0, src + i, sizeof(c0));
      memcpy(&c1, src + i + 2, sizeof(c1));
      const __m256d re = _mm256_permute4x64_pd(_mm256_unpacklo_pd(c0, c1), 0xD8);
      const __m256d im = _mm256_permute4x64_pd(_mm256_unpackhi_pd(c0, c1), 0xD8);
      _mm256_storeu_pd(a + i, re);
      _mm256_storeu_pd(b + i, im);
    }
  }
#endif
  if (add_mode) {
    for (; i < n; i++) {
      double v[2];
      memcpy(v, src + i, sizeof(v));
      a[i] += v[0];
      b[i] += v[1];
    }
  } else {
    for (; i < n; i++) {
      double v[2];
      memcpy(v, src + i, sizeof(v));
      a[i] = v[0];
      b[i] = v[1];
    }
  }
}

/*******************************************************************************
 * \brief Fused scaled pack: dst[i] = (sa*(scale_a[i]*a[i]), sb*(scale_b[i]*b[i])).
 *        Matches xc_mul_deriv + cp2k_pack_r2c_pair_dp bit-for-bit.
 ******************************************************************************/
void cp2k_pack_r2c_pair_scaled_dp(const int64_t n, const double *restrict a,
                                  const double *restrict b,
                                  const double *restrict scale_a,
                                  const double *restrict scale_b,
                                  const double sa, const double sb,
                                  double _Complex *restrict dst) {
  int64_t i = 0;
  const int neg_both = (sa == -1.0 && sb == -1.0);
  const int pos_both = (sa == 1.0 && sb == 1.0);
#if defined(__AVX512F__)
  const __m512i idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
  const __m512i idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
  if (neg_both) {
    const __m512i sign_bit = _mm512_set1_epi64(INT64_MIN);
    for (; i + 8 <= n; i += 8) {
      const __m512d pa =
          _mm512_mul_pd(_mm512_loadu_pd(scale_a + i), _mm512_loadu_pd(a + i));
      const __m512d pb =
          _mm512_mul_pd(_mm512_loadu_pd(scale_b + i), _mm512_loadu_pd(b + i));
      const __m512d xa = _mm512_castsi512_pd(
          _mm512_xor_si512(_mm512_castpd_si512(pa), sign_bit));
      const __m512d xb = _mm512_castsi512_pd(
          _mm512_xor_si512(_mm512_castpd_si512(pb), sign_bit));
      const __m512d lo = _mm512_permutex2var_pd(xa, idx_lo, xb);
      const __m512d hi = _mm512_permutex2var_pd(xa, idx_hi, xb);
      memcpy(dst + i, &lo, sizeof(lo));
      memcpy(dst + i + 4, &hi, sizeof(hi));
    }
  } else if (pos_both) {
    for (; i + 8 <= n; i += 8) {
      const __m512d xa =
          _mm512_mul_pd(_mm512_loadu_pd(scale_a + i), _mm512_loadu_pd(a + i));
      const __m512d xb =
          _mm512_mul_pd(_mm512_loadu_pd(scale_b + i), _mm512_loadu_pd(b + i));
      const __m512d lo = _mm512_permutex2var_pd(xa, idx_lo, xb);
      const __m512d hi = _mm512_permutex2var_pd(xa, idx_hi, xb);
      memcpy(dst + i, &lo, sizeof(lo));
      memcpy(dst + i + 4, &hi, sizeof(hi));
    }
  } else {
    const __m512d vsa = _mm512_set1_pd(sa);
    const __m512d vsb = _mm512_set1_pd(sb);
    for (; i + 8 <= n; i += 8) {
      const __m512d xa = _mm512_mul_pd(
          vsa,
          _mm512_mul_pd(_mm512_loadu_pd(scale_a + i), _mm512_loadu_pd(a + i)));
      const __m512d xb = _mm512_mul_pd(
          vsb,
          _mm512_mul_pd(_mm512_loadu_pd(scale_b + i), _mm512_loadu_pd(b + i)));
      const __m512d lo = _mm512_permutex2var_pd(xa, idx_lo, xb);
      const __m512d hi = _mm512_permutex2var_pd(xa, idx_hi, xb);
      memcpy(dst + i, &lo, sizeof(lo));
      memcpy(dst + i + 4, &hi, sizeof(hi));
    }
  }
#elif defined(__AVX2__)
  if (neg_both) {
    const __m256d sign_bit = _mm256_set1_pd(-0.0);
    for (; i + 4 <= n; i += 4) {
      const __m256d xa = _mm256_xor_pd(
          _mm256_mul_pd(_mm256_loadu_pd(scale_a + i), _mm256_loadu_pd(a + i)),
          sign_bit);
      const __m256d xb = _mm256_xor_pd(
          _mm256_mul_pd(_mm256_loadu_pd(scale_b + i), _mm256_loadu_pd(b + i)),
          sign_bit);
      const __m256d lo = _mm256_unpacklo_pd(xa, xb);
      const __m256d hi = _mm256_unpackhi_pd(xa, xb);
      const __m256d r0 = _mm256_permute2f128_pd(lo, hi, 0x20);
      const __m256d r1 = _mm256_permute2f128_pd(lo, hi, 0x31);
      memcpy(dst + i, &r0, sizeof(r0));
      memcpy(dst + i + 2, &r1, sizeof(r1));
    }
  } else if (pos_both) {
    for (; i + 4 <= n; i += 4) {
      const __m256d xa =
          _mm256_mul_pd(_mm256_loadu_pd(scale_a + i), _mm256_loadu_pd(a + i));
      const __m256d xb =
          _mm256_mul_pd(_mm256_loadu_pd(scale_b + i), _mm256_loadu_pd(b + i));
      const __m256d lo = _mm256_unpacklo_pd(xa, xb);
      const __m256d hi = _mm256_unpackhi_pd(xa, xb);
      const __m256d r0 = _mm256_permute2f128_pd(lo, hi, 0x20);
      const __m256d r1 = _mm256_permute2f128_pd(lo, hi, 0x31);
      memcpy(dst + i, &r0, sizeof(r0));
      memcpy(dst + i + 2, &r1, sizeof(r1));
    }
  } else {
    const __m256d vsa = _mm256_set1_pd(sa);
    const __m256d vsb = _mm256_set1_pd(sb);
    for (; i + 4 <= n; i += 4) {
      const __m256d xa = _mm256_mul_pd(
          vsa,
          _mm256_mul_pd(_mm256_loadu_pd(scale_a + i), _mm256_loadu_pd(a + i)));
      const __m256d xb = _mm256_mul_pd(
          vsb,
          _mm256_mul_pd(_mm256_loadu_pd(scale_b + i), _mm256_loadu_pd(b + i)));
      const __m256d lo = _mm256_unpacklo_pd(xa, xb);
      const __m256d hi = _mm256_unpackhi_pd(xa, xb);
      const __m256d r0 = _mm256_permute2f128_pd(lo, hi, 0x20);
      const __m256d r1 = _mm256_permute2f128_pd(lo, hi, 0x31);
      memcpy(dst + i, &r0, sizeof(r0));
      memcpy(dst + i + 2, &r1, sizeof(r1));
    }
  }
#endif
  if (neg_both) {
    for (; i < n; i++) {
      const double v[2] = {-(scale_a[i] * a[i]), -(scale_b[i] * b[i])};
      memcpy(dst + i, v, sizeof(v));
    }
  } else if (pos_both) {
    for (; i < n; i++) {
      const double v[2] = {scale_a[i] * a[i], scale_b[i] * b[i]};
      memcpy(dst + i, v, sizeof(v));
    }
  } else {
    for (; i < n; i++) {
      const double v[2] = {sa * (scale_a[i] * a[i]), sb * (scale_b[i] * b[i])};
      memcpy(dst + i, v, sizeof(v));
    }
  }
}

/*******************************************************************************
 * \brief Orthorhombic Nyquist-safe i*G multiplication using contiguous DP
 *        g_nyq[i]:
 *          accum == 0: z_out[i]  = (-Im(z_in[i])*g_nyq[i], Re(z_in[i])*g_nyq[i])
 *          accum != 0: z_out[i] += (-Im(z_in[i])*g_nyq[i], Re(z_in[i])*g_nyq[i])
 *        FP contraction is explicitly disabled so multiply and add never fuse
 *        into FMA, preserving exact IEEE-754 parity with xc_ig_mul_ortho.
 ******************************************************************************/
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void cp2k_ig_mul_ortho_dp(const int64_t ng, const double *restrict g_nyq,
                          const double _Complex *restrict z_in,
                          double _Complex *restrict z_out, const int accum) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  int64_t i = 0;
#if defined(__AVX512F__)
  const __m512i g_dup_idx = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
  const __m512i sign_even =
      _mm512_setr_epi64(INT64_MIN, 0, INT64_MIN, 0, INT64_MIN, 0, INT64_MIN, 0);
  if (accum) {
    for (; i + 4 <= ng; i += 4) {
      const __m512d vg = _mm512_permutexvar_pd(
          g_dup_idx, _mm512_castpd256_pd512(_mm256_loadu_pd(g_nyq + i)));
      __m512d vz, vout;
      memcpy(&vz, z_in + i, sizeof(vz));
      memcpy(&vout, z_out + i, sizeof(vout));
      const __m512d vz_sw = _mm512_permute_pd(vz, 0x55);
      const __m512d prod = _mm512_castsi512_pd(_mm512_xor_si512(
          _mm512_castpd_si512(_mm512_mul_pd(vz_sw, vg)), sign_even));
      vout = _mm512_add_pd(vout, prod);
      memcpy(z_out + i, &vout, sizeof(vout));
    }
  } else {
    for (; i + 4 <= ng; i += 4) {
      const __m512d vg = _mm512_permutexvar_pd(
          g_dup_idx, _mm512_castpd256_pd512(_mm256_loadu_pd(g_nyq + i)));
      __m512d vz;
      memcpy(&vz, z_in + i, sizeof(vz));
      const __m512d vz_sw = _mm512_permute_pd(vz, 0x55);
      const __m512d prod = _mm512_castsi512_pd(_mm512_xor_si512(
          _mm512_castpd_si512(_mm512_mul_pd(vz_sw, vg)), sign_even));
      memcpy(z_out + i, &prod, sizeof(prod));
    }
  }
#elif defined(__AVX2__)
  const __m256d sign_even = _mm256_setr_pd(-0.0, 0.0, -0.0, 0.0);
  if (accum) {
    for (; i + 2 <= ng; i += 2) {
      const __m256d vg = _mm256_permute4x64_pd(
          _mm256_castpd128_pd256(_mm_loadu_pd(g_nyq + i)), 0x50);
      __m256d vz, vout;
      memcpy(&vz, z_in + i, sizeof(vz));
      memcpy(&vout, z_out + i, sizeof(vout));
      const __m256d vz_sw = _mm256_permute_pd(vz, 0x5);
      const __m256d prod = _mm256_xor_pd(_mm256_mul_pd(vz_sw, vg), sign_even);
      vout = _mm256_add_pd(vout, prod);
      memcpy(z_out + i, &vout, sizeof(vout));
    }
  } else {
    for (; i + 2 <= ng; i += 2) {
      const __m256d vg = _mm256_permute4x64_pd(
          _mm256_castpd128_pd256(_mm_loadu_pd(g_nyq + i)), 0x50);
      __m256d vz;
      memcpy(&vz, z_in + i, sizeof(vz));
      const __m256d vz_sw = _mm256_permute_pd(vz, 0x5);
      const __m256d prod = _mm256_xor_pd(_mm256_mul_pd(vz_sw, vg), sign_even);
      memcpy(z_out + i, &prod, sizeof(prod));
    }
  }
#endif
  if (accum) {
#if defined(__clang__) && (defined(__AVX512F__) || defined(__AVX2__))
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (; i < ng; i++) {
      const double g = g_nyq[i];
      double zin[2], zout[2];
      memcpy(zin, z_in + i, sizeof(zin));
      memcpy(zout, z_out + i, sizeof(zout));
      const double pre = -(zin[1] * g);
      const double pim = zin[0] * g;
      zout[0] = zout[0] + pre;
      zout[1] = zout[1] + pim;
      memcpy(z_out + i, zout, sizeof(zout));
    }
  } else {
#if defined(__clang__) && (defined(__AVX512F__) || defined(__AVX2__))
#pragma clang loop vectorize(disable) unroll(disable)
#endif
    for (; i < ng; i++) {
      const double g = g_nyq[i];
      double zin[2];
      memcpy(zin, z_in + i, sizeof(zin));
      const double zout[2] = {-(zin[1] * g), zin[0] * g};
      memcpy(z_out + i, zout, sizeof(zout));
    }
  }
}

/*******************************************************************************
 * \brief Gather 1D complex G-space coefficients from 0-based ray map:
 *          pw[i] = c[gmap[i]]  (or scale * c[gmap[i]] when has_scale != 0).
 *        Uses 4x-unrolled 128-bit loads/stores (never split-complex vgatherqpd).
 ******************************************************************************/
void cp2k_pw_gather_map_c1d(const int64_t ngpts, const int *restrict gmap,
                            const double _Complex *restrict c,
                            double _Complex *restrict pw, const int has_scale,
                            const double scale) {
  if (ngpts <= 0) {
    return;
  }
  const double *cd = (const double *)c;
  double *pwd = (double *)pw;
  int64_t i = 0;
#if defined(__SSE2__)
  if (has_scale) {
    const __m128d vscale = _mm_set1_pd(scale);
    for (; i <= ngpts - 20; i += 4) {
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 16]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 17]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 18]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 19]), _MM_HINT_T0);
      const __m128d v0 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 0]));
      const __m128d v1 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 1]));
      const __m128d v2 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 2]));
      const __m128d v3 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 3]));
      _mm_storeu_pd(pwd + 2 * (i + 0), v0);
      _mm_storeu_pd(pwd + 2 * (i + 1), v1);
      _mm_storeu_pd(pwd + 2 * (i + 2), v2);
      _mm_storeu_pd(pwd + 2 * (i + 3), v3);
    }
    for (; i <= ngpts - 4; i += 4) {
      const __m128d v0 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 0]));
      const __m128d v1 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 1]));
      const __m128d v2 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 2]));
      const __m128d v3 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 3]));
      _mm_storeu_pd(pwd + 2 * (i + 0), v0);
      _mm_storeu_pd(pwd + 2 * (i + 1), v1);
      _mm_storeu_pd(pwd + 2 * (i + 2), v2);
      _mm_storeu_pd(pwd + 2 * (i + 3), v3);
    }
  } else {
    for (; i <= ngpts - 20; i += 4) {
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 16]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 17]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 18]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 19]), _MM_HINT_T0);
      const __m128d v0 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 0]);
      const __m128d v1 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 1]);
      const __m128d v2 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 2]);
      const __m128d v3 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 3]);
      _mm_storeu_pd(pwd + 2 * (i + 0), v0);
      _mm_storeu_pd(pwd + 2 * (i + 1), v1);
      _mm_storeu_pd(pwd + 2 * (i + 2), v2);
      _mm_storeu_pd(pwd + 2 * (i + 3), v3);
    }
    for (; i <= ngpts - 4; i += 4) {
      const __m128d v0 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 0]);
      const __m128d v1 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 1]);
      const __m128d v2 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 2]);
      const __m128d v3 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 3]);
      _mm_storeu_pd(pwd + 2 * (i + 0), v0);
      _mm_storeu_pd(pwd + 2 * (i + 1), v1);
      _mm_storeu_pd(pwd + 2 * (i + 2), v2);
      _mm_storeu_pd(pwd + 2 * (i + 3), v3);
    }
  }
#endif
  if (has_scale) {
    for (; i < ngpts; i++) {
      double v[2];
      memcpy(v, cd + 2 * (int64_t)gmap[i], sizeof(v));
      v[0] = scale * v[0];
      v[1] = scale * v[1];
      memcpy(pwd + 2 * i, v, sizeof(v));
    }
  } else {
    for (; i < ngpts; i++) {
      memcpy(pwd + 2 * i, cd + 2 * (int64_t)gmap[i], 2 * sizeof(double));
    }
  }
}

/*******************************************************************************
 * \brief Scatter 1D complex G-space coefficients to 0-based ray map:
 *          c[gmap[i]] = [scale *] [CONJG(] pw[i] [)]
 *        Uses 4x-unrolled 128-bit loads/stores (never split-complex vscatterqpd).
 ******************************************************************************/
void cp2k_pw_scatter_map_c1d(const int64_t ngpts, const int *restrict gmap,
                             const double _Complex *restrict pw,
                             double _Complex *restrict c, const int negative,
                             const int has_scale, const double scale) {
  if (ngpts <= 0) {
    return;
  }
  const double *pwd = (const double *)pw;
  double *cd = (double *)c;
  int64_t i = 0;
#if defined(__SSE2__)
  if (!negative) {
    if (has_scale) {
      const __m128d vscale = _mm_set1_pd(scale);
      for (; i <= ngpts - 28; i += 4) {
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 24], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 25], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 26], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 27], 1, 3);
        const __m128d v0 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 0)));
        const __m128d v1 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 1)));
        const __m128d v2 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 2)));
        const __m128d v3 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 3)));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
      for (; i <= ngpts - 4; i += 4) {
        const __m128d v0 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 0)));
        const __m128d v1 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 1)));
        const __m128d v2 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 2)));
        const __m128d v3 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 3)));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
    } else {
      for (; i <= ngpts - 28; i += 4) {
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 24], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 25], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 26], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 27], 1, 3);
        const __m128d v0 = _mm_loadu_pd(pwd + 2 * (i + 0));
        const __m128d v1 = _mm_loadu_pd(pwd + 2 * (i + 1));
        const __m128d v2 = _mm_loadu_pd(pwd + 2 * (i + 2));
        const __m128d v3 = _mm_loadu_pd(pwd + 2 * (i + 3));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
      for (; i <= ngpts - 4; i += 4) {
        const __m128d v0 = _mm_loadu_pd(pwd + 2 * (i + 0));
        const __m128d v1 = _mm_loadu_pd(pwd + 2 * (i + 1));
        const __m128d v2 = _mm_loadu_pd(pwd + 2 * (i + 2));
        const __m128d v3 = _mm_loadu_pd(pwd + 2 * (i + 3));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
    }
  } else {
    const __m128d conj_mask = _mm_setr_pd(0.0, -0.0);
    if (has_scale) {
      const __m128d vscale = _mm_set1_pd(scale);
      for (; i <= ngpts - 28; i += 4) {
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 24], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 25], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 26], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 27], 1, 3);
        const __m128d v0 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 0)), conj_mask));
        const __m128d v1 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 1)), conj_mask));
        const __m128d v2 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 2)), conj_mask));
        const __m128d v3 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 3)), conj_mask));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
      for (; i <= ngpts - 4; i += 4) {
        const __m128d v0 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 0)), conj_mask));
        const __m128d v1 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 1)), conj_mask));
        const __m128d v2 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 2)), conj_mask));
        const __m128d v3 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 3)), conj_mask));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
    } else {
      for (; i <= ngpts - 28; i += 4) {
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 24], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 25], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 26], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 27], 1, 3);
        const __m128d v0 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 0)), conj_mask);
        const __m128d v1 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 1)), conj_mask);
        const __m128d v2 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 2)), conj_mask);
        const __m128d v3 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 3)), conj_mask);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
      for (; i <= ngpts - 4; i += 4) {
        const __m128d v0 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 0)), conj_mask);
        const __m128d v1 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 1)), conj_mask);
        const __m128d v2 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 2)), conj_mask);
        const __m128d v3 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 3)), conj_mask);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
    }
  }
#endif
  for (; i < ngpts; i++) {
    double v[2];
    memcpy(v, pwd + 2 * i, sizeof(v));
    if (negative) {
      v[1] = -v[1];
    }
    if (has_scale) {
      v[0] = scale * v[0];
      v[1] = scale * v[1];
    }
    memcpy(cd + 2 * (int64_t)gmap[i], v, sizeof(v));
  }
}

/*******************************************************************************
 * \brief Scatter one tile of rays into a yz plane using 1-based yz_lin offsets:
 *          tb_plane[yz_lin[k] - 1] = rr_seg[k]  for 0 <= k < len.
 *        Uses memcpy when strictly_increasing and contiguous, else 4x-unrolled
 *        128-bit moves (never split-complex vscatterqpd).
 ******************************************************************************/
void cp2k_rays_to_yz_tile_dp(const int64_t len, const int *restrict yz_lin,
                             const double _Complex *restrict rr_seg,
                             double _Complex *restrict tb_plane,
                             const int strictly_increasing) {
  if (len <= 0) {
    return;
  }
  if (strictly_increasing &&
      ((int64_t)yz_lin[len - 1] - (int64_t)yz_lin[0] == len - 1)) {
    memcpy(tb_plane + ((int64_t)yz_lin[0] - 1), rr_seg,
           (size_t)len * sizeof(double _Complex));
    return;
  }
  const double *src = (const double *)rr_seg;
  double *dst = (double *)tb_plane;
  int64_t k = 0;
#if defined(__SSE2__)
  for (; k <= len - 4; k += 4) {
    const __m128d v0 = _mm_loadu_pd(src + 2 * (k + 0));
    const __m128d v1 = _mm_loadu_pd(src + 2 * (k + 1));
    const __m128d v2 = _mm_loadu_pd(src + 2 * (k + 2));
    const __m128d v3 = _mm_loadu_pd(src + 2 * (k + 3));
    _mm_storeu_pd(dst + 2 * ((int64_t)yz_lin[k + 0] - 1), v0);
    _mm_storeu_pd(dst + 2 * ((int64_t)yz_lin[k + 1] - 1), v1);
    _mm_storeu_pd(dst + 2 * ((int64_t)yz_lin[k + 2] - 1), v2);
    _mm_storeu_pd(dst + 2 * ((int64_t)yz_lin[k + 3] - 1), v3);
  }
#endif
  for (; k < len; k++) {
    memcpy(dst + 2 * ((int64_t)yz_lin[k] - 1), src + 2 * k, 2 * sizeof(double));
  }
}

/*******************************************************************************
 * \brief Gather one tile of rays from a yz plane using 1-based yz_lin offsets:
 *          rr_seg[k] = tb_plane[yz_lin[k] - 1]  for 0 <= k < len.
 *        Uses memcpy when strictly_increasing and contiguous, else 4x-unrolled
 *        128-bit moves (never split-complex vgatherqpd).
 ******************************************************************************/
void cp2k_yz_to_rays_tile_dp(const int64_t len, const int *restrict yz_lin,
                             const double _Complex *restrict tb_plane,
                             double _Complex *restrict rr_seg,
                             const int strictly_increasing) {
  if (len <= 0) {
    return;
  }
  if (strictly_increasing &&
      ((int64_t)yz_lin[len - 1] - (int64_t)yz_lin[0] == len - 1)) {
    memcpy(rr_seg, tb_plane + ((int64_t)yz_lin[0] - 1),
           (size_t)len * sizeof(double _Complex));
    return;
  }
  const double *src = (const double *)tb_plane;
  double *dst = (double *)rr_seg;
  int64_t k = 0;
#if defined(__SSE2__)
  for (; k <= len - 4; k += 4) {
    const __m128d v0 = _mm_loadu_pd(src + 2 * ((int64_t)yz_lin[k + 0] - 1));
    const __m128d v1 = _mm_loadu_pd(src + 2 * ((int64_t)yz_lin[k + 1] - 1));
    const __m128d v2 = _mm_loadu_pd(src + 2 * ((int64_t)yz_lin[k + 2] - 1));
    const __m128d v3 = _mm_loadu_pd(src + 2 * ((int64_t)yz_lin[k + 3] - 1));
    _mm_storeu_pd(dst + 2 * (k + 0), v0);
    _mm_storeu_pd(dst + 2 * (k + 1), v1);
    _mm_storeu_pd(dst + 2 * (k + 2), v2);
    _mm_storeu_pd(dst + 2 * (k + 3), v3);
  }
#endif
  for (; k < len; k++) {
    memcpy(dst + 2 * k, src + 2 * ((int64_t)yz_lin[k] - 1), 2 * sizeof(double));
  }
}

static int cp2k_effective_access(const char *path, const int mode) {
#if defined(AT_EACCESS) && defined(AT_FDCWD)
  return faccessat(AT_FDCWD, path, mode, AT_EACCESS);
#else
  return access(path, mode);
#endif
}

/*******************************************************************************
 * \brief Check whether path can be opened for writing without creating it.
 ******************************************************************************/
int cp2k_path_can_write(const char *path) {
  if (path == NULL || path[0] == '\0') {
    return 0;
  }

  size_t cur_len = strlen(path);
  char *cur = (char *)malloc(cur_len + 1);
  if (cur == NULL) {
    return 0;
  }
  memcpy(cur, path, cur_len + 1);

  int ok = 0;
  const int max_hops = 40;
  for (int hop = 0; hop <= max_hops; hop++) {
    cur_len = strlen(cur);
    if (cur_len == 0 || cur[cur_len - 1] == '/') {
      ok = 0;
      break;
    }

    struct stat st;
    if (lstat(cur, &st) == 0) {
      if (S_ISLNK(st.st_mode)) {
        if (hop == max_hops) {
          ok = 0;
          break;
        }
        size_t cap = (st.st_size > 0 && (size_t)st.st_size < (size_t)65536)
                         ? ((size_t)st.st_size + 2)
                         : (size_t)256;
        char *link_buf = NULL;
        ssize_t nread = -1;
        for (;;) {
          char *tmp = (char *)realloc(link_buf, cap);
          if (tmp == NULL) {
            free(link_buf);
            link_buf = NULL;
            break;
          }
          link_buf = tmp;
          nread = readlink(cur, link_buf, cap - 1);
          if (nread < 0) {
            free(link_buf);
            link_buf = NULL;
            break;
          }
          if ((size_t)nread < cap - 1) {
            link_buf[nread] = '\0';
            break;
          }
          if (cap > ((size_t)1 << 20)) {
            free(link_buf);
            link_buf = NULL;
            break;
          }
          cap *= 2;
        }
        if (link_buf == NULL || nread == 0) {
          free(link_buf);
          ok = 0;
          break;
        }

        char *next = NULL;
        if (link_buf[0] == '/') {
          next = link_buf;
        } else {
          const char *slash = strrchr(cur, '/');
          if (slash == NULL) {
            next = link_buf;
          } else {
            const size_t prefix_len = (size_t)(slash - cur) + 1;
            const size_t target_len = (size_t)nread;
            next = (char *)malloc(prefix_len + target_len + 1);
            if (next != NULL) {
              memcpy(next, cur, prefix_len);
              memcpy(next + prefix_len, link_buf, target_len + 1);
            }
            free(link_buf);
          }
        }
        if (next == NULL) {
          ok = 0;
          break;
        }
        free(cur);
        cur = next;
        continue;
      }

      if (S_ISDIR(st.st_mode)) {
        ok = 0;
      } else {
        ok = (cp2k_effective_access(cur, W_OK) == 0) ? 1 : 0;
      }
      break;
    }

    if (errno != ENOENT) {
      ok = 0;
      break;
    }

    const char *slash = strrchr(cur, '/');
    const char *dir = ".";
    char *dir_buf = NULL;
    if (slash != NULL) {
      if (slash == cur) {
        dir = "/";
      } else {
        const size_t dir_len = (size_t)(slash - cur);
        dir_buf = (char *)malloc(dir_len + 1);
        if (dir_buf == NULL) {
          ok = 0;
          break;
        }
        memcpy(dir_buf, cur, dir_len);
        dir_buf[dir_len] = '\0';
        dir = dir_buf;
      }
    }

    struct stat dst;
    ok = (stat(dir, &dst) == 0 && S_ISDIR(dst.st_mode) &&
          cp2k_effective_access(dir, W_OK | X_OK) == 0)
             ? 1
             : 0;
    free(dir_buf);
    break;
  }

  free(cur);
  return ok;
}

// EOF
