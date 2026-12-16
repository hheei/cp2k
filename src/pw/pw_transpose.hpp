/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Cache-Blocked 2D FP64 / C128 Butterfly Transpose Primitives    */
/*----------------------------------------------------------------------------*/
#ifndef PW_TRANSPOSE_HPP
#define PW_TRANSPOSE_HPP

#include <algorithm>
#include <cstdint>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace cp2k::pw {

namespace detail {

#if defined(__AVX512F__)

// Core 8x8 FP64 in-register transpose (24 ZMM shuffle/unpack insns, 0 const loads).
[[gnu::always_inline]] inline void
transpose_8x8_zmm(__m512d &r0, __m512d &r1, __m512d &r2, __m512d &r3,
                  __m512d &r4, __m512d &r5, __m512d &r6, __m512d &r7) noexcept {
  const __m512d t0 = _mm512_unpacklo_pd(r0, r1);
  const __m512d t1 = _mm512_unpackhi_pd(r0, r1);
  const __m512d t2 = _mm512_unpacklo_pd(r2, r3);
  const __m512d t3 = _mm512_unpackhi_pd(r2, r3);
  const __m512d t4 = _mm512_unpacklo_pd(r4, r5);
  const __m512d t5 = _mm512_unpackhi_pd(r4, r5);
  const __m512d t6 = _mm512_unpacklo_pd(r6, r7);
  const __m512d t7 = _mm512_unpackhi_pd(r6, r7);

  const __m512d s0 = _mm512_shuffle_f64x2(t0, t2, 0x44);
  const __m512d s1 = _mm512_shuffle_f64x2(t1, t3, 0x44);
  const __m512d s2 = _mm512_shuffle_f64x2(t0, t2, 0xee);
  const __m512d s3 = _mm512_shuffle_f64x2(t1, t3, 0xee);
  const __m512d s4 = _mm512_shuffle_f64x2(t4, t6, 0x44);
  const __m512d s5 = _mm512_shuffle_f64x2(t5, t7, 0x44);
  const __m512d s6 = _mm512_shuffle_f64x2(t4, t6, 0xee);
  const __m512d s7 = _mm512_shuffle_f64x2(t5, t7, 0xee);

  r0 = _mm512_shuffle_f64x2(s0, s4, 0x88);
  r1 = _mm512_shuffle_f64x2(s1, s5, 0x88);
  r2 = _mm512_shuffle_f64x2(s0, s4, 0xdd);
  r3 = _mm512_shuffle_f64x2(s1, s5, 0xdd);
  r4 = _mm512_shuffle_f64x2(s2, s6, 0x88);
  r5 = _mm512_shuffle_f64x2(s3, s7, 0x88);
  r6 = _mm512_shuffle_f64x2(s2, s6, 0xdd);
  r7 = _mm512_shuffle_f64x2(s3, s7, 0xdd);
}

// Core 4x4 complex<double> (128-bit lanes) in-register transpose (8 ZMM shuffles).
[[gnu::always_inline]] inline void
transpose_4x4_c128_zmm(__m512d &r0, __m512d &r1, __m512d &r2,
                       __m512d &r3) noexcept {
  const __m512d t0 = _mm512_shuffle_f64x2(r0, r1, 0x44);
  const __m512d t1 = _mm512_shuffle_f64x2(r0, r1, 0xee);
  const __m512d t2 = _mm512_shuffle_f64x2(r2, r3, 0x44);
  const __m512d t3 = _mm512_shuffle_f64x2(r2, r3, 0xee);

  r0 = _mm512_shuffle_f64x2(t0, t2, 0x88);
  r1 = _mm512_shuffle_f64x2(t0, t2, 0xdd);
  r2 = _mm512_shuffle_f64x2(t1, t3, 0x88);
  r3 = _mm512_shuffle_f64x2(t1, t3, 0xdd);
}

[[gnu::always_inline]] inline __m512d
pack_pair4_vals_to_zmm(__m256d va, __m256d vb) noexcept {
  const __m256d lo = _mm256_unpacklo_pd(va, vb);
  const __m256d hi = _mm256_unpackhi_pd(va, vb);
  const __m256d c01 = _mm256_permute2f128_pd(lo, hi, 0x20);
  const __m256d c23 = _mm256_permute2f128_pd(lo, hi, 0x31);
  return _mm512_insertf64x4(_mm512_castpd256_pd512(c01), c23, 1);
}

template <bool AddMode>
[[gnu::always_inline]] inline void
store_zmm_to_pair4(__m512d z, double *__restrict__ a4,
                   double *__restrict__ b4) noexcept {
  const __m512i idx = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
  const __m512d ab = _mm512_permutexvar_pd(idx, z);
  __m256d va = _mm512_castpd512_pd256(ab);
  __m256d vb = _mm512_extractf64x4_pd(ab, 1);
  if constexpr (AddMode) {
    va = _mm256_add_pd(_mm256_loadu_pd(a4), va);
    vb = _mm256_add_pd(_mm256_loadu_pd(b4), vb);
  }
  _mm256_storeu_pd(a4, va);
  _mm256_storeu_pd(b4, vb);
}

#elif defined(__AVX2__)

[[gnu::always_inline]] inline void
transpose_4x4_ymm(__m256d &r0, __m256d &r1, __m256d &r2, __m256d &r3) noexcept {
  const __m256d t0 = _mm256_unpacklo_pd(r0, r1);
  const __m256d t1 = _mm256_unpackhi_pd(r0, r1);
  const __m256d t2 = _mm256_unpacklo_pd(r2, r3);
  const __m256d t3 = _mm256_unpackhi_pd(r2, r3);
  r0 = _mm256_permute2f128_pd(t0, t2, 0x20);
  r1 = _mm256_permute2f128_pd(t1, t3, 0x20);
  r2 = _mm256_permute2f128_pd(t0, t2, 0x31);
  r3 = _mm256_permute2f128_pd(t1, t3, 0x31);
}

[[gnu::always_inline]] inline void
transpose_2x2_c128_ymm(__m256d &r0, __m256d &r1) noexcept {
  const __m256d t0 = _mm256_permute2f128_pd(r0, r1, 0x20);
  const __m256d t1 = _mm256_permute2f128_pd(r0, r1, 0x31);
  r0 = t0;
  r1 = t1;
}

#endif

template <bool HasSrc2, bool AddDst>
inline void pw_transpose_f64_2d_impl(int64_t nrows, int64_t ncols,
                                     const double *__restrict__ src1,
                                     const double *__restrict__ src2,
                                     int64_t sld, double *__restrict__ dst,
                                     int64_t dld) noexcept {
  auto load_scalar = [&](int64_t off) noexcept -> double {
    if constexpr (HasSrc2)
      return src1[off] + src2[off];
    else
      return src1[off];
  };
  auto store_scalar = [&](int64_t doff, double val) noexcept {
    if constexpr (AddDst)
      dst[doff] += val;
    else
      dst[doff] = val;
  };

#if defined(__AVX512F__)
  constexpr int64_t kW = 8;
#elif defined(__AVX2__)
  constexpr int64_t kW = 4;
#else
  constexpr int64_t kW = 1;
#endif

  for (int64_t c0 = 0; c0 < ncols; c0 += 16) {
    const int64_t nc = std::min<int64_t>(ncols - c0, 16);
    const int64_t c_vec_end = (kW > 1) ? (nc / kW) * kW : 0;
    for (int64_t r0 = 0; r0 < nrows; r0 += 16) {
      const int64_t nr = std::min<int64_t>(nrows - r0, 16);
      const int64_t r_vec_end = (kW > 1) ? (nr / kW) * kW : 0;

      for (int64_t c = 0; c < c_vec_end; c += kW) {
        const int64_t co = c0 + c;
        const int64_t sc0 = co * sld;

#if defined(__AVX512F__)
        for (int64_t r = 0; r < r_vec_end; r += 8) {
          const int64_t ro = r0 + r;
          auto load_row = [&](int64_t k) noexcept -> __m512d {
            const int64_t off = sc0 + k * sld + ro;
            __m512d v = _mm512_loadu_pd(src1 + off);
            if constexpr (HasSrc2)
              v = _mm512_add_pd(v, _mm512_loadu_pd(src2 + off));
            return v;
          };
          __m512d v0 = load_row(0), v1 = load_row(1), v2 = load_row(2),
                  v3 = load_row(3);
          __m512d v4 = load_row(4), v5 = load_row(5), v6 = load_row(6),
                  v7 = load_row(7);
          transpose_8x8_zmm(v0, v1, v2, v3, v4, v5, v6, v7);
          const int64_t dp0 = ro * dld + co;
          auto store_col = [&](int64_t k, __m512d col) noexcept {
            const int64_t doff = dp0 + k * dld;
            if constexpr (AddDst)
              _mm512_storeu_pd(dst + doff,
                               _mm512_add_pd(_mm512_loadu_pd(dst + doff), col));
            else
              _mm512_storeu_pd(dst + doff, col);
          };
          store_col(0, v0);
          store_col(1, v1);
          store_col(2, v2);
          store_col(3, v3);
          store_col(4, v4);
          store_col(5, v5);
          store_col(6, v6);
          store_col(7, v7);
        }
#elif defined(__AVX2__)
        for (int64_t r = 0; r < r_vec_end; r += 4) {
          const int64_t ro = r0 + r;
          auto load_row = [&](int64_t k) noexcept -> __m256d {
            const int64_t off = sc0 + k * sld + ro;
            __m256d v = _mm256_loadu_pd(src1 + off);
            if constexpr (HasSrc2)
              v = _mm256_add_pd(v, _mm256_loadu_pd(src2 + off));
            return v;
          };
          __m256d v0 = load_row(0), v1 = load_row(1), v2 = load_row(2),
                  v3 = load_row(3);
          transpose_4x4_ymm(v0, v1, v2, v3);
          const int64_t dp0 = ro * dld + co;
          auto store_col = [&](int64_t k, __m256d col) noexcept {
            const int64_t doff = dp0 + k * dld;
            if constexpr (AddDst)
              _mm256_storeu_pd(dst + doff,
                               _mm256_add_pd(_mm256_loadu_pd(dst + doff), col));
            else
              _mm256_storeu_pd(dst + doff, col);
          };
          store_col(0, v0);
          store_col(1, v1);
          store_col(2, v2);
          store_col(3, v3);
        }
#endif
        for (int64_t r = r_vec_end; r < nr; ++r) {
          const int64_t ro = r0 + r;
          const int64_t dp = ro * dld + co;
          for (int64_t k = 0; k < kW; ++k)
            store_scalar(dp + k, load_scalar(sc0 + k * sld + ro));
        }
      }

      for (int64_t c = c_vec_end; c < nc; ++c) {
        const int64_t co = c0 + c;
        const int64_t sc = co * sld;
        for (int64_t r = 0; r < nr; ++r) {
          const int64_t ro = r0 + r;
          store_scalar(ro * dld + co, load_scalar(sc + ro));
        }
      }
    }
  }
}

} // namespace detail

inline void pw_transpose_f64_2d(int64_t nrows, int64_t ncols,
                                const double *__restrict__ src1,
                                const double *__restrict__ src2,
                                int32_t has_src2, int64_t sld,
                                double *__restrict__ dst, int64_t dld,
                                int32_t add_dst) noexcept {
  if (nrows <= 0 || ncols <= 0)
    return;
  if (has_src2 != 0) {
    if (add_dst != 0)
      detail::pw_transpose_f64_2d_impl<true, true>(nrows, ncols, src1, src2,
                                                   sld, dst, dld);
    else
      detail::pw_transpose_f64_2d_impl<true, false>(nrows, ncols, src1, src2,
                                                    sld, dst, dld);
  } else {
    if (add_dst != 0)
      detail::pw_transpose_f64_2d_impl<false, true>(nrows, ncols, src1, src2,
                                                    sld, dst, dld);
    else
      detail::pw_transpose_f64_2d_impl<false, false>(nrows, ncols, src1, src2,
                                                     sld, dst, dld);
  }
}

inline void pw_transpose_c128_2d(int64_t nrows, int64_t ncols,
                                 const double *__restrict__ src, int64_t sld,
                                 double *__restrict__ dst,
                                 int64_t dld) noexcept {
  if (nrows <= 0 || ncols <= 0)
    return;
  const int64_t sld2 = 2 * sld;
  const int64_t dld2 = 2 * dld;

#if defined(__AVX512F__)
  constexpr int64_t kW = 4;
#elif defined(__AVX2__)
  constexpr int64_t kW = 2;
#else
  constexpr int64_t kW = 1;
#endif

  for (int64_t c0 = 0; c0 < ncols; c0 += 16) {
    const int64_t nc = std::min<int64_t>(ncols - c0, 16);
    const int64_t c_vec_end = (kW > 1) ? (nc / kW) * kW : 0;
    for (int64_t r0 = 0; r0 < nrows; r0 += 16) {
      const int64_t nr = std::min<int64_t>(nrows - r0, 16);
      const int64_t r_vec_end = (kW > 1) ? (nr / kW) * kW : 0;

      for (int64_t c = 0; c < c_vec_end; c += kW) {
        const int64_t co = c0 + c;
        const int64_t sc0 = co * sld2;

#if defined(__AVX512F__)
        for (int64_t r = 0; r < r_vec_end; r += 4) {
          const int64_t ro = r0 + r;
          const int64_t ro2 = 2 * ro;
          __m512d v0 = _mm512_loadu_pd(src + sc0 + 0 * sld2 + ro2);
          __m512d v1 = _mm512_loadu_pd(src + sc0 + 1 * sld2 + ro2);
          __m512d v2 = _mm512_loadu_pd(src + sc0 + 2 * sld2 + ro2);
          __m512d v3 = _mm512_loadu_pd(src + sc0 + 3 * sld2 + ro2);
          detail::transpose_4x4_c128_zmm(v0, v1, v2, v3);
          const int64_t dp0 = ro * dld2 + 2 * co;
          _mm512_storeu_pd(dst + dp0 + 0 * dld2, v0);
          _mm512_storeu_pd(dst + dp0 + 1 * dld2, v1);
          _mm512_storeu_pd(dst + dp0 + 2 * dld2, v2);
          _mm512_storeu_pd(dst + dp0 + 3 * dld2, v3);
        }
#elif defined(__AVX2__)
        for (int64_t r = 0; r < r_vec_end; r += 2) {
          const int64_t ro = r0 + r;
          const int64_t ro2 = 2 * ro;
          __m256d v0 = _mm256_loadu_pd(src + sc0 + 0 * sld2 + ro2);
          __m256d v1 = _mm256_loadu_pd(src + sc0 + 1 * sld2 + ro2);
          detail::transpose_2x2_c128_ymm(v0, v1);
          const int64_t dp0 = ro * dld2 + 2 * co;
          _mm256_storeu_pd(dst + dp0 + 0 * dld2, v0);
          _mm256_storeu_pd(dst + dp0 + 1 * dld2, v1);
        }
#endif
        for (int64_t r = r_vec_end; r < nr; ++r) {
          const int64_t ro = r0 + r;
          const int64_t ro2 = 2 * ro;
          const int64_t dp = ro * dld2 + 2 * co;
          for (int64_t k = 0; k < kW; ++k) {
            const int64_t soff = sc0 + k * sld2 + ro2;
            const int64_t doff = dp + 2 * k;
            dst[doff + 0] = src[soff + 0];
            dst[doff + 1] = src[soff + 1];
          }
        }
      }

      for (int64_t c = c_vec_end; c < nc; ++c) {
        const int64_t co = c0 + c;
        const int64_t sc = co * sld2;
        const int64_t co2 = 2 * co;
        for (int64_t r = 0; r < nr; ++r) {
          const int64_t ro = r0 + r;
          const int64_t soff = sc + 2 * ro;
          const int64_t doff = ro * dld2 + co2;
          dst[doff + 0] = src[soff + 0];
          dst[doff + 1] = src[soff + 1];
        }
      }
    }
  }
}

} // namespace cp2k::pw

#endif // PW_TRANSPOSE_HPP
