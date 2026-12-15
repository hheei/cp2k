/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Shared Evidence-Justified SIMD Transpose Primitives for PW Plane FFTs     */
/*                                                                            */
/*  Zen 5 empirical micro-probes showed MLIR linalg.transpose emits ~4x more  */
/*  instructions (40 vpmovsxbq const loads on 8x8 f64; XMM scalar fallback on */
/*  4x4 c128) than the single 24-insn / 8-insn ZMM shuffle network below.     */
/*  Consolidated here ONCE with portable fallback for non-AVX-512 targets.    */
/*----------------------------------------------------------------------------*/
#ifndef PW_SIMD_TRANSPOSE_HPP
#define PW_SIMD_TRANSPOSE_HPP

#include <cmath>
#include <cstdint>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace cp2k::pw::simd {

#if defined(__AVX512F__)

/* Core 8x8 FP64 in-register transpose (24 ZMM shuffle/unpack insns, 0 const
 * loads). */
inline void transpose_8x8_zmm(__m512d &r0, __m512d &r1, __m512d &r2,
                              __m512d &r3, __m512d &r4, __m512d &r5,
                              __m512d &r6, __m512d &r7) noexcept {
  const __m512d t0 = _mm512_unpacklo_pd(r0, r1),
                t1 = _mm512_unpackhi_pd(r0, r1);
  const __m512d t2 = _mm512_unpacklo_pd(r2, r3),
                t3 = _mm512_unpackhi_pd(r2, r3);
  const __m512d t4 = _mm512_unpacklo_pd(r4, r5),
                t5 = _mm512_unpackhi_pd(r4, r5);
  const __m512d t6 = _mm512_unpacklo_pd(r6, r7),
                t7 = _mm512_unpackhi_pd(r6, r7);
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

/* Core 4x4 complex<double> (128-bit lanes) in-register transpose (8 ZMM
 * shuffles). */
inline void transpose_4x4_c128_zmm(__m512d &r0, __m512d &r1, __m512d &r2,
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

inline void transpose_8x8_gather_pd(const double *src, int64_t row_stride,
                                    double *const dst[8],
                                    int64_t off) noexcept {
  __m512d r0 = _mm512_loadu_pd(src + 0 * row_stride);
  __m512d r1 = _mm512_loadu_pd(src + 1 * row_stride);
  __m512d r2 = _mm512_loadu_pd(src + 2 * row_stride);
  __m512d r3 = _mm512_loadu_pd(src + 3 * row_stride);
  __m512d r4 = _mm512_loadu_pd(src + 4 * row_stride);
  __m512d r5 = _mm512_loadu_pd(src + 5 * row_stride);
  __m512d r6 = _mm512_loadu_pd(src + 6 * row_stride);
  __m512d r7 = _mm512_loadu_pd(src + 7 * row_stride);
  transpose_8x8_zmm(r0, r1, r2, r3, r4, r5, r6, r7);
  _mm512_storeu_pd(dst[0] + off, r0);
  _mm512_storeu_pd(dst[1] + off, r1);
  _mm512_storeu_pd(dst[2] + off, r2);
  _mm512_storeu_pd(dst[3] + off, r3);
  _mm512_storeu_pd(dst[4] + off, r4);
  _mm512_storeu_pd(dst[5] + off, r5);
  _mm512_storeu_pd(dst[6] + off, r6);
  _mm512_storeu_pd(dst[7] + off, r7);
}

inline void transpose_8x8_scatter_pd(double *const src[8], int64_t off,
                                     double *dst, int64_t row_stride) noexcept {
  __m512d r0 = _mm512_loadu_pd(src[0] + off);
  __m512d r1 = _mm512_loadu_pd(src[1] + off);
  __m512d r2 = _mm512_loadu_pd(src[2] + off);
  __m512d r3 = _mm512_loadu_pd(src[3] + off);
  __m512d r4 = _mm512_loadu_pd(src[4] + off);
  __m512d r5 = _mm512_loadu_pd(src[5] + off);
  __m512d r6 = _mm512_loadu_pd(src[6] + off);
  __m512d r7 = _mm512_loadu_pd(src[7] + off);
  transpose_8x8_zmm(r0, r1, r2, r3, r4, r5, r6, r7);
  _mm512_storeu_pd(dst + 0 * row_stride, r0);
  _mm512_storeu_pd(dst + 1 * row_stride, r1);
  _mm512_storeu_pd(dst + 2 * row_stride, r2);
  _mm512_storeu_pd(dst + 3 * row_stride, r3);
  _mm512_storeu_pd(dst + 4 * row_stride, r4);
  _mm512_storeu_pd(dst + 5 * row_stride, r5);
  _mm512_storeu_pd(dst + 6 * row_stride, r6);
  _mm512_storeu_pd(dst + 7 * row_stride, r7);
}

inline void transpose_8x8_scatter_scale_pd(double *const src[8], int64_t off,
                                           double scale, double *dst,
                                           int64_t row_stride) noexcept {
  const __m512d vs = _mm512_set1_pd(scale);
  __m512d r0 = _mm512_loadu_pd(src[0] + off);
  __m512d r1 = _mm512_loadu_pd(src[1] + off);
  __m512d r2 = _mm512_loadu_pd(src[2] + off);
  __m512d r3 = _mm512_loadu_pd(src[3] + off);
  __m512d r4 = _mm512_loadu_pd(src[4] + off);
  __m512d r5 = _mm512_loadu_pd(src[5] + off);
  __m512d r6 = _mm512_loadu_pd(src[6] + off);
  __m512d r7 = _mm512_loadu_pd(src[7] + off);
  transpose_8x8_zmm(r0, r1, r2, r3, r4, r5, r6, r7);
  _mm512_storeu_pd(dst + 0 * row_stride, _mm512_mul_pd(r0, vs));
  _mm512_storeu_pd(dst + 1 * row_stride, _mm512_mul_pd(r1, vs));
  _mm512_storeu_pd(dst + 2 * row_stride, _mm512_mul_pd(r2, vs));
  _mm512_storeu_pd(dst + 3 * row_stride, _mm512_mul_pd(r3, vs));
  _mm512_storeu_pd(dst + 4 * row_stride, _mm512_mul_pd(r4, vs));
  _mm512_storeu_pd(dst + 5 * row_stride, _mm512_mul_pd(r5, vs));
  _mm512_storeu_pd(dst + 6 * row_stride, _mm512_mul_pd(r6, vs));
  _mm512_storeu_pd(dst + 7 * row_stride, _mm512_mul_pd(r7, vs));
}

inline void transpose_4x4_store_cd(__m512d r0, __m512d r1, __m512d r2,
                                   __m512d r3, double *const dst[4],
                                   int64_t off_d) noexcept {
  transpose_4x4_c128_zmm(r0, r1, r2, r3);
  _mm512_storeu_pd(dst[0] + off_d, r0);
  _mm512_storeu_pd(dst[1] + off_d, r1);
  _mm512_storeu_pd(dst[2] + off_d, r2);
  _mm512_storeu_pd(dst[3] + off_d, r3);
}

inline void transpose_4x4_gather_cd(const double *src, int64_t row_stride_d,
                                    double *const dst[4],
                                    int64_t off_d) noexcept {
  transpose_4x4_store_cd(_mm512_loadu_pd(src + 0 * row_stride_d),
                         _mm512_loadu_pd(src + 1 * row_stride_d),
                         _mm512_loadu_pd(src + 2 * row_stride_d),
                         _mm512_loadu_pd(src + 3 * row_stride_d), dst, off_d);
}

inline void transpose_4x4_scatter_cd(double *const src[4], int64_t off_d,
                                     double *dst,
                                     int64_t row_stride_d) noexcept {
  __m512d r0 = _mm512_loadu_pd(src[0] + off_d);
  __m512d r1 = _mm512_loadu_pd(src[1] + off_d);
  __m512d r2 = _mm512_loadu_pd(src[2] + off_d);
  __m512d r3 = _mm512_loadu_pd(src[3] + off_d);
  transpose_4x4_c128_zmm(r0, r1, r2, r3);
  _mm512_storeu_pd(dst + 0 * row_stride_d, r0);
  _mm512_storeu_pd(dst + 1 * row_stride_d, r1);
  _mm512_storeu_pd(dst + 2 * row_stride_d, r2);
  _mm512_storeu_pd(dst + 3 * row_stride_d, r3);
}

inline __m512d pack_pair4_vals_to_zmm(__m256d va, __m256d vb) noexcept {
  const __m256d lo = _mm256_unpacklo_pd(va, vb);
  const __m256d hi = _mm256_unpackhi_pd(va, vb);
  const __m256d c01 = _mm256_permute2f128_pd(lo, hi, 0x20);
  const __m256d c23 = _mm256_permute2f128_pd(lo, hi, 0x31);
  return _mm512_insertf64x4(_mm512_castpd256_pd512(c01), c23, 1);
}

inline void store_zmm_to_pair4(__m512d z, double *a4, double *b4,
                               bool add_mode) noexcept {
  const __m512i idx = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
  const __m512d ab = _mm512_permutexvar_pd(idx, z);
  __m256d va = _mm512_castpd512_pd256(ab);
  __m256d vb = _mm512_extractf64x4_pd(ab, 1);
  if (add_mode) {
    va = _mm256_add_pd(_mm256_loadu_pd(a4), va);
    vb = _mm256_add_pd(_mm256_loadu_pd(b4), vb);
  }
  _mm256_storeu_pd(a4, va);
  _mm256_storeu_pd(b4, vb);
}
#endif /* __AVX512F__ */

/* Gather BChunk complex rays from strided sb[ix * pitch + r0 + b] -> xa[b * nx
 * + ix]. */
template <int BChunk>
inline void gather_x_rays_cd(const double *sb, int32_t nx, int32_t pitch,
                             int64_t r0, double *xa) noexcept {
#if defined(__AVX512F__)
  static_assert(BChunk % 4 == 0);
  for (int b = 0; b < BChunk; b += 4) {
    double *dsts[4];
    for (int k = 0; k < 4; ++k)
      dsts[k] = xa + 2LL * (b + k) * nx;
    int32_t ix = 0;
    for (; ix + 4 <= nx; ix += 4) {
      transpose_4x4_gather_cd(
          sb + 2LL * (static_cast<int64_t>(ix) * pitch + r0 + b), 2LL * pitch,
          dsts, 2LL * ix);
    }
    for (; ix < nx; ++ix) {
      const double *row =
          sb + 2LL * (static_cast<int64_t>(ix) * pitch + r0 + b);
      for (int k = 0; k < 4; ++k) {
        dsts[k][2 * ix + 0] = row[2 * k + 0];
        dsts[k][2 * ix + 1] = row[2 * k + 1];
      }
    }
  }
#else
  for (int32_t ix = 0; ix < nx; ++ix) {
    const double *row = sb + 2LL * (static_cast<int64_t>(ix) * pitch + r0);
    for (int b = 0; b < BChunk; ++b) {
      xa[2LL * (static_cast<int64_t>(b) * nx + ix) + 0] = row[2 * b + 0];
      xa[2LL * (static_cast<int64_t>(b) * nx + ix) + 1] = row[2 * b + 1];
    }
  }
#endif
}

/* Scatter BChunk complex rays from xb[b * nx + ix] -> strided sb[ix * pitch +
 * r0 + b]. */
template <int BChunk>
inline void scatter_x_rays_cd(const double *xb, int32_t nx, int32_t pitch,
                              int64_t r0, double *sb) noexcept {
#if defined(__AVX512F__)
  static_assert(BChunk % 4 == 0);
  for (int b = 0; b < BChunk; b += 4) {
    double *srcs[4];
    for (int k = 0; k < 4; ++k)
      srcs[k] = const_cast<double *>(xb + 2LL * (b + k) * nx);
    int32_t ix = 0;
    for (; ix + 4 <= nx; ix += 4) {
      transpose_4x4_scatter_cd(
          srcs, 2LL * ix,
          sb + 2LL * (static_cast<int64_t>(ix) * pitch + r0 + b), 2LL * pitch);
    }
    for (; ix < nx; ++ix) {
      double *row = sb + 2LL * (static_cast<int64_t>(ix) * pitch + r0 + b);
      for (int k = 0; k < 4; ++k) {
        row[2 * k + 0] = srcs[k][2 * ix + 0];
        row[2 * k + 1] = srcs[k][2 * ix + 1];
      }
    }
  }
#else
  for (int32_t ix = 0; ix < nx; ++ix) {
    double *row = sb + 2LL * (static_cast<int64_t>(ix) * pitch + r0);
    for (int b = 0; b < BChunk; ++b) {
      row[2 * b + 0] = xb[2LL * (static_cast<int64_t>(b) * nx + ix) + 0];
      row[2 * b + 1] = xb[2LL * (static_cast<int64_t>(b) * nx + ix) + 1];
    }
  }
#endif
}

/* 3D slab (nx_loc, ny, nz) <-> plane strip [bx][nz][ny_pad] (real or complex).
 */
inline void extract_r3d_strip(const double *r3d, int32_t nx_loc, int32_t ny,
                              int32_t nz, int32_t x0, int32_t bx,
                              int32_t ny_pad, double *r_pl_buf) noexcept {
  const int64_t plane_sz = static_cast<int64_t>(nz) * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    double *dsts[8];
    for (int b = 0; b < 8; ++b)
      dsts[b] = r_pl_buf + static_cast<int64_t>(b) * plane_sz;
    for (int32_t iz = 0; iz < nz; ++iz) {
      const double *zb = r3d + static_cast<int64_t>(iz) * ny * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        transpose_8x8_gather_pd(zb + static_cast<int64_t>(iy) * nx_loc, nx_loc,
                                dsts, static_cast<int64_t>(iz) * ny_pad + iy);
      }
      for (; iy < ny; ++iy) {
        const double *row = zb + static_cast<int64_t>(iy) * nx_loc;
        for (int b = 0; b < 8; ++b)
          dsts[b][static_cast<int64_t>(iz) * ny_pad + iy] = row[b];
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    const double *zb = r3d + static_cast<int64_t>(iz) * ny * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; ++iy) {
      const double *row = zb + static_cast<int64_t>(iy) * nx_loc;
      for (int32_t b = 0; b < bx; ++b)
        r_pl_buf[static_cast<int64_t>(b) * plane_sz +
                 static_cast<int64_t>(iz) * ny_pad + iy] = row[b];
    }
  }
}

inline void scatter_r3d_strip(double *r_pl_buf, int32_t nx_loc, int32_t ny,
                              int32_t nz, int32_t x0, int32_t bx,
                              int32_t ny_pad, double *r3d) noexcept {
  const int64_t plane_sz = static_cast<int64_t>(nz) * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    double *srcs[8];
    for (int b = 0; b < 8; ++b)
      srcs[b] = r_pl_buf + static_cast<int64_t>(b) * plane_sz;
    for (int32_t iz = 0; iz < nz; ++iz) {
      double *zb = r3d + static_cast<int64_t>(iz) * ny * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        transpose_8x8_scatter_pd(srcs, static_cast<int64_t>(iz) * ny_pad + iy,
                                 zb + static_cast<int64_t>(iy) * nx_loc,
                                 nx_loc);
      }
      for (; iy < ny; ++iy) {
        double *row = zb + static_cast<int64_t>(iy) * nx_loc;
        for (int b = 0; b < 8; ++b)
          row[b] = srcs[b][static_cast<int64_t>(iz) * ny_pad + iy];
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    double *zb = r3d + static_cast<int64_t>(iz) * ny * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; ++iy) {
      double *row = zb + static_cast<int64_t>(iy) * nx_loc;
      for (int32_t b = 0; b < bx; ++b)
        row[b] = r_pl_buf[static_cast<int64_t>(b) * plane_sz +
                          static_cast<int64_t>(iz) * ny_pad + iy];
    }
  }
}

inline void scatter_r3d_strip_scale(double *r_pl_buf, int32_t nx_loc,
                                    int32_t ny, int32_t nz, int32_t x0,
                                    int32_t bx, int32_t ny_pad, double scale,
                                    double *r3d) noexcept {
  const int64_t plane_sz = static_cast<int64_t>(nz) * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    double *srcs[8];
    for (int b = 0; b < 8; ++b)
      srcs[b] = r_pl_buf + static_cast<int64_t>(b) * plane_sz;
    for (int32_t iz = 0; iz < nz; ++iz) {
      double *zb = r3d + static_cast<int64_t>(iz) * ny * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        transpose_8x8_scatter_scale_pd(
            srcs, static_cast<int64_t>(iz) * ny_pad + iy, scale,
            zb + static_cast<int64_t>(iy) * nx_loc, nx_loc);
      }
      for (; iy < ny; ++iy) {
        double *row = zb + static_cast<int64_t>(iy) * nx_loc;
        for (int b = 0; b < 8; ++b)
          row[b] = scale * srcs[b][static_cast<int64_t>(iz) * ny_pad + iy];
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    double *zb = r3d + static_cast<int64_t>(iz) * ny * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; ++iy) {
      double *row = zb + static_cast<int64_t>(iy) * nx_loc;
      for (int32_t b = 0; b < bx; ++b)
        row[b] = scale * r_pl_buf[static_cast<int64_t>(b) * plane_sz +
                                  static_cast<int64_t>(iz) * ny_pad + iy];
    }
  }
}

/* Fused RKS divergence pack: on is_first, overwrites dt <- -dt/max(nt,cut),
 * then computes dt * drho and transposes directly into 8-plane R2C r_pl_buf. */
inline void extract_r3d_strip_div_post(int32_t is_first, double drho_cutoff,
                                       double *dt, const double *nt,
                                       const double *drho, int32_t nx_loc,
                                       int32_t ny, int32_t nz, int32_t x0,
                                       int32_t bx, int32_t ny_pad,
                                       double *r_pl_buf) noexcept {
  const int64_t plane_sz = static_cast<int64_t>(nz) * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    const __m512d vcut = _mm512_set1_pd(drho_cutoff);
    const __m512d vsign = _mm512_set1_pd(-0.0);
    double *dsts[8];
    for (int b = 0; b < 8; ++b)
      dsts[b] = r_pl_buf + static_cast<int64_t>(b) * plane_sz;
    for (int32_t iz = 0; iz < nz; ++iz) {
      const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        __m512d r[8];
        for (int m = 0; m < 8; ++m) {
          const int64_t roff = zoff + static_cast<int64_t>(iy + m) * nx_loc;
          __m512d vft = _mm512_loadu_pd(dt + roff);
          if (is_first) {
            vft =
                _mm512_div_pd(_mm512_xor_pd(vft, vsign),
                              _mm512_max_pd(_mm512_loadu_pd(nt + roff), vcut));
            _mm512_storeu_pd(dt + roff, vft);
          }
          r[m] = _mm512_mul_pd(vft, _mm512_loadu_pd(drho + roff));
        }
        transpose_8x8_zmm(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        const int64_t off = static_cast<int64_t>(iz) * ny_pad + iy;
        for (int b = 0; b < 8; ++b)
          _mm512_storeu_pd(dsts[b] + off, r[b]);
      }
      for (; iy < ny; ++iy) {
        const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
        const int64_t off = static_cast<int64_t>(iz) * ny_pad + iy;
        for (int b = 0; b < 8; ++b) {
          double ft = dt[roff + b];
          if (is_first) {
            const double nv = nt[roff + b];
            ft = -ft / ((nv > drho_cutoff) ? nv : drho_cutoff);
            dt[roff + b] = ft;
          }
          dsts[b][off] = ft * drho[roff + b];
        }
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; ++iy) {
      const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
      for (int32_t b = 0; b < bx; ++b) {
        double ft = dt[roff + b];
        if (is_first) {
          const double nv = nt[roff + b];
          ft = -ft / ((nv > drho_cutoff) ? nv : drho_cutoff);
          dt[roff + b] = ft;
        }
        r_pl_buf[static_cast<int64_t>(b) * plane_sz +
                 static_cast<int64_t>(iz) * ny_pad + iy] = ft * drho[roff + b];
      }
    }
  }
}

/* Fused RKS backward unpack accumulating directly into r3d (r3d += r_pl_buf).
 */
inline void scatter_r3d_strip_add(double *r_pl_buf, int32_t nx_loc, int32_t ny,
                                  int32_t nz, int32_t x0, int32_t bx,
                                  int32_t ny_pad, double *r3d) noexcept {
  const int64_t plane_sz = static_cast<int64_t>(nz) * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    double *srcs[8];
    for (int b = 0; b < 8; ++b)
      srcs[b] = r_pl_buf + static_cast<int64_t>(b) * plane_sz;
    for (int32_t iz = 0; iz < nz; ++iz) {
      double *zb = r3d + static_cast<int64_t>(iz) * ny * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        const int64_t off = static_cast<int64_t>(iz) * ny_pad + iy;
        __m512d r0 = _mm512_loadu_pd(srcs[0] + off);
        __m512d r1 = _mm512_loadu_pd(srcs[1] + off);
        __m512d r2 = _mm512_loadu_pd(srcs[2] + off);
        __m512d r3 = _mm512_loadu_pd(srcs[3] + off);
        __m512d r4 = _mm512_loadu_pd(srcs[4] + off);
        __m512d r5 = _mm512_loadu_pd(srcs[5] + off);
        __m512d r6 = _mm512_loadu_pd(srcs[6] + off);
        __m512d r7 = _mm512_loadu_pd(srcs[7] + off);
        transpose_8x8_zmm(r0, r1, r2, r3, r4, r5, r6, r7);
        double *d = zb + static_cast<int64_t>(iy) * nx_loc;
        _mm512_storeu_pd(d + 0 * nx_loc,
                         _mm512_add_pd(_mm512_loadu_pd(d + 0 * nx_loc), r0));
        _mm512_storeu_pd(d + 1 * nx_loc,
                         _mm512_add_pd(_mm512_loadu_pd(d + 1 * nx_loc), r1));
        _mm512_storeu_pd(d + 2 * nx_loc,
                         _mm512_add_pd(_mm512_loadu_pd(d + 2 * nx_loc), r2));
        _mm512_storeu_pd(d + 3 * nx_loc,
                         _mm512_add_pd(_mm512_loadu_pd(d + 3 * nx_loc), r3));
        _mm512_storeu_pd(d + 4 * nx_loc,
                         _mm512_add_pd(_mm512_loadu_pd(d + 4 * nx_loc), r4));
        _mm512_storeu_pd(d + 5 * nx_loc,
                         _mm512_add_pd(_mm512_loadu_pd(d + 5 * nx_loc), r5));
        _mm512_storeu_pd(d + 6 * nx_loc,
                         _mm512_add_pd(_mm512_loadu_pd(d + 6 * nx_loc), r6));
        _mm512_storeu_pd(d + 7 * nx_loc,
                         _mm512_add_pd(_mm512_loadu_pd(d + 7 * nx_loc), r7));
      }
      for (; iy < ny; ++iy) {
        double *row = zb + static_cast<int64_t>(iy) * nx_loc;
        for (int b = 0; b < 8; ++b)
          row[b] += srcs[b][static_cast<int64_t>(iz) * ny_pad + iy];
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    double *zb = r3d + static_cast<int64_t>(iz) * ny * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; ++iy) {
      double *row = zb + static_cast<int64_t>(iy) * nx_loc;
      for (int32_t b = 0; b < bx; ++b)
        row[b] += r_pl_buf[static_cast<int64_t>(b) * plane_sz +
                           static_cast<int64_t>(iz) * ny_pad + iy];
    }
  }
}

/* Fused RKS 3rd gradient unpack: writes dz AND computes norm_drho =
 * sqrt(dx^2+dy^2+dz^2)
 * (+ optional drho_tot copy) while dz is still hot in registers. */
inline void scatter_r3d_strip_grad_norm(double *r_pl_buf, int32_t nx_loc,
                                        int32_t ny, int32_t nz, int32_t x0,
                                        int32_t bx, int32_t ny_pad, double *dz,
                                        const double *dx, const double *dy,
                                        double *norm_drho, int32_t has_tot,
                                        double *tx, double *ty,
                                        double *tz) noexcept {
  const int64_t plane_sz = static_cast<int64_t>(nz) * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    double *srcs[8];
    for (int b = 0; b < 8; ++b)
      srcs[b] = r_pl_buf + static_cast<int64_t>(b) * plane_sz;
    for (int32_t iz = 0; iz < nz; ++iz) {
      const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        const int64_t off = static_cast<int64_t>(iz) * ny_pad + iy;
        __m512d r[8];
        for (int b = 0; b < 8; ++b)
          r[b] = _mm512_loadu_pd(srcs[b] + off);
        transpose_8x8_zmm(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
        for (int m = 0; m < 8; ++m) {
          const int64_t roff = zoff + static_cast<int64_t>(iy + m) * nx_loc;
          const __m512d vz = r[m];
          const __m512d vx = _mm512_loadu_pd(dx + roff);
          const __m512d vy = _mm512_loadu_pd(dy + roff);
          _mm512_storeu_pd(dz + roff, vz);
          const __m512d sq = _mm512_fmadd_pd(
              vz, vz, _mm512_fmadd_pd(vy, vy, _mm512_mul_pd(vx, vx)));
          _mm512_storeu_pd(norm_drho + roff, _mm512_sqrt_pd(sq));
          if (has_tot) {
            _mm512_storeu_pd(tx + roff, vx);
            _mm512_storeu_pd(ty + roff, vy);
            _mm512_storeu_pd(tz + roff, vz);
          }
        }
      }
      for (; iy < ny; ++iy) {
        const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
        const int64_t off = static_cast<int64_t>(iz) * ny_pad + iy;
        for (int b = 0; b < 8; ++b) {
          const double vx = dx[roff + b], vy = dy[roff + b], vz = srcs[b][off];
          dz[roff + b] = vz;
          norm_drho[roff + b] = std::sqrt(vx * vx + vy * vy + vz * vz);
          if (has_tot) {
            tx[roff + b] = vx;
            ty[roff + b] = vy;
            tz[roff + b] = vz;
          }
        }
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; ++iy) {
      const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
      for (int32_t b = 0; b < bx; ++b) {
        const double vx = dx[roff + b], vy = dy[roff + b];
        const double vz = r_pl_buf[static_cast<int64_t>(b) * plane_sz +
                                   static_cast<int64_t>(iz) * ny_pad + iy];
        dz[roff + b] = vz;
        norm_drho[roff + b] = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (has_tot) {
          tx[roff + b] = vx;
          ty[roff + b] = vy;
          tz[roff + b] = vz;
        }
      }
    }
  }
}

inline void extract_c3d_strip(const double *c3d, int32_t nx_loc, int32_t ny,
                              int32_t nz, int32_t x0, int32_t bx,
                              int32_t ny_pad, double *c_pl_buf) noexcept {
  const int64_t plane_d = 2LL * nz * ny_pad;
#if defined(__AVX512F__)
  if (bx == 4) {
    double *dsts[4];
    for (int b = 0; b < 4; ++b)
      dsts[b] = c_pl_buf + static_cast<int64_t>(b) * plane_d;
    for (int32_t iz = 0; iz < nz; ++iz) {
      const double *zb =
          c3d + 2LL * (static_cast<int64_t>(iz) * ny * nx_loc + x0);
      int32_t iy = 0;
      for (; iy + 4 <= ny; iy += 4) {
        transpose_4x4_gather_cd(zb + 2LL * iy * nx_loc, 2LL * nx_loc, dsts,
                                2LL * (static_cast<int64_t>(iz) * ny_pad + iy));
      }
      for (; iy < ny; ++iy) {
        const double *row = zb + 2LL * iy * nx_loc;
        for (int b = 0; b < 4; ++b) {
          dsts[b][2LL * (static_cast<int64_t>(iz) * ny_pad + iy) + 0] =
              row[2 * b + 0];
          dsts[b][2LL * (static_cast<int64_t>(iz) * ny_pad + iy) + 1] =
              row[2 * b + 1];
        }
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    const double *zb =
        c3d + 2LL * (static_cast<int64_t>(iz) * ny * nx_loc + x0);
    for (int32_t iy = 0; iy < ny; ++iy) {
      const double *row = zb + 2LL * iy * nx_loc;
      for (int32_t b = 0; b < bx; ++b) {
        double *dst = c_pl_buf + static_cast<int64_t>(b) * plane_d +
                      2LL * (static_cast<int64_t>(iz) * ny_pad + iy);
        dst[0] = row[2 * b + 0];
        dst[1] = row[2 * b + 1];
      }
    }
  }
}

inline void scatter_c3d_strip(double *c_pl_buf, int32_t nx_loc, int32_t ny,
                              int32_t nz, int32_t x0, int32_t bx,
                              int32_t ny_pad, double *c3d) noexcept {
  const int64_t plane_d = 2LL * nz * ny_pad;
#if defined(__AVX512F__)
  if (bx == 4) {
    double *srcs[4];
    for (int b = 0; b < 4; ++b)
      srcs[b] = c_pl_buf + static_cast<int64_t>(b) * plane_d;
    for (int32_t iz = 0; iz < nz; ++iz) {
      double *zb = c3d + 2LL * (static_cast<int64_t>(iz) * ny * nx_loc + x0);
      int32_t iy = 0;
      for (; iy + 4 <= ny; iy += 4) {
        transpose_4x4_scatter_cd(srcs,
                                 2LL * (static_cast<int64_t>(iz) * ny_pad + iy),
                                 zb + 2LL * iy * nx_loc, 2LL * nx_loc);
      }
      for (; iy < ny; ++iy) {
        double *row = zb + 2LL * iy * nx_loc;
        for (int b = 0; b < 4; ++b) {
          row[2 * b + 0] =
              srcs[b][2LL * (static_cast<int64_t>(iz) * ny_pad + iy) + 0];
          row[2 * b + 1] =
              srcs[b][2LL * (static_cast<int64_t>(iz) * ny_pad + iy) + 1];
        }
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    double *zb = c3d + 2LL * (static_cast<int64_t>(iz) * ny * nx_loc + x0);
    for (int32_t iy = 0; iy < ny; ++iy) {
      double *row = zb + 2LL * iy * nx_loc;
      for (int32_t b = 0; b < bx; ++b) {
        const double *src = c_pl_buf + static_cast<int64_t>(b) * plane_d +
                            2LL * (static_cast<int64_t>(iz) * ny_pad + iy);
        row[2 * b + 0] = src[0];
        row[2 * b + 1] = src[1];
      }
    }
  }
}

} // namespace cp2k::pw::simd

#endif /* PW_SIMD_TRANSPOSE_HPP */
