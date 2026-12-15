/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 5 Distributed FFT / PW & RS<->PW C17 Engine      */
/*  - Cache-local plane-by-plane 2x1D R2C/C2R & C2C with L1-aliasing padding  */
/*  - Half-Z Hermitian MPI/X-FFT reduction on HALFSPACE & paired NS-FULLSPACE */
/*  - Adaptive B=8 L1-tiled X-FFT (>4 MiB) vs direct strided FFTW (<=4 MiB)   */
/*  - Fused ray-space XC gradient/divergence invoking MLIR AOT pw_kernels     */
/*  - AVX-512 / AVX2 / portable C17 fallback; zero MPI dependency             */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_pw.h"
#include "cp2k_mlir_common.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

#if defined(__FFTW3)
#include <fftw3.h>
#endif

#define PW_TILE 64
#define PW_X_CHUNK 8
#define PW_MAX_PLANS 32
#define PW_GRID_HALFSPACE 211
#define PW_GRID_FULLSPACE 212
#define PW_X_CHUNK_THRESHOLD_BYTES (4LL * 1024LL * 1024LL)

/* ============================================================================
 * AOT-compiled MLIR Schedule Library kernels (pw_kernels_mlir.o)
 * ============================================================================ */
extern void pw_ray_ig_vec_over_tile64(const double *g_vec, const double *z_in,
                                      double alpha, double *z_out);
extern void pw_ray_ig_vec_accum_tile64(const double *g_vec, const double *z_in,
                                       double alpha, double *z_out);
extern void pw_ray_ig_const_over_tile64(const double *z_in, double g_val,
                                        double *z_out);
extern void pw_ray_ig_const_accum_tile64(const double *z_in, double g_val,
                                         double *z_out);
extern void pw_scale_complex_tile64(const double *z_in, double scale,
                                    double *z_out);
extern void pw_halo_add_tile64(const double *src, double *dst);

/* ============================================================================
 * 1. Runtime Control
 * ============================================================================ */
int32_t cp2k_mlir_pw_is_enabled(void) {
#if defined(__FFTW3)
  return cp2k_mlir_parse_env_int("CP2K_MLIR_PW", 1) != 0 ? 1 : 0;
#else
  return 0;
#endif
}

int32_t cp2k_mlir_pw_half_is_enabled(void) {
  return cp2k_mlir_parse_env_int("CP2K_MLIR_PW_HALF", 1) != 0 ? 1 : 0;
}

int32_t cp2k_mlir_pw_ray_xc_is_enabled(void) {
  return cp2k_mlir_parse_env_int("CP2K_MLIR_PW_RAY_XC", 1) != 0 ? 1 : 0;
}

int32_t cp2k_mlir_pw_rspw_is_enabled(void) {
  return cp2k_mlir_parse_env_int("CP2K_MLIR_PW_RSPW", 1) != 0 ? 1 : 0;
}

/* ============================================================================
 * 2. SIMD Transpose & Pack Micro-Helpers (AVX-512 / AVX2 / Portable Fallback)
 * ============================================================================ */
#if defined(__AVX512F__)
static inline void transpose_8x8_pd(const double *src_base, int64_t row_stride,
                                    double *const dst_ptrs[8], int64_t dst_off) {
  __m512d r0 = _mm512_loadu_pd(src_base + 0 * row_stride);
  __m512d r1 = _mm512_loadu_pd(src_base + 1 * row_stride);
  __m512d r2 = _mm512_loadu_pd(src_base + 2 * row_stride);
  __m512d r3 = _mm512_loadu_pd(src_base + 3 * row_stride);
  __m512d r4 = _mm512_loadu_pd(src_base + 4 * row_stride);
  __m512d r5 = _mm512_loadu_pd(src_base + 5 * row_stride);
  __m512d r6 = _mm512_loadu_pd(src_base + 6 * row_stride);
  __m512d r7 = _mm512_loadu_pd(src_base + 7 * row_stride);
  __m512d t0 = _mm512_unpacklo_pd(r0, r1), t1 = _mm512_unpackhi_pd(r0, r1);
  __m512d t2 = _mm512_unpacklo_pd(r2, r3), t3 = _mm512_unpackhi_pd(r2, r3);
  __m512d t4 = _mm512_unpacklo_pd(r4, r5), t5 = _mm512_unpackhi_pd(r4, r5);
  __m512d t6 = _mm512_unpacklo_pd(r6, r7), t7 = _mm512_unpackhi_pd(r6, r7);
  __m512d s0 = _mm512_shuffle_f64x2(t0, t2, 0x44);
  __m512d s1 = _mm512_shuffle_f64x2(t1, t3, 0x44);
  __m512d s2 = _mm512_shuffle_f64x2(t0, t2, 0xee);
  __m512d s3 = _mm512_shuffle_f64x2(t1, t3, 0xee);
  __m512d s4 = _mm512_shuffle_f64x2(t4, t6, 0x44);
  __m512d s5 = _mm512_shuffle_f64x2(t5, t7, 0x44);
  __m512d s6 = _mm512_shuffle_f64x2(t4, t6, 0xee);
  __m512d s7 = _mm512_shuffle_f64x2(t5, t7, 0xee);
  _mm512_storeu_pd(dst_ptrs[0] + dst_off, _mm512_shuffle_f64x2(s0, s4, 0x88));
  _mm512_storeu_pd(dst_ptrs[1] + dst_off, _mm512_shuffle_f64x2(s1, s5, 0x88));
  _mm512_storeu_pd(dst_ptrs[2] + dst_off, _mm512_shuffle_f64x2(s0, s4, 0xdd));
  _mm512_storeu_pd(dst_ptrs[3] + dst_off, _mm512_shuffle_f64x2(s1, s5, 0xdd));
  _mm512_storeu_pd(dst_ptrs[4] + dst_off, _mm512_shuffle_f64x2(s2, s6, 0x88));
  _mm512_storeu_pd(dst_ptrs[5] + dst_off, _mm512_shuffle_f64x2(s3, s7, 0x88));
  _mm512_storeu_pd(dst_ptrs[6] + dst_off, _mm512_shuffle_f64x2(s2, s6, 0xdd));
  _mm512_storeu_pd(dst_ptrs[7] + dst_off, _mm512_shuffle_f64x2(s3, s7, 0xdd));
}

static inline void scatter_8x8_pd(double *const src_ptrs[8], int64_t src_off,
                                  double *dst_base, int64_t row_stride) {
  __m512d r0 = _mm512_loadu_pd(src_ptrs[0] + src_off);
  __m512d r1 = _mm512_loadu_pd(src_ptrs[1] + src_off);
  __m512d r2 = _mm512_loadu_pd(src_ptrs[2] + src_off);
  __m512d r3 = _mm512_loadu_pd(src_ptrs[3] + src_off);
  __m512d r4 = _mm512_loadu_pd(src_ptrs[4] + src_off);
  __m512d r5 = _mm512_loadu_pd(src_ptrs[5] + src_off);
  __m512d r6 = _mm512_loadu_pd(src_ptrs[6] + src_off);
  __m512d r7 = _mm512_loadu_pd(src_ptrs[7] + src_off);
  __m512d t0 = _mm512_unpacklo_pd(r0, r1), t1 = _mm512_unpackhi_pd(r0, r1);
  __m512d t2 = _mm512_unpacklo_pd(r2, r3), t3 = _mm512_unpackhi_pd(r2, r3);
  __m512d t4 = _mm512_unpacklo_pd(r4, r5), t5 = _mm512_unpackhi_pd(r4, r5);
  __m512d t6 = _mm512_unpacklo_pd(r6, r7), t7 = _mm512_unpackhi_pd(r6, r7);
  __m512d s0 = _mm512_shuffle_f64x2(t0, t2, 0x44);
  __m512d s1 = _mm512_shuffle_f64x2(t1, t3, 0x44);
  __m512d s2 = _mm512_shuffle_f64x2(t0, t2, 0xee);
  __m512d s3 = _mm512_shuffle_f64x2(t1, t3, 0xee);
  __m512d s4 = _mm512_shuffle_f64x2(t4, t6, 0x44);
  __m512d s5 = _mm512_shuffle_f64x2(t5, t7, 0x44);
  __m512d s6 = _mm512_shuffle_f64x2(t4, t6, 0xee);
  __m512d s7 = _mm512_shuffle_f64x2(t5, t7, 0xee);
  _mm512_storeu_pd(dst_base + 0 * row_stride, _mm512_shuffle_f64x2(s0, s4, 0x88));
  _mm512_storeu_pd(dst_base + 1 * row_stride, _mm512_shuffle_f64x2(s1, s5, 0x88));
  _mm512_storeu_pd(dst_base + 2 * row_stride, _mm512_shuffle_f64x2(s0, s4, 0xdd));
  _mm512_storeu_pd(dst_base + 3 * row_stride, _mm512_shuffle_f64x2(s1, s5, 0xdd));
  _mm512_storeu_pd(dst_base + 4 * row_stride, _mm512_shuffle_f64x2(s2, s6, 0x88));
  _mm512_storeu_pd(dst_base + 5 * row_stride, _mm512_shuffle_f64x2(s3, s7, 0x88));
  _mm512_storeu_pd(dst_base + 6 * row_stride, _mm512_shuffle_f64x2(s2, s6, 0xdd));
  _mm512_storeu_pd(dst_base + 7 * row_stride, _mm512_shuffle_f64x2(s3, s7, 0xdd));
}

static inline void transpose_4x4_cd(const double *src_base, int64_t row_stride_d,
                                    double *const dst_ptrs[4], int64_t dst_off_d) {
  __m512d r0 = _mm512_loadu_pd(src_base + 0 * row_stride_d);
  __m512d r1 = _mm512_loadu_pd(src_base + 1 * row_stride_d);
  __m512d r2 = _mm512_loadu_pd(src_base + 2 * row_stride_d);
  __m512d r3 = _mm512_loadu_pd(src_base + 3 * row_stride_d);
  __m512d t0 = _mm512_shuffle_f64x2(r0, r1, 0x44);
  __m512d t1 = _mm512_shuffle_f64x2(r0, r1, 0xee);
  __m512d t2 = _mm512_shuffle_f64x2(r2, r3, 0x44);
  __m512d t3 = _mm512_shuffle_f64x2(r2, r3, 0xee);
  _mm512_storeu_pd(dst_ptrs[0] + dst_off_d, _mm512_shuffle_f64x2(t0, t2, 0x88));
  _mm512_storeu_pd(dst_ptrs[1] + dst_off_d, _mm512_shuffle_f64x2(t0, t2, 0xdd));
  _mm512_storeu_pd(dst_ptrs[2] + dst_off_d, _mm512_shuffle_f64x2(t1, t3, 0x88));
  _mm512_storeu_pd(dst_ptrs[3] + dst_off_d, _mm512_shuffle_f64x2(t1, t3, 0xdd));
}

static inline void scatter_4x4_cd(double *const src_ptrs[4], int64_t src_off_d,
                                  double *dst_base, int64_t row_stride_d) {
  __m512d r0 = _mm512_loadu_pd(src_ptrs[0] + src_off_d);
  __m512d r1 = _mm512_loadu_pd(src_ptrs[1] + src_off_d);
  __m512d r2 = _mm512_loadu_pd(src_ptrs[2] + src_off_d);
  __m512d r3 = _mm512_loadu_pd(src_ptrs[3] + src_off_d);
  __m512d t0 = _mm512_shuffle_f64x2(r0, r1, 0x44);
  __m512d t1 = _mm512_shuffle_f64x2(r0, r1, 0xee);
  __m512d t2 = _mm512_shuffle_f64x2(r2, r3, 0x44);
  __m512d t3 = _mm512_shuffle_f64x2(r2, r3, 0xee);
  _mm512_storeu_pd(dst_base + 0 * row_stride_d, _mm512_shuffle_f64x2(t0, t2, 0x88));
  _mm512_storeu_pd(dst_base + 1 * row_stride_d, _mm512_shuffle_f64x2(t0, t2, 0xdd));
  _mm512_storeu_pd(dst_base + 2 * row_stride_d, _mm512_shuffle_f64x2(t1, t3, 0x88));
  _mm512_storeu_pd(dst_base + 3 * row_stride_d, _mm512_shuffle_f64x2(t1, t3, 0xdd));
}
#endif

#if defined(__AVX512F__)
static inline __m512d pack_pair4_vals_to_zmm(__m256d va, __m256d vb) {
  __m256d lo = _mm256_unpacklo_pd(va, vb); /* [a0,b0, a2,b2] */
  __m256d hi = _mm256_unpackhi_pd(va, vb); /* [a1,b1, a3,b3] */
  __m256d c01 = _mm256_permute2f128_pd(lo, hi, 0x20); /* [a0,b0, a1,b1] */
  __m256d c23 = _mm256_permute2f128_pd(lo, hi, 0x31); /* [a2,b2, a3,b3] */
  return _mm512_insertf64x4(_mm512_castpd256_pd512(c01), c23, 1);
}

static inline __m512d pack_pair4_to_zmm(const double *a4, const double *b4,
                                        __m256d vsa, __m256d vsb) {
  __m256d va = _mm256_mul_pd(_mm256_loadu_pd(a4), vsa);
  __m256d vb = _mm256_mul_pd(_mm256_loadu_pd(b4), vsb);
  return pack_pair4_vals_to_zmm(va, vb);
}

static inline void store_zmm_to_pair4(__m512d z, double *a4, double *b4,
                                      int add_mode) {
  /* z = [a0,b0, a1,b1, a2,b2, a3,b3] -> va=[a0,a1,a2,a3], vb=[b0,b1,b2,b3] */
  const __m512i idx_deint = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
  __m512d ab = _mm512_permutexvar_pd(idx_deint, z);
  __m256d va = _mm512_castpd512_pd256(ab);
  __m256d vb = _mm512_extractf64x4_pd(ab, 1);
  if (add_mode) {
    va = _mm256_add_pd(_mm256_loadu_pd(a4), va);
    vb = _mm256_add_pd(_mm256_loadu_pd(b4), vb);
  }
  _mm256_storeu_pd(a4, va);
  _mm256_storeu_pd(b4, vb);
}

static inline void transpose_4x4_zmm(__m512d r0, __m512d r1, __m512d r2, __m512d r3,
                                     double *const dst_ptrs[4], int64_t dst_off_d) {
  __m512d t0 = _mm512_shuffle_f64x2(r0, r1, 0x44);
  __m512d t1 = _mm512_shuffle_f64x2(r0, r1, 0xee);
  __m512d t2 = _mm512_shuffle_f64x2(r2, r3, 0x44);
  __m512d t3 = _mm512_shuffle_f64x2(r2, r3, 0xee);
  _mm512_storeu_pd(dst_ptrs[0] + dst_off_d, _mm512_shuffle_f64x2(t0, t2, 0x88));
  _mm512_storeu_pd(dst_ptrs[1] + dst_off_d, _mm512_shuffle_f64x2(t0, t2, 0xdd));
  _mm512_storeu_pd(dst_ptrs[2] + dst_off_d, _mm512_shuffle_f64x2(t1, t3, 0x88));
  _mm512_storeu_pd(dst_ptrs[3] + dst_off_d, _mm512_shuffle_f64x2(t1, t3, 0xdd));
}
#endif

static inline void extract_r3d_strip(const double *r3d, int32_t nx_loc,
                                     int32_t ny, int32_t nz, int32_t x0,
                                     int32_t bx, int32_t ny_pad,
                                     double *r_pl_buf) {
  const int64_t plane_sz = (int64_t)nz * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    double *dsts[8];
    for (int b = 0; b < 8; b++) dsts[b] = r_pl_buf + (int64_t)b * plane_sz;
    for (int32_t iz = 0; iz < nz; iz++) {
      const double *zb = r3d + ((int64_t)iz * ny) * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        transpose_8x8_pd(zb + (int64_t)iy * nx_loc, nx_loc, dsts,
                         (int64_t)iz * ny_pad + iy);
      }
      for (; iy < ny; iy++) {
        const double *row = zb + (int64_t)iy * nx_loc;
        for (int b = 0; b < 8; b++) dsts[b][(int64_t)iz * ny_pad + iy] = row[b];
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; iz++) {
    const double *zb = r3d + ((int64_t)iz * ny) * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; iy++) {
      const double *row = zb + (int64_t)iy * nx_loc;
      for (int32_t b = 0; b < bx; b++) {
        r_pl_buf[(int64_t)b * plane_sz + (int64_t)iz * ny_pad + iy] = row[b];
      }
    }
  }
}

static inline void scatter_r3d_strip(double *r_pl_buf, int32_t nx_loc,
                                     int32_t ny, int32_t nz, int32_t x0,
                                     int32_t bx, int32_t ny_pad, double *r3d) {
  const int64_t plane_sz = (int64_t)nz * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    double *srcs[8];
    for (int b = 0; b < 8; b++) srcs[b] = r_pl_buf + (int64_t)b * plane_sz;
    for (int32_t iz = 0; iz < nz; iz++) {
      double *zb = r3d + ((int64_t)iz * ny) * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        scatter_8x8_pd(srcs, (int64_t)iz * ny_pad + iy,
                       zb + (int64_t)iy * nx_loc, nx_loc);
      }
      for (; iy < ny; iy++) {
        double *row = zb + (int64_t)iy * nx_loc;
        for (int b = 0; b < 8; b++) row[b] = srcs[b][(int64_t)iz * ny_pad + iy];
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; iz++) {
    double *zb = r3d + ((int64_t)iz * ny) * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; iy++) {
      double *row = zb + (int64_t)iy * nx_loc;
      for (int32_t b = 0; b < bx; b++) {
        row[b] = r_pl_buf[(int64_t)b * plane_sz + (int64_t)iz * ny_pad + iy];
      }
    }
  }
}

static inline void extract_c3d_strip(const double *c3d, int32_t nx_loc,
                                     int32_t ny, int32_t nz, int32_t x0,
                                     int32_t bx, int32_t ny_pad,
                                     double *c_pl_buf) {
  const int64_t plane_d = 2LL * nz * ny_pad;
#if defined(__AVX512F__)
  if (bx == 4) {
    double *dsts[4];
    for (int b = 0; b < 4; b++) dsts[b] = c_pl_buf + (int64_t)b * plane_d;
    for (int32_t iz = 0; iz < nz; iz++) {
      const double *zb = c3d + 2LL * (((int64_t)iz * ny) * nx_loc + x0);
      int32_t iy = 0;
      for (; iy + 4 <= ny; iy += 4) {
        transpose_4x4_cd(zb + 2LL * iy * nx_loc, 2LL * nx_loc, dsts,
                         2LL * ((int64_t)iz * ny_pad + iy));
      }
      for (; iy < ny; iy++) {
        const double *row = zb + 2LL * iy * nx_loc;
        for (int b = 0; b < 4; b++) {
          dsts[b][2LL * ((int64_t)iz * ny_pad + iy) + 0] = row[2 * b + 0];
          dsts[b][2LL * ((int64_t)iz * ny_pad + iy) + 1] = row[2 * b + 1];
        }
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; iz++) {
    const double *zb = c3d + 2LL * (((int64_t)iz * ny) * nx_loc + x0);
    for (int32_t iy = 0; iy < ny; iy++) {
      const double *row = zb + 2LL * iy * nx_loc;
      for (int32_t b = 0; b < bx; b++) {
        double *dst = c_pl_buf + (int64_t)b * plane_d +
                      2LL * ((int64_t)iz * ny_pad + iy);
        dst[0] = row[2 * b + 0];
        dst[1] = row[2 * b + 1];
      }
    }
  }
}

static inline void scatter_c3d_strip(double *c_pl_buf, int32_t nx_loc,
                                     int32_t ny, int32_t nz, int32_t x0,
                                     int32_t bx, int32_t ny_pad, double *c3d) {
  const int64_t plane_d = 2LL * nz * ny_pad;
#if defined(__AVX512F__)
  if (bx == 4) {
    double *srcs[4];
    for (int b = 0; b < 4; b++) srcs[b] = c_pl_buf + (int64_t)b * plane_d;
    for (int32_t iz = 0; iz < nz; iz++) {
      double *zb = c3d + 2LL * (((int64_t)iz * ny) * nx_loc + x0);
      int32_t iy = 0;
      for (; iy + 4 <= ny; iy += 4) {
        scatter_4x4_cd(srcs, 2LL * ((int64_t)iz * ny_pad + iy),
                       zb + 2LL * iy * nx_loc, 2LL * nx_loc);
      }
      for (; iy < ny; iy++) {
        double *row = zb + 2LL * iy * nx_loc;
        for (int b = 0; b < 4; b++) {
          row[2 * b + 0] = srcs[b][2LL * ((int64_t)iz * ny_pad + iy) + 0];
          row[2 * b + 1] = srcs[b][2LL * ((int64_t)iz * ny_pad + iy) + 1];
        }
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; iz++) {
    double *zb = c3d + 2LL * (((int64_t)iz * ny) * nx_loc + x0);
    for (int32_t iy = 0; iy < ny; iy++) {
      double *row = zb + 2LL * iy * nx_loc;
      for (int32_t b = 0; b < bx; b++) {
        const double *src = c_pl_buf + (int64_t)b * plane_d +
                            2LL * ((int64_t)iz * ny_pad + iy);
        row[2 * b + 0] = src[0];
        row[2 * b + 1] = src[1];
      }
    }
  }
}

/* ============================================================================
 * 3. Persistent Distributed Plane-FFT Plan Cache & Workspace (FFTW3)
 * ============================================================================ */
#if defined(__FFTW3)

typedef struct {
  double *r_pl;        /* [8 * nz * ny_pad_r] */
  fftw_complex *c_tmp; /* [ny * nz] (covers both nz_h and full nz) */
  fftw_complex *c_out; /* [ny * nz] (covers both nz_h and full nz) */
  fftw_complex *c_pl;  /* [4 * nz * ny_pad_c] */
  fftw_complex *x_a;   /* [PW_X_CHUNK * nx] */
  fftw_complex *x_b;   /* [PW_X_CHUNK * nx] */
} pw_thr_ws_t;

typedef struct {
  int in_use;
  uint64_t lru_tick;

  /* Lookup key */
  int32_t grid_id;
  int32_t nx, ny, nz, nx_loc;
  int32_t np, my_pos;
  int32_t grid_span, spherical, ngpts, plan_style;
  int32_t want_half;
  int32_t nrays_self_full;
  int32_t plan_nth;
  uint64_t layout_hash;

  /* Derived geometry */
  int32_t nz_h;
  int32_t ny_pad_r;
  int32_t ny_pad_c;
  int32_t is_half;           /* 1 if half-Z MPI/X-FFT enabled for real transforms */
  int32_t is_full_plane;     /* 1 if SUM(nyzray) == ny*nz (skip plane zero-fill) */
  int32_t use_chunk_x_full;  /* 1 if B=8 chunked X-FFT beats strided on full rays */
  int32_t use_chunk_x_half;  /* 1 if B=8 chunked X-FFT beats strided on half rays */
  int32_t nthreads;

  /* Per-rank ray counts & pitches */
  int32_t *nray_full;        /* [np] */
  int32_t *pitch_full;       /* [np] */
  int32_t *nray_half;        /* [np] */
  int32_t *pitch_half;       /* [np] */
  int32_t nrays_self_half;

  /* MPI counts & displacements (in complex<double> elements) */
  int32_t *fw_sc_full, *fw_sd_full, *fw_rc_full, *fw_rd_full;
  int32_t *bw_sc_full, *bw_sd_full, *bw_rc_full, *bw_rd_full;
  int32_t *fw_sc_half, *fw_sd_half, *fw_rc_half, *fw_rd_half;
  int32_t *bw_sc_half, *bw_sd_half, *bw_rc_half, *bw_rd_half;

  /* Persistent MPI buffers (shared between full & half; sized to max) */
  fftw_complex *rr_buf;
  int64_t rr_len;
  fftw_complex *sb_buf;
  int64_t sb_len;

  /* Ray-plane linear index tables (0-based into c_out[nz][ny] or c_out[nz_h][ny]) */
  int32_t *full_lin;         /* [sum_ip nray_full[ip]] packed by ip */
  int32_t *full_lin_off;     /* [np + 1] */
  int32_t *full_tile_off;    /* [(full_ntiles + 1) * np], NULL if unsorted */
  int32_t full_ntiles;
  int32_t *full_r2c_src;     /* [sum_ip nray_full[ip]]: >=0 direct c_out[idx], <0 conj(c_out[~idx]) */
  int32_t *full_c2r_dst;     /* [sum_ip nray_full[ip]]: 0-based c_out[nz_h][ny] target */
  int32_t *full_c2r_conj;    /* [sum_ip nray_full[ip]]: 0=direct, 1=conj, 2=self-z-plane (+mirror) */
  int32_t *full_c2r_mir;     /* [sum_ip nray_full[ip]]: mirror idx on z=0/nz/2 plane */
  int32_t *half_lin;         /* [sum_ip nray_half[ip]] packed by ip (exact idx in c_out[nz_h][ny]) */
  int32_t *half_lin_off;     /* [np + 1] */
  int32_t *half_tile_off;    /* [(half_ntiles + 1) * np], NULL if unsorted */
  int32_t half_ntiles;
  int32_t r2c_plans_ready;
  int32_t c2c_plans_ready;
  size_t c_wrk_cap;

  /* Self rank ray coordinates for ray-space XC derivatives */
  int32_t *self_ky0;         /* [nrays_self_full] */
  int32_t *self_kz0;         /* [nrays_self_full] */

  /* Persistent internal ray buffers for gin_half and ray-space XC */
  fftw_complex *gin_half;    /* [nx * nrays_self_half] */
  fftw_complex *z_rays;      /* [nx * nrays_self_full] (lazy allocated) */
  int64_t z_rays_len;

  /* Precomputed G-space <-> ray-space gather/scatter maps (on self rank) */
  /* 1) Half-Z gather map (length ngpts): >=0 -> direct gin_half[idx], <0 -> conj(gin_half[~idx]) */
  int32_t *gmap_half_gather;
  /* 2) Full-ray gather/scatter map (length ngpts): direct 0-based idx into gin_full */
  int32_t *gmap_full_pos;
  int32_t *gmap_full_neg;    /* only when HALFSPACE && !is_half */
  /* 3) HALFSPACE half-Z scatter maps */
  int32_t *hs_scat_neg;      /* [ngpts] -> 100% map into gin_half (write conj) */
  int32_t *hs_scat_pos_gpt;  /* [hs_n_pos] (~1%: n==0 or n==-nz/2) */
  int32_t *hs_scat_pos_dst;  /* [hs_n_pos] */
  int32_t hs_n_pos;
  int32_t hs_self_conj_dst[16];
  int32_t hs_n_self_conj;
  int32_t *hs_nyq_pair_a;    /* [hs_n_nyq_pairs] (z==nz/2 mirror pairs if present) */
  int32_t *hs_nyq_pair_b;
  int32_t hs_n_nyq_pairs;
  /* 4) FULLSPACE paired half-Z symmetrized scatter maps (length nx * nrays_self_half) */
  int32_t *fs_sym_pos;       /* [n_half_pts] gpt or -1 */
  int32_t *fs_sym_neg;       /* [n_half_pts] gpt or -1 */
  int32_t fs_sym_all_present;

  /* FFTW3 Plans (all single-threaded, executed concurrently across OpenMP threads!) */
  fftw_plan p_r2c_z;
  fftw_plan p_c2c_y_half_fw;
  fftw_plan p_c2c_y_half_bw;
  fftw_plan p_c2r_z;

  fftw_plan p_c2c_z_fw;
  fftw_plan p_c2c_y_fw;
  fftw_plan p_c2c_y_bw;
  fftw_plan p_c2c_z_bw;

  /* Contiguous X-FFT chunk plans (howmany = PW_X_CHUNK and howmany = 1) */
  fftw_plan p_x_fw_b8;
  fftw_plan p_x_fw_b1;
  fftw_plan p_x_bw_b8;
  fftw_plan p_x_bw_b1;

  /* Direct strided X-FFT plans (for small <= 4 MiB slabs like H2O-128) */
  fftw_plan p_x_str_fw_half;
  fftw_plan p_x_str_bw_half;
  fftw_plan p_x_str_fw_full;
  fftw_plan p_x_str_bw_full;

  /* Per-thread plane & X-chunk workspaces */
  pw_thr_ws_t *thr;
} pw_plan_t;

static pw_plan_t g_plans[PW_MAX_PLANS];
static uint64_t g_lru_clock = 0;

static inline unsigned cp2k_fftw_flag(int32_t plan_style) {
  switch (plan_style) {
    case 2: return FFTW_MEASURE;
    case 3: return FFTW_PATIENT;
    case 4: return FFTW_EXHAUSTIVE;
    default: return FFTW_ESTIMATE;
  }
}

static inline int32_t pw_ray_pitch(int32_t nr) {
  if (nr <= 0) return 0;
  /* Avoid 512B/4KB power-of-2 L1 aliasing (32 complex = 512B) with minimal +1 pad */
  return ((nr & 31) == 0) ? (nr + 1) : nr;
}

static uint64_t compute_layout_hash(int32_t np, int32_t max_nray,
                                    const int32_t *yzp, const int32_t *nyzray,
                                    const int32_t *x_start, const int32_t *x_cnt,
                                    int32_t ngpts, const int32_t *g_hat) {
  uint64_t h = 14695981039346656037ULL;
  for (int32_t ip = 0; ip < np; ip++) {
    h = (h ^ (uint64_t)(uint32_t)nyzray[ip]) * 1099511628211ULL;
    h = (h ^ (uint64_t)(uint32_t)x_start[ip]) * 1099511628211ULL;
    h = (h ^ (uint64_t)(uint32_t)x_cnt[ip]) * 1099511628211ULL;
    if (nyzray[ip] > 0) {
      int32_t ir_last = nyzray[ip] - 1;
      const int32_t *p0 = yzp + 2LL * ((int64_t)ip * max_nray + 0);
      const int32_t *p1 = yzp + 2LL * ((int64_t)ip * max_nray + ir_last);
      h = (h ^ (uint64_t)(uint32_t)(p0[0] * 65537 + p0[1])) * 1099511628211ULL;
      h = (h ^ (uint64_t)(uint32_t)(p1[0] * 65537 + p1[1])) * 1099511628211ULL;
    }
  }
  if (ngpts > 0 && g_hat != NULL) {
    int32_t step = (ngpts > 64) ? (ngpts / 64) : 1;
    for (int32_t g = 0; g < ngpts; g += step) {
      h = (h ^ (uint64_t)(uint32_t)g_hat[3LL * g + 0]) * 1099511628211ULL;
      h = (h ^ (uint64_t)(uint32_t)g_hat[3LL * g + 1]) * 1099511628211ULL;
      h = (h ^ (uint64_t)(uint32_t)g_hat[3LL * g + 2]) * 1099511628211ULL;
    }
  }
  return h;
}

static void pw_plan_destroy(pw_plan_t *p) {
  if (!p || !p->in_use) return;
  if (p->p_r2c_z) fftw_destroy_plan(p->p_r2c_z);
  if (p->p_c2c_y_half_fw) fftw_destroy_plan(p->p_c2c_y_half_fw);
  if (p->p_c2c_y_half_bw) fftw_destroy_plan(p->p_c2c_y_half_bw);
  if (p->p_c2r_z) fftw_destroy_plan(p->p_c2r_z);
  if (p->p_c2c_z_fw) fftw_destroy_plan(p->p_c2c_z_fw);
  if (p->p_c2c_y_fw) fftw_destroy_plan(p->p_c2c_y_fw);
  if (p->p_c2c_y_bw) fftw_destroy_plan(p->p_c2c_y_bw);
  if (p->p_c2c_z_bw) fftw_destroy_plan(p->p_c2c_z_bw);
  if (p->p_x_fw_b8) fftw_destroy_plan(p->p_x_fw_b8);
  if (p->p_x_fw_b1) fftw_destroy_plan(p->p_x_fw_b1);
  if (p->p_x_bw_b8) fftw_destroy_plan(p->p_x_bw_b8);
  if (p->p_x_bw_b1) fftw_destroy_plan(p->p_x_bw_b1);
  if (p->p_x_str_fw_half) fftw_destroy_plan(p->p_x_str_fw_half);
  if (p->p_x_str_bw_half) fftw_destroy_plan(p->p_x_str_bw_half);
  if (p->p_x_str_fw_full) fftw_destroy_plan(p->p_x_str_fw_full);
  if (p->p_x_str_bw_full) fftw_destroy_plan(p->p_x_str_bw_full);

  if (p->thr) {
    for (int t = 0; t < p->nthreads; t++) {
      if (p->thr[t].r_pl) fftw_free(p->thr[t].r_pl);
      if (p->thr[t].c_tmp) fftw_free(p->thr[t].c_tmp);
      if (p->thr[t].c_out) fftw_free(p->thr[t].c_out);
      if (p->thr[t].c_pl) fftw_free(p->thr[t].c_pl);
      if (p->thr[t].x_a) fftw_free(p->thr[t].x_a);
      if (p->thr[t].x_b) fftw_free(p->thr[t].x_b);
    }
    free(p->thr);
  }
  if (p->rr_buf) fftw_free(p->rr_buf);
  if (p->sb_buf) fftw_free(p->sb_buf);
  if (p->gin_half) fftw_free(p->gin_half);
  if (p->z_rays) fftw_free(p->z_rays);

  free(p->nray_full); free(p->pitch_full);
  free(p->nray_half); free(p->pitch_half);
  free(p->fw_sc_full); free(p->fw_sd_full); free(p->fw_rc_full); free(p->fw_rd_full);
  free(p->bw_sc_full); free(p->bw_sd_full); free(p->bw_rc_full); free(p->bw_rd_full);
  free(p->fw_sc_half); free(p->fw_sd_half); free(p->fw_rc_half); free(p->fw_rd_half);
  free(p->bw_sc_half); free(p->bw_sd_half); free(p->bw_rc_half); free(p->bw_rd_half);
  free(p->full_lin); free(p->full_lin_off); free(p->full_tile_off);
  free(p->full_r2c_src); free(p->full_c2r_dst); free(p->full_c2r_conj); free(p->full_c2r_mir);
  free(p->half_lin); free(p->half_lin_off); free(p->half_tile_off);
  free(p->self_ky0); free(p->self_kz0);
  free(p->gmap_half_gather); free(p->gmap_full_pos); free(p->gmap_full_neg);
  free(p->hs_scat_neg); free(p->hs_scat_pos_gpt); free(p->hs_scat_pos_dst);
  free(p->hs_nyq_pair_a); free(p->hs_nyq_pair_b);
  free(p->fs_sym_pos); free(p->fs_sym_neg);
  memset(p, 0, sizeof(*p));
}

void cp2k_mlir_pw_finalize(void) {
#ifdef _OPENMP
#pragma omp critical(cp2k_mlir_pw_plan_lock)
#endif
  {
    for (int i = 0; i < PW_MAX_PLANS; i++) {
      pw_plan_destroy(&g_plans[i]);
    }
    g_lru_clock = 0;
  }
}

int32_t cp2k_mlir_pw_plan_ensure(
    int32_t grid_id, int32_t nx, int32_t ny, int32_t nz, int32_t nx_loc,
    int32_t np, int32_t my_pos, int32_t max_nray,
    const int32_t *yzp, const int32_t *nyzray,
    const int32_t *x_start, const int32_t *x_cnt,
    int32_t grid_span, int32_t spherical, int32_t ngpts, const int32_t *g_hat,
    int32_t plan_style, int32_t want_half, int32_t *out_is_half) {
  if (out_is_half) *out_is_half = 0;
  if (nx <= 0 || ny <= 0 || nz <= 0 || np <= 0 || my_pos < 0 || my_pos >= np) {
    return -1;
  }
  if ((int64_t)ny * nz > (int64_t)INT32_MAX / 2) return -1;
  const int32_t nrays_self_full = nyzray[my_pos];
  if ((int64_t)nx * nrays_self_full > (int64_t)INT32_MAX - 1) return -1;

  const uint64_t lhash = compute_layout_hash(np, max_nray, yzp, nyzray,
                                             x_start, x_cnt, ngpts, g_hat);
  int cur_nth = 1;
#ifdef _OPENMP
  cur_nth = omp_get_max_threads();
  if (cur_nth < 1) cur_nth = 1;
#endif
  int32_t slot = -1;

#ifdef _OPENMP
#pragma omp critical(cp2k_mlir_pw_plan_lock)
#endif
  {
    /* Search existing cache */
    for (int i = 0; i < PW_MAX_PLANS; i++) {
      pw_plan_t *p = &g_plans[i];
      if (p->in_use && p->grid_id == grid_id &&
          p->nx == nx && p->ny == ny && p->nz == nz && p->nx_loc == nx_loc &&
          p->np == np && p->my_pos == my_pos && p->ngpts == ngpts &&
          p->grid_span == grid_span && p->spherical == spherical &&
          p->plan_style == plan_style && p->want_half == want_half &&
          p->nrays_self_full == nrays_self_full && p->plan_nth == cur_nth &&
          p->layout_hash == lhash) {
        p->lru_tick = ++g_lru_clock;
        if (out_is_half) *out_is_half = p->is_half;
        slot = i;
        break;
      }
    }

    if (slot < 0) {
      /* Pick free or LRU slot */
      uint64_t best_tick = UINT64_MAX;
      for (int i = 0; i < PW_MAX_PLANS; i++) {
        if (!g_plans[i].in_use) { slot = i; break; }
        if (g_plans[i].lru_tick < best_tick) {
          best_tick = g_plans[i].lru_tick;
          slot = i;
        }
      }
      pw_plan_destroy(&g_plans[slot]);
      pw_plan_t *p = &g_plans[slot];
      memset(p, 0, sizeof(*p));
      p->in_use = 1;
      p->lru_tick = ++g_lru_clock;
      p->grid_id = grid_id;
      p->nx = nx; p->ny = ny; p->nz = nz; p->nx_loc = nx_loc;
      p->np = np; p->my_pos = my_pos;
      p->grid_span = grid_span; p->spherical = spherical;
      p->ngpts = ngpts; p->plan_style = plan_style;
      p->want_half = want_half;
      p->nrays_self_full = nrays_self_full;
      p->plan_nth = cur_nth;
      p->layout_hash = lhash;

      const int32_t nz_h = nz / 2 + 1;
      p->nz_h = nz_h;
      p->ny_pad_r = (ny % 16 == 0) ? (ny + 8) : ny;
      p->ny_pad_c = (ny % 8 == 0) ? (ny + 4) : ny;

      int nth = cur_nth;
      p->nthreads = nth;

      /* Inspect global ray table yzp(2, max_nray, 0:np-1) */
      const int64_t nyz = (int64_t)ny * nz;
      int32_t *yz_owner = (int32_t *)malloc((size_t)nyz * sizeof(int32_t));
      for (int64_t k = 0; k < nyz; k++) yz_owner[k] = -1;

      int64_t tot_full_rays = 0;
      p->nray_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->pitch_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->nray_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->pitch_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->full_lin_off = (int32_t *)calloc((size_t)(np + 1), sizeof(int32_t));
      p->half_lin_off = (int32_t *)calloc((size_t)(np + 1), sizeof(int32_t));

      for (int32_t ip = 0; ip < np; ip++) {
        int32_t nr = nyzray[ip];
        p->nray_full[ip] = nr;
        p->pitch_full[ip] = pw_ray_pitch(nr);
        p->full_lin_off[ip] = (int32_t)tot_full_rays;
        tot_full_rays += nr;
        int32_t nh = 0;
        for (int32_t ir = 0; ir < nr; ir++) {
          int32_t iy0 = yzp[2LL * ((int64_t)ip * max_nray + ir) + 0] - 1;
          int32_t iz0 = yzp[2LL * ((int64_t)ip * max_nray + ir) + 1] - 1;
          yz_owner[(int64_t)iz0 * ny + iy0] = ip;
          if (iz0 < nz_h) nh++;
        }
        p->nray_half[ip] = nh;
        p->pitch_half[ip] = pw_ray_pitch(nh);
        p->half_lin_off[ip + 1] = p->half_lin_off[ip] + nh;
      }
      p->full_lin_off[np] = (int32_t)tot_full_rays;
      p->is_full_plane = (tot_full_rays == nyz) ? 1 : 0;
      p->nrays_self_half = p->nray_half[my_pos];

      /* Verify conjugate ray pairing across all ranks (zero MPI required!) */
      int32_t conj_ok = (want_half && (grid_span == PW_GRID_HALFSPACE ||
                                       grid_span == PW_GRID_FULLSPACE)) ? 1 : 0;
      if (conj_ok) {
        for (int32_t ip = 0; ip < np && conj_ok; ip++) {
          int32_t nr = nyzray[ip];
          for (int32_t ir = 0; ir < nr; ir++) {
            int32_t iy0 = yzp[2LL * ((int64_t)ip * max_nray + ir) + 0] - 1;
            int32_t iz0 = yzp[2LL * ((int64_t)ip * max_nray + ir) + 1] - 1;
            int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
            int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
            if (yz_owner[(int64_t)izc * ny + iyc] != ip) {
              conj_ok = 0;
              break;
            }
          }
        }
      }
      p->is_half = conj_ok;
      free(yz_owner);

      /* Build linear plane index maps for full & half rays */
      int64_t tot_half_rays = p->half_lin_off[np];
      p->full_lin     = (int32_t *)malloc((size_t)(tot_full_rays > 0 ? tot_full_rays : 1) * sizeof(int32_t));
      p->full_r2c_src = (int32_t *)malloc((size_t)(tot_full_rays > 0 ? tot_full_rays : 1) * sizeof(int32_t));
      p->full_c2r_dst = (int32_t *)malloc((size_t)(tot_full_rays > 0 ? tot_full_rays : 1) * sizeof(int32_t));
      p->full_c2r_conj= (int32_t *)malloc((size_t)(tot_full_rays > 0 ? tot_full_rays : 1) * sizeof(int32_t));
      p->full_c2r_mir = (int32_t *)malloc((size_t)(tot_full_rays > 0 ? tot_full_rays : 1) * sizeof(int32_t));
      p->half_lin     = (int32_t *)malloc((size_t)(tot_half_rays > 0 ? tot_half_rays : 1) * sizeof(int32_t));

      p->self_ky0 = (int32_t *)malloc((size_t)(nrays_self_full > 0 ? nrays_self_full : 1) * sizeof(int32_t));
      p->self_kz0 = (int32_t *)malloc((size_t)(nrays_self_full > 0 ? nrays_self_full : 1) * sizeof(int32_t));

      int32_t *self_yz_to_full = (int32_t *)malloc((size_t)nyz * sizeof(int32_t));
      int32_t *self_yz_to_half = (int32_t *)malloc((size_t)((int64_t)ny * nz_h) * sizeof(int32_t));
      for (int64_t k = 0; k < nyz; k++) self_yz_to_full[k] = -1;
      for (int64_t k = 0; k < (int64_t)ny * nz_h; k++) self_yz_to_half[k] = -1;

      int64_t pos_f = 0, pos_h = 0;
      const int32_t z_nyq = ((nz & 1) == 0) ? (nz / 2) : -1;
      for (int32_t ip = 0; ip < np; ip++) {
        int32_t nr = nyzray[ip];
        int32_t h_local = 0;
        for (int32_t ir = 0; ir < nr; ir++) {
          int32_t iy0 = yzp[2LL * ((int64_t)ip * max_nray + ir) + 0] - 1;
          int32_t iz0 = yzp[2LL * ((int64_t)ip * max_nray + ir) + 1] - 1;
          int32_t lin = iz0 * ny + iy0;
          p->full_lin[pos_f] = lin;
          if (iz0 < nz_h) {
            p->full_r2c_src[pos_f] = lin;
            p->full_c2r_dst[pos_f] = lin;
            if (iz0 == 0 || iz0 == z_nyq) {
              int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
              p->full_c2r_conj[pos_f] = 2;
              p->full_c2r_mir[pos_f] = iz0 * ny + iyc;
            } else {
              p->full_c2r_conj[pos_f] = 0;
              p->full_c2r_mir[pos_f] = lin;
            }
            p->half_lin[pos_h++] = lin;
            if (ip == my_pos) self_yz_to_half[lin] = h_local;
            h_local++;
          } else {
            int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
            int32_t izc = nz - iz0;
            int32_t linc = izc * ny + iyc;
            p->full_r2c_src[pos_f] = ~linc; /* bitwise NOT signals conj() */
            p->full_c2r_dst[pos_f] = linc;
            p->full_c2r_conj[pos_f] = 1;
            p->full_c2r_mir[pos_f] = linc;
          }
          if (ip == my_pos) {
            self_yz_to_full[lin] = ir;
            p->self_ky0[ir] = iy0;
            p->self_kz0[ir] = iz0;
          }
          pos_f++;
        }
      }

      /* Compute exact MPI_Alltoallv counts/displacements (for both full & half) */
      p->fw_sc_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->fw_sd_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->fw_rc_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->fw_rd_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->bw_sc_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->bw_sd_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->bw_rc_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->bw_rd_full = (int32_t *)calloc((size_t)np, sizeof(int32_t));

      p->fw_sc_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->fw_sd_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->fw_rc_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->fw_rd_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->bw_sc_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->bw_sd_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->bw_rc_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));
      p->bw_rd_half = (int32_t *)calloc((size_t)np, sizeof(int32_t));

      int64_t sd_f = 0, sd_h = 0;
      const int32_t pf_self = p->pitch_full[my_pos];
      const int32_t ph_self = p->pitch_half[my_pos];
      int64_t max_mpi_i32 = (int64_t)INT32_MAX;
      int mpi_overflow = 0;
      for (int32_t ip = 0; ip < np; ip++) {
        int64_t c_sf = (int64_t)p->pitch_full[ip] * nx_loc;
        int64_t c_rf = (int64_t)pf_self * x_cnt[ip];
        int64_t d_rf = (int64_t)pf_self * x_start[ip];
        int64_t c_sh = (int64_t)p->pitch_half[ip] * nx_loc;
        int64_t c_rh = (int64_t)ph_self * x_cnt[ip];
        int64_t d_rh = (int64_t)ph_self * x_start[ip];
        if (c_sf > max_mpi_i32 || sd_f > max_mpi_i32 || c_rf > max_mpi_i32 || d_rf > max_mpi_i32 ||
            c_sh > max_mpi_i32 || sd_h > max_mpi_i32 || c_rh > max_mpi_i32 || d_rh > max_mpi_i32) {
          mpi_overflow = 1;
        }
        p->fw_sc_full[ip] = (int32_t)c_sf; p->fw_sd_full[ip] = (int32_t)sd_f;
        p->fw_rc_full[ip] = (int32_t)c_rf; p->fw_rd_full[ip] = (int32_t)d_rf;
        /* BW is exact transpose of FW */
        p->bw_sc_full[ip] = (int32_t)c_rf; p->bw_sd_full[ip] = (int32_t)d_rf;
        p->bw_rc_full[ip] = (int32_t)c_sf; p->bw_rd_full[ip] = (int32_t)sd_f;
        sd_f += c_sf;

        p->fw_sc_half[ip] = (int32_t)c_sh; p->fw_sd_half[ip] = (int32_t)sd_h;
        p->fw_rc_half[ip] = (int32_t)c_rh; p->fw_rd_half[ip] = (int32_t)d_rh;
        p->bw_sc_half[ip] = (int32_t)c_rh; p->bw_sd_half[ip] = (int32_t)d_rh;
        p->bw_rc_half[ip] = (int32_t)c_sh; p->bw_rd_half[ip] = (int32_t)sd_h;
        sd_h += c_sh;
      }

      if (mpi_overflow) {
        free(self_yz_to_full); free(self_yz_to_half);
        pw_plan_destroy(p);
        slot = -1;
      } else {
        /* Build G-space <-> ray-space maps for self rank */
        if (ngpts > 0 && g_hat != NULL) {
          if (p->is_half) {
            p->gmap_half_gather = (int32_t *)malloc((size_t)ngpts * sizeof(int32_t));
            if (grid_span == PW_GRID_HALFSPACE) {
              p->hs_scat_neg = (int32_t *)malloc((size_t)ngpts * sizeof(int32_t));
              int32_t n_pos = 0;
              for (int32_t g = 0; g < ngpts; g++) {
                int32_t n = g_hat[3LL * g + 2];
                int32_t iz0 = (n >= 0) ? n : (n + nz);
                if (iz0 < nz_h) n_pos++;
              }
              p->hs_n_pos = n_pos;
              p->hs_scat_pos_gpt = (int32_t *)malloc((size_t)(n_pos > 0 ? n_pos : 1) * sizeof(int32_t));
              p->hs_scat_pos_dst = (int32_t *)malloc((size_t)(n_pos > 0 ? n_pos : 1) * sizeof(int32_t));
              int32_t pos_idx = 0;
              p->hs_n_self_conj = 0;
              for (int32_t g = 0; g < ngpts; g++) {
                int32_t l = g_hat[3LL * g + 0];
                int32_t m = g_hat[3LL * g + 1];
                int32_t n = g_hat[3LL * g + 2];
                int32_t lx0 = (l >= 0) ? l : (l + nx);
                int32_t iy0 = (m >= 0) ? m : (m + ny);
                int32_t iz0 = (n >= 0) ? n : (n + nz);
                int32_t lxc = (lx0 == 0) ? 0 : (nx - lx0);
                int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
                int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
                int32_t h_neg = self_yz_to_half[izc * ny + iyc];
                int32_t dst_neg = h_neg * nx + lxc;
                p->hs_scat_neg[g] = dst_neg;
                if (iz0 < nz_h) {
                  int32_t h_pos = self_yz_to_half[iz0 * ny + iy0];
                  int32_t dst_pos = h_pos * nx + lx0;
                  p->gmap_half_gather[g] = dst_pos;
                  p->hs_scat_pos_gpt[pos_idx] = g;
                  p->hs_scat_pos_dst[pos_idx] = dst_pos;
                  pos_idx++;
                  if (dst_pos == dst_neg && p->hs_n_self_conj < 16) {
                    p->hs_self_conj_dst[p->hs_n_self_conj++] = dst_pos;
                  }
                } else {
                  p->gmap_half_gather[g] = ~dst_neg; /* conj(gin_half[dst_neg]) */
                }
              }
              /* Collect unique mirror pairs on z==nz/2 (even nz) if present in HALFSPACE */
              if ((nz & 1) == 0) {
                int32_t n_nyq = 0;
                for (int32_t g = 0; g < ngpts; g++) {
                  if (g_hat[3LL * g + 2] == -(nz / 2)) n_nyq++;
                }
                if (n_nyq > 0) {
                  p->hs_nyq_pair_a = (int32_t *)malloc((size_t)n_nyq * sizeof(int32_t));
                  p->hs_nyq_pair_b = (int32_t *)malloc((size_t)n_nyq * sizeof(int32_t));
                  int32_t npair = 0;
                  for (int32_t g = 0; g < ngpts; g++) {
                    if (g_hat[3LL * g + 2] != -(nz / 2)) continue;
                    int32_t l = g_hat[3LL * g + 0], m = g_hat[3LL * g + 1];
                    int32_t lx0 = (l >= 0) ? l : (l + nx);
                    int32_t iy0 = (m >= 0) ? m : (m + ny);
                    int32_t lxc = (lx0 == 0) ? 0 : (nx - lx0);
                    int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
                    int32_t ha = self_yz_to_half[(nz / 2) * ny + iy0];
                    int32_t hb = self_yz_to_half[(nz / 2) * ny + iyc];
                    int32_t da = ha * nx + lx0, db = hb * nx + lxc;
                    if (da < db) {
                      p->hs_nyq_pair_a[npair] = da;
                      p->hs_nyq_pair_b[npair] = db;
                      npair++;
                    }
                  }
                  p->hs_n_nyq_pairs = npair;
                }
              }
            } else {
              /* Paired FULLSPACE: exact half-Z gather + exact symmetrized scatter 0.5*(pos+conj(neg)) */
              const int64_t n_half_pts = (int64_t)nx * p->nrays_self_half;
              p->fs_sym_pos = (int32_t *)malloc((size_t)(n_half_pts > 0 ? n_half_pts : 1) * sizeof(int32_t));
              p->fs_sym_neg = (int32_t *)malloc((size_t)(n_half_pts > 0 ? n_half_pts : 1) * sizeof(int32_t));
              for (int64_t k = 0; k < n_half_pts; k++) {
                p->fs_sym_pos[k] = -1;
                p->fs_sym_neg[k] = -1;
              }
              for (int32_t g = 0; g < ngpts; g++) {
                int32_t l = g_hat[3LL * g + 0];
                int32_t m = g_hat[3LL * g + 1];
                int32_t n = g_hat[3LL * g + 2];
                int32_t lx0 = (l >= 0) ? l : (l + nx);
                int32_t iy0 = (m >= 0) ? m : (m + ny);
                int32_t iz0 = (n >= 0) ? n : (n + nz);
                int32_t lxc = (lx0 == 0) ? 0 : (nx - lx0);
                int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
                int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
                if (iz0 < nz_h) {
                  int32_t h_pos = self_yz_to_half[iz0 * ny + iy0];
                  int32_t dst_pos = h_pos * nx + lx0;
                  p->gmap_half_gather[g] = dst_pos;
                  p->fs_sym_pos[dst_pos] = g;
                  if (izc < nz_h) {
                    int32_t h_neg = self_yz_to_half[izc * ny + iyc];
                    p->fs_sym_neg[h_neg * nx + lxc] = g;
                  }
                } else {
                  int32_t h_neg = self_yz_to_half[izc * ny + iyc];
                  int32_t dst_neg = h_neg * nx + lxc;
                  p->gmap_half_gather[g] = ~dst_neg;
                  p->fs_sym_neg[dst_neg] = g;
                }
              }
              int32_t all_ok = 1;
              for (int64_t k = 0; k < n_half_pts; k++) {
                if (p->fs_sym_pos[k] < 0 || p->fs_sym_neg[k] < 0) {
                  all_ok = 0;
                  break;
                }
              }
              p->fs_sym_all_present = all_ok;
            }
          } else {
            /* Unpaired fallback: full-ray gather/scatter map */
            p->gmap_full_pos = (int32_t *)malloc((size_t)ngpts * sizeof(int32_t));
            if (grid_span == PW_GRID_HALFSPACE) {
              p->gmap_full_neg = (int32_t *)malloc((size_t)ngpts * sizeof(int32_t));
            }
            for (int32_t g = 0; g < ngpts; g++) {
              int32_t l = g_hat[3LL * g + 0];
              int32_t m = g_hat[3LL * g + 1];
              int32_t n = g_hat[3LL * g + 2];
              int32_t lx0 = (l >= 0) ? l : (l + nx);
              int32_t iy0 = (m >= 0) ? m : (m + ny);
              int32_t iz0 = (n >= 0) ? n : (n + nz);
              p->gmap_full_pos[g] = self_yz_to_full[iz0 * ny + iy0] * nx + lx0;
              if (p->gmap_full_neg) {
                int32_t lxc = (lx0 == 0) ? 0 : (nx - lx0);
                int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
                int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
                p->gmap_full_neg[g] = self_yz_to_full[izc * ny + iyc] * nx + lxc;
              }
            }
          }
        }

        free(self_yz_to_full);
        free(self_yz_to_half);

        /* Build L2-hot 8192-point tile tables for full_lin & half_lin when strictly increasing */
        {
          const int32_t tile_sz = 8192;
          int ok_f = 1;
          for (int32_t ip = 0; ip < np && ok_f; ip++) {
            const int32_t nr = p->nray_full[ip];
            const int32_t *lin = p->full_lin + p->full_lin_off[ip];
            for (int32_t ir = 1; ir < nr; ir++) {
              if (lin[ir] <= lin[ir - 1]) { ok_f = 0; break; }
            }
          }
          if (ok_f && nyz > tile_sz) {
            int32_t nt = (int32_t)((nyz - 1) / tile_sz + 1);
            p->full_ntiles = nt;
            p->full_tile_off = (int32_t *)malloc((size_t)((nt + 1) * np) * sizeof(int32_t));
            for (int32_t ip = 0; ip < np; ip++) {
              const int32_t nr = p->nray_full[ip];
              const int32_t *lin = p->full_lin + p->full_lin_off[ip];
              int32_t ir = 0;
              for (int32_t it = 0; it < nt; it++) {
                while (ir < nr && lin[ir] < it * tile_sz) ir++;
                p->full_tile_off[it * np + ip] = ir;
              }
              p->full_tile_off[nt * np + ip] = nr;
            }
          }
          int ok_h = 1;
          for (int32_t ip = 0; ip < np && ok_h; ip++) {
            const int32_t nr = p->nray_half[ip];
            const int32_t *lin = p->half_lin + p->half_lin_off[ip];
            for (int32_t ir = 1; ir < nr; ir++) {
              if (lin[ir] <= lin[ir - 1]) { ok_h = 0; break; }
            }
          }
          const int64_t nyz_h = (int64_t)ny * nz_h;
          if (ok_h && nyz_h > tile_sz) {
            int32_t nt = (int32_t)((nyz_h - 1) / tile_sz + 1);
            p->half_ntiles = nt;
            p->half_tile_off = (int32_t *)malloc((size_t)((nt + 1) * np) * sizeof(int32_t));
            for (int32_t ip = 0; ip < np; ip++) {
              const int32_t nr = p->nray_half[ip];
              const int32_t *lin = p->half_lin + p->half_lin_off[ip];
              int32_t ir = 0;
              for (int32_t it = 0; it < nt; it++) {
                while (ir < nr && lin[ir] < it * tile_sz) ir++;
                p->half_tile_off[it * np + ip] = ir;
              }
              p->half_tile_off[nt * np + ip] = nr;
            }
          }
        }

        /* Allocate persistent MPI & ray buffers */
        p->rr_len = (sd_f > 0) ? sd_f : 1;
        int64_t sb_f = (int64_t)pf_self * nx;
        p->sb_len = (sb_f > 0) ? sb_f : 1;
        p->rr_buf = (fftw_complex *)fftw_alloc_complex((size_t)p->rr_len);
        p->sb_buf = (fftw_complex *)fftw_alloc_complex((size_t)p->sb_len);
        memset(p->rr_buf, 0, (size_t)p->rr_len * sizeof(fftw_complex));
        memset(p->sb_buf, 0, (size_t)p->sb_len * sizeof(fftw_complex));

        int64_t gh_len = (int64_t)nx * (p->is_half ? p->nrays_self_half : p->nrays_self_full);
        if (gh_len < 1) gh_len = 1;
        p->gin_half = (fftw_complex *)fftw_alloc_complex((size_t)gh_len);

        /* Allocate per-thread X-chunk workspaces (plane buffers allocated lazily per mode!) */
        p->thr = (pw_thr_ws_t *)calloc((size_t)nth, sizeof(pw_thr_ws_t));
        const size_t x_wrk_sz = (size_t)PW_X_CHUNK * (size_t)nx;
        for (int t = 0; t < nth; t++) {
          p->thr[t].x_a = (fftw_complex *)fftw_alloc_complex(x_wrk_sz > 0 ? x_wrk_sz : 1);
          p->thr[t].x_b = (fftw_complex *)fftw_alloc_complex(x_wrk_sz > 0 ? x_wrk_sz : 1);
        }

        /* Adaptive X-FFT threshold: B=8 chunked when sbuf > 4 MiB or nthreads > 1 */
        p->use_chunk_x_full =
            ((int64_t)pf_self * nx * 16LL > PW_X_CHUNK_THRESHOLD_BYTES || nth > 1) ? 1 : 0;
        p->use_chunk_x_half =
            ((int64_t)ph_self * nx * 16LL > PW_X_CHUNK_THRESHOLD_BYTES || nth > 1) ? 1 : 0;

        /* Create only X-FFT plans eagerly; R2C/C2R & C2C plane plans + buffers are lazy! */
#if defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
        if (nth > 1) fftw_plan_with_nthreads(1);
#endif
        const unsigned flag = cp2k_fftw_flag(plan_style);
        int n_x[1] = {nx};

        p->p_x_fw_b8 = fftw_plan_many_dft(
            1, n_x, PW_X_CHUNK, p->thr[0].x_a, NULL, 1, nx,
            p->thr[0].x_b, NULL, 1, nx, FFTW_FORWARD, flag);
        p->p_x_fw_b1 = fftw_plan_many_dft(
            1, n_x, 1, p->thr[0].x_a, NULL, 1, nx,
            p->thr[0].x_b, NULL, 1, nx, FFTW_FORWARD, flag);
        p->p_x_bw_b8 = fftw_plan_many_dft(
            1, n_x, PW_X_CHUNK, p->thr[0].x_a, NULL, 1, nx,
            p->thr[0].x_b, NULL, 1, nx, FFTW_BACKWARD, flag);
        p->p_x_bw_b1 = fftw_plan_many_dft(
            1, n_x, 1, p->thr[0].x_a, NULL, 1, nx,
            p->thr[0].x_b, NULL, 1, nx, FFTW_BACKWARD, flag);

        if (!p->use_chunk_x_half && p->nrays_self_half > 0) {
          p->p_x_str_fw_half = fftw_plan_many_dft(
              1, n_x, p->nrays_self_half, p->sb_buf, NULL, ph_self, 1,
              p->gin_half, NULL, 1, nx, FFTW_FORWARD, flag);
          p->p_x_str_bw_half = fftw_plan_many_dft(
              1, n_x, p->nrays_self_half, p->gin_half, NULL, 1, nx,
              p->sb_buf, NULL, ph_self, 1, FFTW_BACKWARD, flag);
        }
        if (!p->use_chunk_x_full && p->nrays_self_full > 0) {
          p->p_x_str_fw_full = fftw_plan_many_dft(
              1, n_x, p->nrays_self_full, p->sb_buf, NULL, pf_self, 1,
              p->gin_half, NULL, 1, nx, FFTW_FORWARD, flag);
          p->p_x_str_bw_full = fftw_plan_many_dft(
              1, n_x, p->nrays_self_full, p->gin_half, NULL, 1, nx,
              p->sb_buf, NULL, pf_self, 1, FFTW_BACKWARD, flag);
        }

#if defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
        if (nth > 1) fftw_plan_with_nthreads(nth);
#endif
        if (out_is_half) *out_is_half = p->is_half;
      }
    }
  }
  return slot;
}

static void ensure_r2c_plans(pw_plan_t *p) {
  if (p->r2c_plans_ready) return;
#ifdef _OPENMP
#pragma omp critical(cp2k_mlir_pw_plan_lock)
#endif
  {
    if (!p->r2c_plans_ready) {
      const int nth = p->nthreads;
      const int32_t ny = p->ny, nz = p->nz, nz_h = p->nz_h;
      const size_t r_pl_sz = 8ULL * (size_t)nz * (size_t)p->ny_pad_r;
      const size_t need_c = (size_t)ny * (size_t)nz_h;
      const int grow_c = (p->c_wrk_cap < need_c);
      for (int t = 0; t < nth; t++) {
        if (!p->thr[t].r_pl) {
          p->thr[t].r_pl = (double *)fftw_alloc_real(r_pl_sz > 0 ? r_pl_sz : 1);
        }
        if (grow_c) {
          if (p->thr[t].c_tmp) fftw_free(p->thr[t].c_tmp);
          if (p->thr[t].c_out) fftw_free(p->thr[t].c_out);
          p->thr[t].c_tmp = (fftw_complex *)fftw_alloc_complex(need_c > 0 ? need_c : 1);
          p->thr[t].c_out = (fftw_complex *)fftw_alloc_complex(need_c > 0 ? need_c : 1);
        }
      }
      if (grow_c) p->c_wrk_cap = need_c;

#if defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
      if (nth > 1) fftw_plan_with_nthreads(1);
#endif
      const unsigned flag = cp2k_fftw_flag(p->plan_style);
      int n_z[1] = {nz};
      int n_y[1] = {ny};
      p->p_r2c_z = fftw_plan_many_dft_r2c(
          1, n_z, ny, p->thr[0].r_pl, NULL, p->ny_pad_r, 1,
          p->thr[0].c_tmp, NULL, 1, nz_h, flag);
      p->p_c2c_y_half_fw = fftw_plan_many_dft(
          1, n_y, nz_h, p->thr[0].c_tmp, NULL, nz_h, 1,
          p->thr[0].c_out, NULL, 1, ny, FFTW_FORWARD, flag);
      p->p_c2c_y_half_bw = fftw_plan_many_dft(
          1, n_y, nz_h, p->thr[0].c_out, NULL, 1, ny,
          p->thr[0].c_tmp, NULL, nz_h, 1, FFTW_BACKWARD, flag);
      p->p_c2r_z = fftw_plan_many_dft_c2r(
          1, n_z, ny, p->thr[0].c_tmp, NULL, 1, nz_h,
          p->thr[0].r_pl, NULL, p->ny_pad_r, 1, flag);
#if defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
      if (nth > 1) fftw_plan_with_nthreads(nth);
#endif
      p->r2c_plans_ready = 1;
    }
  }
}

static void ensure_c2c_plans(pw_plan_t *p) {
  if (p->c2c_plans_ready) return;
#ifdef _OPENMP
#pragma omp critical(cp2k_mlir_pw_plan_lock)
#endif
  {
    if (!p->c2c_plans_ready) {
      const int nth = p->nthreads;
      const int32_t ny = p->ny, nz = p->nz;
      const size_t c_pl_sz = 4ULL * (size_t)nz * (size_t)p->ny_pad_c;
      const size_t need_c = (size_t)ny * (size_t)nz;
      const int grow_c = (p->c_wrk_cap < need_c);
      for (int t = 0; t < nth; t++) {
        if (!p->thr[t].c_pl) {
          p->thr[t].c_pl = (fftw_complex *)fftw_alloc_complex(c_pl_sz > 0 ? c_pl_sz : 1);
        }
        if (grow_c) {
          if (p->thr[t].c_tmp) fftw_free(p->thr[t].c_tmp);
          if (p->thr[t].c_out) fftw_free(p->thr[t].c_out);
          p->thr[t].c_tmp = (fftw_complex *)fftw_alloc_complex(need_c > 0 ? need_c : 1);
          p->thr[t].c_out = (fftw_complex *)fftw_alloc_complex(need_c > 0 ? need_c : 1);
        }
      }
      if (grow_c) p->c_wrk_cap = need_c;

#if defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
      if (nth > 1) fftw_plan_with_nthreads(1);
#endif
      const unsigned flag = cp2k_fftw_flag(p->plan_style);
      int n_z[1] = {nz};
      int n_y[1] = {ny};
      p->p_c2c_z_fw = fftw_plan_many_dft(
          1, n_z, ny, p->thr[0].c_pl, NULL, p->ny_pad_c, 1,
          p->thr[0].c_tmp, NULL, 1, nz, FFTW_FORWARD, flag);
      p->p_c2c_y_fw = fftw_plan_many_dft(
          1, n_y, nz, p->thr[0].c_tmp, NULL, nz, 1,
          p->thr[0].c_out, NULL, 1, ny, FFTW_FORWARD, flag);
      p->p_c2c_y_bw = fftw_plan_many_dft(
          1, n_y, nz, p->thr[0].c_out, NULL, 1, ny,
          p->thr[0].c_tmp, NULL, nz, 1, FFTW_BACKWARD, flag);
      p->p_c2c_z_bw = fftw_plan_many_dft(
          1, n_z, ny, p->thr[0].c_tmp, NULL, 1, nz,
          p->thr[0].c_pl, NULL, p->ny_pad_c, 1, FFTW_BACKWARD, flag);
#if defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
      if (nth > 1) fftw_plan_with_nthreads(nth);
#endif
      p->c2c_plans_ready = 1;
    }
  }
}

void cp2k_mlir_pw_get_mpi_bufs(
    int32_t handle, int32_t use_half,
    void **rr_buf, int64_t *rr_len,
    void **sb_buf, int64_t *sb_len,
    int32_t *fw_scount, int32_t *fw_sdispl,
    int32_t *fw_rcount, int32_t *fw_rdispl,
    int32_t *bw_scount, int32_t *bw_sdispl,
    int32_t *bw_rcount, int32_t *bw_rdispl) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t np = p->np;
  *rr_buf = (void *)p->rr_buf;
  *rr_len = p->rr_len;
  *sb_buf = (void *)p->sb_buf;
  *sb_len = p->sb_len;
  const size_t sz = (size_t)np * sizeof(int32_t);
  if (use_half && p->is_half) {
    memcpy(fw_scount, p->fw_sc_half, sz);
    memcpy(fw_sdispl, p->fw_sd_half, sz);
    memcpy(fw_rcount, p->fw_rc_half, sz);
    memcpy(fw_rdispl, p->fw_rd_half, sz);
    memcpy(bw_scount, p->bw_sc_half, sz);
    memcpy(bw_sdispl, p->bw_sd_half, sz);
    memcpy(bw_rcount, p->bw_rc_half, sz);
    memcpy(bw_rdispl, p->bw_rd_half, sz);
  } else {
    memcpy(fw_scount, p->fw_sc_full, sz);
    memcpy(fw_sdispl, p->fw_sd_full, sz);
    memcpy(fw_rcount, p->fw_rc_full, sz);
    memcpy(fw_rdispl, p->fw_rd_full, sz);
    memcpy(bw_scount, p->bw_sc_full, sz);
    memcpy(bw_sdispl, p->bw_sd_full, sz);
    memcpy(bw_rcount, p->bw_rc_full, sz);
    memcpy(bw_rdispl, p->bw_rd_full, sz);
  }
}

/* ============================================================================
 * 4. Shared Internal X-FFT & Ray-Packing Helpers
 * ============================================================================ */
static void exec_x_fw_chunked(const pw_plan_t *p, int32_t nrays, int32_t pitch,
                              const fftw_complex *sb, fftw_complex *gin) {
  const int32_t nx = p->nx;
  if (nrays <= 0) return;
#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nrays >= 32)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t r_lo = 0, r_hi = nrays;
    cp2k_mlir_omp_chunk_bounds(nrays, tid, nthr, &r_lo, &r_hi);
    fftw_complex *xa = p->thr[tid].x_a;
#else
  {
    const int64_t r_lo = 0, r_hi = nrays;
    fftw_complex *xa = p->thr[0].x_a;
#endif
    int64_t r0 = r_lo;
    for (; r0 + PW_X_CHUNK <= r_hi; r0 += PW_X_CHUNK) {
#if defined(__AVX512F__)
      for (int b = 0; b < PW_X_CHUNK; b += 4) {
        double *dsts[4];
        for (int k = 0; k < 4; k++) dsts[k] = (double *)(xa + (int64_t)(b + k) * nx);
        int32_t ix = 0;
        for (; ix + 4 <= nx; ix += 4) {
          transpose_4x4_cd((const double *)(sb + (int64_t)ix * pitch + r0 + b),
                           2LL * pitch, dsts, 2LL * ix);
        }
        for (; ix < nx; ix++) {
          const double *row = (const double *)(sb + (int64_t)ix * pitch + r0 + b);
          for (int k = 0; k < 4; k++) {
            dsts[k][2 * ix + 0] = row[2 * k + 0];
            dsts[k][2 * ix + 1] = row[2 * k + 1];
          }
        }
      }
#else
      for (int32_t ix = 0; ix < nx; ix++) {
        const fftw_complex *row = sb + (int64_t)ix * pitch + r0;
        for (int b = 0; b < PW_X_CHUNK; b++) {
          xa[(int64_t)b * nx + ix][0] = row[b][0];
          xa[(int64_t)b * nx + ix][1] = row[b][1];
        }
      }
#endif
      fftw_execute_dft(p->p_x_fw_b8, xa, gin + r0 * nx);
    }
    for (; r0 < r_hi; r0++) {
      for (int32_t ix = 0; ix < nx; ix++) {
        xa[ix][0] = sb[(int64_t)ix * pitch + r0][0];
        xa[ix][1] = sb[(int64_t)ix * pitch + r0][1];
      }
      fftw_execute_dft(p->p_x_fw_b1, xa, gin + r0 * nx);
    }
  }
}

static void exec_x_bw_chunked(const pw_plan_t *p, int32_t nrays, int32_t pitch,
                              const fftw_complex *gin, fftw_complex *sb) {
  const int32_t nx = p->nx;
  if (nrays <= 0) return;
#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nrays >= 32)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t r_lo = 0, r_hi = nrays;
    cp2k_mlir_omp_chunk_bounds(nrays, tid, nthr, &r_lo, &r_hi);
    fftw_complex *xb = p->thr[tid].x_b;
#else
  {
    const int64_t r_lo = 0, r_hi = nrays;
    fftw_complex *xb = p->thr[0].x_b;
#endif
    int64_t r0 = r_lo;
    for (; r0 + PW_X_CHUNK <= r_hi; r0 += PW_X_CHUNK) {
      fftw_execute_dft(p->p_x_bw_b8, (fftw_complex *)(gin + r0 * nx), xb);
#if defined(__AVX512F__)
      for (int b = 0; b < PW_X_CHUNK; b += 4) {
        double *srcs[4];
        for (int k = 0; k < 4; k++) srcs[k] = (double *)(xb + (int64_t)(b + k) * nx);
        int32_t ix = 0;
        for (; ix + 4 <= nx; ix += 4) {
          scatter_4x4_cd(srcs, 2LL * ix,
                         (double *)(sb + (int64_t)ix * pitch + r0 + b), 2LL * pitch);
        }
        for (; ix < nx; ix++) {
          double *row = (double *)(sb + (int64_t)ix * pitch + r0 + b);
          for (int k = 0; k < 4; k++) {
            row[2 * k + 0] = srcs[k][2 * ix + 0];
            row[2 * k + 1] = srcs[k][2 * ix + 1];
          }
        }
      }
#else
      for (int32_t ix = 0; ix < nx; ix++) {
        fftw_complex *row = sb + (int64_t)ix * pitch + r0;
        for (int b = 0; b < PW_X_CHUNK; b++) {
          row[b][0] = xb[(int64_t)b * nx + ix][0];
          row[b][1] = xb[(int64_t)b * nx + ix][1];
        }
      }
#endif
    }
    for (; r0 < r_hi; r0++) {
      fftw_execute_dft(p->p_x_bw_b1, (fftw_complex *)(gin + r0 * nx), xb);
      for (int32_t ix = 0; ix < nx; ix++) {
        sb[(int64_t)ix * pitch + r0][0] = xb[ix][0];
        sb[(int64_t)ix * pitch + r0][1] = xb[ix][1];
      }
    }
  }
  /* Zero pad row if pitch > nrays (so MPI sends deterministic bytes) */
  if (pitch > nrays) {
    for (int32_t ix = 0; ix < nx; ix++) {
      for (int32_t r = nrays; r < pitch; r++) {
        sb[(int64_t)ix * pitch + r][0] = 0.0;
        sb[(int64_t)ix * pitch + r][1] = 0.0;
      }
    }
  }
}

static inline void pack_plane_to_rr_direct(const pw_plan_t *p, int32_t ix,
                                           const fftw_complex *c_out,
                                           int32_t use_half) {
  const int32_t np = p->np;
  const int32_t *nray = use_half ? p->nray_half : p->nray_full;
  const int32_t *pitch = use_half ? p->pitch_half : p->pitch_full;
  const int32_t *sd = use_half ? p->fw_sd_half : p->fw_sd_full;
  const int32_t *lin = use_half ? p->half_lin : p->full_lin;
  const int32_t *off = use_half ? p->half_lin_off : p->full_lin_off;
  const int32_t *toff = use_half ? p->half_tile_off : p->full_tile_off;
  const int32_t ntiles = use_half ? p->half_ntiles : p->full_ntiles;
  const double *src = (const double *)c_out;

  if (toff && ntiles > 0) {
    for (int32_t it = 0; it < ntiles; it++) {
      const int32_t *row0 = toff + (int64_t)it * np;
      const int32_t *row1 = row0 + np;
      for (int32_t ip = 0; ip < np; ip++) {
        const int32_t ir0 = row0[ip];
        const int32_t len = row1[ip] - ir0;
        if (len <= 0) continue;
        const int32_t *idx = lin + off[ip] + ir0;
        double *dst = (double *)(p->rr_buf + (int64_t)sd[ip] +
                                 (int64_t)ix * pitch[ip] + ir0);
        if (idx[len - 1] - idx[0] == len - 1) {
          memcpy(dst, src + 2LL * idx[0], (size_t)len * 2 * sizeof(double));
        } else {
          int32_t k = 0;
#if defined(__SSE2__)
          for (; k + 4 <= len; k += 4) {
            __m128d v0 = _mm_loadu_pd(src + 2LL * idx[k + 0]);
            __m128d v1 = _mm_loadu_pd(src + 2LL * idx[k + 1]);
            __m128d v2 = _mm_loadu_pd(src + 2LL * idx[k + 2]);
            __m128d v3 = _mm_loadu_pd(src + 2LL * idx[k + 3]);
            _mm_storeu_pd(dst + 2LL * (k + 0), v0);
            _mm_storeu_pd(dst + 2LL * (k + 1), v1);
            _mm_storeu_pd(dst + 2LL * (k + 2), v2);
            _mm_storeu_pd(dst + 2LL * (k + 3), v3);
          }
#endif
          for (; k < len; k++) {
            dst[2LL * k + 0] = src[2LL * idx[k] + 0];
            dst[2LL * k + 1] = src[2LL * idx[k] + 1];
          }
        }
      }
    }
    for (int32_t ip = 0; ip < np; ip++) {
      const int32_t nr = nray[ip];
      const int32_t pr = pitch[ip];
      if (pr > nr && nr > 0) {
        double *dst = (double *)(p->rr_buf + (int64_t)sd[ip] + (int64_t)ix * pr);
        for (int32_t r = nr; r < pr; r++) {
          dst[2LL * r + 0] = 0.0;
          dst[2LL * r + 1] = 0.0;
        }
      }
    }
    return;
  }

  for (int32_t ip = 0; ip < np; ip++) {
    const int32_t nr = nray[ip];
    if (nr <= 0) continue;
    const int32_t pr = pitch[ip];
    const int32_t *idx = lin + off[ip];
    double *dst = (double *)(p->rr_buf + (int64_t)sd[ip] + (int64_t)ix * pr);
    int32_t ir = 0;
#if defined(__SSE2__)
    for (; ir + 4 <= nr; ir += 4) {
      __m128d v0 = _mm_loadu_pd(src + 2LL * idx[ir + 0]);
      __m128d v1 = _mm_loadu_pd(src + 2LL * idx[ir + 1]);
      __m128d v2 = _mm_loadu_pd(src + 2LL * idx[ir + 2]);
      __m128d v3 = _mm_loadu_pd(src + 2LL * idx[ir + 3]);
      _mm_storeu_pd(dst + 2LL * (ir + 0), v0);
      _mm_storeu_pd(dst + 2LL * (ir + 1), v1);
      _mm_storeu_pd(dst + 2LL * (ir + 2), v2);
      _mm_storeu_pd(dst + 2LL * (ir + 3), v3);
    }
#endif
    for (; ir < nr; ir++) {
      dst[2LL * ir + 0] = src[2LL * idx[ir] + 0];
      dst[2LL * ir + 1] = src[2LL * idx[ir] + 1];
    }
    for (int32_t r = nr; r < pr; r++) {
      dst[2LL * r + 0] = 0.0;
      dst[2LL * r + 1] = 0.0;
    }
  }
}

static inline void unpack_rr_to_plane_direct(const pw_plan_t *p, int32_t ix,
                                             fftw_complex *c_out,
                                             int32_t use_half) {
  const int32_t np = p->np;
  const int32_t *nray = use_half ? p->nray_half : p->nray_full;
  const int32_t *pitch = use_half ? p->pitch_half : p->pitch_full;
  const int32_t *rd = use_half ? p->bw_rd_half : p->bw_rd_full;
  const int32_t *lin = use_half ? p->half_lin : p->full_lin;
  const int32_t *off = use_half ? p->half_lin_off : p->full_lin_off;
  const int32_t *toff = use_half ? p->half_tile_off : p->full_tile_off;
  const int32_t ntiles = use_half ? p->half_ntiles : p->full_ntiles;
  double *dst = (double *)c_out;

  if (!p->is_full_plane) {
    const int64_t npts = (int64_t)p->ny * (use_half ? p->nz_h : p->nz);
    memset(dst, 0, (size_t)npts * 2 * sizeof(double));
  }
  if (toff && ntiles > 0) {
    for (int32_t it = 0; it < ntiles; it++) {
      const int32_t *row0 = toff + (int64_t)it * np;
      const int32_t *row1 = row0 + np;
      for (int32_t ip = 0; ip < np; ip++) {
        const int32_t ir0 = row0[ip];
        const int32_t len = row1[ip] - ir0;
        if (len <= 0) continue;
        const int32_t *idx = lin + off[ip] + ir0;
        const double *src = (const double *)(p->rr_buf + (int64_t)rd[ip] +
                                             (int64_t)ix * pitch[ip] + ir0);
        if (idx[len - 1] - idx[0] == len - 1) {
          memcpy(dst + 2LL * idx[0], src, (size_t)len * 2 * sizeof(double));
        } else {
          int32_t k = 0;
#if defined(__SSE2__)
          for (; k + 4 <= len; k += 4) {
            __m128d v0 = _mm_loadu_pd(src + 2LL * (k + 0));
            __m128d v1 = _mm_loadu_pd(src + 2LL * (k + 1));
            __m128d v2 = _mm_loadu_pd(src + 2LL * (k + 2));
            __m128d v3 = _mm_loadu_pd(src + 2LL * (k + 3));
            _mm_storeu_pd(dst + 2LL * idx[k + 0], v0);
            _mm_storeu_pd(dst + 2LL * idx[k + 1], v1);
            _mm_storeu_pd(dst + 2LL * idx[k + 2], v2);
            _mm_storeu_pd(dst + 2LL * idx[k + 3], v3);
          }
#endif
          for (; k < len; k++) {
            dst[2LL * idx[k] + 0] = src[2LL * k + 0];
            dst[2LL * idx[k] + 1] = src[2LL * k + 1];
          }
        }
      }
    }
    return;
  }

  for (int32_t ip = 0; ip < np; ip++) {
    const int32_t nr = nray[ip];
    if (nr <= 0) continue;
    const int32_t pr = pitch[ip];
    const int32_t *idx = lin + off[ip];
    const double *src = (const double *)(p->rr_buf + (int64_t)rd[ip] + (int64_t)ix * pr);
    int32_t ir = 0;
#if defined(__SSE2__)
    for (; ir + 4 <= nr; ir += 4) {
      __m128d v0 = _mm_loadu_pd(src + 2LL * (ir + 0));
      __m128d v1 = _mm_loadu_pd(src + 2LL * (ir + 1));
      __m128d v2 = _mm_loadu_pd(src + 2LL * (ir + 2));
      __m128d v3 = _mm_loadu_pd(src + 2LL * (ir + 3));
      _mm_storeu_pd(dst + 2LL * idx[ir + 0], v0);
      _mm_storeu_pd(dst + 2LL * idx[ir + 1], v1);
      _mm_storeu_pd(dst + 2LL * idx[ir + 2], v2);
      _mm_storeu_pd(dst + 2LL * idx[ir + 3], v3);
    }
#endif
    for (; ir < nr; ir++) {
      dst[2LL * idx[ir] + 0] = src[2LL * ir + 0];
      dst[2LL * idx[ir] + 1] = src[2LL * ir + 1];
    }
  }
}

/* ============================================================================
 * 5. Distributed Real (r3d <-> c1d) 3D FFT Stages
 * ============================================================================ */
void cp2k_mlir_pw_r3d_yz_fw_pack(int32_t handle, const double *r3d) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx_loc = p->nx_loc, ny = p->ny, nz = p->nz;
  if (nx_loc <= 0) return;
  if (!p->r2c_plans_ready) ensure_r2c_plans(p);
  const int64_t plane_sz = (int64_t)nz * p->ny_pad_r;

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nx_loc >= 2)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t x_lo = 0, x_hi = nx_loc;
    cp2k_mlir_omp_chunk_bounds(nx_loc, tid, nthr, &x_lo, &x_hi);
    pw_thr_ws_t *ws = &p->thr[tid];
#else
  {
    const int64_t x_lo = 0, x_hi = nx_loc;
    pw_thr_ws_t *ws = &p->thr[0];
#endif
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 8) {
      int32_t bx = (x0 + 8 <= x_hi) ? 8 : (int32_t)(x_hi - x0);
      extract_r3d_strip(r3d, nx_loc, ny, nz, (int32_t)x0, bx, p->ny_pad_r, ws->r_pl);
      for (int32_t b = 0; b < bx; b++) {
        fftw_execute_dft_r2c(p->p_r2c_z, ws->r_pl + (int64_t)b * plane_sz, ws->c_tmp);
        fftw_execute_dft(p->p_c2c_y_half_fw, ws->c_tmp, ws->c_out);
        if (p->is_half) {
          pack_plane_to_rr_direct(p, (int32_t)(x0 + b), ws->c_out, 1);
        } else {
          /* Unpaired fallback: reconstruct iz0 >= nz_h via precomputed full_r2c_src */
          const double *src = (const double *)ws->c_out;
          for (int32_t ip = 0; ip < p->np; ip++) {
            const int32_t nr = p->nray_full[ip];
            if (nr <= 0) continue;
            const int32_t pr = p->pitch_full[ip];
            const int32_t *rmap = p->full_r2c_src + p->full_lin_off[ip];
            double *dst = (double *)(p->rr_buf + (int64_t)p->fw_sd_full[ip] +
                                     (int64_t)(x0 + b) * pr);
            for (int32_t ir = 0; ir < nr; ir++) {
              int32_t m = rmap[ir];
              if (m >= 0) {
                dst[2LL * ir + 0] = src[2LL * m + 0];
                dst[2LL * ir + 1] = src[2LL * m + 1];
              } else {
                int32_t mc = ~m;
                dst[2LL * ir + 0] =  src[2LL * mc + 0];
                dst[2LL * ir + 1] = -src[2LL * mc + 1];
              }
            }
            for (int32_t r = nr; r < pr; r++) {
              dst[2LL * r + 0] = 0.0; dst[2LL * r + 1] = 0.0;
            }
          }
        }
      }
    }
  }
}

void cp2k_mlir_pw_r3d_x_fw_gather(int32_t handle, double scale, double *pw_c1d) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t ngpts = p->ngpts;
  if (p->is_half) {
    const int32_t nr = p->nrays_self_half;
    const int32_t pr = p->pitch_half[p->my_pos];
    if (nr > 0) {
      if (p->use_chunk_x_half || !p->p_x_str_fw_half) {
        exec_x_fw_chunked(p, nr, pr, p->sb_buf, p->gin_half);
      } else {
        fftw_execute_dft(p->p_x_str_fw_half, p->sb_buf, p->gin_half);
      }
    }
    if (ngpts <= 0 || !p->gmap_half_gather) return;
    const double *src = (const double *)p->gin_half;
    const int32_t *gmap = p->gmap_half_gather;
#ifdef _OPENMP
#pragma omp parallel if (p->nthreads > 1 && ngpts >= 4096)
    {
      const int tid = omp_get_thread_num();
      const int nthr = omp_get_num_threads();
      int64_t g0 = 0, g1 = ngpts;
      cp2k_mlir_omp_chunk_bounds(ngpts, tid, nthr, &g0, &g1);
#else
    {
      const int64_t g0 = 0, g1 = ngpts;
#endif
      for (int64_t g = g0; g < g1; g++) {
        if (g + 16 < g1) {
          int32_t pm = gmap[g + 16];
          int32_t pi = (pm >= 0) ? pm : ~pm;
          __builtin_prefetch(src + 2LL * pi, 0, 3);
        }
        int32_t m = gmap[g];
        if (m >= 0) {
          pw_c1d[2LL * g + 0] = scale * src[2LL * m + 0];
          pw_c1d[2LL * g + 1] = scale * src[2LL * m + 1];
        } else {
          int32_t mc = ~m;
          pw_c1d[2LL * g + 0] =  scale * src[2LL * mc + 0];
          pw_c1d[2LL * g + 1] = -scale * src[2LL * mc + 1];
        }
      }
    }
  } else {
    const int32_t nr = p->nrays_self_full;
    const int32_t pr = p->pitch_full[p->my_pos];
    if (nr > 0) {
      if (p->use_chunk_x_full || !p->p_x_str_fw_full) {
        exec_x_fw_chunked(p, nr, pr, p->sb_buf, p->gin_half);
      } else {
        fftw_execute_dft(p->p_x_str_fw_full, p->sb_buf, p->gin_half);
      }
    }
    if (ngpts <= 0 || !p->gmap_full_pos) return;
    const double *src = (const double *)p->gin_half;
    const int32_t *gmap = p->gmap_full_pos;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (p->nthreads > 1 && ngpts >= 4096)
#endif
    for (int64_t g = 0; g < ngpts; g++) {
      if (g + 16 < ngpts) __builtin_prefetch(src + 2LL * gmap[g + 16], 0, 3);
      int32_t idx = gmap[g];
      pw_c1d[2LL * g + 0] = scale * src[2LL * idx + 0];
      pw_c1d[2LL * g + 1] = scale * src[2LL * idx + 1];
    }
  }
}

void cp2k_mlir_pw_r3d_scatter_x_bw(int32_t handle, const double *pw_c1d) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx = p->nx, ngpts = p->ngpts;
  if (p->is_half) {
    const int32_t nr = p->nrays_self_half;
    const int32_t pr = p->pitch_half[p->my_pos];
    const int64_t n_pts = (int64_t)nx * nr;
    double *dst = (double *)p->gin_half;

    if (nr > 0) {
      if (p->grid_span == PW_GRID_HALFSPACE) {
        /* Zero half-size gin_half, write ~1% z=0/nz/2 pos entries, then 100% neg (conj) */
        memset(dst, 0, (size_t)n_pts * 2 * sizeof(double));
        for (int32_t k = 0; k < p->hs_n_pos; k++) {
          int32_t g = p->hs_scat_pos_gpt[k];
          int32_t d = p->hs_scat_pos_dst[k];
          dst[2LL * d + 0] = pw_c1d[2LL * g + 0];
          dst[2LL * d + 1] = pw_c1d[2LL * g + 1];
        }
        const int32_t *sneg = p->hs_scat_neg;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (p->nthreads > 1 && ngpts >= 4096)
#endif
        for (int64_t g = 0; g < ngpts; g++) {
          if (g + 24 < ngpts) __builtin_prefetch(dst + 2LL * sneg[g + 24], 1, 3);
          int32_t d = sneg[g];
          dst[2LL * d + 0] =  pw_c1d[2LL * g + 0];
          dst[2LL * d + 1] = -pw_c1d[2LL * g + 1];
        }
        /* Enforce exact Hermitian symmetry on z==nz/2 plane & self-conjugate corners */
        for (int32_t k = 0; k < p->hs_n_nyq_pairs; k++) {
          int32_t a = p->hs_nyq_pair_a[k], b = p->hs_nyq_pair_b[k];
          double ar = dst[2LL * a + 0], ai = dst[2LL * a + 1];
          double br = dst[2LL * b + 0], bi = dst[2LL * b + 1];
          double sr = 0.5 * (ar + br), si = 0.5 * (ai - bi);
          dst[2LL * a + 0] = sr; dst[2LL * a + 1] =  si;
          dst[2LL * b + 0] = sr; dst[2LL * b + 1] = -si;
        }
        for (int32_t k = 0; k < p->hs_n_self_conj; k++) {
          dst[2LL * p->hs_self_conj_dst[k] + 1] = 0.0;
        }
      } else {
        /* Paired FULLSPACE: sequential write to gin_half with exact Hermitian symmetrization:
         * gin_half[k] = 0.5 * (pw[pos[k]] + conj(pw[neg[k]])) — 100% exact even for non-Hermitian! */
        const int32_t *spos = p->fs_sym_pos;
        const int32_t *sneg = p->fs_sym_neg;
        if (p->fs_sym_all_present) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (p->nthreads > 1 && n_pts >= 4096)
#endif
          for (int64_t k = 0; k < n_pts; k++) {
            if (k + 16 < n_pts) {
              __builtin_prefetch(pw_c1d + 2LL * spos[k + 16], 0, 3);
              __builtin_prefetch(pw_c1d + 2LL * sneg[k + 16], 0, 3);
            }
            int32_t gp = spos[k], gn = sneg[k];
            dst[2LL * k + 0] = 0.5 * (pw_c1d[2LL * gp + 0] + pw_c1d[2LL * gn + 0]);
            dst[2LL * k + 1] = 0.5 * (pw_c1d[2LL * gp + 1] - pw_c1d[2LL * gn + 1]);
          }
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (p->nthreads > 1 && n_pts >= 4096)
#endif
          for (int64_t k = 0; k < n_pts; k++) {
            int32_t gp = spos[k], gn = sneg[k];
            double pr_v = (gp >= 0) ? pw_c1d[2LL * gp + 0] : 0.0;
            double pi_v = (gp >= 0) ? pw_c1d[2LL * gp + 1] : 0.0;
            double nr_v = (gn >= 0) ? pw_c1d[2LL * gn + 0] : 0.0;
            double ni_v = (gn >= 0) ? pw_c1d[2LL * gn + 1] : 0.0;
            dst[2LL * k + 0] = 0.5 * (pr_v + nr_v);
            dst[2LL * k + 1] = 0.5 * (pi_v - ni_v);
          }
        }
      }
      if (p->use_chunk_x_half || !p->p_x_str_bw_half) {
        exec_x_bw_chunked(p, nr, pr, p->gin_half, p->sb_buf);
      } else {
        fftw_execute_dft(p->p_x_str_bw_half, p->gin_half, p->sb_buf);
        if (pr > nr) {
          for (int32_t ix = 0; ix < nx; ix++) {
            for (int32_t r = nr; r < pr; r++) {
              p->sb_buf[(int64_t)ix * pr + r][0] = 0.0;
              p->sb_buf[(int64_t)ix * pr + r][1] = 0.0;
            }
          }
        }
      }
    }
  } else {
    /* Unpaired fallback: scatter to full gin_half buffer */
    const int32_t nr = p->nrays_self_full;
    const int32_t pr = p->pitch_full[p->my_pos];
    const int64_t n_pts = (int64_t)nx * nr;
    double *dst = (double *)p->gin_half;
    if (nr > 0) {
      if (p->grid_span != PW_GRID_FULLSPACE || p->spherical || (int64_t)ngpts != n_pts) {
        memset(dst, 0, (size_t)n_pts * 2 * sizeof(double));
      }
      if (p->gmap_full_pos) {
        for (int64_t g = 0; g < ngpts; g++) {
          int32_t d = p->gmap_full_pos[g];
          dst[2LL * d + 0] = pw_c1d[2LL * g + 0];
          dst[2LL * d + 1] = pw_c1d[2LL * g + 1];
        }
      }
      if (p->gmap_full_neg) {
        for (int64_t g = 0; g < ngpts; g++) {
          int32_t d = p->gmap_full_neg[g];
          dst[2LL * d + 0] =  pw_c1d[2LL * g + 0];
          dst[2LL * d + 1] = -pw_c1d[2LL * g + 1];
        }
      }
      if (p->use_chunk_x_full || !p->p_x_str_bw_full) {
        exec_x_bw_chunked(p, nr, pr, p->gin_half, p->sb_buf);
      } else {
        fftw_execute_dft(p->p_x_str_bw_full, p->gin_half, p->sb_buf);
        if (pr > nr) {
          for (int32_t ix = 0; ix < nx; ix++) {
            for (int32_t r = nr; r < pr; r++) {
              p->sb_buf[(int64_t)ix * pr + r][0] = 0.0;
              p->sb_buf[(int64_t)ix * pr + r][1] = 0.0;
            }
          }
        }
      }
    }
  }
}

void cp2k_mlir_pw_r3d_yz_bw_unpack(int32_t handle, double *r3d) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx_loc = p->nx_loc, ny = p->ny, nz = p->nz;
  if (nx_loc <= 0) return;
  if (!p->r2c_plans_ready) ensure_r2c_plans(p);
  const int64_t plane_sz = (int64_t)nz * p->ny_pad_r;
  const int64_t half_plane_pts = (int64_t)ny * p->nz_h;

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nx_loc >= 2)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t x_lo = 0, x_hi = nx_loc;
    cp2k_mlir_omp_chunk_bounds(nx_loc, tid, nthr, &x_lo, &x_hi);
    pw_thr_ws_t *ws = &p->thr[tid];
#else
  {
    const int64_t x_lo = 0, x_hi = nx_loc;
    pw_thr_ws_t *ws = &p->thr[0];
#endif
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 8) {
      int32_t bx = (x0 + 8 <= x_hi) ? 8 : (int32_t)(x_hi - x0);
      for (int32_t b = 0; b < bx; b++) {
        if (p->is_half) {
          unpack_rr_to_plane_direct(p, (int32_t)(x0 + b), ws->c_out, 1);
        } else {
          /* Unpaired fallback: Hermitian-symmetrize full received rays into half-Z c_out */
          double *dst = (double *)ws->c_out;
          memset(dst, 0, (size_t)half_plane_pts * 2 * sizeof(double));
          for (int32_t ip = 0; ip < p->np; ip++) {
            const int32_t nr = p->nray_full[ip];
            if (nr <= 0) continue;
            const int32_t pr = p->pitch_full[ip];
            const int32_t off = p->full_lin_off[ip];
            const int32_t *dmap = p->full_c2r_dst + off;
            const int32_t *cmap = p->full_c2r_conj + off;
            const int32_t *mmap = p->full_c2r_mir + off;
            const double *src = (const double *)(p->rr_buf + (int64_t)p->bw_rd_full[ip] +
                                                 (int64_t)(x0 + b) * pr);
            for (int32_t ir = 0; ir < nr; ir++) {
              double vr = 0.5 * src[2LL * ir + 0];
              double vi = 0.5 * src[2LL * ir + 1];
              int32_t d = dmap[ir];
              int32_t c = cmap[ir];
              if (c == 0) {
                dst[2LL * d + 0] += vr;
                dst[2LL * d + 1] += vi;
              } else if (c == 1) {
                dst[2LL * d + 0] += vr;
                dst[2LL * d + 1] -= vi;
              } else {
                int32_t m = mmap[ir];
                dst[2LL * d + 0] += vr;
                dst[2LL * d + 1] += vi;
                dst[2LL * m + 0] += vr;
                dst[2LL * m + 1] -= vi;
              }
            }
          }
        }
        fftw_execute_dft(p->p_c2c_y_half_bw, ws->c_out, ws->c_tmp);
        fftw_execute_dft_c2r(p->p_c2r_z, ws->c_tmp, ws->r_pl + (int64_t)b * plane_sz);
      }
      scatter_r3d_strip(ws->r_pl, nx_loc, ny, nz, (int32_t)x0, bx, p->ny_pad_r, r3d);
    }
  }
}

/* ============================================================================
 * 6. Distributed Complex (c3d <-> c1d) 3D FFT Stages (Cache-Local 2x1D C2C)
 * ============================================================================ */
void cp2k_mlir_pw_c3d_yz_fw_pack(int32_t handle, const double *c3d) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx_loc = p->nx_loc, ny = p->ny, nz = p->nz;
  if (nx_loc <= 0) return;
  if (!p->c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = (int64_t)nz * p->ny_pad_c;

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nx_loc >= 2)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t x_lo = 0, x_hi = nx_loc;
    cp2k_mlir_omp_chunk_bounds(nx_loc, tid, nthr, &x_lo, &x_hi);
    pw_thr_ws_t *ws = &p->thr[tid];
#else
  {
    const int64_t x_lo = 0, x_hi = nx_loc;
    pw_thr_ws_t *ws = &p->thr[0];
#endif
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      int32_t bx = (x0 + 4 <= x_hi) ? 4 : (int32_t)(x_hi - x0);
      extract_c3d_strip(c3d, nx_loc, ny, nz, (int32_t)x0, bx, p->ny_pad_c, (double *)ws->c_pl);
      for (int32_t b = 0; b < bx; b++) {
        fftw_execute_dft(p->p_c2c_z_fw, ws->c_pl + (int64_t)b * plane_c, ws->c_tmp);
        fftw_execute_dft(p->p_c2c_y_fw, ws->c_tmp, ws->c_out);
        pack_plane_to_rr_direct(p, (int32_t)(x0 + b), ws->c_out, 0);
      }
    }
  }
}

void cp2k_mlir_pw_c3d_x_fw(int32_t handle, double *gin) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nr = p->nrays_self_full;
  const int32_t pr = p->pitch_full[p->my_pos];
  if (nr <= 0) return;
  if (p->use_chunk_x_full || !p->p_x_str_fw_full) {
    exec_x_fw_chunked(p, nr, pr, p->sb_buf, (fftw_complex *)gin);
  } else {
    fftw_execute_dft(p->p_x_str_fw_full, p->sb_buf, (fftw_complex *)gin);
  }
}

void cp2k_mlir_pw_c3d_x_bw(int32_t handle, const double *gin) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nr = p->nrays_self_full;
  const int32_t pr = p->pitch_full[p->my_pos];
  if (nr <= 0) return;
  if (p->use_chunk_x_full || !p->p_x_str_bw_full) {
    exec_x_bw_chunked(p, nr, pr, (const fftw_complex *)gin, p->sb_buf);
  } else {
    fftw_execute_dft(p->p_x_str_bw_full, (fftw_complex *)gin, p->sb_buf);
    if (pr > nr) {
      for (int32_t ix = 0; ix < p->nx; ix++) {
        for (int32_t r = nr; r < pr; r++) {
          p->sb_buf[(int64_t)ix * pr + r][0] = 0.0;
          p->sb_buf[(int64_t)ix * pr + r][1] = 0.0;
        }
      }
    }
  }
}

void cp2k_mlir_pw_c3d_yz_bw_unpack(int32_t handle, double *c3d) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx_loc = p->nx_loc, ny = p->ny, nz = p->nz;
  if (nx_loc <= 0) return;
  if (!p->c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = (int64_t)nz * p->ny_pad_c;

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nx_loc >= 2)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t x_lo = 0, x_hi = nx_loc;
    cp2k_mlir_omp_chunk_bounds(nx_loc, tid, nthr, &x_lo, &x_hi);
    pw_thr_ws_t *ws = &p->thr[tid];
#else
  {
    const int64_t x_lo = 0, x_hi = nx_loc;
    pw_thr_ws_t *ws = &p->thr[0];
#endif
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      int32_t bx = (x0 + 4 <= x_hi) ? 4 : (int32_t)(x_hi - x0);
      for (int32_t b = 0; b < bx; b++) {
        unpack_rr_to_plane_direct(p, (int32_t)(x0 + b), ws->c_out, 0);
        fftw_execute_dft(p->p_c2c_y_bw, ws->c_out, ws->c_tmp);
        fftw_execute_dft(p->p_c2c_z_bw, ws->c_tmp, ws->c_pl + (int64_t)b * plane_c);
      }
      scatter_c3d_strip((double *)ws->c_pl, nx_loc, ny, nz, (int32_t)x0, bx, p->ny_pad_c, c3d);
    }
  }
}

/* ============================================================================
 * 7. Fused Ray-Space Spin-Paired XC Gradient & Divergence (Zero tmp_c/tmp_g!)
 * ============================================================================ */
static void ensure_z_rays(pw_plan_t *p) {
  const int64_t need = (int64_t)p->nx * p->nrays_self_full;
  if (need <= 0) return;
  if (p->z_rays && p->z_rays_len >= need) return;
  if (p->z_rays) fftw_free(p->z_rays);
  p->z_rays = (fftw_complex *)fftw_alloc_complex((size_t)need);
  p->z_rays_len = need;
}

static inline double miller_g_eff(int32_t k0, int32_t n, double b_dir, int32_t nyq) {
  int32_t k = (k0 <= (n - 1) / 2) ? k0 : (k0 - n);
  return (k == nyq) ? 0.0 : (b_dir * (double)k);
}

static inline void call_mlir_ig_vec(int32_t n, const double *g_vec,
                                    const double *z_in, double alpha,
                                    double *z_out, int32_t accum) {
  int32_t i = 0;
  if (accum) {
    for (; i + PW_TILE <= n; i += PW_TILE) {
      pw_ray_ig_vec_accum_tile64(g_vec + i, z_in + 2LL * i, alpha, z_out + 2LL * i);
    }
    for (; i < n; i++) {
      double g = g_vec[i] * alpha;
      z_out[2LL * i + 0] += -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] +=  g * z_in[2LL * i + 0];
    }
  } else {
    for (; i + PW_TILE <= n; i += PW_TILE) {
      pw_ray_ig_vec_over_tile64(g_vec + i, z_in + 2LL * i, alpha, z_out + 2LL * i);
    }
    for (; i < n; i++) {
      double g = g_vec[i] * alpha;
      z_out[2LL * i + 0] = -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] =  g * z_in[2LL * i + 0];
    }
  }
}

static inline void call_mlir_ig_const(int32_t n, const double *z_in,
                                      double g_val, double *z_out,
                                      int32_t accum) {
  int32_t i = 0;
  if (accum) {
    for (; i + PW_TILE <= n; i += PW_TILE) {
      pw_ray_ig_const_accum_tile64(z_in + 2LL * i, g_val, z_out + 2LL * i);
    }
    for (; i < n; i++) {
      z_out[2LL * i + 0] += -g_val * z_in[2LL * i + 1];
      z_out[2LL * i + 1] +=  g_val * z_in[2LL * i + 0];
    }
  } else {
    for (; i + PW_TILE <= n; i += PW_TILE) {
      pw_ray_ig_const_over_tile64(z_in + 2LL * i, g_val, z_out + 2LL * i);
    }
    for (; i < n; i++) {
      z_out[2LL * i + 0] = -g_val * z_in[2LL * i + 1];
      z_out[2LL * i + 1] =  g_val * z_in[2LL * i + 0];
    }
  }
}

static inline void call_mlir_scale_complex(int32_t n, const double *z_in,
                                           double scale, double *z_out) {
  int32_t i = 0;
  for (; i + PW_TILE <= n; i += PW_TILE) {
    pw_scale_complex_tile64(z_in + 2LL * i, scale, z_out + 2LL * i);
  }
  for (; i < n; i++) {
    z_out[2LL * i + 0] = scale * z_in[2LL * i + 0];
    z_out[2LL * i + 1] = scale * z_in[2LL * i + 1];
  }
}

void cp2k_mlir_pw_pair_yz_fw_pack(int32_t handle,
                                  const double *a, const double *b,
                                  double sa, double sb) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx_loc = p->nx_loc, ny = p->ny, nz = p->nz;
  if (nx_loc <= 0) return;
  if (!p->c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = (int64_t)nz * p->ny_pad_c;
  const int32_t ny_pad = p->ny_pad_c;

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nx_loc >= 2)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t x_lo = 0, x_hi = nx_loc;
    cp2k_mlir_omp_chunk_bounds(nx_loc, tid, nthr, &x_lo, &x_hi);
    pw_thr_ws_t *ws = &p->thr[tid];
#else
  {
    const int64_t x_lo = 0, x_hi = nx_loc;
    pw_thr_ws_t *ws = &p->thr[0];
#endif
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      int32_t bx = (x0 + 4 <= x_hi) ? 4 : (int32_t)(x_hi - x0);
      double *pl = (double *)ws->c_pl;
#if defined(__AVX512F__)
      if (bx == 4) {
        double *dsts[4];
        for (int k = 0; k < 4; k++) dsts[k] = pl + 2LL * (int64_t)k * plane_c;
        const __m256d vsa = _mm256_set1_pd(sa);
        const __m256d vsb = _mm256_set1_pd(sb);
        for (int32_t iz = 0; iz < nz; iz++) {
          const double *za = a + ((int64_t)iz * ny) * nx_loc + x0;
          const double *zb = b + ((int64_t)iz * ny) * nx_loc + x0;
          int32_t iy = 0;
          for (; iy + 4 <= ny; iy += 4) {
            __m512d r0 = pack_pair4_to_zmm(za + (int64_t)(iy + 0) * nx_loc,
                                           zb + (int64_t)(iy + 0) * nx_loc, vsa, vsb);
            __m512d r1 = pack_pair4_to_zmm(za + (int64_t)(iy + 1) * nx_loc,
                                           zb + (int64_t)(iy + 1) * nx_loc, vsa, vsb);
            __m512d r2 = pack_pair4_to_zmm(za + (int64_t)(iy + 2) * nx_loc,
                                           zb + (int64_t)(iy + 2) * nx_loc, vsa, vsb);
            __m512d r3 = pack_pair4_to_zmm(za + (int64_t)(iy + 3) * nx_loc,
                                           zb + (int64_t)(iy + 3) * nx_loc, vsa, vsb);
            transpose_4x4_zmm(r0, r1, r2, r3, dsts, 2LL * ((int64_t)iz * ny_pad + iy));
          }
          for (; iy < ny; iy++) {
            const double *ra = za + (int64_t)iy * nx_loc;
            const double *rb = zb + (int64_t)iy * nx_loc;
            for (int k = 0; k < 4; k++) {
              double *dst = dsts[k] + 2LL * ((int64_t)iz * ny_pad + iy);
              dst[0] = sa * ra[k];
              dst[1] = sb * rb[k];
            }
          }
        }
      } else
#endif
      {
        for (int32_t iz = 0; iz < nz; iz++) {
          const double *za = a + ((int64_t)iz * ny) * nx_loc + x0;
          const double *zb = b + ((int64_t)iz * ny) * nx_loc + x0;
          for (int32_t iy = 0; iy < ny; iy++) {
            const double *ra = za + (int64_t)iy * nx_loc;
            const double *rb = zb + (int64_t)iy * nx_loc;
            for (int32_t k = 0; k < bx; k++) {
              double *dst = pl + 2LL * ((int64_t)k * plane_c + (int64_t)iz * ny_pad + iy);
              dst[0] = sa * ra[k];
              dst[1] = sb * rb[k];
            }
          }
        }
      }
      for (int32_t k = 0; k < bx; k++) {
        fftw_execute_dft(p->p_c2c_z_fw, ws->c_pl + (int64_t)k * plane_c, ws->c_tmp);
        fftw_execute_dft(p->p_c2c_y_fw, ws->c_tmp, ws->c_out);
        pack_plane_to_rr_direct(p, (int32_t)(x0 + k), ws->c_out, 0);
      }
    }
  }
}

void cp2k_mlir_pw_pair_scaled_yz_fw_pack(int32_t handle,
                                         const double *a, const double *b,
                                         const double *scale_a, const double *scale_b,
                                         double sa, double sb) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx_loc = p->nx_loc, ny = p->ny, nz = p->nz;
  if (nx_loc <= 0) return;
  if (!p->c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = (int64_t)nz * p->ny_pad_c;
  const int32_t ny_pad = p->ny_pad_c;

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nx_loc >= 2)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t x_lo = 0, x_hi = nx_loc;
    cp2k_mlir_omp_chunk_bounds(nx_loc, tid, nthr, &x_lo, &x_hi);
    pw_thr_ws_t *ws = &p->thr[tid];
#else
  {
    const int64_t x_lo = 0, x_hi = nx_loc;
    pw_thr_ws_t *ws = &p->thr[0];
#endif
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      int32_t bx = (x0 + 4 <= x_hi) ? 4 : (int32_t)(x_hi - x0);
      double *pl = (double *)ws->c_pl;
#if defined(__AVX512F__)
      if (bx == 4) {
        double *dsts[4];
        for (int k = 0; k < 4; k++) dsts[k] = pl + 2LL * (int64_t)k * plane_c;
        const __m256d vsa = _mm256_set1_pd(sa);
        const __m256d vsb = _mm256_set1_pd(sb);
        for (int32_t iz = 0; iz < nz; iz++) {
          const int64_t zoff = ((int64_t)iz * ny) * nx_loc + x0;
          int32_t iy = 0;
          for (; iy + 4 <= ny; iy += 4) {
            __m512d r[4];
            for (int m = 0; m < 4; m++) {
              const int64_t roff = zoff + (int64_t)(iy + m) * nx_loc;
              __m256d va = _mm256_mul_pd(vsa, _mm256_mul_pd(_mm256_loadu_pd(scale_a + roff),
                                                            _mm256_loadu_pd(a + roff)));
              __m256d vb = _mm256_mul_pd(vsb, _mm256_mul_pd(_mm256_loadu_pd(scale_b + roff),
                                                            _mm256_loadu_pd(b + roff)));
              r[m] = pack_pair4_vals_to_zmm(va, vb);
            }
            transpose_4x4_zmm(r[0], r[1], r[2], r[3], dsts,
                              2LL * ((int64_t)iz * ny_pad + iy));
          }
          for (; iy < ny; iy++) {
            const int64_t roff = zoff + (int64_t)iy * nx_loc;
            for (int k = 0; k < 4; k++) {
              double *dst = dsts[k] + 2LL * ((int64_t)iz * ny_pad + iy);
              dst[0] = sa * (scale_a[roff + k] * a[roff + k]);
              dst[1] = sb * (scale_b[roff + k] * b[roff + k]);
            }
          }
        }
      } else
#endif
      {
        for (int32_t iz = 0; iz < nz; iz++) {
          const int64_t zoff = ((int64_t)iz * ny) * nx_loc + x0;
          for (int32_t iy = 0; iy < ny; iy++) {
            const int64_t roff = zoff + (int64_t)iy * nx_loc;
            for (int32_t k = 0; k < bx; k++) {
              double *dst = pl + 2LL * ((int64_t)k * plane_c + (int64_t)iz * ny_pad + iy);
              dst[0] = sa * (scale_a[roff + k] * a[roff + k]);
              dst[1] = sb * (scale_b[roff + k] * b[roff + k]);
            }
          }
        }
      }
      for (int32_t k = 0; k < bx; k++) {
        fftw_execute_dft(p->p_c2c_z_fw, ws->c_pl + (int64_t)k * plane_c, ws->c_tmp);
        fftw_execute_dft(p->p_c2c_y_fw, ws->c_tmp, ws->c_out);
        pack_plane_to_rr_direct(p, (int32_t)(x0 + k), ws->c_out, 0);
      }
    }
  }
}

void cp2k_mlir_pw_xc_div_post_yz_fw_pack(
    int32_t handle, int32_t is_first, int32_t has_tot, double drho_cutoff,
    double *da, const double *na, double *db, const double *nb,
    double *dt, const double *nt, const double *dra, const double *drb) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx_loc = p->nx_loc, ny = p->ny, nz = p->nz;
  if (nx_loc <= 0) return;
  if (!p->c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = (int64_t)nz * p->ny_pad_c;
  const int32_t ny_pad = p->ny_pad_c;

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nx_loc >= 2)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t x_lo = 0, x_hi = nx_loc;
    cp2k_mlir_omp_chunk_bounds(nx_loc, tid, nthr, &x_lo, &x_hi);
    pw_thr_ws_t *ws = &p->thr[tid];
#else
  {
    const int64_t x_lo = 0, x_hi = nx_loc;
    pw_thr_ws_t *ws = &p->thr[0];
#endif
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      int32_t bx = (x0 + 4 <= x_hi) ? 4 : (int32_t)(x_hi - x0);
      double *pl = (double *)ws->c_pl;
#if defined(__AVX512F__)
      if (bx == 4) {
        double *dsts[4];
        for (int k = 0; k < 4; k++) dsts[k] = pl + 2LL * (int64_t)k * plane_c;
        const __m256d vcut = _mm256_set1_pd(drho_cutoff);
        const __m256d vsign = _mm256_set1_pd(-0.0);
        for (int32_t iz = 0; iz < nz; iz++) {
          const int64_t zoff = ((int64_t)iz * ny) * nx_loc + x0;
          int32_t iy = 0;
          for (; iy + 4 <= ny; iy += 4) {
            __m512d r[4];
            for (int m = 0; m < 4; m++) {
              const int64_t roff = zoff + (int64_t)(iy + m) * nx_loc;
              __m256d vfa = _mm256_loadu_pd(da + roff);
              __m256d vfb = _mm256_loadu_pd(db + roff);
              if (is_first) {
                __m256d vdena = _mm256_max_pd(_mm256_loadu_pd(na + roff), vcut);
                __m256d vdenb = _mm256_max_pd(_mm256_loadu_pd(nb + roff), vcut);
                vfa = _mm256_div_pd(_mm256_xor_pd(vfa, vsign), vdena);
                vfb = _mm256_div_pd(_mm256_xor_pd(vfb, vsign), vdenb);
                _mm256_storeu_pd(da + roff, vfa);
                _mm256_storeu_pd(db + roff, vfb);
              }
              __m256d vva = _mm256_loadu_pd(dra + roff);
              __m256d vvb = _mm256_loadu_pd(drb + roff);
              __m256d vre = _mm256_mul_pd(vfa, vva);
              __m256d vim = _mm256_mul_pd(vfb, vvb);
              if (has_tot) {
                __m256d vft = _mm256_loadu_pd(dt + roff);
                if (is_first) {
                  __m256d vdent = _mm256_max_pd(_mm256_loadu_pd(nt + roff), vcut);
                  vft = _mm256_div_pd(_mm256_xor_pd(vft, vsign), vdent);
                  _mm256_storeu_pd(dt + roff, vft);
                }
                __m256d vtt = _mm256_mul_pd(vft, _mm256_add_pd(vva, vvb));
                vre = _mm256_add_pd(vre, vtt);
                vim = _mm256_add_pd(vim, vtt);
              }
              r[m] = pack_pair4_vals_to_zmm(vre, vim);
            }
            transpose_4x4_zmm(r[0], r[1], r[2], r[3], dsts,
                              2LL * ((int64_t)iz * ny_pad + iy));
          }
          for (; iy < ny; iy++) {
            const int64_t roff = zoff + (int64_t)iy * nx_loc;
            for (int k = 0; k < 4; k++) {
              const int64_t idx = roff + k;
              double fa = da[idx], fb = db[idx];
              if (is_first) {
                double dena = (na[idx] > drho_cutoff) ? na[idx] : drho_cutoff;
                double denb = (nb[idx] > drho_cutoff) ? nb[idx] : drho_cutoff;
                fa = -fa / dena;
                fb = -fb / denb;
                da[idx] = fa;
                db[idx] = fb;
              }
              double va = dra[idx], vb = drb[idx];
              double re = fa * va;
              double im = fb * vb;
              if (has_tot) {
                double ft = dt[idx];
                if (is_first) {
                  double dent = (nt[idx] > drho_cutoff) ? nt[idx] : drho_cutoff;
                  ft = -ft / dent;
                  dt[idx] = ft;
                }
                double tt = ft * (va + vb);
                re += tt;
                im += tt;
              }
              double *dst = dsts[k] + 2LL * ((int64_t)iz * ny_pad + iy);
              dst[0] = re;
              dst[1] = im;
            }
          }
        }
      } else
#endif
      {
        for (int32_t iz = 0; iz < nz; iz++) {
          const int64_t zoff = ((int64_t)iz * ny) * nx_loc + x0;
          for (int32_t iy = 0; iy < ny; iy++) {
            const int64_t roff = zoff + (int64_t)iy * nx_loc;
            for (int32_t k = 0; k < bx; k++) {
              const int64_t idx = roff + k;
              double fa = da[idx], fb = db[idx];
              if (is_first) {
                double dena = (na[idx] > drho_cutoff) ? na[idx] : drho_cutoff;
                double denb = (nb[idx] > drho_cutoff) ? nb[idx] : drho_cutoff;
                fa = -fa / dena;
                fb = -fb / denb;
                da[idx] = fa;
                db[idx] = fb;
              }
              double va = dra[idx], vb = drb[idx];
              double re = fa * va;
              double im = fb * vb;
              if (has_tot) {
                double ft = dt[idx];
                if (is_first) {
                  double dent = (nt[idx] > drho_cutoff) ? nt[idx] : drho_cutoff;
                  ft = -ft / dent;
                  dt[idx] = ft;
                }
                double tt = ft * (va + vb);
                re += tt;
                im += tt;
              }
              double *dst = pl + 2LL * ((int64_t)k * plane_c + (int64_t)iz * ny_pad + iy);
              dst[0] = re;
              dst[1] = im;
            }
          }
        }
      }
      for (int32_t k = 0; k < bx; k++) {
        fftw_execute_dft(p->p_c2c_z_fw, ws->c_pl + (int64_t)k * plane_c, ws->c_tmp);
        fftw_execute_dft(p->p_c2c_y_fw, ws->c_tmp, ws->c_out);
        pack_plane_to_rr_direct(p, (int32_t)(x0 + k), ws->c_out, 0);
      }
    }
  }
}

void cp2k_mlir_pw_ray_x_fw_store(int32_t handle, double scale) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx = p->nx, nr = p->nrays_self_full;
  const int32_t pr = p->pitch_full[p->my_pos];
  if (nr <= 0) return;
  ensure_z_rays(p);

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nr >= 32)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t r_lo = 0, r_hi = nr;
    cp2k_mlir_omp_chunk_bounds(nr, tid, nthr, &r_lo, &r_hi);
    fftw_complex *xa = p->thr[tid].x_a;
    fftw_complex *xb = p->thr[tid].x_b;
#else
  {
    const int64_t r_lo = 0, r_hi = nr;
    fftw_complex *xa = p->thr[0].x_a;
    fftw_complex *xb = p->thr[0].x_b;
#endif
    int64_t r0 = r_lo;
    for (; r0 + PW_X_CHUNK <= r_hi; r0 += PW_X_CHUNK) {
#if defined(__AVX512F__)
      for (int b = 0; b < PW_X_CHUNK; b += 4) {
        double *dsts[4];
        for (int k = 0; k < 4; k++) dsts[k] = (double *)(xa + (int64_t)(b + k) * nx);
        int32_t ix = 0;
        for (; ix + 4 <= nx; ix += 4) {
          transpose_4x4_cd((const double *)(p->sb_buf + (int64_t)ix * pr + r0 + b),
                           2LL * pr, dsts, 2LL * ix);
        }
        for (; ix < nx; ix++) {
          const double *row = (const double *)(p->sb_buf + (int64_t)ix * pr + r0 + b);
          for (int k = 0; k < 4; k++) {
            dsts[k][2 * ix + 0] = row[2 * k + 0];
            dsts[k][2 * ix + 1] = row[2 * k + 1];
          }
        }
      }
#else
      for (int32_t ix = 0; ix < nx; ix++) {
        const fftw_complex *row = p->sb_buf + (int64_t)ix * pr + r0;
        for (int b = 0; b < PW_X_CHUNK; b++) {
          xa[(int64_t)b * nx + ix][0] = row[b][0];
          xa[(int64_t)b * nx + ix][1] = row[b][1];
        }
      }
#endif
      fftw_execute_dft(p->p_x_fw_b8, xa, xb);
      /* Fused MLIR 1/N scale directly from L1-hot xb -> z_rays */
      call_mlir_scale_complex(PW_X_CHUNK * nx, (const double *)xb, scale,
                              (double *)(p->z_rays + r0 * nx));
    }
    for (; r0 < r_hi; r0++) {
      for (int32_t ix = 0; ix < nx; ix++) {
        xa[ix][0] = p->sb_buf[(int64_t)ix * pr + r0][0];
        xa[ix][1] = p->sb_buf[(int64_t)ix * pr + r0][1];
      }
      fftw_execute_dft(p->p_x_fw_b1, xa, xb);
      call_mlir_scale_complex(nx, (const double *)xb, scale,
                              (double *)(p->z_rays + r0 * nx));
    }
  }
}

void cp2k_mlir_pw_ray_derive_x_bw(int32_t handle, int32_t dir0,
                                  double b_dir, int32_t nyq) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx = p->nx, nr = p->nrays_self_full;
  const int32_t pr = p->pitch_full[p->my_pos];
  if (nr <= 0 || !p->z_rays) return;

  double *gx = NULL;
  if (dir0 == 0) {
    gx = (double *)malloc((size_t)nx * sizeof(double));
    for (int32_t lx0 = 0; lx0 < nx; lx0++) {
      gx[lx0] = miller_g_eff(lx0, nx, b_dir, nyq);
    }
  }

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nr >= 32)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t r_lo = 0, r_hi = nr;
    cp2k_mlir_omp_chunk_bounds(nr, tid, nthr, &r_lo, &r_hi);
    fftw_complex *xa = p->thr[tid].x_a;
    fftw_complex *xb = p->thr[tid].x_b;
#else
  {
    const int64_t r_lo = 0, r_hi = nr;
    fftw_complex *xa = p->thr[0].x_a;
    fftw_complex *xb = p->thr[0].x_b;
#endif
    int64_t r0 = r_lo;
    for (; r0 + PW_X_CHUNK <= r_hi; r0 += PW_X_CHUNK) {
      /* Fused MLIR i*g_dir into L1-hot xa (zero tmp_g, zero pw_scatter_p!) */
      for (int b = 0; b < PW_X_CHUNK; b++) {
        const double *src = (const double *)(p->z_rays + (r0 + b) * nx);
        double *dst = (double *)(xa + (int64_t)b * nx);
        if (dir0 == 0) {
          call_mlir_ig_vec(nx, gx, src, 1.0, dst, 0);
        } else {
          double gv = (dir0 == 1)
                          ? miller_g_eff(p->self_ky0[r0 + b], p->ny, b_dir, nyq)
                          : miller_g_eff(p->self_kz0[r0 + b], p->nz, b_dir, nyq);
          call_mlir_ig_const(nx, src, gv, dst, 0);
        }
      }
      fftw_execute_dft(p->p_x_bw_b8, xa, xb);
#if defined(__AVX512F__)
      for (int b = 0; b < PW_X_CHUNK; b += 4) {
        double *srcs[4];
        for (int k = 0; k < 4; k++) srcs[k] = (double *)(xb + (int64_t)(b + k) * nx);
        int32_t ix = 0;
        for (; ix + 4 <= nx; ix += 4) {
          scatter_4x4_cd(srcs, 2LL * ix,
                         (double *)(p->sb_buf + (int64_t)ix * pr + r0 + b), 2LL * pr);
        }
        for (; ix < nx; ix++) {
          double *row = (double *)(p->sb_buf + (int64_t)ix * pr + r0 + b);
          for (int k = 0; k < 4; k++) {
            row[2 * k + 0] = srcs[k][2 * ix + 0];
            row[2 * k + 1] = srcs[k][2 * ix + 1];
          }
        }
      }
#else
      for (int32_t ix = 0; ix < nx; ix++) {
        fftw_complex *row = p->sb_buf + (int64_t)ix * pr + r0;
        for (int b = 0; b < PW_X_CHUNK; b++) {
          row[b][0] = xb[(int64_t)b * nx + ix][0];
          row[b][1] = xb[(int64_t)b * nx + ix][1];
        }
      }
#endif
    }
    for (; r0 < r_hi; r0++) {
      const double *src = (const double *)(p->z_rays + r0 * nx);
      double *dst = (double *)xa;
      if (dir0 == 0) {
        call_mlir_ig_vec(nx, gx, src, 1.0, dst, 0);
      } else {
        double gv = (dir0 == 1)
                        ? miller_g_eff(p->self_ky0[r0], p->ny, b_dir, nyq)
                        : miller_g_eff(p->self_kz0[r0], p->nz, b_dir, nyq);
        call_mlir_ig_const(nx, src, gv, dst, 0);
      }
      fftw_execute_dft(p->p_x_bw_b1, xa, xb);
      for (int32_t ix = 0; ix < nx; ix++) {
        p->sb_buf[(int64_t)ix * pr + r0][0] = xb[ix][0];
        p->sb_buf[(int64_t)ix * pr + r0][1] = xb[ix][1];
      }
    }
  }
  if (pr > nr) {
    for (int32_t ix = 0; ix < nx; ix++) {
      for (int32_t r = nr; r < pr; r++) {
        p->sb_buf[(int64_t)ix * pr + r][0] = 0.0;
        p->sb_buf[(int64_t)ix * pr + r][1] = 0.0;
      }
    }
  }
  free(gx);
}

void cp2k_mlir_pw_ray_x_fw_derive_accum(int32_t handle, int32_t dir0,
                                        double b_dir, int32_t nyq,
                                        double scale, int32_t accum) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx = p->nx, nr = p->nrays_self_full;
  const int32_t pr = p->pitch_full[p->my_pos];
  if (nr <= 0) return;
  ensure_z_rays(p);

  double *gx = NULL;
  if (dir0 == 0) {
    gx = (double *)malloc((size_t)nx * sizeof(double));
    for (int32_t lx0 = 0; lx0 < nx; lx0++) {
      gx[lx0] = miller_g_eff(lx0, nx, b_dir, nyq);
    }
  }

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nr >= 32)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t r_lo = 0, r_hi = nr;
    cp2k_mlir_omp_chunk_bounds(nr, tid, nthr, &r_lo, &r_hi);
    fftw_complex *xa = p->thr[tid].x_a;
    fftw_complex *xb = p->thr[tid].x_b;
#else
  {
    const int64_t r_lo = 0, r_hi = nr;
    fftw_complex *xa = p->thr[0].x_a;
    fftw_complex *xb = p->thr[0].x_b;
#endif
    int64_t r0 = r_lo;
    for (; r0 + PW_X_CHUNK <= r_hi; r0 += PW_X_CHUNK) {
#if defined(__AVX512F__)
      for (int b = 0; b < PW_X_CHUNK; b += 4) {
        double *dsts[4];
        for (int k = 0; k < 4; k++) dsts[k] = (double *)(xa + (int64_t)(b + k) * nx);
        int32_t ix = 0;
        for (; ix + 4 <= nx; ix += 4) {
          transpose_4x4_cd((const double *)(p->sb_buf + (int64_t)ix * pr + r0 + b),
                           2LL * pr, dsts, 2LL * ix);
        }
        for (; ix < nx; ix++) {
          const double *row = (const double *)(p->sb_buf + (int64_t)ix * pr + r0 + b);
          for (int k = 0; k < 4; k++) {
            dsts[k][2 * ix + 0] = row[2 * k + 0];
            dsts[k][2 * ix + 1] = row[2 * k + 1];
          }
        }
      }
#else
      for (int32_t ix = 0; ix < nx; ix++) {
        const fftw_complex *row = p->sb_buf + (int64_t)ix * pr + r0;
        for (int b = 0; b < PW_X_CHUNK; b++) {
          xa[(int64_t)b * nx + ix][0] = row[b][0];
          xa[(int64_t)b * nx + ix][1] = row[b][1];
        }
      }
#endif
      fftw_execute_dft(p->p_x_fw_b8, xa, xb);
      /* Fused MLIR (scale * i * g_dir) -> z_rays (zero tmp_g, zero pw_gather_p!) */
      for (int b = 0; b < PW_X_CHUNK; b++) {
        const double *src = (const double *)(xb + (int64_t)b * nx);
        double *dst = (double *)(p->z_rays + (r0 + b) * nx);
        if (dir0 == 0) {
          call_mlir_ig_vec(nx, gx, src, scale, dst, accum);
        } else {
          double gv = scale * ((dir0 == 1)
                                   ? miller_g_eff(p->self_ky0[r0 + b], p->ny, b_dir, nyq)
                                   : miller_g_eff(p->self_kz0[r0 + b], p->nz, b_dir, nyq));
          call_mlir_ig_const(nx, src, gv, dst, accum);
        }
      }
    }
    for (; r0 < r_hi; r0++) {
      for (int32_t ix = 0; ix < nx; ix++) {
        xa[ix][0] = p->sb_buf[(int64_t)ix * pr + r0][0];
        xa[ix][1] = p->sb_buf[(int64_t)ix * pr + r0][1];
      }
      fftw_execute_dft(p->p_x_fw_b1, xa, xb);
      const double *src = (const double *)xb;
      double *dst = (double *)(p->z_rays + r0 * nx);
      if (dir0 == 0) {
        call_mlir_ig_vec(nx, gx, src, scale, dst, accum);
      } else {
        double gv = scale * ((dir0 == 1)
                                 ? miller_g_eff(p->self_ky0[r0], p->ny, b_dir, nyq)
                                 : miller_g_eff(p->self_kz0[r0], p->nz, b_dir, nyq));
        call_mlir_ig_const(nx, src, gv, dst, accum);
      }
    }
  }
  free(gx);
}

void cp2k_mlir_pw_ray_x_bw_from_store(int32_t handle) {
  pw_plan_t *p = &g_plans[handle];
  if (!p->z_rays) return;
  cp2k_mlir_pw_c3d_x_bw(handle, (const double *)p->z_rays);
}

void cp2k_mlir_pw_pair_yz_bw_unpack(int32_t handle, double *a, double *b,
                                    int32_t add_mode) {
  pw_plan_t *p = &g_plans[handle];
  const int32_t nx_loc = p->nx_loc, ny = p->ny, nz = p->nz;
  if (nx_loc <= 0) return;
  if (!p->c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = (int64_t)nz * p->ny_pad_c;
  const int32_t ny_pad = p->ny_pad_c;

#ifdef _OPENMP
#pragma omp parallel num_threads(p->nthreads) if (p->nthreads > 1 && nx_loc >= 2)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t x_lo = 0, x_hi = nx_loc;
    cp2k_mlir_omp_chunk_bounds(nx_loc, tid, nthr, &x_lo, &x_hi);
    pw_thr_ws_t *ws = &p->thr[tid];
#else
  {
    const int64_t x_lo = 0, x_hi = nx_loc;
    pw_thr_ws_t *ws = &p->thr[0];
#endif
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      int32_t bx = (x0 + 4 <= x_hi) ? 4 : (int32_t)(x_hi - x0);
      for (int32_t k = 0; k < bx; k++) {
        unpack_rr_to_plane_direct(p, (int32_t)(x0 + k), ws->c_out, 0);
        fftw_execute_dft(p->p_c2c_y_bw, ws->c_out, ws->c_tmp);
        fftw_execute_dft(p->p_c2c_z_bw, ws->c_tmp, ws->c_pl + (int64_t)k * plane_c);
      }
      const double *pl = (const double *)ws->c_pl;
#if defined(__AVX512F__)
      if (bx == 4) {
        const double *srcs[4];
        for (int k = 0; k < 4; k++) srcs[k] = pl + 2LL * (int64_t)k * plane_c;
        for (int32_t iz = 0; iz < nz; iz++) {
          double *za = a + ((int64_t)iz * ny) * nx_loc + x0;
          double *zb = b + ((int64_t)iz * ny) * nx_loc + x0;
          int32_t iy = 0;
          for (; iy + 4 <= ny; iy += 4) {
            const int64_t off = 2LL * ((int64_t)iz * ny_pad + iy);
            __m512d r0 = _mm512_loadu_pd(srcs[0] + off);
            __m512d r1 = _mm512_loadu_pd(srcs[1] + off);
            __m512d r2 = _mm512_loadu_pd(srcs[2] + off);
            __m512d r3 = _mm512_loadu_pd(srcs[3] + off);
            __m512d t0 = _mm512_shuffle_f64x2(r0, r1, 0x44);
            __m512d t1 = _mm512_shuffle_f64x2(r0, r1, 0xee);
            __m512d t2 = _mm512_shuffle_f64x2(r2, r3, 0x44);
            __m512d t3 = _mm512_shuffle_f64x2(r2, r3, 0xee);
            store_zmm_to_pair4(_mm512_shuffle_f64x2(t0, t2, 0x88),
                               za + (int64_t)(iy + 0) * nx_loc,
                               zb + (int64_t)(iy + 0) * nx_loc, add_mode);
            store_zmm_to_pair4(_mm512_shuffle_f64x2(t0, t2, 0xdd),
                               za + (int64_t)(iy + 1) * nx_loc,
                               zb + (int64_t)(iy + 1) * nx_loc, add_mode);
            store_zmm_to_pair4(_mm512_shuffle_f64x2(t1, t3, 0x88),
                               za + (int64_t)(iy + 2) * nx_loc,
                               zb + (int64_t)(iy + 2) * nx_loc, add_mode);
            store_zmm_to_pair4(_mm512_shuffle_f64x2(t1, t3, 0xdd),
                               za + (int64_t)(iy + 3) * nx_loc,
                               zb + (int64_t)(iy + 3) * nx_loc, add_mode);
          }
          for (; iy < ny; iy++) {
            double *ra = za + (int64_t)iy * nx_loc;
            double *rb = zb + (int64_t)iy * nx_loc;
            for (int k = 0; k < 4; k++) {
              const double *src = srcs[k] + 2LL * ((int64_t)iz * ny_pad + iy);
              if (add_mode) { ra[k] += src[0]; rb[k] += src[1]; }
              else          { ra[k]  = src[0]; rb[k]  = src[1]; }
            }
          }
        }
      } else
#endif
      if (add_mode) {
        for (int32_t iz = 0; iz < nz; iz++) {
          double *za = a + ((int64_t)iz * ny) * nx_loc + x0;
          double *zb = b + ((int64_t)iz * ny) * nx_loc + x0;
          for (int32_t iy = 0; iy < ny; iy++) {
            double *ra = za + (int64_t)iy * nx_loc;
            double *rb = zb + (int64_t)iy * nx_loc;
            for (int32_t k = 0; k < bx; k++) {
              const double *src = pl + 2LL * ((int64_t)k * plane_c + (int64_t)iz * ny_pad + iy);
              ra[k] += src[0];
              rb[k] += src[1];
            }
          }
        }
      } else {
        for (int32_t iz = 0; iz < nz; iz++) {
          double *za = a + ((int64_t)iz * ny) * nx_loc + x0;
          double *zb = b + ((int64_t)iz * ny) * nx_loc + x0;
          for (int32_t iy = 0; iy < ny; iy++) {
            double *ra = za + (int64_t)iy * nx_loc;
            double *rb = zb + (int64_t)iy * nx_loc;
            for (int32_t k = 0; k < bx; k++) {
              const double *src = pl + 2LL * ((int64_t)k * plane_c + (int64_t)iz * ny_pad + iy);
              ra[k] = src[0];
              rb[k] = src[1];
            }
          }
        }
      }
    }
  }
}

#else /* !__FFTW3 stubs */

void cp2k_mlir_pw_finalize(void) {}
int32_t cp2k_mlir_pw_plan_ensure(
    int32_t grid_id, int32_t nx, int32_t ny, int32_t nz, int32_t nx_loc,
    int32_t np, int32_t my_pos, int32_t max_nray,
    const int32_t *yzp, const int32_t *nyzray,
    const int32_t *x_start, const int32_t *x_cnt,
    int32_t grid_span, int32_t spherical, int32_t ngpts, const int32_t *g_hat,
    int32_t plan_style, int32_t want_half, int32_t *out_is_half) {
  (void)grid_id; (void)nx; (void)ny; (void)nz; (void)nx_loc; (void)np;
  (void)my_pos; (void)max_nray; (void)yzp; (void)nyzray; (void)x_start;
  (void)x_cnt; (void)grid_span; (void)spherical; (void)ngpts; (void)g_hat;
  (void)plan_style; (void)want_half;
  if (out_is_half) *out_is_half = 0;
  return -1;
}
void cp2k_mlir_pw_get_mpi_bufs(
    int32_t handle, int32_t use_half, void **rr_buf, int64_t *rr_len,
    void **sb_buf, int64_t *sb_len, int32_t *fw_scount, int32_t *fw_sdispl,
    int32_t *fw_rcount, int32_t *fw_rdispl, int32_t *bw_scount, int32_t *bw_sdispl,
    int32_t *bw_rcount, int32_t *bw_rdispl) {
  (void)handle; (void)use_half; (void)rr_buf; (void)rr_len; (void)sb_buf;
  (void)sb_len; (void)fw_scount; (void)fw_sdispl; (void)fw_rcount;
  (void)fw_rdispl; (void)bw_scount; (void)bw_sdispl; (void)bw_rcount; (void)bw_rdispl;
}
void cp2k_mlir_pw_r3d_yz_fw_pack(int32_t handle, const double *r3d) { (void)handle; (void)r3d; }
void cp2k_mlir_pw_r3d_x_fw_gather(int32_t handle, double scale, double *pw_c1d) { (void)handle; (void)scale; (void)pw_c1d; }
void cp2k_mlir_pw_r3d_scatter_x_bw(int32_t handle, const double *pw_c1d) { (void)handle; (void)pw_c1d; }
void cp2k_mlir_pw_r3d_yz_bw_unpack(int32_t handle, double *r3d) { (void)handle; (void)r3d; }
void cp2k_mlir_pw_c3d_yz_fw_pack(int32_t handle, const double *c3d) { (void)handle; (void)c3d; }
void cp2k_mlir_pw_c3d_x_fw(int32_t handle, double *gin) { (void)handle; (void)gin; }
void cp2k_mlir_pw_c3d_x_bw(int32_t handle, const double *gin) { (void)handle; (void)gin; }
void cp2k_mlir_pw_c3d_yz_bw_unpack(int32_t handle, double *c3d) { (void)handle; (void)c3d; }
void cp2k_mlir_pw_pair_yz_fw_pack(int32_t handle, const double *a, const double *b, double sa, double sb) { (void)handle; (void)a; (void)b; (void)sa; (void)sb; }
void cp2k_mlir_pw_pair_scaled_yz_fw_pack(int32_t handle, const double *a, const double *b, const double *scale_a, const double *scale_b, double sa, double sb) { (void)handle; (void)a; (void)b; (void)scale_a; (void)scale_b; (void)sa; (void)sb; }
void cp2k_mlir_pw_xc_div_post_yz_fw_pack(int32_t handle, int32_t is_first, int32_t has_tot, double drho_cutoff, double *da, const double *na, double *db, const double *nb, double *dt, const double *nt, const double *dra, const double *drb) { (void)handle; (void)is_first; (void)has_tot; (void)drho_cutoff; (void)da; (void)na; (void)db; (void)nb; (void)dt; (void)nt; (void)dra; (void)drb; }
void cp2k_mlir_pw_ray_x_fw_store(int32_t handle, double scale) { (void)handle; (void)scale; }
void cp2k_mlir_pw_ray_derive_x_bw(int32_t handle, int32_t dir0, double b_dir, int32_t nyq) { (void)handle; (void)dir0; (void)b_dir; (void)nyq; }
void cp2k_mlir_pw_ray_x_fw_derive_accum(int32_t handle, int32_t dir0, double b_dir, int32_t nyq, double scale, int32_t accum) { (void)handle; (void)dir0; (void)b_dir; (void)nyq; (void)scale; (void)accum; }
void cp2k_mlir_pw_ray_x_bw_from_store(int32_t handle) { (void)handle; }
void cp2k_mlir_pw_pair_yz_bw_unpack(int32_t handle, double *a, double *b, int32_t add_mode) { (void)handle; (void)a; (void)b; (void)add_mode; }

#endif /* __FFTW3 */

/* ============================================================================
 * 8. MLIR-Backed G-Space Derivative & RS<->PW 3D Box/Halo Kernels
 * ============================================================================ */
void cp2k_mlir_pw_derive_gvec(int64_t ng, const double *g_vec,
                              const double *z_in, double *z_out,
                              double alpha, int32_t accum) {
  if (ng <= 0) return;
  const int64_t n_chunks = ng / PW_TILE;
  const int64_t n_vec = n_chunks * PW_TILE;
#ifdef _OPENMP
#pragma omp parallel if (n_chunks >= 32)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t c0 = 0, c1 = n_chunks;
    cp2k_mlir_omp_chunk_bounds(n_chunks, tid, nthr, &c0, &c1);
#else
  {
    const int64_t c0 = 0, c1 = n_chunks;
#endif
    if (accum) {
      for (int64_t c = c0; c < c1; c++) {
        int64_t o = c * PW_TILE;
        pw_ray_ig_vec_accum_tile64(g_vec + o, z_in + 2LL * o, alpha, z_out + 2LL * o);
      }
    } else {
      for (int64_t c = c0; c < c1; c++) {
        int64_t o = c * PW_TILE;
        pw_ray_ig_vec_over_tile64(g_vec + o, z_in + 2LL * o, alpha, z_out + 2LL * o);
      }
    }
  }
  if (accum) {
    for (int64_t i = n_vec; i < ng; i++) {
      double g = g_vec[i] * alpha;
      z_out[2LL * i + 0] += -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] +=  g * z_in[2LL * i + 0];
    }
  } else {
    for (int64_t i = n_vec; i < ng; i++) {
      double g = g_vec[i] * alpha;
      z_out[2LL * i + 0] = -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] =  g * z_in[2LL * i + 0];
    }
  }
}

void cp2k_mlir_pw_derive_strided(int64_t ng, int32_t dir0, const double *g3,
                                 const double *z_in, double *z_out,
                                 double alpha, int32_t accum) {
  if (ng <= 0) return;
  const int64_t n_chunks = ng / PW_TILE;
  const int64_t n_vec = n_chunks * PW_TILE;
#ifdef _OPENMP
#pragma omp parallel if (n_chunks >= 32)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t c0 = 0, c1 = n_chunks;
    cp2k_mlir_omp_chunk_bounds(n_chunks, tid, nthr, &c0, &c1);
#else
  {
    const int64_t c0 = 0, c1 = n_chunks;
#endif
    double g_buf[PW_TILE];
    for (int64_t c = c0; c < c1; c++) {
      int64_t o = c * PW_TILE;
      const double *gp = g3 + 3LL * o + dir0;
      for (int k = 0; k < PW_TILE; k++) g_buf[k] = gp[3 * k];
      if (accum) {
        pw_ray_ig_vec_accum_tile64(g_buf, z_in + 2LL * o, alpha, z_out + 2LL * o);
      } else {
        pw_ray_ig_vec_over_tile64(g_buf, z_in + 2LL * o, alpha, z_out + 2LL * o);
      }
    }
  }
  if (accum) {
    for (int64_t i = n_vec; i < ng; i++) {
      double g = g3[3LL * i + dir0] * alpha;
      z_out[2LL * i + 0] += -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] +=  g * z_in[2LL * i + 0];
    }
  } else {
    for (int64_t i = n_vec; i < ng; i++) {
      double g = g3[3LL * i + dir0] * alpha;
      z_out[2LL * i + 0] = -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] =  g * z_in[2LL * i + 0];
    }
  }
}

void cp2k_mlir_pack_3d_box_dp(const double *src,
                              int32_t nx_s, int32_t ny_s,
                              int32_t x0, int32_t y0, int32_t z0,
                              int32_t bx, int32_t by, int32_t bz,
                              double *dst) {
  if (bx <= 0 || by <= 0 || bz <= 0) return;
  const int64_t s_xy = (int64_t)nx_s * ny_s;
  const size_t row_bytes = (size_t)bx * sizeof(double);
  if (bx == nx_s && by == ny_s) {
    memcpy(dst, src + (int64_t)z0 * s_xy, (size_t)((int64_t)bz * s_xy) * sizeof(double));
    return;
  }
  if (bx == nx_s) {
    const size_t plane_bytes = (size_t)((int64_t)bx * by) * sizeof(double);
    for (int32_t iz = 0; iz < bz; iz++) {
      memcpy(dst + (int64_t)iz * bx * by,
             src + (int64_t)(z0 + iz) * s_xy + (int64_t)y0 * nx_s,
             plane_bytes);
    }
    return;
  }
  double *out = dst;
  for (int32_t iz = 0; iz < bz; iz++) {
    const double *zp = src + (int64_t)(z0 + iz) * s_xy + (int64_t)y0 * nx_s + x0;
    for (int32_t iy = 0; iy < by; iy++) {
      memcpy(out, zp + (int64_t)iy * nx_s, row_bytes);
      out += bx;
    }
  }
}

void cp2k_mlir_unpack_3d_box_dp(const double *src,
                                double *dst,
                                int32_t nx_d, int32_t ny_d,
                                int32_t x0, int32_t y0, int32_t z0,
                                int32_t bx, int32_t by, int32_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0) return;
  const int64_t d_xy = (int64_t)nx_d * ny_d;
  const size_t row_bytes = (size_t)bx * sizeof(double);
  if (bx == nx_d && by == ny_d) {
    memcpy(dst + (int64_t)z0 * d_xy, src, (size_t)((int64_t)bz * d_xy) * sizeof(double));
    return;
  }
  if (bx == nx_d) {
    const size_t plane_bytes = (size_t)((int64_t)bx * by) * sizeof(double);
    for (int32_t iz = 0; iz < bz; iz++) {
      memcpy(dst + (int64_t)(z0 + iz) * d_xy + (int64_t)y0 * nx_d,
             src + (int64_t)iz * bx * by,
             plane_bytes);
    }
    return;
  }
  const double *in = src;
  for (int32_t iz = 0; iz < bz; iz++) {
    double *zp = dst + (int64_t)(z0 + iz) * d_xy + (int64_t)y0 * nx_d + x0;
    for (int32_t iy = 0; iy < by; iy++) {
      memcpy(zp + (int64_t)iy * nx_d, in, row_bytes);
      in += bx;
    }
  }
}

static inline void add_vec_dp(const double *src, double *dst, int64_t n) {
  int64_t i = 0;
  for (; i + PW_TILE <= n; i += PW_TILE) {
    pw_halo_add_tile64(src + i, dst + i);
  }
  for (; i < n; i++) dst[i] += src[i];
}

void cp2k_mlir_unpack_add_3d_box_dp(const double *src,
                                    double *dst,
                                    int32_t nx_d, int32_t ny_d,
                                    int32_t x0, int32_t y0, int32_t z0,
                                    int32_t bx, int32_t by, int32_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0) return;
  const int64_t d_xy = (int64_t)nx_d * ny_d;
  if (bx == nx_d && by == ny_d) {
    add_vec_dp(src, dst + (int64_t)z0 * d_xy, (int64_t)bz * d_xy);
    return;
  }
  if (bx == nx_d) {
    const int64_t p = (int64_t)bx * by;
    for (int32_t iz = 0; iz < bz; iz++) {
      add_vec_dp(src + (int64_t)iz * p,
                 dst + (int64_t)(z0 + iz) * d_xy + (int64_t)y0 * nx_d, p);
    }
    return;
  }
  const double *in = src;
  for (int32_t iz = 0; iz < bz; iz++) {
    double *zp = dst + (int64_t)(z0 + iz) * d_xy + (int64_t)y0 * nx_d + x0;
    for (int32_t iy = 0; iy < by; iy++) {
      add_vec_dp(in, zp + (int64_t)iy * nx_d, bx);
      in += bx;
    }
  }
}

void cp2k_mlir_copy_3d_box_dp(const double *src,
                              int32_t nx_s, int32_t ny_s,
                              int32_t sx0, int32_t sy0, int32_t sz0,
                              double *dst,
                              int32_t nx_d, int32_t ny_d,
                              int32_t dx0, int32_t dy0, int32_t dz0,
                              int32_t bx, int32_t by, int32_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0) return;
  const int64_t s_xy = (int64_t)nx_s * ny_s;
  const int64_t d_xy = (int64_t)nx_d * ny_d;
  const size_t row_bytes = (size_t)bx * sizeof(double);
  for (int32_t iz = 0; iz < bz; iz++) {
    const double *sp = src + (int64_t)(sz0 + iz) * s_xy + (int64_t)sy0 * nx_s + sx0;
    double *dp_row = dst + (int64_t)(dz0 + iz) * d_xy + (int64_t)dy0 * nx_d + dx0;
    for (int32_t iy = 0; iy < by; iy++) {
      memcpy(dp_row + (int64_t)iy * nx_d, sp + (int64_t)iy * nx_s, row_bytes);
    }
  }
}
