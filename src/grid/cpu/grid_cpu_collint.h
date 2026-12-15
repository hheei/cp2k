/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

#include "../common/grid_common.h"
#include "../common/grid_library.h"
#include "../common/grid_sphere_cache.h"
#if defined(__MLIR_PILOT)
#include "cp2k_mlir_grid.h"
#endif

#define GRID_MAX_LP_OPTIMIZED 9

/*******************************************************************************
 * \brief Fortran-like MODULO for a 64-bit dividend and a positive int modulus.
 *        Unlike modulo(int, int), the dividend can be formed from sums or
 *        differences of int values without signed integer overflow.
 ******************************************************************************/
static inline int modulo_i64(const int64_t a, const int m) {
  int64_t r = a % (int64_t)m;
  if (r < 0) {
    r += m;
  }
  return (int)r;
}

#if (GRID_DO_COLLOCATE)
#define GRID_CONST_WHEN_COLLOCATE const
#define GRID_CONST_WHEN_INTEGRATE

/*******************************************************************************
 * \brief Zero Z-plane k of a thread-local grid buffer on first touch.
 ******************************************************************************/
static inline void ensure_z_plane_zeroed(double *grid, const size_t plane_size,
                                         uint8_t *touched_z, const int k) {
  if (touched_z != NULL && !touched_z[k]) {
    memset(&grid[(size_t)k * plane_size], 0, plane_size * sizeof(double));
    touched_z[k] = 1;
  }
}
#else
#define GRID_CONST_WHEN_COLLOCATE
#define GRID_CONST_WHEN_INTEGRATE const
#endif

#if !defined(__AVX512F__)
/*******************************************************************************
 * \brief Single-point loop body for ortho_cx_to_grid.
 *        On AVX2+FMA, vectorizes across the 4 contiguous cx[lxp*4 + 0..3] lanes
 *        (avoiding compiler vgatherqpd / 4x4 transpose on scalar tail points)
 *        while updating grid_0..3 sequentially to preserve wrap-around aliasing.
 * \author Ole Schuett
 ******************************************************************************/
static inline void __attribute__((always_inline))
ortho_cx_to_grid_scalar(const int lp, const int cmax, const int i,
                        const double pol[3][lp + 1][2 * cmax + 1],
                        GRID_CONST_WHEN_COLLOCATE double *cx,
                        GRID_CONST_WHEN_INTEGRATE double *grid_0,
                        GRID_CONST_WHEN_INTEGRATE double *grid_1,
                        GRID_CONST_WHEN_INTEGRATE double *grid_2,
                        GRID_CONST_WHEN_INTEGRATE double *grid_3) {

  const int icmax = i + cmax;
#if (GRID_DO_COLLOCATE)
  // collocate
#if defined(__AVX2__) && defined(__FMA__)
  __m256d reg = _mm256_mul_pd(_mm256_loadu_pd(&cx[0]),
                              _mm256_set1_pd(pol[0][0][icmax]));
  for (int lxp = 1; lxp <= lp; lxp++) {
    reg = _mm256_fmadd_pd(_mm256_loadu_pd(&cx[lxp * 4]),
                          _mm256_set1_pd(pol[0][lxp][icmax]), reg);
  }
  // Update grid_0..3 sequentially because cube wrap-around can alias lines.
  const __m128d lo = _mm256_castpd256_pd128(reg);
  const __m128d hi = _mm256_extractf128_pd(reg, 1);
  *grid_0 += _mm_cvtsd_f64(lo);
  *grid_1 += _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo));
  *grid_2 += _mm_cvtsd_f64(hi);
  *grid_3 += _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi));
#else
  const double p0 = pol[0][0][icmax];
  double r0 = cx[0] * p0;
  double r1 = cx[1] * p0;
  double r2 = cx[2] * p0;
  double r3 = cx[3] * p0;
  for (int lxp = 1; lxp <= lp; lxp++) {
    const double p = pol[0][lxp][icmax];
    r0 += cx[lxp * 4 + 0] * p;
    r1 += cx[lxp * 4 + 1] * p;
    r2 += cx[lxp * 4 + 2] * p;
    r3 += cx[lxp * 4 + 3] * p;
  }
  *grid_0 += r0;
  *grid_1 += r1;
  *grid_2 += r2;
  *grid_3 += r3;
#endif
#else
  // integrate
#if defined(__AVX2__) && defined(__FMA__)
  const __m256d reg = _mm256_set_pd(*grid_3, *grid_2, *grid_1, *grid_0);
  for (int lxp = 0; lxp <= lp; lxp++) {
    double *cx_base = &cx[lxp * 4];
    const __m256d p = _mm256_set1_pd(pol[0][lxp][icmax]);
    _mm256_storeu_pd(cx_base, _mm256_fmadd_pd(reg, p, _mm256_loadu_pd(cx_base)));
  }
#else
  const double g0 = *grid_0;
  const double g1 = *grid_1;
  const double g2 = *grid_2;
  const double g3 = *grid_3;
  for (int lxp = 0; lxp <= lp; lxp++) {
    const double p = pol[0][lxp][icmax];
    cx[lxp * 4 + 0] += g0 * p;
    cx[lxp * 4 + 1] += g1 * p;
    cx[lxp * 4 + 2] += g2 * p;
    cx[lxp * 4 + 3] += g3 * p;
  }
#endif
#endif
}
#endif // !__AVX512F__

/*******************************************************************************
 * \brief Fast 4-dot-product horizontal sum of four 256-bit accumulators using
 *        single-uop unpacklo/unpackhi + add (bit-identical to hadd+perm+blend).
 ******************************************************************************/
#if (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))) &&       \
    !(GRID_DO_COLLOCATE)
static inline __m256d __attribute__((always_inline))
ortho_hsum4_avx2(const __m256d xy0, const __m256d xy1, const __m256d xy2,
                 const __m256d xy3) {
  const __m256d temp01 =
      _mm256_add_pd(_mm256_unpacklo_pd(xy0, xy1), _mm256_unpackhi_pd(xy0, xy1));
  const __m256d temp23 =
      _mm256_add_pd(_mm256_unpacklo_pd(xy2, xy3), _mm256_unpackhi_pd(xy2, xy3));
  const __m256d lo = _mm256_permute2f128_pd(temp01, temp23, 0x20);
  const __m256d hi = _mm256_permute2f128_pd(temp01, temp23, 0x31);
  return _mm256_add_pd(lo, hi);
}
#endif

/*******************************************************************************
 * \brief Optimized loop body for ortho_cx_to_grid using AVX2 Intel Intrinsics.
 *        Used on AVX2-only targets (AVX-512 targets use masked 512-bit tails).
 * \author Ole Schuett
 ******************************************************************************/
#if !defined(__AVX512F__) && defined(__AVX2__) && defined(__FMA__)
#if (GRID_DO_COLLOCATE)
static inline void __attribute__((always_inline))
ortho_cx_to_grid_avx2(const int lp, const int cmax, const int i,
                      const double pol[3][lp + 1][2 * cmax + 1],
                      const double *cx, double *grid_0, double *grid_1,
                      double *grid_2, double *grid_3) {

  const int icmax = i + cmax;

  // First iteration for lxp == 0 does not need add instructions.
  __m256d p_vec = _mm256_loadu_pd(&pol[0][0][icmax]);
  __m256d r_vec_0 = _mm256_mul_pd(p_vec, _mm256_set1_pd(cx[0]));
  __m256d r_vec_1 = _mm256_mul_pd(p_vec, _mm256_set1_pd(cx[1]));
  __m256d r_vec_2 = _mm256_mul_pd(p_vec, _mm256_set1_pd(cx[2]));
  __m256d r_vec_3 = _mm256_mul_pd(p_vec, _mm256_set1_pd(cx[3]));

  // Remaining iterations for lxp > 0 use fused multiply adds.
  for (int lxp = 1; lxp <= lp; lxp++) {
    const double *cx_base = &cx[lxp * 4];
    p_vec = _mm256_loadu_pd(&pol[0][lxp][icmax]);
    r_vec_0 = _mm256_fmadd_pd(p_vec, _mm256_set1_pd(cx_base[0]), r_vec_0);
    r_vec_1 = _mm256_fmadd_pd(p_vec, _mm256_set1_pd(cx_base[1]), r_vec_1);
    r_vec_2 = _mm256_fmadd_pd(p_vec, _mm256_set1_pd(cx_base[2]), r_vec_2);
    r_vec_3 = _mm256_fmadd_pd(p_vec, _mm256_set1_pd(cx_base[3]), r_vec_3);
  }

  // Add vectors to grid one at a time, because they can alias when cube wraps.
  _mm256_storeu_pd(grid_0, _mm256_add_pd(_mm256_loadu_pd(grid_0), r_vec_0));
  _mm256_storeu_pd(grid_1, _mm256_add_pd(_mm256_loadu_pd(grid_1), r_vec_1));
  _mm256_storeu_pd(grid_2, _mm256_add_pd(_mm256_loadu_pd(grid_2), r_vec_2));
  _mm256_storeu_pd(grid_3, _mm256_add_pd(_mm256_loadu_pd(grid_3), r_vec_3));
}
#else
/*******************************************************************************
 * \brief Integrate loop for ortho_cx_to_grid using AVX2, for a strip of NL
 *        (1 <= NL <= 2) consecutive lxp starting at LXP0. Accumulates the
 *        products vertically over all chunks of 4 grid elements and reduces
 *        once at the end.
 ******************************************************************************/
static inline void __attribute__((always_inline)) ortho_cx_to_grid_avx2_strip(
    const int nl, const int lxp0, const int lp, const int cmax,
    const int istart, const int istop_vec, const int cube2grid,
    const double pol[3][lp + 1][2 * cmax + 1], double *cx, const double *grid_0,
    const double *grid_1, const double *grid_2, const double *grid_3) {

  __m256d acc[2][4];
  for (int l = 0; l < nl; l++) {
    for (int k = 0; k < 4; k++) {
      acc[l][k] = _mm256_setzero_pd();
    }
  }

  for (int i = istart; i <= istop_vec; i += 4) {
    const int ig = i + cube2grid;
    const __m256d g_vec[4] = {
        _mm256_loadu_pd(&grid_0[ig]), _mm256_loadu_pd(&grid_1[ig]),
        _mm256_loadu_pd(&grid_2[ig]), _mm256_loadu_pd(&grid_3[ig])};
    for (int l = 0; l < nl; l++) {
      const __m256d p_vec = _mm256_loadu_pd(&pol[0][lxp0 + l][i + cmax]);
      for (int k = 0; k < 4; k++) {
        acc[l][k] = _mm256_fmadd_pd(p_vec, g_vec[k], acc[l][k]);
      }
    }
  }

  for (int l = 0; l < nl; l++) {
    const __m256d r_vec =
        ortho_hsum4_avx2(acc[l][0], acc[l][1], acc[l][2], acc[l][3]);
    double *cx_base = &cx[(lxp0 + l) * 4];
    _mm256_storeu_pd(cx_base, _mm256_add_pd(r_vec, _mm256_loadu_pd(cx_base)));
  }
}

/*******************************************************************************
 * \brief Integrate loop for ortho_cx_to_grid using AVX2 over all lxp, in strips
 *        of two lxp (8 accumulators), so no ymm register spills for any lp.
 ******************************************************************************/
static inline void __attribute__((always_inline)) ortho_cx_to_grid_avx2_lines(
    const int lp, const int cmax, const int istart, const int istop_vec,
    const int cube2grid, const double pol[3][lp + 1][2 * cmax + 1], double *cx,
    const double *grid_0, const double *grid_1, const double *grid_2,
    const double *grid_3) {

  int lxp0 = 0;
  for (; lxp0 + 1 <= lp; lxp0 += 2) {
    ortho_cx_to_grid_avx2_strip(2, lxp0, lp, cmax, istart, istop_vec, cube2grid,
                                pol, cx, grid_0, grid_1, grid_2, grid_3);
  }
  if (lxp0 == lp) {
    ortho_cx_to_grid_avx2_strip(1, lxp0, lp, cmax, istart, istop_vec, cube2grid,
                                pol, cx, grid_0, grid_1, grid_2, grid_3);
  }
}
#endif
#endif // !__AVX512F__ && __AVX2__ && __FMA__

#if defined(__AVX512F__)
#if (GRID_DO_COLLOCATE)
/*******************************************************************************
 * \brief Collocate loop body for ortho_cx_to_grid using AVX-512.
 *        Processes 8 * NV (NV = 1 or 2) consecutive grid elements at once.
 ******************************************************************************/
static inline void __attribute__((always_inline))
ortho_cx_to_grid_avx512(const int nv, const int lp, const int cmax, const int i,
                        const double pol[3][lp + 1][2 * cmax + 1],
                        const double *cx, double *grid_0, double *grid_1,
                        double *grid_2, double *grid_3) {

  const int icmax = i + cmax;
  __m512d r_vec[2][4];

  // First iteration for lxp == 0 does not need add instructions.
  for (int v = 0; v < nv; v++) {
    const __m512d p_vec = _mm512_loadu_pd(&pol[0][0][icmax + 8 * v]);
    for (int k = 0; k < 4; k++) {
      r_vec[v][k] = _mm512_mul_pd(p_vec, _mm512_set1_pd(cx[k]));
    }
  }

  // Remaining iterations for lxp > 0 use fused multiply adds.
  for (int lxp = 1; lxp <= lp; lxp++) {
    const double *cx_base = &cx[lxp * 4];
    __m512d c_vec[4];
    for (int k = 0; k < 4; k++) {
      c_vec[k] = _mm512_set1_pd(cx_base[k]);
    }
    for (int v = 0; v < nv; v++) {
      const __m512d p_vec = _mm512_loadu_pd(&pol[0][lxp][icmax + 8 * v]);
      for (int k = 0; k < 4; k++) {
        r_vec[v][k] = _mm512_fmadd_pd(p_vec, c_vec[k], r_vec[v][k]);
      }
    }
  }

  // Add vectors to grid one grid line at a time, because the lines can alias
  // when cube wraps. Elements within one line never alias.
  double *grid[4] = {grid_0, grid_1, grid_2, grid_3};
  for (int k = 0; k < 4; k++) {
    for (int v = 0; v < nv; v++) {
      double *g = grid[k] + 8 * v;
      _mm512_storeu_pd(g, _mm512_add_pd(_mm512_loadu_pd(g), r_vec[v][k]));
    }
  }
}

/*******************************************************************************
 * \brief Collocate masked remainder (1 <= rem <= 7) for a single contiguous
 *        section using AVX-512 masked loads/stores (never reads/writes past
 *        section end; updates grid_0..3 sequentially to preserve aliasing).
 ******************************************************************************/
static inline void __attribute__((always_inline))
ortho_cx_to_grid_avx512_masked(const int lp, const int cmax, const int i,
                               const int rem,
                               const double pol[3][lp + 1][2 * cmax + 1],
                               const double *cx, double *grid_0, double *grid_1,
                               double *grid_2, double *grid_3) {

  const __mmask8 mask = (__mmask8)((1U << rem) - 1U);
  const int icmax = i + cmax;

  const __m512d p0 = _mm512_maskz_loadu_pd(mask, &pol[0][0][icmax]);
  __m512d r0 = _mm512_maskz_mul_pd(mask, p0,
                                   _mm512_maskz_mov_pd(mask, _mm512_set1_pd(cx[0])));
  __m512d r1 = _mm512_maskz_mul_pd(mask, p0,
                                   _mm512_maskz_mov_pd(mask, _mm512_set1_pd(cx[1])));
  __m512d r2 = _mm512_maskz_mul_pd(mask, p0,
                                   _mm512_maskz_mov_pd(mask, _mm512_set1_pd(cx[2])));
  __m512d r3 = _mm512_maskz_mul_pd(mask, p0,
                                   _mm512_maskz_mov_pd(mask, _mm512_set1_pd(cx[3])));

  for (int lxp = 1; lxp <= lp; lxp++) {
    const double *cx_base = &cx[lxp * 4];
    const __m512d p = _mm512_maskz_loadu_pd(mask, &pol[0][lxp][icmax]);
    r0 = _mm512_maskz_fmadd_pd(mask, p,
                               _mm512_maskz_mov_pd(mask, _mm512_set1_pd(cx_base[0])), r0);
    r1 = _mm512_maskz_fmadd_pd(mask, p,
                               _mm512_maskz_mov_pd(mask, _mm512_set1_pd(cx_base[1])), r1);
    r2 = _mm512_maskz_fmadd_pd(mask, p,
                               _mm512_maskz_mov_pd(mask, _mm512_set1_pd(cx_base[2])), r2);
    r3 = _mm512_maskz_fmadd_pd(mask, p,
                               _mm512_maskz_mov_pd(mask, _mm512_set1_pd(cx_base[3])), r3);
  }

  _mm512_mask_storeu_pd(
      grid_0, mask,
      _mm512_maskz_add_pd(mask, _mm512_maskz_loadu_pd(mask, grid_0), r0));
  _mm512_mask_storeu_pd(
      grid_1, mask,
      _mm512_maskz_add_pd(mask, _mm512_maskz_loadu_pd(mask, grid_1), r1));
  _mm512_mask_storeu_pd(
      grid_2, mask,
      _mm512_maskz_add_pd(mask, _mm512_maskz_loadu_pd(mask, grid_2), r2));
  _mm512_mask_storeu_pd(
      grid_3, mask,
      _mm512_maskz_add_pd(mask, _mm512_maskz_loadu_pd(mask, grid_3), r3));
}

#else
/*******************************************************************************
 * \brief Integrate loop for ortho_cx_to_grid using AVX-512, for a strip of NL
 *        (1 <= NL <= 4) consecutive lxp starting at LXP0. Accumulates full
 *        8-wide chunks plus the per-section masked 1..7 remainder vertically,
 *        then performs one horizontal reduction per section.
 ******************************************************************************/
static inline void __attribute__((always_inline)) ortho_cx_to_grid_avx512_strip(
    const int nl, const int lxp0, const int lp, const int cmax,
    const int istart, const int istop, const int cube2grid,
    const double pol[3][lp + 1][2 * cmax + 1], double *cx, const double *grid_0,
    const double *grid_1, const double *grid_2, const double *grid_3) {

  __m512d acc[4][4];
  for (int l = 0; l < nl; l++) {
    for (int k = 0; k < 4; k++) {
      acc[l][k] = _mm512_setzero_pd();
    }
  }

  int i = istart;
  for (; i <= istop - 7; i += 8) {
    const int ig = i + cube2grid;
    const __m512d g_vec[4] = {
        _mm512_loadu_pd(&grid_0[ig]), _mm512_loadu_pd(&grid_1[ig]),
        _mm512_loadu_pd(&grid_2[ig]), _mm512_loadu_pd(&grid_3[ig])};
    for (int l = 0; l < nl; l++) {
      const __m512d p_vec = _mm512_loadu_pd(&pol[0][lxp0 + l][i + cmax]);
      for (int k = 0; k < 4; k++) {
        acc[l][k] = _mm512_fmadd_pd(p_vec, g_vec[k], acc[l][k]);
      }
    }
  }

  const int rem = istop - i + 1;
  if (rem > 0) {
    const __mmask8 mask = (__mmask8)((1U << rem) - 1U);
    const int ig = i + cube2grid;
    const __m512d g_vec[4] = {_mm512_maskz_loadu_pd(mask, &grid_0[ig]),
                              _mm512_maskz_loadu_pd(mask, &grid_1[ig]),
                              _mm512_maskz_loadu_pd(mask, &grid_2[ig]),
                              _mm512_maskz_loadu_pd(mask, &grid_3[ig])};
    for (int l = 0; l < nl; l++) {
      const __m512d p_vec =
          _mm512_maskz_loadu_pd(mask, &pol[0][lxp0 + l][i + cmax]);
      for (int k = 0; k < 4; k++) {
        acc[l][k] = _mm512_mask3_fmadd_pd(p_vec, g_vec[k], acc[l][k], mask);
      }
    }
  }

  for (int l = 0; l < nl; l++) {
    // Fold each 512-bit accumulator to 256-bit, then sum 4 dot products at once.
    __m256d xy[4];
    for (int k = 0; k < 4; k++) {
      xy[k] = _mm256_add_pd(_mm512_castpd512_pd256(acc[l][k]),
                            _mm512_extractf64x4_pd(acc[l][k], 1));
    }
    const __m256d r_vec = ortho_hsum4_avx2(xy[0], xy[1], xy[2], xy[3]);
    double *cx_base = &cx[(lxp0 + l) * 4];
    _mm256_storeu_pd(cx_base, _mm256_add_pd(r_vec, _mm256_loadu_pd(cx_base)));
  }
}

/*******************************************************************************
 * \brief Integrate loop for ortho_cx_to_grid using AVX-512 over all lxp, with
 *        compile-time strip widths (max 4 lxp = 16 zmm accs) so no spills occur.
 ******************************************************************************/
static inline void __attribute__((always_inline))
ortho_cx_to_grid_avx512(const int lp, const int cmax, const int istart,
                        const int istop, const int cube2grid,
                        const double pol[3][lp + 1][2 * cmax + 1], double *cx,
                        const double *grid_0, const double *grid_1,
                        const double *grid_2, const double *grid_3) {

  // Strips of 4 lxp (16 accumulators), so no accumulator spills for any lp.
  int lxp0 = 0;
  for (; lxp0 + 3 <= lp; lxp0 += 4) {
    ortho_cx_to_grid_avx512_strip(4, lxp0, lp, cmax, istart, istop, cube2grid,
                                  pol, cx, grid_0, grid_1, grid_2, grid_3);
  }
  switch (lp - lxp0 + 1) {
  case 1:
    ortho_cx_to_grid_avx512_strip(1, lxp0, lp, cmax, istart, istop, cube2grid,
                                  pol, cx, grid_0, grid_1, grid_2, grid_3);
    break;
  case 2:
    ortho_cx_to_grid_avx512_strip(2, lxp0, lp, cmax, istart, istop, cube2grid,
                                  pol, cx, grid_0, grid_1, grid_2, grid_3);
    break;
  case 3:
    ortho_cx_to_grid_avx512_strip(3, lxp0, lp, cmax, istart, istop, cube2grid,
                                  pol, cx, grid_0, grid_1, grid_2, grid_3);
    break;
  default:
    break;
  }
}
#endif
#endif // __AVX512F__

/*******************************************************************************
 * \brief Collocates coefficients C_x onto the grid for orthorhombic case.
 * \author Ole Schuett
 ******************************************************************************/
static inline void __attribute__((always_inline))
ortho_cx_to_grid(const int lp, const int kg1, const int kg2, const int jg1,
                 const int jg2, const int cmax,
                 const double pol[3][lp + 1][2 * cmax + 1],
                 const int map[3][2 * cmax + 1],
                 const int sections[3][2 * cmax + 1], const int npts_local[3],
                 int **sphere_bounds_iter, GRID_CONST_WHEN_COLLOCATE double *cx,
                 GRID_CONST_WHEN_INTEGRATE double *grid) {

  // Lower and upper sphere bounds relative to center, ie. in cube coordinates.
  const int lb = *((*sphere_bounds_iter)++);
  const int ub = 1 - lb;

  const int stride = npts_local[1] * npts_local[0];
  const int grid_index_0 = kg1 * stride + jg1 * npts_local[0];
  const int grid_index_1 = kg2 * stride + jg1 * npts_local[0];
  const int grid_index_2 = kg1 * stride + jg2 * npts_local[0];
  const int grid_index_3 = kg2 * stride + jg2 * npts_local[0];
  GRID_CONST_WHEN_INTEGRATE double *grid_base_0 = &grid[grid_index_0];
  GRID_CONST_WHEN_INTEGRATE double *grid_base_1 = &grid[grid_index_1];
  GRID_CONST_WHEN_INTEGRATE double *grid_base_2 = &grid[grid_index_2];
  GRID_CONST_WHEN_INTEGRATE double *grid_base_3 = &grid[grid_index_3];

  // AVX instructions can only load/store from evenly spaced memory locations.
  // Since the sphere bounds can wrap around due to the grid's periodicity,
  // the inner loop runs over sections with homogeneous cube to grid mapping.
  for (int istart = lb; istart <= ub; istart++) {
    const int istop = imin(ub, istart + sections[0][istart + cmax]);
    const int cube2grid = map[0][istart + cmax] - istart;

#if defined(__AVX512F__)
#if (GRID_DO_COLLOCATE)
    // Process 16-wide chunks, then optional 8-wide chunk, then masked 1..7 tail.
    int i = istart;
    for (; i <= istop - 15; i += 16) {
      const int ig = i + cube2grid;
      ortho_cx_to_grid_avx512(2, lp, cmax, i, pol, cx, &grid_base_0[ig],
                              &grid_base_1[ig], &grid_base_2[ig],
                              &grid_base_3[ig]);
    }
    if (i <= istop - 7) {
      const int ig = i + cube2grid;
      ortho_cx_to_grid_avx512(1, lp, cmax, i, pol, cx, &grid_base_0[ig],
                              &grid_base_1[ig], &grid_base_2[ig],
                              &grid_base_3[ig]);
      i += 8;
    }
    const int rem = istop - i + 1;
    if (rem > 0) {
      const int ig = i + cube2grid;
      ortho_cx_to_grid_avx512_masked(lp, cmax, i, rem, pol, cx,
                                     &grid_base_0[ig], &grid_base_1[ig],
                                     &grid_base_2[ig], &grid_base_3[ig]);
    }
#else
    // Process full 8-wide chunks + masked 1..7 remainder per section.
    ortho_cx_to_grid_avx512(lp, cmax, istart, istop, cube2grid, pol, cx,
                            grid_base_0, grid_base_1, grid_base_2, grid_base_3);
#endif
#elif defined(__AVX2__) && defined(__FMA__)
    int i = istart;
#if !(GRID_DO_COLLOCATE)
    if (istop - i + 1 >= 4) {
      const int istop_vec4 = i + 4 * ((istop - i + 1) / 4) - 1;
      ortho_cx_to_grid_avx2_lines(lp, cmax, i, istop_vec4, cube2grid, pol, cx,
                                  grid_base_0, grid_base_1, grid_base_2,
                                  grid_base_3);
      i = istop_vec4 + 1;
    }
#else
    for (; i <= istop - 3; i += 4) {
      const int ig = i + cube2grid;
      ortho_cx_to_grid_avx2(lp, cmax, i, pol, cx, &grid_base_0[ig],
                            &grid_base_1[ig], &grid_base_2[ig],
                            &grid_base_3[ig]);
    }
#endif
    // Remaining 1..3 points using 4-wide cx vectorization (zero vgatherqpd).
    for (; i <= istop; i++) {
      const int ig = i + cube2grid;
      ortho_cx_to_grid_scalar(lp, cmax, i, pol, cx, &grid_base_0[ig],
                              &grid_base_1[ig], &grid_base_2[ig],
                              &grid_base_3[ig]);
    }
#else
    for (int i = istart; i <= istop; i++) {
      const int ig = i + cube2grid;
      ortho_cx_to_grid_scalar(lp, cmax, i, pol, cx, &grid_base_0[ig],
                              &grid_base_1[ig], &grid_base_2[ig],
                              &grid_base_3[ig]);
    }
#endif
    istart = istop;
  }
}

/*******************************************************************************
 * \brief Transforms coefficients C_xy into C_x by fixing grid index j.
 *        Order-preserving lxp-outer / lyp-inner layout keeps cx in registers
 *        (zero intermediate stack RMW) and preserves exact lyp = 0..lp-lxp
 *        (collocate) and cx01*vp1 -> cx23*vp2 (integrate) FP evaluation order.
 * \author Ole Schuett
 ******************************************************************************/
static inline void __attribute__((always_inline))
ortho_cxy_to_cx(const int lp, const int j1, const int j2, const int cmax,
                const double pol[3][lp + 1][2 * cmax + 1],
                GRID_CONST_WHEN_COLLOCATE double *cxy,
                GRID_CONST_WHEN_INTEGRATE double *cx) {

  const int j1c = j1 + cmax;
  const int j2c = j2 + cmax;
#if (GRID_DO_COLLOCATE)
  // collocate: lyp == 0 initializes cx directly, then sequential lyp = 1..lp-lxp
#if defined(__AVX2__) && defined(__FMA__)
  if (lp <= 4) {
    __m256d vp[5];
    for (int lyp = 0; lyp <= lp; lyp++) {
      const double p1 = pol[1][lyp][j1c];
      const double p2 = pol[1][lyp][j2c];
      vp[lyp] = _mm256_set_pd(p2, p2, p1, p1);
    }
    for (int lxp = 0; lxp <= lp; lxp++) {
      const __m128d cxy0 = _mm_loadu_pd(&cxy[lxp * 2]);
      __m256d vcx = _mm256_mul_pd(_mm256_set_m128d(cxy0, cxy0), vp[0]);
      for (int lyp = 1; lyp <= lp - lxp; lyp++) {
        const __m128d cxy_pair =
            _mm_loadu_pd(&cxy[lyp * (lp + 1) * 2 + lxp * 2]);
        vcx =
            _mm256_fmadd_pd(_mm256_set_m128d(cxy_pair, cxy_pair), vp[lyp], vcx);
      }
      _mm256_storeu_pd(&cx[lxp * 4], vcx);
    }
  } else {
    const double p1_0 = pol[1][0][j1c];
    const double p2_0 = pol[1][0][j2c];
    const __m256d vp0 = _mm256_set_pd(p2_0, p2_0, p1_0, p1_0);
    for (int lxp = 0; lxp <= lp; lxp++) {
      const __m128d cxy0 = _mm_loadu_pd(&cxy[lxp * 2]);
      __m256d vcx = _mm256_mul_pd(_mm256_set_m128d(cxy0, cxy0), vp0);
      for (int lyp = 1; lyp <= lp - lxp; lyp++) {
        const double p1 = pol[1][lyp][j1c];
        const double p2 = pol[1][lyp][j2c];
        const __m128d cxy_pair =
            _mm_loadu_pd(&cxy[lyp * (lp + 1) * 2 + lxp * 2]);
        vcx = _mm256_fmadd_pd(_mm256_set_m128d(cxy_pair, cxy_pair),
                              _mm256_set_pd(p2, p2, p1, p1), vcx);
      }
      _mm256_storeu_pd(&cx[lxp * 4], vcx);
    }
  }
#else
  const double p1_0 = pol[1][0][j1c];
  const double p2_0 = pol[1][0][j2c];
  for (int lxp = 0; lxp <= lp; lxp++) {
    double c0 = cxy[lxp * 2 + 0] * p1_0;
    double c1 = cxy[lxp * 2 + 1] * p1_0;
    double c2 = cxy[lxp * 2 + 0] * p2_0;
    double c3 = cxy[lxp * 2 + 1] * p2_0;
    for (int lyp = 1; lyp <= lp - lxp; lyp++) {
      const double p1 = pol[1][lyp][j1c];
      const double p2 = pol[1][lyp][j2c];
      const int cxy_index = lyp * (lp + 1) * 2 + lxp * 2;
      c0 += cxy[cxy_index + 0] * p1;
      c1 += cxy[cxy_index + 1] * p1;
      c2 += cxy[cxy_index + 0] * p2;
      c3 += cxy[cxy_index + 1] * p2;
    }
    cx[lxp * 4 + 0] = c0;
    cx[lxp * 4 + 1] = c1;
    cx[lxp * 4 + 2] = c2;
    cx[lxp * 4 + 3] = c3;
  }
#endif
#else
  // integrate: exact cx01 * vp1 then cx23 * vp2 update to cxy[lyp][lxp][0..1]
#if defined(__AVX2__) && defined(__FMA__)
  if (lp <= 4) {
    __m128d vp1[5], vp2[5];
    for (int lyp = 0; lyp <= lp; lyp++) {
      vp1[lyp] = _mm_set1_pd(pol[1][lyp][j1c]);
      vp2[lyp] = _mm_set1_pd(pol[1][lyp][j2c]);
    }
    for (int lxp = 0; lxp <= lp; lxp++) {
      const __m256d vcx = _mm256_loadu_pd(&cx[lxp * 4]);
      const __m128d cx01 = _mm256_castpd256_pd128(vcx);
      const __m128d cx23 = _mm256_extractf128_pd(vcx, 1);
      for (int lyp = 0; lyp <= lp - lxp; lyp++) {
        const int cxy_index = lyp * (lp + 1) * 2 + lxp * 2;
        __m128d vcxy = _mm_loadu_pd(&cxy[cxy_index]);
        vcxy = _mm_fmadd_pd(cx01, vp1[lyp], vcxy);
        vcxy = _mm_fmadd_pd(cx23, vp2[lyp], vcxy);
        _mm_storeu_pd(&cxy[cxy_index], vcxy);
      }
    }
  } else {
    for (int lxp = 0; lxp <= lp; lxp++) {
      const __m256d vcx = _mm256_loadu_pd(&cx[lxp * 4]);
      const __m128d cx01 = _mm256_castpd256_pd128(vcx);
      const __m128d cx23 = _mm256_extractf128_pd(vcx, 1);
      for (int lyp = 0; lyp <= lp - lxp; lyp++) {
        const int cxy_index = lyp * (lp + 1) * 2 + lxp * 2;
        const __m128d vp1 = _mm_set1_pd(pol[1][lyp][j1c]);
        const __m128d vp2 = _mm_set1_pd(pol[1][lyp][j2c]);
        __m128d vcxy = _mm_loadu_pd(&cxy[cxy_index]);
        vcxy = _mm_fmadd_pd(cx01, vp1, vcxy);
        vcxy = _mm_fmadd_pd(cx23, vp2, vcxy);
        _mm_storeu_pd(&cxy[cxy_index], vcxy);
      }
    }
  }
#else
  for (int lxp = 0; lxp <= lp; lxp++) {
    const double c0 = cx[lxp * 4 + 0];
    const double c1 = cx[lxp * 4 + 1];
    const double c2 = cx[lxp * 4 + 2];
    const double c3 = cx[lxp * 4 + 3];
    for (int lyp = 0; lyp <= lp - lxp; lyp++) {
      const double p1 = pol[1][lyp][j1c];
      const double p2 = pol[1][lyp][j2c];
      const int cxy_index = lyp * (lp + 1) * 2 + lxp * 2;
      cxy[cxy_index + 0] += c0 * p1;
      cxy[cxy_index + 1] += c1 * p1;
      cxy[cxy_index + 0] += c2 * p2;
      cxy[cxy_index + 1] += c3 * p2;
    }
  }
#endif
#endif
}

/*******************************************************************************
 * \brief Loop body of ortho_cxy_to_grid to be inlined for specialized lp.
 * \author Ole Schuett
 ******************************************************************************/
static inline void __attribute__((always_inline)) ortho_cxy_to_grid_low(
    const int lp, const int j1, const int j2, const int kg1, const int kg2,
    const int jg1, const int jg2, const int cmax,
    const double pol[3][lp + 1][2 * cmax + 1], const int map[3][2 * cmax + 1],
    const int sections[3][2 * cmax + 1], const int npts_local[3],
    int **sphere_bounds_iter, double *cx, GRID_CONST_WHEN_COLLOCATE double *cxy,
    GRID_CONST_WHEN_INTEGRATE double *grid) {

#if (GRID_DO_COLLOCATE)
  // collocate
  ortho_cxy_to_cx(lp, j1, j2, cmax, pol, cxy, cx);
  ortho_cx_to_grid(lp, kg1, kg2, jg1, jg2, cmax, pol, map, sections, npts_local,
                   sphere_bounds_iter, cx, grid);
#else
  // integrate
  ortho_cx_to_grid(lp, kg1, kg2, jg1, jg2, cmax, pol, map, sections, npts_local,
                   sphere_bounds_iter, cx, grid);
  ortho_cxy_to_cx(lp, j1, j2, cmax, pol, cxy, cx);
#endif
}

#if (!GRID_DO_COLLOCATE)
/*******************************************************************************
 * \brief Zeros the (lp+1)*4 coefficients C_x. Low values of lp get a
 *        compile-time constant length, which compilers lower to inline stores
 *        instead of a library memset call.
 ******************************************************************************/
static inline void __attribute__((always_inline)) ortho_zero_cx(const int lp,
                                                                double *cx) {
#if GRID_MAX_LP_OPTIMIZED != 9
#error "Update the cases of ortho_zero_cx."
#endif
#define GRID_ZERO_CX_CASE(LP)                                                  \
  case LP:                                                                     \
    for (int m = 0; m < 4 * (LP + 1); m++) {                                   \
      cx[m] = 0.0;                                                             \
    }                                                                          \
    break;
  switch (lp) {
    GRID_ZERO_CX_CASE(0)
    GRID_ZERO_CX_CASE(1)
    GRID_ZERO_CX_CASE(2)
    GRID_ZERO_CX_CASE(3)
    GRID_ZERO_CX_CASE(4)
    GRID_ZERO_CX_CASE(5)
    GRID_ZERO_CX_CASE(6)
    GRID_ZERO_CX_CASE(7)
    GRID_ZERO_CX_CASE(8)
    GRID_ZERO_CX_CASE(9)
  default:
    memset(cx, 0, (size_t)(lp + 1) * 4 * sizeof(double));
    break;
  }
#undef GRID_ZERO_CX_CASE
}
#endif

/*******************************************************************************
 * \brief j1 loop of ortho_cxy_to_grid, instantiated per specialized lp outside
 *        the j1 loop so dispatch runs once per plane instead of per j1 line.
 ******************************************************************************/
static inline void __attribute__((always_inline)) ortho_cxy_to_grid_loop(
    const int lp, const int jstart, const int kg1, const int kg2,
    const int cmax, const double pol[3][lp + 1][2 * cmax + 1],
    const int map[3][2 * cmax + 1], const int sections[3][2 * cmax + 1],
    const int npts_local[3], int **sphere_bounds_iter, double *cx,
    GRID_CONST_WHEN_COLLOCATE double *cxy,
    GRID_CONST_WHEN_INTEGRATE double *grid) {

  for (int j1 = jstart; j1 <= 0; j1++) {
    const int j2 = 1 - j1;
    const int jg1 = map[1][j1 + cmax];
    const int jg2 = map[1][j2 + cmax];

#if (!GRID_DO_COLLOCATE)
    ortho_zero_cx(lp, cx);
#endif

    ortho_cxy_to_grid_low(lp, j1, j2, kg1, kg2, jg1, jg2, cmax, pol, map,
                          sections, npts_local, sphere_bounds_iter, cx, cxy,
                          grid);
  }
}

/*******************************************************************************
 * \brief Collocates coefficients C_xy onto the grid for orthorhombic case.
 *        Specializes lp = 2, 3, 4 (>82% of cycles) hoisted outside j1 loop,
 *        keeping code size well inside L1I cache with clean generic fallback.
 * \author Ole Schuett
 ******************************************************************************/
static inline void ortho_cxy_to_grid(
    const int lp, const int kg1, const int kg2, const int cmax,
    const double pol[3][lp + 1][2 * cmax + 1], const int map[3][2 * cmax + 1],
    const int sections[3][2 * cmax + 1], const int npts_local[3],
    int **sphere_bounds_iter, GRID_CONST_WHEN_COLLOCATE double *cxy,
    GRID_CONST_WHEN_INTEGRATE double *grid) {

  // The cube contains an even number of grid points in each direction and
  // collocation is always performed on a pair of two opposing grid points.
  // Hence, the points with index 0 and 1 are both assigned distance zero via
  // the formular distance=(2*index-1)/2.

  const int jstart = *((*sphere_bounds_iter)++);
#if defined(__MLIR_PILOT)
  {
    const int64_t plane_stride = (int64_t)npts_local[1] * (int64_t)npts_local[0];
    const int64_t p0_off = (int64_t)kg1 * plane_stride;
    const int64_t p1_off = (int64_t)kg2 * plane_stride;
#if (GRID_DO_COLLOCATE)
    if (cp2k_mlir_grid_plane_col(lp, cxy, &pol[0][0][0], &pol[1][0][0], map[0],
                                 map[1], sections[0], *sphere_bounds_iter,
                                 jstart, cmax, 2 * cmax + 1, npts_local[0],
                                 p0_off, p1_off, grid)) {
      *sphere_bounds_iter += (1 - jstart);
      return;
    }
#else
    if (cp2k_mlir_grid_plane_int(lp, &pol[0][0][0], &pol[1][0][0], map[0],
                                 map[1], sections[0], *sphere_bounds_iter,
                                 jstart, cmax, 2 * cmax + 1, npts_local[0],
                                 p0_off, p1_off, grid, cxy)) {
      *sphere_bounds_iter += (1 - jstart);
      return;
    }
#endif
  }
#endif
  switch (lp) {
  case 2: {
    double cx[4 * 3];
    ortho_cxy_to_grid_loop(2, jstart, kg1, kg2, cmax, pol, map, sections,
                           npts_local, sphere_bounds_iter, cx, cxy, grid);
    break;
  }
  case 3: {
    double cx[4 * 4];
    ortho_cxy_to_grid_loop(3, jstart, kg1, kg2, cmax, pol, map, sections,
                           npts_local, sphere_bounds_iter, cx, cxy, grid);
    break;
  }
  case 4: {
    double cx[4 * 5];
    ortho_cxy_to_grid_loop(4, jstart, kg1, kg2, cmax, pol, map, sections,
                           npts_local, sphere_bounds_iter, cx, cxy, grid);
    break;
  }
  default: {
    double cx_stack[4 * (GRID_MAX_LP_OPTIMIZED + 1)];
    double *cx_heap = NULL;
    double *cx = cx_stack;
    if (__builtin_expect(lp > GRID_MAX_LP_OPTIMIZED, 0)) {
      cx_heap = (double *)malloc((size_t)(lp + 1) * 4 * sizeof(double));
      if (cx_heap == NULL) {
        fprintf(stderr, "Error: Out of memory allocating ortho cx buffer.\n");
        abort();
      }
      cx = cx_heap;
    }
    ortho_cxy_to_grid_loop(lp, jstart, kg1, kg2, cmax, pol, map, sections,
                           npts_local, sphere_bounds_iter, cx, cxy, grid);
    if (cx_heap != NULL) {
      free(cx_heap);
    }
    break;
  }
  }
}

/*******************************************************************************
 * \brief Transforms coefficients C_xyz into C_xz by fixing grid index k.
 * \author Ole Schuett
 ******************************************************************************/
static inline void ortho_cxyz_to_cxy(const int lp, const int k1, const int k2,
                                     const int cmax,
                                     const double pol[3][lp + 1][2 * cmax + 1],
                                     GRID_CONST_WHEN_COLLOCATE double *cxyz,
                                     GRID_CONST_WHEN_INTEGRATE double *cxy) {

  for (int lzp = 0; lzp <= lp; lzp++) {
    for (int lyp = 0; lyp <= lp - lzp; lyp++) {
      for (int lxp = 0; lxp <= lp - lzp - lyp; lxp++) {
        const double p1 = pol[2][lzp][k1 + cmax];
        const double p2 = pol[2][lzp][k2 + cmax];
        const int cxyz_index =
            lzp * (lp + 1) * (lp + 1) + lyp * (lp + 1) + lxp; // [lzp, lyp, lxp]
        const int cxy_index = lyp * (lp + 1) * 2 + lxp * 2;   // [lyp, lxp, 0]

#if (GRID_DO_COLLOCATE)
        // collocate
        cxy[cxy_index + 0] += cxyz[cxyz_index] * p1;
        cxy[cxy_index + 1] += cxyz[cxyz_index] * p2;
#else
        // integrate
        cxyz[cxyz_index] += cxy[cxy_index + 0] * p1;
        cxyz[cxyz_index] += cxy[cxy_index + 1] * p2;
#endif
      }
    }
  }
}

/*******************************************************************************
 * \brief Collocates coefficients C_xyz onto the grid for orthorhombic case.
 * \author Ole Schuett
 ******************************************************************************/
static inline void
ortho_cxyz_to_grid(const int lp, const double zetp, const double dh[3][3],
                   const double dh_inv[3][3], const double rp[3],
                   const int npts_global[3], const int npts_local[3],
                   const int shift_local[3], const double radius,
                   GRID_CONST_WHEN_COLLOCATE double *cxyz,
                   GRID_CONST_WHEN_INTEGRATE double *grid, uint8_t *touched_z) {

  // *** position of the gaussian product
  //
  // this is the actual definition of the position on the grid
  // i.e. a point rp(:) gets here grid coordinates
  // MODULO(rp(:)/dr(:),npts_global(:))+1
  // hence (0.0,0.0,0.0) in real space is rsgrid%lb on the rsgrid in Fortran
  // and (1,1,1) on grid here in C.

  // cubecenter(:) = FLOOR(MATMUL(dh_inv, rp))
  int cubecenter[3];
  for (int i = 0; i < 3; i++) {
    double dh_inv_rp = 0.0;
    for (int j = 0; j < 3; j++) {
      dh_inv_rp += dh_inv[j][i] * rp[j];
    }
    cubecenter[i] = (int)floor(dh_inv_rp);
  }

  double roffset[3];
  for (int i = 0; i < 3; i++) {
    roffset[i] = rp[i] - ((double)cubecenter[i]) * dh[i][i];
  }

  // Lookup loop bounds for spherical cutoff.
  int *sphere_bounds;
  double disr_radius;
  grid_sphere_cache_lookup(radius, dh, dh_inv, &sphere_bounds, &disr_radius);
  int **sphere_bounds_iter = &sphere_bounds;

  // Cube bounds.
  int lb_cube[3], ub_cube[3];
  for (int i = 0; i < 3; i++) {
    lb_cube[i] = (int)ceil(-1e-8 - disr_radius * dh_inv[i][i]);
    ub_cube[i] = 1 - lb_cube[i];
    // If grid is not period check that cube fits without wrapping.
    if (npts_global[i] != npts_local[i]) {
      const int64_t offset =
          (int64_t)modulo_i64((int64_t)cubecenter[i] + (int64_t)lb_cube[i] -
                                  (int64_t)shift_local[i],
                              npts_global[i]) -
          (int64_t)lb_cube[i];
      assert(offset + ub_cube[i] < npts_local[i]);
      assert(offset + lb_cube[i] >= 0);
      (void)offset; // unused when NDEBUG is defined
    }
  }

  // cmax = MAXVAL(ub_cube)
  const int cmax = imax(imax(ub_cube[0], ub_cube[1]), ub_cube[2]);

  // Precompute (x-xp)**lp*exp(..) for each direction.
  double pol_mutable[3][lp + 1][2 * cmax + 1];
  for (int idir = 0; idir < 3; idir++) {
    const double dr = dh[idir][idir];
    const double ro = roffset[idir];
    //  Reuse the result from the previous gridpoint to avoid to many exps:
    //  exp( -a*(x+d)**2) = exp(-a*x**2)*exp(-2*a*x*d)*exp(-a*d**2)
    //  exp(-2*a*(x+d)*d) = exp(-2*a*x*d)*exp(-2*a*d**2)
    const double t_exp_1 = exp(-zetp * pow(dr, 2));
    const double t_exp_2 = pow(t_exp_1, 2);
    double t_exp_min_1 = exp(-zetp * pow(+dr - ro, 2));
    double t_exp_min_2 = exp(-2 * zetp * (+dr - ro) * (-dr));
    for (int ig = 0; ig >= lb_cube[idir]; ig--) {
      const double rpg = ig * dr - ro;
      t_exp_min_1 *= t_exp_min_2 * t_exp_1;
      t_exp_min_2 *= t_exp_2;
      double pg = t_exp_min_1;
      for (int icoef = 0; icoef <= lp; icoef++) {
        pol_mutable[idir][icoef][ig + cmax] = pg; // exp(-zetp*rpg**2)
        pg *= rpg;
      }
    }
    double t_exp_plus_1 = exp(-zetp * pow(-ro, 2));
    double t_exp_plus_2 = exp(-2 * zetp * (-ro) * (+dr));
    for (int ig = 0; ig >= lb_cube[idir]; ig--) {
      const double rpg = (1 - ig) * dr - ro;
      t_exp_plus_1 *= t_exp_plus_2 * t_exp_1;
      t_exp_plus_2 *= t_exp_2;
      double pg = t_exp_plus_1;
      for (int icoef = 0; icoef <= lp; icoef++) {
        pol_mutable[idir][icoef][1 - ig + cmax] = pg; // exp(-zetp*rpg**2)
        pg *= rpg;
      }
    }
  }
  const double(*pol)[lp + 1][2 * cmax + 1] =
      (const double(*)[lp + 1][2 * cmax + 1]) pol_mutable;

  // Precompute mapping from cube to grid indices for each direction
  // The first index is wrapped once, the remaining ones are stepped without
  // integer divisions; this also handles multiple wraps if 2*cmax+1 > npts.
  int map_mutable[3][2 * cmax + 1];
  for (int i = 0; i < 3; i++) {
    const int npts = npts_global[i];
    // == modulo(cubecenter - cmax - shift, npts)
    int idx = modulo_i64(
        (int64_t)cubecenter[i] - (int64_t)cmax - (int64_t)shift_local[i], npts);
    for (int k = 0; k <= 2 * cmax; k++) {
      map_mutable[i][k] = idx;
      idx = (idx + 1 == npts) ? 0 : idx + 1;
    }
  }
  const int(*map)[2 * cmax + 1] = (const int(*)[2 * cmax + 1]) map_mutable;

  // Precompute length of sections with homogeneous cube to grid mapping.
  int sections_mutable[3][2 * cmax + 1];
  for (int i = 0; i < 3; i++) {
    for (int kg = 2 * cmax; kg >= 0; kg--) {
      if (kg == 2 * cmax || map[i][kg] != map[i][kg + 1] - 1) {
        sections_mutable[i][kg] = 0;
      } else {
        sections_mutable[i][kg] = sections_mutable[i][kg + 1] + 1;
      }
    }
  }
  const int(*sections)[2 * cmax + 1] =
      (const int(*)[2 * cmax + 1]) sections_mutable;

  // Loop over k dimension of the cube.
  const int kstart = *((*sphere_bounds_iter)++);
  const size_t cxy_size = (lp + 1) * (lp + 1) * 2;
  double cxy[cxy_size];
#if (GRID_DO_COLLOCATE)
  const size_t plane_size = (size_t)npts_local[0] * (size_t)npts_local[1];
#else
  (void)touched_z;
#endif
  for (int k1 = kstart; k1 <= 0; k1++) {
    const int k2 = 1 - k1;
    const int kg1 = map[2][k1 + cmax];
    const int kg2 = map[2][k2 + cmax];

#if (GRID_DO_COLLOCATE)
    // collocate
#if defined(__MLIR_PILOT)
    if (!cp2k_mlir_grid_cxyz_to_cxy_col(lp, k1 + cmax, k2 + cmax, 2 * cmax + 1,
                                        &pol[2][0][0], cxyz, cxy)) {
      memset(cxy, 0, cxy_size * sizeof(double));
      ortho_cxyz_to_cxy(lp, k1, k2, cmax, pol, cxyz, cxy);
    }
#else
    memset(cxy, 0, cxy_size * sizeof(double));
    ortho_cxyz_to_cxy(lp, k1, k2, cmax, pol, cxyz, cxy);
#endif
    ensure_z_plane_zeroed(grid, plane_size, touched_z, kg1);
    ensure_z_plane_zeroed(grid, plane_size, touched_z, kg2);
    ortho_cxy_to_grid(lp, kg1, kg2, cmax, pol, map, sections, npts_local,
                      sphere_bounds_iter, cxy, grid);
#else
    // integrate
    memset(cxy, 0, cxy_size * sizeof(double));
    ortho_cxy_to_grid(lp, kg1, kg2, cmax, pol, map, sections, npts_local,
                      sphere_bounds_iter, cxy, grid);
#if defined(__MLIR_PILOT)
    if (!cp2k_mlir_grid_cxy_to_cxyz_int(lp, k1 + cmax, k2 + cmax, 2 * cmax + 1,
                                        &pol[2][0][0], cxy, cxyz))
#endif
      ortho_cxyz_to_cxy(lp, k1, k2, cmax, pol, cxyz, cxy);
#endif
  }
}

#define GRID_GENERAL_STACK_1D_SUM 384
#define GRID_GENERAL_STACK_2D_TOTAL 1024

static inline bool grid_size_mul_overflow(const size_t a, const size_t b,
                                          size_t *out) {
  if (a > 0 && b > SIZE_MAX / a) {
    return true;
  }
  *out = a * b;
  return false;
}

static inline bool grid_size_add_overflow(const size_t a, const size_t b,
                                          size_t *out) {
  if (b > SIZE_MAX - a) {
    return true;
  }
  *out = a + b;
  return false;
}

/*******************************************************************************
 * \brief Collocates coefficients C_i onto the grid for general case.
 * \author Ole Schuett
 ******************************************************************************/
static inline void __attribute__((always_inline)) general_ci_to_grid(
    const int lp, const int jg, const int kg, const int64_t ismin,
    const int64_t ismax, const int npts_local[3], const int index_min[3],
    const int index_max[3], const int map_i[], const int sections_i[],
    const double gp[3], const int64_t k, const int64_t j, const double exp_ij[],
    const double exp_jk[], const double exp_ki[],
    GRID_CONST_WHEN_COLLOCATE double *ci,
    GRID_CONST_WHEN_INTEGRATE double *grid) {

  const size_t base =
      ((size_t)kg * (size_t)npts_local[1] + (size_t)jg) * (size_t)npts_local[0];
  const size_t stride_i =
      (size_t)((int64_t)index_max[0] - (int64_t)index_min[0] + 1);
  const size_t stride_j =
      (size_t)((int64_t)index_max[1] - (int64_t)index_min[1] + 1);
  const size_t stride_k =
      (size_t)((int64_t)index_max[2] - (int64_t)index_min[2] + 1);
  const size_t rj = (size_t)(j - (int64_t)index_min[1]);
  const size_t rk = (size_t)(k - (int64_t)index_min[2]);
  const double exp_jk_val = exp_jk[rk * stride_j + rj];

  // AVX instructions can only load/store from evenly spaced memory locations.
  // Since the cube can wrap around due to the grid's periodicity,
  // the inner loop runs over sections with homogeneous cube to grid mapping.
  for (int64_t istart = ismin; istart <= ismax; istart++) {
    const int64_t ri0 = istart - (int64_t)index_min[0];
    const int64_t istop_cand = istart + (int64_t)sections_i[ri0];
    const int64_t istop = (ismax < istop_cand) ? ismax : istop_cand;
    const int ig0 = map_i[ri0];
    if (ig0 < 0) {
      istart = istop; // skip over out-of-bounds indicies
      continue;
    }

    const int64_t n = istop - istart + 1;
    for (int64_t m = 0; m < n; m++) {
      const int64_t i = istart + m;
      const size_t ri = (size_t)(ri0 + m);
      const size_t ig = (size_t)ig0 + (size_t)m;
      const double di = (double)i - gp[0];

      const size_t idx_ij = rj * stride_i + ri;
      const size_t idx_ki = ri * stride_k + rk;

      // Mathieu's trick: Calculate 3D Gaussian from three precomputed 2D tables
      //
      // r   =  (i-gp[0])*dh[0,:] + (j-gp[1])*dh[1,:] + (k-gp[2])*dh[2,:]
      //     =  a                 + b                 + c
      //
      // r**2  =  (a + b + c)**2  =  a**2 + b**2 + c**2 + 2ab + 2bc + 2ca
      //
      // exp(-r**2)  =  exp(-a(a+2b)) * exp(-b*(b+2c)) * exp(-c*(c+2a))
      //
      const double gaussian = exp_ij[idx_ij] * exp_jk_val * exp_ki[idx_ki];

      const size_t grid_index = base + ig; // [kg, jg, ig]
      double dip = gaussian;

#if (GRID_DO_COLLOCATE)
      // collocate
      double reg = 0.0;
      for (int il = 0; il <= lp; il++) {
        reg += ci[il] * dip;
        dip *= di;
      }
      grid[grid_index] += reg;
#else
      // integrate
      const double reg = grid[grid_index];
      for (int il = 0; il <= lp; il++) {
        ci[il] += reg * dip;
        dip *= di;
      }
#endif
    }
    istart = istop;
  }
}

/*******************************************************************************
 * \brief Transforms coefficients C_ij into C_i by fixing grid index j.
 * \author Ole Schuett
 ******************************************************************************/
static inline void __attribute__((always_inline))
general_cij_to_ci(const int lp, const double dj,
                  GRID_CONST_WHEN_COLLOCATE double *cij,
                  GRID_CONST_WHEN_INTEGRATE double *ci) {
  double djp = 1.0;
  for (int jl = 0; jl <= lp; jl++) {
    for (int il = 0; il <= lp - jl; il++) {
      const int cij_index = jl * (lp + 1) + il; // [jl, il]
#if (GRID_DO_COLLOCATE)
      ci[il] += cij[cij_index] * djp; // collocate
#else
      cij[cij_index] += ci[il] * djp; // integrate
#endif
    }
    djp *= dj;
  }
}

/*******************************************************************************
 * \brief Loop body of general_cij_to_grid to be inlined for low values of lp.
 * \author Ole Schuett
 ******************************************************************************/
static inline void __attribute__((always_inline)) general_cij_to_grid_low(
    const int lp, const int jg, const int kg, const int64_t ismin,
    const int64_t ismax, const int npts_local[3], const int index_min[3],
    const int index_max[3], const int map_i[], const int sections_i[],
    const double gp[3], const int64_t k, const int64_t j, const double exp_ij[],
    const double exp_jk[], const double exp_ki[], const double dj, double *ci,
    GRID_CONST_WHEN_COLLOCATE double *cij,
    GRID_CONST_WHEN_INTEGRATE double *grid) {

#if (GRID_DO_COLLOCATE)
  // collocate
  general_cij_to_ci(lp, dj, cij, ci);
  general_ci_to_grid(lp, jg, kg, ismin, ismax, npts_local, index_min, index_max,
                     map_i, sections_i, gp, k, j, exp_ij, exp_jk, exp_ki, ci,
                     grid);
#else
  // integrate
  general_ci_to_grid(lp, jg, kg, ismin, ismax, npts_local, index_min, index_max,
                     map_i, sections_i, gp, k, j, exp_ij, exp_jk, exp_ki, ci,
                     grid);
  general_cij_to_ci(lp, dj, cij, ci);
#endif
}

/*******************************************************************************
 * \brief Finds the bounds ismin, ismax of the loop over grid index i, such that
 *        the grid points (i,j,k) lie within the given radius and within
 *        [index_min_i, index_max_i].
 * \return False if no grid point of the line (j,k) lies within the radius
 *         and cube bounds.
 * \author Ole Schuett
 ******************************************************************************/
static inline bool __attribute__((always_inline))
general_line_bounds(const int64_t j, const int64_t k, const double dh[3][3],
                    const double gp[3], const double radius,
                    const int index_min_i, const int index_max_i,
                    int64_t *ismin, int64_t *ismax) {
  //--------------------------------------------------------------------
  // Find bounds for the inner loop based on a quadratic equation in
  // t = i - gp[0] to avoid catastrophic cancellation for large gp[0].
  //
  // The real-space vector from the center of the gaussian to the
  // grid point i,j,k is given by:
  //   r = t*dh[0,:] + (j-gp[1])*dh[1,:] + (k-gp[2])*dh[2,:]
  //     = t*dh[0,:] + w
  //
  // The squared distance works out to:
  //   r**2 = a * t**2 + 2 * b_half * t + c
  //
  // Solving r**2 == radius**2 for t yields:
  //   d_quarter = b_half**2 - a * (c - radius**2)
  //   i = gp[0] + (-b_half \pm sqrt(d_quarter)) / a
  //
  const double dj = (double)j - gp[1];
  const double dk = (double)k - gp[2];
  const double w0 = dj * dh[1][0] + dk * dh[2][0];
  const double w1 = dj * dh[1][1] + dk * dh[2][1];
  const double w2 = dj * dh[1][2] + dk * dh[2][2];
  const double a =
      dh[0][0] * dh[0][0] + dh[0][1] * dh[0][1] + dh[0][2] * dh[0][2];
  const double b_half = w0 * dh[0][0] + w1 * dh[0][1] + w2 * dh[0][2];
  const double c = w0 * w0 + w1 * w1 + w2 * w2;
  const double r2_max = radius * radius;
  const double d_quarter = b_half * b_half - a * (c - r2_max);

  if (!(a > 0.0) || !(r2_max >= 0.0)) {
    return false;
  }
  const double lo = (double)index_min_i;
  const double hi = (double)index_max_i;
  if (__builtin_expect(!(0.0 < d_quarter), 0)) {
    if (!(d_quarter >= -1e-11 * a * (c + r2_max))) {
      return false;
    }
    // Tangent or within FP rounding of tangency: directly test bracketing
    // integer grid points against exact r^2 <= radius^2 (avoids O(sqrt(eps))
    // root shift exceeding linear endpoint tolerances).
    const double x0 = gp[0] - b_half / a;
    if (!(x0 <= hi + 1.0 && x0 >= lo - 1.0)) {
      return false;
    }
    const int64_t i_lo = (x0 < lo)
                             ? (int64_t)index_min_i
                             : ((x0 > hi) ? (int64_t)index_max_i
                                          : (int64_t)floor(x0));
    const int64_t i_hi = (x0 > hi)
                             ? (int64_t)index_max_i
                             : ((x0 < lo) ? (int64_t)index_min_i
                                          : (int64_t)ceil(x0));
    int64_t found_min = (int64_t)index_max_i + 1;
    int64_t found_max = (int64_t)index_min_i - 1;
    for (int64_t ii = i_lo; ii <= i_hi; ii++) {
      const double t = (double)ii - gp[0];
      const double r0 = t * dh[0][0] + w0;
      const double r1 = t * dh[0][1] + w1;
      const double r2 = t * dh[0][2] + w2;
      if (r0 * r0 + r1 * r1 + r2 * r2 <= r2_max) {
        if (ii < found_min) {
          found_min = ii;
        }
        if (ii > found_max) {
          found_max = ii;
        }
      }
    }
    if (found_min > found_max) {
      return false;
    }
    *ismin = found_min;
    *ismax = found_max;
    return true;
  }
  const double sqrt_dq = sqrt(d_quarter);
  const double inv_a = 1.0 / a;
  const double xmin = gp[0] + (-b_half - sqrt_dq) * inv_a;
  const double xmax = gp[0] + (-b_half + sqrt_dq) * inv_a;
  if (!(xmin <= hi + 1.0 && xmax >= lo - 1.0)) {
    return false;
  }
  int64_t imin_i = (xmin < lo)
                       ? (int64_t)index_min_i
                       : ((xmin > hi) ? ((int64_t)index_max_i + 1)
                                      : (int64_t)ceil(xmin));
  int64_t imax_i = (xmax > hi)
                       ? (int64_t)index_max_i
                       : ((xmax < lo) ? ((int64_t)index_min_i - 1)
                                      : (int64_t)floor(xmax));
  // Re-check near-integer endpoints against exact r^2 <= radius^2 (both
  // outward so exact spherical boundary points are never dropped, and inward
  // so 1-ULP outward rounding never includes points with r^2 > radius^2).
  // Include 1/sqrt(d_quarter) sensitivity term for near-tangent tiny positive
  // discriminants where dx/d(d_quarter) scales as 1 / (2 * a * sqrt_dq).
  const double tol_dq = 1e-12 * (c + r2_max) / sqrt_dq;
  const double tol_min = fmin(0.5, 1e-11 * (fabs(xmin) + 1.0) + tol_dq);
  if (__builtin_expect(imin_i > (int64_t)index_min_i &&
                           (xmin - (double)(imin_i - 1)) <= tol_min,
                       0)) {
    const double t = (double)(imin_i - 1) - gp[0];
    const double r0 = t * dh[0][0] + w0;
    const double r1 = t * dh[0][1] + w1;
    const double r2 = t * dh[0][2] + w2;
    if (r0 * r0 + r1 * r1 + r2 * r2 <= r2_max) {
      imin_i--;
    }
  } else if (__builtin_expect(imin_i <= imax_i &&
                                  fabs((double)imin_i - xmin) <= tol_min,
                              0)) {
    while (imin_i <= imax_i) {
      const double t = (double)imin_i - gp[0];
      const double r0 = t * dh[0][0] + w0;
      const double r1 = t * dh[0][1] + w1;
      const double r2 = t * dh[0][2] + w2;
      if (r0 * r0 + r1 * r1 + r2 * r2 <= r2_max) {
        break;
      }
      imin_i++;
    }
  }
  const double tol_max = fmin(0.5, 1e-11 * (fabs(xmax) + 1.0) + tol_dq);
  if (__builtin_expect(imax_i < (int64_t)index_max_i &&
                           ((double)(imax_i + 1) - xmax) <= tol_max,
                       0)) {
    const double t = (double)(imax_i + 1) - gp[0];
    const double r0 = t * dh[0][0] + w0;
    const double r1 = t * dh[0][1] + w1;
    const double r2 = t * dh[0][2] + w2;
    if (r0 * r0 + r1 * r1 + r2 * r2 <= r2_max) {
      imax_i++;
    }
  } else if (__builtin_expect(imin_i <= imax_i &&
                                  fabs((double)imax_i - xmax) <= tol_max,
                              0)) {
    while (imin_i <= imax_i) {
      const double t = (double)imax_i - gp[0];
      const double r0 = t * dh[0][0] + w0;
      const double r1 = t * dh[0][1] + w1;
      const double r2 = t * dh[0][2] + w2;
      if (r0 * r0 + r1 * r1 + r2 * r2 <= r2_max) {
        break;
      }
      imax_i--;
    }
  }
  if (imin_i > imax_i || imin_i > (int64_t)index_max_i ||
      imax_i < (int64_t)index_min_i) {
    return false;
  }
  *ismin = imin_i;
  *ismax = imax_i;
  return true;
}

/*******************************************************************************
 * \brief Collocates coefficients C_ij onto the grid for general case.
 * \author Ole Schuett
 ******************************************************************************/
static inline void general_cij_to_grid(
    const int lp, const int64_t k, const int kg, const int npts_local[3],
    const int index_min[3], const int index_max[3], const int map_i[],
    const int map_j[], const int sections_i[], const int sections_j[],
    const double dh[3][3], const double gp[3], const double radius,
    const double exp_ij[], const double exp_jk[], const double exp_ki[],
    GRID_CONST_WHEN_COLLOCATE double *cij,
    GRID_CONST_WHEN_INTEGRATE double *grid) {

  for (int64_t j = index_min[1]; j <= index_max[1]; j++) {
    const int64_t rj = j - (int64_t)index_min[1];
    const int jg = map_j[rj];
    if (jg < 0) {
      j += sections_j[rj]; // skip over out-of-bounds indicies
      continue;
    }

    int64_t ismin, ismax;
    if (general_line_bounds(j, k, dh, gp, radius, index_min[0], index_max[0],
                            &ismin, &ismax)) {
      const double dj = (double)j - gp[1];

      double ci[lp + 1];
      memset(ci, 0, sizeof(ci));

      // Generate separate branches for low values of lp.
      if (lp <= GRID_MAX_LP_OPTIMIZED) {
        GRID_PRAGMA_UNROLL(GRID_MAX_LP_OPTIMIZED + 1)
        for (int ilp = 0; ilp <= GRID_MAX_LP_OPTIMIZED; ilp++) {
          if (lp == ilp) {
            general_cij_to_grid_low(ilp, jg, kg, ismin, ismax, npts_local,
                                    index_min, index_max, map_i, sections_i, gp,
                                    k, j, exp_ij, exp_jk, exp_ki, dj, ci, cij,
                                    grid);
          }
        }
      } else {
        general_cij_to_grid_low(lp, jg, kg, ismin, ismax, npts_local, index_min,
                                index_max, map_i, sections_i, gp, k, j, exp_ij,
                                exp_jk, exp_ki, dj, ci, cij, grid);
      }
    }
  }
}

/*******************************************************************************
 * \brief Transforms coefficients C_ijk into C_ij by fixing grid index k.
 * \author Ole Schuett
 ******************************************************************************/
static inline void general_cijk_to_cij(const int lp, const double dk,
                                       GRID_CONST_WHEN_COLLOCATE double *cijk,
                                       GRID_CONST_WHEN_INTEGRATE double *cij) {
  double dkp = 1.0;
  for (int kl = 0; kl <= lp; kl++) {
    for (int jl = 0; jl <= lp - kl; jl++) {
      for (int il = 0; il <= lp - kl - jl; il++) {
        const int cij_index = jl * (lp + 1) + il; // [jl, il]
        const int cijk_index =
            kl * (lp + 1) * (lp + 1) + jl * (lp + 1) + il; // [kl, jl, il]
#if (GRID_DO_COLLOCATE)
        cij[cij_index] += cijk[cijk_index] * dkp; // collocate
#else
        cijk[cijk_index] += cij[cij_index] * dkp; // integrate
#endif
      }
    }
    dkp *= dk;
  }
}

/*******************************************************************************
 * \brief Precompute mapping of grid indices and its homogeneous sections.
 * \author Ole Schuett
 ******************************************************************************/
static inline bool
general_precompute_mapping(const int index_min, const int index_max,
                           const int shift_local, const int npts_global,
                           const int bounds[2], int map[], int sections[]) {

  // All index arithmetic is done in 64 bit to avoid signed integer overflow
  // for extreme values of index_min, index_max, and shift_local.
  const int64_t range = (int64_t)index_max - (int64_t)index_min + 1;
  if (range <= 0) {
    return false; // empty range - map and sections are not touched
  }

  // Precompute mapping from continous grid indices to pbc wraped.
  bool any_inbounds = false;
  for (int64_t k = index_min; k <= index_max; k++) {
    const int kg = modulo_i64(k - (int64_t)shift_local, npts_global);
    if (bounds[0] <= kg && kg <= bounds[1]) {
      map[k - (int64_t)index_min] = kg;
      any_inbounds = true;
    } else {
      map[k - (int64_t)index_min] = INT_MIN; // out of bounds - not mapped
    }
  }

  // Precompute length of sections with homogeneous cube to grid mapping.
  // A section is either a run of consecutive in-bounds grid indices or a run
  // of out-of-bounds indices. The comparison never evaluates INT_MIN - 1.
  sections[range - 1] = 0;
  for (int64_t kg = range - 2; kg >= 0; --kg) {
    const int a = map[kg];
    const int b = map[kg + 1];
    const bool same = (a < 0) ? (b < 0) : (b >= 0 && a == b - 1);
    sections[kg] = same ? sections[kg + 1] + 1 : 0;
  }
  return any_inbounds;
}

/*******************************************************************************
 * \brief Fill one of the 2D tables that speedup 3D Gaussian (Mathieu's trick).
 * \author Ole Schuett
 ******************************************************************************/
static inline void
general_fill_exp_table(const int idir, const int jdir, const int index_min[3],
                       const int index_max[3], const double zetp,
                       const double dh[3][3], const double gp[3],
                       double exp_table[]) {

  const size_t stride_i =
      (size_t)((int64_t)index_max[idir] - (int64_t)index_min[idir] + 1);
  const double h_ii = dh[idir][0] * dh[idir][0] + dh[idir][1] * dh[idir][1] +
                      dh[idir][2] * dh[idir][2];
  const double h_ij = dh[idir][0] * dh[jdir][0] + dh[idir][1] * dh[jdir][1] +
                      dh[idir][2] * dh[jdir][2];

  const double gp_j = gp[jdir];
  const int64_t j_center =
      (gp_j <= (double)index_min[jdir])
          ? (int64_t)index_min[jdir]
          : ((gp_j >= (double)index_max[jdir]) ? (int64_t)index_max[jdir]
                                               : (int64_t)gp_j);
  const double dj_center = (double)j_center - gp_j;

  for (int64_t i = index_min[idir]; i <= index_max[idir]; i++) {
    const size_t ri = (size_t)(i - (int64_t)index_min[idir]);
    const double di = (double)i - gp[idir];
    const double rii = di * di * h_ii;
    const double rij_unit = di * h_ij;
    const double exp_ij_unit = exp(-zetp * 2.0 * rij_unit);

    // compute exponentials symmetrically around cube center
    const double rij_center = dj_center * rij_unit;
    const double exp_ij_center = exp(-zetp * (rii + 2.0 * rij_center));

    // above center
    double exp_ij = exp_ij_center;
    for (int64_t j = j_center; j <= index_max[jdir]; j++) {
      const size_t idx =
          (size_t)(j - (int64_t)index_min[jdir]) * stride_i + ri;
      exp_table[idx] = exp_ij; // exp(-zetp * (di*di*h_ii + 2*di*dj*h_ij));
      exp_ij *= exp_ij_unit;
    }

    // below center
    const double exp_ij_unit_inv = 1.0 / exp_ij_unit;
    exp_ij = exp_ij_center * exp_ij_unit_inv;
    for (int64_t j = j_center - 1; j >= index_min[jdir]; j--) {
      const size_t idx =
          (size_t)(j - (int64_t)index_min[jdir]) * stride_i + ri;
      exp_table[idx] = exp_ij; // exp(-zetp * (di*di*h_ii + 2*di*dj*h_ij));
      exp_ij *= exp_ij_unit_inv;
    }
  }
}

/*******************************************************************************
 * \brief Fill a 1D table exp(-zetp * (i-gp[idir])**2 * |dh[idir,:]|**2).
 *        For diagonal dh it equals the 2D tables of general_fill_exp_table,
 *        whose cross terms vanish.
 ******************************************************************************/
static inline void
general_fill_exp_table_1d(const int idir, const int index_min[3],
                          const int index_max[3], const double zetp,
                          const double dh[3][3], const double gp[3],
                          double exp_table[]) {
  const double h_ii = dh[idir][0] * dh[idir][0] + dh[idir][1] * dh[idir][1] +
                      dh[idir][2] * dh[idir][2];
  const int64_t range = (int64_t)index_max[idir] - (int64_t)index_min[idir] + 1;
  for (int64_t r = 0; r < range; r++) {
    const double di = (double)((int64_t)index_min[idir] + r) - gp[idir];
    const double rii = di * di * h_ii;
    exp_table[r] = exp(-zetp * rii);
  }
}

/*******************************************************************************
 * \brief Collocates coefficient C_000 onto the grid for the general case with
 *        lp == 0 and diagonal dh. The Gaussian then factorizes into 1D tables,
 *        exp(-zetp*r**2) = E_i(i) * E_j(j) * E_k(k), hence the innermost loop
 *        runs contiguously over each section of the grid without gathers.
 *        The cube to grid mapping, its sections, the spherical bounds, and the
 *        handling of touched_z are identical to the general_cijk_to_grid path.
 ******************************************************************************/
static inline void general_c000_to_grid_diag(
    const double zetp, const double dh[3][3], const double gp[3],
    const int npts_local[3], const int index_min[3], const int index_max[3],
    const int map_i[], const int map_j[], const int map_k[],
    const int sections_i[], const int sections_j[], const int sections_k[],
    const double radius, GRID_CONST_WHEN_COLLOCATE double *cijk,
    GRID_CONST_WHEN_INTEGRATE double *grid, uint8_t *touched_z) {

  const size_t range_i =
      (size_t)((int64_t)index_max[0] - (int64_t)index_min[0] + 1);
  const size_t range_j =
      (size_t)((int64_t)index_max[1] - (int64_t)index_min[1] + 1);
  const size_t range_k =
      (size_t)((int64_t)index_max[2] - (int64_t)index_min[2] + 1);
  size_t sum_ij = 0, sum_ranges = 0;
  if (grid_size_add_overflow(range_i, range_j, &sum_ij) ||
      grid_size_add_overflow(sum_ij, range_k, &sum_ranges)) {
    fprintf(stderr, "Error: Cube 1D table size overflow.\n");
    abort();
  }
  double exp_stack[GRID_GENERAL_STACK_1D_SUM];
  double *exp_heap = NULL;
  double *exp_buf = exp_stack;
  if (sum_ranges > GRID_GENERAL_STACK_1D_SUM) {
    size_t bytes = 0;
    if (grid_size_mul_overflow(sum_ranges, sizeof(double), &bytes)) {
      fprintf(stderr, "Error: Cube 1D table byte size overflow.\n");
      abort();
    }
    exp_heap = (double *)malloc(bytes);
    if (exp_heap == NULL) {
      fprintf(stderr, "Error: Out of memory allocating 1D exp tables.\n");
      abort();
    }
    exp_buf = exp_heap;
  }
  double *exp_i = exp_buf;
  double *exp_j = exp_i + range_i;
  double *exp_k = exp_j + range_j;

  general_fill_exp_table_1d(0, index_min, index_max, zetp, dh, gp, exp_i);
  general_fill_exp_table_1d(1, index_min, index_max, zetp, dh, gp, exp_j);
  general_fill_exp_table_1d(2, index_min, index_max, zetp, dh, gp, exp_k);

#if (GRID_DO_COLLOCATE)
  const size_t plane_size = (size_t)npts_local[0] * (size_t)npts_local[1];
#else
  (void)touched_z;
#endif

  for (int64_t k = index_min[2]; k <= index_max[2]; k++) {
    const int64_t rk = k - (int64_t)index_min[2];
    const int kg = map_k[rk];
    if (kg < 0) {
      k += sections_k[rk]; // skip over out-of-bounds indicies
      continue;
    }

#if (GRID_DO_COLLOCATE)
    ensure_z_plane_zeroed(grid, plane_size, touched_z, kg);
    const double cij = cijk[0] * exp_k[rk];
#else
    double cij = 0.0;
#endif

    for (int64_t j = index_min[1]; j <= index_max[1]; j++) {
      const int64_t rj = j - (int64_t)index_min[1];
      const int jg = map_j[rj];
      if (jg < 0) {
        j += sections_j[rj]; // skip over out-of-bounds indicies
        continue;
      }

      int64_t ismin, ismax;
      if (!general_line_bounds(j, k, dh, gp, radius, index_min[0], index_max[0],
                               &ismin, &ismax)) {
        continue;
      }

      const size_t base = ((size_t)kg * (size_t)npts_local[1] + (size_t)jg) *
                          (size_t)npts_local[0];
#if (GRID_DO_COLLOCATE)
      const double ci = cij * exp_j[rj];
#else
      double ci = 0.0;
#endif

      // Loop over sections with homogeneous cube to grid mapping, as in
      // general_ci_to_grid.
      for (int64_t istart = ismin; istart <= ismax; istart++) {
        const int64_t ri0 = istart - (int64_t)index_min[0];
        const int64_t istop_cand = istart + (int64_t)sections_i[ri0];
        const int64_t istop = (ismax < istop_cand) ? ismax : istop_cand;
        const int ig = map_i[ri0];
        if (ig < 0) {
          istart = istop; // skip over out-of-bounds indicies
          continue;
        }

        const int n = (int)(istop - istart + 1);
        const double *exp_line = &exp_i[ri0];
#if (GRID_DO_COLLOCATE)
        double *grid_line = &grid[base + (size_t)ig];
        GRID_PRAGMA_SIMD_LOOP
        for (int m = 0; m < n; m++) {
          grid_line[m] += ci * exp_line[m];
        }
#else
        // Independent partial sums allow for vectorization of the reduction
        // without reordering of floating-point operations by the compiler.
        const double *grid_line = &grid[base + (size_t)ig];
        double part[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        int m = 0;
        for (; m <= n - 8; m += 8) {
          for (int l = 0; l < 8; l++) {
            part[l] += grid_line[m + l] * exp_line[m + l];
          }
        }
        double sum = 0.0;
        for (; m < n; m++) {
          sum += grid_line[m] * exp_line[m];
        }
        sum += ((part[0] + part[4]) + (part[1] + part[5])) +
               ((part[2] + part[6]) + (part[3] + part[7]));
        ci += sum;
#endif
        istart = istop;
      }

#if (!GRID_DO_COLLOCATE)
      cij += ci * exp_j[rj];
#endif
    }

#if (!GRID_DO_COLLOCATE)
    cijk[0] += cij * exp_k[rk];
#endif
  }

  if (exp_heap != NULL) {
    free(exp_heap);
  }
}

/*******************************************************************************
 * \brief Non-diagonal / lp > 0 path of general_cijk_to_grid using 2D exp
 *        tables. Kept out of general_cijk_to_grid's frame so the lp == 0
 *        diagonal fast path avoids reserving the 2D stack buffer.
 ******************************************************************************/
static void general_cijk_to_grid_2d(
    const int lp, const double zetp, const double dh[3][3], const double gp[3],
    const int npts_local[3], const int index_min[3], const int index_max[3],
    const size_t range_i, const size_t range_j, const size_t range_k,
    const int map_i[], const int map_j[], const int map_k[],
    const int sections_i[], const int sections_j[], const int sections_k[],
    const double radius, GRID_CONST_WHEN_COLLOCATE double *cijk,
    GRID_CONST_WHEN_INTEGRATE double *grid, uint8_t *touched_z,
    int *map_heap) {
  size_t sz_ij = 0, sz_jk = 0, sz_ki = 0, sz_tmp = 0, sz_total = 0;
  if (grid_size_mul_overflow(range_i, range_j, &sz_ij) ||
      grid_size_mul_overflow(range_j, range_k, &sz_jk) ||
      grid_size_mul_overflow(range_k, range_i, &sz_ki) ||
      grid_size_add_overflow(sz_ij, sz_jk, &sz_tmp) ||
      grid_size_add_overflow(sz_tmp, sz_ki, &sz_total)) {
    if (map_heap != NULL) {
      free(map_heap);
    }
    fprintf(stderr, "Error: Cube 2D exp table size overflow.\n");
    abort();
  }
  double exp_2d_stack[GRID_GENERAL_STACK_2D_TOTAL];
  double *exp_2d_heap = NULL;
  double *exp_2d_buf = exp_2d_stack;
  if (sz_total > GRID_GENERAL_STACK_2D_TOTAL) {
    size_t bytes = 0;
    if (grid_size_mul_overflow(sz_total, sizeof(double), &bytes)) {
      if (map_heap != NULL) {
        free(map_heap);
      }
      fprintf(stderr, "Error: Cube 2D exp table byte size overflow.\n");
      abort();
    }
    exp_2d_heap = (double *)malloc(bytes);
    if (exp_2d_heap == NULL) {
      if (map_heap != NULL) {
        free(map_heap);
      }
      fprintf(stderr, "Error: Out of memory allocating 2D exp tables.\n");
      abort();
    }
    exp_2d_buf = exp_2d_heap;
  }
  double *exp_ij = exp_2d_buf;
  double *exp_jk = exp_ij + sz_ij;
  double *exp_ki = exp_jk + sz_jk;

  general_fill_exp_table(0, 1, index_min, index_max, zetp, dh, gp, exp_ij);
  general_fill_exp_table(1, 2, index_min, index_max, zetp, dh, gp, exp_jk);
  general_fill_exp_table(2, 0, index_min, index_max, zetp, dh, gp, exp_ki);

  const int cij_size = (lp + 1) * (lp + 1);
  double cij[cij_size];
#if (GRID_DO_COLLOCATE)
  const size_t plane_size = (size_t)npts_local[0] * (size_t)npts_local[1];
#else
  (void)touched_z;
#endif
  for (int64_t k = index_min[2]; k <= index_max[2]; k++) {
    const int64_t rk = k - (int64_t)index_min[2];
    const int kg = map_k[rk];
    if (kg < 0) {
      k += sections_k[rk]; // skip over out-of-bounds indicies
      continue;
    }

    memset(cij, 0, cij_size * sizeof(double));

#if (GRID_DO_COLLOCATE)
    general_cijk_to_cij(lp, (double)k - gp[2], cijk, cij);
    ensure_z_plane_zeroed(grid, plane_size, touched_z, kg);
    general_cij_to_grid(lp, k, kg, npts_local, index_min, index_max, map_i,
                        map_j, sections_i, sections_j, dh, gp, radius, exp_ij,
                        exp_jk, exp_ki, cij, grid);
#else
    general_cij_to_grid(lp, k, kg, npts_local, index_min, index_max, map_i,
                        map_j, sections_i, sections_j, dh, gp, radius, exp_ij,
                        exp_jk, exp_ki, cij, grid);
    general_cijk_to_cij(lp, (double)k - gp[2], cijk, cij);
#endif
  }

  if (exp_2d_heap != NULL) {
    free(exp_2d_heap);
  }
}

/*******************************************************************************
 * \brief Collocates coefficients C_ijk onto the grid for general case.
 * \author Ole Schuett
 ******************************************************************************/
static inline void
general_cijk_to_grid(const int border_mask, const int lp, const double zetp,
                     const double dh[3][3], const double dh_inv[3][3],
                     const double rp[3], const int npts_global[3],
                     const int npts_local[3], const int shift_local[3],
                     const int border_width[3], const double radius,
                     GRID_CONST_WHEN_COLLOCATE double *cijk,
                     GRID_CONST_WHEN_INTEGRATE double *grid,
                     uint8_t *touched_z) {

  // Default for border_mask == 0.
  int bounds_i[2] = {0, npts_local[0] - 1};
  int bounds_j[2] = {0, npts_local[1] - 1};
  int bounds_k[2] = {0, npts_local[2] - 1};

  // See also rs_find_node() in task_list_methods.F.
  // If the bit is set then we need to exclude the border in that direction.
  if (border_mask & (1 << 0))
    bounds_i[0] += border_width[0];
  if (border_mask & (1 << 1))
    bounds_i[1] -= border_width[0];
  if (border_mask & (1 << 2))
    bounds_j[0] += border_width[1];
  if (border_mask & (1 << 3))
    bounds_j[1] -= border_width[1];
  if (border_mask & (1 << 4))
    bounds_k[0] += border_width[2];
  if (border_mask & (1 << 5))
    bounds_k[1] -= border_width[2];

  // center in grid coords
  // gp = MATMUL(dh_inv, rp)
  double gp[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      gp[i] += dh_inv[j][i] * rp[j];
    }
  }

  // Get the min max indices that contain at least the cube that contains a
  // sphere around rp of radius radius if the cell is very non-orthogonal this
  // implies that many useless points are included this estimate can be improved
  // (i.e. not box but sphere should be used)
  double min_d[3] = {HUGE_VAL, HUGE_VAL, HUGE_VAL};
  double max_d[3] = {-HUGE_VAL, -HUGE_VAL, -HUGE_VAL};
  for (int i = -1; i <= 1; i++) {
    for (int j = -1; j <= 1; j++) {
      for (int k = -1; k <= 1; k++) {
        const double x = rp[0] + i * radius;
        const double y = rp[1] + j * radius;
        const double z = rp[2] + k * radius;
        for (int idir = 0; idir < 3; idir++) {
          const double resc =
              dh_inv[0][idir] * x + dh_inv[1][idir] * y + dh_inv[2][idir] * z;
          if (!isfinite(resc)) {
            fprintf(stderr,
                    "Error: Non-finite grid coordinate in general_cijk_to_grid.\n");
            abort();
          }
          const double fl = floor(resc);
          const double cl = ceil(resc);
          if (fl < min_d[idir]) {
            min_d[idir] = fl;
          }
          if (cl > max_d[idir]) {
            max_d[idir] = cl;
          }
        }
      }
    }
  }

  // Validate bounds against int representability before casting, then check
  // each axis range in 64 bit (sections[] stores int lengths <= range - 1).
  int index_min[3], index_max[3];
  size_t ranges[3];
  for (int idir = 0; idir < 3; idir++) {
    if (min_d[idir] < (double)INT_MIN || min_d[idir] > (double)INT_MAX ||
        max_d[idir] < (double)INT_MIN || max_d[idir] > (double)INT_MAX) {
      fprintf(stderr,
              "Error: Cube index bounds [%g, %g] exceed int range.\n",
              min_d[idir], max_d[idir]);
      abort();
    }
    index_min[idir] = (int)min_d[idir];
    index_max[idir] = (int)max_d[idir];
    const int64_t range =
        (int64_t)index_max[idir] - (int64_t)index_min[idir] + 1;
    if (range <= 0) {
      return; // empty cube - nothing to do
    }
    if (range > INT_MAX) {
      fprintf(stderr, "Error: Cube range %lld exceeds INT_MAX.\n",
              (long long)range);
      abort();
    }
    ranges[idir] = (size_t)range;
  }

  const size_t range_i = ranges[0];
  const size_t range_j = ranges[1];
  const size_t range_k = ranges[2];
  size_t sum_ij = 0, sum_ranges = 0;
  if (grid_size_add_overflow(range_i, range_j, &sum_ij) ||
      grid_size_add_overflow(sum_ij, range_k, &sum_ranges)) {
    fprintf(stderr, "Error: Cube mapping size overflow.\n");
    abort();
  }

  // Precompute mappings (stack fast path, heap fallback for large cubes).
  int map_stack[2 * GRID_GENERAL_STACK_1D_SUM];
  int *map_heap = NULL;
  int *map_buf = map_stack;
  if (sum_ranges > GRID_GENERAL_STACK_1D_SUM) {
    size_t total_ints = 0, bytes = 0;
    if (grid_size_mul_overflow(sum_ranges, 2, &total_ints) ||
        grid_size_mul_overflow(total_ints, sizeof(int), &bytes)) {
      fprintf(stderr, "Error: Cube mapping allocation size overflow.\n");
      abort();
    }
    map_heap = (int *)malloc(bytes);
    if (map_heap == NULL) {
      fprintf(stderr, "Error: Out of memory allocating cube mapping tables.\n");
      abort();
    }
    map_buf = map_heap;
  }
  int *map_i = map_buf;
  int *sections_i = map_i + range_i;
  int *map_j = sections_i + range_i;
  int *sections_j = map_j + range_j;
  int *map_k = sections_j + range_j;
  int *sections_k = map_k + range_k;

  const bool inbounds_i =
      general_precompute_mapping(index_min[0], index_max[0], shift_local[0],
                                 npts_global[0], bounds_i, map_i, sections_i);
  const bool inbounds_j =
      general_precompute_mapping(index_min[1], index_max[1], shift_local[1],
                                 npts_global[1], bounds_j, map_j, sections_j);
  const bool inbounds_k =
      general_precompute_mapping(index_min[2], index_max[2], shift_local[2],
                                 npts_global[2], bounds_k, map_k, sections_k);

  // Nothing to do if the cube misses the local bounds along any axis. This
  // leaves touched_z unchanged, as no Z-plane would receive a contribution.
  if (!inbounds_i || !inbounds_j || !inbounds_k) {
    if (map_heap != NULL) {
      free(map_heap);
    }
    return;
  }

  // Separable kernel for lp == 0 and diagonal dh. Calls which require
  // derivatives, e.g. forces, virials, or tau, have lp > 0 and are excluded.
  if (lp == 0 && dh[0][1] == 0.0 && dh[0][2] == 0.0 && dh[1][0] == 0.0 &&
      dh[1][2] == 0.0 && dh[2][0] == 0.0 && dh[2][1] == 0.0) {
    general_c000_to_grid_diag(zetp, dh, gp, npts_local, index_min, index_max,
                              map_i, map_j, map_k, sections_i, sections_j,
                              sections_k, radius, cijk, grid, touched_z);
    if (map_heap != NULL) {
      free(map_heap);
    }
    return;
  }

  general_cijk_to_grid_2d(lp, zetp, dh, gp, npts_local, index_min, index_max,
                          range_i, range_j, range_k, map_i, map_j, map_k,
                          sections_i, sections_j, sections_k, radius, cijk,
                          grid, touched_z, map_heap);

  if (map_heap != NULL) {
    free(map_heap);
  }
}

/*******************************************************************************
 * \brief Transforms coefficients C_xyz into C_ijk.
 * \author Ole Schuett
 ******************************************************************************/
static inline void
general_cxyz_to_cijk(const int lp, const double dh[3][3],
                     GRID_CONST_WHEN_COLLOCATE double *cxyz,
                     GRID_CONST_WHEN_INTEGRATE double *cijk) {

  // transform P_{lxp,lyp,lzp} into a P_{lip,ljp,lkp} such that
  // sum_{lxp,lyp,lzp} P_{lxp,lyp,lzp} (x-x_p)**lxp (y-y_p)**lyp (z-z_p)**lzp =
  // sum_{lip,ljp,lkp} P_{lip,ljp,lkp} (i-i_p)**lip (j-j_p)**ljp (k-k_p)**lkp

  // transform using multinomials
  double hmatgridp[lp + 1][3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      hmatgridp[0][j][i] = 1.0;
      for (int k = 1; k <= lp; k++) {
        hmatgridp[k][j][i] = hmatgridp[k - 1][j][i] * dh[j][i];
      }
    }
  }

  const int lpx = lp;
  for (int klx = 0; klx <= lpx; klx++) {
    for (int jlx = 0; jlx <= lpx - klx; jlx++) {
      for (int ilx = 0; ilx <= lpx - klx - jlx; ilx++) {
        const int lx = ilx + jlx + klx;
        const int lpy = lp - lx;
        for (int kly = 0; kly <= lpy; kly++) {
          for (int jly = 0; jly <= lpy - kly; jly++) {
            for (int ily = 0; ily <= lpy - kly - jly; ily++) {
              const int ly = ily + jly + kly;
              const int lpz = lp - lx - ly;
              for (int klz = 0; klz <= lpz; klz++) {
                for (int jlz = 0; jlz <= lpz - klz; jlz++) {
                  for (int ilz = 0; ilz <= lpz - klz - jlz; ilz++) {
                    const int lz = ilz + jlz + klz;
                    const int il = ilx + ily + ilz;
                    const int jl = jlx + jly + jlz;
                    const int kl = klx + kly + klz;
                    const int lp1 = lp + 1;
                    const int cijk_index =
                        kl * lp1 * lp1 + jl * lp1 + il; // [kl,jl,il]
                    const int cxyz_index =
                        lz * lp1 * lp1 + ly * lp1 + lx; // [lz,ly,lx]
                    const double p =
                        hmatgridp[ilx][0][0] * hmatgridp[jlx][1][0] *
                        hmatgridp[klx][2][0] * hmatgridp[ily][0][1] *
                        hmatgridp[jly][1][1] * hmatgridp[kly][2][1] *
                        hmatgridp[ilz][0][2] * hmatgridp[jlz][1][2] *
                        hmatgridp[klz][2][2] * fac(lx) * fac(ly) * fac(lz) /
                        (fac(ilx) * fac(ily) * fac(ilz) * fac(jlx) * fac(jly) *
                         fac(jlz) * fac(klx) * fac(kly) * fac(klz));
#if (GRID_DO_COLLOCATE)
                    cijk[cijk_index] += cxyz[cxyz_index] * p; // collocate
#else
                    cxyz[cxyz_index] += cijk[cijk_index] * p; // integrate
#endif
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

/*******************************************************************************
 * \brief Collocates coefficients C_xyz onto the grid for general case.
 * \author Ole Schuett
 ******************************************************************************/
static inline void
general_cxyz_to_grid(const int border_mask, const int lp, const double zetp,
                     const double dh[3][3], const double dh_inv[3][3],
                     const double rp[3], const int npts_global[3],
                     const int npts_local[3], const int shift_local[3],
                     const int border_width[3], const double radius,
                     GRID_CONST_WHEN_COLLOCATE double *cxyz,
                     GRID_CONST_WHEN_INTEGRATE double *grid,
                     uint8_t *touched_z) {

  const size_t cijk_size = (lp + 1) * (lp + 1) * (lp + 1);
  double cijk[cijk_size];
  memset(cijk, 0, cijk_size * sizeof(double));

#if (GRID_DO_COLLOCATE)
  // collocate
  general_cxyz_to_cijk(lp, dh, cxyz, cijk);
  general_cijk_to_grid(border_mask, lp, zetp, dh, dh_inv, rp, npts_global,
                       npts_local, shift_local, border_width, radius, cijk,
                       grid, touched_z);
#else
  // integrate
  general_cijk_to_grid(border_mask, lp, zetp, dh, dh_inv, rp, npts_global,
                       npts_local, shift_local, border_width, radius, cijk,
                       grid, touched_z);
  general_cxyz_to_cijk(lp, dh, cxyz, cijk);
#endif
}

/*******************************************************************************
 * \brief Collocates coefficients C_xyz onto the grid.
 * \author Ole Schuett
 ******************************************************************************/
static inline void
cxyz_to_grid(const bool orthorhombic, const int border_mask, const int lp,
             const double zetp, const double dh[3][3],
             const double dh_inv[3][3], const double rp[3],
             const int npts_global[3], const int npts_local[3],
             const int shift_local[3], const int border_width[3],
             const double radius, GRID_CONST_WHEN_COLLOCATE double *cxyz,
             GRID_CONST_WHEN_INTEGRATE double *grid, uint8_t *touched_z) {

  enum grid_library_kernel k;
  if (orthorhombic && border_mask == 0) {
    k = (GRID_DO_COLLOCATE) ? GRID_COLLOCATE_ORTHO : GRID_INTEGRATE_ORTHO;
    ortho_cxyz_to_grid(lp, zetp, dh, dh_inv, rp, npts_global, npts_local,
                       shift_local, radius, cxyz, grid, touched_z);
  } else {
    k = (GRID_DO_COLLOCATE) ? GRID_COLLOCATE_GENERAL : GRID_INTEGRATE_GENERAL;
    general_cxyz_to_grid(border_mask, lp, zetp, dh, dh_inv, rp, npts_global,
                         npts_local, shift_local, border_width, radius, cxyz,
                         grid, touched_z);
  }
  grid_library_counter_add(lp, GRID_BACKEND_CPU, k, 1);
}

/*******************************************************************************
 * \brief Transforms coefficients C_ab into C_xyz.
 * \author Ole Schuett
 ******************************************************************************/
static inline void cab_to_cxyz(const int la_max, const int la_min,
                               const int lb_max, const int lb_min,
                               const double prefactor, const double ra[3],
                               const double rb[3], const double rp[3],
                               GRID_CONST_WHEN_COLLOCATE double *cab,
                               GRID_CONST_WHEN_INTEGRATE double *cxyz) {

#if defined(__MLIR_PILOT)
#if (GRID_DO_COLLOCATE)
  if (cp2k_mlir_grid_cab_to_cxyz(la_max, la_min, lb_max, lb_min, prefactor, ra,
                                 rb, rp, cab, cxyz)) {
    return;
  }
#else
  if (cp2k_mlir_grid_cxyz_to_cab(la_max, la_min, lb_max, lb_min, prefactor, ra,
                                 rb, rp, cab, cxyz)) {
    return;
  }
#endif
#endif

  // Computes the polynomial expansion coefficients:
  //     (x-a)**lxa (x-b)**lxb -> sum_{ls} alpha(ls,lxa,lxb,1)*(x-p)**ls
  const int lp = la_max + lb_max;
  double alpha[3][lb_max + 1][la_max + 1][lp + 1];
  memset(alpha, 0, 3 * (lb_max + 1) * (la_max + 1) * (lp + 1) * sizeof(double));

  for (int i = 0; i < 3; i++) {
    const double drpa = rp[i] - ra[i];
    const double drpb = rp[i] - rb[i];
    for (int lxa = 0; lxa <= la_max; lxa++) {
      for (int lxb = 0; lxb <= lb_max; lxb++) {
        double binomial_k_lxa = 1.0;
        double a = 1.0;
        for (int k = 0; k <= lxa; k++) {
          double binomial_l_lxb = 1.0;
          double b = 1.0;
          for (int l = 0; l <= lxb; l++) {
            alpha[i][lxb][lxa][lxa - l + lxb - k] +=
                binomial_k_lxa * binomial_l_lxb * a * b;
            binomial_l_lxb *= ((double)(lxb - l)) / ((double)(l + 1));
            b *= drpb;
          }
          binomial_k_lxa *= ((double)(lxa - k)) / ((double)(k + 1));
          a *= drpa;
        }
      }
    }
  }

  //   *** initialise the coefficient matrix, we transform the sum
  //
  // sum_{lxa,lya,lza,lxb,lyb,lzb} P_{lxa,lya,lza,lxb,lyb,lzb} *
  //         (x-a_x)**lxa (y-a_y)**lya (z-a_z)**lza (x-b_x)**lxb (y-a_y)**lya
  //         (z-a_z)**lza
  //
  // into
  //
  // sum_{lxp,lyp,lzp} P_{lxp,lyp,lzp} (x-p_x)**lxp (y-p_y)**lyp (z-p_z)**lzp
  //
  // where p is center of the product gaussian, and lp = la_max + lb_max
  // (current implementation is l**7)
  //

  for (int lzb = 0; lzb <= lb_max; lzb++) {
    for (int lza = 0; lza <= la_max; lza++) {
      for (int lyb = 0; lyb <= lb_max - lzb; lyb++) {
        for (int lya = 0; lya <= la_max - lza; lya++) {
          const int lxb_min = imax(lb_min - lzb - lyb, 0);
          const int lxa_min = imax(la_min - lza - lya, 0);
          for (int lxb = lxb_min; lxb <= lb_max - lzb - lyb; lxb++) {
            for (int lxa = lxa_min; lxa <= la_max - lza - lya; lxa++) {
              const int ico = coset(lxa, lya, lza);
              const int jco = coset(lxb, lyb, lzb);
              const int cab_index = jco * ncoset(la_max) + ico; // [jco, ico]
              // alpha[i][lb][la][l] is zero for l > la + lb, so those terms
              // only add +-0 to sums that start at +0 and are skipped.
              for (int lzp = 0; lzp <= lza + lzb; lzp++) {
                for (int lyp = 0; lyp <= lya + lyb; lyp++) {
                  for (int lxp = 0; lxp <= lxa + lxb; lxp++) {
                    const double p = alpha[0][lxb][lxa][lxp] *
                                     alpha[1][lyb][lya][lyp] *
                                     alpha[2][lzb][lza][lzp] * prefactor;
                    const int lp1 = lp + 1;
                    const int cxyz_index =
                        lzp * lp1 * lp1 + lyp * lp1 + lxp; // [lzp, lyp, lxp]
#if (GRID_DO_COLLOCATE)
                    cxyz[cxyz_index] += cab[cab_index] * p; // collocate
#else
                    cab[cab_index] += cxyz[cxyz_index] * p; // integrate
#endif
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

/*******************************************************************************
 * \brief Collocates coefficients C_ab onto the grid.
 * \author Ole Schuett
 ******************************************************************************/
static inline void
cab_to_grid(const bool orthorhombic, const int border_mask, const int la_max,
            const int la_min, const int lb_max, const int lb_min,
            const double zeta, const double zetb, const double rscale,
            const double dh[3][3], const double dh_inv[3][3],
            const double ra[3], const double rab[3], const int npts_global[3],
            const int npts_local[3], const int shift_local[3],
            const int border_width[3], const double radius,
            GRID_CONST_WHEN_COLLOCATE double *cab,
            GRID_CONST_WHEN_INTEGRATE double *grid, uint8_t *touched_z) {

  // Check if radius is too small to be mapped onto grid of given resolution.
  double dh_max = 0.0;
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      dh_max = fmax(dh_max, fabs(dh[i][j]));
    }
  }
  if (2.0 * radius < dh_max) {
    return;
  }

  const double zetp = zeta + zetb;
  const double f = zetb / zetp;
  const double rab2 = rab[0] * rab[0] + rab[1] * rab[1] + rab[2] * rab[2];
  const double prefactor = rscale * exp(-zeta * f * rab2);
  double rp[3], rb[3];
  for (int i = 0; i < 3; i++) {
    rp[i] = ra[i] + f * rab[i];
    rb[i] = ra[i] + rab[i];
  }

  const int lp = la_max + lb_max;
  const size_t cxyz_size = (lp + 1) * (lp + 1) * (lp + 1);
  double cxyz[cxyz_size];
  memset(cxyz, 0, cxyz_size * sizeof(double));

#if (GRID_DO_COLLOCATE)
  // collocate
  cab_to_cxyz(la_max, la_min, lb_max, lb_min, prefactor, ra, rb, rp, cab, cxyz);
  cxyz_to_grid(orthorhombic, border_mask, lp, zetp, dh, dh_inv, rp, npts_global,
               npts_local, shift_local, border_width, radius, cxyz, grid,
               touched_z);
#else
  // integrate
  cxyz_to_grid(orthorhombic, border_mask, lp, zetp, dh, dh_inv, rp, npts_global,
               npts_local, shift_local, border_width, radius, cxyz, grid,
               touched_z);
  cab_to_cxyz(la_max, la_min, lb_max, lb_min, prefactor, ra, rb, rp, cab, cxyz);
#endif
}

// EOF
