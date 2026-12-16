/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Target-Agnostic PW Operations & Portable Elementwise Kernels (No FFTW3)  */
/*----------------------------------------------------------------------------*/
#ifndef PW_OPS_HPP
#define PW_OPS_HPP

#include <cmath>
#include <cstdint>

namespace cp2k::pw {

/*----------------------------------------------------------------------------*/
/* Portable FP64 elementwise kernels (auto-vectorized C++, no MLIR payload).  */
/* Complex arrays are interleaved (re, im) doubles; all pointers are          */
/* restrict-qualified, so in/out must not overlap unless stated otherwise.   */
/*----------------------------------------------------------------------------*/

/* z_out[i] (=|+=) i*g_i*z_in[i] with g_i = g[GStride*i]*alpha.
 * GStride: 1 = contiguous G, 3 = one Cartesian column of a (3, ng) G array,
 * 0 = constant G (g points at one value). accum uses FMA. */
template <int GStride>
inline void ig_mul(int64_t n, const double *__restrict__ g, double alpha,
                   const double *__restrict__ z_in, double *__restrict__ z_out,
                   int32_t accum) noexcept {
  if (accum) {
    for (int64_t i = 0; i < n; ++i) {
      const double gi = g[GStride * i] * alpha;
      const double zr = z_in[2 * i], zi = z_in[2 * i + 1];
      z_out[2 * i] = std::fma(-gi, zi, z_out[2 * i]);
      z_out[2 * i + 1] = std::fma(gi, zr, z_out[2 * i + 1]);
    }
  } else {
    for (int64_t i = 0; i < n; ++i) {
      const double gi = g[GStride * i] * alpha;
      const double zr = z_in[2 * i], zi = z_in[2 * i + 1];
      z_out[2 * i] = -(gi * zi);
      z_out[2 * i + 1] = gi * zr;
    }
  }
}

/* y[i] = alpha * x[i] (x == y allowed: pure elementwise, no restrict). */
inline void scale_dp(int64_t n, const double *x, double alpha,
                     double *y) noexcept {
  for (int64_t i = 0; i < n; ++i)
    y[i] = alpha * x[i];
}

/* G-space derivatives */
void derive_gvec(int64_t ng, const double *g_vec, const double *z_in,
                 double *z_out, double alpha, int32_t accum);
void derive_strided(int64_t ng, int32_t dir0, const double *g3,
                    const double *z_in, double *z_out, double alpha,
                    int32_t accum);

/* RS <-> PW 3D box & halo kernels */
void pack_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s, int32_t x0,
                    int32_t y0, int32_t z0, int32_t bx, int32_t by, int32_t bz,
                    double *dst);
void unpack_3d_box_dp(const double *src, double *dst, int32_t nx_d,
                      int32_t ny_d, int32_t x0, int32_t y0, int32_t z0,
                      int32_t bx, int32_t by, int32_t bz);
void unpack_add_3d_box_dp(const double *src, double *dst, int32_t nx_d,
                          int32_t ny_d, int32_t x0, int32_t y0, int32_t z0,
                          int32_t bx, int32_t by, int32_t bz);
void copy_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s, int32_t sx0,
                    int32_t sy0, int32_t sz0, double *dst, int32_t nx_d,
                    int32_t ny_d, int32_t dx0, int32_t dy0, int32_t dz0,
                    int32_t bx, int32_t by, int32_t bz);

/* AXPY kernels */
void pw_axpy_f64(int64_t n, double alpha, double beta, const double *x,
                 double *y);
void pw_axpy_c1d_gidx(int64_t ng, double alpha, int32_t mode,
                      const int32_t *gidx, const double *src, double *dst);

} // namespace cp2k::pw

#endif /* PW_OPS_HPP */
