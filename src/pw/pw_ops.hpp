/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Target-Agnostic PW Operations & AOT MLIR Kernel Wrappers (No FFTW3 Dep)   */
/*----------------------------------------------------------------------------*/
#ifndef PW_OPS_HPP
#define PW_OPS_HPP

#include <cstdint>

#include "cp2k_mlir_kernels_abi.h"

namespace cp2k::pw {

/* Inline dynamic-length MLIR helpers shared between pw_ops.cpp and pw_fft_exec.cpp */
inline void call_mlir_ig_vec(int64_t n, const double *g_vec, const double *z_in,
                             double alpha, double *z_out,
                             int32_t accum) noexcept {
  if (n > 0)
    pw_ray_ig_vec(n, g_vec, z_in, alpha, z_out, accum);
}

inline void call_mlir_ig_const(int32_t n, const double *z_in, double g_val,
                               double *z_out, int32_t accum) noexcept {
  if (n > 0)
    pw_ray_ig_const(n, z_in, g_val, z_out, accum);
}

inline void call_mlir_scale_complex(int32_t n, const double *z_in, double scale,
                                    double *z_out) noexcept {
  if (n > 0)
    linalg_scale(2LL * n, z_in, scale, z_out);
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
