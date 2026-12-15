/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Target-Agnostic PW Operations & AOT MLIR Kernel Wrappers (No FFTW3 Dep)   */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_PW_OPS_HPP
#define CP2K_PW_OPS_HPP

#include <cstdint>

#if defined(__has_include)
#if __has_include("cp2k_mlir_kernels_abi.h")
#include "cp2k_mlir_kernels_abi.h"
#define CP2K_PW_HAVE_ABI_H 1
#endif
#endif

#ifndef CP2K_PW_HAVE_ABI_H
/* External AOT MLIR Schedule Library kernels (pw_kernels + linalg_kernels; zero OT dependency) */
extern "C" {
void pw_ray_ig_vec_over_tile64(const double *, const double *, double, double *);
void pw_ray_ig_vec_accum_tile64(const double *, const double *, double, double *);
void pw_ray_ig_const_over_tile64(const double *, double, double *);
void pw_ray_ig_const_accum_tile64(const double *, double, double *);
void pw_scale_complex_tile64(const double *, double, double *);
void pw_halo_add_tile64(const double *, double *);
void pw_r2c_tile64(const double *, double *);
void pw_c2r_tile64(const double *, double *);
void pw_pack_pair_tile64(const double *, const double *, double, double, double *);
void pw_pack_pair_scaled_tile64(const double *, const double *, const double *,
                                const double *, double, double, double *);
void pw_unpack_pair_over_tile64(const double *, double *, double *);
void pw_unpack_pair_accum_tile64(const double *, double *, double *);
void linalg_axpby_tile64(const double *x, double alpha, double beta, double *y);
void linalg_scale_tile64(const double *x, double alpha, double *y);
}
#endif

namespace cp2k::pw {

constexpr int64_t kPwTile = 64;

/* Inline MLIR tile64 helpers shared between pw_ops.cpp and pw_fft_exec.cpp */
inline void call_mlir_ig_vec(int64_t n, const double *g_vec, const double *z_in,
                             double alpha, double *z_out, int32_t accum) noexcept {
  int64_t i = 0;
  if (accum) {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_ray_ig_vec_accum_tile64(g_vec + i, z_in + 2LL * i, alpha, z_out + 2LL * i);
    for (; i < n; ++i) {
      const double g = g_vec[i] * alpha;
      z_out[2LL * i + 0] += -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] += g * z_in[2LL * i + 0];
    }
  } else {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_ray_ig_vec_over_tile64(g_vec + i, z_in + 2LL * i, alpha, z_out + 2LL * i);
    for (; i < n; ++i) {
      const double g = g_vec[i] * alpha;
      z_out[2LL * i + 0] = -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] = g * z_in[2LL * i + 0];
    }
  }
}

inline void call_mlir_ig_const(int32_t n, const double *z_in, double g_val,
                               double *z_out, int32_t accum) noexcept {
  int32_t i = 0;
  if (accum) {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_ray_ig_const_accum_tile64(z_in + 2LL * i, g_val, z_out + 2LL * i);
    for (; i < n; ++i) {
      z_out[2LL * i + 0] += -g_val * z_in[2LL * i + 1];
      z_out[2LL * i + 1] += g_val * z_in[2LL * i + 0];
    }
  } else {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_ray_ig_const_over_tile64(z_in + 2LL * i, g_val, z_out + 2LL * i);
    for (; i < n; ++i) {
      z_out[2LL * i + 0] = -g_val * z_in[2LL * i + 1];
      z_out[2LL * i + 1] = g_val * z_in[2LL * i + 0];
    }
  }
}

inline void call_mlir_scale_complex(int32_t n, const double *z_in, double scale,
                                    double *z_out) noexcept {
  int32_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile)
    pw_scale_complex_tile64(z_in + 2LL * i, scale, z_out + 2LL * i);
  for (; i < n; ++i) {
    z_out[2LL * i + 0] = scale * z_in[2LL * i + 0];
    z_out[2LL * i + 1] = scale * z_in[2LL * i + 1];
  }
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

/* Real/complex pack-unpack & AXPY kernels */
void pw_r2c(int64_t n, const double *src, double *dst_ri);
void pw_c2r(int64_t n, const double *src_ri, double *dst);
void pw_pack_pair(int64_t n, const double *a, const double *b, double sa,
                  double sb, double *dst_ri);
void pw_pack_pair_scaled(int64_t n, const double *a, const double *b,
                         const double *scale_a, const double *scale_b,
                         double sa, double sb, double *dst_ri);
void pw_unpack_pair(int64_t n, const double *src_ri, double *a, double *b,
                    int32_t add_mode);
void pw_ig_mul_ortho_local(int64_t ng, const double *g_nyq,
                           const double *z_in_ri, double *z_out_ri,
                           int32_t accum);
void pw_axpy_f64(int64_t n, double alpha, double beta, const double *x,
                 double *y);
void pw_axpy_c1d_gidx(int64_t ng, double alpha, int32_t mode,
                      const int32_t *gidx, const double *src, double *dst);

} // namespace cp2k::pw

#endif /* CP2K_PW_OPS_HPP */
