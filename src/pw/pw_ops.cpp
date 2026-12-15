/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Target-Agnostic PW Operations: G-Derivatives, RS<->PW Box/Halo, Pack/AXPY */
/*----------------------------------------------------------------------------*/
#include "pw_ops.hpp"
#include "../common/cp2k_hpc_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cp2k::pw {

namespace {

inline void add_vec_dp(const double *src, double *dst, int64_t n) noexcept {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile)
    pw_halo_add_tile64(src + i, dst + i);
  for (; i < n; ++i)
    dst[i] += src[i];
}

} // namespace

void derive_gvec(int64_t ng, const double *g_vec, const double *z_in,
                 double *z_out, double alpha, int32_t accum) {
  auto tail = [&](int64_t i) {
    const double g = g_vec[i] * alpha;
    if (accum) {
      z_out[2LL * i + 0] += -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] += g * z_in[2LL * i + 0];
    } else {
      z_out[2LL * i + 0] = -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] = g * z_in[2LL * i + 0];
    }
  };
  if (accum) {
    cp2k::hpc::parallel_tile<kPwTile>(
        ng, 32,
        [&](int64_t o) {
          pw_ray_ig_vec_accum_tile64(g_vec + o, z_in + 2LL * o, alpha,
                                     z_out + 2LL * o);
        },
        tail);
  } else {
    cp2k::hpc::parallel_tile<kPwTile>(
        ng, 32,
        [&](int64_t o) {
          pw_ray_ig_vec_over_tile64(g_vec + o, z_in + 2LL * o, alpha,
                                    z_out + 2LL * o);
        },
        tail);
  }
}

void derive_strided(int64_t ng, int32_t dir0, const double *g3,
                    const double *z_in, double *z_out, double alpha,
                    int32_t accum) {
  if (ng <= 0)
    return;
  const int64_t n_chunks = ng / kPwTile, n_vec = n_chunks * kPwTile;
  if (n_chunks > 0) {
    cp2k::hpc::parallel_range(
        n_chunks, 32, 0, [&](int, int64_t c0, int64_t c1) {
          alignas(64) double g_buf[kPwTile];
          for (int64_t c = c0; c < c1; ++c) {
            const int64_t o = c * kPwTile;
            const double *gp = g3 + 3LL * o + dir0;
            for (int k = 0; k < kPwTile; ++k)
              g_buf[k] = gp[3 * k];
            if (accum)
              pw_ray_ig_vec_accum_tile64(g_buf, z_in + 2LL * o, alpha,
                                         z_out + 2LL * o);
            else
              pw_ray_ig_vec_over_tile64(g_buf, z_in + 2LL * o, alpha,
                                        z_out + 2LL * o);
          }
        });
  }
  for (int64_t i = n_vec; i < ng; ++i) {
    const double g = g3[3LL * i + dir0] * alpha;
    if (accum) {
      z_out[2LL * i + 0] += -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] += g * z_in[2LL * i + 0];
    } else {
      z_out[2LL * i + 0] = -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] = g * z_in[2LL * i + 0];
    }
  }
}

void pack_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s, int32_t x0,
                    int32_t y0, int32_t z0, int32_t bx, int32_t by, int32_t bz,
                    double *dst) {
  if (bx <= 0 || by <= 0 || bz <= 0)
    return;
  const int64_t s_xy = static_cast<int64_t>(nx_s) * ny_s;
  if (bx == nx_s && by == ny_s) {
    std::memcpy(dst, src + static_cast<int64_t>(z0) * s_xy,
                static_cast<size_t>(static_cast<int64_t>(bz) * s_xy) *
                    sizeof(double));
    return;
  }
  if (bx == nx_s) {
    const size_t pb =
        static_cast<size_t>(static_cast<int64_t>(bx) * by) * sizeof(double);
    for (int32_t iz = 0; iz < bz; ++iz)
      std::memcpy(dst + static_cast<int64_t>(iz) * bx * by,
                  src + static_cast<int64_t>(z0 + iz) * s_xy +
                      static_cast<int64_t>(y0) * nx_s,
                  pb);
    return;
  }
  const size_t rb = static_cast<size_t>(bx) * sizeof(double);
  double *out = dst;
  for (int32_t iz = 0; iz < bz; ++iz) {
    const double *zp = src + static_cast<int64_t>(z0 + iz) * s_xy +
                       static_cast<int64_t>(y0) * nx_s + x0;
    for (int32_t iy = 0; iy < by; ++iy, out += bx)
      std::memcpy(out, zp + static_cast<int64_t>(iy) * nx_s, rb);
  }
}

void unpack_3d_box_dp(const double *src, double *dst, int32_t nx_d,
                      int32_t ny_d, int32_t x0, int32_t y0, int32_t z0,
                      int32_t bx, int32_t by, int32_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0)
    return;
  const int64_t d_xy = static_cast<int64_t>(nx_d) * ny_d;
  if (bx == nx_d && by == ny_d) {
    std::memcpy(dst + static_cast<int64_t>(z0) * d_xy, src,
                static_cast<size_t>(static_cast<int64_t>(bz) * d_xy) *
                    sizeof(double));
    return;
  }
  if (bx == nx_d) {
    const size_t pb =
        static_cast<size_t>(static_cast<int64_t>(bx) * by) * sizeof(double);
    for (int32_t iz = 0; iz < bz; ++iz)
      std::memcpy(dst + static_cast<int64_t>(z0 + iz) * d_xy +
                      static_cast<int64_t>(y0) * nx_d,
                  src + static_cast<int64_t>(iz) * bx * by, pb);
    return;
  }
  const size_t rb = static_cast<size_t>(bx) * sizeof(double);
  const double *in = src;
  for (int32_t iz = 0; iz < bz; ++iz) {
    double *zp = dst + static_cast<int64_t>(z0 + iz) * d_xy +
                 static_cast<int64_t>(y0) * nx_d + x0;
    for (int32_t iy = 0; iy < by; ++iy, in += bx)
      std::memcpy(zp + static_cast<int64_t>(iy) * nx_d, in, rb);
  }
}

void unpack_add_3d_box_dp(const double *src, double *dst, int32_t nx_d,
                          int32_t ny_d, int32_t x0, int32_t y0, int32_t z0,
                          int32_t bx, int32_t by, int32_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0)
    return;
  const int64_t d_xy = static_cast<int64_t>(nx_d) * ny_d;
  if (bx == nx_d && by == ny_d) {
    add_vec_dp(src, dst + static_cast<int64_t>(z0) * d_xy,
               static_cast<int64_t>(bz) * d_xy);
    return;
  }
  if (bx == nx_d) {
    const int64_t p = static_cast<int64_t>(bx) * by;
    for (int32_t iz = 0; iz < bz; ++iz)
      add_vec_dp(src + static_cast<int64_t>(iz) * p,
                 dst + static_cast<int64_t>(z0 + iz) * d_xy +
                     static_cast<int64_t>(y0) * nx_d,
                 p);
    return;
  }
  const double *in = src;
  for (int32_t iz = 0; iz < bz; ++iz) {
    double *zp = dst + static_cast<int64_t>(z0 + iz) * d_xy +
                 static_cast<int64_t>(y0) * nx_d + x0;
    for (int32_t iy = 0; iy < by; ++iy, in += bx)
      add_vec_dp(in, zp + static_cast<int64_t>(iy) * nx_d, bx);
  }
}

void copy_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s, int32_t sx0,
                    int32_t sy0, int32_t sz0, double *dst, int32_t nx_d,
                    int32_t ny_d, int32_t dx0, int32_t dy0, int32_t dz0,
                    int32_t bx, int32_t by, int32_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0)
    return;
  const int64_t s_xy = static_cast<int64_t>(nx_s) * ny_s;
  const int64_t d_xy = static_cast<int64_t>(nx_d) * ny_d;
  const size_t rb = static_cast<size_t>(bx) * sizeof(double);
  for (int32_t iz = 0; iz < bz; ++iz) {
    const double *sp = src + static_cast<int64_t>(sz0 + iz) * s_xy +
                       static_cast<int64_t>(sy0) * nx_s + sx0;
    double *dp = dst + static_cast<int64_t>(dz0 + iz) * d_xy +
                 static_cast<int64_t>(dy0) * nx_d + dx0;
    for (int32_t iy = 0; iy < by; ++iy)
      std::memcpy(dp + static_cast<int64_t>(iy) * nx_d,
                  sp + static_cast<int64_t>(iy) * nx_s, rb);
  }
}

/* Single-threaded MLIR tile64 drivers for callers already inside !$OMP PARALLEL
 */
void pw_r2c(int64_t n, const double *src, double *dst_ri) {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile)
    pw_r2c_tile64(src + i, dst_ri + 2LL * i);
  for (; i < n; ++i) {
    dst_ri[2LL * i] = src[i];
    dst_ri[2LL * i + 1] = 0.0;
  }
}

void pw_c2r(int64_t n, const double *src_ri, double *dst) {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile)
    pw_c2r_tile64(src_ri + 2LL * i, dst + i);
  for (; i < n; ++i)
    dst[i] = src_ri[2LL * i];
}

void pw_pack_pair(int64_t n, const double *a, const double *b, double sa,
                  double sb, double *dst_ri) {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile)
    pw_pack_pair_tile64(a + i, b + i, sa, sb, dst_ri + 2LL * i);
  for (; i < n; ++i) {
    dst_ri[2LL * i] = sa * a[i];
    dst_ri[2LL * i + 1] = sb * b[i];
  }
}

void pw_pack_pair_scaled(int64_t n, const double *a, const double *b,
                         const double *scale_a, const double *scale_b,
                         double sa, double sb, double *dst_ri) {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile)
    pw_pack_pair_scaled_tile64(a + i, b + i, scale_a + i, scale_b + i, sa, sb,
                               dst_ri + 2LL * i);
  for (; i < n; ++i) {
    dst_ri[2LL * i] = sa * (scale_a[i] * a[i]);
    dst_ri[2LL * i + 1] = sb * (scale_b[i] * b[i]);
  }
}

void pw_unpack_pair(int64_t n, const double *src_ri, double *a, double *b,
                    int32_t add_mode) {
  int64_t i = 0;
  if (add_mode) {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_unpack_pair_accum_tile64(src_ri + 2LL * i, a + i, b + i);
    for (; i < n; ++i) {
      a[i] += src_ri[2LL * i];
      b[i] += src_ri[2LL * i + 1];
    }
  } else {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_unpack_pair_over_tile64(src_ri + 2LL * i, a + i, b + i);
    for (; i < n; ++i) {
      a[i] = src_ri[2LL * i];
      b[i] = src_ri[2LL * i + 1];
    }
  }
}

void pw_ig_mul_ortho_local(int64_t ng, const double *g_nyq,
                           const double *z_in_ri, double *z_out_ri,
                           int32_t accum) {
  call_mlir_ig_vec(ng, g_nyq, z_in_ri, 1.0, z_out_ri, accum);
}

void pw_axpy_f64(int64_t n, double alpha, double beta, const double *x,
                 double *y) {
  if (n <= 0)
    return;
  constexpr int64_t kOmpMin = 4096;
  if (beta == 1.0 && alpha == 0.0)
    return;
  /* Reuses domain-neutral linalg_kernels (zero OT dependency):
   *   beta == 0: linalg_scale_tile64(x, alpha, y)  -> y = alpha * x (pure
   * overwrite, NaN-safe) beta != 0: linalg_axpby_tile64(x, beta, alpha, y) -> y
   * = beta * y + alpha * x */
  if (beta == 0.0) {
    if (alpha == 0.0) {
      std::memset(y, 0, static_cast<size_t>(n) * sizeof(double));
    } else if (alpha == 1.0) {
      std::memcpy(y, x, static_cast<size_t>(n) * sizeof(double));
    } else {
      cp2k::hpc::parallel_tile<kPwTile>(
          n, kOmpMin / kPwTile,
          [&](int64_t o) { linalg_scale_tile64(x + o, alpha, y + o); },
          [&](int64_t i) { y[i] = alpha * x[i]; });
    }
  } else {
    cp2k::hpc::parallel_tile<kPwTile>(
        n, kOmpMin / kPwTile,
        [&](int64_t o) { linalg_axpby_tile64(x + o, beta, alpha, y + o); },
        [&](int64_t i) { y[i] = beta * y[i] + alpha * x[i]; });
  }
}

void pw_axpy_c1d_gidx(int64_t ng, double alpha, int32_t mode,
                      const int32_t *gidx, const double *src, double *dst) {
  if (ng <= 0 || alpha == 0.0)
    return;
  constexpr int64_t kOmpMin = 4096;
  if (mode == 0) {
    /* Gather: dst[i] += alpha * src[gidx[i] - 1] */
    if (alpha == 1.0) {
      cp2k::hpc::parallel_range(
          ng, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
            for (int64_t i = lo; i < hi; ++i) {
              if (i + 16 < hi)
                __builtin_prefetch(src + 2LL * (gidx[i + 16] - 1), 0, 3);
              const int64_t j = static_cast<int64_t>(gidx[i] - 1);
              dst[2LL * i + 0] += src[2LL * j + 0];
              dst[2LL * i + 1] += src[2LL * j + 1];
            }
          });
    } else {
      cp2k::hpc::parallel_range(
          ng, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
            for (int64_t i = lo; i < hi; ++i) {
              if (i + 16 < hi)
                __builtin_prefetch(src + 2LL * (gidx[i + 16] - 1), 0, 3);
              const int64_t j = static_cast<int64_t>(gidx[i] - 1);
              dst[2LL * i + 0] += alpha * src[2LL * j + 0];
              dst[2LL * i + 1] += alpha * src[2LL * j + 1];
            }
          });
    }
  } else {
    /* Scatter: dst[gidx[i] - 1] += alpha * src[i] */
    if (alpha == 1.0) {
      cp2k::hpc::parallel_range(
          ng, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
            for (int64_t i = lo; i < hi; ++i) {
              if (i + 16 < hi)
                __builtin_prefetch(dst + 2LL * (gidx[i + 16] - 1), 1, 3);
              const int64_t j = static_cast<int64_t>(gidx[i] - 1);
              dst[2LL * j + 0] += src[2LL * i + 0];
              dst[2LL * j + 1] += src[2LL * i + 1];
            }
          });
    } else {
      cp2k::hpc::parallel_range(
          ng, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
            for (int64_t i = lo; i < hi; ++i) {
              if (i + 16 < hi)
                __builtin_prefetch(dst + 2LL * (gidx[i + 16] - 1), 1, 3);
              const int64_t j = static_cast<int64_t>(gidx[i] - 1);
              dst[2LL * j + 0] += alpha * src[2LL * i + 0];
              dst[2LL * j + 1] += alpha * src[2LL * i + 1];
            }
          });
    }
  }
}

} // namespace cp2k::pw
