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

constexpr int64_t kMaxStridedChunk = 1LL << 28; /* 3 * chunk < GRID_MAX_1D (2^30) */

inline void add_vec_dp(const double *src, double *dst, int64_t n) noexcept {
  if (n > 0)
    linalg_add_inplace(n, src, dst);
}

} // namespace

void derive_gvec(int64_t ng, const double *g_vec, const double *z_in,
                 double *z_out, double alpha, int32_t accum) {
  if (ng <= 0)
    return;
  cp2k::hpc::parallel_range(
      ng, 2048, 0, [&](int, int64_t lo, int64_t hi) {
        for (int64_t off = lo; off < hi; off += kMaxStridedChunk) {
          const int64_t len =
              (hi - off < kMaxStridedChunk) ? (hi - off) : kMaxStridedChunk;
          pw_ray_ig_vec(len, g_vec + off, z_in + 2LL * off, alpha,
                        z_out + 2LL * off, accum);
        }
      });
}

void derive_strided(int64_t ng, int32_t dir0, const double *g3,
                    const double *z_in, double *z_out, double alpha,
                    int32_t accum) {
  if (ng <= 0)
    return;
  cp2k::hpc::parallel_range(
      ng, 2048, 0, [&](int, int64_t lo, int64_t hi) {
        for (int64_t off = lo; off < hi; off += kMaxStridedChunk) {
          const int64_t len =
              (hi - off < kMaxStridedChunk) ? (hi - off) : kMaxStridedChunk;
          pw_derive_strided(len, dir0, g3 + 3LL * off, z_in + 2LL * off,
                            z_out + 2LL * off, alpha, accum);
        }
      });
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

void pw_axpy_f64(int64_t n, double alpha, double beta, const double *x,
                 double *y) {
  if (n <= 0 || (beta == 1.0 && alpha == 0.0))
    return;
  constexpr int64_t kOmpMin = 4096;
  if (beta == 0.0) {
    if (alpha == 0.0) {
      std::memset(y, 0, static_cast<size_t>(n) * sizeof(double));
    } else if (alpha == 1.0) {
      std::memcpy(y, x, static_cast<size_t>(n) * sizeof(double));
    } else {
      cp2k::hpc::parallel_range(
          n, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
            linalg_scale(hi - lo, x + lo, alpha, y + lo);
          });
    }
  } else {
    cp2k::hpc::parallel_range(
        n, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
          linalg_axpby(hi - lo, x + lo, beta, alpha, y + lo);
        });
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
