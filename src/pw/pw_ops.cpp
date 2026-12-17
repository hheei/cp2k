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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace cp2k::pw {

void derive_gvec(int64_t ng, const double *g_vec, const double *z_in,
                 double *z_out, double alpha, int32_t accum) {
  cp2k::hpc::parallel_range(ng, 2048, 0, [&](int, int64_t lo, int64_t hi) {
    ig_mul<1>(hi - lo, g_vec + lo, alpha, z_in + 2 * lo, z_out + 2 * lo, accum);
  });
}

void derive_strided(int64_t ng, int32_t dir0, const double *g3,
                    const double *z_in, double *z_out, double alpha,
                    int32_t accum) {
  cp2k::hpc::parallel_range(ng, 2048, 0, [&](int, int64_t lo, int64_t hi) {
    ig_mul<3>(hi - lo, g3 + 3 * lo + dir0, alpha, z_in + 2 * lo, z_out + 2 * lo,
              accum);
  });
}

namespace {

// X is contiguous. Packed buffers are simply boxes with no gaps or origin.
struct BoxLayout {
  int64_t nx, ny;
  int64_t x = 0, y = 0, z = 0;

  int64_t plane() const { return nx * ny; }
  int64_t origin() const { return z * plane() + y * nx + x; }
};

void copy_values(const double *src, double *dst, int64_t n) {
  std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(double));
}

void add_values(const double *__restrict__ src, double *__restrict__ dst,
                int64_t n) {
  std::transform(dst, dst + n, src, dst, std::plus<>{});
}

template <auto transfer>
void transfer_box(const double *src, BoxLayout from, double *dst, BoxLayout to,
                  int64_t bx, int64_t by, int64_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0)
    return;
  src += from.origin();
  dst += to.origin();

  // Coalesce only dimensions contiguous at both ends of the transfer.
  const bool full_rows = bx == from.nx && bx == to.nx;
  const bool full_planes = full_rows && by == from.ny && by == to.ny;
  const auto slices = [&](int, int64_t lo, int64_t hi) {
    if (full_planes) {
      transfer(src + lo * from.plane(), dst + lo * to.plane(),
               (hi - lo) * bx * by);
      return;
    }
    const int64_t rows = full_rows ? 1 : by;
    const int64_t length = full_rows ? bx * by : bx;
    for (int64_t z = lo; z < hi; ++z)
      for (int64_t y = 0; y < rows; ++y)
        transfer(src + z * from.plane() + y * from.nx,
                 dst + z * to.plane() + y * to.nx, length);
  };
#ifdef _OPENMP
  // Halo callers already partition Z. Never start a second or one-thread team.
  if (bz >= 4 && bx * by * bz >= 65536 && omp_get_max_threads() > 1 &&
      !omp_in_parallel()) {
    cp2k::hpc::parallel_range(bz, 1, 0, slices);
    return;
  }
#endif
  slices(0, 0, bz);
}

} // namespace

void pack_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s, int32_t x0,
                    int32_t y0, int32_t z0, int32_t bx, int32_t by, int32_t bz,
                    double *dst) {
  transfer_box<copy_values>(src, {nx_s, ny_s, x0, y0, z0}, dst, {bx, by},
                            bx, by, bz);
}

void unpack_3d_box_dp(const double *src, double *dst, int32_t nx_d,
                      int32_t ny_d, int32_t x0, int32_t y0, int32_t z0,
                      int32_t bx, int32_t by, int32_t bz) {
  transfer_box<copy_values>(src, {bx, by}, dst, {nx_d, ny_d, x0, y0, z0},
                            bx, by, bz);
}

void unpack_add_3d_box_dp(const double *src, double *dst, int32_t nx_d,
                          int32_t ny_d, int32_t x0, int32_t y0, int32_t z0,
                          int32_t bx, int32_t by, int32_t bz) {
  transfer_box<add_values>(src, {bx, by}, dst, {nx_d, ny_d, x0, y0, z0},
                           bx, by, bz);
}

void copy_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s, int32_t sx0,
                    int32_t sy0, int32_t sz0, double *dst, int32_t nx_d,
                    int32_t ny_d, int32_t dx0, int32_t dy0, int32_t dz0,
                    int32_t bx, int32_t by, int32_t bz) {
  transfer_box<copy_values>(src, {nx_s, ny_s, sx0, sy0, sz0}, dst,
                            {nx_d, ny_d, dx0, dy0, dz0}, bx, by, bz);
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
      if (x != y)
        std::memcpy(y, x, static_cast<size_t>(n) * sizeof(double));
    } else {
      cp2k::hpc::parallel_range(n, kOmpMin, 0,
                                [&](int, int64_t lo, int64_t hi) {
                                  scale_dp(hi - lo, x + lo, alpha, y + lo);
                                });
    }
  } else {
    cp2k::hpc::parallel_range(n, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
      const double *__restrict__ xs = x + lo;
      double *__restrict__ ys = y + lo;
      for (int64_t i = 0; i < hi - lo; ++i)
        ys[i] = std::fma(beta, ys[i], alpha * xs[i]);
    });
  }
}

void pw_axpy_c1d_gidx(int64_t ng, double alpha, int32_t mode,
                      const int32_t *gidx, const double *src, double *dst) {
  // mode 0 gathers; mode 1 scatters to unique, one-based Fortran indices.
  if (alpha == 0.0)
    return;
  cp2k::hpc::parallel_range(ng, 4096, 0, [&](int, int64_t lo, int64_t hi) {
    const auto apply = [&](auto scale) {
      for (int64_t i = lo; i < hi; ++i) {
        const int64_t j = static_cast<int64_t>(gidx[i]) - 1;
        const int64_t in = 2 * (mode == 0 ? j : i);
        const int64_t out = 2 * (mode == 0 ? i : j);
        dst[out] += scale(src[in]);
        dst[out + 1] += scale(src[in + 1]);
      }
    };
    if (alpha == 1.0)
      apply(std::identity{});
    else
      apply([alpha](double x) { return alpha * x; });
  });
}

} // namespace cp2k::pw
