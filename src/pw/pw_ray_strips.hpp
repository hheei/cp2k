/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Fused 3D Slab <-> YZ-Plane Strip Transfer Kernels              */
/*----------------------------------------------------------------------------*/
#ifndef PW_RAY_STRIPS_HPP
#define PW_RAY_STRIPS_HPP

#include "../common/cp2k_simd_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace cp2k::pw {

namespace detail {

// Direct (iz, iy, b) streaming real 3D <-> YZ strip core.
// Compile-time BW=8 exposes the 8-wide strip along X for SLP/ZMM auto-vec;
// BW=0 handles trailing/arbitrary widths cleanly without duplicate loop tails.
template <int64_t BW>
inline void extract_r3d_core(const double *__restrict__ r3d, int64_t nx_loc,
                             int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                             int64_t ny_pad,
                             double *__restrict__ r_pl) noexcept {
  const int64_t plane_sz = nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;
  const int64_t w = (BW > 0) ? BW : bx;
  for (int64_t iz = 0; iz < nz; ++iz) {
    const int64_t zb = iz * ny_nx + x0;
    const int64_t z_pl = iz * ny_pad;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const double *__restrict__ src = r3d + zb + iy * nx_loc;
      double *__restrict__ dst = r_pl + z_pl + iy;
      for (int64_t b = 0; b < w; ++b)
        dst[b * plane_sz] = src[b];
    }
  }
}

template <int Mode, int64_t BW>
inline void scatter_r3d_core(const double *__restrict__ r_pl, int64_t nx_loc,
                             int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                             int64_t ny_pad, double scale,
                             double *__restrict__ r3d) noexcept {
  const int64_t plane_sz = nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;
  const int64_t w = (BW > 0) ? BW : bx;
  for (int64_t iz = 0; iz < nz; ++iz) {
    const int64_t zb = iz * ny_nx + x0;
    const int64_t z_pl = iz * ny_pad;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const double *__restrict__ src = r_pl + z_pl + iy;
      double *__restrict__ dst = r3d + zb + iy * nx_loc;
      for (int64_t b = 0; b < w; ++b) {
        const double v = src[b * plane_sz];
        if constexpr (Mode == 2)
          dst[b] += v;
        else if constexpr (Mode == 1)
          dst[b] = v * scale;
        else
          dst[b] = v;
      }
    }
  }
}

template <bool IsC3d, bool IsScaled, int64_t BW>
inline void pair_fw_core(const double *__restrict__ a,
                         const double *__restrict__ b,
                         const double *__restrict__ scale_a,
                         const double *__restrict__ scale_b, double sa,
                         double sb, int64_t nx_loc, int64_t ny, int64_t nz,
                         int64_t x0, int64_t bx, int64_t ny_pad,
                         double *__restrict__ c_pl) noexcept {
  const int64_t plane_d = 2 * nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;
  const int64_t w = (BW > 0) ? BW : bx;
  for (int64_t iz = 0; iz < nz; ++iz) {
    const int64_t zb = iz * ny_nx + x0;
    const int64_t z_pl = 2 * iz * ny_pad;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t row = zb + iy * nx_loc;
      double *__restrict__ dst = c_pl + z_pl + 2 * iy;
      for (int64_t k = 0; k < w; ++k) {
        const int64_t r = row + k;
        if constexpr (IsC3d) {
          dst[k * plane_d + 0] = a[2 * r + 0];
          dst[k * plane_d + 1] = a[2 * r + 1];
        } else if constexpr (IsScaled) {
          dst[k * plane_d + 0] = sa * (scale_a[r] * a[r]);
          dst[k * plane_d + 1] = sb * (scale_b[r] * b[r]);
        } else {
          dst[k * plane_d + 0] = a[r] * sa;
          dst[k * plane_d + 1] = b[r] * sb;
        }
      }
    }
  }
}

template <bool IsC3d, bool AddMode, int64_t BW>
inline void pair_bw_core(const double *__restrict__ c_pl, int64_t nx_loc,
                         int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                         int64_t ny_pad, double *__restrict__ out_a,
                         double *__restrict__ out_b) noexcept {
  const int64_t plane_d = 2 * nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;
  const int64_t w = (BW > 0) ? BW : bx;
  for (int64_t iz = 0; iz < nz; ++iz) {
    const int64_t zb = iz * ny_nx + x0;
    const int64_t z_pl = 2 * iz * ny_pad;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t row = zb + iy * nx_loc;
      const double *__restrict__ src = c_pl + z_pl + 2 * iy;
      for (int64_t k = 0; k < w; ++k) {
        const int64_t r = row + k;
        const double re = src[k * plane_d + 0];
        const double im = src[k * plane_d + 1];
        if constexpr (IsC3d) {
          out_a[2 * r + 0] = re;
          out_a[2 * r + 1] = im;
        } else if constexpr (AddMode) {
          out_a[r] += re;
          out_b[r] += im;
        } else {
          out_a[r] = re;
          out_b[r] = im;
        }
      }
    }
  }
}

} // namespace detail

/* ============================================================================
 * 1. Real 3D Slab <-> YZ Plane Strip Kernels
 * ============================================================================
 */
inline void pw_extract_r3d_strip(const double *__restrict__ r3d, int64_t nx_loc,
                                 int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                                 int64_t ny_pad,
                                 double *__restrict__ r_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (bx == 8)
    detail::extract_r3d_core<8>(r3d, nx_loc, ny, nz, x0, 8, ny_pad, r_pl);
  else
    detail::extract_r3d_core<0>(r3d, nx_loc, ny, nz, x0, bx, ny_pad, r_pl);
}

inline void pw_scatter_r3d_strip(const double *__restrict__ r_pl,
                                 int64_t nx_loc, int64_t ny, int64_t nz,
                                 int64_t x0, int64_t bx, int64_t ny_pad,
                                 double scale, int32_t mode,
                                 double *__restrict__ r3d) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  auto dispatch = [&](auto tag_mode) noexcept {
    constexpr int M = decltype(tag_mode)::value;
    if (bx == 8)
      detail::scatter_r3d_core<M, 8>(r_pl, nx_loc, ny, nz, x0, 8, ny_pad, scale,
                                     r3d);
    else
      detail::scatter_r3d_core<M, 0>(r_pl, nx_loc, ny, nz, x0, bx, ny_pad,
                                     scale, r3d);
  };
  if (mode == 2)
    dispatch(std::integral_constant<int, 2>{});
  else if (mode == 1)
    dispatch(std::integral_constant<int, 1>{});
  else
    dispatch(std::integral_constant<int, 0>{});
}

/* ============================================================================
 * 2. Complex 3D Slab <-> YZ Plane Strip Kernels
 * ============================================================================
 */
inline void pw_extract_c3d_strip(const double *__restrict__ c3d, int64_t nx_loc,
                                 int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                                 int64_t ny_pad,
                                 double *__restrict__ c_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (bx == 8)
    detail::pair_fw_core<true, false, 8>(c3d, nullptr, nullptr, nullptr, 0.0,
                                         0.0, nx_loc, ny, nz, x0, 8, ny_pad,
                                         c_pl);
  else if (bx == 4)
    detail::pair_fw_core<true, false, 4>(c3d, nullptr, nullptr, nullptr, 0.0,
                                         0.0, nx_loc, ny, nz, x0, 4, ny_pad,
                                         c_pl);
  else
    detail::pair_fw_core<true, false, 0>(c3d, nullptr, nullptr, nullptr, 0.0,
                                         0.0, nx_loc, ny, nz, x0, bx, ny_pad,
                                         c_pl);
}

inline void pw_scatter_c3d_strip(const double *__restrict__ c_pl,
                                 int64_t nx_loc, int64_t ny, int64_t nz,
                                 int64_t x0, int64_t bx, int64_t ny_pad,
                                 double *__restrict__ c3d) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (bx == 8)
    detail::pair_bw_core<true, false, 8>(c_pl, nx_loc, ny, nz, x0, 8, ny_pad,
                                         c3d, nullptr);
  else if (bx == 4)
    detail::pair_bw_core<true, false, 4>(c_pl, nx_loc, ny, nz, x0, 4, ny_pad,
                                         c3d, nullptr);
  else
    detail::pair_bw_core<true, false, 0>(c_pl, nx_loc, ny, nz, x0, bx, ny_pad,
                                         c3d, nullptr);
}

/* ============================================================================
 * 3. Paired Real-Pair YZ Plane Strip Kernels
 * ============================================================================
 */
inline void pw_pair_yz_fw_strip(const double *__restrict__ a,
                                const double *__restrict__ b, double sa,
                                double sb, int64_t nx_loc, int64_t ny,
                                int64_t nz, int64_t x0, int64_t bx,
                                int64_t ny_pad,
                                double *__restrict__ c_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (bx == 8)
    detail::pair_fw_core<false, false, 8>(a, b, nullptr, nullptr, sa, sb,
                                          nx_loc, ny, nz, x0, 8, ny_pad, c_pl);
  else if (bx == 4)
    detail::pair_fw_core<false, false, 4>(a, b, nullptr, nullptr, sa, sb,
                                          nx_loc, ny, nz, x0, 4, ny_pad, c_pl);
  else
    detail::pair_fw_core<false, false, 0>(a, b, nullptr, nullptr, sa, sb,
                                          nx_loc, ny, nz, x0, bx, ny_pad, c_pl);
}

inline void pw_pair_scaled_yz_fw_strip(
    const double *__restrict__ a, const double *__restrict__ b,
    const double *__restrict__ scale_a, const double *__restrict__ scale_b,
    double sa, double sb, int64_t nx_loc, int64_t ny, int64_t nz, int64_t x0,
    int64_t bx, int64_t ny_pad, double *__restrict__ c_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (bx == 8)
    detail::pair_fw_core<false, true, 8>(a, b, scale_a, scale_b, sa, sb, nx_loc,
                                         ny, nz, x0, 8, ny_pad, c_pl);
  else if (bx == 4)
    detail::pair_fw_core<false, true, 4>(a, b, scale_a, scale_b, sa, sb, nx_loc,
                                         ny, nz, x0, 4, ny_pad, c_pl);
  else
    detail::pair_fw_core<false, true, 0>(a, b, scale_a, scale_b, sa, sb, nx_loc,
                                         ny, nz, x0, bx, ny_pad, c_pl);
}

inline void pw_pair_yz_bw_strip(const double *__restrict__ c_pl, int64_t nx_loc,
                                int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                                int64_t ny_pad, int32_t add_mode,
                                double *__restrict__ out_a,
                                double *__restrict__ out_b) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (add_mode != 0) {
    if (bx == 8)
      detail::pair_bw_core<false, true, 8>(c_pl, nx_loc, ny, nz, x0, 8, ny_pad,
                                           out_a, out_b);
    else if (bx == 4)
      detail::pair_bw_core<false, true, 4>(c_pl, nx_loc, ny, nz, x0, 4, ny_pad,
                                           out_a, out_b);
    else
      detail::pair_bw_core<false, true, 0>(c_pl, nx_loc, ny, nz, x0, bx, ny_pad,
                                           out_a, out_b);
  } else {
    if (bx == 8)
      detail::pair_bw_core<false, false, 8>(c_pl, nx_loc, ny, nz, x0, 8, ny_pad,
                                            out_a, out_b);
    else if (bx == 4)
      detail::pair_bw_core<false, false, 4>(c_pl, nx_loc, ny, nz, x0, 4, ny_pad,
                                            out_a, out_b);
    else
      detail::pair_bw_core<false, false, 0>(c_pl, nx_loc, ny, nz, x0, bx,
                                            ny_pad, out_a, out_b);
  }
}

} // namespace cp2k::pw

#endif // PW_RAY_STRIPS_HPP
