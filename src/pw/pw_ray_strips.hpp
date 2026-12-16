/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Fused 3D Slab <-> YZ-Plane Strip Transfer & XC Kernels         */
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

[[gnu::always_inline]] inline double safe_neg_div_cut(double fv, double nv,
                                                      double cut) noexcept {
  const double den =
      cp2k::math::select_bits(std::isgreater(nv, cut), nv, cut);
  const bool safe_ok = std::isgreater(den, 0.0);
  const double safe_den = cp2k::math::select_bits(safe_ok, den, 1.0);
  const double q = (-fv) / safe_den;
  const bool zero_norm = (nv == 0.0) & !safe_ok;
  const double r0 = cp2k::math::select_bits(zero_norm & (fv == fv), 0.0, q);
  return cp2k::math::select_bits(nv == nv, r0, nv);
}

// Staged 8x8 L1/register-resident tile for divide-heavy real post-div extract
// (avoids plane_sz L1 set aliasing while vectorizing vdivpd in ZMM).
template <bool IsFirst, int64_t BW>
inline void extract_div_post_core(double cut, double *__restrict__ dt,
                                  const double *__restrict__ nt,
                                  const double *__restrict__ drho,
                                  int64_t nx_loc, int64_t ny, int64_t nz,
                                  int64_t x0, int64_t bx, int64_t ny_pad,
                                  double *__restrict__ r_pl) noexcept {
  const int64_t plane_sz = nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;
  if constexpr (BW > 0) {
    constexpr int64_t kY = 8;
    alignas(64) double tile[kY][BW];
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0;
      const int64_t z_pl = iz * ny_pad;
      for (int64_t y0 = 0; y0 < ny; y0 += kY) {
        const int64_t ly = std::min(kY, ny - y0);
        for (int64_t y = 0; y < ly; ++y) {
          const int64_t row = zb + (y0 + y) * nx_loc;
          for (int64_t b = 0; b < BW; ++b) {
            const int64_t r = row + b;
            double ft = dt[r];
            if constexpr (IsFirst) {
              ft = safe_neg_div_cut(ft, nt[r], cut);
              dt[r] = ft;
            }
            tile[y][b] = ft * drho[r];
          }
        }
        for (int64_t b = 0; b < BW; ++b) {
          double *__restrict__ d = r_pl + b * plane_sz + z_pl + y0;
          for (int64_t y = 0; y < ly; ++y)
            d[y] = tile[y][b];
        }
      }
    }
  } else {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0;
      const int64_t z_pl = iz * ny_pad;
      for (int64_t iy = 0; iy < ny; ++iy) {
        const int64_t row = zb + iy * nx_loc;
        double *__restrict__ dst = r_pl + z_pl + iy;
        for (int64_t b = 0; b < bx; ++b) {
          const int64_t r = row + b;
          double ft = dt[r];
          if constexpr (IsFirst) {
            ft = safe_neg_div_cut(ft, nt[r], cut);
            dt[r] = ft;
          }
          dst[b * plane_sz] = ft * drho[r];
        }
      }
    }
  }
}

template <bool HasTot, int64_t BW>
inline void scatter_grad_norm_core(
    const double *__restrict__ r_pl, int64_t nx_loc, int64_t ny, int64_t nz,
    int64_t x0, int64_t bx, int64_t ny_pad, double *__restrict__ dz,
    const double *__restrict__ dx, const double *__restrict__ dy,
    double *__restrict__ norm_drho, double *__restrict__ tx,
    double *__restrict__ ty, double *__restrict__ tz) noexcept {
  const int64_t plane_sz = nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;
  const int64_t w = (BW > 0) ? BW : bx;
  for (int64_t iz = 0; iz < nz; ++iz) {
    const int64_t zb = iz * ny_nx + x0;
    const int64_t z_pl = iz * ny_pad;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t row = zb + iy * nx_loc;
      const double *__restrict__ src = r_pl + z_pl + iy;
      for (int64_t b = 0; b < w; ++b) {
        const int64_t r = row + b;
        const double vx = dx[r];
        const double vy = dy[r];
        const double vz = src[b * plane_sz];
        dz[r] = vz;
        norm_drho[r] = std::sqrt((vx * vx + vy * vy) + vz * vz);
        if constexpr (HasTot) {
          tx[r] = vx;
          ty[r] = vy;
          tz[r] = vz;
        }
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

// Staged 4x4 L1/register-resident tile for multi-divide UKS ray-XC forward pack.
template <bool IsFirst, bool HasTot, int64_t BW>
#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("fp-contract=off")]]
#endif
inline void pw_xc_div_post_yz_fw_core(
    double cut, double *__restrict__ da, const double *__restrict__ na,
    double *__restrict__ db, const double *__restrict__ nb,
    double *__restrict__ dt, const double *__restrict__ nt,
    const double *__restrict__ dra, const double *__restrict__ drb,
    int64_t nx_loc, int64_t ny, int64_t nz, int64_t x0, int64_t bx,
    int64_t ny_pad, double *__restrict__ c_pl) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const int64_t plane_d = 2 * nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;
  auto upd = [cut](double *__restrict__ d_buf, const double *__restrict__ n_buf,
                   int64_t r) noexcept -> double {
    double fv = d_buf[r];
    if constexpr (IsFirst) {
      fv = safe_neg_div_cut(fv, n_buf[r], cut);
      d_buf[r] = fv;
    } else {
      (void)cut;
    }
    return fv;
  };
  if constexpr (BW > 0) {
    constexpr int64_t kY = 4;
    alignas(64) double re_t[kY][BW], im_t[kY][BW];
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0;
      const int64_t z_pl = 2 * iz * ny_pad;
      for (int64_t y0 = 0; y0 < ny; y0 += kY) {
        const int64_t ly = std::min(kY, ny - y0);
        for (int64_t y = 0; y < ly; ++y) {
          const int64_t row = zb + (y0 + y) * nx_loc;
          for (int64_t k = 0; k < BW; ++k) {
            const int64_t r = row + k;
            const double fa = upd(da, na, r);
            const double fb = upd(db, nb, r);
            const double va = dra[r];
            const double vb = drb[r];
            double re = fa * va;
            double im = fb * vb;
            if constexpr (HasTot) {
              const double ft = upd(dt, nt, r);
              const double tt = ft * (va + vb);
              re += tt;
              im += tt;
            }
            re_t[y][k] = re;
            im_t[y][k] = im;
          }
        }
        for (int64_t k = 0; k < BW; ++k) {
          double *__restrict__ dst = c_pl + k * plane_d + z_pl + 2 * y0;
          for (int64_t y = 0; y < ly; ++y) {
            dst[2 * y + 0] = re_t[y][k];
            dst[2 * y + 1] = im_t[y][k];
          }
        }
      }
    }
  } else {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0;
      const int64_t z_pl = 2 * iz * ny_pad;
      for (int64_t iy = 0; iy < ny; ++iy) {
        const int64_t row = zb + iy * nx_loc;
        double *__restrict__ dst = c_pl + z_pl + 2 * iy;
        for (int64_t k = 0; k < bx; ++k) {
          const int64_t r = row + k;
          const double fa = upd(da, na, r);
          const double fb = upd(db, nb, r);
          const double va = dra[r];
          const double vb = drb[r];
          double re = fa * va;
          double im = fb * vb;
          if constexpr (HasTot) {
            const double ft = upd(dt, nt, r);
            const double tt = ft * (va + vb);
            re += tt;
            im += tt;
          }
          dst[k * plane_d + 0] = re;
          dst[k * plane_d + 1] = im;
        }
      }
    }
  }
}

template <bool IsFirst, bool HasTot>
inline void pw_xc_div_post_yz_fw_strip_impl(
    double cut, double *__restrict__ da, const double *__restrict__ na,
    double *__restrict__ db, const double *__restrict__ nb,
    double *__restrict__ dt, const double *__restrict__ nt,
    const double *__restrict__ dra, const double *__restrict__ drb,
    int64_t nx_loc, int64_t ny, int64_t nz, int64_t x0, int64_t bx,
    int64_t ny_pad, double *__restrict__ c_pl) noexcept {
  if (bx == 4)
    pw_xc_div_post_yz_fw_core<IsFirst, HasTot, 4>(
        cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, 4, ny_pad,
        c_pl);
  else
    pw_xc_div_post_yz_fw_core<IsFirst, HasTot, 0>(
        cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, bx, ny_pad,
        c_pl);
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

inline void pw_extract_r3d_strip_div_post(
    int32_t is_first, double cut, double *__restrict__ dt,
    const double *__restrict__ nt, const double *__restrict__ drho,
    int64_t nx_loc, int64_t ny, int64_t nz, int64_t x0, int64_t bx,
    int64_t ny_pad, double *__restrict__ r_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  auto dispatch = [&](auto tag_first) noexcept {
    constexpr bool IsFirst = decltype(tag_first)::value;
    if (bx == 8)
      detail::extract_div_post_core<IsFirst, 8>(
          cut, dt, nt, drho, nx_loc, ny, nz, x0, 8, ny_pad, r_pl);
    else
      detail::extract_div_post_core<IsFirst, 0>(
          cut, dt, nt, drho, nx_loc, ny, nz, x0, bx, ny_pad, r_pl);
  };
  if (is_first != 0)
    dispatch(std::true_type{});
  else
    dispatch(std::false_type{});
}

inline void pw_scatter_r3d_strip_grad_norm(
    const double *__restrict__ r_pl, int64_t nx_loc, int64_t ny, int64_t nz,
    int64_t x0, int64_t bx, int64_t ny_pad, double *__restrict__ dz,
    const double *__restrict__ dx, const double *__restrict__ dy,
    double *__restrict__ norm_drho, int32_t has_tot, double *__restrict__ tx,
    double *__restrict__ ty, double *__restrict__ tz) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  auto dispatch = [&](auto tag_tot) noexcept {
    constexpr bool HasTot = decltype(tag_tot)::value;
    if (bx == 8)
      detail::scatter_grad_norm_core<HasTot, 8>(r_pl, nx_loc, ny, nz, x0, 8,
                                                ny_pad, dz, dx, dy, norm_drho,
                                                tx, ty, tz);
    else
      detail::scatter_grad_norm_core<HasTot, 0>(r_pl, nx_loc, ny, nz, x0, bx,
                                                ny_pad, dz, dx, dy, norm_drho,
                                                tx, ty, tz);
  };
  if (has_tot != 0)
    dispatch(std::true_type{});
  else
    dispatch(std::false_type{});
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
  if (bx == 4)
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
  if (bx == 4)
    detail::pair_bw_core<true, false, 4>(c_pl, nx_loc, ny, nz, x0, 4, ny_pad,
                                         c3d, nullptr);
  else
    detail::pair_bw_core<true, false, 0>(c_pl, nx_loc, ny, nz, x0, bx, ny_pad,
                                         c3d, nullptr);
}

/* ============================================================================
 * 3. Spin-Paired UKS Ray-Space XC Strip Kernels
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
  if (bx == 4)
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
  if (bx == 4)
    detail::pair_fw_core<false, true, 4>(a, b, scale_a, scale_b, sa, sb, nx_loc,
                                         ny, nz, x0, 4, ny_pad, c_pl);
  else
    detail::pair_fw_core<false, true, 0>(a, b, scale_a, scale_b, sa, sb, nx_loc,
                                         ny, nz, x0, bx, ny_pad, c_pl);
}

inline void pw_xc_div_post_yz_fw_strip(
    int32_t is_first, int32_t has_tot, double cut, double *__restrict__ da,
    const double *__restrict__ na, double *__restrict__ db,
    const double *__restrict__ nb, double *__restrict__ dt,
    const double *__restrict__ nt, const double *__restrict__ dra,
    const double *__restrict__ drb, int64_t nx_loc, int64_t ny, int64_t nz,
    int64_t x0, int64_t bx, int64_t ny_pad,
    double *__restrict__ c_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (is_first != 0) {
    if (has_tot != 0)
      detail::pw_xc_div_post_yz_fw_strip_impl<true, true>(
          cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, bx, ny_pad,
          c_pl);
    else
      detail::pw_xc_div_post_yz_fw_strip_impl<true, false>(
          cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, bx, ny_pad,
          c_pl);
  } else {
    if (has_tot != 0)
      detail::pw_xc_div_post_yz_fw_strip_impl<false, true>(
          cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, bx, ny_pad,
          c_pl);
    else
      detail::pw_xc_div_post_yz_fw_strip_impl<false, false>(
          cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, bx, ny_pad,
          c_pl);
  }
}

inline void pw_pair_yz_bw_strip(const double *__restrict__ c_pl, int64_t nx_loc,
                                int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                                int64_t ny_pad, int32_t add_mode,
                                double *__restrict__ out_a,
                                double *__restrict__ out_b) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (add_mode != 0) {
    if (bx == 4)
      detail::pair_bw_core<false, true, 4>(c_pl, nx_loc, ny, nz, x0, 4, ny_pad,
                                           out_a, out_b);
    else
      detail::pair_bw_core<false, true, 0>(c_pl, nx_loc, ny, nz, x0, bx, ny_pad,
                                           out_a, out_b);
  } else {
    if (bx == 4)
      detail::pair_bw_core<false, false, 4>(c_pl, nx_loc, ny, nz, x0, 4, ny_pad,
                                            out_a, out_b);
    else
      detail::pair_bw_core<false, false, 0>(c_pl, nx_loc, ny, nz, x0, bx,
                                            ny_pad, out_a, out_b);
  }
}

} // namespace cp2k::pw

#endif // PW_RAY_STRIPS_HPP
