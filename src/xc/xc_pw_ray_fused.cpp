/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Fused XC <-> PW Ray-Space Gradient/Divergence Kernels          */
/*----------------------------------------------------------------------------*/
#include "cp2k_xc_pw_c_api.h"

#include "../common/cp2k_hpc_runtime.hpp"
#include "../common/cp2k_simd_math.hpp"
#include "../pw/pw_fft_exec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace cp2k::xc {

#if defined(__FFTW3)

namespace detail {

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

#endif /* __FFTW3 */

} // namespace cp2k::xc

extern "C" {

#if defined(__FFTW3)

void cp2k_hpc_pw_xc_div_post_yz_fw_pack(int32_t handle, int32_t is_first,
                                         int32_t has_tot, double drho_cutoff,
                                         double *da, const double *na,
                                         double *db, const double *nb,
                                         double *dt, const double *nt,
                                         const double *dra, const double *drb) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().pw_ray_xc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  auto &p = cp2k::pw::PwPlanRegistry::instance().get(handle);
  cp2k::pw::run_pair_yz_fw(p, [&](int32_t x0, int32_t bx, double *pl) {
    cp2k::xc::pw_xc_div_post_yz_fw_strip(
        is_first, has_tot, drho_cutoff, da, na, db, nb, dt, nt, dra, drb,
        p.nx_loc, p.ny, p.nz, x0, bx, p.ny_pad_c, pl);
  });
}

void cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm(int32_t handle, double *dz,
                                             const double *dx, const double *dy,
                                             double *norm_drho, int32_t has_tot,
                                             double *tx, double *ty,
                                             double *tz) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().pw_ray_xc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  auto &p = cp2k::pw::PwPlanRegistry::instance().get(handle);
  cp2k::pw::run_r3d_yz_bw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    cp2k::xc::pw_scatter_r3d_strip_grad_norm(
        r_pl, p.nx_loc, p.ny, p.nz, x0, bx, p.ny_pad_r, dz, dx, dy, norm_drho,
        has_tot, tx, ty, tz);
  });
}

void cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(int32_t handle, int32_t is_first,
                                             double drho_cutoff, double *dt,
                                             const double *nt,
                                             const double *drho) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().pw_ray_xc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  auto &p = cp2k::pw::PwPlanRegistry::instance().get(handle);
  cp2k::pw::run_r3d_yz_fw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    cp2k::xc::pw_extract_r3d_strip_div_post(
        is_first, drho_cutoff, dt, nt, drho, p.nx_loc, p.ny, p.nz, x0, bx,
        p.ny_pad_r, r_pl);
  });
}

#else /* !__FFTW3 */

void cp2k_hpc_pw_xc_div_post_yz_fw_pack(int32_t, int32_t, int32_t, double,
                                         double *, const double *, double *,
                                         const double *, double *,
                                         const double *, const double *,
                                         const double *) {}
void cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm(int32_t, double *, const double *,
                                             const double *, double *, int32_t,
                                             double *, double *, double *) {}
void cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(int32_t, int32_t, double, double *,
                                             const double *, const double *) {}

#endif /* __FFTW3 */

} // extern "C"
