/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: BSD-3-Clause                                     */
/*----------------------------------------------------------------------------*/
/*  CP2K CPU Grid — Pure C++20 Factorized Collocate/Integrate Dispatch & ABI  */
/*  Orchestration, environment toggle, diagnostics, and C ABI entry points;   */
/*  pure compute kernels live in grid_cpu_factorized_kernels.hpp.             */
/*----------------------------------------------------------------------------*/
#include "../../common/cp2k_hpc_runtime.hpp"
#include "grid_cpu_factorized.h"
#include "grid_cpu_factorized_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iterator>

namespace {

using cp2k::grid::kColPlane;
using cp2k::grid::kCosetLx;
using cp2k::grid::kCosetLy;
using cp2k::grid::kCosetLz;
using cp2k::grid::kGridMcStride;
using cp2k::grid::kIntPlane;
using cp2k::grid::kMaxNcoset;
using cp2k::grid::kMcAdj;
using cp2k::grid::kMcFwd;
using cp2k::grid::kMcMaxL;
using cp2k::grid::kNcoset;
using cp2k::grid::kZ2xyCol;
using cp2k::grid::kZ2xyInt;

bool plane_enabled(int lp, int count, cp2k::hpc::GridPlaneCounters &stats) {
  const bool enabled = (grid_cpu_factorized_mode() & 4) != 0;
  const bool supported = lp >= 0 && lp < count;
  if (cp2k::hpc::diag_enabled()) [[unlikely]] {
    if (!enabled)
      stats.disabled.fetch_add(1, std::memory_order_relaxed);
    else if (!supported)
      stats.unsupported_lp.fetch_add(1, std::memory_order_relaxed);
    else
      stats.accelerated.fetch_add(1, std::memory_order_relaxed);
  }
  return enabled && supported;
}

}  // namespace

extern "C" {

int grid_cpu_factorized_mode(void) {
  static const int mode = [] {
    const int parsed = cp2k::hpc::parse_env_int("CP2K_HPC_GRID", 7);
    if (parsed <= 0)
      return 0;
    if (parsed == 1)
      return 7;
    return (parsed >= 10 ? parsed - 10 : parsed) & 7;
  }();
  return mode;
}

bool grid_cpu_factorized_cab_to_cxyz(int la_max, int la_min, int lb_max,
                                     int lb_min, double prefactor,
                                     const double ra[3], const double rb[3],
                                     const double rp[3], const double *cab,
                                     double *cxyz) {
  const bool mc_enabled = (grid_cpu_factorized_mode() & 1) != 0;
  if (!mc_enabled || la_max < 0 || lb_max < 0 || la_max > kMcMaxL ||
      lb_max > kMcMaxL) {
    if (mc_enabled && cp2k::hpc::diag_enabled()) [[unlikely]]
      cp2k::hpc::runtime_diag().grid_mc_fb_l.fetch_add(
          1, std::memory_order_relaxed);
    return false;
  }
  if (cp2k::hpc::diag_enabled()) [[unlikely]] {
    cp2k::hpc::runtime_diag().grid_mc_accel.fetch_add(
        1, std::memory_order_relaxed);
  }
  if (la_min > la_max || lb_min > lb_max)
    return true;
  if (la_max == 0 && lb_max == 0) {
    cxyz[0] += prefactor * cab[0];
    return true;
  }

  const int n1 = kNcoset[la_max + 1], n2 = kNcoset[lb_max + 1];
  const int i0 = (la_min > 0) ? kNcoset[la_min] : 0;
  const int j0 = (lb_min > 0) ? kNcoset[lb_min] : 0;
  const int lp = la_max + lb_max, lp1 = lp + 1, lp1_2 = lp1 * lp1;

  alignas(64) double buf1[kMaxNcoset * kGridMcStride];
  alignas(64) double buf2[kMaxNcoset * kGridMcStride];

  for (int j = 0; j < n2; ++j) {
    double *row = buf1 + j * kGridMcStride;
    const int first = j < j0 ? n1 : i0;
    std::fill_n(row, first, 0.0);
    std::copy_n(cab + j * n1 + first, n1 - first, row + first);
  }

  const double *after_b = buf1;
  if (lb_max >= 1) {
    kMcFwd[lb_max](buf1, buf2, n1, rp[0] - rb[0], rp[1] - rb[1], rp[2] - rb[2]);
    after_b = buf2;
  }

  constexpr int extent = 2 * kMcMaxL + 1;
  alignas(64) double cxyz_tmp[extent * extent * extent];
  std::fill_n(cxyz_tmp, lp1 * lp1_2, 0.0);

  if (la_max >= 1) {
    for (int i = 0; i < n1; ++i)
      for (int j = 0; j < n2; ++j)
        buf1[i * kGridMcStride + j] = after_b[j * kGridMcStride + i];
    kMcFwd[la_max](buf1, buf2, n2, rp[0] - ra[0], rp[1] - ra[1], rp[2] - ra[2]);
    int joff[kMaxNcoset];
    for (int j = 0; j < n2; ++j)
      joff[j] = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];
    for (int i = 0; i < n1; ++i) {
      const double *row = &buf2[i * kGridMcStride];
      const int ioff = kCosetLz[i] * lp1_2 + kCosetLy[i] * lp1 + kCosetLx[i];
      for (int j = 0; j < n2; ++j)
        cxyz_tmp[ioff + joff[j]] += row[j];
    }
  } else {
    for (int j = 0; j < n2; ++j) {
      const int joff = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];
      cxyz_tmp[joff] += after_b[j * kGridMcStride];
    }
  }

  for (int lz = 0; lz <= lp; ++lz)
    for (int ly = 0; ly <= lp - lz; ++ly) {
      const int base = lz * lp1_2 + ly * lp1;
      for (int lx = 0; lx <= lp - lz - ly; ++lx)
        cxyz[base + lx] += prefactor * cxyz_tmp[base + lx];
    }
  return true;
}

bool grid_cpu_factorized_cxyz_to_cab(int la_max, int la_min, int lb_max,
                                     int lb_min, double prefactor,
                                     const double ra[3], const double rb[3],
                                     const double rp[3], double *cab,
                                     const double *cxyz) {
  if (!(grid_cpu_factorized_mode() & 1) || la_max < 0 || lb_max < 0 ||
      la_max > kMcMaxL || lb_max > kMcMaxL)
    return false;
  if (la_min > la_max || lb_min > lb_max)
    return true;
  if (la_max == 0 && lb_max == 0) {
    cab[0] += prefactor * cxyz[0];
    return true;
  }

  const int n1 = kNcoset[la_max + 1], n2 = kNcoset[lb_max + 1];
  const int i0 = (la_min > 0) ? kNcoset[la_min] : 0;
  const int j0 = (lb_min > 0) ? kNcoset[lb_min] : 0;
  const int lp = la_max + lb_max, lp1 = lp + 1, lp1_2 = lp1 * lp1;

  alignas(64) double buf1[kMaxNcoset * kGridMcStride];
  alignas(64) double buf2[kMaxNcoset * kGridMcStride];
  int joff[kMaxNcoset];
  for (int j = 0; j < n2; ++j)
    joff[j] = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];

  if (la_max >= 1) {
    for (int i = 0; i < n1; ++i) {
      double *row = &buf1[i * kGridMcStride];
      const int ioff = kCosetLz[i] * lp1_2 + kCosetLy[i] * lp1 + kCosetLx[i];
      for (int j = 0; j < n2; ++j)
        row[j] = prefactor * cxyz[ioff + joff[j]];
    }
    kMcAdj[la_max](buf1, buf2, n2, rp[0] - ra[0], rp[1] - ra[1], rp[2] - ra[2]);
    for (int j = 0; j < n2; ++j)
      for (int i = 0; i < n1; ++i)
        buf1[j * kGridMcStride + i] = buf2[i * kGridMcStride + j];
  } else {
    for (int j = 0; j < n2; ++j)
      buf1[j * kGridMcStride] = prefactor * cxyz[joff[j]];
  }

  const double *out_b = buf1;
  if (lb_max >= 1) {
    kMcAdj[lb_max](buf1, buf2, n1, rp[0] - rb[0], rp[1] - rb[1], rp[2] - rb[2]);
    out_b = buf2;
  }

  for (int j = j0; j < n2; ++j) {
    const double *src = &out_b[j * kGridMcStride];
    double *dst = &cab[j * n1];
    for (int i = i0; i < n1; ++i)
      dst[i] += src[i];
  }
  return true;
}

bool grid_cpu_factorized_cxyz_to_cxy_col(int lp, int k1_off, int k2_off,
                                         int pol_stride, const double *polz,
                                         const double *cxyz, double *cxy) {
  if (!(grid_cpu_factorized_mode() & 2) || lp < 0 || lp >= std::ssize(kZ2xyCol))
    return false;
  kZ2xyCol[lp](polz, k1_off, k2_off, pol_stride, cxyz, cxy);
  return true;
}

bool grid_cpu_factorized_cxy_to_cxyz_int(int lp, int k1_off, int k2_off,
                                         int pol_stride, const double *polz,
                                         const double *cxy, double *cxyz) {
  if (!(grid_cpu_factorized_mode() & 2) || lp < 0 || lp >= std::ssize(kZ2xyInt))
    return false;
  kZ2xyInt[lp](polz, k1_off, k2_off, pol_stride, cxy, cxyz);
  return true;
}

bool grid_cpu_factorized_plane_col(int lp, const double *cxy, const double *polx,
                                   const double *poly, const int *mapx,
                                   const int *mapy, const int *secx,
                                   const int *sb_lb, int jstart, int cmax,
                                   int pol_stride, int nx, int64_t p0_off,
                                   int64_t p1_off, double *grid) {
  if (!plane_enabled(lp, std::ssize(kColPlane),
                     cp2k::hpc::runtime_diag().grid_col))
    return false;
  kColPlane[lp](cxy, polx, poly, mapx, mapy, secx, sb_lb, jstart, cmax,
                pol_stride, nx, p0_off, p1_off, grid);
  return true;
}

bool grid_cpu_factorized_plane_int(int lp, const double *polx,
                                   const double *poly, const int *mapx,
                                   const int *mapy, const int *secx,
                                   const int *sb_lb, int jstart, int cmax,
                                   int pol_stride, int nx, int64_t p0_off,
                                   int64_t p1_off, const double *grid,
                                   double *cxy) {
  if (!plane_enabled(lp, std::ssize(kIntPlane),
                     cp2k::hpc::runtime_diag().grid_int))
    return false;
  kIntPlane[lp](polx, poly, mapx, mapy, secx, sb_lb, jstart, cmax,
                pol_stride, nx, p0_off, p1_off, grid, cxy);
  return true;
}

}  // extern "C"
