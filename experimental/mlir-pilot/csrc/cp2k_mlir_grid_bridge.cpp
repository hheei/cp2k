/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 4 (Grid Collocate/Integrate) Modern C++20 Bridge */
/*  Zero heap allocations, constexpr LUTs, fixed stack scratch (zero VLAs).   */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_grid.h"
#include "cp2k_mlir_runtime.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int kMcStride = 64;
constexpr int kMcMaxL = 4;
constexpr int kMaxNcoset = 35;
constexpr int kZ2xyMaxLp = 6;
constexpr int kColFusedMaxLp = 5;
constexpr int kIntFusedMaxLp = 6;

using mc_fn_t = void (*)(const double *, double *, int64_t, double, double,
                         double);
using z2xy_fn_t = void (*)(const double *, int64_t, int64_t, int64_t,
                           const double *, double *);
using col_plane_fn_t = void (*)(const double *, const double *, const double *,
                                const int32_t *, const int32_t *,
                                const int32_t *, const int32_t *, int64_t,
                                int64_t, int64_t, int64_t, int64_t, int64_t,
                                double *);
using int_plane_fn_t = void (*)(const double *, const double *, const int32_t *,
                                const int32_t *, const int32_t *,
                                const int32_t *, int64_t, int64_t, int64_t,
                                int64_t, int64_t, int64_t, const double *,
                                double *);

extern "C" {
#define DECL_MC(L)                                                             \
  void mlir_grid_move_center_l##L##_fwd(const double *, double *, int64_t,     \
                                        double, double, double);               \
  void mlir_grid_move_center_l##L##_adj(const double *, double *, int64_t,     \
                                        double, double, double)
DECL_MC(1); DECL_MC(2); DECL_MC(3); DECL_MC(4);
#undef DECL_MC

#define DECL_Z2XY(LP)                                                          \
  void mlir_grid_cxyz_to_cxy_col_lp##LP(const double *, int64_t, int64_t,      \
                                        int64_t, const double *, double *);    \
  void mlir_grid_cxy_to_cxyz_int_lp##LP(const double *, int64_t, int64_t,      \
                                        int64_t, const double *, double *)
DECL_Z2XY(0); DECL_Z2XY(1); DECL_Z2XY(2); DECL_Z2XY(3);
DECL_Z2XY(4); DECL_Z2XY(5); DECL_Z2XY(6);
#undef DECL_Z2XY

#define DECL_COL(LP)                                                           \
  void mlir_grid_plane_col_lp##LP(const double *, const double *,              \
                                  const double *, const int32_t *,             \
                                  const int32_t *, const int32_t *,            \
                                  const int32_t *, int64_t, int64_t, int64_t,  \
                                  int64_t, int64_t, int64_t, double *)
DECL_COL(0); DECL_COL(1); DECL_COL(2); DECL_COL(3); DECL_COL(4); DECL_COL(5);
#undef DECL_COL

#define DECL_INT(LP)                                                           \
  void mlir_grid_plane_int_lp##LP(const double *, const double *,              \
                                  const int32_t *, const int32_t *,            \
                                  const int32_t *, const int32_t *, int64_t,   \
                                  int64_t, int64_t, int64_t, int64_t, int64_t, \
                                  const double *, double *)
DECL_INT(0); DECL_INT(1); DECL_INT(2); DECL_INT(3);
DECL_INT(4); DECL_INT(5); DECL_INT(6);
#undef DECL_INT
}

constexpr std::array<mc_fn_t, kMcMaxL + 1> kMcFwd = {
    nullptr, mlir_grid_move_center_l1_fwd, mlir_grid_move_center_l2_fwd,
    mlir_grid_move_center_l3_fwd, mlir_grid_move_center_l4_fwd};
constexpr std::array<mc_fn_t, kMcMaxL + 1> kMcAdj = {
    nullptr, mlir_grid_move_center_l1_adj, mlir_grid_move_center_l2_adj,
    mlir_grid_move_center_l3_adj, mlir_grid_move_center_l4_adj};
constexpr std::array<z2xy_fn_t, kZ2xyMaxLp + 1> kZ2xyCol = {
    mlir_grid_cxyz_to_cxy_col_lp0, mlir_grid_cxyz_to_cxy_col_lp1,
    mlir_grid_cxyz_to_cxy_col_lp2, mlir_grid_cxyz_to_cxy_col_lp3,
    mlir_grid_cxyz_to_cxy_col_lp4, mlir_grid_cxyz_to_cxy_col_lp5,
    mlir_grid_cxyz_to_cxy_col_lp6};
constexpr std::array<z2xy_fn_t, kZ2xyMaxLp + 1> kZ2xyInt = {
    mlir_grid_cxy_to_cxyz_int_lp0, mlir_grid_cxy_to_cxyz_int_lp1,
    mlir_grid_cxy_to_cxyz_int_lp2, mlir_grid_cxy_to_cxyz_int_lp3,
    mlir_grid_cxy_to_cxyz_int_lp4, mlir_grid_cxy_to_cxyz_int_lp5,
    mlir_grid_cxy_to_cxyz_int_lp6};
constexpr std::array<col_plane_fn_t, kColFusedMaxLp + 1> kColPlane = {
    mlir_grid_plane_col_lp0, mlir_grid_plane_col_lp1, mlir_grid_plane_col_lp2,
    mlir_grid_plane_col_lp3, mlir_grid_plane_col_lp4, mlir_grid_plane_col_lp5};
constexpr std::array<int_plane_fn_t, kIntFusedMaxLp + 1> kIntPlane = {
    mlir_grid_plane_int_lp0, mlir_grid_plane_int_lp1, mlir_grid_plane_int_lp2,
    mlir_grid_plane_int_lp3, mlir_grid_plane_int_lp4, mlir_grid_plane_int_lp5,
    mlir_grid_plane_int_lp6};

constexpr std::array<int, 6> kNcoset = {0, 1, 4, 10, 20, 35};
constexpr std::array<uint8_t, kMaxNcoset> kCosetLx = {
    0, 1, 0, 0, 2, 1, 1, 0, 0, 0, 3, 2, 2, 1, 1, 1, 0, 0,
    0, 0, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0};
constexpr std::array<uint8_t, kMaxNcoset> kCosetLy = {
    0, 0, 1, 0, 0, 1, 0, 2, 1, 0, 0, 1, 0, 2, 1, 0, 3, 2,
    1, 0, 0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0};
constexpr std::array<uint8_t, kMaxNcoset> kCosetLz = {
    0, 0, 0, 1, 0, 0, 1, 0, 1, 2, 0, 0, 1, 0, 1, 2, 0, 1,
    2, 3, 0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4};

std::atomic<int> g_grid_mode{-1};

} // namespace

extern "C" {

int cp2k_mlir_grid_mode(void) {
  int v = g_grid_mode.load(std::memory_order_relaxed);
  if (v < 0) {
    const int parsed = cp2k::mlir::parse_env_int("CP2K_MLIR_GRID", 7);
    if (parsed == 1)
      v = 7;
    else if (parsed >= 10)
      v = parsed - 10;
    else
      v = parsed;
    g_grid_mode.store(v, std::memory_order_relaxed);
  }
  return v;
}

bool cp2k_mlir_grid_cab_to_cxyz(int la_max, int la_min, int lb_max, int lb_min,
                                double prefactor, const double ra[3],
                                const double rb[3], const double rp[3],
                                const double *cab, double *cxyz) {
  if (!(cp2k_mlir_grid_mode() & 1) || la_max < 0 || lb_max < 0 ||
      la_max > kMcMaxL || lb_max > kMcMaxL)
    return false;
  if (la_min > la_max || lb_min > lb_max) return true;
  if (la_max == 0 && lb_max == 0) {
    cxyz[0] += prefactor * cab[0];
    return true;
  }

  const int n1 = kNcoset[la_max + 1], n2 = kNcoset[lb_max + 1];
  const int i0 = (la_min > 0) ? kNcoset[la_min] : 0;
  const int j0 = (lb_min > 0) ? kNcoset[lb_min] : 0;
  const int lp = la_max + lb_max, lp1 = lp + 1, lp1_2 = lp1 * lp1;

  alignas(64) double buf1[kMaxNcoset * kMcStride];
  alignas(64) double buf2[kMaxNcoset * kMcStride];

  if (i0 == 0 && j0 == 0) {
    for (int j = 0; j < n2; ++j)
      std::memcpy(&buf1[j * kMcStride], &cab[j * n1],
                  static_cast<size_t>(n1) * sizeof(double));
  } else {
    for (int j = 0; j < j0; ++j)
      std::memset(&buf1[j * kMcStride], 0,
                  static_cast<size_t>(n1) * sizeof(double));
    for (int j = j0; j < n2; ++j) {
      if (i0 > 0)
        std::memset(&buf1[j * kMcStride], 0,
                    static_cast<size_t>(i0) * sizeof(double));
      std::memcpy(&buf1[j * kMcStride + i0], &cab[j * n1 + i0],
                  static_cast<size_t>(n1 - i0) * sizeof(double));
    }
  }

  const double *after_b = buf1;
  if (lb_max >= 1) {
    kMcFwd[lb_max](buf1, buf2, n1, rp[0] - rb[0], rp[1] - rb[1], rp[2] - rb[2]);
    after_b = buf2;
  }

  alignas(64) double cxyz_tmp[9 * 9 * 9];
  std::memset(cxyz_tmp, 0, static_cast<size_t>(lp1 * lp1_2) * sizeof(double));

  if (la_max >= 1) {
    for (int i = 0; i < n1; ++i)
      for (int j = 0; j < n2; ++j)
        buf1[i * kMcStride + j] = after_b[j * kMcStride + i];
    kMcFwd[la_max](buf1, buf2, n2, rp[0] - ra[0], rp[1] - ra[1], rp[2] - ra[2]);
    int joff[kMaxNcoset];
    for (int j = 0; j < n2; ++j)
      joff[j] = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];
    for (int i = 0; i < n1; ++i) {
      const double *row = &buf2[i * kMcStride];
      const int ioff = kCosetLz[i] * lp1_2 + kCosetLy[i] * lp1 + kCosetLx[i];
      for (int j = 0; j < n2; ++j) cxyz_tmp[ioff + joff[j]] += row[j];
    }
  } else {
    for (int j = 0; j < n2; ++j) {
      const int joff = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];
      cxyz_tmp[joff] += after_b[j * kMcStride];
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

bool cp2k_mlir_grid_cxyz_to_cab(int la_max, int la_min, int lb_max, int lb_min,
                                double prefactor, const double ra[3],
                                const double rb[3], const double rp[3],
                                double *cab, const double *cxyz) {
  if (!(cp2k_mlir_grid_mode() & 1) || la_max < 0 || lb_max < 0 ||
      la_max > kMcMaxL || lb_max > kMcMaxL)
    return false;
  if (la_min > la_max || lb_min > lb_max) return true;
  if (la_max == 0 && lb_max == 0) {
    cab[0] += prefactor * cxyz[0];
    return true;
  }

  const int n1 = kNcoset[la_max + 1], n2 = kNcoset[lb_max + 1];
  const int i0 = (la_min > 0) ? kNcoset[la_min] : 0;
  const int j0 = (lb_min > 0) ? kNcoset[lb_min] : 0;
  const int lp = la_max + lb_max, lp1 = lp + 1, lp1_2 = lp1 * lp1;

  alignas(64) double buf1[kMaxNcoset * kMcStride];
  alignas(64) double buf2[kMaxNcoset * kMcStride];
  int joff[kMaxNcoset];
  for (int j = 0; j < n2; ++j)
    joff[j] = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];

  if (la_max >= 1) {
    for (int i = 0; i < n1; ++i) {
      double *row = &buf1[i * kMcStride];
      const int ioff = kCosetLz[i] * lp1_2 + kCosetLy[i] * lp1 + kCosetLx[i];
      for (int j = 0; j < n2; ++j) row[j] = prefactor * cxyz[ioff + joff[j]];
    }
    kMcAdj[la_max](buf1, buf2, n2, rp[0] - ra[0], rp[1] - ra[1], rp[2] - ra[2]);
    for (int j = 0; j < n2; ++j)
      for (int i = 0; i < n1; ++i)
        buf1[j * kMcStride + i] = buf2[i * kMcStride + j];
  } else {
    for (int j = 0; j < n2; ++j) buf1[j * kMcStride] = prefactor * cxyz[joff[j]];
  }

  const double *out_b = buf1;
  if (lb_max >= 1) {
    kMcAdj[lb_max](buf1, buf2, n1, rp[0] - rb[0], rp[1] - rb[1], rp[2] - rb[2]);
    out_b = buf2;
  }

  for (int j = j0; j < n2; ++j) {
    const double *src = &out_b[j * kMcStride];
    double *dst = &cab[j * n1];
    for (int i = i0; i < n1; ++i) dst[i] += src[i];
  }
  return true;
}

bool cp2k_mlir_grid_cxyz_to_cxy_col(int lp, int k1_off, int k2_off,
                                    int pol_stride, const double *polz,
                                    const double *cxyz, double *cxy) {
  if (!(cp2k_mlir_grid_mode() & 2) || lp < 0 || lp > kZ2xyMaxLp) return false;
  kZ2xyCol[lp](polz, k1_off, k2_off, pol_stride, cxyz, cxy);
  return true;
}

bool cp2k_mlir_grid_cxy_to_cxyz_int(int lp, int k1_off, int k2_off,
                                    int pol_stride, const double *polz,
                                    const double *cxy, double *cxyz) {
  if (!(cp2k_mlir_grid_mode() & 2) || lp < 0 || lp > kZ2xyMaxLp) return false;
  kZ2xyInt[lp](polz, k1_off, k2_off, pol_stride, cxy, cxyz);
  return true;
}

bool cp2k_mlir_grid_plane_col(int lp, const double *cxy, const double *polx,
                              const double *poly, const int *mapx,
                              const int *mapy, const int *secx,
                              const int *sb_lb, int jstart, int cmax,
                              int pol_stride, int nx, int64_t p0_off,
                              int64_t p1_off, double *grid) {
  static_assert(sizeof(int) == sizeof(int32_t), "CP2K int must be 32-bit");
  if (!(cp2k_mlir_grid_mode() & 4) || lp < 0 || lp > kColFusedMaxLp)
    return false;
  kColPlane[lp](cxy, polx, poly, reinterpret_cast<const int32_t *>(mapx),
                reinterpret_cast<const int32_t *>(mapy),
                reinterpret_cast<const int32_t *>(secx),
                reinterpret_cast<const int32_t *>(sb_lb), jstart, cmax,
                pol_stride, nx, p0_off, p1_off, grid);
  return true;
}

bool cp2k_mlir_grid_plane_int(int lp, const double *polx, const double *poly,
                              const int *mapx, const int *mapy, const int *secx,
                              const int *sb_lb, int jstart, int cmax,
                              int pol_stride, int nx, int64_t p0_off,
                              int64_t p1_off, const double *grid, double *cxy) {
  static_assert(sizeof(int) == sizeof(int32_t), "CP2K int must be 32-bit");
  if (!(cp2k_mlir_grid_mode() & 4) || lp < 0 || lp > kIntFusedMaxLp)
    return false;
  kIntPlane[lp](polx, poly, reinterpret_cast<const int32_t *>(mapx),
                reinterpret_cast<const int32_t *>(mapy),
                reinterpret_cast<const int32_t *>(secx),
                reinterpret_cast<const int32_t *>(sb_lb), jstart, cmax,
                pol_stride, nx, p0_off, p1_off, grid, cxy);
  return true;
}

} // extern "C"
