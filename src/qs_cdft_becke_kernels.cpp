/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Spatial-Pruned Becke CDFT Weight & Zero-OOM Streaming Kernels  */
/*----------------------------------------------------------------------------*/
#include "qs_cdft_becke_kernels.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline constexpr int kTile = 8;
inline constexpr double kGradTh = 1.0e-8;
inline constexpr double kWeightSumTol = 1.0e-6;

inline bool checked_mul(size_t a, size_t b, size_t &out) noexcept {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    return false;
  }
  out = a * b;
  return true;
}

inline bool validate_common_args(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const double *coords, const double *cutoffs, int32_t adjust,
    const double *aij, int32_t ncatom, const int32_t *catoms, int32_t ngroup,
    const int32_t *group_offsets, const int32_t *group_atoms,
    const double *group_coeffs) noexcept {
  if (natom <= 0 || ngroup <= 0 || ncatom < 0 || bo_lo == nullptr ||
      bo_hi == nullptr || dr == nullptr || shift == nullptr ||
      cell_diag == nullptr || coords == nullptr || cutoffs == nullptr ||
      group_offsets == nullptr) {
    return false;
  }
  if ((ncatom > 0 && catoms == nullptr) || (adjust != 0 && aij == nullptr)) {
    return false;
  }
  for (int d = 0; d < 3; ++d) {
    if (!(cell_diag[d] > 0.0)) {
      return false;
    }
  }
  if (group_offsets[0] != 0) {
    return false;
  }
  for (int32_t g = 0; g < ngroup; ++g) {
    if (group_offsets[g + 1] < group_offsets[g]) {
      return false;
    }
  }
  const int32_t tot_g = group_offsets[ngroup];
  if (tot_g > 0 && (group_atoms == nullptr || group_coeffs == nullptr)) {
    return false;
  }
  for (int32_t p = 0; p < tot_g; ++p) {
    if (group_atoms[p] < 1 || group_atoms[p] > natom) {
      return false;
    }
  }
  for (int32_t c = 0; c < ncatom; ++c) {
    if (catoms[c] < 1 || catoms[c] > natom) {
      return false;
    }
  }
  size_t nn = 0, gn = 0, gnt = 0, total_out = 0;
  if (!checked_mul(static_cast<size_t>(natom), static_cast<size_t>(natom), nn) ||
      !checked_mul(static_cast<size_t>(ngroup), static_cast<size_t>(natom),
                   gn) ||
      !checked_mul(gn, static_cast<size_t>(kTile), gnt) ||
      !checked_mul(gn, static_cast<size_t>(3), total_out)) {
    return false;
  }
  (void)nn;
  (void)gnt;
  (void)total_out;
  return true;
}

inline double wrap_coord(double r, double L) noexcept {
  return r - std::floor(r / L) * L - 0.5 * L;
}

inline double anint_f64(double x) noexcept {
  return std::trunc(x + std::copysign(0x1.fffffffffffffp-2, x));
}

inline double min_img(double d, double L, double inv_L) noexcept {
  return d - anint_f64(d * inv_L) * L;
}

[[gnu::always_inline]] inline double select_f64(bool cond, double a,
                                                double b) noexcept {
  const uint64_t m = -static_cast<uint64_t>(cond);
  return std::bit_cast<double>((std::bit_cast<uint64_t>(a) & m) |
                               (std::bit_cast<uint64_t>(b) & ~m));
}

// Branchless single-vdivpd safe evaluation of w / s matching kGradTh clamp.
[[gnu::always_inline]] inline double safe_w_div_s(double w, double s) noexcept {
  const bool small = (std::abs(s) <= kGradTh);
  const double sa = s + select_f64(small, kGradTh, 0.0);
  const bool nz = (sa != 0.0);
  return select_f64(nz, w, 0.0) / select_f64(nz, sa, 1.0);
}

struct BeckeSystem {
  int32_t natom = 0;
  int32_t ncatom = 0;
  int32_t ngroup = 0;
  bool adjust = false;
  bool should_skip = false;
  bool all_cutoffs_gt_gradth = true;
  double L[3]{};
  double inv_L[3]{};
  double dr[3]{};
  double shift[3]{};
  int32_t bo_lo[3]{};
  int32_t bo_hi[3]{};
  int32_t perd[3]{};
  int64_t nx = 0;
  int64_t ny = 0;
  int64_t nz = 0;

  std::vector<double> rx, ry, rz;
  std::vector<double> cutoffs, cutoffs2;
  std::vector<uint8_t> is_constraint;
  std::vector<int32_t> catoms0;        // 0-based
  std::vector<double> group_coeff_mat; // [ngroup * natom]
  std::vector<double> inv_R12;         // [natom * natom]
  std::vector<double> drx, dry, drz;   // pv * inv_R12_3 [natom * natom]
  std::vector<double> aij;             // [natom * natom] row-major (i*natom + j)
};

BeckeSystem build_system(int32_t natom, const int32_t bo_lo[3],
                         const int32_t bo_hi[3], const double dr[3],
                         const double shift[3], const double cell_diag[3],
                         const int32_t perd[3], const double *coords,
                         const double *cutoffs, int32_t adjust,
                         const double *aij_fort, int32_t should_skip,
                         int32_t ncatom, const int32_t *catoms,
                         int32_t ngroup, const int32_t *group_offsets,
                         const int32_t *group_atoms, const double *group_coeffs,
                         bool for_force) {
  BeckeSystem sys;
  sys.natom = natom;
  sys.ncatom = ncatom;
  sys.ngroup = ngroup;
  sys.adjust = (adjust != 0);
  sys.should_skip = (should_skip != 0);
  for (int d = 0; d < 3; ++d) {
    sys.L[d] = cell_diag[d];
    sys.inv_L[d] = (cell_diag[d] > 0.0) ? (1.0 / cell_diag[d]) : 0.0;
    sys.dr[d] = dr[d];
    sys.shift[d] = shift[d];
    sys.bo_lo[d] = bo_lo[d];
    sys.bo_hi[d] = bo_hi[d];
    sys.perd[d] = (perd != nullptr) ? perd[d] : 1;
  }
  sys.nx = static_cast<int64_t>(bo_hi[0]) - bo_lo[0] + 1;
  sys.ny = static_cast<int64_t>(bo_hi[1]) - bo_lo[1] + 1;
  sys.nz = static_cast<int64_t>(bo_hi[2]) - bo_lo[2] + 1;

  sys.rx.resize(natom);
  sys.ry.resize(natom);
  sys.rz.resize(natom);
  sys.cutoffs.resize(natom);
  sys.cutoffs2.resize(natom);
  for (int32_t i = 0; i < natom; ++i) {
    sys.rx[i] = wrap_coord(coords[3 * i + 0], sys.L[0]);
    sys.ry[i] = wrap_coord(coords[3 * i + 1], sys.L[1]);
    sys.rz[i] = wrap_coord(coords[3 * i + 2], sys.L[2]);
    const double c = cutoffs[i];
    sys.cutoffs[i] = c;
    if (!(c > kGradTh)) {
      sys.all_cutoffs_gt_gradth = false;
    }
    const double c_pad = (c >= 0.0) ? (c + 1.0e-9 * (1.0 + c)) : -1.0;
    sys.cutoffs2[i] = (c >= 0.0) ? (c_pad * c_pad) : -1.0;
  }

  sys.is_constraint.assign(natom, 0);
  sys.catoms0.resize(ncatom);
  for (int32_t i = 0; i < ncatom; ++i) {
    const int32_t a = catoms[i] - 1;
    sys.catoms0[i] = a;
    if (a >= 0 && a < natom) {
      sys.is_constraint[a] = 1;
    }
  }

  sys.group_coeff_mat.assign(static_cast<size_t>(ngroup) * natom, 0.0);
  for (int32_t g = 0; g < ngroup; ++g) {
    const int32_t b = group_offsets[g];
    const int32_t e = group_offsets[g + 1];
    double *dst = sys.group_coeff_mat.data() + static_cast<size_t>(g) * natom;
    for (int32_t p = b; p < e; ++p) {
      const int32_t a = group_atoms[p] - 1;
      if (a >= 0 && a < natom) {
        dst[a] += group_coeffs[p];
      }
    }
  }

  const size_t nn = static_cast<size_t>(natom) * natom;
  sys.inv_R12.assign(nn, 0.0);
  if (for_force) {
    sys.drx.assign(nn, 0.0);
    sys.dry.assign(nn, 0.0);
    sys.drz.assign(nn, 0.0);
  }
  if (sys.adjust && aij_fort != nullptr) {
    sys.aij.assign(nn, 0.0);
  }

  for (int32_t i = 0; i < natom; ++i) {
    for (int32_t j = i + 1; j < natom; ++j) {
      const double dx = min_img(sys.rx[i] - sys.rx[j], sys.L[0], sys.inv_L[0]);
      const double dy = min_img(sys.ry[i] - sys.ry[j], sys.L[1], sys.inv_L[1]);
      const double dz = min_img(sys.rz[i] - sys.rz[j], sys.L[2], sys.inv_L[2]);
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r12 = std::sqrt(r2);
      const double inv_r = (r12 > 0.0) ? (1.0 / r12) : 0.0;
      const size_t ij = static_cast<size_t>(i) * natom + j;
      const size_t ji = static_cast<size_t>(j) * natom + i;
      sys.inv_R12[ij] = inv_r;
      sys.inv_R12[ji] = inv_r;
      if (for_force) {
        const double inv_r3 = (r12 > 0.0) ? (1.0 / (r12 * r2)) : 0.0;
        const double vx = dx * inv_r3;
        const double vy = dy * inv_r3;
        const double vz = dz * inv_r3;
        sys.drx[ij] = vx;
        sys.drx[ji] = -vx;
        sys.dry[ij] = vy;
        sys.dry[ji] = -vy;
        sys.drz[ij] = vz;
        sys.drz[ji] = -vz;
      }
      if (sys.adjust && aij_fort != nullptr) {
        const double v = aij_fort[static_cast<size_t>(i) +
                                  static_cast<size_t>(j) * natom];
        sys.aij[ij] = v;
        sys.aij[ji] = -v;
      }
    }
  }
  return sys;
}

struct ThreadWorkspace {
  std::vector<double> dy_line;      // [natom]
  std::vector<double> dz_line;      // [natom]
  std::vector<double> dyz2_line;    // [natom]
  std::vector<int32_t> line_atoms;  // [natom]
  std::vector<double> d_tile;       // [natom * kTile]
  std::vector<double> d_raw_tile;   // [natom * kTile] only if any cutoff <= kGradTh
  std::vector<double> inv_d_tile;   // [natom * kTile] (for_force)
  std::vector<double> dx_tile;      // [natom * kTile] (for_force)
  std::vector<int32_t> act_atoms;   // [natom] strictly sorted
  std::vector<int32_t> inact_atoms; // [natom] complementary atom indices
  std::vector<int32_t> atom_to_act; // [natom] (-1 if inactive)
  std::vector<int32_t> nz_act;      // [natom] active indices with beta != 0
  std::vector<uint8_t> act_nz;      // [natom]
  std::vector<double> P;            // [natom * kTile]
  std::vector<double> beta;         // [natom * ngroup * kTile]
  std::vector<double> sumP;         // [kTile]
  std::vector<double> sumG;         // [ngroup * kTile]
  std::vector<double> rho_g;        // [ngroup * kTile]
  std::vector<double> f_loc;        // [ngroup * 3 * natom]
  std::vector<double> q_loc;        // [nspins * ncatom]
  std::vector<int32_t> act_catom_c; // [ncatom]
  std::vector<int32_t> act_catom_ia;// [ncatom]
  std::vector<uint32_t> cache_idx;
  std::vector<uint32_t> cache_catom;
  std::vector<double> cache_w;

  void init(int32_t natom, int32_t ngroup, int32_t ncatom, int32_t nspins,
            bool for_force, bool for_charges, bool need_d_raw,
            bool build_cache = false) {
    const size_t nt = static_cast<size_t>(natom) * kTile;
    dy_line.resize(natom);
    dz_line.resize(natom);
    dyz2_line.resize(natom);
    line_atoms.resize(natom);
    d_tile.resize(nt);
    act_atoms.resize(natom);
    inact_atoms.resize(natom);
    atom_to_act.assign(natom, -1);
    P.resize(nt);
    sumP.resize(kTile);
    if (!for_charges) {
      sumG.resize(static_cast<size_t>(ngroup) * kTile);
    }
    if (for_force) {
      if (need_d_raw) {
        d_raw_tile.resize(nt);
      }
      inv_d_tile.resize(nt);
      dx_tile.resize(nt);
      nz_act.resize(natom);
      act_nz.resize(natom);
      beta.resize(nt * static_cast<size_t>(ngroup));
      rho_g.resize(static_cast<size_t>(ngroup) * kTile);
      f_loc.assign(static_cast<size_t>(ngroup) * 3 * natom, 0.0);
    }
    if (for_charges && ncatom > 0) {
      q_loc.assign(static_cast<size_t>(nspins) * ncatom, 0.0);
    }
    if (build_cache && ncatom > 0) {
      act_catom_c.resize(ncatom);
      act_catom_ia.resize(ncatom);
    }
  }
};

inline int32_t precompute_line_yz(const BeckeSystem &sys, int64_t iy, int64_t iz,
                                  ThreadWorkspace &ws,
                                  bool &any_line_c) noexcept {
  const double gy =
      static_cast<double>(sys.bo_lo[1] + iy) * sys.dr[1] + sys.shift[1];
  const double gz =
      static_cast<double>(sys.bo_lo[2] + iz) * sys.dr[2] + sys.shift[2];
  const int32_t natom = sys.natom;
  const double Ly = sys.L[1], inv_Ly = sys.inv_L[1];
  const double Lz = sys.L[2], inv_Lz = sys.inv_L[2];
  int32_t n_line = 0;
  bool c_line = false;
  for (int32_t a = 0; a < natom; ++a) {
    ws.atom_to_act[a] = -1;
    const double dy = min_img(sys.ry[a] - gy, Ly, inv_Ly);
    const double dz = min_img(sys.rz[a] - gz, Lz, inv_Lz);
    const double dyz2 = dy * dy + dz * dz;
    ws.dy_line[a] = dy;
    ws.dz_line[a] = dz;
    ws.dyz2_line[a] = dyz2;
    if (dyz2 <= sys.cutoffs2[a]) {
      ws.line_atoms[n_line++] = a;
      if (sys.is_constraint[a]) {
        c_line = true;
      }
    }
  }
  any_line_c = c_line;
  return n_line;
}

inline int32_t filter_tile_atoms(const BeckeSystem &sys, int64_t x_beg,
                                  int32_t len, int32_t n_line,
                                  ThreadWorkspace &ws,
                                  bool &any_constraint_act) noexcept {
  const double gx0 =
      static_cast<double>(sys.bo_lo[0] + x_beg) * sys.dr[0] + sys.shift[0];
  const double hx = 0.5 * static_cast<double>(len - 1) * sys.dr[0];
  const double gx_mid = gx0 + hx;
  const double half_Lx = 0.5 * sys.L[0];
  const bool span_fits_Lx = (hx < half_Lx);

  int32_t n_act = 0;
  bool c_act = false;
  for (int32_t il = 0; il < n_line; ++il) {
    const int32_t a = ws.line_atoms[il];
    ws.atom_to_act[a] = -1;
    const double dyz2 = ws.dyz2_line[a];
    double dx_lo = 0.0;
    if (span_fits_Lx) {
      const double dxm =
          std::abs(min_img(sys.rx[a] - gx_mid, sys.L[0], sys.inv_L[0]));
      dx_lo = (dxm > hx) ? (dxm - hx) : 0.0;
    }
    if (dx_lo * dx_lo + dyz2 <= sys.cutoffs2[a]) {
      ws.atom_to_act[a] = n_act;
      ws.act_atoms[n_act++] = a;
      if (sys.is_constraint[a]) {
        c_act = true;
      }
    }
  }
  any_constraint_act = c_act;
  return n_act;
}

inline int32_t build_inact_list(int32_t natom, int32_t n_act,
                                const int32_t *__restrict__ act_atoms,
                                int32_t *__restrict__ inact_atoms) noexcept {
  int32_t n_inact = 0;
  int32_t ia = 0;
  for (int32_t j = 0; j < natom; ++j) {
    if (ia < n_act && act_atoms[ia] == j) {
      ++ia;
    } else {
      inact_atoms[n_inact++] = j;
    }
  }
  return n_inact;
}

template <bool ForForce>
inline void compute_tile_distances(const BeckeSystem &sys, int64_t x_beg,
                                   int32_t len, ThreadWorkspace &ws) noexcept {
  alignas(64) double gx[kTile];
  for (int32_t k = 0; k < len; ++k) {
    gx[k] = static_cast<double>(sys.bo_lo[0] + x_beg + k) * sys.dr[0] +
            sys.shift[0];
  }
  const int32_t natom = sys.natom;
  const double Lx = sys.L[0], inv_Lx = sys.inv_L[0];
  const bool store_raw = ForForce && !sys.all_cutoffs_gt_gradth;
  for (int32_t a = 0; a < natom; ++a) {
    const double rxa = sys.rx[a];
    const double dyz2 = ws.dyz2_line[a];
    double *__restrict__ dt = ws.d_tile.data() + static_cast<size_t>(a) * kTile;
    if constexpr (ForForce) {
      double *__restrict__ idt =
          ws.inv_d_tile.data() + static_cast<size_t>(a) * kTile;
      double *__restrict__ dxt =
          ws.dx_tile.data() + static_cast<size_t>(a) * kTile;
      double *__restrict__ drt =
          store_raw ? (ws.d_raw_tile.data() + static_cast<size_t>(a) * kTile)
                    : nullptr;
      for (int32_t k = 0; k < len; ++k) {
        const double dx = min_img(rxa - gx[k], Lx, inv_Lx);
        const double d = std::sqrt(dx * dx + dyz2);
        if (store_raw) {
          drt[k] = d;
        }
        const double dc = (d <= kGradTh) ? kGradTh : d;
        dt[k] = dc;
        idt[k] = 1.0 / dc;
        dxt[k] = dx;
      }
    } else {
      for (int32_t k = 0; k < len; ++k) {
        const double dx = min_img(rxa - gx[k], Lx, inv_Lx);
        dt[k] = std::sqrt(dx * dx + dyz2);
      }
    }
  }
}

template <bool Adjust, bool ForForce>
inline void eval_becke_product_tile(const BeckeSystem &sys, int32_t n_act,
                                    int32_t n_inact, int32_t len,
                                    ThreadWorkspace &ws) noexcept {
  const int32_t natom = sys.natom;
  const double *__restrict__ dist_src =
      (ForForce && !sys.all_cutoffs_gt_gradth) ? ws.d_raw_tile.data()
                                               : ws.d_tile.data();

  for (int32_t ia = 0; ia < n_act; ++ia) {
    const int32_t i = ws.act_atoms[ia];
    const double ci = sys.cutoffs[i];
    const double *__restrict__ di = dist_src + static_cast<size_t>(i) * kTile;
    double *__restrict__ Pi = ws.P.data() + static_cast<size_t>(ia) * kTile;
    for (int32_t k = 0; k < len; ++k) {
      Pi[k] = (di[k] <= ci) ? 1.0 : 0.0;
    }
  }

  const double *__restrict__ inv_R12 = sys.inv_R12.data();
  const double *__restrict__ aij_all = sys.aij.data();

  for (int32_t ia = 0; ia < n_act; ++ia) {
    const int32_t i = ws.act_atoms[ia];
    const double *__restrict__ di =
        ws.d_tile.data() + static_cast<size_t>(i) * kTile;
    double *__restrict__ Pi = ws.P.data() + static_cast<size_t>(ia) * kTile;
    const size_t row_i = static_cast<size_t>(i) * natom;

    for (int32_t ib = ia + 1; ib < n_act; ++ib) {
      const int32_t j = ws.act_atoms[ib];
      const double *__restrict__ dj =
          ws.d_tile.data() + static_cast<size_t>(j) * kTile;
      double *__restrict__ Pj = ws.P.data() + static_cast<size_t>(ib) * kTile;
      const double inv_r = inv_R12[row_i + j];
      const double aij_v = Adjust ? aij_all[row_i + j] : 0.0;
      for (int32_t k = 0; k < len; ++k) {
        double mu = (di[k] - dj[k]) * inv_r;
        if constexpr (Adjust) {
          mu = mu + aij_v * (1.0 - mu * mu);
        }
        double f = 1.5 * mu - 0.5 * (mu * mu * mu);
        f = 1.5 * f - 0.5 * (f * f * f);
        f = 1.5 * f - 0.5 * (f * f * f);
        Pi[k] *= 0.5 * (1.0 - f);
        Pj[k] *= 0.5 * (1.0 + f);
      }
    }

    for (int32_t ij = 0; ij < n_inact; ++ij) {
      const int32_t j = ws.inact_atoms[ij];
      const double *__restrict__ dj =
          ws.d_tile.data() + static_cast<size_t>(j) * kTile;
      const double inv_r = inv_R12[row_i + j];
      const double aij_v = Adjust ? aij_all[row_i + j] : 0.0;
      for (int32_t k = 0; k < len; ++k) {
        double mu = (di[k] - dj[k]) * inv_r;
        if constexpr (Adjust) {
          mu = mu + aij_v * (1.0 - mu * mu);
        }
        double f = 1.5 * mu - 0.5 * (mu * mu * mu);
        f = 1.5 * f - 0.5 * (f * f * f);
        f = 1.5 * f - 0.5 * (f * f * f);
        Pi[k] *= 0.5 * (1.0 - f);
      }
    }
  }
}

[[gnu::always_inline]] inline double hsum_tile(const double *a,
                                               int32_t len) noexcept {
  if (len == kTile) {
    const double s0 = a[0] + a[4], s1 = a[1] + a[5];
    const double s2 = a[2] + a[6], s3 = a[3] + a[7];
    return (s0 + s2) + (s1 + s3);
  }
  double s = 0.0;
  for (int32_t k = 0; k < len; ++k) {
    s += a[k];
  }
  return s;
}

template <bool Adjust>
inline void accumulate_force_pairs_tile(const BeckeSystem &sys, int32_t n_act,
                                        int32_t n_inact, int32_t len,
                                        ThreadWorkspace &ws) noexcept {
  const int32_t natom = sys.natom;
  const int32_t ngroup = sys.ngroup;
  const size_t ia_stride = static_cast<size_t>(ngroup) * kTile;

  int32_t n_nz = 0;
  for (int32_t ia = 0; ia < n_act; ++ia) {
    const double *__restrict__ bi_base =
        ws.beta.data() + static_cast<size_t>(ia) * ia_stride;
    bool nz = false;
    for (int32_t idx = 0; idx < ngroup * kTile; ++idx) {
      if (bi_base[idx] != 0.0) {
        nz = true;
        break;
      }
    }
    ws.act_nz[ia] = nz ? 1 : 0;
    if (nz) {
      ws.nz_act[n_nz++] = ia;
    }
  }
  if (n_nz == 0) {
    return;
  }

  const double *__restrict__ inv_R12 = sys.inv_R12.data();
  const double *__restrict__ aij_all = sys.aij.data();
  const double *__restrict__ drx_all = sys.drx.data();
  const double *__restrict__ dry_all = sys.dry.data();
  const double *__restrict__ drz_all = sys.drz.data();

  // Pass 1: active-active symmetric pairs (ia < ib)
  for (int32_t ia = 0; ia < n_act; ++ia) {
    const int32_t i = ws.act_atoms[ia];
    const bool i_nz = (ws.act_nz[ia] != 0);
    const double *__restrict__ di =
        ws.d_tile.data() + static_cast<size_t>(i) * kTile;
    const double *__restrict__ idi =
        ws.inv_d_tile.data() + static_cast<size_t>(i) * kTile;
    const double *__restrict__ dxi =
        ws.dx_tile.data() + static_cast<size_t>(i) * kTile;
    const double dyi = ws.dy_line[i], dzi = ws.dz_line[i];
    const size_t row_i = static_cast<size_t>(i) * natom;
    const double *__restrict__ bi_base =
        ws.beta.data() + static_cast<size_t>(ia) * ia_stride;

    for (int32_t ib = ia + 1; ib < n_act; ++ib) {
      const bool j_nz = (ws.act_nz[ib] != 0);
      if (!i_nz && !j_nz) {
        continue;
      }
      const int32_t j = ws.act_atoms[ib];
      const double *__restrict__ dj =
          ws.d_tile.data() + static_cast<size_t>(j) * kTile;
      const double *__restrict__ idj =
          ws.inv_d_tile.data() + static_cast<size_t>(j) * kTile;
      const double *__restrict__ dxj =
          ws.dx_tile.data() + static_cast<size_t>(j) * kTile;
      const double dyj = ws.dy_line[j], dzj = ws.dz_line[j];
      const double inv_r = inv_R12[row_i + j];
      const double drx_ij = drx_all[row_i + j];
      const double dry_ij = dry_all[row_i + j];
      const double drz_ij = drz_all[row_i + j];
      const double aij_v = Adjust ? aij_all[row_i + j] : 0.0;
      const double *__restrict__ bj_base =
          ws.beta.data() + static_cast<size_t>(ib) * ia_stride;

      alignas(64) double ci_arr[kTile], cj_arr[kTile];
      for (int32_t k = 0; k < len; ++k) {
        const double d12 = di[k] - dj[k];
        const double mu_h = d12 * inv_r;
        const double mu = Adjust ? (mu_h + aij_v * (1.0 - mu_h * mu_h)) : mu_h;
        const double f1 = 1.5 * mu - 0.5 * (mu * mu * mu);
        const double df1 = 1.5 - 1.5 * (mu * mu);
        const double f2 = 1.5 * f1 - 0.5 * (f1 * f1 * f1);
        const double f3 = 1.5 * f2 - 0.5 * (f2 * f2 * f2);
        double w = -1.125 * df1 * (1.0 - f1 * f1) * (1.0 - f2 * f2);
        if constexpr (Adjust) {
          w *= (1.0 - 2.0 * mu_h * aij_v);
        }
        ci_arr[k] = safe_w_div_s(w, 0.5 * (1.0 - f3));
        cj_arr[k] = safe_w_div_s(w, 0.5 * (1.0 + f3));
      }

      for (int32_t g = 0; g < ngroup; ++g) {
        const size_t goff = static_cast<size_t>(g) * 3 * natom;
        const double *__restrict__ bi =
            bi_base + static_cast<size_t>(g) * kTile;
        const double *__restrict__ bj =
            bj_base + static_cast<size_t>(g) * kTile;
        alignas(64) double vx_i_v[kTile], yz_i_v[kTile];
        alignas(64) double vx_j_v[kTile], yz_j_v[kTile];
        alignas(64) double d12_v[kTile];
        for (int32_t k = 0; k < len; ++k) {
          const double sk = bi[k] * ci_arr[k] - bj[k] * cj_arr[k];
          const double ski = sk * idi[k];
          const double skj = sk * idj[k];
          vx_i_v[k] = ski * dxi[k];
          yz_i_v[k] = ski;
          vx_j_v[k] = skj * dxj[k];
          yz_j_v[k] = skj;
          d12_v[k] = sk * (di[k] - dj[k]);
        }
        const double acc_ix = hsum_tile(vx_i_v, len);
        const double acc_iyz = hsum_tile(yz_i_v, len);
        const double acc_jx = hsum_tile(vx_j_v, len);
        const double acc_jyz = hsum_tile(yz_j_v, len);
        const double acc_d12 = hsum_tile(d12_v, len);
        const double sh_x = acc_d12 * drx_ij;
        const double sh_y = acc_d12 * dry_ij;
        const double sh_z = acc_d12 * drz_ij;
        double *__restrict__ fi =
            ws.f_loc.data() + goff + static_cast<size_t>(i) * 3;
        double *__restrict__ fj =
            ws.f_loc.data() + goff + static_cast<size_t>(j) * 3;
        fi[0] += acc_ix * inv_r - sh_x;
        fi[1] += (acc_iyz * dyi) * inv_r - sh_y;
        fi[2] += (acc_iyz * dzi) * inv_r - sh_z;
        fj[0] += -acc_jx * inv_r + sh_x;
        fj[1] += -(acc_jyz * dyj) * inv_r + sh_y;
        fj[2] += -(acc_jyz * dzj) * inv_r + sh_z;
      }
    }
  }

  // Pass 2: active-inactive pairs (inz-outer, ij-inner contiguous row_i + j)
  for (int32_t inz = 0; inz < n_nz; ++inz) {
    const int32_t ia = ws.nz_act[inz];
    const int32_t i = ws.act_atoms[ia];
    const double *__restrict__ di =
        ws.d_tile.data() + static_cast<size_t>(i) * kTile;
    const double *__restrict__ idi =
        ws.inv_d_tile.data() + static_cast<size_t>(i) * kTile;
    const double *__restrict__ dxi =
        ws.dx_tile.data() + static_cast<size_t>(i) * kTile;
    const double dyi = ws.dy_line[i], dzi = ws.dz_line[i];
    const size_t row_i = static_cast<size_t>(i) * natom;
    const double *__restrict__ bi_base =
        ws.beta.data() + static_cast<size_t>(ia) * ia_stride;

    double fi0_x = 0.0, fi0_y = 0.0, fi0_z = 0.0;

    for (int32_t ij = 0; ij < n_inact; ++ij) {
      const int32_t j = ws.inact_atoms[ij];
      const double *__restrict__ dj =
          ws.d_tile.data() + static_cast<size_t>(j) * kTile;
      const double *__restrict__ idj =
          ws.inv_d_tile.data() + static_cast<size_t>(j) * kTile;
      const double *__restrict__ dxj =
          ws.dx_tile.data() + static_cast<size_t>(j) * kTile;
      const double dyj = ws.dy_line[j], dzj = ws.dz_line[j];
      const double inv_r = inv_R12[row_i + j];
      const double drx_ij = drx_all[row_i + j];
      const double dry_ij = dry_all[row_i + j];
      const double drz_ij = drz_all[row_i + j];
      const double aij_v = Adjust ? aij_all[row_i + j] : 0.0;

      if (ngroup == 1) {
        alignas(64) double vx_i_v[kTile], yz_i_v[kTile];
        alignas(64) double vx_j_v[kTile], yz_j_v[kTile];
        alignas(64) double d12_v[kTile];
        for (int32_t k = 0; k < len; ++k) {
          const double d12 = di[k] - dj[k];
          const double mu_h = d12 * inv_r;
          const double mu =
              Adjust ? (mu_h + aij_v * (1.0 - mu_h * mu_h)) : mu_h;
          const double f1 = 1.5 * mu - 0.5 * (mu * mu * mu);
          const double df1 = 1.5 - 1.5 * (mu * mu);
          const double f2 = 1.5 * f1 - 0.5 * (f1 * f1 * f1);
          const double f3 = 1.5 * f2 - 0.5 * (f2 * f2 * f2);
          double w = -1.125 * df1 * (1.0 - f1 * f1) * (1.0 - f2 * f2);
          if constexpr (Adjust) {
            w *= (1.0 - 2.0 * mu_h * aij_v);
          }
          const double ci = safe_w_div_s(w, 0.5 * (1.0 - f3));
          const double sk = bi_base[k] * ci;
          const double ski = sk * idi[k];
          const double skj = sk * idj[k];
          vx_i_v[k] = ski * dxi[k];
          yz_i_v[k] = ski;
          vx_j_v[k] = skj * dxj[k];
          yz_j_v[k] = skj;
          d12_v[k] = sk * d12;
        }
        const double acc_ix = hsum_tile(vx_i_v, len);
        const double acc_iyz = hsum_tile(yz_i_v, len);
        const double acc_jx = hsum_tile(vx_j_v, len);
        const double acc_jyz = hsum_tile(yz_j_v, len);
        const double acc_d12 = hsum_tile(d12_v, len);
        const double sh_x = acc_d12 * drx_ij;
        const double sh_y = acc_d12 * dry_ij;
        const double sh_z = acc_d12 * drz_ij;
        fi0_x += acc_ix * inv_r - sh_x;
        fi0_y += (acc_iyz * dyi) * inv_r - sh_y;
        fi0_z += (acc_iyz * dzi) * inv_r - sh_z;
        double *__restrict__ fj = ws.f_loc.data() + static_cast<size_t>(j) * 3;
        fj[0] += -acc_jx * inv_r + sh_x;
        fj[1] += -(acc_jyz * dyj) * inv_r + sh_y;
        fj[2] += -(acc_jyz * dzj) * inv_r + sh_z;
      } else {
        alignas(64) double ci_arr[kTile];
        for (int32_t k = 0; k < len; ++k) {
          const double d12 = di[k] - dj[k];
          const double mu_h = d12 * inv_r;
          const double mu =
              Adjust ? (mu_h + aij_v * (1.0 - mu_h * mu_h)) : mu_h;
          const double f1 = 1.5 * mu - 0.5 * (mu * mu * mu);
          const double df1 = 1.5 - 1.5 * (mu * mu);
          const double f2 = 1.5 * f1 - 0.5 * (f1 * f1 * f1);
          const double f3 = 1.5 * f2 - 0.5 * (f2 * f2 * f2);
          double w = -1.125 * df1 * (1.0 - f1 * f1) * (1.0 - f2 * f2);
          if constexpr (Adjust) {
            w *= (1.0 - 2.0 * mu_h * aij_v);
          }
          ci_arr[k] = safe_w_div_s(w, 0.5 * (1.0 - f3));
        }

        for (int32_t g = 0; g < ngroup; ++g) {
          const size_t goff = static_cast<size_t>(g) * 3 * natom;
          const double *__restrict__ bi =
              bi_base + static_cast<size_t>(g) * kTile;
          alignas(64) double vx_i_v[kTile], yz_i_v[kTile];
          alignas(64) double vx_j_v[kTile], yz_j_v[kTile];
          alignas(64) double d12_v[kTile];
          for (int32_t k = 0; k < len; ++k) {
            const double sk = bi[k] * ci_arr[k];
            const double ski = sk * idi[k];
            const double skj = sk * idj[k];
            vx_i_v[k] = ski * dxi[k];
            yz_i_v[k] = ski;
            vx_j_v[k] = skj * dxj[k];
            yz_j_v[k] = skj;
            d12_v[k] = sk * (di[k] - dj[k]);
          }
          const double acc_ix = hsum_tile(vx_i_v, len);
          const double acc_iyz = hsum_tile(yz_i_v, len);
          const double acc_jx = hsum_tile(vx_j_v, len);
          const double acc_jyz = hsum_tile(yz_j_v, len);
          const double acc_d12 = hsum_tile(d12_v, len);
          const double sh_x = acc_d12 * drx_ij;
          const double sh_y = acc_d12 * dry_ij;
          const double sh_z = acc_d12 * drz_ij;
          double *__restrict__ fi =
              ws.f_loc.data() + goff + static_cast<size_t>(i) * 3;
          double *__restrict__ fj =
              ws.f_loc.data() + goff + static_cast<size_t>(j) * 3;
          fi[0] += acc_ix * inv_r - sh_x;
          fi[1] += (acc_iyz * dyi) * inv_r - sh_y;
          fi[2] += (acc_iyz * dzi) * inv_r - sh_z;
          fj[0] += -acc_jx * inv_r + sh_x;
          fj[1] += -(acc_jyz * dyj) * inv_r + sh_y;
          fj[2] += -(acc_jyz * dzj) * inv_r + sh_z;
        }
      }
    }

    if (ngroup == 1) {
      double *__restrict__ fi = ws.f_loc.data() + static_cast<size_t>(i) * 3;
      fi[0] += fi0_x;
      fi[1] += fi0_y;
      fi[2] += fi0_z;
    }
  }
}

inline void zero_weight_charge_tile(int32_t ngroup, int32_t ncatom,
                                    bool compute_charges, size_t base,
                                    int32_t len, double *const *weight_ptrs,
                                    double *const *charge_ptrs) noexcept {
  for (int32_t g = 0; g < ngroup; ++g) {
    double *__restrict__ wp = weight_ptrs[g] + base;
    for (int32_t k = 0; k < len; ++k) {
      wp[k] = 0.0;
    }
  }
  if (compute_charges) {
    for (int32_t c = 0; c < ncatom; ++c) {
      double *__restrict__ cp = charge_ptrs[c] + base;
      for (int32_t k = 0; k < len; ++k) {
        cp[k] = 0.0;
      }
    }
  }
}

template <bool ForForce>
inline uint8_t compute_constraint_point_mask(const BeckeSystem &sys,
                                             int32_t len,
                                             const ThreadWorkspace &ws) noexcept {
  const double *__restrict__ dist_src =
      (ForForce && !sys.all_cutoffs_gt_gradth) ? ws.d_raw_tile.data()
                                               : ws.d_tile.data();
  uint8_t c_mask = 0;
  for (int32_t k = 0; k < len; ++k) {
    bool any_c = false;
    for (int32_t c = 0; c < sys.ncatom; ++c) {
      const int32_t ca = sys.catoms0[c];
      if (dist_src[static_cast<size_t>(ca) * kTile + k] <= sys.cutoffs[ca]) {
        any_c = true;
        break;
      }
    }
    if (any_c) {
      c_mask |= static_cast<uint8_t>(1u << k);
    }
  }
  return c_mask;
}

} // namespace

struct cp2k_hpc_becke_charge_cache {
  int64_t ngrid = 0;
  int32_t ncatom = 0;
  std::vector<uint32_t> idx;
  std::vector<uint32_t> catom;
  std::vector<double> w;
};

namespace {

template <bool BuildCache>
int32_t becke_weight_impl(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t compute_charges,
    double *const *weight_ptrs, double *const *charge_ptrs,
    cp2k_hpc_becke_charge_cache_t **cache_out) {
  try {
    if (!validate_common_args(natom, bo_lo, bo_hi, dr, shift, cell_diag, coords,
                              cutoffs, adjust, aij, ncatom, catoms, ngroup,
                              group_offsets, group_atoms, group_coeffs) ||
        weight_ptrs == nullptr) {
      return -1;
    }
    const bool chk_charges = (compute_charges != 0 && charge_ptrs != nullptr);
    const int64_t nx = static_cast<int64_t>(bo_hi[0]) - bo_lo[0] + 1;
    const int64_t ny = static_cast<int64_t>(bo_hi[1]) - bo_lo[1] + 1;
    const int64_t nz = static_cast<int64_t>(bo_hi[2]) - bo_lo[2] + 1;
    if (nx <= 0 || ny <= 0 || nz <= 0) {
      return 0;
    }
    for (int32_t g = 0; g < ngroup; ++g) {
      if (weight_ptrs[g] == nullptr) {
        return -1;
      }
    }
    if (chk_charges) {
      for (int32_t c = 0; c < ncatom; ++c) {
        if (charge_ptrs[c] == nullptr) {
          return -1;
        }
      }
    }
    size_t ngrid_xy = 0, ngrid = 0;
    if (!checked_mul(static_cast<size_t>(nx), static_cast<size_t>(ny),
                     ngrid_xy) ||
        !checked_mul(ngrid_xy, static_cast<size_t>(nz), ngrid)) {
      return -1;
    }
    const bool do_cache =
        BuildCache && (cache_out != nullptr) && (ncatom > 0) &&
        ((ngrid - 1) <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()));

    const BeckeSystem sys = build_system(
        natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs,
        adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets,
        group_atoms, group_coeffs, false);

    const bool cav_on = (cavity_confine != 0);
    if (cav_on && cavity == nullptr) {
      for (int32_t g = 0; g < ngroup; ++g) {
        std::memset(weight_ptrs[g], 0, ngrid * sizeof(double));
      }
      if (chk_charges) {
        for (int32_t c = 0; c < ncatom; ++c) {
          std::memset(charge_ptrs[c], 0, ngrid * sizeof(double));
        }
      }
      if (do_cache) {
        try {
          std::unique_ptr<cp2k_hpc_becke_charge_cache> empty_cache(
              new cp2k_hpc_becke_charge_cache{});
          empty_cache->ngrid = static_cast<int64_t>(ngrid);
          empty_cache->ncatom = ncatom;
          *cache_out = empty_cache.release();
        } catch (...) {
          *cache_out = nullptr;
        }
      }
      return 0;
    }
    const int64_t total_lines = sys.ny * sys.nz;
#ifdef _OPENMP
    const int max_thr = std::max(1, omp_get_max_threads());
#else
    const int max_thr = 1;
#endif
    std::vector<ThreadWorkspace> wss(static_cast<size_t>(max_thr));
    for (int t = 0; t < max_thr; ++t) {
      wss[static_cast<size_t>(t)].init(natom, ngroup, ncatom, 1, false, false,
                                       false, do_cache);
    }

    // Cap per-rank sparse charge cache so consolidation peak (~32 B/nnz) stays
    // bounded by both a 256 MiB/rank final ceiling (16M entries) and the dense
    // grid footprint (dense_entries / 4 entries => <= 1.0x dense peak, 0.5x
    // resident). Tiny unit-test grids keep a 16,384-entry floor (256 KiB).
    constexpr size_t kHardMaxCacheEntries = 16ULL * 1024ULL * 1024ULL;
    constexpr size_t kSmallGridMinCap = 16384ULL;
    size_t max_cache_entries = kHardMaxCacheEntries;
    if constexpr (BuildCache) {
      if (do_cache) {
        size_t dense_entries = 0;
        if (checked_mul(static_cast<size_t>(ncatom), ngrid, dense_entries)) {
          max_cache_entries = std::min(
              kHardMaxCacheEntries,
              std::max(kSmallGridMinCap, dense_entries / 4));
        }
      }
    }
    std::atomic<bool> cache_aborted{false};
    std::atomic<size_t> cache_total_nnz{0};

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      ThreadWorkspace &ws = wss[static_cast<size_t>(tid)];

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
      for (int64_t line = 0; line < total_lines; ++line) {
        const int64_t iz = line / sys.ny;
        const int64_t iy = line - iz * sys.ny;
        const int32_t fort_z = sys.bo_lo[2] + static_cast<int32_t>(iz);
        const size_t line_base =
            static_cast<size_t>(iy) * sys.nx +
            static_cast<size_t>(iz) * sys.nx * sys.ny;

        if (cav_on && (fort_z < cav_iz_lo || fort_z > cav_iz_hi)) {
          zero_weight_charge_tile(ngroup, ncatom, chk_charges, line_base,
                                  static_cast<int32_t>(sys.nx), weight_ptrs,
                                  charge_ptrs);
          continue;
        }

        bool any_line_c = false;
        const int32_t n_line = precompute_line_yz(sys, iy, iz, ws, any_line_c);
        if (n_line == 0 || (sys.should_skip && !any_line_c)) {
          zero_weight_charge_tile(ngroup, ncatom, chk_charges, line_base,
                                  static_cast<int32_t>(sys.nx), weight_ptrs,
                                  charge_ptrs);
          continue;
        }

        const size_t cav_line_base =
            cav_on ? (static_cast<size_t>(iy) * sys.nx +
                      static_cast<size_t>(fort_z - cav_iz_lo) * sys.nx * sys.ny)
                   : 0;

        for (int64_t x_beg = 0; x_beg < sys.nx; x_beg += kTile) {
          const int32_t len = static_cast<int32_t>(
              std::min<int64_t>(kTile, sys.nx - x_beg));
          const size_t tile_base = line_base + static_cast<size_t>(x_beg);

          uint8_t cav_mask = 0;
          if (cav_on) {
            const double *__restrict__ cp =
                cavity + cav_line_base + static_cast<size_t>(x_beg);
            for (int32_t k = 0; k < len; ++k) {
              if (cp[k] >= eps_cavity) {
                cav_mask |= static_cast<uint8_t>(1u << k);
              }
            }
            if (cav_mask == 0) {
              zero_weight_charge_tile(ngroup, ncatom, chk_charges, tile_base,
                                      len, weight_ptrs, charge_ptrs);
              continue;
            }
          } else {
            cav_mask = static_cast<uint8_t>((1u << len) - 1u);
          }

          bool any_constraint_act = false;
          const int32_t n_act = filter_tile_atoms(sys, x_beg, len, n_line, ws,
                                                  any_constraint_act);

          if (n_act == 0 || (sys.should_skip && !any_constraint_act)) {
            zero_weight_charge_tile(ngroup, ncatom, chk_charges, tile_base, len,
                                    weight_ptrs, charge_ptrs);
            continue;
          }

          const int32_t n_inact = build_inact_list(
              natom, n_act, ws.act_atoms.data(), ws.inact_atoms.data());
          compute_tile_distances<false>(sys, x_beg, len, ws);
          if (sys.adjust) {
            eval_becke_product_tile<true, false>(sys, n_act, n_inact, len, ws);
          } else {
            eval_becke_product_tile<false, false>(sys, n_act, n_inact, len, ws);
          }

          uint8_t active_mask = cav_mask;
          if (sys.should_skip) {
            active_mask &= compute_constraint_point_mask<false>(sys, len, ws);
          }

          for (int32_t k = 0; k < len; ++k) {
            ws.sumP[k] = 0.0;
          }
          for (int32_t ia = 0; ia < n_act; ++ia) {
            const double *__restrict__ Pi =
                ws.P.data() + static_cast<size_t>(ia) * kTile;
            for (int32_t k = 0; k < len; ++k) {
              ws.sumP[k] += Pi[k];
            }
          }

          alignas(64) double inv_sumP[kTile];
          for (int32_t k = 0; k < len; ++k) {
            const double sp = ws.sumP[k];
            const bool valid =
                ((active_mask >> k) & 1u) && (std::abs(sp) > kWeightSumTol);
            inv_sumP[k] = valid ? (1.0 / sp) : 0.0;
          }

          for (int32_t g = 0; g < ngroup; ++g) {
            double *__restrict__ sg =
                ws.sumG.data() + static_cast<size_t>(g) * kTile;
            for (int32_t k = 0; k < len; ++k) {
              sg[k] = 0.0;
            }
            const double *__restrict__ gcoeff =
                sys.group_coeff_mat.data() + static_cast<size_t>(g) * natom;
            for (int32_t ia = 0; ia < n_act; ++ia) {
              const double cg = gcoeff[ws.act_atoms[ia]];
              if (cg == 0.0) {
                continue;
              }
              const double *__restrict__ Pi =
                  ws.P.data() + static_cast<size_t>(ia) * kTile;
              for (int32_t k = 0; k < len; ++k) {
                sg[k] += cg * Pi[k];
              }
            }
            double *__restrict__ wp = weight_ptrs[g] + tile_base;
            for (int32_t k = 0; k < len; ++k) {
              wp[k] = sg[k] * inv_sumP[k];
            }
          }

          if (chk_charges) {
            for (int32_t c = 0; c < ncatom; ++c) {
              const int32_t ca = sys.catoms0[c];
              const int32_t ia = ws.atom_to_act[ca];
              double *__restrict__ cp = charge_ptrs[c] + tile_base;
              if (ia < 0) {
                for (int32_t k = 0; k < len; ++k) {
                  cp[k] = 0.0;
                }
              } else {
                const double *__restrict__ Pc =
                    ws.P.data() + static_cast<size_t>(ia) * kTile;
                for (int32_t k = 0; k < len; ++k) {
                  cp[k] = Pc[k] * inv_sumP[k];
                }
              }
            }
          }

          if constexpr (BuildCache) {
            if (do_cache && !cache_aborted.load(std::memory_order_relaxed)) {
              int32_t n_act_c = 0;
              for (int32_t c = 0; c < ncatom; ++c) {
                const int32_t ia = ws.atom_to_act[sys.catoms0[c]];
                if (ia >= 0) {
                  ws.act_catom_c[n_act_c] = c;
                  ws.act_catom_ia[n_act_c] = ia;
                  ++n_act_c;
                }
              }
              if (n_act_c > 0) {
                const size_t before_sz = ws.cache_idx.size();
                try {
                  for (int32_t k = 0; k < len; ++k) {
                    const double isp = inv_sumP[k];
                    if (isp == 0.0) {
                      continue;
                    }
                    const uint32_t pt = static_cast<uint32_t>(tile_base + k);
                    for (int32_t m = 0; m < n_act_c; ++m) {
                      const int32_t ia = ws.act_catom_ia[m];
                      const double q =
                          ws.P[static_cast<size_t>(ia) * kTile + k] * isp;
                      if (q != 0.0) {
                        ws.cache_idx.push_back(pt);
                        ws.cache_catom.push_back(
                            static_cast<uint32_t>(ws.act_catom_c[m]));
                        ws.cache_w.push_back(q);
                      }
                    }
                  }
                  const size_t added = ws.cache_idx.size() - before_sz;
                  if (added > 0) {
                    const size_t prev = cache_total_nnz.fetch_add(
                        added, std::memory_order_relaxed);
                    if (prev > max_cache_entries ||
                        added > max_cache_entries - prev) {
                      cache_aborted.store(true, std::memory_order_relaxed);
                    }
                  }
                } catch (...) {
                  cache_aborted.store(true, std::memory_order_relaxed);
                }
                if (cache_aborted.load(std::memory_order_relaxed)) {
                  std::vector<uint32_t>{}.swap(ws.cache_idx);
                  std::vector<uint32_t>{}.swap(ws.cache_catom);
                  std::vector<double>{}.swap(ws.cache_w);
                }
              }
            } else if (do_cache && !ws.cache_idx.empty()) {
              std::vector<uint32_t>{}.swap(ws.cache_idx);
              std::vector<uint32_t>{}.swap(ws.cache_catom);
              std::vector<double>{}.swap(ws.cache_w);
            }
          }
        }
      }
    }

    if constexpr (BuildCache) {
      if (do_cache && !cache_aborted.load(std::memory_order_relaxed)) {
        try {
          size_t total_nnz = 0;
          for (const auto &ws : wss) {
            total_nnz += ws.cache_idx.size();
          }
          if (total_nnz <= max_cache_entries) {
            std::unique_ptr<cp2k_hpc_becke_charge_cache> next(
                new cp2k_hpc_becke_charge_cache{});
            next->ngrid = static_cast<int64_t>(ngrid);
            next->ncatom = ncatom;
            next->idx.resize(total_nnz);
            next->catom.resize(total_nnz);
            next->w.resize(total_nnz);
            size_t off = 0;
            for (auto &ws : wss) {
              const size_t n = ws.cache_idx.size();
              if (n > 0) {
                std::memcpy(next->idx.data() + off, ws.cache_idx.data(),
                            n * sizeof(uint32_t));
                std::memcpy(next->catom.data() + off, ws.cache_catom.data(),
                            n * sizeof(uint32_t));
                std::memcpy(next->w.data() + off, ws.cache_w.data(),
                            n * sizeof(double));
                off += n;
              }
              std::vector<uint32_t>{}.swap(ws.cache_idx);
              std::vector<uint32_t>{}.swap(ws.cache_catom);
              std::vector<double>{}.swap(ws.cache_w);
            }
            *cache_out = next.release();
          } else {
            *cache_out = nullptr;
          }
        } catch (...) {
          *cache_out = nullptr;
        }
      }
      if (do_cache && *cache_out == nullptr) {
        for (auto &ws : wss) {
          std::vector<uint32_t>{}.swap(ws.cache_idx);
          std::vector<uint32_t>{}.swap(ws.cache_catom);
          std::vector<double>{}.swap(ws.cache_w);
        }
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

} // namespace

extern "C" {

void cp2k_hpc_becke_charge_cache_destroy(
    cp2k_hpc_becke_charge_cache_t **handle) {
  if (handle != nullptr && *handle != nullptr) {
    delete *handle;
    *handle = nullptr;
  }
}

int32_t cp2k_hpc_becke_weight(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t compute_charges,
    double *const *weight_ptrs, double *const *charge_ptrs) {
  return becke_weight_impl<false>(
      natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs, adjust,
      aij, should_skip, ncatom, catoms, ngroup, group_offsets, group_atoms,
      group_coeffs, cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi,
      compute_charges, weight_ptrs, charge_ptrs, nullptr);
}

int32_t cp2k_hpc_becke_weight_and_cache(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t compute_charges,
    double *const *weight_ptrs, double *const *charge_ptrs,
    int32_t build_cache, cp2k_hpc_becke_charge_cache_t **cache_out) {
  cp2k_hpc_becke_charge_cache_destroy(cache_out);
  if (build_cache != 0 && cache_out != nullptr) {
    return becke_weight_impl<true>(
        natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs,
        adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets,
        group_atoms, group_coeffs, cavity_confine, eps_cavity, cavity,
        cav_iz_lo, cav_iz_hi, compute_charges, weight_ptrs, charge_ptrs,
        cache_out);
  }
  return becke_weight_impl<false>(
      natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs, adjust,
      aij, should_skip, ncatom, catoms, ngroup, group_offsets, group_atoms,
      group_coeffs, cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi,
      compute_charges, weight_ptrs, charge_ptrs, nullptr);
}

int32_t cp2k_hpc_becke_charges_from_cache(
    const cp2k_hpc_becke_charge_cache_t *cache, int64_t ngrid, int32_t ncatom,
    int32_t nspins, double dvol, const double *rho_alpha,
    const double *rho_beta, double *charges_out) {
  try {
    if (cache == nullptr || ngrid < 0 || ncatom < 0 ||
        cache->ngrid != ngrid || cache->ncatom != ncatom || nspins < 1 ||
        nspins > 2 || !std::isfinite(dvol) || dvol < 0.0 ||
        (ncatom > 0 && charges_out == nullptr)) {
      return -1;
    }
    if (ncatom > 0) {
      std::memset(charges_out, 0,
                  static_cast<size_t>(nspins) * ncatom * sizeof(double));
    }
    if (ngrid == 0 || ncatom == 0) {
      return 0;
    }
    if (rho_alpha == nullptr || (nspins == 2 && rho_beta == nullptr)) {
      return -1;
    }
    const size_t nnz = cache->idx.size();
    if (nnz == 0) {
      return 0;
    }

#ifdef _OPENMP
    const int max_thr = std::max(1, omp_get_max_threads());
#else
    const int max_thr = 1;
#endif
    const size_t stride = static_cast<size_t>(nspins) * ncatom;
    std::vector<double> q_all(static_cast<size_t>(max_thr) * stride, 0.0);

    const uint32_t *__restrict__ idxs = cache->idx.data();
    const uint32_t *__restrict__ catoms = cache->catom.data();
    const double *__restrict__ ws_ptr = cache->w.data();
    const bool has_beta = (nspins == 2);

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
      const int nthr = omp_get_num_threads();
#else
      const int tid = 0;
      const int nthr = 1;
#endif
      const size_t beg = (nnz * static_cast<size_t>(tid)) / nthr;
      const size_t end = (nnz * static_cast<size_t>(tid + 1)) / nthr;
      double *__restrict__ qa = q_all.data() + static_cast<size_t>(tid) * stride;
      if (has_beta) {
        double *__restrict__ qb = qa + ncatom;
        for (size_t i = beg; i < end; ++i) {
          const uint32_t pt = idxs[i];
          const uint32_t ca = catoms[i];
          const double wi = ws_ptr[i];
          qa[ca] += wi * rho_alpha[pt];
          qb[ca] += wi * rho_beta[pt];
        }
      } else {
        for (size_t i = beg; i < end; ++i) {
          qa[catoms[i]] += ws_ptr[i] * rho_alpha[idxs[i]];
        }
      }
    }

    for (int t = 0; t < max_thr; ++t) {
      const double *__restrict__ qt =
          q_all.data() + static_cast<size_t>(t) * stride;
      for (size_t k = 0; k < stride; ++k) {
        charges_out[k] += qt[k];
      }
    }
    for (size_t k = 0; k < stride; ++k) {
      charges_out[k] *= dvol;
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

int32_t cp2k_hpc_becke_force_streaming(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t nspins,
    const double *rho_alpha, const double *rho_beta, const double *spin_weights,
    double *integrated_out) {
  try {
    if (!validate_common_args(natom, bo_lo, bo_hi, dr, shift, cell_diag, coords,
                              cutoffs, adjust, aij, ncatom, catoms, ngroup,
                              group_offsets, group_atoms, group_coeffs) ||
        nspins < 1 || spin_weights == nullptr || integrated_out == nullptr) {
      return -1;
    }
    const size_t total_out = static_cast<size_t>(ngroup) * 3 * natom;
    std::memset(integrated_out, 0, total_out * sizeof(double));

    const int64_t nx = static_cast<int64_t>(bo_hi[0]) - bo_lo[0] + 1;
    const int64_t ny = static_cast<int64_t>(bo_hi[1]) - bo_lo[1] + 1;
    const int64_t nz = static_cast<int64_t>(bo_hi[2]) - bo_lo[2] + 1;
    if (nx <= 0 || ny <= 0 || nz <= 0) {
      return 0;
    }
    if (rho_alpha == nullptr || (nspins >= 2 && rho_beta == nullptr)) {
      return -1;
    }
    if (cavity_confine != 0 && cavity == nullptr) {
      return 0;
    }

    const BeckeSystem sys = build_system(
        natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs,
        adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets,
        group_atoms, group_coeffs, true);

    const bool cav_on = (cavity_confine != 0);
    const bool has_beta = (nspins >= 2 && rho_beta != nullptr);
    const int64_t total_lines = sys.ny * sys.nz;

#ifdef _OPENMP
    const int max_thr = std::max(1, omp_get_max_threads());
#else
    const int max_thr = 1;
#endif
    std::vector<ThreadWorkspace> wss(static_cast<size_t>(max_thr));
    for (int t = 0; t < max_thr; ++t) {
      wss[static_cast<size_t>(t)].init(natom, ngroup, ncatom, nspins, true,
                                       false, !sys.all_cutoffs_gt_gradth);
    }

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      ThreadWorkspace &ws = wss[static_cast<size_t>(tid)];

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
      for (int64_t line = 0; line < total_lines; ++line) {
        const int64_t iz = line / sys.ny;
        const int64_t iy = line - iz * sys.ny;
        const int32_t fort_z = sys.bo_lo[2] + static_cast<int32_t>(iz);
        if (cav_on && (fort_z < cav_iz_lo || fort_z > cav_iz_hi)) {
          continue;
        }

        bool any_line_c = false;
        const int32_t n_line = precompute_line_yz(sys, iy, iz, ws, any_line_c);
        if (n_line == 0 || !any_line_c) {
          continue;
        }

        const size_t line_base =
            static_cast<size_t>(iy) * sys.nx +
            static_cast<size_t>(iz) * sys.nx * sys.ny;
        const size_t cav_line_base =
            cav_on ? (static_cast<size_t>(iy) * sys.nx +
                      static_cast<size_t>(fort_z - cav_iz_lo) * sys.nx * sys.ny)
                   : 0;

        for (int64_t x_beg = 0; x_beg < sys.nx; x_beg += kTile) {
          const int32_t len = static_cast<int32_t>(
              std::min<int64_t>(kTile, sys.nx - x_beg));
          const size_t tile_base = line_base + static_cast<size_t>(x_beg);

          uint8_t cav_mask = 0;
          if (cav_on) {
            const double *__restrict__ cp =
                cavity + cav_line_base + static_cast<size_t>(x_beg);
            for (int32_t k = 0; k < len; ++k) {
              if (cp[k] >= eps_cavity) {
                cav_mask |= static_cast<uint8_t>(1u << k);
              }
            }
            if (cav_mask == 0) {
              continue;
            }
          } else {
            cav_mask = static_cast<uint8_t>((1u << len) - 1u);
          }

          bool any_rho = false;
          const double *__restrict__ ra = rho_alpha + tile_base;
          const double *__restrict__ rb =
              has_beta ? (rho_beta + tile_base) : ra;
          for (int32_t g = 0; g < ngroup; ++g) {
            const double wa = spin_weights[2 * g + 0];
            const double wb = has_beta ? spin_weights[2 * g + 1] : 0.0;
            double *__restrict__ rg =
                ws.rho_g.data() + static_cast<size_t>(g) * kTile;
            for (int32_t k = 0; k < len; ++k) {
              const double val = wa * ra[k] + (has_beta ? wb * rb[k] : 0.0);
              const double r_ok = ((cav_mask >> k) & 1u) ? val : 0.0;
              rg[k] = r_ok;
              any_rho = any_rho || (r_ok != 0.0);
            }
          }
          if (!any_rho) {
            continue;
          }

          bool any_constraint_act = false;
          const int32_t n_act = filter_tile_atoms(sys, x_beg, len, n_line, ws,
                                                  any_constraint_act);
          if (n_act == 0 || !any_constraint_act) {
            continue;
          }

          const int32_t n_inact = build_inact_list(
              natom, n_act, ws.act_atoms.data(), ws.inact_atoms.data());
          compute_tile_distances<true>(sys, x_beg, len, ws);
          if (sys.adjust) {
            eval_becke_product_tile<true, true>(sys, n_act, n_inact, len, ws);
          } else {
            eval_becke_product_tile<false, true>(sys, n_act, n_inact, len, ws);
          }

          uint8_t active_mask = cav_mask;
          if (sys.should_skip) {
            active_mask &= compute_constraint_point_mask<true>(sys, len, ws);
            if (active_mask == 0) {
              continue;
            }
          }

          for (int32_t k = 0; k < len; ++k) {
            ws.sumP[k] = 0.0;
          }
          for (int32_t ia = 0; ia < n_act; ++ia) {
            const double *__restrict__ Pi =
                ws.P.data() + static_cast<size_t>(ia) * kTile;
            for (int32_t k = 0; k < len; ++k) {
              ws.sumP[k] += Pi[k];
            }
          }

          bool any_valid = false;
          alignas(64) double inv_sumP[kTile];
          for (int32_t k = 0; k < len; ++k) {
            const double sp = ws.sumP[k];
            const bool ok = ((active_mask >> k) & 1u) && (std::abs(sp) > 0.0);
            inv_sumP[k] = ok ? (1.0 / sp) : 0.0;
            any_valid = any_valid || ok;
          }
          if (!any_valid) {
            continue;
          }

          const size_t ia_stride = static_cast<size_t>(ngroup) * kTile;
          for (int32_t g = 0; g < ngroup; ++g) {
            double *__restrict__ sg =
                ws.sumG.data() + static_cast<size_t>(g) * kTile;
            for (int32_t k = 0; k < len; ++k) {
              sg[k] = 0.0;
            }
            const double *__restrict__ gcoeff =
                sys.group_coeff_mat.data() + static_cast<size_t>(g) * natom;
            for (int32_t ia = 0; ia < n_act; ++ia) {
              const double cg = gcoeff[ws.act_atoms[ia]];
              if (cg == 0.0) {
                continue;
              }
              const double *__restrict__ Pi =
                  ws.P.data() + static_cast<size_t>(ia) * kTile;
              for (int32_t k = 0; k < len; ++k) {
                sg[k] += cg * Pi[k];
              }
            }

            const double *__restrict__ rg =
                ws.rho_g.data() + static_cast<size_t>(g) * kTile;
            for (int32_t ia = 0; ia < n_act; ++ia) {
              const double cg = gcoeff[ws.act_atoms[ia]];
              const double *__restrict__ Pi =
                  ws.P.data() + static_cast<size_t>(ia) * kTile;
              double *__restrict__ bi = ws.beta.data() +
                                        static_cast<size_t>(ia) * ia_stride +
                                        static_cast<size_t>(g) * kTile;
              for (int32_t k = 0; k < len; ++k) {
                const double is = inv_sumP[k];
                const double wg = sg[k] * is;
                bi[k] = (rg[k] * is) * (cg - wg) * Pi[k];
              }
            }
          }

          if (sys.adjust) {
            accumulate_force_pairs_tile<true>(sys, n_act, n_inact, len, ws);
          } else {
            accumulate_force_pairs_tile<false>(sys, n_act, n_inact, len, ws);
          }
        }
      }
    }

    for (const auto &ws : wss) {
      for (size_t idx = 0; idx < ws.f_loc.size(); ++idx) {
        integrated_out[idx] += ws.f_loc[idx];
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

int32_t cp2k_hpc_becke_atomic_charges_streaming(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t nspins, double dvol,
    const double *rho_alpha, const double *rho_beta, double *charges_out) {
  try {
    if (!validate_common_args(natom, bo_lo, bo_hi, dr, shift, cell_diag, coords,
                              cutoffs, adjust, aij, ncatom, catoms, ngroup,
                              group_offsets, group_atoms, group_coeffs) ||
        nspins < 1 || nspins > 2 || !std::isfinite(dvol) || dvol < 0.0 ||
        (ncatom > 0 && charges_out == nullptr)) {
      return -1;
    }
    if (ncatom > 0) {
      std::memset(charges_out, 0,
                  static_cast<size_t>(nspins) * ncatom * sizeof(double));
    }

    const int64_t nx = static_cast<int64_t>(bo_hi[0]) - bo_lo[0] + 1;
    const int64_t ny = static_cast<int64_t>(bo_hi[1]) - bo_lo[1] + 1;
    const int64_t nz = static_cast<int64_t>(bo_hi[2]) - bo_lo[2] + 1;
    if (nx <= 0 || ny <= 0 || nz <= 0 || ncatom == 0) {
      return 0;
    }
    if (rho_alpha == nullptr || (nspins == 2 && rho_beta == nullptr)) {
      return -1;
    }
    if (cavity_confine != 0 && cavity == nullptr) {
      return 0;
    }

    const BeckeSystem sys = build_system(
        natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs,
        adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets,
        group_atoms, group_coeffs, false);

    const bool cav_on = (cavity_confine != 0);
    const bool has_beta = (nspins == 2 && rho_beta != nullptr);
    const int64_t total_lines = sys.ny * sys.nz;

#ifdef _OPENMP
    const int max_thr = std::max(1, omp_get_max_threads());
#else
    const int max_thr = 1;
#endif
    std::vector<ThreadWorkspace> wss(static_cast<size_t>(max_thr));
    for (int t = 0; t < max_thr; ++t) {
      wss[static_cast<size_t>(t)].init(natom, ngroup, ncatom, nspins, false,
                                       true, false);
    }

#ifdef _OPENMP
#pragma omp parallel
#endif
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      ThreadWorkspace &ws = wss[static_cast<size_t>(tid)];
      double *__restrict__ qa_loc = ws.q_loc.data();
      double *__restrict__ qb_loc = has_beta ? (qa_loc + ncatom) : nullptr;

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
      for (int64_t line = 0; line < total_lines; ++line) {
        const int64_t iz = line / sys.ny;
        const int64_t iy = line - iz * sys.ny;
        const int32_t fort_z = sys.bo_lo[2] + static_cast<int32_t>(iz);
        if (cav_on && (fort_z < cav_iz_lo || fort_z > cav_iz_hi)) {
          continue;
        }

        bool any_line_c = false;
        const int32_t n_line = precompute_line_yz(sys, iy, iz, ws, any_line_c);
        if (n_line == 0 || !any_line_c) {
          continue;
        }

        const size_t line_base =
            static_cast<size_t>(iy) * sys.nx +
            static_cast<size_t>(iz) * sys.nx * sys.ny;
        const size_t cav_line_base =
            cav_on ? (static_cast<size_t>(iy) * sys.nx +
                      static_cast<size_t>(fort_z - cav_iz_lo) * sys.nx * sys.ny)
                   : 0;

        for (int64_t x_beg = 0; x_beg < sys.nx; x_beg += kTile) {
          const int32_t len = static_cast<int32_t>(
              std::min<int64_t>(kTile, sys.nx - x_beg));
          const size_t tile_base = line_base + static_cast<size_t>(x_beg);

          uint8_t cav_mask = 0;
          if (cav_on) {
            const double *__restrict__ cp =
                cavity + cav_line_base + static_cast<size_t>(x_beg);
            for (int32_t k = 0; k < len; ++k) {
              if (cp[k] >= eps_cavity) {
                cav_mask |= static_cast<uint8_t>(1u << k);
              }
            }
            if (cav_mask == 0) {
              continue;
            }
          } else {
            cav_mask = static_cast<uint8_t>((1u << len) - 1u);
          }

          const double *__restrict__ ra = rho_alpha + tile_base;
          const double *__restrict__ rb =
              has_beta ? (rho_beta + tile_base) : nullptr;
          bool any_rho = false;
          for (int32_t k = 0; k < len; ++k) {
            if ((cav_mask >> k) & 1u) {
              if (ra[k] != 0.0 || (has_beta && rb[k] != 0.0)) {
                any_rho = true;
                break;
              }
            }
          }
          if (!any_rho) {
            continue;
          }

          bool any_constraint_act = false;
          const int32_t n_act = filter_tile_atoms(sys, x_beg, len, n_line, ws,
                                                  any_constraint_act);
          if (n_act == 0 || !any_constraint_act) {
            continue;
          }

          const int32_t n_inact = build_inact_list(
              natom, n_act, ws.act_atoms.data(), ws.inact_atoms.data());
          compute_tile_distances<false>(sys, x_beg, len, ws);
          if (sys.adjust) {
            eval_becke_product_tile<true, false>(sys, n_act, n_inact, len, ws);
          } else {
            eval_becke_product_tile<false, false>(sys, n_act, n_inact, len, ws);
          }

          uint8_t active_mask = cav_mask;
          if (sys.should_skip) {
            active_mask &= compute_constraint_point_mask<false>(sys, len, ws);
            if (active_mask == 0) {
              continue;
            }
          }

          for (int32_t k = 0; k < len; ++k) {
            ws.sumP[k] = 0.0;
          }
          for (int32_t ia = 0; ia < n_act; ++ia) {
            const double *__restrict__ Pi =
                ws.P.data() + static_cast<size_t>(ia) * kTile;
            for (int32_t k = 0; k < len; ++k) {
              ws.sumP[k] += Pi[k];
            }
          }

          alignas(64) double wrho_a[kTile], wrho_b[kTile];
          bool any_valid = false;
          for (int32_t k = 0; k < len; ++k) {
            const double sp = ws.sumP[k];
            const bool valid =
                ((active_mask >> k) & 1u) && (std::abs(sp) > kWeightSumTol);
            const double inv_sp = valid ? (1.0 / sp) : 0.0;
            wrho_a[k] = ra[k] * inv_sp;
            if (has_beta) {
              wrho_b[k] = rb[k] * inv_sp;
            }
            any_valid = any_valid || valid;
          }
          if (!any_valid) {
            continue;
          }

          for (int32_t c = 0; c < ncatom; ++c) {
            const int32_t ca = sys.catoms0[c];
            const int32_t ia = ws.atom_to_act[ca];
            if (ia < 0) {
              continue;
            }
            const double *__restrict__ Pc =
                ws.P.data() + static_cast<size_t>(ia) * kTile;
            double acc_a = 0.0, acc_b = 0.0;
            for (int32_t k = 0; k < len; ++k) {
              const double p = Pc[k];
              acc_a += p * wrho_a[k];
              if (has_beta) {
                acc_b += p * wrho_b[k];
              }
            }
            qa_loc[c] += acc_a;
            if (has_beta) {
              qb_loc[c] += acc_b;
            }
          }
        }
      }
    }

    for (const auto &ws : wss) {
      for (int32_t c = 0; c < ncatom; ++c) {
        charges_out[c] += ws.q_loc[c];
      }
      if (has_beta) {
        for (int32_t c = 0; c < ncatom; ++c) {
          charges_out[ncatom + c] += ws.q_loc[ncatom + c];
        }
      }
    }
    for (int32_t s = 0; s < nspins; ++s) {
      for (int32_t c = 0; c < ncatom; ++c) {
        charges_out[static_cast<size_t>(s) * ncatom + c] *= dvol;
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

} // extern "C"
