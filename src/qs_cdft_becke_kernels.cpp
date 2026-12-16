/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Spatial-Pruned Becke CDFT Weight & Zero-OOM Streaming Force    */
/*----------------------------------------------------------------------------*/
#include "qs_cdft_becke_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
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

inline double min_img(double d, double L, double inv_L) noexcept {
  return d - std::round(d * inv_L) * L;
}

struct BeckeSystem {
  int32_t natom = 0;
  int32_t ncatom = 0;
  int32_t ngroup = 0;
  bool adjust = false;
  bool should_skip = false;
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
  std::vector<int32_t> catoms0; // 0-based
  std::vector<double> group_coeff_mat; // [ngroup * natom]
  std::vector<double> inv_R12;         // [natom * natom]
  std::vector<double> inv_R12_3;       // [natom * natom]
  std::vector<double> pvx, pvy, pvz;   // pair_vec [natom * natom]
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
                         const int32_t *group_atoms,
                         const double *group_coeffs) {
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
    // Pad conservative coarse-box cutoff^2 so 1-ULP rounding in filter_tile_atoms
    // never drops exact Pythagorean boundary points; exact d <= cutoffs[i] still
    // runs per grid point inside eval_becke_product_tile / force_pairs.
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
  sys.inv_R12_3.assign(nn, 0.0);
  sys.pvx.assign(nn, 0.0);
  sys.pvy.assign(nn, 0.0);
  sys.pvz.assign(nn, 0.0);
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
      const double inv_r3 = (r12 > 0.0) ? (1.0 / (r12 * r2)) : 0.0;
      const size_t ij = static_cast<size_t>(i) * natom + j;
      const size_t ji = static_cast<size_t>(j) * natom + i;
      sys.inv_R12[ij] = inv_r;
      sys.inv_R12[ji] = inv_r;
      sys.inv_R12_3[ij] = inv_r3;
      sys.inv_R12_3[ji] = inv_r3;
      sys.pvx[ij] = dx;
      sys.pvy[ij] = dy;
      sys.pvz[ij] = dz;
      sys.pvx[ji] = -dx;
      sys.pvy[ji] = -dy;
      sys.pvz[ji] = -dz;
      if (sys.adjust && aij_fort != nullptr) {
        // Fortran column-major aij(i+1, j+1) is stored at aij_fort[i + natom*j]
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
  std::vector<double> dy_line;       // [natom]
  std::vector<double> dz_line;       // [natom]
  std::vector<double> dyz2_line;     // [natom]
  std::vector<double> d_tile;        // [natom * kTile]
  std::vector<double> d_raw_tile;    // [natom * kTile] (for force cutoff mask)
  std::vector<double> dvx, dvy, dvz; // [natom * kTile]
  std::vector<int32_t> act_atoms;    // [natom]
  std::vector<int32_t> atom_to_act;  // [natom] (-1 if inactive)
  std::vector<double> P;             // [natom * kTile]
  std::vector<double> beta;          // [ngroup * natom * kTile]
  std::vector<double> sumP;          // [kTile]
  std::vector<double> sumG;          // [ngroup * kTile]
  std::vector<double> rho_g;         // [ngroup * kTile]
  std::vector<double> f_loc;         // [ngroup * 3 * natom]

  void init(int32_t natom, int32_t ngroup, bool for_force) {
    const size_t nt = static_cast<size_t>(natom) * kTile;
    dy_line.resize(natom);
    dz_line.resize(natom);
    dyz2_line.resize(natom);
    d_tile.resize(nt);
    act_atoms.resize(natom);
    atom_to_act.assign(natom, -1);
    P.resize(nt);
    sumP.resize(kTile);
    sumG.resize(static_cast<size_t>(ngroup) * kTile);
    if (for_force) {
      d_raw_tile.resize(nt);
      dvx.resize(nt);
      dvy.resize(nt);
      dvz.resize(nt);
      beta.resize(static_cast<size_t>(ngroup) * nt);
      rho_g.resize(static_cast<size_t>(ngroup) * kTile);
      f_loc.assign(static_cast<size_t>(ngroup) * 3 * natom, 0.0);
    }
  }
};

// Filter candidate active atoms for X-segment [x_beg, x_beg + len - 1] at (gy, gz).
// Populates ws.act_atoms[0..n_act-1], ws.atom_to_act, and returns
// has_constraint_active.
inline int32_t filter_tile_atoms(const BeckeSystem &sys, int64_t x_beg,
                                 int32_t len, ThreadWorkspace &ws,
                                 bool &any_constraint_act) noexcept {
  const int32_t natom = sys.natom;
  const double gx0 =
      static_cast<double>(sys.bo_lo[0] + x_beg) * sys.dr[0] + sys.shift[0];
  const double hx = 0.5 * static_cast<double>(len - 1) * sys.dr[0];
  const double gx_mid = gx0 + hx;
  const double half_Lx = 0.5 * sys.L[0];
  const bool span_fits_Lx = (hx < half_Lx);

  int32_t n_act = 0;
  bool c_act = false;
  for (int32_t a = 0; a < natom; ++a) {
    ws.atom_to_act[a] = -1;
    const double dyz2 = ws.dyz2_line[a];
    if (dyz2 > sys.cutoffs2[a]) {
      continue;
    }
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

inline void precompute_line_yz(const BeckeSystem &sys, int64_t iy, int64_t iz,
                               ThreadWorkspace &ws) noexcept {
  const double gy =
      static_cast<double>(sys.bo_lo[1] + iy) * sys.dr[1] + sys.shift[1];
  const double gz =
      static_cast<double>(sys.bo_lo[2] + iz) * sys.dr[2] + sys.shift[2];
  const int32_t natom = sys.natom;
  const double Ly = sys.L[1], inv_Ly = sys.inv_L[1];
  const double Lz = sys.L[2], inv_Lz = sys.inv_L[2];
  for (int32_t a = 0; a < natom; ++a) {
    const double dy = min_img(sys.ry[a] - gy, Ly, inv_Ly);
    const double dz = min_img(sys.rz[a] - gz, Lz, inv_Lz);
    ws.dy_line[a] = dy;
    ws.dz_line[a] = dz;
    ws.dyz2_line[a] = dy * dy + dz * dz;
  }
}

inline void compute_tile_distances(const BeckeSystem &sys, int64_t x_beg,
                                   int32_t len, bool for_force,
                                   ThreadWorkspace &ws) noexcept {
  alignas(64) double gx[kTile];
  for (int32_t k = 0; k < len; ++k) {
    gx[k] = static_cast<double>(sys.bo_lo[0] + x_beg + k) * sys.dr[0] +
            sys.shift[0];
  }
  const int32_t natom = sys.natom;
  const double Lx = sys.L[0], inv_Lx = sys.inv_L[0];
  for (int32_t a = 0; a < natom; ++a) {
    const double rxa = sys.rx[a];
    const double dya = ws.dy_line[a];
    const double dza = ws.dz_line[a];
    const double dyz2 = ws.dyz2_line[a];
    double *__restrict__ dt = ws.d_tile.data() + static_cast<size_t>(a) * kTile;
    if (for_force) {
      double *__restrict__ drt =
          ws.d_raw_tile.data() + static_cast<size_t>(a) * kTile;
      double *__restrict__ vx = ws.dvx.data() + static_cast<size_t>(a) * kTile;
      double *__restrict__ vy = ws.dvy.data() + static_cast<size_t>(a) * kTile;
      double *__restrict__ vz = ws.dvz.data() + static_cast<size_t>(a) * kTile;
      for (int32_t k = 0; k < len; ++k) {
        const double dx = min_img(rxa - gx[k], Lx, inv_Lx);
        const double d = std::sqrt(dx * dx + dyz2);
        drt[k] = d;
        const double dc = (d <= kGradTh) ? kGradTh : d;
        dt[k] = dc;
        const double inv_d = 1.0 / dc;
        vx[k] = dx * inv_d;
        vy[k] = dya * inv_d;
        vz[k] = dza * inv_d;
      }
    } else {
      for (int32_t k = 0; k < len; ++k) {
        const double dx = min_img(rxa - gx[k], Lx, inv_Lx);
        dt[k] = std::sqrt(dx * dx + dyz2);
      }
    }
  }
}

template <bool Adjust>
inline void eval_becke_product_tile(const BeckeSystem &sys, int32_t n_act,
                                    int32_t len, bool for_force,
                                    ThreadWorkspace &ws) noexcept {
  const int32_t natom = sys.natom;
  const double *__restrict__ dist_src =
      for_force ? ws.d_raw_tile.data() : ws.d_tile.data();

  for (int32_t ia = 0; ia < n_act; ++ia) {
    const int32_t i = ws.act_atoms[ia];
    const double ci = sys.cutoffs[i];
    const double *__restrict__ d_raw_i = dist_src + static_cast<size_t>(i) * kTile;
    double *__restrict__ Pi = ws.P.data() + static_cast<size_t>(ia) * kTile;
    for (int32_t k = 0; k < len; ++k) {
      Pi[k] = (d_raw_i[k] <= ci) ? 1.0 : 0.0;
    }
  }

  for (int32_t ia = 0; ia < n_act; ++ia) {
    const int32_t i = ws.act_atoms[ia];
    const double *__restrict__ di = ws.d_tile.data() + static_cast<size_t>(i) * kTile;
    double *__restrict__ Pi = ws.P.data() + static_cast<size_t>(ia) * kTile;
    const size_t row_i = static_cast<size_t>(i) * natom;

    for (int32_t j = 0; j < natom; ++j) {
      if (j == i) {
        continue;
      }
      const int32_t jb = ws.atom_to_act[j];
      // Symmetry between active atoms: only evaluate each active pair once (j > i).
      if (jb >= 0 && j < i) {
        continue;
      }
      const double *__restrict__ dj = ws.d_tile.data() + static_cast<size_t>(j) * kTile;
      const double inv_r = sys.inv_R12[row_i + j];
      const double aij_v = Adjust ? sys.aij[row_i + j] : 0.0;

      if (jb >= 0) {
        double *__restrict__ Pj = ws.P.data() + static_cast<size_t>(jb) * kTile;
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
      } else {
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
}

template <bool Adjust>
inline void accumulate_force_pairs_tile(const BeckeSystem &sys, int32_t n_act,
                                        int32_t len,
                                        ThreadWorkspace &ws) noexcept {
  const int32_t natom = sys.natom;
  const int32_t ngroup = sys.ngroup;
  const size_t g_stride = static_cast<size_t>(natom) * kTile;

  for (int32_t ia = 0; ia < n_act; ++ia) {
    const int32_t i = ws.act_atoms[ia];
    // Quick check: skip atom i if all beta[g][ia][k] are zero.
    bool i_zero = true;
    for (int32_t g = 0; g < ngroup && i_zero; ++g) {
      const double *__restrict__ bi =
          ws.beta.data() + static_cast<size_t>(g) * g_stride +
          static_cast<size_t>(ia) * kTile;
      for (int32_t k = 0; k < len; ++k) {
        if (bi[k] != 0.0) {
          i_zero = false;
          break;
        }
      }
    }

    const double *__restrict__ di = ws.d_tile.data() + static_cast<size_t>(i) * kTile;
    const double *__restrict__ vxi = ws.dvx.data() + static_cast<size_t>(i) * kTile;
    const double *__restrict__ vyi = ws.dvy.data() + static_cast<size_t>(i) * kTile;
    const double *__restrict__ vzi = ws.dvz.data() + static_cast<size_t>(i) * kTile;
    const size_t row_i = static_cast<size_t>(i) * natom;

    for (int32_t j = 0; j < natom; ++j) {
      if (j == i) {
        continue;
      }
      const int32_t jb = ws.atom_to_act[j];
      if (jb >= 0 && j < i) {
        continue;
      }

      bool pair_zero = i_zero;
      if (pair_zero && jb >= 0) {
        for (int32_t g = 0; g < ngroup && pair_zero; ++g) {
          const double *__restrict__ bj =
              ws.beta.data() + static_cast<size_t>(g) * g_stride +
              static_cast<size_t>(jb) * kTile;
          for (int32_t k = 0; k < len; ++k) {
            if (bj[k] != 0.0) {
              pair_zero = false;
              break;
            }
          }
        }
      }
      if (pair_zero) {
        continue;
      }

      const double *__restrict__ dj = ws.d_tile.data() + static_cast<size_t>(j) * kTile;
      const double *__restrict__ vxj = ws.dvx.data() + static_cast<size_t>(j) * kTile;
      const double *__restrict__ vyj = ws.dvy.data() + static_cast<size_t>(j) * kTile;
      const double *__restrict__ vzj = ws.dvz.data() + static_cast<size_t>(j) * kTile;

      const double inv_r = sys.inv_R12[row_i + j];
      const double inv_r3 = sys.inv_R12_3[row_i + j];
      const double drx_ij = sys.pvx[row_i + j] * inv_r3;
      const double dry_ij = sys.pvy[row_i + j] * inv_r3;
      const double drz_ij = sys.pvz[row_i + j] * inv_r3;
      const double aij_v = Adjust ? sys.aij[row_i + j] : 0.0;

      alignas(64) double gix[kTile], giy[kTile], giz[kTile];
      alignas(64) double gjx[kTile], gjy[kTile], gjz[kTile];
      alignas(64) double rix[kTile], riy[kTile], riz[kTile];
      alignas(64) double rjx[kTile], rjy[kTile], rjz[kTile];

      for (int32_t k = 0; k < len; ++k) {
        const double d12 = di[k] - dj[k];

        const double dmx_i = vxi[k] * inv_r - d12 * drx_ij;
        const double dmy_i = vyi[k] * inv_r - d12 * dry_ij;
        const double dmz_i = vzi[k] * inv_r - d12 * drz_ij;

        const double dmx_j = -vxj[k] * inv_r + d12 * drx_ij;
        const double dmy_j = -vyj[k] * inv_r + d12 * dry_ij;
        const double dmz_j = -vzj[k] * inv_r + d12 * drz_ij;

        const double mu_h = d12 * inv_r;
        const double mu = Adjust ? (mu_h + aij_v * (1.0 - mu_h * mu_h)) : mu_h;

        const double f1 = 1.5 * mu - 0.5 * (mu * mu * mu);
        const double df1 = 1.5 - 1.5 * (mu * mu);
        const double f2 = 1.5 * f1 - 0.5 * (f1 * f1 * f1);
        const double f3 = 1.5 * f2 - 0.5 * (f2 * f2 * f2);

        double tmp = 2.25 * df1 * (1.0 - f1 * f1) * (1.0 - f2 * f2);
        if constexpr (Adjust) {
          tmp *= (1.0 - 2.0 * mu_h * aij_v);
        }
        const double w = -0.5 * tmp;

        const double dsx_i = w * dmx_i;
        const double dsy_i = w * dmy_i;
        const double dsz_i = w * dmz_i;
        const double dsx_j = w * dmx_j;
        const double dsy_j = w * dmy_j;
        const double dsz_j = w * dmz_j;

        double s_ij = 0.5 * (1.0 - f3);
        if (std::abs(s_ij) <= kGradTh) {
          s_ij += kGradTh;
        }
        const double inv_sij = (s_ij != 0.0) ? (1.0 / s_ij) : 0.0;
        gix[k] = dsx_i * inv_sij;
        giy[k] = dsy_i * inv_sij;
        giz[k] = dsz_i * inv_sij;
        gjx[k] = dsx_j * inv_sij;
        gjy[k] = dsy_j * inv_sij;
        gjz[k] = dsz_j * inv_sij;

        if (jb >= 0) {
          double s_ji = 0.5 * (1.0 + f3);
          if (std::abs(s_ji) <= kGradTh) {
            s_ji += kGradTh;
          }
          const double inv_sji = (s_ji != 0.0) ? (1.0 / s_ji) : 0.0;
          rix[k] = -dsx_i * inv_sji;
          riy[k] = -dsy_i * inv_sji;
          riz[k] = -dsz_i * inv_sji;
          rjx[k] = -dsx_j * inv_sji;
          rjy[k] = -dsy_j * inv_sji;
          rjz[k] = -dsz_j * inv_sji;
        }
      }

      for (int32_t g = 0; g < ngroup; ++g) {
        const size_t goff = static_cast<size_t>(g) * 3 * natom;
        const double *__restrict__ bi =
            ws.beta.data() + static_cast<size_t>(g) * g_stride +
            static_cast<size_t>(ia) * kTile;
        double *__restrict__ fi = ws.f_loc.data() + goff + static_cast<size_t>(i) * 3;
        double *__restrict__ fj = ws.f_loc.data() + goff + static_cast<size_t>(j) * 3;

        double fix = 0.0, fiy = 0.0, fiz = 0.0;
        double fjx = 0.0, fjy = 0.0, fjz = 0.0;
        for (int32_t k = 0; k < len; ++k) {
          const double b = bi[k];
          fix += b * gix[k];
          fiy += b * giy[k];
          fiz += b * giz[k];
          fjx += b * gjx[k];
          fjy += b * gjy[k];
          fjz += b * gjz[k];
        }
        if (jb >= 0) {
          const double *__restrict__ bj =
              ws.beta.data() + static_cast<size_t>(g) * g_stride +
              static_cast<size_t>(jb) * kTile;
          for (int32_t k = 0; k < len; ++k) {
            const double b = bj[k];
            fix += b * rix[k];
            fiy += b * riy[k];
            fiz += b * riz[k];
            fjx += b * rjx[k];
            fjy += b * rjy[k];
            fjz += b * rjz[k];
          }
        }
        fi[0] += fix;
        fi[1] += fiy;
        fi[2] += fiz;
        fj[0] += fjx;
        fj[1] += fjy;
        fj[2] += fjz;
      }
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

} // namespace

extern "C" {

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
    const BeckeSystem sys = build_system(
        natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs,
        adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets,
        group_atoms, group_coeffs);

    const bool cav_on = (cavity_confine != 0);
    if (cav_on && cavity == nullptr) {
      size_t ngrid_xy = 0, ngrid = 0;
      if (!checked_mul(static_cast<size_t>(sys.nx), static_cast<size_t>(sys.ny),
                       ngrid_xy) ||
          !checked_mul(ngrid_xy, static_cast<size_t>(sys.nz), ngrid)) {
        return -1;
      }
      for (int32_t g = 0; g < ngroup; ++g) {
        std::memset(weight_ptrs[g], 0, ngrid * sizeof(double));
      }
      if (chk_charges) {
        for (int32_t c = 0; c < ncatom; ++c) {
          std::memset(charge_ptrs[c], 0, ngrid * sizeof(double));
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
      wss[static_cast<size_t>(t)].init(natom, ngroup, false);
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
        const size_t line_base =
            static_cast<size_t>(iy) * sys.nx +
            static_cast<size_t>(iz) * sys.nx * sys.ny;

        if (cav_on && (fort_z < cav_iz_lo || fort_z > cav_iz_hi)) {
          zero_weight_charge_tile(ngroup, ncatom, chk_charges, line_base,
                                  static_cast<int32_t>(sys.nx), weight_ptrs,
                                  charge_ptrs);
          continue;
        }

        precompute_line_yz(sys, iy, iz, ws);

        const size_t cav_line_base =
            cav_on ? (static_cast<size_t>(iy) * sys.nx +
                      static_cast<size_t>(fort_z - cav_iz_lo) * sys.nx * sys.ny)
                   : 0;

        for (int64_t x_beg = 0; x_beg < sys.nx; x_beg += kTile) {
          const int32_t len = static_cast<int32_t>(
              std::min<int64_t>(kTile, sys.nx - x_beg));
          const size_t tile_base = line_base + static_cast<size_t>(x_beg);

          bool cav_active[kTile];
          bool any_cav = false;
          if (cav_on) {
            const double *__restrict__ cp =
                cavity + cav_line_base + static_cast<size_t>(x_beg);
            for (int32_t k = 0; k < len; ++k) {
              const bool ok = (cp[k] >= eps_cavity);
              cav_active[k] = ok;
              any_cav |= ok;
            }
            if (!any_cav) {
              zero_weight_charge_tile(ngroup, ncatom, chk_charges, tile_base,
                                      len, weight_ptrs, charge_ptrs);
              continue;
            }
          } else {
            for (int32_t k = 0; k < len; ++k) {
              cav_active[k] = true;
            }
          }

          bool any_constraint_act = false;
          const int32_t n_act =
              filter_tile_atoms(sys, x_beg, len, ws, any_constraint_act);

          if (n_act == 0 || (sys.should_skip && !any_constraint_act)) {
            zero_weight_charge_tile(ngroup, ncatom, chk_charges, tile_base, len,
                                    weight_ptrs, charge_ptrs);
            continue;
          }

          compute_tile_distances(sys, x_beg, len, false, ws);
          if (sys.adjust) {
            eval_becke_product_tile<true>(sys, n_act, len, false, ws);
          } else {
            eval_becke_product_tile<false>(sys, n_act, len, false, ws);
          }

          // Check per-point constraint skip (when should_skip) + sum_P
          bool pt_skip[kTile];
          for (int32_t k = 0; k < len; ++k) {
            ws.sumP[k] = 0.0;
            pt_skip[k] = !cav_active[k];
          }
          if (sys.should_skip) {
            for (int32_t k = 0; k < len; ++k) {
              bool any_c = false;
              for (int32_t c = 0; c < ncatom; ++c) {
                const int32_t ca = sys.catoms0[c];
                if (ws.d_tile[static_cast<size_t>(ca) * kTile + k] <=
                    sys.cutoffs[ca]) {
                  any_c = true;
                  break;
                }
              }
              pt_skip[k] = pt_skip[k] || !any_c;
            }
          }

          for (int32_t ia = 0; ia < n_act; ++ia) {
            const double *__restrict__ Pi =
                ws.P.data() + static_cast<size_t>(ia) * kTile;
            for (int32_t k = 0; k < len; ++k) {
              ws.sumP[k] += Pi[k];
            }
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
          }

          for (int32_t g = 0; g < ngroup; ++g) {
            const double *__restrict__ sg =
                ws.sumG.data() + static_cast<size_t>(g) * kTile;
            double *__restrict__ wp = weight_ptrs[g] + tile_base;
            for (int32_t k = 0; k < len; ++k) {
              const double sp = ws.sumP[k];
              const bool valid = !pt_skip[k] && (std::abs(sp) > kWeightSumTol);
              wp[k] = valid ? (sg[k] / sp) : 0.0;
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
                  const double sp = ws.sumP[k];
                  const bool valid =
                      !pt_skip[k] && (std::abs(sp) > kWeightSumTol);
                  cp[k] = valid ? (Pc[k] / sp) : 0.0;
                }
              }
            }
          }
        }
      }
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
        group_atoms, group_coeffs);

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
      wss[static_cast<size_t>(t)].init(natom, ngroup, true);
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

        precompute_line_yz(sys, iy, iz, ws);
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

          bool cav_active[kTile];
          bool any_cav = false;
          if (cav_on) {
            const double *__restrict__ cp =
                cavity + cav_line_base + static_cast<size_t>(x_beg);
            for (int32_t k = 0; k < len; ++k) {
              const bool ok = (cp[k] >= eps_cavity);
              cav_active[k] = ok;
              any_cav |= ok;
            }
            if (!any_cav) {
              continue;
            }
          } else {
            for (int32_t k = 0; k < len; ++k) {
              cav_active[k] = true;
            }
          }

          // Quick skip if contracted spin density is identically 0 on active
          // points
          bool any_rho = false;
          for (int32_t g = 0; g < ngroup; ++g) {
            const double wa = spin_weights[2 * g + 0];
            const double wb = has_beta ? spin_weights[2 * g + 1] : 0.0;
            const double *__restrict__ ra = rho_alpha + tile_base;
            const double *__restrict__ rb =
                has_beta ? (rho_beta + tile_base) : ra;
            double *__restrict__ rg =
                ws.rho_g.data() + static_cast<size_t>(g) * kTile;
            for (int32_t k = 0; k < len; ++k) {
              const double val = wa * ra[k] + (has_beta ? wb * rb[k] : 0.0);
              rg[k] = cav_active[k] ? val : 0.0;
              if (rg[k] != 0.0) {
                any_rho = true;
              }
            }
          }
          if (!any_rho) {
            continue;
          }

          bool any_constraint_act = false;
          const int32_t n_act =
              filter_tile_atoms(sys, x_beg, len, ws, any_constraint_act);
          if (n_act == 0 || !any_constraint_act) {
            // Even when should_skip == 0, if no constraint atom has
            // dist<=cutoff then P_c == 0 and dP_c/dR == 0 -> dw_g/dR == 0
            // identically.
            continue;
          }

          compute_tile_distances(sys, x_beg, len, true, ws);
          if (sys.adjust) {
            eval_becke_product_tile<true>(sys, n_act, len, true, ws);
          } else {
            eval_becke_product_tile<false>(sys, n_act, len, true, ws);
          }

          bool pt_active[kTile];
          for (int32_t k = 0; k < len; ++k) {
            ws.sumP[k] = 0.0;
            pt_active[k] = cav_active[k];
          }
          if (sys.should_skip) {
            for (int32_t k = 0; k < len; ++k) {
              bool any_c = false;
              for (int32_t c = 0; c < ncatom; ++c) {
                const int32_t ca = sys.catoms0[c];
                if (ws.d_raw_tile[static_cast<size_t>(ca) * kTile + k] <=
                    sys.cutoffs[ca]) {
                  any_c = true;
                  break;
                }
              }
              pt_active[k] = pt_active[k] && any_c;
            }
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
            const bool ok = pt_active[k] && (std::abs(sp) > 0.0);
            inv_sumP[k] = ok ? (1.0 / sp) : 0.0;
            any_valid |= ok;
          }
          if (!any_valid) {
            continue;
          }

          const size_t g_stride = static_cast<size_t>(natom) * kTile;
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
              double *__restrict__ bi =
                  ws.beta.data() + static_cast<size_t>(g) * g_stride +
                  static_cast<size_t>(ia) * kTile;
              for (int32_t k = 0; k < len; ++k) {
                const double is = inv_sumP[k];
                const double wg = sg[k] * is;
                bi[k] = (rg[k] * is) * (cg - wg) * Pi[k];
              }
            }
          }

          if (sys.adjust) {
            accumulate_force_pairs_tile<true>(sys, n_act, len, ws);
          } else {
            accumulate_force_pairs_tile<false>(sys, n_act, len, ws);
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

} // extern "C"
