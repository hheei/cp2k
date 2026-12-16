#ifndef CP2K_QS_CDFT_BECKE_INTERNAL_HPP
#define CP2K_QS_CDFT_BECKE_INTERNAL_HPP

#include "qs_cdft_becke_cache.hpp"
#include "qs_cdft_becke_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace cp2k_becke_internal {

constexpr int32_t kTileLen = 8;
constexpr double kDistClamp = 1.0e-8;
constexpr double kWeightSumTol = 1.0e-6;
constexpr double kOrthoTol = 1.0e-12;

inline double anint_f64(double x) noexcept {
  return std::trunc(x + std::copysign(0x1.fffffffffffffp-2, x));
}

struct ShiftVec {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct BeckeGeometry {
  bool is_ortho = true;
  int32_t bo_lo[3] = {0, 0, 0};
  int32_t bo_hi[3] = {-1, -1, -1};
  int64_t nx = 0;
  int64_t ny = 0;
  int64_t nz = 0;
  size_t ngrid = 0;
  int32_t perd[3] = {1, 1, 1};

  // Orthorhombic fast-path constants (axis-aligned grid + orthogonal cell).
  double dr[3] = {0.0, 0.0, 0.0};
  double grid_origin[3] = {0.0, 0.0, 0.0};
  double cell_diag[3] = {0.0, 0.0, 0.0};
  double inv_cell_diag[3] = {0.0, 0.0, 0.0};

  // General triclinic constants (3x3 column-major: m[col * 3 + row]).
  double hmat[9] = {0.0};
  double h_inv[9] = {0.0};
  double dh[9] = {0.0};
  double r_in_sq = 0.0;
  std::vector<ShiftVec> shift_vecs;

  inline void min_img_vec(double dx, double dy, double dz, double &ox,
                          double &oy, double &oz) const {
    if (is_ortho) {
      ox = (perd[0] != 0)
               ? (dx - anint_f64(dx * inv_cell_diag[0]) * cell_diag[0])
               : dx;
      oy = (perd[1] != 0)
               ? (dy - anint_f64(dy * inv_cell_diag[1]) * cell_diag[1])
               : dy;
      oz = (perd[2] != 0)
               ? (dz - anint_f64(dz * inv_cell_diag[2]) * cell_diag[2])
               : dz;
      return;
    }

    if (perd[0] == 0 && perd[1] == 0 && perd[2] == 0) {
      ox = dx;
      oy = dy;
      oz = dz;
      return;
    }

    double s0 = h_inv[0] * dx + h_inv[3] * dy + h_inv[6] * dz;
    double s1 = h_inv[1] * dx + h_inv[4] * dy + h_inv[7] * dz;
    double s2 = h_inv[2] * dx + h_inv[5] * dy + h_inv[8] * dz;
    if (perd[0] != 0) {
      s0 -= anint_f64(s0);
    }
    if (perd[1] != 0) {
      s1 -= anint_f64(s1);
    }
    if (perd[2] != 0) {
      s2 -= anint_f64(s2);
    }
    double vx = hmat[0] * s0 + hmat[3] * s1 + hmat[6] * s2;
    double vy = hmat[1] * s0 + hmat[4] * s1 + hmat[7] * s2;
    double vz = hmat[2] * s0 + hmat[5] * s1 + hmat[8] * s2;
    double best_d2 = vx * vx + vy * vy + vz * vz;

    if (best_d2 > r_in_sq) {
      double bx = vx, by = vy, bz = vz;
      for (const ShiftVec &sv : shift_vecs) {
        const double cx = vx + sv.x;
        const double cy = vy + sv.y;
        const double cz = vz + sv.z;
        const double d2 = cx * cx + cy * cy + cz * cz;
        if (d2 < best_d2) {
          best_d2 = d2;
          bx = cx;
          by = cy;
          bz = cz;
        }
      }
      ox = bx;
      oy = by;
      oz = bz;
      return;
    }
    ox = vx;
    oy = vy;
    oz = vz;
  }
};

struct BeckeSystem {
  int32_t natom = 0;
  int32_t ncatom = 0;
  int32_t ngroup = 0;
  int32_t should_skip = 0;
  int32_t cavity_confine = 0;
  double eps_cavity = 0.0;
  const double *cavity = nullptr;
  int32_t cav_iz_lo = 0;
  int32_t cav_iz_hi = -1;

  BeckeGeometry geom;
  std::vector<double> atom_x;
  std::vector<double> atom_y;
  std::vector<double> atom_z;
  std::vector<double> cutoffs;
  std::vector<double> aij;
  std::vector<double> inv_R12;
  std::vector<double> pair_vec_x;
  std::vector<double> pair_vec_y;
  std::vector<double> pair_vec_z;

  std::vector<int32_t> catoms; // 0-based
  std::vector<uint8_t> is_constraint;
  std::vector<int32_t> group_offsets;
  std::vector<int32_t> group_atoms; // 0-based
  std::vector<double> group_coeffs;
  std::vector<double> group_coeff_mat; // [ngroup * natom], summed duplicates
  std::vector<uint8_t> requested; // group members and atomic charge outputs
};

// One row per atom. Adjacent X samples are the vector lanes in all pair loops.
struct alignas(64) Tile {
  double lane[kTileLen];
};

struct ThreadWorkspace {
  std::vector<Tile> distance, product, dir_x, dir_y, dir_z, gradient;
  std::vector<Tile> weight;
  std::vector<int32_t> active, line_atoms;
  std::vector<double> dy, dz;
  std::vector<double> catom_w;
  Tile inv_sum;

  explicit ThreadWorkspace(const BeckeSystem &sys, bool need_grad)
      : distance(sys.natom), product(sys.natom), weight(sys.ngroup),
        catom_w(sys.ncatom) {
    active.reserve(sys.natom);
    if (sys.geom.is_ortho) {
      line_atoms.reserve(sys.natom);
      dy.resize(sys.natom);
      dz.resize(sys.natom);
    }
    if (need_grad) {
      dir_x.resize(sys.natom);
      dir_y.resize(sys.natom);
      dir_z.resize(sys.natom);
      gradient.resize(static_cast<size_t>(sys.ngroup) * sys.natom * 3);
    }
  }
};

inline bool validate_common_inputs(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t ncatom, const int32_t *catoms,
    int32_t ngroup, const int32_t *group_offsets, const int32_t *group_atoms,
    const double *group_coeffs, int32_t cavity_confine, double eps_cavity,
    const double *cavity, int32_t cav_iz_lo, int32_t cav_iz_hi) {
  if (natom <= 0 || !bo_lo || !bo_hi || !perd || !coords || !cutoffs ||
      ngroup <= 0 || !group_offsets || !group_atoms || !group_coeffs ||
      ncatom < 0 || ncatom > natom || (ncatom > 0 && !catoms) ||
      (adjust != 0 && !aij) || !std::isfinite(eps_cavity)) {
    return false;
  }
  for (int32_t a = 0; a < natom; ++a) {
    if (!std::isfinite(coords[3 * a + 0]) ||
        !std::isfinite(coords[3 * a + 1]) ||
        !std::isfinite(coords[3 * a + 2]) || !std::isfinite(cutoffs[a]) ||
        cutoffs[a] < 0.0) {
      return false;
    }
  }
  if (adjust != 0) {
    const size_t n2 = static_cast<size_t>(natom) * natom;
    for (size_t k = 0; k < n2; ++k) {
      if (!std::isfinite(aij[k])) {
        return false;
      }
    }
  }
  for (int32_t m = 0; m < ncatom; ++m) {
    if (catoms[m] < 1 || catoms[m] > natom) {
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
    for (int32_t p = group_offsets[g]; p < group_offsets[g + 1]; ++p) {
      if (group_atoms[p] < 1 || group_atoms[p] > natom ||
          !std::isfinite(group_coeffs[p])) {
        return false;
      }
    }
  }
  const int64_t nx = static_cast<int64_t>(bo_hi[0]) - bo_lo[0] + 1;
  const int64_t ny = static_cast<int64_t>(bo_hi[1]) - bo_lo[1] + 1;
  const int64_t nz = static_cast<int64_t>(bo_hi[2]) - bo_lo[2] + 1;
  if (cavity_confine != 0 && cavity != nullptr && nx > 0 && ny > 0 && nz > 0) {
    if (cav_iz_lo <= cav_iz_hi &&
        (cav_iz_lo < bo_lo[2] || cav_iz_hi > bo_hi[2])) {
      return false;
    }
  }
  return true;
}

inline bool init_general_geometry(BeckeGeometry &geom, const int32_t bo_lo[3],
                                  const int32_t bo_hi[3], const double hmat[9],
                                  const double h_inv[9], const double dh[9],
                                  const double grid_origin[3],
                                  const int32_t perd[3]) {
  if (!hmat || !h_inv || !dh || !grid_origin) {
    return false;
  }
  for (int i = 0; i < 9; ++i) {
    if (!std::isfinite(hmat[i]) || !std::isfinite(h_inv[i]) ||
        !std::isfinite(dh[i])) {
      return false;
    }
    geom.hmat[i] = hmat[i];
    geom.h_inv[i] = h_inv[i];
    geom.dh[i] = dh[i];
  }
  for (int d = 0; d < 3; ++d) {
    if (!std::isfinite(grid_origin[d])) {
      return false;
    }
    geom.bo_lo[d] = bo_lo[d];
    geom.bo_hi[d] = bo_hi[d];
    geom.perd[d] = (perd[d] != 0) ? 1 : 0;
    geom.grid_origin[d] = grid_origin[d];
  }
  geom.nx = static_cast<int64_t>(bo_hi[0]) - bo_lo[0] + 1;
  geom.ny = static_cast<int64_t>(bo_hi[1]) - bo_lo[1] + 1;
  geom.nz = static_cast<int64_t>(bo_hi[2]) - bo_lo[2] + 1;
  if (geom.nx <= 0 || geom.ny <= 0 || geom.nz <= 0) {
    geom.ngrid = 0;
  } else {
    size_t nxy = 0;
    if (!checked_mul_size(static_cast<size_t>(geom.nx),
                          static_cast<size_t>(geom.ny), nxy) ||
        !checked_mul_size(nxy, static_cast<size_t>(geom.nz), geom.ngrid)) {
      return false;
    }
  }

  // Check determinant non-zero (cell vectors span 3D).
  const double det = hmat[0] * (hmat[4] * hmat[8] - hmat[7] * hmat[5]) -
                     hmat[3] * (hmat[1] * hmat[8] - hmat[7] * hmat[2]) +
                     hmat[6] * (hmat[1] * hmat[5] - hmat[4] * hmat[2]);
  if (!std::isfinite(det) || std::abs(det) <= 0.0) {
    return false;
  }

  // Detect orthorhombic axis-aligned grid fast path.
  const double max_hdiag =
      std::max({std::abs(hmat[0]), std::abs(hmat[4]), std::abs(hmat[8]), 1.0});
  const double max_dhdiag =
      std::max({std::abs(dh[0]), std::abs(dh[4]), std::abs(dh[8]), 1.0});
  bool ortho = (hmat[0] > 0.0 && hmat[4] > 0.0 && hmat[8] > 0.0 &&
                dh[0] > 0.0 && dh[4] > 0.0 && dh[8] > 0.0);
  for (int c = 0; c < 3 && ortho; ++c) {
    for (int r = 0; r < 3; ++r) {
      if (c != r) {
        if (std::abs(hmat[c * 3 + r]) > kOrthoTol * max_hdiag ||
            std::abs(dh[c * 3 + r]) > kOrthoTol * max_dhdiag) {
          ortho = false;
          break;
        }
      }
    }
  }
  geom.is_ortho = ortho;
  if (ortho) {
    for (int d = 0; d < 3; ++d) {
      geom.dr[d] = dh[d * 3 + d];
      geom.cell_diag[d] = hmat[d * 3 + d];
      geom.inv_cell_diag[d] = 1.0 / geom.cell_diag[d];
    }
    return true;
  }

  // Triclinic Wigner-Seitz minimum-image setup:
  // Compute conservative in-sphere radius r_in = 0.5 * min_{v in L_p \ {0}} |v|
  // across m_d in [-2*perd[d], +2*perd[d]], and precompute 3^{n_perd}-1 shift
  // vectors.
  geom.shift_vecs.clear();
  if (geom.perd[0] == 0 && geom.perd[1] == 0 && geom.perd[2] == 0) {
    geom.r_in_sq = std::numeric_limits<double>::infinity();
    return true;
  }

  double min_l2 = std::numeric_limits<double>::infinity();
  const int r0 = 2 * geom.perd[0], r1 = 2 * geom.perd[1], r2 = 2 * geom.perd[2];
  for (int m0 = -r0; m0 <= r0; ++m0) {
    for (int m1 = -r1; m1 <= r1; ++m1) {
      for (int m2 = -r2; m2 <= r2; ++m2) {
        if (m0 == 0 && m1 == 0 && m2 == 0) {
          continue;
        }
        const double vx = m0 * hmat[0] + m1 * hmat[3] + m2 * hmat[6];
        const double vy = m0 * hmat[1] + m1 * hmat[4] + m2 * hmat[7];
        const double vz = m0 * hmat[2] + m1 * hmat[5] + m2 * hmat[8];
        const double l2 = vx * vx + vy * vy + vz * vz;
        if (l2 < min_l2) {
          min_l2 = l2;
        }
      }
    }
  }
  // r_in = 0.5 * min |L| -> r_in^2 = 0.25 * min_l2.
  geom.r_in_sq = 0.25 * min_l2 * (1.0 - 1.0e-12);

  const int p0 = geom.perd[0], p1 = geom.perd[1], p2 = geom.perd[2];
  for (int m0 = -p0; m0 <= p0; ++m0) {
    for (int m1 = -p1; m1 <= p1; ++m1) {
      for (int m2 = -p2; m2 <= p2; ++m2) {
        if (m0 == 0 && m1 == 0 && m2 == 0) {
          continue;
        }
        geom.shift_vecs.push_back({m0 * hmat[0] + m1 * hmat[3] + m2 * hmat[6],
                                   m0 * hmat[1] + m1 * hmat[4] + m2 * hmat[7],
                                   m0 * hmat[2] + m1 * hmat[5] + m2 * hmat[8]});
      }
    }
  }
  return true;
}

inline void
build_becke_system(BeckeSystem &sys, int32_t natom, const BeckeGeometry &geom,
                   const double *coords, const double *cutoffs, int32_t adjust,
                   const double *aij_fort, int32_t should_skip, int32_t ncatom,
                   const int32_t *catoms, int32_t ngroup,
                   const int32_t *group_offsets, const int32_t *group_atoms,
                   const double *group_coeffs, int32_t cavity_confine,
                   double eps_cavity, const double *cavity, int32_t cav_iz_lo,
                   int32_t cav_iz_hi) {
  sys.natom = natom;
  sys.ncatom = ncatom;
  sys.ngroup = ngroup;
  sys.should_skip = should_skip;
  sys.cavity_confine = cavity_confine;
  sys.eps_cavity = eps_cavity;
  sys.cavity = cavity;
  sys.cav_iz_lo = cav_iz_lo;
  sys.cav_iz_hi = cav_iz_hi;
  sys.geom = geom;

  sys.atom_x.resize(static_cast<size_t>(natom));
  sys.atom_y.resize(static_cast<size_t>(natom));
  sys.atom_z.resize(static_cast<size_t>(natom));
  sys.cutoffs.assign(cutoffs, cutoffs + natom);

  if (geom.is_ortho) {
    // General ABI (orthorhombic fast path): grid & coords share physical frame.
    // Wrap only periodic axes toward cell midpoint along those axes.
    const double mid[3] = {
        geom.grid_origin[0] +
            0.5 * (geom.bo_lo[0] + geom.bo_hi[0]) * geom.dr[0],
        geom.grid_origin[1] +
            0.5 * (geom.bo_lo[1] + geom.bo_hi[1]) * geom.dr[1],
        geom.grid_origin[2] +
            0.5 * (geom.bo_lo[2] + geom.bo_hi[2]) * geom.dr[2]};
    for (int32_t a = 0; a < natom; ++a) {
      const double cx = coords[3 * a + 0];
      const double cy = coords[3 * a + 1];
      const double cz = coords[3 * a + 2];
      sys.atom_x[a] =
          (geom.perd[0] != 0)
              ? (cx - anint_f64((cx - mid[0]) * geom.inv_cell_diag[0]) *
                          geom.cell_diag[0])
              : cx;
      sys.atom_y[a] =
          (geom.perd[1] != 0)
              ? (cy - anint_f64((cy - mid[1]) * geom.inv_cell_diag[1]) *
                          geom.cell_diag[1])
              : cy;
      sys.atom_z[a] =
          (geom.perd[2] != 0)
              ? (cz - anint_f64((cz - mid[2]) * geom.inv_cell_diag[2]) *
                          geom.cell_diag[2])
              : cz;
    }
  } else {
    // General triclinic: wrap atom coordinate ONLY along periodic axes into
    // cell around grid center.
    const double mx = geom.grid_origin[0] +
                      0.5 * ((geom.bo_lo[0] + geom.bo_hi[0]) * geom.dh[0] +
                             (geom.bo_lo[1] + geom.bo_hi[1]) * geom.dh[3] +
                             (geom.bo_lo[2] + geom.bo_hi[2]) * geom.dh[6]);
    const double my = geom.grid_origin[1] +
                      0.5 * ((geom.bo_lo[0] + geom.bo_hi[0]) * geom.dh[1] +
                             (geom.bo_lo[1] + geom.bo_hi[1]) * geom.dh[4] +
                             (geom.bo_lo[2] + geom.bo_hi[2]) * geom.dh[7]);
    const double mz = geom.grid_origin[2] +
                      0.5 * ((geom.bo_lo[0] + geom.bo_hi[0]) * geom.dh[2] +
                             (geom.bo_lo[1] + geom.bo_hi[1]) * geom.dh[5] +
                             (geom.bo_lo[2] + geom.bo_hi[2]) * geom.dh[8]);
    for (int32_t a = 0; a < natom; ++a) {
      const double dx = coords[3 * a + 0] - mx;
      const double dy = coords[3 * a + 1] - my;
      const double dz = coords[3 * a + 2] - mz;
      const double s0 =
          geom.h_inv[0] * dx + geom.h_inv[3] * dy + geom.h_inv[6] * dz;
      const double s1 =
          geom.h_inv[1] * dx + geom.h_inv[4] * dy + geom.h_inv[7] * dz;
      const double s2 =
          geom.h_inv[2] * dx + geom.h_inv[5] * dy + geom.h_inv[8] * dz;
      const double n0 = (geom.perd[0] != 0) ? anint_f64(s0) : 0.0;
      const double n1 = (geom.perd[1] != 0) ? anint_f64(s1) : 0.0;
      const double n2 = (geom.perd[2] != 0) ? anint_f64(s2) : 0.0;
      sys.atom_x[a] =
          coords[3 * a + 0] -
          (n0 * geom.hmat[0] + n1 * geom.hmat[3] + n2 * geom.hmat[6]);
      sys.atom_y[a] =
          coords[3 * a + 1] -
          (n0 * geom.hmat[1] + n1 * geom.hmat[4] + n2 * geom.hmat[7]);
      sys.atom_z[a] =
          coords[3 * a + 2] -
          (n0 * geom.hmat[2] + n1 * geom.hmat[5] + n2 * geom.hmat[8]);
    }
  }

  const size_t n2 = static_cast<size_t>(natom) * natom;
  sys.aij.assign(n2, 0.0);
  if (adjust != 0) {
    for (int32_t i = 0; i < natom; ++i) {
      for (int32_t j = 0; j < natom; ++j) {
        // Fortran aij(iatom, jatom) col-major == row j, col i in zero-based
        // flat index j*natom+i.
        sys.aij[static_cast<size_t>(i) * natom + j] =
            aij_fort[static_cast<size_t>(j) * natom + i];
      }
    }
  }

  sys.inv_R12.assign(n2, 0.0);
  sys.pair_vec_x.assign(n2, 0.0);
  sys.pair_vec_y.assign(n2, 0.0);
  sys.pair_vec_z.assign(n2, 0.0);
  for (int32_t i = 0; i < natom - 1; ++i) {
    for (int32_t j = i + 1; j < natom; ++j) {
      double vx = 0.0, vy = 0.0, vz = 0.0;
      sys.geom.min_img_vec(sys.atom_x[i] - sys.atom_x[j],
                           sys.atom_y[i] - sys.atom_y[j],
                           sys.atom_z[i] - sys.atom_z[j], vx, vy, vz);
      const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
      const size_t ij = static_cast<size_t>(i) * natom + j;
      const size_t ji = static_cast<size_t>(j) * natom + i;
      if (r > 0.0) {
        const double ir = 1.0 / r;
        sys.inv_R12[ij] = ir;
        sys.inv_R12[ji] = ir;
      }
      sys.pair_vec_x[ij] = vx;
      sys.pair_vec_y[ij] = vy;
      sys.pair_vec_z[ij] = vz;
      sys.pair_vec_x[ji] = -vx;
      sys.pair_vec_y[ji] = -vy;
      sys.pair_vec_z[ji] = -vz;
    }
  }

  sys.catoms.resize(static_cast<size_t>(ncatom));
  sys.is_constraint.assign(static_cast<size_t>(natom), 0);
  for (int32_t m = 0; m < ncatom; ++m) {
    const int32_t a = catoms[m] - 1;
    sys.catoms[m] = a;
    sys.is_constraint[a] = 1;
  }

  const int32_t tot_g = group_offsets[ngroup];
  sys.group_offsets.assign(group_offsets, group_offsets + ngroup + 1);
  sys.group_atoms.resize(static_cast<size_t>(tot_g));
  sys.group_coeffs.assign(group_coeffs, group_coeffs + tot_g);
  sys.requested = sys.is_constraint;
  sys.group_coeff_mat.assign(static_cast<size_t>(ngroup) * natom, 0.0);
  for (int32_t g = 0; g < ngroup; ++g) {
    for (int32_t p = group_offsets[g]; p < group_offsets[g + 1]; ++p) {
      const int32_t a = group_atoms[p] - 1;
      sys.group_atoms[p] = a;
      sys.requested[a] = 1;
      sys.group_coeff_mat[static_cast<size_t>(g) * natom + a] +=
          group_coeffs[p];
    }
  }
}

// A cutoff removes an atom's own numerator, never its contribution as a
// neighbour in another atom's product. Keep every j in the inner loop.
template <bool Derivative>
inline double becke_switch(double mu, double aij, double &derivative) {
  const double nu = mu + aij * (1.0 - mu * mu);
  const double f1 = nu * (1.5 - 0.5 * nu * nu);
  const double f2 = f1 * (1.5 - 0.5 * f1 * f1);
  const double f3 = f2 * (1.5 - 0.5 * f2 * f2);
  if constexpr (Derivative) {
    derivative = -0.5 * (1.5 * (1.0 - f2 * f2)) * (1.5 * (1.0 - f1 * f1)) *
                 (1.5 * (1.0 - nu * nu)) * (1.0 - 2.0 * aij * mu);
  }
  return 0.5 * (1.0 - f3);
}

// Project the requested support onto an orthogonal X line once. These are
// conservative rejection tests only; the final cutoff uses the full distance.
inline void prepare_line(const BeckeSystem &sys, ThreadWorkspace &ws, int y,
                         int z) {
  const auto &geom = sys.geom;
  const double gy = geom.grid_origin[1] + y * geom.dr[1];
  const double gz = geom.grid_origin[2] + z * geom.dr[2];
  ws.line_atoms.clear();
  for (int i = 0; i < sys.natom; ++i) {
    double dy = sys.atom_y[i] - gy, dz = sys.atom_z[i] - gz;
    if (geom.perd[1])
      dy -= anint_f64(dy * geom.inv_cell_diag[1]) * geom.cell_diag[1];
    if (geom.perd[2])
      dz -= anint_f64(dz * geom.inv_cell_diag[2]) * geom.cell_diag[2];
    ws.dy[i] = dy;
    ws.dz[i] = dz;
    if (sys.requested[i] && std::sqrt(dy * dy + dz * dz) <= sys.cutoffs[i])
      ws.line_atoms.push_back(i);
  }
}

inline bool tile_has_support(const BeckeSystem &sys, const ThreadWorkspace &ws,
                             double midpoint, double half_width) {
  const auto &geom = sys.geom;
  for (int i : ws.line_atoms) {
    double dx = sys.atom_x[i] - midpoint;
    if (geom.perd[0])
      dx -= anint_f64(dx * geom.inv_cell_diag[0]) * geom.cell_diag[0];
    const double margin =
        16 * std::numeric_limits<double>::epsilon() *
        (geom.cell_diag[0] + std::abs(midpoint) + std::abs(sys.atom_x[i]));
    if (std::abs(dx) <= half_width + sys.cutoffs[i] + margin)
      return true;
  }
  return false;
}

template <bool NeedGrad>
inline bool evaluate_tile(const BeckeSystem &sys, ThreadWorkspace &ws,
                          int32_t x, int32_t y, int32_t z, int len,
                          const double *mask) {
  const auto &geom = sys.geom;
  const auto *dh = geom.dh;
  const double gx = geom.grid_origin[0] + y * dh[3] + z * dh[6];
  const double gy = geom.grid_origin[1] + y * dh[4] + z * dh[7];
  const double gz = geom.grid_origin[2] + y * dh[5] + z * dh[8];
  if (geom.is_ortho) {
    const double half = 0.5 * (len - 1) * geom.dr[0];
    if (!tile_has_support(sys, ws, gx + x * geom.dr[0] + half, half))
      return false;
  }
  ws.active.clear();
  bool requested = false;
  unsigned constraint_mask = 0;
  for (int i = 0; i < sys.natom; ++i) {
    auto &d = ws.distance[i];
    auto &p = ws.product[i];
    const double ax = sys.atom_x[i], ay = sys.atom_y[i], az = sys.atom_z[i];
    if (geom.is_ortho) {
      const double dy = ws.dy[i], dz = ws.dz[i];
      const double yz2 = dy * dy + dz * dz;
      for (int k = 0; k < kTileLen; ++k) {
        double dx = ax - (gx + (x + k) * geom.dr[0]);
        if (geom.perd[0])
          dx -= anint_f64(dx * geom.inv_cell_diag[0]) * geom.cell_diag[0];
        d.lane[k] = std::sqrt(dx * dx + yz2);
        if constexpr (NeedGrad) {
          const double inv = 1.0 / std::max(kDistClamp, d.lane[k]);
          ws.dir_x[i].lane[k] = dx * inv;
          ws.dir_y[i].lane[k] = dy * inv;
          ws.dir_z[i].lane[k] = dz * inv;
        }
      }
    } else {
      for (int k = 0; k < kTileLen; ++k) {
        double dx, dy, dz;
        geom.min_img_vec(ax - (gx + (x + k) * dh[0]),
                         ay - (gy + (x + k) * dh[1]),
                         az - (gz + (x + k) * dh[2]), dx, dy, dz);
        d.lane[k] = std::sqrt(dx * dx + dy * dy + dz * dz);
        if constexpr (NeedGrad) {
          const double inv = 1.0 / std::max(kDistClamp, d.lane[k]);
          ws.dir_x[i].lane[k] = dx * inv;
          ws.dir_y[i].lane[k] = dy * inv;
          ws.dir_z[i].lane[k] = dz * inv;
        }
      }
    }
    unsigned inside = 0;
    for (int k = 0; k < kTileLen; ++k) {
      const bool valid = k < len && d.lane[k] <= sys.cutoffs[i] &&
                         (!mask || mask[k] >= sys.eps_cavity);
      p.lane[k] = valid ? 1.0 : 0.0;
      inside |= static_cast<unsigned>(valid) << k;
    }
    if (inside) {
      ws.active.push_back(i);
      requested |= sys.requested[i];
      if (sys.is_constraint[i])
        constraint_mask |= inside;
    }
  }
  if (!requested)
    return false;
  Tile total{};
  for (int i : ws.active) {
    auto &p = ws.product[i];
    const auto &di = ws.distance[i];
    for (int j = 0; j < sys.natom; ++j) {
      const size_t ij = static_cast<size_t>(i) * sys.natom + j;
      const double inv = sys.inv_R12[ij];
      if (inv == 0.0)
        continue;
      const double a = sys.aij[ij];
      const auto &dj = ws.distance[j];
      for (int k = 0; k < kTileLen; ++k) {
        double unused;
        p.lane[k] *=
            becke_switch<false>((di.lane[k] - dj.lane[k]) * inv, a, unused);
      }
    }
    for (int k = 0; k < kTileLen; ++k)
      total.lane[k] += p.lane[k];
  }
  for (int k = 0; k < kTileLen; ++k) {
    const bool skip =
        sys.should_skip && sys.ncatom && !(constraint_mask & (1u << k));
    ws.inv_sum.lane[k] = !skip && std::abs(total.lane[k]) > kWeightSumTol
                             ? 1.0 / total.lane[k]
                             : 0.0;
  }
  for (int g = 0; g < sys.ngroup; ++g) {
    Tile sum{};
    for (int p = sys.group_offsets[g]; p < sys.group_offsets[g + 1]; ++p) {
      const auto &row = ws.product[sys.group_atoms[p]];
      for (int k = 0; k < kTileLen; ++k)
        sum.lane[k] += sys.group_coeffs[p] * row.lane[k];
    }
    for (int k = 0; k < kTileLen; ++k)
      ws.weight[g].lane[k] = sum.lane[k] * ws.inv_sum.lane[k];
  }
  return true;
}

// dW_g = sum_i (c_gi - W_g) P_i / sum(P) * sum_j d(log s_ij).
// Differentiate both endpoints of each directed product. This avoids an
// atom-pair Jacobian per point and uses the same P and support as the weights.
inline void differentiate_tile(const BeckeSystem &sys, ThreadWorkspace &ws) {
  std::fill(ws.gradient.begin(), ws.gradient.end(), Tile{});
  for (int g = 0; g < sys.ngroup; ++g) {
    const size_t base = static_cast<size_t>(g) * sys.natom;
    for (int i : ws.active) {
      Tile beta;
      bool nonzero = false;
      for (int k = 0; k < kTileLen; ++k) {
        beta.lane[k] = (sys.group_coeff_mat[base + i] - ws.weight[g].lane[k]) *
                       ws.product[i].lane[k] * ws.inv_sum.lane[k];
        nonzero |= beta.lane[k] != 0.0;
      }
      if (!nonzero)
        continue;
      Tile *gi = &ws.gradient[3 * (base + i)];
      for (int j = 0; j < sys.natom; ++j) {
        const size_t ij = static_cast<size_t>(i) * sys.natom + j;
        const double inv = sys.inv_R12[ij];
        if (inv == 0.0)
          continue;
        const double a = sys.aij[ij];
        const double ux = sys.pair_vec_x[ij] * inv;
        const double uy = sys.pair_vec_y[ij] * inv;
        const double uz = sys.pair_vec_z[ij] * inv;
        Tile *gj = &ws.gradient[3 * (base + j)];
        for (int k = 0; k < kTileLen; ++k) {
          const double mu =
              (ws.distance[i].lane[k] - ws.distance[j].lane[k]) * inv;
          double ds;
          const double s = becke_switch<true>(mu, a, ds);
          const double den = std::abs(s) <= kDistClamp ? s + kDistClamp : s;
          const double scale =
              den != 0.0 ? beta.lane[k] * (ds / den) * inv : 0.0;
          gi[0].lane[k] += scale * (ws.dir_x[i].lane[k] - mu * ux);
          gi[1].lane[k] += scale * (ws.dir_y[i].lane[k] - mu * uy);
          gi[2].lane[k] += scale * (ws.dir_z[i].lane[k] - mu * uz);
          gj[0].lane[k] -= scale * (ws.dir_x[j].lane[k] - mu * ux);
          gj[1].lane[k] -= scale * (ws.dir_y[j].lane[k] - mu * uy);
          gj[2].lane[k] -= scale * (ws.dir_z[j].lane[k] - mu * uz);
        }
      }
    }
  }
}

template <bool NeedGrad, typename ZeroSpan, typename Consume>
inline void for_each_becke_tile(const BeckeSystem &sys, ZeroSpan zero,
                                Consume consume) {
  const auto &geom = sys.geom;
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
#ifdef _OPENMP
    const int tid = omp_get_thread_num();
#else
    const int tid = 0;
#endif
    ThreadWorkspace ws(sys, NeedGrad);
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(dynamic, 4)
#endif
    for (int64_t iz = 0; iz < geom.nz; ++iz) {
      for (int64_t iy = 0; iy < geom.ny; ++iy) {
        const int32_t z = geom.bo_lo[2] + iz, y = geom.bo_lo[1] + iy;
        const size_t line = (iz * geom.ny + iy) * geom.nx;
        const double *mask = nullptr;
        if (sys.cavity_confine) {
          if (!sys.cavity || z < sys.cav_iz_lo || z > sys.cav_iz_hi) {
            zero(line, geom.nx, z);
            continue;
          }
          mask = sys.cavity + ((z - sys.cav_iz_lo) * geom.ny + iy) * geom.nx;
        }
        if (geom.is_ortho) {
          prepare_line(sys, ws, y, z);
          if (ws.line_atoms.empty()) {
            zero(line, geom.nx, z);
            continue;
          }
        }
        for (int64_t ix = 0; ix < geom.nx; ix += kTileLen) {
          const int len = std::min<int64_t>(kTileLen, geom.nx - ix);
          if ((mask &&
               std::none_of(mask + ix, mask + ix + len,
                            [&](double v) { return v >= sys.eps_cavity; })) ||
              !evaluate_tile<NeedGrad>(sys, ws, geom.bo_lo[0] + ix, y, z, len,
                                       mask ? mask + ix : nullptr)) {
            zero(line + ix, len, z);
            continue;
          }
          if constexpr (NeedGrad)
            differentiate_tile(sys, ws);
          consume(tid, line + ix, len, z, ws);
        }
      }
    }
  }
}

// Consumer driver: weights, dense atomic charges, sparse cache, and/or stored
// gradients.
inline int32_t run_eval_driver(const BeckeSystem &sys,
                               double *const *weight_ptrs,
                               double *const *charge_ptrs, int32_t build_cache,
                               cp2k_hpc_becke_charge_cache **cache_out,
                               int32_t grad_iz_lo, int32_t grad_iz_hi,
                               double *const *gradient_ptrs) {
  if (build_cache != 0 && !cache_out) {
    return -1;
  }
  if (cache_out) {
    cp2k_hpc_becke_charge_cache_destroy(cache_out);
  }

  const bool do_weights = (weight_ptrs != nullptr);
  const bool do_charges = (charge_ptrs != nullptr);
  const bool do_cache = (build_cache != 0);
  const bool do_grad = (gradient_ptrs != nullptr && grad_iz_lo <= grad_iz_hi);

  if (do_weights) {
    for (int32_t g = 0; g < sys.ngroup; ++g) {
      if (!weight_ptrs[g]) {
        return -1;
      }
    }
  }
  if (do_charges) {
    if (sys.ncatom <= 0) {
      return -1;
    }
    for (int32_t m = 0; m < sys.ncatom; ++m) {
      if (!charge_ptrs[m]) {
        return -1;
      }
    }
  }
  if (do_grad) {
    if (grad_iz_lo < sys.geom.bo_lo[2] || grad_iz_hi > sys.geom.bo_hi[2]) {
      return -1;
    }
    for (int32_t g = 0; g < sys.ngroup; ++g) {
      if (!gradient_ptrs[g]) {
        return -1;
      }
    }
  }

  const size_t ngrid = sys.geom.ngrid;
  if (ngrid == 0) {
    return 0;
  }

#ifdef _OPENMP
  const int max_threads = std::max(1, omp_get_max_threads());
#else
  const int max_threads = 1;
#endif
  SparseCacheCollector cache_col;
  if (do_cache) {
    cache_col.init(sys.ncatom, ngrid, max_threads);
  }

  const int32_t natom = sys.natom;
  const int32_t ncatom = sys.ncatom;
  const int32_t ngroup = sys.ngroup;
  const size_t nxy = static_cast<size_t>(sys.geom.nx) * sys.geom.ny;
  const size_t first =
      do_grad ? static_cast<size_t>(grad_iz_lo - sys.geom.bo_lo[2]) * nxy : 0;
  const size_t stride = 3 * static_cast<size_t>(natom);
  auto zero = [&](size_t beg, size_t len, int32_t z) {
    for (int g = 0; g < ngroup; ++g) {
      if (do_weights)
        std::fill_n(weight_ptrs[g] + beg, len, 0.0);
      if (do_grad && z >= grad_iz_lo && z <= grad_iz_hi)
        std::fill_n(gradient_ptrs[g] + (beg - first) * stride, len * stride,
                    0.0);
    }
    if (do_charges)
      for (int c = 0; c < ncatom; ++c)
        std::fill_n(charge_ptrs[c] + beg, len, 0.0);
  };
  auto store = [&](int tid, size_t beg, int len, int32_t z,
                   ThreadWorkspace &ws) {
    for (int g = 0; g < ngroup; ++g) {
      if (do_weights)
        std::copy_n(ws.weight[g].lane, len, weight_ptrs[g] + beg);
      if (do_grad && z >= grad_iz_lo && z <= grad_iz_hi) {
        for (int k = 0; k < len; ++k) {
          double *out = gradient_ptrs[g] + (beg + k - first) * stride;
          for (size_t a = 0; a < stride; ++a)
            out[a] = ws.gradient[g * stride + a].lane[k];
        }
      }
    }
    if (do_charges || do_cache) {
      for (int k = 0; k < len; ++k) {
        for (int c = 0; c < ncatom; ++c) {
          const double w =
              ws.product[sys.catoms[c]].lane[k] * ws.inv_sum.lane[k];
          if (do_charges)
            charge_ptrs[c][beg + k] = w;
          if (do_cache)
            ws.catom_w[c] = w;
        }
        if (do_cache)
          cache_col.append_point(tid, beg + k, ws.catom_w.data());
      }
    }
  };
  if (do_grad)
    for_each_becke_tile<true>(sys, zero, store);
  else
    for_each_becke_tile<false>(sys, zero, store);

  if (do_cache) {
    *cache_out = cache_col.finalize();
  }
  return 0;
}

inline int32_t run_force_driver(const BeckeSystem &sys, int32_t nspins,
                                const double *rho_alpha, const double *rho_beta,
                                const double *spin_weights,
                                double *integrated_out) {
  if ((nspins != 1 && nspins != 2) || !spin_weights || !integrated_out) {
    return -1;
  }
  for (int32_t g = 0; g < 2 * sys.ngroup; ++g) {
    if (!std::isfinite(spin_weights[g])) {
      return -1;
    }
  }
  const size_t out_len = static_cast<size_t>(sys.ngroup) * 3 * sys.natom;
  std::fill(integrated_out, integrated_out + out_len, 0.0);
  if (sys.geom.ngrid == 0) {
    return 0;
  }
  if (!rho_alpha || (nspins == 2 && !rho_beta)) {
    return -1;
  }

#ifdef _OPENMP
  const int max_threads = std::max(1, omp_get_max_threads());
#else
  const int max_threads = 1;
#endif
  std::vector<double> tls_int(static_cast<size_t>(max_threads) * out_len, 0.0);
  for_each_becke_tile<true>(
      sys, [](size_t, size_t, int32_t) {},
      [&](int tid, size_t beg, int len, int32_t, const ThreadWorkspace &ws) {
        double *acc = tls_int.data() + static_cast<size_t>(tid) * out_len;
        for (int g = 0; g < sys.ngroup; ++g) {
          Tile pref{};
          for (int k = 0; k < len; ++k)
            pref.lane[k] =
                spin_weights[2 * g] * rho_alpha[beg + k] +
                (nspins == 2 ? spin_weights[2 * g + 1] * rho_beta[beg + k]
                             : 0.0);
          for (size_t a = 3ULL * g * sys.natom; a < 3ULL * (g + 1) * sys.natom;
               ++a) {
            double sum = 0.0;
            for (int k = 0; k < kTileLen; ++k)
              sum += pref.lane[k] * ws.gradient[a].lane[k];
            acc[a] += sum;
          }
        }
      });

  for (int t = 0; t < max_threads; ++t) {
    const double *acc = tls_int.data() + static_cast<size_t>(t) * out_len;
    for (size_t k = 0; k < out_len; ++k) {
      integrated_out[k] += acc[k];
    }
  }
  return 0;
}

inline int32_t run_atomic_charges_driver(const BeckeSystem &sys, int32_t nspins,
                                         double dvol, const double *rho_alpha,
                                         const double *rho_beta,
                                         double *charges_out) {
  if ((nspins != 1 && nspins != 2) || !std::isfinite(dvol) || dvol < 0.0) {
    return -1;
  }
  if (sys.ncatom == 0) {
    return 0;
  }
  if (!charges_out) {
    return -1;
  }
  const size_t total_out = static_cast<size_t>(nspins) * sys.ncatom;
  std::fill(charges_out, charges_out + total_out, 0.0);
  if (sys.geom.ngrid == 0) {
    return 0;
  }
  if (!rho_alpha || (nspins == 2 && !rho_beta)) {
    return -1;
  }

#ifdef _OPENMP
  const int max_threads = std::max(1, omp_get_max_threads());
#else
  const int max_threads = 1;
#endif
  std::vector<double> tls_q(static_cast<size_t>(max_threads) * total_out, 0.0);
  const int32_t ncatom = sys.ncatom;

  for_each_becke_tile<false>(
      sys, [](size_t, size_t, int32_t) {},
      [&](int tid, size_t beg, int len, int32_t, const ThreadWorkspace &ws) {
        double *q = tls_q.data() + static_cast<size_t>(tid) * total_out;
        for (int c = 0; c < ncatom; ++c) {
          const auto &p = ws.product[sys.catoms[c]];
          for (int k = 0; k < len; ++k) {
            const double w = p.lane[k] * ws.inv_sum.lane[k];
            q[c] += w * rho_alpha[beg + k];
            if (nspins == 2)
              q[ncatom + c] += w * rho_beta[beg + k];
          }
        }
      });

  for (int t = 0; t < max_threads; ++t) {
    const double *lq = tls_q.data() + static_cast<size_t>(t) * total_out;
    for (size_t k = 0; k < total_out; ++k) {
      charges_out[k] += lq[k];
    }
  }
  for (size_t k = 0; k < total_out; ++k) {
    charges_out[k] *= dvol;
  }
  return 0;
}

} // namespace cp2k_becke_internal

#endif // CP2K_QS_CDFT_BECKE_INTERNAL_HPP
