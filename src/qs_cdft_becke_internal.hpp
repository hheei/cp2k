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

constexpr int32_t kTileLen = 128;
constexpr double kDistClamp = 1.0e-8;
constexpr double kWeightSumTol = 1.0e-6;
constexpr double kOrthoTol = 1.0e-12;

inline double fort_modulo(double a, double p) {
  return a - std::floor(a / p) * p;
}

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
  bool legacy_wrap_all_axes = false;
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
      if (legacy_wrap_all_axes || perd[0] != 0) {
        ox = dx - anint_f64(dx * inv_cell_diag[0]) * cell_diag[0];
      } else {
        ox = dx;
      }
      if (legacy_wrap_all_axes || perd[1] != 0) {
        oy = dy - anint_f64(dy * inv_cell_diag[1]) * cell_diag[1];
      } else {
        oy = dy;
      }
      if (legacy_wrap_all_axes || perd[2] != 0) {
        oz = dz - anint_f64(dz * inv_cell_diag[2]) * cell_diag[2];
      } else {
        oz = dz;
      }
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
  int32_t adjust = 0;
  int32_t should_skip = 0;
  int32_t cavity_confine = 0;
  double eps_cavity = 0.0;
  const double *cavity = nullptr;
  int32_t cav_iz_lo = 0;
  int32_t cav_iz_hi = -1;
  bool force_consistent_support = true;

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
  std::vector<uint8_t> atom_in_group;    // [ngroup * natom]
  std::vector<double> group_coeff_mat;   // [ngroup * natom] (summed duplicates)
  std::vector<int32_t> atom_catom_slot;  // [natom], -1 if not constraint atom
};

struct ThreadWorkspace {
  std::vector<int32_t> active_pos; // active local ix within tile
  std::vector<double> d_raw;       // [natom * kTileLen]
  std::vector<double> dv_x;        // [natom * kTileLen]
  std::vector<double> dv_y;        // [natom * kTileLen]
  std::vector<double> dv_z;        // [natom * kTileLen]
  std::vector<double> P;           // [natom * kTileLen]
  std::vector<double> sum_all;     // [kTileLen]
  std::vector<double> sum_grp;     // [ngroup * kTileLen]
  std::vector<uint8_t> skip_pt;    // [kTileLen]
  std::vector<double> catom_w;     // [ncatom]

  // Gradient / force scratch (per active point)
  std::vector<double> dist_clamp;    // [natom]
  std::vector<double> dir_x;         // [natom]
  std::vector<double> dir_y;         // [natom]
  std::vector<double> dir_z;         // [natom]
  std::vector<double> dPi_dRi_x;     // [natom]
  std::vector<double> dPi_dRi_y;     // [natom]
  std::vector<double> dPi_dRi_z;     // [natom]
  std::vector<double> dPi_dRj_x;     // [natom * natom]
  std::vector<double> dPi_dRj_y;     // [natom * natom]
  std::vector<double> dPi_dRj_z;     // [natom * natom]
  std::vector<double> d_sum_Pm_x;    // [natom]
  std::vector<double> d_sum_Pm_y;    // [natom]
  std::vector<double> d_sum_Pm_z;    // [natom]
  std::vector<double> d_sum_grp_x;   // [ngroup * natom]
  std::vector<double> d_sum_grp_y;   // [ngroup * natom]
  std::vector<double> d_sum_grp_z;   // [ngroup * natom]
  std::vector<uint8_t> skip_atom;    // [natom]

  void resize(int32_t natom, int32_t ncatom, int32_t ngroup, bool need_grad) {
    const size_t tsz = static_cast<size_t>(natom) * kTileLen;
    active_pos.resize(kTileLen);
    d_raw.resize(tsz);
    P.resize(tsz);
    sum_all.resize(kTileLen);
    sum_grp.resize(static_cast<size_t>(ngroup) * kTileLen);
    skip_pt.resize(kTileLen);
    if (ncatom > 0) {
      catom_w.resize(static_cast<size_t>(ncatom));
    }
    if (need_grad) {
      dv_x.resize(tsz);
      dv_y.resize(tsz);
      dv_z.resize(tsz);
      dist_clamp.resize(static_cast<size_t>(natom));
      dir_x.resize(static_cast<size_t>(natom));
      dir_y.resize(static_cast<size_t>(natom));
      dir_z.resize(static_cast<size_t>(natom));
      dPi_dRi_x.resize(static_cast<size_t>(natom));
      dPi_dRi_y.resize(static_cast<size_t>(natom));
      dPi_dRi_z.resize(static_cast<size_t>(natom));
      dPi_dRj_x.resize(static_cast<size_t>(natom) * natom);
      dPi_dRj_y.resize(static_cast<size_t>(natom) * natom);
      dPi_dRj_z.resize(static_cast<size_t>(natom) * natom);
      d_sum_Pm_x.resize(static_cast<size_t>(natom));
      d_sum_Pm_y.resize(static_cast<size_t>(natom));
      d_sum_Pm_z.resize(static_cast<size_t>(natom));
      d_sum_grp_x.resize(static_cast<size_t>(ngroup) * natom);
      d_sum_grp_y.resize(static_cast<size_t>(ngroup) * natom);
      d_sum_grp_z.resize(static_cast<size_t>(ngroup) * natom);
      skip_atom.resize(static_cast<size_t>(natom));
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
    if (!std::isfinite(coords[3 * a + 0]) || !std::isfinite(coords[3 * a + 1]) ||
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

inline bool init_ortho_geometry(BeckeGeometry &geom, const int32_t bo_lo[3],
                                const int32_t bo_hi[3], const double dr[3],
                                const double shift[3],
                                const double cell_diag[3],
                                const int32_t perd[3],
                                bool legacy_wrap_all_axes) {
  if (!dr || !shift || !cell_diag) {
    return false;
  }
  for (int d = 0; d < 3; ++d) {
    if (!std::isfinite(dr[d]) || dr[d] <= 0.0 || !std::isfinite(shift[d]) ||
        !std::isfinite(cell_diag[d]) || cell_diag[d] <= 0.0) {
      return false;
    }
    geom.bo_lo[d] = bo_lo[d];
    geom.bo_hi[d] = bo_hi[d];
    geom.perd[d] = (perd[d] != 0) ? 1 : 0;
    geom.dr[d] = dr[d];
    geom.grid_origin[d] = shift[d];
    geom.cell_diag[d] = cell_diag[d];
    geom.inv_cell_diag[d] = 1.0 / cell_diag[d];
  }
  geom.is_ortho = true;
  geom.legacy_wrap_all_axes = legacy_wrap_all_axes;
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
  return true;
}

inline bool init_general_geometry(BeckeGeometry &geom, const int32_t bo_lo[3],
                                  const int32_t bo_hi[3],
                                  const double hmat[9], const double h_inv[9],
                                  const double dh[9],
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
  geom.legacy_wrap_all_axes = false;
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
  const double det =
      hmat[0] * (hmat[4] * hmat[8] - hmat[7] * hmat[5]) -
      hmat[3] * (hmat[1] * hmat[8] - hmat[7] * hmat[2]) +
      hmat[6] * (hmat[1] * hmat[5] - hmat[4] * hmat[2]);
  if (!std::isfinite(det) || std::abs(det) <= 0.0) {
    return false;
  }

  // Detect orthorhombic axis-aligned grid fast path.
  const double max_hdiag = std::max(
      {std::abs(hmat[0]), std::abs(hmat[4]), std::abs(hmat[8]), 1.0});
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
  // across m_d in [-2*perd[d], +2*perd[d]], and precompute 3^{n_perd}-1 shift vectors.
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
        const double vx =
            m0 * hmat[0] + m1 * hmat[3] + m2 * hmat[6];
        const double vy =
            m0 * hmat[1] + m1 * hmat[4] + m2 * hmat[7];
        const double vz =
            m0 * hmat[2] + m1 * hmat[5] + m2 * hmat[8];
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
        geom.shift_vecs.push_back(
            {m0 * hmat[0] + m1 * hmat[3] + m2 * hmat[6],
             m0 * hmat[1] + m1 * hmat[4] + m2 * hmat[7],
             m0 * hmat[2] + m1 * hmat[5] + m2 * hmat[8]});
      }
    }
  }
  return true;
}

inline void build_becke_system(
    BeckeSystem &sys, int32_t natom, const BeckeGeometry &geom,
    const double *coords, const double *cutoffs, int32_t adjust,
    const double *aij_fort, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, bool legacy_centered_frame,
    bool force_consistent_support) {
  sys.natom = natom;
  sys.ncatom = ncatom;
  sys.ngroup = ngroup;
  sys.adjust = adjust;
  sys.should_skip = should_skip;
  sys.cavity_confine = cavity_confine;
  sys.eps_cavity = eps_cavity;
  sys.cavity = cavity;
  sys.cav_iz_lo = cav_iz_lo;
  sys.cav_iz_hi = cav_iz_hi;
  sys.force_consistent_support = force_consistent_support;
  sys.geom = geom;

  sys.atom_x.resize(static_cast<size_t>(natom));
  sys.atom_y.resize(static_cast<size_t>(natom));
  sys.atom_z.resize(static_cast<size_t>(natom));
  sys.cutoffs.assign(cutoffs, cutoffs + natom);

  if (geom.is_ortho && legacy_centered_frame) {
    // Legacy centered grid ABI: grid is centered around (0,0,0), coords around 0.5*cell_diag.
    for (int32_t a = 0; a < natom; ++a) {
      const double cx = coords[3 * a + 0];
      const double cy = coords[3 * a + 1];
      const double cz = coords[3 * a + 2];
      sys.atom_x[a] = (geom.legacy_wrap_all_axes || geom.perd[0] != 0)
                          ? (fort_modulo(cx, geom.cell_diag[0]) -
                             0.5 * geom.cell_diag[0])
                          : (cx - 0.5 * geom.cell_diag[0]);
      sys.atom_y[a] = (geom.legacy_wrap_all_axes || geom.perd[1] != 0)
                          ? (fort_modulo(cy, geom.cell_diag[1]) -
                             0.5 * geom.cell_diag[1])
                          : (cy - 0.5 * geom.cell_diag[1]);
      sys.atom_z[a] = (geom.legacy_wrap_all_axes || geom.perd[2] != 0)
                          ? (fort_modulo(cz, geom.cell_diag[2]) -
                             0.5 * geom.cell_diag[2])
                          : (cz - 0.5 * geom.cell_diag[2]);
    }
  } else if (geom.is_ortho) {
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
    // General triclinic: wrap atom coordinate ONLY along periodic axes into cell around grid center.
    const double mx =
        geom.grid_origin[0] +
        0.5 * ((geom.bo_lo[0] + geom.bo_hi[0]) * geom.dh[0] +
               (geom.bo_lo[1] + geom.bo_hi[1]) * geom.dh[3] +
               (geom.bo_lo[2] + geom.bo_hi[2]) * geom.dh[6]);
    const double my =
        geom.grid_origin[1] +
        0.5 * ((geom.bo_lo[0] + geom.bo_hi[0]) * geom.dh[1] +
               (geom.bo_lo[1] + geom.bo_hi[1]) * geom.dh[4] +
               (geom.bo_lo[2] + geom.bo_hi[2]) * geom.dh[7]);
    const double mz =
        geom.grid_origin[2] +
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
      sys.atom_x[a] = coords[3 * a + 0] -
                      (n0 * geom.hmat[0] + n1 * geom.hmat[3] + n2 * geom.hmat[6]);
      sys.atom_y[a] = coords[3 * a + 1] -
                      (n0 * geom.hmat[1] + n1 * geom.hmat[4] + n2 * geom.hmat[7]);
      sys.atom_z[a] = coords[3 * a + 2] -
                      (n0 * geom.hmat[2] + n1 * geom.hmat[5] + n2 * geom.hmat[8]);
    }
  }

  const size_t n2 = static_cast<size_t>(natom) * natom;
  sys.aij.assign(n2, 0.0);
  if (adjust != 0) {
    for (int32_t i = 0; i < natom; ++i) {
      for (int32_t j = 0; j < natom; ++j) {
        // Fortran aij(iatom, jatom) col-major == row j, col i in zero-based flat index j*natom+i.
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
  sys.atom_catom_slot.assign(static_cast<size_t>(natom), -1);
  for (int32_t m = 0; m < ncatom; ++m) {
    const int32_t a = catoms[m] - 1;
    sys.catoms[m] = a;
    sys.is_constraint[a] = 1;
    sys.atom_catom_slot[a] = m;
  }

  const int32_t tot_g = group_offsets[ngroup];
  sys.group_offsets.assign(group_offsets, group_offsets + ngroup + 1);
  sys.group_atoms.resize(static_cast<size_t>(tot_g));
  sys.group_coeffs.assign(group_coeffs, group_coeffs + tot_g);
  sys.atom_in_group.assign(static_cast<size_t>(ngroup) * natom, 0);
  sys.group_coeff_mat.assign(static_cast<size_t>(ngroup) * natom, 0.0);
  for (int32_t g = 0; g < ngroup; ++g) {
    for (int32_t p = group_offsets[g]; p < group_offsets[g + 1]; ++p) {
      const int32_t a = group_atoms[p] - 1;
      sys.group_atoms[p] = a;
      sys.atom_in_group[static_cast<size_t>(g) * natom + a] = 1;
      sys.group_coeff_mat[static_cast<size_t>(g) * natom + a] += group_coeffs[p];
    }
  }
}

inline void becke_switch_val(double mu, int32_t adjust, double aij,
                             double &s_ij, double &s_ji) {
  double nu = mu;
  if (adjust != 0) {
    nu = mu + aij * (1.0 - mu * mu);
  }
  const double f1 = nu * (1.5 - 0.5 * nu * nu);
  const double f2 = f1 * (1.5 - 0.5 * f1 * f1);
  const double f3 = f2 * (1.5 - 0.5 * f2 * f2);
  s_ij = 0.5 * (1.0 - f3);
  s_ji = 0.5 * (1.0 + f3);
}

inline void becke_switch_val_deriv(double mu, int32_t adjust, double aij,
                                   double &s_ij, double &s_ji,
                                   double &ds_dmu) {
  double nu = mu;
  double dnu_dmu = 1.0;
  if (adjust != 0) {
    nu = mu + aij * (1.0 - mu * mu);
    dnu_dmu = 1.0 - 2.0 * aij * mu;
  }
  const double df1 = 1.5 * (1.0 - nu * nu);
  const double f1 = nu * (1.5 - 0.5 * nu * nu);
  const double df2 = 1.5 * (1.0 - f1 * f1);
  const double f2 = f1 * (1.5 - 0.5 * f1 * f1);
  const double df3 = 1.5 * (1.0 - f2 * f2);
  const double f3 = f2 * (1.5 - 0.5 * f2 * f2);
  s_ij = 0.5 * (1.0 - f3);
  s_ji = 0.5 * (1.0 + f3);
  ds_dmu = -0.5 * df3 * df2 * df1 * dnu_dmu;
}

// Compute active-point cell functions, group sums, and optionally gradients.
template <bool NeedGrad>
inline void eval_tile_core(const BeckeSystem &sys, ThreadWorkspace &ws,
                           int32_t nact, int32_t j_y, int32_t i_z) {
  const int32_t natom = sys.natom;
  const int32_t ngroup = sys.ngroup;
  const int32_t ncatom = sys.ncatom;
  const bool do_skip = (sys.should_skip != 0);
  const double gy = static_cast<double>(j_y);
  const double gz = static_cast<double>(i_z);

  double base_x = 0.0, base_y = 0.0, base_z = 0.0;
  double step_x0 = 0.0, step_x1 = 0.0, step_x2 = 0.0;
  if (sys.geom.is_ortho) {
    base_y = gy * sys.geom.dr[1] + sys.geom.grid_origin[1];
    base_z = gz * sys.geom.dr[2] + sys.geom.grid_origin[2];
    step_x0 = sys.geom.dr[0];
  } else {
    base_x = sys.geom.grid_origin[0] + gy * sys.geom.dh[3] + gz * sys.geom.dh[6];
    base_y = sys.geom.grid_origin[1] + gy * sys.geom.dh[4] + gz * sys.geom.dh[7];
    base_z = sys.geom.grid_origin[2] + gy * sys.geom.dh[5] + gz * sys.geom.dh[8];
    step_x0 = sys.geom.dh[0];
    step_x1 = sys.geom.dh[1];
    step_x2 = sys.geom.dh[2];
  }

  // Distance calculation across active tile points.
  for (int32_t a = 0; a < natom; ++a) {
    const double ax = sys.atom_x[a];
    const double ay = sys.atom_y[a];
    const double az = sys.atom_z[a];
    double *dr_ptr = ws.d_raw.data() + static_cast<size_t>(a) * kTileLen;
    if (sys.geom.is_ortho) {
      double oy = 0.0, oz = 0.0;
      const double dy = ay - base_y;
      const double dz = az - base_z;
      if (sys.geom.legacy_wrap_all_axes || sys.geom.perd[1] != 0) {
        oy = dy - anint_f64(dy * sys.geom.inv_cell_diag[1]) *
                      sys.geom.cell_diag[1];
      } else {
        oy = dy;
      }
      if (sys.geom.legacy_wrap_all_axes || sys.geom.perd[2] != 0) {
        oz = dz - anint_f64(dz * sys.geom.inv_cell_diag[2]) *
                      sys.geom.cell_diag[2];
      } else {
        oz = dz;
      }
      const double yz2 = oy * oy + oz * oz;
      if constexpr (NeedGrad) {
        double *vx_ptr = ws.dv_x.data() + static_cast<size_t>(a) * kTileLen;
        double *vy_ptr = ws.dv_y.data() + static_cast<size_t>(a) * kTileLen;
        double *vz_ptr = ws.dv_z.data() + static_cast<size_t>(a) * kTileLen;
        for (int32_t m = 0; m < nact; ++m) {
          const double gx =
              static_cast<double>(ws.active_pos[m] + sys.geom.bo_lo[0]) *
                  step_x0 +
              sys.geom.grid_origin[0];
          const double dx = ax - gx;
          const double ox =
              (sys.geom.legacy_wrap_all_axes || sys.geom.perd[0] != 0)
                  ? (dx - anint_f64(dx * sys.geom.inv_cell_diag[0]) *
                              sys.geom.cell_diag[0])
                  : dx;
          vx_ptr[m] = ox;
          vy_ptr[m] = oy;
          vz_ptr[m] = oz;
          dr_ptr[m] = std::sqrt(ox * ox + yz2);
        }
      } else {
        for (int32_t m = 0; m < nact; ++m) {
          const double gx =
              static_cast<double>(ws.active_pos[m] + sys.geom.bo_lo[0]) *
                  step_x0 +
              sys.geom.grid_origin[0];
          const double dx = ax - gx;
          const double ox =
              (sys.geom.legacy_wrap_all_axes || sys.geom.perd[0] != 0)
                  ? (dx - anint_f64(dx * sys.geom.inv_cell_diag[0]) *
                              sys.geom.cell_diag[0])
                  : dx;
          dr_ptr[m] = std::sqrt(ox * ox + yz2);
        }
      }
    } else {
      double *vx_ptr =
          NeedGrad ? (ws.dv_x.data() + static_cast<size_t>(a) * kTileLen)
                   : nullptr;
      double *vy_ptr =
          NeedGrad ? (ws.dv_y.data() + static_cast<size_t>(a) * kTileLen)
                   : nullptr;
      double *vz_ptr =
          NeedGrad ? (ws.dv_z.data() + static_cast<size_t>(a) * kTileLen)
                   : nullptr;
      for (int32_t m = 0; m < nact; ++m) {
        const double kx = static_cast<double>(ws.active_pos[m] + sys.geom.bo_lo[0]);
        const double gpx = base_x + kx * step_x0;
        const double gpy = base_y + kx * step_x1;
        const double gpz = base_z + kx * step_x2;
        double ox = 0.0, oy = 0.0, oz = 0.0;
        sys.geom.min_img_vec(ax - gpx, ay - gpy, az - gpz, ox, oy, oz);
        if constexpr (NeedGrad) {
          vx_ptr[m] = ox;
          vy_ptr[m] = oy;
          vz_ptr[m] = oz;
        }
        dr_ptr[m] = std::sqrt(ox * ox + oy * oy + oz * oz);
      }
    }
  }

  if constexpr (!NeedGrad) {
    // Pure value evaluation (weight / dense atomic charges / sparse cache / atomic charges streaming).
    for (int32_t m = 0; m < nact; ++m) {
      int32_t nskipped = 0;
      bool aborted = false;
      for (int32_t a = 0; a < natom; ++a) {
        const double da = ws.d_raw[static_cast<size_t>(a) * kTileLen + m];
        if (da > sys.cutoffs[a]) {
          ws.P[static_cast<size_t>(a) * kTileLen + m] = 0.0;
          if (do_skip && sys.is_constraint[a]) {
            ++nskipped;
            if (nskipped == ncatom) {
              aborted = true;
              break;
            }
          }
        } else {
          ws.P[static_cast<size_t>(a) * kTileLen + m] = 1.0;
        }
      }
      if (aborted) {
        ws.skip_pt[m] = 1;
        ws.sum_all[m] = 0.0;
        continue;
      }

      for (int32_t i = 0; i < natom - 1; ++i) {
        const double di = ws.d_raw[static_cast<size_t>(i) * kTileLen + m];
        for (int32_t j = i + 1; j < natom; ++j) {
          const size_t im_idx = static_cast<size_t>(i) * kTileLen + m;
          const size_t jm_idx = static_cast<size_t>(j) * kTileLen + m;
          if (ws.P[im_idx] == 0.0 && ws.P[jm_idx] == 0.0) {
            continue;
          }
          const size_t ij = static_cast<size_t>(i) * natom + j;
          const double inv_r = sys.inv_R12[ij];
          if (inv_r == 0.0) {
            continue;
          }
          const double dj = ws.d_raw[jm_idx];
          const double mu = (di - dj) * inv_r;
          double s_ij = 0.0, s_ji = 0.0;
          becke_switch_val(mu, sys.adjust, sys.aij[ij], s_ij, s_ji);
          if (ws.P[im_idx] != 0.0) {
            ws.P[im_idx] *= s_ij;
          }
          if (ws.P[jm_idx] != 0.0) {
            ws.P[jm_idx] *= s_ji;
          }
        }
      }

      double sa = 0.0;
      for (int32_t a = 0; a < natom; ++a) {
        sa += ws.P[static_cast<size_t>(a) * kTileLen + m];
      }
      ws.sum_all[m] = sa;
      if (std::abs(sa) <= kWeightSumTol) {
        ws.skip_pt[m] = 1;
        continue;
      }
      ws.skip_pt[m] = 0;
      for (int32_t g = 0; g < ngroup; ++g) {
        double sg = 0.0;
        for (int32_t p = sys.group_offsets[g]; p < sys.group_offsets[g + 1];
             ++p) {
          const int32_t a = sys.group_atoms[p];
          sg += sys.group_coeffs[p] *
                ws.P[static_cast<size_t>(a) * kTileLen + m];
        }
        ws.sum_grp[static_cast<size_t>(g) * kTileLen + m] = sg;
      }
    }
  }
}

// Evaluate both value and gradients at one single active point index `m` inside tile.
// Populates ws.P[a*kTileLen+m], ws.sum_all[m], ws.sum_grp[g*kTileLen+m],
// and returns true if active support holds (with dw_g/dR_a computed in d_sum_grp/d_sum_Pm).
// Output per-group gradient into grad_buf[g * 3 * natom + 3 * a + d] when provided.
inline bool eval_point_with_grad(const BeckeSystem &sys, ThreadWorkspace &ws,
                                 int32_t m, double *grad_buf_opt) {
  const int32_t natom = sys.natom;
  const int32_t ngroup = sys.ngroup;
  const int32_t ncatom = sys.ncatom;
  const bool do_skip = (sys.should_skip != 0);

  int32_t nskipped = 0;
  std::fill(ws.skip_atom.begin(), ws.skip_atom.end(), 0);
  std::fill(ws.dPi_dRi_x.begin(), ws.dPi_dRi_x.end(), 0.0);
  std::fill(ws.dPi_dRi_y.begin(), ws.dPi_dRi_y.end(), 0.0);
  std::fill(ws.dPi_dRi_z.begin(), ws.dPi_dRi_z.end(), 0.0);
  std::fill(ws.d_sum_Pm_x.begin(), ws.d_sum_Pm_x.end(), 0.0);
  std::fill(ws.d_sum_Pm_y.begin(), ws.d_sum_Pm_y.end(), 0.0);
  std::fill(ws.d_sum_Pm_z.begin(), ws.d_sum_Pm_z.end(), 0.0);
  std::fill(ws.d_sum_grp_x.begin(), ws.d_sum_grp_x.end(), 0.0);
  std::fill(ws.d_sum_grp_y.begin(), ws.d_sum_grp_y.end(), 0.0);
  std::fill(ws.d_sum_grp_z.begin(), ws.d_sum_grp_z.end(), 0.0);

  for (int32_t i = 0; i < natom; ++i) {
    ws.P[static_cast<size_t>(i) * kTileLen + m] = 1.0;
  }

  for (int32_t i = 0; i < natom; ++i) {
    if (ws.skip_atom[i]) {
      ws.P[static_cast<size_t>(i) * kTileLen + m] = 0.0;
      if (do_skip && sys.is_constraint[i]) {
        ++nskipped;
        if (nskipped == ncatom) {
          ws.skip_pt[m] = 1;
          ws.sum_all[m] = 0.0;
          return false;
        }
      }
      continue;
    }

    const size_t im = static_cast<size_t>(i) * kTileLen + m;
    const double d_raw_i = ws.d_raw[im];
    if (d_raw_i > sys.cutoffs[i]) {
      ws.P[im] = 0.0;
      ws.skip_atom[i] = 1;
      if (do_skip && sys.is_constraint[i]) {
        ++nskipped;
        if (nskipped == ncatom) {
          ws.skip_pt[m] = 1;
          ws.sum_all[m] = 0.0;
          return false;
        }
      }
      continue;
    }

    const double d_i = (d_raw_i <= kDistClamp) ? kDistClamp : d_raw_i;
    const double inv_di = 1.0 / d_i;
    const double dir_ix = ws.dv_x[im] * inv_di;
    const double dir_iy = ws.dv_y[im] * inv_di;
    const double dir_iz = ws.dv_z[im] * inv_di;
    ws.dist_clamp[i] = d_i;
    ws.dir_x[i] = dir_ix;
    ws.dir_y[i] = dir_iy;
    ws.dir_z[i] = dir_iz;

    for (int32_t j = 0; j < natom; ++j) {
      if (j == i) {
        continue;
      }
      if (j < i && !ws.skip_atom[j]) {
        continue; // Already computed symmetrically via pair (j, i).
      }

      const size_t ij = static_cast<size_t>(i) * natom + j;
      const double inv_R = sys.inv_R12[ij];
      if (inv_R == 0.0) {
        continue;
      }

      const size_t jm = static_cast<size_t>(j) * kTileLen + m;
      const double d_raw_j = ws.d_raw[jm];
      const double d_j = (d_raw_j <= kDistClamp) ? kDistClamp : d_raw_j;
      const double inv_dj = 1.0 / d_j;
      const double dir_jx = ws.dv_x[jm] * inv_dj;
      const double dir_jy = ws.dv_y[jm] * inv_dj;
      const double dir_jz = ws.dv_z[jm] * inv_dj;

      const double mu_ij = (d_i - d_j) * inv_R;
      const double px = sys.pair_vec_x[ij];
      const double py = sys.pair_vec_y[ij];
      const double pz = sys.pair_vec_z[ij];

      const double ux = px * inv_R;
      const double uy = py * inv_R;
      const double uz = pz * inv_R;

      const double dmu_i_x = (dir_ix - mu_ij * ux) * inv_R;
      const double dmu_i_y = (dir_iy - mu_ij * uy) * inv_R;
      const double dmu_i_z = (dir_iz - mu_ij * uz) * inv_R;

      const double dmu_j_x = (-dir_jx + mu_ij * ux) * inv_R;
      const double dmu_j_y = (-dir_jy + mu_ij * uy) * inv_R;
      const double dmu_j_z = (-dir_jz + mu_ij * uz) * inv_R;

      double s_ij = 0.0, s_ji = 0.0, ds_dmu = 0.0;
      becke_switch_val_deriv(mu_ij, sys.adjust, sys.aij[ij], s_ij, s_ji, ds_dmu);

      const double ds_i_x = ds_dmu * dmu_i_x;
      const double ds_i_y = ds_dmu * dmu_i_y;
      const double ds_i_z = ds_dmu * dmu_i_z;
      const double ds_j_x = ds_dmu * dmu_j_x;
      const double ds_j_y = ds_dmu * dmu_j_y;
      const double ds_j_z = ds_dmu * dmu_j_z;

      ws.P[im] *= s_ij;
      {
        const double s_den =
            (std::abs(s_ij) <= kDistClamp) ? (s_ij + kDistClamp) : s_ij;
        if (std::abs(s_den) > 0.0) {
          const double inv_sij = 1.0 / s_den;
          ws.dPi_dRi_x[i] += ds_i_x * inv_sij;
          ws.dPi_dRi_y[i] += ds_i_y * inv_sij;
          ws.dPi_dRi_z[i] += ds_i_z * inv_sij;
          ws.dPi_dRj_x[ij] = ds_j_x * inv_sij;
          ws.dPi_dRj_y[ij] = ds_j_y * inv_sij;
          ws.dPi_dRj_z[ij] = ds_j_z * inv_sij;
        } else {
          ws.dPi_dRj_x[ij] = 0.0;
          ws.dPi_dRj_y[ij] = 0.0;
          ws.dPi_dRj_z[ij] = 0.0;
        }
      }

      if (d_raw_j <= sys.cutoffs[j]) {
        const size_t ji = static_cast<size_t>(j) * natom + i;
        ws.P[jm] *= s_ji;
        const double s_den2 =
            (std::abs(s_ji) <= kDistClamp) ? (s_ji + kDistClamp) : s_ji;
        if (std::abs(s_den2) > 0.0) {
          const double inv_sji = 1.0 / s_den2;
          ws.dPi_dRj_x[ji] = -ds_i_x * inv_sji;
          ws.dPi_dRj_y[ji] = -ds_i_y * inv_sji;
          ws.dPi_dRj_z[ji] = -ds_i_z * inv_sji;
          ws.dPi_dRi_x[j] -= ds_j_x * inv_sji;
          ws.dPi_dRi_y[j] -= ds_j_y * inv_sji;
          ws.dPi_dRi_z[j] -= ds_j_z * inv_sji;
        } else {
          ws.dPi_dRj_x[ji] = 0.0;
          ws.dPi_dRj_y[ji] = 0.0;
          ws.dPi_dRj_z[ji] = 0.0;
        }
      } else {
        ws.skip_atom[j] = 1;
      }
    }

    const double Pi = ws.P[im];
    const double dPx = Pi * ws.dPi_dRi_x[i];
    const double dPy = Pi * ws.dPi_dRi_y[i];
    const double dPz = Pi * ws.dPi_dRi_z[i];
    ws.d_sum_Pm_x[i] += dPx;
    ws.d_sum_Pm_y[i] += dPy;
    ws.d_sum_Pm_z[i] += dPz;
    if (sys.is_constraint[i]) {
      for (int32_t g = 0; g < ngroup; ++g) {
        const size_t gi = static_cast<size_t>(g) * natom + i;
        if (sys.atom_in_group[gi]) {
          const double coeff = sys.group_coeff_mat[gi];
          ws.d_sum_grp_x[gi] += coeff * dPx;
          ws.d_sum_grp_y[gi] += coeff * dPy;
          ws.d_sum_grp_z[gi] += coeff * dPz;
        }
      }
    }

    for (int32_t j = 0; j < natom; ++j) {
      if (j == i) {
        continue;
      }
      const size_t ij = static_cast<size_t>(i) * natom + j;
      const double rjx = Pi * ws.dPi_dRj_x[ij];
      const double rjy = Pi * ws.dPi_dRj_y[ij];
      const double rjz = Pi * ws.dPi_dRj_z[ij];
      ws.d_sum_Pm_x[j] += rjx;
      ws.d_sum_Pm_y[j] += rjy;
      ws.d_sum_Pm_z[j] += rjz;
      if (sys.is_constraint[i]) {
        for (int32_t g = 0; g < ngroup; ++g) {
          const size_t gi = static_cast<size_t>(g) * natom + i;
          if (sys.atom_in_group[gi]) {
            const double coeff = sys.group_coeff_mat[gi];
            const size_t gj = static_cast<size_t>(g) * natom + j;
            ws.d_sum_grp_x[gj] += coeff * rjx;
            ws.d_sum_grp_y[gj] += coeff * rjy;
            ws.d_sum_grp_z[gj] += coeff * rjz;
          }
        }
      }
    }
  }

  double sum_all = 0.0;
  for (int32_t a = 0; a < natom; ++a) {
    sum_all += ws.P[static_cast<size_t>(a) * kTileLen + m];
  }
  ws.sum_all[m] = sum_all;

  const double deriv_tol =
      sys.force_consistent_support ? kWeightSumTol : 0.0;
  if (std::abs(sum_all) <= deriv_tol) {
    ws.skip_pt[m] = 1;
    return false;
  }

  ws.skip_pt[m] = 0;
  const double inv_sum = 1.0 / sum_all;
  const double inv_sum2 = inv_sum * inv_sum;
  for (int32_t g = 0; g < ngroup; ++g) {
    double sg = 0.0;
    for (int32_t p = sys.group_offsets[g]; p < sys.group_offsets[g + 1]; ++p) {
      sg += sys.group_coeffs[p] *
            ws.P[static_cast<size_t>(sys.group_atoms[p]) * kTileLen + m];
    }
    ws.sum_grp[static_cast<size_t>(g) * kTileLen + m] = sg;

    if (grad_buf_opt) {
      const size_t g_base = static_cast<size_t>(g) * 3 * natom;
      for (int32_t a = 0; a < natom; ++a) {
        const size_t ga = static_cast<size_t>(g) * natom + a;
        grad_buf_opt[g_base + 3 * a + 0] =
            ws.d_sum_grp_x[ga] * inv_sum - sg * ws.d_sum_Pm_x[a] * inv_sum2;
        grad_buf_opt[g_base + 3 * a + 1] =
            ws.d_sum_grp_y[ga] * inv_sum - sg * ws.d_sum_Pm_y[a] * inv_sum2;
        grad_buf_opt[g_base + 3 * a + 2] =
            ws.d_sum_grp_z[ga] * inv_sum - sg * ws.d_sum_Pm_z[a] * inv_sum2;
      }
    }
  }
  return true;
}

// Unified OpenMP line/tile driver shared across weight, charge, cache, stored gradients, and force.
// Consumers provide:
//  - zero_span(size_t line_base, int32_t ix0, int32_t len, int32_t i_z)
//  - zero_point(int tid, size_t gidx, int32_t i_z)
//  - on_active_point(int tid, size_t gidx, int32_t i_z, int32_t m, ThreadWorkspace &ws)
template <bool NeedGrad, typename ZeroSpanFn, typename ZeroPointFn,
          typename ActivePointFn>
inline void for_each_becke_tile(const BeckeSystem &sys, ZeroSpanFn &&zero_span,
                                ZeroPointFn &&zero_point,
                                ActivePointFn &&on_active_point) {
  const int64_t nx = sys.geom.nx;
  const int64_t ny = sys.geom.ny;
  const int64_t nz = sys.geom.nz;
  if (nx <= 0 || ny <= 0 || nz <= 0) {
    return;
  }

  const bool cav_on = (sys.cavity_confine != 0);
  if (cav_on && (!sys.cavity || sys.cav_iz_lo > sys.cav_iz_hi)) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int32_t i_z = static_cast<int32_t>(sys.geom.bo_lo[2] + iz);
      for (int64_t iy = 0; iy < ny; ++iy) {
        const size_t line_base =
            static_cast<size_t>(iz * ny + iy) * static_cast<size_t>(nx);
        zero_span(line_base, 0, static_cast<int32_t>(nx), i_z);
      }
    }
    return;
  }

  const double eps_cav = sys.eps_cavity;
  const int32_t natom = sys.natom;
  const int32_t ncatom = sys.ncatom;
  const int32_t ngroup = sys.ngroup;
  const int32_t tile_len = kTileLen;

#ifdef _OPENMP
#pragma omp parallel default(none)                                              \
    shared(sys, nx, ny, nz, cav_on, eps_cav, natom, ncatom, ngroup, tile_len,  \
               zero_span, zero_point, on_active_point)
#endif
  {
#ifdef _OPENMP
    const int tid = omp_get_thread_num();
#else
    const int tid = 0;
#endif
    ThreadWorkspace ws;
    ws.resize(natom, ncatom, ngroup, NeedGrad);

#ifdef _OPENMP
#pragma omp for collapse(2) schedule(dynamic, 1)
#endif
    for (int64_t iz = 0; iz < nz; ++iz) {
      for (int64_t iy = 0; iy < ny; ++iy) {
        const int32_t i_z = static_cast<int32_t>(sys.geom.bo_lo[2] + iz);
        const int32_t j_y = static_cast<int32_t>(sys.geom.bo_lo[1] + iy);
        const size_t line_base =
            static_cast<size_t>(iz * ny + iy) * static_cast<size_t>(nx);

        if (cav_on && (i_z < sys.cav_iz_lo || i_z > sys.cav_iz_hi)) {
          zero_span(line_base, 0, static_cast<int32_t>(nx), i_z);
          continue;
        }

        const double *cav_line = nullptr;
        if (cav_on) {
          const int64_t cz = i_z - sys.cav_iz_lo;
          const size_t cav_base =
              static_cast<size_t>(cz * ny + iy) * static_cast<size_t>(nx);
          cav_line = sys.cavity + cav_base;
        }

        for (int32_t ix0 = 0; ix0 < static_cast<int32_t>(nx); ix0 += tile_len) {
          const int32_t len =
              std::min(tile_len, static_cast<int32_t>(nx) - ix0);
          int32_t nact = 0;
          if (cav_on) {
            for (int32_t dx = 0; dx < len; ++dx) {
              const int32_t lx = ix0 + dx;
              if (cav_line[lx] >= eps_cav) {
                ws.active_pos[nact++] = lx;
              } else {
                zero_point(tid, line_base + static_cast<size_t>(lx), i_z);
              }
            }
          } else {
            for (int32_t dx = 0; dx < len; ++dx) {
              ws.active_pos[nact++] = ix0 + dx;
            }
          }

          if (nact == 0) {
            continue;
          }

          eval_tile_core<NeedGrad>(sys, ws, nact, j_y, i_z);
          if constexpr (!NeedGrad) {
            for (int32_t m = 0; m < nact; ++m) {
              const size_t gidx =
                  line_base + static_cast<size_t>(ws.active_pos[m]);
              if (ws.skip_pt[m]) {
                zero_point(tid, gidx, i_z);
              } else {
                on_active_point(tid, gidx, i_z, m, ws);
              }
            }
          } else {
            for (int32_t m = 0; m < nact; ++m) {
              const size_t gidx =
                  line_base + static_cast<size_t>(ws.active_pos[m]);
              on_active_point(tid, gidx, i_z, m, ws);
            }
          }
        }
      }
    }
  }
}

// Consumer driver: weights, dense atomic charges, sparse cache, and/or stored gradients.
inline int32_t run_eval_driver(
    const BeckeSystem &sys, double *const *weight_ptrs,
    double *const *charge_ptrs, int32_t build_cache,
    cp2k_hpc_becke_charge_cache **cache_out, int32_t grad_iz_lo,
    int32_t grad_iz_hi, double *const *gradient_ptrs) {
  if (build_cache != 0 && !cache_out) {
    return -1;
  }
  if (cache_out) {
    cp2k_hpc_becke_charge_cache_destroy(cache_out);
  }

  const bool do_weights = (weight_ptrs != nullptr);
  const bool do_charges = (charge_ptrs != nullptr);
  const bool do_cache = (build_cache != 0);
  const bool do_grad =
      (gradient_ptrs != nullptr && grad_iz_lo <= grad_iz_hi);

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
  const size_t grad_plane_stride = nxy * static_cast<size_t>(3 * natom);
  const int64_t grad_base_offset =
      do_grad ? (static_cast<int64_t>(grad_iz_lo - sys.geom.bo_lo[2]) *
                 static_cast<int64_t>(nxy))
              : 0;

  auto zero_point_impl = [&](int, size_t gidx, int32_t i_z) {
    if (do_weights) {
      for (int32_t g = 0; g < ngroup; ++g) {
        weight_ptrs[g][gidx] = 0.0;
      }
    }
    if (do_charges) {
      for (int32_t m = 0; m < ncatom; ++m) {
        charge_ptrs[m][gidx] = 0.0;
      }
    }
    if (do_grad && i_z >= grad_iz_lo && i_z <= grad_iz_hi) {
      const size_t goff =
          (static_cast<size_t>(static_cast<int64_t>(gidx) - grad_base_offset)) *
          static_cast<size_t>(3 * natom);
      for (int32_t g = 0; g < ngroup; ++g) {
        std::fill(gradient_ptrs[g] + goff,
                  gradient_ptrs[g] + goff + static_cast<size_t>(3 * natom),
                  0.0);
      }
    }
  };

  auto zero_span_impl = [&](size_t line_base, int32_t ix0, int32_t len,
                            int32_t i_z) {
    const size_t beg = line_base + static_cast<size_t>(ix0);
    if (do_weights) {
      for (int32_t g = 0; g < ngroup; ++g) {
        std::fill(weight_ptrs[g] + beg, weight_ptrs[g] + beg + len, 0.0);
      }
    }
    if (do_charges) {
      for (int32_t m = 0; m < ncatom; ++m) {
        std::fill(charge_ptrs[m] + beg, charge_ptrs[m] + beg + len, 0.0);
      }
    }
    if (do_grad && i_z >= grad_iz_lo && i_z <= grad_iz_hi) {
      const size_t goff =
          static_cast<size_t>(static_cast<int64_t>(beg) - grad_base_offset) *
          static_cast<size_t>(3 * natom);
      const size_t glen = static_cast<size_t>(len) * static_cast<size_t>(3 * natom);
      for (int32_t g = 0; g < ngroup; ++g) {
        std::fill(gradient_ptrs[g] + goff, gradient_ptrs[g] + goff + glen, 0.0);
      }
    }
  };
  (void)grad_plane_stride;

  if (!do_grad) {
    for_each_becke_tile<false>(
        sys, zero_span_impl, zero_point_impl,
        [&](int tid, size_t gidx, int32_t, int32_t m, ThreadWorkspace &ws) {
          const double inv_sum = 1.0 / ws.sum_all[m];
          if (do_weights) {
            for (int32_t g = 0; g < ngroup; ++g) {
              weight_ptrs[g][gidx] =
                  ws.sum_grp[static_cast<size_t>(g) * kTileLen + m] * inv_sum;
            }
          }
          if (do_charges) {
            for (int32_t cm = 0; cm < ncatom; ++cm) {
              const int32_t a = sys.catoms[cm];
              charge_ptrs[cm][gidx] =
                  ws.P[static_cast<size_t>(a) * kTileLen + m] * inv_sum;
            }
          }
          if (do_cache) {
            for (int32_t cm = 0; cm < ncatom; ++cm) {
              const int32_t a = sys.catoms[cm];
              ws.catom_w[cm] =
                  ws.P[static_cast<size_t>(a) * kTileLen + m] * inv_sum;
            }
            cache_col.append_point(tid, static_cast<int64_t>(gidx),
                                   ws.catom_w.data());
          }
        });
  } else {
    // Stored gradients (+ optional weights, charges, cache).
    // Note: gradient writes may use separate valid-support threshold vs weight_tol when legacy.
    std::vector<double> grad_tmp_all(
        static_cast<size_t>(max_threads) * static_cast<size_t>(ngroup) * 3 *
        natom);
    for_each_becke_tile<true>(
        sys, zero_span_impl, zero_point_impl,
        [&](int tid, size_t gidx, int32_t i_z, int32_t m, ThreadWorkspace &ws) {
          const bool need_plane_grad = (i_z >= grad_iz_lo && i_z <= grad_iz_hi);
          double *grad_tmp =
              need_plane_grad
                  ? (grad_tmp_all.data() + static_cast<size_t>(tid) *
                                               static_cast<size_t>(ngroup) * 3 *
                                               natom)
                  : nullptr;
          if (!eval_point_with_grad(sys, ws, m, grad_tmp)) {
            zero_point_impl(tid, gidx, i_z);
            return;
          }
          const double sum_all = ws.sum_all[m];
          if (do_grad && need_plane_grad) {
            const size_t goff =
                static_cast<size_t>(static_cast<int64_t>(gidx) -
                                    grad_base_offset) *
                static_cast<size_t>(3 * natom);
            for (int32_t g = 0; g < ngroup; ++g) {
              const double *src =
                  grad_tmp + static_cast<size_t>(g) * 3 * natom;
              std::copy(src, src + static_cast<size_t>(3 * natom),
                        gradient_ptrs[g] + goff);
            }
          }
          if (std::abs(sum_all) <= kWeightSumTol) {
            if (do_weights) {
              for (int32_t g = 0; g < ngroup; ++g) {
                weight_ptrs[g][gidx] = 0.0;
              }
            }
            if (do_charges) {
              for (int32_t cm = 0; cm < ncatom; ++cm) {
                charge_ptrs[cm][gidx] = 0.0;
              }
            }
            return;
          }
          const double inv_sum = 1.0 / sum_all;
          if (do_weights) {
            for (int32_t g = 0; g < ngroup; ++g) {
              weight_ptrs[g][gidx] =
                  ws.sum_grp[static_cast<size_t>(g) * kTileLen + m] * inv_sum;
            }
          }
          if (do_charges) {
            for (int32_t cm = 0; cm < ncatom; ++cm) {
              const int32_t a = sys.catoms[cm];
              charge_ptrs[cm][gidx] =
                  ws.P[static_cast<size_t>(a) * kTileLen + m] * inv_sum;
            }
          }
          if (do_cache) {
            for (int32_t cm = 0; cm < ncatom; ++cm) {
              const int32_t a = sys.catoms[cm];
              ws.catom_w[cm] =
                  ws.P[static_cast<size_t>(a) * kTileLen + m] * inv_sum;
            }
            cache_col.append_point(tid, static_cast<int64_t>(gidx),
                                   ws.catom_w.data());
          }
        });
  }

  if (do_cache) {
    *cache_out = cache_col.finalize();
  }
  return 0;
}

inline int32_t run_force_driver(const BeckeSystem &sys, int32_t nspins,
                                const double *rho_alpha,
                                const double *rho_beta,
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
  std::vector<double> grad_tmp_all(static_cast<size_t>(max_threads) * out_len,
                                   0.0);

  auto noop_span = [](size_t, int32_t, int32_t, int32_t) {};
  auto noop_pt = [](int, size_t, int32_t) {};

  const int32_t natom = sys.natom;
  const int32_t ngroup = sys.ngroup;

  for_each_becke_tile<true>(
      sys, noop_span, noop_pt,
      [&](int tid, size_t gidx, int32_t, int32_t m, ThreadWorkspace &ws) {
        const double ra = rho_alpha[gidx];
        const double rb = (nspins == 2) ? rho_beta[gidx] : 0.0;
        if (ra == 0.0 && rb == 0.0) {
          return;
        }
        double *grad_tmp =
            grad_tmp_all.data() + static_cast<size_t>(tid) * out_len;
        if (!eval_point_with_grad(sys, ws, m, grad_tmp)) {
          return;
        }
        double *acc = tls_int.data() + static_cast<size_t>(tid) * out_len;
        for (int32_t g = 0; g < ngroup; ++g) {
          const double pref =
              spin_weights[2 * g + 0] * ra +
              ((nspins == 2) ? (spin_weights[2 * g + 1] * rb) : 0.0);
          if (pref == 0.0) {
            continue;
          }
          const size_t gbase = static_cast<size_t>(g) * 3 * natom;
          for (size_t k = 0; k < static_cast<size_t>(3 * natom); ++k) {
            acc[gbase + k] += pref * grad_tmp[gbase + k];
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

  auto noop_span = [](size_t, int32_t, int32_t, int32_t) {};
  auto noop_pt = [](int, size_t, int32_t) {};

  for_each_becke_tile<false>(
      sys, noop_span, noop_pt,
      [&](int tid, size_t gidx, int32_t, int32_t m, ThreadWorkspace &ws) {
        const double inv_sum = 1.0 / ws.sum_all[m];
        double *lq = tls_q.data() + static_cast<size_t>(tid) * total_out;
        const double ra = rho_alpha[gidx];
        if (nspins == 1) {
          for (int32_t cm = 0; cm < ncatom; ++cm) {
            const int32_t a = sys.catoms[cm];
            lq[cm] +=
                (ws.P[static_cast<size_t>(a) * kTileLen + m] * inv_sum) * ra;
          }
        } else {
          double *lqb = lq + ncatom;
          const double rb = rho_beta[gidx];
          for (int32_t cm = 0; cm < ncatom; ++cm) {
            const int32_t a = sys.catoms[cm];
            const double w =
                ws.P[static_cast<size_t>(a) * kTileLen + m] * inv_sum;
            lq[cm] += w * ra;
            lqb[cm] += w * rb;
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
