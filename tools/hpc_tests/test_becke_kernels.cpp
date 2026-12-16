/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Standalone ASan+UBSan+FPE Legality Test for C++20 Becke CDFT Kernels      */
/*----------------------------------------------------------------------------*/
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "qs_cdft_becke_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fenv.h>
#include <limits>
#include <vector>

namespace {

inline double fort_anint(double x) noexcept {
  return std::trunc(x + std::copysign(0x1.fffffffffffffp-2, x));
}

// Single local conversion helper mapping legacy centered grid test inputs onto
// the production general-cell C ABI (grid_origin = 0.5 * cell_diag + shift).
inline void centered_to_general_mats(const double dr[3], const double shift[3],
                                     const double cell_diag[3], double hmat[9],
                                     double h_inv[9], double dh[9],
                                     double grid_origin[3]) noexcept {
  for (int i = 0; i < 9; ++i) {
    hmat[i] = 0.0;
    h_inv[i] = 0.0;
    dh[i] = 0.0;
  }
  for (int d = 0; d < 3; ++d) {
    hmat[d * 3 + d] = cell_diag[d];
    h_inv[d * 3 + d] = (cell_diag[d] > 0.0) ? (1.0 / cell_diag[d]) : 0.0;
    dh[d * 3 + d] = dr[d];
    grid_origin[d] = 0.5 * cell_diag[d] + shift[d];
  }
}

int32_t call_becke_weight_and_cache(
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
  if (!weight_ptrs || (compute_charges != 0 && !charge_ptrs)) {
    return -1;
  }
  double hmat[9], h_inv[9], dh[9], org[3];
  centered_to_general_mats(dr, shift, cell_diag, hmat, h_inv, dh, org);
  return cp2k_hpc_becke_eval_general(
      natom, bo_lo, bo_hi, hmat, h_inv, dh, org, perd, coords, cutoffs, adjust,
      aij, should_skip, ncatom, catoms, ngroup, group_offsets, group_atoms,
      group_coeffs, cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi,
      weight_ptrs, (compute_charges != 0) ? charge_ptrs : nullptr, build_cache,
      cache_out, 0, -1, nullptr);
}

int32_t call_becke_weight(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t compute_charges,
    double *const *weight_ptrs, double *const *charge_ptrs) {
  return call_becke_weight_and_cache(
      natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs, adjust,
      aij, should_skip, ncatom, catoms, ngroup, group_offsets, group_atoms,
      group_coeffs, cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi,
      compute_charges, weight_ptrs, charge_ptrs, 0, nullptr);
}

int32_t call_becke_force(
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
  double hmat[9], h_inv[9], dh[9], org[3];
  centered_to_general_mats(dr, shift, cell_diag, hmat, h_inv, dh, org);
  return cp2k_hpc_becke_force_general(
      natom, bo_lo, bo_hi, hmat, h_inv, dh, org, perd, coords, cutoffs, adjust,
      aij, should_skip, ncatom, catoms, ngroup, group_offsets, group_atoms,
      group_coeffs, cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi,
      nspins, rho_alpha, rho_beta, spin_weights, integrated_out);
}

int32_t call_becke_atomic_charges(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t nspins, double dvol,
    const double *rho_alpha, const double *rho_beta, double *charges_out) {
  double hmat[9], h_inv[9], dh[9], org[3];
  centered_to_general_mats(dr, shift, cell_diag, hmat, h_inv, dh, org);
  return cp2k_hpc_becke_atomic_charges_general(
      natom, bo_lo, bo_hi, hmat, h_inv, dh, org, perd, coords, cutoffs, adjust,
      aij, should_skip, ncatom, catoms, ngroup, group_offsets, group_atoms,
      group_coeffs, cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi,
      nspins, dvol, rho_alpha, rho_beta, charges_out);
}

// Exact verbatim reference matching src/qs_cdft_methods.F:becke_constraint_low
// and cdft_constraint_force.
void ref_becke_weight_and_force(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij_fort, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, bool calc_weights,
    bool calc_forces, int32_t nspins, const double *rho_alpha,
    const double *rho_beta, const double *spin_weights,
    std::vector<std::vector<double>> &weights,
    std::vector<std::vector<double>> &charges, std::vector<double> &integrated) {
  const int64_t nx = static_cast<int64_t>(bo_hi[0]) - bo_lo[0] + 1;
  const int64_t ny = static_cast<int64_t>(bo_hi[1]) - bo_lo[1] + 1;
  const int64_t nz = static_cast<int64_t>(bo_hi[2]) - bo_lo[2] + 1;
  const size_t ngrid = static_cast<size_t>(nx) * ny * nz;

  if (calc_weights) {
    weights.assign(ngroup, std::vector<double>(ngrid, 0.0));
    for (auto &c : charges)
      c.assign(ngrid, 0.0);
  }
  if (calc_forces) {
    integrated.assign(static_cast<size_t>(ngroup) * 3 * natom, 0.0);
  }
  if (nx <= 0 || ny <= 0 || nz <= 0 || (cavity_confine && !cavity)) {
    return;
  }

  const double org[3] = {0.5 * cell_diag[0] + shift[0],
                         0.5 * cell_diag[1] + shift[1],
                         0.5 * cell_diag[2] + shift[2]};
  const double mid[3] = {org[0] + 0.5 * (bo_lo[0] + bo_hi[0]) * dr[0],
                         org[1] + 0.5 * (bo_lo[1] + bo_hi[1]) * dr[1],
                         org[2] + 0.5 * (bo_lo[2] + bo_hi[2]) * dr[2]};
  std::vector<double> rwrap(3 * natom);
  for (int32_t a = 0; a < natom; ++a) {
    for (int d = 0; d < 3; ++d) {
      const double cx = coords[3 * a + d];
      rwrap[3 * a + d] =
          (perd[d] != 0)
              ? (cx - fort_anint((cx - mid[d]) / cell_diag[d]) * cell_diag[d])
              : cx;
    }
  }

  std::vector<double> R12(natom * natom, 0.0), pair_vec(3 * natom * natom, 0.0);
  for (int32_t i = 0; i < natom - 1; ++i) {
    for (int32_t j = i + 1; j < natom; ++j) {
      double dv[3], r2 = 0.0;
      for (int d = 0; d < 3; ++d) {
        const double diff = rwrap[3 * i + d] - rwrap[3 * j + d];
        dv[d] = (perd[d] != 0)
                    ? (diff - fort_anint(diff / cell_diag[d]) * cell_diag[d])
                    : diff;
        r2 += dv[d] * dv[d];
        pair_vec[(i * natom + j) * 3 + d] = dv[d];
        pair_vec[(j * natom + i) * 3 + d] = -dv[d];
      }
      R12[i * natom + j] = R12[j * natom + i] = std::sqrt(r2);
    }
  }

  std::vector<uint8_t> is_constraint(natom, 0);
  for (int32_t i = 0; i < ncatom; ++i)
    is_constraint[catoms[i] - 1] = 1;

  std::vector<uint8_t> atom_in_group(ngroup * natom, 0);
  std::vector<double> group_coeff_mat(ngroup * natom, 0.0);
  for (int32_t g = 0; g < ngroup; ++g) {
    for (int32_t p = group_offsets[g]; p < group_offsets[g + 1]; ++p) {
      const int32_t a = group_atoms[p] - 1;
      atom_in_group[g * natom + a] = 1;
      group_coeff_mat[g * natom + a] += group_coeffs[p];
    }
  }

  const double th = 1.0e-8;
  std::vector<double> cell_fn(natom), dists(natom), dist_vecs(3 * natom);
  std::vector<uint8_t> skip_me(natom);
  std::vector<double> d_sum_Pm_dR(3 * natom), dP_i_dRi(3 * natom),
      dP_i_dRj(3 * natom * natom), d_sum_const_dR(ngroup * 3 * natom),
      sum_g(ngroup);

  for (int32_t k = bo_lo[0]; k <= bo_hi[0]; ++k) {
    for (int32_t j = bo_lo[1]; j <= bo_hi[1]; ++j) {
      for (int32_t i = bo_lo[2]; i <= bo_hi[2]; ++i) {
        const size_t idx =
            static_cast<size_t>(k - bo_lo[0]) +
            static_cast<size_t>(nx) *
                (static_cast<size_t>(j - bo_lo[1]) +
                 static_cast<size_t>(ny) * (i - bo_lo[2]));
        if (cavity_confine) {
          if (i < cav_iz_lo || i > cav_iz_hi)
            continue;
          const size_t cidx =
              static_cast<size_t>(k - bo_lo[0]) +
              static_cast<size_t>(nx) *
                  (static_cast<size_t>(j - bo_lo[1]) +
                   static_cast<size_t>(ny) * (i - cav_iz_lo));
          if (cavity[cidx] < eps_cavity)
            continue;
        }

        const double gp[3] = {k * dr[0] + org[0], j * dr[1] + org[1],
                              i * dr[2] + org[2]};
        int32_t nskipped = 0;
        std::fill(cell_fn.begin(), cell_fn.end(), 1.0);
        std::fill(skip_me.begin(), skip_me.end(), 0);
        std::fill(dists.begin(), dists.end(), 0.0);
        if (calc_forces) {
          std::fill(d_sum_Pm_dR.begin(), d_sum_Pm_dR.end(), 0.0);
          std::fill(dP_i_dRi.begin(), dP_i_dRi.end(), 0.0);
          std::fill(d_sum_const_dR.begin(), d_sum_const_dR.end(), 0.0);
        }

        for (int32_t iatom = 0; iatom < natom; ++iatom) {
          if (skip_me[iatom]) {
            cell_fn[iatom] = 0.0;
            if (should_skip) {
              if (is_constraint[iatom])
                nskipped++;
              if (nskipped == ncatom)
                break;
            }
            continue;
          }
          double dv1[3], dist1;
          if (dists[iatom] == 0.0) {
            double r2 = 0.0;
            for (int d = 0; d < 3; ++d) {
              const double df = rwrap[3 * iatom + d] - gp[d];
              dv1[d] = (perd[d] != 0)
                           ? (df - fort_anint(df / cell_diag[d]) * cell_diag[d])
                           : df;
              r2 += dv1[d] * dv1[d];
              dist_vecs[3 * iatom + d] = dv1[d];
            }
            dist1 = std::sqrt(r2);
            dists[iatom] = dist1;
          } else {
            for (int d = 0; d < 3; ++d)
              dv1[d] = dist_vecs[3 * iatom + d];
            dist1 = dists[iatom];
          }

          if (dist1 <= cutoffs[iatom]) {
            double dr_i_dR[3]{};
            if (calc_forces) {
              if (dist1 <= th)
                dist1 = th;
              for (int d = 0; d < 3; ++d)
                dr_i_dR[d] = dv1[d] / dist1;
            }

            for (int32_t jatom = 0; jatom < natom; ++jatom) {
              if (jatom == iatom || (jatom < iatom && !skip_me[jatom]))
                continue;
              double dv2[3], dist2;
              if (dists[jatom] == 0.0) {
                double r2 = 0.0;
                for (int d = 0; d < 3; ++d) {
                  const double df = rwrap[3 * jatom + d] - gp[d];
                  dv2[d] = (perd[d] != 0)
                               ? (df - fort_anint(df / cell_diag[d]) * cell_diag[d])
                               : df;
                  r2 += dv2[d] * dv2[d];
                  dist_vecs[3 * jatom + d] = dv2[d];
                }
                dist2 = std::sqrt(r2);
                dists[jatom] = dist2;
              } else {
                for (int d = 0; d < 3; ++d)
                  dv2[d] = dist_vecs[3 * jatom + d];
                dist2 = dists[jatom];
              }

              const double r12 = R12[iatom * natom + jatom];
              double dmy_dR_i[3]{}, dmy_dR_j[3]{};
              if (calc_forces) {
                if (dist2 <= th)
                  dist2 = th;
                const double r12_3 = r12 * r12 * r12;
                for (int d = 0; d < 3; ++d) {
                  const double dr_ij_dR =
                      pair_vec[(iatom * natom + jatom) * 3 + d] / r12_3;
                  const double dr_j_dR = dv2[d] / dist2;
                  dmy_dR_j[d] =
                      -(dr_j_dR / r12 - (dist1 - dist2) * dr_ij_dR);
                  dmy_dR_i[d] = dr_i_dR[d] / r12 - (dist1 - dist2) * dr_ij_dR;
                }
              }

              double my1 = (dist1 - dist2) / r12;
              const double my1_homo = my1;
              const double aij_v =
                  (adjust && aij_fort) ? aij_fort[iatom + natom * jatom] : 0.0;
              if (adjust)
                my1 = my1 + aij_v * (1.0 - my1 * my1);

              double myexp = 1.5 * my1 - 0.5 * (my1 * my1 * my1);
              double ds_dR_i[3]{}, ds_dR_j[3]{};
              if (calc_forces) {
                const double dmyexp = 1.5 - 1.5 * my1 * my1;
                const double f2 = 1.5 * myexp - 0.5 * (myexp * myexp * myexp);
                double tmp =
                    2.25 * dmyexp * (1.0 - myexp * myexp) * (1.0 - f2 * f2);
                if (adjust)
                  tmp *= (1.0 - 2.0 * my1_homo * aij_v);
                for (int d = 0; d < 3; ++d) {
                  ds_dR_i[d] = -0.5 * tmp * dmy_dR_i[d];
                  ds_dR_j[d] = -0.5 * tmp * dmy_dR_j[d];
                }
              }
              myexp = 1.5 * myexp - 0.5 * (myexp * myexp * myexp);
              myexp = 1.5 * myexp - 0.5 * (myexp * myexp * myexp);
              double tmp_const = 0.5 * (1.0 - myexp);
              cell_fn[iatom] *= tmp_const;
              if (calc_forces) {
                if (std::abs(tmp_const) <= th)
                  tmp_const += th;
                for (int d = 0; d < 3; ++d) {
                  dP_i_dRi[3 * iatom + d] += ds_dR_i[d] / tmp_const;
                  dP_i_dRj[(iatom * natom + jatom) * 3 + d] =
                      ds_dR_j[d] / tmp_const;
                }
              }
              if (dist2 <= cutoffs[jatom]) {
                double tc2 = 0.5 * (1.0 + myexp);
                cell_fn[jatom] *= tc2;
                if (calc_forces) {
                  if (std::abs(tc2) <= th)
                    tc2 += th;
                  for (int d = 0; d < 3; ++d) {
                    dP_i_dRj[(jatom * natom + iatom) * 3 + d] =
                        -ds_dR_i[d] / tc2;
                    dP_i_dRi[3 * jatom + d] -= ds_dR_j[d] / tc2;
                  }
                }
              } else {
                skip_me[jatom] = 1;
              }
            }

            if (calc_forces) {
              for (int d = 0; d < 3; ++d) {
                dP_i_dRi[3 * iatom + d] *= cell_fn[iatom];
                d_sum_Pm_dR[3 * iatom + d] += dP_i_dRi[3 * iatom + d];
              }
              if (is_constraint[iatom]) {
                for (int32_t g = 0; g < ngroup; ++g) {
                  if (!atom_in_group[g * natom + iatom])
                    continue;
                  const double c = group_coeff_mat[g * natom + iatom];
                  for (int d = 0; d < 3; ++d)
                    d_sum_const_dR[(g * natom + iatom) * 3 + d] +=
                        c * dP_i_dRi[3 * iatom + d];
                }
              }
              for (int32_t jatom = 0; jatom < natom; ++jatom) {
                if (jatom == iatom)
                  continue;
                for (int d = 0; d < 3; ++d) {
                  const double v =
                      cell_fn[iatom] * dP_i_dRj[(iatom * natom + jatom) * 3 + d];
                  d_sum_Pm_dR[3 * jatom + d] += v;
                  if (is_constraint[iatom]) {
                    for (int32_t g = 0; g < ngroup; ++g) {
                      if (!atom_in_group[g * natom + iatom])
                        continue;
                      const double c = group_coeff_mat[g * natom + iatom];
                      d_sum_const_dR[(g * natom + jatom) * 3 + d] += c * v;
                    }
                  }
                }
              }
            }
          } else {
            cell_fn[iatom] = 0.0;
            skip_me[iatom] = 1;
            if (should_skip) {
              if (is_constraint[iatom])
                nskipped++;
              if (nskipped == ncatom)
                break;
            }
          }
        }
        if (nskipped == ncatom)
          continue;

        std::fill(sum_g.begin(), sum_g.end(), 0.0);
        for (int32_t g = 0; g < ngroup; ++g) {
          for (int32_t p = group_offsets[g]; p < group_offsets[g + 1]; ++p) {
            sum_g[g] += group_coeffs[p] * cell_fn[group_atoms[p] - 1];
          }
        }
        double sum_all = 0.0;
        for (int32_t a = 0; a < natom; ++a)
          sum_all += cell_fn[a];

        if (calc_forces && std::abs(sum_all) > 1.0e-6) {
          for (int32_t g = 0; g < ngroup; ++g) {
            const double rho_val =
                spin_weights[2 * g + 0] * rho_alpha[idx] +
                ((nspins >= 2 && rho_beta)
                     ? spin_weights[2 * g + 1] * rho_beta[idx]
                     : 0.0);
            for (int32_t a = 0; a < natom; ++a) {
              for (int d = 0; d < 3; ++d) {
                const double grad =
                    d_sum_const_dR[(g * natom + a) * 3 + d] / sum_all -
                    sum_g[g] * d_sum_Pm_dR[3 * a + d] / (sum_all * sum_all);
                integrated[(g * natom + a) * 3 + d] += grad * rho_val;
              }
            }
          }
        }
        if (calc_weights && std::abs(sum_all) > 1.0e-6) {
          for (int32_t g = 0; g < ngroup; ++g)
            weights[g][idx] = sum_g[g] / sum_all;
          for (int32_t c = 0; c < ncatom; ++c)
            charges[c][idx] = cell_fn[catoms[c] - 1] / sum_all;
        }
      }
    }
  }
}

} // namespace

int main() {
#ifdef __GLIBC__
  feenableexcept(FE_DIVBYZERO | FE_INVALID);
#endif
  const int32_t natom = 8;
  const double L[3] = {10.0, 11.0, 12.0};
  const int32_t bo_lo[3] = {-7, -7, -8};
  const int32_t bo_hi[3] = {6, 7, 7};
  const int64_t nx = bo_hi[0] - bo_lo[0] + 1;
  const int64_t ny = bo_hi[1] - bo_lo[1] + 1;
  const int64_t nz = bo_hi[2] - bo_lo[2] + 1;
  const size_t ngrid = static_cast<size_t>(nx) * ny * nz;
  const double dr[3] = {L[0] / nx, L[1] / ny, L[2] / nz};
  const double shift[3] = {0.0, -0.5 * dr[1], 0.0};
  const double dvol = dr[0] * dr[1] * dr[2];

  double coords[24] = {
      0.15, 10.7, 11.8,
      9.85, 0.25, 0.12,
      (-7 + 3) * dr[0] + shift[0] + 5.0, (-7 + 4) * dr[1] + shift[1] + 5.5,
      (-8 + 5) * dr[2] + shift[2] + 6.0,
      3.2, 4.1, 5.2,
      6.8, 5.9, 6.1,
      2.1, 7.2, 3.3,
      7.9, 2.3, 8.7,
      5.0, 5.5, 6.0};
  double cutoffs[8] = {4.2, 3.8, 4.5, 3.5, 4.0, 3.2, 3.6, 4.1};
  double radii[8] = {1.2, 0.7, 1.5, 1.0, 1.3, 0.8, 1.1, 1.4};
  double aij[64]{};
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j)
      if (i != j) {
        const double u = (radii[i] / radii[j] - 1.0) / (radii[i] / radii[j] + 1.0);
        aij[i + 8 * j] = std::clamp(u / (u * u - 1.0), -0.5, 0.5);
      }

  int32_t catoms[6] = {1, 2, 3, 4, 5, 6};
  int32_t goff[3] = {0, 3, 5};
  int32_t gatoms[5] = {1, 2, 3, 4, 5};
  double gcoeffs[5] = {1.0, 1.0, -0.5, 1.0, 1.0};

  std::vector<double> rho_a(ngrid), rho_b(ngrid);
  const int32_t cav_lo = bo_lo[2] + 2, cav_hi = bo_hi[2] - 2;
  const size_t cav_sz = static_cast<size_t>(nx) * ny * (cav_hi - cav_lo + 1);
  std::vector<double> cavity(cav_sz);
  for (size_t idx = 0; idx < ngrid; ++idx) {
    rho_a[idx] = 0.02 + 0.01 * std::sin(0.1 * idx);
    rho_b[idx] = 0.015 + 0.008 * std::cos(0.13 * idx);
  }
  for (size_t idx = 0; idx < cav_sz; ++idx) {
    cavity[idx] = ((idx % 7) == 0) ? 1.0e-9 : 1.0e-4;
  }

  const int32_t perds[3][3] = {{1, 1, 1}, {1, 1, 0}, {0, 0, 0}};
  for (int p = 0; p < 3; ++p) {
    for (int cfg = 0; cfg < 4; ++cfg) {
      const int32_t adj = (cfg & 1);
      const int32_t skp = (cfg & 2) ? 1 : 0;
      const int32_t cav = (cfg >= 2) ? 1 : 0;
      const int32_t nsp = (cfg == 0) ? 1 : 2;
      const double sw[4] = {dvol, (nsp == 2 ? dvol : 0.0),
                            (cfg == 2 ? dvol : 0.0),
                            (cfg == 3 ? dvol : (nsp == 2 ? -dvol : 0.0))};

      std::vector<std::vector<double>> rw, rc(6);
      std::vector<double> rf;
      ref_becke_weight_and_force(
          natom, bo_lo, bo_hi, dr, shift, L, perds[p], coords, cutoffs, adj,
          aij, skp, 6, catoms, 2, goff, gatoms, gcoeffs, cav, 1.0e-6,
          cavity.data(), cav_lo, cav_hi, true, true, nsp, rho_a.data(),
          rho_b.data(), sw, rw, rc, rf);

      std::vector<double> cw0(ngrid, -99.0), cw1(ngrid, -99.0);
      double *wptrs[2] = {cw0.data(), cw1.data()};
      std::vector<std::vector<double>> cc(6, std::vector<double>(ngrid, -99.0));
      double *cptrs[6] = {cc[0].data(), cc[1].data(), cc[2].data(),
                          cc[3].data(), cc[4].data(), cc[5].data()};
      const int32_t rc_w = call_becke_weight(
          natom, bo_lo, bo_hi, dr, shift, L, perds[p], coords, cutoffs, adj,
          aij, skp, 6, catoms, 2, goff, gatoms, gcoeffs, cav, 1.0e-6,
          cavity.data(), cav_lo, cav_hi, 1, wptrs, cptrs);

      std::vector<double> cf(2 * 3 * natom, -99.0);
      const int32_t rc_f = call_becke_force(
          natom, bo_lo, bo_hi, dr, shift, L, perds[p], coords, cutoffs, adj,
          aij, skp, 6, catoms, 2, goff, gatoms, gcoeffs, cav, 1.0e-6,
          cavity.data(), cav_lo, cav_hi, nsp, rho_a.data(),
          (nsp == 2 ? rho_b.data() : nullptr), sw, cf.data());
      if (rc_w != 0 || rc_f != 0) {
        std::fprintf(stderr, "FAIL valid call returned non-zero rc (%d, %d)\n",
                     rc_w, rc_f);
        return 1;
      }

      double max_w = 0.0, max_c = 0.0, max_f = 0.0;
      for (size_t i = 0; i < ngrid; ++i) {
        if (!std::isfinite(cw0[i]) || !std::isfinite(cw1[i]) ||
            !std::isfinite(rw[0][i]) || !std::isfinite(rw[1][i])) {
          std::fprintf(stderr, "FAIL non-finite weight perd=(%d,%d,%d) cfg=%d\n",
                       perds[p][0], perds[p][1], perds[p][2], cfg);
          return 1;
        }
        max_w = std::max(max_w, std::max(std::abs(cw0[i] - rw[0][i]),
                                         std::abs(cw1[i] - rw[1][i])));
        for (int c = 0; c < 6; ++c) {
          if (!std::isfinite(cc[c][i]) || !std::isfinite(rc[c][i])) {
            std::fprintf(stderr, "FAIL non-finite charge perd=(%d,%d,%d) cfg=%d\n",
                         perds[p][0], perds[p][1], perds[p][2], cfg);
            return 1;
          }
          max_c = std::max(max_c, std::abs(cc[c][i] - rc[c][i]));
        }
      }
      for (size_t i = 0; i < cf.size(); ++i) {
        if (!std::isfinite(cf[i]) || !std::isfinite(rf[i])) {
          std::fprintf(stderr, "FAIL non-finite force perd=(%d,%d,%d) cfg=%d\n",
                       perds[p][0], perds[p][1], perds[p][2], cfg);
          return 1;
        }
        max_f = std::max(max_f, std::abs(cf[i] - rf[i]));
      }

      if (!(max_w <= 1.0e-14) || !(max_c <= 1.0e-14) || !(max_f <= 1.0e-13)) {
        std::fprintf(stderr,
                     "FAIL perd=(%d,%d,%d) cfg=%d max_w=%.3e max_c=%.3e max_f=%.3e\n",
                     perds[p][0], perds[p][1], perds[p][2], cfg, max_w, max_c,
                     max_f);
        return 1;
      }
    }
  }

  // Empty slab, empty cavity_mat (cavity == nullptr), and tiny cutoffs (sum_P == 0)
  {
    const int32_t e_lo[3] = {1, 0, 0}, e_hi[3] = {0, 2, 2};
    double dummy_w[2]{9.0, 9.0}, *ew[2] = {dummy_w, dummy_w + 1};
    double ef[48]; std::fill(std::begin(ef), std::end(ef), 7.0);
    if (call_becke_weight(natom, e_lo, e_hi, dr, shift, L, perds[1], coords,
                              cutoffs, 0, nullptr, 1, 6, catoms, 2, goff, gatoms,
                              gcoeffs, 0, 1.0e-6, nullptr, 1, 0, 0, ew,
                              nullptr) != 0 ||
        call_becke_force(
            natom, e_lo, e_hi, dr, shift, L, perds[1], coords, cutoffs, 0,
            nullptr, 1, 6, catoms, 2, goff, gatoms, gcoeffs, 0, 1.0e-6, nullptr,
            1, 0, 1, rho_a.data(), nullptr, (const double[]){dvol, 0.0, dvol, 0.0},
            ef) != 0) {
      std::fprintf(stderr, "FAIL empty slab non-zero rc!\n");
      return 1;
    }
    for (double v : ef) {
      if (v != 0.0) { std::fprintf(stderr, "FAIL empty slab!\n"); return 1; }
    }

    // Empty cavity_mat (cavity_confine=1, cavity=nullptr) must return exact 0
    std::vector<double> w0(ngrid, 5.0), w1(ngrid, 5.0);
    double *wp[2] = {w0.data(), w1.data()};
    if (call_becke_weight(natom, bo_lo, bo_hi, dr, shift, L, perds[1], coords,
                              cutoffs, 1, aij, 1, 6, catoms, 2, goff, gatoms,
                              gcoeffs, 1, 1.0e-6, nullptr, 1, 0, 0, wp,
                              nullptr) != 0) {
      std::fprintf(stderr, "FAIL empty cavity weight non-zero rc!\n");
      return 1;
    }
    std::fill(std::begin(ef), std::end(ef), 3.0);
    if (call_becke_force(
            natom, bo_lo, bo_hi, dr, shift, L, perds[1], coords, cutoffs, 1,
            aij, 1, 6, catoms, 2, goff, gatoms, gcoeffs, 1, 1.0e-6, nullptr,
            1, 0, 2, rho_a.data(), rho_b.data(),
            (const double[]){dvol, dvol, dvol, -dvol}, ef) != 0) {
      std::fprintf(stderr, "FAIL empty cavity force non-zero rc!\n");
      return 1;
    }
    // Invalid argument guardrails must return non-zero rc without throwing
    const int32_t bad_gatoms[5] = {1, 2, 99, 4, 5};
    const double bad_L[3] = {10.0, 0.0, 12.0};
    if (call_becke_weight(0, bo_lo, bo_hi, dr, shift, L, perds[1], coords,
                              cutoffs, 0, nullptr, 1, 6, catoms, 2, goff, gatoms,
                              gcoeffs, 0, 1.0e-6, nullptr, 1, 0, 0, wp,
                              nullptr) == 0 ||
        call_becke_weight(natom, bo_lo, bo_hi, dr, shift, bad_L, perds[1],
                              coords, cutoffs, 0, nullptr, 1, 6, catoms, 2, goff,
                              gatoms, gcoeffs, 0, 1.0e-6, nullptr, 1, 0, 0, wp,
                              nullptr) == 0 ||
        call_becke_weight(natom, bo_lo, bo_hi, dr, shift, L, perds[1],
                              coords, cutoffs, 0, nullptr, 1, 6, catoms, 2, goff,
                              bad_gatoms, gcoeffs, 0, 1.0e-6, nullptr, 1, 0, 0,
                              wp, nullptr) == 0 ||
        call_becke_force(
            natom, bo_lo, bo_hi, dr, shift, L, perds[1], coords, cutoffs, 1,
            nullptr, 1, 6, catoms, 2, goff, gatoms, gcoeffs, 0, 1.0e-6, nullptr,
            1, 0, 2, rho_a.data(), nullptr,
            (const double[]){dvol, dvol, dvol, -dvol}, ef) == 0) {
      std::fprintf(stderr, "FAIL invalid argument returned rc == 0!\n");
      return 1;
    }
    for (size_t i = 0; i < ngrid; ++i) {
      if (w0[i] != 0.0 || w1[i] != 0.0) {
        std::fprintf(stderr, "FAIL empty cavity weight!\n"); return 1;
      }
    }
    for (double v : ef) {
      if (v != 0.0) { std::fprintf(stderr, "FAIL empty cavity force!\n"); return 1; }
    }
  }

  // Finite-difference force verification (PERIODIC XY, adjust=1)
  {
    double coords_fd[24];
    std::memcpy(coords_fd, coords, sizeof(coords_fd));
    coords_fd[2 * 3 + 0] += 0.17;
    coords_fd[2 * 3 + 1] += 0.13;
    coords_fd[2 * 3 + 2] += 0.19;
    std::vector<double> smooth_rho(ngrid, 0.0);
    for (int32_t kz = bo_lo[2]; kz <= bo_hi[2]; ++kz) {
      for (int32_t jy = bo_lo[1]; jy <= bo_hi[1]; ++jy) {
        for (int32_t ix = bo_lo[0]; ix <= bo_hi[0]; ++ix) {
          const size_t idx = (ix - bo_lo[0]) + nx * ((jy - bo_lo[1]) + ny * (kz - bo_lo[2]));
          const double gx = ix * dr[0] + shift[0], gy = jy * dr[1] + shift[1], gz = kz * dr[2] + shift[2];
          const double r2 = (gx - 3.0) * (gx - 3.0) + (gy - 4.0) * (gy - 4.0) + (gz - 5.0) * (gz - 5.0);
          const double r2a = (gx - 2.0) * (gx - 2.0) + (gy - 4.0) * (gy - 4.0) + (gz - 5.0) * (gz - 5.0);
          if (r2 < 2.2) smooth_rho[idx] = std::exp(-2.0 * r2) * (1.0 - std::exp(-5.0 * r2a));
        }
      }
    }
    const double big_cut[8] = {20, 20, 20, 20, 20, 20, 20, 20};
    const double sw_fd[4] = {dvol, 0.0, dvol, 0.0};
    std::vector<double> cf_fd(2 * 3 * natom);
    call_becke_force(
        natom, bo_lo, bo_hi, dr, shift, L, perds[1], coords_fd, big_cut, 1, aij,
        1, 6, catoms, 2, goff, gatoms, gcoeffs, 0, 1.0e-6, nullptr, 1, 0, 1,
        smooth_rho.data(), nullptr, sw_fd, cf_fd.data());

    double max_fd_err = 0.0;
    const double delta = 1.0e-6;
    std::vector<double> w0p(ngrid), w1p(ngrid), w0m(ngrid), w1m(ngrid);
    double *wp[2] = {w0p.data(), w1p.data()};
    double *wm[2] = {w0m.data(), w1m.data()};
    for (int32_t a = 0; a < natom; ++a) {
      for (int d = 0; d < 3; ++d) {
        const double c_save = coords_fd[3 * a + d];
        coords_fd[3 * a + d] = c_save + delta;
        call_becke_weight(natom, bo_lo, bo_hi, dr, shift, L, perds[1],
                              coords_fd, big_cut, 1, aij, 1, 6, catoms, 2, goff,
                              gatoms, gcoeffs, 0, 1.0e-6, nullptr, 1, 0, 0, wp,
                              nullptr);
        coords_fd[3 * a + d] = c_save - delta;
        call_becke_weight(natom, bo_lo, bo_hi, dr, shift, L, perds[1],
                              coords_fd, big_cut, 1, aij, 1, 6, catoms, 2, goff,
                              gatoms, gcoeffs, 0, 1.0e-6, nullptr, 1, 0, 0, wm,
                              nullptr);
        coords_fd[3 * a + d] = c_save;
        double e0p = 0.0, e0m = 0.0, e1p = 0.0, e1m = 0.0;
        for (size_t i = 0; i < ngrid; ++i) {
          e0p += smooth_rho[i] * w0p[i] * dvol;
          e0m += smooth_rho[i] * w0m[i] * dvol;
          e1p += smooth_rho[i] * w1p[i] * dvol;
          e1m += smooth_rho[i] * w1m[i] * dvol;
        }
        const double fd0 = (e0p - e0m) / (2.0 * delta);
        const double fd1 = (e1p - e1m) / (2.0 * delta);
        if (!std::isfinite(cf_fd[3 * a + d]) || !std::isfinite(fd0) ||
            !std::isfinite(cf_fd[3 * natom + 3 * a + d]) || !std::isfinite(fd1)) {
          std::fprintf(stderr, "FAIL non-finite FD force check\n");
          return 1;
        }
        max_fd_err = std::max(max_fd_err, std::abs(cf_fd[3 * a + d] - fd0));
        max_fd_err = std::max(max_fd_err, std::abs(cf_fd[3 * natom + 3 * a + d] - fd1));
      }
    }
    if (!(max_fd_err <= 1.0e-8)) {
      std::fprintf(stderr, "FAIL FD force check max_fd_err=%.3e\n", max_fd_err);
      return 1;
    }

    // Streaming atomic charges verification: nspins=1 & nspins=2, adjust/skip/cavity/perd
    double max_q_err = 0.0;
    {
      const int32_t bo_lo_q[3] = {-2, 1, -1};
      const int32_t bo_hi_q[3] = {5, 6, 4};
      const int32_t nxq = bo_hi_q[0] - bo_lo_q[0] + 1;
      const int32_t nyq = bo_hi_q[1] - bo_lo_q[1] + 1;
      const int32_t nzq = bo_hi_q[2] - bo_lo_q[2] + 1;
      const size_t ngridq = static_cast<size_t>(nxq) * nyq * nzq;
      const double drq[3] = {0.35, 0.40, 0.30};
      const double dvolq = drq[0] * drq[1] * drq[2];
      const double shiftq[3] = {0.1, -0.2, 0.05};
      const double cellq[3] = {4.2, 4.0, 3.6};
      const int32_t natomq = 4;
      const double coordsq[12] = {0.5, 0.8, 0.2, 1.9, 1.2, 0.9, -0.3, 1.8, -0.1, 1.1, 0.4, 1.1};
      const double cutoffsq[4] = {2.5, 2.2, 2.8, 2.4};
      const double aijq[16] = {0.0, 0.12, -0.08, 0.05, -0.12, 0.0, 0.15, -0.04,
                               0.08, -0.15, 0.0, 0.09, -0.05, 0.04, -0.09, 0.0};
      const int32_t catomsq[2] = {1, 3};
      const int32_t goffq[2] = {0, 2};
      const int32_t gatomsq[2] = {1, 3};
      const double gcoeffsq[2] = {1.0, -1.0};
      std::vector<double> rho_aq(ngridq), rho_bq(ngridq), cavq(ngridq);
      for (size_t i = 0; i < ngridq; ++i) {
        rho_aq[i] = 0.2 + 0.01 * static_cast<double>(i % 17);
        rho_bq[i] = 0.15 + 0.007 * static_cast<double>((i * 3) % 19);
        cavq[i] = (i % 5 == 0) ? 1.0e-7 : 5.0e-3;
      }
      const int32_t perds[3][3] = {{1, 1, 1}, {1, 1, 0}, {0, 0, 0}};
      for (int p = 0; p < 3; ++p) {
        for (int adjust = 0; adjust <= 1; ++adjust) {
          for (int should_skip = 0; should_skip <= 1; ++should_skip) {
            for (int cav_conf = 0; cav_conf <= 1; ++cav_conf) {
              for (int nspins = 1; nspins <= 2; ++nspins) {
                std::vector<std::vector<double>> rw(1, std::vector<double>(ngridq, 0.0));
                std::vector<std::vector<double>> rq(2, std::vector<double>(ngridq, 0.0));
                std::vector<double> rint(6, 0.0);
                const double spin_w[2] = {1.0, 1.0};
                ref_becke_weight_and_force(
                    natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[p], coordsq,
                    cutoffsq, adjust, aijq, should_skip, 2, catomsq, 1, goffq, gatomsq,
                    gcoeffsq, cav_conf, 1.0e-4, cav_conf ? cavq.data() : nullptr,
                    bo_lo_q[2], bo_hi_q[2], true, false, nspins, rho_aq.data(),
                    (nspins == 2) ? rho_bq.data() : nullptr, spin_w, rw, rq, rint);
                std::vector<double> q_out(static_cast<size_t>(nspins) * 2, -99.0);
                int32_t rc = call_becke_atomic_charges(
                    natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[p], coordsq,
                    cutoffsq, adjust, aijq, should_skip, 2, catomsq, 1, goffq, gatomsq,
                    gcoeffsq, cav_conf, 1.0e-4, cav_conf ? cavq.data() : nullptr,
                    bo_lo_q[2], bo_hi_q[2], nspins, dvolq, rho_aq.data(),
                    (nspins == 2) ? rho_bq.data() : nullptr, q_out.data());
                if (rc != 0) {
                  std::fprintf(stderr, "FAIL streaming charges rc=%d\n", rc);
                  return 1;
                }
                std::vector<double> w_tmp(ngridq, -99.0);
                double *wp_tmp[1] = {w_tmp.data()};
                cp2k_hpc_becke_charge_cache_t *q_cache = nullptr;
                int32_t rc_wc = call_becke_weight_and_cache(
                    natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[p], coordsq,
                    cutoffsq, adjust, aijq, should_skip, 2, catomsq, 1, goffq, gatomsq,
                    gcoeffsq, cav_conf, 1.0e-4, cav_conf ? cavq.data() : nullptr,
                    bo_lo_q[2], bo_hi_q[2], 0, wp_tmp, nullptr, 1, &q_cache);
                if (rc_wc != 0) {
                  std::fprintf(stderr, "FAIL weight_and_cache rc=%d\n", rc_wc);
                  return 1;
                }
                // Without small-grid floor, fully-periodic dense small grid aborts
                // caching cleanly when active entries exceed 25% of dense (ncatom * ngrid).
                if (p == 0 && cav_conf == 0 && q_cache != nullptr) {
                  std::fprintf(stderr,
                               "FAIL expected dense small grid to abort cache without floor\n");
                  cp2k_hpc_becke_charge_cache_destroy(&q_cache);
                  return 1;
                }
                for (size_t i = 0; i < ngridq; ++i) {
                  max_q_err = std::max(max_q_err, std::abs(w_tmp[i] - rw[0][i]));
                }
                std::vector<double> q_cached(static_cast<size_t>(nspins) * 2, -99.0);
                if (q_cache != nullptr) {
                  int32_t rc_qc = cp2k_hpc_becke_charges_from_cache(
                      q_cache, static_cast<int64_t>(ngridq), 2, nspins, dvolq,
                      rho_aq.data(), (nspins == 2) ? rho_bq.data() : nullptr,
                      q_cached.data());
                  if (rc_qc != 0) {
                    std::fprintf(stderr, "FAIL charges_from_cache rc=%d\n", rc_qc);
                    cp2k_hpc_becke_charge_cache_destroy(&q_cache);
                    return 1;
                  }
                }
                for (int c = 0; c < 2; ++c) {
                  double ref_qa = 0.0, ref_qb = 0.0;
                  for (size_t i = 0; i < ngridq; ++i) {
                    ref_qa += rq[c][i] * rho_aq[i];
                    if (nspins == 2) ref_qb += rq[c][i] * rho_bq[i];
                  }
                  if (!std::isfinite(q_out[c]) || !std::isfinite(ref_qa)) {
                    std::fprintf(stderr, "FAIL non-finite streaming charge c=%d\n", c);
                    cp2k_hpc_becke_charge_cache_destroy(&q_cache);
                    return 1;
                  }
                  max_q_err = std::max(max_q_err, std::abs(q_out[c] - dvolq * ref_qa));
                  if (q_cache != nullptr) {
                    if (!std::isfinite(q_cached[c])) {
                      std::fprintf(stderr, "FAIL non-finite cached charge c=%d\n", c);
                      cp2k_hpc_becke_charge_cache_destroy(&q_cache);
                      return 1;
                    }
                    max_q_err = std::max(max_q_err, std::abs(q_cached[c] - dvolq * ref_qa));
                    max_q_err = std::max(max_q_err, std::abs(q_cached[c] - q_out[c]));
                  }
                  if (nspins == 2) {
                    if (!std::isfinite(q_out[2 + c]) || !std::isfinite(ref_qb)) {
                      std::fprintf(stderr, "FAIL non-finite streaming charge spin2 c=%d\n", c);
                      cp2k_hpc_becke_charge_cache_destroy(&q_cache);
                      return 1;
                    }
                    max_q_err = std::max(max_q_err, std::abs(q_out[2 + c] - dvolq * ref_qb));
                    if (q_cache != nullptr) {
                      if (!std::isfinite(q_cached[2 + c])) {
                        std::fprintf(stderr, "FAIL non-finite cached charge spin2 c=%d\n", c);
                        cp2k_hpc_becke_charge_cache_destroy(&q_cache);
                        return 1;
                      }
                      max_q_err = std::max(max_q_err, std::abs(q_cached[2 + c] - dvolq * ref_qb));
                      max_q_err = std::max(max_q_err, std::abs(q_cached[2 + c] - q_out[2 + c]));
                    }
                  }
                }
                cp2k_hpc_becke_charge_cache_destroy(&q_cache);
                if (q_cache != nullptr) {
                  std::fprintf(stderr, "FAIL cache destroy did not null handle\n");
                  return 1;
                }
              }
            }
          }
        }
      }
      // Edge cases: empty slab, ncatom == 0, empty cavity pointer, invalid args
      double q_edge[4] = {1.0, 2.0, 3.0, 4.0};
      const int32_t bo_empty_lo[3] = {0, 0, 5}, bo_empty_hi[3] = {1, 1, 4};
      if (call_becke_atomic_charges(
              natomq, bo_empty_lo, bo_empty_hi, drq, shiftq, cellq, perds[0], coordsq,
              cutoffsq, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 0, 1.0e-4,
              nullptr, 5, 4, 2, dvolq, nullptr, nullptr, q_edge) != 0 ||
          q_edge[0] != 0.0 || q_edge[1] != 0.0 || q_edge[2] != 0.0 || q_edge[3] != 0.0) {
        std::fprintf(stderr, "FAIL streaming empty slab check\n");
        return 1;
      }
      if (call_becke_atomic_charges(
              natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[0], coordsq,
              cutoffsq, 0, aijq, 0, 0, nullptr, 1, goffq, gatomsq, gcoeffsq, 0, 1.0e-4,
              nullptr, bo_lo_q[2], bo_hi_q[2], 1, dvolq, rho_aq.data(), nullptr, nullptr) != 0) {
        std::fprintf(stderr, "FAIL streaming ncatom=0 check\n");
        return 1;
      }
      q_edge[0] = 7.0;
      q_edge[1] = 8.0;
      if (call_becke_atomic_charges(
              natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[0], coordsq,
              cutoffsq, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 1, 1.0e-4,
              nullptr, bo_lo_q[2], bo_hi_q[2], 1, dvolq, rho_aq.data(), nullptr, q_edge) != 0 ||
          q_edge[0] != 0.0 || q_edge[1] != 0.0) {
        std::fprintf(stderr, "FAIL streaming empty cavity check\n");
        return 1;
      }
      if (call_becke_atomic_charges(
              natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[0], coordsq,
              cutoffsq, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 0, 1.0e-4,
              nullptr, bo_lo_q[2], bo_hi_q[2], 0, dvolq, rho_aq.data(), nullptr, q_edge) != -1 ||
          call_becke_atomic_charges(
              natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[0], coordsq,
              cutoffsq, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 0, 1.0e-4,
              nullptr, bo_lo_q[2], bo_hi_q[2], 3, dvolq, rho_aq.data(), nullptr, q_edge) != -1 ||
          call_becke_atomic_charges(
              natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[0], coordsq,
              cutoffsq, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 0, 1.0e-4,
              nullptr, bo_lo_q[2], bo_hi_q[2], 1, -1.0, rho_aq.data(), nullptr, q_edge) != -1 ||
          call_becke_atomic_charges(
              natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[0], coordsq,
              cutoffsq, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 0, 1.0e-4,
              nullptr, bo_lo_q[2], bo_hi_q[2], 1, dvolq, nullptr, nullptr, q_edge) != -1 ||
          call_becke_atomic_charges(
              natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[0], coordsq,
              cutoffsq, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 0, 1.0e-4,
              nullptr, bo_lo_q[2], bo_hi_q[2], 2, dvolq, rho_aq.data(), nullptr, q_edge) != -1 ||
          call_becke_atomic_charges(
              natomq, bo_lo_q, bo_hi_q, drq, shiftq, cellq, perds[0], coordsq,
              cutoffsq, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 0, 1.0e-4,
              nullptr, bo_lo_q[2], bo_hi_q[2], 1, dvolq, rho_aq.data(), nullptr, nullptr) != -1) {
        std::fprintf(stderr, "FAIL streaming invalid-args rc!=-1 check\n");
        return 1;
      }
      // Sparse cache lifecycle (localized sparse grid succeeds; rebuild/replace,
      // build_cache=0 reset, empty slab/cavity, invalid args)
      {
        cp2k_hpc_becke_charge_cache_destroy(nullptr);
        const int32_t bo_sp_lo[3] = {-8, -8, -8};
        const int32_t bo_sp_hi[3] = {7, 7, 7};
        const size_t ngrid_sp = 16u * 16u * 16u;
        const double dr_sp[3] = {1.0, 1.0, 1.0};
        const double shift_sp[3] = {0.0, 0.0, 0.0};
        const double cell_sp[3] = {16.0, 16.0, 16.0};
        const double dvol_sp = 1.0;
        const double cutoffs_sp[4] = {2.2, 2.2, 2.2, 2.2};
        const double coords_sp[12] = {6.0, 8.0, 8.0, 10.0, 8.0, 8.0,
                                      8.0, 6.0, 8.0, 8.0, 10.0, 8.0};
        std::vector<double> rho_asp(ngrid_sp), rho_bsp(ngrid_sp);
        for (size_t i = 0; i < ngrid_sp; ++i) {
          rho_asp[i] = 0.15 + 0.005 * static_cast<double>(i % 13);
          rho_bsp[i] = 0.10 + 0.004 * static_cast<double>(i % 11);
        }
        std::vector<double> w_lc(ngrid_sp, 0.0), q_stream_sp(4, -99.0),
            q_lc(4, -99.0);
        double *wp_lc[1] = {w_lc.data()};
        cp2k_hpc_becke_charge_cache_t *lc_cache = nullptr;
        if (call_becke_atomic_charges(
                natomq, bo_sp_lo, bo_sp_hi, dr_sp, shift_sp, cell_sp, perds[0],
                coords_sp, cutoffs_sp, 1, aijq, 1, 2, catomsq, 1, goffq, gatomsq,
                gcoeffsq, 0, 1.0e-4, nullptr, bo_sp_lo[2], bo_sp_hi[2], 2,
                dvol_sp, rho_asp.data(), rho_bsp.data(), q_stream_sp.data()) != 0 ||
            call_becke_weight_and_cache(
                natomq, bo_sp_lo, bo_sp_hi, dr_sp, shift_sp, cell_sp, perds[0],
                coords_sp, cutoffs_sp, 1, aijq, 1, 2, catomsq, 1, goffq, gatomsq,
                gcoeffsq, 0, 1.0e-4, nullptr, bo_sp_lo[2], bo_sp_hi[2], 0,
                wp_lc, nullptr, 1, &lc_cache) != 0 ||
            lc_cache == nullptr) {
          std::fprintf(stderr, "FAIL sparse cache lifecycle build 1\n");
          return 1;
        }
        // Replace live handle in-place (ASan/LSan verifies old cache freed)
        if (call_becke_weight_and_cache(
                natomq, bo_sp_lo, bo_sp_hi, dr_sp, shift_sp, cell_sp, perds[0],
                coords_sp, cutoffs_sp, 1, aijq, 1, 2, catomsq, 1, goffq, gatomsq,
                gcoeffsq, 0, 1.0e-4, nullptr, bo_sp_lo[2], bo_sp_hi[2], 0,
                wp_lc, nullptr, 1, &lc_cache) != 0 ||
            lc_cache == nullptr ||
            cp2k_hpc_becke_charges_from_cache(
                lc_cache, static_cast<int64_t>(ngrid_sp), 2, 2, dvol_sp,
                rho_asp.data(), rho_bsp.data(), q_lc.data()) != 0) {
          std::fprintf(stderr, "FAIL sparse cache lifecycle rebuild replace\n");
          cp2k_hpc_becke_charge_cache_destroy(&lc_cache);
          return 1;
        }
        for (int c = 0; c < 4; ++c) {
          max_q_err = std::max(max_q_err, std::abs(q_lc[c] - q_stream_sp[c]));
        }
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        if (cp2k_hpc_becke_charges_from_cache(nullptr, static_cast<int64_t>(ngrid_sp), 2,
                                              1, dvol_sp, rho_asp.data(), nullptr, q_lc.data()) != -1 ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp) + 1, 2,
                                              1, dvol_sp, rho_asp.data(), nullptr, q_lc.data()) != -1 ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp), 3,
                                              1, dvol_sp, rho_asp.data(), nullptr, q_lc.data()) != -1 ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp), 2,
                                              0, dvol_sp, rho_asp.data(), nullptr, q_lc.data()) != -1 ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp), 2,
                                              3, dvol_sp, rho_asp.data(), nullptr, q_lc.data()) != -1 ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp), 2,
                                              1, -1.0, rho_asp.data(), nullptr, q_lc.data()) != -1 ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp), 2,
                                              1, qnan, rho_asp.data(), nullptr, q_lc.data()) != -1 ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp), 2,
                                              1, dvol_sp, nullptr, nullptr, q_lc.data()) != -1 ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp), 2,
                                              2, dvol_sp, rho_asp.data(), nullptr, q_lc.data()) != -1 ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp), 2,
                                              1, dvol_sp, rho_asp.data(), nullptr, nullptr) != -1) {
          std::fprintf(stderr, "FAIL charges_from_cache invalid-args rc!=-1\n");
          cp2k_hpc_becke_charge_cache_destroy(&lc_cache);
          return 1;
        }
        // build_cache == 0 clears existing cache handle cleanly
        if (call_becke_weight_and_cache(
                natomq, bo_sp_lo, bo_sp_hi, dr_sp, shift_sp, cell_sp, perds[0], coords_sp,
                cutoffs_sp, 1, aijq, 1, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 0,
                1.0e-4, nullptr, bo_sp_lo[2], bo_sp_hi[2], 0, wp_lc, nullptr, 0,
                &lc_cache) != 0 ||
            lc_cache != nullptr) {
          std::fprintf(stderr, "FAIL build_cache=0 did not clear handle\n");
          return 1;
        }
        // Empty cavity (cavity_confine=1, cavity=nullptr) yields valid empty cache returning 0
        q_lc = {7.0, 8.0, 9.0, 10.0};
        if (call_becke_weight_and_cache(
                natomq, bo_sp_lo, bo_sp_hi, dr_sp, shift_sp, cell_sp, perds[0], coords_sp,
                cutoffs_sp, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 1,
                1.0e-4, nullptr, bo_sp_lo[2], bo_sp_hi[2], 0, wp_lc, nullptr, 1,
                &lc_cache) != 0 ||
            lc_cache == nullptr ||
            cp2k_hpc_becke_charges_from_cache(lc_cache, static_cast<int64_t>(ngrid_sp), 2,
                                              2, dvol_sp, rho_asp.data(), rho_bsp.data(),
                                              q_lc.data()) != 0 ||
            q_lc[0] != 0.0 || q_lc[1] != 0.0 || q_lc[2] != 0.0 || q_lc[3] != 0.0) {
          std::fprintf(stderr, "FAIL empty cavity cache check\n");
          cp2k_hpc_becke_charge_cache_destroy(&lc_cache);
          return 1;
        }
        // Empty slab clears cache handle without error
        if (call_becke_weight_and_cache(
                natomq, bo_empty_lo, bo_empty_hi, dr_sp, shift_sp, cell_sp, perds[0], coords_sp,
                cutoffs_sp, 0, aijq, 0, 2, catomsq, 1, goffq, gatomsq, gcoeffsq, 0,
                1.0e-4, nullptr, 5, 4, 0, wp_lc, nullptr, 1, &lc_cache) != 0 ||
            lc_cache != nullptr) {
          std::fprintf(stderr, "FAIL empty slab cache check\n");
          return 1;
        }
        // Dense grid without unit-test floor must abort cache cleanly (rc=0, handle=NULL)
        {
          const double cutoffs_dense[4] = {30.0, 30.0, 30.0, 30.0};
          cp2k_hpc_becke_charge_cache_t *dense_cache = nullptr;
          if (call_becke_weight_and_cache(
                  natomq, bo_sp_lo, bo_sp_hi, dr_sp, shift_sp, cell_sp, perds[0],
                  coords_sp, cutoffs_dense, 1, aijq, 0, 2, catomsq, 1, goffq, gatomsq,
                  gcoeffsq, 0, 1.0e-4, nullptr, bo_sp_lo[2], bo_sp_hi[2], 0,
                  wp_lc, nullptr, 1, &dense_cache) != 0 ||
              dense_cache != nullptr) {
            std::fprintf(stderr, "FAIL expected dense grid cache abort without floor\n");
            cp2k_hpc_becke_charge_cache_destroy(&dense_cache);
            cp2k_hpc_becke_charge_cache_destroy(&lc_cache);
            return 1;
          }
        }
        cp2k_hpc_becke_charge_cache_destroy(&lc_cache);
      }
      if (!(max_q_err <= 1.0e-14)) {
        std::fprintf(stderr, "FAIL streaming charges max_err=%.3e\n", max_q_err);
        return 1;
      }
    }

    // Exact 3-4-5 Pythagorean boundary split test (HeH-cdft-2, (8,0,-8) on bo_lo[0]=-20 & 0)
    double max_pyth_err = 0.0;
    {
      const double dr_p[3] = {1.0, 1.0, 1.0};
      const double shift_p[3] = {0.0, 0.0, 0.0};
      const double cell_p[3] = {40.0, 20.0, 20.0};
      const int32_t perd_p[3] = {1, 1, 1};
      const double coords_p[6] = {8.0, 0.0, -8.0, 11.0, 4.0, -8.0};
      const double cutoffs_p[2] = {10.0, 10.0};
      const double aij_p[4] = {0.0, 0.1, -0.1, 0.0};
      const int32_t catoms_p[2] = {1, 2};
      const int32_t goff_p[2] = {0, 2};
      const int32_t gatoms_p[2] = {1, 2};
      const double gcoeffs_p[2] = {1.0, -1.0};
      const double spin_w_p[2] = {1.0, 1.0};
      const int32_t slab_lo[2] = {-20, 0};
      const int32_t slab_hi[2] = {-1, 19};
      for (int s = 0; s < 2; ++s) {
        const int32_t bo_lo_p[3] = {slab_lo[s], -10, -10};
        const int32_t bo_hi_p[3] = {slab_hi[s], 9, 9};
        const size_t ngrid_p = 20u * 20u * 20u;
        std::vector<double> rho_ap(ngrid_p), rho_bp(ngrid_p);
        for (size_t i = 0; i < ngrid_p; ++i) {
          rho_ap[i] = 0.1 + 0.003 * static_cast<double>(i % 23);
          rho_bp[i] = 0.08 + 0.002 * static_cast<double>(i % 19);
        }
        std::vector<std::vector<double>> rw(1, std::vector<double>(ngrid_p, 0.0));
        std::vector<std::vector<double>> rq(2, std::vector<double>(ngrid_p, 0.0));
        std::vector<double> rint(6, 0.0);
        ref_becke_weight_and_force(
            2, bo_lo_p, bo_hi_p, dr_p, shift_p, cell_p, perd_p, coords_p, cutoffs_p,
            1, aij_p, 1, 2, catoms_p, 1, goff_p, gatoms_p, gcoeffs_p, 0, 1.0e-4, nullptr,
            bo_lo_p[2], bo_hi_p[2], true, true, 2, rho_ap.data(), rho_bp.data(),
            spin_w_p, rw, rq, rint);
        std::vector<double> cw(ngrid_p), cc0(ngrid_p), cc1(ngrid_p), cf(2 * 3, 0.0), cq(4, 0.0);
        double *wptrs_p[1] = {cw.data()};
        double *cptrs_p[2] = {cc0.data(), cc1.data()};
        if (call_becke_weight(
                2, bo_lo_p, bo_hi_p, dr_p, shift_p, cell_p, perd_p, coords_p, cutoffs_p,
                1, aij_p, 1, 2, catoms_p, 1, goff_p, gatoms_p, gcoeffs_p, 0, 1.0e-4,
                nullptr, bo_lo_p[2], bo_hi_p[2], 1, wptrs_p, cptrs_p) != 0 ||
            call_becke_atomic_charges(
                2, bo_lo_p, bo_hi_p, dr_p, shift_p, cell_p, perd_p, coords_p, cutoffs_p,
                1, aij_p, 1, 2, catoms_p, 1, goff_p, gatoms_p, gcoeffs_p, 0, 1.0e-4,
                nullptr, bo_lo_p[2], bo_hi_p[2], 2, 1.0, rho_ap.data(), rho_bp.data(),
                cq.data()) != 0 ||
            call_becke_force(
                2, bo_lo_p, bo_hi_p, dr_p, shift_p, cell_p, perd_p, coords_p, cutoffs_p,
                1, aij_p, 1, 2, catoms_p, 1, goff_p, gatoms_p, gcoeffs_p, 0, 1.0e-4,
                nullptr, bo_lo_p[2], bo_hi_p[2], 2, rho_ap.data(), rho_bp.data(),
                spin_w_p, cf.data()) != 0) {
          std::fprintf(stderr, "FAIL Pythagorean split rc!=0 slab=%d\n", s);
          return 1;
        }
        double mw = 0.0, mc = 0.0, mq = 0.0, mf = 0.0;
        for (size_t i = 0; i < ngrid_p; ++i) {
          if (!std::isfinite(cw[i]) || !std::isfinite(rw[0][i]) ||
              !std::isfinite(cc0[i]) || !std::isfinite(rq[0][i]) ||
              !std::isfinite(cc1[i]) || !std::isfinite(rq[1][i])) {
            std::fprintf(stderr, "FAIL non-finite Pythagorean grid slab=%d\n", s);
            return 1;
          }
          mw = std::max(mw, std::abs(cw[i] - rw[0][i]));
          mc = std::max(mc, std::abs(cc0[i] - rq[0][i]));
          mc = std::max(mc, std::abs(cc1[i] - rq[1][i]));
        }
        for (int c = 0; c < 2; ++c) {
          double q0 = 0.0, q1 = 0.0;
          for (size_t i = 0; i < ngrid_p; ++i) {
            q0 += rq[c][i] * rho_ap[i];
            q1 += rq[c][i] * rho_bp[i];
          }
          if (!std::isfinite(cq[c]) || !std::isfinite(q0) ||
              !std::isfinite(cq[2 + c]) || !std::isfinite(q1)) {
            std::fprintf(stderr, "FAIL non-finite Pythagorean charge slab=%d\n", s);
            return 1;
          }
          mq = std::max(mq, std::abs(cq[c] - q0) / std::max(1.0, std::abs(q0)));
          mq = std::max(mq, std::abs(cq[2 + c] - q1) / std::max(1.0, std::abs(q1)));
        }
        for (int k = 0; k < 6; ++k) {
          if (!std::isfinite(cf[k]) || !std::isfinite(rint[k])) {
            std::fprintf(stderr, "FAIL non-finite Pythagorean force slab=%d\n", s);
            return 1;
          }
          mf = std::max(mf, std::abs(cf[k] - rint[k]) / std::max(1.0, std::abs(rint[k])));
        }
        max_pyth_err = std::max({max_pyth_err, mw, mc, mq, mf});
      }
      if (!(max_pyth_err <= 1.0e-13)) {
        std::fprintf(stderr, "FAIL Pythagorean boundary split err=%.3e\n", max_pyth_err);
        return 1;
      }
    }

    // R2 General-cell & stored-gradients verification:
    //  (a) Orthorhombic parity (eval_general + stored gradients contraction == force_general)
    //  (b) Partial Z slab grad_iz_lo..grad_iz_hi & just_gradients (weight_ptrs == nullptr)
    //  (c) Skew triclinic cell weights, charges, stored gradients, and FD derivative parity
    double max_gen_err = 0.0;
    {
      // (a) + (b) Orthorhombic stored gradients & partial Z-slab check
      const int32_t natom_g = 3;
      const int32_t bo_lo_g[3] = {-4, -4, -4};
      const int32_t bo_hi_g[3] = {3, 3, 3};
      const int32_t nx_g = 8, ny_g = 8, nz_g = 8;
      const size_t ngrid_g = 512;
      const double L_g[3] = {10.0, 10.0, 10.0};
      const double dr_g[3] = {L_g[0] / nx_g, L_g[1] / ny_g, L_g[2] / nz_g};
      const double dvol_g = dr_g[0] * dr_g[1] * dr_g[2];
      const double hmat_o[9] = {L_g[0], 0, 0, 0, L_g[1], 0, 0, 0, L_g[2]};
      const double hinv_o[9] = {1.0 / L_g[0], 0, 0, 0, 1.0 / L_g[1], 0, 0, 0, 1.0 / L_g[2]};
      const double dh_o[9] = {dr_g[0], 0, 0, 0, dr_g[1], 0, 0, 0, dr_g[2]};
      const double org_o[3] = {0.5 * L_g[0], 0.5 * L_g[1], 0.5 * L_g[2]};
      const double shift_o[3] = {0.0, 0.0, 0.0};
      const int32_t perd_o[3] = {1, 1, 1};
      const double coords_g[9] = {3.2, 4.1, 4.7, 6.4, 5.3, 4.9, 4.8, 6.7, 5.8};
      const double cutoffs_g[3] = {4.2, 4.0, 4.1};
      const double aij_g[9] = {0.0, 0.1, -0.05, -0.1, 0.0, 0.08, 0.05, -0.08, 0.0};
      const int32_t catoms_g[2] = {1, 3};
      const int32_t goff_g[3] = {0, 1, 2};
      const int32_t gatoms_g[2] = {1, 3};
      const double gcoeffs_g[2] = {1.0, 1.0};
      const double sw_g[4] = {dvol_g, 0.5 * dvol_g, -dvol_g, 0.25 * dvol_g};
      std::vector<double> rho_ga(ngrid_g), rho_gb(ngrid_g);
      for (size_t i = 0; i < ngrid_g; ++i) {
        rho_ga[i] = 0.05 + 0.01 * std::sin(0.17 * i);
        rho_gb[i] = 0.03 + 0.008 * std::cos(0.11 * i);
      }

      std::vector<double> w0_ref(ngrid_g), w1_ref(ngrid_g), w0_gen(ngrid_g), w1_gen(ngrid_g);
      double *wp_ref[2] = {w0_ref.data(), w1_ref.data()};
      double *wp_gen[2] = {w0_gen.data(), w1_gen.data()};
      std::vector<double> c0_gen(ngrid_g), c1_gen(ngrid_g);
      double *cp_gen[2] = {c0_gen.data(), c1_gen.data()};
      const size_t grad_sz = 2u * static_cast<size_t>(3 * natom_g) * ngrid_g;
      std::vector<double> grad0(grad_sz / 2, -99.0), grad1(grad_sz / 2, -99.0);
      double *gp_gen[2] = {grad0.data(), grad1.data()};
      std::vector<double> f_gen(2 * 3 * natom_g, 0.0), q_gen(4, 0.0);

      if (call_becke_weight(
              natom_g, bo_lo_g, bo_hi_g, dr_g, shift_o, L_g, perd_o, coords_g,
              cutoffs_g, 1, aij_g, 1, 2, catoms_g, 2, goff_g, gatoms_g, gcoeffs_g,
              0, 1.0e-6, nullptr, -4, 3, 0, wp_ref, nullptr) != 0 ||
          cp2k_hpc_becke_eval_general(
              natom_g, bo_lo_g, bo_hi_g, hmat_o, hinv_o, dh_o, org_o, perd_o,
              coords_g, cutoffs_g, 1, aij_g, 1, 2, catoms_g, 2, goff_g, gatoms_g,
              gcoeffs_g, 0, 1.0e-6, nullptr, -4, 3, wp_gen, cp_gen, 0, nullptr,
              bo_lo_g[2], bo_hi_g[2], gp_gen) != 0 ||
          cp2k_hpc_becke_force_general(
              natom_g, bo_lo_g, bo_hi_g, hmat_o, hinv_o, dh_o, org_o, perd_o,
              coords_g, cutoffs_g, 1, aij_g, 1, 2, catoms_g, 2, goff_g, gatoms_g,
              gcoeffs_g, 0, 1.0e-6, nullptr, -4, 3, 2, rho_ga.data(), rho_gb.data(),
              sw_g, f_gen.data()) != 0 ||
          cp2k_hpc_becke_atomic_charges_general(
              natom_g, bo_lo_g, bo_hi_g, hmat_o, hinv_o, dh_o, org_o, perd_o,
              coords_g, cutoffs_g, 1, aij_g, 1, 2, catoms_g, 2, goff_g, gatoms_g,
              gcoeffs_g, 0, 1.0e-6, nullptr, -4, 3, 2, dvol_g, rho_ga.data(),
              rho_gb.data(), q_gen.data()) != 0) {
        std::fprintf(stderr, "FAIL R2 ortho general API rc!=0\n");
        return 1;
      }
      for (size_t i = 0; i < ngrid_g; ++i) {
        max_gen_err = std::max(max_gen_err, std::abs(w0_gen[i] - w0_ref[i]));
        max_gen_err = std::max(max_gen_err, std::abs(w1_gen[i] - w1_ref[i]));
      }
      // Contract stored gradients against density and compare to force_general
      for (int g = 0; g < 2; ++g) {
        const double *gp = gp_gen[g];
        for (int a = 0; a < natom_g; ++a) {
          for (int d = 0; d < 3; ++d) {
            double sum = 0.0;
            for (size_t i = 0; i < ngrid_g; ++i) {
              const double reff = sw_g[2 * g + 0] * rho_ga[i] + sw_g[2 * g + 1] * rho_gb[i];
              sum += gp[i * (3 * natom_g) + 3 * a + d] * reff;
            }
            max_gen_err = std::max(max_gen_err, std::abs(sum - f_gen[g * 3 * natom_g + 3 * a + d]));
          }
        }
      }
      // Compare atomic charges from dense charge_ptrs against atomic_charges_general
      for (int c = 0; c < 2; ++c) {
        const double *cp = cp_gen[c];
        double qa = 0.0, qb = 0.0;
        for (size_t i = 0; i < ngrid_g; ++i) {
          qa += cp[i] * rho_ga[i] * dvol_g;
          qb += cp[i] * rho_gb[i] * dvol_g;
        }
        max_gen_err = std::max(max_gen_err, std::abs(qa - q_gen[c]));
        max_gen_err = std::max(max_gen_err, std::abs(qb - q_gen[2 + c]));
      }
      // Partial grad_iz slab [-2..1] + just_gradients (weight_ptrs == nullptr)
      const int32_t gz_lo = -2, gz_hi = 1;
      const size_t part_n = static_cast<size_t>(nx_g) * ny_g * (gz_hi - gz_lo + 1);
      std::vector<double> pgrad0(part_n * 3 * natom_g, -77.0), pgrad1(part_n * 3 * natom_g, -77.0);
      double *pgp[2] = {pgrad0.data(), pgrad1.data()};
      if (cp2k_hpc_becke_eval_general(
              natom_g, bo_lo_g, bo_hi_g, hmat_o, hinv_o, dh_o, org_o, perd_o,
              coords_g, cutoffs_g, 1, aij_g, 1, 2, catoms_g, 2, goff_g, gatoms_g,
              gcoeffs_g, 0, 1.0e-6, nullptr, -4, 3, nullptr, nullptr, 0, nullptr,
              gz_lo, gz_hi, pgp) != 0) {
        std::fprintf(stderr, "FAIL R2 partial slab just_gradients rc!=0\n");
        return 1;
      }
      const size_t plane_vals = static_cast<size_t>(nx_g) * ny_g * 3 * natom_g;
      const size_t z_off = static_cast<size_t>(gz_lo - bo_lo_g[2]) * plane_vals;
      for (size_t k = 0; k < part_n * 3 * natom_g; ++k) {
        max_gen_err = std::max(max_gen_err, std::abs(pgrad0[k] - grad0[z_off + k]));
        max_gen_err = std::max(max_gen_err, std::abs(pgrad1[k] - grad1[z_off + k]));
      }

      // (c) Skew triclinic cell (60-deg + tilt) weights, stored gradients & FD check
      const int32_t bo_tlo[3] = {-3, -3, -3};
      const int32_t bo_thi[3] = {2, 2, 2};
      const int32_t nt[3] = {6, 6, 6};
      const size_t ngrid_t = 216;
      // Columns: a1=(9,0,0), a2=(4.5, 7.794228634059948, 0), a3=(1.2, 0.8, 8.5)
      const double a1[3] = {9.0, 0.0, 0.0};
      const double a2[3] = {4.5, 4.5 * std::sqrt(3.0), 0.0};
      const double a3[3] = {1.2, 0.8, 8.5};
      const double hmat_t[9] = {a1[0], a1[1], a1[2], a2[0], a2[1], a2[2], a3[0], a3[1], a3[2]};
      const double dh_t[9] = {a1[0] / nt[0], a1[1] / nt[0], a1[2] / nt[0],
                              a2[0] / nt[1], a2[1] / nt[1], a2[2] / nt[1],
                              a3[0] / nt[2], a3[1] / nt[2], a3[2] / nt[2]};
      // Exact analytic upper-triangular 3x3 inverse of hmat_t (col-major):
      double hinv_t[9] = {0.0};
      {
        const double c00 = hmat_t[4] * hmat_t[8] - hmat_t[7] * hmat_t[5];
        const double c01 = -(hmat_t[3] * hmat_t[8] - hmat_t[6] * hmat_t[5]);
        const double c02 = hmat_t[3] * hmat_t[7] - hmat_t[6] * hmat_t[4];
        const double det = hmat_t[0] * c00 + hmat_t[1] * c01 + hmat_t[2] * c02;
        const double id = 1.0 / det;
        hinv_t[0] = c00 * id;
        hinv_t[1] = -(hmat_t[1] * hmat_t[8] - hmat_t[7] * hmat_t[2]) * id;
        hinv_t[2] = (hmat_t[1] * hmat_t[5] - hmat_t[4] * hmat_t[2]) * id;
        hinv_t[3] = c01 * id;
        hinv_t[4] = (hmat_t[0] * hmat_t[8] - hmat_t[6] * hmat_t[2]) * id;
        hinv_t[5] = -(hmat_t[0] * hmat_t[5] - hmat_t[3] * hmat_t[2]) * id;
        hinv_t[6] = c02 * id;
        hinv_t[7] = -(hmat_t[0] * hmat_t[7] - hmat_t[6] * hmat_t[1]) * id;
        hinv_t[8] = (hmat_t[0] * hmat_t[4] - hmat_t[3] * hmat_t[1]) * id;
      }
      const double org_t[3] = {
          0.5 * (a1[0] + a2[0] + a3[0]),
          0.5 * (a1[1] + a2[1] + a3[1]),
          0.5 * (a1[2] + a2[2] + a3[2])};
      // Fractional coords placed interior to test continuous triclinic minimum-image + FD:
      const double f_atoms[9] = {0.35, 0.42, 0.48, 0.62, 0.55, 0.44, 0.48, 0.31, 0.61};
      double coords_t[9]{};
      for (int a = 0; a < 3; ++a) {
        for (int r = 0; r < 3; ++r) {
          coords_t[3 * a + r] =
              f_atoms[3 * a + 0] * a1[r] +
              f_atoms[3 * a + 1] * a2[r] +
              f_atoms[3 * a + 2] * a3[r];
        }
      }
      // Large cutoffs so all pairs active cleanly (smooth interior FD) + Wigner-Seitz wrap check
      const double cutoffs_t[3] = {20.0, 20.0, 20.0};
      std::vector<double> rho_t(ngrid_t, 0.0);
      for (size_t i = 0; i < ngrid_t; ++i) {
        rho_t[i] = 0.07 + 0.02 * std::sin(0.23 * i);
      }
      std::vector<double> wt0(ngrid_t), wt1(ngrid_t), gt0(ngrid_t * 9), gt1(ngrid_t * 9),
          ft(18, 0.0);
      double *wtp_t[2] = {wt0.data(), wt1.data()};
      double *gtp_t[2] = {gt0.data(), gt1.data()};
      const double sw_t[4] = {1.0, 0.0, 1.0, 0.0};
      if (cp2k_hpc_becke_eval_general(
              3, bo_tlo, bo_thi, hmat_t, hinv_t, dh_t, org_t, perd_o, coords_t,
              cutoffs_t, 1, aij_g, 1, 2, catoms_g, 2, goff_g, gatoms_g, gcoeffs_g,
              0, 1.0e-6, nullptr, -3, 2, wtp_t, nullptr, 0, nullptr, -3, 2,
              gtp_t) != 0 ||
          cp2k_hpc_becke_force_general(
              3, bo_tlo, bo_thi, hmat_t, hinv_t, dh_t, org_t, perd_o, coords_t,
              cutoffs_t, 1, aij_g, 1, 2, catoms_g, 2, goff_g, gatoms_g, gcoeffs_g,
              0, 1.0e-6, nullptr, -3, 2, 1, rho_t.data(), nullptr, sw_t,
              ft.data()) != 0) {
        std::fprintf(stderr, "FAIL R2 triclinic eval/force rc!=0\n");
        return 1;
      }
      // Contraction parity on triclinic cell
      for (int g = 0; g < 2; ++g) {
        for (int a = 0; a < 3; ++a) {
          for (int d = 0; d < 3; ++d) {
            double s = 0.0;
            for (size_t i = 0; i < ngrid_t; ++i) {
              s += gtp_t[g][i * 9 + 3 * a + d] * rho_t[i];
            }
            max_gen_err = std::max(max_gen_err, std::abs(s - ft[g * 9 + 3 * a + d]));
          }
        }
      }
      // Finite-difference check on triclinic cell (away from cutoff jumps since cutoffs=20)
      double max_tri_fd_err = 0.0;
      const double h_fd = 1.0e-6;
      for (int a = 0; a < 3; ++a) {
        for (int d = 0; d < 3; ++d) {
          double Ip0 = 0.0, Im0 = 0.0;
          for (int sgn : {+1, -1}) {
            double c2[9];
            std::copy(coords_t, coords_t + 9, c2);
            c2[3 * a + d] += sgn * h_fd;
            std::vector<double> w_p0(ngrid_t), w_p1(ngrid_t);
            double *wpp[2] = {w_p0.data(), w_p1.data()};
            if (cp2k_hpc_becke_eval_general(
                    3, bo_tlo, bo_thi, hmat_t, hinv_t, dh_t, org_t, perd_o, c2,
                    cutoffs_t, 1, aij_g, 1, 2, catoms_g, 2, goff_g, gatoms_g,
                    gcoeffs_g, 0, 1.0e-6, nullptr, -3, 2, wpp, nullptr, 0,
                    nullptr, 0, -1, nullptr) != 0) {
              return 1;
            }
            double s = 0.0;
            for (size_t i = 0; i < ngrid_t; ++i) {
              s += w_p0[i] * rho_t[i];
            }
            if (sgn > 0) Ip0 = s; else Im0 = s;
          }
          max_tri_fd_err = std::max(max_tri_fd_err, std::abs(ft[3 * a + d] - (Ip0 - Im0) / (2.0 * h_fd)));
        }
      }
      if (!(max_gen_err <= 1.0e-13) || !(max_tri_fd_err <= 1.0e-7)) {
        std::fprintf(stderr, "FAIL R2 general/triclinic err=%.3e tri_fd=%.3e\n",
                     max_gen_err, max_tri_fd_err);
        return 1;
      }
    }

    // R3 Becke physics verification:
    //  1) Independent 3-atom Becke check (s=0.11 inactive vs s=0.13 active, h=1e-4,1e-5,1e-6,
    //     radial cutoff fixed-side vs crossing continuity, partition sums)
    //  2) Partition sums across active/inactive grid points
    //  3) CELL%perd XYZ/XY/NONE nonperiodic Z faces, translation, odd grids, triclinic XY/NONE FD
    double max_r3_err = 0.0;
    {
      // 1) Independent 3-atom Becke check from docs/development/cdft-neumann-plan.md
      const double dr_3[3] = {1.0, 1.0, 1.0};
      const double shift_3[3] = {0.0, 0.0, 0.0};
      const double cell_3[3] = {12.0, 12.0, 12.0};
      const double hmat_3[9] = {12.0, 0, 0, 0, 12.0, 0, 0, 0, 12.0};
      const double hinv_3[9] = {1.0 / 12.0, 0, 0, 0, 1.0 / 12.0, 0, 0, 0, 1.0 / 12.0};
      const double dh_3[9] = {1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0};
      const double org_phys_3[3] = {0.0, 0.0, 0.0};
      const int32_t bo_cen_3[3] = {-1, -1, -1};
      const int32_t bo_phys_3[3] = {5, 5, 5};
      const int32_t perd_3[3] = {1, 1, 1};
      const double cutoffs_3[3] = {3.0, 3.0, 0.1};
      const int32_t catoms_3[3] = {1, 2, 3};
      const int32_t goff_3[2] = {0, 1};
      const int32_t gatoms_3[1] = {1};
      const double gcoeffs_3[1] = {1.0};
      const double rho_unit[1] = {1.0};
      const double sw_unit[2] = {1.0, 0.0};
      const double hs[3] = {1.0e-4, 1.0e-5, 1.0e-6};

      for (double s : {0.11, 0.13, 0.05}) {
        const double coords_3[9] = {7.0, 5.0, 5.0, 5.0, 7.0, 5.0, 5.0 - s, 5.0 - s, 5.0};
        double w_c = -1.0, w_g = -1.0;
        double *wp_c[1] = {&w_c}, *wp_g[1] = {&w_g};
        double c_g[3] = {-1.0, -1.0, -1.0};
        double *cp_g[3] = {&c_g[0], &c_g[1], &c_g[2]};
        double grad_g[9] = {};
        double *gp_g[1] = {grad_g};
        double f_c[9] = {}, f_g[9] = {};

        if (call_becke_weight(
                3, bo_cen_3, bo_cen_3, dr_3, shift_3, cell_3, perd_3, coords_3,
                cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3, gcoeffs_3,
                0, 1.0e-6, nullptr, -1, -1, 0, wp_c, nullptr) != 0 ||
            call_becke_force(
                3, bo_cen_3, bo_cen_3, dr_3, shift_3, cell_3, perd_3, coords_3,
                cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3, gcoeffs_3,
                0, 1.0e-6, nullptr, -1, -1, 1, rho_unit, nullptr, sw_unit, f_c) != 0 ||
            cp2k_hpc_becke_eval_general(
                3, bo_phys_3, bo_phys_3, hmat_3, hinv_3, dh_3, org_phys_3, perd_3,
                coords_3, cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3,
                gcoeffs_3, 0, 1.0e-6, nullptr, 5, 5, wp_g, cp_g, 0, nullptr, 5, 5,
                gp_g) != 0 ||
            cp2k_hpc_becke_force_general(
                3, bo_phys_3, bo_phys_3, hmat_3, hinv_3, dh_3, org_phys_3, perd_3,
                coords_3, cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3,
                gcoeffs_3, 0, 1.0e-6, nullptr, 5, 5, 1, rho_unit, nullptr, sw_unit,
                f_g) != 0) {
          std::fprintf(stderr, "FAIL R3 3-atom rc!=0 s=%.2f\n", s);
          return 1;
        }
        max_r3_err = std::max(max_r3_err, std::abs(w_c - w_g));
        for (int k = 0; k < 9; ++k) {
          max_r3_err = std::max(max_r3_err, std::abs(f_c[k] - f_g[k]));
          max_r3_err = std::max(max_r3_err, std::abs(f_g[k] - grad_g[k]));
        }
        const double psum = c_g[0] + c_g[1] + c_g[2];
        if (s == 0.11) {
          // Inactive side of kWeightSumTol (sum_all ~ 4.87e-7 <= 1e-6): value & deriv must BOTH be 0.
          if (w_c != 0.0 || f_c[0] != 0.0 || psum != 0.0) {
            std::fprintf(stderr, "FAIL R3 s=0.11 expected zero support (w=%.3e f=%.3e p=%.3e)\n",
                         w_c, f_c[0], psum);
            return 1;
          }
        } else {
          // Active support: partition sum must equal 1.0
          max_r3_err = std::max(max_r3_err, std::abs(psum - 1.0));
          if (s == 0.13 && std::abs(f_c[0] - (-1.513914)) > 1.0e-4) {
            std::fprintf(stderr, "FAIL R3 s=0.13 expected ~-1.513914 got %.9f\n", f_c[0]);
            return 1;
          }
        }
        double max_h_err = 0.0;
        for (double h : hs) {
          double wp_x = 0.0, wm_x = 0.0, wp_gen = 0.0, wm_gen = 0.0;
          double *wpp[1] = {&wp_x}, *wpm[1] = {&wm_x};
          double *wpg_p[1] = {&wp_gen}, *wpg_m[1] = {&wm_gen};
          double cp[9], cm[9];
          std::copy(coords_3, coords_3 + 9, cp);
          std::copy(coords_3, coords_3 + 9, cm);
          cp[0] += h;
          cm[0] -= h;
          if (call_becke_weight(
                  3, bo_cen_3, bo_cen_3, dr_3, shift_3, cell_3, perd_3, cp,
                  cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3, gcoeffs_3,
                  0, 1.0e-6, nullptr, -1, -1, 0, wpp, nullptr) != 0 ||
              call_becke_weight(
                  3, bo_cen_3, bo_cen_3, dr_3, shift_3, cell_3, perd_3, cm,
                  cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3, gcoeffs_3,
                  0, 1.0e-6, nullptr, -1, -1, 0, wpm, nullptr) != 0 ||
              cp2k_hpc_becke_eval_general(
                  3, bo_phys_3, bo_phys_3, hmat_3, hinv_3, dh_3, org_phys_3, perd_3,
                  cp, cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3,
                  gcoeffs_3, 0, 1.0e-6, nullptr, 5, 5, wpg_p, nullptr, 0, nullptr,
                  0, -1, nullptr) != 0 ||
              cp2k_hpc_becke_eval_general(
                  3, bo_phys_3, bo_phys_3, hmat_3, hinv_3, dh_3, org_phys_3, perd_3,
                  cm, cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3,
                  gcoeffs_3, 0, 1.0e-6, nullptr, 5, 5, wpg_m, nullptr, 0, nullptr,
                  0, -1, nullptr) != 0) {
            return 1;
          }
          const double fd_cen = (wp_x - wm_x) / (2.0 * h);
          const double fd_gen = (wp_gen - wm_gen) / (2.0 * h);
          max_r3_err = std::max(max_r3_err, std::abs(fd_cen - fd_gen));
          const double err = std::abs(f_c[0] - fd_cen);
          max_h_err = std::max(max_h_err, err);
          if (h == 1.0e-4 && !(err <= 1.0e-7)) {
            std::fprintf(stderr, "FAIL R3 s=%.2f h=1e-4 FD err=%.3e\n", s, err);
            return 1;
          }
          if (h == 1.0e-5 && !(err <= 1.0e-6)) {
            std::fprintf(stderr, "FAIL R3 s=%.2f h=1e-5 FD err=%.3e\n", s, err);
            return 1;
          }
        }
        // Account for FP64 1-f3 subtractive cancellation at h=1e-6 near s=0.13 (<= 1e-5).
        if (!(max_h_err <= 1.0e-5)) {
          std::fprintf(stderr, "FAIL R3 s=%.2f FD max_h_err=%.3e\n", s, max_h_err);
          return 1;
        }
      }
      // Crossing check: radial cutoff at d_2 = cutoffs_3[2] = 0.1 (s = 0.1 / sqrt(2) ~ 0.07071):
      // Verify step discontinuity between s=0.068 (d_2<0.1, P2>0) and s=0.074 (d_2>0.1, P2=0),
      // while weight+force agree on active/inactive support crossing between s=0.11 and s=0.13.
      {
        const double c_in[9] = {7.0, 5.0, 5.0, 5.0, 7.0, 5.0, 5.0 - 0.068, 5.0 - 0.068, 5.0};
        const double c_out[9] = {7.0, 5.0, 5.0, 5.0, 7.0, 5.0, 5.0 - 0.074, 5.0 - 0.074, 5.0};
        double w_in = 0.0, w_out = 0.0;
        double *wpi[1] = {&w_in}, *wpo[1] = {&w_out};
        call_becke_weight(3, bo_cen_3, bo_cen_3, dr_3, shift_3, cell_3, perd_3, c_in,
                              cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3,
                              gcoeffs_3, 0, 1.0e-6, nullptr, -1, -1, 0, wpi, nullptr);
        call_becke_weight(3, bo_cen_3, bo_cen_3, dr_3, shift_3, cell_3, perd_3, c_out,
                              cutoffs_3, 0, nullptr, 0, 3, catoms_3, 1, goff_3, gatoms_3,
                              gcoeffs_3, 0, 1.0e-6, nullptr, -1, -1, 0, wpo, nullptr);
        if (!(w_in > 0.0 && w_out == 0.0)) {
          std::fprintf(stderr, "FAIL R3 cutoff crossing expectation w_in=%.3e w_out=%.3e\n",
                       w_in, w_out);
          return 1;
        }
      }

      // 2) Partition sum + 3) Nonperiodic Z faces, translation, odd grids (npts={11,13,15})
      {
        const int32_t np_o[3] = {11, 13, 15};
        const int32_t bo_olo[3] = {-5, -6, -7};
        const int32_t bo_ohi[3] = {5, 6, 7};
        const size_t ngrid_o = 11u * 13u * 15u;
        const double L_o[3] = {11.0, 13.0, 15.0};
        const double dr_o[3] = {1.0, 1.0, 1.0};
        const double shift_odd[3] = {-0.5 * dr_o[0], -0.5 * dr_o[1], -0.5 * dr_o[2]};
        const double org_odd[3] = {0.5 * L_o[0] + shift_odd[0],
                                   0.5 * L_o[1] + shift_odd[1],
                                   0.5 * L_o[2] + shift_odd[2]};
        const double hm_o[9] = {L_o[0], 0, 0, 0, L_o[1], 0, 0, 0, L_o[2]};
        const double hi_o[9] = {1.0 / L_o[0], 0, 0, 0, 1.0 / L_o[1], 0, 0, 0, 1.0 / L_o[2]};
        const double dhm_o[9] = {dr_o[0], 0, 0, 0, dr_o[1], 0, 0, 0, dr_o[2]};

        // Place atoms near opposite Z faces (z=0.6 & z=14.4 -> nonperiodic dist=13.8 vs XYZ=1.2)
        // plus one atom beyond Z=+15 face (z=16.2) to verify no wrap when perd[2]==0.
        const double c_zface[9] = {4.3, 6.2, 0.6, 4.3, 6.2, 14.4, 7.1, 6.2, 16.2};
        const double cut_z[3] = {6.0, 6.0, 6.0};
        const int32_t cat_z[3] = {1, 2, 3};
        const int32_t goff_z[2] = {0, 2};
        const int32_t gat_z[2] = {1, 2};
        const double gc_z[2] = {1.0, -1.0};
        const int32_t perd_xy[3] = {1, 1, 0};
        const int32_t perd_none[3] = {0, 0, 0};
        const int32_t perd_xyz[3] = {1, 1, 1};

        std::vector<double> w_cen(ngrid_o), w_gen(ngrid_o), w_xyz(ngrid_o),
            w_xy_ref(ngrid_o);
        std::vector<double> c0(ngrid_o), c1(ngrid_o), c2(ngrid_o);
        double *wpc[1] = {w_cen.data()}, *wpg[1] = {w_gen.data()}, *wpx[1] = {w_xyz.data()};
        double *cpg[3] = {c0.data(), c1.data(), c2.data()};
        std::vector<double> grad_z(ngrid_o * 9, 0.0), grad_xy_ref(ngrid_o * 9, 0.0),
            rho_o(ngrid_o), f_o(9, 0.0);
        double *gp_z[1] = {grad_z.data()};
        for (size_t i = 0; i < ngrid_o; ++i) {
          rho_o[i] = 0.04 + 0.01 * std::sin(0.19 * i);
        }
        const double sw_z[2] = {1.0, 0.0};

        for (int pidx = 0; pidx < 2; ++pidx) {
          const int32_t *pr = (pidx == 0) ? perd_xy : perd_none;
          if (call_becke_weight(
                  3, bo_olo, bo_ohi, dr_o, shift_odd, L_o, pr, c_zface, cut_z,
                  0, nullptr, 1, 3, cat_z, 1, goff_z, gat_z, gc_z, 0, 1.0e-6,
                  nullptr, -7, 7, 0, wpc, nullptr) != 0 ||
              cp2k_hpc_becke_eval_general(
                  3, bo_olo, bo_ohi, hm_o, hi_o, dhm_o, org_odd, pr, c_zface,
                  cut_z, 0, nullptr, 1, 3, cat_z, 1, goff_z, gat_z, gc_z, 0,
                  1.0e-6, nullptr, -7, 7, wpg, cpg, 0, nullptr, -7, 7,
                  gp_z) != 0 ||
              cp2k_hpc_becke_force_general(
                  3, bo_olo, bo_ohi, hm_o, hi_o, dhm_o, org_odd, pr, c_zface,
                  cut_z, 0, nullptr, 1, 3, cat_z, 1, goff_z, gat_z, gc_z, 0,
                  1.0e-6, nullptr, -7, 7, 1, rho_o.data(), nullptr, sw_z,
                  f_o.data()) != 0) {
            std::fprintf(stderr, "FAIL R3 odd/Zface rc!=0\n");
            return 1;
          }
          if (pidx == 0) {
            w_xy_ref = w_cen;
            grad_xy_ref = grad_z;
          }
          // Odd-grid centered vs general parity + partition sums across every point
          for (size_t i = 0; i < ngrid_o; ++i) {
            max_r3_err = std::max(max_r3_err, std::abs(w_cen[i] - w_gen[i]));
            const double ps = c0[i] + c1[i] + c2[i];
            if (ps != 0.0) {
              max_r3_err = std::max(max_r3_err, std::abs(ps - 1.0));
            }
          }
          // Gradient contraction == force_general
          for (int k = 0; k < 9; ++k) {
            double acc = 0.0;
            for (size_t i = 0; i < ngrid_o; ++i) {
              acc += grad_z[i * 9 + k] * rho_o[i];
            }
            max_r3_err = std::max(max_r3_err, std::abs(acc - f_o[k]));
          }
        }

        // Verify perd_xy vs perd_xyz differs at z faces (z=16.2 & z=0.6/14.4 wrap only in XYZ)
        call_becke_weight(3, bo_olo, bo_ohi, dr_o, shift_odd, L_o, perd_xyz, c_zface,
                              cut_z, 0, nullptr, 1, 3, cat_z, 1, goff_z, gat_z, gc_z, 0,
                              1.0e-6, nullptr, -7, 7, 0, wpx, nullptr);
        double max_xyz_xy_diff = 0.0;
        for (size_t i = 0; i < ngrid_o; ++i) {
          max_xyz_xy_diff = std::max(max_xyz_xy_diff, std::abs(w_xyz[i] - w_xy_ref[i]));
        }
        if (!(max_xyz_xy_diff > 0.1)) {
          std::fprintf(stderr, "FAIL R3 expected XYZ and XY to differ across Z face\n");
          return 1;
        }

        // Periodic X/Y translation invariance on full cell & rigid Z translation invariance for XY
        double c_tr_xy[9], c_tr_z[9];
        for (int a = 0; a < 3; ++a) {
          c_tr_xy[3 * a + 0] = c_zface[3 * a + 0] + 7.0 * dr_o[0]; // integer periodic step
          c_tr_xy[3 * a + 1] = c_zface[3 * a + 1] + 5.0 * dr_o[1];
          c_tr_xy[3 * a + 2] = c_zface[3 * a + 2];
          c_tr_z[3 * a + 0] = c_zface[3 * a + 0];
          c_tr_z[3 * a + 1] = c_zface[3 * a + 1];
          c_tr_z[3 * a + 2] = c_zface[3 * a + 2] + 3.25; // rigid shift along nonperiodic Z
        }
        double q_orig[3] = {}, q_txy[3] = {}, q_tz[3] = {};
        std::vector<double> rho_unit_o(ngrid_o, 1.0), w_tz(ngrid_o), grad_tz(ngrid_o * 9);
        const double org_tz[3] = {org_odd[0], org_odd[1], org_odd[2] + 3.25};
        double *wp_tz[1] = {w_tz.data()}, *gp_tz[1] = {grad_tz.data()};
        if (cp2k_hpc_becke_atomic_charges_general(
                3, bo_olo, bo_ohi, hm_o, hi_o, dhm_o, org_odd, perd_xy, c_zface,
                cut_z, 0, nullptr, 1, 3, cat_z, 1, goff_z, gat_z, gc_z, 0, 1.0e-6,
                nullptr, -7, 7, 1, 1.0, rho_unit_o.data(), nullptr, q_orig) != 0 ||
            cp2k_hpc_becke_atomic_charges_general(
                3, bo_olo, bo_ohi, hm_o, hi_o, dhm_o, org_odd, perd_xy, c_tr_xy,
                cut_z, 0, nullptr, 1, 3, cat_z, 1, goff_z, gat_z, gc_z, 0, 1.0e-6,
                nullptr, -7, 7, 1, 1.0, rho_unit_o.data(), nullptr, q_txy) != 0 ||
            cp2k_hpc_becke_eval_general(
                3, bo_olo, bo_ohi, hm_o, hi_o, dhm_o, org_tz, perd_xy, c_tr_z,
                cut_z, 0, nullptr, 1, 3, cat_z, 1, goff_z, gat_z, gc_z, 0, 1.0e-6,
                nullptr, -7, 7, wp_tz, nullptr, 0, nullptr, -7, 7, gp_tz) != 0 ||
            cp2k_hpc_becke_atomic_charges_general(
                3, bo_olo, bo_ohi, hm_o, hi_o, dhm_o, org_tz, perd_xy, c_tr_z,
                cut_z, 0, nullptr, 1, 3, cat_z, 1, goff_z, gat_z, gc_z, 0, 1.0e-6,
                nullptr, -7, 7, 1, 1.0, rho_unit_o.data(), nullptr, q_tz) != 0) {
          return 1;
        }
        for (int m = 0; m < 3; ++m) {
          max_r3_err = std::max(max_r3_err, std::abs(q_orig[m] - q_txy[m]));
          max_r3_err = std::max(max_r3_err, std::abs(q_orig[m] - q_tz[m]));
        }
        for (size_t i = 0; i < ngrid_o; ++i) {
          max_r3_err = std::max(max_r3_err, std::abs(w_xy_ref[i] - w_tz[i]));
        }
        for (size_t k = 0; k < ngrid_o * 9; ++k) {
          max_r3_err = std::max(max_r3_err, std::abs(grad_xy_ref[k] - grad_tz[k]));
        }
        (void)np_o;
      }

      // 4) Skew triclinic XY (perd={1,1,0}) and NONE (perd={0,0,0}) FD verification
      {
        const int32_t bo_slo[3] = {-3, -3, -3}, bo_shi[3] = {2, 2, 2};
        const size_t ngrid_s = 216;
        const double a1[3] = {9.0, 0.0, 0.0};
        const double a2[3] = {4.5, 4.5 * std::sqrt(3.0), 0.0};
        const double a3[3] = {1.2, 0.8, 12.0};
        const double hm_s[9] = {a1[0], a1[1], a1[2], a2[0], a2[1], a2[2], a3[0], a3[1], a3[2]};
        const double dh_s[9] = {a1[0] / 6.0, a1[1] / 6.0, a1[2] / 6.0,
                                a2[0] / 6.0, a2[1] / 6.0, a2[2] / 6.0,
                                a3[0] / 6.0, a3[1] / 6.0, a3[2] / 6.0};
        double hi_s[9] = {};
        const double c00 = hm_s[4] * hm_s[8] - hm_s[7] * hm_s[5];
        const double c01 = -(hm_s[3] * hm_s[8] - hm_s[6] * hm_s[5]);
        const double c02 = hm_s[3] * hm_s[7] - hm_s[6] * hm_s[4];
        const double det = hm_s[0] * c00 + hm_s[1] * c01 + hm_s[2] * c02;
        const double id = 1.0 / det;
        hi_s[0] = c00 * id;
        hi_s[1] = -(hm_s[1] * hm_s[8] - hm_s[7] * hm_s[2]) * id;
        hi_s[2] = (hm_s[1] * hm_s[5] - hm_s[4] * hm_s[2]) * id;
        hi_s[3] = c01 * id;
        hi_s[4] = (hm_s[0] * hm_s[8] - hm_s[6] * hm_s[2]) * id;
        hi_s[5] = -(hm_s[0] * hm_s[5] - hm_s[3] * hm_s[2]) * id;
        hi_s[6] = c02 * id;
        hi_s[7] = -(hm_s[0] * hm_s[7] - hm_s[6] * hm_s[1]) * id;
        hi_s[8] = (hm_s[0] * hm_s[4] - hm_s[3] * hm_s[1]) * id;
        const double org_s[3] = {0.5 * (a1[0] + a2[0] + a3[0]),
                                 0.5 * (a1[1] + a2[1] + a3[1]),
                                 0.5 * (a1[2] + a2[2] + a3[2])};
        // Non-periodic Z faces (1.2 vs 10.6) avoiding exact periodic Voronoi seam at dx=-4.5.
        const double cs[6] = {2.13, 2.5, 1.2, 5.4, 3.8, 10.6};
        const double cuts[2] = {25.0, 25.0};
        const int32_t cats[2] = {1, 2}, goff_s[2] = {0, 2}, gat_s[2] = {1, 2};
        const double gc_s[2] = {1.0, -1.0}, sw_s[2] = {1.0, 0.0};
        std::vector<double> rhos(ngrid_s);
        for (size_t i = 0; i < ngrid_s; ++i) {
          rhos[i] = 0.08 + 0.015 * std::cos(0.21 * i);
        }
        const int32_t pr_xy[3] = {1, 1, 0}, pr_none[3] = {0, 0, 0};
        for (const int32_t *pr : {pr_xy, pr_none}) {
          double fs[6] = {};
          if (cp2k_hpc_becke_force_general(
                  2, bo_slo, bo_shi, hm_s, hi_s, dh_s, org_s, pr, cs, cuts, 0,
                  nullptr, 0, 2, cats, 1, goff_s, gat_s, gc_s, 0, 1.0e-6,
                  nullptr, -3, 2, 1, rhos.data(), nullptr, sw_s, fs) != 0) {
            return 1;
          }
          const double h = 1.0e-6;
          for (int a = 0; a < 2; ++a) {
            for (int d = 0; d < 3; ++d) {
              double Ip = 0.0, Im = 0.0;
              for (int sgn : {+1, -1}) {
                double c2[6];
                std::copy(cs, cs + 6, c2);
                c2[3 * a + d] += sgn * h;
                std::vector<double> w(ngrid_s);
                double *wp[1] = {w.data()};
                if (cp2k_hpc_becke_eval_general(
                        2, bo_slo, bo_shi, hm_s, hi_s, dh_s, org_s, pr, c2, cuts,
                        0, nullptr, 0, 2, cats, 1, goff_s, gat_s, gc_s, 0, 1.0e-6,
                        nullptr, -3, 2, wp, nullptr, 0, nullptr, 0, -1, nullptr) != 0) {
                  return 1;
                }
                double s = 0.0;
                for (size_t i = 0; i < ngrid_s; ++i) s += w[i] * rhos[i];
                if (sgn > 0) Ip = s; else Im = s;
              }
              max_r3_err = std::max(max_r3_err, std::abs(fs[3 * a + d] - (Ip - Im) / (2.0 * h)));
            }
          }
        }
      }

      if (!(max_r3_err <= 1.0e-8)) {
        std::fprintf(stderr, "FAIL R3 physics max_r3_err=%.3e\n", max_r3_err);
        return 1;
      }
    }
    std::printf(
        "PASS test_becke_kernels (perd XYZ/XY/NONE, adjust/skip/cavity/empty/FD=%.3e/"
        "streamQ=%.3e/pyth=%.3e/gen=%.3e/R3=%.3e)\n",
        max_fd_err, max_q_err, max_pyth_err, max_gen_err, max_r3_err);
  }
  return 0;
}
