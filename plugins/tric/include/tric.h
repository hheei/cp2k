/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/* Reference-source notices: ../THIRD_PARTY.md. */

#ifndef TRIC_H
#define TRIC_H

#ifdef __cplusplus
extern "C" {
#endif

enum {
  TRIC_OK = 0,
  TRIC_ERR_INVALID_INPUT = 1,
  TRIC_ERR_ALLOC = 2,
  TRIC_ERR_NUMERICAL = 3,
  TRIC_ERR_UNREALIZABLE = 4,
  TRIC_ERR_STATE = 5
};

enum {
  TRIC_HESSIAN_DEFAULT = 0,
  TRIC_HESSIAN_LBFGS = 1,
  TRIC_HESSIAN_DENSE = 2
};

enum { TRIC_COORD_AUTO = 0, TRIC_COORD_BLOCK = 1, TRIC_COORD_GLOBAL = 2 };

typedef struct tric_handle tric_handle;

typedef struct {
  int natoms, nstrain, hessian_mode, coordinate_mode, lbfgs_history,
      npair_cutoffs;
  double trust_initial, trust_min, trust_max, max_displacement;
  double bond_scale, energy_tolerance, cell_stiffness;
  const int *pair_elements;
  const double *pair_cutoffs;
} tric_options;

typedef struct {
  int accepted;
  double max_dr, rms_dr;
} tric_result;

/*
 * Coordinates and gradients are (3, natoms), with each atom's components
 * contiguous. Coordinates, lattice vectors, cutoffs, and displacements are
 * in bohr. Energy is in Hartree and the gradient is dE/dx in Hartree/bohr.
 * hmat and each of the nstrain symmetric (3, 3) strain tensors are
 * column-major.
 *
 * pbc has three flags. Both optional fixed masks have (3, natoms) entries,
 * with 1 meaning fixed. cluster_ids has natoms entries, with 0 meaning
 * ungrouped. A null mask or group array selects the all-zero default.
 * Optional strain data may be null when nstrain is zero.
 *
 * A handle owns its retained inputs. Observe trial 0 to register the initial
 * point, then call propose and observe once for each returned positive ID
 * using the actual evaluated coordinates. strain_gradient has nstrain
 * energy derivatives in Hartree. The caller owns the buffers and must
 * serialize calls on each handle.
 */
int tric_create(const tric_options *options, const int *atomic_numbers,
                const double *xyz, const double *hmat, const int *pbc,
                const int *cluster_ids, const int *fixed_cartesian,
                const int *fixed_fractional, const double *strain_basis,
                tric_handle **handle);
int tric_propose(tric_handle *handle, double *xyz, double *hmat, int *trial_id);
int tric_observe(tric_handle *handle, int trial_id, double energy,
                 const double *xyz, const double *hmat, const double *gradient,
                 const double *strain_gradient, tric_result *result);
void tric_destroy(tric_handle *handle);

#ifdef __cplusplus
}
#endif

#endif /* TRIC_H */
