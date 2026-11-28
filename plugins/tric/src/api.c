/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/* Reference-source notices: ../THIRD_PARTY.md. */

#include "internal.h"

#include <stdlib.h>
#include <string.h>

typedef enum {
  TRIC_ATOM_FREE = 0,
  TRIC_ATOM_FIXED_ALL = 1,
  TRIC_ATOM_FIXED_CART = 2,
  TRIC_ATOM_FIXED_FRAC = 3
} tric_atom_constraint_kind;

struct tric_handle {
  /* Retained configuration */
  int natoms;
  int nstrain;
  int hessian_mode_req; /* 0=auto, 1=lbfgs, 2=dense */
  int coordinate_mode;  /* 0=auto, 1=block, 2=global */
  int lbfgs_history;
  int npair_cutoffs;
  double trust_initial;
  double trust_min;
  double trust_max;
  double max_displacement;
  double bond_scale;
  double energy_tolerance;
  double cell_stiffness;
  int *pair_elements;
  double *pair_cutoffs;
  int *atomic_numbers;
  int *cluster_ids;
  int pbc[3];

  /* Per-atom constraints */
  tric_atom_constraint_kind *atom_con_kind;
  int *free_cart_mask; /* 3*natoms: 1=free, 0=fixed */
  int *free_frac_mask; /* 3*natoms: 1=free, 0=fixed */

  /* Strain subspace basis (nstrain x 9, col-major 3x3 symmetric tensors) */
  double *strain_basis;

  /* Active numerical engine */
  tric_transform tf;
  tric_backend be;

  /* Accepted state */
  bool has_initial_obs;
  double *accepted_x;
  double accepted_hmat[9];
  tric_cell_ctx accepted_cell;
  double accepted_e;
  double *accepted_raw_grad;
  double *accepted_raw_strain_grad;
  int reject_count;

  /* Pending trial state */
  bool has_pending_trial;
  int next_trial_id;
  int pending_trial_id;
  double *pending_target_x;
  double pending_target_hmat[9];
};

static bool all_finite(int n, const double *v) {
  for (int i = 0; i < n; ++i) {
    if (!isfinite(v[i]))
      return false;
  }
  return true;
}

static void strain_matrix_from_eta(int nstrain, const double *strain_basis,
                                   const double *eta, double eps[9]) {
  memset(eps, 0, 9 * sizeof(double));
  for (int k = 0; k < nstrain; ++k) {
    const double *ek = &strain_basis[9 * k];
    double c = eta[k];
    for (int i = 0; i < 9; ++i) {
      eps[i] += c * ek[i];
    }
  }
}

/* Project Cartesian gradient g -> P^T g for virtual work conjugacy */
static void project_gradient(const tric_handle *h, const double hmat[9],
                             const double hinv[9], const double *g_in,
                             double *g_out) {
  for (int i = 0; i < h->natoms; ++i) {
    const double *gi = &g_in[3 * i];
    double *go = &g_out[3 * i];
    switch (h->atom_con_kind[i]) {
    case TRIC_ATOM_FREE:
      go[0] = gi[0];
      go[1] = gi[1];
      go[2] = gi[2];
      break;
    case TRIC_ATOM_FIXED_ALL:
      go[0] = 0.0;
      go[1] = 0.0;
      go[2] = 0.0;
      break;
    case TRIC_ATOM_FIXED_CART:
      go[0] = h->free_cart_mask[3 * i + 0] ? gi[0] : 0.0;
      go[1] = h->free_cart_mask[3 * i + 1] ? gi[1] : 0.0;
      go[2] = h->free_cart_mask[3 * i + 2] ? gi[2] : 0.0;
      break;
    case TRIC_ATOM_FIXED_FRAC: {
      /* P^T g = H^{-T} diag(s_free) H^T g */
      double gen[3];
      tric_mat3_t_mul_vec(hmat, gi, gen);
      for (int d = 0; d < 3; ++d) {
        if (!h->free_frac_mask[3 * i + d])
          gen[d] = 0.0;
      }
      tric_mat3_t_mul_vec(hinv, gen, go);
      break;
    }
    }
  }
}

/* Apply atom displacement constraints to target_x given base_x, current cell,
 * and optional affine exp_eps */
static void
constrain_target_positions(const tric_handle *h, const double *base_x,
                           const double *dx_internal, const double exp_eps[9],
                           const double target_hmat[9],
                           const double target_hinv[9], double *target_out) {
  bool has_strain = (h->nstrain > 0 && exp_eps != NULL);
  for (int i = 0; i < h->natoms; ++i) {
    const double *bi = &base_x[3 * i];
    const double *di = &dx_internal[3 * i];
    double *to = &target_out[3 * i];
    double aff[3];
    if (has_strain) {
      tric_mat3_mul_vec(exp_eps, bi, aff);
    } else {
      aff[0] = bi[0];
      aff[1] = bi[1];
      aff[2] = bi[2];
    }

    switch (h->atom_con_kind[i]) {
    case TRIC_ATOM_FREE:
      to[0] = aff[0] + di[0];
      to[1] = aff[1] + di[1];
      to[2] = aff[2] + di[2];
      break;
    case TRIC_ATOM_FIXED_ALL: {
      /* If fixed via fractional, moves affinely with cell; if fixed via
       * Cartesian, stays fixed in Cartesian */
      bool cart_fixed_any =
          !(h->free_cart_mask[3 * i + 0] && h->free_cart_mask[3 * i + 1] &&
            h->free_cart_mask[3 * i + 2]);
      if (cart_fixed_any) {
        to[0] = bi[0];
        to[1] = bi[1];
        to[2] = bi[2];
      } else {
        to[0] = aff[0];
        to[1] = aff[1];
        to[2] = aff[2];
      }
      break;
    }
    case TRIC_ATOM_FIXED_CART:
      for (int a = 0; a < 3; ++a) {
        to[a] = h->free_cart_mask[3 * i + a] ? (aff[a] + di[a]) : bi[a];
      }
      break;
    case TRIC_ATOM_FIXED_FRAC: {
      double ds[3], dproj[3];
      tric_mat3_mul_vec(target_hinv, di, ds);
      for (int d = 0; d < 3; ++d) {
        if (!h->free_frac_mask[3 * i + d])
          ds[d] = 0.0;
      }
      tric_mat3_mul_vec(target_hmat, ds, dproj);
      to[0] = aff[0] + dproj[0];
      to[1] = aff[1] + dproj[1];
      to[2] = aff[2] + dproj[2];
      break;
    }
    }
  }
}

/* Per-atom Cartesian RMSD (bohr) and max atomic Euclidean displacement (bohr)
 */
static void compute_atom_disp_metrics(const tric_cell_ctx *cell, int natoms,
                                      const double *target_x,
                                      const double *base_x, double *rms_out,
                                      double *max_atom_out) {
  double sum2 = 0.0;
  double max_d = 0.0;
  for (int i = 0; i < natoms; ++i) {
    double diff[3] = {target_x[3 * i + 0] - base_x[3 * i + 0],
                      target_x[3 * i + 1] - base_x[3 * i + 1],
                      target_x[3 * i + 2] - base_x[3 * i + 2]};
    double mic[3];
    tric_mic_vec(cell, diff, mic);
    double d2 = tric_vec3_dot(mic, mic);
    sum2 += d2;
    double d = sqrt(d2);
    if (d > max_d)
      max_d = d;
  }
  *rms_out = sqrt(sum2 / (double)natoms);
  *max_atom_out = max_d;
}

static int init_backend_for_transform(const tric_handle *h,
                                      const tric_transform *tf,
                                      const double *x_ref, const double hmat[9],
                                      double trust_val, tric_backend *be_out) {
  int q_atom = tf->frame.q_size;
  int q_total = q_atom + h->nstrain;
  int hmode = h->hessian_mode_req;
  if (hmode == TRIC_HESSIAN_DEFAULT) {
    hmode = h->nstrain == 0 && q_total >= TRIC_LBFGS_AUTO_Q_SIZE
                ? TRIC_HESSIAN_LBFGS
                : TRIC_HESSIAN_DENSE;
  }

  double *init_diag = (double *)malloc((size_t)q_total * sizeof(double));
  if (!init_diag)
    return TRIC_ERR_ALLOC;

  double *init_dense = NULL;
  int status = TRIC_OK;
  if (h->nstrain > 0) {
    double cell_diag = fmax(1.0, h->cell_stiffness * fabs(tric_mat3_det(hmat)));
    for (int k = 0; k < q_atom; ++k)
      init_diag[k] = 1.0;
    for (int k = q_atom; k < q_total; ++k)
      init_diag[k] = cell_diag;
  } else {
    status = tric_transform_guess_hessian_diag(tf, x_ref, init_diag);
    if (status == TRIC_OK && hmode == TRIC_HESSIAN_DENSE) {
      init_dense =
          malloc((size_t)q_atom * (size_t)q_atom * sizeof(*init_dense));
      status = init_dense
                   ? tric_transform_guess_hessian_dense(tf, x_ref, init_dense)
                   : TRIC_ERR_ALLOC;
    }
  }

  if (status == TRIC_OK) {
    status = tric_backend_init(be_out, q_total, hmode, h->lbfgs_history,
                               trust_val, h->trust_min, h->trust_max,
                               h->energy_tolerance, init_dense, init_diag);
  }
  free(init_diag);
  free(init_dense);
  return status;
}

static int compute_joint_gradient(const tric_handle *h, tric_transform *tf,
                                  const double *x, const double hmat[9],
                                  const double hinv[9], const double *raw_grad,
                                  const double *raw_strain_grad,
                                  double *g_joint) {
  int nc = 3 * h->natoms;
  double *g_proj = (double *)malloc((size_t)nc * sizeof(double));
  if (!g_proj)
    return TRIC_ERR_ALLOC;
  project_gradient(h, hmat, hinv, raw_grad, g_proj);
  int status = tric_transform_grad(tf, x, g_proj, g_joint);
  free(g_proj);
  if (status != TRIC_OK)
    return status;
  for (int k = 0; k < h->nstrain; ++k) {
    g_joint[tf->frame.q_size + k] = raw_strain_grad[k];
  }
  return TRIC_OK;
}

typedef struct {
  tric_handle *h;
  double *work_x;
  double *work_dx;
} propose_ctx;

static int realize_trial(tric_handle *h, const double *dq_joint,
                         bool linear_only, double *work_x, double *work_dx,
                         double target_hmat_out[9], bool *bork_out) {
  int n = h->natoms;
  int q_atom = h->tf.frame.q_size;
  const double *dq_atom = dq_joint;
  const double *d_eta = dq_joint + q_atom;

  /* 1. Realize or linearly estimate internal atomic displacement */
  bool bork = false;
  int status;
  if (!linear_only) {
    status = tric_transform_attempt_realize(&h->tf, h->accepted_x, dq_atom,
                                            work_x, &bork);
    if (status != TRIC_OK)
      return status;
  }
  if (linear_only) {
    status = tric_transform_cart_step(&h->tf, h->accepted_x, dq_atom, work_dx);
    if (status != TRIC_OK)
      return status;
  } else {
    /* Internal displacement wrapped in base cell via MIC */
    for (int i = 0; i < n; ++i) {
      double raw[3] = {work_x[3 * i + 0] - h->accepted_x[3 * i + 0],
                       work_x[3 * i + 1] - h->accepted_x[3 * i + 1],
                       work_x[3 * i + 2] - h->accepted_x[3 * i + 2]};
      tric_mic_vec(&h->accepted_cell, raw, &work_dx[3 * i]);
    }
  }

  /* 2. Compute cell exponential map if variable cell */
  double exp_eps[9];
  double target_hmat[9];
  double target_hinv[9];
  if (h->nstrain > 0) {
    double eps[9];
    strain_matrix_from_eta(h->nstrain, h->strain_basis, d_eta, eps);
    status = tric_mat3_sym_expm(eps, exp_eps);
    if (status != TRIC_OK) {
      if (bork_out)
        *bork_out = true;
      return TRIC_ERR_NUMERICAL;
    }
    tric_mat3_mul(exp_eps, h->accepted_hmat, target_hmat);
    if (tric_mat3_inv(target_hmat, target_hinv) != TRIC_OK) {
      if (bork_out)
        *bork_out = true;
      return TRIC_ERR_NUMERICAL;
    }
  } else {
    memcpy(target_hmat, h->accepted_hmat, 9 * sizeof(double));
    memcpy(target_hinv, h->accepted_cell.hinv, 9 * sizeof(double));
  }

  /* 3. Combine affine cell motion + constrained internal atomic displacement */
  constrain_target_positions(h, h->accepted_x, work_dx,
                             (h->nstrain > 0) ? exp_eps : NULL, target_hmat,
                             target_hinv, work_x);

  if (target_hmat_out) {
    memcpy(target_hmat_out, target_hmat, 9 * sizeof(double));
  }
  if (bork_out) {
    *bork_out = bork;
  }

  return TRIC_OK;
}

static int fixed_cell_metric(propose_ctx *ctx, const double *dq,
                             bool linear_only, double *rms_out,
                             bool *bork_out) {
  tric_handle *h = ctx->h;
  int status = realize_trial(h, dq, linear_only, ctx->work_x, ctx->work_dx,
                             NULL, bork_out);
  if (status != TRIC_OK)
    return status;

  double rms = 0.0, max_atom = 0.0;
  compute_atom_disp_metrics(&h->accepted_cell, h->natoms, ctx->work_x,
                            h->accepted_x, &rms, &max_atom);
  if (h->max_displacement > 0.0 && max_atom > h->max_displacement) {
    double trust = fmax(h->be.trust, h->be.trust_min);
    rms = fmax(rms, trust * (max_atom / h->max_displacement));
  }
  *rms_out = rms;
  return TRIC_OK;
}

static int metric_callback(void *vctx, const double *dq, double *rms_out,
                           bool *bork_out) {
  return fixed_cell_metric(vctx, dq, false, rms_out, bork_out);
}

static int linear_metric_callback(void *vctx, const double *dq,
                                  double *rms_out) {
  bool bork = false;
  return fixed_cell_metric(vctx, dq, true, rms_out, &bork);
}

static int prepare_accepted_backend(const tric_handle *h, tric_transform *tf,
                                    double trust, tric_backend *backend) {
  int status = init_backend_for_transform(h, tf, h->accepted_x,
                                          h->accepted_hmat, trust, backend);
  if (status != TRIC_OK)
    return status;
  int q_total = tf->frame.q_size + h->nstrain;
  double *gradient = malloc((size_t)q_total * sizeof(*gradient));
  if (!gradient) {
    tric_backend_free(backend);
    return TRIC_ERR_ALLOC;
  }
  status = compute_joint_gradient(h, tf, h->accepted_x, h->accepted_hmat,
                                  h->accepted_cell.hinv, h->accepted_raw_grad,
                                  h->accepted_raw_strain_grad, gradient);
  if (status == TRIC_OK) {
    status = tric_backend_observe_initial(backend, h->accepted_e, gradient);
  }
  free(gradient);
  if (status != TRIC_OK)
    tric_backend_free(backend);
  return status;
}

/* Rebuild the topology, coordinate frame and optimizer after an unrealizable
 * step. */
static int rebuild_frame_from_accepted(tric_handle *h, double trust_val) {
  tric_transform new_tf;
  int status = tric_transform_init(
      &new_tf, h->natoms, h->atomic_numbers, h->accepted_x, h->accepted_hmat,
      h->pbc, h->cluster_ids, h->bond_scale, h->npair_cutoffs, h->pair_elements,
      h->pair_cutoffs, h->coordinate_mode);
  if (status != TRIC_OK)
    return status;

  bool full_rank = false;
  status = tric_transform_has_full_rank(&new_tf, h->accepted_x, &full_rank);
  if (status != TRIC_OK || !full_rank) {
    tric_transform_free(&new_tf);
    return (status != TRIC_OK) ? status : TRIC_ERR_NUMERICAL;
  }

  tric_backend new_be;
  status = prepare_accepted_backend(h, &new_tf, trust_val, &new_be);
  if (status != TRIC_OK) {
    tric_transform_free(&new_tf);
    return status;
  }

  tric_transform_free(&h->tf);
  tric_backend_free(&h->be);
  h->tf = new_tf;
  h->be = new_be;
  return TRIC_OK;
}

static int reset_frame_after_acceptance(tric_handle *h) {
  /* The joint optimizer retains its DLC basis across cell steps. */
  if (h->nstrain > 0)
    return TRIC_OK;
  bool needs_reset = false;
  int status = tric_transform_needs_reset(&h->tf, h->accepted_x, &needs_reset);
  if (status != TRIC_OK)
    return status;
  if (!needs_reset)
    return TRIC_OK;

  /* Borrow the topology and scratch. Only the replacement frame is owned here.
   */
  tric_transform next = h->tf;
  status = tric_transform_prepare_frame(&h->tf, h->accepted_x, &next.frame);
  if (status != TRIC_OK)
    return status;
  tric_backend backend;
  status = prepare_accepted_backend(h, &next, h->be.trust, &backend);
  if (status != TRIC_OK) {
    tric_frame_free(&next.frame);
    return status;
  }

  tric_frame_free(&h->tf.frame);
  tric_backend_free(&h->be);
  h->tf.frame = next.frame;
  h->be = backend;
  return TRIC_OK;
}

/* =========================================================================
 * Public C API
 * ========================================================================= */

int tric_create(const tric_options *options, const int *atomic_numbers,
                const double *xyz, const double *hmat, const int *pbc,
                const int *cluster_ids, const int *fixed_cartesian,
                const int *fixed_fractional, const double *strain_basis,
                tric_handle **handle) {
  if (handle)
    *handle = NULL;
  if (!options || !atomic_numbers || !xyz || !pbc || !handle) {
    return TRIC_ERR_INVALID_INPUT;
  }
  if (options->natoms <= 0 || options->nstrain < 0 || options->nstrain > 6 ||
      options->lbfgs_history < 0 || options->npair_cutoffs < 0) {
    return TRIC_ERR_INVALID_INPUT;
  }
  if (options->hessian_mode < 0 || options->hessian_mode > 2 ||
      options->coordinate_mode < 0 || options->coordinate_mode > 2) {
    return TRIC_ERR_INVALID_INPUT;
  }
  if (options->npair_cutoffs > 0 &&
      (!options->pair_elements || !options->pair_cutoffs)) {
    return TRIC_ERR_INVALID_INPUT;
  }
  if (options->nstrain > 0 && (!strain_basis || !hmat)) {
    return TRIC_ERR_INVALID_INPUT;
  }

  /* Validate scalar options */
  double scalars[7] = {options->trust_initial, options->trust_min,
                       options->trust_max,     options->max_displacement,
                       options->bond_scale,    options->energy_tolerance,
                       options->cell_stiffness};
  for (int i = 0; i < 7; ++i) {
    if (!isfinite(scalars[i]) || scalars[i] < 0.0) {
      return TRIC_ERR_INVALID_INPUT;
    }
  }

  int natoms = options->natoms;
  int nstrain = options->nstrain;
  bool any_pbc = (pbc[0] != 0 || pbc[1] != 0 || pbc[2] != 0);
  if ((any_pbc || fixed_fractional != NULL) && !hmat) {
    return TRIC_ERR_INVALID_INPUT;
  }

  for (int i = 0; i < natoms; ++i) {
    if (atomic_numbers[i] <= 0 || atomic_numbers[i] > 118) {
      return TRIC_ERR_INVALID_INPUT;
    }
    if (cluster_ids && cluster_ids[i] < 0) {
      return TRIC_ERR_INVALID_INPUT;
    }
  }
  if (!all_finite(3 * natoms, xyz)) {
    return TRIC_ERR_INVALID_INPUT;
  }

  double local_hmat[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  if (hmat) {
    if (!all_finite(9, hmat))
      return TRIC_ERR_INVALID_INPUT;
    memcpy(local_hmat, hmat, 9 * sizeof(double));
    if (any_pbc || nstrain > 0 || fixed_fractional != NULL) {
      double det = tric_mat3_det(local_hmat);
      if (!isfinite(det) || fabs(det) < TRIC_GEOM_EPS) {
        return TRIC_ERR_INVALID_INPUT;
      }
    }
  }

  for (int p = 0; p < options->npair_cutoffs; ++p) {
    int za = options->pair_elements[2 * p + 0];
    int zb = options->pair_elements[2 * p + 1];
    double cut = options->pair_cutoffs[p];
    if (za <= 0 || za > 118 || zb <= 0 || zb > 118 || !isfinite(cut) ||
        cut < 0.0) {
      return TRIC_ERR_INVALID_INPUT;
    }
  }

  /* Validate strain basis symmetry and linear independence */
  double strain_gram[36];
  if (nstrain > 0) {
    if (!all_finite(9 * nstrain, strain_basis))
      return TRIC_ERR_INVALID_INPUT;
    for (int k = 0; k < nstrain; ++k) {
      const double *ek = &strain_basis[9 * k];
      for (int j = 0; j < 3; ++j) {
        for (int i = j + 1; i < 3; ++i) {
          if (fabs(ek[i + 3 * j] - ek[j + 3 * i]) > 1.0e-10) {
            return TRIC_ERR_INVALID_INPUT;
          }
        }
      }
    }
    for (int l = 0; l < nstrain; ++l) {
      for (int k = 0; k < nstrain; ++k) {
        double tr = 0.0;
        for (int m = 0; m < 9; ++m) {
          tr += strain_basis[9 * k + m] * strain_basis[9 * l + m];
        }
        strain_gram[k + l * nstrain] = tr;
      }
    }
    /* Check positive definiteness of Gram matrix */
    double gram_evals[6];
    if (tric_dsyev_asc(nstrain, strain_gram, gram_evals) != TRIC_OK ||
        gram_evals[0] <= TRIC_GEOM_EPS) {
      return TRIC_ERR_INVALID_INPUT;
    }
  }

  /* Validate fixed masks & check no mixed partial Cartesian + fractional on
   * same atom */
  if (fixed_cartesian) {
    for (int i = 0; i < 3 * natoms; ++i) {
      if (fixed_cartesian[i] != 0 && fixed_cartesian[i] != 1) {
        return TRIC_ERR_INVALID_INPUT;
      }
    }
  }
  if (fixed_fractional) {
    for (int i = 0; i < 3 * natoms; ++i) {
      if (fixed_fractional[i] != 0 && fixed_fractional[i] != 1) {
        return TRIC_ERR_INVALID_INPUT;
      }
    }
  }

  /* Mode-specific scalar defaults (atomic units: bohr, Hartree, Hartree/bohr^3)
   */
  double bond_scale = (options->bond_scale > 0.0) ? options->bond_scale : 1.15;
  int lbfgs_history =
      (options->lbfgs_history > 0) ? options->lbfgs_history : 10;
  double energy_tol =
      (options->energy_tolerance > 0.0) ? options->energy_tolerance : 1.0e-6;
  double cell_stiff = (options->cell_stiffness > 0.0) ? options->cell_stiffness
                                                      : (148.0 * TRIC_KB2AU);
  double trust_min = (options->trust_min > 0.0)
                         ? options->trust_min
                         : (nstrain > 0 ? 1.0e-5 : 1.0e-5 * TRIC_ANG2BOHR);
  double trust_max = (options->trust_max > 0.0)
                         ? options->trust_max
                         : (nstrain > 0 ? 0.3 : TRIC_ANG2BOHR);
  double default_trust = nstrain > 0 ? 0.1 : 0.1 * TRIC_ANG2BOHR;
  double trust_init = (options->trust_initial > 0.0)
                          ? options->trust_initial
                          : fmax(trust_min, fmin(default_trust, trust_max));
  double max_disp = (options->max_displacement > 0.0)
                        ? options->max_displacement
                        : (0.35 * TRIC_ANG2BOHR);

  if (!(trust_min > 0.0 && trust_min <= trust_init &&
        trust_init <= trust_max)) {
    return TRIC_ERR_INVALID_INPUT;
  }

  tric_handle *h = (tric_handle *)calloc(1, sizeof(tric_handle));
  if (!h)
    return TRIC_ERR_ALLOC;

  h->natoms = natoms;
  h->nstrain = nstrain;
  h->hessian_mode_req = options->hessian_mode;
  h->coordinate_mode = options->coordinate_mode;
  h->lbfgs_history = lbfgs_history;
  h->npair_cutoffs = options->npair_cutoffs;
  h->trust_initial = trust_init;
  h->trust_min = trust_min;
  h->trust_max = trust_max;
  h->max_displacement = max_disp;
  h->bond_scale = bond_scale;
  h->energy_tolerance = energy_tol;
  h->cell_stiffness = cell_stiff;
  for (int d = 0; d < 3; ++d)
    h->pbc[d] = (pbc[d] != 0) ? 1 : 0;

  h->atomic_numbers = (int *)malloc((size_t)natoms * sizeof(int));
  h->cluster_ids = (int *)calloc((size_t)natoms, sizeof(int));
  h->atom_con_kind = (tric_atom_constraint_kind *)calloc(
      (size_t)natoms, sizeof(tric_atom_constraint_kind));
  h->free_cart_mask = (int *)malloc((size_t)(3 * natoms) * sizeof(int));
  h->free_frac_mask = (int *)malloc((size_t)(3 * natoms) * sizeof(int));
  h->accepted_x = (double *)malloc((size_t)(3 * natoms) * sizeof(double));
  h->accepted_raw_grad = (double *)calloc((size_t)(3 * natoms), sizeof(double));
  h->pending_target_x = (double *)malloc((size_t)(3 * natoms) * sizeof(double));
  if (!h->atomic_numbers || !h->cluster_ids || !h->atom_con_kind ||
      !h->free_cart_mask || !h->free_frac_mask || !h->accepted_x ||
      !h->accepted_raw_grad || !h->pending_target_x) {
    tric_destroy(h);
    return TRIC_ERR_ALLOC;
  }

  memcpy(h->atomic_numbers, atomic_numbers, (size_t)natoms * sizeof(int));
  if (cluster_ids)
    memcpy(h->cluster_ids, cluster_ids, (size_t)natoms * sizeof(int));

  for (int i = 0; i < natoms; ++i) {
    int fc_cnt = 0, ff_cnt = 0;
    for (int a = 0; a < 3; ++a) {
      int fc = fixed_cartesian ? (fixed_cartesian[3 * i + a] == 0 ? 1 : 0) : 1;
      int ff =
          fixed_fractional ? (fixed_fractional[3 * i + a] == 0 ? 1 : 0) : 1;
      h->free_cart_mask[3 * i + a] = fc;
      h->free_frac_mask[3 * i + a] = ff;
      fc_cnt += fc;
      ff_cnt += ff;
    }
    bool partial_c = (fc_cnt > 0 && fc_cnt < 3);
    bool partial_f = (ff_cnt > 0 && ff_cnt < 3);
    if (partial_c && partial_f) {
      tric_destroy(h);
      return TRIC_ERR_INVALID_INPUT;
    }
    if (fc_cnt == 0 || ff_cnt == 0) {
      h->atom_con_kind[i] = TRIC_ATOM_FIXED_ALL;
    } else if (partial_c) {
      h->atom_con_kind[i] = TRIC_ATOM_FIXED_CART;
    } else if (partial_f) {
      h->atom_con_kind[i] = TRIC_ATOM_FIXED_FRAC;
    } else {
      h->atom_con_kind[i] = TRIC_ATOM_FREE;
    }
  }

  if (options->npair_cutoffs > 0) {
    h->pair_elements =
        (int *)malloc((size_t)(2 * options->npair_cutoffs) * sizeof(int));
    h->pair_cutoffs =
        (double *)malloc((size_t)options->npair_cutoffs * sizeof(double));
    if (!h->pair_elements || !h->pair_cutoffs) {
      tric_destroy(h);
      return TRIC_ERR_ALLOC;
    }
    memcpy(h->pair_elements, options->pair_elements,
           (size_t)(2 * options->npair_cutoffs) * sizeof(int));
    memcpy(h->pair_cutoffs, options->pair_cutoffs,
           (size_t)options->npair_cutoffs * sizeof(double));
  }

  if (nstrain > 0) {
    h->strain_basis = (double *)malloc((size_t)(9 * nstrain) * sizeof(double));
    h->accepted_raw_strain_grad =
        (double *)calloc((size_t)nstrain, sizeof(double));
    if (!h->strain_basis || !h->accepted_raw_strain_grad) {
      tric_destroy(h);
      return TRIC_ERR_ALLOC;
    }
    memcpy(h->strain_basis, strain_basis,
           (size_t)(9 * nstrain) * sizeof(double));
  }

  int status = tric_cell_ctx_init(&h->accepted_cell, local_hmat, h->pbc);
  if (status != TRIC_OK) {
    tric_destroy(h);
    return status;
  }
  memcpy(h->accepted_hmat, local_hmat, 9 * sizeof(double));
  memcpy(h->accepted_x, xyz, (size_t)(3 * natoms) * sizeof(double));

  status = tric_transform_init(
      &h->tf, natoms, h->atomic_numbers, h->accepted_x, h->accepted_hmat,
      h->pbc, h->cluster_ids, h->bond_scale, h->npair_cutoffs, h->pair_elements,
      h->pair_cutoffs, h->coordinate_mode);
  if (status != TRIC_OK) {
    tric_destroy(h);
    return status;
  }

  bool full_rank = false;
  status = tric_transform_has_full_rank(&h->tf, h->accepted_x, &full_rank);
  if (status != TRIC_OK || !full_rank) {
    tric_destroy(h);
    return (status != TRIC_OK) ? status : TRIC_ERR_NUMERICAL;
  }

  status = init_backend_for_transform(
      h, &h->tf, h->accepted_x, h->accepted_hmat, h->trust_initial, &h->be);
  if (status != TRIC_OK) {
    tric_destroy(h);
    return status;
  }

  h->has_initial_obs = false;
  h->has_pending_trial = false;
  h->next_trial_id = 1;
  h->pending_trial_id = 0;
  h->reject_count = 0;

  *handle = h;
  return TRIC_OK;
}

int tric_propose(tric_handle *handle, double *xyz, double *hmat,
                 int *trial_id) {
  if (!handle || !xyz || !trial_id)
    return TRIC_ERR_INVALID_INPUT;
  if (handle->nstrain > 0 && !hmat)
    return TRIC_ERR_INVALID_INPUT;
  if (!handle->has_initial_obs || handle->has_pending_trial) {
    return TRIC_ERR_STATE;
  }
  int nc = 3 * handle->natoms;
  double *work_x = (double *)malloc((size_t)nc * sizeof(double));
  double *work_dx = (double *)malloc((size_t)nc * sizeof(double));
  if (!work_x || !work_dx) {
    free(work_x);
    free(work_dx);
    return TRIC_ERR_ALLOC;
  }

  int status = TRIC_OK;
  bool rebuilt = false;
  for (int attempt = 0; attempt < 2; ++attempt) {
    int q_total = handle->tf.frame.q_size + handle->nstrain;
    double *dq = (double *)malloc((size_t)q_total * sizeof(double));
    if (!dq) {
      free(work_x);
      free(work_dx);
      return TRIC_ERR_ALLOC;
    }
    propose_ctx ctx = {handle, work_x, work_dx};
    tric_linear_metric_fn lin =
        handle->tf.frame.use_block ? linear_metric_callback : NULL;
    status = handle->nstrain > 0
                 ? tric_backend_propose_cell(&handle->be, handle->nstrain, dq)
                 : tric_backend_propose(&handle->be, metric_callback, lin, &ctx,
                                        dq, NULL);
    if (status == TRIC_OK) {
      bool bork = false;
      status = realize_trial(handle, dq, false, work_x, work_dx,
                             handle->pending_target_hmat, &bork);
      if (status != TRIC_OK || bork) {
        handle->be.has_pending = false;
        if (bork && status == TRIC_OK)
          status = TRIC_ERR_UNREALIZABLE;
      }
    }
    free(dq);
    if (status == TRIC_OK)
      break;
    if (status == TRIC_ERR_UNREALIZABLE && !rebuilt) {
      rebuilt = true;
      int rb_st = rebuild_frame_from_accepted(handle, handle->be.trust);
      if (rb_st != TRIC_OK) {
        status = rb_st;
        break;
      }
      continue;
    }
    break;
  }

  if (status == TRIC_OK) {
    memcpy(handle->pending_target_x, work_x, (size_t)nc * sizeof(double));
    memcpy(xyz, work_x, (size_t)nc * sizeof(double));
    if (hmat) {
      memcpy(hmat, handle->pending_target_hmat, 9 * sizeof(double));
    }
    handle->pending_trial_id = handle->next_trial_id++;
    handle->has_pending_trial = true;
    *trial_id = handle->pending_trial_id;
  }

  free(work_x);
  free(work_dx);
  return status;
}

int tric_observe(tric_handle *handle, int trial_id, double energy,
                 const double *xyz, const double *hmat, const double *gradient,
                 const double *strain_gradient, tric_result *result) {
  if (!handle || !xyz || !gradient || !result)
    return TRIC_ERR_INVALID_INPUT;
  if (handle->nstrain > 0 && (!hmat || !strain_gradient))
    return TRIC_ERR_INVALID_INPUT;
  if (!isfinite(energy) || !all_finite(3 * handle->natoms, xyz) ||
      !all_finite(3 * handle->natoms, gradient)) {
    return TRIC_ERR_INVALID_INPUT;
  }
  if (handle->nstrain > 0) {
    if (!all_finite(9, hmat) || !all_finite(handle->nstrain, strain_gradient)) {
      return TRIC_ERR_INVALID_INPUT;
    }
    double det = tric_mat3_det(hmat);
    if (!isfinite(det) || fabs(det) < TRIC_GEOM_EPS) {
      return TRIC_ERR_INVALID_INPUT;
    }
  }

  /* Transaction state validation */
  if (trial_id == 0) {
    if (handle->has_initial_obs || handle->has_pending_trial) {
      return TRIC_ERR_STATE;
    }
  } else if (trial_id > 0) {
    if (!handle->has_initial_obs || !handle->has_pending_trial ||
        trial_id != handle->pending_trial_id) {
      return TRIC_ERR_STATE;
    }
  } else {
    return TRIC_ERR_STATE;
  }

  int n = handle->natoms;
  int nc = 3 * n;
  int q_total = handle->tf.frame.q_size + handle->nstrain;
  bool relax_cell = handle->nstrain > 0;
  const double *eval_hmat = relax_cell ? hmat : handle->accepted_hmat;
  if (hmat && !all_finite(9, hmat))
    return TRIC_ERR_INVALID_INPUT;

  tric_cell_ctx eval_cell;
  int status = tric_cell_ctx_init(&eval_cell, eval_hmat, handle->pbc);
  if (status != TRIC_OK)
    return status;

  /* Initial observation (trial_id == 0) */
  if (trial_id == 0) {
    double *g_joint = (double *)malloc((size_t)q_total * sizeof(double));
    if (!g_joint)
      return TRIC_ERR_ALLOC;

    if (handle->nstrain > 0) {
      status = tric_transform_update_cell(&handle->tf, eval_hmat);
      if (status != TRIC_OK) {
        free(g_joint);
        return status;
      }
    }
    status = compute_joint_gradient(handle, &handle->tf, xyz, eval_hmat,
                                    eval_cell.hinv, gradient, strain_gradient,
                                    g_joint);
    if (status == TRIC_OK) {
      status = tric_backend_observe_initial(&handle->be, energy, g_joint);
    }
    free(g_joint);
    if (status != TRIC_OK)
      return status;

    memcpy(handle->accepted_x, xyz, (size_t)nc * sizeof(double));
    if (relax_cell)
      memcpy(handle->accepted_hmat, eval_hmat, 9 * sizeof(double));
    handle->accepted_cell = eval_cell;
    handle->accepted_e = energy;
    memcpy(handle->accepted_raw_grad, gradient, (size_t)nc * sizeof(double));
    if (handle->nstrain > 0) {
      memcpy(handle->accepted_raw_strain_grad, strain_gradient,
             (size_t)handle->nstrain * sizeof(double));
    }
    handle->has_initial_obs = true;
    handle->reject_count = 0;

    result->accepted = 1;
    result->max_dr = 0.0;
    result->rms_dr = 0.0;
    return TRIC_OK;
  }

  /* Trial observation (trial_id > 0) */
  double *x_eval = (double *)malloc((size_t)nc * sizeof(double));
  double *g_joint = (double *)malloc((size_t)q_total * sizeof(double));
  if (!x_eval || !g_joint) {
    free(x_eval);
    free(g_joint);
    return TRIC_ERR_ALLOC;
  }

  /* Unwrap evaluated xyz to pending_target_x using MIC in eval_cell */
  for (int i = 0; i < n; ++i) {
    double diff[3] = {xyz[3 * i + 0] - handle->pending_target_x[3 * i + 0],
                      xyz[3 * i + 1] - handle->pending_target_x[3 * i + 1],
                      xyz[3 * i + 2] - handle->pending_target_x[3 * i + 2]};
    double mic[3];
    tric_mic_vec(&eval_cell, diff, mic);
    x_eval[3 * i + 0] = handle->pending_target_x[3 * i + 0] + mic[0];
    x_eval[3 * i + 1] = handle->pending_target_x[3 * i + 1] + mic[1];
    x_eval[3 * i + 2] = handle->pending_target_x[3 * i + 2] + mic[2];
  }

  if (relax_cell) {
    status = tric_transform_update_cell(&handle->tf, eval_hmat);
    if (status != TRIC_OK)
      goto cleanup;
  }

  status = compute_joint_gradient(handle, &handle->tf, x_eval, eval_hmat,
                                  eval_cell.hinv, gradient, strain_gradient,
                                  g_joint);

  bool accepted = false;
  if (status == TRIC_OK && relax_cell) {
    status = tric_backend_observe_cell(&handle->be, energy, g_joint);
    accepted = status == TRIC_OK;
  } else if (status == TRIC_OK) {
    double *actual_dq = malloc((size_t)q_total * sizeof(*actual_dq));
    if (!actual_dq) {
      status = TRIC_ERR_ALLOC;
      goto cleanup;
    }
    status =
        tric_transform_diff(&handle->tf, x_eval, handle->accepted_x, actual_dq);
    if (status == TRIC_OK) {
      double rms, max_atom;
      compute_atom_disp_metrics(&handle->accepted_cell, n, x_eval,
                                handle->accepted_x, &rms, &max_atom);
      status = tric_backend_observe_trial(&handle->be, energy, g_joint,
                                          actual_dq, rms, &accepted);
    }
    free(actual_dq);
  }
  if (status != TRIC_OK) {
    if (relax_cell)
      tric_transform_update_cell(&handle->tf, handle->accepted_hmat);
    goto cleanup;
  }

  handle->has_pending_trial = false;

  if (accepted) {
    /* Compute max_dr (max abs Cartesian component) and rms_dr (RMS over 3N
     * components) */
    double max_dr = 0.0;
    double sum_dr2 = 0.0;
    for (int i = 0; i < n; ++i) {
      double d[3] = {x_eval[3 * i + 0] - handle->accepted_x[3 * i + 0],
                     x_eval[3 * i + 1] - handle->accepted_x[3 * i + 1],
                     x_eval[3 * i + 2] - handle->accepted_x[3 * i + 2]};
      double dr[3];
      if (handle->nstrain == 0) {
        tric_mic_vec(&handle->accepted_cell, d, dr);
      } else {
        dr[0] = d[0];
        dr[1] = d[1];
        dr[2] = d[2];
      }
      for (int a = 0; a < 3; ++a) {
        double ad = fabs(dr[a]);
        if (ad > max_dr)
          max_dr = ad;
        sum_dr2 += dr[a] * dr[a];
      }
    }
    double rms_dr = sqrt(sum_dr2 / (double)nc);

    memcpy(handle->accepted_x, x_eval, (size_t)nc * sizeof(double));
    if (relax_cell)
      memcpy(handle->accepted_hmat, eval_hmat, 9 * sizeof(double));
    handle->accepted_cell = eval_cell;
    handle->accepted_e = energy;
    memcpy(handle->accepted_raw_grad, gradient, (size_t)nc * sizeof(double));
    if (handle->nstrain > 0) {
      memcpy(handle->accepted_raw_strain_grad, strain_gradient,
             (size_t)handle->nstrain * sizeof(double));
    }
    handle->reject_count = 0;

    status = reset_frame_after_acceptance(handle);
    if (status != TRIC_OK)
      goto cleanup;

    result->accepted = 1;
    result->max_dr = max_dr;
    result->rms_dr = rms_dr;
  } else {
    handle->reject_count++;
    if (handle->reject_count == TRIC_HISTORY_RESET_REJECTS) {
      tric_backend_reset_hessian_history(&handle->be);
    }
    result->accepted = 0;
    result->max_dr = 0.0;
    result->rms_dr = 0.0;
  }

cleanup:
  free(x_eval);
  free(g_joint);
  return status;
}

void tric_destroy(tric_handle *handle) {
  if (!handle)
    return;
  tric_backend_free(&handle->be);
  tric_transform_free(&handle->tf);
  free(handle->pair_elements);
  free(handle->pair_cutoffs);
  free(handle->atomic_numbers);
  free(handle->cluster_ids);
  free(handle->atom_con_kind);
  free(handle->free_cart_mask);
  free(handle->free_frac_mask);
  free(handle->strain_basis);
  free(handle->accepted_x);
  free(handle->accepted_raw_grad);
  free(handle->accepted_raw_strain_grad);
  free(handle->pending_target_x);
  free(handle);
}
