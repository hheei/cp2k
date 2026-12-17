/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  CP2K OT Production Subsystem — Stable C ABI                               */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_OT_C_API_H
#define CP2K_OT_C_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Preconditioner types matching CP2K input_constants. */
enum cp2k_hpc_ot_precond_kind {
  CP2K_HPC_OT_PRECOND_NONE = 0,
  CP2K_HPC_OT_PRECOND_SINGLE =
      1,                       /* P_inv @ X (FULL_KINETIC/SINGLE_INV/S_INV) */
  CP2K_HPC_OT_PRECOND_ALL = 2 /* V @ diag(1/max(gap,e_i-o_j)) @ V^T @ X */
};

/* Opaque handles stored as TYPE(C_PTR) on preconditioner_type & qs_ot_type. */
typedef struct cp2k_hpc_ot_precond cp2k_hpc_ot_precond_t;
typedef struct cp2k_hpc_ot_session cp2k_hpc_ot_session_t;

/*----------------------------------------------------------------------------*/
/* Read-Only Preconditioner Import (P is built by CP2K ScaLAPACK/DBCSR)      */
/*----------------------------------------------------------------------------*/

void cp2k_hpc_ot_precond_destroy(cp2k_hpc_ot_precond_t **handle);

/* Collective. Returns the same status on every rank; *handle is replaced
 * atomically only on success and left untouched on failure. */
int cp2k_hpc_ot_precond_import(
    cp2k_hpc_ot_precond_t **handle, int f_comm, int kind, int n_blk_rows,
    const int *row_blk_size, int n_ao, int is_sym, int nblk_loc,
    const int *row_blk, const int *col_blk, const int *row_off,
    const int *col_off, const int *row_sz, const int *col_sz,
    const double *const *blk_ptrs, const double *full_evals, int n_occ,
    const double *occ_evals, double energy_gap);

/*----------------------------------------------------------------------------*/
/* Persistent SCF / OT Group Session Lifecycle                                */
/*----------------------------------------------------------------------------*/

/* Collective. Preallocates every per-spin and session scratch buffer used by
 * the inner SCF operators (zero heap allocation in steady-state SCF steps)
 * and agrees success via allreduce_land before publishing the session; also
 * fixes the resident density-matrix mode (CP2K_HPC_OT_DM) collectively.
 * Returns NULL on every rank on failure. */
cp2k_hpc_ot_session_t *cp2k_hpc_ot_session_create(
    int f_comm, int nspin, int n_blk_rows, const int *row_blk_size, int n_ao,
    const int *k_per_spin, int ot_method_id, int diis_m, int safer_diis,
    double ds_min, double eps_taylor, int max_taylor, int has_unit_metric,
    int occupation_precond);

void cp2k_hpc_ot_session_destroy(cp2k_hpc_ot_session_t **session);

int cp2k_hpc_ot_session_set_s(cp2k_hpc_ot_session_t *session, int is_sym,
                               int nblk_loc, const int *row_blk,
                               const int *col_blk, const int *row_off,
                               const int *col_off, const int *row_sz,
                               const int *col_sz,
                               const double *const *blk_ptrs);

int cp2k_hpc_ot_session_init_spin(cp2k_hpc_ot_session_t *session, int ispin,
                                   int nblk_loc, const int *row_off,
                                   const int *col_off, const int *row_sz,
                                   const int *col_sz,
                                   const double *const *blk_ptrs);

void cp2k_hpc_ot_session_set_precond(cp2k_hpc_ot_session_t *session,
                                      int ispin,
                                      cp2k_hpc_ot_precond_t *precond);

void cp2k_hpc_ot_session_set_active(cp2k_hpc_ot_session_t *session,
                                     int active);
int cp2k_hpc_ot_session_is_active(const cp2k_hpc_ot_session_t *session);
/* 1 if compute_dm builds the density matrix from resident orbitals (fixed at
 * session creation); 0 if the caller must sync orbitals and use DBCSR. */
int cp2k_hpc_ot_session_dm_resident(const cp2k_hpc_ot_session_t *session);

/*----------------------------------------------------------------------------*/
/* Inner SCF Step Operators                                                   */
/*----------------------------------------------------------------------------*/

int cp2k_hpc_ot_calc_hc(cp2k_hpc_ot_session_t *session, int ispin, int is_sym,
                         int nblk_loc, const int *row_blk, const int *col_blk,
                         const int *row_off, const int *col_off,
                         const int *row_sz, const int *col_sz,
                         const double *const *blk_ptrs);

int cp2k_hpc_ot_import_hc(cp2k_hpc_ot_session_t *session, int ispin,
                           int nblk_loc, const int *row_off, const int *col_off,
                           const int *row_sz, const int *col_sz,
                           const double *const *blk_ptrs);

int cp2k_hpc_ot_is_hc_ready(const cp2k_hpc_ot_session_t *session, int ispin);

int cp2k_hpc_ot_compute_derivative(cp2k_hpc_ot_session_t *session, int ispin,
                                    const double *scaling_factor, int use_dx,
                                    double *grad_contrib);

int cp2k_hpc_ot_diis_step(cp2k_hpc_ot_session_t *session,
                           int *diis_iter_inout, double ds_min, double *ls_diis,
                           int ld_diis, double *gnorm_out, double *delta_out,
                           double *gradient_out, int *is_sd_out,
                           int *singular_out, int *neg_prec_out);

int cp2k_hpc_ot_cg_direction(cp2k_hpc_ot_session_t *session,
                              double *gnorm_inout, double *gnorm_old_inout,
                              double *delta_out, double *gradient_inout,
                              int *neg_prec_out);

int cp2k_hpc_ot_sd_direction(cp2k_hpc_ot_session_t *session, int use_dx,
                              double *gnorm_out, double *delta_out,
                              double *gradient_out, int *neg_prec_out);

void cp2k_hpc_ot_take_step(cp2k_hpc_ot_session_t *session, double ds,
                            int use_dx);

int cp2k_hpc_ot_update_orbitals(cp2k_hpc_ot_session_t *session, int ispin);

int cp2k_hpc_ot_compute_dm(cp2k_hpc_ot_session_t *session, int ispin,
                            int uniform_occ, double maxocc,
                            const double *occ_numbers, int nblk_loc,
                            const int *row_off, const int *col_off,
                            const int *row_sz, const int *col_sz,
                            double *const *blk_ptrs);

int cp2k_hpc_ot_sync_c_to_dbcsr(cp2k_hpc_ot_session_t *session, int ispin,
                                 int nblk_loc, const int *row_off,
                                 const int *col_off, const int *row_sz,
                                 const int *col_sz, double *const *blk_ptrs);

int cp2k_hpc_ot_sync_hc_to_dbcsr(cp2k_hpc_ot_session_t *session, int ispin,
                                  int nblk_loc, const int *row_off,
                                  const int *col_off, const int *row_sz,
                                  const int *col_sz, double *const *blk_ptrs);

/* Allocation-free: work must hold >= 4*k doubles. Returns 1 on success and
 * 0 (outputs untouched) on invalid arguments. */
int cp2k_hpc_ot_eval_p2m_b(int k, const double *evals, double *cosp_b,
                            double *sinp_b, double *work);

/* Pure strategy decision shared by resident OT and DBCSR OT: returns 1 iff a
 * Taylor expansion of degree <= max_taylor certifies both value and gradient
 * truncation errors <= eps_taylor for spectral upper bound max_eval_ub, and
 * writes the selected degree to *taylor_order (when non-null). Zero
 * allocation, no MPI. */
int cp2k_hpc_ot_taylor_order(double max_eval_ub, double eps_taylor,
                              int max_taylor, int *taylor_order);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_OT_C_API_H */
