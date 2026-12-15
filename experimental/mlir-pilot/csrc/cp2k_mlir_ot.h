/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 6 (SCF / OT / Preconditioner Engine) C ABI       */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_MLIR_OT_H
#define CP2K_MLIR_OT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime feature toggles (0 = disabled/fallback, 1 = enabled). */
int cp2k_mlir_ot_is_enabled(void);
int cp2k_mlir_ot_hotelling_enabled(void);
int cp2k_mlir_ot_dm_enabled(void);

/* Preconditioner types matching CP2K input_constants. */
enum cp2k_mlir_ot_precond_kind {
  CP2K_MLIR_OT_PRECOND_NONE = 0,
  CP2K_MLIR_OT_PRECOND_SINGLE = 1, /* P_inv @ X (FULL_KINETIC/SINGLE_INV/S_INV) */
  CP2K_MLIR_OT_PRECOND_ALL = 2     /* V @ diag(1/max(gap,e_i-o_j)) @ V^T @ X */
};

/* Opaque handles stored as TYPE(C_PTR) on preconditioner_type & qs_ot_type. */
typedef struct cp2k_mlir_ot_precond cp2k_mlir_ot_precond_t;
typedef struct cp2k_mlir_ot_session cp2k_mlir_ot_session_t;

/*----------------------------------------------------------------------------*/
/* Preconditioner Cache Lifecycle & Hotelling Update                          */
/*----------------------------------------------------------------------------*/

void cp2k_mlir_ot_precond_destroy(cp2k_mlir_ot_precond_t **handle);

/* Import preconditioner_env%dbcsr_matrix into persistent 1D row-slab cache.
 * kind: CP2K_MLIR_OT_PRECOND_SINGLE or CP2K_MLIR_OT_PRECOND_ALL.
 * For FULL_ALL, full_evals[n_ao], occ_evals[n_occ], energy_gap are stored. */
int cp2k_mlir_ot_precond_import(
    cp2k_mlir_ot_precond_t **handle, int f_comm, int kind,
    int n_blk_rows, const int *row_blk_size, int n_ao, int is_sym,
    int nblk_loc, const int *row_blk, const int *col_blk,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, const double *const *blk_ptrs,
    const double *full_evals, int n_occ, const double *occ_evals,
    double energy_gap);

/* 1D row-distributed dense BLAS3 Hotelling inverse update:
 * Solves A^{-1} starting from guess X (from *handle if valid & use_guess,
 * else from dbcsr_matrix blocks; or I if !use_guess).
 * Stores updated X_loc directly in *handle (ready for apply_preconditioner)
 * and writes updated values back into x_blk_ptrs[0..x_nblk_loc-1] when
 * x_nblk_loc > 0. Returns 1 on success, 0 to fall back to DBCSR. */
int cp2k_mlir_ot_hotelling_update(
    cp2k_mlir_ot_precond_t **handle, int f_comm,
    int n_blk_rows, const int *row_blk_size, int n_ao,
    int use_guess, double norm_convergence,
    int a_is_sym, int a_nblk_loc, const int *a_row_blk, const int *a_col_blk,
    const int *a_row_off, const int *a_col_off, const int *a_row_sz,
    const int *a_col_sz, const double *const *a_blk_ptrs,
    int x_is_sym, int x_nblk_loc, const int *x_row_blk, const int *x_col_blk,
    const int *x_row_off, const int *x_col_off, const int *x_row_sz,
    const int *x_col_sz, double *const *x_blk_ptrs);

/*----------------------------------------------------------------------------*/
/* Persistent SCF / OT Group Session Lifecycle                                */
/*----------------------------------------------------------------------------*/

/* Create multi-spin OT session (called in ot_scf_init).
 * ot_method_id: 0=DIIS, 1=CG, 2=SD.
 * k_per_spin[0..nspin-1]: nmo for each spin. */
cp2k_mlir_ot_session_t *cp2k_mlir_ot_session_create(
    int f_comm, int nspin, int n_blk_rows, const int *row_blk_size, int n_ao,
    const int *k_per_spin, int ot_method_id, int diis_m, int safer_diis,
    double ds_min, double eps_taylor, int max_taylor, int has_unit_metric,
    int occupation_precond);

void cp2k_mlir_ot_session_destroy(cp2k_mlir_ot_session_t **session);

/* Import constant overlap matrix S once (if !has_unit_metric). */
int cp2k_mlir_ot_session_set_s(
    cp2k_mlir_ot_session_t *session, int is_sym, int nblk_loc,
    const int *row_blk, const int *col_blk, const int *row_off,
    const int *col_off, const int *row_sz, const int *col_sz,
    const double *const *blk_ptrs);

/* Import initial orbitals C0 for spin `ispin` (0-based) from mo_coeff_b blocks,
 * compute SC0 = S @ C0 (or C0 if unit metric), set X = 0, SX = 0, C = C0,
 * cosp = I, sinp = I. */
int cp2k_mlir_ot_session_init_spin(
    cp2k_mlir_ot_session_t *session, int ispin, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, const double *const *blk_ptrs);

/* Attach/update preconditioner cache for spin `ispin` (0-based; nullptr = NONE). */
void cp2k_mlir_ot_session_set_precond(
    cp2k_mlir_ot_session_t *session, int ispin,
    cp2k_mlir_ot_precond_t *precond);

/* Mark whether session is actively inside inner SCF loop (enables calc_mo_derivs
 * and calculate_dm_sparse fast paths). */
void cp2k_mlir_ot_session_set_active(cp2k_mlir_ot_session_t *session, int active);
int cp2k_mlir_ot_session_is_active(const cp2k_mlir_ot_session_t *session);

/*----------------------------------------------------------------------------*/
/* Inner SCF Step Operators                                                   */
/*----------------------------------------------------------------------------*/

/* Step A: Import ks_matrix(ispin) into persistent H_op[ispin] (reusing comm plan)
 * and compute HC_loc = H_op[ispin] @ C_full (reusing cached C_full when valid). */
int cp2k_mlir_ot_calc_hc(
    cp2k_mlir_ot_session_t *session, int ispin, int is_sym, int nblk_loc,
    const int *row_blk, const int *col_blk, const int *row_off,
    const int *col_off, const int *row_sz, const int *col_sz,
    const double *const *blk_ptrs);

/* Import pre-existing DBCSR mo_derivs(ispin) into HC_loc (used on SCF step 1
 * when init_scf_loop already computed mo_derivs before the inner loop). */
int cp2k_mlir_ot_import_hc(
    cp2k_mlir_ot_session_t *session, int ispin, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, const double *const *blk_ptrs);

int cp2k_mlir_ot_is_hc_ready(const cp2k_mlir_ot_session_t *session, int ispin);

/* Step B: Compute OT derivative GX (TOD diag/taylor + orthogonalization against SC0)
 * using resident HC_loc scaled by scaling_factor[0..k-1] (2*occ or 2.0).
 * Also updates gradient contribution if !energy_only. */
int cp2k_mlir_ot_compute_derivative(
    cp2k_mlir_ot_session_t *session, int ispin, const double *scaling_factor,
    int use_dx, double *grad_contrib);

/* Step C1: OT-DIIS step across all spins (preconditioner apply, fused MLIR
 * multi-dot + single Allreduce, DGESV, fused MLIR multi-AXPY + safer_diis).
 * Updates Fortran-visible scalars: diis_iter, gnorm, delta, gradient, is_sd. */
int cp2k_mlir_ot_diis_step(
    cp2k_mlir_ot_session_t *session, int *diis_iter_inout, double ds_min,
    double *ls_diis, int ld_diis, double *gnorm_out, double *delta_out,
    double *gradient_out, int *is_sd_out, int *singular_out, int *neg_prec_out);

/* Step C2: OT-CG new direction across all spins (fused MLIR dots + precond + DX). */
int cp2k_mlir_ot_cg_direction(
    cp2k_mlir_ot_session_t *session, double *gnorm_inout, double *gnorm_old_inout,
    double *delta_out, double *gradient_inout, int *neg_prec_out);

/* Step C3: OT-SD new direction across all spins. */
int cp2k_mlir_ot_sd_direction(
    cp2k_mlir_ot_session_t *session, int use_dx, double *gnorm_out,
    double *delta_out, double *gradient_out, int *neg_prec_out);

/* Step C4: Line-search step X += ds * DX (use_dx=1) or X -= ds * GX (use_dx=0). */
void cp2k_mlir_ot_take_step(
    cp2k_mlir_ot_session_t *session, double ds, int use_dx);

/* Step D: Given updated X_loc, compute SX = S @ X, P = X^T @ SX, eigendecomp/taylor
 * (cosp, sinp, cosp_b, sinp_b), and new orbitals C = C0 @ cosp + X @ sinp. */
int cp2k_mlir_ot_update_orbitals(
    cp2k_mlir_ot_session_t *session, int ispin);

/* Step E: Compute density matrix P_dm = C @ diag(occ) @ C^T (or maxocc * C @ C^T)
 * directly into DBCSR local blocks of rho_ao(ispin) with ZERO MPI!
 * Also leaves C_full cached for next step's calc_hc. */
int cp2k_mlir_ot_compute_dm(
    cp2k_mlir_ot_session_t *session, int ispin, int uniform_occ,
    double maxocc, const double *occ_numbers, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, double *const *blk_ptrs);

/* Sync resident C_loc -> DBCSR mo_coeff_b blocks (and optionally HC_loc -> mo_derivs)
 * at SCF exit or when external consumer (restart/MO print/forces) needs DBCSR state. */
int cp2k_mlir_ot_sync_c_to_dbcsr(
    cp2k_mlir_ot_session_t *session, int ispin, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, double *const *blk_ptrs);

int cp2k_mlir_ot_sync_hc_to_dbcsr(
    cp2k_mlir_ot_session_t *session, int ispin, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, double *const *blk_ptrs);

/* Direct MLIR kernel wrapper exposed for standalone unit/legality testing. */
void cp2k_mlir_ot_eval_p2m_b(
    int k, const double *evals, double *cosp_b, double *sinp_b);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_MLIR_OT_H */
