/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Thin C ABI Interoperability Adapter                        */
/*----------------------------------------------------------------------------*/
#include "cp2k_ot_c_api.h"
#include "ot_linalg_kernels.hpp"
#include "ot_minimizer.hpp"
#include "ot_preconditioner.hpp"

#include <algorithm>
#include <memory>
#include <new>

namespace {
cp2k::hpc::CachedEnvFlag g_hotelling_enabled{"CP2K_MLIR_OT_HOTELLING", 1};
cp2k::hpc::CachedEnvFlag g_dm_enabled{"CP2K_MLIR_OT_DM", 1};
} // namespace

extern "C" {

int cp2k_mlir_ot_hotelling_enabled(void) { return g_hotelling_enabled.get(); }
int cp2k_mlir_ot_dm_enabled(void) { return g_dm_enabled.get(); }

void cp2k_mlir_ot_precond_destroy(cp2k_mlir_ot_precond_t **handle) {
  if (handle && *handle) {
    delete *handle;
    *handle = nullptr;
  }
}

int cp2k_mlir_ot_precond_import(
    cp2k_mlir_ot_precond_t **handle, int f_comm, int kind, int n_blk_rows,
    const int *row_blk_size, int n_ao, int is_sym, int nblk_loc,
    const int *row_blk, const int *col_blk, const int *row_off,
    const int *col_off, const int *row_sz, const int *col_sz,
    const double *const *blk_ptrs, const double *full_evals, int n_occ,
    const double *occ_evals, double energy_gap) {
  try {
    return cp2k::ot::precond_import(
        handle, f_comm, kind, n_blk_rows, row_blk_size, n_ao, is_sym, nblk_loc,
        row_blk, col_blk, row_off, col_off, row_sz, col_sz, blk_ptrs,
        full_evals, n_occ, occ_evals, energy_gap);
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_hotelling_update(
    cp2k_mlir_ot_precond_t **handle, int f_comm, int n_blk_rows,
    const int *row_blk_size, int n_ao, int use_guess, double norm_convergence,
    int a_is_sym, int a_nblk_loc, const int *a_row_blk, const int *a_col_blk,
    const int *a_row_off, const int *a_col_off, const int *a_row_sz,
    const int *a_col_sz, const double *const *a_blk_ptrs, int x_is_sym,
    int x_nblk_loc, const int *x_row_blk, const int *x_col_blk,
    const int *x_row_off, const int *x_col_off, const int *x_row_sz,
    const int *x_col_sz, double *const *x_blk_ptrs) {
  if (!g_hotelling_enabled.enabled())
    return 0;
  try {
    return cp2k::ot::hotelling_update(
        handle, f_comm, n_blk_rows, row_blk_size, n_ao, use_guess,
        norm_convergence, a_is_sym, a_nblk_loc, a_row_blk, a_col_blk, a_row_off,
        a_col_off, a_row_sz, a_col_sz, a_blk_ptrs, x_is_sym, x_nblk_loc,
        x_row_blk, x_col_blk, x_row_off, x_col_off, x_row_sz, x_col_sz,
        x_blk_ptrs);
  } catch (...) {
    return 0;
  }
}

cp2k_mlir_ot_session_t *cp2k_mlir_ot_session_create(
    int f_comm, int nspin, int n_blk_rows, const int *row_blk_size, int n_ao,
    const int *k_per_spin, int ot_method_id, int diis_m, int safer_diis,
    double ds_min, double eps_taylor, int max_taylor, int has_unit_metric,
    int occupation_precond) {
  if (nspin <= 0 || nspin > 2 || n_ao <= 0 || n_ao > 32768 || n_blk_rows <= 0)
    return nullptr;
  int k_max = 0;
  for (int s = 0; s < nspin; ++s) {
    if (k_per_spin[s] <= 0 || k_per_spin[s] > 2048)
      return nullptr;
    k_max = std::max(k_max, k_per_spin[s]);
  }
  if (static_cast<size_t>(n_ao) * k_max > 32ULL * 1024ULL * 1024ULL)
    return nullptr;

  try {
    std::unique_ptr<cp2k_mlir_ot_session> sess(
        new (std::nothrow) cp2k_mlir_ot_session());
    if (!sess)
      return nullptr;
    sess->part.init(f_comm, n_blk_rows, row_blk_size, n_ao);
    sess->nspin = nspin;
    sess->ot_method_id = ot_method_id;
    sess->diis_m = (ot_method_id == 0) ? diis_m : 0;
    sess->safer_diis = (safer_diis != 0);
    sess->ds_min = ds_min;
    sess->eps_taylor = eps_taylor;
    sess->max_taylor = max_taylor;
    sess->has_unit_metric = (has_unit_metric != 0);
    sess->occupation_precond = (occupation_precond != 0);
    if (!sess->full_buf.ensure(static_cast<size_t>(n_ao) * k_max))
      return nullptr;
    sess->spins.resize(static_cast<size_t>(nspin));
    const bool use_dx = (ot_method_id == 1 || ot_method_id == 2);
    const bool use_gx_old = (ot_method_id == 1);
    for (int s = 0; s < nspin; ++s) {
      if (!sess->spins[s].allocate(sess->part, k_per_spin[s], sess->diis_m,
                                   use_dx, use_gx_old))
        return nullptr;
    }
    return sess.release();
  } catch (...) {
    return nullptr;
  }
}

void cp2k_mlir_ot_session_destroy(cp2k_mlir_ot_session_t **session) {
  if (session && *session) {
    delete *session;
    *session = nullptr;
  }
}

int cp2k_mlir_ot_session_set_s(cp2k_mlir_ot_session_t *session, int is_sym,
                               int nblk_loc, const int *row_blk,
                               const int *col_blk, const int *row_off,
                               const int *col_off, const int *row_sz,
                               const int *col_sz,
                               const double *const *blk_ptrs) {
  try {
    return session
               ? session->set_overlap(is_sym, nblk_loc, row_blk, col_blk,
                                      row_off, col_off, row_sz, col_sz,
                                      blk_ptrs)
               : 0;
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_session_init_spin(cp2k_mlir_ot_session_t *session, int ispin,
                                   int nblk_loc, const int *row_off,
                                   const int *col_off, const int *row_sz,
                                   const int *col_sz,
                                   const double *const *blk_ptrs) {
  try {
    return session ? session->init_spin(ispin, nblk_loc, row_off, col_off,
                                        row_sz, col_sz, blk_ptrs)
                   : 0;
  } catch (...) {
    return 0;
  }
}

void cp2k_mlir_ot_session_set_precond(cp2k_mlir_ot_session_t *session,
                                      int ispin,
                                      cp2k_mlir_ot_precond_t *precond) {
  if (session)
    session->set_precond(ispin, precond);
}

void cp2k_mlir_ot_session_set_active(cp2k_mlir_ot_session_t *session,
                                     int active) {
  if (session)
    session->active = (active != 0);
}

int cp2k_mlir_ot_session_is_active(const cp2k_mlir_ot_session_t *session) {
  return (session && session->active) ? 1 : 0;
}

int cp2k_mlir_ot_calc_hc(cp2k_mlir_ot_session_t *session, int ispin, int is_sym,
                         int nblk_loc, const int *row_blk, const int *col_blk,
                         const int *row_off, const int *col_off,
                         const int *row_sz, const int *col_sz,
                         const double *const *blk_ptrs) {
  try {
    return session ? session->calc_hc(ispin, is_sym, nblk_loc, row_blk, col_blk,
                                      row_off, col_off, row_sz, col_sz,
                                      blk_ptrs)
                   : 0;
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_import_hc(cp2k_mlir_ot_session_t *session, int ispin,
                           int nblk_loc, const int *row_off, const int *col_off,
                           const int *row_sz, const int *col_sz,
                           const double *const *blk_ptrs) {
  try {
    return session ? session->import_hc(ispin, nblk_loc, row_off, col_off,
                                        row_sz, col_sz, blk_ptrs)
                   : 0;
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_is_hc_ready(const cp2k_mlir_ot_session_t *session, int ispin) {
  if (!session || ispin < 0 || ispin >= session->nspin)
    return 0;
  return session->spins[ispin].hc_ready ? 1 : 0;
}

int cp2k_mlir_ot_compute_derivative(cp2k_mlir_ot_session_t *session, int ispin,
                                    const double *scaling_factor, int use_dx,
                                    double *grad_contrib) {
  try {
    return session ? session->compute_derivative(ispin, scaling_factor, use_dx,
                                                 grad_contrib)
                   : 0;
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_diis_step(cp2k_mlir_ot_session_t *session,
                           int *diis_iter_inout, double ds_min, double *ls_diis,
                           int ld_diis, double *gnorm_out, double *delta_out,
                           double *gradient_out, int *is_sd_out,
                           int *singular_out, int *neg_prec_out) {
  try {
    return session ? session->diis_step(diis_iter_inout, ds_min, ls_diis,
                                        ld_diis, gnorm_out, delta_out,
                                        gradient_out, is_sd_out, singular_out,
                                        neg_prec_out)
                   : 0;
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_cg_direction(cp2k_mlir_ot_session_t *session,
                              double *gnorm_inout, double *gnorm_old_inout,
                              double *delta_out, double *gradient_inout,
                              int *neg_prec_out) {
  try {
    return session
               ? session->cg_direction(gnorm_inout, gnorm_old_inout, delta_out,
                                       gradient_inout, neg_prec_out)
               : 0;
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_sd_direction(cp2k_mlir_ot_session_t *session, int use_dx,
                              double *gnorm_out, double *delta_out,
                              double *gradient_out, int *neg_prec_out) {
  try {
    return session ? session->sd_direction(use_dx, gnorm_out, delta_out,
                                           gradient_out, neg_prec_out)
                   : 0;
  } catch (...) {
    return 0;
  }
}

void cp2k_mlir_ot_take_step(cp2k_mlir_ot_session_t *session, double ds,
                            int use_dx) {
  try {
    if (session)
      session->take_step(ds, use_dx);
  } catch (...) {
  }
}

int cp2k_mlir_ot_update_orbitals(cp2k_mlir_ot_session_t *session, int ispin) {
  try {
    return session ? session->update_orbitals(ispin) : 0;
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_compute_dm(cp2k_mlir_ot_session_t *session, int ispin,
                            int uniform_occ, double maxocc,
                            const double *occ_numbers, int nblk_loc,
                            const int *row_off, const int *col_off,
                            const int *row_sz, const int *col_sz,
                            double *const *blk_ptrs) {
  if (!session || !g_dm_enabled.enabled())
    return 0;
  try {
    return session->compute_dm(ispin, uniform_occ, maxocc, occ_numbers,
                               nblk_loc, row_off, col_off, row_sz, col_sz,
                               blk_ptrs);
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_sync_c_to_dbcsr(cp2k_mlir_ot_session_t *session, int ispin,
                                 int nblk_loc, const int *row_off,
                                 const int *col_off, const int *row_sz,
                                 const int *col_sz, double *const *blk_ptrs) {
  if (!session || ispin < 0 || ispin >= session->nspin)
    return 0;
  try {
    return session->sync_nk_to_dbcsr(ispin, session->spins[ispin].C.data(),
                                     true, nblk_loc, row_off, col_off, row_sz,
                                     col_sz, blk_ptrs);
  } catch (...) {
    return 0;
  }
}

int cp2k_mlir_ot_sync_hc_to_dbcsr(cp2k_mlir_ot_session_t *session, int ispin,
                                  int nblk_loc, const int *row_off,
                                  const int *col_off, const int *row_sz,
                                  const int *col_sz, double *const *blk_ptrs) {
  if (!session || ispin < 0 || ispin >= session->nspin)
    return 0;
  if (!session->spins[ispin].hc_ever_set)
    return 0;
  try {
    return session->sync_nk_to_dbcsr(ispin, session->spins[ispin].HC.data(),
                                     false, nblk_loc, row_off, col_off, row_sz,
                                     col_sz, blk_ptrs);
  } catch (...) {
    return 0;
  }
}

void cp2k_mlir_ot_eval_p2m_b(int k, const double *evals, double *cosp_b,
                             double *sinp_b) {
  try {
    cp2k::ot::eval_p2m_b_matrices_mlir(k, 0, k, evals, cosp_b, sinp_b);
  } catch (...) {
  }
}

} // extern "C"
