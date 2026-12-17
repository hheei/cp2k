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

namespace {
cp2k::hpc::CachedEnvFlag g_dm_enabled{"CP2K_HPC_OT_DM", 1};
} // namespace

extern "C" {

void cp2k_hpc_ot_precond_destroy(cp2k_hpc_ot_precond_t **handle) {
  if (handle && *handle) {
    delete *handle;
    *handle = nullptr;
  }
}

int cp2k_hpc_ot_precond_import(
    cp2k_hpc_ot_precond_t **handle, int f_comm, int kind, int n_blk_rows,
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

cp2k_hpc_ot_session_t *cp2k_hpc_ot_session_create(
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
  if (static_cast<size_t>(n_ao) * k_max > 32ULL * 1024ULL * 1024ULL ||
      diis_m < 0)
    return nullptr;

  /* All argument checks above use replicated inputs, so every rank reaches
   * this point together; allocation success is agreed before publication. */
  cp2k::hpc::MpiComm comm;
  comm.init(f_comm);
  std::unique_ptr<cp2k_hpc_ot_session> sess;
  int ok = 1;
  try {
    sess = std::make_unique<cp2k_hpc_ot_session>();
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
    sess->dm_resident = g_dm_enabled.enabled();
    const bool use_dx = (ot_method_id == 1 || ot_method_id == 2);
    const bool use_gx_old = (ot_method_id == 1);
    if (!sess->full_buf.allocate(static_cast<size_t>(n_ao) * k_max)) {
      ok = 0;
    } else {
      sess->spins.resize(static_cast<size_t>(nspin));
      for (int s = 0; s < nspin && ok; ++s) {
        if (!sess->spins[s].allocate(sess->part, k_per_spin[s], sess->diis_m,
                                     use_dx, use_gx_old))
          ok = 0;
      }
      if (ok && !sess->allocate_scratch())
        ok = 0;
    }
  } catch (...) {
    ok = 0;
  }
  if (!comm.allreduce_land(ok))
    return nullptr;
  /* Resident DM strips exist only where enabled: agree on the common mode. */
  sess->dm_resident = (comm.allreduce_land(sess->dm_resident ? 1 : 0) != 0);
  return sess.release();
}

void cp2k_hpc_ot_session_destroy(cp2k_hpc_ot_session_t **session) {
  if (session && *session) {
    delete *session;
    *session = nullptr;
  }
}

int cp2k_hpc_ot_session_set_s(cp2k_hpc_ot_session_t *session, int is_sym,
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

int cp2k_hpc_ot_session_init_spin(cp2k_hpc_ot_session_t *session, int ispin,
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

void cp2k_hpc_ot_session_set_precond(cp2k_hpc_ot_session_t *session,
                                      int ispin,
                                      cp2k_hpc_ot_precond_t *precond) {
  if (session)
    session->set_precond(ispin, precond);
}

void cp2k_hpc_ot_session_set_active(cp2k_hpc_ot_session_t *session,
                                     int active) {
  if (session)
    session->active = (active != 0);
}

int cp2k_hpc_ot_session_is_active(const cp2k_hpc_ot_session_t *session) {
  return (session && session->active) ? 1 : 0;
}

int cp2k_hpc_ot_session_dm_resident(const cp2k_hpc_ot_session_t *session) {
  return (session && session->dm_resident) ? 1 : 0;
}

int cp2k_hpc_ot_calc_hc(cp2k_hpc_ot_session_t *session, int ispin, int is_sym,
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

int cp2k_hpc_ot_import_hc(cp2k_hpc_ot_session_t *session, int ispin,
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

int cp2k_hpc_ot_is_hc_ready(const cp2k_hpc_ot_session_t *session, int ispin) {
  if (!session || ispin < 0 || ispin >= session->nspin)
    return 0;
  return session->spins[ispin].hc_ready ? 1 : 0;
}

int cp2k_hpc_ot_compute_derivative(cp2k_hpc_ot_session_t *session, int ispin,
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

int cp2k_hpc_ot_diis_step(cp2k_hpc_ot_session_t *session,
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

int cp2k_hpc_ot_cg_direction(cp2k_hpc_ot_session_t *session,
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

int cp2k_hpc_ot_sd_direction(cp2k_hpc_ot_session_t *session, int use_dx,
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

void cp2k_hpc_ot_take_step(cp2k_hpc_ot_session_t *session, double ds,
                            int use_dx) {
  if (session)
    session->take_step(ds, use_dx);
}

int cp2k_hpc_ot_update_orbitals(cp2k_hpc_ot_session_t *session, int ispin) {
  try {
    return session ? session->update_orbitals(ispin) : 0;
  } catch (...) {
    return 0;
  }
}

int cp2k_hpc_ot_compute_dm(cp2k_hpc_ot_session_t *session, int ispin,
                            int uniform_occ, double maxocc,
                            const double *occ_numbers, int nblk_loc,
                            const int *row_off, const int *col_off,
                            const int *row_sz, const int *col_sz,
                            double *const *blk_ptrs) {
  if (!session)
    return 0;
  try {
    return session->compute_dm(ispin, uniform_occ, maxocc, occ_numbers,
                               nblk_loc, row_off, col_off, row_sz, col_sz,
                               blk_ptrs);
  } catch (...) {
    return 0;
  }
}

int cp2k_hpc_ot_sync_c_to_dbcsr(cp2k_hpc_ot_session_t *session, int ispin,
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

int cp2k_hpc_ot_sync_hc_to_dbcsr(cp2k_hpc_ot_session_t *session, int ispin,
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

int cp2k_hpc_ot_eval_p2m_b(int k, const double *evals, double *cosp_b,
                            double *sinp_b, double *work) {
  if (k <= 0 || !evals || !cosp_b || !sinp_b || !work)
    return 0;
  cp2k::ot::eval_p2m_b_matrices_hpc(k, 0, k, evals, cosp_b, sinp_b, work);
  return 1;
}

int cp2k_hpc_ot_taylor_order(double max_eval_ub, double eps_taylor,
                              int max_taylor, int *taylor_order) {
  const int ord = cp2k::ot::taylor_order_for_bound(max_eval_ub, eps_taylor,
                                                   max_taylor);
  if (taylor_order)
    *taylor_order = ord;
  return (max_taylor >= 0 && ord <= max_taylor) ? 1 : 0;
}

} // extern "C"
