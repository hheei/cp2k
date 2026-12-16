/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Read-Only Preconditioner Import & Application              */
/*----------------------------------------------------------------------------*/
#include "ot_preconditioner.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <utility>

namespace {
std::atomic<uint64_t> g_precond_generation{0};
} // namespace

void cp2k_mlir_ot_precond::apply(int k, const double *x_loc, double *x_full_buf,
                                 const std::vector<int> &rcounts,
                                 const std::vector<int> &rdispls,
                                 double *y_loc) {
  if (kind == CP2K_MLIR_OT_PRECOND_SINGLE) {
    part.mpi.allgatherv_double(x_loc, part.my_nrows * k, x_full_buf,
                               rcounts.data(), rdispls.data());
    op_main.multiply(part, k, x_full_buf, y_loc);
  } else if (kind == CP2K_MLIR_OT_PRECOND_ALL) {
    const int my_m = part.my_nrows;
    part.mpi.allgatherv_double(x_loc, my_m * k, x_full_buf, rcounts.data(),
                               rdispls.data());
    op_trans.multiply(part, k, x_full_buf, y_loc);
    const int r0 = part.my_row0;
    const double gap = energy_gap;
    const double *fe = full_evals.data();
    const double *oe = occ_evals.data();
    const int n_occ = static_cast<int>(occ_evals.size());
#pragma omp parallel for schedule(static) if (my_m >= 32)
    for (int i = 0; i < my_m; ++i) {
      const double ei = fe[r0 + i];
      double *row = y_loc + static_cast<size_t>(i) * k;
      for (int j = 0; j < k; ++j) {
        const double oj = (j < n_occ) ? oe[j] : oe[n_occ - 1];
        row[j] /= std::max(gap, ei - oj);
      }
    }
    part.mpi.allgatherv_double(y_loc, my_m * k, x_full_buf, rcounts.data(),
                               rdispls.data());
    op_main.multiply(part, k, x_full_buf, y_loc);
  }
}

namespace cp2k::ot {

int precond_import(cp2k_mlir_ot_precond_t **handle, int f_comm, int kind,
                   int n_blk_rows, const int *row_blk_size, int n_ao,
                   int is_sym, int nblk_loc, const int *row_blk,
                   const int *col_blk, const int *row_off, const int *col_off,
                   const int *row_sz, const int *col_sz,
                   const double *const *blk_ptrs, const double *full_evals,
                   int n_occ, const double *occ_evals, double energy_gap) {
  cp2k::hpc::MpiComm comm;
  comm.init(f_comm);

  /* Stage 0: agree the kind before any kind-dependent collective (the ALL
   * branch runs an extra transpose import), then validate replicated args. */
  const int all_single =
      comm.allreduce_land(kind == CP2K_MLIR_OT_PRECOND_SINGLE ? 1 : 0);
  const int all_all = comm.allreduce_land(kind == CP2K_MLIR_OT_PRECOND_ALL ? 1 : 0);
  if (all_single == all_all) /* mixed or unsupported kinds across ranks */
    return 0;
  const bool is_all = (all_all != 0);
  const int args_ok = (handle && n_ao > 0 && n_blk_rows > 0 && row_blk_size &&
                       (!is_all || (full_evals && occ_evals && n_occ > 0)))
                          ? 1
                          : 0;
  if (!comm.allreduce_land(args_ok))
    return 0;

  /* Stage 1: stage the replacement handle and its replicated metadata. */
  std::unique_ptr<cp2k_mlir_ot_precond> new_pc;
  int ok = 1;
  try {
    new_pc = std::make_unique<cp2k_mlir_ot_precond>();
    new_pc->part.init(f_comm, n_blk_rows, row_blk_size, n_ao);
    if (is_all) {
      new_pc->full_evals.assign(full_evals, full_evals + n_ao);
      new_pc->occ_evals.assign(occ_evals, occ_evals + n_occ);
      new_pc->energy_gap = energy_gap;
    }
  } catch (...) {
    ok = 0;
  }
  if (!comm.allreduce_land(ok))
    return 0;

  /* Stage 2/3: collective-validated operator imports (agreed results). */
  cp2k_mlir_ot_precond &pc = *new_pc;
  if (!pc.op_main.import_dbcsr(pc.part, is_sym, 0, 0, nblk_loc, row_blk,
                               col_blk, row_off, col_off, row_sz, col_sz,
                               blk_ptrs, nullptr, /*keep_plan=*/false))
    return 0;
  if (is_all &&
      !pc.op_trans.import_dbcsr(pc.part, is_sym, 1, 0, nblk_loc, row_blk,
                                col_blk, row_off, col_off, row_sz, col_sz,
                                blk_ptrs, nullptr, /*keep_plan=*/false))
    return 0;
  pc.kind = is_all ? CP2K_MLIR_OT_PRECOND_ALL : CP2K_MLIR_OT_PRECOND_SINGLE;
  pc.generation =
      g_precond_generation.fetch_add(1, std::memory_order_relaxed) + 1;

  /* Publish: every rank succeeded. Keep a live handle's identity (attached
   * sessions point at it) and swap the new contents in; the old contents are
   * released with new_pc. Only a null handle receives a fresh object. */
  if (*handle) {
    std::swap(**handle, pc);
  } else {
    *handle = new_pc.release();
  }
  return 1;
}

} // namespace cp2k::ot
