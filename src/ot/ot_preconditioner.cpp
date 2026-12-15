/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Preconditioner Cache & Dense Schulz-Hotelling Update       */
/*----------------------------------------------------------------------------*/
#include "ot_preconditioner.hpp"
#include "ot_linalg_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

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

using cp2k::hpc::AlignedBuf;

int precond_import(
    cp2k_mlir_ot_precond_t **handle, int f_comm, int kind,
    int n_blk_rows, const int *row_blk_size, int n_ao, int is_sym,
    int nblk_loc, const int *row_blk, const int *col_blk,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, const double *const *blk_ptrs,
    const double *full_evals, int n_occ, const double *occ_evals,
    double energy_gap) {
  if (!handle || n_ao <= 0 || n_blk_rows <= 0) return 0;
  if (kind != CP2K_MLIR_OT_PRECOND_SINGLE && kind != CP2K_MLIR_OT_PRECOND_ALL) {
    cp2k_mlir_ot_precond_destroy(handle);
    return 0;
  }
  auto *pc = *handle;
  if (!pc || pc->part.n_ao != n_ao || pc->part.n_blk_rows != n_blk_rows) {
    delete pc;
    pc = new cp2k_mlir_ot_precond();
    pc->part.init(f_comm, n_blk_rows, row_blk_size, n_ao);
    *handle = pc;
  }
  pc->kind = kind;
  if (!pc->op_main.import_dbcsr(pc->part, is_sym, 0, 0, nblk_loc, row_blk,
                                col_blk, row_off, col_off, row_sz, col_sz,
                                blk_ptrs, nullptr, /*keep_plan=*/false)) {
    return 0;
  }
  if (kind == CP2K_MLIR_OT_PRECOND_ALL) {
    if (!full_evals || !occ_evals || n_occ <= 0) return 0;
    if (!pc->op_trans.import_dbcsr(pc->part, is_sym, 1, 0, nblk_loc, row_blk,
                                   col_blk, row_off, col_off, row_sz, col_sz,
                                   blk_ptrs, nullptr, /*keep_plan=*/false)) {
      return 0;
    }
    pc->full_evals.assign(full_evals, full_evals + n_ao);
    pc->occ_evals.assign(occ_evals, occ_evals + n_occ);
    pc->energy_gap = energy_gap;
  } else {
    pc->op_trans.reset();
    std::vector<double>().swap(pc->full_evals);
    std::vector<double>().swap(pc->occ_evals);
  }
  return 1;
}

int hotelling_update(
    cp2k_mlir_ot_precond_t **handle, int f_comm,
    int n_blk_rows, const int *row_blk_size, int n_ao,
    int use_guess, double norm_convergence,
    int a_is_sym, int a_nblk_loc, const int *a_row_blk, const int *a_col_blk,
    const int *a_row_off, const int *a_col_off, const int *a_row_sz,
    const int *a_col_sz, const double *const *a_blk_ptrs,
    int x_is_sym, int x_nblk_loc, const int *x_row_blk, const int *x_col_blk,
    const int *x_row_off, const int *x_col_off, const int *x_row_sz,
    const int *x_col_sz, double *const *x_blk_ptrs) {
  if (!handle || n_ao <= 0 || n_ao > 12288) return 0;

  RowPartition part;
  part.init(f_comm, n_blk_rows, row_blk_size, n_ao);
  const size_t loc_elems =
      static_cast<size_t>(part.my_nrows) * static_cast<size_t>(n_ao);
  if (loc_elems > 32ULL * 1024ULL * 1024ULL) return 0;

  RowSlabOp A_op;
  if (!A_op.import_dbcsr(part, a_is_sym, 0, 1, a_nblk_loc, a_row_blk, a_col_blk,
                         a_row_off, a_col_off, a_row_sz, a_col_sz, a_blk_ptrs,
                         nullptr, /*keep_plan=*/false)) {
    return 0;
  }

  auto *pc = *handle;
  const int cached_ok_loc =
      (use_guess && pc && pc->kind == CP2K_MLIR_OT_PRECOND_SINGLE &&
       pc->op_main.valid && pc->op_main.is_dense && pc->part.n_ao == n_ao &&
       pc->part.my_nrows == part.my_nrows)
          ? 1
          : 0;
  const int use_cached_pc = part.mpi.allreduce_land(cached_ok_loc);
  const int any_x_blk = part.mpi.allreduce_lor(x_nblk_loc > 0 ? 1 : 0);

  AlignedBuf<double> X_loc;
  if (use_cached_pc) {
    X_loc = std::move(pc->op_main.dense_vals);
    pc->op_main.valid = false;
  } else if (use_guess && any_x_blk) {
    RowSlabOp X_imp;
    if (!X_imp.import_dbcsr(
            part, x_is_sym, 0, 1, x_nblk_loc, x_row_blk, x_col_blk, x_row_off,
            x_col_off, x_row_sz, x_col_sz,
            reinterpret_cast<const double *const *>(x_blk_ptrs), nullptr,
            /*keep_plan=*/false)) {
      return 0;
    }
    X_loc = std::move(X_imp.dense_vals);
  } else {
    X_loc.allocate(std::max<size_t>(loc_elems, 1), /*zero=*/true);
    for (int i = 0; i < part.my_nrows; ++i) {
      X_loc[static_cast<size_t>(i) * n_ao + (part.my_row0 + i)] = 1.0;
    }
  }

  AlignedBuf<double> T_loc(std::max<size_t>(loc_elems, 1));
  AlignedBuf<double> tmp2_loc(std::max<size_t>(loc_elems, 1));
  AlignedBuf<double> ring_buf;

  ring_dense_matmul(part, X_loc.data(), A_op.dense_vals.data(), T_loc.data(),
                    ring_buf);

  double max_ev = 0.0, min_ev = 0.0;
  if (!arnoldi_extremal_1d(part, T_loc.data(), max_ev, min_ev)) return 0;
  const double scalingf = 1.9 / (max_ev + min_ev);
  if (!std::isfinite(scalingf) || scalingf <= 0.0) return 0;

  double *tl = T_loc.data();
  double *xl = X_loc.data();
#pragma omp parallel for schedule(static) if (loc_elems >= 16384)
  for (size_t i = 0; i < loc_elems; ++i) {
    tl[i] *= scalingf;
    xl[i] *= scalingf;
  }
  min_ev *= scalingf;

  bool converged = false;
  for (int iter = 0; iter < 50; ++iter) {
    ring_dense_matmul(part, tl, xl, tmp2_loc.data(), ring_buf);
    mlir_axpy(loc_elems, 2.0, xl, -1.0, tmp2_loc.data());
    min_ev = min_ev * (2.0 - min_ev);
    if (std::abs(min_ev - 1.0) < norm_convergence) {
      converged = true;
      break;
    }
    const double accel = 2.0 / (min_ev + 1.0);
    min_ev *= accel;
#pragma omp parallel for schedule(static) if (loc_elems >= 16384)
    for (size_t i = 0; i < loc_elems; ++i) xl[i] *= accel;
    ring_dense_matmul(part, xl, A_op.dense_vals.data(), tl, ring_buf);
  }
  if (!converged) return 0;

  /* Release all iteration slabs before symmetrization and DBCSR scatter-back. */
  A_op.reset();
  T_loc.reset();
  tmp2_loc.reset();
  ring_buf.reset();

  symmetrize_1d_row_slab(part, xl);

  if (!pc || pc->part.n_ao != n_ao || pc->part.n_blk_rows != n_blk_rows) {
    delete pc;
    pc = new cp2k_mlir_ot_precond();
    pc->part = part;
    *handle = pc;
  }
  pc->kind = CP2K_MLIR_OT_PRECOND_SINGLE;
  pc->op_trans.reset();
  std::vector<double>().swap(pc->full_evals);
  std::vector<double>().swap(pc->occ_evals);
  pc->op_main.reset();
  pc->op_main.valid = true;
  pc->op_main.is_dense = true;
  pc->op_main.dense_vals = std::move(X_loc);

  if (any_x_blk) {
    scatter_slab_to_dbcsr_blocks(part, pc->op_main.dense_vals.data(),
                                 x_nblk_loc, x_row_blk, x_row_off, x_col_off,
                                 x_row_sz, x_col_sz, x_blk_ptrs);
  }
  return 1;
}

} // namespace cp2k::ot
