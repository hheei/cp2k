/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Preconditioner Cache & Dense Schulz-Hotelling Update       */
/*----------------------------------------------------------------------------*/
#ifndef OT_PRECONDITIONER_HPP
#define OT_PRECONDITIONER_HPP

#include "cp2k_ot_c_api.h"
#include "ot_distributed_ops.hpp"

#include <vector>

struct cp2k_mlir_ot_precond {
  cp2k::ot::RowPartition part;
  int kind = CP2K_MLIR_OT_PRECOND_NONE;
  cp2k::ot::RowSlabOp op_main;  /* P_inv (SINGLE) or V (ALL) */
  cp2k::ot::RowSlabOp op_trans; /* V^T (ALL only) */
  std::vector<double> full_evals;
  std::vector<double> occ_evals;
  double energy_gap = 0.2;

  void apply(int k, const double *x_loc, double *x_full_buf,
             const std::vector<int> &rcounts, const std::vector<int> &rdispls,
             double *y_loc);
};

namespace cp2k::ot {

int precond_import(cp2k_mlir_ot_precond_t **handle, int f_comm, int kind,
                   int n_blk_rows, const int *row_blk_size, int n_ao,
                   int is_sym, int nblk_loc, const int *row_blk,
                   const int *col_blk, const int *row_off, const int *col_off,
                   const int *row_sz, const int *col_sz,
                   const double *const *blk_ptrs, const double *full_evals,
                   int n_occ, const double *occ_evals, double energy_gap);

int hotelling_update(cp2k_mlir_ot_precond_t **handle, int f_comm,
                     int n_blk_rows, const int *row_blk_size, int n_ao,
                     int use_guess, double norm_convergence, int a_is_sym,
                     int a_nblk_loc, const int *a_row_blk, const int *a_col_blk,
                     const int *a_row_off, const int *a_col_off,
                     const int *a_row_sz, const int *a_col_sz,
                     const double *const *a_blk_ptrs, int x_is_sym,
                     int x_nblk_loc, const int *x_row_blk, const int *x_col_blk,
                     const int *x_row_off, const int *x_col_off,
                     const int *x_row_sz, const int *x_col_sz,
                     double *const *x_blk_ptrs);

} // namespace cp2k::ot

#endif /* OT_PRECONDITIONER_HPP */
