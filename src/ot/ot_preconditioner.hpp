/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Read-Only Preconditioner Import & Application              */
/*----------------------------------------------------------------------------*/
#ifndef OT_PRECONDITIONER_HPP
#define OT_PRECONDITIONER_HPP

#include "cp2k_ot_c_api.h"
#include "ot_distributed_ops.hpp"

#include <cstdint>
#include <vector>

struct cp2k_mlir_ot_precond {
  cp2k::ot::RowPartition part;
  int kind = CP2K_MLIR_OT_PRECOND_NONE;
  /* Process-wide unique content version: bumped on every successful import so
   * sessions holding this (stable) handle invalidate derived projections. */
  uint64_t generation = 0;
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

/* Collective read-only import of a CP2K-built (ScaLAPACK/DBCSR) preconditioner
 * into 1D row-slab operators. The preconditioner kind and every allocation
 * stage are agreed via allreduce_land before the next exchange; the
 * replacement is staged in a fresh object and published only after all ranks
 * succeed. An existing *handle keeps its identity (sessions may hold it): its
 * contents are swapped in place and its generation bumped. On failure *handle
 * is left untouched and every rank returns 0. */
int precond_import(cp2k_mlir_ot_precond_t **handle, int f_comm, int kind,
                   int n_blk_rows, const int *row_blk_size, int n_ao,
                   int is_sym, int nblk_loc, const int *row_blk,
                   const int *col_blk, const int *row_off, const int *col_off,
                   const int *row_sz, const int *col_sz,
                   const double *const *blk_ptrs, const double *full_evals,
                   int n_occ, const double *occ_evals, double energy_gap);
} // namespace cp2k::ot

#endif /* OT_PRECONDITIONER_HPP */
