/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Distributed 1D Row-Slab Matrix Operators & Communication   */
/*  Decoupled from OT physics: block-aligned 1D row partitioning, collective- */
/*  validated DBCSR import, and adaptive dense/BSR SpMM. Dense N x N inverses */
/*  are built by CP2K's ScaLAPACK/DBCSR solvers and only imported read-only.  */
/*----------------------------------------------------------------------------*/
#ifndef OT_DISTRIBUTED_OPS_HPP
#define OT_DISTRIBUTED_OPS_HPP

#include "../common/cp2k_hpc_mpi.hpp"
#include "../common/cp2k_hpc_runtime.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cp2k::ot {

/* Checked non-negative int64 count arithmetic for heap and MPI sizing: block
 * metadata counts (4 ints per block) overflow int32 beyond 2^29 blocks. */
inline bool checked_mul(int64_t a, int64_t b, int64_t &out) noexcept {
  return !__builtin_mul_overflow(a, b, &out) && out >= 0;
}
inline bool checked_add(int64_t a, int64_t b, int64_t &out) noexcept {
  return !__builtin_add_overflow(a, b, &out) && out >= 0;
}
inline bool fits_mpi_count(int64_t v) noexcept {
  return v >= 0 && v <= static_cast<int64_t>(INT_MAX);
}

/* 1D block-row partition aligned to DBCSR atom-block boundaries. */
struct RowPartition {
  cp2k::hpc::MpiComm mpi;
  int n_blk_rows = 0;
  int n_ao = 0;
  std::vector<int> blk_size;
  std::vector<int> blk_off;
  std::vector<int> blk_owner;
  std::vector<int> rank_blk_start;
  std::vector<int> rank_blk_end;
  std::vector<int> rank_row_disp;
  std::vector<int> rank_row_count;
  int my_row0 = 0;
  int my_nrows = 0;
  int my_blk0 = 0;
  int my_nblks = 0;

  void init(int f_comm, int nbr, const int *rbs, int nao);
  int owner_of_row(int row_idx) const;
  void build_allgatherv_counts(int k, std::vector<int> &counts,
                               std::vector<int> &displs) const;
};

/* Reusable transient MPI buffer workspace for DBCSR -> RowSlabOp imports. */
struct ImportScratch {
  cp2k::hpc::AlignedBuf<double> send_buf{cp2k::hpc::MemTag::OtTemp};
  cp2k::hpc::AlignedBuf<double> recv_buf{cp2k::hpc::MemTag::OtTemp};

  void reset() noexcept {
    send_buf.reset();
    recv_buf.reset();
  }
};

/* Persistent 1D row-slab operator (adaptive dense GEMM vs merged-run BSR). */
struct RowSlabOp {
  struct SendItem {
    int src_blk_idx;
    int rs, cs;
    int transpose_to_rm;
    int send_off;
  };
  struct RecvItem {
    int ro_loc;
    int co;
    int rs, cs;
    int recv_off;
    size_t dst_val_off;
    int dst_run_stride;
  };
  struct BsrRun {
    int ro_loc;
    int rs;
    int co_start;
    int k_run;
    size_t val_off;
  };

  bool valid = false;
  bool is_dense = false;
  bool cached_is_sym = false;
  bool cached_transpose = false;
  int cached_nblk = -1;
  uint64_t cached_hash = 0;
  size_t total_val_send = 0;
  size_t total_val_recv = 0;

  std::vector<int> send_counts, send_displs;
  std::vector<int> recv_counts, recv_displs;
  std::vector<SendItem> send_items;
  std::vector<RecvItem> recv_items;

  cp2k::hpc::AlignedBuf<double> dense_vals{cp2k::hpc::MemTag::OtPersistent};
  std::vector<int> row_run_ptr;
  std::vector<BsrRun> bsr_runs;
  cp2k::hpc::AlignedBuf<double> bsr_vals{cp2k::hpc::MemTag::OtPersistent};

  static uint64_t hash_pattern(int is_sym, int transpose_in, int nblk,
                               const int *rb, const int *cb);

  void release_import_plan() noexcept;
  void reset() noexcept;

  /* Collective: every rank returns the same value. Rank-local allocation or
   * count-overflow failures are agreed via allreduce_land before any MPI
   * exchange, so no rank can skip a collective its peers entered. */
  bool import_dbcsr(const RowPartition &part, int is_sym, int transpose_in,
                    int force_dense, int nblk_loc, const int *row_blk,
                    const int *col_blk, const int *row_off, const int *col_off,
                    const int *row_sz, const int *col_sz,
                    const double *const *blk_ptrs,
                    ImportScratch *scratch = nullptr, bool keep_plan = true);

  /* Y_loc[my_nrows x k] = Op @ X_full[n_ao x k] (both row-major). */
  void multiply(const RowPartition &part, int k, const double *x_full,
                double *y_loc) const;
};

/* Import rectangular [N_ao x k] DBCSR local blocks into 1D row-slab dst_loc.
 * Collective with the same agreed-failure contract as import_dbcsr. */
bool import_nk_from_dbcsr(const RowPartition &part, int k, int nblk_loc,
                          const int *row_off, const int *col_off,
                          const int *row_sz, const int *col_sz,
                          const double *const *blk_ptrs, double *dst_loc);

} // namespace cp2k::ot

#endif /* OT_DISTRIBUTED_OPS_HPP */
