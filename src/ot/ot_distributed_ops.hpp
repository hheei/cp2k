/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Distributed 1D Row-Slab Matrix Operators & Communication   */
/*  Decoupled from OT physics: partitioning, DBCSR import/scatter, adaptive   */
/*  dense/BSR SpMM, ring-pipelined dense GEMM, symmetrization, and Arnoldi.   */
/*----------------------------------------------------------------------------*/
#ifndef OT_DISTRIBUTED_OPS_HPP
#define OT_DISTRIBUTED_OPS_HPP

#include "../common/cp2k_hpc_mpi.hpp"
#include "../common/cp2k_hpc_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cp2k::ot {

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

/* Exact norms of residual R = I - T for distributed 1D row-slab T. */
struct ResidualNorms {
  double frob = 0.0;     /* ||I - T||_F */
  double inf_norm = 0.0; /* ||I - T||_inf = max_i sum_j |R_ij| */
  double one_norm = 0.0; /* ||I - T||_1   = max_j sum_i |R_ij| */
  double max_elem = 0.0; /* max_{i,j} |R_ij| */
  double cert_spectral_ub =
      0.0; /* min(||R||_F, sqrt(||R||_1 ||R||_inf)) >= ||R||_2 */
};

/* Certified extremal spectrum summary from distributed 1D Arnoldi on T. */
struct ArnoldiSpectrum {
  double min_ev = 0.0;    /* min Re(theta_i) */
  double max_ev = 0.0;    /* max Re(theta_i) */
  double max_ev_ub = 0.0; /* certified upper bound <= min(||T||_inf, ||T||_F) */
  double max_imag = 0.0;  /* max |Im(theta_i)| */
  double max_ritz_res =
      0.0; /* ||T u_max - theta_max u_max||_2 = h_{m+1,m}|e_m^T y| */
  double min_ritz_res = 0.0; /* ||T u_min - theta_min u_min||_2 */
  double inf_norm = 0.0;     /* ||T||_inf */
  double frob_norm = 0.0;    /* ||T||_F */
  int steps = 0;
  bool valid = false;
};

/* Ring-pipelined 1D row-slab dense matmul: C_loc = A_loc @ B_loc. */
bool ring_dense_matmul(const RowPartition &part, const double *a_loc,
                       const double *b_loc, double *c_loc,
                       cp2k::hpc::AlignedBuf<double> &ring_buf);

/* Compute exact unconditional norms of residual R = I - T in one pass. */
ResidualNorms residual_norms_1d(const RowPartition &part, const double *t_loc);

/* Symmetrize 1D row-slab dense matrix: X_loc <- 0.5 * (X_loc + X_loc^T). */
bool symmetrize_1d_row_slab(const RowPartition &part, double *x_loc);

/* Distributed Arnoldi extremal eigenvalue estimator with Ritz residual bounds.
 */
ArnoldiSpectrum arnoldi_extremal_1d(const RowPartition &part,
                                    const double *t_loc);

/* Distributed 1D row-slab exact SPD Cholesky inversion: X_loc = A^{-1}.
 * Overwrites a_loc in place with L^{-1}; returns false if A is not SPD. */
bool cholesky_invert_1d(const RowPartition &part, double *a_loc, double *x_loc);

/* Import rectangular [N_ao x k] DBCSR local blocks into 1D row-slab dst_loc. */
bool import_nk_from_dbcsr(const RowPartition &part, int k, int nblk_loc,
                          const int *row_off, const int *col_off,
                          const int *row_sz, const int *col_sz,
                          const double *const *blk_ptrs, double *dst_loc);

/* Scatter 1D row-slab dense [my_nrows x N_ao] matrix back into DBCSR blocks. */
bool scatter_slab_to_dbcsr_blocks(const RowPartition &part, const double *xl,
                                  int x_nblk_loc, const int *x_row_blk,
                                  const int *x_row_off, const int *x_col_off,
                                  const int *x_row_sz, const int *x_col_sz,
                                  double *const *x_blk_ptrs);

} // namespace cp2k::ot

#endif /* OT_DISTRIBUTED_OPS_HPP */
