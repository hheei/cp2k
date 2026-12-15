/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 6 (SCF / OT / Preconditioner) Modern C++20 Engine*/
/*  Persistent 1D block-row dense/BSR operators, zero-copy MPI_Allgatherv,    */
/*  replicated k x k LAPACK/BLAS3, zero-MPI DM blocks, ring-pipelined dense   */
/*  Hotelling inverse update, and AOT MLIR fused OT-DIIS / CG / sincf kernels.*/
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_ot.h"
#include "cp2k_mlir_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#ifdef __parallel
#ifndef OMPI_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#endif
#ifndef MPICH_SKIP_MPICXX
#define MPICH_SKIP_MPICXX 1
#endif
#include <mpi.h>
#endif

namespace {

using cp2k::mlir::AlignedBuf;

inline int omp_max_threads_safe() noexcept {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

template <class Int>
inline void omp_chunk_bounds(Int n, Int &lo, Int &hi) noexcept {
#ifdef _OPENMP
  const auto [b, e] =
      cp2k::mlir::chunk_bounds(static_cast<int64_t>(n), omp_get_thread_num(),
                               omp_get_num_threads());
  lo = static_cast<Int>(b);
  hi = static_cast<Int>(e);
#else
  lo = 0;
  hi = n;
#endif
}

/*----------------------------------------------------------------------------*/
/* External Fortran-ABI BLAS / LAPACK + Weak OpenBLAS Thread Guard            */
/*----------------------------------------------------------------------------*/
extern "C" {
void dgemm_(const char *transa, const char *transb, const int *m, const int *n,
            const int *k, const double *alpha, const double *a, const int *lda,
            const double *b, const int *ldb, const double *beta, double *c,
            const int *ldc);
void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy);
void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a,
             const int *lda, double *w, double *work, const int *lwork,
             int *iwork, const int *liwork, int *info);
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda,
             int *info);
void dpotri_(const char *uplo, const int *n, double *a, const int *lda,
             int *info);
void dgesv_(const int *n, const int *nrhs, double *a, const int *lda,
            int *ipiv, double *b, const int *ldb, int *info);
void dgeev_(const char *jobvl, const char *jobvr, const int *n, double *a,
            const int *lda, double *wr, double *wi, double *vl, const int *ldvl,
            double *vr, const int *ldvr, double *work, const int *lwork,
            int *info);

int openblas_get_parallel(void) __attribute__((weak));
int openblas_get_num_threads(void) __attribute__((weak));
void openblas_set_num_threads(int num_threads) __attribute__((weak));

/* AOT MLIR Region 6 Kernels (ot_kernels_mlir.o) */
void ot_diis_comb_dot_m1_tile64(const double *, const double *, double,
                                const double *, double *, double *);
void ot_diis_comb_dot_m2_tile64(const double *, const double *, const double *,
                                const double *, double, double, const double *,
                                double *, double *);
void ot_diis_comb_dot_m3_tile64(const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                double, double, double, const double *,
                                double *, double *);
void ot_diis_comb_dot_m4_tile64(const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                const double *, const double *, double, double,
                                double, double, const double *, double *,
                                double *);
void ot_diis_comb_dot_m5_tile64(const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                const double *, double, double, double, double,
                                double, const double *, double *, double *);
void ot_diis_comb_dot_m6_tile64(const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                double, double, double, double, double, double,
                                const double *, double *, double *);
void ot_diis_comb_dot_m7_tile64(const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                const double *, const double *, const double *,
                                const double *, const double *, double, double,
                                double, double, double, double, double,
                                const double *, double *, double *);
void ot_scale_dot_tile64(const double *gx, const double *y_in, double alpha,
                         double *y_out, double *dot_acc);
void ot_cg_dx_dot_tile64(const double *gx, const double *dx_in, double beta,
                         double *dx_out, double *dot_acc);
void ot_axpy_tile64(const double *x, double alpha, double beta, double *y);
void ot_diag_combine_b_tile64(const double *ox, const double *sinp_b,
                              const double *oc, const double *cosp_b,
                              double *out);
void ot_p2m_b_row_tile64(double si, double sinc_i, double sh_i, double ch_i,
                         const double *sj, const double *sinc_j,
                         const double *sh_j, const double *ch_j,
                         double *cosp_b_out, double *sinp_b_out);
}

struct OpenBlasSingleThreadGuard {
  int prev = -1;
  OpenBlasSingleThreadGuard() {
    if (openblas_get_parallel && openblas_get_num_threads &&
        openblas_set_num_threads && openblas_get_parallel() == 1) {
      int cur = openblas_get_num_threads();
      if (cur > 1) {
        prev = cur;
        openblas_set_num_threads(1);
      }
    }
  }
  ~OpenBlasSingleThreadGuard() {
    if (prev > 0 && openblas_set_num_threads) {
      openblas_set_num_threads(prev);
    }
  }
  OpenBlasSingleThreadGuard(const OpenBlasSingleThreadGuard &) = delete;
  OpenBlasSingleThreadGuard &operator=(const OpenBlasSingleThreadGuard &) = delete;
};

/*----------------------------------------------------------------------------*/
/* Runtime Toggles                                                            */
/*----------------------------------------------------------------------------*/
std::atomic<int> g_ot_enabled{-1};
std::atomic<int> g_hotelling_enabled{-1};
std::atomic<int> g_dm_enabled{-1};

inline int cached_toggle(std::atomic<int> &slot, const char *name, int def) {
  int v = slot.load(std::memory_order_relaxed);
  if (v < 0) {
    v = cp2k::mlir::parse_env_int(name, def) ? 1 : 0;
    slot.store(v, std::memory_order_relaxed);
  }
  return v;
}

/*----------------------------------------------------------------------------*/
/* MPI Abstraction (Zero-Overhead Serial Fallback when !__parallel)           */
/*----------------------------------------------------------------------------*/
struct CommWrap {
#ifdef __parallel
  MPI_Comm comm = MPI_COMM_SELF;
#endif
  int nprocs = 1;
  int myrank = 0;

  void init(int f_comm) {
#ifdef __parallel
    comm = MPI_Comm_f2c(static_cast<MPI_Fint>(f_comm));
    MPI_Comm_size(comm, &nprocs);
    MPI_Comm_rank(comm, &myrank);
#else
    (void)f_comm;
    nprocs = 1;
    myrank = 0;
#endif
  }

  void allreduce_sum(double *buf, int count) const {
#ifdef __parallel
    if (nprocs > 1 && count > 0) {
      MPI_Allreduce(MPI_IN_PLACE, buf, count, MPI_DOUBLE, MPI_SUM, comm);
    }
#else
    (void)buf;
    (void)count;
#endif
  }

  void reduce_sum_root0(const double *sendbuf, double *recvbuf,
                        int count) const {
#ifdef __parallel
    if (nprocs > 1 && count > 0) {
      MPI_Reduce(sendbuf, recvbuf, count, MPI_DOUBLE, MPI_SUM, 0, comm);
    } else if (count > 0 && sendbuf != recvbuf) {
      std::memcpy(recvbuf, sendbuf, static_cast<size_t>(count) * sizeof(double));
    }
#else
    if (count > 0 && sendbuf != recvbuf) {
      std::memcpy(recvbuf, sendbuf, static_cast<size_t>(count) * sizeof(double));
    }
#endif
  }

  void bcast_double(double *buf, int count) const {
#ifdef __parallel
    if (nprocs > 1 && count > 0) {
      MPI_Bcast(buf, count, MPI_DOUBLE, 0, comm);
    }
#else
    (void)buf;
    (void)count;
#endif
  }

  void bcast_int(int *buf, int count) const {
#ifdef __parallel
    if (nprocs > 1 && count > 0) {
      MPI_Bcast(buf, count, MPI_INT, 0, comm);
    }
#else
    (void)buf;
    (void)count;
#endif
  }

  int allreduce_land(int flag) const {
#ifdef __parallel
    if (nprocs > 1) {
      int out = 0;
      MPI_Allreduce(&flag, &out, 1, MPI_INT, MPI_LAND, comm);
      return out;
    }
#endif
    return flag;
  }

  int allreduce_lor(int flag) const {
#ifdef __parallel
    if (nprocs > 1) {
      int out = 0;
      MPI_Allreduce(&flag, &out, 1, MPI_INT, MPI_LOR, comm);
      return out;
    }
#endif
    return flag;
  }

  void allgatherv_double(const double *sendbuf, int sendcount, double *recvbuf,
                         const int *recvcounts, const int *displs) const {
#ifdef __parallel
    if (nprocs > 1) {
      MPI_Allgatherv(sendbuf, sendcount, MPI_DOUBLE, recvbuf, recvcounts,
                     displs, MPI_DOUBLE, comm);
    } else if (sendcount > 0 && sendbuf != recvbuf) {
      std::memcpy(recvbuf, sendbuf,
                  static_cast<size_t>(sendcount) * sizeof(double));
    }
#else
    (void)recvcounts;
    (void)displs;
    if (sendcount > 0 && sendbuf != recvbuf) {
      std::memcpy(recvbuf, sendbuf,
                  static_cast<size_t>(sendcount) * sizeof(double));
    }
#endif
  }
};

/*----------------------------------------------------------------------------*/
/* 1D Block-Row Partition Aligned to DBCSR Atom-Block Boundaries              */
/*----------------------------------------------------------------------------*/
struct RowPartition {
  CommWrap mpi;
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

  void init(int f_comm, int nbr, const int *rbs, int nao) {
    mpi.init(f_comm);
    n_blk_rows = nbr;
    n_ao = nao;
    blk_size.assign(rbs, rbs + nbr);
    blk_off.resize(nbr);
    int off = 0;
    for (int i = 0; i < nbr; ++i) {
      blk_off[i] = off;
      off += blk_size[i];
    }
    const int P = mpi.nprocs;
    rank_blk_start.assign(P, nbr);
    rank_blk_end.assign(P, nbr);
    rank_row_disp.assign(P, 0);
    rank_row_count.assign(P, 0);
    blk_owner.assign(nbr, 0);

    int cur_blk = 0;
    int cur_row = 0;
    for (int r = 0; r < P; ++r) {
      rank_blk_start[r] = cur_blk;
      rank_row_disp[r] = cur_row;
      const int target_end =
          (r == P - 1) ? n_ao
                       : static_cast<int>(
                             (static_cast<int64_t>(n_ao) * (r + 1) + P / 2) / P);
      while (cur_blk < nbr &&
             (r == P - 1 || cur_row < target_end)) {
        blk_owner[cur_blk] = r;
        cur_row += blk_size[cur_blk];
        ++cur_blk;
      }
      rank_blk_end[r] = cur_blk;
      rank_row_count[r] = cur_row - rank_row_disp[r];
    }
    my_blk0 = rank_blk_start[mpi.myrank];
    my_nblks = rank_blk_end[mpi.myrank] - my_blk0;
    my_row0 = rank_row_disp[mpi.myrank];
    my_nrows = rank_row_count[mpi.myrank];
  }

  int owner_of_row(int row_idx) const {
    auto it = std::upper_bound(blk_off.begin(), blk_off.end(), row_idx);
    int ib = static_cast<int>(it - blk_off.begin()) - 1;
    if (ib < 0) ib = 0;
    if (ib >= n_blk_rows) ib = n_blk_rows - 1;
    return blk_owner[ib];
  }

  void build_allgatherv_counts(int k, std::vector<int> &counts,
                               std::vector<int> &displs) const {
    const int P = mpi.nprocs;
    counts.resize(P);
    displs.resize(P);
    for (int r = 0; r < P; ++r) {
      counts[r] = rank_row_count[r] * k;
      displs[r] = rank_row_disp[r] * k;
    }
  }
};

/*----------------------------------------------------------------------------*/
/* Persistent 1D Row-Slab Operator (Auto Dense vs Merged-Run BSR)             */
/*----------------------------------------------------------------------------*/
struct RowSlabOp {
  struct SendItem {
    int src_blk_idx;
    int rs, cs;
    int transpose_to_rm; /* 1: col-major [rs,cs] -> row-major [rs,cs]; 0: direct memcpy */
    int send_off;
  };
  struct RecvItem {
    int ro_loc;
    int co;
    int rs, cs;
    int recv_off;
    size_t dst_val_off; /* for BSR mode */
    int dst_run_stride; /* k_run for BSR mode */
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

  std::vector<int> send_counts, send_displs;
  std::vector<int> recv_counts, recv_displs;
  std::vector<SendItem> send_items;
  std::vector<RecvItem> recv_items;
  AlignedBuf<double> send_buf;
  AlignedBuf<double> recv_buf;

  /* Dense storage: [my_nrows x n_ao] row-major */
  AlignedBuf<double> dense_vals;

  /* BSR merged-run storage */
  std::vector<int> row_run_ptr; /* size my_nblks + 1 */
  std::vector<BsrRun> bsr_runs;
  AlignedBuf<double> bsr_vals;

  static uint64_t hash_pattern(int is_sym, int transpose_in, int nblk,
                               const int *rb, const int *cb) {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) {
      h ^= v;
      h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(is_sym));
    mix(static_cast<uint64_t>(transpose_in));
    mix(static_cast<uint64_t>(nblk));
    for (int i = 0; i < nblk; ++i) {
      mix((static_cast<uint64_t>(rb[i]) << 32) | static_cast<uint32_t>(cb[i]));
    }
    return h;
  }

  /* Import DBCSR N_ao x N_ao matrix into persistent 1D row-slab.
   * Reuses communication plan and BSR structure when sparsity pattern matches. */
  bool import_dbcsr(const RowPartition &part, int is_sym, int transpose_in,
                    int force_dense, int nblk_loc, const int *row_blk,
                    const int *col_blk, const int *row_off, const int *col_off,
                    const int *row_sz, const int *col_sz,
                    const double *const *blk_ptrs) {
    const int P = part.mpi.nprocs;
    const uint64_t h = hash_pattern(is_sym, transpose_in, nblk_loc, row_blk, col_blk);
    int same_loc = (valid && cached_hash == h && cached_nblk == nblk_loc &&
                    cached_is_sym == (is_sym != 0) &&
                    cached_transpose == (transpose_in != 0) &&
                    (!force_dense || is_dense))
                       ? 1
                       : 0;
    int same_all = part.mpi.allreduce_land(same_loc);

    if (!same_all) {
      /* Build new persistent communication plan */
      std::vector<int> meta_send_cnt(P, 0);
      send_counts.assign(P, 0);
      for (int b = 0; b < nblk_loc; ++b) {
        const int rb = row_blk[b];
        const int cb = col_blk[b];
        const int rs = row_sz[b];
        const int cs = col_sz[b];
        const int elems = rs * cs;
        if (!transpose_in) {
          const int dst1 = part.blk_owner[rb];
          meta_send_cnt[dst1] += 4;
          send_counts[dst1] += elems;
          if (is_sym && rb != cb) {
            const int dst2 = part.blk_owner[cb];
            meta_send_cnt[dst2] += 4;
            send_counts[dst2] += elems;
          }
        } else {
          const int dst1 = part.blk_owner[cb];
          meta_send_cnt[dst1] += 4;
          send_counts[dst1] += elems;
          if (is_sym && rb != cb) {
            const int dst2 = part.blk_owner[rb];
            meta_send_cnt[dst2] += 4;
            send_counts[dst2] += elems;
          }
        }
      }

      std::vector<int> meta_send_disp(P, 0), meta_recv_cnt(P, 0), meta_recv_disp(P, 0);
      send_displs.assign(P, 0);
      recv_counts.assign(P, 0);
      recv_displs.assign(P, 0);
      int total_meta_send = 0, total_val_send = 0;
      for (int p = 0; p < P; ++p) {
        meta_send_disp[p] = total_meta_send;
        total_meta_send += meta_send_cnt[p];
        send_displs[p] = total_val_send;
        total_val_send += send_counts[p];
      }

      std::vector<int> meta_send(static_cast<size_t>(std::max(total_meta_send, 1)));
      std::vector<int> cur_meta = meta_send_disp;
      std::vector<int> cur_val = send_displs;
      send_items.clear();
      send_items.reserve(static_cast<size_t>(total_meta_send / 4));

      auto push_send = [&](int dst, int b, int out_ro, int out_co, int out_rs,
                           int out_cs, int trans_to_rm) {
        int mpos = cur_meta[dst];
        meta_send[mpos + 0] = out_ro;
        meta_send[mpos + 1] = out_co;
        meta_send[mpos + 2] = out_rs;
        meta_send[mpos + 3] = out_cs;
        cur_meta[dst] += 4;
        int vpos = cur_val[dst];
        cur_val[dst] += out_rs * out_cs;
        send_items.push_back({b, out_rs, out_cs, trans_to_rm, vpos});
      };

      for (int b = 0; b < nblk_loc; ++b) {
        const int rb = row_blk[b], cb = col_blk[b];
        const int ro = row_off[b], co = col_off[b];
        const int rs = row_sz[b], cs = col_sz[b];
        if (!transpose_in) {
          push_send(part.blk_owner[rb], b, ro, co, rs, cs, 1);
          if (is_sym && rb != cb) {
            push_send(part.blk_owner[cb], b, co, ro, cs, rs, 0);
          }
        } else {
          push_send(part.blk_owner[cb], b, co, ro, cs, rs, 0);
          if (is_sym && rb != cb) {
            push_send(part.blk_owner[rb], b, ro, co, rs, cs, 1);
          }
        }
      }

#ifdef __parallel
      if (P > 1) {
        MPI_Alltoall(meta_send_cnt.data(), 1, MPI_INT, meta_recv_cnt.data(), 1,
                     MPI_INT, part.mpi.comm);
        MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1,
                     MPI_INT, part.mpi.comm);
      } else {
        meta_recv_cnt = meta_send_cnt;
        recv_counts = send_counts;
      }
#else
      meta_recv_cnt = meta_send_cnt;
      recv_counts = send_counts;
#endif

      int total_meta_recv = 0, total_val_recv = 0;
      for (int p = 0; p < P; ++p) {
        meta_recv_disp[p] = total_meta_recv;
        total_meta_recv += meta_recv_cnt[p];
        recv_displs[p] = total_val_recv;
        total_val_recv += recv_counts[p];
      }

      std::vector<int> meta_recv(static_cast<size_t>(std::max(total_meta_recv, 1)));
#ifdef __parallel
      if (P > 1) {
        MPI_Alltoallv(meta_send.data(), meta_send_cnt.data(),
                      meta_send_disp.data(), MPI_INT, meta_recv.data(),
                      meta_recv_cnt.data(), meta_recv_disp.data(), MPI_INT,
                      part.mpi.comm);
      } else if (total_meta_recv > 0) {
        std::memcpy(meta_recv.data(), meta_send.data(),
                    static_cast<size_t>(total_meta_recv) * sizeof(int));
      }
#else
      if (total_meta_recv > 0) {
        std::memcpy(meta_recv.data(), meta_send.data(),
                    static_cast<size_t>(total_meta_recv) * sizeof(int));
      }
#endif

      const int nrecv_blks = total_meta_recv / 4;
      recv_items.resize(static_cast<size_t>(nrecv_blks));
      int voff = 0;
      size_t nnz_loc = 0;
      for (int i = 0; i < nrecv_blks; ++i) {
        const int ro = meta_recv[4 * i + 0];
        const int co = meta_recv[4 * i + 1];
        const int rs = meta_recv[4 * i + 2];
        const int cs = meta_recv[4 * i + 3];
        recv_items[i] = {ro - part.my_row0, co, rs, cs, voff, 0, 0};
        voff += rs * cs;
        nnz_loc += static_cast<size_t>(rs) * static_cast<size_t>(cs);
      }

      send_buf.ensure(static_cast<size_t>(std::max(total_val_send, 1)));
      recv_buf.ensure(static_cast<size_t>(std::max(total_val_recv, 1)));

      const size_t dense_elems =
          static_cast<size_t>(part.my_nrows) * static_cast<size_t>(part.n_ao);
      constexpr size_t kMaxDenseElems = 32ULL * 1024ULL * 1024ULL; /* 256 MiB */
      is_dense = (force_dense != 0) ||
                 (dense_elems <= kMaxDenseElems &&
                  nnz_loc * 100 >= dense_elems * 35);

      if (is_dense) {
        dense_vals.ensure(std::max<size_t>(dense_elems, 1));
        std::memset(dense_vals.data(), 0, dense_elems * sizeof(double));
        bsr_runs.clear();
        row_run_ptr.clear();
      } else {
        /* Build merged contiguous-column BSR runs per local atom-block-row */
        std::vector<std::vector<int>> row_bucket(static_cast<size_t>(part.my_nblks));
        for (int i = 0; i < nrecv_blks; ++i) {
          const int g_ro = recv_items[i].ro_loc + part.my_row0;
          auto it = std::lower_bound(part.blk_off.begin() + part.my_blk0,
                                     part.blk_off.begin() + part.my_blk0 + part.my_nblks,
                                     g_ro);
          const int ib_loc = static_cast<int>(it - (part.blk_off.begin() + part.my_blk0));
          if (ib_loc >= 0 && ib_loc < part.my_nblks) {
            row_bucket[ib_loc].push_back(i);
          }
        }
        row_run_ptr.assign(static_cast<size_t>(part.my_nblks + 1), 0);
        bsr_runs.clear();
        size_t total_bsr_vals = 0;
        for (int ib_loc = 0; ib_loc < part.my_nblks; ++ib_loc) {
          row_run_ptr[ib_loc] = static_cast<int>(bsr_runs.size());
          auto &vec = row_bucket[ib_loc];
          if (vec.empty()) continue;
          std::sort(vec.begin(), vec.end(), [&](int a, int b) {
            return recv_items[a].co < recv_items[b].co;
          });
          size_t idx = 0;
          while (idx < vec.size()) {
            const int first = vec[idx];
            const int ro_loc = recv_items[first].ro_loc;
            const int rs = recv_items[first].rs;
            const int co_start = recv_items[first].co;
            int co_end = co_start + recv_items[first].cs;
            size_t j = idx + 1;
            while (j < vec.size() && recv_items[vec[j]].co == co_end) {
              co_end += recv_items[vec[j]].cs;
              ++j;
            }
            const int k_run = co_end - co_start;
            const size_t run_val_off = total_bsr_vals;
            bsr_runs.push_back({ro_loc, rs, co_start, k_run, run_val_off});
            for (size_t t = idx; t < j; ++t) {
              RecvItem &ri = recv_items[vec[t]];
              ri.dst_val_off = run_val_off + static_cast<size_t>(ri.co - co_start);
              ri.dst_run_stride = k_run;
            }
            total_bsr_vals += static_cast<size_t>(rs) * static_cast<size_t>(k_run);
            idx = j;
          }
        }
        row_run_ptr[part.my_nblks] = static_cast<int>(bsr_runs.size());
        bsr_vals.ensure(std::max<size_t>(total_bsr_vals, 1));
      }

      valid = true;
      cached_hash = h;
      cached_nblk = nblk_loc;
      cached_is_sym = (is_sym != 0);
      cached_transpose = (transpose_in != 0);
    }

    /* Fast path: pack send_buf -> MPI_Alltoallv -> unpack into dense or BSR */
    const int nsend = static_cast<int>(send_items.size());
    double *sbuf = send_buf.data();
#pragma omp parallel for schedule(static) if (nsend > 256)
    for (int i = 0; i < nsend; ++i) {
      const SendItem &si = send_items[i];
      const double *src = blk_ptrs[si.src_blk_idx];
      double *dst = sbuf + si.send_off;
      const int rs = si.rs;
      const int cs = si.cs;
      if (si.transpose_to_rm) {
        /* DBCSR col-major [rs x cs] -> row-major [rs x cs] */
        for (int r = 0; r < rs; ++r) {
          double *drow = dst + static_cast<size_t>(r) * cs;
          for (int c = 0; c < cs; ++c) {
            drow[c] = src[r + static_cast<size_t>(c) * rs];
          }
        }
      } else {
        /* Mirror/transpose: DBCSR col-major [cs x rs] IS row-major [rs x cs] */
        std::memcpy(dst, src, static_cast<size_t>(rs) * cs * sizeof(double));
      }
    }

    double *rbuf = recv_buf.data();
#ifdef __parallel
    if (P > 1) {
      MPI_Alltoallv(sbuf, send_counts.data(), send_displs.data(), MPI_DOUBLE,
                    rbuf, recv_counts.data(), recv_displs.data(), MPI_DOUBLE,
                    part.mpi.comm);
    } else if (send_counts[0] > 0) {
      std::memcpy(rbuf, sbuf, static_cast<size_t>(send_counts[0]) * sizeof(double));
    }
#else
    if (send_counts[0] > 0) {
      std::memcpy(rbuf, sbuf, static_cast<size_t>(send_counts[0]) * sizeof(double));
    }
#endif

    const int nrecv = static_cast<int>(recv_items.size());
    if (is_dense) {
      double *dvals = dense_vals.data();
      const int nao = part.n_ao;
#pragma omp parallel for schedule(static) if (nrecv > 256)
      for (int i = 0; i < nrecv; ++i) {
        const RecvItem &ri = recv_items[i];
        const double *src = rbuf + ri.recv_off;
        for (int r = 0; r < ri.rs; ++r) {
          std::memcpy(dvals + static_cast<size_t>(ri.ro_loc + r) * nao + ri.co,
                      src + static_cast<size_t>(r) * ri.cs,
                      static_cast<size_t>(ri.cs) * sizeof(double));
        }
      }
    } else {
      double *bvals = bsr_vals.data();
#pragma omp parallel for schedule(static) if (nrecv > 256)
      for (int i = 0; i < nrecv; ++i) {
        const RecvItem &ri = recv_items[i];
        const double *src = rbuf + ri.recv_off;
        double *dst0 = bvals + ri.dst_val_off;
        const int stride = ri.dst_run_stride;
        for (int r = 0; r < ri.rs; ++r) {
          std::memcpy(dst0 + static_cast<size_t>(r) * stride,
                      src + static_cast<size_t>(r) * ri.cs,
                      static_cast<size_t>(ri.cs) * sizeof(double));
        }
      }
    }
    return true;
  }

  /* Multiply Y_loc[my_nrows x k] = Op @ X_full[n_ao x k] (both row-major). */
  void multiply(const RowPartition &part, int k, const double *x_full,
                double *y_loc) const {
    if (part.my_nrows == 0 || k == 0) return;
    const double one = 1.0, zero = 0.0;
    const char trN = 'N';
    OpenBlasSingleThreadGuard blas_guard;

    if (is_dense) {
      const int nao = part.n_ao;
      const double *dvals = dense_vals.data();
#pragma omp parallel if (part.my_nrows >= 32)
      {
        int r0 = 0, r1 = 0;
        omp_chunk_bounds(part.my_nrows, r0, r1);
        const int m = r1 - r0;
        if (m > 0) {
          /* Y_rm^T[k x m] = X_full^T[k x nao] @ D^T[nao x m] */
          dgemm_(&trN, &trN, &k, &m, &nao, &one, x_full, &k,
                 dvals + static_cast<size_t>(r0) * nao, &nao, &zero,
                 y_loc + static_cast<size_t>(r0) * k, &k);
        }
      }
    } else {
      const double *bvals = bsr_vals.data();
      const int nblks = part.my_nblks;
#pragma omp parallel for schedule(dynamic, 4) if (nblks > 8)
      for (int ib = 0; ib < nblks; ++ib) {
        const int r_begin = row_run_ptr[ib];
        const int r_end = row_run_ptr[ib + 1];
        const int g_ib = part.my_blk0 + ib;
        const int ro_loc = part.blk_off[g_ib] - part.my_row0;
        const int rs = part.blk_size[g_ib];
        double *y_blk = y_loc + static_cast<size_t>(ro_loc) * k;
        if (r_begin == r_end) {
          std::memset(y_blk, 0, static_cast<size_t>(rs) * k * sizeof(double));
          continue;
        }
        for (int r = r_begin; r < r_end; ++r) {
          const BsrRun &run = bsr_runs[r];
          const double beta = (r == r_begin) ? 0.0 : 1.0;
          dgemm_(&trN, &trN, &k, &rs, &run.k_run, &one,
                 x_full + static_cast<size_t>(run.co_start) * k, &k,
                 bvals + run.val_off, &run.k_run, &beta, y_blk, &k);
        }
      }
    }
  }
};

/*----------------------------------------------------------------------------*/
/* Ring-Pipelined Dense 1D Row-Slab Matrix Multiply: C_loc = A_loc @ B_loc    */
/* All matrices are [my_nrows x N] row-major; O(N^2 / P) memory per rank!     */
/*----------------------------------------------------------------------------*/
void ring_dense_matmul(const RowPartition &part, const double *a_loc,
                       const double *b_loc, double *c_loc,
                       AlignedBuf<double> &ring_buf) {
  const int P = part.mpi.nprocs;
  const int me = part.mpi.myrank;
  const int N = part.n_ao;
  const int my_m = part.my_nrows;

  int max_rows = 0;
  for (int r = 0; r < P; ++r) max_rows = std::max(max_rows, part.rank_row_count[r]);
  ring_buf.ensure(static_cast<size_t>(std::max(max_rows, 1)) * N * 2);
  double *cur_b = ring_buf.data();
  double *nxt_b = cur_b + static_cast<size_t>(max_rows) * N;

  if (my_m > 0) {
    std::memcpy(cur_b, b_loc, static_cast<size_t>(my_m) * N * sizeof(double));
  }

  const char trN = 'N';
  const double one = 1.0;
#ifdef __parallel
  const int prev_rank = (me - 1 + P) % P;
  const int next_rank = (me + 1) % P;
#endif

  for (int step = 0; step < P; ++step) {
    const int owner = (me + step) % P;
    const int k_chunk = part.rank_row_count[owner];
    const int c_off = part.rank_row_disp[owner];
    const double beta = (step == 0) ? 0.0 : 1.0;

#ifdef __parallel
    MPI_Request reqs[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
    int nreq = 0;
    if (P > 1 && step + 1 < P) {
      const int next_owner = (me + step + 1) % P;
      const int send_cnt = k_chunk * N;
      const int recv_cnt = part.rank_row_count[next_owner] * N;
      if (recv_cnt > 0) {
        MPI_Irecv(nxt_b, recv_cnt, MPI_DOUBLE, next_rank, 601 + step,
                  part.mpi.comm, &reqs[nreq++]);
      }
      if (send_cnt > 0) {
        MPI_Isend(cur_b, send_cnt, MPI_DOUBLE, prev_rank, 601 + step,
                  part.mpi.comm, &reqs[nreq++]);
      }
    }
#endif

    if (my_m > 0 && k_chunk > 0) {
      OpenBlasSingleThreadGuard blas_guard;
#pragma omp parallel if (my_m >= 32)
      {
        int r0 = 0, r1 = 0;
        omp_chunk_bounds(my_m, r0, r1);
        const int m = r1 - r0;
        if (m > 0) {
          /* C_rm^T[N x m] += B_chunk^T[N x k_chunk] @ A_sub^T[k_chunk x m] (lda=N) */
          dgemm_(&trN, &trN, &N, &m, &k_chunk, &one, cur_b, &N,
                 a_loc + static_cast<size_t>(r0) * N + c_off, &N, &beta,
                 c_loc + static_cast<size_t>(r0) * N, &N);
        }
      }
    } else if (step == 0 && my_m > 0) {
      std::memset(c_loc, 0, static_cast<size_t>(my_m) * N * sizeof(double));
    }

#ifdef __parallel
    if (nreq > 0) {
      MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    }
#endif
    std::swap(cur_b, nxt_b);
  }
}

/*----------------------------------------------------------------------------*/
/* Symmetrize 1D Row-Slab Dense Matrix: X_loc <- 0.5 * (X_loc + X_loc^T)      */
/*----------------------------------------------------------------------------*/
void symmetrize_1d_row_slab(const RowPartition &part, double *x_loc) {
  const int P = part.mpi.nprocs;
  const int N = part.n_ao;
  const int my_m = part.my_nrows;
  if (P == 1) {
    for (int i = 0; i < N; ++i) {
      for (int j = i + 1; j < N; ++j) {
        const double avg =
            0.5 * (x_loc[static_cast<size_t>(i) * N + j] +
                   x_loc[static_cast<size_t>(j) * N + i]);
        x_loc[static_cast<size_t>(i) * N + j] = avg;
        x_loc[static_cast<size_t>(j) * N + i] = avg;
      }
    }
    return;
  }
  std::vector<int> scnt(P, 0), sdisp(P, 0), rcnt(P, 0), rdisp(P, 0);
  int tot = 0;
  for (int q = 0; q < P; ++q) {
    const int cnt = my_m * part.rank_row_count[q];
    scnt[q] = cnt;
    rcnt[q] = cnt;
    sdisp[q] = tot;
    rdisp[q] = tot;
    tot += cnt;
  }
  AlignedBuf<double> sbuf(static_cast<size_t>(std::max(tot, 1)));
  AlignedBuf<double> rbuf(static_cast<size_t>(std::max(tot, 1)));
  /* Pack transpose of tile (my_rows x q_rows) -> [q_rows x my_rows] row-major */
  for (int q = 0; q < P; ++q) {
    const int q0 = part.rank_row_disp[q];
    const int qn = part.rank_row_count[q];
    double *dst = sbuf.data() + sdisp[q];
    for (int c = 0; c < qn; ++c) {
      double *drow = dst + static_cast<size_t>(c) * my_m;
      for (int r = 0; r < my_m; ++r) {
        drow[r] = x_loc[static_cast<size_t>(r) * N + (q0 + c)];
      }
    }
  }
#ifdef __parallel
  MPI_Alltoallv(sbuf.data(), scnt.data(), sdisp.data(), MPI_DOUBLE,
                rbuf.data(), rcnt.data(), rdisp.data(), MPI_DOUBLE,
                part.mpi.comm);
#endif
  /* Now rbuf[rdisp[q]] holds X^T[my_rows x q_rows] in row-major! */
#pragma omp parallel for schedule(static) if (my_m >= 32)
  for (int r = 0; r < my_m; ++r) {
    double *xrow = x_loc + static_cast<size_t>(r) * N;
    for (int q = 0; q < P; ++q) {
      const int q0 = part.rank_row_disp[q];
      const int qn = part.rank_row_count[q];
      const double *trow = rbuf.data() + rdisp[q] + static_cast<size_t>(r) * qn;
      for (int c = 0; c < qn; ++c) {
        xrow[q0 + c] = 0.5 * (xrow[q0 + c] + trow[c]);
      }
    }
  }
}

/*----------------------------------------------------------------------------*/
/* Distributed Arnoldi Extremal Eigenvalue Estimator for T = X @ A            */
/*----------------------------------------------------------------------------*/
bool arnoldi_extremal_1d(const RowPartition &part, const double *t_loc,
                         double &max_ev_out, double &min_ev_out) {
  const int N = part.n_ao;
  const int my_m = part.my_nrows;
  const int m_max = std::min(40, N);
  if (N <= 0 || m_max <= 0) return false;

  std::vector<int> rcounts = part.rank_row_count;
  std::vector<int> rdispls = part.rank_row_disp;

  AlignedBuf<double> V_loc(static_cast<size_t>(std::max(my_m, 1)) * (m_max + 1));
  AlignedBuf<double> v_full(static_cast<size_t>(N));
  AlignedBuf<double> w_loc(static_cast<size_t>(std::max(my_m, 1)));
  std::vector<double> H(static_cast<size_t>(m_max) * m_max, 0.0);

  /* Deterministic non-trivial initial vector v_0 */
  double nrm2 = 0.0;
  for (int i = 0; i < my_m; ++i) {
    const int gi = part.my_row0 + i;
    double val = std::sin(0.731 * (gi + 1)) + 0.37 * std::cos(1.193 * (gi + 1));
    V_loc[i] = val;
    nrm2 += val * val;
  }
  part.mpi.allreduce_sum(&nrm2, 1);
  if (nrm2 <= 0.0) return false;
  const double inv0 = 1.0 / std::sqrt(nrm2);
  for (int i = 0; i < my_m; ++i) V_loc[i] *= inv0;

  const char trT = 'T';
  const double one = 1.0, zero = 0.0;
  const int inc1 = 1;
  int m_eff = m_max;

  for (int j = 0; j < m_max; ++j) {
    const double *vj = V_loc.data() + static_cast<size_t>(j) * my_m;
    part.mpi.allgatherv_double(vj, my_m, v_full.data(), rcounts.data(),
                               rdispls.data());
    /* w_loc[my_m] = T_loc[my_m x N] @ v_full[N] (T_loc row-major -> col-major T^T[N x my_m]) */
    if (my_m > 0) {
      OpenBlasSingleThreadGuard blas_guard;
#pragma omp parallel if (my_m >= 64)
      {
        int r0 = 0, r1 = 0;
        omp_chunk_bounds(my_m, r0, r1);
        const int mm = r1 - r0;
        if (mm > 0) {
          dgemv_(&trT, &N, &mm, &one, t_loc + static_cast<size_t>(r0) * N, &N,
                 v_full.data(), &inc1, &zero, w_loc.data() + r0, &inc1);
        }
      }
    }

    /* Modified Gram-Schmidt with 2-pass re-orthogonalization (fewer Allreduces: batched!) */
    std::vector<double> hcol(static_cast<size_t>(j + 1), 0.0);
    for (int pass = 0; pass < 2; ++pass) {
      std::vector<double> dh(static_cast<size_t>(j + 1), 0.0);
      for (int i = 0; i <= j; ++i) {
        const double *vi = V_loc.data() + static_cast<size_t>(i) * my_m;
        double s = 0.0;
        for (int r = 0; r < my_m; ++r) s += vi[r] * w_loc[r];
        dh[i] = s;
      }
      part.mpi.allreduce_sum(dh.data(), j + 1);
      for (int i = 0; i <= j; ++i) {
        hcol[i] += dh[i];
        const double *vi = V_loc.data() + static_cast<size_t>(i) * my_m;
        const double alpha = dh[i];
        for (int r = 0; r < my_m; ++r) w_loc[r] -= alpha * vi[r];
      }
    }
    for (int i = 0; i <= j; ++i) H[i + j * m_max] = hcol[i];

    double wnrm2 = 0.0;
    for (int r = 0; r < my_m; ++r) wnrm2 += w_loc[r] * w_loc[r];
    part.mpi.allreduce_sum(&wnrm2, 1);
    const double h_next = std::sqrt(std::max(0.0, wnrm2));
    if (j + 1 < m_max) H[(j + 1) + j * m_max] = h_next;
    if (h_next < 1e-12) {
      m_eff = j + 1;
      break;
    }
    if (j + 1 < m_max) {
      double *vnext = V_loc.data() + static_cast<size_t>(j + 1) * my_m;
      const double invh = 1.0 / h_next;
      for (int r = 0; r < my_m; ++r) vnext[r] = w_loc[r] * invh;
    }
  }

  /* Compute eigenvalues of H[m_eff x m_eff] on rank 0 via dgeev_ and broadcast */
  double ev_pair[2] = {0.0, 0.0};
  int ok = 0;
  if (part.mpi.myrank == 0) {
    std::vector<double> Hm(static_cast<size_t>(m_eff) * m_eff);
    for (int j = 0; j < m_eff; ++j)
      for (int i = 0; i < m_eff; ++i)
        Hm[i + j * m_eff] = H[i + j * m_max];
    std::vector<double> wr(m_eff), wi(m_eff);
    int lwork = std::max(8 * m_eff, 64);
    std::vector<double> work(static_cast<size_t>(lwork));
    int info = 0, ld1 = 1;
    const char jobN = 'N';
    dgeev_(&jobN, &jobN, &m_eff, Hm.data(), &m_eff, wr.data(), wi.data(),
           nullptr, &ld1, nullptr, &ld1, work.data(), &lwork, &info);
    if (info == 0) {
      double mn = wr[0], mx = wr[0];
      for (int i = 1; i < m_eff; ++i) {
        mn = std::min(mn, wr[i]);
        mx = std::max(mx, wr[i]);
      }
      ev_pair[0] = mx;
      ev_pair[1] = mn;
      ok = (std::isfinite(mx) && std::isfinite(mn) && mx > 0.0 && mn > 0.0) ? 1 : 0;
    }
  }
  part.mpi.bcast_int(&ok, 1);
  part.mpi.bcast_double(ev_pair, 2);
  max_ev_out = ev_pair[0];
  min_ev_out = ev_pair[1];
  return ok != 0;
}

/*----------------------------------------------------------------------------*/
/* MLIR Vectorized Helper Drivers (Tile-64 + Scalar Tail)                     */
/*----------------------------------------------------------------------------*/
inline double reduce_acc64(const double acc[64]) {
  double s = 0.0;
  for (int i = 0; i < 64; ++i) s += acc[i];
  return s;
}

double mlir_scale_dot(size_t n, const double *gx, const double *y_in,
                      double alpha, double *y_out) {
  const size_t n64 = n & ~static_cast<size_t>(63);
  double total = 0.0;
#pragma omp parallel reduction(+ : total) if (n >= 16384)
  {
    alignas(64) double acc[64] = {0.0};
    int64_t t0 = 0, t1 = 0;
    const int64_t ntiles = static_cast<int64_t>(n64 / 64);
    omp_chunk_bounds(ntiles, t0, t1);
    for (int64_t t = t0; t < t1; ++t) {
      const size_t off = static_cast<size_t>(t) * 64;
      ot_scale_dot_tile64(gx + off, y_in + off, alpha, y_out + off, acc);
    }
    total += reduce_acc64(acc);
  }
  for (size_t i = n64; i < n; ++i) {
    const double yv = y_in[i];
    total += gx[i] * yv;
    y_out[i] = alpha * yv;
  }
  return total;
}

double mlir_cg_dx_dot(size_t n, const double *gx, double *dx, double beta) {
  const size_t n64 = n & ~static_cast<size_t>(63);
  double total = 0.0;
#pragma omp parallel reduction(+ : total) if (n >= 16384)
  {
    alignas(64) double acc[64] = {0.0};
    int64_t t0 = 0, t1 = 0;
    const int64_t ntiles = static_cast<int64_t>(n64 / 64);
    omp_chunk_bounds(ntiles, t0, t1);
    for (int64_t t = t0; t < t1; ++t) {
      const size_t off = static_cast<size_t>(t) * 64;
      ot_cg_dx_dot_tile64(gx + off, dx + off, beta, dx + off, acc);
    }
    total += reduce_acc64(acc);
  }
  for (size_t i = n64; i < n; ++i) {
    const double nd = beta * dx[i] - gx[i];
    dx[i] = nd;
    total += gx[i] * nd;
  }
  return total;
}

void mlir_axpy(size_t n, double alpha, double *y, double beta,
               const double *x) {
  const size_t n64 = n & ~static_cast<size_t>(63);
#pragma omp parallel if (n >= 16384)
  {
    int64_t t0 = 0, t1 = 0;
    const int64_t ntiles = static_cast<int64_t>(n64 / 64);
    omp_chunk_bounds(ntiles, t0, t1);
    for (int64_t t = t0; t < t1; ++t) {
      const size_t off = static_cast<size_t>(t) * 64;
      ot_axpy_tile64(x + off, alpha, beta, y + off);
    }
  }
  for (size_t i = n64; i < n; ++i) {
    y[i] = alpha * y[i] + beta * x[i];
  }
}

void mlir_diag_combine_b(size_t n, const double *ox, const double *sinp_b,
                         const double *oc, const double *cosp_b, double *out) {
  const size_t n64 = n & ~static_cast<size_t>(63);
#pragma omp parallel if (n >= 16384)
  {
    int64_t t0 = 0, t1 = 0;
    const int64_t ntiles = static_cast<int64_t>(n64 / 64);
    omp_chunk_bounds(ntiles, t0, t1);
    for (int64_t t = t0; t < t1; ++t) {
      const size_t off = static_cast<size_t>(t) * 64;
      ot_diag_combine_b_tile64(ox + off, sinp_b + off, oc + off, cosp_b + off,
                               out + off);
    }
  }
  for (size_t i = n64; i < n; ++i) {
    out[i] = ox[i] * sinp_b[i] + oc[i] * cosp_b[i];
  }
}

double mlir_diis_comb_dot(size_t n, int m, const double *const *he,
                          const double *const *hx, const double *c,
                          const double *gx, double *x_out) {
  const size_t n64 = n & ~static_cast<size_t>(63);
  double total = 0.0;
  if (m >= 1 && m <= 7) {
#pragma omp parallel reduction(+ : total) if (n >= 16384)
    {
      alignas(64) double acc[64] = {0.0};
      int64_t t0 = 0, t1 = 0;
      const int64_t ntiles = static_cast<int64_t>(n64 / 64);
      omp_chunk_bounds(ntiles, t0, t1);
      for (int64_t t = t0; t < t1; ++t) {
        const size_t o = static_cast<size_t>(t) * 64;
        switch (m) {
        case 1:
          ot_diis_comb_dot_m1_tile64(he[0] + o, hx[0] + o, c[0], gx + o,
                                     x_out + o, acc);
          break;
        case 2:
          ot_diis_comb_dot_m2_tile64(he[0] + o, hx[0] + o, he[1] + o, hx[1] + o,
                                     c[0], c[1], gx + o, x_out + o, acc);
          break;
        case 3:
          ot_diis_comb_dot_m3_tile64(he[0] + o, hx[0] + o, he[1] + o, hx[1] + o,
                                     he[2] + o, hx[2] + o, c[0], c[1], c[2],
                                     gx + o, x_out + o, acc);
          break;
        case 4:
          ot_diis_comb_dot_m4_tile64(he[0] + o, hx[0] + o, he[1] + o, hx[1] + o,
                                     he[2] + o, hx[2] + o, he[3] + o, hx[3] + o,
                                     c[0], c[1], c[2], c[3], gx + o, x_out + o,
                                     acc);
          break;
        case 5:
          ot_diis_comb_dot_m5_tile64(he[0] + o, hx[0] + o, he[1] + o, hx[1] + o,
                                     he[2] + o, hx[2] + o, he[3] + o, hx[3] + o,
                                     he[4] + o, hx[4] + o, c[0], c[1], c[2],
                                     c[3], c[4], gx + o, x_out + o, acc);
          break;
        case 6:
          ot_diis_comb_dot_m6_tile64(he[0] + o, hx[0] + o, he[1] + o, hx[1] + o,
                                     he[2] + o, hx[2] + o, he[3] + o, hx[3] + o,
                                     he[4] + o, hx[4] + o, he[5] + o, hx[5] + o,
                                     c[0], c[1], c[2], c[3], c[4], c[5], gx + o,
                                     x_out + o, acc);
          break;
        case 7:
          ot_diis_comb_dot_m7_tile64(he[0] + o, hx[0] + o, he[1] + o, hx[1] + o,
                                     he[2] + o, hx[2] + o, he[3] + o, hx[3] + o,
                                     he[4] + o, hx[4] + o, he[5] + o, hx[5] + o,
                                     he[6] + o, hx[6] + o, c[0], c[1], c[2],
                                     c[3], c[4], c[5], c[6], gx + o, x_out + o,
                                     acc);
          break;
        }
      }
      total += reduce_acc64(acc);
    }
    for (size_t i = n64; i < n; ++i) {
      double xv = 0.0;
      for (int r = 0; r < m; ++r) xv += c[r] * (he[r][i] + hx[r][i]);
      x_out[i] = xv;
      total += xv * gx[i];
    }
  } else {
#pragma omp parallel for reduction(+ : total) schedule(static) if (n >= 16384)
    for (size_t i = 0; i < n; ++i) {
      double xv = 0.0;
      for (int r = 0; r < m; ++r) xv += c[r] * (he[r][i] + hx[r][i]);
      x_out[i] = xv;
      total += xv * gx[i];
    }
  }
  return total;
}

inline double qs_ot_sinc_scalar(double x) {
  if (std::abs(x) > 0.5) return std::sin(x) / x;
  constexpr double q1 = 1.0;
  constexpr double q2 = -q1 / (2.0 * 3.0);
  constexpr double q3 = -q2 / (4.0 * 5.0);
  constexpr double q4 = -q3 / (6.0 * 7.0);
  constexpr double q5 = -q4 / (8.0 * 9.0);
  constexpr double q6 = -q5 / (10.0 * 11.0);
  constexpr double q7 = -q6 / (12.0 * 13.0);
  constexpr double q8 = -q7 / (14.0 * 15.0);
  constexpr double q9 = -q8 / (16.0 * 17.0);
  constexpr double q10 = -q9 / (18.0 * 19.0);
  const double y = x * x;
  return q1 + y * (q2 + y * (q3 + y * (q4 + y * (q5 + y * (q6 + y * (q7 + y * (q8 + y * (q9 + y * q10))))))));
}

void eval_p2m_b_matrices_mlir(int k, int j0, int j1, const double *evals,
                              double *cosp_b, double *sinp_b) {
  const int nj = j1 - j0;
  if (k <= 0 || nj <= 0) return;
  /* Precompute O(k) half-angle tables (padded to multiple of 64). */
  const int kpad = (k + 63) & ~63;
  std::vector<double> s(static_cast<size_t>(kpad), 0.0);
  std::vector<double> sinc_s(static_cast<size_t>(kpad), 1.0);
  std::vector<double> sh(static_cast<size_t>(kpad), 0.0);
  std::vector<double> ch(static_cast<size_t>(kpad), 1.0);
  for (int i = 0; i < k; ++i) {
    const double sv = std::sqrt(std::max(0.0, evals[i]));
    s[i] = sv;
    sinc_s[i] = qs_ot_sinc_scalar(sv);
    sh[i] = std::sin(0.5 * sv);
    ch[i] = std::cos(0.5 * sv);
  }
  const int k64 = k & ~63;
  /* Column-major output cosp_b[i + (j-j0)*k] writes contiguously! */
#pragma omp parallel for schedule(static) if (nj >= 32 && k >= 64)
  for (int j = j0; j < j1; ++j) {
    const double sj = s[j], sincj = sinc_s[j], shj = sh[j], chj = ch[j];
    double *cb_col = cosp_b + static_cast<size_t>(j - j0) * k;
    double *sb_col = sinp_b + static_cast<size_t>(j - j0) * k;
    for (int i = 0; i < k64; i += 64) {
      ot_p2m_b_row_tile64(sj, sincj, shj, chj, s.data() + i, sinc_s.data() + i,
                          sh.data() + i, ch.data() + i, cb_col + i, sb_col + i);
    }
    if (k > k64) {
      alignas(64) double cb_tmp[64], sb_tmp[64];
      ot_p2m_b_row_tile64(sj, sincj, shj, chj, s.data() + k64,
                          sinc_s.data() + k64, sh.data() + k64, ch.data() + k64,
                          cb_tmp, sb_tmp);
      const int rem = k - k64;
      std::memcpy(cb_col + k64, cb_tmp, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(sb_col + k64, sb_tmp, static_cast<size_t>(rem) * sizeof(double));
    }
  }
}

/* Local dot product over n doubles. */
double local_dot(size_t n, const double *a, const double *b) {
  double s = 0.0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n >= 16384)
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

} // namespace

/*----------------------------------------------------------------------------*/
/* Persistent Preconditioner Cache & OT Session Struct Definitions            */
/*----------------------------------------------------------------------------*/
struct cp2k_mlir_ot_precond {
  RowPartition part;
  int kind = CP2K_MLIR_OT_PRECOND_NONE;
  RowSlabOp op_main;  /* P_inv (SINGLE) or V (ALL) */
  RowSlabOp op_trans; /* V^T (ALL only) */
  std::vector<double> full_evals;
  std::vector<double> occ_evals;
  double energy_gap = 0.2;
  AlignedBuf<double> tmp_loc;
  AlignedBuf<double> tmp_full;
  AlignedBuf<double> ring_buf;

  void apply(int k, const double *x_loc, double *x_full_buf,
             const std::vector<int> &rcounts, const std::vector<int> &rdispls,
             double *y_loc) {
    if (kind == CP2K_MLIR_OT_PRECOND_SINGLE) {
      part.mpi.allgatherv_double(x_loc, part.my_nrows * k, x_full_buf,
                                 rcounts.data(), rdispls.data());
      op_main.multiply(part, k, x_full_buf, y_loc);
    } else if (kind == CP2K_MLIR_OT_PRECOND_ALL) {
      const int my_m = part.my_nrows;
      tmp_loc.ensure(static_cast<size_t>(std::max(my_m, 1)) * k);
      tmp_full.ensure(static_cast<size_t>(std::max(part.n_ao, 1)) * k);
      part.mpi.allgatherv_double(x_loc, my_m * k, x_full_buf, rcounts.data(),
                                 rdispls.data());
      op_trans.multiply(part, k, x_full_buf, tmp_loc.data());
      const int r0 = part.my_row0;
      const double gap = energy_gap;
      const double *fe = full_evals.data();
      const double *oe = occ_evals.data();
      const int n_occ = static_cast<int>(occ_evals.size());
      double *tl = tmp_loc.data();
#pragma omp parallel for schedule(static) if (my_m >= 32)
      for (int i = 0; i < my_m; ++i) {
        const double ei = fe[r0 + i];
        double *row = tl + static_cast<size_t>(i) * k;
        for (int j = 0; j < k; ++j) {
          const double oj = (j < n_occ) ? oe[j] : oe[n_occ - 1];
          row[j] /= std::max(gap, ei - oj);
        }
      }
      part.mpi.allgatherv_double(tl, my_m * k, tmp_full.data(), rcounts.data(),
                                 rdispls.data());
      op_main.multiply(part, k, tmp_full.data(), y_loc);
    }
  }
};

struct SpinState {
  int k = 0;
  int diis_m = 0;
  bool use_dx = false;
  bool use_gx_old = false;
  bool os_valid = false;
  bool do_taylor = true;
  int taylor_order = 0;
  double largest_eval_ub = 0.0;
  bool hc_ready = false;
  bool hc_ever_set = false;
  int diag_kc0 = 0;
  int diag_kc1 = 0;

  cp2k_mlir_ot_precond_t *precond = nullptr;
  RowSlabOp H_op;

  std::vector<int> ag_counts;
  std::vector<int> ag_displs;

  /* Row-major [my_nrows x k] orbital arrays */
  AlignedBuf<double> C0, SC0, PSC0, C, X, SX, HC, HC_scaled, GX, DX, GX_old;
  std::vector<AlignedBuf<double>> H_X, H_E;

  /* Column-major replicated [k x k] subspace arrays */
  AlignedBuf<double> P, R, cosp, sinp, cosp_b, sinp_b, OS;
  AlignedBuf<double> buf1, buf2, buf3, buf4;
  std::vector<double> evals;

  void allocate(const RowPartition &part, int k_in, int diis_m_in, bool udx,
                bool ugx) {
    k = k_in;
    diis_m = diis_m_in;
    use_dx = udx;
    use_gx_old = ugx;
    part.build_allgatherv_counts(k, ag_counts, ag_displs);

    const size_t nk =
        std::max<size_t>(static_cast<size_t>(part.my_nrows) * k, 1);
    const size_t kk = std::max<size_t>(static_cast<size_t>(k) * k, 1);
    C0.ensure(nk);
    SC0.ensure(nk);
    PSC0.ensure(nk);
    C.ensure(nk);
    X.ensure(nk);
    SX.ensure(nk);
    HC.ensure(nk);
    HC_scaled.ensure(nk);
    GX.ensure(nk);
    if (use_dx) {
      DX.ensure(nk);
      std::memset(DX.data(), 0, nk * sizeof(double));
    }
    if (use_gx_old) {
      GX_old.ensure(nk);
      std::memset(GX_old.data(), 0, nk * sizeof(double));
    }
    if (diis_m > 0) {
      H_X.resize(static_cast<size_t>(diis_m));
      H_E.resize(static_cast<size_t>(diis_m));
      for (int i = 0; i < diis_m; ++i) {
        H_X[i].ensure(nk);
        H_E[i].ensure(nk);
      }
    }
    P.ensure(kk);
    R.ensure(kk);
    cosp.ensure(kk);
    sinp.ensure(kk);
    cosp_b.ensure(kk);
    sinp_b.ensure(kk);
    OS.ensure(kk);
    buf1.ensure(kk);
    buf2.ensure(kk);
    buf3.ensure(kk);
    buf4.ensure(kk);
    evals.assign(static_cast<size_t>(k), 0.0);
  }
};

struct cp2k_mlir_ot_session {
  RowPartition part;
  int nspin = 0;
  int ot_method_id = 0; /* 0=DIIS, 1=CG, 2=SD */
  int diis_m = 0;
  bool safer_diis = true;
  double ds_min = 0.15;
  double eps_taylor = 1e-16;
  int max_taylor = 4;
  bool has_unit_metric = false;
  bool occupation_precond = false;
  bool active = false;

  RowSlabOp S_op;
  std::vector<SpinState> spins;
  AlignedBuf<double> full_buf;
  AlignedBuf<double> dm_scaled_full;
  int full_buf_c_spin = -1; /* >=0 if full_buf currently holds exact C_full of that spin */

  /* Local matmul helpers for row-major [my_nrows x k] and col-major [k x k] */

  /* M_cm[k x k] = A_rm^T @ B_rm (local contribution, before Allreduce) */
  void local_rmT_rm(int k, const double *a_loc, const double *b_loc,
                    double *m_cm) const {
    const int my_m = part.my_nrows;
    if (my_m == 0) {
      std::memset(m_cm, 0, static_cast<size_t>(k) * k * sizeof(double));
      return;
    }
    const char trN = 'N', trT = 'T';
    const double one = 1.0, zero = 0.0;
    OpenBlasSingleThreadGuard blas_guard;
    /* M[k x k] = A^T[k x my_m] @ (B^T)^T[my_m x k] -> dgemm('N','T', k, k, my_m) */
    const int nth = omp_max_threads_safe();
    if (nth <= 1 || k < 64) {
      dgemm_(&trN, &trT, &k, &k, &my_m, &one, a_loc, &k, b_loc, &k, &zero, m_cm,
             &k);
    } else {
#pragma omp parallel
      {
        int c0 = 0, c1 = 0;
        omp_chunk_bounds(k, c0, c1);
        const int nc = c1 - c0;
        if (nc > 0) {
          dgemm_(&trN, &trT, &k, &nc, &my_m, &one, a_loc, &k, b_loc + c0, &k,
                 &zero, m_cm + static_cast<size_t>(c0) * k, &k);
        }
      }
    }
  }

  /* Y_rm[my_nrows x k] = beta * Y_rm + alpha * A_rm[my_nrows x k] @ B_cm[k x k] */
  void local_rm_cm(int k, double alpha, const double *a_loc, const double *b_cm,
                   double beta, double *y_loc) const {
    const int my_m = part.my_nrows;
    if (my_m == 0 || k == 0) return;
    const char trT = 'T', trN = 'N';
    OpenBlasSingleThreadGuard blas_guard;
#pragma omp parallel if (my_m >= 32)
    {
      int r0 = 0, r1 = 0;
      omp_chunk_bounds(my_m, r0, r1);
      const int m = r1 - r0;
      if (m > 0) {
        /* Y^T[k x m] = beta*Y^T + alpha * B^T[k x k] @ A^T[k x m] */
        dgemm_(&trT, &trN, &k, &m, &k, &alpha, b_cm, &k,
               a_loc + static_cast<size_t>(r0) * k, &k, &beta,
               y_loc + static_cast<size_t>(r0) * k, &k);
      }
    }
  }

  /* Local small dense [k x k] DGEMM: C = beta*C + alpha * op(A) @ op(B) */
  static void kk_gemm(char ta, char tb, int k, double alpha, const double *a,
                      const double *b, double beta, double *c) {
    if (k == 0) return;
    OpenBlasSingleThreadGuard blas_guard;
    const int nth = omp_max_threads_safe();
    if (nth <= 1 || k < 128) {
      dgemm_(&ta, &tb, &k, &k, &k, &alpha, a, &k, b, &k, &beta, c, &k);
    } else {
#pragma omp parallel
      {
        int c0 = 0, c1 = 0;
        omp_chunk_bounds(k, c0, c1);
        const int nc = c1 - c0;
        if (nc > 0) {
          const double *b_ptr = (tb == 'N' || tb == 'n')
                                    ? (b + static_cast<size_t>(c0) * k)
                                    : (b + c0);
          dgemm_(&ta, &tb, &k, &nc, &k, &alpha, a, &k, b_ptr, &k, &beta,
                 c + static_cast<size_t>(c0) * k, &k);
        }
      }
    }
  }

  /* Compute P = X^T @ SX and cosp/sinp (+ cosp_b/sinp_b for diag branch). */
  int compute_p_and_funcs(int ispin) {
    SpinState &st = spins[ispin];
    const int k = st.k;
    if (k == 0) return 1;
    const size_t kk = static_cast<size_t>(k) * k;

    local_rmT_rm(k, st.X.data(), st.SX.data(), st.buf1.data());
    /* Reduce to rank 0 and broadcast P for bit-identical inputs on all ranks */
    part.mpi.reduce_sum_root0(st.buf1.data(), st.P.data(),
                              static_cast<int>(kk));
    part.mpi.bcast_double(st.P.data(), static_cast<int>(kk));

    /* Fast exact spectral radius bound on P[k x k]: Gershgorin + power iter */
    double gersh = 0.0;
    for (int j = 0; j < k; ++j) {
      double col_sum = 0.0;
      const double *pcol = st.P.data() + static_cast<size_t>(j) * k;
      for (int i = 0; i < k; ++i) col_sum += std::abs(pcol[i]);
      gersh = std::max(gersh, col_sum);
    }
    double max_ev = gersh;
    if (gersh > 0.0) {
      /* 20-step power iteration on symmetric P to match CP2K arnoldi_extremal */
      std::vector<double> v(k, 1.0 / std::sqrt(static_cast<double>(k)));
      std::vector<double> w(k, 0.0);
      const char trN = 'N';
      const double one = 1.0, zero = 0.0;
      const int inc1 = 1;
      double rq = 0.0;
      for (int it = 0; it < 25; ++it) {
        dgemv_(&trN, &k, &k, &one, st.P.data(), &k, v.data(), &inc1, &zero,
               w.data(), &inc1);
        double wn = 0.0, vw = 0.0;
        for (int i = 0; i < k; ++i) {
          wn += w[i] * w[i];
          vw += v[i] * w[i];
        }
        if (wn <= 0.0) {
          rq = 0.0;
          break;
        }
        double nrm = std::sqrt(wn);
        double rq_new = std::abs(vw);
        for (int i = 0; i < k; ++i) v[i] = w[i] / nrm;
        if (it > 2 && std::abs(rq_new - rq) <= 1e-3 * std::max(1.0, rq_new)) {
          rq = rq_new;
          break;
        }
        rq = rq_new;
      }
      /* Conservative 1.02x margin to prevent underestimating Taylor truncation */
      max_ev = std::min(gersh, rq * 1.02);
    }
    st.largest_eval_ub = max_ev;

    int N = 0;
    double num_err = max_ev * 0.5;
    while (num_err > eps_taylor && N <= max_taylor) {
      ++N;
      num_err = num_err * max_ev / static_cast<double>((2 * N + 1) * (2 * N + 2));
    }
    st.taylor_order = N;
    st.do_taylor = (N <= max_taylor);

    if (st.do_taylor) {
      /* Exact qs_ot_p2m_taylor */
      std::memset(st.cosp.data(), 0, kk * sizeof(double));
      std::memset(st.sinp.data(), 0, kk * sizeof(double));
      for (int i = 0; i < k; ++i) {
        st.cosp[i + static_cast<size_t>(i) * k] = 1.0;
        st.sinp[i + static_cast<size_t>(i) * k] = 1.0;
      }
      if (N >= 1) {
        double cosf = -1.0 / 2.0;
        double sinf = -1.0 / 6.0;
        mlir_axpy(kk, 1.0, st.cosp.data(), cosf, st.P.data());
        mlir_axpy(kk, 1.0, st.sinp.data(), sinf, st.P.data());
        if (N >= 2) {
          std::memcpy(st.R.data(), st.P.data(), kk * sizeof(double));
          for (int i = 2; i <= N; ++i) {
            kk_gemm('N', 'N', k, 1.0, st.P.data(), st.R.data(), 0.0,
                    st.buf1.data());
            std::memcpy(st.R.data(), st.buf1.data(), kk * sizeof(double));
            cosf *= -1.0 / static_cast<double>(2 * i * (2 * i - 1));
            sinf *= -1.0 / static_cast<double>(2 * i * (2 * i + 1));
            mlir_axpy(kk, 1.0, st.cosp.data(), cosf, st.R.data());
            mlir_axpy(kk, 1.0, st.sinp.data(), sinf, st.R.data());
          }
        }
      }
    } else {
      /* Exact qs_ot_p2m_diag: rank 0 runs DSYEVD, broadcasts R & evals so ALL
       * ranks have bit-identical eigenvectors even on degenerate eigenvalues! */
      int info = 0;
      if (part.mpi.myrank == 0) {
        std::memcpy(st.R.data(), st.P.data(), kk * sizeof(double));
        const char jobV = 'V', uploU = 'U';
        int lwork = -1, liwork = -1;
        double wq = 0.0;
        int iwq = 0;
        dsyevd_(&jobV, &uploU, &k, st.R.data(), &k, st.evals.data(), &wq,
                &lwork, &iwq, &liwork, &info);
        lwork = std::max(static_cast<int>(wq) + 1, 1 + 6 * k + 2 * k * k);
        liwork = std::max(iwq, 3 + 5 * k);
        std::vector<double> work(static_cast<size_t>(lwork));
        std::vector<int> iwork(static_cast<size_t>(liwork));
        dsyevd_(&jobV, &uploU, &k, st.R.data(), &k, st.evals.data(),
                work.data(), &lwork, iwork.data(), &liwork, &info);
      }
      part.mpi.bcast_int(&info, 1);
      if (info != 0) return 0;
      part.mpi.bcast_double(st.evals.data(), k);
      part.mpi.bcast_double(st.R.data(), static_cast<int>(kk));

      for (int i = 0; i < k; ++i) st.evals[i] = std::max(0.0, st.evals[i]);

      /* Distribute k x k matrix functions across P ranks (1/P FLOPs + 1 Allreduce!) */
      const int P = part.mpi.nprocs;
      const bool dist_k = (P > 1 && k >= 64);
      const int kc0 = dist_k ? (k * part.mpi.myrank) / P : 0;
      const int kc1 = dist_k ? (k * (part.mpi.myrank + 1)) / P : k;
      const int kc = kc1 - kc0;
      st.diag_kc0 = kc0;
      st.diag_kc1 = kc1;

      const double *Rm = st.R.data();
      const double *R_loc = Rm + static_cast<size_t>(kc0) * k;
      double *b1 = st.buf1.data();
      if (!dist_k) {
        /* cosp = R @ diag(cos(sqrt(eval))) @ R^T */
#pragma omp parallel for schedule(static) if (k >= 128)
        for (int j = 0; j < k; ++j) {
          const double d = std::cos(std::sqrt(st.evals[j]));
          const double *rcol = Rm + static_cast<size_t>(j) * k;
          double *bcol = b1 + static_cast<size_t>(j) * k;
          for (int i = 0; i < k; ++i) bcol[i] = rcol[i] * d;
        }
        kk_gemm('N', 'T', k, 1.0, Rm, b1, 0.0, st.cosp.data());

        /* sinp = R @ diag(sinc(sqrt(eval))) @ R^T */
#pragma omp parallel for schedule(static) if (k >= 128)
        for (int j = 0; j < k; ++j) {
          const double d = qs_ot_sinc_scalar(std::sqrt(st.evals[j]));
          const double *rcol = Rm + static_cast<size_t>(j) * k;
          double *bcol = b1 + static_cast<size_t>(j) * k;
          for (int i = 0; i < k; ++i) bcol[i] = rcol[i] * d;
        }
        kk_gemm('N', 'T', k, 1.0, Rm, b1, 0.0, st.sinp.data());
      } else {
        AlignedBuf<double> both_cs(2 * kk);
        const char trN = 'N', trT = 'T';
        const double one = 1.0, zero = 0.0;
        if (kc > 0) {
          OpenBlasSingleThreadGuard blas_guard;
          for (int j = 0; j < kc; ++j) {
            const double d = std::cos(std::sqrt(st.evals[kc0 + j]));
            const double *rcol = R_loc + static_cast<size_t>(j) * k;
            double *bcol = b1 + static_cast<size_t>(j) * k;
            for (int i = 0; i < k; ++i) bcol[i] = rcol[i] * d;
          }
          dgemm_(&trN, &trT, &k, &k, &kc, &one, R_loc, &k, b1, &k, &zero,
                 both_cs.data(), &k);
          for (int j = 0; j < kc; ++j) {
            const double d = qs_ot_sinc_scalar(std::sqrt(st.evals[kc0 + j]));
            const double *rcol = R_loc + static_cast<size_t>(j) * k;
            double *bcol = b1 + static_cast<size_t>(j) * k;
            for (int i = 0; i < k; ++i) bcol[i] = rcol[i] * d;
          }
          dgemm_(&trN, &trT, &k, &k, &kc, &one, R_loc, &k, b1, &k, &zero,
                 both_cs.data() + kk, &k);
        } else {
          std::memset(both_cs.data(), 0, 2 * kk * sizeof(double));
        }
        part.mpi.allreduce_sum(both_cs.data(), static_cast<int>(2 * kk));
        std::memcpy(st.cosp.data(), both_cs.data(), kk * sizeof(double));
        std::memcpy(st.sinp.data(), both_cs.data() + kk, kk * sizeof(double));
      }

      /* Zero-libm vectorized MLIR cosp_b and sinp_b (ONLY local columns kc0..kc1!) */
      eval_p2m_b_matrices_mlir(k, kc0, kc1, st.evals.data(), st.cosp_b.data(),
                               st.sinp_b.data());
    }
    return 1;
  }
};

/*----------------------------------------------------------------------------*/
/* C ABI Entry Points                                                         */
/*----------------------------------------------------------------------------*/
extern "C" {

int cp2k_mlir_ot_is_enabled(void) {
  return cached_toggle(g_ot_enabled, "CP2K_MLIR_OT", 1);
}

int cp2k_mlir_ot_hotelling_enabled(void) {
  return cached_toggle(g_hotelling_enabled, "CP2K_MLIR_OT_HOTELLING", 1);
}

int cp2k_mlir_ot_dm_enabled(void) {
  return cached_toggle(g_dm_enabled, "CP2K_MLIR_OT_DM", 1);
}

void cp2k_mlir_ot_precond_destroy(cp2k_mlir_ot_precond_t **handle) {
  if (handle && *handle) {
    delete *handle;
    *handle = nullptr;
  }
}

int cp2k_mlir_ot_precond_import(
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
                                blk_ptrs)) {
    return 0;
  }
  if (kind == CP2K_MLIR_OT_PRECOND_ALL) {
    if (!full_evals || !occ_evals || n_occ <= 0) return 0;
    if (!pc->op_trans.import_dbcsr(pc->part, is_sym, 1, 0, nblk_loc, row_blk,
                                   col_blk, row_off, col_off, row_sz, col_sz,
                                   blk_ptrs)) {
      return 0;
    }
    pc->full_evals.assign(full_evals, full_evals + n_ao);
    pc->occ_evals.assign(occ_evals, occ_evals + n_occ);
    pc->energy_gap = energy_gap;
  }
  return 1;
}

int cp2k_mlir_ot_hotelling_update(
    cp2k_mlir_ot_precond_t **handle, int f_comm,
    int n_blk_rows, const int *row_blk_size, int n_ao,
    int use_guess, double norm_convergence,
    int a_is_sym, int a_nblk_loc, const int *a_row_blk, const int *a_col_blk,
    const int *a_row_off, const int *a_col_off, const int *a_row_sz,
    const int *a_col_sz, const double *const *a_blk_ptrs,
    int x_is_sym, int x_nblk_loc, const int *x_row_blk, const int *x_col_blk,
    const int *x_row_off, const int *x_col_off, const int *x_row_sz,
    const int *x_col_sz, double *const *x_blk_ptrs) {
  if (!cp2k_mlir_ot_is_enabled() || !cp2k_mlir_ot_hotelling_enabled()) return 0;
  if (!handle || n_ao <= 0 || n_ao > 12288) return 0;

  RowPartition part;
  part.init(f_comm, n_blk_rows, row_blk_size, n_ao);
  const size_t loc_elems =
      static_cast<size_t>(part.my_nrows) * static_cast<size_t>(n_ao);
  if (loc_elems > 32ULL * 1024ULL * 1024ULL) return 0; /* > 256 MiB/rank guard */

  /* Import A into dense 1D row-slab */
  RowSlabOp A_op;
  if (!A_op.import_dbcsr(part, a_is_sym, 0, 1, a_nblk_loc, a_row_blk, a_col_blk,
                         a_row_off, a_col_off, a_row_sz, a_col_sz, a_blk_ptrs)) {
    return 0;
  }

  /* Obtain initial guess X_loc: reuse resident dense preconditioner if present! */
  auto *pc = *handle;
  AlignedBuf<double> X_loc(std::max<size_t>(loc_elems, 1));
  const int cached_ok_loc =
      (use_guess && pc && pc->kind == CP2K_MLIR_OT_PRECOND_SINGLE &&
       pc->op_main.valid && pc->op_main.is_dense && pc->part.n_ao == n_ao &&
       pc->part.my_nrows == part.my_nrows)
          ? 1
          : 0;
  const int use_cached_pc = part.mpi.allreduce_land(cached_ok_loc);
  const int any_x_blk = part.mpi.allreduce_lor(x_nblk_loc > 0 ? 1 : 0);

  if (use_cached_pc) {
    std::memcpy(X_loc.data(), pc->op_main.dense_vals.data(),
                loc_elems * sizeof(double));
  } else if (use_guess && any_x_blk) {
    RowSlabOp X_imp;
    if (!X_imp.import_dbcsr(
            part, x_is_sym, 0, 1, x_nblk_loc, x_row_blk, x_col_blk, x_row_off,
            x_col_off, x_row_sz, x_col_sz,
            reinterpret_cast<const double *const *>(x_blk_ptrs))) {
      return 0;
    }
    std::memcpy(X_loc.data(), X_imp.dense_vals.data(),
                loc_elems * sizeof(double));
  } else {
    std::memset(X_loc.data(), 0, loc_elems * sizeof(double));
    for (int i = 0; i < part.my_nrows; ++i) {
      X_loc[static_cast<size_t>(i) * n_ao + (part.my_row0 + i)] = 1.0;
    }
  }

  AlignedBuf<double> T_loc(std::max<size_t>(loc_elems, 1));
  AlignedBuf<double> tmp2_loc(std::max<size_t>(loc_elems, 1));
  AlignedBuf<double> ring_buf;

  /* T = X @ A */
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
    /* tmp2 = T @ X = X A X */
    ring_dense_matmul(part, tl, xl, tmp2_loc.data(), ring_buf);
    /* X_{n+1} = 2*X - tmp2 */
    mlir_axpy(loc_elems, 2.0, xl, -1.0, tmp2_loc.data());
    min_ev = min_ev * (2.0 - min_ev);
    if (std::abs(min_ev - 1.0) < norm_convergence) {
      converged = true;
      break;
    }
    /* Schulz eigenvalue acceleration (matching CP2K invert_Hotelling) */
    const double accel = 2.0 / (min_ev + 1.0);
    min_ev *= accel;
#pragma omp parallel for schedule(static) if (loc_elems >= 16384)
    for (size_t i = 0; i < loc_elems; ++i) xl[i] *= accel;
    /* T = X @ A */
    ring_dense_matmul(part, xl, A_op.dense_vals.data(), tl, ring_buf);
  }
  if (!converged) return 0;

  /* Symmetrize X = 0.5 * (X + X^T) just like CP2K invert_Hotelling! */
  symmetrize_1d_row_slab(part, xl);

  /* Store converged dense X_loc directly in persistent PrecondCache! */
  if (!pc || pc->part.n_ao != n_ao || pc->part.n_blk_rows != n_blk_rows) {
    delete pc;
    pc = new cp2k_mlir_ot_precond();
    pc->part = part;
    *handle = pc;
  }
  pc->kind = CP2K_MLIR_OT_PRECOND_SINGLE;
  pc->op_main.valid = true;
  pc->op_main.is_dense = true;
  pc->op_main.cached_hash = 0; /* force rebuild if DBCSR import ever called */
  pc->op_main.dense_vals.ensure(std::max<size_t>(loc_elems, 1));
  std::memcpy(pc->op_main.dense_vals.data(), xl, loc_elems * sizeof(double));

  /* Also scatter X_loc back into existing DBCSR blocks of preconditioner_env%dbcsr_matrix
   * so any fallback/non-OT consumer sees the exact updated inverse! */
  if (any_x_blk) {
    const int P = part.mpi.nprocs;
    std::vector<int> req_cnt(P, 0);
    for (int b = 0; b < x_nblk_loc; ++b) {
      req_cnt[part.blk_owner[x_row_blk[b]]] += 4;
    }
    std::vector<int> req_disp(P, 0), srv_cnt(P, 0), srv_disp(P, 0);
    int tot_req = 0;
    for (int p = 0; p < P; ++p) {
      req_disp[p] = tot_req;
      tot_req += req_cnt[p];
    }
    std::vector<int> req_meta(static_cast<size_t>(std::max(tot_req, 1)));
    std::vector<int> cur = req_disp;
    std::vector<int> req_blk_order(static_cast<size_t>(std::max(x_nblk_loc, 1)));
    std::vector<int> recv_val_cnt(P, 0), recv_val_disp(P, 0);
    for (int b = 0; b < x_nblk_loc; ++b) {
      const int dst = part.blk_owner[x_row_blk[b]];
      const int mpos = cur[dst];
      req_meta[mpos + 0] = x_row_off[b];
      req_meta[mpos + 1] = x_col_off[b];
      req_meta[mpos + 2] = x_row_sz[b];
      req_meta[mpos + 3] = x_col_sz[b];
      req_blk_order[mpos / 4] = b;
      cur[dst] += 4;
      recv_val_cnt[dst] += x_row_sz[b] * x_col_sz[b];
    }
#ifdef __parallel
    if (P > 1) {
      MPI_Alltoall(req_cnt.data(), 1, MPI_INT, srv_cnt.data(), 1, MPI_INT,
                   part.mpi.comm);
    } else {
      srv_cnt = req_cnt;
    }
#else
    srv_cnt = req_cnt;
#endif
    int tot_srv = 0;
    for (int p = 0; p < P; ++p) {
      srv_disp[p] = tot_srv;
      tot_srv += srv_cnt[p];
    }
    std::vector<int> srv_meta(static_cast<size_t>(std::max(tot_srv, 1)));
#ifdef __parallel
    if (P > 1) {
      MPI_Alltoallv(req_meta.data(), req_cnt.data(), req_disp.data(), MPI_INT,
                    srv_meta.data(), srv_cnt.data(), srv_disp.data(), MPI_INT,
                    part.mpi.comm);
    } else if (tot_srv > 0) {
      std::memcpy(srv_meta.data(), req_meta.data(),
                  static_cast<size_t>(tot_srv) * sizeof(int));
    }
#else
    if (tot_srv > 0) {
      std::memcpy(srv_meta.data(), req_meta.data(),
                  static_cast<size_t>(tot_srv) * sizeof(int));
    }
#endif
    std::vector<int> send_val_cnt(P, 0), send_val_disp(P, 0);
    int tot_send_vals = 0, tot_recv_vals = 0;
    for (int p = 0; p < P; ++p) {
      send_val_disp[p] = tot_send_vals;
      for (int m = srv_disp[p]; m < srv_disp[p] + srv_cnt[p]; m += 4) {
        send_val_cnt[p] += srv_meta[m + 2] * srv_meta[m + 3];
      }
      tot_send_vals += send_val_cnt[p];
      recv_val_disp[p] = tot_recv_vals;
      tot_recv_vals += recv_val_cnt[p];
    }
    AlignedBuf<double> svals(std::max<size_t>(tot_send_vals, 1));
    AlignedBuf<double> rvals(std::max<size_t>(tot_recv_vals, 1));
    int pos = 0;
    for (int m = 0; m < tot_srv; m += 4) {
      const int ro_loc = srv_meta[m + 0] - part.my_row0;
      const int co = srv_meta[m + 1];
      const int rs = srv_meta[m + 2];
      const int cs = srv_meta[m + 3];
      /* Pack in DBCSR col-major [rs x cs] */
      for (int c = 0; c < cs; ++c) {
        for (int r = 0; r < rs; ++r) {
          svals[pos++] = xl[static_cast<size_t>(ro_loc + r) * n_ao + (co + c)];
        }
      }
    }
#ifdef __parallel
    if (P > 1) {
      MPI_Alltoallv(svals.data(), send_val_cnt.data(), send_val_disp.data(),
                    MPI_DOUBLE, rvals.data(), recv_val_cnt.data(),
                    recv_val_disp.data(), MPI_DOUBLE, part.mpi.comm);
    } else if (tot_recv_vals > 0) {
      std::memcpy(rvals.data(), svals.data(),
                  static_cast<size_t>(tot_recv_vals) * sizeof(double));
    }
#else
    if (tot_recv_vals > 0) {
      std::memcpy(rvals.data(), svals.data(),
                  static_cast<size_t>(tot_recv_vals) * sizeof(double));
    }
#endif
    int rpos = 0;
    for (int i = 0; i < x_nblk_loc; ++i) {
      const int b = req_blk_order[i];
      const int elems = x_row_sz[b] * x_col_sz[b];
      std::memcpy(x_blk_ptrs[b], rvals.data() + rpos,
                  static_cast<size_t>(elems) * sizeof(double));
      rpos += elems;
    }
  }
  return 1;
}

cp2k_mlir_ot_session_t *cp2k_mlir_ot_session_create(
    int f_comm, int nspin, int n_blk_rows, const int *row_blk_size, int n_ao,
    const int *k_per_spin, int ot_method_id, int diis_m, int safer_diis,
    double ds_min, double eps_taylor, int max_taylor, int has_unit_metric,
    int occupation_precond) {
  if (!cp2k_mlir_ot_is_enabled()) return nullptr;
  if (nspin <= 0 || nspin > 2 || n_ao <= 0 || n_ao > 32768 || n_blk_rows <= 0)
    return nullptr;
  int k_max = 0;
  for (int s = 0; s < nspin; ++s) {
    if (k_per_spin[s] <= 0 || k_per_spin[s] > 2048) return nullptr;
    k_max = std::max(k_max, k_per_spin[s]);
  }
  /* Guard shared full_buf <= 256 MiB */
  if (static_cast<size_t>(n_ao) * k_max > 32ULL * 1024ULL * 1024ULL)
    return nullptr;

  auto *sess = new cp2k_mlir_ot_session();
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
  sess->full_buf.ensure(static_cast<size_t>(n_ao) * k_max);
  sess->spins.resize(static_cast<size_t>(nspin));
  const bool use_dx = (ot_method_id == 1 || ot_method_id == 2);
  const bool use_gx_old = (ot_method_id == 1);
  for (int s = 0; s < nspin; ++s) {
    sess->spins[s].allocate(sess->part, k_per_spin[s], sess->diis_m, use_dx,
                            use_gx_old);
  }
  return sess;
}

void cp2k_mlir_ot_session_destroy(cp2k_mlir_ot_session_t **session) {
  if (session && *session) {
    delete *session;
    *session = nullptr;
  }
}

int cp2k_mlir_ot_session_set_s(
    cp2k_mlir_ot_session_t *session, int is_sym, int nblk_loc,
    const int *row_blk, const int *col_blk, const int *row_off,
    const int *col_off, const int *row_sz, const int *col_sz,
    const double *const *blk_ptrs) {
  if (!session) return 0;
  if (session->has_unit_metric) return 1;
  return session->S_op.import_dbcsr(session->part, is_sym, 0, 0, nblk_loc,
                                    row_blk, col_blk, row_off, col_off, row_sz,
                                    col_sz, blk_ptrs)
             ? 1
             : 0;
}

static void import_nk_from_dbcsr_impl(const RowPartition &part, int k,
                                      int nblk_loc, const int *row_off,
                                      const int *col_off, const int *row_sz,
                                      const int *col_sz,
                                      const double *const *blk_ptrs,
                                      double *dst_loc) {
  const int P = part.mpi.nprocs;
  std::vector<int> msc(P, 0), vsc(P, 0);
  for (int b = 0; b < nblk_loc; ++b) {
    const int dst = part.owner_of_row(row_off[b]);
    msc[dst] += 4;
    vsc[dst] += row_sz[b] * col_sz[b];
  }
  std::vector<int> msd(P, 0), vsd(P, 0), mrc(P, 0), mrd(P, 0), vrc(P, 0), vrd(P, 0);
  int tot_ms = 0, tot_vs = 0;
  for (int p = 0; p < P; ++p) {
    msd[p] = tot_ms;
    tot_ms += msc[p];
    vsd[p] = tot_vs;
    tot_vs += vsc[p];
  }
  std::vector<int> msend(static_cast<size_t>(std::max(tot_ms, 1)));
  AlignedBuf<double> vsend(static_cast<size_t>(std::max(tot_vs, 1)));
  std::vector<int> cm = msd, cv = vsd;
  for (int b = 0; b < nblk_loc; ++b) {
    const int dst = part.owner_of_row(row_off[b]);
    const int mp = cm[dst];
    msend[mp + 0] = row_off[b];
    msend[mp + 1] = col_off[b];
    msend[mp + 2] = row_sz[b];
    msend[mp + 3] = col_sz[b];
    cm[dst] += 4;
    double *dp = vsend.data() + cv[dst];
    const double *sp = blk_ptrs[b];
    const int rs = row_sz[b], cs = col_sz[b];
    for (int r = 0; r < rs; ++r)
      for (int c = 0; c < cs; ++c)
        dp[r * cs + c] = sp[r + c * rs];
    cv[dst] += rs * cs;
  }
#ifdef __parallel
  if (P > 1) {
    MPI_Alltoall(msc.data(), 1, MPI_INT, mrc.data(), 1, MPI_INT, part.mpi.comm);
    MPI_Alltoall(vsc.data(), 1, MPI_INT, vrc.data(), 1, MPI_INT, part.mpi.comm);
  } else {
    mrc = msc;
    vrc = vsc;
  }
#else
  mrc = msc;
  vrc = vsc;
#endif
  int tot_mr = 0, tot_vr = 0;
  for (int p = 0; p < P; ++p) {
    mrd[p] = tot_mr;
    tot_mr += mrc[p];
    vrd[p] = tot_vr;
    tot_vr += vrc[p];
  }
  std::vector<int> mrecv(static_cast<size_t>(std::max(tot_mr, 1)));
  AlignedBuf<double> vrecv(static_cast<size_t>(std::max(tot_vr, 1)));
#ifdef __parallel
  if (P > 1) {
    MPI_Alltoallv(msend.data(), msc.data(), msd.data(), MPI_INT, mrecv.data(),
                  mrc.data(), mrd.data(), MPI_INT, part.mpi.comm);
    MPI_Alltoallv(vsend.data(), vsc.data(), vsd.data(), MPI_DOUBLE,
                  vrecv.data(), vrc.data(), vrd.data(), MPI_DOUBLE,
                  part.mpi.comm);
  } else {
    if (tot_mr > 0) std::memcpy(mrecv.data(), msend.data(), tot_mr * sizeof(int));
    if (tot_vr > 0) std::memcpy(vrecv.data(), vsend.data(), tot_vr * sizeof(double));
  }
#else
  if (tot_mr > 0) std::memcpy(mrecv.data(), msend.data(), tot_mr * sizeof(int));
  if (tot_vr > 0) std::memcpy(vrecv.data(), vsend.data(), tot_vr * sizeof(double));
#endif

  const size_t nk = static_cast<size_t>(part.my_nrows) * k;
  std::memset(dst_loc, 0, nk * sizeof(double));
  int vp = 0;
  for (int m = 0; m < tot_mr; m += 4) {
    const int ro_loc = mrecv[m + 0] - part.my_row0;
    const int co = mrecv[m + 1];
    const int rs = mrecv[m + 2];
    const int cs = mrecv[m + 3];
    for (int r = 0; r < rs; ++r) {
      std::memcpy(dst_loc + static_cast<size_t>(ro_loc + r) * k + co,
                  vrecv.data() + vp + r * cs,
                  static_cast<size_t>(cs) * sizeof(double));
    }
    vp += rs * cs;
  }
}

int cp2k_mlir_ot_session_init_spin(
    cp2k_mlir_ot_session_t *session, int ispin, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, const double *const *blk_ptrs) {
  if (!session || ispin < 0 || ispin >= session->nspin) return 0;
  SpinState &st = session->spins[ispin];
  const RowPartition &part = session->part;
  const int k = st.k;
  const size_t nk = static_cast<size_t>(part.my_nrows) * k;

  import_nk_from_dbcsr_impl(part, k, nblk_loc, row_off, col_off, row_sz, col_sz,
                            blk_ptrs, st.C0.data());

  /* C = C0, X = 0, SX = 0, SC0 = S @ C0 */
  std::memcpy(st.C.data(), st.C0.data(), nk * sizeof(double));
  std::memset(st.X.data(), 0, nk * sizeof(double));
  std::memset(st.SX.data(), 0, nk * sizeof(double));
  std::memset(st.GX.data(), 0, nk * sizeof(double));
  if (st.use_dx) std::memset(st.DX.data(), 0, nk * sizeof(double));
  if (st.use_gx_old) std::memset(st.GX_old.data(), 0, nk * sizeof(double));
  st.os_valid = false;
  st.hc_ready = false;
  st.hc_ever_set = false;

  if (session->has_unit_metric) {
    std::memcpy(st.SC0.data(), st.C0.data(), nk * sizeof(double));
    session->full_buf_c_spin = -1;
  } else {
    part.mpi.allgatherv_double(st.C0.data(), part.my_nrows * k,
                               session->full_buf.data(), st.ag_counts.data(),
                               st.ag_displs.data());
    session->S_op.multiply(part, k, session->full_buf.data(), st.SC0.data());
    session->full_buf_c_spin = ispin; /* full_buf now holds C == C0 for ispin! */
  }

  /* P = 0 -> cosp = I, sinp = I, do_taylor = true, taylor_order = 0 */
  const size_t kk = static_cast<size_t>(k) * k;
  std::memset(st.P.data(), 0, kk * sizeof(double));
  std::memset(st.cosp.data(), 0, kk * sizeof(double));
  std::memset(st.sinp.data(), 0, kk * sizeof(double));
  for (int i = 0; i < k; ++i) {
    st.cosp[i + static_cast<size_t>(i) * k] = 1.0;
    st.sinp[i + static_cast<size_t>(i) * k] = 1.0;
  }
  st.do_taylor = true;
  st.taylor_order = 0;
  st.largest_eval_ub = 0.0;
  return 1;
}

void cp2k_mlir_ot_session_set_precond(
    cp2k_mlir_ot_session_t *session, int ispin,
    cp2k_mlir_ot_precond_t *precond) {
  if (!session || ispin < 0 || ispin >= session->nspin) return;
  if (session->spins[ispin].precond != precond) {
    session->spins[ispin].precond = precond;
    session->spins[ispin].os_valid = false;
  }
}

void cp2k_mlir_ot_session_set_active(cp2k_mlir_ot_session_t *session,
                                     int active) {
  if (session) session->active = (active != 0);
}

int cp2k_mlir_ot_session_is_active(const cp2k_mlir_ot_session_t *session) {
  return (session && session->active) ? 1 : 0;
}

int cp2k_mlir_ot_calc_hc(
    cp2k_mlir_ot_session_t *session, int ispin, int is_sym, int nblk_loc,
    const int *row_blk, const int *col_blk, const int *row_off,
    const int *col_off, const int *row_sz, const int *col_sz,
    const double *const *blk_ptrs) {
  if (!session || !session->active || ispin < 0 || ispin >= session->nspin)
    return 0;
  SpinState &st = session->spins[ispin];
  if (!st.H_op.import_dbcsr(session->part, is_sym, 0, 0, nblk_loc, row_blk,
                            col_blk, row_off, col_off, row_sz, col_sz,
                            blk_ptrs)) {
    return 0;
  }
  if (session->full_buf_c_spin != ispin) {
    session->part.mpi.allgatherv_double(
        st.C.data(), session->part.my_nrows * st.k, session->full_buf.data(),
        st.ag_counts.data(), st.ag_displs.data());
    session->full_buf_c_spin = ispin;
  }
  st.H_op.multiply(session->part, st.k, session->full_buf.data(), st.HC.data());
  st.hc_ready = true;
  st.hc_ever_set = true;
  return 1;
}

int cp2k_mlir_ot_import_hc(
    cp2k_mlir_ot_session_t *session, int ispin, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, const double *const *blk_ptrs) {
  if (!session || ispin < 0 || ispin >= session->nspin) return 0;
  SpinState &st = session->spins[ispin];
  import_nk_from_dbcsr_impl(session->part, st.k, nblk_loc, row_off, col_off,
                            row_sz, col_sz, blk_ptrs, st.HC.data());
  st.hc_ready = true;
  st.hc_ever_set = true;
  return 1;
}

int cp2k_mlir_ot_is_hc_ready(const cp2k_mlir_ot_session_t *session, int ispin) {
  if (!session || ispin < 0 || ispin >= session->nspin) return 0;
  return session->spins[ispin].hc_ready ? 1 : 0;
}

int cp2k_mlir_ot_compute_derivative(
    cp2k_mlir_ot_session_t *session, int ispin, const double *scaling_factor,
    int use_dx, double *grad_contrib) {
  if (!session || ispin < 0 || ispin >= session->nspin) return 0;
  SpinState &st = session->spins[ispin];
  if (!st.hc_ready) return 0;
  const int my_m = session->part.my_nrows;
  const int k = st.k;
  const size_t nk = static_cast<size_t>(my_m) * k;
  const size_t kk = static_cast<size_t>(k) * k;

  /* Scale HC by scaling_factor[j] (replaces DBCSR matrix_dedc_scaled copy!) */
  const double *hc_in = st.HC.data();
  double *hc = st.HC_scaled.data();
#pragma omp parallel for schedule(static) if (my_m >= 32)
  for (int i = 0; i < my_m; ++i) {
    const double *src = hc_in + static_cast<size_t>(i) * k;
    double *dst = hc + static_cast<size_t>(i) * k;
    for (int j = 0; j < k; ++j) dst[j] = src[j] * scaling_factor[j];
  }

  /* 1. GX = HC @ sinp (local DGEMM, zero MPI!) */
  session->local_rm_cm(k, 1.0, hc, st.sinp.data(), 0.0, st.GX.data());

  if (st.do_taylor) {
    if (st.taylor_order > 0) {
      /* Compute M_x = HC^T @ X and M_c0 = HC^T @ C0 -> ONE fused Allreduce! */
      AlignedBuf<double> both(std::max<size_t>(2 * kk, 1));
      session->local_rmT_rm(k, hc, st.X.data(), both.data());
      session->local_rmT_rm(k, hc, st.C0.data(), both.data() + kk);
      session->part.mpi.allreduce_sum(both.data(), static_cast<int>(2 * kk));

      double *R_acc = st.R.data();
      double *left = st.cosp_b.data();
      double *right = st.sinp_b.data();
      double *b1 = st.buf1.data();
      std::memset(R_acc, 0, kk * sizeof(double));

      /* X term: left = M_x + M_x^T */
      const double *mx = both.data();
      for (int j = 0; j < k; ++j)
        for (int i = 0; i < k; ++i)
          left[i + static_cast<size_t>(j) * k] =
              mx[i + static_cast<size_t>(j) * k] +
              mx[j + static_cast<size_t>(i) * k];
      std::memcpy(right, left, kk * sizeof(double));
      double sinf = -1.0 / 6.0;
      mlir_axpy(kk, 1.0, R_acc, sinf, left);
      for (int ord = 2; ord <= st.taylor_order; ++ord) {
        sinf *= -1.0 / static_cast<double>(2 * ord * (2 * ord + 1));
        session->kk_gemm('N', 'N', k, 1.0, st.P.data(), left, 0.0, b1);
        session->kk_gemm('N', 'N', k, 1.0, right, st.P.data(), 0.0, left);
        std::memcpy(right, left, kk * sizeof(double));
        mlir_axpy(kk, 1.0, left, 1.0, b1);
        mlir_axpy(kk, 1.0, R_acc, sinf, left);
      }

      /* C0 term: left = M_c0 + M_c0^T */
      const double *mc = both.data() + kk;
      for (int j = 0; j < k; ++j)
        for (int i = 0; i < k; ++i)
          left[i + static_cast<size_t>(j) * k] =
              mc[i + static_cast<size_t>(j) * k] +
              mc[j + static_cast<size_t>(i) * k];
      std::memcpy(right, left, kk * sizeof(double));
      double cosf = -1.0 / 2.0;
      mlir_axpy(kk, 1.0, R_acc, cosf, left);
      for (int ord = 2; ord <= st.taylor_order; ++ord) {
        cosf *= -1.0 / static_cast<double>(2 * ord * (2 * ord - 1));
        session->kk_gemm('N', 'N', k, 1.0, st.P.data(), left, 0.0, b1);
        session->kk_gemm('N', 'N', k, 1.0, right, st.P.data(), 0.0, left);
        std::memcpy(right, left, kk * sizeof(double));
        mlir_axpy(kk, 1.0, left, 1.0, b1);
        mlir_axpy(kk, 1.0, R_acc, cosf, left);
      }

      /* GX += SX @ R_acc */
      session->local_rm_cm(k, 1.0, st.SX.data(), R_acc, 1.0, st.GX.data());
    }
  } else {
    /* Diag branch: M_x = HC^T @ X, M_c0 = HC^T @ C0 -> ONE fused Allreduce! */
    AlignedBuf<double> both(std::max<size_t>(2 * kk, 1));
    session->local_rmT_rm(k, hc, st.X.data(), both.data());
    session->local_rmT_rm(k, hc, st.C0.data(), both.data() + kk);
    session->part.mpi.allreduce_sum(both.data(), static_cast<int>(2 * kk));

    const int kc0 = st.diag_kc0;
    const int kc1 = st.diag_kc1;
    const int kc = kc1 - kc0;
    const bool dist_k = (kc0 != 0 || kc1 != k);

    if (!dist_k) {
      /* Ox = R^T @ M_x @ R (buf2), Oc = R^T @ M_c0 @ R (buf4) */
      session->kk_gemm('N', 'N', k, 1.0, both.data(), st.R.data(), 0.0,
                       st.buf1.data());
      session->kk_gemm('T', 'N', k, 1.0, st.R.data(), st.buf1.data(), 0.0,
                       st.buf2.data());
      session->kk_gemm('N', 'N', k, 1.0, both.data() + kk, st.R.data(), 0.0,
                       st.buf1.data());
      session->kk_gemm('T', 'N', k, 1.0, st.R.data(), st.buf1.data(), 0.0,
                       st.buf4.data());

      /* Fused MLIR: buf3 = buf2 * sinp_b + buf4 * cosp_b */
      mlir_diag_combine_b(kk, st.buf2.data(), st.sinp_b.data(), st.buf4.data(),
                          st.cosp_b.data(), st.buf3.data());

      /* Back-transform: B = R @ buf3 @ R^T */
      session->kk_gemm('N', 'T', k, 1.0, st.buf3.data(), st.R.data(), 0.0,
                       st.buf1.data());
      session->kk_gemm('N', 'N', k, 1.0, st.R.data(), st.buf1.data(), 0.0,
                       st.buf3.data());
    } else {
      /* Distributed 1/P column-slab back-transform: B = sum_r (R @ comb_r) @ R_r^T */
      const char trN = 'N', trT = 'T';
      const double one = 1.0, zero = 0.0;
      if (kc > 0) {
        const double *R_loc = st.R.data() + static_cast<size_t>(kc0) * k;
        {
          OpenBlasSingleThreadGuard blas_guard;
          dgemm_(&trN, &trN, &k, &kc, &k, &one, both.data(), &k, R_loc, &k,
                 &zero, st.buf1.data(), &k);
          dgemm_(&trT, &trN, &k, &kc, &k, &one, st.R.data(), &k, st.buf1.data(),
                 &k, &zero, st.buf2.data(), &k);
          dgemm_(&trN, &trN, &k, &kc, &k, &one, both.data() + kk, &k, R_loc, &k,
                 &zero, st.buf1.data(), &k);
          dgemm_(&trT, &trN, &k, &kc, &k, &one, st.R.data(), &k, st.buf1.data(),
                 &k, &zero, st.buf4.data(), &k);
        }
        mlir_diag_combine_b(static_cast<size_t>(k) * kc, st.buf2.data(),
                            st.sinp_b.data(), st.buf4.data(), st.cosp_b.data(),
                            st.buf3.data());
        {
          OpenBlasSingleThreadGuard blas_guard;
          /* buf1[k x kc] = R @ comb_loc; buf2[k x k] = buf1 @ R_loc^T */
          dgemm_(&trN, &trN, &k, &kc, &k, &one, st.R.data(), &k, st.buf3.data(),
                 &k, &zero, st.buf1.data(), &k);
          dgemm_(&trN, &trT, &k, &k, &kc, &one, st.buf1.data(), &k, R_loc, &k,
                 &zero, st.buf3.data(), &k);
        }
      } else {
        std::memset(st.buf3.data(), 0, kk * sizeof(double));
      }
      session->part.mpi.allreduce_sum(st.buf3.data(), static_cast<int>(kk));
    }
    double *B = st.buf3.data();
    double *Bsym = st.buf1.data();
    for (int j = 0; j < k; ++j)
      for (int i = 0; i < k; ++i)
        Bsym[i + static_cast<size_t>(j) * k] =
            B[i + static_cast<size_t>(j) * k] +
            B[j + static_cast<size_t>(i) * k];

    /* GX += SX @ Bsym (local DGEMM, zero MPI!) */
    session->local_rm_cm(k, 1.0, st.SX.data(), Bsym, 1.0, st.GX.data());
  }

  /* 2. Orthogonalize GX against SC0 (with optional preconditioner metric) */
  const double *target = st.SC0.data();
  if (st.precond && st.precond->kind != CP2K_MLIR_OT_PRECOND_NONE) {
    target = st.PSC0.data();
  }
  if (!st.os_valid) {
    if (st.precond && st.precond->kind != CP2K_MLIR_OT_PRECOND_NONE) {
      session->full_buf_c_spin = -1;
      st.precond->apply(k, st.SC0.data(), session->full_buf.data(),
                        st.ag_counts, st.ag_displs, st.PSC0.data());
    }
    session->local_rmT_rm(k, st.SC0.data(), target, st.buf1.data());
    session->part.mpi.reduce_sum_root0(st.buf1.data(), st.OS.data(),
                                       static_cast<int>(kk));
    int info = 0;
    if (session->part.mpi.myrank == 0) {
      const char uploU = 'U';
      dpotrf_(&uploU, &k, st.OS.data(), &k, &info);
      if (info == 0) dpotri_(&uploU, &k, st.OS.data(), &k, &info);
      if (info == 0) {
        double *os = st.OS.data();
        for (int j = 0; j < k; ++j)
          for (int i = j + 1; i < k; ++i)
            os[i + static_cast<size_t>(j) * k] =
                os[j + static_cast<size_t>(i) * k];
      }
    }
    session->part.mpi.bcast_int(&info, 1);
    if (info != 0) return 0;
    session->part.mpi.bcast_double(st.OS.data(), static_cast<int>(kk));
    st.os_valid = true;
  }

  /* tmp1 = target^T @ GX, tmp2 = OS @ tmp1, GX -= SC0 @ tmp2 */
  session->local_rmT_rm(k, target, st.GX.data(), st.buf1.data());
  session->part.mpi.allreduce_sum(st.buf1.data(), static_cast<int>(kk));
  session->kk_gemm('N', 'N', k, 1.0, st.OS.data(), st.buf1.data(), 0.0,
                   st.buf2.data());
  session->local_rm_cm(k, -1.0, st.SC0.data(), st.buf2.data(), 1.0,
                       st.GX.data());

  /* Gradient along direction (ot_mini lines 100-127) */
  if (grad_contrib) {
    double g = 0.0;
    if (use_dx) {
      if (st.DX.data() != nullptr) {
        g = local_dot(nk, st.GX.data(), st.DX.data());
        session->part.mpi.allreduce_sum(&g, 1);
      }
    } else {
      g = -local_dot(nk, st.GX.data(), st.GX.data());
      session->part.mpi.allreduce_sum(&g, 1);
    }
    *grad_contrib = g;
  }
  return 1;
}

int cp2k_mlir_ot_diis_step(
    cp2k_mlir_ot_session_t *session, int *diis_iter_inout, double ds_min,
    double *ls_diis, int ld_diis, double *gnorm_out, double *delta_out,
    double *gradient_out, int *is_sd_out, int *singular_out, int *neg_prec_out) {
  if (!session || session->diis_m <= 0) return 0;
  const int nspin = session->nspin;
  const int diis_m = session->diis_m;
  const int diis_iter = *diis_iter_inout;
  const int diis_bound = std::min(diis_iter + 1, diis_m);
  const int j = diis_iter % diis_m; /* 0-based circular slot */
  const int my_m = session->part.my_nrows;

  *is_sd_out = 0;
  *singular_out = 0;
  *neg_prec_out = 0;

  /* 1. Copy X -> H_X[j], apply preconditioner -> H_E[j], compute gnorm + scale H_E[j] */
  double gnorm_loc = 0.0;
  int64_t k_total = 0;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = session->spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    k_total += st.k;
    std::memcpy(st.H_X[j].data(), st.X.data(), nk * sizeof(double));
    if (st.precond && st.precond->kind != CP2K_MLIR_OT_PRECOND_NONE) {
      session->full_buf_c_spin = -1;
      st.precond->apply(st.k, st.GX.data(), session->full_buf.data(),
                        st.ag_counts, st.ag_displs, st.H_E[j].data());
      gnorm_loc += mlir_scale_dot(nk, st.GX.data(), st.H_E[j].data(), -ds_min,
                                  st.H_E[j].data());
    } else {
      gnorm_loc += mlir_scale_dot(nk, st.GX.data(), st.GX.data(), -ds_min,
                                  st.H_E[j].data());
    }
  }

  /* 2. Batched local dots: dot(GX, H_E[i]) for i=0..diis_bound-1, plus gnorm & tr_xold_gx
   *    Reduced in ONE single tiny MPI_Allreduce! */
  std::vector<double> dots(static_cast<size_t>(diis_bound + 2), 0.0);
  dots[diis_bound] = gnorm_loc;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = session->spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    const double *gx = st.GX.data();
    const double *hxj = st.H_X[j].data();
    for (int i = 0; i < diis_bound; ++i) {
      dots[i] += local_dot(nk, gx, st.H_E[i].data());
    }
    if (session->safer_diis) {
      dots[diis_bound + 1] += local_dot(nk, hxj, gx);
    }
  }
  session->part.mpi.allreduce_sum(dots.data(), diis_bound + 2);

  const double gnorm = dots[diis_bound];
  const double tr_xold_gx = dots[diis_bound + 1];
  if (gnorm < 0.0) *neg_prec_out = 1;
  *gnorm_out = gnorm;
  const int64_t nk_tot = static_cast<int64_t>(session->part.n_ao) * k_total;
  if (nk_tot > 0) {
    *delta_out = std::sqrt(std::abs(gnorm) / static_cast<double>(nk_tot));
    *gradient_out = -gnorm;
  } else {
    *delta_out = 0.0;
    *gradient_out = 0.0;
  }

  /* 3. Update ls_diis (Fortran col-major ld_diis x ld_diis) and solve on rank 0 */
  for (int i = 0; i < diis_bound; ++i) {
    const double val = -ds_min * dots[i];
    ls_diis[i + j * ld_diis] = val;
    ls_diis[j + i * ld_diis] = val;
    ls_diis[i + diis_bound * ld_diis] = 1.0;
    ls_diis[diis_bound + i * ld_diis] = 1.0;
  }
  ls_diis[diis_bound + diis_bound * ld_diis] = 0.0;

  const int nsys = diis_bound + 1;
  std::vector<double> c_diis(static_cast<size_t>(nsys), 0.0);
  int info = 0;
  if (session->part.mpi.myrank == 0) {
    std::vector<double> lss(static_cast<size_t>(nsys) * nsys);
    for (int col = 0; col < nsys; ++col)
      for (int row = 0; row < nsys; ++row)
        lss[row + col * nsys] = ls_diis[row + col * ld_diis];
    c_diis[diis_bound] = 1.0;
    std::vector<int> ipiv(static_cast<size_t>(nsys));
    int nrhs = 1;
    dgesv_(&nsys, &nrhs, lss.data(), &nsys, ipiv.data(), c_diis.data(), &nsys,
           &info);
  }
  session->part.mpi.bcast_int(&info, 1);
  session->part.mpi.bcast_double(c_diis.data(), nsys);

  bool do_sd = false;
  if (info != 0) {
    do_sd = true;
    *singular_out = 1;
  } else {
    /* 4. Fused MLIR linear combination X = sum c_i*(H_E[i]+H_X[i]) + dot(X, GX)! */
    double tr_xnew_gx_loc = 0.0;
    std::vector<const double *> he_ptrs(static_cast<size_t>(diis_bound));
    std::vector<const double *> hx_ptrs(static_cast<size_t>(diis_bound));
    for (int s = 0; s < nspin; ++s) {
      SpinState &st = session->spins[s];
      const size_t nk = static_cast<size_t>(my_m) * st.k;
      for (int i = 0; i < diis_bound; ++i) {
        he_ptrs[i] = st.H_E[i].data();
        hx_ptrs[i] = st.H_X[i].data();
      }
      tr_xnew_gx_loc += mlir_diis_comb_dot(nk, diis_bound, he_ptrs.data(),
                                           hx_ptrs.data(), c_diis.data(),
                                           st.GX.data(), st.X.data());
    }
    *diis_iter_inout = diis_iter + 1;
    if (session->safer_diis) {
      double tr_xnew_gx = tr_xnew_gx_loc;
      session->part.mpi.allreduce_sum(&tr_xnew_gx, 1);
      if (tr_xnew_gx - tr_xold_gx > 0.0) do_sd = true;
    }
  }

  if (do_sd) {
    *is_sd_out = 1;
    for (int s = 0; s < nspin; ++s) {
      SpinState &st = session->spins[s];
      const size_t nk = static_cast<size_t>(my_m) * st.k;
      const double *hej = st.H_E[j].data();
      const double *hxj = st.H_X[j].data();
      double *x = st.X.data();
#pragma omp parallel for schedule(static) if (nk >= 16384)
      for (size_t i = 0; i < nk; ++i) x[i] = hej[i] + hxj[i];
    }
  }
  return 1;
}

int cp2k_mlir_ot_cg_direction(
    cp2k_mlir_ot_session_t *session, double *gnorm_inout, double *gnorm_old_inout,
    double *delta_out, double *gradient_inout, int *neg_prec_out) {
  if (!session) return 0;
  const int nspin = session->nspin;
  const int my_m = session->part.my_nrows;
  *neg_prec_out = 0;

  double gnorm_cross_loc = 0.0;
  double gnorm_loc = 0.0;
  int64_t k_total = 0;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = session->spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    k_total += st.k;
    gnorm_cross_loc += local_dot(nk, st.GX.data(), st.GX_old.data());
  }

  for (int s = 0; s < nspin; ++s) {
    SpinState &st = session->spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    if (st.precond && st.precond->kind != CP2K_MLIR_OT_PRECOND_NONE) {
      session->full_buf_c_spin = -1;
      st.precond->apply(st.k, st.GX.data(), session->full_buf.data(),
                        st.ag_counts, st.ag_displs, st.GX_old.data());
      gnorm_loc += local_dot(nk, st.GX.data(), st.GX_old.data());
      std::memcpy(st.GX.data(), st.GX_old.data(), nk * sizeof(double));
    } else {
      gnorm_loc += local_dot(nk, st.GX.data(), st.GX.data());
      std::memcpy(st.GX_old.data(), st.GX.data(), nk * sizeof(double));
    }
  }

  double pair[2] = {gnorm_cross_loc, gnorm_loc};
  session->part.mpi.allreduce_sum(pair, 2);
  const double gnorm_cross = pair[0];
  const double gnorm = pair[1];
  if (gnorm < 0.0) *neg_prec_out = 1;
  *gnorm_inout = gnorm;

  const int64_t nk_tot = static_cast<int64_t>(session->part.n_ao) * k_total;
  double beta_pr = 0.0;
  if (nk_tot > 0) {
    *delta_out = std::sqrt(std::abs(gnorm) / static_cast<double>(nk_tot));
    beta_pr = (gnorm - gnorm_cross) / (*gnorm_old_inout);
  } else {
    *delta_out = 0.0;
  }
  beta_pr = std::max(beta_pr, 0.0);

  double test_down_loc = 0.0;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = session->spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    test_down_loc += mlir_cg_dx_dot(nk, st.GX.data(), st.DX.data(), beta_pr);
  }
  double test_down = test_down_loc;
  session->part.mpi.allreduce_sum(&test_down, 1);
  if (test_down >= 0.0) {
    beta_pr = 0.0;
    for (int s = 0; s < nspin; ++s) {
      SpinState &st = session->spins[s];
      const size_t nk = static_cast<size_t>(my_m) * st.k;
      const double *gx = st.GX.data();
      double *dx = st.DX.data();
#pragma omp parallel for schedule(static) if (nk >= 16384)
      for (size_t i = 0; i < nk; ++i) dx[i] = -gx[i];
    }
  }
  *gradient_inout = beta_pr * (*gradient_inout) - gnorm;
  *gnorm_old_inout = gnorm;
  return 1;
}

int cp2k_mlir_ot_sd_direction(
    cp2k_mlir_ot_session_t *session, int use_dx, double *gnorm_out,
    double *delta_out, double *gradient_out, int *neg_prec_out) {
  if (!session) return 0;
  const int nspin = session->nspin;
  const int my_m = session->part.my_nrows;
  *neg_prec_out = 0;

  double gnorm_loc = 0.0;
  int64_t k_total = 0;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = session->spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    k_total += st.k;
    if (st.precond && st.precond->kind != CP2K_MLIR_OT_PRECOND_NONE) {
      session->full_buf_c_spin = -1;
      double *dst = (use_dx && st.use_dx) ? st.DX.data() : st.HC_scaled.data();
      st.precond->apply(st.k, st.GX.data(), session->full_buf.data(),
                        st.ag_counts, st.ag_displs, dst);
      if (use_dx && st.use_dx) {
        /* Fused MLIR: gnorm += <GX, DX>, DX = -DX (matching ot_new_sd_direction!) */
        gnorm_loc += mlir_scale_dot(nk, st.GX.data(), dst, -1.0, dst);
      } else {
        gnorm_loc += local_dot(nk, st.GX.data(), dst);
        std::memcpy(st.GX.data(), dst, nk * sizeof(double));
      }
    } else {
      if (use_dx && st.use_dx) {
        gnorm_loc += mlir_scale_dot(nk, st.GX.data(), st.GX.data(), -1.0,
                                    st.DX.data());
      } else {
        gnorm_loc += local_dot(nk, st.GX.data(), st.GX.data());
      }
    }
  }
  double gnorm = gnorm_loc;
  session->part.mpi.allreduce_sum(&gnorm, 1);
  if (gnorm < 0.0) *neg_prec_out = 1;
  *gnorm_out = gnorm;
  const int64_t nk_tot = static_cast<int64_t>(session->part.n_ao) * k_total;
  if (nk_tot > 0) {
    *delta_out = std::sqrt(std::abs(gnorm) / static_cast<double>(nk_tot));
    *gradient_out = -gnorm;
  } else {
    *delta_out = 0.0;
    *gradient_out = 0.0;
  }
  return 1;
}

void cp2k_mlir_ot_take_step(cp2k_mlir_ot_session_t *session, double ds,
                            int use_dx) {
  if (!session) return;
  const int my_m = session->part.my_nrows;
  for (int s = 0; s < session->nspin; ++s) {
    SpinState &st = session->spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    if (use_dx) {
      mlir_axpy(nk, 1.0, st.X.data(), ds, st.DX.data());
    } else {
      mlir_axpy(nk, 1.0, st.X.data(), -ds, st.GX.data());
    }
  }
}

int cp2k_mlir_ot_update_orbitals(cp2k_mlir_ot_session_t *session, int ispin) {
  if (!session || ispin < 0 || ispin >= session->nspin) return 0;
  SpinState &st = session->spins[ispin];
  const int my_m = session->part.my_nrows;
  const int k = st.k;
  const size_t nk = static_cast<size_t>(my_m) * k;

  /* 1. SX = S @ X */
  if (session->has_unit_metric) {
    std::memcpy(st.SX.data(), st.X.data(), nk * sizeof(double));
  } else {
    session->full_buf_c_spin = -1;
    session->part.mpi.allgatherv_double(st.X.data(), my_m * k,
                                        session->full_buf.data(),
                                        st.ag_counts.data(),
                                        st.ag_displs.data());
    session->S_op.multiply(session->part, k, session->full_buf.data(),
                           st.SX.data());
  }

  /* 2. P = X^T @ SX + cosp/sinp/cosp_b/sinp_b */
  if (!session->compute_p_and_funcs(ispin)) return 0;

  /* 3. C = C0 @ cosp + X @ sinp (100% local DGEMM, ZERO MPI!) */
  session->local_rm_cm(k, 1.0, st.C0.data(), st.cosp.data(), 0.0, st.C.data());
  session->local_rm_cm(k, 1.0, st.X.data(), st.sinp.data(), 1.0, st.C.data());
  if (session->full_buf_c_spin == ispin) session->full_buf_c_spin = -1;
  st.hc_ready = false;
  return 1;
}

int cp2k_mlir_ot_compute_dm(
    cp2k_mlir_ot_session_t *session, int ispin, int uniform_occ,
    double maxocc, const double *occ_numbers, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, double *const *blk_ptrs) {
  if (!session || !session->active || !cp2k_mlir_ot_dm_enabled() ||
      ispin < 0 || ispin >= session->nspin)
    return 0;
  SpinState &st = session->spins[ispin];
  const int n_ao = session->part.n_ao;
  const int k = st.k;

  /* Gather C_full ONCE and leave cached for next SCF step's calc_hc! */
  if (session->full_buf_c_spin != ispin) {
    session->part.mpi.allgatherv_double(
        st.C.data(), session->part.my_nrows * k, session->full_buf.data(),
        st.ag_counts.data(), st.ag_displs.data());
    session->full_buf_c_spin = ispin;
  }
  const double *c_left = session->full_buf.data();
  const double *c_right = c_left;
  double alpha = maxocc;
  if (!uniform_occ) {
    session->dm_scaled_full.ensure(static_cast<size_t>(n_ao) * k);
    double *cs_buf = session->dm_scaled_full.data();
#pragma omp parallel for schedule(static) if (n_ao >= 64)
    for (int i = 0; i < n_ao; ++i) {
      const double *src = c_left + static_cast<size_t>(i) * k;
      double *dst = cs_buf + static_cast<size_t>(i) * k;
      for (int j = 0; j < k; ++j) dst[j] = src[j] * occ_numbers[j];
    }
    c_right = cs_buf;
    alpha = 1.0;
  }

  if (nblk_loc <= 0) return 1;

  /* Group local DBCSR blocks by row_off into wide L2-hot BLAS3 DGEMM strips! */
  std::vector<int> order(static_cast<size_t>(nblk_loc));
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    if (row_off[a] != row_off[b]) return row_off[a] < row_off[b];
    return col_off[a] < col_off[b];
  });

  struct RowGroup {
    int start;
    int end;
  };
  std::vector<RowGroup> groups;
  groups.reserve(static_cast<size_t>(session->part.n_blk_rows));
  for (int i = 0; i < nblk_loc;) {
    const int ro = row_off[order[i]];
    int j = i + 1;
    while (j < nblk_loc && row_off[order[j]] == ro) ++j;
    groups.push_back({i, j});
    i = j;
  }

  const int ng = static_cast<int>(groups.size());
  const char trT = 'T', trN = 'N';
  const double zero = 0.0;
  OpenBlasSingleThreadGuard blas_guard;

#pragma omp parallel if (ng > 8)
  {
    constexpr int kMaxStripCols = 256;
    AlignedBuf<double> rstrip;
    AlignedBuf<double> pstrip;
#pragma omp for schedule(dynamic, 4)
    for (int g = 0; g < ng; ++g) {
      const int g0 = groups[g].start;
      const int g1 = groups[g].end;
      const int ro = row_off[order[g0]];
      const int rs = row_sz[order[g0]];
      const double *cl_ptr = c_left + static_cast<size_t>(ro) * k;

      int idx = g0;
      while (idx < g1) {
        int end = idx;
        int strip_cs = 0;
        while (end < g1 &&
               (strip_cs == 0 || strip_cs + col_sz[order[end]] <= kMaxStripCols)) {
          strip_cs += col_sz[order[end]];
          ++end;
        }
        if (end == idx + 1) {
          /* Single block: zero-copy direct DGEMM into DBCSR block! */
          const int b = order[idx];
          const int cs = col_sz[b];
          dgemm_(&trT, &trN, &rs, &cs, &k, &alpha, cl_ptr, &k,
                 c_right + static_cast<size_t>(col_off[b]) * k, &k, &zero,
                 blk_ptrs[b], &rs);
        } else {
          rstrip.ensure(static_cast<size_t>(strip_cs) * k);
          pstrip.ensure(static_cast<size_t>(rs) * strip_cs);
          int coff = 0;
          for (int t = idx; t < end; ++t) {
            const int b = order[t];
            const int cs = col_sz[b];
            std::memcpy(rstrip.data() + static_cast<size_t>(coff) * k,
                        c_right + static_cast<size_t>(col_off[b]) * k,
                        static_cast<size_t>(cs) * k * sizeof(double));
            coff += cs;
          }
          dgemm_(&trT, &trN, &rs, &strip_cs, &k, &alpha, cl_ptr, &k,
                 rstrip.data(), &k, &zero, pstrip.data(), &rs);
          coff = 0;
          for (int t = idx; t < end; ++t) {
            const int b = order[t];
            const int cs = col_sz[b];
            std::memcpy(blk_ptrs[b],
                        pstrip.data() + static_cast<size_t>(coff) * rs,
                        static_cast<size_t>(rs) * cs * sizeof(double));
            coff += cs;
          }
        }
        idx = end;
      }
    }
  }
  return 1;
}

static int sync_nk_to_dbcsr_impl(cp2k_mlir_ot_session_t *session, int ispin,
                                 const double *src_loc, bool use_cached_c,
                                 int nblk_loc, const int *row_off,
                                 const int *col_off, const int *row_sz,
                                 const int *col_sz, double *const *blk_ptrs) {
  if (!session || ispin < 0 || ispin >= session->nspin) return 0;
  SpinState &st = session->spins[ispin];
  const int k = st.k;
  if (!use_cached_c || session->full_buf_c_spin != ispin) {
    session->part.mpi.allgatherv_double(
        src_loc, session->part.my_nrows * k, session->full_buf.data(),
        st.ag_counts.data(), st.ag_displs.data());
    session->full_buf_c_spin = use_cached_c ? ispin : -1;
  }
  const double *full = session->full_buf.data();
#pragma omp parallel for schedule(static) if (nblk_loc > 64)
  for (int b = 0; b < nblk_loc; ++b) {
    const int ro = row_off[b];
    const int co = col_off[b];
    const int rs = row_sz[b];
    const int cs = col_sz[b];
    double *dst = blk_ptrs[b];
    for (int c = 0; c < cs; ++c) {
      for (int r = 0; r < rs; ++r) {
        dst[r + c * rs] = full[static_cast<size_t>(ro + r) * k + (co + c)];
      }
    }
  }
  return 1;
}

int cp2k_mlir_ot_sync_c_to_dbcsr(
    cp2k_mlir_ot_session_t *session, int ispin, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, double *const *blk_ptrs) {
  if (!session || ispin < 0 || ispin >= session->nspin) return 0;
  return sync_nk_to_dbcsr_impl(session, ispin, session->spins[ispin].C.data(),
                               true, nblk_loc, row_off, col_off, row_sz, col_sz,
                               blk_ptrs);
}

int cp2k_mlir_ot_sync_hc_to_dbcsr(
    cp2k_mlir_ot_session_t *session, int ispin, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, double *const *blk_ptrs) {
  if (!session || ispin < 0 || ispin >= session->nspin) return 0;
  if (!session->spins[ispin].hc_ever_set) return 0;
  return sync_nk_to_dbcsr_impl(session, ispin, session->spins[ispin].HC.data(),
                               false, nblk_loc, row_off, col_off, row_sz,
                               col_sz, blk_ptrs);
}

void cp2k_mlir_ot_eval_p2m_b(int k, const double *evals, double *cosp_b,
                             double *sinp_b) {
  eval_p2m_b_matrices_mlir(k, 0, k, evals, cosp_b, sinp_b);
}

} // extern "C"
