/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Distributed 1D Row-Slab Matrix Operators & Communication   */
/*----------------------------------------------------------------------------*/
#include "ot_distributed_ops.hpp"
#include "ot_linalg_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cp2k::ot {

using cp2k::hpc::AlignedBuf;
using cp2k::hpc::OpenBlasSingleThreadGuard;
using cp2k::hpc::omp_chunk_bounds;

void RowPartition::init(int f_comm, int nbr, const int *rbs, int nao) {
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
    while (cur_blk < nbr && (r == P - 1 || cur_row < target_end)) {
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

int RowPartition::owner_of_row(int row_idx) const {
  auto it = std::upper_bound(blk_off.begin(), blk_off.end(), row_idx);
  int ib = static_cast<int>(it - blk_off.begin()) - 1;
  if (ib < 0) ib = 0;
  if (ib >= n_blk_rows) ib = n_blk_rows - 1;
  return blk_owner[ib];
}

void RowPartition::build_allgatherv_counts(int k, std::vector<int> &counts,
                                           std::vector<int> &displs) const {
  const int P = mpi.nprocs;
  counts.resize(P);
  displs.resize(P);
  for (int r = 0; r < P; ++r) {
    counts[r] = rank_row_count[r] * k;
    displs[r] = rank_row_disp[r] * k;
  }
}

uint64_t RowSlabOp::hash_pattern(int is_sym, int transpose_in, int nblk,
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

void RowSlabOp::release_import_plan() noexcept {
  cached_hash = 0;
  cached_nblk = -1;
  cached_is_sym = false;
  cached_transpose = false;
  total_val_send = 0;
  total_val_recv = 0;
  std::vector<int>().swap(send_counts);
  std::vector<int>().swap(send_displs);
  std::vector<int>().swap(recv_counts);
  std::vector<int>().swap(recv_displs);
  std::vector<SendItem>().swap(send_items);
  std::vector<RecvItem>().swap(recv_items);
}

void RowSlabOp::reset() noexcept {
  valid = false;
  is_dense = false;
  release_import_plan();
  dense_vals.reset();
  bsr_vals.reset();
  std::vector<int>().swap(row_run_ptr);
  std::vector<BsrRun>().swap(bsr_runs);
}

bool RowSlabOp::import_dbcsr(const RowPartition &part, int is_sym,
                             int transpose_in, int force_dense, int nblk_loc,
                             const int *row_blk, const int *col_blk,
                             const int *row_off, const int *col_off,
                             const int *row_sz, const int *col_sz,
                             const double *const *blk_ptrs,
                             ImportScratch *scratch, bool keep_plan) {
  const int P = part.mpi.nprocs;
  const uint64_t h =
      keep_plan ? hash_pattern(is_sym, transpose_in, nblk_loc, row_blk, col_blk)
                : 0;
  const int same_loc = (keep_plan && valid && cached_hash == h &&
                        cached_nblk == nblk_loc &&
                        cached_is_sym == (is_sym != 0) &&
                        cached_transpose == (transpose_in != 0) &&
                        (!force_dense || is_dense))
                           ? 1
                           : 0;
  const int same_all = keep_plan ? part.mpi.allreduce_land(same_loc) : 0;

  if (!same_all) {
    std::vector<int> meta_send_cnt(P, 0);
    send_counts.assign(P, 0);
    for (int b = 0; b < nblk_loc; ++b) {
      const int rb = row_blk[b], cb = col_blk[b];
      const int elems = row_sz[b] * col_sz[b];
      const int dst1 = transpose_in ? part.blk_owner[cb] : part.blk_owner[rb];
      meta_send_cnt[dst1] += 4;
      send_counts[dst1] += elems;
      if (is_sym && rb != cb) {
        const int dst2 = transpose_in ? part.blk_owner[rb] : part.blk_owner[cb];
        meta_send_cnt[dst2] += 4;
        send_counts[dst2] += elems;
      }
    }

    std::vector<int> meta_send_disp(P, 0), meta_recv_cnt(P, 0),
        meta_recv_disp(P, 0);
    send_displs.assign(P, 0);
    recv_counts.assign(P, 0);
    recv_displs.assign(P, 0);
    int total_meta_send = 0, tot_val_send_i = 0;
    for (int p = 0; p < P; ++p) {
      meta_send_disp[p] = total_meta_send;
      total_meta_send += meta_send_cnt[p];
      send_displs[p] = tot_val_send_i;
      tot_val_send_i += send_counts[p];
    }

    std::vector<int> meta_send(
        static_cast<size_t>(std::max(total_meta_send, 1)));
    std::vector<int> cur_meta = meta_send_disp;
    std::vector<int> cur_val = send_displs;
    send_items.clear();
    send_items.reserve(static_cast<size_t>(total_meta_send / 4));

    auto push_send = [&](int dst, int b, int out_ro, int out_co, int out_rs,
                         int out_cs, int trans_to_rm) {
      const int mpos = cur_meta[dst];
      meta_send[mpos + 0] = out_ro;
      meta_send[mpos + 1] = out_co;
      meta_send[mpos + 2] = out_rs;
      meta_send[mpos + 3] = out_cs;
      cur_meta[dst] += 4;
      const int vpos = cur_val[dst];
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

    part.mpi.alltoall_int(meta_send_cnt.data(), meta_recv_cnt.data(), 1);
    part.mpi.alltoall_int(send_counts.data(), recv_counts.data(), 1);

    int total_meta_recv = 0, tot_val_recv_i = 0;
    for (int p = 0; p < P; ++p) {
      meta_recv_disp[p] = total_meta_recv;
      total_meta_recv += meta_recv_cnt[p];
      recv_displs[p] = tot_val_recv_i;
      tot_val_recv_i += recv_counts[p];
    }

    std::vector<int> meta_recv(
        static_cast<size_t>(std::max(total_meta_recv, 1)));
    part.mpi.alltoallv_int(meta_send.data(), meta_send_cnt.data(),
                           meta_send_disp.data(), meta_recv.data(),
                           meta_recv_cnt.data(), meta_recv_disp.data());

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

    total_val_send = static_cast<size_t>(std::max(tot_val_send_i, 0));
    total_val_recv = static_cast<size_t>(std::max(tot_val_recv_i, 0));

    const size_t dense_elems =
        static_cast<size_t>(part.my_nrows) * static_cast<size_t>(part.n_ao);
    constexpr size_t kMaxDenseElems = 32ULL * 1024ULL * 1024ULL; /* 256 MiB */
    is_dense = (force_dense != 0) ||
               (dense_elems <= kMaxDenseElems &&
                nnz_loc * 100 >= dense_elems * 35);

    if (is_dense) {
      bsr_vals.reset();
      std::vector<BsrRun>().swap(bsr_runs);
      std::vector<int>().swap(row_run_ptr);
      dense_vals.ensure(std::max<size_t>(dense_elems, 1));
      std::memset(dense_vals.data(), 0, dense_elems * sizeof(double));
    } else {
      dense_vals.reset();
      std::vector<std::vector<int>> row_bucket(
          static_cast<size_t>(part.my_nblks));
      for (int i = 0; i < nrecv_blks; ++i) {
        const int g_ro = recv_items[i].ro_loc + part.my_row0;
        auto it =
            std::lower_bound(part.blk_off.begin() + part.my_blk0,
                             part.blk_off.begin() + part.my_blk0 + part.my_nblks,
                             g_ro);
        const int ib_loc =
            static_cast<int>(it - (part.blk_off.begin() + part.my_blk0));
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

  AlignedBuf<double> local_sbuf, local_rbuf;
  AlignedBuf<double> &sbuf_ref = scratch ? scratch->send_buf : local_sbuf;
  AlignedBuf<double> &rbuf_ref = scratch ? scratch->recv_buf : local_rbuf;
  sbuf_ref.ensure(std::max<size_t>(total_val_send, 1));
  rbuf_ref.ensure(std::max<size_t>(total_val_recv, 1));

  const int nsend = static_cast<int>(send_items.size());
  double *sbuf = sbuf_ref.data();
#pragma omp parallel for schedule(static) if (nsend > 256)
  for (int i = 0; i < nsend; ++i) {
    const SendItem &si = send_items[i];
    const double *src = blk_ptrs[si.src_blk_idx];
    double *dst = sbuf + si.send_off;
    const int rs = si.rs;
    const int cs = si.cs;
    if (si.transpose_to_rm) {
      for (int r = 0; r < rs; ++r) {
        double *drow = dst + static_cast<size_t>(r) * cs;
        for (int c = 0; c < cs; ++c) {
          drow[c] = src[r + static_cast<size_t>(c) * rs];
        }
      }
    } else {
      std::memcpy(dst, src, static_cast<size_t>(rs) * cs * sizeof(double));
    }
  }

  double *rbuf = rbuf_ref.data();
  part.mpi.alltoallv_double(sbuf, send_counts.data(), send_displs.data(), rbuf,
                            recv_counts.data(), recv_displs.data());
  if (!scratch) local_sbuf.reset();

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
  if (!keep_plan) release_import_plan();
  return true;
}

void RowSlabOp::multiply(const RowPartition &part, int k, const double *x_full,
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

void ring_dense_matmul(const RowPartition &part, const double *a_loc,
                       const double *b_loc, double *c_loc,
                       AlignedBuf<double> &ring_buf) {
  const int P = part.mpi.nprocs;
  const int me = part.mpi.myrank;
  const int N = part.n_ao;
  const int my_m = part.my_nrows;

  const char trN = 'N';
  const double one = 1.0, zero = 0.0;
  if (P == 1) {
    if (my_m > 0 && N > 0) {
      OpenBlasSingleThreadGuard blas_guard;
#pragma omp parallel if (my_m >= 32)
      {
        int r0 = 0, r1 = 0;
        omp_chunk_bounds(my_m, r0, r1);
        const int m = r1 - r0;
        if (m > 0) {
          dgemm_(&trN, &trN, &N, &m, &N, &one, b_loc, &N,
                 a_loc + static_cast<size_t>(r0) * N, &N, &zero,
                 c_loc + static_cast<size_t>(r0) * N, &N);
        }
      }
    }
    return;
  }

  int max_rows = 0;
  for (int r = 0; r < P; ++r) max_rows = std::max(max_rows, part.rank_row_count[r]);
  ring_buf.ensure(static_cast<size_t>(std::max(max_rows, 1)) * N * 2);
  double *cur_b = ring_buf.data();
  double *nxt_b = cur_b + static_cast<size_t>(max_rows) * N;

  if (my_m > 0) {
    std::memcpy(cur_b, b_loc, static_cast<size_t>(my_m) * N * sizeof(double));
  }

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

void symmetrize_1d_row_slab(const RowPartition &part, double *x_loc) {
  const int P = part.mpi.nprocs;
  const int N = part.n_ao;
  const int my_m = part.my_nrows;
  if (P == 1) {
    for (int i = 0; i < N; ++i) {
      for (int j = i + 1; j < N; ++j) {
        const double avg = 0.5 * (x_loc[static_cast<size_t>(i) * N + j] +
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
  part.mpi.alltoallv_double(sbuf.data(), scnt.data(), sdisp.data(),
                            rbuf.data(), rcnt.data(), rdisp.data());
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

bool arnoldi_extremal_1d(const RowPartition &part, const double *t_loc,
                         double &max_ev_out, double &min_ev_out) {
  const int N = part.n_ao;
  const int my_m = part.my_nrows;
  const int m_max = std::min(40, N);
  if (N <= 0 || m_max <= 0) return false;

  const std::vector<int> &rcounts = part.rank_row_count;
  const std::vector<int> &rdispls = part.rank_row_disp;

  AlignedBuf<double> V_loc(static_cast<size_t>(std::max(my_m, 1)) * (m_max + 1));
  AlignedBuf<double> v_full(static_cast<size_t>(N));
  AlignedBuf<double> w_loc(static_cast<size_t>(std::max(my_m, 1)));
  std::vector<double> H(static_cast<size_t>(m_max) * m_max, 0.0);

  double nrm2 = 0.0;
  for (int i = 0; i < my_m; ++i) {
    const int gi = part.my_row0 + i;
    const double val =
        std::sin(0.731 * (gi + 1)) + 0.37 * std::cos(1.193 * (gi + 1));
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

  double ev_pair[2] = {0.0, 0.0};
  int ok = 0;
  if (part.mpi.myrank == 0) {
    std::vector<double> Hm(static_cast<size_t>(m_eff) * m_eff);
    for (int j = 0; j < m_eff; ++j)
      for (int i = 0; i < m_eff; ++i) Hm[i + j * m_eff] = H[i + j * m_max];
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

void import_nk_from_dbcsr(const RowPartition &part, int k, int nblk_loc,
                          const int *row_off, const int *col_off,
                          const int *row_sz, const int *col_sz,
                          const double *const *blk_ptrs, double *dst_loc) {
  const int P = part.mpi.nprocs;
  std::vector<int> msc(P, 0), vsc(P, 0);
  for (int b = 0; b < nblk_loc; ++b) {
    const int dst = part.owner_of_row(row_off[b]);
    msc[dst] += 4;
    vsc[dst] += row_sz[b] * col_sz[b];
  }
  std::vector<int> msd(P, 0), vsd(P, 0), mrc(P, 0), mrd(P, 0), vrc(P, 0),
      vrd(P, 0);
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
      for (int c = 0; c < cs; ++c) dp[r * cs + c] = sp[r + c * rs];
    cv[dst] += rs * cs;
  }
  part.mpi.alltoall_int(msc.data(), mrc.data(), 1);
  part.mpi.alltoall_int(vsc.data(), vrc.data(), 1);

  int tot_mr = 0, tot_vr = 0;
  for (int p = 0; p < P; ++p) {
    mrd[p] = tot_mr;
    tot_mr += mrc[p];
    vrd[p] = tot_vr;
    tot_vr += vrc[p];
  }
  std::vector<int> mrecv(static_cast<size_t>(std::max(tot_mr, 1)));
  AlignedBuf<double> vrecv(static_cast<size_t>(std::max(tot_vr, 1)));
  part.mpi.alltoallv_int(msend.data(), msc.data(), msd.data(), mrecv.data(),
                         mrc.data(), mrd.data());
  part.mpi.alltoallv_double(vsend.data(), vsc.data(), vsd.data(), vrecv.data(),
                            vrc.data(), vrd.data());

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

void scatter_slab_to_dbcsr_blocks(const RowPartition &part, const double *xl,
                                  int x_nblk_loc, const int *x_row_blk,
                                  const int *x_row_off, const int *x_col_off,
                                  const int *x_row_sz, const int *x_col_sz,
                                  double *const *x_blk_ptrs) {
  const int P = part.mpi.nprocs;
  const int n_ao = part.n_ao;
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
  part.mpi.alltoall_int(req_cnt.data(), srv_cnt.data(), 1);
  int tot_srv = 0;
  for (int p = 0; p < P; ++p) {
    srv_disp[p] = tot_srv;
    tot_srv += srv_cnt[p];
  }
  std::vector<int> srv_meta(static_cast<size_t>(std::max(tot_srv, 1)));
  part.mpi.alltoallv_int(req_meta.data(), req_cnt.data(), req_disp.data(),
                         srv_meta.data(), srv_cnt.data(), srv_disp.data());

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
    for (int c = 0; c < cs; ++c) {
      for (int r = 0; r < rs; ++r) {
        svals[pos++] = xl[static_cast<size_t>(ro_loc + r) * n_ao + (co + c)];
      }
    }
  }
  part.mpi.alltoallv_double(svals.data(), send_val_cnt.data(),
                            send_val_disp.data(), rvals.data(),
                            recv_val_cnt.data(), recv_val_disp.data());
  int rpos = 0;
  for (int i = 0; i < x_nblk_loc; ++i) {
    const int b = req_blk_order[i];
    const int elems = x_row_sz[b] * x_col_sz[b];
    std::memcpy(x_blk_ptrs[b], rvals.data() + rpos,
                static_cast<size_t>(elems) * sizeof(double));
    rpos += elems;
  }
}

} // namespace cp2k::ot
