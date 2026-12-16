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
#include <cstring>

namespace cp2k::ot {

using cp2k::hpc::AlignedBuf;
using cp2k::hpc::omp_chunk_bounds;
using cp2k::hpc::OpenBlasSingleThreadGuard;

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
  if (ib < 0)
    ib = 0;
  if (ib >= n_blk_rows)
    ib = n_blk_rows - 1;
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
  const int same_loc =
      (keep_plan && valid && cached_hash == h && cached_nblk == nblk_loc &&
       cached_is_sym == (is_sym != 0) &&
       cached_transpose == (transpose_in != 0) && (!force_dense || is_dense))
          ? 1
          : 0;
  const int same_all = keep_plan ? part.mpi.allreduce_land(same_loc) : 0;

  if (!same_all) {
    /* Phase 1 (rank-local): validate blocks, size the exchange with checked
     * int64 counts, and pack metadata. Any failure is agreed collectively
     * before the first all-to-all. Always validate pointers/offsets/sizes
     * (including on cached pattern hits) against RowPartition before reads. */
    std::vector<int> meta_send_cnt, meta_send_disp, meta_recv_cnt,
        meta_recv_disp, meta_send, meta_recv;
    int ok = (nblk_loc >= 0 &&
              (nblk_loc == 0 || (row_blk && col_blk && row_off && col_off &&
                                 row_sz && col_sz && blk_ptrs)))
                 ? 1
                 : 0;
    try {
      meta_send_cnt.assign(P, 0);
      meta_send_disp.assign(P, 0);
      meta_recv_cnt.assign(P, 0);
      meta_recv_disp.assign(P, 0);
      send_counts.assign(P, 0);
      send_displs.assign(P, 0);
      recv_counts.assign(P, 0);
      recv_displs.assign(P, 0);
      std::vector<int64_t> mcnt(P, 0), vcnt(P, 0);
      for (int b = 0; b < nblk_loc && ok; ++b) {
        const int rb = row_blk[b], cb = col_blk[b];
        const int ro = row_off[b], co = col_off[b];
        const int rs = row_sz[b], cs = col_sz[b];
        if (rb < 0 || rb >= part.n_blk_rows || cb < 0 ||
            cb >= part.n_blk_rows || rs <= 0 || cs <= 0 || ro < 0 || co < 0 ||
            ro != part.blk_off[rb] || rs != part.blk_size[rb] ||
            co != part.blk_off[cb] || cs != part.blk_size[cb] ||
            static_cast<int64_t>(ro) + rs > part.n_ao ||
            static_cast<int64_t>(co) + cs > part.n_ao || !blk_ptrs[b]) {
          ok = 0;
          break;
        }
        const int64_t elems = static_cast<int64_t>(rs) * static_cast<int64_t>(cs);
        const int dst1 = transpose_in ? part.blk_owner[cb] : part.blk_owner[rb];
        mcnt[dst1] += 4;
        vcnt[dst1] += elems;
        if (is_sym && rb != cb) {
          const int dst2 =
              transpose_in ? part.blk_owner[rb] : part.blk_owner[cb];
          mcnt[dst2] += 4;
          vcnt[dst2] += elems;
        }
      }
      int64_t tot_m = 0, tot_v = 0;
      for (int p = 0; p < P && ok; ++p) {
        meta_send_disp[p] = static_cast<int>(tot_m);
        send_displs[p] = static_cast<int>(tot_v);
        if (!checked_add(tot_m, mcnt[p], tot_m) ||
            !checked_add(tot_v, vcnt[p], tot_v) || !fits_mpi_count(tot_m) ||
            !fits_mpi_count(tot_v)) {
          ok = 0;
          break;
        }
        meta_send_cnt[p] = static_cast<int>(mcnt[p]);
        send_counts[p] = static_cast<int>(vcnt[p]);
      }
      if (ok) {
        meta_send.resize(static_cast<size_t>(std::max<int64_t>(tot_m, 1)));
        send_items.clear();
        send_items.reserve(static_cast<size_t>(tot_m / 4));
        std::vector<int> cur_meta = meta_send_disp;
        std::vector<int> cur_val = send_displs;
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
        total_val_send = static_cast<size_t>(tot_v);
      }
    } catch (...) {
      ok = 0;
    }
    if (!part.mpi.allreduce_land(ok)) {
      reset();
      return false;
    }

    part.mpi.alltoall_int(meta_send_cnt.data(), meta_recv_cnt.data(), 1);
    part.mpi.alltoall_int(send_counts.data(), recv_counts.data(), 1);

    /* Phase 2 (rank-local): size receive metadata with checked counts. */
    int nrecv_blks = 0;
    try {
      int64_t tot_mr = 0, tot_vr = 0;
      for (int p = 0; p < P && ok; ++p) {
        meta_recv_disp[p] = static_cast<int>(tot_mr);
        recv_displs[p] = static_cast<int>(tot_vr);
        if (!checked_add(tot_mr, meta_recv_cnt[p], tot_mr) ||
            !checked_add(tot_vr, recv_counts[p], tot_vr) ||
            !fits_mpi_count(tot_mr) || !fits_mpi_count(tot_vr)) {
          ok = 0;
        }
      }
      if (ok) {
        meta_recv.resize(static_cast<size_t>(std::max<int64_t>(tot_mr, 1)));
        nrecv_blks = static_cast<int>(tot_mr / 4);
        recv_items.resize(static_cast<size_t>(nrecv_blks));
        total_val_recv = static_cast<size_t>(tot_vr);
      }
    } catch (...) {
      ok = 0;
    }
    if (!part.mpi.allreduce_land(ok)) {
      reset();
      return false;
    }
    part.mpi.alltoallv_int(meta_send.data(), meta_send_cnt.data(),
                           meta_send_disp.data(), meta_recv.data(),
                           meta_recv_cnt.data(), meta_recv_disp.data());

    int voff = 0;
    size_t nnz_loc = 0;
    for (int i = 0; i < nrecv_blks && ok; ++i) {
      const int ro = meta_recv[4 * i + 0];
      const int co = meta_recv[4 * i + 1];
      const int rs = meta_recv[4 * i + 2];
      const int cs = meta_recv[4 * i + 3];
      if (rs <= 0 || cs <= 0 || ro < part.my_row0 ||
          static_cast<int64_t>(ro) + rs >
              static_cast<int64_t>(part.my_row0) + part.my_nrows ||
          co < 0 || static_cast<int64_t>(co) + cs > part.n_ao) {
        ok = 0;
        break;
      }
      recv_items[i] = {ro - part.my_row0, co, rs, cs, voff, 0, 0};
      voff += rs * cs;
      nnz_loc += static_cast<size_t>(rs) * static_cast<size_t>(cs);
    }
    if (!part.mpi.allreduce_land(ok)) {
      reset();
      return false;
    }

    const size_t dense_elems =
        static_cast<size_t>(part.my_nrows) * static_cast<size_t>(part.n_ao);
    constexpr size_t kMaxDenseElems = 32ULL * 1024ULL * 1024ULL; /* 256 MiB */
    is_dense = (force_dense != 0) || (dense_elems <= kMaxDenseElems &&
                                      nnz_loc * 100 >= dense_elems * 35);

    /* Phase 3 (rank-local): persistent dense or merged-run BSR storage. */
    int storage_ok = 1;
    try {
      if (is_dense) {
        bsr_vals.reset();
        std::vector<BsrRun>().swap(bsr_runs);
        std::vector<int>().swap(row_run_ptr);
        if (!dense_vals.ensure(std::max<size_t>(dense_elems, 1))) {
          storage_ok = 0;
        } else {
          std::memset(dense_vals.data(), 0, dense_elems * sizeof(double));
        }
      } else {
        dense_vals.reset();
        std::vector<std::vector<int>> row_bucket(
            static_cast<size_t>(part.my_nblks));
        for (int i = 0; i < nrecv_blks; ++i) {
          const int g_ro = recv_items[i].ro_loc + part.my_row0;
          auto it = std::lower_bound(
              part.blk_off.begin() + part.my_blk0,
              part.blk_off.begin() + part.my_blk0 + part.my_nblks, g_ro);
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
          if (vec.empty())
            continue;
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
              ri.dst_val_off =
                  run_val_off + static_cast<size_t>(ri.co - co_start);
              ri.dst_run_stride = k_run;
            }
            total_bsr_vals +=
                static_cast<size_t>(rs) * static_cast<size_t>(k_run);
            idx = j;
          }
        }
        row_run_ptr[part.my_nblks] = static_cast<int>(bsr_runs.size());
        if (!bsr_vals.ensure(std::max<size_t>(total_bsr_vals, 1))) {
          storage_ok = 0;
        }
      }
    } catch (...) {
      storage_ok = 0;
    }
    if (!part.mpi.allreduce_land(storage_ok)) {
      reset();
      return false;
    }

    valid = true;
    cached_hash = h;
    cached_nblk = nblk_loc;
    cached_is_sym = (is_sym != 0);
    cached_transpose = (transpose_in != 0);
  } else {
    /* Cached layout hit: still validate block pointers, offsets, and extents
     * against RowPartition collectively before reading blk_ptrs. */
    int hit_ok = (nblk_loc >= 0 &&
                  (nblk_loc == 0 || (row_blk && col_blk && row_off && col_off &&
                                     row_sz && col_sz && blk_ptrs)))
                     ? 1
                     : 0;
    for (int b = 0; b < nblk_loc && hit_ok; ++b) {
      const int rb = row_blk[b], cb = col_blk[b];
      const int ro = row_off[b], co = col_off[b];
      const int rs = row_sz[b], cs = col_sz[b];
      if (rb < 0 || rb >= part.n_blk_rows || cb < 0 ||
          cb >= part.n_blk_rows || rs <= 0 || cs <= 0 || ro < 0 || co < 0 ||
          ro != part.blk_off[rb] || rs != part.blk_size[rb] ||
          co != part.blk_off[cb] || cs != part.blk_size[cb] ||
          static_cast<int64_t>(ro) + rs > part.n_ao ||
          static_cast<int64_t>(co) + cs > part.n_ao || !blk_ptrs[b]) {
        hit_ok = 0;
      }
    }
    if (!part.mpi.allreduce_land(hit_ok)) {
      reset();
      return false;
    }
  }

  AlignedBuf<double> local_sbuf(cp2k::hpc::MemTag::OtTemp),
      local_rbuf(cp2k::hpc::MemTag::OtTemp);
  AlignedBuf<double> &sbuf_ref = scratch ? scratch->send_buf : local_sbuf;
  AlignedBuf<double> &rbuf_ref = scratch ? scratch->recv_buf : local_rbuf;
  const int buf_ok =
      (sbuf_ref.ensure(std::max<size_t>(total_val_send, 1)) &&
       rbuf_ref.ensure(std::max<size_t>(total_val_recv, 1)))
          ? 1
          : 0;
  if (!part.mpi.allreduce_land(buf_ok)) {
    reset();
    return false;
  }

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
  if (!scratch)
    local_sbuf.reset();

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
  if (!keep_plan)
    release_import_plan();
  return true;
}

void RowSlabOp::multiply(const RowPartition &part, int k, const double *x_full,
                         double *y_loc) const {
  if (part.my_nrows == 0 || k == 0)
    return;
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

bool import_nk_from_dbcsr(const RowPartition &part, int k, int nblk_loc,
                          const int *row_off, const int *col_off,
                          const int *row_sz, const int *col_sz,
                          const double *const *blk_ptrs, double *dst_loc) {
  const int P = part.mpi.nprocs;
  std::vector<int> msc, vsc, msd, vsd, mrc, mrd, vrc, vrd, msend, mrecv;
  AlignedBuf<double> vsend(cp2k::hpc::MemTag::OtTemp),
      vrecv(cp2k::hpc::MemTag::OtTemp);

  /* Phase 1 (rank-local): validate, size with checked int64, and pack. */
  int ok = (nblk_loc >= 0 && k >= 0 &&
            (nblk_loc == 0 ||
             (row_off && col_off && row_sz && col_sz && blk_ptrs)))
               ? 1
               : 0;
  try {
    msc.assign(P, 0);
    vsc.assign(P, 0);
    msd.assign(P, 0);
    vsd.assign(P, 0);
    mrc.assign(P, 0);
    mrd.assign(P, 0);
    vrc.assign(P, 0);
    vrd.assign(P, 0);
    std::vector<int64_t> mc(P, 0), vc(P, 0);
    for (int b = 0; b < nblk_loc && ok; ++b) {
      const int ro = row_off[b], co = col_off[b];
      const int rs = row_sz[b], cs = col_sz[b];
      if (ro < 0 || rs <= 0 || static_cast<int64_t>(ro) + rs > part.n_ao ||
          co < 0 || cs <= 0 || static_cast<int64_t>(co) + cs > k ||
          !blk_ptrs[b]) {
        ok = 0;
        break;
      }
      const int dst = part.owner_of_row(ro);
      const int dst_end = part.owner_of_row(ro + rs - 1);
      if (dst != dst_end || ro < part.rank_row_disp[dst] ||
          static_cast<int64_t>(ro) + rs >
              static_cast<int64_t>(part.rank_row_disp[dst]) +
                  part.rank_row_count[dst]) {
        ok = 0;
        break;
      }
      mc[dst] += 4;
      vc[dst] += static_cast<int64_t>(rs) * cs;
    }
    int64_t tot_ms = 0, tot_vs = 0;
    for (int p = 0; p < P && ok; ++p) {
      msd[p] = static_cast<int>(tot_ms);
      vsd[p] = static_cast<int>(tot_vs);
      if (!checked_add(tot_ms, mc[p], tot_ms) ||
          !checked_add(tot_vs, vc[p], tot_vs) || !fits_mpi_count(tot_ms) ||
          !fits_mpi_count(tot_vs)) {
        ok = 0;
        break;
      }
      msc[p] = static_cast<int>(mc[p]);
      vsc[p] = static_cast<int>(vc[p]);
    }
    if (ok) {
      msend.resize(static_cast<size_t>(std::max<int64_t>(tot_ms, 1)));
      if (!vsend.allocate(static_cast<size_t>(std::max<int64_t>(tot_vs, 1))))
        ok = 0;
    }
    if (ok) {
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
    }
  } catch (...) {
    ok = 0;
  }
  if (!part.mpi.allreduce_land(ok))
    return false;
  part.mpi.alltoall_int(msc.data(), mrc.data(), 1);
  part.mpi.alltoall_int(vsc.data(), vrc.data(), 1);

  /* Phase 2 (rank-local): size receive buffers with checked counts. */
  int64_t tot_mr = 0, tot_vr = 0;
  try {
    for (int p = 0; p < P && ok; ++p) {
      mrd[p] = static_cast<int>(tot_mr);
      vrd[p] = static_cast<int>(tot_vr);
      if (!checked_add(tot_mr, mrc[p], tot_mr) ||
          !checked_add(tot_vr, vrc[p], tot_vr) || !fits_mpi_count(tot_mr) ||
          !fits_mpi_count(tot_vr)) {
        ok = 0;
      }
    }
    if (ok) {
      mrecv.resize(static_cast<size_t>(std::max<int64_t>(tot_mr, 1)));
      if (!vrecv.allocate(static_cast<size_t>(std::max<int64_t>(tot_vr, 1))))
        ok = 0;
    }
  } catch (...) {
    ok = 0;
  }
  if (!part.mpi.allreduce_land(ok))
    return false;
  part.mpi.alltoallv_int(msend.data(), msc.data(), msd.data(), mrecv.data(),
                         mrc.data(), mrd.data());
  part.mpi.alltoallv_double(vsend.data(), vsc.data(), vsd.data(), vrecv.data(),
                            vrc.data(), vrd.data());

  const size_t nk = static_cast<size_t>(part.my_nrows) * k;
  const int n_mr = static_cast<int>(tot_mr);
  int recv_ok = 1;
  for (int m = 0; m < n_mr; m += 4) {
    const int ro_loc = mrecv[m + 0] - part.my_row0;
    const int co = mrecv[m + 1];
    const int rs = mrecv[m + 2];
    const int cs = mrecv[m + 3];
    if (rs <= 0 || cs <= 0 || ro_loc < 0 ||
        static_cast<int64_t>(ro_loc) + rs > part.my_nrows || co < 0 ||
        static_cast<int64_t>(co) + cs > k) {
      recv_ok = 0;
      break;
    }
  }
  if (!part.mpi.allreduce_land(recv_ok))
    return false;
  std::memset(dst_loc, 0, nk * sizeof(double));
  int vp = 0;
  for (int m = 0; m < n_mr; m += 4) {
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
  return true;
}

} // namespace cp2k::ot
