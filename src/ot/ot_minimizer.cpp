/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — Persistent Multi-Spin OT Session & Minimizer Algorithms    */
/*----------------------------------------------------------------------------*/
#include "ot_minimizer.hpp"
#include "ot_linalg_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace cp2k::ot {

void SpinState::allocate(const RowPartition &part, int k_in, int diis_m_in,
                         bool udx, bool ugx) {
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
  PSC0.reset();
  C.ensure(nk);
  X.ensure(nk);
  SX.ensure(nk);
  HC.ensure(nk);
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
  }
  P.ensure(kk);
  R.ensure(kk);
  cosp.ensure(kk);
  sinp.ensure(kk);
  cosp_b.reset();
  sinp_b.reset();
  OS.reset();
  buf1.ensure(kk);
  buf2.ensure(kk);
  buf3.ensure(kk);
  buf4.reset();
  evals.assign(static_cast<size_t>(k), 0.0);
}

} // namespace cp2k::ot

using cp2k::hpc::AlignedBuf;
using cp2k::hpc::OpenBlasSingleThreadGuard;
using namespace cp2k::ot;

int cp2k_mlir_ot_session::set_overlap(
    int is_sym, int nblk_loc, const int *row_blk, const int *col_blk,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, const double *const *blk_ptrs) {
  if (has_unit_metric) return 1;
  return S_op.import_dbcsr(part, is_sym, 0, 0, nblk_loc, row_blk, col_blk,
                           row_off, col_off, row_sz, col_sz, blk_ptrs, nullptr,
                           /*keep_plan=*/false)
             ? 1
             : 0;
}

int cp2k_mlir_ot_session::init_spin(
    int ispin, int nblk_loc, const int *row_off, const int *col_off,
    const int *row_sz, const int *col_sz, const double *const *blk_ptrs) {
  if (ispin < 0 || ispin >= nspin) return 0;
  SpinState &st = spins[ispin];
  const int k = st.k;
  const size_t nk = static_cast<size_t>(part.my_nrows) * k;

  import_nk_from_dbcsr(part, k, nblk_loc, row_off, col_off, row_sz, col_sz,
                       blk_ptrs, st.C0.data());

  std::memcpy(st.C.data(), st.C0.data(), nk * sizeof(double));
  std::memset(st.X.data(), 0, nk * sizeof(double));
  std::memset(st.SX.data(), 0, nk * sizeof(double));
  std::memset(st.GX.data(), 0, nk * sizeof(double));
  if (st.use_dx) std::memset(st.DX.data(), 0, nk * sizeof(double));
  if (st.use_gx_old) std::memset(st.GX_old.data(), 0, nk * sizeof(double));
  st.os_valid = false;
  st.hc_ready = false;
  st.hc_ever_set = false;

  if (has_unit_metric) {
    std::memcpy(st.SC0.data(), st.C0.data(), nk * sizeof(double));
    full_buf_c_spin = -1;
  } else {
    part.mpi.allgatherv_double(st.C0.data(), part.my_nrows * k, full_buf.data(),
                               st.ag_counts.data(), st.ag_displs.data());
    S_op.multiply(part, k, full_buf.data(), st.SC0.data());
    full_buf_c_spin = ispin;
  }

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

void cp2k_mlir_ot_session::set_precond(int ispin,
                                       cp2k_mlir_ot_precond_t *precond) {
  if (ispin < 0 || ispin >= nspin) return;
  if (spins[ispin].precond != precond) {
    spins[ispin].precond = precond;
    spins[ispin].os_valid = false;
  }
}

int cp2k_mlir_ot_session::calc_hc(
    int ispin, int is_sym, int nblk_loc, const int *row_blk, const int *col_blk,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, const double *const *blk_ptrs) {
  if (!active || ispin < 0 || ispin >= nspin) return 0;
  SpinState &st = spins[ispin];
  if (!st.H_op.import_dbcsr(part, is_sym, 0, 0, nblk_loc, row_blk, col_blk,
                            row_off, col_off, row_sz, col_sz, blk_ptrs,
                            &h_import_scratch, /*keep_plan=*/true)) {
    return 0;
  }
  if (full_buf_c_spin != ispin) {
    part.mpi.allgatherv_double(st.C.data(), part.my_nrows * st.k,
                               full_buf.data(), st.ag_counts.data(),
                               st.ag_displs.data());
    full_buf_c_spin = ispin;
  }
  st.H_op.multiply(part, st.k, full_buf.data(), st.HC.data());
  st.hc_ready = true;
  st.hc_ever_set = true;
  return 1;
}

int cp2k_mlir_ot_session::import_hc(
    int ispin, int nblk_loc, const int *row_off, const int *col_off,
    const int *row_sz, const int *col_sz, const double *const *blk_ptrs) {
  if (ispin < 0 || ispin >= nspin) return 0;
  SpinState &st = spins[ispin];
  import_nk_from_dbcsr(part, st.k, nblk_loc, row_off, col_off, row_sz, col_sz,
                       blk_ptrs, st.HC.data());
  st.hc_ready = true;
  st.hc_ever_set = true;
  return 1;
}

int cp2k_mlir_ot_session::compute_p_and_funcs(int ispin) {
  SpinState &st = spins[ispin];
  const int k = st.k;
  if (k == 0) return 1;
  const size_t kk = static_cast<size_t>(k) * k;

  local_rmT_rm(part.my_nrows, k, st.X.data(), st.SX.data(), st.buf1.data());
  part.mpi.reduce_sum_root0(st.buf1.data(), st.P.data(), static_cast<int>(kk));
  part.mpi.bcast_double(st.P.data(), static_cast<int>(kk));

  double gersh = 0.0;
  for (int j = 0; j < k; ++j) {
    double col_sum = 0.0;
    const double *pcol = st.P.data() + static_cast<size_t>(j) * k;
    for (int i = 0; i < k; ++i) col_sum += std::abs(pcol[i]);
    gersh = std::max(gersh, col_sum);
  }
  double max_ev = gersh;
  if (gersh > 0.0) {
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
      const double nrm = std::sqrt(wn);
      const double rq_new = std::abs(vw);
      for (int i = 0; i < k; ++i) v[i] = w[i] / nrm;
      if (it > 2 && std::abs(rq_new - rq) <= 1e-3 * std::max(1.0, rq_new)) {
        rq = rq_new;
        break;
      }
      rq = rq_new;
    }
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
    int info = 0;
    if (part.mpi.myrank == 0) {
      std::memcpy(st.R.data(), st.P.data(), kk * sizeof(double));
      const char jobV = 'V', uploU = 'U';
      int lwork = -1, liwork = -1;
      double wq = 0.0;
      int iwq = 0;
      dsyevd_(&jobV, &uploU, &k, st.R.data(), &k, st.evals.data(), &wq, &lwork,
              &iwq, &liwork, &info);
      lwork = std::max(static_cast<int>(wq) + 1, 1 + 6 * k + 2 * k * k);
      liwork = std::max(iwq, 3 + 5 * k);
      std::vector<double> work(static_cast<size_t>(lwork));
      std::vector<int> iwork(static_cast<size_t>(liwork));
      dsyevd_(&jobV, &uploU, &k, st.R.data(), &k, st.evals.data(), work.data(),
              &lwork, iwork.data(), &liwork, &info);
    }
    part.mpi.bcast_int(&info, 1);
    if (info != 0) return 0;
    part.mpi.bcast_double(st.evals.data(), k);
    part.mpi.bcast_double(st.R.data(), static_cast<int>(kk));

    for (int i = 0; i < k; ++i) st.evals[i] = std::max(0.0, st.evals[i]);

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
#pragma omp parallel for schedule(static) if (k >= 128)
      for (int j = 0; j < k; ++j) {
        const double d = std::cos(std::sqrt(st.evals[j]));
        const double *rcol = Rm + static_cast<size_t>(j) * k;
        double *bcol = b1 + static_cast<size_t>(j) * k;
        for (int i = 0; i < k; ++i) bcol[i] = rcol[i] * d;
      }
      kk_gemm('N', 'T', k, 1.0, Rm, b1, 0.0, st.cosp.data());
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
    const size_t k_kc = std::max<size_t>(static_cast<size_t>(k) * kc, 1);
    st.cosp_b.ensure(k_kc);
    st.sinp_b.ensure(k_kc);
    eval_p2m_b_matrices_mlir(k, kc0, kc1, st.evals.data(), st.cosp_b.data(),
                             st.sinp_b.data());
  }
  return 1;
}

int cp2k_mlir_ot_session::compute_derivative(int ispin,
                                             const double *scaling_factor,
                                             int use_dx, double *grad_contrib) {
  if (ispin < 0 || ispin >= nspin) return 0;
  SpinState &st = spins[ispin];
  if (!st.hc_ready) return 0;
  const int my_m = part.my_nrows;
  const int k = st.k;
  const size_t nk = static_cast<size_t>(my_m) * k;
  const size_t kk = static_cast<size_t>(k) * k;

  bool uniform_sf = true;
  const double sf0 = (k > 0) ? scaling_factor[0] : 1.0;
  for (int j = 1; j < k; ++j) {
    if (scaling_factor[j] != sf0) {
      uniform_sf = false;
      break;
    }
  }

  AlignedBuf<double> hc_scaled_tmp;
  const double *hc = st.HC.data();
  double hc_alpha = sf0;
  if (!uniform_sf) {
    hc_scaled_tmp.allocate(std::max<size_t>(nk, 1));
    const double *hc_in = st.HC.data();
    double *dst_all = hc_scaled_tmp.data();
#pragma omp parallel for schedule(static) if (my_m >= 32)
    for (int i = 0; i < my_m; ++i) {
      const double *src = hc_in + static_cast<size_t>(i) * k;
      double *dst = dst_all + static_cast<size_t>(i) * k;
      for (int j = 0; j < k; ++j) dst[j] = src[j] * scaling_factor[j];
    }
    hc = dst_all;
    hc_alpha = 1.0;
  }

  local_rm_cm(my_m, k, hc_alpha, hc, st.sinp.data(), 0.0, st.GX.data());

  if (st.do_taylor) {
    if (st.taylor_order > 0) {
      AlignedBuf<double> both(std::max<size_t>(2 * kk, 1));
      local_rmT_rm(my_m, k, hc, st.X.data(), both.data());
      local_rmT_rm(my_m, k, hc, st.C0.data(), both.data() + kk);
      part.mpi.allreduce_sum(both.data(), static_cast<int>(2 * kk));
      if (hc_alpha != 1.0) {
        double *bd = both.data();
        for (size_t idx = 0; idx < 2 * kk; ++idx) bd[idx] *= hc_alpha;
      }

      double *R_acc = st.R.data();
      double *left = st.buf2.data();
      double *right = st.buf3.data();
      double *b1 = st.buf1.data();
      std::memset(R_acc, 0, kk * sizeof(double));

      auto accum_taylor_series = [&](const double *m_in, double c1,
                                     bool is_sin) {
        for (int j = 0; j < k; ++j)
          for (int i = 0; i < k; ++i)
            left[i + static_cast<size_t>(j) * k] =
                m_in[i + static_cast<size_t>(j) * k] +
                m_in[j + static_cast<size_t>(i) * k];
        std::memcpy(right, left, kk * sizeof(double));
        double cf = c1;
        mlir_axpy(kk, 1.0, R_acc, cf, left);
        for (int ord = 2; ord <= st.taylor_order; ++ord) {
          cf *= -1.0 / static_cast<double>(
                           2 * ord * (is_sin ? (2 * ord + 1) : (2 * ord - 1)));
          kk_gemm('N', 'N', k, 1.0, st.P.data(), left, 0.0, b1);
          kk_gemm('N', 'N', k, 1.0, right, st.P.data(), 0.0, left);
          std::memcpy(right, left, kk * sizeof(double));
          mlir_axpy(kk, 1.0, left, 1.0, b1);
          mlir_axpy(kk, 1.0, R_acc, cf, left);
        }
      };
      accum_taylor_series(both.data(), -1.0 / 6.0, true);
      accum_taylor_series(both.data() + kk, -1.0 / 2.0, false);

      local_rm_cm(my_m, k, 1.0, st.SX.data(), R_acc, 1.0, st.GX.data());
    }
  } else {
    AlignedBuf<double> both(std::max<size_t>(2 * kk, 1));
    local_rmT_rm(my_m, k, hc, st.X.data(), both.data());
    local_rmT_rm(my_m, k, hc, st.C0.data(), both.data() + kk);
    part.mpi.allreduce_sum(both.data(), static_cast<int>(2 * kk));
    if (hc_alpha != 1.0) {
      double *bd = both.data();
      for (size_t idx = 0; idx < 2 * kk; ++idx) bd[idx] *= hc_alpha;
    }

    const int kc0 = st.diag_kc0;
    const int kc1 = st.diag_kc1;
    const int kc = kc1 - kc0;
    const bool dist_k = (kc0 != 0 || kc1 != k);
    st.buf4.ensure(std::max<size_t>(static_cast<size_t>(k) * kc, 1));

    if (!dist_k) {
      kk_gemm('N', 'N', k, 1.0, both.data(), st.R.data(), 0.0, st.buf1.data());
      kk_gemm('T', 'N', k, 1.0, st.R.data(), st.buf1.data(), 0.0, st.buf2.data());
      kk_gemm('N', 'N', k, 1.0, both.data() + kk, st.R.data(), 0.0, st.buf1.data());
      kk_gemm('T', 'N', k, 1.0, st.R.data(), st.buf1.data(), 0.0, st.buf4.data());

      mlir_diag_combine_b(kk, st.buf2.data(), st.sinp_b.data(), st.buf4.data(),
                          st.cosp_b.data(), st.buf3.data());

      kk_gemm('N', 'T', k, 1.0, st.buf3.data(), st.R.data(), 0.0, st.buf1.data());
      kk_gemm('N', 'N', k, 1.0, st.R.data(), st.buf1.data(), 0.0, st.buf3.data());
    } else {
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
          dgemm_(&trN, &trN, &k, &kc, &k, &one, st.R.data(), &k, st.buf3.data(),
                 &k, &zero, st.buf1.data(), &k);
          dgemm_(&trN, &trT, &k, &k, &kc, &one, st.buf1.data(), &k, R_loc, &k,
                 &zero, st.buf3.data(), &k);
        }
      } else {
        std::memset(st.buf3.data(), 0, kk * sizeof(double));
      }
      part.mpi.allreduce_sum(st.buf3.data(), static_cast<int>(kk));
    }
    double *B = st.buf3.data();
    double *Bsym = st.buf1.data();
    for (int j = 0; j < k; ++j)
      for (int i = 0; i < k; ++i)
        Bsym[i + static_cast<size_t>(j) * k] =
            B[i + static_cast<size_t>(j) * k] +
            B[j + static_cast<size_t>(i) * k];

    local_rm_cm(my_m, k, 1.0, st.SX.data(), Bsym, 1.0, st.GX.data());
  }

  const bool has_prec =
      (st.precond && st.precond->kind != CP2K_MLIR_OT_PRECOND_NONE);
  if (!st.os_valid) {
    if (has_prec) {
      st.PSC0.ensure(std::max<size_t>(nk, 1));
      full_buf_c_spin = -1;
      st.precond->apply(k, st.SC0.data(), full_buf.data(), st.ag_counts,
                        st.ag_displs, st.PSC0.data());
    } else {
      st.PSC0.reset();
    }
    const double *tgt_init = has_prec ? st.PSC0.data() : st.SC0.data();
    st.OS.ensure(std::max<size_t>(kk, 1));
    local_rmT_rm(my_m, k, st.SC0.data(), tgt_init, st.buf1.data());
    part.mpi.reduce_sum_root0(st.buf1.data(), st.OS.data(), static_cast<int>(kk));
    int info = 0;
    if (part.mpi.myrank == 0) {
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
    part.mpi.bcast_int(&info, 1);
    if (info != 0) return 0;
    part.mpi.bcast_double(st.OS.data(), static_cast<int>(kk));
    st.os_valid = true;
  }
  const double *target = has_prec ? st.PSC0.data() : st.SC0.data();

  local_rmT_rm(my_m, k, target, st.GX.data(), st.buf1.data());
  part.mpi.allreduce_sum(st.buf1.data(), static_cast<int>(kk));
  kk_gemm('N', 'N', k, 1.0, st.OS.data(), st.buf1.data(), 0.0, st.buf2.data());
  local_rm_cm(my_m, k, -1.0, st.SC0.data(), st.buf2.data(), 1.0, st.GX.data());

  if (grad_contrib) {
    double g = 0.0;
    if (use_dx) {
      if (st.DX.data() != nullptr) {
        g = local_dot(nk, st.GX.data(), st.DX.data());
        part.mpi.allreduce_sum(&g, 1);
      }
    } else {
      g = -local_dot(nk, st.GX.data(), st.GX.data());
      part.mpi.allreduce_sum(&g, 1);
    }
    *grad_contrib = g;
  }
  return 1;
}

int cp2k_mlir_ot_session::diis_step(
    int *diis_iter_inout, double ds_min_in, double *ls_diis, int ld_diis,
    double *gnorm_out, double *delta_out, double *gradient_out, int *is_sd_out,
    int *singular_out, int *neg_prec_out) {
  if (diis_m <= 0) return 0;
  const int diis_iter = *diis_iter_inout;
  const int diis_bound = std::min(diis_iter + 1, diis_m);
  const int j = diis_iter % diis_m;
  const int my_m = part.my_nrows;

  *is_sd_out = 0;
  *singular_out = 0;
  *neg_prec_out = 0;

  double gnorm_loc = 0.0;
  int64_t k_total = 0;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    k_total += st.k;
    st.H_X[j].ensure(std::max<size_t>(nk, 1));
    st.H_E[j].ensure(std::max<size_t>(nk, 1));
    std::memcpy(st.H_X[j].data(), st.X.data(), nk * sizeof(double));
    if (st.precond && st.precond->kind != CP2K_MLIR_OT_PRECOND_NONE) {
      full_buf_c_spin = -1;
      st.precond->apply(st.k, st.GX.data(), full_buf.data(), st.ag_counts,
                        st.ag_displs, st.H_E[j].data());
      gnorm_loc += mlir_scale_dot(nk, st.GX.data(), st.H_E[j].data(),
                                  -ds_min_in, st.H_E[j].data());
    } else {
      gnorm_loc += mlir_scale_dot(nk, st.GX.data(), st.GX.data(), -ds_min_in,
                                  st.H_E[j].data());
    }
  }

  std::vector<double> dots(static_cast<size_t>(diis_bound + 2), 0.0);
  dots[diis_bound] = gnorm_loc;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    const double *gx = st.GX.data();
    const double *hxj = st.H_X[j].data();
    for (int i = 0; i < diis_bound; ++i) {
      dots[i] += local_dot(nk, gx, st.H_E[i].data());
    }
    if (safer_diis) {
      dots[diis_bound + 1] += local_dot(nk, hxj, gx);
    }
  }
  part.mpi.allreduce_sum(dots.data(), diis_bound + 2);

  const double gnorm = dots[diis_bound];
  const double tr_xold_gx = dots[diis_bound + 1];
  if (gnorm < 0.0) *neg_prec_out = 1;
  *gnorm_out = gnorm;
  const int64_t nk_tot = static_cast<int64_t>(part.n_ao) * k_total;
  if (nk_tot > 0) {
    *delta_out = std::sqrt(std::abs(gnorm) / static_cast<double>(nk_tot));
    *gradient_out = -gnorm;
  } else {
    *delta_out = 0.0;
    *gradient_out = 0.0;
  }

  for (int i = 0; i < diis_bound; ++i) {
    const double val = -ds_min_in * dots[i];
    ls_diis[i + j * ld_diis] = val;
    ls_diis[j + i * ld_diis] = val;
    ls_diis[i + diis_bound * ld_diis] = 1.0;
    ls_diis[diis_bound + i * ld_diis] = 1.0;
  }
  ls_diis[diis_bound + diis_bound * ld_diis] = 0.0;

  const int nsys = diis_bound + 1;
  std::vector<double> c_diis(static_cast<size_t>(nsys), 0.0);
  int info = 0;
  if (part.mpi.myrank == 0) {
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
  part.mpi.bcast_int(&info, 1);
  part.mpi.bcast_double(c_diis.data(), nsys);

  bool do_sd = false;
  if (info != 0) {
    do_sd = true;
    *singular_out = 1;
  } else {
    double tr_xnew_gx_loc = 0.0;
    std::vector<const double *> he_ptrs(static_cast<size_t>(diis_bound));
    std::vector<const double *> hx_ptrs(static_cast<size_t>(diis_bound));
    for (int s = 0; s < nspin; ++s) {
      SpinState &st = spins[s];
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
    if (safer_diis) {
      double tr_xnew_gx = tr_xnew_gx_loc;
      part.mpi.allreduce_sum(&tr_xnew_gx, 1);
      if (tr_xnew_gx - tr_xold_gx > 0.0) do_sd = true;
    }
  }

  if (do_sd) {
    *is_sd_out = 1;
    for (int s = 0; s < nspin; ++s) {
      SpinState &st = spins[s];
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

int cp2k_mlir_ot_session::cg_direction(double *gnorm_inout,
                                       double *gnorm_old_inout,
                                       double *delta_out,
                                       double *gradient_inout,
                                       int *neg_prec_out) {
  const int my_m = part.my_nrows;
  *neg_prec_out = 0;

  double gnorm_cross_loc = 0.0;
  double gnorm_loc = 0.0;
  int64_t k_total = 0;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    k_total += st.k;
    gnorm_cross_loc += local_dot(nk, st.GX.data(), st.GX_old.data());
  }

  for (int s = 0; s < nspin; ++s) {
    SpinState &st = spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    if (st.precond && st.precond->kind != CP2K_MLIR_OT_PRECOND_NONE) {
      full_buf_c_spin = -1;
      st.precond->apply(st.k, st.GX.data(), full_buf.data(), st.ag_counts,
                        st.ag_displs, st.GX_old.data());
      gnorm_loc += local_dot(nk, st.GX.data(), st.GX_old.data());
      std::memcpy(st.GX.data(), st.GX_old.data(), nk * sizeof(double));
    } else {
      gnorm_loc += local_dot(nk, st.GX.data(), st.GX.data());
      std::memcpy(st.GX_old.data(), st.GX.data(), nk * sizeof(double));
    }
  }

  double pair[2] = {gnorm_cross_loc, gnorm_loc};
  part.mpi.allreduce_sum(pair, 2);
  const double gnorm_cross = pair[0];
  const double gnorm = pair[1];
  if (gnorm < 0.0) *neg_prec_out = 1;
  *gnorm_inout = gnorm;

  const int64_t nk_tot = static_cast<int64_t>(part.n_ao) * k_total;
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
    SpinState &st = spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    test_down_loc += mlir_cg_dx_dot(nk, st.GX.data(), st.DX.data(), beta_pr);
  }
  double test_down = test_down_loc;
  part.mpi.allreduce_sum(&test_down, 1);
  if (test_down >= 0.0) {
    beta_pr = 0.0;
    for (int s = 0; s < nspin; ++s) {
      SpinState &st = spins[s];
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

int cp2k_mlir_ot_session::sd_direction(int use_dx, double *gnorm_out,
                                       double *delta_out, double *gradient_out,
                                       int *neg_prec_out) {
  const int my_m = part.my_nrows;
  *neg_prec_out = 0;

  double gnorm_loc = 0.0;
  int64_t k_total = 0;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    k_total += st.k;
    if (st.precond && st.precond->kind != CP2K_MLIR_OT_PRECOND_NONE) {
      full_buf_c_spin = -1;
      AlignedBuf<double> tmp_pgx;
      double *dst = nullptr;
      if (use_dx && st.use_dx) {
        dst = st.DX.data();
      } else {
        tmp_pgx.allocate(std::max<size_t>(nk, 1));
        dst = tmp_pgx.data();
      }
      st.precond->apply(st.k, st.GX.data(), full_buf.data(), st.ag_counts,
                        st.ag_displs, dst);
      if (use_dx && st.use_dx) {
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
  part.mpi.allreduce_sum(&gnorm, 1);
  if (gnorm < 0.0) *neg_prec_out = 1;
  *gnorm_out = gnorm;
  const int64_t nk_tot = static_cast<int64_t>(part.n_ao) * k_total;
  if (nk_tot > 0) {
    *delta_out = std::sqrt(std::abs(gnorm) / static_cast<double>(nk_tot));
    *gradient_out = -gnorm;
  } else {
    *delta_out = 0.0;
    *gradient_out = 0.0;
  }
  return 1;
}

void cp2k_mlir_ot_session::take_step(double ds, int use_dx) {
  const int my_m = part.my_nrows;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    if (use_dx) {
      mlir_axpy(nk, 1.0, st.X.data(), ds, st.DX.data());
    } else {
      mlir_axpy(nk, 1.0, st.X.data(), -ds, st.GX.data());
    }
  }
}

int cp2k_mlir_ot_session::update_orbitals(int ispin) {
  if (ispin < 0 || ispin >= nspin) return 0;
  SpinState &st = spins[ispin];
  const int my_m = part.my_nrows;
  const int k = st.k;
  const size_t nk = static_cast<size_t>(my_m) * k;

  if (has_unit_metric) {
    std::memcpy(st.SX.data(), st.X.data(), nk * sizeof(double));
  } else {
    full_buf_c_spin = -1;
    part.mpi.allgatherv_double(st.X.data(), my_m * k, full_buf.data(),
                               st.ag_counts.data(), st.ag_displs.data());
    S_op.multiply(part, k, full_buf.data(), st.SX.data());
  }

  if (!compute_p_and_funcs(ispin)) return 0;

  local_rm_cm(my_m, k, 1.0, st.C0.data(), st.cosp.data(), 0.0, st.C.data());
  local_rm_cm(my_m, k, 1.0, st.X.data(), st.sinp.data(), 1.0, st.C.data());
  if (full_buf_c_spin == ispin) full_buf_c_spin = -1;
  st.hc_ready = false;
  return 1;
}

int cp2k_mlir_ot_session::compute_dm(
    int ispin, int uniform_occ, double maxocc, const double *occ_numbers,
    int nblk_loc, const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, double *const *blk_ptrs) {
  if (!active || ispin < 0 || ispin >= nspin) return 0;
  SpinState &st = spins[ispin];
  const int k = st.k;

  if (full_buf_c_spin != ispin) {
    part.mpi.allgatherv_double(st.C.data(), part.my_nrows * k, full_buf.data(),
                               st.ag_counts.data(), st.ag_displs.data());
    full_buf_c_spin = ispin;
  }
  const double *c_left = full_buf.data();
  const double alpha = uniform_occ ? maxocc : 1.0;

  if (nblk_loc <= 0) return 1;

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
  groups.reserve(static_cast<size_t>(part.n_blk_rows));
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
        while (end < g1 && (strip_cs == 0 ||
                            strip_cs + col_sz[order[end]] <= kMaxStripCols)) {
          strip_cs += col_sz[order[end]];
          ++end;
        }
        if (end == idx + 1 && uniform_occ) {
          const int b = order[idx];
          const int cs = col_sz[b];
          dgemm_(&trT, &trN, &rs, &cs, &k, &alpha, cl_ptr, &k,
                 c_left + static_cast<size_t>(col_off[b]) * k, &k, &zero,
                 blk_ptrs[b], &rs);
        } else if (end == idx + 1) {
          const int b = order[idx];
          const int cs = col_sz[b];
          rstrip.ensure(static_cast<size_t>(cs) * k);
          const double *src_b = c_left + static_cast<size_t>(col_off[b]) * k;
          for (int r = 0; r < cs; ++r) {
            const double *srow = src_b + static_cast<size_t>(r) * k;
            double *drow = rstrip.data() + static_cast<size_t>(r) * k;
            for (int j = 0; j < k; ++j) drow[j] = srow[j] * occ_numbers[j];
          }
          dgemm_(&trT, &trN, &rs, &cs, &k, &alpha, cl_ptr, &k, rstrip.data(),
                 &k, &zero, blk_ptrs[b], &rs);
        } else {
          rstrip.ensure(static_cast<size_t>(strip_cs) * k);
          pstrip.ensure(static_cast<size_t>(rs) * strip_cs);
          int coff = 0;
          for (int t = idx; t < end; ++t) {
            const int b = order[t];
            const int cs = col_sz[b];
            const double *src_b = c_left + static_cast<size_t>(col_off[b]) * k;
            if (uniform_occ) {
              std::memcpy(rstrip.data() + static_cast<size_t>(coff) * k, src_b,
                          static_cast<size_t>(cs) * k * sizeof(double));
            } else {
              for (int r = 0; r < cs; ++r) {
                const double *srow = src_b + static_cast<size_t>(r) * k;
                double *drow =
                    rstrip.data() + static_cast<size_t>(coff + r) * k;
                for (int j = 0; j < k; ++j) drow[j] = srow[j] * occ_numbers[j];
              }
            }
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

int cp2k_mlir_ot_session::sync_nk_to_dbcsr(
    int ispin, const double *src_loc, bool use_cached_c, int nblk_loc,
    const int *row_off, const int *col_off, const int *row_sz,
    const int *col_sz, double *const *blk_ptrs) {
  if (ispin < 0 || ispin >= nspin) return 0;
  SpinState &st = spins[ispin];
  const int k = st.k;
  if (!use_cached_c || full_buf_c_spin != ispin) {
    part.mpi.allgatherv_double(src_loc, part.my_nrows * k, full_buf.data(),
                               st.ag_counts.data(), st.ag_displs.data());
    full_buf_c_spin = use_cached_c ? ispin : -1;
  }
  const double *full = full_buf.data();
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
