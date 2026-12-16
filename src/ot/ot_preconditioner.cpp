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
#include <memory>
#include <new>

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

namespace {

/* Distributed Hockney/LogP execution cost model (in seconds) calibrated across
 * 1/4/8-rank MPI runs to compare Schulz-2, Schulz-3, and 1D Cholesky inversion
 * without fixed iteration thresholds. */
struct DistInversionCost {
  double t_ring = 0.0;
  double t_sym = 0.0;
  double t_chol = 0.0;

  explicit DistInversionCost(int N, int P, int nthr) {
    const double nd = static_cast<double>(N);
    const double pd = static_cast<double>(std::max(P, 1));
    const double n2 = nd * nd;
    const double n3 = n2 * nd;
    /* Effective per-rank DGEMM throughput, bandwidth, and collective latency.
     */
    const double flops_s =
        80.0e9 * std::max(1.0, 0.85 * static_cast<double>(nthr));
    const double bw_bytes_s =
        (P <= 1) ? 40.0e9 : std::max(6.0e9, 32.0e9 / std::sqrt(pd));
    const double alpha_s = 1.5e-5;
    const double log2p = (P > 1) ? std::log2(pd) : 0.0;

    if (P <= 1) {
      t_ring = (2.0 * n3) / flops_s;
      t_sym = (n2 * 8.0) / bw_bytes_s;
      /* Single-rank LAPACK dpotrf + dpotri: N^3 FLOPs (~0.67x of 1 DGEMM). */
      t_chol = (1.35 * n3) / flops_s;
    } else {
      t_ring = (2.0 * n3) / (pd * flops_s) +
               ((pd - 1.0) / pd) * (8.0 * n2) / bw_bytes_s +
               (pd - 1.0) * alpha_s;
      t_sym = (8.0 * n2) / (pd * bw_bytes_s) + pd * alpha_s;
      const double npan = std::max(pd, std::ceil(nd / 128.0));
      /* 1D row-slab Cholesky: ~3*N^3/P critical-path FLOPs + 1.5*N^2*log2(P)
       * comm. */
      t_chol = (3.0 * n3) / (pd * flops_s) +
               (1.5 * 8.0 * n2 * log2p) / bw_bytes_s +
               (2.0 * npan + pd) * log2p * alpha_s;
    }
  }

  double schulz2_cost(int iters, bool skip_final_xa) const {
    const int n_gemms = std::max(1, 2 * iters - (skip_final_xa ? 1 : 0));
    return static_cast<double>(n_gemms) * t_ring + t_sym;
  }

  double schulz3_cost(int iters) const {
    return static_cast<double>(std::max(1, 3 * iters)) * t_ring + t_sym;
  }
};

/* Predict exact iteration count of safe damped Pan-Reif Schulz-2 from s0 in
 * (0,1). */
int predict_pan_reif_s2_iters(double s0, double tol, int max_iters) {
  if (s0 <= 0.0 || !std::isfinite(s0))
    return max_iters + 1;
  double s = s0;
  for (int it = 1; it <= max_iters; ++it) {
    s = s * (2.0 - s);
    if (1.0 - s < tol)
      return it;
    const double accel = std::min(1.95 / (s + 1.0), 1.85);
    s = std::min(1.0, s * accel);
  }
  return max_iters + 1;
}

/* Predict iteration count of pure cubic Schulz-3 from contraction radius r0 in
 * (0,1). */
int predict_schulz3_iters(double r0, double tol, int max_iters) {
  if (r0 <= 0.0)
    return 0;
  if (r0 >= 1.0 || !std::isfinite(r0))
    return max_iters + 1;
  double r = r0;
  for (int it = 1; it <= max_iters; ++it) {
    r = r * r * r;
    if (r < tol)
      return it;
  }
  return max_iters + 1;
}

/* Predict iteration count of pure quadratic Schulz-2 from contraction radius r0
 * in (0,1). */
int predict_schulz2_iters(double r0, double tol, int max_iters) {
  if (r0 <= 0.0)
    return 0;
  if (r0 >= 1.0 || !std::isfinite(r0))
    return max_iters + 1;
  double r = r0;
  for (int it = 1; it <= max_iters; ++it) {
    r = r * r;
    if (r < tol)
      return it;
  }
  return max_iters + 1;
}

} // namespace

int precond_import(cp2k_mlir_ot_precond_t **handle, int f_comm, int kind,
                   int n_blk_rows, const int *row_blk_size, int n_ao,
                   int is_sym, int nblk_loc, const int *row_blk,
                   const int *col_blk, const int *row_off, const int *col_off,
                   const int *row_sz, const int *col_sz,
                   const double *const *blk_ptrs, const double *full_evals,
                   int n_occ, const double *occ_evals, double energy_gap) {
  if (!handle || n_ao <= 0 || n_blk_rows <= 0)
    return 0;
  if (kind != CP2K_MLIR_OT_PRECOND_SINGLE && kind != CP2K_MLIR_OT_PRECOND_ALL) {
    cp2k_mlir_ot_precond_destroy(handle);
    return 0;
  }
  auto *pc = *handle;
  std::unique_ptr<cp2k_mlir_ot_precond> new_pc;
  if (!pc || pc->part.n_ao != n_ao || pc->part.n_blk_rows != n_blk_rows) {
    new_pc.reset(new (std::nothrow) cp2k_mlir_ot_precond());
    if (!new_pc)
      return 0;
    new_pc->part.init(f_comm, n_blk_rows, row_blk_size, n_ao);
    pc = new_pc.get();
  }
  if (!pc->op_main.import_dbcsr(pc->part, is_sym, 0, 0, nblk_loc, row_blk,
                                col_blk, row_off, col_off, row_sz, col_sz,
                                blk_ptrs, nullptr, /*keep_plan=*/false)) {
    return 0;
  }
  if (kind == CP2K_MLIR_OT_PRECOND_ALL) {
    if (!full_evals || !occ_evals || n_occ <= 0)
      return 0;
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
  pc->kind = kind;
  if (new_pc) {
    delete *handle;
    *handle = new_pc.release();
  }
  return 1;
}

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
                     double *const *x_blk_ptrs) {
  if (!handle || n_ao <= 0 || n_ao > 12288)
    return 0;

  RowPartition part;
  part.init(f_comm, n_blk_rows, row_blk_size, n_ao);
  const size_t loc_elems =
      static_cast<size_t>(part.my_nrows) * static_cast<size_t>(n_ao);
  const int elig_ok =
      part.mpi.allreduce_land(loc_elems <= 32ULL * 1024ULL * 1024ULL ? 1 : 0);
  if (!elig_ok)
    return 0;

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

  const int has_guess = (use_cached_pc || (use_guess && any_x_blk)) ? 1 : 0;
  const double tol = std::max(norm_convergence, 1e-13);
  int cost_threads = cp2k::hpc::omp_max_threads();
  part.mpi.bcast_int(&cost_threads, 1);
  const DistInversionCost cost_model(n_ao, part.mpi.nprocs, cost_threads);

  AlignedBuf<double> X_loc(cp2k::hpc::MemTag::OtTemp);
  bool used_cholesky = false;
  bool converged = false;

  if (!has_guess) {
    /* Cold start: exact 1D distributed Cholesky avoids Arnoldi + multi-step
     * ring GEMMs and stays within 3 slabs of peak memory with ~1e-15 accuracy.
     */
    const int x_ok =
        X_loc.allocate(std::max<size_t>(loc_elems, 1), /*zero=*/false) ? 1 : 0;
    if (!part.mpi.allreduce_land(x_ok))
      return 0;
    converged = cholesky_invert_1d(part, A_op.dense_vals.data(), X_loc.data());
    used_cholesky = converged;
    if (converged && cp2k::hpc::diag_enabled()) {
      cp2k::hpc::runtime_diag().ot_cholesky_calls.fetch_add(
          1, std::memory_order_relaxed);
    }
    if (!converged)
      return 0;
  } else {
    AlignedBuf<double> T_loc(std::max<size_t>(loc_elems, 1), false,
                             cp2k::hpc::MemTag::OtTemp);
    AlignedBuf<double> tmp2_loc(std::max<size_t>(loc_elems, 1), false,
                                cp2k::hpc::MemTag::OtTemp);
    AlignedBuf<double> ring_buf(cp2k::hpc::MemTag::OtTemp);
    if (!part.mpi.allreduce_land((T_loc.data() && tmp2_loc.data()) ? 1 : 0))
      return 0;

    if (use_cached_pc) {
      X_loc = std::move(pc->op_main.dense_vals);
      pc->op_main.valid = false;
    } else {
      RowSlabOp X_imp;
      if (!X_imp.import_dbcsr(
              part, x_is_sym, 0, 1, x_nblk_loc, x_row_blk, x_col_blk, x_row_off,
              x_col_off, x_row_sz, x_col_sz,
              reinterpret_cast<const double *const *>(x_blk_ptrs), nullptr,
              /*keep_plan=*/false)) {
        return 0;
      }
      X_loc = std::move(X_imp.dense_vals);
    }

    if (!ring_dense_matmul(part, X_loc.data(), A_op.dense_vals.data(),
                           T_loc.data(), ring_buf))
      return 0;
    ResidualNorms res = residual_norms_1d(part, T_loc.data());

    enum class InvAlg { kDone, kSchulz2, kSchulz3, kCholesky };
    InvAlg alg = InvAlg::kCholesky;
    bool use_pan_reif = false;
    double tracked_min = 0.0;

    if (std::isfinite(res.cert_spectral_ub) && res.cert_spectral_ub < tol) {
      alg = InvAlg::kDone;
      converged = true;
    } else if (std::isfinite(res.cert_spectral_ub) &&
               res.cert_spectral_ub < 0.70) {
      /* Inside local contraction basin (||I - X0*A||_2 <= r0 < 0.7): no Arnoldi
       * needed! */
      const double r0 = res.cert_spectral_ub;
      const int k2 = predict_schulz2_iters(r0, tol, 20);
      const int k3 = predict_schulz3_iters(r0, tol, 15);
      const bool skip_last_xa = (tol >= 1e-4 && k2 == 1 && r0 * r0 < 0.8 * tol);
      const double c2 = cost_model.schulz2_cost(k2, skip_last_xa);
      const double c3 = cost_model.schulz3_cost(k3);
      const double cc = cost_model.t_chol;
      if (cc <= std::min(c2, c3)) {
        alg = InvAlg::kCholesky;
      } else if (c3 < c2) {
        alg = InvAlg::kSchulz3;
      } else {
        alg = InvAlg::kSchulz2;
      }
    } else {
      /* Outside local basin: certify spectrum via distributed Arnoldi. */
      const ArnoldiSpectrum ar = arnoldi_extremal_1d(part, T_loc.data());
      const bool spectrum_ok = ar.valid && ar.min_ev > 0.0 &&
                               ar.max_ev_ub > 0.0 &&
                               ar.max_imag <= 0.05 * ar.max_ev &&
                               (ar.max_ev_ub / ar.min_ev) <= 1.0e4;
      if (!spectrum_ok) {
        alg = InvAlg::kCholesky;
      } else {
        const double scalingf = 1.9 / (ar.max_ev_ub + ar.min_ev);
        const double s0 = ar.min_ev * scalingf;
        const double r0 = std::max(std::abs(1.0 - s0),
                                   std::abs(1.0 - ar.max_ev_ub * scalingf));
        const int k2 = predict_pan_reif_s2_iters(s0, tol, 24);
        const int k3 = predict_schulz3_iters(r0, tol, 18);
        const double c2 = cost_model.schulz2_cost(k2, false);
        const double c3 = cost_model.schulz3_cost(k3);
        const double cc = cost_model.t_chol;
        if (cc <= std::min(c2, c3) || std::min(k2, k3) > 20) {
          alg = InvAlg::kCholesky;
        } else {
          double *tl = T_loc.data();
          double *xl = X_loc.data();
#pragma omp parallel for schedule(static) if (loc_elems >= 16384)
          for (size_t i = 0; i < loc_elems; ++i) {
            tl[i] *= scalingf;
            xl[i] *= scalingf;
          }
          res = residual_norms_1d(part, tl);
          if (c3 < c2 && r0 < 0.92) {
            alg = InvAlg::kSchulz3;
          } else {
            alg = InvAlg::kSchulz2;
            use_pan_reif = true;
            tracked_min = s0;
          }
        }
      }
    }

    int alg_cfg[3] = {static_cast<int>(alg), use_pan_reif ? 1 : 0,
                      converged ? 1 : 0};
    part.mpi.bcast_int(alg_cfg, 3);
    alg = static_cast<InvAlg>(alg_cfg[0]);
    use_pan_reif = (alg_cfg[1] != 0);
    converged = (alg_cfg[2] != 0);
    part.mpi.bcast_double(&tracked_min, 1);

    if (alg == InvAlg::kSchulz2) {
      double prev_frob = res.frob;
      const double div_floor = std::sqrt(static_cast<double>(n_ao));
      for (int iter = 0; iter < 30; ++iter) {
        const double cur_ub = res.cert_spectral_ub;
        if (!ring_dense_matmul(part, T_loc.data(), X_loc.data(),
                               tmp2_loc.data(), ring_buf))
          return 0;
        mlir_axpy(loc_elems, 2.0, X_loc.data(), -1.0, tmp2_loc.data());

        /* Algebraic submultiplicativity certification for single-step loose
         * tol:
         * ||I - X_new A||_2 = ||(I - X A)^2||_2 <= cur_ub^2. */
        if (!use_pan_reif && tol >= 1e-4 && cur_ub < 0.70 &&
            cur_ub * cur_ub < 0.8 * tol) {
          converged = true;
          break;
        }

        if (use_pan_reif) {
          tracked_min = tracked_min * (2.0 - tracked_min);
          if (tracked_min > 0.0 && tracked_min < 0.85 && cur_ub >= 0.4 &&
              res.frob <= prev_frob * 1.05) {
            const double accel = std::min(1.95 / (tracked_min + 1.0), 1.85);
            tracked_min = std::min(1.0, tracked_min * accel);
            double *xl = X_loc.data();
#pragma omp parallel for schedule(static) if (loc_elems >= 16384)
            for (size_t i = 0; i < loc_elems; ++i)
              xl[i] *= accel;
          } else {
            use_pan_reif = false;
          }
        }

        if (!ring_dense_matmul(part, X_loc.data(), A_op.dense_vals.data(),
                               T_loc.data(), ring_buf))
          return 0;
        prev_frob = res.frob;
        res = residual_norms_1d(part, T_loc.data());
        if (!std::isfinite(res.frob) ||
            res.frob > 2.0 * std::max(prev_frob, div_floor)) {
          converged = false;
          break;
        }
        if (res.cert_spectral_ub < tol) {
          converged = true;
          break;
        }
      }
    } else if (alg == InvAlg::kSchulz3) {
      double prev_frob = res.frob;
      const double div_floor = std::sqrt(static_cast<double>(n_ao));
      for (int iter = 0; iter < 20; ++iter) {
        /* R = I - T in place in T_loc */
        double *rl = T_loc.data();
#pragma omp parallel for schedule(static) if (part.my_nrows >= 32)
        for (int i = 0; i < part.my_nrows; ++i) {
          const int gi = part.my_row0 + i;
          double *row = rl + static_cast<size_t>(i) * n_ao;
          for (int j = 0; j < n_ao; ++j)
            row[j] = (gi == j ? 1.0 : 0.0) - row[j];
        }
        /* tmp2 = R^2; tmp2 += R + I */
        if (!ring_dense_matmul(part, rl, rl, tmp2_loc.data(), ring_buf))
          return 0;
        double *p3 = tmp2_loc.data();
#pragma omp parallel for schedule(static) if (part.my_nrows >= 32)
        for (int i = 0; i < part.my_nrows; ++i) {
          const int gi = part.my_row0 + i;
          const double *rrow = rl + static_cast<size_t>(i) * n_ao;
          double *prow = p3 + static_cast<size_t>(i) * n_ao;
          for (int j = 0; j < n_ao; ++j) {
            prow[j] += rrow[j] + (gi == j ? 1.0 : 0.0);
          }
        }
        /* X_new = (I + R + R^2) * X -> write into T_loc, then swap into X_loc
         */
        if (!ring_dense_matmul(part, p3, X_loc.data(), T_loc.data(), ring_buf))
          return 0;
        std::swap(X_loc, T_loc);

        if (!ring_dense_matmul(part, X_loc.data(), A_op.dense_vals.data(),
                               T_loc.data(), ring_buf))
          return 0;
        prev_frob = res.frob;
        res = residual_norms_1d(part, T_loc.data());
        if (!std::isfinite(res.frob) ||
            res.frob > 2.0 * std::max(prev_frob, div_floor)) {
          converged = false;
          break;
        }
        if (res.cert_spectral_ub < tol) {
          converged = true;
          break;
        }
      }
    }

    /* Release iterative workspaces before direct Cholesky fallback or
     * symmetrization. */
    T_loc.reset();
    tmp2_loc.reset();
    ring_buf.reset();

    if (!converged) {
      /* Selected direct Cholesky or closed-loop fallback after iterative
       * non-convergence. */
      converged =
          cholesky_invert_1d(part, A_op.dense_vals.data(), X_loc.data());
      used_cholesky = converged;
      if (converged && cp2k::hpc::diag_enabled()) {
        cp2k::hpc::runtime_diag().ot_cholesky_calls.fetch_add(
            1, std::memory_order_relaxed);
      }
      if (!converged)
        return 0;
    } else if (cp2k::hpc::diag_enabled()) {
      cp2k::hpc::runtime_diag().ot_schulz_calls.fetch_add(
          1, std::memory_order_relaxed);
    }
  }

  A_op.reset();
  if (!used_cholesky) {
    if (!symmetrize_1d_row_slab(part, X_loc.data()))
      return 0;
  }

  std::unique_ptr<cp2k_mlir_ot_precond> new_pc;
  const bool need_new =
      (!pc || pc->part.n_ao != n_ao || pc->part.n_blk_rows != n_blk_rows);
  if (need_new) {
    new_pc.reset(new (std::nothrow) cp2k_mlir_ot_precond());
  }
  if (!part.mpi.allreduce_land((!need_new || new_pc != nullptr) ? 1 : 0))
    return 0;
  if (new_pc) {
    new_pc->part = part;
    pc = new_pc.get();
  }
  if (any_x_blk) {
    if (!scatter_slab_to_dbcsr_blocks(part, X_loc.data(), x_nblk_loc,
                                      x_row_blk, x_row_off, x_col_off,
                                      x_row_sz, x_col_sz, x_blk_ptrs))
      return 0;
  }
  pc->kind = CP2K_MLIR_OT_PRECOND_SINGLE;
  pc->op_trans.reset();
  std::vector<double>().swap(pc->full_evals);
  std::vector<double>().swap(pc->occ_evals);
  pc->op_main.reset();
  pc->op_main.valid = true;
  pc->op_main.is_dense = true;
  X_loc.set_tag(cp2k::hpc::MemTag::OtPersistent);
  pc->op_main.dense_vals = std::move(X_loc);
  if (new_pc) {
    delete *handle;
    *handle = new_pc.release();
  }
  return 1;
}

} // namespace cp2k::ot
