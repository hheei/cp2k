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

bool SpinState::allocate(const RowPartition &part, int k_in, int diis_m_in,
                         bool udx, bool ugx) {
  k = k_in;
  diis_m = diis_m_in;
  use_dx = udx;
  use_gx_old = ugx;
  part.build_allgatherv_counts(k, ag_counts, ag_displs);

  const size_t nk = std::max<size_t>(static_cast<size_t>(part.my_nrows) * k, 1);
  const size_t kk = std::max<size_t>(static_cast<size_t>(k) * k, 1);
  PSC0.reset();
  if (!C0.ensure(nk) || !SC0.ensure(nk) || !C.ensure(nk) || !X.ensure(nk) ||
      !SX.ensure(nk) || !HC.ensure(nk) || !GX.ensure(nk))
    return false;
  if (use_dx) {
    if (!DX.ensure(nk))
      return false;
    std::memset(DX.data(), 0, nk * sizeof(double));
  }
  if (use_gx_old) {
    if (!GX_old.ensure(nk))
      return false;
    std::memset(GX_old.data(), 0, nk * sizeof(double));
  }
  if (diis_m > 0) {
    H_X.resize(static_cast<size_t>(diis_m));
    H_E.resize(static_cast<size_t>(diis_m));
    for (int i = 0; i < diis_m; ++i) {
      H_X[static_cast<size_t>(i)].set_tag(cp2k::hpc::MemTag::OtPersistent);
      H_E[static_cast<size_t>(i)].set_tag(cp2k::hpc::MemTag::OtPersistent);
    }
  }
  cosp_b.reset();
  sinp_b.reset();
  OS.reset();
  buf4.reset();
  if (!P.ensure(kk) || !R.ensure(kk) || !cosp.ensure(kk) || !sinp.ensure(kk) ||
      !buf1.ensure(kk) || !buf2.ensure(kk) || !buf3.ensure(kk))
    return false;
  evals.assign(static_cast<size_t>(k), 0.0);
  return true;
}

} // namespace cp2k::ot

using cp2k::hpc::AlignedBuf;
using cp2k::hpc::OpenBlasSingleThreadGuard;
using namespace cp2k::ot;

namespace {

/* Joint value + gradient Taylor order bound for cos(sqrt(P)) and sinc(sqrt(P)):
 * For alternating series of cos(sqrt(x)) (x >= 0):
 *   |cos(sqrt(x)) - T_N(x)|      <= x^{N+1} / (2N+2)!
 *   sqrt(x) * |d/dx (cos - T_N)| <= (N+1) * x^{N+1/2} / (2N+2)!
 * Monotonic decrease of omitted terms requires x < (2N+3)*(2N+4).
 * Returns max_taylor + 1 if degree max_taylor cannot certify eps_taylor. */
int taylor_order_for_bound(double x, double eps_taylor, int max_taylor) {
  if (x <= 0.0)
    return 0;
  if (!std::isfinite(x))
    return max_taylor + 1;
  const double sx = std::sqrt(x);
  double fact = 2.0;  /* (2*0 + 2)! = 2 */
  double x_pow = 1.0; /* x^N */
  for (int n = 0; n <= max_taylor; ++n) {
    const double mono_limit =
        static_cast<double>(2 * n + 3) * static_cast<double>(2 * n + 4);
    const double err_val = (x_pow * x) / fact;
    const double err_grad = (static_cast<double>(n + 1) * x_pow * sx) / fact;
    if (x < mono_limit && std::max(err_val, err_grad) <= eps_taylor) {
      return n;
    }
    x_pow *= x;
    fact *= static_cast<double>(2 * n + 3) * static_cast<double>(2 * n + 4);
  }
  return max_taylor + 1;
}

/* Certified upper bound on lambda_max(P) for symmetric PSD P (col-major k x k).
 * Runs on rank 0 only when cheap O(k^2) PSD norm bounds cannot already certify
 * the Taylor branch. Combines max-norm column + irrational trig mix so no
 * localized or antisymmetric dominant eigenvector can be missed. */
double certified_psd_max_ev(int k, const double *P, double eps_taylor,
                            int max_taylor) {
  double gersh = 0.0;
  double frob2 = 0.0;
  double tr = 0.0;
  double d_max = 0.0;
  int max_col = 0;
  double max_col_n2 = -1.0;

  for (int j = 0; j < k; ++j) {
    const double *pcol = P + static_cast<size_t>(j) * k;
    double col_l1 = 0.0;
    double col_n2 = 0.0;
    for (int i = 0; i < k; ++i) {
      const double v = pcol[i];
      col_l1 += std::abs(v);
      col_n2 += v * v;
    }
    gersh = std::max(gersh, col_l1);
    frob2 += col_n2;
    const double d = pcol[j];
    tr += d;
    d_max = std::max(d_max, d);
    if (col_n2 > max_col_n2) {
      max_col_n2 = col_n2;
      max_col = j;
    }
  }
  const double frob = std::sqrt(std::max(0.0, frob2));
  const double ub_cheap = std::min({gersh, frob, (tr > 0.0 ? tr : frob)});
  if (ub_cheap <= 0.0 || !std::isfinite(ub_cheap))
    return ub_cheap;

  /* Fast exit: cheap exact upper bound already certifies the Taylor branch. */
  if (taylor_order_for_bound(ub_cheap, eps_taylor, max_taylor) <= max_taylor) {
    return ub_cheap;
  }

  const double lb_cheap =
      std::max({d_max, frob / std::sqrt(static_cast<double>(k)),
                std::max(0.0, tr) / static_cast<double>(k)});

  /* Certified symmetric Lanczos with full 2-pass reorthogonalization. */
  const int m_max = std::min(20, k);
  std::vector<double> V(static_cast<size_t>(k) * (m_max + 1), 0.0);
  std::vector<double> w(static_cast<size_t>(k), 0.0);
  std::vector<double> alpha(static_cast<size_t>(m_max), 0.0);
  std::vector<double> beta(static_cast<size_t>(m_max), 0.0);

  const double *seed_col = P + static_cast<size_t>(max_col) * k;
  const double col_scale =
      (max_col_n2 > 0.0) ? (1.0 / std::sqrt(max_col_n2)) : 0.0;
  double v0_n2 = 0.0;
  for (int i = 0; i < k; ++i) {
    const double trig =
        std::sin(0.731 * (i + 1)) + 0.37 * std::cos(1.193 * (i + 1));
    const double val = seed_col[i] * col_scale + 0.25 * trig;
    V[i] = val;
    v0_n2 += val * val;
  }
  if (v0_n2 <= 0.0)
    return ub_cheap;
  const double inv_v0 = 1.0 / std::sqrt(v0_n2);
  for (int i = 0; i < k; ++i)
    V[i] *= inv_v0;

  const char trN = 'N';
  const double one = 1.0, zero = 0.0;
  const int inc1 = 1;
  int m_eff = 0;
  double beta_last = 0.0;
  {
    OpenBlasSingleThreadGuard blas_guard;
    for (int j = 0; j < m_max; ++j) {
      m_eff = j + 1;
      const double *vj = V.data() + static_cast<size_t>(j) * k;
      dgemv_(&trN, &k, &k, &one, P, &k, vj, &inc1, &zero, w.data(), &inc1);

      double aj = 0.0;
      for (int i = 0; i < k; ++i)
        aj += vj[i] * w[i];
      alpha[j] = aj;

      /* Full 2-pass reorthogonalization against V[:, 0..j] for exact symmetry.
       */
      for (int pass = 0; pass < 2; ++pass) {
        for (int s = 0; s <= j; ++s) {
          const double *vs = V.data() + static_cast<size_t>(s) * k;
          double d = 0.0;
          for (int i = 0; i < k; ++i)
            d += vs[i] * w[i];
          for (int i = 0; i < k; ++i)
            w[i] -= d * vs[i];
        }
      }
      double wn2 = 0.0;
      for (int i = 0; i < k; ++i)
        wn2 += w[i] * w[i];
      const double bj = std::sqrt(std::max(0.0, wn2));
      beta_last = bj;
      if (bj <= 1e-13 * std::max(1.0, ub_cheap))
        break;
      if (j + 1 < m_max) {
        beta[j] = bj;
        double *vnext = V.data() + static_cast<size_t>(j + 1) * k;
        const double invb = 1.0 / bj;
        for (int i = 0; i < k; ++i)
          vnext[i] = w[i] * invb;
      }
    }
  }

  std::vector<double> T(static_cast<size_t>(m_eff) * m_eff, 0.0);
  for (int j = 0; j < m_eff; ++j) {
    T[j + static_cast<size_t>(j) * m_eff] = alpha[j];
    if (j + 1 < m_eff) {
      T[(j + 1) + static_cast<size_t>(j) * m_eff] = beta[j];
      T[j + static_cast<size_t>(j + 1) * m_eff] = beta[j];
    }
  }
  std::vector<double> ev(static_cast<size_t>(m_eff), 0.0);
  const char jobV = 'V', uploU = 'U';
  int lwork = 1 + 6 * m_eff + 2 * m_eff * m_eff;
  int liwork = 3 + 5 * m_eff;
  int info = 0;
  std::vector<double> work(static_cast<size_t>(lwork));
  std::vector<int> iwork(static_cast<size_t>(liwork));
  dsyevd_(&jobV, &uploU, &m_eff, T.data(), &m_eff, ev.data(), work.data(),
          &lwork, iwork.data(), &liwork, &info);
  if (info != 0)
    return ub_cheap;

  const double theta_max = ev[m_eff - 1];
  const double ritz_res =
      beta_last *
      std::abs(T[(m_eff - 1) + static_cast<size_t>(m_eff - 1) * m_eff]);
  if (!std::isfinite(theta_max) || theta_max <= 0.0 ||
      ritz_res > 0.02 * theta_max) {
    /* Unconverged Lanczos: fall back to 100% certified norm upper bound. */
    return ub_cheap;
  }
  return std::min(ub_cheap, std::max(lb_cheap, theta_max + ritz_res));
}

/* Equilibrated Householder nullspace-projected weighted Pulay DIIS solver:
 * Minimizes c^T B c s.t. 1^T c = 1 in the exact P-weighted metric.
 * Returns:
 *   1 = well-conditioned weighted Pulay succeeded (c populated)
 *   2 = normal equations ill-conditioned / ||c||_1 excessive -> try QR-DIIS
 *   0 = indefinite or invalid B -> fall back to SD */
int solve_weighted_nullspace_pulay(int m, const double *ls_diis, int ld_diis,
                                   std::vector<double> &c,
                                   double rcond_qr = 1e-11,
                                   double max_c_l1 = 1.0e4) {
  c.assign(static_cast<size_t>(m), 0.0);
  if (m <= 0)
    return 0;
  if (m == 1) {
    c[0] = 1.0;
    return 1;
  }

  std::vector<double> D(static_cast<size_t>(m), 0.0);
  double dnorm2 = 0.0;
  for (int i = 0; i < m; ++i) {
    const double bii = ls_diis[i + static_cast<size_t>(i) * ld_diis];
    if (!std::isfinite(bii) || bii <= 1.0e-300)
      return 0;
    D[i] = 1.0 / std::sqrt(bii);
    dnorm2 += D[i] * D[i];
  }
  const double dnorm = std::sqrt(dnorm2);
  const double gamma = 1.0 / dnorm;

  /* Dimensionless symmetric correlation matrix Bt = D B D, unit constraint bhat
   * = D / ||D||. */
  std::vector<double> Bt(static_cast<size_t>(m) * m, 0.0);
  std::vector<double> bhat(static_cast<size_t>(m), 0.0);
  for (int j = 0; j < m; ++j) {
    bhat[j] = D[j] * gamma;
    for (int i = 0; i < m; ++i) {
      const double sym = 0.5 * (ls_diis[i + static_cast<size_t>(j) * ld_diis] +
                                ls_diis[j + static_cast<size_t>(i) * ld_diis]);
      Bt[i + static_cast<size_t>(j) * m] = sym * D[i] * D[j];
    }
  }

  /* Householder reflector H = [s_sign * bhat, Z] where Z spans bhat^perp. */
  const double s_sign = (bhat[0] >= 0.0) ? -1.0 : 1.0;
  std::vector<double> u = bhat;
  u[0] -= s_sign;
  double un2 = 0.0;
  for (double v : u)
    un2 += v * v;
  std::vector<double> H(static_cast<size_t>(m) * m, 0.0);
  for (int i = 0; i < m; ++i)
    H[i + static_cast<size_t>(i) * m] = 1.0;
  if (un2 > 1.0e-30) {
    const double tau = 2.0 / un2;
    for (int j = 0; j < m; ++j)
      for (int i = 0; i < m; ++i)
        H[i + static_cast<size_t>(j) * m] -= tau * u[i] * u[j];
  }

  std::vector<double> BtH(static_cast<size_t>(m) * m, 0.0);
  std::vector<double> Aproj(static_cast<size_t>(m) * m, 0.0);
  for (int j = 0; j < m; ++j)
    for (int k = 0; k < m; ++k)
      for (int i = 0; i < m; ++i)
        BtH[i + static_cast<size_t>(j) * m] +=
            Bt[i + static_cast<size_t>(k) * m] *
            H[k + static_cast<size_t>(j) * m];
  for (int j = 0; j < m; ++j)
    for (int i = 0; i < m; ++i)
      for (int k = 0; k < m; ++k)
        Aproj[i + static_cast<size_t>(j) * m] +=
            H[k + static_cast<size_t>(i) * m] *
            BtH[k + static_cast<size_t>(j) * m];

  const int p = m - 1;
  std::vector<double> M(static_cast<size_t>(p) * p, 0.0);
  std::vector<double> rhs(static_cast<size_t>(p), 0.0);
  for (int j = 0; j < p; ++j) {
    rhs[j] = -gamma * s_sign * Aproj[(j + 1) + 0 * m];
    for (int i = 0; i < p; ++i) {
      M[i + static_cast<size_t>(j) * p] =
          0.5 * (Aproj[(i + 1) + static_cast<size_t>(j + 1) * m] +
                 Aproj[(j + 1) + static_cast<size_t>(i + 1) * m]);
    }
  }

  std::vector<double> ev(static_cast<size_t>(p), 0.0);
  const char jobV = 'V', uploU = 'U';
  int lwork = 1 + 6 * p + 2 * p * p;
  int liwork = 3 + 5 * p;
  int info = 0;
  std::vector<double> work(static_cast<size_t>(lwork));
  std::vector<int> iwork(static_cast<size_t>(liwork));
  dsyevd_(&jobV, &uploU, &p, M.data(), &p, ev.data(), work.data(), &lwork,
          iwork.data(), &liwork, &info);
  if (info != 0)
    return 0;

  const double smax = ev[p - 1];
  const double smin = ev[0];
  if (!std::isfinite(smax) || smax <= 0.0)
    return 0;
  if (smin < -1.0e-6 * smax)
    return 0; /* strongly indefinite preconditioner */
  if (smin <= rcond_qr * smax)
    return 2; /* switch to zero-squaring QR-DIIS */

  std::vector<double> z(static_cast<size_t>(p), 0.0);
  for (int k = 0; k < p; ++k) {
    double vtr = 0.0;
    for (int i = 0; i < p; ++i)
      vtr += M[i + static_cast<size_t>(k) * p] * rhs[i];
    const double coeff = vtr / ev[k];
    for (int i = 0; i < p; ++i)
      z[i] += coeff * M[i + static_cast<size_t>(k) * p];
  }

  double sum_c = 0.0, l1_c = 0.0;
  for (int i = 0; i < m; ++i) {
    double yi = gamma * bhat[i];
    for (int j = 0; j < p; ++j)
      yi += H[i + static_cast<size_t>(j + 1) * m] * z[j];
    c[i] = D[i] * yi;
    sum_c += c[i];
    l1_c += std::abs(c[i]);
  }
  if (!std::isfinite(sum_c) || std::abs(sum_c) < 1.0e-12 || l1_c > max_c_l1) {
    return 2;
  }
  for (int i = 0; i < m; ++i)
    c[i] /= sum_c;
  return 1;
}

/* Distributed difference-form QR-DIIS directly on preconditioned error vectors
 * H_E (avoids normal-equation condition squaring kappa(E)^2 when B = G^T P G
 * stalls). Anchors at newest slot j_newest: c = e_{j_newest} + sum_{t} w_t
 * (e_{i_t} - e_{j_newest}). */
bool solve_distributed_qr_diis(const RowPartition &part,
                               const std::vector<SpinState> &spins,
                               int diis_bound, int j_newest,
                               std::vector<double> &c_out, double rcond = 1e-12,
                               double max_c_l1 = 1.0e4) {
  c_out.assign(static_cast<size_t>(diis_bound), 0.0);
  if (diis_bound <= 1) {
    if (diis_bound == 1)
      c_out[0] = 1.0;
    return diis_bound == 1;
  }
  const int p = diis_bound - 1;
  std::vector<int> idx_list;
  idx_list.reserve(static_cast<size_t>(p));
  for (int i = 0; i < diis_bound; ++i) {
    if (i != j_newest)
      idx_list.push_back(i);
  }

  const int my_m = part.my_nrows;
  size_t tot_loc = 0;
  for (const auto &st : spins)
    tot_loc += static_cast<size_t>(my_m) * st.k;

  /* Pack flattened local difference vectors Q_t = H_E[i_t] - H_E[j_newest] and
   * -H_E[j_newest]. */
  std::vector<AlignedBuf<double>> Q(static_cast<size_t>(p));
  for (auto &q : Q)
    q.set_tag(cp2k::hpc::MemTag::OtTemp);
  AlignedBuf<double> e_ref(std::max<size_t>(tot_loc, 1), false,
                           cp2k::hpc::MemTag::OtTemp);
  int alloc_ok = (e_ref.data() != nullptr) ? 1 : 0;
  for (int t = 0; t < p && alloc_ok; ++t) {
    if (!Q[t].allocate(std::max<size_t>(tot_loc, 1)))
      alloc_ok = 0;
  }
  if (!part.mpi.allreduce_land(alloc_ok))
    return false;
  std::vector<double> col_n2(static_cast<size_t>(p), 0.0);
  {
    size_t off = 0;
    for (const auto &st : spins) {
      const size_t nk = static_cast<size_t>(my_m) * st.k;
      if (nk > 0) {
        std::memcpy(e_ref.data() + off, st.H_E[j_newest].data(),
                    nk * sizeof(double));
      }
      off += nk;
    }
  }
  for (int t = 0; t < p; ++t) {
    double *qt = Q[t].data();
    const double *er = e_ref.data();
    size_t off = 0;
    double n2 = 0.0;
    for (const auto &st : spins) {
      const size_t nk = static_cast<size_t>(my_m) * st.k;
      const double *et = st.H_E[idx_list[t]].data();
      for (size_t i = 0; i < nk; ++i) {
        const double v = et[i] - er[off + i];
        qt[off + i] = v;
        n2 += v * v;
      }
      off += nk;
    }
    col_n2[t] = n2;
  }
  part.mpi.allreduce_sum(col_n2.data(), p);

  std::vector<double> col_scale(static_cast<size_t>(p), 0.0);
  for (int t = 0; t < p; ++t) {
    if (col_n2[t] > 1.0e-300) {
      col_scale[t] = 1.0 / std::sqrt(col_n2[t]);
      double *qt = Q[t].data();
      const double sc = col_scale[t];
      for (size_t i = 0; i < tot_loc; ++i)
        qt[i] *= sc;
    }
  }

  /* 2-pass distributed Modified Gram-Schmidt -> orthonormal Q[0..p-1],
   * upper-tri R (p x p). */
  std::vector<double> R(static_cast<size_t>(p) * p, 0.0);
  for (int j = 0; j < p; ++j) {
    double *qj = Q[j].data();
    if (j > 0) {
      for (int pass = 0; pass < 2; ++pass) {
        std::vector<double> d(static_cast<size_t>(j), 0.0);
        for (int i = 0; i < j; ++i)
          d[i] = local_dot(tot_loc, Q[i].data(), qj);
        part.mpi.allreduce_sum(d.data(), j);
        for (int i = 0; i < j; ++i) {
          R[i + static_cast<size_t>(j) * p] += d[i];
          const double *qi = Q[i].data();
          const double di = d[i];
          for (size_t r = 0; r < tot_loc; ++r)
            qj[r] -= di * qi[r];
        }
      }
    }
    double n2 = local_dot(tot_loc, qj, qj);
    part.mpi.allreduce_sum(&n2, 1);
    const double nrm = std::sqrt(std::max(0.0, n2));
    R[j + static_cast<size_t>(j) * p] = nrm;
    if (nrm > 1.0e-30) {
      const double invn = 1.0 / nrm;
      for (size_t r = 0; r < tot_loc; ++r)
        qj[r] *= invn;
    } else {
      std::memset(qj, 0, tot_loc * sizeof(double));
    }
  }

  /* Project rhs = -e_ref onto orthonormal basis Q. */
  std::vector<double> g(static_cast<size_t>(p), 0.0);
  for (int t = 0; t < p; ++t) {
    g[t] = -local_dot(tot_loc, Q[t].data(), e_ref.data());
  }
  part.mpi.allreduce_sum(g.data(), p);

  /* Solve tiny p x p SVD least-squares R * w = g on rank 0, broadcast c_out. */
  int ok = 0;
  if (part.mpi.myrank == 0) {
    std::vector<double> s(static_cast<size_t>(p), 0.0);
    std::vector<double> u(static_cast<size_t>(p) * p, 0.0);
    std::vector<double> vt(static_cast<size_t>(p) * p, 0.0);
    int lwork = std::max(4 * p * p + 7 * p, 64);
    int info = 0;
    std::vector<double> work(static_cast<size_t>(lwork));
    std::vector<int> iwork(static_cast<size_t>(8 * p));
    const char jobA = 'A';
    dgesdd_(&jobA, &p, &p, R.data(), &p, s.data(), u.data(), &p, vt.data(), &p,
            work.data(), &lwork, iwork.data(), &info);
    if (info == 0 && s[0] > 0.0) {
      const double thresh = rcond * s[0];
      std::vector<double> y(static_cast<size_t>(p), 0.0);
      for (int k = 0; k < p; ++k) {
        if (s[k] > thresh) {
          double utg = 0.0;
          for (int i = 0; i < p; ++i)
            utg += u[i + static_cast<size_t>(k) * p] * g[i];
          y[k] = utg / s[k];
        }
      }
      double sum_w = 0.0;
      for (int t = 0; t < p; ++t) {
        double wt = 0.0;
        for (int k = 0; k < p; ++k)
          wt += vt[k + static_cast<size_t>(t) * p] * y[k];
        const double ct = wt * col_scale[t];
        c_out[idx_list[t]] = ct;
        sum_w += ct;
      }
      c_out[j_newest] = 1.0 - sum_w;
      double l1 = 0.0;
      bool finite_ok = true;
      for (double cv : c_out) {
        if (!std::isfinite(cv))
          finite_ok = false;
        l1 += std::abs(cv);
      }
      ok = (finite_ok && l1 <= max_c_l1) ? 1 : 0;
    }
  }
  part.mpi.bcast_int(&ok, 1);
  if (ok)
    part.mpi.bcast_double(c_out.data(), diis_bound);
  return ok != 0;
}

} // namespace

int cp2k_mlir_ot_session::set_overlap(int is_sym, int nblk_loc,
                                      const int *row_blk, const int *col_blk,
                                      const int *row_off, const int *col_off,
                                      const int *row_sz, const int *col_sz,
                                      const double *const *blk_ptrs) {
  if (has_unit_metric)
    return 1;
  return S_op.import_dbcsr(part, is_sym, 0, 0, nblk_loc, row_blk, col_blk,
                           row_off, col_off, row_sz, col_sz, blk_ptrs, nullptr,
                           /*keep_plan=*/false)
             ? 1
             : 0;
}

int cp2k_mlir_ot_session::init_spin(int ispin, int nblk_loc, const int *row_off,
                                    const int *col_off, const int *row_sz,
                                    const int *col_sz,
                                    const double *const *blk_ptrs) {
  if (ispin < 0 || ispin >= nspin)
    return 0;
  SpinState &st = spins[ispin];
  const int k = st.k;
  const size_t nk = static_cast<size_t>(part.my_nrows) * k;

  if (!import_nk_from_dbcsr(part, k, nblk_loc, row_off, col_off, row_sz, col_sz,
                            blk_ptrs, st.C0.data()))
    return 0;

  std::memcpy(st.C.data(), st.C0.data(), nk * sizeof(double));
  std::memset(st.X.data(), 0, nk * sizeof(double));
  std::memset(st.SX.data(), 0, nk * sizeof(double));
  std::memset(st.GX.data(), 0, nk * sizeof(double));
  if (st.use_dx)
    std::memset(st.DX.data(), 0, nk * sizeof(double));
  if (st.use_gx_old)
    std::memset(st.GX_old.data(), 0, nk * sizeof(double));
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
  if (ispin < 0 || ispin >= nspin)
    return;
  if (spins[ispin].precond != precond) {
    spins[ispin].precond = precond;
    spins[ispin].os_valid = false;
  }
}

int cp2k_mlir_ot_session::calc_hc(int ispin, int is_sym, int nblk_loc,
                                  const int *row_blk, const int *col_blk,
                                  const int *row_off, const int *col_off,
                                  const int *row_sz, const int *col_sz,
                                  const double *const *blk_ptrs) {
  if (!active || ispin < 0 || ispin >= nspin)
    return 0;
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

int cp2k_mlir_ot_session::import_hc(int ispin, int nblk_loc, const int *row_off,
                                    const int *col_off, const int *row_sz,
                                    const int *col_sz,
                                    const double *const *blk_ptrs) {
  if (ispin < 0 || ispin >= nspin)
    return 0;
  SpinState &st = spins[ispin];
  if (!import_nk_from_dbcsr(part, st.k, nblk_loc, row_off, col_off, row_sz,
                            col_sz, blk_ptrs, st.HC.data()))
    return 0;
  st.hc_ready = true;
  st.hc_ever_set = true;
  return 1;
}

int cp2k_mlir_ot_session::compute_p_and_funcs(int ispin) {
  SpinState &st = spins[ispin];
  const int k = st.k;
  if (k == 0)
    return 1;
  const size_t kk = static_cast<size_t>(k) * k;

  local_rmT_rm(part.my_nrows, k, st.X.data(), st.SX.data(), st.buf1.data());
  part.mpi.reduce_sum_root0(st.buf1.data(), st.P.data(), static_cast<int>(kk));
  double max_ev = 0.0;
  if (part.mpi.myrank == 0) {
    /* Enforce exact symmetry of P = X^T S X before spectral estimation and
     * Taylor/dsyevd. */
    double *pm = st.P.data();
    for (int j = 0; j < k; ++j) {
      for (int i = j + 1; i < k; ++i) {
        const double avg = 0.5 * (pm[i + static_cast<size_t>(j) * k] +
                                  pm[j + static_cast<size_t>(i) * k]);
        pm[i + static_cast<size_t>(j) * k] = avg;
        pm[j + static_cast<size_t>(i) * k] = avg;
      }
    }
    max_ev = certified_psd_max_ev(k, pm, eps_taylor, max_taylor);
  }
  part.mpi.bcast_double(st.P.data(), static_cast<int>(kk));
  part.mpi.bcast_double(&max_ev, 1);
  st.largest_eval_ub = max_ev;

  const int N = taylor_order_for_bound(max_ev, eps_taylor, max_taylor);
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
      try {
        std::vector<double> work(static_cast<size_t>(lwork));
        std::vector<int> iwork(static_cast<size_t>(liwork));
        dsyevd_(&jobV, &uploU, &k, st.R.data(), &k, st.evals.data(),
                work.data(), &lwork, iwork.data(), &liwork, &info);
      } catch (...) {
        info = -99;
      }
    }
    part.mpi.bcast_int(&info, 1);
    if (info != 0)
      return 0;
    part.mpi.bcast_double(st.evals.data(), k);
    part.mpi.bcast_double(st.R.data(), static_cast<int>(kk));

    for (int i = 0; i < k; ++i)
      st.evals[i] = std::max(0.0, st.evals[i]);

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
        for (int i = 0; i < k; ++i)
          bcol[i] = rcol[i] * d;
      }
      kk_gemm('N', 'T', k, 1.0, Rm, b1, 0.0, st.cosp.data());
#pragma omp parallel for schedule(static) if (k >= 128)
      for (int j = 0; j < k; ++j) {
        const double d = qs_ot_sinc_scalar(std::sqrt(st.evals[j]));
        const double *rcol = Rm + static_cast<size_t>(j) * k;
        double *bcol = b1 + static_cast<size_t>(j) * k;
        for (int i = 0; i < k; ++i)
          bcol[i] = rcol[i] * d;
      }
      kk_gemm('N', 'T', k, 1.0, Rm, b1, 0.0, st.sinp.data());
    } else {
      AlignedBuf<double> both_cs(2 * kk, false, cp2k::hpc::MemTag::OtTemp);
      if (!part.mpi.allreduce_land(both_cs.data() ? 1 : 0))
        return 0;
      const char trN = 'N', trT = 'T';
      const double one = 1.0, zero = 0.0;
      if (kc > 0) {
        OpenBlasSingleThreadGuard blas_guard;
        for (int j = 0; j < kc; ++j) {
          const double d = std::cos(std::sqrt(st.evals[kc0 + j]));
          const double *rcol = R_loc + static_cast<size_t>(j) * k;
          double *bcol = b1 + static_cast<size_t>(j) * k;
          for (int i = 0; i < k; ++i)
            bcol[i] = rcol[i] * d;
        }
        dgemm_(&trN, &trT, &k, &k, &kc, &one, R_loc, &k, b1, &k, &zero,
               both_cs.data(), &k);
        for (int j = 0; j < kc; ++j) {
          const double d = qs_ot_sinc_scalar(std::sqrt(st.evals[kc0 + j]));
          const double *rcol = R_loc + static_cast<size_t>(j) * k;
          double *bcol = b1 + static_cast<size_t>(j) * k;
          for (int i = 0; i < k; ++i)
            bcol[i] = rcol[i] * d;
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
    if (!st.cosp_b.ensure(k_kc) || !st.sinp_b.ensure(k_kc))
      return 0;
    eval_p2m_b_matrices_mlir(k, kc0, kc1, st.evals.data(), st.cosp_b.data(),
                             st.sinp_b.data());
  }
  return 1;
}

int cp2k_mlir_ot_session::compute_derivative(int ispin,
                                             const double *scaling_factor,
                                             int use_dx, double *grad_contrib) {
  if (ispin < 0 || ispin >= nspin)
    return 0;
  SpinState &st = spins[ispin];
  if (!st.hc_ready)
    return 0;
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

  AlignedBuf<double> hc_scaled_tmp(cp2k::hpc::MemTag::OtTemp);
  const double *hc = st.HC.data();
  double hc_alpha = sf0;
  if (!uniform_sf) {
    const int hc_ok =
        hc_scaled_tmp.allocate(std::max<size_t>(nk, 1)) ? 1 : 0;
    if (!part.mpi.allreduce_land(hc_ok))
      return 0;
    const double *hc_in = st.HC.data();
    double *dst_all = hc_scaled_tmp.data();
#pragma omp parallel for schedule(static) if (my_m >= 32)
    for (int i = 0; i < my_m; ++i) {
      const double *src = hc_in + static_cast<size_t>(i) * k;
      double *dst = dst_all + static_cast<size_t>(i) * k;
      for (int j = 0; j < k; ++j)
        dst[j] = src[j] * scaling_factor[j];
    }
    hc = dst_all;
    hc_alpha = 1.0;
  }

  local_rm_cm(my_m, k, hc_alpha, hc, st.sinp.data(), 0.0, st.GX.data());

  if (st.do_taylor) {
    if (st.taylor_order > 0) {
      AlignedBuf<double> both(std::max<size_t>(2 * kk, 1), false,
                              cp2k::hpc::MemTag::OtTemp);
      if (!part.mpi.allreduce_land(both.data() ? 1 : 0))
        return 0;
      local_rmT_rm(my_m, k, hc, st.X.data(), both.data());
      local_rmT_rm(my_m, k, hc, st.C0.data(), both.data() + kk);
      part.mpi.allreduce_sum(both.data(), static_cast<int>(2 * kk));
      if (hc_alpha != 1.0) {
        double *bd = both.data();
        for (size_t idx = 0; idx < 2 * kk; ++idx)
          bd[idx] *= hc_alpha;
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
    AlignedBuf<double> both(std::max<size_t>(2 * kk, 1), false,
                            cp2k::hpc::MemTag::OtTemp);
    if (!part.mpi.allreduce_land(both.data() ? 1 : 0))
      return 0;
    local_rmT_rm(my_m, k, hc, st.X.data(), both.data());
    local_rmT_rm(my_m, k, hc, st.C0.data(), both.data() + kk);
    part.mpi.allreduce_sum(both.data(), static_cast<int>(2 * kk));
    if (hc_alpha != 1.0) {
      double *bd = both.data();
      for (size_t idx = 0; idx < 2 * kk; ++idx)
        bd[idx] *= hc_alpha;
    }

    const int kc0 = st.diag_kc0;
    const int kc1 = st.diag_kc1;
    const int kc = kc1 - kc0;
    const bool dist_k = (kc0 != 0 || kc1 != k);
    const int b4_ok =
        st.buf4.ensure(std::max<size_t>(static_cast<size_t>(k) * kc, 1)) ? 1
                                                                         : 0;
    if (!part.mpi.allreduce_land(b4_ok))
      return 0;

    if (!dist_k) {
      kk_gemm('N', 'N', k, 1.0, both.data(), st.R.data(), 0.0, st.buf1.data());
      kk_gemm('T', 'N', k, 1.0, st.R.data(), st.buf1.data(), 0.0,
              st.buf2.data());
      kk_gemm('N', 'N', k, 1.0, both.data() + kk, st.R.data(), 0.0,
              st.buf1.data());
      kk_gemm('T', 'N', k, 1.0, st.R.data(), st.buf1.data(), 0.0,
              st.buf4.data());

      mlir_diag_combine_b(kk, st.buf2.data(), st.sinp_b.data(), st.buf4.data(),
                          st.cosp_b.data(), st.buf3.data());

      kk_gemm('N', 'T', k, 1.0, st.buf3.data(), st.R.data(), 0.0,
              st.buf1.data());
      kk_gemm('N', 'N', k, 1.0, st.R.data(), st.buf1.data(), 0.0,
              st.buf3.data());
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
    int os_alloc_ok = 1;
    if (has_prec) {
      if (!st.PSC0.ensure(std::max<size_t>(nk, 1)))
        os_alloc_ok = 0;
    } else {
      st.PSC0.reset();
    }
    if (!st.OS.ensure(std::max<size_t>(kk, 1)))
      os_alloc_ok = 0;
    if (!part.mpi.allreduce_land(os_alloc_ok))
      return 0;
    if (has_prec) {
      full_buf_c_spin = -1;
      st.precond->apply(k, st.SC0.data(), full_buf.data(), st.ag_counts,
                        st.ag_displs, st.PSC0.data());
    }
    const double *tgt_init = has_prec ? st.PSC0.data() : st.SC0.data();
    local_rmT_rm(my_m, k, st.SC0.data(), tgt_init, st.buf1.data());
    part.mpi.reduce_sum_root0(st.buf1.data(), st.OS.data(),
                              static_cast<int>(kk));
    int info = 0;
    if (part.mpi.myrank == 0) {
      /* Store upper Cholesky factor U (avoiding explicit dpotri_ inversion). */
      const char uploU = 'U';
      dpotrf_(&uploU, &k, st.OS.data(), &k, &info);
    }
    part.mpi.bcast_int(&info, 1);
    if (info != 0)
      return 0;
    part.mpi.bcast_double(st.OS.data(), static_cast<int>(kk));
    st.os_valid = true;
  }
  const double *target = has_prec ? st.PSC0.data() : st.SC0.data();

  local_rmT_rm(my_m, k, target, st.GX.data(), st.buf1.data());
  part.mpi.allreduce_sum(st.buf1.data(), static_cast<int>(kk));
  if (kk_potrs(k, st.OS.data(), st.buf1.data()) != 0)
    return 0;
  local_rm_cm(my_m, k, -1.0, st.SC0.data(), st.buf1.data(), 1.0, st.GX.data());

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

int cp2k_mlir_ot_session::diis_step(int *diis_iter_inout, double ds_min_in,
                                    double *ls_diis, int ld_diis,
                                    double *gnorm_out, double *delta_out,
                                    double *gradient_out, int *is_sd_out,
                                    int *singular_out, int *neg_prec_out) {
  if (diis_m <= 0)
    return 0;
  const int diis_iter = *diis_iter_inout;
  const int diis_bound = std::min(diis_iter + 1, diis_m);
  const int j = diis_iter % diis_m;
  const int my_m = part.my_nrows;

  *is_sd_out = 0;
  *singular_out = 0;
  *neg_prec_out = 0;

  int hist_ok = 1;
  for (int s = 0; s < nspin && hist_ok; ++s) {
    SpinState &st = spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    if (!st.H_X[j].ensure(std::max<size_t>(nk, 1)) ||
        !st.H_E[j].ensure(std::max<size_t>(nk, 1)))
      hist_ok = 0;
  }
  if (!part.mpi.allreduce_land(hist_ok))
    return 0;

  double gnorm_loc = 0.0;
  int64_t k_total = 0;
  for (int s = 0; s < nspin; ++s) {
    SpinState &st = spins[s];
    const size_t nk = static_cast<size_t>(my_m) * st.k;
    k_total += st.k;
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
  if (gnorm < 0.0)
    *neg_prec_out = 1;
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

  /* Solve weighted DIIS via equilibrated Householder nullspace projection on B,
   * automatically falling back to zero-squaring distributed QR-DIIS on H_E when
   * normal-equation conditioning approaches the FP64 resolution floor. */
  std::vector<double> c_diis(static_cast<size_t>(diis_bound), 0.0);
  int status = 0;
  if (part.mpi.myrank == 0) {
    status =
        solve_weighted_nullspace_pulay(diis_bound, ls_diis, ld_diis, c_diis);
  }
  part.mpi.bcast_int(&status, 1);
  if (status == 1) {
    part.mpi.bcast_double(c_diis.data(), diis_bound);
    if (cp2k::hpc::diag_enabled()) {
      cp2k::hpc::runtime_diag().ot_diis_pulay_calls.fetch_add(
          1, std::memory_order_relaxed);
    }
  } else if (status == 2) {
    if (cp2k::hpc::diag_enabled()) {
      cp2k::hpc::runtime_diag().ot_diis_qr_fallbacks.fetch_add(
          1, std::memory_order_relaxed);
    }
    if (solve_distributed_qr_diis(part, spins, diis_bound, j, c_diis)) {
      status = 1;
    } else {
      status = 0;
    }
  }

  bool do_sd = false;
  if (status != 1) {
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
      tr_xnew_gx_loc +=
          mlir_diis_comb_dot(nk, diis_bound, he_ptrs.data(), hx_ptrs.data(),
                             c_diis.data(), st.GX.data(), st.X.data());
    }
    *diis_iter_inout = diis_iter + 1;
    if (safer_diis) {
      double tr_xnew_gx = tr_xnew_gx_loc;
      part.mpi.allreduce_sum(&tr_xnew_gx, 1);
      if (tr_xnew_gx - tr_xold_gx > 0.0)
        do_sd = true;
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
      for (size_t i = 0; i < nk; ++i)
        x[i] = hej[i] + hxj[i];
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
  if (gnorm < 0.0)
    *neg_prec_out = 1;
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
      for (size_t i = 0; i < nk; ++i)
        dx[i] = -gx[i];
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
        if (!tmp_pgx.allocate(std::max<size_t>(nk, 1)))
          return 0;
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
        gnorm_loc +=
            mlir_scale_dot(nk, st.GX.data(), st.GX.data(), -1.0, st.DX.data());
      } else {
        gnorm_loc += local_dot(nk, st.GX.data(), st.GX.data());
      }
    }
  }
  double gnorm = gnorm_loc;
  part.mpi.allreduce_sum(&gnorm, 1);
  if (gnorm < 0.0)
    *neg_prec_out = 1;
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
  if (ispin < 0 || ispin >= nspin)
    return 0;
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

  if (!compute_p_and_funcs(ispin))
    return 0;

  local_rm_cm(my_m, k, 1.0, st.C0.data(), st.cosp.data(), 0.0, st.C.data());
  local_rm_cm(my_m, k, 1.0, st.X.data(), st.sinp.data(), 1.0, st.C.data());
  if (full_buf_c_spin == ispin)
    full_buf_c_spin = -1;
  st.hc_ready = false;
  return 1;
}

int cp2k_mlir_ot_session::compute_dm(int ispin, int uniform_occ, double maxocc,
                                     const double *occ_numbers, int nblk_loc,
                                     const int *row_off, const int *col_off,
                                     const int *row_sz, const int *col_sz,
                                     double *const *blk_ptrs) {
  if (!active || ispin < 0 || ispin >= nspin)
    return 0;
  SpinState &st = spins[ispin];
  const int k = st.k;

  if (full_buf_c_spin != ispin) {
    part.mpi.allgatherv_double(st.C.data(), part.my_nrows * k, full_buf.data(),
                               st.ag_counts.data(), st.ag_displs.data());
    full_buf_c_spin = ispin;
  }
  const double *c_left = full_buf.data();
  const double alpha = uniform_occ ? maxocc : 1.0;

  std::vector<int> order;
  struct RowGroup {
    int start;
    int end;
  };
  std::vector<RowGroup> groups;
  if (nblk_loc > 0) {
    order.resize(static_cast<size_t>(nblk_loc));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      if (row_off[a] != row_off[b])
        return row_off[a] < row_off[b];
      return col_off[a] < col_off[b];
    });
    groups.reserve(static_cast<size_t>(part.n_blk_rows));
    for (int i = 0; i < nblk_loc;) {
      const int ro = row_off[order[i]];
      int j = i + 1;
      while (j < nblk_loc && row_off[order[j]] == ro)
        ++j;
      groups.push_back({i, j});
      i = j;
    }
  }

  const int ng = static_cast<int>(groups.size());
  constexpr int kMaxStripCols = 256;
  int max_rs = 0;
  int max_strip_cs = 0;
  bool need_rstrip = false;
  bool need_pstrip = false;
  for (int g = 0; g < ng; ++g) {
    const int g0 = groups[g].start;
    const int g1 = groups[g].end;
    const int rs = row_sz[order[g0]];
    if (rs > max_rs)
      max_rs = rs;
    int idx = g0;
    while (idx < g1) {
      int end = idx;
      int strip_cs = 0;
      while (end < g1 && (strip_cs == 0 ||
                          strip_cs + col_sz[order[end]] <= kMaxStripCols)) {
        strip_cs += col_sz[order[end]];
        ++end;
      }
      if (end > idx + 1) {
        need_rstrip = true;
        need_pstrip = true;
        if (strip_cs > max_strip_cs)
          max_strip_cs = strip_cs;
      } else if (!uniform_occ) {
        need_rstrip = true;
        if (strip_cs > max_strip_cs)
          max_strip_cs = strip_cs;
      }
      idx = end;
    }
  }

  const int nthr = (ng > 8) ? std::max(cp2k::hpc::omp_max_threads(), 1) : 1;
  const size_t rstrip_stride =
      need_rstrip ? static_cast<size_t>(max_strip_cs) * static_cast<size_t>(k)
                  : 0;
  const size_t pstrip_stride =
      need_pstrip
          ? static_cast<size_t>(max_rs) * static_cast<size_t>(max_strip_cs)
          : 0;
  AlignedBuf<double> rstrip_all(cp2k::hpc::MemTag::OtTemp);
  AlignedBuf<double> pstrip_all(cp2k::hpc::MemTag::OtTemp);
  int alloc_ok = 1;
  if (rstrip_stride > 0 &&
      !rstrip_all.allocate(static_cast<size_t>(nthr) * rstrip_stride))
    alloc_ok = 0;
  if (alloc_ok && pstrip_stride > 0 &&
      !pstrip_all.allocate(static_cast<size_t>(nthr) * pstrip_stride))
    alloc_ok = 0;
  if (!part.mpi.allreduce_land(alloc_ok))
    return 0;
  if (ng == 0)
    return 1;

  const char trT = 'T', trN = 'N';
  const double zero = 0.0;
  OpenBlasSingleThreadGuard blas_guard;

#pragma omp parallel num_threads(nthr) if (nthr > 1)
  {
    const int tid = (nthr > 1) ? cp2k::hpc::omp_thread_num() : 0;
    double *rstrip =
        rstrip_stride > 0
            ? rstrip_all.data() + static_cast<size_t>(tid) * rstrip_stride
            : nullptr;
    double *pstrip =
        pstrip_stride > 0
            ? pstrip_all.data() + static_cast<size_t>(tid) * pstrip_stride
            : nullptr;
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
          const double *src_b = c_left + static_cast<size_t>(col_off[b]) * k;
          for (int r = 0; r < cs; ++r) {
            const double *srow = src_b + static_cast<size_t>(r) * k;
            double *drow = rstrip + static_cast<size_t>(r) * k;
            for (int j = 0; j < k; ++j)
              drow[j] = srow[j] * occ_numbers[j];
          }
          dgemm_(&trT, &trN, &rs, &cs, &k, &alpha, cl_ptr, &k, rstrip, &k,
                 &zero, blk_ptrs[b], &rs);
        } else {
          int coff = 0;
          for (int t = idx; t < end; ++t) {
            const int b = order[t];
            const int cs = col_sz[b];
            const double *src_b = c_left + static_cast<size_t>(col_off[b]) * k;
            if (uniform_occ) {
              std::memcpy(rstrip + static_cast<size_t>(coff) * k, src_b,
                          static_cast<size_t>(cs) * k * sizeof(double));
            } else {
              for (int r = 0; r < cs; ++r) {
                const double *srow = src_b + static_cast<size_t>(r) * k;
                double *drow = rstrip + static_cast<size_t>(coff + r) * k;
                for (int j = 0; j < k; ++j)
                  drow[j] = srow[j] * occ_numbers[j];
              }
            }
            coff += cs;
          }
          dgemm_(&trT, &trN, &rs, &strip_cs, &k, &alpha, cl_ptr, &k, rstrip, &k,
                 &zero, pstrip, &rs);
          coff = 0;
          for (int t = idx; t < end; ++t) {
            const int b = order[t];
            const int cs = col_sz[b];
            std::memcpy(blk_ptrs[b], pstrip + static_cast<size_t>(coff) * rs,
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

int cp2k_mlir_ot_session::sync_nk_to_dbcsr(int ispin, const double *src_loc,
                                           bool use_cached_c, int nblk_loc,
                                           const int *row_off,
                                           const int *col_off,
                                           const int *row_sz, const int *col_sz,
                                           double *const *blk_ptrs) {
  if (ispin < 0 || ispin >= nspin)
    return 0;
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
