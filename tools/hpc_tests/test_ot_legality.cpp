/*----------------------------------------------------------------------------*/
/*  CP2K HPC — SCF / OT / Preconditioner MPI+ASan+UBSan Legality Test        */
/*----------------------------------------------------------------------------*/
#include "cp2k_ot_c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#define OMPI_SKIP_MPICXX 1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>
#include <vector>

extern "C" {
void dgemm_(const char *, const char *, const int *, const int *, const int *,
            const double *, const double *, const int *, const double *,
            const int *, const double *, double *, const int *);
void dsyevd_(const char *, const char *, const int *, double *, const int *,
             double *, double *, const int *, int *, const int *, int *);
void dpotrf_(const char *, const int *, double *, const int *, int *);
void dpotri_(const char *, const int *, double *, const int *, int *);
void dgesv_(const int *, const int *, double *, const int *, int *, double *,
            const int *, int *);
}

namespace {

double ref_sinc(double x) {
  if (std::abs(x) > 0.5)
    return std::sin(x) / x;
  double q = 1.0, sum = 1.0, y = x * x, yp = 1.0;
  for (int i = 1; i <= 9; ++i) {
    q = -q / static_cast<double>((2 * i) * (2 * i + 1));
    yp *= y;
    sum += q * yp;
  }
  return sum;
}

double ref_sincf(double xa, double ya) {
  double x = std::max(xa, ya);
  double y = std::min(xa, ya);
  if (x < 0.5) {
    double ybx = (x > 0.0) ? (y / x) : 0.0;
    double sf = -1.0 / ((1.0 + ybx) * 6.0);
    double rs = 1.0, ybxs = ybx, xs = 1.0, out = 0.0;
    for (int i = 1; i <= 10; ++i) {
      out += sf * rs * xs * (1.0 + ybxs);
      sf = -sf / static_cast<double>((2 * i + 2) * (2 * i + 3));
      rs += ybxs;
      ybxs *= ybx;
      xs *= x * x;
    }
    return out;
  }
  if (x - y > 0.1) {
    return (ref_sinc(x) - ref_sinc(y)) / ((x + y) * (x - y));
  }
  double a = 0.5 * (x + y), b = 0.5 * (x - y);
  return (ref_sinc(b) * std::cos(a) - ref_sinc(a) * std::cos(b)) /
         (2.0 * x * y);
}

/* Simple col-major dense matrix helper */
struct Mat {
  int m = 0, n = 0;
  std::vector<double> d;
  Mat() = default;
  Mat(int r, int c, double v = 0.0)
      : m(r), n(c), d(static_cast<size_t>(r) * c, v) {}
  double &operator()(int i, int j) { return d[i + static_cast<size_t>(j) * m]; }
  double operator()(int i, int j) const {
    return d[i + static_cast<size_t>(j) * m];
  }
};

Mat mm(const Mat &A, const Mat &B, char ta = 'N', char tb = 'N',
       double alpha = 1.0) {
  int m = (ta == 'N') ? A.m : A.n;
  int k = (ta == 'N') ? A.n : A.m;
  int n = (tb == 'N') ? B.n : B.m;
  Mat C(m, n, 0.0);
  double beta = 0.0;
  dgemm_(&ta, &tb, &m, &n, &k, &alpha, A.d.data(), &A.m, B.d.data(), &B.m,
         &beta, C.d.data(), &C.m);
  return C;
}

double mdot(const Mat &A, const Mat &B) {
  double s = 0.0;
  for (size_t i = 0; i < A.d.size(); ++i)
    s += A.d[i] * B.d[i];
  return s;
}

double max_diff(const Mat &A, const Mat &B) {
  double mx = 0.0;
  for (size_t i = 0; i < A.d.size(); ++i) {
    if (!std::isfinite(A.d[i]) || !std::isfinite(B.d[i]))
      return std::numeric_limits<double>::quiet_NaN();
    const double d = std::abs(A.d[i] - B.d[i]);
    mx = std::max(mx, d);
  }
  return mx;
}

inline void accum_err(double &mx, double v) {
  mx = (std::isfinite(mx) && std::isfinite(v))
           ? std::max(mx, v)
           : std::numeric_limits<double>::quiet_NaN();
}

/* Simulated 2D-distributed DBCSR block storage */
struct FakeDbcsr {
  int is_sym = 0;
  std::vector<int> rb, cb, ro, co, rs, cs;
  std::vector<std::vector<double>> blks;
  std::vector<double *> ptrs;
  std::vector<const double *> cptrs;

  void build_from_dense(const Mat &M, const std::vector<int> &rbs,
                        const std::vector<int> &cbs, int sym, int sparse_mod,
                        int rank, int nprocs, bool force_rank0_empty = false) {
    is_sym = sym;
    rb.clear();
    cb.clear();
    ro.clear();
    co.clear();
    rs.clear();
    cs.clear();
    blks.clear();
    ptrs.clear();
    cptrs.clear();
    int nbr = static_cast<int>(rbs.size());
    int nbc = static_cast<int>(cbs.size());
    std::vector<int> roff(nbr, 0), coff(nbc, 0);
    for (int i = 1; i < nbr; ++i)
      roff[i] = roff[i - 1] + rbs[i - 1];
    for (int j = 1; j < nbc; ++j)
      coff[j] = coff[j - 1] + cbs[j - 1];

    for (int i = 0; i < nbr; ++i) {
      for (int j = 0; j < nbc; ++j) {
        if (sym) {
          /* Checkerboard symmetry like real DBCSR: mix upper and lower
           * triangles! */
          if (i != j) {
            bool keep_upper = (((i + j) & 1) == 0);
            if (keep_upper && i > j)
              continue;
            if (!keep_upper && i < j)
              continue;
          }
        }
        if (sparse_mod > 1 && i != j) {
          int ii = sym ? std::min(i, j) : i;
          int jj = sym ? std::max(i, j) : j;
          if ((ii * 7 + jj * 13) % sparse_mod != 0)
            continue;
        }
        /* Deliberately non-row-aligned 2D owner distribution */
        int owner = (i * 3 + j * 5 + 1) % nprocs;
        if (force_rank0_empty && nprocs > 1 && owner == 0)
          owner = 1;
        if (owner != rank)
          continue;
        rb.push_back(i);
        cb.push_back(j);
        ro.push_back(roff[i]);
        co.push_back(coff[j]);
        rs.push_back(rbs[i]);
        cs.push_back(cbs[j]);
        std::vector<double> b(static_cast<size_t>(rbs[i]) * cbs[j]);
        for (int c = 0; c < cbs[j]; ++c)
          for (int r = 0; r < rbs[i]; ++r)
            b[r + c * rbs[i]] = M(roff[i] + r, coff[j] + c);
        blks.push_back(std::move(b));
      }
    }
    ptrs.resize(blks.size());
    cptrs.resize(blks.size());
    for (size_t b = 0; b < blks.size(); ++b) {
      ptrs[b] = blks[b].data();
      cptrs[b] = blks[b].data();
    }
  }

  Mat gather_to_dense(int nrow, int ncol, MPI_Comm comm) const {
    Mat loc(nrow, ncol, 0.0);
    for (size_t b = 0; b < blks.size(); ++b) {
      for (int c = 0; c < cs[b]; ++c)
        for (int r = 0; r < rs[b]; ++r) {
          double v = blks[b][r + c * rs[b]];
          loc(ro[b] + r, co[b] + c) = v;
          if (is_sym && rb[b] != cb[b])
            loc(co[b] + c, ro[b] + r) = v;
        }
    }
    Mat glob(nrow, ncol, 0.0);
    MPI_Allreduce(loc.d.data(), glob.d.data(), nrow * ncol, MPI_DOUBLE, MPI_SUM,
                  comm);
    return glob;
  }
};

/* Make SPD matrix with given sparsity pattern */
Mat make_spd(int N, const std::vector<int> &rbs, int sparse_mod,
             double diag_shift, double seed) {
  Mat A(N, N, 0.0);
  int nbr = static_cast<int>(rbs.size());
  std::vector<int> roff(nbr, 0);
  for (int i = 1; i < nbr; ++i)
    roff[i] = roff[i - 1] + rbs[i - 1];
  for (int ib = 0; ib < nbr; ++ib) {
    for (int jb = ib; jb < nbr; ++jb) {
      if (sparse_mod > 1 && ib != jb && ((ib * 7 + jb * 13) % sparse_mod != 0))
        continue;
      for (int r = 0; r < rbs[ib]; ++r) {
        for (int c = 0; c < rbs[jb]; ++c) {
          int gi = roff[ib] + r, gj = roff[jb] + c;
          double v = 0.03 * std::sin(seed + 0.17 * gi + 0.29 * gj) *
                     std::exp(-0.02 * std::abs(gi - gj));
          A(gi, gj) = v;
          A(gj, gi) = v;
        }
      }
    }
  }
  for (int i = 0; i < N; ++i) {
    double rsum = 0.0;
    for (int j = 0; j < N; ++j)
      if (j != i)
        rsum += std::abs(A(i, j));
    A(i, i) = diag_shift + rsum + 0.2 * std::sin(0.11 * i + seed);
  }
  return A;
}

/* Dense S-orthonormalize C0 via Cholesky */
Mat make_orthonormal_c0(const Mat &S, int N, int k, double seed) {
  Mat C(N, k, 0.0);
  for (int j = 0; j < k; ++j)
    for (int i = 0; i < N; ++i)
      C(i, j) = std::cos(seed + 0.13 * (i + 1) * (j + 1)) +
                0.25 * std::sin(seed + 0.31 * i - 0.19 * j);
  Mat SC = mm(S, C);
  Mat M = mm(C, SC, 'T', 'N');
  /* M^{-1/2} via eigendecomp */
  std::vector<double> w(k);
  int lwork = 1 + 6 * k + 2 * k * k, liwork = 3 + 5 * k, info = 0;
  std::vector<double> work(lwork);
  std::vector<int> iwork(liwork);
  char jobV = 'V', uploU = 'U';
  dsyevd_(&jobV, &uploU, &k, M.d.data(), &k, w.data(), work.data(), &lwork,
          iwork.data(), &liwork, &info);
  Mat Vscaled(k, k, 0.0);
  for (int j = 0; j < k; ++j) {
    double invs = 1.0 / std::sqrt(w[j]);
    for (int i = 0; i < k; ++i)
      Vscaled(i, j) = M(i, j) * invs;
  }
  Mat Minv_half = mm(M, Vscaled, 'N', 'T');
  return mm(C, Minv_half);
}

/* Exact dense CP2K TOD OT reference (1 spin or 2 spins) */
struct DenseOtRef {
  int nspin = 1, N = 0;
  std::vector<int> ks;
  Mat S;
  std::vector<Mat> C0, SC0, PSC0, C, X, SX, HC, GX, DX, GX_old, OS;
  std::vector<Mat> cosp, sinp, cosp_b, sinp_b, R, P;
  std::vector<std::vector<Mat>> H_X, H_E;
  std::vector<Mat> P_op; /* Preconditioner matrix (already full N x N) */
  std::vector<int> pkind;
  std::vector<std::vector<double>> fe, oe;
  std::vector<double> gap;
  std::vector<bool> os_valid;
  int diis_m = 7, diis_iter = 0;
  Mat ls_diis;

  Mat apply_p(int s, const Mat &M) const {
    if (pkind[s] == CP2K_HPC_OT_PRECOND_SINGLE)
      return mm(P_op[s], M);
    if (pkind[s] == CP2K_HPC_OT_PRECOND_ALL) {
      Mat T = mm(P_op[s], M, 'T', 'N');
      for (int j = 0; j < T.n; ++j)
        for (int i = 0; i < T.m; ++i)
          T(i, j) /= std::max(gap[s], fe[s][i] - oe[s][j]);
      return mm(P_op[s], T);
    }
    return M;
  }

  void update_orbitals(int s) {
    SX[s] = mm(S, X[s]);
    P[s] = mm(X[s], SX[s], 'T', 'N');
    int k = ks[s];
    R[s] = P[s];
    std::vector<double> w(k);
    int lwork = 1 + 6 * k + 2 * k * k, liwork = 3 + 5 * k, info = 0;
    std::vector<double> work(lwork);
    std::vector<int> iwork(liwork);
    char jobV = 'V', uploU = 'U';
    dsyevd_(&jobV, &uploU, &k, R[s].d.data(), &k, w.data(), work.data(), &lwork,
            iwork.data(), &liwork, &info);
    for (int i = 0; i < k; ++i)
      w[i] = std::max(0.0, w[i]);
    Mat tmp(k, k, 0.0);
    for (int j = 0; j < k; ++j)
      for (int i = 0; i < k; ++i)
        tmp(i, j) = R[s](i, j) * std::cos(std::sqrt(w[j]));
    cosp[s] = mm(R[s], tmp, 'N', 'T');
    for (int j = 0; j < k; ++j)
      for (int i = 0; i < k; ++i)
        tmp(i, j) = R[s](i, j) * ref_sinc(std::sqrt(w[j]));
    sinp[s] = mm(R[s], tmp, 'N', 'T');
    cosp_b[s] = Mat(k, k, 0.0);
    sinp_b[s] = Mat(k, k, 0.0);
    for (int j = 0; j < k; ++j) {
      for (int i = 0; i < k; ++i) {
        double si = std::sqrt(w[i]), sj = std::sqrt(w[j]);
        cosp_b[s](i, j) =
            -0.5 * ref_sinc(0.5 * (si - sj)) * ref_sinc(0.5 * (si + sj));
        sinp_b[s](i, j) = ref_sincf(si, sj);
      }
    }
    Mat c1 = mm(C0[s], cosp[s]);
    Mat c2 = mm(X[s], sinp[s]);
    C[s] = Mat(N, k, 0.0);
    for (size_t i = 0; i < C[s].d.size(); ++i)
      C[s].d[i] = c1.d[i] + c2.d[i];
  }

  double compute_derivative(int s, const std::vector<double> &sf, bool use_dx) {
    int k = ks[s];
    Mat hcs = HC[s];
    for (int j = 0; j < k; ++j)
      for (int i = 0; i < N; ++i)
        hcs(i, j) *= sf[j];
    GX[s] = mm(hcs, sinp[s]);
    if (mdot(X[s], X[s]) > 0.0) {
      Mat ox = mm(R[s], mm(mm(hcs, X[s], 'T', 'N'), R[s]), 'T', 'N');
      Mat oc = mm(R[s], mm(mm(hcs, C0[s], 'T', 'N'), R[s]), 'T', 'N');
      Mat comb(k, k, 0.0);
      for (size_t i = 0; i < comb.d.size(); ++i)
        comb.d[i] = ox.d[i] * sinp_b[s].d[i] + oc.d[i] * cosp_b[s].d[i];
      Mat B = mm(R[s], mm(comb, R[s], 'N', 'T'));
      Mat Bsym(k, k, 0.0);
      for (int j = 0; j < k; ++j)
        for (int i = 0; i < k; ++i)
          Bsym(i, j) = B(i, j) + B(j, i);
      Mat add = mm(SX[s], Bsym);
      for (size_t i = 0; i < GX[s].d.size(); ++i)
        GX[s].d[i] += add.d[i];
    }

    const Mat *target = &SC0[s];
    if (pkind[s] != CP2K_HPC_OT_PRECOND_NONE)
      target = &PSC0[s];
    if (!os_valid[s]) {
      if (pkind[s] != CP2K_HPC_OT_PRECOND_NONE)
        PSC0[s] = apply_p(s, SC0[s]);
      OS[s] = mm(SC0[s], *target, 'T', 'N');
      int info = 0;
      char u = 'U';
      dpotrf_(&u, &k, OS[s].d.data(), &k, &info);
      dpotri_(&u, &k, OS[s].d.data(), &k, &info);
      for (int j = 0; j < k; ++j)
        for (int i = j + 1; i < k; ++i)
          OS[s](i, j) = OS[s](j, i);
      os_valid[s] = true;
    }
    Mat corr = mm(SC0[s], mm(OS[s], mm(*target, GX[s], 'T', 'N')));
    for (size_t i = 0; i < GX[s].d.size(); ++i)
      GX[s].d[i] -= corr.d[i];
    return use_dx ? mdot(GX[s], DX[s]) : -mdot(GX[s], GX[s]);
  }
};

} // namespace

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, nprocs = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  const int f_comm = static_cast<int>(MPI_Comm_c2f(MPI_COMM_WORLD));
  int failures = 0;

  /* ---------------------------------------------------------------------- */
  /* Test 1: C++20 Zero-libm ot_p2m_b_row across all branches + tail         */
  /* ---------------------------------------------------------------------- */
  {
    const int k = 73; /* non-multiple of 64 to stress tail */
    std::vector<double> evals(k);
    double special[] = {0.0,  1e-12, 1e-8, 0.05, 0.25, 0.49, 0.50, 0.51, 0.55,
                        0.60, 0.99,  1.00, 1.05, 1.2,  2.5,  5.0,  10.0};
    for (int i = 0; i < k; ++i) {
      double s = (i < 17) ? special[i] : (0.03 * i + 0.002 * i * i);
      evals[i] = s * s;
    }
    std::vector<double> cb(k * k), sb(k * k), p2m_work(4 * k);
    if (!cp2k_hpc_ot_eval_p2m_b(k, evals.data(), cb.data(), sb.data(),
                                 p2m_work.data()))
      ++failures;
    double max_cb = 0.0, max_sb = 0.0;
    for (int j = 0; j < k; ++j) {
      for (int i = 0; i < k; ++i) {
        double si = std::sqrt(evals[i]), sj = std::sqrt(evals[j]);
        double rc =
            -0.5 * ref_sinc(0.5 * (si - sj)) * ref_sinc(0.5 * (si + sj));
        double rs = ref_sincf(si, sj);
        if (!std::isfinite(cb[i + j * k]) || !std::isfinite(sb[i + j * k])) {
          accum_err(max_cb, std::numeric_limits<double>::quiet_NaN());
          accum_err(max_sb, std::numeric_limits<double>::quiet_NaN());
          break;
        }
        accum_err(max_cb, std::abs(cb[i + j * k] - rc));
        accum_err(max_sb, std::abs(sb[i + j * k] - rs));
      }
    }
    if (rank == 0) {
      std::printf("[Test 1] C++20 p2m_b (k=%d): max_cb=%.3e max_sb=%.3e %s\n", k,
                  max_cb, max_sb,
                  (std::isfinite(max_cb) && std::isfinite(max_sb) &&
                   max_cb < 1e-13 && max_sb < 1e-13)
                      ? "PASS"
                      : "FAIL");
    }
    if (!std::isfinite(max_cb) || !std::isfinite(max_sb) ||
        !(max_cb < 1e-13) || !(max_sb < 1e-13))
      ++failures;
  }

  /* ---------------------------------------------------------------------- */
  /* Test 2: Full Multi-Step UKS (nspin=2) OT-DIIS (m=1..7) + FULL_ALL +    */
  /*         Sparse/Dense Operators + DM (uniform & non-uniform) + Sync     */
  /* ---------------------------------------------------------------------- */
  for (int mode = 0; mode < 2; ++mode) {
    /* mode 0: dense sym S, dense sym H, FULL_SINGLE precond, RKS (nspin=1)
     * mode 1: sparse BSR sym S, sparse BSR sym H, FULL_ALL precond, UKS
     * (nspin=2, unequal k) */
    const int nspin = (mode == 0) ? 1 : 2;
    const int sparse_mod = (mode == 0) ? 1 : 7;
    std::vector<int> rbs = {13, 17, 7,  23, 11, 19, 9,
                            15, 13, 21, 8,  16, 12, 14};
    int N = 0;
    for (int v : rbs)
      N += v; /* 198 (non-multiple of 64!) */
    std::vector<int> ks =
        (nspin == 1) ? std::vector<int>{67} : std::vector<int>{17, 13};
    std::vector<int> cbs_k0 = {17, 19, 15, 16};
    std::vector<int> cbs_k1 = {5, 8};
    std::vector<std::vector<int>> cbs_list =
        (nspin == 1)
            ? std::vector<std::vector<int>>{cbs_k0}
            : std::vector<std::vector<int>>{std::vector<int>{6, 6, 5}, cbs_k1};

    Mat S = make_spd(N, rbs, sparse_mod, 2.5, 0.3);
    Mat Pinv = make_spd(N, rbs, 1, 1.8, 1.7);
    /* Orthogonal eigenvectors V for FULL_ALL */
    Mat V = make_spd(N, rbs, 1, 2.0, 2.3);
    std::vector<double> fe(N);
    {
      int lwork = 1 + 6 * N + 2 * N * N, liwork = 3 + 5 * N, info = 0;
      std::vector<double> work(lwork);
      std::vector<int> iwork(liwork);
      char jobV = 'V', uploU = 'U';
      dsyevd_(&jobV, &uploU, &N, V.d.data(), &N, fe.data(), work.data(), &lwork,
              iwork.data(), &liwork, &info);
    }

    FakeDbcsr dS;
    dS.build_from_dense(S, rbs, rbs, 1, sparse_mod, rank, nprocs);

    cp2k_hpc_ot_precond_t *pc[2] = {nullptr, nullptr};
    DenseOtRef ref;
    ref.nspin = nspin;
    ref.N = N;
    ref.ks = ks;
    ref.S = S;
    ref.diis_m = 5;
    ref.ls_diis = Mat(ref.diis_m + 1, ref.diis_m + 1, 0.0);
    ref.C0.resize(nspin);
    ref.SC0.resize(nspin);
    ref.PSC0.resize(nspin);
    ref.C.resize(nspin);
    ref.X.resize(nspin);
    ref.SX.resize(nspin);
    ref.HC.resize(nspin);
    ref.GX.resize(nspin);
    ref.DX.resize(nspin);
    ref.GX_old.resize(nspin);
    ref.OS.resize(nspin);
    ref.cosp.resize(nspin);
    ref.sinp.resize(nspin);
    ref.cosp_b.resize(nspin);
    ref.sinp_b.resize(nspin);
    ref.R.resize(nspin);
    ref.P.resize(nspin);
    ref.H_X.resize(nspin);
    ref.H_E.resize(nspin);
    ref.P_op.resize(nspin);
    ref.pkind.resize(nspin);
    ref.fe.resize(nspin);
    ref.oe.resize(nspin);
    ref.gap.resize(nspin);
    ref.os_valid.assign(nspin, false);

    cp2k_hpc_ot_session_t *sess = cp2k_hpc_ot_session_create(
        f_comm, nspin, static_cast<int>(rbs.size()), rbs.data(), N, ks.data(),
        0 /* DIIS */, ref.diis_m, 1 /* safer_diis */, 0.15, 1e-16, 4, 0, 0);
    if (!sess) {
      ++failures;
      continue;
    }
    if (!cp2k_hpc_ot_session_set_s(sess, 1, static_cast<int>(dS.blks.size()),
                                    dS.rb.data(), dS.cb.data(), dS.ro.data(),
                                    dS.co.data(), dS.rs.data(), dS.cs.data(),
                                    dS.cptrs.data())) {
      ++failures;
      continue;
    }

    for (int s = 0; s < nspin; ++s) {
      ref.C0[s] = make_orthonormal_c0(S, N, ks[s], 0.7 + 1.3 * s);
      ref.SC0[s] = mm(S, ref.C0[s]);
      ref.C[s] = ref.C0[s];
      ref.X[s] = Mat(N, ks[s], 0.0);
      ref.SX[s] = Mat(N, ks[s], 0.0);
      ref.cosp[s] = Mat(ks[s], ks[s], 0.0);
      ref.sinp[s] = Mat(ks[s], ks[s], 0.0);
      for (int i = 0; i < ks[s]; ++i) {
        ref.cosp[s](i, i) = 1.0;
        ref.sinp[s](i, i) = 1.0;
      }
      ref.H_X[s].resize(ref.diis_m);
      ref.H_E[s].resize(ref.diis_m);

      FakeDbcsr dC0;
      dC0.build_from_dense(ref.C0[s], rbs, cbs_list[s], 0, 1, rank, nprocs);
      cp2k_hpc_ot_session_init_spin(
          sess, s, static_cast<int>(dC0.blks.size()), dC0.ro.data(),
          dC0.co.data(), dC0.rs.data(), dC0.cs.data(), dC0.cptrs.data());

      if (mode == 0) {
        ref.pkind[s] = CP2K_HPC_OT_PRECOND_SINGLE;
        ref.P_op[s] = Pinv;
        FakeDbcsr dP;
        dP.build_from_dense(Pinv, rbs, rbs, 1, 1, rank, nprocs);
        cp2k_hpc_ot_precond_import(&pc[s], f_comm, CP2K_HPC_OT_PRECOND_SINGLE,
                                    static_cast<int>(rbs.size()), rbs.data(), N,
                                    1, static_cast<int>(dP.blks.size()),
                                    dP.rb.data(), dP.cb.data(), dP.ro.data(),
                                    dP.co.data(), dP.rs.data(), dP.cs.data(),
                                    dP.cptrs.data(), nullptr, 0, nullptr, 0.2);
      } else {
        ref.pkind[s] = CP2K_HPC_OT_PRECOND_ALL;
        ref.P_op[s] = V;
        ref.fe[s] = fe;
        ref.oe[s].assign(fe.begin(), fe.begin() + ks[s]);
        ref.gap[s] = 0.25;
        FakeDbcsr dV;
        dV.build_from_dense(V, rbs, rbs, 0, 1, rank, nprocs);
        cp2k_hpc_ot_precond_import(
            &pc[s], f_comm, CP2K_HPC_OT_PRECOND_ALL,
            static_cast<int>(rbs.size()), rbs.data(), N, 0,
            static_cast<int>(dV.blks.size()), dV.rb.data(), dV.cb.data(),
            dV.ro.data(), dV.co.data(), dV.rs.data(), dV.cs.data(),
            dV.cptrs.data(), fe.data(), ks[s], ref.oe[s].data(), 0.25);
      }
      cp2k_hpc_ot_session_set_precond(sess, s, pc[s]);
    }
    cp2k_hpc_ot_session_set_active(sess, 1);

    int diis_iter = 0;
    const int ld_diis = ref.diis_m + 1;
    std::vector<double> ls_diis(ld_diis * ld_diis, 0.0);
    double max_c_err = 0.0, max_dm_err = 0.0, max_gnorm_err = 0.0;

    /* Run 9 OT-DIIS steps (wrapping circular buffer & exercising m=1..5 + diag
     * & taylor!) */
    for (int step = 0; step < 9; ++step) {
      for (int s = 0; s < nspin; ++s) {
        Mat H = make_spd(N, rbs, sparse_mod, 1.5 + 0.1 * step,
                         0.5 + 0.2 * step + s);
        /* Step 0: test cp2k_hpc_ot_import_hc; steps >= 1: test
         * cp2k_hpc_ot_calc_hc */
        ref.HC[s] = mm(H, ref.C[s]);
        if (step == 0) {
          FakeDbcsr dHC;
          dHC.build_from_dense(ref.HC[s], rbs, cbs_list[s], 0, 1, rank, nprocs);
          cp2k_hpc_ot_import_hc(sess, s, static_cast<int>(dHC.blks.size()),
                                 dHC.ro.data(), dHC.co.data(), dHC.rs.data(),
                                 dHC.cs.data(), dHC.cptrs.data());
        } else {
          FakeDbcsr dH;
          dH.build_from_dense(H, rbs, rbs, 1, sparse_mod, rank, nprocs);
          cp2k_hpc_ot_calc_hc(sess, s, 1, static_cast<int>(dH.blks.size()),
                               dH.rb.data(), dH.cb.data(), dH.ro.data(),
                               dH.co.data(), dH.rs.data(), dH.cs.data(),
                               dH.cptrs.data());
        }
        std::vector<double> sf(ks[s], (nspin == 1) ? 4.0 : 2.0);
        double g_c = 0.0;
        cp2k_hpc_ot_compute_derivative(sess, s, sf.data(), 0, &g_c);
        ref.compute_derivative(s, sf, false);
      }

      /* Engine DIIS step */
      double gnorm = 0.0, delta = 0.0, grad = 0.0;
      int is_sd = 0, sing = 0, negp = 0;
      cp2k_hpc_ot_diis_step(sess, &diis_iter, 0.15, ls_diis.data(), ld_diis,
                             &gnorm, &delta, &grad, &is_sd, &sing, &negp);

      /* Reference DIIS step */
      int db = std::min(ref.diis_iter + 1, ref.diis_m);
      int j = ref.diis_iter % ref.diis_m;
      double ref_gnorm = 0.0;
      for (int s = 0; s < nspin; ++s) {
        ref.H_X[s][j] = ref.X[s];
        Mat pgx = ref.apply_p(s, ref.GX[s]);
        ref_gnorm += mdot(ref.GX[s], pgx);
        for (double &v : pgx.d)
          v *= -0.15;
        ref.H_E[s][j] = pgx;
      }
      accum_err(max_gnorm_err, std::abs(gnorm - ref_gnorm));
      for (int i = 0; i < db; ++i) {
        double v = 0.0;
        for (int s = 0; s < nspin; ++s)
          v += -0.15 * mdot(ref.GX[s], ref.H_E[s][i]);
        ref.ls_diis(i, j) = v;
        ref.ls_diis(j, i) = v;
        ref.ls_diis(i, db) = 1.0;
        ref.ls_diis(db, i) = 1.0;
      }
      ref.ls_diis(db, db) = 0.0;
      int nsys = db + 1, nrhs = 1, info = 0;
      std::vector<double> lss(nsys * nsys), cdiis(nsys, 0.0);
      for (int c = 0; c < nsys; ++c)
        for (int r = 0; r < nsys; ++r)
          lss[r + c * nsys] = ref.ls_diis(r, c);
      cdiis[db] = 1.0;
      std::vector<int> ipiv(nsys);
      dgesv_(&nsys, &nrhs, lss.data(), &nsys, ipiv.data(), cdiis.data(), &nsys,
             &info);
      bool do_sd = (info != 0);
      if (!do_sd) {
        double tr_old = 0.0, tr_new = 0.0;
        for (int s = 0; s < nspin; ++s) {
          std::fill(ref.X[s].d.begin(), ref.X[s].d.end(), 0.0);
          for (int i = 0; i < db; ++i)
            for (size_t idx = 0; idx < ref.X[s].d.size(); ++idx)
              ref.X[s].d[idx] +=
                  cdiis[i] * (ref.H_E[s][i].d[idx] + ref.H_X[s][i].d[idx]);
          tr_old += mdot(ref.H_X[s][j], ref.GX[s]);
          tr_new += mdot(ref.X[s], ref.GX[s]);
        }
        ref.diis_iter++;
        if (tr_new - tr_old > 0.0)
          do_sd = true;
      }
      if (do_sd) {
        for (int s = 0; s < nspin; ++s)
          for (size_t idx = 0; idx < ref.X[s].d.size(); ++idx)
            ref.X[s].d[idx] = ref.H_E[s][j].d[idx] + ref.H_X[s][j].d[idx];
      }

      for (int s = 0; s < nspin; ++s) {
        cp2k_hpc_ot_update_orbitals(sess, s);
        ref.update_orbitals(s);

        /* Test DM computation (uniform on mode 0, non-uniform occ on mode 1) */
        std::vector<double> occ(ks[s]);
        for (int i = 0; i < ks[s]; ++i)
          occ[i] = (mode == 0) ? 2.0 : (1.0 - 0.02 * i);
        Mat Cscaled = ref.C[s];
        for (int c = 0; c < ks[s]; ++c)
          for (int r = 0; r < N; ++r)
            Cscaled(r, c) *= occ[c];
        Mat ref_DM = mm(ref.C[s], Cscaled, 'N', 'T');

        FakeDbcsr dDM;
        dDM.build_from_dense(Mat(N, N, 0.0), rbs, rbs, 1, 1, rank, nprocs);
        cp2k_hpc_ot_compute_dm(sess, s, (mode == 0) ? 1 : 0, 2.0, occ.data(),
                                static_cast<int>(dDM.blks.size()),
                                dDM.ro.data(), dDM.co.data(), dDM.rs.data(),
                                dDM.cs.data(), dDM.ptrs.data());
        Mat got_DM = dDM.gather_to_dense(N, N, MPI_COMM_WORLD);
        accum_err(max_dm_err, max_diff(got_DM, ref_DM));

        /* Sync C back to DBCSR and check exact match */
        FakeDbcsr dC;
        dC.build_from_dense(Mat(N, ks[s], 0.0), rbs, cbs_list[s], 0, 1, rank,
                            nprocs);
        cp2k_hpc_ot_sync_c_to_dbcsr(sess, s, static_cast<int>(dC.blks.size()),
                                     dC.ro.data(), dC.co.data(), dC.rs.data(),
                                     dC.cs.data(), dC.ptrs.data());
        Mat got_C = dC.gather_to_dense(N, ks[s], MPI_COMM_WORLD);
        accum_err(max_c_err, max_diff(got_C, ref.C[s]));
      }
    }

    if (rank == 0) {
      std::printf(
          "[Test 2.%d] OT-DIIS (%s, %s): max_C=%.3e max_DM=%.3e max_gnorm=%.3e "
          "%s\n",
          mode, (nspin == 1 ? "RKS/dense/SINGLE" : "UKS/BSR/ALL"),
          (mode == 0 ? "unif_occ" : "nonunif_occ"), max_c_err, max_dm_err,
          max_gnorm_err,
          (std::isfinite(max_c_err) && std::isfinite(max_dm_err) &&
           std::isfinite(max_gnorm_err) && max_c_err < 1e-10 &&
           max_dm_err < 1e-10 && max_gnorm_err < 1e-10)
              ? "PASS"
              : "FAIL");
    }
    if (!std::isfinite(max_c_err) || !std::isfinite(max_dm_err) ||
        !std::isfinite(max_gnorm_err) || !(max_c_err < 1e-10) ||
        !(max_dm_err < 1e-10) || !(max_gnorm_err < 1e-10))
      ++failures;

    cp2k_hpc_ot_session_destroy(&sess);
    for (int s = 0; s < nspin; ++s)
      cp2k_hpc_ot_precond_destroy(&pc[s]);
  }

  /* ---------------------------------------------------------------------- */
  /* Test 3: OT-CG & OT-SD (with precond use_dx=1) + take_step              */
  /* ---------------------------------------------------------------------- */
  for (int meth = 1; meth <= 2; ++meth) {
    std::vector<int> rbs = {11, 13, 9, 17, 15, 12, 10};
    int N = 87, k = 14;
    std::vector<int> cbs = {7, 7};
    Mat S = make_spd(N, rbs, 1, 2.2, 0.9);
    Mat Pinv = make_spd(N, rbs, 1, 1.9, 2.1);
    Mat C0 = make_orthonormal_c0(S, N, k, 1.1);
    FakeDbcsr dS, dP, dC0;
    dS.build_from_dense(S, rbs, rbs, 1, 1, rank, nprocs);
    dP.build_from_dense(Pinv, rbs, rbs, 1, 1, rank, nprocs);
    dC0.build_from_dense(C0, rbs, cbs, 0, 1, rank, nprocs);

    cp2k_hpc_ot_precond_t *pc = nullptr;
    cp2k_hpc_ot_precond_import(
        &pc, f_comm, CP2K_HPC_OT_PRECOND_SINGLE, static_cast<int>(rbs.size()),
        rbs.data(), N, 1, static_cast<int>(dP.blks.size()), dP.rb.data(),
        dP.cb.data(), dP.ro.data(), dP.co.data(), dP.rs.data(), dP.cs.data(),
        dP.cptrs.data(), nullptr, 0, nullptr, 0.2);
    cp2k_hpc_ot_session_t *sess = cp2k_hpc_ot_session_create(
        f_comm, 1, static_cast<int>(rbs.size()), rbs.data(), N, &k, meth, 0, 0,
        0.15, 1e-16, 4, 0, 0);
    cp2k_hpc_ot_session_set_s(sess, 1, static_cast<int>(dS.blks.size()),
                               dS.rb.data(), dS.cb.data(), dS.ro.data(),
                               dS.co.data(), dS.rs.data(), dS.cs.data(),
                               dS.cptrs.data());
    cp2k_hpc_ot_session_init_spin(sess, 0, static_cast<int>(dC0.blks.size()),
                                   dC0.ro.data(), dC0.co.data(), dC0.rs.data(),
                                   dC0.cs.data(), dC0.cptrs.data());
    cp2k_hpc_ot_session_set_precond(sess, 0, pc);
    cp2k_hpc_ot_session_set_active(sess, 1);

    DenseOtRef ref;
    ref.nspin = 1;
    ref.N = N;
    ref.ks = {k};
    ref.S = S;
    ref.C0 = {C0};
    ref.SC0 = {mm(S, C0)};
    ref.PSC0 = {Mat(N, k)};
    ref.C = {C0};
    ref.X = {Mat(N, k, 0.0)};
    ref.SX = {Mat(N, k, 0.0)};
    ref.HC = {Mat(N, k)};
    ref.GX = {Mat(N, k)};
    ref.DX = {Mat(N, k, 0.0)};
    ref.GX_old = {Mat(N, k, 0.0)};
    ref.OS = {Mat(k, k)};
    ref.cosp = {Mat(k, k, 0.0)};
    ref.sinp = {Mat(k, k, 0.0)};
    for (int i = 0; i < k; ++i) {
      ref.cosp[0](i, i) = 1.0;
      ref.sinp[0](i, i) = 1.0;
    }
    ref.cosp_b = {Mat(k, k)};
    ref.sinp_b = {Mat(k, k)};
    ref.R = {Mat(k, k)};
    ref.P = {Mat(k, k)};
    ref.P_op = {Pinv};
    ref.pkind = {CP2K_HPC_OT_PRECOND_SINGLE};
    ref.os_valid = {false};

    double gnorm = 0.0, gnorm_old = 1.0, delta = 0.0, grad = 0.0;
    double r_gnorm = 0.0, r_gnorm_old = 1.0, r_grad = 0.0;
    double max_err = 0.0;
    for (int step = 0; step < 5; ++step) {
      Mat H = make_spd(N, rbs, 1, 1.4, 0.4 + 0.3 * step);
      FakeDbcsr dH;
      dH.build_from_dense(H, rbs, rbs, 1, 1, rank, nprocs);
      cp2k_hpc_ot_calc_hc(sess, 0, 1, static_cast<int>(dH.blks.size()),
                           dH.rb.data(), dH.cb.data(), dH.ro.data(),
                           dH.co.data(), dH.rs.data(), dH.cs.data(),
                           dH.cptrs.data());
      ref.HC[0] = mm(H, ref.C[0]);
      std::vector<double> sf(k, 4.0);
      double gc = 0.0;
      cp2k_hpc_ot_compute_derivative(sess, 0, sf.data(), 1, &gc);
      grad = gc;
      r_grad = ref.compute_derivative(0, sf, true);

      int negp = 0;
      if (meth == 1) {
        cp2k_hpc_ot_cg_direction(sess, &gnorm, &gnorm_old, &delta, &grad,
                                  &negp);
        double gcross = mdot(ref.GX[0], ref.GX_old[0]);
        ref.GX_old[0] = ref.apply_p(0, ref.GX[0]);
        r_gnorm = mdot(ref.GX[0], ref.GX_old[0]);
        ref.GX[0] = ref.GX_old[0];
        double beta = std::max(0.0, (r_gnorm - gcross) / r_gnorm_old);
        for (size_t i = 0; i < ref.DX[0].d.size(); ++i)
          ref.DX[0].d[i] = beta * ref.DX[0].d[i] - ref.GX[0].d[i];
        if (mdot(ref.GX[0], ref.DX[0]) >= 0.0) {
          beta = 0.0;
          for (size_t i = 0; i < ref.DX[0].d.size(); ++i)
            ref.DX[0].d[i] = -ref.GX[0].d[i];
        }
        r_grad = beta * r_grad - r_gnorm;
        r_gnorm_old = r_gnorm;
      } else {
        cp2k_hpc_ot_sd_direction(sess, 1, &gnorm, &delta, &grad, &negp);
        ref.DX[0] = ref.apply_p(0, ref.GX[0]);
        r_gnorm = mdot(ref.GX[0], ref.DX[0]);
        for (double &v : ref.DX[0].d)
          v = -v;
        r_grad = -r_gnorm;
      }
      accum_err(max_err, std::abs(grad - r_grad));

      cp2k_hpc_ot_take_step(sess, 0.12, 1);
      for (size_t i = 0; i < ref.X[0].d.size(); ++i)
        ref.X[0].d[i] += 0.12 * ref.DX[0].d[i];
      cp2k_hpc_ot_update_orbitals(sess, 0);
      ref.update_orbitals(0);

      FakeDbcsr dC;
      dC.build_from_dense(Mat(N, k, 0.0), rbs, cbs, 0, 1, rank, nprocs);
      cp2k_hpc_ot_sync_c_to_dbcsr(sess, 0, static_cast<int>(dC.blks.size()),
                                   dC.ro.data(), dC.co.data(), dC.rs.data(),
                                   dC.cs.data(), dC.ptrs.data());
      Mat got_C = dC.gather_to_dense(N, k, MPI_COMM_WORLD);
      accum_err(max_err, max_diff(got_C, ref.C[0]));
    }
    if (rank == 0) {
      std::printf("[Test 3.%d] OT-%s (precond use_dx=1): max_err=%.3e %s\n",
                  meth, (meth == 1 ? "CG" : "SD"), max_err,
                  (std::isfinite(max_err) && max_err < 1e-10) ? "PASS" : "FAIL");
    }
    if (!std::isfinite(max_err) || !(max_err < 1e-10))
      ++failures;
    cp2k_hpc_ot_session_destroy(&sess);
    cp2k_hpc_ot_precond_destroy(&pc);
  }

  /* ---------------------------------------------------------------------- */
  /* Test 4: Read-only preconditioner import (ScaLAPACK/DBCSR-built P):     */
  /*         zero-block ranks, atomic handle swap, collective failure paths */
  /* ---------------------------------------------------------------------- */
  {
    std::vector<int> rbs = {15, 13, 19, 11, 17, 14, 16, 12, 18, 10};
    std::vector<int> rbs2 = {29, 30, 31, 25, 30}; /* same N, new blocking */
    const int N = 145;
    Mat A = make_spd(N, rbs, 1, 3.0, 0.5);
    FakeDbcsr dA, dA2;
    /* Force rank 0 to own 0 DBCSR blocks when nprocs > 1 (deadlock check). */
    dA.build_from_dense(A, rbs, rbs, 1, 1, rank, nprocs, true);
    dA2.build_from_dense(A, rbs2, rbs2, 0, 1, rank, nprocs, true);
    std::vector<double> fe(N), oe(9);
    for (int i = 0; i < N; ++i)
      fe[i] = -1.0 + 0.05 * i;
    for (int j = 0; j < 9; ++j)
      oe[j] = fe[j];

    auto import = [&](cp2k_hpc_ot_precond_t **h, int kind, FakeDbcsr &d,
                      std::vector<int> &blk, const double *fev,
                      const double *oev, int nocc) {
      return cp2k_hpc_ot_precond_import(
          h, f_comm, kind, static_cast<int>(blk.size()), blk.data(), N,
          d.is_sym, static_cast<int>(d.blks.size()), d.rb.data(), d.cb.data(),
          d.ro.data(), d.co.data(), d.rs.data(), d.cs.data(), d.cptrs.data(),
          fev, nocc, oev, 0.2);
    };

    cp2k_hpc_ot_precond_t *pc = nullptr;
    const int ok_single =
        import(&pc, CP2K_HPC_OT_PRECOND_SINGLE, dA, rbs, nullptr, nullptr, 0);
    cp2k_hpc_ot_precond_t *const published = pc;
    /* FULL_ALL without eigenvalues: collective failure, handle untouched. */
    const int ok_bad_all =
        import(&pc, CP2K_HPC_OT_PRECOND_ALL, dA, rbs, nullptr, nullptr, 0);
    const bool kept1 = (pc == published);
    /* Unsupported kind: collective failure, handle untouched. */
    const int ok_bad_kind =
        import(&pc, CP2K_HPC_OT_PRECOND_NONE, dA, rbs, nullptr, nullptr, 0);
    const bool kept2 = (pc == published);
    /* Re-import FULL_ALL on a new blocking: staged, then swapped in. */
    const int ok_all = import(&pc, CP2K_HPC_OT_PRECOND_ALL, dA2, rbs2,
                              fe.data(), oe.data(), 9);
    const bool swapped = (pc != nullptr);
    cp2k_hpc_ot_precond_destroy(&pc);
    const bool destroyed = (pc == nullptr);

    /* Allocation-free P2M ABI reports invalid arguments explicitly. */
    std::vector<double> cb(4), sb(4), work(8);
    const double ev2[2] = {0.1, 0.2};
    const int p2m_ok =
        cp2k_hpc_ot_eval_p2m_b(2, ev2, cb.data(), sb.data(), work.data());
    const int p2m_bad =
        cp2k_hpc_ot_eval_p2m_b(2, ev2, cb.data(), sb.data(), nullptr);

    /* Ineligible session (k > 2048) is rejected identically on all ranks. */
    std::vector<int> kbig = {4096};
    cp2k_hpc_ot_session_t *bad_sess = cp2k_hpc_ot_session_create(
        f_comm, 1, static_cast<int>(rbs.size()), rbs.data(), N, kbig.data(), 0,
        5, 1, 0.15, 1e-16, 4, 0, 0);
    const bool rejected = (bad_sess == nullptr);
    if (bad_sess)
      cp2k_hpc_ot_session_destroy(&bad_sess);

    const bool pass = ok_single == 1 && published != nullptr &&
                      ok_bad_all == 0 && kept1 && ok_bad_kind == 0 && kept2 &&
                      ok_all == 1 && swapped && destroyed && p2m_ok == 1 &&
                      p2m_bad == 0 && rejected;
    if (rank == 0) {
      std::printf("[Test 4] Precond import (ranks=%d, r0_empty): single=%d "
                  "bad_all=%d bad_kind=%d all=%d kept=%d/%d p2m=%d/%d "
                  "reject=%d %s\n",
                  nprocs, ok_single, ok_bad_all, ok_bad_kind, ok_all,
                  kept1 ? 1 : 0, kept2 ? 1 : 0, p2m_ok, p2m_bad,
                  rejected ? 1 : 0, pass ? "PASS" : "FAIL");
    }
    if (!pass)
      ++failures;
  }

  /* ---------------------------------------------------------------------- */
  /* Test 5: Shared cp2k_hpc_ot_taylor_order ABI & spiked-P vs tiny-P parity*/
  /* ---------------------------------------------------------------------- */
  {
    int ord = -1;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const bool abi_ok =
        cp2k_hpc_ot_taylor_order(0.0, 1e-16, 4, &ord) == 1 && ord == 0 &&
        cp2k_hpc_ot_taylor_order(1.0e-3, 1e-16, 4, &ord) == 1 && ord == 4 &&
        cp2k_hpc_ot_taylor_order(5.3597e-3, 1e-16, 4, &ord) == 1 && ord == 4 &&
        cp2k_hpc_ot_taylor_order(1.1968e-2, 1e-16, 4, &ord) == 0 && ord == 5 &&
        cp2k_hpc_ot_taylor_order(1.0e-6, 1e-16, -1, &ord) == 0 && ord == 0 &&
        cp2k_hpc_ot_taylor_order(1.0e-6, 0.0, 4, &ord) == 0 && ord == 5 &&
        cp2k_hpc_ot_taylor_order(nan, 1e-16, 4, &ord) == 0 && ord == 5 &&
        cp2k_hpc_ot_taylor_order(inf, 1e-16, 4, &ord) == 0 && ord == 5;

    std::vector<int> rbs = {9, 11, 13, 15};
    int N = 48, k = 12;
    std::vector<int> cbs = {6, 6};
    Mat S = make_spd(N, rbs, 1, 2.0, 0.4);
    Mat Pinv = make_spd(N, rbs, 1, 1.8, 1.7);
    Mat C0 = make_orthonormal_c0(S, N, k, 2.3);
    FakeDbcsr dS, dP, dC0;
    dS.build_from_dense(S, rbs, rbs, 1, 1, rank, nprocs);
    dP.build_from_dense(Pinv, rbs, rbs, 1, 1, rank, nprocs);
    dC0.build_from_dense(C0, rbs, cbs, 0, 1, rank, nprocs);

    cp2k_hpc_ot_precond_t *pc = nullptr;
    cp2k_hpc_ot_precond_import(
        &pc, f_comm, CP2K_HPC_OT_PRECOND_SINGLE, static_cast<int>(rbs.size()),
        rbs.data(), N, 1, static_cast<int>(dP.blks.size()), dP.rb.data(),
        dP.cb.data(), dP.ro.data(), dP.co.data(), dP.rs.data(), dP.cs.data(),
        dP.cptrs.data(), nullptr, 0, nullptr, 0.2);
    cp2k_hpc_ot_session_t *sess = cp2k_hpc_ot_session_create(
        f_comm, 1, static_cast<int>(rbs.size()), rbs.data(), N, &k, 2, 0, 0,
        0.15, 1e-16, 4, 0, 0);
    cp2k_hpc_ot_session_set_s(sess, 1, static_cast<int>(dS.blks.size()),
                               dS.rb.data(), dS.cb.data(), dS.ro.data(),
                               dS.co.data(), dS.rs.data(), dS.cs.data(),
                               dS.cptrs.data());
    cp2k_hpc_ot_session_init_spin(sess, 0, static_cast<int>(dC0.blks.size()),
                                   dC0.ro.data(), dC0.co.data(), dC0.rs.data(),
                                   dC0.cs.data(), dC0.cptrs.data());
    cp2k_hpc_ot_session_set_precond(sess, 0, pc);
    cp2k_hpc_ot_session_set_active(sess, 1);

    DenseOtRef ref;
    ref.nspin = 1;
    ref.N = N;
    ref.ks = {k};
    ref.S = S;
    ref.C0 = {C0};
    ref.SC0 = {mm(S, C0)};
    ref.PSC0 = {Mat(N, k)};
    ref.C = {C0};
    ref.X = {Mat(N, k, 0.0)};
    ref.SX = {Mat(N, k, 0.0)};
    ref.HC = {Mat(N, k)};
    ref.GX = {Mat(N, k)};
    ref.DX = {Mat(N, k, 0.0)};
    ref.GX_old = {Mat(N, k, 0.0)};
    ref.OS = {Mat(k, k)};
    ref.cosp = {Mat(k, k, 0.0)};
    ref.sinp = {Mat(k, k, 0.0)};
    for (int i = 0; i < k; ++i) {
      ref.cosp[0](i, i) = 1.0;
      ref.sinp[0](i, i) = 1.0;
    }
    ref.cosp_b = {Mat(k, k)};
    ref.sinp_b = {Mat(k, k)};
    ref.R = {Mat(k, k)};
    ref.P = {Mat(k, k)};
    ref.P_op = {Pinv};
    ref.pkind = {CP2K_HPC_OT_PRECOND_SINGLE};
    ref.os_valid = {false};

    /* Construct spiked small P (~1.2e-2 along last orbital, ~1e-5 elsewhere) */
    Mat H = make_spd(N, rbs, 1, 1.3, 0.7);
    FakeDbcsr dH;
    dH.build_from_dense(H, rbs, rbs, 1, 1, rank, nprocs);
    cp2k_hpc_ot_calc_hc(sess, 0, 1, static_cast<int>(dH.blks.size()),
                         dH.rb.data(), dH.cb.data(), dH.ro.data(), dH.co.data(),
                         dH.rs.data(), dH.cs.data(), dH.cptrs.data());
    ref.HC[0] = mm(H, ref.C[0]);
    std::vector<double> sf(k, 1.0e-3);
    sf[k - 1] = 2.0;
    double gnorm = 0.0, delta = 0.0, grad = 0.0, gc = 0.0;
    int negp = 0;
    cp2k_hpc_ot_compute_derivative(sess, 0, sf.data(), 1, &gc);
    ref.compute_derivative(0, sf, true);
    cp2k_hpc_ot_sd_direction(sess, 1, &gnorm, &delta, &grad, &negp);
    ref.DX[0] = ref.apply_p(0, ref.GX[0]);
    for (double &v : ref.DX[0].d)
      v = -v;

    const double sd_s_sd = mdot(ref.DX[0], mm(S, ref.DX[0]));
    const double ds_vals[2] = {
        std::sqrt(1.2e-2 / sd_s_sd), /* spiked step -> exact diag */
        std::sqrt(2.5e-3 / sd_s_sd), /* smaller step -> retained N=4 Taylor */
    };
    double max_c_err = 0.0, max_g_err = 0.0;
    for (int sub = 0; sub < 2; ++sub) {
      const double ds = (sub == 0) ? ds_vals[0] : (ds_vals[1] - ds_vals[0]);
      cp2k_hpc_ot_take_step(sess, ds, 1);
      for (size_t i = 0; i < ref.X[0].d.size(); ++i)
        ref.X[0].d[i] += ds * ref.DX[0].d[i];
      cp2k_hpc_ot_update_orbitals(sess, 0);
      ref.update_orbitals(0);

      FakeDbcsr dC;
      dC.build_from_dense(Mat(N, k, 0.0), rbs, cbs, 0, 1, rank, nprocs);
      cp2k_hpc_ot_sync_c_to_dbcsr(sess, 0, static_cast<int>(dC.blks.size()),
                                   dC.ro.data(), dC.co.data(), dC.rs.data(),
                                   dC.cs.data(), dC.ptrs.data());
      Mat got_C = dC.gather_to_dense(N, k, MPI_COMM_WORLD);
      accum_err(max_c_err, max_diff(got_C, ref.C[0]));

      cp2k_hpc_ot_calc_hc(sess, 0, 1, static_cast<int>(dH.blks.size()),
                           dH.rb.data(), dH.cb.data(), dH.ro.data(),
                           dH.co.data(), dH.rs.data(), dH.cs.data(),
                           dH.cptrs.data());
      ref.HC[0] = mm(H, ref.C[0]);
      double gc_step = 0.0;
      cp2k_hpc_ot_compute_derivative(sess, 0, sf.data(), 1, &gc_step);
      const double rc_step = ref.compute_derivative(0, sf, true);
      accum_err(max_g_err, std::abs(gc_step - rc_step));
    }
    const bool pass = abi_ok && std::isfinite(max_c_err) &&
                      std::isfinite(max_g_err) && max_c_err < 1e-13 &&
                      max_g_err < 1e-13;
    if (rank == 0) {
      std::printf("[Test 5] Taylor ABI & spiked/retained P parity: abi=%d "
                  "max_C=%.3e max_grad=%.3e %s\n",
                  abi_ok ? 1 : 0, max_c_err, max_g_err, pass ? "PASS" : "FAIL");
    }
    if (!pass)
      ++failures;
    cp2k_hpc_ot_session_destroy(&sess);
    cp2k_hpc_ot_precond_destroy(&pc);
  }

  int tot_fail = 0;
  MPI_Allreduce(&failures, &tot_fail, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Finalize();
  return tot_fail == 0 ? 0 : 1;
}
