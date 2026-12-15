/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — BLAS/LAPACK & External AOT MLIR Vector Kernel Adapters     */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_OT_LINALG_KERNELS_HPP
#define CP2K_OT_LINALG_KERNELS_HPP

#include "../common/cp2k_hpc_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {
/* Fortran-ABI BLAS / LAPACK */
void dgemm_(const char *transa, const char *transb, const int *m, const int *n,
            const int *k, const double *alpha, const double *a, const int *lda,
            const double *b, const int *ldb, const double *beta, double *c,
            const int *ldc);
void dgemv_(const char *trans, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, const double *x, const int *incx,
            const double *beta, double *y, const int *incy);
void dsyrk_(const char *uplo, const char *trans, const int *n, const int *k,
            const double *alpha, const double *a, const int *lda,
            const double *beta, double *c, const int *ldc);
void dtrsm_(const char *side, const char *uplo, const char *transa,
            const char *diag, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, double *b, const int *ldb);
void dtrmm_(const char *side, const char *uplo, const char *transa,
            const char *diag, const int *m, const int *n, const double *alpha,
            const double *a, const int *lda, double *b, const int *ldb);
void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a,
             const int *lda, double *w, double *work, const int *lwork,
             int *iwork, const int *liwork, int *info);
void dpotrf_(const char *uplo, const int *n, double *a, const int *lda,
             int *info);
void dpotri_(const char *uplo, const int *n, double *a, const int *lda,
             int *info);
void dpotrs_(const char *uplo, const int *n, const int *nrhs, const double *a,
             const int *lda, double *b, const int *ldb, int *info);
void dtrtri_(const char *uplo, const char *diag, const int *n, double *a,
             const int *lda, int *info);
void dgesdd_(const char *jobz, const int *m, const int *n, double *a,
             const int *lda, double *s, double *u, const int *ldu, double *vt,
             const int *ldvt, double *work, const int *lwork, int *iwork,
             int *info);
void dgeev_(const char *jobvl, const char *jobvr, const int *n, double *a,
            const int *lda, double *wr, double *wi, double *vl, const int *ldvl,
            double *vr, const int *ldvr, double *work, const int *lwork,
            int *info);

/* External AOT MLIR Region 6 Kernels (ot_kernels_mlir.o) — ABI preserved */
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

namespace cp2k::ot {

inline double reduce_acc64(const double acc[64]) noexcept {
  double s = 0.0;
  for (int i = 0; i < 64; ++i) s += acc[i];
  return s;
}

inline double local_dot(size_t n, const double *a, const double *b) noexcept {
  double s = 0.0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n >= 16384)
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

inline double mlir_scale_dot(size_t n, const double *gx, const double *y_in,
                             double alpha, double *y_out) {
  const size_t n64 = n & ~static_cast<size_t>(63);
  double total = 0.0;
#pragma omp parallel reduction(+ : total) if (n >= 16384)
  {
    alignas(64) double acc[64] = {0.0};
    int64_t t0 = 0, t1 = 0;
    const int64_t ntiles = static_cast<int64_t>(n64 / 64);
    cp2k::hpc::omp_chunk_bounds(ntiles, t0, t1);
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

inline double mlir_cg_dx_dot(size_t n, const double *gx, double *dx,
                             double beta) {
  const size_t n64 = n & ~static_cast<size_t>(63);
  double total = 0.0;
#pragma omp parallel reduction(+ : total) if (n >= 16384)
  {
    alignas(64) double acc[64] = {0.0};
    int64_t t0 = 0, t1 = 0;
    const int64_t ntiles = static_cast<int64_t>(n64 / 64);
    cp2k::hpc::omp_chunk_bounds(ntiles, t0, t1);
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

inline void mlir_axpy(size_t n, double alpha, double *y, double beta,
                      const double *x) {
  const size_t n64 = n & ~static_cast<size_t>(63);
#pragma omp parallel if (n >= 16384)
  {
    int64_t t0 = 0, t1 = 0;
    const int64_t ntiles = static_cast<int64_t>(n64 / 64);
    cp2k::hpc::omp_chunk_bounds(ntiles, t0, t1);
    for (int64_t t = t0; t < t1; ++t) {
      const size_t off = static_cast<size_t>(t) * 64;
      ot_axpy_tile64(x + off, alpha, beta, y + off);
    }
  }
  for (size_t i = n64; i < n; ++i) {
    y[i] = alpha * y[i] + beta * x[i];
  }
}

inline void mlir_diag_combine_b(size_t n, const double *ox,
                                const double *sinp_b, const double *oc,
                                const double *cosp_b, double *out) {
  const size_t n64 = n & ~static_cast<size_t>(63);
#pragma omp parallel if (n >= 16384)
  {
    int64_t t0 = 0, t1 = 0;
    const int64_t ntiles = static_cast<int64_t>(n64 / 64);
    cp2k::hpc::omp_chunk_bounds(ntiles, t0, t1);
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

inline double mlir_diis_comb_dot(size_t n, int m, const double *const *he,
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
      cp2k::hpc::omp_chunk_bounds(ntiles, t0, t1);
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

inline double qs_ot_sinc_scalar(double x) noexcept {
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
  return q1 +
         y * (q2 +
              y * (q3 +
                   y * (q4 +
                        y * (q5 +
                             y * (q6 +
                                  y * (q7 +
                                       y * (q8 + y * (q9 + y * q10))))))));
}

inline void eval_p2m_b_matrices_mlir(int k, int j0, int j1, const double *evals,
                                     double *cosp_b, double *sinp_b) {
  const int nj = j1 - j0;
  if (k <= 0 || nj <= 0) return;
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
      std::memcpy(cb_col + k64, cb_tmp,
                  static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(sb_col + k64, sb_tmp,
                  static_cast<size_t>(rem) * sizeof(double));
    }
  }
}

/* Local dense matmul helpers for row-major [my_m x k] and col-major [k x k] */
inline void local_rmT_rm(int my_m, int k, const double *a_loc,
                         const double *b_loc, double *m_cm) {
  if (my_m == 0) {
    std::memset(m_cm, 0, static_cast<size_t>(k) * k * sizeof(double));
    return;
  }
  const char trN = 'N', trT = 'T';
  const double one = 1.0, zero = 0.0;
  cp2k::hpc::OpenBlasSingleThreadGuard blas_guard;
  const int nth = cp2k::hpc::omp_max_threads();
  if (nth <= 1 || k < 64) {
    dgemm_(&trN, &trT, &k, &k, &my_m, &one, a_loc, &k, b_loc, &k, &zero, m_cm,
           &k);
  } else {
#pragma omp parallel
    {
      int c0 = 0, c1 = 0;
      cp2k::hpc::omp_chunk_bounds(k, c0, c1);
      const int nc = c1 - c0;
      if (nc > 0) {
        dgemm_(&trN, &trT, &k, &nc, &my_m, &one, a_loc, &k, b_loc + c0, &k,
               &zero, m_cm + static_cast<size_t>(c0) * k, &k);
      }
    }
  }
}

inline void local_rm_cm(int my_m, int k, double alpha, const double *a_loc,
                        const double *b_cm, double beta, double *y_loc) {
  if (my_m == 0 || k == 0) return;
  const char trT = 'T', trN = 'N';
  cp2k::hpc::OpenBlasSingleThreadGuard blas_guard;
#pragma omp parallel if (my_m >= 32)
  {
    int r0 = 0, r1 = 0;
    cp2k::hpc::omp_chunk_bounds(my_m, r0, r1);
    const int m = r1 - r0;
    if (m > 0) {
      dgemm_(&trT, &trN, &k, &m, &k, &alpha, b_cm, &k,
             a_loc + static_cast<size_t>(r0) * k, &k, &beta,
             y_loc + static_cast<size_t>(r0) * k, &k);
    }
  }
}

inline void kk_gemm(char ta, char tb, int k, double alpha, const double *a,
                    const double *b, double beta, double *c) {
  if (k == 0) return;
  cp2k::hpc::OpenBlasSingleThreadGuard blas_guard;
  const int nth = cp2k::hpc::omp_max_threads();
  if (nth <= 1 || k < 128) {
    dgemm_(&ta, &tb, &k, &k, &k, &alpha, a, &k, b, &k, &beta, c, &k);
  } else {
#pragma omp parallel
    {
      int c0 = 0, c1 = 0;
      cp2k::hpc::omp_chunk_bounds(k, c0, c1);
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

inline int kk_potrs(int k, const double *u_chol, double *b) {
  if (k == 0) return 0;
  const char uploU = 'U';
  cp2k::hpc::OpenBlasSingleThreadGuard blas_guard;
  const int nth = cp2k::hpc::omp_max_threads();
  int info = 0;
  if (nth <= 1 || k < 128) {
    dpotrs_(&uploU, &k, &k, u_chol, &k, b, &k, &info);
  } else {
#pragma omp parallel reduction(| : info)
    {
      int c0 = 0, c1 = 0;
      cp2k::hpc::omp_chunk_bounds(k, c0, c1);
      const int nc = c1 - c0;
      int loc_info = 0;
      if (nc > 0) {
        dpotrs_(&uploU, &k, &nc, u_chol, &k, b + static_cast<size_t>(c0) * k, &k,
                &loc_info);
      }
      info |= loc_info;
    }
  }
  return info;
}

} // namespace cp2k::ot

#endif /* CP2K_OT_LINALG_KERNELS_HPP */
