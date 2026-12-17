/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  OT Subsystem — BLAS/LAPACK & Pure C++20 Vector Kernel Adapters            */
/*----------------------------------------------------------------------------*/
#ifndef OT_LINALG_KERNELS_HPP
#define OT_LINALG_KERNELS_HPP

#include "../common/cp2k_hpc_runtime.hpp"
#include "../common/cp2k_simd_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" {
/* Fortran-ABI BLAS / LAPACK */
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
void dpotrs_(const char *uplo, const int *n, const int *nrhs, const double *a,
             const int *lda, double *b, const int *ldb, int *info);
void dgesdd_(const char *jobz, const int *m, const int *n, double *a,
             const int *lda, double *s, double *u, const int *ldu, double *vt,
             const int *ldvt, double *work, const int *lwork, int *iwork,
             int *info);
}

namespace cp2k::ot {

/* Halving-tree sum of 8 lanes: ((a0+a4)+(a2+a6))+((a1+a5)+(a3+a7)). */
inline double reduce_acc8(const double acc[8]) noexcept {
  double s4[4];
  for (int k = 0; k < 4; ++k)
    s4[k] = acc[k] + acc[k + 4];
  return (s4[0] + s4[2]) + (s4[1] + s4[3]);
}

inline double local_dot(size_t n, const double *a, const double *b) noexcept {
  double s = 0.0;
#pragma omp parallel for reduction(+ : s) schedule(static) if (n >= 16384)
  for (size_t i = 0; i < n; ++i)
    s += a[i] * b[i];
  return s;
}

/*----------------------------------------------------------------------------*/
/* Portable FP64 streaming kernels (auto-vectorized C++20).                  */
/* Dot partials use 8 FMA lane accumulators + a fixed halving tree, then an   */
/* FMA scalar tail, so results are deterministic for a fixed thread count.    */
/* `y_in`/`y_out` (and `d_in`/`d_out`) may alias exactly (in-place update):   */
/* each 8-lane block is loaded before it is stored.                           */
/*----------------------------------------------------------------------------*/

/* y_out = alpha*y_in; returns sum(g*y_in). */
inline double scale_dot_range(int64_t n, const double *g, const double *y_in,
                              double alpha, double *y_out) noexcept {
  alignas(64) double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const int64_t n8 = n & ~int64_t{7};
  for (int64_t i = 0; i < n8; i += 8) {
    double gv[8], yv[8];
    for (int l = 0; l < 8; ++l) {
      gv[l] = g[i + l];
      yv[l] = y_in[i + l];
    }
    for (int l = 0; l < 8; ++l) {
      acc[l] = std::fma(gv[l], yv[l], acc[l]);
      y_out[i + l] = alpha * yv[l];
    }
  }
  double t = reduce_acc8(acc);
  for (int64_t i = n8; i < n; ++i) {
    const double yv = y_in[i];
    t = std::fma(g[i], yv, t);
    y_out[i] = alpha * yv;
  }
  return t;
}

/* d_out = beta*d_in - g; returns sum(g*d_out). */
inline double cg_update_dot_range(int64_t n, const double *g,
                                  const double *d_in, double beta,
                                  double *d_out) noexcept {
  alignas(64) double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const int64_t n8 = n & ~int64_t{7};
  for (int64_t i = 0; i < n8; i += 8) {
    double gv[8], nd[8];
    for (int l = 0; l < 8; ++l) {
      gv[l] = g[i + l];
      nd[l] = std::fma(beta, d_in[i + l], -gv[l]);
    }
    for (int l = 0; l < 8; ++l) {
      d_out[i + l] = nd[l];
      acc[l] = std::fma(gv[l], nd[l], acc[l]);
    }
  }
  double t = reduce_acc8(acc);
  for (int64_t i = n8; i < n; ++i) {
    const double nd = std::fma(beta, d_in[i], -g[i]);
    d_out[i] = nd;
    t = std::fma(g[i], nd, t);
  }
  return t;
}

inline double ot_scale_dot(size_t n, const double *gx, const double *y_in,
                           double alpha, double *y_out) {
  double total = 0.0;
#pragma omp parallel reduction(+ : total) if (n >= 16384)
  {
    int64_t lo = 0, hi = 0;
    cp2k::hpc::omp_chunk_bounds(static_cast<int64_t>(n), lo, hi);
    if (hi > lo)
      total += scale_dot_range(hi - lo, gx + lo, y_in + lo, alpha, y_out + lo);
  }
  return total;
}

inline double ot_cg_dx_dot(size_t n, const double *gx, double *dx,
                           double beta) {
  double total = 0.0;
#pragma omp parallel reduction(+ : total) if (n >= 16384)
  {
    int64_t lo = 0, hi = 0;
    cp2k::hpc::omp_chunk_bounds(static_cast<int64_t>(n), lo, hi);
    if (hi > lo)
      total += cg_update_dot_range(hi - lo, gx + lo, dx + lo, beta, dx + lo);
  }
  return total;
}

/* y = alpha*y + beta*x (x and y must not overlap). */
inline void ot_axpy(size_t n, double alpha, double *y, double beta,
                    const double *x) {
#pragma omp parallel if (n >= 16384)
  {
    int64_t lo = 0, hi = 0;
    cp2k::hpc::omp_chunk_bounds(static_cast<int64_t>(n), lo, hi);
    const double *__restrict__ xs = x;
    double *__restrict__ ys = y;
    for (int64_t i = lo; i < hi; ++i)
      ys[i] = std::fma(alpha, ys[i], beta * xs[i]);
  }
}

/* out = ox*sinp_b + oc*cosp_b (out must not overlap the inputs). */
inline void ot_diag_combine_b(size_t n, const double *ox, const double *sinp_b,
                              const double *oc, const double *cosp_b,
                              double *out) {
#pragma omp parallel if (n >= 16384)
  {
    int64_t lo = 0, hi = 0;
    cp2k::hpc::omp_chunk_bounds(static_cast<int64_t>(n), lo, hi);
    const double *__restrict__ a = ox;
    const double *__restrict__ b = sinp_b;
    const double *__restrict__ c = oc;
    const double *__restrict__ d = cosp_b;
    double *__restrict__ o = out;
    for (int64_t i = lo; i < hi; ++i)
      o[i] = std::fma(a[i], b[i], c[i] * d[i]);
  }
}

/* x_out = sum_r c[r]*(he[r] + hx[r]); returns sum(x_out*gx). */
inline double ot_diis_comb_dot(size_t n, int m, const double *const *he,
                               const double *const *hx, const double *c,
                               const double *gx, double *x_out) {
  if (n == 0)
    return 0.0;
  if (m < 1) {
    std::memset(x_out, 0, n * sizeof(double));
    return 0.0;
  }
  double total = 0.0;
#pragma omp parallel reduction(+ : total) if (n >= 16384)
  {
    int64_t lo = 0, hi = 0;
    cp2k::hpc::omp_chunk_bounds(static_cast<int64_t>(n), lo, hi);
    const int64_t len = hi - lo;
    if (len > 0) {
      const double *__restrict__ g = gx + lo;
      double *__restrict__ xo = x_out + lo;
      const int64_t n8 = len & ~int64_t{7};
      alignas(64) double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (int64_t i = 0; i < n8; i += 8) {
        alignas(64) double xv[8];
        const double *__restrict__ e0 = he[0] + lo + i;
        const double *__restrict__ x0 = hx[0] + lo + i;
        const double c0 = c[0];
        for (int l = 0; l < 8; ++l)
          xv[l] = c0 * (e0[l] + x0[l]);
        for (int r = 1; r < m; ++r) {
          const double *__restrict__ er = he[r] + lo + i;
          const double *__restrict__ xr = hx[r] + lo + i;
          const double cr = c[r];
          for (int l = 0; l < 8; ++l)
            xv[l] = std::fma(cr, er[l] + xr[l], xv[l]);
        }
        for (int l = 0; l < 8; ++l) {
          xo[i + l] = xv[l];
          acc[l] = std::fma(xv[l], g[i + l], acc[l]);
        }
      }
      double t = reduce_acc8(acc);
      for (int64_t i = n8; i < len; ++i) {
        double xv = c[0] * (he[0][lo + i] + hx[0][lo + i]);
        for (int r = 1; r < m; ++r)
          xv = std::fma(c[r], he[r][lo + i] + hx[r][lo + i], xv);
        xo[i] = xv;
        t = std::fma(xv, g[i], t);
      }
      total += t;
    }
  }
  return total;
}

inline double qs_ot_sinc_scalar(double x) noexcept {
  return (std::abs(x) > 0.5) ? (std::sin(x) / x)
                             : cp2k::math::sinc_taylor_u2(x * x);
}

inline constexpr std::array<double, 10> kOtSincfSeriesCoeffs = []() consteval {
  std::array<double, 10> c{};
  c[0] = -1.0 / 6.0;
  for (int m = 2; m <= 10; ++m)
    c[m - 1] = -c[m - 2] / static_cast<double>((2 * m) * (2 * m + 1));
  return c;
}();

[[gnu::always_inline]] inline double ot_sinc_eval(double u, double u2,
                                                  double sin_u) noexcept {
  const double poly = cp2k::math::sinc_taylor_u2(u2);
  const bool u_gt = (u > 0.5);
  const double den = cp2k::math::select_bits(u_gt, u, 0.5);
  return cp2k::math::select_bits(u_gt, sin_u / den, poly);
}

[[gnu::always_inline]] inline double ot_sincf_small_eval(double x,
                                                         double y) noexcept {
  const bool x_pos = (x > 0.0);
  const double den_x = cp2k::math::select_bits(x_pos, x, 1.0);
  const double r = cp2k::math::select_bits(x_pos, y / den_x, 0.0);
  const double onep_r = 1.0 + r;
  const double den_1pr = cp2k::math::select_bits(onep_r != 0.0, onep_r, 1.0);
  const double inv1pr = 1.0 / den_1pr;
  const double x2 = x * x;

  double rs = 1.0;
  double rk = r;
  double xp = 1.0;
  double sa = 0.0;
  for (int m = 0; m < 10; ++m) {
    sa += kOtSincfSeriesCoeffs[m] * ((rs * xp) * (1.0 + rk));
    if (m < 9) {
      rs += rk;
      rk *= r;
      xp *= x2;
    }
  }
  return sa * inv1pr;
}

/* Vectorizable zero-libm row kernel evaluating cosp_b(i, j) and sinp_b(i, j)
 * matching reference sincf polynomial evaluation (`ot_p2m_b_row`).
 * All branch denominators use select_bits guards so equal eigenvalues, zeros,
 * and SIMD masked/padded lanes never evaluate a zero division. */
inline void ot_p2m_b_row(int64_t n, double si, double sinc_i, double sh_i,
                         double ch_i, const double *__restrict__ sj_arr,
                         const double *__restrict__ sinc_j_arr,
                         const double *__restrict__ sh_j_arr,
                         const double *__restrict__ ch_j_arr,
                         double *__restrict__ cosp_out,
                         double *__restrict__ sinp_out) noexcept {
  for (int64_t j = 0; j < n; ++j) {
    const double sj = sj_arr[j];
    const double sinc_j = sinc_j_arr[j];
    const double sh_j = sh_j_arr[j];
    const double ch_j = ch_j_arr[j];

    const bool i_ge_j = (si >= sj);
    const double x = cp2k::math::select_bits(i_ge_j, si, sj);
    const double y = cp2k::math::select_bits(i_ge_j, sj, si);
    const double sx = cp2k::math::select_bits(i_ge_j, sinc_i, sinc_j);
    const double sy = cp2k::math::select_bits(i_ge_j, sinc_j, sinc_i);

    const double sum_xy = x + y;
    const double dif_xy = x - y;
    const double a_half = sum_xy * 0.5;
    const double b_half = dif_xy * 0.5;
    const double a2 = a_half * a_half;
    const double b2 = b_half * b_half;

    const double sh_ich_j = sh_i * ch_j;
    const double ch_ish_j = ch_i * sh_j;
    const double ch_ich_j = ch_i * ch_j;
    const double sh_ish_j = sh_i * sh_j;
    const double sin_a = sh_ich_j + ch_ish_j;
    const double cos_a = ch_ich_j - sh_ish_j;
    const double sin_b_signed = sh_ich_j - ch_ish_j;
    const double sin_b = cp2k::math::select_bits(i_ge_j, sin_b_signed, -sin_b_signed);

    const double sinc_a = ot_sinc_eval(a_half, a2, sin_a);
    const double sinc_b = ot_sinc_eval(b_half, b2, sin_b);
    cosp_out[j] = -0.5 * (sinc_b * sinc_a);

    const double sinp_small = ot_sincf_small_eval(x, y);
    const double prod_xy = sum_xy * dif_xy;
    const double den_norm =
        cp2k::math::select_bits(prod_xy > 0.025, prod_xy, 0.025);
    const double sinp_norm = (sx - sy) / den_norm;

    const double cos_b = cp2k::math::cos_taylor_u2(b2);
    const double num_c = sinc_b * cos_a - sinc_a * cos_b;
    const double p2xy = 2.0 * (x * y);
    const double den_close = cp2k::math::select_bits(p2xy > 0.25, p2xy, 0.25);
    const double sinp_close = num_c / den_close;

    const double sinp_ge05 =
        cp2k::math::select_bits(dif_xy > 0.1, sinp_norm, sinp_close);
    sinp_out[j] = cp2k::math::select_bits(x >= 0.5, sinp_ge05, sinp_small);
  }
}

/* cos/sin b-matrices for columns [j0, j1). Allocation-free: work must hold
 * >= 4*k doubles (caller-owned, e.g. preallocated session scratch). */
inline void eval_p2m_b_matrices_hpc(int k, int j0, int j1, const double *evals,
                                     double *cosp_b, double *sinp_b,
                                     double *work) noexcept {
  const int nj = j1 - j0;
  if (k <= 0 || nj <= 0)
    return;
  const size_t ku = static_cast<size_t>(k);
  double *s = work;
  double *sinc_s = work + ku;
  double *sh = work + 2 * ku;
  double *ch = work + 3 * ku;
  for (int i = 0; i < k; ++i) {
    const double sv = std::sqrt(std::max(0.0, evals[i]));
    s[i] = sv;
    sinc_s[i] = qs_ot_sinc_scalar(sv);
    sh[i] = std::sin(0.5 * sv);
    ch[i] = std::cos(0.5 * sv);
  }
#pragma omp parallel for schedule(static) if (nj >= 32 && k >= 64)
  for (int j = j0; j < j1; ++j) {
    ot_p2m_b_row(k, s[j], sinc_s[j], sh[j], ch[j], s, sinc_s, sh, ch,
                 cosp_b + static_cast<size_t>(j - j0) * ku,
                 sinp_b + static_cast<size_t>(j - j0) * ku);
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
  if (my_m == 0 || k == 0)
    return;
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
  if (k == 0)
    return;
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
  if (k == 0)
    return 0;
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
        dpotrs_(&uploU, &k, &nc, u_chol, &k, b + static_cast<size_t>(c0) * k,
                &k, &loc_info);
      }
      info |= loc_info;
    }
  }
  return info;
}

/* Joint value + gradient Taylor order bound for cos(sqrt(P)) and
 * sinc(sqrt(P)):
 *   |cos(sqrt(x)) - T_N(x)|      <= x^{N+1} / (2N+2)!
 *   sqrt(x) * |d/dx (cos - T_N)| <= (N+1) * x^{N+1/2} / (2N+2)!
 * Monotonic decrease of omitted terms for both value (ratio x/[(2N+3)(2N+4)])
 * and derivative (ratio x/[(2N+2)(2N+3)]) requires x < (2N+2)*(2N+3).
 * Returns 0 when max_taylor < 0 or x <= 0; returns max_taylor + 1 if degree
 * max_taylor cannot certify eps_taylor (including non-finite x or
 * eps_taylor <= 0 for x > 0). Shared by resident OT (ot_minimizer.cpp) and
 * DBCSR OT (src/qs_ot.F via cp2k_hpc_ot_taylor_order). */
inline int taylor_order_for_bound(double x, double eps_taylor,
                                  int max_taylor) noexcept {
  if (max_taylor < 0)
    return 0;
  if (!std::isfinite(x))
    return max_taylor + 1;
  if (x <= 0.0)
    return 0;
  if (!std::isfinite(eps_taylor) || eps_taylor <= 0.0)
    return max_taylor + 1;
  const double sx = std::sqrt(x);
  double fact = 2.0;  /* (2*0 + 2)! = 2 */
  double x_pow = 1.0; /* x^N */
  for (int n = 0; n <= max_taylor; ++n) {
    const double mono_limit =
        static_cast<double>(2 * n + 2) * static_cast<double>(2 * n + 3);
    const double err_val = (x_pow * x) / fact;
    const double err_grad = (static_cast<double>(n + 1) * x_pow * sx) / fact;
    if (x < mono_limit && std::max(err_val, err_grad) <= eps_taylor)
      return n;
    x_pow *= x;
    fact *= static_cast<double>(2 * n + 3) * static_cast<double>(2 * n + 4);
  }
  return max_taylor + 1;
}

} // namespace cp2k::ot

#endif /* OT_LINALG_KERNELS_HPP */
