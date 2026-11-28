/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/* Reference-source notices: ../THIRD_PARTY.md. */

#include "internal.h"

#include <stdlib.h>
#include <string.h>

/* Fortran BLAS / LAPACK declarations with trailing character length arguments
 */
extern void dgemm_(const char *transa, const char *transb,
                   const tric_blas_int *m, const tric_blas_int *n,
                   const tric_blas_int *k, const double *alpha, const double *a,
                   const tric_blas_int *lda, const double *b,
                   const tric_blas_int *ldb, const double *beta, double *c,
                   const tric_blas_int *ldc, size_t transa_len,
                   size_t transb_len);

extern void dsyevd_(const char *jobz, const char *uplo, const tric_blas_int *n,
                    double *a, const tric_blas_int *lda, double *w,
                    double *work, const tric_blas_int *lwork,
                    tric_blas_int *iwork, const tric_blas_int *liwork,
                    tric_blas_int *info, size_t jobz_len, size_t uplo_len);

extern void dsyev_(const char *jobz, const char *uplo, const tric_blas_int *n,
                   double *a, const tric_blas_int *lda, double *w, double *work,
                   const tric_blas_int *lwork, tric_blas_int *info,
                   size_t jobz_len, size_t uplo_len);

extern void dgesvd_(const char *jobu, const char *jobvt, const tric_blas_int *m,
                    const tric_blas_int *n, double *a, const tric_blas_int *lda,
                    double *s, double *u, const tric_blas_int *ldu, double *vt,
                    const tric_blas_int *ldvt, double *work,
                    const tric_blas_int *lwork, tric_blas_int *info,
                    size_t jobu_len, size_t jobvt_len);

extern void dposv_(const char *uplo, const tric_blas_int *n,
                   const tric_blas_int *nrhs, double *a,
                   const tric_blas_int *lda, double *b,
                   const tric_blas_int *ldb, tric_blas_int *info,
                   size_t uplo_len);

double tric_dot(int n, const double *a, const double *b) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) {
    s += a[i] * b[i];
  }
  return s;
}

double tric_norm2(int n, const double *a) { return sqrt(tric_dot(n, a, a)); }

void tric_vec3_cross(const double a[3], const double b[3], double out[3]) {
  double x = a[1] * b[2] - a[2] * b[1];
  double y = a[2] * b[0] - a[0] * b[2];
  double z = a[0] * b[1] - a[1] * b[0];
  out[0] = x;
  out[1] = y;
  out[2] = z;
}

double tric_vec3_dot(const double a[3], const double b[3]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double tric_vec3_norm(const double a[3]) {
  return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

/* Returns 3x3 matrix out[i*3 + j] (row-major, matching numpy (3,3) layout for
 * vector calculus) */
void tric_d_unit_vector(const double a[3], double out[9]) {
  double n = tric_vec3_norm(a);
  double inv_n = 1.0 / n;
  double inv_n3 = inv_n * inv_n * inv_n;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[i * 3 + j] = ((i == j) ? inv_n : 0.0) - a[i] * a[j] * inv_n3;
    }
  }
}

/* da, db, out are 3x3 row-major: row i is derivative w.r.t. component i */
void tric_d_cross_ab(const double a[3], const double b[3], const double da[9],
                     const double db[9], double out[9]) {
  for (int i = 0; i < 3; ++i) {
    double c1[3], c2[3];
    tric_vec3_cross(a, &db[i * 3], c1);
    tric_vec3_cross(&da[i * 3], b, c2);
    out[i * 3 + 0] = c1[0] + c2[0];
    out[i * 3 + 1] = c1[1] + c2[1];
    out[i * 3 + 2] = c1[2] + c2[2];
  }
}

/* Column-major 3x3 matrix M: element (r, c) is m[r + 3*c] */
double tric_mat3_det(const double m[9]) {
  return m[0] * (m[4] * m[8] - m[7] * m[5]) -
         m[3] * (m[1] * m[8] - m[7] * m[2]) +
         m[6] * (m[1] * m[5] - m[4] * m[2]);
}

int tric_mat3_inv(const double m[9], double inv[9]) {
  double det = tric_mat3_det(m);
  if (!isfinite(det) || fabs(det) < TRIC_GEOM_EPS) {
    return TRIC_ERR_NUMERICAL;
  }
  double id = 1.0 / det;
  double r[9];
  r[0] = (m[4] * m[8] - m[7] * m[5]) * id;
  r[1] = -(m[1] * m[8] - m[7] * m[2]) * id;
  r[2] = (m[1] * m[5] - m[4] * m[2]) * id;
  r[3] = -(m[3] * m[8] - m[6] * m[5]) * id;
  r[4] = (m[0] * m[8] - m[6] * m[2]) * id;
  r[5] = -(m[0] * m[5] - m[3] * m[2]) * id;
  r[6] = (m[3] * m[7] - m[6] * m[4]) * id;
  r[7] = -(m[0] * m[7] - m[6] * m[1]) * id;
  r[8] = (m[0] * m[4] - m[3] * m[1]) * id;
  memcpy(inv, r, sizeof(r));
  return TRIC_OK;
}

void tric_mat3_mul(const double a[9], const double b[9], double out[9]) {
  double r[9];
  for (int col = 0; col < 3; ++col) {
    for (int row = 0; row < 3; ++row) {
      r[row + 3 * col] = a[row + 0] * b[0 + 3 * col] +
                         a[row + 3] * b[1 + 3 * col] +
                         a[row + 6] * b[2 + 3 * col];
    }
  }
  memcpy(out, r, sizeof(r));
}

void tric_mat3_mul_vec(const double m[9], const double v[3], double out[3]) {
  double r0 = m[0] * v[0] + m[3] * v[1] + m[6] * v[2];
  double r1 = m[1] * v[0] + m[4] * v[1] + m[7] * v[2];
  double r2 = m[2] * v[0] + m[5] * v[1] + m[8] * v[2];
  out[0] = r0;
  out[1] = r1;
  out[2] = r2;
}

void tric_mat3_t_mul_vec(const double m[9], const double v[3], double out[3]) {
  double r0 = m[0] * v[0] + m[1] * v[1] + m[2] * v[2];
  double r1 = m[3] * v[0] + m[4] * v[1] + m[5] * v[2];
  double r2 = m[6] * v[0] + m[7] * v[1] + m[8] * v[2];
  out[0] = r0;
  out[1] = r1;
  out[2] = r2;
}

void tric_mat3_transpose(const double m[9], double out[9]) {
  double r[9];
  for (int col = 0; col < 3; ++col) {
    for (int row = 0; row < 3; ++row) {
      r[row + 3 * col] = m[col + 3 * row];
    }
  }
  memcpy(out, r, sizeof(r));
}

/* Exact 3x3 symmetric Jacobi eigensolver (col-major, ascending eigenvalues) */
static void eigh3_asc(const double a_in[9], double evals[3], double evecs[9]) {
  double a[9];
  for (int col = 0; col < 3; ++col) {
    for (int row = 0; row < 3; ++row) {
      a[row + 3 * col] = 0.5 * (a_in[row + 3 * col] + a_in[col + 3 * row]);
    }
  }
  memset(evecs, 0, 9 * sizeof(double));
  evecs[0] = evecs[4] = evecs[8] = 1.0;

  for (int iter = 0; iter < 64; ++iter) {
    int p = 0, q = 1;
    double max_off = fabs(a[1]);
    if (fabs(a[2]) > max_off) {
      p = 0;
      q = 2;
      max_off = fabs(a[2]);
    }
    if (fabs(a[5]) > max_off) {
      p = 1;
      q = 2;
      max_off = fabs(a[5]);
    }
    if (max_off < 1.0e-15) {
      break;
    }
    double app = a[p + 3 * p];
    double aqq = a[q + 3 * q];
    double apq = a[p + 3 * q];
    double tau = (aqq - app) / (2.0 * apq);
    double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
    double c = 1.0 / sqrt(1.0 + t * t);
    double s = t * c;

    a[p + 3 * p] = app - t * apq;
    a[q + 3 * q] = aqq + t * apq;
    a[p + 3 * q] = 0.0;
    a[q + 3 * p] = 0.0;
    for (int r = 0; r < 3; ++r) {
      if (r == p || r == q)
        continue;
      double arp = a[r + 3 * p];
      double arq = a[r + 3 * q];
      a[r + 3 * p] = a[p + 3 * r] = c * arp - s * arq;
      a[r + 3 * q] = a[q + 3 * r] = s * arp + c * arq;
    }
    for (int r = 0; r < 3; ++r) {
      double vrp = evecs[r + 3 * p];
      double vrq = evecs[r + 3 * q];
      evecs[r + 3 * p] = c * vrp - s * vrq;
      evecs[r + 3 * q] = s * vrp + c * vrq;
    }
  }
  evals[0] = a[0];
  evals[1] = a[4];
  evals[2] = a[8];

  /* Sort ascending */
  for (int i = 0; i < 2; ++i) {
    int m = i;
    for (int j = i + 1; j < 3; ++j) {
      if (evals[j] < evals[m])
        m = j;
    }
    if (m != i) {
      double tmp = evals[i];
      evals[i] = evals[m];
      evals[m] = tmp;
      for (int r = 0; r < 3; ++r) {
        double vt = evecs[r + 3 * i];
        evecs[r + 3 * i] = evecs[r + 3 * m];
        evecs[r + 3 * m] = vt;
      }
    }
  }
}

int tric_mat3_sym_expm(const double sym[9], double out[9]) {
  double evals[3], v[9];
  eigh3_asc(sym, evals, v);
  double ex[3] = {exp(evals[0]), exp(evals[1]), exp(evals[2])};
  if (!isfinite(ex[0]) || !isfinite(ex[1]) || !isfinite(ex[2])) {
    return TRIC_ERR_NUMERICAL;
  }
  for (int col = 0; col < 3; ++col) {
    for (int row = 0; row < 3; ++row) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) {
        s += v[row + 3 * k] * ex[k] * v[col + 3 * k];
      }
      out[row + 3 * col] = s;
    }
  }
  return TRIC_OK;
}

int tric_mat3_polar_log(const double f[9], double sym_log[9]) {
  double ft[9], ftf[9];
  tric_mat3_transpose(f, ft);
  tric_mat3_mul(ft, f, ftf);
  double evals[3], v[9];
  eigh3_asc(ftf, evals, v);
  if (evals[0] <= 0.0 || !isfinite(evals[0]) || !isfinite(evals[2])) {
    return TRIC_ERR_NUMERICAL;
  }
  double hl[3] = {0.5 * log(evals[0]), 0.5 * log(evals[1]),
                  0.5 * log(evals[2])};
  for (int col = 0; col < 3; ++col) {
    for (int row = 0; row < 3; ++row) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) {
        s += v[row + 3 * k] * hl[k] * v[col + 3 * k];
      }
      sym_log[row + 3 * col] = s;
    }
  }
  return TRIC_OK;
}

void tric_eigh4_desc(const double a_in[16], double evals[4], double evecs[16]) {
  double a[16];
  for (int col = 0; col < 4; ++col) {
    for (int row = 0; row < 4; ++row) {
      a[row + 4 * col] = 0.5 * (a_in[row + 4 * col] + a_in[col + 4 * row]);
    }
  }
  memset(evecs, 0, 16 * sizeof(double));
  evecs[0] = evecs[5] = evecs[10] = evecs[15] = 1.0;

  for (int iter = 0; iter < 100; ++iter) {
    int p = 0, q = 1;
    double max_off = 0.0;
    for (int j = 0; j < 4; ++j) {
      for (int i = 0; i < j; ++i) {
        double val = fabs(a[i + 4 * j]);
        if (val > max_off) {
          max_off = val;
          p = i;
          q = j;
        }
      }
    }
    if (max_off < 1.0e-15) {
      break;
    }
    double app = a[p + 4 * p];
    double aqq = a[q + 4 * q];
    double apq = a[p + 4 * q];
    double tau = (aqq - app) / (2.0 * apq);
    double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
    double c = 1.0 / sqrt(1.0 + t * t);
    double s = t * c;

    a[p + 4 * p] = app - t * apq;
    a[q + 4 * q] = aqq + t * apq;
    a[p + 4 * q] = 0.0;
    a[q + 4 * p] = 0.0;
    for (int r = 0; r < 4; ++r) {
      if (r == p || r == q)
        continue;
      double arp = a[r + 4 * p];
      double arq = a[r + 4 * q];
      a[r + 4 * p] = a[p + 4 * r] = c * arp - s * arq;
      a[r + 4 * q] = a[q + 4 * r] = s * arp + c * arq;
    }
    for (int r = 0; r < 4; ++r) {
      double vrp = evecs[r + 4 * p];
      double vrq = evecs[r + 4 * q];
      evecs[r + 4 * p] = c * vrp - s * vrq;
      evecs[r + 4 * q] = s * vrp + c * vrq;
    }
  }
  for (int i = 0; i < 4; ++i) {
    evals[i] = a[i + 4 * i];
  }
  /* Sort descending */
  for (int i = 0; i < 3; ++i) {
    int m = i;
    for (int j = i + 1; j < 4; ++j) {
      if (evals[j] > evals[m])
        m = j;
    }
    if (m != i) {
      double tmp = evals[i];
      evals[i] = evals[m];
      evals[m] = tmp;
      for (int r = 0; r < 4; ++r) {
        double vt = evecs[r + 4 * i];
        evecs[r + 4 * i] = evecs[r + 4 * m];
        evecs[r + 4 * m] = vt;
      }
    }
  }
}

void tric_dgemm_nn(int m, int n, int k, double alpha, const double *a, int lda,
                   const double *b, int ldb, double beta, double *c, int ldc) {
  if (m <= 0 || n <= 0)
    return;
  if (k <= 0) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < m; ++i) {
        c[i + (size_t)j * ldc] =
            (beta == 0.0) ? 0.0 : beta * c[i + (size_t)j * ldc];
      }
    }
    return;
  }
  tric_blas_int bm = (tric_blas_int)m;
  tric_blas_int bn = (tric_blas_int)n;
  tric_blas_int bk = (tric_blas_int)k;
  tric_blas_int blda = (tric_blas_int)lda;
  tric_blas_int bldb = (tric_blas_int)ldb;
  tric_blas_int bldc = (tric_blas_int)ldc;
  const char nt = 'N';
  dgemm_(&nt, &nt, &bm, &bn, &bk, &alpha, a, &blda, b, &bldb, &beta, c, &bldc,
         1, 1);
}

void tric_dgemm_tn(int m, int n, int k, double alpha, const double *a, int lda,
                   const double *b, int ldb, double beta, double *c, int ldc) {
  if (m <= 0 || n <= 0)
    return;
  if (k <= 0) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < m; ++i) {
        c[i + (size_t)j * ldc] =
            (beta == 0.0) ? 0.0 : beta * c[i + (size_t)j * ldc];
      }
    }
    return;
  }
  tric_blas_int bm = (tric_blas_int)m;
  tric_blas_int bn = (tric_blas_int)n;
  tric_blas_int bk = (tric_blas_int)k;
  tric_blas_int blda = (tric_blas_int)lda;
  tric_blas_int bldb = (tric_blas_int)ldb;
  tric_blas_int bldc = (tric_blas_int)ldc;
  const char tr = 'T';
  const char nt = 'N';
  dgemm_(&tr, &nt, &bm, &bn, &bk, &alpha, a, &blda, b, &bldb, &beta, c, &bldc,
         1, 1);
}

void tric_dgemm_nt(int m, int n, int k, double alpha, const double *a, int lda,
                   const double *b, int ldb, double beta, double *c, int ldc) {
  if (m <= 0 || n <= 0)
    return;
  if (k <= 0) {
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i < m; ++i) {
        c[i + (size_t)j * ldc] =
            (beta == 0.0) ? 0.0 : beta * c[i + (size_t)j * ldc];
      }
    }
    return;
  }
  tric_blas_int bm = (tric_blas_int)m;
  tric_blas_int bn = (tric_blas_int)n;
  tric_blas_int bk = (tric_blas_int)k;
  tric_blas_int blda = (tric_blas_int)lda;
  tric_blas_int bldb = (tric_blas_int)ldb;
  tric_blas_int bldc = (tric_blas_int)ldc;
  const char nt = 'N';
  const char tr = 'T';
  dgemm_(&nt, &tr, &bm, &bn, &bk, &alpha, a, &blda, b, &bldb, &beta, c, &bldc,
         1, 1);
}

int tric_dsyev_asc(int n, double *a, double *evals) {
  if (n <= 0)
    return TRIC_OK;
  if (n == 1) {
    evals[0] = a[0];
    a[0] = 1.0;
    return TRIC_OK;
  }

  /* Keep backup copy in case dsyevd fails and we fall back to dsyev */
  double *backup = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
  if (!backup)
    return TRIC_ERR_ALLOC;
  memcpy(backup, a, (size_t)n * (size_t)n * sizeof(double));

  tric_blas_int bn = (tric_blas_int)n;
  tric_blas_int lda = bn;
  tric_blas_int lwork = -1;
  tric_blas_int liwork = -1;
  tric_blas_int info = 0;
  double wkopt = 0.0;
  tric_blas_int iwkopt = 0;
  const char jobz = 'V';
  const char uplo = 'L';

  dsyevd_(&jobz, &uplo, &bn, a, &lda, evals, &wkopt, &lwork, &iwkopt, &liwork,
          &info, 1, 1);
  if (info == 0) {
    lwork = (tric_blas_int)wkopt;
    if (lwork < 1)
      lwork = 1;
    liwork = iwkopt;
    if (liwork < 1)
      liwork = 1;
    double *work = (double *)malloc((size_t)lwork * sizeof(double));
    tric_blas_int *iwork =
        (tric_blas_int *)malloc((size_t)liwork * sizeof(tric_blas_int));
    if (!work || !iwork) {
      free(work);
      free(iwork);
      free(backup);
      return TRIC_ERR_ALLOC;
    }
    dsyevd_(&jobz, &uplo, &bn, a, &lda, evals, work, &lwork, iwork, &liwork,
            &info, 1, 1);
    free(work);
    free(iwork);
    if (info == 0) {
      free(backup);
      return TRIC_OK;
    }
  }

  /* Fallback to dsyev */
  memcpy(a, backup, (size_t)n * (size_t)n * sizeof(double));
  free(backup);
  lwork = -1;
  wkopt = 0.0;
  info = 0;
  dsyev_(&jobz, &uplo, &bn, a, &lda, evals, &wkopt, &lwork, &info, 1, 1);
  if (info != 0)
    return TRIC_ERR_NUMERICAL;
  lwork = (tric_blas_int)wkopt;
  if (lwork < 1)
    lwork = 1;
  double *work = (double *)malloc((size_t)lwork * sizeof(double));
  if (!work)
    return TRIC_ERR_ALLOC;
  dsyev_(&jobz, &uplo, &bn, a, &lda, evals, work, &lwork, &info, 1, 1);
  free(work);
  return (info == 0) ? TRIC_OK : TRIC_ERR_NUMERICAL;
}

int tric_dgesvd_econ(int m, int n, double *a, double *s, double *u,
                     double *vt) {
  if (m <= 0 || n <= 0)
    return TRIC_OK;
  int mn = (m < n) ? m : n;
  tric_blas_int bm = (tric_blas_int)m;
  tric_blas_int bn = (tric_blas_int)n;
  tric_blas_int lda = bm;
  tric_blas_int ldu = bm;
  tric_blas_int ldvt = (tric_blas_int)mn;
  tric_blas_int lwork = -1;
  tric_blas_int info = 0;
  double wkopt = 0.0;
  const char job = 'S';

  dgesvd_(&job, &job, &bm, &bn, a, &lda, s, u, &ldu, vt, &ldvt, &wkopt, &lwork,
          &info, 1, 1);
  if (info != 0)
    return TRIC_ERR_NUMERICAL;
  lwork = (tric_blas_int)wkopt;
  if (lwork < 1)
    lwork = 1;
  double *work = (double *)malloc((size_t)lwork * sizeof(double));
  if (!work)
    return TRIC_ERR_ALLOC;
  dgesvd_(&job, &job, &bm, &bn, a, &lda, s, u, &ldu, vt, &ldvt, work, &lwork,
          &info, 1, 1);
  free(work);
  return (info == 0) ? TRIC_OK : TRIC_ERR_NUMERICAL;
}

int tric_solve_shifted_spd(int n, const double *a, const double *b,
                           double shift, double *x) {
  size_t bytes = (size_t)n * (size_t)n * sizeof(*a);
  double *mat = malloc(bytes);
  if (!mat)
    return TRIC_ERR_ALLOC;
  memcpy(mat, a, bytes);
  for (int i = 0; i < n; ++i)
    mat[i + (size_t)i * (size_t)n] += shift;
  memcpy(x, b, (size_t)n * sizeof(*b));

  const tric_blas_int dim = n, nrhs = 1;
  tric_blas_int info;
  dposv_("L", &dim, &nrhs, mat, &dim, x, &dim, &info, 1);
  free(mat);
  return info == 0 ? TRIC_OK : TRIC_ERR_NUMERICAL;
}
