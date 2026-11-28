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

/* Build 4x4 symmetric F-matrix (column-major) from centered coordinates x, y (n
 * x 3) */
static void build_f_matrix(int n, const double *x, const double *y,
                           const double r[4], double f[16]) {
  double r11 = 0, r12 = 0, r13 = 0;
  double r21 = 0, r22 = 0, r23 = 0;
  double r31 = 0, r32 = 0, r33 = 0;
  for (int i = 0; i < n; ++i) {
    double x0 = x[3 * i + 0], x1 = x[3 * i + 1], x2 = x[3 * i + 2];
    double y0 = y[3 * i + 0], y1 = y[3 * i + 1], y2 = y[3 * i + 2];
    r11 += x0 * y0;
    r12 += x0 * y1;
    r13 += x0 * y2;
    r21 += x1 * y0;
    r22 += x1 * y1;
    r23 += x1 * y2;
    r31 += x2 * y0;
    r32 += x2 * y1;
    r33 += x2 * y2;
  }

  f[0 + 4 * 0] = r11 + r22 + r33 + (r ? r[0] : 0.0);
  f[1 + 4 * 0] = r23 - r32;
  f[2 + 4 * 0] = r31 - r13;
  f[3 + 4 * 0] = r12 - r21;

  f[0 + 4 * 1] = r23 - r32;
  f[1 + 4 * 1] = r11 - r22 - r33 + (r ? r[1] : 0.0);
  f[2 + 4 * 1] = r12 + r21;
  f[3 + 4 * 1] = r13 + r31;

  f[0 + 4 * 2] = r31 - r13;
  f[1 + 4 * 2] = r12 + r21;
  f[2 + 4 * 2] = r22 - r33 - r11 + (r ? r[2] : 0.0);
  f[3 + 4 * 2] = r23 + r32;

  f[0 + 4 * 3] = r12 - r21;
  f[1 + 4 * 3] = r13 + r31;
  f[2 + 4 * 3] = r23 + r32;
  f[3 + 4 * 3] = r33 - r22 - r11 + (r ? r[3] : 0.0);
}

static void calc_fac_dfac(double q0, double *fac, double *dfac) {
  if (q0 > 1.0)
    q0 = 1.0;
  if (q0 < -1.0)
    q0 = -1.0;
  double qm1 = q0 - 1.0;
  if (fabs(qm1) < 1.0e-8) {
    *fac = 2.0 - 2.0 * qm1 / 3.0;
    *dfac = -2.0 / 3.0;
  } else {
    double s2 = 1.0 - q0 * q0;
    double s = sqrt(s2);
    double ang = acos(q0);
    *fac = 2.0 * ang / s;
    *dfac = -2.0 / s2 + 2.0 * q0 * ang / (s * s2);
  }
}

static void set_regularization(tric_rotator *rot, const double *x_centered) {
  double f[16], evals[4], evecs[16];
  build_f_matrix(rot->natoms, x_centered, x_centered, NULL, f);
  tric_eigh4_desc(f, evals, evecs);

  double ratio = (fabs(evals[1]) > 0.0) ? (evals[0] / evals[1]) : 1.0e30;
  const double thre_lo = 1.01;
  const double thre_mid = 1.03;
  const double thre_hi = 1.1;

  if (ratio < thre_lo && ratio > 0.0 && (rot->rmode == -1 || rot->rmode == 0)) {
    rot->rnorm = 0.1 * evals[0];
    rot->rmode = 1;
  } else if (ratio > thre_hi && (rot->rmode == 1 || rot->rmode == 0)) {
    rot->rnorm = 0.0;
    rot->rmode = -1;
  } else if (rot->rmode == 0) {
    if (ratio < thre_mid && ratio > 0.0) {
      rot->rnorm = 0.1 * evals[0];
      rot->rmode = 1;
    } else {
      rot->rnorm = 0.0;
      rot->rmode = -1;
    }
  }
}

static void center_fragment(int n, const int *atoms, const double *xyz,
                            double *out) {
  double mx = 0.0, my = 0.0, mz = 0.0;
  for (int i = 0; i < n; ++i) {
    int a = atoms[i];
    mx += xyz[3 * a + 0];
    my += xyz[3 * a + 1];
    mz += xyz[3 * a + 2];
  }
  mx /= n;
  my /= n;
  mz /= n;
  for (int i = 0; i < n; ++i) {
    int a = atoms[i];
    out[3 * i + 0] = xyz[3 * a + 0] - mx;
    out[3 * i + 1] = xyz[3 * a + 1] - my;
    out[3 * i + 2] = xyz[3 * a + 2] - mz;
  }
}

int tric_rotator_init(tric_rotator *rot, int natoms, const int *atoms,
                      const double *x0) {
  memset(rot, 0, sizeof(*rot));
  rot->natoms = natoms;
  rot->atoms = (int *)malloc((size_t)natoms * sizeof(int));
  rot->y_centered = (double *)malloc((size_t)natoms * 3 * sizeof(double));
  if (!rot->atoms || !rot->y_centered) {
    tric_rotator_free(rot);
    return TRIC_ERR_ALLOC;
  }
  memcpy(rot->atoms, atoms, (size_t)natoms * sizeof(int));
  tric_rotator_reset(rot, x0);
  return TRIC_OK;
}

void tric_rotator_free(tric_rotator *rot) {
  if (!rot)
    return;
  free(rot->atoms);
  free(rot->y_centered);
  memset(rot, 0, sizeof(*rot));
}

void tric_rotator_reset(tric_rotator *rot, const double *x0) {
  center_fragment(rot->natoms, rot->atoms, x0, rot->y_centered);
  rot->rquat[0] = 1.0;
  rot->rquat[1] = 0.0;
  rot->rquat[2] = 0.0;
  rot->rquat[3] = 0.0;
  rot->rmode = 0;
  rot->rnorm = 0.0;
  rot->stored_norm = 0.0;
  set_regularization(rot, rot->y_centered);
}

int tric_rotator_copy_state(tric_rotator *dst, const tric_rotator *src) {
  if (dst->natoms != src->natoms)
    return TRIC_ERR_INVALID_INPUT;
  memcpy(dst->y_centered, src->y_centered,
         (size_t)src->natoms * 3 * sizeof(double));
  memcpy(dst->rquat, src->rquat, sizeof(dst->rquat));
  dst->rmode = src->rmode;
  dst->rnorm = src->rnorm;
  dst->stored_norm = src->stored_norm;
  return TRIC_OK;
}

int tric_rotator_value(tric_rotator *rot, const double *xyz, bool store,
                       double out[3]) {
  double stack_x[96];
  double *x_c =
      (rot->natoms <= 32)
          ? stack_x
          : (double *)malloc((size_t)rot->natoms * 3 * sizeof(double));
  if (!x_c)
    return TRIC_ERR_ALLOC;
  center_fragment(rot->natoms, rot->atoms, xyz, x_c);

  double r[4] = {rot->rnorm * rot->rquat[0], rot->rnorm * rot->rquat[1],
                 rot->rnorm * rot->rquat[2], rot->rnorm * rot->rquat[3]};
  double f[16], evals[4], evecs[16];
  build_f_matrix(rot->natoms, x_c, rot->y_centered, r, f);
  tric_eigh4_desc(f, evals, evecs);

  double q[4] = {evecs[0], evecs[1], evecs[2], evecs[3]};
  if (q[0] < 0.0) {
    q[0] = -q[0];
    q[1] = -q[1];
    q[2] = -q[2];
    q[3] = -q[3];
  }
  double fac = 0.0, dfac = 0.0;
  calc_fac_dfac(q[0], &fac, &dfac);
  out[0] = fac * q[1];
  out[1] = fac * q[2];
  out[2] = fac * q[3];
  if (store) {
    rot->stored_norm = tric_vec3_norm(out);
  }

  if (x_c != stack_x)
    free(x_c);
  return TRIC_OK;
}

void tric_calc_rot_vec_diff(const double v1_in[3], const double v2_in[3],
                            double out[3]) {
  double v1[3] = {v1_in[0], v1_in[1], v1_in[2]};
  double v2[3] = {v2_in[0], v2_in[1], v2_in[2]};
  double n1 = tric_vec3_norm(v1);
  double n2 = tric_vec3_norm(v2);
  if (n1 < 1.0e-6 && n2 < 1.0e-6) {
    out[0] = v1[0] - v2[0];
    out[1] = v1[1] - v2[1];
    out[2] = v1[2] - v2[2];
    return;
  }
  double *larger = (n1 * n1 > n2 * n2) ? v1 : v2;
  double *smaller = (n1 * n1 > n2 * n2) ? v2 : v1;
  double ln = tric_vec3_norm(larger);
  double dir[3] = {larger[0] / ln, larger[1] / ln, larger[2] / ln};
  double step[3] = {2.0 * TRIC_PI * dir[0], 2.0 * TRIC_PI * dir[1],
                    2.0 * TRIC_PI * dir[2]};

  for (int iter = 0; iter < 64; ++iter) {
    double d0[3] = {larger[0] - smaller[0], larger[1] - smaller[1],
                    larger[2] - smaller[2]};
    double dist0 = tric_vec3_dot(d0, d0);
    larger[0] += step[0];
    larger[1] += step[1];
    larger[2] += step[2];
    double d1[3] = {larger[0] - smaller[0], larger[1] - smaller[1],
                    larger[2] - smaller[2]};
    if (tric_vec3_dot(d1, d1) > dist0) {
      larger[0] -= step[0];
      larger[1] -= step[1];
      larger[2] -= step[2];
      break;
    }
  }
  for (int iter = 0; iter < 64; ++iter) {
    double d0[3] = {larger[0] - smaller[0], larger[1] - smaller[1],
                    larger[2] - smaller[2]};
    double dist0 = tric_vec3_dot(d0, d0);
    larger[0] -= step[0];
    larger[1] -= step[1];
    larger[2] -= step[2];
    double d1[3] = {larger[0] - smaller[0], larger[1] - smaller[1],
                    larger[2] - smaller[2]};
    if (tric_vec3_dot(d1, d1) > dist0) {
      larger[0] += step[0];
      larger[1] += step[1];
      larger[2] += step[2];
      break;
    }
  }
  out[0] = v1[0] - v2[0];
  out[1] = v1[1] - v2[1];
  out[2] = v1[2] - v2[2];
}

int tric_rotator_diff(tric_rotator *rot, const double *xyz1, const double *xyz2,
                      double out[3]) {
  double v1[3], v2[3];
  int status = tric_rotator_value(rot, xyz1, false, v1);
  if (status != TRIC_OK)
    return status;
  status = tric_rotator_value(rot, xyz2, false, v2);
  if (status != TRIC_OK)
    return status;
  rot->stored_norm = tric_vec3_norm(v1);
  tric_calc_rot_vec_diff(v1, v2, out);
  return TRIC_OK;
}

/* deriv_out has shape (rot->natoms, 3, 3): deriv_out[(i*3 + w)*3 + comp] =
 * d(expmap[comp])/d(x[atoms[i], w]) */
int tric_rotator_derivative(tric_rotator *rot, const double *xyz,
                            double *deriv_out) {
  int n = rot->natoms;
  double stack_x[96];
  double *x_c =
      (n <= 32) ? stack_x : (double *)malloc((size_t)n * 3 * sizeof(double));
  if (!x_c)
    return TRIC_ERR_ALLOC;
  center_fragment(n, rot->atoms, xyz, x_c);

  double r[4] = {rot->rnorm * rot->rquat[0], rot->rnorm * rot->rquat[1],
                 rot->rnorm * rot->rquat[2], rot->rnorm * rot->rquat[3]};
  double f[16], evals[4], evecs[16];
  build_f_matrix(n, x_c, rot->y_centered, r, f);
  tric_eigh4_desc(f, evals, evecs);

  double q[4] = {evecs[0], evecs[1], evecs[2], evecs[3]};
  if (q[0] < 0.0) {
    q[0] = -q[0];
    q[1] = -q[1];
    q[2] = -q[2];
    q[3] = -q[3];
  }
  double fac = 0.0, dfac = 0.0;
  calc_fac_dfac(q[0], &fac, &dfac);

  /* Pseudoinverse of M = evals[0]*I - F via exact eigendecomposition (thresh =
   * 1e-6) */
  double minv[16];
  memset(minv, 0, sizeof(minv));
  for (int k = 1; k < 4; ++k) {
    double sv = evals[0] - evals[k];
    if (fabs(sv) > 1.0e-6) {
      double inv_sv = 1.0 / sv;
      const double *vk = &evecs[4 * k];
      for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
          minv[row + 4 * col] += vk[row] * vk[col] * inv_sv;
        }
      }
    }
  }

  /* dvdq is 4 x 3: row 0 = dfac * q[1..3], rows 1..3 = fac * I_3 */
  /* Pre-multiply W[comp, row] = sum_p dvdq[p, comp] * minv[p, row] (since minv
   * is symmetric) */
  double wmat[3][4];
  for (int comp = 0; comp < 3; ++comp) {
    for (int row = 0; row < 4; ++row) {
      wmat[comp][row] = dfac * q[comp + 1] * minv[0 + 4 * row] +
                        fac * minv[(comp + 1) + 4 * row];
    }
  }

  for (int i = 0; i < n; ++i) {
    double y0 = rot->y_centered[3 * i + 0];
    double y1 = rot->y_centered[3 * i + 1];
    double y2 = rot->y_centered[3 * i + 2];

    /* w = 0: dF[i,0] * q */
    double dfq0[4] = {
        y0 * q[0] - y2 * q[2] + y1 * q[3], y0 * q[1] + y1 * q[2] + y2 * q[3],
        -y2 * q[0] + y1 * q[1] - y0 * q[2], y1 * q[0] + y2 * q[1] - y0 * q[3]};
    /* w = 1: dF[i,1] * q */
    double dfq1[4] = {
        y1 * q[0] + y2 * q[1] - y0 * q[3], y2 * q[0] - y1 * q[1] + y0 * q[2],
        y0 * q[1] + y1 * q[2] + y2 * q[3], -y0 * q[0] + y2 * q[2] - y1 * q[3]};
    /* w = 2: dF[i,2] * q */
    double dfq2[4] = {
        y2 * q[0] - y1 * q[1] + y0 * q[2], -y1 * q[0] - y2 * q[1] + y0 * q[3],
        y0 * q[0] - y2 * q[2] + y1 * q[3], y0 * q[1] + y1 * q[2] + y2 * q[3]};

    for (int comp = 0; comp < 3; ++comp) {
      double v0 = 0.0, v1 = 0.0, v2 = 0.0;
      for (int r = 0; r < 4; ++r) {
        v0 += wmat[comp][r] * dfq0[r];
        v1 += wmat[comp][r] * dfq1[r];
        v2 += wmat[comp][r] * dfq2[r];
      }
      deriv_out[(i * 3 + 0) * 3 + comp] = v0;
      deriv_out[(i * 3 + 1) * 3 + comp] = v1;
      deriv_out[(i * 3 + 2) * 3 + comp] = v2;
    }
  }

  if (x_c != stack_x)
    free(x_c);
  return TRIC_OK;
}
