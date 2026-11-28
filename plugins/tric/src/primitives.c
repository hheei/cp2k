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

/* =========================================================================
 * Geometry helpers for Angle, LinearAngle, Dihedral, OutOfPlane
 * ========================================================================= */

static double angle_value(const double *xyz, int a, int b, int c) {
  double v1[3] = {xyz[3 * a + 0] - xyz[3 * b + 0],
                  xyz[3 * a + 1] - xyz[3 * b + 1],
                  xyz[3 * a + 2] - xyz[3 * b + 2]};
  double v2[3] = {xyz[3 * c + 0] - xyz[3 * b + 0],
                  xyz[3 * c + 1] - xyz[3 * b + 1],
                  xyz[3 * c + 2] - xyz[3 * b + 2]};
  double n1 = tric_vec3_norm(v1);
  double n2 = tric_vec3_norm(v2);
  if (n1 < TRIC_GEOM_EPS || n2 < TRIC_GEOM_EPS)
    return 0.0;
  double cs = tric_vec3_dot(v1, v2) / (n1 * n2);
  if (cs <= -1.0)
    return TRIC_PI;
  if (cs >= 1.0)
    return 0.0;
  return acos(cs);
}

static bool angle_normal_vector(const double *xyz, int a, int b, int c,
                                double out[3]) {
  double v1[3] = {xyz[3 * a + 0] - xyz[3 * b + 0],
                  xyz[3 * a + 1] - xyz[3 * b + 1],
                  xyz[3 * a + 2] - xyz[3 * b + 2]};
  double v2[3] = {xyz[3 * c + 0] - xyz[3 * b + 0],
                  xyz[3 * c + 1] - xyz[3 * b + 1],
                  xyz[3 * c + 2] - xyz[3 * b + 2]};
  tric_vec3_cross(v1, v2, out);
  double n = tric_vec3_norm(out);
  if (n < TRIC_GEOM_EPS)
    return false;
  out[0] /= n;
  out[1] /= n;
  out[2] /= n;
  return true;
}

static void angle_deriv(const double *xyz, int m, int o, int n, double dm[3],
                        double do_[3], double dn[3]) {
  double up[3] = {xyz[3 * m + 0] - xyz[3 * o + 0],
                  xyz[3 * m + 1] - xyz[3 * o + 1],
                  xyz[3 * m + 2] - xyz[3 * o + 2]};
  double vp[3] = {xyz[3 * n + 0] - xyz[3 * o + 0],
                  xyz[3 * n + 1] - xyz[3 * o + 1],
                  xyz[3 * n + 2] - xyz[3 * o + 2]};
  double un = tric_vec3_norm(up);
  double vn = tric_vec3_norm(vp);
  if (un < TRIC_GEOM_EPS || vn < TRIC_GEOM_EPS) {
    dm[0] = dm[1] = dm[2] = 0.0;
    do_[0] = do_[1] = do_[2] = 0.0;
    dn[0] = dn[1] = dn[2] = 0.0;
    return;
  }
  double u[3] = {up[0] / un, up[1] / un, up[2] / un};
  double v[3] = {vp[0] / vn, vp[1] / vn, vp[2] / vn};
  double inv_s3 = 1.0 / sqrt(3.0);
  double vec1[3] = {inv_s3, -inv_s3, inv_s3};
  double vec2[3] = {-inv_s3, inv_s3, inv_s3};
  double upv[3] = {u[0] + v[0], u[1] + v[1], u[2] + v[2]};
  double umv[3] = {u[0] - v[0], u[1] - v[1], u[2] - v[2]};
  double wp[3];
  if (tric_vec3_norm(upv) < 1.0e-10 || tric_vec3_norm(umv) < 1.0e-10) {
    double t1[3] = {u[0] + vec1[0], u[1] + vec1[1], u[2] + vec1[2]};
    double t2[3] = {u[0] - vec2[0], u[1] - vec2[1], u[2] - vec2[2]};
    if (tric_vec3_norm(t1) < 1.0e-10 || tric_vec3_norm(t2) < 1.0e-10) {
      tric_vec3_cross(u, vec2, wp);
    } else {
      tric_vec3_cross(u, vec1, wp);
    }
  } else {
    tric_vec3_cross(u, v, wp);
  }
  double wn = tric_vec3_norm(wp);
  double w[3] = {wp[0] / wn, wp[1] / wn, wp[2] / wn};
  double t1[3], t2[3];
  tric_vec3_cross(u, w, t1);
  tric_vec3_cross(w, v, t2);
  for (int k = 0; k < 3; ++k) {
    dm[k] = t1[k] / un;
    dn[k] = t2[k] / vn;
    do_[k] = -(dm[k] + dn[k]);
  }
}

static void linear_angle_reset(tric_prim *p, const double *xyz) {
  double v[3] = {xyz[3 * p->c + 0] - xyz[3 * p->a + 0],
                 xyz[3 * p->c + 1] - xyz[3 * p->a + 1],
                 xyz[3 * p->c + 2] - xyz[3 * p->a + 2]};
  double vn = tric_vec3_norm(v);
  double ev[3] = {v[0] / vn, v[1] / vn, v[2] / vn};
  double d0 = ev[0] * ev[0], d1 = ev[1] * ev[1], d2 = ev[2] * ev[2];
  p->e0[0] = p->e0[1] = p->e0[2] = 0.0;
  if (d0 <= d1 && d0 <= d2) {
    p->e0[0] = 1.0;
  } else if (d1 <= d2) {
    p->e0[1] = 1.0;
  } else {
    p->e0[2] = 1.0;
  }
  p->has_e0 = true;
}

static double linear_angle_value(tric_prim *p, const double *xyz) {
  if (!p->has_e0)
    linear_angle_reset(p, xyz);
  double v[3] = {xyz[3 * p->c + 0] - xyz[3 * p->a + 0],
                 xyz[3 * p->c + 1] - xyz[3 * p->a + 1],
                 xyz[3 * p->c + 2] - xyz[3 * p->a + 2]};
  double vn = tric_vec3_norm(v);
  double ev[3] = {v[0] / vn, v[1] / vn, v[2] / vn};
  double c1[3], c2[3];
  tric_vec3_cross(ev, p->e0, c1);
  double n1 = tric_vec3_norm(c1);
  double e1[3] = {c1[0] / n1, c1[1] / n1, c1[2] / n1};
  tric_vec3_cross(ev, e1, c2);
  double n2 = tric_vec3_norm(c2);
  double e2[3] = {c2[0] / n2, c2[1] / n2, c2[2] / n2};

  double vba[3] = {xyz[3 * p->a + 0] - xyz[3 * p->b + 0],
                   xyz[3 * p->a + 1] - xyz[3 * p->b + 1],
                   xyz[3 * p->a + 2] - xyz[3 * p->b + 2]};
  double vbc[3] = {xyz[3 * p->c + 0] - xyz[3 * p->b + 0],
                   xyz[3 * p->c + 1] - xyz[3 * p->b + 1],
                   xyz[3 * p->c + 2] - xyz[3 * p->b + 2]};
  double nba = tric_vec3_norm(vba);
  double nbc = tric_vec3_norm(vbc);
  double eba[3] = {vba[0] / nba, vba[1] / nba, vba[2] / nba};
  double ebc[3] = {vbc[0] / nbc, vbc[1] / nbc, vbc[2] / nbc};
  const double *e = (p->axis == 0) ? e1 : e2;
  return tric_vec3_dot(eba, e) + tric_vec3_dot(ebc, e);
}

static void mat3_rm_mul_rm(const double a[9], const double b[9],
                           double out[9]) {
  double r[9];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      r[i * 3 + j] = a[i * 3 + 0] * b[0 * 3 + j] + a[i * 3 + 1] * b[1 * 3 + j] +
                     a[i * 3 + 2] * b[2 * 3 + j];
    }
  }
  memcpy(out, r, sizeof(r));
}

static void mat3_rm_mul_vec(const double m[9], const double v[3],
                            double out[3]) {
  for (int i = 0; i < 3; ++i) {
    out[i] = m[i * 3 + 0] * v[0] + m[i * 3 + 1] * v[1] + m[i * 3 + 2] * v[2];
  }
}

static void linear_angle_deriv(tric_prim *p, const double *xyz, double da[3],
                               double db[3], double dc[3]) {
  if (!p->has_e0)
    linear_angle_reset(p, xyz);
  double v[3] = {xyz[3 * p->c + 0] - xyz[3 * p->a + 0],
                 xyz[3 * p->c + 1] - xyz[3 * p->a + 1],
                 xyz[3 * p->c + 2] - xyz[3 * p->a + 2]};
  double vn = tric_vec3_norm(v);
  double ev[3] = {v[0] / vn, v[1] / vn, v[2] / vn};
  double c1[3], c2[3];
  tric_vec3_cross(ev, p->e0, c1);
  double n1 = tric_vec3_norm(c1);
  double e1[3] = {c1[0] / n1, c1[1] / n1, c1[2] / n1};
  tric_vec3_cross(ev, e1, c2);
  double n2 = tric_vec3_norm(c2);
  double e2[3] = {c2[0] / n2, c2[1] / n2, c2[2] / n2};

  double vba[3] = {xyz[3 * p->a + 0] - xyz[3 * p->b + 0],
                   xyz[3 * p->a + 1] - xyz[3 * p->b + 1],
                   xyz[3 * p->a + 2] - xyz[3 * p->b + 2]};
  double vbc[3] = {xyz[3 * p->c + 0] - xyz[3 * p->b + 0],
                   xyz[3 * p->c + 1] - xyz[3 * p->b + 1],
                   xyz[3 * p->c + 2] - xyz[3 * p->b + 2]};
  double nba = tric_vec3_norm(vba);
  double nbc = tric_vec3_norm(vbc);
  double eba[3] = {vba[0] / nba, vba[1] / nba, vba[2] / nba};
  double ebc[3] = {vbc[0] / nbc, vbc[1] / nbc, vbc[2] / nbc};

  double de0[9] = {0};
  double dev[9], dc1[9], du_c1[9], de1[9], dc2[9], du_c2[9], de2[9], deba[9],
      debc[9];
  tric_d_unit_vector(v, dev);
  tric_d_cross_ab(ev, p->e0, dev, de0, dc1);
  tric_d_unit_vector(c1, du_c1);
  mat3_rm_mul_rm(dc1, du_c1, de1);
  tric_d_cross_ab(ev, e1, dev, de1, dc2);
  tric_d_unit_vector(c2, du_c2);
  mat3_rm_mul_rm(dc2, du_c2, de2);
  tric_d_unit_vector(vba, deba);
  tric_d_unit_vector(vbc, debc);

  const double *e = (p->axis == 0) ? e1 : e2;
  const double *de = (p->axis == 0) ? de1 : de2;
  double t_ba[3], t_bc[3], t_e_ba[3], t_e_bc[3];
  mat3_rm_mul_vec(deba, e, t_ba);
  mat3_rm_mul_vec(debc, e, t_bc);
  mat3_rm_mul_vec(de, eba, t_e_ba);
  mat3_rm_mul_vec(de, ebc, t_e_bc);
  for (int k = 0; k < 3; ++k) {
    da[k] = t_ba[k] - t_e_ba[k] - t_e_bc[k];
    db[k] = -t_ba[k] - t_bc[k];
    dc[k] = t_e_ba[k] + t_e_bc[k] + t_bc[k];
  }
}

static double torsion_value(const double *xyz, int a, int b, int c, int d) {
  double vec1[3] = {xyz[3 * b + 0] - xyz[3 * a + 0],
                    xyz[3 * b + 1] - xyz[3 * a + 1],
                    xyz[3 * b + 2] - xyz[3 * a + 2]};
  double vec2[3] = {xyz[3 * c + 0] - xyz[3 * b + 0],
                    xyz[3 * c + 1] - xyz[3 * b + 1],
                    xyz[3 * c + 2] - xyz[3 * b + 2]};
  double vec3[3] = {xyz[3 * d + 0] - xyz[3 * c + 0],
                    xyz[3 * d + 1] - xyz[3 * c + 1],
                    xyz[3 * d + 2] - xyz[3 * c + 2]};
  double cross1[3], cross2[3];
  tric_vec3_cross(vec2, vec3, cross1);
  tric_vec3_cross(vec1, vec2, cross2);
  double arg1 = tric_vec3_dot(vec1, cross1) * tric_vec3_norm(vec2);
  double arg2 = tric_vec3_dot(cross1, cross2);
  return atan2(arg1, arg2);
}

static void torsion_deriv(const double *xyz, int m, int o, int p, int n,
                          double dm[3], double do_[3], double dp[3],
                          double dn[3]) {
  double up[3] = {xyz[3 * m + 0] - xyz[3 * o + 0],
                  xyz[3 * m + 1] - xyz[3 * o + 1],
                  xyz[3 * m + 2] - xyz[3 * o + 2]};
  double wp[3] = {xyz[3 * p + 0] - xyz[3 * o + 0],
                  xyz[3 * p + 1] - xyz[3 * o + 1],
                  xyz[3 * p + 2] - xyz[3 * o + 2]};
  double vp[3] = {xyz[3 * n + 0] - xyz[3 * p + 0],
                  xyz[3 * n + 1] - xyz[3 * p + 1],
                  xyz[3 * n + 2] - xyz[3 * p + 2]};
  double un = tric_vec3_norm(up);
  double wn = tric_vec3_norm(wp);
  double vn = tric_vec3_norm(vp);
  double u[3] = {up[0] / un, up[1] / un, up[2] / un};
  double w[3] = {wp[0] / wn, wp[1] / wn, wp[2] / wn};
  double v[3] = {vp[0] / vn, vp[1] / vn, vp[2] / vn};
  double uw = tric_vec3_dot(u, w);
  double vw = tric_vec3_dot(v, w);
  double su2 = 1.0 - uw * uw;
  double sv2 = 1.0 - vw * vw;
  double t1[3] = {0}, t2[3] = {0}, t3[3] = {0}, t4[3] = {0};
  if (su2 >= 1.0e-6) {
    double c[3];
    tric_vec3_cross(u, w, c);
    for (int k = 0; k < 3; ++k) {
      t1[k] = c[k] / (un * su2);
      t3[k] = c[k] * uw / (wn * su2);
    }
  }
  if (sv2 >= 1.0e-6) {
    double c[3];
    tric_vec3_cross(v, w, c);
    for (int k = 0; k < 3; ++k) {
      t2[k] = c[k] / (vn * sv2);
      t4[k] = c[k] * vw / (wn * sv2);
    }
  }
  for (int k = 0; k < 3; ++k) {
    dm[k] = t1[k];
    dn[k] = -t2[k];
    do_[k] = -t1[k] + t3[k] - t4[k];
    dp[k] = t2[k] - t3[k] + t4[k];
  }
}

/* =========================================================================
 * Dynamic list helpers for makePrimitives
 * ========================================================================= */

typedef struct {
  tric_prim *data;
  int len;
  int cap;
} prim_vec;

static bool prim_equal(const tric_prim *x, const tric_prim *y) {
  if (x->type != y->type)
    return false;
  switch (x->type) {
  case TRIC_PRIM_DISTANCE:
    return (x->a == y->a && x->b == y->b) || (x->a == y->b && x->b == y->a);
  case TRIC_PRIM_ANGLE:
    return x->b == y->b &&
           ((x->a == y->a && x->c == y->c) || (x->a == y->c && x->c == y->a));
  case TRIC_PRIM_LINEAR_ANGLE:
    return x->axis == y->axis && x->b == y->b &&
           ((x->a == y->a && x->c == y->c) || (x->a == y->c && x->c == y->a));
  case TRIC_PRIM_OUT_OF_PLANE:
    if (x->a != y->a)
      return false;
    return (x->b == y->b || x->b == y->c || x->b == y->d) &&
           (x->c == y->b || x->c == y->c || x->c == y->d) &&
           (x->d == y->b || x->d == y->c || x->d == y->d);
  case TRIC_PRIM_DIHEDRAL:
    return (x->a == y->a && x->b == y->b && x->c == y->c && x->d == y->d) ||
           (x->a == y->d && x->b == y->c && x->c == y->b && x->d == y->a);
  default:
    return x->a == y->a && x->axis == y->axis && x->rot_idx == y->rot_idx;
  }
}

static int prim_vec_add_unique(prim_vec *pv, const tric_prim *item) {
  for (int i = 0; i < pv->len; ++i) {
    if (prim_equal(&pv->data[i], item))
      return TRIC_OK;
  }
  if (pv->len == pv->cap) {
    int ncap = (pv->cap == 0) ? 64 : pv->cap * 2;
    tric_prim *nd =
        (tric_prim *)realloc(pv->data, (size_t)ncap * sizeof(tric_prim));
    if (!nd)
      return TRIC_ERR_ALLOC;
    pv->data = nd;
    pv->cap = ncap;
  }
  pv->data[pv->len++] = *item;
  return TRIC_OK;
}

static void prim_vec_delete(prim_vec *pv, const tric_prim *item) {
  for (int i = pv->len - 1; i >= 0; --i) {
    if (prim_equal(&pv->data[i], item)) {
      memmove(&pv->data[i], &pv->data[i + 1],
              (size_t)(pv->len - 1 - i) * sizeof(tric_prim));
      pv->len--;
    }
  }
}

/* Line-of-atoms helper for dihedral detection */
typedef struct {
  int *atoms;
  int len;
  int cap;
} atom_line;

static bool line_contains(const atom_line *ln, int atom) {
  for (int i = 0; i < ln->len; ++i) {
    if (ln->atoms[i] == atom)
      return true;
  }
  return false;
}

static int line_push_back(atom_line *ln, int atom) {
  if (ln->len == ln->cap) {
    int ncap = (ln->cap == 0) ? 8 : ln->cap * 2;
    int *na = (int *)realloc(ln->atoms, (size_t)ncap * sizeof(int));
    if (!na)
      return TRIC_ERR_ALLOC;
    ln->atoms = na;
    ln->cap = ncap;
  }
  ln->atoms[ln->len++] = atom;
  return TRIC_OK;
}

static int line_push_front(atom_line *ln, int atom) {
  if (ln->len == ln->cap) {
    int ncap = (ln->cap == 0) ? 8 : ln->cap * 2;
    int *na = (int *)realloc(ln->atoms, (size_t)ncap * sizeof(int));
    if (!na)
      return TRIC_ERR_ALLOC;
    ln->atoms = na;
    ln->cap = ncap;
  }
  memmove(&ln->atoms[1], &ln->atoms[0], (size_t)ln->len * sizeof(int));
  ln->atoms[0] = atom;
  ln->len++;
  return TRIC_OK;
}

static bool line_equal(const atom_line *a, const atom_line *b) {
  if (a->len != b->len)
    return false;
  return memcmp(a->atoms, b->atoms, (size_t)a->len * sizeof(int)) == 0;
}

int tric_prim_set_build(tric_prim_set *pset, const tric_topology *top) {
  memset(pset, 0, sizeof(*pset));
  pset->natoms = top->natoms;
  pset->nfrags = top->nfrags;
  pset->frags = top->frags;

  const double *ref = top->reference_x;
  const tric_graph *g = &top->graph;

  prim_vec pv = {NULL, 0, 0};
  int status = TRIC_OK;

  /* 1. Distances from covalent graph edges */
  for (int e = 0; e < g->nedges; ++e) {
    tric_prim p;
    memset(&p, 0, sizeof(p));
    p.type = TRIC_PRIM_DISTANCE;
    p.a = g->edge_u[e];
    p.b = g->edge_v[e];
    p.w = 1.0;
    status = prim_vec_add_unique(&pv, &p);
    if (status != TRIC_OK)
      goto fail;
  }

  /* 2. Angles and LinearAngles */
  for (int b = 0; b < g->natoms; ++b) {
    int s = g->adj_offset[b];
    int e = g->adj_offset[b + 1];
    for (int ia = s; ia < e; ++ia) {
      int a = g->adj_list[ia];
      for (int ic = ia + 1; ic < e; ++ic) {
        int c = g->adj_list[ic];
        double ang = angle_value(ref, a, b, c);
        if (fabs(cos(ang)) < TRIC_LIN_THRE) {
          tric_prim p;
          memset(&p, 0, sizeof(p));
          p.type = TRIC_PRIM_ANGLE;
          p.a = a;
          p.b = b;
          p.c = c;
          p.w = 1.0;
          status = prim_vec_add_unique(&pv, &p);
          if (status != TRIC_OK)
            goto fail;
        } else {
          for (int axis = 0; axis < 2; ++axis) {
            tric_prim p;
            memset(&p, 0, sizeof(p));
            p.type = TRIC_PRIM_LINEAR_ANGLE;
            p.a = a;
            p.b = b;
            p.c = c;
            p.axis = axis;
            p.w = 1.0;
            linear_angle_reset(&p, ref);
            status = prim_vec_add_unique(&pv, &p);
            if (status != TRIC_OK)
              goto fail;
          }
        }
      }
    }
  }

  /* 3. Out-of-plane coordinates (replaces one planar angle) */
  for (int b = 0; b < g->natoms; ++b) {
    int s = g->adj_offset[b];
    int e = g->adj_offset[b + 1];
    for (int ia = s; ia < e; ++ia) {
      for (int ic = ia + 1; ic < e; ++ic) {
        for (int id = ic + 1; id < e; ++id) {
          int tri[3] = {g->adj_list[ia], g->adj_list[ic], g->adj_list[id]};
          static const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2},
                                          {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
          for (int pi = 0; pi < 6; ++pi) {
            int i = tri[perms[pi][0]];
            int j = tri[perms[pi][1]];
            int k = tri[perms[pi][2]];
            double a1 = angle_value(ref, b, i, j);
            double a2 = angle_value(ref, i, j, k);
            if (fabs(cos(a1)) > TRIC_LIN_THRE)
              continue;
            if (fabs(cos(a2)) > TRIC_LIN_THRE)
              continue;
            double n1[3], n2[3];
            if (!angle_normal_vector(ref, b, i, j, n1))
              continue;
            if (!angle_normal_vector(ref, i, j, k, n2))
              continue;
            if (fabs(tric_vec3_dot(n1, n2)) > TRIC_LIN_THRE) {
              tric_prim del_ang;
              memset(&del_ang, 0, sizeof(del_ang));
              del_ang.type = TRIC_PRIM_ANGLE;
              del_ang.a = i;
              del_ang.b = b;
              del_ang.c = j;
              prim_vec_delete(&pv, &del_ang);

              tric_prim oop;
              memset(&oop, 0, sizeof(oop));
              oop.type = TRIC_PRIM_OUT_OF_PLANE;
              oop.a = b;
              oop.b = i;
              oop.c = j;
              oop.d = k;
              oop.w = 1.0;
              status = prim_vec_add_unique(&pv, &oop);
              if (status != TRIC_OK)
                goto fail;
              break;
            }
          }
        }
      }
    }
  }

  /* 4. Straight lines of atoms & Dihedrals */
  if (g->nedges > 0) {
    int nlines = g->nedges;
    atom_line *lines = (atom_line *)calloc((size_t)nlines, sizeof(atom_line));
    if (!lines) {
      status = TRIC_ERR_ALLOC;
      goto fail;
    }
    for (int e = 0; e < nlines; ++e) {
      if (line_push_back(&lines[e], g->edge_u[e]) != TRIC_OK ||
          line_push_back(&lines[e], g->edge_v[e]) != TRIC_OK) {
        for (int k = 0; k < nlines; ++k)
          free(lines[k].atoms);
        free(lines);
        status = TRIC_ERR_ALLOC;
        goto fail;
      }
    }

    bool changed = true;
    while (changed) {
      changed = false;
      for (int li = 0; li < nlines; ++li) {
        atom_line *ln = &lines[li];
        int ab = ln->atoms[0];
        for (int ni = g->adj_offset[ab]; ni < g->adj_offset[ab + 1]; ++ni) {
          int aa = g->adj_list[ni];
          if (line_contains(ln, aa))
            continue;
          bool all_lin = true;
          for (int k = 1; k < ln->len; ++k) {
            int ac = ln->atoms[k];
            if (ac == ab)
              continue;
            if (fabs(cos(angle_value(ref, aa, ab, ac))) <= TRIC_LIN_THRE) {
              all_lin = false;
              break;
            }
          }
          if (all_lin) {
            if (line_push_front(ln, aa) != TRIC_OK) {
              for (int k = 0; k < nlines; ++k)
                free(lines[k].atoms);
              free(lines);
              status = TRIC_ERR_ALLOC;
              goto fail;
            }
            changed = true;
            ab = ln->atoms[0];
          }
        }
        int ay = ln->atoms[ln->len - 1];
        for (int ni = g->adj_offset[ay]; ni < g->adj_offset[ay + 1]; ++ni) {
          int az = g->adj_list[ni];
          if (line_contains(ln, az))
            continue;
          bool all_lin = true;
          for (int k = 0; k < ln->len - 1; ++k) {
            int ax = ln->atoms[k];
            if (ax == ay)
              continue;
            if (fabs(cos(angle_value(ref, ax, ay, az))) <= TRIC_LIN_THRE) {
              all_lin = false;
              break;
            }
          }
          if (all_lin) {
            if (line_push_back(ln, az) != TRIC_OK) {
              for (int k = 0; k < nlines; ++k)
                free(lines[k].atoms);
              free(lines);
              status = TRIC_ERR_ALLOC;
              goto fail;
            }
            changed = true;
            ay = ln->atoms[ln->len - 1];
          }
        }
      }
    }

    /* Deduplicate lines and generate dihedrals */
    for (int li = 0; li < nlines; ++li) {
      bool dup = false;
      for (int pj = 0; pj < li; ++pj) {
        if (line_equal(&lines[li], &lines[pj])) {
          dup = true;
          break;
        }
      }
      if (dup)
        continue;
      const atom_line *ln = &lines[li];
      for (int p = 0; p < ln->len; ++p) {
        for (int q = p + 1; q < ln->len; ++q) {
          int b = ln->atoms[p];
          int c = ln->atoms[q];
          if (b > c) {
            int tmp = b;
            b = c;
            c = tmp;
          }
          for (int ia = g->adj_offset[b]; ia < g->adj_offset[b + 1]; ++ia) {
            int a = g->adj_list[ia];
            if (line_contains(ln, a))
              continue;
            for (int id = g->adj_offset[c]; id < g->adj_offset[c + 1]; ++id) {
              int d = g->adj_list[id];
              if (line_contains(ln, d) || a == d)
                continue;
              if (fabs(cos(angle_value(ref, a, b, c))) > TRIC_LIN_THRE)
                continue;
              if (fabs(cos(angle_value(ref, b, c, d))) > TRIC_LIN_THRE)
                continue;
              tric_prim dih;
              memset(&dih, 0, sizeof(dih));
              dih.type = TRIC_PRIM_DIHEDRAL;
              dih.a = a;
              dih.b = b;
              dih.c = c;
              dih.d = d;
              dih.w = 1.0;
              status = prim_vec_add_unique(&pv, &dih);
              if (status != TRIC_OK) {
                for (int k = 0; k < nlines; ++k)
                  free(lines[k].atoms);
                free(lines);
                goto fail;
              }
            }
          }
        }
      }
    }
    for (int k = 0; k < nlines; ++k)
      free(lines[k].atoms);
    free(lines);
  }

  /* 5. Fragment group coordinates (Cartesian for singletons, Translation +
   * Rotation for multi-atom) */
  int nrot = 0;
  for (int f = 0; f < top->nfrags; ++f) {
    if (top->frags[f].natoms >= 2)
      nrot++;
  }
  if (nrot > 0) {
    pset->rotators = (tric_rotator *)calloc((size_t)nrot, sizeof(tric_rotator));
    if (!pset->rotators) {
      status = TRIC_ERR_ALLOC;
      goto fail;
    }
  }
  pset->nrotators = 0;

  for (int f = 0; f < top->nfrags; ++f) {
    const tric_fragment *fr = &top->frags[f];
    if (fr->natoms == 1) {
      int atom = fr->atoms[0];
      for (int ax = 0; ax < 3; ++ax) {
        tric_prim p;
        memset(&p, 0, sizeof(p));
        p.type = (tric_prim_type)(TRIC_PRIM_CART_X + ax);
        p.a = atom;
        p.axis = ax;
        p.w = 1.0;
        status = prim_vec_add_unique(&pv, &p);
        if (status != TRIC_OK)
          goto fail;
      }
    } else {
      for (int ax = 0; ax < 3; ++ax) {
        tric_prim p;
        memset(&p, 0, sizeof(p));
        p.type = (tric_prim_type)(TRIC_PRIM_TRANS_X + ax);
        p.a = f;
        p.axis = ax;
        p.w = 1.0 / (double)fr->natoms;
        status = prim_vec_add_unique(&pv, &p);
        if (status != TRIC_OK)
          goto fail;
      }

      /* Gyration radius in bohr */
      double mean[3] = {0.0, 0.0, 0.0};
      for (int k = 0; k < fr->natoms; ++k) {
        int a = fr->atoms[k];
        mean[0] += ref[3 * a + 0];
        mean[1] += ref[3 * a + 1];
        mean[2] += ref[3 * a + 2];
      }
      mean[0] /= fr->natoms;
      mean[1] /= fr->natoms;
      mean[2] /= fr->natoms;
      double sum2 = 0.0;
      for (int k = 0; k < fr->natoms; ++k) {
        int a = fr->atoms[k];
        double dx = ref[3 * a + 0] - mean[0];
        double dy = ref[3 * a + 1] - mean[1];
        double dz = ref[3 * a + 2] - mean[2];
        sum2 += dx * dx + dy * dy + dz * dz;
      }
      double rg = sqrt(sum2 / (double)fr->natoms);
      if (rg <= 0.0) {
        status = TRIC_ERR_INVALID_INPUT;
        goto fail;
      }

      int ridx = pset->nrotators;
      status =
          tric_rotator_init(&pset->rotators[ridx], fr->natoms, fr->atoms, ref);
      if (status != TRIC_OK)
        goto fail;
      pset->nrotators++;

      for (int ax = 0; ax < 3; ++ax) {
        tric_prim p;
        memset(&p, 0, sizeof(p));
        p.type = (tric_prim_type)(TRIC_PRIM_ROT_A + ax);
        p.a = f;
        p.axis = ax;
        p.rot_idx = ridx;
        p.w = rg;
        status = prim_vec_add_unique(&pv, &p);
        if (status != TRIC_OK)
          goto fail;
      }
    }
  }

  /* 6. reorderPrimitives: exact type order matching geomeTRIC */
  tric_prim *ordered = (tric_prim *)malloc((size_t)(pv.len > 0 ? pv.len : 1) *
                                           sizeof(tric_prim));
  if (!ordered) {
    status = TRIC_ERR_ALLOC;
    goto fail;
  }
  int out_idx = 0;
  for (int t = (int)TRIC_PRIM_DISTANCE; t <= (int)TRIC_PRIM_ROT_C; ++t) {
    for (int i = 0; i < pv.len; ++i) {
      if ((int)pv.data[i].type == t) {
        ordered[out_idx++] = pv.data[i];
      }
    }
  }
  free(pv.data);
  pset->nprims = out_idx;
  pset->items = ordered;
  return TRIC_OK;

fail:
  free(pv.data);
  tric_prim_set_free(pset);
  return status;
}

void tric_prim_set_free(tric_prim_set *pset) {
  if (!pset)
    return;
  free(pset->items);
  if (pset->rotators) {
    for (int i = 0; i < pset->nrotators; ++i) {
      tric_rotator_free(&pset->rotators[i]);
    }
    free(pset->rotators);
  }
  memset(pset, 0, sizeof(*pset));
}

int tric_prim_set_reframe(tric_prim_set *out, const tric_prim_set *source,
                          const double *xyz_bohr) {
  tric_prim_set next = *source;
  next.items = NULL;
  next.rotators = NULL;

  if (next.nprims > 0) {
    size_t bytes = (size_t)next.nprims * sizeof(*next.items);
    next.items = malloc(bytes);
    if (!next.items)
      return TRIC_ERR_ALLOC;
    memcpy(next.items, source->items, bytes);
  }
  for (int i = 0; i < next.nprims; ++i) {
    if (next.items[i].type == TRIC_PRIM_LINEAR_ANGLE) {
      linear_angle_reset(&next.items[i], xyz_bohr);
    }
  }

  if (next.nrotators > 0) {
    next.rotators = calloc((size_t)next.nrotators, sizeof(*next.rotators));
    if (!next.rotators) {
      tric_prim_set_free(&next);
      return TRIC_ERR_ALLOC;
    }
  }
  for (int r = 0; r < next.nrotators; ++r) {
    const tric_rotator *rot = &source->rotators[r];
    int status =
        tric_rotator_init(&next.rotators[r], rot->natoms, rot->atoms, xyz_bohr);
    if (status != TRIC_OK) {
      tric_prim_set_free(&next);
      return status;
    }
  }
  *out = next;
  return TRIC_OK;
}

bool tric_prim_set_large_rots(const tric_prim_set *pset) {
  double limit = 0.9 * TRIC_PI;
  for (int r = 0; r < pset->nrotators; ++r) {
    if (pset->rotators[r].stored_norm > limit) {
      return true;
    }
  }
  return false;
}

int tric_prim_set_calculate(tric_prim_set *pset, const double *xyz,
                            double *values) {
  double *rot_vals = NULL;
  if (pset->nrotators > 0) {
    rot_vals = (double *)malloc((size_t)pset->nrotators * 3 * sizeof(double));
    if (!rot_vals)
      return TRIC_ERR_ALLOC;
    for (int r = 0; r < pset->nrotators; ++r) {
      int status =
          tric_rotator_value(&pset->rotators[r], xyz, true, &rot_vals[3 * r]);
      if (status != TRIC_OK) {
        free(rot_vals);
        return status;
      }
    }
  }

  for (int i = 0; i < pset->nprims; ++i) {
    tric_prim *p = &pset->items[i];
    switch (p->type) {
    case TRIC_PRIM_DISTANCE: {
      double d[3] = {xyz[3 * p->a + 0] - xyz[3 * p->b + 0],
                     xyz[3 * p->a + 1] - xyz[3 * p->b + 1],
                     xyz[3 * p->a + 2] - xyz[3 * p->b + 2]};
      values[i] = tric_vec3_norm(d);
      break;
    }
    case TRIC_PRIM_ANGLE:
      values[i] = angle_value(xyz, p->a, p->b, p->c);
      break;
    case TRIC_PRIM_LINEAR_ANGLE:
      values[i] = linear_angle_value(p, xyz);
      break;
    case TRIC_PRIM_OUT_OF_PLANE:
    case TRIC_PRIM_DIHEDRAL:
      values[i] = torsion_value(xyz, p->a, p->b, p->c, p->d);
      break;
    case TRIC_PRIM_CART_X:
    case TRIC_PRIM_CART_Y:
    case TRIC_PRIM_CART_Z:
      values[i] = xyz[3 * p->a + p->axis] * p->w;
      break;
    case TRIC_PRIM_TRANS_X:
    case TRIC_PRIM_TRANS_Y:
    case TRIC_PRIM_TRANS_Z: {
      const tric_fragment *fr = &pset->frags[p->a];
      double s = 0.0;
      for (int k = 0; k < fr->natoms; ++k) {
        s += xyz[3 * fr->atoms[k] + p->axis];
      }
      values[i] = s * p->w;
      break;
    }
    case TRIC_PRIM_ROT_A:
    case TRIC_PRIM_ROT_B:
    case TRIC_PRIM_ROT_C:
      values[i] = rot_vals[3 * p->rot_idx + p->axis] * p->w;
      break;
    }
  }
  free(rot_vals);
  return TRIC_OK;
}

int tric_prim_set_calc_diff(tric_prim_set *pset, const double *xyz1,
                            const double *xyz2, double *diff) {
  double *rot_diffs = NULL;
  if (pset->nrotators > 0) {
    rot_diffs = (double *)malloc((size_t)pset->nrotators * 3 * sizeof(double));
    if (!rot_diffs)
      return TRIC_ERR_ALLOC;
    for (int r = 0; r < pset->nrotators; ++r) {
      int status =
          tric_rotator_diff(&pset->rotators[r], xyz1, xyz2, &rot_diffs[3 * r]);
      if (status != TRIC_OK) {
        free(rot_diffs);
        return status;
      }
    }
  }

  for (int i = 0; i < pset->nprims; ++i) {
    tric_prim *p = &pset->items[i];
    switch (p->type) {
    case TRIC_PRIM_DISTANCE: {
      double d1[3] = {xyz1[3 * p->a + 0] - xyz1[3 * p->b + 0],
                      xyz1[3 * p->a + 1] - xyz1[3 * p->b + 1],
                      xyz1[3 * p->a + 2] - xyz1[3 * p->b + 2]};
      double d2[3] = {xyz2[3 * p->a + 0] - xyz2[3 * p->b + 0],
                      xyz2[3 * p->a + 1] - xyz2[3 * p->b + 1],
                      xyz2[3 * p->a + 2] - xyz2[3 * p->b + 2]};
      diff[i] = tric_vec3_norm(d1) - tric_vec3_norm(d2);
      break;
    }
    case TRIC_PRIM_ANGLE:
      diff[i] = angle_value(xyz1, p->a, p->b, p->c) -
                angle_value(xyz2, p->a, p->b, p->c);
      break;
    case TRIC_PRIM_LINEAR_ANGLE:
      diff[i] = linear_angle_value(p, xyz1) - linear_angle_value(p, xyz2);
      break;
    case TRIC_PRIM_OUT_OF_PLANE:
    case TRIC_PRIM_DIHEDRAL: {
      double d = torsion_value(xyz1, p->a, p->b, p->c, p->d) -
                 torsion_value(xyz2, p->a, p->b, p->c, p->d);
      double plus = d + 2.0 * TRIC_PI;
      double minus = d - 2.0 * TRIC_PI;
      if (fabs(d) > fabs(plus))
        d = plus;
      if (fabs(d) > fabs(minus))
        d = minus;
      diff[i] = d;
      break;
    }
    case TRIC_PRIM_CART_X:
    case TRIC_PRIM_CART_Y:
    case TRIC_PRIM_CART_Z:
      diff[i] = (xyz1[3 * p->a + p->axis] - xyz2[3 * p->a + p->axis]) * p->w;
      break;
    case TRIC_PRIM_TRANS_X:
    case TRIC_PRIM_TRANS_Y:
    case TRIC_PRIM_TRANS_Z: {
      const tric_fragment *fr = &pset->frags[p->a];
      double s = 0.0;
      for (int k = 0; k < fr->natoms; ++k) {
        int a = fr->atoms[k];
        s += xyz1[3 * a + p->axis] - xyz2[3 * a + p->axis];
      }
      diff[i] = s * p->w;
      break;
    }
    case TRIC_PRIM_ROT_A:
    case TRIC_PRIM_ROT_B:
    case TRIC_PRIM_ROT_C:
      diff[i] = rot_diffs[3 * p->rot_idx + p->axis] * p->w;
      break;
    }
  }
  free(rot_diffs);
  return TRIC_OK;
}

static void fill_prim_row(tric_prim_set *pset, tric_prim *p, const double *xyz,
                          double **rot_derivs, const int *atom_to_local,
                          int row, int ldb, double *bmat) {
/* Helper macro to map global atom index to column offset */
#define SET_B(ATOM, AX, VAL)                                                   \
  do {                                                                         \
    int _loc = atom_to_local ? atom_to_local[(ATOM)] : (ATOM);                 \
    bmat[(size_t)row + (size_t)(3 * _loc + (AX)) * (size_t)ldb] = (VAL);       \
  } while (0)

  switch (p->type) {
  case TRIC_PRIM_DISTANCE: {
    double v[3] = {xyz[3 * p->a + 0] - xyz[3 * p->b + 0],
                   xyz[3 * p->a + 1] - xyz[3 * p->b + 1],
                   xyz[3 * p->a + 2] - xyz[3 * p->b + 2]};
    double n = tric_vec3_norm(v);
    if (n >= TRIC_GEOM_EPS) {
      for (int k = 0; k < 3; ++k) {
        SET_B(p->a, k, v[k] / n);
        SET_B(p->b, k, -v[k] / n);
      }
    }
    break;
  }
  case TRIC_PRIM_ANGLE: {
    double dm[3], do_[3], dn[3];
    angle_deriv(xyz, p->a, p->b, p->c, dm, do_, dn);
    for (int k = 0; k < 3; ++k) {
      SET_B(p->a, k, dm[k]);
      SET_B(p->b, k, do_[k]);
      SET_B(p->c, k, dn[k]);
    }
    break;
  }
  case TRIC_PRIM_LINEAR_ANGLE: {
    double da[3], db[3], dc[3];
    linear_angle_deriv(p, xyz, da, db, dc);
    for (int k = 0; k < 3; ++k) {
      SET_B(p->a, k, da[k]);
      SET_B(p->b, k, db[k]);
      SET_B(p->c, k, dc[k]);
    }
    break;
  }
  case TRIC_PRIM_OUT_OF_PLANE:
  case TRIC_PRIM_DIHEDRAL: {
    double dm[3], do_[3], dp[3], dn[3];
    torsion_deriv(xyz, p->a, p->b, p->c, p->d, dm, do_, dp, dn);
    for (int k = 0; k < 3; ++k) {
      SET_B(p->a, k, dm[k]);
      SET_B(p->b, k, do_[k]);
      SET_B(p->c, k, dp[k]);
      SET_B(p->d, k, dn[k]);
    }
    break;
  }
  case TRIC_PRIM_CART_X:
  case TRIC_PRIM_CART_Y:
  case TRIC_PRIM_CART_Z:
    SET_B(p->a, p->axis, p->w);
    break;
  case TRIC_PRIM_TRANS_X:
  case TRIC_PRIM_TRANS_Y:
  case TRIC_PRIM_TRANS_Z: {
    const tric_fragment *fr = &pset->frags[p->a];
    for (int k = 0; k < fr->natoms; ++k) {
      SET_B(fr->atoms[k], p->axis, p->w);
    }
    break;
  }
  case TRIC_PRIM_ROT_A:
  case TRIC_PRIM_ROT_B:
  case TRIC_PRIM_ROT_C: {
    const tric_rotator *rot = &pset->rotators[p->rot_idx];
    const double *rd = rot_derivs[p->rot_idx];
    for (int k = 0; k < rot->natoms; ++k) {
      int atom = rot->atoms[k];
      for (int ax = 0; ax < 3; ++ax) {
        SET_B(atom, ax, rd[(k * 3 + ax) * 3 + p->axis] * p->w);
      }
    }
    break;
  }
  }
#undef SET_B
}

int tric_prim_set_wilson_b(tric_prim_set *pset, const double *xyz,
                           double *bmat) {
  int np = pset->nprims;
  int nc = 3 * pset->natoms;
  memset(bmat, 0, (size_t)np * (size_t)nc * sizeof(double));

  double **rot_derivs = NULL;
  if (pset->nrotators > 0) {
    rot_derivs = (double **)calloc((size_t)pset->nrotators, sizeof(double *));
    if (!rot_derivs)
      return TRIC_ERR_ALLOC;
    for (int r = 0; r < pset->nrotators; ++r) {
      int na = pset->rotators[r].natoms;
      rot_derivs[r] = (double *)malloc((size_t)na * 9 * sizeof(double));
      if (!rot_derivs[r]) {
        for (int k = 0; k < r; ++k)
          free(rot_derivs[k]);
        free(rot_derivs);
        return TRIC_ERR_ALLOC;
      }
      int st = tric_rotator_derivative(&pset->rotators[r], xyz, rot_derivs[r]);
      if (st != TRIC_OK) {
        for (int k = 0; k <= r; ++k)
          free(rot_derivs[k]);
        free(rot_derivs);
        return st;
      }
    }
  }

  for (int i = 0; i < np; ++i) {
    fill_prim_row(pset, &pset->items[i], xyz, rot_derivs, NULL, i, np, bmat);
  }

  if (rot_derivs) {
    for (int r = 0; r < pset->nrotators; ++r)
      free(rot_derivs[r]);
    free(rot_derivs);
  }
  return TRIC_OK;
}

int tric_prim_set_block_wilson_b(tric_prim_set *pset, const double *xyz,
                                 int n_p, const int *prim_indices, int n_a,
                                 const int *atom_indices,
                                 const int *atom_to_local, double *bmat) {
  (void)atom_indices;
  memset(bmat, 0, (size_t)n_p * (size_t)(3 * n_a) * sizeof(double));

  /* Compute only the rotators referenced in this block */
  double **rot_derivs = NULL;
  if (pset->nrotators > 0) {
    rot_derivs = (double **)calloc((size_t)pset->nrotators, sizeof(double *));
    if (!rot_derivs)
      return TRIC_ERR_ALLOC;
    for (int row = 0; row < n_p; ++row) {
      const tric_prim *p = &pset->items[prim_indices[row]];
      if (p->type >= TRIC_PRIM_ROT_A && p->type <= TRIC_PRIM_ROT_C) {
        int r = p->rot_idx;
        if (!rot_derivs[r]) {
          int na = pset->rotators[r].natoms;
          rot_derivs[r] = (double *)malloc((size_t)na * 9 * sizeof(double));
          if (!rot_derivs[r]) {
            for (int k = 0; k < pset->nrotators; ++k)
              free(rot_derivs[k]);
            free(rot_derivs);
            return TRIC_ERR_ALLOC;
          }
          int st =
              tric_rotator_derivative(&pset->rotators[r], xyz, rot_derivs[r]);
          if (st != TRIC_OK) {
            for (int k = 0; k < pset->nrotators; ++k)
              free(rot_derivs[k]);
            free(rot_derivs);
            return st;
          }
        }
      }
    }
  }

  for (int row = 0; row < n_p; ++row) {
    fill_prim_row(pset, &pset->items[prim_indices[row]], xyz, rot_derivs,
                  atom_to_local, row, n_p, bmat);
  }

  if (rot_derivs) {
    for (int r = 0; r < pset->nrotators; ++r)
      free(rot_derivs[r]);
    free(rot_derivs);
  }
  return TRIC_OK;
}

static bool geom_is_covalent(const int *z, const double *xyz_bohr, int a,
                             int b) {
  double d[3] = {xyz_bohr[3 * a + 0] - xyz_bohr[3 * b + 0],
                 xyz_bohr[3 * a + 1] - xyz_bohr[3 * b + 1],
                 xyz_bohr[3 * a + 2] - xyz_bohr[3 * b + 2]};
  double dist = tric_vec3_norm(d);
  double rcov = tric_geom_covalent_radius_bohr(z[a]) +
                tric_geom_covalent_radius_bohr(z[b]);
  if (rcov <= 0.0)
    return false;
  return (dist / rcov) < 1.2;
}

int tric_prim_set_guess_hessian_diag(const tric_prim_set *pset, const int *z,
                                     const double *xyz, double *hdiag) {
  for (int i = 0; i < pset->nprims; ++i) {
    const tric_prim *p = &pset->items[i];
    switch (p->type) {
    case TRIC_PRIM_DISTANCE: {
      double d[3] = {xyz[3 * p->a + 0] - xyz[3 * p->b + 0],
                     xyz[3 * p->a + 1] - xyz[3 * p->b + 1],
                     xyz[3 * p->a + 2] - xyz[3 * p->b + 2]};
      double r = tric_vec3_norm(d);
      int e1 = (z[p->a] < z[p->b]) ? z[p->a] : z[p->b];
      int e2 = (z[p->a] < z[p->b]) ? z[p->b] : z[p->a];
      double slope;
      if (e1 < 3) {
        slope = (e2 < 3) ? -0.244 : ((e2 < 11) ? 0.352 : 0.660);
      } else if (e1 < 11) {
        slope = (e2 < 11) ? 1.085 : 1.522;
      } else {
        slope = 2.068;
      }
      if (geom_is_covalent(z, xyz, p->a, p->b)) {
        double denom = r - slope;
        if (denom <= 1.0e-3)
          denom = 1.0e-3;
        hdiag[i] = 1.734 / (denom * denom * denom);
      } else {
        hdiag[i] = 0.1;
      }
      break;
    }
    case TRIC_PRIM_ANGLE:
    case TRIC_PRIM_LINEAR_ANGLE: {
      int m = z[p->a];
      if (z[p->b] < m)
        m = z[p->b];
      if (z[p->c] < m)
        m = z[p->c];
      double stiff = (m < 3) ? 0.160 : 0.250;
      if (geom_is_covalent(z, xyz, p->a, p->b) &&
          geom_is_covalent(z, xyz, p->b, p->c)) {
        hdiag[i] = stiff;
      } else {
        hdiag[i] = 0.1;
      }
      break;
    }
    case TRIC_PRIM_DIHEDRAL:
      hdiag[i] = 0.023;
      break;
    case TRIC_PRIM_OUT_OF_PLANE:
      if (geom_is_covalent(z, xyz, p->a, p->b) &&
          geom_is_covalent(z, xyz, p->a, p->c) &&
          geom_is_covalent(z, xyz, p->a, p->d)) {
        hdiag[i] = 0.045;
      } else {
        hdiag[i] = 0.023;
      }
      break;
    default:
      /* Cartesian, Translation, Rotation */
      hdiag[i] = 0.05;
      break;
    }
  }
  return TRIC_OK;
}
