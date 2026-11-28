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

/* ASE covalent_radii (Angstrom) for Z = 0..118 */
static const double ASE_COVALENT_RADII_ANG[119] = {
    0.20, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66,
    1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53,
    1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20,
    1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45,
    1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03,
    2.01, 1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87,
    1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48,
    1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80,
    1.69, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00,
    2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00, 2.00};

/* geomeTRIC covalent radii (Angstrom) for Z = 1..96 (index Z-1) */
static const double GEOM_COVALENT_RADII_ANG[96] = {
    0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 0.00, 1.41,
    1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39,
    1.61, 1.52, 1.50, 1.24, 1.32, 1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16,
    2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44,
    1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01,
    1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75,
    1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32, 1.45, 1.46, 1.48, 1.40,
    1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69};

double tric_ase_covalent_radius_bohr(int z) {
  if (z < 0 || z > 118)
    return 0.0;
  return ASE_COVALENT_RADII_ANG[z] * TRIC_ANG2BOHR;
}

double tric_geom_covalent_radius_bohr(int z) {
  if (z >= 1 && z <= 96) {
    return GEOM_COVALENT_RADII_ANG[z - 1] * TRIC_ANG2BOHR;
  }
  return tric_ase_covalent_radius_bohr(z);
}

/* LLL reduction of k (1..3) 3D lattice vectors stored as columns of basis (3 x
 * k) */
static void lll_reduce(int k, double basis[9]) {
  if (k <= 1)
    return;
  double delta = 0.99;
  for (int iter = 0; iter < 64; ++iter) {
    double bstar[9];
    double mu[9];
    double norm2[3];
    memset(mu, 0, sizeof(mu));
    for (int i = 0; i < k; ++i) {
      for (int r = 0; r < 3; ++r)
        bstar[r + 3 * i] = basis[r + 3 * i];
      for (int j = 0; j < i; ++j) {
        double d = tric_vec3_dot(&basis[3 * i], &bstar[3 * j]);
        mu[i + 3 * j] = (norm2[j] > 1.0e-30) ? (d / norm2[j]) : 0.0;
        for (int r = 0; r < 3; ++r) {
          bstar[r + 3 * i] -= mu[i + 3 * j] * bstar[r + 3 * j];
        }
      }
      norm2[i] = tric_vec3_dot(&bstar[3 * i], &bstar[3 * i]);
    }

    /* Size reduction */
    bool changed = false;
    for (int i = 1; i < k; ++i) {
      for (int j = i - 1; j >= 0; --j) {
        double m = round(mu[i + 3 * j]);
        if (m != 0.0) {
          for (int r = 0; r < 3; ++r) {
            basis[r + 3 * i] -= m * basis[r + 3 * j];
          }
          for (int l = 0; l < j; ++l) {
            mu[i + 3 * l] -= m * mu[j + 3 * l];
          }
          mu[i + 3 * j] -= m;
          changed = true;
        }
      }
    }
    if (changed)
      continue;

    /* Lovasz condition */
    bool swapped = false;
    for (int i = 1; i < k; ++i) {
      double lhs =
          norm2[i] + mu[i + 3 * (i - 1)] * mu[i + 3 * (i - 1)] * norm2[i - 1];
      if (lhs < delta * norm2[i - 1]) {
        for (int r = 0; r < 3; ++r) {
          double tmp = basis[r + 3 * i];
          basis[r + 3 * i] = basis[r + 3 * (i - 1)];
          basis[r + 3 * (i - 1)] = tmp;
        }
        swapped = true;
        break;
      }
    }
    if (!swapped)
      break;
  }
}

int tric_cell_ctx_init(tric_cell_ctx *ctx, const double hmat[9],
                       const int pbc[3]) {
  memset(ctx, 0, sizeof(*ctx));
  memcpy(ctx->hmat, hmat, 9 * sizeof(double));
  ctx->n_periodic = 0;
  for (int d = 0; d < 3; ++d) {
    ctx->pbc[d] = (pbc[d] != 0) ? 1 : 0;
    if (ctx->pbc[d]) {
      ctx->periodic_axes[ctx->n_periodic++] = d;
    }
  }

  double det = tric_mat3_det(hmat);
  if (ctx->n_periodic > 0) {
    if (!isfinite(det) || fabs(det) < TRIC_GEOM_EPS) {
      return TRIC_ERR_INVALID_INPUT;
    }
    if (tric_mat3_inv(hmat, ctx->hinv) != TRIC_OK) {
      return TRIC_ERR_INVALID_INPUT;
    }
  } else if (isfinite(det) && fabs(det) >= TRIC_GEOM_EPS) {
    tric_mat3_inv(hmat, ctx->hinv);
  }

  if (ctx->n_periodic > 0) {
    int k = ctx->n_periodic;
    for (int i = 0; i < k; ++i) {
      int ax = ctx->periodic_axes[i];
      for (int r = 0; r < 3; ++r) {
        ctx->red_basis[r + 3 * i] = hmat[r + 3 * ax];
      }
    }
    lll_reduce(k, ctx->red_basis);

    /* Compute inverse of k x k Gram matrix G = B^T B */
    double g[9];
    memset(g, 0, sizeof(g));
    for (int j = 0; j < k; ++j) {
      for (int i = 0; i < k; ++i) {
        g[i + 3 * j] =
            tric_vec3_dot(&ctx->red_basis[3 * i], &ctx->red_basis[3 * j]);
      }
    }
    if (k == 1) {
      if (g[0] <= TRIC_GEOM_EPS)
        return TRIC_ERR_INVALID_INPUT;
      ctx->red_gram_inv[0] = 1.0 / g[0];
    } else if (k == 2) {
      double gd = g[0] * g[4] - g[1] * g[3];
      if (fabs(gd) <= TRIC_GEOM_EPS)
        return TRIC_ERR_INVALID_INPUT;
      ctx->red_gram_inv[0] = g[4] / gd;
      ctx->red_gram_inv[1] = -g[1] / gd;
      ctx->red_gram_inv[3] = -g[3] / gd;
      ctx->red_gram_inv[4] = g[0] / gd;
    } else {
      if (tric_mat3_inv(g, ctx->red_gram_inv) != TRIC_OK) {
        return TRIC_ERR_INVALID_INPUT;
      }
    }

    if (k == 3) {
      /* Compute half minimum perpendicular plane spacing squared */
      double min_d2 = 1.0e300;
      for (int r = 0; r < 3; ++r) {
        /* Row r of hinv is reciprocal lattice vector b*_r */
        double b0 = ctx->hinv[r + 0];
        double b1 = ctx->hinv[r + 3];
        double b2 = ctx->hinv[r + 6];
        double bnorm2 = b0 * b0 + b1 * b1 + b2 * b2;
        if (bnorm2 > 0.0) {
          double half_d2 = 0.25 / bnorm2;
          if (half_d2 < min_d2)
            min_d2 = half_d2;
        }
      }
      ctx->inscribed_r2 = min_d2 * (1.0 - 1.0e-10);
    } else {
      ctx->inscribed_r2 = 0.0;
    }
  }
  return TRIC_OK;
}

void tric_mic_vec(const tric_cell_ctx *ctx, const double v[3], double out[3]) {
  if (ctx->n_periodic == 0) {
    out[0] = v[0];
    out[1] = v[1];
    out[2] = v[2];
    return;
  }

  /* Fast fractional wrapping */
  double s[3];
  tric_mat3_mul_vec(ctx->hinv, v, s);
  for (int d = 0; d < 3; ++d) {
    if (ctx->pbc[d]) {
      s[d] -= round(s[d]);
    }
  }
  double v0[3];
  tric_mat3_mul_vec(ctx->hmat, s, v0);
  double v0_n2 = tric_vec3_dot(v0, v0);
  if (ctx->n_periodic == 3 && v0_n2 < ctx->inscribed_r2) {
    out[0] = v0[0];
    out[1] = v0[1];
    out[2] = v0[2];
    return;
  }

  /* Project onto LLL-reduced periodic sublattice basis and search {-1, 0, 1}^k
   */
  int k = ctx->n_periodic;
  double rhs[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < k; ++i) {
    rhs[i] = tric_vec3_dot(&ctx->red_basis[3 * i], v0);
  }
  double coeff[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < k; ++i) {
    double c = 0.0;
    for (int j = 0; j < k; ++j) {
      c += ctx->red_gram_inv[i + 3 * j] * rhs[j];
    }
    coeff[i] = round(c);
  }
  double base[3] = {v0[0], v0[1], v0[2]};
  for (int i = 0; i < k; ++i) {
    base[0] -= coeff[i] * ctx->red_basis[0 + 3 * i];
    base[1] -= coeff[i] * ctx->red_basis[1 + 3 * i];
    base[2] -= coeff[i] * ctx->red_basis[2 + 3 * i];
  }

  double best[3] = {base[0], base[1], base[2]};
  double best_n2 = tric_vec3_dot(base, base);
  if (v0_n2 < best_n2) {
    best[0] = v0[0];
    best[1] = v0[1];
    best[2] = v0[2];
    best_n2 = v0_n2;
  }

  int lo0 = (k >= 1) ? -1 : 0, hi0 = (k >= 1) ? 1 : 0;
  int lo1 = (k >= 2) ? -1 : 0, hi1 = (k >= 2) ? 1 : 0;
  int lo2 = (k >= 3) ? -1 : 0, hi2 = (k >= 3) ? 1 : 0;

  for (int d0 = lo0; d0 <= hi0; ++d0) {
    double t0[3] = {base[0] - d0 * ctx->red_basis[0],
                    base[1] - d0 * ctx->red_basis[1],
                    base[2] - d0 * ctx->red_basis[2]};
    for (int d1 = lo1; d1 <= hi1; ++d1) {
      double t1[3] = {t0[0] - d1 * ctx->red_basis[3],
                      t0[1] - d1 * ctx->red_basis[4],
                      t0[2] - d1 * ctx->red_basis[5]};
      for (int d2 = lo2; d2 <= hi2; ++d2) {
        double cand[3] = {t1[0] - d2 * ctx->red_basis[6],
                          t1[1] - d2 * ctx->red_basis[7],
                          t1[2] - d2 * ctx->red_basis[8]};
        double n2 = tric_vec3_dot(cand, cand);
        if (n2 < best_n2) {
          best_n2 = n2;
          best[0] = cand[0];
          best[1] = cand[1];
          best[2] = cand[2];
        }
      }
    }
  }
  out[0] = best[0];
  out[1] = best[1];
  out[2] = best[2];
}

void tric_mic_array(const tric_cell_ctx *ctx, int natoms, const double *v,
                    double *out) {
  if (ctx->n_periodic == 0) {
    if (out != v) {
      memcpy(out, v, (size_t)natoms * 3 * sizeof(double));
    }
    return;
  }
  for (int i = 0; i < natoms; ++i) {
    tric_mic_vec(ctx, &v[3 * i], &out[3 * i]);
  }
}

static int cmp_int(const void *a, const void *b) {
  int ia = *(const int *)a;
  int ib = *(const int *)b;
  return (ia > ib) - (ia < ib);
}

static int build_covalent_graph(tric_graph *g, int natoms, const int *z,
                                const double *xyz, const tric_cell_ctx *cell,
                                double bond_scale, int npair_cutoffs,
                                const int *pair_elements,
                                const double *pair_cutoffs) {
  memset(g, 0, sizeof(*g));
  g->natoms = natoms;

  /* Precompute per-element radii in bohr */
  double *radii = (double *)malloc((size_t)natoms * sizeof(double));
  if (!radii)
    return TRIC_ERR_ALLOC;
  for (int i = 0; i < natoms; ++i) {
    radii[i] = tric_ase_covalent_radius_bohr(z[i]);
  }

  int cap = (natoms > 4) ? (natoms * 4) : 16;
  int *eu = (int *)malloc((size_t)cap * sizeof(int));
  int *ev = (int *)malloc((size_t)cap * sizeof(int));
  int *deg = (int *)calloc((size_t)natoms, sizeof(int));
  if (!eu || !ev || !deg) {
    free(radii);
    free(eu);
    free(ev);
    free(deg);
    return TRIC_ERR_ALLOC;
  }

  int nedges = 0;
  for (int i = 0; i < natoms; ++i) {
    for (int j = i + 1; j < natoms; ++j) {
      double cutoff = bond_scale * (radii[i] + radii[j]);
      for (int p = 0; p < npair_cutoffs; ++p) {
        int za = pair_elements[2 * p + 0];
        int zb = pair_elements[2 * p + 1];
        if ((z[i] == za && z[j] == zb) || (z[i] == zb && z[j] == za)) {
          cutoff = pair_cutoffs[p];
        }
      }
      if (cutoff <= 0.0)
        continue;
      double diff[3] = {xyz[3 * i + 0] - xyz[3 * j + 0],
                        xyz[3 * i + 1] - xyz[3 * j + 1],
                        xyz[3 * i + 2] - xyz[3 * j + 2]};
      double mic[3];
      tric_mic_vec(cell, diff, mic);
      double dist2 = tric_vec3_dot(mic, mic);
      if (dist2 <= cutoff * cutoff) {
        if (nedges == cap) {
          int new_cap = cap * 2;
          int *nu = (int *)realloc(eu, (size_t)new_cap * sizeof(int));
          int *nv = (int *)realloc(ev, (size_t)new_cap * sizeof(int));
          if (!nu || !nv) {
            free(nu ? nu : eu);
            free(nv ? nv : ev);
            free(radii);
            free(deg);
            return TRIC_ERR_ALLOC;
          }
          eu = nu;
          ev = nv;
          cap = new_cap;
        }
        eu[nedges] = i;
        ev[nedges] = j;
        deg[i]++;
        deg[j]++;
        nedges++;
      }
    }
  }
  free(radii);

  int *adj_offset = (int *)malloc((size_t)(natoms + 1) * sizeof(int));
  int *adj_list = (int *)malloc((size_t)(nedges * 2 + 1) * sizeof(int));
  int *cursor = (int *)malloc((size_t)natoms * sizeof(int));
  if (!adj_offset || !adj_list || !cursor) {
    free(eu);
    free(ev);
    free(deg);
    free(adj_offset);
    free(adj_list);
    free(cursor);
    return TRIC_ERR_ALLOC;
  }

  adj_offset[0] = 0;
  for (int i = 0; i < natoms; ++i) {
    cursor[i] = adj_offset[i];
    adj_offset[i + 1] = adj_offset[i] + deg[i];
  }
  for (int e = 0; e < nedges; ++e) {
    int u = eu[e], v = ev[e];
    adj_list[cursor[u]++] = v;
    adj_list[cursor[v]++] = u;
  }
  for (int i = 0; i < natoms; ++i) {
    int start = adj_offset[i];
    int cnt = adj_offset[i + 1] - start;
    if (cnt > 1) {
      qsort(&adj_list[start], (size_t)cnt, sizeof(int), cmp_int);
    }
  }
  free(deg);
  free(cursor);

  g->nedges = nedges;
  g->edge_u = eu;
  g->edge_v = ev;
  g->adj_offset = adj_offset;
  g->adj_list = adj_list;
  return TRIC_OK;
}

static int unwrap_graph_and_check_winding(const tric_graph *g,
                                          const double *xyz,
                                          const tric_cell_ctx *cell,
                                          double *out_ref) {
  int n = g->natoms;
  unsigned char *visited = (unsigned char *)calloc((size_t)n, 1);
  int *queue = (int *)malloc((size_t)n * sizeof(int));
  if (!visited || !queue) {
    free(visited);
    free(queue);
    return TRIC_ERR_ALLOC;
  }

  /* Anchor atom 0 stays at xyz[0] */
  out_ref[0] = xyz[0];
  out_ref[1] = xyz[1];
  out_ref[2] = xyz[2];

  for (int root = 0; root < n; ++root) {
    if (visited[root])
      continue;
    visited[root] = 1;
    if (root != 0) {
      double diff[3] = {xyz[3 * root + 0] - xyz[0], xyz[3 * root + 1] - xyz[1],
                        xyz[3 * root + 2] - xyz[2]};
      double mic[3];
      tric_mic_vec(cell, diff, mic);
      out_ref[3 * root + 0] = out_ref[0] + mic[0];
      out_ref[3 * root + 1] = out_ref[1] + mic[1];
      out_ref[3 * root + 2] = out_ref[2] + mic[2];
    }
    int head = 0, tail = 0;
    queue[tail++] = root;
    while (head < tail) {
      int u = queue[head++];
      for (int k = g->adj_offset[u]; k < g->adj_offset[u + 1]; ++k) {
        int v = g->adj_list[k];
        if (visited[v])
          continue;
        visited[v] = 1;
        double diff[3] = {xyz[3 * v + 0] - xyz[3 * u + 0],
                          xyz[3 * v + 1] - xyz[3 * u + 1],
                          xyz[3 * v + 2] - xyz[3 * u + 2]};
        double mic[3];
        tric_mic_vec(cell, diff, mic);
        out_ref[3 * v + 0] = out_ref[3 * u + 0] + mic[0];
        out_ref[3 * v + 1] = out_ref[3 * u + 1] + mic[1];
        out_ref[3 * v + 2] = out_ref[3 * u + 2] + mic[2];
        queue[tail++] = v;
      }
    }
  }
  free(visited);
  free(queue);

  /* Validate zero periodic winding across every covalent bond */
  double tol = 1.0e-8 * TRIC_ANG2BOHR;
  for (int e = 0; e < g->nedges; ++e) {
    int u = g->edge_u[e];
    int v = g->edge_v[e];
    double raw[3] = {xyz[3 * v + 0] - xyz[3 * u + 0],
                     xyz[3 * v + 1] - xyz[3 * u + 1],
                     xyz[3 * v + 2] - xyz[3 * u + 2]};
    double expected[3];
    tric_mic_vec(cell, raw, expected);
    double actual[3] = {out_ref[3 * v + 0] - out_ref[3 * u + 0],
                        out_ref[3 * v + 1] - out_ref[3 * u + 1],
                        out_ref[3 * v + 2] - out_ref[3 * u + 2]};
    double d_act = tric_vec3_norm(actual);
    double d_exp = tric_vec3_norm(expected);
    if (fabs(d_act - d_exp) > tol) {
      return TRIC_ERR_INVALID_INPUT;
    }
  }
  return TRIC_OK;
}

static int build_fragments(tric_topology *top, const int *cluster_ids) {
  int n = top->natoms;
  int *pos_ids = (int *)malloc((size_t)n * sizeof(int));
  if (!pos_ids)
    return TRIC_ERR_ALLOC;

  int npos = 0;
  int nzero = 0;
  for (int i = 0; i < n; ++i) {
    int cid = cluster_ids ? cluster_ids[i] : 0;
    if (cid < 0) {
      free(pos_ids);
      return TRIC_ERR_INVALID_INPUT;
    }
    if (cid > 0) {
      pos_ids[npos++] = cid;
    } else {
      nzero++;
    }
  }
  if (npos > 1) {
    qsort(pos_ids, (size_t)npos, sizeof(int), cmp_int);
  }
  int nunique = 0;
  for (int i = 0; i < npos; ++i) {
    if (i == 0 || pos_ids[i] != pos_ids[i - 1]) {
      pos_ids[nunique++] = pos_ids[i];
    }
  }

  int nfrags = nunique + nzero;
  tric_fragment *frags =
      (tric_fragment *)calloc((size_t)nfrags, sizeof(tric_fragment));
  if (!frags) {
    free(pos_ids);
    return TRIC_ERR_ALLOC;
  }

  int fidx = 0;
  for (int g = 0; g < nunique; ++g) {
    int gid = pos_ids[g];
    int cnt = 0;
    for (int i = 0; i < n; ++i) {
      if (cluster_ids[i] == gid)
        cnt++;
    }
    frags[fidx].natoms = cnt;
    frags[fidx].atoms = (int *)malloc((size_t)cnt * sizeof(int));
    if (!frags[fidx].atoms) {
      for (int k = 0; k < fidx; ++k)
        free(frags[k].atoms);
      free(frags);
      free(pos_ids);
      return TRIC_ERR_ALLOC;
    }
    int c = 0;
    for (int i = 0; i < n; ++i) {
      if (cluster_ids[i] == gid)
        frags[fidx].atoms[c++] = i;
    }
    fidx++;
  }
  free(pos_ids);

  for (int i = 0; i < n; ++i) {
    int cid = cluster_ids ? cluster_ids[i] : 0;
    if (cid == 0) {
      frags[fidx].natoms = 1;
      frags[fidx].atoms = (int *)malloc(sizeof(int));
      if (!frags[fidx].atoms) {
        for (int k = 0; k < fidx; ++k)
          free(frags[k].atoms);
        free(frags);
        return TRIC_ERR_ALLOC;
      }
      frags[fidx].atoms[0] = i;
      fidx++;
    }
  }

  /* Validate multi-atom fragments have nonzero radius of gyration */
  for (int f = 0; f < nfrags; ++f) {
    if (frags[f].natoms >= 2) {
      double mean[3] = {0.0, 0.0, 0.0};
      for (int k = 0; k < frags[f].natoms; ++k) {
        int a = frags[f].atoms[k];
        mean[0] += top->reference_x[3 * a + 0];
        mean[1] += top->reference_x[3 * a + 1];
        mean[2] += top->reference_x[3 * a + 2];
      }
      mean[0] /= frags[f].natoms;
      mean[1] /= frags[f].natoms;
      mean[2] /= frags[f].natoms;
      double sum2 = 0.0;
      for (int k = 0; k < frags[f].natoms; ++k) {
        int a = frags[f].atoms[k];
        double dx = top->reference_x[3 * a + 0] - mean[0];
        double dy = top->reference_x[3 * a + 1] - mean[1];
        double dz = top->reference_x[3 * a + 2] - mean[2];
        sum2 += dx * dx + dy * dy + dz * dz;
      }
      if (sum2 <= 0.0) {
        for (int k = 0; k < nfrags; ++k)
          free(frags[k].atoms);
        free(frags);
        return TRIC_ERR_INVALID_INPUT;
      }
    }
  }

  top->nfrags = nfrags;
  top->frags = frags;
  return TRIC_OK;
}

int tric_topology_build(tric_topology *top, int natoms, const int *z,
                        const double *xyz, const double hmat[9],
                        const int pbc[3], const int *cluster_ids,
                        double bond_scale, int npair_cutoffs,
                        const int *pair_elements, const double *pair_cutoffs) {
  memset(top, 0, sizeof(*top));
  top->natoms = natoms;

  int status = tric_cell_ctx_init(&top->cell, hmat, pbc);
  if (status != TRIC_OK)
    return status;

  top->z = (int *)malloc((size_t)natoms * sizeof(int));
  top->reference_x = (double *)malloc((size_t)natoms * 3 * sizeof(double));
  if (!top->z || !top->reference_x) {
    tric_topology_free(top);
    return TRIC_ERR_ALLOC;
  }
  memcpy(top->z, z, (size_t)natoms * sizeof(int));

  status =
      build_covalent_graph(&top->graph, natoms, z, xyz, &top->cell, bond_scale,
                           npair_cutoffs, pair_elements, pair_cutoffs);
  if (status != TRIC_OK) {
    tric_topology_free(top);
    return status;
  }

  status = unwrap_graph_and_check_winding(&top->graph, xyz, &top->cell,
                                          top->reference_x);
  if (status != TRIC_OK) {
    tric_topology_free(top);
    return status;
  }

  status = build_fragments(top, cluster_ids);
  if (status != TRIC_OK) {
    tric_topology_free(top);
    return status;
  }

  return TRIC_OK;
}

void tric_topology_free(tric_topology *top) {
  if (!top)
    return;
  free(top->z);
  free(top->reference_x);
  free(top->graph.edge_u);
  free(top->graph.edge_v);
  free(top->graph.adj_offset);
  free(top->graph.adj_list);
  if (top->frags) {
    for (int f = 0; f < top->nfrags; ++f) {
      free(top->frags[f].atoms);
    }
    free(top->frags);
  }
  memset(top, 0, sizeof(*top));
}

int tric_topology_update_cell(tric_topology *top, const double new_hmat[9]) {
  if (top->cell.n_periodic == 0) {
    memcpy(top->cell.hmat, new_hmat, 9 * sizeof(double));
    return TRIC_OK;
  }
  double max_diff = 0.0;
  for (int i = 0; i < 9; ++i) {
    double d = fabs(top->cell.hmat[i] - new_hmat[i]);
    if (d > max_diff)
      max_diff = d;
  }
  if (max_diff <= 1.0e-12) {
    return TRIC_OK;
  }

  tric_cell_ctx new_ctx;
  int status = tric_cell_ctx_init(&new_ctx, new_hmat, top->cell.pbc);
  if (status != TRIC_OK)
    return status;

  /* Affinely rescale reference_x: s_ref = H_old^{-1} ref_x, ref_x_new = H_new
   * s_ref */
  for (int i = 0; i < top->natoms; ++i) {
    double s[3];
    tric_mat3_mul_vec(top->cell.hinv, &top->reference_x[3 * i], s);
    tric_mat3_mul_vec(new_ctx.hmat, s, &top->reference_x[3 * i]);
  }
  top->cell = new_ctx;
  return TRIC_OK;
}
