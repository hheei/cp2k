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
 * Union-Find for primitive ownership components
 * ========================================================================= */

static int uf_find(int *parent, int x) {
  while (parent[x] != x) {
    parent[x] = parent[parent[x]];
    x = parent[x];
  }
  return x;
}

static void uf_union(int *parent, int a, int b) {
  int ra = uf_find(parent, a);
  int rb = uf_find(parent, b);
  if (ra != rb) {
    if (ra < rb)
      parent[rb] = ra;
    else
      parent[ra] = rb;
  }
}

static int cmp_int_dlc(const void *a, const void *b) {
  int ia = *(const int *)a;
  int ib = *(const int *)b;
  return (ia > ib) - (ia < ib);
}

static void free_dlc_basis(tric_frame *frame) {
  free(frame->vecs);
  frame->vecs = NULL;
  if (frame->blocks) {
    for (int b = 0; b < frame->nblocks; ++b) {
      free(frame->blocks[b].prim_indices);
      free(frame->blocks[b].atom_indices);
      free(frame->blocks[b].vectors);
    }
    free(frame->blocks);
    frame->blocks = NULL;
  }
  frame->nblocks = 0;
  frame->q_size = 0;
  frame->use_block = false;
}

void tric_frame_free(tric_frame *frame) {
  free_dlc_basis(frame);
  tric_prim_set_free(&frame->prims);
  frame->frame_id = 0;
}

/* Partition primitives and atoms into independent ownership components */
static int build_ownership_blocks(tric_transform *tf, int *nblocks_out,
                                  tric_dlc_block **blocks_out) {
  int np = tf->frame.prims.nprims;
  int na = tf->top.natoms;
  if (np <= 0 || na <= 0) {
    *nblocks_out = 0;
    *blocks_out = NULL;
    return TRIC_OK;
  }

  int *parent = (int *)malloc((size_t)np * sizeof(int));
  int *first_owner = (int *)malloc((size_t)na * sizeof(int));
  if (!parent || !first_owner) {
    free(parent);
    free(first_owner);
    return TRIC_ERR_ALLOC;
  }
  for (int i = 0; i < np; ++i)
    parent[i] = i;
  for (int a = 0; a < na; ++a)
    first_owner[a] = -1;

  for (int row = 0; row < np; ++row) {
    const tric_prim *p = &tf->frame.prims.items[row];
    int tmp_atoms[4];
    int cnt = 0;
    const int *alist = NULL;
    switch (p->type) {
    case TRIC_PRIM_DISTANCE:
      tmp_atoms[0] = p->a;
      tmp_atoms[1] = p->b;
      cnt = 2;
      alist = tmp_atoms;
      break;
    case TRIC_PRIM_ANGLE:
    case TRIC_PRIM_LINEAR_ANGLE:
      tmp_atoms[0] = p->a;
      tmp_atoms[1] = p->b;
      tmp_atoms[2] = p->c;
      cnt = 3;
      alist = tmp_atoms;
      break;
    case TRIC_PRIM_OUT_OF_PLANE:
    case TRIC_PRIM_DIHEDRAL:
      tmp_atoms[0] = p->a;
      tmp_atoms[1] = p->b;
      tmp_atoms[2] = p->c;
      tmp_atoms[3] = p->d;
      cnt = 4;
      alist = tmp_atoms;
      break;
    case TRIC_PRIM_CART_X:
    case TRIC_PRIM_CART_Y:
    case TRIC_PRIM_CART_Z:
      tmp_atoms[0] = p->a;
      cnt = 1;
      alist = tmp_atoms;
      break;
    case TRIC_PRIM_TRANS_X:
    case TRIC_PRIM_TRANS_Y:
    case TRIC_PRIM_TRANS_Z:
    case TRIC_PRIM_ROT_A:
    case TRIC_PRIM_ROT_B:
    case TRIC_PRIM_ROT_C:
      alist = tf->top.frags[p->a].atoms;
      cnt = tf->top.frags[p->a].natoms;
      break;
    }
    for (int k = 0; k < cnt; ++k) {
      int atom = alist[k];
      if (first_owner[atom] >= 0) {
        uf_union(parent, first_owner[atom], row);
      } else {
        first_owner[atom] = row;
      }
    }
  }

  /* Map root -> block index in ascending order of smallest primitive index */
  int *root_to_block = (int *)malloc((size_t)np * sizeof(int));
  if (!root_to_block) {
    free(parent);
    free(first_owner);
    return TRIC_ERR_ALLOC;
  }
  for (int i = 0; i < np; ++i)
    root_to_block[i] = -1;
  int nb = 0;
  for (int i = 0; i < np; ++i) {
    int r = uf_find(parent, i);
    if (root_to_block[r] < 0) {
      root_to_block[r] = nb++;
    }
  }

  tric_dlc_block *blocks =
      (tric_dlc_block *)calloc((size_t)nb, sizeof(tric_dlc_block));
  if (!blocks) {
    free(parent);
    free(first_owner);
    free(root_to_block);
    return TRIC_ERR_ALLOC;
  }

  for (int i = 0; i < np; ++i) {
    int b = root_to_block[uf_find(parent, i)];
    blocks[b].n_prims++;
  }
  for (int a = 0; a < na; ++a) {
    if (first_owner[a] >= 0) {
      int b = root_to_block[uf_find(parent, first_owner[a])];
      blocks[b].n_atoms++;
    }
  }

  for (int b = 0; b < nb; ++b) {
    blocks[b].prim_indices =
        (int *)malloc((size_t)blocks[b].n_prims * sizeof(int));
    blocks[b].atom_indices =
        (int *)malloc((size_t)blocks[b].n_atoms * sizeof(int));
    if (!blocks[b].prim_indices || !blocks[b].atom_indices) {
      for (int k = 0; k <= b; ++k) {
        free(blocks[k].prim_indices);
        free(blocks[k].atom_indices);
      }
      free(blocks);
      free(parent);
      free(first_owner);
      free(root_to_block);
      return TRIC_ERR_ALLOC;
    }
    blocks[b].n_prims = 0;
    blocks[b].n_atoms = 0;
  }

  for (int i = 0; i < np; ++i) {
    int b = root_to_block[uf_find(parent, i)];
    blocks[b].prim_indices[blocks[b].n_prims++] = i;
  }
  for (int a = 0; a < na; ++a) {
    if (first_owner[a] >= 0) {
      int b = root_to_block[uf_find(parent, first_owner[a])];
      blocks[b].atom_indices[blocks[b].n_atoms++] = a;
    }
  }
  for (int b = 0; b < nb; ++b) {
    if (blocks[b].n_atoms > 1) {
      qsort(blocks[b].atom_indices, (size_t)blocks[b].n_atoms, sizeof(int),
            cmp_int_dlc);
    }
  }

  free(parent);
  free(first_owner);
  free(root_to_block);
  *nblocks_out = nb;
  *blocks_out = blocks;
  return TRIC_OK;
}

static int build_global_dlc(tric_transform *tf, const double *x_frame) {
  int np = tf->frame.prims.nprims;
  int nc = 3 * tf->top.natoms;
  double *bprim = (double *)malloc((size_t)np * (size_t)nc * sizeof(double));
  double *gmat = (double *)malloc((size_t)np * (size_t)np * sizeof(double));
  double *evals = (double *)malloc((size_t)np * sizeof(double));
  if (!bprim || !gmat || !evals) {
    free(bprim);
    free(gmat);
    free(evals);
    return TRIC_ERR_ALLOC;
  }

  int status = tric_prim_set_wilson_b(&tf->frame.prims, x_frame, bprim);
  if (status == TRIC_OK) {
    tric_dgemm_nt(np, np, nc, 1.0, bprim, np, bprim, np, 0.0, gmat, np);
    status = tric_dsyev_asc(np, gmat, evals);
  }
  free(bprim);
  if (status != TRIC_OK) {
    free(gmat);
    free(evals);
    return status;
  }

  int q_size = 0;
  for (int i = 0; i < np; ++i) {
    if (fabs(evals[i]) > TRIC_DLC_EIG_TOL)
      q_size++;
  }
  if (q_size <= 0) {
    free(gmat);
    free(evals);
    return TRIC_ERR_NUMERICAL;
  }

  double *vecs = (double *)malloc((size_t)np * (size_t)q_size * sizeof(double));
  if (!vecs) {
    free(gmat);
    free(evals);
    return TRIC_ERR_ALLOC;
  }
  int col = 0;
  for (int i = 0; i < np; ++i) {
    if (fabs(evals[i]) > TRIC_DLC_EIG_TOL) {
      memcpy(&vecs[(size_t)col * (size_t)np], &gmat[(size_t)i * (size_t)np],
             (size_t)np * sizeof(double));
      col++;
    }
  }
  free(gmat);
  free(evals);

  tf->frame.vecs = vecs;
  tf->frame.q_size = q_size;
  tf->frame.use_block = false;
  return TRIC_OK;
}

static int build_block_dlc(tric_transform *tf, const double *x_frame, int nb,
                           tric_dlc_block *blocks) {
  int q_cursor = 0;
  for (int b = 0; b < nb; ++b) {
    tric_dlc_block *blk = &blocks[b];
    int np = blk->n_prims;
    int nc = 3 * blk->n_atoms;
    for (int k = 0; k < blk->n_atoms; ++k) {
      tf->atom_to_local[blk->atom_indices[k]] = k;
    }
    double *bprim = (double *)malloc((size_t)np * (size_t)nc * sizeof(double));
    double *gmat = (double *)malloc((size_t)np * (size_t)np * sizeof(double));
    double *evals = (double *)malloc((size_t)np * sizeof(double));
    if (!bprim || !gmat || !evals) {
      free(bprim);
      free(gmat);
      free(evals);
      return TRIC_ERR_ALLOC;
    }
    int status = tric_prim_set_block_wilson_b(
        &tf->frame.prims, x_frame, np, blk->prim_indices, blk->n_atoms,
        blk->atom_indices, tf->atom_to_local, bprim);
    if (status == TRIC_OK) {
      tric_dgemm_nt(np, np, nc, 1.0, bprim, np, bprim, np, 0.0, gmat, np);
      status = tric_dsyev_asc(np, gmat, evals);
    }
    free(bprim);
    if (status != TRIC_OK) {
      free(gmat);
      free(evals);
      return status;
    }

    int qb = 0;
    for (int i = 0; i < np; ++i) {
      if (fabs(evals[i]) > TRIC_DLC_EIG_TOL)
        qb++;
    }
    if (qb <= 0) {
      free(gmat);
      free(evals);
      return TRIC_ERR_NUMERICAL;
    }
    blk->vectors = (double *)malloc((size_t)np * (size_t)qb * sizeof(double));
    if (!blk->vectors) {
      free(gmat);
      free(evals);
      return TRIC_ERR_ALLOC;
    }
    int col = 0;
    for (int i = 0; i < np; ++i) {
      if (fabs(evals[i]) > TRIC_DLC_EIG_TOL) {
        memcpy(&blk->vectors[(size_t)col * (size_t)np],
               &gmat[(size_t)i * (size_t)np], (size_t)np * sizeof(double));
        col++;
      }
    }
    free(gmat);
    free(evals);
    blk->q_size = qb;
    blk->q_offset = q_cursor;
    q_cursor += qb;
  }

  tf->frame.nblocks = nb;
  tf->frame.blocks = blocks;
  tf->frame.q_size = q_cursor;
  tf->frame.use_block = true;
  return TRIC_OK;
}

static int build_dlc_for_mode(tric_transform *tf, const double *x_frame) {
  if (tf->coordinate_mode == TRIC_COORD_GLOBAL) {
    return build_global_dlc(tf, x_frame);
  }

  int nb = 0;
  tric_dlc_block *blocks = NULL;
  int status = build_ownership_blocks(tf, &nb, &blocks);
  if (status != TRIC_OK)
    return status;

  if (nb < 2) {
    /* Single connected component: use global DLC */
    for (int b = 0; b < nb; ++b) {
      free(blocks[b].prim_indices);
      free(blocks[b].atom_indices);
    }
    free(blocks);
    return build_global_dlc(tf, x_frame);
  }

  status = build_block_dlc(tf, x_frame, nb, blocks);
  if (status != TRIC_OK) {
    for (int b = 0; b < nb; ++b) {
      free(blocks[b].prim_indices);
      free(blocks[b].atom_indices);
      free(blocks[b].vectors);
    }
    free(blocks);
    return status;
  }

  if (tf->coordinate_mode == TRIC_COORD_AUTO &&
      tf->frame.q_size < TRIC_BLOCK_AUTO_Q_SIZE) {
    /* Auto mode uses global DLC for small frames (< 512 DLCs) */
    free_dlc_basis(&tf->frame);
    return build_global_dlc(tf, x_frame);
  }
  return TRIC_OK;
}

int tric_transform_init(tric_transform *tf, int natoms, const int *z,
                        const double *xyz, const double hmat[9],
                        const int pbc[3], const int *cluster_ids,
                        double bond_scale, int npair_cutoffs,
                        const int *pair_elements, const double *pair_cutoffs,
                        int coordinate_mode) {
  memset(tf, 0, sizeof(*tf));
  tf->coordinate_mode = coordinate_mode;

  int status = tric_topology_build(&tf->top, natoms, z, xyz, hmat, pbc,
                                   cluster_ids, bond_scale, npair_cutoffs,
                                   pair_elements, pair_cutoffs);
  if (status != TRIC_OK)
    return status;

  tf->atom_to_local = (int *)malloc((size_t)natoms * sizeof(int));
  if (!tf->atom_to_local) {
    tric_transform_free(tf);
    return TRIC_ERR_ALLOC;
  }

  status = tric_prim_set_build(&tf->frame.prims, &tf->top);
  if (status != TRIC_OK) {
    tric_transform_free(tf);
    return status;
  }

  status = build_dlc_for_mode(tf, tf->top.reference_x);
  if (status != TRIC_OK) {
    tric_transform_free(tf);
    return status;
  }
  tf->frame.frame_id = 0;
  return TRIC_OK;
}

void tric_transform_free(tric_transform *tf) {
  if (!tf)
    return;
  tric_frame_free(&tf->frame);
  free(tf->atom_to_local);
  tric_topology_free(&tf->top);
  memset(tf, 0, sizeof(*tf));
}

int tric_transform_update_cell(tric_transform *tf, const double new_hmat[9]) {
  return tric_topology_update_cell(&tf->top, new_hmat);
}

void tric_transform_frame_xyz(const tric_transform *tf, const double *x,
                              double *x_frame) {
  int n = tf->top.natoms;
  if (tf->top.cell.n_periodic == 0) {
    memcpy(x_frame, x, (size_t)n * 3 * sizeof(double));
    return;
  }
  for (int i = 0; i < n; ++i) {
    double diff[3] = {x[3 * i + 0] - tf->top.reference_x[3 * i + 0],
                      x[3 * i + 1] - tf->top.reference_x[3 * i + 1],
                      x[3 * i + 2] - tf->top.reference_x[3 * i + 2]};
    double mic[3];
    tric_mic_vec(&tf->top.cell, diff, mic);
    x_frame[3 * i + 0] = tf->top.reference_x[3 * i + 0] + mic[0];
    x_frame[3 * i + 1] = tf->top.reference_x[3 * i + 1] + mic[1];
    x_frame[3 * i + 2] = tf->top.reference_x[3 * i + 2] + mic[2];
  }
}

static void project_prim_to_dlc(const tric_transform *tf,
                                const double *prim_vec, double *dlc_vec) {
  if (!tf->frame.use_block) {
    tric_dgemm_tn(tf->frame.q_size, 1, tf->frame.prims.nprims, 1.0,
                  tf->frame.vecs, tf->frame.prims.nprims, prim_vec,
                  tf->frame.prims.nprims, 0.0, dlc_vec, tf->frame.q_size);
  } else {
    for (int b = 0; b < tf->frame.nblocks; ++b) {
      const tric_dlc_block *blk = &tf->frame.blocks[b];
      for (int col = 0; col < blk->q_size; ++col) {
        const double *v = &blk->vectors[(size_t)col * (size_t)blk->n_prims];
        double s = 0.0;
        for (int r = 0; r < blk->n_prims; ++r) {
          s += v[r] * prim_vec[blk->prim_indices[r]];
        }
        dlc_vec[blk->q_offset + col] = s;
      }
    }
  }
}

int tric_transform_calc(tric_transform *tf, const double *x, double *q_out) {
  int n = tf->top.natoms;
  double *xf = (double *)malloc((size_t)n * 3 * sizeof(double));
  double *pvals =
      (double *)malloc((size_t)tf->frame.prims.nprims * sizeof(double));
  if (!xf || !pvals) {
    free(xf);
    free(pvals);
    return TRIC_ERR_ALLOC;
  }
  tric_transform_frame_xyz(tf, x, xf);
  int status = tric_prim_set_calculate(&tf->frame.prims, xf, pvals);
  if (status == TRIC_OK) {
    project_prim_to_dlc(tf, pvals, q_out);
  }
  free(xf);
  free(pvals);
  return status;
}

static int dlc_diff_frame(tric_transform *tf, const double *xf1,
                          const double *xf0, double *dq_out) {
  double *pdiff =
      (double *)malloc((size_t)tf->frame.prims.nprims * sizeof(double));
  if (!pdiff)
    return TRIC_ERR_ALLOC;
  int status = tric_prim_set_calc_diff(&tf->frame.prims, xf1, xf0, pdiff);
  if (status == TRIC_OK) {
    project_prim_to_dlc(tf, pdiff, dq_out);
  }
  free(pdiff);
  return status;
}

int tric_transform_diff(tric_transform *tf, const double *x1, const double *x0,
                        double *dq_out) {
  int n = tf->top.natoms;
  double *xf1 = (double *)malloc((size_t)n * 3 * sizeof(double));
  double *xf0 = (double *)malloc((size_t)n * 3 * sizeof(double));
  if (!xf1 || !xf0) {
    free(xf1);
    free(xf0);
    return TRIC_ERR_ALLOC;
  }
  tric_transform_frame_xyz(tf, x1, xf1);
  tric_transform_frame_xyz(tf, x0, xf0);
  int status = dlc_diff_frame(tf, xf1, xf0, dq_out);
  free(xf1);
  free(xf0);
  return status;
}

/* Solve (B B^T)^+ rhs using symmetric eigendecomposition (thresh = 1e-6) */
static int solve_metric_eigh(int m, int nc, const double *bmat,
                             const double *rhs, double *sol) {
  double *g = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
  double *evals = (double *)malloc((size_t)m * sizeof(double));
  double *tmp = (double *)malloc((size_t)m * sizeof(double));
  if (!g || !evals || !tmp) {
    free(g);
    free(evals);
    free(tmp);
    return TRIC_ERR_ALLOC;
  }
  tric_dgemm_nt(m, m, nc, 1.0, bmat, m, bmat, m, 0.0, g, m);
  int status = tric_dsyev_asc(m, g, evals);
  if (status != TRIC_OK) {
    free(g);
    free(evals);
    free(tmp);
    return status;
  }
  int kept = 0;
  for (int k = 0; k < m; ++k) {
    if (fabs(evals[k]) > TRIC_DLC_EIG_TOL) {
      kept++;
      double d = 0.0;
      const double *vk = &g[(size_t)k * (size_t)m];
      for (int i = 0; i < m; ++i)
        d += vk[i] * rhs[i];
      tmp[k] = d / evals[k];
    } else {
      tmp[k] = 0.0;
    }
  }
  if (kept == 0) {
    free(g);
    free(evals);
    free(tmp);
    return TRIC_ERR_NUMERICAL;
  }
  tric_dgemm_nn(m, 1, m, 1.0, g, m, tmp, m, 0.0, sol, m);
  free(g);
  free(evals);
  free(tmp);
  return TRIC_OK;
}

/* Solve (B B^T)^+ rhs using SVD (matches geomeTRIC GInverse_SVD thresh = 1e-6)
 */
static int solve_metric_svd(int m, int nc, const double *bmat,
                            const double *rhs, double *sol) {
  double *g = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
  double *s = (double *)malloc((size_t)m * sizeof(double));
  double *u = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
  double *vt = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
  double *tmp = (double *)malloc((size_t)m * sizeof(double));
  if (!g || !s || !u || !vt || !tmp) {
    free(g);
    free(s);
    free(u);
    free(vt);
    free(tmp);
    return TRIC_ERR_ALLOC;
  }
  tric_dgemm_nt(m, m, nc, 1.0, bmat, m, bmat, m, 0.0, g, m);
  int status = tric_dgesvd_econ(m, m, g, s, u, vt);
  if (status != TRIC_OK) {
    free(g);
    free(s);
    free(u);
    free(vt);
    free(tmp);
    return status;
  }
  /* sol = V diag(s_inv) U^T rhs = VT^T (s_inv * (U^T rhs)) */
  tric_dgemm_tn(m, 1, m, 1.0, u, m, rhs, m, 0.0, tmp, m);
  for (int k = 0; k < m; ++k) {
    tmp[k] = (fabs(s[k]) > TRIC_DLC_EIG_TOL) ? (tmp[k] / s[k]) : 0.0;
  }
  tric_dgemm_tn(m, 1, m, 1.0, vt, m, tmp, m, 0.0, sol, m);
  free(g);
  free(s);
  free(u);
  free(vt);
  free(tmp);
  return TRIC_OK;
}

static int dlc_grad_frame(tric_transform *tf, const double *xf,
                          const double *g_cart, double *g_q) {
  if (!tf->frame.use_block) {
    int np = tf->frame.prims.nprims;
    int q = tf->frame.q_size;
    int nc = 3 * tf->top.natoms;
    double *bprim = (double *)malloc((size_t)np * (size_t)nc * sizeof(double));
    double *bdlc = (double *)malloc((size_t)q * (size_t)nc * sizeof(double));
    double *rhs = (double *)malloc((size_t)q * sizeof(double));
    if (!bprim || !bdlc || !rhs) {
      free(bprim);
      free(bdlc);
      free(rhs);
      return TRIC_ERR_ALLOC;
    }
    int status = tric_prim_set_wilson_b(&tf->frame.prims, xf, bprim);
    if (status == TRIC_OK) {
      tric_dgemm_tn(q, nc, np, 1.0, tf->frame.vecs, np, bprim, np, 0.0, bdlc,
                    q);
      tric_dgemm_nn(q, 1, nc, 1.0, bdlc, q, g_cart, nc, 0.0, rhs, q);
      status = solve_metric_svd(q, nc, bdlc, rhs, g_q);
    }
    free(bprim);
    free(bdlc);
    free(rhs);
    return status;
  }

  memset(g_q, 0, (size_t)tf->frame.q_size * sizeof(double));
  for (int b = 0; b < tf->frame.nblocks; ++b) {
    const tric_dlc_block *blk = &tf->frame.blocks[b];
    int np = blk->n_prims;
    int qb = blk->q_size;
    int nc = 3 * blk->n_atoms;
    for (int k = 0; k < blk->n_atoms; ++k) {
      tf->atom_to_local[blk->atom_indices[k]] = k;
    }
    double *bprim = (double *)malloc((size_t)np * (size_t)nc * sizeof(double));
    double *bdlc = (double *)malloc((size_t)qb * (size_t)nc * sizeof(double));
    double *gloc = (double *)malloc((size_t)nc * sizeof(double));
    double *rhs = (double *)malloc((size_t)qb * sizeof(double));
    if (!bprim || !bdlc || !gloc || !rhs) {
      free(bprim);
      free(bdlc);
      free(gloc);
      free(rhs);
      return TRIC_ERR_ALLOC;
    }
    int status = tric_prim_set_block_wilson_b(
        &tf->frame.prims, xf, np, blk->prim_indices, blk->n_atoms,
        blk->atom_indices, tf->atom_to_local, bprim);
    if (status == TRIC_OK) {
      tric_dgemm_tn(qb, nc, np, 1.0, blk->vectors, np, bprim, np, 0.0, bdlc,
                    qb);
      for (int k = 0; k < blk->n_atoms; ++k) {
        int a = blk->atom_indices[k];
        gloc[3 * k + 0] = g_cart[3 * a + 0];
        gloc[3 * k + 1] = g_cart[3 * a + 1];
        gloc[3 * k + 2] = g_cart[3 * a + 2];
      }
      tric_dgemm_nn(qb, 1, nc, 1.0, bdlc, qb, gloc, nc, 0.0, rhs, qb);
      status = solve_metric_eigh(qb, nc, bdlc, rhs, &g_q[blk->q_offset]);
    }
    free(bprim);
    free(bdlc);
    free(gloc);
    free(rhs);
    if (status != TRIC_OK)
      return status;
  }
  return TRIC_OK;
}

int tric_transform_grad(tric_transform *tf, const double *x,
                        const double *g_cart, double *g_q) {
  int n = tf->top.natoms;
  double *xf = (double *)malloc((size_t)n * 3 * sizeof(double));
  if (!xf)
    return TRIC_ERR_ALLOC;
  tric_transform_frame_xyz(tf, x, xf);
  int status = dlc_grad_frame(tf, xf, g_cart, g_q);
  free(xf);
  return status;
}

static int dlc_cart_step_frame(tric_transform *tf, const double *xf,
                               const double *dq, double *dx_out) {
  int nc_all = 3 * tf->top.natoms;
  if (!tf->frame.use_block) {
    int np = tf->frame.prims.nprims;
    int q = tf->frame.q_size;
    double *bprim =
        (double *)malloc((size_t)np * (size_t)nc_all * sizeof(double));
    double *bdlc =
        (double *)malloc((size_t)q * (size_t)nc_all * sizeof(double));
    double *sol = (double *)malloc((size_t)q * sizeof(double));
    if (!bprim || !bdlc || !sol) {
      free(bprim);
      free(bdlc);
      free(sol);
      return TRIC_ERR_ALLOC;
    }
    int status = tric_prim_set_wilson_b(&tf->frame.prims, xf, bprim);
    if (status == TRIC_OK) {
      tric_dgemm_tn(q, nc_all, np, 1.0, tf->frame.vecs, np, bprim, np, 0.0,
                    bdlc, q);
      status = solve_metric_svd(q, nc_all, bdlc, dq, sol);
      if (status == TRIC_OK) {
        tric_dgemm_tn(nc_all, 1, q, 1.0, bdlc, q, sol, q, 0.0, dx_out, nc_all);
      }
    }
    free(bprim);
    free(bdlc);
    free(sol);
    return status;
  }

  memset(dx_out, 0, (size_t)nc_all * sizeof(double));
  for (int b = 0; b < tf->frame.nblocks; ++b) {
    const tric_dlc_block *blk = &tf->frame.blocks[b];
    int np = blk->n_prims;
    int qb = blk->q_size;
    int nc = 3 * blk->n_atoms;
    for (int k = 0; k < blk->n_atoms; ++k) {
      tf->atom_to_local[blk->atom_indices[k]] = k;
    }
    double *bprim = (double *)malloc((size_t)np * (size_t)nc * sizeof(double));
    double *bdlc = (double *)malloc((size_t)qb * (size_t)nc * sizeof(double));
    double *sol = (double *)malloc((size_t)qb * sizeof(double));
    double *dxloc = (double *)malloc((size_t)nc * sizeof(double));
    if (!bprim || !bdlc || !sol || !dxloc) {
      free(bprim);
      free(bdlc);
      free(sol);
      free(dxloc);
      return TRIC_ERR_ALLOC;
    }
    int status = tric_prim_set_block_wilson_b(
        &tf->frame.prims, xf, np, blk->prim_indices, blk->n_atoms,
        blk->atom_indices, tf->atom_to_local, bprim);
    if (status == TRIC_OK) {
      tric_dgemm_tn(qb, nc, np, 1.0, blk->vectors, np, bprim, np, 0.0, bdlc,
                    qb);
      status = solve_metric_eigh(qb, nc, bdlc, &dq[blk->q_offset], sol);
      if (status == TRIC_OK) {
        tric_dgemm_tn(nc, 1, qb, 1.0, bdlc, qb, sol, qb, 0.0, dxloc, nc);
        for (int k = 0; k < blk->n_atoms; ++k) {
          int a = blk->atom_indices[k];
          dx_out[3 * a + 0] += dxloc[3 * k + 0];
          dx_out[3 * a + 1] += dxloc[3 * k + 1];
          dx_out[3 * a + 2] += dxloc[3 * k + 2];
        }
      }
    }
    free(bprim);
    free(bdlc);
    free(sol);
    free(dxloc);
    if (status != TRIC_OK)
      return status;
  }
  return TRIC_OK;
}

int tric_transform_cart_step(tric_transform *tf, const double *x,
                             const double *dq, double *dx_out) {
  int n = tf->top.natoms;
  double *xf = (double *)malloc((size_t)n * 3 * sizeof(double));
  if (!xf)
    return TRIC_ERR_ALLOC;
  tric_transform_frame_xyz(tf, x, xf);
  int status = dlc_cart_step_frame(tf, xf, dq, dx_out);
  free(xf);
  return status;
}

int tric_transform_has_full_rank(tric_transform *tf, const double *x,
                                 bool *full_rank) {
  int nc_all = 3 * tf->top.natoms;
  if (tf->frame.q_size < nc_all) {
    *full_rank = false;
    return TRIC_OK;
  }
  double *xf = (double *)malloc((size_t)nc_all * sizeof(double));
  if (!xf)
    return TRIC_ERR_ALLOC;
  tric_transform_frame_xyz(tf, x, xf);

  int rank = 0;
  int status = TRIC_OK;
  if (!tf->frame.use_block) {
    int np = tf->frame.prims.nprims;
    int q = tf->frame.q_size;
    double *bprim =
        (double *)malloc((size_t)np * (size_t)nc_all * sizeof(double));
    double *bdlc =
        (double *)malloc((size_t)q * (size_t)nc_all * sizeof(double));
    double *gmat = (double *)malloc((size_t)q * (size_t)q * sizeof(double));
    double *evals = (double *)malloc((size_t)q * sizeof(double));
    if (!bprim || !bdlc || !gmat || !evals) {
      free(bprim);
      free(bdlc);
      free(gmat);
      free(evals);
      free(xf);
      return TRIC_ERR_ALLOC;
    }
    status = tric_prim_set_wilson_b(&tf->frame.prims, xf, bprim);
    if (status == TRIC_OK) {
      tric_dgemm_tn(q, nc_all, np, 1.0, tf->frame.vecs, np, bprim, np, 0.0,
                    bdlc, q);
      tric_dgemm_nt(q, q, nc_all, 1.0, bdlc, q, bdlc, q, 0.0, gmat, q);
      status = tric_dsyev_asc(q, gmat, evals);
      if (status == TRIC_OK) {
        for (int i = 0; i < q; ++i) {
          if (fabs(evals[i]) > TRIC_DLC_EIG_TOL)
            rank++;
        }
      }
    }
    free(bprim);
    free(bdlc);
    free(gmat);
    free(evals);
  } else {
    for (int b = 0; b < tf->frame.nblocks && status == TRIC_OK; ++b) {
      const tric_dlc_block *blk = &tf->frame.blocks[b];
      int np = blk->n_prims;
      int qb = blk->q_size;
      int nc = 3 * blk->n_atoms;
      for (int k = 0; k < blk->n_atoms; ++k) {
        tf->atom_to_local[blk->atom_indices[k]] = k;
      }
      double *bprim =
          (double *)malloc((size_t)np * (size_t)nc * sizeof(double));
      double *bdlc = (double *)malloc((size_t)qb * (size_t)nc * sizeof(double));
      double *gmat = (double *)malloc((size_t)qb * (size_t)qb * sizeof(double));
      double *evals = (double *)malloc((size_t)qb * sizeof(double));
      if (!bprim || !bdlc || !gmat || !evals) {
        free(bprim);
        free(bdlc);
        free(gmat);
        free(evals);
        free(xf);
        return TRIC_ERR_ALLOC;
      }
      status = tric_prim_set_block_wilson_b(
          &tf->frame.prims, xf, np, blk->prim_indices, blk->n_atoms,
          blk->atom_indices, tf->atom_to_local, bprim);
      if (status == TRIC_OK) {
        tric_dgemm_tn(qb, nc, np, 1.0, blk->vectors, np, bprim, np, 0.0, bdlc,
                      qb);
        tric_dgemm_nt(qb, qb, nc, 1.0, bdlc, qb, bdlc, qb, 0.0, gmat, qb);
        status = tric_dsyev_asc(qb, gmat, evals);
        if (status == TRIC_OK) {
          for (int i = 0; i < qb; ++i) {
            if (fabs(evals[i]) > TRIC_DLC_EIG_TOL)
              rank++;
          }
        }
      }
      free(bprim);
      free(bdlc);
      free(gmat);
      free(evals);
    }
  }
  free(xf);
  if (status != TRIC_OK)
    return status;
  *full_rank = (rank == nc_all);
  return TRIC_OK;
}

int tric_transform_guess_hessian_diag(const tric_transform *tf, const double *x,
                                      double *hdiag_out) {
  int n = tf->top.natoms;
  int np = tf->frame.prims.nprims;
  double *xf = (double *)malloc((size_t)n * 3 * sizeof(double));
  double *pdiag = (double *)malloc((size_t)np * sizeof(double));
  if (!xf || !pdiag) {
    free(xf);
    free(pdiag);
    return TRIC_ERR_ALLOC;
  }
  tric_transform_frame_xyz(tf, x, xf);
  tric_prim_set_guess_hessian_diag(&tf->frame.prims, tf->top.z, xf, pdiag);

  if (!tf->frame.use_block) {
    for (int col = 0; col < tf->frame.q_size; ++col) {
      const double *v = &tf->frame.vecs[(size_t)col * (size_t)np];
      double s = 0.0;
      for (int p = 0; p < np; ++p) {
        s += v[p] * v[p] * pdiag[p];
      }
      hdiag_out[col] = s;
    }
  } else {
    for (int b = 0; b < tf->frame.nblocks; ++b) {
      const tric_dlc_block *blk = &tf->frame.blocks[b];
      for (int col = 0; col < blk->q_size; ++col) {
        const double *v = &blk->vectors[(size_t)col * (size_t)blk->n_prims];
        double s = 0.0;
        for (int r = 0; r < blk->n_prims; ++r) {
          s += v[r] * v[r] * pdiag[blk->prim_indices[r]];
        }
        hdiag_out[blk->q_offset + col] = s;
      }
    }
  }

  free(xf);
  free(pdiag);
  return TRIC_OK;
}

int tric_transform_guess_hessian_dense(const tric_transform *tf,
                                       const double *x, double *h_out) {
  int n = tf->top.natoms;
  int np = tf->frame.prims.nprims;
  int q = tf->frame.q_size;
  double *xf = (double *)malloc((size_t)n * 3 * sizeof(double));
  double *pdiag = (double *)malloc((size_t)np * sizeof(double));
  if (!xf || !pdiag) {
    free(xf);
    free(pdiag);
    return TRIC_ERR_ALLOC;
  }
  tric_transform_frame_xyz(tf, x, xf);
  tric_prim_set_guess_hessian_diag(&tf->frame.prims, tf->top.z, xf, pdiag);

  memset(h_out, 0, (size_t)q * (size_t)q * sizeof(double));
  if (!tf->frame.use_block) {
    double *hv = (double *)malloc((size_t)np * (size_t)q * sizeof(double));
    if (!hv) {
      free(xf);
      free(pdiag);
      return TRIC_ERR_ALLOC;
    }
    for (int col = 0; col < q; ++col) {
      for (int p = 0; p < np; ++p) {
        hv[p + (size_t)col * (size_t)np] =
            pdiag[p] * tf->frame.vecs[p + (size_t)col * (size_t)np];
      }
    }
    tric_dgemm_tn(q, q, np, 1.0, tf->frame.vecs, np, hv, np, 0.0, h_out, q);
    free(hv);
  } else {
    for (int b = 0; b < tf->frame.nblocks; ++b) {
      const tric_dlc_block *blk = &tf->frame.blocks[b];
      int bp = blk->n_prims;
      int bq = blk->q_size;
      double *hv = (double *)malloc((size_t)bp * (size_t)bq * sizeof(double));
      double *hb = (double *)malloc((size_t)bq * (size_t)bq * sizeof(double));
      if (!hv || !hb) {
        free(hv);
        free(hb);
        free(xf);
        free(pdiag);
        return TRIC_ERR_ALLOC;
      }
      for (int col = 0; col < bq; ++col) {
        for (int r = 0; r < bp; ++r) {
          hv[r + (size_t)col * (size_t)bp] =
              pdiag[blk->prim_indices[r]] *
              blk->vectors[r + (size_t)col * (size_t)bp];
        }
      }
      tric_dgemm_tn(bq, bq, bp, 1.0, blk->vectors, bp, hv, bp, 0.0, hb, bq);
      for (int c = 0; c < bq; ++c) {
        for (int r = 0; r < bq; ++r) {
          h_out[(blk->q_offset + r) + (size_t)(blk->q_offset + c) * (size_t)q] =
              hb[r + (size_t)c * (size_t)bq];
        }
      }
      free(hv);
      free(hb);
    }
  }
  /* Symmetrize */
  for (int j = 0; j < q; ++j) {
    for (int i = j + 1; i < q; ++i) {
      double avg = 0.5 * (h_out[i + (size_t)j * (size_t)q] +
                          h_out[j + (size_t)i * (size_t)q]);
      h_out[i + (size_t)j * (size_t)q] = avg;
      h_out[j + (size_t)i * (size_t)q] = avg;
    }
  }

  free(xf);
  free(pdiag);
  return TRIC_OK;
}

int tric_transform_attempt_realize(tric_transform *tf, const double *x0,
                                   const double *dq, double *target_out,
                                   bool *bork_out) {
  int nc = 3 * tf->top.natoms;
  int q = tf->frame.q_size;
  int nr = tf->frame.prims.nrotators;

  /* Snapshot rotator stored_norm so a borked probe leaves state untouched */
  double *saved_norms = NULL;
  if (nr > 0) {
    saved_norms = (double *)malloc((size_t)nr * sizeof(double));
    if (!saved_norms)
      return TRIC_ERR_ALLOC;
    for (int r = 0; r < nr; ++r)
      saved_norms[r] = tf->frame.prims.rotators[r].stored_norm;
  }

  double *xyz1 = (double *)malloc((size_t)nc * sizeof(double));
  double *xyz2 = (double *)malloc((size_t)nc * sizeof(double));
  double *xyzsave = (double *)malloc((size_t)nc * sizeof(double));
  double *xyz_iter1 = (double *)malloc((size_t)nc * sizeof(double));
  double *dxyz = (double *)malloc((size_t)nc * sizeof(double));
  double *dq1 = (double *)malloc((size_t)q * sizeof(double));
  double *dq_act = (double *)malloc((size_t)q * sizeof(double));
  if (!xyz1 || !xyz2 || !xyzsave || !xyz_iter1 || !dxyz || !dq1 || !dq_act) {
    free(saved_norms);
    free(xyz1);
    free(xyz2);
    free(xyzsave);
    free(xyz_iter1);
    free(dxyz);
    free(dq1);
    free(dq_act);
    return TRIC_ERR_ALLOC;
  }

  tric_transform_frame_xyz(tf, x0, xyz1);
  memcpy(dq1, dq, (size_t)q * sizeof(double));
  memcpy(xyzsave, xyz1, (size_t)nc * sizeof(double));
  memcpy(xyz_iter1, xyz1, (size_t)nc * sizeof(double));

  double damp = 1.0;
  int fail_counter = 0;
  double ndqt = INFINITY;
  bool bork = false;
  int status = TRIC_OK;

  for (int microiter = 1; microiter <= 50; ++microiter) {
    status = dlc_cart_step_frame(tf, xyz1, dq1, dxyz);
    if (status != TRIC_OK) {
      bork = true;
      if (status == TRIC_ERR_NUMERICAL)
        status = TRIC_OK;
      break;
    }
    bool finite = true;
    for (int i = 0; i < nc; ++i) {
      xyz2[i] = xyz1[i] + damp * dxyz[i];
      if (!isfinite(xyz2[i]))
        finite = false;
    }
    if (!finite) {
      bork = true;
      break;
    }
    if (microiter == 1) {
      memcpy(xyzsave, xyz2, (size_t)nc * sizeof(double));
      memcpy(xyz_iter1, xyz2, (size_t)nc * sizeof(double));
    }

    status = dlc_diff_frame(tf, xyz2, xyz1, dq_act);
    if (status != TRIC_OK) {
      bork = true;
      if (status == TRIC_ERR_NUMERICAL)
        status = TRIC_OK;
      break;
    }
    double sum_dx2 = 0.0;
    for (int i = 0; i < nc; ++i) {
      double d = xyz2[i] - xyz1[i];
      sum_dx2 += d * d;
    }
    double rmsd = sqrt(sum_dx2 / (double)nc);
    double sum_err2 = 0.0;
    for (int i = 0; i < q; ++i) {
      double e = dq1[i] - dq_act[i];
      sum_err2 += e * e;
    }
    double ndq = sqrt(sum_err2);
    if (!isfinite(rmsd) || !isfinite(ndq)) {
      bork = true;
      break;
    }

    if (microiter > 1) {
      if (ndq > ndqt) {
        damp *= 0.5;
        fail_counter++;
      } else {
        fail_counter = 0;
        damp = (damp * 1.2 < 1.0) ? (damp * 1.2) : 1.0;
        ndqt = ndq;
        memcpy(xyzsave, xyz2, (size_t)nc * sizeof(double));
      }
    } else {
      ndqt = ndq;
    }

    if (rmsd < 1.0e-6 || ndq < 1.0e-6 || fail_counter >= 5 || microiter == 50) {
      break;
    }

    for (int i = 0; i < q; ++i) {
      dq1[i] -= dq_act[i];
    }
    memcpy(xyz1, xyz2, (size_t)nc * sizeof(double));
  }

  if (bork || ndqt > 0.1) {
    *bork_out = true;
    memcpy(target_out, xyz_iter1, (size_t)nc * sizeof(double));
    if (saved_norms) {
      for (int r = 0; r < nr; ++r)
        tf->frame.prims.rotators[r].stored_norm = saved_norms[r];
    }
  } else {
    *bork_out = false;
    memcpy(target_out, xyzsave, (size_t)nc * sizeof(double));
  }

  free(saved_norms);
  free(xyz1);
  free(xyz2);
  free(xyzsave);
  free(xyz_iter1);
  free(dxyz);
  free(dq1);
  free(dq_act);
  return status;
}

int tric_transform_needs_reset(tric_transform *tf, const double *x,
                               bool *needs_reset) {
  int n = tf->top.natoms;
  double *xf = (double *)malloc((size_t)n * 3 * sizeof(double));
  double *pvals =
      (double *)malloc((size_t)tf->frame.prims.nprims * sizeof(double));
  if (!xf || !pvals) {
    free(xf);
    free(pvals);
    return TRIC_ERR_ALLOC;
  }
  tric_transform_frame_xyz(tf, x, xf);
  int status = tric_prim_set_calculate(&tf->frame.prims, xf, pvals);
  if (status == TRIC_OK) {
    *needs_reset = tric_prim_set_large_rots(&tf->frame.prims);
  }
  free(xf);
  free(pvals);
  return status;
}

int tric_transform_prepare_frame(const tric_transform *tf, const double *x,
                                 tric_frame *frame) {
  int n = tf->top.natoms;
  double *xf = malloc((size_t)n * 3 * sizeof(*xf));
  if (!xf)
    return TRIC_ERR_ALLOC;
  tric_transform_frame_xyz(tf, x, xf);

  /* The topology and atom-index scratch live outside the replaceable frame. */
  tric_transform next = {.top = tf->top,
                         .coordinate_mode = tf->coordinate_mode,
                         .atom_to_local = tf->atom_to_local};
  int status = tric_prim_set_reframe(&next.frame.prims, &tf->frame.prims, xf);
  if (status == TRIC_OK) {
    status = build_dlc_for_mode(&next, xf);
  }
  free(xf);
  if (status != TRIC_OK) {
    tric_frame_free(&next.frame);
    return status;
  }
  next.frame.frame_id = tf->frame.frame_id + 1;
  *frame = next.frame;
  return TRIC_OK;
}
