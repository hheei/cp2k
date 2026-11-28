/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/* Reference-source notices: ../THIRD_PARTY.md. */

#ifndef INTERNAL_H
#define INTERNAL_H

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tric.h"

/* Physical conversion constants (exact values matching reference) */
#define TRIC_BOHR2ANG 0.529177210903
#define TRIC_ANG2BOHR (1.0 / TRIC_BOHR2ANG)
#define TRIC_KB2AU 3.398931557e-6
#define TRIC_PI 3.14159265358979323846

/* Numerical tolerances and mode thresholds */
#define TRIC_GEOM_EPS 1.0e-12
#define TRIC_LIN_THRE 0.95
#define TRIC_DLC_EIG_TOL 1.0e-6
#define TRIC_INITIAL_HESS_DIAG 0.05
#define TRIC_LBFGS_AUTO_Q_SIZE 256
#define TRIC_BLOCK_AUTO_Q_SIZE 512
#define TRIC_MAX_STRAIN_STEP 0.005
#define TRIC_HISTORY_RESET_REJECTS 3

/* BLAS/LAPACK integer ABI */
#if defined(TRIC_BLAS_ILP64) && TRIC_BLAS_ILP64
typedef int64_t tric_blas_int;
#else
typedef int32_t tric_blas_int;
#endif

/* =========================================================================
 * Linear Algebra (linalg.c)
 * ========================================================================= */

double tric_dot(int n, const double *a, const double *b);
double tric_norm2(int n, const double *a);
void tric_vec3_cross(const double a[3], const double b[3], double out[3]);
double tric_vec3_dot(const double a[3], const double b[3]);
double tric_vec3_norm(const double a[3]);
void tric_d_unit_vector(const double a[3], double out[9]);
void tric_d_cross_ab(const double a[3], const double b[3], const double da[9],
                     const double db[9], double out[9]);

/* Column-major 3x3 matrix helpers (CP2K hmat layout: M[row + 3*col]) */
double tric_mat3_det(const double m[9]);
int tric_mat3_inv(const double m[9], double inv[9]);
void tric_mat3_mul(const double a[9], const double b[9], double out[9]);
void tric_mat3_mul_vec(const double m[9], const double v[3], double out[3]);
void tric_mat3_t_mul_vec(const double m[9], const double v[3], double out[3]);
void tric_mat3_transpose(const double m[9], double out[9]);
int tric_mat3_sym_expm(const double sym[9], double out[9]);
int tric_mat3_polar_log(const double f[9], double sym_log[9]);

/* Small 4x4 symmetric Jacobi eigensolver (descending eigenvalues,
 * columns=eigenvectors) */
void tric_eigh4_desc(const double a_in[16], double evals[4], double evecs[16]);

/* General BLAS/LAPACK wrappers (matrices in column-major unless noted) */
void tric_dgemm_nn(int m, int n, int k, double alpha, const double *a, int lda,
                   const double *b, int ldb, double beta, double *c, int ldc);
void tric_dgemm_tn(int m, int n, int k, double alpha, const double *a, int lda,
                   const double *b, int ldb, double beta, double *c, int ldc);
void tric_dgemm_nt(int m, int n, int k, double alpha, const double *a, int lda,
                   const double *b, int ldb, double beta, double *c, int ldc);

/* Symmetric eigendecomposition (ascending eigenvalues; a overwritten with
 * eigenvectors col-major) */
int tric_dsyev_asc(int n, double *a, double *evals);

/* SVD of column-major m x n matrix (a destroyed; u is m x min, s is min, vt is
 * min x n) */
int tric_dgesvd_econ(int m, int n, double *a, double *s, double *u, double *vt);

/* Solve symmetric positive-definite linear system A x = b (small n, col-major
 * A) */
int tric_solve_shifted_spd(int n, const double *a, const double *b,
                           double shift, double *x);

/* =========================================================================
 * Periodic Minimum Image, Covalent Graph & Topology (topology.c)
 * ========================================================================= */

typedef struct {
  double hmat[9]; /* column-major lattice vectors */
  double hinv[9]; /* inverse of hmat */
  int pbc[3];
  int n_periodic;
  int periodic_axes[3];
  double red_basis[9];    /* LLL-reduced periodic lattice basis vectors (columns
                             0..n_periodic-1) */
  double red_gram_inv[9]; /* inverse of B^T B (n_periodic x n_periodic) */
  double
      inscribed_r2; /* squared half minimum plane spacing for fast MIC path */
} tric_cell_ctx;

typedef struct {
  int natoms;
  int nedges;
  int *edge_u;     /* length nedges, edge_u[e] < edge_v[e] */
  int *edge_v;     /* length nedges */
  int *adj_offset; /* length natoms + 1 */
  int *adj_list;   /* sorted neighbors for each atom */
} tric_graph;

typedef struct {
  int natoms;
  int *atoms; /* sorted atom indices */
} tric_fragment;

typedef struct {
  int natoms;
  int *z;
  double *reference_x; /* unwrapped reference positions (3*natoms, bohr) */
  tric_cell_ctx cell;
  tric_graph graph;
  int nfrags;
  tric_fragment *frags;
} tric_topology;

double tric_ase_covalent_radius_bohr(int z);
double tric_geom_covalent_radius_bohr(int z);

int tric_cell_ctx_init(tric_cell_ctx *ctx, const double hmat[9],
                       const int pbc[3]);
void tric_mic_vec(const tric_cell_ctx *ctx, const double v[3], double out[3]);
void tric_mic_array(const tric_cell_ctx *ctx, int natoms, const double *v,
                    double *out);

int tric_topology_build(tric_topology *top, int natoms, const int *z,
                        const double *xyz, const double hmat[9],
                        const int pbc[3], const int *cluster_ids,
                        double bond_scale, int npair_cutoffs,
                        const int *pair_elements, const double *pair_cutoffs);
void tric_topology_free(tric_topology *top);
int tric_topology_update_cell(tric_topology *top, const double new_hmat[9]);

/* =========================================================================
 * Rotation Coordinates (rotation.c)
 * ========================================================================= */

typedef struct {
  int natoms;
  int *atoms;         /* sorted atom indices */
  double *y_centered; /* reference centered coordinates (3*natoms, bohr) */
  double rquat[4];    /* regularization quaternion */
  int rmode;          /* 0=unset, 1=linear(reg on), -1=nonlin(reg off) */
  double rnorm;       /* regularization magnitude */
  double stored_norm; /* norm of last expmap value */
} tric_rotator;

int tric_rotator_init(tric_rotator *rot, int natoms, const int *atoms,
                      const double *x0);
void tric_rotator_free(tric_rotator *rot);
void tric_rotator_reset(tric_rotator *rot, const double *x0);
int tric_rotator_copy_state(tric_rotator *dst, const tric_rotator *src);
int tric_rotator_value(tric_rotator *rot, const double *xyz, bool store,
                       double out[3]);
int tric_rotator_diff(tric_rotator *rot, const double *xyz1, const double *xyz2,
                      double out[3]);
int tric_rotator_derivative(tric_rotator *rot, const double *xyz,
                            double *deriv_out);
void tric_calc_rot_vec_diff(const double v1[3], const double v2[3],
                            double out[3]);

/* =========================================================================
 * Primitive Internal Coordinates (primitives.c)
 * ========================================================================= */

typedef enum {
  TRIC_PRIM_DISTANCE = 0,
  TRIC_PRIM_ANGLE = 1,
  TRIC_PRIM_LINEAR_ANGLE = 2,
  TRIC_PRIM_OUT_OF_PLANE = 3,
  TRIC_PRIM_DIHEDRAL = 4,
  TRIC_PRIM_CART_X = 5,
  TRIC_PRIM_CART_Y = 6,
  TRIC_PRIM_CART_Z = 7,
  TRIC_PRIM_TRANS_X = 8,
  TRIC_PRIM_TRANS_Y = 9,
  TRIC_PRIM_TRANS_Z = 10,
  TRIC_PRIM_ROT_A = 11,
  TRIC_PRIM_ROT_B = 12,
  TRIC_PRIM_ROT_C = 13
} tric_prim_type;

typedef struct {
  tric_prim_type type;
  int a, b, c, d; /* atom indices (or frag_idx for trans/rot) */
  int axis;       /* 0 or 1 for LinearAngle; 0/1/2 for Cart/Trans/Rot */
  int rot_idx;    /* index into prims->rotators for RotationA/B/C */
  double w;       /* weight (rg for rotation, 1.0 for cart/etc.) */
  double e0[3];   /* reference vector for LinearAngle */
  bool has_e0;
} tric_prim;

typedef struct {
  int natoms;
  int nprims;
  tric_prim *items;
  int nrotators;
  tric_rotator *rotators;
  int nfrags;
  tric_fragment *frags; /* borrowed view into topology->frags */
} tric_prim_set;

int tric_prim_set_build(tric_prim_set *pset, const tric_topology *top);
void tric_prim_set_free(tric_prim_set *pset);
int tric_prim_set_reframe(tric_prim_set *out, const tric_prim_set *source,
                          const double *xyz_bohr);
bool tric_prim_set_large_rots(const tric_prim_set *pset);

int tric_prim_set_calculate(tric_prim_set *pset, const double *xyz,
                            double *values);
int tric_prim_set_calc_diff(tric_prim_set *pset, const double *xyz1,
                            const double *xyz2, double *diff);

/* Fill full Wilson B_prim (nprims x 3*natoms, column-major: B[row + col *
 * nprims]) */
int tric_prim_set_wilson_b(tric_prim_set *pset, const double *xyz,
                           double *bmat);

/* Fill local block Wilson B_prim (n_p x 3*n_a, column-major: B[r + c * n_p]) */
int tric_prim_set_block_wilson_b(tric_prim_set *pset, const double *xyz,
                                 int n_p, const int *prim_indices, int n_a,
                                 const int *atom_indices,
                                 const int *atom_to_local, double *bmat);

/* Schlegel primitive Hessian diagonal (length nprims) */
int tric_prim_set_guess_hessian_diag(const tric_prim_set *pset, const int *z,
                                     const double *xyz, double *hdiag);

/* =========================================================================
 * DLC Transform & Solvers (dlc.c)
 * ========================================================================= */

typedef struct {
  int n_prims;
  int *prim_indices; /* length n_prims */
  int n_atoms;
  int *atom_indices; /* length n_atoms */
  int q_size;        /* number of DLCs in this block */
  int q_offset;      /* starting DLC index in global q vector */
  double *vectors;   /* col-major n_prims x q_size (orthonormal columns) */
} tric_dlc_block;

typedef struct {
  tric_prim_set prims;
  int q_size;     /* total atomic DLC dimension */
  bool use_block; /* true if block DLC solver is active */
  /* Global mode data */
  double *vecs; /* col-major nprims x q_size (only when !use_block) */
  /* Block mode data */
  int nblocks;
  tric_dlc_block *blocks;
  int frame_id;
} tric_frame;

typedef struct {
  tric_topology top;
  int coordinate_mode; /* TRIC_COORD_AUTO / BLOCK / GLOBAL */
  int *atom_to_local;  /* scratch array of length natoms */
  tric_frame frame;
} tric_transform;

int tric_transform_init(tric_transform *tf, int natoms, const int *z,
                        const double *xyz, const double hmat[9],
                        const int pbc[3], const int *cluster_ids,
                        double bond_scale, int npair_cutoffs,
                        const int *pair_elements, const double *pair_cutoffs,
                        int coordinate_mode);
void tric_transform_free(tric_transform *tf);
int tric_transform_update_cell(tric_transform *tf, const double new_hmat[9]);
void tric_transform_frame_xyz(const tric_transform *tf, const double *x,
                              double *x_frame);

int tric_transform_calc(tric_transform *tf, const double *x, double *q_out);
int tric_transform_diff(tric_transform *tf, const double *x1, const double *x0,
                        double *dq_out);
int tric_transform_grad(tric_transform *tf, const double *x,
                        const double *g_cart, double *g_q);
int tric_transform_cart_step(tric_transform *tf, const double *x,
                             const double *dq, double *dx_out);
int tric_transform_has_full_rank(tric_transform *tf, const double *x,
                                 bool *full_rank);
int tric_transform_guess_hessian_dense(const tric_transform *tf,
                                       const double *x, double *h_out);
int tric_transform_guess_hessian_diag(const tric_transform *tf, const double *x,
                                      double *hdiag_out);
int tric_transform_attempt_realize(tric_transform *tf, const double *x0,
                                   const double *dq, double *target_out,
                                   bool *bork_out);
int tric_transform_needs_reset(tric_transform *tf, const double *x,
                               bool *needs_reset);
int tric_transform_prepare_frame(const tric_transform *tf, const double *x,
                                 tric_frame *frame);
void tric_frame_free(tric_frame *frame);

/* =========================================================================
 * Trust-Region / Hessian / L-BFGS Backend (backend.c)
 * ========================================================================= */

typedef enum {
  TRIC_QUALITY_GOOD = 0,
  TRIC_QUALITY_OKAY = 1,
  TRIC_QUALITY_POOR = 2,
  TRIC_QUALITY_REJECT = 3
} tric_step_quality;

typedef struct {
  double *step;
  double *grad_change;
  double *b_step;
  double step_b_step;
  double step_grad_change;
} tric_lbfgs_pair;

typedef struct {
  int q_size;
  int hessian_mode; /* TRIC_HESSIAN_LBFGS or TRIC_HESSIAN_DENSE (resolved) */
  int lbfgs_history;
  double trust;
  double trust_min;
  double trust_max;
  double initial_hessian_diag;
  double energy_tolerance;

  bool has_accepted;
  double accepted_e;
  double *accepted_grad;

  /* Dense Hessian (col-major q_size x q_size) */
  double *hessian;
  double *initial_diag_vec; /* fallback diagonal for reset_hessian_history */

  /* L-BFGS state */
  double *lbfgs_init_diag;
  tric_lbfgs_pair *lbfgs_pairs;
  int lbfgs_count;

  bool has_pending;
  /* Applied joint step, used by the variable-cell BFGS secant update. */
  double *pending_dq;

  tric_step_quality last_quality;
  bool last_reject_retained;
  bool last_accepted;
} tric_backend;

typedef int (*tric_metric_fn)(void *ctx, const double *dq, double *rms_out,
                              bool *bork_out);
typedef int (*tric_linear_metric_fn)(void *ctx, const double *dq,
                                     double *rms_out);

int tric_trust_region_step(int n, const double *grad, const double *hessian,
                           double trust, double initial_hessian_diag,
                           double *dq_out, double *expected_de_out);

int tric_backend_init(tric_backend *be, int q_size, int hessian_mode,
                      int lbfgs_history, double trust_initial, double trust_min,
                      double trust_max, double energy_tolerance,
                      const double *init_hessian_dense,
                      const double *init_hessian_diag);
void tric_backend_free(tric_backend *be);
int tric_backend_reset_hessian_history(tric_backend *be);
int tric_backend_observe_initial(tric_backend *be, double energy,
                                 const double *grad);
int tric_backend_propose(tric_backend *be, tric_metric_fn metric_fn,
                         tric_linear_metric_fn linear_fn, void *ctx,
                         double *dq_out, double *expected_de_out);
int tric_backend_propose_cell(tric_backend *be, int nstrain, double *dq);
int tric_backend_observe_trial(tric_backend *be, double energy,
                               const double *grad, const double *realized_dq,
                               double actual_rms, bool *accepted_out);
int tric_backend_observe_cell(tric_backend *be, double energy,
                              const double *grad);

#endif /* INTERNAL_H */
