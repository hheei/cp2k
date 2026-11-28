/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/* Reference-source notices: ../THIRD_PARTY.md. */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"
#include "tric.h"

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
      g_failures++;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CLOSE(a, b, atol, rtol, msg)                                     \
  do {                                                                         \
    double _a = (a), _b = (b);                                                 \
    double _err = fabs(_a - _b);                                               \
    double _tol = (atol) + (rtol) * fabs(_b);                                  \
    if (!isfinite(_a) || !isfinite(_b) || _err > _tol) {                       \
      fprintf(stderr,                                                          \
              "FAIL [%s:%d]: %s (got %.12e, expected %.12e, err %.3e > tol "   \
              "%.3e)\n",                                                       \
              __FILE__, __LINE__, (msg), _a, _b, _err, _tol);                  \
      g_failures++;                                                            \
    }                                                                          \
  } while (0)

static tric_options default_opts(int natoms) {
  tric_options opt;
  memset(&opt, 0, sizeof(opt));
  opt.natoms = natoms;
  return opt;
}

/* =========================================================================
 * 1. ABI validation and transaction state machine
 * ========================================================================= */
static void test_abi_validation_and_state_machine(void) {
  tric_handle *h = NULL;
  tric_options opt = default_opts(2);
  int z[2] = {1, 1};
  double xyz[6] = {0.0, 0.0, 0.0, 1.3, 0.0, 0.0};
  double hmat[9] = {20.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0};
  int pbc[3] = {0, 0, 0};

  /* Null checks */
  CHECK(tric_create(NULL, z, xyz, hmat, pbc, NULL, NULL, NULL, NULL, &h) ==
            TRIC_ERR_INVALID_INPUT,
        "null options");
  CHECK(tric_create(&opt, NULL, xyz, hmat, pbc, NULL, NULL, NULL, NULL, &h) ==
            TRIC_ERR_INVALID_INPUT,
        "null atomic_numbers");
  CHECK(tric_create(&opt, z, NULL, hmat, pbc, NULL, NULL, NULL, NULL, &h) ==
            TRIC_ERR_INVALID_INPUT,
        "null xyz");
  CHECK(tric_create(&opt, z, xyz, hmat, NULL, NULL, NULL, NULL, NULL, &h) ==
            TRIC_ERR_INVALID_INPUT,
        "null pbc");
  CHECK(tric_create(&opt, z, xyz, hmat, pbc, NULL, NULL, NULL, NULL, NULL) ==
            TRIC_ERR_INVALID_INPUT,
        "null handle");

  /* Invalid hessian/coord modes */
  opt.hessian_mode = 9;
  CHECK(tric_create(&opt, z, xyz, hmat, pbc, NULL, NULL, NULL, NULL, &h) ==
            TRIC_ERR_INVALID_INPUT,
        "bad hessian_mode");
  opt.hessian_mode = 0;
  opt.coordinate_mode = 9;
  CHECK(tric_create(&opt, z, xyz, hmat, pbc, NULL, NULL, NULL, NULL, &h) ==
            TRIC_ERR_INVALID_INPUT,
        "bad coordinate_mode");
  opt.coordinate_mode = 0;

  /* Mixed partial Cartesian + fractional constraint on same atom */
  int fc[6] = {1, 0, 0, 0, 0, 0};
  int ff[6] = {0, 1, 0, 0, 0, 0};
  CHECK(tric_create(&opt, z, xyz, hmat, pbc, NULL, fc, ff, NULL, &h) ==
            TRIC_ERR_INVALID_INPUT,
        "mixed partial Cartesian + fractional rejected");

  /* Non-symmetric strain basis */
  opt.nstrain = 1;
  double nonsym[9] = {1, 0, 0, 0.5, 0, 0, 0, 0, 0};
  CHECK(tric_create(&opt, z, xyz, hmat, pbc, NULL, NULL, NULL, nonsym, &h) ==
            TRIC_ERR_INVALID_INPUT,
        "non-symmetric strain basis rejected");

  /* Linearly dependent strain basis */
  opt.nstrain = 2;
  double dep[18] = {1, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0};
  CHECK(tric_create(&opt, z, xyz, hmat, pbc, NULL, NULL, NULL, dep, &h) ==
            TRIC_ERR_INVALID_INPUT,
        "linearly dependent strain basis rejected");
  opt.nstrain = 0;

  /* Periodic winding graph rejection */
  {
    tric_options wopt = default_opts(4);
    int wz[4] = {6, 6, 6, 6};
    double wxyz[12] = {
        0.1 * TRIC_ANG2BOHR, 1.0 * TRIC_ANG2BOHR, 1.0 * TRIC_ANG2BOHR,
        1.3 * TRIC_ANG2BOHR, 1.0 * TRIC_ANG2BOHR, 1.0 * TRIC_ANG2BOHR,
        2.5 * TRIC_ANG2BOHR, 1.0 * TRIC_ANG2BOHR, 1.0 * TRIC_ANG2BOHR,
        3.7 * TRIC_ANG2BOHR, 1.0 * TRIC_ANG2BOHR, 1.0 * TRIC_ANG2BOHR};
    double wh[9] = {5.0 * TRIC_ANG2BOHR, 0, 0, 0, 10.0 * TRIC_ANG2BOHR, 0, 0, 0,
                    10.0 * TRIC_ANG2BOHR};
    int wpbc[3] = {1, 0, 0};
    CHECK(tric_create(&wopt, wz, wxyz, wh, wpbc, NULL, NULL, NULL, NULL, &h) ==
              TRIC_ERR_INVALID_INPUT,
          "periodic winding graph rejected");
  }

  /* Rank-deficient single cluster containing two disconnected H2 molecules */
  {
    tric_options ropt = default_opts(4);
    int rz[4] = {1, 1, 1, 1};
    double rxyz[12] = {0.0,  0.0, 0.0, 1.3,  0.0, 0.0,
                       10.0, 0.0, 0.0, 11.3, 0.0, 0.0};
    int rcids[4] = {1, 1, 1, 1};
    CHECK(tric_create(&ropt, rz, rxyz, hmat, pbc, rcids, NULL, NULL, NULL,
                      &h) == TRIC_ERR_NUMERICAL,
          "rank-deficient TRIC frame rejected");
  }

  /* Valid creation & transaction state checks */
  int cids[2] = {1, 1};
  CHECK(tric_create(&opt, z, xyz, hmat, pbc, cids, NULL, NULL, NULL, &h) ==
            TRIC_OK,
        "valid create");
  CHECK(h != NULL, "handle non-null");

  double out_x[6], out_h[9];
  int tid = -1;
  CHECK(tric_propose(h, out_x, out_h, &tid) == TRIC_ERR_STATE,
        "propose before trial 0 fails with STATE");

  double grad[6] = {0.01, 0.0, 0.0, -0.01, 0.0, 0.0};
  tric_result res;
  CHECK(tric_observe(h, 1, -1.0, xyz, hmat, grad, NULL, &res) == TRIC_ERR_STATE,
        "observe trial 1 before trial 0 fails");
  CHECK(tric_observe(h, -1, -1.0, xyz, hmat, grad, NULL, &res) ==
            TRIC_ERR_STATE,
        "observe negative trial fails");
  CHECK(tric_observe(h, 0, -1.0, xyz, hmat, grad, NULL, &res) == TRIC_OK,
        "observe trial 0 ok");
  CHECK(res.accepted == 1 && res.max_dr == 0.0 && res.rms_dr == 0.0,
        "trial 0 result fields");
  CHECK(tric_observe(h, 0, -1.0, xyz, hmat, grad, NULL, &res) == TRIC_ERR_STATE,
        "duplicate trial 0 fails");

  CHECK(tric_propose(h, out_x, out_h, &tid) == TRIC_OK, "propose trial 1 ok");
  CHECK(tid == 1, "first trial_id == 1");
  CHECK(tric_propose(h, out_x, out_h, &tid) == TRIC_ERR_STATE,
        "double propose fails");
  CHECK(tric_observe(h, 2, -1.01, out_x, out_h, grad, NULL, &res) ==
            TRIC_ERR_STATE,
        "wrong trial_id fails");
  CHECK(tric_observe(h, 1, -1.01, out_x, out_h, grad, NULL, &res) == TRIC_OK,
        "observe trial 1 ok");
  CHECK(tric_observe(h, 1, -1.01, out_x, out_h, grad, NULL, &res) ==
            TRIC_ERR_STATE,
        "double observe trial 1 fails");

  tric_destroy(h);
  tric_destroy(NULL);
}

/* =========================================================================
 * 2. Exact MIC in skewed/hexagonal cells and partial PBC
 * ========================================================================= */
static void test_mic_skewed_and_partial_pbc(void) {
  /* Hexagonal cell: a0=(1,0,0), a1=(0.5, sqrt(3)/2, 0), a2=(0,0,10) in
   * col-major hmat */
  double hmat[9] = {1.0, 0.0, 0.0, 0.5, sqrt(3.0) / 2.0, 0.0, 0.0, 0.0, 10.0};
  int pbc[3] = {1, 1, 1};
  tric_cell_ctx ctx;
  CHECK(tric_cell_ctx_init(&ctx, hmat, pbc) == TRIC_OK, "hex cell init");

  double v[3] = {0.735, 0.42435245, 0.0};
  double mic[3];
  tric_mic_vec(&ctx, v, mic);
  CHECK_CLOSE(tric_vec3_norm(mic), 0.50029991, 1.0e-7, 1.0e-7,
              "hexagonal closest image norm");

  /* Partial PBC */
  double orth[9] = {10.0, 0, 0, 0, 8.0, 0, 0, 0, 12.0};
  int ppbc[3] = {1, 0, 0};
  CHECK(tric_cell_ctx_init(&ctx, orth, ppbc) == TRIC_OK, "partial pbc init");
  double v2[3] = {9.6, 7.5, -11.0};
  tric_mic_vec(&ctx, v2, mic);
  CHECK_CLOSE(mic[0], -0.4, 1.0e-12, 0.0, "partial pbc wraps x");
  CHECK_CLOSE(mic[1], 7.5, 1.0e-12, 0.0, "partial pbc leaves y");
  CHECK_CLOSE(mic[2], -11.0, 1.0e-12, 0.0, "partial pbc leaves z");
}

/* =========================================================================
 * 3. Finite-difference Wilson B verification across all primitive types
 * ========================================================================= */
static void check_wilson_b_fd(const char *label, int natoms, const int *z,
                              const double *xyz_ang, const int *cluster_ids) {
  double *xyz = (double *)malloc((size_t)(3 * natoms) * sizeof(double));
  for (int i = 0; i < 3 * natoms; ++i)
    xyz[i] = xyz_ang[i] * TRIC_ANG2BOHR;
  double hmat[9] = {50.0, 0, 0, 0, 50.0, 0, 0, 0, 50.0};
  int pbc[3] = {0, 0, 0};

  tric_transform tf;
  int st = tric_transform_init(&tf, natoms, z, xyz, hmat, pbc, cluster_ids,
                               1.15, 0, NULL, NULL, TRIC_COORD_GLOBAL);
  CHECK(st == TRIC_OK, label);
  if (st != TRIC_OK) {
    free(xyz);
    return;
  }

  int np = tf.frame.prims.nprims;
  int nc = 3 * natoms;
  double *b_ana = (double *)malloc((size_t)np * (size_t)nc * sizeof(double));
  CHECK(tric_prim_set_wilson_b(&tf.frame.prims, xyz, b_ana) == TRIC_OK,
        "wilson_b analytic");

  double *xp = (double *)malloc((size_t)nc * sizeof(double));
  double *xm = (double *)malloc((size_t)nc * sizeof(double));
  double *diff = (double *)malloc((size_t)np * sizeof(double));
  double step = 1.0e-5;
  double max_err = 0.0;
  for (int col = 0; col < nc; ++col) {
    memcpy(xp, xyz, (size_t)nc * sizeof(double));
    memcpy(xm, xyz, (size_t)nc * sizeof(double));
    xp[col] += step;
    xm[col] -= step;
    tric_prim_set_calc_diff(&tf.frame.prims, xp, xm, diff);
    for (int row = 0; row < np; ++row) {
      double fd = diff[row] / (2.0 * step);
      double ana = b_ana[row + (size_t)col * (size_t)np];
      double err = fabs(ana - fd);
      if (err > max_err)
        max_err = err;
    }
  }
  CHECK(max_err < 1.0e-6, label);
  if (max_err >= 1.0e-6) {
    fprintf(stderr, "  %s max Wilson B FD error = %.3e\n", label, max_err);
  }

  free(xp);
  free(xm);
  free(diff);
  free(b_ana);
  free(xyz);
  tric_transform_free(&tf);
}

static void test_primitives_and_analytic_b_fd(void) {
  /* Water dimer */
  int z_wat[6] = {8, 1, 1, 8, 1, 1};
  double x_wat[18] = {0.00, 0.00, 0.00, 0.95, 0.00, 0.00, -0.24, 0.92, 0.10,
                      4.00, 0.30, 0.20, 4.90, 0.40, 0.20, 3.80,  1.20, 0.35};
  int c_wat[6] = {1, 1, 1, 2, 2, 2};
  check_wilson_b_fd("water_dimer_fd", 6, z_wat, x_wat, c_wat);

  /* Methane (triggers OutOfPlane / Angles / Distances) */
  int z_ch4[5] = {6, 1, 1, 1, 1};
  double r = 1.09 / sqrt(3.0);
  double x_ch4[15] = {0.0, 0.0, 0.0, r, r, r, r, -r, -r, -r, r, -r, -r, -r, r};
  int c_ch4[5] = {1, 1, 1, 1, 1};
  check_wilson_b_fd("methane_fd", 5, z_ch4, x_ch4, c_ch4);

  /* Planar formaldehyde CH2O (triggers OutOfPlane) */
  int z_ch2o[4] = {6, 8, 1, 1};
  double x_ch2o[12] = {0.0,   0.0,  0.0,  1.20,  0.0,   0.0,
                       -0.55, 0.95, 0.02, -0.55, -0.95, -0.02};
  int c_ch2o[4] = {1, 1, 1, 1};
  check_wilson_b_fd("formaldehyde_oop_fd", 4, z_ch2o, x_ch2o, c_ch2o);

  /* Carbon chain (triggers Dihedral) */
  int z_c4[4] = {6, 6, 6, 6};
  double x_c4[12] = {0.00, 0.00, 0.00, 1.45, 0.00, 0.00,
                     2.55, 1.00, 0.00, 3.80, 0.80, 0.70};
  int c_c4[4] = {1, 1, 1, 1};
  check_wilson_b_fd("carbon_chain_dihedral_fd", 4, z_c4, x_c4, c_c4);

  /* Linear CO2 (triggers LinearAngle X/Y + regularized Rotation) */
  int z_co2[3] = {8, 6, 8};
  double x_co2[9] = {-1.16, 0.01, -0.01, 0.00, 0.00, 0.00, 1.16, -0.01, 0.01};
  int c_co2[3] = {1, 1, 1};
  check_wilson_b_fd("linear_co2_fd", 3, z_co2, x_co2, c_co2);

  /* Dihedral wrapping across +/- pi */
  {
    double before[12] = {0.00 * TRIC_ANG2BOHR,
                         1.40 * TRIC_ANG2BOHR,
                         0.00,
                         0.00,
                         0.00,
                         0.00,
                         1.45 * TRIC_ANG2BOHR,
                         0.00,
                         0.00,
                         1.45 * TRIC_ANG2BOHR,
                         -1.40 * TRIC_ANG2BOHR,
                         0.02 * TRIC_ANG2BOHR};
    double after[12];
    memcpy(after, before, sizeof(before));
    after[11] = -0.02 * TRIC_ANG2BOHR;
    double hmat[9] = {50.0, 0, 0, 0, 50.0, 0, 0, 0, 50.0};
    int pbc[3] = {0, 0, 0};
    tric_transform tf;
    CHECK(tric_transform_init(&tf, 4, z_c4, before, hmat, pbc, c_c4, 1.15, 0,
                              NULL, NULL, TRIC_COORD_GLOBAL) == TRIC_OK,
          "dihedral init");
    int dih_idx = -1;
    for (int i = 0; i < tf.frame.prims.nprims; ++i) {
      if (tf.frame.prims.items[i].type == TRIC_PRIM_DIHEDRAL)
        dih_idx = i;
    }
    CHECK(dih_idx >= 0, "dihedral primitive created");
    double v_bef[32], v_aft[32], pdiff[32];
    tric_prim_set_calculate(&tf.frame.prims, before, v_bef);
    tric_prim_set_calculate(&tf.frame.prims, after, v_aft);
    tric_prim_set_calc_diff(&tf.frame.prims, after, before, pdiff);
    CHECK(v_bef[dih_idx] > 3.0 && v_aft[dih_idx] < -3.0, "dihedral crosses pi");
    CHECK(pdiff[dih_idx] > 0.0 && pdiff[dih_idx] < 0.1,
          "wrapped dihedral diff small positive");
    tric_transform_free(&tf);
  }

  /* Large rotation reset test (water dimer rotated by 170 and -168 deg) */
  {
    double x_bohr[18], x_rot[18];
    for (int i = 0; i < 18; ++i)
      x_bohr[i] = x_wat[i] * TRIC_ANG2BOHR;
    memcpy(x_rot, x_bohr, sizeof(x_bohr));
    double axes[2][3] = {{0.2, -0.3, 0.9}, {-0.4, 0.8, 0.1}};
    double degs[2] = {170.0, -168.0};
    for (int w = 0; w < 2; ++w) {
      double an = tric_vec3_norm(axes[w]);
      double ax[3] = {axes[w][0] / an, axes[w][1] / an, axes[w][2] / an};
      double th = degs[w] * TRIC_PI / 180.0;
      double c = cos(th), s = sin(th);
      double R[9]; /* row-major */
      for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) {
          R[r * 3 + k] = (r == k ? c : 0.0) + (1.0 - c) * ax[r] * ax[k];
        }
      }
      R[0 * 3 + 1] -= s * ax[2];
      R[0 * 3 + 2] += s * ax[1];
      R[1 * 3 + 0] += s * ax[2];
      R[1 * 3 + 2] -= s * ax[0];
      R[2 * 3 + 0] -= s * ax[1];
      R[2 * 3 + 1] += s * ax[0];
      double mean[3] = {0, 0, 0};
      for (int a = 0; a < 3; ++a) {
        for (int k = 0; k < 3; ++k)
          mean[k] += x_rot[(3 * w + a) * 3 + k] / 3.0;
      }
      for (int a = 0; a < 3; ++a) {
        double d[3];
        for (int k = 0; k < 3; ++k)
          d[k] = x_rot[(3 * w + a) * 3 + k] - mean[k];
        for (int r = 0; r < 3; ++r) {
          x_rot[(3 * w + a) * 3 + r] = mean[r] + R[r * 3 + 0] * d[0] +
                                       R[r * 3 + 1] * d[1] +
                                       R[r * 3 + 2] * d[2];
        }
      }
    }
    double hmat[9] = {50.0, 0, 0, 0, 50.0, 0, 0, 0, 50.0};
    int pbc[3] = {0, 0, 0};
    tric_transform tf;
    CHECK(tric_transform_init(&tf, 6, z_wat, x_bohr, hmat, pbc, c_wat, 1.15, 0,
                              NULL, NULL, TRIC_COORD_GLOBAL) == TRIC_OK,
          "rot reset init");
    bool needs = false;
    CHECK(tric_transform_needs_reset(&tf, x_rot, &needs) == TRIC_OK && needs,
          "largeRots detected before reset");
    tric_frame next = {0};
    int status = tric_transform_prepare_frame(&tf, x_rot, &next);
    CHECK(status == TRIC_OK, "replacement frame prepared");
    CHECK(tf.frame.frame_id == 0 && next.frame_id == 1,
          "only replacement frame ID advanced");
    CHECK(tric_transform_needs_reset(&tf, x_rot, &needs) == TRIC_OK && needs,
          "preparing replacement leaves the live frame untouched");
    if (status == TRIC_OK) {
      tric_frame_free(&tf.frame);
      tf.frame = next;
      CHECK(tric_transform_needs_reset(&tf, x_rot, &needs) == TRIC_OK && !needs,
            "largeRots cleared after installing replacement");
    }
    tric_transform_free(&tf);
  }
}

/* =========================================================================
 * 4. Block vs Global DLC equivalence and 921-atom scaling check
 * ========================================================================= */
static void make_water_array(int count, int **z_out, double **x_out,
                             int **c_out) {
  int natoms = 3 * count;
  int *z = (int *)malloc((size_t)natoms * sizeof(int));
  double *x = (double *)malloc((size_t)(3 * natoms) * sizeof(double));
  int *c = (int *)malloc((size_t)natoms * sizeof(int));
  double water[9] = {0.0, 0.0, 0.0, 0.95, 0.0, 0.0, -0.24, 0.92, 0.10};
  for (int i = 0; i < count; ++i) {
    double ox = 4.0 * (i % 5);
    double oy = 4.0 * ((i / 5) % 4);
    double oz = 5.0 * (i / 20);
    z[3 * i + 0] = 8;
    z[3 * i + 1] = 1;
    z[3 * i + 2] = 1;
    c[3 * i + 0] = i + 1;
    c[3 * i + 1] = i + 1;
    c[3 * i + 2] = i + 1;
    for (int a = 0; a < 3; ++a) {
      x[(3 * i + a) * 3 + 0] = (ox + water[3 * a + 0]) * TRIC_ANG2BOHR;
      x[(3 * i + a) * 3 + 1] = (oy + water[3 * a + 1]) * TRIC_ANG2BOHR;
      x[(3 * i + a) * 3 + 2] = (oz + water[3 * a + 2]) * TRIC_ANG2BOHR;
    }
  }
  *z_out = z;
  *x_out = x;
  *c_out = c;
}

static void test_block_vs_global_dlc_and_large_system(void) {
  int count = 20;
  int natoms = 3 * count;
  int *z = NULL, *c = NULL;
  double *x = NULL;
  make_water_array(count, &z, &x, &c);
  double hmat[9] = {100.0, 0, 0, 0, 100.0, 0, 0, 0, 100.0};
  int pbc[3] = {0, 0, 0};

  tric_transform tf_glob, tf_blk;
  CHECK(tric_transform_init(&tf_glob, natoms, z, x, hmat, pbc, c, 1.15, 0, NULL,
                            NULL, TRIC_COORD_GLOBAL) == TRIC_OK,
        "global init");
  CHECK(tric_transform_init(&tf_blk, natoms, z, x, hmat, pbc, c, 1.15, 0, NULL,
                            NULL, TRIC_COORD_BLOCK) == TRIC_OK,
        "block init");
  CHECK(!tf_glob.frame.use_block && tf_blk.frame.use_block,
        "coord modes active");
  CHECK(tf_glob.frame.q_size == 3 * natoms && tf_blk.frame.q_size == 3 * natoms,
        "q_size == 3N");

  bool fr_g = false, fr_b = false;
  CHECK(tric_transform_has_full_rank(&tf_glob, x, &fr_g) == TRIC_OK && fr_g,
        "global full rank");
  CHECK(tric_transform_has_full_rank(&tf_blk, x, &fr_b) == TRIC_OK && fr_b,
        "block full rank");

  /* Compare tangent step and nonlinear realization for same Cartesian
   * perturbation */
  int nc = 3 * natoms;
  double *g_cart = (double *)malloc((size_t)nc * sizeof(double));
  double *g_glob =
      (double *)malloc((size_t)tf_glob.frame.q_size * sizeof(double));
  double *g_blk =
      (double *)malloc((size_t)tf_blk.frame.q_size * sizeof(double));
  double *dx_glob = (double *)malloc((size_t)nc * sizeof(double));
  double *dx_blk = (double *)malloc((size_t)nc * sizeof(double));
  double *t_glob = (double *)malloc((size_t)nc * sizeof(double));
  double *t_blk = (double *)malloc((size_t)nc * sizeof(double));
  for (int i = 0; i < nc; ++i)
    g_cart[i] = 1.0e-3 * sin((double)i + 0.3);

  CHECK(tric_transform_grad(&tf_glob, x, g_cart, g_glob) == TRIC_OK,
        "global grad");
  CHECK(tric_transform_grad(&tf_blk, x, g_cart, g_blk) == TRIC_OK,
        "block grad");
  /* Basis-invariant check: B_dlc^T G^+ g_q == g_cart (Wait: -step along
   * gradient!) */
  /* Actually compare Cartesian realization of dq = -0.1 * g_q -> invariant! */
  for (int i = 0; i < tf_glob.frame.q_size; ++i) {
    g_glob[i] *= -0.1;
    g_blk[i] *= -0.1;
  }
  CHECK(tric_transform_cart_step(&tf_glob, x, g_glob, dx_glob) == TRIC_OK,
        "global cart step");
  CHECK(tric_transform_cart_step(&tf_blk, x, g_blk, dx_blk) == TRIC_OK,
        "block cart step");
  double max_dx_diff = 0.0;
  for (int i = 0; i < nc; ++i) {
    double d = fabs(dx_glob[i] - dx_blk[i]);
    if (d > max_dx_diff)
      max_dx_diff = d;
  }
  CHECK(max_dx_diff < 1.0e-10, "block vs global linear cart step invariant");

  bool bork_g = true, bork_b = true;
  CHECK(tric_transform_attempt_realize(&tf_glob, x, g_glob, t_glob, &bork_g) ==
                TRIC_OK &&
            !bork_g,
        "global realize");
  CHECK(tric_transform_attempt_realize(&tf_blk, x, g_blk, t_blk, &bork_b) ==
                TRIC_OK &&
            !bork_b,
        "block realize");
  double max_t_diff = 0.0;
  for (int i = 0; i < nc; ++i) {
    double d = fabs(t_glob[i] - t_blk[i]);
    if (d > max_t_diff)
      max_t_diff = d;
  }
  CHECK(max_t_diff < 1.0e-9,
        "block vs global nonlinear realize target invariant");

  free(g_cart);
  free(g_glob);
  free(g_blk);
  free(dx_glob);
  free(dx_blk);
  free(t_glob);
  free(t_blk);
  tric_transform_free(&tf_glob);
  tric_transform_free(&tf_blk);
  free(z);
  free(x);
  free(c);

  /* Large 921-atom (307 water) auto block DLC + auto L-BFGS test */
  {
    int wcount = 307;
    int na = 3 * wcount; /* 921 atoms */
    int *lz = NULL, *lc = NULL;
    double *lx = NULL;
    make_water_array(wcount, &lz, &lx, &lc);
    double lh[9] = {200.0, 0, 0, 0, 200.0, 0, 0, 0, 200.0};
    tric_options lopt = default_opts(na);
    tric_handle *lhdl = NULL;
    CHECK(tric_create(&lopt, lz, lx, lh, pbc, lc, NULL, NULL, NULL, &lhdl) ==
              TRIC_OK,
          "921-atom create auto block+lbfgs");
    double *lg = (double *)malloc((size_t)(3 * na) * sizeof(double));
    double *lout = (double *)malloc((size_t)(3 * na) * sizeof(double));
    for (int i = 0; i < 3 * na; ++i)
      lg[i] = 1.0e-3 * cos((double)i);
    tric_result lres;
    int ltid = 0;
    CHECK(tric_observe(lhdl, 0, -1000.0, lx, lh, lg, NULL, &lres) == TRIC_OK,
          "921-atom observe 0");
    CHECK(tric_propose(lhdl, lout, NULL, &ltid) == TRIC_OK && ltid == 1,
          "921-atom propose 1");
    CHECK(tric_observe(lhdl, 1, -1000.5, lout, lh, lg, NULL, &lres) ==
                  TRIC_OK &&
              lres.accepted == 1,
          "921-atom observe 1 accepted");
    CHECK(lres.max_dr > 0.0 && lres.rms_dr > 0.0, "921-atom nonzero move");
    tric_destroy(lhdl);
    free(lg);
    free(lout);
    free(lz);
    free(lx);
    free(lc);
  }
}

/* =========================================================================
 * 5. Backend golden tests: dense BFGS vs L-BFGS, quality ratios, rejects
 * ========================================================================= */
static int norm_metric(void *ctx, const double *dq, double *rms_out,
                       bool *bork_out) {
  int n = *(const int *)ctx;
  *rms_out = tric_norm2(n, dq);
  *bork_out = false;
  return TRIC_OK;
}

static void test_backend_golden_and_lbfgs(void) {
  /* Frozen dense 4D trajectory from test_tric_geometric_backend.py:395-451 */
  int q = 4;
  double h0[16] = {0.22,  0.04, -0.01, 0.00, 0.04, 0.18,  0.03, -0.02,
                   -0.01, 0.03, 0.15,  0.02, 0.00, -0.02, 0.02, 0.12};
  double g0[4] = {0.8, -0.45, 0.3, -0.2};
  double g1[4] = {0.68, -0.30, 0.21, -0.11};
  double exp_dq1[4] = {-0.05801353411950321, 0.05610567386463058,
                       -0.04530256707111606, 0.03787163365802931};
  double exp_dq2[4] = {-0.11661307023039313, -0.01790126221682696,
                       0.01538344359903168, -0.07644793212063503};

  tric_backend be;
  CHECK(tric_backend_init(&be, q, TRIC_HESSIAN_DENSE, 10, 0.1, 0.01, 0.3,
                          1.0e-6, h0, NULL) == TRIC_OK,
        "dense backend init");
  CHECK(tric_backend_observe_initial(&be, 0.0, g0) == TRIC_OK,
        "dense observe 0");
  double dq1[4], exp_de1 = 0.0;
  CHECK(tric_backend_propose(&be, norm_metric, NULL, &q, dq1, &exp_de1) ==
            TRIC_OK,
        "dense propose 1");
  for (int i = 0; i < 4; ++i) {
    CHECK_CLOSE(dq1[i], exp_dq1[i], 2.0e-12, 2.0e-10, "dense golden dq1");
  }
  double realized[4];
  for (int i = 0; i < 4; ++i)
    realized[i] = 0.7 * dq1[i];
  double hr[4];
  tric_dgemm_nn(4, 1, 4, 1.0, h0, 4, realized, 4, 0.0, hr, 4);
  double pred = tric_dot(4, g0, realized) + 0.5 * tric_dot(4, realized, hr);
  bool acc = false;
  CHECK(tric_backend_observe_trial(&be, 0.8 * pred, g1, realized,
                                   tric_norm2(4, realized), &acc) == TRIC_OK,
        "dense observe 1");
  CHECK(acc && be.last_quality == TRIC_QUALITY_GOOD, "dense step 1 GOOD");
  CHECK_CLOSE(be.trust, sqrt(2.0) * 0.1, 1.0e-12, 1.0e-12,
              "dense trust grew by sqrt(2)");

  double dq2[4], exp_de2 = 0.0;
  CHECK(tric_backend_propose(&be, norm_metric, NULL, &q, dq2, &exp_de2) ==
            TRIC_OK,
        "dense propose 2");
  for (int i = 0; i < 4; ++i) {
    CHECK_CLOSE(dq2[i], exp_dq2[i], 2.0e-12, 2.0e-10, "dense golden dq2");
  }
  tric_backend_free(&be);

  /* Dense BFGS vs L-BFGS exact match before history truncation */
  {
    double init_diag[4] = {0.03, 0.05, 0.12, 0.30};
    double h_diag[16] = {0};
    for (int i = 0; i < 4; ++i)
      h_diag[i + 4 * i] = init_diag[i];
    double curv[4] = {0.3, 0.5, 0.7, 0.9};
    double grad[4] = {0.7, -1.1, 0.4, -0.2};

    tric_backend dense, lbfgs;
    CHECK(tric_backend_init(&dense, 4, TRIC_HESSIAN_DENSE, 10, 0.1, 0.01, 1.0,
                            1.0e-6, h_diag, init_diag) == TRIC_OK,
          "dense match init");
    CHECK(tric_backend_init(&lbfgs, 4, TRIC_HESSIAN_LBFGS, 10, 0.1, 0.01, 1.0,
                            1.0e-6, NULL, init_diag) == TRIC_OK,
          "lbfgs match init");
    tric_backend_observe_initial(&dense, 0.0, grad);
    tric_backend_observe_initial(&lbfgs, 0.0, grad);

    for (int step = 0; step < 4; ++step) {
      double dqd[4], dql[4], ded = 0.0, del = 0.0;
      CHECK(tric_backend_propose(&dense, norm_metric, NULL, &q, dqd, &ded) ==
                TRIC_OK,
            "dense prop");
      CHECK(tric_backend_propose(&lbfgs, norm_metric, NULL, &q, dql, &del) ==
                TRIC_OK,
            "lbfgs prop");
      for (int i = 0; i < 4; ++i) {
        CHECK_CLOSE(dql[i], dqd[i], 2.0e-12, 1.0e-10, "lbfgs matches dense dq");
      }
      CHECK_CLOSE(del, ded, 2.0e-13, 1.0e-10,
                  "lbfgs matches dense expected dE");
      double next_g[4];
      for (int i = 0; i < 4; ++i)
        next_g[i] = grad[i] + curv[i] * dqd[i];
      double next_e = dense.accepted_e + ded;
      bool ad = false, al = false;
      CHECK(tric_backend_observe_trial(&dense, next_e, next_g, dqd,
                                       tric_norm2(4, dqd), &ad) == TRIC_OK &&
                ad,
            "dense obs");
      CHECK(tric_backend_observe_trial(&lbfgs, next_e, next_g, dql,
                                       tric_norm2(4, dql), &al) == TRIC_OK &&
                al,
            "lbfgs obs");
      memcpy(grad, next_g, sizeof(grad));
    }
    CHECK(lbfgs.lbfgs_count == 4, "lbfgs stored 4 pairs");
    tric_backend_free(&dense);
    tric_backend_free(&lbfgs);
  }

  /* Rejected trials leave the accepted point available to the host. */
  {
    tric_options opt = default_opts(3);
    opt.hessian_mode = TRIC_HESSIAN_LBFGS;
    int z[3] = {8, 1, 1};
    double x[9] = {1.0, 1.0, 1.0, 2.8, 1.0, 1.0, 0.55, 2.75, 1.0};
    double hmat[9] = {30.0, 0, 0, 0, 30.0, 0, 0, 0, 30.0};
    int pbc[3] = {1, 1, 1};
    int cids[3] = {1, 1, 1};
    double grad[9] = {-0.05, 0.0, 0.0, 0.025, -0.01, 0.0, 0.025, 0.01, 0.0};
    tric_handle *h = NULL;
    CHECK(tric_create(&opt, z, x, hmat, pbc, cids, NULL, NULL, NULL, &h) ==
              TRIC_OK,
          "reject test create");
    tric_result res;
    CHECK(tric_observe(h, 0, 0.0, x, hmat, grad, NULL, &res) == TRIC_OK,
          "reject obs 0");
    double tx[9];
    int tid = 0;
    for (int r = 0; r < 5; ++r) {
      CHECK(tric_propose(h, tx, NULL, &tid) == TRIC_OK, "reject propose");
      CHECK(tric_observe(h, tid, 10.0, tx, hmat, grad, NULL, &res) == TRIC_OK,
            "reject observe");
      CHECK(res.accepted == 0 && res.max_dr == 0.0 && res.rms_dr == 0.0,
            "step rejected");
    }
    CHECK(tric_propose(h, tx, NULL, &tid) == TRIC_OK,
          "host can continue after five rejections");
    CHECK(tric_observe(h, tid, -1.0, tx, hmat, grad, NULL, &res) == TRIC_OK &&
              res.accepted == 1,
          "downhill step accepted after rejections");
    tric_destroy(h);
  }
}

/* =========================================================================
 * 6. Skew-cell Cartesian & fractional constraints + max_displacement cap
 * ========================================================================= */
static void test_constraints_skew_cell_and_cap(void) {
  /* Triclinic skewed cell */
  double hmat[9] = {16.0, 0.0, 0.0, 3.0, 16.0, 0.0, 1.0, 1.0, 16.0};
  double hinv[9];
  CHECK(tric_mat3_inv(hmat, hinv) == TRIC_OK, "skew inv");
  int z[3] = {8, 1, 1};
  double x[9] = {2.0, 2.0, 2.0, 3.8, 2.0, 2.0, 1.55, 3.75, 2.0};
  int pbc[3] = {1, 1, 1};
  int cids[3] = {1, 1, 1};
  /* Fix fractional y of atom 0, and Cartesian z of atom 1 */
  int ff[9] = {0, 1, 0, 0, 0, 0, 0, 0, 0};
  int fc[9] = {0, 0, 0, 0, 0, 1, 0, 0, 0};

  tric_options opt = default_opts(3);
  opt.max_displacement = 0.04; /* strict per-atom cap in bohr */
  tric_handle *h = NULL;
  CHECK(tric_create(&opt, z, x, hmat, pbc, cids, fc, ff, NULL, &h) == TRIC_OK,
        "constraint create");

  double grad[9] = {0.5, -0.7, 0.4, -0.3, 0.6, -0.8, -0.2, 0.1, 0.4};
  tric_result res;
  CHECK(tric_observe(h, 0, 0.0, x, hmat, grad, NULL, &res) == TRIC_OK,
        "constraint obs 0");

  double tx[9];
  int tid = 0;
  CHECK(tric_propose(h, tx, NULL, &tid) == TRIC_OK, "constraint propose 1");

  /* Check atom 0 fractional y preserved */
  double s0[3], s1[3];
  tric_mat3_mul_vec(hinv, &x[0], s0);
  tric_mat3_mul_vec(hinv, &tx[0], s1);
  CHECK_CLOSE(s1[1], s0[1], 1.0e-12, 0.0,
              "skew cell fixed fractional y preserved");
  CHECK(fabs(s1[0] - s0[0]) > 1.0e-6 || fabs(s1[2] - s0[2]) > 1.0e-6,
        "atom 0 free frac axes moved");

  /* Check atom 1 Cartesian z preserved */
  CHECK_CLOSE(tx[5], x[5], 1.0e-12, 0.0, "fixed Cartesian z preserved");

  /* Check max_displacement cap */
  double max_atom = 0.0;
  for (int i = 0; i < 3; ++i) {
    double d[3] = {tx[3 * i] - x[3 * i], tx[3 * i + 1] - x[3 * i + 1],
                   tx[3 * i + 2] - x[3 * i + 2]};
    double dn = tric_vec3_norm(d);
    if (dn > max_atom)
      max_atom = dn;
  }
  CHECK(max_atom > 0.0 && max_atom <= 0.04 + 1.0e-6,
        "per-atom max_displacement cap enforced");
  tric_destroy(h);
}

/* =========================================================================
 * 7. Variable-cell joint relaxation (z-only, in-plane iso, ortho, full 6-DOF)
 * ========================================================================= */
static void eval_harmonic_crystal(const double *x, const double hmat[9],
                                  const double *s_eq, const double h_eq[9],
                                  int nstrain, const double *strain_basis,
                                  double *e_out, double *g_out,
                                  double *sg_out) {
  /* E = 0.5 * k_atom * sum ||H (s_i - s_eq_i)||^2 + 0.5 * k_cell * ||eps||_F^2
   * where eps = polar_log(H * H_eq^{-1})
   * Computed analytically for atoms + central FD for exact strain gradient
   * conjugacy! */
  double k_atom = 0.08;
  double k_cell = 8.0;
  double hinv[9], heq_inv[9];
  tric_mat3_inv(hmat, hinv);
  tric_mat3_inv(h_eq, heq_inv);

  /* Atom energy & Cartesian gradient */
  double e_atom = 0.0;
  for (int i = 0; i < 6; ++i) {
    double s[3], ds[3], dr[3];
    tric_mat3_mul_vec(hinv, &x[3 * i], s);
    for (int d = 0; d < 3; ++d)
      ds[d] = s[d] - s_eq[3 * i + d];
    tric_mat3_mul_vec(hmat, ds, dr);
    e_atom += 0.5 * k_atom * tric_vec3_dot(dr, dr);
    g_out[3 * i + 0] = k_atom * dr[0];
    g_out[3 * i + 1] = k_atom * dr[1];
    g_out[3 * i + 2] = k_atom * dr[2];
  }

  /* Cell energy */
  double fmat[9], eps[9];
  tric_mat3_mul(hmat, heq_inv, fmat);
  tric_mat3_polar_log(fmat, eps);
  double e_cell = 0.0;
  for (int m = 0; m < 9; ++m)
    e_cell += 0.5 * k_cell * eps[m] * eps[m];
  *e_out = e_atom + e_cell;

  /* Exact total strain derivative dE/d(eta_k) at fixed fractional s via central
   * FD */
  double s_cur[18];
  for (int i = 0; i < 6; ++i)
    tric_mat3_mul_vec(hinv, &x[3 * i], &s_cur[3 * i]);
  double fd_h = 1.0e-6;
  for (int k = 0; k < nstrain; ++k) {
    double ep[9], em[9], expp[9], expm[9], hp[9], hm[9];
    for (int m = 0; m < 9; ++m) {
      ep[m] = fd_h * strain_basis[9 * k + m];
      em[m] = -fd_h * strain_basis[9 * k + m];
    }
    tric_mat3_sym_expm(ep, expp);
    tric_mat3_sym_expm(em, expm);
    tric_mat3_mul(expp, hmat, hp);
    tric_mat3_mul(expm, hmat, hm);

    double val[2] = {0.0, 0.0};
    const double *hs[2] = {hp, hm};
    for (int side = 0; side < 2; ++side) {
      double ea = 0.0;
      for (int i = 0; i < 6; ++i) {
        double ds[3] = {s_cur[3 * i + 0] - s_eq[3 * i + 0],
                        s_cur[3 * i + 1] - s_eq[3 * i + 1],
                        s_cur[3 * i + 2] - s_eq[3 * i + 2]};
        double dr[3];
        tric_mat3_mul_vec(hs[side], ds, dr);
        ea += 0.5 * k_atom * tric_vec3_dot(dr, dr);
      }
      double fm[9], el[9];
      tric_mat3_mul(hs[side], heq_inv, fm);
      tric_mat3_polar_log(fm, el);
      double ec = 0.0;
      for (int m = 0; m < 9; ++m)
        ec += 0.5 * k_cell * el[m] * el[m];
      val[side] = ea + ec;
    }
    sg_out[k] = (val[0] - val[1]) / (2.0 * fd_h);
  }
}

static void test_variable_cell_modes(void) {
  /* 2 water molecules in a triclinic cell */
  int z[6] = {8, 1, 1, 8, 1, 1};
  int cids[6] = {1, 1, 1, 2, 2, 2};
  int pbc[3] = {1, 1, 1};
  double h_eq[9] = {12.0, 0.0, 0.0, 0.4, 12.0, 0.0, 0.2, 0.4, 14.0};
  double x_eq[18] = {3.00, 3.00, 4.00, 3.00, 4.80, 4.00, 4.60, 2.40, 4.00,
                     7.00, 7.00, 8.00, 7.00, 8.80, 8.00, 8.60, 6.40, 8.00};
  double heq_inv[9], s_eq[18];
  tric_mat3_inv(h_eq, heq_inv);
  for (int i = 0; i < 6; ++i)
    tric_mat3_mul_vec(heq_inv, &x_eq[3 * i], &s_eq[3 * i]);

  /* Perturbed initial cell (+2% zz, +1% xx, +0.5% xy shear) and atoms */
  double init_eps[9] = {0.010, 0.005, 0.000, 0.005, 0.000,
                        0.000, 0.000, 0.000, 0.020};
  double exp0[9], h0[9];
  tric_mat3_sym_expm(init_eps, exp0);
  tric_mat3_mul(exp0, h_eq, h0);
  double x0[18];
  for (int i = 0; i < 6; ++i) {
    double s_pert[3] = {s_eq[3 * i + 0] + 0.004 * ((i % 2) ? 1.0 : -1.0),
                        s_eq[3 * i + 1] - 0.003 * ((i % 3) ? 1.0 : -1.0),
                        s_eq[3 * i + 2] + 0.005 * ((i < 3) ? 1.0 : -1.0)};
    tric_mat3_mul_vec(h0, s_pert, &x0[3 * i]);
  }

  /* Polar log round-trip check */
  {
    double f[9], logf[9];
    tric_mat3_mul(h0, heq_inv, f);
    CHECK(tric_mat3_polar_log(f, logf) == TRIC_OK, "polar_log ok");
    for (int m = 0; m < 9; ++m) {
      CHECK_CLOSE(logf[m], init_eps[m], 1.0e-12, 1.0e-12,
                  "polar_log exact roundtrip");
    }
  }

  /* Case A: Z-only strain (nstrain=1) */
  {
    double basis_z[9] = {0, 0, 0, 0, 0, 0, 0, 0, 1};
    tric_options opt = default_opts(6);
    opt.nstrain = 1;
    tric_handle *h = NULL;
    CHECK(tric_create(&opt, z, x0, h0, pbc, cids, NULL, NULL, basis_z, &h) ==
              TRIC_OK,
          "z-only create");
    double e = 0.0, g[18], sg[1];
    eval_harmonic_crystal(x0, h0, s_eq, h_eq, 1, basis_z, &e, g, sg);
    tric_result res;
    CHECK(tric_observe(h, 0, e, x0, h0, g, sg, &res) == TRIC_OK,
          "z-only obs 0");
    double cx[18], ch[9];
    memcpy(cx, x0, sizeof(x0));
    memcpy(ch, h0, sizeof(h0));
    int tid = 0;
    CHECK(tric_propose(h, cx, ch, &tid) == TRIC_OK, "z-only propose 1");
    /* In z-only mode, x and y rows of H must remain unchanged! */
    CHECK_CLOSE(ch[0], h0[0], 1.0e-12, 0.0, "z-only preserves h[0,0]");
    CHECK_CLOSE(ch[3], h0[3], 1.0e-12, 0.0, "z-only preserves h[0,1]");
    CHECK_CLOSE(ch[4], h0[4], 1.0e-12, 0.0, "z-only preserves h[1,1]");
    CHECK(fabs(ch[8] - h0[8]) > 1.0e-5, "z-only updates h[2,2]");
    tric_destroy(h);
  }

  /* Case B: Full 6-DOF symmetric strain relaxation to convergence */
  {
    double basis_full[54] = {
        1, 0, 0, 0, 0, 0, 0, 0, 0, /* xx */
        0, 0, 0, 0, 1, 0, 0, 0, 0, /* yy */
        0, 0, 0, 0, 0, 0, 0, 0, 1, /* zz */
        0, 1, 0, 1, 0, 0, 0, 0, 0, /* xy */
        0, 0, 1, 0, 0, 0, 1, 0, 0, /* xz */
        0, 0, 0, 0, 0, 1, 0, 1, 0  /* yz */
    };
    tric_options opt = default_opts(6);
    opt.nstrain = 6;
    tric_handle *h = NULL;
    CHECK(tric_create(&opt, z, x0, h0, pbc, cids, NULL, NULL, basis_full, &h) ==
              TRIC_OK,
          "full 6-DOF create");
    double e0 = 0.0, e = 0.0, g[18], sg[6];
    eval_harmonic_crystal(x0, h0, s_eq, h_eq, 6, basis_full, &e0, g, sg);
    tric_result res;
    CHECK(tric_observe(h, 0, e0, x0, h0, g, sg, &res) == TRIC_OK, "full obs 0");
    double tx[18], th[9];
    double cur_e = e0;
    int accepted_steps = 0;
    for (int iter = 0; iter < 40; ++iter) {
      int tid = 0;
      CHECK(tric_propose(h, tx, th, &tid) == TRIC_OK, "full propose");
      eval_harmonic_crystal(tx, th, s_eq, h_eq, 6, basis_full, &e, g, sg);
      CHECK(tric_observe(h, tid, e, tx, th, g, sg, &res) == TRIC_OK,
            "full observe");
      if (res.accepted) {
        accepted_steps++;
        cur_e = e;
      }
      if (cur_e < 1.0e-10)
        break;
    }
    CHECK(accepted_steps > 0, "full 6-DOF made accepted steps");
    CHECK(cur_e < 1.0e-8,
          "full 6-DOF converged harmonic crystal energy < 1e-8");
    tric_destroy(h);
  }

  /* Case C: In-plane isotropic (xx=yy coupled, zz independent -> nstrain=2) */
  {
    double basis_iso[18] = {
        1, 0, 0, 0, 1, 0, 0, 0, 0, /* xx + yy */
        0, 0, 0, 0, 0, 0, 0, 0, 1  /* zz */
    };
    tric_options opt = default_opts(6);
    opt.nstrain = 2;
    opt.hessian_mode = TRIC_HESSIAN_LBFGS;
    tric_handle *h = NULL;
    CHECK(tric_create(&opt, z, x0, h0, pbc, cids, NULL, NULL, basis_iso, &h) ==
              TRIC_OK,
          "in-plane iso create");
    double e = 0.0, g[18], sg[2];
    eval_harmonic_crystal(x0, h0, s_eq, h_eq, 2, basis_iso, &e, g, sg);
    tric_result res;
    CHECK(tric_observe(h, 0, e, x0, h0, g, sg, &res) == TRIC_OK, "iso obs 0");
    double tx[18], th[9];
    int tid = 0;
    CHECK(tric_propose(h, tx, th, &tid) == TRIC_OK, "iso propose 1");
    /* Verify strain tensor has eps_xx == eps_yy and zero off-diagonals */
    double h0inv[9], f[9], eps[9];
    tric_mat3_inv(h0, h0inv);
    tric_mat3_mul(th, h0inv, f);
    tric_mat3_polar_log(f, eps);
    CHECK_CLOSE(eps[0], eps[4], 1.0e-12, 1.0e-12,
                "in-plane iso eps_xx == eps_yy");
    CHECK_CLOSE(eps[1], 0.0, 1.0e-12, 0.0, "in-plane iso eps_xy == 0");
    CHECK_CLOSE(eps[2], 0.0, 1.0e-12, 0.0, "in-plane iso eps_xz == 0");
    CHECK_CLOSE(eps[5], 0.0, 1.0e-12, 0.0, "in-plane iso eps_yz == 0");
    tric_destroy(h);
  }
}

/* =========================================================================
 * 8. Fixed-cell periodic water dimer convergence across PBC (dense & L-BFGS)
 * ========================================================================= */
static void test_fixed_cell_periodic_convergence(void) {
  int z[6] = {8, 1, 1, 8, 1, 1};
  int cids[6] = {1, 1, 1, 2, 2, 2};
  int pbc[3] = {1, 1, 1};
  double hmat[9] = {8.0 * TRIC_ANG2BOHR, 0, 0, 0, 9.0 * TRIC_ANG2BOHR, 0, 0, 0,
                    10.0 * TRIC_ANG2BOHR};
  /* Water A straddles x periodic boundary! */
  double x_eq[18] = {
      7.80 * TRIC_ANG2BOHR, 1.00 * TRIC_ANG2BOHR, 1.00 * TRIC_ANG2BOHR,
      0.75 * TRIC_ANG2BOHR, 1.00 * TRIC_ANG2BOHR, 1.00 * TRIC_ANG2BOHR,
      7.56 * TRIC_ANG2BOHR, 1.92 * TRIC_ANG2BOHR, 1.10 * TRIC_ANG2BOHR,
      3.00 * TRIC_ANG2BOHR, 5.00 * TRIC_ANG2BOHR, 5.00 * TRIC_ANG2BOHR,
      3.95 * TRIC_ANG2BOHR, 5.00 * TRIC_ANG2BOHR, 5.00 * TRIC_ANG2BOHR,
      2.76 * TRIC_ANG2BOHR, 5.92 * TRIC_ANG2BOHR, 5.10 * TRIC_ANG2BOHR};
  double x0[18];
  for (int i = 0; i < 18; ++i)
    x0[i] = x_eq[i] + 0.08 * sin((double)i + 0.5);

  tric_cell_ctx cctx;
  tric_cell_ctx_init(&cctx, hmat, pbc);

  for (int mode = 1; mode <= 2; ++mode) {
    for (int cmode = 1; cmode <= 2; ++cmode) {
      tric_options opt = default_opts(6);
      opt.hessian_mode = mode;
      opt.coordinate_mode = cmode;
      tric_handle *h = NULL;
      CHECK(tric_create(&opt, z, x0, hmat, pbc, cids, NULL, NULL, NULL, &h) ==
                TRIC_OK,
            "fixed periodic create");

      double g[18], e = 0.0;
      for (int i = 0; i < 6; ++i) {
        double raw[3] = {x0[3 * i] - x_eq[3 * i],
                         x0[3 * i + 1] - x_eq[3 * i + 1],
                         x0[3 * i + 2] - x_eq[3 * i + 2]};
        double d[3];
        tric_mic_vec(&cctx, raw, d);
        e += 0.5 * 0.1 * tric_vec3_dot(d, d);
        g[3 * i] = 0.1 * d[0];
        g[3 * i + 1] = 0.1 * d[1];
        g[3 * i + 2] = 0.1 * d[2];
      }
      tric_result res;
      CHECK(tric_observe(h, 0, e, x0, hmat, g, NULL, &res) == TRIC_OK,
            "fixed obs 0");

      double tx[18];
      double cur_e = e;
      /* LAPACK roundoff changes the late BFGS trajectory. Test the energy
       * criterion, allowing headroom in the iteration budget across vendors. */
      const double energy_threshold = 1.0e-10;
      for (int iter = 0; iter < 60 && cur_e >= energy_threshold; ++iter) {
        int tid = 0;
        CHECK(tric_propose(h, tx, NULL, &tid) == TRIC_OK, "fixed propose");
        e = 0.0;
        for (int i = 0; i < 6; ++i) {
          double raw[3] = {tx[3 * i] - x_eq[3 * i],
                           tx[3 * i + 1] - x_eq[3 * i + 1],
                           tx[3 * i + 2] - x_eq[3 * i + 2]};
          double d[3];
          tric_mic_vec(&cctx, raw, d);
          e += 0.5 * 0.1 * tric_vec3_dot(d, d);
          g[3 * i] = 0.1 * d[0];
          g[3 * i + 1] = 0.1 * d[1];
          g[3 * i + 2] = 0.1 * d[2];
        }
        CHECK(tric_observe(h, tid, e, tx, hmat, g, NULL, &res) == TRIC_OK,
              "fixed observe");
        if (res.accepted)
          cur_e = e;
      }
      CHECK(cur_e < energy_threshold,
            "fixed periodic water dimer converged < 1e-10");
      tric_destroy(h);
    }
  }
}

/* =========================================================================
 * 9. Transparent error semantics (no silent overrides / over-protection)
 * ========================================================================= */
static void test_no_silent_overprotection(void) {
  /* 9a. Invalid init_hessian_diag must fail with TRIC_ERR_NUMERICAL */
  {
    tric_backend be;
    double nan_diag[2] = {NAN, 1.0};
    double zero_diag[2] = {0.0, 1.0};
    CHECK(tric_backend_init(&be, 2, TRIC_HESSIAN_LBFGS, 5, 0.1, 1.0e-4, 1.0,
                            1.0e-6, NULL, nan_diag) == TRIC_ERR_NUMERICAL,
          "backend_init rejects NaN init_hessian_diag");
    CHECK(tric_backend_init(&be, 2, TRIC_HESSIAN_LBFGS, 5, 0.1, 1.0e-4, 1.0,
                            1.0e-6, NULL, zero_diag) == TRIC_ERR_NUMERICAL,
          "backend_init rejects non-positive init_hessian_diag");
  }

  /* 9b. Uphill TRIC_QUALITY_REJECT step at trust_min must be rejected */
  {
    tric_backend be;
    double diag[2] = {1.0, 1.0};
    double grad[2] = {1.0, 0.0};
    double dq[2] = {-1.0e-4, 0.0};
    CHECK(tric_backend_init(&be, 2, TRIC_HESSIAN_DENSE, 5, 1.0e-4, 1.0e-4, 1.0,
                            1.0e-6, NULL, diag) == TRIC_OK,
          "init backend at trust_min");
    CHECK(tric_backend_observe_initial(&be, 0.0, grad) == TRIC_OK,
          "observe initial");
    be.has_pending = true;
    /* pred_de ~ -1e-4, actual_de = +2e-4 => ratio = -2.0 (TRIC_QUALITY_REJECT)
     * and energy > old_e, |dE| > energy_tol => MUST be rejected even at trust_min */
    bool accepted = true;
    CHECK(tric_backend_observe_trial(&be, 2.0e-4, grad, dq, 1.0e-4,
                                     &accepted) == TRIC_OK,
          "observe uphill reject at trust_min");
    CHECK(!accepted, "uphill bad step at trust_min is NOT silently accepted");

    /* Small noise below energy_tolerance is still retained */
    be.has_pending = true;
    accepted = false;
    double dq_tiny[2] = {-1.0e-7, 0.0};
    CHECK(tric_backend_observe_trial(&be, 2.0e-7, grad, dq_tiny, 1.0e-7,
                                     &accepted) == TRIC_OK,
          "observe within energy_tolerance");
    CHECK(accepted, "step within energy_tolerance is retained");
    tric_backend_free(&be);
  }

  /* 9c. Variable-cell propose_cell must propagate TRIC_ERR_NUMERICAL on indefinite H */
  {
    tric_backend be;
    double bad_h[4] = {-1.0, 0.0, 0.0, -1.0};
    double diag[2] = {1.0, 1.0};
    double grad[2] = {0.5, 0.5};
    double dq[2] = {0.0, 0.0};
    CHECK(tric_backend_init(&be, 2, TRIC_HESSIAN_DENSE, 5, 0.1, 1.0e-4, 1.0,
                            1.0e-6, bad_h, diag) == TRIC_OK,
          "init indefinite cell backend");
    CHECK(tric_backend_observe_initial(&be, 0.0, grad) == TRIC_OK,
          "observe initial cell");
    CHECK(tric_backend_propose_cell(&be, 1, dq) == TRIC_ERR_NUMERICAL,
          "propose_cell returns TRIC_ERR_NUMERICAL instead of -0.1 fallback");
    tric_backend_free(&be);
  }
}

int main(void) {
  test_abi_validation_and_state_machine();
  test_mic_skewed_and_partial_pbc();
  test_primitives_and_analytic_b_fd();
  test_block_vs_global_dlc_and_large_system();
  test_backend_golden_and_lbfgs();
  test_constraints_skew_cell_and_cap();
  test_variable_cell_modes();
  test_fixed_cell_periodic_convergence();
  test_no_silent_overprotection();

  if (g_failures == 0) {
    printf("ALL LIBTRIC UNIT TESTS PASSED\n");
    return 0;
  }
  fprintf(stderr, "LIBTRIC UNIT TESTS FAILED: %d failure(s)\n", g_failures);
  return 1;
}
