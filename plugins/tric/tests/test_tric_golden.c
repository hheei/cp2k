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
              "FAIL [%s:%d]: %s (got %.12e, expected %.12e, err %.3e)\n",      \
              __FILE__, __LINE__, (msg), _a, _b, _err);                        \
      g_failures++;                                                            \
    }                                                                          \
  } while (0)

/* Frozen upstream geomeTRIC 1.1.1 golden values for water dimer */
static void test_golden_water_dimer(void) {
  int z[6] = {8, 1, 1, 8, 1, 1};
  int cids[6] = {1, 1, 1, 2, 2, 2};
  double x_ang[18] = {0.00, 0.00, 0.00, 0.95, 0.00, 0.00, -0.24, 0.92, 0.10,
                      4.00, 0.30, 0.20, 4.90, 0.40, 0.20, 3.80,  1.20, 0.35};
  double x_bohr[18];
  for (int i = 0; i < 18; ++i)
    x_bohr[i] = x_ang[i] * TRIC_ANG2BOHR;

  double hmat[9] = {50.0, 0, 0, 0, 50.0, 0, 0, 0, 50.0};
  int pbc[3] = {0, 0, 0};

  tric_transform tf;
  CHECK(tric_transform_init(&tf, 6, z, x_bohr, hmat, pbc, cids, 1.15, 0, NULL,
                            NULL, TRIC_COORD_GLOBAL) == TRIC_OK,
        "water golden init");
  CHECK(tf.frame.prims.nprims == 18 && tf.frame.q_size == 18,
        "water golden dimensions 18/18");

  double pvals[18];
  CHECK(tric_prim_set_calculate(&tf.frame.prims, x_bohr, pvals) == TRIC_OK,
        "water prim calc");
  /* First 4 distances, 2 angles, 6 translations, 6 rotations (zeros) */
  CHECK_CLOSE(pvals[0], 0.95 * TRIC_ANG2BOHR, 1.0e-12, 1.0e-12,
              "water d(O1-H1)");
  CHECK_CLOSE(pvals[1],
              sqrt(0.24 * 0.24 + 0.92 * 0.92 + 0.10 * 0.10) * TRIC_ANG2BOHR,
              1.0e-12, 1.0e-12, "water d(O1-H2)");
  CHECK_CLOSE(pvals[12], 0.0, 1.0e-12, 0.0, "water rot A1 == 0");
  CHECK_CLOSE(pvals[17], 0.0, 1.0e-12, 0.0, "water rot C2 == 0");

  /* Exact gradient + back-transform roundtrip */
  double req_prim[18];
  for (int i = 0; i < 18; ++i)
    req_prim[i] = 0.012 * sin((double)i + 0.25);
  double req_dq[18], real_dq[18], target[18];
  tric_dgemm_tn(18, 1, 18, 1.0, tf.frame.vecs, 18, req_prim, 18, 0.0, req_dq,
                18);
  bool bork = true;
  CHECK(tric_transform_attempt_realize(&tf, x_bohr, req_dq, target, &bork) ==
                TRIC_OK &&
            !bork,
        "water golden realize");
  CHECK(tric_transform_diff(&tf, target, x_bohr, real_dq) == TRIC_OK,
        "water golden diff");
  for (int i = 0; i < 18; ++i) {
    CHECK_CLOSE(real_dq[i], req_dq[i], 1.0e-7, 1.0e-7,
                "water realized_dq matches requested_dq");
  }

  tric_transform_free(&tf);
}

/* Two joint BFGS proposals from tric-plugin fce401c (Z_ONLY, atomic units). */
static void test_golden_joint_cell(void) {
  int z[6] = {8, 1, 1, 8, 1, 1};
  int cids[6] = {1, 1, 1, 2, 2, 2};
  int pbc[3] = {1, 1, 1};
  double h0[9] = {12.0, 0, 0, 0.4, 12.0, 0, 0.2, 0.4, 14.0};
  double x0[18] = {3.0, 3.0, 4.0, 3.0, 4.8, 4.0, 4.6, 2.4, 4.0,
                   7.0, 7.0, 8.0, 7.0, 8.8, 8.0, 8.6, 6.4, 8.0};
  double basis_z[9] = {0, 0, 0, 0, 0, 0, 0, 0, 1};

  tric_options opt;
  memset(&opt, 0, sizeof(opt));
  opt.natoms = 6;
  opt.nstrain = 1;
  opt.coordinate_mode = TRIC_COORD_GLOBAL;
  tric_handle *h = NULL;
  CHECK(tric_create(&opt, z, x0, h0, pbc, cids, NULL, NULL, basis_z, &h) ==
            TRIC_OK,
        "joint golden create");
  if (!h)
    return;

  const double target[2][18] = {
      {2.985807390143, 2.997694584297, 4.017292283553, 3.016704781301,
       4.805507983859, 4.025699169731, 4.578027927942, 2.372140310340,
       4.009974098434, 7.008468696049, 7.005347554754, 8.047267929403,
       6.989961346598, 8.795707442896, 8.028969328503, 8.612373844534,
       6.424416800883, 8.060784298501},
      {2.968996995716, 2.991879939318, 4.011041753446, 3.035222500852,
       4.815316256463, 4.030369870987, 4.554624775620, 2.340656478219,
       3.994487146088, 7.018482370958, 7.014465888664, 8.050428300328,
       6.980266809111, 8.785245457520, 8.007548867173, 8.624099952050,
       6.454158939594, 8.079729388520}};
  double x[18], cell[9];
  memcpy(x, x0, sizeof(x));
  memcpy(cell, h0, sizeof(cell));
  int trial = 0;
  for (int step = 0; step < 2; ++step) {
    double grad[18];
    for (int i = 0; i < 18; ++i) {
      grad[i] = 0.02 * sin(i + 1.0) + 0.8 * (x[i] - x0[i]);
    }
    double strain_grad =
        -tric_mat3_det(cell) * TRIC_KB2AU * 23.0 * 1.37 / (1.0 + 0.2 * step);
    tric_result result;
    CHECK(tric_observe(h, trial, -1.0 + step, x, cell, grad, &strain_grad,
                       &result) == TRIC_OK,
          "joint golden observation");
    CHECK(result.accepted == 1, "joint BFGS accepts uphill observation");
    CHECK(tric_propose(h, x, cell, &trial) == TRIC_OK, "joint golden proposal");
    for (int i = 0; i < 18; ++i) {
      CHECK_CLOSE(x[i], target[step][i], 2.0e-9, 0.0,
                  "joint golden coordinates");
    }
    CHECK_CLOSE(cell[8], h0[8] * exp(0.005 * (step + 1)), 1.0e-12, 0.0,
                "joint strain cap");
  }

  tric_destroy(h);
}

/* Pair cutoff override test */
static void test_pair_cutoff_override(void) {
  /* Two C atoms at 4.0 bohr (normally unbonded) forced bonded via pair_cutoffs
   */
  int z[2] = {6, 6};
  double x[6] = {0.0, 0.0, 0.0, 4.0, 0.0, 0.0};
  double hmat[9] = {30.0, 0, 0, 0, 30.0, 0, 0, 0, 30.0};
  int pbc[3] = {0, 0, 0};
  int cids[2] = {1, 1};
  int pair_el[2] = {6, 6};
  double pair_cut[1] = {4.5};

  tric_options opt;
  memset(&opt, 0, sizeof(opt));
  opt.natoms = 2;
  /* Without pair cutoff, unbonded 2-atom cluster is rank-deficient (5 < 6) */
  tric_handle *h = NULL;
  CHECK(tric_create(&opt, z, x, hmat, pbc, cids, NULL, NULL, NULL, &h) ==
            TRIC_ERR_NUMERICAL,
        "unbonded 2-atom cluster without pair cutoff is rank-deficient");

  /* With pair cutoff 4.5 bohr, bond is formed -> full rank (6 == 6)! */
  opt.npair_cutoffs = 1;
  opt.pair_elements = pair_el;
  opt.pair_cutoffs = pair_cut;
  CHECK(tric_create(&opt, z, x, hmat, pbc, cids, NULL, NULL, NULL, &h) ==
            TRIC_OK,
        "pair cutoff creates bond and yields full rank");
  tric_destroy(h);
}

int main(void) {
  test_golden_water_dimer();
  test_golden_joint_cell();
  test_pair_cutoff_override();
  if (g_failures == 0) {
    printf("ALL LIBTRIC GOLDEN TESTS PASSED\n");
    return 0;
  }
  fprintf(stderr, "LIBTRIC GOLDEN TESTS FAILED: %d failure(s)\n", g_failures);
  return 1;
}
