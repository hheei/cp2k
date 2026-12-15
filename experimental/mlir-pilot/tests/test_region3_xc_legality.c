/*----------------------------------------------------------------------------*/
/*  Region 3 XC GGA Legality & Numerical Correctness Test (ASan/UBSan + OMP)  */
/*  Verifies all 13 MLIR Schedule-Library XC kernels + C bridge across:       */
/*    - sizes n in {0, 1, 17, 63, 64, 65, 199, 1024, 4123} (tail + OMP paths) */
/*    - Pre-LibXC UKS (all 4 combinations of has_nt x has_drho_tot) & RKS     */
/*    - Post-LibXC UKS (spin-only optB86b & full PBE, idir=1,2,3, drho_cutoff)*/
/*    - Post-LibXC RKS (single-pass div+scale, drho_cutoff clamping)          */
/*    - G-space ig_mul_ortho (dir0 in {0,1,2}, accum={0,1}, Nyquist zeroing,  */
/*      NaN-poison overwrite verification)                                    */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_xc.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double g_max_err = 0.0;

static void check_arr(const char *tag, int64_t n, const double *got,
                      const double *ref, double tol) {
  double merr = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    if (isnan(got[i]) || isinf(got[i])) {
      fprintf(stderr, "FAIL [%s]: NaN/Inf at i=%lld\n", tag, (long long)i);
      exit(1);
    }
    double d = fabs(got[i] - ref[i]);
    if (d > merr)
      merr = d;
  }
  if (merr > g_max_err)
    g_max_err = merr;
  if (merr > tol) {
    fprintf(stderr, "FAIL [%s]: max_err=%.3e > tol=%.3e (n=%lld)\n", tag, merr,
            tol, (long long)n);
    exit(1);
  }
}

static void fill_vec(double *p, int64_t n, double scale, int seed) {
  for (int64_t i = 0; i < n; ++i) {
    uint64_t x = (uint64_t)(i + 1) * 6364136223846793005ULL +
                 (uint64_t)seed * 1442695040888963407ULL;
    double u = ((double)((x >> 11) & 0xFFFFFFFFULL) / 4294967296.0) * 2.0 - 1.0;
    p[i] = scale * u;
  }
}

static void test_size(int64_t n) {
  const size_t sz = (size_t)(n > 0 ? n : 1);
  double *ax = calloc(sz, sizeof(double));
  double *ay = calloc(sz, sizeof(double));
  double *az = calloc(sz, sizeof(double));
  double *bx = calloc(sz, sizeof(double));
  double *by = calloc(sz, sizeof(double));
  double *bz = calloc(sz, sizeof(double));
  fill_vec(ax, n, 1.3, 1);
  fill_vec(ay, n, 1.7, 2);
  fill_vec(az, n, 0.9, 3);
  fill_vec(bx, n, 1.1, 4);
  fill_vec(by, n, 0.8, 5);
  fill_vec(bz, n, 1.5, 6);
  if (n > 2) {
    /* Force exact-zero gradient point to test drho_cutoff clamping */
    ax[0] = ay[0] = az[0] = 0.0;
    bx[1] = by[1] = bz[1] = 1e-15;
  }

  /* 1. Pre-LibXC UKS (all 4 combinations) */
  double *na = calloc(sz, sizeof(double)), *nb = calloc(sz, sizeof(double));
  double *nt = calloc(sz, sizeof(double));
  double *tx = calloc(sz, sizeof(double)), *ty = calloc(sz, sizeof(double)),
         *tz = calloc(sz, sizeof(double));
  double *na_r = calloc(sz, sizeof(double)), *nb_r = calloc(sz, sizeof(double));
  double *nt_r = calloc(sz, sizeof(double));
  double *tx_r = calloc(sz, sizeof(double)), *ty_r = calloc(sz, sizeof(double)),
         *tz_r = calloc(sz, sizeof(double));

  for (int64_t i = 0; i < n; ++i) {
    na_r[i] = sqrt(ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i]);
    nb_r[i] = sqrt(bx[i] * bx[i] + by[i] * by[i] + bz[i] * bz[i]);
    tx_r[i] = ax[i] + bx[i];
    ty_r[i] = ay[i] + by[i];
    tz_r[i] = az[i] + bz[i];
    nt_r[i] = sqrt(tx_r[i] * tx_r[i] + ty_r[i] * ty_r[i] + tz_r[i] * tz_r[i]);
  }

  for (int has_nt = 0; has_nt <= 1; ++has_nt) {
    for (int has_drho = 0; has_drho <= 1; ++has_drho) {
      for (int64_t i = 0; i < n; ++i)
        na[i] = nb[i] = nt[i] = tx[i] = ty[i] = tz[i] = NAN;
      cp2k_mlir_xc_grad_norm_lsd(n, has_nt, has_drho, ax, ay, az, bx, by, bz,
                                 na, nb, has_nt ? nt : na,
                                 has_drho ? tx : na, has_drho ? ty : na,
                                 has_drho ? tz : na);
      check_arr("grad_norm_lsd.na", n, na, na_r, 1e-14);
      check_arr("grad_norm_lsd.nb", n, nb, nb_r, 1e-14);
      if (has_nt)
        check_arr("grad_norm_lsd.nt", n, nt, nt_r, 1e-14);
      if (has_drho) {
        check_arr("grad_norm_lsd.tx", n, tx, tx_r, 1e-14);
        check_arr("grad_norm_lsd.ty", n, ty, ty_r, 1e-14);
        check_arr("grad_norm_lsd.tz", n, tz, tz_r, 1e-14);
      }
    }
  }

  /* 2. Pre-LibXC RKS (both modes) */
  for (int has_drho = 0; has_drho <= 1; ++has_drho) {
    for (int64_t i = 0; i < n; ++i)
      nt[i] = tx[i] = ty[i] = tz[i] = NAN;
    cp2k_mlir_xc_grad_norm_rks(n, has_drho, ax, ay, az, nt,
                               has_drho ? tx : nt, has_drho ? ty : nt,
                               has_drho ? tz : nt);
    check_arr("grad_norm_rks.nt", n, nt, na_r, 1e-14);
    if (has_drho) {
      check_arr("grad_norm_rks.tx", n, tx, ax, 1e-14);
      check_arr("grad_norm_rks.ty", n, ty, ay, 1e-14);
      check_arr("grad_norm_rks.tz", n, tz, az, 1e-14);
    }
  }

  /* 3. Post-LibXC UKS (both spin-only and full PBE across idir=1,2,3) */
  const double cut = 1e-10;
  double *da0 = calloc(sz, sizeof(double)), *db0 = calloc(sz, sizeof(double)),
         *dt0 = calloc(sz, sizeof(double));
  fill_vec(da0, n, 0.5, 11);
  fill_vec(db0, n, 0.4, 12);
  fill_vec(dt0, n, 0.3, 13);
  double *da = calloc(sz, sizeof(double)), *db = calloc(sz, sizeof(double)),
         *dt = calloc(sz, sizeof(double));
  double *tmp_c = calloc(sz * 2, sizeof(double));
  double *ref_c = calloc(sz * 2, sizeof(double));
  const double *dra_arr[3] = {ax, ay, az};
  const double *drb_arr[3] = {bx, by, bz};

  for (int has_tot = 0; has_tot <= 1; ++has_tot) {
    memcpy(da, da0, (size_t)n * sizeof(double));
    memcpy(db, db0, (size_t)n * sizeof(double));
    memcpy(dt, dt0, (size_t)n * sizeof(double));
    for (int idir = 0; idir < 3; ++idir) {
      for (int64_t i = 0; i < 2 * n; ++i)
        tmp_c[i] = NAN;
      cp2k_mlir_xc_post_div_pack_lsd(n, idir == 0 ? 1 : 0, has_tot, cut,
                                     da, na_r, db, nb_r,
                                     has_tot ? dt : da, has_tot ? nt_r : na_r,
                                     dra_arr[idir], drb_arr[idir], tmp_c);
      for (int64_t i = 0; i < n; ++i) {
        double fa = -da0[i] / (na_r[i] > cut ? na_r[i] : cut);
        double fb = -db0[i] / (nb_r[i] > cut ? nb_r[i] : cut);
        double ft = has_tot ? (-dt0[i] / (nt_r[i] > cut ? nt_r[i] : cut)) : 0.0;
        double va = dra_arr[idir][i], vb = drb_arr[idir][i];
        ref_c[2 * i] = fa * va + (has_tot ? ft * (va + vb) : 0.0);
        ref_c[2 * i + 1] = fb * vb + (has_tot ? ft * (va + vb) : 0.0);
      }
      check_arr(has_tot ? "post_div_pack_full" : "post_div_pack_spin",
                2 * n, tmp_c, ref_c, 1e-13);
    }
  }

  /* 4. Post-LibXC RKS single-pass */
  double *rx = calloc(sz, sizeof(double)), *ry = calloc(sz, sizeof(double)),
         *rz = calloc(sz, sizeof(double));
  double *rx_r = calloc(sz, sizeof(double)), *ry_r = calloc(sz, sizeof(double)),
         *rz_r = calloc(sz, sizeof(double));
  memcpy(rx, ax, (size_t)n * sizeof(double));
  memcpy(ry, ay, (size_t)n * sizeof(double));
  memcpy(rz, az, (size_t)n * sizeof(double));
  cp2k_mlir_xc_post_div_scale_rks(n, cut, dt0, na_r, rx, ry, rz);
  for (int64_t i = 0; i < n; ++i) {
    double ft = -dt0[i] / (na_r[i] > cut ? na_r[i] : cut);
    rx_r[i] = ax[i] * ft;
    ry_r[i] = ay[i] * ft;
    rz_r[i] = az[i] * ft;
  }
  check_arr("post_div_scale_rks.x", n, rx, rx_r, 1e-13);
  check_arr("post_div_scale_rks.y", n, ry, ry_r, 1e-13);
  check_arr("post_div_scale_rks.z", n, rz, rz_r, 1e-13);

  /* 5. G-space ig_mul_ortho (overwrite with NaN poison + accumulate, dir0=0,1,2) */
  int32_t *g_hat = calloc(sz * 3, sizeof(int32_t));
  double *zin = calloc(sz * 2, sizeof(double));
  fill_vec(zin, 2 * n, 0.7, 21);
  const int32_t nyq = -64;
  for (int64_t i = 0; i < n; ++i) {
    g_hat[3 * i + 0] = (int32_t)(((i * 7) % 128) - 64);
    g_hat[3 * i + 1] = (int32_t)(((i * 11 + 3) % 128) - 64);
    g_hat[3 * i + 2] = (int32_t)(((i * 13 + 5) % 128) - 64);
  }
  if (n > 0) {
    g_hat[0] = nyq;
    g_hat[3 * (n - 1) + 2] = nyq;
  }
  const double b_dirs[3] = {0.213, 0.317, 0.149};
  for (int64_t i = 0; i < 2 * n; ++i) {
    tmp_c[i] = NAN;
    ref_c[i] = 0.0;
  }
  for (int d = 0; d < 3; ++d) {
    const int accum = (d > 0) ? 1 : 0;
    cp2k_mlir_xc_ig_mul_ortho(n, d, b_dirs[d], nyq, g_hat, zin, tmp_c, accum);
    for (int64_t i = 0; i < n; ++i) {
      int32_t k = g_hat[3 * i + d];
      double g = (k == nyq) ? 0.0 : b_dirs[d] * (double)k;
      double dr = -g * zin[2 * i + 1];
      double di = g * zin[2 * i];
      if (accum) {
        ref_c[2 * i] += dr;
        ref_c[2 * i + 1] += di;
      } else {
        ref_c[2 * i] = dr;
        ref_c[2 * i + 1] = di;
      }
    }
    check_arr(accum ? "ig_mul_ortho.accum" : "ig_mul_ortho.over",
              2 * n, tmp_c, ref_c, 1e-13);
  }

  free(ax); free(ay); free(az); free(bx); free(by); free(bz);
  free(na); free(nb); free(nt); free(tx); free(ty); free(tz);
  free(na_r); free(nb_r); free(nt_r); free(tx_r); free(ty_r); free(tz_r);
  free(da0); free(db0); free(dt0); free(da); free(db); free(dt);
  free(tmp_c); free(ref_c);
  free(rx); free(ry); free(rz); free(rx_r); free(ry_r); free(rz_r);
  free(g_hat); free(zin);
}

int main(void) {
  const int64_t sizes[] = {0, 1, 17, 63, 64, 65, 199, 1024, 4123};
  const int ns = (int)(sizeof(sizes) / sizeof(sizes[0]));
  for (int s = 0; s < ns; ++s) {
    test_size(sizes[s]);
  }
  printf("PASS test_region3_xc_legality (%d sizes, max_err=%.3e)\n", ns,
         g_max_err);
  return 0;
}
