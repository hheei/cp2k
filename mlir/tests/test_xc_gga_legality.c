/*----------------------------------------------------------------------------*/
/*  CP2K MLIR — XC GGA Legality & Numerical Correctness Test (ASan/UBSan+OMP) */
/*  Verifies all 13 MLIR Schedule-Library XC kernels + C bridge across:       */
/*    - sizes n in {0, 1, 17, 63, 64, 65, 199, 1024, 4123} (tail + OMP paths) */
/*    - Pre-LibXC UKS (all 4 combinations of has_nt x has_drho_tot) & RKS     */
/*    - Post-LibXC UKS (spin-only optB86b & full PBE, idir=1,2,3, drho_cutoff)*/
/*    - Post-LibXC RKS (single-pass div+scale, drho_cutoff clamping)          */
/*    - G-space ig_mul_ortho (dir0 in {0,1,2}, accum={0,1}, Nyquist zeroing,  */
/*      NaN-poison overwrite verification)                                    */
/*----------------------------------------------------------------------------*/
#include "cp2k_xc_c_api.h"

#ifdef HAVE_LIBXC
#include <xc.h>
#endif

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
                                 na, nb, has_nt ? nt : na, has_drho ? tx : na,
                                 has_drho ? ty : na, has_drho ? tz : na);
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
    cp2k_mlir_xc_grad_norm_rks(n, has_drho, ax, ay, az, nt, has_drho ? tx : nt,
                               has_drho ? ty : nt, has_drho ? tz : nt);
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
      cp2k_mlir_xc_post_div_pack_lsd(n, idir == 0 ? 1 : 0, has_tot, cut, da,
                                     na_r, db, nb_r, has_tot ? dt : da,
                                     has_tot ? nt_r : na_r, dra_arr[idir],
                                     drb_arr[idir], tmp_c);
      for (int64_t i = 0; i < n; ++i) {
        double fa = -da0[i] / (na_r[i] > cut ? na_r[i] : cut);
        double fb = -db0[i] / (nb_r[i] > cut ? nb_r[i] : cut);
        double ft = has_tot ? (-dt0[i] / (nt_r[i] > cut ? nt_r[i] : cut)) : 0.0;
        double va = dra_arr[idir][i], vb = drb_arr[idir][i];
        ref_c[2 * i] = fa * va + (has_tot ? ft * (va + vb) : 0.0);
        ref_c[2 * i + 1] = fb * vb + (has_tot ? ft * (va + vb) : 0.0);
      }
      check_arr(has_tot ? "post_div_pack_full" : "post_div_pack_spin", 2 * n,
                tmp_c, ref_c, 1e-13);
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

  /* 5. G-space ig_mul_ortho (overwrite with NaN poison + accumulate,
   * dir0=0,1,2) */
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
    check_arr(accum ? "ig_mul_ortho.accum" : "ig_mul_ortho.over", 2 * n, tmp_c,
              ref_c, 1e-13);
  }

  free(ax);
  free(ay);
  free(az);
  free(bx);
  free(by);
  free(bz);
  free(na);
  free(nb);
  free(nt);
  free(tx);
  free(ty);
  free(tz);
  free(na_r);
  free(nb_r);
  free(nt_r);
  free(tx_r);
  free(ty_r);
  free(tz_r);
  free(da0);
  free(db0);
  free(dt0);
  free(da);
  free(db);
  free(dt);
  free(tmp_c);
  free(ref_c);
  free(rx);
  free(ry);
  free(rz);
  free(rx_r);
  free(ry_r);
  free(rz_r);
  free(g_hat);
  free(zin);
}

#ifdef HAVE_LIBXC
int cp2k_libxc_is_checked_unpol(const void *func_ptr, const int expected_id);
void *cp2k_libxc_create_checked_unpol(const int func_id);
void cp2k_libxc_destroy(void *func_ptr);

static void cb_lda_exc_vxc(const void *f, size_t np, const double *rho,
                           double *zk, double *vrho) {
  xc_lda_exc_vxc((const xc_func_type *)f, np, rho, zk, vrho);
}

static void cb_gga_exc_vxc(const void *f, size_t np, const double *rho,
                           const double *sigma, double *zk, double *vrho,
                           double *vsigma) {
  xc_gga_exc_vxc((const xc_func_type *)f, np, rho, sigma, zk, vrho, vsigma);
}

static void test_libxc_checked_unpol_gating(void) {
  if (cp2k_libxc_create_checked_unpol(1) != NULL ||
      cp2k_libxc_create_checked_unpol(101) != NULL) {
    fprintf(stderr, "FAIL: unexpected ID accepted by checked_unpol\n");
    exit(1);
  }
  void *f12 = cp2k_libxc_create_checked_unpol(12);
  void *f171 = cp2k_libxc_create_checked_unpol(171);
  if (!f12 || !f171 || !cp2k_libxc_is_checked_unpol(f12, 12) ||
      !cp2k_libxc_is_checked_unpol(f171, 171) ||
      cp2k_libxc_is_checked_unpol(f12, 171)) {
    fprintf(stderr, "FAIL: valid checked_unpol handle rejected\n");
    exit(1);
  }
  cp2k_libxc_destroy(f12);
  cp2k_libxc_destroy(f171);

  xc_func_type fp;
  if (xc_func_init(&fp, 12, XC_POLARIZED) != 0 ||
      cp2k_libxc_is_checked_unpol(&fp, 12) != 0) {
    fprintf(stderr, "FAIL: polarized handle accepted by checked_unpol\n");
    exit(1);
  }
  xc_func_end(&fp);

  xc_func_type fu;
  if (xc_func_init(&fu, 171, XC_UNPOLARIZED) != 0 ||
      cp2k_libxc_is_checked_unpol(&fu, 171) != 1) {
    fprintf(stderr, "FAIL: unpol 171 init failed\n");
    exit(1);
  }
  double orig_dens = fu.dens_threshold, orig_sig = fu.sigma_threshold;
  fu.dens_threshold = 1e-12;
  if (cp2k_libxc_is_checked_unpol(&fu, 171) != 0) {
    fprintf(stderr, "FAIL: modified dens_threshold accepted\n");
    exit(1);
  }
  fu.dens_threshold = orig_dens;
  fu.sigma_threshold = 1e-18;
  if (cp2k_libxc_is_checked_unpol(&fu, 171) != 0) {
    fprintf(stderr, "FAIL: modified sigma_threshold accepted\n");
    exit(1);
  }
  fu.sigma_threshold = orig_sig;
  double bad_p[3] = {0.1, 0.1, 0.8};
  xc_func_set_ext_params(&fu, bad_p);
  if (cp2k_libxc_is_checked_unpol(&fu, 171) != 0) {
    fprintf(stderr, "FAIL: non-default ext_params accepted\n");
    exit(1);
  }
  xc_func_end(&fu);
}

static void test_libxc_mlir_fast(void) {
  xc_func_type f_lda, f_gga;
  if (xc_func_init(&f_lda, 12, XC_POLARIZED) != 0 ||
      xc_func_init(&f_gga, 171, XC_POLARIZED) != 0) {
    fprintf(stderr, "FAIL: xc_func_init failed\n");
    exit(1);
  }
  const size_t sizes[] = {0, 1, 17, 63, 64, 65, 199, 512};
  double max_rel_lda = 0.0, max_rel_gga = 0.0;
  for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); ++is) {
    const size_t np = sizes[is];
    const size_t sz = np > 0 ? np : 1;
    double *rho = calloc(2 * sz, sizeof(double));
    double *sig = calloc(3 * sz, sizeof(double));
    double *zk_g = calloc(sz, sizeof(double)),
           *zk_r = calloc(sz, sizeof(double));
    double *vr_g = calloc(2 * sz, sizeof(double)),
           *vr_r = calloc(2 * sz, sizeof(double));
    double *vs_g = calloc(3 * sz, sizeof(double)),
           *vs_r = calloc(3 * sz, sizeof(double));

    for (size_t i = 0; i < np; ++i) {
      if (np >= 256 && i >= 64 && i < 128) {
        /* Pure vacuum 64-pt tile */
        rho[2 * i] = 1e-20;
        rho[2 * i + 1] = 1e-20;
        sig[3 * i] = sig[3 * i + 1] = sig[3 * i + 2] = 0.0;
      } else if (i % 17 == 0) {
        /* Extreme spin polarization (falls back to LibXC) */
        rho[2 * i] = 0.25;
        rho[2 * i + 1] = 1e-5;
        sig[3 * i] = 0.04;
        sig[3 * i + 1] = 0.0;
        sig[3 * i + 2] = 1e-12;
      } else if (i % 17 == 1) {
        /* Huge sigma (u >= 1e16 -> falls back to LibXC) */
        rho[2 * i] = 1e-7;
        rho[2 * i + 1] = 1e-7;
        sig[3 * i] = 1e8;
        sig[3 * i + 1] = 0.0;
        sig[3 * i + 2] = 1e8;
      } else {
        uint64_t h =
            (uint64_t)(i + 1) * 6364136223846793005ULL + 1442695040888963407ULL;
        double u1 = (double)((h >> 11) & 0xFFFFULL) / 65536.0;
        double u2 = (double)((h >> 27) & 0xFFFFULL) / 65536.0;
        double u3 = (double)((h >> 43) & 0xFFFFULL) / 65536.0;
        double r_tot = pow(10.0, -9.0 + 11.0 * u1);
        double frac = 0.15 + 0.7 * u2;
        rho[2 * i] = r_tot * frac;
        rho[2 * i + 1] = r_tot * (1.0 - frac);
        double s_base = pow(r_tot, 8.0 / 3.0) * (0.01 + 5.0 * u3);
        sig[3 * i] = s_base;
        sig[3 * i + 1] = 0.3 * s_base;
        sig[3 * i + 2] = 0.8 * s_base;
      }
    }

    xc_lda_exc_vxc(&f_lda, np, rho, zk_r, vr_r);
    cp2k_mlir_xc_lda_c_pw_pol_fast(&f_lda, np, rho, zk_g, vr_g, cb_lda_exc_vxc);
    for (size_t i = 0; i < np; ++i) {
      double a0 = fabs(zk_g[i] - zk_r[i]);
      double a1 = fabs(vr_g[2 * i] - vr_r[2 * i]);
      double a2 = fabs(vr_g[2 * i + 1] - vr_r[2 * i + 1]);
      double e0 = a0 / (fabs(zk_r[i]) + 1e-2);
      double e1 = a1 / (fabs(vr_r[2 * i]) + 1e-2);
      double e2 = a2 / (fabs(vr_r[2 * i + 1]) + 1e-2);
      double em = fmax(e0, fmax(e1, e2));
      if (em > max_rel_lda)
        max_rel_lda = em;
      if (a0 > 1e-14 + 1e-13 * fabs(zk_r[i]) ||
          a1 > 1e-14 + 1e-13 * fabs(vr_r[2 * i]) ||
          a2 > 1e-14 + 1e-13 * fabs(vr_r[2 * i + 1])) {
        fprintf(stderr,
                "FAIL [lda_c_pw_pol]: np=%zu i=%zu abs=(%.3e,%.3e,%.3e)\n", np,
                i, a0, a1, a2);
        exit(1);
      }
    }

    xc_gga_exc_vxc(&f_gga, np, rho, sig, zk_r, vr_r, vs_r);
    cp2k_mlir_xc_gga_x_optb86b_pol_fast(&f_gga, np, rho, sig, zk_g, vr_g, vs_g,
                                        cb_gga_exc_vxc);
    for (size_t i = 0; i < np; ++i) {
      double e0 = fabs(zk_g[i] - zk_r[i]) / (fabs(zk_r[i]) + 1e-30);
      double e1 = fabs(vr_g[2 * i] - vr_r[2 * i]) / (fabs(vr_r[2 * i]) + 1e-30);
      double e2 = fabs(vr_g[2 * i + 1] - vr_r[2 * i + 1]) /
                  (fabs(vr_r[2 * i + 1]) + 1e-30);
      double e3 = fabs(vs_g[3 * i] - vs_r[3 * i]) / (fabs(vs_r[3 * i]) + 1e-30);
      double e4 = fabs(vs_g[3 * i + 1] - vs_r[3 * i + 1]);
      double e5 = fabs(vs_g[3 * i + 2] - vs_r[3 * i + 2]) /
                  (fabs(vs_r[3 * i + 2]) + 1e-30);
      double em = fmax(fmax(e0, fmax(e1, e2)), fmax(e3, fmax(e4, e5)));
      if (em > max_rel_gga)
        max_rel_gga = em;
      if (em > 1e-13) {
        fprintf(stderr, "FAIL [gga_x_optb86b_pol]: np=%zu i=%zu rel=%.3e\n", np,
                i, em);
        exit(1);
      }
    }
    free(rho);
    free(sig);
    free(zk_g);
    free(zk_r);
    free(vr_g);
    free(vr_r);
    free(vs_g);
    free(vs_r);
  }
  xc_func_end(&f_lda);
  xc_func_end(&f_gga);

  /* Unpolarized (RKS) fast paths vs LibXC 7.0.0 */
  test_libxc_checked_unpol_gating();
  xc_func_type f_lda_u, f_gga_u;
  if (xc_func_init(&f_lda_u, 12, XC_UNPOLARIZED) != 0 ||
      xc_func_init(&f_gga_u, 171, XC_UNPOLARIZED) != 0) {
    fprintf(stderr, "FAIL: unpol xc_func_init failed\n");
    exit(1);
  }
  double max_rel_lda_u = 0.0, max_rel_gga_u = 0.0;
  for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); ++is) {
    const size_t np = sizes[is];
    const size_t sz = np > 0 ? np : 1;
    double *rho = calloc(sz, sizeof(double));
    double *sig = calloc(sz, sizeof(double));
    double *zk_g = calloc(sz, sizeof(double)),
           *zk_r = calloc(sz, sizeof(double));
    double *vr_g = calloc(sz, sizeof(double)),
           *vr_r = calloc(sz, sizeof(double));
    double *vs_g = calloc(sz, sizeof(double)),
           *vs_r = calloc(sz, sizeof(double));

    for (size_t i = 0; i < np; ++i) {
      if (np >= 256 && i < 64) {
        /* All-valid 64-lane interior tile (zero rejected lanes, incl. (1e-6, 1e-25)) */
        if (i == 0) {
          rho[i] = 1e-6;
          sig[i] = 1e-25;
        } else {
          double u1 = (double)i / 64.0;
          double r_tot = pow(10.0, -9.0 + 11.0 * u1);
          rho[i] = r_tot;
          sig[i] = pow(r_tot, 8.0 / 3.0) * (0.05 + 2.0 * u1);
        }
      } else if (np >= 256 && i >= 64 && i < 128) {
        /* Pure vacuum 64-pt tile */
        rho[i] = 1e-20;
        sig[i] = 0.0;
      } else if (i % 19 == 0) {
        /* Near dens_thr / low sigma edge */
        rho[i] = 1.0001e-15;
        sig[i] = 1e-30;
      } else if (i % 19 == 1) {
        /* Below dens_thr edge */
        rho[i] = 0.999e-15;
        sig[i] = 1e-18;
      } else if (i % 19 == 2) {
        /* Huge sigma (u >= 1e16 -> scalar LibXC fallback) */
        rho[i] = 1e-7;
        sig[i] = 1e8;
      } else if (i % 19 == 3) {
        /* Squared sigma_thr interior check: (1e-6, 1e-25) */
        rho[i] = 1e-6;
        sig[i] = 1e-25;
      } else if (i % 19 == 4) {
        /* Zero sigma */
        rho[i] = 1e-3;
        sig[i] = 0.0;
      } else {
        uint64_t h =
            (uint64_t)(i + 1) * 6364136223846793005ULL + 1442695040888963407ULL;
        double u1 = (double)((h >> 11) & 0xFFFFULL) / 65536.0;
        double u3 = (double)((h >> 43) & 0xFFFFULL) / 65536.0;
        double r_tot = pow(10.0, -16.0 + 18.0 * u1);
        rho[i] = r_tot;
        sig[i] = pow(r_tot, 8.0 / 3.0) * (0.01 + 5.0 * u3);
      }
    }

    xc_lda_exc_vxc(&f_lda_u, np, rho, zk_r, vr_r);
    cp2k_mlir_xc_lda_c_pw_unpol_fast(&f_lda_u, np, rho, zk_g, vr_g,
                                     cb_lda_exc_vxc);
    for (size_t i = 0; i < np; ++i) {
      if (!isfinite(zk_g[i]) || !isfinite(zk_r[i]) || !isfinite(vr_g[i]) ||
          !isfinite(vr_r[i])) {
        fprintf(stderr, "FAIL [lda_c_pw_unpol]: non-finite at np=%zu i=%zu\n",
                np, i);
        exit(1);
      }
      double a0 = fabs(zk_g[i] - zk_r[i]);
      double a1 = fabs(vr_g[i] - vr_r[i]);
      double e0 = a0 / (fabs(zk_r[i]) + 1e-2);
      double e1 = a1 / (fabs(vr_r[i]) + 1e-2);
      double em = fmax(e0, e1);
      if (em > max_rel_lda_u)
        max_rel_lda_u = em;
      double tol_lda = (rho[i] < 1e-9) ? 1e-13 : 1e-14;
      if (a0 > tol_lda + 1e-13 * fabs(zk_r[i]) ||
          a1 > tol_lda + 1e-13 * fabs(vr_r[i])) {
        fprintf(stderr,
                "FAIL [lda_c_pw_unpol]: np=%zu i=%zu r=%.3e abs=(%.3e,%.3e)\n",
                np, i, rho[i], a0, a1);
        exit(1);
      }
    }

    xc_gga_exc_vxc(&f_gga_u, np, rho, sig, zk_r, vr_r, vs_r);
    cp2k_mlir_xc_gga_x_optb86b_unpol_fast(&f_gga_u, np, rho, sig, zk_g, vr_g,
                                          vs_g, cb_gga_exc_vxc);
    for (size_t i = 0; i < np; ++i) {
      if (!isfinite(zk_g[i]) || !isfinite(zk_r[i]) || !isfinite(vr_g[i]) ||
          !isfinite(vr_r[i]) || !isfinite(vs_g[i]) || !isfinite(vs_r[i])) {
        fprintf(stderr,
                "FAIL [gga_x_optb86b_unpol]: non-finite at np=%zu i=%zu\n", np,
                i);
        exit(1);
      }
      double e0 = fabs(zk_g[i] - zk_r[i]) / (fabs(zk_r[i]) + 1e-30);
      double e1 = fabs(vr_g[i] - vr_r[i]) / (fabs(vr_r[i]) + 1e-30);
      double e2 = fabs(vs_g[i] - vs_r[i]) / (fabs(vs_r[i]) + 1e-30);
      double em = fmax(e0, fmax(e1, e2));
      if (em > max_rel_gga_u)
        max_rel_gga_u = em;
      if (em > 1e-13) {
        fprintf(stderr,
                "FAIL [gga_x_optb86b_unpol]: np=%zu i=%zu r=%.3e s=%.3e "
                "rel=%.3e\n",
                np, i, rho[i], sig[i], em);
        exit(1);
      }
    }
    free(rho);
    free(sig);
    free(zk_g);
    free(zk_r);
    free(vr_g);
    free(vr_r);
    free(vs_g);
    free(vs_r);
  }
  xc_func_end(&f_lda_u);
  xc_func_end(&f_gga_u);

  printf("PASS LibXC MLIR fast-paths (pol: lda_c_pw=%.2e, gga_x_optb86b=%.2e; "
         "unpol: lda_c_pw=%.2e, gga_x_optb86b=%.2e)\n",
         max_rel_lda, max_rel_gga, max_rel_lda_u, max_rel_gga_u);
}
#endif

int main(void) {
  const int64_t sizes[] = {0, 1, 17, 63, 64, 65, 199, 1024, 4123};
  const int ns = (int)(sizeof(sizes) / sizeof(sizes[0]));
  for (int s = 0; s < ns; ++s) {
    test_size(sizes[s]);
  }
#ifdef HAVE_LIBXC
  test_libxc_mlir_fast();
#endif
  printf("PASS test_xc_gga_legality (%d sizes, max_err=%.3e)\n", ns, g_max_err);
  return 0;
}
