/*----------------------------------------------------------------------------*/
/*  CP2K HPC — XC GGA Legality & Numerical Correctness Test (ASan/UBSan+OMP) */
/*  Verifies all 13 C++20 XC kernels + C bridge across:       */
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

#include <fenv.h>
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
      cp2k_hpc_xc_grad_norm_lsd(n, has_nt, has_drho, ax, ay, az, bx, by, bz,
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
    cp2k_hpc_xc_grad_norm_rks(n, has_drho, ax, ay, az, nt, has_drho ? tx : nt,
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
      cp2k_hpc_xc_post_div_pack_lsd(n, idir == 0 ? 1 : 0, has_tot, cut, da,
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
  cp2k_hpc_xc_post_div_scale_rks(n, cut, dt0, na_r, rx, ry, rz);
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
    cp2k_hpc_xc_ig_mul_ortho(n, d, b_dirs[d], nyq, g_hat, zin, tmp_c, accum);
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

static void test_libxc_hpc_fast(void) {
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
    cp2k_hpc_xc_lda_c_pw_pol_fast(&f_lda, np, rho, zk_g, vr_g, cb_lda_exc_vxc);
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
    cp2k_hpc_xc_gga_x_optb86b_pol_fast(&f_gga, np, rho, sig, zk_g, vr_g, vs_g,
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
    cp2k_hpc_xc_lda_c_pw_unpol_fast(&f_lda_u, np, rho, zk_g, vr_g,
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
    cp2k_hpc_xc_gga_x_optb86b_unpol_fast(&f_gga_u, np, rho, sig, zk_g, vr_g,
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

  printf("PASS LibXC C++20 fast-paths (pol: lda_c_pw=%.2e, gga_x_optb86b=%.2e; "
         "unpol: lda_c_pw=%.2e, gga_x_optb86b=%.2e)\n",
         max_rel_lda, max_rel_gga, max_rel_lda_u, max_rel_gga_u);
}

extern int cp2k_libxc_fused_optb86b_pw92_available(int is_pol);
extern void cp2k_libxc_fused_optb86b_pw92_unpol(
    int64_t np, double rho_cutoff, double drho_cutoff, const double *rho,
    const double *drx, const double *dry, const double *drz, double *vxc,
    double *f_tot, int32_t want_drho_tot, double *tot_x, double *tot_y,
    double *tot_z, double *exc_sum);
extern void cp2k_libxc_fused_optb86b_pw92_pol(
    int64_t np, double rho_cutoff, double drho_cutoff, const double *rhoa,
    const double *rhob, double *drax, double *dray, double *draz, double *drbx,
    double *drby, double *drbz, double *vxca, double *vxcb,
    int32_t want_drho_tot, double *dtotx, double *dtoty, double *dtotz,
    double *exc_sum);

static void test_fused_optb86b_pw92(void) {
  if (!cp2k_libxc_fused_optb86b_pw92_available(0) ||
      !cp2k_libxc_fused_optb86b_pw92_available(1)) {
    fprintf(stderr, "FAIL [fused_optb86b_pw92]: expected available on LibXC 7\n");
    exit(1);
  }
  xc_func_type f_lda_u, f_gga_u, f_lda_p, f_gga_p;
  if (xc_func_init(&f_lda_u, 12, XC_UNPOLARIZED) != 0 ||
      xc_func_init(&f_gga_u, 171, XC_UNPOLARIZED) != 0 ||
      xc_func_init(&f_lda_p, 12, XC_POLARIZED) != 0 ||
      xc_func_init(&f_gga_p, 171, XC_POLARIZED) != 0) {
    fprintf(stderr, "FAIL: xc_func_init for fused_optb86b_pw92\n");
    exit(1);
  }

  const size_t sizes[] = {0, 1, 17, 64, 65, 257};
  const int ns = (int)(sizeof(sizes) / sizeof(sizes[0]));
  const double rho_cut = 1e-10;
  const double drho_cut = 1e-10;
  const double eps_floor = 2.220446049250313e-16 * 1e4;
  double max_rel_u = 0.0, max_rel_p = 0.0;

  for (int s = 0; s < ns; ++s) {
    const size_t np = sizes[s];
    const size_t alloc = np > 0 ? np : 1;

    /* --- RKS (unpolarized) --- */
    double *rho = (double *)malloc(alloc * sizeof(double));
    double *drx = (double *)malloc(alloc * sizeof(double));
    double *dry = (double *)malloc(alloc * sizeof(double));
    double *drz = (double *)malloc(alloc * sizeof(double));
    double *vxc = (double *)malloc(alloc * sizeof(double));
    double *ftot = (double *)malloc(alloc * sizeof(double));
    for (size_t i = 0; i < np; ++i) {
      if (np >= 64 && i < 64) {
        /* All-interior 64-pt tile */
        double u = (double)i / 64.0;
        double r = pow(10.0, -7.0 + 9.0 * u);
        double g = pow(r, 4.0 / 3.0) * (0.2 + 1.5 * u);
        rho[i] = r;
        drx[i] = 0.6 * g;
        dry[i] = -0.5 * g;
        drz[i] = 0.6244997998398398 * g;
      } else if (np >= 192 && i >= 64 && i < 128) {
        /* Pure-vacuum 64-pt tile */
        rho[i] = 0.5 * rho_cut;
        drx[i] = 1e-12;
        dry[i] = -1e-12;
        drz[i] = 0.0;
      } else if (i % 7 == 0) {
        /* Vacuum edge */
        rho[i] = 0.99 * rho_cut;
        drx[i] = 1e-5;
        dry[i] = 0.0;
        drz[i] = 0.0;
      } else if (i % 7 == 1) {
        /* Huge sigma -> u >= 1e16 scalar LibXC fallback */
        rho[i] = 1e-7;
        drx[i] = 1e4;
        dry[i] = 0.0;
        drz[i] = 0.0;
      } else if (i % 7 == 2) {
        /* nd < drho_cut clamping */
        rho[i] = 1e-3;
        drx[i] = 1e-13;
        dry[i] = 0.0;
        drz[i] = 0.0;
      } else {
        double u = (double)(i % 37) / 37.0;
        double r = pow(10.0, -9.0 + 11.0 * u);
        double g = pow(r, 4.0 / 3.0) * (0.1 + 2.0 * u);
        rho[i] = r;
        drx[i] = g * sin(0.3 * i);
        dry[i] = g * cos(0.5 * i);
        drz[i] = g * 0.25;
      }
      vxc[i] = NAN;
      ftot[i] = NAN;
    }

    double exc_got = NAN;
    cp2k_libxc_fused_optb86b_pw92_unpol((int64_t)np, rho_cut, drho_cut, rho,
                                        drx, dry, drz, vxc, ftot, 0, NULL, NULL,
                                        NULL, &exc_got);
    if (!isfinite(exc_got)) {
      fprintf(stderr, "FAIL [fused_unpol]: non-finite exc_got at np=%zu\n", np);
      exit(1);
    }
    double exc_ref = 0.0;
    for (size_t i = 0; i < np; ++i) {
      double v_ref = 0.0, f_ref = 0.0;
      if (rho[i] > rho_cut) {
        double rr = rho[i];
        double sig = drx[i] * drx[i] + dry[i] * dry[i] + drz[i] * drz[i];
        double nd = sqrt(sig);
        double ec, vc, ex, vx, vsx;
        xc_lda_exc_vxc(&f_lda_u, 1, &rr, &ec, &vc);
        xc_gga_exc_vxc(&f_gga_u, 1, &rr, &sig, &ex, &vx, &vsx);
        exc_ref += (ec + ex) * rr;
        v_ref = vc + vx;
        f_ref = (nd > drho_cut) ? (2.0 * vsx) : (2.0 * vsx * nd / drho_cut);
      }
      if (!isfinite(vxc[i]) || !isfinite(v_ref) || !isfinite(ftot[i]) ||
          !isfinite(f_ref)) {
        fprintf(stderr, "FAIL [fused_unpol]: non-finite at np=%zu i=%zu\n", np,
                i);
        exit(1);
      }
      double ev = fabs(vxc[i] - v_ref) / (fabs(v_ref) + 1e-2);
      double ef = fabs(ftot[i] - f_ref) / (fabs(f_ref) + 1e-12);
      double em = fmax(ev, ef);
      if (em > max_rel_u)
        max_rel_u = em;
      if (em > 1e-13) {
        fprintf(stderr,
                "FAIL [fused_unpol]: np=%zu i=%zu r=%.3e ev=%.3e ef=%.3e\n", np,
                i, rho[i], ev, ef);
        exit(1);
      }
    }
    double ee = fabs(exc_got - exc_ref) / (fabs(exc_ref) + 1e-12);
    if (ee > max_rel_u)
      max_rel_u = ee;
    if (ee > 1e-13) {
      fprintf(stderr, "FAIL [fused_unpol]: np=%zu exc rel=%.3e\n", np, ee);
      exit(1);
    }
    free(rho);
    free(drx);
    free(dry);
    free(drz);
    free(vxc);
    free(ftot);

    /* NaN + 63 vacuum lanes: NaN MUST NOT be silently zeroed by vacuum shortcut */
    if (np == 64) {
      double r64[64], gx64[64], gy64[64], gz64[64], v64[64], f64[64];
      for (int i = 0; i < 64; ++i) {
        r64[i] = 0.0;
        gx64[i] = gy64[i] = gz64[i] = 0.0;
        v64[i] = f64[i] = 0.0;
      }
      r64[17] = NAN;
      double exc_nan = 0.0;
      cp2k_libxc_fused_optb86b_pw92_unpol(64, rho_cut, drho_cut, r64, gx64,
                                          gy64, gz64, v64, f64, 0, NULL, NULL,
                                          NULL, &exc_nan);
      if (!isnan(exc_nan) && !isnan(v64[17])) {
        fprintf(
            stderr,
            "FAIL [fused_unpol]: NaN + 63 vacuum lanes was silently zeroed\n");
        exit(1);
      }
    }

    /* --- UKS (polarized) --- */
    double *ra = (double *)malloc(alloc * sizeof(double));
    double *rb = (double *)malloc(alloc * sizeof(double));
    double *dax = (double *)malloc(alloc * sizeof(double));
    double *day = (double *)malloc(alloc * sizeof(double));
    double *daz = (double *)malloc(alloc * sizeof(double));
    double *dbx = (double *)malloc(alloc * sizeof(double));
    double *dby = (double *)malloc(alloc * sizeof(double));
    double *dbz = (double *)malloc(alloc * sizeof(double));
    double *dax0 = (double *)malloc(alloc * sizeof(double));
    double *day0 = (double *)malloc(alloc * sizeof(double));
    double *daz0 = (double *)malloc(alloc * sizeof(double));
    double *dbx0 = (double *)malloc(alloc * sizeof(double));
    double *dby0 = (double *)malloc(alloc * sizeof(double));
    double *dbz0 = (double *)malloc(alloc * sizeof(double));
    double *dtx = (double *)malloc(alloc * sizeof(double));
    double *dty = (double *)malloc(alloc * sizeof(double));
    double *dtz = (double *)malloc(alloc * sizeof(double));
    double *va = (double *)malloc(alloc * sizeof(double));
    double *vb = (double *)malloc(alloc * sizeof(double));

    for (size_t i = 0; i < np; ++i) {
      if (np >= 64 && i < 64) {
        double u = (double)i / 64.0;
        double r_tot = pow(10.0, -7.0 + 9.0 * u);
        double z = -0.8 + 1.6 * u;
        ra[i] = 0.5 * r_tot * (1.0 + z);
        rb[i] = 0.5 * r_tot * (1.0 - z);
        double ga = pow(ra[i], 4.0 / 3.0) * (0.2 + u);
        double gb = pow(rb[i], 4.0 / 3.0) * (0.3 + 0.5 * u);
        dax[i] = dax0[i] = 0.6 * ga;
        day[i] = day0[i] = -0.5 * ga;
        daz[i] = daz0[i] = 0.4 * ga;
        dbx[i] = dbx0[i] = -0.3 * gb;
        dby[i] = dby0[i] = 0.7 * gb;
        dbz[i] = dbz0[i] = -0.2 * gb;
      } else if (np >= 192 && i >= 64 && i < 128) {
        ra[i] = 0.2 * rho_cut;
        rb[i] = -0.1 * rho_cut;
        dax[i] = dax0[i] = 1e-6;
        day[i] = day0[i] = -2e-6;
        daz[i] = daz0[i] = 3e-6;
        dbx[i] = dbx0[i] = 4e-6;
        dby[i] = dby0[i] = -5e-6;
        dbz[i] = dbz0[i] = 6e-6;
      } else if (i % 7 == 0) {
        /* Huge sigma -> u >= 1e16 scalar LibXC fallback */
        ra[i] = 1e-7;
        rb[i] = 2e-7;
        dax[i] = dax0[i] = 1e4;
        day[i] = day0[i] = 0.0;
        daz[i] = daz0[i] = 0.0;
        dbx[i] = dbx0[i] = 0.0;
        dby[i] = dby0[i] = 1e-6;
        dbz[i] = dbz0[i] = 0.0;
      } else if (i % 7 == 1) {
        /* Fully polarized (rb == 0 -> eps_floor) */
        ra[i] = 1e-2;
        rb[i] = 0.0;
        dax[i] = dax0[i] = 1e-2;
        day[i] = day0[i] = 0.0;
        daz[i] = daz0[i] = 0.0;
        dbx[i] = dbx0[i] = 0.0;
        dby[i] = dby0[i] = 0.0;
        dbz[i] = dbz0[i] = 0.0;
      } else {
        double u = (double)(i % 31) / 31.0;
        double r_tot = pow(10.0, -9.0 + 11.0 * u);
        ra[i] = 0.6 * r_tot;
        rb[i] = 0.4 * r_tot;
        double ga = pow(ra[i], 4.0 / 3.0) * (0.1 + 1.2 * u);
        double gb = pow(rb[i], 4.0 / 3.0) * (0.1 + 0.8 * u);
        dax[i] = dax0[i] = ga * cos(0.2 * i);
        day[i] = day0[i] = ga * sin(0.3 * i);
        daz[i] = daz0[i] = 0.2 * ga;
        dbx[i] = dbx0[i] = -gb * sin(0.2 * i);
        dby[i] = dby0[i] = gb * cos(0.3 * i);
        dbz[i] = dbz0[i] = -0.1 * gb;
      }
      va[i] = vb[i] = dtx[i] = dty[i] = dtz[i] = NAN;
    }

    double exc_p = NAN;
    cp2k_libxc_fused_optb86b_pw92_pol(
        (int64_t)np, rho_cut, drho_cut, ra, rb, dax, day, daz, dbx, dby, dbz,
        va, vb, 1, dtx, dty, dtz, &exc_p);
    if (!isfinite(exc_p)) {
      fprintf(stderr, "FAIL [fused_pol]: non-finite exc_p at np=%zu\n", np);
      exit(1);
    }
    double exc_pref = 0.0;
    for (size_t i = 0; i < np; ++i) {
      double dt_x = dax0[i] + dbx0[i];
      double dt_y = day0[i] + dby0[i];
      double dt_z = daz0[i] + dbz0[i];
      if (!isfinite(dtx[i]) || !isfinite(dty[i]) || !isfinite(dtz[i]) ||
          fabs(dtx[i] - dt_x) > 1e-15 * (fabs(dt_x) + 1.0) ||
          fabs(dty[i] - dt_y) > 1e-15 * (fabs(dt_y) + 1.0) ||
          fabs(dtz[i] - dt_z) > 1e-15 * (fabs(dt_z) + 1.0)) {
        fprintf(stderr, "FAIL [fused_pol]: drho_tot mismatch np=%zu i=%zu\n",
                np, i);
        exit(1);
      }
      double my_ra = ra[i] > 0.0 ? ra[i] : 0.0;
      double my_rb = rb[i] > 0.0 ? rb[i] : 0.0;
      double va_ref = 0.0, vb_ref = 0.0;
      double fax_ref = 0.0, fay_ref = 0.0, faz_ref = 0.0;
      double fbx_ref = 0.0, fby_ref = 0.0, fbz_ref = 0.0;
      if (my_ra + my_rb > rho_cut) {
        double r2[2] = {fmax(my_ra, eps_floor), fmax(my_rb, eps_floor)};
        double nda = fmax(
            sqrt(dax0[i] * dax0[i] + day0[i] * day0[i] + daz0[i] * daz0[i]),
            eps_floor);
        double ndb = fmax(
            sqrt(dbx0[i] * dbx0[i] + dby0[i] * dby0[i] + dbz0[i] * dbz0[i]),
            eps_floor);
        double sig3[3] = {nda * nda, 0.0, ndb * ndb};
        double ec, vc[2], ex, vx[2], vs[3];
        xc_lda_exc_vxc(&f_lda_p, 1, r2, &ec, vc);
        xc_gga_exc_vxc(&f_gga_p, 1, r2, sig3, &ex, vx, vs);
        exc_pref += (ec + ex) * (r2[0] + r2[1]);
        va_ref = vc[0] + vx[0];
        vb_ref = vc[1] + vx[1];
        double fa =
            (nda > drho_cut) ? (2.0 * vs[0]) : (2.0 * vs[0] * nda / drho_cut);
        double fb =
            (ndb > drho_cut) ? (2.0 * vs[2]) : (2.0 * vs[2] * ndb / drho_cut);
        fax_ref = fa * dax0[i];
        fay_ref = fa * day0[i];
        faz_ref = fa * daz0[i];
        fbx_ref = fb * dbx0[i];
        fby_ref = fb * dby0[i];
        fbz_ref = fb * dbz0[i];
      }
      if (!isfinite(va[i]) || !isfinite(vb[i]) || !isfinite(dax[i]) ||
          !isfinite(day[i]) || !isfinite(daz[i]) || !isfinite(dbx[i]) ||
          !isfinite(dby[i]) || !isfinite(dbz[i])) {
        fprintf(stderr, "FAIL [fused_pol]: non-finite output np=%zu i=%zu\n",
                np, i);
        exit(1);
      }
      double em =
          fmax(fmax(fabs(va[i] - va_ref) / (fabs(va_ref) + 1e-2),
                    fabs(vb[i] - vb_ref) / (fabs(vb_ref) + 1e-2)),
               fmax(fmax(fabs(dax[i] - fax_ref) / (fabs(fax_ref) + 1e-12),
                         fabs(day[i] - fay_ref) / (fabs(fay_ref) + 1e-12)),
                    fmax(fabs(daz[i] - faz_ref) / (fabs(faz_ref) + 1e-12),
                         fmax(fabs(dbx[i] - fbx_ref) / (fabs(fbx_ref) + 1e-12),
                              fmax(fabs(dby[i] - fby_ref) /
                                       (fabs(fby_ref) + 1e-12),
                                   fabs(dbz[i] - fbz_ref) /
                                       (fabs(fbz_ref) + 1e-12))))));
      if (em > max_rel_p)
        max_rel_p = em;
      if (em > 1e-13) {
        fprintf(stderr,
                "FAIL [fused_pol]: np=%zu i=%zu ra=%.3e rb=%.3e em=%.3e\n", np,
                i, ra[i], rb[i], em);
        exit(1);
      }
    }
    double eep = fabs(exc_p - exc_pref) / (fabs(exc_pref) + 1e-12);
    if (eep > max_rel_p)
      max_rel_p = eep;
    if (eep > 1e-13) {
      fprintf(stderr, "FAIL [fused_pol]: np=%zu exc rel=%.3e\n", np, eep);
      exit(1);
    }

    free(ra);
    free(rb);
    free(dax);
    free(day);
    free(daz);
    free(dbx);
    free(dby);
    free(dbz);
    free(dax0);
    free(day0);
    free(daz0);
    free(dbx0);
    free(dby0);
    free(dbz0);
    free(dtx);
    free(dty);
    free(dtz);
    free(va);
    free(vb);

    /* UKS NaN + 63 vacuum lanes: NaN MUST NOT be clamped to finite kEpsFloor */
    if (np == 64) {
      double ra64[64], rb64[64], dax64[64], day64[64], daz64[64];
      double dbx64[64], dby64[64], dbz64[64], va64[64], vb64[64];
      for (int i = 0; i < 64; ++i) {
        ra64[i] = rb64[i] = 0.0;
        dax64[i] = day64[i] = daz64[i] = 0.0;
        dbx64[i] = dby64[i] = dbz64[i] = 0.0;
        va64[i] = vb64[i] = 0.0;
      }
      ra64[19] = NAN;
      double exc_nan_p = 0.0;
      cp2k_libxc_fused_optb86b_pw92_pol(64, rho_cut, drho_cut, ra64, rb64,
                                        dax64, day64, daz64, dbx64, dby64,
                                        dbz64, va64, vb64, 0, NULL, NULL, NULL,
                                        &exc_nan_p);
      if (!isnan(exc_nan_p) || !isnan(va64[19]) || !isnan(vb64[19])) {
        fprintf(stderr,
                "FAIL [fused_pol]: NaN + 63 vacuum lanes was clamped or "
                "zeroed (exc=%g va=%g vb=%g)\n",
                exc_nan_p, va64[19], vb64[19]);
        exit(1);
      }
      /* Stationary density (grad == 0) with drho_cutoff == 0.0 must trigger
       * LibXC fallback without 0/0 NaN or FE_DIVBYZERO|FE_INVALID. */
      double rz[64], rza[64], rzb[64], gz0[64], vz[64], fz[64];
      double gax[64], gay[64], gaz[64], gbx[64], gby[64], gbz[64];
      double vza[64], vzb[64];
      for (int i = 0; i < 64; ++i) {
        rz[i] = rza[i] = rzb[i] = 0.25;
        gz0[i] = 0.0;
        gax[i] = gay[i] = gaz[i] = 0.0;
        gbx[i] = gby[i] = gbz[i] = 0.0;
        vz[i] = fz[i] = vza[i] = vzb[i] = NAN;
      }
      double exc_zu = 0.0, exc_zp = 0.0;
      feclearexcept(FE_ALL_EXCEPT);
      cp2k_libxc_fused_optb86b_pw92_unpol(64, rho_cut, 0.0, rz, gz0, gz0, gz0,
                                          vz, fz, 0, NULL, NULL, NULL, &exc_zu);
      cp2k_libxc_fused_optb86b_pw92_pol(64, rho_cut, 0.0, rza, rzb, gax, gay,
                                        gaz, gbx, gby, gbz, vza, vzb, 0, NULL,
                                        NULL, NULL, &exc_zp);
      if (fetestexcept(FE_DIVBYZERO | FE_INVALID) != 0 || !isfinite(exc_zu) ||
          !isfinite(exc_zp) || fz[0] != 0.0 || gax[0] != 0.0 ||
          gay[0] != 0.0 || gaz[0] != 0.0 || gbx[0] != 0.0 || gby[0] != 0.0 ||
          gbz[0] != 0.0 || !isfinite(vz[0]) || !isfinite(vza[0]) ||
          !isfinite(vzb[0])) {
        fprintf(stderr, "FAIL [fused stationary grad==0 cutoff==0]\n");
        exit(1);
      }
    }
  }
  xc_func_end(&f_lda_u);
  xc_func_end(&f_gga_u);
  xc_func_end(&f_lda_p);
  xc_func_end(&f_gga_p);
  printf("PASS Fused optB86b+PW92 C++20 single-pass (unpol=%.2e, pol=%.2e)\n",
         max_rel_u, max_rel_p);
}
#endif

static void test_xc_vdw_fuse_kernels(void) {
  const int64_t sizes[] = {0, 1, 17, 63, 64, 65, 199, 4123};
  const int ns = (int)(sizeof(sizes) / sizeof(sizes[0]));
  const double cut = 1e-10;
  double max_err = 0.0;
  for (int s = 0; s < ns; ++s) {
    const int64_t n = sizes[s];
    const size_t alloc = (size_t)(n > 0 ? n : 1);
    double *da = (double *)malloc(alloc * sizeof(double));
    double *na = (double *)malloc(alloc * sizeof(double));
    double *db = (double *)malloc(alloc * sizeof(double));
    double *nb = (double *)malloc(alloc * sizeof(double));
    double *dt = (double *)malloc(alloc * sizeof(double));
    double *nt = (double *)malloc(alloc * sizeof(double));
    double *fout = (double *)malloc(alloc * sizeof(double));
    double *ax = (double *)malloc(alloc * sizeof(double));
    double *ay = (double *)malloc(alloc * sizeof(double));
    double *az = (double *)malloc(alloc * sizeof(double));
    double *bx = (double *)malloc(alloc * sizeof(double));
    double *by = (double *)malloc(alloc * sizeof(double));
    double *bz = (double *)malloc(alloc * sizeof(double));
    double *ax0 = (double *)malloc(alloc * sizeof(double));
    double *ay0 = (double *)malloc(alloc * sizeof(double));
    double *az0 = (double *)malloc(alloc * sizeof(double));
    double *bx0 = (double *)malloc(alloc * sizeof(double));
    double *by0 = (double *)malloc(alloc * sizeof(double));
    double *bz0 = (double *)malloc(alloc * sizeof(double));
    for (int64_t i = 0; i < n; ++i) {
      da[i] = sin(0.17 * i + 0.2);
      db[i] = cos(0.23 * i - 0.3);
      dt[i] = sin(0.31 * i + 0.5);
      /* Exercise vacuum (n < cut), boundary (n == cut), and interior (n > cut) */
      na[i] = (i % 7 == 0) ? 0.5 * cut : ((i % 7 == 1) ? cut : (0.1 + 0.01 * (i % 50)));
      nb[i] = (i % 5 == 0) ? 0.0 : ((i % 5 == 1) ? cut : (0.2 + 0.02 * (i % 40)));
      nt[i] = (i % 6 == 0) ? 1e-16 : ((i % 6 == 1) ? cut : (0.3 + 0.03 * (i % 30)));
      ax[i] = ax0[i] = sin(0.11 * i);
      ay[i] = ay0[i] = cos(0.13 * i);
      az[i] = az0[i] = sin(0.19 * i);
      bx[i] = bx0[i] = cos(0.21 * i);
      by[i] = by0[i] = sin(0.29 * i);
      bz[i] = bz0[i] = cos(0.37 * i);
      fout[i] = dt[i];
    }
    cp2k_hpc_xc_vdw_rks_fxc(n, cut, nt, fout);
    cp2k_hpc_xc_vdw_uks_flux(n, cut, da, na, db, nb, ax, ay, az, bx, by, bz);
    for (int64_t i = 0; i < n; ++i) {
      const double ft_ref = dt[i] / ((nt[i] > cut) ? nt[i] : cut);
      const double fa_ref = da[i] / ((na[i] > cut) ? na[i] : cut);
      const double fb_ref = db[i] / ((nb[i] > cut) ? nb[i] : cut);
      const double ax_ref = ax0[i] * fa_ref;
      const double ay_ref = ay0[i] * fa_ref;
      const double az_ref = az0[i] * fa_ref;
      const double bx_ref = bx0[i] * fb_ref;
      const double by_ref = by0[i] * fb_ref;
      const double bz_ref = bz0[i] * fb_ref;
      if (!isfinite(fout[i]) || !isfinite(ft_ref) || !isfinite(ax[i]) ||
          !isfinite(ay[i]) || !isfinite(az[i]) || !isfinite(bx[i]) ||
          !isfinite(by[i]) || !isfinite(bz[i])) {
        fprintf(stderr, "FAIL [xc_vdw_fuse]: non-finite at n=%lld i=%lld\n",
                (long long)n, (long long)i);
        exit(1);
      }
      double rel_ft = fabs(fout[i] - ft_ref) / fmax(fabs(ft_ref), 1.0);
      double rel_ax = fabs(ax[i] - ax_ref) / fmax(fabs(ax_ref), 1.0);
      double rel_ay = fabs(ay[i] - ay_ref) / fmax(fabs(ay_ref), 1.0);
      double rel_az = fabs(az[i] - az_ref) / fmax(fabs(az_ref), 1.0);
      double rel_bx = fabs(bx[i] - bx_ref) / fmax(fabs(bx_ref), 1.0);
      double rel_by = fabs(by[i] - by_ref) / fmax(fabs(by_ref), 1.0);
      double rel_bz = fabs(bz[i] - bz_ref) / fmax(fabs(bz_ref), 1.0);
      max_err =
          fmax(max_err, fmax(rel_ft, fmax(fmax(rel_ax, fmax(rel_ay, rel_az)),
                                          fmax(rel_bx, fmax(rel_by, rel_bz)))));
    }
    free(da);
    free(na);
    free(db);
    free(nb);
    free(dt);
    free(nt);
    free(fout);
    free(ax);
    free(ay);
    free(az);
    free(bx);
    free(by);
    free(bz);
    free(ax0);
    free(ay0);
    free(az0);
    free(bx0);
    free(by0);
    free(bz0);
  }
  if (max_err > 1e-14) {
    fprintf(stderr, "FAIL [xc_vdw_fuse]: max_rel=%.3e > 1e-14\n", max_err);
    exit(1);
  }
  /* Verify Inf/NaN in cp2k_hpc_xc_fused_optb86b_pw92_pol raises zero FE_INVALID
   * for n = 1 (tail only), 64 (one full tile) and 65 (tile + tail), for both
   * want_tot=0 and want_tot=1, restoring immutable inputs before each wt pass. */
  {
    enum { NMAX = 65 };
    const int64_t fe_sizes[] = {1, 64, 65};
    for (int is = 0; is < 3; ++is) {
      const int64_t n = fe_sizes[is];
      double ra[NMAX], rb[NMAX];
      double ax0[NMAX], ay0[NMAX], az0[NMAX], bx0[NMAX], by0[NMAX], bz0[NMAX];
      double ax[NMAX], ay[NMAX], az[NMAX], bx[NMAX], by[NMAX], bz[NMAX];
      double vxa[NMAX], vxb[NMAX], tot_x[NMAX], tot_y[NMAX], tot_z[NMAX];
      int bad[NMAX] = {0};
      int pair_inf_tot_zero[NMAX] = {0};
      for (int i = 0; i < NMAX; ++i) {
        ra[i] = rb[i] = 0.0;
        ax0[i] = ay0[i] = az0[i] = bx0[i] = by0[i] = bz0[i] = 0.0;
      }
      if (n == 1) {
        ax0[0] = INFINITY; /* (+Inf,-Inf) pair in the scalar-tail-only case */
        bx0[0] = -INFINITY;
        bad[0] = 1;
        pair_inf_tot_zero[0] = 1;
      } else {
        ra[0] = INFINITY;
        rb[1] = -INFINITY;
        ax0[2] = INFINITY;
        bx0[2] = -INFINITY;
        bx0[3] = NAN;
        bad[0] = bad[1] = bad[2] = bad[3] = 1;
        pair_inf_tot_zero[2] = 1;
        if (n == NMAX) { /* (+Inf,-Inf) pair in the tail lane */
          ay0[64] = -INFINITY;
          by0[64] = INFINITY;
          bad[64] = 1;
          pair_inf_tot_zero[64] = 1;
        }
      }
      for (int wt = 0; wt <= 1; ++wt) {
        memcpy(ax, ax0, sizeof(ax0));
        memcpy(ay, ay0, sizeof(ay0));
        memcpy(az, az0, sizeof(az0));
        memcpy(bx, bx0, sizeof(bx0));
        memcpy(by, by0, sizeof(by0));
        memcpy(bz, bz0, sizeof(bz0));
        for (int i = 0; i < NMAX; ++i) {
          vxa[i] = vxb[i] = -1.0;
          tot_x[i] = tot_y[i] = tot_z[i] = -1.0;
        }
        double exc_sum = 0.0;
        feclearexcept(FE_ALL_EXCEPT);
        cp2k_hpc_xc_fused_optb86b_pw92_pol(
            NULL, NULL, n, 1e-10, 1e-10, ra, rb, ax, ay, az, bx, by, bz, vxa,
            vxb, wt, wt ? tot_x : NULL, wt ? tot_y : NULL, wt ? tot_z : NULL,
            &exc_sum, NULL, NULL);
        int inv = fetestexcept(FE_INVALID);
        int ok = (inv == 0);
        for (int64_t i = 0; i < n; ++i) {
          if (bad[i] && (!isnan(vxa[i]) || !isnan(vxb[i])))
            ok = 0;
          if (!bad[i] && (vxa[i] != 0.0 || vxb[i] != 0.0))
            ok = 0;
          if (wt && pair_inf_tot_zero[i] &&
              (tot_x[i] != 0.0 || tot_y[i] != 0.0 || tot_z[i] != 0.0))
            ok = 0;
        }
        if (!ok) {
          fprintf(stderr,
                  "FAIL [xc_fused_pol FE_INVALID n=%lld wt=%d]: inv=%d\n",
                  (long long)n, wt, inv);
          exit(1);
        }
      }
    }
  }
  /* Verify GRADIENT_CUTOFF == 0 raises zero FE_DIVBYZERO|FE_INVALID AND active
   * NaN gradients propagate in grad_norm + fused optB86b+PW92 across n={1,64,65}. */
  {
    enum { NMAX = 65 };
    const int64_t edge_sizes[] = {1, 64, 65};
    for (int is = 0; is < 3; ++is) {
      const int64_t n = edge_sizes[is];
      double ra[NMAX], rb[NMAX];
      double ax[NMAX], ay[NMAX], az[NMAX], bx[NMAX], by[NMAX], bz[NMAX];
      double vxc[NMAX], vxa[NMAX], vxb[NMAX], ftot[NMAX];
      double tx[NMAX], ty[NMAX], tz[NMAX], na[NMAX], nb[NMAX], nt[NMAX];

      for (int i = 0; i < NMAX; ++i) {
        ra[i] = 0.25;
        rb[i] = 0.20;
        ax[i] = 0.12;
        ay[i] = -0.04;
        az[i] = 0.03;
        bx[i] = 0.08;
        by[i] = 0.05;
        bz[i] = -0.02;
        vxc[i] = vxa[i] = vxb[i] = ftot[i] = NAN;
      }
      double exc_u = 0.0, exc_p = 0.0;
      feclearexcept(FE_ALL_EXCEPT);
      cp2k_hpc_xc_fused_optb86b_pw92_unpol(NULL, NULL, n, 1e-10, 0.0, ra, ax,
                                            ay, az, vxc, ftot, 1, tx, ty, tz,
                                            &exc_u, NULL, NULL);
      cp2k_hpc_xc_fused_optb86b_pw92_pol(NULL, NULL, n, 1e-10, 0.0, ra, rb,
                                          ax, ay, az, bx, by, bz, vxa, vxb, 1,
                                          tx, ty, tz, &exc_p, NULL, NULL);
      int fp = fetestexcept(FE_DIVBYZERO | FE_INVALID);
      if (fp != 0 || !isfinite(exc_u) || !isfinite(exc_p)) {
        fprintf(stderr, "FAIL [GRADIENT_CUTOFF==0 n=%lld]: fp=0x%x\n",
                (long long)n, fp);
        exit(1);
      }
      for (int64_t i = 0; i < n; ++i) {
        if (!isfinite(vxc[i]) || !isfinite(ftot[i]) || !isfinite(vxa[i]) ||
            !isfinite(vxb[i]) || !isfinite(ax[i]) || !isfinite(bx[i])) {
          fprintf(stderr, "FAIL [GRADIENT_CUTOFF==0]: non-finite i=%lld\n",
                  (long long)i);
          exit(1);
        }
      }

      /* Stationary density (grad == 0, norm == 0) with drho_cutoff == 0.0
       * across all div/flux helpers under FE_DIVBYZERO|FE_INVALID. */
      double s_da[NMAX], s_db[NMAX], s_dt[NMAX], s_z[NMAX], s_tc[2 * NMAX];
      for (int i = 0; i < NMAX; ++i) {
        s_da[i] = 0.5;
        s_db[i] = -0.3;
        s_dt[i] = 0.7;
        s_z[i] = 0.0;
        tx[i] = ty[i] = tz[i] = 0.0;
        ax[i] = ay[i] = az[i] = 0.0;
        bx[i] = by[i] = bz[i] = 0.0;
        s_tc[2 * i] = s_tc[2 * i + 1] = -1.0;
      }
      feclearexcept(FE_ALL_EXCEPT);
      cp2k_hpc_xc_post_div_pack_lsd(n, 1, 1, 0.0, s_da, s_z, s_db, s_z, s_dt,
                                     s_z, s_z, s_z, s_tc);
      cp2k_hpc_xc_post_div_scale_rks(n, 0.0, s_dt, s_z, tx, ty, tz);
      cp2k_hpc_xc_vdw_rks_fxc(n, 0.0, s_z, s_dt);
      cp2k_hpc_xc_vdw_uks_flux(n, 0.0, s_da, s_z, s_db, s_z, ax, ay, az, bx,
                                by, bz);
      if (fetestexcept(FE_DIVBYZERO | FE_INVALID) != 0) {
        fprintf(stderr, "FAIL [stationary grad==0 cutoff==0 FPE n=%lld]\n",
                (long long)n);
        exit(1);
      }
      for (int64_t i = 0; i < n; ++i) {
        if (s_da[i] != 0.0 || s_db[i] != 0.0 || s_dt[i] != 0.0 ||
            s_tc[2 * i] != 0.0 || s_tc[2 * i + 1] != 0.0 || ax[i] != 0.0 ||
            bx[i] != 0.0) {
          fprintf(stderr, "FAIL [stationary grad==0 cutoff==0 out i=%lld]\n",
                  (long long)i);
          exit(1);
        }
      }
      s_z[n - 1] = NAN;
      s_dt[n - 1] = 0.4;
      cp2k_hpc_xc_post_div_scale_rks(n, 0.0, s_dt, s_z, tx, ty, tz);
      if (!isnan(tx[n - 1])) {
        fprintf(stderr, "FAIL [post_div_scale_rks norm=NaN]\n");
        exit(1);
      }

      /* Active NaN gradient propagation (grad_norm + fused unpol/pol) */
      const int64_t p = n - 1;
      for (int i = 0; i < NMAX; ++i) {
        ax[i] = 0.12;
        bx[i] = 0.08;
      }
      ax[p] = NAN;
      cp2k_hpc_xc_grad_norm_rks(n, 1, ax, ay, az, nt, tx, ty, tz);
      if (!isnan(nt[p]) || !isnan(tx[p])) {
        fprintf(stderr, "FAIL [grad_norm_rks active NaN n=%lld]\n",
                (long long)n);
        exit(1);
      }
      cp2k_hpc_xc_grad_norm_lsd(n, 1, 1, ax, ay, az, bx, by, bz, na, nb, nt,
                                 tx, ty, tz);
      if (!isnan(na[p]) || !isnan(nt[p]) || !isnan(tx[p])) {
        fprintf(stderr, "FAIL [grad_norm_lsd active NaN n=%lld]\n",
                (long long)n);
        exit(1);
      }
      ax[p] = NAN;
      bx[p] = 0.08;
      cp2k_hpc_xc_fused_optb86b_pw92_pol(NULL, NULL, n, 1e-10, 1e-10, ra, rb,
                                          ax, ay, az, bx, by, bz, vxa, vxb, 0,
                                          NULL, NULL, NULL, &exc_p, NULL, NULL);
      if (!isnan(vxa[p]) || !isnan(vxb[p]) || !isnan(ax[p])) {
        fprintf(stderr, "FAIL [fused_pol active NaN n=%lld]\n", (long long)n);
        exit(1);
      }
    }
  }
  printf("PASS XC-vdW fused flux C++20 kernels (%d sizes, max_rel=%.3e)\n", ns,
         max_err);
}

int main(void) {
  const int64_t sizes[] = {0, 1, 17, 63, 64, 65, 199, 1024, 4123};
  const int ns = (int)(sizeof(sizes) / sizeof(sizes[0]));
  for (int s = 0; s < ns; ++s) {
    test_size(sizes[s]);
  }
  test_xc_vdw_fuse_kernels();
#ifdef HAVE_LIBXC
  test_libxc_hpc_fast();
  test_fused_optb86b_pw92();
#endif
  printf("PASS test_xc_gga_legality (%d sizes, max_err=%.3e)\n", ns, g_max_err);
  return 0;
}
