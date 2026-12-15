/*----------------------------------------------------------------------------*/
/*  XC GGA Memory-Traffic & Microbenchmark Harness                            */
/*  Compares unfused CP2K-equivalent passes vs MLIR Schedule-Library XC       */
/*  kernels for:                                                              */
/*    1. Pre-LibXC UKS optB86b+vdW (5 passes 17N -> 1 pass 11N)               */
/*    2. Pre-LibXC UKS PBE+vdW     (6 passes 24N -> 1 pass 12N)               */
/*    3. Post-LibXC UKS optB86b    (11 passes 36N -> 3 passes 22N)            */
/*    4. Post-LibXC UKS PBE        (24 passes 75N + 3 grids -> 3 passes 27N)  */
/*    5. Post-LibXC RKS            (7 passes 18N -> 1 pass 8N)                */
/*    6. G-space ig_mul_ortho x6   (g_hat+g_vec+pw_zero -> g_hat only)        */
/*  Mode: ./bench [baseline|mlir|both] [n] [reps]                             */
/*----------------------------------------------------------------------------*/
#include "cp2k_xc_c_api.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double *alloc_f64(int64_t n) {
  void *p = NULL;
  if (posix_memalign(&p, 64, (size_t)n * sizeof(double)) != 0)
    exit(2);
  return (double *)p;
}

static int32_t *alloc_i32(int64_t n) {
  void *p = NULL;
  if (posix_memalign(&p, 64, (size_t)n * sizeof(int32_t)) != 0)
    exit(2);
  return (int32_t *)p;
}

/* ---- Baseline CP2K-equivalent unfused kernels ---- */
__attribute__((noinline)) static void
base_pre_optb86b(int64_t n, const double *ax, const double *ay,
                 const double *az, const double *bx, const double *by,
                 const double *bz, double *na, double *nb, double *tx,
                 double *ty, double *tz) {
  for (int64_t i = 0; i < n; ++i)
    na[i] = sqrt(ax[i] * ax[i] + ay[i] * ay[i] + az[i] * az[i]);
  for (int64_t i = 0; i < n; ++i)
    nb[i] = sqrt(bx[i] * bx[i] + by[i] * by[i] + bz[i] * bz[i]);
  for (int64_t i = 0; i < n; ++i)
    tx[i] = ax[i] + bx[i];
  for (int64_t i = 0; i < n; ++i)
    ty[i] = ay[i] + by[i];
  for (int64_t i = 0; i < n; ++i)
    tz[i] = az[i] + bz[i];
}

__attribute__((noinline)) static void
base_pre_pbe(int64_t n, const double *ax, const double *ay, const double *az,
             const double *bx, const double *by, const double *bz, double *na,
             double *nb, double *nt, double *tx, double *ty, double *tz) {
  for (int64_t i = 0; i < n; ++i) {
    double sx = ax[i] + bx[i], sy = ay[i] + by[i], sz = az[i] + bz[i];
    nt[i] = sqrt(sx * sx + sy * sy + sz * sz);
  }
  base_pre_optb86b(n, ax, ay, az, bx, by, bz, na, nb, tx, ty, tz);
}

__attribute__((noinline)) static void
base_post_optb86b(int64_t n, double cut, double *da, const double *na,
                  double *db, const double *nb, double *dra[3], double *drb[3],
                  double *tmp_c) {
  for (int64_t i = 0; i < n; ++i)
    da[i] /= (na[i] > cut ? na[i] : cut);
  for (int64_t i = 0; i < n; ++i)
    db[i] /= (nb[i] > cut ? nb[i] : cut);
  for (int d = 0; d < 3; ++d) {
    for (int64_t i = 0; i < n; ++i)
      dra[d][i] *= -da[i];
    for (int64_t i = 0; i < n; ++i)
      drb[d][i] *= -db[i];
  }
  for (int d = 0; d < 3; ++d) {
    for (int64_t i = 0; i < n; ++i) {
      tmp_c[2 * i] = dra[d][i];
      tmp_c[2 * i + 1] = drb[d][i];
    }
  }
}

__attribute__((noinline)) static void
base_post_pbe(int64_t n, double cut, double *da, const double *na, double *db,
              const double *nb, double *dt, const double *nt, double *dra[3],
              double *drb[3], double *drt[3], double *tmp_c) {
  for (int64_t i = 0; i < n; ++i)
    da[i] /= (na[i] > cut ? na[i] : cut);
  for (int64_t i = 0; i < n; ++i)
    db[i] /= (nb[i] > cut ? nb[i] : cut);
  for (int64_t i = 0; i < n; ++i)
    dt[i] /= (nt[i] > cut ? nt[i] : cut);
  /* xc_rho_set_recover_pw(..., drho=pw_to_deriv_rho) */
  for (int d = 0; d < 3; ++d)
    for (int64_t i = 0; i < n; ++i)
      drt[d][i] = dra[d][i] + drb[d][i];
  /* 9x xc_mul_deriv */
  for (int d = 0; d < 3; ++d)
    for (int64_t i = 0; i < n; ++i)
      drt[d][i] *= dt[i];
  for (int d = 0; d < 3; ++d)
    for (int64_t i = 0; i < n; ++i)
      dra[d][i] *= da[i];
  for (int d = 0; d < 3; ++d)
    for (int64_t i = 0; i < n; ++i)
      drb[d][i] *= db[i];
  /* 6x pw_axpy */
  for (int d = 0; d < 3; ++d)
    for (int64_t i = 0; i < n; ++i)
      dra[d][i] += drt[d][i];
  for (int d = 0; d < 3; ++d)
    for (int64_t i = 0; i < n; ++i)
      drb[d][i] += drt[d][i];
  /* 3x xc_pack_r2c_pair (-1, -1) */
  for (int d = 0; d < 3; ++d)
    for (int64_t i = 0; i < n; ++i) {
      tmp_c[2 * i] = -dra[d][i];
      tmp_c[2 * i + 1] = -drb[d][i];
    }
}

__attribute__((noinline)) static void base_post_rks(int64_t n, double cut,
                                                    double *dt,
                                                    const double *nt,
                                                    double *dr[3]) {
  for (int64_t i = 0; i < n; ++i)
    dt[i] /= (nt[i] > cut ? nt[i] : cut);
  for (int d = 0; d < 3; ++d)
    for (int64_t i = 0; i < n; ++i)
      dr[d][i] *= dt[i];
  for (int d = 0; d < 3; ++d)
    for (int64_t i = 0; i < n; ++i)
      dr[d][i] *= -1.0;
}

__attribute__((noinline)) static void
base_ig_mul_6x(int64_t ng, const int32_t *g_hat, const double *g_vec,
               int32_t nyq, const double *zin, double *zout) {
  /* 3x grad (overwrite) */
  for (int d = 0; d < 3; ++d) {
    for (int64_t i = 0; i < ng; ++i) {
      double g = (g_hat[3 * i + d] == nyq) ? 0.0 : g_vec[3 * i + d];
      zout[2 * i] = -g * zin[2 * i + 1];
      zout[2 * i + 1] = g * zin[2 * i];
    }
  }
  /* dead pw_zero(vxc_g) + 3x div (accum) */
  memset(zout, 0, (size_t)ng * 2 * sizeof(double));
  for (int d = 0; d < 3; ++d) {
    for (int64_t i = 0; i < ng; ++i) {
      double g = (g_hat[3 * i + d] == nyq) ? 0.0 : g_vec[3 * i + d];
      zout[2 * i] += -g * zin[2 * i + 1];
      zout[2 * i + 1] += g * zin[2 * i];
    }
  }
}

int main(int argc, char **argv) {
  const char *mode = (argc > 1) ? argv[1] : "both";
  const int64_t n = (argc > 2) ? atoll(argv[2]) : 1843200;
  const int reps = (argc > 3) ? atoi(argv[3]) : 5;
  const int run_base =
      (strcmp(mode, "baseline") == 0 || strcmp(mode, "both") == 0);
  const int run_mlir = (strcmp(mode, "mlir") == 0 || strcmp(mode, "both") == 0);

  double *ax = alloc_f64(n), *ay = alloc_f64(n), *az = alloc_f64(n);
  double *bx = alloc_f64(n), *by = alloc_f64(n), *bz = alloc_f64(n);
  double *na = alloc_f64(n), *nb = alloc_f64(n), *nt = alloc_f64(n);
  double *tx = alloc_f64(n), *ty = alloc_f64(n), *tz = alloc_f64(n);
  double *da = alloc_f64(n), *db = alloc_f64(n), *dt = alloc_f64(n);
  double *wa[3] = {alloc_f64(n), alloc_f64(n), alloc_f64(n)};
  double *wb[3] = {alloc_f64(n), alloc_f64(n), alloc_f64(n)};
  double *wt[3] = {alloc_f64(n), alloc_f64(n), alloc_f64(n)};
  double *tmp_c = alloc_f64(2 * n), *zin = alloc_f64(2 * n);
  int32_t *g_hat = alloc_i32(3 * n);
  double *g_vec = alloc_f64(3 * n);
  const double cut = 1e-10, b_dir = 0.27345;
  const int32_t nyq = -128;

  for (int64_t i = 0; i < n; ++i) {
    ax[i] = 0.1 + 1e-4 * (double)(i % 97);
    ay[i] = 0.2 + 1e-4 * (double)(i % 89);
    az[i] = 0.3 + 1e-4 * (double)(i % 83);
    bx[i] = 0.15 + 1e-4 * (double)(i % 79);
    by[i] = 0.25 + 1e-4 * (double)(i % 73);
    bz[i] = 0.35 + 1e-4 * (double)(i % 71);
    na[i] = 0.5;
    nb[i] = 0.6;
    nt[i] = 1.0;
    da[i] = 0.01;
    db[i] = 0.02;
    dt[i] = 0.03;
    wa[0][i] = ax[i];
    wa[1][i] = ay[i];
    wa[2][i] = az[i];
    wb[0][i] = bx[i];
    wb[1][i] = by[i];
    wb[2][i] = bz[i];
    zin[2 * i] = 0.001 * (double)(i % 61);
    zin[2 * i + 1] = -0.001 * (double)(i % 59);
    for (int d = 0; d < 3; ++d) {
      int32_t k = (int32_t)(((i + d * 17) % 256) - 128);
      g_hat[3 * i + d] = k;
      g_vec[3 * i + d] = b_dir * (double)k;
    }
  }

  double tb[6] = {0}, tm[6] = {0};
  const char *names[6] = {"pre_optb86b_vdw", "pre_pbe_vdw", "post_optb86b",
                          "post_pbe",        "post_rks",    "ig_mul_ortho_6x"};

  if (run_base) {
    for (int r = 0; r < reps; ++r) {
      double t0 = now_s();
      base_pre_optb86b(n, ax, ay, az, bx, by, bz, na, nb, tx, ty, tz);
      tb[0] += now_s() - t0;

      t0 = now_s();
      base_pre_pbe(n, ax, ay, az, bx, by, bz, na, nb, nt, tx, ty, tz);
      tb[1] += now_s() - t0;

      t0 = now_s();
      base_post_optb86b(n, cut, da, na, db, nb, wa, wb, tmp_c);
      tb[2] += now_s() - t0;

      t0 = now_s();
      base_post_pbe(n, cut, da, na, db, nb, dt, nt, wa, wb, wt, tmp_c);
      tb[3] += now_s() - t0;

      t0 = now_s();
      base_post_rks(n, cut, dt, nt, wa);
      tb[4] += now_s() - t0;

      t0 = now_s();
      base_ig_mul_6x(n, g_hat, g_vec, nyq, zin, tmp_c);
      tb[5] += now_s() - t0;
    }
  }

  if (run_mlir) {
    const double *dra_c[3] = {ax, ay, az};
    const double *drb_c[3] = {bx, by, bz};
    for (int r = 0; r < reps; ++r) {
      double t0 = now_s();
      cp2k_mlir_xc_grad_norm_lsd(n, 0, 1, ax, ay, az, bx, by, bz, na, nb, na,
                                 tx, ty, tz);
      tm[0] += now_s() - t0;

      t0 = now_s();
      cp2k_mlir_xc_grad_norm_lsd(n, 1, 1, ax, ay, az, bx, by, bz, na, nb, nt,
                                 tx, ty, tz);
      tm[1] += now_s() - t0;

      t0 = now_s();
      for (int d = 0; d < 3; ++d)
        cp2k_mlir_xc_post_div_pack_lsd(n, d == 0, 0, cut, da, na, db, nb, da,
                                       na, dra_c[d], drb_c[d], tmp_c);
      tm[2] += now_s() - t0;

      t0 = now_s();
      for (int d = 0; d < 3; ++d)
        cp2k_mlir_xc_post_div_pack_lsd(n, d == 0, 1, cut, da, na, db, nb, dt,
                                       nt, dra_c[d], drb_c[d], tmp_c);
      tm[3] += now_s() - t0;

      t0 = now_s();
      cp2k_mlir_xc_post_div_scale_rks(n, cut, dt, nt, wa[0], wa[1], wa[2]);
      tm[4] += now_s() - t0;

      t0 = now_s();
      for (int d = 0; d < 3; ++d)
        cp2k_mlir_xc_ig_mul_ortho(n, d, b_dir, nyq, g_hat, zin, tmp_c, 0);
      for (int d = 0; d < 3; ++d)
        cp2k_mlir_xc_ig_mul_ortho(n, d, b_dir, nyq, g_hat, zin, tmp_c, d > 0);
      tm[5] += now_s() - t0;
    }
  }

  for (int k = 0; k < 6; ++k) {
    double mb = tb[k] / reps * 1e3;
    double mm = tm[k] / reps * 1e3;
    if (run_base && run_mlir)
      printf("%-18s | base=%7.3f ms | mlir=%7.3f ms | speedup=%5.2fx\n",
             names[k], mb, mm, mb / mm);
    else if (run_base)
      printf("%-18s | base=%7.3f ms\n", names[k], mb);
    else
      printf("%-18s | mlir=%7.3f ms\n", names[k], mm);
  }
  return 0;
}
