/*----------------------------------------------------------------------------*/
/*  CP2K MLIR — Non-Local vdW Legality & Accuracy Tests                       */
/*  Verifies:                                                                 */
/*    1. MLIR vdW_energy_half (eo=0/1, even/odd nx, read-only eo=1, <1e-13)   */
/*    2. MLIR get_q0_on_grid_vdw (vacuum, interior, [35,40] sat, underflow,   */
/*       |a|>=1e24, q_min clamp, DRSLL & LMKLL, non-multiple-of-64 tails)     */
/*    3. Ray-tiled 3-dir fw_gather + FFTW3 unit-stride plan (div_hpot path)   */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_vdw.h"

#include <fftw3.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NQS 20
#define VDW_PI 3.14159265358979323846264338

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static double rand_u(void) {
  rng_state ^= rng_state >> 12;
  rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  uint64_t x = rng_state * 0x2545F4914F6CDD1DULL;
  return ((double)(x >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static void fail(const char *msg) {
  fprintf(stderr, "FAIL: %s\n", msg);
  exit(1);
}

/* Independent out-of-place reference for vdW_energy_half on channel_outer */
static double
ref_vdw_energy_half_oop(int64_t nx, int64_t ny, int64_t nz, int64_t nz_h,
                        int64_t nray_loc, int64_t nray_alloc,
                        int64_t ray_off_loc, int64_t nr_points, double dk,
                        const double *b2, double inv_N, int32_t energy_only,
                        const double *kernel_20, const double *d2phi_20,
                        const double *thetas_in, double *thetas_out) {
  const int even_nx = ((nx & 1) == 0);
  const int even_nz = ((nz & 1) == 0);
  const int64_t ny_half = (ny - 1) / 2;
  const int64_t nz_half = nz / 2;
  const double inv_dk = 1.0 / dk;
  const double dk2_6 = (dk * dk) / 6.0;
  const size_t ch_stride = (size_t)nray_alloc * (size_t)nx * 2U;

  if (!energy_only)
    memcpy(thetas_out, thetas_in, (size_t)NQS * ch_stride * sizeof(double));

  double e_acc = 0.0;
  for (int64_t iray = 0; iray < nray_loc; iray++) {
    const int64_t g_ray = ray_off_loc + iray;
    const int64_t iz_h0 = g_ray % nz_h;
    const int64_t iy0 = g_ray / nz_h;
    int64_t ky = iy0;
    if (ky > ny_half)
      ky -= ny;
    const double g2_yz =
        (double)ky * (double)ky * b2[1] + (double)iz_h0 * (double)iz_h0 * b2[2];
    const double w = (iz_h0 == 0 || (even_nz && iz_h0 == nz_half)) ? 1.0 : 2.0;

    double e_ray = 0.0;
    for (int64_t ix = 0; ix < nx; ix++) {
      int64_t kx = ix;
      if (kx > (nx - 1) / 2)
        kx -= nx;
      if (even_nx && ix == nx / 2)
        kx = nx / 2;
      const double g = sqrt((double)kx * (double)kx * b2[0] + g2_yz);
      int64_t k_i = (int64_t)(g * inv_dk);
      if (k_i < 0)
        k_i = 0;
      if (k_i > nr_points - 1)
        k_i = nr_points - 1;
      if (g < dk * (double)k_i && k_i > 0)
        k_i--;
      else if (g >= dk * (double)(k_i + 1) && k_i < nr_points - 1)
        k_i++;
      double A = (dk * (double)(k_i + 1) - g) * inv_dk;
      double B = (g - dk * (double)k_i) * inv_dk;
      double C = ((A * A) * A - A) * dk2_6;
      double D = ((B * B) * B - B) * dk2_6;
      if (fmod(g, dk) == 0.0) {
        A = 1.0;
        B = C = D = 0.0;
      }

      double K[NQS][NQS];
      const double *K0 = kernel_20 + (size_t)k_i * NQS * NQS;
      const double *K1 = kernel_20 + (size_t)(k_i + 1) * NQS * NQS;
      const double *D0 = d2phi_20 + (size_t)k_i * NQS * NQS;
      const double *D1 = d2phi_20 + (size_t)(k_i + 1) * NQS * NQS;
      for (int q1 = 0; q1 < NQS; q1++) {
        for (int q2 = 0; q2 < NQS; q2++) {
          K[q1][q2] = A * K0[q1 * NQS + q2] + B * K1[q1 * NQS + q2] +
                      C * D0[q1 * NQS + q2] + D * D1[q1 * NQS + q2];
        }
      }

      double t_re[NQS], t_im[NQS], u_re[NQS], u_im[NQS];
      for (int q = 0; q < NQS; q++) {
        const size_t off = (size_t)q * ch_stride +
                           ((size_t)iray * (size_t)nx + (size_t)ix) * 2U;
        t_re[q] = thetas_in[off];
        t_im[q] = thetas_in[off + 1U];
      }
      for (int q2 = 0; q2 < NQS; q2++) {
        double sr = 0.0, si = 0.0;
        for (int q1 = 0; q1 < NQS; q1++) {
          sr += t_re[q1] * K[q1][q2];
          si += t_im[q1] * K[q1][q2];
        }
        u_re[q2] = sr;
        u_im[q2] = si;
        e_ray += sr * t_re[q2] + si * t_im[q2];
      }
      if (!energy_only) {
        for (int q2 = 0; q2 < NQS; q2++) {
          const size_t off = (size_t)q2 * ch_stride +
                             ((size_t)iray * (size_t)nx + (size_t)ix) * 2U;
          thetas_out[off] = u_re[q2] * inv_N;
          thetas_out[off + 1U] = u_im[q2] * inv_N;
        }
      }
    }
    e_acc += w * e_ray;
  }
  return e_acc;
}

static void test_vdw_energy_half_legality(void) {
  const int64_t nr_points = 128;
  const double dk = 0.1;
  double *K20 =
      (double *)calloc((size_t)(nr_points + 1) * NQS * NQS, sizeof(double));
  double *D20 =
      (double *)calloc((size_t)(nr_points + 1) * NQS * NQS, sizeof(double));

  for (int64_t k = 0; k <= nr_points; k++) {
    for (int q1 = 0; q1 < NQS; q1++) {
      for (int q2 = q1; q2 < NQS; q2++) {
        double kv = rand_u() * exp(-0.02 * (double)k);
        double dv = rand_u() * 0.1 * exp(-0.02 * (double)k);
        K20[k * 400 + q1 * 20 + q2] = kv;
        K20[k * 400 + q2 * 20 + q1] = kv;
        D20[k * 400 + q1 * 20 + q2] = dv;
        D20[k * 400 + q2 * 20 + q1] = dv;
      }
    }
  }

  const int64_t nx_cases[] = {2, 3, 17, 32, 33, 64};
  const double b2[3] = {0.011, 0.013, 0.017};
  const int64_t ny = 12, nz = 14, nz_h = nz / 2 + 1;
  const int64_t nray_loc = 19, nray_alloc = 24, ray_off_loc = 7;

  for (size_t ic = 0; ic < sizeof(nx_cases) / sizeof(nx_cases[0]); ic++) {
    const int64_t nx = nx_cases[ic];
    const double inv_N = 1.0 / (double)(nx * ny * nz);
    const size_t total = (size_t)NQS * (size_t)nray_alloc * (size_t)nx * 2U;
    double *th_orig = (double *)fftw_malloc(total * sizeof(double));
    double *th_ref = (double *)fftw_malloc(total * sizeof(double));
    double *th_work = (double *)fftw_malloc(total * sizeof(double));
    for (size_t k = 0; k < total; k++)
      th_orig[k] = rand_u();

    for (int eo = 0; eo <= 1; eo++) {
      memcpy(th_work, th_orig, total * sizeof(double));
      double e_ref = ref_vdw_energy_half_oop(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, nr_points, dk,
          b2, inv_N, eo, K20, D20, th_orig, th_ref);
      double e_got = 0.0;
      int32_t rc = cp2k_mlir_vdw_energy_half(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, NQS, nr_points,
          dk, b2, inv_N, eo, K20, D20, th_work, &e_got);
      if (rc != 0)
        fail("cp2k_mlir_vdw_energy_half returned nonzero");

      double rel_e = fabs(e_got - e_ref) / (fabs(e_ref) + 1e-30);
      if (rel_e > 1e-13) {
        fprintf(stderr, "nx=%ld eo=%d rel_e=%.3e\n", (long)nx, eo, rel_e);
        fail("energy mismatch vs OOP reference");
      }

      if (eo == 1) {
        if (memcmp(th_work, th_orig, total * sizeof(double)) != 0)
          fail("energy_only=1 modified thetas_h!");
      } else {
        double max_dy = 0.0, max_ref = 0.0;
        const size_t ch_stride = (size_t)nray_alloc * (size_t)nx * 2U;
        for (int q = 0; q < NQS; q++) {
          for (int64_t r = 0; r < nray_loc; r++) {
            for (int64_t ix = 0; ix < nx; ix++) {
              const size_t off = (size_t)q * ch_stride +
                                 ((size_t)r * (size_t)nx + (size_t)ix) * 2U;
              double dr = fabs(th_work[off] - th_ref[off]);
              double di = fabs(th_work[off + 1U] - th_ref[off + 1U]);
              if (dr > max_dy)
                max_dy = dr;
              if (di > max_dy)
                max_dy = di;
              if (fabs(th_ref[off]) > max_ref)
                max_ref = fabs(th_ref[off]);
              if (fabs(th_ref[off + 1U]) > max_ref)
                max_ref = fabs(th_ref[off + 1U]);
            }
          }
        }
        if (max_dy > 1e-13 * (max_ref + 1e-30)) {
          fprintf(stderr, "nx=%ld max_dy=%.3e max_ref=%.3e\n", (long)nx, max_dy,
                  max_ref);
          fail("vdW_energy_half output mismatch!");
        }
      }
    }
    fftw_free(th_orig);
    fftw_free(th_ref);
    fftw_free(th_work);
  }
  free(K20);
  free(D20);
  printf("PASS [1/3]: MLIR vdW_energy_half legality (eo=0/1, "
         "nx={2,3,17,32,33,64}, rel < 1e-13)\n");
}

/* Exact scalar reference for Dion eqs. 11-12 / Soler eq. 5 */
static void ref_vdw_q0_point(double rho, double gxi, double gyi, double gzi,
                             double q_cut, double q_min, double Z_ab,
                             double epsr, double *q0_out, double *dr_out,
                             double *dg_out) {
  if (rho < epsr) {
    *q0_out = q_cut;
    *dr_out = 0.0;
    *dg_out = 0.0;
    return;
  }
  const double lda_a = 0.031091, lda_a1 = 0.2137;
  const double b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
  const double kF = cbrt(3.0 * VDW_PI * VDW_PI * rho);
  const double r_s = cbrt(3.0 / (4.0 * VDW_PI * rho));
  const double srs = sqrt(r_s);
  const double g2 = gxi * gxi + gyi * gyi + gzi * gzi;
  const double grad_corr = (-Z_ab) / (36.0 * kF * (rho * rho)) * g2;
  const double lda1 = 8.0 * VDW_PI / 3.0 * (lda_a * (1.0 + lda_a1 * r_s));
  const double lda2 =
      2.0 * lda_a * (b1 * srs + b2 * r_s + b3 * r_s * srs + b4 * r_s * r_s);
  const double log_term = log1p(1.0 / lda2);
  const double q = kF + lda1 * log_term + grad_corr;
  const double alpha = q / q_cut;
  double deriv = 0.0, mult = 1.0, exponent = 0.0;
  for (int m = 1; m <= 12; m++) {
    deriv += mult;
    mult *= alpha;
    exponent += mult / (double)m;
  }
  const double exp_neg = exp(-exponent);
  double q0_val = -q_cut * expm1(-exponent);
  const double dq0_dq = deriv * exp_neg;
  if (q0_val < q_min)
    q0_val = q_min;
  *q0_out = q0_val;
  *dr_out =
      dq0_dq * (kF / 3.0 - 7.0 / 3.0 * grad_corr -
                8.0 * VDW_PI / 9.0 * lda_a * lda_a1 * r_s * log_term +
                lda1 / (lda2 * (1.0 + lda2)) *
                    (2.0 * lda_a *
                     (b1 / 6.0 * srs + b2 / 3.0 * r_s + b3 / 2.0 * r_s * srs +
                      2.0 * b4 / 3.0 * r_s * r_s)));
  *dg_out = rho * dq0_dq * 2.0 * (-Z_ab) / (36.0 * kF * (rho * rho));
}

static void test_vdw_q0_legality(void) {
  const double q_cut = 5.0, q_min = 1e-5, epsr = 1e-12;
  const double zabs[2] = {-0.8491, -1.887}; /* DRSLL & LMKLL */
  const int32_t sizes[] = {0, 1, 17, 63, 64, 65, 199, 320, 1037};
  double max_rel_q0 = 0.0, max_rel_dr = 0.0, max_rel_dg = 0.0;

  for (int iz = 0; iz < 2; iz++) {
    const double Z_ab = zabs[iz];
    for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
      const int32_t n = sizes[is];
      const size_t sz = (size_t)(n > 0 ? n : 1);
      double *rho = (double *)calloc(sz, sizeof(double));
      double *gx = (double *)calloc(sz, sizeof(double));
      double *gy = (double *)calloc(sz, sizeof(double));
      double *gz = (double *)calloc(sz, sizeof(double));
      double *q0 = (double *)calloc(sz, sizeof(double));
      double *dr = (double *)calloc(sz, sizeof(double));
      double *dg = (double *)calloc(sz, sizeof(double));

      for (int32_t i = 0; i < n; i++) {
        q0[i] = dr[i] = dg[i] = NAN;
        if (n >= 320 && i >= 64 && i < 128) {
          /* Contiguous 64-pt pure vacuum tile */
          rho[i] = 1e-18 * (1.0 + fabs(rand_u()));
          gx[i] = gy[i] = gz[i] = 0.0;
        } else if (i % 19 == 0) {
          /* Vacuum lane inside mixed tile */
          rho[i] = 1e-16;
          gx[i] = 1e3;
          gy[i] = -1e3;
          gz[i] = 1e3;
        } else if (i % 19 == 1) {
          /* Core high-density underflow (exponent >> 750) */
          rho[i] = 80.0 + 40.0 * fabs(rand_u());
          gx[i] = 20.0 * rand_u();
          gy[i] = 20.0 * rand_u();
          gz[i] = 20.0 * rand_u();
        } else if (i % 19 == 2) {
          /* Saturation transition zone (exponent ~ [35, 40]) */
          rho[i] = 1.65 + 0.15 * rand_u();
          gx[i] = 0.5 * rand_u();
          gy[i] = 0.5 * rand_u();
          gz[i] = 0.5 * rand_u();
        } else if (i % 19 == 3) {
          /* Extreme gradient (|a| in [1e24, 1e26] -> triggers exact scalar
           * fixup, stays finite) */
          rho[i] = 1e-11;
          gx[i] = 20.0;
          gy[i] = 20.0;
          gz[i] = 20.0;
        } else if (i % 19 == 4) {
          /* Near q_min clamp (very low rho, tiny gradient) */
          rho[i] = 2e-12;
          gx[i] = 1e-14;
          gy[i] = 1e-14;
          gz[i] = 1e-14;
        } else {
          /* Representative valence / mid-density distribution */
          double log_r = -10.0 + 11.5 * (0.5 * (rand_u() + 1.0));
          rho[i] = pow(10.0, log_r);
          double gscale = pow(rho[i], 4.0 / 3.0) * (0.2 + 2.0 * fabs(rand_u()));
          gx[i] = gscale * rand_u();
          gy[i] = gscale * rand_u();
          gz[i] = gscale * rand_u();
        }
      }

      cp2k_mlir_vdw_q0(n, q_cut, q_min, Z_ab, epsr, rho, gx, gy, gz, q0, dr,
                       dg);

      for (int32_t i = 0; i < n; i++) {
        double rq0, rdr, rdg;
        ref_vdw_q0_point(rho[i], gx[i], gy[i], gz[i], q_cut, q_min, Z_ab, epsr,
                         &rq0, &rdr, &rdg);
        if (!isfinite(q0[i]) || !isfinite(dr[i]) || !isfinite(dg[i])) {
          fprintf(stderr, "non-finite q0 at n=%d i=%d rho=%.3e\n", n, i,
                  rho[i]);
          fail("cp2k_mlir_vdw_q0 produced NaN/Inf!");
        }
        double eq = fabs(q0[i] - rq0) / (fabs(rq0) + 1e-30);
        double er = fabs(dr[i] - rdr) / (fabs(rdr) + 1e-14);
        double eg = fabs(dg[i] - rdg) / (fabs(rdg) + 1e-14);
        if (eq > max_rel_q0)
          max_rel_q0 = eq;
        if (er > max_rel_dr)
          max_rel_dr = er;
        if (eg > max_rel_dg)
          max_rel_dg = eg;
        if (eq > 1e-13 || er > 1e-12 || eg > 1e-12) {
          fprintf(stderr, "n=%d i=%d Z=%.4f rho=%.3e eq=%.3e er=%.3e eg=%.3e\n",
                  n, i, Z_ab, rho[i], eq, er, eg);
          fail("cp2k_mlir_vdw_q0 numerical mismatch vs Dion/Soler reference!");
        }
      }

      free(rho);
      free(gx);
      free(gy);
      free(gz);
      free(q0);
      free(dr);
      free(dg);
    }
  }
  printf("PASS [2/3]: MLIR get_q0_on_grid_vdw (DRSLL+LMKLL, 9 sizes, "
         "max_rel=(%.2e, %.2e, %.2e))\n",
         max_rel_q0, max_rel_dr, max_rel_dg);
}

static void test_rtile_fw_gather_div3(void) {
  const int32_t r_tile = 8, bcur = 3, nray_loc = 19;
  const int32_t nrt = (nray_loc + r_tile - 1) / r_tile;
  const int32_t nx_cases[] = {32, 33, 35};

  for (size_t ic = 0; ic < sizeof(nx_cases) / sizeof(nx_cases[0]); ic++) {
    const int32_t nx = nx_cases[ic];
    const size_t s_elems =
        (size_t)nx * (size_t)nrt * (size_t)bcur * (size_t)r_tile * 2U;
    double *sbuf = (double *)fftw_malloc(s_elems * sizeof(double));
    fftw_complex *ta = (fftw_complex *)fftw_malloc(
        (size_t)nx * (size_t)r_tile * (size_t)bcur * sizeof(fftw_complex));
    fftw_complex *tb = (fftw_complex *)fftw_malloc(
        (size_t)nx * (size_t)r_tile * (size_t)bcur * sizeof(fftw_complex));
    for (size_t k = 0; k < s_elems; k++)
      sbuf[k] = rand_u();

    int n_arr[1] = {nx};
    fftw_plan p_fw =
        fftw_plan_many_dft(1, n_arr, bcur * r_tile, ta, NULL, 1, nx, tb, NULL,
                           1, nx, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan p_bw =
        fftw_plan_many_dft(1, n_arr, bcur * r_tile, tb, NULL, 1, nx, ta, NULL,
                           1, nx, FFTW_BACKWARD, FFTW_ESTIMATE);

    double max_err = 0.0;
    const double inv_nx = 1.0 / (double)nx;
    for (int32_t it = 0; it < nrt; it++) {
      cp2k_mlir_vdw_rtile_fw_gather(nx, nrt, it, bcur, r_tile, sbuf,
                                    (double *)ta);
      fftw_execute_dft(p_fw, ta, tb);
      fftw_execute_dft(p_bw, tb, ta);
      for (int32_t c = 0; c < bcur; c++) {
        for (int32_t r = 0; r < r_tile; r++) {
          for (int32_t ix = 0; ix < nx; ix++) {
            const size_t sidx =
                (((size_t)ix * (size_t)bcur + (size_t)c) * (size_t)nrt +
                 (size_t)it) *
                    (size_t)r_tile +
                (size_t)r;
            const size_t tidx =
                ((size_t)c * (size_t)r_tile + (size_t)r) * (size_t)nx +
                (size_t)ix;
            double dr = fabs(ta[tidx][0] * inv_nx - sbuf[2 * sidx]);
            double di = fabs(ta[tidx][1] * inv_nx - sbuf[2 * sidx + 1]);
            if (dr > max_err)
              max_err = dr;
            if (di > max_err)
              max_err = di;
          }
        }
      }
    }
    if (max_err > 1e-13) {
      fprintf(stderr, "rtile_fw_gather nx=%d max_err=%.3e\n", nx, max_err);
      fail("rtile_fw_gather + FFTW3 round-trip mismatch!");
    }
    fftw_destroy_plan(p_fw);
    fftw_destroy_plan(p_bw);
    fftw_free(sbuf);
    fftw_free(ta);
    fftw_free(tb);
  }
  printf("PASS [3/3]: Ray-tiled 3-dir fw_gather + FFTW3 unit-stride C2C "
         "(nx={32,33,35} < 1e-13)\n");
}

int main(void) {
  test_vdw_energy_half_legality();
  test_vdw_q0_legality();
  test_rtile_fw_gather_div3();
  printf("ALL VDW LEGALITY & ACCURACY TESTS PASSED.\n");
  return 0;
}
