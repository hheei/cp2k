/*----------------------------------------------------------------------------*/
/*  CP2K HPC — Non-Local vdW Legality & Accuracy Tests                       */
/*  Verifies:                                                                 */
/*    1. C++20 vdW_energy_half (eo=0/1, even/odd nx, read-only eo=1, <1e-13)   */
/*    2. C++20 get_q0_on_grid_vdw (vacuum, interior, [35,40] sat, underflow,   */
/*       |a|>=1e24, q_min clamp, DRSLL & LMKLL, non-multiple-of-64 tails)     */
/*    3. Ray-tiled 3-dir fw_gather + FFTW3 unit-stride plan (div_hpot path)   */
/*    4. Caller-owned energy_half workspace contract & C fma plane combine    */
/*----------------------------------------------------------------------------*/
#include "qs_dispersion_nonloc_ops.h"

#include <fftw3.h> /* before complex.h: keep fftw_complex as double[2] */
/* clang-format off */
#include <complex.h>
/* clang-format on */
#include <fenv.h>
#include <math.h>
#include <omp.h>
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
    /* Plan-owned scratch, sized once for the current OpenMP team */
    const size_t ws_bytes = cp2k_hpc_vdw_energy_half_workspace_bytes(
        nx, NQS, (int32_t)omp_get_max_threads());
    if (ws_bytes == 0 || ws_bytes % sizeof(double) != 0)
      fail("cp2k_hpc_vdw_energy_half_workspace_bytes returned invalid size");
    const int64_t ws_elems = (int64_t)(ws_bytes / sizeof(double));
    double *ws = (double *)fftw_malloc(ws_bytes);

    for (int eo = 0; eo <= 1; eo++) {
      memcpy(th_work, th_orig, total * sizeof(double));
      double e_ref = ref_vdw_energy_half_oop(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, nr_points, dk,
          b2, inv_N, eo, K20, D20, th_orig, th_ref);
      double e_got = 0.0;
      /* NULL / undersized workspace: status 3 before thetas_h is touched */
      int32_t rc = cp2k_hpc_vdw_energy_half(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, NQS, nr_points,
          dk, b2, inv_N, eo, K20, D20, th_work, NULL, 0, &e_got);
      if (rc != 3 || memcmp(th_work, th_orig, total * sizeof(double)) != 0)
        fail("NULL workspace must return 3 and leave thetas_h untouched");
      rc = cp2k_hpc_vdw_energy_half(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, NQS, nr_points,
          dk, b2, inv_N, eo, K20, D20, th_work, ws, ws_elems - 1, &e_got);
      if (rc != 3 || memcmp(th_work, th_orig, total * sizeof(double)) != 0)
        fail("undersized workspace must return 3 and leave thetas_h untouched");
      rc = cp2k_hpc_vdw_energy_half(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, NQS, nr_points,
          dk, b2, inv_N, eo, K20, D20, th_work, ws, ws_elems, &e_got);
      if (rc != 0)
        fail("cp2k_hpc_vdw_energy_half returned nonzero");

      double rel_e = fabs(e_got - e_ref) / (fabs(e_ref) + 1e-30);
      if (!isfinite(e_got) || !isfinite(rel_e) || rel_e > 1e-13) {
        fprintf(stderr, "nx=%ld eo=%d e_got=%.3e rel_e=%.3e\n", (long)nx, eo,
                e_got, rel_e);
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
              if (!isfinite(th_work[off]) || !isfinite(th_work[off + 1U]))
                fail("vdW_energy_half produced non-finite output");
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
        if (!isfinite(max_dy) || max_dy > 1e-13 * (max_ref + 1e-30)) {
          fprintf(stderr, "nx=%ld max_dy=%.3e max_ref=%.3e\n", (long)nx, max_dy,
                  max_ref);
          fail("vdW_energy_half output mismatch!");
        }
      }
    }
    fftw_free(th_orig);
    fftw_free(th_ref);
    fftw_free(th_work);
    fftw_free(ws);
  }
  free(K20);
  free(D20);
  printf("PASS [1/3]: C++20 vdW_energy_half legality (eo=0/1, "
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

      cp2k_hpc_vdw_q0(n, q_cut, q_min, Z_ab, epsr, rho, gx, gy, gz, q0, dr,
                       dg);

      for (int32_t i = 0; i < n; i++) {
        double rq0, rdr, rdg;
        ref_vdw_q0_point(rho[i], gx[i], gy[i], gz[i], q_cut, q_min, Z_ab, epsr,
                         &rq0, &rdr, &rdg);
        if (!isfinite(q0[i]) || !isfinite(dr[i]) || !isfinite(dg[i])) {
          fprintf(stderr, "non-finite q0 at n=%d i=%d rho=%.3e\n", n, i,
                  rho[i]);
          fail("cp2k_hpc_vdw_q0 produced NaN/Inf!");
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
        if (!isfinite(eq) || !isfinite(er) || !isfinite(eg) || eq > 1e-13 ||
            er > 1e-12 || eg > 1e-12) {
          fprintf(stderr, "n=%d i=%d Z=%.4f rho=%.3e eq=%.3e er=%.3e eg=%.3e\n",
                  n, i, Z_ab, rho[i], eq, er, eg);
          fail("cp2k_hpc_vdw_q0 numerical mismatch vs Dion/Soler reference!");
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
  /* Regression 1: cold saturation repair at expon ~= 37.2 (x = -37.2).
   * std::expm1(-37.2) = -0.9999999999999999 != -1.0, so q0 stays < q_cut
   * and bin8_fw must NOT return a false -1 endpoint sentinel. */
  {
    const double z_ab = -0.8491;
    double lo = 10.0, hi = 12.0, ex_check = 0.0;
    for (int it = 0; it <= 80; it++) {
      double mid = 0.5 * (lo + hi);
      double kf = cbrt(3.0 * VDW_PI * VDW_PI * mid);
      double rs = cbrt(3.0 / (4.0 * VDW_PI * mid));
      double srs = sqrt(rs);
      double l1 = 8.0 * VDW_PI / 3.0 * (0.031091 * (1.0 + 0.2137 * rs));
      double l2 = 2.0 * 0.031091 *
                  (7.5957 * srs + 3.5876 * rs + 1.6382 * rs * srs +
                   0.49294 * rs * rs);
      double q = kf + l1 * log1p(1.0 / l2);
      double a = q / q_cut;
      double mult = 1.0, ex = 0.0;
      for (int m = 1; m <= 12; m++) {
        mult *= a;
        ex += mult / (double)m;
      }
      if (it == 80) {
        ex_check = ex;
        break;
      }
      if (ex < 37.2)
        lo = mid;
      else
        hi = mid;
    }
    if (!(ex_check >= 37.0 && ex_check <= 37.5)) {
      fprintf(stderr, "FAIL [vdw expon=37.2 bracket]: achieved expon=%.17g\n",
              ex_check);
      fail("expon=37.2 density bracket failed to reach target exponent");
    }
    const double rho_372 = 0.5 * (lo + hi);
    double r64[64], zero64[64], q0_64[64], dr_64[64], dg_64[64], qm20[NQS];
    int8_t fw_64[64], bw_64[64];
    for (int k = 0; k < NQS; k++)
      qm20[k] = (double)k * (q_cut / (double)(NQS - 1));
    for (int k = 0; k < 64; k++) {
      r64[k] = rho_372;
      zero64[k] = 0.0;
    }
    double rq0_372, rdr_372, rdg_372;
    ref_vdw_q0_point(rho_372, 0.0, 0.0, 0.0, q_cut, q_min, z_ab, epsr, &rq0_372,
                     &rdr_372, &rdg_372);
    cp2k_hpc_vdw_q0(64, q_cut, q_min, z_ab, epsr, r64, zero64, zero64, zero64,
                     q0_64, dr_64, dg_64);
    if (!(q0_64[0] < q_cut) || !isfinite(q0_64[0]) || !isfinite(dr_64[0]) ||
        !isfinite(dg_64[0]) || !isfinite(rq0_372) || !isfinite(rdr_372) ||
        !isfinite(rdg_372) || rq0_372 == 0.0 || rdr_372 == 0.0 ||
        rdg_372 == 0.0 ||
        fabs(q0_64[0] - rq0_372) / fabs(rq0_372) > 1e-13 ||
        fabs(dr_64[0] - rdr_372) / fabs(rdr_372) > 1e-12 ||
        fabs(dg_64[0] - rdg_372) / fabs(rdg_372) > 1e-12) {
      fprintf(stderr,
              "FAIL [vdw_q0 expon=37.2]: q0=%.17g rq0=%.17g dr=%.17g rdr=%.17g "
              "dg=%.17g rdg=%.17g\n",
              q0_64[0], rq0_372, dr_64[0], rdr_372, dg_64[0], rdg_372);
      fail("standalone vdw_q0 expon=37.2 saturation repair failed");
    }
    cp2k_hpc_vdw_q0_bin(64, NQS, 1, q_cut, q_min, z_ab, epsr, qm20, r64,
                         zero64, zero64, zero64, q0_64, dr_64, dg_64, fw_64,
                         bw_64);
    if (!(q0_64[0] < q_cut) || fw_64[0] == -1 || !isfinite(q0_64[0]) ||
        !isfinite(dr_64[0]) || !isfinite(dg_64[0]) ||
        fabs(q0_64[0] - rq0_372) / fabs(rq0_372) > 1e-13 ||
        fabs(dr_64[0] - rdr_372) / fabs(rdr_372) > 1e-12 ||
        fabs(dg_64[0] - rdg_372) / fabs(rdg_372) > 1e-12) {
      fprintf(stderr, "FAIL [vdw expon=37.2]: q0=%.17g rq0=%.17g dr=%.17g "
              "rdr=%.17g fw=%d\n",
              q0_64[0], rq0_372, dr_64[0], rdr_372, (int)fw_64[0]);
      fail("expon=37.2 saturation repair regressed");
    }

    /* Regression 2: extreme gradient saturation at rho=1e-12, grad=(20,20,20),
     * q_cut=5 must saturate cleanly to q0=q_cut, dr=0, dg=0 without Inf*0=NaN. */
    double erho[65], egx[65], egy[65], egz[65], eq0[65], edr[65], edg[65];
    int8_t efw[65], ebw[65];
    for (int k = 0; k < 65; k++) {
      erho[k] = 1e-12;
      egx[k] = 20.0;
      egy[k] = 20.0;
      egz[k] = 20.0;
    }
    const int32_t ex_sizes[3] = {1, 64, 65};
    for (int s = 0; s < 3; s++) {
      const int32_t nn = ex_sizes[s];
      feclearexcept(FE_ALL_EXCEPT);
      cp2k_hpc_vdw_q0(nn, 5.0, q_min, z_ab, 1e-12, erho, egx, egy, egz, eq0,
                       edr, edg);
      if (fetestexcept(FE_INVALID) != 0)
        fail("extreme gradient saturation raised FE_INVALID in vdw_q0");
      for (int32_t k = 0; k < nn; k++) {
        if (eq0[k] != 5.0 || edr[k] != 0.0 || edg[k] != 0.0)
          fail("extreme gradient saturation produced wrong/NaN values in vdw_q0");
      }
      feclearexcept(FE_ALL_EXCEPT);
      cp2k_hpc_vdw_q0_bin(nn, NQS, 1, 5.0, q_min, z_ab, 1e-12, qm20, erho, egx,
                           egy, egz, eq0, edr, edg, efw, ebw);
      if (fetestexcept(FE_INVALID) != 0)
        fail("extreme gradient saturation raised FE_INVALID in vdw_q0_bin");
      for (int32_t k = 0; k < nn; k++) {
        if (eq0[k] != 5.0 || edr[k] != 0.0 || edg[k] != 0.0 ||
            efw[k] != -1 || ebw[k] != -1)
          fail("extreme gradient saturation wrong in vdw_q0_bin");
      }
    }
  }
  printf("PASS [2/3]: C++20 get_q0_on_grid_vdw (DRSLL+LMKLL, 9 sizes, "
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
      cp2k_hpc_vdw_rtile_fw_gather(nx, nrt, it, bcur, r_tile, sbuf,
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

/* C17 nonlocal vdW plane/BW-pad helpers from qs_dispersion_nonloc_kernels.c */
void cp2k_vdw_pack_rtile_plane(int num_pe, int ix0, int idir0,
                               const int *nray_h, const int *pitch_rt_h,
                               const int *ray_off, const int *sd3,
                               const double _Complex *c_flat,
                               double _Complex *rr_h);
void cp2k_vdw_unpack_plane(int num_pe, int ix0, const int *nray_h,
                           const int *pitch_h, const int *ray_off,
                           const int *sdispl, const double _Complex *rr_h,
                           double _Complex *c_flat);
void cp2k_vdw_x_fft_bw_chunk_pe(int nx, int nray_loc, int pitch_loc, int r0,
                                int nb, int num_pe, const int *x_cnt,
                                const int *x_off, const int *rcount,
                                const int *rdispl, int kc, int k_ch, void *plan,
                                const double _Complex *g_2d,
                                double _Complex *sbuf_h,
                                double _Complex *scratch_a,
                                double _Complex *scratch_b);

static void test_div_hpot_and_bw_pad(void) {
  /* 1. pack_rtile_plane (with padding zeroing) + unpack_plane */
  const int num_pe = 3;
  const int nray_h[3] = {5, 0, 7};
  const int pitch_rt_h[3] = {8, 0, 8};
  const int pitch_h[3] = {6, 0, 8};
  const int ray_off[3] = {0, 5, 5};
  const int nx_loc = 2;
  const int sd3[3] = {0, 48, 48};
  const int sdispl[3] = {0, 12, 12};
  double _Complex c_in[12], c_out[12];
  double _Complex rr_rt[96], rr_bw[28];
  for (int i = 0; i < 12; i++)
    c_in[i] = (0.1 * i + 1.0) + (0.2 * i - 0.5) * I;
  for (int i = 0; i < 96; i++)
    rr_rt[i] = NAN + NAN * I;
  for (int ix0 = 0; ix0 < nx_loc; ix0++) {
    for (int idir0 = 0; idir0 < 3; idir0++) {
      cp2k_vdw_pack_rtile_plane(num_pe, ix0, idir0, nray_h, pitch_rt_h, ray_off,
                                sd3, c_in, rr_rt);
    }
  }
  for (int ip = 0; ip < num_pe; ip++) {
    if (nray_h[ip] == 0)
      continue;
    for (int slot = 0; slot < nx_loc * 3; slot++) {
      size_t base = (size_t)sd3[ip] + (size_t)slot * (size_t)pitch_rt_h[ip];
      for (int r = 0; r < nray_h[ip]; r++) {
        double _Complex v = rr_rt[base + (size_t)r];
        double _Complex ref = c_in[ray_off[ip] + r];
        if (!isfinite(creal(v)) || !isfinite(cimag(v)) || cabs(v - ref) > 0.0)
          fail("pack_rtile_plane value mismatch");
      }
      for (int r = nray_h[ip]; r < pitch_rt_h[ip]; r++) {
        double _Complex v = rr_rt[base + (size_t)r];
        if (creal(v) != 0.0 || cimag(v) != 0.0)
          fail("pack_rtile_plane padding not zeroed");
      }
    }
  }
  for (int i = 0; i < 28; i++)
    rr_bw[i] = (0.3 * i + 0.1) + (-0.4 * i + 0.2) * I;
  for (int ix0 = 0; ix0 < nx_loc; ix0++) {
    for (int i = 0; i < 12; i++)
      c_out[i] = NAN + NAN * I;
    cp2k_vdw_unpack_plane(num_pe, ix0, nray_h, pitch_h, ray_off, sdispl, rr_bw,
                          c_out);
    for (int ip = 0; ip < num_pe; ip++) {
      for (int r = 0; r < nray_h[ip]; r++) {
        size_t base = (size_t)sdispl[ip] + (size_t)pitch_h[ip] * (size_t)ix0;
        double _Complex v = c_out[ray_off[ip] + r];
        double _Complex ref = rr_bw[base + (size_t)r];
        if (!isfinite(creal(v)) || !isfinite(cimag(v)) || cabs(v - ref) > 0.0)
          fail("unpack_plane mismatch");
      }
    }
  }

  /* 2. C++20 div_hpot_accum_tile (even/odd, oblique b_vec, tail-only & multi-tile64) */
  const int dims[4][3] = {{12, 10, 8}, {11, 9, 7}, {73, 10, 8}, {130, 12, 10}};
  const double b_vec[9] = {0.71, 0.05, -0.03, -0.04, 0.63, 0.02,
                           0.01, -0.06, 0.59};
  double accum_err = 0.0;
  for (int ic = 0; ic < 4; ic++) {
    const int nx = dims[ic][0], ny = dims[ic][1], nz = dims[ic][2];
    const int nz_h = nz / 2 + 1;
    const int r_tile = 8, rcur = 5, ir0 = 3, ray_off_self = 7;
    const int nyq_x = (nx % 2 == 0) ? (-nx / 2) : 1000000;
    const int nyq_y = (ny % 2 == 0) ? (-ny / 2) : 1000000;
    const int nyq_z = (nz % 2 == 0) ? (nz / 2) : 1000000;
    const double inv_N = 1.0 / ((double)nx * (double)ny * (double)nz);
    const size_t tb_len = (size_t)3 * (size_t)r_tile * (size_t)nx * 2U;
    const size_t dh_len = (size_t)(ir0 + rcur) * (size_t)nx * 2U;
    double *tb = (double *)malloc(tb_len * sizeof(double));
    double *dh = (double *)malloc(dh_len * sizeof(double));
    for (size_t i = 0; i < tb_len; i++)
      tb[i] = sin(0.13 * (double)i + 0.4);
    for (size_t i = 0; i < dh_len; i++)
      dh[i] = NAN;
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, ny, nz_h, r_tile, rcur, ir0,
                                      ray_off_self, nyq_x, nyq_y, nyq_z, b_vec,
                                      inv_N, tb, dh);
    for (int r = 0; r < rcur; r++) {
      int iray0 = ir0 + r;
      int g_ray0 = ray_off_self + iray0;
      int iz_h0 = g_ray0 % nz_h;
      int iy0 = g_ray0 / nz_h;
      int ky = (iy0 > (ny - 1) / 2) ? (iy0 - ny) : iy0;
      int ky_eff = (ky == nyq_y) ? 0 : ky;
      int kz_eff = (iz_h0 == nyq_z) ? 0 : iz_h0;
      for (int ix = 0; ix < nx; ix++) {
        int kx = (ix > (nx - 1) / 2) ? (ix - nx) : ix;
        int kx_eff = (kx == nyq_x) ? 0 : kx;
        double ref_re = 0.0, ref_im = 0.0;
        for (int idir = 0; idir < 3; idir++) {
          double gs = ((double)kx_eff * b_vec[0 * 3 + idir] +
                       (double)ky_eff * b_vec[1 * 3 + idir] +
                       (double)kz_eff * b_vec[2 * 3 + idir]) *
                      inv_N;
          size_t tidx =
              (((size_t)idir * (size_t)r_tile + (size_t)r) * (size_t)nx +
               (size_t)ix) *
              2U;
          ref_re += tb[tidx + 1] * gs;
          ref_im -= tb[tidx + 0] * gs;
        }
        size_t didx = ((size_t)iray0 * (size_t)nx + (size_t)ix) * 2U;
        if (!isfinite(dh[didx]) || !isfinite(dh[didx + 1]) ||
            !isfinite(ref_re) || !isfinite(ref_im))
          fail("div_hpot_accum_tile non-finite");
        accum_err = fmax(accum_err, fabs(dh[didx] - ref_re));
        accum_err = fmax(accum_err, fabs(dh[didx + 1] - ref_im));
      }
    }
    free(tb);
    free(dh);
  }
  /* Large nx > 512 (zero-heap stack strip) + invalid-dimension/NULL guards */
  {
    const int nx = 600, ny = 8, nz_h = 5, r_tile = 4, rcur = 3, ir0 = 1,
              ray_off_self = 2;
    const int nyq_x = -nx / 2, nyq_y = -ny / 2, nyq_z = -999;
    const double inv_N = 1.0 / (double)(nx * ny * 8);
    size_t tb_len = (size_t)3 * r_tile * nx * 2U;
    size_t dh_len = (size_t)(ir0 + rcur) * nx * 2U;
    double *tb = (double *)malloc(tb_len * sizeof(double));
    double *dh = (double *)malloc(dh_len * sizeof(double));
    for (size_t i = 0; i < tb_len; i++)
      tb[i] = sin(0.07 * (double)i + 0.2);
    for (size_t i = 0; i < dh_len; i++)
      dh[i] = NAN;
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, ny, nz_h, r_tile, rcur, ir0,
                                      ray_off_self, nyq_x, nyq_y, nyq_z, b_vec,
                                      inv_N, tb, dh);
    for (int r = 0; r < rcur; r++) {
      int iray0 = ir0 + r;
      int g_ray0 = ray_off_self + iray0;
      int iz_h0 = g_ray0 % nz_h;
      int iy0 = g_ray0 / nz_h;
      int ky = (iy0 > (ny - 1) / 2) ? (iy0 - ny) : iy0;
      int ky_eff = (ky == nyq_y) ? 0 : ky;
      int kz_eff = (iz_h0 == nyq_z) ? 0 : iz_h0;
      for (int ix = 0; ix < nx; ix++) {
        int kx = (ix > (nx - 1) / 2) ? (ix - nx) : ix;
        int kx_eff = (kx == nyq_x) ? 0 : kx;
        double ref_re = 0.0, ref_im = 0.0;
        for (int idir = 0; idir < 3; idir++) {
          double gs = ((double)kx_eff * b_vec[0 * 3 + idir] +
                       (double)ky_eff * b_vec[1 * 3 + idir] +
                       (double)kz_eff * b_vec[2 * 3 + idir]) *
                      inv_N;
          size_t tidx =
              (((size_t)idir * (size_t)r_tile + (size_t)r) * (size_t)nx +
               (size_t)ix) *
              2U;
          ref_re += tb[tidx + 1] * gs;
          ref_im -= tb[tidx + 0] * gs;
        }
        size_t didx = ((size_t)iray0 * (size_t)nx + (size_t)ix) * 2U;
        if (!isfinite(dh[didx]) || !isfinite(dh[didx + 1]) ||
            !isfinite(ref_re) || !isfinite(ref_im)) {
          fprintf(stderr, "FAIL: non-finite div_hpot nx=600 at r=%d ix=%d\n",
                  r, ix);
          exit(1);
        }
        accum_err = fmax(accum_err, fabs(dh[didx] - ref_re));
        accum_err = fmax(accum_err, fabs(dh[didx + 1] - ref_im));
      }
    }
    /* Invalid dims / rcur > r_tile / NULL pointers must no-op without crash */
    cp2k_hpc_vdw_div_hpot_accum_tile(0, ny, nz_h, r_tile, rcur, 0, 0, nyq_x,
                                      nyq_y, nyq_z, b_vec, inv_N, tb, dh);
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, 0, nz_h, r_tile, rcur, 0, 0, nyq_x,
                                      nyq_y, nyq_z, b_vec, inv_N, tb, dh);
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, ny, 0, r_tile, rcur, 0, 0, nyq_x,
                                      nyq_y, nyq_z, b_vec, inv_N, tb, dh);
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, ny, nz_h, r_tile, r_tile + 1, 0, 0,
                                      nyq_x, nyq_y, nyq_z, b_vec, inv_N, tb,
                                      dh);
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, ny, nz_h, r_tile, rcur, 0, 0, nyq_x,
                                      nyq_y, nyq_z, NULL, inv_N, NULL, NULL);
    free(tb);
    free(dh);
  }
  if (accum_err > 1e-14) {
    fprintf(stderr, "div_hpot_accum_tile err=%.3e\n", accum_err);
    fail("div_hpot_accum_tile mismatch");
  }

  /* 4. cp2k_vdw_x_fft_bw_chunk_pe fused pitch_loc > nray_loc padding zeroing */
  const int nx = 14, nray_loc = 21, pitch_loc = 24;
  const int x_cnt[3] = {5, 4, 5};
  const int x_off[3] = {0, 5, 9};
  const int rcount[3] = {5 * pitch_loc, 4 * pitch_loc, 5 * pitch_loc};
  const int rdispl[3] = {0, 5 * pitch_loc, 9 * pitch_loc};
  const int kc = 2;
  const size_t sbuf_len = (size_t)kc * (size_t)nx * (size_t)pitch_loc;
  double _Complex *g0 = (double _Complex *)fftw_malloc(
      (size_t)nray_loc * (size_t)nx * sizeof(double _Complex));
  double _Complex *g1 = (double _Complex *)fftw_malloc(
      (size_t)nray_loc * (size_t)nx * sizeof(double _Complex));
  double _Complex *sbuf =
      (double _Complex *)fftw_malloc(sbuf_len * sizeof(double _Complex));
  double _Complex *sc_a =
      (double _Complex *)fftw_malloc(16U * (size_t)nx * sizeof(double _Complex));
  double _Complex *sc_b =
      (double _Complex *)fftw_malloc(16U * (size_t)nx * sizeof(double _Complex));
  double _Complex *ref_out =
      (double _Complex *)fftw_malloc((size_t)nx * sizeof(double _Complex));
  for (int r = 0; r < nray_loc; r++) {
    for (int ix = 0; ix < nx; ix++) {
      size_t idx = (size_t)r * (size_t)nx + (size_t)ix;
      g0[idx] = sin(0.21 * idx + 0.1) + cos(0.17 * idx - 0.3) * I;
      g1[idx] = cos(0.13 * idx + 0.5) + sin(0.29 * idx + 0.2) * I;
    }
  }
  for (size_t i = 0; i < sbuf_len; i++)
    sbuf[i] = NAN + NAN * I;

  int n_arr[1] = {nx};
  fftw_plan p_b16 =
      fftw_plan_many_dft(1, n_arr, 16, (fftw_complex *)sc_b, NULL, 1, nx,
                         (fftw_complex *)sc_a, NULL, 1, nx, FFTW_BACKWARD,
                         FFTW_ESTIMATE);
  fftw_plan p_rem =
      fftw_plan_many_dft(1, n_arr, nray_loc - 16, (fftw_complex *)sc_b, NULL, 1,
                         nx, (fftw_complex *)sc_a, NULL, 1, nx, FFTW_BACKWARD,
                         FFTW_ESTIMATE);
  fftw_plan p_1 = fftw_plan_dft_1d(nx, (fftw_complex *)sc_b,
                                   (fftw_complex *)ref_out, FFTW_BACKWARD,
                                   FFTW_ESTIMATE);

  /* Execute both chunks (r0=0,nb=16 and r0=16,nb=5) for both channels */
  const int r0s[2] = {0, 16};
  const int nbs[2] = {16, nray_loc - 16};
  fftw_plan pls[2] = {p_b16, p_rem};
  for (int ic = 0; ic < 2; ic++) {
    cp2k_vdw_x_fft_bw_chunk_pe(nx, nray_loc, pitch_loc, r0s[ic], nbs[ic], 3,
                               x_cnt, x_off, rcount, rdispl, kc, 0, pls[ic], g0,
                               sbuf, sc_a, sc_b);
    cp2k_vdw_x_fft_bw_chunk_pe(nx, nray_loc, pitch_loc, r0s[ic], nbs[ic], 3,
                               x_cnt, x_off, rcount, rdispl, kc, 1, pls[ic], g1,
                               sbuf, sc_a, sc_b);
  }

  double bw_err = 0.0;
  for (int k_ch = 0; k_ch < kc; k_ch++) {
    const double _Complex *g_src = (k_ch == 0) ? g0 : g1;
    for (int r = 0; r < nray_loc; r++) {
      memcpy(sc_b, g_src + (size_t)r * (size_t)nx,
             (size_t)nx * sizeof(double _Complex));
      fftw_execute(p_1);
      for (int ip = 0; ip < 3; ip++) {
        size_t pe_off =
            (size_t)kc * (size_t)rdispl[ip] + (size_t)k_ch * (size_t)rcount[ip];
        for (int ixl = 0; ixl < x_cnt[ip]; ixl++) {
          double _Complex v =
              sbuf[pe_off + (size_t)ixl * (size_t)pitch_loc + (size_t)r];
          double _Complex ref = ref_out[x_off[ip] + ixl];
          if (!isfinite(creal(v)) || !isfinite(cimag(v)) ||
              !isfinite(creal(ref)) || !isfinite(cimag(ref)))
            fail("bw_chunk_pe non-finite valid ray");
          bw_err = fmax(bw_err, cabs(v - ref));
        }
      }
    }
    /* Verify every padding tail ray [nray_loc .. pitch_loc-1] is exact 0 */
    for (int ip = 0; ip < 3; ip++) {
      size_t pe_off =
          (size_t)kc * (size_t)rdispl[ip] + (size_t)k_ch * (size_t)rcount[ip];
      for (int ixl = 0; ixl < x_cnt[ip]; ixl++) {
        for (int r = nray_loc; r < pitch_loc; r++) {
          double _Complex v =
              sbuf[pe_off + (size_t)ixl * (size_t)pitch_loc + (size_t)r];
          if (creal(v) != 0.0 || cimag(v) != 0.0)
            fail("bw_chunk_pe padding tail not zeroed");
        }
      }
    }
  }
  if (!isfinite(bw_err) || bw_err > 1e-13) {
    fprintf(stderr, "bw_chunk_pe err=%.3e\n", bw_err);
    fail("bw_chunk_pe mismatch");
  }

  fftw_destroy_plan(p_b16);
  fftw_destroy_plan(p_rem);
  fftw_destroy_plan(p_1);
  fftw_free(g0);
  fftw_free(g1);
  fftw_free(sbuf);
  fftw_free(sc_a);
  fftw_free(sc_b);
  fftw_free(ref_out);
  printf("PASS [4/5]: div_hpot C17 kernels (accum=%.3e) + bw_chunk_pe fused "
         "pad-zero (bw=%.3e)\n",
         accum_err, bw_err);
}

/* Exact Fortran binary-search reference for spline_intervals + bin8 */
static int8_t ref_bin8_fw(int32_t nqs, const double *x, double q0) {
  int32_t lo = 1, hi = nqs;
  while (hi - lo > 1) {
    int32_t mid = (lo + hi) / 2;
    if (x[mid - 1] < q0)
      lo = mid;
    else
      hi = mid;
  }
  if (q0 == x[nqs - 1] && lo == nqs - 1)
    return (int8_t)-1;
  return (int8_t)lo;
}

static int8_t ref_bin8_bw(int32_t nqs, const double *x, double q0, double dr,
                          double dg) {
  int32_t lo = 1, hi = nqs;
  while (hi - lo > 1) {
    int32_t mid = (lo + hi) / 2;
    if (x[mid - 1] > q0)
      hi = mid;
    else
      lo = mid;
  }
  if (q0 == x[nqs - 1] && lo == nqs - 1 && dr == 0.0 && dg == 0.0)
    return (int8_t)-1;
  return (int8_t)lo;
}

static int cmp_double(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static void test_vdw_q0_bin_legality(void) {
  /* 1. Public vdw_q0_bin_dyn on exact knot ties: the interior mesh knots are
   * the very q0 values vdw_q0_dyn yields for the same points, so the binning
   * sees exact ties next to NaN, vacuum, below/above-mesh and interior lanes. */
  const double q_cut1 = 5.0, q_min1 = 1e-5, z_ab1 = -0.8491, epsr1 = 1e-12;
  double qm20[NQS], t_rho[64], t_gx[64], t_gy[64], t_gz[64];
  double t_q0[64], t_dr[64], t_dg[64], b_q0[64], b_dr[64], b_dg[64];
  double knots[64];
  int8_t t_fw[64], t_bw[64];
  for (int i = 0; i < 64; i++) {
    t_rho[i] = pow(10.0, -6.0 + 7.0 * (double)i / 63.0);
    t_gx[i] = (i & 1) ? 0.3 * t_rho[i] : 0.0;
    t_gy[i] = (i % 3 == 0) ? -0.2 * t_rho[i] : 0.0;
    t_gz[i] = 0.0;
  }
  t_rho[22] = NAN;         /* NaN lane */
  t_rho[23] = 0.5 * epsr1; /* vacuum lane inside an active tile */
  vdw_q0_dyn(64, q_cut1, q_min1, z_ab1, epsr1, t_rho, t_gx, t_gy, t_gz, t_q0,
             t_dr, t_dg);
  int nk = 0;
  for (int i = 0; i < 64; i++)
    if (isfinite(t_q0[i]) && t_q0[i] > q_min1 && t_q0[i] < q_cut1)
      knots[nk++] = t_q0[i];
  qsort(knots, (size_t)nk, sizeof(double), cmp_double);
  if (nk < 2 * (NQS - 2))
    fail("vdw_q0_dyn produced too few interior q0 values for knot ties");
  qm20[0] = 0.0;
  qm20[NQS - 1] = q_cut1;
  for (int k = 1; k < NQS - 1; k++) /* strictly increasing: every 2nd value */
    qm20[k] = knots[2 * (k - 1) + (nk - 2 * (NQS - 2)) / 2];
  vdw_q0_bin_dyn(64, NQS, 1, q_cut1, q_min1, z_ab1, epsr1, qm20, t_rho, t_gx,
                 t_gy, t_gz, b_q0, b_dr, b_dg, t_fw, t_bw);
  int n_ties = 0;
  for (int i = 0; i < 64; i++) {
    if (memcmp(&b_q0[i], &t_q0[i], sizeof(double)) != 0)
      fail("vdw_q0_bin_dyn q0 differs from vdw_q0_dyn");
    for (int k = 0; k < NQS; k++)
      n_ties += (b_q0[i] == qm20[k]);
    int8_t e_fw = ref_bin8_fw(NQS, qm20, b_q0[i]);
    int8_t e_bw = ref_bin8_bw(NQS, qm20, b_q0[i], b_dr[i], b_dg[i]);
    if (t_fw[i] != e_fw || t_bw[i] != e_bw) {
      fprintf(stderr, "bin8 lane %d q0=%.17g: got (%d,%d) ref (%d,%d)\n", i,
              b_q0[i], (int)t_fw[i], (int)t_bw[i], (int)e_fw, (int)e_bw);
      fail("vdw_q0_bin_dyn bin8 mismatch");
    }
  }
  if (n_ties < NQS - 2)
    fail("vdw_q0_bin_dyn knot-tie lanes missing");

  /* 2. Full cp2k_hpc_vdw_q0_bin across nqs={20,12,25}, tails, vacuum,
   * edge-repair lanes, compute_bw={1,0}, and nqs=129 no-op guard. */
  const int32_t nqs_cases[] = {20, 12, 25};
  const int32_t sizes[] = {1, 7, 63, 64, 65, 131, 257};
  const double q_cut = 5.0, q_min = 1e-5, Z_ab = -0.8491, epsr = 1e-12;

  for (size_t iq = 0; iq < sizeof(nqs_cases) / sizeof(nqs_cases[0]); iq++) {
    const int32_t nqs = nqs_cases[iq];
    double qm[32];
    for (int k = 0; k < nqs; k++)
      qm[k] = q_cut * pow((double)k / (double)(nqs - 1), 1.4);
    qm[0] = 0.0;
    qm[nqs - 1] = q_cut;

    for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
      const int32_t n = sizes[is];
      double *rho = (double *)calloc((size_t)n, sizeof(double));
      double *gx = (double *)calloc((size_t)n, sizeof(double));
      double *gy = (double *)calloc((size_t)n, sizeof(double));
      double *gz = (double *)calloc((size_t)n, sizeof(double));
      double *q0 = (double *)calloc((size_t)n, sizeof(double));
      double *dr = (double *)calloc((size_t)n, sizeof(double));
      double *dg = (double *)calloc((size_t)n, sizeof(double));
      double *q0_eo = (double *)calloc((size_t)n, sizeof(double));
      int8_t *fw = (int8_t *)calloc((size_t)n, sizeof(int8_t));
      int8_t *bw = (int8_t *)calloc((size_t)n, sizeof(int8_t));
      int8_t *fw_eo = (int8_t *)calloc((size_t)n, sizeof(int8_t));

      for (int32_t i = 0; i < n; i++) {
        if (n >= 131 && i >= 64 && i < 128) {
          /* Pure vacuum 64-pt tile */
          rho[i] = 1e-18;
        } else if (i % 19 == 0) {
          /* Scalar edge-repair lane: huge gradient -> |alpha| >= 1e24 */
          rho[i] = 1e-11;
          gx[i] = 1.0;
        } else if (i % 17 == 0) {
          /* Near-saturation edge lane */
          rho[i] = 1e-8;
          gx[i] = 1e-5;
        } else if (i % 11 == 0) {
          /* Vacuum point inside active tile */
          rho[i] = 0.5 * epsr;
        } else {
          double u = fabs(rand_u());
          rho[i] = pow(10.0, -6.0 + 7.0 * u);
          gx[i] = rand_u() * rho[i] * 2.0;
          gy[i] = rand_u() * rho[i] * 2.0;
          gz[i] = rand_u() * rho[i] * 2.0;
        }
      }

      cp2k_hpc_vdw_q0_bin(n, nqs, 1, q_cut, q_min, Z_ab, epsr, qm, rho, gx, gy,
                           gz, q0, dr, dg, fw, bw);
      /* compute_bw=0 must never dereference dr/dg/bw */
      cp2k_hpc_vdw_q0_bin(n, nqs, 0, q_cut, q_min, Z_ab, epsr, qm, rho, gx, gy,
                           gz, q0_eo, NULL, NULL, fw_eo, NULL);

      for (int32_t i = 0; i < n; i++) {
        double rq0, rdr, rdg;
        ref_vdw_q0_point(rho[i], gx[i], gy[i], gz[i], q_cut, q_min, Z_ab, epsr,
                         &rq0, &rdr, &rdg);
        if (!isfinite(q0[i]) || !isfinite(dr[i]) || !isfinite(dg[i]) ||
            !isfinite(q0_eo[i]))
          fail("cp2k_hpc_vdw_q0_bin produced non-finite value");
        if (q0_eo[i] != q0[i] || fw_eo[i] != fw[i])
          fail("cp2k_hpc_vdw_q0_bin compute_bw=0 diverged from compute_bw=1");
        double rel_q0 = fabs(q0[i] - rq0) / (fabs(rq0) + 1e-30);
        double rel_dr = fabs(dr[i] - rdr) / (fabs(rdr) + 1e-30);
        double rel_dg = fabs(dg[i] - rdg) / (fabs(rdg) + 1e-30);
        if (!isfinite(rel_q0) || !isfinite(rel_dr) || !isfinite(rel_dg) ||
            rel_q0 > 1e-13 || rel_dr > 1e-11 || rel_dg > 1e-11) {
          fprintf(stderr,
                  "q0_bin nqs=%d n=%d i=%d rel=(%.3e, %.3e, %.3e)\n", nqs, n, i,
                  rel_q0, rel_dr, rel_dg);
          fail("cp2k_hpc_vdw_q0_bin value/derivative mismatch");
        }
        int8_t e_fw = ref_bin8_fw(nqs, qm, rq0);
        int8_t e_bw = ref_bin8_bw(nqs, qm, rq0, rdr, rdg);
        if (fw[i] != e_fw || bw[i] != e_bw) {
          fprintf(stderr,
                  "q0_bin nqs=%d n=%d i=%d: got (%d,%d) ref (%d,%d)\n", nqs, n,
                  i, (int)fw[i], (int)bw[i], (int)e_fw, (int)e_bw);
          fail("cp2k_hpc_vdw_q0_bin bin8 mismatch");
        }
      }

      free(rho);
      free(gx);
      free(gy);
      free(gz);
      free(q0);
      free(dr);
      free(dg);
      free(q0_eo);
      free(fw);
      free(bw);
      free(fw_eo);
    }
  }

  /* 3. NaN + 63 vacuum lanes must NOT trigger all-vacuum shortcut */
  {
    double qm20[20], nan_rho[64], nan_g[64], nan_q0[64], nan_dr[64], nan_dg[64];
    int8_t nan_fw[64], nan_bw[64];
    for (int k = 0; k < 20; k++)
      qm20[k] = (double)k * (q_cut / 19.0);
    for (int k = 0; k < 64; k++) {
      nan_rho[k] = 0.0;
      nan_g[k] = 0.0;
    }
    nan_rho[0] = NAN;
    cp2k_hpc_vdw_q0(64, q_cut, q_min, Z_ab, epsr, nan_rho, nan_g, nan_g, nan_g,
                     nan_q0, nan_dr, nan_dg);
    if (!isnan(nan_q0[0]))
      fail("cp2k_hpc_vdw_q0 masked NaN+63 vacuum tile");
    cp2k_hpc_vdw_q0_bin(64, 20, 1, q_cut, q_min, Z_ab, epsr, qm20,
                         nan_rho, nan_g, nan_g, nan_g, nan_q0, nan_dr, nan_dg,
                         nan_fw, nan_bw);
    if (!isnan(nan_q0[0]))
      fail("cp2k_hpc_vdw_q0_bin masked NaN+63 vacuum tile");
  }

  /* 4. nqs > 128 no-op guard */
  double qm129[129], s_rho[4] = {0.1, 0.1, 0.1, 0.1}, s_z[4] = {0};
  double s_q0[4] = {-99.0, -99.0, -99.0, -99.0};
  int8_t s_fw[4] = {77, 77, 77, 77};
  for (int k = 0; k < 129; k++)
    qm129[k] = (double)k * 0.05;
  cp2k_hpc_vdw_q0_bin(4, 129, 0, q_cut, q_min, Z_ab, epsr, qm129, s_rho, s_z,
                       s_z, s_z, s_q0, NULL, NULL, s_fw, NULL);
  if (s_q0[0] != -99.0 || s_fw[0] != 77)
    fail("cp2k_hpc_vdw_q0_bin did not guard nqs > 128");

  printf("PASS [5/5]: C++20 vdw_q0_bin_dyn + cp2k_hpc_vdw_q0_bin "
         "(ties, q_end, NaN, edge-repair, tails, eo=0, nqs={20,12,25,129})\n");
}

void cp2k_vdw_transpose_xyz_to_zyx(int nx_loc, int ny, int nz,
                                   const double *src_xyz, double *dst_zyx);
void cp2k_vdw_transpose_xyz_sum2_to_zyx(int nx_loc, int ny, int nz,
                                        const double *src1_xyz,
                                        const double *src2_xyz,
                                        double *dst_zyx);
void cp2k_vdw_transpose_xyz_add_to_zyx(int nx_loc, int ny, int nz,
                                       const double *src_xyz, double *dst_zyx);
void cp2k_vdw_transpose_zyx_to_xyz(int nx_loc, int ny, int nz,
                                   const double *src_zyx, double *dst_xyz);
void cp2k_vdw_transpose_zyx_add_to_xyz(int nx_loc, int ny, int nz,
                                       const double *src_zyx, double *dst_xyz);
void cp2k_vdw_pack_plane_2ch(int num_pe, int ix0, int k_ch, const int *nray_h,
                             const int *pitch_h, const int *ray_off,
                             const int *scount, const int *sdispl,
                             const double _Complex *c_flat,
                             double _Complex *rr_h);
void cp2k_vdw_unpack_plane_2ch(int num_pe, int ix0, int k_ch, const int *nray_h,
                               const int *pitch_h, const int *ray_off,
                               const int *scount, const int *sdispl,
                               const double _Complex *rr_h,
                               double _Complex *c_flat);
void cp2k_vdw_x_fft_fw_chunk_pe_2ch(int nx, int pitch_loc, int r0, int nb,
                                    int num_pe, const int *x_cnt,
                                    const int *x_off, const int *rcount,
                                    const int *rdispl, void *plan,
                                    const double _Complex *sbuf_h,
                                    double _Complex *g_2d_0,
                                    double _Complex *g_2d_1,
                                    double _Complex *scratch_a);
void cp2k_vdw_x_fft_bw_chunk_pe_2ch(int nx, int nray_loc, int pitch_loc, int r0,
                                    int nb, int num_pe, const int *x_cnt,
                                    const int *x_off, const int *rcount,
                                    const int *rdispl, void *plan,
                                    const double _Complex *g_2d_0,
                                    const double _Complex *g_2d_1,
                                    double _Complex *sbuf_h,
                                    double _Complex *scratch_a,
                                    double _Complex *scratch_b);

static void test_w3_2a2_transpose_and_2ch(void) {
  /* 1. Zero-dimension guards (must never dereference pointers) */
  cp2k_vdw_transpose_xyz_to_zyx(0, 5, 9, NULL, NULL);
  cp2k_vdw_transpose_xyz_sum2_to_zyx(7, 0, 9, NULL, NULL, NULL);
  cp2k_vdw_transpose_xyz_add_to_zyx(7, 5, 0, NULL, NULL);
  cp2k_vdw_transpose_zyx_to_xyz(0, 1, 1, NULL, NULL);
  cp2k_vdw_transpose_zyx_add_to_xyz(1, 0, 1, NULL, NULL);

  /* 2. All 5 AVX-512 8x8 transpose variants across odd/even/edge dims */
  const int nxs[] = {1, 7, 13, 34};
  const int nys[] = {1, 5, 17};
  const int nzs[] = {1, 9, 25};
  for (int ix_c = 0; ix_c < 4; ix_c++) {
    for (int iy_c = 0; iy_c < 3; iy_c++) {
      for (int iz_c = 0; iz_c < 3; iz_c++) {
        const int nx = nxs[ix_c], ny = nys[iy_c], nz = nzs[iz_c];
        const size_t n = (size_t)nx * (size_t)ny * (size_t)nz;
        double *a_xyz = (double *)malloc(n * sizeof(double));
        double *b_xyz = (double *)malloc(n * sizeof(double));
        double *dst_zyx = (double *)malloc(n * sizeof(double));
        double *dst_xyz = (double *)malloc(n * sizeof(double));
        if (!a_xyz || !b_xyz || !dst_zyx || !dst_xyz)
          fail("oom in transpose test");

        for (size_t i = 0; i < n; i++) {
          a_xyz[i] = sin(0.13 * (double)i + 0.7);
          b_xyz[i] = cos(0.29 * (double)i - 0.4);
          dst_zyx[i] = -999.0;
          dst_xyz[i] = -888.0;
        }

        /* xyz_to_zyx */
        cp2k_vdw_transpose_xyz_to_zyx(nx, ny, nz, a_xyz, dst_zyx);
        for (int ix = 0; ix < nx; ix++)
          for (int iy = 0; iy < ny; iy++)
            for (int iz = 0; iz < nz; iz++) {
              size_t ixyz = ((size_t)iz * (size_t)ny + (size_t)iy) * (size_t)nx +
                            (size_t)ix;
              size_t izyx = ((size_t)ix * (size_t)ny + (size_t)iy) * (size_t)nz +
                            (size_t)iz;
              if (dst_zyx[izyx] != a_xyz[ixyz])
                fail("cp2k_vdw_transpose_xyz_to_zyx mismatch");
            }

        /* xyz_add_to_zyx */
        cp2k_vdw_transpose_xyz_add_to_zyx(nx, ny, nz, b_xyz, dst_zyx);
        for (int ix = 0; ix < nx; ix++)
          for (int iy = 0; iy < ny; iy++)
            for (int iz = 0; iz < nz; iz++) {
              size_t ixyz = ((size_t)iz * (size_t)ny + (size_t)iy) * (size_t)nx +
                            (size_t)ix;
              size_t izyx = ((size_t)ix * (size_t)ny + (size_t)iy) * (size_t)nz +
                            (size_t)iz;
              if (fabs(dst_zyx[izyx] - (a_xyz[ixyz] + b_xyz[ixyz])) > 1e-15)
                fail("cp2k_vdw_transpose_xyz_add_to_zyx mismatch");
            }

        /* xyz_sum2_to_zyx */
        cp2k_vdw_transpose_xyz_sum2_to_zyx(nx, ny, nz, a_xyz, b_xyz, dst_zyx);
        for (int ix = 0; ix < nx; ix++)
          for (int iy = 0; iy < ny; iy++)
            for (int iz = 0; iz < nz; iz++) {
              size_t ixyz = ((size_t)iz * (size_t)ny + (size_t)iy) * (size_t)nx +
                            (size_t)ix;
              size_t izyx = ((size_t)ix * (size_t)ny + (size_t)iy) * (size_t)nz +
                            (size_t)iz;
              if (fabs(dst_zyx[izyx] - (a_xyz[ixyz] + b_xyz[ixyz])) > 1e-15)
                fail("cp2k_vdw_transpose_xyz_sum2_to_zyx mismatch");
            }

        /* zyx_to_xyz */
        cp2k_vdw_transpose_zyx_to_xyz(nx, ny, nz, dst_zyx, dst_xyz);
        for (size_t i = 0; i < n; i++) {
          if (fabs(dst_xyz[i] - (a_xyz[i] + b_xyz[i])) > 1e-15)
            fail("cp2k_vdw_transpose_zyx_to_xyz mismatch");
        }

        /* zyx_add_to_xyz */
        cp2k_vdw_transpose_zyx_add_to_xyz(nx, ny, nz, dst_zyx, dst_xyz);
        for (size_t i = 0; i < n; i++) {
          if (fabs(dst_xyz[i] - 2.0 * (a_xyz[i] + b_xyz[i])) > 1e-14)
            fail("cp2k_vdw_transpose_zyx_add_to_xyz mismatch");
        }

        free(a_xyz);
        free(b_xyz);
        free(dst_zyx);
        free(dst_xyz);
      }
    }
  }

  /* 3. cp2k_vdw_pack_plane_2ch + cp2k_vdw_unpack_plane_2ch with pitch > nray */
  const int num_pe_p = 4;
  const int nx_loc_p = 5;
  const int nray_h[4] = {7, 0, 13, 3};
  const int pitch_h[4] = {8, 0, 16, 8};
  const int ray_off[4] = {0, 7, 7, 20};
  const int tot_rays = 23;
  int scount[4], sdispl[4];
  int tot_s = 0;
  for (int ip = 0; ip < num_pe_p; ip++) {
    scount[ip] = pitch_h[ip] * nx_loc_p;
    sdispl[ip] = tot_s;
    tot_s += scount[ip];
  }
  double _Complex *c_in0 =
      (double _Complex *)malloc((size_t)tot_rays * sizeof(double _Complex));
  double _Complex *c_in1 =
      (double _Complex *)malloc((size_t)tot_rays * sizeof(double _Complex));
  double _Complex *c_out0 =
      (double _Complex *)malloc((size_t)tot_rays * sizeof(double _Complex));
  double _Complex *c_out1 =
      (double _Complex *)malloc((size_t)tot_rays * sizeof(double _Complex));
  double _Complex *rr_h =
      (double _Complex *)malloc((size_t)(2 * tot_s) * sizeof(double _Complex));
  for (int i = 0; i < 2 * tot_s; i++)
    rr_h[i] = NAN + NAN * I;

  for (int ix0 = 0; ix0 < nx_loc_p; ix0++) {
    for (int r = 0; r < tot_rays; r++) {
      c_in0[r] = (double)(ix0 * 100 + r) + (double)(r - ix0) * I;
      c_in1[r] = (double)(-(ix0 * 100 + r + 1)) + (double)(2 * r + ix0) * I;
    }
    cp2k_vdw_pack_plane_2ch(num_pe_p, ix0, 0, nray_h, pitch_h, ray_off, scount,
                            sdispl, c_in0, rr_h);
    cp2k_vdw_pack_plane_2ch(num_pe_p, ix0, 1, nray_h, pitch_h, ray_off, scount,
                            sdispl, c_in1, rr_h);
    for (int r = 0; r < tot_rays; r++) {
      c_out0[r] = NAN + NAN * I;
      c_out1[r] = NAN + NAN * I;
    }
    cp2k_vdw_unpack_plane_2ch(num_pe_p, ix0, 0, nray_h, pitch_h, ray_off,
                              scount, sdispl, rr_h, c_out0);
    cp2k_vdw_unpack_plane_2ch(num_pe_p, ix0, 1, nray_h, pitch_h, ray_off,
                              scount, sdispl, rr_h, c_out1);
    for (int r = 0; r < tot_rays; r++) {
      if (c_out0[r] != c_in0[r] || c_out1[r] != c_in1[r])
        fail("pack/unpack_plane_2ch round-trip mismatch");
    }
    for (int ip = 0; ip < num_pe_p; ip++) {
      if (nray_h[ip] <= 0)
        continue;
      for (int k = 0; k < 2; k++) {
        size_t base = (size_t)2 * (size_t)sdispl[ip] +
                      (size_t)k * (size_t)scount[ip] +
                      (size_t)pitch_h[ip] * (size_t)ix0;
        for (int p = nray_h[ip]; p < pitch_h[ip]; p++) {
          if (creal(rr_h[base + (size_t)p]) != 0.0 ||
              cimag(rr_h[base + (size_t)p]) != 0.0)
            fail("pack_plane_2ch padding not zeroed");
        }
      }
    }
  }
  free(c_in0);
  free(c_in1);
  free(c_out0);
  free(c_out1);
  free(rr_h);

  /* 4. vdw_transpose_c16 via x_fft_{fw,bw}_chunk_pe_2ch on odd/even dims */
  const int nbs_t[] = {1, 3, 4, 16};
  const int xcs_t[] = {1, 5, 13, 34};
  for (int ib = 0; ib < 4; ib++) {
    const int nb = nbs_t[ib];
    const int nray_loc = nb + 3;
    const int pitch_loc = nray_loc + 2;
    const int r0 = 3;
    int x_cnt[4], x_off[4], rcount[4], rdispl[4];
    int nx_tot = 0;
    for (int ip = 0; ip < 4; ip++) {
      x_cnt[ip] = xcs_t[ip];
      x_off[ip] = nx_tot;
      rcount[ip] = x_cnt[ip] * pitch_loc;
      rdispl[ip] = nx_tot * pitch_loc;
      nx_tot += x_cnt[ip];
    }
    const size_t sbuf_n = (size_t)2 * (size_t)nx_tot * (size_t)pitch_loc;
    double _Complex *sbuf =
        (double _Complex *)fftw_malloc(sbuf_n * sizeof(double _Complex));
    double _Complex *sbuf_out =
        (double _Complex *)fftw_malloc(sbuf_n * sizeof(double _Complex));
    double _Complex *g0 = (double _Complex *)fftw_malloc(
        (size_t)nray_loc * (size_t)nx_tot * sizeof(double _Complex));
    double _Complex *g1 = (double _Complex *)fftw_malloc(
        (size_t)nray_loc * (size_t)nx_tot * sizeof(double _Complex));
    double _Complex *sc_a = (double _Complex *)fftw_malloc(
        (size_t)nb * (size_t)nx_tot * sizeof(double _Complex));
    double _Complex *sc_b = (double _Complex *)fftw_malloc(
        (size_t)nb * (size_t)nx_tot * sizeof(double _Complex));
    for (size_t i = 0; i < sbuf_n; i++) {
      sbuf[i] = sin(0.11 * (double)i + 0.2) + cos(0.19 * (double)i - 0.5) * I;
      sbuf_out[i] = NAN + NAN * I;
    }
    int n_arr[1] = {nx_tot};
    fftw_plan p_fw = fftw_plan_many_dft(1, n_arr, nb, (fftw_complex *)sc_a,
                                        NULL, 1, nx_tot, (fftw_complex *)sc_a,
                                        NULL, 1, nx_tot, FFTW_FORWARD,
                                        FFTW_ESTIMATE);
    fftw_plan p_bw = fftw_plan_many_dft(1, n_arr, nb, (fftw_complex *)sc_b,
                                        NULL, 1, nx_tot, (fftw_complex *)sc_a,
                                        NULL, 1, nx_tot, FFTW_BACKWARD,
                                        FFTW_ESTIMATE);
    cp2k_vdw_x_fft_fw_chunk_pe_2ch(nx_tot, pitch_loc, r0, nb, 4, x_cnt, x_off,
                                   rcount, rdispl, p_fw, sbuf, g0, g1, sc_a);
    cp2k_vdw_x_fft_bw_chunk_pe_2ch(nx_tot, nray_loc, pitch_loc, r0, nb, 4,
                                   x_cnt, x_off, rcount, rdispl, p_bw, g0, g1,
                                   sbuf_out, sc_a, sc_b);
    double max_err = 0.0;
    for (int ip = 0; ip < 4; ip++) {
      for (int k = 0; k < 2; k++) {
        size_t pe_off =
            (size_t)2 * (size_t)rdispl[ip] + (size_t)k * (size_t)rcount[ip];
        for (int ix = 0; ix < x_cnt[ip]; ix++) {
          for (int r = r0; r < r0 + nb; r++) {
            size_t idx = pe_off + (size_t)ix * (size_t)pitch_loc + (size_t)r;
            if (!isfinite(creal(sbuf_out[idx])) ||
                !isfinite(cimag(sbuf_out[idx])))
              fail("x_fft_bw_chunk_pe_2ch produced non-finite output");
            double _Complex rec = sbuf_out[idx] / (double)nx_tot;
            max_err = fmax(max_err, cabs(rec - sbuf[idx]));
          }
          for (int r = nray_loc; r < pitch_loc; r++) {
            size_t idx = pe_off + (size_t)ix * (size_t)pitch_loc + (size_t)r;
            if (creal(sbuf_out[idx]) != 0.0 || cimag(sbuf_out[idx]) != 0.0)
              fail("x_fft_bw_chunk_pe_2ch padding not zeroed");
          }
        }
      }
    }
    if (!isfinite(max_err) || max_err > 1e-12) {
      fprintf(stderr, "x_fft_2ch round-trip nb=%d err=%.3e\n", nb, max_err);
      fail("x_fft_chunk_pe_2ch round-trip mismatch");
    }
    fftw_destroy_plan(p_fw);
    fftw_destroy_plan(p_bw);
    fftw_free(sbuf);
    fftw_free(sbuf_out);
    fftw_free(g0);
    fftw_free(g1);
    fftw_free(sc_a);
    fftw_free(sc_b);
  }
  printf("PASS [6/6]: W3-2A2 AVX-512 8x8 transposes + pack/unpack_plane_2ch + "
         "x_fft_{fw,bw}_chunk_pe_2ch\n");
}

/* Workspace-size query: invalid inputs and size_t overflow return 0. */
static void test_vdw_energy_half_workspace_bytes(void) {
  if (cp2k_hpc_vdw_energy_half_workspace_bytes(0, NQS, 1) != 0 ||
      cp2k_hpc_vdw_energy_half_workspace_bytes(33, NQS, 0) != 0 ||
      cp2k_hpc_vdw_energy_half_workspace_bytes(33, 19, 1) != 0 ||
      cp2k_hpc_vdw_energy_half_workspace_bytes(INT64_MAX, NQS, 64) != 0)
    fail("workspace_bytes must return 0 for invalid input / overflow");
  /* nx=33: l_half=16 -> 2 * 16 * 4 * 20 doubles per thread */
  if (cp2k_hpc_vdw_energy_half_workspace_bytes(33, NQS, 3) !=
          3U * 2U * 16U * 4U * NQS * sizeof(double) ||
      cp2k_hpc_vdw_energy_half_workspace_bytes(2, NQS, 1) !=
          2U * 4U * NQS * sizeof(double))
    fail("workspace_bytes size formula mismatch");
}

/* Portable C plane combine out = hpot*drho + flux (one fma() rounding when
 * __FMA__, else unfused; matches qs_dispersion_nonloc_kernels.c MULADD). */
void cp2k_vdw_fma_plane(int64_t n, const double *hpot, const double *drho,
                        const double *flux, double *out);
static void test_vdw_fma_plane(void) {
  const int64_t sizes[] = {0, 1, 7, 8, 63, 64, 65, 1000};
  for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
    const int64_t n = sizes[is];
    const size_t sz = (size_t)(n > 0 ? n : 1);
    double *h = (double *)malloc(sz * sizeof(double));
    double *d = (double *)malloc(sz * sizeof(double));
    double *f = (double *)malloc(sz * sizeof(double));
    double *o = (double *)malloc(sz * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
      h[i] = rand_u();
      d[i] = rand_u();
      f[i] = rand_u();
      o[i] = NAN;
    }
    cp2k_vdw_fma_plane(n, h, d, f, o);
    for (int64_t i = 0; i < n; i++) {
#if defined(__FMA__)
      const double ref = fma(h[i], d[i], f[i]);
#else
      volatile double prod = h[i] * d[i]; /* MULADD fallback: unfused */
      const double ref = f[i] + prod;
#endif
      if (o[i] != ref)
        fail("cp2k_vdw_fma_plane mismatch vs MULADD reference");
    }
    free(h);
    free(d);
    free(f);
    free(o);
  }
  printf("PASS [0]: energy_half workspace_bytes contract + cp2k_vdw_fma_plane "
         "(bitwise vs MULADD, 8 sizes)\n");
}

void cp2k_vdw_spline_theta_plane_k2(int n_plane, int nqs, int ch0,
                                    const double *q_mesh, const double *d2y_ch0,
                                    const double *d2y_ch1, const double *q0,
                                    const double *rho, const int8_t *bin8,
                                    double *r_pl0, double *r_pl1);
void cp2k_vdw_accum_pot_plane_k2(int n_plane, int nqs, int ch0,
                                 const double *q_mesh, const double *d2y_ch0,
                                 const double *d2y_ch1, const double *q0,
                                 const double *dq0_drho,
                                 const double *dq0_dgradrho, const int8_t *bin8,
                                 const double *u_pl0, const double *u_pl1,
                                 double *potential, double *hpot);

static void ref_k2_spline_and_accum_scalar(
    int n_plane, int nqs, int ch0, const double *q_mesh, const double *d2y_ch0,
    const double *d2y_ch1, const double *q0, const double *rho,
    const double *dq0_drho, const double *dq0_dgradrho, const int8_t *bin8,
    const double *u_pl0, const double *u_pl1, double *r_pl0_ref,
    double *r_pl1_ref, double *pot_ref, double *hpot_ref) {
  const int ch1 = ch0 + 1;
  const int max_lo0 = nqs - 2;
  const double x_end = q_mesh[nqs - 1];
  const int is_last_ch1 = (ch1 == nqs - 1);
  const double val_end1 = is_last_ch1 ? 1.0 : 0.0;

  for (int i = 0; i < n_plane; i++) {
    const int bin = bin8[i];
    const int lo0 = (bin - 1 < 0) ? 0 : ((bin - 1 > max_lo0) ? max_lo0 : bin - 1);
    const double qv = q0[i];

    /* Forward spline theta (K=2) */
    if (bin < 0 || (qv == x_end && lo0 == max_lo0)) {
      r_pl0_ref[i] = 0.0 * rho[i];
      r_pl1_ref[i] = val_end1 * rho[i];
    } else {
      const int hi0 = lo0 + 1;
      const double q_lo = q_mesh[lo0], q_hi = q_mesh[hi0];
      const double dq = q_hi - q_lo;
      const double inv = 1.0 / dq;
      const double a = (qv == q_lo) ? 1.0 : (q_hi - qv) * inv;
      const double b = (qv == q_hi) ? 1.0 : (qv - q_lo) * inv;
      const double c = (a * a * a - a) * (dq * dq) / 6.0;
      const double d = (b * b * b - b) * (dq * dq) / 6.0;
      const double y_lo0 = (ch0 == lo0) ? 1.0 : 0.0;
      const double y_hi0 = (ch0 == hi0) ? 1.0 : 0.0;
      const double y_lo1 = (ch1 == lo0) ? 1.0 : 0.0;
      const double y_hi1 = (ch1 == hi0) ? 1.0 : 0.0;
      r_pl0_ref[i] =
          ((a * y_lo0 + b * y_hi0) + (c * d2y_ch0[lo0] + d * d2y_ch0[hi0])) *
          rho[i];
      r_pl1_ref[i] =
          ((a * y_lo1 + b * y_hi1) + (c * d2y_ch1[lo0] + d * d2y_ch1[hi0])) *
          rho[i];
    }

    /* Backward potential + hpot accumulation (K=2) */
    const double dr = dq0_drho[i];
    const double dg = dq0_dgradrho[i];
    if (bin < 0 || (qv == x_end && lo0 == max_lo0 && dr == 0.0 && dg == 0.0)) {
      if (is_last_ch1)
        pot_ref[i] += u_pl1[i];
    } else {
      const int hi0 = lo0 + 1;
      const double q_lo = q_mesh[lo0], q_hi = q_mesh[hi0];
      const double dq = q_hi - q_lo;
      const double inv = 1.0 / dq;
      const double a = (qv == q_lo) ? 1.0 : (q_hi - qv) * inv;
      const double b = (qv == q_hi) ? 1.0 : (qv - q_lo) * inv;
      const double c = (a * a * a - a) * (dq * dq) / 6.0;
      const double d = (b * b * b - b) * (dq * dq) / 6.0;
      const double e = (3.0 * a * a - 1.0) * dq / 6.0;
      const double f = (3.0 * b * b - 1.0) * dq / 6.0;
      const double y_lo0 = (ch0 == lo0) ? 1.0 : 0.0;
      const double y_hi0 = (ch0 == hi0) ? 1.0 : 0.0;
      const double dp0 =
          ((y_hi0 - y_lo0) * inv) - e * d2y_ch0[lo0] + f * d2y_ch0[hi0];
      const double p0 =
          (a * y_lo0 + b * y_hi0) + (c * d2y_ch0[lo0] + d * d2y_ch0[hi0]);
      const double y_lo1 = (ch1 == lo0) ? 1.0 : 0.0;
      const double y_hi1 = (ch1 == hi0) ? 1.0 : 0.0;
      const double dp1 =
          ((y_hi1 - y_lo1) * inv) - e * d2y_ch1[lo0] + f * d2y_ch1[hi0];
      const double p1 =
          (a * y_lo1 + b * y_hi1) + (c * d2y_ch1[lo0] + d * d2y_ch1[hi0]);
      pot_ref[i] += u_pl0[i] * (p0 + dp0 * dr) + u_pl1[i] * (p1 + dp1 * dr);
      if (qv != x_end)
        hpot_ref[i] += (u_pl0[i] * dp0 + u_pl1[i] * dp1) * dg;
    }
  }
}

static void test_vdw_k2_spline_and_accum(void) {
  const int nqs_cases[] = {20, 12, 25}; /* <=24 C++20 SIMD path + >24 scalar path */
  const int sizes[] = {0, 1, 7, 63, 64, 65, 195};
  double max_rel_r = 0.0, max_rel_p = 0.0, max_rel_h = 0.0;

  for (size_t iq = 0; iq < sizeof(nqs_cases) / sizeof(nqs_cases[0]); iq++) {
    const int nqs = nqs_cases[iq];
    double qm[32], d2_0[32], d2_1[32];
    const double q_cut = 5.0;
    for (int k = 0; k < nqs; k++)
      qm[k] = q_cut * pow((double)k / (double)(nqs - 1), 1.35);
    qm[0] = 0.0;
    qm[nqs - 1] = q_cut;
    const int ch0_cases[3] = {0, nqs / 2 - 1, nqs - 2}; /* interior + last ch1==nqs-1 */

    for (int ic = 0; ic < 3; ic++) {
      const int ch0 = ch0_cases[ic];
      for (int k = 0; k < nqs; k++) {
        d2_0[k] = 0.05 * sin(0.7 * (k + 1) + 0.3 * ch0);
        d2_1[k] = -0.04 * cos(0.9 * (k + 1) - 0.2 * ch0);
      }

      for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
        const int n = sizes[is];
        const size_t sz = (size_t)(n > 0 ? n : 1);
        double *q0 = (double *)calloc(sz, sizeof(double));
        double *rho = (double *)calloc(sz, sizeof(double));
        double *dr = (double *)calloc(sz, sizeof(double));
        double *dg = (double *)calloc(sz, sizeof(double));
        double *u0 = (double *)calloc(sz, sizeof(double));
        double *u1 = (double *)calloc(sz, sizeof(double));
        double *r0 = (double *)calloc(sz, sizeof(double));
        double *r1 = (double *)calloc(sz, sizeof(double));
        double *r0_ref = (double *)calloc(sz, sizeof(double));
        double *r1_ref = (double *)calloc(sz, sizeof(double));
        double *pot = (double *)calloc(sz, sizeof(double));
        double *hpot = (double *)calloc(sz, sizeof(double));
        double *pot_ref = (double *)calloc(sz, sizeof(double));
        double *hpot_ref = (double *)calloc(sz, sizeof(double));
        int8_t *bin8 = (int8_t *)calloc(sz, sizeof(int8_t));

        for (int i = 0; i < n; i++) {
          rho[i] = 0.2 + 0.5 * fabs(rand_u());
          u0[i] = 0.5 + rand_u();
          u1[i] = -0.3 + rand_u();
          pot[i] = pot_ref[i] = 0.1 * rand_u();
          hpot[i] = hpot_ref[i] = 0.1 * rand_u();
          r0[i] = r1[i] = r0_ref[i] = r1_ref[i] = NAN;

          if (n >= 131 && i >= 64 && i < 128) {
            /* Full 64-pt negative sentinel tile */
            q0[i] = q_cut;
            dr[i] = 0.0;
            dg[i] = 0.0;
            bin8[i] = -1;
          } else if (n >= 195 && i >= 128 && i < 136) {
            /* 8-pt negative sentinel subchunk inside mixed tile */
            q0[i] = q_cut;
            dr[i] = 0.0;
            dg[i] = 0.0;
            bin8[i] = -1;
          } else if (i % 13 == 0) {
            /* Negative sentinel lane inside mixed tile */
            q0[i] = q_cut;
            dr[i] = 0.0;
            dg[i] = 0.0;
            bin8[i] = -1;
          } else if (i % 13 == 1) {
            /* Endpoint x_end with zero derivatives */
            q0[i] = q_cut;
            dr[i] = 0.0;
            dg[i] = 0.0;
            bin8[i] = (int8_t)(nqs - 1);
          } else if (i % 13 == 2) {
            /* Endpoint x_end with nonzero derivatives (mixed endpoint) */
            q0[i] = q_cut;
            dr[i] = 0.25 * rand_u();
            dg[i] = 0.15 * rand_u();
            bin8[i] = (int8_t)(nqs - 1);
          } else if (i % 13 == 3) {
            /* Exact knot tie */
            const int lo = i % (nqs - 1);
            q0[i] = qm[lo];
            dr[i] = 0.2 * rand_u();
            dg[i] = 0.2 * rand_u();
            bin8[i] = (int8_t)(lo + 1);
          } else {
            /* Interior point inside interval [qm[lo], qm[lo+1]] */
            const int lo = i % (nqs - 1);
            const double frac = 0.1 + 0.8 * (0.5 * (rand_u() + 1.0));
            q0[i] = qm[lo] + frac * (qm[lo + 1] - qm[lo]);
            dr[i] = 0.3 * rand_u();
            dg[i] = 0.3 * rand_u();
            bin8[i] = (int8_t)(lo + 1);
          }
        }

        cp2k_vdw_spline_theta_plane_k2(n, nqs, ch0, qm, d2_0, d2_1, q0, rho,
                                       bin8, r0, r1);
        cp2k_vdw_accum_pot_plane_k2(n, nqs, ch0, qm, d2_0, d2_1, q0, dr, dg,
                                    bin8, u0, u1, pot, hpot);
        ref_k2_spline_and_accum_scalar(n, nqs, ch0, qm, d2_0, d2_1, q0, rho,
                                       dr, dg, bin8, u0, u1, r0_ref, r1_ref,
                                       pot_ref, hpot_ref);

        for (int i = 0; i < n; i++) {
          if (!isfinite(r0[i]) || !isfinite(r1[i]) || !isfinite(pot[i]) ||
              !isfinite(hpot[i]))
            fail("k2 spline/accum produced non-finite output");
          const double e_r0 = fabs(r0[i] - r0_ref[i]) / (fabs(r0_ref[i]) + 1e-30);
          const double e_r1 = fabs(r1[i] - r1_ref[i]) / (fabs(r1_ref[i]) + 1e-30);
          const double e_p =
              fabs(pot[i] - pot_ref[i]) / (fabs(pot_ref[i]) + 1e-30);
          const double e_h =
              fabs(hpot[i] - hpot_ref[i]) / (fabs(hpot_ref[i]) + 1e-30);
          if (e_r0 > max_rel_r) max_rel_r = e_r0;
          if (e_r1 > max_rel_r) max_rel_r = e_r1;
          if (e_p > max_rel_p) max_rel_p = e_p;
          if (e_h > max_rel_h) max_rel_h = e_h;
          if (!isfinite(e_r0) || !isfinite(e_r1) || !isfinite(e_p) ||
              !isfinite(e_h) || e_r0 > 1e-13 || e_r1 > 1e-13 ||
              e_p > 1e-13 || e_h > 1e-13) {
            fprintf(stderr,
                    "k2 mismatch nqs=%d ch0=%d n=%d i=%d bin=%d rel=(%.3e,%.3e,%.3e,%.3e)\n",
                    nqs, ch0, n, i, (int)bin8[i], fmax(e_r0, e_r1), e_r1, e_p,
                    e_h);
            fail("vdw_spline_theta_plane_k2 / vdw_accum_pot_plane_k2 mismatch");
          }
        }

        free(q0); free(rho); free(dr); free(dg); free(u0); free(u1);
        free(r0); free(r1); free(r0_ref); free(r1_ref);
        free(pot); free(hpot); free(pot_ref); free(hpot_ref); free(bin8);
      }
    }
  }
  printf("PASS [6/6]: K2 spline_theta + accum_pot (nqs={20,12,25}, bin8<0, "
         "mixed x_end, last ch, tails: rel=(%.2e, %.2e, %.2e))\n",
         max_rel_r, max_rel_p, max_rel_h);
}

int main(void) {
  test_vdw_energy_half_workspace_bytes();
  test_vdw_fma_plane();
  test_vdw_energy_half_legality();
  test_vdw_q0_legality();
  test_rtile_fw_gather_div3();
  test_div_hpot_and_bw_pad();
  test_vdw_q0_bin_legality();
  test_w3_2a2_transpose_and_2ch();
  test_vdw_k2_spline_and_accum();
  printf("ALL VDW LEGALITY & ACCURACY TESTS PASSED.\n");
  return 0;
}
