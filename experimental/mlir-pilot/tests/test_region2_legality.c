/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 2A + 2B Legality, Edge-Case, & Alignment Tests   */
/*  Verifies:                                                                 */
/*    1. In-place contraction legality (pad20/pad24, eo=0/1, even/odd nx)     */
/*    2. Region 2B vs Region 1 exact numerical agreement                      */
/*    3. Multi-channel MLIR spline/accum (B=4/8, knots, NaN, sat, garbage)    */
/*    4. FFTW3 unit-stride plan + ray-tiled SIMD bridge + unaligned fallback  */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_vdw.h"

#include <fftw3.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NQS 20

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

/* Independent out-of-place reference for vdW_energy_half on split-complex */
static double ref_vdw_energy_half_oop(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t ray_off_loc, int64_t nqs_pad, int64_t nr_points, double dk,
    const double *b2, double inv_N, int32_t energy_only,
    const double *kernel_20, const double *d2phi_20, const double *thetas_in,
    double *thetas_out) {
  const int even_nx = ((nx & 1) == 0);
  const int even_nz = ((nz & 1) == 0);
  const int64_t ny_half = (ny - 1) / 2;
  const int64_t nz_half = nz / 2;
  const double inv_dk = 1.0 / dk;
  const double dk2_6 = (dk * dk) / 6.0;
  const size_t ray_stride = (size_t)nx * 2U * (size_t)nqs_pad;

  if (!energy_only)
    memcpy(thetas_out, thetas_in, (size_t)nray_loc * ray_stride * sizeof(double));

  double e_acc = 0.0;
  for (int64_t iray = 0; iray < nray_loc; iray++) {
    const int64_t g_ray = ray_off_loc + iray;
    const int64_t iz_h0 = g_ray % nz_h;
    const int64_t iy0 = g_ray / nz_h;
    int64_t ky = iy0;
    if (ky > ny_half)
      ky -= ny;
    const double g2_yz = (double)ky * (double)ky * b2[1] +
                         (double)iz_h0 * (double)iz_h0 * b2[2];
    const double w =
        (iz_h0 == 0 || (even_nz && iz_h0 == nz_half)) ? 1.0 : 2.0;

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

      const double *t_re =
          thetas_in + (size_t)iray * ray_stride + (size_t)ix * 2U * (size_t)nqs_pad;
      const double *t_im = t_re + nqs_pad;
      double u_re[NQS], u_im[NQS];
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
        double *y_re =
            thetas_out + (size_t)iray * ray_stride + (size_t)ix * 2U * (size_t)nqs_pad;
        double *y_im = y_re + nqs_pad;
        for (int q2 = 0; q2 < NQS; q2++) {
          y_re[q2] = u_re[q2] * inv_N;
          y_im[q2] = u_im[q2] * inv_N;
        }
        for (int q2 = NQS; q2 < nqs_pad; q2++) {
          y_re[q2] = 0.0;
          y_im[q2] = 0.0;
        }
      }
    }
    e_acc += w * e_ray;
  }
  return e_acc;
}

static void test_inplace_legality(void) {
  const int64_t nr_points = 128;
  const double dk = 0.1;
  double *K20 = (double *)calloc((size_t)(nr_points + 1) * NQS * NQS, sizeof(double));
  double *D20 = (double *)calloc((size_t)(nr_points + 1) * NQS * NQS, sizeof(double));
  double *K24 = (double *)calloc((size_t)(nr_points + 1) * NQS * 24, sizeof(double));
  double *D24 = (double *)calloc((size_t)(nr_points + 1) * NQS * 24, sizeof(double));

  for (int64_t k = 0; k <= nr_points; k++) {
    for (int q1 = 0; q1 < NQS; q1++) {
      for (int q2 = q1; q2 < NQS; q2++) {
        double kv = rand_u() * exp(-0.02 * (double)k);
        double dv = rand_u() * 0.1 * exp(-0.02 * (double)k);
        K20[k * 400 + q1 * 20 + q2] = kv;
        K20[k * 400 + q2 * 20 + q1] = kv;
        D20[k * 400 + q1 * 20 + q2] = dv;
        D20[k * 400 + q2 * 20 + q1] = dv;
        K24[k * 480 + q1 * 24 + q2] = kv;
        K24[k * 480 + q2 * 24 + q1] = kv;
        D24[k * 480 + q1 * 24 + q2] = dv;
        D24[k * 480 + q2 * 24 + q1] = dv;
      }
    }
  }

  const int64_t nx_cases[] = {2, 3, 17, 32, 33, 64};
  const int64_t pads[] = {20, 24};
  const double b2[3] = {0.011, 0.013, 0.017};
  const int64_t ny = 12, nz = 14, nz_h = nz / 2 + 1;
  const int64_t nray_loc = 19, ray_off_loc = 7;

  for (size_t ic = 0; ic < sizeof(nx_cases) / sizeof(nx_cases[0]); ic++) {
    const int64_t nx = nx_cases[ic];
    const double inv_N = 1.0 / (double)(nx * ny * nz);
    for (size_t ip = 0; ip < 2; ip++) {
      const int64_t pad = pads[ip];
      const size_t total = (size_t)nray_loc * (size_t)nx * 2U * (size_t)pad;
      double *th_orig = (double *)fftw_malloc(total * sizeof(double));
      double *th_ref = (double *)fftw_malloc(total * sizeof(double));
      double *th_work = (double *)fftw_malloc(total * sizeof(double));
      memset(th_orig, 0, total * sizeof(double));

      for (int64_t r = 0; r < nray_loc; r++) {
        for (int64_t ix = 0; ix < nx; ix++) {
          double *re = th_orig + ((size_t)r * (size_t)nx + (size_t)ix) * 2U * (size_t)pad;
          double *im = re + pad;
          for (int q = 0; q < NQS; q++) {
            re[q] = rand_u();
            im[q] = rand_u();
          }
        }
      }

      /* Also prepare Region 1 channel_outer copy for cross-check */
      const int64_t nray_alloc = ((nray_loc + 3) / 4) * 4;
      double *th_r1 = (double *)fftw_malloc((size_t)NQS * (size_t)nray_alloc * (size_t)nx * 2U * sizeof(double));
      memset(th_r1, 0, (size_t)NQS * (size_t)nray_alloc * (size_t)nx * 2U * sizeof(double));
      for (int64_t r = 0; r < nray_loc; r++) {
        for (int64_t ix = 0; ix < nx; ix++) {
          const double *re = th_orig + ((size_t)r * (size_t)nx + (size_t)ix) * 2U * (size_t)pad;
          const double *im = re + pad;
          for (int q = 0; q < NQS; q++) {
            double *dst = th_r1 + (((size_t)q * (size_t)nray_alloc + (size_t)r) * (size_t)nx + (size_t)ix) * 2U;
            dst[0] = re[q];
            dst[1] = im[q];
          }
        }
      }

      for (int eo = 0; eo <= 1; eo++) {
        memcpy(th_work, th_orig, total * sizeof(double));
        double e_ref = ref_vdw_energy_half_oop(
            nx, ny, nz, nz_h, nray_loc, ray_off_loc, pad, nr_points, dk, b2,
            inv_N, eo, K20, D20, th_orig, th_ref);
        double e_r2 = 0.0;
        int32_t rc = cp2k_mlir_vdw_energy_half_split(
            nx, ny, nz, nz_h, nray_loc, nray_loc, ray_off_loc, NQS, pad,
            nr_points, dk, b2, inv_N, eo, (pad == 24) ? K24 : K20,
            (pad == 24) ? D24 : D20, th_work, &e_r2);
        if (rc != 0)
          fail("cp2k_mlir_vdw_energy_half_split returned nonzero");

        double rel_e = fabs(e_r2 - e_ref) / (fabs(e_ref) + 1e-30);
        if (rel_e > 1e-13) {
          fprintf(stderr, "nx=%ld pad=%ld eo=%d rel_e=%.3e\n", (long)nx, (long)pad, eo, rel_e);
          fail("energy mismatch vs OOP reference");
        }

        if (eo == 1) {
          if (memcmp(th_work, th_orig, total * sizeof(double)) != 0)
            fail("energy_only=1 modified thetas_ri!");
        } else {
          double max_dy = 0.0, max_ref = 0.0, max_pad = 0.0;
          for (int64_t r = 0; r < nray_loc; r++) {
            for (int64_t ix = 0; ix < nx; ix++) {
              const double *wr = th_work + ((size_t)r * (size_t)nx + (size_t)ix) * 2U * (size_t)pad;
              const double *rr = th_ref + ((size_t)r * (size_t)nx + (size_t)ix) * 2U * (size_t)pad;
              for (int q = 0; q < NQS; q++) {
                double dr = fabs(wr[q] - rr[q]);
                double di = fabs(wr[pad + q] - rr[pad + q]);
                if (dr > max_dy) max_dy = dr;
                if (di > max_dy) max_dy = di;
                if (fabs(rr[q]) > max_ref) max_ref = fabs(rr[q]);
                if (fabs(rr[pad + q]) > max_ref) max_ref = fabs(rr[pad + q]);
              }
              for (int q = NQS; q < pad; q++) {
                if (fabs(wr[q]) > max_pad) max_pad = fabs(wr[q]);
                if (fabs(wr[pad + q]) > max_pad) max_pad = fabs(wr[pad + q]);
              }
            }
          }
          if (max_dy > 1e-13 * (max_ref + 1e-30) || max_pad != 0.0) {
            fprintf(stderr, "nx=%ld pad=%ld max_dy=%.3e max_pad=%.3e\n",
                    (long)nx, (long)pad, max_dy, max_pad);
            fail("in-place Y output mismatch or nonzero padding!");
          }
        }
      }

      /* Cross-check Region 2B vs Region 1 on eo=0 */
      double e_r1 = 0.0;
      int32_t rc1 = cp2k_mlir_vdw_energy_half(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, NQS, nr_points,
          dk, b2, inv_N, 0, K20, D20, th_r1, &e_r1);
      if (rc1 != 0)
        fail("Region 1 cp2k_mlir_vdw_energy_half failed");
      memcpy(th_work, th_orig, total * sizeof(double));
      double e_r2 = 0.0;
      cp2k_mlir_vdw_energy_half_split(
          nx, ny, nz, nz_h, nray_loc, nray_loc, ray_off_loc, NQS, pad,
          nr_points, dk, b2, inv_N, 0, (pad == 24) ? K24 : K20,
          (pad == 24) ? D24 : D20, th_work, &e_r2);
      double rel_r1_r2 = fabs(e_r2 - e_r1) / (fabs(e_r1) + 1e-30);
      if (rel_r1_r2 > 1e-13) {
        fprintf(stderr, "nx=%ld pad=%ld rel_r1_r2=%.3e\n", (long)nx, (long)pad, rel_r1_r2);
        fail("Region 2B vs Region 1 mismatch");
      }

      fftw_free(th_r1);
      fftw_free(th_orig);
      fftw_free(th_ref);
      fftw_free(th_work);
    }
  }
  free(K20);
  free(D20);
  free(K24);
  free(D24);
  printf("PASS [1/3]: In-place contraction legality (pad20/24, eo=0/1, nx={2,3,17,32,33,64}, R2B==R1==OOP < 1e-13)\n");
}

/* Exact CP2K scalar reference for forward spline + backward accum (with NaN & knot edge cases) */
static void ref_spline_accum(int32_t n_plane, const double *q_mesh,
                             const double *d2y_all, const double *q0,
                             const double *rho, const double *dr,
                             const double *dg, const int32_t *bin,
                             double *theta_ref, double *pot_ref,
                             double *hpot_ref, const double *u_all) {
  const double x_end = q_mesh[NQS - 1];
  for (int32_t i = 0; i < n_plane; i++) {
    int32_t lo_fw = bin[i] - 1;
    if (lo_fw < 0) lo_fw = 0;
    if (lo_fw > NQS - 2) lo_fw = NQS - 2;
    const double qv = q0[i];
    const double rv = rho[i];
    for (int c = 0; c < NQS; c++) {
      double val;
      if (qv == x_end && lo_fw == NQS - 2) {
        val = (c == NQS - 1) ? 1.0 : 0.0;
      } else {
        int hi = lo_fw + 1;
        double dx = q_mesh[hi] - q_mesh[lo_fw];
        double cc = (dx * dx) / 6.0;
        double a = (q_mesh[hi] - qv) / dx;
        double b = (qv - q_mesh[lo_fw]) / dx;
        double cw = (a * a * a - a) * cc;
        double dw = (b * b * b - b) * cc;
        val = (a * (c == lo_fw) + b * (c == hi)) +
              (cw * d2y_all[c * NQS + lo_fw] + dw * d2y_all[c * NQS + hi]);
      }
      theta_ref[(size_t)c * (size_t)n_plane + (size_t)i] = val * rv;
    }

    int32_t lo_bw = lo_fw;
    if (isnan(qv))
      lo_bw = NQS - 2;
    else if (lo_bw < NQS - 2 && qv >= q_mesh[lo_bw + 1])
      lo_bw++;

    double p_acc = 0.0, h_acc = 0.0;
    if (qv == x_end && lo_bw == NQS - 2 && dr[i] == 0.0 && dg[i] == 0.0) {
      p_acc = u_all[(size_t)(NQS - 1) * (size_t)n_plane + (size_t)i];
    } else {
      int hi = lo_bw + 1;
      double dq = q_mesh[hi] - q_mesh[lo_bw];
      double dq_6 = dq / 6.0;
      double inv_dq = 1.0 / dq;
      double a = (q_mesh[hi] - qv) / dq;
      double b = (qv - q_mesh[lo_bw]) / dq;
      double cw = ((a * a * a - a) * dq) * dq_6;
      double dw = ((b * b * b - b) * dq) * dq_6;
      double ew = (3.0 * a * a - 1.0) * dq_6;
      double fw = (3.0 * b * b - 1.0) * dq_6;
      for (int c = 0; c < NQS; c++) {
        double u = u_all[(size_t)c * (size_t)n_plane + (size_t)i];
        double yl = (c == lo_bw) ? 1.0 : 0.0;
        double yh = (c == hi) ? 1.0 : 0.0;
        double d2l = d2y_all[c * NQS + lo_bw];
        double d2h = d2y_all[c * NQS + hi];
        double dP = ((yh - yl) * inv_dq - ew * d2l) + fw * d2h;
        double P = ((a * yl + b * yh) + cw * d2l) + dw * d2h;
        p_acc += u * (P + dP * dr[i]);
        if (qv != x_end)
          h_acc += (u * dP) * dg[i];
      }
    }
    pot_ref[i] = p_acc;
    hpot_ref[i] = h_acc;
  }
}

static void test_spline_accum_edge_cases(void) {
  double q_mesh[NQS];
  for (int k = 0; k < NQS; k++)
    q_mesh[k] = 5.0 * pow((double)k / (double)(NQS - 1), 1.6);
  double d2y_all[NQS * NQS];
  for (int i = 0; i < NQS * NQS; i++)
    d2y_all[i] = rand_u() * 0.5;

  const int32_t sizes[] = {1, 17, 63, 64, 65, 191, 192, 199, 320};
  const int batches[] = {4, 8};

  for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
    const int32_t n = sizes[is];
    double *q0 = (double *)calloc((size_t)n, sizeof(double));
    double *rho = (double *)calloc((size_t)n, sizeof(double));
    double *dr = (double *)calloc((size_t)n, sizeof(double));
    double *dg = (double *)calloc((size_t)n, sizeof(double));
    int32_t *bin = (int32_t *)calloc((size_t)n, sizeof(int32_t));
    double *u_all = (double *)calloc((size_t)NQS * (size_t)n, sizeof(double));
    double *th_ref = (double *)calloc((size_t)NQS * (size_t)n, sizeof(double));
    double *th_got = (double *)calloc((size_t)NQS * (size_t)n, sizeof(double));
    double *pot_ref = (double *)calloc((size_t)n, sizeof(double));
    double *hpot_ref = (double *)calloc((size_t)n, sizeof(double));
    double *pot_got = (double *)calloc((size_t)n, sizeof(double));
    double *hpot_got = (double *)calloc((size_t)n, sizeof(double));

    for (int32_t i = 0; i < n; i++) {
      rho[i] = fabs(rand_u()) + 1e-4;
      dr[i] = rand_u();
      dg[i] = rand_u();
      if (n == 320 && ((i >= 0 && i < 64) || (i >= 128 && i < 256))) {
        /* Contiguous 64-pt and 128-pt pure-vacuum runs exercising vacuum fast-path */
        q0[i] = q_mesh[NQS - 1];
        bin[i] = NQS - 1;
        dr[i] = 0.0;
        dg[i] = 0.0;
      } else if (i % 13 == 0) {
        /* Saturated vacuum endpoint with zero derivatives */
        q0[i] = q_mesh[NQS - 1];
        bin[i] = NQS - 1;
        dr[i] = 0.0;
        dg[i] = 0.0;
      } else if (i % 13 == 1) {
        /* Saturated right endpoint with nonzero derivatives */
        q0[i] = q_mesh[NQS - 1];
        bin[i] = NQS - 1;
      } else if (i % 13 == 2) {
        /* Exact interior knot triggering backward bin bump! */
        int k = 1 + (i % (NQS - 2));
        q0[i] = q_mesh[k];
        bin[i] = k; /* 1-based lower = k (0-based lo = k-1, hi = k -> q0 == x[lo+1]) */
      } else if (i % 13 == 3) {
        /* Exact zero knot */
        q0[i] = q_mesh[0];
        bin[i] = 1;
      } else {
        int k = i % (NQS - 1);
        double frac = 0.5 * (rand_u() + 1.0);
        q0[i] = q_mesh[k] + frac * (q_mesh[k + 1] - q_mesh[k]);
        bin[i] = k + 1;
      }
      for (int c = 0; c < NQS; c++)
        u_all[(size_t)c * (size_t)n + (size_t)i] = rand_u();
    }

    ref_spline_accum(n, q_mesh, d2y_all, q0, rho, dr, dg, bin, th_ref, pot_ref,
                     hpot_ref, u_all);

    const int32_t ps = ((n + 7) / 8) * 8;
    double *u_pad = (double *)fftw_malloc((size_t)NQS * (size_t)ps * sizeof(double));
    double *th_pad = (double *)fftw_malloc((size_t)NQS * (size_t)ps * sizeof(double));
    memset(u_pad, 0, (size_t)NQS * (size_t)ps * sizeof(double));
    for (int c = 0; c < NQS; c++)
      memcpy(u_pad + (size_t)c * (size_t)ps, u_all + (size_t)c * (size_t)n, (size_t)n * sizeof(double));

    for (size_t ib = 0; ib < 2; ib++) {
      const int B = batches[ib];
      /* Pre-poison pot/hpot with NaN & 1e300 to prove is_first=1 never reads stale values! */
      for (int32_t i = 0; i < n; i++) {
        pot_got[i] = (i & 1) ? NAN : 1e300;
        hpot_got[i] = (i & 1) ? -1e300 : NAN;
      }
      memset(th_pad, 0, (size_t)NQS * (size_t)ps * sizeof(double));
      for (int ch0 = 0; ch0 < NQS; ch0 += B) {
        int bcur = (NQS - ch0 < B) ? (NQS - ch0) : B;
        cp2k_mlir_vdw_spline_theta_batch(
            n, ps, NQS, ch0, bcur, q_mesh, d2y_all + (size_t)ch0 * NQS, q0, rho,
            bin, th_pad + (size_t)ch0 * (size_t)ps);
        cp2k_mlir_vdw_accum_pot_batch(
            n, ps, NQS, ch0, bcur, (ch0 == 0) ? 1 : 0, q_mesh,
            d2y_all + (size_t)ch0 * NQS, q0, dr, dg, bin,
            u_pad + (size_t)ch0 * (size_t)ps, pot_got, hpot_got);
      }

      double e_fw = 0.0, e_p = 0.0, e_h = 0.0;
      for (int c = 0; c < NQS; c++) {
        for (int32_t i = 0; i < n; i++) {
          double d = fabs(th_pad[(size_t)c * (size_t)ps + (size_t)i] -
                          th_ref[(size_t)c * (size_t)n + (size_t)i]);
          if (d > e_fw) e_fw = d;
        }
      }
      for (int32_t i = 0; i < n; i++) {
        if (!isfinite(pot_got[i]) || !isfinite(hpot_got[i])) {
          fprintf(stderr, "non-finite at n=%d B=%d i=%d\n", n, B, i);
          fail("is_first=1 leaked poison NaN/1e300!");
        }
        double dp = fabs(pot_got[i] - pot_ref[i]);
        double dh = fabs(hpot_got[i] - hpot_ref[i]);
        if (dp > e_p) e_p = dp;
        if (dh > e_h) e_h = dh;
      }
      if (e_fw > 1e-13 || e_p > 1e-12 || e_h > 1e-12) {
        fprintf(stderr, "n=%d B=%d e_fw=%.3e e_p=%.3e e_h=%.3e\n", n, B, e_fw, e_p, e_h);
        fail("spline/accum batch numerical mismatch");
      }
    }
    fftw_free(u_pad);
    fftw_free(th_pad);

    free(q0); free(rho); free(dr); free(dg); free(bin);
    free(u_all); free(th_ref); free(th_got);
    free(pot_ref); free(hpot_ref); free(pot_got); free(hpot_got);
  }
  printf("PASS [2/3]: Multi-channel MLIR spline/accum (B={4,8}, n={1..199}, knots, sat, NaN-poison is_first=1 < 1e-12)\n");
}

static void test_fftw_bridge_and_alignment(void) {
  const int32_t r_tile = 8;
  const int32_t nray_loc = 19; /* 3 tiles: 8, 8, 3 (tests partial tail tile!) */
  const int32_t nrt = (nray_loc + r_tile - 1) / r_tile;
  const int32_t nx_cases[] = {32, 33, 35};
  const int32_t cfg_b[] = {4, 4, 8};
  const int32_t cfg_pad[] = {20, 24, 24};
  const int32_t align_offs[] = {0, 4, 1}; /* 64B, 32B, 8B (unaligned fallback) */

  double *probe_ptr = (double *)fftw_malloc(4096 * sizeof(double));
  printf("INFO: fftw_malloc alignment mod 64 = %zu, mod 32 = %zu, mod 16 = %zu\n",
         (uintptr_t)probe_ptr & 63U, (uintptr_t)probe_ptr & 31U,
         (uintptr_t)probe_ptr & 15U);
  fftw_free(probe_ptr);

  for (size_t ix_c = 0; ix_c < sizeof(nx_cases) / sizeof(nx_cases[0]); ix_c++) {
    const int32_t nx = nx_cases[ix_c];
    for (size_t ic = 0; ic < 3; ic++) {
      const int32_t B = cfg_b[ic];
      const int32_t pad = cfg_pad[ic];
      const size_t th_elems = (size_t)nray_loc * (size_t)nx * 2U * (size_t)pad + 16U;
      double *th_base = (double *)fftw_malloc(th_elems * sizeof(double));
      fftw_complex *ta = (fftw_complex *)fftw_malloc((size_t)nx * (size_t)r_tile * (size_t)B * sizeof(fftw_complex));
      fftw_complex *tb = (fftw_complex *)fftw_malloc((size_t)nx * (size_t)r_tile * (size_t)B * sizeof(fftw_complex));

      int n_arr[1] = {nx};
      fftw_plan p_fw4 = fftw_plan_many_dft(1, n_arr, 4 * r_tile, ta, NULL, 1, nx, tb, NULL, 1, nx, FFTW_FORWARD, FFTW_ESTIMATE);
      fftw_plan p_bw4 = fftw_plan_many_dft(1, n_arr, 4 * r_tile, tb, NULL, 1, nx, ta, NULL, 1, nx, FFTW_BACKWARD, FFTW_ESTIMATE);
      fftw_plan p_fw8 = (B == 8) ? fftw_plan_many_dft(1, n_arr, 8 * r_tile, ta, NULL, 1, nx, tb, NULL, 1, nx, FFTW_FORWARD, FFTW_ESTIMATE) : NULL;
      fftw_plan p_bw8 = (B == 8) ? fftw_plan_many_dft(1, n_arr, 8 * r_tile, tb, NULL, 1, nx, ta, NULL, 1, nx, FFTW_BACKWARD, FFTW_ESTIMATE) : NULL;

      for (size_t ia = 0; ia < 3; ia++) {
        double *thetas_ri = th_base + align_offs[ia];
        /* Pre-poison thetas_ri including pad slots to verify zero_pad_tail clears them! */
        for (size_t k = 0; k < (size_t)nray_loc * (size_t)nx * 2U * (size_t)pad; k++)
          thetas_ri[k] = 999.0;

        for (int32_t ch0 = 0; ch0 < NQS; ch0 += B) {
          const int32_t bcur = (NQS - ch0 < B) ? (NQS - ch0) : B;
          const size_t s_elems = (size_t)nx * (size_t)nrt * (size_t)bcur * (size_t)r_tile * 2U;
          double *s_in = (double *)fftw_malloc(s_elems * sizeof(double));
          double *s_out = (double *)fftw_malloc(s_elems * sizeof(double));
          for (size_t k = 0; k < s_elems; k++)
            s_in[k] = rand_u();
          memset(s_out, 0, s_elems * sizeof(double));

          fftw_plan pf = (bcur == 8) ? p_fw8 : p_fw4;
          fftw_plan pb = (bcur == 8) ? p_bw8 : p_bw4;

          for (int32_t it = 0; it < nrt; it++) {
            const int32_t ir0 = it * r_tile;
            const int32_t rcur = (nray_loc - ir0 < r_tile) ? (nray_loc - ir0) : r_tile;
            cp2k_mlir_vdw_rtile_fw_gather(nx, nrt, it, bcur, r_tile, s_in, (double *)ta);
            fftw_execute_dft(pf, ta, tb);
            cp2k_mlir_vdw_rtile_fw_scatter_split(nx, nray_loc, pad, ch0, bcur, ir0, rcur, r_tile, (double *)tb, thetas_ri);
          }
          cp2k_mlir_vdw_sfence();

          for (int32_t it = 0; it < nrt; it++) {
            const int32_t ir0 = it * r_tile;
            const int32_t rcur = (nray_loc - ir0 < r_tile) ? (nray_loc - ir0) : r_tile;
            cp2k_mlir_vdw_rtile_bw_gather_split(nx, nray_loc, pad, ch0, bcur, ir0, rcur, r_tile, thetas_ri, (double *)tb);
            fftw_execute_dft(pb, tb, ta);
            cp2k_mlir_vdw_rtile_bw_scatter(nx, nrt, it, bcur, r_tile, (double *)ta, s_out);
          }

          double max_err = 0.0;
          const double inv_nx = 1.0 / (double)nx;
          for (int32_t ix = 0; ix < nx; ix++) {
            for (int32_t it = 0; it < nrt; it++) {
              const int32_t rcur = (nray_loc - it * r_tile < r_tile) ? (nray_loc - it * r_tile) : r_tile;
              for (int32_t c = 0; c < bcur; c++) {
                for (int32_t r = 0; r < rcur; r++) {
                  size_t idx = (((size_t)ix * (size_t)bcur + (size_t)c) * (size_t)nrt + (size_t)it) * (size_t)r_tile + (size_t)r;
                  double dr = fabs(s_out[2 * idx] * inv_nx - s_in[2 * idx]);
                  double di = fabs(s_out[2 * idx + 1] * inv_nx - s_in[2 * idx + 1]);
                  if (dr > max_err) max_err = dr;
                  if (di > max_err) max_err = di;
                }
              }
            }
          }
          if (max_err > 1e-13) {
            fprintf(stderr, "nx=%d B=%d pad=%d align_off=%d ch0=%d err=%.3e\n",
                    nx, B, pad, align_offs[ia], ch0, max_err);
            fail("FFTW unit-stride + ray-tile round-trip error!");
          }
          fftw_free(s_in);
          fftw_free(s_out);
        }
        /* Verify pad slots 20..23 are strictly zero! */
        if (pad > NQS) {
          for (int32_t r = 0; r < nray_loc; r++) {
            for (int32_t ix = 0; ix < nx; ix++) {
              const double *re = thetas_ri + ((size_t)r * (size_t)nx + (size_t)ix) * 2U * (size_t)pad;
              for (int q = NQS; q < pad; q++) {
                if (re[q] != 0.0 || re[pad + q] != 0.0)
                  fail("pad slot not zeroed by fw_scatter_split!");
              }
            }
          }
        }
      }
      fftw_destroy_plan(p_fw4);
      fftw_destroy_plan(p_bw4);
      if (p_fw8) fftw_destroy_plan(p_fw8);
      if (p_bw8) fftw_destroy_plan(p_bw8);
      fftw_free(ta);
      fftw_free(tb);
      fftw_free(th_base);
    }
  }
  printf("PASS [3/3]: FFTW3 unit-stride C2C + ray-tiled SIMD bridge (64B/32B/8B align, nx={32,33,35}, pad=20/24 < 1e-13)\n");
}

int main(void) {
  test_inplace_legality();
  test_spline_accum_edge_cases();
  test_fftw_bridge_and_alignment();
  printf("ALL REGION 2A + 2B LEGALITY & ALIGNMENT TESTS PASSED!\n");
  return 0;
}
