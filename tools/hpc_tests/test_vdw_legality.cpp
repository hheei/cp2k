/*----------------------------------------------------------------------------*/
/*  CP2K HPC — Non-Local vdW Legality & Accuracy Tests (C++20 + Thin C ABI)   */
/*  Verifies:                                                                 */
/*    1. C++20 vdW_energy_half (eo=0/1, even/odd nx, read-only eo=1, <1e-13)   */
/*    2. C++20 get_q0_on_grid_vdw (vacuum, interior, [35,40] sat, underflow,   */
/*       |a|>=1e24, q_min clamp, DRSLL & LMKLL, non-multiple-of-64 tails)     */
/*    3. Ray-tiled 3-dir fw_gather + FFTW3 unit-stride plan (div_hpot path)   */
/*    4. Caller-owned energy_half workspace contract & C++20 fma plane combine */
/*    5. cp2k::vdw internal C++20 kernels + C ABI transposes / pack / spline  */
/*----------------------------------------------------------------------------*/
#include "qs_dispersion_nonloc_kernels.hpp"
#include "qs_dispersion_nonloc_ops.h"

#include <fftw3.h>
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <omp.h>
#include <vector>

namespace {

constexpr int NQS = 20;
constexpr double VDW_PI = 3.14159265358979323846264338;
using cdbl = std::complex<double>;

uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
double rand_u() {
  rng_state ^= rng_state >> 12;
  rng_state ^= rng_state << 25;
  rng_state ^= rng_state >> 27;
  uint64_t x = rng_state * 0x2545F4914F6CDD1DULL;
  return (static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

[[noreturn]] void fail(const char *msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg);
  std::exit(1);
}

/* Independent out-of-place reference for vdW_energy_half on channel_outer */
template <int NQS>
double ref_vdw_energy_half_oop(int64_t nx, int64_t ny, int64_t nz, int64_t nz_h,
                               int64_t nray_loc, int64_t nray_alloc,
                               int64_t ray_off_loc, int64_t nr_points,
                               double dk, const double *b2, double inv_N,
                               int32_t energy_only, const double *kernel,
                               const double *d2phi, const double *thetas_in,
                               double *thetas_out) {
  const bool even_nx = ((nx & 1) == 0);
  const bool even_nz = ((nz & 1) == 0);
  const int64_t ny_half = (ny - 1) / 2;
  const int64_t nz_half = nz / 2;
  const double inv_dk = 1.0 / dk;
  const double dk2_6 = (dk * dk) / 6.0;
  const size_t ch_stride =
      static_cast<size_t>(nray_alloc) * static_cast<size_t>(nx) * 2U;

  if (!energy_only)
    std::memcpy(thetas_out, thetas_in,
                static_cast<size_t>(NQS) * ch_stride * sizeof(double));

  double e_acc = 0.0;
  for (int64_t iray = 0; iray < nray_loc; iray++) {
    const int64_t g_ray = ray_off_loc + iray;
    const int64_t iz_h0 = g_ray % nz_h;
    const int64_t iy0 = g_ray / nz_h;
    int64_t ky = iy0;
    if (ky > ny_half)
      ky -= ny;
    const double g2_yz = static_cast<double>(ky) * static_cast<double>(ky) * b2[1] +
                         static_cast<double>(iz_h0) * static_cast<double>(iz_h0) * b2[2];
    const double w = (iz_h0 == 0 || (even_nz && iz_h0 == nz_half)) ? 1.0 : 2.0;

    double e_ray = 0.0;
    for (int64_t ix = 0; ix < nx; ix++) {
      int64_t kx = ix;
      if (kx > (nx - 1) / 2)
        kx -= nx;
      if (even_nx && ix == nx / 2)
        kx = nx / 2;
      const double g = std::sqrt(static_cast<double>(kx) * static_cast<double>(kx) * b2[0] + g2_yz);
      int64_t k_i = static_cast<int64_t>(g * inv_dk);
      if (k_i < 0)
        k_i = 0;
      if (k_i > nr_points - 1)
        k_i = nr_points - 1;
      if (g < dk * static_cast<double>(k_i) && k_i > 0)
        k_i--;
      else if (g >= dk * static_cast<double>(k_i + 1) && k_i < nr_points - 1)
        k_i++;
      double A = (dk * static_cast<double>(k_i + 1) - g) * inv_dk;
      double B = (g - dk * static_cast<double>(k_i)) * inv_dk;
      double C = ((A * A) * A - A) * dk2_6;
      double D = ((B * B) * B - B) * dk2_6;
      if (std::fmod(g, dk) == 0.0) {
        A = 1.0;
        B = C = D = 0.0;
      }

      double K[NQS][NQS];
      const double *K0 = kernel + static_cast<size_t>(k_i) * NQS * NQS;
      const double *K1 = kernel + static_cast<size_t>(k_i + 1) * NQS * NQS;
      const double *D0 = d2phi + static_cast<size_t>(k_i) * NQS * NQS;
      const double *D1 = d2phi + static_cast<size_t>(k_i + 1) * NQS * NQS;
      for (int q1 = 0; q1 < NQS; q1++) {
        for (int q2 = 0; q2 < NQS; q2++) {
          K[q1][q2] = A * K0[q1 * NQS + q2] + B * K1[q1 * NQS + q2] +
                      C * D0[q1 * NQS + q2] + D * D1[q1 * NQS + q2];
        }
      }

      double t_re[NQS], t_im[NQS], u_re[NQS], u_im[NQS];
      for (int q = 0; q < NQS; q++) {
        const size_t off =
            static_cast<size_t>(q) * ch_stride +
            (static_cast<size_t>(iray) * static_cast<size_t>(nx) +
             static_cast<size_t>(ix)) *
                2U;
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
          const size_t off =
              static_cast<size_t>(q2) * ch_stride +
              (static_cast<size_t>(iray) * static_cast<size_t>(nx) +
               static_cast<size_t>(ix)) *
                  2U;
          thetas_out[off] = u_re[q2] * inv_N;
          thetas_out[off + 1U] = u_im[q2] * inv_N;
        }
      }
    }
    e_acc += w * e_ray;
  }
  return e_acc;
}

template <int NQS>
void test_vdw_energy_half_legality() {
  const int64_t nr_points = 128;
  const double dk = 0.1;
  double *kernel = static_cast<double *>(
      std::calloc(static_cast<size_t>(nr_points + 1) * NQS * NQS, sizeof(double)));
  double *d2phi = static_cast<double *>(
      std::calloc(static_cast<size_t>(nr_points + 1) * NQS * NQS, sizeof(double)));

  for (int64_t k = 0; k <= nr_points; k++) {
    for (int q1 = 0; q1 < NQS; q1++) {
      for (int q2 = q1; q2 < NQS; q2++) {
        double kv = rand_u() * std::exp(-0.02 * static_cast<double>(k));
        double dv = rand_u() * 0.1 * std::exp(-0.02 * static_cast<double>(k));
        kernel[k * NQS * NQS + q1 * NQS + q2] = kv;
        kernel[k * NQS * NQS + q2 * NQS + q1] = kv;
        d2phi[k * NQS * NQS + q1 * NQS + q2] = dv;
        d2phi[k * NQS * NQS + q2 * NQS + q1] = dv;
      }
    }
  }

  const int64_t nx_cases[] = {2, 3, 17, 32, 33, 64};
  const double b2[3] = {0.011, 0.013, 0.017};
  const int64_t ny = 12, nz = 14, nz_h = nz / 2 + 1;
  const int64_t nray_loc = 19, nray_alloc = 24, ray_off_loc = 7;

  for (size_t ic = 0; ic < sizeof(nx_cases) / sizeof(nx_cases[0]); ic++) {
    const int64_t nx = nx_cases[ic];
    const double inv_N = 1.0 / static_cast<double>(nx * ny * nz);
    const size_t total = static_cast<size_t>(NQS) *
                         static_cast<size_t>(nray_alloc) *
                         static_cast<size_t>(nx) * 2U;
    double *th_orig = static_cast<double *>(fftw_malloc(total * sizeof(double)));
    double *th_ref = static_cast<double *>(fftw_malloc(total * sizeof(double)));
    double *th_work = static_cast<double *>(fftw_malloc(total * sizeof(double)));
    for (size_t k = 0; k < total; k++)
      th_orig[k] = rand_u();
    const size_t ws_bytes = cp2k_hpc_vdw_energy_half_workspace_bytes(
        nx, NQS, static_cast<int32_t>(omp_get_max_threads()));
    if (ws_bytes == 0 || ws_bytes % sizeof(double) != 0)
      fail("cp2k_hpc_vdw_energy_half_workspace_bytes returned invalid size");
    const int64_t ws_elems = static_cast<int64_t>(ws_bytes / sizeof(double));
    double *ws = static_cast<double *>(fftw_malloc(ws_bytes));

    for (int eo = 0; eo <= 1; eo++) {
      std::memcpy(th_work, th_orig, total * sizeof(double));
      double e_ref = ref_vdw_energy_half_oop<NQS>(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, nr_points, dk,
          b2, inv_N, eo, kernel, d2phi, th_orig, th_ref);
      double e_got = 0.0;
      int32_t rc = cp2k_hpc_vdw_energy_half(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, NQS, nr_points,
          dk, b2, inv_N, eo, kernel, d2phi, th_work, nullptr, 0, &e_got);
      if (rc != 3 || std::memcmp(th_work, th_orig, total * sizeof(double)) != 0)
        fail("NULL workspace must return 3 and leave thetas_h untouched");
      rc = cp2k_hpc_vdw_energy_half(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, NQS, nr_points,
          dk, b2, inv_N, eo, kernel, d2phi, th_work, ws, ws_elems - 1, &e_got);
      if (rc != 3 || std::memcmp(th_work, th_orig, total * sizeof(double)) != 0)
        fail("undersized workspace must return 3 and leave thetas_h untouched");
      rc = cp2k_hpc_vdw_energy_half(
          nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, NQS, nr_points,
          dk, b2, inv_N, eo, kernel, d2phi, th_work, ws, ws_elems, &e_got);
      if (rc != 0)
        fail("cp2k_hpc_vdw_energy_half returned nonzero");

      double rel_e = std::fabs(e_got - e_ref) / (std::fabs(e_ref) + 1e-30);
      if (!std::isfinite(e_got) || !std::isfinite(rel_e) || rel_e > 1e-13) {
        std::fprintf(stderr, "nx=%ld eo=%d e_got=%.3e rel_e=%.3e\n",
                     static_cast<long>(nx), eo, e_got, rel_e);
        fail("energy mismatch vs OOP reference");
      }

      if (eo == 1) {
        if (std::memcmp(th_work, th_orig, total * sizeof(double)) != 0)
          fail("energy_only=1 modified thetas_h!");
      } else {
        double max_dy = 0.0, max_ref = 0.0;
        const size_t ch_stride =
            static_cast<size_t>(nray_alloc) * static_cast<size_t>(nx) * 2U;
        for (int q = 0; q < NQS; q++) {
          for (int64_t r = 0; r < nray_loc; r++) {
            for (int64_t ix = 0; ix < nx; ix++) {
              const size_t off =
                  static_cast<size_t>(q) * ch_stride +
                  (static_cast<size_t>(r) * static_cast<size_t>(nx) +
                   static_cast<size_t>(ix)) *
                      2U;
              if (!std::isfinite(th_work[off]) || !std::isfinite(th_work[off + 1U]))
                fail("vdW_energy_half produced non-finite output");
              double dr = std::fabs(th_work[off] - th_ref[off]);
              double di = std::fabs(th_work[off + 1U] - th_ref[off + 1U]);
              max_dy = std::fmax(max_dy, std::fmax(dr, di));
              max_ref = std::fmax(max_ref, std::fmax(std::fabs(th_ref[off]),
                                                     std::fabs(th_ref[off + 1U])));
            }
          }
        }
        if (!std::isfinite(max_dy) || max_dy > 1e-13 * (max_ref + 1e-30)) {
          std::fprintf(stderr, "nx=%ld max_dy=%.3e max_ref=%.3e\n",
                       static_cast<long>(nx), max_dy, max_ref);
          fail("vdW_energy_half output mismatch!");
        }
      }
    }
    fftw_free(th_orig);
    fftw_free(th_ref);
    fftw_free(th_work);
    fftw_free(ws);
  }
  std::free(kernel);
  std::free(d2phi);
  std::printf("PASS [1/3]: C++20 vdW_energy_half legality (eo=0/1, "
              "nqs=%d, nx={2,3,17,32,33,64}, rel < 1e-13)\n", NQS);
}

void ref_vdw_q0_point(double rho, double gxi, double gyi, double gzi,
                      double q_cut, double q_min, double Z_ab, double epsr,
                      double *q0_out, double *dr_out, double *dg_out) {
  if (rho < epsr) {
    *q0_out = q_cut;
    *dr_out = 0.0;
    *dg_out = 0.0;
    return;
  }
  const double lda_a = 0.031091, lda_a1 = 0.2137;
  const double b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
  const double kF = std::cbrt(3.0 * VDW_PI * VDW_PI * rho);
  const double r_s = std::cbrt(3.0 / (4.0 * VDW_PI * rho));
  const double srs = std::sqrt(r_s);
  const double g2 = gxi * gxi + gyi * gyi + gzi * gzi;
  const double grad_corr = (-Z_ab) / (36.0 * kF * (rho * rho)) * g2;
  const double lda1 = 8.0 * VDW_PI / 3.0 * (lda_a * (1.0 + lda_a1 * r_s));
  const double lda2 =
      2.0 * lda_a * (b1 * srs + b2 * r_s + b3 * r_s * srs + b4 * r_s * r_s);
  const double log_term = std::log1p(1.0 / lda2);
  const double q = kF + lda1 * log_term + grad_corr;
  const double alpha = q / q_cut;
  double deriv = 0.0, mult = 1.0, exponent = 0.0;
  for (int m = 1; m <= 12; m++) {
    deriv += mult;
    mult *= alpha;
    exponent += mult / static_cast<double>(m);
  }
  const double exp_neg = std::exp(-exponent);
  double q0_val = -q_cut * std::expm1(-exponent);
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

void test_vdw_q0_legality() {
  const double q_cut = 5.0, q_min = 1e-5, epsr = 1e-12;
  const double zabs[2] = {-0.8491, -1.887};
  const int32_t sizes[] = {0, 1, 17, 63, 64, 65, 199, 320, 1037};
  double max_rel_q0 = 0.0, max_rel_dr = 0.0, max_rel_dg = 0.0;

  for (int iz = 0; iz < 2; iz++) {
    const double Z_ab = zabs[iz];
    for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
      const int32_t n = sizes[is];
      const size_t sz = static_cast<size_t>(n > 0 ? n : 1);
      double *rho = static_cast<double *>(std::calloc(sz, sizeof(double)));
      double *gx = static_cast<double *>(std::calloc(sz, sizeof(double)));
      double *gy = static_cast<double *>(std::calloc(sz, sizeof(double)));
      double *gz = static_cast<double *>(std::calloc(sz, sizeof(double)));
      double *q0 = static_cast<double *>(std::calloc(sz, sizeof(double)));
      double *dr = static_cast<double *>(std::calloc(sz, sizeof(double)));
      double *dg = static_cast<double *>(std::calloc(sz, sizeof(double)));

      for (int32_t i = 0; i < n; i++) {
        q0[i] = dr[i] = dg[i] = std::numeric_limits<double>::quiet_NaN();
        if (n >= 320 && i >= 64 && i < 128) {
          rho[i] = 1e-18 * (1.0 + std::fabs(rand_u()));
          gx[i] = gy[i] = gz[i] = 0.0;
        } else if (i % 19 == 0) {
          rho[i] = 1e-16;
          gx[i] = 1e3;
          gy[i] = -1e3;
          gz[i] = 1e3;
        } else if (i % 19 == 1) {
          rho[i] = 80.0 + 40.0 * std::fabs(rand_u());
          gx[i] = 20.0 * rand_u();
          gy[i] = 20.0 * rand_u();
          gz[i] = 20.0 * rand_u();
        } else if (i % 19 == 2) {
          rho[i] = 1.65 + 0.15 * rand_u();
          gx[i] = 0.5 * rand_u();
          gy[i] = 0.5 * rand_u();
          gz[i] = 0.5 * rand_u();
        } else if (i % 19 == 3) {
          rho[i] = 1e-11;
          gx[i] = 20.0;
          gy[i] = 20.0;
          gz[i] = 20.0;
        } else if (i % 19 == 4) {
          rho[i] = 2e-12;
          gx[i] = 1e-14;
          gy[i] = 1e-14;
          gz[i] = 1e-14;
        } else {
          double log_r = -10.0 + 11.5 * (0.5 * (rand_u() + 1.0));
          rho[i] = std::pow(10.0, log_r);
          double gscale =
              std::pow(rho[i], 4.0 / 3.0) * (0.2 + 2.0 * std::fabs(rand_u()));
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
        if (!std::isfinite(q0[i]) || !std::isfinite(dr[i]) ||
            !std::isfinite(dg[i])) {
          std::fprintf(stderr, "non-finite q0 at n=%d i=%d rho=%.3e\n", n, i,
                       rho[i]);
          fail("cp2k_hpc_vdw_q0 produced NaN/Inf!");
        }
        double eq = std::fabs(q0[i] - rq0) / (std::fabs(rq0) + 1e-30);
        double er = std::fabs(dr[i] - rdr) / (std::fabs(rdr) + 1e-14);
        double eg = std::fabs(dg[i] - rdg) / (std::fabs(rdg) + 1e-14);
        max_rel_q0 = std::fmax(max_rel_q0, eq);
        max_rel_dr = std::fmax(max_rel_dr, er);
        max_rel_dg = std::fmax(max_rel_dg, eg);
        if (!std::isfinite(eq) || !std::isfinite(er) || !std::isfinite(eg) ||
            eq > 1e-13 || er > 1e-12 || eg > 1e-12) {
          std::fprintf(stderr,
                       "n=%d i=%d Z=%.4f rho=%.3e eq=%.3e er=%.3e eg=%.3e\n",
                       n, i, Z_ab, rho[i], eq, er, eg);
          fail("cp2k_hpc_vdw_q0 numerical mismatch vs Dion/Soler reference!");
        }
      }

      std::free(rho);
      std::free(gx);
      std::free(gy);
      std::free(gz);
      std::free(q0);
      std::free(dr);
      std::free(dg);
    }
  }

  {
    const double z_ab = -0.8491;
    double lo = 10.0, hi = 12.0, ex_check = 0.0;
    for (int it = 0; it <= 80; it++) {
      double mid = 0.5 * (lo + hi);
      double kf = std::cbrt(3.0 * VDW_PI * VDW_PI * mid);
      double rs = std::cbrt(3.0 / (4.0 * VDW_PI * mid));
      double srs = std::sqrt(rs);
      double l1 = 8.0 * VDW_PI / 3.0 * (0.031091 * (1.0 + 0.2137 * rs));
      double l2 = 2.0 * 0.031091 *
                  (7.5957 * srs + 3.5876 * rs + 1.6382 * rs * srs +
                   0.49294 * rs * rs);
      double q = kf + l1 * std::log1p(1.0 / l2);
      double a = q / q_cut;
      double mult = 1.0, ex = 0.0;
      for (int m = 1; m <= 12; m++) {
        mult *= a;
        ex += mult / static_cast<double>(m);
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
      std::fprintf(stderr, "FAIL [vdw expon=37.2 bracket]: achieved expon=%.17g\n",
                   ex_check);
      fail("expon=37.2 density bracket failed to reach target exponent");
    }
    const double rho_372 = 0.5 * (lo + hi);
    double r64[64], zero64[64], q0_64[64], dr_64[64], dg_64[64], qm20[NQS];
    int8_t fw_64[64], bw_64[64];
    for (int k = 0; k < NQS; k++)
      qm20[k] = static_cast<double>(k) * (q_cut / static_cast<double>(NQS - 1));
    for (int k = 0; k < 64; k++) {
      r64[k] = rho_372;
      zero64[k] = 0.0;
    }
    double rq0_372, rdr_372, rdg_372;
    ref_vdw_q0_point(rho_372, 0.0, 0.0, 0.0, q_cut, q_min, z_ab, epsr, &rq0_372,
                     &rdr_372, &rdg_372);
    cp2k_hpc_vdw_q0(64, q_cut, q_min, z_ab, epsr, r64, zero64, zero64, zero64,
                    q0_64, dr_64, dg_64);
    if (!(q0_64[0] < q_cut) || !std::isfinite(q0_64[0]) ||
        !std::isfinite(dr_64[0]) || !std::isfinite(dg_64[0]) ||
        std::fabs(q0_64[0] - rq0_372) / std::fabs(rq0_372) > 1e-13 ||
        std::fabs(dr_64[0] - rdr_372) / std::fabs(rdr_372) > 1e-12 ||
        std::fabs(dg_64[0] - rdg_372) / std::fabs(rdg_372) > 1e-12) {
      fail("standalone vdw_q0 expon=37.2 saturation repair failed");
    }
    cp2k_hpc_vdw_q0_bin(64, NQS, 1, q_cut, q_min, z_ab, epsr, qm20, r64,
                        zero64, zero64, zero64, q0_64, dr_64, dg_64, fw_64,
                        bw_64);
    if (!(q0_64[0] < q_cut) || fw_64[0] == -1 || !std::isfinite(q0_64[0]) ||
        !std::isfinite(dr_64[0]) || !std::isfinite(dg_64[0]) ||
        std::fabs(q0_64[0] - rq0_372) / std::fabs(rq0_372) > 1e-13 ||
        std::fabs(dr_64[0] - rdr_372) / std::fabs(rdr_372) > 1e-12 ||
        std::fabs(dg_64[0] - rdg_372) / std::fabs(rdg_372) > 1e-12) {
      fail("expon=37.2 saturation repair regressed");
    }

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
      std::feclearexcept(FE_ALL_EXCEPT);
      cp2k_hpc_vdw_q0(nn, 5.0, q_min, z_ab, 1e-12, erho, egx, egy, egz, eq0,
                      edr, edg);
      if (std::fetestexcept(FE_INVALID) != 0)
        fail("extreme gradient saturation raised FE_INVALID in vdw_q0");
      for (int32_t k = 0; k < nn; k++) {
        if (eq0[k] != 5.0 || edr[k] != 0.0 || edg[k] != 0.0)
          fail("extreme gradient saturation produced wrong/NaN values in vdw_q0");
      }
      std::feclearexcept(FE_ALL_EXCEPT);
      cp2k_hpc_vdw_q0_bin(nn, NQS, 1, 5.0, q_min, z_ab, 1e-12, qm20, erho, egx,
                          egy, egz, eq0, edr, edg, efw, ebw);
      if (std::fetestexcept(FE_INVALID) != 0)
        fail("extreme gradient saturation raised FE_INVALID in vdw_q0_bin");
      for (int32_t k = 0; k < nn; k++) {
        if (eq0[k] != 5.0 || edr[k] != 0.0 || edg[k] != 0.0 ||
            efw[k] != -1 || ebw[k] != -1)
          fail("extreme gradient saturation wrong in vdw_q0_bin");
      }
    }
  }
  std::printf("PASS [2/3]: C++20 get_q0_on_grid_vdw (DRSLL+LMKLL, 9 sizes, "
              "max_rel=(%.2e, %.2e, %.2e))\n",
              max_rel_q0, max_rel_dr, max_rel_dg);
}

void test_rtile_fw_gather_div3() {
  const int32_t r_tile = 8, bcur = 3, nray_loc = 19;
  const int32_t nrt = (nray_loc + r_tile - 1) / r_tile;
  const int32_t nx_cases[] = {32, 33, 35};

  for (size_t ic = 0; ic < sizeof(nx_cases) / sizeof(nx_cases[0]); ic++) {
    const int32_t nx = nx_cases[ic];
    const size_t s_elems =
        static_cast<size_t>(nx) * nrt * bcur * r_tile * 2U;
    double *sbuf = static_cast<double *>(fftw_malloc(s_elems * sizeof(double)));
    fftw_complex *ta = static_cast<fftw_complex *>(
        fftw_malloc(static_cast<size_t>(nx) * r_tile * bcur * sizeof(fftw_complex)));
    fftw_complex *tb = static_cast<fftw_complex *>(
        fftw_malloc(static_cast<size_t>(nx) * r_tile * bcur * sizeof(fftw_complex)));
    for (size_t k = 0; k < s_elems; k++)
      sbuf[k] = rand_u();

    int n_arr[1] = {nx};
    fftw_plan p_fw =
        fftw_plan_many_dft(1, n_arr, bcur * r_tile, ta, nullptr, 1, nx, tb,
                           nullptr, 1, nx, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan p_bw =
        fftw_plan_many_dft(1, n_arr, bcur * r_tile, tb, nullptr, 1, nx, ta,
                           nullptr, 1, nx, FFTW_BACKWARD, FFTW_ESTIMATE);

    double max_err = 0.0;
    const double inv_nx = 1.0 / static_cast<double>(nx);
    for (int32_t it = 0; it < nrt; it++) {
      cp2k_hpc_vdw_rtile_fw_gather(nx, nrt, it, bcur, r_tile, sbuf,
                                   reinterpret_cast<double *>(ta));
      fftw_execute_dft(p_fw, ta, tb);
      fftw_execute_dft(p_bw, tb, ta);
      for (int32_t c = 0; c < bcur; c++) {
        for (int32_t r = 0; r < r_tile; r++) {
          for (int32_t ix = 0; ix < nx; ix++) {
            const size_t sidx =
                (((static_cast<size_t>(ix) * bcur + c) * nrt + it) * r_tile) +
                r;
            const size_t tidx = (static_cast<size_t>(c) * r_tile + r) * nx + ix;
            max_err = std::fmax(max_err,
                                std::fabs(ta[tidx][0] * inv_nx - sbuf[2 * sidx]));
            max_err = std::fmax(max_err,
                                std::fabs(ta[tidx][1] * inv_nx - sbuf[2 * sidx + 1]));
          }
        }
      }
    }
    if (max_err > 1e-13) {
      std::fprintf(stderr, "rtile_fw_gather nx=%d max_err=%.3e\n", nx, max_err);
      fail("rtile_fw_gather + FFTW3 round-trip mismatch!");
    }
    fftw_destroy_plan(p_fw);
    fftw_destroy_plan(p_bw);
    fftw_free(sbuf);
    fftw_free(ta);
    fftw_free(tb);
  }
  std::printf("PASS [3/3]: Ray-tiled 3-dir fw_gather + FFTW3 unit-stride C2C "
              "(nx={32,33,35} < 1e-13)\n");
}

void test_div_hpot_and_bw_pad() {
  const int num_pe = 3;
  const int nray_h[3] = {5, 0, 7};
  const int pitch_rt_h[3] = {8, 0, 8};
  const int pitch_h[3] = {6, 0, 8};
  const int ray_off[3] = {0, 5, 5};
  const int nx_loc = 2;
  const int sd3[3] = {0, 48, 48};
  const int sdispl[3] = {0, 12, 12};
  cdbl c_in[12], c_out[12], rr_rt[96], rr_bw[28];
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  for (int i = 0; i < 12; i++)
    c_in[i] = cdbl(0.1 * i + 1.0, 0.2 * i - 0.5);
  for (int i = 0; i < 96; i++)
    rr_rt[i] = cdbl(qnan, qnan);
  for (int ix0 = 0; ix0 < nx_loc; ix0++) {
    for (int idir0 = 0; idir0 < 3; idir0++) {
      cp2k_vdw_pack_rtile_plane(num_pe, ix0, idir0, nray_h, pitch_rt_h, ray_off,
                                sd3, reinterpret_cast<const double *>(c_in),
                                reinterpret_cast<double *>(rr_rt));
    }
  }
  for (int ip = 0; ip < num_pe; ip++) {
    if (nray_h[ip] == 0)
      continue;
    for (int slot = 0; slot < nx_loc * 3; slot++) {
      size_t base = static_cast<size_t>(sd3[ip]) +
                    static_cast<size_t>(slot) * static_cast<size_t>(pitch_rt_h[ip]);
      for (int r = 0; r < nray_h[ip]; r++) {
        cdbl v = rr_rt[base + r];
        cdbl ref = c_in[ray_off[ip] + r];
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag()) ||
            std::abs(v - ref) > 0.0)
          fail("pack_rtile_plane value mismatch");
      }
      for (int r = nray_h[ip]; r < pitch_rt_h[ip]; r++) {
        cdbl v = rr_rt[base + r];
        if (v.real() != 0.0 || v.imag() != 0.0)
          fail("pack_rtile_plane padding not zeroed");
      }
    }
  }
  for (int i = 0; i < 28; i++)
    rr_bw[i] = cdbl(0.3 * i + 0.1, -0.4 * i + 0.2);
  for (int ix0 = 0; ix0 < nx_loc; ix0++) {
    for (int i = 0; i < 12; i++)
      c_out[i] = cdbl(qnan, qnan);
    cp2k_vdw_unpack_plane(num_pe, ix0, nray_h, pitch_h, ray_off, sdispl,
                          reinterpret_cast<const double *>(rr_bw),
                          reinterpret_cast<double *>(c_out));
    for (int ip = 0; ip < num_pe; ip++) {
      for (int r = 0; r < nray_h[ip]; r++) {
        size_t base = static_cast<size_t>(sdispl[ip]) +
                      static_cast<size_t>(pitch_h[ip]) * ix0;
        cdbl v = c_out[ray_off[ip] + r];
        cdbl ref = rr_bw[base + r];
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag()) ||
            std::abs(v - ref) > 0.0)
          fail("unpack_plane mismatch");
      }
    }
  }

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
    const double inv_N = 1.0 / (static_cast<double>(nx) * ny * nz);
    const size_t tb_len = static_cast<size_t>(3) * r_tile * nx * 2U;
    const size_t dh_len = static_cast<size_t>(ir0 + rcur) * nx * 2U;
    double *tb = static_cast<double *>(std::malloc(tb_len * sizeof(double)));
    double *dh = static_cast<double *>(std::malloc(dh_len * sizeof(double)));
    for (size_t i = 0; i < tb_len; i++)
      tb[i] = std::sin(0.13 * static_cast<double>(i) + 0.4);
    for (size_t i = 0; i < dh_len; i++)
      dh[i] = qnan;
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
          double gs = (static_cast<double>(kx_eff) * b_vec[0 * 3 + idir] +
                       static_cast<double>(ky_eff) * b_vec[1 * 3 + idir] +
                       static_cast<double>(kz_eff) * b_vec[2 * 3 + idir]) *
                      inv_N;
          size_t tidx =
              ((static_cast<size_t>(idir) * r_tile + r) * nx + ix) * 2U;
          ref_re += tb[tidx + 1] * gs;
          ref_im -= tb[tidx + 0] * gs;
        }
        size_t didx = (static_cast<size_t>(iray0) * nx + ix) * 2U;
        if (!std::isfinite(dh[didx]) || !std::isfinite(dh[didx + 1]) ||
            !std::isfinite(ref_re) || !std::isfinite(ref_im))
          fail("div_hpot_accum_tile non-finite");
        accum_err = std::fmax(accum_err, std::fabs(dh[didx] - ref_re));
        accum_err = std::fmax(accum_err, std::fabs(dh[didx + 1] - ref_im));
      }
    }
    std::free(tb);
    std::free(dh);
  }
  {
    const int nx = 600, ny = 8, nz_h = 5, r_tile = 4, rcur = 3, ir0 = 1,
              ray_off_self = 2;
    const int nyq_x = -nx / 2, nyq_y = -ny / 2, nyq_z = -999;
    const double inv_N = 1.0 / (static_cast<double>(nx) * ny * 8);
    size_t tb_len = static_cast<size_t>(3) * r_tile * nx * 2U;
    size_t dh_len = static_cast<size_t>(ir0 + rcur) * nx * 2U;
    double *tb = static_cast<double *>(std::malloc(tb_len * sizeof(double)));
    double *dh = static_cast<double *>(std::malloc(dh_len * sizeof(double)));
    for (size_t i = 0; i < tb_len; i++)
      tb[i] = std::sin(0.07 * static_cast<double>(i) + 0.2);
    for (size_t i = 0; i < dh_len; i++)
      dh[i] = qnan;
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
          double gs = (static_cast<double>(kx_eff) * b_vec[0 * 3 + idir] +
                       static_cast<double>(ky_eff) * b_vec[1 * 3 + idir] +
                       static_cast<double>(kz_eff) * b_vec[2 * 3 + idir]) *
                      inv_N;
          size_t tidx =
              ((static_cast<size_t>(idir) * r_tile + r) * nx + ix) * 2U;
          ref_re += tb[tidx + 1] * gs;
          ref_im -= tb[tidx + 0] * gs;
        }
        size_t didx = (static_cast<size_t>(iray0) * nx + ix) * 2U;
        if (!std::isfinite(dh[didx]) || !std::isfinite(dh[didx + 1]) ||
            !std::isfinite(ref_re) || !std::isfinite(ref_im)) {
          std::fprintf(stderr, "FAIL: non-finite div_hpot nx=600 at r=%d ix=%d\n",
                       r, ix);
          std::exit(1);
        }
        accum_err = std::fmax(accum_err, std::fabs(dh[didx] - ref_re));
        accum_err = std::fmax(accum_err, std::fabs(dh[didx + 1] - ref_im));
      }
    }
    cp2k_hpc_vdw_div_hpot_accum_tile(0, ny, nz_h, r_tile, rcur, 0, 0, nyq_x,
                                     nyq_y, nyq_z, b_vec, inv_N, tb, dh);
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, 0, nz_h, r_tile, rcur, 0, 0, nyq_x,
                                     nyq_y, nyq_z, b_vec, inv_N, tb, dh);
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, ny, 0, r_tile, rcur, 0, 0, nyq_x,
                                     nyq_y, nyq_z, b_vec, inv_N, tb, dh);
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, ny, nz_h, r_tile, r_tile + 1, 0, 0,
                                     nyq_x, nyq_y, nyq_z, b_vec, inv_N, tb, dh);
    cp2k_hpc_vdw_div_hpot_accum_tile(nx, ny, nz_h, r_tile, rcur, 0, 0, nyq_x,
                                     nyq_y, nyq_z, nullptr, inv_N, nullptr,
                                     nullptr);
    std::free(tb);
    std::free(dh);
  }
  if (accum_err > 1e-14) {
    std::fprintf(stderr, "div_hpot_accum_tile err=%.3e\n", accum_err);
    fail("div_hpot_accum_tile mismatch");
  }

  const int nx = 14, nray_loc = 21, pitch_loc = 24;
  const int kc = 2;
  const size_t sbuf_len = static_cast<size_t>(kc) * nx * pitch_loc;
  cdbl *g0 = static_cast<cdbl *>(
      fftw_malloc(static_cast<size_t>(nray_loc) * nx * sizeof(cdbl)));
  cdbl *g1 = static_cast<cdbl *>(
      fftw_malloc(static_cast<size_t>(nray_loc) * nx * sizeof(cdbl)));
  cdbl *sbuf = static_cast<cdbl *>(fftw_malloc(sbuf_len * sizeof(cdbl)));
  cdbl *sc_a = static_cast<cdbl *>(fftw_malloc(16U * nx * sizeof(cdbl)));
  cdbl *sc_b = static_cast<cdbl *>(fftw_malloc(16U * nx * sizeof(cdbl)));
  cdbl *ref_out = static_cast<cdbl *>(fftw_malloc(nx * sizeof(cdbl)));
  for (int r = 0; r < nray_loc; r++) {
    for (int ix = 0; ix < nx; ix++) {
      size_t idx = static_cast<size_t>(r) * nx + ix;
      g0[idx] = cdbl(std::sin(0.21 * idx + 0.1), std::cos(0.17 * idx - 0.3));
      g1[idx] = cdbl(std::cos(0.13 * idx + 0.5), std::sin(0.29 * idx + 0.2));
    }
  }
  for (size_t i = 0; i < sbuf_len; i++)
    sbuf[i] = cdbl(qnan, qnan);

  int n_arr[1] = {nx};
  fftw_plan p_b16 = fftw_plan_many_dft(
      1, n_arr, 16, reinterpret_cast<fftw_complex *>(sc_b), nullptr, 1, nx,
      reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx, FFTW_BACKWARD,
      FFTW_ESTIMATE);
  fftw_plan p_rem = fftw_plan_many_dft(
      1, n_arr, nray_loc - 16, reinterpret_cast<fftw_complex *>(sc_b), nullptr,
      1, nx, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx,
      FFTW_BACKWARD, FFTW_ESTIMATE);
  fftw_plan p_1 = fftw_plan_dft_1d(nx, reinterpret_cast<fftw_complex *>(sc_b),
                                   reinterpret_cast<fftw_complex *>(ref_out),
                                   FFTW_BACKWARD, FFTW_ESTIMATE);

  const int r0s[2] = {0, 16};
  const int nbs[2] = {16, nray_loc - 16};
  fftw_plan pls[2] = {p_b16, p_rem};
  for (int ic = 0; ic < 2; ic++) {
    cp2k_vdw_x_fft_bw_chunk_contig(
        nx, nray_loc, pitch_loc, r0s[ic], nbs[ic], kc, 0, 1, pls[ic],
        reinterpret_cast<const double *>(g0), reinterpret_cast<double *>(sbuf),
        reinterpret_cast<double *>(sc_a), reinterpret_cast<double *>(sc_b));
    cp2k_vdw_x_fft_bw_chunk_contig(
        nx, nray_loc, pitch_loc, r0s[ic], nbs[ic], kc, 1, 1, pls[ic],
        reinterpret_cast<const double *>(g1), reinterpret_cast<double *>(sbuf),
        reinterpret_cast<double *>(sc_a), reinterpret_cast<double *>(sc_b));
  }

  double bw_err = 0.0;
  for (int k_ch = 0; k_ch < kc; k_ch++) {
    const cdbl *g_src = (k_ch == 0) ? g0 : g1;
    for (int r = 0; r < nray_loc; r++) {
      std::memcpy(sc_b, g_src + static_cast<size_t>(r) * nx,
                  static_cast<size_t>(nx) * sizeof(cdbl));
      fftw_execute(p_1);
      for (int ix = 0; ix < nx; ix++) {
        size_t base =
            (static_cast<size_t>(ix) * kc + k_ch) * pitch_loc + r;
        cdbl v = sbuf[base];
        cdbl ref = ref_out[ix];
        if (!std::isfinite(v.real()) || !std::isfinite(v.imag()) ||
            !std::isfinite(ref.real()) || !std::isfinite(ref.imag()))
          fail("bw_chunk_contig non-finite valid ray");
        bw_err = std::fmax(bw_err, std::abs(v - ref));
      }
    }
    for (int ix = 0; ix < nx; ix++) {
      size_t base = (static_cast<size_t>(ix) * kc + k_ch) * pitch_loc;
      for (int r = nray_loc; r < pitch_loc; r++) {
        cdbl v = sbuf[base + r];
        if (v.real() != 0.0 || v.imag() != 0.0)
          fail("bw_chunk_contig padding tail not zeroed");
      }
    }
  }
  if (!std::isfinite(bw_err) || bw_err > 1e-13) {
    std::fprintf(stderr, "bw_chunk_contig err=%.3e\n", bw_err);
    fail("bw_chunk_contig mismatch");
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
  std::printf("PASS [4/5]: div_hpot C++20 kernels (accum=%.3e) + bw_chunk_contig "
              "fused pad-zero (bw=%.3e)\n",
              accum_err, bw_err);
}

int8_t ref_bin8_fw(int32_t nqs, const double *x, double q0) {
  int32_t lo = 1, hi = nqs;
  while (hi - lo > 1) {
    int32_t mid = (lo + hi) / 2;
    if (x[mid - 1] < q0)
      lo = mid;
    else
      hi = mid;
  }
  if (q0 == x[nqs - 1] && lo == nqs - 1)
    return static_cast<int8_t>(-1);
  return static_cast<int8_t>(lo);
}

int8_t ref_bin8_bw(int32_t nqs, const double *x, double q0, double dr,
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
    return static_cast<int8_t>(-1);
  return static_cast<int8_t>(lo);
}

int cmp_double(const void *a, const void *b) {
  const double x = *static_cast<const double *>(a);
  const double y = *static_cast<const double *>(b);
  return (x > y) - (x < y);
}

void test_vdw_q0_bin_legality() {
  const double q_cut1 = 5.0, q_min1 = 1e-5, z_ab1 = -0.8491, epsr1 = 1e-12;
  double qm20[NQS], t_rho[64], t_gx[64], t_gy[64], t_gz[64];
  double t_q0[64], t_dr[64], t_dg[64], b_q0[64], b_dr[64], b_dg[64];
  double knots[64];
  int8_t t_fw[64], t_bw[64];
  for (int i = 0; i < 64; i++) {
    t_rho[i] = std::pow(10.0, -6.0 + 7.0 * static_cast<double>(i) / 63.0);
    t_gx[i] = (i & 1) ? 0.3 * t_rho[i] : 0.0;
    t_gy[i] = (i % 3 == 0) ? -0.2 * t_rho[i] : 0.0;
    t_gz[i] = 0.0;
  }
  t_rho[22] = std::numeric_limits<double>::quiet_NaN();
  t_rho[23] = 0.5 * epsr1;
  cp2k::vdw::vdw_q0(64, q_cut1, q_min1, z_ab1, epsr1, t_rho, t_gx, t_gy, t_gz,
                    t_q0, t_dr, t_dg);
  int nk = 0;
  for (int i = 0; i < 64; i++)
    if (std::isfinite(t_q0[i]) && t_q0[i] > q_min1 && t_q0[i] < q_cut1)
      knots[nk++] = t_q0[i];
  std::qsort(knots, static_cast<size_t>(nk), sizeof(double), cmp_double);
  if (nk < 2 * (NQS - 2))
    fail("cp2k::vdw::vdw_q0 produced too few interior q0 values for knot ties");
  qm20[0] = 0.0;
  qm20[NQS - 1] = q_cut1;
  for (int k = 1; k < NQS - 1; k++)
    qm20[k] = knots[2 * (k - 1) + (nk - 2 * (NQS - 2)) / 2];
  cp2k::vdw::vdw_q0_bin(64, NQS, 1, q_cut1, q_min1, z_ab1, epsr1, qm20, t_rho,
                        t_gx, t_gy, t_gz, b_q0, b_dr, b_dg, t_fw, t_bw);
  int n_ties = 0;
  for (int i = 0; i < 64; i++) {
    if (std::memcmp(&b_q0[i], &t_q0[i], sizeof(double)) != 0)
      fail("cp2k::vdw::vdw_q0_bin q0 differs from cp2k::vdw::vdw_q0");
    for (int k = 0; k < NQS; k++)
      n_ties += (b_q0[i] == qm20[k]);
    int8_t e_fw = ref_bin8_fw(NQS, qm20, b_q0[i]);
    int8_t e_bw = ref_bin8_bw(NQS, qm20, b_q0[i], b_dr[i], b_dg[i]);
    if (t_fw[i] != e_fw || t_bw[i] != e_bw) {
      std::fprintf(stderr, "bin8 lane %d q0=%.17g: got (%d,%d) ref (%d,%d)\n",
                   i, b_q0[i], static_cast<int>(t_fw[i]),
                   static_cast<int>(t_bw[i]), static_cast<int>(e_fw),
                   static_cast<int>(e_bw));
      fail("cp2k::vdw::vdw_q0_bin bin8 mismatch");
    }
  }
  if (n_ties < NQS - 2)
    fail("cp2k::vdw::vdw_q0_bin knot-tie lanes missing");

  const int32_t nqs_cases[] = {20, 12, 25};
  const int32_t sizes[] = {1, 7, 63, 64, 65, 131, 257};
  const double q_cut = 5.0, q_min = 1e-5, Z_ab = -0.8491, epsr = 1e-12;

  for (size_t iq = 0; iq < sizeof(nqs_cases) / sizeof(nqs_cases[0]); iq++) {
    const int32_t nqs = nqs_cases[iq];
    double qm[32];
    for (int k = 0; k < nqs; k++)
      qm[k] = q_cut * std::pow(static_cast<double>(k) / (nqs - 1), 1.4);
    qm[0] = 0.0;
    qm[nqs - 1] = q_cut;

    for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
      const int32_t n = sizes[is];
      double *rho = static_cast<double *>(std::calloc(n, sizeof(double)));
      double *gx = static_cast<double *>(std::calloc(n, sizeof(double)));
      double *gy = static_cast<double *>(std::calloc(n, sizeof(double)));
      double *gz = static_cast<double *>(std::calloc(n, sizeof(double)));
      double *q0 = static_cast<double *>(std::calloc(n, sizeof(double)));
      double *dr = static_cast<double *>(std::calloc(n, sizeof(double)));
      double *dg = static_cast<double *>(std::calloc(n, sizeof(double)));
      double *q0_eo = static_cast<double *>(std::calloc(n, sizeof(double)));
      int8_t *fw = static_cast<int8_t *>(std::calloc(n, sizeof(int8_t)));
      int8_t *bw = static_cast<int8_t *>(std::calloc(n, sizeof(int8_t)));
      int8_t *fw_eo = static_cast<int8_t *>(std::calloc(n, sizeof(int8_t)));

      for (int32_t i = 0; i < n; i++) {
        if (n >= 131 && i >= 64 && i < 128) {
          rho[i] = 1e-18;
        } else if (i % 19 == 0) {
          rho[i] = 1e-11;
          gx[i] = 1.0;
        } else if (i % 17 == 0) {
          rho[i] = 1e-8;
          gx[i] = 1e-5;
        } else if (i % 11 == 0) {
          rho[i] = 0.5 * epsr;
        } else {
          double u = std::fabs(rand_u());
          rho[i] = std::pow(10.0, -6.0 + 7.0 * u);
          gx[i] = rand_u() * rho[i] * 2.0;
          gy[i] = rand_u() * rho[i] * 2.0;
          gz[i] = rand_u() * rho[i] * 2.0;
        }
      }

      cp2k_hpc_vdw_q0_bin(n, nqs, 1, q_cut, q_min, Z_ab, epsr, qm, rho, gx, gy,
                          gz, q0, dr, dg, fw, bw);
      cp2k_hpc_vdw_q0_bin(n, nqs, 0, q_cut, q_min, Z_ab, epsr, qm, rho, gx, gy,
                          gz, q0_eo, nullptr, nullptr, fw_eo, nullptr);

      for (int32_t i = 0; i < n; i++) {
        double rq0, rdr, rdg;
        ref_vdw_q0_point(rho[i], gx[i], gy[i], gz[i], q_cut, q_min, Z_ab, epsr,
                         &rq0, &rdr, &rdg);
        if (!std::isfinite(q0[i]) || !std::isfinite(dr[i]) ||
            !std::isfinite(dg[i]) || !std::isfinite(q0_eo[i]))
          fail("cp2k_hpc_vdw_q0_bin produced non-finite value");
        if (q0_eo[i] != q0[i] || fw_eo[i] != fw[i])
          fail("cp2k_hpc_vdw_q0_bin compute_bw=0 diverged from compute_bw=1");
        double rel_q0 = std::fabs(q0[i] - rq0) / (std::fabs(rq0) + 1e-30);
        double rel_dr = std::fabs(dr[i] - rdr) / (std::fabs(rdr) + 1e-30);
        double rel_dg = std::fabs(dg[i] - rdg) / (std::fabs(rdg) + 1e-30);
        if (!std::isfinite(rel_q0) || !std::isfinite(rel_dr) ||
            !std::isfinite(rel_dg) || rel_q0 > 1e-13 || rel_dr > 1e-11 ||
            rel_dg > 1e-11) {
          std::fprintf(stderr,
                       "q0_bin nqs=%d n=%d i=%d rel=(%.3e, %.3e, %.3e)\n", nqs,
                       n, i, rel_q0, rel_dr, rel_dg);
          fail("cp2k_hpc_vdw_q0_bin value/derivative mismatch");
        }
        int8_t e_fw = ref_bin8_fw(nqs, qm, rq0);
        int8_t e_bw = ref_bin8_bw(nqs, qm, rq0, rdr, rdg);
        if (fw[i] != e_fw || bw[i] != e_bw) {
          std::fprintf(stderr,
                       "q0_bin nqs=%d n=%d i=%d: got (%d,%d) ref (%d,%d)\n",
                       nqs, n, i, static_cast<int>(fw[i]),
                       static_cast<int>(bw[i]), static_cast<int>(e_fw),
                       static_cast<int>(e_bw));
          fail("cp2k_hpc_vdw_q0_bin bin8 mismatch");
        }
      }

      std::free(rho);
      std::free(gx);
      std::free(gy);
      std::free(gz);
      std::free(q0);
      std::free(dr);
      std::free(dg);
      std::free(q0_eo);
      std::free(fw);
      std::free(bw);
      std::free(fw_eo);
    }
  }

  {
    double qm20[20], nan_rho[64], nan_g[64], nan_q0[64], nan_dr[64], nan_dg[64];
    int8_t nan_fw[64], nan_bw[64];
    for (int k = 0; k < 20; k++)
      qm20[k] = static_cast<double>(k) * (q_cut / 19.0);
    for (int k = 0; k < 64; k++) {
      nan_rho[k] = 0.0;
      nan_g[k] = 0.0;
    }
    nan_rho[0] = std::numeric_limits<double>::quiet_NaN();
    cp2k_hpc_vdw_q0(64, q_cut, q_min, Z_ab, epsr, nan_rho, nan_g, nan_g, nan_g,
                    nan_q0, nan_dr, nan_dg);
    if (!std::isnan(nan_q0[0]))
      fail("cp2k_hpc_vdw_q0 masked NaN+63 vacuum tile");
    cp2k_hpc_vdw_q0_bin(64, 20, 1, q_cut, q_min, Z_ab, epsr, qm20, nan_rho,
                        nan_g, nan_g, nan_g, nan_q0, nan_dr, nan_dg, nan_fw,
                        nan_bw);
    if (!std::isnan(nan_q0[0]))
      fail("cp2k_hpc_vdw_q0_bin masked NaN+63 vacuum tile");
  }

  double qm129[129], s_rho[4] = {0.1, 0.1, 0.1, 0.1}, s_z[4] = {0};
  double s_q0[4] = {-99.0, -99.0, -99.0, -99.0};
  int8_t s_fw[4] = {77, 77, 77, 77};
  for (int k = 0; k < 129; k++)
    qm129[k] = static_cast<double>(k) * 0.05;
  cp2k_hpc_vdw_q0_bin(4, 129, 0, q_cut, q_min, Z_ab, epsr, qm129, s_rho, s_z,
                      s_z, s_z, s_q0, nullptr, nullptr, s_fw, nullptr);
  if (s_q0[0] != -99.0 || s_fw[0] != 77)
    fail("cp2k_hpc_vdw_q0_bin did not guard nqs > 128");

  std::printf("PASS [5/5]: C++20 cp2k::vdw::vdw_q0_bin + cp2k_hpc_vdw_q0_bin "
              "(ties, q_end, NaN, edge-repair, tails, eo=0, nqs={20,12,25,129})\n");
}

void test_transpose_and_2ch() {
  cp2k_vdw_transpose_xyz_to_zyx(0, 5, 9, nullptr, nullptr);
  cp2k_vdw_transpose_xyz_sum2_to_zyx(7, 0, 9, nullptr, nullptr, nullptr);
  cp2k_vdw_transpose_xyz_add_to_zyx(7, 5, 0, nullptr, nullptr);
  cp2k_vdw_transpose_zyx_add_to_xyz(1, 0, 1, nullptr, nullptr);

  const int nxs[] = {1, 7, 13, 34};
  const int nys[] = {1, 5, 17};
  const int nzs[] = {1, 9, 25};
  for (int ix_c = 0; ix_c < 4; ix_c++) {
    for (int iy_c = 0; iy_c < 3; iy_c++) {
      for (int iz_c = 0; iz_c < 3; iz_c++) {
        const int nx = nxs[ix_c], ny = nys[iy_c], nz = nzs[iz_c];
        const size_t n = static_cast<size_t>(nx) * ny * nz;
        double *a_xyz = static_cast<double *>(std::malloc(n * sizeof(double)));
        double *b_xyz = static_cast<double *>(std::malloc(n * sizeof(double)));
        double *dst_zyx = static_cast<double *>(std::malloc(n * sizeof(double)));
        double *dst_xyz = static_cast<double *>(std::malloc(n * sizeof(double)));
        if (!a_xyz || !b_xyz || !dst_zyx || !dst_xyz)
          fail("oom in transpose test");

        for (size_t i = 0; i < n; i++) {
          a_xyz[i] = std::sin(0.13 * static_cast<double>(i) + 0.7);
          b_xyz[i] = std::cos(0.29 * static_cast<double>(i) - 0.4);
          dst_zyx[i] = -999.0;
          dst_xyz[i] = -888.0;
        }

        cp2k_vdw_transpose_xyz_to_zyx(nx, ny, nz, a_xyz, dst_zyx);
        for (int ix = 0; ix < nx; ix++)
          for (int iy = 0; iy < ny; iy++)
            for (int iz = 0; iz < nz; iz++) {
              size_t ixyz = (static_cast<size_t>(iz) * ny + iy) * nx + ix;
              size_t izyx = (static_cast<size_t>(ix) * ny + iy) * nz + iz;
              if (dst_zyx[izyx] != a_xyz[ixyz])
                fail("cp2k_vdw_transpose_xyz_to_zyx mismatch");
            }

        cp2k_vdw_transpose_xyz_add_to_zyx(nx, ny, nz, b_xyz, dst_zyx);
        for (int ix = 0; ix < nx; ix++)
          for (int iy = 0; iy < ny; iy++)
            for (int iz = 0; iz < nz; iz++) {
              size_t ixyz = (static_cast<size_t>(iz) * ny + iy) * nx + ix;
              size_t izyx = (static_cast<size_t>(ix) * ny + iy) * nz + iz;
              if (std::fabs(dst_zyx[izyx] - (a_xyz[ixyz] + b_xyz[ixyz])) > 1e-15)
                fail("cp2k_vdw_transpose_xyz_add_to_zyx mismatch");
            }

        cp2k_vdw_transpose_xyz_sum2_to_zyx(nx, ny, nz, a_xyz, b_xyz, dst_zyx);
        for (int ix = 0; ix < nx; ix++)
          for (int iy = 0; iy < ny; iy++)
            for (int iz = 0; iz < nz; iz++) {
              size_t ixyz = (static_cast<size_t>(iz) * ny + iy) * nx + ix;
              size_t izyx = (static_cast<size_t>(ix) * ny + iy) * nz + iz;
              if (std::fabs(dst_zyx[izyx] - (a_xyz[ixyz] + b_xyz[ixyz])) > 1e-15)
                fail("cp2k_vdw_transpose_xyz_sum2_to_zyx mismatch");
            }

        cp2k_vdw_transpose_xyz_to_zyx(nz, ny, nx, dst_zyx, dst_xyz);
        for (size_t i = 0; i < n; i++) {
          if (std::fabs(dst_xyz[i] - (a_xyz[i] + b_xyz[i])) > 1e-15)
            fail("inverse X/Z transpose mismatch");
        }

        cp2k_vdw_transpose_zyx_add_to_xyz(nx, ny, nz, dst_zyx, dst_xyz);
        for (size_t i = 0; i < n; i++) {
          if (std::fabs(dst_xyz[i] - 2.0 * (a_xyz[i] + b_xyz[i])) > 1e-14)
            fail("cp2k_vdw_transpose_zyx_add_to_xyz mismatch");
        }

        std::free(a_xyz);
        std::free(b_xyz);
        std::free(dst_zyx);
        std::free(dst_xyz);
      }
    }
  }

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
  cdbl *c_in0 = static_cast<cdbl *>(std::malloc(tot_rays * sizeof(cdbl)));
  cdbl *c_in1 = static_cast<cdbl *>(std::malloc(tot_rays * sizeof(cdbl)));
  cdbl *c_out0 = static_cast<cdbl *>(std::malloc(tot_rays * sizeof(cdbl)));
  cdbl *c_out1 = static_cast<cdbl *>(std::malloc(tot_rays * sizeof(cdbl)));
  cdbl *rr_h = static_cast<cdbl *>(
      std::malloc(static_cast<size_t>(2 * tot_s) * sizeof(cdbl)));
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  for (int i = 0; i < 2 * tot_s; i++)
    rr_h[i] = cdbl(qnan, qnan);

  for (int ix0 = 0; ix0 < nx_loc_p; ix0++) {
    for (int r = 0; r < tot_rays; r++) {
      c_in0[r] = cdbl(ix0 * 100 + r, r - ix0);
      c_in1[r] = cdbl(-(ix0 * 100 + r + 1), 2 * r + ix0);
    }
    cp2k_vdw_pack_plane_contig(num_pe_p, ix0, 2, 0, nray_h, pitch_h, ray_off,
                               sdispl, reinterpret_cast<const double *>(c_in0),
                               reinterpret_cast<double *>(rr_h));
    cp2k_vdw_pack_plane_contig(num_pe_p, ix0, 2, 1, nray_h, pitch_h, ray_off,
                               sdispl, reinterpret_cast<const double *>(c_in1),
                               reinterpret_cast<double *>(rr_h));
    for (int r = 0; r < tot_rays; r++) {
      c_out0[r] = cdbl(qnan, qnan);
      c_out1[r] = cdbl(qnan, qnan);
    }
    cp2k_vdw_unpack_plane_contig(num_pe_p, ix0, 2, 0, nray_h, pitch_h, ray_off,
                                 sdispl,
                                 reinterpret_cast<const double *>(rr_h),
                                 reinterpret_cast<double *>(c_out0));
    cp2k_vdw_unpack_plane_contig(num_pe_p, ix0, 2, 1, nray_h, pitch_h, ray_off,
                                 sdispl,
                                 reinterpret_cast<const double *>(rr_h),
                                 reinterpret_cast<double *>(c_out1));
    for (int r = 0; r < tot_rays; r++) {
      if (c_out0[r] != c_in0[r] || c_out1[r] != c_in1[r])
        fail("pack/unpack_plane_contig(kc=2) round-trip mismatch");
    }
    for (int ip = 0; ip < num_pe_p; ip++) {
      if (nray_h[ip] <= 0)
        continue;
      for (int k = 0; k < 2; k++) {
        size_t base = static_cast<size_t>(2) * sdispl[ip] +
                      (static_cast<size_t>(ix0) * 2 + k) * pitch_h[ip];
        for (int p = nray_h[ip]; p < pitch_h[ip]; p++) {
          if (rr_h[base + p].real() != 0.0 || rr_h[base + p].imag() != 0.0)
            fail("pack_plane_contig(kc=2) padding not zeroed");
        }
      }
    }
  }
  std::free(c_in0);
  std::free(c_in1);
  std::free(c_out0);
  std::free(c_out1);
  std::free(rr_h);

  const int nbs_t[] = {1, 3, 4, 16};
  const int xcs_t[] = {1, 5, 13, 34};
  for (int ib = 0; ib < 4; ib++) {
    const int nb = nbs_t[ib];
    const int nray_loc = nb + 3;
    const int pitch_loc = nray_loc + 2;
    const int r0 = 3;
    int nx_tot = 0;
    for (int ip = 0; ip < 4; ip++)
      nx_tot += xcs_t[ip];
    const size_t sbuf_n = static_cast<size_t>(2) * nx_tot * pitch_loc;
    cdbl *sbuf = static_cast<cdbl *>(fftw_malloc(sbuf_n * sizeof(cdbl)));
    cdbl *sbuf_out = static_cast<cdbl *>(fftw_malloc(sbuf_n * sizeof(cdbl)));
    cdbl *g0 = static_cast<cdbl *>(
        fftw_malloc(static_cast<size_t>(nray_loc) * nx_tot * sizeof(cdbl)));
    cdbl *g1 = static_cast<cdbl *>(
        fftw_malloc(static_cast<size_t>(nray_loc) * nx_tot * sizeof(cdbl)));
    cdbl *sc_a = static_cast<cdbl *>(
        fftw_malloc(static_cast<size_t>(nb) * nx_tot * sizeof(cdbl)));
    cdbl *sc_b = static_cast<cdbl *>(
        fftw_malloc(static_cast<size_t>(nb) * nx_tot * sizeof(cdbl)));
    for (size_t i = 0; i < sbuf_n; i++) {
      sbuf[i] = cdbl(std::sin(0.11 * static_cast<double>(i) + 0.2),
                     std::cos(0.19 * static_cast<double>(i) - 0.5));
      sbuf_out[i] = cdbl(qnan, qnan);
    }
    int n_arr[1] = {nx_tot};
    fftw_plan p_fw = fftw_plan_many_dft(
        1, n_arr, nb, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1,
        nx_tot, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx_tot,
        FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan p_bw = fftw_plan_many_dft(
        1, n_arr, nb, reinterpret_cast<fftw_complex *>(sc_b), nullptr, 1,
        nx_tot, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx_tot,
        FFTW_BACKWARD, FFTW_ESTIMATE);
    cp2k_vdw_x_fft_fw_chunk_contig(
        nx_tot, pitch_loc, r0, nb, 2, 0, p_fw,
        reinterpret_cast<const double *>(sbuf), reinterpret_cast<double *>(g0),
        reinterpret_cast<double *>(sc_a));
    cp2k_vdw_x_fft_fw_chunk_contig(
        nx_tot, pitch_loc, r0, nb, 2, 1, p_fw,
        reinterpret_cast<const double *>(sbuf), reinterpret_cast<double *>(g1),
        reinterpret_cast<double *>(sc_a));
    cp2k_vdw_x_fft_bw_chunk_contig(
        nx_tot, nray_loc, pitch_loc, r0, nb, 2, 0, 1, p_bw,
        reinterpret_cast<const double *>(g0),
        reinterpret_cast<double *>(sbuf_out),
        reinterpret_cast<double *>(sc_a), reinterpret_cast<double *>(sc_b));
    cp2k_vdw_x_fft_bw_chunk_contig(
        nx_tot, nray_loc, pitch_loc, r0, nb, 2, 1, 1, p_bw,
        reinterpret_cast<const double *>(g1),
        reinterpret_cast<double *>(sbuf_out),
        reinterpret_cast<double *>(sc_a), reinterpret_cast<double *>(sc_b));
    double max_err = 0.0;
    for (int ix = 0; ix < nx_tot; ix++) {
      for (int k = 0; k < 2; k++) {
        size_t base = (static_cast<size_t>(ix) * 2 + k) * pitch_loc;
        for (int r = r0; r < r0 + nb; r++) {
          size_t idx = base + r;
          if (!std::isfinite(sbuf_out[idx].real()) ||
              !std::isfinite(sbuf_out[idx].imag()))
            fail("x_fft_bw_chunk_contig(kc=2) produced non-finite output");
          cdbl rec = sbuf_out[idx] / static_cast<double>(nx_tot);
          max_err = std::fmax(max_err, std::abs(rec - sbuf[idx]));
        }
        for (int r = nray_loc; r < pitch_loc; r++) {
          size_t idx = base + r;
          if (sbuf_out[idx].real() != 0.0 || sbuf_out[idx].imag() != 0.0)
            fail("x_fft_bw_chunk_contig(kc=2) padding not zeroed");
        }
      }
    }
    if (!std::isfinite(max_err) || max_err > 1e-12) {
      std::fprintf(stderr, "x_fft_2ch round-trip nb=%d err=%.3e\n", nb, max_err);
      fail("x_fft_chunk_contig(kc=2) round-trip mismatch");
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
  std::printf("PASS [6/6]: C++20 8x8 transposes + pack/unpack_plane_contig(kc=2) + "
              "x_fft_{fw,bw}_chunk_contig(kc=2)\n");
}

void test_vdw_energy_half_workspace_bytes() {
  if (cp2k_hpc_vdw_energy_half_workspace_bytes(0, NQS, 1) != 0 ||
      cp2k_hpc_vdw_energy_half_workspace_bytes(33, NQS, 0) != 0 ||
      cp2k_hpc_vdw_energy_half_workspace_bytes(33, 1, 1) != 0 ||
      cp2k_hpc_vdw_energy_half_workspace_bytes(INT64_MAX, NQS, 64) != 0)
    fail("workspace_bytes must return 0 for invalid input / overflow");
  if (cp2k_hpc_vdw_energy_half_workspace_bytes(33, NQS, 3) !=
          3U * 2U * 17U * 4U * NQS * sizeof(double) ||
      cp2k_hpc_vdw_energy_half_workspace_bytes(2, NQS, 1) !=
          2U * 4U * NQS * sizeof(double))
    fail("workspace_bytes size formula mismatch");
}

void test_vdw_fma_plane() {
  const int64_t sizes[] = {0, 1, 7, 8, 63, 64, 65, 1000};
  for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
    const int64_t n = sizes[is];
    const size_t sz = static_cast<size_t>(n > 0 ? n : 1);
    double *h = static_cast<double *>(std::malloc(sz * sizeof(double)));
    double *d = static_cast<double *>(std::malloc(sz * sizeof(double)));
    double *f = static_cast<double *>(std::malloc(sz * sizeof(double)));
    double *o = static_cast<double *>(std::malloc(sz * sizeof(double)));
    for (int64_t i = 0; i < n; i++) {
      h[i] = rand_u();
      d[i] = rand_u();
      f[i] = rand_u();
      o[i] = std::numeric_limits<double>::quiet_NaN();
    }
    cp2k_vdw_fma_plane(n, h, d, f, o);
    for (int64_t i = 0; i < n; i++) {
#if defined(__FMA__)
      const double ref = std::fma(h[i], d[i], f[i]);
#else
      volatile double prod = h[i] * d[i];
      const double ref = f[i] + prod;
#endif
      if (o[i] != ref)
        fail("cp2k_vdw_fma_plane mismatch vs MULADD reference");
    }
    std::free(h);
    std::free(d);
    std::free(f);
    std::free(o);
  }
  std::printf("PASS [0]: energy_half workspace_bytes contract + "
              "cp2k_vdw_fma_plane (bitwise vs MULADD, 8 sizes)\n");
}

void ref_k2_spline_and_accum_scalar(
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
    const int lo0 =
        (bin - 1 < 0) ? 0 : ((bin - 1 > max_lo0) ? max_lo0 : bin - 1);
    const double qv = q0[i];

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

void test_vdw_k2_spline_and_accum() {
  const int nqs_cases[] = {20, 12, 25};
  const int sizes[] = {0, 1, 7, 63, 64, 65, 195};
  double max_rel_r = 0.0, max_rel_p = 0.0, max_rel_h = 0.0;
  const double qnan = std::numeric_limits<double>::quiet_NaN();

  for (size_t iq = 0; iq < sizeof(nqs_cases) / sizeof(nqs_cases[0]); iq++) {
    const int nqs = nqs_cases[iq];
    double qm[32], d2_0[32], d2_1[32];
    const double q_cut = 5.0;
    for (int k = 0; k < nqs; k++)
      qm[k] = q_cut * std::pow(static_cast<double>(k) / (nqs - 1), 1.35);
    qm[0] = 0.0;
    qm[nqs - 1] = q_cut;
    const int ch0_cases[3] = {0, nqs / 2 - 1, nqs - 2};

    for (int ic = 0; ic < 3; ic++) {
      const int ch0 = ch0_cases[ic];
      for (int k = 0; k < nqs; k++) {
        d2_0[k] = 0.05 * std::sin(0.7 * (k + 1) + 0.3 * ch0);
        d2_1[k] = -0.04 * std::cos(0.9 * (k + 1) - 0.2 * ch0);
      }

      for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
        const int n = sizes[is];
        const size_t sz = static_cast<size_t>(n > 0 ? n : 1);
        double *q0 = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *rho = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *dr = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *dg = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *u0 = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *u1 = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *r0 = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *r1 = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *r0_ref = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *r1_ref = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *pot = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *hpot = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *pot_ref = static_cast<double *>(std::calloc(sz, sizeof(double)));
        double *hpot_ref = static_cast<double *>(std::calloc(sz, sizeof(double)));
        int8_t *bin8 = static_cast<int8_t *>(std::calloc(sz, sizeof(int8_t)));

        for (int i = 0; i < n; i++) {
          rho[i] = 0.2 + 0.5 * std::fabs(rand_u());
          u0[i] = 0.5 + rand_u();
          u1[i] = -0.3 + rand_u();
          pot[i] = pot_ref[i] = 0.1 * rand_u();
          hpot[i] = hpot_ref[i] = 0.1 * rand_u();
          r0[i] = r1[i] = r0_ref[i] = r1_ref[i] = qnan;

          if (n >= 131 && i >= 64 && i < 128) {
            q0[i] = q_cut;
            dr[i] = 0.0;
            dg[i] = 0.0;
            bin8[i] = -1;
          } else if (n >= 195 && i >= 128 && i < 136) {
            q0[i] = q_cut;
            dr[i] = 0.0;
            dg[i] = 0.0;
            bin8[i] = -1;
          } else if (i % 13 == 0) {
            q0[i] = q_cut;
            dr[i] = 0.0;
            dg[i] = 0.0;
            bin8[i] = -1;
          } else if (i % 13 == 1) {
            q0[i] = q_cut;
            dr[i] = 0.0;
            dg[i] = 0.0;
            bin8[i] = static_cast<int8_t>(nqs - 1);
          } else if (i % 13 == 2) {
            q0[i] = q_cut;
            dr[i] = 0.25 * rand_u();
            dg[i] = 0.15 * rand_u();
            bin8[i] = static_cast<int8_t>(nqs - 1);
          } else if (i % 13 == 3) {
            const int lo = i % (nqs - 1);
            q0[i] = qm[lo];
            dr[i] = 0.2 * rand_u();
            dg[i] = 0.2 * rand_u();
            bin8[i] = static_cast<int8_t>(lo + 1);
          } else {
            const int lo = i % (nqs - 1);
            const double frac = 0.1 + 0.8 * (0.5 * (rand_u() + 1.0));
            q0[i] = qm[lo] + frac * (qm[lo + 1] - qm[lo]);
            dr[i] = 0.3 * rand_u();
            dg[i] = 0.3 * rand_u();
            bin8[i] = static_cast<int8_t>(lo + 1);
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
          if (!std::isfinite(r0[i]) || !std::isfinite(r1[i]) ||
              !std::isfinite(pot[i]) || !std::isfinite(hpot[i]))
            fail("k2 spline/accum produced non-finite output");
          const double e_r0 =
              std::fabs(r0[i] - r0_ref[i]) / (std::fabs(r0_ref[i]) + 1e-30);
          const double e_r1 =
              std::fabs(r1[i] - r1_ref[i]) / (std::fabs(r1_ref[i]) + 1e-30);
          const double e_p =
              std::fabs(pot[i] - pot_ref[i]) / (std::fabs(pot_ref[i]) + 1e-30);
          const double e_h =
              std::fabs(hpot[i] - hpot_ref[i]) / (std::fabs(hpot_ref[i]) + 1e-30);
          max_rel_r = std::fmax(max_rel_r, std::fmax(e_r0, e_r1));
          max_rel_p = std::fmax(max_rel_p, e_p);
          max_rel_h = std::fmax(max_rel_h, e_h);
          if (!std::isfinite(e_r0) || !std::isfinite(e_r1) ||
              !std::isfinite(e_p) || !std::isfinite(e_h) || e_r0 > 1e-13 ||
              e_r1 > 1e-13 || e_p > 1e-13 || e_h > 1e-13) {
            std::fprintf(stderr,
                         "k2 mismatch nqs=%d ch0=%d n=%d i=%d bin=%d rel=(%.3e,%.3e,%.3e,%.3e)\n",
                         nqs, ch0, n, i, static_cast<int>(bin8[i]),
                         std::fmax(e_r0, e_r1), e_r1, e_p, e_h);
            fail("vdw_spline_theta_plane_k2 / vdw_accum_pot_plane_k2 mismatch");
          }
        }

        std::free(q0);
        std::free(rho);
        std::free(dr);
        std::free(dg);
        std::free(u0);
        std::free(u1);
        std::free(r0);
        std::free(r1);
        std::free(r0_ref);
        std::free(r1_ref);
        std::free(pot);
        std::free(hpot);
        std::free(pot_ref);
        std::free(hpot_ref);
        std::free(bin8);
      }
    }
  }
  std::printf("PASS [6/6]: K2 spline_theta + accum_pot (nqs={20,12,25}, bin8<0, "
              "mixed x_end, last ch, tails: rel=(%.2e, %.2e, %.2e))\n",
              max_rel_r, max_rel_p, max_rel_h);
}

void test_vdw_auto2ch_and_cancellation() {
  const int persist_ws = cp2k_hpc_vdw_get_persist_ws();
  if (persist_ws == 0 && cp2k_vdw_effective_batch() != 1)
    fail("CP2K_VDW_PERSIST_WS=0 must force effective batch 1");
  if (persist_ws != 0 && cp2k_vdw_effective_batch() != 2)
    fail("cp2k_vdw_effective_batch() must auto-select 2 when PERSIST_WS!=0 "
         "(ignoring CP2K_VDW_BATCH)");

  // Test extreme-cancellation sequential association parity (1e16, -1e16, +1)
  // across K=2, repeated K=1 (b8), and scalar tail
  {
    const int nqs_c = 12;
    const int n_c = 73; // covers 64-wide SIMD + 9-element scalar tail
    double qm_c[nqs_c], d2_c[nqs_c][nqs_c];
    for (int k = 0; k < nqs_c; ++k)
      qm_c[k] = 0.5 * static_cast<double>(k);
    for (int ch = 0; ch < nqs_c; ++ch)
      for (int k = 0; k < nqs_c; ++k)
        d2_c[ch][k] = 0.0;
    std::vector<double> q0_c(n_c, 0.25), dr_c(n_c, 0.0), dg_c(n_c, 0.25);
    std::vector<int8_t> bin8_c(n_c, 1);
    std::vector<double> u0(n_c, -2.0e16), u1(n_c, 2.0);
    std::vector<double> p2(n_c, 1.0e16), h2(n_c, -1.0e16);
    std::vector<double> p1(n_c, 1.0e16), h1(n_c, -1.0e16);
    cp2k_vdw_accum_pot_plane_k2(n_c, nqs_c, 0, qm_c, d2_c[0], d2_c[1],
                                q0_c.data(), dr_c.data(), dg_c.data(),
                                bin8_c.data(), u0.data(), u1.data(), p2.data(),
                                h2.data());
    cp2k_vdw_accum_pot_plane_b8(n_c, nqs_c, 0, qm_c, d2_c[0], q0_c.data(),
                                dr_c.data(), dg_c.data(), bin8_c.data(),
                                u0.data(), p1.data(), h1.data());
    cp2k_vdw_accum_pot_plane_b8(n_c, nqs_c, 1, qm_c, d2_c[1], q0_c.data(),
                                dr_c.data(), dg_c.data(), bin8_c.data(),
                                u1.data(), p1.data(), h1.data());
    for (int i = 0; i < n_c; ++i) {
      if (!std::isfinite(p2[i]) || !std::isfinite(p1[i]) ||
          !std::isfinite(h2[i]) || !std::isfinite(h1[i]) || p2[i] != 1.0 ||
          p1[i] != 1.0 || h2[i] != 1.0 || h1[i] != 1.0)
        fail("extreme-cancellation K2/K1 sequential accumulation mismatch");
    }
  }

  // 1. Auto K=2 + 1ch tail spline + accum legality across nqs={12, 13, 20, 25} vs K=1
  const int nqs_cases[] = {12, 13, 20, 25};
  const int sizes[] = {0, 1, 7, 63, 64, 65, 195};
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  double max_rel_r = 0.0, max_rel_p = 0.0, max_rel_h = 0.0;

  for (int nqs : nqs_cases) {
    double qm[32], d2[32][32];
    const double q_cut = 5.0;
    for (int k = 0; k < nqs; ++k)
      qm[k] = q_cut * std::pow(static_cast<double>(k) / (nqs - 1), 1.35);
    qm[0] = 0.0;
    qm[nqs - 1] = q_cut;
    for (int ch = 0; ch < nqs; ++ch) {
      for (int k = 0; k < nqs; ++k)
        d2[ch][k] = 0.05 * std::sin(0.61 * (k + 1) + 0.27 * ch);
    }

    for (int n : sizes) {
      const size_t sz = static_cast<size_t>(n > 0 ? n : 1);
      std::vector<double> q0(sz), rho(sz), dr(sz), dg(sz), pot2(sz), hpot2(sz),
          pot1(sz), hpot1(sz), r2_0(sz), r2_1(sz), r1(sz);
      std::vector<double> u_all(static_cast<size_t>(nqs) * sz);
      std::vector<int8_t> bin8(sz);

      for (int i = 0; i < n; ++i) {
        rho[i] = 0.2 + 0.5 * std::fabs(rand_u());
        pot2[i] = pot1[i] = 0.1 * rand_u();
        hpot2[i] = hpot1[i] = 0.1 * rand_u();
        for (int ch = 0; ch < nqs; ++ch)
          u_all[static_cast<size_t>(ch) * sz + i] =
              0.3 * rand_u() + 0.05 * ch;
        if (n >= 131 && i >= 64 && i < 128) {
          q0[i] = q_cut;
          dr[i] = dg[i] = 0.0;
          bin8[i] = -1;
        } else if (i % 13 == 0) {
          q0[i] = q_cut;
          dr[i] = dg[i] = 0.0;
          bin8[i] = -1;
        } else if (i % 13 == 1) {
          q0[i] = q_cut;
          dr[i] = dg[i] = 0.0;
          bin8[i] = static_cast<int8_t>(nqs - 1);
        } else if (i % 13 == 2) {
          q0[i] = q_cut;
          dr[i] = 0.2 * rand_u();
          dg[i] = 0.15 * rand_u();
          bin8[i] = static_cast<int8_t>(nqs - 1);
        } else {
          const int lo = i % (nqs - 1);
          const double frac = 0.15 + 0.7 * (0.5 * (rand_u() + 1.0));
          q0[i] = qm[lo] + frac * (qm[lo + 1] - qm[lo]);
          dr[i] = 0.3 * rand_u();
          dg[i] = 0.3 * rand_u();
          bin8[i] = static_cast<int8_t>(lo + 1);
        }
      }

      // Paired K=2 + 1ch tail forward spline & backward accum sweep vs K=1
      int ch = 0;
      while (ch < nqs) {
        const int rem = nqs - ch;
        if (rem >= 2) {
          std::fill(r2_0.begin(), r2_0.end(), qnan);
          std::fill(r2_1.begin(), r2_1.end(), qnan);
          cp2k_vdw_spline_theta_plane_k2(n, nqs, ch, qm, d2[ch], d2[ch + 1],
                                         q0.data(), rho.data(), bin8.data(),
                                         r2_0.data(), r2_1.data());
          double *r2s[2] = {r2_0.data(), r2_1.data()};
          for (int k = 0; k < 2; ++k) {
            cp2k_vdw_spline_theta_plane_b8(n, nqs, ch + k, qm, d2[ch + k],
                                           q0.data(), rho.data(), bin8.data(),
                                           r1.data());
            for (int i = 0; i < n; ++i) {
              if (!std::isfinite(r2s[k][i]) || !std::isfinite(r1[i]))
                fail("K=2 spline produced non-finite output");
              const double er =
                  std::fabs(r2s[k][i] - r1[i]) / (std::fabs(r1[i]) + 1e-30);
              if (!std::isfinite(er) || er > 1e-13)
                fail("K=2 spline mismatch vs b8");
              max_rel_r = std::fmax(max_rel_r, er);
            }
          }
          cp2k_vdw_accum_pot_plane_k2(
              n, nqs, ch, qm, d2[ch], d2[ch + 1], q0.data(), dr.data(),
              dg.data(), bin8.data(),
              u_all.data() + static_cast<size_t>(ch + 0) * sz,
              u_all.data() + static_cast<size_t>(ch + 1) * sz, pot2.data(),
              hpot2.data());
          ch += 2;
        } else {
          std::fill(r2_0.begin(), r2_0.end(), qnan);
          cp2k_vdw_spline_theta_plane_b8(n, nqs, ch, qm, d2[ch], q0.data(),
                                         rho.data(), bin8.data(), r2_0.data());
          cp2k_vdw_accum_pot_plane_b8(
              n, nqs, ch, qm, d2[ch], q0.data(), dr.data(), dg.data(),
              bin8.data(), u_all.data() + static_cast<size_t>(ch) * sz,
              pot2.data(), hpot2.data());
          ch += 1;
        }
      }
      for (int c = 0; c < nqs; ++c) {
        cp2k_vdw_accum_pot_plane_b8(
            n, nqs, c, qm, d2[c], q0.data(), dr.data(), dg.data(), bin8.data(),
            u_all.data() + static_cast<size_t>(c) * sz, pot1.data(),
            hpot1.data());
      }
      for (int i = 0; i < n; ++i) {
        if (!std::isfinite(pot2[i]) || !std::isfinite(pot1[i]) ||
            !std::isfinite(hpot2[i]) || !std::isfinite(hpot1[i]))
          fail("K=2/1 accum produced non-finite output");
        const double ep =
            std::fabs(pot2[i] - pot1[i]) / (std::fabs(pot1[i]) + 1e-30);
        const double eh =
            std::fabs(hpot2[i] - hpot1[i]) / (std::fabs(hpot1[i]) + 1e-30);
        if (!std::isfinite(ep) || !std::isfinite(eh) || ep > 1e-13 ||
            eh > 1e-13)
          fail("K=2/1 accum sweep mismatch vs b8");
        max_rel_p = std::fmax(max_rel_p, ep);
        max_rel_h = std::fmax(max_rel_h, eh);
      }
    }
  }

  // 2. Contiguous [ix][k_ch][ray] pack/unpack + X-FFT round-trip for kc={2, 3}
  for (int kc : {2, 3}) {
    const int nray_h[4] = {11, 0, 17, 13};
    const int pitch_h[4] = {12, 0, 20, 16};
    const int ray_off[4] = {0, 11, 11, 28};
    const int nx_loc = 5;
    int sdispl[4] = {};
    int send_tot = 0;
    for (int ip = 0; ip < 4; ++ip) {
      sdispl[ip] = send_tot;
      send_tot += pitch_h[ip] * nx_loc;
    }
    const int tot_rays = 41;
    std::vector<cdbl> c_in(static_cast<size_t>(kc) * tot_rays), c_out(tot_rays);
    std::vector<cdbl> rr(static_cast<size_t>(kc) * send_tot, cdbl(qnan, qnan));
    for (int ix0 = 0; ix0 < nx_loc; ++ix0) {
      for (int k = 0; k < kc; ++k) {
        for (int r = 0; r < tot_rays; ++r) {
          c_in[static_cast<size_t>(k) * tot_rays + r] =
              cdbl(0.5 * ix0 + 0.1 * k + 0.01 * r, -0.3 * k + 0.02 * r);
        }
        cp2k_vdw_pack_plane_contig(
            4, ix0, kc, k, nray_h, pitch_h, ray_off, sdispl,
            reinterpret_cast<const double *>(c_in.data() +
                                             static_cast<size_t>(k) * tot_rays),
            reinterpret_cast<double *>(rr.data()));
      }
      for (int k = 0; k < kc; ++k) {
        cp2k_vdw_unpack_plane_contig(
            4, ix0, kc, k, nray_h, pitch_h, ray_off, sdispl,
            reinterpret_cast<const double *>(rr.data()),
            reinterpret_cast<double *>(c_out.data()));
        for (int r = 0; r < tot_rays; ++r) {
          if (c_out[r] != c_in[static_cast<size_t>(k) * tot_rays + r])
            fail("pack/unpack_plane_contig round-trip mismatch");
        }
      }
    }

    for (int nb : {1, 3, 4, 16}) {
      const int nray_loc = nb + 3;
      const int pitch_loc = ((nray_loc + 3) / 4) * 4;
      const int r0 = 3;
      const int nx_tot = 53;
      const size_t sb_n = static_cast<size_t>(kc) * nx_tot * pitch_loc;
      std::vector<cdbl> sbuf(sb_n), sbuf_out(sb_n, cdbl(qnan, qnan));
      cdbl *gs[4] = {nullptr, nullptr, nullptr, nullptr};
      for (int k = 0; k < kc; ++k) {
        gs[k] = static_cast<cdbl *>(
            fftw_malloc(static_cast<size_t>(nray_loc) * nx_tot * sizeof(cdbl)));
        if (!gs[k] ||
            (reinterpret_cast<uintptr_t>(gs[k]) % alignof(double)) != 0)
          fail("fftw_malloc failed or misaligned for gs[k]");
      }
      cdbl *sc_a = static_cast<cdbl *>(
          fftw_malloc(static_cast<size_t>(nb) * nx_tot * sizeof(cdbl)));
      cdbl *sc_b = static_cast<cdbl *>(
          fftw_malloc(static_cast<size_t>(nb) * nx_tot * sizeof(cdbl)));
      for (size_t i = 0; i < sb_n; ++i)
        sbuf[i] = cdbl(std::sin(0.07 * i), std::cos(0.13 * i));
      int n_arr[1] = {nx_tot};
      fftw_plan p_fw = fftw_plan_many_dft(
          1, n_arr, nb, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1,
          nx_tot, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx_tot,
          FFTW_FORWARD, FFTW_ESTIMATE);
      fftw_plan p_bw = fftw_plan_many_dft(
          1, n_arr, nb, reinterpret_cast<fftw_complex *>(sc_b), nullptr, 1,
          nx_tot, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx_tot,
          FFTW_BACKWARD, FFTW_ESTIMATE);
      for (int k = 0; k < kc; ++k) {
        cp2k_vdw_x_fft_fw_chunk_contig(
            nx_tot, pitch_loc, r0, nb, kc, k, p_fw,
            reinterpret_cast<const double *>(sbuf.data()),
            reinterpret_cast<double *>(gs[k]), reinterpret_cast<double *>(sc_a));
      }
      for (int k = 0; k < kc; ++k) {
        cp2k_vdw_x_fft_bw_chunk_contig(
            nx_tot, nray_loc, pitch_loc, r0, nb, kc, k, 1, p_bw,
            reinterpret_cast<const double *>(gs[k]),
            reinterpret_cast<double *>(sbuf_out.data()),
            reinterpret_cast<double *>(sc_a), reinterpret_cast<double *>(sc_b));
      }
      for (int ix = 0; ix < nx_tot; ++ix) {
        for (int k = 0; k < kc; ++k) {
          const size_t base =
              (static_cast<size_t>(ix) * kc + k) * pitch_loc;
          for (int r = r0; r < r0 + nb; ++r) {
            cdbl rec = sbuf_out[base + r] / static_cast<double>(nx_tot);
            if (!std::isfinite(rec.real()) || !std::isfinite(rec.imag()) ||
                !std::isfinite(sbuf[base + r].real()) ||
                !std::isfinite(sbuf[base + r].imag()) ||
                !(std::abs(rec - sbuf[base + r]) <= 1e-12))
              fail("x_fft_contig round-trip mismatch");
          }
          for (int r = nray_loc; r < pitch_loc; ++r) {
            if (sbuf_out[base + r] != cdbl(0.0, 0.0))
              fail("x_fft_bw_chunk_contig padding not zeroed");
          }
        }
      }
      fftw_destroy_plan(p_fw);
      fftw_destroy_plan(p_bw);
      fftw_free(sc_a);
      fftw_free(sc_b);
      for (int k = 0; k < kc; ++k)
        fftw_free(gs[k]);
    }
  }

  // 3. Shared-plane layout (zero_pad = 0) with neighbor canary rays & 64-bit pitch
  {
    const int nx = 37, nray_tot = 49, ray_off_self = 7, nray_loc = 19;
    const int64_t pitch = ((static_cast<int64_t>(nray_tot) + 3) / 4) * 4 + 4;
    const int kc = 2;
    const size_t plane_elems =
        static_cast<size_t>(kc) * static_cast<size_t>(nx) *
        static_cast<size_t>(pitch);
    cdbl *planes = static_cast<cdbl *>(fftw_malloc(plane_elems * sizeof(cdbl)));
    if (!planes)
      fail("fftw_malloc failed for shared-plane legality test");
    for (int ix = 0; ix < nx; ++ix) {
      for (int k = 0; k < kc; ++k) {
        const size_t base =
            (static_cast<size_t>(ix) * kc + k) * static_cast<size_t>(pitch);
        for (int64_t g = 0; g < pitch; ++g) {
          planes[base + g] = cdbl(1000.0 + 0.1 * static_cast<double>(g),
                                  -500.0 - 0.05 * static_cast<double>(ix));
        }
        for (int r = 0; r < nray_loc; ++r) {
          const int g = ray_off_self + r;
          planes[base + g] =
              cdbl(std::sin(0.09 * ix + 0.17 * g + k),
                   std::cos(0.11 * ix - 0.13 * g + 0.3 * k));
        }
      }
    }
    std::vector<cdbl> planes_orig(planes, planes + plane_elems);
    cdbl *g0 = static_cast<cdbl *>(
        fftw_malloc(static_cast<size_t>(nray_loc) * nx * sizeof(cdbl)));
    cdbl *g1 = static_cast<cdbl *>(
        fftw_malloc(static_cast<size_t>(nray_loc) * nx * sizeof(cdbl)));
    cdbl *sc_a = static_cast<cdbl *>(fftw_malloc(16U * nx * sizeof(cdbl)));
    cdbl *sc_b = static_cast<cdbl *>(fftw_malloc(16U * nx * sizeof(cdbl)));
    int n_arr[1] = {nx};
    fftw_plan p_fw16 = fftw_plan_many_dft(
        1, n_arr, 16, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx,
        reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx, FFTW_FORWARD,
        FFTW_ESTIMATE);
    fftw_plan p_fwrem = fftw_plan_many_dft(
        1, n_arr, nray_loc - 16, reinterpret_cast<fftw_complex *>(sc_a),
        nullptr, 1, nx, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx,
        FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan p_bw16 = fftw_plan_many_dft(
        1, n_arr, 16, reinterpret_cast<fftw_complex *>(sc_b), nullptr, 1, nx,
        reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx, FFTW_BACKWARD,
        FFTW_ESTIMATE);
    fftw_plan p_bwrem = fftw_plan_many_dft(
        1, n_arr, nray_loc - 16, reinterpret_cast<fftw_complex *>(sc_b),
        nullptr, 1, nx, reinterpret_cast<fftw_complex *>(sc_a), nullptr, 1, nx,
        FFTW_BACKWARD, FFTW_ESTIMATE);
    double *self_ptr = reinterpret_cast<double *>(planes + ray_off_self);
    for (int ich = 0; ich < 2; ++ich) {
      const int r0 = ich * 16;
      const int nb = std::min(16, nray_loc - r0);
      fftw_plan pfw = (nb == 16) ? p_fw16 : p_fwrem;
      cp2k_vdw_x_fft_fw_chunk_contig(nx, pitch, r0, nb, kc, 0, pfw, self_ptr,
                                     reinterpret_cast<double *>(g0),
                                     reinterpret_cast<double *>(sc_a));
      cp2k_vdw_x_fft_fw_chunk_contig(nx, pitch, r0, nb, kc, 1, pfw, self_ptr,
                                     reinterpret_cast<double *>(g1),
                                     reinterpret_cast<double *>(sc_a));
    }
    for (int ich = 0; ich < 2; ++ich) {
      const int r0 = ich * 16;
      const int nb = std::min(16, nray_loc - r0);
      fftw_plan pbw = (nb == 16) ? p_bw16 : p_bwrem;
      cp2k_vdw_x_fft_bw_chunk_contig(
          nx, nray_loc, pitch, r0, nb, kc, 0, 0, pbw,
          reinterpret_cast<const double *>(g0), self_ptr,
          reinterpret_cast<double *>(sc_a), reinterpret_cast<double *>(sc_b));
      cp2k_vdw_x_fft_bw_chunk_contig(
          nx, nray_loc, pitch, r0, nb, kc, 1, 0, pbw,
          reinterpret_cast<const double *>(g1), self_ptr,
          reinterpret_cast<double *>(sc_a), reinterpret_cast<double *>(sc_b));
    }
    for (int ix = 0; ix < nx; ++ix) {
      for (int k = 0; k < kc; ++k) {
        const size_t base =
            (static_cast<size_t>(ix) * kc + k) * static_cast<size_t>(pitch);
        for (int64_t g = 0; g < pitch; ++g) {
          if (g >= ray_off_self && g < ray_off_self + nray_loc) {
            cdbl rec = planes[base + g] / static_cast<double>(nx);
            if (!std::isfinite(rec.real()) || !std::isfinite(rec.imag()) ||
                std::abs(rec - planes_orig[base + g]) > 1e-12)
              fail("shared-plane x_fft_contig round-trip mismatch");
          } else if (planes[base + g] != planes_orig[base + g]) {
            fail("shared-plane zero_pad=0 overwrote neighbor/padding rays!");
          }
        }
      }
    }
    fftw_destroy_plan(p_fw16);
    fftw_destroy_plan(p_fwrem);
    fftw_destroy_plan(p_bw16);
    fftw_destroy_plan(p_bwrem);
    fftw_free(planes);
    fftw_free(g0);
    fftw_free(g1);
    fftw_free(sc_a);
    fftw_free(sc_b);
  }

  std::printf("PASS [7/8]: Auto 2ch+1ch sweep (nqs={12,13,20,25}) + [ix][kc][ray] "
              "contig X-FFT & cancellation (rel=(%.2e, %.2e, %.2e))\n",
              max_rel_r, max_rel_p, max_rel_h);
}

void test_vdw_matvec() {
  // Non-symmetric matrix and distinct real/imaginary parts catch layout swaps.
  const double kernel[] = {1, 2, -3, 4, 0, 5, 6, 7, 8};
  const double t[4][3] = {{1, 2, 3}, {-1, 2, 4}, {0, 1, -2}, {7, 0, 1}};
  double pair[4][3]{}, single[2][3]{};
  cp2k_vdw_matvec_b2(3, kernel, t[0], t[1], t[2], t[3], pair[0], pair[1],
                     pair[2], pair[3]);
  for (int r : {0, 2}) {
    cp2k_vdw_matvec_b1(3, kernel, t[r], t[r + 1], single[0], single[1]);
    for (int c : {0, 1}) {
      const auto &[a, b, d] = t[r + c];
      const double expected[] = {a + 4 * b + 6 * d, 2 * a + 7 * d,
                                 -3 * a + 5 * b + 8 * d};
      for (int i = 0; i < 3; ++i)
        if (single[c][i] != expected[i] || pair[r + c][i] != expected[i])
          fail("vdW single/paired matrix-vector product mismatch");
    }
  }
}

void test_vdw_transpose3_and_plane_ops() {
  const int nx = 17, ny = 19, nz = 23;
  const size_t n = static_cast<size_t>(nx) * ny * nz;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> s0(n), s1(n), s2(n), d0(n, qnan), d1(n, qnan),
      d2(n, qnan), ref(n);
  for (size_t i = 0; i < n; ++i) {
    s0[i] = 0.1 + 0.01 * (i % 97);
    s1[i] = -0.2 + 0.02 * (i % 83);
    s2[i] = 0.3 - 0.015 * (i % 71);
  }
  cp2k_vdw_transpose_xyz3_to_zyx3(nx, ny, nz, s0.data(), s1.data(), s2.data(),
                                   d0.data(), d1.data(), d2.data());
  cp2k_vdw_transpose_xyz_to_zyx(nx, ny, nz, s0.data(), ref.data());
  if (d0 != ref)
    fail("transpose_xyz3_to_zyx3 d0 mismatch");
  cp2k_vdw_transpose_xyz_to_zyx(nx, ny, nz, s1.data(), ref.data());
  if (d1 != ref)
    fail("transpose_xyz3_to_zyx3 d1 mismatch");
  cp2k_vdw_transpose_xyz_to_zyx(nx, ny, nz, s2.data(), ref.data());
  if (d2 != ref)
    fail("transpose_xyz3_to_zyx3 d2 mismatch");

  std::vector<double> o0 = s0, o1 = s1, r0 = s0, r1 = s1;
  cp2k_vdw_transpose_zyx2_add_to_xyz(nx, ny, nz, d0.data(), d1.data(),
                                     o0.data(), o1.data());
  cp2k_vdw_transpose_zyx_add_to_xyz(nx, ny, nz, d0.data(), r0.data());
  cp2k_vdw_transpose_zyx_add_to_xyz(nx, ny, nz, d1.data(), r1.data());
  if (o0 != r0 || o1 != r1)
    fail("transpose_zyx2_add_to_xyz mismatch");

  std::vector<double> mp(n), ai(n);
  for (size_t i = 0; i < n; ++i)
    ai[i] = s0[i];
  cp2k_vdw_mul_plane(static_cast<int>(n), s0.data(), s1.data(), mp.data());
  cp2k_vdw_add_inplace_plane(static_cast<int>(n), ai.data(), s2.data());
  for (size_t i = 0; i < n; ++i) {
    if (mp[i] != s0[i] * s1[i] || ai[i] != s0[i] + s2[i])
      fail("mul_plane / add_inplace_plane mismatch");
  }
  std::printf("PASS [8/8]: Fused transpose_xyz3/zyx2 + mul_plane + "
              "add_inplace_plane parity\n");
}

// Use known offsets rather than relying on the allocator to return different
// addresses modulo 64. Forward is planned in-place on A, backward from B to A.
void run_x_fft_align_case(bool contig, bool zero_pad, int g_shift, int a_shift,
                          int b_shift) {
  constexpr int nx = 17, first = 4, nrays = first + 17, pitch = 24;
  constexpr int guard = 16; // doubles, including space for each shift (0..7)
  constexpr double sentinel = -710.0;
  const int channels = contig ? 2 : 1;
  const auto index = [channels](int x, int k, int ray) {
    return ((x * channels + k) * pitch + ray) * 2;
  };
  std::vector<double> input(2 * channels * nx * pitch, sentinel);
  for (int x = 0; x < nx; ++x)
    for (int k = 0; k < channels; ++k)
      for (int r = first; r < nrays; ++r) {
        const int i = index(x, k, r);
        input[i] = std::sin(0.13 * x + 0.21 * r + 0.5 * k);
        input[i + 1] = std::cos(0.19 * x - 0.17 * r + 0.3 * k);
      }
  const auto original = input;
  std::vector<double> output(input.size(), sentinel);
  alignas(128) std::array<double, 2 * nx * nrays + 2 * guard> spectrum;
  alignas(128) std::array<double, 2 * nx * 16 + 2 * guard> work_a, work_b;
  double *g = spectrum.data() + guard + g_shift;
  double *a = work_a.data() + guard + a_shift;
  double *b = work_b.data() + guard + b_shift;
  auto check_guard = [](const auto &buf, const double *start, int count) {
    auto untouched = [](double v) { return v == sentinel; };
    if (!std::all_of(buf.data(), start, untouched) ||
        !std::all_of(start + count, buf.data() + buf.size(), untouched))
      fail("X-FFT wrote outside the active range");
  };
  for (int r0 = first; r0 < nrays; r0 += 16) {
    const int nb = std::min(16, nrays - r0);
    const int count = 2 * nx * nb;
    auto make_plan = [&](double *src, int sign) {
      return fftw_plan_many_dft(
          1, &nx, nb, reinterpret_cast<fftw_complex *>(src), nullptr, 1, nx,
          reinterpret_cast<fftw_complex *>(a), nullptr, 1, nx, sign,
          FFTW_ESTIMATE | (sign == FFTW_BACKWARD ? FFTW_PRESERVE_INPUT : 0));
    };
    fftw_plan fw = make_plan(a, FFTW_FORWARD);
    fftw_plan bw = make_plan(b, FFTW_BACKWARD);
    if (!fw || !bw)
      fail("X-FFT alignment test: plan creation failed");
    double *chunk = g + 2 * nx * r0;
    auto check_staging = [&](const auto &work, double *scratch) {
      check_guard(work, scratch, count);
      const bool direct = fftw_alignment_of(chunk) == fftw_alignment_of(scratch);
      const bool untouched = std::all_of(scratch, scratch + count,
                                         [](double v) { return v == sentinel; });
      if (direct != untouched)
        fail("X-FFT staging disagrees with FFTW alignment class");
    };
    for (int k = 0; k < channels; ++k) {
      spectrum.fill(sentinel);
      work_a.fill(sentinel);
      work_b.fill(sentinel);
      if (contig)
        cp2k_vdw_x_fft_fw_chunk_contig(nx, pitch, r0, nb, channels, k, fw,
                                       input.data(), g, a);
      else
        cp2k_vdw_x_fft_fw_chunk(nx, pitch, r0, nb, fw, input.data(), g, a);
      if (input != original)
        fail("X-FFT forward modified its input");
      check_guard(spectrum, chunk, count);
      check_staging(work_a, a);
      for (int r = r0; r < r0 + nb; ++r) {
        for (int freq = 0; freq < nx; ++freq) {
          cdbl ref{};
          for (int x = 0; x < nx; ++x) {
            const int i = index(x, k, r);
            ref += cdbl(input[i], input[i + 1]) *
                   std::polar(1.0, -2 * VDW_PI * x * freq / nx);
          }
          const int j = 2 * (r * nx + freq);
          if (!(std::abs(cdbl(g[j], g[j + 1]) - ref) < 1e-12))
            fail("X-FFT forward differs from direct DFT");
        }
      }
      const auto saved = spectrum;
      work_a.fill(sentinel);
      if (contig)
        cp2k_vdw_x_fft_bw_chunk_contig(nx, nrays, pitch, r0, nb, channels, k,
                                       zero_pad, bw, g, output.data(), a, b);
      else
        cp2k_vdw_x_fft_bw_chunk(nx, pitch, r0, nb, bw, g, output.data(), a, b);
      if (spectrum != saved)
        fail("X-FFT backward modified its input");
      check_guard(work_a, a, count);
      check_staging(work_b, b);
    }
    fftw_destroy_plan(fw);
    fftw_destroy_plan(bw);
  }
  for (int x = 0; x < nx; ++x)
    for (int k = 0; k < channels; ++k)
      for (int r = 0; r < pitch; ++r) {
        const int i = index(x, k, r);
        if (first <= r && r < nrays) {
          const cdbl actual(output[i], output[i + 1]);
          const cdbl ref(input[i], input[i + 1]);
          if (!(std::abs(actual / static_cast<double>(nx) - ref) < 1e-12))
            fail("X-FFT round-trip mismatch");
        } else {
          const double expected = zero_pad && r >= nrays ? 0.0 : sentinel;
          if (output[i] != expected || output[i + 1] != expected)
            fail("X-FFT overwrote neighboring rays or left incorrect padding");
        }
      }
}

void test_vdw_x_fft_alignment() {
  // Sweep double offsets through a cache line. Shift A and B independently
  // so a backward check against the forward workspace cannot pass by accident.
  for (int d = 0; d < 8; ++d) {
    for (auto [g, a, b] : {std::array{d, 0, 0}, std::array{0, d, 0},
                           std::array{0, 0, d}}) {
      run_x_fft_align_case(false, false, g, a, b);
      run_x_fft_align_case(true, false, g, a, b);
      run_x_fft_align_case(true, true, g, a, b);
    }
  }
  std::printf("PASS [9/9]: X-FFT alignment, scratch, DFT and padding\n");
}

} // namespace

int main() {
  test_vdw_energy_half_workspace_bytes();
  test_vdw_fma_plane();
  test_vdw_energy_half_legality<20>();
  test_vdw_q0_legality();
  test_rtile_fw_gather_div3();
  test_div_hpot_and_bw_pad();
  test_vdw_q0_bin_legality();
  test_transpose_and_2ch();
  test_vdw_matvec();
  test_vdw_k2_spline_and_accum();
  test_vdw_auto2ch_and_cancellation();
  test_vdw_transpose3_and_plane_ops();
  test_vdw_x_fft_alignment();
  // Keep the original deterministic samples for the independent spline tests.
  test_vdw_energy_half_legality<13>();
  test_vdw_energy_half_legality<25>();
  test_vdw_energy_half_legality<129>();
  std::printf("ALL VDW LEGALITY & ACCURACY TESTS PASSED.\n");
  return 0;
}
