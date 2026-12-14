/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Ray-Tiled Batched C ABI Bridge for vdW_energy_half      */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_vdw.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define PILOT_NQS 20
#define PILOT_BATCH 16

int32_t cp2k_mlir_vdw_is_enabled(void) {
  const char *env = getenv("CP2K_MLIR_VDW");
  if (env != NULL && (strcmp(env, "0") == 0 || strcmp(env, "false") == 0 ||
                      strcmp(env, "FALSE") == 0 || strcmp(env, "off") == 0)) {
    return 0;
  }
  return 1;
}

static inline int compute_spline_weights(double g, double dk, double inv_dk,
                                         double dk2_6, double nr_points_dk,
                                         int64_t nr_points, int64_t *k_i_out,
                                         double *A_out, double *B_out,
                                         double *C_out, double *D_out) {
  if (!(g < nr_points_dk)) {
    return 2;
  }
  int64_t k_i = (int64_t)(g * inv_dk);
  if (k_i < 0)
    k_i = 0;
  if (k_i > nr_points - 1)
    k_i = nr_points - 1;
  if (__builtin_expect(g < dk * (double)k_i && k_i > 0, 0))
    k_i--;
  else if (__builtin_expect(g >= dk * (double)(k_i + 1) && k_i < nr_points - 1,
                            0))
    k_i++;
  *k_i_out = k_i;

  const double rem_lo = g - dk * (double)k_i;
  const double rem_hi = dk * (double)(k_i + 1) - g;
  const double tol = 1e-12 * dk;
  if (__builtin_expect(fabs(rem_lo) <= tol || fabs(rem_hi) <= tol, 0)) {
    if (fmod(g, dk) == 0.0) {
      *A_out = 1.0;
      *B_out = 0.0;
      *C_out = 0.0;
      *D_out = 0.0;
      return 0;
    }
  }
  const double A = rem_hi * inv_dk;
  const double B = rem_lo * inv_dk;
  *A_out = A;
  *B_out = B;
  *C_out = ((A * A) * A - A) * dk2_6;
  *D_out = ((B * B) * B - B) * dk2_6;
  return 0;
}

int32_t cp2k_mlir_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2, double *thetas_h_ri,
    double *e_acc_out) {
  if (nqs != PILOT_NQS || nr_points < 1 || nx <= 0 || ny <= 0 || nz <= 0 ||
      nz_h <= 0 || nray_alloc < nray_loc) {
    return 1;
  }
  if (nray_loc <= 0) {
    *e_acc_out = 0.0;
    return 0;
  }

  const int even_nx = ((nx & 1) == 0);
  const int even_nz = ((nz & 1) == 0);
  const int64_t l_half = (nx - 1) / 2;
  const int64_t ny_half = (ny - 1) / 2;
  const int64_t nz_half = nz / 2;
  const int64_t nx_half = nx / 2;
  const double b2_0 = b2[0];
  const double b2_1 = b2[1];
  const double b2_2 = b2[2];
  const double inv_dk = 1.0 / dk;
  const double dk2_6 = (dk * dk) / 6.0;
  const double nr_points_dk = (double)nr_points * dk;
  const size_t ch_stride = (size_t)nray_alloc * (size_t)nx * 2U;
  const size_t k_plane = (size_t)PILOT_NQS * (size_t)PILOT_NQS;

  double e_acc = 0.0;
  int32_t err_flag = 0;

#if defined(_OPENMP)
#pragma omp parallel default(none)                                             \
    shared(nx, ny, nz, nz_h, nray_loc, ray_off_loc, nr_points, dk, inv_dk,     \
           dk2_6, nr_points_dk, b2_0, b2_1, b2_2, inv_N, energy_only, kernel,  \
           d2phi_dk2, thetas_h_ri, even_nx, even_nz, l_half, ny_half, nz_half, \
           nx_half, ch_stride, k_plane)                                        \
    reduction(+ : e_acc) reduction(| : err_flag)
#endif
  {
    /*
     * Per-thread L2-resident SoA pair buffers allocated ONCE per thread outside
     * the iray loop (zero heap allocations in the hot loop). Whole-ray
     * contiguous channel pack/unpack replaces 40 concurrent strided DRAM
     * streams with 1 long unit-stride stream per channel, while batched MLIR
     * AOT kernels (PILOT_BATCH=16) eliminate per-mode call/vzeroupper overhead.
     */
    const size_t pair_elems =
        (l_half > 0) ? ((size_t)l_half * 4U * PILOT_NQS) : 80U;
    const size_t pair_bytes = ((pair_elems * sizeof(double) + 63U) / 64U) * 64U;
    double *pair_in = (double *)aligned_alloc(64, pair_bytes);
    double *pair_out =
        (!energy_only) ? (double *)aligned_alloc(64, pair_bytes) : NULL;

    int64_t k_idx[PILOT_BATCH] __attribute__((aligned(64)));
    double Av[PILOT_BATCH] __attribute__((aligned(64)));
    double Bv[PILOT_BATCH] __attribute__((aligned(64)));
    double Cv[PILOT_BATCH] __attribute__((aligned(64)));
    double Dv[PILOT_BATCH] __attribute__((aligned(64)));
    double t0_in[2 * PILOT_NQS] __attribute__((aligned(64)));
    double t0_out[2 * PILOT_NQS] __attribute__((aligned(64)));
    double tnyq_in[2 * PILOT_NQS] __attribute__((aligned(64)));
    double tnyq_out[2 * PILOT_NQS] __attribute__((aligned(64)));

    if (pair_in == NULL || (!energy_only && pair_out == NULL)) {
      err_flag |= 3;
    } else {
      int32_t local_err = 0;
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int64_t iray = 0; iray < nray_loc; iray++) {
        if (local_err != 0)
          continue;

        const int64_t g_ray = ray_off_loc + iray;
        const int64_t iz_h0 = g_ray % nz_h;
        const int64_t iy0 = g_ray / nz_h;
        int64_t ky = iy0;
        if (ky > ny_half)
          ky -= ny;
        const double g2_yz =
            (double)ky * (double)ky * b2_1 + (double)iz_h0 * (double)iz_h0 * b2_2;
        const double w =
            (iz_h0 == 0 || (even_nz && iz_h0 == nz_half)) ? 1.0 : 2.0;

        /* 1. Contiguous per-channel pack into L2-hot pair_in[l][4][20] */
        const size_t ray_off = (size_t)iray * (size_t)nx * 2U;
        for (int iq = 0; iq < PILOT_NQS; iq++) {
          const double *restrict src =
              thetas_h_ri + (size_t)iq * ch_stride + ray_off;
          t0_in[iq] = src[0];
          t0_in[PILOT_NQS + iq] = src[1];
          for (int64_t l = 1; l <= l_half; l++) {
            double *restrict dst = pair_in + (size_t)(l - 1) * (4U * PILOT_NQS);
            const size_t p1 = (size_t)l * 2U;
            const size_t p2 = (size_t)(nx - l) * 2U;
            dst[iq] = src[p1];
            dst[PILOT_NQS + iq] = src[p1 + 1U];
            dst[2 * PILOT_NQS + iq] = src[p2];
            dst[3 * PILOT_NQS + iq] = src[p2 + 1U];
          }
          if (even_nx) {
            const size_t pn = (size_t)nx_half * 2U;
            tnyq_in[iq] = src[pn];
            tnyq_in[PILOT_NQS + iq] = src[pn + 1U];
          }
        }

        double e_ray = 0.0;
        int64_t k_i = 0;
        double A = 0.0, B = 0.0, C = 0.0, D = 0.0;

        /* 2. Mode l = 0 (kx = 0) */
        local_err = compute_spline_weights(sqrt(g2_yz), dk, inv_dk, dk2_6,
                                           nr_points_dk, nr_points, &k_i, &A,
                                           &B, &C, &D);
        if (local_err != 0)
          continue;
        {
          const double *K0 = kernel + (size_t)k_i * k_plane;
          const double *D0 = d2phi_dk2 + (size_t)k_i * k_plane;
          if (!energy_only) {
            e_ray += vdw_kernel_b1_full(K0, K0 + k_plane, D0, D0 + k_plane,
                                        t0_in, t0_out, A, B, C, D, inv_N);
          } else {
            e_ray += vdw_kernel_b1_eo(K0, K0 + k_plane, D0, D0 + k_plane, t0_in,
                                      A, B, C, D);
          }
        }

        /* 3. Paired modes l = 1..l_half via batched MLIR AOT fused kernels */
        for (int64_t l0 = 1; l0 <= l_half; l0 += PILOT_BATCH) {
          const int64_t nb = (l_half - l0 + 1 < PILOT_BATCH)
                                 ? (l_half - l0 + 1)
                                 : PILOT_BATCH;
          for (int64_t m = 0; m < nb; m++) {
            const double ld = (double)(l0 + m);
            const double g = sqrt(ld * ld * b2_0 + g2_yz);
            local_err = compute_spline_weights(g, dk, inv_dk, dk2_6,
                                               nr_points_dk, nr_points,
                                               &k_idx[m], &Av[m], &Bv[m],
                                               &Cv[m], &Dv[m]);
            if (local_err != 0)
              break;
          }
          if (local_err != 0)
            break;

          const size_t batch_off = (size_t)(l0 - 1) * (4U * PILOT_NQS);
          if (!energy_only) {
            e_ray += vdw_batch_b2_full(kernel, d2phi_dk2, k_idx, Av, Bv, Cv, Dv,
                                       pair_in + batch_off,
                                       pair_out + batch_off, nb, inv_N);
          } else {
            e_ray += vdw_batch_b2_eo(kernel, d2phi_dk2, k_idx, Av, Bv, Cv, Dv,
                                     pair_in + batch_off, nb);
          }
        }
        if (local_err != 0)
          continue;

        /* 4. Even-nx Nyquist mode l = nx/2 */
        if (even_nx) {
          const double ld = (double)nx_half;
          local_err = compute_spline_weights(
              sqrt(ld * ld * b2_0 + g2_yz), dk, inv_dk, dk2_6, nr_points_dk,
              nr_points, &k_i, &A, &B, &C, &D);
          if (local_err != 0)
            continue;
          const double *K0 = kernel + (size_t)k_i * k_plane;
          const double *D0 = d2phi_dk2 + (size_t)k_i * k_plane;
          if (!energy_only) {
            e_ray += vdw_kernel_b1_full(K0, K0 + k_plane, D0, D0 + k_plane,
                                        tnyq_in, tnyq_out, A, B, C, D, inv_N);
          } else {
            e_ray += vdw_kernel_b1_eo(K0, K0 + k_plane, D0, D0 + k_plane,
                                      tnyq_in, A, B, C, D);
          }
        }

        e_acc += w * e_ray;

        /* 5. Contiguous per-channel unpack */
        if (!energy_only) {
          for (int iq = 0; iq < PILOT_NQS; iq++) {
            double *restrict dst =
                thetas_h_ri + (size_t)iq * ch_stride + ray_off;
            dst[0] = t0_out[iq];
            dst[1] = t0_out[PILOT_NQS + iq];
            for (int64_t l = 1; l <= l_half; l++) {
              const double *restrict src =
                  pair_out + (size_t)(l - 1) * (4U * PILOT_NQS);
              const size_t p1 = (size_t)l * 2U;
              const size_t p2 = (size_t)(nx - l) * 2U;
              dst[p1] = src[iq];
              dst[p1 + 1U] = src[PILOT_NQS + iq];
              dst[p2] = src[2 * PILOT_NQS + iq];
              dst[p2 + 1U] = src[3 * PILOT_NQS + iq];
            }
            if (even_nx) {
              const size_t pn = (size_t)nx_half * 2U;
              dst[pn] = tnyq_out[iq];
              dst[pn + 1U] = tnyq_out[PILOT_NQS + iq];
            }
          }
        }
      }
      err_flag |= local_err;
    }

    free(pair_in);
    free(pair_out);
  }

  if (err_flag != 0) {
    return err_flag;
  }
  *e_acc_out = e_acc;
  return 0;
}
