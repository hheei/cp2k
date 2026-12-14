/*----------------------------------------------------------------------------*/
/*  Standalone C++ Controls (Unfused ABI Control + Portable Fused Control)    */
/*  Compiled with clang++-20 -O3 -march=native -fopenmp (no manual SIMD).     */
/*----------------------------------------------------------------------------*/
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

extern "C" {
void cp2k_vdw_matvec_b2(int nqs, const double *kernel,
                        const double *t1_re, const double *t1_im,
                        const double *t2_re, const double *t2_im,
                        double *u1_re, double *u1_im,
                        double *u2_re, double *u2_im);
void cp2k_vdw_matvec_b1(int nqs, const double *kernel,
                        const double *t_re, const double *t_im,
                        double *u_re, double *u_im);
}

namespace {
constexpr int NQS = 20;

static inline void compute_weights(double g, double dk, double dk2_6,
                                   int64_t nr_points, int64_t &k_i,
                                   double &A, double &B, double &C, double &D) {
  k_i = static_cast<int64_t>(g / dk);
  if (k_i < 0) k_i = 0;
  if (k_i > nr_points - 1) k_i = nr_points - 1;
  const double rem_lo = g - dk * static_cast<double>(k_i);
  const double rem_hi = dk * static_cast<double>(k_i + 1) - g;
  if (__builtin_expect(std::fabs(rem_lo) <= 1e-12 * dk ||
                           std::fabs(rem_hi) <= 1e-12 * dk,
                       0)) {
    if (std::fmod(g, dk) == 0.0) {
      A = 1.0; B = 0.0; C = 0.0; D = 0.0;
      return;
    }
  }
  A = rem_hi / dk;
  B = rem_lo / dk;
  C = ((A * A) * A - A) * dk2_6;
  D = ((B * B) * B - B) * dk2_6;
}

__attribute__((noinline))
static void cpp_interpolate_kernel_unfused(double g, int64_t nr_points, double dk,
                                           const double *__restrict__ kernel,
                                           const double *__restrict__ d2phi_dk2,
                                           double *__restrict__ k_out) {
  int64_t k_i = 0;
  double A = 0, B = 0, C = 0, D = 0;
  compute_weights(g, dk, (dk * dk) / 6.0, nr_points, k_i, A, B, C, D);
  const size_t plane = static_cast<size_t>(NQS * NQS);
  const double *K0 = kernel + static_cast<size_t>(k_i) * plane;
  const double *K1 = K0 + plane;
  const double *D0 = d2phi_dk2 + static_cast<size_t>(k_i) * plane;
  const double *D1 = D0 + plane;
  for (int q1 = 0; q1 < NQS; ++q1) {
    for (int q2 = 0; q2 <= q1; ++q2) {
      const double v = (A * K0[q1 * NQS + q2] + B * K1[q1 * NQS + q2]) +
                       (C * D0[q1 * NQS + q2] + D * D1[q1 * NQS + q2]);
      k_out[q1 * NQS + q2] = v;
      k_out[q2 * NQS + q1] = v;
    }
  }
}

__attribute__((noinline))
static double cpp_fused_b2_full(const double *__restrict__ K0,
                                const double *__restrict__ K1,
                                const double *__restrict__ D0,
                                const double *__restrict__ D1,
                                const double *__restrict__ T,
                                double *__restrict__ Y,
                                double A, double B, double C, double D,
                                double inv_N) {
  double u[4][NQS] = {{0.0}};
  for (int q1 = 0; q1 < NQS; ++q1) {
    const double t0 = T[0 * NQS + q1];
    const double t1 = T[1 * NQS + q1];
    const double t2 = T[2 * NQS + q1];
    const double t3 = T[3 * NQS + q1];
    const size_t off = static_cast<size_t>(q1) * NQS;
    for (int q2 = 0; q2 < NQS; ++q2) {
      const double kv = (A * K0[off + q2] + B * K1[off + q2]) +
                        (C * D0[off + q2] + D * D1[off + q2]);
      u[0][q2] += t0 * kv;
      u[1][q2] += t1 * kv;
      u[2][q2] += t2 * kv;
      u[3][q2] += t3 * kv;
    }
  }
  double e = 0.0;
  for (int c = 0; c < 4; ++c) {
    for (int q2 = 0; q2 < NQS; ++q2) {
      Y[c * NQS + q2] = inv_N * u[c][q2];
      e += u[c][q2] * T[c * NQS + q2];
    }
  }
  return e;
}

__attribute__((noinline))
static double cpp_fused_b1_full(const double *__restrict__ K0,
                                const double *__restrict__ K1,
                                const double *__restrict__ D0,
                                const double *__restrict__ D1,
                                const double *__restrict__ T,
                                double *__restrict__ Y,
                                double A, double B, double C, double D,
                                double inv_N) {
  double u[2][NQS] = {{0.0}};
  for (int q1 = 0; q1 < NQS; ++q1) {
    const double t0 = T[0 * NQS + q1];
    const double t1 = T[1 * NQS + q1];
    const size_t off = static_cast<size_t>(q1) * NQS;
    for (int q2 = 0; q2 < NQS; ++q2) {
      const double kv = (A * K0[off + q2] + B * K1[off + q2]) +
                        (C * D0[off + q2] + D * D1[off + q2]);
      u[0][q2] += t0 * kv;
      u[1][q2] += t1 * kv;
    }
  }
  double e = 0.0;
  for (int c = 0; c < 2; ++c) {
    for (int q2 = 0; q2 < NQS; ++q2) {
      Y[c * NQS + q2] = inv_N * u[c][q2];
      e += u[c][q2] * T[c * NQS + q2];
    }
  }
  return e;
}
} // namespace

// Control 1: Unfused C++ (same algorithm/layout/ABI boundaries as original CP2K Fortran)
extern "C" int32_t cpp_unfused_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h,
    int64_t nray_loc, int64_t nray_alloc, int64_t ray_off_loc,
    int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2,
    double *thetas_h_ri, double *e_acc_out) {
  if (nqs != NQS) return 1;
  const int even_nx = ((nx & 1) == 0);
  const int even_nz = ((nz & 1) == 0);
  const int64_t l_half = (nx - 1) / 2;
  const size_t ch_stride = static_cast<size_t>(nray_alloc) * static_cast<size_t>(nx) * 2U;
  double e_acc = 0.0;

#pragma omp parallel reduction(+ : e_acc)
  {
    double k_buf[NQS * NQS];
    double t1_re[NQS], t1_im[NQS], t2_re[NQS], t2_im[NQS];
    double u1_re[NQS], u1_im[NQS], u2_re[NQS], u2_im[NQS];

#pragma omp for schedule(static)
    for (int64_t iray = 0; iray < nray_loc; ++iray) {
      const int64_t g_ray = ray_off_loc + iray;
      const int64_t iz_h0 = g_ray % nz_h;
      const int64_t iy0 = g_ray / nz_h;
      int64_t ky = iy0;
      if (ky > (ny - 1) / 2) ky -= ny;
      const double g2_yz = static_cast<double>(ky) * static_cast<double>(ky) * b2[1] +
                           static_cast<double>(iz_h0) * static_cast<double>(iz_h0) * b2[2];
      const double w = (iz_h0 == 0 || (even_nz && iz_h0 == nz / 2)) ? 1.0 : 2.0;
      const size_t ray_off = static_cast<size_t>(iray) * static_cast<size_t>(nx) * 2U;

      // l = 0
      cpp_interpolate_kernel_unfused(std::sqrt(g2_yz), nr_points, dk, kernel, d2phi_dk2, k_buf);
      for (int iq = 0; iq < NQS; ++iq) {
        const size_t p = static_cast<size_t>(iq) * ch_stride + ray_off;
        t1_re[iq] = thetas_h_ri[p];
        t1_im[iq] = thetas_h_ri[p + 1];
      }
      cp2k_vdw_matvec_b1(NQS, k_buf, t1_re, t1_im, u1_re, u1_im);
      for (int iq = 0; iq < NQS; ++iq)
        e_acc += w * (u1_re[iq] * t1_re[iq] + u1_im[iq] * t1_im[iq]);
      if (!energy_only) {
        for (int iq = 0; iq < NQS; ++iq) {
          const size_t p = static_cast<size_t>(iq) * ch_stride + ray_off;
          thetas_h_ri[p] = inv_N * u1_re[iq];
          thetas_h_ri[p + 1] = inv_N * u1_im[iq];
        }
      }

      // l = 1..l_half
      for (int64_t l = 1; l <= l_half; ++l) {
        const double g = std::sqrt(static_cast<double>(l) * static_cast<double>(l) * b2[0] + g2_yz);
        cpp_interpolate_kernel_unfused(g, nr_points, dk, kernel, d2phi_dk2, k_buf);
        const size_t p1 = static_cast<size_t>(l) * 2U;
        const size_t p2 = static_cast<size_t>(nx - l) * 2U;
        for (int iq = 0; iq < NQS; ++iq) {
          const double *base = thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
          t1_re[iq] = base[p1];
          t1_im[iq] = base[p1 + 1];
          t2_re[iq] = base[p2];
          t2_im[iq] = base[p2 + 1];
        }
        cp2k_vdw_matvec_b2(NQS, k_buf, t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im);
        for (int iq = 0; iq < NQS; ++iq)
          e_acc += w * (u1_re[iq] * t1_re[iq] + u1_im[iq] * t1_im[iq]);
        for (int iq = 0; iq < NQS; ++iq)
          e_acc += w * (u2_re[iq] * t2_re[iq] + u2_im[iq] * t2_im[iq]);
        if (!energy_only) {
          for (int iq = 0; iq < NQS; ++iq) {
            double *base = thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
            base[p1] = inv_N * u1_re[iq];
            base[p1 + 1] = inv_N * u1_im[iq];
            base[p2] = inv_N * u2_re[iq];
            base[p2 + 1] = inv_N * u2_im[iq];
          }
        }
      }

      if (even_nx) {
        const int64_t nx_half = nx / 2;
        const double g = std::sqrt(static_cast<double>(nx_half) * static_cast<double>(nx_half) * b2[0] + g2_yz);
        cpp_interpolate_kernel_unfused(g, nr_points, dk, kernel, d2phi_dk2, k_buf);
        const size_t pn = static_cast<size_t>(nx_half) * 2U;
        for (int iq = 0; iq < NQS; ++iq) {
          const double *base = thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
          t1_re[iq] = base[pn];
          t1_im[iq] = base[pn + 1];
        }
        cp2k_vdw_matvec_b1(NQS, k_buf, t1_re, t1_im, u1_re, u1_im);
        for (int iq = 0; iq < NQS; ++iq)
          e_acc += w * (u1_re[iq] * t1_re[iq] + u1_im[iq] * t1_im[iq]);
        if (!energy_only) {
          for (int iq = 0; iq < NQS; ++iq) {
            double *base = thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
            base[pn] = inv_N * u1_re[iq];
            base[pn + 1] = inv_N * u1_im[iq];
          }
        }
      }
    }
  }
  *e_acc_out = e_acc;
  return 0;
}

// Control 2: Portable Fused + Ray-Tiled C++ (no manual SIMD intrinsics, compiled with clang++-20 -O3)
extern "C" int32_t cpp_fused_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h,
    int64_t nray_loc, int64_t nray_alloc, int64_t ray_off_loc,
    int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2,
    double *thetas_h_ri, double *e_acc_out) {
  if (nqs != NQS) return 1;
  const int even_nx = ((nx & 1) == 0);
  const int even_nz = ((nz & 1) == 0);
  const int64_t l_half = (nx - 1) / 2;
  const int64_t nx_half = nx / 2;
  const double dk2_6 = (dk * dk) / 6.0;
  const size_t ch_stride = static_cast<size_t>(nray_alloc) * static_cast<size_t>(nx) * 2U;
  const size_t k_plane = static_cast<size_t>(NQS * NQS);
  double e_acc = 0.0;

#pragma omp parallel reduction(+ : e_acc)
  {
    const size_t pair_elems = (l_half > 0) ? (static_cast<size_t>(l_half) * 4U * NQS) : 80U;
    const size_t pair_bytes = ((pair_elems * sizeof(double) + 63U) / 64U) * 64U;
    double *pair_in = static_cast<double *>(std::aligned_alloc(64, pair_bytes));
    double *pair_out = static_cast<double *>(std::aligned_alloc(64, pair_bytes));
    alignas(64) double t0_in[2 * NQS], t0_out[2 * NQS];
    alignas(64) double tnyq_in[2 * NQS], tnyq_out[2 * NQS];

#pragma omp for schedule(static)
    for (int64_t iray = 0; iray < nray_loc; ++iray) {
      const int64_t g_ray = ray_off_loc + iray;
      const int64_t iz_h0 = g_ray % nz_h;
      const int64_t iy0 = g_ray / nz_h;
      int64_t ky = iy0;
      if (ky > (ny - 1) / 2) ky -= ny;
      const double g2_yz = static_cast<double>(ky) * static_cast<double>(ky) * b2[1] +
                           static_cast<double>(iz_h0) * static_cast<double>(iz_h0) * b2[2];
      const double w = (iz_h0 == 0 || (even_nz && iz_h0 == nz / 2)) ? 1.0 : 2.0;
      const size_t ray_off = static_cast<size_t>(iray) * static_cast<size_t>(nx) * 2U;

      for (int iq = 0; iq < NQS; ++iq) {
        const double *__restrict__ src = thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
        t0_in[iq] = src[0];
        t0_in[NQS + iq] = src[1];
        for (int64_t l = 1; l <= l_half; ++l) {
          double *__restrict__ dst = pair_in + static_cast<size_t>(l - 1) * (4U * NQS);
          const size_t p1 = static_cast<size_t>(l) * 2U;
          const size_t p2 = static_cast<size_t>(nx - l) * 2U;
          dst[iq] = src[p1];
          dst[NQS + iq] = src[p1 + 1U];
          dst[2 * NQS + iq] = src[p2];
          dst[3 * NQS + iq] = src[p2 + 1U];
        }
        if (even_nx) {
          const size_t pn = static_cast<size_t>(nx_half) * 2U;
          tnyq_in[iq] = src[pn];
          tnyq_in[NQS + iq] = src[pn + 1U];
        }
      }

      double e_ray = 0.0;
      int64_t k_i = 0;
      double A = 0, B = 0, C = 0, D = 0;
      compute_weights(std::sqrt(g2_yz), dk, dk2_6, nr_points, k_i, A, B, C, D);
      e_ray += cpp_fused_b1_full(kernel + k_i * k_plane, kernel + (k_i + 1) * k_plane,
                                 d2phi_dk2 + k_i * k_plane, d2phi_dk2 + (k_i + 1) * k_plane,
                                 t0_in, t0_out, A, B, C, D, inv_N);

      for (int64_t l = 1; l <= l_half; ++l) {
        const double g = std::sqrt(static_cast<double>(l) * static_cast<double>(l) * b2[0] + g2_yz);
        compute_weights(g, dk, dk2_6, nr_points, k_i, A, B, C, D);
        e_ray += cpp_fused_b2_full(
            kernel + k_i * k_plane, kernel + (k_i + 1) * k_plane,
            d2phi_dk2 + k_i * k_plane, d2phi_dk2 + (k_i + 1) * k_plane,
            pair_in + static_cast<size_t>(l - 1) * (4U * NQS),
            pair_out + static_cast<size_t>(l - 1) * (4U * NQS),
            A, B, C, D, inv_N);
      }

      if (even_nx) {
        const double g = std::sqrt(static_cast<double>(nx_half) * static_cast<double>(nx_half) * b2[0] + g2_yz);
        compute_weights(g, dk, dk2_6, nr_points, k_i, A, B, C, D);
        e_ray += cpp_fused_b1_full(kernel + k_i * k_plane, kernel + (k_i + 1) * k_plane,
                                   d2phi_dk2 + k_i * k_plane, d2phi_dk2 + (k_i + 1) * k_plane,
                                   tnyq_in, tnyq_out, A, B, C, D, inv_N);
      }

      e_acc += w * e_ray;

      if (!energy_only) {
        for (int iq = 0; iq < NQS; ++iq) {
          double *__restrict__ dst = thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
          dst[0] = t0_out[iq];
          dst[1] = t0_out[NQS + iq];
          for (int64_t l = 1; l <= l_half; ++l) {
            const double *__restrict__ src = pair_out + static_cast<size_t>(l - 1) * (4U * NQS);
            const size_t p1 = static_cast<size_t>(l) * 2U;
            const size_t p2 = static_cast<size_t>(nx - l) * 2U;
            dst[p1] = src[iq];
            dst[p1 + 1U] = src[NQS + iq];
            dst[p2] = src[2 * NQS + iq];
            dst[p2 + 1U] = src[3 * NQS + iq];
          }
          if (even_nx) {
            const size_t pn = static_cast<size_t>(nx_half) * 2U;
            dst[pn] = tnyq_out[iq];
            dst[pn + 1U] = tnyq_out[NQS + iq];
          }
        }
      }
    }

    std::free(pair_in);
    std::free(pair_out);
  }

  *e_acc_out = e_acc;
  return 0;
}
