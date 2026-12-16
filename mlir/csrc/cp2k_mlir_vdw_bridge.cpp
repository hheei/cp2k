/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  CP2K MLIR — Non-Local vdW-DF Modern C++20 Bridge                          */
/*  - Runtime controls (CP2K_MLIR_VDW, CP2K_VDW_PERSIST_WS/THETAS, BATCH=2|1) */
/*  - Target-agnostic MLIR get_q0_on_grid_vdw (via mlir_math_ops)             */
/*  - Fused MLIR vdW_energy_half packed-ray contraction (NQS = 20)            */
/*  - Ray-tiled forward gather for 3-direction batched vdw_r2c_div_hpot_opt   */
/*----------------------------------------------------------------------------*/
#include "../../src/common/cp2k_hpc_runtime.hpp"
#include "cp2k_mlir_kernels_abi.h"
#include "cp2k_mlir_vdw.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int kPilotNqs = CP2K_MLIR_VDW_NQS;
constexpr int kPilotBatch = 16;
constexpr int kQ0Tile = CP2K_MLIR_TILE;
static_assert(kPilotNqs == 20 && kQ0Tile == 64);

cp2k::hpc::CachedEnvFlag g_vdw_enabled("CP2K_MLIR_VDW", 1);
cp2k::hpc::CachedEnvFlag g_vdw_persist_ws("CP2K_VDW_PERSIST_WS", 1);
cp2k::hpc::CachedEnvFlag g_vdw_persist_thetas("CP2K_VDW_PERSIST_THETAS", 1);
cp2k::hpc::CachedEnvFlag g_vdw_q0_bin("CP2K_MLIR_VDW_Q0_BIN", 1);
std::atomic<int> g_vdw_batch{-1};

constexpr double kVdwPi = 3.14159265358979323846264338;
constexpr double kLdaA = 0.031091;
constexpr double kLdaA1 = 0.2137;
constexpr double kLdaB1 = 7.5957;
constexpr double kLdaB2 = 3.5876;
constexpr double kLdaB3 = 1.6382;
constexpr double kLdaB4 = 0.49294;

/* Numerically stable exact scalar fallback for rare boundary/extreme lanes
 * (exponent in [35, 40], |q/q_cut| >= 1e24, or exp subnormal/overflow). */
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, cold, optimize("fp-contract=off")))
#elif defined(__GNUC__)
__attribute__((noinline, cold))
#endif
void vdw_q0_exact_point(double rho, double gxi, double gyi, double gzi,
                        double q_cut, double q_min, double Z_ab, double epsr,
                        double *q0_out, double *dr_out, double *dg_out) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (rho < epsr) {
    *q0_out = q_cut;
    *dr_out = 0.0;
    *dg_out = 0.0;
    return;
  }
  const double kF = std::cbrt(3.0 * kVdwPi * kVdwPi * rho);
  const double r_s = std::cbrt(3.0 / (4.0 * kVdwPi * rho));
  const double sqrt_r_s = std::sqrt(r_s);
  const double g2 = gxi * gxi + gyi * gyi + gzi * gzi;
  const double grad_corr = (-Z_ab) / (36.0 * kF * (rho * rho)) * g2;
  const double lda1 = 8.0 * kVdwPi / 3.0 * (kLdaA * (1.0 + kLdaA1 * r_s));
  const double lda2 = 2.0 * kLdaA *
                      (kLdaB1 * sqrt_r_s + kLdaB2 * r_s +
                       kLdaB3 * r_s * sqrt_r_s + kLdaB4 * r_s * r_s);
  const double log_term = std::log1p(1.0 / lda2);
  const double q = kF + lda1 * log_term + grad_corr;
  const double alpha = q / q_cut;
  double deriv = 0.0, mult = 1.0, exponent = 0.0;
  for (int m = 1; m <= 12; ++m) {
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
      dq0_dq *
      (kF / 3.0 - 7.0 / 3.0 * grad_corr -
       8.0 * kVdwPi / 9.0 * kLdaA * kLdaA1 * r_s * log_term +
       lda1 / (lda2 * (1.0 + lda2)) *
           (2.0 * kLdaA *
            (kLdaB1 / 6.0 * sqrt_r_s + kLdaB2 / 3.0 * r_s +
             kLdaB3 / 2.0 * r_s * sqrt_r_s + 2.0 * kLdaB4 / 3.0 * r_s * r_s)));
  *dg_out = rho * dq0_dq * 2.0 * (-Z_ab) / (36.0 * kF * (rho * rho));
}

inline void vdw_bin8_scalar_point(int32_t nqs, const double *__restrict__ q_mesh,
                                  double q0, double dr, double dg,
                                  int8_t *__restrict__ fw_out,
                                  int8_t *__restrict__ bw_out) noexcept {
  int32_t lo_fw = 1;
  int32_t lo_bw = 1;
  if (std::isnan(q0)) {
    lo_bw = nqs - 1;
  } else {
    for (int32_t k = 1; k < nqs - 1; ++k) {
      const double xk = q_mesh[k];
      if (q0 > xk)
        ++lo_fw;
      if (q0 >= xk)
        ++lo_bw;
    }
  }
  const double q_end = q_mesh[nqs - 1];
  const bool at_end = (q0 == q_end);
  *fw_out = (at_end && lo_fw == nqs - 1) ? int8_t{-1}
                                         : static_cast<int8_t>(lo_fw);
  *bw_out = (at_end && lo_bw == nqs - 1 && dr == 0.0 && dg == 0.0)
                ? int8_t{-1}
                : static_cast<int8_t>(lo_bw);
}

inline int compute_spline_weights(double g, double dk, double inv_dk,
                                  double dk2_6, double nr_points_dk,
                                  int64_t nr_points, int64_t &k_i_out,
                                  double &A_out, double &B_out, double &C_out,
                                  double &D_out) noexcept {
  if (!(g < nr_points_dk))
    return 2;
  int64_t k_i = static_cast<int64_t>(g * inv_dk);
  if (k_i < 0)
    k_i = 0;
  if (k_i > nr_points - 1)
    k_i = nr_points - 1;
  if (__builtin_expect(g < dk * static_cast<double>(k_i) && k_i > 0, 0))
    --k_i;
  else if (__builtin_expect(g >= dk * static_cast<double>(k_i + 1) &&
                                k_i < nr_points - 1,
                            0))
    ++k_i;
  k_i_out = k_i;

  const double rem_lo = g - dk * static_cast<double>(k_i);
  const double rem_hi = dk * static_cast<double>(k_i + 1) - g;
  const double tol = 1e-12 * dk;
  if (__builtin_expect(std::fabs(rem_lo) <= tol || std::fabs(rem_hi) <= tol,
                       0)) {
    if (std::fmod(g, dk) == 0.0) {
      A_out = 1.0;
      B_out = C_out = D_out = 0.0;
      return 0;
    }
  }
  const double A = rem_hi * inv_dk;
  const double B = rem_lo * inv_dk;
  A_out = A;
  B_out = B;
  C_out = ((A * A) * A - A) * dk2_6;
  D_out = ((B * B) * B - B) * dk2_6;
  return 0;
}

inline void compute_ray_yz(int64_t g_ray, int64_t ny, int64_t ny_half,
                           int64_t nz_h, int64_t nz_half, bool even_nz,
                           double b2_1, double b2_2, double &g2_yz_out,
                           double &w_out) noexcept {
  const int64_t iz_h0 = g_ray % nz_h;
  int64_t ky = g_ray / nz_h;
  if (ky > ny_half)
    ky -= ny;
  g2_yz_out = static_cast<double>(ky) * static_cast<double>(ky) * b2_1 +
              static_cast<double>(iz_h0) * static_cast<double>(iz_h0) * b2_2;
  w_out = (iz_h0 == 0 || (even_nz && iz_h0 == nz_half)) ? 1.0 : 2.0;
}

inline void pack_ray_outer(const double *__restrict__ thetas_h_ri,
                           size_t ch_stride, size_t ray_off, int64_t nx,
                           int64_t l_half, bool even_nx, int64_t nx_half,
                           double *__restrict__ t0_in,
                           double *__restrict__ pair_in,
                           double *__restrict__ tnyq_in) noexcept {
  for (int iq = 0; iq < kPilotNqs; ++iq) {
    const double *__restrict__ src =
        thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
    t0_in[iq] = src[0];
    t0_in[kPilotNqs + iq] = src[1];
    for (int64_t l = 1; l <= l_half; ++l) {
      double *__restrict__ dst =
          pair_in + static_cast<size_t>(l - 1) * (4U * kPilotNqs);
      const size_t p1 = static_cast<size_t>(l) * 2U;
      const size_t p2 = static_cast<size_t>(nx - l) * 2U;
      dst[iq] = src[p1];
      dst[kPilotNqs + iq] = src[p1 + 1U];
      dst[2 * kPilotNqs + iq] = src[p2];
      dst[3 * kPilotNqs + iq] = src[p2 + 1U];
    }
    if (even_nx) {
      const size_t pn = static_cast<size_t>(nx_half) * 2U;
      tnyq_in[iq] = src[pn];
      tnyq_in[kPilotNqs + iq] = src[pn + 1U];
    }
  }
}

inline void unpack_ray_outer(double *__restrict__ thetas_h_ri, size_t ch_stride,
                             size_t ray_off, int64_t nx, int64_t l_half,
                             bool even_nx, int64_t nx_half,
                             const double *__restrict__ t0_out,
                             const double *__restrict__ pair_out,
                             const double *__restrict__ tnyq_out) noexcept {
  for (int iq = 0; iq < kPilotNqs; ++iq) {
    double *__restrict__ dst =
        thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
    dst[0] = t0_out[iq];
    dst[1] = t0_out[kPilotNqs + iq];
    for (int64_t l = 1; l <= l_half; ++l) {
      const double *__restrict__ src =
          pair_out + static_cast<size_t>(l - 1) * (4U * kPilotNqs);
      const size_t p1 = static_cast<size_t>(l) * 2U;
      const size_t p2 = static_cast<size_t>(nx - l) * 2U;
      dst[p1] = src[iq];
      dst[p1 + 1U] = src[kPilotNqs + iq];
      dst[p2] = src[2 * kPilotNqs + iq];
      dst[p2 + 1U] = src[3 * kPilotNqs + iq];
    }
    if (even_nx) {
      const size_t pn = static_cast<size_t>(nx_half) * 2U;
      dst[pn] = tnyq_out[iq];
      dst[pn + 1U] = tnyq_out[kPilotNqs + iq];
    }
  }
}

} // namespace

extern "C" {

int32_t cp2k_mlir_vdw_is_enabled(void) { return g_vdw_enabled.get(); }

int32_t cp2k_mlir_vdw_get_persist_ws(void) {
  if (!g_vdw_enabled.enabled())
    return 0;
  return g_vdw_persist_ws.get();
}

int32_t cp2k_mlir_vdw_get_persist_thetas(void) {
  if (!cp2k_mlir_vdw_get_persist_ws())
    return 0;
  return g_vdw_persist_thetas.get();
}

int32_t cp2k_mlir_vdw_get_batch(void) {
  if (!cp2k_mlir_vdw_get_persist_ws())
    return 1;
  int b = g_vdw_batch.load(std::memory_order_relaxed);
  if (b < 0) {
    b = (cp2k::hpc::parse_env_int("CP2K_VDW_BATCH", 2) == 1) ? 1 : 2;
    g_vdw_batch.store(b, std::memory_order_relaxed);
  }
  return b;
}

int32_t cp2k_mlir_vdw_get_q0_bin(void) {
  if (!g_vdw_enabled.enabled())
    return 0;
  return g_vdw_q0_bin.get();
}

void cp2k_mlir_vdw_q0(int32_t n, double q_cut, double q_min, double Z_ab,
                      double epsr, const double *rho, const double *gx,
                      const double *gy, const double *gz, double *q0,
                      double *dq0_drho, double *dq0_dgradrho) {
  if (n <= 0)
    return;
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().vdw_q0_calls.fetch_add(1,
                                                     std::memory_order_relaxed);
  }
  alignas(64) int8_t edge[kQ0Tile];
  int64_t i = 0;
  const int64_t n64 = static_cast<int64_t>(n);
  for (; i <= n64 - kQ0Tile; i += kQ0Tile) {
    bool any_active = false;
    for (int k = 0; k < kQ0Tile; ++k) {
      if (!(rho[i + k] < epsr)) {
        any_active = true;
        break;
      }
    }
    if (!any_active) {
      for (int k = 0; k < kQ0Tile; ++k) {
        q0[i + k] = q_cut;
        dq0_drho[i + k] = 0.0;
        dq0_dgradrho[i + k] = 0.0;
      }
      continue;
    }
    vdw_q0_tile64(rho + i, gx + i, gy + i, gz + i, q_cut, q_min, Z_ab, epsr,
                  q0 + i, dq0_drho + i, dq0_dgradrho + i, edge);
    uint64_t any_edge = 0;
    for (int k = 0; k < kQ0Tile; k += 8) {
      uint64_t word;
      std::memcpy(&word, edge + k, sizeof(word));
      any_edge |= word;
    }
    if (__builtin_expect(any_edge != 0, 0)) {
      for (int k = 0; k < kQ0Tile; ++k) {
        if (edge[k]) {
          vdw_q0_exact_point(rho[i + k], gx[i + k], gy[i + k], gz[i + k], q_cut,
                             q_min, Z_ab, epsr, &q0[i + k], &dq0_drho[i + k],
                             &dq0_dgradrho[i + k]);
        }
      }
    }
  }
  for (; i < n; ++i) {
    vdw_q0_exact_point(rho[i], gx[i], gy[i], gz[i], q_cut, q_min, Z_ab, epsr,
                       &q0[i], &dq0_drho[i], &dq0_dgradrho[i]);
  }
}

void cp2k_mlir_vdw_q0_bin(int32_t n, int32_t nqs, int32_t compute_bw,
                          double q_cut, double q_min, double Z_ab, double epsr,
                          const double *q_mesh, const double *rho,
                          const double *gx, const double *gy, const double *gz,
                          double *q0, double *dq0_drho, double *dq0_dgradrho,
                          int8_t *bin8_fw, int8_t *bin8_bw) {
  if (n <= 0 || nqs < 2 || nqs > 128)
    return;
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().vdw_q0_calls.fetch_add(1,
                                                     std::memory_order_relaxed);
  }
  const bool do_bw = (compute_bw != 0);
  int8_t vac_fw = 1;
  int8_t vac_bw = 1;
  vdw_bin8_scalar_point(nqs, q_mesh, q_cut, 0.0, 0.0, &vac_fw, &vac_bw);

  alignas(64) int8_t edge[kQ0Tile];
  alignas(64) double dr_scratch[kQ0Tile];
  alignas(64) double dg_scratch[kQ0Tile];
  alignas(64) int8_t bw_scratch[kQ0Tile];

  int64_t i = 0;
  const int64_t n64 = static_cast<int64_t>(n);
  for (; i <= n64 - kQ0Tile; i += kQ0Tile) {
    bool any_active = false;
    for (int k = 0; k < kQ0Tile; ++k) {
      if (!(rho[i + k] < epsr)) {
        any_active = true;
        break;
      }
    }
    if (!any_active) {
      for (int k = 0; k < kQ0Tile; ++k) {
        q0[i + k] = q_cut;
        bin8_fw[i + k] = vac_fw;
      }
      if (do_bw) {
        for (int k = 0; k < kQ0Tile; ++k) {
          dq0_drho[i + k] = 0.0;
          dq0_dgradrho[i + k] = 0.0;
          bin8_bw[i + k] = vac_bw;
        }
      }
      continue;
    }

    double *dr_tile = do_bw ? (dq0_drho + i) : dr_scratch;
    double *dg_tile = do_bw ? (dq0_dgradrho + i) : dg_scratch;
    int8_t *bw_tile = do_bw ? (bin8_bw + i) : bw_scratch;

    vdw_q0_tile64(rho + i, gx + i, gy + i, gz + i, q_cut, q_min, Z_ab, epsr,
                  q0 + i, dr_tile, dg_tile, edge);
    uint64_t any_edge = 0;
    for (int k = 0; k < kQ0Tile; k += 8) {
      uint64_t word;
      std::memcpy(&word, edge + k, sizeof(word));
      any_edge |= word;
    }
    if (__builtin_expect(any_edge != 0, 0)) {
      for (int k = 0; k < kQ0Tile; ++k) {
        if (edge[k]) {
          vdw_q0_exact_point(rho[i + k], gx[i + k], gy[i + k], gz[i + k], q_cut,
                             q_min, Z_ab, epsr, &q0[i + k], &dr_tile[k],
                             &dg_tile[k]);
        }
      }
    }
    if (nqs == kPilotNqs) {
      vdw_bin8_nqs20_tile64(q_mesh, q0 + i, dr_tile, dg_tile, bin8_fw + i,
                            bw_tile);
    } else {
      for (int k = 0; k < kQ0Tile; ++k) {
        vdw_bin8_scalar_point(nqs, q_mesh, q0[i + k], dr_tile[k], dg_tile[k],
                              &bin8_fw[i + k], &bw_tile[k]);
      }
    }
  }
  for (; i < n; ++i) {
    double dr_val = 0.0;
    double dg_val = 0.0;
    int8_t bw_val = 1;
    vdw_q0_exact_point(rho[i], gx[i], gy[i], gz[i], q_cut, q_min, Z_ab, epsr,
                       &q0[i], &dr_val, &dg_val);
    vdw_bin8_scalar_point(nqs, q_mesh, q0[i], dr_val, dg_val, &bin8_fw[i],
                          &bw_val);
    if (do_bw) {
      dq0_drho[i] = dr_val;
      dq0_dgradrho[i] = dg_val;
      bin8_bw[i] = bw_val;
    }
  }
}

void cp2k_mlir_vdw_rtile_fw_gather(int32_t nx, int32_t nrt, int32_t it,
                                   int32_t bcur, int32_t r_tile,
                                   const double *__restrict__ sbuf_ri,
                                   double *__restrict__ tmp_a_ri) {
  const size_t ch_stride =
      static_cast<size_t>(nrt) * static_cast<size_t>(r_tile) * 2U;
  const size_t x_stride = static_cast<size_t>(bcur) * ch_stride;
  const size_t tile_off =
      static_cast<size_t>(it) * static_cast<size_t>(r_tile) * 2U;
  const int32_t nx4 = (nx / 4) * 4;
  for (int32_t c = 0; c < bcur; ++c) {
    const double *__restrict__ s_c =
        sbuf_ri + static_cast<size_t>(c) * ch_stride + tile_off;
    double *__restrict__ t_c = tmp_a_ri + static_cast<size_t>(c) *
                                              static_cast<size_t>(r_tile) *
                                              static_cast<size_t>(nx) * 2U;
    int32_t ix = 0;
    for (; ix < nx4; ix += 4) {
      const double *__restrict__ s0 =
          s_c + static_cast<size_t>(ix + 0) * x_stride;
      const double *__restrict__ s1 =
          s_c + static_cast<size_t>(ix + 1) * x_stride;
      const double *__restrict__ s2 =
          s_c + static_cast<size_t>(ix + 2) * x_stride;
      const double *__restrict__ s3 =
          s_c + static_cast<size_t>(ix + 3) * x_stride;
      for (int32_t r = 0; r < r_tile; ++r) {
        double *__restrict__ dst =
            t_c + (static_cast<size_t>(r) * static_cast<size_t>(nx) +
                   static_cast<size_t>(ix)) *
                      2U;
        const size_t ro = static_cast<size_t>(r) * 2U;
        dst[0] = s0[ro];
        dst[1] = s0[ro + 1U];
        dst[2] = s1[ro];
        dst[3] = s1[ro + 1U];
        dst[4] = s2[ro];
        dst[5] = s2[ro + 1U];
        dst[6] = s3[ro];
        dst[7] = s3[ro + 1U];
      }
    }
    for (; ix < nx; ++ix) {
      const double *__restrict__ src = s_c + static_cast<size_t>(ix) * x_stride;
      for (int32_t r = 0; r < r_tile; ++r) {
        double *__restrict__ dst =
            t_c + (static_cast<size_t>(r) * static_cast<size_t>(nx) +
                   static_cast<size_t>(ix)) *
                      2U;
        dst[0] = src[static_cast<size_t>(r) * 2U];
        dst[1] = src[static_cast<size_t>(r) * 2U + 1U];
      }
    }
  }
}

int32_t cp2k_mlir_vdw_energy_half(int64_t nx, int64_t ny, int64_t nz,
                                  int64_t nz_h, int64_t nray_loc,
                                  int64_t nray_alloc, int64_t ray_off_loc,
                                  int64_t nqs, int64_t nr_points, double dk,
                                  const double *b2, double inv_N,
                                  int32_t energy_only, const double *kernel,
                                  const double *d2phi_dk2, double *thetas_h_ri,
                                  double *e_acc_out) {
  if (nqs != kPilotNqs || nr_points < 1 || nx <= 0 || ny <= 0 || nz <= 0 ||
      nz_h <= 0 || nray_alloc < nray_loc)
    return 1;
  if (nray_loc <= 0) {
    *e_acc_out = 0.0;
    return 0;
  }
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().vdw_energy_calls.fetch_add(
        1, std::memory_order_relaxed);
  }

  const bool even_nx = ((nx & 1) == 0);
  const bool even_nz = ((nz & 1) == 0);
  const int64_t l_half = (nx - 1) / 2;
  const int64_t ny_half = (ny - 1) / 2;
  const int64_t nz_half = nz / 2;
  const int64_t nx_half = nx / 2;
  const double b2_0 = b2[0], b2_1 = b2[1], b2_2 = b2[2];
  const double inv_dk = 1.0 / dk;
  const double dk2_6 = (dk * dk) / 6.0;
  const double nr_points_dk = static_cast<double>(nr_points) * dk;
  const size_t ch_stride =
      static_cast<size_t>(nray_alloc) * static_cast<size_t>(nx) * 2U;
  const size_t k_plane = static_cast<size_t>(kPilotNqs) * kPilotNqs;

  double e_acc = 0.0;
  int32_t err_flag = 0;

#if defined(_OPENMP)
#pragma omp parallel default(none)                                             \
    shared(nx, ny, nz_h, nray_loc, ray_off_loc, nr_points, dk, inv_dk, dk2_6,  \
               nr_points_dk, b2_0, b2_1, b2_2, inv_N, energy_only, kernel,     \
               d2phi_dk2, thetas_h_ri, even_nx, even_nz, l_half, ny_half,      \
               nz_half, nx_half, ch_stride, k_plane) reduction(+ : e_acc)      \
    reduction(| : err_flag)
#endif
  {
    const size_t pair_elems =
        (l_half > 0) ? (static_cast<size_t>(l_half) * 4U * kPilotNqs) : 80U;
    cp2k::hpc::AlignedBuf<double> pair_in(cp2k::hpc::MemTag::VdwWorkspace),
        pair_out(cp2k::hpc::MemTag::VdwWorkspace);
    const bool ok_in = pair_in.allocate(pair_elems);
    const bool ok_out = energy_only ? true : pair_out.allocate(pair_elems);

    alignas(64) int64_t k_idx[kPilotBatch];
    alignas(64) double Av[kPilotBatch], Bv[kPilotBatch], Cv[kPilotBatch],
        Dv[kPilotBatch];
    alignas(64) double t0_in[2 * kPilotNqs], t0_out[2 * kPilotNqs];
    alignas(64) double tnyq_in[2 * kPilotNqs], tnyq_out[2 * kPilotNqs];

    if (!ok_in || !ok_out) {
      err_flag |= 3;
    } else {
      int32_t local_err = 0;
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int64_t iray = 0; iray < nray_loc; ++iray) {
        if (local_err != 0)
          continue;

        double g2_yz = 0.0, w = 1.0;
        compute_ray_yz(ray_off_loc + iray, ny, ny_half, nz_h, nz_half, even_nz,
                       b2_1, b2_2, g2_yz, w);
        const size_t ray_off =
            static_cast<size_t>(iray) * static_cast<size_t>(nx) * 2U;
        pack_ray_outer(thetas_h_ri, ch_stride, ray_off, nx, l_half, even_nx,
                       nx_half, t0_in, pair_in.data(), tnyq_in);

        double e_ray = 0.0, A = 0.0, B = 0.0, C = 0.0, D = 0.0;
        int64_t k_i = 0;

        /* 1. Mode l = 0 */
        local_err =
            compute_spline_weights(std::sqrt(g2_yz), dk, inv_dk, dk2_6,
                                   nr_points_dk, nr_points, k_i, A, B, C, D);
        if (local_err != 0)
          continue;
        {
          const double *K0 = kernel + static_cast<size_t>(k_i) * k_plane;
          const double *D0 = d2phi_dk2 + static_cast<size_t>(k_i) * k_plane;
          e_ray += (!energy_only)
                       ? vdw_kernel_b1_full(K0, K0 + k_plane, D0, D0 + k_plane,
                                            t0_in, t0_out, A, B, C, D, inv_N)
                       : vdw_kernel_b1_eo(K0, K0 + k_plane, D0, D0 + k_plane,
                                          t0_in, A, B, C, D);
        }

        /* 2. Paired modes l = 1..l_half */
        for (int64_t l0 = 1; l0 <= l_half; l0 += kPilotBatch) {
          const int64_t nb =
              (l_half - l0 + 1 < kPilotBatch) ? (l_half - l0 + 1) : kPilotBatch;
          for (int64_t m = 0; m < nb; ++m) {
            const double ld = static_cast<double>(l0 + m);
            local_err = compute_spline_weights(
                std::sqrt(ld * ld * b2_0 + g2_yz), dk, inv_dk, dk2_6,
                nr_points_dk, nr_points, k_idx[m], Av[m], Bv[m], Cv[m], Dv[m]);
            if (local_err != 0)
              break;
          }
          if (local_err != 0)
            break;
          const size_t batch_off =
              static_cast<size_t>(l0 - 1) * (4U * kPilotNqs);
          e_ray +=
              (!energy_only)
                  ? vdw_batch_b2_full(kernel, d2phi_dk2, k_idx, Av, Bv, Cv, Dv,
                                      pair_in.data() + batch_off,
                                      pair_out.data() + batch_off, nb, inv_N)
                  : vdw_batch_b2_eo(kernel, d2phi_dk2, k_idx, Av, Bv, Cv, Dv,
                                    pair_in.data() + batch_off, nb);
        }
        if (local_err != 0)
          continue;

        /* 3. Even-nx Nyquist mode l = nx/2 */
        if (even_nx) {
          const double ld = static_cast<double>(nx_half);
          local_err = compute_spline_weights(std::sqrt(ld * ld * b2_0 + g2_yz),
                                             dk, inv_dk, dk2_6, nr_points_dk,
                                             nr_points, k_i, A, B, C, D);
          if (local_err != 0)
            continue;
          const double *K0 = kernel + static_cast<size_t>(k_i) * k_plane;
          const double *D0 = d2phi_dk2 + static_cast<size_t>(k_i) * k_plane;
          e_ray +=
              (!energy_only)
                  ? vdw_kernel_b1_full(K0, K0 + k_plane, D0, D0 + k_plane,
                                       tnyq_in, tnyq_out, A, B, C, D, inv_N)
                  : vdw_kernel_b1_eo(K0, K0 + k_plane, D0, D0 + k_plane,
                                     tnyq_in, A, B, C, D);
        }

        e_acc += w * e_ray;

        if (!energy_only) {
          unpack_ray_outer(thetas_h_ri, ch_stride, ray_off, nx, l_half, even_nx,
                           nx_half, t0_out, pair_out.data(), tnyq_out);
        }
      }
      err_flag |= local_err;
    }
  }

  if (err_flag != 0)
    return err_flag;
  *e_acc_out = e_acc;
  return 0;
}

void cp2k_mlir_vdw_div_hpot_accum_tile(int32_t nx, int32_t ny, int32_t nz_h,
                                       int32_t r_tile, int32_t rcur,
                                       int32_t ir0, int32_t ray_off_self,
                                       int32_t nyq_x, int32_t nyq_y,
                                       int32_t nyq_z, const double *b_vec,
                                       double inv_N, const double *tb_ri,
                                       double *div_h_ri) {
  if (nx <= 0 || rcur <= 0)
    return;
  const double b00 = b_vec[0] * inv_N, b10 = b_vec[1] * inv_N,
               b20 = b_vec[2] * inv_N;
  const double b01 = b_vec[3] * inv_N, b11 = b_vec[4] * inv_N,
               b21 = b_vec[5] * inv_N;
  const double b02 = b_vec[6] * inv_N, b12 = b_vec[7] * inv_N,
               b22 = b_vec[8] * inv_N;
  const int32_t half_x = (nx - 1) / 2;
  const int32_t half_y = (ny - 1) / 2;
  const size_t dir_stride =
      static_cast<size_t>(r_tile) * static_cast<size_t>(nx) * 2U;

  alignas(64) double kx_stack[512];
  std::vector<double> kx_heap;
  double *kx_eff = kx_stack;
  if (nx > 512) {
    kx_heap.resize(static_cast<size_t>(nx));
    kx_eff = kx_heap.data();
  }
  for (int32_t ix = 0; ix < nx; ++ix) {
    const int32_t kx = (ix > half_x) ? (ix - nx) : ix;
    kx_eff[ix] = static_cast<double>((kx == nyq_x) ? 0 : kx);
  }

  for (int32_t r = 0; r < rcur; ++r) {
    const int32_t iray0 = ir0 + r;
    const int32_t g_ray0 = ray_off_self + iray0;
    const int32_t iz_h0 = g_ray0 % nz_h;
    const int32_t iy0 = g_ray0 / nz_h;
    const int32_t ky = (iy0 > half_y) ? (iy0 - ny) : iy0;
    const double ky_eff = static_cast<double>((ky == nyq_y) ? 0 : ky);
    const double kz_eff = static_cast<double>((iz_h0 == nyq_z) ? 0 : iz_h0);
    const double c0 = ky_eff * b01 + kz_eff * b02;
    const double c1 = ky_eff * b11 + kz_eff * b12;
    const double c2 = ky_eff * b21 + kz_eff * b22;

    const double *t0 =
        tb_ri + static_cast<size_t>(r) * static_cast<size_t>(nx) * 2U;
    const double *t1 = t0 + dir_stride;
    const double *t2 = t1 + dir_stride;
    double *dst =
        div_h_ri + static_cast<size_t>(iray0) * static_cast<size_t>(nx) * 2U;

    int32_t ix = 0;
    for (; ix <= nx - kQ0Tile; ix += kQ0Tile) {
      vdw_div_hpot_ray_tile64(kx_eff + ix, t0 + 2LL * ix, t1 + 2LL * ix,
                              t2 + 2LL * ix, c0, c1, c2, b00, b10, b20,
                              dst + 2LL * ix);
    }
    for (; ix < nx; ++ix) {
      const double kx = kx_eff[ix];
      const double g0 = c0 + kx * b00;
      const double g1 = c1 + kx * b10;
      const double g2 = c2 + kx * b20;
      dst[2LL * ix + 0] =
          t0[2LL * ix + 1] * g0 + t1[2LL * ix + 1] * g1 + t2[2LL * ix + 1] * g2;
      dst[2LL * ix + 1] = -(t0[2LL * ix + 0] * g0 + t1[2LL * ix + 0] * g1 +
                            t2[2LL * ix + 0] * g2);
    }
  }
}

} // extern "C"
