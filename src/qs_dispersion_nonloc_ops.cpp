/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Non-Local vdW-DF Orchestration, Externalized Workspace, & Thin C ABI      */
/*  (Compute kernels live in qs_dispersion_nonloc_kernels.hpp)                */
/*----------------------------------------------------------------------------*/
#include "qs_dispersion_nonloc_ops.h"

#include "common/cp2k_hpc_runtime.hpp"
#include "qs_dispersion_nonloc_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace {

using cp2k::vdw::kVdwNqs;
using cp2k::vdw::kVdwPilotBatch;

cp2k::hpc::CachedEnvFlag g_vdw_persist_ws("CP2K_VDW_PERSIST_WS", 1);
cp2k::hpc::CachedEnvFlag g_vdw_persist_thetas("CP2K_VDW_PERSIST_THETAS", 1);
std::atomic<int> g_vdw_batch{-1};

#if defined(__FFTW3)
struct FftwRealDeleter {
  void operator()(double *p) const noexcept {
    if (p)
      fftw_free(p);
  }
};
#endif

inline bool is_exact_grid_multiple(double g, double dk, int64_t k_i) noexcept {
  if (g == 0.0)
    return true;
  for (int64_t m = k_i; m <= k_i + 1; ++m) {
    const double md = static_cast<double>(m);
    const double p_hi = md * dk;
    const double p_lo = std::fma(md, dk, -p_hi);
    if (g == p_hi && p_lo == 0.0)
      return true;
  }
  return false;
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
    if (is_exact_grid_multiple(g, dk, k_i)) {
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

inline int compute_spline_weights_vec16(
    int64_t l0, int64_t nb, double b2_0, double g2_yz, double dk, double inv_dk,
    double dk2_6, double nr_points_dk, int64_t nr_points,
    int64_t *__restrict__ k_idx, double *__restrict__ Av,
    double *__restrict__ Bv, double *__restrict__ Cv,
    double *__restrict__ Dv) noexcept {
  const double lmax = static_cast<double>(l0 + nb - 1);
  if (__builtin_expect(
          !((lmax * lmax * b2_0 + g2_yz) < nr_points_dk * nr_points_dk), 0)) {
    for (int64_t m = 0; m < nb; ++m) {
      const double ld = static_cast<double>(l0 + m);
      const double g = std::sqrt(ld * ld * b2_0 + g2_yz);
      if (!(g < nr_points_dk))
        return 2;
    }
  }
  double gs[kVdwPilotBatch];
  for (int64_t m = 0; m < nb; ++m) {
    const double ld = static_cast<double>(l0 + m);
    gs[m] = std::sqrt(ld * ld * b2_0 + g2_yz);
  }
  const double tol = 1e-12 * dk;
  uint64_t any_tol = 0;
  for (int64_t m = 0; m < nb; ++m) {
    const double g = gs[m];
    if (!(g < nr_points_dk))
      return 2;
    int64_t k_i = static_cast<int64_t>(g * inv_dk);
    k_i = (k_i < 0) ? 0 : ((k_i > nr_points - 1) ? (nr_points - 1) : k_i);
    k_i -= static_cast<int64_t>(g < dk * static_cast<double>(k_i) && k_i > 0);
    k_i += static_cast<int64_t>(g >= dk * static_cast<double>(k_i + 1) &&
                                k_i < nr_points - 1);
    k_idx[m] = k_i;
    const double rem_lo = g - dk * static_cast<double>(k_i);
    const double rem_hi = dk * static_cast<double>(k_i + 1) - g;
    any_tol |= static_cast<uint64_t>(std::fabs(rem_lo) <= tol ||
                                     std::fabs(rem_hi) <= tol);
    const double A = rem_hi * inv_dk;
    const double B = rem_lo * inv_dk;
    Av[m] = A;
    Bv[m] = B;
    Cv[m] = ((A * A) * A - A) * dk2_6;
    Dv[m] = ((B * B) * B - B) * dk2_6;
  }
  if (__builtin_expect(any_tol != 0, 0)) {
    for (int64_t m = 0; m < nb; ++m) {
      const double g = gs[m];
      const int64_t k_i = k_idx[m];
      const double rem_lo = g - dk * static_cast<double>(k_i);
      const double rem_hi = dk * static_cast<double>(k_i + 1) - g;
      if (std::fabs(rem_lo) <= tol || std::fabs(rem_hi) <= tol) {
        if (is_exact_grid_multiple(g, dk, k_i)) {
          Av[m] = 1.0;
          Bv[m] = Cv[m] = Dv[m] = 0.0;
        }
      }
    }
  }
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

inline void pack_ray_chunk(const double *__restrict__ thetas_h_ri,
                           size_t ch_stride, size_t ray_off, int64_t nx,
                           int64_t l0, int64_t cnb,
                           double *__restrict__ pair_in) noexcept {
  for (int iq = 0; iq < kVdwNqs; ++iq) {
    const double *__restrict__ src =
        thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
    for (int64_t m = 0; m < cnb; ++m) {
      double *__restrict__ dst = pair_in + static_cast<size_t>(m) * (4U * kVdwNqs);
      const size_t p1 = static_cast<size_t>(l0 + m) * 2U;
      const size_t p2 = static_cast<size_t>(nx - l0 - m) * 2U;
      dst[iq] = src[p1];
      dst[kVdwNqs + iq] = src[p1 + 1U];
      dst[2 * kVdwNqs + iq] = src[p2];
      dst[3 * kVdwNqs + iq] = src[p2 + 1U];
    }
  }
}

inline void unpack_ray_chunk(double *__restrict__ thetas_h_ri, size_t ch_stride,
                             size_t ray_off, int64_t nx, int64_t l0,
                             int64_t cnb,
                             const double *__restrict__ pair_out) noexcept {
  for (int iq = 0; iq < kVdwNqs; ++iq) {
    double *__restrict__ dst =
        thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
    for (int64_t m = 0; m < cnb; ++m) {
      const double *__restrict__ src =
          pair_out + static_cast<size_t>(m) * (4U * kVdwNqs);
      const size_t p1 = static_cast<size_t>(l0 + m) * 2U;
      const size_t p2 = static_cast<size_t>(nx - l0 - m) * 2U;
      dst[p1] = src[iq];
      dst[p1 + 1U] = src[kVdwNqs + iq];
      dst[p2] = src[2 * kVdwNqs + iq];
      dst[p2 + 1U] = src[3 * kVdwNqs + iq];
    }
  }
}

inline void pack_ray_ends(const double *__restrict__ thetas_h_ri,
                          size_t ch_stride, size_t ray_off, bool even_nx,
                          int64_t nx_half, double *__restrict__ t0_in,
                          double *__restrict__ tnyq_in) noexcept {
  for (int iq = 0; iq < kVdwNqs; ++iq) {
    const double *__restrict__ src =
        thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
    t0_in[iq] = src[0];
    t0_in[kVdwNqs + iq] = src[1];
    if (even_nx) {
      const size_t pn = static_cast<size_t>(nx_half) * 2U;
      tnyq_in[iq] = src[pn];
      tnyq_in[kVdwNqs + iq] = src[pn + 1U];
    }
  }
}

inline void unpack_ray_ends(double *__restrict__ thetas_h_ri, size_t ch_stride,
                            size_t ray_off, bool even_nx, int64_t nx_half,
                            const double *__restrict__ t0_out,
                            const double *__restrict__ tnyq_out) noexcept {
  for (int iq = 0; iq < kVdwNqs; ++iq) {
    double *__restrict__ dst =
        thetas_h_ri + static_cast<size_t>(iq) * ch_stride + ray_off;
    dst[0] = t0_out[iq];
    dst[1] = t0_out[kVdwNqs + iq];
    if (even_nx) {
      const size_t pn = static_cast<size_t>(nx_half) * 2U;
      dst[pn] = tnyq_out[iq];
      dst[pn + 1U] = tnyq_out[kVdwNqs + iq];
    }
  }
}

} // namespace

extern "C" {

int32_t cp2k_hpc_vdw_get_persist_ws(void) {
  return g_vdw_persist_ws.get();
}

int32_t cp2k_hpc_vdw_get_persist_thetas(void) {
  if (!cp2k_hpc_vdw_get_persist_ws())
    return 0;
  return g_vdw_persist_thetas.get();
}

int32_t cp2k_hpc_vdw_get_batch(void) {
  if (!cp2k_hpc_vdw_get_persist_ws())
    return 1;
  int b = g_vdw_batch.load(std::memory_order_relaxed);
  if (b < 0) {
    const int req = cp2k::hpc::parse_env_int("CP2K_VDW_BATCH", 4);
    b = (req <= 1) ? 1 : ((req <= 2) ? 2 : 4);
    g_vdw_batch.store(b, std::memory_order_relaxed);
  }
  return b;
}

int cp2k_vdw_effective_batch(void) {
  return static_cast<int>(cp2k_hpc_vdw_get_batch());
}

#if defined(__FFTW3)
void *cp2k_vdw_get_k4_rpl_scratch(int32_t nthreads, int64_t n_plane,
                                   int64_t *plane_stride_out) {
  if (nthreads <= 0 || n_plane <= 0) {
    if (plane_stride_out)
      *plane_stride_out = 0;
    return nullptr;
  }
  const int64_t stride = ((n_plane + 7LL) / 8LL) * 8LL;
  if (plane_stride_out)
    *plane_stride_out = stride;
  const size_t need = static_cast<size_t>(2) *
                      static_cast<size_t>(nthreads) *
                      static_cast<size_t>(stride);
  static std::mutex mtx;
  static std::unique_ptr<double[], FftwRealDeleter> buf;
  static size_t cap = 0;
  std::lock_guard<std::mutex> lk(mtx);
  if (need > cap) {
    buf.reset(fftw_alloc_real(need));
    cap = buf ? need : 0;
  }
  return buf.get();
}
#endif

void cp2k_hpc_vdw_q0(int32_t n, double q_cut, double q_min, double Z_ab,
                      double epsr, const double *rho, const double *gx,
                      const double *gy, const double *gz, double *q0,
                      double *dq0_drho, double *dq0_dgradrho) {
  if (n <= 0)
    return;
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().vdw_q0_calls.fetch_add(1,
                                                     std::memory_order_relaxed);
  cp2k::vdw::vdw_q0(static_cast<int64_t>(n), q_cut, q_min, Z_ab, epsr, rho, gx,
                    gy, gz, q0, dq0_drho, dq0_dgradrho);
}

void cp2k_vdw_get_q0_vdw(int n, double q_cut, double q_min, double Z_ab,
                         double epsr, const double *total_rho, const double *gx,
                         const double *gy, const double *gz, double *q0,
                         double *dq0_drho, double *dq0_dgradrho) {
  cp2k_hpc_vdw_q0(static_cast<int32_t>(n), q_cut, q_min, Z_ab, epsr, total_rho,
                  gx, gy, gz, q0, dq0_drho, dq0_dgradrho);
}

void cp2k_hpc_vdw_q0_bin(int32_t n, int32_t nqs, int32_t compute_bw,
                          double q_cut, double q_min, double Z_ab, double epsr,
                          const double *q_mesh, const double *rho,
                          const double *gx, const double *gy, const double *gz,
                          double *q0, double *dq0_drho, double *dq0_dgradrho,
                          int8_t *bin8_fw, int8_t *bin8_bw) {
  if (n <= 0 || nqs < 2 || nqs > 128)
    return;
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().vdw_q0_calls.fetch_add(1,
                                                     std::memory_order_relaxed);
  cp2k::vdw::vdw_q0_bin(static_cast<int64_t>(n), nqs, compute_bw, q_cut, q_min,
                        Z_ab, epsr, q_mesh, rho, gx, gy, gz, q0, dq0_drho,
                        dq0_dgradrho, bin8_fw, bin8_bw);
}

void cp2k_vdw_spline_theta_plane(int n_plane, int nqs, int ch0,
                                 const double *q_mesh, const double *d2y_ch,
                                 const double *q0, const double *rho,
                                 const int *spline_bin, double *r_pl) {
  cp2k::vdw::vdw_spline_theta_plane(n_plane, nqs, ch0, q_mesh, d2y_ch, q0, rho,
                                    spline_bin, r_pl);
}

void cp2k_vdw_accum_pot_plane(int n_plane, int nqs, int ch0,
                              const double *q_mesh, const double *d2y_ch,
                              const double *q0, const double *dq0_drho,
                              const double *dq0_dgradrho, const int *spline_bin,
                              const double *u_pl, double *potential,
                              double *hpot) {
  cp2k::vdw::vdw_accum_pot_plane(n_plane, nqs, ch0, q_mesh, d2y_ch, q0,
                                   dq0_drho, dq0_dgradrho, spline_bin, u_pl,
                                   potential, hpot);
}

void cp2k_vdw_spline_theta_plane_b8(int n_plane, int nqs, int ch0,
                                    const double *q_mesh, const double *d2y_ch,
                                    const double *q0, const double *rho,
                                    const int8_t *bin8, double *r_pl) {
  cp2k::vdw::vdw_spline_theta_plane_b8(n_plane, nqs, ch0, q_mesh, d2y_ch, q0,
                                       rho, bin8, r_pl);
}

void cp2k_vdw_accum_pot_plane_b8(int n_plane, int nqs, int ch0,
                                 const double *q_mesh, const double *d2y_ch,
                                 const double *q0, const double *dq0_drho,
                                 const double *dq0_dgradrho, const int8_t *bin8,
                                 const double *u_pl, double *potential,
                                 double *hpot) {
  cp2k::vdw::vdw_accum_pot_plane_b8(n_plane, nqs, ch0, q_mesh, d2y_ch, q0,
                                      dq0_drho, dq0_dgradrho, bin8, u_pl,
                                      potential, hpot);
}

void cp2k_vdw_spline_theta_plane_k2(int n_plane, int nqs, int ch0,
                                    const double *q_mesh, const double *d2y_ch0,
                                    const double *d2y_ch1, const double *q0,
                                    const double *rho, const int8_t *bin8,
                                    double *r_pl0, double *r_pl1) {
  cp2k::vdw::vdw_spline_theta_plane_k2(n_plane, nqs, ch0, q_mesh, d2y_ch0,
                                       d2y_ch1, q0, rho, bin8, r_pl0, r_pl1);
}

void cp2k_vdw_accum_pot_plane_k2(int n_plane, int nqs, int ch0,
                                 const double *q_mesh, const double *d2y_ch0,
                                 const double *d2y_ch1, const double *q0,
                                 const double *dq0_drho,
                                 const double *dq0_dgradrho, const int8_t *bin8,
                                 const double *u_pl0, const double *u_pl1,
                                 double *potential, double *hpot) {
  cp2k::vdw::vdw_accum_pot_plane_k2(n_plane, nqs, ch0, q_mesh, d2y_ch0,
                                      d2y_ch1, q0, dq0_drho, dq0_dgradrho, bin8,
                                      u_pl0, u_pl1, potential, hpot);
}

void cp2k_vdw_spline_theta_plane_k4(int n_plane, int nqs, int ch0,
                                    const double *q_mesh, const double *d2y_ch0,
                                    const double *d2y_ch1,
                                    const double *d2y_ch2,
                                    const double *d2y_ch3, const double *q0,
                                    const double *rho, const int8_t *bin8,
                                    double *r_pl0, double *r_pl1,
                                    double *r_pl2, double *r_pl3) {
  cp2k::vdw::vdw_spline_theta_plane_k4(n_plane, nqs, ch0, q_mesh, d2y_ch0,
                                       d2y_ch1, d2y_ch2, d2y_ch3, q0, rho, bin8,
                                       r_pl0, r_pl1, r_pl2, r_pl3);
}

void cp2k_vdw_accum_pot_plane_k4(
    int n_plane, int nqs, int ch0, const double *q_mesh, const double *d2y_ch0,
    const double *d2y_ch1, const double *d2y_ch2, const double *d2y_ch3,
    const double *q0, const double *dq0_drho, const double *dq0_dgradrho,
    const int8_t *bin8, const double *u_pl0, const double *u_pl1,
    const double *u_pl2, const double *u_pl3, double *potential, double *hpot) {
  cp2k::vdw::vdw_accum_pot_plane_k4(n_plane, nqs, ch0, q_mesh, d2y_ch0,
                                    d2y_ch1, d2y_ch2, d2y_ch3, q0, dq0_drho,
                                    dq0_dgradrho, bin8, u_pl0, u_pl1, u_pl2,
                                    u_pl3, potential, hpot);
}

#if defined(__FFTW3)
void cp2k_vdw_x_fft_fw_chunk(int nx, int pitch_loc, int r0, int nb, void *plan,
                             const double *sbuf_h, double *g_2d,
                             double *scratch_a) {
  cp2k::vdw::vdw_x_fft_fw_chunk(nx, pitch_loc, r0, nb, plan, sbuf_h, g_2d,
                                scratch_a);
}

void cp2k_vdw_x_fft_bw_chunk(int nx, int pitch_loc, int r0, int nb, void *plan,
                             const double *g_2d, double *sbuf_h,
                             double *scratch_a, double *scratch_b) {
  cp2k::vdw::vdw_x_fft_bw_chunk(nx, pitch_loc, r0, nb, plan, g_2d, sbuf_h,
                                scratch_a, scratch_b);
}

void cp2k_vdw_x_fft_fw_chunk_pe(int nx, int pitch_loc, int r0, int nb,
                                int num_pe, const int *x_cnt, const int *x_off,
                                const int *rcount, const int *rdispl, int kc,
                                int k_ch, void *plan, const double *sbuf_h,
                                double *g_2d, double *scratch_a) {
  cp2k::vdw::vdw_x_fft_fw_chunk_pe(nx, pitch_loc, r0, nb, num_pe, x_cnt, x_off,
                                   rcount, rdispl, kc, k_ch, plan, sbuf_h, g_2d,
                                   scratch_a);
}

void cp2k_vdw_x_fft_bw_chunk_pe(int nx, int nray_loc, int pitch_loc, int r0,
                                int nb, int num_pe, const int *x_cnt,
                                const int *x_off, const int *rcount,
                                const int *rdispl, int kc, int k_ch, void *plan,
                                const double *g_2d, double *sbuf_h,
                                double *scratch_a, double *scratch_b) {
  cp2k::vdw::vdw_x_fft_bw_chunk_pe(nx, nray_loc, pitch_loc, r0, nb, num_pe,
                                   x_cnt, x_off, rcount, rdispl, kc, k_ch, plan,
                                   g_2d, sbuf_h, scratch_a, scratch_b);
}

void cp2k_vdw_x_fft_fw_chunk_pe_2ch(int nx, int pitch_loc, int r0, int nb,
                                    int num_pe, const int *x_cnt,
                                    const int *x_off, const int *rcount,
                                    const int *rdispl, void *plan,
                                    const double *sbuf_h, double *g_2d_0,
                                    double *g_2d_1, double *scratch_a) {
  cp2k::vdw::vdw_x_fft_fw_chunk_pe_2ch(nx, pitch_loc, r0, nb, num_pe, x_cnt,
                                       x_off, rcount, rdispl, plan, sbuf_h,
                                       g_2d_0, g_2d_1, scratch_a);
}

void cp2k_vdw_x_fft_bw_chunk_pe_2ch(int nx, int nray_loc, int pitch_loc, int r0,
                                    int nb, int num_pe, const int *x_cnt,
                                    const int *x_off, const int *rcount,
                                    const int *rdispl, void *plan,
                                    const double *g_2d_0, const double *g_2d_1,
                                    double *sbuf_h, double *scratch_a,
                                    double *scratch_b) {
  cp2k::vdw::vdw_x_fft_bw_chunk_pe_2ch(nx, nray_loc, pitch_loc, r0, nb, num_pe,
                                       x_cnt, x_off, rcount, rdispl, plan,
                                       g_2d_0, g_2d_1, sbuf_h, scratch_a,
                                       scratch_b);
}

void cp2k_vdw_x_fft_fw_chunk_contig(int nx, int pitch_loc, int r0, int nb,
                                    int kc, int k_ch, void *plan,
                                    const double *sbuf_h, double *g_2d,
                                    double *scratch_a) {
  cp2k::vdw::vdw_x_fft_fw_chunk_contig(nx, pitch_loc, r0, nb, kc, k_ch, plan,
                                       sbuf_h, g_2d, scratch_a);
}

void cp2k_vdw_x_fft_bw_chunk_contig(int nx, int nray_loc, int pitch_loc, int r0,
                                    int nb, int kc, int k_ch, void *plan,
                                    const double *g_2d, double *sbuf_h,
                                    double *scratch_a, double *scratch_b) {
  cp2k::vdw::vdw_x_fft_bw_chunk_contig(nx, nray_loc, pitch_loc, r0, nb, kc,
                                       k_ch, plan, g_2d, sbuf_h, scratch_a,
                                       scratch_b);
}
#endif

void cp2k_vdw_pack_rtile_plane(int num_pe, int ix0, int idir0, const int *nray_h,
                               const int *pitch_rt_h, const int *ray_off,
                               const int *sd3, const double *c_flat,
                               double *rr_h) {
  cp2k::vdw::vdw_pack_rtile_plane(num_pe, ix0, idir0, nray_h, pitch_rt_h,
                                  ray_off, sd3, c_flat, rr_h);
}

void cp2k_vdw_unpack_plane(int num_pe, int ix0, const int *nray_h,
                           const int *pitch_h, const int *ray_off,
                           const int *sdispl, const double *rr_h,
                           double *c_flat) {
  cp2k::vdw::vdw_unpack_plane(num_pe, ix0, nray_h, pitch_h, ray_off, sdispl,
                              rr_h, c_flat);
}

void cp2k_vdw_pack_plane_2ch(int num_pe, int ix0, int k_ch, const int *nray_h,
                             const int *pitch_h, const int *ray_off,
                             const int *scount, const int *sdispl,
                             const double *c_flat, double *rr_h) {
  cp2k::vdw::vdw_pack_plane_2ch(num_pe, ix0, k_ch, nray_h, pitch_h, ray_off,
                                scount, sdispl, c_flat, rr_h);
}

void cp2k_vdw_unpack_plane_2ch(int num_pe, int ix0, int k_ch, const int *nray_h,
                               const int *pitch_h, const int *ray_off,
                               const int *scount, const int *sdispl,
                               const double *rr_h, double *c_flat) {
  cp2k::vdw::vdw_unpack_plane_2ch(num_pe, ix0, k_ch, nray_h, pitch_h, ray_off,
                                  scount, sdispl, rr_h, c_flat);
}

void cp2k_vdw_pack_plane_contig(int num_pe, int ix0, int kc, int k_ch,
                                  const int *nray_h, const int *pitch_h,
                                  const int *ray_off, const int *sdispl,
                                  const double *c_flat, double *rr_h) {
  cp2k::vdw::vdw_pack_plane_contig(num_pe, ix0, kc, k_ch, nray_h, pitch_h,
                                   ray_off, sdispl, c_flat, rr_h);
}

void cp2k_vdw_unpack_plane_contig(int num_pe, int ix0, int kc, int k_ch,
                                    const int *nray_h, const int *pitch_h,
                                    const int *ray_off, const int *sdispl,
                                    const double *rr_h, double *c_flat) {
  cp2k::vdw::vdw_unpack_plane_contig(num_pe, ix0, kc, k_ch, nray_h, pitch_h,
                                     ray_off, sdispl, rr_h, c_flat);
}

void cp2k_vdw_transpose_xyz_to_zyx(int nx_loc, int ny, int nz,
                                   const double *src_xyz, double *dst_zyx) {
  cp2k::vdw::vdw_transpose_xyz_to_zyx(nx_loc, ny, nz, src_xyz, dst_zyx);
}

void cp2k_vdw_transpose_xyz_sum2_to_zyx(int nx_loc, int ny, int nz,
                                        const double *src1_xyz,
                                        const double *src2_xyz,
                                        double *dst_zyx) {
  cp2k::vdw::vdw_transpose_xyz_sum2_to_zyx(nx_loc, ny, nz, src1_xyz, src2_xyz,
                                           dst_zyx);
}

void cp2k_vdw_transpose_xyz_add_to_zyx(int nx_loc, int ny, int nz,
                                       const double *src_xyz, double *dst_zyx) {
  cp2k::vdw::vdw_transpose_xyz_add_to_zyx(nx_loc, ny, nz, src_xyz, dst_zyx);
}

void cp2k_vdw_transpose_zyx_add_to_xyz(int nx_loc, int ny, int nz,
                                       const double *src_zyx, double *dst_xyz) {
  cp2k::vdw::vdw_transpose_zyx_add_to_xyz(nx_loc, ny, nz, src_zyx, dst_xyz);
}

void cp2k_vdw_transpose_xyz3_to_zyx3(int nx_loc, int ny, int nz,
                                       const double *src0_xyz,
                                       const double *src1_xyz,
                                       const double *src2_xyz,
                                       double *dst0_zyx, double *dst1_zyx,
                                       double *dst2_zyx) {
  cp2k::vdw::vdw_transpose_xyz3_to_zyx3(nx_loc, ny, nz, src0_xyz, src1_xyz,
                                        src2_xyz, dst0_zyx, dst1_zyx, dst2_zyx);
}

void cp2k_vdw_transpose_zyx2_add_to_xyz(int nx_loc, int ny, int nz,
                                        const double *src0_zyx,
                                        const double *src1_zyx,
                                        double *dst0_xyz, double *dst1_xyz) {
  cp2k::vdw::vdw_transpose_zyx2_add_to_xyz(nx_loc, ny, nz, src0_zyx, src1_zyx,
                                           dst0_xyz, dst1_xyz);
}

void cp2k_vdw_add_out_plane(int n, const double *a, const double *b,
                            double *out) {
  cp2k::vdw::vdw_add_out_plane(n, a, b, out);
}

void cp2k_vdw_add_inplace_plane(int n, double *out, const double *src) {
  cp2k::vdw::vdw_add_inplace_plane(n, out, src);
}

void cp2k_vdw_mul_plane(int n, const double *a, const double *b, double *out) {
  cp2k::vdw::vdw_mul_plane(n, a, b, out);
}

void cp2k_vdw_fma_plane(int64_t n, const double *hpot, const double *drho,
                        const double *flux, double *out) {
  cp2k::vdw::vdw_fma_plane(n, hpot, drho, flux, out);
}

void cp2k_vdw_matvec_b2(int nqs, const double *kernel, const double *t1_re,
                        const double *t1_im, const double *t2_re,
                        const double *t2_im, double *u1_re, double *u1_im,
                        double *u2_re, double *u2_im) {
  cp2k::vdw::vdw_matvec_b2(nqs, kernel, t1_re, t1_im, t2_re, t2_im, u1_re,
                           u1_im, u2_re, u2_im);
}

void cp2k_vdw_matvec_b1(int nqs, const double *kernel, const double *t_re,
                        const double *t_im, double *u_re, double *u_im) {
  cp2k::vdw::vdw_matvec_b1(nqs, kernel, t_re, t_im, u_re, u_im);
}

void cp2k_vdw_interp_kernel(int n, double a, double b, double c, double d,
                            const double *k_lo, const double *k_hi,
                            const double *d2_lo, const double *d2_hi,
                            double *out) {
  cp2k::vdw::vdw_interp_kernel(n, a, b, c, d, k_lo, k_hi, d2_lo, d2_hi, out);
}

void cp2k_hpc_vdw_rtile_fw_gather(int32_t nx, int32_t nrt, int32_t it,
                                   int32_t bcur, int32_t r_tile,
                                   const double *__restrict__ sbuf_ri,
                                   double *__restrict__ tmp_a_ri) {
  if (nx <= 0 || nrt <= 0 || it < 0 || it >= nrt || bcur <= 0 || r_tile <= 0)
    return;
  const size_t ch_stride =
      static_cast<size_t>(nrt) * static_cast<size_t>(r_tile) * 2U;
  const size_t x_stride = static_cast<size_t>(bcur) * ch_stride;
  const size_t tile_off =
      static_cast<size_t>(it) * static_cast<size_t>(r_tile) * 2U;
  for (int32_t c = 0; c < bcur; ++c) {
    const double *__restrict__ s_c = sbuf_ri + c * ch_stride + tile_off;
    double *__restrict__ t_c =
        tmp_a_ri + static_cast<size_t>(c) * static_cast<size_t>(r_tile) *
                       static_cast<size_t>(nx) * 2U;
    for (int32_t ix = 0; ix < nx; ++ix) {
      const double *__restrict__ src = s_c + ix * x_stride;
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

size_t cp2k_hpc_vdw_energy_half_workspace_bytes(int64_t nx, int64_t nqs,
                                                 int32_t nthreads) {
  if (nx <= 0 || nqs != kVdwNqs || nthreads <= 0)
    return 0;
  /* Per thread: pair_in + pair_out, each max(l_half, 1) * 4 * nqs doubles. */
  const size_t l_half = static_cast<size_t>(std::max<int64_t>((nx - 1) / 2, 1));
  size_t elems = 0, bytes = 0;
  if (__builtin_mul_overflow(l_half, 2U * 4U * static_cast<size_t>(nqs),
                             &elems) ||
      __builtin_mul_overflow(elems, static_cast<size_t>(nthreads), &elems) ||
      __builtin_mul_overflow(elems, sizeof(double), &bytes))
    return 0;
  return bytes;
}

int32_t cp2k_hpc_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2, double *thetas_h_ri,
    double *workspace, int64_t workspace_elems, double *e_acc_out) {
  constexpr int64_t kMaxKtabPacked = 65536;
  if (nqs != kVdwNqs || nr_points < 1 || nr_points >= kMaxKtabPacked ||
      nx <= 0 || ny <= 0 || nz <= 0 || nz_h <= 0 || nray_alloc < nray_loc)
    return 1;
  /* Caller-owned workspace sized for the current OpenMP team; validated before
   * thetas_h_ri is touched, so a failed call leaves every input unchanged. */
  const int nthr = std::max(cp2k::hpc::omp_max_threads(), 1);
  const size_t ws_bytes =
      cp2k_hpc_vdw_energy_half_workspace_bytes(nx, nqs, nthr);
  if (workspace == nullptr || ws_bytes == 0 || workspace_elems < 0 ||
      static_cast<size_t>(workspace_elems) < ws_bytes / sizeof(double))
    return 3;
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
  const size_t k_plane = static_cast<size_t>(kVdwNqs) * kVdwNqs;

  const size_t pair_elems =
      static_cast<size_t>(std::max<int64_t>(l_half, 1)) * 4U * kVdwNqs;

  double e_acc = 0.0;
  int32_t err_flag = 0;

#if defined(_OPENMP)
#pragma omp parallel default(none) num_threads(nthr)                           \
    shared(nx, ny, nz_h, nray_loc, ray_off_loc, nr_points, dk, inv_dk, dk2_6,  \
               nr_points_dk, b2_0, b2_1, b2_2, inv_N, energy_only, kernel,     \
               d2phi_dk2, thetas_h_ri, even_nx, even_nz, l_half, ny_half,      \
               nz_half, nx_half, ch_stride, k_plane, pair_elems, workspace)    \
    reduction(+ : e_acc) reduction(| : err_flag)
#endif
  {
    const int tid = cp2k::hpc::omp_thread_num();
    double *pair_in = workspace + static_cast<size_t>(tid) * 2U * pair_elems;
    double *pair_out = energy_only ? nullptr : (pair_in + pair_elems);

    alignas(64) int64_t k_idx[kVdwPilotBatch];
    alignas(64) double Av[kVdwPilotBatch], Bv[kVdwPilotBatch],
        Cv[kVdwPilotBatch], Dv[kVdwPilotBatch];
    alignas(64) double t0_in[2 * kVdwNqs], t0_out[2 * kVdwNqs];
    alignas(64) double tnyq_in[2 * kVdwNqs], tnyq_out[2 * kVdwNqs];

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
      pack_ray_ends(thetas_h_ri, ch_stride, ray_off, even_nx, nx_half, t0_in,
                    tnyq_in);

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
                     ? cp2k::vdw::vdw_kernel_b1_full(
                           K0, K0 + k_plane, D0, D0 + k_plane, t0_in, t0_out, A,
                           B, C, D, inv_N)
                     : cp2k::vdw::vdw_kernel_b1_eo(
                           K0, K0 + k_plane, D0, D0 + k_plane, t0_in, A, B, C,
                           D);
      }

      /* 2. Paired modes l = 1..l_half in L1D-hot 64-mode chunks (<=40 KB) */
      constexpr int64_t kRayChunk = 64;
      for (int64_t c0 = 1; c0 <= l_half; c0 += kRayChunk) {
        const int64_t cnb = (l_half - c0 + 1 < kRayChunk) ? (l_half - c0 + 1)
                                                          : kRayChunk;
        pack_ray_chunk(thetas_h_ri, ch_stride, ray_off, nx, c0, cnb, pair_in);
        for (int64_t loff = 0; loff < cnb; loff += kVdwPilotBatch) {
          const int64_t l0 = c0 + loff;
          const int64_t nb =
              (cnb - loff < kVdwPilotBatch) ? (cnb - loff) : kVdwPilotBatch;
          local_err = compute_spline_weights_vec16(
              l0, nb, b2_0, g2_yz, dk, inv_dk, dk2_6, nr_points_dk, nr_points,
              k_idx, Av, Bv, Cv, Dv);
          if (local_err != 0)
            break;
          const size_t batch_off = static_cast<size_t>(loff) * (4U * kVdwNqs);
          e_ray += (!energy_only)
                       ? cp2k::vdw::vdw_batch_b2_full(
                             kernel, d2phi_dk2, k_idx, Av, Bv, Cv, Dv,
                             pair_in + batch_off, pair_out + batch_off, nb,
                             inv_N)
                       : cp2k::vdw::vdw_batch_b2_eo(
                             kernel, d2phi_dk2, k_idx, Av, Bv, Cv, Dv,
                             pair_in + batch_off, nb);
        }
        if (local_err != 0)
          break;
        if (!energy_only) {
          unpack_ray_chunk(thetas_h_ri, ch_stride, ray_off, nx, c0, cnb,
                           pair_out);
        }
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
        e_ray += (!energy_only)
                     ? cp2k::vdw::vdw_kernel_b1_full(
                           K0, K0 + k_plane, D0, D0 + k_plane, tnyq_in,
                           tnyq_out, A, B, C, D, inv_N)
                     : cp2k::vdw::vdw_kernel_b1_eo(
                           K0, K0 + k_plane, D0, D0 + k_plane, tnyq_in, A, B, C,
                           D);
      }

      e_acc += w * e_ray;

      if (!energy_only) {
        unpack_ray_ends(thetas_h_ri, ch_stride, ray_off, even_nx, nx_half,
                        t0_out, tnyq_out);
      }
    }
    err_flag |= local_err;
  }

  if (err_flag != 0)
    return err_flag;
  *e_acc_out = e_acc;
  return 0;
}

void cp2k_hpc_vdw_div_hpot_accum_tile(int32_t nx, int32_t ny, int32_t nz_h,
                                       int32_t r_tile, int32_t rcur,
                                       int32_t ir0, int32_t ray_off_self,
                                       int32_t nyq_x, int32_t nyq_y,
                                       int32_t nyq_z, const double *b_vec,
                                       double inv_N, const double *tb_ri,
                                       double *div_h_ri) {
  if (nx <= 0 || ny <= 0 || nz_h <= 0 || r_tile <= 0 || rcur <= 0 ||
      rcur > r_tile || ir0 < 0 || ray_off_self < 0 || !b_vec || !tb_ri ||
      !div_h_ri)
    return;
  const double b00 = b_vec[0] * inv_N, b10 = b_vec[1] * inv_N,
               b20 = b_vec[2] * inv_N;
  const double b01 = b_vec[3] * inv_N, b11 = b_vec[4] * inv_N,
               b21 = b_vec[5] * inv_N;
  const double b02 = b_vec[6] * inv_N, b12 = b_vec[7] * inv_N,
               b22 = b_vec[8] * inv_N;
  const int32_t half_y = (ny - 1) / 2;
  const size_t dir_stride =
      static_cast<size_t>(r_tile) * static_cast<size_t>(nx) * 2U;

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
    cp2k::vdw::vdw_div_hpot_ray(nx, nyq_x, c0, c1, c2, b00, b10, b20, t0, t1, t2,
                                dst);
  }
}

} // extern "C"
