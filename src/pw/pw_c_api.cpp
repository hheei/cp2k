/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Thin C ABI Adapter for CP2K PW & Distributed FFT Subsystem                */
/*----------------------------------------------------------------------------*/
#include "../common/cp2k_hpc_runtime.hpp"
#include "cp2k_pw_c_api.h"
#include "pw_fft_exec.hpp"
#include "pw_fft_plan.hpp"
#include "pw_ops.hpp"

extern "C" {

#if defined(__FFTW3)

void cp2k_mlir_pw_finalize(void) {
  cp2k::pw::PwPlanRegistry::instance().clear();
}

int32_t cp2k_mlir_pw_plan_ensure(
    int32_t grid_id, int32_t nx, int32_t ny, int32_t nz, int32_t nx_loc,
    int32_t np, int32_t my_pos, int32_t max_nray, const int32_t *yzp,
    const int32_t *nyzray, const int32_t *x_start, const int32_t *x_cnt,
    int32_t grid_span, int32_t spherical, int32_t ngpts, const int32_t *g_hat,
    int32_t plan_style, int32_t want_half, int32_t *out_is_half) {
  return cp2k::pw::PwPlanRegistry::instance().ensure_plan(
      grid_id, nx, ny, nz, nx_loc, np, my_pos, max_nray, yzp, nyzray, x_start,
      x_cnt, grid_span, spherical, ngpts, g_hat, plan_style, want_half,
      out_is_half);
}

void cp2k_mlir_pw_plan_release(int32_t handle) {
  cp2k::pw::PwPlanRegistry::instance().release_plan(handle);
}

int32_t cp2k_mlir_pw_acquire_mpi_bufs(
    int32_t handle, int32_t use_half, int32_t need_yz, void **rr_buf,
    int64_t *rr_len, void **sb_buf, int64_t *sb_len, const int32_t **fw_scount,
    const int32_t **fw_sdispl, const int32_t **fw_rcount,
    const int32_t **fw_rdispl, const int32_t **bw_scount,
    const int32_t **bw_sdispl, const int32_t **bw_rcount,
    const int32_t **bw_rdispl) {
  return cp2k::pw::PwPlanRegistry::instance().acquire_mpi_bufs(
      handle, use_half, need_yz, rr_buf, rr_len, sb_buf, sb_len, fw_scount,
      fw_sdispl, fw_rcount, fw_rdispl, bw_scount, bw_sdispl, bw_rcount,
      bw_rdispl);
}

void cp2k_mlir_pw_release_mpi_bufs(int32_t handle) {
  cp2k::pw::PwPlanRegistry::instance().release_mpi_bufs(handle);
}

void cp2k_mlir_pw_scratch_stats(int64_t *pool_rr_cap, int64_t *pool_sb_cap,
                                int64_t *pool_aux_cap, int32_t *pool_pinned,
                                int32_t *pinned_plans) {
  cp2k::pw::PwPlanRegistry::instance().get_scratch_stats(
      pool_rr_cap, pool_sb_cap, pool_aux_cap, pool_pinned, pinned_plans);
}

void cp2k_mlir_pw_r3d_yz_fw_pack(int32_t handle, const double *r3d) {
  auto &plan = cp2k::pw::PwPlanRegistry::instance().get(handle);
  if (cp2k::hpc::diag_enabled()) {
    if (plan.is_half)
      cp2k::hpc::runtime_diag().pw_half_calls.fetch_add(
          1, std::memory_order_relaxed);
    else
      cp2k::hpc::runtime_diag().pw_full_calls.fetch_add(
          1, std::memory_order_relaxed);
  }
  cp2k::pw::r3d_yz_fw_pack(plan, r3d);
}

void cp2k_mlir_pw_r3d_x_fw_gather(int32_t handle, double scale,
                                  double *pw_c1d) {
  cp2k::pw::r3d_x_fw_gather(cp2k::pw::PwPlanRegistry::instance().get(handle),
                            scale, pw_c1d);
}

void cp2k_mlir_pw_r3d_scatter_x_bw(int32_t handle, const double *pw_c1d) {
  cp2k::pw::r3d_scatter_x_bw(cp2k::pw::PwPlanRegistry::instance().get(handle),
                             pw_c1d);
}

void cp2k_mlir_pw_r3d_yz_bw_unpack(int32_t handle, double *r3d) {
  cp2k::pw::r3d_yz_bw_unpack(cp2k::pw::PwPlanRegistry::instance().get(handle),
                             r3d);
}

void cp2k_mlir_pw_r3d_x_fw_gather_gidx_add(int32_t handle, double scale,
                                           const int32_t *gidx,
                                           double *pw_c1d_fine) {
  cp2k::pw::r3d_x_fw_gather_gidx_add(
      cp2k::pw::PwPlanRegistry::instance().get(handle), scale, gidx,
      pw_c1d_fine);
}

void cp2k_mlir_pw_r3d_scatter_gidx_x_bw(int32_t handle,
                                        const double *pw_c1d_fine,
                                        const int32_t *gidx) {
  cp2k::pw::r3d_scatter_gidx_x_bw(
      cp2k::pw::PwPlanRegistry::instance().get(handle), pw_c1d_fine, gidx);
}

void cp2k_mlir_pw_r3d_yz_bw_unpack_scale(int32_t handle, double scale,
                                         double *r3d) {
  cp2k::pw::r3d_yz_bw_unpack_scale(
      cp2k::pw::PwPlanRegistry::instance().get(handle), scale, r3d);
}

void cp2k_mlir_pw_c3d_yz_fw_pack(int32_t handle, const double *c3d) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().pw_full_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  cp2k::pw::c3d_yz_fw_pack(cp2k::pw::PwPlanRegistry::instance().get(handle),
                           c3d);
}

void cp2k_mlir_pw_c3d_x_fw(int32_t handle, double *gin) {
  cp2k::pw::c3d_x_fw(cp2k::pw::PwPlanRegistry::instance().get(handle), gin);
}

void cp2k_mlir_pw_c3d_x_bw(int32_t handle, const double *gin) {
  cp2k::pw::c3d_x_bw(cp2k::pw::PwPlanRegistry::instance().get(handle), gin);
}

void cp2k_mlir_pw_c3d_yz_bw_unpack(int32_t handle, double *c3d) {
  cp2k::pw::c3d_yz_bw_unpack(cp2k::pw::PwPlanRegistry::instance().get(handle),
                             c3d);
}

void cp2k_mlir_pw_pair_yz_fw_pack(int32_t handle, const double *a,
                                  const double *b, double sa, double sb) {
  cp2k::pw::pair_yz_fw_pack(cp2k::pw::PwPlanRegistry::instance().get(handle), a,
                            b, sa, sb);
}

void cp2k_mlir_pw_pair_scaled_yz_fw_pack(int32_t handle, const double *a,
                                         const double *b, const double *scale_a,
                                         const double *scale_b, double sa,
                                         double sb) {
  cp2k::pw::pair_scaled_yz_fw_pack(
      cp2k::pw::PwPlanRegistry::instance().get(handle), a, b, scale_a, scale_b,
      sa, sb);
}

void cp2k_mlir_pw_xc_div_post_yz_fw_pack(int32_t handle, int32_t is_first,
                                         int32_t has_tot, double drho_cutoff,
                                         double *da, const double *na,
                                         double *db, const double *nb,
                                         double *dt, const double *nt,
                                         const double *dra, const double *drb) {
  cp2k::pw::xc_div_post_yz_fw_pack(
      cp2k::pw::PwPlanRegistry::instance().get(handle), is_first, has_tot,
      drho_cutoff, da, na, db, nb, dt, nt, dra, drb);
}

void cp2k_mlir_pw_ray_x_fw_store(int32_t handle, double scale) {
  cp2k::pw::ray_x_fw_store(cp2k::pw::PwPlanRegistry::instance().get(handle),
                           scale, false);
}

void cp2k_mlir_pw_ray_derive_x_bw(int32_t handle, int32_t dir0, double b_dir,
                                  int32_t nyq) {
  cp2k::pw::ray_derive_x_bw(cp2k::pw::PwPlanRegistry::instance().get(handle),
                            dir0, b_dir, nyq, false);
}

void cp2k_mlir_pw_ray_x_fw_derive_accum(int32_t handle, int32_t dir0,
                                        double b_dir, int32_t nyq, double scale,
                                        int32_t accum) {
  cp2k::pw::ray_x_fw_derive_accum(
      cp2k::pw::PwPlanRegistry::instance().get(handle), dir0, b_dir, nyq, scale,
      accum, false);
}

void cp2k_mlir_pw_ray_x_bw_from_store(int32_t handle) {
  cp2k::pw::ray_x_bw_from_store(
      cp2k::pw::PwPlanRegistry::instance().get(handle), false);
}

void cp2k_mlir_pw_pair_yz_bw_unpack(int32_t handle, double *a, double *b,
                                    int32_t add_mode) {
  cp2k::pw::pair_yz_bw_unpack(cp2k::pw::PwPlanRegistry::instance().get(handle),
                              a, b, add_mode);
}

int32_t cp2k_mlir_pw_pair_scatter_store(int32_t handle, const double *rho_g1,
                                        const double *rho_g2) {
  const int32_t ok = cp2k::pw::pair_scatter_store(
      cp2k::pw::PwPlanRegistry::instance().get(handle), rho_g1, rho_g2);
  if (ok && cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().pw_ray_xc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  return ok;
}

void cp2k_mlir_pw_r3d_scatter_store(int32_t handle, const double *pw_c1d) {
  cp2k::pw::r3d_scatter_store(cp2k::pw::PwPlanRegistry::instance().get(handle),
                              pw_c1d);
}

void cp2k_mlir_pw_ray_x_fw_store_rks(int32_t handle, double scale) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().pw_ray_xc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  cp2k::pw::ray_x_fw_store(cp2k::pw::PwPlanRegistry::instance().get(handle),
                           scale, true);
}

void cp2k_mlir_pw_ray_derive_x_bw_rks(int32_t handle, int32_t dir0,
                                      double b_dir, int32_t nyq) {
  cp2k::pw::ray_derive_x_bw(cp2k::pw::PwPlanRegistry::instance().get(handle),
                            dir0, b_dir, nyq, true);
}

void cp2k_mlir_pw_r3d_yz_bw_unpack_grad_norm(int32_t handle, double *dz,
                                             const double *dx, const double *dy,
                                             double *norm_drho, int32_t has_tot,
                                             double *tx, double *ty,
                                             double *tz) {
  cp2k::pw::r3d_yz_bw_unpack_grad_norm(
      cp2k::pw::PwPlanRegistry::instance().get(handle), dz, dx, dy, norm_drho,
      has_tot, tx, ty, tz);
}

void cp2k_mlir_pw_r3d_xc_div_post_yz_fw_pack(int32_t handle, int32_t is_first,
                                             double drho_cutoff, double *dt,
                                             const double *nt,
                                             const double *drho) {
  cp2k::pw::r3d_xc_div_post_yz_fw_pack(
      cp2k::pw::PwPlanRegistry::instance().get(handle), is_first, drho_cutoff,
      dt, nt, drho);
}

void cp2k_mlir_pw_ray_x_fw_derive_accum_rks(int32_t handle, int32_t dir0,
                                            double b_dir, int32_t nyq,
                                            double scale, int32_t accum) {
  cp2k::pw::ray_x_fw_derive_accum(
      cp2k::pw::PwPlanRegistry::instance().get(handle), dir0, b_dir, nyq, scale,
      accum, true);
}

void cp2k_mlir_pw_ray_x_bw_from_store_rks(int32_t handle) {
  cp2k::pw::ray_x_bw_from_store(
      cp2k::pw::PwPlanRegistry::instance().get(handle), true);
}

void cp2k_mlir_pw_r3d_yz_bw_unpack_add(int32_t handle, double *r3d) {
  cp2k::pw::r3d_yz_bw_unpack_add(
      cp2k::pw::PwPlanRegistry::instance().get(handle), r3d);
}

#else /* !__FFTW3 stubs */

void cp2k_mlir_pw_finalize(void) {}
int32_t cp2k_mlir_pw_plan_ensure(int32_t, int32_t, int32_t, int32_t, int32_t,
                                 int32_t, int32_t, int32_t, const int32_t *,
                                 const int32_t *, const int32_t *,
                                 const int32_t *, int32_t, int32_t, int32_t,
                                 const int32_t *, int32_t, int32_t,
                                 int32_t *out_is_half) {
  if (out_is_half)
    *out_is_half = 0;
  return -1;
}
void cp2k_mlir_pw_plan_release(int32_t) {}
int32_t cp2k_mlir_pw_acquire_mpi_bufs(
    int32_t, int32_t, int32_t, void **rr_buf, int64_t *rr_len, void **sb_buf,
    int64_t *sb_len, const int32_t **fw_scount, const int32_t **fw_sdispl,
    const int32_t **fw_rcount, const int32_t **fw_rdispl,
    const int32_t **bw_scount, const int32_t **bw_sdispl,
    const int32_t **bw_rcount, const int32_t **bw_rdispl) {
  if (rr_buf)
    *rr_buf = nullptr;
  if (rr_len)
    *rr_len = 0;
  if (sb_buf)
    *sb_buf = nullptr;
  if (sb_len)
    *sb_len = 0;
  if (fw_scount)
    *fw_scount = nullptr;
  if (fw_sdispl)
    *fw_sdispl = nullptr;
  if (fw_rcount)
    *fw_rcount = nullptr;
  if (fw_rdispl)
    *fw_rdispl = nullptr;
  if (bw_scount)
    *bw_scount = nullptr;
  if (bw_sdispl)
    *bw_sdispl = nullptr;
  if (bw_rcount)
    *bw_rcount = nullptr;
  if (bw_rdispl)
    *bw_rdispl = nullptr;
  return 0;
}
void cp2k_mlir_pw_release_mpi_bufs(int32_t) {}
void cp2k_mlir_pw_scratch_stats(int64_t *pool_rr_cap, int64_t *pool_sb_cap,
                                int64_t *pool_aux_cap, int32_t *pool_pinned,
                                int32_t *pinned_plans) {
  if (pool_rr_cap)
    *pool_rr_cap = 0;
  if (pool_sb_cap)
    *pool_sb_cap = 0;
  if (pool_aux_cap)
    *pool_aux_cap = 0;
  if (pool_pinned)
    *pool_pinned = 0;
  if (pinned_plans)
    *pinned_plans = 0;
}
void cp2k_mlir_pw_r3d_yz_fw_pack(int32_t, const double *) {}
void cp2k_mlir_pw_r3d_x_fw_gather(int32_t, double, double *) {}
void cp2k_mlir_pw_r3d_scatter_x_bw(int32_t, const double *) {}
void cp2k_mlir_pw_r3d_yz_bw_unpack(int32_t, double *) {}
void cp2k_mlir_pw_r3d_x_fw_gather_gidx_add(int32_t, double, const int32_t *,
                                           double *) {}
void cp2k_mlir_pw_r3d_scatter_gidx_x_bw(int32_t, const double *,
                                        const int32_t *) {}
void cp2k_mlir_pw_r3d_yz_bw_unpack_scale(int32_t, double, double *) {}
void cp2k_mlir_pw_c3d_yz_fw_pack(int32_t, const double *) {}
void cp2k_mlir_pw_c3d_x_fw(int32_t, double *) {}
void cp2k_mlir_pw_c3d_x_bw(int32_t, const double *) {}
void cp2k_mlir_pw_c3d_yz_bw_unpack(int32_t, double *) {}
void cp2k_mlir_pw_pair_yz_fw_pack(int32_t, const double *, const double *,
                                  double, double) {}
void cp2k_mlir_pw_pair_scaled_yz_fw_pack(int32_t, const double *,
                                         const double *, const double *,
                                         const double *, double, double) {}
void cp2k_mlir_pw_xc_div_post_yz_fw_pack(int32_t, int32_t, int32_t, double,
                                         double *, const double *, double *,
                                         const double *, double *,
                                         const double *, const double *,
                                         const double *) {}
void cp2k_mlir_pw_ray_x_fw_store(int32_t, double) {}
void cp2k_mlir_pw_ray_derive_x_bw(int32_t, int32_t, double, int32_t) {}
void cp2k_mlir_pw_ray_x_fw_derive_accum(int32_t, int32_t, double, int32_t,
                                        double, int32_t) {}
void cp2k_mlir_pw_ray_x_bw_from_store(int32_t) {}
void cp2k_mlir_pw_pair_yz_bw_unpack(int32_t, double *, double *, int32_t) {}
int32_t cp2k_mlir_pw_pair_scatter_store(int32_t, const double *,
                                        const double *) {
  return 0;
}
void cp2k_mlir_pw_r3d_scatter_store(int32_t, const double *) {}
void cp2k_mlir_pw_ray_x_fw_store_rks(int32_t, double) {}
void cp2k_mlir_pw_ray_derive_x_bw_rks(int32_t, int32_t, double, int32_t) {}
void cp2k_mlir_pw_r3d_yz_bw_unpack_grad_norm(int32_t, double *, const double *,
                                             const double *, double *, int32_t,
                                             double *, double *, double *) {}
void cp2k_mlir_pw_r3d_xc_div_post_yz_fw_pack(int32_t, int32_t, double, double *,
                                             const double *, const double *) {}
void cp2k_mlir_pw_ray_x_fw_derive_accum_rks(int32_t, int32_t, double, int32_t,
                                            double, int32_t) {}
void cp2k_mlir_pw_ray_x_bw_from_store_rks(int32_t) {}
void cp2k_mlir_pw_r3d_yz_bw_unpack_add(int32_t, double *) {}

#endif /* __FFTW3 */

/* Portable OpenMP elementwise real <-> interleaved-complex helpers. */
namespace {
constexpr int64_t kPwEltOmpMin = 4096;
} // namespace

void cp2k_pw_r2c_dp(int64_t n, const double *src, double *dst) {
  cp2k::hpc::parallel_range(n, kPwEltOmpMin, 0,
                            [&](int, int64_t lo, int64_t hi) {
                              const double *__restrict__ s = src;
                              double *__restrict__ d = dst;
                              for (int64_t i = lo; i < hi; ++i) {
                                d[2 * i] = s[i];
                                d[2 * i + 1] = 0.0;
                              }
                            });
}

void cp2k_pw_c2r_dp(int64_t n, const double *src, double *dst) {
  cp2k::hpc::parallel_range(n, kPwEltOmpMin, 0,
                            [&](int, int64_t lo, int64_t hi) {
                              const double *__restrict__ s = src;
                              double *__restrict__ d = dst;
                              for (int64_t i = lo; i < hi; ++i)
                                d[i] = s[2 * i];
                            });
}

void cp2k_pw_pack_pair_dp(int64_t n, const double *a, const double *b,
                          double sa, double sb, double *dst) {
  cp2k::hpc::parallel_range(n, kPwEltOmpMin, 0,
                            [&](int, int64_t lo, int64_t hi) {
                              const double *__restrict__ pa = a;
                              const double *__restrict__ pb = b;
                              double *__restrict__ d = dst;
                              for (int64_t i = lo; i < hi; ++i) {
                                d[2 * i] = sa * pa[i];
                                d[2 * i + 1] = sb * pb[i];
                              }
                            });
}

void cp2k_pw_pack_pair_scaled_dp(int64_t n, const double *a, const double *b,
                                 const double *scale_a, const double *scale_b,
                                 double sa, double sb, double *dst) {
  cp2k::hpc::parallel_range(n, kPwEltOmpMin, 0,
                            [&](int, int64_t lo, int64_t hi) {
                              const double *__restrict__ pa = a;
                              const double *__restrict__ pb = b;
                              const double *__restrict__ ka = scale_a;
                              const double *__restrict__ kb = scale_b;
                              double *__restrict__ d = dst;
                              for (int64_t i = lo; i < hi; ++i) {
                                d[2 * i] = sa * (ka[i] * pa[i]);
                                d[2 * i + 1] = sb * (kb[i] * pb[i]);
                              }
                            });
}

void cp2k_pw_unpack_pair_dp(int64_t n, const double *src, double *a, double *b,
                            int32_t add_mode) {
  cp2k::hpc::parallel_range(n, kPwEltOmpMin, 0,
                            [&](int, int64_t lo, int64_t hi) {
                              const double *__restrict__ s = src;
                              double *__restrict__ pa = a;
                              double *__restrict__ pb = b;
                              if (add_mode) {
                                for (int64_t i = lo; i < hi; ++i) {
                                  pa[i] += s[2 * i];
                                  pb[i] += s[2 * i + 1];
                                }
                              } else {
                                for (int64_t i = lo; i < hi; ++i) {
                                  pa[i] = s[2 * i];
                                  pb[i] = s[2 * i + 1];
                                }
                              }
                            });
}

void cp2k_pw_ig_mul_ortho_dp(int64_t ng, const double *g_nyq,
                             const double *z_in, double *z_out, int32_t accum) {
  cp2k::hpc::parallel_range(
      ng, kPwEltOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
        cp2k::pw::ig_mul<1>(hi - lo, g_nyq + lo, 1.0, z_in + 2 * lo,
                            z_out + 2 * lo, accum);
      });
}

void cp2k_mlir_pw_derive_gvec(int64_t ng, const double *g_vec,
                              const double *z_in, double *z_out, double alpha,
                              int32_t accum) {
  cp2k::pw::derive_gvec(ng, g_vec, z_in, z_out, alpha, accum);
}

void cp2k_mlir_pw_derive_strided(int64_t ng, int32_t dir0, const double *g3,
                                 const double *z_in, double *z_out,
                                 double alpha, int32_t accum) {
  cp2k::pw::derive_strided(ng, dir0, g3, z_in, z_out, alpha, accum);
}

void cp2k_mlir_pack_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s,
                              int32_t x0, int32_t y0, int32_t z0, int32_t bx,
                              int32_t by, int32_t bz, double *dst) {
  cp2k::pw::pack_3d_box_dp(src, nx_s, ny_s, x0, y0, z0, bx, by, bz, dst);
}

void cp2k_mlir_unpack_3d_box_dp(const double *src, double *dst, int32_t nx_d,
                                int32_t ny_d, int32_t x0, int32_t y0,
                                int32_t z0, int32_t bx, int32_t by,
                                int32_t bz) {
  cp2k::pw::unpack_3d_box_dp(src, dst, nx_d, ny_d, x0, y0, z0, bx, by, bz);
}

void cp2k_mlir_unpack_add_3d_box_dp(const double *src, double *dst,
                                    int32_t nx_d, int32_t ny_d, int32_t x0,
                                    int32_t y0, int32_t z0, int32_t bx,
                                    int32_t by, int32_t bz) {
  cp2k::pw::unpack_add_3d_box_dp(src, dst, nx_d, ny_d, x0, y0, z0, bx, by, bz);
}

void cp2k_mlir_copy_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s,
                              int32_t sx0, int32_t sy0, int32_t sz0,
                              double *dst, int32_t nx_d, int32_t ny_d,
                              int32_t dx0, int32_t dy0, int32_t dz0, int32_t bx,
                              int32_t by, int32_t bz) {
  cp2k::pw::copy_3d_box_dp(src, nx_s, ny_s, sx0, sy0, sz0, dst, nx_d, ny_d, dx0,
                           dy0, dz0, bx, by, bz);
}

void cp2k_mlir_pw_axpy_f64(int64_t n, double alpha, double beta,
                           const double *x, double *y) {
  cp2k::pw::pw_axpy_f64(n, alpha, beta, x, y);
}

void cp2k_mlir_pw_axpy_c1d_gidx(int64_t ng, double alpha, int32_t mode,
                                const int32_t *gidx, const double *src,
                                double *dst) {
  cp2k::pw::pw_axpy_c1d_gidx(ng, alpha, mode, gidx, src, dst);
}

} // extern "C"
