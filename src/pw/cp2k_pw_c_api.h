/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  CP2K PW & Distributed FFT Production C ABI                                */
/*  - Runtime control: CP2K_MLIR_PW=0|1 (default 1 when compiled ON)          */
/*    Sub-toggles: CP2K_MLIR_PW_HALF=0|1, CP2K_MLIR_PW_RAY_XC=0|1,            */
/*                 CP2K_MLIR_PW_RSPW=0|1                                      */
/*  - Cache-local plane-by-plane 2x1D R2C/C2R & C2C via FFTW3 + SIMD          */
/*  - Half-Z Hermitian MPI/X-FFT reduction on HALFSPACE & paired FULLSPACE    */
/*  - Fused ray-space XC gradient/divergence invoking AOT MLIR pw_kernels     */
/*  - Zero-alloc persistent workspaces; MPI-agnostic (Fortran executes MPI)   */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_PW_C_API_H
#define CP2K_PW_C_API_H

#include <stdint.h>

/* Data layout, aliasing & ownership contract (plain-old-data FP64/int32):
 *  - r3d/c3d: the rank's local x-slab of CP2K's XYZ pw array, Fortran
 *    column-major, x fastest: off = ix_loc + nx_loc*(iy + ny*iz); c3d holds
 *    interleaved (re, im) pairs at 2*off.
 *  - pw_c1d / rho_g*: ngpts complex coefficients as interleaved (re, im) FP64
 *    in the order of g_hat, which is [ngpts][3] int32 Miller indices (l, m, n),
 *    possibly negative. gidx is 1-based into that order.
 *  - yzp: [np][max_nray][2] 1-based (iy, iz) ray coordinates per rank; nyzray,
 *    x_start, x_cnt: [np]. Half-Z plans keep only rays with iz < nz/2 + 1.
 *  - Ownership: plan handles, FFTW plans, ray maps and scratch live in the
 *    plan registry until cp2k_mlir_pw_plan_release / cp2k_mlir_pw_finalize.
 *    Buffers/count arrays from cp2k_mlir_pw_acquire_mpi_bufs are borrowed and
 *    valid only until cp2k_mlir_pw_release_mpi_bufs. Caller arrays are never
 *    retained beyond the call.
 *  - Aliasing: distinct array arguments of one call must not overlap, except
 *    where an argument is updated in place (y in axpy, dst in *_add/_accum). */

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Cleanup
 * ============================================================================
 */
/* Release all cached FFTW plans, ray maps, and persistent workspaces. */
void cp2k_mlir_pw_finalize(void);

/* ============================================================================
 * 2. Persistent Distributed Plane-FFT Plan Handle (opaque int32 handle >= 0)
 * ============================================================================
 */
int32_t cp2k_mlir_pw_plan_ensure(
    int32_t grid_id, int32_t nx, int32_t ny, int32_t nz, int32_t nx_loc,
    int32_t np, int32_t my_pos, int32_t max_nray, const int32_t *yzp,
    const int32_t *nyzray, const int32_t *x_start, const int32_t *x_cnt,
    int32_t grid_span, int32_t spherical, int32_t ngpts, const int32_t *g_hat,
    int32_t plan_style, int32_t want_half, int32_t *out_is_half);

void cp2k_mlir_pw_plan_release(int32_t handle);

int32_t cp2k_mlir_pw_acquire_mpi_bufs(
    int32_t handle, int32_t use_half, int32_t need_yz, void **rr_buf,
    int64_t *rr_len, void **sb_buf, int64_t *sb_len, const int32_t **fw_scount,
    const int32_t **fw_sdispl, const int32_t **fw_rcount,
    const int32_t **fw_rdispl, const int32_t **bw_scount,
    const int32_t **bw_sdispl, const int32_t **bw_rcount,
    const int32_t **bw_rdispl);
void cp2k_mlir_pw_release_mpi_bufs(int32_t handle);
void cp2k_mlir_pw_scratch_stats(int64_t *pool_rr_cap, int64_t *pool_sb_cap,
                                int64_t *pool_aux_cap, int32_t *pool_pinned,
                                int32_t *pinned_plans);

/* ============================================================================
 * 3. Distributed Real (r3d <-> c1d) 3D FFT Stages (True 2x1D R2C/C2R + Half-Z)
 * ============================================================================
 */
void cp2k_mlir_pw_r3d_yz_fw_pack(int32_t handle, const double *r3d);
void cp2k_mlir_pw_r3d_x_fw_gather(int32_t handle, double scale, double *pw_c1d);
void cp2k_mlir_pw_r3d_scatter_x_bw(int32_t handle, const double *pw_c1d);
void cp2k_mlir_pw_r3d_yz_bw_unpack(int32_t handle, double *r3d);
void cp2k_mlir_pw_r3d_x_fw_gather_gidx_add(int32_t handle, double scale,
                                           const int32_t *gidx,
                                           double *pw_c1d_fine);
void cp2k_mlir_pw_r3d_scatter_gidx_x_bw(int32_t handle,
                                        const double *pw_c1d_fine,
                                        const int32_t *gidx);
void cp2k_mlir_pw_r3d_yz_bw_unpack_scale(int32_t handle, double scale,
                                         double *r3d);

/* ============================================================================
 * 4. Distributed Complex (c3d <-> c1d) 3D FFT Stages (Cache-Local 2x1D C2C)
 * ============================================================================
 */
void cp2k_mlir_pw_c3d_yz_fw_pack(int32_t handle, const double *c3d);
void cp2k_mlir_pw_c3d_x_fw(int32_t handle, double *gin);
void cp2k_mlir_pw_c3d_x_bw(int32_t handle, const double *gin);
void cp2k_mlir_pw_c3d_yz_bw_unpack(int32_t handle, double *c3d);

/* ============================================================================
 * 5. Fused Ray-Space Spin-Paired XC Gradient & Divergence
 * ============================================================================
 */
void cp2k_mlir_pw_pair_yz_fw_pack(int32_t handle, const double *a,
                                  const double *b, double sa, double sb);
void cp2k_mlir_pw_pair_scaled_yz_fw_pack(int32_t handle, const double *a,
                                         const double *b, const double *scale_a,
                                         const double *scale_b, double sa,
                                         double sb);
void cp2k_mlir_pw_xc_div_post_yz_fw_pack(int32_t handle, int32_t is_first,
                                         int32_t has_tot, double drho_cutoff,
                                         double *da, const double *na,
                                         double *db, const double *nb,
                                         double *dt, const double *nt,
                                         const double *dra, const double *drb);
void cp2k_mlir_pw_ray_x_fw_store(int32_t handle, double scale);
void cp2k_mlir_pw_ray_derive_x_bw(int32_t handle, int32_t dir0, double b_dir,
                                  int32_t nyq);
void cp2k_mlir_pw_ray_x_fw_derive_accum(int32_t handle, int32_t dir0,
                                        double b_dir, int32_t nyq, double scale,
                                        int32_t accum);
void cp2k_mlir_pw_ray_x_bw_from_store(int32_t handle);
void cp2k_mlir_pw_pair_yz_bw_unpack(int32_t handle, double *a, double *b,
                                    int32_t add_mode);
int32_t cp2k_mlir_pw_pair_scatter_store(int32_t handle, const double *rho_g1,
                                        const double *rho_g2);

/* ============================================================================
 * 5b. Fused Ray-Space RKS XC Gradient & Divergence (Half-Z R2C/C2R)
 * ============================================================================
 */
void cp2k_mlir_pw_r3d_scatter_store(int32_t handle, const double *pw_c1d);
void cp2k_mlir_pw_ray_x_fw_store_rks(int32_t handle, double scale);
void cp2k_mlir_pw_ray_derive_x_bw_rks(int32_t handle, int32_t dir0,
                                      double b_dir, int32_t nyq);
void cp2k_mlir_pw_r3d_yz_bw_unpack_grad_norm(int32_t handle, double *dz,
                                             const double *dx, const double *dy,
                                             double *norm_drho, int32_t has_tot,
                                             double *tx, double *ty,
                                             double *tz);
void cp2k_mlir_pw_r3d_xc_div_post_yz_fw_pack(int32_t handle, int32_t is_first,
                                             double drho_cutoff, double *dt,
                                             const double *nt,
                                             const double *drho);
void cp2k_mlir_pw_ray_x_fw_derive_accum_rks(int32_t handle, int32_t dir0,
                                            double b_dir, int32_t nyq,
                                            double scale, int32_t accum);
void cp2k_mlir_pw_ray_x_bw_from_store_rks(int32_t handle);
void cp2k_mlir_pw_r3d_yz_bw_unpack_add(int32_t handle, double *r3d);

/* Fast single-pass AXPY (y = beta*y + alpha*x) & prefetched gidx c1d AXPY */
void cp2k_mlir_pw_axpy_f64(int64_t n, double alpha, double beta,
                           const double *x, double *y);
void cp2k_mlir_pw_axpy_c1d_gidx(int64_t ng, double alpha, int32_t mode,
                                const int32_t *gidx, const double *src,
                                double *dst);

/* ============================================================================
 * 6. G-Space Derivatives & Portable Elementwise Helpers
 * ============================================================================
 */
/* Portable OpenMP elementwise helpers (no MLIR payload, no 2^28 chunking).
 * Complex buffers are interleaved (re, im) FP64 pairs of length 2*n; inputs and
 * outputs must not overlap. Element i of a real array pairs with complex i. */
void cp2k_pw_r2c_dp(int64_t n, const double *src, double *dst);
void cp2k_pw_c2r_dp(int64_t n, const double *src, double *dst);
void cp2k_pw_pack_pair_dp(int64_t n, const double *a, const double *b,
                          double sa, double sb, double *dst);
void cp2k_pw_pack_pair_scaled_dp(int64_t n, const double *a, const double *b,
                                 const double *scale_a, const double *scale_b,
                                 double sa, double sb, double *dst);
void cp2k_pw_unpack_pair_dp(int64_t n, const double *src, double *a, double *b,
                            int32_t add_mode);
void cp2k_pw_ig_mul_ortho_dp(int64_t ng, const double *g_nyq,
                             const double *z_in, double *z_out, int32_t accum);

void cp2k_mlir_pw_derive_gvec(int64_t ng, const double *g_vec,
                              const double *z_in, double *z_out, double alpha,
                              int32_t accum);
void cp2k_mlir_pw_derive_strided(int64_t ng, int32_t dir0, const double *g3,
                                 const double *z_in, double *z_out,
                                 double alpha, int32_t accum);

/* ============================================================================
 * 7. 3D Box & Halo Kernels for RS <-> PW Transfers
 * ============================================================================
 */
void cp2k_mlir_pack_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s,
                              int32_t x0, int32_t y0, int32_t z0, int32_t bx,
                              int32_t by, int32_t bz, double *dst);
void cp2k_mlir_unpack_3d_box_dp(const double *src, double *dst, int32_t nx_d,
                                int32_t ny_d, int32_t x0, int32_t y0,
                                int32_t z0, int32_t bx, int32_t by, int32_t bz);
void cp2k_mlir_unpack_add_3d_box_dp(const double *src, double *dst,
                                    int32_t nx_d, int32_t ny_d, int32_t x0,
                                    int32_t y0, int32_t z0, int32_t bx,
                                    int32_t by, int32_t bz);
void cp2k_mlir_copy_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s,
                              int32_t sx0, int32_t sy0, int32_t sz0,
                              double *dst, int32_t nx_d, int32_t ny_d,
                              int32_t dx0, int32_t dy0, int32_t dz0, int32_t bx,
                              int32_t by, int32_t bz);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_PW_C_API_H */
