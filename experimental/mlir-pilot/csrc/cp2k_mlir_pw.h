/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 5 Distributed FFT / PW & RS<->PW C17 Engine      */
/*  - Runtime control: CP2K_MLIR_PW=0|1 (default 1 when compiled ON)          */
/*    Sub-toggles: CP2K_MLIR_PW_HALF=0|1, CP2K_MLIR_PW_RAY_XC=0|1,            */
/*                 CP2K_MLIR_PW_RSPW=0|1                                      */
/*  - Cache-local plane-by-plane 2x1D R2C/C2R & C2C via FFTW3 + AVX-512/AVX2  */
/*  - Half-Z Hermitian MPI/X-FFT reduction on HALFSPACE & paired NS-FULLSPACE */
/*  - Fused ray-space XC gradient/divergence invoking MLIR Schedule Library   */
/*  - Zero-alloc persistent workspaces; MPI-agnostic (Fortran executes MPI)   */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_MLIR_PW_H
#define CP2K_MLIR_PW_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Runtime Control & Cleanup
 * ============================================================================ */
int32_t cp2k_mlir_pw_is_enabled(void);
int32_t cp2k_mlir_pw_half_is_enabled(void);
int32_t cp2k_mlir_pw_ray_xc_is_enabled(void);
int32_t cp2k_mlir_pw_rspw_is_enabled(void);

/* Release all cached FFTW plans, ray maps, and persistent workspaces. */
void cp2k_mlir_pw_finalize(void);

/* ============================================================================
 * 2. Persistent Distributed Plane-FFT Plan Handle (opaque int32 handle >= 0)
 * ============================================================================ */
/* Create or fetch a cached plan for a distributed plane-decomposed PW grid.
 * Returns handle >= 0 on success, or -1 if unsupported (caller falls back).
 *
 * Parameters:
 *   grid_id     : unique pw_grid%id_nr (or synthetic positive ID in unit tests)
 *   nx, ny, nz  : global 3D FFT dimensions
 *   nx_loc      : local x-slab thickness on this rank
 *   np          : number of MPI ranks in rs_group
 *   my_pos      : 0-based rank in rs_group
 *   max_nray    : leading dim 2 of yzp(2, max_nray, 0:np-1)
 *   yzp         : Fortran (2, max_nray, 0:np-1) 1-based (iy1, iz1) ray coords
 *   nyzray      : Fortran (0:np-1) ray count per rank
 *   x_start     : 0-based x-slab start for each rank (0:np-1)
 *   x_cnt       : x-slab thickness for each rank (0:np-1)
 *   grid_span   : 211 = HALFSPACE, 212 = FULLSPACE
 *   spherical   : 1 if spherical cutoff, 0 otherwise
 *   ngpts       : local G-vector count SIZE(pw_grid%gsq)
 *   g_hat       : Fortran (3, ngpts) Miller indices (l, m, n)
 *   plan_style  : CP2K FFTW plan style (1=ESTIMATE, 2=MEASURE, 3=PATIENT, 4=EXHAUSTIVE)
 *   want_half   : 1 to allow half-Z MPI/X-FFT reduction when grid is conjugate-paired
 *   out_is_half : set to 1 if half-Z path is active for real transforms, else 0
 */
int32_t cp2k_mlir_pw_plan_ensure(
    int32_t grid_id, int32_t nx, int32_t ny, int32_t nz, int32_t nx_loc,
    int32_t np, int32_t my_pos, int32_t max_nray,
    const int32_t *yzp, const int32_t *nyzray,
    const int32_t *x_start, const int32_t *x_cnt,
    int32_t grid_span, int32_t spherical, int32_t ngpts, const int32_t *g_hat,
    int32_t plan_style, int32_t want_half, int32_t *out_is_half);

/* Query persistent MPI communication buffers and counts for a plan handle.
 * use_half = 1 selects half-Z real buffers/counts; 0 selects full complex.
 * Buffers are returned as raw pointers (complex<double> elements) and capacities.
 */
void cp2k_mlir_pw_get_mpi_bufs(
    int32_t handle, int32_t use_half,
    void **rr_buf, int64_t *rr_len,
    void **sb_buf, int64_t *sb_len,
    int32_t *fw_scount, int32_t *fw_sdispl,
    int32_t *fw_rcount, int32_t *fw_rdispl,
    int32_t *bw_scount, int32_t *bw_sdispl,
    int32_t *bw_rcount, int32_t *bw_rdispl);

/* ============================================================================
 * 3. Distributed Real (r3d <-> c1d) 3D FFT Stages (True 2x1D R2C/C2R + Half-Z)
 * ============================================================================ */
/* FW Stage 1: r3d(nx_loc, ny, nz) -> plane-local 2x1D R2C -> pack into rr_buf */
void cp2k_mlir_pw_r3d_yz_fw_pack(int32_t handle, const double *r3d);

/* FW Stage 3: sb_buf -> X-FFT (half or full) -> fused gather+scale into pw_c1d */
void cp2k_mlir_pw_r3d_x_fw_gather(int32_t handle, double scale,
                                  double *pw_c1d);

/* BW Stage 1: fused scatter (with exact Hermitian symmetrization on FULLSPACE)
 *             pw_c1d -> X-IFFT -> sb_buf */
void cp2k_mlir_pw_r3d_scatter_x_bw(int32_t handle, const double *pw_c1d);

/* BW Stage 3: unpack rr_buf -> plane-local 2x1D C2R -> r3d(nx_loc, ny, nz) */
void cp2k_mlir_pw_r3d_yz_bw_unpack(int32_t handle, double *r3d);

/* ============================================================================
 * 4. Distributed Complex (c3d <-> c1d) 3D FFT Stages (Cache-Local 2x1D C2C)
 * ============================================================================ */
/* FW Stage 1: c3d(nx_loc, ny, nz) -> plane-local 2x1D C2C -> pack into rr_buf */
void cp2k_mlir_pw_c3d_yz_fw_pack(int32_t handle, const double *c3d);

/* FW Stage 3: sb_buf -> adaptive X-FFT -> gin(nx, nyzray_self) */
void cp2k_mlir_pw_c3d_x_fw(int32_t handle, double *gin);

/* BW Stage 1: gin(nx, nyzray_self) -> adaptive X-IFFT -> sb_buf */
void cp2k_mlir_pw_c3d_x_bw(int32_t handle, const double *gin);

/* BW Stage 3: unpack rr_buf -> plane-local 2x1D C2C -> c3d(nx_loc, ny, nz) */
void cp2k_mlir_pw_c3d_yz_bw_unpack(int32_t handle, double *c3d);

/* ============================================================================
 * 5. Fused Ray-Space Spin-Paired XC Gradient & Divergence (Zero tmp_c/tmp_g/map!)
 * ============================================================================ */
/* FW Stage 1 (paired real): pack (sa*a, sb*b) directly into plane-local 2x1D C2C -> rr_buf */
void cp2k_mlir_pw_pair_yz_fw_pack(int32_t handle,
                                  const double *a, const double *b,
                                  double sa, double sb);

/* FW Stage 1 (paired scaled): pack (sa*scale_a*a, sb*scale_b*b) -> 2x1D C2C -> rr_buf */
void cp2k_mlir_pw_pair_scaled_yz_fw_pack(int32_t handle,
                                         const double *a, const double *b,
                                         const double *scale_a, const double *scale_b,
                                         double sa, double sb);

/* FW Stage 1 (fused post-LibXC LSD): normalize da/db[/dt] on idir==0, combine with
 * drhoa/drhob -> complex plane -> 2x1D C2C -> rr_buf (ZERO tmp_c buffer!) */
void cp2k_mlir_pw_xc_div_post_yz_fw_pack(
    int32_t handle, int32_t is_first, int32_t has_tot, double drho_cutoff,
    double *da, const double *na, double *db, const double *nb,
    double *dt, const double *nt, const double *dra, const double *drb);

/* FW Stage 3 (ray-space gradient): sb_buf -> X-FFT + scale (1/N) -> internal z_rays */
void cp2k_mlir_pw_ray_x_fw_store(int32_t handle, double scale);

/* BW Stage 1 (ray-space gradient): internal z_rays -> fused MLIR i*g_dir + X-IFFT -> sb_buf
 * dir0 in {0,1,2}; b_dir = twopi * h_inv(dir, dir); nyq = -n(dir)/2 (even) or HUGE (odd) */
void cp2k_mlir_pw_ray_derive_x_bw(int32_t handle, int32_t dir0,
                                  double b_dir, int32_t nyq);

/* FW Stage 3 (ray-space divergence): sb_buf -> X-FFT -> fused MLIR scale*i*g_dir
 * into internal z_rays (accum=0 overwrites, accum=1 adds!) */
void cp2k_mlir_pw_ray_x_fw_derive_accum(int32_t handle, int32_t dir0,
                                        double b_dir, int32_t nyq,
                                        double scale, int32_t accum);

/* BW Stage 1 (ray-space divergence): internal z_rays -> X-IFFT -> sb_buf */
void cp2k_mlir_pw_ray_x_bw_from_store(int32_t handle);

/* BW Stage 3 (paired real): unpack rr_buf -> 2x1D C2C -> unpack (a, b) (add_mode: 0=set, 1=add) */
void cp2k_mlir_pw_pair_yz_bw_unpack(int32_t handle, double *a, double *b,
                                    int32_t add_mode);

/* ============================================================================
 * 5b. Region 7: Fused Ray-Space RKS XC Gradient & Divergence (Half-Z R2C/C2R)
 * ============================================================================ */
/* Scatter G-space c1d (rho_g) directly into internal z_rays (half or full) */
void cp2k_mlir_pw_r3d_scatter_store(int32_t handle, const double *pw_c1d);

/* FW Stage 3 (RKS gradient without rho_g): sb_buf -> X-FFT + scale -> z_rays */
void cp2k_mlir_pw_ray_x_fw_store_rks(int32_t handle, double scale);

/* BW Stage 1 (RKS gradient): z_rays -> fused MLIR i*g_dir + X-IFFT -> sb_buf */
void cp2k_mlir_pw_ray_derive_x_bw_rks(int32_t handle, int32_t dir0,
                                      double b_dir, int32_t nyq);

/* BW Stage 3 (RKS 3rd gradient): C2R YZ-BW + store dz + norm_drho [+ drho_tot] */
void cp2k_mlir_pw_r3d_yz_bw_unpack_grad_norm(
    int32_t handle, double *dz, const double *dx, const double *dy,
    double *norm_drho, int32_t has_tot, double *tx, double *ty, double *tz);

/* FW Stage 1 (RKS fused post-XC div): dt <- -dt/max(nt,cut) on is_first,
 * then dt*drho -> plane-local 2x1D R2C -> rr_buf */
void cp2k_mlir_pw_r3d_xc_div_post_yz_fw_pack(
    int32_t handle, int32_t is_first, double drho_cutoff,
    double *dt, const double *nt, const double *drho);

/* FW Stage 3 (RKS divergence): sb_buf -> X-FFT -> MLIR scale*i*g_dir -> z_rays */
void cp2k_mlir_pw_ray_x_fw_derive_accum_rks(
    int32_t handle, int32_t dir0, double b_dir, int32_t nyq,
    double scale, int32_t accum);

/* BW Stage 1 (RKS divergence): z_rays -> X-IFFT -> sb_buf */
void cp2k_mlir_pw_ray_x_bw_from_store_rks(int32_t handle);

/* BW Stage 3 (RKS divergence): rr_buf -> 2x1D C2R -> r3d += div */
void cp2k_mlir_pw_r3d_yz_bw_unpack_add(int32_t handle, double *r3d);

/* Fast single-pass AXPY (y = beta*y + alpha*x) & prefetched gidx c1d AXPY */
void cp2k_mlir_pw_axpy_f64(int64_t n, double alpha, double beta,
                           const double *x, double *y);
void cp2k_mlir_pw_axpy_c1d_gidx(int64_t ng, double alpha, int32_t mode,
                                const int32_t *gidx, const double *src,
                                double *dst);

/* ============================================================================
 * 6. MLIR-Backed G-Space Derivatives & General Scatter/Gather Helpers
 * ============================================================================ */
/* pw_out = alpha * i * g_vec * pw_in (accum=0) or pw_out += alpha * i * g_vec * pw_in (accum=1) */
void cp2k_mlir_pw_derive_gvec(int64_t ng, const double *g_vec,
                              const double *z_in, double *z_out,
                              double alpha, int32_t accum);

/* General G-space derivative with strided pw_grid%g(3, ng) (for non-ortho/HALFSPACE) */
void cp2k_mlir_pw_derive_strided(int64_t ng, int32_t dir0, const double *g3,
                                 const double *z_in, double *z_out,
                                 double alpha, int32_t accum);

/* ============================================================================
 * 7. Modern C AVX-512 / MLIR 3D Box & Halo Kernels for RS <-> PW Transfers
 * ============================================================================ */
void cp2k_mlir_pack_3d_box_dp(const double *src,
                              int32_t nx_s, int32_t ny_s,
                              int32_t x0, int32_t y0, int32_t z0,
                              int32_t bx, int32_t by, int32_t bz,
                              double *dst);

void cp2k_mlir_unpack_3d_box_dp(const double *src,
                                double *dst,
                                int32_t nx_d, int32_t ny_d,
                                int32_t x0, int32_t y0, int32_t z0,
                                int32_t bx, int32_t by, int32_t bz);

void cp2k_mlir_unpack_add_3d_box_dp(const double *src,
                                    double *dst,
                                    int32_t nx_d, int32_t ny_d,
                                    int32_t x0, int32_t y0, int32_t z0,
                                    int32_t bx, int32_t by, int32_t bz);

void cp2k_mlir_copy_3d_box_dp(const double *src,
                              int32_t nx_s, int32_t ny_s,
                              int32_t sx0, int32_t sy0, int32_t sz0,
                              double *dst,
                              int32_t nx_d, int32_t ny_d,
                              int32_t dx0, int32_t dy0, int32_t dz0,
                              int32_t bx, int32_t by, int32_t bz);

/* ============================================================================
 * 8. MLIR-Backed Real/Complex Pack-Unpack Kernels (used by src/pw/pw_copy_kernels.c)
 * ============================================================================ */
void cp2k_mlir_pw_r2c(int64_t n, const double *src, double *dst_ri);
void cp2k_mlir_pw_c2r(int64_t n, const double *src_ri, double *dst);
void cp2k_mlir_pw_pack_pair(int64_t n, const double *a, const double *b,
                            double sa, double sb, double *dst_ri);
void cp2k_mlir_pw_pack_pair_scaled(int64_t n, const double *a, const double *b,
                                   const double *scale_a, const double *scale_b,
                                   double sa, double sb, double *dst_ri);
void cp2k_mlir_pw_unpack_pair(int64_t n, const double *src_ri,
                              double *a, double *b, int32_t add_mode);
void cp2k_mlir_pw_ig_mul_ortho_local(int64_t ng, const double *g_nyq,
                                     const double *z_in_ri, double *z_out_ri,
                                     int32_t accum);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_MLIR_PW_H */
