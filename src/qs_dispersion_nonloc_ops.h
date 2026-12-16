/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  C & C++20 ABI for Non-Local vdW-DF Kernels & Orchestration                */
/*----------------------------------------------------------------------------*/
#ifndef QS_DISPERSION_NONLOC_OPS_H
#define QS_DISPERSION_NONLOC_OPS_H

#include <stddef.h>
#include <stdint.h>

/* Data layout, aliasing & ownership contract (all arrays FP64, column-major
 * Fortran views of caller-owned memory; this ABI never retains pointers):
 *  - Real-space inputs here are flat length-n point arrays (any consistent
 *    order). The driver's plane buffers are ZYX,
 *    off = iz + nz*(iy + ny*ix_loc), produced from CP2K's XYZ pw slabs
 *    (off = ix_loc + nx_loc*(iy + ny*iz)) by cp2k_vdw_transpose_xyz_to_zyx
 *    in qs_dispersion_nonloc_kernels.c.
 *  - Half-Z G-space rays: thetas_h_ri is channel-outer complex (re, im) data
 *    [nqs][nray_alloc][nx]: off = 2*(ix + nx*(iray + nray_alloc*iq)). Ray
 *    g_ray = ray_off_loc + iray maps to (iz_h, iy) = (g_ray % nz_h,
 *    g_ray / nz_h) with nz_h = nz/2 + 1; only the first nray_loc rays are
 *    read or written, rows [nray_loc, nray_alloc) are pitch padding.
 *  - Distinct array arguments of one call never alias; in-place updates use
 *    a single argument (e.g. thetas_h_ri, div_h_ri) documented per function.
 *  - Scratch is caller-owned: no call below allocates on the SCF hot path. */

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime controls (defaults: persist_ws=1, persist_thetas=1, batch=2) */
int32_t cp2k_mlir_vdw_get_persist_ws(void);
int32_t cp2k_mlir_vdw_get_persist_thetas(void);
int32_t cp2k_mlir_vdw_get_batch(void);
int cp2k_vdw_effective_batch(void);

/* get_q0_on_grid_vdw (Dion eqs. 11-12, Soler eq. 5) with 64-pt vacuum
 * fast-path and exact boundary handling. */
void cp2k_mlir_vdw_q0(int32_t n, double q_cut, double q_min, double Z_ab,
                      double epsr, const double *rho, const double *gx,
                      const double *gy, const double *gz, double *q0,
                      double *dq0_drho, double *dq0_dgradrho);

/* Single-pass L1-tiled q0 + forward/backward int8 spline-bin computation.
 * When compute_bw == 0 (energy_only), dq0_drho, dq0_dgradrho, and bin8_bw are
 * not dereferenced. Supports 2 <= nqs <= 128. */
void cp2k_mlir_vdw_q0_bin(int32_t n, int32_t nqs, int32_t compute_bw,
                          double q_cut, double q_min, double Z_ab, double epsr,
                          const double *q_mesh, const double *rho,
                          const double *gx, const double *gy, const double *gz,
                          double *q0, double *dq0_drho, double *dq0_dgradrho,
                          int8_t *bin8_fw, int8_t *bin8_bw);

/* Bytes of caller-owned scratch cp2k_mlir_vdw_energy_half needs for an
 * nthreads-wide OpenMP team (per thread: paired-mode in/out staging of
 * max((nx-1)/2, 1) * 4 * nqs doubles each). Returns 0 for invalid input
 * (nx <= 0, nthreads <= 0, nqs != 20) or size_t overflow. */
size_t cp2k_mlir_vdw_energy_half_workspace_bytes(int64_t nx, int64_t nqs,
                                                 int32_t nthreads);

/* Fused reciprocal-space contraction vdW_energy_half (Fortran ISO_C_BINDING).
 * Return status: 0=ok, 1=unsupported dims, 2=|G| out of bounds,
 * 3=NULL or undersized workspace (checked before thetas_h_ri is touched). */
int32_t cp2k_mlir_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2, double *thetas_h_ri,
    double *workspace, int64_t workspace_elems, double *e_acc_out);

/* Ray-tiled forward gather used by 3-direction batched vdw_r2c_div_hpot_opt. */
void cp2k_mlir_vdw_rtile_fw_gather(int32_t nx, int32_t nrt, int32_t it,
                                   int32_t bcur, int32_t r_tile,
                                   const double *sbuf_ri, double *tmp_a_ri);

/* Reciprocal-space -iG . F divergence accumulation per ray tile. */
void cp2k_mlir_vdw_div_hpot_accum_tile(int32_t nx, int32_t ny, int32_t nz_h,
                                       int32_t r_tile, int32_t rcur,
                                       int32_t ir0, int32_t ray_off_self,
                                       int32_t nyq_x, int32_t nyq_y,
                                       int32_t nyq_z, const double *b_vec,
                                       double inv_N, const double *tb_ri,
                                       double *div_h_ri);

/* C-callable vdW and PW transpose kernels invoked by
 * qs_dispersion_nonloc_kernels.c. */
void vdw_q0_dyn(int64_t n, double q_cut, double q_min, double Z_ab, double epsr,
                const double *rho, const double *gx, const double *gy,
                const double *gz, double *q0, double *dq0_drho,
                double *dq0_dgradrho);

void vdw_q0_bin_dyn(int64_t n, int32_t nqs, int32_t compute_bw, double q_cut,
                    double q_min, double Z_ab, double epsr,
                    const double *q_mesh, const double *rho, const double *gx,
                    const double *gy, const double *gz, double *q0,
                    double *dq0_drho, double *dq0_dgradrho, int8_t *bin8_fw,
                    int8_t *bin8_bw);

void vdw_div_hpot_ray(int64_t n, int64_t nyq_x, double c0, double c1,
                      double c2, double b00, double b10, double b20,
                      const double *t0, const double *t1, const double *t2,
                      double *dst);

void vdw_spline_theta_plane_k2(int64_t n_plane, int64_t nqs, int64_t ch0,
                               const double *q_mesh24, const double *inv24,
                               const double *dq26_24, const double *d2_0_24,
                               const double *d2_1_24, const double *q0,
                               const double *rho, const int8_t *bin8,
                               double *r_pl0, double *r_pl1);

void vdw_accum_pot_plane_k2(int64_t n_plane, int64_t nqs, int64_t ch0,
                            const double *q_mesh24, const double *inv24,
                            const double *dq6_24, const double *dq26_24,
                            const double *d2_0_24, const double *d2_1_24,
                            const double *q0, const double *dq0_drho,
                            const double *dq0_dgradrho, const int8_t *bin8,
                            const double *u_pl0, const double *u_pl1,
                            double *potential, double *hpot);

void pw_transpose_f64_2d(int64_t nrows, int64_t ncols, const double *src1,
                         const double *src2, int32_t has_src2, int64_t sld,
                         double *dst, int64_t dld, int32_t add_dst);

void pw_transpose_c128_2d(int64_t nrows, int64_t ncols, const double *src,
                          int64_t sld, double *dst, int64_t dld);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
namespace cp2k::vdw {

double vdw_kernel_b1_full(const double *k0, const double *k1, const double *d0,
                          const double *d1, const double *t_in, double *y_out,
                          double ca, double cb, double cc, double cd,
                          double inv_n) noexcept;

double vdw_kernel_b1_eo(const double *k0, const double *k1, const double *d0,
                        const double *d1, const double *t_in, double ca,
                        double cb, double cc, double cd) noexcept;

double vdw_batch_b2_full(const double *k_tab, const double *d_tab,
                         const int64_t *k_idx, const double *av,
                         const double *bv, const double *cv, const double *dv,
                         const double *t_batch, double *y_batch, int64_t n,
                         double inv_n) noexcept;

double vdw_batch_b2_eo(const double *k_tab, const double *d_tab,
                       const int64_t *k_idx, const double *av, const double *bv,
                       const double *cv, const double *dv,
                       const double *t_batch, int64_t n) noexcept;

} // namespace cp2k::vdw
#endif

#endif /* QS_DISPERSION_NONLOC_OPS_H */
