/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Thin Fortran & Diagnostics C ABI for Non-Local vdW-DF (DRSLL / LMKLL)     */
/*----------------------------------------------------------------------------*/
#ifndef QS_DISPERSION_NONLOC_OPS_H
#define QS_DISPERSION_NONLOC_OPS_H

#include <stddef.h>
#include <stdint.h>

/* Data layout, aliasing & ownership contract (all arrays FP64, column-major
 * Fortran views of caller-owned memory; complex buffers use interleaved (re, im)
 * doubles matching COMPLEX(KIND=C_DOUBLE_COMPLEX); this ABI never retains
 * caller pointers and never allocates on the SCF hot path):
 *  - Real-space inputs are flat length-n point arrays. The driver's plane
 *    buffers are ZYX, off = iz + nz*(iy + ny*ix_loc), produced from CP2K's XYZ
 *    pw slabs (off = ix_loc + nx_loc*(iy + ny*iz)) by
 *    cp2k_vdw_transpose_xyz_to_zyx.
 *  - Half-Z G-space rays: thetas_h_ri is channel-outer complex (re, im) data
 *    [nqs][nray_alloc][nx]: off = 2*(ix + nx*(iray + nray_alloc*iq)). Ray
 *    g_ray = ray_off_loc + iray maps to (iz_h, iy) = (g_ray % nz_h,
 *    g_ray / nz_h) with nz_h = nz/2 + 1; only [0, nray_loc) are read/written. */

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime controls (defaults: persist_ws=1, persist_thetas=1, batch=4) */
int32_t cp2k_hpc_vdw_get_persist_ws(void);
int32_t cp2k_hpc_vdw_get_persist_thetas(void);
int32_t cp2k_hpc_vdw_get_batch(void);
int cp2k_vdw_effective_batch(void);
#if defined(__FFTW3)
void *cp2k_vdw_get_k4_rpl_scratch(int32_t nthreads, int64_t n_plane,
                                   int64_t *plane_stride_out);
#endif

/* get_q0_on_grid_vdw (Dion eqs. 11-12, Soler eq. 5) + fused int8 spline bins */
void cp2k_hpc_vdw_q0(int32_t n, double q_cut, double q_min, double Z_ab,
                      double epsr, const double *rho, const double *gx,
                      const double *gy, const double *gz, double *q0,
                      double *dq0_drho, double *dq0_dgradrho);

void cp2k_vdw_get_q0_vdw(int n, double q_cut, double q_min, double Z_ab,
                         double epsr, const double *total_rho, const double *gx,
                         const double *gy, const double *gz, double *q0,
                         double *dq0_drho, double *dq0_dgradrho);

void cp2k_hpc_vdw_q0_bin(int32_t n, int32_t nqs, int32_t compute_bw,
                          double q_cut, double q_min, double Z_ab, double epsr,
                          const double *q_mesh, const double *rho,
                          const double *gx, const double *gy, const double *gz,
                          double *q0, double *dq0_drho, double *dq0_dgradrho,
                          int8_t *bin8_fw, int8_t *bin8_bw);

/* Reciprocal-space contraction vdW_energy_half */
size_t cp2k_hpc_vdw_energy_half_workspace_bytes(int64_t nx, int64_t nqs,
                                                 int32_t nthreads);

int32_t cp2k_hpc_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2, double *thetas_h_ri,
    double *workspace, int64_t workspace_elems, double *e_acc_out);

/* Spline theta construction & potential accumulation (K=2 fast + K=1/int32) */
void cp2k_vdw_spline_theta_plane(int n_plane, int nqs, int ch0,
                                 const double *q_mesh, const double *d2y_ch,
                                 const double *q0, const double *rho,
                                 const int *spline_bin, double *r_pl);

void cp2k_vdw_accum_pot_plane(int n_plane, int nqs, int ch0,
                              const double *q_mesh, const double *d2y_ch,
                              const double *q0, const double *dq0_drho,
                              const double *dq0_dgradrho, const int *spline_bin,
                              const double *u_pl, double *potential,
                              double *hpot);

void cp2k_vdw_spline_theta_plane_b8(int n_plane, int nqs, int ch0,
                                    const double *q_mesh, const double *d2y_ch,
                                    const double *q0, const double *rho,
                                    const int8_t *bin8, double *r_pl);

void cp2k_vdw_accum_pot_plane_b8(int n_plane, int nqs, int ch0,
                                 const double *q_mesh, const double *d2y_ch,
                                 const double *q0, const double *dq0_drho,
                                 const double *dq0_dgradrho, const int8_t *bin8,
                                 const double *u_pl, double *potential,
                                 double *hpot);

void cp2k_vdw_spline_theta_plane_k2(int n_plane, int nqs, int ch0,
                                    const double *q_mesh, const double *d2y_ch0,
                                    const double *d2y_ch1, const double *q0,
                                    const double *rho, const int8_t *bin8,
                                    double *r_pl0, double *r_pl1);

void cp2k_vdw_accum_pot_plane_k2(int n_plane, int nqs, int ch0,
                                 const double *q_mesh, const double *d2y_ch0,
                                 const double *d2y_ch1, const double *q0,
                                 const double *dq0_drho,
                                 const double *dq0_dgradrho, const int8_t *bin8,
                                 const double *u_pl0, const double *u_pl1,
                                 double *potential, double *hpot);

void cp2k_vdw_spline_theta_plane_k4(int n_plane, int nqs, int ch0,
                                    const double *q_mesh, const double *d2y_ch0,
                                    const double *d2y_ch1,
                                    const double *d2y_ch2,
                                    const double *d2y_ch3, const double *q0,
                                    const double *rho, const int8_t *bin8,
                                    double *r_pl0, double *r_pl1,
                                    double *r_pl2, double *r_pl3);

void cp2k_vdw_accum_pot_plane_k4(
    int n_plane, int nqs, int ch0, const double *q_mesh, const double *d2y_ch0,
    const double *d2y_ch1, const double *d2y_ch2, const double *d2y_ch3,
    const double *q0, const double *dq0_drho, const double *dq0_dgradrho,
    const int8_t *bin8, const double *u_pl0, const double *u_pl1,
    const double *u_pl2, const double *u_pl3, double *potential, double *hpot);

/* Ray-tiled X-FFT & MPI Alltoallv plane pack/unpack helpers */
#if defined(__FFTW3)
void cp2k_vdw_x_fft_fw_chunk(int nx, int pitch_loc, int r0, int nb, void *plan,
                             const double *sbuf_h, double *g_2d,
                             double *scratch_a);

void cp2k_vdw_x_fft_bw_chunk(int nx, int pitch_loc, int r0, int nb, void *plan,
                             const double *g_2d, double *sbuf_h,
                             double *scratch_a, double *scratch_b);

void cp2k_vdw_x_fft_fw_chunk_pe(int nx, int pitch_loc, int r0, int nb,
                                int num_pe, const int *x_cnt, const int *x_off,
                                const int *rcount, const int *rdispl, int kc,
                                int k_ch, void *plan, const double *sbuf_h,
                                double *g_2d, double *scratch_a);

void cp2k_vdw_x_fft_bw_chunk_pe(int nx, int nray_loc, int pitch_loc, int r0,
                                int nb, int num_pe, const int *x_cnt,
                                const int *x_off, const int *rcount,
                                const int *rdispl, int kc, int k_ch, void *plan,
                                const double *g_2d, double *sbuf_h,
                                double *scratch_a, double *scratch_b);

void cp2k_vdw_x_fft_fw_chunk_pe_2ch(int nx, int pitch_loc, int r0, int nb,
                                    int num_pe, const int *x_cnt,
                                    const int *x_off, const int *rcount,
                                    const int *rdispl, void *plan,
                                    const double *sbuf_h, double *g_2d_0,
                                    double *g_2d_1, double *scratch_a);

void cp2k_vdw_x_fft_bw_chunk_pe_2ch(int nx, int nray_loc, int pitch_loc, int r0,
                                    int nb, int num_pe, const int *x_cnt,
                                    const int *x_off, const int *rcount,
                                    const int *rdispl, void *plan,
                                    const double *g_2d_0, const double *g_2d_1,
                                    double *sbuf_h, double *scratch_a,
                                    double *scratch_b);

void cp2k_vdw_x_fft_fw_chunk_contig(int nx, int pitch_loc, int r0, int nb,
                                    int kc, int k_ch, void *plan,
                                    const double *sbuf_h, double *g_2d,
                                    double *scratch_a);

void cp2k_vdw_x_fft_bw_chunk_contig(int nx, int nray_loc, int pitch_loc, int r0,
                                    int nb, int kc, int k_ch, void *plan,
                                    const double *g_2d, double *sbuf_h,
                                    double *scratch_a, double *scratch_b);
#endif

void cp2k_vdw_pack_rtile_plane(int num_pe, int ix0, int idir0, const int *nray_h,
                               const int *pitch_rt_h, const int *ray_off,
                               const int *sd3, const double *c_flat,
                               double *rr_h);

void cp2k_vdw_unpack_plane(int num_pe, int ix0, const int *nray_h,
                           const int *pitch_h, const int *ray_off,
                           const int *sdispl, const double *rr_h,
                           double *c_flat);

void cp2k_vdw_pack_plane_2ch(int num_pe, int ix0, int k_ch, const int *nray_h,
                             const int *pitch_h, const int *ray_off,
                             const int *scount, const int *sdispl,
                             const double *c_flat, double *rr_h);

void cp2k_vdw_unpack_plane_2ch(int num_pe, int ix0, int k_ch, const int *nray_h,
                               const int *pitch_h, const int *ray_off,
                               const int *scount, const int *sdispl,
                               const double *rr_h, double *c_flat);

void cp2k_vdw_pack_plane_contig(int num_pe, int ix0, int kc, int k_ch,
                                  const int *nray_h, const int *pitch_h,
                                  const int *ray_off, const int *sdispl,
                                  const double *c_flat, double *rr_h);

void cp2k_vdw_unpack_plane_contig(int num_pe, int ix0, int kc, int k_ch,
                                    const int *nray_h, const int *pitch_h,
                                    const int *ray_off, const int *sdispl,
                                    const double *rr_h, double *c_flat);

/* 3D XYZ <-> ZYX plane transposes & real/reciprocal combines */
void cp2k_vdw_transpose_xyz_to_zyx(int nx_loc, int ny, int nz,
                                   const double *src_xyz, double *dst_zyx);

void cp2k_vdw_transpose_xyz_sum2_to_zyx(int nx_loc, int ny, int nz,
                                        const double *src1_xyz,
                                        const double *src2_xyz,
                                        double *dst_zyx);

void cp2k_vdw_transpose_xyz_add_to_zyx(int nx_loc, int ny, int nz,
                                       const double *src_xyz, double *dst_zyx);

void cp2k_vdw_transpose_zyx_add_to_xyz(int nx_loc, int ny, int nz,
                                       const double *src_zyx, double *dst_xyz);

void cp2k_vdw_transpose_xyz3_to_zyx3(int nx_loc, int ny, int nz,
                                       const double *src0_xyz,
                                       const double *src1_xyz,
                                       const double *src2_xyz,
                                       double *dst0_zyx, double *dst1_zyx,
                                       double *dst2_zyx);

void cp2k_vdw_transpose_zyx2_add_to_xyz(int nx_loc, int ny, int nz,
                                        const double *src0_zyx,
                                        const double *src1_zyx,
                                        double *dst0_xyz, double *dst1_xyz);

void cp2k_vdw_add_out_plane(int n, const double *a, const double *b,
                            double *out);

void cp2k_vdw_add_inplace_plane(int n, double *out, const double *src);

void cp2k_vdw_mul_plane(int n, const double *a, const double *b, double *out);

void cp2k_vdw_fma_plane(int64_t n, const double *hpot, const double *drho,
                        const double *flux, double *out);

void cp2k_hpc_vdw_rtile_fw_gather(int32_t nx, int32_t nrt, int32_t it,
                                   int32_t bcur, int32_t r_tile,
                                   const double *sbuf_ri, double *tmp_a_ri);

void cp2k_hpc_vdw_div_hpot_accum_tile(int32_t nx, int32_t ny, int32_t nz_h,
                                       int32_t r_tile, int32_t rcur,
                                       int32_t ir0, int32_t ray_off_self,
                                       int32_t nyq_x, int32_t nyq_y,
                                       int32_t nyq_z, const double *b_vec,
                                       double inv_N, const double *tb_ri,
                                       double *div_h_ri);

/* Legacy matvec & kernel interpolation fallbacks bound in qs_dispersion_nonloc.F */
void cp2k_vdw_matvec_b2(int nqs, const double *kernel, const double *t1_re,
                        const double *t1_im, const double *t2_re,
                        const double *t2_im, double *u1_re, double *u1_im,
                        double *u2_re, double *u2_im);

void cp2k_vdw_matvec_b1(int nqs, const double *kernel, const double *t_re,
                        const double *t_im, double *u_re, double *u_im);

void cp2k_vdw_interp_kernel(int n, double a, double b, double c, double d,
                            const double *k_lo, const double *k_hi,
                            const double *d2_lo, const double *d2_hi,
                            double *out);

#ifdef __cplusplus
}
#endif

#endif /* QS_DISPERSION_NONLOC_OPS_H */
