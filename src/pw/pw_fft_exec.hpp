/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Distributed 3D Plane-FFT & Ray-Space XC Execution Engines                 */
/*----------------------------------------------------------------------------*/
#ifndef PW_FFT_EXEC_HPP
#define PW_FFT_EXEC_HPP

#include "pw_fft_plan.hpp"

#include <cstdint>

namespace cp2k::pw {

#if defined(__FFTW3)

/* Distributed Real (r3d <-> c1d) 3D FFT stages */
void r3d_yz_fw_pack(PwPlan &p, const double *r3d);
void r3d_x_fw_gather(PwPlan &p, double scale, double *pw_c1d);
void r3d_scatter_x_bw(PwPlan &p, const double *pw_c1d);
void r3d_yz_bw_unpack(PwPlan &p, double *r3d);
void r3d_x_fw_gather_gidx_add(PwPlan &p, double scale, const int32_t *gidx,
                              double *pw_c1d_fine);
void r3d_scatter_gidx_x_bw(PwPlan &p, const double *pw_c1d_fine,
                           const int32_t *gidx);
void r3d_yz_bw_unpack_scale(PwPlan &p, double scale, double *r3d);

/* Distributed Complex (c3d <-> c1d) 3D FFT stages */
void c3d_yz_fw_pack(PwPlan &p, const double *c3d);
void c3d_x_fw(PwPlan &p, double *gin);
void c3d_x_bw(PwPlan &p, const double *gin);
void c3d_yz_bw_unpack(PwPlan &p, double *c3d);

/* Fused spin-paired UKS ray-space XC stages */
void pair_yz_fw_pack(PwPlan &p, const double *a, const double *b, double sa,
                     double sb);
void pair_scaled_yz_fw_pack(PwPlan &p, const double *a, const double *b,
                            const double *scale_a, const double *scale_b,
                            double sa, double sb);
void xc_div_post_yz_fw_pack(PwPlan &p, int32_t is_first, int32_t has_tot,
                            double drho_cutoff, double *da, const double *na,
                            double *db, const double *nb, double *dt,
                            const double *nt, const double *dra,
                            const double *drb);
void pair_yz_bw_unpack(PwPlan &p, double *a, double *b, int32_t add_mode);
int32_t pair_scatter_store(PwPlan &p, const double *rho_g1,
                           const double *rho_g2);

/* Unified ray-space X-FFT & derivative operations (use_half_mode: false=UKS,
 * true=RKS) */
void ray_x_fw_store(PwPlan &p, double scale, bool use_half_mode);
void ray_derive_x_bw(PwPlan &p, int32_t dir0, double b_dir, int32_t nyq,
                     bool use_half_mode);
void ray_x_fw_derive_accum(PwPlan &p, int32_t dir0, double b_dir, int32_t nyq,
                           double scale, int32_t accum, bool use_half_mode);
void ray_x_bw_from_store(PwPlan &p, bool use_half_mode);

/* Fused RKS real-space helper stages */
void r3d_scatter_store(PwPlan &p, const double *pw_c1d);
void r3d_yz_bw_unpack_grad_norm(PwPlan &p, double *dz, const double *dx,
                                const double *dy, double *norm_drho,
                                int32_t has_tot, double *tx, double *ty,
                                double *tz);
void r3d_xc_div_post_yz_fw_pack(PwPlan &p, int32_t is_first, double drho_cutoff,
                                double *dt, const double *nt,
                                const double *drho);
void r3d_yz_bw_unpack_add(PwPlan &p, double *r3d);

#endif /* __FFTW3 */

} // namespace cp2k::pw

#endif /* PW_FFT_EXEC_HPP */
