/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  CP2K XC-PW Fused Ray-Space C ABI (XC -> PW One-Way Dependency)            */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_XC_PW_C_API_H
#define CP2K_XC_PW_C_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fused UKS ray-space XC gradient post-div pack (complex YZ forward FFT) */
void cp2k_hpc_pw_xc_div_post_yz_fw_pack(int32_t handle, int32_t is_first,
                                         int32_t has_tot, double drho_cutoff,
                                         double *da, const double *na,
                                         double *db, const double *nb,
                                         double *dt, const double *nt,
                                         const double *dra, const double *drb);

/* Fused RKS ray-space XC grad-norm unpack (Half-Z C2R backward FFT) */
void cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm(int32_t handle, double *dz,
                                             const double *dx, const double *dy,
                                             double *norm_drho, int32_t has_tot,
                                             double *tx, double *ty,
                                             double *tz);

/* Fused RKS ray-space XC div-post pack (Half-Z R2C forward FFT) */
void cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(int32_t handle, int32_t is_first,
                                             double drho_cutoff, double *dt,
                                             const double *nt,
                                             const double *drho);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_XC_PW_C_API_H */
