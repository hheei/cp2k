/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  CP2K GPW XC GGA, LibXC Fast-Path, & Built-in PBE Production C ABI         */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_XC_C_API_H
#define CP2K_XC_C_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime enable/fallback control (CP2K_MLIR_XC=0|1, default 1). */
int32_t cp2k_mlir_xc_is_enabled(void);

/* Cross-module XC-vdW divergence fusion toggle (CP2K_MLIR_XC_VDW_FUSE=0|1,
 * default 1; also requires CP2K_MLIR_XC != 0). */
int32_t cp2k_mlir_xc_vdw_fuse_is_enabled(void);

/* Fused XC-vdW flux preparation & plane combine (positive sign for -iG). */
void cp2k_mlir_xc_vdw_rks_fxc(int64_t n, double drho_cutoff, const double *dt,
                              const double *nt, double *out);
void cp2k_mlir_xc_vdw_uks_flux(int64_t n, double drho_cutoff, const double *da,
                               const double *na, const double *db,
                               const double *nb, double *ax, double *ay,
                               double *az, double *bx, double *by, double *bz);
void cp2k_mlir_xc_vdw_fma_plane(int64_t n, const double *hpot,
                                const double *drho, const double *flux,
                                double *out);

/* Pre-LibXC UKS: fused norm_drhoa, norm_drhob, optional norm_drho, optional
 * drho_tot. */
void cp2k_mlir_xc_grad_norm_lsd(int64_t n, int32_t has_nt, int32_t has_drho_tot,
                                const double *ax, const double *ay,
                                const double *az, const double *bx,
                                const double *by, const double *bz, double *na,
                                double *nb, double *nt, double *tx, double *ty,
                                double *tz);

/* Pre-LibXC RKS: fused norm_drho (+ optional drho_tot copy). */
void cp2k_mlir_xc_grad_norm_rks(int64_t n, int32_t has_drho_tot,
                                const double *dx, const double *dy,
                                const double *dz, double *nt, double *tx,
                                double *ty, double *tz);

/* Post-LibXC UKS: fused normalization + multiply + complex pack. */
void cp2k_mlir_xc_post_div_pack_lsd(int64_t n, int32_t is_first,
                                    int32_t has_tot, double drho_cutoff,
                                    double *da, const double *na, double *db,
                                    const double *nb, double *dt,
                                    const double *nt, const double *dra,
                                    const double *drb, double *tmp_c);

/* Post-LibXC RKS: single-pass ft = -dt/max(nt,cut); dx,dy,dz *= ft. */
void cp2k_mlir_xc_post_div_scale_rks(int64_t n, double drho_cutoff,
                                     const double *dt, const double *nt,
                                     double *dx, double *dy, double *dz);

/* G-space orthorhombic i*G multiplication without g_vec loads (dir0 in
 * {0,1,2}). */
void cp2k_mlir_xc_ig_mul_ortho(int64_t ng, int32_t dir0, double b_dir,
                               int32_t nyq, const int32_t *g_hat,
                               const double *z_in, double *z_out,
                               int32_t accum);

/* LibXC 7.0.0 UKS fast-path drivers backed by AOT MLIR kernels. */
typedef void (*cp2k_mlir_xc_lda_fallback_fn)(const void *func, size_t np,
                                             const double *rho, double *zk,
                                             double *vrho);
typedef void (*cp2k_mlir_xc_gga_fallback_fn)(const void *func, size_t np,
                                             const double *rho,
                                             const double *sigma, double *zk,
                                             double *vrho, double *vsigma);

void cp2k_mlir_xc_lda_c_pw_pol_fast(const void *func, size_t np,
                                    const double *rho, double *zk, double *vrho,
                                    cp2k_mlir_xc_lda_fallback_fn fallback_fn);

void cp2k_mlir_xc_gga_x_optb86b_pol_fast(
    const void *func, size_t np, const double *rho, const double *sigma,
    double *zk, double *vrho, double *vsigma,
    cp2k_mlir_xc_gga_fallback_fn fallback_fn);

void cp2k_mlir_xc_lda_c_pw_unpol_fast(
    const void *func, size_t np, const double *rho, double *zk, double *vrho,
    cp2k_mlir_xc_lda_fallback_fn fallback_fn);

void cp2k_mlir_xc_gga_x_optb86b_unpol_fast(
    const void *func, size_t np, const double *rho, const double *sigma,
    double *zk, double *vrho, double *vsigma,
    cp2k_mlir_xc_gga_fallback_fn fallback_fn);

/* Built-in PBE (orig/rev/sol) RKS & UKS zero-libm MLIR drivers */
void cp2k_mlir_xc_pbe_lda(int64_t n, int32_t grad_deriv, double eps_rho,
                          double kappa, double beta, double mu, double scale_ex,
                          double scale_ec, const double *rho,
                          const double *norm_drho, double *e_0, double *e_rho,
                          double *e_ndrho);

void cp2k_mlir_xc_pbe_lsd(int64_t n, int32_t grad_deriv, double eps_rho,
                          double kappa, double beta, double mu, double scale_ex,
                          double scale_ec, const double *rhoa,
                          const double *rhob, const double *norm_drho,
                          const double *norm_drhoa, const double *norm_drhob,
                          double *e_0, double *e_ra, double *e_rb,
                          double *e_ndr, double *e_ndra, double *e_ndrb);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_XC_C_API_H */
