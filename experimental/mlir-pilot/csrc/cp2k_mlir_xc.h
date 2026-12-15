/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 3 GPW XC GGA Real-Space & G-Space C ABI          */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_MLIR_XC_H
#define CP2K_MLIR_XC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Runtime enable/fallback control (CP2K_MLIR_XC=0|1, default 1). */
int32_t cp2k_mlir_xc_is_enabled(void);

/* Pre-LibXC UKS: fused norm_drhoa, norm_drhob, optional norm_drho, optional drho_tot.
 * When has_nt==0, nt is ignored; when has_drho_tot==0, tx/ty/tz are ignored. */
void cp2k_mlir_xc_grad_norm_lsd(
    int64_t n, int32_t has_nt, int32_t has_drho_tot,
    const double *ax, const double *ay, const double *az,
    const double *bx, const double *by, const double *bz,
    double *na, double *nb, double *nt,
    double *tx, double *ty, double *tz);

/* Pre-LibXC RKS: fused norm_drho (+ optional drho_tot copy). */
void cp2k_mlir_xc_grad_norm_rks(
    int64_t n, int32_t has_drho_tot,
    const double *dx, const double *dy, const double *dz,
    double *nt, double *tx, double *ty, double *tz);

/* Post-LibXC UKS: fused normalization (when is_first!=0) + multiply + complex pack.
 * When is_first!=0: overwrites da <- -da/max(na,cut), db <- -db/max(nb,cut),
 *                   [and dt <- -dt/max(nt,cut) if has_tot!=0] in L1-hot 64-chunks
 *                   and immediately packs tmp_c = (re, im).
 * When is_first==0: reads already-normalized negated factors da, db, [dt] and
 *                   packs tmp_c = (re, im) (na, nb, nt ignored). */
void cp2k_mlir_xc_post_div_pack_lsd(
    int64_t n, int32_t is_first, int32_t has_tot, double drho_cutoff,
    double *da, const double *na,
    double *db, const double *nb,
    double *dt, const double *nt,
    const double *dra, const double *drb,
    double *tmp_c);

/* Post-LibXC RKS: single-pass ft = -dt/max(nt,cut); dx,dy,dz *= ft (no dt writeback). */
void cp2k_mlir_xc_post_div_scale_rks(
    int64_t n, double drho_cutoff,
    const double *dt, const double *nt,
    double *dx, double *dy, double *dz);

/* G-space orthorhombic i*G multiplication without g_vec loads (dir0 in {0,1,2}).
 * accum==0: overwrite z_out; accum!=0: accumulate z_out += i*g*z_in. */
void cp2k_mlir_xc_ig_mul_ortho(
    int64_t ng, int32_t dir0, double b_dir, int32_t nyq,
    const int32_t *g_hat, const double *z_in, double *z_out, int32_t accum);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_MLIR_XC_H */
