/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — C ABI Header for Non-Local vdW-DF Optimization Islands  */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_MLIR_VDW_H
#define CP2K_MLIR_VDW_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* AOT-compiled MLIR bare-pointer kernels (gen_vdw_payloads.py -> Schedule Library) */
double vdw_kernel_b2_full(const double *K0, const double *K1, const double *D0,
                          const double *D1, const double *T, double *Y,
                          double A, double B, double C, double D, double inv_N);
double vdw_kernel_b2_eo(const double *K0, const double *K1, const double *D0,
                        const double *D1, const double *T, double A, double B,
                        double C, double D);
double vdw_kernel_b1_full(const double *K0, const double *K1, const double *D0,
                          const double *D1, const double *T, double *Y,
                          double A, double B, double C, double D, double inv_N);
double vdw_kernel_b1_eo(const double *K0, const double *K1, const double *D0,
                        const double *D1, const double *T, double A, double B,
                        double C, double D);

double vdw_batch_b2_full(const double *K_tab, const double *D_tab,
                         const int64_t *k_idx, const double *Av,
                         const double *Bv, const double *Cv, const double *Dv,
                         const double *T_batch, double *Y_batch, int64_t n,
                         double inv_N);
double vdw_batch_b2_eo(const double *K_tab, const double *D_tab,
                       const int64_t *k_idx, const double *Av,
                       const double *Bv, const double *Cv, const double *Dv,
                       const double *T_batch, int64_t n);

void vdw_q0_tile64(const double *rho, const double *gx, const double *gy,
                   const double *gz, double q_cut, double q_min, double Z_ab,
                   double epsr, double *q0_out, double *dr_out, double *dg_out,
                   int8_t *edge_out);

/* Runtime controls (defaults: enabled=1, persist_ws=1, persist_thetas=1, batch=2) */
int32_t cp2k_mlir_vdw_is_enabled(void);
int32_t cp2k_mlir_vdw_get_persist_ws(void);
int32_t cp2k_mlir_vdw_get_persist_thetas(void);
int32_t cp2k_mlir_vdw_get_batch(void);

/* MLIR-backed get_q0_on_grid_vdw (Dion eqs. 11-12, Soler eq. 5) with 64-pt
 * vacuum fast-path and exact scalar boundary fixup (0.00 ULP parity). */
void cp2k_mlir_vdw_q0(int32_t n, double q_cut, double q_min, double Z_ab,
                      double epsr, const double *rho, const double *gx,
                      const double *gy, const double *gz, double *q0,
                      double *dq0_drho, double *dq0_dgradrho);

/* Fused reciprocal-space contraction vdW_energy_half (Fortran ISO_C_BINDING).
 * Return status: 0=ok, 1=unsupported dims, 2=|G| out of bounds, 3=alloc fail. */
int32_t cp2k_mlir_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2, double *thetas_h_ri,
    double *e_acc_out);

/* Ray-tiled forward gather used by 3-direction batched vdw_r2c_div_hpot_opt. */
void cp2k_mlir_vdw_rtile_fw_gather(int32_t nx, int32_t nrt, int32_t it,
                                   int32_t bcur, int32_t r_tile,
                                   const double *sbuf_ri, double *tmp_a_ri);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_MLIR_VDW_H */
