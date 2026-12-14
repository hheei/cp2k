/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — C ABI Header for vdW_energy_half Optimization Island    */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_MLIR_VDW_H
#define CP2K_MLIR_VDW_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * MLIR AOT-generated bare-pointer kernels (from vdw_energy_payload.mlir +
 * vdw_energy_schedule.mlir, compiled via build_mlir_kernels.sh).
 *
 * All tensor buffers are contiguous row-major IEEE-754 double arrays:
 *   K0, K1, D0, D1 : [20][20] (symmetric kernel / d2phi_dk2 planes)
 *   T, Y           : [4][20] (b2: t1_re, t1_im, t2_re, t2_im) or [2][20] (b1)
 * Return value: scalar dot-product energy contribution sum_{c,q2} U[c,q2]*T[c,q2].
 */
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

/*
 * Batched MLIR AOT-generated paired-mode drivers (1 <= n <= 16 modes per call):
 *   K_tab, D_tab : [nr_points+1][20][20]
 *   k_idx        : [n] spline interval indices in [0, nr_points-1]
 *   Av..Dv       : [n] cubic-spline weights
 *   T_batch      : [n][4][20] packed paired input modes
 *   Y_batch      : [n][4][20] scaled paired output modes (b2_full only)
 */
double vdw_batch_b2_full(const double *K_tab, const double *D_tab,
                         const int64_t *k_idx, const double *Av,
                         const double *Bv, const double *Cv, const double *Dv,
                         const double *T_batch, double *Y_batch, int64_t n,
                         double inv_N);

double vdw_batch_b2_eo(const double *K_tab, const double *D_tab,
                       const int64_t *k_idx, const double *Av,
                       const double *Bv, const double *Cv, const double *Dv,
                       const double *T_batch, int64_t n);

/*
 * Runtime enablement switch (defaults to 1; set CP2K_MLIR_VDW=0 to force
 * the original Fortran implementation in CP2K without rebuilding).
 */
int32_t cp2k_mlir_vdw_is_enabled(void);

/*
 * Optimization-island C ABI entry point invoked from Fortran ISO_C_BINDING
 * in src/qs_dispersion_nonloc.F (vdW_energy_half).
 *
 * Memory ownership & layout (no copies, caller owns all arrays):
 *   b2          : [3] reciprocal-lattice squared norms (b2_x, b2_y, b2_z)
 *   kernel      : [nr_points+1][nqs][nqs] contiguous (Fortran (nqs,nqs,0:nr_points))
 *   d2phi_dk2   : [nr_points+1][nqs][nqs] contiguous
 *   thetas_h_ri : [nqs][nray_alloc][nx][2] interleaved (Re, Im) doubles
 *                 matching Fortran COMPLEX(dp) thetas_h(nx, nray_alloc, nqs)
 *                 Modified in-place iff energy_only == 0; read-only iff energy_only != 0.
 *   e_acc_out   : [1] output unscaled energy accumulator (Fortran multiplies by 0.5*vol*inv_N2)
 *
 * Return status:
 *   0 : success
 *   1 : unsupported dimensions/parameters (caller falls back to Fortran)
 *   2 : |G| >= nr_points * dk out-of-bounds (matches CP2K CPASSERT)
 *   3 : scratch allocation failure (caller falls back to Fortran)
 */
int32_t cp2k_mlir_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h, int64_t nray_loc,
    int64_t nray_alloc, int64_t ray_off_loc, int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2, double *thetas_h_ri,
    double *e_acc_out);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_MLIR_VDW_H */
