/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/*******************************************************************************
 * \brief LibXC 7.0.0 hybrid fast path for spin-polarized (UKS) exc+vxc of:
 *          - XC_LDA_C_PW          (id = 12)
 *          - XC_GGA_X_OPTB86B_VDW (id = 171)
 *
 *        Gated strictly on compile-time AND runtime LibXC version 7.0.0, exact
 *        default thresholds, and exact default external parameters. When built
 *        with __MLIR, the hot interior domain delegates to target-agnostic
 *        AOT MLIR kernels (xc_libxc_kernels_mlir.o via mlir_math_ops) and falls
 *        back to real LibXC xc_lda_exc_vxc / xc_gga_exc_vxc on edge/vacuum
 *        lanes. When built without __MLIR (or CP2K_MLIR_XC=0), calls
 *        LibXC directly.
 ******************************************************************************/

#if !defined(__GNUC__) || defined(__clang__) || defined(__INTEL_LLVM_COMPILER)
#pragma STDC FP_CONTRACT OFF
#endif

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__LIBXC)
#include <xc.h>
#include <xc_version.h>
#if (XC_MAJOR_VERSION == 7) && (XC_MINOR_VERSION == 0) && (XC_MICRO_VERSION == 0)
#define CP2K_LIBXC_FAST_V700 1
#endif
#endif

#if defined(__MLIR)
#include "cp2k_xc_c_api.h"
#endif

#if defined(CP2K_LIBXC_FAST_V700)

// Exact LibXC 7.0.0 default external parameter values (src/lda_c_pw.c, gga_x_b86.c)
#define XC7_MU_GE 0.1234567901234567901234567901234567901235
#define XC7_X2S 0.1282782438530421943003109254455883701296
#define XC7_B86_BETA (XC7_MU_GE * XC7_X2S * XC7_X2S)

static const char *const xc7_pw_names[22] = {
    "_pp[0]",     "_pp[1]",     "_pp[2]",     "_a[0]",      "_a[1]",
    "_a[2]",      "_alpha1[0]", "_alpha1[1]", "_alpha1[2]", "_beta1[0]",
    "_beta1[1]",  "_beta1[2]",  "_beta2[0]",  "_beta2[1]",  "_beta2[2]",
    "_beta3[0]",  "_beta3[1]",  "_beta3[2]",  "_beta4[0]",  "_beta4[1]",
    "_beta4[2]",  "_fz20"};

static const double xc7_pw_vals[22] = {
    1.0,      1.0,      1.0,      0.031091, 0.015545, 0.016887,
    0.21370,  0.20548,  0.11125,  7.5957,   14.1189,  10.357,
    3.5876,   6.1977,   3.6231,   1.6382,   3.3662,   0.88026,
    0.49294,  0.62517,  0.49671,  1.709921};

static const char *const xc7_b86_names[3] = {"_beta", "_gamma", "_omega"};
static const double xc7_b86_vals[3] = {XC7_B86_BETA, XC7_B86_BETA, 4.0 / 5.0};

/*******************************************************************************
 * \brief Verify runtime LibXC 7.0.0 version, functional id, spin polarization,
 *        default thresholds, and exact default external parameters.
 ******************************************************************************/
static int cp2k_libxc_is_checked_common(const void *func_ptr,
                                        const int expected_id,
                                        const int expected_nspin) {
  if (func_ptr == NULL)
    return 0;
  int maj = 0, min = 0, mic = 0;
  xc_version(&maj, &min, &mic);
  if (maj != 7 || min != 0 || mic != 0)
    return 0;

  const xc_func_type *func = (const xc_func_type *)func_ptr;
  if (func->info == NULL || func->ext_params == NULL)
    return 0;
  if (func->nspin != expected_nspin)
    return 0;
  if (func->info->number != expected_id)
    return 0;
  if (!(func->info->flags & XC_FLAGS_HAVE_EXC) ||
      !(func->info->flags & XC_FLAGS_HAVE_VXC))
    return 0;

  const double exp_dens_thr = 1e-15;
  const double exp_zeta_thr = DBL_EPSILON;
  const double exp_sigma_thr = pow(exp_dens_thr, 4.0 / 3.0);
  if (func->dens_threshold != exp_dens_thr ||
      func->zeta_threshold != exp_zeta_thr ||
      func->sigma_threshold != exp_sigma_thr)
    return 0;

  if (expected_id == 12) {
    if (func->info->ext_params.n != 22)
      return 0;
    for (int i = 0; i < 22; i++) {
      if (func->info->ext_params.names[i] == NULL ||
          strcmp(func->info->ext_params.names[i], xc7_pw_names[i]) != 0)
        return 0;
      if (func->info->ext_params.values[i] != xc7_pw_vals[i] ||
          func->ext_params[i] != xc7_pw_vals[i])
        return 0;
    }
    return 1;
  }

  if (expected_id == 171) {
    if (func->info->ext_params.n != 3)
      return 0;
    for (int i = 0; i < 3; i++) {
      if (func->info->ext_params.names[i] == NULL ||
          strcmp(func->info->ext_params.names[i], xc7_b86_names[i]) != 0)
        return 0;
      if (func->info->ext_params.values[i] != xc7_b86_vals[i] ||
          func->ext_params[i] != xc7_b86_vals[i])
        return 0;
    }
    return 1;
  }

  return 0;
}

static void *cp2k_libxc_create_checked_common(const int func_id,
                                              const int expected_nspin) {
  if (func_id != 12 && func_id != 171)
    return NULL;
  int maj = 0, min = 0, mic = 0;
  xc_version(&maj, &min, &mic);
  if (maj != 7 || min != 0 || mic != 0)
    return NULL;

  xc_func_type *func = xc_func_alloc();
  if (func == NULL)
    return NULL;
  if (xc_func_init(func, func_id, expected_nspin) != 0) {
    xc_func_free(func);
    return NULL;
  }
  if (!cp2k_libxc_is_checked_common(func, func_id, expected_nspin)) {
    xc_func_end(func);
    xc_func_free(func);
    return NULL;
  }
  return (void *)func;
}

int cp2k_libxc_is_checked_pol(const void *func_ptr, const int expected_id) {
  return cp2k_libxc_is_checked_common(func_ptr, expected_id, XC_POLARIZED);
}

void *cp2k_libxc_create_checked_pol(const int func_id) {
  return cp2k_libxc_create_checked_common(func_id, XC_POLARIZED);
}

int cp2k_libxc_is_checked_unpol(const void *func_ptr, const int expected_id) {
  return cp2k_libxc_is_checked_common(func_ptr, expected_id, XC_UNPOLARIZED);
}

void *cp2k_libxc_create_checked_unpol(const int func_id) {
  return cp2k_libxc_create_checked_common(func_id, XC_UNPOLARIZED);
}

void cp2k_libxc_destroy(void *func_ptr) {
  if (func_ptr != NULL) {
    xc_func_type *func = (xc_func_type *)func_ptr;
    xc_func_end(func);
    xc_func_free(func);
  }
}

#if defined(__MLIR)
static void xc_lda_fallback_cb(const void *func_ptr, size_t np,
                               const double *rho, double *zk, double *vrho) {
  xc_lda_exc_vxc((const xc_func_type *)func_ptr, np, rho, zk, vrho);
}

static void xc_gga_fallback_cb(const void *func_ptr, size_t np,
                               const double *rho, const double *sigma,
                               double *zk, double *vrho, double *vsigma) {
  xc_gga_exc_vxc((const xc_func_type *)func_ptr, np, rho, sigma, zk, vrho,
                 vsigma);
}

/* Process-lifetime cache of verified default LibXC 7.0.0 {12, 171} pairs
 * (index 0 = unpol, 1 = pol). Initialized once via pthread_once and released
 * via atexit so availability checks and fused SCF calls avoid redundant
 * LibXC alloc/init/check/destroy cycles with zero leaks under ASan/LSan. */
typedef struct {
  void *lda;
  void *gga;
  int checked_ok;
} cp2k_libxc_pair_t;

static cp2k_libxc_pair_t g_libxc_pairs[2] = {{NULL, NULL, 0}, {NULL, NULL, 0}};
static pthread_once_t g_libxc_pair_once = PTHREAD_ONCE_INIT;

static void cp2k_libxc_pair_cleanup(void) {
  for (int s = 0; s < 2; ++s) {
    cp2k_libxc_destroy(g_libxc_pairs[s].lda);
    cp2k_libxc_destroy(g_libxc_pairs[s].gga);
    g_libxc_pairs[s].lda = NULL;
    g_libxc_pairs[s].gga = NULL;
    g_libxc_pairs[s].checked_ok = 0;
  }
}

static void cp2k_libxc_pair_init(void) {
  const int nspins[2] = {XC_UNPOLARIZED, XC_POLARIZED};
  for (int s = 0; s < 2; ++s) {
    void *f_lda = cp2k_libxc_create_checked_common(12, nspins[s]);
    void *f_gga = cp2k_libxc_create_checked_common(171, nspins[s]);
    if (f_lda != NULL && f_gga != NULL) {
      g_libxc_pairs[s].lda = f_lda;
      g_libxc_pairs[s].gga = f_gga;
      g_libxc_pairs[s].checked_ok = 1;
    } else {
      cp2k_libxc_destroy(f_lda);
      cp2k_libxc_destroy(f_gga);
    }
  }
  atexit(cp2k_libxc_pair_cleanup);
}

static const cp2k_libxc_pair_t *cp2k_libxc_get_checked_pair(const int is_pol) {
  pthread_once(&g_libxc_pair_once, cp2k_libxc_pair_init);
  return &g_libxc_pairs[is_pol ? 1 : 0];
}
#endif

#else

int cp2k_libxc_is_checked_pol(const void *func_ptr, const int expected_id) {
  (void)func_ptr;
  (void)expected_id;
  return 0;
}

void *cp2k_libxc_create_checked_pol(const int func_id) {
  (void)func_id;
  return NULL;
}

int cp2k_libxc_is_checked_unpol(const void *func_ptr, const int expected_id) {
  (void)func_ptr;
  (void)expected_id;
  return 0;
}

void *cp2k_libxc_create_checked_unpol(const int func_id) {
  (void)func_id;
  return NULL;
}

void cp2k_libxc_destroy(void *func_ptr) { (void)func_ptr; }

#endif

void cp2k_libxc_test_pow_m08(const size_t n, const double *x, double *out) {
  for (size_t i = 0; i < n; i++) {
    out[i] = 1.0 / pow(x[i], 0.8);
  }
}

/*******************************************************************************
 * \brief XC_LDA_C_PW (id=12) UKS exc+vxc kernel (LibXC 7.0.0 + MLIR).
 ******************************************************************************/
void cp2k_libxc_lda_c_pw_pol_exc_vxc(const void *func_ptr, const size_t np,
                                     const double *rho, double *zk,
                                     double *vrho) {
#if defined(CP2K_LIBXC_FAST_V700) && defined(__MLIR)
  if (cp2k_mlir_xc_is_enabled()) {
    cp2k_mlir_xc_lda_c_pw_pol_fast(func_ptr, np, rho, zk, vrho,
                                   xc_lda_fallback_cb);
    return;
  }
  xc_lda_exc_vxc((const xc_func_type *)func_ptr, np, rho, zk, vrho);
#elif defined(__LIBXC)
  xc_lda_exc_vxc((const xc_func_type *)func_ptr, np, rho, zk, vrho);
#else
  (void)func_ptr;
  (void)np;
  (void)rho;
  (void)zk;
  (void)vrho;
#endif
}

/*******************************************************************************
 * \brief XC_GGA_X_OPTB86B_VDW (id=171) UKS exc+vxc kernel (LibXC 7.0.0 + MLIR).
 ******************************************************************************/
void cp2k_libxc_gga_x_optb86b_pol_exc_vxc(const void *func_ptr, const size_t np,
                                          const double *rho,
                                          const double *sigma, double *zk,
                                          double *vrho, double *vsigma) {
#if defined(CP2K_LIBXC_FAST_V700) && defined(__MLIR)
  if (cp2k_mlir_xc_is_enabled()) {
    cp2k_mlir_xc_gga_x_optb86b_pol_fast(func_ptr, np, rho, sigma, zk, vrho,
                                        vsigma, xc_gga_fallback_cb);
    return;
  }
  xc_gga_exc_vxc((const xc_func_type *)func_ptr, np, rho, sigma, zk, vrho,
                 vsigma);
#elif defined(__LIBXC)
  xc_gga_exc_vxc((const xc_func_type *)func_ptr, np, rho, sigma, zk, vrho,
                 vsigma);
#else
  (void)func_ptr;
  (void)np;
  (void)rho;
  (void)sigma;
  (void)zk;
  (void)vrho;
  (void)vsigma;
#endif
}

/*******************************************************************************
 * \brief XC_LDA_C_PW (id=12) RKS unpolarized exc+vxc kernel (LibXC 7.0.0 + MLIR).
 ******************************************************************************/
void cp2k_libxc_lda_c_pw_unpol_exc_vxc(const void *func_ptr, const size_t np,
                                       const double *rho, double *zk,
                                       double *vrho) {
#if defined(CP2K_LIBXC_FAST_V700) && defined(__MLIR)
  if (cp2k_mlir_xc_is_enabled()) {
    cp2k_mlir_xc_lda_c_pw_unpol_fast(func_ptr, np, rho, zk, vrho,
                                     xc_lda_fallback_cb);
    return;
  }
  xc_lda_exc_vxc((const xc_func_type *)func_ptr, np, rho, zk, vrho);
#elif defined(__LIBXC)
  xc_lda_exc_vxc((const xc_func_type *)func_ptr, np, rho, zk, vrho);
#else
  (void)func_ptr;
  (void)np;
  (void)rho;
  (void)zk;
  (void)vrho;
#endif
}

/*******************************************************************************
 * \brief XC_GGA_X_OPTB86B_VDW (id=171) RKS unpolarized exc+vxc kernel.
 ******************************************************************************/
void cp2k_libxc_gga_x_optb86b_unpol_exc_vxc(const void *func_ptr,
                                            const size_t np, const double *rho,
                                            const double *sigma, double *zk,
                                            double *vrho, double *vsigma) {
#if defined(CP2K_LIBXC_FAST_V700) && defined(__MLIR)
  if (cp2k_mlir_xc_is_enabled()) {
    cp2k_mlir_xc_gga_x_optb86b_unpol_fast(func_ptr, np, rho, sigma, zk, vrho,
                                          vsigma, xc_gga_fallback_cb);
    return;
  }
  xc_gga_exc_vxc((const xc_func_type *)func_ptr, np, rho, sigma, zk, vrho,
                 vsigma);
#elif defined(__LIBXC)
  xc_gga_exc_vxc((const xc_func_type *)func_ptr, np, rho, sigma, zk, vrho,
                 vsigma);
#else
  (void)func_ptr;
  (void)np;
  (void)rho;
  (void)sigma;
  (void)zk;
  (void)vrho;
  (void)vsigma;
#endif
}

/*******************************************************************************
 * \brief Check whether single-pass fused optB86b+PW92 is available on LibXC
 *        7.0.0 with exact library default thresholds & ext_params.
 *        Caller (xc_is_pure_optb86b_pw92) must reject any explicit input scale
 *        or external parameter overrides before invoking the fused drivers.
 ******************************************************************************/
int cp2k_libxc_fused_optb86b_pw92_available(const int is_pol) {
#if defined(CP2K_LIBXC_FAST_V700) && defined(__MLIR)
  if (!cp2k_mlir_xc_fused_is_enabled())
    return 0;
  return cp2k_libxc_get_checked_pair(is_pol)->checked_ok;
#else
  (void)is_pol;
  return 0;
#endif
}

/*******************************************************************************
 * \brief Single-pass strip-fused RKS optB86b+PW92 driver (LibXC 7.0.0 + MLIR).
 ******************************************************************************/
void cp2k_libxc_fused_optb86b_pw92_unpol(
    const int64_t n, const double rho_cutoff, const double drho_cutoff,
    const double *rho, const double *drx, const double *dry, const double *drz,
    double *vxc, double *f_tot, const int32_t want_drho_tot, double *tot_x,
    double *tot_y, double *tot_z, double *exc_out) {
#if defined(CP2K_LIBXC_FAST_V700) && defined(__MLIR)
  const cp2k_libxc_pair_t *pair = cp2k_libxc_get_checked_pair(0);
  if (!pair->checked_ok) {
    if (exc_out)
      *exc_out = 0.0;
    return;
  }
  cp2k_mlir_xc_fused_optb86b_pw92_unpol(
      pair->lda, pair->gga, n, rho_cutoff, drho_cutoff, rho, drx, dry, drz, vxc,
      f_tot, want_drho_tot, tot_x, tot_y, tot_z, exc_out, xc_lda_fallback_cb,
      xc_gga_fallback_cb);
#else
  (void)n;
  (void)rho_cutoff;
  (void)drho_cutoff;
  (void)rho;
  (void)drx;
  (void)dry;
  (void)drz;
  (void)vxc;
  (void)f_tot;
  (void)want_drho_tot;
  (void)tot_x;
  (void)tot_y;
  (void)tot_z;
  if (exc_out)
    *exc_out = 0.0;
#endif
}

/*******************************************************************************
 * \brief Single-pass strip-fused UKS optB86b+PW92 driver (LibXC 7.0.0 + MLIR).
 ******************************************************************************/
void cp2k_libxc_fused_optb86b_pw92_pol(
    const int64_t n, const double rho_cutoff, const double drho_cutoff,
    const double *rhoa, const double *rhob, double *dra_x, double *dra_y,
    double *dra_z, double *drb_x, double *drb_y, double *drb_z, double *vxa,
    double *vxb, const int32_t want_drho_tot, double *tot_x, double *tot_y,
    double *tot_z, double *exc_out) {
#if defined(CP2K_LIBXC_FAST_V700) && defined(__MLIR)
  const cp2k_libxc_pair_t *pair = cp2k_libxc_get_checked_pair(1);
  if (!pair->checked_ok) {
    if (exc_out)
      *exc_out = 0.0;
    return;
  }
  cp2k_mlir_xc_fused_optb86b_pw92_pol(
      pair->lda, pair->gga, n, rho_cutoff, drho_cutoff, rhoa, rhob, dra_x,
      dra_y, dra_z, drb_x, drb_y, drb_z, vxa, vxb, want_drho_tot, tot_x, tot_y,
      tot_z, exc_out, xc_lda_fallback_cb, xc_gga_fallback_cb);
#else
  (void)n;
  (void)rho_cutoff;
  (void)drho_cutoff;
  (void)rhoa;
  (void)rhob;
  (void)dra_x;
  (void)dra_y;
  (void)dra_z;
  (void)drb_x;
  (void)drb_y;
  (void)drb_z;
  (void)vxa;
  (void)vxb;
  (void)want_drho_tot;
  (void)tot_x;
  (void)tot_y;
  (void)tot_z;
  if (exc_out)
    *exc_out = 0.0;
#endif
}

// EOF
