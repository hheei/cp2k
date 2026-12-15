/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  CP2K Core Pseudopotential Integrals (PPL & PPNL) Production C ABI         */
/*  - Runtime control: CP2K_MLIR_CORE=0|1 (default 1 when compiled ON)        */
/*  - 8-wide SIMD primitive-pair batched Obara-Saika 3-center PPL engine      */
/*    backed by AOT MLIR core_ppl_aux_tile8                                   */
/*  - Factorized PPNL contraction & forces (zero MATMUL temporaries)          */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_CORE_PP_C_API_H
#define CP2K_CORE_PP_C_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t cp2k_mlir_core_is_enabled(void);

int32_t cp2k_mlir_core_ppl_integral(
    int32_t la_max_set, int32_t la_min_set, int32_t npgfa, const double *rpgfa,
    const double *zeta, int32_t lb_max_set, int32_t lb_min_set, int32_t npgfb,
    const double *rpgfb, const double *zetb, int32_t nexp_ppl,
    const double *alpha_ppl, const int32_t *nct_ppl, const double *cexp_ppl,
    int32_t ld_cexp, double rpgfc, const double *rab, double dab,
    const double *rac, double dac, const double *rbc, double dbc, double *vab,
    int32_t ld_vab, int32_t do_force_a, int32_t do_force_b, const double *pab,
    int32_t ld_pab, double *force_a, double *force_b);

void cp2k_mlir_core_ppnl_h_accum(int32_t na, int32_t nb, int32_t np,
                                 int32_t swap_ab, const double *acint0,
                                 int32_t ld_ac, const double *achint0,
                                 int32_t ld_ach, const double *bcint0,
                                 int32_t ld_bc, const double *bchint0,
                                 int32_t ld_bch, double *h_loc, int32_t ld_h);

void cp2k_mlir_core_ppnl_forces(int32_t na, int32_t nb, int32_t np,
                                int32_t swap_ab, const double *p_block,
                                int32_t ld_p, const double *acint,
                                int32_t ld_ac1, int32_t ld_ac2,
                                const double *achint0, int32_t ld_ach,
                                const double *bcint, int32_t ld_bc1,
                                int32_t ld_bc2, const double *bchint0,
                                int32_t ld_bch, double *fa, double *fb);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_CORE_PP_C_API_H */
