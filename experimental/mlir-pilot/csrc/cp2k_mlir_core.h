/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 8 Core Pseudopotential Integrals (PPL & PPNL)    */
/*  - Runtime control: CP2K_MLIR_CORE=0|1 (default 1 when compiled ON)        */
/*  - Zero-allocation, compile-time-indexed, 8-wide SIMD primitive-pair       */
/*    batched Obara-Saika 3-center PPL engine backed by MLIR core_ppl_aux     */
/*  - Factorized PPNL force contraction (PB=P*B, PA=P^T*A) eliminating 6x     */
/*    na*nb MATMUL temporaries and inner-loop OpenMP lock contention          */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_MLIR_CORE_H
#define CP2K_MLIR_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int32_t cp2k_mlir_core_is_enabled(void);

/* Drop-in accelerator for src/aobasis/ai_overlap_ppl.F:ppl_integral
 * (when hab2/DFPT is absent). Returns 1 if handled, 0 to fall back to Fortran
 * (e.g. if CP2K_MLIR_CORE=0, mmax > 12, or nct_ppl > 4).
 *
 * All matrix layouts follow Fortran column-major storage with explicit leading
 * dimensions (ld_vab, ld_pab, ld_cexp).
 * do_force_a / do_force_b: 0 or 1; when 1, force_a/force_b are zeroed and
 * accumulated from pab(1:ncoa, 1:ncob). */
int32_t cp2k_mlir_core_ppl_integral(
    int32_t la_max_set, int32_t la_min_set, int32_t npgfa,
    const double *rpgfa, const double *zeta,
    int32_t lb_max_set, int32_t lb_min_set, int32_t npgfb,
    const double *rpgfb, const double *zetb,
    int32_t nexp_ppl, const double *alpha_ppl, const int32_t *nct_ppl,
    const double *cexp_ppl, int32_t ld_cexp, double rpgfc,
    const double *rab, double dab, const double *rac, double dac,
    const double *rbc, double dbc,
    double *vab, int32_t ld_vab,
    int32_t do_force_a, int32_t do_force_b,
    const double *pab, int32_t ld_pab,
    double *force_a, double *force_b);

/* Region 8B: Factorized PPNL contraction & forces (zero MATMUL temporaries).
 * swap_ab == 0 (iatom <= jatom):
 *   h_loc(na, nb) += achint(na, np) * bcint(nb, np)^T
 *   fa(i) = Tr(p_block(na, nb)^T * acint(na, np, i+1) * bchint(nb, np, 1)^T)
 *   fb(i) = Tr(p_block(na, nb)^T * achint(na, np, 1) * bcint(nb, np, i+1)^T)
 * swap_ab == 1 (iatom > jatom):
 *   h_loc(nb, na) += bchint(nb, np) * acint(na, np)^T
 *   fa(i) = Tr(p_block(nb, na)^T * bchint(nb, np, 1) * acint(na, np, i+1)^T)
 *   fb(i) = Tr(p_block(nb, na)^T * bcint(nb, np, i+1) * achint(na, np, 1)^T) */
void cp2k_mlir_core_ppnl_h_accum(
    int32_t na, int32_t nb, int32_t np, int32_t swap_ab,
    const double *acint0, int32_t ld_ac,
    const double *achint0, int32_t ld_ach,
    const double *bcint0, int32_t ld_bc,
    const double *bchint0, int32_t ld_bch,
    double *h_loc, int32_t ld_h);

void cp2k_mlir_core_ppnl_forces(
    int32_t na, int32_t nb, int32_t np, int32_t swap_ab,
    const double *p_block, int32_t ld_p,
    const double *acint, int32_t ld_ac1, int32_t ld_ac2,
    const double *achint0, int32_t ld_ach,
    const double *bcint, int32_t ld_bc1, int32_t ld_bc2,
    const double *bchint0, int32_t ld_bch,
    double *fa, double *fb);

#ifdef __cplusplus
}
#endif

#endif /* CP2K_MLIR_CORE_H */
