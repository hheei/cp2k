/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  CP2K CPU Grid — Factorized O(l^7) Ruffini-Horner & Per-Plane Kernels      */
/*                                                                            */
/*  Provides thin, zero-allocation C++20 dispatch kernels:                    */
/*    - Factorized O(l^7) Ruffini-Horner cab<->cxyz (la, lb <= 4)             */
/*    - Triangular z<->xy contractions cxyz<->cxy (lp <= 6)                   */
/*    - Fused masked cxy<->cx<->grid (collocate lp<=5, integrate lp<=6)       */
/*  Runtime toggle: CP2K_MLIR_GRID=0|1 (default 7 = all stages enabled).      */
/*----------------------------------------------------------------------------*/
#ifndef GRID_CPU_FACTORIZED_H
#define GRID_CPU_FACTORIZED_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Returns bitmask if CP2K_MLIR_GRID is enabled (default 7 = all: bit0=cab,
 * bit1=z2xy, bit2=cxy_grid; 1 also enables all when set as boolean). 0 = off.
 */
int grid_cpu_factorized_mode(void);
static inline int grid_cpu_factorized_is_enabled(void) {
  return grid_cpu_factorized_mode() != 0;
}

/* Factorized O(l^7) cab -> cxyz (Collocate). Returns true if handled
 * (la,lb<=4). Matches CP2K cab_to_cxyz semantics including la_min / lb_min and
 * += into cxyz. */
bool grid_cpu_factorized_cab_to_cxyz(int la_max, int la_min, int lb_max,
                                     int lb_min, double prefactor,
                                     const double ra[3], const double rb[3],
                                     const double rp[3], const double *cab,
                                     double *cxyz);

/* Factorized O(l^7) cxyz -> cab (Integrate). Returns true if handled
 * (la,lb<=4). Matches CP2K cab_to_cxyz (integrate) semantics including
 * la_min/lb_min and += into cab. */
bool grid_cpu_factorized_cxyz_to_cab(int la_max, int la_min, int lb_max,
                                     int lb_min, double prefactor,
                                     const double ra[3], const double rb[3],
                                     const double rp[3], double *cab,
                                     const double *cxyz);

/* Triangular z->xy contraction (Collocate, lp<=6). Overwrites active triangular
 * cxy entries directly (caller may skip memset(cxy, 0)). Returns true if
 * handled. */
bool grid_cpu_factorized_cxyz_to_cxy_col(int lp, int k1_off, int k2_off,
                                         int pol_stride, const double *polz,
                                         const double *cxyz, double *cxy);

/* Triangular xy->xyz adjoint contraction (Integrate, lp<=6). Accumulates into
 * cxyz. */
bool grid_cpu_factorized_cxy_to_cxyz_int(int lp, int k1_off, int k2_off,
                                         int pol_stride, const double *polz,
                                         const double *cxy, double *cxyz);

/* Per-k1-plane fused cxy -> cx (register-only, no cx[] buffer) -> grid update
 * (Collocate, lp <= 5). Handles ALL j1 chords (jstart..0), periodic x-wrap, and
 * kg1==kg2 / jg1==jg2 aliasing natively in one call per k1 plane! */
bool grid_cpu_factorized_plane_col(int lp, const double *cxy, const double *polx,
                                   const double *poly, const int *mapx,
                                   const int *mapy, const int *secx,
                                   const int *sb_lb, int jstart, int cmax,
                                   int pol_stride, int nx, int64_t p0_off,
                                   int64_t p1_off, double *grid);

/* Per-k1-plane fused grid -> cx (register-only, zero memset(cx)/cx[]) -> cxy
 * accumulation (Integrate, lp <= 6). Shares SIMD accumulators across periodic
 * x-wrap segments and reduces once per j1 chord! */
bool grid_cpu_factorized_plane_int(int lp, const double *polx,
                                   const double *poly, const int *mapx,
                                   const int *mapy, const int *secx,
                                   const int *sb_lb, int jstart, int cmax,
                                   int pol_stride, int nx, int64_t p0_off,
                                   int64_t p1_off, const double *grid,
                                   double *cxy);

#ifdef __cplusplus
}
#endif

#endif /* GRID_CPU_FACTORIZED_H */
