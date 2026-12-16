/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Spatial-Pruned Becke CDFT Weight & Zero-OOM Streaming Force    */
/*----------------------------------------------------------------------------*/
#ifndef QS_CDFT_BECKE_KERNELS_H
#define QS_CDFT_BECKE_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Data layout & ownership contract (all FP64 buffers, Fortran column-major
 * local slabs with X contiguous: linear offset = ix + nx*(iy + ny*iz)):
 *  - Grid bounds bo_lo[3], bo_hi[3] match pw_grid%bounds_local(1:2, 1:3):
 *      nx = bo_hi[0] - bo_lo[0] + 1, ny = bo_hi[1] - bo_lo[1] + 1,
 *      nz = bo_hi[2] - bo_lo[2] + 1.
 *  - grid_p(d) = (bo_lo[d] + idx[d]) * dr[d] + shift[d].
 *  - coords[3*natom] stores interleaved (x, y, z) per atom (periodic axes
 *    perd[d] != 0 wrap via MODULO(r, L) - L/2; non-periodic axes perd[d] == 0
 *    center via r - L/2 without wrapping).
 *  - aij[natom*natom] is Fortran column-major aij(iatom, jatom) indexed
 *    i + natom*j (ignored when adjust == 0).
 *  - catoms[ncatom] and group_atoms[group_offsets[ngroup]] hold 1-based
 *    Fortran atom indices in [1, natom].
 *  - cavity (if cavity_confine != 0 and non-NULL) has dimensions
 *    (nx, ny, cav_iz_hi - cav_iz_lo + 1) covering Z in [cav_iz_lo, cav_iz_hi].
 */

/* Evaluate Becke group weights (and optional atomic_charges) on a local slab.
 *  - weight_ptrs[ngroup]: each points to a caller-owned [nx * ny * nz] array.
 *  - charge_ptrs[ncatom]: ignored if compute_charges == 0; otherwise each
 *    points to a caller-owned [nx * ny * nz] array.
 * Returns 0 on success, -1 on invalid arguments, overflow, or allocation failure.
 */
int32_t cp2k_hpc_becke_weight(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t compute_charges,
    double *const *weight_ptrs, double *const *charge_ptrs);

/* Stream Becke nuclear forces directly into integrated_out[ngroup * 3 * natom]
 * without allocating gradients(3*natom, nx, ny, nz).
 *  - perd[3]: cell periodicity flags per axis (honored across coordinates,
 *    point-to-atom distances, and pairwise atom distances).
 *  - nspins: 1 or 2; rho_beta may be NULL when nspins == 1.
 *  - spin_weights[2 * ngroup]: (dvol * sign_alpha, dvol * sign_beta) per group.
 *  - integrated_out[ngroup * 3 * natom]: zeroed and filled with
 *    group(g)%integrated(1:3, 1:natom) laid out as
 *    integrated_out[g * 3 * natom + 3 * iatom + dir].
 * Returns 0 on success, -1 on invalid arguments, overflow, or allocation failure.
 */
int32_t cp2k_hpc_becke_force_streaming(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t nspins,
    const double *rho_alpha, const double *rho_beta, const double *spin_weights,
    double *integrated_out);

/* Opaque per-instance sparse Becke atomic-charge weight cache. */
typedef struct cp2k_hpc_becke_charge_cache cp2k_hpc_becke_charge_cache_t;

/* Destroy a sparse charge-weight cache handle (idempotent, null-safe). */
void cp2k_hpc_becke_charge_cache_destroy(
    cp2k_hpc_becke_charge_cache_t **handle);

/* Evaluate Becke group weights (and optional atomic_charges + sparse cache).
 *  - build_cache != 0 && cache_out != NULL: destroys any prior *cache_out and
 *    stores non-zero (pt_idx, catom, weight) entries for future SCF steps.
 *    If cache build is skipped/fails, *cache_out is left NULL and weights
 *    still succeed so callers can fall back to streaming charges.
 */
int32_t cp2k_hpc_becke_weight_and_cache(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t compute_charges,
    double *const *weight_ptrs, double *const *charge_ptrs,
    int32_t build_cache, cp2k_hpc_becke_charge_cache_t **cache_out);

/* Evaluate atomic Becke charges from a cached sparse charge-weight table.
 *  - nspins: 1 or 2; rho_beta may be NULL when nspins == 1.
 *  - charges_out[nspins * ncatom]: zeroed and filled with
 *    dvol * sum_k cache.w[k] * rho_s[cache.idx[k]].
 * Returns 0 on success, -1 on invalid arguments or cache mismatch.
 */
int32_t cp2k_hpc_becke_charges_from_cache(
    const cp2k_hpc_becke_charge_cache_t *cache, int64_t ngrid, int32_t ncatom,
    int32_t nspins, double dvol, const double *rho_alpha,
    const double *rho_beta, double *charges_out);

/* Stream atomic Becke charges directly against spin densities without
 * allocating charge(1:ncatom, nx, ny, nz) 3D grids.
 *  - nspins: 1 or 2; rho_beta may be NULL when nspins == 1.
 *  - charges_out[nspins * ncatom]: zeroed and filled with
 *    charges_out[s * ncatom + c] = dvol * sum_{grid} rho_s(r) * q_c(r),
 *    matching Fortran column-major electronic_charge(iatom, ispin).
 * Returns 0 on success, -1 on invalid arguments, overflow, or allocation failure.
 */
int32_t cp2k_hpc_becke_atomic_charges_streaming(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t nspins, double dvol,
    const double *rho_alpha, const double *rho_beta, double *charges_out);

// General (orthorhombic or triclinic/skew) cell evaluation sharing Becke geometry,
// active-point screening, pairwise products, and normalization across optional
// weights, dense atomic charges, bounded sparse charge cache, and stored gradients.
//
// Matrix/tensor layouts:
//  - hmat[9], h_inv[9], dh[9]: 3x3 column-major (m[col * 3 + row], matching Fortran M(3,3)).
//  - grid_origin[3]: Cartesian coordinates at grid index (0,0,0) in same frame as coords.
//  - weight_ptrs: nullable; if non-null, ngroup pointers of size nx * ny * nz.
//  - charge_ptrs: nullable; if non-null, ncatom pointers of size nx * ny * nz.
//  - cache_out: nullable unless build_cache != 0; destroys any prior handle first.
//  - gradient_ptrs: nullable; if non-null and grad_iz_lo <= grad_iz_hi, ngroup pointers
//    of size 3 * natom * nx * ny * (grad_iz_hi - grad_iz_lo + 1) in Fortran order
//    (3*atom+d, ix, iy, iz).
int32_t cp2k_hpc_becke_eval_general(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double hmat[9], const double h_inv[9], const double dh[9],
    const double grid_origin[3], const int32_t perd[3], const double *coords,
    const double *cutoffs, int32_t adjust, const double *aij,
    int32_t should_skip, int32_t ncatom, const int32_t *catoms,
    int32_t ngroup, const int32_t *group_offsets, const int32_t *group_atoms,
    const double *group_coeffs, int32_t cavity_confine, double eps_cavity,
    const double *cavity, int32_t cav_iz_lo, int32_t cav_iz_hi,
    double *const *weight_ptrs, double *const *charge_ptrs,
    int32_t build_cache, cp2k_hpc_becke_charge_cache_t **cache_out,
    int32_t grad_iz_lo, int32_t grad_iz_hi, double *const *gradient_ptrs);

// General (orthorhombic or triclinic/skew) streaming integrated gradient force:
//  - spin_weights[2 * ngroup]: (dvol * sign_alpha, dvol * sign_beta) per group.
//  - integrated_out[g * 3 * natom + 3 * a + d]: sum_grid (rho_eff_g * d w_g / d R_{a,d}).
int32_t cp2k_hpc_becke_force_general(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double hmat[9], const double h_inv[9], const double dh[9],
    const double grid_origin[3], const int32_t perd[3], const double *coords,
    const double *cutoffs, int32_t adjust, const double *aij,
    int32_t should_skip, int32_t ncatom, const int32_t *catoms,
    int32_t ngroup, const int32_t *group_offsets, const int32_t *group_atoms,
    const double *group_coeffs, int32_t cavity_confine, double eps_cavity,
    const double *cavity, int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t nspins,
    const double *rho_alpha, const double *rho_beta, const double *spin_weights,
    double *integrated_out);

// General (orthorhombic or triclinic/skew) streaming atomic Becke charges:
// charges_out[spin * ncatom + m] = dvol * sum_grid c_{catoms[m]} * rho_spin.
int32_t cp2k_hpc_becke_atomic_charges_general(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double hmat[9], const double h_inv[9], const double dh[9],
    const double grid_origin[3], const int32_t perd[3], const double *coords,
    const double *cutoffs, int32_t adjust, const double *aij,
    int32_t should_skip, int32_t ncatom, const int32_t *catoms,
    int32_t ngroup, const int32_t *group_offsets, const int32_t *group_atoms,
    const double *group_coeffs, int32_t cavity_confine, double eps_cavity,
    const double *cavity, int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t nspins,
    double dvol, const double *rho_alpha, const double *rho_beta,
    double *charges_out);

#ifdef __cplusplus
}
#endif

#endif /* QS_CDFT_BECKE_KERNELS_H */
