#include "qs_cdft_becke_kernels.h"

#include "qs_cdft_becke_cache.hpp"
#include "qs_cdft_becke_internal.hpp"

#include <cstdint>

namespace {

using cp2k_becke_internal::BeckeGeometry;
using cp2k_becke_internal::BeckeSystem;
using cp2k_becke_internal::build_becke_system;
using cp2k_becke_internal::eval_charges_from_cache;
using cp2k_becke_internal::init_general_geometry;
using cp2k_becke_internal::init_ortho_geometry;
using cp2k_becke_internal::run_atomic_charges_driver;
using cp2k_becke_internal::run_eval_driver;
using cp2k_becke_internal::run_force_driver;
using cp2k_becke_internal::validate_common_inputs;

} // namespace

extern "C" {

void cp2k_hpc_becke_charge_cache_destroy(
    cp2k_hpc_becke_charge_cache_t **cache_ptr) {
  if (!cache_ptr) {
    return;
  }
  delete *cache_ptr;
  *cache_ptr = nullptr;
}

int32_t cp2k_hpc_becke_charges_from_cache(
    const cp2k_hpc_becke_charge_cache_t *cache, int64_t ngrid, int32_t ncatom,
    int32_t nspins, double dvol, const double *rho_alpha,
    const double *rho_beta, double *charges_out) {
  return eval_charges_from_cache(cache, ngrid, ncatom, nspins, dvol, rho_alpha,
                                 rho_beta, charges_out);
}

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
    int32_t build_cache, cp2k_hpc_becke_charge_cache_t **cache_out) {
  if ((build_cache != 0 && !cache_out) || !weight_ptrs ||
      (compute_charges != 0 && !charge_ptrs)) {
    return -1;
  }
  if (!validate_common_inputs(
          natom, bo_lo, bo_hi, perd, coords, cutoffs, adjust, aij, ncatom,
          catoms, ngroup, group_offsets, group_atoms, group_coeffs,
          cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi)) {
    return -1;
  }
  BeckeGeometry geom;
  if (!init_ortho_geometry(geom, bo_lo, bo_hi, dr, shift, cell_diag, perd,
                           /*legacy_wrap_all_axes=*/true)) {
    return -1;
  }
  BeckeSystem sys;
  build_becke_system(sys, natom, geom, coords, cutoffs, adjust, aij,
                     should_skip, ncatom, catoms, ngroup, group_offsets,
                     group_atoms, group_coeffs, cavity_confine, eps_cavity,
                     cavity, cav_iz_lo, cav_iz_hi,
                     /*legacy_centered_frame=*/true,
                     /*force_consistent_support=*/false);
  return run_eval_driver(
      sys, weight_ptrs, (compute_charges != 0) ? charge_ptrs : nullptr,
      build_cache, cache_out, 0, -1, nullptr);
}

int32_t cp2k_hpc_becke_weight(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t compute_charges,
    double *const *weight_ptrs, double *const *charge_ptrs) {
  return cp2k_hpc_becke_weight_and_cache(
      natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs, adjust,
      aij, should_skip, ncatom, catoms, ngroup, group_offsets, group_atoms,
      group_coeffs, cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi,
      compute_charges, weight_ptrs, charge_ptrs, 0, nullptr);
}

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
    double *integrated_out) {
  if (!validate_common_inputs(
          natom, bo_lo, bo_hi, perd, coords, cutoffs, adjust, aij, ncatom,
          catoms, ngroup, group_offsets, group_atoms, group_coeffs,
          cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi)) {
    return -1;
  }
  BeckeGeometry geom;
  if (!init_ortho_geometry(geom, bo_lo, bo_hi, dr, shift, cell_diag, perd,
                           /*legacy_wrap_all_axes=*/true)) {
    return -1;
  }
  BeckeSystem sys;
  build_becke_system(sys, natom, geom, coords, cutoffs, adjust, aij,
                     should_skip, ncatom, catoms, ngroup, group_offsets,
                     group_atoms, group_coeffs, cavity_confine, eps_cavity,
                     cavity, cav_iz_lo, cav_iz_hi,
                     /*legacy_centered_frame=*/true,
                     /*force_consistent_support=*/false);
  return run_force_driver(sys, nspins, rho_alpha, rho_beta, spin_weights,
                          integrated_out);
}

int32_t cp2k_hpc_becke_atomic_charges_streaming(
    int32_t natom, const int32_t bo_lo[3], const int32_t bo_hi[3],
    const double dr[3], const double shift[3], const double cell_diag[3],
    const int32_t perd[3], const double *coords, const double *cutoffs,
    int32_t adjust, const double *aij, int32_t should_skip, int32_t ncatom,
    const int32_t *catoms, int32_t ngroup, const int32_t *group_offsets,
    const int32_t *group_atoms, const double *group_coeffs,
    int32_t cavity_confine, double eps_cavity, const double *cavity,
    int32_t cav_iz_lo, int32_t cav_iz_hi, int32_t nspins, double dvol,
    const double *rho_alpha, const double *rho_beta, double *charges_out) {
  if (!validate_common_inputs(
          natom, bo_lo, bo_hi, perd, coords, cutoffs, adjust, aij, ncatom,
          catoms, ngroup, group_offsets, group_atoms, group_coeffs,
          cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi)) {
    return -1;
  }
  BeckeGeometry geom;
  if (!init_ortho_geometry(geom, bo_lo, bo_hi, dr, shift, cell_diag, perd,
                           /*legacy_wrap_all_axes=*/true)) {
    return -1;
  }
  BeckeSystem sys;
  build_becke_system(sys, natom, geom, coords, cutoffs, adjust, aij,
                     should_skip, ncatom, catoms, ngroup, group_offsets,
                     group_atoms, group_coeffs, cavity_confine, eps_cavity,
                     cavity, cav_iz_lo, cav_iz_hi,
                     /*legacy_centered_frame=*/true,
                     /*force_consistent_support=*/false);
  return run_atomic_charges_driver(sys, nspins, dvol, rho_alpha, rho_beta,
                                   charges_out);
}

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
    int32_t grad_iz_lo, int32_t grad_iz_hi, double *const *gradient_ptrs) {
  if (!validate_common_inputs(
          natom, bo_lo, bo_hi, perd, coords, cutoffs, adjust, aij, ncatom,
          catoms, ngroup, group_offsets, group_atoms, group_coeffs,
          cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi)) {
    return -1;
  }
  BeckeGeometry geom;
  if (!init_general_geometry(geom, bo_lo, bo_hi, hmat, h_inv, dh, grid_origin,
                             perd)) {
    return -1;
  }
  BeckeSystem sys;
  build_becke_system(sys, natom, geom, coords, cutoffs, adjust, aij,
                     should_skip, ncatom, catoms, ngroup, group_offsets,
                     group_atoms, group_coeffs, cavity_confine, eps_cavity,
                     cavity, cav_iz_lo, cav_iz_hi,
                     /*legacy_centered_frame=*/false,
                     /*force_consistent_support=*/true);
  return run_eval_driver(sys, weight_ptrs, charge_ptrs, build_cache, cache_out,
                         grad_iz_lo, grad_iz_hi, gradient_ptrs);
}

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
    double *integrated_out) {
  if (!validate_common_inputs(
          natom, bo_lo, bo_hi, perd, coords, cutoffs, adjust, aij, ncatom,
          catoms, ngroup, group_offsets, group_atoms, group_coeffs,
          cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi)) {
    return -1;
  }
  BeckeGeometry geom;
  if (!init_general_geometry(geom, bo_lo, bo_hi, hmat, h_inv, dh, grid_origin,
                             perd)) {
    return -1;
  }
  BeckeSystem sys;
  build_becke_system(sys, natom, geom, coords, cutoffs, adjust, aij,
                     should_skip, ncatom, catoms, ngroup, group_offsets,
                     group_atoms, group_coeffs, cavity_confine, eps_cavity,
                     cavity, cav_iz_lo, cav_iz_hi,
                     /*legacy_centered_frame=*/false,
                     /*force_consistent_support=*/true);
  return run_force_driver(sys, nspins, rho_alpha, rho_beta, spin_weights,
                          integrated_out);
}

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
    double *charges_out) {
  if (!validate_common_inputs(
          natom, bo_lo, bo_hi, perd, coords, cutoffs, adjust, aij, ncatom,
          catoms, ngroup, group_offsets, group_atoms, group_coeffs,
          cavity_confine, eps_cavity, cavity, cav_iz_lo, cav_iz_hi)) {
    return -1;
  }
  BeckeGeometry geom;
  if (!init_general_geometry(geom, bo_lo, bo_hi, hmat, h_inv, dh, grid_origin,
                             perd)) {
    return -1;
  }
  BeckeSystem sys;
  build_becke_system(sys, natom, geom, coords, cutoffs, adjust, aij,
                     should_skip, ncatom, catoms, ngroup, group_offsets,
                     group_atoms, group_coeffs, cavity_confine, eps_cavity,
                     cavity, cav_iz_lo, cav_iz_hi,
                     /*legacy_centered_frame=*/false,
                     /*force_consistent_support=*/true);
  return run_atomic_charges_driver(sys, nspins, dvol, rho_alpha, rho_beta,
                                   charges_out);
}

} // extern "C"
