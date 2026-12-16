!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Translate QS and Mixed grid blocks to the common Becke kernels.
! **************************************************************************************************
MODULE qs_cdft_becke
   USE atomic_kind_types,               ONLY: get_atomic_kind
   USE cell_types,                      ONLY: cell_type
   USE ISO_C_BINDING,                   ONLY: C_ASSOCIATED, C_DOUBLE, C_INT32_T, C_INT64_T, C_LOC, C_NULL_PTR, C_PTR
   USE kinds,                           ONLY: dp
   USE particle_types,                  ONLY: particle_type
   USE pw_grid_types,                   ONLY: pw_grid_type
   USE pw_types,                        ONLY: pw_r3d_rs_type
   USE qs_cdft_types,                   ONLY: becke_constraint_type, cdft_control_type
#include "./base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE
   CHARACTER(len=*), PARAMETER :: moduleN = 'qs_cdft_becke'
   PUBLIC :: becke_setup_radii, becke_cavity_bounds, becke_build_weights, becke_integrate_charges, becke_integrate_force

   TYPE becke_inputs
      INTEGER(C_INT32_T)                                 :: lo(3), hi(3), periodic(3), adjust, skip, confine, cav_lo, cav_hi
      INTEGER(C_INT32_T), ALLOCATABLE                     :: offsets(:), atoms(:)
      REAL(C_DOUBLE)                                     :: origin(3)
      REAL(C_DOUBLE), ALLOCATABLE                         :: coords(:, :), coeff(:)
      TYPE(C_PTR)                                        :: aij = C_NULL_PTR, cavity = C_NULL_PTR
   END TYPE becke_inputs

   INTERFACE
      FUNCTION cp2k_hpc_becke_eval_general( &
         natom, bo_lo, bo_hi, hmat, h_inv, dh, origin, perd, coords, cutoffs, &
         adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets, &
         group_atoms, group_coeffs, cavity_confine, eps_cavity, cavity, &
         cav_iz_lo, cav_iz_hi, weight_ptrs, charge_ptrs, &
         build_cache, cache_out, grad_lo, grad_hi, grad_ptrs) &
         RESULT(rc) BIND(C, name='cp2k_hpc_becke_eval_general')
         IMPORT :: C_DOUBLE, C_INT32_T, C_PTR
         INTEGER(C_INT32_T), VALUE                        :: natom
         INTEGER(C_INT32_T), INTENT(IN)                   :: bo_lo(3), bo_hi(3)
         REAL(C_DOUBLE), INTENT(IN)                       :: hmat(3, 3), h_inv(3, 3), dh(3, 3), origin(3)
         INTEGER(C_INT32_T), INTENT(IN)                   :: perd(3)
         REAL(C_DOUBLE), INTENT(IN)                       :: coords(*), cutoffs(*)
         INTEGER(C_INT32_T), VALUE                        :: adjust
         TYPE(C_PTR), VALUE                               :: aij
         INTEGER(C_INT32_T), VALUE                        :: should_skip, ncatom
         TYPE(C_PTR), VALUE                               :: catoms
         INTEGER(C_INT32_T), VALUE                        :: ngroup
         INTEGER(C_INT32_T), INTENT(IN)                   :: group_offsets(*), group_atoms(*)
         REAL(C_DOUBLE), INTENT(IN)                       :: group_coeffs(*)
         INTEGER(C_INT32_T), VALUE                        :: cavity_confine
         REAL(C_DOUBLE), VALUE                            :: eps_cavity
         TYPE(C_PTR), VALUE                               :: cavity
         INTEGER(C_INT32_T), VALUE                        :: cav_iz_lo, cav_iz_hi
         TYPE(C_PTR), INTENT(IN)                          :: weight_ptrs(*)
         TYPE(C_PTR), VALUE                               :: charge_ptrs
         INTEGER(C_INT32_T), VALUE                        :: build_cache
         TYPE(C_PTR), INTENT(INOUT)                       :: cache_out
         INTEGER(C_INT32_T), VALUE                        :: grad_lo, grad_hi
         TYPE(C_PTR), VALUE                               :: grad_ptrs
         INTEGER(C_INT32_T)                               :: rc
      END FUNCTION cp2k_hpc_becke_eval_general

      FUNCTION cp2k_hpc_becke_charges_from_cache( &
         cache, ngrid, ncatom, nspins, dvol, rho_alpha, rho_beta, charges_out) &
         RESULT(rc) BIND(C, name='cp2k_hpc_becke_charges_from_cache')
         IMPORT :: C_DOUBLE, C_INT32_T, C_INT64_T, C_PTR
         TYPE(C_PTR), VALUE                               :: cache
         INTEGER(C_INT64_T), VALUE                        :: ngrid
         INTEGER(C_INT32_T), VALUE                        :: ncatom, nspins
         REAL(C_DOUBLE), VALUE                            :: dvol
         TYPE(C_PTR), VALUE                               :: rho_alpha, rho_beta
         REAL(C_DOUBLE), INTENT(OUT)                      :: charges_out(*)
         INTEGER(C_INT32_T)                               :: rc
      END FUNCTION cp2k_hpc_becke_charges_from_cache

      FUNCTION cp2k_hpc_becke_force_general( &
         natom, bo_lo, bo_hi, hmat, h_inv, dh, origin, perd, coords, cutoffs, &
         adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets, &
         group_atoms, group_coeffs, cavity_confine, eps_cavity, cavity, &
         cav_iz_lo, cav_iz_hi, nspins, rho_alpha, rho_beta, spin_weights, &
         integrated_out) RESULT(rc) BIND(C, name='cp2k_hpc_becke_force_general')
         IMPORT :: C_DOUBLE, C_INT32_T, C_PTR
         INTEGER(C_INT32_T), VALUE                        :: natom
         INTEGER(C_INT32_T), INTENT(IN)                   :: bo_lo(3), bo_hi(3)
         REAL(C_DOUBLE), INTENT(IN)                       :: hmat(3, 3), h_inv(3, 3), dh(3, 3), origin(3)
         INTEGER(C_INT32_T), INTENT(IN)                   :: perd(3)
         REAL(C_DOUBLE), INTENT(IN)                       :: coords(*), cutoffs(*)
         INTEGER(C_INT32_T), VALUE                        :: adjust
         TYPE(C_PTR), VALUE                               :: aij
         INTEGER(C_INT32_T), VALUE                        :: should_skip, ncatom
         TYPE(C_PTR), VALUE                               :: catoms
         INTEGER(C_INT32_T), VALUE                        :: ngroup
         INTEGER(C_INT32_T), INTENT(IN)                   :: group_offsets(*), group_atoms(*)
         REAL(C_DOUBLE), INTENT(IN)                       :: group_coeffs(*)
         INTEGER(C_INT32_T), VALUE                        :: cavity_confine
         REAL(C_DOUBLE), VALUE                            :: eps_cavity
         TYPE(C_PTR), VALUE                               :: cavity
         INTEGER(C_INT32_T), VALUE                        :: cav_iz_lo, cav_iz_hi, nspins
         TYPE(C_PTR), VALUE                               :: rho_alpha, rho_beta
         REAL(C_DOUBLE), INTENT(IN)                       :: spin_weights(*)
         REAL(C_DOUBLE), INTENT(OUT)                      :: integrated_out(*)
         INTEGER(C_INT32_T)                               :: rc
      END FUNCTION cp2k_hpc_becke_force_general

      FUNCTION cp2k_hpc_becke_atomic_charges_general( &
         natom, bo_lo, bo_hi, hmat, h_inv, dh, origin, perd, coords, cutoffs, &
         adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets, &
         group_atoms, group_coeffs, cavity_confine, eps_cavity, cavity, &
         cav_iz_lo, cav_iz_hi, nspins, dvol, rho_alpha, rho_beta, charges_out) &
         RESULT(rc) BIND(C, name='cp2k_hpc_becke_atomic_charges_general')
         IMPORT :: C_DOUBLE, C_INT32_T, C_PTR
         INTEGER(C_INT32_T), VALUE                        :: natom
         INTEGER(C_INT32_T), INTENT(IN)                   :: bo_lo(3), bo_hi(3)
         REAL(C_DOUBLE), INTENT(IN)                       :: hmat(3, 3), h_inv(3, 3), dh(3, 3), origin(3)
         INTEGER(C_INT32_T), INTENT(IN)                   :: perd(3)
         REAL(C_DOUBLE), INTENT(IN)                       :: coords(*), cutoffs(*)
         INTEGER(C_INT32_T), VALUE                        :: adjust
         TYPE(C_PTR), VALUE                               :: aij
         INTEGER(C_INT32_T), VALUE                        :: should_skip, ncatom
         TYPE(C_PTR), VALUE                               :: catoms
         INTEGER(C_INT32_T), VALUE                        :: ngroup
         INTEGER(C_INT32_T), INTENT(IN)                   :: group_offsets(*), group_atoms(*)
         REAL(C_DOUBLE), INTENT(IN)                       :: group_coeffs(*)
         INTEGER(C_INT32_T), VALUE                        :: cavity_confine
         REAL(C_DOUBLE), VALUE                            :: eps_cavity
         TYPE(C_PTR), VALUE                               :: cavity
         INTEGER(C_INT32_T), VALUE                        :: cav_iz_lo, cav_iz_hi, nspins
         REAL(C_DOUBLE), VALUE                            :: dvol
         TYPE(C_PTR), VALUE                               :: rho_alpha, rho_beta
         REAL(C_DOUBLE), INTENT(OUT)                      :: charges_out(*)
         INTEGER(C_INT32_T)                               :: rc
      END FUNCTION cp2k_hpc_becke_atomic_charges_general
   END INTERFACE

CONTAINS

! **************************************************************************************************
!> \brief Find the first and last active local Z planes, including any gaps between them.
!> \param cavity Gaussian confinement on the auxiliary grid
!> \param threshold minimum active value, as in the Becke tile driver
!> \param bounds inclusive grid indices, empty when no points are active
!> \param work optional number of active points for Mixed load balancing
! **************************************************************************************************
   SUBROUTINE becke_cavity_bounds(cavity, threshold, bounds, work)
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: cavity
      REAL(dp), INTENT(IN)                               :: threshold
      INTEGER, INTENT(OUT)                               :: bounds(2)
      INTEGER, OPTIONAL, INTENT(OUT)                     :: work

      INTEGER                                            :: k, active

      ASSOCIATE (grid => cavity%array)
         bounds = [UBOUND(grid, 3) + 1, LBOUND(grid, 3) - 1]
         IF (PRESENT(work)) work = 0
         DO k = LBOUND(grid, 3), UBOUND(grid, 3)
            IF (PRESENT(work)) THEN
               active = COUNT(grid(:, :, k) >= threshold)
               work = work + active
               IF (active == 0) CYCLE
            ELSE
               IF (.NOT. ANY(grid(:, :, k) >= threshold)) CYCLE
            END IF
            bounds(1) = MIN(bounds(1), k)
            bounds(2) = k
         END DO
      END ASSOCIATE
   END SUBROUTINE becke_cavity_bounds

! **************************************************************************************************
!> \brief Build the antisymmetric size adjustment once per constraint definition.
!> \param becke partition parameters
!> \param particles atomic coordinates and kinds
! **************************************************************************************************
   SUBROUTINE becke_setup_radii(becke, particles)
      TYPE(becke_constraint_type), INTENT(INOUT)         :: becke
      TYPE(particle_type), DIMENSION(:), INTENT(IN)      :: particles

      INTEGER                                            :: i, j, kind, n
      REAL(dp)                                           :: chi, u
      REAL(dp), ALLOCATABLE                              :: radius(:)

      IF (.NOT. becke%adjust .OR. ASSOCIATED(becke%aij)) RETURN
      n = SIZE(particles)
      ALLOCATE (radius(n), becke%aij(n, n))
      DO i = 1, n
         CALL get_atomic_kind(particles(i)%atomic_kind, kind_number=kind)
         radius(i) = becke%radii(kind)
         becke%aij(i, i) = 0.0_dp
         DO j = 1, i - 1
            chi = radius(j)/radius(i)
            u = (chi - 1.0_dp)/(chi + 1.0_dp)
            becke%aij(j, i) = MAX(-0.5_dp, MIN(0.5_dp, u/(u*u - 1.0_dp)))
            becke%aij(i, j) = -becke%aij(j, i)
         END DO
      END DO
   END SUBROUTINE becke_setup_radii

! **************************************************************************************************
!> \brief Pack atom coordinates and ragged groups. The PW lower global bound is physical zero.
!> \param args packed inputs
!> \param control constraint definitions
!> \param particles atomic coordinates
!> \param grid global PW grid
!> \param cell cell geometry and periodicity
!> \param cavity optionally compacted Gaussian mask
! **************************************************************************************************
   SUBROUTINE pack_inputs(args, control, particles, grid, cell, cavity)
      TYPE(becke_inputs), INTENT(OUT)                    :: args
      TYPE(cdft_control_type), INTENT(IN)                :: control
      TYPE(particle_type), DIMENSION(:), INTENT(IN)      :: particles
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      TYPE(cell_type), INTENT(IN)                        :: cell
      REAL(dp), DIMENSION(:, :, :), POINTER, OPTIONAL    :: cavity

      INTEGER                                            :: i, first, last, ng

      args%lo = grid%bounds_local(1, :)
      args%hi = grid%bounds_local(2, :)
      args%origin = -MATMUL(grid%dh, REAL(grid%bounds(1, :), dp))
      args%periodic = cell%perd
      ALLOCATE (args%coords(3, SIZE(particles)))
      DO i = 1, SIZE(particles)
         args%coords(:, i) = particles(i)%r
      END DO
      ng = SIZE(control%group)
      ALLOCATE (args%offsets(ng + 1))
      args%offsets(1) = 0
      DO i = 1, ng
         args%offsets(i + 1) = args%offsets(i) + SIZE(control%group(i)%atoms)
      END DO
      ALLOCATE (args%atoms(args%offsets(ng + 1)), args%coeff(args%offsets(ng + 1)))
      DO i = 1, ng
         first = args%offsets(i) + 1
         last = args%offsets(i + 1)
         args%atoms(first:last) = control%group(i)%atoms
         args%coeff(first:last) = control%group(i)%coeff
      END DO
      ASSOCIATE (becke => control%becke_control)
         args%adjust = MERGE(1, 0, becke%adjust)
         args%skip = MERGE(1, 0, becke%should_skip)
         args%confine = MERGE(1, 0, becke%cavity_confine)
         IF (becke%adjust) args%aij = C_LOC(becke%aij(1, 1))
         args%cav_lo = 1
         args%cav_hi = 0
         IF (.NOT. becke%cavity_confine) RETURN
         IF (PRESENT(cavity)) THEN
            CPASSERT(ASSOCIATED(cavity))
            args%cav_lo = LBOUND(cavity, 3)
            args%cav_hi = UBOUND(cavity, 3)
            IF (SIZE(cavity) > 0) args%cavity = C_LOC(cavity)
         ELSE
            args%cav_lo = args%lo(3)
            args%cav_hi = args%hi(3)
            args%cavity = C_LOC(becke%cavity%array)
         END IF
      END ASSOCIATE
   END SUBROUTINE pack_inputs

! **************************************************************************************************
!> \brief Fill QS groups or a single compact Mixed CDFT block.
!> \param control constraint definitions and output groups
!> \param particles atomic coordinates
!> \param grid PW grid
!> \param cell geometry
!> \param weight optional Mixed output block
!> \param gradients optional Mixed derivatives
!> \param cavity optional Mixed cavity
! **************************************************************************************************
   SUBROUTINE becke_build_weights(control, particles, grid, cell, weight, gradients, cavity)
      TYPE(cdft_control_type), INTENT(INOUT)             :: control
      TYPE(particle_type), DIMENSION(:), INTENT(IN)      :: particles
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      TYPE(cell_type), INTENT(IN)                        :: cell
      REAL(dp), DIMENSION(:, :, :), POINTER, OPTIONAL    :: weight, cavity
      REAL(dp), DIMENSION(:, :, :, :), POINTER, OPTIONAL :: gradients

      INTEGER                                            :: i, ng, nz_lo, nz_hi, rc, cache
      TYPE(becke_inputs)                                 :: a
      TYPE(C_PTR), ALLOCATABLE, TARGET                   :: w(:), grad(:)
      TYPE(C_PTR)                                        :: grad_ptr

      ng = SIZE(control%group)
      ALLOCATE (w(ng), grad(ng))
      grad_ptr = C_NULL_PTR
      nz_lo = 1
      nz_hi = 0
      cache = 0
      IF (PRESENT(weight)) THEN
         CPASSERT(ng == 1)
         IF (SIZE(weight) == 0) RETURN
         CALL pack_inputs(a, control, particles, grid, cell, cavity)
         a%lo = LBOUND(weight)
         a%hi = UBOUND(weight)
         w(1) = C_LOC(weight)
         IF (PRESENT(gradients)) THEN
            IF (ASSOCIATED(gradients)) THEN
               nz_lo = a%lo(3)
               nz_hi = a%hi(3)
               grad(1) = C_LOC(gradients)
               grad_ptr = C_LOC(grad(1))
            END IF
         END IF
      ELSE
         IF (control%save_pot .AND. control%becke_control%in_memory) THEN
            nz_lo = grid%bounds_local(1, 3)
            nz_hi = grid%bounds_local(2, 3)
            IF (control%becke_control%cavity_confine) THEN
               nz_lo = control%becke_control%confine_bounds(1)
               nz_hi = control%becke_control%confine_bounds(2)
            END IF
            DO i = 1, ng
               ASSOCIATE (bo => grid%bounds_local)
                  ALLOCATE (control%group(i)%gradients(3*SIZE(particles), bo(1, 1):bo(2, 1), bo(1, 2):bo(2, 2), nz_lo:nz_hi))
               END ASSOCIATE
               IF (SIZE(control%group(i)%gradients) > 0) grad(i) = C_LOC(control%group(i)%gradients)
            END DO
            IF (nz_hi >= nz_lo) grad_ptr = C_LOC(grad(1))
         END IF
         IF (ANY(grid%bounds_local(2, :) < grid%bounds_local(1, :))) RETURN
         CALL pack_inputs(a, control, particles, grid, cell)
         DO i = 1, ng
            w(i) = C_LOC(control%group(i)%weight%array)
         END DO
         cache = MERGE(1, 0, control%atomic_charges)
      END IF
      ASSOCIATE (b => control%becke_control)
         rc = cp2k_hpc_becke_eval_general(SIZE(particles), a%lo, a%hi, cell%hmat, cell%h_inv, grid%dh, &
                                          a%origin, a%periodic, a%coords, b%cutoffs, a%adjust, a%aij, a%skip, &
                                          control%natoms, C_LOC(control%atoms), ng, a%offsets, a%atoms, a%coeff, &
                                          a%confine, b%eps_cavity, a%cavity, a%cav_lo, a%cav_hi, w, C_NULL_PTR, &
                                          cache, b%charge_cache, nz_lo, nz_hi, grad_ptr)
      END ASSOCIATE
      IF (rc /= 0) CPABORT("Becke weight evaluation failed.")
   END SUBROUTINE becke_build_weights

! **************************************************************************************************
!> \brief Integrate all requested atomic charges, streaming if sparse storage was unavailable.
!> \param control CDFT definitions and cache
!> \param particles atomic coordinates
!> \param cell geometry
!> \param rho spin densities
!> \param charges local contributions by atom and spin
! **************************************************************************************************
   SUBROUTINE becke_integrate_charges(control, particles, cell, rho, charges)
      TYPE(cdft_control_type), INTENT(IN)                :: control
      TYPE(particle_type), DIMENSION(:), INTENT(IN)      :: particles
      TYPE(cell_type), INTENT(IN)                        :: cell
      TYPE(pw_r3d_rs_type), DIMENSION(:), INTENT(IN)     :: rho
      REAL(dp), DIMENSION(:, :), INTENT(OUT)             :: charges

      INTEGER                                            :: rc
      TYPE(becke_inputs)                                 :: a
      TYPE(C_PTR)                                        :: ra, rb

      charges = 0.0_dp
      IF (SIZE(rho(1)%array) == 0) RETURN
      ra = C_LOC(rho(1)%array)
      rb = C_NULL_PTR
      IF (SIZE(rho) == 2) rb = C_LOC(rho(2)%array)
      ASSOCIATE (b => control%becke_control, grid => rho(1)%pw_grid)
         IF (C_ASSOCIATED(b%charge_cache)) THEN
            rc = cp2k_hpc_becke_charges_from_cache(b%charge_cache, SIZE(rho(1)%array, KIND=C_INT64_T), &
                                                   control%natoms, SIZE(rho), grid%dvol, ra, rb, charges)
         ELSE
            CALL pack_inputs(a, control, particles, grid, cell)
            rc = cp2k_hpc_becke_atomic_charges_general(SIZE(particles), a%lo, a%hi, cell%hmat, cell%h_inv, grid%dh, &
                                                       a%origin, a%periodic, a%coords, b%cutoffs, a%adjust, a%aij, a%skip, &
                                                       control%natoms, C_LOC(control%atoms), SIZE(control%group), &
                                                       a%offsets, a%atoms, a%coeff, a%confine, b%eps_cavity, a%cavity, &
                                                       a%cav_lo, a%cav_hi, SIZE(rho), grid%dvol, ra, rb, charges)
         END IF
      END ASSOCIATE
      IF (rc /= 0) CPABORT("Becke charge integration failed.")
   END SUBROUTINE becke_integrate_charges

! **************************************************************************************************
!> \brief Stream weight derivatives against the local spin densities.
!> \param control constraint definitions
!> \param particles atomic coordinates
!> \param cell geometry
!> \param rho spin densities
!> \param spin spin factors with quadrature weights
!> \param integrated local contributions by direction, atom and group
! **************************************************************************************************
   SUBROUTINE becke_integrate_force(control, particles, cell, rho, spin, integrated)
      TYPE(cdft_control_type), INTENT(IN)                :: control
      TYPE(particle_type), DIMENSION(:), INTENT(IN)      :: particles
      TYPE(cell_type), INTENT(IN)                        :: cell
      TYPE(pw_r3d_rs_type), DIMENSION(:), INTENT(IN)     :: rho
      REAL(dp), DIMENSION(:, :), INTENT(IN)              :: spin
      REAL(dp), DIMENSION(:, :, :), INTENT(OUT)          :: integrated

      INTEGER                                            :: rc
      TYPE(becke_inputs)                                 :: a
      TYPE(C_PTR)                                        :: rb

      integrated = 0.0_dp
      IF (SIZE(rho(1)%array) == 0) RETURN
      rb = C_NULL_PTR
      IF (SIZE(rho) == 2) rb = C_LOC(rho(2)%array)
      ASSOCIATE (b => control%becke_control, grid => rho(1)%pw_grid)
         CALL pack_inputs(a, control, particles, grid, cell)
         rc = cp2k_hpc_becke_force_general(SIZE(particles), a%lo, a%hi, cell%hmat, cell%h_inv, grid%dh, &
                                           a%origin, a%periodic, a%coords, b%cutoffs, a%adjust, a%aij, a%skip, &
                                           control%natoms, C_LOC(control%atoms), SIZE(control%group), a%offsets, &
                                           a%atoms, a%coeff, a%confine, b%eps_cavity, a%cavity, a%cav_lo, a%cav_hi, &
                                           SIZE(rho), C_LOC(rho(1)%array), rb, spin, integrated)
      END ASSOCIATE
      IF (rc /= 0) CPABORT("Becke force integration failed.")
   END SUBROUTINE becke_integrate_force

END MODULE qs_cdft_becke
