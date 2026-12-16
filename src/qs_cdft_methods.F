!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Subroutines for building CDFT constraints
!> \par   History
!>                 separated from et_coupling [03.2017]
!> \author Nico Holmberg [03.2017]
! **************************************************************************************************
MODULE qs_cdft_methods
   USE ao_util,                         ONLY: exp_radius_very_extended
   USE atomic_kind_types,               ONLY: atomic_kind_type,&
                                              get_atomic_kind,&
                                              get_atomic_kind_set
   USE cell_types,                      ONLY: cell_type,&
                                              pbc
   USE cp_control_types,                ONLY: dft_control_type
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_type
   USE cp_output_handling,              ONLY: cp_print_key_finished_output,&
                                              cp_print_key_unit_nr
   USE cp_realspace_grid_cube,          ONLY: cp_cube_to_pw
   USE grid_api,                        ONLY: GRID_FUNC_AB,&
                                              collocate_pgf_product
   USE hirshfeld_types,                 ONLY: hirshfeld_type
   USE input_constants,                 ONLY: cdft_alpha_constraint,&
                                              cdft_beta_constraint,&
                                              cdft_charge_constraint,&
                                              cdft_magnetization_constraint,&
                                              outer_scf_becke_constraint,&
                                              outer_scf_hirshfeld_constraint
   USE input_section_types,             ONLY: section_vals_get_subs_vals,&
                                              section_vals_type
   USE ISO_C_BINDING,                   ONLY: C_ASSOCIATED,&
                                              C_DOUBLE,&
                                              C_INT32_T,&
                                              C_INT64_T,&
                                              C_LOC,&
                                              C_NULL_PTR,&
                                              C_PTR
   USE kahan_sum,                       ONLY: accurate_dot_product
   USE kinds,                           ONLY: dp
   USE message_passing,                 ONLY: mp_para_env_type
   USE particle_types,                  ONLY: particle_type
   USE pw_env_types,                    ONLY: pw_env_get,&
                                              pw_env_type
   USE pw_methods,                      ONLY: pw_axpy,&
                                              pw_copy,&
                                              pw_integral_ab,&
                                              pw_integrate_function,&
                                              pw_set,&
                                              pw_zero
   USE pw_pool_types,                   ONLY: pw_pool_type
   USE pw_types,                        ONLY: pw_r3d_rs_type
   USE qs_cdft_types,                   ONLY: becke_constraint_type,&
                                              cdft_control_type,&
                                              cdft_group_type,&
                                              cp2k_hpc_becke_charge_cache_destroy,&
                                              hirshfeld_constraint_type
   USE qs_cdft_utils,                   ONLY: becke_constraint_init,&
                                              cdft_constraint_print,&
                                              cdft_print_hirshfeld_density,&
                                              hfun_scale,&
                                              hirshfeld_constraint_init
   USE qs_energy_types,                 ONLY: qs_energy_type
   USE qs_environment_types,            ONLY: get_qs_env,&
                                              qs_environment_type
   USE qs_force_types,                  ONLY: qs_force_type
   USE qs_kind_types,                   ONLY: get_qs_kind,&
                                              qs_kind_type
   USE qs_rho0_types,                   ONLY: get_rho0_mpole,&
                                              mpole_rho_atom,&
                                              rho0_mpole_type
   USE qs_rho_types,                    ONLY: qs_rho_get,&
                                              qs_rho_type
   USE qs_subsys_types,                 ONLY: qs_subsys_get,&
                                              qs_subsys_type
   USE realspace_grid_types,            ONLY: realspace_grid_desc_type,&
                                              realspace_grid_type,&
                                              rs_grid_create,&
                                              rs_grid_release,&
                                              rs_grid_zero,&
                                              transfer_rs2pw
#include "./base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'qs_cdft_methods'
   LOGICAL, PARAMETER, PRIVATE          :: debug_this_module = .FALSE.

! *** Public subroutines ***

   PUBLIC :: becke_constraint, cp2k_hpc_becke_enabled, hirshfeld_constraint

   INTERFACE
      FUNCTION cp2k_hpc_becke_weight_and_cache( &
         natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs, &
         adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets, &
         group_atoms, group_coeffs, cavity_confine, eps_cavity, cavity, &
         cav_iz_lo, cav_iz_hi, compute_charges, weight_ptrs, charge_ptrs, &
         build_cache, cache_out) &
         RESULT(rc) BIND(C, name='cp2k_hpc_becke_weight_and_cache')
         IMPORT :: C_DOUBLE, C_INT32_T, C_PTR
         INTEGER(C_INT32_T), VALUE                        :: natom
         INTEGER(C_INT32_T), INTENT(IN)                   :: bo_lo(3), bo_hi(3)
         REAL(C_DOUBLE), INTENT(IN)                       :: dr(3), shift(3), cell_diag(3)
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
         INTEGER(C_INT32_T), VALUE                        :: cav_iz_lo, cav_iz_hi, compute_charges
         TYPE(C_PTR), INTENT(IN)                          :: weight_ptrs(*)
         TYPE(C_PTR), VALUE                               :: charge_ptrs
         INTEGER(C_INT32_T), VALUE                        :: build_cache
         TYPE(C_PTR), INTENT(INOUT)                       :: cache_out
         INTEGER(C_INT32_T)                               :: rc
      END FUNCTION cp2k_hpc_becke_weight_and_cache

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

      FUNCTION cp2k_hpc_becke_force_streaming( &
         natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs, &
         adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets, &
         group_atoms, group_coeffs, cavity_confine, eps_cavity, cavity, &
         cav_iz_lo, cav_iz_hi, nspins, rho_alpha, rho_beta, spin_weights, &
         integrated_out) RESULT(rc) BIND(C, name='cp2k_hpc_becke_force_streaming')
         IMPORT :: C_DOUBLE, C_INT32_T, C_PTR
         INTEGER(C_INT32_T), VALUE                        :: natom
         INTEGER(C_INT32_T), INTENT(IN)                   :: bo_lo(3), bo_hi(3)
         REAL(C_DOUBLE), INTENT(IN)                       :: dr(3), shift(3), cell_diag(3)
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
      END FUNCTION cp2k_hpc_becke_force_streaming

      FUNCTION cp2k_hpc_becke_atomic_charges_streaming( &
         natom, bo_lo, bo_hi, dr, shift, cell_diag, perd, coords, cutoffs, &
         adjust, aij, should_skip, ncatom, catoms, ngroup, group_offsets, &
         group_atoms, group_coeffs, cavity_confine, eps_cavity, cavity, &
         cav_iz_lo, cav_iz_hi, nspins, dvol, rho_alpha, rho_beta, charges_out) &
         RESULT(rc) BIND(C, name='cp2k_hpc_becke_atomic_charges_streaming')
         IMPORT :: C_DOUBLE, C_INT32_T, C_PTR
         INTEGER(C_INT32_T), VALUE                        :: natom
         INTEGER(C_INT32_T), INTENT(IN)                   :: bo_lo(3), bo_hi(3)
         REAL(C_DOUBLE), INTENT(IN)                       :: dr(3), shift(3), cell_diag(3)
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
      END FUNCTION cp2k_hpc_becke_atomic_charges_streaming
   END INTERFACE

CONTAINS

! **************************************************************************************************
!> \brief Driver routine for calculating a Becke constraint
!> \param qs_env the qs_env where to build the constraint
!> \param calc_pot if the potential needs to be recalculated or just integrated
!> \param calculate_forces logical if potential has to be calculated or only_energy
!> \par   History
!>        Created 01.2007 [fschiff]
!>        Extended functionality 12/15-12/16 [Nico Holmberg]
! **************************************************************************************************
   SUBROUTINE becke_constraint(qs_env, calc_pot, calculate_forces)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      LOGICAL                                            :: calc_pot, calculate_forces

      CHARACTER(len=*), PARAMETER                        :: routineN = 'becke_constraint'

      INTEGER                                            :: handle
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(dft_control_type), POINTER                    :: dft_control

      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, dft_control=dft_control)
      cdft_control => dft_control%qs_control%cdft_control
      IF (dft_control%qs_control%cdft .AND. cdft_control%type == outer_scf_becke_constraint) THEN
         IF (calc_pot) THEN
            ! Initialize the Becke constraint environment
            CALL becke_constraint_init(qs_env)
            ! Calculate the Becke weight function and possibly the gradients
            CALL becke_constraint_low(qs_env)
         END IF
         ! Integrate the Becke constraint
         CALL cdft_constraint_integrate(qs_env)
         ! Calculate forces
         IF (calculate_forces) CALL cdft_constraint_force(qs_env)
      END IF
      CALL timestop(handle)

   END SUBROUTINE becke_constraint

! **************************************************************************************************
!> \brief Check whether C++20 Becke kernels are enabled (CP2K_HPC_CDFT_BECKE, default true).
!> \return .TRUE. unless disabled by environment variable
! **************************************************************************************************
   FUNCTION cp2k_hpc_becke_enabled() RESULT(enabled)
      LOGICAL                                            :: enabled

      CHARACTER(len=16)                                  :: env_val
      INTEGER                                            :: env_len, env_stat

      enabled = .TRUE.
      env_val = ''
      CALL GET_ENVIRONMENT_VARIABLE("CP2K_HPC_CDFT_BECKE", env_val, LENGTH=env_len, STATUS=env_stat)
      IF (env_stat == 0 .AND. env_len > 0) THEN
         SELECT CASE (TRIM(ADJUSTL(env_val)))
         CASE ('0', 'f', 'F', 'false', 'FALSE', 'off', 'OFF', 'no', 'NO')
            enabled = .FALSE.
         END SELECT
      END IF
   END FUNCTION cp2k_hpc_becke_enabled

! **************************************************************************************************
!> \brief Pack orthorhombic Becke geometry, group CSR arrays, and optional cavity/aij pointers.
!> \param natom ...
!> \param cell ...
!> \param particle_set ...
!> \param cdft_control ...
!> \param becke_control ...
!> \param bo ...
!> \param dr_in ...
!> \param np ...
!> \param bo_lo ...
!> \param bo_hi ...
!> \param dr_c ...
!> \param shift_c ...
!> \param cell_diag ...
!> \param perd_c ...
!> \param coords ...
!> \param cutoffs_c ...
!> \param catoms_c ...
!> \param catoms_ptr ...
!> \param group_offsets ...
!> \param group_atoms ...
!> \param group_coeffs ...
!> \param aij_ptr ...
!> \param cav_ptr ...
!> \param cav_iz_lo ...
!> \param cav_iz_hi ...
! **************************************************************************************************
   SUBROUTINE cdft_becke_pack_inputs(natom, cell, particle_set, cdft_control, becke_control, &
                                     bo, dr_in, np, bo_lo, bo_hi, dr_c, shift_c, cell_diag, &
                                     perd_c, coords, cutoffs_c, catoms_c, catoms_ptr, &
                                     group_offsets, group_atoms, group_coeffs, aij_ptr, &
                                     cav_ptr, cav_iz_lo, cav_iz_hi)
      INTEGER, INTENT(IN)                                :: natom
      TYPE(cell_type), POINTER                           :: cell
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(becke_constraint_type), POINTER               :: becke_control
      INTEGER, DIMENSION(2, 3), INTENT(IN)               :: bo
      REAL(kind=dp), DIMENSION(3), INTENT(IN)            :: dr_in
      INTEGER, DIMENSION(3), INTENT(IN)                  :: np
      INTEGER(C_INT32_T), INTENT(OUT)                    :: bo_lo(3), bo_hi(3), perd_c(3)
      REAL(C_DOUBLE), INTENT(OUT)                        :: dr_c(3), shift_c(3), cell_diag(3)
      REAL(C_DOUBLE), ALLOCATABLE, INTENT(OUT)           :: coords(:, :), cutoffs_c(:), group_coeffs(:)
      INTEGER(C_INT32_T), ALLOCATABLE, TARGET, &
         INTENT(OUT)                                     :: catoms_c(:)
      INTEGER(C_INT32_T), ALLOCATABLE, INTENT(OUT)       :: group_offsets(:), group_atoms(:)
      TYPE(C_PTR), INTENT(OUT)                           :: catoms_ptr, aij_ptr, cav_ptr
      INTEGER(C_INT32_T), INTENT(OUT)                    :: cav_iz_lo, cav_iz_hi

      INTEGER                                            :: i, igroup, ncat, ng, off, sz, tot_g

      bo_lo(1:3) = INT(bo(1, 1:3), C_INT32_T)
      bo_hi(1:3) = INT(bo(2, 1:3), C_INT32_T)
      DO i = 1, 3
         dr_c(i) = REAL(dr_in(i), C_DOUBLE)
         shift_c(i) = REAL(-REAL(MODULO(np(i), 2), dp)*dr_in(i)/2.0_dp, C_DOUBLE)
         cell_diag(i) = REAL(cell%hmat(i, i), C_DOUBLE)
         perd_c(i) = INT(cell%perd(i), C_INT32_T)
      END DO

      ALLOCATE (coords(3, natom), cutoffs_c(natom))
      DO i = 1, natom
         coords(1:3, i) = REAL(particle_set(i)%r(1:3), C_DOUBLE)
         cutoffs_c(i) = REAL(becke_control%cutoffs(i), C_DOUBLE)
      END DO

      ncat = cdft_control%natoms
      ALLOCATE (catoms_c(MAX(ncat, 1)))
      catoms_ptr = C_NULL_PTR
      IF (ncat > 0) THEN
         catoms_c(1:ncat) = INT(cdft_control%atoms(1:ncat), C_INT32_T)
         catoms_ptr = C_LOC(catoms_c(1))
      END IF

      ng = SIZE(cdft_control%group)
      tot_g = 0
      DO igroup = 1, ng
         tot_g = tot_g + SIZE(cdft_control%group(igroup)%atoms)
      END DO
      ALLOCATE (group_offsets(ng + 1), group_atoms(MAX(tot_g, 1)), group_coeffs(MAX(tot_g, 1)))
      off = 0
      group_offsets(1) = 0_C_INT32_T
      DO igroup = 1, ng
         sz = SIZE(cdft_control%group(igroup)%atoms)
         IF (sz > 0) THEN
            group_atoms(off + 1:off + sz) = INT(cdft_control%group(igroup)%atoms(1:sz), C_INT32_T)
            group_coeffs(off + 1:off + sz) = REAL(cdft_control%group(igroup)%coeff(1:sz), C_DOUBLE)
         END IF
         off = off + sz
         group_offsets(igroup + 1) = INT(off, C_INT32_T)
      END DO

      aij_ptr = C_NULL_PTR
      IF (becke_control%adjust .AND. ASSOCIATED(becke_control%aij)) THEN
         IF (SIZE(becke_control%aij) > 0) THEN
            aij_ptr = C_LOC(becke_control%aij(LBOUND(becke_control%aij, 1), &
                                              LBOUND(becke_control%aij, 2)))
         END IF
      END IF

      cav_ptr = C_NULL_PTR
      cav_iz_lo = 1_C_INT32_T
      cav_iz_hi = 0_C_INT32_T
      IF (becke_control%cavity_confine) THEN
         IF (ASSOCIATED(becke_control%cavity_mat)) THEN
            cav_iz_lo = INT(LBOUND(becke_control%cavity_mat, 3), C_INT32_T)
            cav_iz_hi = INT(UBOUND(becke_control%cavity_mat, 3), C_INT32_T)
            IF (SIZE(becke_control%cavity_mat) > 0) THEN
               cav_ptr = C_LOC(becke_control%cavity_mat(LBOUND(becke_control%cavity_mat, 1), &
                                                        LBOUND(becke_control%cavity_mat, 2), &
                                                        INT(cav_iz_lo)))
            END IF
         ELSE IF (ASSOCIATED(becke_control%cavity%array)) THEN
            cav_iz_lo = INT(bo(1, 3), C_INT32_T)
            cav_iz_hi = INT(bo(2, 3), C_INT32_T)
            IF (SIZE(becke_control%cavity%array) > 0) THEN
               cav_ptr = C_LOC(becke_control%cavity%array(LBOUND(becke_control%cavity%array, 1), &
                                                          LBOUND(becke_control%cavity%array, 2), &
                                                          LBOUND(becke_control%cavity%array, 3)))
            END IF
         END IF
      END IF
   END SUBROUTINE cdft_becke_pack_inputs

! **************************************************************************************************
!> \brief Zero-OOM C++20 streaming atomic charge path for orthorhombic Becke CDFT constraints.
!> \param qs_env ...
!> \param nspins ...
!> \param rho_alpha ...
!> \param rho_beta ...
!> \param dvol ...
!> \param charges_out ...
! **************************************************************************************************
   SUBROUTINE cdft_becke_integrate_charges_fast(qs_env, nspins, rho_alpha, rho_beta, dvol, charges_out)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      INTEGER, INTENT(IN)                                :: nspins
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_alpha
      TYPE(pw_r3d_rs_type), INTENT(IN), OPTIONAL         :: rho_beta
      REAL(kind=dp), INTENT(IN)                          :: dvol
      REAL(kind=dp), DIMENSION(:, :), INTENT(INOUT)      :: charges_out

      CHARACTER(len=*), PARAMETER :: routineN = 'cdft_becke_integrate_charges_fast'

      INTEGER                                            :: handle, iatom, natom, ncat, np(3), nx, ny, nz
      INTEGER(C_INT64_T)                                 :: ngrid_c
      INTEGER(C_INT32_T)                                 :: adj_i, bo_hi(3), bo_lo(3), cav_hi, &
                                                            cav_lo, cav_on, nsp, perd_c(3), rc, &
                                                            skp_i
      INTEGER(C_INT32_T), ALLOCATABLE                    :: group_atoms(:), group_offsets(:)
      INTEGER(C_INT32_T), ALLOCATABLE, TARGET            :: catoms_c(:)
      INTEGER, DIMENSION(2, 3)                           :: bo
      REAL(C_DOUBLE)                                     :: cell_diag(3), dr_c(3), eps_c, shift_c(3)
      REAL(C_DOUBLE), ALLOCATABLE                        :: charges_flat(:), coords(:, :), &
                                                            cutoffs_c(:), group_coeffs(:)
      REAL(kind=dp)                                      :: dr(3)
      TYPE(becke_constraint_type), POINTER               :: becke_control
      TYPE(C_PTR)                                        :: aij_ptr, catoms_ptr, cav_ptr, ra_ptr, &
                                                            rb_ptr
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set

      NULLIFY (cell, dft_control, particle_set, cdft_control, becke_control, group)
      CALL timeset(routineN, handle)
      charges_out = 0.0_dp
      CALL get_qs_env(qs_env, &
                      natom=natom, &
                      particle_set=particle_set, &
                      cell=cell, &
                      dft_control=dft_control)
      cdft_control => dft_control%qs_control%cdft_control
      becke_control => cdft_control%becke_control
      group => cdft_control%group
      ncat = cdft_control%natoms
      IF (ncat <= 0 .OR. natom <= 0 .OR. SIZE(group) <= 0) THEN
         CALL timestop(handle)
         RETURN
      END IF

      bo = group(1)%weight%pw_grid%bounds_local
      dr = group(1)%weight%pw_grid%dr
      np = group(1)%weight%pw_grid%npts
      nx = bo(2, 1) - bo(1, 1) + 1
      ny = bo(2, 2) - bo(1, 2) + 1
      nz = bo(2, 3) - bo(1, 3) + 1

      IF (nx > 0 .AND. ny > 0 .AND. nz > 0 .AND. ASSOCIATED(rho_alpha%array)) THEN
         IF (SIZE(rho_alpha%array) > 0) THEN
            ALLOCATE (charges_flat(ncat*nspins))
            ra_ptr = C_LOC(rho_alpha%array(LBOUND(rho_alpha%array, 1), &
                                           LBOUND(rho_alpha%array, 2), &
                                           LBOUND(rho_alpha%array, 3)))
            rb_ptr = C_NULL_PTR
            IF (nspins >= 2 .AND. PRESENT(rho_beta)) THEN
               IF (ASSOCIATED(rho_beta%array)) THEN
                  IF (SIZE(rho_beta%array) > 0) THEN
                     rb_ptr = C_LOC(rho_beta%array(LBOUND(rho_beta%array, 1), &
                                                   LBOUND(rho_beta%array, 2), &
                                                   LBOUND(rho_beta%array, 3)))
                  END IF
               END IF
            END IF
            nsp = INT(nspins, C_INT32_T)
            ngrid_c = INT(nx, C_INT64_T)*INT(ny, C_INT64_T)*INT(nz, C_INT64_T)
            IF (C_ASSOCIATED(becke_control%charge_cache)) THEN
               rc = cp2k_hpc_becke_charges_from_cache( &
                    becke_control%charge_cache, ngrid_c, INT(ncat, C_INT32_T), &
                    nsp, REAL(dvol, C_DOUBLE), ra_ptr, rb_ptr, charges_flat)
               IF (rc /= 0_C_INT32_T) &
                  CPABORT("C++20 cached Becke charges kernel failed (args).")
            ELSE
               CALL cdft_becke_pack_inputs(natom, cell, particle_set, cdft_control, becke_control, &
                                           bo, dr, np, bo_lo, bo_hi, dr_c, shift_c, cell_diag, &
                                           perd_c, coords, cutoffs_c, catoms_c, catoms_ptr, &
                                           group_offsets, group_atoms, group_coeffs, aij_ptr, &
                                           cav_ptr, cav_lo, cav_hi)
               adj_i = MERGE(1_C_INT32_T, 0_C_INT32_T, becke_control%adjust)
               skp_i = MERGE(1_C_INT32_T, 0_C_INT32_T, becke_control%should_skip)
               cav_on = MERGE(1_C_INT32_T, 0_C_INT32_T, becke_control%cavity_confine)
               eps_c = REAL(becke_control%eps_cavity, C_DOUBLE)
               rc = cp2k_hpc_becke_atomic_charges_streaming( &
                    INT(natom, C_INT32_T), bo_lo, bo_hi, dr_c, shift_c, cell_diag, perd_c, &
                    coords, cutoffs_c, adj_i, aij_ptr, skp_i, INT(ncat, C_INT32_T), &
                    catoms_ptr, INT(SIZE(group), C_INT32_T), group_offsets, group_atoms, &
                    group_coeffs, cav_on, eps_c, cav_ptr, cav_lo, cav_hi, nsp, &
                    REAL(dvol, C_DOUBLE), ra_ptr, rb_ptr, charges_flat)
               IF (rc /= 0_C_INT32_T) &
                  CPABORT("C++20 streaming Becke charges kernel failed (alloc/args).")
               DEALLOCATE (coords, cutoffs_c, catoms_c, group_offsets, group_atoms, group_coeffs)
            END IF
            DO iatom = 1, ncat
               charges_out(iatom, 1) = REAL(charges_flat(iatom), dp)
               IF (nspins >= 2) charges_out(iatom, 2) = REAL(charges_flat(ncat + iatom), dp)
            END DO
            DEALLOCATE (charges_flat)
         END IF
      END IF
      CALL timestop(handle)
   END SUBROUTINE cdft_becke_integrate_charges_fast

! **************************************************************************************************
!> \brief Zero-OOM C++20 streaming force path for orthorhombic Becke CDFT constraints.
!> \param qs_env ...
!> \param force ...
!> \param strength ...
!> \param atom_of_kind ...
!> \param kind_of ...
! **************************************************************************************************
   SUBROUTINE cdft_becke_constraint_force_fast(qs_env, force, strength, atom_of_kind, kind_of)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_force_type), DIMENSION(:), POINTER         :: force
      REAL(kind=dp), INTENT(IN)                          :: strength(:)
      INTEGER, INTENT(IN)                                :: atom_of_kind(:), kind_of(:)

      CHARACTER(len=*), PARAMETER :: routineN = 'cdft_becke_constraint_force_fast'

      INTEGER                                            :: handle, i, iatom, igroup, ikind, natom, &
                                                            ng, np(3), nx, ny, nz
      INTEGER(C_INT32_T)                                 :: adj_i, bo_hi(3), bo_lo(3), cav_hi, &
                                                            cav_lo, cav_on, nsp, perd_c(3), rc, &
                                                            skp_i
      INTEGER(C_INT32_T), ALLOCATABLE                    :: group_atoms(:), group_offsets(:)
      INTEGER(C_INT32_T), ALLOCATABLE, TARGET            :: catoms_c(:)
      INTEGER, DIMENSION(2, 3)                           :: bo
      REAL(C_DOUBLE)                                     :: cell_diag(3), dr_c(3), eps_c, shift_c(3)
      REAL(C_DOUBLE), ALLOCATABLE                        :: coords(:, :), cutoffs_c(:), &
                                                            group_coeffs(:), integrated_flat(:), &
                                                            spin_weights(:)
      REAL(kind=dp)                                      :: dr(3), dvol
      TYPE(becke_constraint_type), POINTER               :: becke_control
      TYPE(C_PTR)                                        :: aij_ptr, catoms_ptr, cav_ptr, ra_ptr, &
                                                            rb_ptr
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(qs_rho_type), POINTER                         :: rho

      NULLIFY (cell, para_env, dft_control, particle_set, rho, rho_r, &
               cdft_control, becke_control, group)
      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, &
                      natom=natom, &
                      particle_set=particle_set, &
                      cell=cell, &
                      rho=rho, &
                      dft_control=dft_control, &
                      para_env=para_env)
      CALL qs_rho_get(rho, rho_r=rho_r)
      cdft_control => dft_control%qs_control%cdft_control
      becke_control => cdft_control%becke_control
      group => cdft_control%group
      ng = SIZE(group)

      bo = group(1)%weight%pw_grid%bounds_local
      dvol = group(1)%weight%pw_grid%dvol
      dr = group(1)%weight%pw_grid%dr
      np = group(1)%weight%pw_grid%npts
      nx = bo(2, 1) - bo(1, 1) + 1
      ny = bo(2, 2) - bo(1, 2) + 1
      nz = bo(2, 3) - bo(1, 3) + 1

      IF (nx > 0 .AND. ny > 0 .AND. nz > 0 .AND. ASSOCIATED(rho_r(1)%array)) THEN
         IF (SIZE(rho_r(1)%array) > 0) THEN
            CALL cdft_becke_pack_inputs(natom, cell, particle_set, cdft_control, becke_control, &
                                        bo, dr, np, bo_lo, bo_hi, dr_c, shift_c, cell_diag, &
                                        perd_c, coords, cutoffs_c, catoms_c, catoms_ptr, &
                                        group_offsets, group_atoms, group_coeffs, aij_ptr, &
                                        cav_ptr, cav_lo, cav_hi)
            ALLOCATE (spin_weights(2*ng), integrated_flat(3*natom*ng))
            DO igroup = 1, ng
               SELECT CASE (group(igroup)%constraint_type)
               CASE (cdft_charge_constraint)
                  spin_weights(2*igroup - 1) = REAL(dvol, C_DOUBLE)
                  spin_weights(2*igroup) = REAL(MERGE(dvol, 0.0_dp, dft_control%nspins >= 2), C_DOUBLE)
               CASE (cdft_magnetization_constraint)
                  spin_weights(2*igroup - 1) = REAL(dvol, C_DOUBLE)
                  spin_weights(2*igroup) = REAL(-dvol, C_DOUBLE)
               CASE (cdft_alpha_constraint)
                  spin_weights(2*igroup - 1) = REAL(dvol, C_DOUBLE)
                  spin_weights(2*igroup) = 0.0_C_DOUBLE
               CASE (cdft_beta_constraint)
                  spin_weights(2*igroup - 1) = 0.0_C_DOUBLE
                  spin_weights(2*igroup) = REAL(dvol, C_DOUBLE)
               CASE DEFAULT
                  CPABORT("Unknown constraint type.")
               END SELECT
            END DO
            ra_ptr = C_LOC(rho_r(1)%array(LBOUND(rho_r(1)%array, 1), &
                                          LBOUND(rho_r(1)%array, 2), &
                                          LBOUND(rho_r(1)%array, 3)))
            rb_ptr = C_NULL_PTR
            IF (dft_control%nspins >= 2 .AND. SIZE(rho_r) >= 2) THEN
               IF (ASSOCIATED(rho_r(2)%array)) THEN
                  IF (SIZE(rho_r(2)%array) > 0) THEN
                     rb_ptr = C_LOC(rho_r(2)%array(LBOUND(rho_r(2)%array, 1), &
                                                   LBOUND(rho_r(2)%array, 2), &
                                                   LBOUND(rho_r(2)%array, 3)))
                  END IF
               END IF
            END IF
            adj_i = MERGE(1_C_INT32_T, 0_C_INT32_T, becke_control%adjust)
            skp_i = MERGE(1_C_INT32_T, 0_C_INT32_T, becke_control%should_skip)
            cav_on = MERGE(1_C_INT32_T, 0_C_INT32_T, becke_control%cavity_confine)
            eps_c = REAL(becke_control%eps_cavity, C_DOUBLE)
            nsp = INT(dft_control%nspins, C_INT32_T)
            rc = cp2k_hpc_becke_force_streaming( &
                 INT(natom, C_INT32_T), bo_lo, bo_hi, dr_c, shift_c, cell_diag, perd_c, &
                 coords, cutoffs_c, adj_i, aij_ptr, skp_i, INT(cdft_control%natoms, C_INT32_T), &
                 catoms_ptr, INT(ng, C_INT32_T), group_offsets, group_atoms, group_coeffs, &
                 cav_on, eps_c, cav_ptr, cav_lo, cav_hi, nsp, ra_ptr, rb_ptr, spin_weights, &
                 integrated_flat)
            IF (rc /= 0_C_INT32_T) &
               CPABORT("C++20 streaming Becke force kernel failed (allocation or invalid args).")
            DO igroup = 1, ng
               DO iatom = 1, natom
                  group(igroup)%integrated(1:3, iatom) = &
                     REAL(integrated_flat(3*natom*(igroup - 1) + 3*(iatom - 1) + 1: &
                                          3*natom*(igroup - 1) + 3*(iatom - 1) + 3), dp)
               END DO
            END DO
            DEALLOCATE (coords, cutoffs_c, catoms_c, group_offsets, group_atoms, group_coeffs, &
                        spin_weights, integrated_flat)
         END IF
      END IF

      DO igroup = 1, ng
         CALL para_env%sum(group(igroup)%integrated)
      END DO
      IF (para_env%is_source()) THEN
         DO igroup = 1, ng
            DO iatom = 1, natom
               ikind = kind_of(iatom)
               i = atom_of_kind(iatom)
               force(ikind)%rho_elec(:, i) = force(ikind)%rho_elec(:, i) + &
                                             group(igroup)%integrated(:, iatom)*strength(igroup)
            END DO
         END DO
      END IF

      CALL timestop(handle)
   END SUBROUTINE cdft_becke_constraint_force_fast

! **************************************************************************************************
!> \brief Low level routine to build a Becke weight function and its gradients
!> \param qs_env the qs_env where to build the constraint
!> \param just_gradients optional logical which determines if only the gradients should be calculated
!> \par   History
!>        Created 03.2017 [Nico Holmberg]
! **************************************************************************************************
   SUBROUTINE becke_constraint_low(qs_env, just_gradients)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      LOGICAL, OPTIONAL                                  :: just_gradients

      CHARACTER(len=*), PARAMETER :: routineN = 'becke_constraint_low'

      INTEGER                                            :: cav_iz_hi, cav_iz_lo, handle, i, iatom, &
                                                            igroup, ind(3), ip, j, jatom, jp, k, &
                                                            natom, ng, np(3), nskipped, nx, ny, nz
      INTEGER(C_INT32_T)                                 :: adj_c, bo_hi_c(3), bo_lo_c(3), &
                                                            build_cache_c, cav_hi_c, cav_lo_c, &
                                                            cav_on_c, chg_c, perd_c(3), rc, skp_c
      INTEGER(C_INT32_T), ALLOCATABLE                    :: group_atoms(:), group_offsets(:)
      INTEGER(C_INT32_T), ALLOCATABLE, TARGET            :: catoms_c(:)
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: catom
      INTEGER, DIMENSION(2, 3)                           :: bo, bo_conf
      LOGICAL                                            :: in_memory, my_just_gradients
      LOGICAL, ALLOCATABLE, DIMENSION(:)                 :: is_constraint, skip_me
      LOGICAL, ALLOCATABLE, DIMENSION(:, :)              :: atom_in_group
      REAL(C_DOUBLE)                                     :: cell_diag_c(3), dr_c(3), shift_c(3)
      REAL(C_DOUBLE), ALLOCATABLE                        :: coords_c(:, :), cutoffs_c(:), &
                                                            group_coeffs(:)
      REAL(kind=dp)                                      :: dist1, dist2, dmyexp, dvol, eps_cavity, &
                                                            my1, my1_homo, myexp, sum_cell_f_all, &
                                                            th, tmp_const
      REAL(kind=dp), ALLOCATABLE, DIMENSION(:)           :: cell_functions, ds_dR_i, ds_dR_j, &
                                                            sum_cell_f_group
      REAL(kind=dp), ALLOCATABLE, DIMENSION(:, :)        :: d_sum_Pm_dR, dP_i_dRi
      REAL(kind=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: dP_i_dRj
      REAL(kind=dp), DIMENSION(3)                        :: cell_v, dist_vec, dmy_dR_i, dmy_dR_j, &
                                                            dr, dr1_r2, dr_i_dR, dr_ij_dR, &
                                                            dr_j_dR, grid_p, r, r1, shift
      REAL(KIND=dp), DIMENSION(:), POINTER               :: cutoffs
      TYPE(becke_constraint_type), POINTER               :: becke_control
      TYPE(C_PTR)                                        :: aij_ptr, catoms_ptr, cav_ptr, chg_ptr
      TYPE(C_PTR), ALLOCATABLE                           :: weight_ptrs(:)
      TYPE(C_PTR), ALLOCATABLE, TARGET                   :: charge_ptrs(:)
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: charge

      NULLIFY (cutoffs, cell, dft_control, particle_set, group, charge, cdft_control)
      CALL timeset(routineN, handle)
      ! Get simulation environment
      CALL get_qs_env(qs_env, &
                      cell=cell, &
                      particle_set=particle_set, &
                      natom=natom, &
                      dft_control=dft_control)
      cdft_control => dft_control%qs_control%cdft_control
      becke_control => cdft_control%becke_control
      group => cdft_control%group
      cutoffs => becke_control%cutoffs
      IF (cdft_control%atomic_charges) &
         charge => cdft_control%charge
      in_memory = .FALSE.
      IF (cdft_control%save_pot) THEN
         in_memory = becke_control%in_memory
      END IF
      eps_cavity = becke_control%eps_cavity
      ! Decide if only gradients need to be calculated
      my_just_gradients = .FALSE.
      IF (PRESENT(just_gradients)) my_just_gradients = just_gradients
      IF (.NOT. my_just_gradients) THEN
         CALL cp2k_hpc_becke_charge_cache_destroy(becke_control%charge_cache)
      END IF

      ! Pure C++20 fast weight path (orthorhombic cell, non-in_memory weights)
      IF ((.NOT. my_just_gradients) .AND. (.NOT. in_memory) .AND. cell%orthorhombic .AND. &
          cp2k_hpc_becke_enabled() .AND. ASSOCIATED(cutoffs) .AND. ASSOCIATED(group)) THEN
         ng = SIZE(group)
         IF (ng > 0 .AND. natom > 0) THEN
            bo = group(1)%weight%pw_grid%bounds_local
            dr = group(1)%weight%pw_grid%dr
            np = group(1)%weight%pw_grid%npts
            nx = bo(2, 1) - bo(1, 1) + 1
            ny = bo(2, 2) - bo(1, 2) + 1
            nz = bo(2, 3) - bo(1, 3) + 1
            rc = 0_C_INT32_T
            IF (nx > 0 .AND. ny > 0 .AND. nz > 0) THEN
               CALL cdft_becke_pack_inputs(natom, cell, particle_set, cdft_control, becke_control, &
                                           bo, dr, np, bo_lo_c, bo_hi_c, dr_c, shift_c, &
                                           cell_diag_c, perd_c, coords_c, cutoffs_c, catoms_c, &
                                           catoms_ptr, group_offsets, group_atoms, group_coeffs, &
                                           aij_ptr, cav_ptr, cav_lo_c, cav_hi_c)
               ALLOCATE (weight_ptrs(ng))
               DO igroup = 1, ng
                  weight_ptrs(igroup) = C_LOC(group(igroup)%weight%array( &
                                              LBOUND(group(igroup)%weight%array, 1), &
                                              LBOUND(group(igroup)%weight%array, 2), &
                                              LBOUND(group(igroup)%weight%array, 3)))
               END DO
               ALLOCATE (charge_ptrs(MAX(cdft_control%natoms, 1)))
               chg_ptr = C_NULL_PTR
               chg_c = 0_C_INT32_T
               IF (cdft_control%atomic_charges .AND. cdft_control%natoms > 0 .AND. &
                   ASSOCIATED(charge)) THEN
                  IF (ASSOCIATED(charge(1)%array)) THEN
                     chg_c = 1_C_INT32_T
                     DO iatom = 1, cdft_control%natoms
                        charge_ptrs(iatom) = C_LOC(charge(iatom)%array( &
                                                   LBOUND(charge(iatom)%array, 1), &
                                                   LBOUND(charge(iatom)%array, 2), &
                                                   LBOUND(charge(iatom)%array, 3)))
                     END DO
                     chg_ptr = C_LOC(charge_ptrs(1))
                  END IF
               END IF
               adj_c = MERGE(1_C_INT32_T, 0_C_INT32_T, becke_control%adjust)
               skp_c = MERGE(1_C_INT32_T, 0_C_INT32_T, becke_control%should_skip)
               cav_on_c = MERGE(1_C_INT32_T, 0_C_INT32_T, becke_control%cavity_confine)
               build_cache_c = MERGE(1_C_INT32_T, 0_C_INT32_T, &
                                     cdft_control%atomic_charges .AND. &
                                     cdft_control%natoms > 0 .AND. (chg_c == 0_C_INT32_T))
               cav_iz_lo = INT(cav_lo_c)
               cav_iz_hi = INT(cav_hi_c)
               rc = cp2k_hpc_becke_weight_and_cache( &
                    INT(natom, C_INT32_T), bo_lo_c, bo_hi_c, dr_c, shift_c, cell_diag_c, &
                    perd_c, coords_c, cutoffs_c, adj_c, aij_ptr, skp_c, &
                    INT(cdft_control%natoms, C_INT32_T), catoms_ptr, INT(ng, C_INT32_T), &
                    group_offsets, group_atoms, group_coeffs, cav_on_c, &
                    REAL(eps_cavity, C_DOUBLE), cav_ptr, INT(cav_iz_lo, C_INT32_T), &
                    INT(cav_iz_hi, C_INT32_T), chg_c, weight_ptrs, chg_ptr, &
                    build_cache_c, becke_control%charge_cache)
               DEALLOCATE (coords_c, cutoffs_c, catoms_c, group_offsets, group_atoms, &
                           group_coeffs, weight_ptrs, charge_ptrs)
            END IF
            IF (rc == 0_C_INT32_T) THEN
               NULLIFY (cutoffs)
               IF (ALLOCATED(becke_control%vector_buffer%R12)) &
                  DEALLOCATE (becke_control%vector_buffer%R12)
               IF (becke_control%vector_buffer%store_vectors) THEN
                  IF (ALLOCATED(becke_control%vector_buffer%distances)) &
                     DEALLOCATE (becke_control%vector_buffer%distances)
                  IF (ALLOCATED(becke_control%vector_buffer%distance_vecs)) &
                     DEALLOCATE (becke_control%vector_buffer%distance_vecs)
                  IF (ALLOCATED(becke_control%vector_buffer%position_vecs)) &
                     DEALLOCATE (becke_control%vector_buffer%position_vecs)
               END IF
               CALL timestop(handle)
               RETURN
            END IF
         END IF
      END IF

      IF (my_just_gradients) THEN
         in_memory = .TRUE.
         !  Pairwise distances need to be recalculated
         IF (becke_control%vector_buffer%store_vectors) THEN
            ALLOCATE (becke_control%vector_buffer%distances(natom))
            ALLOCATE (becke_control%vector_buffer%distance_vecs(3, natom))
            IF (in_memory) ALLOCATE (becke_control%vector_buffer%pair_dist_vecs(3, natom, natom))
            ALLOCATE (becke_control%vector_buffer%position_vecs(3, natom))
         END IF
         ALLOCATE (becke_control%vector_buffer%R12(natom, natom))
         DO i = 1, 3
            cell_v(i) = cell%hmat(i, i)
         END DO
         DO iatom = 1, natom - 1
            DO jatom = iatom + 1, natom
               r = particle_set(iatom)%r
               r1 = particle_set(jatom)%r
               DO i = 1, 3
                  r(i) = MODULO(r(i), cell%hmat(i, i)) - cell%hmat(i, i)/2._dp
                  r1(i) = MODULO(r1(i), cell%hmat(i, i)) - cell%hmat(i, i)/2._dp
               END DO
               dist_vec = (r - r1) - ANINT((r - r1)/cell_v)*cell_v
               IF (becke_control%vector_buffer%store_vectors) THEN
                  becke_control%vector_buffer%position_vecs(:, iatom) = r(:)
                  IF (iatom == 1 .AND. jatom == natom) becke_control%vector_buffer%position_vecs(:, jatom) = r1(:)
                  IF (in_memory) THEN
                     becke_control%vector_buffer%pair_dist_vecs(:, iatom, jatom) = dist_vec(:)
                     becke_control%vector_buffer%pair_dist_vecs(:, jatom, iatom) = -dist_vec(:)
                  END IF
               END IF
               becke_control%vector_buffer%R12(iatom, jatom) = SQRT(DOT_PRODUCT(dist_vec, dist_vec))
               becke_control%vector_buffer%R12(jatom, iatom) = becke_control%vector_buffer%R12(iatom, jatom)
            END DO
         END DO
      END IF
      ALLOCATE (catom(cdft_control%natoms))
      IF (cdft_control%save_pot .OR. &
          becke_control%cavity_confine .OR. &
          becke_control%should_skip) THEN
         ALLOCATE (is_constraint(natom))
         is_constraint = .FALSE.
      END IF
      ! This boolean is needed to prevent calculation of atom pairs ji when the pair ij has
      ! already been calculated (data for pair ji is set using symmetry)
      ! With gradient precomputation, symmetry exploited for both weight function and gradients
      ALLOCATE (skip_me(natom))
      DO i = 1, cdft_control%natoms
         catom(i) = cdft_control%atoms(i)
         ! Notice that here is_constraint=.TRUE. also for dummy atoms to properly compute their Becke charges
         ! A subsequent check (atom_in_group) ensures that the gradients of these dummy atoms are correct
         IF (cdft_control%save_pot .OR. &
             becke_control%cavity_confine .OR. &
             becke_control%should_skip) &
            is_constraint(catom(i)) = .TRUE.
      END DO
      bo = group(1)%weight%pw_grid%bounds_local
      dvol = group(1)%weight%pw_grid%dvol
      dr = group(1)%weight%pw_grid%dr
      np = group(1)%weight%pw_grid%npts
      shift = -REAL(MODULO(np, 2), dp)*dr/2.0_dp
      DO i = 1, 3
         cell_v(i) = cell%hmat(i, i)
      END DO
      ! If requested, allocate storage for gradients
      IF (in_memory) THEN
         bo_conf = bo
         ! With confinement active, we dont need to store gradients outside
         ! the confinement bounds since they vanish for all particles
         IF (becke_control%cavity_confine) THEN
            bo_conf(1, 3) = becke_control%confine_bounds(1)
            bo_conf(2, 3) = becke_control%confine_bounds(2)
         END IF
         ALLOCATE (atom_in_group(SIZE(group), natom))
         atom_in_group = .FALSE.
         DO igroup = 1, SIZE(group)
            ALLOCATE (group(igroup)%gradients(3*natom, bo_conf(1, 1):bo_conf(2, 1), &
                                              bo_conf(1, 2):bo_conf(2, 2), &
                                              bo_conf(1, 3):bo_conf(2, 3)))
            group(igroup)%gradients = 0.0_dp
            ALLOCATE (group(igroup)%d_sum_const_dR(3, natom))
            group(igroup)%d_sum_const_dR = 0.0_dp
            DO ip = 1, SIZE(group(igroup)%atoms)
               atom_in_group(igroup, group(igroup)%atoms(ip)) = .TRUE.
            END DO
         END DO
      END IF
      ! Allocate remaining work
      ALLOCATE (sum_cell_f_group(SIZE(group)))
      ALLOCATE (cell_functions(natom))
      IF (in_memory) THEN
         ALLOCATE (ds_dR_j(3))
         ALLOCATE (ds_dR_i(3))
         ALLOCATE (d_sum_Pm_dR(3, natom))
         ALLOCATE (dP_i_dRj(3, natom, natom))
         ALLOCATE (dP_i_dRi(3, natom))
         th = 1.0e-8_dp
      END IF
      ! Build constraint
      DO k = bo(1, 1), bo(2, 1)
         DO j = bo(1, 2), bo(2, 2)
            DO i = bo(1, 3), bo(2, 3)
               ! If the grid point is too far from all constraint atoms and cavity confinement is active,
               ! we can skip this grid point as it does not contribute to the weight or gradients
               IF (becke_control%cavity_confine) THEN
                  IF (becke_control%cavity%array(k, j, i) < eps_cavity) CYCLE
               END IF
               ind = [k, j, i]
               grid_p(1) = k*dr(1) + shift(1)
               grid_p(2) = j*dr(2) + shift(2)
               grid_p(3) = i*dr(3) + shift(3)
               nskipped = 0
               cell_functions = 1.0_dp
               skip_me = .FALSE.
               IF (becke_control%vector_buffer%store_vectors) becke_control%vector_buffer%distances = 0.0_dp
               IF (in_memory) THEN
                  d_sum_Pm_dR = 0.0_dp
                  DO igroup = 1, SIZE(group)
                     group(igroup)%d_sum_const_dR = 0.0_dp
                  END DO
                  dP_i_dRi = 0.0_dp
               END IF
               ! Iterate over all atoms in the system
               DO iatom = 1, natom
                  IF (skip_me(iatom)) THEN
                     cell_functions(iatom) = 0.0_dp
                     IF (becke_control%should_skip) THEN
                        IF (is_constraint(iatom)) nskipped = nskipped + 1
                        IF (nskipped == cdft_control%natoms) THEN
                           IF (in_memory) THEN
                              IF (becke_control%cavity_confine) THEN
                                 becke_control%cavity%array(k, j, i) = 0.0_dp
                              END IF
                           END IF
                           EXIT
                        END IF
                     END IF
                     CYCLE
                  END IF
                  IF (becke_control%vector_buffer%store_vectors) THEN
                     IF (becke_control%vector_buffer%distances(iatom) == 0.0_dp) THEN
                        r = becke_control%vector_buffer%position_vecs(:, iatom)
                        dist_vec = (r - grid_p) - ANINT((r - grid_p)/cell_v)*cell_v
                        dist1 = SQRT(DOT_PRODUCT(dist_vec, dist_vec))
                        becke_control%vector_buffer%distance_vecs(:, iatom) = dist_vec
                        becke_control%vector_buffer%distances(iatom) = dist1
                     ELSE
                        dist_vec = becke_control%vector_buffer%distance_vecs(:, iatom)
                        dist1 = becke_control%vector_buffer%distances(iatom)
                     END IF
                  ELSE
                     r = particle_set(iatom)%r
                     DO ip = 1, 3
                        r(ip) = MODULO(r(ip), cell%hmat(ip, ip)) - cell%hmat(ip, ip)/2._dp
                     END DO
                     dist_vec = (r - grid_p) - ANINT((r - grid_p)/cell_v)*cell_v
                     dist1 = SQRT(DOT_PRODUCT(dist_vec, dist_vec))
                  END IF
                  IF (dist1 <= cutoffs(iatom)) THEN
                     IF (in_memory) THEN
                        IF (dist1 <= th) dist1 = th
                        dr_i_dR(:) = dist_vec(:)/dist1
                     END IF
                     DO jatom = 1, natom
                        IF (jatom /= iatom) THEN
                           ! Using pairwise symmetry, execute block only for such j<i
                           ! that have previously not been looped over
                           ! Note that if skip_me(jatom) = .TRUE., this means that the outer
                           ! loop over iatom skipped this index when iatom=jatom, but we still
                           ! need to compute the pair for iatom>jatom
                           IF (jatom < iatom) THEN
                              IF (.NOT. skip_me(jatom)) CYCLE
                           END IF
                           IF (becke_control%vector_buffer%store_vectors) THEN
                              IF (becke_control%vector_buffer%distances(jatom) == 0.0_dp) THEN
                                 r1 = becke_control%vector_buffer%position_vecs(:, jatom)
                                 dist_vec = (r1 - grid_p) - ANINT((r1 - grid_p)/cell_v)*cell_v
                                 dist2 = SQRT(DOT_PRODUCT(dist_vec, dist_vec))
                                 becke_control%vector_buffer%distance_vecs(:, jatom) = dist_vec
                                 becke_control%vector_buffer%distances(jatom) = dist2
                              ELSE
                                 dist_vec = becke_control%vector_buffer%distance_vecs(:, jatom)
                                 dist2 = becke_control%vector_buffer%distances(jatom)
                              END IF
                           ELSE
                              r1 = particle_set(jatom)%r
                              DO ip = 1, 3
                                 r1(ip) = MODULO(r1(ip), cell%hmat(ip, ip)) - cell%hmat(ip, ip)/2._dp
                              END DO
                              dist_vec = (r1 - grid_p) - ANINT((r1 - grid_p)/cell_v)*cell_v
                              dist2 = SQRT(DOT_PRODUCT(dist_vec, dist_vec))
                           END IF
                           IF (in_memory) THEN
                              IF (becke_control%vector_buffer%store_vectors) THEN
                                 dr1_r2 = becke_control%vector_buffer%pair_dist_vecs(:, iatom, jatom)
                              ELSE
                                 dr1_r2 = (r - r1) - ANINT((r - r1)/cell_v)*cell_v
                              END IF
                              IF (dist2 <= th) dist2 = th
                              tmp_const = (becke_control%vector_buffer%R12(iatom, jatom)**3)
                              dr_ij_dR(:) = dr1_r2(:)/tmp_const
                              !derivative w.r.t. Rj
                              dr_j_dR = dist_vec(:)/dist2
                             dmy_dR_j(:) = -(dr_j_dR(:)/becke_control%vector_buffer%R12(iatom, jatom) - (dist1 - dist2)*dr_ij_dR(:))
                              !derivative w.r.t. Ri
                              dmy_dR_i(:) = dr_i_dR(:)/becke_control%vector_buffer%R12(iatom, jatom) - (dist1 - dist2)*dr_ij_dR(:)
                           END IF
                           ! myij
                           my1 = (dist1 - dist2)/becke_control%vector_buffer%R12(iatom, jatom)
                           IF (becke_control%adjust) THEN
                              my1_homo = my1 ! Homonuclear quantity needed for gradient
                              my1 = my1 + becke_control%aij(iatom, jatom)*(1.0_dp - my1**2)
                           END IF
                           ! f(myij)
                           myexp = 1.5_dp*my1 - 0.5_dp*my1**3
                           IF (in_memory) THEN
                              dmyexp = 1.5_dp - 1.5_dp*my1**2
                              tmp_const = (1.5_dp**2)*dmyexp*(1 - myexp**2)* &
                                          (1.0_dp - ((1.5_dp*myexp - 0.5_dp*(myexp**3))**2))
                              ! d s(myij)/d R_i
                              ds_dR_i(:) = -0.5_dp*tmp_const*dmy_dR_i(:)
                              ! d s(myij)/d R_j
                              ds_dR_j(:) = -0.5_dp*tmp_const*dmy_dR_j(:)
                              IF (becke_control%adjust) THEN
                                 tmp_const = 1.0_dp - 2.0_dp*my1_homo* &
                                             becke_control%aij(iatom, jatom)
                                 ds_dR_i(:) = ds_dR_i(:)*tmp_const
                                 ! tmp_const is same for both since aij=-aji and myij=-myji
                                 ds_dR_j(:) = ds_dR_j(:)*tmp_const
                              END IF
                           END IF
                           ! s(myij) = f[f(f{myij})]
                           myexp = 1.5_dp*myexp - 0.5_dp*myexp**3
                           myexp = 1.5_dp*myexp - 0.5_dp*myexp**3
                           tmp_const = 0.5_dp*(1.0_dp - myexp)
                           cell_functions(iatom) = cell_functions(iatom)*tmp_const
                           IF (in_memory) THEN
                              IF (ABS(tmp_const) <= th) tmp_const = tmp_const + th
                              ! P_i independent part of dP_i/dR_i
                              dP_i_dRi(:, iatom) = dP_i_dRi(:, iatom) + ds_dR_i(:)/tmp_const
                              ! P_i independent part of dP_i/dR_j
                              dP_i_dRj(:, iatom, jatom) = ds_dR_j(:)/tmp_const
                           END IF

                           IF (dist2 <= cutoffs(jatom)) THEN
                              tmp_const = 0.5_dp*(1.0_dp + myexp) ! s(myji)
                              cell_functions(jatom) = cell_functions(jatom)*tmp_const
                              IF (in_memory) THEN
                                 IF (ABS(tmp_const) <= th) tmp_const = tmp_const + th
                                 ! P_j independent part of dP_j/dR_i
                                 ! d s(myji)/d R_i = -d s(myij)/d R_i
                                 dP_i_dRj(:, jatom, iatom) = -ds_dR_i(:)/tmp_const
                                 ! P_j independent part of dP_j/dR_j
                                 ! d s(myji)/d R_j = -d s(myij)/d R_j
                                 dP_i_dRi(:, jatom) = dP_i_dRi(:, jatom) - ds_dR_j(:)/tmp_const
                              END IF
                           ELSE
                              skip_me(jatom) = .TRUE.
                           END IF
                        END IF
                     END DO ! jatom
                     IF (in_memory) THEN
                        ! Final value of dP_i_dRi
                        dP_i_dRi(:, iatom) = cell_functions(iatom)*dP_i_dRi(:, iatom)
                        ! Update relevant sums with value
                        d_sum_Pm_dR(:, iatom) = d_sum_Pm_dR(:, iatom) + dP_i_dRi(:, iatom)
                        IF (is_constraint(iatom)) THEN
                           DO igroup = 1, SIZE(group)
                              IF (.NOT. atom_in_group(igroup, iatom)) CYCLE
                              DO jp = 1, SIZE(group(igroup)%atoms)
                                 IF (iatom == group(igroup)%atoms(jp)) THEN
                                    ip = jp
                                    EXIT
                                 END IF
                              END DO
                              group(igroup)%d_sum_const_dR(1:3, iatom) = group(igroup)%d_sum_const_dR(1:3, iatom) + &
                                                                         group(igroup)%coeff(ip)*dP_i_dRi(:, iatom)
                           END DO
                        END IF
                        DO jatom = 1, natom
                           IF (jatom /= iatom) THEN
                              ! Final value of dP_i_dRj
                              dP_i_dRj(:, iatom, jatom) = cell_functions(iatom)*dP_i_dRj(:, iatom, jatom)
                              ! Update where needed
                              d_sum_Pm_dR(:, jatom) = d_sum_Pm_dR(:, jatom) + dP_i_dRj(:, iatom, jatom)
                              IF (is_constraint(iatom)) THEN
                                 DO igroup = 1, SIZE(group)
                                    IF (.NOT. atom_in_group(igroup, iatom)) CYCLE
                                    ip = -1
                                    DO jp = 1, SIZE(group(igroup)%atoms)
                                       IF (iatom == group(igroup)%atoms(jp)) THEN
                                          ip = jp
                                          EXIT
                                       END IF
                                    END DO
                                    group(igroup)%d_sum_const_dR(1:3, jatom) = group(igroup)%d_sum_const_dR(1:3, jatom) + &
                                                                               group(igroup)%coeff(ip)* &
                                                                               dP_i_dRj(:, iatom, jatom)
                                 END DO
                              END IF
                           END IF
                        END DO
                     END IF
                  ELSE
                     cell_functions(iatom) = 0.0_dp
                     skip_me(iatom) = .TRUE.
                     IF (becke_control%should_skip) THEN
                        IF (is_constraint(iatom)) nskipped = nskipped + 1
                        IF (nskipped == cdft_control%natoms) THEN
                           IF (in_memory) THEN
                              IF (becke_control%cavity_confine) THEN
                                 becke_control%cavity%array(k, j, i) = 0.0_dp
                              END IF
                           END IF
                           EXIT
                        END IF
                     END IF
                  END IF
               END DO !iatom
               IF (nskipped == cdft_control%natoms) CYCLE
               ! Sum up cell functions
               sum_cell_f_group = 0.0_dp
               DO igroup = 1, SIZE(group)
                  DO ip = 1, SIZE(group(igroup)%atoms)
                     sum_cell_f_group(igroup) = sum_cell_f_group(igroup) + group(igroup)%coeff(ip)* &
                                                cell_functions(group(igroup)%atoms(ip))
                  END DO
               END DO
               sum_cell_f_all = 0.0_dp
               DO ip = 1, natom
                  sum_cell_f_all = sum_cell_f_all + cell_functions(ip)
               END DO
               ! Gradients at (k,j,i)
               IF (in_memory .AND. ABS(sum_cell_f_all) > 0.0_dp) THEN
                  DO igroup = 1, SIZE(group)
                     DO iatom = 1, natom
                        group(igroup)%gradients(3*(iatom - 1) + 1:3*(iatom - 1) + 3, k, j, i) = &
                           group(igroup)%d_sum_const_dR(1:3, iatom)/sum_cell_f_all - sum_cell_f_group(igroup)* &
                           d_sum_Pm_dR(1:3, iatom)/(sum_cell_f_all**2)
                     END DO
                  END DO
               END IF
               ! Weight function(s) at (k,j,i)
               IF (.NOT. my_just_gradients .AND. ABS(sum_cell_f_all) > 0.000001) THEN
                  DO igroup = 1, SIZE(group)
                     group(igroup)%weight%array(k, j, i) = sum_cell_f_group(igroup)/sum_cell_f_all
                  END DO
                  IF (cdft_control%atomic_charges .AND. cdft_control%natoms > 0 .AND. &
                      ASSOCIATED(charge)) THEN
                     IF (ASSOCIATED(charge(1)%array)) THEN
                        DO iatom = 1, cdft_control%natoms
                           charge(iatom)%array(k, j, i) = cell_functions(catom(iatom))/sum_cell_f_all
                        END DO
                     END IF
                  END IF
               END IF
            END DO
         END DO
      END DO
      ! Release storage
      IF (in_memory) THEN
         DEALLOCATE (ds_dR_j)
         DEALLOCATE (ds_dR_i)
         DEALLOCATE (d_sum_Pm_dR)
         DEALLOCATE (dP_i_dRj)
         DEALLOCATE (dP_i_dRi)
         DO igroup = 1, SIZE(group)
            DEALLOCATE (group(igroup)%d_sum_const_dR)
         END DO
         DEALLOCATE (atom_in_group)
         IF (becke_control%vector_buffer%store_vectors) THEN
            DEALLOCATE (becke_control%vector_buffer%pair_dist_vecs)
         END IF
      END IF
      NULLIFY (cutoffs)
      IF (ALLOCATED(is_constraint)) &
         DEALLOCATE (is_constraint)
      DEALLOCATE (catom)
      DEALLOCATE (cell_functions)
      DEALLOCATE (skip_me)
      DEALLOCATE (sum_cell_f_group)
      DEALLOCATE (becke_control%vector_buffer%R12)
      IF (becke_control%vector_buffer%store_vectors) THEN
         DEALLOCATE (becke_control%vector_buffer%distances)
         DEALLOCATE (becke_control%vector_buffer%distance_vecs)
         DEALLOCATE (becke_control%vector_buffer%position_vecs)
      END IF
      CALL timestop(handle)

   END SUBROUTINE becke_constraint_low

! **************************************************************************************************
!> \brief Driver routine for calculating a Hirshfeld constraint
!> \param qs_env ...
!> \param calc_pot ...
!> \param calculate_forces ...
! **************************************************************************************************
   SUBROUTINE hirshfeld_constraint(qs_env, calc_pot, calculate_forces)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      LOGICAL                                            :: calc_pot, calculate_forces

      CHARACTER(len=*), PARAMETER :: routineN = 'hirshfeld_constraint'

      INTEGER                                            :: handle
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(dft_control_type), POINTER                    :: dft_control

      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, dft_control=dft_control)
      cdft_control => dft_control%qs_control%cdft_control
      IF (dft_control%qs_control%cdft .AND. cdft_control%type == outer_scf_hirshfeld_constraint) THEN
         IF (calc_pot) THEN
            ! Initialize the Hirshfeld constraint environment
            CALL hirshfeld_constraint_init(qs_env)
            ! Calculate the Hirshfeld weight function and possibly the gradients
            CALL hirshfeld_constraint_low(qs_env)
         END IF
         ! Integrate the Hirshfeld constraint
         CALL cdft_constraint_integrate(qs_env)
         ! Calculate forces
         IF (calculate_forces) CALL cdft_constraint_force(qs_env)
      END IF
      CALL timestop(handle)

   END SUBROUTINE hirshfeld_constraint

! **************************************************************************************************
!> \brief Calculates Hirshfeld constraints
!> \param qs_env ...
!> \param just_gradients ...
! **************************************************************************************************
   SUBROUTINE hirshfeld_constraint_low(qs_env, just_gradients)
      USE hirshfeld_types,                 ONLY: get_hirshfeld_info,&
                                                 set_hirshfeld_info
      USE kinds,                           ONLY: int_8
      TYPE(qs_environment_type), POINTER                 :: qs_env
      LOGICAL, OPTIONAL                                  :: just_gradients

      CHARACTER(len=*), PARAMETER :: routineN = 'hirshfeld_constraint_low'

      INTEGER :: atom_a, handle, i, iatom, iex, igroup, ikind, it_global, j, natom, npme, &
         num_species, numexp, subpatch_pattern
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: atom_to_catom
      INTEGER, DIMENSION(2, 3)                           :: bo
      INTEGER, DIMENSION(3)                              :: b_hi, b_lo, npts_global, perd, &
                                                            shift_local
      INTEGER, DIMENSION(:), POINTER                     :: atom_list, cores
      LOGICAL                                            :: has_interior, keep_fnorm, my_just_gradients
      LOGICAL, ALLOCATABLE, DIMENSION(:)                 :: is_constraint
      REAL(kind=dp)                                      :: alpha, coef, eps_rho_rspace, radius
      REAL(kind=dp), ALLOCATABLE, DIMENSION(:)           :: coefficients
      REAL(kind=dp), DIMENSION(3)                        :: ra
      REAL(kind=dp), DIMENSION(3, 3)                     :: dh_inv
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: pab
      TYPE(atomic_kind_type), DIMENSION(:), POINTER      :: atomic_kind_set
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(hirshfeld_constraint_type), POINTER           :: hirshfeld_control
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type), POINTER                      :: fnorm, pw_rho_all_ptr
      TYPE(realspace_grid_desc_type), POINTER            :: auxbas_rs_desc
      TYPE(realspace_grid_type)                          :: rs_rho_all, rs_rho_constr
      TYPE(realspace_grid_type), ALLOCATABLE, &
         DIMENSION(:)                                    :: rs_single

      NULLIFY (atom_list, atomic_kind_set, dft_control, &
               hirshfeld_env, particle_set, pw_env, auxbas_pw_pool, &
               auxbas_rs_desc, cdft_control, pab, fnorm, pw_rho_all_ptr, &
               hirshfeld_control, cell)

      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, &
                      atomic_kind_set=atomic_kind_set, &
                      particle_set=particle_set, &
                      natom=natom, &
                      cell=cell, &
                      dft_control=dft_control, &
                      pw_env=pw_env)

      cdft_control => dft_control%qs_control%cdft_control
      hirshfeld_control => cdft_control%hirshfeld_control
      hirshfeld_env => hirshfeld_control%hirshfeld_env

      ! Check if only gradient should be calculated, if gradients should be precomputed
      my_just_gradients = .FALSE.
      IF (PRESENT(just_gradients)) my_just_gradients = just_gradients
      IF (my_just_gradients) THEN
         cdft_control%in_memory = .TRUE.
         hirshfeld_control%print_density = .FALSE.
      END IF
      keep_fnorm = (.NOT. my_just_gradients) .AND. &
                   (cdft_control%atomic_charges .OR. cdft_control%save_pot .OR. cdft_control%in_memory)

      ALLOCATE (coefficients(natom))
      ALLOCATE (is_constraint(natom))

      subpatch_pattern = 0
      eps_rho_rspace = dft_control%qs_control%eps_rho_rspace
      radius = 100.0_dp

      CALL pw_env_get(pw_env, auxbas_rs_desc=auxbas_rs_desc, &
                      auxbas_pw_pool=auxbas_pw_pool)
      CALL rs_grid_create(rs_rho_all, auxbas_rs_desc)
      CALL rs_grid_zero(rs_rho_all)
      CALL cdft_rsgrid_bounds(rs_rho_all, npts_global, shift_local, b_lo, b_hi, perd, has_interior)
      dh_inv(:, :) = rs_rho_all%desc%dh_inv(:, :)

      ! For each CDFT group
      DO igroup = 1, SIZE(cdft_control%group)

         IF (igroup == 2) THEN
            CALL rs_grid_zero(rs_rho_all)
         END IF
         bo = cdft_control%group(igroup)%weight%pw_grid%bounds_local

         ! Coefficients (sum duplicates consistently with force calculation)
         coefficients(:) = 0.0_dp
         is_constraint = .FALSE.
         DO i = 1, SIZE(cdft_control%group(igroup)%atoms)
            coefficients(cdft_control%group(igroup)%atoms(i)) = &
               coefficients(cdft_control%group(igroup)%atoms(i)) + cdft_control%group(igroup)%coeff(i)
            is_constraint(cdft_control%group(igroup)%atoms(i)) = .TRUE.
         END DO

         ! rs_rho_constr: Sum of isolated Gaussian densities over constraint atoms in this constraint group
         CALL rs_grid_create(rs_rho_constr, auxbas_rs_desc)
         CALL rs_grid_zero(rs_rho_constr)

         ! rs_single: Gaussian density over single atoms when required
         IF (hirshfeld_control%print_density .AND. igroup == 1) THEN
            ALLOCATE (cdft_control%group(igroup)%hw_rho_atomic(cdft_control%natoms))
            ALLOCATE (rs_single(cdft_control%natoms))
            DO i = 1, cdft_control%natoms
               CALL rs_grid_create(rs_single(i), auxbas_rs_desc)
               CALL rs_grid_zero(rs_single(i))
            END DO
         END IF

         ! Setup pw
         CALL pw_zero(cdft_control%group(igroup)%weight)

         CALL auxbas_pw_pool%create_pw(cdft_control%group(igroup)%hw_rho_total_constraint)
         CALL pw_set(cdft_control%group(igroup)%hw_rho_total_constraint, 1.0_dp)

         IF (igroup == 1) THEN
            IF (keep_fnorm) THEN
               CALL get_hirshfeld_info(hirshfeld_env, fnorm=fnorm)
               IF (.NOT. ASSOCIATED(fnorm)) THEN
                  ALLOCATE (fnorm)
                  CALL set_hirshfeld_info(hirshfeld_env, fnorm=fnorm)
               END IF
               IF (.NOT. ASSOCIATED(fnorm%array)) THEN
                  CALL auxbas_pw_pool%create_pw(fnorm)
               ELSE
                  CALL pw_zero(fnorm)
               END IF
               pw_rho_all_ptr => fnorm
            ELSE
               CALL auxbas_pw_pool%create_pw(cdft_control%hw_rho_total)
               CALL pw_set(cdft_control%hw_rho_total, 1.0_dp)
               pw_rho_all_ptr => cdft_control%hw_rho_total
            END IF

            IF (hirshfeld_control%print_density) THEN
               DO iatom = 1, cdft_control%natoms
                  CALL auxbas_pw_pool%create_pw(cdft_control%group(igroup)%hw_rho_atomic(iatom))
                  CALL pw_set(cdft_control%group(igroup)%hw_rho_atomic(iatom), 1.0_dp)
               END DO
            END IF
         END IF

         IF (hirshfeld_control%print_density .AND. igroup == 1) THEN
            ALLOCATE (atom_to_catom(natom))
            atom_to_catom = 0
            DO i = 1, cdft_control%natoms
               atom_to_catom(cdft_control%atoms(i)) = i
            END DO
         END IF

         IF (has_interior) THEN
            ALLOCATE (pab(1, 1))
            it_global = 0

            DO ikind = 1, SIZE(atomic_kind_set)
               numexp = hirshfeld_env%kind_shape_fn(ikind)%numexp
               IF (numexp <= 0) CYCLE
               CALL get_atomic_kind(atomic_kind_set(ikind), natom=num_species, atom_list=atom_list)
               ALLOCATE (cores(num_species))
               npme = 0
               DO iatom = 1, num_species
                  it_global = it_global + 1
                  IF (rs_rho_all%desc%parallel .AND. .NOT. rs_rho_all%desc%distributed) THEN
                     IF (MODULO(it_global, rs_rho_all%desc%group_size) == rs_rho_all%desc%my_pos) THEN
                        npme = npme + 1
                        cores(npme) = iatom
                     END IF
                  ELSE
                     npme = npme + 1
                     cores(npme) = iatom
                  END IF
               END DO

               DO j = 1, npme
                  iatom = cores(j)
                  atom_a = atom_list(iatom)
                  IF (igroup /= 1 .AND. .NOT. is_constraint(atom_a)) CYCLE
                  ra(:) = pbc(particle_set(atom_a)%r, cell)

                  DO iex = 1, numexp
                     alpha = hirshfeld_env%kind_shape_fn(ikind)%zet(iex)
                     coef = hirshfeld_env%kind_shape_fn(ikind)%coef(iex)
                     pab(1, 1) = coef*hirshfeld_env%charges(atom_a)

                     IF (hirshfeld_control%use_atomic_cutoff) THEN
                        radius = exp_radius_very_extended(la_min=0, la_max=0, lb_min=0, lb_max=0, &
                                                          ra=ra, rb=ra, rp=ra, &
                                                          zetp=alpha, eps=hirshfeld_control%atomic_cutoff, &
                                                          pab=pab, o1=0, o2=0, &  ! without map_consistent
                                                          prefactor=1.0_dp, cutoff=0.0_dp)
                     ELSE
                        radius = 100.0_dp
                     END IF

                     IF (radius <= 0.0_dp) CYCLE
                     IF (.NOT. cdft_intersects_rsgrid(ra, radius, dh_inv, npts_global, &
                                                      shift_local, b_lo, b_hi, perd)) CYCLE

                     IF (igroup == 1) THEN
                        CALL collocate_pgf_product(0, alpha, 0, 0, 0.0_dp, 0, ra, &
                                                   [0.0_dp, 0.0_dp, 0.0_dp], 1.0_dp, pab, 0, 0, &
                                                   rs_rho_all, radius=radius, &
                                                   ga_gb_function=GRID_FUNC_AB, use_subpatch=.TRUE., &
                                                   subpatch_pattern=subpatch_pattern)
                     END IF

                     IF (is_constraint(atom_a)) THEN
                        CALL collocate_pgf_product(0, alpha, 0, 0, 0.0_dp, 0, ra, &
                                                   [0.0_dp, 0.0_dp, 0.0_dp], coefficients(atom_a), &
                                                   pab, 0, 0, rs_rho_constr, &
                                                   radius=radius, &
                                                   ga_gb_function=GRID_FUNC_AB, use_subpatch=.TRUE., &
                                                   subpatch_pattern=subpatch_pattern)
                     END IF

                     IF (hirshfeld_control%print_density .AND. igroup == 1) THEN
                        IF (is_constraint(atom_a)) THEN
                           i = atom_to_catom(atom_a)
                           CPASSERT(i > 0 .AND. i <= cdft_control%natoms)
                           CALL collocate_pgf_product(0, alpha, 0, 0, 0.0_dp, 0, ra, &
                                                      [0.0_dp, 0.0_dp, 0.0_dp], 1.0_dp, pab, 0, 0, &
                                                      rs_single(i), radius=radius, &
                                                      ga_gb_function=GRID_FUNC_AB, use_subpatch=.TRUE., &
                                                      subpatch_pattern=subpatch_pattern)
                        END IF
                     END IF
                  END DO
               END DO
               DEALLOCATE (cores)
            END DO
            DEALLOCATE (pab)
         END IF
         IF (ALLOCATED(atom_to_catom)) DEALLOCATE (atom_to_catom)

         IF (igroup == 1) THEN
            CALL transfer_rs2pw(rs_rho_all, pw_rho_all_ptr)
         END IF

         CALL transfer_rs2pw(rs_rho_constr, cdft_control%group(igroup)%hw_rho_total_constraint)
         CALL rs_grid_release(rs_rho_constr)

         ! Calculate weight function
         CALL hfun_scale(cdft_control%group(igroup)%weight%array, &
                         cdft_control%group(igroup)%hw_rho_total_constraint%array, &
                         pw_rho_all_ptr%array, divide=.TRUE., &
                         small=hirshfeld_control%eps_cutoff)

         ! Print atomic densities if requested
         IF (hirshfeld_control%print_density .AND. igroup == 1) THEN
            IF (keep_fnorm) THEN
               CALL auxbas_pw_pool%create_pw(cdft_control%hw_rho_total)
               CALL pw_copy(pw_rho_all_ptr, cdft_control%hw_rho_total)
            END IF
            DO i = 1, cdft_control%natoms
               CALL transfer_rs2pw(rs_single(i), cdft_control%group(igroup)%hw_rho_atomic(i))
            END DO
            CALL cdft_print_hirshfeld_density(qs_env)
            IF (keep_fnorm) THEN
               CALL auxbas_pw_pool%give_back_pw(cdft_control%hw_rho_total)
            END IF
         END IF

      END DO

      DO igroup = 1, SIZE(cdft_control%group)

         CALL auxbas_pw_pool%give_back_pw(cdft_control%group(igroup)%hw_rho_total_constraint)

         IF (.NOT. keep_fnorm .AND. igroup == 1) THEN
            CALL auxbas_pw_pool%give_back_pw(cdft_control%hw_rho_total)
         END IF

         IF (hirshfeld_control%print_density .AND. igroup == 1) THEN
            DO i = 1, cdft_control%natoms
               CALL rs_grid_release(rs_single(i))
               CALL auxbas_pw_pool%give_back_pw(cdft_control%group(igroup)%hw_rho_atomic(i))
            END DO
            DEALLOCATE (rs_single)
            DEALLOCATE (cdft_control%group(igroup)%hw_rho_atomic)
         END IF

      END DO

      CALL rs_grid_release(rs_rho_all)

      IF (ALLOCATED(coefficients)) DEALLOCATE (coefficients)
      IF (ALLOCATED(is_constraint)) DEALLOCATE (is_constraint)

      CALL timestop(handle)

   END SUBROUTINE hirshfeld_constraint_low

! **************************************************************************************************
!> \brief Extract local realspace grid bounds and replication flags for CDFT Hirshfeld helpers.
!> \param rs_grid ...
!> \param npts_global ...
!> \param shift_local ...
!> \param b_lo ...
!> \param b_hi ...
!> \param perd ...
!> \param has_interior ...
! **************************************************************************************************
   SUBROUTINE cdft_rsgrid_bounds(rs_grid, npts_global, shift_local, b_lo, b_hi, perd, has_interior)
      TYPE(realspace_grid_type), INTENT(IN)              :: rs_grid
      INTEGER, DIMENSION(3), INTENT(OUT)                 :: npts_global, shift_local, b_lo, b_hi, &
                                                            perd
      LOGICAL, INTENT(OUT)                               :: has_interior

      INTEGER                                            :: bw, idir, npts_local

      has_interior = .TRUE.
      DO idir = 1, 3
         npts_global(idir) = rs_grid%desc%ub(idir) - rs_grid%desc%lb(idir) + 1
         npts_local = rs_grid%ub_local(idir) - rs_grid%lb_local(idir) + 1
         shift_local(idir) = rs_grid%lb_local(idir) - rs_grid%desc%lb(idir)
         perd(idir) = rs_grid%desc%perd(idir)
         IF (perd(idir) == 1) THEN
            bw = 0
         ELSE
            bw = rs_grid%desc%border
         END IF
         b_lo(idir) = bw
         b_hi(idir) = npts_local - 1 - bw
         IF (b_lo(idir) > b_hi(idir)) has_interior = .FALSE.
      END DO

   END SUBROUTINE cdft_rsgrid_bounds

! **************************************************************************************************
!> \brief Conservative periodic bounding-box intersection check on a realspace grid subdomain.
!> \param ra ...
!> \param radius ...
!> \param dh_inv ...
!> \param npts_global ...
!> \param shift_local ...
!> \param b_lo ...
!> \param b_hi ...
!> \param perd ...
!> \return ...
! **************************************************************************************************
   PURE FUNCTION cdft_intersects_rsgrid(ra, radius, dh_inv, npts_global, shift_local, &
                                          b_lo, b_hi, perd) RESULT(intersects)
      USE kinds, ONLY: int_8
      REAL(KIND=dp), DIMENSION(3), INTENT(IN)            :: ra
      REAL(KIND=dp), INTENT(IN)                          :: radius
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: dh_inv
      INTEGER, DIMENSION(3), INTENT(IN)                  :: npts_global, shift_local, b_lo, b_hi, &
                                                            perd
      LOGICAL                                            :: intersects

      INTEGER                                            :: idir, idx_max, idx_min, m0, m1, n
      INTEGER(KIND=int_8)                                :: span
      REAL(KIND=dp)                                      :: gp_c, hw, r_pos

      intersects = .TRUE.
      r_pos = MAX(0.0_dp, radius)
      DO idir = 1, 3
         IF (perd(idir) == 1) CYCLE
         n = npts_global(idir)
         hw = r_pos*(ABS(dh_inv(idir, 1)) + ABS(dh_inv(idir, 2)) + ABS(dh_inv(idir, 3)))
         IF (2.0_dp*hw + 3.0_dp >= REAL(n, KIND=dp)) CYCLE
         gp_c = dh_inv(idir, 1)*ra(1) + dh_inv(idir, 2)*ra(2) + dh_inv(idir, 3)*ra(3)
         idx_min = FLOOR(gp_c - hw) - 1
         idx_max = CEILING(gp_c + hw) + 1
         span = INT(idx_max, KIND=int_8) - INT(idx_min, KIND=int_8) + 1_int_8
         IF (span >= INT(n, KIND=int_8)) CYCLE
         m0 = MODULO(idx_min - shift_local(idir), n)
         m1 = MODULO(idx_max - shift_local(idir), n)
         IF (m0 <= m1) THEN
            IF (m1 < b_lo(idir) .OR. m0 > b_hi(idir)) THEN
               intersects = .FALSE.
               RETURN
            END IF
         ELSE
            IF (b_hi(idir) < m0 .AND. b_lo(idir) > m1) THEN
               intersects = .FALSE.
               RETURN
            END IF
         END IF
      END DO

   END FUNCTION cdft_intersects_rsgrid

! **************************************************************************************************
!> \brief Build total Hirshfeld promolecule density D(r) onto a PW grid (fallback when fnorm absent).
!> \param qs_env ...
!> \param pw_rho_all ...
! **************************************************************************************************
   SUBROUTINE cdft_hirshfeld_build_rho_all(qs_env, pw_rho_all)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: pw_rho_all

      CHARACTER(len=*), PARAMETER :: routineN = 'cdft_hirshfeld_build_rho_all'

      INTEGER                                            :: atom_a, handle, iatom, iex, ikind, &
                                                            it_global, j, npme, num_species, numexp
      INTEGER, DIMENSION(3)                              :: b_hi, b_lo, npts_global, perd, &
                                                            shift_local
      INTEGER, DIMENSION(:), POINTER                     :: atom_list, cores
      LOGICAL                                            :: has_interior
      REAL(KIND=dp)                                      :: alpha, coef, radius
      REAL(KIND=dp), DIMENSION(3)                        :: ra
      REAL(KIND=dp), DIMENSION(3, 3)                     :: dh_inv
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: pab
      TYPE(atomic_kind_type), DIMENSION(:), POINTER      :: atomic_kind_set
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(hirshfeld_constraint_type), POINTER           :: hirshfeld_control
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(realspace_grid_desc_type), POINTER            :: auxbas_rs_desc
      TYPE(realspace_grid_type)                          :: rs_rho_all

      CALL timeset(routineN, handle)
      NULLIFY (atomic_kind_set, cell, dft_control, particle_set, pw_env, auxbas_rs_desc, atom_list)
      CALL get_qs_env(qs_env, atomic_kind_set=atomic_kind_set, particle_set=particle_set, &
                      cell=cell, dft_control=dft_control, pw_env=pw_env)
      cdft_control => dft_control%qs_control%cdft_control
      hirshfeld_control => cdft_control%hirshfeld_control
      hirshfeld_env => hirshfeld_control%hirshfeld_env

      CALL pw_env_get(pw_env, auxbas_rs_desc=auxbas_rs_desc)
      CALL rs_grid_create(rs_rho_all, auxbas_rs_desc)
      CALL rs_grid_zero(rs_rho_all)
      CALL cdft_rsgrid_bounds(rs_rho_all, npts_global, shift_local, b_lo, b_hi, perd, has_interior)
      dh_inv(:, :) = rs_rho_all%desc%dh_inv(:, :)

      IF (has_interior) THEN
         ALLOCATE (pab(1, 1))
         it_global = 0
         DO ikind = 1, SIZE(atomic_kind_set)
            numexp = hirshfeld_env%kind_shape_fn(ikind)%numexp
            IF (numexp <= 0) CYCLE
            CALL get_atomic_kind(atomic_kind_set(ikind), natom=num_species, atom_list=atom_list)
            ALLOCATE (cores(num_species))
            npme = 0
            DO iatom = 1, num_species
               it_global = it_global + 1
               IF (rs_rho_all%desc%parallel .AND. .NOT. rs_rho_all%desc%distributed) THEN
                  IF (MODULO(it_global, rs_rho_all%desc%group_size) == rs_rho_all%desc%my_pos) THEN
                     npme = npme + 1
                     cores(npme) = iatom
                  END IF
               ELSE
                  npme = npme + 1
                  cores(npme) = iatom
               END IF
            END DO

            DO j = 1, npme
               iatom = cores(j)
               atom_a = atom_list(iatom)
               ra(:) = pbc(particle_set(atom_a)%r, cell)
               DO iex = 1, numexp
                  alpha = hirshfeld_env%kind_shape_fn(ikind)%zet(iex)
                  coef = hirshfeld_env%kind_shape_fn(ikind)%coef(iex)
                  pab(1, 1) = coef*hirshfeld_env%charges(atom_a)
                  IF (hirshfeld_control%use_atomic_cutoff) THEN
                     radius = exp_radius_very_extended(la_min=0, la_max=0, lb_min=0, lb_max=0, &
                                                       ra=ra, rb=ra, rp=ra, &
                                                       zetp=alpha, eps=hirshfeld_control%atomic_cutoff, &
                                                       pab=pab, o1=0, o2=0, &
                                                       prefactor=1.0_dp, cutoff=0.0_dp)
                  ELSE
                     radius = 100.0_dp
                  END IF
                  IF (radius <= 0.0_dp) CYCLE
                  IF (.NOT. cdft_intersects_rsgrid(ra, radius, dh_inv, npts_global, &
                                                   shift_local, b_lo, b_hi, perd)) CYCLE
                  CALL collocate_pgf_product(0, alpha, 0, 0, 0.0_dp, 0, ra, &
                                             [0.0_dp, 0.0_dp, 0.0_dp], 1.0_dp, pab, 0, 0, &
                                             rs_rho_all, radius=radius, &
                                             ga_gb_function=GRID_FUNC_AB, use_subpatch=.TRUE., &
                                             subpatch_pattern=0)
               END DO
            END DO
            DEALLOCATE (cores)
         END DO
         DEALLOCATE (pab)
      END IF

      CALL transfer_rs2pw(rs_rho_all, pw_rho_all)
      CALL rs_grid_release(rs_rho_all)
      CALL timestop(handle)

   END SUBROUTINE cdft_hirshfeld_build_rho_all

! **************************************************************************************************
!> \brief Stream Hirshfeld atomic charges int(rho_A(r)/D(r) * rho_pw(r) dr) without natom 3D grids.
!> \param qs_env ...
!> \param rho_pw ...
!> \param charges_out ...
!> \param local_only ...
! **************************************************************************************************
   SUBROUTINE cdft_hirshfeld_integrate_atoms(qs_env, rho_pw, charges_out, local_only)
      USE grid_api,                        ONLY: integrate_pgf_product
      USE hirshfeld_types,                 ONLY: get_hirshfeld_info
      USE realspace_grid_types,            ONLY: transfer_pw2rs
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_pw
      REAL(KIND=dp), DIMENSION(:), INTENT(OUT)           :: charges_out
      LOGICAL, INTENT(IN), OPTIONAL                      :: local_only

      CHARACTER(len=*), PARAMETER :: routineN = 'cdft_hirshfeld_integrate_atoms'

      INTEGER                                            :: atom_a, handle, iex, ikind, it, m, &
                                                            ncatom, ntask, numexp
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: kind_of, task_atom, task_catom, task_kind
      INTEGER, DIMENSION(3)                              :: b_hi, b_lo, npts_global, perd, &
                                                            shift_local
      LOGICAL                                            :: has_interior, my_local_only, replicated, &
                                                            use_cached_fnorm
      REAL(KIND=dp)                                      :: alpha, atomic_cutoff, coef, dvol, &
                                                            fval_acc, radius
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: task_val
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: task_ra
      REAL(KIND=dp), DIMENSION(3)                        :: ra
      REAL(KIND=dp), DIMENSION(3, 3)                     :: dh_inv
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: hab, pab
      TYPE(atomic_kind_type), DIMENSION(:), POINTER      :: atomic_kind_set
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(hirshfeld_constraint_type), POINTER           :: hirshfeld_control
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type)                               :: rho_div_d
      TYPE(pw_r3d_rs_type), POINTER                      :: fnorm, pw_rho_all_ptr
      TYPE(pw_r3d_rs_type), TARGET                       :: pw_rho_all_tmp
      TYPE(realspace_grid_desc_type), POINTER            :: auxbas_rs_desc
      TYPE(realspace_grid_type)                          :: rs_v

      CALL timeset(routineN, handle)
      my_local_only = .FALSE.
      IF (PRESENT(local_only)) my_local_only = local_only
      charges_out = 0.0_dp

      NULLIFY (atomic_kind_set, cell, dft_control, para_env, particle_set, pw_env, auxbas_pw_pool, &
               auxbas_rs_desc, fnorm, pw_rho_all_ptr)
      CALL get_qs_env(qs_env, atomic_kind_set=atomic_kind_set, cell=cell, dft_control=dft_control, &
                      para_env=para_env, particle_set=particle_set, pw_env=pw_env)
      cdft_control => dft_control%qs_control%cdft_control
      hirshfeld_control => cdft_control%hirshfeld_control
      hirshfeld_env => hirshfeld_control%hirshfeld_env
      ncatom = cdft_control%natoms
      IF (ncatom <= 0) THEN
         CALL timestop(handle)
         RETURN
      END IF

      CALL pw_env_get(pw_env, auxbas_rs_desc=auxbas_rs_desc, auxbas_pw_pool=auxbas_pw_pool)
      CALL get_hirshfeld_info(hirshfeld_env, fnorm=fnorm)
      use_cached_fnorm = .FALSE.
      IF (ASSOCIATED(fnorm)) THEN
         IF (ASSOCIATED(fnorm%array)) use_cached_fnorm = .TRUE.
      END IF
      IF (use_cached_fnorm) THEN
         pw_rho_all_ptr => fnorm
      ELSE
         CALL auxbas_pw_pool%create_pw(pw_rho_all_tmp)
         CALL cdft_hirshfeld_build_rho_all(qs_env, pw_rho_all_tmp)
         pw_rho_all_ptr => pw_rho_all_tmp
      END IF

      CALL auxbas_pw_pool%create_pw(rho_div_d)
      CALL hfun_scale(rho_div_d%array, rho_pw%array, pw_rho_all_ptr%array, &
                      divide=.TRUE., small=hirshfeld_control%eps_cutoff)
      IF (.NOT. use_cached_fnorm) CALL auxbas_pw_pool%give_back_pw(pw_rho_all_tmp)

      CALL rs_grid_create(rs_v, auxbas_rs_desc)
      CALL transfer_pw2rs(rs_v, rho_div_d)
      CALL auxbas_pw_pool%give_back_pw(rho_div_d)

      CALL cdft_rsgrid_bounds(rs_v, npts_global, shift_local, b_lo, b_hi, perd, has_interior)
      dh_inv(:, :) = rs_v%desc%dh_inv(:, :)
      dvol = rho_pw%pw_grid%dvol

      IF (has_interior) THEN
         CALL get_atomic_kind_set(atomic_kind_set=atomic_kind_set, kind_of=kind_of)
         replicated = rs_v%desc%parallel .AND. .NOT. rs_v%desc%distributed
         ntask = 0
         DO m = 1, ncatom
            atom_a = cdft_control%atoms(m)
            ikind = kind_of(atom_a)
            IF (hirshfeld_env%kind_shape_fn(ikind)%numexp <= 0) CYCLE
            IF (replicated) THEN
               IF (MODULO(m, rs_v%desc%group_size) /= rs_v%desc%my_pos) CYCLE
            END IF
            ntask = ntask + 1
         END DO

         IF (ntask > 0) THEN
            ALLOCATE (task_catom(ntask), task_atom(ntask), task_kind(ntask), &
                      task_ra(3, ntask), task_val(ntask))
            it = 0
            DO m = 1, ncatom
               atom_a = cdft_control%atoms(m)
               ikind = kind_of(atom_a)
               IF (hirshfeld_env%kind_shape_fn(ikind)%numexp <= 0) CYCLE
               IF (replicated) THEN
                  IF (MODULO(m, rs_v%desc%group_size) /= rs_v%desc%my_pos) CYCLE
               END IF
               it = it + 1
               task_catom(it) = m
               task_atom(it) = atom_a
               task_kind(it) = ikind
               task_ra(:, it) = pbc(particle_set(atom_a)%r, cell)
            END DO

            atomic_cutoff = hirshfeld_control%atomic_cutoff
!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(ntask, task_atom, task_kind, task_ra, task_val, hirshfeld_env, rs_v, &
!$OMP                 hirshfeld_control, atomic_cutoff, dvol, dh_inv, npts_global, &
!$OMP                 shift_local, b_lo, b_hi, perd) &
!$OMP          PRIVATE(it, ikind, atom_a, numexp, iex, alpha, coef, ra, radius, hab, pab, fval_acc)
            ALLOCATE (hab(1, 1), pab(1, 1))
!$OMP DO SCHEDULE(DYNAMIC)
            DO it = 1, ntask
               ikind = task_kind(it)
               atom_a = task_atom(it)
               ra(:) = task_ra(:, it)
               numexp = hirshfeld_env%kind_shape_fn(ikind)%numexp
               fval_acc = 0.0_dp
               DO iex = 1, numexp
                  alpha = hirshfeld_env%kind_shape_fn(ikind)%zet(iex)
                  coef = hirshfeld_env%kind_shape_fn(ikind)%coef(iex)
                  pab(1, 1) = coef*hirshfeld_env%charges(atom_a)
                  IF (hirshfeld_control%use_atomic_cutoff) THEN
                     radius = exp_radius_very_extended(la_min=0, la_max=0, lb_min=0, lb_max=0, &
                                                       ra=ra, rb=ra, rp=ra, &
                                                       zetp=alpha, eps=atomic_cutoff, &
                                                       pab=pab, o1=0, o2=0, &
                                                       prefactor=1.0_dp, cutoff=0.0_dp)
                  ELSE
                     radius = 100.0_dp
                  END IF
                  IF (radius <= 0.0_dp) CYCLE
                  IF (.NOT. cdft_intersects_rsgrid(ra, radius, dh_inv, npts_global, &
                                                   shift_local, b_lo, b_hi, perd)) CYCLE
                  hab(1, 1) = 0.0_dp
                  CALL integrate_pgf_product(0, alpha, 0, &
                                             0, 0.0_dp, 0, ra, [0.0_dp, 0.0_dp, 0.0_dp], &
                                             rs_v, hab, pab=pab, o1=0, o2=0, &
                                             radius=radius, calculate_forces=.FALSE., &
                                             use_subpatch=.TRUE., subpatch_pattern=0)
                  fval_acc = fval_acc + hab(1, 1)*dvol*pab(1, 1)
               END DO
               task_val(it) = fval_acc
            END DO
!$OMP END DO
            DEALLOCATE (hab, pab)
!$OMP END PARALLEL

            DO it = 1, ntask
               charges_out(task_catom(it)) = task_val(it)
            END DO
            DEALLOCATE (task_catom, task_atom, task_kind, task_ra, task_val)
         END IF
      END IF

      CALL rs_grid_release(rs_v)
      IF (.NOT. my_local_only) CALL para_env%sum(charges_out)
      CALL timestop(handle)

   END SUBROUTINE cdft_hirshfeld_integrate_atoms

! **************************************************************************************************
!> \brief Zero-OOM streaming Hirshfeld constraint force contraction via integrate_pgf_product.
!> \param qs_env ...
!> \param force ...
!> \param strength ...
!> \param atom_of_kind ...
!> \param kind_of ...
! **************************************************************************************************
   SUBROUTINE cdft_hirshfeld_constraint_force(qs_env, force, strength, atom_of_kind, kind_of)
      USE grid_api,                        ONLY: integrate_pgf_product
      USE hirshfeld_types,                 ONLY: get_hirshfeld_info
      USE realspace_grid_types,            ONLY: transfer_pw2rs
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_force_type), DIMENSION(:), POINTER         :: force
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: strength
      INTEGER, DIMENSION(:), INTENT(IN)                  :: atom_of_kind, kind_of

      CHARACTER(len=*), PARAMETER :: routineN = 'cdft_hirshfeld_constraint_force'

      INTEGER :: atom_a, ctype, handle, i, iatom, iex, igroup, ikind, it, j, k, lb1, lb2, lb3, &
         m, natom, nspins, ntask_all, ntask_c, numexp, ub1, ub2, ub3
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: task_atom, task_kind
      INTEGER, DIMENSION(3)                              :: b_hi, b_lo, npts_global, perd, &
                                                            shift_local
      LOGICAL                                            :: has_interior, replicated, &
                                                            use_cached_fnorm
      LOGICAL, ALLOCATABLE, DIMENSION(:)                 :: is_catom
      REAL(KIND=dp)                                      :: alpha, atomic_cutoff, coef, d_val, &
                                                            dvol, eps_cut, radius, rho_eff, &
                                                            u_val, weight_inv_dvol
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: atom_coeff, task_coeff
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: atom_ra, f_acc, task_ra
      REAL(KIND=dp), DIMENSION(3)                        :: force_a, force_b, force_loc, ra
      REAL(KIND=dp), DIMENSION(3, 3)                     :: dh_inv
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: hab, pab
      REAL(KIND=dp), DIMENSION(:, :, :), POINTER         :: d_arr, rho1, rho2, u_arr, v_arr, w_arr
      TYPE(atomic_kind_type), DIMENSION(:), POINTER      :: atomic_kind_set
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(hirshfeld_constraint_type), POINTER           :: hirshfeld_control
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type)                               :: pw_u, pw_v
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_r3d_rs_type), POINTER                      :: fnorm, pw_rho_all_ptr
      TYPE(pw_r3d_rs_type), TARGET                       :: pw_rho_all_tmp
      TYPE(qs_rho_type), POINTER                         :: rho
      TYPE(realspace_grid_desc_type), POINTER            :: auxbas_rs_desc
      TYPE(realspace_grid_type)                          :: rs_work

      CALL timeset(routineN, handle)
      NULLIFY (atomic_kind_set, cell, dft_control, para_env, particle_set, pw_env, &
               auxbas_pw_pool, auxbas_rs_desc, rho, rho_r, fnorm, pw_rho_all_ptr, &
               d_arr, rho1, rho2, u_arr, v_arr, w_arr)
      CALL get_qs_env(qs_env, atomic_kind_set=atomic_kind_set, cell=cell, &
                      dft_control=dft_control, natom=natom, para_env=para_env, &
                      particle_set=particle_set, pw_env=pw_env, rho=rho)
      CALL qs_rho_get(rho, rho_r=rho_r)

      cdft_control => dft_control%qs_control%cdft_control
      hirshfeld_control => cdft_control%hirshfeld_control
      hirshfeld_env => hirshfeld_control%hirshfeld_env
      group => cdft_control%group
      nspins = dft_control%nspins
      eps_cut = hirshfeld_control%eps_cutoff
      atomic_cutoff = hirshfeld_control%atomic_cutoff

      CALL pw_env_get(pw_env, auxbas_rs_desc=auxbas_rs_desc, auxbas_pw_pool=auxbas_pw_pool)
      CALL get_hirshfeld_info(hirshfeld_env, fnorm=fnorm)
      use_cached_fnorm = .FALSE.
      IF (ASSOCIATED(fnorm)) THEN
         IF (ASSOCIATED(fnorm%array)) use_cached_fnorm = .TRUE.
      END IF
      IF (use_cached_fnorm) THEN
         pw_rho_all_ptr => fnorm
      ELSE
         CALL auxbas_pw_pool%create_pw(pw_rho_all_tmp)
         CALL cdft_hirshfeld_build_rho_all(qs_env, pw_rho_all_tmp)
         pw_rho_all_ptr => pw_rho_all_tmp
      END IF

      CALL auxbas_pw_pool%create_pw(pw_u)
      CALL auxbas_pw_pool%create_pw(pw_v)
      CALL rs_grid_create(rs_work, auxbas_rs_desc)
      CALL cdft_rsgrid_bounds(rs_work, npts_global, shift_local, b_lo, b_hi, perd, has_interior)
      dh_inv(:, :) = rs_work%desc%dh_inv(:, :)
      replicated = rs_work%desc%parallel .AND. .NOT. rs_work%desc%distributed

      dvol = group(1)%weight%pw_grid%dvol
      weight_inv_dvol = MERGE(1.0_dp, 1.0_dp/dvol, cdft_control%need_pot)

      lb1 = LBOUND(pw_u%array, 1)
      ub1 = UBOUND(pw_u%array, 1)
      lb2 = LBOUND(pw_u%array, 2)
      ub2 = UBOUND(pw_u%array, 2)
      lb3 = LBOUND(pw_u%array, 3)
      ub3 = UBOUND(pw_u%array, 3)

      d_arr => pw_rho_all_ptr%array
      u_arr => pw_u%array
      v_arr => pw_v%array
      rho1 => rho_r(1)%array
      IF (nspins > 1) THEN
         rho2 => rho_r(2)%array
      ELSE
         rho2 => rho_r(1)%array
      END IF

      ALLOCATE (atom_ra(3, natom), atom_coeff(natom), is_catom(natom))
      DO iatom = 1, natom
         atom_ra(:, iatom) = pbc(particle_set(iatom)%r, cell)
      END DO

      DO igroup = 1, SIZE(group)
         ctype = group(igroup)%constraint_type
         w_arr => group(igroup)%weight%array

!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(lb1, ub1, lb2, ub2, lb3, ub3, nspins, ctype, eps_cut, weight_inv_dvol, &
!$OMP                    rho1, rho2, w_arr, d_arr, u_arr, v_arr) &
!$OMP             PRIVATE(i, j, k, rho_eff, d_val, u_val) COLLAPSE(2) SCHEDULE(STATIC)
         DO k = lb3, ub3
            DO j = lb2, ub2
               DO i = lb1, ub1
                  d_val = d_arr(i, j, k)
                  IF (d_val > eps_cut) THEN
                     SELECT CASE (ctype)
                     CASE (cdft_charge_constraint)
                        IF (nspins == 1) THEN
                           rho_eff = rho1(i, j, k)
                        ELSE
                           rho_eff = rho1(i, j, k) + rho2(i, j, k)
                        END IF
                     CASE (cdft_magnetization_constraint)
                        IF (nspins == 1) THEN
                           rho_eff = rho1(i, j, k)
                        ELSE
                           rho_eff = rho1(i, j, k) - rho2(i, j, k)
                        END IF
                     CASE (cdft_alpha_constraint)
                        rho_eff = rho1(i, j, k)
                     CASE (cdft_beta_constraint)
                        IF (nspins == 1) THEN
                           rho_eff = 0.0_dp
                        ELSE
                           rho_eff = rho2(i, j, k)
                        END IF
                     CASE DEFAULT
                        rho_eff = 0.0_dp
                     END SELECT
                     u_val = rho_eff/d_val
                     u_arr(i, j, k) = u_val
                     v_arr(i, j, k) = u_val*(w_arr(i, j, k)*weight_inv_dvol)
                  ELSE
                     u_arr(i, j, k) = 0.0_dp
                     v_arr(i, j, k) = 0.0_dp
                  END IF
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO

         IF (.NOT. (ctype == cdft_charge_constraint .OR. &
                    ctype == cdft_magnetization_constraint .OR. &
                    ctype == cdft_alpha_constraint .OR. &
                    ctype == cdft_beta_constraint)) THEN
            CPABORT("Unknown constraint type.")
         END IF

         ! Term 1: + kappa_{g,A} * int (rho_eff / D) * d(rho_A)/dR_A d^3r (constraint atoms only)
         CALL transfer_pw2rs(rs_work, pw_u)
         IF (has_interior) THEN
            atom_coeff(:) = 0.0_dp
            is_catom(:) = .FALSE.
            DO m = 1, SIZE(group(igroup)%atoms)
               atom_a = group(igroup)%atoms(m)
               atom_coeff(atom_a) = atom_coeff(atom_a) + group(igroup)%coeff(m)
               is_catom(atom_a) = .TRUE.
            END DO
            ntask_c = 0
            DO atom_a = 1, natom
               IF (.NOT. is_catom(atom_a)) CYCLE
               ikind = kind_of(atom_a)
               IF (hirshfeld_env%kind_shape_fn(ikind)%numexp <= 0) CYCLE
               IF (replicated) THEN
                  IF (MODULO(atom_a, rs_work%desc%group_size) /= rs_work%desc%my_pos) CYCLE
               END IF
               ntask_c = ntask_c + 1
            END DO
            IF (ntask_c > 0) THEN
               ALLOCATE (task_atom(ntask_c), task_kind(ntask_c), task_coeff(ntask_c), &
                         task_ra(3, ntask_c), f_acc(3, ntask_c))
               it = 0
               DO atom_a = 1, natom
                  IF (.NOT. is_catom(atom_a)) CYCLE
                  ikind = kind_of(atom_a)
                  IF (hirshfeld_env%kind_shape_fn(ikind)%numexp <= 0) CYCLE
                  IF (replicated) THEN
                     IF (MODULO(atom_a, rs_work%desc%group_size) /= rs_work%desc%my_pos) CYCLE
                  END IF
                  it = it + 1
                  task_atom(it) = atom_a
                  task_kind(it) = ikind
                  task_coeff(it) = atom_coeff(atom_a)
                  task_ra(:, it) = atom_ra(:, atom_a)
               END DO

!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(ntask_c, task_atom, task_kind, task_ra, f_acc, hirshfeld_env, rs_work, &
!$OMP                 hirshfeld_control, atomic_cutoff, dvol, dh_inv, npts_global, &
!$OMP                 shift_local, b_lo, b_hi, perd) &
!$OMP          PRIVATE(it, ikind, atom_a, numexp, iex, alpha, coef, ra, radius, hab, pab, &
!$OMP                  force_a, force_b, force_loc)
               ALLOCATE (hab(1, 1), pab(1, 1))
!$OMP DO SCHEDULE(DYNAMIC)
               DO it = 1, ntask_c
                  ikind = task_kind(it)
                  atom_a = task_atom(it)
                  ra(:) = task_ra(:, it)
                  numexp = hirshfeld_env%kind_shape_fn(ikind)%numexp
                  force_loc(:) = 0.0_dp
                  DO iex = 1, numexp
                     alpha = hirshfeld_env%kind_shape_fn(ikind)%zet(iex)
                     coef = hirshfeld_env%kind_shape_fn(ikind)%coef(iex)
                     pab(1, 1) = coef*hirshfeld_env%charges(atom_a)
                     IF (hirshfeld_control%use_atomic_cutoff) THEN
                        radius = exp_radius_very_extended(la_min=0, la_max=0, lb_min=0, lb_max=0, &
                                                          ra=ra, rb=ra, rp=ra, &
                                                          zetp=alpha, eps=atomic_cutoff, &
                                                          pab=pab, o1=0, o2=0, &
                                                          prefactor=1.0_dp, cutoff=0.0_dp)
                     ELSE
                        radius = 100.0_dp
                     END IF
                     IF (radius <= 0.0_dp) CYCLE
                     IF (.NOT. cdft_intersects_rsgrid(ra, radius, dh_inv, npts_global, &
                                                      shift_local, b_lo, b_hi, perd)) CYCLE
                     hab(1, 1) = 0.0_dp
                     force_a(:) = 0.0_dp
                     force_b(:) = 0.0_dp
                     CALL integrate_pgf_product(0, alpha, 0, &
                                                0, 0.0_dp, 0, ra, [0.0_dp, 0.0_dp, 0.0_dp], &
                                                rs_work, hab, pab=pab, o1=0, o2=0, &
                                                radius=radius, calculate_forces=.TRUE., &
                                                force_a=force_a, force_b=force_b, use_virial=.FALSE., &
                                                use_subpatch=.TRUE., subpatch_pattern=0)
                     force_loc(:) = force_loc(:) + force_a(:)*dvol
                  END DO
                  f_acc(:, it) = force_loc(:)
               END DO
!$OMP END DO
               DEALLOCATE (hab, pab)
!$OMP END PARALLEL

               DO it = 1, ntask_c
                  atom_a = task_atom(it)
                  group(igroup)%integrated(:, atom_a) = &
                     group(igroup)%integrated(:, atom_a) + task_coeff(it)*f_acc(:, it)
               END DO
               DEALLOCATE (task_atom, task_kind, task_coeff, task_ra, f_acc)
            END IF
         END IF

         ! Term 2: - int (rho_eff * w_g / D) * d(rho_A)/dR_A d^3r (all atoms)
         CALL transfer_pw2rs(rs_work, pw_v)
         IF (has_interior) THEN
            ntask_all = 0
            DO atom_a = 1, natom
               ikind = kind_of(atom_a)
               IF (hirshfeld_env%kind_shape_fn(ikind)%numexp <= 0) CYCLE
               IF (replicated) THEN
                  IF (MODULO(atom_a, rs_work%desc%group_size) /= rs_work%desc%my_pos) CYCLE
               END IF
               ntask_all = ntask_all + 1
            END DO
            IF (ntask_all > 0) THEN
               ALLOCATE (task_atom(ntask_all), task_kind(ntask_all), task_ra(3, ntask_all), &
                         f_acc(3, ntask_all))
               it = 0
               DO atom_a = 1, natom
                  ikind = kind_of(atom_a)
                  IF (hirshfeld_env%kind_shape_fn(ikind)%numexp <= 0) CYCLE
                  IF (replicated) THEN
                     IF (MODULO(atom_a, rs_work%desc%group_size) /= rs_work%desc%my_pos) CYCLE
                  END IF
                  it = it + 1
                  task_atom(it) = atom_a
                  task_kind(it) = ikind
                  task_ra(:, it) = atom_ra(:, atom_a)
               END DO

!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(ntask_all, task_atom, task_kind, task_ra, f_acc, hirshfeld_env, rs_work, &
!$OMP                 hirshfeld_control, atomic_cutoff, dvol, dh_inv, npts_global, &
!$OMP                 shift_local, b_lo, b_hi, perd) &
!$OMP          PRIVATE(it, ikind, atom_a, numexp, iex, alpha, coef, ra, radius, hab, pab, &
!$OMP                  force_a, force_b, force_loc)
               ALLOCATE (hab(1, 1), pab(1, 1))
!$OMP DO SCHEDULE(DYNAMIC)
               DO it = 1, ntask_all
                  ikind = task_kind(it)
                  atom_a = task_atom(it)
                  ra(:) = task_ra(:, it)
                  numexp = hirshfeld_env%kind_shape_fn(ikind)%numexp
                  force_loc(:) = 0.0_dp
                  DO iex = 1, numexp
                     alpha = hirshfeld_env%kind_shape_fn(ikind)%zet(iex)
                     coef = hirshfeld_env%kind_shape_fn(ikind)%coef(iex)
                     pab(1, 1) = coef*hirshfeld_env%charges(atom_a)
                     IF (hirshfeld_control%use_atomic_cutoff) THEN
                        radius = exp_radius_very_extended(la_min=0, la_max=0, lb_min=0, lb_max=0, &
                                                          ra=ra, rb=ra, rp=ra, &
                                                          zetp=alpha, eps=atomic_cutoff, &
                                                          pab=pab, o1=0, o2=0, &
                                                          prefactor=1.0_dp, cutoff=0.0_dp)
                     ELSE
                        radius = 100.0_dp
                     END IF
                     IF (radius <= 0.0_dp) CYCLE
                     IF (.NOT. cdft_intersects_rsgrid(ra, radius, dh_inv, npts_global, &
                                                      shift_local, b_lo, b_hi, perd)) CYCLE
                     hab(1, 1) = 0.0_dp
                     force_a(:) = 0.0_dp
                     force_b(:) = 0.0_dp
                     CALL integrate_pgf_product(0, alpha, 0, &
                                                0, 0.0_dp, 0, ra, [0.0_dp, 0.0_dp, 0.0_dp], &
                                                rs_work, hab, pab=pab, o1=0, o2=0, &
                                                radius=radius, calculate_forces=.TRUE., &
                                                force_a=force_a, force_b=force_b, use_virial=.FALSE., &
                                                use_subpatch=.TRUE., subpatch_pattern=0)
                     force_loc(:) = force_loc(:) + force_a(:)*dvol
                  END DO
                  f_acc(:, it) = force_loc(:)
               END DO
!$OMP END DO
               DEALLOCATE (hab, pab)
!$OMP END PARALLEL

               DO it = 1, ntask_all
                  atom_a = task_atom(it)
                  group(igroup)%integrated(:, atom_a) = &
                     group(igroup)%integrated(:, atom_a) - f_acc(:, it)
               END DO
               DEALLOCATE (task_atom, task_kind, task_ra, f_acc)
            END IF
         END IF

         CALL para_env%sum(group(igroup)%integrated)
         IF (para_env%is_source()) THEN
            DO iatom = 1, natom
               ikind = kind_of(iatom)
               i = atom_of_kind(iatom)
               force(ikind)%rho_elec(:, i) = force(ikind)%rho_elec(:, i) + &
                                            group(igroup)%integrated(:, iatom)*strength(igroup)
            END DO
         END IF
      END DO

      DEALLOCATE (atom_ra, atom_coeff, is_catom)
      CALL rs_grid_release(rs_work)
      CALL auxbas_pw_pool%give_back_pw(pw_u)
      CALL auxbas_pw_pool%give_back_pw(pw_v)
      IF (.NOT. use_cached_fnorm) CALL auxbas_pw_pool%give_back_pw(pw_rho_all_tmp)
      CALL timestop(handle)

   END SUBROUTINE cdft_hirshfeld_constraint_force

! **************************************************************************************************
!> \brief Calculates the value of a CDFT constraint by integrating the product of the CDFT
!>        weight function and the realspace electron density
!> \param qs_env ...
! **************************************************************************************************
   SUBROUTINE cdft_constraint_integrate(qs_env)
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(len=*), PARAMETER :: routineN = 'cdft_constraint_integrate'

      INTEGER                                            :: handle, i, i_print, iatom, igroup, &
                                                            ikind, ivar, iw, jatom, natom, nvar
      LOGICAL                                            :: do_print_charges, has_charge_grids, &
                                                            is_becke, paw_atom
      REAL(kind=dp)                                      :: dvol, eps_cavity, sign
      REAL(kind=dp), ALLOCATABLE, DIMENSION(:)           :: dE, strength, target_val
      REAL(kind=dp), ALLOCATABLE, DIMENSION(:, :)        :: electronic_charge, gapw_offset
      TYPE(becke_constraint_type), POINTER               :: becke_control
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(mpole_rho_atom), DIMENSION(:), POINTER        :: mp_rho
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: charge, rho_r
      TYPE(qs_energy_type), POINTER                      :: energy
      TYPE(qs_kind_type), DIMENSION(:), POINTER          :: qs_kind_set
      TYPE(qs_rho_type), POINTER                         :: rho
      TYPE(rho0_mpole_type), POINTER                     :: rho0_mpole
      TYPE(section_vals_type), POINTER                   :: cdft_constraint_section

      NULLIFY (para_env, dft_control, particle_set, rho_r, energy, rho, &
               logger, cdft_constraint_section, qs_kind_set, mp_rho, &
               rho0_mpole, group, charge)
      CALL timeset(routineN, handle)
      logger => cp_get_default_logger()
      CALL get_qs_env(qs_env, &
                      particle_set=particle_set, &
                      rho=rho, &
                      natom=natom, &
                      dft_control=dft_control, &
                      para_env=para_env, &
                      qs_kind_set=qs_kind_set)
      CALL qs_rho_get(rho, rho_r=rho_r)
      CPASSERT(ASSOCIATED(qs_kind_set))
      cdft_constraint_section => section_vals_get_subs_vals(qs_env%input, "DFT%QS%CDFT")
      iw = cp_print_key_unit_nr(logger, cdft_constraint_section, "PROGRAM_RUN_INFO", extension=".cdftLog")
      cdft_control => dft_control%qs_control%cdft_control
      is_becke = (cdft_control%type == outer_scf_becke_constraint)
      becke_control => cdft_control%becke_control
      IF (is_becke .AND. .NOT. ASSOCIATED(becke_control)) &
         CPABORT("Becke control has not been allocated.")
      group => cdft_control%group
      i_print = MERGE(1, 0, iw > 0)
      CALL para_env%max(i_print)
      do_print_charges = cdft_control%atomic_charges .AND. (i_print > 0)
      has_charge_grids = .FALSE.
      IF (ASSOCIATED(cdft_control%charge) .AND. cdft_control%natoms > 0) THEN
         has_charge_grids = ASSOCIATED(cdft_control%charge(1)%array)
      END IF
      ! Initialize
      nvar = SIZE(cdft_control%target)
      ALLOCATE (strength(nvar))
      ALLOCATE (target_val(nvar))
      ALLOCATE (dE(nvar))
      strength(:) = cdft_control%strength(:)
      target_val(:) = cdft_control%target(:)
      sign = 1.0_dp
      dE = 0.0_dp
      dvol = group(1)%weight%pw_grid%dvol
      IF (do_print_charges) THEN
         charge => cdft_control%charge
         ALLOCATE (electronic_charge(cdft_control%natoms, dft_control%nspins))
         electronic_charge = 0.0_dp
      END IF
      ! Calculate value of constraint i.e. int ( rho(r) w(r) dr)
      DO i = 1, dft_control%nspins
         DO igroup = 1, SIZE(group)
            SELECT CASE (group(igroup)%constraint_type)
            CASE (cdft_charge_constraint)
               sign = 1.0_dp
            CASE (cdft_magnetization_constraint)
               IF (i == 1) THEN
                  sign = 1.0_dp
               ELSE
                  sign = -1.0_dp
               END IF
            CASE (cdft_alpha_constraint)
               sign = 1.0_dp
               IF (i == 2) CYCLE
            CASE (cdft_beta_constraint)
               sign = 1.0_dp
               IF (i == 1) CYCLE
            CASE DEFAULT
               CPABORT("Unknown constraint type.")
            END SELECT
            IF (is_becke .AND. (cdft_control%external_control .AND. becke_control%cavity_confine)) THEN
               ! With external control, we can use cavity_mat as a mask to kahan sum
               eps_cavity = becke_control%eps_cavity
               IF (igroup /= 1) &
                  CALL cp_abort(__LOCATION__, &
                                "Multiple constraints not yet supported by parallel mixed calculations.")
               IF (cdft_control%need_pot) THEN
                  dE(igroup) = dE(igroup) + sign*accurate_dot_product(group(igroup)%weight%array, rho_r(i)%array, &
                                                                      becke_control%cavity_mat, eps_cavity)*dvol
               ELSE
                  dE(igroup) = dE(igroup) + sign*accurate_dot_product(group(igroup)%weight%array, rho_r(i)%array, &
                                                                      becke_control%cavity_mat, eps_cavity)
               END IF
            ELSE
               dE(igroup) = dE(igroup) + sign*pw_integral_ab(group(igroup)%weight, rho_r(i), &
                                                             just_sum=(.NOT. cdft_control%need_pot), local_only=.TRUE.)
            END IF
         END DO
         IF (do_print_charges) THEN
            IF (has_charge_grids .AND. (is_becke .OR. cdft_control%transfer_pot)) THEN
               DO iatom = 1, cdft_control%natoms
                  electronic_charge(iatom, i) = pw_integral_ab(charge(iatom), rho_r(i), local_only=.TRUE.)
               END DO
            ELSE IF (.NOT. is_becke) THEN
               CALL cdft_hirshfeld_integrate_atoms(qs_env, rho_r(i), electronic_charge(:, i), local_only=.TRUE.)
            END IF
         END IF
      END DO
      IF (do_print_charges .AND. is_becke .AND. .NOT. has_charge_grids) THEN
         IF (dft_control%nspins >= 2) THEN
            CALL cdft_becke_integrate_charges_fast(qs_env, dft_control%nspins, rho_r(1), &
                                                   rho_r(2), dvol, electronic_charge)
         ELSE
            CALL cdft_becke_integrate_charges_fast(qs_env, 1, rho_r(1), dvol=dvol, &
                                                   charges_out=electronic_charge)
         END IF
      END IF
      CALL get_qs_env(qs_env, energy=energy)
      CALL para_env%sum(dE)
      IF (do_print_charges) THEN
         CALL para_env%sum(electronic_charge)
      END IF
      ! Use fragment densities as reference value (= Becke deformation density)
      IF (cdft_control%fragment_density .AND. .NOT. cdft_control%fragments_integrated) THEN
         CALL prepare_fragment_constraint(qs_env)
      END IF
      IF (dft_control%qs_control%gapw) THEN
         ! GAPW: add core charges (rho_hard - rho_soft)
         IF (cdft_control%fragment_density) &
            CALL cp_abort(__LOCATION__, &
                          "Fragment constraints not yet compatible with GAPW.")
         ALLOCATE (gapw_offset(nvar, dft_control%nspins))
         gapw_offset = 0.0_dp
         CALL get_qs_env(qs_env, rho0_mpole=rho0_mpole)
         CALL get_rho0_mpole(rho0_mpole, mp_rho=mp_rho)
         DO i = 1, dft_control%nspins
            DO igroup = 1, SIZE(group)
               DO iatom = 1, SIZE(group(igroup)%atoms)
                  SELECT CASE (group(igroup)%constraint_type)
                  CASE (cdft_charge_constraint)
                     sign = 1.0_dp
                  CASE (cdft_magnetization_constraint)
                     IF (i == 1) THEN
                        sign = 1.0_dp
                     ELSE
                        sign = -1.0_dp
                     END IF
                  CASE (cdft_alpha_constraint)
                     sign = 1.0_dp
                     IF (i == 2) CYCLE
                  CASE (cdft_beta_constraint)
                     sign = 1.0_dp
                     IF (i == 1) CYCLE
                  CASE DEFAULT
                     CPABORT("Unknown constraint type.")
                  END SELECT
                  jatom = group(igroup)%atoms(iatom)
                  CALL get_atomic_kind(particle_set(jatom)%atomic_kind, kind_number=ikind)
                  CALL get_qs_kind(qs_kind_set(ikind), paw_atom=paw_atom)
                  IF (paw_atom) THEN
                     gapw_offset(igroup, i) = gapw_offset(igroup, i) + sign*group(igroup)%coeff(iatom)*mp_rho(jatom)%q0(i)
                  END IF
               END DO
            END DO
         END DO
         IF (do_print_charges) THEN
            DO iatom = 1, cdft_control%natoms
               jatom = cdft_control%atoms(iatom)
               CALL get_atomic_kind(particle_set(jatom)%atomic_kind, kind_number=ikind)
               CALL get_qs_kind(qs_kind_set(ikind), paw_atom=paw_atom)
               IF (paw_atom) THEN
                  DO i = 1, dft_control%nspins
                     electronic_charge(iatom, i) = electronic_charge(iatom, i) + mp_rho(jatom)%q0(i)
                  END DO
               END IF
            END DO
         END IF
         DO i = 1, dft_control%nspins
            DO ivar = 1, nvar
               dE(ivar) = dE(ivar) + gapw_offset(ivar, i)
            END DO
         END DO
         DEALLOCATE (gapw_offset)
      END IF
      ! Update constraint value and energy
      cdft_control%value(:) = dE(:)
      energy%cdft = 0.0_dp
      DO ivar = 1, nvar
         energy%cdft = energy%cdft + (dE(ivar) - target_val(ivar))*strength(ivar)
      END DO
      ! Print constraint info and atomic CDFT charges
      CALL cdft_constraint_print(qs_env, electronic_charge)
      ! Deallocate tmp storage
      DEALLOCATE (dE, strength, target_val)
      IF (do_print_charges) DEALLOCATE (electronic_charge)
      CALL cp_print_key_finished_output(iw, logger, cdft_constraint_section, "PROGRAM_RUN_INFO")
      CALL timestop(handle)

   END SUBROUTINE cdft_constraint_integrate

! **************************************************************************************************
!> \brief Calculates atomic forces due to a CDFT constraint (Becke or Hirshfeld)
!> \param qs_env ...
! **************************************************************************************************
   SUBROUTINE cdft_constraint_force(qs_env)
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(len=*), PARAMETER :: routineN = 'cdft_constraint_force'

      INTEGER                                            :: handle, i, iatom, igroup, ikind, ispin, &
                                                            j, k, natom, nvar
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: atom_of_kind, kind_of
      INTEGER, DIMENSION(2, 3)                           :: bo
      INTEGER, DIMENSION(3)                              :: lb, ub
      REAL(kind=dp)                                      :: dvol, eps_cavity, sign
      REAL(kind=dp), ALLOCATABLE, DIMENSION(:)           :: strength
      REAL(KIND=dp), DIMENSION(:), POINTER               :: cutoffs
      TYPE(atomic_kind_type), DIMENSION(:), POINTER      :: atomic_kind_set
      TYPE(becke_constraint_type), POINTER               :: becke_control
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(qs_force_type), DIMENSION(:), POINTER         :: force
      TYPE(qs_rho_type), POINTER                         :: rho

      CALL timeset(routineN, handle)
      NULLIFY (atomic_kind_set, cell, para_env, dft_control, particle_set, &
               rho, rho_r, force, cutoffs, becke_control, group)

      CALL get_qs_env(qs_env, &
                      atomic_kind_set=atomic_kind_set, &
                      natom=natom, &
                      particle_set=particle_set, &
                      cell=cell, &
                      rho=rho, &
                      force=force, &
                      dft_control=dft_control, &
                      para_env=para_env)
      CALL qs_rho_get(rho, rho_r=rho_r)

      cdft_control => dft_control%qs_control%cdft_control
      becke_control => cdft_control%becke_control
      group => cdft_control%group
      nvar = SIZE(cdft_control%target)
      ALLOCATE (strength(nvar))
      strength(:) = cdft_control%strength(:)
      cutoffs => cdft_control%becke_control%cutoffs
      eps_cavity = cdft_control%becke_control%eps_cavity

      CALL get_atomic_kind_set(atomic_kind_set=atomic_kind_set, &
                               atom_of_kind=atom_of_kind, &
                               kind_of=kind_of)
      DO igroup = 1, SIZE(cdft_control%group)
         ALLOCATE (cdft_control%group(igroup)%integrated(3, natom))
         cdft_control%group(igroup)%integrated = 0.0_dp
      END DO

      lb(1:3) = rho_r(1)%pw_grid%bounds_local(1, 1:3)
      ub(1:3) = rho_r(1)%pw_grid%bounds_local(2, 1:3)
      bo = cdft_control%group(1)%weight%pw_grid%bounds_local
      dvol = cdft_control%group(1)%weight%pw_grid%dvol
      sign = 1.0_dp

      IF (cdft_control%type == outer_scf_becke_constraint) THEN
         IF (.NOT. cdft_control%becke_control%in_memory) THEN
            IF ((.NOT. cdft_control%transfer_pot) .AND. cell%orthorhombic .AND. &
                cp2k_hpc_becke_enabled() .AND. ASSOCIATED(cdft_control%becke_control%cutoffs)) THEN
               CALL cdft_becke_constraint_force_fast(qs_env, force, strength, atom_of_kind, kind_of)
               DEALLOCATE (strength)
               DO igroup = 1, SIZE(group)
                  DEALLOCATE (group(igroup)%integrated)
               END DO
               NULLIFY (group)
               CALL timestop(handle)
               RETURN
            END IF
            CALL becke_constraint_low(qs_env, just_gradients=.TRUE.)
         END IF

      ELSE IF (cdft_control%type == outer_scf_hirshfeld_constraint) THEN
         CALL cdft_hirshfeld_constraint_force(qs_env, force, strength, atom_of_kind, kind_of)
         DEALLOCATE (strength)
         DO igroup = 1, SIZE(group)
            DEALLOCATE (group(igroup)%integrated)
         END DO
         NULLIFY (group)
         CALL timestop(handle)
         RETURN
      END IF

      ! If no Becke Gaussian confinement
      IF (.NOT. ASSOCIATED(becke_control%cavity_mat)) THEN
         ! No external control
         DO k = bo(1, 1), bo(2, 1)
            DO j = bo(1, 2), bo(2, 2)
               DO i = bo(1, 3), bo(2, 3)
                  ! First check if this grid point should be skipped
                  IF (cdft_control%becke_control%cavity_confine) THEN
                     IF (cdft_control%becke_control%cavity%array(k, j, i) < eps_cavity) CYCLE
                  END IF

                  DO igroup = 1, SIZE(cdft_control%group)
                     DO iatom = 1, natom
                        DO ispin = 1, dft_control%nspins

                           SELECT CASE (cdft_control%group(igroup)%constraint_type)
                           CASE (cdft_charge_constraint)
                              sign = 1.0_dp
                           CASE (cdft_magnetization_constraint)
                              IF (ispin == 1) THEN
                                 sign = 1.0_dp
                              ELSE
                                 sign = -1.0_dp
                              END IF
                           CASE (cdft_alpha_constraint)
                              sign = 1.0_dp
                              IF (ispin == 2) CYCLE
                           CASE (cdft_beta_constraint)
                              sign = 1.0_dp
                              IF (ispin == 1) CYCLE
                           CASE DEFAULT
                              CPABORT("Unknown constraint type.")
                           END SELECT

                           IF (cdft_control%type == outer_scf_becke_constraint) THEN

                              cdft_control%group(igroup)%integrated(:, iatom) = &
                                 cdft_control%group(igroup)%integrated(:, iatom) + sign* &
                                 cdft_control%group(igroup)%gradients(3*(iatom - 1) + 1:3*(iatom - 1) + 3, k, j, i) &
                                 *rho_r(ispin)%array(k, j, i) &
                                 *dvol

                           END IF

                        END DO
                     END DO
                  END DO
               END DO
            END DO
         END DO

         ! If Becke Gaussian confinement
      ELSE
         DO k = LBOUND(cdft_control%becke_control%cavity_mat, 1), UBOUND(cdft_control%becke_control%cavity_mat, 1)
            DO j = LBOUND(cdft_control%becke_control%cavity_mat, 2), UBOUND(cdft_control%becke_control%cavity_mat, 2)
               DO i = LBOUND(cdft_control%becke_control%cavity_mat, 3), UBOUND(cdft_control%becke_control%cavity_mat, 3)

                  ! First check if this grid point should be skipped
                  IF (cdft_control%becke_control%cavity_mat(k, j, i) < eps_cavity) CYCLE

                  DO igroup = 1, SIZE(group)
                     DO iatom = 1, natom
                        DO ispin = 1, dft_control%nspins
                           SELECT CASE (group(igroup)%constraint_type)
                           CASE (cdft_charge_constraint)
                              sign = 1.0_dp
                           CASE (cdft_magnetization_constraint)
                              IF (ispin == 1) THEN
                                 sign = 1.0_dp
                              ELSE
                                 sign = -1.0_dp
                              END IF
                           CASE (cdft_alpha_constraint)
                              sign = 1.0_dp
                              IF (ispin == 2) CYCLE
                           CASE (cdft_beta_constraint)
                              sign = 1.0_dp
                              IF (ispin == 1) CYCLE
                           CASE DEFAULT
                              CPABORT("Unknown constraint type.")
                           END SELECT

                           ! Integrate gradient of weight function
                           IF (cdft_control%type == outer_scf_becke_constraint) THEN

                              cdft_control%group(igroup)%integrated(:, iatom) = &
                                 cdft_control%group(igroup)%integrated(:, iatom) + sign* &
                                 cdft_control%group(igroup)%gradients(3*(iatom - 1) + 1:3*(iatom - 1) + 3, k, j, i) &
                                 *rho_r(ispin)%array(k, j, i) &
                                 *dvol

                           END IF

                        END DO
                     END DO
                  END DO
               END DO
            END DO
         END DO
      END IF

      IF (.NOT. cdft_control%transfer_pot) THEN
         IF (cdft_control%type == outer_scf_becke_constraint) THEN
            DO igroup = 1, SIZE(group)
               DEALLOCATE (cdft_control%group(igroup)%gradients)
            END DO
         END IF
      END IF

      DO igroup = 1, SIZE(group)
         CALL para_env%sum(group(igroup)%integrated)
      END DO

      ! Update force only on master process. Otherwise force due to constraint becomes multiplied
      ! by the number of processes when the final force%rho_elec is constructed in qs_force
      ! by mp_summing [the final integrated(:,:) is distributed on all processors]
      IF (para_env%is_source()) THEN
         DO igroup = 1, SIZE(group)
            DO iatom = 1, natom
               ikind = kind_of(iatom)
               i = atom_of_kind(iatom)
               force(ikind)%rho_elec(:, i) = force(ikind)%rho_elec(:, i) + group(igroup)%integrated(:, iatom)*strength(igroup)
            END DO
         END DO
      END IF

      DEALLOCATE (strength)
      DO igroup = 1, SIZE(group)
         DEALLOCATE (group(igroup)%integrated)
      END DO
      NULLIFY (group)

      CALL timestop(handle)

   END SUBROUTINE cdft_constraint_force

! **************************************************************************************************
!> \brief Prepare CDFT fragment constraints. Fragment densities are read from cube files, multiplied
!>        by the CDFT weight functions and integrated over the realspace grid.
!> \param qs_env ...
! **************************************************************************************************
   SUBROUTINE prepare_fragment_constraint(qs_env)
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(len=*), PARAMETER :: routineN = 'prepare_fragment_constraint'

      INTEGER                                            :: handle, i, iatom, igroup, natom, &
                                                            nelectron_total, nfrag_spins
      LOGICAL                                            :: has_charge_grids, is_becke, &
                                                            needs_spin_density
      REAL(kind=dp)                                      :: dvol, multiplier(2), nelectron_frag
      TYPE(becke_constraint_type), POINTER               :: becke_control
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type), ALLOCATABLE, DIMENSION(:)    :: rho_frag
      TYPE(qs_subsys_type), POINTER                      :: subsys

      NULLIFY (para_env, dft_control, logger, subsys, pw_env, auxbas_pw_pool, group)
      CALL timeset(routineN, handle)
      logger => cp_get_default_logger()
      CALL get_qs_env(qs_env, &
                      natom=natom, &
                      dft_control=dft_control, &
                      para_env=para_env)

      cdft_control => dft_control%qs_control%cdft_control
      is_becke = (cdft_control%type == outer_scf_becke_constraint)
      becke_control => cdft_control%becke_control
      IF (is_becke .AND. .NOT. ASSOCIATED(becke_control)) &
         CPABORT("Becke control has not been allocated.")
      group => cdft_control%group
      dvol = group(1)%weight%pw_grid%dvol
      ! Fragment densities are meaningful only for some calculation types
      IF (.NOT. qs_env%single_point_run) &
         CALL cp_abort(__LOCATION__, &
                       "CDFT fragment constraints are only compatible with single "// &
                       "point calculations (run_type ENERGY or ENERGY_FORCE).")
      IF (dft_control%qs_control%gapw) &
         CALL cp_abort(__LOCATION__, &
                       "CDFT fragment constraint not compatible with GAPW.")
      needs_spin_density = .FALSE.
      multiplier = 1.0_dp
      nfrag_spins = 1
      DO igroup = 1, SIZE(group)
         SELECT CASE (group(igroup)%constraint_type)
         CASE (cdft_charge_constraint)
            ! Do nothing
         CASE (cdft_magnetization_constraint)
            needs_spin_density = .TRUE.
         CASE (cdft_alpha_constraint, cdft_beta_constraint)
            CALL cp_abort(__LOCATION__, &
                          "CDFT fragment constraint not yet compatible with "// &
                          "spin specific constraints.")
         CASE DEFAULT
            CPABORT("Unknown constraint type.")
         END SELECT
      END DO
      IF (needs_spin_density) THEN
         nfrag_spins = 2
         DO i = 1, 2
            IF (cdft_control%flip_fragment(i)) multiplier(i) = -1.0_dp
         END DO
      END IF
      ! Read fragment reference densities
      ALLOCATE (cdft_control%fragments(nfrag_spins, 2))
      ALLOCATE (rho_frag(nfrag_spins))
      CALL get_qs_env(qs_env, pw_env=pw_env)
      CALL pw_env_get(pw_env, auxbas_pw_pool=auxbas_pw_pool)
      ! Total density (rho_alpha + rho_beta)
      CALL auxbas_pw_pool%create_pw(cdft_control%fragments(1, 1))
      CALL cp_cube_to_pw(cdft_control%fragments(1, 1), &
                         cdft_control%fragment_a_fname, 1.0_dp)
      CALL auxbas_pw_pool%create_pw(cdft_control%fragments(1, 2))
      CALL cp_cube_to_pw(cdft_control%fragments(1, 2), &
                         cdft_control%fragment_b_fname, 1.0_dp)
      ! Spin difference density (rho_alpha - rho_beta) if needed
      IF (needs_spin_density) THEN
         CALL auxbas_pw_pool%create_pw(cdft_control%fragments(2, 1))
         CALL cp_cube_to_pw(cdft_control%fragments(2, 1), &
                            cdft_control%fragment_a_spin_fname, multiplier(1))
         CALL auxbas_pw_pool%create_pw(cdft_control%fragments(2, 2))
         CALL cp_cube_to_pw(cdft_control%fragments(2, 2), &
                            cdft_control%fragment_b_spin_fname, multiplier(2))
      END IF
      ! Sum up fragments
      DO i = 1, nfrag_spins
         CALL auxbas_pw_pool%create_pw(rho_frag(i))
         CALL pw_copy(cdft_control%fragments(i, 1), rho_frag(i))
         CALL pw_axpy(cdft_control%fragments(i, 2), rho_frag(i), 1.0_dp)
         CALL auxbas_pw_pool%give_back_pw(cdft_control%fragments(i, 1))
         CALL auxbas_pw_pool%give_back_pw(cdft_control%fragments(i, 2))
      END DO
      DEALLOCATE (cdft_control%fragments)
      ! Check that the number of electrons is consistent
      CALL get_qs_env(qs_env, subsys=subsys)
      CALL qs_subsys_get(subsys, nelectron_total=nelectron_total)
      nelectron_frag = pw_integrate_function(rho_frag(1))
      IF (NINT(nelectron_frag) /= nelectron_total) &
         CALL cp_abort(__LOCATION__, &
                       "The number of electrons in the reference and interacting "// &
                       "configurations does not match. Check your fragment cube files.")
      ! Update constraint target value i.e. perform integration w_i*rho_frag_{tot/spin}*dr
      cdft_control%target = 0.0_dp
      DO igroup = 1, SIZE(group)
         IF (group(igroup)%constraint_type == cdft_charge_constraint) THEN
            i = 1
         ELSE
            i = 2
         END IF
         IF (is_becke .AND. (cdft_control%external_control .AND. becke_control%cavity_confine)) THEN
            IF (cdft_control%need_pot) THEN
               cdft_control%target(igroup) = cdft_control%target(igroup) + &
                                             accurate_dot_product(group(igroup)%weight%array, rho_frag(i)%array, &
                                                                  becke_control%cavity_mat, becke_control%eps_cavity)*dvol
            ELSE
               cdft_control%target(igroup) = cdft_control%target(igroup) + &
                                             accurate_dot_product(group(igroup)%weight%array, rho_frag(i)%array, &
                                                                  becke_control%cavity_mat, becke_control%eps_cavity)
            END IF
         ELSE
            cdft_control%target(igroup) = cdft_control%target(igroup) + &
                                          pw_integral_ab(group(igroup)%weight, rho_frag(i), &
                                                         just_sum=(.NOT. cdft_control%need_pot), local_only=.TRUE.)
         END IF
      END DO
      CALL para_env%sum(cdft_control%target)
      ! Calculate reference atomic charges int( w_i * rho_frag * dr )
      IF (cdft_control%atomic_charges) THEN
         ALLOCATE (cdft_control%charges_fragment(cdft_control%natoms, nfrag_spins))
         has_charge_grids = .FALSE.
         IF (ASSOCIATED(cdft_control%charge) .AND. cdft_control%natoms > 0) THEN
            has_charge_grids = ASSOCIATED(cdft_control%charge(1)%array)
         END IF
         IF (is_becke .AND. .NOT. has_charge_grids) THEN
            IF (nfrag_spins >= 2) THEN
               CALL cdft_becke_integrate_charges_fast(qs_env, nfrag_spins, rho_frag(1), &
                                                      rho_frag(2), dvol, cdft_control%charges_fragment)
            ELSE
               CALL cdft_becke_integrate_charges_fast(qs_env, 1, rho_frag(1), dvol=dvol, &
                                                      charges_out=cdft_control%charges_fragment)
            END IF
         ELSE
            DO i = 1, nfrag_spins
               IF (has_charge_grids .AND. (is_becke .OR. cdft_control%transfer_pot)) THEN
                  DO iatom = 1, cdft_control%natoms
                     cdft_control%charges_fragment(iatom, i) = &
                        pw_integral_ab(cdft_control%charge(iatom), rho_frag(i), local_only=.TRUE.)
                  END DO
               ELSE
                  CALL cdft_hirshfeld_integrate_atoms(qs_env, rho_frag(i), cdft_control%charges_fragment(:, i), local_only=.TRUE.)
               END IF
            END DO
         END IF
         CALL para_env%sum(cdft_control%charges_fragment)
      END IF
      DO i = 1, nfrag_spins
         CALL auxbas_pw_pool%give_back_pw(rho_frag(i))
      END DO
      DEALLOCATE (rho_frag)
      cdft_control%fragments_integrated = .TRUE.

      CALL timestop(handle)

   END SUBROUTINE prepare_fragment_constraint

END MODULE qs_cdft_methods
