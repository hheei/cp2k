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
   USE atomic_kind_types,               ONLY: atomic_kind_type,&
                                              get_atomic_kind_set
   USE cell_types,                      ONLY: cell_type
   USE cp_control_types,                ONLY: dft_control_type
   USE cp_files,                        ONLY: close_file,&
                                              open_file
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_type
   USE cp_output_handling,              ONLY: cp_print_key_finished_output,&
                                              cp_print_key_unit_nr
   USE cp_realspace_grid_cube,          ONLY: cp_cube_to_pw
   USE hirshfeld_methods,               ONLY: calculate_hirshfeld_normalization,&
                                              hfun_scale,&
                                              hirshfeld_integration,&
                                              promolecule_density
   USE hirshfeld_types,                 ONLY: hirshfeld_type
   USE input_constants,                 ONLY: cdft_alpha_constraint,&
                                              cdft_beta_constraint,&
                                              cdft_charge_constraint,&
                                              cdft_magnetization_constraint,&
                                              outer_scf_becke_constraint,&
                                              outer_scf_hirshfeld_constraint
   USE input_section_types,             ONLY: section_vals_get_subs_vals,&
                                              section_vals_type
   USE kahan_sum,                       ONLY: accurate_dot_product
   USE kinds,                           ONLY: dp
   USE message_passing,                 ONLY: mp_para_env_type
   USE particle_types,                  ONLY: particle_type
   USE pw_env_types,                    ONLY: pw_env_get,&
                                              pw_env_type
   USE pw_methods,                      ONLY: pw_axpy,&
                                              pw_integral_ab,&
                                              pw_integrate_function,&
                                              pw_multiply,&
                                              pw_zero
   USE pw_pool_types,                   ONLY: pw_pool_type
   USE pw_types,                        ONLY: pw_r3d_rs_type
   USE qs_cdft_becke,                   ONLY: becke_partition_create,&
                                              becke_partition_type,&
                                              becke_strip_cells,&
                                              becke_strip_create,&
                                              becke_strip_gradient,&
                                              becke_strip_type,&
                                              becke_strip_weight,&
                                              nstrip
   USE qs_cdft_types,                   ONLY: becke_constraint_type,&
                                              cdft_control_type,&
                                              cdft_group_type,&
                                              hirshfeld_constraint_type
   USE qs_cdft_utils,                   ONLY: becke_constraint_init,&
                                              becke_setup,&
                                              cdft_constraint_print,&
                                              cdft_print_hirshfeld_density,&
                                              hirshfeld_constraint_init
   USE qs_energy_types,                 ONLY: qs_energy_type
   USE qs_environment_types,            ONLY: get_qs_env,&
                                              qs_environment_type
   USE qs_force_types,                  ONLY: qs_force_type
   USE qs_rho_types,                    ONLY: qs_rho_get,&
                                              qs_rho_type
   USE qs_subsys_types,                 ONLY: qs_subsys_get,&
                                              qs_subsys_type
#include "./base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'qs_cdft_methods'
   LOGICAL, PARAMETER, PRIVATE          :: debug_this_module = .FALSE.

! *** Public subroutines ***

   PUBLIC :: becke_constraint, hirshfeld_constraint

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

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'becke_constraint'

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
            ! Calculate the Becke weight function
            CALL becke_constraint_low(qs_env)
         END IF
         ! Integrate the smooth density contribution. GAPW one-center terms are added
         ! while the Kohn-Sham matrix is assembled.
         CALL cdft_constraint_integrate(qs_env)
         IF (calculate_forces) CALL becke_constraint_force(qs_env)
      END IF
      CALL timestop(handle)

   END SUBROUTINE becke_constraint

! **************************************************************************************************
!> \brief Calculates the Becke weight functions and the weight functions of single atoms
!> \param qs_env the qs_env where to build the constraint
!> \par   History
!>        Created 03.2017 [Nico Holmberg]
! **************************************************************************************************
   SUBROUTINE becke_constraint_low(qs_env)
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'becke_constraint_low'

      INTEGER                                            :: handle, i, iatom, igroup, j, k, n
      INTEGER, DIMENSION(2, 3)                           :: bo
      REAL(KIND=dp), DIMENSION(nstrip)                   :: weight
      TYPE(becke_constraint_type), POINTER               :: becke_control
      TYPE(becke_partition_type)                         :: becke
      TYPE(becke_strip_type)                             :: strip
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set

      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, cell=cell, dft_control=dft_control, particle_set=particle_set)
      cdft_control => dft_control%qs_control%cdft_control
      becke_control => cdft_control%becke_control
      CALL becke_partition_create(becke, becke_control, cdft_control%atoms, particle_set, cell, &
                                  cdft_control%group(1)%weight%pw_grid)
      IF (becke_control%cavity_confine) becke%cavity => becke_control%cavity%array
      bo(:, :) = becke%pw_grid%bounds_local

!$OMP PARALLEL DEFAULT(NONE) SHARED(becke, bo, cdft_control) &
!$OMP          PRIVATE(i, iatom, igroup, j, k, n, strip, weight)
      CALL becke_strip_create(strip, becke)
!$OMP DO COLLAPSE(2) SCHEDULE(DYNAMIC)
      DO k = bo(1, 3), bo(2, 3)
         DO j = bo(1, 2), bo(2, 2)
            DO i = bo(1, 1), bo(2, 1), nstrip
               n = MIN(nstrip, bo(2, 1) - i + 1)
               CALL becke_strip_cells(strip, becke, [i, j, k], n)
               IF (strip%empty) CYCLE
               DO igroup = 1, SIZE(cdft_control%group)
                  weight(:) = becke_strip_weight(strip, cdft_control%group(igroup)%atoms, &
                                                 cdft_control%group(igroup)%coeff)
                  cdft_control%group(igroup)%weight%array(i:i + n - 1, j, k) = weight(1:n)
               END DO
               IF (cdft_control%atomic_charges) THEN
                  DO iatom = 1, cdft_control%natoms
                     cdft_control%charge(iatom)%array(i:i + n - 1, j, k) = &
                        strip%p(1:n, cdft_control%atoms(iatom))*strip%sum_inv(1:n)
                  END DO
               END IF
            END DO
         END DO
      END DO
!$OMP END DO
!$OMP END PARALLEL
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

      CHARACTER(LEN=*), PARAMETER :: routineN = 'hirshfeld_constraint'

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
            ! Calculate the Hirshfeld weight function
            CALL hirshfeld_constraint_low(qs_env)
         END IF
         ! Integrate the smooth density contribution. GAPW one-center terms are added
         ! while the Kohn-Sham matrix is assembled.
         CALL cdft_constraint_integrate(qs_env)
         IF (calculate_forces) CALL hirshfeld_constraint_force(qs_env)
      END IF
      CALL timestop(handle)

   END SUBROUTINE hirshfeld_constraint

! **************************************************************************************************
!> \brief Calculates the Hirshfeld weight functions
!> \param qs_env ...
! **************************************************************************************************
   SUBROUTINE hirshfeld_constraint_low(qs_env)
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'hirshfeld_constraint_low'

      INTEGER                                            :: handle, iatom, igroup
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(hirshfeld_constraint_type), POINTER           :: hirshfeld_control
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type)                               :: rho_group

      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, dft_control=dft_control, pw_env=pw_env)
      CALL pw_env_get(pw_env, auxbas_pw_pool=auxbas_pw_pool)
      cdft_control => dft_control%qs_control%cdft_control
      hirshfeld_control => cdft_control%hirshfeld_control
      hirshfeld_env => hirshfeld_control%hirshfeld_env

      ! The density of all atoms is kept for the forces
      CALL calculate_hirshfeld_normalization(qs_env, hirshfeld_env, hirshfeld_control%atomic_cutoff)

      CALL auxbas_pw_pool%create_pw(rho_group)
      DO igroup = 1, SIZE(cdft_control%group)
         CALL promolecule_density(qs_env, hirshfeld_env, rho_group, hirshfeld_control%atomic_cutoff, &
                                  cdft_control%group(igroup)%atoms, cdft_control%group(igroup)%coeff)
         CALL hfun_scale(cdft_control%group(igroup)%weight, rho_group, hirshfeld_env%fnorm, &
                         hirshfeld_control%eps_cutoff)
      END DO
      IF (cdft_control%atomic_charges) THEN
         DO iatom = 1, cdft_control%natoms
            CALL promolecule_density(qs_env, hirshfeld_env, rho_group, hirshfeld_control%atomic_cutoff, &
                                     cdft_control%atoms(iatom:iatom), [1.0_dp])
            CALL hfun_scale(cdft_control%charge(iatom), rho_group, hirshfeld_env%fnorm, &
                            hirshfeld_control%eps_cutoff)
         END DO
      END IF
      CALL auxbas_pw_pool%give_back_pw(rho_group)

      IF (hirshfeld_control%print_density) CALL cdft_print_hirshfeld_density(qs_env)

      CALL timestop(handle)

   END SUBROUTINE hirshfeld_constraint_low

! **************************************************************************************************
!> \brief Calculates the forces due to a Hirshfeld constraint. With the promolecule density D, the
!>        density n_A of atom A and the group weight w = SUM_A c_A*n_A/D
!>           d/dR_A INT rho*w = c_A*INT rho/D*dn_A/dR_A - INT rho*w/D*dn_A/dR_A
!> \param qs_env ...
! **************************************************************************************************
   SUBROUTINE hirshfeld_constraint_force(qs_env)
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'hirshfeld_constraint_force'

      INTEGER                                            :: handle, i, iatom, igroup, ispin, natom
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: atom_of_kind, kind_of
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: integral
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: deriv, gradient
      TYPE(atomic_kind_type), DIMENSION(:), POINTER      :: atomic_kind_set
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), POINTER                     :: group
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(hirshfeld_constraint_type), POINTER           :: hirshfeld_control
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type)                               :: rho_group, rho_weight
      TYPE(pw_r3d_rs_type), ALLOCATABLE, DIMENSION(:)    :: rho_norm
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(qs_force_type), DIMENSION(:), POINTER         :: force
      TYPE(qs_rho_type), POINTER                         :: rho

      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, atomic_kind_set=atomic_kind_set, dft_control=dft_control, force=force, &
                      natom=natom, pw_env=pw_env, rho=rho)
      CALL qs_rho_get(rho, rho_r=rho_r)
      CALL pw_env_get(pw_env, auxbas_pw_pool=auxbas_pw_pool)
      cdft_control => dft_control%qs_control%cdft_control
      hirshfeld_control => cdft_control%hirshfeld_control
      hirshfeld_env => hirshfeld_control%hirshfeld_env

      ALLOCATE (rho_norm(SIZE(rho_r)))
      DO ispin = 1, SIZE(rho_r)
         CALL auxbas_pw_pool%create_pw(rho_norm(ispin))
         CALL hfun_scale(rho_norm(ispin), rho_r(ispin), hirshfeld_env%fnorm, hirshfeld_control%eps_cutoff)
      END DO
      CALL auxbas_pw_pool%create_pw(rho_group)
      CALL auxbas_pw_pool%create_pw(rho_weight)
      CALL pw_zero(rho_weight)

      ALLOCATE (integral(natom), deriv(3, natom), gradient(3, natom))
      gradient = 0.0_dp
      DO igroup = 1, SIZE(cdft_control%group)
         group => cdft_control%group(igroup)
         CALL pw_zero(rho_group)
         DO ispin = 1, SIZE(rho_r)
            CALL pw_axpy(rho_norm(ispin), rho_group, &
                         cdft_control%strength(igroup)*cdft_spin_factor(group%constraint_type, ispin))
         END DO
         CALL pw_multiply(rho_weight, rho_group, group%weight)
         deriv = 0.0_dp
         CALL hirshfeld_integration(qs_env, hirshfeld_env, rho_group, integral, deriv, &
                                    hirshfeld_control%atomic_cutoff, group%atoms)
         DO i = 1, SIZE(group%atoms)
            iatom = group%atoms(i)
            gradient(:, iatom) = gradient(:, iatom) + group%coeff(i)*deriv(:, iatom)
         END DO
      END DO
      deriv = 0.0_dp
      CALL hirshfeld_integration(qs_env, hirshfeld_env, rho_weight, integral, deriv, &
                                 hirshfeld_control%atomic_cutoff)
      gradient(:, :) = gradient - deriv

      ! The contributions of all processes are summed up in qs_force
      CALL get_atomic_kind_set(atomic_kind_set, atom_of_kind=atom_of_kind, kind_of=kind_of)
      DO iatom = 1, natom
         ASSOCIATE (rho_elec => force(kind_of(iatom))%rho_elec(:, atom_of_kind(iatom)))
            rho_elec(:) = rho_elec + gradient(:, iatom)
         END ASSOCIATE
      END DO

      DO ispin = 1, SIZE(rho_r)
         CALL auxbas_pw_pool%give_back_pw(rho_norm(ispin))
      END DO
      CALL auxbas_pw_pool%give_back_pw(rho_group)
      CALL auxbas_pw_pool%give_back_pw(rho_weight)

      CALL timestop(handle)

   END SUBROUTINE hirshfeld_constraint_force

! **************************************************************************************************
!> \brief Factor of a spin density in the density that a constraint acts on
!> \param constraint_type ...
!> \param ispin ...
!> \return ...
! **************************************************************************************************
   FUNCTION cdft_spin_factor(constraint_type, ispin) RESULT(factor)
      INTEGER, INTENT(IN)                                :: constraint_type, ispin
      REAL(KIND=dp)                                      :: factor

      SELECT CASE (constraint_type)
      CASE (cdft_charge_constraint)
         factor = 1.0_dp
      CASE (cdft_magnetization_constraint)
         factor = MERGE(1.0_dp, -1.0_dp, ispin == 1)
      CASE (cdft_alpha_constraint)
         factor = MERGE(1.0_dp, 0.0_dp, ispin == 1)
      CASE (cdft_beta_constraint)
         factor = MERGE(1.0_dp, 0.0_dp, ispin == 2)
      CASE DEFAULT
         CPABORT("Unknown constraint type.")
      END SELECT

   END FUNCTION cdft_spin_factor

! **************************************************************************************************
!> \brief Calculates the value of a CDFT constraint by integrating the product of the CDFT
!>        weight function and the realspace electron density
!> \param qs_env ...
! **************************************************************************************************
   SUBROUTINE cdft_constraint_integrate(qs_env)
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'cdft_constraint_integrate'

      INTEGER                                            :: handle, i, iatom, igroup, ivar, iw, nvar
      LOGICAL                                            :: is_becke
      REAL(KIND=dp)                                      :: dvol, eps_cavity, sign
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: dE, strength, target_val
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: electronic_charge
      TYPE(becke_constraint_type), POINTER               :: becke_control
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: charge, rho_r
      TYPE(qs_energy_type), POINTER                      :: energy
      TYPE(qs_rho_type), POINTER                         :: rho
      TYPE(section_vals_type), POINTER                   :: cdft_constraint_section

      NULLIFY (para_env, dft_control, rho_r, energy, rho, &
               logger, cdft_constraint_section, group, charge)
      CALL timeset(routineN, handle)
      logger => cp_get_default_logger()
      CALL get_qs_env(qs_env, &
                      rho=rho, &
                      dft_control=dft_control, &
                      para_env=para_env)
      CALL qs_rho_get(rho, rho_r=rho_r)
      cdft_constraint_section => section_vals_get_subs_vals(qs_env%input, "DFT%QS%CDFT")
      iw = cp_print_key_unit_nr(logger, cdft_constraint_section, "PROGRAM_RUN_INFO", extension=".cdftLog")
      cdft_control => dft_control%qs_control%cdft_control
      is_becke = (cdft_control%type == outer_scf_becke_constraint)
      becke_control => cdft_control%becke_control
      IF (is_becke .AND. .NOT. ASSOCIATED(becke_control)) THEN
         CPABORT("Becke control has not been allocated.")
      END IF
      group => cdft_control%group
      ! Initialize
      nvar = SIZE(cdft_control%target)
      ALLOCATE (strength(nvar))
      ALLOCATE (target_val(nvar))
      ALLOCATE (dE(nvar))
      strength(:) = cdft_control%strength(:)
      dE = 0.0_dp
      dvol = group(1)%weight%pw_grid%dvol
      IF (cdft_control%atomic_charges) THEN
         charge => cdft_control%charge
         ALLOCATE (electronic_charge(cdft_control%natoms, dft_control%nspins))
         electronic_charge = 0.0_dp
      END IF
      ! Calculate value of constraint i.e. int ( rho(r) w(r) dr)
      DO i = 1, dft_control%nspins
         DO igroup = 1, SIZE(group)
            sign = cdft_spin_factor(group(igroup)%constraint_type, i)
            IF (sign == 0.0_dp) CYCLE
            IF (is_becke .AND. (cdft_control%external_control .AND. becke_control%cavity_confine)) THEN
               ! With external control, we can use cavity_mat as a mask to kahan sum
               eps_cavity = becke_control%eps_cavity
               IF (igroup /= 1) THEN
                  CALL cp_abort(__LOCATION__, &
                                "Multiple constraints not yet supported by parallel mixed calculations.")
               END IF
               dE(igroup) = dE(igroup) + sign*accurate_dot_product(group(igroup)%weight%array, rho_r(i)%array, &
                                                                   becke_control%cavity_mat, eps_cavity)*dvol
            ELSE
               dE(igroup) = dE(igroup) + sign*pw_integral_ab(group(igroup)%weight, rho_r(i), local_only=.TRUE.)
            END IF
         END DO
         IF (cdft_control%atomic_charges) THEN
            DO iatom = 1, cdft_control%natoms
               electronic_charge(iatom, i) = pw_integral_ab(charge(iatom), rho_r(i), local_only=.TRUE.)
            END DO
         END IF
      END DO
      CALL get_qs_env(qs_env, energy=energy)
      CALL para_env%sum(dE)
      IF (cdft_control%atomic_charges) THEN
         CALL para_env%sum(electronic_charge)
      END IF
      ! Use fragment densities as reference value (= Becke deformation density)
      IF (cdft_control%fragment_density .AND. .NOT. cdft_control%fragments_integrated) THEN
         CALL prepare_fragment_constraint(qs_env)
      END IF
      ! Update constraint value and energy
      ! Fragment integration above can replace the input target.
      target_val(:) = cdft_control%target(:)
      cdft_control%value(:) = dE(:)
      energy%cdft = 0.0_dp
      DO ivar = 1, nvar
         energy%cdft = energy%cdft + (dE(ivar) - target_val(ivar))*strength(ivar)
      END DO
      ! Print constraint info and atomic CDFT charges
      IF (.NOT. dft_control%qs_control%gapw) THEN
         CALL cdft_constraint_print(qs_env, electronic_charge)
      END IF
      ! Deallocate tmp storage
      DEALLOCATE (dE, strength, target_val)
      IF (cdft_control%atomic_charges) DEALLOCATE (electronic_charge)
      CALL cp_print_key_finished_output(iw, logger, cdft_constraint_section, "PROGRAM_RUN_INFO")
      CALL timestop(handle)

   END SUBROUTINE cdft_constraint_integrate

! **************************************************************************************************
!> \brief Calculates the forces due to a Becke constraint. The weights are functions of the cell
!>        functions P_i of the atoms, w = SUM_i c_i*P_i/SUM_i P_i, so dw/dP_i = (c_i - w)/SUM_i P_i
!> \param qs_env ...
! **************************************************************************************************
   SUBROUTINE becke_constraint_force(qs_env)
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'becke_constraint_force'

      INTEGER                                            :: handle, i, iatom, igroup, ispin, j, k, &
                                                            n, natom
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: atom_of_kind, kind_of
      INTEGER, DIMENSION(2, 3)                           :: bo
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: dcell, gradient
      REAL(KIND=dp), DIMENSION(nstrip)                   :: rho_group, weight
      TYPE(atomic_kind_type), DIMENSION(:), POINTER      :: atomic_kind_set
      TYPE(becke_constraint_type), POINTER               :: becke_control
      TYPE(becke_partition_type)                         :: becke
      TYPE(becke_strip_type)                             :: strip
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(qs_force_type), DIMENSION(:), POINTER         :: force
      TYPE(qs_rho_type), POINTER                         :: rho

      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, atomic_kind_set=atomic_kind_set, cell=cell, dft_control=dft_control, &
                      force=force, natom=natom, particle_set=particle_set, rho=rho)
      CALL qs_rho_get(rho, rho_r=rho_r)
      cdft_control => dft_control%qs_control%cdft_control
      becke_control => cdft_control%becke_control
      group => cdft_control%group
      ! the weights may come from another force_eval
      CALL becke_setup(becke_control, particle_set, atomic_kind_set)
      CALL becke_partition_create(becke, becke_control, cdft_control%atoms, particle_set, cell, &
                                  rho_r(1)%pw_grid)
      bo(:, :) = becke%pw_grid%bounds_local
      IF (ASSOCIATED(becke_control%cavity_mat)) THEN
         becke%cavity => becke_control%cavity_mat
         bo(:, 3) = [LBOUND(becke%cavity, 3), UBOUND(becke%cavity, 3)]
      ELSE IF (becke_control%cavity_confine) THEN
         becke%cavity => becke_control%cavity%array
      END IF

      ALLOCATE (gradient(3, natom))
      gradient = 0.0_dp
!$OMP PARALLEL DEFAULT(NONE) REDUCTION(+:gradient) &
!$OMP          SHARED(becke, bo, cdft_control, group, natom, rho_r) &
!$OMP          PRIVATE(dcell, i, iatom, igroup, ispin, j, k, n, rho_group, strip, weight)
      CALL becke_strip_create(strip, becke)
      ALLOCATE (dcell(nstrip, natom))
!$OMP DO COLLAPSE(2) SCHEDULE(DYNAMIC)
      DO k = bo(1, 3), bo(2, 3)
         DO j = bo(1, 2), bo(2, 2)
            DO i = bo(1, 1), bo(2, 1), nstrip
               n = MIN(nstrip, bo(2, 1) - i + 1)
               CALL becke_strip_cells(strip, becke, [i, j, k], n)
               IF (strip%empty) CYCLE
               dcell = 0.0_dp
               DO igroup = 1, SIZE(group)
                  rho_group = 0.0_dp
                  DO ispin = 1, SIZE(rho_r)
                     rho_group(1:n) = rho_group(1:n) + rho_r(ispin)%array(i:i + n - 1, j, k)* &
                                      cdft_spin_factor(group(igroup)%constraint_type, ispin)
                  END DO
                  rho_group(:) = rho_group*strip%sum_inv*cdft_control%strength(igroup)*becke%pw_grid%dvol
                  weight(:) = becke_strip_weight(strip, group(igroup)%atoms, group(igroup)%coeff)
                  DO iatom = 1, natom
                     dcell(:, iatom) = dcell(:, iatom) - rho_group*weight
                  END DO
                  DO iatom = 1, SIZE(group(igroup)%atoms)
                     ASSOCIATE (atom => group(igroup)%atoms(iatom))
                        dcell(:, atom) = dcell(:, atom) + rho_group*group(igroup)%coeff(iatom)
                     END ASSOCIATE
                  END DO
               END DO
               CALL becke_strip_gradient(strip, becke, dcell, gradient)
            END DO
         END DO
      END DO
!$OMP END DO
!$OMP END PARALLEL

      ! The contributions of all processes are summed up in qs_force
      CALL get_atomic_kind_set(atomic_kind_set, atom_of_kind=atom_of_kind, kind_of=kind_of)
      DO iatom = 1, natom
         ASSOCIATE (rho_elec => force(kind_of(iatom))%rho_elec(:, atom_of_kind(iatom)))
            rho_elec(:) = rho_elec + gradient(:, iatom)
         END ASSOCIATE
      END DO
      CALL timestop(handle)

   END SUBROUTINE becke_constraint_force

! **************************************************************************************************
!> \brief Prepare CDFT fragment constraints. Fragment densities are read from cube files, multiplied
!>        by the CDFT weight functions and integrated over the realspace grid.
!> \param qs_env ...
! **************************************************************************************************
   SUBROUTINE prepare_fragment_constraint(qs_env)
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'prepare_fragment_constraint'

      INTEGER                                            :: handle, i, iatom, igroup, natom, &
                                                            nelectron_total, nfrag_spins
      LOGICAL                                            :: is_becke, needs_spin_density
      REAL(KIND=dp)                                      :: dvol, multiplier(2), nelectron_frag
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
      IF (is_becke .AND. .NOT. ASSOCIATED(becke_control)) THEN
         CPABORT("Becke control has not been allocated.")
      END IF
      group => cdft_control%group
      dvol = group(1)%weight%pw_grid%dvol
      ! Fragment densities are meaningful only for some calculation types
      IF (.NOT. qs_env%single_point_run) THEN
         CALL cp_abort(__LOCATION__, &
                       "CDFT fragment constraints are only compatible with single "// &
                       "point calculations (run_type ENERGY or ENERGY_FORCE).")
      END IF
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
      IF (dft_control%qs_control%gapw) THEN
         CALL verify_gapw_fragment_cube(cdft_control%fragment_a_fname, spin_density=.FALSE.)
         CALL verify_gapw_fragment_cube(cdft_control%fragment_b_fname, spin_density=.FALSE.)
         IF (needs_spin_density) THEN
            CALL verify_gapw_fragment_cube(cdft_control%fragment_a_spin_fname, spin_density=.TRUE.)
            CALL verify_gapw_fragment_cube(cdft_control%fragment_b_spin_fname, spin_density=.TRUE.)
         END IF
      END IF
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
         CALL pw_axpy(rho_frag(i), cdft_control%fragments(i, 1), &
                      cdft_control%fragments(i, 2), 1.0_dp)
         CALL auxbas_pw_pool%give_back_pw(cdft_control%fragments(i, 1))
         CALL auxbas_pw_pool%give_back_pw(cdft_control%fragments(i, 2))
      END DO
      DEALLOCATE (cdft_control%fragments)
      ! Check that the number of electrons is consistent
      CALL get_qs_env(qs_env, subsys=subsys)
      CALL qs_subsys_get(subsys, nelectron_total=nelectron_total)
      nelectron_frag = pw_integrate_function(rho_frag(1))
      IF (NINT(nelectron_frag) /= nelectron_total) THEN
         CALL cp_abort(__LOCATION__, &
                       "The number of electrons in the reference and interacting "// &
                       "configurations does not match. Check your fragment cube files.")
      END IF
      ! Update constraint target value i.e. perform integration w_i*rho_frag_{tot/spin}*dr
      cdft_control%target = 0.0_dp
      DO igroup = 1, SIZE(group)
         IF (group(igroup)%constraint_type == cdft_charge_constraint) THEN
            i = 1
         ELSE
            i = 2
         END IF
         IF (is_becke .AND. (cdft_control%external_control .AND. becke_control%cavity_confine)) THEN
            cdft_control%target(igroup) = cdft_control%target(igroup) + &
                                          accurate_dot_product(group(igroup)%weight%array, rho_frag(i)%array, &
                                                               becke_control%cavity_mat, becke_control%eps_cavity)*dvol
         ELSE
            cdft_control%target(igroup) = cdft_control%target(igroup) + &
                                          pw_integral_ab(group(igroup)%weight, rho_frag(i), local_only=.TRUE.)
         END IF
      END DO
      CALL para_env%sum(cdft_control%target)
      ! Calculate reference atomic charges int( w_i * rho_frag * dr )
      IF (cdft_control%atomic_charges) THEN
         ALLOCATE (cdft_control%charges_fragment(cdft_control%natoms, nfrag_spins))
         DO i = 1, nfrag_spins
            DO iatom = 1, cdft_control%natoms
               cdft_control%charges_fragment(iatom, i) = &
                  pw_integral_ab(cdft_control%charge(iatom), rho_frag(i), local_only=.TRUE.)
            END DO
         END DO
         CALL para_env%sum(cdft_control%charges_fragment)
      END IF
      DO i = 1, nfrag_spins
         CALL auxbas_pw_pool%give_back_pw(rho_frag(i))
      END DO
      DEALLOCATE (rho_frag)
      cdft_control%fragments_integrated = .TRUE.

      CALL timestop(handle)

   CONTAINS

! **************************************************************************************************
!> \brief Require full-density cubes for GAPW fragment references.
!> \param filename cube file to inspect
!> \param spin_density whether a total spin-density title is expected
! **************************************************************************************************
      SUBROUTINE verify_gapw_fragment_cube(filename, spin_density)
         CHARACTER(LEN=*), INTENT(IN)                       :: filename
         LOGICAL, INTENT(IN)                                :: spin_density

         CHARACTER(LEN=256)                                 :: title
         INTEGER                                            :: input_unit, io_status
         LOGICAL                                            :: usable_cube

         usable_cube = .FALSE.
         IF (para_env%is_source()) THEN
            CALL open_file(file_name=TRIM(filename), file_status="OLD", &
                           file_action="READ", unit_number=input_unit)
            READ (input_unit, '(A)', IOSTAT=io_status) title
            IF (io_status == 0) THEN
               READ (input_unit, '(A)', IOSTAT=io_status) title
               usable_cube = io_status == 0
            END IF
            CALL close_file(input_unit)
            IF (usable_cube) THEN
               IF (spin_density) THEN
                  IF (INDEX(title, "SPIN DENSITY") > 0 .AND. &
                      INDEX(title, "TOTAL SPIN DENSITY") == 0) usable_cube = .FALSE.
               ELSE
                  IF (INDEX(title, "ELECTRON DENSITY") > 0 .AND. &
                      INDEX(title, "TOTAL ELECTRON DENSITY") == 0) usable_cube = .FALSE.
               END IF
            END IF
         END IF
         CALL para_env%bcast(usable_cube, 0)
         IF (.NOT. usable_cube) THEN
            CALL cp_abort(__LOCATION__, &
                          "GAPW fragment CDFT cannot use a regular CP2K GAPW density cube. "// &
                          "Generate the reference with "// &
                          "E_DENSITY_CUBE% DENSITY_INCLUDE TOTAL_DENSITY. "// &
                          "Invalid reference: "//TRIM(filename))
         END IF
      END SUBROUTINE verify_gapw_fragment_cube

   END SUBROUTINE prepare_fragment_constraint

END MODULE qs_cdft_methods
