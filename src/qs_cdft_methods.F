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
   USE hirshfeld_methods,               ONLY: hirshfeld_intersects_rsgrid,&
                                              hirshfeld_normalize,&
                                              hirshfeld_rsgrid_bounds
   USE hirshfeld_types,                 ONLY: hirshfeld_type
   USE input_constants,                 ONLY: cdft_alpha_constraint,&
                                              cdft_beta_constraint,&
                                              cdft_charge_constraint,&
                                              cdft_magnetization_constraint,&
                                              outer_scf_becke_constraint,&
                                              outer_scf_hirshfeld_constraint
   USE input_section_types,             ONLY: section_vals_get_subs_vals,&
                                              section_vals_type
   USE kinds,                           ONLY: dp
   USE message_passing,                 ONLY: mp_para_env_type
   USE particle_types,                  ONLY: particle_type
   USE pw_env_types,                    ONLY: pw_env_get,&
                                              pw_env_type
   USE pw_methods,                      ONLY: pw_axpy,&
                                              pw_integral_ab,&
                                              pw_integrate_function
   USE pw_pool_types,                   ONLY: pw_pool_type
   USE pw_types,                        ONLY: pw_r3d_rs_type
   USE qs_cdft_becke,                   ONLY: becke_build_weights,&
                                              becke_integrate_charges,&
                                              becke_integrate_force
   USE qs_cdft_types,                   ONLY: cdft_control_type,&
                                              cdft_group_type,&
                                              cp2k_hpc_becke_charge_cache_destroy,&
                                              hirshfeld_constraint_type
   USE qs_cdft_utils,                   ONLY: becke_constraint_init,&
                                              cdft_constraint_print,&
                                              cdft_print_hirshfeld_density,&
                                              cdft_print_weight_function,&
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

   PUBLIC :: cdft_apply_constraint, cdft_release_step_grids, cdft_add_potential

CONTAINS

! **************************************************************************************************
!> \brief Prepare a step once, then integrate its dimensionless weights at each SCF iteration.
!> \param qs_env Quickstep environment
!> \param pool auxiliary basis grid pool
!> \param control constraint definition and step workspace
!> \param calculate_forces integrate derivatives against the current density
! **************************************************************************************************
   SUBROUTINE cdft_apply_constraint(qs_env, pool, control, calculate_forces)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(pw_pool_type), POINTER                        :: pool
      TYPE(cdft_control_type), POINTER                   :: control
      LOGICAL, INTENT(IN)                                :: calculate_forces

      INTEGER                                            :: i, natom
      LOGICAL                                            :: do_kpoints
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(particle_type), DIMENSION(:), POINTER         :: particles

      IF (.NOT. ASSOCIATED(control%group(1)%weight)) THEN
         CALL get_qs_env(qs_env, do_kpoints=do_kpoints, natom=natom, dft_control=dft_control, cell=cell)
         IF (do_kpoints) CPABORT("CDFT constraints with k-points not supported.")
         IF (natom < control%natoms) &
            CALL cp_abort(__LOCATION__, "The number of constraint atoms exceeds the total number of atoms.")
         DO i = 1, SIZE(control%group)
            IF (control%group(i)%constraint_type /= cdft_charge_constraint .AND. dft_control%nspins == 1) &
               CPABORT("Spin constraints require a spin polarized calculation.")
            ALLOCATE (control%group(i)%weight)
            CALL pool%create_pw(control%group(i)%weight)
         END DO
         SELECT CASE (control%type)
         CASE (outer_scf_becke_constraint)
            CALL get_qs_env(qs_env, particle_set=particles)
            CALL becke_constraint_init(qs_env)
            CALL becke_build_weights(control, particles, pool%pw_grid, cell)
         CASE (outer_scf_hirshfeld_constraint)
            CALL hirshfeld_constraint_init(qs_env)
            CALL hirshfeld_constraint_low(qs_env)
         CASE DEFAULT
            CPABORT("Unknown constraint type.")
         END SELECT
         IF (control%print_weight) CALL cdft_print_weight_function(qs_env)
      END IF
      CALL cdft_constraint_integrate(qs_env)
      IF (calculate_forces) CALL cdft_constraint_force(qs_env)
   END SUBROUTINE cdft_apply_constraint

! **************************************************************************************************
!> \brief Return the grids for one geometry, retaining the immutable constraint definition.
!> \param control CDFT control
!> \param pool auxiliary basis grid pool
! **************************************************************************************************
   SUBROUTINE cdft_release_step_grids(control, pool)
      TYPE(cdft_control_type), INTENT(INOUT)             :: control
      TYPE(pw_pool_type), POINTER                        :: pool

      INTEGER                                            :: i

      DO i = 1, SIZE(control%group)
         IF (ASSOCIATED(control%group(i)%gradients)) DEALLOCATE (control%group(i)%gradients)
         IF (.NOT. ASSOCIATED(control%group(i)%weight)) CYCLE
         CALL pool%give_back_pw(control%group(i)%weight)
         DEALLOCATE (control%group(i)%weight)
      END DO
      SELECT CASE (control%type)
      CASE (outer_scf_becke_constraint)
         ASSOCIATE (becke => control%becke_control)
            CALL cp2k_hpc_becke_charge_cache_destroy(becke%charge_cache)
            IF (ASSOCIATED(becke%cavity%array)) CALL pool%give_back_pw(becke%cavity)
         END ASSOCIATE
      CASE (outer_scf_hirshfeld_constraint)
         ASSOCIATE (env => control%hirshfeld_control%hirshfeld_env)
            IF (ASSOCIATED(env%fnorm)) THEN
               IF (ASSOCIATED(env%fnorm%array)) CALL pool%give_back_pw(env%fnorm)
            END IF
         END ASSOCIATE
      END SELECT
      control%save_pot = .FALSE.
      control%transfer_pot = .FALSE.
      control%external_control = .FALSE.
   END SUBROUTINE cdft_release_step_grids

! **************************************************************************************************
!> \brief Spin factors for both the constraint and its functional derivative.
!> \param constraint_type charge, magnetization, alpha or beta
!> \return coefficients of the alpha and beta densities
! **************************************************************************************************
   FUNCTION cdft_spin_weights(constraint_type) RESULT(weights)
      INTEGER, INTENT(IN)                                :: constraint_type
      REAL(KIND=dp), DIMENSION(2)                        :: weights

      SELECT CASE (constraint_type)
      CASE (cdft_charge_constraint)
         weights = [1.0_dp, 1.0_dp]
      CASE (cdft_magnetization_constraint)
         weights = [1.0_dp, -1.0_dp]
      CASE (cdft_alpha_constraint)
         weights = [1.0_dp, 0.0_dp]
      CASE (cdft_beta_constraint)
         weights = [0.0_dp, 1.0_dp]
      CASE DEFAULT
         CPABORT("Unknown constraint type.")
      END SELECT
   END FUNCTION cdft_spin_weights

! **************************************************************************************************
!> \brief Add the CDFT potential in the volume-weighted KS representation.
!> \param control constraint definition
!> \param ispin spin channel
!> \param potential real-space KS potential
! **************************************************************************************************
   SUBROUTINE cdft_add_potential(control, ispin, potential)
      TYPE(cdft_control_type), INTENT(IN)                :: control
      INTEGER, INTENT(IN)                                :: ispin
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: potential

      INTEGER                                            :: i
      REAL(KIND=dp), DIMENSION(2)                        :: spin

      DO i = 1, SIZE(control%group)
         spin = cdft_spin_weights(control%group(i)%constraint_type)
         IF (spin(ispin) == 0.0_dp) CYCLE
         CALL pw_axpy(control%group(i)%weight, potential, spin(ispin)*control%strength(i)*potential%pw_grid%dvol)
      END DO
   END SUBROUTINE cdft_add_potential

! **************************************************************************************************
!> \brief Build dimensionless Hirshfeld weights from one shared promolecule density.
!> \param qs_env Quickstep environment
! **************************************************************************************************
   SUBROUTINE hirshfeld_constraint_low(qs_env)
      USE hirshfeld_types,                 ONLY: get_hirshfeld_info,&
                                                 set_hirshfeld_info
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(len=*), PARAMETER :: routineN = 'hirshfeld_constraint_low'

      INTEGER :: atom_a, handle, i, iatom, iex, igroup, ikind, it_global, j, natom, npme, &
         num_species, numexp, subpatch_pattern
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: atom_to_catom
      INTEGER, DIMENSION(3)                              :: b_hi, b_lo, npts_global, perd, &
                                                            shift_local
      INTEGER, DIMENSION(:), POINTER                     :: atom_list, cores
      LOGICAL                                            :: has_interior, keep_fnorm
      LOGICAL, ALLOCATABLE, DIMENSION(:)                 :: is_constraint
      REAL(kind=dp)                                      :: alpha, coef, radius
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
      TYPE(pw_r3d_rs_type), POINTER                      :: fnorm
      TYPE(realspace_grid_desc_type), POINTER            :: auxbas_rs_desc
      TYPE(pw_r3d_rs_type), ALLOCATABLE                 :: rho_group(:), rho_atom(:)
      TYPE(realspace_grid_type)                          :: rs_rho_all, rs_rho_constr
      TYPE(realspace_grid_type), ALLOCATABLE, &
         DIMENSION(:)                                    :: rs_single

      NULLIFY (atom_list, atomic_kind_set, dft_control, &
               hirshfeld_env, particle_set, pw_env, auxbas_pw_pool, &
               auxbas_rs_desc, cdft_control, pab, fnorm, &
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

      keep_fnorm = cdft_control%atomic_charges .OR. cdft_control%save_pot

      ALLOCATE (coefficients(natom))
      ALLOCATE (is_constraint(natom))

      subpatch_pattern = 0
      radius = 100.0_dp

      CALL pw_env_get(pw_env, auxbas_rs_desc=auxbas_rs_desc, &
                      auxbas_pw_pool=auxbas_pw_pool)
      CALL rs_grid_create(rs_rho_all, auxbas_rs_desc)
      CALL rs_grid_zero(rs_rho_all)
      CALL hirshfeld_rsgrid_bounds(rs_rho_all, npts_global, shift_local, b_lo, b_hi, perd, has_interior)
      dh_inv(:, :) = rs_rho_all%desc%dh_inv(:, :)

      ALLOCATE (rho_group(SIZE(cdft_control%group)))
      ! For each CDFT group
      DO igroup = 1, SIZE(cdft_control%group)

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
            ALLOCATE (rho_atom(cdft_control%natoms))
            ALLOCATE (rs_single(cdft_control%natoms))
            DO i = 1, cdft_control%natoms
               CALL rs_grid_create(rs_single(i), auxbas_rs_desc)
               CALL rs_grid_zero(rs_single(i))
            END DO
         END IF

         CALL auxbas_pw_pool%create_pw(rho_group(igroup))

         IF (igroup == 1) THEN
            CALL get_hirshfeld_info(hirshfeld_env, fnorm=fnorm)
            IF (.NOT. ASSOCIATED(fnorm)) THEN
               ALLOCATE (fnorm)
               CALL set_hirshfeld_info(hirshfeld_env, fnorm=fnorm)
            END IF
            IF (.NOT. ASSOCIATED(fnorm%array)) CALL auxbas_pw_pool%create_pw(fnorm)

            IF (hirshfeld_control%print_density) THEN
               DO iatom = 1, cdft_control%natoms
                  CALL auxbas_pw_pool%create_pw(rho_atom(iatom))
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
                     IF (.NOT. hirshfeld_intersects_rsgrid(ra, radius, dh_inv, npts_global, &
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
                        i = atom_to_catom(atom_a)
                        IF (i > 0) THEN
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
            CALL transfer_rs2pw(rs_rho_all, fnorm)
         END IF

         CALL transfer_rs2pw(rs_rho_constr, rho_group(igroup))
         CALL rs_grid_release(rs_rho_constr)

         ! Calculate weight function
         CALL hirshfeld_normalize(cdft_control%group(igroup)%weight%array, rho_group(igroup)%array, &
                                  fnorm%array, small=hirshfeld_control%eps_cutoff)

         IF (.NOT. hirshfeld_control%print_density) CALL auxbas_pw_pool%give_back_pw(rho_group(igroup))
      END DO

      IF (hirshfeld_control%print_density) THEN
         DO i = 1, cdft_control%natoms
            CALL transfer_rs2pw(rs_single(i), rho_atom(i))
            CALL rs_grid_release(rs_single(i))
         END DO
         CALL cdft_print_hirshfeld_density(qs_env, fnorm, rho_group, rho_atom)
         DO i = 1, SIZE(rho_atom)
            CALL auxbas_pw_pool%give_back_pw(rho_atom(i))
         END DO
         DO igroup = 1, SIZE(rho_group)
            CALL auxbas_pw_pool%give_back_pw(rho_group(igroup))
         END DO
      END IF
      IF (.NOT. keep_fnorm) CALL auxbas_pw_pool%give_back_pw(fnorm)
      CALL rs_grid_release(rs_rho_all)

      IF (ALLOCATED(coefficients)) DEALLOCATE (coefficients)
      IF (ALLOCATED(is_constraint)) DEALLOCATE (is_constraint)

      CALL timestop(handle)

   END SUBROUTINE hirshfeld_constraint_low

! **************************************************************************************************
!> \brief Stream Hirshfeld atomic charges int(rho_A(r)/D(r) * rho_pw(r) dr) without natom 3D grids.
!> \param qs_env ...
!> \param rho_pw ...
!> \param charges_out ...
! **************************************************************************************************
   SUBROUTINE cdft_hirshfeld_integrate_atoms(qs_env, rho_pw, charges_out)
      USE grid_api,                        ONLY: integrate_pgf_product
      USE hirshfeld_types,                 ONLY: get_hirshfeld_info
      USE realspace_grid_types,            ONLY: transfer_pw2rs
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_pw
      REAL(KIND=dp), DIMENSION(:), INTENT(OUT)           :: charges_out

      CHARACTER(len=*), PARAMETER :: routineN = 'cdft_hirshfeld_integrate_atoms'

      INTEGER                                            :: atom_a, handle, iex, ikind, it, m, &
                                                            ncatom, ntask, numexp
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: kind_of, task_atom, task_catom, task_kind
      INTEGER, DIMENSION(3)                              :: b_hi, b_lo, npts_global, perd, &
                                                            shift_local
      LOGICAL                                            :: has_interior, replicated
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
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type)                               :: rho_div_d
      TYPE(pw_r3d_rs_type), POINTER                      :: fnorm
      TYPE(realspace_grid_desc_type), POINTER            :: auxbas_rs_desc
      TYPE(realspace_grid_type)                          :: rs_v

      CALL timeset(routineN, handle)
      charges_out = 0.0_dp

      NULLIFY (atomic_kind_set, cell, dft_control, particle_set, pw_env, auxbas_pw_pool, &
               auxbas_rs_desc, fnorm)
      CALL get_qs_env(qs_env, atomic_kind_set=atomic_kind_set, cell=cell, dft_control=dft_control, &
                      particle_set=particle_set, pw_env=pw_env)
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
      CPASSERT(ASSOCIATED(fnorm))
      CPASSERT(ASSOCIATED(fnorm%array))

      CALL auxbas_pw_pool%create_pw(rho_div_d)
      CALL hirshfeld_normalize(rho_div_d%array, rho_pw%array, fnorm%array, small=hirshfeld_control%eps_cutoff)

      CALL rs_grid_create(rs_v, auxbas_rs_desc)
      CALL transfer_pw2rs(rs_v, rho_div_d)
      CALL auxbas_pw_pool%give_back_pw(rho_div_d)

      CALL hirshfeld_rsgrid_bounds(rs_v, npts_global, shift_local, b_lo, b_hi, perd, has_interior)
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
                  IF (.NOT. hirshfeld_intersects_rsgrid(ra, radius, dh_inv, npts_global, &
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
      CALL timestop(handle)

   END SUBROUTINE cdft_hirshfeld_integrate_atoms

! **************************************************************************************************
!> \brief Integrate local Hirshfeld weight derivatives.
!> \param qs_env Quickstep environment
!> \param kind_of atom to kind mapping
!> \param integrated local derivative by direction, atom and group
! **************************************************************************************************
   SUBROUTINE cdft_hirshfeld_constraint_force(qs_env, kind_of, integrated)
      USE grid_api,                        ONLY: integrate_pgf_product
      USE hirshfeld_types,                 ONLY: get_hirshfeld_info
      USE realspace_grid_types,            ONLY: transfer_pw2rs
      TYPE(qs_environment_type), POINTER                 :: qs_env
      INTEGER, DIMENSION(:), INTENT(IN)                  :: kind_of
      REAL(dp), DIMENSION(:, :, :), INTENT(OUT)          :: integrated

      CHARACTER(len=*), PARAMETER :: routineN = 'cdft_hirshfeld_constraint_force'

      REAL(dp), DIMENSION(2)                            :: spin
      INTEGER :: atom_a, handle, i, iatom, iex, igroup, ikind, it, j, k, lb1, lb2, lb3, &
         m, natom, nspins, ntask_all, ntask_c, numexp, ub1, ub2, ub3
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: task_atom, task_kind
      INTEGER, DIMENSION(3)                              :: b_hi, b_lo, npts_global, perd, &
                                                            shift_local
      LOGICAL                                            :: has_interior, replicated
      LOGICAL, ALLOCATABLE, DIMENSION(:)                 :: is_catom
      REAL(KIND=dp)                                      :: alpha, atomic_cutoff, coef, d_val, &
                                                            dvol, eps_cut, radius, rho_eff, &
                                                            u_val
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
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type)                               :: pw_u, pw_v
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_r3d_rs_type), POINTER                      :: fnorm
      TYPE(qs_rho_type), POINTER                         :: rho
      TYPE(realspace_grid_desc_type), POINTER            :: auxbas_rs_desc
      TYPE(realspace_grid_type)                          :: rs_work

      CALL timeset(routineN, handle)
      integrated = 0.0_dp
      NULLIFY (atomic_kind_set, cell, dft_control, particle_set, pw_env, &
               auxbas_pw_pool, auxbas_rs_desc, rho, rho_r, fnorm, &
               d_arr, rho1, rho2, u_arr, v_arr, w_arr)
      CALL get_qs_env(qs_env, atomic_kind_set=atomic_kind_set, cell=cell, &
                      dft_control=dft_control, natom=natom, &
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
      CPASSERT(ASSOCIATED(fnorm))
      CPASSERT(ASSOCIATED(fnorm%array))

      CALL auxbas_pw_pool%create_pw(pw_u)
      CALL auxbas_pw_pool%create_pw(pw_v)
      CALL rs_grid_create(rs_work, auxbas_rs_desc)
      CALL hirshfeld_rsgrid_bounds(rs_work, npts_global, shift_local, b_lo, b_hi, perd, has_interior)
      dh_inv(:, :) = rs_work%desc%dh_inv(:, :)
      replicated = rs_work%desc%parallel .AND. .NOT. rs_work%desc%distributed

      dvol = group(1)%weight%pw_grid%dvol

      lb1 = LBOUND(pw_u%array, 1)
      ub1 = UBOUND(pw_u%array, 1)
      lb2 = LBOUND(pw_u%array, 2)
      ub2 = UBOUND(pw_u%array, 2)
      lb3 = LBOUND(pw_u%array, 3)
      ub3 = UBOUND(pw_u%array, 3)

      d_arr => fnorm%array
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
         spin = cdft_spin_weights(group(igroup)%constraint_type)
         IF (nspins == 1) spin(2) = 0.0_dp
         w_arr => group(igroup)%weight%array

!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(lb1, ub1, lb2, ub2, lb3, ub3, spin, eps_cut, &
!$OMP                    rho1, rho2, w_arr, d_arr, u_arr, v_arr) &
!$OMP             PRIVATE(i, j, k, rho_eff, d_val, u_val) COLLAPSE(2) SCHEDULE(STATIC)
         DO k = lb3, ub3
            DO j = lb2, ub2
               DO i = lb1, ub1
                  d_val = d_arr(i, j, k)
                  IF (d_val > eps_cut) THEN
                     rho_eff = spin(1)*rho1(i, j, k) + spin(2)*rho2(i, j, k)
                     u_val = rho_eff/d_val
                     u_arr(i, j, k) = u_val
                     v_arr(i, j, k) = u_val*w_arr(i, j, k)
                  ELSE
                     u_arr(i, j, k) = 0.0_dp
                     v_arr(i, j, k) = 0.0_dp
                  END IF
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO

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
                     IF (.NOT. hirshfeld_intersects_rsgrid(ra, radius, dh_inv, npts_global, &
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
                  integrated(:, atom_a, igroup) = &
                     integrated(:, atom_a, igroup) + task_coeff(it)*f_acc(:, it)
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
                     IF (.NOT. hirshfeld_intersects_rsgrid(ra, radius, dh_inv, npts_global, &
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
                  integrated(:, atom_a, igroup) = &
                     integrated(:, atom_a, igroup) - f_acc(:, it)
               END DO
               DEALLOCATE (task_atom, task_kind, task_ra, f_acc)
            END IF
         END IF

      END DO

      DEALLOCATE (atom_ra, atom_coeff, is_catom)
      CALL rs_grid_release(rs_work)
      CALL auxbas_pw_pool%give_back_pw(pw_u)
      CALL auxbas_pw_pool%give_back_pw(pw_v)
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
      LOGICAL                                            :: do_print_charges, paw_atom
      REAL(KIND=dp), DIMENSION(2)                        :: spin
      REAL(kind=dp)                                      :: sign
      REAL(kind=dp), ALLOCATABLE, DIMENSION(:)           :: dE
      REAL(kind=dp), ALLOCATABLE, DIMENSION(:, :)        :: electronic_charge, gapw_offset
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(mpole_rho_atom), DIMENSION(:), POINTER        :: mp_rho
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(qs_energy_type), POINTER                      :: energy
      TYPE(qs_kind_type), DIMENSION(:), POINTER          :: qs_kind_set
      TYPE(qs_rho_type), POINTER                         :: rho
      TYPE(rho0_mpole_type), POINTER                     :: rho0_mpole
      TYPE(section_vals_type), POINTER                   :: cdft_constraint_section

      NULLIFY (para_env, dft_control, particle_set, rho_r, energy, rho, &
               logger, cdft_constraint_section, qs_kind_set, mp_rho, &
               rho0_mpole, group)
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
      group => cdft_control%group
      i_print = MERGE(1, 0, iw > 0)
      CALL para_env%max(i_print)
      do_print_charges = cdft_control%atomic_charges .AND. (i_print > 0)
      IF (cdft_control%fragment_density .AND. .NOT. cdft_control%fragments_integrated) THEN
         CALL prepare_fragment_constraint(qs_env)
      END IF
      nvar = SIZE(cdft_control%target)
      ALLOCATE (dE(nvar))
      dE = 0.0_dp
      IF (do_print_charges) THEN
         ALLOCATE (electronic_charge(cdft_control%natoms, dft_control%nspins))
         electronic_charge = 0.0_dp
      END IF
      ! Calculate value of constraint i.e. int ( rho(r) w(r) dr)
      DO i = 1, dft_control%nspins
         DO igroup = 1, SIZE(group)
            spin = cdft_spin_weights(group(igroup)%constraint_type)
            sign = spin(i)
            IF (sign == 0.0_dp) CYCLE
            dE(igroup) = dE(igroup) + sign*pw_integral_ab(group(igroup)%weight, rho_r(i), local_only=.TRUE.)
         END DO
      END DO
      IF (do_print_charges) CALL integrate_atomic_charges(qs_env, cdft_control, rho_r(:dft_control%nspins), electronic_charge)
      CALL get_qs_env(qs_env, energy=energy)
      CALL para_env%sum(dE)
      IF (do_print_charges) THEN
         CALL para_env%sum(electronic_charge)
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
                  spin = cdft_spin_weights(group(igroup)%constraint_type)
                  sign = spin(i)
                  IF (sign == 0.0_dp) CYCLE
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
         energy%cdft = energy%cdft + &
                       (dE(ivar) - cdft_control%target(ivar))*cdft_control%strength(ivar)
      END DO
      ! Print constraint info and atomic CDFT charges
      CALL cdft_constraint_print(qs_env, electronic_charge)
      ! Deallocate tmp storage
      DEALLOCATE (dE)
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

      INTEGER                                            :: handle, i, iatom, igroup, ikind, ispin, j, k, natom, ng
      INTEGER, ALLOCATABLE                               :: atom_of_kind(:), kind_of(:)
      REAL(dp), ALLOCATABLE                              :: integrated(:, :, :), spin(:, :)
      REAL(dp)                                           :: factor
      TYPE(atomic_kind_type), DIMENSION(:), POINTER      :: atomic_kind_set
      TYPE(cdft_control_type), POINTER                   :: control
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(particle_type), DIMENSION(:), POINTER         :: particles
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(qs_force_type), DIMENSION(:), POINTER         :: force
      TYPE(qs_rho_type), POINTER                         :: rho

      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, atomic_kind_set=atomic_kind_set, natom=natom, particle_set=particles, &
                      cell=cell, rho=rho, force=force, dft_control=dft_control, para_env=para_env)
      CALL get_atomic_kind_set(atomic_kind_set=atomic_kind_set, atom_of_kind=atom_of_kind, kind_of=kind_of)
      control => dft_control%qs_control%cdft_control
      ng = SIZE(control%group)
      ALLOCATE (integrated(3, natom, ng))
      IF (control%type == outer_scf_hirshfeld_constraint) THEN
         CALL cdft_hirshfeld_constraint_force(qs_env, kind_of, integrated)
      ELSE
         CALL qs_rho_get(rho, rho_r=rho_r)
         ALLOCATE (spin(2, ng))
         DO igroup = 1, ng
            spin(:, igroup) = cdft_spin_weights(control%group(igroup)%constraint_type)*rho_r(1)%pw_grid%dvol
         END DO
         IF (ASSOCIATED(control%group(1)%gradients)) THEN
            ! The compact gradient bounds already exclude empty cavity planes.
            integrated = 0.0_dp
            DO igroup = 1, ng
               ASSOCIATE (grad => control%group(igroup)%gradients)
                  DO ispin = 1, dft_control%nspins
                     IF (spin(ispin, igroup) == 0.0_dp) CYCLE
                     DO k = LBOUND(grad, 4), UBOUND(grad, 4)
                        DO j = LBOUND(grad, 3), UBOUND(grad, 3)
                           DO i = LBOUND(grad, 2), UBOUND(grad, 2)
                              factor = spin(ispin, igroup)*rho_r(ispin)%array(i, j, k)
                              DO iatom = 1, natom
                                 integrated(:, iatom, igroup) = integrated(:, iatom, igroup) + &
                                                                factor*grad(3*iatom - 2:3*iatom, i, j, k)
                              END DO
                           END DO
                        END DO
                     END DO
                  END DO
               END ASSOCIATE
            END DO
         ELSE
            CALL becke_integrate_force(control, particles, cell, rho_r(:dft_control%nspins), spin, integrated)
         END IF
      END IF
      CALL para_env%sum(integrated)
      ! qs_force reduces rho_elec later, so add the global constraint term only once.
      IF (para_env%is_source()) THEN
         DO igroup = 1, ng
            DO iatom = 1, natom
               ikind = kind_of(iatom)
               i = atom_of_kind(iatom)
               force(ikind)%rho_elec(:, i) = force(ikind)%rho_elec(:, i) + integrated(:, iatom, igroup)*control%strength(igroup)
            END DO
         END DO
      END IF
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

      INTEGER                                            :: handle, i, igroup, &
                                                            nelectron_total, nfrag_spins
      LOGICAL                                            :: needs_spin_density
      REAL(kind=dp)                                      :: multiplier(2), nelectron_frag
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cdft_group_type), DIMENSION(:), POINTER       :: group
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type), ALLOCATABLE, DIMENSION(:)    :: rho_frag
      TYPE(pw_r3d_rs_type)                               :: other
      TYPE(qs_subsys_type), POINTER                      :: subsys

      NULLIFY (para_env, dft_control, subsys, pw_env, auxbas_pw_pool, group)
      CALL timeset(routineN, handle)
      CALL get_qs_env(qs_env, &
                      dft_control=dft_control, &
                      para_env=para_env)

      cdft_control => dft_control%qs_control%cdft_control
      group => cdft_control%group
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
         IF (.NOT. group(igroup)%is_fragment_constraint) CYCLE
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
      ALLOCATE (rho_frag(nfrag_spins))
      CALL get_qs_env(qs_env, pw_env=pw_env)
      CALL pw_env_get(pw_env, auxbas_pw_pool=auxbas_pw_pool)
      CALL auxbas_pw_pool%create_pw(other)
      DO i = 1, nfrag_spins
         CALL auxbas_pw_pool%create_pw(rho_frag(i))
         IF (i == 1) THEN
            CALL cp_cube_to_pw(rho_frag(i), cdft_control%fragment_a_fname, 1.0_dp)
            CALL cp_cube_to_pw(other, cdft_control%fragment_b_fname, 1.0_dp)
         ELSE
            CALL cp_cube_to_pw(rho_frag(i), cdft_control%fragment_a_spin_fname, multiplier(1))
            CALL cp_cube_to_pw(other, cdft_control%fragment_b_spin_fname, multiplier(2))
         END IF
         CALL pw_axpy(other, rho_frag(i), 1.0_dp)
      END DO
      CALL auxbas_pw_pool%give_back_pw(other)
      ! Check that the number of electrons is consistent
      CALL get_qs_env(qs_env, subsys=subsys)
      CALL qs_subsys_get(subsys, nelectron_total=nelectron_total)
      nelectron_frag = pw_integrate_function(rho_frag(1))
      IF (NINT(nelectron_frag) /= nelectron_total) &
         CALL cp_abort(__LOCATION__, &
                       "The number of electrons in the reference and interacting "// &
                       "configurations does not match. Check your fragment cube files.")
      ! Update constraint target value i.e. perform integration w_i*rho_frag_{tot/spin}*dr
      DO igroup = 1, SIZE(group)
         IF (.NOT. group(igroup)%is_fragment_constraint) CYCLE
         i = MERGE(1, 2, group(igroup)%constraint_type == cdft_charge_constraint)
         cdft_control%target(igroup) = pw_integral_ab(group(igroup)%weight, rho_frag(i))
      END DO
      ! Calculate reference atomic charges int( w_i * rho_frag * dr )
      IF (cdft_control%atomic_charges) THEN
         ALLOCATE (cdft_control%charges_fragment(cdft_control%natoms, nfrag_spins))
         CALL integrate_atomic_charges(qs_env, cdft_control, rho_frag, cdft_control%charges_fragment)
         CALL para_env%sum(cdft_control%charges_fragment)
      END IF
      DO i = 1, nfrag_spins
         CALL auxbas_pw_pool%give_back_pw(rho_frag(i))
      END DO
      DEALLOCATE (rho_frag)
      cdft_control%fragments_integrated = .TRUE.

      CALL timestop(handle)

   END SUBROUTINE prepare_fragment_constraint

! **************************************************************************************************
!> \brief Local atomic charges for SCF output or fragment references.
!> \param qs_env Quickstep environment
!> \param control constraint definitions
!> \param rho spin densities
!> \param charges electronic populations by atom and spin
! **************************************************************************************************
   SUBROUTINE integrate_atomic_charges(qs_env, control, rho, charges)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(cdft_control_type), INTENT(IN)                :: control
      TYPE(pw_r3d_rs_type), DIMENSION(:), INTENT(IN)     :: rho
      REAL(dp), DIMENSION(:, :), INTENT(OUT)             :: charges

      INTEGER                                            :: i
      TYPE(cell_type), POINTER                           :: cell
      TYPE(particle_type), DIMENSION(:), POINTER         :: particles

      IF (control%type == outer_scf_becke_constraint) THEN
         CALL get_qs_env(qs_env, particle_set=particles, cell=cell)
         CALL becke_integrate_charges(control, particles, cell, rho, charges)
      ELSE
         DO i = 1, SIZE(rho)
            CALL cdft_hirshfeld_integrate_atoms(qs_env, rho(i), charges(:, i))
         END DO
      END IF
   END SUBROUTINE integrate_atomic_charges

END MODULE qs_cdft_methods
