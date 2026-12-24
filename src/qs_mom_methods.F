!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief methods for deltaSCF calculations
! **************************************************************************************************
MODULE qs_mom_methods
   USE bibliography,                    ONLY: Barca2018,&
                                              CarterFenk2020,&
                                              Gilbert2008,&
                                              cite_reference
   USE cp_blacs_env,                    ONLY: cp_blacs_env_type
   USE cp_dbcsr_api,                    ONLY: dbcsr_p_type
   USE cp_dbcsr_operations,             ONLY: cp_dbcsr_sm_fm_multiply
   USE cp_fm_basic_linalg,              ONLY: cp_fm_column_scale
   USE cp_fm_struct,                    ONLY: cp_fm_struct_create,&
                                              cp_fm_struct_release,&
                                              cp_fm_struct_type
   USE cp_fm_types,                     ONLY: cp_fm_create,&
                                              cp_fm_get_info,&
                                              cp_fm_release,&
                                              cp_fm_set_all,&
                                              cp_fm_to_fm,&
                                              cp_fm_type,&
                                              cp_fm_vectorsnorm,&
                                              cp_fm_vectorssum
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_type
   USE cp_output_handling,              ONLY: cp_print_key_finished_output,&
                                              cp_print_key_unit_nr,&
                                              medium_print_level
   USE input_constants,                 ONLY: momproj_norm,&
                                              momproj_sum,&
                                              momtype_imom,&
                                              momtype_mom,&
                                              momtype_step
   USE input_section_types,             ONLY: section_vals_type
   USE kinds,                           ONLY: dp
   USE parallel_gemm_api,               ONLY: parallel_gemm
   USE qs_density_matrices,             ONLY: calculate_density_matrix
   USE qs_mo_methods,                   ONLY: make_basis_sm
   USE qs_mo_occupation,                ONLY: set_mo_occupation
   USE qs_mo_types,                     ONLY: get_mo_set,&
                                              mo_set_type,&
                                              set_mo_set
   USE qs_scf_diagonalization,          ONLY: general_eigenproblem
   USE qs_scf_types,                    ONLY: qs_scf_env_type
   USE scf_control_types,               ONLY: scf_control_type
   USE string_utilities,                ONLY: integer_to_string
   USE util,                            ONLY: sort,&
                                              sort_unique
#include "./base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'qs_mom_methods'

   PUBLIC  :: do_mom_guess, do_mom_diag, step_record_gaps, step_sort_orbitals
   PRIVATE :: mom_is_unique_orbital_indices, mom_reoccupy_orbitals

   ! exceeds every orbital energy difference that separates an electron from a deep core hole
   REAL(KIND=dp), PARAMETER, PRIVATE :: step_probe_shift = 1.0E4_dp
   ! positive HOMO-LUMO gap above which STEP_DYNAMIC uses zero level shift
   REAL(KIND=dp), PARAMETER, PRIVATE :: step_safe_gap = 0.01_dp
   ! occupation threshold for treating an MO as occupied in MOM_TYPE STEP
   REAL(KIND=dp), PARAMETER, PRIVATE :: step_eps_occ = 1.0E-6_dp

CONTAINS

! **************************************************************************************************
!> \brief check that every molecular orbital index appears only once in each
!>        (de-)occupation list supplied by user. Check that all the indices
!>        are positive integers and abort if it is not the case.
!> \param  iarr      list of molecular orbital indices to be checked
!> \return .true. if all the elements are unique or the list contains
!>         exactly one 0 element (meaning no excitation)
!> \par History
!>      01.2016 created [Sergey Chulkov]
! **************************************************************************************************
   FUNCTION mom_is_unique_orbital_indices(iarr) RESULT(is_unique)
      INTEGER, DIMENSION(:), POINTER                     :: iarr
      LOGICAL                                            :: is_unique

      CHARACTER(LEN=*), PARAMETER :: routineN = 'mom_is_unique_orbital_indices'

      INTEGER                                            :: handle, norbs
      INTEGER, DIMENSION(:), POINTER                     :: tmp_iarr

      CALL timeset(routineN, handle)

      CPASSERT(ASSOCIATED(iarr))
      norbs = SIZE(iarr)

      IF (norbs > 0) THEN
         ALLOCATE (tmp_iarr(norbs))

         tmp_iarr(:) = iarr(:)
         CALL sort_unique(tmp_iarr, is_unique)

         ! Ensure that all orbital indices are positive integers.
         ! A special value '0' means 'disabled keyword',
         ! it must appear once to be interpreted in such a way
         IF (tmp_iarr(1) < 0 .OR. (tmp_iarr(1) == 0 .AND. norbs > 1)) THEN
            CPABORT("MOM: all molecular orbital indices must be positive integer numbers")
         END IF

         DEALLOCATE (tmp_iarr)
      END IF

      is_unique = .TRUE.

      CALL timestop(handle)

   END FUNCTION mom_is_unique_orbital_indices

! **************************************************************************************************
!> \brief swap occupation numbers between molecular orbitals
!>        from occupation and de-occupation lists
!> \param mo_set        set of molecular orbitals
!> \param deocc_orb_set list of de-occupied orbital indices
!> \param occ_orb_set   list of newly occupied orbital indices
!> \param spin          spin component of the molecular orbitals;
!>                      to be used for diagnostic messages
!> \par History
!>      01.2016 created [Sergey Chulkov]
! **************************************************************************************************
   SUBROUTINE mom_reoccupy_orbitals(mo_set, deocc_orb_set, occ_orb_set, spin)
      TYPE(mo_set_type), INTENT(INOUT)                   :: mo_set
      INTEGER, DIMENSION(:), POINTER                     :: deocc_orb_set, occ_orb_set
      CHARACTER(LEN=*), INTENT(IN)                       :: spin

      CHARACTER(LEN=*), PARAMETER :: routineN = 'mom_reoccupy_orbitals'

      CHARACTER(LEN=10)                                  :: str_iorb, str_norbs
      CHARACTER(LEN=3)                                   :: str_prefix
      INTEGER                                            :: handle, homo, iorb, lfomo, nao, nmo, &
                                                            norbs
      REAL(KIND=dp)                                      :: maxocc
      REAL(KIND=dp), DIMENSION(:), POINTER               :: occ_nums

      CALL timeset(routineN, handle)

      ! MOM electron excitation should preserve both the number of electrons and
      ! multiplicity of the electronic system thus ensuring the following constraint :
      ! norbs = SIZE(deocc_orb_set) == SIZE(occ_orb_set)
      norbs = SIZE(deocc_orb_set)

      ! the following assertion should never raise an exception
      CPASSERT(SIZE(deocc_orb_set) == SIZE(occ_orb_set))

      ! MOM does not follow aufbau principle producing non-uniformly occupied orbitals
      CALL set_mo_set(mo_set=mo_set, uniform_occupation=.FALSE.)

      IF (deocc_orb_set(1) /= 0 .AND. occ_orb_set(1) /= 0) THEN
         CALL get_mo_set(mo_set=mo_set, maxocc=maxocc, &
                         nao=nao, nmo=nmo, occupation_numbers=occ_nums)

         IF (deocc_orb_set(norbs) > nao .OR. occ_orb_set(norbs) > nao) THEN
            ! STOP: one of the molecular orbital index exceeds the number of atomic basis functions available
            CALL integer_to_string(nao, str_norbs)

            IF (deocc_orb_set(norbs) >= occ_orb_set(norbs)) THEN
               iorb = deocc_orb_set(norbs)
               str_prefix = 'de-'
            ELSE
               iorb = occ_orb_set(norbs)
               str_prefix = ''
            END IF
            CALL integer_to_string(iorb, str_iorb)

            CALL cp_abort(__LOCATION__, "Unable to "//TRIM(str_prefix)//"occupy "// &
                          TRIM(spin)//" orbital No. "//TRIM(str_iorb)// &
                          " since its index exceeds the number of atomic orbital functions available ("// &
                          TRIM(str_norbs)//"). Please consider using a larger basis set.")
         END IF

         IF (deocc_orb_set(norbs) > nmo .OR. occ_orb_set(norbs) > nmo) THEN
            ! STOP: one of the molecular orbital index exceeds the number of constructed molecular orbitals
            IF (deocc_orb_set(norbs) >= occ_orb_set(norbs)) THEN
               iorb = deocc_orb_set(norbs)
            ELSE
               iorb = occ_orb_set(norbs)
            END IF

            IF (iorb - nmo > 1) THEN
               CALL integer_to_string(iorb - nmo, str_iorb)
               str_prefix = 's'
            ELSE
               str_iorb = 'an'
               str_prefix = ''
            END IF

            CALL integer_to_string(nmo, str_norbs)

            CALL cp_abort(__LOCATION__, "The number of molecular orbitals ("//TRIM(str_norbs)// &
                          ") is not enough to perform MOM calculation. Please add "// &
                          TRIM(str_iorb)//" extra orbital"//TRIM(str_prefix)// &
                          " using the ADDED_MOS keyword in the SCF section of your input file.")
         END IF

         DO iorb = 1, norbs
            ! swap occupation numbers between two adjoint molecular orbitals
            IF (occ_nums(deocc_orb_set(iorb)) <= 0.0_dp) THEN
               CALL integer_to_string(deocc_orb_set(iorb), str_iorb)

               CALL cp_abort(__LOCATION__, "The "//TRIM(spin)//" orbital No. "// &
                             TRIM(str_iorb)//" is not occupied thus it cannot be deoccupied.")
            END IF

            IF (occ_nums(occ_orb_set(iorb)) > 0.0_dp) THEN
               CALL integer_to_string(occ_orb_set(iorb), str_iorb)

               CALL cp_abort(__LOCATION__, "The "//TRIM(spin)//" orbital No. "// &
                             TRIM(str_iorb)//" is already occupied thus it cannot be reoccupied.")
            END IF

            occ_nums(occ_orb_set(iorb)) = occ_nums(deocc_orb_set(iorb))
            occ_nums(deocc_orb_set(iorb)) = 0.0_dp
         END DO

         ! locate the lowest non-maxocc occupied orbital
         DO lfomo = 1, nmo
            IF (occ_nums(lfomo) /= maxocc) EXIT
         END DO

         ! locate the highest occupied orbital
         DO homo = nmo, 1, -1
            IF (occ_nums(homo) > 0.0_dp) EXIT
         END DO

         CALL set_mo_set(mo_set=mo_set, homo=homo, lfomo=lfomo)

      ELSE IF (deocc_orb_set(1) /= 0 .OR. occ_orb_set(1) /= 0) THEN
         CALL cp_abort(__LOCATION__, &
                       "Incorrect multiplicity of the MOM reference electronic state")
      END IF

      CALL timestop(handle)

   END SUBROUTINE mom_reoccupy_orbitals

! **************************************************************************************************
!> \brief initial guess for the maximum overlap method
!> \param nspins      number of spin components
!> \param mos         array of molecular orbitals
!> \param scf_control SCF control variables
!> \param p_rmpv      density matrix to be computed
!> \par History
!>    * 01.2016 created [Sergey Chulkov]
! **************************************************************************************************
   SUBROUTINE do_mom_guess(nspins, mos, scf_control, p_rmpv)
      INTEGER, INTENT(IN)                                :: nspins
      TYPE(mo_set_type), DIMENSION(:), INTENT(INOUT)     :: mos
      TYPE(scf_control_type), POINTER                    :: scf_control
      TYPE(dbcsr_p_type), DIMENSION(:), POINTER          :: p_rmpv

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'do_mom_guess'

      CHARACTER(LEN=10)                                  :: str_iter
      INTEGER                                            :: handle, ispin, ncol, nmo, scf_iter
      LOGICAL                                            :: is_mo
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: norm
      TYPE(cp_fm_type), POINTER                          :: mo_coeff

      CALL timeset(routineN, handle)

      ! we are about to initialise the maximum overlap method,
      ! so cite the relevant reference first
      IF (scf_control%diagonalization%mom_type == momtype_mom) THEN
         CALL cite_reference(Gilbert2008)
      ELSE IF (scf_control%diagonalization%mom_type == momtype_imom) THEN
         CALL cite_reference(Barca2018)
      ELSE IF (scf_control%diagonalization%mom_type == momtype_step) THEN
         CALL cite_reference(CarterFenk2020)
      END IF

      ! ensure we do not have duplicated orbital indices
      IF (.NOT. &
          (mom_is_unique_orbital_indices(scf_control%diagonalization%mom_deoccA) .AND. &
           mom_is_unique_orbital_indices(scf_control%diagonalization%mom_deoccB) .AND. &
           mom_is_unique_orbital_indices(scf_control%diagonalization%mom_occA) .AND. &
           mom_is_unique_orbital_indices(scf_control%diagonalization%mom_occB))) THEN
         CALL cp_abort(__LOCATION__, &
                       "Duplicate orbital indices were found in the MOM section")
      END IF

      ! ignore beta orbitals for spin-unpolarized calculations
      IF (nspins == 1 .AND. (scf_control%diagonalization%mom_deoccB(1) /= 0 &
                             .OR. scf_control%diagonalization%mom_occB(1) /= 0)) THEN

         CALL cp_warn(__LOCATION__, "Maximum overlap method will"// &
                      " ignore beta orbitals since neither UKS nor ROKS calculation is performed")
      END IF

      ! compute the change in multiplicity and number of electrons
      IF (SIZE(scf_control%diagonalization%mom_deoccA) /= &
          SIZE(scf_control%diagonalization%mom_occA) .OR. &
          (nspins > 1 .AND. &
           SIZE(scf_control%diagonalization%mom_deoccB) /= &
           SIZE(scf_control%diagonalization%mom_occB))) THEN

         CALL cp_abort(__LOCATION__, "Incorrect multiplicity of the MOM reference"// &
                       " electronic state or inconsistent number of electrons")
      END IF

      is_mo = .FALSE.
      ! by default activate MOM at the second SCF iteration as the
      ! 'old' molecular orbitals are unavailable from the very beginning
      scf_iter = 2
      ! check if the molecular orbitals are actually there
      ! by finding at least one MO coefficient > 0
      DO ispin = 1, nspins
         CALL get_mo_set(mo_set=mos(ispin), nmo=nmo, mo_coeff=mo_coeff)
         CALL cp_fm_get_info(mo_coeff, ncol_global=ncol)
         ALLOCATE (norm(ncol))
         CALL cp_fm_vectorsnorm(mo_coeff, norm)
         IF (ANY(norm(1:nmo) > 0.0_dp)) THEN
            DEALLOCATE (norm)
            is_mo = .TRUE.
            ! we already have the molecular orbitals (e.g. from a restart file);
            ! activate MOM immediately if the input keyword START_ITER is not given
            scf_iter = 1
            EXIT
         END IF
         DEALLOCATE (norm)
      END DO

      IF (is_mo .AND. scf_control%diagonalization%mom_type == momtype_step) THEN
         DO ispin = 1, nspins
            CALL step_check_guess(mos(ispin), excited=scf_control%diagonalization%mom_occA(1) > 0 .OR. &
                                  scf_control%diagonalization%mom_occB(1) > 0)
         END DO
      END IF

      ! proceed alpha orbitals
      IF (nspins >= 1) THEN
         CALL mom_reoccupy_orbitals(mos(1), &
                                    scf_control%diagonalization%mom_deoccA, &
                                    scf_control%diagonalization%mom_occA, 'alpha')
      END IF

      ! proceed beta orbitals (if any)
      IF (nspins >= 2) THEN
         CALL mom_reoccupy_orbitals(mos(2), &
                                    scf_control%diagonalization%mom_deoccB, &
                                    scf_control%diagonalization%mom_occB, 'beta')
      END IF

      ! recompute the density matrix if the molecular orbitals are here;
      ! otherwise do nothing to prevent zeroing out the density matrix
      ! obtained from atomic guess
      IF (is_mo) THEN
         DO ispin = 1, nspins
            CALL calculate_density_matrix(mos(ispin), p_rmpv(ispin)%matrix)
         END DO
      END IF

      ! adjust the start SCF iteration number if needed
      IF (scf_control%diagonalization%mom_start < scf_iter) THEN
         IF (scf_control%diagonalization%mom_start > 0) THEN
            ! inappropriate iteration number has been provided through the input file;
            ! fix it and issue a warning message
            CALL integer_to_string(scf_iter, str_iter)
            CALL cp_warn(__LOCATION__, &
                         "The maximum overlap method will be activated at the SCF iteration No. "// &
                         TRIM(str_iter)//" due to the SCF guess method used.")
         END IF
         scf_control%diagonalization%mom_start = scf_iter
      ELSE IF (scf_control%diagonalization%mom_start > scf_iter .AND. &
               (scf_control%diagonalization%mom_occA(1) > 0 .OR. scf_control%diagonalization%mom_occB(1) > 0 .OR. &
                scf_control%diagonalization%mom_type == momtype_step)) THEN
         ! the keyword START_ITER has been provided for an excited state calculation, ignore it
         CALL integer_to_string(scf_iter, str_iter)
         CALL cp_warn(__LOCATION__, &
                      "The maximum overlap method will be activated at the SCF iteration No. "// &
                      TRIM(str_iter)//" because an excited state calculation has been requested")
         scf_control%diagonalization%mom_start = scf_iter
      END IF

      ! MOM is now initialised properly
      scf_control%diagonalization%mom_didguess = .TRUE.

      CALL timestop(handle)

   END SUBROUTINE do_mom_guess

! **************************************************************************************************
!> \brief do an SCF iteration, then compute occupation numbers of the new
!>  molecular orbitals according to their overlap with the previous ones
!> \param scf_env     SCF environment information
!> \param mos         array of molecular orbitals
!> \param matrix_ks   sparse Kohn-Sham matrix
!> \param matrix_s    sparse overlap matrix
!> \param scf_control SCF control variables
!> \param scf_section SCF input section
!> \param diis_step   have we done a DIIS step
!> \par History
!>    * 07.2014 created [Matt Watkins]
!>    * 01.2016 release version [Sergey Chulkov]
!>    * 03.2018 initial maximum overlap method [Sergey Chulkov]
!>    * 12.2026 state-targeted energy projection
! **************************************************************************************************
   SUBROUTINE do_mom_diag(scf_env, mos, matrix_ks, matrix_s, scf_control, scf_section, diis_step)
      TYPE(qs_scf_env_type), POINTER                     :: scf_env
      TYPE(mo_set_type), DIMENSION(:), INTENT(INOUT)     :: mos
      TYPE(dbcsr_p_type), DIMENSION(:), POINTER          :: matrix_ks, matrix_s
      TYPE(scf_control_type), POINTER                    :: scf_control
      TYPE(section_vals_type), POINTER                   :: scf_section
      LOGICAL, INTENT(INOUT)                             :: diis_step

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'do_mom_diag'

      INTEGER                                            :: handle, homo, iproj, ispin, lfomo, nao, &
                                                            nmo, nspins
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: inds
      LOGICAL                                            :: do_step, new_reference
      REAL(KIND=dp)                                      :: maxocc
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: step_shift
      REAL(KIND=dp), DIMENSION(:), POINTER               :: occ_nums, proj, tmp_occ_nums
      TYPE(cp_blacs_env_type), POINTER                   :: blacs_env
      TYPE(cp_fm_struct_type), POINTER                   :: ao_mo_fmstruct, mo_mo_fmstruct
      TYPE(cp_fm_type), POINTER                          :: mo_coeff, mo_coeff_ref, overlap, svec

      CALL timeset(routineN, handle)

      IF (.NOT. scf_control%diagonalization%mom_didguess) THEN
         CALL cp_abort(__LOCATION__, &
                       "The current implementation of the maximum overlap method is incompatible with the initial SCF guess")
      END IF

      ! number of spins == dft_control%nspins
      nspins = SIZE(matrix_ks)

      do_step = scf_control%diagonalization%mom_type == momtype_step .AND. &
                scf_env%iter_count >= scf_control%diagonalization%mom_start
      new_reference = .NOT. ASSOCIATED(scf_env%mom_ref_mo_coeff)

      ! copy old molecular orbitals
      IF (scf_env%iter_count >= scf_control%diagonalization%mom_start) THEN
         IF (.NOT. ASSOCIATED(scf_env%mom_ref_mo_coeff)) THEN
            ALLOCATE (scf_env%mom_ref_mo_coeff(nspins))
            DO ispin = 1, nspins
               NULLIFY (ao_mo_fmstruct)
               CALL get_mo_set(mo_set=mos(ispin), mo_coeff=mo_coeff, occupation_numbers=occ_nums)
               CALL cp_fm_get_info(mo_coeff, matrix_struct=ao_mo_fmstruct)
               CALL cp_fm_create(scf_env%mom_ref_mo_coeff(ispin), ao_mo_fmstruct)

               ! Initial Maximum Overlap Method: keep initial molecular orbitals
               IF (scf_control%diagonalization%mom_type == momtype_imom) THEN
                  CALL cp_fm_to_fm(mo_coeff, scf_env%mom_ref_mo_coeff(ispin))
                  CALL cp_fm_column_scale(scf_env%mom_ref_mo_coeff(ispin), occ_nums)
               END IF
            END DO
         END IF

         ! allocate the molecular orbitals overlap matrix
         IF (.NOT. ASSOCIATED(scf_env%mom_overlap)) THEN
            ALLOCATE (scf_env%mom_overlap(nspins))
            DO ispin = 1, nspins
               NULLIFY (blacs_env, mo_mo_fmstruct)
               CALL get_mo_set(mo_set=mos(ispin), nmo=nmo, mo_coeff=mo_coeff)
               CALL cp_fm_get_info(mo_coeff, context=blacs_env)
               CALL cp_fm_struct_create(mo_mo_fmstruct, nrow_global=nmo, ncol_global=nmo, context=blacs_env)
               CALL cp_fm_create(scf_env%mom_overlap(ispin), mo_mo_fmstruct)
               CALL cp_fm_struct_release(mo_mo_fmstruct)
            END DO
         END IF

         ! allocate a matrix to store the product S * mo_coeff
         IF (.NOT. ASSOCIATED(scf_env%mom_s_mo_coeff)) THEN
            ALLOCATE (scf_env%mom_s_mo_coeff(nspins))
            DO ispin = 1, nspins
               NULLIFY (ao_mo_fmstruct)
               CALL get_mo_set(mo_set=mos(ispin), mo_coeff=mo_coeff)
               CALL cp_fm_get_info(mo_coeff, matrix_struct=ao_mo_fmstruct)
               CALL cp_fm_create(scf_env%mom_s_mo_coeff(ispin), ao_mo_fmstruct)
            END DO
         END IF

         ! Original Maximum Overlap Method: keep orbitals from the previous SCF iteration
         IF (scf_control%diagonalization%mom_type == momtype_mom) THEN
            DO ispin = 1, nspins
               CALL get_mo_set(mo_set=mos(ispin), mo_coeff=mo_coeff, occupation_numbers=occ_nums)
               CALL cp_fm_to_fm(mo_coeff, scf_env%mom_ref_mo_coeff(ispin))
               CALL cp_fm_column_scale(scf_env%mom_ref_mo_coeff(ispin), occ_nums)
            END DO
         END IF
      END IF

      IF (do_step) THEN
         IF (new_reference) THEN
            CALL step_set_reference(scf_env, mos, matrix_ks, matrix_s, scf_control, scf_section)
         END IF
         ! S*C of the occupied orbitals that are lowered in this iteration
         DO ispin = 1, nspins
            CALL get_mo_set(mo_set=mos(ispin), homo=homo, mo_coeff=mo_coeff)
            IF (homo > 0 .AND. scf_env%step_shift(ispin) > 0.0_dp) THEN
               CALL cp_dbcsr_sm_fm_multiply(matrix_s(1)%matrix, mo_coeff, scf_env%mom_s_mo_coeff(ispin), homo)
            END IF
         END DO
         ALLOCATE (step_shift, SOURCE=scf_env%step_shift(1:nspins))
      END IF

      ! solve the eigenproblem; step_shift is absent unless it has been allocated
      IF (do_step) THEN
         CALL general_eigenproblem(scf_env, mos, matrix_ks, matrix_s, scf_control, scf_section, &
                                   diis_step, step_shift, scf_env%mom_s_mo_coeff)
      ELSE
         CALL general_eigenproblem(scf_env, mos, matrix_ks, matrix_s, scf_control, scf_section, diis_step)
      END IF

      IF (do_step) THEN
         CALL step_occupy(scf_env, mos, scf_section)
      ELSE IF (scf_env%iter_count >= scf_control%diagonalization%mom_start) THEN
         DO ispin = 1, nspins

            ! TO DO: sparse-matrix variant; check if use_mo_coeff_b is set, and if yes use mo_coeff_b instead
            CALL get_mo_set(mo_set=mos(ispin), maxocc=maxocc, mo_coeff=mo_coeff, &
                            nao=nao, nmo=nmo, occupation_numbers=occ_nums)

            mo_coeff_ref => scf_env%mom_ref_mo_coeff(ispin)
            overlap => scf_env%mom_overlap(ispin)
            svec => scf_env%mom_s_mo_coeff(ispin)

            ! svec = S * C(new)
            CALL cp_dbcsr_sm_fm_multiply(matrix_s(1)%matrix, mo_coeff, svec, nmo)

            ! overlap = C(reference occupied)^T * S * C(new)
            CALL parallel_gemm('T', 'N', nmo, nmo, nao, 1.0_dp, mo_coeff_ref, svec, 0.0_dp, overlap)

            ALLOCATE (proj(nmo))
            ALLOCATE (inds(nmo))
            ALLOCATE (tmp_occ_nums(nmo))

            ! project the new molecular orbitals into the space of the reference occupied orbitals
            SELECT CASE (scf_control%diagonalization%mom_proj_formula)
            CASE (momproj_sum)
               ! proj_j = abs( \sum_i overlap(i, j) )
               CALL cp_fm_vectorssum(overlap, proj)

               DO iproj = 1, nmo
                  proj(iproj) = ABS(proj(iproj))
               END DO

            CASE (momproj_norm)
               ! proj_j = (\sum_i overlap(i, j)**2) ** 0.5
               CALL cp_fm_vectorsnorm(overlap, proj)

            CASE DEFAULT
               CPABORT("Unimplemented projection formula")
            END SELECT

            tmp_occ_nums(:) = occ_nums(:)
            ! sort occupation numbers in ascending order
            CALL sort(tmp_occ_nums, nmo, inds)
            ! sort overlap projection in ascending order
            CALL sort(proj, nmo, inds)

            ! reorder occupation numbers according to overlap projections
            DO iproj = 1, nmo
               occ_nums(inds(iproj)) = tmp_occ_nums(iproj)
            END DO

            DEALLOCATE (tmp_occ_nums)
            DEALLOCATE (inds)
            DEALLOCATE (proj)

            ! locate the lowest non-fully occupied orbital
            DO lfomo = 1, nmo
               IF (occ_nums(lfomo) /= maxocc) EXIT
            END DO

            ! locate the highest occupied orbital
            DO homo = nmo, 1, -1
               IF (occ_nums(homo) > 0.0_dp) EXIT
            END DO

            CALL set_mo_set(mo_set=mos(ispin), homo=homo, lfomo=lfomo)
         END DO
      END IF

      ! recompute density matrix
      DO ispin = 1, nspins
         CALL calculate_density_matrix(mos(ispin), scf_env%p_mix_new(ispin, 1)%matrix)
      END DO

      CALL timestop(handle)

   END SUBROUTINE do_mom_diag

! **************************************************************************************************
!> \brief Check the orbitals from which a STEP calculation starts, because their occupation numbers
!>        define the state that is followed.
!> \param mo_set  molecular orbitals of one spin before any excitation
!> \param excited whether an excitation with DEOCC_* and OCC_* has been requested
! **************************************************************************************************
   SUBROUTINE step_check_guess(mo_set, excited)
      TYPE(mo_set_type), INTENT(INOUT)                   :: mo_set
      LOGICAL, INTENT(IN)                                :: excited

      INTEGER                                            :: ncol, nelectron, nmo
      LOGICAL, ALLOCATABLE, DIMENSION(:)                 :: empty, filled
      REAL(KIND=dp)                                      :: maxocc
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: norm
      REAL(KIND=dp), DIMENSION(:), POINTER               :: eigenvalues, occ_nums
      TYPE(cp_fm_type), POINTER                          :: mo_coeff

      CALL get_mo_set(mo_set, maxocc=maxocc, nelectron=nelectron, nmo=nmo, mo_coeff=mo_coeff, &
                      eigenvalues=eigenvalues, occupation_numbers=occ_nums)

      IF (ABS(SUM(occ_nums(1:nmo)) - nelectron) > step_eps_occ .OR. &
          ANY(ABS(occ_nums(1:nmo)) > step_eps_occ .AND. ABS(occ_nums(1:nmo) - maxocc) > step_eps_occ)) THEN
         CALL cp_warn(__LOCATION__, &
                      "The occupation numbers of the initial orbitals do not fit the charge, "// &
                      "the multiplicity or the integer occupation of this calculation. "// &
                      "The lowest orbitals are occupied instead.")
         CALL set_mo_occupation(mo_set)
      ELSE
         WHERE (occ_nums(1:nmo) > step_eps_occ)
            occ_nums(1:nmo) = maxocc
         ELSE WHERE
            occ_nums(1:nmo) = 0.0_dp
         END WHERE
      END IF

      IF (excited) THEN
         ! A second excitation of an excited state can lead back to the ground state.
         CALL cp_fm_get_info(mo_coeff, ncol_global=ncol)
         ALLOCATE (norm(ncol))
         CALL cp_fm_vectorsnorm(mo_coeff, norm)
         filled = occ_nums(1:nmo) > step_eps_occ
         empty = .NOT. filled .AND. norm(1:nmo) > 0.0_dp
         IF (ANY(filled) .AND. ANY(empty)) THEN
            IF (MAXVAL(eigenvalues(1:nmo), MASK=filled) > MINVAL(eigenvalues(1:nmo), MASK=empty)) THEN
               CALL cp_abort(__LOCATION__, &
                             "DEOCC_* and OCC_* refer to a ground state, but the initial orbitals "// &
                             "already describe an excited state. Remove these keywords to continue that state.")
            END IF
         END IF
      END IF

   END SUBROUTINE step_check_guess

! **************************************************************************************************
!> \brief Define the state followed by STEP from the present occupied orbitals, and its level shift.
!>        Done once for every geometry.
!> \param scf_env     SCF environment; receives S*C of the reference state and the level shifts
!> \param mos         array of molecular orbitals; the occupied ones are moved to the front
!> \param matrix_ks   sparse Kohn-Sham matrix
!> \param matrix_s    sparse overlap matrix
!> \param scf_control SCF control variables
!> \param scf_section SCF input section
! **************************************************************************************************
   SUBROUTINE step_set_reference(scf_env, mos, matrix_ks, matrix_s, scf_control, scf_section)
      TYPE(qs_scf_env_type), POINTER                     :: scf_env
      TYPE(mo_set_type), DIMENSION(:), INTENT(INOUT)     :: mos
      TYPE(dbcsr_p_type), DIMENSION(:), POINTER          :: matrix_ks, matrix_s
      TYPE(scf_control_type), POINTER                    :: scf_control
      TYPE(section_vals_type), POINTER                   :: scf_section

      CHARACTER(LEN=*), PARAMETER :: routineN = 'step_set_reference'

      INTEGER                                            :: handle, homo, ispin, nao, nmo, nspins, &
                                                            output_unit
      TYPE(cp_fm_type), POINTER                          :: mo_coeff
      TYPE(cp_logger_type), POINTER                      :: logger

      CALL timeset(routineN, handle)

      nspins = SIZE(mos)
      DO ispin = 1, nspins
         CALL step_sort_orbitals(mos(ispin))
         CALL get_mo_set(mo_set=mos(ispin), homo=homo, mo_coeff=mo_coeff)
         IF (homo > 0) THEN
            ! the orbitals may have been obtained for another geometry
            CALL make_basis_sm(mo_coeff, homo, matrix_s(1)%matrix)
            CALL cp_dbcsr_sm_fm_multiply(matrix_s(1)%matrix, mo_coeff, scf_env%mom_ref_mo_coeff(ispin), homo)
         END IF
      END DO

      scf_env%step_warned = .FALSE.
      IF (scf_control%diagonalization%step_dynamic .AND. &
          ANY(scf_env%step_last_gap_valid(1:nspins))) THEN
         DO ispin = 1, nspins
            CALL get_mo_set(mo_set=mos(ispin), homo=homo, nao=nao, nmo=nmo)
            IF (scf_env%step_last_gap_valid(ispin) .AND. homo > 0 .AND. homo < nmo) THEN
               IF (scf_env%step_last_gap(ispin) > step_safe_gap) THEN
                  scf_env%step_shift(ispin) = 0.0_dp
               ELSE
                  scf_env%step_shift(ispin) = MAX(0.0_dp, -scf_env%step_last_gap(ispin)) + &
                                              scf_control%diagonalization%step_margin
               END IF
            ELSE IF (homo == 0 .OR. nmo == nao) THEN
               scf_env%step_shift(ispin) = 0.0_dp
            ELSE IF (scf_control%diagonalization%step_shift_explicit) THEN
               scf_env%step_shift(ispin) = scf_control%diagonalization%step_shift(ispin)
            ELSE
               CPABORT("MOM_TYPE STEP needs ADDED_MOS for every spin unless STEP_SHIFT is given")
            END IF
         END DO
      ELSE IF (scf_control%diagonalization%step_shift_explicit) THEN
         scf_env%step_shift(:) = scf_control%diagonalization%step_shift
      ELSE
         CALL step_automatic_shift(scf_env, mos, matrix_ks, matrix_s, scf_control, scf_section)
      END IF

      logger => cp_get_default_logger()
      output_unit = cp_print_key_unit_nr(logger, scf_section, "PRINT%PROGRAM_RUN_INFO", extension=".scfLog")
      IF (output_unit > 0) THEN
         WRITE (UNIT=output_unit, FMT="(T3,A,T61,2F10.6)") &
            "STEP| Level shift of the occupied orbitals [a.u.]", scf_env%step_shift(1:nspins)
      END IF
      CALL cp_print_key_finished_output(output_unit, logger, scf_section, "PRINT%PROGRAM_RUN_INFO")

      ! Later SCF runs begin with the orbitals of this one. An iteration without the shift would lose the state.
      scf_control%diagonalization%mom_start = 1

      CALL timestop(handle)

   END SUBROUTINE step_set_reference

! **************************************************************************************************
!> \brief Move the occupied orbitals to the front and mark them as uniformly occupied.
!> \param mo_set molecular orbitals of one spin
! **************************************************************************************************
   SUBROUTINE step_sort_orbitals(mo_set)
      TYPE(mo_set_type), INTENT(INOUT)                   :: mo_set

      INTEGER                                            :: i, j, ncol, nmo, nocc
      REAL(KIND=dp)                                      :: eigenvalue, maxocc
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: norm
      REAL(KIND=dp), DIMENSION(:), POINTER               :: eigenvalues, occ_nums
      TYPE(cp_fm_type)                                   :: mo_copy
      TYPE(cp_fm_type), POINTER                          :: mo_coeff

      CALL get_mo_set(mo_set, maxocc=maxocc, nmo=nmo, mo_coeff=mo_coeff, eigenvalues=eigenvalues, &
                      occupation_numbers=occ_nums)
      nocc = COUNT(occ_nums(1:nmo) > step_eps_occ)

      CALL cp_fm_get_info(mo_coeff, ncol_global=ncol)
      ALLOCATE (norm(ncol))
      CALL cp_fm_vectorsnorm(mo_coeff, norm)
      IF (ANY(occ_nums(1:nmo) > step_eps_occ .AND. norm(1:nmo) <= 0.0_dp)) THEN
         CALL cp_abort(__LOCATION__, &
                       "An occupied orbital of the requested state is missing in the initial guess. "// &
                       "Write the restart file with diagonalization and enough ADDED_MOS.")
      END IF

      IF (ANY(occ_nums(1:nocc) <= step_eps_occ)) THEN
         CALL cp_fm_create(mo_copy, mo_coeff%matrix_struct)
         CALL cp_fm_to_fm(mo_coeff, mo_copy)
         j = nocc
         DO i = 1, nocc
            IF (occ_nums(i) > step_eps_occ) CYCLE
            j = j + 1
            DO WHILE (occ_nums(j) <= step_eps_occ)
               j = j + 1
            END DO
            CALL cp_fm_to_fm(mo_copy, mo_coeff, 1, i, j)
            CALL cp_fm_to_fm(mo_copy, mo_coeff, 1, j, i)
            eigenvalue = eigenvalues(i)
            eigenvalues(i) = eigenvalues(j)
            eigenvalues(j) = eigenvalue
         END DO
         CALL cp_fm_release(mo_copy)
      END IF
      occ_nums(1:nocc) = maxocc
      occ_nums(nocc + 1:) = 0.0_dp
      CALL set_mo_set(mo_set, homo=nocc, lfomo=nocc + 1, uniform_occupation=.TRUE.)

   END SUBROUTINE step_sort_orbitals

! **************************************************************************************************
!> \brief Level shift |E(HOMO) - E(LUMO)| + margin of the reference state. The energies belong to
!>        the present Kohn-Sham matrix in the occupied and in the virtual space. Stored orbital
!>        energies are of no use: a wavefunction optimized with OT has no virtual orbitals, and the
!>        geometry or the external potential may have changed.
!> \param scf_env     SCF environment with S*C of the reference state; receives the level shifts
!> \param mos         array of molecular orbitals; receives virtual orbitals, keeps the occupied ones
!> \param matrix_ks   sparse Kohn-Sham matrix
!> \param matrix_s    sparse overlap matrix
!> \param scf_control SCF control variables
!> \param scf_section SCF input section
! **************************************************************************************************
   SUBROUTINE step_automatic_shift(scf_env, mos, matrix_ks, matrix_s, scf_control, scf_section)
      TYPE(qs_scf_env_type), POINTER                     :: scf_env
      TYPE(mo_set_type), DIMENSION(:), INTENT(INOUT)     :: mos
      TYPE(dbcsr_p_type), DIMENSION(:), POINTER          :: matrix_ks, matrix_s
      TYPE(scf_control_type), POINTER                    :: scf_control
      TYPE(section_vals_type), POINTER                   :: scf_section

      INTEGER                                            :: homo, ispin, nao, nmo, nspins
      LOGICAL                                            :: diis_step, skip_diis
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: shift, weight
      REAL(KIND=dp), DIMENSION(:), POINTER               :: eigenvalues
      TYPE(cp_fm_type), ALLOCATABLE, DIMENSION(:)        :: reference
      TYPE(cp_fm_type), POINTER                          :: mo_coeff

      nspins = SIZE(mos)
      ALLOCATE (reference(nspins), shift(nspins))
      DO ispin = 1, nspins
         CALL get_mo_set(mo_set=mos(ispin), homo=homo, nao=nao, nmo=nmo, mo_coeff=mo_coeff)
         IF (homo == nmo .AND. nmo < nao) THEN
            CPABORT("MOM_TYPE STEP needs ADDED_MOS for every spin unless STEP_SHIFT is given")
         END IF
         CALL cp_fm_create(reference(ispin), mo_coeff%matrix_struct)
         CALL cp_fm_to_fm(mo_coeff, reference(ispin))
      END DO

      ! A large shift gives a finite-penalty Rayleigh-quotient approximation (O(||F_ov||^2 / shift))
      ! that decouples the occupied and virtual spaces, so one diagonalization estimates both sets of energies.
      shift(:) = step_probe_shift
      skip_diis = scf_env%skip_diis
      scf_env%skip_diis = .TRUE.
      CALL general_eigenproblem(scf_env, mos, matrix_ks, matrix_s, scf_control, scf_section, &
                                diis_step, shift, scf_env%mom_ref_mo_coeff)
      scf_env%skip_diis = skip_diis

      DO ispin = 1, nspins
         CALL get_mo_set(mo_set=mos(ispin), homo=homo, nmo=nmo, mo_coeff=mo_coeff, eigenvalues=eigenvalues)
         ALLOCATE (weight(nmo))
         CALL step_space_weight(scf_env%mom_ref_mo_coeff(ispin), mos(ispin), scf_env%mom_overlap(ispin), weight)
         eigenvalues(1:nmo) = eigenvalues(1:nmo) + shift(ispin)*weight(1:nmo)
         IF (homo > 0 .AND. homo < nmo) THEN
            IF (scf_control%diagonalization%step_dynamic) THEN
               IF (MINVAL(eigenvalues(homo + 1:nmo)) - MAXVAL(eigenvalues(1:homo)) > step_safe_gap) THEN
                  scf_env%step_shift(ispin) = 0.0_dp
               ELSE
                  scf_env%step_shift(ispin) = MAX(0.0_dp, &
                                                  MAXVAL(eigenvalues(1:homo)) - MINVAL(eigenvalues(homo + 1:nmo))) + &
                                              scf_control%diagonalization%step_margin
               END IF
            ELSE
               scf_env%step_shift(ispin) = scf_control%diagonalization%step_margin + &
                                           ABS(MAXVAL(eigenvalues(1:homo)) - MINVAL(eigenvalues(homo + 1:nmo)))
            END IF
         ELSE IF (scf_control%diagonalization%step_dynamic) THEN
            scf_env%step_shift(ispin) = 0.0_dp
         ELSE
            scf_env%step_shift(ispin) = scf_control%diagonalization%step_margin
         END IF
         ! the density was built from the reference orbitals
         IF (homo > 0) CALL cp_fm_to_fm(reference(ispin), mo_coeff, homo)
         CALL cp_fm_release(reference(ispin))
         DEALLOCATE (weight)
      END DO

   END SUBROUTINE step_automatic_shift

! **************************************************************************************************
!> \brief Squared norm of the projection of every orbital onto an occupied space.
!> \param s_occupied S*C of the orthonormal orbitals that span the space
!> \param mo_set     molecular orbitals; as many of them are occupied as the space has dimensions
!> \param overlap    work matrix, number of MOs squared
!> \param weight     sum_i <occupied_i|orbital_j>**2 for each orbital j
! **************************************************************************************************
   SUBROUTINE step_space_weight(s_occupied, mo_set, overlap, weight)
      TYPE(cp_fm_type), INTENT(IN)                       :: s_occupied
      TYPE(mo_set_type), INTENT(IN)                      :: mo_set
      TYPE(cp_fm_type), INTENT(IN)                       :: overlap
      REAL(KIND=dp), DIMENSION(:), INTENT(OUT)           :: weight

      INTEGER                                            :: homo, nao, nmo
      TYPE(cp_fm_type), POINTER                          :: mo_coeff

      CALL get_mo_set(mo_set, homo=homo, nao=nao, nmo=nmo, mo_coeff=mo_coeff)
      weight(:) = 0.0_dp
      IF (homo == 0) RETURN
      CALL cp_fm_set_all(overlap, 0.0_dp)
      CALL parallel_gemm('T', 'N', homo, nmo, nao, 1.0_dp, s_occupied, mo_coeff, 0.0_dp, overlap)
      CALL cp_fm_vectorsnorm(overlap, weight, squared=.TRUE.)

   END SUBROUTINE step_space_weight

! **************************************************************************************************
!> \brief Occupy the lowest orbitals of the shifted eigenproblem, remove the shift from the orbital
!>        energies and report how far the occupied space is from that of the reference state.
!> \param scf_env     SCF environment
!> \param mos         array of molecular orbitals
!> \param scf_section SCF input section
! **************************************************************************************************
   SUBROUTINE step_occupy(scf_env, mos, scf_section)
      TYPE(qs_scf_env_type), POINTER                     :: scf_env
      TYPE(mo_set_type), DIMENSION(:), INTENT(INOUT)     :: mos
      TYPE(section_vals_type), POINTER                   :: scf_section

      INTEGER                                            :: homo, ispin, nmo, output_unit
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: distance, weight
      REAL(KIND=dp), DIMENSION(:), POINTER               :: eigenvalues
      TYPE(cp_logger_type), POINTER                      :: logger

      ALLOCATE (distance(SIZE(mos)))
      DO ispin = 1, SIZE(mos)
         CALL get_mo_set(mo_set=mos(ispin), homo=homo, nmo=nmo, eigenvalues=eigenvalues)
         ALLOCATE (weight(nmo))
         IF (scf_env%step_shift(ispin) > 0.0_dp) THEN
            ! E = <C|F|C> at convergence, where every matrix in the DIIS buffer is F - shift*S*C_old*C_old^T*S
            CALL step_space_weight(scf_env%mom_s_mo_coeff(ispin), mos(ispin), scf_env%mom_overlap(ispin), weight)
            eigenvalues(1:nmo) = eigenvalues(1:nmo) + scf_env%step_shift(ispin)*weight(1:nmo)
         END IF
         CALL set_mo_occupation(mo_set=mos(ispin))
         ! sum of sin**2 of the angles between both occupied spaces; about 1 for each exchanged orbital
         CALL step_space_weight(scf_env%mom_ref_mo_coeff(ispin), mos(ispin), scf_env%mom_overlap(ispin), weight)
         distance(ispin) = homo - SUM(weight(1:homo))
         DEALLOCATE (weight)
      END DO

      IF (ANY(distance > 0.5_dp) .AND. .NOT. scf_env%step_warned) THEN
         CALL cp_warn(__LOCATION__, &
                      "The occupied orbitals are far from those of the initial state, and the calculation "// &
                      "may have left this state. Consider a larger STEP_SHIFT or STEP_MARGIN.")
         scf_env%step_warned = .TRUE.
      END IF

      logger => cp_get_default_logger()
      output_unit = cp_print_key_unit_nr(logger, scf_section, "PRINT%PROGRAM_RUN_INFO", extension=".scfLog")
      IF (output_unit > 0 .AND. logger%iter_info%print_level >= medium_print_level) THEN
         WRITE (UNIT=output_unit, FMT="(T3,A,T61,2F10.6)") &
            "STEP| Distance from the initial occupied space", distance
      END IF
      CALL cp_print_key_finished_output(output_unit, logger, scf_section, "PRINT%PROGRAM_RUN_INFO")

   END SUBROUTINE step_occupy

! **************************************************************************************************
!> \brief Record the canonicalized frontier orbital gap of each spin after a STEP SCF converges,
!>        so that STEP_DYNAMIC can update the per-geometry shift without an extra probe solve.
!> \param scf_env SCF environment receiving step_last_gap and step_last_gap_valid
!> \param mos     canonicalized molecular orbitals at the end of the SCF run
! **************************************************************************************************
   SUBROUTINE step_record_gaps(scf_env, mos)
      TYPE(qs_scf_env_type), POINTER                     :: scf_env
      TYPE(mo_set_type), DIMENSION(:), INTENT(IN)        :: mos

      INTEGER                                            :: homo, ispin, nmo
      REAL(KIND=dp), DIMENSION(:), POINTER               :: eigenvalues

      scf_env%step_last_gap_valid(:) = .FALSE.
      scf_env%step_last_gap(:) = 0.0_dp
      DO ispin = 1, SIZE(mos)
         CALL get_mo_set(mo_set=mos(ispin), homo=homo, nmo=nmo, eigenvalues=eigenvalues)
         IF (homo > 0 .AND. homo < nmo) THEN
            scf_env%step_last_gap(ispin) = MINVAL(eigenvalues(homo + 1:nmo)) - MAXVAL(eigenvalues(1:homo))
            scf_env%step_last_gap_valid(ispin) = .TRUE.
         END IF
      END DO

   END SUBROUTINE step_record_gaps

END MODULE qs_mom_methods
