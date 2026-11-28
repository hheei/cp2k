!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief ISO_C_BINDING interface to the native libtric C ABI.
! **************************************************************************************************
MODULE tric_interface
   USE ISO_C_BINDING,                   ONLY: C_DOUBLE,&
                                              C_INT,&
                                              C_LOC,&
                                              C_NULL_PTR,&
                                              C_PTR
   USE kinds,                           ONLY: dp
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'tric_interface'

   INTEGER(KIND=C_INT), PARAMETER, PUBLIC :: &
      TRIC_STATUS_OK = 0_C_INT, &
      TRIC_STATUS_INVALID_INPUT = 1_C_INT, &
      TRIC_STATUS_ALLOC_FAILURE = 2_C_INT, &
      TRIC_STATUS_NUMERICAL_FAILURE = 3_C_INT, &
      TRIC_STATUS_UNREALIZABLE_TRIAL = 4_C_INT, &
      TRIC_STATUS_INVALID_STATE = 5_C_INT

   TYPE, BIND(C), PUBLIC :: tric_options_c
      INTEGER(KIND=C_INT) :: natoms = 0_C_INT
      INTEGER(KIND=C_INT) :: nstrain = 0_C_INT
      INTEGER(KIND=C_INT) :: hessian_mode = 0_C_INT
      INTEGER(KIND=C_INT) :: coordinate_mode = 0_C_INT
      INTEGER(KIND=C_INT) :: lbfgs_history = 0_C_INT
      INTEGER(KIND=C_INT) :: npair_cutoffs = 0_C_INT
      REAL(KIND=C_DOUBLE) :: trust_initial = 0.0_C_DOUBLE
      REAL(KIND=C_DOUBLE) :: trust_min = 0.0_C_DOUBLE
      REAL(KIND=C_DOUBLE) :: trust_max = 0.0_C_DOUBLE
      REAL(KIND=C_DOUBLE) :: max_displacement = 0.0_C_DOUBLE
      REAL(KIND=C_DOUBLE) :: bond_scale = 0.0_C_DOUBLE
      REAL(KIND=C_DOUBLE) :: energy_tolerance = 0.0_C_DOUBLE
      REAL(KIND=C_DOUBLE) :: cell_stiffness = 0.0_C_DOUBLE
      TYPE(C_PTR)         :: pair_elements = C_NULL_PTR
      TYPE(C_PTR)         :: pair_cutoffs = C_NULL_PTR
   END TYPE tric_options_c

   TYPE, BIND(C), PUBLIC :: tric_result_c
      INTEGER(KIND=C_INT) :: accepted = 0_C_INT
      REAL(KIND=C_DOUBLE) :: max_dr = 0.0_C_DOUBLE
      REAL(KIND=C_DOUBLE) :: rms_dr = 0.0_C_DOUBLE
   END TYPE tric_result_c

#if defined(__TRIC)
   INTERFACE
      FUNCTION tric_create_c(options, atomic_numbers, xyz, hmat, pbc, &
                             cluster_ids, fixed_cartesian, fixed_fractional, &
                             strain_basis, handle) RESULT(status) BIND(C, NAME="tric_create")
         IMPORT :: C_INT, C_PTR, tric_options_c
         TYPE(tric_options_c), INTENT(IN)         :: options
         TYPE(C_PTR), VALUE                       :: atomic_numbers
         TYPE(C_PTR), VALUE                       :: xyz
         TYPE(C_PTR), VALUE                       :: hmat
         TYPE(C_PTR), VALUE                       :: pbc
         TYPE(C_PTR), VALUE                       :: cluster_ids
         TYPE(C_PTR), VALUE                       :: fixed_cartesian
         TYPE(C_PTR), VALUE                       :: fixed_fractional
         TYPE(C_PTR), VALUE                       :: strain_basis
         TYPE(C_PTR), INTENT(OUT)                 :: handle
         INTEGER(KIND=C_INT)                      :: status
      END FUNCTION tric_create_c

      FUNCTION tric_propose_c(handle, xyz, hmat, trial_id) RESULT(status) BIND(C, NAME="tric_propose")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE                       :: handle
         TYPE(C_PTR), VALUE                       :: xyz
         TYPE(C_PTR), VALUE                       :: hmat
         INTEGER(KIND=C_INT), INTENT(OUT)         :: trial_id
         INTEGER(KIND=C_INT)                      :: status
      END FUNCTION tric_propose_c

      FUNCTION tric_observe_c(handle, trial_id, energy, xyz, hmat, gradient, &
                              strain_gradient, RESULT) RESULT(status) BIND(C, NAME="tric_observe")
         IMPORT :: C_DOUBLE, C_INT, C_PTR, tric_result_c
         TYPE(C_PTR), VALUE                       :: handle
         INTEGER(KIND=C_INT), VALUE               :: trial_id
         REAL(KIND=C_DOUBLE), VALUE               :: energy
         TYPE(C_PTR), VALUE                       :: xyz
         TYPE(C_PTR), VALUE                       :: hmat
         TYPE(C_PTR), VALUE                       :: gradient
         TYPE(C_PTR), VALUE                       :: strain_gradient
         TYPE(tric_result_c), INTENT(OUT)         :: result
         INTEGER(KIND=C_INT)                      :: status
      END FUNCTION tric_observe_c

      SUBROUTINE tric_destroy_c(handle) BIND(C, NAME="tric_destroy")
         IMPORT :: C_PTR
         TYPE(C_PTR), VALUE                       :: handle
      END SUBROUTINE tric_destroy_c
   END INTERFACE
#endif

   PUBLIC :: tric_is_available, &
             tric_status_message, &
             tric_create_f, &
             tric_propose_f, &
             tric_observe_f, &
             tric_destroy_f

CONTAINS

! **************************************************************************************************
!> \brief Returns whether CP2K was built with native TRIC support.
!> \return .TRUE. if compiled with __TRIC
! **************************************************************************************************
   PURE FUNCTION tric_is_available() RESULT(available)
      LOGICAL :: available

#if defined(__TRIC)
      available = .TRUE.
#else
      available = .FALSE.
#endif
   END FUNCTION tric_is_available

! **************************************************************************************************
!> \brief Human-readable description of a libtric ABI status code.
!> \param status ...
!> \return ...
! **************************************************************************************************
   PURE FUNCTION tric_status_message(status) RESULT(msg)
      INTEGER(KIND=C_INT), INTENT(IN)                    :: status
      CHARACTER(LEN=40)                                  :: msg

      SELECT CASE (status)
      CASE (TRIC_STATUS_OK)
         msg = "success"
      CASE (TRIC_STATUS_INVALID_INPUT)
         msg = "invalid input"
      CASE (TRIC_STATUS_ALLOC_FAILURE)
         msg = "allocation failure"
      CASE (TRIC_STATUS_NUMERICAL_FAILURE)
         msg = "numerical failure"
      CASE (TRIC_STATUS_UNREALIZABLE_TRIAL)
         msg = "unrealizable trial"
      CASE (TRIC_STATUS_INVALID_STATE)
         msg = "invalid transaction state"
      CASE DEFAULT
         msg = "unknown libtric status"
      END SELECT
   END FUNCTION tric_status_message

! **************************************************************************************************
!> \brief Fortran wrapper for tric_create.
!> \param options ...
!> \param atomic_numbers ...
!> \param xyz ...
!> \param hmat ...
!> \param pbc ...
!> \param cluster_ids ...
!> \param fixed_cartesian ...
!> \param fixed_fractional ...
!> \param strain_basis ...
!> \param pair_elements ...
!> \param pair_cutoffs ...
!> \param handle ...
!> \return status code
! **************************************************************************************************
   FUNCTION tric_create_f(options, atomic_numbers, xyz, hmat, pbc, handle, &
                          cluster_ids, fixed_cartesian, fixed_fractional, &
                          strain_basis, pair_elements, pair_cutoffs) RESULT(status)
      TYPE(tric_options_c), INTENT(IN)                   :: options
      INTEGER, DIMENSION(:), INTENT(IN)                  :: atomic_numbers
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: xyz
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: hmat
      INTEGER, DIMENSION(3), INTENT(IN)                  :: pbc
      TYPE(C_PTR), INTENT(OUT)                           :: handle
      INTEGER, DIMENSION(:), INTENT(IN), OPTIONAL        :: cluster_ids
      INTEGER, DIMENSION(:, :), INTENT(IN), OPTIONAL     :: fixed_cartesian, fixed_fractional
      REAL(KIND=dp), DIMENSION(:, :, :), INTENT(IN), &
         OPTIONAL                                        :: strain_basis
      INTEGER, DIMENSION(:, :), INTENT(IN), OPTIONAL     :: pair_elements
      REAL(KIND=dp), DIMENSION(:), INTENT(IN), OPTIONAL  :: pair_cutoffs
      INTEGER(KIND=C_INT)                                :: status

#if defined(__TRIC)
      INTEGER                                            :: natoms, npair, nstrain
      INTEGER(KIND=C_INT), ALLOCATABLE, TARGET           :: c_cluster(:), c_fix_cart(:, :), &
                                                            c_fix_frac(:, :), c_pair_elem(:, :), &
                                                            c_z(:)
      INTEGER(KIND=C_INT), DIMENSION(3), TARGET          :: c_pbc
      REAL(KIND=C_DOUBLE), ALLOCATABLE, TARGET           :: c_pair_cut(:), c_strain(:, :, :), &
                                                            c_xyz(:, :)
      REAL(KIND=C_DOUBLE), DIMENSION(3, 3), TARGET       :: c_hmat
      TYPE(C_PTR)                                        :: p_cluster, p_fix_cart, p_fix_frac, &
                                                            p_strain
      TYPE(tric_options_c)                               :: c_opts

      handle = C_NULL_PTR
      c_opts = options
      c_opts%pair_elements = C_NULL_PTR
      c_opts%pair_cutoffs = C_NULL_PTR

      natoms = INT(options%natoms)
      nstrain = INT(options%nstrain)
      npair = INT(options%npair_cutoffs)

      ALLOCATE (c_z(natoms))
      c_z(:) = INT(atomic_numbers(1:natoms), KIND=C_INT)

      ALLOCATE (c_xyz(3, natoms))
      c_xyz(:, :) = REAL(xyz(1:3, 1:natoms), KIND=C_DOUBLE)

      c_hmat(:, :) = REAL(hmat(1:3, 1:3), KIND=C_DOUBLE)
      c_pbc(:) = INT(pbc(1:3), KIND=C_INT)

      p_cluster = C_NULL_PTR
      IF (PRESENT(cluster_ids)) THEN
         IF (SIZE(cluster_ids) > 0) THEN
            ALLOCATE (c_cluster(SIZE(cluster_ids)))
            c_cluster(:) = INT(cluster_ids(:), KIND=C_INT)
            p_cluster = C_LOC(c_cluster(1))
         END IF
      END IF

      p_fix_cart = C_NULL_PTR
      IF (PRESENT(fixed_cartesian)) THEN
         IF (SIZE(fixed_cartesian) > 0) THEN
            ALLOCATE (c_fix_cart(3, natoms))
            c_fix_cart(:, :) = INT(fixed_cartesian(1:3, 1:natoms), KIND=C_INT)
            p_fix_cart = C_LOC(c_fix_cart(1, 1))
         END IF
      END IF

      p_fix_frac = C_NULL_PTR
      IF (PRESENT(fixed_fractional)) THEN
         IF (SIZE(fixed_fractional) > 0) THEN
            ALLOCATE (c_fix_frac(3, natoms))
            c_fix_frac(:, :) = INT(fixed_fractional(1:3, 1:natoms), KIND=C_INT)
            p_fix_frac = C_LOC(c_fix_frac(1, 1))
         END IF
      END IF

      p_strain = C_NULL_PTR
      IF (nstrain > 0 .AND. PRESENT(strain_basis)) THEN
         ALLOCATE (c_strain(3, 3, nstrain))
         c_strain(:, :, :) = REAL(strain_basis(1:3, 1:3, 1:nstrain), KIND=C_DOUBLE)
         p_strain = C_LOC(c_strain(1, 1, 1))
      END IF

      IF (npair > 0 .AND. PRESENT(pair_elements) .AND. PRESENT(pair_cutoffs)) THEN
         ALLOCATE (c_pair_elem(2, npair), c_pair_cut(npair))
         c_pair_elem(:, :) = INT(pair_elements(1:2, 1:npair), KIND=C_INT)
         c_pair_cut(:) = REAL(pair_cutoffs(1:npair), KIND=C_DOUBLE)
         c_opts%pair_elements = C_LOC(c_pair_elem(1, 1))
         c_opts%pair_cutoffs = C_LOC(c_pair_cut(1))
      END IF

      status = tric_create_c(c_opts, C_LOC(c_z(1)), C_LOC(c_xyz(1, 1)), &
                             C_LOC(c_hmat(1, 1)), C_LOC(c_pbc(1)), &
                             p_cluster, p_fix_cart, p_fix_frac, p_strain, handle)

      IF (ALLOCATED(c_pair_cut)) DEALLOCATE (c_pair_cut)
      IF (ALLOCATED(c_pair_elem)) DEALLOCATE (c_pair_elem)
      IF (ALLOCATED(c_strain)) DEALLOCATE (c_strain)
      IF (ALLOCATED(c_fix_frac)) DEALLOCATE (c_fix_frac)
      IF (ALLOCATED(c_fix_cart)) DEALLOCATE (c_fix_cart)
      IF (ALLOCATED(c_cluster)) DEALLOCATE (c_cluster)
      DEALLOCATE (c_xyz, c_z)
#else
      MARK_USED(options)
      MARK_USED(atomic_numbers)
      MARK_USED(xyz)
      MARK_USED(hmat)
      MARK_USED(pbc)
      MARK_USED(cluster_ids)
      MARK_USED(fixed_cartesian)
      MARK_USED(fixed_fractional)
      MARK_USED(strain_basis)
      MARK_USED(pair_elements)
      MARK_USED(pair_cutoffs)
      handle = C_NULL_PTR
      status = TRIC_STATUS_INVALID_STATE
      CPABORT("CP2K was compiled without TRIC support (-DCP2K_USE_TRIC=ON).")
#endif
   END FUNCTION tric_create_f

! **************************************************************************************************
!> \brief Fortran wrapper for tric_propose.
!> \param handle ...
!> \param xyz ...
!> \param hmat ...
!> \param trial_id ...
!> \return status code
! **************************************************************************************************
   FUNCTION tric_propose_f(handle, xyz, hmat, trial_id) RESULT(status)
      TYPE(C_PTR), INTENT(IN)                            :: handle
      REAL(KIND=dp), DIMENSION(:, :), INTENT(INOUT)      :: xyz
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(INOUT)      :: hmat
      INTEGER, INTENT(OUT)                               :: trial_id
      INTEGER(KIND=C_INT)                                :: status

#if defined(__TRIC)
      INTEGER                                            :: natoms
      INTEGER(KIND=C_INT)                                :: c_trial_id
      REAL(KIND=C_DOUBLE), ALLOCATABLE, TARGET           :: c_xyz(:, :)
      REAL(KIND=C_DOUBLE), DIMENSION(3, 3), TARGET       :: c_hmat

      natoms = SIZE(xyz, 2)
      ALLOCATE (c_xyz(3, natoms))
      c_xyz(:, :) = REAL(xyz(1:3, 1:natoms), KIND=C_DOUBLE)
      c_hmat(:, :) = REAL(hmat(1:3, 1:3), KIND=C_DOUBLE)
      c_trial_id = 0_C_INT

      status = tric_propose_c(handle, C_LOC(c_xyz(1, 1)), C_LOC(c_hmat(1, 1)), c_trial_id)

      trial_id = INT(c_trial_id)
      IF (status == TRIC_STATUS_OK) THEN
         xyz(1:3, 1:natoms) = REAL(c_xyz(1:3, 1:natoms), KIND=dp)
         hmat(1:3, 1:3) = REAL(c_hmat(1:3, 1:3), KIND=dp)
      END IF
      DEALLOCATE (c_xyz)
#else
      MARK_USED(handle)
      MARK_USED(xyz)
      MARK_USED(hmat)
      trial_id = 0
      status = TRIC_STATUS_INVALID_STATE
      CPABORT("CP2K was compiled without TRIC support (-DCP2K_USE_TRIC=ON).")
#endif
   END FUNCTION tric_propose_f

! **************************************************************************************************
!> \brief Fortran wrapper for tric_observe.
!> \param handle ...
!> \param trial_id ...
!> \param energy ...
!> \param xyz ...
!> \param hmat ...
!> \param gradient ...
!> \param strain_gradient ...
!> \param accepted ...
!> \param max_dr ...
!> \param rms_dr ...
!> \return status code
! **************************************************************************************************
   FUNCTION tric_observe_f(handle, trial_id, energy, xyz, hmat, gradient, &
                           accepted, max_dr, rms_dr, strain_gradient) RESULT(status)
      TYPE(C_PTR), INTENT(IN)                            :: handle
      INTEGER, INTENT(IN)                                :: trial_id
      REAL(KIND=dp), INTENT(IN)                          :: energy
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: xyz
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: hmat
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: gradient
      LOGICAL, INTENT(OUT)                               :: accepted
      REAL(KIND=dp), INTENT(OUT)                         :: max_dr, rms_dr
      REAL(KIND=dp), DIMENSION(:), INTENT(IN), OPTIONAL  :: strain_gradient
      INTEGER(KIND=C_INT)                                :: status

#if defined(__TRIC)
      INTEGER                                            :: natoms, nstrain
      REAL(KIND=C_DOUBLE), ALLOCATABLE, TARGET           :: c_grad(:, :), c_strain_grad(:), &
                                                            c_xyz(:, :)
      REAL(KIND=C_DOUBLE), DIMENSION(3, 3), TARGET       :: c_hmat
      TYPE(C_PTR)                                        :: p_strain_grad
      TYPE(tric_result_c)                                :: c_res

      natoms = SIZE(xyz, 2)
      ALLOCATE (c_xyz(3, natoms), c_grad(3, natoms))
      c_xyz(:, :) = REAL(xyz(1:3, 1:natoms), KIND=C_DOUBLE)
      c_grad(:, :) = REAL(gradient(1:3, 1:natoms), KIND=C_DOUBLE)
      c_hmat(:, :) = REAL(hmat(1:3, 1:3), KIND=C_DOUBLE)

      p_strain_grad = C_NULL_PTR
      IF (PRESENT(strain_gradient)) THEN
         nstrain = SIZE(strain_gradient)
         IF (nstrain > 0) THEN
            ALLOCATE (c_strain_grad(nstrain))
            c_strain_grad(:) = REAL(strain_gradient(1:nstrain), KIND=C_DOUBLE)
            p_strain_grad = C_LOC(c_strain_grad(1))
         END IF
      END IF

      status = tric_observe_c(handle, INT(trial_id, KIND=C_INT), REAL(energy, KIND=C_DOUBLE), &
                              C_LOC(c_xyz(1, 1)), C_LOC(c_hmat(1, 1)), C_LOC(c_grad(1, 1)), &
                              p_strain_grad, c_res)

      accepted = (c_res%accepted /= 0_C_INT)
      max_dr = REAL(c_res%max_dr, KIND=dp)
      rms_dr = REAL(c_res%rms_dr, KIND=dp)

      IF (ALLOCATED(c_strain_grad)) DEALLOCATE (c_strain_grad)
      DEALLOCATE (c_grad, c_xyz)
#else
      MARK_USED(handle)
      MARK_USED(trial_id)
      MARK_USED(energy)
      MARK_USED(xyz)
      MARK_USED(hmat)
      MARK_USED(gradient)
      MARK_USED(strain_gradient)
      accepted = .FALSE.
      max_dr = 0.0_dp
      rms_dr = 0.0_dp
      status = TRIC_STATUS_INVALID_STATE
      CPABORT("CP2K was compiled without TRIC support (-DCP2K_USE_TRIC=ON).")
#endif
   END FUNCTION tric_observe_f

! **************************************************************************************************
!> \brief Fortran wrapper for tric_destroy.
!> \param handle ...
! **************************************************************************************************
   SUBROUTINE tric_destroy_f(handle)
      TYPE(C_PTR), INTENT(INOUT)                         :: handle

#if defined(__TRIC)
      CALL tric_destroy_c(handle)
      handle = C_NULL_PTR
#else
      handle = C_NULL_PTR
#endif
   END SUBROUTINE tric_destroy_f

END MODULE tric_interface
