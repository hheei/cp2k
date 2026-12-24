!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief The implicit (generalized) Poisson solver
!> \par History
!>   06.2014 created [Hossein Bani-Hashemian]
!>   11.2015 - dealt with missing grid points of periodic grids while performing dct;
!>           - revised solver for Neumann and mixed boundary setups.
!> \author Hossein Bani-Hashemian
! **************************************************************************************************
MODULE ps_implicit_methods
   USE bibliography,                    ONLY: BaniHashemian2016,&
                                              cite_reference
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_get_default_io_unit,&
                                              cp_logger_get_default_unit_nr,&
                                              cp_logger_type
   USE dct,                             ONLY: &
        dct_type, dct_type_init, neumannX, neumannXY, neumannXYZ, neumannXZ, neumannY, neumannYZ, &
        neumannZ, pw_expand, pw_shrink
   USE dielectric_methods,              ONLY: derive_fft,&
                                              dielectric_create
   USE dielectric_types,                ONLY: dielectric_type
   USE dirichlet_bc_methods,            ONLY: dirichlet_bc_check_cylinder,&
                                              dirichlet_bc_compute_tile_pw,&
                                              dirichlet_boundary_region_setup
   USE dirichlet_bc_types,              ONLY: CYLINDRICAL,&
                                              dbc_tile_release
   USE kahan_sum,                       ONLY: accurate_dot_product,&
                                              accurate_sum
   USE kinds,                           ONLY: dp,&
                                              int_8
   USE mathconstants,                   ONLY: fourpi,&
                                              pi
   USE mathlib,                         ONLY: diamat_all
   USE message_passing,                 ONLY: mp_cart_type
   USE ps_implicit_types,               ONLY: IMPLICIT_ACCEL_ANDERSON,&
                                              MIXED_BC,&
                                              MIXED_PERIODIC_BC,&
                                              NEUMANN_BC,&
                                              PERIODIC_BC,&
                                              gspace_sparse_type,&
                                              ps_implicit_type,&
                                              rspace_sparse_type
   USE pw_dct_z,                        ONLY: pw_dct_z_inv_laplace
   USE pw_grid_types,                   ONLY: HALFSPACE,&
                                              pw_grid_type
   USE pw_methods,                      ONLY: pw_axpy,&
                                              pw_copy,&
                                              pw_integral_ab,&
                                              pw_integrate_function,&
                                              pw_scale,&
                                              pw_transfer,&
                                              pw_zero
   USE pw_poisson_types,                ONLY: greens_fn_type,&
                                              pw_poisson_parameter_type,&
                                              pw_poisson_type
   USE pw_pool_types,                   ONLY: pw_pool_create,&
                                              pw_pool_release,&
                                              pw_pool_type
   USE pw_types,                        ONLY: pw_c1d_gs_type,&
                                              pw_r3d_rs_type
   USE rs_methods,                      ONLY: setup_grid_axes
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE
   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'ps_implicit_methods'

   PUBLIC ps_implicit_create, &
      ps_implicit_get_cstr_charge, &
      ps_implicit_solve_in_gspace, &
      implicit_poisson_solver_vacuum, &
      implicit_poisson_solver_periodic, &
      implicit_poisson_solver_neumann, &
      implicit_poisson_solver_mixed_periodic, &
      implicit_poisson_solver_mixed

   INTERFACE ps_implicit_compute_ehartree
      MODULE PROCEDURE compute_ehartree_periodic_bc, &
         compute_ehartree_mixed_bc
   END INTERFACE ps_implicit_compute_ehartree

   REAL(dp), PRIVATE, PARAMETER         :: large_error = 1.0E4_dp

   TYPE, PRIVATE :: anderson_state_type
      LOGICAL                                      :: has_cstr = .FALSE.
      INTEGER                                      :: m = 0
      INTEGER                                      :: n_cols = 0
      INTEGER                                      :: n_cstr = 0
      INTEGER                                      :: n_hist = 0
      INTEGER                                      :: n_tot = 0
      INTEGER                                      :: n_skip = 0
      INTEGER                                      :: last_slot = 0
      REAL(dp)                                     :: wc2 = 1.0_dp
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)       :: v_hist
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)       :: res_hist
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)       :: lambda_hist
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)       :: rc_hist
      REAL(dp), ALLOCATABLE, DIMENSION(:)          :: p_hist
      REAL(dp), ALLOCATABLE, DIMENSION(:)          :: res_mean
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)       :: g_pde
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)       :: g_cstr
   END TYPE anderson_state_type

CONTAINS

! **************************************************************************************************
!> \brief  Creates implicit Poisson solver environment
!> \param pw_pool pool of pw grid
!> \param poisson_params poisson_env parameters
!> \param dct_pw_grid discrete cosine transform (extended) grid
!> \param green green function for FFT based inverse Laplacian
!> \param ps_implicit_env implicit env to be created
!> \par History
!>       06.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE ps_implicit_create(pw_pool, poisson_params, dct_pw_grid, green, ps_implicit_env)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(pw_poisson_parameter_type), INTENT(INOUT)     :: poisson_params
      TYPE(pw_grid_type), INTENT(IN), POINTER            :: dct_pw_grid
      TYPE(greens_fn_type), INTENT(IN), POINTER          :: green
      TYPE(ps_implicit_type), INTENT(INOUT), POINTER     :: ps_implicit_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_create'

      INTEGER                                            :: boundary_condition, handle, j, &
                                                            n_contacts, neumann_directions
      TYPE(pw_pool_type), POINTER                        :: pw_pool_xpndd

      CALL timeset(routineN, handle)

      CALL cite_reference(BaniHashemian2016)

      IF (.NOT. ASSOCIATED(ps_implicit_env)) THEN
         ALLOCATE (ps_implicit_env)

         ps_implicit_env%do_dbc_cube = poisson_params%dbc_params%do_dbc_cube
         boundary_condition = poisson_params%ps_implicit_params%boundary_condition
         neumann_directions = poisson_params%ps_implicit_params%neumann_directions

! create dielectric and v_eps, neither is needed in vacuum
         NULLIFY (ps_implicit_env%dielectric, ps_implicit_env%v_eps)
         IF (poisson_params%has_dielectric) THEN
            SELECT CASE (boundary_condition)
            CASE (PERIODIC_BC, MIXED_PERIODIC_BC)
               CALL dielectric_create(ps_implicit_env%dielectric, pw_pool, poisson_params%dielectric_params)
            CASE (NEUMANN_BC, MIXED_BC)
               CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)
               CALL dielectric_create(ps_implicit_env%dielectric, pw_pool_xpndd, poisson_params%dielectric_params)
               CALL pw_pool_release(pw_pool_xpndd)
            END SELECT
            ALLOCATE (ps_implicit_env%v_eps)
            CALL pw_pool%create_pw(ps_implicit_env%v_eps)
            CALL pw_zero(ps_implicit_env%v_eps)
         END IF

! initial guess
         NULLIFY (ps_implicit_env%initial_guess)

! constraint charge
         NULLIFY (ps_implicit_env%cstr_charge)
         SELECT CASE (boundary_condition)
         CASE (MIXED_PERIODIC_BC)
            IF (.NOT. ps_implicit_solve_in_gspace(poisson_params)) THEN
               ALLOCATE (ps_implicit_env%cstr_charge)
               CALL pw_pool%create_pw(ps_implicit_env%cstr_charge)
               CALL pw_zero(ps_implicit_env%cstr_charge)
            END IF
         CASE (MIXED_BC)
            CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)
            ALLOCATE (ps_implicit_env%cstr_charge)
            CALL pw_pool_xpndd%create_pw(ps_implicit_env%cstr_charge)
            CALL pw_zero(ps_implicit_env%cstr_charge)
            CALL pw_pool_release(pw_pool_xpndd)
         END SELECT

! initialize energies
         ps_implicit_env%ehartree = 0.0_dp
         ps_implicit_env%electric_enthalpy = 0.0_dp
! times called
         ps_implicit_env%times_called = 0

! dct env
         IF (boundary_condition == MIXED_BC .OR. boundary_condition == NEUMANN_BC) THEN
            CALL dct_type_init(pw_pool%pw_grid, neumann_directions, ps_implicit_env%dct_env)
         END IF

! prepare dirichlet bc (stream tile_pw grids on demand unless cube output needs them retained)
         CALL dirichlet_boundary_region_setup(pw_pool, poisson_params, ps_implicit_env%contacts, &
                                              allocate_tiles=poisson_params%dbc_params%do_dbc_cube)
         CALL ps_implicit_prepare_blocks(pw_pool, dct_pw_grid, green, poisson_params, ps_implicit_env)
         ! release tiles if they are not supposed to be written into cube files
         IF ((boundary_condition == MIXED_PERIODIC_BC .OR. boundary_condition == MIXED_BC) .AND. &
             (.NOT. poisson_params%dbc_params%do_dbc_cube)) THEN
            n_contacts = SIZE(ps_implicit_env%contacts)
            DO j = 1, n_contacts
               CALL dbc_tile_release(ps_implicit_env%contacts(j)%dirichlet_bc, pw_pool)
            END DO
         END IF

      END IF

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_create

! **************************************************************************************************
!> \brief  whether implicit_poisson_solver_vacuum solves the Poisson equation in G space
!> \param poisson_params poisson parameters
!> \return ...
! **************************************************************************************************
   PURE FUNCTION ps_implicit_solve_in_gspace(poisson_params) RESULT(in_gspace)

      TYPE(pw_poisson_parameter_type), INTENT(IN)        :: poisson_params
      LOGICAL                                            :: in_gspace

      ASSOCIATE (params => poisson_params%ps_implicit_params)
         in_gspace = .NOT. poisson_params%has_dielectric .AND. .NOT. params%use_dct_z .AND. &
                     (params%boundary_condition == PERIODIC_BC .OR. params%boundary_condition == MIXED_PERIODIC_BC)
      END ASSOCIATE

   END FUNCTION ps_implicit_solve_in_gspace

! **************************************************************************************************
!> \brief  implicit Poisson solver for periodic boundary conditions
!> \param poisson_env poisson environment
!> \param density electron density
!> \param v_new electrostatic potential
!> \param ehartree Hartree energy
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE implicit_poisson_solver_periodic(poisson_env, density, v_new, ehartree)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: density
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_new
      REAL(dp), INTENT(OUT), OPTIONAL                    :: ehartree

      CHARACTER(LEN=*), PARAMETER :: routineN = 'implicit_poisson_solver_periodic'

      INTEGER                                            :: handle, iter, max_iter, outp_unit, &
                                                            times_called
      LOGICAL                                            :: aa_mixed, need_refresh, &
                                                            reached_max_iter, reached_tol, &
                                                            use_anderson, use_zero_initial_guess
      REAL(dp)                                           :: nabs_error, omega, pres_error, &
                                                            prev_pres_error, tol
      TYPE(anderson_state_type)                          :: aa_state
      TYPE(dielectric_type), POINTER                     :: dielectric
      TYPE(greens_fn_type), POINTER                      :: green
      TYPE(ps_implicit_type), POINTER                    :: ps_implicit_env
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      TYPE(pw_r3d_rs_type)                               :: g, PxQAinvxres, QAinvxres, res_new, &
                                                            res_old, v_old

      CALL timeset(routineN, handle)

      pw_pool => poisson_env%pw_pools(poisson_env%pw_level)%pool
      dielectric => poisson_env%implicit_env%dielectric
      green => poisson_env%green_fft
      ps_implicit_env => poisson_env%implicit_env

      IF (.NOT. poisson_env%parameters%has_dielectric) THEN
! the operator P vanishes: \Delta(v) = 4 \pi \rho
         CALL apply_inv_laplace_operator_fft(pw_pool, green, density, v_new)
         CALL pw_scale(v_new, fourpi)
         IF (PRESENT(ehartree)) THEN
            CALL ps_implicit_compute_ehartree(density, v_new, ehartree)
            ps_implicit_env%ehartree = ehartree
         END IF
         CALL timestop(handle)
         RETURN
      END IF

      tol = poisson_env%parameters%ps_implicit_params%tol
      omega = poisson_env%parameters%ps_implicit_params%omega
      max_iter = poisson_env%parameters%ps_implicit_params%max_iter
      use_zero_initial_guess = poisson_env%parameters%ps_implicit_params%zero_initial_guess
      use_anderson = (poisson_env%parameters%ps_implicit_params%acceleration == IMPLICIT_ACCEL_ANDERSON)
      times_called = ps_implicit_env%times_called

! check if this is the first scf iteration
      IF (times_called == 0) CALL ps_implicit_initial_guess_create(ps_implicit_env, pw_pool)

      CALL pw_pool%create_pw(g)
      CALL pw_pool%create_pw(v_old)
      CALL pw_pool%create_pw(res_old)
      CALL pw_pool%create_pw(res_new)
      CALL pw_pool%create_pw(QAinvxres)
      CALL pw_pool%create_pw(PxQAinvxres)

      IF (use_anderson) THEN
         CALL anderson_init(aa_state, poisson_env%parameters%ps_implicit_params%anderson_history, &
                            SIZE(v_new%array), 0, .FALSE., 0.0_dp)
      END IF
      prev_pres_error = 0.0_dp

      IF (use_zero_initial_guess) THEN
         CALL pw_zero(v_old)
      ELSE
         CALL pw_copy(ps_implicit_env%initial_guess, v_old)
      END IF

      g%array = fourpi*density%array/dielectric%eps%array

! res_old = g - \Delta(v_old) - P(v_old)
      CALL apply_poisson_operator_fft(pw_pool, green, dielectric, v_old, res_old)
      CALL pw_scale(res_old, -1.0_dp)
      CALL pw_axpy(g, res_old)

! evaluate \Delta^-1(res_old)
      CALL apply_inv_laplace_operator_fft(pw_pool, green, res_old, QAinvxres)

      iter = 1
      DO

! v_new = v_old + \omega * QAinvxres_old
         CALL pw_scale(QAinvxres, omega)
         CALL pw_axpy(v_new, QAinvxres, v_old)

! res_new = res_old - \omega * ( \Delta(QAinvxres_old) + P(QAinvxres_old) )
!         = (1 - \omega) * res_old - \omega * PxQAinvxres
         CALL apply_P_operator(pw_pool, dielectric, QAinvxres, PxQAinvxres)
         need_refresh = use_anderson .AND. (MOD(iter, 20) == 0)
         IF (.NOT. need_refresh) THEN
            CALL pw_axpy(PxQAinvxres, res_new, alpha=-1.0_dp, beta=0.0_dp)
            CALL pw_axpy(res_old, res_new, 1.0_dp - omega)
            aa_mixed = .FALSE.
            IF (use_anderson) THEN
               CALL anderson_push_and_mix(aa_state, pw_pool%pw_grid%para%group, &
                                          pw_pool%pw_grid%ngpts, v_new%array, res_new%array, &
                                          do_mix=.TRUE., mixed=aa_mixed)
            END IF

! compute the error
            CALL ps_implicit_compute_error_fft(pw_pool, green, res_new, v_old, v_new, QAinvxres, &
                                               pres_error, nabs_error)
            IF (aa_mixed .AND. (pres_error > large_error .OR. &
                                (prev_pres_error > 0.0_dp .AND. pres_error > 10.0_dp*prev_pres_error))) THEN
               CALL anderson_restore_last(aa_state, v_new%array, res_new%array)
               CALL anderson_reset(aa_state)
               CALL ps_implicit_compute_error_fft(pw_pool, green, res_new, v_old, v_new, QAinvxres, &
                                                  pres_error, nabs_error)
            END IF
            IF (use_anderson) need_refresh = (pres_error <= tol)
         END IF

         IF (need_refresh) THEN
            CALL apply_P_operator(pw_pool, dielectric, v_new, PxQAinvxres)
            CALL apply_laplace_operator_fft(pw_pool, green, v_new, res_new)
            CALL pw_axpy(PxQAinvxres, res_new)
            CALL pw_scale(res_new, -1.0_dp)
            CALL pw_axpy(g, res_new)
            CALL ps_implicit_compute_error_fft(pw_pool, green, res_new, v_old, v_new, QAinvxres, &
                                               pres_error, nabs_error)
            IF (MOD(iter, 20) == 0) THEN
               CALL anderson_push_and_mix(aa_state, pw_pool%pw_grid%para%group, &
                                          pw_pool%pw_grid%ngpts, v_new%array, res_new%array, &
                                          do_mix=.FALSE., mixed=aa_mixed)
            END IF
         END IF
         prev_pres_error = pres_error
! output
         CALL ps_implicit_output(iter, pres_error, nabs_error, outp_unit)
         IF (PRESENT(ehartree)) THEN
            CALL ps_implicit_compute_ehartree(density, v_new, ehartree)
            CALL ps_implicit_report_ehartree(ps_implicit_env, outp_unit, ehartree)
            ps_implicit_env%ehartree = ehartree
         ELSE
            IF (outp_unit > 0) WRITE (outp_unit, '(A1,/)')
         END IF

         iter = iter + 1
         reached_max_iter = iter > max_iter
         reached_tol = pres_error <= tol
         IF (pres_error > large_error) THEN
            CPABORT("Poisson solver did not converge.")
         END IF
         ps_implicit_env%times_called = ps_implicit_env%times_called + 1
         IF (reached_max_iter .OR. reached_tol) EXIT

! v_old = v_new, res_old = res_new
         CALL pw_copy(v_new, v_old)
         CALL pw_copy(res_new, res_old)

      END DO
      CALL ps_implicit_print_convergence_msg(iter, max_iter, outp_unit)

      IF ((times_called /= 0) .AND. (.NOT. use_zero_initial_guess)) THEN
         CALL pw_copy(v_new, ps_implicit_env%initial_guess)
      END IF

      IF (PRESENT(ehartree)) ehartree = ps_implicit_env%ehartree
! compute the extra contribution to the Hamiltonian due to the presence of dielectric
      BLOCK
         TYPE(pw_r3d_rs_type) :: v_eps
         v_eps%pw_grid => ps_implicit_env%v_eps%pw_grid
         v_eps%array => ps_implicit_env%v_eps%array
         CALL ps_implicit_compute_veps(pw_pool, dielectric, v_new, v_eps)
      END BLOCK

      IF (use_anderson) CALL anderson_release(aa_state)

      CALL pw_pool%give_back_pw(g)
      CALL pw_pool%give_back_pw(v_old)
      CALL pw_pool%give_back_pw(res_old)
      CALL pw_pool%give_back_pw(res_new)
      CALL pw_pool%give_back_pw(QAinvxres)
      CALL pw_pool%give_back_pw(PxQAinvxres)

      CALL timestop(handle)

   END SUBROUTINE implicit_poisson_solver_periodic

! **************************************************************************************************
!> \brief  implicit Poisson solver: zero-average solution of the Poisson equation
!>         subject to homogeneous Neumann boundary conditions
!> \param poisson_env poisson environment
!> \param density electron density
!> \param v_new electrostatic potential
!> \param ehartree Hartree energy
!> \par History
!>       02.2015 created [Hossein Bani-Hashemian]
!>       11.2015 revised [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE implicit_poisson_solver_neumann(poisson_env, density, v_new, ehartree)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: density
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_new
      REAL(dp), INTENT(OUT), OPTIONAL                    :: ehartree

      CHARACTER(LEN=*), PARAMETER :: routineN = 'implicit_poisson_solver_neumann'

      INTEGER                                            :: handle, iter, max_iter, &
                                                            neumann_directions, outp_unit, &
                                                            times_called
      LOGICAL                                            :: aa_mixed, need_refresh, &
                                                            reached_max_iter, reached_tol, &
                                                            use_anderson, use_zero_initial_guess
      REAL(dp)                                           :: nabs_error, omega, pres_error, &
                                                            prev_pres_error, tol, vol_scfac
      TYPE(anderson_state_type)                          :: aa_state
      TYPE(dct_type), POINTER                            :: dct_env
      TYPE(dielectric_type), POINTER                     :: dielectric
      TYPE(greens_fn_type), POINTER                      :: green
      TYPE(ps_implicit_type), POINTER                    :: ps_implicit_env
      TYPE(pw_pool_type), POINTER                        :: pw_pool, pw_pool_xpndd
      TYPE(pw_r3d_rs_type)                               :: density_xpndd, g, PxQAinvxres, &
                                                            QAinvxres, res_new, res_old, &
                                                            v_eps_xpndd, v_new_xpndd, v_old

      CALL timeset(routineN, handle)

      pw_pool => poisson_env%pw_pools(poisson_env%pw_level)%pool
      dielectric => poisson_env%implicit_env%dielectric
      green => poisson_env%green_fft
      ps_implicit_env => poisson_env%implicit_env
      dct_env => ps_implicit_env%dct_env

      tol = poisson_env%parameters%ps_implicit_params%tol
      omega = poisson_env%parameters%ps_implicit_params%omega
      max_iter = poisson_env%parameters%ps_implicit_params%max_iter
      use_zero_initial_guess = poisson_env%parameters%ps_implicit_params%zero_initial_guess
      use_anderson = (poisson_env%parameters%ps_implicit_params%acceleration == IMPLICIT_ACCEL_ANDERSON)
      neumann_directions = poisson_env%parameters%ps_implicit_params%neumann_directions
      times_called = ps_implicit_env%times_called

      SELECT CASE (neumann_directions)
      CASE (neumannXYZ)
         vol_scfac = 8.0_dp
      CASE (neumannXY, neumannXZ, neumannYZ)
         vol_scfac = 4.0_dp
      CASE (neumannX, neumannY, neumannZ)
         vol_scfac = 2.0_dp
      END SELECT

      CALL pw_pool_create(pw_pool_xpndd, pw_grid=poisson_env%dct_pw_grid)

      IF (.NOT. poisson_env%parameters%has_dielectric) THEN
! the operator P vanishes: \Delta(v) = 4 \pi \rho
         CALL pw_pool_xpndd%create_pw(density_xpndd)
         CALL pw_pool_xpndd%create_pw(v_new_xpndd)
         CALL pw_expand(neumann_directions, &
                        dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                        dct_env%flipg_stat, dct_env%bounds_shftd, density, density_xpndd)
         CALL apply_inv_laplace_operator_dct(pw_pool_xpndd, green, density_xpndd, v_new_xpndd)
         CALL pw_scale(v_new_xpndd, fourpi)
         IF (PRESENT(ehartree)) THEN
            CALL ps_implicit_compute_ehartree(density_xpndd, v_new_xpndd, ehartree)
            ehartree = ehartree/vol_scfac
            ps_implicit_env%ehartree = ehartree
         END IF
         CALL pw_shrink(neumann_directions, dct_env%dests_shrink, dct_env%srcs_shrink, &
                        dct_env%bounds_local_shftd, v_new_xpndd, v_new)
         CALL pw_pool_xpndd%give_back_pw(density_xpndd)
         CALL pw_pool_xpndd%give_back_pw(v_new_xpndd)
         CALL pw_pool_release(pw_pool_xpndd)
         CALL timestop(handle)
         RETURN
      END IF

! check if this is the first scf iteration
      IF (times_called == 0) CALL ps_implicit_initial_guess_create(ps_implicit_env, pw_pool_xpndd)

      CALL pw_pool_xpndd%create_pw(g)
      CALL pw_pool_xpndd%create_pw(v_old)
      CALL pw_pool_xpndd%create_pw(res_old)
      CALL pw_pool_xpndd%create_pw(res_new)
      CALL pw_pool_xpndd%create_pw(QAinvxres)
      CALL pw_pool_xpndd%create_pw(PxQAinvxres)
      CALL pw_pool_xpndd%create_pw(density_xpndd)
      CALL pw_pool_xpndd%create_pw(v_new_xpndd)
      CALL pw_pool_xpndd%create_pw(v_eps_xpndd)

      IF (use_anderson) THEN
         CALL anderson_init(aa_state, poisson_env%parameters%ps_implicit_params%anderson_history, &
                            SIZE(v_new_xpndd%array), 0, .FALSE., 0.0_dp)
      END IF
      prev_pres_error = 0.0_dp

      IF (use_zero_initial_guess) THEN
         CALL pw_zero(v_old)
      ELSE
         CALL pw_copy(ps_implicit_env%initial_guess, v_old)
      END IF

      CALL pw_expand(neumann_directions, &
                     dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                     dct_env%flipg_stat, dct_env%bounds_shftd, density, density_xpndd)
      CALL pw_expand(neumann_directions, &
                     dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                     dct_env%flipg_stat, dct_env%bounds_shftd, v_new, v_new_xpndd)

      g%array = fourpi*density_xpndd%array/dielectric%eps%array

! res_old = g - \Delta(v_old) - P(v_old)
      CALL apply_poisson_operator_dct(pw_pool_xpndd, green, dielectric, v_old, res_old)
      CALL pw_scale(res_old, -1.0_dp)
      CALL pw_axpy(g, res_old)

! evaluate \Delta^-1(res_old)
      CALL apply_inv_laplace_operator_dct(pw_pool_xpndd, green, res_old, QAinvxres)

      iter = 1
      DO

! v_new = v_old + \omega * QAinvxres_old
         CALL pw_scale(QAinvxres, omega)
         CALL pw_axpy(v_new_xpndd, QAinvxres, v_old)

! res_new = res_old - \omega * ( \Delta(QAinvxres_old) + P(QAinvxres_old) )
!         = (1 - \omega) * res_old - \omega * PxQAinvxres
         CALL apply_P_operator(pw_pool_xpndd, dielectric, QAinvxres, PxQAinvxres)
         need_refresh = use_anderson .AND. (MOD(iter, 20) == 0)
         IF (.NOT. need_refresh) THEN
            CALL pw_axpy(PxQAinvxres, res_new, alpha=-1.0_dp, beta=0.0_dp)
            CALL pw_axpy(res_old, res_new, 1.0_dp - omega)
            aa_mixed = .FALSE.
            IF (use_anderson) THEN
               CALL anderson_push_and_mix(aa_state, poisson_env%dct_pw_grid%para%group, &
                                          poisson_env%dct_pw_grid%ngpts, v_new_xpndd%array, &
                                          res_new%array, do_mix=.TRUE., mixed=aa_mixed)
            END IF

! compute the error
            CALL ps_implicit_compute_error_dct(pw_pool_xpndd, green, res_new, v_old, v_new_xpndd, QAinvxres, &
                                               pres_error, nabs_error)
            IF (aa_mixed .AND. (pres_error > large_error .OR. &
                                (prev_pres_error > 0.0_dp .AND. pres_error > 10.0_dp*prev_pres_error))) THEN
               CALL anderson_restore_last(aa_state, v_new_xpndd%array, res_new%array)
               CALL anderson_reset(aa_state)
               CALL ps_implicit_compute_error_dct(pw_pool_xpndd, green, res_new, v_old, v_new_xpndd, QAinvxres, &
                                                  pres_error, nabs_error)
            END IF
            IF (use_anderson) need_refresh = (pres_error <= tol)
         END IF

         IF (need_refresh) THEN
            CALL apply_P_operator(pw_pool_xpndd, dielectric, v_new_xpndd, PxQAinvxres)
            CALL apply_laplace_operator_dct(pw_pool_xpndd, green, v_new_xpndd, res_new)
            CALL pw_axpy(PxQAinvxres, res_new)
            CALL pw_scale(res_new, -1.0_dp)
            CALL pw_axpy(g, res_new)
            CALL ps_implicit_compute_error_dct(pw_pool_xpndd, green, res_new, v_old, v_new_xpndd, QAinvxres, &
                                               pres_error, nabs_error)
            IF (MOD(iter, 20) == 0) THEN
               CALL anderson_push_and_mix(aa_state, poisson_env%dct_pw_grid%para%group, &
                                          poisson_env%dct_pw_grid%ngpts, v_new_xpndd%array, &
                                          res_new%array, do_mix=.FALSE., mixed=aa_mixed)
            END IF
         END IF
         prev_pres_error = pres_error
! output
         CALL ps_implicit_output(iter, pres_error, nabs_error, outp_unit)
         IF (PRESENT(ehartree)) THEN
            CALL ps_implicit_compute_ehartree(density_xpndd, v_new_xpndd, ehartree)
            CALL ps_implicit_report_ehartree(ps_implicit_env, outp_unit, ehartree/vol_scfac)
            ps_implicit_env%ehartree = ehartree/vol_scfac
         ELSE
            IF (outp_unit > 0) WRITE (outp_unit, '(A1,/)')
         END IF

         iter = iter + 1
         reached_max_iter = iter > max_iter
         reached_tol = pres_error <= tol
         IF (pres_error > large_error) THEN
            CPABORT("Poisson solver did not converge.")
         END IF
         ps_implicit_env%times_called = ps_implicit_env%times_called + 1
         IF (reached_max_iter .OR. reached_tol) EXIT

! v_old = v_new, res_old = res_new
         CALL pw_copy(v_new_xpndd, v_old)
         CALL pw_copy(res_new, res_old)

      END DO
      CALL ps_implicit_print_convergence_msg(iter, max_iter, outp_unit)

      CALL pw_shrink(neumann_directions, dct_env%dests_shrink, dct_env%srcs_shrink, &
                     dct_env%bounds_local_shftd, v_new_xpndd, v_new)

      IF ((times_called /= 0) .AND. (.NOT. use_zero_initial_guess)) THEN
         CALL pw_copy(v_new_xpndd, ps_implicit_env%initial_guess)
      END IF

      IF (PRESENT(ehartree)) ehartree = ps_implicit_env%ehartree
! compute the extra contribution to the Hamiltonian due to the presence of dielectric
! veps has to be computed for the expanded data and then shrunk otherwise we loose accuracy
      CALL ps_implicit_compute_veps(pw_pool_xpndd, dielectric, v_new_xpndd, v_eps_xpndd)
      BLOCK
         TYPE(pw_r3d_rs_type) :: v_eps
         v_eps%pw_grid => ps_implicit_env%v_eps%pw_grid
         v_eps%array => ps_implicit_env%v_eps%array
         CALL pw_shrink(neumann_directions, dct_env%dests_shrink, dct_env%srcs_shrink, &
                        dct_env%bounds_local_shftd, v_eps_xpndd, v_eps)
      END BLOCK

      IF (use_anderson) CALL anderson_release(aa_state)

      CALL pw_pool_xpndd%give_back_pw(g)
      CALL pw_pool_xpndd%give_back_pw(v_old)
      CALL pw_pool_xpndd%give_back_pw(res_old)
      CALL pw_pool_xpndd%give_back_pw(res_new)
      CALL pw_pool_xpndd%give_back_pw(QAinvxres)
      CALL pw_pool_xpndd%give_back_pw(PxQAinvxres)
      CALL pw_pool_xpndd%give_back_pw(density_xpndd)
      CALL pw_pool_xpndd%give_back_pw(v_new_xpndd)
      CALL pw_pool_xpndd%give_back_pw(v_eps_xpndd)
      CALL pw_pool_release(pw_pool_xpndd)

      CALL timestop(handle)

   END SUBROUTINE implicit_poisson_solver_neumann

! **************************************************************************************************
!> \brief  implicit Poisson solver for mixed-periodic boundary conditions (periodic + Dirichlet)
!> \param poisson_env poisson environment
!> \param density electron density
!> \param v_new electrostatic potential
!> \param electric_enthalpy electric enthalpy
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE implicit_poisson_solver_mixed_periodic(poisson_env, density, v_new, electric_enthalpy)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: density
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_new
      REAL(dp), INTENT(OUT), OPTIONAL                    :: electric_enthalpy

      CHARACTER(LEN=*), PARAMETER :: routineN = 'implicit_poisson_solver_mixed_periodic'

      INTEGER :: data_size, handle, iter, j, lb1, lb2, lb3, max_iter, n_contacts, n_tiles_tot, &
         ngpts_local, outp_unit, times_called, ub1, ub2, ub3
      INTEGER(KIND=int_8)                                :: ngpts
      INTEGER, DIMENSION(2, 3)                           :: bounds_local
      INTEGER, DIMENSION(3)                              :: npts_local
      LOGICAL                                            :: aa_mixed, have_Bxv, need_refresh, &
                                                            reached_max_iter, reached_tol, &
                                                            use_anderson, use_zero_initial_guess
      REAL(dp) :: cstr_err, cstr_tol, dp_avg, ehartree, eta, g_avg, gminusAxvbar_avg, nabs_error, &
         omega, p_k, pres_error, prev_pres_error, tol, wc2
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxv_bar, Bxv_new, lambda0, lambda_new, &
                                                            lambda_newNeta, lambda_old, QSxlambda, &
                                                            rc_new, v_D, w
      REAL(dp), ALLOCATABLE, DIMENSION(:, :, :)          :: Btxlambda_new3D, Btxlambda_old3D
      TYPE(anderson_state_type)                          :: aa_state
      TYPE(dielectric_type), POINTER                     :: dielectric
      TYPE(greens_fn_type), POINTER                      :: green
      TYPE(ps_implicit_type), POINTER                    :: ps_implicit_env
      TYPE(pw_c1d_gs_type)                               :: density_gs, v_gs
      TYPE(pw_grid_type), POINTER                        :: pw_grid
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      TYPE(pw_r3d_rs_type)                               :: g, PxQAinvxres, QAinvxres, res_new, &
                                                            res_old, v_old

      CALL timeset(routineN, handle)

      pw_pool => poisson_env%pw_pools(poisson_env%pw_level)%pool
      pw_grid => pw_pool%pw_grid
      dielectric => poisson_env%implicit_env%dielectric
      green => poisson_env%green_fft
      ps_implicit_env => poisson_env%implicit_env

      IF (.NOT. poisson_env%parameters%has_dielectric) THEN
         IF (ps_implicit_solve_in_gspace(poisson_env%parameters)) THEN
            CALL pw_pool%create_pw(density_gs)
            CALL pw_pool%create_pw(v_gs)
            CALL pw_transfer(density, density_gs)
            CALL implicit_poisson_solver_vacuum(poisson_env, density_gs, v_gs, electric_enthalpy)
            CALL pw_transfer(v_gs, v_new)
            CALL pw_pool%give_back_pw(density_gs)
            CALL pw_pool%give_back_pw(v_gs)
         ELSE
            CALL apply_inv_laplace_operator_fft(pw_pool, green, density, v_new)
            CALL solve_vacuum_constraints(poisson_env, pw_pool, density, v_new, .FALSE., electric_enthalpy)
         END IF
         CALL timestop(handle)
         RETURN
      END IF

      ngpts_local = pw_grid%ngpts_local
      ngpts = pw_grid%ngpts
      npts_local = pw_grid%npts_local
      bounds_local = pw_grid%bounds_local
      tol = poisson_env%parameters%ps_implicit_params%tol
      omega = poisson_env%parameters%ps_implicit_params%omega
      max_iter = poisson_env%parameters%ps_implicit_params%max_iter
      use_zero_initial_guess = poisson_env%parameters%ps_implicit_params%zero_initial_guess
      use_anderson = (poisson_env%parameters%ps_implicit_params%acceleration == IMPLICIT_ACCEL_ANDERSON)
      times_called = ps_implicit_env%times_called

      n_contacts = SIZE(ps_implicit_env%contacts)
      n_tiles_tot = 0
      DO j = 1, n_contacts
         n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
      END DO

      IF (pw_grid%para%blocked) THEN
         data_size = PRODUCT(npts_local)
      ELSE IF (pw_grid%para%ray_distribution) THEN
         data_size = ngpts_local
      ELSE ! parallel run with np = 1
         data_size = PRODUCT(npts_local)
      END IF

! check if this is the first scf iteration
      IF (times_called == 0) CALL ps_implicit_initial_guess_create(ps_implicit_env, pw_pool)

      CALL get_voltage(poisson_env%parameters%dbc_params%time, ps_implicit_env%v_D, ps_implicit_env%osc_frac, &
                       ps_implicit_env%frequency, ps_implicit_env%phase, v_D)

      lb1 = bounds_local(1, 1); ub1 = bounds_local(2, 1)
      lb2 = bounds_local(1, 2); ub2 = bounds_local(2, 2)
      lb3 = bounds_local(1, 3); ub3 = bounds_local(2, 3)

      ALLOCATE (lambda0(n_tiles_tot), lambda_old(n_tiles_tot), lambda_new(n_tiles_tot))
      ALLOCATE (Btxlambda_old3D(lb1:ub1, lb2:ub2, lb3:ub3), Btxlambda_new3D(lb1:ub1, lb2:ub2, lb3:ub3))
      ALLOCATE (QSxlambda(n_tiles_tot))
      ALLOCATE (w(n_tiles_tot + 1))
      ALLOCATE (lambda_newNeta(n_tiles_tot + 1))
      ALLOCATE (Bxv_bar(n_tiles_tot))
      ALLOCATE (Bxv_new(n_tiles_tot))
      cstr_tol = tol*MAX(1.0_dp, MAXVAL(ABS(v_D)))
      cstr_err = HUGE(1.0_dp)
      have_Bxv = .FALSE.
      IF (use_anderson) THEN
         ALLOCATE (rc_new(n_tiles_tot))
         wc2 = (1.0_dp/pw_grid%dvol)**(4.0_dp/3.0_dp)
         CALL anderson_init(aa_state, poisson_env%parameters%ps_implicit_params%anderson_history, &
                            data_size, n_tiles_tot, .TRUE., wc2)
      END IF
      prev_pres_error = 0.0_dp

      CALL pw_pool%create_pw(g)
      CALL pw_pool%create_pw(v_old)
      CALL pw_pool%create_pw(res_old)
      CALL pw_pool%create_pw(res_new)
      CALL pw_pool%create_pw(QAinvxres)
      CALL pw_pool%create_pw(PxQAinvxres)

      IF (use_zero_initial_guess) THEN
         CALL pw_zero(v_old)
         lambda0 = 0.0_dp
      ELSE
         CALL pw_copy(ps_implicit_env%initial_guess, v_old)
         lambda0(:) = ps_implicit_env%initial_lambda
      END IF

      g%array = fourpi*density%array/dielectric%eps%array
      g_avg = accurate_sum(g%array)/ngpts
      CALL pw_grid%para%group%sum(g_avg)

      lambda_old(:) = lambda0

! res_old = g - \Delta(v_old) - P(v_old) - B^t * \lambda_old
! initialize scalar state p_k = mean(P(v_old)) from the same apply_P_operator call
      CALL apply_P_operator(pw_pool, dielectric, v_old, PxQAinvxres)
      p_k = accurate_sum(PxQAinvxres%array)/ngpts
      CALL pw_grid%para%group%sum(p_k)
      CALL apply_laplace_operator_fft(pw_pool, green, v_old, res_old)
      CALL pw_axpy(PxQAinvxres, res_old)
      CALL pw_scale(res_old, -1.0_dp)
      CALL pw_axpy(g, res_old)
      IF (data_size /= 0) THEN
         CALL csr_matvec_Bt(ps_implicit_env%Bt_rs, lambda_old, Btxlambda_old3D, 0.0_dp)
      END IF
      res_old%array = res_old%array - Btxlambda_old3D

! evaluate \Delta^-1(res_old)
      CALL apply_inv_laplace_operator_fft(pw_pool, green, res_old, QAinvxres)

      iter = 1
      DO

! v_new (v_bar) = v_old + \omega * QAinvxres_old
         CALL pw_scale(QAinvxres, omega)
         CALL pw_axpy(v_new, QAinvxres, v_old)

! QAinvxres is already scaled by omega: compute P(\omega * \Delta^-1(res_old)) once
! and update scalar p_k = mean(P(v_bar)) = mean(P(v_k)) + mean(P(QAinvxres))
! (P * 1 = 0, so the gauge shift eta / ngpts leaves p_k unchanged)
         CALL apply_P_operator(pw_pool, dielectric, QAinvxres, PxQAinvxres)
         dp_avg = accurate_sum(PxQAinvxres%array)/ngpts
         CALL pw_grid%para%group%sum(dp_avg)
         p_k = p_k + dp_avg
         gminusAxvbar_avg = g_avg - p_k

! evaluate Q_S * \lambda + v_D - B * \bar{v}
         CALL DGEMV('N', n_tiles_tot, n_tiles_tot, 1.0_dp, ps_implicit_env%QS, n_tiles_tot, &
                    lambda_old, 1, 0.0_dp, QSxlambda, 1)
         IF (data_size /= 0) THEN
            CALL csr_matvec_B(ps_implicit_env%Bt_rs, v_new%array, Bxv_bar, 1.0_dp)
         ELSE
            Bxv_bar = 0.0_dp
         END IF
         CALL pw_grid%para%group%sum(Bxv_bar)
! solve R [\lambda; \eta] = [Q_S * \lambda + v_D - B * \bar{v}; 1^t * (g - \Delta(\bar{v}) - P(\bar{v}))]
         w = 0.0_dp
         w(:) = [QSxlambda + v_D - Bxv_bar, gminusAxvbar_avg]
         CALL DGEMV('N', n_tiles_tot + 1, n_tiles_tot + 1, 1.0_dp, ps_implicit_env%Rinv, n_tiles_tot + 1, &
                    w, 1, 0.0_dp, lambda_newNeta, 1)
         lambda_new(:) = lambda_newNeta(1:n_tiles_tot)
         eta = lambda_newNeta(n_tiles_tot + 1)

! v_new = v_bar + 1 * \eta
         v_new%array = v_new%array + eta/ngpts

! evaluate B^t * \lambda_new
         IF (data_size /= 0) THEN
            CALL csr_matvec_Bt(ps_implicit_env%Bt_rs, lambda_new, Btxlambda_new3D, 0.0_dp)
         END IF

! periodically and before declaring convergence, recompute true PDE residual and p_k directly
         have_Bxv = .FALSE.
         cstr_err = HUGE(1.0_dp)
         need_refresh = (MOD(iter, 20) == 0)
         IF (.NOT. need_refresh) THEN
! res_new = res_old - \omega * ( \Delta(QAinvxres_old) + P(QAinvxres_old) ) - B^t * ( \lambda_new - \lambda_old )
!         = (1 - \omega) * res_old - \omega * P(QAinvxres_old) - B^t * ( \lambda_new - \lambda_old )
            CALL pw_axpy(PxQAinvxres, res_new, alpha=-1.0_dp, beta=0.0_dp)
            CALL pw_axpy(res_old, res_new, 1.0_dp - omega)
            res_new%array = res_new%array + Btxlambda_old3D - Btxlambda_new3D

            aa_mixed = .FALSE.
            IF (use_anderson) THEN
               IF (data_size /= 0) THEN
                  CALL csr_matvec_B(ps_implicit_env%Bt_rs, v_new%array, Bxv_new, 1.0_dp)
               ELSE
                  Bxv_new = 0.0_dp
               END IF
               CALL pw_grid%para%group%sum(Bxv_new)
               have_Bxv = .TRUE.
               rc_new(:) = Bxv_new - v_D
               CALL anderson_push_and_mix(aa_state, pw_grid%para%group, ngpts, v_new%array, &
                                          res_new%array, lambda_arr=lambda_new, rc_arr=rc_new, &
                                          p_val=p_k, do_mix=.TRUE., mixed=aa_mixed)
               IF (aa_mixed) THEN
                  have_Bxv = .FALSE.
                  IF (data_size /= 0) THEN
                     CALL csr_matvec_Bt(ps_implicit_env%Bt_rs, lambda_new, Btxlambda_new3D, 0.0_dp)
                  END IF
               END IF
            END IF

! compute the error
            CALL ps_implicit_compute_error_fft(pw_pool, green, res_new, v_old, v_new, QAinvxres, &
                                               pres_error, nabs_error)
            IF (aa_mixed .AND. (pres_error > large_error .OR. &
                                (prev_pres_error > 0.0_dp .AND. pres_error > 10.0_dp*prev_pres_error))) THEN
               CALL anderson_restore_last(aa_state, v_new%array, res_new%array, &
                                          lambda_arr=lambda_new, rc_arr=rc_new, p_val=p_k)
               CALL anderson_reset(aa_state)
               have_Bxv = .FALSE.
               IF (data_size /= 0) THEN
                  CALL csr_matvec_Bt(ps_implicit_env%Bt_rs, lambda_new, Btxlambda_new3D, 0.0_dp)
               END IF
               CALL ps_implicit_compute_error_fft(pw_pool, green, res_new, v_old, v_new, QAinvxres, &
                                                  pres_error, nabs_error)
            END IF
            need_refresh = (pres_error <= tol)
         END IF

         IF (need_refresh) THEN
            CALL apply_P_operator(pw_pool, dielectric, v_new, PxQAinvxres)
            p_k = accurate_sum(PxQAinvxres%array)/ngpts
            CALL pw_grid%para%group%sum(p_k)
            CALL apply_laplace_operator_fft(pw_pool, green, v_new, res_new)
            CALL pw_axpy(PxQAinvxres, res_new)
            CALL pw_scale(res_new, -1.0_dp)
            CALL pw_axpy(g, res_new)
            res_new%array = res_new%array - Btxlambda_new3D
            CALL ps_implicit_compute_error_fft(pw_pool, green, res_new, v_old, v_new, QAinvxres, &
                                               pres_error, nabs_error)
            IF (use_anderson) THEN
               IF (data_size /= 0) THEN
                  CALL csr_matvec_B(ps_implicit_env%Bt_rs, v_new%array, Bxv_new, 1.0_dp)
               ELSE
                  Bxv_new = 0.0_dp
               END IF
               CALL pw_grid%para%group%sum(Bxv_new)
               have_Bxv = .TRUE.
               rc_new(:) = Bxv_new - v_D
               cstr_err = MAXVAL(ABS(rc_new))
               IF (MOD(iter, 20) == 0) THEN
                  CALL anderson_push_and_mix(aa_state, pw_grid%para%group, ngpts, v_new%array, &
                                             res_new%array, lambda_arr=lambda_new, rc_arr=rc_new, &
                                             p_val=p_k, do_mix=.FALSE., mixed=aa_mixed)
               END IF
            END IF
         END IF
         prev_pres_error = pres_error

! output
         CALL ps_implicit_output(iter, pres_error, nabs_error, outp_unit)
         IF (PRESENT(electric_enthalpy)) THEN
            CALL ps_implicit_compute_ehartree(dielectric, density, Btxlambda_new3D, v_new, ehartree, electric_enthalpy)
            CALL ps_implicit_report_ehartree(ps_implicit_env, outp_unit, ehartree)
            ps_implicit_env%ehartree = ehartree
            ps_implicit_env%electric_enthalpy = electric_enthalpy
         ELSE
            IF (outp_unit > 0) WRITE (outp_unit, '(A1,/)')
         END IF

! verbose output
         IF (poisson_env%parameters%dbc_params%verbose_output) THEN
            IF (.NOT. have_Bxv) THEN
               IF (data_size /= 0) THEN
                  CALL csr_matvec_B(ps_implicit_env%Bt_rs, v_new%array, Bxv_new, 1.0_dp)
               ELSE
                  Bxv_new = 0.0_dp
               END IF
               CALL pw_grid%para%group%sum(Bxv_new)
            END IF
            CALL ps_implicit_print_tiles(ps_implicit_env, Bxv_new, lambda_new, outp_unit)
         END IF

! check the convergence
         iter = iter + 1
         reached_max_iter = iter > max_iter
         IF (use_anderson) THEN
            reached_tol = (pres_error <= tol) .AND. (cstr_err <= cstr_tol)
         ELSE
            reached_tol = (pres_error <= tol)
         END IF
         ps_implicit_env%times_called = ps_implicit_env%times_called + 1
         IF (pres_error > large_error) THEN
            CPABORT("Poisson solver did not converge.")
         END IF
         IF (reached_max_iter .OR. reached_tol) EXIT

! update
         CALL pw_copy(v_new, v_old)
         lambda_old(:) = lambda_new
         CALL pw_copy(res_new, res_old)
         Btxlambda_old3D(:, :, :) = Btxlambda_new3D

      END DO
      CALL ps_implicit_print_convergence_msg(iter, max_iter, outp_unit)

      IF ((times_called /= 0) .AND. (.NOT. use_zero_initial_guess)) THEN
         CALL pw_copy(v_new, ps_implicit_env%initial_guess)
         ps_implicit_env%initial_lambda(:) = lambda_new
      END IF

      ps_implicit_env%cstr_charge%array = Btxlambda_new3D
      IF (PRESENT(electric_enthalpy)) electric_enthalpy = ps_implicit_env%electric_enthalpy
! compute the extra contribution to the Hamiltonian due to the presence of dielectric
      BLOCK
         TYPE(pw_r3d_rs_type) :: tmp
         tmp%pw_grid => ps_implicit_env%v_eps%pw_grid
         tmp%array => ps_implicit_env%v_eps%array
         CALL ps_implicit_compute_veps(pw_pool, dielectric, v_new, tmp)
      END BLOCK

      IF (use_anderson) THEN
         CALL anderson_release(aa_state)
         DEALLOCATE (rc_new)
      END IF

      CALL pw_pool%give_back_pw(g)
      CALL pw_pool%give_back_pw(v_old)
      CALL pw_pool%give_back_pw(res_old)
      CALL pw_pool%give_back_pw(res_new)
      CALL pw_pool%give_back_pw(QAinvxres)
      CALL pw_pool%give_back_pw(PxQAinvxres)

      CALL timestop(handle)

   END SUBROUTINE implicit_poisson_solver_mixed_periodic

! **************************************************************************************************
!> \brief  implicit Poisson solver for mixed boundary conditions (Neumann + Dirichlet)
!> \param poisson_env poisson environment
!> \param density electron density
!> \param v_new electrostatic potential
!> \param electric_enthalpy electric enthalpy
!> \par History
!>       10.2014 created [Hossein Bani-Hashemian]
!>       11.2015 revised [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE implicit_poisson_solver_mixed(poisson_env, density, v_new, electric_enthalpy)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: density
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_new
      REAL(dp), INTENT(OUT), OPTIONAL                    :: electric_enthalpy

      CHARACTER(LEN=*), PARAMETER :: routineN = 'implicit_poisson_solver_mixed'

      INTEGER :: data_size, handle, iter, j, lb1, lb2, lb3, max_iter, n_contacts, n_tiles_tot, &
         neumann_directions, ngpts_local, outp_unit, times_called, ub1, ub2, ub3
      INTEGER(KIND=int_8)                                :: ngpts
      INTEGER, DIMENSION(2, 3)                           :: bounds_local
      INTEGER, DIMENSION(3)                              :: npts_local
      LOGICAL                                            :: aa_mixed, have_Bxv, need_refresh, &
                                                            reached_max_iter, reached_tol, &
                                                            use_anderson, use_zero_initial_guess
      REAL(dp) :: cstr_err, cstr_tol, dp_avg, ehartree, eta, g_avg, gminusAxvbar_avg, nabs_error, &
         omega, p_k, pres_error, prev_pres_error, tol, vol_scfac, wc2
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxv_bar, Bxv_new, lambda0, lambda_new, &
                                                            lambda_newNeta, lambda_old, QSxlambda, &
                                                            rc_new, v_D, w
      REAL(dp), ALLOCATABLE, DIMENSION(:, :, :)          :: Btxlambda_new3D, Btxlambda_old3D
      TYPE(anderson_state_type)                          :: aa_state
      TYPE(dct_type), POINTER                            :: dct_env
      TYPE(dielectric_type), POINTER                     :: dielectric
      TYPE(greens_fn_type), POINTER                      :: green
      TYPE(ps_implicit_type), POINTER                    :: ps_implicit_env
      TYPE(pw_grid_type), POINTER                        :: dct_pw_grid, pw_grid
      TYPE(pw_pool_type), POINTER                        :: pw_pool, pw_pool_xpndd
      TYPE(pw_r3d_rs_type)                               :: density_xpndd, g, PxQAinvxres, &
                                                            QAinvxres, res_new, res_old, &
                                                            v_eps_xpndd, v_new_xpndd, v_old

      CALL timeset(routineN, handle)

      pw_pool => poisson_env%pw_pools(poisson_env%pw_level)%pool
      pw_grid => pw_pool%pw_grid
      dielectric => poisson_env%implicit_env%dielectric
      green => poisson_env%green_fft
      ps_implicit_env => poisson_env%implicit_env
      dct_env => ps_implicit_env%dct_env

      dct_pw_grid => poisson_env%dct_pw_grid
      neumann_directions = poisson_env%parameters%ps_implicit_params%neumann_directions

      CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)
      CALL pw_pool_xpndd%create_pw(density_xpndd)
      CALL pw_pool_xpndd%create_pw(v_new_xpndd)
      CALL pw_expand(neumann_directions, &
                     dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                     dct_env%flipg_stat, dct_env%bounds_shftd, density, density_xpndd)

      IF (.NOT. poisson_env%parameters%has_dielectric) THEN
         CALL apply_inv_laplace_operator_dct(pw_pool_xpndd, green, density_xpndd, v_new_xpndd)
         CALL solve_vacuum_constraints(poisson_env, pw_pool_xpndd, density_xpndd, v_new_xpndd, &
                                       .TRUE., electric_enthalpy)
         CALL pw_shrink(neumann_directions, dct_env%dests_shrink, dct_env%srcs_shrink, &
                        dct_env%bounds_local_shftd, v_new_xpndd, v_new)
         CALL pw_pool_xpndd%give_back_pw(density_xpndd)
         CALL pw_pool_xpndd%give_back_pw(v_new_xpndd)
         CALL pw_pool_release(pw_pool_xpndd)
         CALL timestop(handle)
         RETURN
      END IF

      ngpts_local = dct_pw_grid%ngpts_local
      ngpts = dct_pw_grid%ngpts
      npts_local = dct_pw_grid%npts_local
      bounds_local = dct_pw_grid%bounds_local
      tol = poisson_env%parameters%ps_implicit_params%tol
      omega = poisson_env%parameters%ps_implicit_params%omega
      max_iter = poisson_env%parameters%ps_implicit_params%max_iter
      use_zero_initial_guess = poisson_env%parameters%ps_implicit_params%zero_initial_guess
      use_anderson = (poisson_env%parameters%ps_implicit_params%acceleration == IMPLICIT_ACCEL_ANDERSON)
      times_called = ps_implicit_env%times_called

      SELECT CASE (neumann_directions)
      CASE (neumannXYZ)
         vol_scfac = 8.0_dp
      CASE (neumannXY, neumannXZ, neumannYZ)
         vol_scfac = 4.0_dp
      CASE (neumannX, neumannY, neumannZ)
         vol_scfac = 2.0_dp
      END SELECT

      n_contacts = SIZE(ps_implicit_env%contacts)
      n_tiles_tot = 0
      DO j = 1, n_contacts
         n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
      END DO

      IF (dct_pw_grid%para%blocked) THEN
         data_size = PRODUCT(npts_local)
      ELSE IF (dct_pw_grid%para%ray_distribution) THEN
         data_size = ngpts_local
      ELSE ! parallel run with np = 1
         data_size = PRODUCT(npts_local)
      END IF

! check if this is the first scf iteration
      IF (times_called == 0) CALL ps_implicit_initial_guess_create(ps_implicit_env, pw_pool_xpndd)

      CALL get_voltage(poisson_env%parameters%dbc_params%time, ps_implicit_env%v_D, ps_implicit_env%osc_frac, &
                       ps_implicit_env%frequency, ps_implicit_env%phase, v_D)

      lb1 = bounds_local(1, 1); ub1 = bounds_local(2, 1)
      lb2 = bounds_local(1, 2); ub2 = bounds_local(2, 2)
      lb3 = bounds_local(1, 3); ub3 = bounds_local(2, 3)

      ALLOCATE (lambda0(n_tiles_tot), lambda_old(n_tiles_tot), lambda_new(n_tiles_tot))
      ALLOCATE (Btxlambda_old3D(lb1:ub1, lb2:ub2, lb3:ub3), Btxlambda_new3D(lb1:ub1, lb2:ub2, lb3:ub3))
      ALLOCATE (QSxlambda(n_tiles_tot))
      ALLOCATE (w(n_tiles_tot + 1))
      ALLOCATE (lambda_newNeta(n_tiles_tot + 1))
      ALLOCATE (Bxv_bar(n_tiles_tot))
      ALLOCATE (Bxv_new(n_tiles_tot))
      cstr_tol = tol*MAX(1.0_dp, MAXVAL(ABS(v_D)))
      cstr_err = HUGE(1.0_dp)
      have_Bxv = .FALSE.
      IF (use_anderson) THEN
         ALLOCATE (rc_new(n_tiles_tot))
         wc2 = (1.0_dp/dct_pw_grid%dvol)**(4.0_dp/3.0_dp)
         CALL anderson_init(aa_state, poisson_env%parameters%ps_implicit_params%anderson_history, &
                            data_size, n_tiles_tot, .TRUE., wc2)
      END IF
      prev_pres_error = 0.0_dp

      CALL pw_pool_xpndd%create_pw(g)
      CALL pw_pool_xpndd%create_pw(v_old)
      CALL pw_pool_xpndd%create_pw(res_old)
      CALL pw_pool_xpndd%create_pw(res_new)
      CALL pw_pool_xpndd%create_pw(QAinvxres)
      CALL pw_pool_xpndd%create_pw(PxQAinvxres)
      CALL pw_pool_xpndd%create_pw(v_eps_xpndd)

      IF (use_zero_initial_guess) THEN
         CALL pw_zero(v_old)
         lambda0 = 0.0_dp
      ELSE
         CALL pw_copy(ps_implicit_env%initial_guess, v_old)
         lambda0(:) = ps_implicit_env%initial_lambda
      END IF

      CALL pw_expand(neumann_directions, &
                     dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                     dct_env%flipg_stat, dct_env%bounds_shftd, v_new, v_new_xpndd)

      g%array = fourpi*density_xpndd%array/dielectric%eps%array
      g_avg = accurate_sum(g%array)/ngpts
      CALL dct_pw_grid%para%group%sum(g_avg)

      lambda_old(:) = lambda0

! res_old = g - \Delta(v_old) - P(v_old) - B^t * \lambda_old
! initialize scalar state p_k = mean(P(v_old)) from the same apply_P_operator call
      CALL apply_P_operator(pw_pool_xpndd, dielectric, v_old, PxQAinvxres)
      p_k = accurate_sum(PxQAinvxres%array)/ngpts
      CALL dct_pw_grid%para%group%sum(p_k)
      CALL apply_laplace_operator_dct(pw_pool_xpndd, green, v_old, res_old)
      CALL pw_axpy(PxQAinvxres, res_old)
      CALL pw_scale(res_old, -1.0_dp)
      CALL pw_axpy(g, res_old)
      IF (data_size /= 0) THEN
         CALL csr_matvec_Bt(ps_implicit_env%Bt_rs, lambda_old, Btxlambda_old3D, 0.0_dp)
      END IF
      res_old%array = res_old%array - Btxlambda_old3D

! evaluate \Delta^-1(res_old)
      CALL apply_inv_laplace_operator_dct(pw_pool_xpndd, green, res_old, QAinvxres)

      iter = 1
      DO

! v_new (v_bar) = v_old + \omega * QAinvxres_old
         CALL pw_scale(QAinvxres, omega)
         CALL pw_axpy(v_new_xpndd, QAinvxres, v_old)

! QAinvxres is already scaled by omega: compute P(\omega * \Delta^-1(res_old)) once
! and update scalar p_k = mean(P(v_bar)) = mean(P(v_k)) + mean(P(QAinvxres))
! (P * 1 = 0, so the gauge shift eta / ngpts leaves p_k unchanged)
         CALL apply_P_operator(pw_pool_xpndd, dielectric, QAinvxres, PxQAinvxres)
         dp_avg = accurate_sum(PxQAinvxres%array)/ngpts
         CALL dct_pw_grid%para%group%sum(dp_avg)
         p_k = p_k + dp_avg
         gminusAxvbar_avg = g_avg - p_k

! evaluate Q_S * \lambda + v_D - B * \bar{v}
         CALL DGEMV('N', n_tiles_tot, n_tiles_tot, 1.0_dp, ps_implicit_env%QS, n_tiles_tot, &
                    lambda_old, 1, 0.0_dp, QSxlambda, 1)
         IF (data_size /= 0) THEN
            CALL csr_matvec_B(ps_implicit_env%Bt_rs, v_new_xpndd%array, Bxv_bar, 1.0_dp)
         ELSE
            Bxv_bar = 0.0_dp
         END IF
         CALL dct_pw_grid%para%group%sum(Bxv_bar)
! solve R [\lambda; \eta] = [Q_S * \lambda + v_D - B * \bar{v}; 1^t * (g - \Delta(\bar{v}) - P(\bar{v}))]
         w = 0.0_dp
         w(:) = [QSxlambda + v_D - Bxv_bar, gminusAxvbar_avg]
         CALL DGEMV('N', n_tiles_tot + 1, n_tiles_tot + 1, 1.0_dp, ps_implicit_env%Rinv, n_tiles_tot + 1, &
                    w, 1, 0.0_dp, lambda_newNeta, 1)
         lambda_new(:) = lambda_newNeta(1:n_tiles_tot)
         eta = lambda_newNeta(n_tiles_tot + 1)

! v_new = v_bar + 1 * \eta
         v_new_xpndd%array = v_new_xpndd%array + eta/ngpts

! evaluate B^t * \lambda_new
         IF (data_size /= 0) THEN
            CALL csr_matvec_Bt(ps_implicit_env%Bt_rs, lambda_new, Btxlambda_new3D, 0.0_dp)
         END IF

! periodically and before declaring convergence, recompute true PDE residual and p_k directly
         have_Bxv = .FALSE.
         cstr_err = HUGE(1.0_dp)
         need_refresh = (MOD(iter, 20) == 0)
         IF (.NOT. need_refresh) THEN
! res_new = res_old - \omega * ( \Delta(QAinvxres_old) + P(QAinvxres_old) ) - B^t * ( \lambda_new - \lambda_old )
!         = (1 - \omega) * res_old - \omega * P(QAinvxres_old) - B^t * ( \lambda_new - \lambda_old )
            CALL pw_axpy(PxQAinvxres, res_new, alpha=-1.0_dp, beta=0.0_dp)
            CALL pw_axpy(res_old, res_new, 1.0_dp - omega)
            res_new%array = res_new%array - Btxlambda_new3D + Btxlambda_old3D

            aa_mixed = .FALSE.
            IF (use_anderson) THEN
               IF (data_size /= 0) THEN
                  CALL csr_matvec_B(ps_implicit_env%Bt_rs, v_new_xpndd%array, Bxv_new, 1.0_dp)
               ELSE
                  Bxv_new = 0.0_dp
               END IF
               CALL dct_pw_grid%para%group%sum(Bxv_new)
               have_Bxv = .TRUE.
               rc_new(:) = Bxv_new - v_D
               CALL anderson_push_and_mix(aa_state, dct_pw_grid%para%group, ngpts, &
                                          v_new_xpndd%array, res_new%array, &
                                          lambda_arr=lambda_new, rc_arr=rc_new, &
                                          p_val=p_k, do_mix=.TRUE., mixed=aa_mixed)
               IF (aa_mixed) THEN
                  have_Bxv = .FALSE.
                  IF (data_size /= 0) THEN
                     CALL csr_matvec_Bt(ps_implicit_env%Bt_rs, lambda_new, Btxlambda_new3D, 0.0_dp)
                  END IF
               END IF
            END IF

! compute the error
            CALL ps_implicit_compute_error_dct(pw_pool_xpndd, green, res_new, v_old, v_new_xpndd, QAinvxres, &
                                               pres_error, nabs_error)
            IF (aa_mixed .AND. (pres_error > large_error .OR. &
                                (prev_pres_error > 0.0_dp .AND. pres_error > 10.0_dp*prev_pres_error))) THEN
               CALL anderson_restore_last(aa_state, v_new_xpndd%array, res_new%array, &
                                          lambda_arr=lambda_new, rc_arr=rc_new, p_val=p_k)
               CALL anderson_reset(aa_state)
               have_Bxv = .FALSE.
               IF (data_size /= 0) THEN
                  CALL csr_matvec_Bt(ps_implicit_env%Bt_rs, lambda_new, Btxlambda_new3D, 0.0_dp)
               END IF
               CALL ps_implicit_compute_error_dct(pw_pool_xpndd, green, res_new, v_old, v_new_xpndd, QAinvxres, &
                                                  pres_error, nabs_error)
            END IF
            need_refresh = (pres_error <= tol)
         END IF

         IF (need_refresh) THEN
            CALL apply_P_operator(pw_pool_xpndd, dielectric, v_new_xpndd, PxQAinvxres)
            p_k = accurate_sum(PxQAinvxres%array)/ngpts
            CALL dct_pw_grid%para%group%sum(p_k)
            CALL apply_laplace_operator_dct(pw_pool_xpndd, green, v_new_xpndd, res_new)
            CALL pw_axpy(PxQAinvxres, res_new)
            CALL pw_scale(res_new, -1.0_dp)
            CALL pw_axpy(g, res_new)
            res_new%array = res_new%array - Btxlambda_new3D
            CALL ps_implicit_compute_error_dct(pw_pool_xpndd, green, res_new, v_old, v_new_xpndd, QAinvxres, &
                                               pres_error, nabs_error)
            IF (use_anderson) THEN
               IF (data_size /= 0) THEN
                  CALL csr_matvec_B(ps_implicit_env%Bt_rs, v_new_xpndd%array, Bxv_new, 1.0_dp)
               ELSE
                  Bxv_new = 0.0_dp
               END IF
               CALL dct_pw_grid%para%group%sum(Bxv_new)
               have_Bxv = .TRUE.
               rc_new(:) = Bxv_new - v_D
               cstr_err = MAXVAL(ABS(rc_new))
               IF (MOD(iter, 20) == 0) THEN
                  CALL anderson_push_and_mix(aa_state, dct_pw_grid%para%group, ngpts, &
                                             v_new_xpndd%array, res_new%array, &
                                             lambda_arr=lambda_new, rc_arr=rc_new, &
                                             p_val=p_k, do_mix=.FALSE., mixed=aa_mixed)
               END IF
            END IF
         END IF
         prev_pres_error = pres_error

! output
         CALL ps_implicit_output(iter, pres_error, nabs_error, outp_unit)
         IF (PRESENT(electric_enthalpy)) THEN
            CALL ps_implicit_compute_ehartree(dielectric, density_xpndd, Btxlambda_new3D, v_new_xpndd, &
                                              ehartree, electric_enthalpy)
            CALL ps_implicit_report_ehartree(ps_implicit_env, outp_unit, ehartree/vol_scfac)
            ps_implicit_env%ehartree = ehartree/vol_scfac
            ps_implicit_env%electric_enthalpy = electric_enthalpy/vol_scfac
         ELSE
            IF (outp_unit > 0) WRITE (outp_unit, '(A1,/)')
         END IF

! verbose output
         IF (poisson_env%parameters%dbc_params%verbose_output) THEN
            IF (.NOT. have_Bxv) THEN
               IF (data_size /= 0) THEN
                  CALL csr_matvec_B(ps_implicit_env%Bt_rs, v_new_xpndd%array, Bxv_new, 1.0_dp)
               ELSE
                  Bxv_new = 0.0_dp
               END IF
               CALL dct_pw_grid%para%group%sum(Bxv_new)
            END IF
            CALL ps_implicit_print_tiles(ps_implicit_env, Bxv_new, lambda_new, outp_unit)
         END IF

! check the convergence
         iter = iter + 1
         reached_max_iter = iter > max_iter
         IF (use_anderson) THEN
            reached_tol = (pres_error <= tol) .AND. (cstr_err <= cstr_tol)
         ELSE
            reached_tol = (pres_error <= tol)
         END IF
         ps_implicit_env%times_called = ps_implicit_env%times_called + 1
         IF (pres_error > large_error) THEN
            CPABORT("Poisson solver did not converge.")
         END IF
         IF (reached_max_iter .OR. reached_tol) EXIT

! update
         CALL pw_copy(v_new_xpndd, v_old)
         lambda_old(:) = lambda_new
         CALL pw_copy(res_new, res_old)
         Btxlambda_old3D(:, :, :) = Btxlambda_new3D

      END DO
      CALL ps_implicit_print_convergence_msg(iter, max_iter, outp_unit)

      CALL pw_shrink(neumann_directions, dct_env%dests_shrink, dct_env%srcs_shrink, &
                     dct_env%bounds_local_shftd, v_new_xpndd, v_new)

      IF ((times_called /= 0) .AND. (.NOT. use_zero_initial_guess)) THEN
         CALL pw_copy(v_new_xpndd, ps_implicit_env%initial_guess)
         ps_implicit_env%initial_lambda(:) = lambda_new
      END IF

      ps_implicit_env%cstr_charge%array = Btxlambda_new3D
      IF (PRESENT(electric_enthalpy)) electric_enthalpy = ps_implicit_env%electric_enthalpy
! compute the extra contribution to the Hamiltonian due to the presence of dielectric
      CALL ps_implicit_compute_veps(pw_pool_xpndd, dielectric, v_new_xpndd, v_eps_xpndd)
      CALL pw_shrink(neumann_directions, dct_env%dests_shrink, dct_env%srcs_shrink, &
                     dct_env%bounds_local_shftd, v_eps_xpndd, ps_implicit_env%v_eps)

      IF (use_anderson) THEN
         CALL anderson_release(aa_state)
         DEALLOCATE (rc_new)
      END IF

      CALL pw_pool_xpndd%give_back_pw(g)
      CALL pw_pool_xpndd%give_back_pw(v_old)
      CALL pw_pool_xpndd%give_back_pw(res_old)
      CALL pw_pool_xpndd%give_back_pw(res_new)
      CALL pw_pool_xpndd%give_back_pw(QAinvxres)
      CALL pw_pool_xpndd%give_back_pw(PxQAinvxres)
      CALL pw_pool_xpndd%give_back_pw(density_xpndd)
      CALL pw_pool_xpndd%give_back_pw(v_new_xpndd)
      CALL pw_pool_xpndd%give_back_pw(v_eps_xpndd)
      CALL pw_pool_release(pw_pool_xpndd)

      CALL timestop(handle)

   END SUBROUTINE implicit_poisson_solver_mixed

! **************************************************************************************************
!> \brief  imposes the Dirichlet constraints on the solution of the Poisson equation in vacuum
!> \param poisson_env poisson environment
!> \param pw_pool plane-wave pool matching v and density
!> \param density electron density
!> \param v on entry \Delta^-1(density), on exit the electrostatic potential
!> \param use_dct whether to apply the DCT inverse Laplacian (extended MIXED_BC grid)
!> \param electric_enthalpy electric enthalpy
!> \note   Without a dielectric the operator P vanishes, and
!>            \Delta(v) + B^t * \lambda = 4 \pi \rho,  B * v = v_D,  1^t * (4 \pi \rho - B^t * \lambda) = 0
!>         is solved, where \Delta denotes -\nabla^2 as everywhere in this module. With
!>         v_0 = \Delta^-1(4 \pi \rho) and the number of grid points N the solution is
!>            [\lambda; \eta] = R^-1 * [v_D - B * v_0; 1^t * 4 \pi \rho / N]
!>            v = v_0 - \Delta^-1(B^t) * \lambda + \eta / N
!>         This is the fixed point of the iterative solvers.
!>         When QAinvxBt is omitted (n_tiles_tot > 2), \Delta^-1(B^t * \lambda) is computed on demand.
! **************************************************************************************************
   SUBROUTINE solve_vacuum_constraints(poisson_env, pw_pool, density, v, use_dct, electric_enthalpy)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: density
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v
      LOGICAL, INTENT(IN)                                :: use_dct
      REAL(dp), INTENT(OUT), OPTIONAL                    :: electric_enthalpy

      CHARACTER(LEN=*), PARAMETER :: routineN = 'solve_vacuum_constraints'

      INTEGER                                            :: handle, lda, n, n_tiles_tot, outp_unit
      REAL(dp)                                           :: ehartree_rho, ehartree_rho_cstr, images
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxv, lambda_eta, v_D
      TYPE(pw_grid_type), POINTER                        :: pw_grid
      TYPE(pw_r3d_rs_type)                               :: Ainv_Btl

      CALL timeset(routineN, handle)

      pw_grid => v%pw_grid
      n = SIZE(v%array)
      lda = MAX(1, n)

      ASSOCIATE (env => poisson_env%implicit_env)
         n_tiles_tot = SIZE(env%v_D)
         ALLOCATE (Bxv(n_tiles_tot), lambda_eta(n_tiles_tot + 1))
         CALL get_voltage(poisson_env%parameters%dbc_params%time, env%v_D, env%osc_frac, &
                          env%frequency, env%phase, v_D)

! solve R [\lambda; \eta] = [v_D - B * v_0; 1^t * 4 \pi \rho / N]
         IF (n /= 0) THEN
            CALL csr_matvec_B(env%Bt_rs, v%array, Bxv, fourpi)
         ELSE
            Bxv(:) = 0.0_dp
         END IF
         CALL pw_grid%para%group%sum(Bxv)
         lambda_eta(:) = MATMUL(env%Rinv, [v_D - Bxv, fourpi*pw_integrate_function(density)/ &
                                           (pw_grid%dvol*pw_grid%ngpts)])

! evaluate B^t * \lambda
         IF (n /= 0) CALL csr_matvec_Bt(env%Bt_rs, lambda_eta(1:n_tiles_tot), env%cstr_charge%array, 0.0_dp)

! v = v_0 - \Delta^-1(B^t * \lambda) + \eta / N
         IF (ALLOCATED(env%QAinvxBt)) THEN
            CALL DGEMV('N', n, n_tiles_tot, -1.0_dp, env%QAinvxBt, lda, lambda_eta, 1, fourpi, v%array, 1)
         ELSE
            CALL pw_pool%create_pw(Ainv_Btl)
            IF (use_dct) THEN
               CALL apply_inv_laplace_operator_dct(pw_pool, poisson_env%green_fft, env%cstr_charge, Ainv_Btl)
            ELSE
               CALL apply_inv_laplace_operator_fft(pw_pool, poisson_env%green_fft, env%cstr_charge, Ainv_Btl)
            END IF
            v%array = fourpi*v%array - Ainv_Btl%array
            CALL pw_pool%give_back_pw(Ainv_Btl)
         END IF
         v%array = v%array + lambda_eta(n_tiles_tot + 1)/pw_grid%ngpts

         outp_unit = cp_logger_get_default_io_unit()
         IF (outp_unit > 0) WRITE (outp_unit, '(T3,A)') "POISSON| Direct solution in vacuum."
         IF (PRESENT(electric_enthalpy)) THEN
! see compute_ehartree_mixed_bc, with B * v = v_D; a DCT grid holds several images of the cell
            images = REAL(pw_grid%ngpts, dp)/poisson_env%pw_pools(poisson_env%pw_level)%pool%pw_grid%ngpts
            ehartree_rho = 0.5_dp*pw_integral_ab(density, v)/images
            ehartree_rho_cstr = 0.5_dp*pw_grid%dvol/fourpi*DOT_PRODUCT(lambda_eta(1:n_tiles_tot), v_D)/images
            electric_enthalpy = ehartree_rho + ehartree_rho_cstr
            env%electric_enthalpy = electric_enthalpy
            env%ehartree = ehartree_rho - ehartree_rho_cstr
         END IF
         IF (poisson_env%parameters%dbc_params%verbose_output) THEN
            IF (n /= 0) THEN
               CALL csr_matvec_B(env%Bt_rs, v%array, Bxv, 1.0_dp)
            ELSE
               Bxv(:) = 0.0_dp
            END IF
            CALL pw_grid%para%group%sum(Bxv)
            CALL ps_implicit_print_tiles(env, Bxv, lambda_eta, outp_unit)
         END IF
      END ASSOCIATE

      CALL timestop(handle)

   END SUBROUTINE solve_vacuum_constraints

! **************************************************************************************************
!> \brief  allocates and zeroises initial guess for implicit (iterative) Poisson solver
!> \param ps_implicit_env the implicit env containing the initial guess
!> \param pw_pool pool of pw grid
!> \par History
!>       06.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE ps_implicit_initial_guess_create(ps_implicit_env, pw_pool)

      TYPE(ps_implicit_type), INTENT(INOUT), POINTER     :: ps_implicit_env
      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_initial_guess_create'

      INTEGER                                            :: handle, n_tiles_tot

      CALL timeset(routineN, handle)

      n_tiles_tot = SIZE(ps_implicit_env%v_D)
      NULLIFY (ps_implicit_env%initial_guess)
      ALLOCATE (ps_implicit_env%initial_guess)
      CALL pw_pool%create_pw(ps_implicit_env%initial_guess)
      CALL pw_zero(ps_implicit_env%initial_guess)
      ALLOCATE (ps_implicit_env%initial_lambda(n_tiles_tot))
      ps_implicit_env%initial_lambda = 0.0_dp

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_initial_guess_create

! **************************************************************************************************
!> \brief  prepare blocks Bt, QS, R^-1, v_D
!> \param pw_pool_orig original pw grid
!> \param dct_pw_grid DCT (extended) grid
!> \param green green functions for FFT based inverse Laplacian
!> \param poisson_params paramaters of the poisson_env
!> \param ps_implicit_env the implicit_env that stores the blocks
!> \par History
!>       10.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE ps_implicit_prepare_blocks(pw_pool_orig, dct_pw_grid, green, &
                                         poisson_params, ps_implicit_env)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool_orig
      TYPE(pw_grid_type), INTENT(IN), POINTER            :: dct_pw_grid
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(pw_poisson_parameter_type), INTENT(IN)        :: poisson_params
      TYPE(ps_implicit_type), INTENT(INOUT), POINTER     :: ps_implicit_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_prepare_blocks'

      INTEGER                                            :: data_size, handle, i, it, j, jt, &
                                                            n_contacts, n_tiles, n_tiles_tot, &
                                                            neumann_directions, ngpts_local, &
                                                            unit_nr
      INTEGER(KIND=int_8)                                :: cap, ngpts, nnz
      INTEGER(KIND=int_8), ALLOCATABLE, DIMENSION(:)     :: row_ptr
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: idx_buf
      INTEGER, DIMENSION(3)                              :: npts_local
      LOGICAL                                            :: do_dbc_cube, done_preparing, keep_qainv
      REAL(dp)                                           :: row_sum, tile_volume, vol_scfac
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxunit_vec, qs_col, val_buf, x_glbl, &
                                                            x_locl, y_glbl, y_locl, z_glbl, z_locl
      REAL(dp), DIMENSION(2, 3)                          :: cell_xtnts
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(dct_type), POINTER                            :: dct_env
      TYPE(pw_grid_type), POINTER                        :: pw_grid_orig
      TYPE(pw_pool_type), POINTER                        :: pw_pool_xpndd
      TYPE(pw_r3d_rs_type)                               :: cylinder_pw, pw_in, pw_out, tile_pw

      CALL timeset(routineN, handle)

      pw_grid_orig => pw_pool_orig%pw_grid
      do_dbc_cube = poisson_params%dbc_params%do_dbc_cube

      logger => cp_get_default_logger()
      IF (logger%para_env%is_source()) THEN
         unit_nr = cp_logger_get_default_unit_nr(logger, local=.TRUE.)
      ELSE
         unit_nr = -1
      END IF

      SELECT CASE (poisson_params%ps_implicit_params%boundary_condition)
      CASE (MIXED_BC)

         ngpts_local = dct_pw_grid%ngpts_local
         ngpts = dct_pw_grid%ngpts
         npts_local = dct_pw_grid%npts_local
         dct_env => ps_implicit_env%dct_env

         neumann_directions = poisson_params%ps_implicit_params%neumann_directions

         SELECT CASE (neumann_directions)
         CASE (neumannXYZ)
            vol_scfac = 8.0_dp
         CASE (neumannXY, neumannXZ, neumannYZ)
            vol_scfac = 4.0_dp
         CASE (neumannX, neumannY, neumannZ)
            vol_scfac = 2.0_dp
         END SELECT

         IF (dct_pw_grid%para%blocked) THEN
            data_size = PRODUCT(npts_local)
         ELSE IF (dct_pw_grid%para%ray_distribution) THEN
            data_size = ngpts_local
         ELSE ! parallel run with np = 1
            data_size = PRODUCT(npts_local)
         END IF

         n_contacts = SIZE(ps_implicit_env%contacts)
         n_tiles_tot = 0
         DO j = 1, n_contacts
            n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
         END DO

         ALLOCATE (ps_implicit_env%QS(n_tiles_tot, n_tiles_tot), SOURCE=0.0_dp)
         ALLOCATE (ps_implicit_env%Rinv(n_tiles_tot + 1, n_tiles_tot + 1))
         ALLOCATE (ps_implicit_env%v_D(n_tiles_tot))
         ALLOCATE (ps_implicit_env%osc_frac(n_tiles_tot))
         ALLOCATE (ps_implicit_env%frequency(n_tiles_tot))
         ALLOCATE (ps_implicit_env%phase(n_tiles_tot))
         ALLOCATE (Bxunit_vec(n_tiles_tot), qs_col(n_tiles_tot))

         keep_qainv = .NOT. poisson_params%has_dielectric .AND. n_tiles_tot <= 2
         IF (keep_qainv) ALLOCATE (ps_implicit_env%QAinvxBt(data_size, n_tiles_tot))

         cell_xtnts = 0.0_dp
         cell_xtnts(2, :) = pw_grid_orig%npts(:)*pw_grid_orig%dr(:)
         IF (.NOT. do_dbc_cube) CALL setup_grid_axes(pw_grid_orig, x_glbl, y_glbl, z_glbl, x_locl, y_locl, z_locl)

         CALL csr_init_buffer(idx_buf, val_buf, row_ptr, n_tiles_tot, data_size, cap, nnz)
         CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)
         CALL pw_pool_orig%create_pw(tile_pw)
         CALL pw_pool_xpndd%create_pw(pw_in)

! Pass 1: stream one tile at a time into contiguous CSR Bt_rs
         it = 0
         DO j = 1, n_contacts
            ASSOCIATE (bc => ps_implicit_env%contacts(j)%dirichlet_bc)
               n_tiles = bc%n_tiles
               IF (.NOT. do_dbc_cube .AND. bc%dbc_geom == CYLINDRICAL) THEN
                  CALL pw_pool_orig%create_pw(cylinder_pw)
                  CALL pw_zero(cylinder_pw)
               END IF
               DO i = 1, n_tiles
                  it = it + 1
                  IF (do_dbc_cube) THEN
                     CALL pw_copy(bc%tiles(i)%tile%tile_pw, tile_pw)
                     tile_volume = bc%tiles(i)%tile%volume
                  ELSE
                     CALL dirichlet_bc_compute_tile_pw(pw_pool_orig, bc, i, tile_pw, tile_volume, &
                                                       cell_xtnts, x_locl, y_locl, z_locl)
                     IF (bc%dbc_geom == CYLINDRICAL) CALL pw_axpy(tile_pw, cylinder_pw)
                  END IF

                  CALL pw_expand(neumann_directions, &
                                 dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                                 dct_env%flipg_stat, dct_env%bounds_shftd, tile_pw, pw_in)
                  CALL pw_scale(pw_in, 1.0_dp/(vol_scfac*tile_volume)) ! normalize tile_pw
                  CALL csr_append_row(pw_in%array, data_size, it, idx_buf, val_buf, row_ptr, &
                                      nnz, cap, row_sum)
                  Bxunit_vec(it) = row_sum/ngpts

                  ! the electrostatic potential has opposite sign by internal convention
                  ps_implicit_env%v_D(it) = -1.0_dp*bc%v_D
                  ps_implicit_env%osc_frac(it) = bc%osc_frac
                  ps_implicit_env%frequency(it) = bc%frequency
                  ps_implicit_env%phase(it) = bc%phase
               END DO
               IF (.NOT. do_dbc_cube .AND. bc%dbc_geom == CYLINDRICAL) THEN
                  CALL dirichlet_bc_check_cylinder(pw_pool_orig, cylinder_pw)
                  CALL pw_pool_orig%give_back_pw(cylinder_pw)
               END IF
            END ASSOCIATE
         END DO
         CALL pw_pool_orig%give_back_pw(tile_pw)
         CALL csr_finalize(ps_implicit_env%Bt_rs, n_tiles_tot, data_size, row_ptr, idx_buf, val_buf, nnz)

! Pass 2: assemble QS = -B*(\Delta^-1)*B^t using one reusable (pw_in, pw_out) pair
         CALL pw_pool_xpndd%create_pw(pw_out)
         DO jt = 1, n_tiles_tot
            CALL pw_zero(pw_in)
            IF (data_size /= 0) CALL csr_scatter_row(ps_implicit_env%Bt_rs, jt, pw_in%array)
            CALL apply_inv_laplace_operator_dct(pw_pool_xpndd, green, pw_in, pw_out)
            IF (data_size /= 0) THEN
               CALL csr_matvec_B(ps_implicit_env%Bt_rs, pw_out%array, qs_col, -1.0_dp)
               ps_implicit_env%QS(:, jt) = qs_col
               IF (keep_qainv) ps_implicit_env%QAinvxBt(:, jt) = RESHAPE(pw_out%array, [data_size])
            END IF
         END DO
         CALL pw_pool_xpndd%give_back_pw(pw_in)
         CALL pw_pool_xpndd%give_back_pw(pw_out)
         CALL pw_pool_release(pw_pool_xpndd)

         CALL pw_grid_orig%para%group%sum(ps_implicit_env%QS)
         CALL pw_grid_orig%para%group%sum(Bxunit_vec)
         CALL set_up_Rinv(ps_implicit_env, Bxunit_vec, check=.NOT. poisson_params%has_dielectric)
         DEALLOCATE (Bxunit_vec, qs_col)

         done_preparing = .TRUE.
         CALL pw_grid_orig%para%group%sum(done_preparing)
         IF ((unit_nr > 0) .AND. done_preparing) THEN
            WRITE (unit_nr, "(T3,A,/,T3,A,/,A)") "POISSON| ... Done. ", REPEAT('-', 78)
         END IF

      CASE (MIXED_PERIODIC_BC)

         IF (ps_implicit_solve_in_gspace(poisson_params)) THEN
            CALL ps_implicit_prepare_vacuum(pw_pool_orig, green, ps_implicit_env)
            IF (unit_nr > 0) WRITE (unit_nr, "(T3,A,/,T3,A,/,A)") "POISSON| ... Done. ", REPEAT('-', 78)
            CALL timestop(handle)
            RETURN
         END IF

         ngpts_local = pw_grid_orig%ngpts_local
         ngpts = pw_grid_orig%ngpts
         npts_local = pw_grid_orig%npts_local
         dct_env => ps_implicit_env%dct_env

         IF (pw_grid_orig%para%blocked) THEN
            data_size = PRODUCT(npts_local)
         ELSE IF (pw_grid_orig%para%ray_distribution) THEN
            data_size = ngpts_local
         ELSE ! parallel run with np = 1
            data_size = PRODUCT(npts_local)
         END IF

         n_contacts = SIZE(ps_implicit_env%contacts)
         n_tiles_tot = 0
         DO j = 1, n_contacts
            n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
         END DO

         ALLOCATE (ps_implicit_env%QS(n_tiles_tot, n_tiles_tot), SOURCE=0.0_dp)
         ALLOCATE (ps_implicit_env%Rinv(n_tiles_tot + 1, n_tiles_tot + 1))
         ALLOCATE (ps_implicit_env%v_D(n_tiles_tot))
         ALLOCATE (ps_implicit_env%osc_frac(n_tiles_tot))
         ALLOCATE (ps_implicit_env%frequency(n_tiles_tot))
         ALLOCATE (ps_implicit_env%phase(n_tiles_tot))
         ALLOCATE (Bxunit_vec(n_tiles_tot), qs_col(n_tiles_tot))

         keep_qainv = .NOT. poisson_params%has_dielectric .AND. n_tiles_tot <= 2
         IF (keep_qainv) ALLOCATE (ps_implicit_env%QAinvxBt(data_size, n_tiles_tot))

         cell_xtnts = 0.0_dp
         cell_xtnts(2, :) = pw_grid_orig%npts(:)*pw_grid_orig%dr(:)
         IF (.NOT. do_dbc_cube) CALL setup_grid_axes(pw_grid_orig, x_glbl, y_glbl, z_glbl, x_locl, y_locl, z_locl)

         CALL csr_init_buffer(idx_buf, val_buf, row_ptr, n_tiles_tot, data_size, cap, nnz)
         CALL pw_pool_orig%create_pw(pw_in)

! Pass 1: stream one tile at a time into contiguous CSR Bt_rs
         it = 0
         DO j = 1, n_contacts
            ASSOCIATE (bc => ps_implicit_env%contacts(j)%dirichlet_bc)
               n_tiles = bc%n_tiles
               IF (.NOT. do_dbc_cube .AND. bc%dbc_geom == CYLINDRICAL) THEN
                  CALL pw_pool_orig%create_pw(cylinder_pw)
                  CALL pw_zero(cylinder_pw)
               END IF
               DO i = 1, n_tiles
                  it = it + 1
                  IF (do_dbc_cube) THEN
                     CALL pw_copy(bc%tiles(i)%tile%tile_pw, pw_in)
                     tile_volume = bc%tiles(i)%tile%volume
                  ELSE
                     CALL dirichlet_bc_compute_tile_pw(pw_pool_orig, bc, i, pw_in, tile_volume, &
                                                       cell_xtnts, x_locl, y_locl, z_locl)
                     IF (bc%dbc_geom == CYLINDRICAL) CALL pw_axpy(pw_in, cylinder_pw)
                  END IF

                  CALL pw_scale(pw_in, 1.0_dp/tile_volume) ! normalize tile_pw
                  CALL csr_append_row(pw_in%array, data_size, it, idx_buf, val_buf, row_ptr, &
                                      nnz, cap, row_sum)
                  Bxunit_vec(it) = row_sum/ngpts

                  ! the electrostatic potential has opposite sign by internal convention
                  ps_implicit_env%v_D(it) = -1.0_dp*bc%v_D
                  ps_implicit_env%osc_frac(it) = bc%osc_frac
                  ps_implicit_env%frequency(it) = bc%frequency
                  ps_implicit_env%phase(it) = bc%phase
               END DO
               IF (.NOT. do_dbc_cube .AND. bc%dbc_geom == CYLINDRICAL) THEN
                  CALL dirichlet_bc_check_cylinder(pw_pool_orig, cylinder_pw)
                  CALL pw_pool_orig%give_back_pw(cylinder_pw)
               END IF
            END ASSOCIATE
         END DO
         CALL csr_finalize(ps_implicit_env%Bt_rs, n_tiles_tot, data_size, row_ptr, idx_buf, val_buf, nnz)

! Pass 2: assemble QS = -B*(\Delta^-1)*B^t using one reusable (pw_in, pw_out) pair
         CALL pw_pool_orig%create_pw(pw_out)
         DO jt = 1, n_tiles_tot
            CALL pw_zero(pw_in)
            IF (data_size /= 0) CALL csr_scatter_row(ps_implicit_env%Bt_rs, jt, pw_in%array)
            CALL apply_inv_laplace_operator_fft(pw_pool_orig, green, pw_in, pw_out)
            IF (data_size /= 0) THEN
               CALL csr_matvec_B(ps_implicit_env%Bt_rs, pw_out%array, qs_col, -1.0_dp)
               ps_implicit_env%QS(:, jt) = qs_col
               IF (keep_qainv) ps_implicit_env%QAinvxBt(:, jt) = RESHAPE(pw_out%array, [data_size])
            END IF
         END DO
         CALL pw_pool_orig%give_back_pw(pw_in)
         CALL pw_pool_orig%give_back_pw(pw_out)

         CALL pw_grid_orig%para%group%sum(ps_implicit_env%QS)
         CALL pw_grid_orig%para%group%sum(Bxunit_vec)
         CALL set_up_Rinv(ps_implicit_env, Bxunit_vec, check=.NOT. poisson_params%has_dielectric)
         DEALLOCATE (Bxunit_vec, qs_col)

         done_preparing = .TRUE.
         CALL pw_grid_orig%para%group%sum(done_preparing)
         IF ((unit_nr > 0) .AND. done_preparing) THEN
            WRITE (unit_nr, "(T3,A,/,T3,A,/,A)") "POISSON| ... Done. ", REPEAT('-', 78)
         END IF

      CASE (PERIODIC_BC, NEUMANN_BC)

         ALLOCATE (ps_implicit_env%QS(1, 1))
         ALLOCATE (ps_implicit_env%Rinv(1, 1))
         ALLOCATE (ps_implicit_env%v_D(1))
         ALLOCATE (ps_implicit_env%osc_frac(1))
         ALLOCATE (ps_implicit_env%frequency(1))
         ALLOCATE (ps_implicit_env%phase(1))

         ps_implicit_env%QS = 0.0_dp
         ps_implicit_env%Rinv = 0.0_dp
         ps_implicit_env%v_D = 0.0_dp

      CASE DEFAULT
         CALL cp_abort(__LOCATION__, &
                       "Please specify the type of boundary conditions using the "// &
                       "input file keyword BOUNDARY_CONDITIONS.")
      END SELECT

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_prepare_blocks

! **************************************************************************************************
!> \brief  Initializes growable buffers for assembling contiguous CSR matrix Bt_rs
!> \param idx_buf column index buffer
!> \param val_buf nonzero value buffer
!> \param row_ptr row offset array (1-based)
!> \param n_rows number of rows (total tiles)
!> \param data_size local flattened grid size
!> \param cap allocated buffer capacity
!> \param nnz running nonzero count
! **************************************************************************************************
   SUBROUTINE csr_init_buffer(idx_buf, val_buf, row_ptr, n_rows, data_size, cap, nnz)

      INTEGER, ALLOCATABLE, DIMENSION(:), INTENT(OUT)    :: idx_buf
      REAL(dp), ALLOCATABLE, DIMENSION(:), INTENT(OUT)   :: val_buf
      INTEGER(KIND=int_8), ALLOCATABLE, DIMENSION(:), &
         INTENT(OUT)                                     :: row_ptr
      INTEGER, INTENT(IN)                                :: n_rows, data_size
      INTEGER(KIND=int_8), INTENT(OUT)                   :: cap, nnz

      cap = MAX(1024_int_8, INT(data_size, int_8))
      ALLOCATE (idx_buf(cap), val_buf(cap))
      ALLOCATE (row_ptr(n_rows + 1))
      row_ptr(1) = 1_int_8
      nnz = 0_int_8

   END SUBROUTINE csr_init_buffer

! **************************************************************************************************
!> \brief  Appends exact nonzeros of one contiguous flattened grid vector as a CSR row
!> \param grid_arr flattened real-space array of length data_size
!> \param data_size number of local grid points
!> \param row 1-based row index
!> \param idx_buf growable column index buffer
!> \param val_buf growable value buffer
!> \param row_ptr row offset array
!> \param nnz running nonzero count
!> \param cap current allocated buffer capacity
!> \param row_sum accurate sum of nonzero entries in this row
! **************************************************************************************************
   SUBROUTINE csr_append_row(grid_arr, data_size, row, idx_buf, val_buf, row_ptr, nnz, cap, row_sum)

      REAL(dp), DIMENSION(*), INTENT(IN)                 :: grid_arr
      INTEGER, INTENT(IN)                                :: data_size, row
      INTEGER, ALLOCATABLE, DIMENSION(:), INTENT(INOUT)  :: idx_buf
      REAL(dp), ALLOCATABLE, DIMENSION(:), INTENT(INOUT) :: val_buf
      INTEGER(KIND=int_8), DIMENSION(:), INTENT(INOUT)   :: row_ptr
      INTEGER(KIND=int_8), INTENT(INOUT)                 :: nnz, cap
      REAL(dp), INTENT(OUT)                              :: row_sum

      INTEGER                                            :: i
      INTEGER(KIND=int_8)                                :: k1, new_cap
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: new_idx
      REAL(dp)                                           :: val
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: new_val

      k1 = nnz + 1_int_8
      DO i = 1, data_size
         val = grid_arr(i)
         IF (val == 0.0_dp) CYCLE
         IF (nnz == cap) THEN
            new_cap = 2_int_8*cap
            ALLOCATE (new_idx(new_cap), new_val(new_cap))
            new_idx(1:nnz) = idx_buf(1:nnz)
            new_val(1:nnz) = val_buf(1:nnz)
            CALL MOVE_ALLOC(new_idx, idx_buf)
            CALL MOVE_ALLOC(new_val, val_buf)
            cap = new_cap
         END IF
         nnz = nnz + 1_int_8
         idx_buf(nnz) = i
         val_buf(nnz) = val
      END DO
      row_ptr(row + 1) = nnz + 1_int_8
      IF (nnz >= k1) THEN
         row_sum = accurate_sum(val_buf(k1:nnz))
      ELSE
         row_sum = 0.0_dp
      END IF

   END SUBROUTINE csr_append_row

! **************************************************************************************************
!> \brief  Shrinks growable CSR buffers to exact nnz size and transfers ownership into Bt_rs
!> \param Bt_rs destination CSR matrix
!> \param n_rows number of rows (total tiles)
!> \param n_cols number of local grid columns
!> \param row_ptr row offset array
!> \param idx_buf growable column index buffer
!> \param val_buf growable value buffer
!> \param nnz final nonzero count
! **************************************************************************************************
   SUBROUTINE csr_finalize(Bt_rs, n_rows, n_cols, row_ptr, idx_buf, val_buf, nnz)

      TYPE(rspace_sparse_type), INTENT(INOUT)            :: Bt_rs
      INTEGER, INTENT(IN)                                :: n_rows, n_cols
      INTEGER(KIND=int_8), ALLOCATABLE, DIMENSION(:), &
         INTENT(INOUT)                                   :: row_ptr
      INTEGER, ALLOCATABLE, DIMENSION(:), INTENT(INOUT)  :: idx_buf
      REAL(dp), ALLOCATABLE, DIMENSION(:), INTENT(INOUT) :: val_buf
      INTEGER(KIND=int_8), INTENT(IN)                    :: nnz

      Bt_rs%n_rows = n_rows
      Bt_rs%n_cols = n_cols
      CALL MOVE_ALLOC(row_ptr, Bt_rs%row_ptr)
      IF (nnz == INT(SIZE(idx_buf), int_8)) THEN
         CALL MOVE_ALLOC(idx_buf, Bt_rs%col_idx)
         CALL MOVE_ALLOC(val_buf, Bt_rs%val)
      ELSE
         ALLOCATE (Bt_rs%col_idx(nnz), Bt_rs%val(nnz))
         IF (nnz > 0_int_8) THEN
            Bt_rs%col_idx(1:nnz) = idx_buf(1:nnz)
            Bt_rs%val(1:nnz) = val_buf(1:nnz)
         END IF
         DEALLOCATE (idx_buf, val_buf)
      END IF

   END SUBROUTINE csr_finalize

! **************************************************************************************************
!> \brief  Computes local contribution to Bxv = alpha * B * v_arr from CSR Bt_rs
!> \param Bt_rs real-space CSR B^t (rows = tiles, cols = local grid points)
!> \param v_arr contiguous real-space grid array
!> \param Bxv output vector of length Bt_rs%n_rows
!> \param alpha scalar multiplier
! **************************************************************************************************
   PURE SUBROUTINE csr_matvec_B(Bt_rs, v_arr, Bxv, alpha)

      TYPE(rspace_sparse_type), INTENT(IN)               :: Bt_rs
      REAL(dp), DIMENSION(*), INTENT(IN)                 :: v_arr
      REAL(dp), DIMENSION(:), INTENT(INOUT)              :: Bxv
      REAL(dp), INTENT(IN)                               :: alpha

      INTEGER                                            :: row
      INTEGER(KIND=int_8)                                :: k, k1, k2
      REAL(dp)                                           :: acc

      Bxv(1:Bt_rs%n_rows) = 0.0_dp
      IF (Bt_rs%n_cols == 0 .OR. Bt_rs%n_rows == 0) RETURN
      DO row = 1, Bt_rs%n_rows
         k1 = Bt_rs%row_ptr(row)
         k2 = Bt_rs%row_ptr(row + 1) - 1_int_8
         acc = 0.0_dp
         DO k = k1, k2
            acc = acc + Bt_rs%val(k)*v_arr(Bt_rs%col_idx(k))
         END DO
         Bxv(row) = alpha*acc
      END DO

   END SUBROUTINE csr_matvec_B

! **************************************************************************************************
!> \brief  Computes out_arr = beta * out_arr + B^t * lambda from CSR Bt_rs
!> \param Bt_rs real-space CSR B^t
!> \param lambda tile Lagrange multipliers
!> \param out_arr contiguous real-space output array
!> \param beta scaling applied to existing out_arr entries
! **************************************************************************************************
   PURE SUBROUTINE csr_matvec_Bt(Bt_rs, lambda, out_arr, beta)

      TYPE(rspace_sparse_type), INTENT(IN)               :: Bt_rs
      REAL(dp), DIMENSION(:), INTENT(IN)                 :: lambda
      REAL(dp), DIMENSION(*), INTENT(INOUT)              :: out_arr
      REAL(dp), INTENT(IN)                               :: beta

      INTEGER                                            :: i, row
      INTEGER(KIND=int_8)                                :: k, k1, k2
      REAL(dp)                                           :: lam

      IF (Bt_rs%n_cols == 0) RETURN
      IF (beta == 0.0_dp) THEN
         DO i = 1, Bt_rs%n_cols
            out_arr(i) = 0.0_dp
         END DO
      ELSE IF (beta /= 1.0_dp) THEN
         DO i = 1, Bt_rs%n_cols
            out_arr(i) = beta*out_arr(i)
         END DO
      END IF
      DO row = 1, Bt_rs%n_rows
         lam = lambda(row)
         IF (lam == 0.0_dp) CYCLE
         k1 = Bt_rs%row_ptr(row)
         k2 = Bt_rs%row_ptr(row + 1) - 1_int_8
         DO k = k1, k2
            out_arr(Bt_rs%col_idx(k)) = out_arr(Bt_rs%col_idx(k)) + lam*Bt_rs%val(k)
         END DO
      END DO

   END SUBROUTINE csr_matvec_Bt

! **************************************************************************************************
!> \brief  Scatters one CSR row of Bt_rs into a zeroed real-space grid array
!> \param Bt_rs real-space CSR B^t
!> \param row 1-based tile row index
!> \param out_arr pre-zeroed contiguous real-space output array
! **************************************************************************************************
   PURE SUBROUTINE csr_scatter_row(Bt_rs, row, out_arr)

      TYPE(rspace_sparse_type), INTENT(IN)               :: Bt_rs
      INTEGER, INTENT(IN)                                :: row
      REAL(dp), DIMENSION(*), INTENT(INOUT)              :: out_arr

      INTEGER(KIND=int_8)                                :: k, k1, k2

      IF (Bt_rs%n_cols == 0) RETURN
      k1 = Bt_rs%row_ptr(row)
      k2 = Bt_rs%row_ptr(row + 1) - 1_int_8
      DO k = k1, k2
         out_arr(Bt_rs%col_idx(k)) = Bt_rs%val(k)
      END DO

   END SUBROUTINE csr_scatter_row

! **************************************************************************************************
!> \brief  sets up and inverts R = [QS B*1; (B*1)^t 0]
!> \param ps_implicit_env the implicit env that contains QS and gets R^-1
!> \param Bxunit_vec B*1
!> \param check whether to check the inverse
! **************************************************************************************************
   SUBROUTINE set_up_Rinv(ps_implicit_env, Bxunit_vec, check)

      TYPE(ps_implicit_type), INTENT(INOUT)              :: ps_implicit_env
      REAL(dp), DIMENSION(:), INTENT(IN)                 :: Bxunit_vec
      LOGICAL, INTENT(IN)                                :: check

      CHARACTER(LEN=256)                                 :: msg
      INTEGER                                            :: info, n
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: ipiv, iwork_con
      REAL(dp)                                           :: anorm, rcond
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: work_arr, work_con
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)             :: R
      REAL(dp), EXTERNAL                                 :: DLANGE

      n = SIZE(Bxunit_vec) + 1
      ALLOCATE (R(n, n), SOURCE=0.0_dp)
      ALLOCATE (work_arr(n), work_con(4*n), ipiv(n), iwork_con(n))
      R(1:n - 1, 1:n - 1) = ps_implicit_env%QS
      R(1:n - 1, n) = Bxunit_vec
      R(n, 1:n - 1) = Bxunit_vec
      ps_implicit_env%Rinv(:, :) = R
      anorm = DLANGE('1', n, n, R, n, work_con)
      CALL DGETRF(n, n, ps_implicit_env%Rinv, n, ipiv, info)
      IF (info /= 0) THEN
         CALL cp_abort(__LOCATION__, &
                       "R is (nearly) singular! Either two Dirichlet constraints are identical or "// &
                       "you need to reduce the number of tiles.")
      END IF
      CALL DGECON('1', n, ps_implicit_env%Rinv, n, anorm, rcond, work_con, iwork_con, info)
      IF (info /= 0 .OR. anorm <= 0.0_dp .OR. rcond <= EPSILON(1.0_dp)) THEN
         WRITE (msg, '(A,ES10.2,A)') &
            "R is singular or numerically uninvertible (rcond=", rcond, &
            "). Either two Dirichlet constraints coincide/are nearly identical or you need to reduce the number of tiles."
         CALL cp_abort(__LOCATION__, TRIM(msg))
      END IF
      IF (rcond < 1.0E-12_dp) THEN
         WRITE (msg, '(A,ES10.2,A,ES10.2,A)') &
            "Dirichlet constraint matrix R is ill-conditioned (rcond=", rcond, &
            ", cond1~", 1.0_dp/rcond, &
            "). Consider reducing the number of tiles or separating coincident regions."
         CPWARN(TRIM(msg))
      END IF
      CALL DGETRI(n, ps_implicit_env%Rinv, n, ipiv, work_arr, n, info)
      IF (info /= 0) THEN
         CPABORT("Inversion of R failed!")
      END IF
      ! Run inverse-accuracy check on vacuum solves and on any ill-conditioned dielectric R
      IF (check .OR. rcond < 1.0E-12_dp) CALL check_inverse(R, ps_implicit_env%Rinv)

   END SUBROUTINE set_up_Rinv

! **************************************************************************************************
!> \brief  sets up the Dirichlet constraints in G space, for the direct solution in vacuum
!> \param pw_pool pool of pw grid
!> \param green green function for the inverse Laplacian
!> \param ps_implicit_env the implicit env that contains the tiles
!> \note   The coefficients of B^t decay fast in the directions in which a tile is smooth, and they
!>         vanish where it covers the whole cell. Negligible coefficients are not stored.
! **************************************************************************************************
   SUBROUTINE ps_implicit_prepare_vacuum(pw_pool, green, ps_implicit_env)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(ps_implicit_type), INTENT(INOUT)              :: ps_implicit_env

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_prepare_vacuum'
      REAL(dp), PARAMETER                                :: negligible = 1.0E-16_dp

      INTEGER                                            :: handle, i, ig, it, j, jt, n, n_tiles_tot
      LOGICAL                                            :: do_dbc_cube
      REAL(dp)                                           :: largest, tile_volume
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxunit_vec, x_glbl, x_locl, y_glbl, &
                                                            y_locl, z_glbl, z_locl
      REAL(dp), DIMENSION(2, 3)                          :: cell_xtnts
      TYPE(pw_c1d_gs_type)                               :: tile_gs
      TYPE(pw_grid_type), POINTER                        :: pw_grid
      TYPE(pw_r3d_rs_type)                               :: cylinder_pw, tile_pw

      CALL timeset(routineN, handle)

      pw_grid => pw_pool%pw_grid
      do_dbc_cube = ps_implicit_env%do_dbc_cube
      n_tiles_tot = 0
      DO j = 1, SIZE(ps_implicit_env%contacts)
         n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
      END DO

      ALLOCATE (ps_implicit_env%Bt_gs(n_tiles_tot))
      ALLOCATE (ps_implicit_env%lambda(n_tiles_tot), SOURCE=0.0_dp)
      ALLOCATE (ps_implicit_env%QS(n_tiles_tot, n_tiles_tot), SOURCE=0.0_dp)
      ALLOCATE (ps_implicit_env%Rinv(n_tiles_tot + 1, n_tiles_tot + 1))
      ALLOCATE (ps_implicit_env%v_D(n_tiles_tot), ps_implicit_env%osc_frac(n_tiles_tot), &
                ps_implicit_env%frequency(n_tiles_tot), ps_implicit_env%phase(n_tiles_tot))
      ALLOCATE (Bxunit_vec(n_tiles_tot), SOURCE=0.0_dp)

      CALL pw_pool%create_pw(tile_gs)
      IF (.NOT. do_dbc_cube) THEN
         cell_xtnts = 0.0_dp
         cell_xtnts(2, :) = pw_grid%npts(:)*pw_grid%dr(:)
         CALL setup_grid_axes(pw_grid, x_glbl, y_glbl, z_glbl, x_locl, y_locl, z_locl)
         CALL pw_pool%create_pw(tile_pw)
      END IF

! set up B^t (streaming one reusable tile_pw when cube output is disabled)
      it = 0
      DO j = 1, SIZE(ps_implicit_env%contacts)
         ASSOCIATE (bc => ps_implicit_env%contacts(j)%dirichlet_bc)
            IF (.NOT. do_dbc_cube .AND. bc%dbc_geom == CYLINDRICAL) THEN
               CALL pw_pool%create_pw(cylinder_pw)
               CALL pw_zero(cylinder_pw)
            END IF
            DO i = 1, bc%n_tiles
               it = it + 1
               ! the electrostatic potential has opposite sign by internal convention
               ps_implicit_env%v_D(it) = -1.0_dp*bc%v_D
               ps_implicit_env%osc_frac(it) = bc%osc_frac
               ps_implicit_env%frequency(it) = bc%frequency
               ps_implicit_env%phase(it) = bc%phase

               IF (do_dbc_cube) THEN
                  tile_volume = bc%tiles(i)%tile%volume
                  CALL pw_transfer(bc%tiles(i)%tile%tile_pw, tile_gs)
               ELSE
                  CALL dirichlet_bc_compute_tile_pw(pw_pool, bc, i, tile_pw, tile_volume, &
                                                    cell_xtnts, x_locl, y_locl, z_locl)
                  IF (bc%dbc_geom == CYLINDRICAL) CALL pw_axpy(tile_pw, cylinder_pw)
                  CALL pw_transfer(tile_pw, tile_gs)
               END IF
               CALL pw_scale(tile_gs, 1.0_dp/tile_volume) ! normalize tile_pw
               largest = 0.0_dp
               IF (SIZE(tile_gs%array) > 0) largest = MAXVAL(ABS(tile_gs%array))
               CALL pw_grid%para%group%max(largest)
               n = COUNT(ABS(tile_gs%array) > negligible*largest)
               ASSOCIATE (Bt => ps_implicit_env%Bt_gs(it))
                  ALLOCATE (Bt%idx(n), Bt%val(n))
                  n = 0
                  DO ig = 1, SIZE(tile_gs%array)
                     IF (.NOT. ABS(tile_gs%array(ig)) > negligible*largest) CYCLE
                     n = n + 1
                     Bt%idx(n) = ig
                     Bt%val(n) = tile_gs%array(ig)
                  END DO
               END ASSOCIATE

! evaluate B*1/N
               IF (pw_grid%have_g0) Bxunit_vec(it) = REAL(tile_gs%array(1), dp)
            END DO
            IF (.NOT. do_dbc_cube .AND. bc%dbc_geom == CYLINDRICAL) THEN
               CALL dirichlet_bc_check_cylinder(pw_pool, cylinder_pw)
               CALL pw_pool%give_back_pw(cylinder_pw)
            END IF
         END ASSOCIATE
      END DO
      IF (.NOT. do_dbc_cube) CALL pw_pool%give_back_pw(tile_pw)

! evaluate QS = - B*(\Delta^-1)*B^t
      DO jt = 1, n_tiles_tot
         CALL pw_zero(tile_gs)
         ASSOCIATE (Bt => ps_implicit_env%Bt_gs(jt))
            tile_gs%array(Bt%idx) = green%influence_fn%array(Bt%idx)*Bt%val/fourpi
         END ASSOCIATE
         DO it = 1, n_tiles_tot
            ps_implicit_env%QS(it, jt) = -apply_B(ps_implicit_env%Bt_gs(it), tile_gs)
         END DO
      END DO
      CALL pw_pool%give_back_pw(tile_gs)
      CALL pw_grid%para%group%sum(ps_implicit_env%QS)
      CALL pw_grid%para%group%sum(Bxunit_vec)
      CALL set_up_Rinv(ps_implicit_env, Bxunit_vec, check=.TRUE.)

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_prepare_vacuum

! **************************************************************************************************
!> \brief  local contribution to B * v for one tile, i.e. to a sum over the points in real space
!> \param Bt B^t for the tile in G space
!> \param v function in G space
!> \return ...
! **************************************************************************************************
   PURE FUNCTION apply_B(Bt, v) RESULT(Bxv)

      TYPE(gspace_sparse_type), INTENT(IN)               :: Bt
      TYPE(pw_c1d_gs_type), INTENT(IN)                   :: v
      REAL(dp)                                           :: Bxv

      INTEGER                                            :: i

      Bxv = 0.0_dp
      DO i = 1, SIZE(Bt%idx)
         Bxv = Bxv + REAL(CONJG(Bt%val(i))*v%array(Bt%idx(i)), dp)
      END DO
      IF (v%pw_grid%grid_span == HALFSPACE) THEN
         Bxv = 2.0_dp*Bxv
         IF (v%pw_grid%have_g0 .AND. SIZE(Bt%idx) > 0) THEN
            IF (Bt%idx(1) == 1) Bxv = Bxv - REAL(CONJG(Bt%val(1))*v%array(1), dp)
         END IF
      END IF
      Bxv = Bxv*REAL(v%pw_grid%ngpts, dp)

   END FUNCTION apply_B

! **************************************************************************************************
!> \brief  direct solution of the Poisson equation in vacuum, for periodic and for mixed periodic and
!>         Dirichlet boundary conditions. See solve_vacuum_constraints for the equations; here they
!>         are solved in G space, where \Delta is diagonal.
!> \param poisson_env poisson environment
!> \param density electron density
!> \param v electrostatic potential
!> \param electric_enthalpy electric enthalpy, the Hartree energy without Dirichlet constraints
! **************************************************************************************************
   SUBROUTINE implicit_poisson_solver_vacuum(poisson_env, density, v, electric_enthalpy)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_c1d_gs_type), INTENT(IN)                   :: density
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: v
      REAL(dp), INTENT(OUT), OPTIONAL                    :: electric_enthalpy

      CHARACTER(LEN=*), PARAMETER :: routineN = 'implicit_poisson_solver_vacuum'

      INTEGER                                            :: handle, i, ig, it, n_tiles_tot, outp_unit
      REAL(dp)                                           :: ehartree_rho, ehartree_rho_cstr
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxv, lambda_eta, v_D
      TYPE(greens_fn_type), POINTER                      :: green
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

      pw_grid => v%pw_grid
      green => poisson_env%green_fft
      ASSOCIATE (env => poisson_env%implicit_env)
! v_0 = \Delta^-1(4 \pi \rho)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(density, green, v) PRIVATE(ig)
         DO ig = 1, SIZE(v%array)
            v%array(ig) = green%influence_fn%array(ig)*density%array(ig)
         END DO
!$OMP END PARALLEL DO

         ehartree_rho_cstr = 0.0_dp
         IF (ALLOCATED(env%Bt_gs)) THEN
            n_tiles_tot = SIZE(env%Bt_gs)
            ALLOCATE (Bxv(n_tiles_tot), lambda_eta(n_tiles_tot + 1))
            CALL get_voltage(poisson_env%parameters%dbc_params%time, env%v_D, env%osc_frac, &
                             env%frequency, env%phase, v_D)

! solve R [\lambda; \eta] = [v_D - B * v_0; 1^t * 4 \pi \rho / N]
            DO it = 1, n_tiles_tot
               Bxv(it) = apply_B(env%Bt_gs(it), v)
            END DO
            CALL pw_grid%para%group%sum(Bxv)
            lambda_eta(:) = MATMUL(env%Rinv, [v_D - Bxv, fourpi*pw_integrate_function(density)/ &
                                              (pw_grid%dvol*pw_grid%ngpts)])
            env%lambda(:) = lambda_eta(1:n_tiles_tot)

! v = v_0 - \Delta^-1(B^t) * \lambda + \eta / N
            DO it = 1, n_tiles_tot
               ASSOCIATE (Bt => env%Bt_gs(it))
                  DO i = 1, SIZE(Bt%idx)
                     v%array(Bt%idx(i)) = v%array(Bt%idx(i)) - &
                                          lambda_eta(it)/fourpi*green%influence_fn%array(Bt%idx(i))*Bt%val(i)
                  END DO
               END ASSOCIATE
            END DO
            IF (pw_grid%have_g0) v%array(1) = v%array(1) + lambda_eta(n_tiles_tot + 1)/pw_grid%ngpts

            outp_unit = cp_logger_get_default_io_unit()
            IF (outp_unit > 0) WRITE (outp_unit, '(T3,A)') "POISSON| Direct solution in vacuum."
            IF (poisson_env%parameters%dbc_params%verbose_output) THEN
               DO it = 1, n_tiles_tot
                  Bxv(it) = apply_B(env%Bt_gs(it), v)
               END DO
               CALL pw_grid%para%group%sum(Bxv)
               CALL ps_implicit_print_tiles(env, Bxv, lambda_eta, outp_unit)
            END IF
! see compute_ehartree_mixed_bc, with B * v = v_D
            ehartree_rho_cstr = 0.5_dp*pw_grid%dvol/fourpi*DOT_PRODUCT(env%lambda, v_D)
         END IF

         IF (PRESENT(electric_enthalpy)) THEN
            ehartree_rho = 0.5_dp*pw_integral_ab(density, v)
            electric_enthalpy = ehartree_rho + ehartree_rho_cstr
            env%electric_enthalpy = electric_enthalpy
            env%ehartree = ehartree_rho - ehartree_rho_cstr
         END IF
      END ASSOCIATE

      CALL timestop(handle)

   END SUBROUTINE implicit_poisson_solver_vacuum

! **************************************************************************************************
!> \brief  constraint charge B^t * \lambda of the Dirichlet boundaries
!> \param ps_implicit_env the implicit env
!> \param pw_pool pool of pw grid
!> \param cstr_charge ...
! **************************************************************************************************
   SUBROUTINE ps_implicit_get_cstr_charge(ps_implicit_env, pw_pool, cstr_charge)

      TYPE(ps_implicit_type), INTENT(IN)                 :: ps_implicit_env
      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: cstr_charge

      INTEGER                                            :: it
      TYPE(pw_c1d_gs_type)                               :: charge_gs

      IF (.NOT. ALLOCATED(ps_implicit_env%Bt_gs)) THEN
         CALL pw_copy(ps_implicit_env%cstr_charge, cstr_charge)
         RETURN
      END IF

      CALL pw_pool%create_pw(charge_gs)
      CALL pw_zero(charge_gs)
      DO it = 1, SIZE(ps_implicit_env%Bt_gs)
         ASSOCIATE (Bt => ps_implicit_env%Bt_gs(it))
            charge_gs%array(Bt%idx) = charge_gs%array(Bt%idx) + ps_implicit_env%lambda(it)*Bt%val
         END ASSOCIATE
      END DO
      CALL pw_transfer(charge_gs, cstr_charge)
      CALL pw_pool%give_back_pw(charge_gs)

   END SUBROUTINE ps_implicit_get_cstr_charge

! **************************************************************************************************
!> \brief  stops if the Dirichlet constraints depend on each other
!> \param R matrix of the constraints
!> \param Rinv its computed inverse
!> \note   If a region is given twice with different tiles, R is singular, but roundoff lets the LU
!>         factorization succeed. The direct solution has no iterations that would correct R^-1.
! **************************************************************************************************
   SUBROUTINE check_inverse(R, Rinv)

      REAL(dp), DIMENSION(:, :), INTENT(IN)              :: R, Rinv

      INTEGER                                            :: i, n
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)             :: deviation

      n = SIZE(R, 1)
      ALLOCATE (deviation(n, n))
      CALL DGEMM('N', 'N', n, n, n, 1.0_dp, R, n, Rinv, n, 0.0_dp, deviation, n)
      DO i = 1, n
         deviation(i, i) = deviation(i, i) - 1.0_dp
      END DO
      IF (.NOT. ALL(ABS(deviation) < 1.0E-8_dp)) THEN
         CALL cp_abort(__LOCATION__, &
                       "R is (nearly) singular! Either the regions of two Dirichlet constraints "// &
                       "coincide or you need to reduce the number of tiles.")
      END IF

   END SUBROUTINE check_inverse

! **************************************************************************************************
!> \brief   Evaluates the action of the operator P on a given matrix v, defined
!>          as:   P(v) := - \nabla_r(\ln(\eps)) \cdot \nabla_r(v)
!> \param pw_pool pool of pw grid
!> \param dielectric dielectric_type containing eps
!> \param v input matrix
!> \param Pxv action of the operator P on v
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE apply_P_operator(pw_pool, dielectric, v, Pxv)

      TYPE(pw_pool_type), POINTER                        :: pw_pool
      TYPE(dielectric_type), INTENT(IN), POINTER         :: dielectric
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: v
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: Pxv

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'apply_P_operator'

      INTEGER                                            :: handle, i
      TYPE(pw_r3d_rs_type), DIMENSION(3)                 :: dv

      CALL timeset(routineN, handle)

      DO i = 1, 3
         CALL pw_pool%create_pw(dv(i))
      END DO

      CALL derive_fft(v, dv, pw_pool)
      ASSOCIATE (dln_eps => dielectric%dln_eps)
         Pxv%array = -(dv(1)%array*dln_eps(1)%array + &
                       dv(2)%array*dln_eps(2)%array + &
                       dv(3)%array*dln_eps(3)%array)
      END ASSOCIATE

      DO i = 1, 3
         CALL pw_pool%give_back_pw(dv(i))
      END DO

      CALL timestop(handle)

   END SUBROUTINE apply_P_operator

! **************************************************************************************************
!> \brief  Evaluates the action of the inverse of the Laplace operator on a given 3d matrix
!> \param pw_pool pool of pw grid
!> \param green green functions for FFT based inverse Laplacian
!> \param pw_in pw_in (density)
!> \param pw_out pw_out (potential)
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE apply_inv_laplace_operator_fft(pw_pool, green, pw_in, pw_out)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: pw_in
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: pw_out

      CHARACTER(LEN=*), PARAMETER :: routineN = 'apply_inv_laplace_operator_fft'

      INTEGER                                            :: handle, ig, ng
      REAL(dp)                                           :: prefactor
      TYPE(pw_c1d_gs_type)                               :: pw_in_gs
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      IF (ASSOCIATED(green%dct_z)) THEN
         CALL pw_dct_z_inv_laplace(green%dct_z, pw_in, pw_out)
         RETURN
      END IF

      CALL timeset(routineN, handle)

! here I divide by fourpi to cancel out the prefactor fourpi in influence_fn
      prefactor = 1.0_dp/fourpi

      pw_grid => pw_pool%pw_grid
      ng = SIZE(pw_grid%gsq)

      CALL pw_pool%create_pw(pw_in_gs)

      CALL pw_transfer(pw_in, pw_in_gs)
      DO ig = 1, ng
         pw_in_gs%array(ig) = prefactor*pw_in_gs%array(ig)*green%influence_fn%array(ig)
      END DO
      CALL pw_transfer(pw_in_gs, pw_out)

      CALL pw_pool%give_back_pw(pw_in_gs)

      CALL timestop(handle)

   END SUBROUTINE apply_inv_laplace_operator_fft

! **************************************************************************************************
!> \brief  Evaluates the action of the inverse of the Laplace operator on a given
!>         3d matrix using DCT-I
!> \param pw_pool pool of pw grid
!> \param green the greens_fn_type data holding a valid dct_influence_fn
!> \param pw_in pw_in (density)
!> \param pw_out pw_out (potential)
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!>       11.2015 revised [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE apply_inv_laplace_operator_dct(pw_pool, green, pw_in, pw_out)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: pw_in
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: pw_out

      CHARACTER(LEN=*), PARAMETER :: routineN = 'apply_inv_laplace_operator_dct'

      INTEGER                                            :: handle, ig, ng
      REAL(dp)                                           :: prefactor
      TYPE(pw_c1d_gs_type)                               :: pw_in_gs
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

! here I divide by fourpi to cancel out the prefactor fourpi in influence_fn
      prefactor = 1.0_dp/fourpi

      pw_grid => pw_pool%pw_grid
      ng = SIZE(pw_grid%gsq)

      CALL pw_pool%create_pw(pw_in_gs)

      CALL pw_transfer(pw_in, pw_in_gs)
      DO ig = 1, ng
         pw_in_gs%array(ig) = prefactor*pw_in_gs%array(ig)*green%dct_influence_fn%array(ig)
      END DO
      CALL pw_transfer(pw_in_gs, pw_out)

      CALL pw_pool%give_back_pw(pw_in_gs)

      CALL timestop(handle)

   END SUBROUTINE apply_inv_laplace_operator_dct

! **************************************************************************************************
!> \brief  Evaluates the action of the Laplace operator on a given 3d matrix
!> \param pw_pool pool of pw grid
!> \param green green functions for FFT based inverse Laplacian
!> \param pw_in pw_in (potential)
!> \param pw_out pw_out (density)
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE apply_laplace_operator_fft(pw_pool, green, pw_in, pw_out)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: pw_in
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: pw_out

      CHARACTER(LEN=*), PARAMETER :: routineN = 'apply_laplace_operator_fft'

      INTEGER                                            :: g0_index, handle, ig, ng
      LOGICAL                                            :: have_g0
      REAL(dp)                                           :: prefactor
      TYPE(pw_c1d_gs_type)                               :: pw_in_gs
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

! here I multiply by fourpi to cancel out the prefactor fourpi in influence_fn
      prefactor = fourpi

      pw_grid => pw_pool%pw_grid
      ng = SIZE(pw_in%pw_grid%gsq)
      have_g0 = green%influence_fn%pw_grid%have_g0

      CALL pw_pool%create_pw(pw_in_gs)

      CALL pw_transfer(pw_in, pw_in_gs)

      IF (have_g0) THEN
         g0_index = green%influence_fn%pw_grid%first_gne0 - 1
         pw_in_gs%array(g0_index) = 0.0_dp
      END IF
      DO ig = green%influence_fn%pw_grid%first_gne0, ng
         pw_in_gs%array(ig) = prefactor*(pw_in_gs%array(ig)/green%influence_fn%array(ig))
      END DO

      CALL pw_transfer(pw_in_gs, pw_out)

      CALL pw_pool%give_back_pw(pw_in_gs)

      CALL timestop(handle)

   END SUBROUTINE apply_laplace_operator_fft

! **************************************************************************************************
!> \brief  Evaluates the action of the Laplace operator on a given 3d matrix using DCT-I
!> \param pw_pool pool of pw grid
!> \param green the greens_fn_type data holding a valid dct_influence_fn
!> \param pw_in pw_in (potential)
!> \param pw_out pw_out (density)
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!>       11.2015 revised [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE apply_laplace_operator_dct(pw_pool, green, pw_in, pw_out)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: pw_in
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: pw_out

      CHARACTER(LEN=*), PARAMETER :: routineN = 'apply_laplace_operator_dct'

      INTEGER                                            :: g0_index, handle, ig, ng
      LOGICAL                                            :: have_g0
      REAL(dp)                                           :: prefactor
      TYPE(pw_c1d_gs_type)                               :: pw_in_gs
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

! here I multiply by fourpi to cancel out the prefactor fourpi in influence_fn
      prefactor = fourpi

      pw_grid => pw_pool%pw_grid
      ng = SIZE(pw_in%pw_grid%gsq)
      have_g0 = green%dct_influence_fn%pw_grid%have_g0

      CALL pw_pool%create_pw(pw_in_gs)

      CALL pw_transfer(pw_in, pw_in_gs)

      IF (have_g0) THEN
         g0_index = green%dct_influence_fn%pw_grid%first_gne0 - 1
         pw_in_gs%array(g0_index) = 0.0_dp
      END IF
      DO ig = green%dct_influence_fn%pw_grid%first_gne0, ng
         pw_in_gs%array(ig) = prefactor*(pw_in_gs%array(ig)/green%dct_influence_fn%array(ig))
      END DO

      CALL pw_transfer(pw_in_gs, pw_out)

      CALL pw_pool%give_back_pw(pw_in_gs)

      CALL timestop(handle)

   END SUBROUTINE apply_laplace_operator_dct

! **************************************************************************************************
!> \brief  Evaluates the action of the generalized Poisson operator on a given 3d matrix.
!> \param pw_pool pool of pw grid
!> \param green green functions for FFT based inverse Laplacian
!> \param dielectric dielectric environment
!> \param v potential
!> \param density density
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE apply_poisson_operator_fft(pw_pool, green, dielectric, v, density)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(dielectric_type), INTENT(IN), POINTER         :: dielectric
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: v
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: density

      CHARACTER(LEN=*), PARAMETER :: routineN = 'apply_poisson_operator_fft'

      INTEGER                                            :: handle
      TYPE(pw_r3d_rs_type)                               :: Pxv

      CALL timeset(routineN, handle)

      CALL pw_pool%create_pw(Pxv)

      CALL apply_P_operator(pw_pool, dielectric, v, Pxv)
      CALL apply_laplace_operator_fft(pw_pool, green, v, density)
      CALL pw_axpy(Pxv, density)

      CALL pw_pool%give_back_pw(Pxv)

      CALL timestop(handle)

   END SUBROUTINE apply_poisson_operator_fft

! **************************************************************************************************
!> \brief  Evaluates the action of the generalized Poisson operator on a given
!>         3d matrix using DCT-I.
!> \param pw_pool pool of pw grid
!> \param green the greens_fn_type data holding a valid dct_influence_fn
!> \param dielectric dielectric environment
!> \param v potential
!> \param density density
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!>       11.2015 revised [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE apply_poisson_operator_dct(pw_pool, green, dielectric, v, density)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(dielectric_type), INTENT(IN), POINTER         :: dielectric
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: v
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: density

      CHARACTER(LEN=*), PARAMETER :: routineN = 'apply_poisson_operator_dct'

      INTEGER                                            :: handle
      TYPE(pw_r3d_rs_type)                               :: Pxv

      CALL timeset(routineN, handle)

      CALL pw_pool%create_pw(Pxv)

      CALL apply_P_operator(pw_pool, dielectric, v, Pxv)
      CALL apply_laplace_operator_dct(pw_pool, green, v, density)
      CALL pw_axpy(Pxv, density)

      CALL pw_pool%give_back_pw(Pxv)

      CALL timestop(handle)

   END SUBROUTINE apply_poisson_operator_dct

! **************************************************************************************************
!> \brief Computes the extra contribution (v_eps)
!>        v_eps = - \frac{1}{8*\pi} * |\nabla_r(v)|^2 * \frac{d \eps}{d \rho}
!>  to the functional derivative of the Hartree energy wrt the density, being
!>  attributed to the dependency of the dielectric constant to the charge density.
!> [see V. M. Sanchez, M. Sued, and D. A. Scherlis, J. Chem. Phys. 131, 174108 (2009)]
!> \param pw_pool pool of the original plane-wave grid
!> \param dielectric dielectric environment
!> \param v Hartree potential
!> \param v_eps v_eps
!> \par History
!>       08.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE ps_implicit_compute_veps(pw_pool, dielectric, v, v_eps)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(dielectric_type), INTENT(IN), POINTER         :: dielectric
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: v
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_eps

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_compute_veps'

      INTEGER                                            :: handle, i
      REAL(dp)                                           :: eightpi
      TYPE(pw_r3d_rs_type)                               :: dv2
      TYPE(pw_r3d_rs_type), DIMENSION(3)                 :: dv

      CALL timeset(routineN, handle)

      eightpi = 2*fourpi

      CALL pw_pool%create_pw(dv2)
      DO i = 1, 3
         CALL pw_pool%create_pw(dv(i))
      END DO

      CALL derive_fft(v, dv, pw_pool)

! evaluate |\nabla_r(v)|^2
      dv2%array = dv(1)%array**2 + dv(2)%array**2 + dv(3)%array**2

      v_eps%array = -(1.0_dp/eightpi)*(dv2%array*dielectric%deps_drho%array)

      CALL pw_pool%give_back_pw(dv2)
      DO i = 1, 3
         CALL pw_pool%give_back_pw(dv(i))
      END DO

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_compute_veps

! **************************************************************************************************
!> \brief Computes the Hartree energy
!> \param density electronic density
!> \param v Hartree potential
!> \param ehartree Hartree energy
!> \par History
!>       06.2015 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE compute_ehartree_periodic_bc(density, v, ehartree)

      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: density, v
      REAL(dp), INTENT(OUT)                              :: ehartree

      CHARACTER(LEN=*), PARAMETER :: routineN = 'compute_ehartree_periodic_bc'

      INTEGER                                            :: handle

      CALL timeset(routineN, handle)

! E_H = \frac{1}{2} * \int \rho * v dr
      ehartree = 0.5_dp*pw_integral_ab(density, v)

      CALL timestop(handle)

   END SUBROUTINE compute_ehartree_periodic_bc

! **************************************************************************************************
!> \brief Computes the Hartree energy
!> \param dielectric dielectric environment
!> \param density electronic density
!> \param Btxlambda B^t * \lambda (\lambda is the vector of Lagrange multipliers
!>                  and B^t is the transpose of the boundary operator
!> \param v Hartree potential
!> \param ehartree Hartree energy
!> \param electric_enthalpy electric enthalpy
!> \par History
!>       06.2015 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE compute_ehartree_mixed_bc(dielectric, density, Btxlambda, v, ehartree, electric_enthalpy)

      TYPE(dielectric_type), INTENT(IN), POINTER         :: dielectric
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: density
      REAL(dp), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: Btxlambda
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: v
      REAL(dp), INTENT(OUT)                              :: ehartree, electric_enthalpy

      CHARACTER(LEN=*), PARAMETER :: routineN = 'compute_ehartree_mixed_bc'

      INTEGER                                            :: handle
      REAL(dp)                                           :: dvol, ehartree_rho, ehartree_rho_cstr
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

      pw_grid => v%pw_grid

      dvol = pw_grid%dvol

! E_H = \frac{1}{2} * \int \rho * v dr + \frac{1}{8 \pi} * \int Btxlambda * v dr
! the sign of the second term depends on the sign chosen for the Lagrange multiplier
! term in the variational form
      ehartree_rho = accurate_dot_product(density%array, v%array)
      ehartree_rho_cstr = accurate_sum(dielectric%eps%array*Btxlambda*v%array/fourpi)
      ehartree_rho = 0.5_dp*ehartree_rho*dvol
      ehartree_rho_cstr = 0.5_dp*ehartree_rho_cstr*dvol
      CALL pw_grid%para%group%sum(ehartree_rho)
      CALL pw_grid%para%group%sum(ehartree_rho_cstr)
      electric_enthalpy = ehartree_rho + ehartree_rho_cstr
      ehartree = ehartree_rho - ehartree_rho_cstr

      CALL timestop(handle)

   END SUBROUTINE compute_ehartree_mixed_bc

! **************************************************************************************************
!> \brief  Computes the (normalized) preconditioned residual norm error and the
!>         normalized absolute error
!> \param pw_pool pool of the original plane-wave grid
!> \param green greens functions for FFT based inverse Laplacian
!> \param res_new residual
!> \param v_old old v
!> \param v_new new v
!> \param QAinvxres_new Delta^-1(res_new)
!> \param pres_error preconditioned residual norm error
!> \param nabs_error normalized absolute error
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE ps_implicit_compute_error_fft(pw_pool, green, res_new, v_old, v_new, &
                                            QAinvxres_new, pres_error, nabs_error)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: res_new, v_old, v_new
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: QAinvxres_new
      REAL(dp), INTENT(OUT)                              :: pres_error, nabs_error

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_compute_error_fft'

      INTEGER                                            :: handle
      REAL(dp)                                           :: vol

      CALL timeset(routineN, handle)

      vol = pw_pool%pw_grid%vol

! evaluate \Delta^-1(res) = \Delta^-1 (g - \Delta(v_new) - P(v_new) + Bt \lambda)
      CALL apply_inv_laplace_operator_fft(pw_pool, green, res_new, QAinvxres_new)
! (normalized) preconditioned residual norm error :
      pres_error = accurate_dot_product(QAinvxres_new%array, QAinvxres_new%array)
      CALL pw_pool%pw_grid%para%group%sum(pres_error)
      pres_error = SQRT(pres_error)/vol

! normalized absolute error :
! nabs_error := \frac{\| v_old - v_new \|}{volume}
      nabs_error = accurate_sum(ABS(v_old%array - v_new%array)**2)
      CALL pw_pool%pw_grid%para%group%sum(nabs_error)
      nabs_error = SQRT(nabs_error)/vol

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_compute_error_fft

! **************************************************************************************************
!> \brief  Computes the (normalized) preconditioned residual norm error and the
!>         normalized absolute error
!> \param pw_pool pool of the original plane-wave grid
!> \param green the greens_fn_type data holding a valid dct_influence_fn
!> \param res_new residual
!> \param v_old old v
!> \param v_new new v
!> \param QAinvxres_new Delta^-1(res_new)
!> \param pres_error preconditioned residual norm error
!> \param nabs_error normalized absolute error
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!>       11.2015 revised [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE ps_implicit_compute_error_dct(pw_pool, green, res_new, v_old, v_new, &
                                            QAinvxres_new, pres_error, nabs_error)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(greens_fn_type), INTENT(IN)                   :: green
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: res_new, v_old, v_new
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: QAinvxres_new
      REAL(dp), INTENT(OUT)                              :: pres_error, nabs_error

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_compute_error_dct'

      INTEGER                                            :: handle
      REAL(dp)                                           :: vol

      CALL timeset(routineN, handle)

      vol = pw_pool%pw_grid%vol

! evaluate \Delta^-1(res) = \Delta^-1 (g - \Delta(v_new) - P(v_new) + Bt \lambda)
      CALL apply_inv_laplace_operator_dct(pw_pool, green, res_new, QAinvxres_new)
! (normalized) preconditioned residual norm error :
      pres_error = accurate_dot_product(QAinvxres_new%array, QAinvxres_new%array)
      CALL pw_pool%pw_grid%para%group%sum(pres_error)
      pres_error = SQRT(pres_error)/vol

! normalized absolute error :
! nabs_error := \frac{\| v_old - v_new \|}{volume}
      nabs_error = accurate_sum(ABS(v_old%array - v_new%array)**2)
      CALL pw_pool%pw_grid%para%group%sum(nabs_error)
      nabs_error = SQRT(nabs_error)/vol

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_compute_error_dct

! **************************************************************************************************
!> \brief  output of the implicit (iterative) Poisson solver
!> \param iter current iteration
!> \param pres_error preconditioned residual norm error
!> \param nabs_error normalized absolute error
!> \param outp_unit output unit
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE ps_implicit_output(iter, pres_error, nabs_error, outp_unit)

      INTEGER, INTENT(IN)                                :: iter
      REAL(dp), INTENT(IN)                               :: pres_error, nabs_error
      INTEGER, INTENT(OUT)                               :: outp_unit

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_output'
      INTEGER, PARAMETER                                 :: low_print_level = 1

      INTEGER                                            :: handle
      TYPE(cp_logger_type), POINTER                      :: logger

      CALL timeset(routineN, handle)

      logger => cp_get_default_logger()
      IF (logger%para_env%is_source()) THEN
         outp_unit = cp_logger_get_default_unit_nr(logger, local=.TRUE.)
      ELSE
         outp_unit = -1
      END IF

      IF (logger%iter_info%print_level > low_print_level) THEN
         IF ((outp_unit > 0) .AND. (iter == 1)) THEN
            WRITE (outp_unit, '(T3,A)') &
               "POISSON|   iter        pres error      nabs error        E_hartree    delta E"
         END IF

         IF (outp_unit > 0) THEN
            WRITE (outp_unit, '(T3,A,I6,5X,E13.4,3X,E13.4)', ADVANCE='NO') &
               "POISSON| ", iter, pres_error, nabs_error
         END IF
      END IF

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_output

! **************************************************************************************************
!> \brief  reports the Hartree energy in every iteration
!> \param ps_implicit_env the implicit poisson solver environment
!> \param outp_unit output unit
!> \param ehartree Hartree energy
!> \par History
!>       07.2014 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE ps_implicit_report_ehartree(ps_implicit_env, outp_unit, ehartree)

      TYPE(ps_implicit_type)                             :: ps_implicit_env
      INTEGER, INTENT(IN)                                :: outp_unit
      REAL(dp), INTENT(IN)                               :: ehartree

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_report_ehartree'
      INTEGER, PARAMETER                                 :: low_print_level = 1

      INTEGER                                            :: handle
      TYPE(cp_logger_type), POINTER                      :: logger

      logger => cp_get_default_logger()
      CALL timeset(routineN, handle)
      IF (logger%iter_info%print_level > low_print_level) THEN
         IF (outp_unit > 0) WRITE (outp_unit, '(F19.10,E10.2)') &
            ehartree, ehartree - ps_implicit_env%ehartree
      END IF
      CALL timestop(handle)

   END SUBROUTINE ps_implicit_report_ehartree

! **************************************************************************************************
!> \brief  prints the potential and the Lagrange multiplier of every tile
!> \param ps_implicit_env the implicit poisson solver environment
!> \param v_tiles average of the potential over the tiles
!> \param lambda Lagrange multipliers
!> \param outp_unit output unit
! **************************************************************************************************
   SUBROUTINE ps_implicit_print_tiles(ps_implicit_env, v_tiles, lambda, outp_unit)

      TYPE(ps_implicit_type), INTENT(IN)                 :: ps_implicit_env
      REAL(dp), DIMENSION(:), INTENT(IN)                 :: v_tiles, lambda
      INTEGER, INTENT(IN)                                :: outp_unit

      INTEGER                                            :: ng, nt, nt_tot

      IF (outp_unit <= 0) RETURN
      WRITE (outp_unit, '(T3,A)') "======== verbose "//REPEAT('=', 61)
      WRITE (outp_unit, '(T20,A)') "Drgn       tile      vhartree      lambda "
      WRITE (outp_unit, '(T19,A)') REPEAT('-', 46)
      nt_tot = 0
      DO ng = 1, SIZE(ps_implicit_env%contacts)
         DO nt = 1, ps_implicit_env%contacts(ng)%dirichlet_bc%n_tiles
            nt_tot = nt_tot + 1
            WRITE (outp_unit, '(T17,I6,5X,I6,3X,E13.4,E13.4)') ng, nt, v_tiles(nt_tot), lambda(nt_tot)
         END DO
      END DO
      WRITE (outp_unit, '(T3,A)') REPEAT('=', 78)

   END SUBROUTINE ps_implicit_print_tiles

! **************************************************************************************************
!> \brief  reports the final number of iteration
!> \param iter the iteration number after exiting the main loop
!> \param max_iter maximum number of iterations
!> \param outp_unit output unit
!> \par History
!>       02.2016 created [Hossein Bani-Hashemian]
!> \author Mohammad Hossein Bani-Hashemian
! **************************************************************************************************
   SUBROUTINE ps_implicit_print_convergence_msg(iter, max_iter, outp_unit)

      INTEGER, INTENT(IN)                                :: iter, max_iter, outp_unit

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_print_convergence_msg'

      CHARACTER(LEN=12)                                  :: msg
      INTEGER                                            :: handle, last_iter

      CALL timeset(routineN, handle)

      last_iter = iter - 1

      IF (outp_unit > 0) THEN
         IF (last_iter == max_iter) THEN
            WRITE (outp_unit, '(T3,A)') &
               "POISSON| No convergence achieved within the maximum number of iterations."
         END IF
         IF (last_iter < max_iter) THEN
            IF (last_iter == 1) THEN
               msg = " iteration."
            ELSE
               msg = " iterations."
            END IF
            WRITE (outp_unit, '(T3,A,I0,A)') &
               "POISSON| Poisson solver converged in ", last_iter, msg
         END IF
      END IF
      CALL timestop(handle)

   END SUBROUTINE ps_implicit_print_convergence_msg

! **************************************************************************************************
!> \brief Returns the voltage of a tile. In case an alternating field is used, the oltage is a function of time
!> \param time ...
!> \param v_D ...
!> \param osc_frac ...
!> \param frequency ...
!> \param phase ...
!> \param v_D_new ...
! **************************************************************************************************
   SUBROUTINE get_voltage(time, v_D, osc_frac, frequency, phase, v_D_new)

      REAL(dp), INTENT(IN)                               :: time
      REAL(dp), DIMENSION(:), INTENT(IN)                 :: v_D, osc_frac, frequency, phase
      REAL(dp), ALLOCATABLE, DIMENSION(:), INTENT(OUT)   :: v_D_new

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'get_voltage'

      INTEGER                                            :: handle, i

      CALL timeset(routineN, handle)

      ALLOCATE (v_D_new(SIZE(v_D)))

      DO i = 1, SIZE(v_D)
         v_D_new(i) = v_D(i)*(1 - osc_frac(i)) + &
                      v_D(i)*osc_frac(i)*COS(2*pi*time*frequency(i) + phase(i))
      END DO

      CALL timestop(handle)

   END SUBROUTINE get_voltage

! **************************************************************************************************
!> \brief  Initializes rolling history buffers for state-consistent Anderson acceleration
!> \param state Anderson state container
!> \param m history depth (>= 2)
!> \param n_cols local flattened real-space grid size
!> \param n_cstr number of Dirichlet tile constraints (0 for periodic/Neumann)
!> \param has_cstr whether mixed-BC constraint state (lambda, rc, p_k) is tracked
!> \param wc2 squared weighting factor applied to normalized constraint residual Gram matrix
! **************************************************************************************************
   SUBROUTINE anderson_init(state, m, n_cols, n_cstr, has_cstr, wc2)

      TYPE(anderson_state_type), INTENT(INOUT)           :: state
      INTEGER, INTENT(IN)                                :: m, n_cols, n_cstr
      LOGICAL, INTENT(IN)                                :: has_cstr
      REAL(dp), INTENT(IN)                               :: wc2

      state%has_cstr = has_cstr
      state%m = m
      state%n_cols = n_cols
      state%n_cstr = n_cstr
      state%n_hist = 0
      state%n_tot = 0
      state%n_skip = 0
      state%last_slot = 0
      state%wc2 = wc2

      ALLOCATE (state%v_hist(n_cols, m), state%res_hist(n_cols, m))
      ALLOCATE (state%res_mean(m), SOURCE=0.0_dp)
      ALLOCATE (state%g_pde(m, m), SOURCE=0.0_dp)
      IF (has_cstr) THEN
         ALLOCATE (state%lambda_hist(n_cstr, m), state%rc_hist(n_cstr, m), state%p_hist(m))
         ALLOCATE (state%g_cstr(m, m), SOURCE=0.0_dp)
      END IF

   END SUBROUTINE anderson_init

! **************************************************************************************************
!> \brief  Clears Anderson history counters without reallocating buffers
!> \param state Anderson state container
! **************************************************************************************************
   SUBROUTINE anderson_reset(state)

      TYPE(anderson_state_type), INTENT(INOUT)           :: state

      state%n_hist = 0
      state%n_tot = 0
      state%n_skip = 0
      state%last_slot = 0
      IF (ALLOCATED(state%res_mean)) state%res_mean = 0.0_dp
      IF (ALLOCATED(state%g_pde)) state%g_pde = 0.0_dp
      IF (ALLOCATED(state%g_cstr)) state%g_cstr = 0.0_dp

   END SUBROUTINE anderson_reset

! **************************************************************************************************
!> \brief  Releases Anderson history buffers
!> \param state Anderson state container
! **************************************************************************************************
   SUBROUTINE anderson_release(state)

      TYPE(anderson_state_type), INTENT(INOUT)           :: state

      IF (ALLOCATED(state%v_hist)) DEALLOCATE (state%v_hist)
      IF (ALLOCATED(state%res_hist)) DEALLOCATE (state%res_hist)
      IF (ALLOCATED(state%res_mean)) DEALLOCATE (state%res_mean)
      IF (ALLOCATED(state%lambda_hist)) DEALLOCATE (state%lambda_hist)
      IF (ALLOCATED(state%rc_hist)) DEALLOCATE (state%rc_hist)
      IF (ALLOCATED(state%p_hist)) DEALLOCATE (state%p_hist)
      IF (ALLOCATED(state%g_pde)) DEALLOCATE (state%g_pde)
      IF (ALLOCATED(state%g_cstr)) DEALLOCATE (state%g_cstr)
      state%n_hist = 0
      state%n_tot = 0
      state%n_skip = 0
      state%last_slot = 0

   END SUBROUTINE anderson_release

! **************************************************************************************************
!> \brief  Restores the latest unmixed fixed-point iterate from Anderson history
!> \param state Anderson state container
!> \param v_arr flattened potential array
!> \param res_arr flattened residual array
!> \param lambda_arr optional tile Lagrange multipliers
!> \param rc_arr optional constraint residual vector
!> \param p_val optional scalar mean(P v)
! **************************************************************************************************
   SUBROUTINE anderson_restore_last(state, v_arr, res_arr, lambda_arr, rc_arr, p_val)

      TYPE(anderson_state_type), INTENT(IN)              :: state
      REAL(dp), DIMENSION(*), INTENT(INOUT)              :: v_arr, res_arr
      REAL(dp), DIMENSION(:), INTENT(INOUT), OPTIONAL    :: lambda_arr, rc_arr
      REAL(dp), INTENT(INOUT), OPTIONAL                  :: p_val

      INTEGER                                            :: slot

      slot = state%last_slot
      IF (slot <= 0) RETURN
      IF (state%n_cols > 0) THEN
         v_arr(1:state%n_cols) = state%v_hist(1:state%n_cols, slot)
         res_arr(1:state%n_cols) = state%res_hist(1:state%n_cols, slot)
      END IF
      IF (state%has_cstr) THEN
         IF (PRESENT(lambda_arr)) lambda_arr(1:state%n_cstr) = state%lambda_hist(1:state%n_cstr, slot)
         IF (PRESENT(rc_arr)) rc_arr(1:state%n_cstr) = state%rc_hist(1:state%n_cstr, slot)
         IF (PRESENT(p_val)) p_val = state%p_hist(slot)
      END IF

   END SUBROUTINE anderson_restore_last

! **************************************************************************************************
!> \brief  Records one fixed-point state and optionally computes a safeguarded Anderson update
!> \param state Anderson state container
!> \param group MPI cartesian communicator for global inner products
!> \param ngpts global number of grid points
!> \param v_arr flattened potential array (updated in place when mixed=.TRUE.)
!> \param res_arr flattened residual array (updated in place when mixed=.TRUE.)
!> \param lambda_arr optional tile Lagrange multipliers
!> \param rc_arr optional constraint residual vector B*v - v_D
!> \param p_val optional scalar mean(P v)
!> \param do_mix whether to attempt Anderson extrapolation on this step
!> \param mixed returns .TRUE. when state was replaced by extrapolated iterate
! **************************************************************************************************
   SUBROUTINE anderson_push_and_mix(state, group, ngpts, v_arr, res_arr, lambda_arr, rc_arr, &
                                    p_val, do_mix, mixed)

      TYPE(anderson_state_type), INTENT(INOUT)           :: state
      TYPE(mp_cart_type), INTENT(IN)                     :: group
      INTEGER(KIND=int_8), INTENT(IN)                    :: ngpts
      REAL(dp), DIMENSION(*), INTENT(INOUT)              :: v_arr, res_arr
      REAL(dp), DIMENSION(:), INTENT(INOUT), OPTIONAL    :: lambda_arr, rc_arr
      REAL(dp), INTENT(INOUT), OPTIONAL                  :: p_val
      LOGICAL, INTENT(IN)                                :: do_mix
      LOGICAL, INTENT(OUT)                               :: mixed

      REAL(dp), PARAMETER                                :: eig_tol = 1.0E-12_dp, &
                                                            max_coeff_l1 = 100.0_dp, &
                                                            sum_tol = 1.0E-8_dp

      INTEGER                                            :: i, j, nh, nh1, slot
      REAL(dp)                                           :: diag_max, g_proj, ngpts_r, pred_norm2, &
                                                            rc_acc_max, rc_cur_max
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: coeff, ev, g_buf, rc_acc
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)             :: a_mat, b_mat, g_mat

      mixed = .FALSE.
      ngpts_r = REAL(ngpts, dp)

      state%n_tot = state%n_tot + 1
      slot = MOD(state%n_tot - 1, state%m) + 1
      state%last_slot = slot
      IF (state%n_hist < state%m) state%n_hist = state%n_hist + 1
      nh = state%n_hist

      IF (state%n_cols > 0) THEN
         state%v_hist(1:state%n_cols, slot) = v_arr(1:state%n_cols)
         state%res_hist(1:state%n_cols, slot) = res_arr(1:state%n_cols)
      END IF
      IF (state%has_cstr) THEN
         state%lambda_hist(1:state%n_cstr, slot) = lambda_arr(1:state%n_cstr)
         state%rc_hist(1:state%n_cstr, slot) = rc_arr(1:state%n_cstr)
         state%p_hist(slot) = p_val
      END IF

! Reduce inner products and residual mean together, then project out the G=0 constant mode
      ALLOCATE (g_buf(nh + 1))
      IF (state%n_cols > 0) THEN
         DO j = 1, nh
            g_buf(j) = accurate_dot_product(state%res_hist(1:state%n_cols, slot), &
                                            state%res_hist(1:state%n_cols, j))/ngpts_r
         END DO
         g_buf(nh + 1) = accurate_sum(state%res_hist(1:state%n_cols, slot))/ngpts_r
      ELSE
         g_buf = 0.0_dp
      END IF
      CALL group%sum(g_buf)
      state%res_mean(slot) = g_buf(nh + 1)
      DO j = 1, nh
         g_proj = g_buf(j) - state%res_mean(slot)*state%res_mean(j)
         IF (j == slot) g_proj = MAX(0.0_dp, g_proj)
         state%g_pde(slot, j) = g_proj
         state%g_pde(j, slot) = g_proj
      END DO
      DEALLOCATE (g_buf)

      IF (state%has_cstr) THEN
         DO j = 1, nh
            state%g_cstr(slot, j) = DOT_PRODUCT(state%rc_hist(1:state%n_cstr, slot), &
                                                state%rc_hist(1:state%n_cstr, j))/REAL(state%n_cstr, dp)
            state%g_cstr(j, slot) = state%g_cstr(slot, j)
         END DO
      END IF

      IF ((.NOT. do_mix) .OR. nh < 2) RETURN

      nh1 = nh + 1
      ALLOCATE (g_mat(nh, nh), b_mat(nh1, nh1), a_mat(nh1, nh1), ev(nh1), coeff(nh))
      IF (state%has_cstr) THEN
         g_mat(1:nh, 1:nh) = state%g_pde(1:nh, 1:nh) + state%wc2*state%g_cstr(1:nh, 1:nh)
      ELSE
         g_mat(1:nh, 1:nh) = state%g_pde(1:nh, 1:nh)
      END IF

      diag_max = 0.0_dp
      DO i = 1, nh
         diag_max = MAX(diag_max, g_mat(i, i))
      END DO
      IF (diag_max <= 0.0_dp) RETURN

! Solve constrained least-squares min c^T G c  s.t. sum(c) = 1 via symmetric eigendecomposition
      b_mat(1:nh, 1:nh) = g_mat(1:nh, 1:nh)/diag_max
      b_mat(1:nh, nh1) = -1.0_dp
      b_mat(nh1, 1:nh) = -1.0_dp
      b_mat(nh1, nh1) = 0.0_dp

      ev = 0.0_dp
      CALL diamat_all(b_mat, ev)

      a_mat = b_mat
      DO j = 1, nh1
         IF (ABS(ev(j)) < eig_tol) THEN
            a_mat(:, j) = 0.0_dp
         ELSE
            a_mat(:, j) = a_mat(:, j)/ev(j)
         END IF
      END DO
      coeff(1:nh) = -MATMUL(a_mat(1:nh, 1:nh1), b_mat(nh1, 1:nh1))

      IF (ABS(SUM(coeff) - 1.0_dp) > sum_tol .OR. SUM(ABS(coeff)) > max_coeff_l1) THEN
         state%n_skip = state%n_skip + 1
         IF (state%n_skip >= 3) CALL anderson_reset(state)
         RETURN
      END IF

      pred_norm2 = DOT_PRODUCT(coeff, MATMUL(g_mat, coeff))
      IF (pred_norm2 > 1.0001_dp*g_mat(slot, slot)) THEN
         state%n_skip = state%n_skip + 1
         IF (state%n_skip >= 3) CALL anderson_reset(state)
         RETURN
      END IF

      IF (state%has_cstr) THEN
         ALLOCATE (rc_acc(state%n_cstr))
         CALL DGEMV('N', state%n_cstr, nh, 1.0_dp, state%rc_hist, state%n_cstr, coeff, 1, 0.0_dp, rc_acc, 1)
         rc_cur_max = MAXVAL(ABS(state%rc_hist(1:state%n_cstr, slot)))
         rc_acc_max = MAXVAL(ABS(rc_acc))
         IF (rc_acc_max > MAX(1.5_dp*rc_cur_max, 1.0E-10_dp)) THEN
            state%n_skip = state%n_skip + 1
            IF (state%n_skip >= 3) CALL anderson_reset(state)
            RETURN
         END IF
         rc_arr(1:state%n_cstr) = rc_acc
         CALL DGEMV('N', state%n_cstr, nh, 1.0_dp, state%lambda_hist, state%n_cstr, coeff, 1, &
                    0.0_dp, lambda_arr, 1)
         p_val = DOT_PRODUCT(state%p_hist(1:nh), coeff)
      END IF

      IF (state%n_cols > 0) THEN
         CALL DGEMV('N', state%n_cols, nh, 1.0_dp, state%v_hist, state%n_cols, coeff, 1, 0.0_dp, v_arr, 1)
         CALL DGEMV('N', state%n_cols, nh, 1.0_dp, state%res_hist, state%n_cols, coeff, 1, 0.0_dp, res_arr, 1)
      END IF
      state%n_skip = 0
      mixed = .TRUE.

   END SUBROUTINE anderson_push_and_mix

END MODULE ps_implicit_methods
