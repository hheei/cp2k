!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Exchange and Correlation functional calculations
!> \par History
!>      (13-Feb-2001) JGH, based on earlier version of apsi
!>      02.2003 Many many changes [fawzi]
!>      03.2004 new xc interface [fawzi]
!>      04.2004 kinetic functionals [fawzi]
!> \author fawzi
! **************************************************************************************************
MODULE xc
   USE cp_array_utils, ONLY: cp_3d_r_cp_type
   USE cp_linked_list_xc_deriv, ONLY: cp_sll_xc_deriv_next, &
                                      cp_sll_xc_deriv_type
   USE cp_log_handling, ONLY: cp_get_default_logger, &
                              cp_logger_get_default_unit_nr, &
                              cp_logger_type, &
                              cp_to_string
   USE input_section_types, ONLY: section_get_ival, &
                                  section_get_lval, &
                                  section_get_rval, &
                                  section_vals_get_subs_vals, &
                                  section_vals_type, &
                                  section_vals_val_get
   USE kahan_sum, ONLY: accurate_dot_product, &
                        accurate_sum
   USE kinds, ONLY: default_path_length, &
                    dp
   USE pw_grid_types, ONLY: PW_MODE_DISTRIBUTED, &
                            pw_grid_type
   USE pw_methods, ONLY: pw_axpy, &
                         pw_copy, &
                         pw_copy_to_array, &
                         pw_derive, &
                         pw_multiply_with, &
                         pw_scale, &
                         pw_transfer, &
                         pw_zero, pw_integrate_function, pw_integral_ab
   USE pw_pool_types, ONLY: &
      pw_pool_type
   USE pw_types, ONLY: &
      pw_c1d_gs_type, pw_r3d_rs_type
   USE xc_derivative_desc, ONLY: &
      deriv_rho, deriv_rhoa, deriv_rhob, &
      deriv_norm_drhoa, deriv_norm_drhob, deriv_norm_drho, deriv_tau_a, deriv_tau_b, deriv_tau, &
      deriv_laplace_rho, deriv_laplace_rhoa, deriv_laplace_rhob, id_to_desc, &
      deriv_gamma, deriv_gamma_aa, deriv_gamma_ab, deriv_gamma_bb
   USE xc_derivative_set_types, ONLY: xc_derivative_set_type, &
                                      xc_dset_create, &
                                      xc_dset_get_derivative, &
                                      xc_dset_release, &
                                      xc_dset_recover_pw
   USE xc_derivative_types, ONLY: xc_derivative_get, &
                                  xc_derivative_type
   USE xc_derivatives, ONLY: xc_functionals_eval, &
                             xc_functionals_get_needs
   USE xc_input_constants, ONLY: xc_deriv_pw, &
                                 xc_rho_no_smooth
   USE skala_model_selection, ONLY: skala_functionals_kinetic_energy_density, &
                                    xc_section_uses_gauxc
#if defined(__LIBXC)
   USE xc_libxc, ONLY: libxc_set_backend
#endif
   USE xc_rho_cflags_types, ONLY: xc_rho_cflags_type
   USE xc_rho_set_types, ONLY: xc_rho_set_create, &
                               xc_rho_set_get, &
                               xc_rho_set_release, &
                               xc_rho_set_type, &
                               xc_rho_set_update, xc_rho_set_recover_pw
   USE xc_util, ONLY: xc_pw_can_spin_pair, xc_pw_divergence, xc_pw_divergence_spin_paired, &
                      xc_pw_laplace, xc_pw_smooth, xc_requires_tmp_g
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE
   PUBLIC :: xc_vxc_pw_create, xc_exc_pw_create, xc_exc_calc, &
             xc_prep_2nd_deriv, xc_prep_3rd_deriv, divide_by_norm_drho, smooth_cutoff, &
             xc_uses_kinetic_energy_density, xc_uses_norm_drho
   PUBLIC :: calc_xc_density
   ! Shared helpers used by xc_2nd_deriv and xc_3rd_deriv
   PUBLIC :: allocate_pw, deallocate_pw, virial_laplace, &
             calc_drho_from_ab, calc_drho_from_a, prepare_dr1dr, check_for_derivatives

   LOGICAL, PRIVATE, PARAMETER :: debug_this_module = .TRUE.
   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'xc'
   CHARACTER(LEN=*), PARAMETER, PRIVATE :: gauxc_high_deriv_message = &
                                           "Response and kernel properties with GauXC/Skala require higher XC derivatives, "// &
                                      "which are not implemented. Use a native CP2K XC functional or disable the coupled XC kernel."

CONTAINS

! **************************************************************************************************
!> \brief ...
!> \param xc_fun_section ...
!> \param lsd ...
!> \return ...
! **************************************************************************************************
   FUNCTION xc_uses_kinetic_energy_density(xc_fun_section, lsd) RESULT(res)
      TYPE(section_vals_type), INTENT(IN), POINTER       :: xc_fun_section
      LOGICAL, INTENT(IN)                                :: lsd
      LOGICAL                                            :: res

      TYPE(xc_rho_cflags_type)                           :: needs

      needs = xc_functionals_get_needs(xc_fun_section, &
                                       lsd=lsd, &
                                       calc_potential=.FALSE.)
      res = (needs%tau_spin .OR. needs%tau)
      IF (.NOT. res) res = skala_functionals_kinetic_energy_density(xc_fun_section)

   END FUNCTION xc_uses_kinetic_energy_density

! **************************************************************************************************
!> \brief ...
!> \param xc_fun_section ...
!> \param lsd ...
!> \return ...
! **************************************************************************************************
   FUNCTION xc_uses_norm_drho(xc_fun_section, lsd) RESULT(res)
      TYPE(section_vals_type), INTENT(IN), POINTER       :: xc_fun_section
      LOGICAL, INTENT(IN)                                :: lsd
      LOGICAL                                            :: res

      TYPE(xc_rho_cflags_type)                           :: needs

      needs = xc_functionals_get_needs(xc_fun_section, &
                                       lsd=lsd, &
                                       calc_potential=.FALSE.)
      res = (needs%norm_drho .OR. needs%norm_drho_spin)

   END FUNCTION xc_uses_norm_drho

! **************************************************************************************************
!> \brief creates a xc_rho_set and a derivative set containing the derivatives
!>      of the functionals with the given deriv_order.
!> \param rho_set will contain the rho set
!> \param deriv_set will contain the derivatives
!> \param deriv_order the maximum order of the requested derivatives.
!> \param rho_r the value of the density in the real space
!> \param rho_g value of the density in the g space (can be null, used only
!>        without smoothing of rho or deriv)
!> \param tau value of the kinetic density tau on the grid (can be null,
!>        used only with meta functionals)
!> \param xc_section the section describing the functional to use
!> \param pw_pool the pool for the grids
!> \param weights integration weights
!> \param calc_potential if the basic components of the arguments
!>        should be kept in rho set (a basic component is for example drho
!>        when with lda a functional needs norm_drho)
!> \param borrow_rho_r if true, alias rho_r instead of copying when unsmoothed and not spinflip
!> \param skip_div_norm if true (only valid when deriv_order == 1), defer norm_drho division to the caller
!> \author fawzi
!> \note
!>      if any of the functionals is gradient corrected the full gradient is
!>      added to the rho set
! **************************************************************************************************
   SUBROUTINE xc_rho_set_and_dset_create(rho_set, deriv_set, deriv_order, &
                                         rho_r, rho_g, tau, xc_section, pw_pool, &
                                         weights, calc_potential, borrow_rho_r, &
                                         skip_div_norm)

      TYPE(xc_rho_set_type)                              :: rho_set
      TYPE(xc_derivative_set_type)                       :: deriv_set
      INTEGER, INTENT(IN)                                :: deriv_order
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: tau
      TYPE(section_vals_type), POINTER                   :: xc_section
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      TYPE(pw_r3d_rs_type), POINTER                      :: weights
      LOGICAL, INTENT(IN)                                :: calc_potential
      LOGICAL, INTENT(IN), OPTIONAL                      :: borrow_rho_r, skip_div_norm

      CHARACTER(LEN=*), PARAMETER :: routineN = 'xc_rho_set_and_dset_create'

      INTEGER                                            :: handle, nspins
      LOGICAL                                            :: lsd, my_skip_div_norm
      TYPE(cp_sll_xc_deriv_type), POINTER                :: pos
      TYPE(section_vals_type), POINTER                   :: xc_fun_sections
      TYPE(xc_derivative_type), POINTER                  :: deriv_att

      CALL timeset(routineN, handle)

#if defined(__LIBXC)
      ! Apply the runtime LibXC backend selection from &XC/LIBXC_GPU_BACKEND.
      CALL libxc_set_backend(section_get_ival(xc_section, "LIBXC_GPU_BACKEND"))
#endif

      CPASSERT(ASSOCIATED(pw_pool))

      my_skip_div_norm = .FALSE.
      IF (PRESENT(skip_div_norm)) my_skip_div_norm = skip_div_norm
      CPASSERT(.NOT. my_skip_div_norm .OR. deriv_order == 1)

      nspins = SIZE(rho_r)
      lsd = (nspins /= 1)

      xc_fun_sections => section_vals_get_subs_vals(xc_section, "XC_FUNCTIONAL")

      ! Create deriv_set object
      CALL xc_dset_create(deriv_set, pw_pool)

      ! Create objects for density related stuff
      CALL xc_rho_set_create(rho_set, &
                             rho_r(1)%pw_grid%bounds_local, &
                             rho_cutoff=section_get_rval(xc_section, "density_cutoff"), &
                             drho_cutoff=section_get_rval(xc_section, "gradient_cutoff"), &
                             tau_cutoff=section_get_rval(xc_section, "tau_cutoff"))

      ! Calculate density stuff, for example the gradient of rho, according to the functional needs
      CALL xc_rho_set_update(rho_set, rho_r, rho_g, tau, &
                             xc_functionals_get_needs(xc_fun_sections, lsd, calc_potential, &
                                                      gs_vxc=skip_div_norm), &
                             section_get_ival(xc_section, "XC_GRID%XC_DERIV"), &
                             section_get_ival(xc_section, "XC_GRID%XC_SMOOTH_RHO"), &
                             pw_pool, borrow_rho_r=borrow_rho_r)

      ! Calculate values of the functional on the grid
      CALL xc_functionals_eval(xc_fun_sections, &
                               lsd=lsd, &
                               rho_set=rho_set, &
                               deriv_set=deriv_set, &
                               deriv_order=deriv_order)

      ! apply weights
      IF (ASSOCIATED(weights)) THEN
         pos => deriv_set%derivs
         DO WHILE (cp_sll_xc_deriv_next(pos, el_att=deriv_att))
            deriv_att%deriv_data(:, :, :) = weights%array(:, :, :)*deriv_att%deriv_data(:, :, :)
         END DO
      END IF

      IF (.NOT. my_skip_div_norm) THEN
         CALL divide_by_norm_drho(deriv_set, rho_set, lsd)
      END IF

      CALL timestop(handle)

   END SUBROUTINE xc_rho_set_and_dset_create

! **************************************************************************************************
!> \brief smooths the cutoff on rho with a function smoothderiv_rho that is 0
!>      for rho<rho_cutoff and 1 for rho>rho_cutoff*rho_smooth_cutoff_range:
!>      E= integral e_0*smoothderiv_rho => dE/d...= de/d... * smooth,
!>      dE/drho = de/drho * smooth + e_0 * dsmooth/drho
!> \param pot the potential to smooth
!> \param rho , rhoa,rhob: the value of the density (used to apply the cutoff)
!> \param rhoa ...
!> \param rhob ...
!> \param rho_cutoff the value at whch the cutoff function must go to 0
!> \param rho_smooth_cutoff_range range of the smoothing
!> \param e_0 value of e_0, if given it is assumed that pot is the derivative
!>        wrt. to rho, and needs the dsmooth*e_0 contribution
!> \param e_0_scale_factor ...
!> \author Fawzi Mohamed
! **************************************************************************************************
   SUBROUTINE smooth_cutoff(pot, rho, rhoa, rhob, rho_cutoff, &
                            rho_smooth_cutoff_range, e_0, e_0_scale_factor)
      REAL(KIND=dp), DIMENSION(:, :, :), INTENT(IN), &
         POINTER                                         :: pot, rho, rhoa, rhob
      REAL(KIND=dp), INTENT(IN)                          :: rho_cutoff, rho_smooth_cutoff_range
      REAL(KIND=dp), DIMENSION(:, :, :), OPTIONAL, &
         POINTER                                         :: e_0
      REAL(KIND=dp), INTENT(IN), OPTIONAL                :: e_0_scale_factor

      INTEGER                                            :: i, j, k
      INTEGER, DIMENSION(2, 3)                           :: bo
      REAL(KIND=dp) :: my_e_0_scale_factor, my_rho, my_rho_n, my_rho_n2, rho_smooth_cutoff, &
         rho_smooth_cutoff_2, rho_smooth_cutoff_range_2

      CPASSERT(ASSOCIATED(pot))
      bo(1, :) = LBOUND(pot)
      bo(2, :) = UBOUND(pot)
      my_e_0_scale_factor = 1.0_dp
      IF (PRESENT(e_0_scale_factor)) my_e_0_scale_factor = e_0_scale_factor
      rho_smooth_cutoff = rho_cutoff*rho_smooth_cutoff_range
      rho_smooth_cutoff_2 = (rho_cutoff + rho_smooth_cutoff)/2
      rho_smooth_cutoff_range_2 = rho_smooth_cutoff_2 - rho_cutoff

      IF (rho_smooth_cutoff_range > 0.0_dp) THEN
         IF (PRESENT(e_0)) THEN
            CPASSERT(ASSOCIATED(e_0))
            IF (ASSOCIATED(rho)) THEN
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(bo,e_0,pot,rho,rho_cutoff,rho_smooth_cutoff,rho_smooth_cutoff_2, &
!$OMP                    rho_smooth_cutoff_range_2,my_e_0_scale_factor) &
!$OMP             PRIVATE(k,j,i,my_rho,my_rho_n,my_rho_n2) &
!$OMP             COLLAPSE(3)
               DO k = bo(1, 3), bo(2, 3)
                  DO j = bo(1, 2), bo(2, 2)
                     DO i = bo(1, 1), bo(2, 1)
                        my_rho = rho(i, j, k)
                        IF (my_rho < rho_smooth_cutoff) THEN
                           IF (my_rho < rho_cutoff) THEN
                              pot(i, j, k) = 0.0_dp
                           ELSE IF (my_rho < rho_smooth_cutoff_2) THEN
                              my_rho_n = (my_rho - rho_cutoff)/rho_smooth_cutoff_range_2
                              my_rho_n2 = my_rho_n*my_rho_n
                              pot(i, j, k) = pot(i, j, k)* &
                                             my_rho_n2*(my_rho_n - 0.5_dp*my_rho_n2) + &
                                             my_e_0_scale_factor*e_0(i, j, k)* &
                                             my_rho_n2*(3.0_dp - 2.0_dp*my_rho_n) &
                                             /rho_smooth_cutoff_range_2
                           ELSE
                              my_rho_n = 2.0_dp - (my_rho - rho_cutoff)/rho_smooth_cutoff_range_2
                              my_rho_n2 = my_rho_n*my_rho_n
                              pot(i, j, k) = pot(i, j, k)* &
                                             (1.0_dp - my_rho_n2*(my_rho_n - 0.5_dp*my_rho_n2)) &
                                             + my_e_0_scale_factor*e_0(i, j, k)* &
                                             my_rho_n2*(3.0_dp - 2.0_dp*my_rho_n) &
                                             /rho_smooth_cutoff_range_2
                           END IF
                        END IF
                     END DO
                  END DO
               END DO
!$OMP END PARALLEL DO
            ELSE
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(bo,pot,e_0,rhoa,rhob,rho_cutoff,rho_smooth_cutoff,rho_smooth_cutoff_2, &
!$OMP                    rho_smooth_cutoff_range_2,my_e_0_scale_factor) &
!$OMP             PRIVATE(k,j,i,my_rho,my_rho_n,my_rho_n2) &
!$OMP             COLLAPSE(3)
               DO k = bo(1, 3), bo(2, 3)
                  DO j = bo(1, 2), bo(2, 2)
                     DO i = bo(1, 1), bo(2, 1)
                        my_rho = rhoa(i, j, k) + rhob(i, j, k)
                        IF (my_rho < rho_smooth_cutoff) THEN
                           IF (my_rho < rho_cutoff) THEN
                              pot(i, j, k) = 0.0_dp
                           ELSE IF (my_rho < rho_smooth_cutoff_2) THEN
                              my_rho_n = (my_rho - rho_cutoff)/rho_smooth_cutoff_range_2
                              my_rho_n2 = my_rho_n*my_rho_n
                              pot(i, j, k) = pot(i, j, k)* &
                                             my_rho_n2*(my_rho_n - 0.5_dp*my_rho_n2) + &
                                             my_e_0_scale_factor*e_0(i, j, k)* &
                                             my_rho_n2*(3.0_dp - 2.0_dp*my_rho_n) &
                                             /rho_smooth_cutoff_range_2
                           ELSE
                              my_rho_n = 2.0_dp - (my_rho - rho_cutoff)/rho_smooth_cutoff_range_2
                              my_rho_n2 = my_rho_n*my_rho_n
                              pot(i, j, k) = pot(i, j, k)* &
                                             (1.0_dp - my_rho_n2*(my_rho_n - 0.5_dp*my_rho_n2)) &
                                             + my_e_0_scale_factor*e_0(i, j, k)* &
                                             my_rho_n2*(3.0_dp - 2.0_dp*my_rho_n) &
                                             /rho_smooth_cutoff_range_2
                           END IF
                        END IF
                     END DO
                  END DO
               END DO
!$OMP END PARALLEL DO
            END IF
         ELSE
            IF (ASSOCIATED(rho)) THEN
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(bo,pot,rho_cutoff,rho_smooth_cutoff,rho_smooth_cutoff_2, &
!$OMP                    rho_smooth_cutoff_range_2,rho) &
!$OMP             PRIVATE(k,j,i,my_rho,my_rho_n,my_rho_n2) &
!$OMP             COLLAPSE(3)
               DO k = bo(1, 3), bo(2, 3)
                  DO j = bo(1, 2), bo(2, 2)
                     DO i = bo(1, 1), bo(2, 1)
                        my_rho = rho(i, j, k)
                        IF (my_rho < rho_smooth_cutoff) THEN
                           IF (my_rho < rho_cutoff) THEN
                              pot(i, j, k) = 0.0_dp
                           ELSE IF (my_rho < rho_smooth_cutoff_2) THEN
                              my_rho_n = (my_rho - rho_cutoff)/rho_smooth_cutoff_range_2
                              my_rho_n2 = my_rho_n*my_rho_n
                              pot(i, j, k) = pot(i, j, k)* &
                                             my_rho_n2*(my_rho_n - 0.5_dp*my_rho_n2)
                           ELSE
                              my_rho_n = 2.0_dp - (my_rho - rho_cutoff)/rho_smooth_cutoff_range_2
                              my_rho_n2 = my_rho_n*my_rho_n
                              pot(i, j, k) = pot(i, j, k)* &
                                             (1.0_dp - my_rho_n2*(my_rho_n - 0.5_dp*my_rho_n2))
                           END IF
                        END IF
                     END DO
                  END DO
               END DO
!$OMP END PARALLEL DO
            ELSE
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(bo,pot,rho_cutoff,rho_smooth_cutoff,rho_smooth_cutoff_2, &
!$OMP                    rho_smooth_cutoff_range_2,rhoa,rhob) &
!$OMP             PRIVATE(k,j,i,my_rho,my_rho_n,my_rho_n2) &
!$OMP             COLLAPSE(3)
               DO k = bo(1, 3), bo(2, 3)
                  DO j = bo(1, 2), bo(2, 2)
                     DO i = bo(1, 1), bo(2, 1)
                        my_rho = rhoa(i, j, k) + rhob(i, j, k)
                        IF (my_rho < rho_smooth_cutoff) THEN
                           IF (my_rho < rho_cutoff) THEN
                              pot(i, j, k) = 0.0_dp
                           ELSE IF (my_rho < rho_smooth_cutoff_2) THEN
                              my_rho_n = (my_rho - rho_cutoff)/rho_smooth_cutoff_range_2
                              my_rho_n2 = my_rho_n*my_rho_n
                              pot(i, j, k) = pot(i, j, k)* &
                                             my_rho_n2*(my_rho_n - 0.5_dp*my_rho_n2)
                           ELSE
                              my_rho_n = 2.0_dp - (my_rho - rho_cutoff)/rho_smooth_cutoff_range_2
                              my_rho_n2 = my_rho_n*my_rho_n
                              pot(i, j, k) = pot(i, j, k)* &
                                             (1.0_dp - my_rho_n2*(my_rho_n - 0.5_dp*my_rho_n2))
                           END IF
                        END IF
                     END DO
                  END DO
               END DO
!$OMP END PARALLEL DO
            END IF
         END IF
      END IF
   END SUBROUTINE smooth_cutoff

! **************************************************************************************************
!> \brief ...
!> \param pot ...
!> \param rho ...
!> \param rho_cutoff ...
! **************************************************************************************************
   SUBROUTINE calc_xc_density(pot, rho, rho_cutoff)
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: pot
      TYPE(pw_r3d_rs_type), DIMENSION(:), INTENT(INOUT)  :: rho
      REAL(KIND=dp), INTENT(IN)                          :: rho_cutoff

      INTEGER                                            :: i, j, k, nspins
      INTEGER, DIMENSION(2, 3)                           :: bo
      REAL(KIND=dp)                                      :: eps1, eps2, my_pot, my_rho

      bo(1, :) = LBOUND(pot%array)
      bo(2, :) = UBOUND(pot%array)
      nspins = SIZE(rho)

      eps1 = rho_cutoff*1.E-4_dp
      eps2 = rho_cutoff

      DO k = bo(1, 3), bo(2, 3)
         DO j = bo(1, 2), bo(2, 2)
            DO i = bo(1, 1), bo(2, 1)
               my_pot = pot%array(i, j, k)
               IF (nspins == 2) THEN
                  my_rho = rho(1)%array(i, j, k) + rho(2)%array(i, j, k)
               ELSE
                  my_rho = rho(1)%array(i, j, k)
               END IF
               IF (my_rho > eps1) THEN
                  pot%array(i, j, k) = my_pot/my_rho
               ELSE IF (my_rho < eps2) THEN
                  pot%array(i, j, k) = 0.0_dp
               ELSE
                  pot%array(i, j, k) = MIN(my_pot/my_rho, my_rho**(1._dp/3._dp))
               END IF
            END DO
         END DO
      END DO

   END SUBROUTINE calc_xc_density

! **************************************************************************************************
!> \brief Exchange and Correlation functional calculations
!> \param vxc_rho will contain the v_xc part that depend on rho
!>        (if one of the chosen xc functionals has it it is allocated and you
!>        are responsible for it)
!> \param vxc_tau will contain the kinetic tau part of v_xc
!>        (if one of the chosen xc functionals has it it is allocated and you
!>        are responsible for it)
!> \param exc the xc energy
!> \param rho_r the value of the density in the real space
!> \param rho_g value of the density in the g space (needs to be associated
!>        only for gradient corrections)
!> \param tau value of the kinetic density tau on the grid (can be null,
!>        used only with meta functionals)
!> \param xc_section which functional to calculate, and how to do it
!> \param weights integration weights
!> \param pw_pool the pool for the grids
!> \param compute_virial ...
!> \param virial_xc ...
!> \param exc_r the value of the xc functional in the real space
!> \param exchange_virial_scale spin factors for the gradient virial of separable exchange
!> \par History
!>      JGH (13-Jun-2002): adaptation to new functionals
!>      Fawzi (11.2002): drho_g(1:3)->drho_g
!>      Fawzi (1.2003). lsd version
!>      Fawzi (11.2003): version using the new xc interface
!>      Fawzi (03.2004): fft free for smoothed density and derivs, gga lsd
!>      Fawzi (04.2004): metafunctionals
!>      mguidon (12.2008) : laplace functionals
!> \author fawzi; based LDA version of JGH, based on earlier version of apsi
!> \note
!>      Beware: some really dirty pointer handling!
!>      energy should be kept consistent with xc_exc_calc
! **************************************************************************************************
   SUBROUTINE xc_vxc_pw_create(vxc_rho, vxc_tau, exc, rho_r, rho_g, tau, xc_section, weights, &
                               pw_pool, compute_virial, virial_xc, exc_r, exchange_virial_scale)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: vxc_rho, vxc_tau
      REAL(KIND=dp), INTENT(OUT)                         :: exc
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: tau
      TYPE(section_vals_type), POINTER                   :: xc_section
      TYPE(pw_r3d_rs_type), POINTER                      :: weights
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      LOGICAL                                            :: compute_virial
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(OUT)        :: virial_xc
      TYPE(pw_r3d_rs_type), INTENT(INOUT), OPTIONAL      :: exc_r
      REAL(KIND=dp), DIMENSION(2), INTENT(IN), OPTIONAL  :: exchange_virial_scale

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'xc_vxc_pw_create'
      INTEGER, DIMENSION(2), PARAMETER :: &
         norm_drho_spin_name = [deriv_norm_drhoa, deriv_norm_drhob]

      INTEGER                                            :: deriv_id, handle, idir, ispin, jdir, &
                                                            npoints, nspins, xc_deriv_method_id, &
                                                            xc_rho_smooth_id
      INTEGER, DIMENSION(2, 3)                           :: bo
      LOGICAL :: dealloc_pw_to_deriv, dealloc_pw_to_deriv_a, dealloc_pw_to_deriv_b, &
         dealloc_pw_to_deriv_rho, has_derivs, has_gradient, has_laplace, has_rho, has_tau, lsd, &
         my_skip_div_norm, pair_div, use_fast_path, use_fast_rks, use_fast_uks, use_virial
      LOGICAL, DIMENSION(2)                              :: dealloc_pw_to_deriv_s
      REAL(KIND=dp)                                      :: density_smooth_cut_range, drho_cutoff, &
                                                            rho_cutoff
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER   :: da_1d, db_1d, dt_1d, gxa_1d, gxb_1d, &
                                                            gya_1d, gyb_1d, gza_1d, gzb_1d, na_1d, &
                                                            nb_1d, nt_1d
      REAL(KIND=dp), DIMENSION(2)                        :: virial_scale
      REAL(KIND=dp), DIMENSION(:, :, :), POINTER         :: deriv_data, norm_drho, norm_drho_spin, &
                                                            norm_drhoa, norm_drhob, rho, rhoa, rhob
      TYPE(pw_c1d_gs_type)                               :: tmp_g, vxc_g
      TYPE(pw_grid_type), POINTER                        :: pw_grid
      TYPE(pw_r3d_rs_type)                               :: v_drho_r, virial_pw
      TYPE(pw_r3d_rs_type), DIMENSION(3)                 :: pw_to_deriv, pw_to_deriv_a, &
                                                            pw_to_deriv_b, pw_to_deriv_rho
      TYPE(pw_r3d_rs_type), DIMENSION(3, 2)              :: pw_to_deriv_s
      TYPE(xc_derivative_set_type)                       :: deriv_set
      TYPE(xc_derivative_type), POINTER                  :: deriv_a, deriv_att, deriv_b, deriv_t
      TYPE(xc_rho_set_type)                              :: rho_set

      CALL timeset(routineN, handle)
      NULLIFY (norm_drho_spin, norm_drho, norm_drhoa, norm_drhob, deriv_a, deriv_b, deriv_t)
      dealloc_pw_to_deriv_a = .FALSE.
      dealloc_pw_to_deriv_b = .FALSE.

      pw_grid => rho_r(1)%pw_grid

      CPASSERT(ASSOCIATED(xc_section))
      CPASSERT(ASSOCIATED(pw_pool))
      CPASSERT(.NOT. ASSOCIATED(vxc_rho))
      CPASSERT(.NOT. ASSOCIATED(vxc_tau))
      nspins = SIZE(rho_r)
      lsd = (nspins /= 1)
      IF (lsd) THEN
         CPASSERT(nspins == 2)
      END IF

      use_virial = compute_virial
      virial_xc = 0.0_dp
      ! The ADMM exchange correction is spin separable. Its potential must remain
      ! unscaled for the subsequent derivative of the charge normalization.
      virial_scale = 1.0_dp
      IF (PRESENT(exchange_virial_scale)) virial_scale = exchange_virial_scale

      bo = rho_r(1)%pw_grid%bounds_local
      npoints = MAX(0, bo(2, 1) - bo(1, 1) + 1)* &
                MAX(0, bo(2, 2) - bo(1, 2) + 1)* &
                MAX(0, bo(2, 3) - bo(1, 3) + 1)

      my_skip_div_norm = (.NOT. use_virial) .AND. (.NOT. ASSOCIATED(weights)) .AND. &
                         (.NOT. PRESENT(exchange_virial_scale))

      ! calculate the potential derivatives
      CALL xc_rho_set_and_dset_create(rho_set=rho_set, deriv_set=deriv_set, &
                                      deriv_order=1, rho_r=rho_r, rho_g=rho_g, tau=tau, &
                                      xc_section=xc_section, &
                                      pw_pool=pw_pool, weights=weights, &
                                      calc_potential=.TRUE., borrow_rho_r=.TRUE., &
                                      skip_div_norm=my_skip_div_norm)

      CALL section_vals_val_get(xc_section, "XC_GRID%XC_DERIV", &
                                i_val=xc_deriv_method_id)
      CALL section_vals_val_get(xc_section, "XC_GRID%XC_SMOOTH_RHO", &
                                i_val=xc_rho_smooth_id)
      CALL section_vals_val_get(xc_section, "DENSITY_SMOOTH_CUTOFF_RANGE", &
                                r_val=density_smooth_cut_range)

      CALL xc_rho_set_get(rho_set, rho_cutoff=rho_cutoff, &
                          drho_cutoff=drho_cutoff)

      CALL check_for_derivatives(deriv_set, lsd, has_rho, has_gradient, has_tau, has_laplace)
      ! check for unknown derivatives
      has_derivs = has_rho .OR. has_gradient .OR. has_tau .OR. has_laplace

      ALLOCATE (vxc_rho(nspins))

      CALL xc_rho_set_get(rho_set, rho=rho, rhoa=rhoa, rhob=rhob, &
                          can_return_null=.TRUE.)

      ! recover the vxc arrays
      IF (lsd) THEN
         CALL xc_dset_recover_pw(deriv_set, [deriv_rhoa], vxc_rho(1), pw_grid, pw_pool)
         CALL xc_dset_recover_pw(deriv_set, [deriv_rhob], vxc_rho(2), pw_grid, pw_pool)
      ELSE
         CALL xc_dset_recover_pw(deriv_set, [deriv_rho], vxc_rho(1), pw_grid, pw_pool)
      END IF

      deriv_t => xc_dset_get_derivative(deriv_set, [deriv_norm_drho])
      IF (PRESENT(exchange_virial_scale)) THEN
         CPASSERT(.NOT. has_laplace)
      END IF
      use_fast_rks = .FALSE.
      use_fast_uks = .FALSE.
      IF (my_skip_div_norm) THEN
         CALL xc_rho_set_get(rho_set, norm_drho=norm_drho, norm_drhoa=norm_drhoa, &
                             norm_drhob=norm_drhob, can_return_null=.TRUE.)
         IF (lsd) THEN
            deriv_a => xc_dset_get_derivative(deriv_set, [deriv_norm_drhoa])
            deriv_b => xc_dset_get_derivative(deriv_set, [deriv_norm_drhob])
            use_fast_uks = ASSOCIATED(deriv_a) .AND. ASSOCIATED(deriv_b) .AND. &
                           ASSOCIATED(norm_drhoa) .AND. ASSOCIATED(norm_drhob) .AND. &
                           (.NOT. ASSOCIATED(deriv_t) .OR. ASSOCIATED(norm_drho))
         ELSE
            use_fast_rks = ASSOCIATED(deriv_t) .AND. ASSOCIATED(norm_drho)
         END IF
      END IF
      use_fast_path = use_fast_rks .OR. use_fast_uks
      IF (my_skip_div_norm .AND. .NOT. use_fast_path) THEN
         CALL divide_by_norm_drho(deriv_set, rho_set, lsd)
      END IF

      IF (use_fast_path) THEN
         IF (use_fast_rks) THEN
            CALL xc_rho_set_recover_pw(rho_set, pw_grid, pw_pool, dealloc_pw_to_deriv_a, drho=pw_to_deriv_a)
            IF (npoints > 0) THEN
               dt_1d(1:npoints) => deriv_t%deriv_data
               nt_1d(1:npoints) => rho_set%norm_drho
               gxa_1d(1:npoints) => pw_to_deriv_a(1)%array
               gya_1d(1:npoints) => pw_to_deriv_a(2)%array
               gza_1d(1:npoints) => pw_to_deriv_a(3)%array
               CALL xc_post_scale_rks_1d(npoints, drho_cutoff, dt_1d, nt_1d, gxa_1d, gya_1d, gza_1d)
               NULLIFY (dt_1d, nt_1d, gxa_1d, gya_1d, gza_1d)
            END IF
            CALL pw_pool%give_back_cr3d(deriv_t%deriv_data)
            IF (rho_set%owns%norm_drho) THEN
               CALL pw_pool%give_back_cr3d(rho_set%norm_drho)
               rho_set%owns%norm_drho = .FALSE.
            END IF
            NULLIFY (norm_drho)
         ELSE
            CALL xc_rho_set_recover_pw(rho_set, pw_grid, pw_pool, dealloc_pw_to_deriv_a, drhoa=pw_to_deriv_a)
            CALL xc_rho_set_recover_pw(rho_set, pw_grid, pw_pool, dealloc_pw_to_deriv_b, drhob=pw_to_deriv_b)
            IF (npoints > 0) THEN
               da_1d(1:npoints) => deriv_a%deriv_data
               na_1d(1:npoints) => rho_set%norm_drhoa
               db_1d(1:npoints) => deriv_b%deriv_data
               nb_1d(1:npoints) => rho_set%norm_drhob
               gxa_1d(1:npoints) => pw_to_deriv_a(1)%array
               gya_1d(1:npoints) => pw_to_deriv_a(2)%array
               gza_1d(1:npoints) => pw_to_deriv_a(3)%array
               gxb_1d(1:npoints) => pw_to_deriv_b(1)%array
               gyb_1d(1:npoints) => pw_to_deriv_b(2)%array
               gzb_1d(1:npoints) => pw_to_deriv_b(3)%array
               IF (ASSOCIATED(deriv_t)) THEN
                  dt_1d(1:npoints) => deriv_t%deriv_data
                  nt_1d(1:npoints) => rho_set%norm_drho
                  CALL xc_post_scale_uks_1d(npoints, drho_cutoff, da_1d, na_1d, db_1d, nb_1d, &
                                            gxa_1d, gya_1d, gza_1d, gxb_1d, gyb_1d, gzb_1d, &
                                            dt=dt_1d, nt=nt_1d)
                  NULLIFY (dt_1d, nt_1d)
               ELSE
                  CALL xc_post_scale_uks_1d(npoints, drho_cutoff, da_1d, na_1d, db_1d, nb_1d, &
                                            gxa_1d, gya_1d, gza_1d, gxb_1d, gyb_1d, gzb_1d)
               END IF
               NULLIFY (da_1d, na_1d, db_1d, nb_1d, gxa_1d, gya_1d, gza_1d, gxb_1d, gyb_1d, gzb_1d)
            END IF
            CALL pw_pool%give_back_cr3d(deriv_a%deriv_data)
            CALL pw_pool%give_back_cr3d(deriv_b%deriv_data)
            IF (ASSOCIATED(deriv_t)) THEN
               CALL pw_pool%give_back_cr3d(deriv_t%deriv_data)
            END IF
            IF (ASSOCIATED(rho_set%norm_drho) .AND. rho_set%owns%norm_drho) THEN
               CALL pw_pool%give_back_cr3d(rho_set%norm_drho)
               rho_set%owns%norm_drho = .FALSE.
            END IF
            IF (rho_set%owns%norm_drho_spin) THEN
               CALL pw_pool%give_back_cr3d(rho_set%norm_drhoa)
               CALL pw_pool%give_back_cr3d(rho_set%norm_drhob)
               rho_set%owns%norm_drho_spin = .FALSE.
            END IF
            NULLIFY (norm_drho, norm_drhoa, norm_drhob)
         END IF
      ELSE
         deriv_att => deriv_t
         IF (ASSOCIATED(deriv_att)) THEN
            CALL xc_derivative_get(deriv_att, deriv_data=deriv_data)

            CALL xc_rho_set_get(rho_set, norm_drho=norm_drho, &
                                rho_cutoff=rho_cutoff, &
                                drho_cutoff=drho_cutoff, &
                                can_return_null=.TRUE.)
            CALL xc_rho_set_recover_pw(rho_set, pw_grid, pw_pool, dealloc_pw_to_deriv_rho, drho=pw_to_deriv_rho)

            CPASSERT(ASSOCIATED(deriv_data))
            ! PBE allocates the total-gradient derivative even when correlation is disabled.
            IF (PRESENT(exchange_virial_scale) .AND. lsd) THEN
               CPASSERT(ALL(deriv_data == 0.0_dp))
            END IF
            IF (use_virial) THEN
               CALL pw_pool%create_pw(virial_pw)
               CALL pw_zero(virial_pw)
               DO idir = 1, 3
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(virial_pw,pw_to_deriv_rho,deriv_data,idir)
                  virial_pw%array(:, :, :) = pw_to_deriv_rho(idir)%array(:, :, :)*deriv_data(:, :, :)
!$OMP END PARALLEL WORKSHARE
                  DO jdir = 1, idir
                     virial_xc(idir, jdir) = -pw_grid%dvol* &
                                             accurate_dot_product(virial_pw%array(:, :, :), &
                                                                  pw_to_deriv_rho(jdir)%array(:, :, :))
                     virial_xc(jdir, idir) = virial_xc(idir, jdir)
                  END DO
               END DO
               IF (.NOT. lsd) virial_xc = virial_scale(1)*virial_xc
               CALL pw_pool%give_back_pw(virial_pw)
            END IF ! use_virial
            DO idir = 1, 3
               CPASSERT(ASSOCIATED(pw_to_deriv_rho(idir)%array))
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_data,pw_to_deriv_rho,idir)
               pw_to_deriv_rho(idir)%array(:, :, :) = pw_to_deriv_rho(idir)%array(:, :, :)*deriv_data(:, :, :)
!$OMP END PARALLEL WORKSHARE
            END DO

            ! Deallocate pw to save memory
            CALL pw_pool%give_back_cr3d(deriv_att%deriv_data)

         END IF
      END IF

      IF ((has_gradient .AND. xc_requires_tmp_g(xc_deriv_method_id)) .OR. pw_grid%spherical) THEN
         CALL pw_pool%create_pw(vxc_g)
         IF (.NOT. pw_grid%spherical) THEN
            CALL pw_pool%create_pw(tmp_g)
         END IF
      END IF

      pair_div = .FALSE.
      IF (lsd) THEN
         pair_div = has_gradient .AND. (.NOT. has_laplace) .AND. &
                    (xc_deriv_method_id == xc_deriv_pw) .AND. &
                    (xc_rho_smooth_id == xc_rho_no_smooth) .AND. &
                    xc_pw_can_spin_pair(pw_grid) .AND. &
                    ASSOCIATED(vxc_g%pw_grid) .AND. &
                    ASSOCIATED(tmp_g%pw_grid, vxc_g%pw_grid) .AND. &
                    ASSOCIATED(vxc_rho(1)%pw_grid, pw_grid) .AND. &
                    ASSOCIATED(vxc_rho(2)%pw_grid, pw_grid)
      END IF

      IF (pair_div) THEN
         IF (use_fast_path) THEN
            CALL xc_pw_divergence_spin_paired(pw_to_deriv_a, pw_to_deriv_b, .TRUE., .TRUE., &
                                              tmp_g, vxc_g, pw_pool, vxc_rho(1), vxc_rho(2))
            IF (dealloc_pw_to_deriv_a) THEN
               DO idir = 1, 3
                  CALL pw_pool%give_back_pw(pw_to_deriv_a(idir))
               END DO
            END IF
            IF (dealloc_pw_to_deriv_b) THEN
               DO idir = 1, 3
                  CALL pw_pool%give_back_pw(pw_to_deriv_b(idir))
               END DO
            END IF
         ELSE
            DO ispin = 1, 2
               dealloc_pw_to_deriv_s(ispin) = .FALSE.
               IF (ispin == 1) THEN
                  CALL xc_rho_set_get(rho_set, norm_drhoa=norm_drho_spin, &
                                      can_return_null=.TRUE.)
                  IF (ASSOCIATED(norm_drho_spin)) CALL xc_rho_set_recover_pw( &
                     rho_set, pw_grid, pw_pool, dealloc_pw_to_deriv_s(1), drhoa=pw_to_deriv_s(:, 1))
               ELSE
                  CALL xc_rho_set_get(rho_set, norm_drhob=norm_drho_spin, &
                                      can_return_null=.TRUE.)
                  IF (ASSOCIATED(norm_drho_spin)) CALL xc_rho_set_recover_pw( &
                     rho_set, pw_grid, pw_pool, dealloc_pw_to_deriv_s(2), drhob=pw_to_deriv_s(:, 2))
               END IF

               deriv_att => xc_dset_get_derivative(deriv_set, [norm_drho_spin_name(ispin)])
               IF (ASSOCIATED(deriv_att)) THEN
                  CALL xc_derivative_get(deriv_att, deriv_data=deriv_data)

                  IF (use_virial) THEN
                     CALL pw_pool%create_pw(virial_pw)
                     CALL pw_zero(virial_pw)
                     DO idir = 1, 3
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_data,pw_to_deriv_s,virial_pw,idir,ispin)
                        virial_pw%array(:, :, :) = pw_to_deriv_s(idir, ispin)%array(:, :, :)*deriv_data(:, :, :)
!$OMP END PARALLEL WORKSHARE
                        DO jdir = 1, idir
                           virial_xc(idir, jdir) = virial_xc(idir, jdir) - virial_scale(ispin)*pw_grid%dvol* &
                                                   accurate_dot_product(virial_pw%array(:, :, :), &
                                                                        pw_to_deriv_s(jdir, ispin)%array(:, :, :))
                           virial_xc(jdir, idir) = virial_xc(idir, jdir)
                        END DO
                     END DO
                     CALL pw_pool%give_back_pw(virial_pw)
                  END IF

                  DO idir = 1, 3
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_data,idir,ispin,pw_to_deriv_s)
                     pw_to_deriv_s(idir, ispin)%array(:, :, :) = deriv_data(:, :, :)* &
                                                                 pw_to_deriv_s(idir, ispin)%array(:, :, :)
!$OMP END PARALLEL WORKSHARE
                  END DO
               END IF

               IF (ASSOCIATED(pw_to_deriv_rho(1)%array)) THEN
                  IF (.NOT. ASSOCIATED(pw_to_deriv_s(1, ispin)%array)) THEN
                     pw_to_deriv_s(:, ispin) = pw_to_deriv_rho
                     dealloc_pw_to_deriv_s(ispin) = .FALSE.
                  ELSE
                     DO idir = 1, 3
                        CALL pw_axpy(pw_to_deriv_rho(idir), pw_to_deriv_s(idir, ispin))
                     END DO
                  END IF
               END IF
            END DO

            IF (ASSOCIATED(pw_to_deriv_s(1, 1)%array) .AND. ASSOCIATED(pw_to_deriv_s(1, 2)%array)) THEN
               CALL xc_pw_divergence_spin_paired(pw_to_deriv_s(:, 1), pw_to_deriv_s(:, 2), &
                                                 .FALSE., .FALSE., tmp_g, vxc_g, pw_pool, &
                                                 vxc_rho(1), vxc_rho(2))
            ELSE
               DO ispin = 1, 2
                  IF (ASSOCIATED(pw_to_deriv_s(1, ispin)%array)) THEN
                     DO idir = 1, 3
                        CALL pw_scale(pw_to_deriv_s(idir, ispin), -1.0_dp)
                     END DO
                     CALL xc_pw_divergence(xc_deriv_method_id, pw_to_deriv_s(:, ispin), tmp_g, &
                                           vxc_g, vxc_rho(ispin))
                  END IF
               END DO
            END IF

            DO ispin = 1, 2
               IF (dealloc_pw_to_deriv_s(ispin)) THEN
                  DO idir = 1, 3
                     CALL pw_pool%give_back_pw(pw_to_deriv_s(idir, ispin))
                  END DO
               END IF
            END DO
            IF (ASSOCIATED(pw_to_deriv_rho(1)%array) .AND. dealloc_pw_to_deriv_rho) THEN
               DO idir = 1, 3
                  CALL pw_pool%give_back_pw(pw_to_deriv_rho(idir))
               END DO
            END IF
         END IF

         DO ispin = 1, 2
            CALL smooth_cutoff(pot=vxc_rho(ispin)%array, rho=rho, rhoa=rhoa, rhob=rhob, &
                               rho_cutoff=rho_cutoff*density_smooth_cut_range, &
                               rho_smooth_cutoff_range=density_smooth_cut_range)
         END DO
      ELSE
         DO ispin = 1, nspins
            IF (use_fast_path) THEN
               IF (ispin == 1) THEN
                  CALL xc_pw_divergence(xc_deriv_method_id, pw_to_deriv_a, tmp_g, vxc_g, vxc_rho(1))
                  IF (dealloc_pw_to_deriv_a) THEN
                     DO idir = 1, 3
                        CALL pw_pool%give_back_pw(pw_to_deriv_a(idir))
                     END DO
                  END IF
               ELSE
                  CALL xc_pw_divergence(xc_deriv_method_id, pw_to_deriv_b, tmp_g, vxc_g, vxc_rho(2))
                  IF (dealloc_pw_to_deriv_b) THEN
                     DO idir = 1, 3
                        CALL pw_pool%give_back_pw(pw_to_deriv_b(idir))
                     END DO
                  END IF
               END IF
            ELSE
               IF (lsd) THEN
                  IF (ispin == 1) THEN
                     CALL xc_rho_set_get(rho_set, norm_drhoa=norm_drho_spin, &
                                         can_return_null=.TRUE.)
                     IF (ASSOCIATED(norm_drho_spin)) CALL xc_rho_set_recover_pw( &
                        rho_set, pw_grid, pw_pool, dealloc_pw_to_deriv, drhoa=pw_to_deriv)
                  ELSE
                     CALL xc_rho_set_get(rho_set, norm_drhob=norm_drho_spin, &
                                         can_return_null=.TRUE.)
                     IF (ASSOCIATED(norm_drho_spin)) CALL xc_rho_set_recover_pw( &
                        rho_set, pw_grid, pw_pool, dealloc_pw_to_deriv, drhob=pw_to_deriv)
                  END IF

                  deriv_att => xc_dset_get_derivative(deriv_set, [norm_drho_spin_name(ispin)])
                  IF (ASSOCIATED(deriv_att)) THEN
                     CPASSERT(lsd)
                     CALL xc_derivative_get(deriv_att, deriv_data=deriv_data)

                     IF (use_virial) THEN
                        CALL pw_pool%create_pw(virial_pw)
                        CALL pw_zero(virial_pw)
                        DO idir = 1, 3
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_data,pw_to_deriv,virial_pw,idir)
                           virial_pw%array(:, :, :) = pw_to_deriv(idir)%array(:, :, :)*deriv_data(:, :, :)
!$OMP END PARALLEL WORKSHARE
                           DO jdir = 1, idir
                              virial_xc(idir, jdir) = virial_xc(idir, jdir) - virial_scale(ispin)*pw_grid%dvol* &
                                                      accurate_dot_product(virial_pw%array(:, :, :), &
                                                                           pw_to_deriv(jdir)%array(:, :, :))
                              virial_xc(jdir, idir) = virial_xc(idir, jdir)
                           END DO
                        END DO
                        CALL pw_pool%give_back_pw(virial_pw)
                     END IF ! use_virial

                     DO idir = 1, 3
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_data,idir,pw_to_deriv)
                        pw_to_deriv(idir)%array(:, :, :) = deriv_data(:, :, :)*pw_to_deriv(idir)%array(:, :, :)
!$OMP END PARALLEL WORKSHARE
                     END DO
                  END IF ! deriv_att

               END IF ! LSD

               IF (ASSOCIATED(pw_to_deriv_rho(1)%array)) THEN
                  IF (.NOT. ASSOCIATED(pw_to_deriv(1)%array)) THEN
                     pw_to_deriv = pw_to_deriv_rho
                     dealloc_pw_to_deriv = ((.NOT. lsd) .OR. (ispin == 2))
                     dealloc_pw_to_deriv = dealloc_pw_to_deriv .AND. dealloc_pw_to_deriv_rho
                  ELSE
                     ! This branch is called in case of open-shell systems
                     ! Add the contributions from norm_drho and norm_drho_spin
                     DO idir = 1, 3
                        CALL pw_axpy(pw_to_deriv_rho(idir), pw_to_deriv(idir))
                        IF (ispin == 2) THEN
                           IF (dealloc_pw_to_deriv_rho) THEN
                              CALL pw_pool%give_back_pw(pw_to_deriv_rho(idir))
                           END IF
                        END IF
                     END DO
                  END IF
               END IF

               IF (ASSOCIATED(pw_to_deriv(1)%array)) THEN
                  DO idir = 1, 3
                     CALL pw_scale(pw_to_deriv(idir), -1.0_dp)
                  END DO

                  CALL xc_pw_divergence(xc_deriv_method_id, pw_to_deriv, tmp_g, vxc_g, vxc_rho(ispin))

                  IF (dealloc_pw_to_deriv) THEN
                     DO idir = 1, 3
                        CALL pw_pool%give_back_pw(pw_to_deriv(idir))
                     END DO
                  END IF
               END IF
            END IF

            ! Add laplace part to vxc_rho
            IF (has_laplace) THEN
               IF (lsd) THEN
                  IF (ispin == 1) THEN
                     deriv_id = deriv_laplace_rhoa
                  ELSE
                     deriv_id = deriv_laplace_rhob
                  END IF
               ELSE
                  deriv_id = deriv_laplace_rho
               END IF

               CALL xc_dset_recover_pw(deriv_set, [deriv_id], pw_to_deriv(1), pw_grid)

               IF (use_virial) CALL virial_laplace(rho_r(ispin), pw_pool, virial_xc, &
                                                   pw_to_deriv(1)%array)

               CALL xc_pw_laplace(pw_to_deriv(1), pw_pool, xc_deriv_method_id)

               CALL pw_axpy(pw_to_deriv(1), vxc_rho(ispin))

               CALL pw_pool%give_back_pw(pw_to_deriv(1))
            END IF

            IF (pw_grid%spherical) THEN
               ! filter vxc
               CALL pw_transfer(vxc_rho(ispin), vxc_g)
               CALL pw_transfer(vxc_g, vxc_rho(ispin))
            END IF
            CALL smooth_cutoff(pot=vxc_rho(ispin)%array, rho=rho, rhoa=rhoa, rhob=rhob, &
                               rho_cutoff=rho_cutoff*density_smooth_cut_range, &
                               rho_smooth_cutoff_range=density_smooth_cut_range)

            IF (xc_rho_smooth_id /= xc_rho_no_smooth) THEN
               v_drho_r = vxc_rho(ispin)
               CALL pw_pool%create_pw(vxc_rho(ispin))
               CALL xc_pw_smooth(v_drho_r, vxc_rho(ispin), xc_rho_smooth_id)
               CALL pw_pool%give_back_pw(v_drho_r)
            END IF
         END DO
      END IF

      CALL pw_pool%give_back_pw(vxc_g)
      CALL pw_pool%give_back_pw(tmp_g)

      ! 0-deriv -> value of exc
      ! this has to be kept consistent with xc_exc_calc
      IF (has_derivs) THEN
         CALL xc_dset_recover_pw(deriv_set, [INTEGER::], v_drho_r, pw_grid)

         CALL smooth_cutoff(pot=v_drho_r%array, rho=rho, rhoa=rhoa, rhob=rhob, &
                            rho_cutoff=rho_cutoff, &
                            rho_smooth_cutoff_range=density_smooth_cut_range)

         exc = pw_integrate_function(v_drho_r)
         !
         ! return the xc functional value at the grid points
         !
         IF (PRESENT(exc_r)) THEN
            exc_r = v_drho_r
         ELSE
            CALL v_drho_r%release()
         END IF
      ELSE
         exc = 0.0_dp
      END IF

      CALL xc_rho_set_release(rho_set, pw_pool=pw_pool)

      ! tau part
      IF (has_tau) THEN
         ALLOCATE (vxc_tau(nspins))
         IF (lsd) THEN
            CALL xc_dset_recover_pw(deriv_set, [deriv_tau_a], vxc_tau(1), pw_grid)
            CALL xc_dset_recover_pw(deriv_set, [deriv_tau_b], vxc_tau(2), pw_grid)
         ELSE
            CALL xc_dset_recover_pw(deriv_set, [deriv_tau], vxc_tau(1), pw_grid)
         END IF
         DO ispin = 1, nspins
            CPASSERT(ASSOCIATED(vxc_tau(ispin)%array))
         END DO
      END IF
      CALL xc_dset_release(deriv_set)

      CALL timestop(handle)

   END SUBROUTINE xc_vxc_pw_create

! **************************************************************************************************
!> \brief Fuses RKS norm_drho division, gradient scaling, and negation in one 1D OpenMP pass.
!> \param npoints number of local grid points
!> \param drho_cutoff lower bound for the gradient norm denominator
!> \param dt derivative with respect to norm_drho
!> \param nt norm of the density gradient
!> \param gx x component of the density gradient, overwritten with the scaled vector
!> \param gy y component of the density gradient, overwritten with the scaled vector
!> \param gz z component of the density gradient, overwritten with the scaled vector
! **************************************************************************************************
   SUBROUTINE xc_post_scale_rks_1d(npoints, drho_cutoff, dt, nt, gx, gy, gz)
      INTEGER, INTENT(IN)                                :: npoints
      REAL(KIND=dp), INTENT(IN)                          :: drho_cutoff
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(IN)                                      :: dt, nt
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(INOUT)                                   :: gx, gy, gz

      INTEGER                                            :: i
      REAL(KIND=dp)                                      :: ft

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(npoints,drho_cutoff,dt,nt,gx,gy,gz) PRIVATE(i,ft) SCHEDULE(STATIC)
      DO i = 1, npoints
         ft = -(dt(i)/MAX(nt(i), drho_cutoff))
         gx(i) = ft*gx(i)
         gy(i) = ft*gy(i)
         gz(i) = ft*gz(i)
      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE xc_post_scale_rks_1d

! **************************************************************************************************
!> \brief Fuses UKS norm_drho* division, cross-spin combination, scaling, and negation in place.
!> \param npoints number of local grid points
!> \param drho_cutoff lower bound for the gradient norm denominators
!> \param da derivative with respect to norm_drhoa
!> \param na norm of the alpha density gradient
!> \param db derivative with respect to norm_drhob
!> \param nb norm of the beta density gradient
!> \param gxa x component of the alpha gradient, overwritten in place
!> \param gya y component of the alpha gradient, overwritten in place
!> \param gza z component of the alpha gradient, overwritten in place
!> \param gxb x component of the beta gradient, overwritten in place
!> \param gyb y component of the beta gradient, overwritten in place
!> \param gzb z component of the beta gradient, overwritten in place
!> \param dt optional derivative with respect to total norm_drho
!> \param nt optional norm of the total density gradient
! **************************************************************************************************
   SUBROUTINE xc_post_scale_uks_1d(npoints, drho_cutoff, da, na, db, nb, gxa, gya, gza, &
                                   gxb, gyb, gzb, dt, nt)
      INTEGER, INTENT(IN)                                :: npoints
      REAL(KIND=dp), INTENT(IN)                          :: drho_cutoff
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(IN)                                      :: da, na, db, nb
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(INOUT)                                   :: gxa, gya, gza, gxb, gyb, gzb
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(IN), OPTIONAL                            :: dt, nt

      INTEGER                                            :: i
      REAL(KIND=dp)                                      :: ax, ay, az, bx, by, bz, fa, fb, ft

      CPASSERT(PRESENT(dt) .EQV. PRESENT(nt))

      IF (PRESENT(dt)) THEN
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(npoints,drho_cutoff,da,na,db,nb,dt,nt,gxa,gya,gza,gxb,gyb,gzb) &
!$OMP             PRIVATE(i,ax,ay,az,bx,by,bz,fa,fb,ft) SCHEDULE(STATIC)
         DO i = 1, npoints
            fa = -(da(i)/MAX(na(i), drho_cutoff))
            fb = -(db(i)/MAX(nb(i), drho_cutoff))
            ft = -(dt(i)/MAX(nt(i), drho_cutoff))
            ax = gxa(i)
            bx = gxb(i)
            gxa(i) = fa*ax + ft*(ax + bx)
            gxb(i) = fb*bx + ft*(ax + bx)
            ay = gya(i)
            by = gyb(i)
            gya(i) = fa*ay + ft*(ay + by)
            gyb(i) = fb*by + ft*(ay + by)
            az = gza(i)
            bz = gzb(i)
            gza(i) = fa*az + ft*(az + bz)
            gzb(i) = fb*bz + ft*(az + bz)
         END DO
!$OMP END PARALLEL DO
      ELSE
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(npoints,drho_cutoff,da,na,db,nb,gxa,gya,gza,gxb,gyb,gzb) &
!$OMP             PRIVATE(i,fa,fb) SCHEDULE(STATIC)
         DO i = 1, npoints
            fa = -(da(i)/MAX(na(i), drho_cutoff))
            fb = -(db(i)/MAX(nb(i), drho_cutoff))
            gxa(i) = fa*gxa(i)
            gxb(i) = fb*gxb(i)
            gya(i) = fa*gya(i)
            gyb(i) = fb*gyb(i)
            gza(i) = fa*gza(i)
            gzb(i) = fb*gzb(i)
         END DO
!$OMP END PARALLEL DO
      END IF

   END SUBROUTINE xc_post_scale_uks_1d

! **************************************************************************************************
!> \brief calculates just the exchange and correlation energy
!>      (no vxc)
!> \param rho_r      realspace density on the grid
!> \param rho_g      g-space density on the grid
!> \param tau        kinetic energy density on the grid
!> \param xc_section XC parameters
!> \param weights    Integration weights
!> \param pw_pool    pool of plain-wave grids
!> \return the XC energy
!> \par History
!>      11.2003 created [fawzi]
!> \author fawzi
!> \note
!>      has to be kept consistent with xc_vxc_pw_create
! **************************************************************************************************
   FUNCTION xc_exc_calc(rho_r, rho_g, tau, xc_section, weights, pw_pool) &
      RESULT(exc)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: tau
      TYPE(section_vals_type), POINTER                   :: xc_section
      TYPE(pw_r3d_rs_type), POINTER                      :: weights
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      REAL(KIND=dp)                                      :: exc

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'xc_exc_calc'

      INTEGER                                            :: handle
      REAL(dp)                                           :: density_smooth_cut_range, rho_cutoff
      REAL(dp), DIMENSION(:, :, :), POINTER              :: e_0
      TYPE(xc_derivative_set_type)                       :: deriv_set
      TYPE(xc_derivative_type), POINTER                  :: deriv
      TYPE(xc_rho_set_type)                              :: rho_set

      CALL timeset(routineN, handle)

      NULLIFY (deriv, e_0)
      exc = 0.0_dp

      ! this has to be consistent with what is done in xc_vxc_pw_create
      CALL xc_rho_set_and_dset_create(rho_set=rho_set, &
                                      deriv_set=deriv_set, deriv_order=0, &
                                      rho_r=rho_r, rho_g=rho_g, tau=tau, xc_section=xc_section, &
                                      pw_pool=pw_pool, weights=weights, &
                                      calc_potential=.FALSE.)
      deriv => xc_dset_get_derivative(deriv_set, [INTEGER::])

      IF (ASSOCIATED(deriv)) THEN
         CALL xc_derivative_get(deriv, deriv_data=e_0)

         CALL section_vals_val_get(xc_section, "DENSITY_CUTOFF", &
                                   r_val=rho_cutoff)
         CALL section_vals_val_get(xc_section, "DENSITY_SMOOTH_CUTOFF_RANGE", &
                                   r_val=density_smooth_cut_range)
         CALL smooth_cutoff(pot=e_0, rho=rho_set%rho, &
                            rhoa=rho_set%rhoa, rhob=rho_set%rhob, &
                            rho_cutoff=rho_cutoff, &
                            rho_smooth_cutoff_range=density_smooth_cut_range)

         exc = accurate_sum(e_0)*rho_r(1)%pw_grid%dvol
         IF (rho_r(1)%pw_grid%para%mode == PW_MODE_DISTRIBUTED) THEN
            CALL rho_r(1)%pw_grid%para%group%sum(exc)
         END IF

         CALL xc_rho_set_release(rho_set, pw_pool=pw_pool)
         CALL xc_dset_release(deriv_set)
      END IF

      CALL timestop(handle)

   END FUNCTION xc_exc_calc

! **************************************************************************************************
!> \brief calculates just the exchange and correlation energy density
!> \param rho_r      realspace density on the grid
!> \param rho_g      g-space density on the grid
!> \param tau        kinetic energy density on the grid
!> \param xc_section XC parameters
!> \param weights    Integration weights
!> \param pw_pool    pool of plain-wave grids
!> \param exc        xc energy density
!> \author JGH
! **************************************************************************************************
   SUBROUTINE xc_exc_pw_create(rho_r, rho_g, tau, xc_section, weights, pw_pool, exc)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: tau
      TYPE(section_vals_type), POINTER                   :: xc_section
      TYPE(pw_r3d_rs_type), POINTER                      :: weights
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      TYPE(pw_r3d_rs_type)                               :: exc

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'xc_exc_pw_create'

      INTEGER                                            :: handle
      REAL(dp)                                           :: density_smooth_cut_range, rho_cutoff
      REAL(dp), DIMENSION(:, :, :), POINTER              :: e_0
      TYPE(xc_derivative_set_type)                       :: deriv_set
      TYPE(xc_derivative_type), POINTER                  :: deriv
      TYPE(xc_rho_set_type)                              :: rho_set

      CALL timeset(routineN, handle)

      NULLIFY (deriv, e_0)

      CALL xc_rho_set_and_dset_create(rho_set=rho_set, &
                                      deriv_set=deriv_set, deriv_order=0, &
                                      rho_r=rho_r, rho_g=rho_g, tau=tau, xc_section=xc_section, &
                                      pw_pool=pw_pool, weights=weights, &
                                      calc_potential=.FALSE.)
      deriv => xc_dset_get_derivative(deriv_set, [INTEGER::])

      IF (ASSOCIATED(deriv)) THEN
         CALL xc_derivative_get(deriv, deriv_data=e_0)

         CALL section_vals_val_get(xc_section, "DENSITY_CUTOFF", &
                                   r_val=rho_cutoff)
         CALL section_vals_val_get(xc_section, "DENSITY_SMOOTH_CUTOFF_RANGE", &
                                   r_val=density_smooth_cut_range)
         CALL smooth_cutoff(pot=e_0, rho=rho_set%rho, &
                            rhoa=rho_set%rhoa, rhob=rho_set%rhob, &
                            rho_cutoff=rho_cutoff, &
                            rho_smooth_cutoff_range=density_smooth_cut_range)

         exc%array = e_0

         CALL xc_rho_set_release(rho_set, pw_pool=pw_pool)
         CALL xc_dset_release(deriv_set)
      END IF

      CALL timestop(handle)

   END SUBROUTINE xc_exc_pw_create

! **************************************************************************************************
!> \brief allocates grids using pw_pool (if associated) or with bounds
!> \param pw ...
!> \param pw_pool ...
!> \param bo ...
! **************************************************************************************************
   SUBROUTINE allocate_pw(pw, pw_pool, bo)
      TYPE(pw_r3d_rs_type), INTENT(OUT)                  :: pw
      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      INTEGER, DIMENSION(2, 3), INTENT(IN)               :: bo

      IF (ASSOCIATED(pw_pool)) THEN
         CALL pw_pool%create_pw(pw)
         CALL pw_zero(pw)
      ELSE
         ALLOCATE (pw%array(bo(1, 1):bo(2, 1), bo(1, 2):bo(2, 2), bo(1, 3):bo(2, 3)))
         pw%array = 0.0_dp
      END IF

   END SUBROUTINE allocate_pw

! **************************************************************************************************
!> \brief deallocates grid allocated with allocate_pw
!> \param pw ...
!> \param pw_pool ...
! **************************************************************************************************
   SUBROUTINE deallocate_pw(pw, pw_pool)
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: pw
      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool

      IF (ASSOCIATED(pw_pool)) THEN
         CALL pw_pool%give_back_pw(pw)
      ELSE
         CALL pw%release()
      END IF

   END SUBROUTINE deallocate_pw

! **************************************************************************************************
!> \brief ...
!> \param rho_r ...
!> \param pw_pool ...
!> \param virial_xc ...
!> \param deriv_data ...
! **************************************************************************************************
   SUBROUTINE virial_laplace(rho_r, pw_pool, virial_xc, deriv_data)
      TYPE(pw_r3d_rs_type), TARGET                       :: rho_r
      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(INOUT)      :: virial_xc
      REAL(KIND=dp), DIMENSION(:, :, :), INTENT(IN)      :: deriv_data

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'virial_laplace'

      INTEGER                                            :: handle, idir, jdir
      INTEGER, DIMENSION(3)                              :: my_deriv
      TYPE(pw_c1d_gs_type), POINTER                      :: rho_g, tmp_g
      TYPE(pw_r3d_rs_type), POINTER                      :: virial_pw

      CALL timeset(routineN, handle)

      NULLIFY (virial_pw, tmp_g, rho_g)
      ALLOCATE (virial_pw, tmp_g, rho_g)
      CALL pw_pool%create_pw(virial_pw)
      CALL pw_pool%create_pw(tmp_g)
      CALL pw_pool%create_pw(rho_g)
      CALL pw_zero(virial_pw)
      CALL pw_transfer(rho_r, rho_g)
      DO idir = 1, 3
         DO jdir = idir, 3
            CALL pw_copy(rho_g, tmp_g)

            my_deriv = 0
            my_deriv(idir) = 1
            my_deriv(jdir) = my_deriv(jdir) + 1

            CALL pw_derive(tmp_g, my_deriv)
            CALL pw_transfer(tmp_g, virial_pw)
            virial_xc(idir, jdir) = virial_xc(idir, jdir) - 2.0_dp*virial_pw%pw_grid%dvol* &
                                    accurate_dot_product(virial_pw%array(:, :, :), &
                                                         deriv_data(:, :, :))
            virial_xc(jdir, idir) = virial_xc(idir, jdir)
         END DO
      END DO
      CALL pw_pool%give_back_pw(virial_pw)
      CALL pw_pool%give_back_pw(tmp_g)
      CALL pw_pool%give_back_pw(rho_g)
      DEALLOCATE (virial_pw, tmp_g, rho_g)

      CALL timestop(handle)

   END SUBROUTINE virial_laplace

! **************************************************************************************************
!> \brief Prepare objects for the calculation of the 2nd derivatives of the density functional.
!>      The calculation must then be performed with xc_calc_2nd_deriv.
!> \param deriv_set object containing the XC derivatives (out)
!> \param rho_set object that will contain the density at which the
!>        derivatives were calculated
!> \param rho_r the place where you evaluate the derivative
!> \param pw_pool the pool for the grids
!> \param weights integration weights
!> \param xc_section which functional should be used and how to calculate it
!> \param tau_r kinetic energy density in real space
! **************************************************************************************************
   SUBROUTINE xc_prep_2nd_deriv(deriv_set, &
                                rho_set, rho_r, pw_pool, weights, xc_section, tau_r)

      TYPE(xc_derivative_set_type)                       :: deriv_set
      TYPE(xc_rho_set_type)                              :: rho_set
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      TYPE(pw_r3d_rs_type), POINTER                      :: weights
      TYPE(section_vals_type), POINTER                   :: xc_section
      TYPE(pw_r3d_rs_type), DIMENSION(:), OPTIONAL, &
         POINTER                                         :: tau_r

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'xc_prep_2nd_deriv'

      INTEGER                                            :: handle, nspins
      LOGICAL                                            :: lsd
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: tau

      CALL timeset(routineN, handle)

      CPASSERT(ASSOCIATED(xc_section))
      CPASSERT(ASSOCIATED(pw_pool))

      IF (xc_section_uses_gauxc(xc_section)) THEN
         CALL cp_abort(__LOCATION__, gauxc_high_deriv_message)
      END IF

      nspins = SIZE(rho_r)
      lsd = (nspins /= 1)

      NULLIFY (rho_g, tau)
      IF (PRESENT(tau_r)) tau => tau_r

      IF (section_get_lval(xc_section, "2ND_DERIV_ANALYTICAL")) THEN
         CALL xc_rho_set_and_dset_create(rho_set, deriv_set, 2, &
                                         rho_r, rho_g, tau, xc_section, pw_pool, weights, &
                                         calc_potential=.TRUE.)
      ELSE
         CALL xc_rho_set_and_dset_create(rho_set, deriv_set, 1, &
                                         rho_r, rho_g, tau, xc_section, pw_pool, weights, &
                                         calc_potential=.TRUE.)
      END IF

      CALL timestop(handle)

   END SUBROUTINE xc_prep_2nd_deriv

! **************************************************************************************************
!> \brief Prepare deriv_set for the calculation of the 3rd derivatives of the density functional.
!>      The calculation must then be performed with xc_calc_3rd_deriv.
!> \param deriv_set object containing the XC derivatives (out)
!> \param rho_set object that will contain the density at which the
!>        derivatives were calculated
!> \param rho_r the place where you evaluate the derivative
!> \param pw_pool the pool for the grids
!> \param weights integration weights
!> \param xc_section which functional should be used and how to calculate it
!> \param tau_r kinetic energy density in real space
!> \param do_sf Flag to activate the noncollinear kernel for spin flip calculations
!> \par History
!>    * 07.2024 Created [LHS]
! **************************************************************************************************
   SUBROUTINE xc_prep_3rd_deriv(deriv_set, rho_set, rho_r, pw_pool, weights, &
                                xc_section, tau_r, do_sf)

      TYPE(xc_derivative_set_type)                       :: deriv_set
      TYPE(xc_rho_set_type)                              :: rho_set
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      TYPE(pw_r3d_rs_type), POINTER                      :: weights
      TYPE(section_vals_type), POINTER                   :: xc_section
      TYPE(pw_r3d_rs_type), DIMENSION(:), OPTIONAL, &
         POINTER                                         :: tau_r
      LOGICAL, OPTIONAL                                  :: do_sf

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'xc_prep_3rd_deriv'

      INTEGER                                            :: handle, nspins
      LOGICAL                                            :: lsd, my_do_sf
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: tau

      CALL timeset(routineN, handle)

      CPASSERT(ASSOCIATED(xc_section))
      CPASSERT(ASSOCIATED(pw_pool))

      IF (xc_section_uses_gauxc(xc_section)) THEN
         CALL cp_abort(__LOCATION__, gauxc_high_deriv_message)
      END IF

      nspins = SIZE(rho_r)
      lsd = (nspins /= 1)

      NULLIFY (rho_g, tau)
      IF (PRESENT(tau_r)) tau => tau_r

      my_do_sf = .FALSE.
      IF (PRESENT(do_sf)) my_do_sf = do_sf

      IF (do_sf) THEN
         CALL xc_rho_set_and_dset_create(rho_set, deriv_set, 2, &
                                         rho_r, rho_g, tau, xc_section, pw_pool, weights, &
                                         calc_potential=.TRUE.)
      ELSE
         CALL xc_rho_set_and_dset_create(rho_set, deriv_set, 3, &
                                         rho_r, rho_g, tau, xc_section, pw_pool, weights, &
                                         calc_potential=.TRUE.)
      END IF

      CALL timestop(handle)

   END SUBROUTINE xc_prep_3rd_deriv

! **************************************************************************************************
!> \brief divides derivatives from deriv_set by norm_drho
!> \param deriv_set ...
!> \param rho_set ...
!> \param lsd ...
! **************************************************************************************************
   SUBROUTINE divide_by_norm_drho(deriv_set, rho_set, lsd)

      TYPE(xc_derivative_set_type), INTENT(INOUT)        :: deriv_set
      TYPE(xc_rho_set_type), INTENT(IN)                  :: rho_set
      LOGICAL, INTENT(IN)                                :: lsd

      INTEGER                                            :: idesc
      INTEGER, DIMENSION(2, 3)                           :: bo
      INTEGER, DIMENSION(:), POINTER                     :: split_desc
      REAL(KIND=dp)                                      :: drho_cutoff
      REAL(KIND=dp), DIMENSION(:, :, :), POINTER         :: norm_drho, norm_drhoa, norm_drhob
      TYPE(cp_3d_r_cp_type), DIMENSION(3)                :: drho, drhoa, drhob
      TYPE(cp_sll_xc_deriv_type), POINTER                :: pos
      TYPE(xc_derivative_type), POINTER                  :: deriv_att

! check for unknown derivatives and divide by norm_drho where necessary

      bo = rho_set%local_bounds
      CALL xc_rho_set_get(rho_set, drho_cutoff=drho_cutoff, norm_drho=norm_drho, &
                          norm_drhoa=norm_drhoa, norm_drhob=norm_drhob, &
                          drho=drho, drhoa=drhoa, drhob=drhob, can_return_null=.TRUE.)

      pos => deriv_set%derivs
      DO WHILE (cp_sll_xc_deriv_next(pos, el_att=deriv_att))
         CALL xc_derivative_get(deriv_att, split_desc=split_desc)
         DO idesc = 1, SIZE(split_desc)
            SELECT CASE (split_desc(idesc))
            CASE (deriv_norm_drho)
               IF (ASSOCIATED(norm_drho)) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_att,norm_drho,drho_cutoff)
                  deriv_att%deriv_data(:, :, :) = deriv_att%deriv_data(:, :, :)/ &
                                                  MAX(norm_drho(:, :, :), drho_cutoff)
!$OMP END PARALLEL WORKSHARE
               ELSE IF (ASSOCIATED(drho(1)%array)) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_att,drho,drho_cutoff)
                  deriv_att%deriv_data(:, :, :) = deriv_att%deriv_data(:, :, :)/ &
                                                  MAX(SQRT(drho(1)%array(:, :, :)**2 + &
                                                           drho(2)%array(:, :, :)**2 + &
                                                           drho(3)%array(:, :, :)**2), drho_cutoff)
!$OMP END PARALLEL WORKSHARE
               ELSE IF (ASSOCIATED(drhoa(1)%array) .AND. ASSOCIATED(drhob(1)%array)) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_att,drhoa,drhob,drho_cutoff)
                  deriv_att%deriv_data(:, :, :) = deriv_att%deriv_data(:, :, :)/ &
                                                  MAX(SQRT((drhoa(1)%array(:, :, :) + drhob(1)%array(:, :, :))**2 + &
                                                           (drhoa(2)%array(:, :, :) + drhob(2)%array(:, :, :))**2 + &
                                                           (drhoa(3)%array(:, :, :) + drhob(3)%array(:, :, :))**2), drho_cutoff)
!$OMP END PARALLEL WORKSHARE
               ELSE
                  CPABORT("Normalization of derivative requires any of norm_drho, drho or drhoa+drhob!")
               END IF
            CASE (deriv_norm_drhoa)
               IF (ASSOCIATED(norm_drhoa)) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_att,norm_drhoa,drho_cutoff)
                  deriv_att%deriv_data(:, :, :) = deriv_att%deriv_data(:, :, :)/ &
                                                  MAX(norm_drhoa(:, :, :), drho_cutoff)
!$OMP END PARALLEL WORKSHARE
               ELSE IF (ASSOCIATED(drhoa(1)%array)) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_att,drhoa,drho_cutoff)
                  deriv_att%deriv_data(:, :, :) = deriv_att%deriv_data(:, :, :)/ &
                                                  MAX(SQRT(drhoa(1)%array(:, :, :)**2 + &
                                                           drhoa(2)%array(:, :, :)**2 + &
                                                           drhoa(3)%array(:, :, :)**2), drho_cutoff)
!$OMP END PARALLEL WORKSHARE
               ELSE
                  CPABORT("Normalization of derivative requires any of norm_drhoa or drhoa!")
               END IF
            CASE (deriv_norm_drhob)
               IF (ASSOCIATED(norm_drhob)) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_att,norm_drhob,drho_cutoff)
                  deriv_att%deriv_data(:, :, :) = deriv_att%deriv_data(:, :, :)/ &
                                                  MAX(norm_drhob(:, :, :), drho_cutoff)
!$OMP END PARALLEL WORKSHARE
               ELSE IF (ASSOCIATED(drhob(1)%array)) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(deriv_att,drhob,drho_cutoff)
                  deriv_att%deriv_data(:, :, :) = deriv_att%deriv_data(:, :, :)/ &
                                                  MAX(SQRT(drhob(1)%array(:, :, :)**2 + &
                                                           drhob(2)%array(:, :, :)**2 + &
                                                           drhob(3)%array(:, :, :)**2), drho_cutoff)
!$OMP END PARALLEL WORKSHARE
               ELSE
                  CPABORT("Normalization of derivative requires any of norm_drhob or drhob!")
               END IF
            CASE (deriv_rho, deriv_tau, deriv_laplace_rho, deriv_gamma)
               ! gamma derivatives need no normalization: unlike norm_drho they
               ! are already the variables LibXC differentiated with respect to
               IF (lsd) THEN
                  CPABORT(TRIM(id_to_desc(split_desc(idesc)))//" not handled in lsd!'")
               END IF
            CASE (deriv_rhoa, deriv_rhob, deriv_tau_a, deriv_tau_b, deriv_laplace_rhoa, deriv_laplace_rhob, &
                  deriv_gamma_aa, deriv_gamma_ab, deriv_gamma_bb)
            CASE default
               CPABORT("Unknown derivative id")
            END SELECT
         END DO
      END DO

   END SUBROUTINE divide_by_norm_drho

! **************************************************************************************************
!> \brief allocates and calculates drho from given spin densities drhoa, drhob
!> \param drho ...
!> \param drhoa ...
!> \param drhob ...
! **************************************************************************************************
   SUBROUTINE calc_drho_from_ab(drho, drhoa, drhob)
      TYPE(cp_3d_r_cp_type), DIMENSION(3), INTENT(OUT)   :: drho
      TYPE(cp_3d_r_cp_type), DIMENSION(3), INTENT(IN)    :: drhoa, drhob

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'calc_drho_from_ab'

      INTEGER                                            :: handle, idir

      CALL timeset(routineN, handle)

      DO idir = 1, 3
         NULLIFY (drho(idir)%array)
         ALLOCATE (drho(idir)%array(LBOUND(drhoa(1)%array, 1):UBOUND(drhoa(1)%array, 1), &
                                    LBOUND(drhoa(1)%array, 2):UBOUND(drhoa(1)%array, 2), &
                                    LBOUND(drhoa(1)%array, 3):UBOUND(drhoa(1)%array, 3)))
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(drho,drhoa,drhob,idir)
         drho(idir)%array(:, :, :) = drhoa(idir)%array(:, :, :) + drhob(idir)%array(:, :, :)
!$OMP END PARALLEL WORKSHARE
      END DO

      CALL timestop(handle)

   END SUBROUTINE calc_drho_from_ab

! **************************************************************************************************
!> \brief allocates and calculates drho from given spin densities drhoa, drhob
!> \param drho ...
!> \param drhoa ...
! **************************************************************************************************
   SUBROUTINE calc_drho_from_a(drho, drhoa)
      TYPE(cp_3d_r_cp_type), DIMENSION(3), INTENT(OUT)   :: drho
      TYPE(cp_3d_r_cp_type), DIMENSION(3), INTENT(IN)    :: drhoa

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'calc_drho_from_a'

      INTEGER                                            :: handle, idir

      CALL timeset(routineN, handle)

      DO idir = 1, 3
         NULLIFY (drho(idir)%array)
         ALLOCATE (drho(idir)%array(LBOUND(drhoa(1)%array, 1):UBOUND(drhoa(1)%array, 1), &
                                    LBOUND(drhoa(1)%array, 2):UBOUND(drhoa(1)%array, 2), &
                                    LBOUND(drhoa(1)%array, 3):UBOUND(drhoa(1)%array, 3)))
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(drho,drhoa,idir)
         drho(idir)%array(:, :, :) = drhoa(idir)%array(:, :, :)
!$OMP END PARALLEL WORKSHARE
      END DO

      CALL timestop(handle)

   END SUBROUTINE calc_drho_from_a

! **************************************************************************************************
!> \brief allocates and calculates dot products of two density gradients
!> \param dr1dr ...
!> \param drho ...
!> \param drho1 ...
! **************************************************************************************************
   SUBROUTINE prepare_dr1dr(dr1dr, drho, drho1)
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(OUT)                                     :: dr1dr
      TYPE(cp_3d_r_cp_type), DIMENSION(3), INTENT(IN)    :: drho, drho1

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'prepare_dr1dr'

      INTEGER                                            :: handle, idir

      CALL timeset(routineN, handle)

      ALLOCATE (dr1dr(LBOUND(drho(1)%array, 1):UBOUND(drho(1)%array, 1), &
                      LBOUND(drho(1)%array, 2):UBOUND(drho(1)%array, 2), &
                      LBOUND(drho(1)%array, 3):UBOUND(drho(1)%array, 3)))

!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(dr1dr,drho,drho1)
      dr1dr(:, :, :) = drho(1)%array(:, :, :)*drho1(1)%array(:, :, :)
!$OMP END PARALLEL WORKSHARE
      DO idir = 2, 3
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(dr1dr,drho,drho1,idir)
         dr1dr(:, :, :) = dr1dr(:, :, :) + drho(idir)%array(:, :, :)*drho1(idir)%array(:, :, :)
!$OMP END PARALLEL WORKSHARE
      END DO

      CALL timestop(handle)

   END SUBROUTINE prepare_dr1dr

! **************************************************************************************************
!> \brief checks for gradients
!> \param deriv_set ...
!> \param lsd ...
!> \param rho_f ...
!> \param gradient_f ...
!> \param tau_f ...
!> \param laplace_f ...
! **************************************************************************************************
   SUBROUTINE check_for_derivatives(deriv_set, lsd, rho_f, gradient_f, tau_f, laplace_f)
      TYPE(xc_derivative_set_type), INTENT(IN)           :: deriv_set
      LOGICAL, INTENT(IN)                                :: lsd
      LOGICAL, INTENT(OUT)                               :: rho_f, gradient_f, tau_f, laplace_f

      CHARACTER(LEN=*), PARAMETER :: routineN = 'check_for_derivatives'

      INTEGER                                            :: handle, iorder, order
      INTEGER, DIMENSION(:), POINTER                     :: split_desc
      TYPE(cp_sll_xc_deriv_type), POINTER                :: pos
      TYPE(xc_derivative_type), POINTER                  :: deriv_att

      CALL timeset(routineN, handle)

      rho_f = .FALSE.
      gradient_f = .FALSE.
      tau_f = .FALSE.
      laplace_f = .FALSE.
      ! check for unknown derivatives
      pos => deriv_set%derivs
      DO WHILE (cp_sll_xc_deriv_next(pos, el_att=deriv_att))
         CALL xc_derivative_get(deriv_att, order=order, &
                                split_desc=split_desc)
         IF (lsd) THEN
            DO iorder = 1, SIZE(split_desc)
               SELECT CASE (split_desc(iorder))
               CASE (deriv_rhoa, deriv_rhob)
                  rho_f = .TRUE.
               CASE (deriv_norm_drho, deriv_norm_drhoa, deriv_norm_drhob, &
                     deriv_gamma_aa, deriv_gamma_ab, deriv_gamma_bb)
                  gradient_f = .TRUE.
               CASE (deriv_tau_a, deriv_tau_b)
                  tau_f = .TRUE.
               CASE (deriv_laplace_rhoa, deriv_laplace_rhob)
                  laplace_f = .TRUE.
               CASE (deriv_rho, deriv_tau, deriv_laplace_rho)
                  CPABORT("Derivative not handled in lsd!")
               CASE default
                  CPABORT("Unknown derivative id")
               END SELECT
            END DO
         ELSE
            DO iorder = 1, SIZE(split_desc)
               SELECT CASE (split_desc(iorder))
               CASE (deriv_rho)
                  rho_f = .TRUE.
               CASE (deriv_tau)
                  tau_f = .TRUE.
               CASE (deriv_norm_drho, deriv_gamma)
                  gradient_f = .TRUE.
               CASE (deriv_laplace_rho)
                  laplace_f = .TRUE.
               CASE default
                  CPABORT("Unknown derivative id")
               END SELECT
            END DO
         END IF
      END DO

      CALL timestop(handle)

   END SUBROUTINE check_for_derivatives

END MODULE xc
