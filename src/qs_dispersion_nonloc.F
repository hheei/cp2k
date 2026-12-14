!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Calculation of non local dispersion functionals
!>  Some routines adapted from:
!>  Copyright (C) 2001-2009 Quantum ESPRESSO group
!>  Copyright (C) 2009 Brian Kolb, Timo Thonhauser - Wake Forest University
!>  This file is distributed under the terms of the
!>  GNU General Public License. See the file `License'
!>  in the root directory of the present distribution,
!>  or http://www.gnu.org/copyleft/gpl.txt .
!> \author JGH
! **************************************************************************************************
MODULE qs_dispersion_nonloc
   USE IEEE_ARITHMETIC,                 ONLY: IEEE_IS_NAN
   USE ISO_C_BINDING,                   ONLY: C_DOUBLE,&
                                              C_INT
   USE bibliography,                    ONLY: Dion2004,&
                                              Romanperez2009,&
                                              Sabatini2013,&
                                              cite_reference
   USE cp_files,                        ONLY: close_file,&
                                              open_file
   USE input_constants,                 ONLY: vdw_nl_DRSLL,&
                                              vdw_nl_LMKLL,&
                                              vdw_nl_RVV10,&
                                              xc_vdw_fun_nonloc
   USE kinds,                           ONLY: default_path_length,&
                                              dp,&
                                              int_4,&
                                              int_8
   USE mathconstants,                   ONLY: pi,&
                                              rootpi
   USE message_passing,                 ONLY: mp_para_env_type
   USE pw_grid_types,                   ONLY: HALFSPACE,&
                                              pw_grid_type
   USE pw_methods,                      ONLY: pw_axpy,&
                                              pw_copy_derive,&
                                              pw_derive_axpy,&
                                              pw_transfer,&
                                              pw_zero
   USE pw_pool_types,                   ONLY: pw_pool_type
   USE pw_types,                        ONLY: pw_c1d_gs_type,&
                                              pw_r3d_rs_type
   USE qs_dispersion_types,             ONLY: qs_dispersion_type
   USE virial_types,                    ONLY: virial_type

!$ USE OMP_LIB, ONLY: omp_get_num_threads, omp_get_thread_num

#include "./base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   REAL(KIND=dp), PARAMETER :: epsr = 1.e-12_dp

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'qs_dispersion_nonloc'

   PUBLIC :: qs_dispersion_nonloc_init, calculate_dispersion_nonloc

   ! u = kernel*theta for one or two theta vectors, split real/imaginary parts (C kernels)
   INTERFACE
      SUBROUTINE cp2k_vdw_matvec_b2(nqs, kernel, t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im) &
         BIND(C, name="cp2k_vdw_matvec_b2")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nqs
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: kernel, t1_re, t1_im, t2_re, t2_im
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: u1_re, u1_im, u2_re, u2_im
      END SUBROUTINE cp2k_vdw_matvec_b2
      SUBROUTINE cp2k_vdw_matvec_b1(nqs, kernel, t_re, t_im, u_re, u_im) &
         BIND(C, name="cp2k_vdw_matvec_b1")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nqs
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: kernel, t_re, t_im
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: u_re, u_im
      END SUBROUTINE cp2k_vdw_matvec_b1
   END INTERFACE

! **************************************************************************************************

CONTAINS

! **************************************************************************************************
!> \brief ...
!> \param dispersion_env ...
!> \param para_env ...
! **************************************************************************************************
   SUBROUTINE qs_dispersion_nonloc_init(dispersion_env, para_env)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      TYPE(mp_para_env_type), POINTER                    :: para_env

      CHARACTER(len=*), PARAMETER :: routineN = 'qs_dispersion_nonloc_init'

      CHARACTER(LEN=default_path_length)                 :: filename
      INTEGER                                            :: funit, handle, nqs, nr_points, q1_i, &
                                                            q2_i, vdw_type
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: phi

      CALL timeset(routineN, handle)

      SELECT CASE (dispersion_env%nl_type)
      CASE DEFAULT
         CPABORT("Unknown vdW-DF functional")
      CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
         CALL cite_reference(Dion2004)
      CASE (vdw_nl_RVV10)
         CALL cite_reference(Sabatini2013)
      END SELECT
      CALL cite_reference(RomanPerez2009)

      vdw_type = dispersion_env%type
      SELECT CASE (vdw_type)
      CASE DEFAULT
         ! do nothing
      CASE (xc_vdw_fun_nonloc)
         ! setup information on non local functionals
         filename = dispersion_env%kernel_file_name
         IF (para_env%is_source()) THEN
            ! Read the kernel information from file "filename"
            CALL open_file(file_name=filename, unit_number=funit, file_form="FORMATTED")
            READ (funit, *) nqs, nr_points
            READ (funit, *) dispersion_env%r_max
         END IF
         CALL para_env%bcast(nqs)
         CALL para_env%bcast(nr_points)
         CALL para_env%bcast(dispersion_env%r_max)
         ALLOCATE (dispersion_env%q_mesh(nqs), dispersion_env%kernel(nqs, nqs, 0:nr_points), &
                   dispersion_env%d2phi_dk2(nqs, nqs, 0:nr_points))
         dispersion_env%nqs = nqs
         dispersion_env%nr_points = nr_points
         IF (para_env%is_source()) THEN
            ALLOCATE (phi(0:nr_points))
            !! Read in the values of the q points used to generate this kernel
            READ (funit, "(1p, 4e23.14)") dispersion_env%q_mesh
            !! For each pair of q values, read in the function phi_q1_q2(k).
            !! That is, the fourier transformed kernel function assuming q1 and q2
            !! for all the values of r used.
            DO q1_i = 1, nqs
               DO q2_i = 1, q1_i
                  READ (funit, "(1p, 4e23.14)") phi
                  dispersion_env%kernel(q1_i, q2_i, 0:nr_points) = phi
                  dispersion_env%kernel(q2_i, q1_i, 0:nr_points) = phi
               END DO
            END DO
            !! Again, for each pair of q values (q1 and q2), read in the value
            !! of the second derivative of the above mentiond Fourier transformed
            !! kernel function phi_alpha_beta(k).  These are used for spline
            !! interpolation of the Fourier transformed kernel.
            DO q1_i = 1, nqs
               DO q2_i = 1, q1_i
                  READ (funit, "(1p, 4e23.14)") phi
                  dispersion_env%d2phi_dk2(q1_i, q2_i, 0:nr_points) = phi
                  dispersion_env%d2phi_dk2(q2_i, q1_i, 0:nr_points) = phi
               END DO
            END DO
            CALL close_file(unit_number=funit)
            DEALLOCATE (phi)
         END IF
         CALL para_env%bcast(dispersion_env%q_mesh)
         CALL para_env%bcast(dispersion_env%kernel)
         CALL para_env%bcast(dispersion_env%d2phi_dk2)
         ! 2nd derivates for interpolation
         ALLOCATE (dispersion_env%d2y_dx2(nqs, nqs))
         CALL initialize_spline_interpolation(dispersion_env%q_mesh, dispersion_env%d2y_dx2)
         !
         dispersion_env%q_cut = dispersion_env%q_mesh(nqs)
         dispersion_env%q_min = dispersion_env%q_mesh(1)
         dispersion_env%dk = 2.0_dp*pi/dispersion_env%r_max

      END SELECT

      CALL timestop(handle)

   END SUBROUTINE qs_dispersion_nonloc_init

! **************************************************************************************************
!> \brief Calculates the non-local vdW functional using the method of Soler
!>        For spin polarized cases we use E(a,b) = E(a+b), i.e. total density
!> \param vxc_rho ...
!> \param rho_r ...
!> \param rho_g ...
!> \param edispersion ...
!> \param dispersion_env ...
!> \param energy_only ...
!> \param pw_pool ...
!> \param xc_pw_pool ...
!> \param para_env ...
!> \param virial ...
!> \param drho_tot optional gradient of the total density, as computed for the XC functional
!>        on the same grid from rho_g (XC_DERIV PW, no smoothing, no core density), in the
!>        storage order of the local grid; if allocated it is used (and deallocated) instead
!>        of transforming the gradient again
! **************************************************************************************************
   SUBROUTINE calculate_dispersion_nonloc(vxc_rho, rho_r, rho_g, edispersion, &
                                          dispersion_env, energy_only, pw_pool, xc_pw_pool, para_env, virial, &
                                          drho_tot)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: vxc_rho, rho_r
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      REAL(KIND=dp), INTENT(OUT)                         :: edispersion
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      LOGICAL, INTENT(IN)                                :: energy_only
      TYPE(pw_pool_type), POINTER                        :: pw_pool, xc_pw_pool
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(virial_type), OPTIONAL, POINTER               :: virial
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :), &
         INTENT(INOUT), OPTIONAL                         :: drho_tot

      CHARACTER(LEN=*), PARAMETER :: routineN = 'calculate_dispersion_nonloc'

      INTEGER                                            :: handle, i, i_grid, idir, ispin, nl_type, &
                                                            np, nspin, s
      INTEGER(int_4), ALLOCATABLE                        :: spline_bin(:)
      INTEGER, DIMENSION(1:3)                            :: hi, lo
      LOGICAL                                            :: have_drho, same_xc_grid, stream_thetas, &
                                                            use_virial
      REAL(KIND=dp)                                      :: b_value, beta, const, Ec_nl, sumnp
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: dq0_dgradrho, dq0_drho, hpot, potential, &
                                                            q0, rho
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: drho, thetas
      REAL(KIND=dp), CONTIGUOUS, POINTER                 :: theta_r(:), tmp_r1d(:), vxc_r1d(:)
      TYPE(pw_c1d_gs_type)                               :: div_g, rho_tot_g, tmp_g, vxc_g
      TYPE(pw_c1d_gs_type), ALLOCATABLE, DIMENSION(:)    :: thetas_g
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_r3d_rs_type)                               :: tmp_r, vxc_r

      CALL timeset(routineN, handle)

      CPASSERT(ASSOCIATED(rho_r))
      CPASSERT(ASSOCIATED(rho_g))
      CPASSERT(ASSOCIATED(pw_pool))

      IF (PRESENT(virial)) THEN
         use_virial = virial%pv_calculate .AND. (.NOT. virial%pv_numer)
      ELSE
         use_virial = .FALSE.
      END IF
      IF (use_virial) THEN
         CPASSERT(.NOT. energy_only)
      END IF
      IF (.NOT. energy_only) THEN
         CPASSERT(ASSOCIATED(vxc_rho))
      END IF

      nl_type = dispersion_env%nl_type
      stream_thetas = (.NOT. use_virial) .AND. (nl_type == vdw_nl_DRSLL .OR. nl_type == vdw_nl_LMKLL)

      b_value = dispersion_env%b_value
      beta = 0.03125_dp*(3.0_dp/(b_value**2.0_dp))**0.75_dp
      nspin = SIZE(rho_r)

      const = 1.0_dp/(3.0_dp*rootpi*b_value**1.5_dp)/(pi**0.75_dp)

      ! temporary arrays for FFT
      CALL pw_pool%create_pw(tmp_g)
      CALL pw_pool%create_pw(tmp_r)

      ! total density and its gradient; all three are linear in the spin densities,
      ! so the spins are summed in reciprocal space first
      np = SIZE(tmp_r%array)
      have_drho = .FALSE.
      IF (PRESENT(drho_tot)) have_drho = ALLOCATED(drho_tot)
      IF (have_drho) THEN
         ! the gradient the XC part computed from the same rho_g on this grid
         CPASSERT(SIZE(drho_tot, 1) == np .AND. SIZE(drho_tot, 2) == 3)
         CALL MOVE_ALLOC(drho_tot, drho)
         ALLOCATE (rho(np))
      ELSE
         ALLOCATE (rho(np), drho(np, 3)) !in the following loops, rho and drho _will_ have the same bounds
      END IF
      ! the point index s of rho, drho, thetas, potential and hpot is the storage order of tmp_r
      tmp_r1d(1:np) => tmp_r%array
      lo(:) = LBOUND(tmp_r%array)
      hi(:) = UBOUND(tmp_r%array)
      CALL pw_pool%create_pw(rho_tot_g)
      CALL pw_transfer(rho_g(1), rho_tot_g)
      DO ispin = 2, nspin
         CALL pw_transfer(rho_g(ispin), tmp_g)
         CALL pw_axpy(tmp_g, rho_tot_g)
      END DO
      CALL pw_transfer(rho_tot_g, tmp_r)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, rho, tmp_r1d)
      DO s = 1, np
         rho(s) = tmp_r1d(s)
      END DO
!$OMP END PARALLEL DO
      IF (.NOT. have_drho) THEN
         DO idir = 1, 3
            CALL pw_copy_derive(rho_tot_g, tmp_g, idir)
            CALL pw_transfer(tmp_g, tmp_r)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, drho, tmp_r1d, idir)
            DO s = 1, np
               drho(s, idir) = tmp_r1d(s)
            END DO
!$OMP END PARALLEL DO
         END DO
      END IF
      CALL pw_pool%give_back_pw(rho_tot_g)
      !! ---------------------------------------------------------------------------------
      !! Find the value of q0 for all assigned grid points.  q is defined in equations
      !! 11 and 12 of DION and q0 is the saturated version of q defined in equation
      !! 5 of SOLER.  This routine also returns the derivatives of the q0s with respect
      !! to the charge-density and the gradient of the charge-density.  These are needed
      !! for the potential calculated below.
      !! ---------------------------------------------------------------------------------

      IF (energy_only) THEN
         ALLOCATE (q0(np))
         SELECT CASE (nl_type)
         CASE DEFAULT
            CPABORT("Unknown vdW-DF functional")
         CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
            CALL get_q0_on_grid_eo_vdw(rho, drho, q0, dispersion_env)
         CASE (vdw_nl_RVV10)
            CALL get_q0_on_grid_eo_rvv10(rho, drho, q0, dispersion_env)
         END SELECT
      ELSE
         ALLOCATE (q0(np), dq0_drho(np), dq0_dgradrho(np))
         SELECT CASE (nl_type)
         CASE DEFAULT
            CPABORT("Unknown vdW-DF functional")
         CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
            CALL get_q0_on_grid_vdw(rho, drho, q0, dq0_drho, dq0_dgradrho, dispersion_env)
         CASE (vdw_nl_RVV10)
            CALL get_q0_on_grid_rvv10(rho, drho, q0, dq0_drho, dq0_dgradrho, dispersion_env)
         END SELECT
      END IF

      !! ---------------------------------------------------------------------------------------------
      !! Here we allocate and calculate the theta functions appearing in equations 8-12 of SOLER.
      !! They are defined as rho*P_i(q0(rho, gradient_rho)) for vdW and vdW2 or
      !! constant*rho^(3/4)*P_i(q0(rho, gradient_rho)) for rVV10 where P_i is a polynomial that
      !! interpolates a Kronecker delta function at the point q_i (taken from the q_mesh) and q0 is
      !! the saturated version of q.
      !! q is defined in equations 11 and 12 of DION and the saturation procedure is defined in equation 5
      !! of soler.  This is the biggest memory consumer in the method since the thetas array is
      !! (total # of FFT points)*Nqs complex numbers.  In a parallel run, each processor will hold the
      !! values of all the theta functions on just the points assigned to it.
      !! --------------------------------------------------------------------------------------------------
      !! thetas are stored in reciprocal space as  theta_i(k) because this is the way they are used later
      !! for the convolution (equation 11 of SOLER).
      !! --------------------------------------------------------------------------------------------------
      ALLOCATE (thetas_g(dispersion_env%nqs))
      IF (stream_thetas) THEN
         ALLOCATE (spline_bin(np))
         CALL spline_intervals(dispersion_env%q_mesh, q0, spline_bin)
         theta_r => tmp_r1d
         DO i = 1, dispersion_env%nqs
            CALL spline_theta_channel(dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0, rho, spline_bin, i, theta_r)
            CALL pw_pool%create_pw(thetas_g(i))
            CALL pw_transfer(tmp_r, thetas_g(i))
         END DO
      ELSE
         ALLOCATE (thetas(np, dispersion_env%nqs))
         !! Interpolate the P_i polynomials defined in equation 3 in SOLER for the particular
         !! q0 values we have.
         CALL spline_interpolation(dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0, thetas)

         !! Form the thetas where theta is defined as rho*p_i(q0) for vdW and vdW2 or
         !! constant*rho^(3/4)*p_i(q0) for rVV10
         !! ------------------------------------------------------------------------------------
         SELECT CASE (nl_type)
         CASE DEFAULT
            CPABORT("Unknown vdW-DF functional")
         CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
!$OMP PARALLEL DO DEFAULT( NONE )                          &
!$OMP             SHARED( dispersion_env, thetas, rho)
            DO i = 1, dispersion_env%nqs
               thetas(:, i) = thetas(:, i)*rho(:)
            END DO
!$OMP END PARALLEL DO
         CASE (vdw_nl_RVV10)
!$OMP PARALLEL DO DEFAULT( NONE )                                  &
!$OMP             SHARED( np, rho, dispersion_env, thetas, const ) &
!$OMP             PRIVATE( i )                                     &
!$OMP             SCHEDULE(DYNAMIC)    ! use dynamic to allow for possibility of cases having   (rho(i_grid) <= epsr)
            DO i_grid = 1, np
               IF (rho(i_grid) > epsr) THEN
                  DO i = 1, dispersion_env%nqs
                     thetas(i_grid, i) = thetas(i_grid, i)*const*rho(i_grid)**(0.75_dp)
                  END DO
               ELSE
                  thetas(i_grid, :) = 0.0_dp
               END IF
            END DO
!$OMP END PARALLEL DO
         END SELECT
         !! ------------------------------------------------------------------------------------
         !! Get thetas in reciprocal space.
         DO i = 1, dispersion_env%nqs
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(i, np, thetas, tmp_r1d)
            DO s = 1, np
               tmp_r1d(s) = thetas(s, i)
            END DO
!$OMP END PARALLEL DO
            CALL pw_pool%create_pw(thetas_g(i))
            CALL pw_transfer(tmp_r, thetas_g(i))
         END DO
      END IF
      grid => thetas_g(1)%pw_grid
      !! ---------------------------------------------------------------------------------------------
      !! Carry out the integration in equation 8 of SOLER.  This also turns the thetas array into the
      !! precursor to the u_i(k) array which is inverse fourier transformed to get the u_i(r) functions
      !! of SOLER equation 11.  Add the energy we find to the output variable etxc.
      !! --------------------------------------------------------------------------------------------------
      sumnp = np
      CALL para_env%sum(sumnp)
      IF (use_virial) THEN
         ! calculates kernel contribution to stress
         CALL vdW_energy(thetas_g, dispersion_env, Ec_nl, energy_only, virial)
         SELECT CASE (nl_type)
         CASE (vdw_nl_RVV10)
            Ec_nl = 0.5_dp*Ec_nl + beta*SUM(rho(:))*grid%vol/sumnp
         END SELECT
         ! calculates energy contribution to stress
         ! potential contribution to stress is calculated together with other potentials (Hxc)
         DO idir = 1, 3
            virial%pv_xc(idir, idir) = virial%pv_xc(idir, idir) + Ec_nl
         END DO
      ELSE
         CALL vdW_energy(thetas_g, dispersion_env, Ec_nl, energy_only)
         SELECT CASE (nl_type)
         CASE (vdw_nl_RVV10)
            Ec_nl = 0.5_dp*Ec_nl + beta*SUM(rho(:))*grid%vol/sumnp
         END SELECT
      END IF
      CALL para_env%sum(Ec_nl)
      IF (nl_type == vdw_nl_RVV10) Ec_nl = Ec_nl*dispersion_env%scale_rvv10
      edispersion = Ec_nl

      IF (energy_only) THEN
         DEALLOCATE (q0)
      ELSE
         ALLOCATE (potential(np), hpot(np))
         IF (stream_thetas) THEN
            CALL spline_intervals_backward(dispersion_env%q_mesh, q0, spline_bin)
            potential = 0.0_dp
            hpot = 0.0_dp
            DO i = 1, dispersion_env%nqs
               CALL pw_transfer(thetas_g(i), tmp_r)
               CALL pw_pool%give_back_pw(thetas_g(i))
               CALL accumulate_vdw_potential(dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0, &
                                             dq0_drho, dq0_dgradrho, spline_bin, i, theta_r, potential, hpot)
            END DO
         ELSE
            !! ----------------------------------------------------------------------------
            !! Inverse Fourier transform the u_i(k) to get the u_i(r) of SOLER equation 11.
            !!-----------------------------------------------------------------------------
            DO i = 1, dispersion_env%nqs
               CALL pw_transfer(thetas_g(i), tmp_r)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(i, np, thetas, tmp_r1d)
               DO s = 1, np
                  thetas(s, i) = tmp_r1d(s)
               END DO
!$OMP END PARALLEL DO
            END DO
            !! -------------------------------------------------------------------------
            !! Here we allocate the array to hold the potential. This is calculated via
            !! equation 10 of SOLER, using the u_i(r) calculated from equations 11 and
            !! 12 of SOLER.  Each processor allocates the array to be the size of the
            !! full grid  because, as can be seen in SOLER equation 9, processors need
            !! to access grid points outside their allocated regions.
            !! -------------------------------------------------------------------------
            IF (use_virial) THEN
               ! calculates gradient contribution to stress
               grid => tmp_g%pw_grid
               CALL get_potential(q0, dq0_drho, dq0_dgradrho, rho, thetas, potential, hpot, &
                                  dispersion_env, drho, grid%dvol, virial)
            ELSE
               CALL get_potential(q0, dq0_drho, dq0_dgradrho, rho, thetas, potential, hpot, &
                                  dispersion_env)
            END IF
         END IF
         SELECT CASE (nl_type)
         CASE (vdw_nl_RVV10)
            potential(:) = (0.5_dp*potential(:) + beta)*dispersion_env%scale_rvv10
            hpot(:) = 0.5_dp*dispersion_env%scale_rvv10*hpot(:)
         END SELECT
         ! -div(hpot*grad rho), summed over the directions in reciprocal space
         CALL pw_pool%create_pw(div_g)
         CALL pw_zero(div_g)
         DO idir = 1, 3
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, tmp_r1d, hpot, drho, idir)
            DO s = 1, np
               tmp_r1d(s) = hpot(s)*drho(s, idir)
            END DO
!$OMP END PARALLEL DO
            CALL pw_transfer(tmp_r, tmp_g)
            CALL pw_derive_axpy(tmp_g, div_g, idir, -1.0_dp)
         END DO
         ! Back to real space before adding the potential: the real part keeps only the
         ! Hermitian part of the derivatives (Nyquist planes of even grids), as before.
         CALL pw_transfer(div_g, tmp_r)
         CALL pw_pool%give_back_pw(div_g)
         same_xc_grid = ASSOCIATED(pw_pool%pw_grid, xc_pw_pool%pw_grid)
         IF (same_xc_grid) same_xc_grid = .NOT. pw_pool%pw_grid%spherical
         IF (same_xc_grid) THEN
            ! a real-space round trip through a full non-spherical grid is the identity
            DO ispin = 1, nspin
               CPASSERT(ALL(LBOUND(vxc_rho(ispin)%array) == lo))
               CPASSERT(ALL(UBOUND(vxc_rho(ispin)%array) == hi))
               vxc_r1d(1:np) => vxc_rho(ispin)%array
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, tmp_r1d, potential, vxc_r1d)
               DO s = 1, np
                  vxc_r1d(s) = vxc_r1d(s) + (potential(s) + tmp_r1d(s))
               END DO
!$OMP END PARALLEL DO
               NULLIFY (vxc_r1d)
            END DO
         ELSE
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, tmp_r1d, potential)
            DO s = 1, np
               tmp_r1d(s) = potential(s) + tmp_r1d(s)
            END DO
!$OMP END PARALLEL DO
            CALL pw_transfer(tmp_r, tmp_g)
            CALL xc_pw_pool%create_pw(vxc_r)
            CALL xc_pw_pool%create_pw(vxc_g)
            CALL pw_transfer(tmp_g, vxc_g)
            CALL pw_transfer(vxc_g, vxc_r)
            DO ispin = 1, nspin
               CALL pw_axpy(vxc_r, vxc_rho(ispin), 1._dp)
            END DO
            CALL xc_pw_pool%give_back_pw(vxc_r)
            CALL xc_pw_pool%give_back_pw(vxc_g)
         END IF
         DEALLOCATE (q0, dq0_drho, dq0_dgradrho)
      END IF

      NULLIFY (tmp_r1d)
      IF (stream_thetas) THEN
         DEALLOCATE (spline_bin)
         NULLIFY (theta_r)
      ELSE
         DEALLOCATE (thetas)
      END IF

      IF ((.NOT. stream_thetas) .OR. energy_only) THEN
         DO i = 1, dispersion_env%nqs
            CALL pw_pool%give_back_pw(thetas_g(i))
         END DO
      END IF
      CALL pw_pool%give_back_pw(tmp_r)
      CALL pw_pool%give_back_pw(tmp_g)

      DEALLOCATE (rho, drho, thetas_g)

      CALL timestop(handle)

   END SUBROUTINE calculate_dispersion_nonloc

! **************************************************************************************************
!> \brief This routine carries out the integration of equation 8 of SOLER.  It returns the non-local
!> exchange-correlation energy and the u_alpha(k) arrays used to find the u_alpha(r) arrays via
!> equations 11 and 12 in SOLER.
!> energy contribution to stress is added in qs_force
!> \param thetas_g ...
!> \param dispersion_env ...
!> \param vdW_xc_energy ...
!> \param energy_only ...
!> \param virial ...
!> \par History
!>    OpenMP added: Aug 2016  MTucker
! **************************************************************************************************
   SUBROUTINE vdW_energy(thetas_g, dispersion_env, vdW_xc_energy, energy_only, virial)
      TYPE(pw_c1d_gs_type), DIMENSION(:), INTENT(IN)     :: thetas_g
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      REAL(KIND=dp), INTENT(OUT)                         :: vdW_xc_energy
      LOGICAL, INTENT(IN)                                :: energy_only
      TYPE(virial_type), OPTIONAL, POINTER               :: virial

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdW_energy'

      INTEGER                                            :: handle, iq, l, m, nl_type, nqs, nth, &
                                                            q1_i, q2_i, tid
      INTEGER(KIND=int_8)                                :: ig, ig_end, ig_start, nchunk, nrem
      LOGICAL                                            :: use_virial
      REAL(KIND=dp)                                      :: g, g2, g2_last, g_multiplier, gm
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: t1_im, t1_re, t2_im, t2_re, u1_im, &
                                                            u1_re, u2_im, u2_re
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: dkernel_of_dk, kernel_of_k
      REAL(KIND=dp), DIMENSION(3, 3)                     :: virial_thread
      TYPE(pw_grid_type), POINTER                        :: grid

      CALL timeset(routineN, handle)
      nqs = dispersion_env%nqs

      use_virial = PRESENT(virial)
      virial_thread(:, :) = 0.0_dp ! always initialize to avoid floating point exceptions in OMP REDUCTION

      vdW_xc_energy = 0._dp
      grid => thetas_g(1)%pw_grid

      IF (grid%grid_span == HALFSPACE) THEN
         g_multiplier = 2._dp
      ELSE
         g_multiplier = 1._dp
      END IF

      nl_type = dispersion_env%nl_type

!$OMP PARALLEL DEFAULT( NONE )                                             &
!$OMP           SHARED( nqs, energy_only, grid, dispersion_env             &
!$OMP                 , use_virial, thetas_g, g_multiplier, nl_type        &
!$OMP                 )                                                    &
!$OMP          PRIVATE( g2_last, kernel_of_k, dkernel_of_dk                &
!$OMP                 , t1_re, t1_im, t2_re, t2_im                         &
!$OMP                 , u1_re, u1_im, u2_re, u2_im                         &
!$OMP                 , g2, g, iq, ig, ig_start, ig_end, tid, nth          &
!$OMP                 , nchunk, nrem, q2_i, q1_i, gm, l, m                 &
!$OMP                 )                                                    &
!$OMP        REDUCTION( +: vdW_xc_energy, virial_thread                    &
!$OMP                 )

      g2_last = HUGE(0._dp)

      ALLOCATE (kernel_of_k(nqs, nqs), dkernel_of_dk(nqs, nqs))
      ALLOCATE (t1_re(nqs), t1_im(nqs), t2_re(nqs), t2_im(nqs))
      ALLOCATE (u1_re(nqs), u1_im(nqs), u2_re(nqs), u2_im(nqs))

      ! static contiguous partition of the G vectors, same split as the default !$OMP DO schedule
      tid = 0
      nth = 1
!$    tid = omp_get_thread_num()
!$    nth = omp_get_num_threads()
      nchunk = INT(grid%ngpts_cut_local, KIND=int_8)/INT(nth, KIND=int_8)
      nrem = MOD(INT(grid%ngpts_cut_local, KIND=int_8), INT(nth, KIND=int_8))
      IF (INT(tid, KIND=int_8) < nrem) THEN
         nchunk = nchunk + 1_int_8
         ig_start = INT(tid, KIND=int_8)*nchunk + 1_int_8
      ELSE
         ig_start = INT(tid, KIND=int_8)*nchunk + nrem + 1_int_8
      END IF
      ig_end = ig_start + nchunk - 1_int_8

      ig = ig_start
      DO WHILE (ig <= ig_end)
         g2 = grid%gsq(ig)
         IF (ABS(g2 - g2_last) > 1.e-10) THEN
            g2_last = g2
            g = SQRT(g2)
            CALL interpolate_kernel(g, kernel_of_k, dispersion_env)
            IF (use_virial) CALL interpolate_dkernel_dk(g, dkernel_of_dk, dispersion_env)
         END IF
         IF (.NOT. use_virial .AND. ig >= INT(grid%first_gne0, KIND=int_8) .AND. ig + 1_int_8 <= ig_end) THEN
            IF (ABS(grid%gsq(ig + 1_int_8) - g2_last) <= 1.e-10) THEN
               ! ig and ig + 1 share the same shell kernel: one sweep over kernel_of_k for both
               DO iq = 1, nqs
                  t1_re(iq) = REAL(thetas_g(iq)%array(ig), KIND=dp)
                  t1_im(iq) = AIMAG(thetas_g(iq)%array(ig))
                  t2_re(iq) = REAL(thetas_g(iq)%array(ig + 1_int_8), KIND=dp)
                  t2_im(iq) = AIMAG(thetas_g(iq)%array(ig + 1_int_8))
               END DO
               CALL cp2k_vdw_matvec_b2(INT(nqs, KIND=C_INT), kernel_of_k, t1_re, t1_im, t2_re, t2_im, &
                                       u1_re, u1_im, u2_re, u2_im)
               ! REAL(u*CONJG(theta)) = u_re*theta_re + u_im*theta_im
               DO q2_i = 1, nqs
                  vdW_xc_energy = vdW_xc_energy + g_multiplier*(u1_re(q2_i)*t1_re(q2_i) + u1_im(q2_i)*t1_im(q2_i))
               END DO
               DO q2_i = 1, nqs
                  vdW_xc_energy = vdW_xc_energy + g_multiplier*(u2_re(q2_i)*t2_re(q2_i) + u2_im(q2_i)*t2_im(q2_i))
               END DO
               IF (.NOT. energy_only) THEN
                  DO q2_i = 1, nqs
                     thetas_g(q2_i)%array(ig) = CMPLX(u1_re(q2_i), u1_im(q2_i), KIND=dp)
                     thetas_g(q2_i)%array(ig + 1_int_8) = CMPLX(u2_re(q2_i), u2_im(q2_i), KIND=dp)
                  END DO
               END IF
               ig = ig + 2_int_8
               CYCLE
            END IF
         END IF
         DO iq = 1, nqs
            t1_re(iq) = REAL(thetas_g(iq)%array(ig), KIND=dp)
            t1_im(iq) = AIMAG(thetas_g(iq)%array(ig))
         END DO
         ! u = kernel_of_k*theta, each u(q2_i) summed over q1_i in increasing order
         CALL cp2k_vdw_matvec_b1(INT(nqs, KIND=C_INT), kernel_of_k, t1_re, t1_im, u1_re, u1_im)
         DO q2_i = 1, nqs
            IF (ig < grid%first_gne0) THEN
               vdW_xc_energy = vdW_xc_energy + (u1_re(q2_i)*t1_re(q2_i) + u1_im(q2_i)*t1_im(q2_i))
            ELSE
               vdW_xc_energy = vdW_xc_energy + g_multiplier*(u1_re(q2_i)*t1_re(q2_i) + u1_im(q2_i)*t1_im(q2_i))
            END IF
            IF (.NOT. energy_only) thetas_g(q2_i)%array(ig) = CMPLX(u1_re(q2_i), u1_im(q2_i), KIND=dp)

            IF (use_virial .AND. ig >= grid%first_gne0) THEN
               DO q1_i = 1, nqs
                  gm = 0.5_dp*g_multiplier*grid%vol*dkernel_of_dk(q1_i, q2_i)* &
                       (t1_re(q1_i)*t1_re(q2_i) + t1_im(q1_i)*t1_im(q2_i))
                  IF (nl_type == vdw_nl_RVV10) THEN
                     gm = 0.5_dp*gm
                  END IF
                  DO l = 1, 3
                     DO m = 1, l
                        virial_thread(l, m) = virial_thread(l, m) - gm*(grid%g(l, ig)*grid%g(m, ig))/g
                     END DO
                  END DO
               END DO
            END IF

         END DO
         ig = ig + 1_int_8
      END DO

      DEALLOCATE (t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im)
      DEALLOCATE (kernel_of_k, dkernel_of_dk)

!$OMP END PARALLEL

      vdW_xc_energy = vdW_xc_energy*grid%vol*0.5_dp

      IF (use_virial) THEN
         DO l = 1, 3
            DO m = 1, (l - 1)
               virial%pv_xc(l, m) = virial%pv_xc(l, m) + virial_thread(l, m)
               virial%pv_xc(m, l) = virial%pv_xc(l, m)
            END DO
            m = l
            virial%pv_xc(l, m) = virial%pv_xc(l, m) + virial_thread(l, m)
         END DO
      END IF

      CALL timestop(handle)

   END SUBROUTINE vdW_energy

! **************************************************************************************************
!> \brief This routine finds the non-local correlation contribution to the potential
!> (i.e. the derivative of the non-local piece of the energy with respect to
!> density) given in SOLER equation 10.  The u_alpha(k) functions were found
!> while calculating the energy. They are passed in as the matrix u_vdW.
!> Most of the required derivatives were calculated in the "get_q0_on_grid"
!> routine, but the derivative of the interpolation polynomials, P_alpha(q),
!> (SOLER equation 3) with respect to q is interpolated here, along with the
!> polynomials themselves.
!> \param q0 ...
!> \param dq0_drho ...
!> \param dq0_dgradrho ...
!> \param total_rho ...
!> \param u_vdW ...
!> \param potential ...
!> \param h_prefactor ...
!> \param dispersion_env ...
!> \param drho ...
!> \param dvol ...
!> \param virial ...
!> \par History
!> OpenMP added: Aug 2016  MTucker
! **************************************************************************************************
   SUBROUTINE get_potential(q0, dq0_drho, dq0_dgradrho, total_rho, u_vdW, potential, h_prefactor, &
                            dispersion_env, drho, dvol, virial)

      REAL(dp), DIMENSION(:), INTENT(in)                 :: q0, dq0_drho, dq0_dgradrho, total_rho
      REAL(dp), DIMENSION(:, :), INTENT(in)              :: u_vdW
      REAL(dp), DIMENSION(:), INTENT(out)                :: potential, h_prefactor
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      REAL(dp), DIMENSION(:, :), INTENT(in), OPTIONAL    :: drho
      REAL(dp), INTENT(IN), OPTIONAL                     :: dvol
      TYPE(virial_type), OPTIONAL, POINTER               :: virial

      CHARACTER(len=*), PARAMETER                        :: routineN = 'get_potential'

      INTEGER                                            :: handle, i_grid, l, m, nl_type, nqs, P_i, &
                                                            q, q_hi, q_low
      LOGICAL                                            :: use_virial
      REAL(dp)                                           :: a, b, b_value, c, const, d, dP_dq0, dq, &
                                                            dq_6, e, f, P, prefactor, tmp_1_2, &
                                                            tmp_1_4, tmp_3_4
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: y
      REAL(dp), DIMENSION(3, 3)                          :: virial_thread
      REAL(dp), DIMENSION(:), POINTER                    :: q_mesh
      REAL(dp), DIMENSION(:, :), POINTER                 :: d2y_dx2

      CALL timeset(routineN, handle)

      use_virial = PRESENT(virial)
      CPASSERT(.NOT. use_virial .OR. PRESENT(drho))
      CPASSERT(.NOT. use_virial .OR. PRESENT(dvol))

      virial_thread(:, :) = 0.0_dp ! always initialize to avoid floating point exceptions in OMP REDUCTION
      b_value = dispersion_env%b_value
      const = 1.0_dp/(3.0_dp*b_value**(3.0_dp/2.0_dp)*pi**(5.0_dp/4.0_dp))
      potential = 0.0_dp
      h_prefactor = 0.0_dp

      d2y_dx2 => dispersion_env%d2y_dx2
      q_mesh => dispersion_env%q_mesh
      nqs = dispersion_env%nqs
      nl_type = dispersion_env%nl_type

!$OMP PARALLEL DEFAULT( NONE )                                         &
!$OMP           SHARED( nqs, u_vdW, q_mesh, q0, d2y_dx2, nl_type       &
!$OMP                 , potential, h_prefactor                         &
!$OMP                 , dq0_drho, dq0_dgradrho, total_rho, const       &
!$OMP                 , use_virial, drho, dvol, virial                 &
!$OMP                 )                                                &
!$OMP          PRIVATE( y                                              &
!$OMP                 , q_low, q_hi, q, dq, dq_6, A, b, c, d, e, f     &
!$OMP                 , P_i, dP_dq0, P, prefactor, l, m                &
!$OMP                 , tmp_1_2, tmp_1_4, tmp_3_4                      &
!$OMP                 )                                                &
!$OMP        REDUCTION(+: virial_thread                                &
!$OMP                 )

      ALLOCATE (y(nqs))

!$OMP DO
      DO i_grid = 1, SIZE(u_vdW, 1)
         q_low = 1
         q_hi = nqs
         ! Figure out which bin our value of q0 is in in the q_mesh
         DO WHILE ((q_hi - q_low) > 1)
            q = INT((q_hi + q_low)/2)
            IF (q_mesh(q) > q0(i_grid)) THEN
               q_hi = q
            ELSE
               q_low = q
            END IF
         END DO
         IF (q_hi == q_low) CPABORT("get_potential:  qhi == qlow")

         dq = q_mesh(q_hi) - q_mesh(q_low)
         dq_6 = dq/6.0_dp

         a = (q_mesh(q_hi) - q0(i_grid))/dq
         b = (q0(i_grid) - q_mesh(q_low))/dq
         c = (a**3 - a)*dq*dq_6
         d = (b**3 - b)*dq*dq_6
         e = (3.0_dp*a**2 - 1.0_dp)*dq_6
         f = (3.0_dp*b**2 - 1.0_dp)*dq_6

         DO P_i = 1, nqs
            y = 0.0_dp
            y(P_i) = 1.0_dp
            dP_dq0 = (y(q_hi) - y(q_low))/dq - e*d2y_dx2(P_i, q_low) + f*d2y_dx2(P_i, q_hi)
            P = a*y(q_low) + b*y(q_hi) + c*d2y_dx2(P_i, q_low) + d*d2y_dx2(P_i, q_hi)
            !! The first term in equation 13 of SOLER
            SELECT CASE (nl_type)
            CASE DEFAULT
               CPABORT("Unknown vdW-DF functional")
            CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
               potential(i_grid) = potential(i_grid) + u_vdW(i_grid, P_i)*(P + dP_dq0*dq0_drho(i_grid))
               prefactor = u_vdW(i_grid, P_i)*dP_dq0*dq0_dgradrho(i_grid)
            CASE (vdw_nl_RVV10)
               IF (total_rho(i_grid) > epsr) THEN
                  tmp_1_2 = SQRT(total_rho(i_grid))
                  tmp_1_4 = SQRT(tmp_1_2) ! == total_rho(i_grid)**(1.0_dp/4.0_dp)
                  tmp_3_4 = tmp_1_4*tmp_1_4*tmp_1_4 ! == total_rho(i_grid)**(3.0_dp/4.0_dp)
                  potential(i_grid) = potential(i_grid) &
                                      + u_vdW(i_grid, P_i)*(const*0.75_dp/tmp_1_4*P &
                                                            + const*tmp_3_4*dP_dq0*dq0_drho(i_grid))
                  prefactor = u_vdW(i_grid, P_i)*const*tmp_3_4*dP_dq0*dq0_dgradrho(i_grid)
               ELSE
                  prefactor = 0.0_dp
               END IF
            END SELECT
            IF (q0(i_grid) /= q_mesh(nqs)) THEN
               h_prefactor(i_grid) = h_prefactor(i_grid) + prefactor
            END IF

            IF (use_virial .AND. ABS(prefactor) > 0.0_dp) THEN
               SELECT CASE (nl_type)
               CASE DEFAULT
                  ! do nothing
               CASE (vdw_nl_RVV10)
                  prefactor = 0.5_dp*prefactor
               END SELECT
               prefactor = prefactor*dvol
               DO l = 1, 3
                  DO m = 1, l
                     virial_thread(l, m) = virial_thread(l, m) - prefactor*drho(i_grid, l)*drho(i_grid, m)
                  END DO
               END DO
            END IF

         END DO ! P_i = 1, nqs
      END DO ! i_grid = 1, SIZE(u_vdW, 1)
!$OMP END DO

      DEALLOCATE (y)
!$OMP END PARALLEL

      IF (use_virial) THEN
         DO l = 1, 3
            DO m = 1, (l - 1)
               virial%pv_xc(l, m) = virial%pv_xc(l, m) + virial_thread(l, m)
               virial%pv_xc(m, l) = virial%pv_xc(l, m)
            END DO
            m = l
            virial%pv_xc(l, m) = virial%pv_xc(l, m) + virial_thread(l, m)
         END DO
      END IF

      CALL timestop(handle)
   END SUBROUTINE get_potential

! **************************************************************************************************
!> \brief calculates exponent = sum(from i=1 to hi, ((alpha)**i)/i) ) without <<< calling power >>>
!> \param hi = upper index for sum
!> \param alpha ...
!> \param exponent = output value
!> \par History
!>     Created:  MTucker, Aug 2016
! **************************************************************************************************
   ELEMENTAL SUBROUTINE calculate_exponent(hi, alpha, exponent)
      INTEGER, INTENT(in)                                :: hi
      REAL(dp), INTENT(in)                               :: alpha
      REAL(dp), INTENT(out)                              :: exponent

      INTEGER                                            :: i
      REAL(dp)                                           :: multiplier

      multiplier = alpha
      exponent = alpha

      DO i = 2, hi
         multiplier = multiplier*alpha
         exponent = exponent + (multiplier/i)
      END DO
   END SUBROUTINE calculate_exponent

! **************************************************************************************************
!> \brief calculate exponent = sum(from i=1 to hi, ((alpha)**i)/i) )  without calling power
!>        also calculates derivative using similar series
!> \param hi = upper index for sum
!> \param alpha ...
!> \param exponent = output value
!> \param derivative ...
!> \par History
!>     Created:  MTucker, Aug 2016
! **************************************************************************************************
   ELEMENTAL SUBROUTINE calculate_exponent_derivative(hi, alpha, exponent, derivative)
      INTEGER, INTENT(in)                                :: hi
      REAL(dp), INTENT(in)                               :: alpha
      REAL(dp), INTENT(out)                              :: exponent, derivative

      INTEGER                                            :: i
      REAL(dp)                                           :: multiplier

      derivative = 0.0d0
      multiplier = 1.0d0
      exponent = 0.0d0

      DO i = 1, hi
         derivative = derivative + multiplier
         multiplier = multiplier*alpha
         exponent = exponent + (multiplier/i)
      END DO
   END SUBROUTINE calculate_exponent_derivative

   !! This routine first calculates the q value defined in (DION equations 11 and 12), then
   !! saturates it according to (SOLER equation 5).
! **************************************************************************************************
!> \brief This routine first calculates the q value defined in (DION equations 11 and 12), then
!> saturates it according to (SOLER equation 5).
!> \param total_rho ...
!> \param gradient_rho ...
!> \param q0 ...
!> \param dq0_drho ...
!> \param dq0_dgradrho ...
!> \param dispersion_env ...
! **************************************************************************************************
   SUBROUTINE get_q0_on_grid_vdw(total_rho, gradient_rho, q0, dq0_drho, dq0_dgradrho, dispersion_env)
      !!
      !! more specifically it calculates the following
      !!
      !!     q0(ir) = q0 as defined above
      !!     dq0_drho(ir) = total_rho * d q0 /d rho
      !!     dq0_dgradrho = total_rho / |gradient_rho| * d q0 / d |gradient_rho|
      !!
      REAL(dp), INTENT(IN)                               :: total_rho(:), gradient_rho(:, :)
      REAL(dp), INTENT(OUT)                              :: q0(:), dq0_drho(:), dq0_dgradrho(:)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER, PARAMETER                                 :: m_cut = 12
      REAL(dp), PARAMETER :: LDA_A = 0.031091_dp, LDA_a1 = 0.2137_dp, LDA_b1 = 7.5957_dp, &
         LDA_b2 = 3.5876_dp, LDA_b3 = 1.6382_dp, LDA_b4 = 0.49294_dp

      INTEGER                                            :: i_grid
      REAL(dp)                                           :: dq0_dq, exponent, gradient_correction, &
                                                            kF, LDA_1, LDA_2, q, q__q_cut, q_cut, &
                                                            q_min, r_s, sqrt_r_s, Z_ab

      q_cut = dispersion_env%q_cut
      q_min = dispersion_env%q_min
      SELECT CASE (dispersion_env%nl_type)
      CASE DEFAULT
         CPABORT("Unknown vdW-DF functional")
      CASE (vdw_nl_DRSLL)
         Z_ab = -0.8491_dp
      CASE (vdw_nl_LMKLL)
         Z_ab = -1.887_dp
      END SELECT

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(total_rho, gradient_rho, q0, dq0_drho, dq0_dgradrho, q_cut, q_min, Z_ab) &
!$OMP             PRIVATE(dq0_dq, exponent, gradient_correction, kF, LDA_1, LDA_2, q, q__q_cut, r_s, sqrt_r_s)
      DO i_grid = 1, SIZE(total_rho)

         !! This prevents numerical problems.  If the charge density is negative (an
         !! unphysical situation), we simply treat it as very small.  In that case,
         !! q0 will be very large and will be saturated.  For a saturated q0 the derivative
         !! dq0_dq will be 0 so we set q0 = q_cut and dq0_drho = dq0_dgradrho = 0 and go on
         !! to the next point.
         !! ------------------------------------------------------------------------------------
         IF (total_rho(i_grid) < epsr) THEN
            q0(i_grid) = q_cut
            dq0_drho(i_grid) = 0.0_dp
            dq0_dgradrho(i_grid) = 0.0_dp
            CYCLE
         END IF
         !! ------------------------------------------------------------------------------------
         !! Calculate some intermediate values needed to find q
         !! ------------------------------------------------------------------------------------
         kF = (3.0_dp*pi*pi*total_rho(i_grid))**(1.0_dp/3.0_dp)
         r_s = (3.0_dp/(4.0_dp*pi*total_rho(i_grid)))**(1.0_dp/3.0_dp)
         sqrt_r_s = SQRT(r_s)

         gradient_correction = -Z_ab/(36.0_dp*kF*total_rho(i_grid)**2) &
                               *(gradient_rho(i_grid, 1)**2 + gradient_rho(i_grid, 2)**2 + gradient_rho(i_grid, 3)**2)

         LDA_1 = 8.0_dp*pi/3.0_dp*(LDA_A*(1.0_dp + LDA_a1*r_s))
         LDA_2 = 2.0_dp*LDA_A*(LDA_b1*sqrt_r_s + LDA_b2*r_s + LDA_b3*r_s*sqrt_r_s + LDA_b4*r_s*r_s)
         !! ---------------------------------------------------------------
         !! This is the q value defined in equations 11 and 12 of DION
         !! ---------------------------------------------------------------
         q = kF + LDA_1*LOG(1.0_dp + 1.0_dp/LDA_2) + gradient_correction
         !! ---------------------------------------------------------------
         !! Here, we calculate q0 by saturating q according to equation 5 of SOLER.  Also, we find
         !! the derivative dq0_dq needed for the derivatives dq0_drho and dq0_dgradrh0 discussed below.
         !! ---------------------------------------------------------------------------------------
         q__q_cut = q/q_cut
         CALL calculate_exponent_derivative(m_cut, q__q_cut, exponent, dq0_dq)
         q0(i_grid) = q_cut*(1.0_dp - EXP(-exponent))
         dq0_dq = dq0_dq*EXP(-exponent)
         !! ---------------------------------------------------------------------------------------
         !! This is to handle a case with q0 too small.  We simply set it to the smallest q value in
         !! out q_mesh.  Hopefully this doesn't get used often (ever)
         !! ---------------------------------------------------------------------------------------
         IF (q0(i_grid) < q_min) THEN
            q0(i_grid) = q_min
         END IF
         !! ---------------------------------------------------------------------------------------
         !! Here we find derivatives.  These are actually the density times the derivative of q0 with respect
         !! to rho and gradient_rho.  The density factor comes in since we are really differentiating
         !! theta = (rho)*P(q0) with respect to density (or its gradient) which will be
         !! dtheta_drho = P(q0) + dP_dq0 * [rho * dq0_dq * dq_drho]   and
         !! dtheta_dgradient_rho =  dP_dq0  * [rho * dq0_dq * dq_dgradient_rho]
         !! The parts in square brackets are what is calculated here.  The dP_dq0 term will be interpolated
         !! later.  There should actually be a factor of the magnitude of the gradient in the gradient_rho derivative
         !! but that cancels out when we differentiate the magnitude of the gradient with respect to a particular
         !! component.
         !! ------------------------------------------------------------------------------------------------

         dq0_drho(i_grid) = dq0_dq*(kF/3.0_dp - 7.0_dp/3.0_dp*gradient_correction &
                                    - 8.0_dp*pi/9.0_dp*LDA_A*LDA_a1*r_s*LOG(1.0_dp + 1.0_dp/LDA_2) &
                                    + LDA_1/(LDA_2*(1.0_dp + LDA_2)) &
                                    *(2.0_dp*LDA_A*(LDA_b1/6.0_dp*sqrt_r_s + LDA_b2/3.0_dp*r_s + LDA_b3/2.0_dp*r_s*sqrt_r_s &
                                                    + 2.0_dp*LDA_b4/3.0_dp*r_s**2)))

         dq0_dgradrho(i_grid) = total_rho(i_grid)*dq0_dq*2.0_dp*(-Z_ab)/(36.0_dp*kF*total_rho(i_grid)**2)

      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE get_q0_on_grid_vdw

! **************************************************************************************************
!> \brief ...
!> \param total_rho ...
!> \param gradient_rho ...
!> \param q0 ...
!> \param dq0_drho ...
!> \param dq0_dgradrho ...
!> \param dispersion_env ...
! **************************************************************************************************
   SUBROUTINE get_q0_on_grid_rvv10(total_rho, gradient_rho, q0, dq0_drho, dq0_dgradrho, dispersion_env)
      !!
      !! more specifically it calculates the following
      !!
      !!     q0(ir) = q0 as defined above
      !!     dq0_drho(ir) = total_rho * d q0 /d rho
      !!     dq0_dgradrho = total_rho / |gradient_rho| * d q0 / d |gradient_rho|
      !!
      REAL(dp), INTENT(IN)                               :: total_rho(:), gradient_rho(:, :)
      REAL(dp), INTENT(OUT)                              :: q0(:), dq0_drho(:), dq0_dgradrho(:)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER, PARAMETER                                 :: m_cut = 12

      INTEGER                                            :: i_grid
      REAL(dp)                                           :: b_value, C_value, dk_dn, dq0_dq, dw0_dn, &
                                                            exponent, gmod2, k, mod_grad, q, &
                                                            q__q_cut, q_cut, q_min, w0, wg2, wp2

      q_cut = dispersion_env%q_cut
      q_min = dispersion_env%q_min
      b_value = dispersion_env%b_value
      C_value = dispersion_env%c_value

!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(total_rho, gradient_rho, q0, dq0_drho, dq0_dgradrho, q_cut, q_min, b_value, C_value) &
!$OMP             PRIVATE(dk_dn, dq0_dq, dw0_dn, exponent, gmod2, k, mod_grad, q, q__q_cut, w0, wg2, wp2)
      DO i_grid = 1, SIZE(total_rho)

         gmod2 = gradient_rho(i_grid, 1)**2 + gradient_rho(i_grid, 2)**2 + gradient_rho(i_grid, 3)**2

         !if (total_rho(i_grid) > epsr .and. gmod2 > epsr) cycle
         IF (total_rho(i_grid) > epsr) THEN

            !! Calculate some intermediate values needed to find q
            !! ------------------------------------------------------------------------------------
            mod_grad = SQRT(gmod2)

            wp2 = 16.0_dp*pi*total_rho(i_grid)
            wg2 = 4_dp*C_value*(mod_grad/total_rho(i_grid))**4

            k = b_value*3.0_dp*pi*((total_rho(i_grid)/(9.0_dp*pi))**(1.0_dp/6.0_dp))
            w0 = SQRT(wg2 + wp2/3.0_dp)

            q = w0/k

            !! Here, we calculate q0 by saturating q according
            !! ---------------------------------------------------------------------------------------
            q__q_cut = q/q_cut
            CALL calculate_exponent_derivative(m_cut, q__q_cut, exponent, dq0_dq)
            q0(i_grid) = q_cut*(1.0_dp - EXP(-exponent))
            dq0_dq = dq0_dq*EXP(-exponent)

            !! ---------------------------------------------------------------------------------------
            IF (q0(i_grid) < q_min) THEN
               q0(i_grid) = q_min
            END IF

            !!---------------------------------Final values---------------------------------
            dw0_dn = 1.0_dp/(2.0_dp*w0)*(16.0_dp/3.0_dp*pi - 4.0_dp*wg2/total_rho(i_grid))
            dk_dn = k/(6.0_dp*total_rho(i_grid))

            dq0_drho(i_grid) = dq0_dq*1.0_dp/(k**2.0)*(dw0_dn*k - dk_dn*w0)
            IF (gmod2 > 0.0_dp) THEN
               dq0_dgradrho(i_grid) = dq0_dq*1.0_dp/(2.0_dp*k*w0)*4.0_dp*wg2/gmod2
            ELSE
               dq0_dgradrho(i_grid) = 0.0_dp
            END IF
         ELSE
            q0(i_grid) = q_cut
            dq0_drho(i_grid) = 0.0_dp
            dq0_dgradrho(i_grid) = 0.0_dp
         END IF

      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE get_q0_on_grid_rvv10

! **************************************************************************************************
!> \brief ...
!> \param total_rho ...
!> \param gradient_rho ...
!> \param q0 ...
!> \param dispersion_env ...
! **************************************************************************************************
   SUBROUTINE get_q0_on_grid_eo_vdw(total_rho, gradient_rho, q0, dispersion_env)

      REAL(dp), INTENT(IN)                               :: total_rho(:), gradient_rho(:, :)
      REAL(dp), INTENT(OUT)                              :: q0(:)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER, PARAMETER                                 :: m_cut = 12
      REAL(dp), PARAMETER :: LDA_A = 0.031091_dp, LDA_a1 = 0.2137_dp, LDA_b1 = 7.5957_dp, &
         LDA_b2 = 3.5876_dp, LDA_b3 = 1.6382_dp, LDA_b4 = 0.49294_dp

      INTEGER                                            :: i_grid
      REAL(dp)                                           :: exponent, gradient_correction, kF, &
                                                            LDA_1, LDA_2, q, q__q_cut, q_cut, &
                                                            q_min, r_s, sqrt_r_s, Z_ab

      q_cut = dispersion_env%q_cut
      q_min = dispersion_env%q_min
      SELECT CASE (dispersion_env%nl_type)
      CASE DEFAULT
         CPABORT("Unknown vdW-DF functional")
      CASE (vdw_nl_DRSLL)
         Z_ab = -0.8491_dp
      CASE (vdw_nl_LMKLL)
         Z_ab = -1.887_dp
      END SELECT

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(total_rho, gradient_rho, q0, q_cut, q_min, Z_ab) &
!$OMP             PRIVATE(exponent, gradient_correction, kF, LDA_1, LDA_2, q, q__q_cut, r_s, sqrt_r_s)
      DO i_grid = 1, SIZE(total_rho)
         !! This prevents numerical problems.  If the charge density is negative (an
         !! unphysical situation), we simply treat it as very small.  In that case,
         !! q0 will be very large and will be saturated.  For a saturated q0 the derivative
         !! dq0_dq will be 0 so we set q0 = q_cut and dq0_drho = dq0_dgradrho = 0 and go on
         !! to the next point.
         !! ------------------------------------------------------------------------------------
         IF (total_rho(i_grid) < epsr) THEN
            q0(i_grid) = q_cut
            CYCLE
         END IF
         !! ------------------------------------------------------------------------------------
         !! Calculate some intermediate values needed to find q
         !! ------------------------------------------------------------------------------------
         kF = (3.0_dp*pi*pi*total_rho(i_grid))**(1.0_dp/3.0_dp)
         r_s = (3.0_dp/(4.0_dp*pi*total_rho(i_grid)))**(1.0_dp/3.0_dp)
         sqrt_r_s = SQRT(r_s)

         gradient_correction = -Z_ab/(36.0_dp*kF*total_rho(i_grid)**2) &
                               *(gradient_rho(i_grid, 1)**2 + gradient_rho(i_grid, 2)**2 + gradient_rho(i_grid, 3)**2)

         LDA_1 = 8.0_dp*pi/3.0_dp*(LDA_A*(1.0_dp + LDA_a1*r_s))
         LDA_2 = 2.0_dp*LDA_A*(LDA_b1*sqrt_r_s + LDA_b2*r_s + LDA_b3*r_s*sqrt_r_s + LDA_b4*r_s*r_s)
         !! ------------------------------------------------------------------------------------
         !! This is the q value defined in equations 11 and 12 of DION
         !! ---------------------------------------------------------------
         q = kF + LDA_1*LOG(1.0_dp + 1.0_dp/LDA_2) + gradient_correction

         !! ---------------------------------------------------------------
         !! Here, we calculate q0 by saturating q according to equation 5 of SOLER.  Also, we find
         !! the derivative dq0_dq needed for the derivatives dq0_drho and dq0_dgradrh0 discussed below.
         !! ---------------------------------------------------------------------------------------
         q__q_cut = q/q_cut
         CALL calculate_exponent(m_cut, q__q_cut, exponent)
         q0(i_grid) = q_cut*(1.0_dp - EXP(-exponent))

         !! ---------------------------------------------------------------------------------------
         !! This is to handle a case with q0 too small.  We simply set it to the smallest q value in
         !! out q_mesh.  Hopefully this doesn't get used often (ever)
         !! ---------------------------------------------------------------------------------------
         IF (q0(i_grid) < q_min) THEN
            q0(i_grid) = q_min
         END IF
      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE get_q0_on_grid_eo_vdw

! **************************************************************************************************
!> \brief ...
!> \param total_rho ...
!> \param gradient_rho ...
!> \param q0 ...
!> \param dispersion_env ...
! **************************************************************************************************
   SUBROUTINE get_q0_on_grid_eo_rvv10(total_rho, gradient_rho, q0, dispersion_env)

      REAL(dp), INTENT(IN)                               :: total_rho(:), gradient_rho(:, :)
      REAL(dp), INTENT(OUT)                              :: q0(:)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER, PARAMETER                                 :: m_cut = 12

      INTEGER                                            :: i_grid
      REAL(dp)                                           :: b_value, C_value, exponent, gmod2, k, q, &
                                                            q__q_cut, q_cut, q_min, w0, wg2, wp2

      q_cut = dispersion_env%q_cut
      q_min = dispersion_env%q_min
      b_value = dispersion_env%b_value
      C_value = dispersion_env%c_value

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(total_rho, gradient_rho, q0, q_cut, q_min, b_value, C_value) &
!$OMP             PRIVATE(exponent, gmod2, k, q, q__q_cut, w0, wg2, wp2)
      DO i_grid = 1, SIZE(total_rho)

         gmod2 = gradient_rho(i_grid, 1)**2 + gradient_rho(i_grid, 2)**2 + gradient_rho(i_grid, 3)**2

         !if (total_rho(i_grid) > epsr .and. gmod2 > epsr) cycle
         IF (total_rho(i_grid) > epsr) THEN

            !! Calculate some intermediate values needed to find q
            !! ------------------------------------------------------------------------------------
            wp2 = 16.0_dp*pi*total_rho(i_grid)
            wg2 = 4_dp*C_value*(gmod2*gmod2)/(total_rho(i_grid)**4)

            k = b_value*3.0_dp*pi*((total_rho(i_grid)/(9.0_dp*pi))**(1.0_dp/6.0_dp))
            w0 = SQRT(wg2 + wp2/3.0_dp)

            q = w0/k

            !! Here, we calculate q0 by saturating q according
            !! ---------------------------------------------------------------------------------------
            q__q_cut = q/q_cut
            CALL calculate_exponent(m_cut, q__q_cut, exponent)
            q0(i_grid) = q_cut*(1.0_dp - EXP(-exponent))

            IF (q0(i_grid) < q_min) THEN
               q0(i_grid) = q_min
            END IF

         ELSE
            q0(i_grid) = q_cut
         END IF

      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE get_q0_on_grid_eo_rvv10

! **************************************************************************************************
!> \brief This routine is modeled after an algorithm from "Numerical Recipes in C" by Cambridge University
!> press, page 97.  It was adapted for Fortran, of course and for the problem at hand, in that it finds
!> the bin a particular x value is in and then loops over all the P_i functions so we only have to find
!> the bin once.
!> \param x ...
!> \param d2y_dx2 ...
!> \param evaluation_points ...
!> \param values ...
!> \par History
!>     OpenMP added: Aug 2016  MTucker
! **************************************************************************************************
   SUBROUTINE spline_interpolation(x, d2y_dx2, evaluation_points, values)
      REAL(dp), INTENT(in)                               :: x(:), d2y_dx2(:, :), evaluation_points(:)
      REAL(dp), INTENT(out)                              :: values(:, :)

      INTEGER                                            :: i_grid, index, lower_bound, &
                                                            Ngrid_points, Nx, P_i, upper_bound
      REAL(dp)                                           :: a, b, c, const, d, dx
      REAL(dp), ALLOCATABLE                              :: y(:)

      Nx = SIZE(x)
      Ngrid_points = SIZE(evaluation_points)

!$OMP PARALLEL DEFAULT( NONE )                                         &
!$OMP           SHARED( x, d2y_dx2, evaluation_points, values          &
!$OMP                 , Nx, Ngrid_points                               &
!$OMP                 )                                                &
!$OMP          PRIVATE( y, lower_bound, upper_bound, index             &
!$OMP                 , dx, const, A, b, c, d, P_i                     &
!$OMP                 )

      ALLOCATE (y(Nx))

!$OMP DO
      DO i_grid = 1, Ngrid_points
         lower_bound = 1
         upper_bound = Nx
         DO WHILE ((upper_bound - lower_bound) > 1)
            index = (upper_bound + lower_bound)/2
            IF (evaluation_points(i_grid) > x(index)) THEN
               lower_bound = index
            ELSE
               upper_bound = index
            END IF
         END DO

         dx = x(upper_bound) - x(lower_bound)
         const = dx*dx/6.0_dp

         a = (x(upper_bound) - evaluation_points(i_grid))/dx
         b = (evaluation_points(i_grid) - x(lower_bound))/dx
         c = (a**3 - a)*const
         d = (b**3 - b)*const

         DO P_i = 1, Nx
            y = 0
            y(P_i) = 1
            values(i_grid, P_i) = a*y(lower_bound) + b*y(upper_bound) &
                                  + (c*d2y_dx2(P_i, lower_bound) + d*d2y_dx2(P_i, upper_bound))
         END DO
      END DO
!$OMP END DO

      DEALLOCATE (y)
!$OMP END PARALLEL
   END SUBROUTINE spline_interpolation

! **************************************************************************************************
!> \brief Cache the lower spline interval index for each real-space grid point, with the
!>        convention of spline_interpolation: x(lower) < q0 <= x(lower + 1).
!> \param x Spline knots
!> \param q0 Values to interpolate
!> \param lower Lower index of each interval
! **************************************************************************************************
   SUBROUTINE spline_intervals(x, q0, lower)
      REAL(dp), INTENT(IN)                               :: x(:), q0(:)
      INTEGER(int_4), INTENT(OUT)                        :: lower(:)

      INTEGER                                            :: hi, i, lo, mid, nx

      nx = SIZE(x)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(x, q0, lower, nx) PRIVATE(hi, lo, mid)
      DO i = 1, SIZE(q0)
         lo = 1
         hi = nx
         DO WHILE (hi - lo > 1)
            mid = (hi + lo)/2
            IF (q0(i) > x(mid)) THEN
               lo = mid
            ELSE
               hi = mid
            END IF
         END DO
         lower(i) = lo
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE spline_intervals

! **************************************************************************************************
!> \brief Turn the intervals of spline_intervals into the convention of get_potential,
!>        x(lower) <= q0 < x(lower + 1), which is what its bisection gives: the two differ
!>        only for q0 at an interior knot (one interval to the right) and for NaN (last interval).
!> \param x Spline knots
!> \param q0 Values to interpolate
!> \param lower Lower interval index from spline_intervals on entry, for get_potential on exit
! **************************************************************************************************
   SUBROUTINE spline_intervals_backward(x, q0, lower)
      REAL(dp), INTENT(IN)                               :: x(:), q0(:)
      INTEGER(int_4), INTENT(INOUT)                      :: lower(:)

      INTEGER                                            :: i, lo, nx

      nx = SIZE(x)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(x, q0, lower, nx) PRIVATE(lo)
      DO i = 1, SIZE(q0)
         IF (IEEE_IS_NAN(q0(i))) THEN
            lower(i) = INT(nx - 1, KIND=int_4)
         ELSE
            lo = lower(i)
            ! q0 <= x(lo + 1) holds here unless lo == nx - 1, so >= means q0 is that knot
            IF (lo < nx - 1) THEN
               IF (q0(i) >= x(lo + 1)) lower(i) = INT(lo + 1, KIND=int_4)
            END IF
         END IF
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE spline_intervals_backward

! **************************************************************************************************
!> \brief Build one real-space DRSLL/LMKLL theta channel directly in the FFT buffer.
!> \param x Spline knots
!> \param d2y_dx2 Second derivatives of the spline basis
!> \param q0 Values to interpolate
!> \param rho Total density
!> \param lower Lower index of each forward interval
!> \param channel Spline basis function index
!> \param theta Theta channel
! **************************************************************************************************
   SUBROUTINE spline_theta_channel(x, d2y_dx2, q0, rho, lower, channel, theta)
      REAL(dp), INTENT(IN)                               :: x(:), d2y_dx2(:, :), q0(:), rho(:)
      INTEGER(int_4), INTENT(IN)                         :: lower(:)
      INTEGER, INTENT(IN)                                :: channel
      REAL(dp), INTENT(OUT)                              :: theta(:)

      INTEGER                                            :: hi, i, lo, nx
      REAL(dp)                                           :: a, b, c, const, d, dx, value, x_end, &
                                                            y_hi, y_lo
      REAL(dp), DIMENSION(SIZE(x)-1)                     :: dx2_6, dx_lo

      nx = SIZE(x)
      x_end = x(nx)
      ! interval widths and the factor dx*dx/6 of each interval
      DO lo = 1, nx - 1
         dx_lo(lo) = x(lo + 1) - x(lo)
         dx2_6(lo) = dx_lo(lo)*dx_lo(lo)/6.0_dp
      END DO
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(x, d2y_dx2, q0, rho, lower, channel, theta, nx, x_end, dx_lo, dx2_6) &
!$OMP             PRIVATE(hi, lo, A, b, c, const, d, dx, value, y_hi, y_lo)
      DO i = 1, SIZE(q0)
         lo = lower(i)
         ! saturated q0 at the last knot: a = 0, b = 1, c = d = 0, so the spline is exactly 0 or 1
         IF (q0(i) == x_end .AND. lo == nx - 1) THEN
            value = MERGE(1.0_dp, 0.0_dp, channel == nx)
            theta(i) = value*rho(i)
            CYCLE
         END IF
         hi = lo + 1
         dx = dx_lo(lo)
         const = dx2_6(lo)
         a = (x(hi) - q0(i))/dx
         b = (q0(i) - x(lo))/dx
         c = (a**3 - a)*const
         d = (b**3 - b)*const
         y_lo = MERGE(1.0_dp, 0.0_dp, channel == lo)
         y_hi = MERGE(1.0_dp, 0.0_dp, channel == hi)
         value = a*y_lo + b*y_hi + (c*d2y_dx2(channel, lo) + d*d2y_dx2(channel, hi))
         theta(i) = value*rho(i)
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE spline_theta_channel

! **************************************************************************************************
!> \brief Accumulate one inverse-transformed DRSLL/LMKLL channel in ascending channel order.
!> \param x Spline knots
!> \param d2y_dx2 Second derivatives of the spline basis
!> \param q0 Values to interpolate
!> \param dq0_drho Density derivative of q0
!> \param dq0_dgradrho Density-gradient derivative of q0
!> \param lower Lower index of each backward interval
!> \param channel Spline basis function index
!> \param u_vdw Inverse-transformed theta channel
!> \param potential Accumulated potential
!> \param h_prefactor Accumulated gradient prefactor
! **************************************************************************************************
   SUBROUTINE accumulate_vdw_potential(x, d2y_dx2, q0, dq0_drho, dq0_dgradrho, lower, channel, &
                                       u_vdw, potential, h_prefactor)
      REAL(dp), INTENT(IN)                               :: x(:), d2y_dx2(:, :), q0(:), dq0_drho(:), &
                                                            dq0_dgradrho(:)
      INTEGER(int_4), INTENT(IN)                         :: lower(:)
      INTEGER, INTENT(IN)                                :: channel
      REAL(dp), INTENT(IN)                               :: u_vdw(:)
      REAL(dp), INTENT(INOUT)                            :: potential(:), h_prefactor(:)

      INTEGER                                            :: hi, i, lo, nqs
      REAL(dp)                                           :: a, b, c, d, dP_dq0, dq, dq_6, e, f, P, &
                                                            prefactor, y_hi, y_lo
      REAL(dp), DIMENSION(SIZE(x)-1)                     :: dq_6_lo, dq_lo

      nqs = SIZE(x)
      ! interval widths and their sixths
      DO lo = 1, nqs - 1
         dq_lo(lo) = x(lo + 1) - x(lo)
         dq_6_lo(lo) = dq_lo(lo)/6.0_dp
      END DO
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(x, d2y_dx2, q0, dq0_drho, dq0_dgradrho, lower, channel, u_vdw, potential, h_prefactor, nqs) &
!$OMP             SHARED(dq_lo, dq_6_lo) &
!$OMP             PRIVATE(hi, lo, A, b, c, d, dP_dq0, dq, dq_6, e, f, P, prefactor, y_hi, y_lo)
      DO i = 1, SIZE(q0)
         lo = lower(i)
         ! saturated q0 at the last knot with zero q0 derivatives: P is exactly 0 or 1, dP_dq0 drops
         ! out of the potential, and h_prefactor is skipped at q0 == x(nqs) below anyway
         IF (q0(i) == x(nqs) .AND. lo == nqs - 1) THEN
            IF (dq0_drho(i) == 0.0_dp .AND. dq0_dgradrho(i) == 0.0_dp) THEN
               IF (channel == nqs) potential(i) = potential(i) + u_vdw(i)
               CYCLE
            END IF
         END IF
         hi = lo + 1
         dq = dq_lo(lo)
         dq_6 = dq_6_lo(lo)
         a = (x(hi) - q0(i))/dq
         b = (q0(i) - x(lo))/dq
         c = (a**3 - a)*dq*dq_6
         d = (b**3 - b)*dq*dq_6
         e = (3.0_dp*a**2 - 1.0_dp)*dq_6
         f = (3.0_dp*b**2 - 1.0_dp)*dq_6
         y_lo = MERGE(1.0_dp, 0.0_dp, channel == lo)
         y_hi = MERGE(1.0_dp, 0.0_dp, channel == hi)
         dP_dq0 = (y_hi - y_lo)/dq - e*d2y_dx2(channel, lo) + f*d2y_dx2(channel, hi)
         P = a*y_lo + b*y_hi + c*d2y_dx2(channel, lo) + d*d2y_dx2(channel, hi)
         potential(i) = potential(i) + u_vdw(i)*(P + dP_dq0*dq0_drho(i))
         prefactor = u_vdw(i)*dP_dq0*dq0_dgradrho(i)
         IF (q0(i) /= x(nqs)) THEN
            h_prefactor(i) = h_prefactor(i) + prefactor
         END IF
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE accumulate_vdw_potential

! **************************************************************************************************
!> \brief This routine is modeled after an algorithm from "Numerical Recipes in C" by Cambridge
!> University Press, pages 96-97.  It was adapted for Fortran and for the problem at hand.
!> \param x ...
!> \param d2y_dx2 ...
!> \par History
!>     OpenMP added: Aug 2016  MTucker
! **************************************************************************************************
   SUBROUTINE initialize_spline_interpolation(x, d2y_dx2)

      REAL(dp), INTENT(in)                               :: x(:)
      REAL(dp), INTENT(inout)                            :: d2y_dx2(:, :)

      INTEGER                                            :: index, Nx, P_i
      REAL(dp)                                           :: temp1, temp2
      REAL(dp), ALLOCATABLE                              :: temp_array(:), y(:)

      Nx = SIZE(x)

!$OMP PARALLEL DEFAULT( NONE )                  &
!$OMP           SHARED( x, d2y_dx2, Nx )        &
!$OMP          PRIVATE( temp_array, y           &
!$OMP                 , index, temp1, temp2     &
!$OMP                 )

      ALLOCATE (temp_array(Nx), y(Nx))

!$OMP DO
      DO P_i = 1, Nx
         !! In the Soler method, the polynomials that are interpolated are Kronecker delta functions
         !! at a particular q point.  So, we set all y values to 0 except the one corresponding to
         !! the particular function P_i.
         !! ----------------------------------------------------------------------------------------
         y = 0.0_dp
         y(P_i) = 1.0_dp
         !! ----------------------------------------------------------------------------------------

         d2y_dx2(P_i, 1) = 0.0_dp
         temp_array(1) = 0.0_dp
         DO index = 2, Nx - 1
            temp1 = (x(index) - x(index - 1))/(x(index + 1) - x(index - 1))
            temp2 = temp1*d2y_dx2(P_i, index - 1) + 2.0_dp
            d2y_dx2(P_i, index) = (temp1 - 1.0_dp)/temp2
            temp_array(index) = (y(index + 1) - y(index))/(x(index + 1) - x(index)) &
                                - (y(index) - y(index - 1))/(x(index) - x(index - 1))
            temp_array(index) = (6.0_dp*temp_array(index)/(x(index + 1) - x(index - 1)) &
                                 - temp1*temp_array(index - 1))/temp2
         END DO
         d2y_dx2(P_i, Nx) = 0.0_dp
         DO index = Nx - 1, 1, -1
            d2y_dx2(P_i, index) = d2y_dx2(P_i, index)*d2y_dx2(P_i, index + 1) + temp_array(index)
         END DO
      END DO
!$OMP END DO

      DEALLOCATE (temp_array, y)
!$OMP END PARALLEL

   END SUBROUTINE initialize_spline_interpolation

   ! **************************************************************************************************
   !! This routine is modeled after an algorithm from "Numerical Recipes in C" by Cambridge
   !! University Press, page 97.  Adapted for Fortran and the problem at hand.  This function is used to
   !! find the Phi_alpha_beta needed for equations 8 and 11 of SOLER.
! **************************************************************************************************
!> \brief ...
!> \param k ...
!> \param kernel_of_k ...
!> \param dispersion_env ...
!> \par History
!>     Optimised when adding OpenMP to vdw_energy (which calls this routine): Aug 2016 MTucker
! **************************************************************************************************
   SUBROUTINE interpolate_kernel(k, kernel_of_k, dispersion_env)
      REAL(dp), INTENT(in)                               :: k
      REAL(dp), INTENT(out)                              :: kernel_of_k(:, :)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER                                            :: k_i, Nr_points, q1_i, q2_i
      REAL(dp)                                           :: A, B, C, const, D, dk, r_max
      REAL(dp), DIMENSION(:, :, :), POINTER              :: d2phi_dk2, kernel

      Nr_points = dispersion_env%nr_points
      r_max = dispersion_env%r_max
      dk = dispersion_env%dk
      kernel => dispersion_env%kernel
      d2phi_dk2 => dispersion_env%d2phi_dk2

      !! Check to make sure that the kernel table we have is capable of dealing with this
      !! value of k.  If k is larger than Nr_points*2*pi/r_max then we can't perform the
      !! interpolation.  In that case, a kernel file should be generated with a larger number
      !! of radial points.
      !! -------------------------------------------------------------------------------------
      CPASSERT(k < Nr_points*dk)
      !! -------------------------------------------------------------------------------------
      !! This integer division figures out which bin k is in since the kernel
      !! is set on a uniform grid.
      k_i = INT(k/dk)

      !! Test to see if we are trying to interpolate a k that is one of the actual
      !! function points we have.  The value is just the value of the function in that
      !! case.
      !! ----------------------------------------------------------------------------------------
      IF (MOD(k, dk) == 0) THEN
         DO q1_i = 1, dispersion_env%Nqs
            DO q2_i = 1, q1_i
               kernel_of_k(q2_i, q1_i) = kernel(q2_i, q1_i, k_i)
               kernel_of_k(q1_i, q2_i) = kernel(q1_i, q2_i, k_i)
            END DO
         END DO
         RETURN
      END IF
      !! ----------------------------------------------------------------------------------------
      !! If we are not on a function point then we carry out the interpolation
      !! ----------------------------------------------------------------------------------------
      const = dk*dk/6.0_dp
      A = (dk*(k_i + 1.0_dp) - k)/dk
      B = (k - dk*k_i)/dk
      C = (A**3 - A)*const
      D = (B**3 - B)*const
      DO q1_i = 1, dispersion_env%Nqs
         DO q2_i = 1, q1_i
            kernel_of_k(q2_i, q1_i) = A*kernel(q2_i, q1_i, k_i) + B*kernel(q2_i, q1_i, k_i + 1) &
                                      + (C*d2phi_dk2(q2_i, q1_i, k_i) + D*d2phi_dk2(q2_i, q1_i, k_i + 1))
            kernel_of_k(q1_i, q2_i) = kernel_of_k(q2_i, q1_i)
         END DO
      END DO

   END SUBROUTINE interpolate_kernel

! **************************************************************************************************
!> \brief ...
!> \param k ...
!> \param dkernel_of_dk ...
!> \param dispersion_env ...
!> \par History
!>     Optimised when adding OpenMP to vdw_energy (which calls this routine): Aug 2016 MTucker
! **************************************************************************************************
   SUBROUTINE interpolate_dkernel_dk(k, dkernel_of_dk, dispersion_env)
      REAL(dp), INTENT(in)                               :: k
      REAL(dp), INTENT(out)                              :: dkernel_of_dk(:, :)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER                                            :: k_i, Nr_points, q1_i, q2_i
      REAL(dp)                                           :: A, B, dAdk, dBdk, dCdk, dDdk, dk, dk_6
      REAL(dp), DIMENSION(:, :, :), POINTER              :: d2phi_dk2, kernel

      Nr_points = dispersion_env%nr_points
      dk = dispersion_env%dk
      kernel => dispersion_env%kernel
      d2phi_dk2 => dispersion_env%d2phi_dk2
      dk_6 = dk/6.0_dp

      CPASSERT(k < Nr_points*dk)

      k_i = INT(k/dk)

      A = (dk*(k_i + 1.0_dp) - k)/dk
      B = (k - dk*k_i)/dk
      dAdk = -1.0_dp/dk
      dBdk = 1.0_dp/dk
      dCdk = -(3*A**2 - 1.0_dp)*dk_6
      dDdk = (3*B**2 - 1.0_dp)*dk_6
      DO q1_i = 1, dispersion_env%Nqs
         DO q2_i = 1, q1_i
            dkernel_of_dk(q2_i, q1_i) = dAdk*kernel(q2_i, q1_i, k_i) + dBdk*kernel(q2_i, q1_i, k_i + 1) &
                                        + dCdk*d2phi_dk2(q2_i, q1_i, k_i) + dDdk*d2phi_dk2(q2_i, q1_i, k_i + 1)
            dkernel_of_dk(q1_i, q2_i) = dkernel_of_dk(q2_i, q1_i)
         END DO
      END DO

   END SUBROUTINE interpolate_dkernel_dk

! **************************************************************************************************

END MODULE qs_dispersion_nonloc
