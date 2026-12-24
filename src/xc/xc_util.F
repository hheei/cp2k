!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief contains utility functions for the xc package
!> \par History
!>      03.2022 created [F. Stein]
!> \author Frederick Stein
! **************************************************************************************************
MODULE xc_util
   USE fft_real_rays,                   ONLY: fft_real_rays_pair_hermitian
   USE kinds,                           ONLY: dp,&
                                              int_8
   USE mathconstants,                   ONLY: gaussi,&
                                              twopi
   USE pw_grid_types,                   ONLY: FULLSPACE,&
                                              pw_grid_type
   USE pw_methods,                      ONLY: pw_axpy,&
                                              pw_copy,&
                                              pw_derive,&
                                              pw_laplace,&
                                              pw_transfer,&
                                              pw_zero
   USE pw_pool_types,                   ONLY: pw_pool_type
   USE pw_spline_utils,                 ONLY: &
        nn10_coeffs, nn10_deriv_coeffs, nn50_coeffs, nn50_deriv_coeffs, pw_nn_deriv_r, &
        pw_nn_smear_r, pw_spline2_deriv_g, pw_spline2_interpolate_values_g, pw_spline3_deriv_g, &
        pw_spline3_interpolate_values_g, pw_spline_scale_deriv, spline2_coeffs, &
        spline2_deriv_coeffs, spline3_coeffs, spline3_deriv_coeffs
   USE pw_types,                        ONLY: pw_c1d_gs_type,&
                                              pw_c3d_rs_type,&
                                              pw_r3d_rs_type
   USE xc_input_constants,              ONLY: &
        xc_deriv_nn10_smooth, xc_deriv_nn50_smooth, xc_deriv_pw, xc_deriv_spline2, &
        xc_deriv_spline2_smooth, xc_deriv_spline3, xc_deriv_spline3_smooth, xc_rho_nn10, &
        xc_rho_nn50, xc_rho_no_smooth, xc_rho_spline2_smooth, xc_rho_spline3_smooth
#include "../base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   PUBLIC :: xc_pw_smooth, xc_pw_laplace, xc_pw_divergence, xc_pw_derive, xc_requires_tmp_g, &
             xc_pw_gradient, xc_pw_can_spin_pair, xc_pw_gradient_spin_paired, &
             xc_pw_divergence_spin_paired
   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'xc_util'

   INTERFACE xc_pw_derive
      MODULE PROCEDURE xc_pw_derive_r3d_rs, xc_pw_derive_c1d_gs
   END INTERFACE

   INTERFACE xc_pw_laplace
      MODULE PROCEDURE xc_pw_laplace_r3d_rs, xc_pw_laplace_c1d_gs
   END INTERFACE

CONTAINS

! **************************************************************************************************
!> \brief ...
!> \param xc_deriv_id ...
!> \return ...
! **************************************************************************************************
   ELEMENTAL FUNCTION xc_requires_tmp_g(xc_deriv_id) RESULT(requires)
      INTEGER, INTENT(IN)                                :: xc_deriv_id
      LOGICAL                                            :: requires

      requires = (xc_deriv_id == xc_deriv_spline2) .OR. &
                 (xc_deriv_id == xc_deriv_spline3) .OR. &
                 (xc_deriv_id == xc_deriv_pw)
   END FUNCTION xc_requires_tmp_g

! **************************************************************************************************
!> \brief Returns true when a PW grid supports spin-paired C2C FFTs (NS-FULLSPACE CPU).
!> \param pw_grid plane-wave grid
!> \return .TRUE. on FULLSPACE non-spherical CPU grids without single-precision alltoall
! **************************************************************************************************
   LOGICAL FUNCTION xc_pw_can_spin_pair(pw_grid) RESULT(can_pair)
#if !defined(__OFFLOAD) || defined(__NO_OFFLOAD_FFT)
      USE fft_tools, ONLY: alltoall_sgl
#endif
      TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
      MARK_USED(pw_grid)
      can_pair = .FALSE.
#else
      can_pair = (.NOT. alltoall_sgl) .AND. (pw_grid%grid_span == FULLSPACE) .AND. &
                 (.NOT. pw_grid%spherical)
#endif
   END FUNCTION xc_pw_can_spin_pair

! **************************************************************************************************
!> \brief Computes Nyquist Miller index magnitudes and inverse cell matrix for exact G_eff.
!> \param pw_grid plane-wave grid
!> \param nyq npts(j)/2 on even axes, -1 on odd axes
!> \param h_inv inverse cell matrix (cell_h_inv = dh_inv / npts)
! **************************************************************************************************
   PURE SUBROUTINE pw_grid_nyquist_info(pw_grid, nyq, h_inv)
      TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
      INTEGER, DIMENSION(3), INTENT(OUT)                 :: nyq
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(OUT)        :: h_inv

      INTEGER                                            :: j

      DO j = 1, 3
         IF (MOD(pw_grid%npts(j), 2) == 0) THEN
            nyq(j) = pw_grid%npts(j)/2
         ELSE
            nyq(j) = -1
         END IF
         h_inv(j, :) = pw_grid%dh_inv(j, :)/REAL(pw_grid%npts(j), KIND=dp)
      END DO
   END SUBROUTINE pw_grid_nyquist_info

! **************************************************************************************************
!> \brief Multiplies a G-space spectrum by i * G_eff(idir), zeroing Nyquist Miller indices so
!>        conjugate symmetry is preserved for paired real fields on orthorhombic and oblique cells.
!> \param pw_grid plane-wave grid
!> \param nyq Nyquist Miller index magnitudes from pw_grid_nyquist_info
!> \param h_inv inverse cell matrix from pw_grid_nyquist_info
!> \param idir Cartesian derivative direction (1..3)
!> \param zin input G-space spectrum
!> \param zout output G-space spectrum (overwritten or accumulated)
!> \param accumulate if true, add to zout instead of overwriting
! **************************************************************************************************
   SUBROUTINE xc_pw_ig_mul(pw_grid, nyq, h_inv, idir, zin, zout, accumulate)
      TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
      INTEGER, DIMENSION(3), INTENT(IN)                  :: nyq
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: h_inv
      INTEGER, INTENT(IN)                                :: idir
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(IN)                                      :: zin
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(INOUT)                                   :: zout
      LOGICAL, INTENT(IN)                                :: accumulate

      COMPLEX(KIND=dp)                                   :: z
      INTEGER                                            :: idx, k1, k2, k3, n1, n2, n3, ng, nyq_d
      REAL(KIND=dp)                                      :: b1, b2, b3, g

      ng = SIZE(zin)
      IF (ng == 0) RETURN

      IF (pw_grid%orthorhombic) THEN
         nyq_d = nyq(idir)
         IF (accumulate) THEN
!$OMP PARALLEL DO IF(ng >= 8192) DEFAULT(NONE) SHARED(ng, pw_grid, zin, zout, idir, nyq_d) &
!$OMP PRIVATE(idx, g, z) SCHEDULE(STATIC)
            DO idx = 1, ng
               IF (ABS(pw_grid%g_hat(idir, idx)) == nyq_d) THEN
                  g = 0.0_dp
               ELSE
                  g = pw_grid%g(idir, idx)
               END IF
               z = zin(idx)
               zout(idx) = zout(idx) + CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
            END DO
!$OMP END PARALLEL DO
         ELSE
!$OMP PARALLEL DO IF(ng >= 8192) DEFAULT(NONE) SHARED(ng, pw_grid, zin, zout, idir, nyq_d) &
!$OMP PRIVATE(idx, g, z) SCHEDULE(STATIC)
            DO idx = 1, ng
               IF (ABS(pw_grid%g_hat(idir, idx)) == nyq_d) THEN
                  g = 0.0_dp
               ELSE
                  g = pw_grid%g(idir, idx)
               END IF
               z = zin(idx)
               zout(idx) = CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
            END DO
!$OMP END PARALLEL DO
         END IF
      ELSE
         n1 = nyq(1); n2 = nyq(2); n3 = nyq(3)
         b1 = twopi*h_inv(1, idir); b2 = twopi*h_inv(2, idir); b3 = twopi*h_inv(3, idir)
         IF (accumulate) THEN
!$OMP PARALLEL DO IF(ng >= 8192) DEFAULT(NONE) &
!$OMP SHARED(ng, pw_grid, zin, zout, idir, n1, n2, n3, b1, b2, b3) &
!$OMP PRIVATE(idx, g, z, k1, k2, k3) SCHEDULE(STATIC)
            DO idx = 1, ng
               k1 = pw_grid%g_hat(1, idx)
               k2 = pw_grid%g_hat(2, idx)
               k3 = pw_grid%g_hat(3, idx)
               IF (ABS(k1) == n1 .OR. ABS(k2) == n2 .OR. ABS(k3) == n3) THEN
                  IF (ABS(k1) == n1) k1 = 0
                  IF (ABS(k2) == n2) k2 = 0
                  IF (ABS(k3) == n3) k3 = 0
                  g = REAL(k1, dp)*b1 + REAL(k2, dp)*b2 + REAL(k3, dp)*b3
               ELSE
                  g = pw_grid%g(idir, idx)
               END IF
               z = zin(idx)
               zout(idx) = zout(idx) + CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
            END DO
!$OMP END PARALLEL DO
         ELSE
!$OMP PARALLEL DO IF(ng >= 8192) DEFAULT(NONE) &
!$OMP SHARED(ng, pw_grid, zin, zout, idir, n1, n2, n3, b1, b2, b3) &
!$OMP PRIVATE(idx, g, z, k1, k2, k3) SCHEDULE(STATIC)
            DO idx = 1, ng
               k1 = pw_grid%g_hat(1, idx)
               k2 = pw_grid%g_hat(2, idx)
               k3 = pw_grid%g_hat(3, idx)
               IF (ABS(k1) == n1 .OR. ABS(k2) == n2 .OR. ABS(k3) == n3) THEN
                  IF (ABS(k1) == n1) k1 = 0
                  IF (ABS(k2) == n2) k2 = 0
                  IF (ABS(k3) == n3) k3 = 0
                  g = REAL(k1, dp)*b1 + REAL(k2, dp)*b2 + REAL(k3, dp)*b3
               ELSE
                  g = pw_grid%g(idir, idx)
               END IF
               z = zin(idx)
               zout(idx) = CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
            END DO
!$OMP END PARALLEL DO
         END IF
      END IF
   END SUBROUTINE xc_pw_ig_mul

! **************************************************************************************************
!> \brief Spin-paired PW gradient for UKS on NS-FULLSPACE (3 C2C BWFFTs when Hermitian-pairing
!>        rho_ga/rho_gb via real_rays, else 1 C2C FWFFT + 3 C2C BWFFTs from rho_ra/rho_rb).
!> \param rho_ra alpha density in real space
!> \param rho_rb beta density in real space
!> \param tmp_g scratch G-space grid
!> \param pw_pool plane-wave pool
!> \param drho_a alpha gradient in real space
!> \param drho_b beta gradient in real space
!> \param rho_ga optional alpha density in G space
!> \param rho_gb optional beta density in G space
! **************************************************************************************************
   SUBROUTINE xc_pw_gradient_spin_paired(rho_ra, rho_rb, tmp_g, pw_pool, drho_a, drho_b, &
                                         rho_ga, rho_gb)
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_ra, rho_rb
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: tmp_g
      TYPE(pw_pool_type), INTENT(IN)                     :: pw_pool
      TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(INOUT)  :: drho_a, drho_b
      TYPE(pw_c1d_gs_type), INTENT(IN), OPTIONAL         :: rho_ga, rho_gb

      CHARACTER(LEN=*), PARAMETER :: routineN = 'xc_pw_gradient_spin_paired'

      COMPLEX(KIND=dp)                                   :: z
      INTEGER                                            :: handle, i, idir, j, k, lb1, lb2, lb3, &
                                                            ub1, ub2, ub3
      INTEGER(KIND=int_8)                                :: npts
      INTEGER, DIMENSION(3)                              :: nyq
      LOGICAL                                            :: use_g_pair
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_inv
      TYPE(pw_c1d_gs_type)                               :: z_g
      TYPE(pw_c3d_rs_type)                               :: tmp_c
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

      pw_grid => tmp_g%pw_grid
      CPASSERT(ASSOCIATED(rho_ra%pw_grid, pw_grid))
      CPASSERT(ASSOCIATED(rho_rb%pw_grid, pw_grid))
      CPASSERT(xc_pw_can_spin_pair(pw_grid))
      DO idir = 1, 3
         CPASSERT(ASSOCIATED(drho_a(idir)%pw_grid, pw_grid))
         CPASSERT(ASSOCIATED(drho_b(idir)%pw_grid, pw_grid))
      END DO

      CALL pw_grid_nyquist_info(pw_grid, nyq, h_inv)
      lb1 = pw_grid%bounds_local(1, 1); ub1 = pw_grid%bounds_local(2, 1)
      lb2 = pw_grid%bounds_local(1, 2); ub2 = pw_grid%bounds_local(2, 2)
      lb3 = pw_grid%bounds_local(1, 3); ub3 = pw_grid%bounds_local(2, 3)
      npts = INT(MAX(0, ub1 - lb1 + 1), KIND=int_8)* &
             INT(MAX(0, ub2 - lb2 + 1), KIND=int_8)* &
             INT(MAX(0, ub3 - lb3 + 1), KIND=int_8)

      CALL pw_pool%create_pw(tmp_c)
      CALL pw_pool%create_pw(z_g)

      use_g_pair = .FALSE.
      IF (PRESENT(rho_ga) .AND. PRESENT(rho_gb)) THEN
         IF (ASSOCIATED(rho_ga%pw_grid, pw_grid) .AND. ASSOCIATED(rho_gb%pw_grid, pw_grid) .AND. &
             ALLOCATED(pw_grid%para%real_rays)) THEN
            use_g_pair = pw_grid%para%real_rays%usable
         END IF
      END IF

      IF (use_g_pair) THEN
         CALL fft_real_rays_pair_hermitian(pw_grid%para%real_rays, rho_ga%array, rho_gb%array, &
                                           z_g%array)
      ELSE
         IF (npts > 0_int_8) THEN
!$OMP PARALLEL DO IF(npts >= 8192_int_8) DEFAULT(NONE) COLLAPSE(2) &
!$OMP SHARED(lb1, ub1, lb2, ub2, lb3, ub3, tmp_c, rho_ra, rho_rb) PRIVATE(i, j, k) SCHEDULE(STATIC)
            DO k = lb3, ub3
               DO j = lb2, ub2
                  DO i = lb1, ub1
                     tmp_c%array(i, j, k) = CMPLX(rho_ra%array(i, j, k), rho_rb%array(i, j, k), KIND=dp)
                  END DO
               END DO
            END DO
!$OMP END PARALLEL DO
         END IF

         CALL pw_transfer(tmp_c, z_g)
      END IF

      DO idir = 1, 3
         CALL xc_pw_ig_mul(pw_grid, nyq, h_inv, idir, z_g%array, tmp_g%array, accumulate=.FALSE.)
         CALL pw_transfer(tmp_g, tmp_c)

         IF (npts > 0_int_8) THEN
!$OMP PARALLEL DO IF(npts >= 8192_int_8) DEFAULT(NONE) COLLAPSE(2) &
!$OMP SHARED(lb1, ub1, lb2, ub2, lb3, ub3, tmp_c, drho_a, drho_b, idir) &
!$OMP PRIVATE(i, j, k, z) SCHEDULE(STATIC)
            DO k = lb3, ub3
               DO j = lb2, ub2
                  DO i = lb1, ub1
                     z = tmp_c%array(i, j, k)
                     drho_a(idir)%array(i, j, k) = REAL(z, KIND=dp)
                     drho_b(idir)%array(i, j, k) = AIMAG(z)
                  END DO
               END DO
            END DO
!$OMP END PARALLEL DO
         END IF
      END DO

      CALL pw_pool%give_back_pw(z_g)
      CALL pw_pool%give_back_pw(tmp_c)

      CALL timestop(handle)

   END SUBROUTINE xc_pw_gradient_spin_paired

! **************************************************************************************************
!> \brief Spin-paired PW divergence for UKS on NS-FULLSPACE (3 C2C FWFFTs + 1 C2C BWFFT).
!> \param pw_a alpha vector field in real space
!> \param pw_b beta vector field in real space
!> \param negated_a true if pw_a already carries the -1 sign
!> \param negated_b true if pw_b already carries the -1 sign
!> \param tmp_g scratch G-space grid
!> \param vxc_g scratch G-space accumulator grid
!> \param pw_pool plane-wave pool
!> \param vxc_a alpha XC potential (updated in place)
!> \param vxc_b beta XC potential (updated in place)
! **************************************************************************************************
   SUBROUTINE xc_pw_divergence_spin_paired(pw_a, pw_b, negated_a, negated_b, tmp_g, vxc_g, &
                                           pw_pool, vxc_a, vxc_b)
      TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(IN)     :: pw_a, pw_b
      LOGICAL, INTENT(IN)                                :: negated_a, negated_b
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: tmp_g, vxc_g
      TYPE(pw_pool_type), INTENT(IN)                     :: pw_pool
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: vxc_a, vxc_b

      CHARACTER(LEN=*), PARAMETER :: routineN = 'xc_pw_divergence_spin_paired'

      COMPLEX(KIND=dp)                                   :: z
      INTEGER                                            :: handle, i, idir, j, k, lb1, lb2, lb3, &
                                                            ub1, ub2, ub3
      INTEGER(KIND=int_8)                                :: npts
      INTEGER, DIMENSION(3)                              :: nyq
      REAL(KIND=dp)                                      :: sa, sb
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_inv
      TYPE(pw_c3d_rs_type)                               :: tmp_c
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

      pw_grid => vxc_g%pw_grid
      CPASSERT(ASSOCIATED(tmp_g%pw_grid, pw_grid))
      CPASSERT(ASSOCIATED(vxc_a%pw_grid, pw_grid))
      CPASSERT(ASSOCIATED(vxc_b%pw_grid, pw_grid))
      CPASSERT(xc_pw_can_spin_pair(pw_grid))
      DO idir = 1, 3
         CPASSERT(ASSOCIATED(pw_a(idir)%pw_grid, pw_grid))
         CPASSERT(ASSOCIATED(pw_b(idir)%pw_grid, pw_grid))
      END DO

      CALL pw_grid_nyquist_info(pw_grid, nyq, h_inv)
      sa = MERGE(1.0_dp, -1.0_dp, negated_a)
      sb = MERGE(1.0_dp, -1.0_dp, negated_b)
      lb1 = pw_grid%bounds_local(1, 1); ub1 = pw_grid%bounds_local(2, 1)
      lb2 = pw_grid%bounds_local(1, 2); ub2 = pw_grid%bounds_local(2, 2)
      lb3 = pw_grid%bounds_local(1, 3); ub3 = pw_grid%bounds_local(2, 3)
      npts = INT(MAX(0, ub1 - lb1 + 1), KIND=int_8)* &
             INT(MAX(0, ub2 - lb2 + 1), KIND=int_8)* &
             INT(MAX(0, ub3 - lb3 + 1), KIND=int_8)

      CALL pw_pool%create_pw(tmp_c)

      DO idir = 1, 3
         IF (npts > 0_int_8) THEN
!$OMP PARALLEL DO IF(npts >= 8192_int_8) DEFAULT(NONE) COLLAPSE(2) &
!$OMP SHARED(lb1, ub1, lb2, ub2, lb3, ub3, tmp_c, pw_a, pw_b, idir, sa, sb) &
!$OMP PRIVATE(i, j, k) SCHEDULE(STATIC)
            DO k = lb3, ub3
               DO j = lb2, ub2
                  DO i = lb1, ub1
                     tmp_c%array(i, j, k) = CMPLX(sa*pw_a(idir)%array(i, j, k), &
                                                  sb*pw_b(idir)%array(i, j, k), KIND=dp)
                  END DO
               END DO
            END DO
!$OMP END PARALLEL DO
         END IF

         CALL pw_transfer(tmp_c, tmp_g)
         CALL xc_pw_ig_mul(pw_grid, nyq, h_inv, idir, tmp_g%array, vxc_g%array, &
                           accumulate=(idir > 1))
      END DO

      CALL pw_transfer(vxc_g, tmp_c)

      IF (npts > 0_int_8) THEN
!$OMP PARALLEL DO IF(npts >= 8192_int_8) DEFAULT(NONE) COLLAPSE(2) &
!$OMP SHARED(lb1, ub1, lb2, ub2, lb3, ub3, tmp_c, vxc_a, vxc_b) &
!$OMP PRIVATE(i, j, k, z) SCHEDULE(STATIC)
         DO k = lb3, ub3
            DO j = lb2, ub2
               DO i = lb1, ub1
                  z = tmp_c%array(i, j, k)
                  vxc_a%array(i, j, k) = vxc_a%array(i, j, k) + REAL(z, KIND=dp)
                  vxc_b%array(i, j, k) = vxc_b%array(i, j, k) + AIMAG(z)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO
      END IF

      CALL pw_pool%give_back_pw(tmp_c)

      CALL timestop(handle)

   END SUBROUTINE xc_pw_divergence_spin_paired

! **************************************************************************************************
!> \brief ...
!> \param pw_in ...
!> \param pw_out ...
!> \param xc_smooth_id ...
! **************************************************************************************************
   SUBROUTINE xc_pw_smooth(pw_in, pw_out, xc_smooth_id)
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: pw_in
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: pw_out
      INTEGER, INTENT(IN)                                :: xc_smooth_id

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'xc_pw_smooth'

      INTEGER                                            :: handle

      CALL timeset(routineN, handle)

      SELECT CASE (xc_smooth_id)
      CASE (xc_rho_no_smooth)
         CALL pw_copy(pw_in, pw_out)
      CASE (xc_rho_spline2_smooth)
         CALL pw_zero(pw_out)
         CALL pw_nn_smear_r(pw_in=pw_in, &
                            pw_out=pw_out, &
                            coeffs=spline2_coeffs)
      CASE (xc_rho_spline3_smooth)
         CALL pw_zero(pw_out)
         CALL pw_nn_smear_r(pw_in=pw_in, &
                            pw_out=pw_out, &
                            coeffs=spline3_coeffs)
      CASE (xc_rho_nn10)
         CALL pw_zero(pw_out)
         CALL pw_nn_smear_r(pw_in=pw_in, &
                            pw_out=pw_out, &
                            coeffs=nn10_coeffs)
      CASE (xc_rho_nn50)
         CALL pw_zero(pw_out)
         CALL pw_nn_smear_r(pw_in=pw_in, &
                            pw_out=pw_out, &
                            coeffs=nn50_coeffs)
      CASE default
         CPABORT("Unsupported smoothing")
      END SELECT

      CALL timestop(handle)

   END SUBROUTINE xc_pw_smooth

! **************************************************************************************************
!> \brief ...
!> \param pw_r ...
!> \param pw_g ...
!> \param tmp_g ...
!> \param gradient ...
!> \param xc_deriv_method_id ...
! **************************************************************************************************
   SUBROUTINE xc_pw_gradient(pw_r, pw_g, tmp_g, gradient, xc_deriv_method_id)
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
      USE fft_gpu, ONLY: fft_gpu_pw_derivatives
#endif
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: pw_r
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: pw_g, tmp_g
      TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(INOUT)  :: gradient
      INTEGER, INTENT(IN)                                :: xc_deriv_method_id

      INTEGER                                            :: idir, ig

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
      IF (xc_deriv_method_id == xc_deriv_pw .AND. ASSOCIATED(pw_g%pw_grid, tmp_g%pw_grid)) THEN
         IF (fft_gpu_pw_derivatives(pw_g, gradient, divergence=.FALSE.)) RETURN
      END IF
#endif
      DO idir = 1, 3
         CALL pw_zero(gradient(idir))
         IF (xc_deriv_method_id == xc_deriv_pw .AND. ASSOCIATED(pw_g%pw_grid, tmp_g%pw_grid)) THEN
!$OMP PARALLEL DO IF(SIZE(pw_g%array) >= 8192) DEFAULT(NONE) SHARED(pw_g,tmp_g,idir) SCHEDULE(STATIC)
            DO ig = 1, SIZE(pw_g%array)
               tmp_g%array(ig) = gaussi*(pw_g%array(ig)*pw_g%pw_grid%g(idir, ig))
            END DO
!$OMP END PARALLEL DO
            CALL pw_transfer(tmp_g, gradient(idir))
         ELSE
            CALL xc_pw_derive(pw_r, tmp_g, gradient(idir), idir, xc_deriv_method_id, pw_g=pw_g)
         END IF
      END DO

   END SUBROUTINE xc_pw_gradient

   #:for kind in ["r3d_rs", "c1d_gs"]
! **************************************************************************************************
!> \brief Calculates the Laplacian of pw
!> \param pw on input: pw of which the Laplacian shall be calculated, on output if pw_out is absent: Laplacian of input
!> \param pw_pool ...
!> \param deriv_method_id ...
!> \param pw_out if present, save the Laplacian of pw here
!> \param tmp_g scratch grid in reciprocal space, used instead of the internal grid if given explicitly to save memory
! **************************************************************************************************
      SUBROUTINE xc_pw_laplace_${kind}$ (pw, pw_pool, deriv_method_id, pw_out, tmp_g)
         TYPE(pw_${kind}$_type), INTENT(INOUT)              :: pw
         TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
         INTEGER, INTENT(IN)                                :: deriv_method_id
         TYPE(pw_r3d_rs_type), INTENT(INOUT), OPTIONAL      :: pw_out
         TYPE(pw_c1d_gs_type), INTENT(IN), OPTIONAL         :: tmp_g

         CHARACTER(LEN=*), PARAMETER                        :: routineN = 'xc_pw_laplace'

         INTEGER                                            :: handle
         LOGICAL                                            :: owns_tmp_g
         TYPE(pw_c1d_gs_type)                               :: my_tmp_g

         CALL timeset(routineN, handle)

         SELECT CASE (deriv_method_id)
         CASE (xc_deriv_pw)

            IF (PRESENT(tmp_g)) my_tmp_g = tmp_g

            owns_tmp_g = .FALSE.
            IF (.NOT. ASSOCIATED(my_tmp_g%pw_grid)) THEN
               CALL pw_pool%create_pw(my_tmp_g)
               owns_tmp_g = .TRUE.
            END IF
            CALL pw_zero(my_tmp_g)
            #:if kind == "c1d_gs"
               CALL pw_copy(pw, my_tmp_g)
            #:else
               CALL pw_transfer(pw, my_tmp_g)
            #:endif

            CALL pw_laplace(my_tmp_g)

            IF (PRESENT(pw_out)) THEN
               CALL pw_transfer(my_tmp_g, pw_out)
            ELSE
               #:if kind == "c1d_gs"
                  CALL pw_copy(my_tmp_g, pw)
               #:else
                  CALL pw_transfer(my_tmp_g, pw)
               #:endif
            END IF
            IF (owns_tmp_g) THEN
               CALL pw_pool%give_back_pw(my_tmp_g)
            END IF
         CASE default
            CPABORT("Unsupported derivative method")
         END SELECT

         CALL timestop(handle)

      END SUBROUTINE xc_pw_laplace_${kind}$
   #:endfor

! **************************************************************************************************
!> \brief Calculates the divergence of pw_to_deriv
!> \param xc_deriv_method_id ...
!> \param pw_to_deriv ...
!> \param tmp_g ...
!> \param vxc_g ...
!> \param vxc_r ...
! **************************************************************************************************
   SUBROUTINE xc_pw_divergence(xc_deriv_method_id, pw_to_deriv, tmp_g, vxc_g, vxc_r)
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
      USE fft_gpu, ONLY: fft_gpu_pw_derivatives
#endif
      INTEGER, INTENT(IN)                                :: xc_deriv_method_id
      TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(INOUT)  :: pw_to_deriv
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: tmp_g, vxc_g
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: vxc_r

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'xc_pw_divergence'

      INTEGER                                            :: handle, idir, ig

      CALL timeset(routineN, handle)

      ! partial integration
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_FFT)
      IF (xc_deriv_method_id == xc_deriv_pw .AND. ASSOCIATED(tmp_g%pw_grid, vxc_g%pw_grid)) THEN
         IF (fft_gpu_pw_derivatives(tmp_g, pw_to_deriv, divergence=.TRUE.)) THEN
            CALL pw_axpy(pw_to_deriv(1), vxc_r)
            CALL timestop(handle)
            RETURN
         END IF
      END IF
#endif
      IF (xc_deriv_method_id /= xc_deriv_pw) THEN
         CALL pw_spline_scale_deriv(pw_to_deriv, transpose=.TRUE.)
      END IF

      IF (ASSOCIATED(vxc_g%pw_grid)) CALL pw_zero(vxc_g)

      DO idir = 1, 3
         IF (xc_deriv_method_id == xc_deriv_pw .AND. ASSOCIATED(tmp_g%pw_grid, vxc_g%pw_grid)) THEN
            CALL pw_transfer(pw_to_deriv(idir), tmp_g)
!$OMP PARALLEL DO IF(SIZE(tmp_g%array) >= 8192) DEFAULT(NONE) SHARED(tmp_g,vxc_g,idir) SCHEDULE(STATIC)
            DO ig = 1, SIZE(tmp_g%array)
               tmp_g%array(ig) = gaussi*(tmp_g%array(ig)*tmp_g%pw_grid%g(idir, ig))
               vxc_g%array(ig) = vxc_g%array(ig) + tmp_g%array(ig)
            END DO
!$OMP END PARALLEL DO
         ELSE
            CALL xc_pw_derive(pw_to_deriv(idir), tmp_g, vxc_r, idir, xc_deriv_method_id, copy_to_vxcr=.FALSE.)
            IF (ASSOCIATED(tmp_g%pw_grid) .AND. ASSOCIATED(vxc_g%pw_grid)) CALL pw_axpy(tmp_g, vxc_g)
         END IF
      END DO

      IF (ASSOCIATED(vxc_g%pw_grid)) THEN
         CALL pw_transfer(vxc_g, pw_to_deriv(1))
         CALL pw_axpy(pw_to_deriv(1), vxc_r)
      END IF

      CALL timestop(handle)

   END SUBROUTINE xc_pw_divergence

   #:for kind in ["r3d_rs", "c1d_gs"]
! **************************************************************************************************
!> \brief Calculates the derivative of a function on a planewave grid in a given direction
!> \param pw function to derive
!> \param tmp_g temporary grid in reciprocal space, only required if derivative method is pw or spline
!> \param vxc_r if tmp_g is not required, add derivative here
!> \param idir direction of derivative
!> \param xc_deriv_method_id ...
!> \param copy_to_vxcr ...
!> \param pw_g ...
! **************************************************************************************************
      SUBROUTINE xc_pw_derive_${kind}$ (pw, tmp_g, vxc_r, idir, xc_deriv_method_id, copy_to_vxcr, pw_g)
         TYPE(pw_${kind}$_type), INTENT(IN)                 :: pw
         TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: tmp_g
         TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: vxc_r
         INTEGER, INTENT(IN)                                :: idir, xc_deriv_method_id
         LOGICAL, INTENT(IN), OPTIONAL                      :: copy_to_vxcr
         TYPE(pw_c1d_gs_type), INTENT(IN), OPTIONAL         :: pw_g

         CHARACTER(LEN=*), PARAMETER                        :: routineN = 'xc_pw_derive'
         INTEGER, DIMENSION(3, 3), PARAMETER :: nd = RESHAPE([1, 0, 0, 0, 1, 0, 0, 0, 1], [3, 3])

         INTEGER                                            :: handle
         LOGICAL                                            :: my_copy_to_vxcr
         #:if kind=="c1d_gs"
            TYPE(pw_r3d_rs_type) :: tmp_r
         #:endif

         CALL timeset(routineN, handle)

         my_copy_to_vxcr = .TRUE.
         IF (PRESENT(copy_to_vxcr)) my_copy_to_vxcr = copy_to_vxcr

         IF (xc_requires_tmp_g(xc_deriv_method_id)) THEN

            IF (PRESENT(pw_g)) THEN
               IF (ASSOCIATED(pw_g%pw_grid)) THEN
                  CALL pw_copy(pw_g, tmp_g)
               ELSE
                  #:if kind == "c1d_gs"
                     CALL pw_copy(pw, tmp_g)
                  #:else
                     CALL pw_transfer(pw, tmp_g)
                  #:endif
               END IF
            ELSE
               #:if kind == "c1d_gs"
                  CALL pw_copy(pw, tmp_g)
               #:else
                  CALL pw_transfer(pw, tmp_g)
               #:endif
            END IF

            SELECT CASE (xc_deriv_method_id)
            CASE (xc_deriv_pw)
               CALL pw_derive(tmp_g, nd(:, idir))
            CASE (xc_deriv_spline2)
               CALL pw_spline2_interpolate_values_g(tmp_g)
               CALL pw_spline2_deriv_g(tmp_g, idir=idir)
            CASE (xc_deriv_spline3)
               CALL pw_spline3_interpolate_values_g(tmp_g)
               CALL pw_spline3_deriv_g(tmp_g, idir=idir)
            CASE default
               CPABORT("Unsupported deriv method")
            END SELECT

            IF (my_copy_to_vxcr) CALL pw_transfer(tmp_g, vxc_r)
         ELSE
            #:if kind=="r3d_rs"
               SELECT CASE (xc_deriv_method_id)
               CASE (xc_deriv_spline2_smooth)
                  CALL pw_nn_deriv_r(pw_in=pw, &
                                     pw_out=vxc_r, coeffs=spline2_deriv_coeffs, &
                                     idir=idir)
               CASE (xc_deriv_spline3_smooth)
                  CALL pw_nn_deriv_r(pw_in=pw, &
                                     pw_out=vxc_r, coeffs=spline3_deriv_coeffs, &
                                     idir=idir)
               CASE (xc_deriv_nn10_smooth)
                  CALL pw_nn_deriv_r(pw_in=pw, &
                                     pw_out=vxc_r, coeffs=nn10_deriv_coeffs, &
                                     idir=idir)
               CASE (xc_deriv_nn50_smooth)
                  CALL pw_nn_deriv_r(pw_in=pw, &
                                     pw_out=vxc_r, coeffs=nn50_deriv_coeffs, &
                                     idir=idir)
               CASE default
                  CPABORT("Unsupported derivative method")
               END SELECT
            #:else
               CALL tmp_r%create(pw%pw_grid)
               SELECT CASE (xc_deriv_method_id)
               CASE (xc_deriv_spline2_smooth)
                  CALL pw_nn_deriv_r(pw_in=tmp_r, &
                                     pw_out=vxc_r, coeffs=spline2_deriv_coeffs, &
                                     idir=idir)
               CASE (xc_deriv_spline3_smooth)
                  CALL pw_nn_deriv_r(pw_in=tmp_r, &
                                     pw_out=vxc_r, coeffs=spline3_deriv_coeffs, &
                                     idir=idir)
               CASE (xc_deriv_nn10_smooth)
                  CALL pw_nn_deriv_r(pw_in=tmp_r, &
                                     pw_out=vxc_r, coeffs=nn10_deriv_coeffs, &
                                     idir=idir)
               CASE (xc_deriv_nn50_smooth)
                  CALL pw_nn_deriv_r(pw_in=tmp_r, &
                                     pw_out=vxc_r, coeffs=nn50_deriv_coeffs, &
                                     idir=idir)
               CASE default
                  CPABORT("Unsupported derivative method")
               END SELECT
               CALL tmp_r%release()
            #:endif
         END IF

         CALL timestop(handle)

      END SUBROUTINE xc_pw_derive_${kind}$
   #:endfor

END MODULE xc_util
