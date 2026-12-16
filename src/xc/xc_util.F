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
   USE ISO_C_BINDING, ONLY: C_DOUBLE, &
                            C_DOUBLE_COMPLEX, &
                            C_INT, &
                            C_INT64_T
   USE cp_array_utils, ONLY: cp_3d_r_cp_type
   USE fft_tools, ONLY: fft_get_config
   USE kinds, ONLY: dp, int_8
   USE mathconstants, ONLY: twopi
   USE pw_grid_types, ONLY: FULLSPACE, &
                            pw_grid_type
   USE pw_methods, ONLY: pw_axpy, &
                         pw_copy, &
                         pw_copy_derive, &
                         pw_derive, &
                         pw_derive_axpy, &
                         pw_laplace, &
#if defined(__MLIR)
                         pw_mlir_xc_div_rks, &
                         pw_mlir_xc_div_spin_paired, &
                         pw_mlir_xc_grad_rks, &
                         pw_mlir_xc_grad_spin_paired, &
#endif
                         pw_transfer, &
                         pw_zero
   USE pw_pool_types, ONLY: pw_pool_type
   USE pw_spline_utils, ONLY: &
      nn10_coeffs, nn10_deriv_coeffs, nn50_coeffs, nn50_deriv_coeffs, pw_nn_deriv_r, &
      pw_nn_smear_r, pw_spline2_deriv_g, pw_spline2_interpolate_values_g, pw_spline3_deriv_g, &
      pw_spline3_interpolate_values_g, pw_spline_scale_deriv, spline2_coeffs, &
      spline2_deriv_coeffs, spline3_coeffs, spline3_deriv_coeffs
   USE pw_types, ONLY: &
      pw_c1d_gs_type, pw_c3d_rs_type, pw_r3d_rs_type
   USE xc_input_constants, ONLY: &
      xc_deriv_nn10_smooth, xc_deriv_nn50_smooth, xc_deriv_pw, xc_deriv_spline2, &
      xc_deriv_spline2_smooth, xc_deriv_spline3, xc_deriv_spline3_smooth, xc_rho_nn10, &
      xc_rho_nn50, xc_rho_no_smooth, xc_rho_spline2_smooth, xc_rho_spline3_smooth
#include "../base/base_uses.f90"

!$ USE OMP_LIB, ONLY: omp_get_num_threads, omp_get_thread_num

   IMPLICIT NONE

   PRIVATE

   PUBLIC :: xc_pw_smooth, xc_pw_laplace, xc_pw_divergence, xc_pw_derive, xc_requires_tmp_g, &
             xc_pw_gradient, xc_pw_can_spin_pair, xc_pw_gradient_spin_paired, &
             xc_pw_divergence_spin_paired
#if defined(__MLIR)
   PUBLIC :: xc_pw_divergence_spin_paired_fused, &
             xc_pw_gradient_rks_ray, xc_pw_divergence_rks_fused
#endif
   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'xc_util'

   INTERFACE
      SUBROUTINE cp2k_pack_r2c_pair_dp(n, a, b, sa, sb, dst) &
         BIND(C, name="cp2k_pack_r2c_pair_dp")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: n
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: a, b
         REAL(KIND=C_DOUBLE), VALUE                         :: sa, sb
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(OUT)                                     :: dst
      END SUBROUTINE cp2k_pack_r2c_pair_dp
      SUBROUTINE cp2k_pack_r2c_pair_scaled_dp(n, a, b, scale_a, scale_b, sa, sb, dst) &
         BIND(C, name="cp2k_pack_r2c_pair_scaled_dp")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: n
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: a, b, scale_a, scale_b
         REAL(KIND=C_DOUBLE), VALUE                         :: sa, sb
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(OUT)                                     :: dst
      END SUBROUTINE cp2k_pack_r2c_pair_scaled_dp
      SUBROUTINE cp2k_unpack_c2r_pair_dp(n, src, a, b, add_mode) &
         BIND(C, name="cp2k_unpack_c2r_pair_dp")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: n
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: src
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: a, b
         INTEGER(KIND=C_INT), VALUE                         :: add_mode
      END SUBROUTINE cp2k_unpack_c2r_pair_dp
      SUBROUTINE cp2k_ig_mul_ortho_dp(ng, g_nyq, z_in, z_out, accum) &
         BIND(C, name="cp2k_ig_mul_ortho_dp")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: ng
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: g_nyq
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: z_in
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: z_out
         INTEGER(KIND=C_INT), VALUE                         :: accum
      END SUBROUTINE cp2k_ig_mul_ortho_dp
#if defined(__MLIR)
      FUNCTION cp2k_mlir_xc_is_enabled() RESULT(res) &
         BIND(C, name="cp2k_mlir_xc_is_enabled")
         IMPORT :: C_INT
         INTEGER(KIND=C_INT)                                :: res
      END FUNCTION cp2k_mlir_xc_is_enabled
      SUBROUTINE cp2k_mlir_xc_post_div_pack_lsd(n, is_first, has_tot, drho_cutoff, &
                                                da, na, db, nb, dt, nt, dra, drb, tmp_c) &
         BIND(C, name="cp2k_mlir_xc_post_div_pack_lsd")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: n
         INTEGER(KIND=C_INT), VALUE                         :: is_first, has_tot
         REAL(KIND=C_DOUBLE), VALUE                         :: drho_cutoff
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: da, db, dt
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: na, nb, nt, dra, drb
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(OUT)                                     :: tmp_c
      END SUBROUTINE cp2k_mlir_xc_post_div_pack_lsd
      SUBROUTINE cp2k_mlir_xc_ig_mul_ortho(ng, dir0, b_dir, nyq, g_hat, z_in, z_out, accum) &
         BIND(C, name="cp2k_mlir_xc_ig_mul_ortho")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: ng
         INTEGER(KIND=C_INT), VALUE                         :: dir0, nyq, accum
         REAL(KIND=C_DOUBLE), VALUE                         :: b_dir
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: g_hat
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: z_in
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: z_out
      END SUBROUTINE cp2k_mlir_xc_ig_mul_ortho
#endif
   END INTERFACE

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
!> \brief Returns true when a PW grid supports spin-paired C2C FFTs (NS-FULLSPACE).
!> \param pw_grid plane-wave grid
!> \return .TRUE. on FULLSPACE non-spherical grids
! **************************************************************************************************
   LOGICAL FUNCTION xc_pw_can_spin_pair(pw_grid)
      TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid

      LOGICAL                                            :: alltoall_sgl

      CALL fft_get_config(a2a_sgl=alltoall_sgl)
      xc_pw_can_spin_pair = (.NOT. alltoall_sgl) .AND. (pw_grid%grid_span == FULLSPACE) .AND. &
                            (.NOT. pw_grid%spherical)
   END FUNCTION xc_pw_can_spin_pair

! **************************************************************************************************
!> \brief Computes Nyquist Miller indices and inverse cell matrix for exact Nyquist-safe G_eff.
!> \param pw_grid plane-wave grid
!> \param nyq -npts(j)/2 on even axes, HUGE(1) on odd axes
!> \param h_inv inverse cell matrix (cell_h_inv = dh_inv / npts)
! **************************************************************************************************
   PURE SUBROUTINE pw_grid_nyquist_info(pw_grid, nyq, h_inv)
      TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
      INTEGER, DIMENSION(3), INTENT(OUT)                 :: nyq
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(OUT)        :: h_inv

      INTEGER                                            :: j

      DO j = 1, 3
         IF (MOD(pw_grid%npts(j), 2) == 0) THEN
            nyq(j) = -pw_grid%npts(j)/2
         ELSE
            nyq(j) = HUGE(1)
         END IF
         h_inv(j, :) = pw_grid%dh_inv(j, :)/REAL(pw_grid%npts(j), KIND=dp)
      END DO
   END SUBROUTINE pw_grid_nyquist_info

! **************************************************************************************************
!> \brief OMP-parallel SIMD pack of two contiguous real arrays into complex (sa*a, sb*b).
!> \param n number of elements
!> \param a real part source
!> \param b imag part source
!> \param sa scale factor for a
!> \param sb scale factor for b
!> \param c complex destination
! **************************************************************************************************
   SUBROUTINE xc_pack_r2c_pair(n, a, b, sa, sb, c)
      INTEGER(KIND=int_8), INTENT(IN)                    :: n
      REAL(KIND=dp), DIMENSION(n), INTENT(IN)            :: a, b
      REAL(KIND=dp), INTENT(IN)                          :: sa, sb
      COMPLEX(KIND=dp), DIMENSION(n), INTENT(OUT)        :: c

      INTEGER(KIND=int_8)                                :: chunk, i0, i1, nth, tid

      IF (n <= 0_int_8) RETURN
!$OMP PARALLEL DEFAULT(NONE) SHARED(n, a, b, sa, sb, c) PRIVATE(tid, nth, chunk, i0, i1)
      tid = 0_int_8
      nth = 1_int_8
!$    tid = INT(omp_get_thread_num(), KIND=int_8)
!$    nth = INT(omp_get_num_threads(), KIND=int_8)
      chunk = (n + nth - 1_int_8)/nth
      i0 = tid*chunk + 1_int_8
      i1 = MIN(n, i0 + chunk - 1_int_8)
      IF (i1 >= i0) THEN
         CALL cp2k_pack_r2c_pair_dp(INT(i1 - i0 + 1_int_8, KIND=C_INT64_T), &
                                    a(i0), b(i0), sa, sb, c(i0))
      END IF
!$OMP END PARALLEL
   END SUBROUTINE xc_pack_r2c_pair

! **************************************************************************************************
!> \brief OMP-parallel SIMD fused scaled pack into complex (sa*(scale_a*a), sb*(scale_b*b)).
!> \param n number of elements
!> \param a real part source
!> \param b imag part source
!> \param scale_a per-element scale for a
!> \param scale_b per-element scale for b
!> \param sa global sign/scale for a
!> \param sb global sign/scale for b
!> \param c complex destination
! **************************************************************************************************
   SUBROUTINE xc_pack_r2c_pair_scaled(n, a, b, scale_a, scale_b, sa, sb, c)
      INTEGER(KIND=int_8), INTENT(IN)                    :: n
      REAL(KIND=dp), DIMENSION(n), INTENT(IN)            :: a, b, scale_a, scale_b
      REAL(KIND=dp), INTENT(IN)                          :: sa, sb
      COMPLEX(KIND=dp), DIMENSION(n), INTENT(OUT)        :: c

      INTEGER(KIND=int_8)                                :: chunk, i0, i1, nth, tid

      IF (n <= 0_int_8) RETURN
!$OMP PARALLEL DEFAULT(NONE) SHARED(n, a, b, scale_a, scale_b, sa, sb, c) &
!$OMP PRIVATE(tid, nth, chunk, i0, i1)
      tid = 0_int_8
      nth = 1_int_8
!$    tid = INT(omp_get_thread_num(), KIND=int_8)
!$    nth = INT(omp_get_num_threads(), KIND=int_8)
      chunk = (n + nth - 1_int_8)/nth
      i0 = tid*chunk + 1_int_8
      i1 = MIN(n, i0 + chunk - 1_int_8)
      IF (i1 >= i0) THEN
         CALL cp2k_pack_r2c_pair_scaled_dp(INT(i1 - i0 + 1_int_8, KIND=C_INT64_T), &
                                           a(i0), b(i0), scale_a(i0), scale_b(i0), sa, sb, c(i0))
      END IF
!$OMP END PARALLEL
   END SUBROUTINE xc_pack_r2c_pair_scaled

! **************************************************************************************************
!> \brief OMP-parallel SIMD unpack of a contiguous complex array into two real arrays.
!> \param n number of elements
!> \param c complex source
!> \param a real part destination
!> \param b imag part destination
!> \param add_mode .TRUE. to accumulate (+=), .FALSE. to overwrite (=)
! **************************************************************************************************
   SUBROUTINE xc_unpack_c2r_pair(n, c, a, b, add_mode)
      INTEGER(KIND=int_8), INTENT(IN)                    :: n
      COMPLEX(KIND=dp), DIMENSION(n), INTENT(IN)         :: c
      REAL(KIND=dp), DIMENSION(n), INTENT(INOUT)         :: a, b
      LOGICAL, INTENT(IN)                                :: add_mode

      INTEGER(KIND=C_INT)                                :: imode
      INTEGER(KIND=int_8)                                :: chunk, i0, i1, nth, tid

      IF (n <= 0_int_8) RETURN
      imode = MERGE(1_C_INT, 0_C_INT, add_mode)
!$OMP PARALLEL DEFAULT(NONE) SHARED(n, c, a, b, imode) PRIVATE(tid, nth, chunk, i0, i1)
      tid = 0_int_8
      nth = 1_int_8
!$    tid = INT(omp_get_thread_num(), KIND=int_8)
!$    nth = INT(omp_get_num_threads(), KIND=int_8)
      chunk = (n + nth - 1_int_8)/nth
      i0 = tid*chunk + 1_int_8
      i1 = MIN(n, i0 + chunk - 1_int_8)
      IF (i1 >= i0) THEN
         CALL cp2k_unpack_c2r_pair_dp(INT(i1 - i0 + 1_int_8, KIND=C_INT64_T), &
                                      c(i0), a(i0), b(i0), imode)
      END IF
!$OMP END PARALLEL
   END SUBROUTINE xc_unpack_c2r_pair

! **************************************************************************************************
!> \brief OMP-parallel SIMD orthorhombic Nyquist-safe i*G multiplication using contiguous g_nyq.
!> \param ng number of G vectors
!> \param g_nyq_dir contiguous Nyquist-zeroed G component along one axis
!> \param z_in input complex G-space array
!> \param z_out output complex G-space array (overwritten or accumulated)
!> \param accum .TRUE. to accumulate (+=), .FALSE. to overwrite (=)
! **************************************************************************************************
   SUBROUTINE xc_ig_mul_ortho_cached(ng, g_nyq_dir, z_in, z_out, accum)
      INTEGER, INTENT(IN)                                :: ng
      REAL(KIND=dp), DIMENSION(ng), INTENT(IN)           :: g_nyq_dir
      COMPLEX(KIND=dp), DIMENSION(ng), INTENT(IN)        :: z_in
      COMPLEX(KIND=dp), DIMENSION(ng), INTENT(INOUT)     :: z_out
      LOGICAL, INTENT(IN)                                :: accum

      INTEGER(KIND=C_INT)                                :: iaccum
      INTEGER(KIND=int_8)                                :: chunk, i0, i1, ng8, nth, tid

      IF (ng <= 0) RETURN
      ng8 = INT(ng, KIND=int_8)
      iaccum = MERGE(1_C_INT, 0_C_INT, accum)
!$OMP PARALLEL DEFAULT(NONE) SHARED(ng8, g_nyq_dir, z_in, z_out, iaccum) &
!$OMP PRIVATE(tid, nth, chunk, i0, i1)
      tid = 0_int_8
      nth = 1_int_8
!$    tid = INT(omp_get_thread_num(), KIND=int_8)
!$    nth = INT(omp_get_num_threads(), KIND=int_8)
      chunk = (ng8 + nth - 1_int_8)/nth
      i0 = tid*chunk + 1_int_8
      i1 = MIN(ng8, i0 + chunk - 1_int_8)
      IF (i1 >= i0) THEN
         CALL cp2k_ig_mul_ortho_dp(INT(i1 - i0 + 1_int_8, KIND=C_INT64_T), &
                                   g_nyq_dir(i0), z_in(i0), z_out(i0), iaccum)
      END IF
!$OMP END PARALLEL
   END SUBROUTINE xc_ig_mul_ortho_cached

! **************************************************************************************************
!> \brief Vectorizable orthorhombic Nyquist-safe i*G multiplication in G space.
!> \param ng number of G vectors
!> \param idir Cartesian direction (1..3)
!> \param nyq_d Nyquist Miller index along idir
!> \param g_hat integer Miller indices (3, ng)
!> \param g_vec Cartesian G vectors (3, ng)
!> \param z_in input complex G-space array
!> \param z_out output complex G-space array (overwritten or accumulated)
!> \param accum .TRUE. to accumulate (+=), .FALSE. to overwrite (=)
! **************************************************************************************************
   SUBROUTINE xc_ig_mul_ortho(ng, idir, nyq_d, g_hat, g_vec, z_in, z_out, accum)
      INTEGER, INTENT(IN)                                :: ng, idir, nyq_d
      INTEGER, DIMENSION(3, ng), INTENT(IN)              :: g_hat
      REAL(KIND=dp), DIMENSION(3, ng), INTENT(IN)        :: g_vec
      COMPLEX(KIND=dp), DIMENSION(ng), INTENT(IN)        :: z_in
      COMPLEX(KIND=dp), DIMENSION(ng), INTENT(INOUT)     :: z_out
      LOGICAL, INTENT(IN)                                :: accum

      INTEGER                                            :: idx
      REAL(KIND=dp)                                      :: g, z_im, z_re

      IF (ng <= 0) RETURN
      IF (accum) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ng, idir, nyq_d, g_hat, g_vec, z_in, z_out) &
!$OMP PRIVATE(idx, g, z_re, z_im)
         DO idx = 1, ng
            g = MERGE(0.0_dp, g_vec(idir, idx), g_hat(idir, idx) == nyq_d)
            z_re = REAL(z_in(idx), KIND=dp)
            z_im = AIMAG(z_in(idx))
            z_out(idx) = z_out(idx) + CMPLX(-z_im*g, z_re*g, KIND=dp)
         END DO
!$OMP END PARALLEL DO
      ELSE
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ng, idir, nyq_d, g_hat, g_vec, z_in, z_out) &
!$OMP PRIVATE(idx, g, z_re, z_im)
         DO idx = 1, ng
            g = MERGE(0.0_dp, g_vec(idir, idx), g_hat(idir, idx) == nyq_d)
            z_re = REAL(z_in(idx), KIND=dp)
            z_im = AIMAG(z_in(idx))
            z_out(idx) = CMPLX(-z_im*g, z_re*g, KIND=dp)
         END DO
!$OMP END PARALLEL DO
      END IF
   END SUBROUTINE xc_ig_mul_ortho

! **************************************************************************************************
!> \brief Oblique-cell Nyquist-safe i*G multiplication in G space (preserves exact g_vec off-Nyquist).
!> \param ng number of G vectors
!> \param idir Cartesian direction (1..3)
!> \param nyq Nyquist Miller indices (3)
!> \param b1 reciprocal basis component 1 along idir (2*pi*h_inv(1, idir))
!> \param b2 reciprocal basis component 2 along idir (2*pi*h_inv(2, idir))
!> \param b3 reciprocal basis component 3 along idir (2*pi*h_inv(3, idir))
!> \param g_hat integer Miller indices (3, ng)
!> \param g_vec Cartesian G vectors (3, ng)
!> \param z_in input complex G-space array
!> \param z_out output complex G-space array
!> \param accum .TRUE. to accumulate (+=), .FALSE. to overwrite (=)
! **************************************************************************************************
   SUBROUTINE xc_ig_mul_oblique(ng, idir, nyq, b1, b2, b3, g_hat, g_vec, z_in, z_out, accum)
      INTEGER, INTENT(IN)                                :: ng, idir
      INTEGER, DIMENSION(3), INTENT(IN)                  :: nyq
      REAL(KIND=dp), INTENT(IN)                          :: b1, b2, b3
      INTEGER, DIMENSION(3, ng), INTENT(IN)              :: g_hat
      REAL(KIND=dp), DIMENSION(3, ng), INTENT(IN)        :: g_vec
      COMPLEX(KIND=dp), DIMENSION(ng), INTENT(IN)        :: z_in
      COMPLEX(KIND=dp), DIMENSION(ng), INTENT(INOUT)     :: z_out
      LOGICAL, INTENT(IN)                                :: accum

      COMPLEX(KIND=dp)                                   :: z
      INTEGER                                            :: idx, k1, k2, k3, n1, n2, n3
      REAL(KIND=dp)                                      :: g

      IF (ng <= 0) RETURN
      n1 = nyq(1); n2 = nyq(2); n3 = nyq(3)
      IF (accum) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ng, idir, n1, n2, n3, b1, b2, b3, g_hat, g_vec, z_in, z_out) &
!$OMP PRIVATE(idx, g, z, k1, k2, k3)
         DO idx = 1, ng
            k1 = g_hat(1, idx)
            k2 = g_hat(2, idx)
            k3 = g_hat(3, idx)
            IF (k1 == n1 .OR. k2 == n2 .OR. k3 == n3) THEN
               IF (k1 == n1) k1 = 0
               IF (k2 == n2) k2 = 0
               IF (k3 == n3) k3 = 0
               g = REAL(k1, dp)*b1 + REAL(k2, dp)*b2 + REAL(k3, dp)*b3
            ELSE
               g = g_vec(idir, idx)
            END IF
            z = z_in(idx)
            z_out(idx) = z_out(idx) + CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
         END DO
!$OMP END PARALLEL DO
      ELSE
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ng, idir, n1, n2, n3, b1, b2, b3, g_hat, g_vec, z_in, z_out) &
!$OMP PRIVATE(idx, g, z, k1, k2, k3)
         DO idx = 1, ng
            k1 = g_hat(1, idx)
            k2 = g_hat(2, idx)
            k3 = g_hat(3, idx)
            IF (k1 == n1 .OR. k2 == n2 .OR. k3 == n3) THEN
               IF (k1 == n1) k1 = 0
               IF (k2 == n2) k2 = 0
               IF (k3 == n3) k3 = 0
               g = REAL(k1, dp)*b1 + REAL(k2, dp)*b2 + REAL(k3, dp)*b3
            ELSE
               g = g_vec(idir, idx)
            END IF
            z = z_in(idx)
            z_out(idx) = CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
         END DO
!$OMP END PARALLEL DO
      END IF
   END SUBROUTINE xc_ig_mul_oblique

! **************************************************************************************************
!> \brief Spin-paired PW gradient for UKS on NS-FULLSPACE (1 C2C FWFFT + 3 C2C BWFFTs instead of 6).
!>        Transforms the strictly real densities rho_ra + i*rho_rb first so each spin is Hermitian
!>        even when multigrid rho_g carries unpaired coarse-grid Nyquist modes.
!> \param rho_ra alpha density in real space
!> \param rho_rb beta density in real space
!> \param tmp_g scratch G-space grid
!> \param pw_pool plane-wave pool
!> \param drho_a alpha gradient in real space
!> \param drho_b beta gradient in real space
! **************************************************************************************************
   SUBROUTINE xc_pw_gradient_spin_paired(rho_ra, rho_rb, tmp_g, pw_pool, drho_a, drho_b, rho_ga, rho_gb)
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_ra, rho_rb
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: tmp_g
      TYPE(pw_pool_type), INTENT(IN)                     :: pw_pool
      TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(INOUT)  :: drho_a, drho_b
      TYPE(pw_c1d_gs_type), INTENT(IN), OPTIONAL         :: rho_ga, rho_gb

      CHARACTER(len=*), PARAMETER :: routineN = 'xc_pw_gradient_spin_paired'

      INTEGER                                            :: handle, idir, ng
      INTEGER(KIND=int_8)                                :: npts
      INTEGER, DIMENSION(3)                              :: nyq
#if defined(__MLIR)
      LOGICAL                                            :: use_mlir_ig
#endif
      REAL(KIND=dp)                                      :: b1, b2, b3
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_inv
      TYPE(pw_c1d_gs_type)                               :: z_g
      TYPE(pw_c3d_rs_type)                               :: tmp_c
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

      pw_grid => tmp_g%pw_grid
      CPASSERT(ASSOCIATED(rho_ra%pw_grid, pw_grid))
      CPASSERT(ASSOCIATED(rho_rb%pw_grid, pw_grid))
      CPASSERT(xc_pw_can_spin_pair(pw_grid))

      CALL pw_grid_nyquist_info(pw_grid, nyq, h_inv)
      ng = SIZE(tmp_g%array)

#if defined(__MLIR)
      IF (pw_grid%orthorhombic .AND. &
          (ABS(h_inv(1, 2)) + ABS(h_inv(1, 3)) + ABS(h_inv(2, 1)) + &
           ABS(h_inv(2, 3)) + ABS(h_inv(3, 1)) + ABS(h_inv(3, 2)) == 0.0_dp)) THEN
         IF (pw_mlir_xc_grad_spin_paired(pw_grid, rho_ra, rho_rb, &
                                         [twopi*h_inv(1, 1), twopi*h_inv(2, 2), twopi*h_inv(3, 3)], &
                                         nyq, drho_a, drho_b, rho_ga=rho_ga, rho_gb=rho_gb)) THEN
            CALL timestop(handle)
            RETURN
         END IF
      END IF
#else
      MARK_USED(rho_ga)
      MARK_USED(rho_gb)
#endif

      CALL pw_pool%create_pw(tmp_c)
      CALL pw_pool%create_pw(z_g)

      npts = SIZE(tmp_c%array, KIND=int_8)
      CPASSERT(SIZE(rho_ra%array, KIND=int_8) == npts)
      CPASSERT(SIZE(rho_rb%array, KIND=int_8) == npts)
      IF (npts > 0_int_8) THEN
         CPASSERT(ALL(LBOUND(rho_ra%array) == LBOUND(tmp_c%array)))
         CPASSERT(ALL(LBOUND(rho_rb%array) == LBOUND(tmp_c%array)))
         CALL xc_pack_r2c_pair(npts, rho_ra%array, rho_rb%array, 1.0_dp, 1.0_dp, tmp_c%array)
      END IF

      CALL pw_transfer(tmp_c, z_g)

#if defined(__MLIR)
      use_mlir_ig = pw_grid%orthorhombic .AND. (cp2k_mlir_xc_is_enabled() /= 0_C_INT) .AND. &
                    (ABS(h_inv(1, 2)) + ABS(h_inv(1, 3)) + ABS(h_inv(2, 1)) + &
                     ABS(h_inv(2, 3)) + ABS(h_inv(3, 1)) + ABS(h_inv(3, 2)) == 0.0_dp)
#endif

      DO idir = 1, 3
         IF (pw_grid%orthorhombic) THEN
#if defined(__MLIR)
            IF (use_mlir_ig .AND. ng > 0) THEN
               CALL cp2k_mlir_xc_ig_mul_ortho(INT(ng, KIND=C_INT64_T), INT(idir - 1, KIND=C_INT), &
                                              twopi*h_inv(idir, idir), INT(nyq(idir), KIND=C_INT), &
                                              pw_grid%g_hat, z_g%array, tmp_g%array, 0_C_INT)
            ELSE IF (ALLOCATED(pw_grid%g_nyq)) THEN
               CALL xc_ig_mul_ortho_cached(ng, pw_grid%g_nyq(:, idir), &
                                           z_g%array, tmp_g%array, .FALSE.)
            ELSE
               CALL xc_ig_mul_ortho(ng, idir, nyq(idir), pw_grid%g_hat, pw_grid%g, &
                                    z_g%array, tmp_g%array, .FALSE.)
            END IF
#else
            IF (ALLOCATED(pw_grid%g_nyq)) THEN
               CALL xc_ig_mul_ortho_cached(ng, pw_grid%g_nyq(:, idir), &
                                           z_g%array, tmp_g%array, .FALSE.)
            ELSE
               CALL xc_ig_mul_ortho(ng, idir, nyq(idir), pw_grid%g_hat, pw_grid%g, &
                                    z_g%array, tmp_g%array, .FALSE.)
            END IF
#endif
         ELSE
            b1 = twopi*h_inv(1, idir); b2 = twopi*h_inv(2, idir); b3 = twopi*h_inv(3, idir)
            CALL xc_ig_mul_oblique(ng, idir, nyq, b1, b2, b3, pw_grid%g_hat, pw_grid%g, &
                                   z_g%array, tmp_g%array, .FALSE.)
         END IF

         CALL pw_transfer(tmp_g, tmp_c)

         CPASSERT(SIZE(drho_a(idir)%array, KIND=int_8) == npts)
         CPASSERT(SIZE(drho_b(idir)%array, KIND=int_8) == npts)
         IF (npts > 0_int_8) THEN
            CPASSERT(ALL(LBOUND(drho_a(idir)%array) == LBOUND(tmp_c%array)))
            CPASSERT(ALL(LBOUND(drho_b(idir)%array) == LBOUND(tmp_c%array)))
            CALL xc_unpack_c2r_pair(npts, tmp_c%array, drho_a(idir)%array, drho_b(idir)%array, .FALSE.)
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
                                           pw_pool, vxc_a, vxc_b, scale_a, scale_b)
      TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(IN)     :: pw_a, pw_b
      LOGICAL, INTENT(IN)                                :: negated_a, negated_b
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: tmp_g, vxc_g
      TYPE(pw_pool_type), INTENT(IN)                     :: pw_pool
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: vxc_a, vxc_b
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN), OPTIONAL                            :: scale_a, scale_b

      CHARACTER(len=*), PARAMETER :: routineN = 'xc_pw_divergence_spin_paired'

      INTEGER                                            :: handle, idir, ng
      INTEGER(KIND=int_8)                                :: npts
      INTEGER, DIMENSION(3)                              :: nyq
      LOGICAL                                            :: has_scale
#if defined(__MLIR)
      LOGICAL                                            :: mlir_on, use_mlir_ig
#endif
      REAL(KIND=dp)                                      :: b1, b2, b3, sa, sb
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_inv
      TYPE(pw_c3d_rs_type)                               :: tmp_c
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

      pw_grid => vxc_g%pw_grid
      CPASSERT(ASSOCIATED(tmp_g%pw_grid, pw_grid))
      CPASSERT(ASSOCIATED(vxc_a%pw_grid, pw_grid))
      CPASSERT(ASSOCIATED(vxc_b%pw_grid, pw_grid))
      CPASSERT(xc_pw_can_spin_pair(pw_grid))
      has_scale = PRESENT(scale_a)
      CPASSERT(has_scale .EQV. PRESENT(scale_b))

      CALL pw_grid_nyquist_info(pw_grid, nyq, h_inv)
      sa = MERGE(1.0_dp, -1.0_dp, negated_a)
      sb = MERGE(1.0_dp, -1.0_dp, negated_b)
      ng = SIZE(vxc_g%array)

#if defined(__MLIR)
      IF (pw_grid%orthorhombic .AND. &
          (ABS(h_inv(1, 2)) + ABS(h_inv(1, 3)) + ABS(h_inv(2, 1)) + &
           ABS(h_inv(2, 3)) + ABS(h_inv(3, 1)) + ABS(h_inv(3, 2)) == 0.0_dp)) THEN
         IF (has_scale) THEN
            IF (pw_mlir_xc_div_spin_paired(pw_grid, 1, &
                                           [twopi*h_inv(1, 1), twopi*h_inv(2, 2), twopi*h_inv(3, 3)], &
                                           nyq, pw_a(1)%array, pw_a(2)%array, pw_a(3)%array, &
                                           pw_b(1)%array, pw_b(2)%array, pw_b(3)%array, &
                                           sa, sb, vxc_a, vxc_b, &
                                           scale_a=scale_a, scale_b=scale_b)) THEN
               CALL timestop(handle)
               RETURN
            END IF
         ELSE
            IF (pw_mlir_xc_div_spin_paired(pw_grid, 0, &
                                           [twopi*h_inv(1, 1), twopi*h_inv(2, 2), twopi*h_inv(3, 3)], &
                                           nyq, pw_a(1)%array, pw_a(2)%array, pw_a(3)%array, &
                                           pw_b(1)%array, pw_b(2)%array, pw_b(3)%array, &
                                           sa, sb, vxc_a, vxc_b)) THEN
               CALL timestop(handle)
               RETURN
            END IF
         END IF
      END IF
#endif

      CALL pw_pool%create_pw(tmp_c)
#if defined(__MLIR)
      mlir_on = (cp2k_mlir_xc_is_enabled() /= 0_C_INT)
      use_mlir_ig = mlir_on .AND. pw_grid%orthorhombic .AND. &
                    (ABS(h_inv(1, 2)) + ABS(h_inv(1, 3)) + ABS(h_inv(2, 1)) + &
                     ABS(h_inv(2, 3)) + ABS(h_inv(3, 1)) + ABS(h_inv(3, 2)) == 0.0_dp)
      IF (.NOT. mlir_on) CALL pw_zero(vxc_g)
#else
      CALL pw_zero(vxc_g)
#endif
      npts = SIZE(tmp_c%array, KIND=int_8)
      IF (has_scale) THEN
         CPASSERT(SIZE(scale_a, KIND=int_8) == npts)
         CPASSERT(SIZE(scale_b, KIND=int_8) == npts)
         IF (npts > 0_int_8) THEN
            CPASSERT(ALL(SHAPE(scale_a) == SHAPE(tmp_c%array)))
            CPASSERT(ALL(SHAPE(scale_b) == SHAPE(tmp_c%array)))
         END IF
      END IF

      DO idir = 1, 3
         CPASSERT(SIZE(pw_a(idir)%array, KIND=int_8) == npts)
         CPASSERT(SIZE(pw_b(idir)%array, KIND=int_8) == npts)
         IF (npts > 0_int_8) THEN
            CPASSERT(ALL(LBOUND(pw_a(idir)%array) == LBOUND(tmp_c%array)))
            CPASSERT(ALL(LBOUND(pw_b(idir)%array) == LBOUND(tmp_c%array)))
            IF (has_scale) THEN
               CALL xc_pack_r2c_pair_scaled(npts, pw_a(idir)%array, pw_b(idir)%array, &
                                            scale_a, scale_b, sa, sb, tmp_c%array)
            ELSE
               CALL xc_pack_r2c_pair(npts, pw_a(idir)%array, pw_b(idir)%array, sa, sb, tmp_c%array)
            END IF
         END IF

         CALL pw_transfer(tmp_c, tmp_g)

         IF (pw_grid%orthorhombic) THEN
#if defined(__MLIR)
            IF (use_mlir_ig .AND. ng > 0) THEN
               CALL cp2k_mlir_xc_ig_mul_ortho(INT(ng, KIND=C_INT64_T), INT(idir - 1, KIND=C_INT), &
                                              twopi*h_inv(idir, idir), INT(nyq(idir), KIND=C_INT), &
                                              pw_grid%g_hat, tmp_g%array, vxc_g%array, &
                                              MERGE(1_C_INT, 0_C_INT, idir > 1))
            ELSE IF (ALLOCATED(pw_grid%g_nyq)) THEN
               CALL xc_ig_mul_ortho_cached(ng, pw_grid%g_nyq(:, idir), &
                                           tmp_g%array, vxc_g%array, (.NOT. mlir_on) .OR. (idir > 1))
            ELSE
               CALL xc_ig_mul_ortho(ng, idir, nyq(idir), pw_grid%g_hat, pw_grid%g, &
                                    tmp_g%array, vxc_g%array, (.NOT. mlir_on) .OR. (idir > 1))
            END IF
#else
            IF (ALLOCATED(pw_grid%g_nyq)) THEN
               CALL xc_ig_mul_ortho_cached(ng, pw_grid%g_nyq(:, idir), &
                                           tmp_g%array, vxc_g%array, .TRUE.)
            ELSE
               CALL xc_ig_mul_ortho(ng, idir, nyq(idir), pw_grid%g_hat, pw_grid%g, &
                                    tmp_g%array, vxc_g%array, .TRUE.)
            END IF
#endif
         ELSE
            b1 = twopi*h_inv(1, idir); b2 = twopi*h_inv(2, idir); b3 = twopi*h_inv(3, idir)
#if defined(__MLIR)
            CALL xc_ig_mul_oblique(ng, idir, nyq, b1, b2, b3, pw_grid%g_hat, pw_grid%g, &
                                   tmp_g%array, vxc_g%array, (.NOT. mlir_on) .OR. (idir > 1))
#else
            CALL xc_ig_mul_oblique(ng, idir, nyq, b1, b2, b3, pw_grid%g_hat, pw_grid%g, &
                                   tmp_g%array, vxc_g%array, .TRUE.)
#endif
         END IF
      END DO

      CALL pw_transfer(vxc_g, tmp_c)

      CPASSERT(SIZE(vxc_a%array, KIND=int_8) == npts)
      CPASSERT(SIZE(vxc_b%array, KIND=int_8) == npts)
      IF (npts > 0_int_8) THEN
         CPASSERT(ALL(LBOUND(vxc_a%array) == LBOUND(tmp_c%array)))
         CPASSERT(ALL(LBOUND(vxc_b%array) == LBOUND(tmp_c%array)))
         CALL xc_unpack_c2r_pair(npts, tmp_c%array, vxc_a%array, vxc_b%array, .TRUE.)
      END IF

      CALL pw_pool%give_back_pw(tmp_c)

      CALL timestop(handle)

   END SUBROUTINE xc_pw_divergence_spin_paired

#if defined(__MLIR)
! **************************************************************************************************
!> \brief Fused MLIR post-LibXC normalization + multiply + complex pack + spin-paired PW divergence.
!>        Eliminates divide_by_norm_drho, pw_to_deriv_rho (3 grids), xc_mul_deriv, pw_axpy,
!>        standalone xc_pack_r2c_pair, dead pw_zero(vxc_g), and g_vec loads.
!> \param has_tot true when deriv_norm_drho is also present (e.g. PBE/BLYP)
!> \param drho_cutoff gradient norm floor
!> \param da alpha gradient derivative (overwritten in place with -da/max(na,cut) on idir=1)
!> \param na norm_drhoa
!> \param db beta gradient derivative (overwritten in place with -db/max(nb,cut) on idir=1)
!> \param nb norm_drhob
!> \param dt total gradient derivative (dummy when .NOT. has_tot)
!> \param nt norm_drho (dummy when .NOT. has_tot)
!> \param drhoa alpha density gradients (read-only)
!> \param drhob beta density gradients (read-only)
!> \param tmp_g scratch G-space grid
!> \param vxc_g scratch G-space accumulator grid
!> \param pw_pool plane-wave pool
!> \param vxc_a alpha XC potential (updated in place)
!> \param vxc_b beta XC potential (updated in place)
! **************************************************************************************************
   SUBROUTINE xc_pw_divergence_spin_paired_fused(has_tot, drho_cutoff, da, na, db, nb, dt, nt, &
                                                 drhoa, drhob, tmp_g, vxc_g, pw_pool, vxc_a, vxc_b)
      LOGICAL, INTENT(IN)                                :: has_tot
      REAL(KIND=dp), INTENT(IN)                          :: drho_cutoff
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: da, db, dt
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: na, nb, nt
      TYPE(cp_3d_r_cp_type), DIMENSION(3), INTENT(IN)    :: drhoa, drhob
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: tmp_g, vxc_g
      TYPE(pw_pool_type), INTENT(IN)                     :: pw_pool
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: vxc_a, vxc_b

      CHARACTER(len=*), PARAMETER :: routineN = 'xc_pw_divergence_spin_paired'

      INTEGER                                            :: handle, idir, ng
      INTEGER(KIND=int_8)                                :: npts
      INTEGER, DIMENSION(3)                              :: nyq
      LOGICAL                                            :: use_mlir_ig
      REAL(KIND=dp)                                      :: b1, b2, b3
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_inv
      TYPE(pw_c3d_rs_type)                               :: tmp_c
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

      pw_grid => vxc_g%pw_grid
      CPASSERT(ASSOCIATED(tmp_g%pw_grid, pw_grid))
      CPASSERT(ASSOCIATED(vxc_a%pw_grid, pw_grid))
      CPASSERT(ASSOCIATED(vxc_b%pw_grid, pw_grid))
      CPASSERT(xc_pw_can_spin_pair(pw_grid))

      CALL pw_grid_nyquist_info(pw_grid, nyq, h_inv)
      ng = SIZE(vxc_g%array)
      use_mlir_ig = pw_grid%orthorhombic .AND. &
                    (ABS(h_inv(1, 2)) + ABS(h_inv(1, 3)) + ABS(h_inv(2, 1)) + &
                     ABS(h_inv(2, 3)) + ABS(h_inv(3, 1)) + ABS(h_inv(3, 2)) == 0.0_dp)

      IF (use_mlir_ig) THEN
         IF (pw_mlir_xc_div_spin_paired(pw_grid, 2, &
                                        [twopi*h_inv(1, 1), twopi*h_inv(2, 2), twopi*h_inv(3, 3)], &
                                        nyq, drhoa(1)%array, drhoa(2)%array, drhoa(3)%array, &
                                        drhob(1)%array, drhob(2)%array, drhob(3)%array, &
                                        1.0_dp, 1.0_dp, vxc_a, vxc_b, &
                                        has_tot=has_tot, drho_cutoff=drho_cutoff, &
                                        da=da, na=na, db=db, nb=nb, dt=dt, nt=nt)) THEN
            CALL timestop(handle)
            RETURN
         END IF
      END IF

      CALL pw_pool%create_pw(tmp_c)
      npts = SIZE(tmp_c%array, KIND=int_8)

      DO idir = 1, 3
         IF (npts > 0_int_8) THEN
            CPASSERT(SIZE(drhoa(idir)%array, KIND=int_8) == npts)
            CPASSERT(SIZE(drhob(idir)%array, KIND=int_8) == npts)
            CALL cp2k_mlir_xc_post_div_pack_lsd( &
               INT(npts, KIND=C_INT64_T), MERGE(1_C_INT, 0_C_INT, idir == 1), &
               MERGE(1_C_INT, 0_C_INT, has_tot), drho_cutoff, &
               da, na, db, nb, dt, nt, drhoa(idir)%array, drhob(idir)%array, tmp_c%array)
         END IF

         CALL pw_transfer(tmp_c, tmp_g)

         IF (pw_grid%orthorhombic) THEN
            IF (use_mlir_ig .AND. ng > 0) THEN
               CALL cp2k_mlir_xc_ig_mul_ortho(INT(ng, KIND=C_INT64_T), INT(idir - 1, KIND=C_INT), &
                                              twopi*h_inv(idir, idir), INT(nyq(idir), KIND=C_INT), &
                                              pw_grid%g_hat, tmp_g%array, vxc_g%array, &
                                              MERGE(1_C_INT, 0_C_INT, idir > 1))
            ELSE
               CALL xc_ig_mul_ortho(ng, idir, nyq(idir), pw_grid%g_hat, pw_grid%g, &
                                    tmp_g%array, vxc_g%array, idir > 1)
            END IF
         ELSE
            b1 = twopi*h_inv(1, idir); b2 = twopi*h_inv(2, idir); b3 = twopi*h_inv(3, idir)
            CALL xc_ig_mul_oblique(ng, idir, nyq, b1, b2, b3, pw_grid%g_hat, pw_grid%g, &
                                   tmp_g%array, vxc_g%array, idir > 1)
         END IF
      END DO

      CALL pw_transfer(vxc_g, tmp_c)

      CPASSERT(SIZE(vxc_a%array, KIND=int_8) == npts)
      CPASSERT(SIZE(vxc_b%array, KIND=int_8) == npts)
      IF (npts > 0_int_8) THEN
         CPASSERT(ALL(LBOUND(vxc_a%array) == LBOUND(tmp_c%array)))
         CPASSERT(ALL(LBOUND(vxc_b%array) == LBOUND(tmp_c%array)))
         CALL xc_unpack_c2r_pair(npts, tmp_c%array, vxc_a%array, vxc_b%array, .TRUE.)
      END IF

      CALL pw_pool%give_back_pw(tmp_c)

      CALL timestop(handle)

   END SUBROUTINE xc_pw_divergence_spin_paired_fused

! **************************************************************************************************
!> \brief Fused ray-space RKS XC gradient (Half-Z R2C/C2R, zero tmp_g, fused norm_drho).
! **************************************************************************************************
   FUNCTION xc_pw_gradient_rks_ray(rho_r, rho_g, drho, norm_drho, drho_tot) RESULT(done)
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_r
      TYPE(pw_c1d_gs_type), INTENT(IN)                   :: rho_g
      TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(INOUT)  :: drho
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(OUT), OPTIONAL                           :: norm_drho
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(OUT), OPTIONAL                           :: drho_tot
      LOGICAL                                            :: done

      INTEGER, DIMENSION(3)                              :: nyq
      LOGICAL                                            :: has_rho_g
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_inv
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      done = .FALSE.
      pw_grid => rho_r%pw_grid
      IF (.NOT. pw_grid%orthorhombic .OR. pw_grid%spherical) RETURN
      CALL pw_grid_nyquist_info(pw_grid, nyq, h_inv)
      IF (ABS(h_inv(1, 2)) + ABS(h_inv(1, 3)) + ABS(h_inv(2, 1)) + &
          ABS(h_inv(2, 3)) + ABS(h_inv(3, 1)) + ABS(h_inv(3, 2)) /= 0.0_dp) RETURN

      has_rho_g = ASSOCIATED(rho_g%pw_grid, pw_grid)
      IF (PRESENT(norm_drho)) THEN
         IF (PRESENT(drho_tot)) THEN
            done = pw_mlir_xc_grad_rks(pw_grid, rho_r, rho_g, has_rho_g, &
                                       [twopi*h_inv(1, 1), twopi*h_inv(2, 2), twopi*h_inv(3, 3)], &
                                       nyq, drho, norm_drho=norm_drho, has_tot=.TRUE., &
                                       tx=drho_tot(:, 1), ty=drho_tot(:, 2), tz=drho_tot(:, 3))
         ELSE
            done = pw_mlir_xc_grad_rks(pw_grid, rho_r, rho_g, has_rho_g, &
                                       [twopi*h_inv(1, 1), twopi*h_inv(2, 2), twopi*h_inv(3, 3)], &
                                       nyq, drho, norm_drho=norm_drho, has_tot=.FALSE.)
         END IF
      ELSE
         done = pw_mlir_xc_grad_rks(pw_grid, rho_r, rho_g, has_rho_g, &
                                    [twopi*h_inv(1, 1), twopi*h_inv(2, 2), twopi*h_inv(3, 3)], &
                                    nyq, drho)
      END IF
   END FUNCTION xc_pw_gradient_rks_ray

! **************************************************************************************************
!> \brief Fused ray-space RKS XC post-normalization + divergence adding directly to vxc_r.
! **************************************************************************************************
   FUNCTION xc_pw_divergence_rks_fused(drho_cutoff, dt, nt, drho, vxc_r) RESULT(done)
      REAL(KIND=dp), INTENT(IN)                          :: drho_cutoff
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: dt
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: nt
      TYPE(cp_3d_r_cp_type), DIMENSION(3), INTENT(IN)    :: drho
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: vxc_r
      LOGICAL                                            :: done

      INTEGER, DIMENSION(3)                              :: nyq
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_inv
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      done = .FALSE.
      pw_grid => vxc_r%pw_grid
      IF (.NOT. pw_grid%orthorhombic .OR. pw_grid%spherical) RETURN
      CALL pw_grid_nyquist_info(pw_grid, nyq, h_inv)
      IF (ABS(h_inv(1, 2)) + ABS(h_inv(1, 3)) + ABS(h_inv(2, 1)) + &
          ABS(h_inv(2, 3)) + ABS(h_inv(3, 1)) + ABS(h_inv(3, 2)) /= 0.0_dp) RETURN

      done = pw_mlir_xc_div_rks(pw_grid, 1, &
                                [twopi*h_inv(1, 1), twopi*h_inv(2, 2), twopi*h_inv(3, 3)], &
                                nyq, drho(1)%array, drho(2)%array, drho(3)%array, &
                                vxc_r, drho_cutoff=drho_cutoff, dt=dt, nt=nt)
   END FUNCTION xc_pw_divergence_rks_fused
#endif

! **************************************************************************************************
!> \brief ...
!> \param pw_in ...
!> \param pw_out ...
!> \param xc_smooth_id ...
! **************************************************************************************************
   SUBROUTINE xc_pw_smooth(pw_in, pw_out, xc_smooth_id)
      TYPE(pw_r3d_rs_type), INTENT(IN)                          :: pw_in
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                       :: pw_out
      INTEGER, INTENT(IN)                                :: xc_smooth_id

      CHARACTER(len=*), PARAMETER                        :: routineN = 'xc_pw_smooth'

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
      TYPE(pw_r3d_rs_type), INTENT(IN)                          :: pw_r
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                   :: pw_g, tmp_g
      TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(INOUT)         :: gradient
      INTEGER, INTENT(IN)                                :: xc_deriv_method_id

      INTEGER                                            :: idir

      DO idir = 1, 3
         CALL pw_zero(gradient(idir))
         CALL xc_pw_derive(pw_r, tmp_g, gradient(idir), idir, xc_deriv_method_id, pw_g=pw_g)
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
         TYPE(pw_${kind}$_type), INTENT(INOUT)                       :: pw
         TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
         INTEGER, INTENT(IN)                                :: deriv_method_id
         TYPE(pw_r3d_rs_type), INTENT(INOUT), OPTIONAL             :: pw_out
         TYPE(pw_c1d_gs_type), INTENT(IN), OPTIONAL            :: tmp_g

         CHARACTER(len=*), PARAMETER                        :: routineN = 'xc_pw_laplace'

         INTEGER                                            :: handle
         LOGICAL                                            :: owns_tmp_g
         TYPE(pw_c1d_gs_type)                                  :: my_tmp_g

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
            CALL pw_transfer(pw, my_tmp_g)

            CALL pw_laplace(my_tmp_g)

            IF (PRESENT(pw_out)) THEN
               CALL pw_transfer(my_tmp_g, pw_out)
            ELSE
               CALL pw_transfer(my_tmp_g, pw)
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
      INTEGER, INTENT(IN)                                :: xc_deriv_method_id
      TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(INOUT)         :: pw_to_deriv
      TYPE(pw_c1d_gs_type), INTENT(INOUT)                   :: tmp_g, vxc_g
      TYPE(pw_r3d_rs_type), INTENT(INOUT) :: vxc_r

      CHARACTER(len=*), PARAMETER                        :: routineN = 'xc_pw_divergence'

      INTEGER                                            :: handle, idir
#if defined(__MLIR)
      INTEGER                                            :: mlir_xc_flag
      INTEGER, DIMENSION(3)                              :: nyq
      LOGICAL                                            :: fast_pw_div
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_inv
      TYPE(pw_grid_type), POINTER                        :: pw_grid
#endif

      CALL timeset(routineN, handle)

      ! partial integration
      IF (xc_deriv_method_id /= xc_deriv_pw) THEN
         CALL pw_spline_scale_deriv(pw_to_deriv, transpose=.TRUE.)
      END IF

#if defined(__MLIR)
      IF (xc_deriv_method_id == xc_deriv_pw .AND. ASSOCIATED(vxc_g%pw_grid) .AND. &
          ASSOCIATED(vxc_r%pw_grid, vxc_g%pw_grid)) THEN
         pw_grid => vxc_r%pw_grid
         IF (pw_grid%orthorhombic .AND. (.NOT. pw_grid%spherical) .AND. &
             ASSOCIATED(pw_to_deriv(1)%pw_grid, pw_grid)) THEN
            CALL pw_grid_nyquist_info(pw_grid, nyq, h_inv)
            IF (ABS(h_inv(1, 2)) + ABS(h_inv(1, 3)) + ABS(h_inv(2, 1)) + &
                ABS(h_inv(2, 3)) + ABS(h_inv(3, 1)) + ABS(h_inv(3, 2)) == 0.0_dp) THEN
               IF (pw_mlir_xc_div_rks(pw_grid, 0, &
                                      [twopi*h_inv(1, 1), twopi*h_inv(2, 2), twopi*h_inv(3, 3)], &
                                      nyq, pw_to_deriv(1)%array, pw_to_deriv(2)%array, &
                                      pw_to_deriv(3)%array, vxc_r)) THEN
                  CALL timestop(handle)
                  RETURN
               END IF
            END IF
         END IF
      END IF
      fast_pw_div = (xc_deriv_method_id == xc_deriv_pw) .AND. &
                    ASSOCIATED(vxc_g%pw_grid) .AND. ASSOCIATED(tmp_g%pw_grid, vxc_g%pw_grid)
      IF (fast_pw_div) THEN
         mlir_xc_flag = MERGE(1, 0, cp2k_mlir_xc_is_enabled() /= 0_C_INT)
         CALL vxc_g%pw_grid%para%group%min(mlir_xc_flag)
         fast_pw_div = (mlir_xc_flag /= 0)
      END IF
      IF (ASSOCIATED(vxc_g%pw_grid) .AND. (.NOT. fast_pw_div)) CALL pw_zero(vxc_g)
#else
      IF (ASSOCIATED(vxc_g%pw_grid)) CALL pw_zero(vxc_g)
#endif

      DO idir = 1, 3
         IF (xc_deriv_method_id == xc_deriv_pw .AND. ASSOCIATED(vxc_g%pw_grid)) THEN
            IF (ASSOCIATED(tmp_g%pw_grid, vxc_g%pw_grid)) THEN
               ! derivative added to vxc_g directly, tmp_g keeps the transformed input
               CALL pw_transfer(pw_to_deriv(idir), tmp_g)
#if defined(__MLIR)
               IF (fast_pw_div .AND. idir == 1) THEN
                  CALL pw_copy_derive(tmp_g, vxc_g, idir)
               ELSE
                  CALL pw_derive_axpy(tmp_g, vxc_g, idir, 1.0_dp)
               END IF
#else
               CALL pw_derive_axpy(tmp_g, vxc_g, idir, 1.0_dp)
#endif
               CYCLE
            END IF
         END IF
         CALL xc_pw_derive(pw_to_deriv(idir), tmp_g, vxc_r, idir, xc_deriv_method_id, copy_to_vxcr=.FALSE.)
         IF (ASSOCIATED(tmp_g%pw_grid) .AND. ASSOCIATED(vxc_g%pw_grid)) CALL pw_axpy(tmp_g, vxc_g)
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
         TYPE(pw_${kind}$_type), INTENT(IN)                          :: pw
         TYPE(pw_c1d_gs_type), INTENT(INOUT)                   :: tmp_g
         TYPE(pw_r3d_rs_type), INTENT(INOUT)                       :: vxc_r
         INTEGER, INTENT(IN)                                :: idir, xc_deriv_method_id
         LOGICAL, INTENT(IN), OPTIONAL                      :: copy_to_vxcr
         TYPE(pw_c1d_gs_type), INTENT(IN), OPTIONAL            :: pw_g

         CHARACTER(len=*), PARAMETER                        :: routineN = 'xc_pw_derive'
         INTEGER, DIMENSION(3, 3), PARAMETER :: nd = RESHAPE([1, 0, 0, 0, 1, 0, 0, 0, 1], [3, 3])

         INTEGER                                            :: handle
         LOGICAL                                            :: derived, my_copy_to_vxcr
         #:if kind=="c1d_gs"
            TYPE(pw_r3d_rs_type) :: tmp_r
         #:endif

         CALL timeset(routineN, handle)

         my_copy_to_vxcr = .TRUE.
         IF (PRESENT(copy_to_vxcr)) my_copy_to_vxcr = copy_to_vxcr

         IF (xc_requires_tmp_g(xc_deriv_method_id)) THEN

            derived = .FALSE.
            IF (PRESENT(pw_g)) THEN
               IF (ASSOCIATED(pw_g%pw_grid)) THEN
                  IF (xc_deriv_method_id == xc_deriv_pw .AND. ASSOCIATED(pw_g%pw_grid, tmp_g%pw_grid)) THEN
                     CALL pw_copy_derive(pw_g, tmp_g, idir)
                     derived = .TRUE.
                  ELSE
                     CALL pw_copy(pw_g, tmp_g)
                  END IF
               ELSE
                  CALL pw_transfer(pw, tmp_g)
               END IF
            ELSE
               CALL pw_transfer(pw, tmp_g)
            END IF

            SELECT CASE (xc_deriv_method_id)
            CASE (xc_deriv_pw)
               IF (.NOT. derived) CALL pw_derive(tmp_g, nd(:, idir))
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
