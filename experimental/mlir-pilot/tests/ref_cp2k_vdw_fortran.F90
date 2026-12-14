! Verbatim reference extract of CP2K 213fd76 vdW_energy_half + interpolate_kernel
! (src/qs_dispersion_nonloc.F:1640-1790, 2870-2926) with ISO_C_BINDING wrapper
! for apples-to-apples correctness and performance benchmarking against MLIR.

MODULE ref_cp2k_vdw_fortran
   USE ISO_C_BINDING, ONLY: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT, C_INT32_T, C_INT64_T
   IMPLICIT NONE
   PRIVATE

   INTEGER, PARAMETER :: dp = C_DOUBLE

   INTERFACE
      SUBROUTINE cp2k_vdw_matvec_b2(nqs, kernel, t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im) &
         BIND(C, name="cp2k_vdw_matvec_b2")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE :: nqs
         REAL(KIND=C_DOUBLE), INTENT(IN) :: kernel(*), t1_re(*), t1_im(*), t2_re(*), t2_im(*)
         REAL(KIND=C_DOUBLE), INTENT(OUT) :: u1_re(*), u1_im(*), u2_re(*), u2_im(*)
      END SUBROUTINE cp2k_vdw_matvec_b2

      SUBROUTINE cp2k_vdw_matvec_b1(nqs, kernel, t_re, t_im, u_re, u_im) &
         BIND(C, name="cp2k_vdw_matvec_b1")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE :: nqs
         REAL(KIND=C_DOUBLE), INTENT(IN) :: kernel(*), t_re(*), t_im(*)
         REAL(KIND=C_DOUBLE), INTENT(OUT) :: u_re(*), u_im(*)
      END SUBROUTINE cp2k_vdw_matvec_b1
   END INTERFACE

CONTAINS

   SUBROUTINE ref_interpolate_kernel(k, kernel_of_k, nqs, nr_points, dk, kernel, d2phi_dk2)
      REAL(dp), INTENT(IN) :: k, dk
      INTEGER, INTENT(IN) :: nqs, nr_points
      REAL(dp), INTENT(OUT) :: kernel_of_k(:, :)
      REAL(dp), INTENT(IN) :: kernel(nqs, nqs, 0:nr_points), d2phi_dk2(nqs, nqs, 0:nr_points)

      INTEGER :: k_i, q1_i, q2_i
      REAL(dp) :: A, B, C, const, D

      k_i = MIN(MAX(INT(k/dk), 0), nr_points - 1)
      IF (MOD(k, dk) == 0.0_dp) THEN
         DO q1_i = 1, nqs
            DO q2_i = 1, q1_i
               kernel_of_k(q2_i, q1_i) = kernel(q2_i, q1_i, k_i)
               kernel_of_k(q1_i, q2_i) = kernel(q2_i, q1_i, k_i)
            END DO
         END DO
         RETURN
      END IF
      const = dk*dk/6.0_dp
      A = (dk*(k_i + 1.0_dp) - k)/dk
      B = (k - dk*k_i)/dk
      C = (A**3 - A)*const
      D = (B**3 - B)*const
      DO q1_i = 1, nqs
         DO q2_i = 1, q1_i
            kernel_of_k(q2_i, q1_i) = A*kernel(q2_i, q1_i, k_i) + B*kernel(q2_i, q1_i, k_i + 1) &
                                      + (C*d2phi_dk2(q2_i, q1_i, k_i) + D*d2phi_dk2(q2_i, q1_i, k_i + 1))
            kernel_of_k(q1_i, q2_i) = kernel_of_k(q2_i, q1_i)
         END DO
      END DO
   END SUBROUTINE ref_interpolate_kernel

   SUBROUTINE cp2k_fortran_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, &
                                           nqs, nr_points, dk, b2, inv_N, energy_only_i, &
                                           kernel, d2phi_dk2, thetas_h, e_acc_out) &
      BIND(C, name="cp2k_fortran_vdw_energy_half")
      INTEGER(KIND=C_INT64_T), VALUE :: nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, nqs, nr_points
      REAL(KIND=C_DOUBLE), VALUE :: dk, inv_N
      REAL(KIND=C_DOUBLE), INTENT(IN) :: b2(3)
      INTEGER(KIND=C_INT32_T), VALUE :: energy_only_i
      REAL(KIND=C_DOUBLE), INTENT(IN) :: kernel(nqs, nqs, 0:nr_points), d2phi_dk2(nqs, nqs, 0:nr_points)
      COMPLEX(KIND=C_DOUBLE_COMPLEX), INTENT(INOUT) :: thetas_h(nx, nray_alloc, nqs)
      REAL(KIND=C_DOUBLE), INTENT(OUT) :: e_acc_out

      INTEGER :: g_ray, iq, iray, ix1, ix2, iy0, iz_h0, ky, l, l_half, nqs_i, nr_i, nx_i, ny_i, nz_i, nz_h_i
      INTEGER :: nray_i, roff_i
      LOGICAL :: energy_only, even_nx, even_nz
      REAL(dp) :: e_acc, g, g2, g2_yz, w
      REAL(dp), ALLOCATABLE, DIMENSION(:) :: t1_im, t1_re, t2_im, t2_re, u1_im, u1_re, u2_im, u2_re
      REAL(dp), ALLOCATABLE, DIMENSION(:, :) :: kernel_of_k

      nx_i = INT(nx); ny_i = INT(ny); nz_i = INT(nz); nz_h_i = INT(nz_h)
      nray_i = INT(nray_loc); roff_i = INT(ray_off_loc)
      nqs_i = INT(nqs); nr_i = INT(nr_points)
      energy_only = (energy_only_i /= 0_C_INT32_T)
      even_nx = (MOD(nx_i, 2) == 0)
      even_nz = (MOD(nz_i, 2) == 0)
      l_half = (nx_i - 1)/2
      e_acc = 0.0_dp

      IF (nray_i > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(thetas_h, kernel, d2phi_dk2, energy_only, nqs_i, nr_i, dk, &
!$OMP                 nx_i, ny_i, nz_i, nz_h_i, nray_i, roff_i, even_nx, even_nz, l_half, b2, inv_N) &
!$OMP          PRIVATE(kernel_of_k, t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im, &
!$OMP                  iray, g_ray, iz_h0, iy0, ky, g2_yz, w, g2, g, l, ix1, ix2, iq) &
!$OMP          REDUCTION(+: e_acc)
         ALLOCATE (kernel_of_k(nqs_i, nqs_i))
         ALLOCATE (t1_re(nqs_i), t1_im(nqs_i), t2_re(nqs_i), t2_im(nqs_i))
         ALLOCATE (u1_re(nqs_i), u1_im(nqs_i), u2_re(nqs_i), u2_im(nqs_i))

!$OMP DO SCHEDULE(STATIC)
         DO iray = 1, nray_i
            g_ray = roff_i + iray
            iz_h0 = MOD(g_ray - 1, nz_h_i)
            iy0 = (g_ray - 1)/nz_h_i
            ky = iy0
            IF (ky > (ny_i - 1)/2) ky = ky - ny_i
            g2_yz = REAL(ky, dp)**2*b2(2) + REAL(iz_h0, dp)**2*b2(3)
            IF (iz_h0 == 0 .OR. (even_nz .AND. iz_h0 == nz_i/2)) THEN
               w = 1.0_dp
            ELSE
               w = 2.0_dp
            END IF

            ! l = 0
            g = SQRT(g2_yz)
            CALL ref_interpolate_kernel(g, kernel_of_k, nqs_i, nr_i, dk, kernel, d2phi_dk2)
            DO iq = 1, nqs_i
               t1_re(iq) = REAL(thetas_h(1, iray, iq), KIND=dp)
               t1_im(iq) = AIMAG(thetas_h(1, iray, iq))
            END DO
            CALL cp2k_vdw_matvec_b1(INT(nqs_i, KIND=C_INT), kernel_of_k, t1_re, t1_im, u1_re, u1_im)
            DO iq = 1, nqs_i
               e_acc = e_acc + w*(u1_re(iq)*t1_re(iq) + u1_im(iq)*t1_im(iq))
            END DO
            IF (.NOT. energy_only) THEN
               DO iq = 1, nqs_i
                  thetas_h(1, iray, iq) = CMPLX(inv_N*u1_re(iq), inv_N*u1_im(iq), KIND=C_DOUBLE_COMPLEX)
               END DO
            END IF

            ! l = 1 .. l_half
            DO l = 1, l_half
               ix1 = l + 1
               ix2 = nx_i + 1 - l
               g2 = REAL(l, dp)**2*b2(1) + g2_yz
               g = SQRT(g2)
               CALL ref_interpolate_kernel(g, kernel_of_k, nqs_i, nr_i, dk, kernel, d2phi_dk2)
               DO iq = 1, nqs_i
                  t1_re(iq) = REAL(thetas_h(ix1, iray, iq), KIND=dp)
                  t1_im(iq) = AIMAG(thetas_h(ix1, iray, iq))
                  t2_re(iq) = REAL(thetas_h(ix2, iray, iq), KIND=dp)
                  t2_im(iq) = AIMAG(thetas_h(ix2, iray, iq))
               END DO
               CALL cp2k_vdw_matvec_b2(INT(nqs_i, KIND=C_INT), kernel_of_k, t1_re, t1_im, t2_re, t2_im, &
                                       u1_re, u1_im, u2_re, u2_im)
               DO iq = 1, nqs_i
                  e_acc = e_acc + w*(u1_re(iq)*t1_re(iq) + u1_im(iq)*t1_im(iq))
               END DO
               DO iq = 1, nqs_i
                  e_acc = e_acc + w*(u2_re(iq)*t2_re(iq) + u2_im(iq)*t2_im(iq))
               END DO
               IF (.NOT. energy_only) THEN
                  DO iq = 1, nqs_i
                     thetas_h(ix1, iray, iq) = CMPLX(inv_N*u1_re(iq), inv_N*u1_im(iq), KIND=C_DOUBLE_COMPLEX)
                     thetas_h(ix2, iray, iq) = CMPLX(inv_N*u2_re(iq), inv_N*u2_im(iq), KIND=C_DOUBLE_COMPLEX)
                  END DO
               END IF
            END DO

            ! Even nx Nyquist mode
            IF (even_nx) THEN
               ix1 = nx_i/2 + 1
               g2 = REAL(nx_i/2, dp)**2*b2(1) + g2_yz
               g = SQRT(g2)
               CALL ref_interpolate_kernel(g, kernel_of_k, nqs_i, nr_i, dk, kernel, d2phi_dk2)
               DO iq = 1, nqs_i
                  t1_re(iq) = REAL(thetas_h(ix1, iray, iq), KIND=dp)
                  t1_im(iq) = AIMAG(thetas_h(ix1, iray, iq))
               END DO
               CALL cp2k_vdw_matvec_b1(INT(nqs_i, KIND=C_INT), kernel_of_k, t1_re, t1_im, u1_re, u1_im)
               DO iq = 1, nqs_i
                  e_acc = e_acc + w*(u1_re(iq)*t1_re(iq) + u1_im(iq)*t1_im(iq))
               END DO
               IF (.NOT. energy_only) THEN
                  DO iq = 1, nqs_i
                     thetas_h(ix1, iray, iq) = CMPLX(inv_N*u1_re(iq), inv_N*u1_im(iq), KIND=C_DOUBLE_COMPLEX)
                  END DO
               END IF
            END IF
         END DO
!$OMP END DO

         DEALLOCATE (t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im)
         DEALLOCATE (kernel_of_k)
!$OMP END PARALLEL
      END IF

      e_acc_out = e_acc
   END SUBROUTINE cp2k_fortran_vdw_energy_half

END MODULE ref_cp2k_vdw_fortran
