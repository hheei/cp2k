!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
MODULE pw_plane_modes
   USE fft_lib,                         ONLY: fft_1dm,&
                                              fft_create_plan_1dm,&
                                              fft_destroy_plan
   USE fft_plan,                        ONLY: fft_plan_type
   USE fft_tools,                       ONLY: BWFFT,&
                                              fft_plan_style,&
                                              fft_type
   USE kinds,                           ONLY: dp
   USE pw_grid_types,                   ONLY: FULLSPACE,&
                                              HALFSPACE
   USE pw_types,                        ONLY: pw_c1d_gs_type
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'pw_plane_modes'
   PUBLIC :: accum_gs_plane_modes, pw_plane_inverse

CONTAINS

! **************************************************************************************************
!> \brief Accumulate local reciprocal coefficients with zero transverse wave vector.
!> \param pw_gs Fourier coefficients of a real field
!> \param idir normal axis
!> \param c_1d full spectrum along the normal, in FFT order
! **************************************************************************************************
   SUBROUTINE accum_gs_plane_modes(pw_gs, idir, c_1d)
      TYPE(pw_c1d_gs_type), INTENT(IN)                   :: pw_gs
      INTEGER, INTENT(IN)                                :: idir
      COMPLEX(dp), DIMENSION(0:), INTENT(INOUT)          :: c_1d

      COMPLEX(dp)                                        :: cv
      INTEGER                                            :: idx, ig, isurf, jsurf, k, n_dir, ng
      LOGICAL                                            :: is_half

      IF (.NOT. ASSOCIATED(pw_gs%array) .OR. .NOT. ASSOCIATED(pw_gs%pw_grid)) RETURN
      n_dir = SIZE(c_1d)
      isurf = MOD(idir, 3) + 1
      jsurf = MOD(isurf, 3) + 1
      ng = SIZE(pw_gs%array)
      IF (ng <= 0) RETURN
      is_half = (pw_gs%pw_grid%grid_span == HALFSPACE)
      IF (.NOT. is_half .AND. pw_gs%pw_grid%grid_span /= FULLSPACE) RETURN

      DO ig = 1, ng
         IF (pw_gs%pw_grid%g_hat(isurf, ig) == 0 .AND. &
             pw_gs%pw_grid%g_hat(jsurf, ig) == 0) THEN
            k = pw_gs%pw_grid%g_hat(idir, ig)
            idx = MODULO(k, n_dir)
            cv = pw_gs%array(ig)
            c_1d(idx) = c_1d(idx) + cv
            IF (is_half .AND. idx /= 0 .AND. 2*idx /= n_dir) THEN
               c_1d(n_dir - idx) = c_1d(n_dir - idx) + CONJG(cv)
            END IF
         END IF
      END DO
   END SUBROUTINE accum_gs_plane_modes

! **************************************************************************************************
!> \brief Transform the reduced axial spectrum with the configured CP2K FFT backend.
!> \param modes full axial spectrum, normalized as in the 3D PW grid
!> \param scale number of transverse samples for plane sums, one for averages
!> \param profile real-space plane profile
! **************************************************************************************************
   SUBROUTINE pw_plane_inverse(modes, scale, profile)
      COMPLEX(dp), DIMENSION(:), INTENT(IN)              :: modes
      REAL(dp), INTENT(IN)                               :: scale
      REAL(dp), DIMENSION(:), INTENT(OUT)                :: profile

      COMPLEX(dp), ALLOCATABLE, DIMENSION(:)             :: spectrum, values
      INTEGER                                            :: n, stat
      TYPE(fft_plan_type)                                :: plan

      n = SIZE(modes)
      CPASSERT(SIZE(profile) == n)
      ALLOCATE (spectrum(n), values(n))
      CALL fft_create_plan_1dm(plan, fft_type, BWFFT, .FALSE., n, 1, spectrum, values, fft_plan_style)
      ! FFTW planning may overwrite its input.
      spectrum(:) = modes
      CALL fft_1dm(plan, spectrum, values, scale, stat)
      CALL fft_destroy_plan(plan)
      CPASSERT(stat == 0)
      profile(:) = REAL(values, dp)
   END SUBROUTINE pw_plane_inverse

END MODULE pw_plane_modes
