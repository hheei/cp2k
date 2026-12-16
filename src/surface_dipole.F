!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
MODULE surface_dipole

   USE cell_types,                      ONLY: cell_type
   USE cp_control_types,                ONLY: dft_control_type
   USE kahan_sum,                       ONLY: accurate_sum
   USE kinds,                           ONLY: dp
   USE mathconstants,                   ONLY: pi,&
                                              twopi
   USE physcon,                         ONLY: bohr
   USE pw_grid_types,                   ONLY: FULLSPACE,&
                                              HALFSPACE,&
                                              PW_MODE_LOCAL
   USE pw_types,                        ONLY: pw_c1d_gs_type,&
                                              pw_r3d_rs_type
   USE qs_energy_types,                 ONLY: qs_energy_type
   USE qs_environment_types,            ONLY: get_qs_env,&
                                              qs_environment_type
   USE qs_rho_types,                    ONLY: qs_rho_get,&
                                              qs_rho_type
#include "./base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'surface_dipole'

   PUBLIC :: calc_dipsurf_potential

CONTAINS

! **************************************************************************************************
!> \brief Accumulate transverse-plane-averaged (0,0,k) Fourier modes from a 1D G-space field.
! **************************************************************************************************
   SUBROUTINE accum_gs_plane_modes(pw_gs, idir, isurf, jsurf, n_dir, c_1d)
      TYPE(pw_c1d_gs_type), INTENT(IN)                   :: pw_gs
      INTEGER, INTENT(IN)                                :: idir, isurf, jsurf, n_dir
      COMPLEX(dp), DIMENSION(0:), INTENT(INOUT)          :: c_1d

      COMPLEX(dp)                                        :: cv
      INTEGER                                            :: idx, ig, k, ng
      LOGICAL                                            :: is_half

      IF (.NOT. ASSOCIATED(pw_gs%array) .OR. .NOT. ASSOCIATED(pw_gs%pw_grid)) RETURN
      ng = SIZE(pw_gs%array)
      IF (ng <= 0) RETURN
      is_half = (pw_gs%pw_grid%grid_span == HALFSPACE)
      IF (.NOT. is_half .AND. pw_gs%pw_grid%grid_span /= FULLSPACE) RETURN

      DO ig = 1, ng
         IF (pw_gs%pw_grid%g_hat(isurf, ig) == 0 .AND. &
             pw_gs%pw_grid%g_hat(jsurf, ig) == 0) THEN
            k = pw_gs%pw_grid%g_hat(idir, ig)
            idx = MERGE(k, k + n_dir, k >= 0)
            cv = pw_gs%array(ig)
            c_1d(idx) = c_1d(idx) + cv
            IF (is_half .AND. idx /= 0 .AND. 2*idx /= n_dir) THEN
               c_1d(n_dir - idx) = c_1d(n_dir - idx) + CONJG(cv)
            END IF
         END IF
      END DO
   END SUBROUTINE accum_gs_plane_modes

! **************************************************************************************************
!> \brief compute the surface dipole and the correction to the hartree potential
!> \param qs_env the qs environment
!> \param energy ...
!> \par History
!>      01.2014 created [MI]
!> \author MI
!> \author Soumya Ghosh added SURF_DIP_POS 19.11.2018
! **************************************************************************************************

   SUBROUTINE calc_dipsurf_potential(qs_env, energy)

      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_energy_type), POINTER                      :: energy

      CHARACTER(len=*), PARAMETER :: routineN = 'calc_dipsurf_potential'

      COMPLEX(dp), ALLOCATABLE, DIMENSION(:)             :: c_1d
      INTEGER                                            :: handle, i, idir_surfdip, ilayer_min, &
                                                            ilow, irho, ispin, isurf, iup, j, &
                                                            jsurf, m, n_dir, n_trans, width
      INTEGER, DIMENSION(3)                              :: ngrid
      INTEGER, DIMENSION(:, :), POINTER                  :: bo
      REAL(dp)                                           :: ang, cutoff, dh(3, 3), dip_fac, dip_hh, &
                                                            height_min, hh, n_trans_r, pos_surf_dip, &
                                                            psum, rhoav_min, surfarea, vdip, &
                                                            vdip_fac
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: plane_sum_tot, rhoav_loc, rhoav_thr, &
                                                            rhoavsurf, vdip_1d
      REAL(dp), DIMENSION(:, :, :), POINTER              :: r_arr, v_arr
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(pw_c1d_gs_type), POINTER                      :: rho0_s_gs, rho_core, rhoz_cneo_s_gs
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_r3d_rs_type), POINTER                      :: v_hartree_rspace
      TYPE(qs_rho_type), POINTER                         :: rho

      CALL timeset(routineN, handle)
      NULLIFY (cell, dft_control, rho, rho_core, rho0_s_gs, &
               v_hartree_rspace, rho_r, rhoz_cneo_s_gs)

      CALL get_qs_env(qs_env, &
                      dft_control=dft_control, &
                      rho=rho, &
                      rho_core=rho_core, &
                      rho0_s_gs=rho0_s_gs, &
                      rhoz_cneo_s_gs=rhoz_cneo_s_gs, &
                      cell=cell, &
                      v_hartree_rspace=v_hartree_rspace)

      ngrid(1:3) = v_hartree_rspace%pw_grid%npts(1:3)
      idir_surfdip = dft_control%dir_surf_dip

      width = 4

      DO i = 1, 3
         IF (i /= idir_surfdip) THEN
            IF (ABS(v_hartree_rspace%pw_grid%dh(idir_surfdip, i)) > 1.E-7_dp) THEN
               ! stop surface dipole defined only for slab perpendigular to one of the Cartesian axis
               CALL cp_abort(__LOCATION__, &
                             "Dipole correction only for surface perpendicular to one Cartesian axis")
!  not properly general, we assume that vectors A, B, and C are along x y and z respectively,
!  in the ortorhombic cell, but in principle it does not need to be this way, importan
!  is that the cell angles are 90 degrees.
            END IF
         END IF
      END DO

      IF (idir_surfdip == 3) THEN
         isurf = 1
         jsurf = 2
      ELSE IF (idir_surfdip == 2) THEN
         isurf = 3
         jsurf = 1
      ELSE
         isurf = 2
         jsurf = 3
      END IF

      ilow = v_hartree_rspace%pw_grid%bounds(1, idir_surfdip)
      iup = v_hartree_rspace%pw_grid%bounds(2, idir_surfdip)
      n_dir = ngrid(idir_surfdip)
      n_trans = ngrid(isurf)*ngrid(jsurf)
      n_trans_r = REAL(n_trans, dp)

      ALLOCATE (plane_sum_tot(ilow:iup), rhoav_loc(ilow:iup), rhoavsurf(ilow:iup), vdip_1d(ilow:iup))
      ALLOCATE (c_1d(0:n_dir - 1))
      c_1d = CMPLX(0.0_dp, 0.0_dp, KIND=dp)

      IF (dft_control%qs_control%gapw) THEN
         IF (dft_control%qs_control%gapw_control%nopaw_as_gpw) THEN
            CALL accum_gs_plane_modes(rho0_s_gs, idir_surfdip, isurf, jsurf, n_dir, c_1d)
            CALL accum_gs_plane_modes(rho_core, idir_surfdip, isurf, jsurf, n_dir, c_1d)
            IF (ASSOCIATED(rhoz_cneo_s_gs)) THEN
               CALL accum_gs_plane_modes(rhoz_cneo_s_gs, idir_surfdip, isurf, jsurf, n_dir, c_1d)
            END IF
         ELSE
            CALL accum_gs_plane_modes(rho0_s_gs, idir_surfdip, isurf, jsurf, n_dir, c_1d)
            IF (ASSOCIATED(rhoz_cneo_s_gs)) THEN
               CALL accum_gs_plane_modes(rhoz_cneo_s_gs, idir_surfdip, isurf, jsurf, n_dir, c_1d)
            END IF
         END IF
      ELSE
         CALL accum_gs_plane_modes(rho_core, idir_surfdip, isurf, jsurf, n_dir, c_1d)
      END IF

      IF (v_hartree_rspace%pw_grid%para%mode /= PW_MODE_LOCAL) THEN
         CALL v_hartree_rspace%pw_grid%para%group%sum(c_1d)
      END IF

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(plane_sum_tot, c_1d, ilow, iup, n_dir, n_trans_r) &
!$OMP             PRIVATE(i, j, m, ang, psum) SCHEDULE(STATIC)
      DO i = ilow, iup
         j = i - ilow
         psum = 0.0_dp
         DO m = 0, n_dir - 1
            ang = twopi*REAL(m*j, dp)/REAL(n_dir, dp)
            psum = psum + REAL(c_1d(m), dp)*COS(ang) - AIMAG(c_1d(m))*SIN(ang)
         END DO
         plane_sum_tot(i) = n_trans_r*psum
      END DO
!$OMP END PARALLEL DO
      DEALLOCATE (c_1d)

      bo => v_hartree_rspace%pw_grid%bounds_local
      dh = v_hartree_rspace%pw_grid%dh

      rhoav_loc = 0.0_dp
      CALL qs_rho_get(rho, rho_r=rho_r)
      DO ispin = 1, dft_control%nspins
         r_arr => rho_r(ispin)%array
         IF (SIZE(r_arr) == 0) CYCLE
         IF (idir_surfdip == 3) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(rhoav_loc, r_arr, bo) PRIVATE(i) SCHEDULE(STATIC)
            DO i = bo(1, 3), bo(2, 3)
               rhoav_loc(i) = rhoav_loc(i) + accurate_sum(r_arr(bo(1, 1):bo(2, 1), bo(1, 2):bo(2, 2), i))
            END DO
!$OMP END PARALLEL DO
         ELSE IF (idir_surfdip == 2) THEN
!$OMP PARALLEL DEFAULT(NONE) SHARED(rhoav_loc, r_arr, bo, ilow, iup) PRIVATE(rhoav_thr, i, j)
            ALLOCATE (rhoav_thr(bo(1, 2):bo(2, 2)))
            rhoav_thr = 0.0_dp
!$OMP DO SCHEDULE(STATIC)
            DO j = bo(1, 3), bo(2, 3)
               DO i = bo(1, 2), bo(2, 2)
                  rhoav_thr(i) = rhoav_thr(i) + SUM(r_arr(bo(1, 1):bo(2, 1), i, j))
               END DO
            END DO
!$OMP END DO
!$OMP CRITICAL
            rhoav_loc(bo(1, 2):bo(2, 2)) = rhoav_loc(bo(1, 2):bo(2, 2)) + rhoav_thr(bo(1, 2):bo(2, 2))
!$OMP END CRITICAL
            DEALLOCATE (rhoav_thr)
!$OMP END PARALLEL
         ELSE
!$OMP PARALLEL DEFAULT(NONE) SHARED(rhoav_loc, r_arr, bo, ilow, iup) PRIVATE(rhoav_thr, i, j, m)
            ALLOCATE (rhoav_thr(bo(1, 1):bo(2, 1)))
            rhoav_thr = 0.0_dp
!$OMP DO COLLAPSE(2) SCHEDULE(STATIC)
            DO m = bo(1, 3), bo(2, 3)
               DO j = bo(1, 2), bo(2, 2)
                  DO i = bo(1, 1), bo(2, 1)
                     rhoav_thr(i) = rhoav_thr(i) + r_arr(i, j, m)
                  END DO
               END DO
            END DO
!$OMP END DO
!$OMP CRITICAL
            rhoav_loc(bo(1, 1):bo(2, 1)) = rhoav_loc(bo(1, 1):bo(2, 1)) + rhoav_thr(bo(1, 1):bo(2, 1))
!$OMP END CRITICAL
            DEALLOCATE (rhoav_thr)
!$OMP END PARALLEL
         END IF
      END DO

      IF (v_hartree_rspace%pw_grid%para%mode /= PW_MODE_LOCAL) THEN
         CALL v_hartree_rspace%pw_grid%para%group%sum(rhoav_loc)
      END IF
      plane_sum_tot(ilow:iup) = plane_sum_tot(ilow:iup) + rhoav_loc(ilow:iup)

      surfarea = cell%hmat(isurf, isurf)*cell%hmat(jsurf, jsurf) - &
                 cell%hmat(isurf, jsurf)*cell%hmat(jsurf, isurf)
      rhoavsurf(ilow:iup) = plane_sum_tot(ilow:iup)/n_trans_r
      ! Note: rhoavsurf has the same dimension as rho
      IF (dft_control%pos_dir_surf_dip < 0.0_dp) THEN
         ilayer_min = ilow - 1 + MINLOC(ABS(rhoavsurf(ilow:iup)), 1)
      ELSE
         pos_surf_dip = dft_control%pos_dir_surf_dip*bohr
         ilayer_min = ilow - 1 + NINT(pos_surf_dip/dh(idir_surfdip, idir_surfdip)) + 1
      END IF
      rhoav_min = ABS(rhoavsurf(ilayer_min))
      IF (rhoav_min >= 1.E-5_dp) THEN
         CPABORT(" Dipole correction needs more vacuum space above the surface ")
      END IF

      height_min = REAL((ilayer_min - ilow), dp)*dh(idir_surfdip, idir_surfdip)

!   surface dipole form average rhoavsurf
!   \sum_i NjdjNkdkdi rhoav_i (i-imin)di
      dip_hh = 0.0_dp
      dip_fac = v_hartree_rspace%pw_grid%vol*dh(idir_surfdip, idir_surfdip)/REAL(ngrid(idir_surfdip), dp)

      DO i = ilayer_min + 1, ilayer_min + ngrid(idir_surfdip)
         hh = REAL((i - ilayer_min), dp)
         IF (i > iup) THEN
            irho = i - ngrid(idir_surfdip)
         ELSE
            irho = i
         END IF
! introduce a cutoff function to smoothen the edges
         IF (ABS(irho - ilayer_min) > width) THEN
            cutoff = 1.0_dp
         ELSE
            cutoff = ABS(SIN(0.5_dp*pi*REAL(ABS(irho - ilayer_min), dp)/REAL(width, dp)))
         END IF
         dip_hh = dip_hh + rhoavsurf(irho)*hh*dip_fac*cutoff
      END DO

      DEALLOCATE (rhoavsurf, rhoav_loc)
! for printing purposes [SGh]
      qs_env%surface_dipole_moment = dip_hh/bohr

!    1D dipole potential profile along the perpendicular coordinate
      vdip_1d = 0.0_dp
      vdip_fac = dip_hh*4.0_dp*pi

      DO i = ilayer_min + 1, ilayer_min + ngrid(idir_surfdip)
         hh = REAL((i - ilayer_min), dp)*dh(idir_surfdip, idir_surfdip)
         vdip = vdip_fac*(-0.5_dp + (hh/cell%hmat(idir_surfdip, idir_surfdip)))* &
                v_hartree_rspace%pw_grid%dvol/surfarea
         IF (i > iup) THEN
            irho = i - ngrid(idir_surfdip)
         ELSE
            irho = i
         END IF
! introduce a cutoff function to smoothen the edges
         IF (ABS(irho - ilayer_min) > width) THEN
            cutoff = 1.0_dp
         ELSE
            cutoff = ABS(SIN(0.5_dp*pi*REAL(ABS(irho - ilayer_min), dp)/REAL(width, dp)))
         END IF
         vdip_1d(irho) = vdip*cutoff
      END DO

!    Dipole correction contribution to the energy
      energy%surf_dipole = 0.5_dp*accurate_sum(vdip_1d(ilow:iup)*plane_sum_tot(ilow:iup))

!    Add the dipole potential directly to v_hartree_rspace on the realspace grid
      v_arr => v_hartree_rspace%array
      IF (SIZE(v_arr) > 0) THEN
         IF (idir_surfdip == 3) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(v_arr, vdip_1d, bo) PRIVATE(i, j, m, vdip) COLLAPSE(2) SCHEDULE(STATIC)
            DO m = bo(1, 3), bo(2, 3)
               DO j = bo(1, 2), bo(2, 2)
                  vdip = vdip_1d(m)
                  DO i = bo(1, 1), bo(2, 1)
                     v_arr(i, j, m) = v_arr(i, j, m) + vdip
                  END DO
               END DO
            END DO
!$OMP END PARALLEL DO
         ELSE IF (idir_surfdip == 2) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(v_arr, vdip_1d, bo) PRIVATE(i, j, m, vdip) COLLAPSE(2) SCHEDULE(STATIC)
            DO m = bo(1, 3), bo(2, 3)
               DO j = bo(1, 2), bo(2, 2)
                  vdip = vdip_1d(j)
                  DO i = bo(1, 1), bo(2, 1)
                     v_arr(i, j, m) = v_arr(i, j, m) + vdip
                  END DO
               END DO
            END DO
!$OMP END PARALLEL DO
         ELSE
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(v_arr, vdip_1d, bo) PRIVATE(i, j, m) COLLAPSE(2) SCHEDULE(STATIC)
            DO m = bo(1, 3), bo(2, 3)
               DO j = bo(1, 2), bo(2, 2)
                  DO i = bo(1, 1), bo(2, 1)
                     v_arr(i, j, m) = v_arr(i, j, m) + vdip_1d(i)
                  END DO
               END DO
            END DO
!$OMP END PARALLEL DO
         END IF
      END IF

      DEALLOCATE (plane_sum_tot, vdip_1d)

      CALL timestop(handle)

   END SUBROUTINE calc_dipsurf_potential

END MODULE surface_dipole
