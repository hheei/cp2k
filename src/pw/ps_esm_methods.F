!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Native 2+1D Effective Screening Medium (ESM) Poisson solver (BC1/BC2/BC3/BC3L).
!>
!>        Reuses fft_api batched 1D/2D real-to-complex and complex-to-real transforms and the
!>        Makhoul real-FFT trick (cf. pw_dct_z.F) for a cell-centered Nz-point DST-II/III base
!>        Dirichlet operator G_D^{DST}, augmented by exact symmetric rank-<=2 boundary updates
!>        for both g_par = 0 and g_par > 0 (no prefix-sum discretization error).
!>
!>        MPI layouts:
!>        - BC2 (MET_MET):       2 alltoall collectives (z-cols <-> kz-planes)
!>        - BC1/BC3/BC3L (open): 4 alltoall collectives (z-cols <-> z-planes <-> gxy-cols)
!>
!>        Sign convention (CP2K):
!>        - rho_rs = +rho_e - rho_ion = -rho_phys
!>        - v_rs   = -phi_phys, satisfying -nabla^2 v = 4*pi*rho
!>        - Physical electrode voltages V_left, V_right (Ha) map internally to v_{D,j} = -V_j.
! **************************************************************************************************
MODULE ps_esm_methods

   USE ISO_C_BINDING,                   ONLY: C_F_POINTER,&
                                              C_INT,&
                                              C_LOC
   USE fft_api,                         ONLY: fft_1d_c2r_local,&
                                              fft_1d_r2c_local,&
                                              fft_2d_c2r_local,&
                                              fft_2d_r2c_local,&
                                              fft_allocate,&
                                              fft_deallocate
   USE kahan_sum,                       ONLY: accurate_dot_product,&
                                              accurate_sum
   USE kinds,                           ONLY: dp,&
                                              int_8
   USE mathconstants,                   ONLY: fourpi,&
                                              pi,&
                                              twopi
   USE ps_esm_types,                    ONLY: &
        ESM_BC_MET_MET, ESM_BC_MET_VAC, ESM_BC_VAC_MET, ESM_BC_VAC_VAC, ESM_GCE_REF_LEFT, &
        ps_esm_metadata_type, ps_esm_parameters, ps_esm_release, ps_esm_type
   USE pw_grid_types,                   ONLY: pw_grid_type
   USE pw_types,                        ONLY: pw_r3d_rs_type

!$ USE OMP_LIB, ONLY: omp_get_max_threads

#include "../base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'ps_esm_methods'

   INTEGER, PARAMETER, PRIVATE          :: columns_per_thread = 32, n_strip = 8
   INTEGER, PARAMETER, PRIVATE          :: exp_refresh_stride = 64
   REAL(KIND=dp), PARAMETER, PRIVATE    :: exp_neg_cutoff = 40.0_dp
   REAL(KIND=dp), PARAMETER, PRIVATE    :: bc1_neutral_tol = 1.0E-6_dp

   PUBLIC :: ps_esm_create, &
             ps_esm_inv_laplace, &
             ps_esm_solve, &
             ps_esm_get_ref_esp, &
             esm_one_minus_exp_neg, &
             esm_dst2_forward_norm, &
             esm_dst3_inverse_eval, &
             esm_dst2_forward_norm_col, &
             esm_dst3_inverse_eval_col, &
             esm_voltage, &
             esm_voltage_deriv

CONTAINS

! **************************************************************************************************
!> \brief Evaluate 1 - exp(-x) for x >= 0 to <= 2 ULP without cancellation or overflow.
!> \param x non-negative argument
!> \return 1 - exp(-x)
! **************************************************************************************************
   PURE ELEMENTAL FUNCTION esm_one_minus_exp_neg(x) RESULT(val)
      REAL(KIND=dp), INTENT(IN)                          :: x
      REAL(KIND=dp)                                      :: val

      IF (x <= 1.0_dp) THEN
         val = 2.0_dp*EXP(-0.5_dp*x)*SINH(0.5_dp*x)
      ELSE
         val = 1.0_dp - EXP(-x)
      END IF

   END FUNCTION esm_one_minus_exp_neg

! **************************************************************************************************
!> \brief Compute instantaneous electrode voltage V_j(t) with optional harmonic modulation.
!> \param v0 DC voltage (Ha)
!> \param osc_frac oscillating fraction
!> \param freq angular/cyclic frequency (CP2K internal units)
!> \param phase phase shift (rad)
!> \param t_cur simulation time
!> \return effective voltage (Ha)
! **************************************************************************************************
   PURE FUNCTION esm_voltage(v0, osc_frac, freq, phase, t_cur) RESULT(val)
      REAL(KIND=dp), INTENT(IN)                          :: v0, osc_frac, freq, phase, t_cur
      REAL(KIND=dp)                                      :: val

      IF (osc_frac /= 0.0_dp) THEN
         val = v0*(1.0_dp - osc_frac + osc_frac*COS(twopi*freq*t_cur + phase))
      ELSE
         val = v0
      END IF

   END FUNCTION esm_voltage

! **************************************************************************************************
!> \brief Compute time derivative dV_j/dt of instantaneous electrode voltage V_j(t).
!> \param v0 DC voltage (Ha)
!> \param osc_frac oscillating fraction
!> \param freq cyclic frequency (CP2K internal units, 1/au_time)
!> \param phase phase shift (rad)
!> \param t_cur simulation time (au_time)
!> \return dV_j/dt (Ha/au_time)
! **************************************************************************************************
   PURE FUNCTION esm_voltage_deriv(v0, osc_frac, freq, phase, t_cur) RESULT(dval)
      REAL(KIND=dp), INTENT(IN)                          :: v0, osc_frac, freq, phase, t_cur
      REAL(KIND=dp)                                      :: dval

      IF (osc_frac /= 0.0_dp .AND. freq /= 0.0_dp) THEN
         dval = -v0*osc_frac*twopi*freq*SIN(twopi*freq*t_cur + phase)
      ELSE
         dval = 0.0_dp
      END IF

   END FUNCTION esm_voltage_deriv

! **************************************************************************************************
!> \brief Return fixed-electrode reference electrostatic potential (-V_j in CP2K sign convention).
!> \param esm_env ...
!> \param esm_params ...
!> \return ref_esp
! **************************************************************************************************
   PURE FUNCTION ps_esm_get_ref_esp(esm_env, esm_params) RESULT(ref_esp)
      TYPE(ps_esm_type), INTENT(IN)                      :: esm_env
      TYPE(ps_esm_parameters), INTENT(IN)                :: esm_params
      REAL(KIND=dp)                                      :: ref_esp

      SELECT CASE (esm_env%metadata%bc)
      CASE (ESM_BC_VAC_MET)
         ref_esp = -esm_voltage(esm_params%v_right, esm_params%osc_frac_right, &
                                esm_params%freq_right, esm_params%phase_right, esm_params%time)
      CASE (ESM_BC_MET_VAC)
         ref_esp = -esm_voltage(esm_params%v_left, esm_params%osc_frac_left, &
                                esm_params%freq_left, esm_params%phase_left, esm_params%time)
      CASE (ESM_BC_MET_MET)
         IF (esm_params%gce_ref == ESM_GCE_REF_LEFT) THEN
            ref_esp = -esm_voltage(esm_params%v_left, esm_params%osc_frac_left, &
                                   esm_params%freq_left, esm_params%phase_left, esm_params%time)
         ELSE
            ref_esp = -esm_voltage(esm_params%v_right, esm_params%osc_frac_right, &
                                   esm_params%freq_right, esm_params%phase_right, esm_params%time)
         END IF
      CASE DEFAULT
         ref_esp = 0.0_dp
      END SELECT

   END FUNCTION ps_esm_get_ref_esp

! **************************************************************************************************
!> \brief Set up immutable ESM metadata and aligned execution workspace buffers.
!> \param pw_grid real-space/reciprocal PW grid descriptor (distributed in x, y; full z local)
!> \param esm_params ESM parameters (only bc is baked into metadata)
!> \param esm_env allocated ESM environment (released first if already associated)
! **************************************************************************************************
   SUBROUTINE ps_esm_create(pw_grid, esm_params, esm_env)
      TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
      TYPE(ps_esm_parameters), INTENT(IN)                :: esm_params
      TYPE(ps_esm_type), POINTER                         :: esm_env

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'ps_esm_create'

      INTEGER                                            :: bc, handle, i, ig, ig_loc, ip, ix, iy, &
                                                            k, m, my_columns, my_gcols, my_planes, &
                                                            my_pos, ng_tot, np, nx, ny, nz
      INTEGER(KIND=int_8) :: col_cnt_8, col_disp_8, gcol_buf_8, gcol_cnt_8, gcol_disp_8, &
         gplane_cnt_8, gplane_disp_8, max_count_8, ng_tot_8, plane_buf_8, plane_cnt_8, &
         plane_disp_8, total_npts_8
      REAL(KIND=dp)                                      :: area, dz, g, g2, lz, x2
      REAL(KIND=dp), DIMENSION(2)                        :: gx, gy

      CALL timeset(routineN, handle)

      bc = esm_params%bc
      SELECT CASE (bc)
      CASE (ESM_BC_VAC_VAC, ESM_BC_MET_MET, ESM_BC_VAC_MET, ESM_BC_MET_VAC)
      CASE DEFAULT
         CPABORT("Invalid ESM boundary condition.")
      END SELECT

      ! Require c-axis orthogonal to a and b (matching pw_dct_z.F)
      IF (pw_grid%dh(3, 3) <= 0.0_dp) THEN
         CPABORT("ESM requires cell vector C along +z (h(3,3) > 0).")
      END IF
      IF (ANY(ABS([pw_grid%dh(1:2, 3), pw_grid%dh(3, 1:2)]) > 1.0E-8_dp*ABS(pw_grid%dh(3, 3)))) THEN
         CPABORT("ESM boundaries in z require cell vectors A and B in the xy plane and C along z.")
      END IF

      IF (ASSOCIATED(esm_env)) CALL ps_esm_release(esm_env)
      ALLOCATE (esm_env)

      nx = pw_grid%npts(1)
      ny = pw_grid%npts(2)
      nz = pw_grid%npts(3)
      IF (nx <= 0 .OR. ny <= 0 .OR. nz <= 0) THEN
         CPABORT("ESM requires positive grid dimensions (nx, ny, nz).")
      END IF

      ng_tot_8 = INT(nx/2 + 1, int_8)*INT(ny, int_8)
      total_npts_8 = INT(nx, int_8)*INT(ny, int_8)*INT(nz, int_8)
      max_count_8 = MIN(INT(HUGE(1), int_8), INT(HUGE(1_C_INT), int_8))
      IF (ng_tot_8 > max_count_8) THEN
         CPABORT("ESM xy reciprocal plane exceeds 32-bit index limit.")
      END IF
      IF (total_npts_8 > max_count_8*INT(MAX(1, pw_grid%para%group%num_pe), int_8)) THEN
         CPABORT("ESM grid exceeds supported 32-bit per-rank MPI/FFT count limits.")
      END IF

      ng_tot = INT(ng_tot_8)
      dz = pw_grid%dh(3, 3)
      lz = REAL(nz, dp)*dz
      area = pw_grid%vol/lz

      np = pw_grid%para%group%num_pe
      my_pos = pw_grid%para%group%mepos

      ASSOCIATE (meta => esm_env%metadata)
         meta%bc = bc
         meta%nx = nx
         meta%ny = ny
         meta%nz = nz
         meta%ng_tot = ng_tot
         meta%np = np
         meta%mepos = my_pos
         meta%total_npts = total_npts_8
         meta%dz = dz
         meta%lz = lz
         meta%area = area
         meta%dvol = pw_grid%dvol
         meta%z_left_cp2k = -0.5_dp*dz
         meta%z_right_cp2k = lz - 0.5_dp*dz

         ALLOCATE (meta%x_first(0:np - 1), meta%x_count(0:np - 1), &
                   meta%y_first(0:np - 1), meta%y_count(0:np - 1), &
                   meta%z_first(0:np - 1), meta%z_count(0:np - 1), &
                   meta%g_first(0:np - 1), meta%g_count(0:np - 1))

         DO ip = 0, np - 1
            ASSOCIATE (bo => pw_grid%para%bo(:, :, ip, 1))
               meta%x_first(ip) = bo(1, 1)
               meta%x_count(ip) = MAX(0, bo(2, 1) - bo(1, 1) + 1)
               meta%y_first(ip) = bo(1, 2)
               meta%y_count(ip) = MAX(0, bo(2, 2) - bo(1, 2) + 1)
            END ASSOCIATE
            meta%z_first(ip) = INT((INT(ip, int_8)*INT(nz, int_8))/INT(np, int_8)) + 1
            meta%z_count(ip) = INT((INT(ip + 1, int_8)*INT(nz, int_8))/INT(np, int_8) - &
                                   (INT(ip, int_8)*INT(nz, int_8))/INT(np, int_8))
            meta%g_first(ip) = INT((INT(ip, int_8)*ng_tot_8)/INT(np, int_8)) + 1
            meta%g_count(ip) = INT((INT(ip + 1, int_8)*ng_tot_8)/INT(np, int_8) - &
                                   (INT(ip, int_8)*ng_tot_8)/INT(np, int_8))
         END DO

         my_columns = meta%x_count(my_pos)*meta%y_count(my_pos)
         my_planes = meta%z_count(my_pos)
         my_gcols = meta%g_count(my_pos)
         meta%my_columns = my_columns
         meta%my_planes = my_planes
         meta%my_gcols = my_gcols

         ! Audit all MPI alltoall counts and displacements in int_8 before narrowing to default INTEGER
         ALLOCATE (meta%column_counts(np), meta%column_displs(np), &
                   meta%plane_counts(np), meta%plane_displs(np), &
                   meta%gplane_counts(np), meta%gplane_displs(np), &
                   meta%gcol_counts(np), meta%gcol_displs(np))

         col_disp_8 = 0_int_8
         plane_disp_8 = 0_int_8
         gplane_disp_8 = 0_int_8
         gcol_disp_8 = 0_int_8

         DO ip = 0, np - 1
            col_cnt_8 = INT(my_columns, int_8)*INT(meta%z_count(ip), int_8)
            plane_cnt_8 = INT(my_planes, int_8)*INT(meta%x_count(ip), int_8)*INT(meta%y_count(ip), int_8)
            gplane_cnt_8 = INT(my_planes, int_8)*INT(meta%g_count(ip), int_8)
            gcol_cnt_8 = INT(my_gcols, int_8)*INT(meta%z_count(ip), int_8)

            IF (col_cnt_8 > max_count_8 .OR. col_disp_8 > max_count_8 .OR. &
                plane_cnt_8 > max_count_8 .OR. plane_disp_8 > max_count_8 .OR. &
                gplane_cnt_8 > max_count_8 .OR. gplane_disp_8 > max_count_8 .OR. &
                gcol_cnt_8 > max_count_8 .OR. gcol_disp_8 > max_count_8) THEN
               CPABORT("ESM MPI alltoall count/displacement exceeds 32-bit integer limit.")
            END IF

            meta%column_counts(ip + 1) = INT(col_cnt_8)
            meta%column_displs(ip + 1) = INT(col_disp_8)
            meta%plane_counts(ip + 1) = INT(plane_cnt_8)
            meta%plane_displs(ip + 1) = INT(plane_disp_8)
            meta%gplane_counts(ip + 1) = INT(gplane_cnt_8)
            meta%gplane_displs(ip + 1) = INT(gplane_disp_8)
            meta%gcol_counts(ip + 1) = INT(gcol_cnt_8)
            meta%gcol_displs(ip + 1) = INT(gcol_disp_8)

            col_disp_8 = col_disp_8 + col_cnt_8
            plane_disp_8 = plane_disp_8 + plane_cnt_8
            gplane_disp_8 = gplane_disp_8 + gplane_cnt_8
            gcol_disp_8 = gcol_disp_8 + gcol_cnt_8
         END DO

         IF (col_disp_8 > max_count_8 .OR. plane_disp_8 > max_count_8 .OR. &
             2_int_8*gplane_disp_8 > max_count_8 .OR. 2_int_8*gcol_disp_8 > max_count_8) THEN
            CPABORT("ESM local workspace buffer exceeds 32-bit fft_allocate limit.")
         END IF

         ! Allocate single-owner aligned workspace buffers (reused directly for CPU MPI alltoall)
         IF (bc == ESM_BC_MET_MET) THEN
            IF (np > 1) THEN
               plane_buf_8 = MAX(1_int_8, plane_disp_8)
               CALL fft_allocate(esm_env%work%planes, [INT(plane_buf_8)])
               esm_env%work%planes(:) = 0.0_dp
            END IF
         ELSE
            gcol_buf_8 = MAX(1_int_8, gcol_disp_8, gplane_disp_8)
            IF (np > 1) THEN
               plane_buf_8 = MAX(2_int_8, plane_disp_8, 2_int_8*gcol_disp_8)
               IF (plane_buf_8 > max_count_8 .OR. gcol_buf_8 > max_count_8) THEN
                  CPABORT("ESM workspace buffer exceeds 32-bit fft_allocate limit.")
               END IF
               CALL fft_allocate(esm_env%work%planes, [INT(plane_buf_8)])
               esm_env%work%planes(:) = 0.0_dp
            END IF
            CALL fft_allocate(esm_env%work%gcols, [INT(gcol_buf_8)])
            esm_env%work%gcols(:) = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
         END IF

         ! Makhoul real-FFT DST-II/III tables: sin(pi*m*(j+1/2)/Nz) = (-1)^j * cos(pi*(Nz-m)*(j+1/2)/Nz)
         ALLOCATE (meta%position(nz), meta%sign_z(nz), meta%twiddle(0:nz/2))
         DO i = 1, nz
            IF (MOD(i, 2) == 1) THEN
               meta%position(i) = (i + 1)/2
               meta%sign_z(i) = 1.0_dp
            ELSE
               meta%position(i) = nz + 1 - i/2
               meta%sign_z(i) = -1.0_dp
            END IF
         END DO
         DO k = 0, nz/2
            meta%twiddle(k) = CMPLX(COS(0.5_dp*pi*REAL(k, dp)/REAL(nz, dp)), &
                                    -SIN(0.5_dp*pi*REAL(k, dp)/REAL(nz, dp)), KIND=dp)
         END DO

         ! Explicit continuum spectral eigenvalue table: lambda_z(m) = (pi*m/Lz)^2, m = 1..nz
         ALLOCATE (meta%lambda_z(nz))
         DO m = 1, nz
            meta%lambda_z(m) = (pi*REAL(m, dp)/lz)**2
         END DO

         ! Reciprocal in-plane metric and symmetrized Nyquist strain tensor (exact match to pw_dct_z.F)
         ALLOCATE (meta%gxy2(nx/2 + 1, ny), meta%k_xx(nx/2 + 1, ny), &
                   meta%k_xy(nx/2 + 1, ny), meta%k_yy(nx/2 + 1, ny))
         DO iy = 1, ny
            i = MODULO(iy - 1 + (ny - 1)/2, ny) - (ny - 1)/2
            gy(:) = twopi*REAL(i, dp)/REAL(ny, dp)*pw_grid%dh_inv(2, 1:2)
            DO ix = 1, nx/2 + 1
               gx(:) = twopi*REAL(ix - 1, dp)/REAL(nx, dp)*pw_grid%dh_inv(1, 1:2)
               IF (2*(ix - 1) == nx .OR. 2*i == ny) THEN
                  meta%k_xx(ix, iy) = gx(1)*gx(1) + gy(1)*gy(1)
                  meta%k_xy(ix, iy) = gx(1)*gx(2) + gy(1)*gy(2)
                  meta%k_yy(ix, iy) = gx(2)*gx(2) + gy(2)*gy(2)
               ELSE
                  meta%k_xx(ix, iy) = (gx(1) + gy(1))**2
                  meta%k_xy(ix, iy) = (gx(1) + gy(1))*(gx(2) + gy(2))
                  meta%k_yy(ix, iy) = (gx(2) + gy(2))**2
               END IF
               meta%gxy2(ix, iy) = meta%k_xx(ix, iy) + meta%k_yy(ix, iy)
            END DO
         END DO

         ! Compact O(Nx*Ny) per-mode boundary scalars (zero persistent 3D s_left storage!)
         IF (bc /= ESM_BC_MET_MET .AND. my_gcols > 0) THEN
            IF (bc == ESM_BC_VAC_VAC) THEN
               ALLOCATE (meta%m_coeff(2, my_gcols))
            ELSE
               ALLOCATE (meta%m_coeff(1, my_gcols))
            END IF
            DO ig_loc = 1, my_gcols
               ig = meta%g_first(my_pos) - 1 + ig_loc
               iy = (ig - 1)/(nx/2 + 1) + 1
               ix = ig - (iy - 1)*(nx/2 + 1)
               g2 = meta%gxy2(ix, iy)
               IF (ig == 1) THEN
                  IF (bc == ESM_BC_VAC_VAC) THEN
                     meta%m_coeff(1, ig_loc) = -twopi*lz
                     meta%m_coeff(2, ig_loc) = 0.0_dp
                  ELSE
                     meta%m_coeff(1, ig_loc) = fourpi*lz
                  END IF
               ELSE
                  g = SQRT(g2)
                  IF (bc == ESM_BC_VAC_VAC) THEN
                     meta%m_coeff(1, ig_loc) = twopi/g
                     meta%m_coeff(2, ig_loc) = EXP(-g*lz)
                  ELSE
                     x2 = 2.0_dp*g*lz
                     meta%m_coeff(1, ig_loc) = (twopi/g)*esm_one_minus_exp_neg(x2)
                  END IF
               END IF
            END DO
         END IF
      END ASSOCIATE

      CALL timestop(handle)

   END SUBROUTINE ps_esm_create

! **************************************************************************************************
!> \brief Strictly homogeneous ESM inverse Laplacian: v = G_h rho (no bias, no energy/charge checks).
!> \param esm_env ...
!> \param rho_rs real-space charge density (must not alias v_rs)
!> \param v_rs real-space homogeneous potential output
!> \param h_stress_rho optional global reciprocal-space stress terms (area diagonal added in
!>        ps_esm_solve)
! **************************************************************************************************
   SUBROUTINE ps_esm_inv_laplace(esm_env, rho_rs, v_rs, h_stress_rho)
      TYPE(ps_esm_type), INTENT(INOUT)                   :: esm_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_rs
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_rs
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(OUT), &
         OPTIONAL                                        :: h_stress_rho

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_esm_inv_laplace'

      INTEGER                                            :: handle, my_columns, my_pos, np
      REAL(KIND=dp)                                      :: c_bnd, c_dir, stress_acc(6)
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER   :: v_1d
      REAL(KIND=dp), TARGET                              :: dummy_r(1)

      CALL timeset(routineN, handle)

      np = esm_env%metadata%np
      my_pos = esm_env%metadata%mepos
      my_columns = esm_env%metadata%my_columns
      stress_acc(:) = 0.0_dp

      IF (esm_env%metadata%bc == ESM_BC_MET_MET) THEN
         ! BC2 fast path: 2 MPI alltoall collectives (z-cols <-> kz-planes)
         CALL esm_dst2_forward_real(esm_env%metadata, my_columns, rho_rs%array, v_rs%array)
         IF (np > 1) THEN
            IF (my_columns > 0) THEN
               v_1d(1:SIZE(v_rs%array)) => v_rs%array
            ELSE
               dummy_r(1) = 0.0_dp
               v_1d => dummy_r
            END IF
            CALL v_rs%pw_grid%para%group%alltoall(v_1d, esm_env%metadata%column_counts, &
                                                  esm_env%metadata%column_displs, &
                                                  esm_env%work%planes, esm_env%metadata%plane_counts, &
                                                  esm_env%metadata%plane_displs)
            IF (PRESENT(h_stress_rho)) THEN
               CALL solve_planes_bc2(esm_env%metadata, my_pos, esm_env%work%planes, &
                                     stress_acc=stress_acc)
            ELSE
               CALL solve_planes_bc2(esm_env%metadata, my_pos, esm_env%work%planes)
            END IF
            CALL v_rs%pw_grid%para%group%alltoall(esm_env%work%planes, esm_env%metadata%plane_counts, &
                                                  esm_env%metadata%plane_displs, &
                                                  v_1d, esm_env%metadata%column_counts, &
                                                  esm_env%metadata%column_displs)
         ELSE
            IF (PRESENT(h_stress_rho)) THEN
               CALL solve_planes_bc2(esm_env%metadata, my_pos, v_rs%array, &
                                     stress_acc=stress_acc)
            ELSE
               CALL solve_planes_bc2(esm_env%metadata, my_pos, v_rs%array)
            END IF
         END IF
         CALL esm_dst3_inverse_real(esm_env%metadata, my_columns, v_rs%array)
      ELSE
         ! BC1/BC3/BC3L open-boundary path: 4 MPI alltoall collectives (z-cols <-> z-planes <-> gxy-cols)
         IF (PRESENT(h_stress_rho)) THEN
            CALL solve_open_bc(esm_env, rho_rs, v_rs, stress_acc=stress_acc)
         ELSE
            CALL solve_open_bc(esm_env, rho_rs, v_rs)
         END IF
      END IF

      IF (PRESENT(h_stress_rho)) THEN
         CALL v_rs%pw_grid%para%group%sum(stress_acc)
         c_dir = esm_env%metadata%area*esm_env%metadata%lz/fourpi
         c_bnd = 0.5_dp*esm_env%metadata%area
         h_stress_rho(:, :) = 0.0_dp
         h_stress_rho(1, 1) = -c_dir*stress_acc(1) + c_bnd*stress_acc(4)
         h_stress_rho(1, 2) = -c_dir*stress_acc(2) + c_bnd*stress_acc(5)
         h_stress_rho(2, 1) = h_stress_rho(1, 2)
         h_stress_rho(2, 2) = -c_dir*stress_acc(3) + c_bnd*stress_acc(6)
      END IF

      CALL timestop(handle)

   END SUBROUTINE ps_esm_inv_laplace

! **************************************************************************************************
!> \brief Full ESM Poisson solve: homogeneous G_h rho + harmonic bias u(t) + exact discrete
!>        electric enthalpy, capacitor energy, induced electrode charges, vacuum potentials,
!>        BC1 neutrality check, and dual-density boundary leakage check.
!> \param esm_env ...
!> \param esm_params ...
!> \param rho_rs total charge density in real space (+rho_e - rho_ion)
!> \param v_rs output electrostatic potential in real space (-phi_phys)
!> \param electric_enthalpy output variational electric enthalpy Omega_es
!> \param h_stress optional total global in-plane stress tensor h_stress(1:2, 1:2)
!> \param rho_core_rs optional core charge density in real space for separate boundary check
!> \param skip_bias optional flag to omit inhomogeneous bias u(t) and return homogeneous solve
! **************************************************************************************************
   SUBROUTINE ps_esm_solve(esm_env, esm_params, rho_rs, v_rs, electric_enthalpy, h_stress, &
                           rho_core_rs, skip_bias)
      TYPE(ps_esm_type), INTENT(INOUT)                   :: esm_env
      TYPE(ps_esm_parameters), INTENT(IN)                :: esm_params
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_rs
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_rs
      REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: electric_enthalpy
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(OUT), &
         OPTIONAL                                        :: h_stress
      TYPE(pw_r3d_rs_type), INTENT(IN), OPTIONAL         :: rho_core_rs
      LOGICAL, INTENT(IN), OPTIONAL                      :: skip_bias

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'ps_esm_solve'

      INTEGER                                            :: bc, handle, ix, iy, iz, iz_l, iz_r, lb1, &
                                                            lb2, nz, ub1, ub2
      LOGICAL                                            :: do_skip_bias
      REAL(KIND=dp) :: area, bnd_core, bnd_e, dv_l_dt, dv_r_dt, dvol, e_bias_rho, e_hom, e_tot, &
         field_e, inv_nxy, lz, omega_cap, q_l_cp2k, q_r_cp2k, q_s_l, q_s_r, q_slab, red_sum(5), &
         s_l, s_r, v_left_eff, v_right_eff, vd_l, vd_r
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: u_z

      CALL timeset(routineN, handle)

      do_skip_bias = .FALSE.
      IF (PRESENT(skip_bias)) do_skip_bias = skip_bias

      bc = esm_env%metadata%bc
      nz = esm_env%metadata%nz
      lz = esm_env%metadata%lz
      area = esm_env%metadata%area
      dvol = esm_env%metadata%dvol
      inv_nxy = 1.0_dp/(REAL(esm_env%metadata%nx, dp)*REAL(esm_env%metadata%ny, dp))

      ! Homogeneous perturbation path: strictly linear v = G_h rho, zero bias/omega_cap,
      ! no boundary-density warning or BC1 neutrality abort, preserves ground-state diagnostics.
      IF (do_skip_bias) THEN
         IF (PRESENT(h_stress)) THEN
            CALL ps_esm_inv_laplace(esm_env, rho_rs, v_rs, h_stress_rho=h_stress)
         ELSE
            CALL ps_esm_inv_laplace(esm_env, rho_rs, v_rs)
         END IF
         e_hom = 0.0_dp
         IF (esm_env%metadata%my_columns > 0 .AND. SIZE(rho_rs%array) > 0) THEN
            e_hom = 0.5_dp*dvol*accurate_dot_product(rho_rs%array, v_rs%array)
         END IF
         CALL rho_rs%pw_grid%para%group%sum(e_hom)
         IF (PRESENT(h_stress)) THEN
            h_stress(1, 1) = h_stress(1, 1) + e_hom
            h_stress(2, 2) = h_stress(2, 2) + e_hom
         END IF
         IF (PRESENT(electric_enthalpy)) electric_enthalpy = e_hom
         CALL timestop(handle)
         RETURN
      END IF

      ! Dual-density boundary check on planes j = 0 and j = Nz - 1 (separate |rho_e| and |rho_core|)
      bnd_e = 0.0_dp
      bnd_core = 0.0_dp
      IF (esm_env%metadata%my_columns > 0 .AND. SIZE(rho_rs%array) > 0) THEN
         lb1 = LBOUND(rho_rs%array, 1)
         ub1 = UBOUND(rho_rs%array, 1)
         lb2 = LBOUND(rho_rs%array, 2)
         ub2 = UBOUND(rho_rs%array, 2)
         iz_l = LBOUND(rho_rs%array, 3)
         iz_r = UBOUND(rho_rs%array, 3)
         IF (PRESENT(rho_core_rs)) THEN
            IF (SIZE(rho_core_rs%array) > 0) THEN
               DO iy = lb2, ub2
                  DO ix = lb1, ub1
                     bnd_core = MAX(bnd_core, ABS(rho_core_rs%array(ix, iy, iz_l)), &
                                    ABS(rho_core_rs%array(ix, iy, iz_r)))
                     bnd_e = MAX(bnd_e, &
                                 ABS(rho_rs%array(ix, iy, iz_l) - rho_core_rs%array(ix, iy, iz_l)), &
                                 ABS(rho_rs%array(ix, iy, iz_r) - rho_core_rs%array(ix, iy, iz_r)))
                  END DO
               END DO
            END IF
         ELSE
            DO iy = lb2, ub2
               DO ix = lb1, ub1
                  bnd_e = MAX(bnd_e, ABS(rho_rs%array(ix, iy, iz_l)), &
                              ABS(rho_rs%array(ix, iy, iz_r)))
               END DO
            END DO
         END IF
      END IF
      CALL rho_rs%pw_grid%para%group%max(bnd_e)
      CALL rho_rs%pw_grid%para%group%max(bnd_core)
      esm_env%max_bnd_rho_e = bnd_e
      esm_env%max_bnd_rho_core = bnd_core

      IF (esm_params%density_check_tol > 0.0_dp) THEN
         IF (MAX(bnd_e, bnd_core) > esm_params%density_check_tol) THEN
            IF (esm_params%density_check_abort) THEN
               CALL cp_abort(__LOCATION__, &
                             "ESM boundary density leakage exceeds DENSITY_CHECK_TOL.")
            ELSE
               CALL cp_warn(__LOCATION__, &
                            "ESM boundary density leakage exceeds DENSITY_CHECK_TOL.")
            END IF
         END IF
      END IF

      ! Linear moments q_s_l = <s_L, rho>, q_s_r = <s_R, rho>, q_slab = q_s_l + q_s_r
      q_s_l = 0.0_dp
      q_s_r = 0.0_dp
      IF (esm_env%metadata%my_columns > 0 .AND. SIZE(rho_rs%array) > 0) THEN
         iz_l = LBOUND(rho_rs%array, 3)
         DO iz = 1, nz
            s_r = (REAL(iz - 1, dp) + 0.5_dp)/REAL(nz, dp)
            s_l = 1.0_dp - s_r
            q_s_l = q_s_l + s_l*accurate_sum(rho_rs%array(:, :, iz_l + iz - 1))
            q_s_r = q_s_r + s_r*accurate_sum(rho_rs%array(:, :, iz_l + iz - 1))
         END DO
         q_s_l = dvol*q_s_l
         q_s_r = dvol*q_s_r
      END IF
      red_sum(1) = q_s_l
      red_sum(2) = q_s_r
      red_sum(3:5) = 0.0_dp
      CALL rho_rs%pw_grid%para%group%sum(red_sum(1:2))
      q_s_l = red_sum(1)
      q_s_r = red_sum(2)
      q_slab = q_s_l + q_s_r

      IF (bc == ESM_BC_VAC_VAC .AND. ABS(q_slab) > bc1_neutral_tol) THEN
         IF (ABS(q_slab) > 1.0E-4_dp) THEN
            CALL cp_abort(__LOCATION__, &
                          "ESM BC1 only supports neutral slabs in M1; use BC2, BC3, or BC3L.")
         ELSE
            CALL cp_warn(__LOCATION__, &
                         "ESM BC1 |Q_slab| > 1e-6 (quadrature/guess noise); use BC2/BC3/BC3L if charged.")
         END IF
      END IF

      ! Homogeneous solve: v_rs = G_h rho_rs
      IF (PRESENT(h_stress)) THEN
         CALL ps_esm_inv_laplace(esm_env, rho_rs, v_rs, h_stress_rho=h_stress)
      ELSE
         CALL ps_esm_inv_laplace(esm_env, rho_rs, v_rs)
      END IF

      e_hom = 0.0_dp
      IF (esm_env%metadata%my_columns > 0 .AND. SIZE(rho_rs%array) > 0) THEN
         e_hom = 0.5_dp*dvol*accurate_dot_product(rho_rs%array, v_rs%array)
      END IF

      ! Inhomogeneous harmonic bias u(t) (v_{D,j} = -V_j)
      dv_l_dt = 0.0_dp
      dv_r_dt = 0.0_dp
      IF (do_skip_bias) THEN
         v_left_eff = 0.0_dp
         v_right_eff = 0.0_dp
      ELSE
         v_left_eff = esm_voltage(esm_params%v_left, esm_params%osc_frac_left, &
                                  esm_params%freq_left, esm_params%phase_left, esm_params%time)
         v_right_eff = esm_voltage(esm_params%v_right, esm_params%osc_frac_right, &
                                   esm_params%freq_right, esm_params%phase_right, esm_params%time)
         dv_l_dt = esm_voltage_deriv(esm_params%v_left, esm_params%osc_frac_left, &
                                     esm_params%freq_left, esm_params%phase_left, esm_params%time)
         dv_r_dt = esm_voltage_deriv(esm_params%v_right, esm_params%osc_frac_right, &
                                     esm_params%freq_right, esm_params%phase_right, esm_params%time)
         IF (bc == ESM_BC_VAC_VAC .OR. bc == ESM_BC_VAC_MET) THEN
            v_left_eff = 0.0_dp
            dv_l_dt = 0.0_dp
         END IF
         IF (bc == ESM_BC_VAC_VAC .OR. bc == ESM_BC_MET_VAC) THEN
            v_right_eff = 0.0_dp
            dv_r_dt = 0.0_dp
         END IF
      END IF
      vd_l = -v_left_eff
      vd_r = -v_right_eff

      ALLOCATE (u_z(nz))
      SELECT CASE (bc)
      CASE (ESM_BC_MET_MET)
         DO iz = 1, nz
            s_r = (REAL(iz - 1, dp) + 0.5_dp)/REAL(nz, dp)
            s_l = 1.0_dp - s_r
            u_z(iz) = vd_l*s_l + vd_r*s_r
         END DO
         e_bias_rho = q_s_l*vd_l + q_s_r*vd_r
         omega_cap = -(area/(8.0_dp*pi*lz))*(vd_r - vd_l)**2
         q_l_cp2k = -q_s_l - (area/(4.0_dp*pi*lz))*(vd_r - vd_l)
         q_r_cp2k = -q_s_r + (area/(4.0_dp*pi*lz))*(vd_r - vd_l)
      CASE (ESM_BC_VAC_MET)
         u_z(:) = vd_r
         e_bias_rho = q_slab*vd_r
         omega_cap = 0.0_dp
         q_l_cp2k = 0.0_dp
         q_r_cp2k = -q_slab
      CASE (ESM_BC_MET_VAC)
         u_z(:) = vd_l
         e_bias_rho = q_slab*vd_l
         omega_cap = 0.0_dp
         q_l_cp2k = -q_slab
         q_r_cp2k = 0.0_dp
      CASE (ESM_BC_VAC_VAC)
         u_z(:) = 0.0_dp
         e_bias_rho = 0.0_dp
         omega_cap = 0.0_dp
         q_l_cp2k = 0.0_dp
         q_r_cp2k = 0.0_dp
      CASE DEFAULT
         CPABORT("Invalid ESM boundary condition.")
      END SELECT

      ! Add bias to v_rs and accumulate planar boundary potentials
      red_sum(1) = e_hom
      red_sum(2) = 0.0_dp
      red_sum(3) = 0.0_dp
      IF (esm_env%metadata%my_columns > 0 .AND. SIZE(v_rs%array) > 0) THEN
         iz_l = LBOUND(v_rs%array, 3)
         iz_r = UBOUND(v_rs%array, 3)
         IF (.NOT. do_skip_bias .AND. (vd_l /= 0.0_dp .OR. vd_r /= 0.0_dp)) THEN
            DO iz = 1, nz
               IF (u_z(iz) /= 0.0_dp) v_rs%array(:, :, iz_l + iz - 1) = v_rs%array(:, :, iz_l + iz - 1) + u_z(iz)
            END DO
         END IF
         red_sum(2) = accurate_sum(v_rs%array(:, :, iz_l))
         red_sum(3) = accurate_sum(v_rs%array(:, :, iz_r))
      END IF
      DEALLOCATE (u_z)

      CALL v_rs%pw_grid%para%group%sum(red_sum(1:3))
      e_hom = red_sum(1)
      esm_env%v_vac_left = red_sum(2)*inv_nxy
      esm_env%v_vac_right = red_sum(3)*inv_nxy

      esm_env%q_slab = q_slab
      esm_env%q_left = -q_l_cp2k
      esm_env%q_right = -q_r_cp2k
      esm_env%e_hom = e_hom
      esm_env%e_bias = e_bias_rho
      esm_env%omega_cap = omega_cap
      esm_env%slab_enthalpy = e_hom + e_bias_rho
      e_tot = esm_env%slab_enthalpy + omega_cap
      esm_env%electric_enthalpy = e_tot
      esm_env%ehartree = e_tot
      field_e = 0.5_dp*(2.0_dp*e_hom + e_bias_rho) + &
                0.5_dp*(esm_env%q_left*v_left_eff + esm_env%q_right*v_right_eff)
      esm_env%field_energy_full = field_e
      esm_env%v_left_eff = v_left_eff
      esm_env%v_right_eff = v_right_eff
      esm_env%dv_left_dt = dv_l_dt
      esm_env%dv_right_dt = dv_r_dt
      esm_env%p_elec = -(esm_env%q_left*dv_l_dt + esm_env%q_right*dv_r_dt)

      ! Area diagonal is strictly E_hom - Omega_cap (linear bias <rho, u> is area-invariant)
      IF (PRESENT(h_stress)) THEN
         h_stress(1, 1) = h_stress(1, 1) + (e_hom - omega_cap)
         h_stress(2, 2) = h_stress(2, 2) + (e_hom - omega_cap)
      END IF

      IF (PRESENT(electric_enthalpy)) electric_enthalpy = e_tot

      CALL timestop(handle)

   END SUBROUTINE ps_esm_solve

! **************************************************************************************************
!> \brief Strictly normalized forward 1D DST-II for a single column via Makhoul real FFT:
!>        coef(m) = (2/Nz) * sum_j S_m(t_j) * x(j) for m < Nz, (1/Nz) for m = Nz.
!> \param nz grid length in z
!> \param twiddle exp(-i*pi*k/(2*nz)) (0:nz/2)
!> \param spec_col FFT output spectrum column (0:nz/2)
!> \param coef_col normalized DST-II coefficients (nz)
! **************************************************************************************************
   PURE SUBROUTINE esm_dst2_forward_norm_col(nz, twiddle, spec_col, coef_col)
      INTEGER, INTENT(IN)                                :: nz
      COMPLEX(KIND=dp), INTENT(IN)                       :: twiddle(0:nz/2), spec_col(0:nz/2)
      REAL(KIND=dp), INTENT(OUT)                         :: coef_col(nz)

      COMPLEX(KIND=dp)                                   :: w
      INTEGER                                            :: k
      REAL(KIND=dp)                                      :: inv_nz, two_inv_nz

      inv_nz = 1.0_dp/REAL(nz, dp)
      two_inv_nz = 2.0_dp*inv_nz

      ! k = 0 maps to m = nz (orthogonal norm Nz -> weight 1/Nz)
      coef_col(nz) = inv_nz*REAL(spec_col(0), KIND=dp)
      DO k = 1, nz/2
         w = twiddle(k)*spec_col(k)
         coef_col(k) = two_inv_nz*(-AIMAG(w))
         coef_col(nz - k) = two_inv_nz*REAL(w, KIND=dp)
      END DO

   END SUBROUTINE esm_dst2_forward_norm_col

! **************************************************************************************************
!> \brief Strictly normalized forward 1D DST-II via Makhoul real FFT (batched wrapper).
!> \param nz grid length in z
!> \param twiddle exp(-i*pi*k/(2*nz)) (0:nz/2)
!> \param spectrum FFT output spectrum (0:nz/2, n_cols)
!> \param n_cols number of columns in batch
!> \param coef normalized DST-II coefficients (nz, n_cols)
! **************************************************************************************************
   SUBROUTINE esm_dst2_forward_norm(nz, twiddle, spectrum, n_cols, coef)
      INTEGER, INTENT(IN)                                :: nz
      COMPLEX(KIND=dp), INTENT(IN)                       :: twiddle(0:nz/2)
      INTEGER, INTENT(IN)                                :: n_cols
      COMPLEX(KIND=dp), INTENT(IN)                       :: spectrum(0:nz/2, n_cols)
      REAL(KIND=dp), INTENT(OUT)                         :: coef(nz, n_cols)

      INTEGER                                            :: j

      DO j = 1, n_cols
         CALL esm_dst2_forward_norm_col(nz, twiddle, spectrum(:, j), coef(:, j))
      END DO

   END SUBROUTINE esm_dst2_forward_norm

! **************************************************************************************************
!> \brief Pack DST-III expansion coefficients for a single column into Makhoul c2r spectrum so
!>        the inverse FFT evaluates sum_{m=1}^{Nz} coef(m) * S_m(t_j) directly with NO extra w_m.
!> \param nz grid length in z
!> \param twiddle exp(-i*pi*k/(2*nz)) (0:nz/2)
!> \param coef_col DST-III expansion coefficients (nz)
!> \param spec_col FFT input spectrum column (0:nz/2)
! **************************************************************************************************
   PURE SUBROUTINE esm_dst3_inverse_eval_col(nz, twiddle, coef_col, spec_col)
      INTEGER, INTENT(IN)                                :: nz
      COMPLEX(KIND=dp), INTENT(IN)                       :: twiddle(0:nz/2)
      REAL(KIND=dp), INTENT(IN)                          :: coef_col(nz)
      COMPLEX(KIND=dp), INTENT(OUT)                      :: spec_col(0:nz/2)

      INTEGER                                            :: k

      ! k = 0 maps to m = nz (factor 1 in c2r)
      spec_col(0) = CMPLX(coef_col(nz), 0.0_dp, KIND=dp)
      ! k = 1..nz/2 map to m = k and m = nz - k (factor 0.5 cancels c2r's factor of 2)
      DO k = 1, nz/2
         spec_col(k) = 0.5_dp*CONJG(twiddle(k))*CMPLX(coef_col(nz - k), -coef_col(k), KIND=dp)
      END DO

   END SUBROUTINE esm_dst3_inverse_eval_col

! **************************************************************************************************
!> \brief Pack DST-III expansion coefficients into Makhoul c2r spectrum (batched wrapper).
!> \param nz grid length in z
!> \param twiddle exp(-i*pi*k/(2*nz)) (0:nz/2)
!> \param n_cols number of columns in batch
!> \param coef DST-III expansion coefficients (nz, n_cols)
!> \param spectrum FFT input spectrum (0:nz/2, n_cols)
! **************************************************************************************************
   SUBROUTINE esm_dst3_inverse_eval(nz, twiddle, n_cols, coef, spectrum)
      INTEGER, INTENT(IN)                                :: nz
      COMPLEX(KIND=dp), INTENT(IN)                       :: twiddle(0:nz/2)
      INTEGER, INTENT(IN)                                :: n_cols
      REAL(KIND=dp), INTENT(IN)                          :: coef(nz, n_cols)
      COMPLEX(KIND=dp), INTENT(OUT)                      :: spectrum(0:nz/2, n_cols)

      INTEGER                                            :: j

      DO j = 1, n_cols
         CALL esm_dst3_inverse_eval_col(nz, twiddle, coef(:, j), spectrum(:, j))
      END DO

   END SUBROUTINE esm_dst3_inverse_eval

! **************************************************************************************************
!> \brief Batched forward DST-II for real-space z-columns (BC2 fast path).
!> \param meta ...
!> \param n_columns ...
!> \param rho ...
!> \param coef ...
! **************************************************************************************************
   SUBROUTINE esm_dst2_forward_real(meta, n_columns, rho, coef)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      INTEGER, INTENT(IN)                                :: n_columns
      REAL(KIND=dp), INTENT(IN)                          :: rho(n_columns, meta%nz)
      REAL(KIND=dp), INTENT(INOUT)                       :: coef(n_columns, meta%nz)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: spectrum
      INTEGER                                            :: first, hi, i, j, k, lo, n_batch, nz
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: coef_col
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: samples

      IF (n_columns == 0) RETURN
      nz = meta%nz
      CALL create_column_buffers(nz, n_batch, samples, spectrum)

      DO first = 0, n_columns - 1, n_batch
!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, meta, n_batch, n_columns, nz, rho, samples) &
!$OMP             PRIVATE(hi, i, j, k, lo)
         DO lo = 1, MIN(n_batch, n_columns - first), n_strip
            hi = MIN(lo + n_strip - 1, n_columns - first)
            DO i = 1, nz
               k = meta%position(i)
               DO j = lo, hi
                  samples(k, j) = meta%sign_z(i)*rho(first + j, i)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO

         CALL fft_1d_r2c_local(nz, n_batch, .FALSE., .FALSE., SIZE(samples, 1), SIZE(spectrum, 1), &
                               samples, spectrum)

!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(coef, first, meta, n_batch, n_columns, nz, spectrum) &
!$OMP          PRIVATE(coef_col, hi, i, j, lo)
         ALLOCATE (coef_col(nz))
!$OMP DO SCHEDULE(STATIC)
         DO lo = 1, MIN(n_batch, n_columns - first), n_strip
            hi = MIN(lo + n_strip - 1, n_columns - first)
            DO j = lo, hi
               CALL esm_dst2_forward_norm_col(nz, meta%twiddle, spectrum(:, j), coef_col)
               DO i = 1, nz
                  coef(first + j, i) = coef_col(i)
               END DO
            END DO
         END DO
!$OMP END DO
         DEALLOCATE (coef_col)
!$OMP END PARALLEL
      END DO

      CALL fft_deallocate(samples)
      CALL fft_deallocate(spectrum)

   END SUBROUTINE esm_dst2_forward_real

! **************************************************************************************************
!> \brief Batched inverse DST-III evaluation in place for real-space z-columns (BC2 fast path).
!> \param meta ...
!> \param n_columns ...
!> \param v ...
! **************************************************************************************************
   SUBROUTINE esm_dst3_inverse_real(meta, n_columns, v)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      INTEGER, INTENT(IN)                                :: n_columns
      REAL(KIND=dp), INTENT(INOUT)                       :: v(n_columns, meta%nz)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: spectrum
      INTEGER                                            :: first, hi, i, j, k, lo, n_batch, nz
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: coef_col
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: samples

      IF (n_columns == 0) RETURN
      nz = meta%nz
      CALL create_column_buffers(nz, n_batch, samples, spectrum)

      DO first = 0, n_columns - 1, n_batch
!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(first, meta, n_batch, n_columns, nz, spectrum, v) &
!$OMP          PRIVATE(coef_col, hi, i, j, lo)
         ALLOCATE (coef_col(nz))
!$OMP DO SCHEDULE(STATIC)
         DO lo = 1, MIN(n_batch, n_columns - first), n_strip
            hi = MIN(lo + n_strip - 1, n_columns - first)
            DO j = lo, hi
               DO i = 1, nz
                  coef_col(i) = v(first + j, i)
               END DO
               CALL esm_dst3_inverse_eval_col(nz, meta%twiddle, coef_col, spectrum(:, j))
            END DO
         END DO
!$OMP END DO
         DEALLOCATE (coef_col)
!$OMP END PARALLEL

         CALL fft_1d_c2r_local(nz, n_batch, .FALSE., .FALSE., SIZE(spectrum, 1), SIZE(samples, 1), &
                               spectrum, samples)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, meta, n_batch, n_columns, nz, samples, v) &
!$OMP             PRIVATE(hi, i, j, k, lo)
         DO lo = 1, MIN(n_batch, n_columns - first), n_strip
            hi = MIN(lo + n_strip - 1, n_columns - first)
            DO i = 1, nz
               k = meta%position(i)
               DO j = lo, hi
                  v(first + j, i) = meta%sign_z(i)*samples(k, j)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO
      END DO

      CALL fft_deallocate(samples)
      CALL fft_deallocate(spectrum)

   END SUBROUTINE esm_dst3_inverse_real

! **************************************************************************************************
!> \brief Allocate aligned column batch buffers for 1D real FFTs (even leading dim, int_8 checked).
!> \param nz ...
!> \param n_batch ...
!> \param samples ...
!> \param spectrum ...
! **************************************************************************************************
   SUBROUTINE create_column_buffers(nz, n_batch, samples, spectrum)
      INTEGER, INTENT(IN)                                :: nz
      INTEGER, INTENT(OUT)                               :: n_batch
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(OUT), POINTER                            :: samples
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(OUT), POINTER                            :: spectrum

      INTEGER                                            :: n_threads
      INTEGER(KIND=int_8)                                :: ld_c_8, ld_r_8, max_count_8, n_batch_8

      n_threads = 1
!$    n_threads = omp_get_max_threads()
      ! Ensure even batch size so complex modes (Re, Im) pack cleanly in pairs
      n_batch_8 = INT(columns_per_thread, int_8)*INT(n_threads, int_8)
      n_batch_8 = n_batch_8 + MOD(n_batch_8, 2_int_8)
      ld_r_8 = INT(nz, int_8) + INT(MOD(nz, 2), int_8)
      ld_c_8 = INT(nz/2 + 1, int_8)
      max_count_8 = MIN(INT(HUGE(0), int_8), INT(HUGE(1_C_INT), int_8))
      IF (n_batch_8 > max_count_8 .OR. ld_r_8 > max_count_8 .OR. ld_c_8 > max_count_8 .OR. &
          ld_r_8*n_batch_8 > max_count_8 .OR. ld_c_8*n_batch_8 > max_count_8) THEN
         CALL cp_abort(__LOCATION__, "ESM column FFT scratch exceeds 32-bit fft_allocate limit.")
      END IF
      n_batch = INT(n_batch_8)
      NULLIFY (samples, spectrum)
      CALL fft_allocate(samples, [INT(ld_r_8), n_batch])
      CALL fft_allocate(spectrum, [INT(ld_c_8), n_batch])
      spectrum(0:nz/2, 1:n_batch) => spectrum
      samples(:, :) = 0.0_dp
      spectrum(:, :) = CMPLX(0.0_dp, 0.0_dp, KIND=dp)

   END SUBROUTINE create_column_buffers

! **************************************************************************************************
!> \brief Allocate aligned 2D plane FFT scratch buffers (bounded by n_planes, int_8 checked).
!> \param nx ...
!> \param ny ...
!> \param n_planes ...
!> \param odd_xy ...
!> \param n_batch ...
!> \param plane_r ...
!> \param plane_g ...
! **************************************************************************************************
   SUBROUTINE alloc_plane_buffers(nx, ny, n_planes, odd_xy, n_batch, plane_r, plane_g)
      INTEGER, INTENT(IN)                                :: nx, ny, n_planes
      LOGICAL, INTENT(OUT)                               :: odd_xy
      INTEGER, INTENT(OUT)                               :: n_batch
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(OUT), POINTER                            :: plane_r
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(OUT), POINTER                            :: plane_g

      INTEGER                                            :: n_threads
      INTEGER(KIND=int_8)                                :: g_size_8, max_count_8, n_batch_8, &
                                                            r_size_8

      n_threads = 1
!$    n_threads = omp_get_max_threads()
      odd_xy = MOD(INT(nx, int_8)*INT(ny, int_8), 2_int_8) == 1_int_8
      IF (odd_xy) THEN
         ! Pad odd nx*ny to even batches for 16-byte SIMD alignment, bounded by actual plane count
         n_batch_8 = MIN(2_int_8*INT(n_threads, int_8), &
                         ((INT(n_planes, int_8) + 1_int_8)/2_int_8)*2_int_8)
      ELSE
         n_batch_8 = MIN(INT(n_threads, int_8), INT(n_planes, int_8))
      END IF
      max_count_8 = MIN(INT(HUGE(0), int_8), INT(HUGE(1_C_INT), int_8))
      r_size_8 = INT(nx, int_8)*INT(ny, int_8)*n_batch_8
      g_size_8 = INT(nx/2 + 1, int_8)*INT(ny, int_8)*n_batch_8
      IF (n_batch_8 > max_count_8 .OR. r_size_8 > max_count_8 .OR. g_size_8 > max_count_8) THEN
         CALL cp_abort(__LOCATION__, "ESM plane FFT scratch exceeds 32-bit fft_allocate limit.")
      END IF
      n_batch = INT(n_batch_8)
      NULLIFY (plane_r, plane_g)
      CALL fft_allocate(plane_r, [nx, ny, n_batch])
      CALL fft_allocate(plane_g, [nx/2 + 1, ny, n_batch])

   END SUBROUTINE alloc_plane_buffers

! **************************************************************************************************
!> \brief Apply 4*pi/(gxy2 + lambda_z) in local kz-planes (BC2 fast path; zero low-rank update).
!> \param meta ...
!> \param my_pos ...
!> \param planes ...
!> \param stress_acc optional local stress accumulator (dir_xx, dir_xy, dir_yy, bnd_*)
! **************************************************************************************************
   SUBROUTINE solve_planes_bc2(meta, my_pos, planes, stress_acc)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      INTEGER, INTENT(IN)                                :: my_pos
      REAL(KIND=dp), INTENT(INOUT)                       :: planes(*)
      REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: stress_acc(6)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_g
      INTEGER                                            :: first, ip, ix, iy, k, m, my_planes, &
                                                            n_batch, n_fft, n_plane, nx, ny
      LOGICAL                                            :: do_stress, odd_xy
      REAL(KIND=dp)                                      :: dir_xx, dir_xy, dir_yy, g2, gz2, s_vd, &
                                                            scale_xy, w_m, w_x
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_r

      do_stress = PRESENT(stress_acc)
      IF (do_stress) stress_acc(:) = 0.0_dp
      my_planes = meta%z_count(my_pos)
      IF (my_planes == 0) RETURN
      nx = meta%nx
      ny = meta%ny
      scale_xy = fourpi/(REAL(nx, dp)*REAL(ny, dp))
      dir_xx = 0.0_dp
      dir_xy = 0.0_dp
      dir_yy = 0.0_dp

      CALL alloc_plane_buffers(nx, ny, my_planes, odd_xy, n_batch, plane_r, plane_g)
      plane_r(:, :, :) = 0.0_dp

      DO first = 0, my_planes - 1, n_batch
         n_plane = MIN(n_batch, my_planes - first)
         n_fft = MERGE(n_batch, n_plane, odd_xy)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, meta, n_plane, plane_r, planes) PRIVATE(ip, k)
         DO k = 1, n_plane
            DO ip = 0, meta%np - 1
               CALL copy_block(meta, ip, first + k, planes, plane_r(:, :, k), to_plane=.TRUE.)
            END DO
         END DO
!$OMP END PARALLEL DO

         CALL fft_2d_r2c_local([nx, ny], n_fft, .FALSE., .FALSE., plane_r, plane_g)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(do_stress, first, meta, my_pos, n_plane, nx, ny, plane_g, scale_xy) &
!$OMP             PRIVATE(g2, gz2, ix, iy, k, m, s_vd, w_m, w_x) &
!$OMP             REDUCTION(+:dir_xx, dir_xy, dir_yy)
         DO k = 1, n_plane
            m = meta%z_first(my_pos) - 1 + first + k
            gz2 = meta%lambda_z(m)
            w_m = MERGE(1.0_dp, 0.5_dp, m == meta%nz)
            DO iy = 1, ny
               DO ix = 1, nx/2 + 1
                  g2 = meta%gxy2(ix, iy) + gz2
                  plane_g(ix, iy, k) = plane_g(ix, iy, k)*(scale_xy/g2)
                  IF (do_stress .AND. (ix > 1 .OR. iy > 1)) THEN
                     w_x = 2.0_dp
                     IF (ix == 1 .OR. (MOD(nx, 2) == 0 .AND. ix == nx/2 + 1)) w_x = 1.0_dp
                     s_vd = w_x*w_m*(REAL(plane_g(ix, iy, k), KIND=dp)**2 + &
                                     AIMAG(plane_g(ix, iy, k))**2)
                     dir_xx = dir_xx + meta%k_xx(ix, iy)*s_vd
                     dir_xy = dir_xy + meta%k_xy(ix, iy)*s_vd
                     dir_yy = dir_yy + meta%k_yy(ix, iy)*s_vd
                  END IF
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO

         CALL fft_2d_c2r_local([nx, ny], n_fft, .FALSE., .FALSE., plane_g, plane_r)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, meta, n_plane, plane_r, planes) PRIVATE(ip, k)
         DO k = 1, n_plane
            DO ip = 0, meta%np - 1
               CALL copy_block(meta, ip, first + k, planes, plane_r(:, :, k), to_plane=.FALSE.)
            END DO
         END DO
!$OMP END PARALLEL DO
      END DO

      IF (do_stress) THEN
         stress_acc(1) = dir_xx
         stress_acc(2) = dir_xy
         stress_acc(3) = dir_yy
      END IF

      CALL fft_deallocate(plane_r)
      CALL fft_deallocate(plane_g)

   END SUBROUTINE solve_planes_bc2

! **************************************************************************************************
!> \brief Open-boundary solve path (BC1/BC3/BC3L) using 4 MPI alltoall collectives and reusing
!>        work%planes and work%gcols directly (zero persistent 3D s_left arrays).
!> \param esm_env ...
!> \param rho_rs ...
!> \param v_rs ...
!> \param stress_acc optional local stress accumulator (dir_*, bnd_*)
! **************************************************************************************************
   SUBROUTINE solve_open_bc(esm_env, rho_rs, v_rs, stress_acc)
      TYPE(ps_esm_type), INTENT(INOUT)                   :: esm_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_rs
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_rs
      REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: stress_acc(6)

      COMPLEX(KIND=dp), DIMENSION(:), POINTER            :: z_view
      INTEGER                                            :: my_columns, my_gcols, my_planes, np, nz
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER   :: rho_1d, v_1d
      REAL(KIND=dp), TARGET                              :: dummy_r(1)

      IF (PRESENT(stress_acc)) stress_acc(:) = 0.0_dp
      np = esm_env%metadata%np
      nz = esm_env%metadata%nz
      my_columns = esm_env%metadata%my_columns
      my_planes = esm_env%metadata%my_planes
      my_gcols = esm_env%metadata%my_gcols

      IF (np == 1) THEN
         CALL xy_r2c_to_gcols(esm_env%metadata, rho_rs%array, esm_env%work%gcols)
         IF (PRESENT(stress_acc)) THEN
            CALL solve_gcols_open_bc(esm_env%metadata, esm_env%work%gcols, stress_acc=stress_acc)
         ELSE
            CALL solve_gcols_open_bc(esm_env%metadata, esm_env%work%gcols)
         END IF
         CALL gcols_to_xy_c2r(esm_env%metadata, esm_env%work%gcols, v_rs%array)
         RETURN
      END IF

      ! Alltoall 1: z-cols (real) -> z-planes (real)
      IF (my_columns > 0) THEN
         rho_1d(1:SIZE(rho_rs%array)) => rho_rs%array
      ELSE
         dummy_r(1) = 0.0_dp
         rho_1d => dummy_r
      END IF
      CALL rho_rs%pw_grid%para%group%alltoall(rho_1d, esm_env%metadata%column_counts, &
                                              esm_env%metadata%column_displs, &
                                              esm_env%work%planes, esm_env%metadata%plane_counts, &
                                              esm_env%metadata%plane_displs)

      ! 2D R2C FFT on local z-planes, packed into work%gcols (acting as gplane_send)
      CALL xy_r2c_planes_pack(esm_env%metadata, esm_env%work%planes, esm_env%work%gcols)

      ! Alltoall 2: gplane_send (work%gcols) -> gcol_recv (work%planes viewed as complex)
      CALL C_F_POINTER(C_LOC(esm_env%work%planes), z_view, [SIZE(esm_env%work%planes)/2])
      CALL rho_rs%pw_grid%para%group%alltoall(esm_env%work%gcols, esm_env%metadata%gplane_counts, &
                                              esm_env%metadata%gplane_displs, &
                                              z_view, esm_env%metadata%gcol_counts, &
                                              esm_env%metadata%gcol_displs)

      ! Unpack blocks into contiguous (nz, my_gcols) inside work%gcols
      CALL unpack_gcols(esm_env%metadata, z_view, esm_env%work%gcols)

      ! Batched 1D DST-II/III + spectral division + on-the-fly low-rank boundary update
      IF (PRESENT(stress_acc)) THEN
         CALL solve_gcols_open_bc(esm_env%metadata, esm_env%work%gcols, stress_acc=stress_acc)
      ELSE
         CALL solve_gcols_open_bc(esm_env%metadata, esm_env%work%gcols)
      END IF

      ! Repack (nz, my_gcols) -> gcol_send (z_view inside work%planes)
      CALL pack_gcols(esm_env%metadata, esm_env%work%gcols, z_view)

      ! Alltoall 3: gcol_send (z_view) -> gplane_recv (work%gcols)
      CALL v_rs%pw_grid%para%group%alltoall(z_view, esm_env%metadata%gcol_counts, &
                                            esm_env%metadata%gcol_displs, &
                                            esm_env%work%gcols, esm_env%metadata%gplane_counts, &
                                            esm_env%metadata%gplane_displs)

      ! 2D C2R FFT on local z-planes, reading work%gcols -> writing work%planes
      CALL xy_c2r_planes_unpack(esm_env%metadata, esm_env%work%gcols, esm_env%work%planes)

      ! Alltoall 4: z-planes (real) -> z-cols (real)
      IF (my_columns > 0) THEN
         v_1d(1:SIZE(v_rs%array)) => v_rs%array
      ELSE
         dummy_r(1) = 0.0_dp
         v_1d => dummy_r
      END IF
      CALL v_rs%pw_grid%para%group%alltoall(esm_env%work%planes, esm_env%metadata%plane_counts, &
                                            esm_env%metadata%plane_displs, &
                                            v_1d, esm_env%metadata%column_counts, &
                                            esm_env%metadata%column_displs)

   END SUBROUTINE solve_open_bc

! **************************************************************************************************
!> \brief Single-rank 2D R2C FFT from real-space (nx, ny, nz) into (nz, ng_tot).
!> \param meta ...
!> \param rho ...
!> \param gcols ...
! **************************************************************************************************
   SUBROUTINE xy_r2c_to_gcols(meta, rho, gcols)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      REAL(KIND=dp), INTENT(IN)                          :: rho(meta%nx, meta%ny, meta%nz)
      COMPLEX(KIND=dp), INTENT(OUT)                      :: gcols(meta%nz, meta%ng_tot)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_g
      INTEGER                                            :: first, ig, ix, iy, k, n_batch, n_fft, &
                                                            n_plane, nx, ny, nz
      LOGICAL                                            :: odd_xy
      REAL(KIND=dp)                                      :: inv_nxy
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_r

      nx = meta%nx
      ny = meta%ny
      nz = meta%nz
      inv_nxy = 1.0_dp/(REAL(nx, dp)*REAL(ny, dp))

      CALL alloc_plane_buffers(nx, ny, nz, odd_xy, n_batch, plane_r, plane_g)
      plane_r(:, :, :) = 0.0_dp

      DO first = 0, nz - 1, n_batch
         n_plane = MIN(n_batch, nz - first)
         n_fft = MERGE(n_batch, n_plane, odd_xy)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, n_plane, nx, ny, plane_r, rho) PRIVATE(k)
         DO k = 1, n_plane
            plane_r(1:nx, 1:ny, k) = rho(1:nx, 1:ny, first + k)
         END DO
!$OMP END PARALLEL DO

         CALL fft_2d_r2c_local([nx, ny], n_fft, .FALSE., .FALSE., plane_r, plane_g)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, gcols, inv_nxy, n_plane, nx, ny, plane_g) PRIVATE(ig, ix, iy, k)
         DO iy = 1, ny
            DO ix = 1, nx/2 + 1
               ig = (iy - 1)*(nx/2 + 1) + ix
               DO k = 1, n_plane
                  gcols(first + k, ig) = inv_nxy*plane_g(ix, iy, k)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO
      END DO

      CALL fft_deallocate(plane_r)
      CALL fft_deallocate(plane_g)

   END SUBROUTINE xy_r2c_to_gcols

! **************************************************************************************************
!> \brief Single-rank 2D C2R FFT from (nz, ng_tot) into real-space (nx, ny, nz).
!> \param meta ...
!> \param gcols ...
!> \param v ...
! **************************************************************************************************
   SUBROUTINE gcols_to_xy_c2r(meta, gcols, v)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      COMPLEX(KIND=dp), INTENT(IN)                       :: gcols(meta%nz, meta%ng_tot)
      REAL(KIND=dp), INTENT(OUT)                         :: v(meta%nx, meta%ny, meta%nz)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_g
      INTEGER                                            :: first, ig, ix, iy, k, n_batch, n_fft, &
                                                            n_plane, nx, ny, nz
      LOGICAL                                            :: odd_xy
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_r

      nx = meta%nx
      ny = meta%ny
      nz = meta%nz

      CALL alloc_plane_buffers(nx, ny, nz, odd_xy, n_batch, plane_r, plane_g)
      plane_g(:, :, :) = CMPLX(0.0_dp, 0.0_dp, KIND=dp)

      DO first = 0, nz - 1, n_batch
         n_plane = MIN(n_batch, nz - first)
         n_fft = MERGE(n_batch, n_plane, odd_xy)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, gcols, n_plane, nx, ny, plane_g) PRIVATE(ig, ix, iy, k)
         DO iy = 1, ny
            DO ix = 1, nx/2 + 1
               ig = (iy - 1)*(nx/2 + 1) + ix
               DO k = 1, n_plane
                  plane_g(ix, iy, k) = gcols(first + k, ig)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO

         CALL fft_2d_c2r_local([nx, ny], n_fft, .FALSE., .FALSE., plane_g, plane_r)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, n_plane, nx, ny, plane_r, v) PRIVATE(k)
         DO k = 1, n_plane
            v(1:nx, 1:ny, first + k) = plane_r(1:nx, 1:ny, k)
         END DO
!$OMP END PARALLEL DO
      END DO

      CALL fft_deallocate(plane_r)
      CALL fft_deallocate(plane_g)

   END SUBROUTINE gcols_to_xy_c2r

! **************************************************************************************************
!> \brief Multi-rank 2D R2C FFT over local z-planes, packed by destination rank for Alltoall 2.
!> \param meta ...
!> \param planes ...
!> \param gplanes ...
! **************************************************************************************************
   SUBROUTINE xy_r2c_planes_pack(meta, planes, gplanes)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      REAL(KIND=dp), INTENT(INOUT)                       :: planes(*)
      COMPLEX(KIND=dp), INTENT(OUT)                      :: gplanes(*)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_g
      INTEGER                                            :: dst, first, ig, ig_loc, ip, ix, iy, k, &
                                                            my_planes, n_batch, n_fft, n_plane, &
                                                            nx, ny, offset
      LOGICAL                                            :: odd_xy
      REAL(KIND=dp)                                      :: inv_nxy
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_r

      my_planes = meta%my_planes
      IF (my_planes == 0) RETURN
      nx = meta%nx
      ny = meta%ny
      inv_nxy = 1.0_dp/(REAL(nx, dp)*REAL(ny, dp))

      CALL alloc_plane_buffers(nx, ny, my_planes, odd_xy, n_batch, plane_r, plane_g)
      plane_r(:, :, :) = 0.0_dp

      DO first = 0, my_planes - 1, n_batch
         n_plane = MIN(n_batch, my_planes - first)
         n_fft = MERGE(n_batch, n_plane, odd_xy)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, meta, n_plane, plane_r, planes) PRIVATE(ip, k)
         DO k = 1, n_plane
            DO ip = 0, meta%np - 1
               CALL copy_block(meta, ip, first + k, planes, plane_r(:, :, k), to_plane=.TRUE.)
            END DO
         END DO
!$OMP END PARALLEL DO

         CALL fft_2d_r2c_local([nx, ny], n_fft, .FALSE., .FALSE., plane_r, plane_g)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, gplanes, inv_nxy, meta, my_planes, n_plane, nx, plane_g) &
!$OMP             PRIVATE(dst, ig, ig_loc, ix, iy, k, offset)
         DO dst = 0, meta%np - 1
            offset = meta%gplane_displs(dst + 1)
            DO ig_loc = 1, meta%g_count(dst)
               ig = meta%g_first(dst) - 1 + ig_loc
               iy = (ig - 1)/(nx/2 + 1) + 1
               ix = ig - (iy - 1)*(nx/2 + 1)
               DO k = 1, n_plane
                  gplanes(offset + (ig_loc - 1)*my_planes + first + k) = inv_nxy*plane_g(ix, iy, k)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO
      END DO

      CALL fft_deallocate(plane_r)
      CALL fft_deallocate(plane_g)

   END SUBROUTINE xy_r2c_planes_pack

! **************************************************************************************************
!> \brief Multi-rank 2D C2R FFT over local z-planes, unpacking from Alltoall 3 output.
!> \param meta ...
!> \param gplanes ...
!> \param planes ...
! **************************************************************************************************
   SUBROUTINE xy_c2r_planes_unpack(meta, gplanes, planes)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      COMPLEX(KIND=dp), INTENT(IN)                       :: gplanes(*)
      REAL(KIND=dp), INTENT(INOUT)                       :: planes(*)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_g
      INTEGER                                            :: dst, first, ig, ig_loc, ip, ix, iy, k, &
                                                            my_planes, n_batch, n_fft, n_plane, &
                                                            nx, ny, offset
      LOGICAL                                            :: odd_xy
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_r

      my_planes = meta%my_planes
      IF (my_planes == 0) RETURN
      nx = meta%nx
      ny = meta%ny

      CALL alloc_plane_buffers(nx, ny, my_planes, odd_xy, n_batch, plane_r, plane_g)
      plane_g(:, :, :) = CMPLX(0.0_dp, 0.0_dp, KIND=dp)

      DO first = 0, my_planes - 1, n_batch
         n_plane = MIN(n_batch, my_planes - first)
         n_fft = MERGE(n_batch, n_plane, odd_xy)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, gplanes, meta, my_planes, n_plane, nx, plane_g) &
!$OMP             PRIVATE(dst, ig, ig_loc, ix, iy, k, offset)
         DO dst = 0, meta%np - 1
            offset = meta%gplane_displs(dst + 1)
            DO ig_loc = 1, meta%g_count(dst)
               ig = meta%g_first(dst) - 1 + ig_loc
               iy = (ig - 1)/(nx/2 + 1) + 1
               ix = ig - (iy - 1)*(nx/2 + 1)
               DO k = 1, n_plane
                  plane_g(ix, iy, k) = gplanes(offset + (ig_loc - 1)*my_planes + first + k)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO

         CALL fft_2d_c2r_local([nx, ny], n_fft, .FALSE., .FALSE., plane_g, plane_r)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, meta, n_plane, plane_r, planes) PRIVATE(ip, k)
         DO k = 1, n_plane
            DO ip = 0, meta%np - 1
               CALL copy_block(meta, ip, first + k, planes, plane_r(:, :, k), to_plane=.FALSE.)
            END DO
         END DO
!$OMP END PARALLEL DO
      END DO

      CALL fft_deallocate(plane_r)
      CALL fft_deallocate(plane_g)

   END SUBROUTINE xy_c2r_planes_unpack

! **************************************************************************************************
!> \brief Unpack Alltoall 2 blocks into contiguous (nz, my_gcols).
!> \param meta ...
!> \param gcols_buf ...
!> \param gcols ...
! **************************************************************************************************
   SUBROUTINE unpack_gcols(meta, gcols_buf, gcols)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      COMPLEX(KIND=dp), INTENT(IN)                       :: gcols_buf(*)
      COMPLEX(KIND=dp), INTENT(OUT)                      :: gcols(meta%nz, meta%my_gcols)

      INTEGER                                            :: ig_loc, ip, iz, nz_ip, offset, z0

      IF (meta%my_gcols == 0) RETURN
!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(gcols, gcols_buf, meta) PRIVATE(ig_loc, ip, iz, nz_ip, offset, z0)
      DO ig_loc = 1, meta%my_gcols
         DO ip = 0, meta%np - 1
            nz_ip = meta%z_count(ip)
            IF (nz_ip == 0) CYCLE
            z0 = meta%z_first(ip) - 1
            offset = meta%gcol_displs(ip + 1) + (ig_loc - 1)*nz_ip
            DO iz = 1, nz_ip
               gcols(z0 + iz, ig_loc) = gcols_buf(offset + iz)
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE unpack_gcols

! **************************************************************************************************
!> \brief Repack contiguous (nz, my_gcols) into Alltoall 3 send blocks.
!> \param meta ...
!> \param gcols ...
!> \param gcols_buf ...
! **************************************************************************************************
   SUBROUTINE pack_gcols(meta, gcols, gcols_buf)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      COMPLEX(KIND=dp), INTENT(IN)                       :: gcols(meta%nz, meta%my_gcols)
      COMPLEX(KIND=dp), INTENT(OUT)                      :: gcols_buf(*)

      INTEGER                                            :: ig_loc, ip, iz, nz_ip, offset, z0

      IF (meta%my_gcols == 0) RETURN
!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(gcols, gcols_buf, meta) PRIVATE(ig_loc, ip, iz, nz_ip, offset, z0)
      DO ig_loc = 1, meta%my_gcols
         DO ip = 0, meta%np - 1
            nz_ip = meta%z_count(ip)
            IF (nz_ip == 0) CYCLE
            z0 = meta%z_first(ip) - 1
            offset = meta%gcol_displs(ip + 1) + (ig_loc - 1)*nz_ip
            DO iz = 1, nz_ip
               gcols_buf(offset + iz) = gcols(z0 + iz, ig_loc)
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE pack_gcols

! **************************************************************************************************
!> \brief Apply unified DST-II/III Dirichlet inverse + rank-<=2 boundary updates for BC1/BC3/BC3L
!>        on contiguous (nz, my_gcols). Boundary shape vectors s_L(t_j)/s_R(t_j) are evaluated
!>        on-the-fly in L1/thread-local 1D storage via per-column initialized recurrence r_g=exp(-g*h).
!> \param meta ...
!> \param gcols ...
!> \param stress_acc optional local stress accumulator (dir_*, bnd_*)
! **************************************************************************************************
   SUBROUTINE solve_gcols_open_bc(meta, gcols, stress_acc)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      COMPLEX(KIND=dp), INTENT(INOUT)                    :: gcols(meta%nz, meta%my_gcols)
      REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: stress_acc(6)

      COMPLEX(KIND=dp)                                   :: c_anti, c_re_im, c_sym, mp1, mp2, &
                                                            p_anti, p_l, p_r, p_sym, q_anti, q_l, &
                                                            q_r, q_sym
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: spectrum
      INTEGER                                            :: bc, first, ig, ig_glob, ig_loc, ix, iy, &
                                                            j, k, m, mid_j, my_gcols, n_batch, &
                                                            n_cols, n_half, n_modes_batch, nx, nz
      LOGICAL                                            :: do_stress, use_sym_basis
      REAL(KIND=dp) :: bnd_xx, bnd_xy, bnd_yy, dir_xx, dir_xy, dir_yy, dm11, dm12, dm_anti, dm_ll, &
         dm_sym, ds_a_val, ds_l_val, ds_r_val, ds_s_val, dz, e2, el, er, g, g2, gamma, inv_denom, &
         lz, mc1, om1, om2, om_l, q_ser, r_g, s_a_val, s_l_val, s_r_val, s_s_val, s_vd, t_j, term, &
         u0, u02, u_l, u_l2, u_r, v_arg, w_m, w_x, x2, x_gl, xi, xi2
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: coef_col, ds_l_col, s_l_col, s_r_col
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: samples

      do_stress = PRESENT(stress_acc)
      IF (do_stress) stress_acc(:) = 0.0_dp
      my_gcols = meta%my_gcols
      IF (my_gcols == 0) RETURN
      nz = meta%nz
      nx = meta%nx
      dz = meta%dz
      lz = meta%lz
      bc = meta%bc
      dir_xx = 0.0_dp
      dir_xy = 0.0_dp
      dir_yy = 0.0_dp
      bnd_xx = 0.0_dp
      bnd_xy = 0.0_dp
      bnd_yy = 0.0_dp

      CALL create_column_buffers(nz, n_batch, samples, spectrum)
      n_modes_batch = n_batch/2

      DO first = 0, my_gcols - 1, n_modes_batch
         n_cols = MIN(n_modes_batch, my_gcols - first)

         ! 1. Pack Re and Im parts of each complex column into Makhoul-reordered samples
!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(first, gcols, meta, n_cols, nz, samples) PRIVATE(ig, j, k)
         DO ig = 1, n_cols
            DO j = 1, nz
               k = meta%position(j)
               samples(k, 2*ig - 1) = meta%sign_z(j)*REAL(gcols(j, first + ig), KIND=dp)
               samples(k, 2*ig) = meta%sign_z(j)*AIMAG(gcols(j, first + ig))
            END DO
         END DO
!$OMP END PARALLEL DO

         ! 2. Forward batched 1D real FFT (outside OpenMP region for thread safety & throughput)
         CALL fft_1d_r2c_local(nz, n_batch, .FALSE., .FALSE., SIZE(samples, 1), SIZE(spectrum, 1), &
                               samples, spectrum)

         ! 3. DST-II normalized spectral division + DST-III inverse pack via shared helpers
!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(do_stress, first, meta, n_cols, nx, nz, spectrum) &
!$OMP          PRIVATE(coef_col, g2, ig, ig_glob, ig_loc, ix, iy, m, s_vd, w_m, w_x) &
!$OMP          REDUCTION(+:dir_xx, dir_xy, dir_yy)
         ALLOCATE (coef_col(nz))
!$OMP DO SCHEDULE(STATIC)
         DO ig = 1, n_cols
            ig_loc = first + ig
            ig_glob = meta%g_first(meta%mepos) - 1 + ig_loc
            iy = (ig_glob - 1)/(nx/2 + 1) + 1
            ix = ig_glob - (iy - 1)*(nx/2 + 1)
            g2 = meta%gxy2(ix, iy)
            s_vd = 0.0_dp

            ! Re column
            CALL esm_dst2_forward_norm_col(nz, meta%twiddle, spectrum(:, 2*ig - 1), coef_col)
            DO m = 1, nz
               coef_col(m) = coef_col(m)*(fourpi/(g2 + meta%lambda_z(m)))
               IF (do_stress .AND. ig_glob > 1) THEN
                  w_m = MERGE(1.0_dp, 0.5_dp, m == nz)
                  s_vd = s_vd + w_m*coef_col(m)*coef_col(m)
               END IF
            END DO
            CALL esm_dst3_inverse_eval_col(nz, meta%twiddle, coef_col, spectrum(:, 2*ig - 1))

            ! Im column
            CALL esm_dst2_forward_norm_col(nz, meta%twiddle, spectrum(:, 2*ig), coef_col)
            DO m = 1, nz
               coef_col(m) = coef_col(m)*(fourpi/(g2 + meta%lambda_z(m)))
               IF (do_stress .AND. ig_glob > 1) THEN
                  w_m = MERGE(1.0_dp, 0.5_dp, m == nz)
                  s_vd = s_vd + w_m*coef_col(m)*coef_col(m)
               END IF
            END DO
            CALL esm_dst3_inverse_eval_col(nz, meta%twiddle, coef_col, spectrum(:, 2*ig))

            IF (do_stress .AND. ig_glob > 1) THEN
               w_x = 2.0_dp
               IF (ix == 1 .OR. (MOD(nx, 2) == 0 .AND. ix == nx/2 + 1)) w_x = 1.0_dp
               s_vd = w_x*s_vd
               dir_xx = dir_xx + meta%k_xx(ix, iy)*s_vd
               dir_xy = dir_xy + meta%k_xy(ix, iy)*s_vd
               dir_yy = dir_yy + meta%k_yy(ix, iy)*s_vd
            END IF
         END DO
!$OMP END DO
         DEALLOCATE (coef_col)
!$OMP END PARALLEL

         ! 4. Inverse batched 1D real FFT
         CALL fft_1d_c2r_local(nz, n_batch, .FALSE., .FALSE., SIZE(spectrum, 1), SIZE(samples, 1), &
                               spectrum, samples)

         ! 5. Combine G_D^{DST} rho (in samples) with exact low-rank boundary update computed
         !    on-the-fly from original rho (still in gcols) using L1/thread-local s_l_col(1:nz)
         n_half = nz/2
         mid_j = n_half + 1
!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(bc, do_stress, dz, first, gcols, lz, meta, mid_j, n_cols, n_half, nx, nz, &
!$OMP                 samples) &
!$OMP          PRIVATE(c_anti, c_re_im, c_sym, dm11, dm12, dm_anti, dm_ll, dm_sym, ds_a_val, &
!$OMP                  ds_l_col, ds_l_val, ds_r_val, ds_s_val, e2, el, er, g, g2, gamma, ig, &
!$OMP                  ig_glob, ig_loc, inv_denom, ix, iy, j, k, mc1, mp1, mp2, om1, om2, &
!$OMP                  om_l, p_anti, p_l, p_r, p_sym, q_anti, q_l, q_r, q_ser, q_sym, r_g, &
!$OMP                  s_a_val, s_l_col, s_l_val, s_r_col, s_r_val, s_s_val, term, t_j, u0, &
!$OMP                  u02, u_l, u_l2, u_r, use_sym_basis, v_arg, w_x, x2, x_gl, xi, xi2) &
!$OMP          REDUCTION(+:bnd_xx, bnd_xy, bnd_yy)
         ALLOCATE (s_l_col(nz), s_r_col(nz))
         IF (do_stress) ALLOCATE (ds_l_col(nz))
!$OMP DO SCHEDULE(STATIC)
         DO ig = 1, n_cols
            ig_loc = first + ig
            ig_glob = meta%g_first(meta%mepos) - 1 + ig_loc
            iy = (ig_glob - 1)/(nx/2 + 1) + 1
            ix = ig_glob - (iy - 1)*(nx/2 + 1)
            g2 = meta%gxy2(ix, iy)
            mc1 = meta%m_coeff(1, ig_loc)
            use_sym_basis = .FALSE.

            IF (ig_glob == 1) THEN
               ! g_par = 0 exact limit: s_L(t) = 1 - t/Lz, s_R(t) = t/Lz
               p_l = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
               p_r = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
               DO j = 1, nz
                  s_r_val = (REAL(j - 1, dp) + 0.5_dp)/REAL(nz, dp)
                  s_l_val = 1.0_dp - s_r_val
                  s_l_col(j) = s_l_val
                  c_re_im = CMPLX(REAL(gcols(j, ig_loc), KIND=dp), 0.0_dp, KIND=dp)
                  p_l = p_l + s_l_val*c_re_im
                  p_r = p_r + s_r_val*c_re_im
               END DO
               p_l = dz*p_l
               p_r = dz*p_r
               SELECT CASE (bc)
               CASE (ESM_BC_VAC_MET)
                  mp1 = mc1*p_l
                  mp2 = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
               CASE (ESM_BC_MET_VAC)
                  mp1 = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                  mp2 = mc1*p_r
               CASE (ESM_BC_VAC_VAC)
                  ! mc1 = -2*pi*Lz
                  mp1 = mc1*p_r
                  mp2 = mc1*p_l
               END SELECT
            ELSE
               g = SQRT(g2)
               x_gl = g*lz
               IF (bc == ESM_BC_VAC_VAC .AND. x_gl <= 2.0_dp) THEN
                  ! Direct paired symmetric/antisymmetric eigenbasis prevents O(eps/g) monopole
                  ! leakage for small-gL antisymmetric dipoles (exact zero p_sym by parity)
                  use_sym_basis = .TRUE.
                  u0 = 0.5_dp*x_gl
                  u02 = u0*u0
                  gamma = meta%m_coeff(2, ig_loc)
                  om1 = esm_one_minus_exp_neg(x_gl)
                  x2 = 2.0_dp*x_gl
                  om2 = esm_one_minus_exp_neg(x2)
                  e2 = EXP(-x2)
                  inv_denom = 1.0_dp/om1
                  p_sym = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                  p_anti = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                  q_sym = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                  q_anti = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                  DO j = 1, n_half
                     t_j = (REAL(j - 1, dp) + 0.5_dp)*dz
                     IF (x_gl < 1.0E-3_dp) THEN
                        xi = 1.0_dp - 2.0_dp*t_j/lz
                        xi2 = xi*xi
                        s_s_val = 0.5_dp*(1.0_dp + 0.5_dp*(xi2 - 1.0_dp)*u02 + &
                                          (xi2*xi2 - 6.0_dp*xi2 + 5.0_dp)*u02*u02/24.0_dp)
                        s_a_val = 0.5_dp*xi*(1.0_dp + (xi2 - 1.0_dp)*u02/6.0_dp + &
                                             (7.0_dp - 10.0_dp*xi2 + 3.0_dp*xi2*xi2)*u02*u02/360.0_dp)
                        IF (do_stress) THEN
                           ds_s_val = 0.25_dp*lz*((xi2 - 1.0_dp)*u0 + &
                                                  (xi2*xi2 - 6.0_dp*xi2 + 5.0_dp)*u0*u02/6.0_dp)
                           ds_a_val = 0.25_dp*lz*xi*((xi2 - 1.0_dp)*u0/3.0_dp + &
                                                     (7.0_dp - 10.0_dp*xi2 + 3.0_dp*xi2*xi2)* &
                                                     u0*u02/90.0_dp)
                        END IF
                     ELSE
                        v_arg = g*(0.5_dp*lz - t_j)
                        s_s_val = 0.5_dp*(EXP(-(u0 - v_arg)) + EXP(-(u0 + v_arg)))/ &
                                  (1.0_dp + EXP(-2.0_dp*u0))
                        s_a_val = 0.5_dp*EXP(-(u0 - v_arg))*(esm_one_minus_exp_neg(2.0_dp*v_arg)* &
                                                             inv_denom)
                        IF (do_stress) THEN
                           el = EXP(-g*t_j)
                           er = EXP(-g*(lz - t_j))
                           s_l_val = el*(esm_one_minus_exp_neg(2.0_dp*g*(lz - t_j))/om2)
                           s_r_val = er*(esm_one_minus_exp_neg(2.0_dp*g*t_j)/om2)
                           ds_l_val = -t_j*s_l_val + &
                                      2.0_dp*(lz - t_j)*EXP(-g*(2.0_dp*lz - t_j))/om2 - &
                                      (2.0_dp*lz*e2/om2)*s_l_val
                           ds_r_val = -(lz - t_j)*s_r_val + &
                                      2.0_dp*t_j*EXP(-g*(lz + t_j))/om2 - &
                                      (2.0_dp*lz*e2/om2)*s_r_val
                           ds_s_val = 0.5_dp*(ds_l_val + ds_r_val)
                           ds_a_val = 0.5_dp*(ds_l_val - ds_r_val)
                        END IF
                     END IF
                     s_l_col(j) = s_s_val
                     s_r_col(j) = s_a_val
                     p_sym = p_sym + s_s_val*(gcols(j, ig_loc) + gcols(nz + 1 - j, ig_loc))
                     p_anti = p_anti + s_a_val*(gcols(j, ig_loc) - gcols(nz + 1 - j, ig_loc))
                     IF (do_stress) THEN
                        q_sym = q_sym + ds_s_val*(gcols(j, ig_loc) + gcols(nz + 1 - j, ig_loc))
                        q_anti = q_anti + ds_a_val*(gcols(j, ig_loc) - gcols(nz + 1 - j, ig_loc))
                     END IF
                  END DO
                  IF (MOD(nz, 2) == 1) THEN
                     IF (x_gl < 1.0E-3_dp) THEN
                        s_s_val = 0.5_dp*(1.0_dp - 0.5_dp*u02 + 5.0_dp*u02*u02/24.0_dp)
                        ds_s_val = 0.25_dp*lz*(-u0 + 5.0_dp*u0*u02/6.0_dp)
                     ELSE
                        s_s_val = EXP(-u0)/(1.0_dp + EXP(-2.0_dp*u0))
                        IF (do_stress) THEN
                           s_l_val = EXP(-u0)*(esm_one_minus_exp_neg(x_gl)/om2)
                           ds_s_val = -0.5_dp*lz*s_l_val + &
                                      lz*EXP(-1.5_dp*x_gl)/om2 - (2.0_dp*lz*e2/om2)*s_l_val
                        END IF
                     END IF
                     s_l_col(mid_j) = s_s_val
                     s_r_col(mid_j) = 0.0_dp
                     p_sym = p_sym + s_s_val*gcols(mid_j, ig_loc)
                     IF (do_stress) q_sym = q_sym + ds_s_val*gcols(mid_j, ig_loc)
                  END IF
                  p_sym = dz*p_sym
                  p_anti = dz*p_anti
                  c_sym = mc1*(1.0_dp + gamma)*p_sym
                  c_anti = mc1*om1*p_anti
                  IF (do_stress) THEN
                     q_sym = dz*q_sym
                     q_anti = dz*q_anti
                     dm_sym = -(twopi/(g*g))*((1.0_dp + gamma) + x_gl*gamma)
                     IF (x_gl < 1.0E-3_dp) THEN
                        q_ser = -0.5_dp + x_gl*(1.0_dp/3.0_dp - x_gl*(0.125_dp - x_gl/30.0_dp))
                        dm_anti = twopi*lz*lz*q_ser
                     ELSE
                        dm_anti = (twopi/(g*g))*(x_gl*gamma - om1)
                     END IF
                     term = 2.0_dp*(2.0_dp*REAL(CONJG(q_sym)*c_sym, KIND=dp) + &
                                    dm_sym*REAL(CONJG(p_sym)*p_sym, KIND=dp) + &
                                    2.0_dp*REAL(CONJG(q_anti)*c_anti, KIND=dp) + &
                                    dm_anti*REAL(CONJG(p_anti)*p_anti, KIND=dp))/g
                     w_x = 2.0_dp
                     IF (ix == 1 .OR. (MOD(nx, 2) == 0 .AND. ix == nx/2 + 1)) w_x = 1.0_dp
                     term = w_x*term
                     bnd_xx = bnd_xx + meta%k_xx(ix, iy)*term
                     bnd_xy = bnd_xy + meta%k_xy(ix, iy)*term
                     bnd_yy = bnd_yy + meta%k_yy(ix, iy)*term
                  END IF
               ELSE
                  ! g_par > 0: per-column initialized recurrence r_g = exp(-g*dz), refreshed every 64 steps
                  x2 = 2.0_dp*x_gl
                  om2 = esm_one_minus_exp_neg(x2)
                  e2 = EXP(-x2)
                  inv_denom = 1.0_dp/om2
                  IF (x_gl < 1.0E-3_dp) THEN
                     DO j = 1, nz
                        t_j = (REAL(j - 1, dp) + 0.5_dp)*dz
                        u_r = t_j/lz
                        u_l = 1.0_dp - u_r
                        u_l2 = u_l*u_l
                        s_l_col(j) = u_l*(1.0_dp + (u_l2 - 1.0_dp)*x_gl*x_gl/6.0_dp + &
                                          (7.0_dp - 10.0_dp*u_l2 + 3.0_dp*u_l2*u_l2)* &
                                          (x_gl**4)/360.0_dp)
                        IF (do_stress) THEN
                           ds_l_col(j) = lz*u_l*((u_l2 - 1.0_dp)*x_gl/3.0_dp + &
                                                 (7.0_dp - 10.0_dp*u_l2 + 3.0_dp*u_l2*u_l2)* &
                                                 (x_gl**3)/90.0_dp)
                        END IF
                     END DO
                  ELSE
                     r_g = EXP(-g*dz)
                     el = EXP(-0.5_dp*g*dz)
                     DO j = 1, nz
                        IF (MOD(j - 1, exp_refresh_stride) == 0) THEN
                           t_j = (REAL(j - 1, dp) + 0.5_dp)*dz
                           el = EXP(-g*t_j)
                        ELSE
                           el = el*r_g
                        END IF
                        t_j = (REAL(j - 1, dp) + 0.5_dp)*dz
                        om_l = 2.0_dp*g*(lz - t_j)
                        IF (om_l <= exp_neg_cutoff) THEN
                           s_l_col(j) = el*(esm_one_minus_exp_neg(om_l)*inv_denom)
                        ELSE
                           s_l_col(j) = el*inv_denom
                        END IF
                        IF (do_stress) THEN
                           ds_l_col(j) = -t_j*s_l_col(j) + &
                                         2.0_dp*(lz - t_j)*EXP(-g*(2.0_dp*lz - t_j))*inv_denom - &
                                         (2.0_dp*lz*e2*inv_denom)*s_l_col(j)
                        END IF
                     END DO
                  END IF

                  SELECT CASE (bc)
                  CASE (ESM_BC_VAC_MET)
                     p_l = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     q_l = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     DO j = 1, nz
                        p_l = p_l + s_l_col(j)*gcols(j, ig_loc)
                        IF (do_stress) q_l = q_l + ds_l_col(j)*gcols(j, ig_loc)
                     END DO
                     p_l = dz*p_l
                     mp1 = mc1*p_l
                     mp2 = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     IF (do_stress) THEN
                        q_l = dz*q_l
                        IF (x2 < 1.0E-3_dp) THEN
                           q_ser = -0.5_dp + x2*(1.0_dp/3.0_dp - x2*(0.125_dp - x2/30.0_dp))
                           dm_ll = 8.0_dp*pi*lz*lz*q_ser
                        ELSE
                           dm_ll = (twopi/(g*g))*(x2*e2 - om2)
                        END IF
                        term = (2.0_dp*REAL(CONJG(q_l)*mp1, KIND=dp) + &
                                dm_ll*REAL(CONJG(p_l)*p_l, KIND=dp))/g
                     END IF
                  CASE (ESM_BC_MET_VAC)
                     p_r = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     q_r = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     DO j = 1, nz
                        p_r = p_r + s_l_col(nz + 1 - j)*gcols(j, ig_loc)
                        IF (do_stress) q_r = q_r + ds_l_col(nz + 1 - j)*gcols(j, ig_loc)
                     END DO
                     p_r = dz*p_r
                     mp1 = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     mp2 = mc1*p_r
                     IF (do_stress) THEN
                        q_r = dz*q_r
                        IF (x2 < 1.0E-3_dp) THEN
                           q_ser = -0.5_dp + x2*(1.0_dp/3.0_dp - x2*(0.125_dp - x2/30.0_dp))
                           dm_ll = 8.0_dp*pi*lz*lz*q_ser
                        ELSE
                           dm_ll = (twopi/(g*g))*(x2*e2 - om2)
                        END IF
                        term = (2.0_dp*REAL(CONJG(q_r)*mp2, KIND=dp) + &
                                dm_ll*REAL(CONJG(p_r)*p_r, KIND=dp))/g
                     END IF
                  CASE (ESM_BC_VAC_VAC)
                     gamma = meta%m_coeff(2, ig_loc)
                     om1 = esm_one_minus_exp_neg(x_gl)
                     p_l = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     p_r = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     q_l = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     q_r = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     DO j = 1, nz
                        c_re_im = gcols(j, ig_loc)
                        p_l = p_l + s_l_col(j)*c_re_im
                        p_r = p_r + s_l_col(nz + 1 - j)*c_re_im
                        IF (do_stress) THEN
                           q_l = q_l + ds_l_col(j)*c_re_im
                           q_r = q_r + ds_l_col(nz + 1 - j)*c_re_im
                        END IF
                     END DO
                     p_l = dz*p_l
                     p_r = dz*p_r
                     p_sym = 0.5_dp*(p_l + p_r)
                     p_anti = 0.5_dp*(p_l - p_r)
                     mp1 = mc1*((1.0_dp + gamma)*p_sym + om1*p_anti)
                     mp2 = mc1*((1.0_dp + gamma)*p_sym - om1*p_anti)
                     IF (do_stress) THEN
                        q_l = dz*q_l
                        q_r = dz*q_r
                        dm11 = -twopi/(g*g)
                        dm12 = -(twopi/(g*g))*gamma*(1.0_dp + x_gl)
                        term = (2.0_dp*REAL(CONJG(q_l)*mp1 + CONJG(q_r)*mp2, KIND=dp) + &
                                dm11*(REAL(CONJG(p_l)*p_l, KIND=dp) + &
                                      REAL(CONJG(p_r)*p_r, KIND=dp)) + &
                                2.0_dp*dm12*REAL(CONJG(p_l)*p_r, KIND=dp))/g
                     END IF
                  END SELECT
                  IF (do_stress) THEN
                     w_x = 2.0_dp
                     IF (ix == 1 .OR. (MOD(nx, 2) == 0 .AND. ix == nx/2 + 1)) w_x = 1.0_dp
                     term = w_x*term
                     bnd_xx = bnd_xx + meta%k_xx(ix, iy)*term
                     bnd_xy = bnd_xy + meta%k_xy(ix, iy)*term
                     bnd_yy = bnd_yy + meta%k_yy(ix, iy)*term
                  END IF
               END IF
            END IF

            ! Write G_D^{DST} rho + boundary update directly into gcols
            IF (use_sym_basis) THEN
               DO j = 1, n_half
                  k = meta%position(j)
                  c_re_im = meta%sign_z(j)*CMPLX(samples(k, 2*ig - 1), samples(k, 2*ig), KIND=dp)
                  gcols(j, ig_loc) = c_re_im + 2.0_dp*(c_sym*s_l_col(j) + c_anti*s_r_col(j))
                  k = meta%position(nz + 1 - j)
                  c_re_im = meta%sign_z(nz + 1 - j)* &
                            CMPLX(samples(k, 2*ig - 1), samples(k, 2*ig), KIND=dp)
                  gcols(nz + 1 - j, ig_loc) = c_re_im + &
                                              2.0_dp*(c_sym*s_l_col(j) - c_anti*s_r_col(j))
               END DO
               IF (MOD(nz, 2) == 1) THEN
                  k = meta%position(mid_j)
                  c_re_im = meta%sign_z(mid_j)* &
                            CMPLX(samples(k, 2*ig - 1), samples(k, 2*ig), KIND=dp)
                  gcols(mid_j, ig_loc) = c_re_im + 2.0_dp*c_sym*s_l_col(mid_j)
               END IF
            ELSE
               DO j = 1, nz
                  k = meta%position(j)
                  c_re_im = meta%sign_z(j)*CMPLX(samples(k, 2*ig - 1), samples(k, 2*ig), KIND=dp)
                  s_l_val = s_l_col(j)
                  s_r_val = s_l_col(nz + 1 - j)
                  gcols(j, ig_loc) = c_re_im + mp1*s_l_val + mp2*s_r_val
               END DO
            END IF
         END DO
!$OMP END DO
         DEALLOCATE (s_l_col, s_r_col)
         IF (do_stress) DEALLOCATE (ds_l_col)
!$OMP END PARALLEL
      END DO

      IF (do_stress) THEN
         stress_acc(1) = dir_xx
         stress_acc(2) = dir_xy
         stress_acc(3) = dir_yy
         stress_acc(4) = bnd_xx
         stress_acc(5) = bnd_xy
         stress_acc(6) = bnd_yy
      END IF

      CALL fft_deallocate(samples)
      CALL fft_deallocate(spectrum)

   END SUBROUTINE solve_gcols_open_bc

! **************************************************************************************************
!> \brief Copy the xy block belonging to rank ip for local plane k (matching pw_dct_z.F).
!> \param meta ...
!> \param ip ...
!> \param k ...
!> \param planes ...
!> \param plane ...
!> \param to_plane ...
! **************************************************************************************************
   PURE SUBROUTINE copy_block(meta, ip, k, planes, plane, to_plane)
      TYPE(ps_esm_metadata_type), INTENT(IN)             :: meta
      INTEGER, INTENT(IN)                                :: ip, k
      REAL(KIND=dp), INTENT(INOUT)                       :: planes(*), plane(meta%nx, meta%ny)
      LOGICAL, INTENT(IN)                                :: to_plane

      INTEGER                                            :: iy, nx_block, ny_block, offset, x0, y0

      nx_block = meta%x_count(ip)
      ny_block = meta%y_count(ip)
      IF (nx_block == 0 .OR. ny_block == 0) RETURN
      x0 = meta%x_first(ip) - 1
      y0 = meta%y_first(ip) - 1
      offset = meta%plane_displs(ip + 1) + (k - 1)*nx_block*ny_block
      DO iy = 1, ny_block
         IF (to_plane) THEN
            plane(x0 + 1:x0 + nx_block, y0 + iy) = planes(offset + 1:offset + nx_block)
         ELSE
            planes(offset + 1:offset + nx_block) = plane(x0 + 1:x0 + nx_block, y0 + iy)
         END IF
         offset = offset + nx_block
      END DO

   END SUBROUTINE copy_block

END MODULE ps_esm_methods
