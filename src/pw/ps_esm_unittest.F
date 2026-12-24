!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Unit tests for the native 2+1D ESM Poisson solver (Layers A, B, C1, empty-rank MPI).
! **************************************************************************************************
PROGRAM ps_esm_unittest
   USE ISO_C_BINDING,                   ONLY: c_double
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_type
   USE fft_api,                         ONLY: FFT_LIBRARY_BACKEND_DEFAULT,&
                                              FFT_LIBRARY_FFTW_MODE_ESTIMATE,&
                                              fft_1d_c2r_local,&
                                              fft_1d_r2c_local,&
                                              fft_allocate,&
                                              fft_deallocate
   USE fft_tools,                       ONLY: finalize_fft,&
                                              init_fft
   USE kinds,                           ONLY: dp
   USE libcp2k,                         ONLY: cp2k_finalize,&
                                              cp2k_init
   USE mathconstants,                   ONLY: fourpi,&
                                              pi,&
                                              twopi
   USE message_passing,                 ONLY: mp_para_env_type
   USE physcon,                         ONLY: evolt
   USE ps_esm_methods,                  ONLY: esm_dst2_forward_norm,&
                                              esm_dst3_inverse_eval,&
                                              esm_one_minus_exp_neg,&
                                              esm_voltage,&
                                              esm_voltage_deriv,&
                                              ps_esm_create,&
                                              ps_esm_inv_laplace,&
                                              ps_esm_solve
   USE ps_esm_types,                    ONLY: ESM_BC_MET_MET,&
                                              ESM_BC_MET_VAC,&
                                              ESM_BC_VAC_MET,&
                                              ESM_BC_VAC_VAC,&
                                              ps_esm_parameters,&
                                              ps_esm_release,&
                                              ps_esm_type
   USE pw_grid_types,                   ONLY: FULLSPACE,&
                                              pw_grid_type
   USE pw_grids,                        ONLY: pw_grid_create,&
                                              pw_grid_release
   USE pw_methods,                      ONLY: pw_integral_ab
   USE pw_poisson_methods,              ONLY: pw_poisson_rebuild,&
                                              pw_poisson_set,&
                                              pw_poisson_solve
   USE pw_poisson_types,                ONLY: pw_poisson_esm,&
                                              pw_poisson_parameter_type,&
                                              pw_poisson_periodic,&
                                              pw_poisson_type
   USE pw_pool_types,                   ONLY: pw_pool_create,&
                                              pw_pool_p_type,&
                                              pw_pools_dealloc
   USE pw_types,                        ONLY: pw_r3d_rs_type

   IMPLICIT NONE

   INTEGER                                            :: status
   REAL(KIND=dp)                                      :: max_err
   TYPE(cp_logger_type), POINTER                      :: logger
   TYPE(mp_para_env_type), POINTER                     :: para_env

   CALL cp2k_init()
   logger => cp_get_default_logger()
   para_env => logger%para_env
   CALL init_fft(FFT_LIBRARY_BACKEND_DEFAULT, alltoall=.FALSE., pool_limit=4, wisdom_file="", &
                 plan_style=FFT_LIBRARY_FFTW_MODE_ESTIMATE, status=status)
   IF (status /= 0) ERROR STOP "FFT initialization failed"

   max_err = 0.0_dp
   CALL test_k1_gaussian_zero_mode(max_err)
   CALL test_k2_k3_dst_modes_and_parseval(max_err)
   CALL test_k4_one_minus_exp_neg()
   CALL test_k5_self_adjoint_and_conjugate(max_err)
   CALL test_k7_image_and_2lz_periodic(max_err)
   CALL test_k6_empty_ranks(max_err)
   CALL test_p1_homogeneous_zero_perturbation(max_err)
   CALL test_p2_bc1_small_gl_dipole(max_err)
   CALL test_p2_use_level_invalidation()
   CALL test_p2_even_skewed_nyquist(max_err)
   CALL test_m3a_in_plane_stress(max_err)
   CALL test_m3c_ac_bias(max_err)

   IF (para_env%is_source()) THEN
      PRINT '(A,I0,A,ES14.6,A)', 'ps_esm_unittest PASSED (np=', para_env%num_pe, &
         ', max_err=', max_err, ')'
   END IF

   CALL finalize_fft("")
   CALL cp2k_finalize()

CONTAINS

! **************************************************************************************************
!> \brief K1: Gaussian zero-mode (Lz=20, sigma=1, Nz=64,128) across BC1/BC2/BC3/BC3L vs analytic.
!> \param max_err ...
! **************************************************************************************************
   SUBROUTINE test_k1_gaussian_zero_mode(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER :: &
         bcs(4) = [ESM_BC_VAC_VAC, ESM_BC_MET_MET, ESM_BC_VAC_MET, ESM_BC_MET_VAC], &
         nz_list(2) = [64, 128]
      REAL(KIND=dp), PARAMETER                           :: lz = 20.0_dp, sigma = 1.0_dp, &
                                                            t0 = 10.0_dp

      INTEGER                                            :: ibc, inz, ix, iy, iz, nz
      REAL(KIND=dp)                                      :: cell(3, 3), dz, err, i_abs, rho_z, t, u, &
                                                            v_exact
      TYPE(ps_esm_parameters)                            :: params
      TYPE(ps_esm_type), POINTER                         :: esm_env
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_r3d_rs_type)                               :: rho, v

      cell = 0.0_dp
      cell(1, 1) = 10.0_dp
      cell(2, 2) = 10.0_dp
      cell(3, 3) = lz

      DO inz = 1, SIZE(nz_list)
         nz = nz_list(inz)
         dz = lz/REAL(nz, dp)
         NULLIFY (grid)
         CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[4, 4, nz], &
                             fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
         IF (grid%npts(3) /= nz) ERROR STOP "K2 grid%npts(3) rounded unexpectedly"
         CALL rho%create(grid)
         CALL v%create(grid)
         DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
            t = (REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)*dz
            rho_z = EXP(-0.5_dp*((t - t0)/sigma)**2)/(SQRT(twopi)*sigma)
            DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
               DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
                  rho%array(ix, iy, iz) = rho_z
               END DO
            END DO
         END DO

         DO ibc = 1, SIZE(bcs)
            params%bc = bcs(ibc)
            NULLIFY (esm_env)
            CALL ps_esm_create(grid, params, esm_env)
            CALL ps_esm_inv_laplace(esm_env, rho, v)
            err = 0.0_dp
            DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
               t = (REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)*dz
               u = (t - t0)/(SQRT(2.0_dp)*sigma)
               i_abs = (t - t0)*ERF(u) + SQRT(2.0_dp/pi)*sigma*EXP(-u*u)
               SELECT CASE (bcs(ibc))
               CASE (ESM_BC_VAC_VAC)
                  v_exact = -twopi*i_abs
               CASE (ESM_BC_MET_MET)
                  v_exact = twopi*(t + t0 - 2.0_dp*t*t0/lz - i_abs)
               CASE (ESM_BC_VAC_MET)
                  v_exact = twopi*(2.0_dp*lz - t - t0 - i_abs)
               CASE (ESM_BC_MET_VAC)
                  v_exact = twopi*(t + t0 - i_abs)
               END SELECT
               IF (SIZE(v%array) > 0) THEN
                  err = MAX(err, MAXVAL(ABS(v%array(:, :, iz) - v_exact)))
               END IF
            END DO
            CALL para_env%max(err)
            IF (para_env%is_source()) THEN
               PRINT '(A,I0,A,I0,A,ES12.4)', '  K1 BC=', bcs(ibc), ' Nz=', nz, ' max_err=', err
            END IF
            IF (.NOT. (err < 1.0E-12_dp)) ERROR STOP "K1 Gaussian zero-mode failed"
            max_err = MAX(max_err, err)
            CALL ps_esm_release(esm_env)
         END DO

         CALL v%release()
         CALL rho%release()
         CALL pw_grid_release(grid)
      END DO

   END SUBROUTINE test_k1_gaussian_zero_mode

! **************************************************************************************************
!> \brief K2 & K3: Single DST mode roundtrip + exact amplitude at m=1, Nz/2, Nz + Parseval identity.
!> \param max_err ...
! **************************************************************************************************
   SUBROUTINE test_k2_k3_dst_modes_and_parseval(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER                                 :: nz_list(2) = [32, 27]
      REAL(KIND=dp), PARAMETER                           :: lz = 20.0_dp

      COMPLEX(KIND=dp), ALLOCATABLE, DIMENSION(:)        :: twiddle
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: spectrum
      INTEGER                                            :: i, im, inz, ix, iy, iz, k, m, mode(3), nz
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: pos
      REAL(KIND=dp)                                      :: cell(3, 3), err, km, lhs, rel_err, rhs, &
                                                            rt_err, s_m, v_ref
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: coef, sgn, x_rand
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: samples
      TYPE(ps_esm_parameters)                            :: params
      TYPE(ps_esm_type), POINTER                         :: esm_env
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_r3d_rs_type)                               :: rho, v

      cell = 0.0_dp
      cell(1, 1) = 10.0_dp
      cell(2, 2) = 10.0_dp
      cell(3, 3) = lz

      DO inz = 1, SIZE(nz_list)
         nz = nz_list(inz)
         mode = [1, nz/2, nz]

         ! Direct helper roundtrip + Parseval identity
         ALLOCATE (pos(nz), sgn(nz), twiddle(0:nz/2), coef(nz), x_rand(nz))
         DO i = 1, nz
            IF (MOD(i, 2) == 1) THEN
               pos(i) = (i + 1)/2
               sgn(i) = 1.0_dp
            ELSE
               pos(i) = nz + 1 - i/2
               sgn(i) = -1.0_dp
            END IF
            x_rand(i) = SIN(1.37_dp*REAL(i, dp)) + 0.42_dp*COS(0.73_dp*REAL(i*i, dp))
         END DO
         DO k = 0, nz/2
            twiddle(k) = CMPLX(COS(0.5_dp*pi*REAL(k, dp)/REAL(nz, dp)), &
                               -SIN(0.5_dp*pi*REAL(k, dp)/REAL(nz, dp)), KIND=dp)
         END DO
         NULLIFY (samples, spectrum)
         CALL fft_allocate(samples, [nz + MOD(nz, 2), 2])
         CALL fft_allocate(spectrum, [nz/2 + 1, 2])
         spectrum(0:nz/2, 1:2) => spectrum
         samples(:, :) = 0.0_dp
         DO i = 1, nz
            samples(pos(i), 1) = sgn(i)*x_rand(i)
         END DO
         CALL fft_1d_r2c_local(nz, 2, .FALSE., .FALSE., SIZE(samples, 1), SIZE(spectrum, 1), &
                               samples, spectrum)
         CALL esm_dst2_forward_norm(nz, twiddle, spectrum(:, 1:1), 1, coef)

         lhs = SUM(x_rand*x_rand)
         rhs = 0.5_dp*REAL(nz, dp)*SUM(coef(1:nz - 1)**2) + REAL(nz, dp)*coef(nz)**2
         rel_err = ABS(lhs - rhs)/lhs
         IF (para_env%is_source()) THEN
            PRINT '(A,I0,A,ES12.4)', '  K3 Parseval Nz=', nz, ' rel_err=', rel_err
         END IF
         IF (.NOT. (rel_err < 1.0E-13_dp)) ERROR STOP "K3 Parseval identity failed"
         max_err = MAX(max_err, rel_err)

         CALL esm_dst3_inverse_eval(nz, twiddle, 1, coef, spectrum(:, 1:1))
         CALL fft_1d_c2r_local(nz, 2, .FALSE., .FALSE., SIZE(spectrum, 1), SIZE(samples, 1), &
                               spectrum, samples)
         rt_err = 0.0_dp
         DO i = 1, nz
            rt_err = MAX(rt_err, ABS(sgn(i)*samples(pos(i), 1) - x_rand(i)))
         END DO
         IF (.NOT. (rt_err < 1.0E-13_dp)) ERROR STOP "K2 DST helper roundtrip failed"
         max_err = MAX(max_err, rt_err)
         CALL fft_deallocate(samples)
         CALL fft_deallocate(spectrum)
         DEALLOCATE (pos, sgn, twiddle, coef, x_rand)

         ! Full 3D solver amplitude test for m = 1, Nz/2, Nz (all 4 BCs on BC2 exact eigenmode)
         NULLIFY (grid)
         CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[4, 4, nz], &
                             fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
         IF (grid%npts(3) /= nz) ERROR STOP "K2 grid%npts(3) rounded unexpectedly"
         CALL rho%create(grid)
         CALL v%create(grid)
         params%bc = ESM_BC_MET_MET
         NULLIFY (esm_env)
         CALL ps_esm_create(grid, params, esm_env)

         DO im = 1, 3
            m = mode(im)
            km = pi*REAL(m, dp)/lz
            DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
               s_m = SIN(pi*REAL(m, dp)*(REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)/REAL(nz, dp))
               DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
                  DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
                     rho%array(ix, iy, iz) = s_m
                  END DO
               END DO
            END DO
            CALL ps_esm_inv_laplace(esm_env, rho, v)
            err = 0.0_dp
            DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
               s_m = SIN(pi*REAL(m, dp)*(REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)/REAL(nz, dp))
               v_ref = (fourpi/(km*km))*s_m
               IF (SIZE(v%array) > 0) THEN
                  err = MAX(err, MAXVAL(ABS(v%array(:, :, iz) - v_ref)))
               END IF
            END DO
            CALL para_env%max(err)
            rel_err = err/(fourpi/(km*km))
            IF (para_env%is_source()) THEN
               PRINT '(A,I0,A,I0,A,ES12.4)', '  K2 mode m=', m, ' Nz=', nz, ' rel_err=', rel_err
            END IF
            ! High-m modes amplify m=1 FFT roundoff by m^2 (e.g. 13^2 * 6e-16 ~ 1.1e-13 for Nz=27)
            IF (.NOT. (rel_err < MAX(1.0E-13_dp, 1.0E-14_dp*REAL(m*m, dp)))) THEN
               ERROR STOP "K2 single DST mode amplitude failed"
            END IF
            max_err = MAX(max_err, rel_err)
         END DO

         CALL ps_esm_release(esm_env)
         CALL v%release()
         CALL rho%release()
         CALL pw_grid_release(grid)
      END DO

   END SUBROUTINE test_k2_k3_dst_modes_and_parseval

! **************************************************************************************************
!> \brief K4: one_minus_exp_neg <= 2 ULP across [1e-16, 1e3] incl. ULP neighbors of 1.0.
! **************************************************************************************************
   SUBROUTINE test_k4_one_minus_exp_neg()
      USE, INTRINSIC :: ieee_arithmetic, ONLY: ieee_is_finite
      REAL(KIND=dp), PARAMETER :: pts(12) = [1.0E-16_dp, 1.0E-12_dp, 1.0E-8_dp, 1.0E-4_dp, &
         1.0E-3_dp, 1.0E-2_dp, 0.1_dp, 1.0_dp - EPSILON(1.0_dp)*0.5_dp, 1.0_dp, 1.0_dp + EPSILON( &
         1.0_dp), 10.0_dp, 1.0E3_dp]

      INTEGER                                            :: i
      REAL(KIND=dp)                                      :: gl, max_ulp, ref, ulp, val
      INTERFACE
         PURE FUNCTION c_expm1(x) BIND(C, NAME="expm1")
            IMPORT :: c_double
            REAL(KIND=c_double), VALUE, INTENT(IN) :: x
            REAL(KIND=c_double) :: c_expm1
         END FUNCTION c_expm1
      END INTERFACE

      max_ulp = 0.0_dp
      DO i = 1, SIZE(pts)
         ref = -c_expm1(-pts(i))
         val = esm_one_minus_exp_neg(pts(i))
         IF (.NOT. ieee_is_finite(val)) ERROR STOP "K4 non-finite one_minus_exp_neg"
         ulp = ABS(val - ref)/SPACING(ref)
         max_ulp = MAX(max_ulp, ulp)
      END DO
      DO i = -12, 3
         gl = 10.0_dp**i
         val = esm_one_minus_exp_neg(2.0_dp*gl)
         IF (.NOT. ieee_is_finite(val) .OR. val <= 0.0_dp .OR. val > 1.0_dp) THEN
            ERROR STOP "K4 extreme gL stability failed"
         END IF
      END DO
      IF (para_env%is_source()) THEN
         PRINT '(A,F6.2)', '  K4 one_minus_exp_neg max_ULP=', max_ulp
      END IF
      IF (.NOT. (max_ulp <= 2.0_dp)) ERROR STOP "K4 one_minus_exp_neg exceeded 2 ULP"

   END SUBROUTINE test_k4_one_minus_exp_neg

! **************************************************************************************************
!> \brief K5: Symmetric self-adjointness on skewed 120-deg cell + conjugate dOmega/dV = -Q_phys.
!> \param max_err ...
! **************************************************************************************************
   SUBROUTINE test_k5_self_adjoint_and_conjugate(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER :: &
         bcs(4) = [ESM_BC_VAC_VAC, ESM_BC_MET_MET, ESM_BC_VAC_MET, ESM_BC_MET_VAC]
      REAL(KIND=dp), PARAMETER                           :: dv = 1.0E-3_dp, eps_scale = 1.0E-30_dp

      INTEGER                                            :: ibc, ix, iy, iz
      REAL(KIND=dp)                                      :: cell(3, 3), d_e, d_q, e_m, e_p, gxy, &
                                                            lhs, q_phys, q_sum, rhs, sym_err
      TYPE(ps_esm_parameters)                            :: params
      TYPE(ps_esm_type), POINTER                         :: esm_env
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_r3d_rs_type)                               :: gx, gy, x, y

      ! Omega(V) is strictly quadratic in V, so central FD has zero truncation error
      ! Skewed 120-degree hexagonal cell with odd nx*ny (9 x 7 x 12)
      cell = 0.0_dp
      cell(1, 1) = 8.0_dp
      cell(1, 2) = -4.0_dp
      cell(2, 2) = 4.0_dp*SQRT(3.0_dp)
      cell(3, 3) = 14.0_dp

      NULLIFY (grid)
      CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[9, 7, 12], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      CALL x%create(grid)
      CALL y%create(grid)
      CALL gx%create(grid)
      CALL gy%create(grid)

      DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
         DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
            DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
               x%array(ix, iy, iz) = SIN(0.37_dp*REAL(ix + 2*iy + 3*iz, dp)) + &
                                     0.25_dp*COS(0.51_dp*REAL(ix*iy + iz, dp))
               y%array(ix, iy, iz) = COS(0.43_dp*REAL(3*ix + iy + 2*iz, dp)) - &
                                     0.31_dp*SIN(0.29_dp*REAL(iy*iz + ix, dp))
            END DO
         END DO
      END DO

      DO ibc = 1, SIZE(bcs)
         params%bc = bcs(ibc)
         params%v_left = 0.0_dp
         params%v_right = 0.0_dp
         params%density_check_tol = 0.0_dp
         NULLIFY (esm_env)
         CALL ps_esm_create(grid, params, esm_env)

         CALL ps_esm_inv_laplace(esm_env, x, gx)
         CALL ps_esm_inv_laplace(esm_env, y, gy)
         lhs = pw_integral_ab(gx, y)
         rhs = pw_integral_ab(x, gy)
         sym_err = ABS(lhs - rhs)/MAX(ABS(lhs), ABS(rhs), eps_scale)
         IF (para_env%is_source()) THEN
            PRINT '(A,I0,A,ES12.4)', '  K5 self-adj BC=', bcs(ibc), ' rel_err=', sym_err
         END IF
         IF (.NOT. (sym_err < 1.0E-13_dp)) ERROR STOP "K5 self-adjointness failed"
         max_err = MAX(max_err, sym_err)

         ! Conjugate charge-voltage derivative & charge neutrality for metal BCs
         IF (bcs(ibc) /= ESM_BC_VAC_VAC) THEN
            params%v_left = 0.02_dp
            params%v_right = -0.01_dp
            CALL ps_esm_solve(esm_env, params, x, gx, electric_enthalpy=e_p)
            q_sum = ABS(esm_env%q_slab - (esm_env%q_left + esm_env%q_right))
            IF (.NOT. (q_sum < 1.0E-12_dp)) ERROR STOP "Charge neutrality failed"
            max_err = MAX(max_err, q_sum)

            IF (bcs(ibc) == ESM_BC_MET_MET .OR. bcs(ibc) == ESM_BC_VAC_MET) THEN
               q_phys = esm_env%q_right
               params%v_right = -0.01_dp + dv
               CALL ps_esm_solve(esm_env, params, x, gx, electric_enthalpy=e_p)
               params%v_right = -0.01_dp - dv
               CALL ps_esm_solve(esm_env, params, x, gy, electric_enthalpy=e_m)
               d_e = (e_p - e_m)/(2.0_dp*dv)
               d_q = ABS(d_e + q_phys)
               IF (para_env%is_source()) THEN
                  PRINT '(A,I0,A,ES12.4)', '  K5 dOmega/dVR BC=', bcs(ibc), ' err=', d_q
               END IF
               IF (.NOT. (d_q < 1.0E-9_dp)) ERROR STOP "Conjugate dOmega/dVR failed"
               max_err = MAX(max_err, d_q)
            END IF

            IF (bcs(ibc) == ESM_BC_MET_MET .OR. bcs(ibc) == ESM_BC_MET_VAC) THEN
               params%v_right = -0.01_dp
               params%v_left = 0.02_dp
               CALL ps_esm_solve(esm_env, params, x, gx, electric_enthalpy=e_p)
               q_phys = esm_env%q_left
               params%v_left = 0.02_dp + dv
               CALL ps_esm_solve(esm_env, params, x, gx, electric_enthalpy=e_p)
               params%v_left = 0.02_dp - dv
               CALL ps_esm_solve(esm_env, params, x, gy, electric_enthalpy=e_m)
               d_e = (e_p - e_m)/(2.0_dp*dv)
               d_q = ABS(d_e + q_phys)
               IF (para_env%is_source()) THEN
                  PRINT '(A,I0,A,ES12.4)', '  K5 dOmega/dVL BC=', bcs(ibc), ' err=', d_q
               END IF
               IF (.NOT. (d_q < 1.0E-9_dp)) ERROR STOP "Conjugate dOmega/dVL failed"
               max_err = MAX(max_err, d_q)
            END IF
         END IF

         ! Suppress unused warning
         gxy = 0.0_dp
         CALL ps_esm_release(esm_env)
      END DO

      CALL gy%release()
      CALL gx%release()
      CALL y%release()
      CALL x%release()
      CALL pw_grid_release(grid)

   END SUBROUTINE test_k5_self_adjoint_and_conjugate

! **************************************************************************************************
!> \brief K7/P1/P3: 3D Gaussian image-charge check & independent 2*Lz periodic 3D-FFT parity (BC2).
!> \param max_err ...
! **************************************************************************************************
   SUBROUTINE test_k7_image_and_2lz_periodic(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER                                 :: nx = 32, ny = 30, nz = 32
      REAL(KIND=dp), PARAMETER                           :: lz = 24.0_dp, q0 = 0.7_dp, &
                                                            sigma = 1.0_dp, t0 = 16.0_dp

      INTEGER                                            :: ig, im_x, im_y, ix, iy, iz, iz_loc, &
                                                            iz_src
      REAL(KIND=dp) :: area, cell(3, 3), cell2(3, 3), dx, dy, dz, e_2l, e_bc2, e_bc3, e_bc3l, &
         e_ref_bc3, err, g2, g_norm, img_diff, pref, q_l_exp, q_r_exp, r0(2), shift(2), t, u, x, y
      TYPE(ps_esm_parameters)                            :: params
      TYPE(ps_esm_type), POINTER                         :: esm_env
      TYPE(pw_grid_type), POINTER                        :: grid, grid2
      TYPE(pw_poisson_type)                              :: poisson2
      TYPE(pw_pool_p_type), DIMENSION(:), POINTER        :: pools2
      TYPE(pw_r3d_rs_type)                               :: rho, rho2, v2, v_bc2, v_bc3, v_bc3l

      cell = 0.0_dp
      cell(1, 1) = 12.0_dp
      cell(1, 2) = -3.0_dp
      cell(2, 2) = 11.0_dp
      cell(3, 3) = lz
      cell2 = cell
      cell2(3, 3) = 2.0_dp*lz
      area = ABS(cell(1, 1)*cell(2, 2))
      dz = lz/REAL(nz, dp)
      r0 = [4.0_dp, 3.5_dp]

      NULLIFY (grid, grid2)
      CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[nx, ny, nz], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      CALL pw_grid_create(grid2, para_env, cell2, grid_span=FULLSPACE, npts=[nx, ny, 2*nz], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      IF (ANY(grid%npts /= [nx, ny, nz])) ERROR STOP "K7 grid%npts rounded unexpectedly"
      CALL rho%create(grid)
      CALL v_bc2%create(grid)
      CALL v_bc3%create(grid)
      CALL v_bc3l%create(grid)
      CALL rho2%create(grid2)
      CALL v2%create(grid2)

      pref = q0/(twopi*sigma*sigma)**1.5_dp
      rho%array = 0.0_dp
      DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
         t = (REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)*dz
         DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
            DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
               x = REAL(ix - grid%bounds(1, 1), dp)/REAL(nx, dp)*cell(1, 1) + &
                   REAL(iy - grid%bounds(1, 2), dp)/REAL(ny, dp)*cell(1, 2)
               y = REAL(iy - grid%bounds(1, 2), dp)/REAL(ny, dp)*cell(2, 2)
               g2 = 0.0_dp
               DO im_y = -2, 2
                  DO im_x = -2, 2
                     shift(1) = REAL(im_x, dp)*cell(1, 1) + REAL(im_y, dp)*cell(1, 2)
                     shift(2) = REAL(im_y, dp)*cell(2, 2)
                     dx = x - (r0(1) + shift(1))
                     dy = y - (r0(2) + shift(2))
                     g2 = g2 + EXP(-0.5_dp*(dx*dx + dy*dy)/(sigma*sigma))
                  END DO
               END DO
               rho%array(ix, iy, iz) = pref*g2*EXP(-0.5_dp*((t - t0)/sigma)**2)
            END DO
         END DO
      END DO

      ! Build half-sample antisymmetric extension on 2*Lz grid for untouched PERIODIC 3D-FFT
      rho2%array = 0.0_dp
      DO iz = 1, nz
         iz_loc = grid2%bounds(1, 3) + iz - 1
         iz_src = grid%bounds(1, 3) + iz - 1
         IF (SIZE(rho%array) > 0) THEN
            rho2%array(:, :, iz_loc) = rho%array(:, :, iz_src)
            rho2%array(:, :, grid2%bounds(1, 3) + 2*nz - iz) = -rho%array(:, :, iz_src)
         END IF
      END DO

      ! Independent CP2K PERIODIC 3D FFT solve
      ALLOCATE (pools2(1))
      CALL pw_pool_create(pools2(1)%pool, grid2)
      poisson2%parameters%solver = pw_poisson_periodic
      poisson2%parameters%periodic = [1, 1, 1]
      CALL pw_poisson_set(poisson2, cell_hmat=cell2, pw_pools=pools2, use_level=1)
      CALL pw_poisson_solve(poisson2, rho2, e_2l, v2)
      CALL poisson2%release()
      CALL pw_pools_dealloc(pools2)

      ! ESM BC2 solve
      params%bc = ESM_BC_MET_MET
      params%v_left = 0.0_dp
      params%v_right = 0.0_dp
      NULLIFY (esm_env)
      CALL ps_esm_create(grid, params, esm_env)
      CALL ps_esm_solve(esm_env, params, rho, v_bc2, electric_enthalpy=e_bc2)

      ! Check lever-rule induced physical charges (rho_CP2K = +q0*G => q_phys = -q0 => q_ind_phys = +q0*s)
      q_l_exp = q0*(1.0_dp - t0/lz)
      q_r_exp = q0*(t0/lz)
      err = MAX(ABS(esm_env%q_left - q_l_exp), ABS(esm_env%q_right - q_r_exp))
      IF (para_env%is_source()) THEN
         PRINT '(A,ES12.4)', '  K7 lever-rule charge err=', err
      END IF
      IF (.NOT. (err < 1.0E-11_dp)) ERROR STOP "K7 lever-rule charge failed"
      max_err = MAX(max_err, err)

      ! Exact pointwise parity vs 2*Lz periodic 3D-FFT (excluding nyquist modes? Check all!)
      err = 0.0_dp
      IF (SIZE(v_bc2%array) > 0) THEN
         DO iz = 1, nz
            err = MAX(err, MAXVAL(ABS(v_bc2%array(:, :, grid%bounds(1, 3) + iz - 1) - &
                                      v2%array(:, :, grid2%bounds(1, 3) + iz - 1))))
         END DO
      END IF
      CALL para_env%max(err)
      IF (para_env%is_source()) THEN
         PRINT '(A,ES12.4)', '  K7 BC2 vs 2Lz periodic 3D-FFT max_diff=', err
      END IF
      IF (.NOT. (err < 1.0E-12_dp)) ERROR STOP "K7 BC2 vs 2Lz periodic 3D-FFT failed"
      max_err = MAX(max_err, err)
      CALL ps_esm_release(esm_env)

      ! Image-charge check: BC3 vs BC3L mirror symmetry (t0 -> Lz - t0) + BC3 vs BC1 image shift
      params%bc = ESM_BC_VAC_MET
      NULLIFY (esm_env)
      CALL ps_esm_create(grid, params, esm_env)
      CALL ps_esm_solve(esm_env, params, rho, v_bc3, electric_enthalpy=e_bc3)
      CALL ps_esm_release(esm_env)

      ! Mirror density rho_m(t) = rho(Lz - t) into rho2? Reuse v_bc2 as mirrored rho
      IF (SIZE(rho%array) > 0) THEN
         DO iz = 1, nz
            v_bc2%array(:, :, grid%bounds(1, 3) + iz - 1) = &
               rho%array(:, :, grid%bounds(1, 3) + nz - iz)
         END DO
      END IF
      params%bc = ESM_BC_MET_VAC
      NULLIFY (esm_env)
      CALL ps_esm_create(grid, params, esm_env)
      CALL ps_esm_solve(esm_env, params, v_bc2, v_bc3l, electric_enthalpy=e_bc3l)
      CALL ps_esm_release(esm_env)

      img_diff = ABS(e_bc3 - e_bc3l)
      IF (para_env%is_source()) THEN
         PRINT '(A,ES12.4)', '  K7 BC3 vs mirrored BC3L |dE|=', img_diff
      END IF
      IF (.NOT. (img_diff < 1.0E-12_dp)) ERROR STOP "K7 BC3 vs BC3L mirror parity failed"
      max_err = MAX(max_err, img_diff)

      ! Analytical BC3 image energy relative to BC1 (exact continuum formula):
      ! E_bc3 - E_bc1 = 0.5*(q0^2/area)*[4*pi*(L-t0) - sum_{g>0} (2*pi/g)*exp(-2*g*(L-t0))]
      params%bc = ESM_BC_VAC_VAC
      ! Neutral test uses BC3 vs BC3 with shifted t0? No, use inv_laplace directly for BC1!
      NULLIFY (esm_env)
      CALL ps_esm_create(grid, params, esm_env)
      CALL ps_esm_inv_laplace(esm_env, rho, v_bc2)
      e_ref_bc3 = 0.5_dp*pw_integral_ab(rho, v_bc2) ! E_bc1 (finite part)
      e_ref_bc3 = e_ref_bc3 + 0.5_dp*(q0*q0/area)*4.0_dp*pi*(lz - t0)
      ! Sum over g_par != 0 image modes (super-exponentially convergent in 2*(lz-t0)=9 bohr!)
      DO im_y = -24, 24
         DO im_x = -24, 24
            IF (im_x == 0 .AND. im_y == 0) CYCLE
            dx = twopi*REAL(im_x, dp)/cell(1, 1)
            dy = twopi*(-REAL(im_x, dp)*cell(1, 2)/(cell(1, 1)*cell(2, 2)) + &
                        REAL(im_y, dp)/cell(2, 2))
            g_norm = HYPOT(dx, dy)
            e_ref_bc3 = e_ref_bc3 - 0.5_dp*(q0*q0/area)*(twopi/g_norm)*EXP(-2.0_dp*g_norm*(lz - t0))
         END DO
      END DO
      u = 0.0_dp
      ig = 0
      img_diff = ABS(e_bc3 - e_ref_bc3)
      IF (para_env%is_source()) THEN
         PRINT '(A,ES12.4)', '  K7 BC3 - BC1 exact analytic image |dE|=', img_diff
      END IF
      IF (.NOT. (img_diff < 1.0E-11_dp)) ERROR STOP "K7 BC3 analytic image shift failed"
      max_err = MAX(max_err, img_diff)
      CALL ps_esm_release(esm_env)

      CALL v2%release()
      CALL rho2%release()
      CALL v_bc3l%release()
      CALL v_bc3%release()
      CALL v_bc2%release()
      CALL rho%release()
      CALL pw_grid_release(grid2)
      CALL pw_grid_release(grid)

   END SUBROUTINE test_k7_image_and_2lz_periodic

! **************************************************************************************************
!> \brief K6: Deliberate empty-rank test (12x10x4 and 4x10x4 grids on np=7 or any np) for all 4 BCs.
!> \param max_err ...
! **************************************************************************************************
   SUBROUTINE test_k6_empty_ranks(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER :: &
         bcs(4) = [ESM_BC_VAC_VAC, ESM_BC_MET_MET, ESM_BC_VAC_MET, ESM_BC_MET_VAC], &
         nx_list(2) = [12, 4]

      INTEGER                                            :: ibc, inx, ix, iy, iz, nx
      REAL(KIND=dp)                                      :: cell(3, 3), e_h, lhs, rhs, sym_err
      TYPE(ps_esm_parameters)                            :: params
      TYPE(ps_esm_type), POINTER                         :: esm_env
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_r3d_rs_type)                               :: gx, gy, x, y

      cell = 0.0_dp
      cell(1, 1) = 9.0_dp
      cell(2, 2) = 8.0_dp
      cell(3, 3) = 10.0_dp

      DO inx = 1, SIZE(nx_list)
         nx = nx_list(inx)
         NULLIFY (grid)
         CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[nx, 10, 4], &
                             fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
         CALL x%create(grid)
         CALL y%create(grid)
         CALL gx%create(grid)
         CALL gy%create(grid)
         DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
            DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
               DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
                  x%array(ix, iy, iz) = SIN(0.37_dp*REAL(ix + 2*iy + 3*iz, dp)) + &
                                        0.5_dp*SIN(twopi*REAL(ix - grid%bounds(1, 1), dp)/REAL(nx, dp))
                  y%array(ix, iy, iz) = COS(0.41_dp*REAL(2*ix + iy + iz, dp)) + &
                                        0.5_dp*SIN(twopi*REAL(iy - grid%bounds(1, 2), dp)/10.0_dp)
               END DO
            END DO
         END DO
         ! Neutralize x collectively so BC1 ps_esm_solve runs on empty-rank grids too
         lhs = 0.0_dp
         IF (SIZE(x%array) > 0) lhs = SUM(x%array)
         CALL para_env%sum(lhs)
         lhs = lhs/REAL(PRODUCT(grid%npts), dp)
         IF (SIZE(x%array) > 0) x%array = x%array - lhs

         DO ibc = 1, SIZE(bcs)
            params%bc = bcs(ibc)
            params%v_left = 0.0_dp
            params%v_right = 0.0_dp
            params%density_check_tol = 0.0_dp
            NULLIFY (esm_env)
            CALL ps_esm_create(grid, params, esm_env)
            CALL ps_esm_inv_laplace(esm_env, x, gx)
            CALL ps_esm_inv_laplace(esm_env, y, gy)
            lhs = pw_integral_ab(gx, y)
            rhs = pw_integral_ab(x, gy)
            sym_err = ABS(lhs - rhs)/MAX(ABS(lhs), ABS(rhs), 1.0E-30_dp)
            IF (.NOT. (sym_err < 1.0E-13_dp)) ERROR STOP "K6 empty-rank self-adjointness failed"
            max_err = MAX(max_err, sym_err)
            CALL ps_esm_solve(esm_env, params, x, gx, electric_enthalpy=e_h)
            IF (.NOT. (ABS(e_h - 0.5_dp*pw_integral_ab(x, gx)) < 1.0E-13_dp)) THEN
               ERROR STOP "K6 empty-rank energy mismatch"
            END IF
            CALL ps_esm_release(esm_env)
         END DO

         CALL gy%release()
         CALL gx%release()
         CALL y%release()
         CALL x%release()
         CALL pw_grid_release(grid)
      END DO

      IF (para_env%is_source()) THEN
         PRINT '(A,I0)', '  K6 empty-rank grids (12x10x4, 4x10x4) PASSED on np=', para_env%num_pe
      END IF

   END SUBROUTINE test_k6_empty_ranks

! **************************************************************************************************
!> \brief P1-1: Zero-perturbation test under nonzero BC2 bias via homogeneous=.TRUE.
!> \param max_err ...
! **************************************************************************************************
   SUBROUTINE test_p1_homogeneous_zero_perturbation(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER                                 :: nx = 8, ny = 8, nz = 12

      INTEGER                                            :: ix, iy, iz
      REAL(KIND=dp)                                      :: cell(3, 3), e_gs, e_hom, e_saved, &
                                                            omega_saved, ql_saved, qr_saved, &
                                                            ref_e, v_err
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_poisson_type)                              :: poisson_env
      TYPE(pw_pool_p_type), DIMENSION(:), POINTER        :: pools
      TYPE(pw_r3d_rs_type)                               :: rho, rho_zero, v_gs, v_hom

      cell = 0.0_dp
      cell(1, 1) = 10.0_dp
      cell(2, 2) = 10.0_dp
      cell(3, 3) = 12.0_dp

      NULLIFY (grid, pools)
      CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[nx, ny, nz], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      IF (ANY(grid%npts /= [nx, ny, nz])) ERROR STOP "P1-1 grid%npts rounded unexpectedly"
      ALLOCATE (pools(1))
      CALL pw_pool_create(pools(1)%pool, grid)
      CALL rho%create(grid)
      CALL rho_zero%create(grid)
      CALL v_gs%create(grid)
      CALL v_hom%create(grid)

      DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
         DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
            DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
               rho%array(ix, iy, iz) = SIN(twopi*REAL(ix - grid%bounds(1, 1), dp)/REAL(nx, dp))* &
                                       SIN(pi*(REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)/REAL(nz, dp))
            END DO
         END DO
      END DO
      IF (SIZE(rho_zero%array) > 0) rho_zero%array = 0.0_dp

      poisson_env%parameters%solver = pw_poisson_esm
      poisson_env%parameters%periodic = [1, 1, 0]
      poisson_env%parameters%esm_params%bc = ESM_BC_MET_MET
      poisson_env%parameters%esm_params%v_left = -1.0_dp/evolt
      poisson_env%parameters%esm_params%v_right = 0.5_dp/evolt
      poisson_env%parameters%esm_params%density_check_tol = 0.0_dp
      CALL pw_poisson_set(poisson_env, cell_hmat=cell, pw_pools=pools, use_level=1)
      CALL pw_poisson_solve(poisson_env, rho, e_gs, v_gs)

      e_saved = poisson_env%esm_env%electric_enthalpy
      omega_saved = poisson_env%esm_env%omega_cap
      ql_saved = poisson_env%esm_env%q_left
      qr_saved = poisson_env%esm_env%q_right

      ! Zero perturbation under nonzero BC2 bias must return exact v = 0 and E = 0
      CALL pw_poisson_solve(poisson_env, rho_zero, e_hom, v_hom, homogeneous=.TRUE.)
      v_err = 0.0_dp
      IF (SIZE(v_hom%array) > 0) v_err = MAXVAL(ABS(v_hom%array))
      CALL para_env%max(v_err)
      IF (.NOT. (v_err == 0.0_dp .AND. e_hom == 0.0_dp)) THEN
         ERROR STOP "P1-1 homogeneous zero perturbation returned nonzero output"
      END IF
      IF (poisson_env%esm_env%electric_enthalpy /= e_saved .OR. &
          poisson_env%esm_env%omega_cap /= omega_saved .OR. &
          poisson_env%esm_env%q_left /= ql_saved .OR. &
          poisson_env%esm_env%q_right /= qr_saved) THEN
         ERROR STOP "P1-1 homogeneous call mutated ground-state diagnostics"
      END IF

      ! Nonzero perturbation under nonzero BC2 bias must return linear G_h rho energy
      CALL pw_poisson_solve(poisson_env, rho, e_hom, v_hom, homogeneous=.TRUE.)
      ref_e = 0.5_dp*pw_integral_ab(rho, v_hom)
      IF (.NOT. (ABS(e_hom - ref_e) < 1.0E-13_dp)) THEN
         ERROR STOP "P1-1 homogeneous linear energy mismatch"
      END IF
      IF (poisson_env%esm_env%electric_enthalpy /= e_saved .OR. &
          poisson_env%esm_env%omega_cap /= omega_saved) THEN
         ERROR STOP "P1-1 homogeneous nonzero call mutated ground-state diagnostics"
      END IF
      max_err = MAX(max_err, ABS(e_hom - ref_e))

      IF (para_env%is_source()) THEN
         PRINT '(A,ES12.4,A,ES12.4)', '  P1-1 homogeneous BC2 zero-pert max|v|=', v_err, &
            ' |dE_lin|=', ABS(e_hom - ref_e)
      END IF

      CALL poisson_env%release()
      CALL pw_pools_dealloc(pools)
      CALL v_hom%release()
      CALL v_gs%release()
      CALL rho_zero%release()
      CALL rho%release()
      CALL pw_grid_release(grid)

   END SUBROUTINE test_p1_homogeneous_zero_perturbation

! **************************************************************************************************
!> \brief P2-5: Small-gL (gL = 1e-12) antisymmetric Gaussian dipole BC1 operator accuracy test.
!> \param max_err ...
! **************************************************************************************************
   SUBROUTINE test_p2_bc1_small_gl_dipole(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER                                 :: nx = 4, ny = 4, nz = 64
      REAL(KIND=dp), PARAMETER                           :: gl = 1.0E-12_dp, lz = 20.0_dp, &
                                                            sigma = 1.0_dp, t0 = 10.0_dp

      INTEGER                                            :: ix, iy, iz
      REAL(KIND=dp)                                      :: cell(3, 3), cosx, dz, err, ref_max, &
                                                            rel_err, s, t, v_exact
      TYPE(ps_esm_parameters)                            :: params
      TYPE(ps_esm_type), POINTER                         :: esm_env
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_r3d_rs_type)                               :: rho, v

      ! Single in-plane Fourier mode (±1, 0) has g = twopi/Lx = gl/lz => g*lz = 1e-12
      cell = 0.0_dp
      cell(1, 1) = twopi*lz/gl
      cell(2, 2) = 10.0_dp
      cell(3, 3) = lz
      dz = lz/REAL(nz, dp)

      NULLIFY (grid, esm_env)
      CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[nx, ny, nz], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      IF (ANY(grid%npts /= [nx, ny, nz])) ERROR STOP "P2-5 grid%npts rounded unexpectedly"
      CALL rho%create(grid)
      CALL v%create(grid)

      DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
         t = (REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)*dz
         s = t - t0
         DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
            DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
               cosx = COS(twopi*REAL(ix - grid%bounds(1, 1), dp)/REAL(nx, dp))
               rho%array(ix, iy, iz) = cosx*s*EXP(-0.5_dp*(s/sigma)**2)
            END DO
         END DO
      END DO

      params%bc = ESM_BC_VAC_VAC
      params%density_check_tol = 0.0_dp
      CALL ps_esm_create(grid, params, esm_env)
      CALL ps_esm_inv_laplace(esm_env, rho, v)

      err = 0.0_dp
      ref_max = fourpi*(sigma**3)*SQRT(0.5_dp*pi)
      DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
         t = (REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)*dz
         s = t - t0
         DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
            DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
               cosx = COS(twopi*REAL(ix - grid%bounds(1, 1), dp)/REAL(nx, dp))
               v_exact = cosx*ref_max*ERF(s/(SQRT(2.0_dp)*sigma))
               err = MAX(err, ABS(v%array(ix, iy, iz) - v_exact))
            END DO
         END DO
      END DO
      CALL para_env%max(err)
      rel_err = err/ref_max
      IF (para_env%is_source()) THEN
         PRINT '(A,ES12.4)', '  P2-5 BC1 small-gL (1e-12) dipole rel_err=', rel_err
      END IF
      IF (.NOT. (rel_err < 1.0E-11_dp)) ERROR STOP "P2-5 BC1 small-gL dipole failed"
      max_err = MAX(max_err, rel_err)

      CALL ps_esm_release(esm_env)
      CALL v%release()
      CALL rho%release()
      CALL pw_grid_release(grid)

   END SUBROUTINE test_p2_bc1_small_gl_dipole

! **************************************************************************************************
!> \brief P2-6: Verify use_level change invalidates ESM while voltage-only update does not rebuild.
! **************************************************************************************************
   SUBROUTINE test_p2_use_level_invalidation()
      REAL(KIND=dp)                                      :: cell(3, 3)
      TYPE(ps_esm_type), POINTER                         :: esm_ptr
      TYPE(pw_grid_type), POINTER                        :: grid1, grid2
      TYPE(pw_poisson_parameter_type)                    :: params_v
      TYPE(pw_poisson_type)                              :: poisson_env
      TYPE(pw_pool_p_type), DIMENSION(:), POINTER        :: pools

      cell = 0.0_dp
      cell(1, 1) = 10.0_dp
      cell(2, 2) = 10.0_dp
      cell(3, 3) = 12.0_dp

      NULLIFY (grid1, grid2, pools, esm_ptr)
      CALL pw_grid_create(grid1, para_env, cell, grid_span=FULLSPACE, npts=[8, 8, 12], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      CALL pw_grid_create(grid2, para_env, cell, grid_span=FULLSPACE, npts=[12, 12, 16], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      ALLOCATE (pools(2))
      CALL pw_pool_create(pools(1)%pool, grid1)
      CALL pw_pool_create(pools(2)%pool, grid2)

      poisson_env%parameters%solver = pw_poisson_esm
      poisson_env%parameters%periodic = [1, 1, 0]
      poisson_env%parameters%esm_params%bc = ESM_BC_MET_MET
      CALL pw_poisson_set(poisson_env, cell_hmat=cell, pw_pools=pools, use_level=1)
      CALL pw_poisson_rebuild(poisson_env)
      IF (poisson_env%rebuild .OR. .NOT. ASSOCIATED(poisson_env%esm_env)) THEN
         ERROR STOP "P2-6 initial ESM build failed"
      END IF
      IF (poisson_env%esm_env%metadata%nz /= 12) ERROR STOP "P2-6 unexpected level-1 nz"
      esm_ptr => poisson_env%esm_env

      ! Voltage-only update must NOT trigger rebuild or reallocate esm_env
      params_v = poisson_env%parameters
      params_v%esm_params%v_left = -0.02_dp
      params_v%esm_params%v_right = 0.01_dp
      CALL pw_poisson_set(poisson_env, parameters=params_v, use_level=1)
      IF (poisson_env%rebuild .OR. .NOT. ASSOCIATED(esm_ptr, poisson_env%esm_env)) THEN
         ERROR STOP "P2-6 voltage-only update triggered ESM rebuild"
      END IF

      ! Level-only change MUST mark rebuild and clean up esm_env
      CALL pw_poisson_set(poisson_env, use_level=2)
      IF (.NOT. poisson_env%rebuild .OR. ASSOCIATED(poisson_env%esm_env)) THEN
         ERROR STOP "P2-6 use_level change did not invalidate ESM"
      END IF
      NULLIFY (esm_ptr)

      CALL pw_poisson_rebuild(poisson_env)
      IF (poisson_env%rebuild .OR. .NOT. ASSOCIATED(poisson_env%esm_env)) THEN
         ERROR STOP "P2-6 level-2 ESM rebuild failed"
      END IF
      IF (poisson_env%esm_env%metadata%nz /= 16) ERROR STOP "P2-6 unexpected level-2 nz"

      IF (para_env%is_source()) THEN
         PRINT '(A)', '  P2-6 use_level invalidation vs voltage-only no-rebuild PASSED'
      END IF

      CALL poisson_env%release()
      CALL pw_pools_dealloc(pools)
      CALL pw_grid_release(grid2)
      CALL pw_grid_release(grid1)

   END SUBROUTINE test_p2_use_level_invalidation

! **************************************************************************************************
!> \brief P2-8: Even-sized (8x8x12) skewed 120-deg cell with explicit in-plane Nyquist modes.
!> \param max_err ...
! **************************************************************************************************
   SUBROUTINE test_p2_even_skewed_nyquist(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER :: &
         bcs(4) = [ESM_BC_VAC_VAC, ESM_BC_MET_MET, ESM_BC_VAC_MET, ESM_BC_MET_VAC], nx = 8, &
         ny = 8, nz = 12
      REAL(KIND=dp), PARAMETER                           :: lz = 12.0_dp

      INTEGER                                            :: ibc, im, ix, iy, iz, m
      REAL(KIND=dp)                                      :: bx(2), by(2), cell(3, 3), err, g2_mode, &
                                                            km, lhs, rel_err, rhs, s_m, s_x, s_y, &
                                                            sym_err, v_ref
      TYPE(ps_esm_parameters)                            :: params
      TYPE(ps_esm_type), POINTER                         :: esm_env
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_r3d_rs_type)                               :: gx, gy, x, y

      cell = 0.0_dp
      cell(1, 1) = 8.0_dp
      cell(1, 2) = -4.0_dp
      cell(2, 2) = 4.0_dp*SQRT(3.0_dp)
      cell(3, 3) = lz

      NULLIFY (grid)
      CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[nx, ny, nz], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      IF (ANY(grid%npts /= [nx, ny, nz])) ERROR STOP "P2-8 grid%npts rounded unexpectedly"
      CALL x%create(grid)
      CALL y%create(grid)
      CALL gx%create(grid)
      CALL gy%create(grid)

      ! Mixed Nyquist content: mx=nx/2, my=ny/2, and corner (nx/2, ny/2)
      DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
         s_m = (REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)/REAL(nz, dp)
         DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
            s_y = REAL(1 - 2*MOD(iy - grid%bounds(1, 2), 2), dp)
            DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
               s_x = REAL(1 - 2*MOD(ix - grid%bounds(1, 1), 2), dp)
               x%array(ix, iy, iz) = s_x*SIN(pi*s_m) + 0.7_dp*s_y*SIN(2.0_dp*pi*s_m) + &
                                     0.5_dp*s_x*s_y*SIN(3.0_dp*pi*s_m) + 0.3_dp*COS(2.0_dp*pi*s_m)
               y%array(ix, iy, iz) = 0.6_dp*s_x*SIN(2.0_dp*pi*s_m) - 0.8_dp*s_y*SIN(pi*s_m) + &
                                     0.9_dp*s_x*s_y*SIN(pi*s_m) + 0.4_dp*s_x*s_y*SIN(3.0_dp*pi*s_m)
            END DO
         END DO
      END DO

      DO ibc = 1, SIZE(bcs)
         params%bc = bcs(ibc)
         params%v_left = 0.0_dp
         params%v_right = 0.0_dp
         params%density_check_tol = 0.0_dp
         NULLIFY (esm_env)
         CALL ps_esm_create(grid, params, esm_env)
         CALL ps_esm_inv_laplace(esm_env, x, gx)
         CALL ps_esm_inv_laplace(esm_env, y, gy)
         lhs = pw_integral_ab(gx, y)
         rhs = pw_integral_ab(x, gy)
         sym_err = ABS(lhs - rhs)/MAX(ABS(lhs), ABS(rhs), 1.0E-30_dp)
         IF (para_env%is_source()) THEN
            PRINT '(A,I0,A,ES12.4)', '  P2-8 even skewed Nyquist BC=', bcs(ibc), &
               ' sym_err=', sym_err
         END IF
         IF (.NOT. (sym_err < 1.0E-13_dp)) ERROR STOP "P2-8 even skewed Nyquist self-adj failed"
         max_err = MAX(max_err, sym_err)
         CALL ps_esm_release(esm_env)
      END DO

      ! Exact BC2 eigenmode parity on symmetrized Nyquist modes: (nx/2,0), (0,ny/2), (nx/2,ny/2)
      bx(:) = twopi*REAL(nx/2, dp)/REAL(nx, dp)*grid%dh_inv(1, 1:2)
      by(:) = twopi*REAL(ny/2, dp)/REAL(ny, dp)*grid%dh_inv(2, 1:2)
      params%bc = ESM_BC_MET_MET
      NULLIFY (esm_env)
      CALL ps_esm_create(grid, params, esm_env)
      DO im = 1, 3
         m = im
         km = pi*REAL(m, dp)/lz
         SELECT CASE (im)
         CASE (1)
            g2_mode = DOT_PRODUCT(bx, bx)
         CASE (2)
            g2_mode = DOT_PRODUCT(by, by)
         CASE (3)
            g2_mode = DOT_PRODUCT(bx, bx) + DOT_PRODUCT(by, by)
         END SELECT
         DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
            s_m = SIN(pi*REAL(m, dp)*(REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)/REAL(nz, dp))
            DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
               s_y = REAL(1 - 2*MOD(iy - grid%bounds(1, 2), 2), dp)
               DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
                  s_x = REAL(1 - 2*MOD(ix - grid%bounds(1, 1), 2), dp)
                  SELECT CASE (im)
                  CASE (1)
                     x%array(ix, iy, iz) = s_x*s_m
                  CASE (2)
                     x%array(ix, iy, iz) = s_y*s_m
                  CASE (3)
                     x%array(ix, iy, iz) = s_x*s_y*s_m
                  END SELECT
               END DO
            END DO
         END DO
         CALL ps_esm_inv_laplace(esm_env, x, gx)
         err = 0.0_dp
         DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
            s_m = SIN(pi*REAL(m, dp)*(REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)/REAL(nz, dp))
            DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
               s_y = REAL(1 - 2*MOD(iy - grid%bounds(1, 2), 2), dp)
               DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
                  s_x = REAL(1 - 2*MOD(ix - grid%bounds(1, 1), 2), dp)
                  SELECT CASE (im)
                  CASE (1)
                     v_ref = (fourpi/(g2_mode + km*km))*s_x*s_m
                  CASE (2)
                     v_ref = (fourpi/(g2_mode + km*km))*s_y*s_m
                  CASE (3)
                     v_ref = (fourpi/(g2_mode + km*km))*s_x*s_y*s_m
                  END SELECT
                  err = MAX(err, ABS(gx%array(ix, iy, iz) - v_ref))
               END DO
            END DO
         END DO
         CALL para_env%max(err)
         rel_err = err/(fourpi/(g2_mode + km*km))
         IF (para_env%is_source()) THEN
            PRINT '(A,I0,A,ES12.4)', '  P2-8 even skewed Nyquist BC2 mode=', im, &
               ' rel_err=', rel_err
         END IF
         IF (.NOT. (rel_err < 1.0E-13_dp)) ERROR STOP "P2-8 Nyquist BC2 eigenmode failed"
         max_err = MAX(max_err, rel_err)
      END DO

      CALL ps_esm_release(esm_env)
      CALL gy%release()
      CALL gx%release()
      CALL y%release()
      CALL x%release()
      CALL pw_grid_release(grid)

   END SUBROUTINE test_p2_even_skewed_nyquist

! **************************************************************************************************
!> \brief M3a: In-plane stress tensor verification (g=pi/L => h_xx=0, charged+biased skewed
!>        120-deg cell with even Nyquist modes vs 4th-order FD, small-gL BC1 stress FD).
!> \param max_err ...
! **************************************************************************************************
   SUBROUTINE test_m3a_in_plane_stress(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER :: &
         bcs(4) = [ESM_BC_VAC_VAC, ESM_BC_MET_MET, ESM_BC_VAC_MET, ESM_BC_MET_VAC], nx = 8, &
         ny = 8, nz = 12
      REAL(KIND=dp), PARAMETER                           :: d_eps = 1.0E-4_dp, lz = 14.0_dp

      INTEGER                                            :: ibc, icomp, is, ix, iy, iz
      REAL(KIND=dp) :: area0, cell(3, 3), cell_s(3, 3), e_h, e_s(4), eps_mat(2, 2), err, gl, &
         h_an(3, 3), h_fd, ref_val, scale_rho, sigma, step(4), sx, sy, sz, t, t0
      TYPE(ps_esm_parameters)                            :: params
      TYPE(ps_esm_type), POINTER                         :: esm_env
      TYPE(pw_grid_type), POINTER                        :: grid, grid_s
      TYPE(pw_r3d_rs_type)                               :: rho, rho_s, v, v_s

      ! 1. Unbiased BC2 single mode cos(g*x)*sin(pi*t/L) with g = pi/L => h_xx = 0
      cell = 0.0_dp
      cell(1, 1) = 2.0_dp*lz
      cell(2, 2) = lz
      cell(3, 3) = lz
      NULLIFY (grid, esm_env)
      CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[16, 8, 16], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      CALL rho%create(grid)
      CALL v%create(grid)
      DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
         sz = SIN(pi*(REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)/16.0_dp)
         DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
            DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
               sx = COS(twopi*REAL(ix - grid%bounds(1, 1), dp)/16.0_dp)
               rho%array(ix, iy, iz) = sx*sz
            END DO
         END DO
      END DO
      params%bc = ESM_BC_MET_MET
      params%v_left = 0.0_dp
      params%v_right = 0.0_dp
      params%density_check_tol = 0.0_dp
      CALL ps_esm_create(grid, params, esm_env)
      CALL ps_esm_solve(esm_env, params, rho, v, electric_enthalpy=e_h, h_stress=h_an)
      err = ABS(h_an(1, 1))/MAX(ABS(e_h), 1.0_dp)
      IF (para_env%is_source()) THEN
         PRINT '(A,ES12.4,A,ES12.4)', '  M3a BC2 g=pi/L |h_xx|/E=', err, &
            ' |h_yy-E|/E=', ABS(h_an(2, 2) - e_h)/MAX(ABS(e_h), 1.0_dp)
      END IF
      IF (.NOT. (err < 1.0E-14_dp)) ERROR STOP "M3a BC2 g=pi/L h_xx/=0"
      IF (.NOT. (ABS(h_an(2, 2) - e_h)/MAX(ABS(e_h), 1.0_dp) < 1.0E-14_dp)) THEN
         ERROR STOP "M3a BC2 g=pi/L h_yy/=E"
      END IF
      max_err = MAX(max_err, err)
      CALL ps_esm_release(esm_env)
      CALL v%release()
      CALL rho%release()
      CALL pw_grid_release(grid)

      ! 2. Skewed 120-deg cell (even 8x8x12 with Nyquist content) across all 4 BCs vs 4th-order FD
      cell = 0.0_dp
      cell(1, 1) = 8.0_dp
      cell(1, 2) = -4.0_dp
      cell(2, 2) = 4.0_dp*SQRT(3.0_dp)
      cell(3, 3) = lz
      area0 = ABS(cell(1, 1)*cell(2, 2))
      step = [-2.0_dp*d_eps, -d_eps, d_eps, 2.0_dp*d_eps]

      NULLIFY (grid)
      CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[nx, ny, nz], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      CALL rho%create(grid)
      CALL v%create(grid)
      DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
         sz = (REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)/REAL(nz, dp)
         DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
            sy = REAL(1 - 2*MOD(iy - grid%bounds(1, 2), 2), dp)
            DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
               sx = REAL(1 - 2*MOD(ix - grid%bounds(1, 1), 2), dp)
               rho%array(ix, iy, iz) = SIN(twopi*REAL(ix - grid%bounds(1, 1), dp)/REAL(nx, dp))* &
                                       (0.6_dp + 0.4_dp*COS(2.0_dp*pi*sz)) + &
                                       0.35_dp*sx*SIN(pi*sz) + 0.25_dp*sy*SIN(2.0_dp*pi*sz) + &
                                       0.3_dp*sx*sy*SIN(3.0_dp*pi*sz)
            END DO
         END DO
      END DO

      DO ibc = 1, SIZE(bcs)
         params%bc = bcs(ibc)
         params%density_check_tol = 0.0_dp
         IF (bcs(ibc) == ESM_BC_VAC_VAC) THEN
            ! Neutral BC1 with smooth nonzero dipole and in-plane Nyquist modes
            params%v_left = 0.0_dp
            params%v_right = 0.0_dp
            err = 0.0_dp
            IF (SIZE(rho%array) > 0) err = SUM(rho%array)
            CALL para_env%sum(err)
            err = err/REAL(nx*ny*nz, dp)
            IF (SIZE(rho%array) > 0) rho%array = rho%array - err
         ELSE
            ! Charged + biased metal BCs
            params%v_left = -0.04_dp
            params%v_right = 0.025_dp
            IF (SIZE(rho%array) > 0) rho%array = rho%array + 0.015_dp
         END IF
         NULLIFY (esm_env)
         CALL ps_esm_create(grid, params, esm_env)
         CALL ps_esm_solve(esm_env, params, rho, v, electric_enthalpy=e_h, h_stress=h_an)
         CALL ps_esm_release(esm_env)

         DO icomp = 1, 3
            DO is = 1, 4
               eps_mat = 0.0_dp
               SELECT CASE (icomp)
               CASE (1)
                  eps_mat(1, 1) = step(is)
               CASE (2)
                  eps_mat(1, 2) = 0.5_dp*step(is)
                  eps_mat(2, 1) = 0.5_dp*step(is)
               CASE (3)
                  eps_mat(2, 2) = step(is)
               END SELECT
               cell_s = cell
               cell_s(1:2, 1:2) = MATMUL(RESHAPE([1.0_dp, 0.0_dp, 0.0_dp, 1.0_dp], [2, 2]) + &
                                         eps_mat, cell(1:2, 1:2))
               scale_rho = area0/ABS(cell_s(1, 1)*cell_s(2, 2) - cell_s(1, 2)*cell_s(2, 1))
               NULLIFY (grid_s, esm_env)
               CALL pw_grid_create(grid_s, para_env, cell_s, grid_span=FULLSPACE, &
                                   npts=[nx, ny, nz], fft_usage=.TRUE., &
                                   rs_dims=[para_env%num_pe, 1])
               CALL rho_s%create(grid_s)
               CALL v_s%create(grid_s)
               IF (SIZE(rho_s%array) > 0) rho_s%array = scale_rho*rho%array
               CALL ps_esm_create(grid_s, params, esm_env)
               CALL ps_esm_solve(esm_env, params, rho_s, v_s, electric_enthalpy=e_s(is))
               CALL ps_esm_release(esm_env)
               CALL v_s%release()
               CALL rho_s%release()
               CALL pw_grid_release(grid_s)
            END DO
            h_fd = -(8.0_dp*(e_s(3) - e_s(2)) - (e_s(4) - e_s(1)))/(12.0_dp*d_eps)
            SELECT CASE (icomp)
            CASE (1)
               ref_val = h_an(1, 1)
            CASE (2)
               ref_val = h_an(1, 2)
            CASE (3)
               ref_val = h_an(2, 2)
            END SELECT
            err = ABS(ref_val - h_fd)/MAX(ABS(ref_val), ABS(h_fd), 1.0_dp)
            IF (para_env%is_source()) THEN
               PRINT '(A,I0,A,I0,A,ES12.4)', '  M3a skewed FD BC=', bcs(ibc), &
                  ' comp=', icomp, ' rel_err=', err
            END IF
            IF (.NOT. (err < 1.0E-10_dp)) ERROR STOP "M3a skewed stress FD failed"
            max_err = MAX(max_err, err)
         END DO
         IF (bcs(ibc) /= ESM_BC_VAC_VAC) THEN
            IF (SIZE(rho%array) > 0) rho%array = rho%array - 0.015_dp
         END IF
      END DO
      CALL v%release()
      CALL rho%release()
      CALL pw_grid_release(grid)

      ! 3. Small-gL BC1 antisymmetric dipole stress vs 4th-order FD (gL = 1e-4 & 1e-12)
      sigma = 1.0_dp
      t0 = 10.0_dp
      DO ibc = 1, 2
         gl = MERGE(1.0E-4_dp, 1.0E-12_dp, ibc == 1)
         cell = 0.0_dp
         cell(1, 1) = twopi*20.0_dp/gl
         cell(2, 2) = 10.0_dp
         cell(3, 3) = 20.0_dp
         area0 = cell(1, 1)*cell(2, 2)
         NULLIFY (grid, esm_env)
         CALL pw_grid_create(grid, para_env, cell, grid_span=FULLSPACE, npts=[4, 4, 64], &
                             fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
         CALL rho%create(grid)
         CALL v%create(grid)
         DO iz = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
            t = (REAL(iz - grid%bounds(1, 3), dp) + 0.5_dp)*(20.0_dp/64.0_dp)
            DO iy = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
               DO ix = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
                  sx = COS(twopi*REAL(ix - grid%bounds(1, 1), dp)/4.0_dp)
                  rho%array(ix, iy, iz) = sx*(t - t0)*EXP(-0.5_dp*((t - t0)/sigma)**2)
               END DO
            END DO
         END DO
         params%bc = ESM_BC_VAC_VAC
         params%v_left = 0.0_dp
         params%v_right = 0.0_dp
         params%density_check_tol = 0.0_dp
         CALL ps_esm_create(grid, params, esm_env)
         ! Use skip_bias=.TRUE. so dvol ~ 1e12 roundoff does not trip neutrality check
         CALL ps_esm_solve(esm_env, params, rho, v, electric_enthalpy=e_h, h_stress=h_an, &
                           skip_bias=.TRUE.)
         CALL ps_esm_release(esm_env)
         DO is = 1, 4
            cell_s = cell
            cell_s(1, 1) = (1.0_dp + step(is))*cell(1, 1)
            scale_rho = area0/(cell_s(1, 1)*cell_s(2, 2))
            NULLIFY (grid_s, esm_env)
            CALL pw_grid_create(grid_s, para_env, cell_s, grid_span=FULLSPACE, npts=[4, 4, 64], &
                                fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
            CALL rho_s%create(grid_s)
            CALL v_s%create(grid_s)
            IF (SIZE(rho_s%array) > 0) rho_s%array = scale_rho*rho%array
            CALL ps_esm_create(grid_s, params, esm_env)
            CALL ps_esm_solve(esm_env, params, rho_s, v_s, electric_enthalpy=e_s(is), &
                              skip_bias=.TRUE.)
            CALL ps_esm_release(esm_env)
            CALL v_s%release()
            CALL rho_s%release()
            CALL pw_grid_release(grid_s)
         END DO
         h_fd = -(8.0_dp*(e_s(3) - e_s(2)) - (e_s(4) - e_s(1)))/(12.0_dp*d_eps)
         err = ABS(h_an(1, 1) - h_fd)/MAX(ABS(h_an(1, 1)), ABS(h_fd), 1.0_dp)
         IF (para_env%is_source()) THEN
            PRINT '(A,ES8.1,A,ES12.4)', '  M3a BC1 small-gL=', gl, ' h_xx rel_err=', err
         END IF
         IF (.NOT. (err < 1.0E-9_dp)) ERROR STOP "M3a BC1 small-gL stress FD failed"
         max_err = MAX(max_err, err)
         CALL v%release()
         CALL rho%release()
         CALL pw_grid_release(grid)
      END DO

   END SUBROUTINE test_m3a_in_plane_stress

! **************************************************************************************************
!> \brief M3c verification: esm_voltage/esm_voltage_deriv, zero rebuild across time steps,
!>        and FD (Omega_es(t+dt) - Omega_es(t-dt))/(2*dt) == p_elec(t) for BC2/BC3/BC3L.
!> \param max_err running maximum error
! **************************************************************************************************
   SUBROUTINE test_m3c_ac_bias(max_err)
      REAL(KIND=dp), INTENT(INOUT)                       :: max_err

      INTEGER, PARAMETER :: bcs(3) = [ESM_BC_MET_MET, ESM_BC_VAC_MET, ESM_BC_MET_VAC]
      REAL(KIND=dp), PARAMETER :: freq_l = 0.031_dp, freq_r = 0.019_dp, lz = 12.0_dp, &
         osc_l = 0.6_dp, osc_r = 0.4_dp, ph_l = 0.35_dp, ph_r = -0.7_dp, vl0 = -0.04_dp, &
         vr0 = 0.025_dp

      INTEGER                                            :: bc, ibc, ix, iy, iz, lb(3), ub(3)
      REAL(KIND=dp)                                      :: cell_h(3, 3), dt, dv_fd, e_m, e_m2, e_p, &
                                                            e_p2, e_t0, err, p_fd, t0, v_m, v_p, &
                                                            x, y, z
      TYPE(ps_esm_parameters)                            :: params
      TYPE(ps_esm_type), POINTER                         :: esm_env, esm_ptr
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_poisson_parameter_type)                    :: params_t
      TYPE(pw_poisson_type)                              :: poisson_env
      TYPE(pw_pool_p_type), POINTER                      :: pw_pools(:)
      TYPE(pw_r3d_rs_type)                               :: rho, v

      t0 = 1.7_dp
      dt = 1.0E-5_dp
      v_m = esm_voltage(vl0, osc_l, freq_l, ph_l, t0 - dt)
      v_p = esm_voltage(vl0, osc_l, freq_l, ph_l, t0 + dt)
      dv_fd = (v_p - v_m)/(2.0_dp*dt)
      err = ABS(dv_fd - esm_voltage_deriv(vl0, osc_l, freq_l, ph_l, t0))/ &
            MAX(ABS(dv_fd), 1.0_dp)
      IF (para_env%is_source()) THEN
         PRINT '(A,ES12.4)', '  M3c esm_voltage_deriv rel_err=', err
      END IF
      IF (.NOT. (err < 1.0E-11_dp)) ERROR STOP "M3c esm_voltage_deriv FD failed"
      max_err = MAX(max_err, err)

      cell_h(:, :) = 0.0_dp
      cell_h(1, 1) = 8.0_dp
      cell_h(2, 2) = 8.0_dp
      cell_h(3, 3) = lz
      NULLIFY (grid, pw_pools)
      CALL pw_grid_create(grid, para_env, cell_h, grid_span=FULLSPACE, npts=[8, 8, 12], &
                          fft_usage=.TRUE., rs_dims=[para_env%num_pe, 1])
      CALL rho%create(grid)
      CALL v%create(grid)
      lb = rho%pw_grid%bounds_local(1, :)
      ub = rho%pw_grid%bounds_local(2, :)
      DO iz = lb(3), ub(3)
         z = (REAL(iz - rho%pw_grid%bounds(1, 3), dp) + 0.5_dp)*lz/12.0_dp
         DO iy = lb(2), ub(2)
            y = REAL(iy - rho%pw_grid%bounds(1, 2), dp)/8.0_dp
            DO ix = lb(1), ub(1)
               x = REAL(ix - rho%pw_grid%bounds(1, 1), dp)/8.0_dp
               rho%array(ix, iy, iz) = 0.01_dp*EXP(-0.8_dp*(z - 5.2_dp)**2)* &
                                       (1.0_dp + 0.25_dp*COS(twopi*x) - 0.15_dp*SIN(twopi*y))
            END DO
         END DO
      END DO

      DO ibc = 1, SIZE(bcs)
         bc = bcs(ibc)
         params = ps_esm_parameters()
         params%bc = bc
         params%v_left = vl0
         params%v_right = vr0
         params%osc_frac_left = osc_l
         params%osc_frac_right = osc_r
         params%freq_left = freq_l
         params%freq_right = freq_r
         params%phase_left = ph_l
         params%phase_right = ph_r
         params%density_check_tol = 0.0_dp

         NULLIFY (esm_env)
         CALL ps_esm_create(grid, params, esm_env)

         params%time = t0 - 2.0_dp*1.0E-2_dp
         CALL ps_esm_solve(esm_env, params, rho, v, electric_enthalpy=e_m2)
         params%time = t0 - 1.0E-2_dp
         CALL ps_esm_solve(esm_env, params, rho, v, electric_enthalpy=e_m)
         params%time = t0 + 1.0E-2_dp
         CALL ps_esm_solve(esm_env, params, rho, v, electric_enthalpy=e_p)
         params%time = t0 + 2.0_dp*1.0E-2_dp
         CALL ps_esm_solve(esm_env, params, rho, v, electric_enthalpy=e_p2)
         params%time = t0
         CALL ps_esm_solve(esm_env, params, rho, v, electric_enthalpy=e_t0)

         p_fd = (8.0_dp*(e_p - e_m) - (e_p2 - e_m2))/(12.0_dp*1.0E-2_dp)
         err = ABS(esm_env%p_elec - p_fd)/MAX(ABS(p_fd), 1.0_dp)
         IF (para_env%is_source()) THEN
            PRINT '(A,I1,A,ES12.4,A,ES12.4)', '  M3c BC=', bc, &
               ' p_elec=', esm_env%p_elec, ' rel_err=', err
         END IF
         IF (.NOT. (err < 1.0E-11_dp)) ERROR STOP "M3c electrode power FD failed"
         max_err = MAX(max_err, err)
         CALL ps_esm_release(esm_env)
      END DO

      ! Verify pw_poisson_set never sets rebuild=.TRUE. on time change
      ALLOCATE (pw_pools(1))
      CALL pw_pool_create(pw_pools(1)%pool, grid)
      poisson_env%parameters%solver = pw_poisson_esm
      poisson_env%parameters%periodic = [1, 1, 0]
      poisson_env%parameters%esm_params = params
      poisson_env%parameters%esm_params%bc = ESM_BC_MET_MET
      poisson_env%parameters%esm_params%time = t0
      CALL pw_poisson_set(poisson_env, cell_hmat=cell_h, pw_pools=pw_pools, use_level=1)
      CALL pw_poisson_rebuild(poisson_env)
      IF (poisson_env%rebuild) ERROR STOP "M3c unexpected rebuild after pw_poisson_rebuild"
      esm_ptr => poisson_env%esm_env
      params_t = poisson_env%parameters
      params_t%esm_params%time = t0 + 10.0_dp
      CALL pw_poisson_set(poisson_env, parameters=params_t, use_level=1)
      IF (poisson_env%rebuild .OR. .NOT. ASSOCIATED(esm_ptr, poisson_env%esm_env)) THEN
         ERROR STOP "M3c time change must not trigger ESM rebuild"
      END IF
      NULLIFY (esm_ptr)
      CALL poisson_env%release()
      CALL pw_pools_dealloc(pw_pools)

      CALL v%release()
      CALL rho%release()
      CALL pw_grid_release(grid)

   END SUBROUTINE test_m3c_ac_bias

END PROGRAM ps_esm_unittest
