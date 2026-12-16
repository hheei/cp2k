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
   USE ISO_C_BINDING,                   ONLY: &
        C_ASSOCIATED, C_DOUBLE, C_F_POINTER, C_INT, C_INT64_T, C_LOC, C_NULL_PTR, C_PTR
   USE bibliography,                    ONLY: BaniHashemian2016,&
                                              cite_reference
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_get_default_unit_nr,&
                                              cp_logger_type
   USE dct,                             ONLY: &
        dct_type, dct_type_init, neumannX, neumannXY, neumannXYZ, neumannXZ, neumannY, neumannYZ, &
        neumannZ, pw_expand, pw_shrink, setup_dct_pw_grids
   USE dielectric_methods,              ONLY: derive_fft,&
                                              dielectric_create
   USE dielectric_types,                ONLY: dielectric_type
   USE dirichlet_bc_methods,            ONLY: dirichlet_boundary_region_setup
   USE dirichlet_bc_types,              ONLY: dbc_tile_release
   USE fft_tools,                       ONLY: fft_get_config
   USE kahan_sum,                       ONLY: accurate_sum
   USE kinds,                           ONLY: dp,&
                                              int_4,&
                                              int_8
   USE mathconstants,                   ONLY: fourpi,&
                                              pi
   USE ps_implicit_types,               ONLY: MIXED_BC,&
                                              MIXED_PERIODIC_BC,&
                                              NEUMANN_BC,&
                                              PERIODIC_BC,&
                                              ps_implicit_type
   USE pw_grid_types,                   ONLY: FULLSPACE,&
                                              PW_MODE_DISTRIBUTED,&
                                              PW_MODE_LOCAL,&
                                              pw_grid_type
   USE pw_grids,                        ONLY: pw_grid_compare,&
                                              pw_grid_release
   USE pw_methods,                      ONLY: pw_axpy,&
                                              pw_copy,&
                                              pw_integral_ab,&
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
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE
   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'ps_implicit_methods'

   PUBLIC ps_implicit_create, &
      ps_implicit_update_cstr_charge, &
      ps_implicit_can_solve_mixed_periodic_g, &
      ps_implicit_can_use_native_dct_z, &
      ps_implicit_prefers_rspace, &
      implicit_poisson_solver_periodic, &
      implicit_poisson_solver_neumann, &
      implicit_poisson_solver_mixed_periodic, &
      implicit_poisson_solver_mixed_periodic_g, &
      implicit_poisson_solver_mixed

   INTERFACE
      FUNCTION cp2k_pw_dct_z_plan_ensure(nx, ny, nz, np, my_pos, x_start, x_cnt, &
                                         y_start, y_cnt, lx, ly, lz, plan_style) &
         RESULT(handle) BIND(C, name="cp2k_pw_dct_z_plan_ensure")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(C_INT), VALUE :: nx, ny, nz, np, my_pos, plan_style
         INTEGER(C_INT), DIMENSION(*), INTENT(IN) :: x_start, x_cnt, y_start, y_cnt
         REAL(C_DOUBLE), VALUE :: lx, ly, lz
         INTEGER(C_INT) :: handle
      END FUNCTION cp2k_pw_dct_z_plan_ensure

      FUNCTION cp2k_pw_dct_z_get_mpi_bufs(handle, send_buf, send_len, recv_buf, recv_len, &
                                          scount, sdispl, rcount, rdispl) &
         RESULT(rc) BIND(C, name="cp2k_pw_dct_z_get_mpi_bufs")
         IMPORT :: C_INT, C_INT64_T, C_PTR
         INTEGER(C_INT), VALUE :: handle
         TYPE(C_PTR), INTENT(OUT) :: send_buf, recv_buf, scount, sdispl, rcount, rdispl
         INTEGER(C_INT64_T), INTENT(OUT) :: send_len, recv_len
         INTEGER(C_INT) :: rc
      END FUNCTION cp2k_pw_dct_z_get_mpi_bufs

      SUBROUTINE cp2k_pw_dct_z_stage1_fw(handle, in_r3d) &
         BIND(C, name="cp2k_pw_dct_z_stage1_fw")
         IMPORT :: C_INT, C_PTR
         INTEGER(C_INT), VALUE :: handle
         TYPE(C_PTR), VALUE :: in_r3d
      END SUBROUTINE cp2k_pw_dct_z_stage1_fw

      SUBROUTINE cp2k_pw_dct_z_stage2_xy_solve(handle, scale) &
         BIND(C, name="cp2k_pw_dct_z_stage2_xy_solve")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(C_INT), VALUE :: handle
         REAL(C_DOUBLE), VALUE :: scale
      END SUBROUTINE cp2k_pw_dct_z_stage2_xy_solve

      SUBROUTINE cp2k_pw_dct_z_stage3_bw(handle, out_r3d, out_nyq_xy) &
         BIND(C, name="cp2k_pw_dct_z_stage3_bw")
         IMPORT :: C_INT, C_PTR
         INTEGER(C_INT), VALUE :: handle
         TYPE(C_PTR), VALUE :: out_r3d, out_nyq_xy
      END SUBROUTINE cp2k_pw_dct_z_stage3_bw
   END INTERFACE

   INTERFACE ps_implicit_compute_ehartree
      MODULE PROCEDURE compute_ehartree_periodic_bc, &
         compute_ehartree_mixed_bc
   END INTERFACE ps_implicit_compute_ehartree

   REAL(dp), PRIVATE, PARAMETER         :: large_error = 1.0E4_dp

   TYPE :: sparse_tile_runs_t
      INTEGER, ALLOCATABLE, DIMENSION(:)  :: r_start, r_end
      REAL(dp), ALLOCATABLE, DIMENSION(:) :: r_vals
   END TYPE sparse_tile_runs_t

CONTAINS

! **************************************************************************************************
!> \brief Returns .TRUE. when implicit Poisson should output directly in real space (vacuum solver).
!> \param params Poisson solver parameters
! **************************************************************************************************
   LOGICAL FUNCTION ps_implicit_prefers_rspace(params)
      TYPE(pw_poisson_parameter_type), INTENT(IN)        :: params

      INTEGER                                            :: bc
      LOGICAL                                            :: a2a_sgl

      CALL fft_get_config(a2a_sgl=a2a_sgl)
      bc = params%ps_implicit_params%boundary_condition
      ps_implicit_prefers_rspace = (.NOT. params%has_dielectric) .AND. (.NOT. a2a_sgl) .AND. &
                                   (bc == MIXED_PERIODIC_BC .OR. bc == MIXED_BC .OR. &
                                    bc == NEUMANN_BC)
   END FUNCTION ps_implicit_prefers_rspace

! **************************************************************************************************
!> \brief Only an absent DIELECTRIC section (and non-ALLTOALL_SGL FFT) selects the
!>        direct mixed-periodic vacuum solver.
!> \param params Poisson solver parameters
! **************************************************************************************************
   LOGICAL FUNCTION mixed_periodic_vacuum(params)
      TYPE(pw_poisson_parameter_type), INTENT(IN)        :: params

      LOGICAL                                            :: a2a_sgl

      CALL fft_get_config(a2a_sgl=a2a_sgl)
      mixed_periodic_vacuum = (params%ps_implicit_params%boundary_condition == MIXED_PERIODIC_BC) .AND. &
                              (.NOT. params%has_dielectric) .AND. (.NOT. a2a_sgl)
   END FUNCTION mixed_periodic_vacuum

! **************************************************************************************************
!> \brief Only an absent DIELECTRIC section (and non-ALLTOALL_SGL FFT) selects the
!>        direct mixed (Neumann + Dirichlet) vacuum solver.
!> \param params Poisson solver parameters
! **************************************************************************************************
   LOGICAL FUNCTION mixed_vacuum(params)
      TYPE(pw_poisson_parameter_type), INTENT(IN)        :: params

      LOGICAL                                            :: a2a_sgl

      CALL fft_get_config(a2a_sgl=a2a_sgl)
      mixed_vacuum = (params%ps_implicit_params%boundary_condition == MIXED_BC) .AND. &
                     (.NOT. params%has_dielectric) .AND. (.NOT. a2a_sgl)
   END FUNCTION mixed_vacuum

! **************************************************************************************************
!> \brief Collective check returning .TRUE. when vacuum MIXED_BC / NEUMANN_BC with
!>        NEUMANN_DIRECTIONS Z can use the zero-expansion Z-DCT solver on the 1x pw_grid.
!> \param pw_grid original plane-wave grid
!> \param params Poisson solver parameters
! **************************************************************************************************
   LOGICAL FUNCTION ps_implicit_can_use_native_dct_z(pw_grid, params)
      TYPE(pw_grid_type), POINTER, INTENT(IN)            :: pw_grid
      TYPE(pw_poisson_parameter_type), INTENT(IN)        :: params

      INTEGER                                            :: bc, chk, ftype, ip, np
      LOGICAL                                            :: a2a_sgl, local_ok

      ps_implicit_can_use_native_dct_z = .FALSE.
#if !defined(__FFTW3)
      MARK_USED(pw_grid)
      MARK_USED(params)
      RETURN
#else
      CALL fft_get_config(ftype=ftype, a2a_sgl=a2a_sgl)
      IF (ftype /= 3 .OR. a2a_sgl) RETURN
      IF (params%has_dielectric) RETURN
      bc = params%ps_implicit_params%boundary_condition
      IF (bc /= MIXED_BC .AND. bc /= NEUMANN_BC) RETURN
      IF (params%ps_implicit_params%neumann_directions /= neumannZ) RETURN
      IF (.NOT. ASSOCIATED(pw_grid)) RETURN
      np = pw_grid%para%group%num_pe
      local_ok = pw_grid%orthorhombic .AND. &
                 (pw_grid%npts(1) > 0 .AND. pw_grid%npts(2) > 0 .AND. pw_grid%npts(3) > 1) .AND. &
                 (pw_grid%npts_local(3) == pw_grid%npts(3)) .AND. &
                 ALLOCATED(pw_grid%para%bo) .AND. &
                 (pw_grid%para%mode == PW_MODE_LOCAL .OR. pw_grid%para%mode == PW_MODE_DISTRIBUTED) .AND. &
                 (np > 0)
      IF (local_ok) THEN
         DO ip = 0, np - 1
            IF (pw_grid%para%bo(1, 3, ip, 1) /= 1 .OR. &
                pw_grid%para%bo(2, 3, ip, 1) /= pw_grid%npts(3)) THEN
               local_ok = .FALSE.
               EXIT
            END IF
         END DO
      END IF
      IF (local_ok) THEN
         local_ok = (INT(pw_grid%npts(1), KIND=int_8)*INT(pw_grid%npts(2), KIND=int_8) <= &
                     INT(HUGE(0_int_4), KIND=int_8)) .AND. &
                    (INT(pw_grid%npts_local(1), KIND=int_8)*INT(pw_grid%npts_local(2), KIND=int_8)* &
                     INT(pw_grid%npts(3) + 1, KIND=int_8) <= INT(HUGE(0_int_4), KIND=int_8))
      END IF
      chk = MERGE(1, 0, local_ok)
      CALL pw_grid%para%group%min(chk)
      ps_implicit_can_use_native_dct_z = (chk == 1)
#endif
   END FUNCTION ps_implicit_can_use_native_dct_z

! **************************************************************************************************
!> \brief Ensures the persistent C++20 native Z-DCT plan handle for ps_implicit_env.
! **************************************************************************************************
   SUBROUTINE ensure_native_dct_z_plan(pw_grid, ps_implicit_env)
      TYPE(pw_grid_type), POINTER, INTENT(IN)            :: pw_grid
      TYPE(ps_implicit_type), INTENT(INOUT)              :: ps_implicit_env

      INTEGER                                            :: ip, my_pos, np, pstyle, rp
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: p2p
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:)          :: x_cnt, x_start, y_cnt, y_start
      REAL(C_DOUBLE)                                     :: lx, ly, lz

      IF (ps_implicit_env%dct_z_handle >= 0_C_INT) RETURN
      CALL fft_get_config(pstyle=pstyle)
      np = pw_grid%para%group%num_pe
      my_pos = pw_grid%para%group%mepos
      ALLOCATE (p2p(0:np - 1), x_start(0:np - 1), x_cnt(0:np - 1), y_start(0:np - 1), y_cnt(0:np - 1))
      IF (pw_grid%para%mode == PW_MODE_DISTRIBUTED) THEN
         CALL pw_grid%para%group%rank_compare(pw_grid%para%group, p2p)
         DO ip = 0, np - 1
            rp = p2p(ip)
            x_start(ip) = INT(pw_grid%para%bo(1, 1, rp, 1) - 1, KIND=C_INT)
            x_cnt(ip) = INT(pw_grid%para%bo(2, 1, rp, 1) - pw_grid%para%bo(1, 1, rp, 1) + 1, KIND=C_INT)
            y_start(ip) = INT(pw_grid%para%bo(1, 2, rp, 1) - 1, KIND=C_INT)
            y_cnt(ip) = INT(pw_grid%para%bo(2, 2, rp, 1) - pw_grid%para%bo(1, 2, rp, 1) + 1, KIND=C_INT)
         END DO
      ELSE
         x_start(0) = 0_C_INT
         x_cnt(0) = INT(pw_grid%npts(1), KIND=C_INT)
         y_start(0) = 0_C_INT
         y_cnt(0) = INT(pw_grid%npts(2), KIND=C_INT)
      END IF
      lx = REAL(pw_grid%dh(1, 1)*pw_grid%npts(1), KIND=C_DOUBLE)
      ly = REAL(pw_grid%dh(2, 2)*pw_grid%npts(2), KIND=C_DOUBLE)
      lz = REAL(pw_grid%dh(3, 3)*pw_grid%npts(3), KIND=C_DOUBLE)
      ps_implicit_env%dct_z_handle = cp2k_pw_dct_z_plan_ensure( &
                                     INT(pw_grid%npts(1), KIND=C_INT), &
                                     INT(pw_grid%npts(2), KIND=C_INT), &
                                     INT(pw_grid%npts(3), KIND=C_INT), &
                                     INT(np, KIND=C_INT), INT(my_pos, KIND=C_INT), &
                                     x_start, x_cnt, y_start, y_cnt, lx, ly, lz, &
                                     INT(pstyle, KIND=C_INT))
      DEALLOCATE (p2p, x_start, x_cnt, y_start, y_cnt)
      IF (ps_implicit_env%dct_z_handle < 0_C_INT) &
         CPABORT("Failed to create native FFTW_REDFT00 Z-DCT plan")
   END SUBROUTINE ensure_native_dct_z_plan

! **************************************************************************************************
!> \brief Applies scale * \Delta_{DCT-Z}^{-1} directly on the original 1x pw_grid.
! **************************************************************************************************
   SUBROUTINE apply_inv_laplace_dct_z(pw_pool, ps_implicit_env, pw_in, pw_out, scale, v_nyq)
      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(ps_implicit_type), INTENT(INOUT)              :: ps_implicit_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: pw_in
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: pw_out
      REAL(dp), INTENT(IN)                               :: scale
      REAL(dp), CONTIGUOUS, DIMENSION(:), INTENT(OUT), &
         OPTIONAL, TARGET                                :: v_nyq

      CHARACTER(LEN=*), PARAMETER :: routineN = 'apply_inv_laplace_dct_z'

      INTEGER                                            :: handle, np
      INTEGER(C_INT)                                     :: rc
      INTEGER(C_INT64_T)                                 :: r_len, s_len
      INTEGER(C_INT), DIMENSION(:), POINTER              :: rc_f, rd_f, sc_f, sd_f
      REAL(C_DOUBLE), DIMENSION(:), POINTER              :: rbuf_f, sbuf_f
      TYPE(C_PTR)                                        :: in_ptr, nyq_ptr, out_ptr, rbuf_p, &
                                                            rc_p, rd_p, sbuf_p, sc_p, sd_p
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      CALL timeset(routineN, handle)

      pw_grid => pw_pool%pw_grid
      CALL ensure_native_dct_z_plan(pw_grid, ps_implicit_env)
      np = pw_grid%para%group%num_pe

      rc = cp2k_pw_dct_z_get_mpi_bufs(ps_implicit_env%dct_z_handle, &
                                      sbuf_p, s_len, rbuf_p, r_len, sc_p, sd_p, rc_p, rd_p)
      IF (rc /= 0_C_INT) CPABORT("cp2k_pw_dct_z_get_mpi_bufs failed")

      CPASSERT(IS_CONTIGUOUS(pw_in%array))
      CPASSERT(IS_CONTIGUOUS(pw_out%array))
      IF (SIZE(pw_in%array) > 0) THEN
         in_ptr = C_LOC(pw_in%array)
      ELSE
         in_ptr = C_NULL_PTR
      END IF
      IF (SIZE(pw_out%array) > 0) THEN
         out_ptr = C_LOC(pw_out%array)
      ELSE
         out_ptr = C_NULL_PTR
      END IF
      nyq_ptr = C_NULL_PTR
      IF (PRESENT(v_nyq)) THEN
         IF (SIZE(v_nyq) > 0) nyq_ptr = C_LOC(v_nyq)
      END IF

      CALL cp2k_pw_dct_z_stage1_fw(ps_implicit_env%dct_z_handle, in_ptr)

      IF (np > 1) THEN
         CALL C_F_POINTER(sbuf_p, sbuf_f, [s_len])
         CALL C_F_POINTER(rbuf_p, rbuf_f, [r_len])
         CALL C_F_POINTER(sc_p, sc_f, [np])
         CALL C_F_POINTER(sd_p, sd_f, [np])
         CALL C_F_POINTER(rc_p, rc_f, [np])
         CALL C_F_POINTER(rd_p, rd_f, [np])
         CALL pw_grid%para%group%alltoall(sbuf_f, sc_f, sd_f, rbuf_f, rc_f, rd_f)
      END IF

      CALL cp2k_pw_dct_z_stage2_xy_solve(ps_implicit_env%dct_z_handle, REAL(scale, KIND=C_DOUBLE))

      IF (np > 1) THEN
         CALL pw_grid%para%group%alltoall(rbuf_f, rc_f, rd_f, sbuf_f, sc_f, sd_f)
      END IF

      CALL cp2k_pw_dct_z_stage3_bw(ps_implicit_env%dct_z_handle, out_ptr, nyq_ptr)

      CALL timestop(handle)
   END SUBROUTINE apply_inv_laplace_dct_z

! **************************************************************************************************
!> \brief Adds top-boundary z = nz (Nyquist plane) contribution of B * v into Bxv.
! **************************************************************************************************
   SUBROUTINE apply_B_top_nyq(ps_implicit_env, v_nyq, Bxv)
      TYPE(ps_implicit_type), INTENT(IN)                 :: ps_implicit_env
      REAL(dp), DIMENSION(:), INTENT(IN)                 :: v_nyq
      REAL(dp), DIMENSION(:), INTENT(INOUT)              :: Bxv

      INTEGER                                            :: it, n_tiles_tot
      INTEGER(KIND=int_8)                                :: k
      REAL(dp)                                           :: acc

      IF (.NOT. ALLOCATED(ps_implicit_env%B_top_ptr)) RETURN
      IF (SIZE(v_nyq) == 0) RETURN
      n_tiles_tot = SIZE(Bxv)
      DO it = 1, n_tiles_tot
         acc = 0.0_dp
         DO k = ps_implicit_env%B_top_ptr(it), ps_implicit_env%B_top_ptr(it + 1) - 1_int_8
            acc = acc + ps_implicit_env%B_top_vals(k)*v_nyq(ps_implicit_env%B_top_idx(k))
         END DO
         Bxv(it) = Bxv(it) + acc
      END DO
   END SUBROUTINE apply_B_top_nyq

! **************************************************************************************************
!> \brief Z-quadrature weighted dot product matching dct.F 2*nz expansion (weights 1, 2..2 + 1*nyq).
! **************************************************************************************************
   FUNCTION dct_z_weighted_dot(arr_a, arr_b, lb3_g, ub3_g, b_nyq) RESULT(res)
      REAL(dp), DIMENSION(:, :, :), INTENT(IN)           :: arr_a, arr_b
      INTEGER, INTENT(IN)                                :: lb3_g, ub3_g
      REAL(dp), DIMENSION(:), INTENT(IN), OPTIONAL       :: b_nyq
      REAL(dp)                                           :: res

      INTEGER                                            :: i1, i2, i3, idx, n1, n2, n3
      REAL(dp)                                           :: nyq_sum, plane_sum, total_sum, wz
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: z_sums

      n1 = SIZE(arr_a, 1)
      n2 = SIZE(arr_a, 2)
      n3 = SIZE(arr_a, 3)
      res = 0.0_dp
      IF (n1 == 0 .OR. n2 == 0 .OR. n3 == 0) RETURN
      ALLOCATE (z_sums(n3))
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(arr_a, arr_b, z_sums, n1, n2, n3, lb3_g) &
!$OMP             PRIVATE(i1, i2, i3, plane_sum, wz) SCHEDULE(STATIC)
      DO i3 = 1, n3
         IF (lb3_g + i3 - 1 == lb3_g) THEN
            wz = 1.0_dp
         ELSE
            wz = 2.0_dp
         END IF
         plane_sum = 0.0_dp
         DO i2 = 1, n2
            DO i1 = 1, n1
               plane_sum = plane_sum + arr_a(i1, i2, i3)*arr_b(i1, i2, i3)
            END DO
         END DO
         z_sums(i3) = wz*plane_sum
      END DO
!$OMP END PARALLEL DO
      total_sum = accurate_sum(z_sums)
      IF (PRESENT(b_nyq)) THEN
         IF (SIZE(b_nyq) == n1*n2 .AND. lb3_g + n3 - 1 == ub3_g) THEN
            nyq_sum = 0.0_dp
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(arr_a, b_nyq, n1, n2, n3) &
!$OMP             PRIVATE(i1, i2, idx) REDUCTION(+:nyq_sum) IF(n1*n2 >= 4096) SCHEDULE(STATIC)
            DO i2 = 1, n2
               DO i1 = 1, n1
                  idx = i1 + (i2 - 1)*n1
                  nyq_sum = nyq_sum + arr_a(i1, i2, n3)*b_nyq(idx)
               END DO
            END DO
!$OMP END PARALLEL DO
            total_sum = total_sum + nyq_sum
         END IF
      END IF
      DEALLOCATE (z_sums)
      res = total_sum
   END FUNCTION dct_z_weighted_dot

! **************************************************************************************************
!> \brief Z-quadrature weighted sum of arr matching dct.F 2*nz expansion (weights 1, 2..2, 3).
! **************************************************************************************************
   FUNCTION dct_z_weighted_sum(arr, lb3_g, ub3_g) RESULT(res)
      REAL(dp), DIMENSION(:, :, :), INTENT(IN)           :: arr
      INTEGER, INTENT(IN)                                :: lb3_g, ub3_g
      REAL(dp)                                           :: res

      INTEGER                                            :: i1, i2, i3, n1, n2, n3
      REAL(dp)                                           :: plane_sum, total_sum, wz
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: z_sums

      n1 = SIZE(arr, 1)
      n2 = SIZE(arr, 2)
      n3 = SIZE(arr, 3)
      res = 0.0_dp
      IF (n1 == 0 .OR. n2 == 0 .OR. n3 == 0) RETURN
      ALLOCATE (z_sums(n3))
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(arr, z_sums, n1, n2, n3, lb3_g, ub3_g) &
!$OMP             PRIVATE(i1, i2, i3, plane_sum, wz) SCHEDULE(STATIC)
      DO i3 = 1, n3
         IF (lb3_g + i3 - 1 == lb3_g) THEN
            wz = 1.0_dp
         ELSE IF (lb3_g + i3 - 1 == ub3_g) THEN
            wz = 3.0_dp
         ELSE
            wz = 2.0_dp
         END IF
         plane_sum = 0.0_dp
         DO i2 = 1, n2
            DO i1 = 1, n1
               plane_sum = plane_sum + arr(i1, i2, i3)
            END DO
         END DO
         z_sums(i3) = wz*plane_sum
      END DO
!$OMP END PARALLEL DO
      total_sum = accurate_sum(z_sums)
      DEALLOCATE (z_sums)
      res = total_sum
   END FUNCTION dct_z_weighted_sum

! **************************************************************************************************
!> \brief Returns .TRUE. when MIXED_PERIODIC_BC vacuum can be solved directly from G-space density
!>        without an inverse FFT to real-space rhor.
!> \param poisson_env Poisson environment
!> \param density_g G-space density
! **************************************************************************************************
   LOGICAL FUNCTION ps_implicit_can_solve_mixed_periodic_g(poisson_env, density_g)
      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_c1d_gs_type), INTENT(IN)                   :: density_g

      TYPE(pw_grid_type), POINTER                        :: pw_grid

      ps_implicit_can_solve_mixed_periodic_g = .FALSE.
      IF (.NOT. mixed_periodic_vacuum(poisson_env%parameters)) RETURN
      IF (.NOT. ASSOCIATED(poisson_env%implicit_env)) RETURN
      IF (.NOT. poisson_env%implicit_env%has_g_conj) RETURN
      pw_grid => poisson_env%pw_pools(poisson_env%pw_level)%pool%pw_grid
      ps_implicit_can_solve_mixed_periodic_g = pw_grid%orthorhombic .AND. &
                                               (.NOT. pw_grid%spherical) .AND. &
                                               (pw_grid%grid_span == FULLSPACE) .AND. &
                                               pw_grid_compare(pw_grid, density_g%pw_grid)
   END FUNCTION ps_implicit_can_solve_mixed_periodic_g

! **************************************************************************************************
!> \brief Builds local conjugate partner index map (-k mod npts) for FULLSPACE G-space grids.
!> \param pw_grid plane-wave grid
!> \param g_conj_idx output local conjugate index per local G-vector
!> \param has_g_conj .TRUE. iff every rank holds all conjugate partners locally
! **************************************************************************************************
   SUBROUTINE build_g_conj_map(pw_grid, g_conj_idx, has_g_conj)
      TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
      INTEGER, ALLOCATABLE, DIMENSION(:), INTENT(OUT)    :: g_conj_idx
      LOGICAL, INTENT(OUT)                               :: has_g_conj

      INTEGER                                            :: ig, iy, iyc, iz, izc, jc, local_ok, &
                                                            lx, lxc, n_local_rays, ng, nx, ny, nz, &
                                                            rid, ridc
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: ray_id
      INTEGER, ALLOCATABLE, DIMENSION(:, :)              :: ray_gidx

      has_g_conj = .FALSE.
      IF (.NOT. (pw_grid%orthorhombic .AND. (.NOT. pw_grid%spherical) .AND. &
                 (pw_grid%grid_span == FULLSPACE))) RETURN

      nx = pw_grid%npts(1)
      ny = pw_grid%npts(2)
      nz = pw_grid%npts(3)
      ng = SIZE(pw_grid%gsq)
      ALLOCATE (g_conj_idx(ng))
      ALLOCATE (ray_id(0:ny*nz - 1))
      ray_id = 0

      n_local_rays = 0
      DO ig = 1, ng
         iy = MODULO(pw_grid%g_hat(2, ig), ny)
         iz = MODULO(pw_grid%g_hat(3, ig), nz)
         IF (ray_id(iz*ny + iy) == 0) THEN
            n_local_rays = n_local_rays + 1
            ray_id(iz*ny + iy) = n_local_rays
         END IF
      END DO

      ALLOCATE (ray_gidx(0:nx - 1, n_local_rays))
      ray_gidx = 0
      DO ig = 1, ng
         lx = MODULO(pw_grid%g_hat(1, ig), nx)
         iy = MODULO(pw_grid%g_hat(2, ig), ny)
         iz = MODULO(pw_grid%g_hat(3, ig), nz)
         rid = ray_id(iz*ny + iy)
         ray_gidx(lx, rid) = ig
      END DO

      local_ok = 1
      DO ig = 1, ng
         lxc = MODULO(-pw_grid%g_hat(1, ig), nx)
         iyc = MODULO(-pw_grid%g_hat(2, ig), ny)
         izc = MODULO(-pw_grid%g_hat(3, ig), nz)
         ridc = ray_id(izc*ny + iyc)
         IF (ridc == 0) THEN
            local_ok = 0
            EXIT
         END IF
         jc = ray_gidx(lxc, ridc)
         IF (jc == 0) THEN
            local_ok = 0
            EXIT
         END IF
         g_conj_idx(ig) = jc
      END DO

      CALL pw_grid%para%group%min(local_ok)
      IF (local_ok == 1) THEN
         has_g_conj = .TRUE.
      ELSE
         DEALLOCATE (g_conj_idx)
      END IF
      DEALLOCATE (ray_id, ray_gidx)
   END SUBROUTINE build_g_conj_map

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
   SUBROUTINE ps_implicit_create(pw_pool, poisson_params, dct_pw_grid, green, ps_implicit_env, &
                                 use_native_z)

      TYPE(pw_pool_type), INTENT(IN), POINTER            :: pw_pool
      TYPE(pw_poisson_parameter_type), INTENT(INOUT)     :: poisson_params
      TYPE(pw_grid_type), INTENT(IN), POINTER            :: dct_pw_grid
      TYPE(greens_fn_type), INTENT(IN), POINTER          :: green
      TYPE(ps_implicit_type), INTENT(INOUT), POINTER     :: ps_implicit_env
      LOGICAL, INTENT(IN), OPTIONAL                      :: use_native_z

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_create'

      INTEGER :: boundary_condition, handle, j, &
                 n_contacts, neumann_directions
      LOGICAL                                            :: is_native_z, is_vacuum
      TYPE(pw_pool_type), POINTER                        :: pw_pool_xpndd

      CALL timeset(routineN, handle)

      CALL cite_reference(BaniHashemian2016)

      IF (.NOT. ASSOCIATED(ps_implicit_env)) THEN
         ALLOCATE (ps_implicit_env)

         ps_implicit_env%do_dbc_cube = poisson_params%dbc_params%do_dbc_cube
         boundary_condition = poisson_params%ps_implicit_params%boundary_condition
         neumann_directions = poisson_params%ps_implicit_params%neumann_directions
         is_vacuum = mixed_periodic_vacuum(poisson_params) .OR. mixed_vacuum(poisson_params)
         IF (PRESENT(use_native_z)) THEN
            is_native_z = use_native_z
         ELSE
            is_native_z = ps_implicit_can_use_native_dct_z(pw_pool%pw_grid, poisson_params)
         END IF
         ps_implicit_env%use_native_dct_z = is_native_z

! create dielectric
         NULLIFY (ps_implicit_env%dielectric)
         SELECT CASE (boundary_condition)
         CASE (PERIODIC_BC, MIXED_PERIODIC_BC)
            CALL dielectric_create(ps_implicit_env%dielectric, pw_pool, poisson_params%dielectric_params, &
                                   need_derivatives=.NOT. is_vacuum, need_eps=.NOT. is_vacuum)
         CASE (NEUMANN_BC, MIXED_BC)
            IF (is_native_z) THEN
               CALL dielectric_create(ps_implicit_env%dielectric, pw_pool, poisson_params%dielectric_params, &
                                      need_derivatives=.FALSE., need_eps=.FALSE.)
            ELSE
               CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)
               CALL dielectric_create(ps_implicit_env%dielectric, pw_pool_xpndd, poisson_params%dielectric_params, &
                                      need_derivatives=.NOT. is_vacuum, need_eps=.NOT. is_vacuum)
               CALL pw_pool_release(pw_pool_xpndd)
            END IF
         END SELECT

! initial guess
         NULLIFY (ps_implicit_env%initial_guess)

! v_eps (not needed in direct vacuum solver; forces/potentials treat unallocated v_eps as zero)
         NULLIFY (ps_implicit_env%v_eps)
         IF (.NOT. is_vacuum .AND. .NOT. is_native_z) THEN
            ALLOCATE (ps_implicit_env%v_eps)
            CALL pw_pool%create_pw(ps_implicit_env%v_eps)
            CALL pw_zero(ps_implicit_env%v_eps)
         END IF

! constraint charge (allocated lazily on cube/getter request in direct vacuum solver)
         NULLIFY (ps_implicit_env%cstr_charge)
         ps_implicit_env%cstr_charge_valid = .TRUE.
         IF (.NOT. is_vacuum .AND. .NOT. is_native_z) THEN
            SELECT CASE (boundary_condition)
            CASE (MIXED_PERIODIC_BC)
               ALLOCATE (ps_implicit_env%cstr_charge)
               CALL pw_pool%create_pw(ps_implicit_env%cstr_charge)
               CALL pw_zero(ps_implicit_env%cstr_charge)
            CASE (MIXED_BC)
               CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)
               ALLOCATE (ps_implicit_env%cstr_charge)
               CALL pw_pool_xpndd%create_pw(ps_implicit_env%cstr_charge)
               CALL pw_zero(ps_implicit_env%cstr_charge)
               CALL pw_pool_release(pw_pool_xpndd)
            END SELECT
         END IF

! initialize energies
         ps_implicit_env%ehartree = 0.0_dp
         ps_implicit_env%electric_enthalpy = 0.0_dp
! times called
         ps_implicit_env%times_called = 0

! dct env (deferred in native Z-DCT mode until lazy cstr_charge cube export if ever requested)
         IF ((boundary_condition == MIXED_BC .OR. boundary_condition == NEUMANN_BC) .AND. &
             (.NOT. is_native_z)) THEN
            CALL dct_type_init(pw_pool%pw_grid, neumann_directions, ps_implicit_env%dct_env)
         END IF
         IF (is_native_z) THEN
            CALL ensure_native_dct_z_plan(pw_pool%pw_grid, ps_implicit_env)
         END IF

! prepare dirichlet bc
         CALL dirichlet_boundary_region_setup(pw_pool, poisson_params, ps_implicit_env%contacts)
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
      LOGICAL                                            :: reached_max_iter, reached_tol, &
                                                            use_zero_initial_guess
      REAL(dp)                                           :: nabs_error, omega, pres_error, tol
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

      tol = poisson_env%parameters%ps_implicit_params%tol
      omega = poisson_env%parameters%ps_implicit_params%omega
      max_iter = poisson_env%parameters%ps_implicit_params%max_iter
      use_zero_initial_guess = poisson_env%parameters%ps_implicit_params%zero_initial_guess
      times_called = ps_implicit_env%times_called

! check if this is the first scf iteration
      IF (times_called == 0) CALL ps_implicit_initial_guess_create(ps_implicit_env, pw_pool)

      CALL pw_pool%create_pw(g)
      CALL pw_pool%create_pw(v_old)
      CALL pw_pool%create_pw(res_old)
      CALL pw_pool%create_pw(res_new)
      CALL pw_pool%create_pw(QAinvxres)
      CALL pw_pool%create_pw(PxQAinvxres)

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
         CALL pw_copy(QAinvxres, v_new)
         CALL pw_axpy(v_old, v_new)

! res_new = res_old - \omega * ( \Delta(QAinvxres_old) + P(QAinvxres_old) )
!         = (1 - \omega) * res_old - \omega * PxQAinvxres
         CALL apply_P_operator(pw_pool, dielectric, QAinvxres, PxQAinvxres)
         CALL pw_copy(PxQAinvxres, res_new)
         CALL pw_scale(res_new, -1.0_dp)
         CALL pw_axpy(res_old, res_new, 1.0_dp - omega)

! compute the error
         CALL ps_implicit_compute_error_fft(pw_pool, green, res_new, v_old, v_new, QAinvxres, &
                                            pres_error, nabs_error)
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
         IF (pres_error > large_error) &
            CPABORT("Poisson solver did not converge.")
         ps_implicit_env%times_called = ps_implicit_env%times_called + 1
         IF (reached_max_iter .OR. reached_tol) EXIT

! v_old = v_new, res_old = res_new
         CALL pw_copy(v_new, v_old)
         CALL pw_copy(res_new, res_old)

      END DO
      CALL ps_implicit_print_convergence_msg(iter, max_iter, outp_unit)

      IF ((times_called /= 0) .AND. (.NOT. use_zero_initial_guess)) &
         CALL pw_copy(v_new, ps_implicit_env%initial_guess)

      IF (PRESENT(ehartree)) ehartree = ps_implicit_env%ehartree
! compute the extra contribution to the Hamiltonian due to the presence of dielectric
      BLOCK
         TYPE(pw_r3d_rs_type) :: v_eps
         v_eps%pw_grid => ps_implicit_env%v_eps%pw_grid
         v_eps%array => ps_implicit_env%v_eps%array
         CALL ps_implicit_compute_veps(pw_pool, dielectric, v_new, v_eps)
      END BLOCK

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
      LOGICAL                                            :: reached_max_iter, reached_tol, &
                                                            use_zero_initial_guess
      REAL(dp)                                           :: nabs_error, omega, pres_error, tol, &
                                                            vol_scfac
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

      IF (ps_implicit_env%use_native_dct_z) THEN
         ps_implicit_env%nxy_local = pw_pool%pw_grid%npts_local(1)*pw_pool%pw_grid%npts_local(2)
         IF (.NOT. ALLOCATED(ps_implicit_env%v_nyq_work)) THEN
            ALLOCATE (ps_implicit_env%v_nyq_work(MAX(1, ps_implicit_env%nxy_local)))
         END IF
         CALL apply_inv_laplace_dct_z(pw_pool, ps_implicit_env, density, v_new, fourpi, &
                                      ps_implicit_env%v_nyq_work)
         IF (PRESENT(ehartree)) THEN
            ehartree = 0.25_dp*pw_pool%pw_grid%dvol* &
                       dct_z_weighted_dot(density%array, v_new%array, &
                                          pw_pool%pw_grid%bounds(1, 3), &
                                          pw_pool%pw_grid%bounds(2, 3), &
                                          ps_implicit_env%v_nyq_work)
            CALL pw_pool%pw_grid%para%group%sum(ehartree)
            ps_implicit_env%ehartree = ehartree
         END IF
         ps_implicit_env%times_called = ps_implicit_env%times_called + 1
         CALL timestop(handle)
         RETURN
      END IF

      tol = poisson_env%parameters%ps_implicit_params%tol
      omega = poisson_env%parameters%ps_implicit_params%omega
      max_iter = poisson_env%parameters%ps_implicit_params%max_iter
      use_zero_initial_guess = poisson_env%parameters%ps_implicit_params%zero_initial_guess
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
         CALL pw_copy(QAinvxres, v_new_xpndd)
         CALL pw_axpy(v_old, v_new_xpndd)

! res_new = res_old - \omega * ( \Delta(QAinvxres_old) + P(QAinvxres_old) )
!         = (1 - \omega) * res_old - \omega * PxQAinvxres
         CALL apply_P_operator(pw_pool_xpndd, dielectric, QAinvxres, PxQAinvxres)
         CALL pw_copy(PxQAinvxres, res_new)
         CALL pw_scale(res_new, -1.0_dp)
         CALL pw_axpy(res_old, res_new, 1.0_dp - omega)

! compute the error
         CALL ps_implicit_compute_error_dct(pw_pool_xpndd, green, res_new, v_old, v_new_xpndd, QAinvxres, &
                                            pres_error, nabs_error)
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
         IF (pres_error > large_error) &
            CPABORT("Poisson solver did not converge.")
         ps_implicit_env%times_called = ps_implicit_env%times_called + 1
         IF (reached_max_iter .OR. reached_tol) EXIT

! v_old = v_new, res_old = res_new
         CALL pw_copy(v_new_xpndd, v_old)
         CALL pw_copy(res_new, res_old)

      END DO
      CALL ps_implicit_print_convergence_msg(iter, max_iter, outp_unit)

      CALL pw_shrink(neumann_directions, dct_env%dests_shrink, dct_env%srcs_shrink, &
                     dct_env%bounds_local_shftd, v_new_xpndd, v_new)

      IF ((times_called /= 0) .AND. (.NOT. use_zero_initial_guess)) &
         CALL pw_copy(v_new_xpndd, ps_implicit_env%initial_guess)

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
   SUBROUTINE implicit_poisson_solver_mixed_periodic(poisson_env, density, v_new, electric_enthalpy, &
                                                     density_g)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: density
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_new
      REAL(dp), INTENT(OUT), OPTIONAL                    :: electric_enthalpy
      TYPE(pw_c1d_gs_type), INTENT(IN), OPTIONAL         :: density_g

      CHARACTER(LEN=*), PARAMETER :: routineN = 'implicit_poisson_solver_mixed_periodic'

      INTEGER :: data_size, handle, iter, j, lb1, lb2, lb3, max_iter, n_contacts, n_tiles_tot, ng, &
         ngpts_local, nt, nt_tot, outp_unit, times_called, ub1, ub2, ub3
      INTEGER(KIND=int_8)                                :: ngpts
      INTEGER, DIMENSION(2, 3)                           :: bounds_local
      INTEGER, DIMENSION(3)                              :: npts_local
      LOGICAL                                            :: reached_max_iter, reached_tol, &
                                                            use_zero_initial_guess
      REAL(dp)                                           :: Axvbar_avg, ehartree, eta, g_avg, &
                                                            gminusAxvbar_avg, nabs_error, omega, &
                                                            pres_error, tol
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxv_bar, Bxv_new, lambda0, lambda_new, &
                                                            lambda_newNeta, lambda_old, QSxlambda, &
                                                            v_D, w
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)             :: QS, Rinv
      REAL(dp), ALLOCATABLE, DIMENSION(:, :, :), TARGET  :: Btxlambda_new3D, Btxlambda_old3D
      REAL(dp), CONTIGUOUS, DIMENSION(:), POINTER        :: Btxlambda_new, Btxlambda_old, v_new1D
      TYPE(dielectric_type), POINTER                     :: dielectric
      TYPE(greens_fn_type), POINTER                      :: green
      TYPE(ps_implicit_type), POINTER                    :: ps_implicit_env
      TYPE(pw_grid_type), POINTER                        :: pw_grid
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      TYPE(pw_r3d_rs_type)                               :: Axvbar, g, PxQAinvxres, QAinvxres, &
                                                            res_new, res_old, v_old

      CALL timeset(routineN, handle)

      IF (mixed_periodic_vacuum(poisson_env%parameters)) THEN
         CALL solve_mixed_periodic_vacuum(poisson_env, v_new, density=density, &
                                          electric_enthalpy=electric_enthalpy, &
                                          density_g=density_g)
         CALL timestop(handle)
         RETURN
      END IF

      pw_pool => poisson_env%pw_pools(poisson_env%pw_level)%pool
      pw_grid => pw_pool%pw_grid
      dielectric => poisson_env%implicit_env%dielectric
      green => poisson_env%green_fft
      ps_implicit_env => poisson_env%implicit_env

      ngpts_local = pw_grid%ngpts_local
      ngpts = pw_grid%ngpts
      npts_local = pw_grid%npts_local
      bounds_local = pw_grid%bounds_local
      tol = poisson_env%parameters%ps_implicit_params%tol
      omega = poisson_env%parameters%ps_implicit_params%omega
      max_iter = poisson_env%parameters%ps_implicit_params%max_iter
      use_zero_initial_guess = poisson_env%parameters%ps_implicit_params%zero_initial_guess
      times_called = ps_implicit_env%times_called

      n_contacts = SIZE(ps_implicit_env%contacts)
      n_tiles_tot = 0
      DO j = 1, n_contacts
         n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
      END DO

      IF (pw_grid%para%blocked) THEN
         data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
      ELSE IF (pw_grid%para%ray_distribution) THEN
         data_size = ps_implicit_checked_int32(INT(ngpts_local, KIND=int_8))
      ELSE ! parallel run with np = 1
         data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
      END IF

! check if this is the first scf iteration
      IF (times_called == 0) CALL ps_implicit_initial_guess_create(ps_implicit_env, pw_pool)

      ALLOCATE (QS(n_tiles_tot, n_tiles_tot))
      ALLOCATE (Rinv(n_tiles_tot + 1, n_tiles_tot + 1))

      QS(:, :) = ps_implicit_env%QS
      Rinv(:, :) = ps_implicit_env%Rinv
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

      CALL pw_pool%create_pw(g)
      CALL pw_pool%create_pw(v_old)
      CALL pw_pool%create_pw(res_old)
      CALL pw_pool%create_pw(res_new)
      CALL pw_pool%create_pw(QAinvxres)
      CALL pw_pool%create_pw(PxQAinvxres)
      CALL pw_pool%create_pw(Axvbar)

      ! idx_1dto3d is generated in Fortran storage order; these views use that same order.
      IF (data_size /= 0) THEN
         Btxlambda_old(1:data_size) => Btxlambda_old3D
         Btxlambda_new(1:data_size) => Btxlambda_new3D
         v_new1D(1:data_size) => v_new%array
      END IF

      IF (use_zero_initial_guess) THEN
         CALL pw_zero(v_old)
         lambda0 = 0.0_dp
      ELSE
         CALL pw_copy(ps_implicit_env%initial_guess, v_old)
         lambda0(:) = ps_implicit_env%initial_lambda
      END IF

      g%array = fourpi*density%array/dielectric%eps%array
      g_avg = accurate_sum(g%array)/ngpts

      lambda_old(:) = lambda0

! res_old = g - \Delta(v_old) - P(v_old) - B^t * \lambda_old
      CALL apply_poisson_operator_fft(pw_pool, green, dielectric, v_old, res_old)
      CALL pw_scale(res_old, -1.0_dp)
      CALL pw_axpy(g, res_old)
      IF (data_size /= 0) THEN
         CALL DGEMV('N', data_size, n_tiles_tot, 1.0_dp, ps_implicit_env%Bt, data_size, &
                    lambda_old, 1, 0.0_dp, Btxlambda_old, 1)
      END IF
      res_old%array = res_old%array - Btxlambda_old3D

! evaluate \Delta^-1(res_old)
      CALL apply_inv_laplace_operator_fft(pw_pool, green, res_old, QAinvxres)

      iter = 1
      DO

! v_new (v_bar) = v_old + \omega * QAinvxres_old
         CALL pw_scale(QAinvxres, omega)
         CALL pw_copy(QAinvxres, v_new)
         CALL pw_axpy(v_old, v_new)

! evaluate 1^t * (g - \Delta(\bar{v}) - P(\bar{v}))
!        = 1^t * (g - P(\bar{v}))
         CALL apply_P_operator(pw_pool, dielectric, v_new, Axvbar)
         Axvbar_avg = accurate_sum(Axvbar%array)/ngpts
         gminusAxvbar_avg = g_avg - Axvbar_avg
         CALL pw_grid%para%group%sum(gminusAxvbar_avg)

! evaluate Q_S * \lambda + v_D - B * \bar{v}
         CALL DGEMV('N', n_tiles_tot, n_tiles_tot, 1.0_dp, QS, n_tiles_tot, lambda_old, 1, 0.0_dp, QSxlambda, 1)
         IF (data_size /= 0) THEN
            CALL DGEMV('N', n_tiles_tot, data_size, 1.0_dp, ps_implicit_env%B, n_tiles_tot, &
                       v_new1D, 1, 0.0_dp, Bxv_bar, 1)
         ELSE
            Bxv_bar = 0.0_dp
         END IF
         CALL pw_grid%para%group%sum(Bxv_bar)
! solve R [\lambda; \eta] = [Q_S * \lambda + v_D - B * \bar{v}; 1^t * (g - \Delta(\bar{v}) - P(\bar{v}))]
         w = 0.0_dp
         w(:) = [QSxlambda + v_D - Bxv_bar, gminusAxvbar_avg]
         CALL DGEMV('N', n_tiles_tot + 1, n_tiles_tot + 1, 1.0_dp, Rinv, n_tiles_tot + 1, w, 1, 0.0_dp, lambda_newNeta, 1)
         lambda_new(:) = lambda_newNeta(1:n_tiles_tot)
         eta = lambda_newNeta(n_tiles_tot + 1)

! v_new = v_bar + 1 * \eta
         v_new%array = v_new%array + eta/ngpts

! evaluate B^t * \lambda_new
         IF (data_size /= 0) THEN
            CALL DGEMV('N', data_size, n_tiles_tot, 1.0_dp, ps_implicit_env%Bt, data_size, &
                       lambda_new, 1, 0.0_dp, Btxlambda_new, 1)
         END IF

! res_new = res_old - \omega * ( \Delta(QAinvxres_old) + P(QAinvxres_old) ) - B^t * ( \lambda_new - \lambda_old )
!         = (1 - \omega) * res_old - \omega * P(QAinvxres_old) - B^t * ( \lambda_new - \lambda_old )
         CALL pw_zero(res_new)
         CALL apply_P_operator(pw_pool, dielectric, QAinvxres, PxQAinvxres)
         CALL pw_axpy(PxQAinvxres, res_new, -1.0_dp)
         CALL pw_axpy(res_old, res_new, 1.0_dp - omega)
         res_new%array = res_new%array + Btxlambda_old3D - Btxlambda_new3D

! compute the error
         CALL ps_implicit_compute_error_fft(pw_pool, green, res_new, v_old, v_new, QAinvxres, &
                                            pres_error, nabs_error)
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
            IF (data_size /= 0) THEN
               CALL DGEMV('N', n_tiles_tot, data_size, 1.0_dp, ps_implicit_env%B, n_tiles_tot, &
                          v_new1D, 1, 0.0_dp, Bxv_new, 1)
            ELSE
               Bxv_new = 0.0_dp
            END IF
            CALL pw_grid%para%group%sum(Bxv_new)
            IF (outp_unit > 0) THEN
               WRITE (outp_unit, '(T3,A,A)') "======== verbose ", REPEAT('=', 61)
               WRITE (outp_unit, '(T20,A)') "Drgn       tile      vhartree      lambda "
               WRITE (outp_unit, '(T19,A)') REPEAT('-', 46)
               nt_tot = 1
               DO ng = 1, n_contacts
                  DO nt = 1, ps_implicit_env%contacts(ng)%dirichlet_bc%n_tiles
                     WRITE (outp_unit, '(T17,I6,5X,I6,3X,E13.4,E13.4)') ng, nt, Bxv_new(nt_tot), lambda_new(nt_tot)
                     nt_tot = nt_tot + 1
                  END DO
               END DO
               WRITE (outp_unit, '(T3,A)') REPEAT('=', 78)
            END IF
         END IF

! check the convergence
         iter = iter + 1
         reached_max_iter = iter > max_iter
         reached_tol = pres_error <= tol
         ps_implicit_env%times_called = ps_implicit_env%times_called + 1
         IF (pres_error > large_error) &
            CPABORT("Poisson solver did not converge.")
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
      ps_implicit_env%cstr_charge_valid = .TRUE.
      IF (PRESENT(electric_enthalpy)) electric_enthalpy = ps_implicit_env%electric_enthalpy
! compute the extra contribution to the Hamiltonian due to the presence of dielectric
      BLOCK
         TYPE(pw_r3d_rs_type) :: tmp
         tmp%pw_grid => ps_implicit_env%v_eps%pw_grid
         tmp%array => ps_implicit_env%v_eps%array
         CALL ps_implicit_compute_veps(pw_pool, dielectric, v_new, tmp)
      END BLOCK

      CALL pw_pool%give_back_pw(g)
      CALL pw_pool%give_back_pw(v_old)
      CALL pw_pool%give_back_pw(res_old)
      CALL pw_pool%give_back_pw(res_new)
      CALL pw_pool%give_back_pw(QAinvxres)
      CALL pw_pool%give_back_pw(PxQAinvxres)
      CALL pw_pool%give_back_pw(Axvbar)

      CALL timestop(handle)

   END SUBROUTINE implicit_poisson_solver_mixed_periodic

! **************************************************************************************************
!> \brief  Direct mixed-periodic (periodic + Dirichlet) solver in vacuum (eps = 1, no polarization)
!> \param poisson_env poisson environment
!> \param density electron density in real space
!> \param v_new electrostatic potential
!> \param electric_enthalpy electric enthalpy
!> \param density_g optional electron density in G space (used on orthorhombic NS-FULLSPACE to
!>                  skip the redundant density_r -> G forward FFT)
!> \note   With P = 0 the constrained system  \Delta v + B^t \lambda = 4 \pi \rho,  B v = v_D,
!>         1^t (4 \pi \rho - B^t \lambda) = 0  is solved exactly in one step:
!>           v_free = \Delta^-1 (4 \pi \rho)
!>           [\lambda; \eta] = R^-1 [v_D - B v_free; 1^t 4 \pi \rho / ngpts]
!>           v = v_free - (\Delta^-1 B^t) \lambda + \eta / ngpts
!>         This is the fixed point of the iteration in implicit_poisson_solver_mixed_periodic.
   SUBROUTINE implicit_poisson_solver_mixed_periodic_g(poisson_env, density_g, v_new, &
                                                       electric_enthalpy)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_c1d_gs_type), INTENT(IN)                   :: density_g
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_new
      REAL(dp), INTENT(OUT), OPTIONAL                    :: electric_enthalpy

      CALL solve_mixed_periodic_vacuum(poisson_env, v_new, electric_enthalpy=electric_enthalpy, &
                                       density_g=density_g)

   END SUBROUTINE implicit_poisson_solver_mixed_periodic_g

! **************************************************************************************************
!> \brief  Direct solver for vacuum MIXED_PERIODIC_BC (eps = 1, P = 0):
!>           v_free = \Delta^-1 (4 \pi \rho)
!>           [\lambda; \eta] = R^-1 [v_D - B v_free; 1^t 4 \pi \rho / ngpts]
!>           v = v_free - (\Delta^-1 B^t) \lambda + \eta / ngpts
!>         This is the fixed point of the iteration in implicit_poisson_solver_mixed_periodic.
!>         cstr_charge = B^t \lambda is materialized lazily via ps_implicit_update_cstr_charge.
! **************************************************************************************************
   SUBROUTINE solve_vacuum_constraint_core(poisson_env, ps_implicit_env, pw_grid, v_work, &
                                           g_avg, vol_scfac, solver_label, density_r, e_free, &
                                           electric_enthalpy)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(ps_implicit_type), POINTER                    :: ps_implicit_env
      TYPE(pw_grid_type), POINTER                        :: pw_grid
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_work
      REAL(dp), INTENT(IN)                               :: g_avg, vol_scfac
      CHARACTER(LEN=*), INTENT(IN)                       :: solver_label
      TYPE(pw_r3d_rs_type), INTENT(IN), OPTIONAL         :: density_r
      REAL(dp), INTENT(IN), OPTIONAL                     :: e_free
      REAL(dp), INTENT(OUT), OPTIONAL                    :: electric_enthalpy

      INTEGER                                            :: data_size, ig, it, j, n_contacts, &
                                                            n_tiles_tot, ng, nt, nt_tot, outp_unit
      INTEGER(KIND=int_8)                                :: ngpts
      LOGICAL                                            :: need_Bxv
      REAL(dp)                                           :: c_cstr, cstr_error, ehartree, &
                                                            ehartree_rho, ehartree_rho_cstr, eta, &
                                                            eta_shift, lam1, acc_v
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxv, Bxv_free, lambda_new, &
                                                            lambda_newNeta, v_D, w
      REAL(dp), CONTIGUOUS, DIMENSION(:), POINTER        :: v_work1D
      TYPE(cp_logger_type), POINTER                      :: logger

      ngpts = MERGE(2_int_8*pw_grid%ngpts, pw_grid%ngpts, ps_implicit_env%use_native_dct_z)
      n_contacts = SIZE(ps_implicit_env%contacts)
      n_tiles_tot = 0
      DO j = 1, n_contacts
         n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
      END DO
      data_size = ps_implicit_env%data_size
      CPASSERT(data_size == SIZE(v_work%array))

      CALL get_voltage(poisson_env%parameters%dbc_params%time, ps_implicit_env%v_D, ps_implicit_env%osc_frac, &
                       ps_implicit_env%frequency, ps_implicit_env%phase, v_D)
      ALLOCATE (Bxv(n_tiles_tot), Bxv_free(n_tiles_tot), lambda_new(n_tiles_tot), &
                lambda_newNeta(n_tiles_tot + 1), w(n_tiles_tot + 1))

! B * v_free over exact-nonzero contiguous runs of B^t (+ optional top z=nz Nyquist plane)
      IF (data_size /= 0) THEN
         v_work1D(1:data_size) => v_work%array
         IF (n_tiles_tot > 0) THEN
            CALL apply_B_sparse(ps_implicit_env, v_work1D, Bxv)
            IF (ps_implicit_env%use_native_dct_z .AND. ps_implicit_env%nxy_local > 0) THEN
               CALL apply_B_top_nyq(ps_implicit_env, ps_implicit_env%v_nyq_work, Bxv)
            END IF
         END IF
      ELSE
         Bxv = 0.0_dp
      END IF
      IF (n_tiles_tot > 0) CALL pw_grid%para%group%sum(Bxv)
      Bxv_free(:) = Bxv(:)

! solve R [\lambda; \eta] = [v_D - B * v_free; 1^t * g / ngpts]
      w(:) = [v_D - Bxv, g_avg]
      CALL DGEMV('N', n_tiles_tot + 1, n_tiles_tot + 1, 1.0_dp, ps_implicit_env%Rinv, n_tiles_tot + 1, &
                 w, 1, 0.0_dp, lambda_newNeta, 1)
      lambda_new(:) = lambda_newNeta(1:n_tiles_tot)
      eta = lambda_newNeta(n_tiles_tot + 1)

! v_work = v_free - (\Delta^-1 B^t) * \lambda + 1 * \eta / ngpts
      eta_shift = eta/ngpts
      IF (data_size /= 0) THEN
         IF (n_tiles_tot == 1) THEN
            lam1 = lambda_new(1)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(v_work1D, ps_implicit_env, data_size, eta_shift, lam1) &
!$OMP             PRIVATE(ig) SCHEDULE(STATIC)
            DO ig = 1, data_size
               v_work1D(ig) = (v_work1D(ig) - ps_implicit_env%QAinvxBt(ig, 1)*lam1) + eta_shift
            END DO
!$OMP END PARALLEL DO
         ELSE IF (n_tiles_tot > 1 .AND. n_tiles_tot <= 8) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(v_work1D, ps_implicit_env, lambda_new, data_size, eta_shift, n_tiles_tot) &
!$OMP             PRIVATE(ig, it, acc_v) SCHEDULE(STATIC)
            DO ig = 1, data_size
               acc_v = 0.0_dp
               DO it = 1, n_tiles_tot
                  acc_v = acc_v + ps_implicit_env%QAinvxBt(ig, it)*lambda_new(it)
               END DO
               v_work1D(ig) = (v_work1D(ig) - acc_v) + eta_shift
            END DO
!$OMP END PARALLEL DO
         ELSE
            IF (n_tiles_tot > 0) THEN
               CALL DGEMV('N', data_size, n_tiles_tot, -1.0_dp, ps_implicit_env%QAinvxBt, data_size, &
                          lambda_new, 1, 1.0_dp, v_work1D, 1)
            END IF
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(v_work1D, data_size, eta_shift) PRIVATE(ig) SCHEDULE(STATIC)
            DO ig = 1, data_size
               v_work1D(ig) = v_work1D(ig) + eta_shift
            END DO
!$OMP END PARALLEL DO
         END IF
         IF (ps_implicit_env%use_native_dct_z .AND. ps_implicit_env%nxy_local > 0) THEN
            IF (n_tiles_tot == 1) THEN
               lam1 = lambda_new(1)
               DO ig = 1, ps_implicit_env%nxy_local
                  ps_implicit_env%v_nyq_work(ig) = &
                     (ps_implicit_env%v_nyq_work(ig) - ps_implicit_env%QAinvxBt_nyq(ig, 1)*lam1) + eta_shift
               END DO
            ELSE
               IF (n_tiles_tot > 0) THEN
                  CALL DGEMV('N', ps_implicit_env%nxy_local, n_tiles_tot, -1.0_dp, &
                             ps_implicit_env%QAinvxBt_nyq, ps_implicit_env%nxy_local, &
                             lambda_new, 1, 1.0_dp, ps_implicit_env%v_nyq_work, 1)
               END IF
               ps_implicit_env%v_nyq_work(1:ps_implicit_env%nxy_local) = &
                  ps_implicit_env%v_nyq_work(1:ps_implicit_env%nxy_local) + eta_shift
            END IF
         END IF
      END IF

! defer cstr_charge = B^t * \lambda until requested (e.g. cube print)
      IF (.NOT. ALLOCATED(ps_implicit_env%latest_lambda)) THEN
         ALLOCATE (ps_implicit_env%latest_lambda(n_tiles_tot))
      ELSE IF (SIZE(ps_implicit_env%latest_lambda) /= n_tiles_tot) THEN
         DEALLOCATE (ps_implicit_env%latest_lambda)
         ALLOCATE (ps_implicit_env%latest_lambda(n_tiles_tot))
      END IF
      ps_implicit_env%latest_lambda(:) = lambda_new(:)
      ps_implicit_env%cstr_charge_valid = .FALSE.

! B * v_work is used for vacuum constraint energy, constraint residual, and verbose output
      logger => cp_get_default_logger()
      need_Bxv = PRESENT(electric_enthalpy) .OR. &
                 poisson_env%parameters%dbc_params%verbose_output .OR. &
                 (logger%iter_info%print_level > 1)
      cstr_error = 0.0_dp
      IF (need_Bxv .AND. n_tiles_tot > 0) THEN
         IF (data_size /= 0) THEN
            CALL apply_B_sparse(ps_implicit_env, v_work1D, Bxv)
            IF (ps_implicit_env%use_native_dct_z .AND. ps_implicit_env%nxy_local > 0) THEN
               CALL apply_B_top_nyq(ps_implicit_env, ps_implicit_env%v_nyq_work, Bxv)
            END IF
         ELSE
            Bxv = 0.0_dp
         END IF
         CALL pw_grid%para%group%sum(Bxv)
         cstr_error = MAXVAL(ABS(Bxv - v_D))
      END IF

! direct-solve diagnostic output with actual constraint residual
      CALL ps_implicit_output_direct(cstr_error, outp_unit)
      IF (PRESENT(electric_enthalpy)) THEN
         c_cstr = 0.5_dp*pw_grid%dvol/fourpi
         IF (PRESENT(density_r)) THEN
            IF (ps_implicit_env%use_native_dct_z) THEN
               ehartree_rho = 0.5_dp*pw_grid%dvol* &
                              dct_z_weighted_dot(density_r%array, v_work%array, &
                                                 pw_grid%bounds(1, 3), pw_grid%bounds(2, 3), &
                                                 ps_implicit_env%v_nyq_work)
            ELSE
               ehartree_rho = 0.5_dp*accurate_sum(density_r%array*v_work%array)*pw_grid%dvol
            END IF
            CALL pw_grid%para%group%sum(ehartree_rho)
         ELSE
            CPASSERT(PRESENT(e_free))
            IF (n_tiles_tot > 0) THEN
               ehartree_rho = e_free + c_cstr*(eta*g_avg - DOT_PRODUCT(lambda_new, Bxv_free))
            ELSE
               ehartree_rho = e_free + c_cstr*(eta*g_avg)
            END IF
         END IF
         IF (n_tiles_tot > 0) THEN
            ehartree_rho_cstr = c_cstr*DOT_PRODUCT(lambda_new, Bxv)
         ELSE
            ehartree_rho_cstr = 0.0_dp
         END IF
         electric_enthalpy = (ehartree_rho + ehartree_rho_cstr)/vol_scfac
         ehartree = (ehartree_rho - ehartree_rho_cstr)/vol_scfac
         CALL ps_implicit_report_ehartree(ps_implicit_env, outp_unit, ehartree)
         ps_implicit_env%ehartree = ehartree
         ps_implicit_env%electric_enthalpy = electric_enthalpy
      ELSE
         IF (outp_unit > 0) WRITE (outp_unit, '(A1,/)')
      END IF

! verbose output
      IF (poisson_env%parameters%dbc_params%verbose_output) THEN
         IF (outp_unit > 0) THEN
            WRITE (outp_unit, '(T3,A,A)') "======== verbose ", REPEAT('=', 61)
            WRITE (outp_unit, '(T20,A)') "Drgn       tile      vhartree      lambda "
            WRITE (outp_unit, '(T19,A)') REPEAT('-', 46)
            nt_tot = 1
            DO ng = 1, n_contacts
               DO nt = 1, ps_implicit_env%contacts(ng)%dirichlet_bc%n_tiles
                  WRITE (outp_unit, '(T17,I6,5X,I6,3X,E13.4,E13.4)') ng, nt, Bxv(nt_tot), lambda_new(nt_tot)
                  nt_tot = nt_tot + 1
               END DO
            END DO
            WRITE (outp_unit, '(T3,A)') REPEAT('=', 78)
         END IF
      END IF

      ps_implicit_env%times_called = ps_implicit_env%times_called + 1
      IF (outp_unit > 0) THEN
         WRITE (outp_unit, '(T3,A)') "POISSON| Direct "//TRIM(solver_label)//" vacuum Poisson solver completed."
      END IF

   END SUBROUTINE solve_vacuum_constraint_core

! **************************************************************************************************
!> \brief  Direct one-step vacuum solver for MIXED_PERIODIC_BC when dielectric%eps == 1 everywhere.
!>         Delegates constraint solve, energy, and diagnostics to solve_vacuum_constraint_core.
! **************************************************************************************************
   SUBROUTINE solve_mixed_periodic_vacuum(poisson_env, v_new, density, electric_enthalpy, &
                                          density_g)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_new
      TYPE(pw_r3d_rs_type), INTENT(IN), OPTIONAL         :: density
      REAL(dp), INTENT(OUT), OPTIONAL                    :: electric_enthalpy
      TYPE(pw_c1d_gs_type), INTENT(IN), OPTIONAL         :: density_g

      CHARACTER(LEN=*), PARAMETER :: routineN = 'solve_mixed_periodic_vacuum'

      INTEGER                                            :: handle, ig, jc, ng
      INTEGER(KIND=int_8)                                :: ngpts
      LOGICAL                                            :: use_density_g, use_g_only
      REAL(dp)                                           :: e_free, g_avg, pr_im, pr_re
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: e_free_buf
      TYPE(greens_fn_type), POINTER                      :: green
      TYPE(ps_implicit_type), POINTER                    :: ps_implicit_env
      TYPE(pw_c1d_gs_type)                               :: v_gs
      TYPE(pw_grid_type), POINTER                        :: pw_grid
      TYPE(pw_pool_type), POINTER                        :: pw_pool

      CALL timeset(routineN, handle)

      pw_pool => poisson_env%pw_pools(poisson_env%pw_level)%pool
      pw_grid => pw_pool%pw_grid
      green => poisson_env%green_fft
      ps_implicit_env => poisson_env%implicit_env
      CPASSERT(ALLOCATED(ps_implicit_env%QAinvxBt))
      CPASSERT(ALLOCATED(ps_implicit_env%B_run_ptr))
      CPASSERT(ALLOCATED(ps_implicit_env%B_run_vals))
      use_g_only = .NOT. PRESENT(density)
      IF (use_g_only) THEN
         CPASSERT(PRESENT(density_g))
         CPASSERT(ps_implicit_env%has_g_conj)
      END IF

      ngpts = pw_grid%ngpts
      use_density_g = .FALSE.
      IF (PRESENT(density_g)) THEN
         use_density_g = pw_grid%orthorhombic .AND. &
                         (.NOT. pw_grid%spherical) .AND. &
                         (pw_grid%grid_span == FULLSPACE) .AND. &
                         pw_grid_compare(pw_grid, density_g%pw_grid)
      END IF
      CPASSERT((.NOT. use_g_only) .OR. use_density_g)
      ng = SIZE(pw_grid%gsq)
      CALL pw_pool%create_pw(v_gs)
      IF (use_density_g) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(v_gs, density_g, green, ng) PRIVATE(ig)
         DO ig = 1, ng
            v_gs%array(ig) = density_g%array(ig)*green%influence_fn%array(ig)
         END DO
!$OMP END PARALLEL DO
      ELSE
         CALL pw_transfer(density, v_gs)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(v_gs, green, ng) PRIVATE(ig)
         DO ig = 1, ng
            v_gs%array(ig) = v_gs%array(ig)*green%influence_fn%array(ig)
         END DO
!$OMP END PARALLEL DO
      END IF
      CALL pw_transfer(v_gs, v_new)
      CALL pw_pool%give_back_pw(v_gs)

      e_free = 0.0_dp
      IF (use_g_only) THEN
         g_avg = 0.0_dp
         IF (pw_grid%have_g0) g_avg = fourpi*REAL(density_g%array(1), KIND=dp)
         IF (PRESENT(electric_enthalpy)) THEN
            ALLOCATE (e_free_buf(ng))
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(e_free_buf, density_g, green, ps_implicit_env, ng) &
!$OMP             PRIVATE(ig, jc, pr_re, pr_im)
            DO ig = 1, ng
               jc = ps_implicit_env%g_conj_idx(ig)
               pr_re = 0.5_dp*(REAL(density_g%array(ig), KIND=dp) + REAL(density_g%array(jc), KIND=dp))
               pr_im = 0.5_dp*(AIMAG(density_g%array(ig)) - AIMAG(density_g%array(jc)))
               e_free_buf(ig) = green%influence_fn%array(ig)*(pr_re*pr_re + pr_im*pr_im)
            END DO
!$OMP END PARALLEL DO
            e_free = 0.5_dp*pw_grid%vol*accurate_sum(e_free_buf)
            DEALLOCATE (e_free_buf)
            CALL pw_grid%para%group%sum(e_free)
         END IF
      ELSE
         g_avg = fourpi*accurate_sum(density%array)/ngpts
      END IF
      CALL pw_grid%para%group%sum(g_avg)

      CALL solve_vacuum_constraint_core(poisson_env, ps_implicit_env, pw_grid, v_new, g_avg, &
                                        1.0_dp, "mixed-periodic", density_r=density, e_free=e_free, &
                                        electric_enthalpy=electric_enthalpy)

      CALL timestop(handle)

   END SUBROUTINE solve_mixed_periodic_vacuum

! **************************************************************************************************
!> \brief  Materializes ps_implicit_env%cstr_charge = B^t * latest_lambda if lazily deferred.
!> \param ps_implicit_env implicit Poisson solver environment
!> \param pw_pool optional plane-wave pool for lazy MIXED_PERIODIC_BC allocation
!> \param dct_pw_grid optional DCT plane-wave grid for lazy MIXED_BC allocation
!> \param boundary_condition optional boundary condition selector for lazy allocation
! **************************************************************************************************
   SUBROUTINE ps_implicit_update_cstr_charge(ps_implicit_env, pw_pool, dct_pw_grid, boundary_condition)

      TYPE(ps_implicit_type), INTENT(INOUT)              :: ps_implicit_env
      TYPE(pw_pool_type), INTENT(IN), OPTIONAL, POINTER  :: pw_pool
      TYPE(pw_grid_type), INTENT(IN), OPTIONAL, POINTER  :: dct_pw_grid
      INTEGER, INTENT(IN), OPTIONAL                      :: boundary_condition

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_update_cstr_charge'

      INTEGER                                            :: data_size, handle, iz, lb3_g, my_bc, &
                                                            n_tiles_tot, ub3_g
      REAL(dp)                                           :: inv_wz
      REAL(dp), CONTIGUOUS, DIMENSION(:), POINTER        :: Btxlambda
      TYPE(pw_grid_type), POINTER                        :: my_dct_grid
      TYPE(pw_pool_type), POINTER                        :: pw_pool_xpndd
      TYPE(pw_r3d_rs_type)                               :: cstr_1x

      CALL timeset(routineN, handle)

      IF (ps_implicit_env%use_native_dct_z) THEN
         my_bc = MIXED_BC
         IF (PRESENT(boundary_condition)) my_bc = boundary_condition
         IF (my_bc /= MIXED_BC) &
            CPABORT("ps_implicit_update_cstr_charge requires MIXED_BC in native Z-DCT mode")
         CPASSERT(PRESENT(pw_pool))
         CPASSERT(ASSOCIATED(pw_pool))
         NULLIFY (my_dct_grid)
         IF (PRESENT(dct_pw_grid)) my_dct_grid => dct_pw_grid
         IF (.NOT. ASSOCIATED(ps_implicit_env%dct_env%dests_shrink)) THEN
            CALL dct_type_init(pw_pool%pw_grid, neumannZ, ps_implicit_env%dct_env)
         END IF
         IF (.NOT. ASSOCIATED(my_dct_grid)) THEN
            CALL setup_dct_pw_grids(pw_pool%pw_grid, &
                                    RESHAPE([pw_pool%pw_grid%dh(1, 1)*pw_pool%pw_grid%npts(1), 0.0_dp, 0.0_dp, &
                                             0.0_dp, pw_pool%pw_grid%dh(2, 2)*pw_pool%pw_grid%npts(2), 0.0_dp, &
                                             0.0_dp, 0.0_dp, pw_pool%pw_grid%dh(3, 3)*pw_pool%pw_grid%npts(3)], &
                                            [3, 3]), neumannZ, my_dct_grid)
            IF (.NOT. ASSOCIATED(ps_implicit_env%cstr_charge)) THEN
               CALL pw_pool_create(pw_pool_xpndd, pw_grid=my_dct_grid)
               ALLOCATE (ps_implicit_env%cstr_charge)
               CALL pw_pool_xpndd%create_pw(ps_implicit_env%cstr_charge)
               CALL pw_zero(ps_implicit_env%cstr_charge)
               CALL pw_pool_release(pw_pool_xpndd)
            END IF
            CALL pw_grid_release(my_dct_grid)
         ELSE IF (.NOT. ASSOCIATED(ps_implicit_env%cstr_charge)) THEN
            CALL pw_pool_create(pw_pool_xpndd, pw_grid=my_dct_grid)
            ALLOCATE (ps_implicit_env%cstr_charge)
            CALL pw_pool_xpndd%create_pw(ps_implicit_env%cstr_charge)
            CALL pw_zero(ps_implicit_env%cstr_charge)
            CALL pw_pool_release(pw_pool_xpndd)
         END IF
         IF (.NOT. ps_implicit_env%cstr_charge_valid) THEN
            CPASSERT(ALLOCATED(ps_implicit_env%latest_lambda))
            data_size = ps_implicit_env%data_size
            CALL pw_pool%create_pw(cstr_1x)
            CALL pw_zero(cstr_1x)
            IF (data_size /= 0) THEN
               CPASSERT(data_size == SIZE(cstr_1x%array))
               Btxlambda(1:data_size) => cstr_1x%array
               CALL apply_Bt_sparse(ps_implicit_env, ps_implicit_env%latest_lambda, Btxlambda)
               lb3_g = pw_pool%pw_grid%bounds(1, 3)
               ub3_g = pw_pool%pw_grid%bounds(2, 3)
               DO iz = LBOUND(cstr_1x%array, 3), UBOUND(cstr_1x%array, 3)
                  IF (iz == lb3_g) THEN
                     inv_wz = 1.0_dp
                  ELSE
                     inv_wz = 0.5_dp
                  END IF
                  IF (inv_wz /= 1.0_dp) cstr_1x%array(:, :, iz) = inv_wz*cstr_1x%array(:, :, iz)
               END DO
            END IF
            CALL pw_expand(neumannZ, &
                           ps_implicit_env%dct_env%recv_msgs_bnds, &
                           ps_implicit_env%dct_env%dests_expand, &
                           ps_implicit_env%dct_env%srcs_expand, &
                           ps_implicit_env%dct_env%flipg_stat, &
                           ps_implicit_env%dct_env%bounds_shftd, &
                           cstr_1x, ps_implicit_env%cstr_charge)
            CALL pw_pool%give_back_pw(cstr_1x)
            ps_implicit_env%cstr_charge_valid = .TRUE.
         END IF
         CALL timestop(handle)
         RETURN
      END IF

      IF (.NOT. ASSOCIATED(ps_implicit_env%cstr_charge)) THEN
         my_bc = MIXED_PERIODIC_BC
         IF (PRESENT(boundary_condition)) my_bc = boundary_condition
         SELECT CASE (my_bc)
         CASE (MIXED_PERIODIC_BC)
            CPASSERT(PRESENT(pw_pool))
            CPASSERT(ASSOCIATED(pw_pool))
            ALLOCATE (ps_implicit_env%cstr_charge)
            CALL pw_pool%create_pw(ps_implicit_env%cstr_charge)
            CALL pw_zero(ps_implicit_env%cstr_charge)
         CASE (MIXED_BC)
            CPASSERT(PRESENT(dct_pw_grid))
            CPASSERT(ASSOCIATED(dct_pw_grid))
            CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)
            ALLOCATE (ps_implicit_env%cstr_charge)
            CALL pw_pool_xpndd%create_pw(ps_implicit_env%cstr_charge)
            CALL pw_zero(ps_implicit_env%cstr_charge)
            CALL pw_pool_release(pw_pool_xpndd)
         CASE DEFAULT
            CPABORT("ps_implicit_update_cstr_charge requires MIXED_PERIODIC_BC or MIXED_BC")
         END SELECT
      END IF

      IF (.NOT. ps_implicit_env%cstr_charge_valid) THEN
         CPASSERT(ASSOCIATED(ps_implicit_env%cstr_charge))
         CPASSERT(ALLOCATED(ps_implicit_env%latest_lambda))
         n_tiles_tot = SIZE(ps_implicit_env%latest_lambda)
         IF (ALLOCATED(ps_implicit_env%Bt)) THEN
            data_size = SIZE(ps_implicit_env%Bt, 1)
         ELSE
            data_size = ps_implicit_env%data_size
         END IF
         CPASSERT(data_size == SIZE(ps_implicit_env%cstr_charge%array))
         IF (data_size /= 0) THEN
            Btxlambda(1:data_size) => ps_implicit_env%cstr_charge%array
            IF (ALLOCATED(ps_implicit_env%Bt)) THEN
               CALL DGEMV('N', data_size, n_tiles_tot, 1.0_dp, ps_implicit_env%Bt, data_size, &
                          ps_implicit_env%latest_lambda, 1, 0.0_dp, Btxlambda, 1)
            ELSE
               CALL apply_Bt_sparse(ps_implicit_env, ps_implicit_env%latest_lambda, Btxlambda)
            END IF
         END IF
         ps_implicit_env%cstr_charge_valid = .TRUE.
      END IF

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_update_cstr_charge

! **************************************************************************************************
!> \brief Checked narrowing of an INT64 local grid size to default 32-bit INTEGER.
!> \param val_i8 64-bit element count
!> \return 32-bit element count (aborts if negative or > INT32_MAX)
! **************************************************************************************************
   FUNCTION ps_implicit_checked_int32(val_i8) RESULT(val_i4)
      INTEGER(KIND=int_8), INTENT(IN)                    :: val_i8
      INTEGER                                            :: val_i4

      IF (val_i8 < 0_int_8 .OR. val_i8 > INT(HUGE(0_int_4), KIND=int_8)) THEN
         CPABORT("ps_implicit: local grid size exceeds 32-bit INTEGER range")
      END IF
      val_i4 = INT(val_i8)
   END FUNCTION ps_implicit_checked_int32

! **************************************************************************************************
!> \brief  Exact 2-pass per-tile extraction of nonzero contiguous runs and FP64 weights.
!> \param tile_1d 1D local tile weights in Fortran storage order
!> \param tile exact-sized sparse runs container for this tile
!> \param tile_sum exact sum of tile_1d nonzeros
! **************************************************************************************************
   SUBROUTINE pack_sparse_B_tile(tile_1d, tile, tile_sum)

      REAL(dp), DIMENSION(:), INTENT(IN)                 :: tile_1d
      TYPE(sparse_tile_runs_t), INTENT(OUT)              :: tile
      REAL(dp), INTENT(OUT)                              :: tile_sum

      INTEGER                                            :: data_size, p
      INTEGER(KIND=int_8)                                :: nnz, nruns
      LOGICAL                                            :: in_run

      data_size = ps_implicit_checked_int32(SIZE(tile_1d, KIND=int_8))
      nruns = 0_int_8
      nnz = 0_int_8
      tile_sum = 0.0_dp
      in_run = .FALSE.
      DO p = 1, data_size
         IF (tile_1d(p) /= 0.0_dp) THEN
            nnz = nnz + 1_int_8
            tile_sum = tile_sum + tile_1d(p)
            IF (.NOT. in_run) THEN
               nruns = nruns + 1_int_8
               in_run = .TRUE.
            END IF
         ELSE
            in_run = .FALSE.
         END IF
      END DO

      ALLOCATE (tile%r_start(nruns), tile%r_end(nruns), tile%r_vals(nnz))
      nruns = 0_int_8
      nnz = 0_int_8
      in_run = .FALSE.
      DO p = 1, data_size
         IF (tile_1d(p) /= 0.0_dp) THEN
            IF (.NOT. in_run) THEN
               nruns = nruns + 1_int_8
               tile%r_start(nruns) = p
               in_run = .TRUE.
            END IF
            tile%r_end(nruns) = p
            nnz = nnz + 1_int_8
            tile%r_vals(nnz) = tile_1d(p)
         ELSE
            in_run = .FALSE.
         END IF
      END DO

   END SUBROUTINE pack_sparse_B_tile

! **************************************************************************************************
!> \brief  Packs per-tile exact sparse runs into contiguous B_run_* storage and computes
!>         QS = -B * QAinvxBt + global reductions for vacuum implicit solvers.
! **************************************************************************************************
   SUBROUTINE finalize_sparse_B_and_QS(ps_implicit_env, tile_runs, QAinvxBt, Bxunit_vec, pw_grid)

      TYPE(ps_implicit_type), INTENT(INOUT)              :: ps_implicit_env
      TYPE(sparse_tile_runs_t), DIMENSION(:), INTENT(IN) :: tile_runs
      REAL(dp), DIMENSION(:, :), INTENT(IN)              :: QAinvxBt
      REAL(dp), DIMENSION(:), INTENT(INOUT)              :: Bxunit_vec
      TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid

      INTEGER                                            :: it, jt, n_tiles_tot
      INTEGER(KIND=int_8)                                :: nr, nv, off_r, off_v, total_nnz, &
                                                            total_runs
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxv_tmp

      n_tiles_tot = SIZE(tile_runs)
      total_runs = 0_int_8
      total_nnz = 0_int_8
      DO it = 1, n_tiles_tot
         IF (ALLOCATED(tile_runs(it)%r_start)) THEN
            total_runs = total_runs + SIZE(tile_runs(it)%r_start, KIND=int_8)
            total_nnz = total_nnz + SIZE(tile_runs(it)%r_vals, KIND=int_8)
         END IF
      END DO

      ALLOCATE (ps_implicit_env%B_run_ptr(n_tiles_tot + 1))
      ALLOCATE (ps_implicit_env%B_run_start(total_runs))
      ALLOCATE (ps_implicit_env%B_run_end(total_runs))
      ALLOCATE (ps_implicit_env%B_run_vals(total_nnz))

      off_r = 0_int_8
      off_v = 0_int_8
      ps_implicit_env%B_run_ptr(1) = 1_int_8
      DO it = 1, n_tiles_tot
         IF (ALLOCATED(tile_runs(it)%r_start)) THEN
            nr = SIZE(tile_runs(it)%r_start, KIND=int_8)
            nv = SIZE(tile_runs(it)%r_vals, KIND=int_8)
            IF (nr > 0_int_8) THEN
               ps_implicit_env%B_run_start(off_r + 1_int_8:off_r + nr) = tile_runs(it)%r_start(:)
               ps_implicit_env%B_run_end(off_r + 1_int_8:off_r + nr) = tile_runs(it)%r_end(:)
               off_r = off_r + nr
            END IF
            IF (nv > 0_int_8) THEN
               ps_implicit_env%B_run_vals(off_v + 1_int_8:off_v + nv) = tile_runs(it)%r_vals(:)
               off_v = off_v + nv
            END IF
         END IF
         ps_implicit_env%B_run_ptr(it + 1) = off_r + 1_int_8
      END DO

      ! evaluate QS = - B*(\Delta^-1)*B^t via sparse B without dense B/Bt
      IF (ps_implicit_env%data_size /= 0 .AND. n_tiles_tot > 0) THEN
         ALLOCATE (Bxv_tmp(n_tiles_tot))
         DO jt = 1, n_tiles_tot
            CALL apply_B_sparse(ps_implicit_env, QAinvxBt(:, jt), Bxv_tmp)
            ps_implicit_env%QS(:, jt) = -Bxv_tmp(:)
         END DO
         DEALLOCATE (Bxv_tmp)
      ELSE
         ps_implicit_env%QS = 0.0_dp
      END IF
      CALL pw_grid%para%group%sum(ps_implicit_env%QS)
      CALL pw_grid%para%group%sum(Bxunit_vec)

   END SUBROUTINE finalize_sparse_B_and_QS

! **************************************************************************************************
!> \brief  Evaluates local B * v using precomputed exact-nonzero contiguous runs & weights of B^t.
!> \param ps_implicit_env implicit Poisson solver environment
!> \param v local 1D potential vector
!> \param Bxv local partial sums of B * v
! **************************************************************************************************
   SUBROUTINE apply_B_sparse(ps_implicit_env, v, Bxv)

      TYPE(ps_implicit_type), INTENT(IN)                 :: ps_implicit_env
      REAL(dp), DIMENSION(:), INTENT(IN)                 :: v
      REAL(dp), DIMENSION(:), INTENT(OUT)                :: Bxv

      INTEGER                                            :: it, n_tiles_tot, p, r_end, r_start
      INTEGER(KIND=int_8)                                :: r, val_idx
      REAL(dp)                                           :: acc

      n_tiles_tot = SIZE(Bxv)
      val_idx = 0_int_8
      DO it = 1, n_tiles_tot
         acc = 0.0_dp
         DO r = ps_implicit_env%B_run_ptr(it), ps_implicit_env%B_run_ptr(it + 1) - 1_int_8
            r_start = ps_implicit_env%B_run_start(r)
            r_end = ps_implicit_env%B_run_end(r)
            DO p = r_start, r_end
               val_idx = val_idx + 1_int_8
               acc = acc + ps_implicit_env%B_run_vals(val_idx)*v(p)
            END DO
         END DO
         Bxv(it) = acc
      END DO

   END SUBROUTINE apply_B_sparse

! **************************************************************************************************
!> \brief  Evaluates local B^t * lambda using precomputed exact-nonzero runs & weights (handles
!>         overlapping tiles via accumulation).
!> \param ps_implicit_env implicit Poisson solver environment
!> \param lambda Lagrange multipliers vector
!> \param Btxlambda local 1D constraint charge output
! **************************************************************************************************
   SUBROUTINE apply_Bt_sparse(ps_implicit_env, lambda, Btxlambda)

      TYPE(ps_implicit_type), INTENT(IN)                 :: ps_implicit_env
      REAL(dp), DIMENSION(:), INTENT(IN)                 :: lambda
      REAL(dp), DIMENSION(:), INTENT(OUT)                :: Btxlambda

      INTEGER                                            :: it, n_tiles_tot, p, r_end, r_start
      INTEGER(KIND=int_8)                                :: r, val_idx
      REAL(dp)                                           :: lam

      Btxlambda(:) = 0.0_dp
      n_tiles_tot = SIZE(lambda)
      val_idx = 0_int_8
      DO it = 1, n_tiles_tot
         lam = lambda(it)
         DO r = ps_implicit_env%B_run_ptr(it), ps_implicit_env%B_run_ptr(it + 1) - 1_int_8
            r_start = ps_implicit_env%B_run_start(r)
            r_end = ps_implicit_env%B_run_end(r)
            DO p = r_start, r_end
               val_idx = val_idx + 1_int_8
               Btxlambda(p) = Btxlambda(p) + ps_implicit_env%B_run_vals(val_idx)*lam
            END DO
         END DO
      END DO

   END SUBROUTINE apply_Bt_sparse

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
         neumann_directions, ng, ngpts_local, nt, nt_tot, outp_unit, times_called, ub1, ub2, ub3
      INTEGER(KIND=int_8)                                :: ngpts
      INTEGER, DIMENSION(2, 3)                           :: bounds_local
      INTEGER, DIMENSION(3)                              :: npts_local
      LOGICAL                                            :: reached_max_iter, reached_tol, &
                                                            use_zero_initial_guess
      REAL(dp)                                           :: Axvbar_avg, ehartree, eta, g_avg, &
                                                            gminusAxvbar_avg, nabs_error, omega, &
                                                            pres_error, tol, vol_scfac
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxv_bar, Bxv_new, lambda0, lambda_new, &
                                                            lambda_newNeta, lambda_old, QSxlambda, &
                                                            v_D, w
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)             :: QS, Rinv
      REAL(dp), ALLOCATABLE, DIMENSION(:, :, :), TARGET  :: Btxlambda_new3D, Btxlambda_old3D
      REAL(dp), CONTIGUOUS, DIMENSION(:), POINTER        :: Btxlambda_new, Btxlambda_old, v_new1D
      TYPE(dct_type), POINTER                            :: dct_env
      TYPE(dielectric_type), POINTER                     :: dielectric
      TYPE(greens_fn_type), POINTER                      :: green
      TYPE(ps_implicit_type), POINTER                    :: ps_implicit_env
      TYPE(pw_grid_type), POINTER                        :: dct_pw_grid, pw_grid
      TYPE(pw_pool_type), POINTER                        :: pw_pool, pw_pool_xpndd
      TYPE(pw_r3d_rs_type)                               :: Axvbar, density_xpndd, g, PxQAinvxres, &
                                                            QAinvxres, res_new, res_old, &
                                                            v_eps_xpndd, v_new_xpndd, v_old

      CALL timeset(routineN, handle)

      IF (mixed_vacuum(poisson_env%parameters)) THEN
         CALL solve_mixed_vacuum(poisson_env, density, v_new, electric_enthalpy)
         CALL timestop(handle)
         RETURN
      END IF

      pw_pool => poisson_env%pw_pools(poisson_env%pw_level)%pool
      pw_grid => pw_pool%pw_grid
      dielectric => poisson_env%implicit_env%dielectric
      green => poisson_env%green_fft
      ps_implicit_env => poisson_env%implicit_env
      dct_env => ps_implicit_env%dct_env

      dct_pw_grid => poisson_env%dct_pw_grid
      ngpts_local = dct_pw_grid%ngpts_local
      ngpts = dct_pw_grid%ngpts
      npts_local = dct_pw_grid%npts_local
      bounds_local = dct_pw_grid%bounds_local
      tol = poisson_env%parameters%ps_implicit_params%tol
      omega = poisson_env%parameters%ps_implicit_params%omega
      max_iter = poisson_env%parameters%ps_implicit_params%max_iter
      use_zero_initial_guess = poisson_env%parameters%ps_implicit_params%zero_initial_guess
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

      n_contacts = SIZE(ps_implicit_env%contacts)
      n_tiles_tot = 0
      DO j = 1, n_contacts
         n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
      END DO

      IF (dct_pw_grid%para%blocked) THEN
         data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
      ELSE IF (dct_pw_grid%para%ray_distribution) THEN
         data_size = ps_implicit_checked_int32(INT(ngpts_local, KIND=int_8))
      ELSE ! parallel run with np = 1
         data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
      END IF

      CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)

! check if this is the first scf iteration
      IF (times_called == 0) CALL ps_implicit_initial_guess_create(ps_implicit_env, pw_pool_xpndd)

      ALLOCATE (QS(n_tiles_tot, n_tiles_tot))
      ALLOCATE (Rinv(n_tiles_tot + 1, n_tiles_tot + 1))

      QS(:, :) = ps_implicit_env%QS
      Rinv(:, :) = ps_implicit_env%Rinv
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

      CALL pw_pool_xpndd%create_pw(g)
      CALL pw_pool_xpndd%create_pw(v_old)
      CALL pw_pool_xpndd%create_pw(res_old)
      CALL pw_pool_xpndd%create_pw(res_new)
      CALL pw_pool_xpndd%create_pw(QAinvxres)
      CALL pw_pool_xpndd%create_pw(PxQAinvxres)
      CALL pw_pool_xpndd%create_pw(Axvbar)
      CALL pw_pool_xpndd%create_pw(density_xpndd)
      CALL pw_pool_xpndd%create_pw(v_new_xpndd)
      CALL pw_pool_xpndd%create_pw(v_eps_xpndd)

      ! idx_1dto3d is generated in Fortran storage order; these views use that same order.
      IF (data_size /= 0) THEN
         Btxlambda_old(1:data_size) => Btxlambda_old3D
         Btxlambda_new(1:data_size) => Btxlambda_new3D
         v_new1D(1:data_size) => v_new_xpndd%array
      END IF

      IF (use_zero_initial_guess) THEN
         CALL pw_zero(v_old)
         lambda0 = 0.0_dp
      ELSE
         CALL pw_copy(ps_implicit_env%initial_guess, v_old)
         lambda0(:) = ps_implicit_env%initial_lambda
      END IF

      CALL pw_expand(neumann_directions, &
                     dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                     dct_env%flipg_stat, dct_env%bounds_shftd, density, density_xpndd)
      CALL pw_expand(neumann_directions, &
                     dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                     dct_env%flipg_stat, dct_env%bounds_shftd, v_new, v_new_xpndd)

      g%array = fourpi*density_xpndd%array/dielectric%eps%array
      g_avg = accurate_sum(g%array)/ngpts

      lambda_old(:) = lambda0

! res_old = g - \Delta(v_old) - P(v_old) - B^t * \lambda_old
      CALL apply_poisson_operator_dct(pw_pool_xpndd, green, dielectric, v_old, res_old)
      CALL pw_scale(res_old, -1.0_dp)
      CALL pw_axpy(g, res_old)
      IF (data_size /= 0) THEN
         CALL DGEMV('N', data_size, n_tiles_tot, 1.0_dp, ps_implicit_env%Bt, data_size, &
                    lambda_old, 1, 0.0_dp, Btxlambda_old, 1)
      END IF
      res_old%array = res_old%array - Btxlambda_old3D

! evaluate \Delta^-1(res_old)
      CALL apply_inv_laplace_operator_dct(pw_pool_xpndd, green, res_old, QAinvxres)

      iter = 1
      DO

! v_new (v_bar) = v_old + \omega * QAinvxres_old
         CALL pw_scale(QAinvxres, omega)
         CALL pw_copy(QAinvxres, v_new_xpndd)
         CALL pw_axpy(v_old, v_new_xpndd)

! evaluate 1^t * (g - \Delta(\bar{v}) - P(\bar{v}))
!        = 1^t * (g - P(\bar{v}))
         CALL apply_P_operator(pw_pool_xpndd, dielectric, v_new_xpndd, Axvbar)
         Axvbar_avg = accurate_sum(Axvbar%array)/ngpts
         gminusAxvbar_avg = g_avg - Axvbar_avg
         CALL dct_pw_grid%para%group%sum(gminusAxvbar_avg)

! evaluate Q_S * \lambda + v_D - B * \bar{v}
         CALL DGEMV('N', n_tiles_tot, n_tiles_tot, 1.0_dp, QS, n_tiles_tot, lambda_old, 1, 0.0_dp, QSxlambda, 1)
         IF (data_size /= 0) THEN
            CALL DGEMV('N', n_tiles_tot, data_size, 1.0_dp, ps_implicit_env%B, n_tiles_tot, &
                       v_new1D, 1, 0.0_dp, Bxv_bar, 1)
         ELSE
            Bxv_bar = 0.0_dp
         END IF
         CALL dct_pw_grid%para%group%sum(Bxv_bar)
! solve R [\lambda; \eta] = [Q_S * \lambda + v_D - B * \bar{v}; 1^t * (g - \Delta(\bar{v}) - P(\bar{v}))]
         w = 0.0_dp
         w(:) = [QSxlambda + v_D - Bxv_bar, gminusAxvbar_avg]
         CALL DGEMV('N', n_tiles_tot + 1, n_tiles_tot + 1, 1.0_dp, Rinv, n_tiles_tot + 1, w, 1, 0.0_dp, lambda_newNeta, 1)
         lambda_new(:) = lambda_newNeta(1:n_tiles_tot)
         eta = lambda_newNeta(n_tiles_tot + 1)

! v_new = v_bar + 1 * \eta
         v_new_xpndd%array = v_new_xpndd%array + eta/ngpts

! evaluate B^t * \lambda_new
         IF (data_size /= 0) THEN
            CALL DGEMV('N', data_size, n_tiles_tot, 1.0_dp, ps_implicit_env%Bt, data_size, &
                       lambda_new, 1, 0.0_dp, Btxlambda_new, 1)
         END IF

! res_new = res_old - \omega * ( \Delta(QAinvxres_old) + P(QAinvxres_old) ) - B^t * ( \lambda_new - \lambda_old )
!         = (1 - \omega) * res_old - \omega * P(QAinvxres_old) - B^t * ( \lambda_new - \lambda_old )
         CALL pw_zero(res_new)
         CALL apply_P_operator(pw_pool_xpndd, dielectric, QAinvxres, PxQAinvxres)
         CALL pw_axpy(PxQAinvxres, res_new, -1.0_dp)
         CALL pw_axpy(res_old, res_new, 1.0_dp - omega)
         res_new%array = res_new%array - Btxlambda_new3D + Btxlambda_old3D

! compute the error
         CALL ps_implicit_compute_error_dct(pw_pool_xpndd, green, res_new, v_old, v_new_xpndd, QAinvxres, &
                                            pres_error, nabs_error)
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
            IF (data_size /= 0) THEN
               CALL DGEMV('N', n_tiles_tot, data_size, 1.0_dp, ps_implicit_env%B, n_tiles_tot, &
                          v_new1D, 1, 0.0_dp, Bxv_new, 1)
            ELSE
               Bxv_new = 0.0_dp
            END IF
            CALL pw_grid%para%group%sum(Bxv_new)
            IF (outp_unit > 0) THEN
               WRITE (outp_unit, '(T3,A)') "======== verbose "//REPEAT('=', 61)
               WRITE (outp_unit, '(T20,A)') "Drgn       tile      vhartree      lambda "
               WRITE (outp_unit, '(T19,A)') REPEAT('-', 46)
               nt_tot = 1
               DO ng = 1, n_contacts
                  DO nt = 1, ps_implicit_env%contacts(ng)%dirichlet_bc%n_tiles
                     WRITE (outp_unit, '(T17,I6,5X,I6,3X,E13.4,E13.4)') ng, nt, Bxv_new(nt_tot), lambda_new(nt_tot)
                     nt_tot = nt_tot + 1
                  END DO
               END DO
               WRITE (outp_unit, '(T3,A)') REPEAT('=', 78)
            END IF
         END IF

! check the convergence
         iter = iter + 1
         reached_max_iter = iter > max_iter
         reached_tol = pres_error <= tol
         ps_implicit_env%times_called = ps_implicit_env%times_called + 1
         IF (pres_error > large_error) &
            CPABORT("Poisson solver did not converge.")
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
      ps_implicit_env%cstr_charge_valid = .TRUE.
      IF (PRESENT(electric_enthalpy)) electric_enthalpy = ps_implicit_env%electric_enthalpy
! compute the extra contribution to the Hamiltonian due to the presence of dielectric
      CALL ps_implicit_compute_veps(pw_pool_xpndd, dielectric, v_new_xpndd, v_eps_xpndd)
      CALL pw_shrink(neumann_directions, dct_env%dests_shrink, dct_env%srcs_shrink, &
                     dct_env%bounds_local_shftd, v_eps_xpndd, ps_implicit_env%v_eps)

      CALL pw_pool_xpndd%give_back_pw(g)
      CALL pw_pool_xpndd%give_back_pw(v_old)
      CALL pw_pool_xpndd%give_back_pw(res_old)
      CALL pw_pool_xpndd%give_back_pw(res_new)
      CALL pw_pool_xpndd%give_back_pw(QAinvxres)
      CALL pw_pool_xpndd%give_back_pw(PxQAinvxres)
      CALL pw_pool_xpndd%give_back_pw(Axvbar)
      CALL pw_pool_xpndd%give_back_pw(density_xpndd)
      CALL pw_pool_xpndd%give_back_pw(v_new_xpndd)
      CALL pw_pool_xpndd%give_back_pw(v_eps_xpndd)
      CALL pw_pool_release(pw_pool_xpndd)

      CALL timestop(handle)

   END SUBROUTINE implicit_poisson_solver_mixed

! **************************************************************************************************
!> \brief  Direct solver for vacuum MIXED_BC (eps = 1, P = 0) on the DCT-extended grid:
!>           v_free = \Delta_DCT^-1 (4 \pi \rho_xpndd)
!>           [\lambda; \eta] = R^-1 [v_D - B v_free; 1^t 4 \pi \rho_xpndd / ngpts]
!>           v_xpndd = v_free - (\Delta_DCT^-1 B^t) \lambda + \eta / ngpts
!>         This is the fixed point of implicit_poisson_solver_mixed for vacuum (\eps = 1).
!>         cstr_charge = B^t \lambda is materialized lazily via ps_implicit_update_cstr_charge.
!> \param poisson_env poisson environment
!> \param density electron density
!> \param v_new electrostatic potential
!> \param electric_enthalpy electric enthalpy
! **************************************************************************************************
   SUBROUTINE solve_mixed_vacuum(poisson_env, density, v_new, electric_enthalpy)

      TYPE(pw_poisson_type), INTENT(IN)                  :: poisson_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: density
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v_new
      REAL(dp), INTENT(OUT), OPTIONAL                    :: electric_enthalpy

      CHARACTER(LEN=*), PARAMETER :: routineN = 'solve_mixed_vacuum'

      INTEGER                                            :: handle, ig, neumann_directions, ng
      INTEGER(KIND=int_8)                                :: ngpts
      REAL(dp)                                           :: g_avg, vol_scfac
      TYPE(dct_type), POINTER                            :: dct_env
      TYPE(greens_fn_type), POINTER                      :: green
      TYPE(ps_implicit_type), POINTER                    :: ps_implicit_env
      TYPE(pw_c1d_gs_type)                               :: v_gs
      TYPE(pw_grid_type), POINTER                        :: dct_pw_grid, pw_grid
      TYPE(pw_pool_type), POINTER                        :: pw_pool, pw_pool_xpndd
      TYPE(pw_r3d_rs_type)                               :: density_xpndd, v_new_xpndd

      CALL timeset(routineN, handle)

      ps_implicit_env => poisson_env%implicit_env
      CPASSERT(ALLOCATED(ps_implicit_env%QAinvxBt))
      CPASSERT(ALLOCATED(ps_implicit_env%B_run_ptr))
      CPASSERT(ALLOCATED(ps_implicit_env%B_run_vals))

      IF (ps_implicit_env%use_native_dct_z) THEN
         pw_pool => poisson_env%pw_pools(poisson_env%pw_level)%pool
         pw_grid => pw_pool%pw_grid
         ngpts = 2_int_8*pw_grid%ngpts
         IF (.NOT. ALLOCATED(ps_implicit_env%v_nyq_work)) THEN
            ALLOCATE (ps_implicit_env%v_nyq_work(MAX(1, ps_implicit_env%nxy_local)))
         END IF
         CALL apply_inv_laplace_dct_z(pw_pool, ps_implicit_env, density, v_new, fourpi, &
                                      ps_implicit_env%v_nyq_work)
         g_avg = fourpi*dct_z_weighted_sum(density%array, &
                                             pw_grid%bounds(1, 3), pw_grid%bounds(2, 3))/ngpts
         CALL pw_grid%para%group%sum(g_avg)
         CALL solve_vacuum_constraint_core(poisson_env, ps_implicit_env, pw_grid, v_new, g_avg, &
                                           2.0_dp, "mixed", density_r=density, &
                                           electric_enthalpy=electric_enthalpy)
         CALL timestop(handle)
         RETURN
      END IF

      green => poisson_env%green_fft
      dct_env => ps_implicit_env%dct_env
      dct_pw_grid => poisson_env%dct_pw_grid

      ngpts = dct_pw_grid%ngpts
      neumann_directions = poisson_env%parameters%ps_implicit_params%neumann_directions
      SELECT CASE (neumann_directions)
      CASE (neumannXYZ)
         vol_scfac = 8.0_dp
      CASE (neumannXY, neumannXZ, neumannYZ)
         vol_scfac = 4.0_dp
      CASE (neumannX, neumannY, neumannZ)
         vol_scfac = 2.0_dp
      CASE DEFAULT
         CPABORT("Unsupported neumann_directions in solve_mixed_vacuum.")
      END SELECT

      CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)
      CALL pw_pool_xpndd%create_pw(density_xpndd)
      CALL pw_pool_xpndd%create_pw(v_new_xpndd)

! expand density onto DCT grid and solve v_free = \Delta_DCT^-1 (4 \pi \rho_xpndd)
      CALL pw_expand(neumann_directions, &
                     dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                     dct_env%flipg_stat, dct_env%bounds_shftd, density, density_xpndd)

      ng = SIZE(dct_pw_grid%gsq)
      CALL pw_pool_xpndd%create_pw(v_gs)
      CALL pw_transfer(density_xpndd, v_gs)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(v_gs, green, ng) PRIVATE(ig)
      DO ig = 1, ng
         v_gs%array(ig) = v_gs%array(ig)*green%dct_influence_fn%array(ig)
      END DO
!$OMP END PARALLEL DO
      CALL pw_transfer(v_gs, v_new_xpndd)
      CALL pw_pool_xpndd%give_back_pw(v_gs)

      g_avg = fourpi*accurate_sum(density_xpndd%array)/ngpts
      CALL dct_pw_grid%para%group%sum(g_avg)

      CALL solve_vacuum_constraint_core(poisson_env, ps_implicit_env, dct_pw_grid, v_new_xpndd, &
                                        g_avg, vol_scfac, "mixed", density_r=density_xpndd, &
                                        electric_enthalpy=electric_enthalpy)

! shrink potential back to the original grid
      CALL pw_shrink(neumann_directions, dct_env%dests_shrink, dct_env%srcs_shrink, &
                     dct_env%bounds_local_shftd, v_new_xpndd, v_new)

      CALL pw_pool_xpndd%give_back_pw(density_xpndd)
      CALL pw_pool_xpndd%give_back_pw(v_new_xpndd)
      CALL pw_pool_release(pw_pool_xpndd)

      CALL timestop(handle)

   END SUBROUTINE solve_mixed_vacuum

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
!> \brief  prepare blocks B, Bt, QS, R^-1, v_D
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

      INTEGER :: data_size, handle, i, indx1, indx2, info, j, k, l, lb1, lb2, lb3, n_contacts, &
         n_tiles, n_tiles_tot, neumann_directions, ngpts_local, ub1, ub2, ub3, unit_nr
      INTEGER(KIND=int_8)                                :: ngpts
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: ipiv
      INTEGER, DIMENSION(2, 3)                           :: bounds, bounds_local
      INTEGER, DIMENSION(3)                              :: npts, npts_local
      LOGICAL                                            :: done_preparing, is_vacuum
      REAL(dp)                                           :: tile_sum, tile_volume, vol_scfac
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: Bxunit_vec, test_vec, work_arr
      REAL(dp), ALLOCATABLE, DIMENSION(:, :)             :: QAinvxBt, R
      REAL(dp), CONTIGUOUS, DIMENSION(:), POINTER        :: pw_1d
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(dct_type), POINTER                            :: dct_env
      TYPE(pw_grid_type), POINTER                        :: pw_grid_orig
      TYPE(pw_pool_type), POINTER                        :: pw_pool_xpndd
      TYPE(pw_r3d_rs_type)                               :: pw_in, pw_out
      TYPE(sparse_tile_runs_t), ALLOCATABLE, DIMENSION(:) :: tile_runs

      CALL timeset(routineN, handle)

      pw_grid_orig => pw_pool_orig%pw_grid

      logger => cp_get_default_logger()
      IF (logger%para_env%is_source()) THEN
         unit_nr = cp_logger_get_default_unit_nr(logger, local=.TRUE.)
      ELSE
         unit_nr = -1
      END IF

      SELECT CASE (poisson_params%ps_implicit_params%boundary_condition)
      CASE (MIXED_BC)

         IF (ps_implicit_env%use_native_dct_z) THEN
            ngpts_local = pw_grid_orig%ngpts_local
            ngpts = 2_int_8*pw_grid_orig%ngpts
            npts_local = pw_grid_orig%npts_local
            npts = pw_grid_orig%npts
            bounds_local = pw_grid_orig%bounds_local
            bounds = pw_grid_orig%bounds

            lb1 = bounds_local(1, 1); ub1 = bounds_local(2, 1)
            lb2 = bounds_local(1, 2); ub2 = bounds_local(2, 2)
            lb3 = bounds_local(1, 3); ub3 = bounds_local(2, 3)

            IF (pw_grid_orig%para%blocked) THEN
               data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
            ELSE IF (pw_grid_orig%para%ray_distribution) THEN
               data_size = ps_implicit_checked_int32(INT(ngpts_local, KIND=int_8))
            ELSE
               data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
            END IF

            ps_implicit_env%data_size = data_size
            ps_implicit_env%nxy_local = ps_implicit_checked_int32(INT(npts_local(1), KIND=int_8)* &
                                                                  INT(npts_local(2), KIND=int_8))
            n_contacts = SIZE(ps_implicit_env%contacts)
            n_tiles_tot = 0
            DO j = 1, n_contacts
               n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
            END DO

            ALLOCATE (tile_runs(n_tiles_tot))
            ALLOCATE (ps_implicit_env%QS(n_tiles_tot, n_tiles_tot))
            ALLOCATE (ps_implicit_env%Rinv(n_tiles_tot + 1, n_tiles_tot + 1))
            ALLOCATE (ps_implicit_env%v_D(n_tiles_tot))
            ALLOCATE (ps_implicit_env%osc_frac(n_tiles_tot))
            ALLOCATE (ps_implicit_env%frequency(n_tiles_tot))
            ALLOCATE (ps_implicit_env%phase(n_tiles_tot))

            ALLOCATE (QAinvxBt(data_size, n_tiles_tot))
            ALLOCATE (ps_implicit_env%QAinvxBt_nyq(MAX(1, ps_implicit_env%nxy_local), MAX(1, n_tiles_tot)))
            ps_implicit_env%QAinvxBt_nyq = 0.0_dp
            ALLOCATE (ps_implicit_env%v_nyq_work(MAX(1, ps_implicit_env%nxy_local)))
            ps_implicit_env%v_nyq_work = 0.0_dp
            ALLOCATE (Bxunit_vec(n_tiles_tot))
            ALLOCATE (test_vec(n_tiles_tot))
            ALLOCATE (R(n_tiles_tot + 1, n_tiles_tot + 1))
            ALLOCATE (work_arr(n_tiles_tot + 1), ipiv(n_tiles_tot + 1))

            BLOCK
               INTEGER :: ix, iy, iz, lb3_g, nnz_top, off_t, top_cnt, ub3_g
               INTEGER(KIND=int_8) :: tot_top
               TYPE(sparse_tile_runs_t), ALLOCATABLE, DIMENSION(:) :: top_tiles
               ALLOCATE (top_tiles(n_tiles_tot))
               lb3_g = pw_grid_orig%bounds(1, 3)
               ub3_g = pw_grid_orig%bounds(2, 3)

               indx1 = 1
               DO j = 1, n_contacts
                  n_tiles = ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
                  indx2 = indx1 + n_tiles - 1
                  DO i = 1, n_tiles
                     CALL pw_pool_orig%create_pw(pw_in)
                     CALL pw_copy(ps_implicit_env%contacts(j)%dirichlet_bc%tiles(i)%tile%tile_pw, pw_in)

                     tile_volume = ps_implicit_env%contacts(j)%dirichlet_bc%tiles(i)%tile%volume
                     CALL pw_scale(pw_in, 1.0_dp/(2.0_dp*tile_volume))

                     CALL pw_pool_orig%create_pw(pw_out)
                     IF (ps_implicit_env%nxy_local > 0) THEN
                        CALL apply_inv_laplace_dct_z(pw_pool_orig, ps_implicit_env, pw_in, pw_out, 1.0_dp, &
                                                     ps_implicit_env%QAinvxBt_nyq(:, indx1 + i - 1))
                     ELSE
                        CALL apply_inv_laplace_dct_z(pw_pool_orig, ps_implicit_env, pw_in, pw_out, 1.0_dp)
                     END IF
                     IF (data_size /= 0) THEN
                        pw_1d(1:data_size) => pw_out%array
                        QAinvxBt(:, indx1 + i - 1) = pw_1d(:)
                     END IF

                     IF (data_size /= 0) THEN
                        nnz_top = 0
                        IF (ub3_g >= lb3 .AND. ub3_g <= ub3) THEN
                           nnz_top = COUNT(pw_in%array(:, :, ub3_g) /= 0.0_dp)
                        END IF
                        ALLOCATE (top_tiles(indx1 + i - 1)%r_start(nnz_top))
                        ALLOCATE (top_tiles(indx1 + i - 1)%r_vals(nnz_top))
                        top_cnt = 0
                        IF (nnz_top > 0) THEN
                           DO iy = lb2, ub2
                              DO ix = lb1, ub1
                                 IF (pw_in%array(ix, iy, ub3_g) /= 0.0_dp) THEN
                                    top_cnt = top_cnt + 1
                                    top_tiles(indx1 + i - 1)%r_start(top_cnt) = (ix - lb1 + 1) + &
                                                                                (iy - lb2)*npts_local(1)
                                    top_tiles(indx1 + i - 1)%r_vals(top_cnt) = pw_in%array(ix, iy, ub3_g)
                                 END IF
                              END DO
                           END DO
                        END IF

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(pw_in, lb3, ub3, lb3_g) PRIVATE(iz) SCHEDULE(STATIC)
                        DO iz = lb3, ub3
                           IF (iz /= lb3_g) THEN
                              pw_in%array(:, :, iz) = 2.0_dp*pw_in%array(:, :, iz)
                           END IF
                        END DO
!$OMP END PARALLEL DO
                        pw_1d(1:data_size) => pw_in%array
                        CALL pack_sparse_B_tile(pw_1d, tile_runs(indx1 + i - 1), tile_sum)
                        IF (nnz_top > 0) tile_sum = tile_sum + SUM(top_tiles(indx1 + i - 1)%r_vals)
                        Bxunit_vec(indx1 + i - 1) = tile_sum/ngpts
                     ELSE
                        ALLOCATE (top_tiles(indx1 + i - 1)%r_start(0))
                        ALLOCATE (top_tiles(indx1 + i - 1)%r_vals(0))
                        Bxunit_vec(indx1 + i - 1) = 0.0_dp
                     END IF

                     ps_implicit_env%v_D(indx1 + i - 1) = -1.0_dp*ps_implicit_env%contacts(j)%dirichlet_bc%v_D
                     ps_implicit_env%osc_frac(indx1 + i - 1) = ps_implicit_env%contacts(j)%dirichlet_bc%osc_frac
                     ps_implicit_env%frequency(indx1 + i - 1) = ps_implicit_env%contacts(j)%dirichlet_bc%frequency
                     ps_implicit_env%phase(indx1 + i - 1) = ps_implicit_env%contacts(j)%dirichlet_bc%phase

                     CALL pw_pool_orig%give_back_pw(pw_in)
                     CALL pw_pool_orig%give_back_pw(pw_out)
                  END DO
                  indx1 = indx2 + 1
               END DO

               ALLOCATE (ps_implicit_env%B_top_ptr(n_tiles_tot + 1))
               tot_top = 0_int_8
               ps_implicit_env%B_top_ptr(1) = 1_int_8
               DO i = 1, n_tiles_tot
                  tot_top = tot_top + SIZE(top_tiles(i)%r_vals, KIND=int_8)
                  ps_implicit_env%B_top_ptr(i + 1) = tot_top + 1_int_8
               END DO
               ALLOCATE (ps_implicit_env%B_top_idx(tot_top))
               ALLOCATE (ps_implicit_env%B_top_vals(tot_top))
               off_t = 0
               DO i = 1, n_tiles_tot
                  nnz_top = SIZE(top_tiles(i)%r_vals)
                  IF (nnz_top > 0) THEN
                     ps_implicit_env%B_top_idx(off_t + 1:off_t + nnz_top) = top_tiles(i)%r_start(:)
                     ps_implicit_env%B_top_vals(off_t + 1:off_t + nnz_top) = top_tiles(i)%r_vals(:)
                     off_t = off_t + nnz_top
                  END IF
               END DO
               DEALLOCATE (top_tiles)
            END BLOCK

            CALL finalize_sparse_B_and_QS(ps_implicit_env, tile_runs, QAinvxBt, Bxunit_vec, &
                                          pw_grid_orig)
            BLOCK
               INTEGER :: top_any
               REAL(dp), ALLOCATABLE, DIMENSION(:) :: Bxv_top
               top_any = MERGE(1, 0, SIZE(ps_implicit_env%B_top_vals) > 0)
               CALL pw_grid_orig%para%group%sum(top_any)
               IF (n_tiles_tot > 0 .AND. top_any > 0) THEN
                  ALLOCATE (Bxv_top(n_tiles_tot))
                  DO i = 1, n_tiles_tot
                     Bxv_top = 0.0_dp
                     IF (ps_implicit_env%nxy_local > 0 .AND. SIZE(ps_implicit_env%B_top_vals) > 0) THEN
                        CALL apply_B_top_nyq(ps_implicit_env, ps_implicit_env%QAinvxBt_nyq(:, i), Bxv_top)
                     END IF
                     CALL pw_grid_orig%para%group%sum(Bxv_top)
                     ps_implicit_env%QS(:, i) = ps_implicit_env%QS(:, i) - Bxv_top(:)
                  END DO
                  DEALLOCATE (Bxv_top)
               END IF
            END BLOCK
            DEALLOCATE (tile_runs)

            R = 0.0_dp
            R(1:n_tiles_tot, 1:n_tiles_tot) = ps_implicit_env%QS
            R(1:n_tiles_tot, n_tiles_tot + 1) = Bxunit_vec
            R(n_tiles_tot + 1, 1:n_tiles_tot) = Bxunit_vec
            ps_implicit_env%Rinv(:, :) = R
            CALL DGETRF(n_tiles_tot + 1, n_tiles_tot + 1, ps_implicit_env%Rinv, n_tiles_tot + 1, ipiv, info)
            IF (info /= 0) &
               CALL cp_abort(__LOCATION__, &
                             "R is (nearly) singular! Either two Dirichlet constraints are identical or "// &
                             "you need to reduce the number of tiles.")
            CALL DGETRI(n_tiles_tot + 1, ps_implicit_env%Rinv, n_tiles_tot + 1, ipiv, work_arr, n_tiles_tot + 1, info)
            IF (info /= 0) &
               CPABORT("Inversion of R failed!")

            CALL MOVE_ALLOC(QAinvxBt, ps_implicit_env%QAinvxBt)
            DEALLOCATE (Bxunit_vec, test_vec, R, work_arr, ipiv)

            done_preparing = .TRUE.
            CALL pw_grid_orig%para%group%sum(done_preparing)
            IF ((unit_nr > 0) .AND. done_preparing) THEN
               WRITE (unit_nr, "(T3,A,/,T3,A,/,A)") "POISSON| ... Done. ", REPEAT('-', 78)
            END IF
         ELSE

         ngpts_local = dct_pw_grid%ngpts_local
         ngpts = dct_pw_grid%ngpts
         npts_local = dct_pw_grid%npts_local
         npts = dct_pw_grid%npts
         bounds_local = dct_pw_grid%bounds_local
         bounds = dct_pw_grid%bounds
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

! evaluate indices for converting 3D arrays into 1D arrays
         lb1 = bounds_local(1, 1); ub1 = bounds_local(2, 1)
         lb2 = bounds_local(1, 2); ub2 = bounds_local(2, 2)
         lb3 = bounds_local(1, 3); ub3 = bounds_local(2, 3)

         IF (dct_pw_grid%para%blocked) THEN
            data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
         ELSE IF (dct_pw_grid%para%ray_distribution) THEN
            data_size = ps_implicit_checked_int32(INT(ngpts_local, KIND=int_8))
         ELSE ! parallel run with np = 1
            data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
         END IF

         ps_implicit_env%data_size = data_size
         is_vacuum = mixed_vacuum(poisson_params)

         n_contacts = SIZE(ps_implicit_env%contacts)
         n_tiles_tot = 0
         DO j = 1, n_contacts
            n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
         END DO

         IF (.NOT. is_vacuum) THEN
            ALLOCATE (ps_implicit_env%idx_1dto3d(data_size))
            l = 1
            ! Suppress OpenMP (at least the Intel compiler has an issue here)
            ! An automatic OpenMP parallelization of this loop might be tricky
            ! because of the l incrementation
!$OMP PARALLEL IF(.FALSE.)
!$OMP DO
            DO k = lb3, ub3
               DO j = lb2, ub2
                  DO i = lb1, ub1
                     ps_implicit_env%idx_1dto3d(l) = (i - lb1 + 1) + &
                                                     (j - lb2)*npts_local(1) + &
                                                     (k - lb3)*npts_local(1)*npts_local(2)
                     l = l + 1
                  END DO
               END DO
            END DO
!$OMP END DO
!$OMP END PARALLEL
            ALLOCATE (ps_implicit_env%B(n_tiles_tot, data_size))
            ALLOCATE (ps_implicit_env%Bt(data_size, n_tiles_tot))
         ELSE
            ALLOCATE (tile_runs(n_tiles_tot))
         END IF
         ALLOCATE (ps_implicit_env%QS(n_tiles_tot, n_tiles_tot))
         ALLOCATE (ps_implicit_env%Rinv(n_tiles_tot + 1, n_tiles_tot + 1))
         ALLOCATE (ps_implicit_env%v_D(n_tiles_tot))
         ALLOCATE (ps_implicit_env%osc_frac(n_tiles_tot))
         ALLOCATE (ps_implicit_env%frequency(n_tiles_tot))
         ALLOCATE (ps_implicit_env%phase(n_tiles_tot))

         ALLOCATE (QAinvxBt(data_size, n_tiles_tot))
         ALLOCATE (Bxunit_vec(n_tiles_tot))
         ALLOCATE (test_vec(n_tiles_tot))
         ALLOCATE (R(n_tiles_tot + 1, n_tiles_tot + 1))
         ALLOCATE (work_arr(n_tiles_tot + 1), ipiv(n_tiles_tot + 1)) ! LAPACK work and ipiv arrays

! prepare pw_pool for evaluating inverse Laplacian of tile_pw's using DCT
         CALL pw_pool_create(pw_pool_xpndd, pw_grid=dct_pw_grid)

! set up B, B^t (or sparse B_run_* in vacuum), (\Delta^-1)*B^t
         indx1 = 1
         DO j = 1, n_contacts
            n_tiles = ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
            indx2 = indx1 + n_tiles - 1
            DO i = 1, n_tiles

               CALL pw_pool_xpndd%create_pw(pw_in)
               CALL pw_expand(neumann_directions, &
                              dct_env%recv_msgs_bnds, dct_env%dests_expand, dct_env%srcs_expand, &
                              dct_env%flipg_stat, dct_env%bounds_shftd, &
                              ps_implicit_env%contacts(j)%dirichlet_bc%tiles(i)%tile%tile_pw, pw_in)

               tile_volume = ps_implicit_env%contacts(j)%dirichlet_bc%tiles(i)%tile%volume
               CALL pw_scale(pw_in, 1.0_dp/(vol_scfac*tile_volume)) ! normalize tile_pw
               IF (is_vacuum) THEN
                  IF (data_size /= 0) THEN
                     pw_1d(1:data_size) => pw_in%array
                     CALL pack_sparse_B_tile(pw_1d, tile_runs(indx1 + i - 1), tile_sum)
                     Bxunit_vec(indx1 + i - 1) = tile_sum/ngpts
                  ELSE
                     Bxunit_vec(indx1 + i - 1) = 0.0_dp
                  END IF
               ELSE
                  ps_implicit_env%Bt(ps_implicit_env%idx_1dto3d, indx1 + i - 1) = RESHAPE(pw_in%array, [data_size])
               END IF

               CALL pw_pool_xpndd%create_pw(pw_out)
               CALL apply_inv_laplace_operator_dct(pw_pool_xpndd, green, pw_in, pw_out)
               IF (is_vacuum) THEN
                  IF (data_size /= 0) THEN
                     pw_1d(1:data_size) => pw_out%array
                     QAinvxBt(:, indx1 + i - 1) = pw_1d(:)
                  END IF
               ELSE
                  QAinvxBt(ps_implicit_env%idx_1dto3d, indx1 + i - 1) = RESHAPE(pw_out%array, [data_size])
               END IF
               ! the electrostatic potential has opposite sign by internal convention
               ps_implicit_env%v_D(indx1 + i - 1) = -1.0_dp*ps_implicit_env%contacts(j)%dirichlet_bc%v_D
               ps_implicit_env%osc_frac(indx1 + i - 1) = ps_implicit_env%contacts(j)%dirichlet_bc%osc_frac
               ps_implicit_env%frequency(indx1 + i - 1) = ps_implicit_env%contacts(j)%dirichlet_bc%frequency
               ps_implicit_env%phase(indx1 + i - 1) = ps_implicit_env%contacts(j)%dirichlet_bc%phase

               CALL pw_pool_xpndd%give_back_pw(pw_in)
               CALL pw_pool_xpndd%give_back_pw(pw_out)
            END DO
            indx1 = indx2 + 1
         END DO

         IF (is_vacuum) THEN
            CALL finalize_sparse_B_and_QS(ps_implicit_env, tile_runs, QAinvxBt, Bxunit_vec, &
                                          pw_grid_orig)
            DEALLOCATE (tile_runs)
         ELSE
            ps_implicit_env%B(:, :) = TRANSPOSE(ps_implicit_env%Bt)

! evaluate QS = - B*(\Delta^-1)*B^t
            IF (data_size /= 0) THEN
               CALL DGEMM('N', 'N', n_tiles_tot, n_tiles_tot, data_size, &
                          -1.0_dp, ps_implicit_env%B, n_tiles_tot, QAinvxBt, &
                          data_size, 0.0_dp, ps_implicit_env%QS, n_tiles_tot)
            ELSE
               ps_implicit_env%QS = 0.0_dp
            END IF
            CALL pw_grid_orig%para%group%sum(ps_implicit_env%QS)

! evaluate B*1
            Bxunit_vec(:) = SUM(ps_implicit_env%B, 2)/ngpts
            CALL pw_grid_orig%para%group%sum(Bxunit_vec)
         END IF
! set up R = [QS B*1; (B*1)^t 0]
         R = 0.0_dp
         R(1:n_tiles_tot, 1:n_tiles_tot) = ps_implicit_env%QS
         R(1:n_tiles_tot, n_tiles_tot + 1) = Bxunit_vec
         R(n_tiles_tot + 1, 1:n_tiles_tot) = Bxunit_vec
! evaluate R^(-1)
         ps_implicit_env%Rinv(:, :) = R
         CALL DGETRF(n_tiles_tot + 1, n_tiles_tot + 1, ps_implicit_env%Rinv, n_tiles_tot + 1, ipiv, info)
         IF (info /= 0) &
            CALL cp_abort(__LOCATION__, &
                          "R is (nearly) singular! Either two Dirichlet constraints are identical or "// &
                          "you need to reduce the number of tiles.")
         CALL DGETRI(n_tiles_tot + 1, ps_implicit_env%Rinv, n_tiles_tot + 1, ipiv, work_arr, n_tiles_tot + 1, info)
         IF (info /= 0) &
            CPABORT("Inversion of R failed!")

         ! the direct vacuum solver keeps (\Delta_DCT^-1)*B^t and sparse B_run_*
         IF (is_vacuum) THEN
            CALL MOVE_ALLOC(QAinvxBt, ps_implicit_env%QAinvxBt)
         ELSE
            DEALLOCATE (QAinvxBt)
         END IF
         DEALLOCATE (Bxunit_vec, R, work_arr, ipiv)
         CALL pw_pool_release(pw_pool_xpndd)

         done_preparing = .TRUE.
         CALL pw_grid_orig%para%group%sum(done_preparing)
         IF ((unit_nr > 0) .AND. done_preparing) THEN
            WRITE (unit_nr, "(T3,A,/,T3,A,/,A)") "POISSON| ... Done. ", REPEAT('-', 78)
         END IF
         END IF

      CASE (MIXED_PERIODIC_BC)

         ngpts_local = pw_grid_orig%ngpts_local
         ngpts = pw_grid_orig%ngpts
         npts_local = pw_grid_orig%npts_local
         npts = pw_grid_orig%npts
         bounds_local = pw_grid_orig%bounds_local
         bounds = pw_grid_orig%bounds
         dct_env => ps_implicit_env%dct_env

! evaluate indices for converting 3D arrays into 1D arrays
         lb1 = bounds_local(1, 1); ub1 = bounds_local(2, 1)
         lb2 = bounds_local(1, 2); ub2 = bounds_local(2, 2)
         lb3 = bounds_local(1, 3); ub3 = bounds_local(2, 3)

         IF (pw_grid_orig%para%blocked) THEN
            data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
         ELSE IF (pw_grid_orig%para%ray_distribution) THEN
            data_size = ps_implicit_checked_int32(INT(ngpts_local, KIND=int_8))
         ELSE ! parallel run with np = 1
            data_size = ps_implicit_checked_int32(PRODUCT(INT(npts_local, KIND=int_8)))
         END IF

         ps_implicit_env%data_size = data_size
         is_vacuum = mixed_periodic_vacuum(poisson_params)

         n_contacts = SIZE(ps_implicit_env%contacts)
         n_tiles_tot = 0
         DO j = 1, n_contacts
            n_tiles_tot = n_tiles_tot + ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
         END DO

         IF (.NOT. is_vacuum) THEN
            ALLOCATE (ps_implicit_env%idx_1dto3d(data_size))
            l = 1
            ! Suppress OpenMP (at least the Intel compiler has an issue here)
            ! An automatic OpenMP parallelization of this loop might be tricky
            ! because of the l incrementation
!$OMP PARALLEL IF(.FALSE.)
!$OMP DO
            DO k = lb3, ub3
               DO j = lb2, ub2
                  DO i = lb1, ub1
                     ps_implicit_env%idx_1dto3d(l) = (i - lb1 + 1) + &
                                                     (j - lb2)*npts_local(1) + &
                                                     (k - lb3)*npts_local(1)*npts_local(2)
                     l = l + 1
                  END DO
               END DO
            END DO
!$OMP END DO
!$OMP END PARALLEL
            ALLOCATE (ps_implicit_env%B(n_tiles_tot, data_size))
            ALLOCATE (ps_implicit_env%Bt(data_size, n_tiles_tot))
         ELSE
            ALLOCATE (tile_runs(n_tiles_tot))
         END IF
         ALLOCATE (ps_implicit_env%QS(n_tiles_tot, n_tiles_tot))
         ALLOCATE (ps_implicit_env%Rinv(n_tiles_tot + 1, n_tiles_tot + 1))
         ALLOCATE (ps_implicit_env%v_D(n_tiles_tot))
         ALLOCATE (ps_implicit_env%osc_frac(n_tiles_tot))
         ALLOCATE (ps_implicit_env%frequency(n_tiles_tot))
         ALLOCATE (ps_implicit_env%phase(n_tiles_tot))

         ALLOCATE (QAinvxBt(data_size, n_tiles_tot))
         ALLOCATE (Bxunit_vec(n_tiles_tot))
         ALLOCATE (test_vec(n_tiles_tot))
         ALLOCATE (R(n_tiles_tot + 1, n_tiles_tot + 1))
         ALLOCATE (work_arr(n_tiles_tot + 1), ipiv(n_tiles_tot + 1))

! set up B, B^t (or sparse B_run_* in vacuum), (\Delta^-1)*B^t
         indx1 = 1
         DO j = 1, n_contacts
            n_tiles = ps_implicit_env%contacts(j)%dirichlet_bc%n_tiles
            indx2 = indx1 + n_tiles - 1
            DO i = 1, n_tiles
               CALL pw_pool_orig%create_pw(pw_in)
               CALL pw_copy(ps_implicit_env%contacts(j)%dirichlet_bc%tiles(i)%tile%tile_pw, pw_in)

               tile_volume = ps_implicit_env%contacts(j)%dirichlet_bc%tiles(i)%tile%volume
               CALL pw_scale(pw_in, 1.0_dp/tile_volume) ! normalize tile_pw
               IF (is_vacuum) THEN
                  IF (data_size /= 0) THEN
                     pw_1d(1:data_size) => pw_in%array
                     CALL pack_sparse_B_tile(pw_1d, tile_runs(indx1 + i - 1), tile_sum)
                     Bxunit_vec(indx1 + i - 1) = tile_sum/ngpts
                  ELSE
                     Bxunit_vec(indx1 + i - 1) = 0.0_dp
                  END IF
               ELSE
                  ps_implicit_env%Bt(ps_implicit_env%idx_1dto3d, indx1 + i - 1) = RESHAPE(pw_in%array, [data_size])
               END IF

               CALL pw_pool_orig%create_pw(pw_out)
               CALL apply_inv_laplace_operator_fft(pw_pool_orig, green, pw_in, pw_out)
               IF (is_vacuum) THEN
                  IF (data_size /= 0) THEN
                     pw_1d(1:data_size) => pw_out%array
                     QAinvxBt(:, indx1 + i - 1) = pw_1d(:)
                  END IF
               ELSE
                  QAinvxBt(ps_implicit_env%idx_1dto3d, indx1 + i - 1) = RESHAPE(pw_out%array, [data_size])
               END IF
               ! the electrostatic potential has opposite sign by internal convention
               ps_implicit_env%v_D(indx1 + i - 1) = -1.0_dp*ps_implicit_env%contacts(j)%dirichlet_bc%v_D
               ps_implicit_env%osc_frac(indx1 + i - 1) = ps_implicit_env%contacts(j)%dirichlet_bc%osc_frac
               ps_implicit_env%frequency(indx1 + i - 1) = ps_implicit_env%contacts(j)%dirichlet_bc%frequency
               ps_implicit_env%phase(indx1 + i - 1) = ps_implicit_env%contacts(j)%dirichlet_bc%phase

               CALL pw_pool_orig%give_back_pw(pw_in)
               CALL pw_pool_orig%give_back_pw(pw_out)
            END DO
            indx1 = indx2 + 1
         END DO

         IF (is_vacuum) THEN
            CALL finalize_sparse_B_and_QS(ps_implicit_env, tile_runs, QAinvxBt, Bxunit_vec, &
                                          pw_grid_orig)
            DEALLOCATE (tile_runs)
         ELSE
            ps_implicit_env%B(:, :) = TRANSPOSE(ps_implicit_env%Bt)

! evaluate QS = - B*(\Delta^-1)*B^t
            IF (data_size /= 0) THEN
               CALL DGEMM('N', 'N', n_tiles_tot, n_tiles_tot, data_size, &
                          -1.0_dp, ps_implicit_env%B, n_tiles_tot, QAinvxBt, &
                          data_size, 0.0_dp, ps_implicit_env%QS, n_tiles_tot)
            ELSE
               ps_implicit_env%QS = 0.0_dp
            END IF
            CALL pw_grid_orig%para%group%sum(ps_implicit_env%QS)

! evaluate B*1
            Bxunit_vec(:) = SUM(ps_implicit_env%B, 2)/ngpts
            CALL pw_grid_orig%para%group%sum(Bxunit_vec)
         END IF
! set up R = [QS B*1; (B*1)^t 0]
         R = 0.0_dp
         R(1:n_tiles_tot, 1:n_tiles_tot) = ps_implicit_env%QS
         R(1:n_tiles_tot, n_tiles_tot + 1) = Bxunit_vec
         R(n_tiles_tot + 1, 1:n_tiles_tot) = Bxunit_vec
! evaluate R^(-1)
         ps_implicit_env%Rinv(:, :) = R
         CALL DGETRF(n_tiles_tot + 1, n_tiles_tot + 1, ps_implicit_env%Rinv, n_tiles_tot + 1, ipiv, info)
         IF (info /= 0) &
            CALL cp_abort(__LOCATION__, &
                          "R is (nearly) singular! Either two Dirichlet constraints are identical or "// &
                          "you need to reduce the number of tiles.")
         CALL DGETRI(n_tiles_tot + 1, ps_implicit_env%Rinv, n_tiles_tot + 1, ipiv, work_arr, n_tiles_tot + 1, info)
         IF (info /= 0) &
            CPABORT("Inversion of R failed!")

         ! the direct vacuum solver keeps (\Delta^-1)*B^t and sparse B_run_*
         IF (is_vacuum) THEN
            CALL MOVE_ALLOC(QAinvxBt, ps_implicit_env%QAinvxBt)
            CALL build_g_conj_map(pw_grid_orig, ps_implicit_env%g_conj_idx, &
                                  ps_implicit_env%has_g_conj)
         ELSE
            DEALLOCATE (QAinvxBt)
         END IF
         DEALLOCATE (Bxunit_vec, R, work_arr, ipiv)

         done_preparing = .TRUE.
         CALL pw_grid_orig%para%group%sum(done_preparing)
         IF ((unit_nr > 0) .AND. done_preparing) THEN
            WRITE (unit_nr, "(T3,A,/,T3,A,/,A)") "POISSON| ... Done. ", REPEAT('-', 78)
         END IF

      CASE (PERIODIC_BC, NEUMANN_BC)

         ALLOCATE (ps_implicit_env%idx_1dto3d(1))
         ALLOCATE (ps_implicit_env%B(1, 1))
         ALLOCATE (ps_implicit_env%Bt(1, 1))
         ALLOCATE (ps_implicit_env%QS(1, 1))
         ALLOCATE (ps_implicit_env%Rinv(1, 1))
         ALLOCATE (ps_implicit_env%v_D(1))
         ALLOCATE (ps_implicit_env%osc_frac(1))
         ALLOCATE (ps_implicit_env%frequency(1))
         ALLOCATE (ps_implicit_env%phase(1))

         ps_implicit_env%idx_1dto3d = 1
         ps_implicit_env%B = 0.0_dp
         ps_implicit_env%Bt = 0.0_dp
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
      REAL(dp), DIMENSION(:, :, :), INTENT(IN)           :: Btxlambda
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
      ehartree_rho = accurate_sum(density%array*v%array)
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
      pres_error = accurate_sum(QAinvxres_new%array(:, :, :)**2)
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
      pres_error = accurate_sum(QAinvxres_new%array(:, :, :)**2)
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
!> \brief  reports the direct vacuum Schur solve constraint residual ||B*v - v_D||_inf
!> \param cstr_error maximum constraint residual over all Dirichlet tiles
!> \param outp_unit output unit
! **************************************************************************************************
   SUBROUTINE ps_implicit_output_direct(cstr_error, outp_unit)

      REAL(dp), INTENT(IN)                               :: cstr_error
      INTEGER, INTENT(OUT)                               :: outp_unit

      CHARACTER(LEN=*), PARAMETER :: routineN = 'ps_implicit_output_direct'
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
         IF (outp_unit > 0) THEN
            WRITE (outp_unit, '(T3,A)') &
               "POISSON| direct              cstr error        E_hartree    delta E"
            WRITE (outp_unit, '(T3,A,10X,E13.4)', ADVANCE='NO') &
               "POISSON| direct", cstr_error
         END IF
      END IF

      CALL timestop(handle)

   END SUBROUTINE ps_implicit_output_direct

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

END MODULE ps_implicit_methods
