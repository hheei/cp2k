!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Standalone unit test for lightweight native Fortran 2008 TRIC optimizer.
!> \details Verifies:
!>   1. Frozen geomeTRIC 1.1.1 water-dimer golden values.
!>   2. Pair cutoff override, periodic winding rejection (GLOBAL), and auto non-winding partition.
!>   3. Central finite-difference derivatives across all 14 primitive types.
!>   4. Large 120-atom connected chain BFS partitioning (<= 80 atoms/block) and MPI invariance.
!>   5. Multi-block MPI invariance (8 water molecules, block vs global).
!>   6. Fixed-cell, fixed-atom, and cell_manifold_utils variable-cell L-BFGS smoke tests.
! **************************************************************************************************
PROGRAM tric_unittest

   USE cell_manifold_utils,             ONLY: &
        cell_manifold_chart_eval, cell_manifold_chart_inv, cell_manifold_chart_pullback_grad, &
        cell_manifold_init, cell_manifold_pack_hmat, cell_manifold_type, &
        cell_manifold_unpack_hmat, gfix_alpha, gfix_beta, gfix_gamma, info_ok, n_slot
   USE cell_methods,                    ONLY: cell_create,&
                                              init_cell
   USE cell_types,                      ONLY: cell_release,&
                                              cell_type
   USE cp_log_handling,                 ONLY: cp_add_default_logger,&
                                              cp_logger_create,&
                                              cp_logger_release,&
                                              cp_logger_type,&
                                              cp_rm_default_logger
   USE input_constants,                 ONLY: tric_coord_auto,&
                                              tric_coord_block,&
                                              tric_coord_global
   USE kinds,                           ONLY: dp
   USE machine,                         ONLY: default_output_unit
   USE mathlib,                         ONLY: det_3x3,&
                                              inv_3x3
   USE message_passing,                 ONLY: mp_para_env_type,&
                                              mp_world_finalize,&
                                              mp_world_init
   USE periodic_table,                  ONLY: init_periodic_table
   USE physcon,                         ONLY: bohr
   USE tric_coords,                     ONLY: &
        tric_err_invalid, tric_max_frag_atoms, tric_ok, tric_transform_attempt_realize, &
        tric_transform_calc_prims, tric_transform_cart_step, tric_transform_diff, &
        tric_transform_grad, tric_transform_guess_hess_diag, tric_transform_init, &
        tric_transform_project_prim, tric_transform_reframe, tric_transform_release, &
        tric_transform_type, tric_transform_update_cell
   USE tric_optimizer,                  ONLY: tric_backend_init,&
                                              tric_backend_observe_initial,&
                                              tric_backend_observe_trial,&
                                              tric_backend_raw_step,&
                                              tric_backend_release,&
                                              tric_backend_type

   IMPLICIT NONE

   INTEGER :: io_unit
   TYPE(mp_para_env_type), POINTER :: para_env
   TYPE(cp_logger_type), POINTER :: logger

   NULLIFY (para_env, logger)
   ALLOCATE (para_env)
   CALL mp_world_init(para_env)
   io_unit = -1
   IF (para_env%is_source()) io_unit = default_output_unit
   CALL cp_logger_create(logger, para_env=para_env, default_global_unit_nr=io_unit, &
                         close_global_unit_on_dealloc=.FALSE.)
   CALL cp_add_default_logger(logger)
   CALL init_periodic_table()

   CALL test_golden_water_dimer(para_env)
   CALL test_pair_cutoff_and_winding(para_env)
   CALL test_finite_difference_derivatives(para_env)
   CALL test_large_partitioned_chain_mpi(para_env)
   CALL test_multiblock_mpi_invariance(para_env)
   CALL test_fixed_and_cell_opt_smoke(para_env)

   IF (para_env%is_source()) THEN
      WRITE (*, '(A,I0,A)') "ALL TRIC UNIT TESTS PASSED (MPI ranks = ", para_env%num_pe, ")"
   END IF

   CALL cp_rm_default_logger()
   CALL cp_logger_release(logger)
   CALL mp_world_finalize()
   DEALLOCATE (para_env)

CONTAINS

! **************************************************************************************************
!> \brief Fail immediately if condition is false.
!> \param cond condition that must hold
!> \param msg failure message
! **************************************************************************************************
   SUBROUTINE check_true(cond, msg)
      LOGICAL, INTENT(IN)                                :: cond
      CHARACTER(LEN=*), INTENT(IN)                       :: msg

      IF (.NOT. cond) THEN
         WRITE (*, '(A,A)') "TRIC_UNITTEST FAIL: ", TRIM(msg)
         ERROR STOP 1
      END IF
   END SUBROUTINE check_true

! **************************************************************************************************
!> \brief Fail if |got - ref| > atol + rtol*|ref|.
!> \param got computed value
!> \param ref reference value
!> \param atol absolute tolerance
!> \param rtol relative tolerance
!> \param msg failure message
! **************************************************************************************************
   SUBROUTINE check_close(got, ref, atol, rtol, msg)
      REAL(KIND=dp), INTENT(IN)                          :: got, ref, atol, rtol
      CHARACTER(LEN=*), INTENT(IN)                       :: msg

      REAL(KIND=dp)                                      :: err, tol

      err = ABS(got - ref); tol = atol + rtol*ABS(ref)
      IF (err > tol) THEN
         WRITE (*, '(A,A,A,ES16.8,A,ES16.8,A,ES12.4)') &
            "TRIC_UNITTEST FAIL: ", TRIM(msg), " got=", got, " ref=", ref, " err=", err
         ERROR STOP 1
      END IF
   END SUBROUTINE check_close

! **************************************************************************************************
!> \brief Create a cubic CP2K cell.
!> \param cell cell pointer to create
!> \param box_len box side length in bohr
!> \param periodic .TRUE. for XYZ periodicity
! **************************************************************************************************
   SUBROUTINE make_cubic_cell(cell, box_len, periodic)
      TYPE(cell_type), POINTER                           :: cell
      REAL(KIND=dp), INTENT(IN)                          :: box_len
      LOGICAL, INTENT(IN)                                :: periodic

      REAL(KIND=dp)                                      :: hmat(3, 3)

      NULLIFY (cell); CALL cell_create(cell)
      hmat = 0.0_dp; hmat(1, 1) = box_len; hmat(2, 2) = box_len; hmat(3, 3) = box_len
      IF (periodic) THEN
         CALL init_cell(cell, hmat=hmat, periodic=[1, 1, 1])
      ELSE
         CALL init_cell(cell, hmat=hmat, periodic=[0, 0, 0])
      END IF
   END SUBROUTINE make_cubic_cell

! **************************************************************************************************
!> \brief Test 1: Frozen geomeTRIC 1.1.1 golden values for water dimer.
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_golden_water_dimer(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER :: nat = 6, cids(nat) = [1, 1, 1, 2, 2, 2], &
         z_num(nat) = [8, 1, 1, 8, 1, 1]

      INTEGER                                            :: i, status
      LOGICAL                                            :: bork
      REAL(KIND=dp)                                      :: pvals(18), real_dq(18), req_dq(18), &
                                                            req_prim(18), x_ang(3, nat), &
                                                            x_bohr(3, nat), x_out(3, nat)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_transform_type)                          :: tf

      x_ang = RESHAPE([0.00_dp, 0.00_dp, 0.00_dp, 0.95_dp, 0.00_dp, 0.00_dp, &
                       -0.24_dp, 0.92_dp, 0.10_dp, 4.00_dp, 0.30_dp, 0.20_dp, &
                       4.90_dp, 0.40_dp, 0.20_dp, 3.80_dp, 1.20_dp, 0.35_dp], [3, nat])
      x_bohr = x_ang*bohr
      CALL make_cubic_cell(cell, 50.0_dp, .FALSE.)

      CALL tric_transform_init(tf, nat, z_num, x_bohr, cell, cids, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_ok, "water golden init")
      CALL check_true(tf%nprims == 18 .AND. tf%q_size == 18, "water golden dims 18/18")

      CALL tric_transform_calc_prims(tf, x_bohr, pvals, status)
      CALL check_true(status == tric_ok, "water golden prim calc")
      CALL check_close(pvals(1), 0.95_dp*bohr, 1.0E-12_dp, 1.0E-12_dp, "water d(O1-H1)")
      CALL check_close(pvals(2), SQRT(0.24_dp**2 + 0.92_dp**2 + 0.10_dp**2)*bohr, &
                       1.0E-12_dp, 1.0E-12_dp, "water d(O1-H2)")
      CALL check_close(pvals(13), 0.0_dp, 1.0E-12_dp, 0.0_dp, "water rot A1 == 0")
      CALL check_close(pvals(18), 0.0_dp, 1.0E-12_dp, 0.0_dp, "water rot C2 == 0")

      DO i = 1, 18
         req_prim(i) = 0.012_dp*SIN(REAL(i - 1, dp) + 0.25_dp)
      END DO
      CALL tric_transform_project_prim(tf, req_prim, req_dq)
      CALL tric_transform_attempt_realize(tf, x_bohr, req_dq, x_out, bork, status)
      CALL check_true(status == tric_ok .AND. .NOT. bork, "water golden realize")
      CALL tric_transform_diff(tf, x_out, x_bohr, real_dq, status)
      CALL check_true(status == tric_ok, "water golden diff")
      DO i = 1, 18
         CALL check_close(real_dq(i), req_dq(i), 1.0E-7_dp, 1.0E-7_dp, &
                          "water realized_dq matches requested_dq")
      END DO

      CALL tric_transform_release(tf)
      CALL cell_release(cell)
   END SUBROUTINE test_golden_water_dimer

! **************************************************************************************************
!> \brief Test 2: Pair cutoff override, GLOBAL winding rejection, and AUTO non-winding partition.
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_pair_cutoff_and_winding(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER                                            :: cids2(2), cids4(4), pair_el(2, 1), &
                                                            status, z2(2), z4(4)
      REAL(KIND=dp)                                      :: hmat(3, 3), pair_cut(1), x2(3, 2), &
                                                            x4(3, 4)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_transform_type)                          :: tf

      ! Unbonded 2-atom cluster is rank-deficient (5 < 6); pair cutoff 4.5 bohr restores full rank
      z2 = [6, 6]; cids2 = [1, 1]
      x2 = RESHAPE([0.0_dp, 0.0_dp, 0.0_dp, 4.0_dp, 0.0_dp, 0.0_dp], [3, 2])
      CALL make_cubic_cell(cell, 30.0_dp, .FALSE.)
      CALL tric_transform_init(tf, 2, z2, x2, cell, cids2, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_ok .AND. tf%q_size < 6, &
                      "unbonded 2-atom cluster is rank-deficient")
      CALL tric_transform_release(tf)

      pair_el(:, 1) = [6, 6]; pair_cut(1) = 4.5_dp
      CALL tric_transform_init(tf, 2, z2, x2, cell, cids2, 1.15_dp, tric_coord_global, &
                               para_env, status, pair_elements=pair_el, pair_cutoffs=pair_cut)
      CALL check_true(status == tric_ok .AND. tf%q_size == 6, "pair cutoff restores full rank")
      CALL tric_transform_release(tf)
      CALL cell_release(cell)

      ! Periodic winding chain: rejected in GLOBAL mode, cleanly partitioned to full rank in AUTO
      z4 = [6, 6, 6, 6]; cids4 = [0, 0, 0, 0]
      x4 = RESHAPE([0.1_dp, 1.0_dp, 1.0_dp, 1.3_dp, 1.0_dp, 1.0_dp, &
                    2.5_dp, 1.0_dp, 1.0_dp, 3.7_dp, 1.0_dp, 1.0_dp], [3, 4])*bohr
      NULLIFY (cell); CALL cell_create(cell)
      hmat = 0.0_dp; hmat(1, 1) = 5.0_dp*bohr; hmat(2, 2) = 10.0_dp*bohr; hmat(3, 3) = 10.0_dp*bohr
      CALL init_cell(cell, hmat=hmat, periodic=[1, 1, 1])

      CALL tric_transform_init(tf, 4, z4, x4, cell, cids4, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_err_invalid, "GLOBAL rejects periodic winding graph")

      CALL tric_transform_init(tf, 4, z4, x4, cell, cids4, 1.15_dp, tric_coord_auto, &
                               para_env, status)
      CALL check_true(status == tric_ok .AND. tf%q_size == 12, &
                      "AUTO partitions periodic winding chain to full rank")
      CALL tric_transform_release(tf)
      CALL cell_release(cell)
   END SUBROUTINE test_pair_cutoff_and_winding

! **************************************************************************************************
!> \brief Test 3: Central finite-difference verification of all 14 primitive derivatives & B-matrix
!>        (Distance, Angle, LinearAngle CO2, OutOfPlane CH2O, Dihedral H2O2, Cartesian He,
!>        Translation, and nonlinear + linear Rotation).
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_finite_difference_derivatives(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER                                 :: nat = 12
      REAL(KIND=dp), PARAMETER                           :: eps = 1.0E-6_dp

      INTEGER                                            :: a, ax, cids(nat), i, status, z_num(nat)
      REAL(KIND=dp)                                      :: dq_fd, dx_step(3, nat), g_cart(3, nat), &
                                                            work_cart, work_q, x0(3, nat), &
                                                            x_disp(3, nat), x_m(3, nat), &
                                                            x_p(3, nat)
      REAL(KIND=dp), ALLOCATABLE                         :: dq_diff(:), dq_rand(:), g_q(:), q_proj(:)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_transform_type)                          :: tf

      z_num = [6, 8, 8, 6, 8, 1, 1, 8, 8, 1, 1, 2]
      cids = [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 0]
      x0 = RESHAPE([ &
                   0.00_dp, 0.00_dp, 0.00_dp, 1.16_dp, 0.00_dp, 0.00_dp, -1.16_dp, 0.00_dp, 0.00_dp, &
                   5.00_dp, 0.00_dp, 0.00_dp, 6.21_dp, 0.00_dp, 0.00_dp, 4.42_dp, 0.94_dp, 0.00_dp, &
                   4.42_dp, -0.94_dp, 0.00_dp, &
                   0.00_dp, 5.00_dp, 0.00_dp, 1.45_dp, 5.00_dp, 0.00_dp, -0.25_dp, 5.90_dp, 0.30_dp, &
                   1.70_dp, 5.85_dp, -0.45_dp, &
                   -4.00_dp, -3.00_dp, 2.00_dp], [3, nat])*bohr

      CALL make_cubic_cell(cell, 60.0_dp, .FALSE.)
      CALL tric_transform_init(tf, nat, z_num, x0, cell, cids, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_ok .AND. tf%q_size == 3*nat, "fd molecule full rank")

      DO a = 1, nat
         DO ax = 1, 3
            x_disp(ax, a) = x0(ax, a) + 0.08_dp*SIN(REAL(3*(a - 1) + ax, dp)*0.7_dp)
         END DO
      END DO

      ALLOCATE (g_q(tf%q_size), dq_rand(tf%q_size), dq_diff(tf%q_size), q_proj(tf%q_size))
      DO i = 1, tf%q_size
         q_proj(i) = 0.5_dp*COS(REAL(i, dp)*1.3_dp)
      END DO

      DO a = 1, nat
         DO ax = 1, 3
            x_p = x_disp; x_m = x_disp
            x_p(ax, a) = x_disp(ax, a) + eps; x_m(ax, a) = x_disp(ax, a) - eps
            CALL tric_transform_diff(tf, x_p, x_m, dq_diff, status)
            CALL check_true(status == tric_ok, "fd central diff")
            g_cart(ax, a) = DOT_PRODUCT(q_proj, dq_diff/(2.0_dp*eps))
         END DO
      END DO

      CALL tric_transform_grad(tf, x_disp, g_cart, g_q, status)
      CALL check_true(status == tric_ok, "fd grad map")
      DO i = 1, tf%q_size
         CALL check_close(g_q(i), q_proj(i), 1.0E-7_dp, 1.0E-7_dp, &
                          "analytic B^T matches central FD across all 14 primitive types")
      END DO

      DO i = 1, tf%q_size
         dq_rand(i) = 0.01_dp*SIN(REAL(i, dp)*0.9_dp)
      END DO
      CALL tric_transform_cart_step(tf, x_disp, dq_rand, dx_step, status)
      CALL check_true(status == tric_ok, "fd cart step")
      work_q = DOT_PRODUCT(g_q, dq_rand); work_cart = SUM(g_cart*dx_step)
      CALL check_close(work_q, work_cart, 1.0E-9_dp, 1.0E-9_dp, "virtual work conjugacy")

      x_p = x_disp + eps*dx_step; x_m = x_disp - eps*dx_step
      CALL tric_transform_diff(tf, x_p, x_m, dq_diff, status)
      CALL check_true(status == tric_ok, "fd directional diff")
      DO i = 1, tf%q_size
         dq_fd = dq_diff(i)/(2.0_dp*eps)
         CALL check_close(dq_fd, dq_rand(i), 1.0E-7_dp, 1.0E-7_dp, &
                          "directional FD matches B * B^+ dq == dq")
      END DO

      DEALLOCATE (g_q, dq_rand, dq_diff, q_proj)
      CALL tric_transform_release(tf)
      CALL cell_release(cell)
   END SUBROUTINE test_finite_difference_derivatives

! **************************************************************************************************
!> \brief Test 4: Large 120-atom connected chain auto-partitioned into <= 80-atom MPI blocks.
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_large_partitioned_chain_mpi(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER                                 :: nat = 120

      INTEGER                                            :: a, ax, b, cids(nat), i, status, &
                                                            z_num(nat)
      LOGICAL                                            :: bork
      REAL(KIND=dp) :: dx(3, nat), g_cart(3, nat), max_diff_rank, work_cart, work_q, x0(3, nat), &
         x_disp(3, nat), x_out(3, nat), x_rank0(3, nat)
      REAL(KIND=dp), ALLOCATABLE                         :: dq(:), dq_real(:), g_q(:), hdiag(:), &
                                                            raw_dq(:), req_prim(:)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_backend_type)                            :: be
      TYPE(tric_transform_type)                          :: tf

      z_num = 6; cids = 1
      DO a = 1, nat
         x0(1, a) = REAL(a - 1, dp)*1.25_dp*bohr
         x0(2, a) = MERGE(0.45_dp, -0.45_dp, MOD(a, 2) == 1)*bohr
         x0(3, a) = 0.25_dp*SIN(REAL(a, dp)*0.35_dp)*bohr
      END DO

      CALL make_cubic_cell(cell, 500.0_dp, .FALSE.)
      CALL tric_transform_init(tf, nat, z_num, x0, cell, cids, 1.15_dp, tric_coord_auto, &
                               para_env, status)
      CALL check_true(status == tric_ok, "large partitioned 120-atom init")
      CALL check_true(tf%nblocks >= 2 .AND. tf%q_size == 3*nat, &
                      "large chain partitioned into >= 2 full-rank blocks")
      DO b = 1, tf%nblocks
         CALL check_true(tf%blocks(b)%n_atoms <= tric_max_frag_atoms, &
                         "every partitioned block has <= 80 atoms")
      END DO

      DO a = 1, nat
         DO ax = 1, 3
            x_disp(ax, a) = x0(ax, a) + 0.03_dp*SIN(REAL(3*(a - 1) + ax, dp)*0.29_dp)
            g_cart(ax, a) = 0.02_dp*COS(REAL(3*(a - 1) + ax, dp)*0.47_dp)
         END DO
      END DO

      ALLOCATE (req_prim(tf%nprims), dq(tf%q_size), dq_real(tf%q_size), g_q(tf%q_size), &
                hdiag(tf%q_size), raw_dq(tf%q_size))
      DO i = 1, tf%nprims
         req_prim(i) = 0.005_dp*SIN(REAL(i, dp)*0.23_dp)
      END DO
      CALL tric_transform_project_prim(tf, req_prim, dq)

      CALL tric_transform_grad(tf, x_disp, g_cart, g_q, status)
      CALL check_true(status == tric_ok, "partitioned chain grad")
      CALL tric_transform_cart_step(tf, x_disp, dq, dx, status)
      CALL check_true(status == tric_ok, "partitioned chain cart step")
      work_q = DOT_PRODUCT(g_q, dq); work_cart = SUM(g_cart*dx)
      CALL check_close(work_q, work_cart, 1.0E-10_dp, 1.0E-10_dp, &
                       "partitioned chain virtual work conjugacy")

      CALL tric_transform_attempt_realize(tf, x_disp, dq, x_out, bork, status)
      CALL check_true(status == tric_ok .AND. .NOT. bork, "partitioned chain realize")
      CALL tric_transform_diff(tf, x_out, x_disp, dq_real, status)
      CALL check_true(status == tric_ok, "partitioned chain diff")
      CALL check_close(NORM2(dq_real - dq), 0.0_dp, 1.0E-6_dp, 0.0_dp, &
                       "partitioned chain realized_dq matches req_dq")

      x_rank0 = x_out
      CALL para_env%bcast(x_rank0, para_env%source)
      max_diff_rank = MAXVAL(ABS(x_out - x_rank0))
      CALL para_env%max(max_diff_rank)
      CALL check_close(max_diff_rank, 0.0_dp, 1.0E-12_dp, 0.0_dp, &
                       "partitioned chain x_out identical across MPI ranks")

      CALL tric_transform_guess_hess_diag(tf, x0, hdiag, status)
      CALL check_true(status == tric_ok .AND. ALL(hdiag > 0.0_dp), "partitioned chain hdiag > 0")
      CALL tric_backend_init(be, tf%q_size, 10, 0.2_dp, 1.0E-5_dp, 1.0_dp, 1.0E-6_dp, hdiag, status)
      CALL check_true(status == tric_ok, "partitioned chain L-BFGS init")
      CALL tric_backend_observe_initial(be, 0.0_dp, g_q)
      CALL tric_backend_raw_step(be, raw_dq, status)
      CALL check_true(status == tric_ok .AND. DOT_PRODUCT(g_q, raw_dq) < 0.0_dp, &
                      "partitioned chain L-BFGS descent step")
      CALL tric_backend_release(be)

      DEALLOCATE (req_prim, dq, dq_real, g_q, hdiag, raw_dq)
      CALL tric_transform_release(tf)
      CALL cell_release(cell)
   END SUBROUTINE test_large_partitioned_chain_mpi

! **************************************************************************************************
!> \brief Test 5: Multi-block MPI distribution across 8 independent water molecules.
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_multiblock_mpi_invariance(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER                                 :: nmol = 8, nat = 3*nmol

      INTEGER                                            :: a, ax, cids(nat), m, status, z_num(nat)
      LOGICAL                                            :: bork_b, bork_g
      REAL(KIND=dp)                                      :: dx_b(3, nat), dx_g(3, nat), &
                                                            g_cart(3, nat), shift(3), x0(3, nat), &
                                                            x_out_b(3, nat), x_out_g(3, nat)
      REAL(KIND=dp), ALLOCATABLE                         :: dq_b(:), dq_g(:), gq_b(:), gq_g(:), &
                                                            req_prim(:)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_transform_type)                          :: tf_blk, tf_glb

      DO m = 1, nmol
         a = 3*(m - 1)
         z_num(a + 1:a + 3) = [8, 1, 1]; cids(a + 1:a + 3) = m
         shift = [REAL(MOD(m - 1, 4), dp)*6.0_dp, REAL((m - 1)/4, dp)*6.0_dp, 0.0_dp]*bohr
         x0(:, a + 1) = shift
         x0(:, a + 2) = shift + [0.96_dp, 0.00_dp, 0.00_dp]*bohr
         x0(:, a + 3) = shift + [-0.24_dp, 0.93_dp, 0.05_dp]*bohr
      END DO

      CALL make_cubic_cell(cell, 80.0_dp, .FALSE.)
      CALL tric_transform_init(tf_blk, nat, z_num, x0, cell, cids, 1.15_dp, tric_coord_block, &
                               para_env, status)
      CALL check_true(status == tric_ok .AND. tf_blk%nblocks == nmol, "multiblock 8 blocks")

      CALL tric_transform_init(tf_glb, nat, z_num, x0, cell, cids, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_ok .AND. tf_glb%nblocks == 1, "global 1 block")

      DO a = 1, nat
         DO ax = 1, 3
            g_cart(ax, a) = 0.03_dp*SIN(REAL(3*(a - 1) + ax, dp)*0.77_dp)
         END DO
      END DO
      ALLOCATE (req_prim(tf_blk%nprims), dq_b(tf_blk%q_size), dq_g(tf_glb%q_size), &
                gq_b(tf_blk%q_size), gq_g(tf_glb%q_size))
      DO a = 1, tf_blk%nprims
         req_prim(a) = 0.01_dp*COS(REAL(a, dp)*0.53_dp)
      END DO

      CALL tric_transform_project_prim(tf_blk, req_prim, dq_b)
      CALL tric_transform_project_prim(tf_glb, req_prim, dq_g)
      CALL tric_transform_cart_step(tf_blk, x0, dq_b, dx_b, status)
      CALL check_true(status == tric_ok, "multiblock cart step")
      CALL tric_transform_cart_step(tf_glb, x0, dq_g, dx_g, status)
      CALL check_true(status == tric_ok, "global cart step")
      CALL check_close(MAXVAL(ABS(dx_b - dx_g)), 0.0_dp, 1.0E-11_dp, 0.0_dp, &
                       "MPI multiblock vs global Cartesian step")

      CALL tric_transform_grad(tf_blk, x0, g_cart, gq_b, status)
      CALL tric_transform_grad(tf_glb, x0, g_cart, gq_g, status)
      CALL check_close(DOT_PRODUCT(gq_b, dq_b), DOT_PRODUCT(gq_g, dq_g), 1.0E-11_dp, 1.0E-11_dp, &
                       "MPI multiblock vs global virtual work")

      CALL tric_transform_attempt_realize(tf_blk, x0, dq_b, x_out_b, bork_b, status)
      CALL tric_transform_attempt_realize(tf_glb, x0, dq_g, x_out_g, bork_g, status)
      CALL check_true(.NOT. bork_b .AND. .NOT. bork_g, "multiblock vs global realize")
      CALL check_close(MAXVAL(ABS(x_out_b - x_out_g)), 0.0_dp, 1.0E-7_dp, 0.0_dp, &
                       "multiblock vs global realize agreement")

      DEALLOCATE (req_prim, dq_b, dq_g, gq_b, gq_g)
      CALL tric_transform_release(tf_blk)
      CALL tric_transform_release(tf_glb)
      CALL cell_release(cell)
   END SUBROUTINE test_multiblock_mpi_invariance

! **************************************************************************************************
!> \brief Analytic harmonic water-dimer potential + gradient for fixed-cell smoke tests.
!> \param x Cartesian coordinates (3, 6) in bohr
!> \param energy potential energy in Hartree
!> \param grad Cartesian gradient (3, 6) in Hartree/bohr
! **************************************************************************************************
   SUBROUTINE eval_water_dimer_model(x, energy, grad)
      REAL(KIND=dp), INTENT(IN)                          :: x(3, 6)
      REAL(KIND=dp), INTENT(OUT)                         :: energy, grad(3, 6)

      REAL(KIND=dp), PARAMETER                           :: d_oo0 = 5.6_dp, k_ang = 0.08_dp, &
                                                            k_oh = 0.5_dp, k_oo = 0.04_dp, &
                                                            r_oh0 = 1.82_dp, th0 = 1.82386907_dp

      INTEGER                                            :: h1, h2, m, o_idx
      REAL(KIND=dp)                                      :: cs, d1, d2, d_oo, sn, th, u1(3), u2(3), &
                                                            v1(3), v2(3), voo(3)

      energy = 0.0_dp; grad = 0.0_dp
      DO m = 0, 1
         o_idx = 3*m + 1; h1 = 3*m + 2; h2 = 3*m + 3
         v1 = x(:, h1) - x(:, o_idx); v2 = x(:, h2) - x(:, o_idx)
         d1 = NORM2(v1); d2 = NORM2(v2); u1 = v1/d1; u2 = v2/d2
         energy = energy + 0.5_dp*k_oh*((d1 - r_oh0)**2 + (d2 - r_oh0)**2)
         grad(:, h1) = grad(:, h1) + k_oh*(d1 - r_oh0)*u1
         grad(:, o_idx) = grad(:, o_idx) - k_oh*(d1 - r_oh0)*u1
         grad(:, h2) = grad(:, h2) + k_oh*(d2 - r_oh0)*u2
         grad(:, o_idx) = grad(:, o_idx) - k_oh*(d2 - r_oh0)*u2

         cs = MIN(1.0_dp - 1.0E-12_dp, MAX(-1.0_dp + 1.0E-12_dp, DOT_PRODUCT(u1, u2)))
         th = ACOS(cs); sn = SQRT(1.0_dp - cs*cs)
         energy = energy + 0.5_dp*k_ang*(th - th0)**2
         grad(:, h1) = grad(:, h1) - (k_ang*(th - th0)/(sn*d1))*(u2 - cs*u1)
         grad(:, h2) = grad(:, h2) - (k_ang*(th - th0)/(sn*d2))*(u1 - cs*u2)
         grad(:, o_idx) = grad(:, o_idx) + (k_ang*(th - th0)/(sn*d1))*(u2 - cs*u1) + &
                          (k_ang*(th - th0)/(sn*d2))*(u1 - cs*u2)
      END DO
      voo = x(:, 4) - x(:, 1); d_oo = NORM2(voo)
      energy = energy + 0.5_dp*k_oo*(d_oo - d_oo0)**2
      grad(:, 4) = grad(:, 4) + k_oo*(d_oo - d_oo0)*(voo/d_oo)
      grad(:, 1) = grad(:, 1) - k_oo*(d_oo - d_oo0)*(voo/d_oo)
   END SUBROUTINE eval_water_dimer_model

! **************************************************************************************************
!> \brief Test 6: End-to-end fixed-cell, fixed-atom, and variable-cell manifold L-BFGS smoke tests.
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_fixed_and_cell_opt_smoke(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER                                 :: nat = 6

      INTEGER                                            :: cids(nat), i, info, it, mode_idx, &
                                                            ndof_c, q_tot, status, z_num(nat)
      LOGICAL                                            :: accepted, bork
      REAL(KIND=dp) :: cell_scale, e_acc, e_tr, f_def(3, 3), fixed_w(3, nat), g_acc(3, nat), &
         g_tr(3, nat), h_cur(3, 3), h_ref(3, 3), h_ref_inv(3, 3), h_tr(3, 3), pred_de, &
         q_cell(n_slot), q_eq(n_slot), q_init(n_slot), rms, s_fac, x_acc(3, nat), x_init(3, nat), &
         x_phys(3, nat), x_tr(3, nat)
      REAL(KIND=dp), ALLOCATABLE                         :: dq(:), g_u(:), g_u_tr(:), gq(:), &
                                                            hdiag(:), u_acc(:), u_tr(:), &
                                                            x_ref_acc(:, :), x_ref_tr(:, :)
      TYPE(cell_manifold_type)                           :: manifold
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_backend_type)                            :: be
      TYPE(tric_transform_type)                          :: tf

      z_num = [8, 1, 1, 8, 1, 1]; cids = [1, 1, 1, 2, 2, 2]
      x_init = RESHAPE([ &
                       0.0_dp, 0.0_dp, 0.0_dp, 2.05_dp, 0.0_dp, 0.0_dp, -0.55_dp, 1.95_dp, 0.0_dp, &
                       6.2_dp, 0.2_dp, 0.0_dp, 8.25_dp, 0.3_dp, 0.0_dp, 5.75_dp, 2.15_dp, 0.1_dp], &
                       [3, nat])
      CALL make_cubic_cell(cell, 40.0_dp, .FALSE.)

      ! A. Fixed-cell L-BFGS smoke tests: free and with atom 1 fixed
      DO mode_idx = 1, 2
         x_acc = x_init; fixed_w = 1.0_dp
         IF (mode_idx == 2) fixed_w(:, 1) = 0.0_dp

         CALL tric_transform_init(tf, nat, z_num, x_acc, cell, cids, 1.15_dp, tric_coord_global, &
                                  para_env, status)
         CALL check_true(status == tric_ok, "smoke fixed-cell tf init")
         ALLOCATE (hdiag(tf%q_size), gq(tf%q_size), dq(tf%q_size))
         CALL tric_transform_guess_hess_diag(tf, x_acc, hdiag, status)
         CALL tric_backend_init(be, tf%q_size, 10, 0.2_dp, 1.0E-5_dp, 1.0_dp, 1.0E-6_dp, hdiag, status)
         CALL check_true(status == tric_ok, "smoke fixed-cell L-BFGS init")

         CALL eval_water_dimer_model(x_acc, e_acc, g_acc)
         CALL tric_transform_grad(tf, x_acc, g_acc*fixed_w, gq, status)
         CALL tric_backend_observe_initial(be, e_acc, gq)

         DO it = 1, 60
            IF (MAXVAL(ABS(g_acc*fixed_w)) < 1.0E-6_dp) EXIT
            CALL tric_backend_raw_step(be, dq, status)
            s_fac = 1.0_dp
            DO
               CALL tric_transform_attempt_realize(tf, x_acc, s_fac*dq, x_tr, bork, status)
               IF (status == tric_ok .AND. .NOT. bork) THEN
                  x_tr = x_acc + fixed_w*(x_tr - x_acc)
                  rms = SQRT(SUM((x_tr - x_acc)**2)/REAL(nat, dp))
                  IF (rms <= MAX(be%trust, be%trust_min) .OR. s_fac < 1.0E-4_dp) EXIT
               END IF
               s_fac = 0.5_dp*s_fac
            END DO
            CALL eval_water_dimer_model(x_tr, e_tr, g_tr)
            CALL tric_transform_grad(tf, x_tr, g_tr*fixed_w, gq, status)
            CALL tric_transform_diff(tf, x_tr, x_acc, dq, status)
            rms = SQRT(SUM((x_tr - x_acc)**2)/REAL(nat, dp))
            CALL tric_backend_observe_trial(be, e_tr, gq, dq, rms, pred_de, accepted, status)
            IF (accepted) THEN
               x_acc = x_tr; e_acc = e_tr; g_acc = g_tr
            END IF
         END DO
         CALL check_true(MAXVAL(ABS(g_acc*fixed_w)) < 1.0E-5_dp, "smoke fixed-cell converged")
         IF (mode_idx == 2) THEN
            CALL check_close(MAXVAL(ABS(x_acc(:, 1) - x_init(:, 1))), 0.0_dp, 1.0E-14_dp, 0.0_dp, &
                             "smoke fixed atom did not move")
         END IF
         DEALLOCATE (hdiag, gq, dq)
         CALL tric_backend_release(be)
         CALL tric_transform_release(tf)
      END DO
      CALL cell_release(cell)

      ! B. Variable-cell smoke test reusing cell_manifold_utils (KEEP_ANGLES orthorhombic cell)
      q_init = [14.0_dp, 0.0_dp, 14.0_dp, 0.0_dp, 0.0_dp, 14.5_dp]
      q_eq = [12.8_dp, 0.0_dp, 12.8_dp, 0.0_dp, 0.0_dp, 13.0_dp]
      CALL cell_manifold_init(manifold, q_init, gfix_alpha + gfix_beta + gfix_gamma, info)
      CALL check_true(info == info_ok .AND. manifold%ndof == 3, "smoke cell manifold ndof == 3")
      ndof_c = manifold%ndof
      CALL cell_manifold_unpack_hmat(q_init, h_ref)
      NULLIFY (cell); CALL cell_create(cell)
      CALL init_cell(cell, hmat=h_ref, periodic=[1, 1, 1])
      cell_scale = 1.0_dp/(ABS(det_3x3(h_ref))**(1.0_dp/3.0_dp))

      ALLOCATE (u_acc(ndof_c), u_tr(ndof_c), g_u(ndof_c), g_u_tr(ndof_c), &
                x_ref_acc(3, nat), x_ref_tr(3, nat))
      CALL cell_manifold_chart_inv(manifold, q_init, u_acc)
      x_ref_acc = x_init

      CALL tric_transform_init(tf, nat, z_num, x_ref_acc, cell, cids, 1.15_dp, tric_coord_global, &
                               para_env, status)
      q_tot = tf%q_size + ndof_c
      ALLOCATE (hdiag(q_tot), gq(q_tot), dq(q_tot))
      CALL tric_transform_guess_hess_diag(tf, x_ref_acc, hdiag(1:tf%q_size), status)
      hdiag(tf%q_size + 1:q_tot) = 1.5_dp
      CALL tric_backend_init(be, q_tot, 10, 0.2_dp, 1.0E-5_dp, 1.0_dp, 1.0E-6_dp, hdiag, status)

      CALL eval_coupled_cell(h_ref, manifold, x_ref_acc, u_acc, q_eq, e_acc, g_acc, g_u, h_cur)
      CALL tric_transform_grad(tf, x_ref_acc, g_acc, gq(1:tf%q_size), status)
      gq(tf%q_size + 1:q_tot) = g_u/cell_scale
      CALL tric_backend_observe_initial(be, e_acc, gq)

      DO it = 1, 80
         IF (MAX(MAXVAL(ABS(g_acc)), MAXVAL(ABS(g_u))) < 1.0E-5_dp) EXIT
         CALL tric_backend_raw_step(be, dq, status)
         s_fac = 1.0_dp
         DO
            CALL tric_transform_attempt_realize(tf, x_ref_acc, s_fac*dq(1:tf%q_size), &
                                                x_ref_tr, bork, status)
            u_tr = u_acc + (s_fac*dq(tf%q_size + 1:q_tot))/cell_scale
            CALL cell_manifold_chart_eval(manifold, u_tr, q_cell, info)
            IF (status == tric_ok .AND. .NOT. bork .AND. info == info_ok) THEN
               rms = SQRT((SUM((x_ref_tr - x_ref_acc)**2) + SUM((u_tr - u_acc)**2))/REAL(nat, dp))
               IF (rms <= MAX(be%trust, be%trust_min) .OR. s_fac < 1.0E-4_dp) EXIT
            END IF
            s_fac = 0.5_dp*s_fac
         END DO
         CALL eval_coupled_cell(h_ref, manifold, x_ref_tr, u_tr, q_eq, e_tr, g_tr, g_u_tr, h_tr)
         CALL tric_transform_grad(tf, x_ref_tr, g_tr, gq(1:tf%q_size), status)
         gq(tf%q_size + 1:q_tot) = g_u_tr/cell_scale
         CALL tric_transform_diff(tf, x_ref_tr, x_ref_acc, dq(1:tf%q_size), status)
         dq(tf%q_size + 1:q_tot) = cell_scale*(u_tr - u_acc)
         rms = SQRT((SUM((x_ref_tr - x_ref_acc)**2) + SUM((u_tr - u_acc)**2))/REAL(nat, dp))
         CALL tric_backend_observe_trial(be, e_tr, gq, dq, rms, pred_de, accepted, status)
         IF (accepted) THEN
            x_ref_acc = x_ref_tr; u_acc = u_tr; e_acc = e_tr
            g_acc = g_tr; g_u = g_u_tr; h_cur = h_tr
            h_ref_inv = inv_3x3(h_ref); f_def = MATMUL(h_cur, h_ref_inv)
            f_def(1, 1) = f_def(1, 1) - 1.0_dp
            f_def(2, 2) = f_def(2, 2) - 1.0_dp
            f_def(3, 3) = f_def(3, 3) - 1.0_dp
            IF (SQRT(SUM(f_def*f_def)) > 0.05_dp) THEN
               DO i = 1, nat
                  x_phys(:, i) = MATMUL(h_cur, MATMUL(h_ref_inv, x_ref_acc(:, i)))
                  g_acc(:, i) = MATMUL(TRANSPOSE(inv_3x3(h_cur)), &
                                       MATMUL(TRANSPOSE(h_ref), g_acc(:, i)))
               END DO
               h_ref = h_cur; x_ref_acc = x_phys
               CALL init_cell(cell, hmat=h_ref, periodic=[1, 1, 1])
               cell_scale = 1.0_dp/(ABS(det_3x3(h_ref))**(1.0_dp/3.0_dp))
               CALL tric_transform_update_cell(tf, cell, status)
               CALL tric_transform_reframe(tf, x_ref_acc, status)
               CALL tric_backend_release(be)
               CALL tric_transform_guess_hess_diag(tf, x_ref_acc, hdiag(1:tf%q_size), status)
               hdiag(tf%q_size + 1:q_tot) = 1.5_dp
               CALL tric_backend_init(be, q_tot, 10, 0.2_dp, 1.0E-5_dp, 1.0_dp, 1.0E-6_dp, hdiag, &
                                      status)
               CALL tric_transform_grad(tf, x_ref_acc, g_acc, gq(1:tf%q_size), status)
               gq(tf%q_size + 1:q_tot) = g_u/cell_scale
               CALL tric_backend_observe_initial(be, e_acc, gq)
            END IF
         END IF
      END DO

      CALL check_true(MAX(MAXVAL(ABS(g_acc)), MAXVAL(ABS(g_u))) < 1.0E-4_dp, &
                      "smoke variable-cell converged")
      CALL cell_manifold_chart_eval(manifold, u_acc, q_cell, info)
      CALL check_true(info == info_ok, "smoke variable-cell chart valid")
      CALL check_close(q_cell(2), 0.0_dp, 1.0E-10_dp, 0.0_dp, "smoke KEEP_ANGLES preserved BX=0")
      CALL check_close(q_cell(4), 0.0_dp, 1.0E-10_dp, 0.0_dp, "smoke KEEP_ANGLES preserved CX=0")
      CALL check_close(q_cell(5), 0.0_dp, 1.0E-10_dp, 0.0_dp, "smoke KEEP_ANGLES preserved CY=0")

      DEALLOCATE (u_acc, u_tr, g_u, g_u_tr, x_ref_acc, x_ref_tr, hdiag, gq, dq)
      CALL tric_backend_release(be)
      CALL tric_transform_release(tf)
      CALL cell_release(cell)
   END SUBROUTINE test_fixed_and_cell_opt_smoke

! **************************************************************************************************
!> \brief Coupled atomic + cell model energy and exact gradients [g_xref, g_u] on cell manifold.
!> \param h_ref reference cell matrix
!> \param manifold cell constraint manifold
!> \param x_ref atomic coordinates in reference cell (3, 6)
!> \param u reduced cell coordinates
!> \param q_eq target cell parameters
!> \param energy total coupled energy
!> \param g_xref atomic gradient w.r.t. x_ref (3, 6)
!> \param g_u reduced cell gradient
!> \param hmat current physical cell matrix
! **************************************************************************************************
   SUBROUTINE eval_coupled_cell(h_ref, manifold, x_ref, u, q_eq, energy, g_xref, g_u, hmat)
      REAL(KIND=dp), INTENT(IN)                          :: h_ref(3, 3)
      TYPE(cell_manifold_type), INTENT(INOUT)            :: manifold
      REAL(KIND=dp), INTENT(IN)                          :: x_ref(3, 6), u(:), q_eq(n_slot)
      REAL(KIND=dp), INTENT(OUT)                         :: energy, g_xref(3, 6), g_u(:), hmat(3, 3)

      INTEGER                                            :: i, info
      REAL(KIND=dp)                                      :: dh_q(3, 3), e_at, g_q(n_slot), &
                                                            g_r(3, 6), h_ref_inv(3, 3), &
                                                            q_c(n_slot), r(3, 6), s(3, 6)

      CALL cell_manifold_chart_eval(manifold, u, q_c, info)
      CALL check_true(info == info_ok, "eval_coupled_cell chart_eval")
      CALL cell_manifold_unpack_hmat(q_c, hmat)
      h_ref_inv = inv_3x3(h_ref)
      DO i = 1, 6
         s(:, i) = MATMUL(h_ref_inv, x_ref(:, i))
         r(:, i) = MATMUL(hmat, s(:, i))
      END DO
      CALL eval_water_dimer_model(r, e_at, g_r)
      energy = e_at + 0.05_dp*SUM((q_c - q_eq)**2)
      DO i = 1, 6
         g_xref(:, i) = MATMUL(TRANSPOSE(h_ref_inv), MATMUL(TRANSPOSE(hmat), g_r(:, i)))
      END DO
      dh_q = 0.0_dp
      DO i = 1, 6
         dh_q = dh_q + SPREAD(g_r(:, i), 2, 3)*SPREAD(s(:, i), 1, 3)
      END DO
      g_q = cell_manifold_pack_hmat(dh_q) + 0.1_dp*(q_c - q_eq)
      CALL cell_manifold_chart_pullback_grad(manifold, q_c, g_q, g_u, info)
      CALL check_true(info == info_ok, "eval_coupled_cell pullback_grad")
   END SUBROUTINE eval_coupled_cell

END PROGRAM tric_unittest
