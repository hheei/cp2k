!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Standalone unit test for lightweight native Fortran 2008 TRIC optimizer.
!> \details Verifies:
!>   1. Primitive values and a back-transformed step of geomeTRIC 1.1.1 for a water dimer.
!>   2. Pair cutoff override, periodic winding rejection (GLOBAL), and auto non-winding partition.
!>   3. Central finite-difference derivatives across all 14 primitive types.
!>   4. Large 120-atom connected chain BFS partitioning (<= 80 atoms/block) and MPI invariance.
!>   5. Multi-block MPI invariance (8 water molecules, block vs global).
!>   6. DLCs of a system with fixed atoms and components.
!>   7. Rebuild of the coordinates before a linear angle, or an angle that gets linear, is singular.
!>   8. Continuity for a molecule that drifts through a triclinic cell.
!>   9. Rejection of uphill steps and L-BFGS update from tiny steps.
!> The optimizer itself is covered by QS/regtest-tric.
! **************************************************************************************************
PROGRAM tric_unittest

   USE cell_methods,                    ONLY: cell_create,&
                                              init_cell
   USE cell_types,                      ONLY: cell_release,&
                                              cell_type
   USE cp_log_handling,                 ONLY: cp_add_default_logger,&
                                              cp_logger_create,&
                                              cp_logger_release,&
                                              cp_logger_type,&
                                              cp_rm_default_logger
   USE ieee_arithmetic,                 ONLY: ieee_is_finite,&
                                              ieee_quiet_nan,&
                                              ieee_value
   USE input_constants,                 ONLY: tric_coord_auto,&
                                              tric_coord_block,&
                                              tric_coord_global
   USE kinds,                           ONLY: dp
   USE machine,                         ONLY: default_output_unit
   USE mathconstants,                   ONLY: pi
   USE message_passing,                 ONLY: mp_para_env_type,&
                                              mp_world_finalize,&
                                              mp_world_init
   USE periodic_table,                  ONLY: init_periodic_table
   USE physcon,                         ONLY: bohr
   USE tric_coords,                     ONLY: &
        solve_metric_eigh, sym_eigh_workspace_ok, tric_err_invalid, tric_err_numerical, &
        tric_max_frag_atoms, tric_ok, tric_transform_attempt_realize, tric_transform_calc_prims, &
        tric_transform_cart_step, tric_transform_diff, tric_transform_grad, &
        tric_transform_guess_hess_diag, tric_transform_init, tric_transform_needs_rebuild, &
        tric_transform_project_prim, tric_transform_release, tric_transform_type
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
   CALL test_fixed_components(para_env)
   CALL test_rebuild_criteria(para_env)
   CALL test_periodic_drift(para_env)
   CALL test_trust_region_model()
   CALL test_review_edge_cases(para_env)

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
      IF (.NOT. ieee_is_finite(err) .OR. err > tol) THEN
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
!> \brief Test 1: Primitive values and a back-transformed step of geomeTRIC 1.1.1 for a water dimer.
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_golden_water_dimer(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER :: nat = 6, cids(nat) = [1, 1, 1, 2, 2, 2], &
         z_num(nat) = [8, 1, 1, 8, 1, 1]
      REAL(KIND=dp), PARAMETER :: ref_prim(18) = [1.796684984097_dp, 2.018303897983_dp, &
         1.757367803016_dp, 1.597148446895_dp, 1.793374409614_dp, 1.656720443437_dp, &
         0.501100332768_dp, 7.968633252224_dp, 0.612258245111_dp, 1.148282352352_dp, &
         0.003920406009_dp, 0.518027149424_dp, -0.030764957116_dp, 0.092997560145_dp, &
         -0.024142062475_dp, -0.007499537546_dp, -0.036485155062_dp, 0.058012519866_dp]
      REAL(KIND=dp), PARAMETER :: ref_x(3, nat) = RESHAPE([0.001583868_dp, 0.002379292_dp, &
         -0.039242039_dp, 1.807720723_dp, 0.052957622_dp, 0.006436155_dp, -0.462290721_dp, &
         1.767697465_dp, 0.156683026_dp, 7.585275569_dp, 0.555263449_dp, 0.355367900_dp, &
         9.300657273_dp, 0.807533800_dp, 0.373496151_dp, 7.188144437_dp, 2.252852805_dp, &
         0.604033229_dp], [3, nat]), x0(3, nat) = RESHAPE([0.00_dp, 0.00_dp, 0.00_dp, 1.80_dp, &
         0.00_dp, 0.00_dp, -0.45_dp, 1.74_dp, 0.19_dp, 7.56_dp, 0.57_dp, 0.38_dp, 9.26_dp, 0.76_dp,&
         0.38_dp, 7.18_dp, 2.27_dp, 0.66_dp], [3, nat])

      INTEGER                                            :: i, status
      LOGICAL                                            :: bork
      REAL(KIND=dp)                                      :: disp(18), dq(18), prim_step(18), &
                                                            pvals(18), x_out(3, nat)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_transform_type)                          :: tf

      CALL make_cubic_cell(cell, 50.0_dp, .FALSE.)
      CALL tric_transform_init(tf, nat, z_num, x0, cell, cids, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_ok, "water golden init")
      CALL check_true(tf%nprims == 18 .AND. tf%q_size == 18, "water golden dims 18/18")

      ! ref_prim: primitives at x0 + disp, ref_x: geometry reached from x0 by the step prim_step,
      ! both from geomeTRIC
      DO i = 1, 18
         disp(i) = 0.11_dp*SIN(1.7_dp*REAL(i, dp) + 0.4_dp)
         prim_step(i) = 0.03_dp*SIN(REAL(i, dp) - 0.75_dp)
      END DO
      CALL tric_transform_calc_prims(tf, x0 + RESHAPE(disp, [3, nat]), pvals, status)
      CALL check_true(status == tric_ok, "water golden prim calc")
      DO i = 1, 18
         CALL check_close(pvals(i), ref_prim(i), 1.0E-11_dp, 0.0_dp, "water golden primitive value")
      END DO

      CALL tric_transform_project_prim(tf, prim_step, dq)
      CALL tric_transform_attempt_realize(tf, x0, dq, x_out, bork, status)
      CALL check_true(status == tric_ok .AND. .NOT. bork, "water golden realize")
      CALL check_close(MAXVAL(ABS(x_out - ref_x)), 0.0_dp, 1.0E-6_dp, 0.0_dp, "water golden step")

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
!> \brief Test 6: The DLCs span exactly the free Cartesian components of a constrained system.
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_fixed_components(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER :: modes(2) = [tric_coord_global, tric_coord_block], nat = 9, &
         cids(nat) = [1, 1, 1, 2, 2, 2, 3, 3, 3], z_num(nat) = [8, 1, 1, 8, 1, 1, 8, 1, 1]

      INTEGER                                            :: i, mode_idx, status
      LOGICAL                                            :: is_free(3, nat)
      REAL(KIND=dp)                                      :: dx(3, nat), g_cart(3, nat), x0(3, nat)
      REAL(KIND=dp), ALLOCATABLE                         :: dq(:), dq_back(:), g_q(:)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_transform_type)                          :: tf

      DO i = 1, 3
         x0(:, 3*i - 2) = [6.0_dp*REAL(i, dp), 0.2_dp*REAL(i, dp), 0.0_dp]
         x0(:, 3*i - 1) = x0(:, 3*i - 2) + [1.80_dp, 0.10_dp, 0.0_dp]
         x0(:, 3*i) = x0(:, 3*i - 2) + [-0.45_dp, 1.74_dp, 0.19_dp]
      END DO
      ! One oxygen, one z component, and one complete molecule are fixed
      is_free = .TRUE.; is_free(:, 1) = .FALSE.; is_free(3, 5) = .FALSE.; is_free(:, 7:9) = .FALSE.

      CALL make_cubic_cell(cell, 50.0_dp, .FALSE.)
      DO mode_idx = 1, 2
         CALL tric_transform_init(tf, nat, z_num, x0, cell, cids, 1.15_dp, modes(mode_idx), &
                                  para_env, status, is_free=is_free)
         CALL check_true(status == tric_ok .AND. tf%q_size == COUNT(is_free), &
                         "one DLC per free component")
         ALLOCATE (dq(tf%q_size), dq_back(tf%q_size), g_q(tf%q_size))
         DO i = 1, tf%q_size
            dq(i) = 1.0E-5_dp*SIN(REAL(i, dp)*0.9_dp)
         END DO
         g_cart = COS(x0)
         CALL tric_transform_cart_step(tf, x0, dq, dx, status)
         CALL check_true(status == tric_ok, "constrained step")
         CALL check_close(MAXVAL(ABS(MERGE(0.0_dp, dx, is_free))), 0.0_dp, 1.0E-14_dp, 0.0_dp, &
                          "fixed components do not move")
         ! The remaining components realize the complete internal step ...
         CALL tric_transform_diff(tf, x0 + dx, x0, dq_back, status)
         CALL check_close(MAXVAL(ABS(dq_back - dq)), 0.0_dp, 1.0E-9_dp, 0.0_dp, &
                          "constrained step is realized")
         ! ... and the gradient is conjugate to it
         CALL tric_transform_grad(tf, x0, g_cart, g_q, status)
         CALL check_close(DOT_PRODUCT(g_q, dq), SUM(g_cart*dx), 1.0E-15_dp, 1.0E-9_dp, &
                          "constrained virtual work")
         DEALLOCATE (dq, dq_back, g_q)
         CALL tric_transform_release(tf)
      END DO
      CALL cell_release(cell)
   END SUBROUTINE test_fixed_components

! **************************************************************************************************
!> \brief Test 7: A rebuild is requested before a coordinate gets singular, and it cures the problem.
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_rebuild_criteria(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER                                 :: cids(3) = [1, 1, 1], z_num(3) = [6, 8, 8]

      INTEGER                                            :: i, i_rebuild, status
      LOGICAL                                            :: needs_rebuild
      REAL(KIND=dp)                                      :: a, g_q(9), x(3, 3)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_transform_type)                          :: tf

      CALL make_cubic_cell(cell, 50.0_dp, .FALSE.)

      ! CO2 rotating by 90 degrees from x to y, which is the reference axis e0 chosen for x
      i_rebuild = 0
      DO i = 0, 18
         a = REAL(i, dp)*pi/36.0_dp
         x(:, 1) = 0.0_dp
         x(:, 2) = 2.2_dp*[COS(a), SIN(a), 0.0_dp]; x(:, 3) = -x(:, 2)
         IF (i == 0) CALL tric_transform_init(tf, 3, z_num, x, cell, cids, 1.15_dp, &
                                              tric_coord_global, para_env, status)
         CALL tric_transform_needs_rebuild(tf, x, needs_rebuild)
         IF (needs_rebuild) THEN
            i_rebuild = i
            CALL tric_transform_release(tf)
            CALL tric_transform_init(tf, 3, z_num, x, cell, cids, 1.15_dp, tric_coord_global, &
                                     para_env, status)
         END IF
         CALL check_true(status == tric_ok .AND. tf%q_size == 9, "rotating CO2 has full rank")
         CALL tric_transform_grad(tf, x, x, g_q, status)
         CALL check_true(status == tric_ok .AND. ALL(ieee_is_finite(g_q)), "rotating CO2 gradient")
      END DO
      CALL check_true(i_rebuild > 0 .AND. i_rebuild < 18, "rebuild before e0 is parallel to CO2")
      CALL tric_transform_release(tf)

      ! A regular angle that opens to 180 degrees
      DO i = 0, 8
         a = REAL(140 + 5*i, dp)*pi/180.0_dp
         x(:, 1) = 0.0_dp; x(:, 2) = [2.2_dp, 0.0_dp, 0.0_dp]
         x(:, 3) = 2.2_dp*[COS(a), SIN(a), 0.0_dp]
         IF (i == 0) CALL tric_transform_init(tf, 3, z_num, x, cell, cids, 1.15_dp, &
                                              tric_coord_global, para_env, status)
         CALL tric_transform_needs_rebuild(tf, x, needs_rebuild)
         CALL check_true(needs_rebuild .EQV. (i > 5), "rebuild when an angle gets linear")
      END DO
      CALL tric_transform_release(tf)
      CALL cell_release(cell)
   END SUBROUTINE test_rebuild_criteria

! **************************************************************************************************
!> \brief Test 8: Coordinates of a molecule that drifts through a triclinic cell stay continuous.
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_periodic_drift(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER                                 :: cids(3) = [1, 1, 1], nstep = 20, &
                                                            z_num(3) = [8, 1, 1]

      INTEGER                                            :: i, status
      LOGICAL                                            :: needs_rebuild
      REAL(KIND=dp)                                      :: dq(9), hmat(3, 3), p0(9), p1(9), &
                                                            shift(3), x0(3, 3), x1(3, 3)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_transform_type)                          :: tf

      hmat = RESHAPE([9.0_dp, 0.0_dp, 0.0_dp, -4.0_dp, 8.0_dp, 0.0_dp, 3.0_dp, 2.0_dp, 10.0_dp], [3, 3])
      NULLIFY (cell); CALL cell_create(cell)
      CALL init_cell(cell, hmat=hmat, periodic=[1, 1, 1])
      ! The hydrogen atoms are given as other periodic images
      x0 = RESHAPE([0.1_dp, 0.2_dp, 0.3_dp, 1.9_dp, 0.3_dp, 0.3_dp, &
                    -0.35_dp, 1.94_dp, 0.49_dp], [3, 3])
      x0(:, 2) = x0(:, 2) + hmat(:, 2); x0(:, 3) = x0(:, 3) - hmat(:, 1) + hmat(:, 3)
      CALL tric_transform_init(tf, 3, z_num, x0, cell, cids, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_ok .AND. tf%q_size == 9, "triclinic water init")
      CALL tric_transform_calc_prims(tf, x0, p0, status)

      ! Move by 1.5 cell vectors in total
      shift = 1.5_dp*hmat(:, 2)/REAL(nstep, dp)
      DO i = 1, nstep
         x1 = x0 + SPREAD(shift, 2, 3)
         CALL tric_transform_diff(tf, x1, x0, dq, status)
         CALL check_close(NORM2(dq), NORM2(shift), 1.0E-10_dp, 0.0_dp, &
                          "drift is a pure translation")
         x0 = x1
         CALL tric_transform_needs_rebuild(tf, x0, needs_rebuild)
         CALL check_true(.NOT. needs_rebuild, "drift needs no rebuild")
      END DO
      CALL tric_transform_calc_prims(tf, x0, p1, status)
      CALL check_close(MAXVAL(ABS(p1(1:3) - p0(1:3))), 0.0_dp, 1.0E-10_dp, 0.0_dp, &
                       "drift keeps the molecule intact")
      CALL check_close(MAXVAL(ABS(p1(4:6) - p0(4:6) - 1.5_dp*hmat(:, 2))), 0.0_dp, 1.0E-10_dp, &
                       0.0_dp, "drift follows the molecule through the cell")
      CALL tric_transform_release(tf)
      CALL cell_release(cell)
   END SUBROUTINE test_periodic_drift

! **************************************************************************************************
!> \brief Test 9: Uphill steps are accepted only if the energy drops, and tiny steps update the model.
! **************************************************************************************************
   SUBROUTINE test_trust_region_model()

      INTEGER                                            :: status
      LOGICAL                                            :: accepted
      REAL(KIND=dp)                                      :: dq(1), pred_de
      TYPE(tric_backend_type)                            :: be

      CALL tric_backend_init(be, 1, 5, 0.2_dp, 1.0E-5_dp, 1.0_dp, 1.0E-6_dp, [1.0_dp], status)
      CALL check_true(status == tric_ok, "backend init")
      CALL tric_backend_observe_initial(be, 0.0_dp, [0.1_dp])

      CALL tric_backend_observe_trial(be, 0.05_dp, [0.4_dp], [0.2_dp], 0.2_dp, pred_de, accepted, status)
      CALL check_close(pred_de, 0.04_dp, 1.0E-14_dp, 0.0_dp, "predicted energy change")
      CALL check_true(.NOT. accepted .AND. be%trust < 0.2_dp, "uphill step is rejected")

      CALL tric_backend_observe_trial(be, -0.05_dp, [0.1_dp], [0.2_dp], 0.2_dp, pred_de, accepted, status)
      CALL check_true(accepted, "energy decrease is accepted")
      CALL tric_backend_release(be)

      ! pred_de < 0, actual_de > energy_tol, -1 < q_ratio = -0.5 < 0 (POOR uphill step) -> reject
      CALL tric_backend_init(be, 1, 5, 0.2_dp, 1.0E-5_dp, 1.0_dp, 1.0E-6_dp, [1.0_dp], status)
      CALL check_true(status == tric_ok, "uphill poor backend init")
      CALL tric_backend_observe_initial(be, 0.0_dp, [-0.2_dp])
      CALL tric_backend_observe_trial(be, 0.01_dp, [0.1_dp], [0.2_dp], 0.2_dp, pred_de, accepted, status)
      CALL check_close(pred_de, -0.02_dp, 1.0E-14_dp, 0.0_dp, "uphill poor pred_de")
      CALL check_true(.NOT. accepted .AND. be%trust < 0.2_dp .AND. be%reject_count == 1, &
                      "uphill poor step is rejected")
      CALL tric_backend_release(be)

      ! A tiny step close to convergence still teaches the model the true curvature of 3
      CALL tric_backend_init(be, 1, 5, 0.2_dp, 1.0E-5_dp, 1.0_dp, 1.0E-6_dp, [1.0_dp], status)
      CALL tric_backend_observe_initial(be, 0.0_dp, [-6.0E-6_dp])
      CALL tric_backend_observe_trial(be, -4.5E-12_dp, [-3.0E-6_dp], [1.0E-6_dp], 1.0E-6_dp, pred_de, &
                                      accepted, status)
      CALL tric_backend_raw_step(be, dq, status)
      CALL check_close(dq(1), 1.0E-6_dp, 1.0E-14_dp, 0.0_dp, "curvature from a tiny step")
      CALL tric_backend_release(be)
   END SUBROUTINE test_trust_region_model

! **************************************************************************************************
!> \brief Test 10: Square-planar rotator, linear-angle singularity guard, rank-deficient metric,
!>        and LP64 LAPACK workspace overflow guard (safe under -ffpe-trap=invalid,zero,overflow).
!> \param para_env MPI environment
! **************************************************************************************************
   SUBROUTINE test_review_edge_cases(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER, PARAMETER                                 :: cids3(3) = [1, 1, 1], &
                                                            cids4(4) = [1, 1, 1, 1], &
                                                            z_co2(3) = [6, 8, 8], &
                                                            z_sq(4) = [6, 6, 6, 6]
      REAL(KIND=dp), PARAMETER                           :: sq_s = 1.5_dp

      INTEGER                                            :: status
      LOGICAL                                            :: accepted, bork
      REAL(KIND=dp) :: ang, b_full(2, 3), b_rank1(2, 3), b_tiny(2, 3), dq_c4(12), dq_lin(9), &
         g_q(12), g_q9(9), nan_val, pred_de, rhs(2), rhs_nan(2), sol(2), x_c4(3, 4), &
         x_c4_col(3, 4), x_c4_out(3, 4), x_co2(3, 3), x_out(3, 3), x_sq(3, 4), x_tilt(3, 3), &
         x_y(3, 3)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(tric_backend_type)                            :: be
      TYPE(tric_transform_type)                          :: tf

      CALL make_cubic_cell(cell, 50.0_dp, .FALSE.)

      ! Square-planar symmetric cluster: quaternion overlap eigenvalues are [8s^2, 0, 0, -8s^2]
      x_sq = RESHAPE([sq_s, sq_s, 0.0_dp, -sq_s, sq_s, 0.0_dp, &
                      -sq_s, -sq_s, 0.0_dp, sq_s, -sq_s, 0.0_dp], [3, 4])
      CALL tric_transform_init(tf, 4, z_sq, x_sq, cell, cids4, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_ok .AND. tf%q_size == 12, "square-planar cluster init")
      CALL tric_transform_grad(tf, x_sq, x_sq, g_q, status)
      CALL check_true(status == tric_ok .AND. ALL(ieee_is_finite(g_q)), "square-planar grad finite")
      CALL tric_transform_release(tf)

      ! Linear-angle singularity guard: CO2 initialized along x (e0 along y), pushed near/onto y
      x_co2(:, 1) = 0.0_dp; x_co2(:, 2) = [2.2_dp, 0.0_dp, 0.0_dp]; x_co2(:, 3) = -x_co2(:, 2)
      CALL tric_transform_init(tf, 3, z_co2, x_co2, cell, cids3, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_ok .AND. tf%q_size == 9, "CO2 linear init")

      ! Tilt to cos(angle to e0=y) = 0.985, then request a step pushing past e0 (cos > 0.99)
      ang = ACOS(0.985_dp)
      x_tilt(:, 1) = 0.0_dp
      x_tilt(:, 2) = 2.2_dp*[SIN(ang), COS(ang), 0.0_dp]; x_tilt(:, 3) = -x_tilt(:, 2)
      x_y(:, 1) = 0.0_dp; x_y(:, 2) = [0.0_dp, 2.2_dp, 0.0_dp]; x_y(:, 3) = -x_y(:, 2)
      CALL tric_transform_diff(tf, x_y, x_tilt, dq_lin, status)
      CALL check_true(status == tric_ok, "CO2 diff onto e0 finite")
      CALL tric_transform_attempt_realize(tf, x_tilt, dq_lin, x_out, bork, status)
      CALL check_true(status == tric_ok .AND. bork, "CO2 step toward e0 sets bork cleanly")
      CALL check_true(ALL(ieee_is_finite(x_out)), "CO2 bork output finite")

      ! Exact collinear v || e0 (c1 == 0) must not trigger FPE traps
      CALL tric_transform_grad(tf, x_y, x_y, g_q9, status)
      CALL check_true(ALL(ieee_is_finite(g_q9)), "CO2 collinear grad finite")
      CALL tric_transform_attempt_realize(tf, x_y, 0.01_dp*dq_lin, x_out, bork, status)
      CALL check_true(status == tric_ok .AND. bork .AND. ALL(ieee_is_finite(x_out)), &
                      "CO2 collinear realize sets bork without FPE")
      CALL tric_transform_release(tf)

      ! 4-carbon collinear torsion guard: A(-2.5,1.25,0), B(0,0,0), C(2.5,0,0), D(2.5,0,2.5)
      ! Trial pushing A to (-2.5,0,0) makes A-B-C collinear (ATAN2(0,0) in unguarded torsion_val)
      x_c4 = RESHAPE([-2.5_dp, 1.25_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
                      2.5_dp, 0.0_dp, 0.0_dp, 2.5_dp, 0.0_dp, 2.5_dp], [3, 4])
      x_c4_col = RESHAPE([-2.5_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, &
                          2.5_dp, 0.0_dp, 0.0_dp, 2.5_dp, 0.0_dp, 2.5_dp], [3, 4])
      CALL tric_transform_init(tf, 4, z_sq, x_c4, cell, cids4, 1.15_dp, tric_coord_global, &
                               para_env, status)
      CALL check_true(status == tric_ok .AND. tf%q_size == 12, "C4 torsion init")
      CALL tric_transform_diff(tf, x_c4_col, x_c4, dq_c4, status)
      CALL check_true(status == tric_ok .AND. ALL(ieee_is_finite(dq_c4)), &
                      "C4 collinear torsion diff finite")
      CALL tric_transform_attempt_realize(tf, x_c4, dq_c4, x_c4_out, bork, status)
      CALL check_true(status == tric_ok .AND. bork .AND. ALL(ieee_is_finite(x_c4_out)), &
                      "C4 collinear torsion realize sets bork cleanly")
      CALL tric_transform_release(tf)
      CALL cell_release(cell)

      ! Gram matrix metric solver: full-rank ok, rank-deficient, near-singular, and NaN fail cleanly
      rhs = [2.0_dp, 3.0_dp]
      b_full = RESHAPE([1.0_dp, 0.0_dp, 0.0_dp, 1.0_dp, 0.0_dp, 0.0_dp], [2, 3])
      CALL solve_metric_eigh(2, 3, b_full, rhs, sol, status)
      CALL check_true(status == tric_ok, "full-rank metric solve ok")
      CALL check_close(sol(1), 2.0_dp, 1.0E-12_dp, 0.0_dp, "full-rank sol(1)")
      CALL check_close(sol(2), 3.0_dp, 1.0E-12_dp, 0.0_dp, "full-rank sol(2)")

      nan_val = ieee_value(0.0_dp, ieee_quiet_nan)
      rhs_nan = [nan_val, 1.0_dp]
      CALL solve_metric_eigh(2, 3, b_full, rhs_nan, sol, status)
      CALL check_true(status == tric_err_numerical, "NaN RHS metric solve returns error")

      b_rank1 = RESHAPE([1.0_dp, 1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp], [2, 3])
      CALL solve_metric_eigh(2, 3, b_rank1, rhs, sol, status)
      CALL check_true(status == tric_err_numerical, "rank-deficient metric returns error")

      b_tiny = RESHAPE([1.0_dp, 0.0_dp, 0.0_dp, 1.0E-5_dp, 0.0_dp, 0.0_dp], [2, 3])
      CALL solve_metric_eigh(2, 3, b_tiny, rhs, sol, status)
      CALL check_true(status == tric_err_numerical, "near-singular metric returns error")

      ! Nonfinite gradient must be rejected even with decreasing energy
      CALL tric_backend_init(be, 1, 5, 0.2_dp, 1.0E-5_dp, 1.0_dp, 1.0E-6_dp, [1.0_dp], status)
      CALL check_true(status == tric_ok, "NaN grad backend init")
      CALL tric_backend_observe_initial(be, 0.0_dp, [-0.2_dp])
      CALL tric_backend_observe_trial(be, -0.05_dp, [nan_val], [0.2_dp], 0.2_dp, pred_de, &
                                      accepted, status)
      CALL check_true(status == tric_err_numerical .AND. .NOT. accepted, &
                      "NaN gradient rejected despite lower energy")
      CALL tric_backend_release(be)

      ! LP64 LAPACK dsyevd workspace overflow guard (no allocation, safe for HUGE(0))
      CALL check_true(sym_eigh_workspace_ok(100), "workspace ok for n=100")
      CALL check_true(sym_eigh_workspace_ok(32766), "workspace ok for n=32766")
      CALL check_true(.NOT. sym_eigh_workspace_ok(32767), "workspace rejected for n=32767")
      CALL check_true(.NOT. sym_eigh_workspace_ok(40000), "workspace rejected for n=40000")
      CALL check_true(.NOT. sym_eigh_workspace_ok(HUGE(0)), "workspace rejected for n=HUGE(0)")
   END SUBROUTINE test_review_edge_cases

END PROGRAM tric_unittest
