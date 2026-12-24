!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Lightweight native Fortran 2008 Translation-Rotation Internal Coordinates (TRIC) engine.
!> \details Implements covalent topology with non-winding BFS sub-block partitioning, quaternion
!>          exponential-map rotations with linear-molecule regularization, 14 primitive internal
!>          coordinate types, sparse Wilson B assembly, unified dimension-reduced DLC construction
!>          via M = B0^T B0 distributed across MPI ranks by block, exact gradient mapping,
!>          damped-Newton back-transformation, and Schlegel initial Hessian diagonals.
! **************************************************************************************************
MODULE tric_coords

   USE cell_methods,                    ONLY: cell_create
   USE cell_types,                      ONLY: cell_copy,&
                                              cell_release,&
                                              cell_type,&
                                              pbc
   USE ieee_arithmetic,                 ONLY: ieee_is_finite
   USE input_constants,                 ONLY: tric_coord_auto,&
                                              tric_coord_global
   USE kinds,                           ONLY: dp,&
                                              int_8
   USE mathconstants,                   ONLY: pi
   USE mathlib,                         ONLY: vector_product
   USE message_passing,                 ONLY: mp_para_env_type
   USE physcon,                         ONLY: bohr
   USE util,                            ONLY: sort
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'tric_coords'

   INTEGER, PARAMETER, PUBLIC :: tric_ok = 0, &
                                 tric_err_invalid = 1, &
                                 tric_err_numerical = 2, &
                                 tric_err_unrealizable = 3

   INTEGER, PARAMETER, PUBLIC :: tric_prim_distance = 1, &
                                 tric_prim_angle = 2, &
                                 tric_prim_linear_angle = 3, &
                                 tric_prim_out_of_plane = 4, &
                                 tric_prim_dihedral = 5, &
                                 tric_prim_cart_x = 6, &
                                 tric_prim_cart_y = 7, &
                                 tric_prim_cart_z = 8, &
                                 tric_prim_trans_x = 9, &
                                 tric_prim_trans_y = 10, &
                                 tric_prim_trans_z = 11, &
                                 tric_prim_rot_a = 12, &
                                 tric_prim_rot_b = 13, &
                                 tric_prim_rot_c = 14

   REAL(KIND=dp), PARAMETER, PUBLIC  :: tric_geom_eps = 1.0E-12_dp
   REAL(KIND=dp), PARAMETER, PUBLIC  :: tric_lin_thre = 0.95_dp
   ! |cos| of an angle built as a regular one (|cos| < tric_lin_thre) that requires a rebuild
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_lin_rebuild = 0.98_dp
   ! |cos| between linear-angle axis and reference axis e0 triggering rebuild / blocking realization
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_lin_axis_rebuild = 0.9_dp
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_lin_axis_singular = 0.99_dp
   ! Minimum |sin| of defining-plane angles in torsion/out-of-plane primitives during back-transform
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_torsion_sin_singular = 1.0E-3_dp
   ! Quaternion overlap eigenvalue ratio evals(1)/evals(2) below which a fragment is regularized
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_quat_lin_ratio = 1.03_dp
   ! Minimum eigenvalue gap evals(1) - evals(k) used in quaternion eigenvector derivatives
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_quat_gap_tol = 1.0E-6_dp
   ! Fraction of pi rotation angle triggering a coordinate rebuild
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_rot_rebuild_frac = 0.9_dp
   ! Maximum internal residual norm accepted at the end of damped-Newton back-transformation
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_bt_max_res = 0.1_dp
   REAL(KIND=dp), PARAMETER, PUBLIC  :: tric_dlc_eig_tol = 1.0E-6_dp
   INTEGER, PARAMETER, PUBLIC        :: tric_max_frag_atoms = 80

   ! ASE covalent radii (Angstrom) for Z = 0..118 (matches geomeTRIC bond detection)
   REAL(KIND=dp), PARAMETER, PRIVATE :: ase_cov_rad_ang(0:118) = [ &
                                        0.20_dp, 0.31_dp, 0.28_dp, 1.28_dp, 0.96_dp, 0.84_dp, 0.76_dp, 0.71_dp, 0.66_dp, 0.57_dp, &
                                        0.58_dp, 1.66_dp, 1.41_dp, 1.21_dp, 1.11_dp, 1.07_dp, 1.05_dp, 1.02_dp, 1.06_dp, 2.03_dp, &
                                        1.76_dp, 1.70_dp, 1.60_dp, 1.53_dp, 1.39_dp, 1.39_dp, 1.32_dp, 1.26_dp, 1.24_dp, 1.32_dp, &
                                        1.22_dp, 1.22_dp, 1.20_dp, 1.19_dp, 1.20_dp, 1.20_dp, 1.16_dp, 2.20_dp, 1.95_dp, 1.90_dp, &
                                        1.75_dp, 1.64_dp, 1.54_dp, 1.47_dp, 1.46_dp, 1.42_dp, 1.39_dp, 1.45_dp, 1.44_dp, 1.42_dp, &
                                        1.39_dp, 1.39_dp, 1.38_dp, 1.39_dp, 1.40_dp, 2.44_dp, 2.15_dp, 2.07_dp, 2.04_dp, 2.03_dp, &
                                        2.01_dp, 1.99_dp, 1.98_dp, 1.98_dp, 1.96_dp, 1.94_dp, 1.92_dp, 1.92_dp, 1.89_dp, 1.90_dp, &
                                        1.87_dp, 1.87_dp, 1.75_dp, 1.70_dp, 1.62_dp, 1.51_dp, 1.44_dp, 1.41_dp, 1.36_dp, 1.36_dp, &
                                        1.32_dp, 1.45_dp, 1.46_dp, 1.48_dp, 1.40_dp, 1.50_dp, 1.50_dp, 2.60_dp, 2.21_dp, 2.15_dp, &
                                        2.06_dp, 2.00_dp, 1.96_dp, 1.90_dp, 1.87_dp, 1.80_dp, 1.69_dp, 2.00_dp, 2.00_dp, 2.00_dp, &
                                        2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, &
                                        2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp, 2.00_dp]

   TYPE :: int_line_type
      INTEGER                            :: n_len = 0
      INTEGER, ALLOCATABLE               :: atoms(:)
   END TYPE int_line_type

   TYPE, PUBLIC :: tric_rotator_type
      INTEGER                            :: natoms = 0
      INTEGER, ALLOCATABLE               :: atoms(:)
      REAL(KIND=dp), ALLOCATABLE         :: y_centered(:, :)
      REAL(KIND=dp)                      :: rquat(4) = [1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]
      REAL(KIND=dp)                      :: rnorm = 0.0_dp
   END TYPE tric_rotator_type

   TYPE, PUBLIC :: tric_prim_type
      INTEGER                            :: ptype = 0
      INTEGER                            :: a = 0, b = 0, c = 0, d = 0
      INTEGER                            :: axis = 0
      INTEGER                            :: rot_idx = 0
      REAL(KIND=dp)                      :: w = 1.0_dp
      REAL(KIND=dp)                      :: e0(3) = 0.0_dp
   END TYPE tric_prim_type

   TYPE, PUBLIC :: tric_frag_type
      INTEGER                            :: natoms = 0
      INTEGER, ALLOCATABLE               :: atoms(:)
   END TYPE tric_frag_type

   TYPE, PUBLIC :: tric_dlc_block_type
      INTEGER                            :: n_prims = 0
      INTEGER, ALLOCATABLE               :: prim_indices(:)
      INTEGER                            :: n_atoms = 0
      INTEGER, ALLOCATABLE               :: atom_indices(:)
      INTEGER                            :: q_size = 0
      INTEGER                            :: q_offset = 0
      ! Rank that stores and applies this block, -1 for a block without free coordinates
      INTEGER                            :: owner_rank = -1
      ! Stored on owner_rank only: U_b^T with shape (q_size, n_prims)
      REAL(KIND=dp), ALLOCATABLE         :: vectors_t(:, :)
   END TYPE tric_dlc_block_type

   TYPE, PUBLIC :: tric_transform_type
      INTEGER                            :: natoms = 0
      INTEGER, ALLOCATABLE               :: z_num(:)
      REAL(KIND=dp), ALLOCATABLE         :: reference_x(:, :)
      ! .FALSE. for Cartesian components held by a fixed-atom constraint, (3, natoms)
      LOGICAL, ALLOCATABLE               :: is_free(:, :)
      TYPE(cell_type), POINTER           :: cell => NULL()
      INTEGER                            :: nfrags = 0
      TYPE(tric_frag_type), ALLOCATABLE  :: frags(:)
      INTEGER                            :: nprims = 0
      TYPE(tric_prim_type), ALLOCATABLE  :: prims(:)
      INTEGER                            :: nrotators = 0
      TYPE(tric_rotator_type), ALLOCATABLE :: rotators(:)
      INTEGER                            :: coord_mode = tric_coord_auto
      INTEGER                            :: q_size = 0
      INTEGER                            :: nblocks = 0
      TYPE(tric_dlc_block_type), ALLOCATABLE :: blocks(:)
      INTEGER, ALLOCATABLE               :: atom_to_local(:)
      TYPE(mp_para_env_type), POINTER    :: para_env => NULL()
   END TYPE tric_transform_type

   PUBLIC :: tric_transform_init, &
             tric_transform_release, &
             tric_transform_calc_prims, &
             tric_transform_project_prim, &
             tric_transform_diff, &
             tric_transform_grad, &
             tric_transform_cart_step, &
             tric_transform_attempt_realize, &
             tric_transform_needs_rebuild, &
             tric_transform_guess_hess_diag, &
             sym_eigh_workspace_ok, &
             solve_metric_eigh

   EXTERNAL :: dgemm, dgemv, dsyev, dsyevd

CONTAINS

! **************************************************************************************************
!> \brief Check whether dsyevd workspace sizes fit in default (LP64) INTEGER.
!> \param n symmetric matrix dimension
!> \return .TRUE. if workspace fits without integer overflow
! **************************************************************************************************
   PURE FUNCTION sym_eigh_workspace_ok(n) RESULT(ok)
      INTEGER, INTENT(IN)                                :: n
      LOGICAL                                            :: ok

      INTEGER(KIND=int_8), PARAMETER :: max_dim_safe = 1000000000_int_8

      INTEGER                                            :: i_lim
      INTEGER(KIND=int_8)                                :: liwork_8, lwork_8, n_8

      IF (n < 0) THEN
         ok = .FALSE.; RETURN
      END IF
      IF (n <= 1) THEN
         ok = .TRUE.; RETURN
      END IF
      n_8 = INT(n, int_8)
      ! Bound n before squaring so 2*n_8*n_8 cannot overflow int_8 even for n = HUGE(0)
      IF (n_8 > max_dim_safe) THEN
         ok = .FALSE.; RETURN
      END IF
      lwork_8 = 1_int_8 + 6_int_8*n_8 + 2_int_8*n_8*n_8
      liwork_8 = 3_int_8 + 5_int_8*n_8
      i_lim = HUGE(i_lim)
      ok = (lwork_8 <= INT(i_lim, int_8)) .AND. (liwork_8 <= INT(i_lim, int_8))
   END FUNCTION sym_eigh_workspace_ok

! **************************************************************************************************
!> \brief Symmetric eigensolver (LAPACK dsyevd with dsyev fallback), ascending eigenvalues.
!> \param n matrix dimension
!> \param mat input symmetric matrix, overwritten with eigenvectors on exit
!> \param evals eigenvalues in ascending order
!> \param status tric_ok, tric_err_invalid (workspace overflow), or tric_err_numerical
! **************************************************************************************************
   SUBROUTINE sym_eigh_asc(n, mat, evals, status)
      INTEGER, INTENT(IN)                                :: n
      REAL(KIND=dp), INTENT(INOUT)                       :: mat(n, n)
      REAL(KIND=dp), INTENT(OUT)                         :: evals(n)
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: info, liwork, lwork
      INTEGER(KIND=int_8)                                :: n_8
      INTEGER, ALLOCATABLE                               :: iwork(:)
      REAL(KIND=dp), ALLOCATABLE                         :: backup(:, :), work(:)

      status = tric_ok
      IF (n <= 0) RETURN
      IF (n == 1) THEN
         evals(1) = mat(1, 1); mat(1, 1) = 1.0_dp; RETURN
      END IF
      IF (.NOT. sym_eigh_workspace_ok(n)) THEN
         status = tric_err_invalid; RETURN
      END IF
      n_8 = INT(n, int_8)
      lwork = INT(1_int_8 + 6_int_8*n_8 + 2_int_8*n_8*n_8)
      liwork = INT(3_int_8 + 5_int_8*n_8); info = 0
      ALLOCATE (backup(n, n), work(lwork), iwork(liwork))
      backup = mat
      CALL dsyevd('V', 'L', n, mat, n, evals, work, lwork, iwork, liwork, info)
      IF (info /= 0) THEN
         mat = backup; info = 0
         CALL dsyev('V', 'L', n, mat, n, evals, work, lwork, info)
      END IF
      DEALLOCATE (backup, work, iwork)
      IF (info /= 0) status = tric_err_numerical
   END SUBROUTINE sym_eigh_asc

! **************************************************************************************************
!> \brief Build 4x4 quaternion overlap matrix F and solve its largest eigenpair (descending).
!> \param n number of fragment atoms
!> \param x_c centered current coordinates (3, n)
!> \param y_c centered reference coordinates (3, n)
!> \param reg diagonal regularization shift (4)
!> \param evals descending eigenvalues (4)
!> \param evecs eigenvectors matching evals (4, 4)
! **************************************************************************************************
   SUBROUTINE solve_quat_f(n, x_c, y_c, reg, evals, evecs)
      INTEGER, INTENT(IN)                                :: n
      REAL(KIND=dp), INTENT(IN)                          :: x_c(3, n), y_c(3, n), reg(4)
      REAL(KIND=dp), INTENT(OUT)                         :: evals(4), evecs(4, 4)

      INTEGER                                            :: info
      REAL(KIND=dp)                                      :: fmat(4, 4), rm(3, 3), w(4), work(32)

      rm = MATMUL(x_c, TRANSPOSE(y_c))
      fmat(1, 1) = rm(1, 1) + rm(2, 2) + rm(3, 3) + reg(1)
      fmat(2, 1) = rm(2, 3) - rm(3, 2); fmat(1, 2) = fmat(2, 1)
      fmat(3, 1) = rm(3, 1) - rm(1, 3); fmat(1, 3) = fmat(3, 1)
      fmat(4, 1) = rm(1, 2) - rm(2, 1); fmat(1, 4) = fmat(4, 1)
      fmat(2, 2) = rm(1, 1) - rm(2, 2) - rm(3, 3) + reg(2)
      fmat(3, 2) = rm(1, 2) + rm(2, 1); fmat(2, 3) = fmat(3, 2)
      fmat(4, 2) = rm(1, 3) + rm(3, 1); fmat(2, 4) = fmat(4, 2)
      fmat(3, 3) = rm(2, 2) - rm(3, 3) - rm(1, 1) + reg(3)
      fmat(4, 3) = rm(2, 3) + rm(3, 2); fmat(3, 4) = fmat(4, 3)
      fmat(4, 4) = rm(3, 3) - rm(2, 2) - rm(1, 1) + reg(4)

      info = 0
      CALL dsyev('V', 'L', 4, fmat, 4, w, work, 32, info)
      evals = w(4:1:-1)
      evecs = fmat(:, 4:1:-1)
   END SUBROUTINE solve_quat_f

! **************************************************************************************************
!> \brief Compute expmap scalar factor 2*acos(q0)/sqrt(1-q0^2) and its derivative w.r.t. q0.
!> \param q0_in scalar component of unit quaternion
!> \param fac expmap scale factor
!> \param dfac derivative d(fac)/dq0
! **************************************************************************************************
   PURE SUBROUTINE calc_fac_dfac(q0_in, fac, dfac)
      REAL(KIND=dp), INTENT(IN)                          :: q0_in
      REAL(KIND=dp), INTENT(OUT)                         :: fac, dfac

      REAL(KIND=dp)                                      :: ang, q0, qm1, s, s2

      q0 = MIN(1.0_dp, MAX(-1.0_dp, q0_in))
      qm1 = q0 - 1.0_dp
      IF (ABS(qm1) < 1.0E-8_dp) THEN
         fac = 2.0_dp - 2.0_dp*qm1/3.0_dp
         dfac = -2.0_dp/3.0_dp
      ELSE
         s2 = 1.0_dp - q0*q0; s = SQRT(s2); ang = ACOS(q0)
         fac = 2.0_dp*ang/s
         dfac = -2.0_dp/s2 + 2.0_dp*q0*ang/(s*s2)
      END IF
   END SUBROUTINE calc_fac_dfac

! **************************************************************************************************
!> \brief Reset a fragment rotator reference frame and configure linear-molecule regularization.
!> \param rot rotator state
!> \param x0 new reference coordinates (3, natoms)
! **************************************************************************************************
   SUBROUTINE rotator_reset(rot, x0)
      TYPE(tric_rotator_type), INTENT(INOUT)             :: rot
      REAL(KIND=dp), INTENT(IN)                          :: x0(:, :)

      REAL(KIND=dp)                                      :: c(3), evals(4), evecs(4, 4), ratio

      c = SUM(x0(1:3, rot%atoms), DIM=2)/REAL(rot%natoms, dp)
      rot%y_centered = x0(1:3, rot%atoms) - SPREAD(c, 2, rot%natoms)
      rot%rquat = [1.0_dp, 0.0_dp, 0.0_dp, 0.0_dp]
      rot%rnorm = 0.0_dp

      CALL solve_quat_f(rot%natoms, rot%y_centered, rot%y_centered, [0.0_dp, 0.0_dp, 0.0_dp, 0.0_dp], &
                        evals, evecs)
      ! Guard against zero/tiny evals(2) (e.g. square-planar clusters have evals = [2s, 0, 0, -2s])
      IF (ABS(evals(2)) > tric_geom_eps*ABS(evals(1))) THEN
         ratio = evals(1)/evals(2)
      ELSE
         ratio = 1.0E30_dp
      END IF
      IF (ratio < tric_quat_lin_ratio .AND. ratio > 0.0_dp) rot%rnorm = 0.1_dp*evals(1)
   END SUBROUTINE rotator_reset

! **************************************************************************************************
!> \brief Evaluate exponential-map rotation vector and optionally its analytic derivatives.
!> \param rot rotator state
!> \param xyz current Cartesian coordinates (3, natoms)
!> \param v_out optional 3-component rotation vector
!> \param deriv_out optional analytic derivatives (3, 3, rot%natoms): (comp, ax, atom_in_frag)
! **************************************************************************************************
   SUBROUTINE rotator_eval(rot, xyz, v_out, deriv_out)
      TYPE(tric_rotator_type), INTENT(IN)                :: rot
      REAL(KIND=dp), INTENT(IN)                          :: xyz(:, :)
      REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: v_out(3), deriv_out(3, 3, rot%natoms)

      INTEGER                                            :: comp, i, k, n
      REAL(KIND=dp)                                      :: c(3), dfac, dfq(4, 3), evals(4), &
                                                            evecs(4, 4), fac, minv(4, 4), q(4), &
                                                            sv, v(3), wmat(3, 4), y0, y1, y2
      REAL(KIND=dp), ALLOCATABLE                         :: x_c(:, :)

      n = rot%natoms
      c = SUM(xyz(1:3, rot%atoms), DIM=2)/REAL(n, dp)
      x_c = xyz(1:3, rot%atoms) - SPREAD(c, 2, n)
      CALL solve_quat_f(n, x_c, rot%y_centered, rot%rnorm*rot%rquat, evals, evecs)
      DEALLOCATE (x_c)
      q = evecs(1:4, 1)
      IF (q(1) < 0.0_dp) q = -q
      CALL calc_fac_dfac(q(1), fac, dfac)
      v = fac*q(2:4)
      IF (PRESENT(v_out)) v_out = v
      IF (.NOT. PRESENT(deriv_out)) RETURN

      minv = 0.0_dp
      DO k = 2, 4
         sv = evals(1) - evals(k)
         IF (ABS(sv) > tric_quat_gap_tol) THEN
            minv = minv + (1.0_dp/sv)*SPREAD(evecs(:, k), 2, 4)*SPREAD(evecs(:, k), 1, 4)
         END IF
      END DO
      DO comp = 1, 3
         wmat(comp, 1:4) = dfac*q(comp + 1)*minv(1, 1:4) + fac*minv(comp + 1, 1:4)
      END DO
      DO i = 1, n
         y0 = rot%y_centered(1, i); y1 = rot%y_centered(2, i); y2 = rot%y_centered(3, i)
         dfq(:, 1) = [y0*q(1) - y2*q(3) + y1*q(4), y0*q(2) + y1*q(3) + y2*q(4), &
                      -y2*q(1) + y1*q(2) - y0*q(3), y1*q(1) + y2*q(2) - y0*q(4)]
         dfq(:, 2) = [y1*q(1) + y2*q(2) - y0*q(4), y2*q(1) - y1*q(2) + y0*q(3), &
                      y0*q(2) + y1*q(3) + y2*q(4), -y0*q(1) + y2*q(3) - y1*q(4)]
         dfq(:, 3) = [y2*q(1) - y1*q(2) + y0*q(3), -y1*q(1) - y2*q(2) + y0*q(4), &
                      y0*q(1) - y2*q(3) + y1*q(4), y0*q(2) + y1*q(3) + y2*q(4)]
         deriv_out(:, :, i) = MATMUL(wmat, dfq)
      END DO
   END SUBROUTINE rotator_eval

! **************************************************************************************************
!> \brief Wrapped difference between two exponential-map rotation vectors (modulo 2*pi).
!> \param v1_in first rotation vector
!> \param v2_in second rotation vector
!> \param v_diff output wrapped difference v1 - v2
! **************************************************************************************************
   PURE SUBROUTINE calc_rot_vec_diff(v1_in, v2_in, v_diff)
      REAL(KIND=dp), INTENT(IN)                          :: v1_in(3), v2_in(3)
      REAL(KIND=dp), INTENT(OUT)                         :: v_diff(3)

      INTEGER                                            :: dir, iter
      LOGICAL                                            :: swapped
      REAL(KIND=dp)                                      :: a(3), b(3), d0, d1, n1, n2, step(3)

      n1 = NORM2(v1_in); n2 = NORM2(v2_in)
      IF (n1 < 1.0E-6_dp .AND. n2 < 1.0E-6_dp) THEN
         v_diff = v1_in - v2_in; RETURN
      END IF
      swapped = (n1*n1 < n2*n2)
      a = MERGE(v2_in, v1_in, swapped); b = MERGE(v1_in, v2_in, swapped)
      step = (2.0_dp*pi/MAX(n1, n2))*a
      DO dir = 1, -1, -2
         DO iter = 1, 64
            d0 = SUM((a - b)**2); a = a + REAL(dir, dp)*step; d1 = SUM((a - b)**2)
            IF (d1 > d0) THEN
               a = a - REAL(dir, dp)*step; EXIT
            END IF
         END DO
      END DO
      v_diff = MERGE(b - a, a - b, swapped)
   END SUBROUTINE calc_rot_vec_diff

! **************************************************************************************************
!> \brief Angle a-b-c in radians.
!> \param xyz Cartesian coordinates (3, natoms)
!> \param a terminal atom 1
!> \param b central atom
!> \param c terminal atom 2
!> \return angle in [0, pi]
! **************************************************************************************************
   PURE FUNCTION angle_val(xyz, a, b, c) RESULT(ang)
      REAL(KIND=dp), INTENT(IN)                          :: xyz(:, :)
      INTEGER, INTENT(IN)                                :: a, b, c
      REAL(KIND=dp)                                      :: ang

      REAL(KIND=dp)                                      :: n1, n2, v1(3), v2(3)

      v1 = xyz(1:3, a) - xyz(1:3, b); v2 = xyz(1:3, c) - xyz(1:3, b)
      n1 = NORM2(v1); n2 = NORM2(v2)
      IF (n1 < tric_geom_eps .OR. n2 < tric_geom_eps) THEN
         ang = 0.0_dp
      ELSE
         ang = ACOS(MIN(1.0_dp, MAX(-1.0_dp, DOT_PRODUCT(v1, v2)/(n1*n2))))
      END IF
   END FUNCTION angle_val

! **************************************************************************************************
!> \brief Analytic gradient of bend angle m-o-n w.r.t. atoms m, o, n.
!> \param xyz Cartesian coordinates (3, natoms)
!> \param m terminal atom 1
!> \param o central atom
!> \param n terminal atom 2
!> \param dm gradient w.r.t. m
!> \param do_g gradient w.r.t. o
!> \param dn gradient w.r.t. n
! **************************************************************************************************
   PURE SUBROUTINE angle_deriv(xyz, m, o, n, dm, do_g, dn)
      REAL(KIND=dp), INTENT(IN)                          :: xyz(:, :)
      INTEGER, INTENT(IN)                                :: m, o, n
      REAL(KIND=dp), INTENT(OUT)                         :: dm(3), do_g(3), dn(3)

      REAL(KIND=dp)                                      :: axis(3), u(3), un, up(3), v(3), vn, &
                                                            vp(3), w(3), wp(3)

      up = xyz(1:3, m) - xyz(1:3, o); vp = xyz(1:3, n) - xyz(1:3, o)
      un = NORM2(up); vn = NORM2(vp)
      IF (un < tric_geom_eps .OR. vn < tric_geom_eps) THEN
         dm = 0.0_dp; do_g = 0.0_dp; dn = 0.0_dp; RETURN
      END IF
      u = up/un; v = vp/vn
      IF (NORM2(u + v) < 1.0E-10_dp .OR. NORM2(u - v) < 1.0E-10_dp) THEN
         ! The bending plane is undefined: take the Cartesian axis least parallel to the bond
         axis = 0.0_dp; axis(MINLOC(ABS(u), 1)) = 1.0_dp
         wp = vector_product(u, axis)
      ELSE
         wp = vector_product(u, v)
      END IF
      w = wp/NORM2(wp)
      dm = vector_product(u, w)/un; dn = vector_product(w, v)/vn; do_g = -(dm + dn)
   END SUBROUTINE angle_deriv

! **************************************************************************************************
!> \brief Evaluate LinearAngle value and optionally its analytic gradients w.r.t. a, b, c.
!> \param prim linear-angle primitive
!> \param xyz Cartesian coordinates (3, natoms)
!> \param val_out optional coordinate value
!> \param da optional gradient w.r.t. atom a
!> \param db optional gradient w.r.t. atom b
!> \param dc optional gradient w.r.t. atom c
! **************************************************************************************************
   SUBROUTINE linear_angle_eval(prim, xyz, val_out, da, db, dc)
      TYPE(tric_prim_type), INTENT(IN)                   :: prim
      REAL(KIND=dp), INTENT(IN)                          :: xyz(:, :)
      REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: val_out, da(3), db(3), dc(3)

      INTEGER                                            :: i
      REAL(KIND=dp) :: c1(3), c2(3), dc1(3, 3), dc2(3, 3), de(3, 3), de1(3, 3), de2(3, 3), &
                       deba(3, 3), debc(3, 3), dev(3, 3), e(3), e1(3), e2(3), eba(3), ebc(3), &
                       ev(3), nc1, nc2, nv, nvba, nvbc, t_ba(3), t_bc(3), t_e(3), v(3), vba(3), &
                       vbc(3)

      IF (PRESENT(val_out)) val_out = 0.0_dp
      IF (PRESENT(da)) da = 0.0_dp
      IF (PRESENT(db)) db = 0.0_dp
      IF (PRESENT(dc)) dc = 0.0_dp

      v = xyz(1:3, prim%c) - xyz(1:3, prim%a); nv = NORM2(v)
      IF (nv < tric_geom_eps) RETURN
      ev = v/nv
      c1 = vector_product(ev, prim%e0); nc1 = NORM2(c1)
      IF (nc1 < tric_geom_eps) RETURN
      e1 = c1/nc1
      c2 = vector_product(ev, e1); nc2 = NORM2(c2)
      IF (nc2 < tric_geom_eps) RETURN
      e2 = c2/nc2
      vba = xyz(1:3, prim%a) - xyz(1:3, prim%b); nvba = NORM2(vba)
      vbc = xyz(1:3, prim%c) - xyz(1:3, prim%b); nvbc = NORM2(vbc)
      IF (nvba < tric_geom_eps .OR. nvbc < tric_geom_eps) RETURN
      eba = vba/nvba; ebc = vbc/nvbc
      e = MERGE(e1, e2, prim%axis == 1)
      IF (PRESENT(val_out)) val_out = DOT_PRODUCT(eba, e) + DOT_PRODUCT(ebc, e)
      IF (.NOT. PRESENT(da)) RETURN

      dev = d_unit_vec(v)
      DO i = 1, 3
         dc1(i, 1:3) = vector_product(dev(i, 1:3), prim%e0)
      END DO
      de1 = MATMUL(dc1, d_unit_vec(c1))
      DO i = 1, 3
         dc2(i, 1:3) = vector_product(ev, de1(i, 1:3)) + vector_product(dev(i, 1:3), e1)
      END DO
      de2 = MATMUL(dc2, d_unit_vec(c2))
      deba = d_unit_vec(vba); debc = d_unit_vec(vbc)
      IF (prim%axis == 1) THEN
         de = de1
      ELSE
         de = de2
      END IF
      t_ba = MATMUL(deba, e); t_bc = MATMUL(debc, e); t_e = MATMUL(de, eba + ebc)
      da = t_ba - t_e; db = -t_ba - t_bc; dc = t_e + t_bc
   CONTAINS
! **************************************************************************************************
!> \brief Jacobian M(i,j) = d(u_j)/d(a_i) of unit vector u = a / ||a||.
!> \param a 3-vector
!> \return 3x3 Jacobian matrix
! **************************************************************************************************
      PURE FUNCTION d_unit_vec(a) RESULT(jmat)
         REAL(KIND=dp), INTENT(IN)                          :: a(3)
         REAL(KIND=dp)                                      :: jmat(3, 3)

         INTEGER                                            :: k
         REAL(KIND=dp)                                      :: inv_n, nrm

         nrm = NORM2(a)
         IF (nrm < tric_geom_eps) THEN
            jmat = 0.0_dp; RETURN
         END IF
         inv_n = 1.0_dp/nrm
         jmat = -(inv_n**3)*SPREAD(a, 2, 3)*SPREAD(a, 1, 3)
         DO k = 1, 3
            jmat(k, k) = jmat(k, k) + inv_n
         END DO
      END FUNCTION d_unit_vec
   END SUBROUTINE linear_angle_eval

! **************************************************************************************************
!> \brief Dihedral / out-of-plane torsion angle a-b-c-d in [-pi, pi].
!> \param xyz Cartesian coordinates (3, natoms)
!> \param a atom 1
!> \param b atom 2
!> \param c atom 3
!> \param d atom 4
!> \return torsion angle in radians
! **************************************************************************************************
   PURE FUNCTION torsion_val(xyz, a, b, c, d) RESULT(phi)
      REAL(KIND=dp), INTENT(IN)                          :: xyz(:, :)
      INTEGER, INTENT(IN)                                :: a, b, c, d
      REAL(KIND=dp)                                      :: phi

      REAL(KIND=dp)                                      :: c1, c2, cr1(3), cr2(3), n1, n2, n3, &
                                                            v1(3), v2(3), v3(3)

      v1 = xyz(1:3, b) - xyz(1:3, a); v2 = xyz(1:3, c) - xyz(1:3, b); v3 = xyz(1:3, d) - xyz(1:3, c)
      n1 = NORM2(v1); n2 = NORM2(v2); n3 = NORM2(v3)
      IF (n1 < tric_geom_eps .OR. n2 < tric_geom_eps .OR. n3 < tric_geom_eps) THEN
         phi = 0.0_dp; RETURN
      END IF
      cr1 = vector_product(v2, v3); cr2 = vector_product(v1, v2)
      c1 = NORM2(cr1); c2 = NORM2(cr2)
      IF (c1 < tric_geom_eps*n2*n3 .OR. c2 < tric_geom_eps*n1*n2) THEN
         phi = 0.0_dp; RETURN
      END IF
      phi = ATAN2(DOT_PRODUCT(v1, cr1)*n2, DOT_PRODUCT(cr1, cr2))
   END FUNCTION torsion_val

! **************************************************************************************************
!> \brief Analytic gradient of torsion angle m-o-p-n w.r.t. atoms m, o, p, n.
!> \param xyz Cartesian coordinates (3, natoms)
!> \param m atom 1
!> \param o atom 2
!> \param p atom 3
!> \param n atom 4
!> \param dm gradient w.r.t. m
!> \param do_g gradient w.r.t. o
!> \param dp_g gradient w.r.t. p
!> \param dn gradient w.r.t. n
! **************************************************************************************************
   PURE SUBROUTINE torsion_deriv(xyz, m, o, p, n, dm, do_g, dp_g, dn)
      REAL(KIND=dp), INTENT(IN)                          :: xyz(:, :)
      INTEGER, INTENT(IN)                                :: m, o, p, n
      REAL(KIND=dp), INTENT(OUT)                         :: dm(3), do_g(3), dp_g(3), dn(3)

      REAL(KIND=dp)                                      :: cr(3), su2, sv2, t1(3), t2(3), t3(3), &
                                                            t4(3), u(3), un, up(3), uw, v(3), vn, &
                                                            vp(3), vw, w(3), wn, wp(3)

      up = xyz(1:3, m) - xyz(1:3, o); wp = xyz(1:3, p) - xyz(1:3, o); vp = xyz(1:3, n) - xyz(1:3, p)
      un = NORM2(up); wn = NORM2(wp); vn = NORM2(vp)
      IF (un < tric_geom_eps .OR. wn < tric_geom_eps .OR. vn < tric_geom_eps) THEN
         dm = 0.0_dp; do_g = 0.0_dp; dp_g = 0.0_dp; dn = 0.0_dp; RETURN
      END IF
      u = up/un; w = wp/wn; v = vp/vn
      uw = DOT_PRODUCT(u, w); vw = DOT_PRODUCT(v, w)
      su2 = 1.0_dp - uw*uw; sv2 = 1.0_dp - vw*vw
      t1 = 0.0_dp; t2 = 0.0_dp; t3 = 0.0_dp; t4 = 0.0_dp
      IF (su2 >= 1.0E-6_dp) THEN
         cr = vector_product(u, w); t1 = cr/(un*su2); t3 = cr*uw/(wn*su2)
      END IF
      IF (sv2 >= 1.0E-6_dp) THEN
         cr = vector_product(v, w); t2 = cr/(vn*sv2); t4 = cr*vw/(wn*sv2)
      END IF
      dm = t1; dn = -t2; do_g = -t1 + t3 - t4; dp_g = t2 - t3 + t4
   END SUBROUTINE torsion_deriv

! **************************************************************************************************
!> \brief Test whether two primitives represent the same coordinate (symmetry-aware).
!> \param p1 first primitive
!> \param p2 second primitive
!> \return .TRUE. if equivalent
! **************************************************************************************************
   PURE FUNCTION prim_equal(p1, p2) RESULT(eq)
      TYPE(tric_prim_type), INTENT(IN)                   :: p1, p2
      LOGICAL                                            :: eq

      IF (p1%ptype /= p2%ptype) THEN
         eq = .FALSE.; RETURN
      END IF
      SELECT CASE (p1%ptype)
      CASE (tric_prim_distance)
         eq = (p1%a == p2%a .AND. p1%b == p2%b) .OR. (p1%a == p2%b .AND. p1%b == p2%a)
      CASE (tric_prim_angle)
         eq = (p1%b == p2%b) .AND. ((p1%a == p2%a .AND. p1%c == p2%c) .OR. &
                                    (p1%a == p2%c .AND. p1%c == p2%a))
      CASE (tric_prim_linear_angle)
         eq = (p1%axis == p2%axis .AND. p1%b == p2%b) .AND. &
              ((p1%a == p2%a .AND. p1%c == p2%c) .OR. (p1%a == p2%c .AND. p1%c == p2%a))
      CASE (tric_prim_out_of_plane)
         eq = (p1%a == p2%a) .AND. &
              (p1%b == p2%b .OR. p1%b == p2%c .OR. p1%b == p2%d) .AND. &
              (p1%c == p2%b .OR. p1%c == p2%c .OR. p1%c == p2%d) .AND. &
              (p1%d == p2%b .OR. p1%d == p2%c .OR. p1%d == p2%d)
      CASE (tric_prim_dihedral)
         eq = (p1%a == p2%a .AND. p1%b == p2%b .AND. p1%c == p2%c .AND. p1%d == p2%d) .OR. &
              (p1%a == p2%d .AND. p1%b == p2%c .AND. p1%c == p2%b .AND. p1%d == p2%a)
      CASE DEFAULT
         eq = (p1%a == p2%a .AND. p1%axis == p2%axis .AND. p1%rot_idx == p2%rot_idx)
      END SELECT
   END FUNCTION prim_equal

! **************************************************************************************************
!> \brief Append primitive to dynamic array if not already present.
!> \param plist primitive array
!> \param plen current length
!> \param item primitive to add
! **************************************************************************************************
   SUBROUTINE prim_list_add_unique(plist, plen, item)
      TYPE(tric_prim_type), ALLOCATABLE, INTENT(INOUT)   :: plist(:)
      INTEGER, INTENT(INOUT)                             :: plen
      TYPE(tric_prim_type), INTENT(IN)                   :: item

      INTEGER                                            :: i
      TYPE(tric_prim_type), ALLOCATABLE                  :: tmp(:)

      DO i = 1, plen
         IF (prim_equal(plist(i), item)) RETURN
      END DO
      IF (.NOT. ALLOCATED(plist)) THEN
         ALLOCATE (plist(64))
      ELSE IF (plen == SIZE(plist)) THEN
         ALLOCATE (tmp(2*SIZE(plist)))
         tmp(1:plen) = plist(1:plen)
         CALL MOVE_ALLOC(tmp, plist)
      END IF
      plen = plen + 1; plist(plen) = item
   END SUBROUTINE prim_list_add_unique

! **************************************************************************************************
!> \brief Build CSR adjacency arrays from undirected edge list (edge_u, edge_v).
!> \param n number of vertices
!> \param edge_u edge endpoint 1
!> \param edge_v edge endpoint 2
!> \param nedges number of edges
!> \param adj_offset CSR offsets (n + 1)
!> \param adj_list sorted CSR neighbors
! **************************************************************************************************
   SUBROUTINE build_csr_graph(n, edge_u, edge_v, nedges, adj_offset, adj_list)
      INTEGER, INTENT(IN)                                :: n, edge_u(:), edge_v(:), nedges
      INTEGER, ALLOCATABLE, INTENT(OUT)                  :: adj_offset(:), adj_list(:)

      INTEGER                                            :: cnt, e, i, u, v
      INTEGER, ALLOCATABLE                               :: cursor(:), deg(:), sort_wrk(:)

      ALLOCATE (deg(n), adj_offset(n + 1), adj_list(MAX(1, 2*nedges)), cursor(n), sort_wrk(MAX(1, n)))
      deg = 0
      DO e = 1, nedges
         deg(edge_u(e)) = deg(edge_u(e)) + 1; deg(edge_v(e)) = deg(edge_v(e)) + 1
      END DO
      adj_offset(1) = 1
      DO i = 1, n
         cursor(i) = adj_offset(i); adj_offset(i + 1) = adj_offset(i) + deg(i)
      END DO
      DO e = 1, nedges
         u = edge_u(e); v = edge_v(e)
         adj_list(cursor(u)) = v; cursor(u) = cursor(u) + 1
         adj_list(cursor(v)) = u; cursor(v) = cursor(v) + 1
      END DO
      DO i = 1, n
         cnt = adj_offset(i + 1) - adj_offset(i)
         IF (cnt > 1) CALL sort(adj_list(adj_offset(i):adj_offset(i + 1) - 1), cnt, sort_wrk)
      END DO
      DEALLOCATE (deg, cursor, sort_wrk)
   END SUBROUTINE build_csr_graph

! **************************************************************************************************
!> \brief Build covalent graph, unwrap periodic coordinates (with non-winding BFS partitioning for
!>        large connected or winding graphs unless GLOBAL mode), and form TRIC fragments.
!> \param tf transform structure
!> \param xyz initial Cartesian coordinates (3, natoms)
!> \param cluster_ids 0=ungrouped, >0=fragment group ID
!> \param bond_scale covalent radius multiplier
!> \param pair_elements optional (2, npair) atomic numbers for cutoff overrides
!> \param pair_cutoffs optional (npair) cutoff distances in bohr
!> \param edge_u output covalent edge endpoints u < v
!> \param edge_v output covalent edge endpoints v > u
!> \param nedges number of covalent edges
!> \param adj_offset CSR adjacency offsets (natoms + 1)
!> \param adj_list sorted CSR neighbor list
!> \param status tric_ok or tric_err_invalid
! **************************************************************************************************
   SUBROUTINE build_topology_and_graph(tf, xyz, cluster_ids, bond_scale, pair_elements, &
                                       pair_cutoffs, edge_u, edge_v, nedges, adj_offset, &
                                       adj_list, status)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: xyz(:, :)
      INTEGER, INTENT(IN)                                :: cluster_ids(:)
      REAL(KIND=dp), INTENT(IN)                          :: bond_scale
      INTEGER, INTENT(IN), OPTIONAL                      :: pair_elements(:, :)
      REAL(KIND=dp), INTENT(IN), OPTIONAL                :: pair_cutoffs(:)
      INTEGER, ALLOCATABLE, INTENT(OUT)                  :: edge_u(:), edge_v(:)
      INTEGER, INTENT(OUT)                               :: nedges
      INTEGER, ALLOCATABLE, INTENT(OUT)                  :: adj_offset(:), adj_list(:)
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: cap, e, f, fidx, g, gid, head, i, j, k, &
                                                            m, max_comp, n, new_ne, npair, npatch, &
                                                            npos, nunique, p, root, tail, u, v, w, &
                                                            za, zb
      INTEGER, ALLOCATABLE                               :: eff_cids(:), patch_id(:), pos_ids(:), &
                                                            queue(:), sort_wrk(:), tmp_i(:)
      LOGICAL                                            :: need_partition, ok, wound
      LOGICAL, ALLOCATABLE                               :: visited(:)
      REAL(KIND=dp)                                      :: cand_x(3), cutoff, mean(3), mic(3), sum2
      REAL(KIND=dp), ALLOCATABLE                         :: radii(:)

      status = tric_ok; n = tf%natoms
      IF (ANY(cluster_ids < 0)) THEN
         status = tric_err_invalid; RETURN
      END IF
      npair = 0
      IF (PRESENT(pair_cutoffs) .AND. PRESENT(pair_elements)) npair = SIZE(pair_cutoffs)

      ALLOCATE (radii(n), edge_u(MAX(16, 4*n)), edge_v(MAX(16, 4*n)))
      radii = ase_cov_rad_ang(tf%z_num)*bohr
      nedges = 0; cap = SIZE(edge_u)
      DO i = 1, n
         DO j = i + 1, n
            cutoff = bond_scale*(radii(i) + radii(j))
            DO p = 1, npair
               za = pair_elements(1, p); zb = pair_elements(2, p)
               IF ((tf%z_num(i) == za .AND. tf%z_num(j) == zb) .OR. &
                   (tf%z_num(i) == zb .AND. tf%z_num(j) == za)) cutoff = pair_cutoffs(p)
            END DO
            IF (cutoff <= 0.0_dp) CYCLE
            mic = pbc(xyz(1:3, j), xyz(1:3, i), tf%cell)
            IF (DOT_PRODUCT(mic, mic) <= cutoff*cutoff) THEN
               IF (nedges == cap) THEN
                  cap = cap*2
                  ALLOCATE (tmp_i(cap)); tmp_i(1:nedges) = edge_u(1:nedges); CALL MOVE_ALLOC(tmp_i, edge_u)
                  ALLOCATE (tmp_i(cap)); tmp_i(1:nedges) = edge_v(1:nedges); CALL MOVE_ALLOC(tmp_i, edge_v)
               END IF
               nedges = nedges + 1; edge_u(nedges) = i; edge_v(nedges) = j
            END IF
         END DO
      END DO
      DEALLOCATE (radii)
      CALL build_csr_graph(n, edge_u, edge_v, nedges, adj_offset, adj_list)

      ! Attempt standard BFS unwrap across connected components
      ALLOCATE (tf%reference_x(3, n), visited(n), queue(n), eff_cids(n))
      visited = .FALSE.; max_comp = 0; eff_cids = cluster_ids
      tf%reference_x(:, 1) = xyz(:, 1)
      DO root = 1, n
         IF (visited(root)) CYCLE
         visited(root) = .TRUE.
         IF (root /= 1) tf%reference_x(:, root) = tf%reference_x(:, 1) + &
                                                  pbc(xyz(:, 1), xyz(:, root), tf%cell)
         head = 1; tail = 1; queue(1) = root
         DO WHILE (head <= tail)
            u = queue(head); head = head + 1
            DO k = adj_offset(u), adj_offset(u + 1) - 1
               v = adj_list(k)
               IF (visited(v)) CYCLE
               visited(v) = .TRUE.
               tf%reference_x(:, v) = tf%reference_x(:, u) + &
                                      pbc(xyz(:, u), xyz(:, v), tf%cell)
               tail = tail + 1; queue(tail) = v
            END DO
         END DO
         max_comp = MAX(max_comp, tail)
      END DO

      wound = .FALSE.
      DO e = 1, nedges
         u = edge_u(e); v = edge_v(e)
         mic = pbc(xyz(:, u), xyz(:, v), tf%cell)
         IF (ABS(NORM2(tf%reference_x(:, v) - tf%reference_x(:, u)) - NORM2(mic)) > 1.0E-8_dp*bohr) THEN
            wound = .TRUE.; EXIT
         END IF
      END DO

      IF (wound .AND. tf%coord_mode == tric_coord_global) THEN
         DEALLOCATE (visited, queue, eff_cids); status = tric_err_invalid; RETURN
      END IF

      need_partition = (tf%coord_mode /= tric_coord_global) .AND. (wound .OR. max_comp > tric_max_frag_atoms)
      IF (.NOT. need_partition .AND. tf%coord_mode /= tric_coord_global .AND. ANY(cluster_ids > 0)) THEN
         DO i = 1, n
            IF (cluster_ids(i) > 0) THEN
               IF (COUNT(cluster_ids == cluster_ids(i)) > tric_max_frag_atoms) THEN
                  need_partition = .TRUE.; EXIT
               END IF
            END IF
         END DO
      END IF

      IF (need_partition) THEN
         ! Partition giant or winding covalent graphs into non-winding patches (<= tric_max_frag_atoms)
         ALLOCATE (patch_id(n)); patch_id = 0; npatch = 0
         DO root = 1, n
            IF (patch_id(root) /= 0) CYCLE
            npatch = npatch + 1; patch_id(root) = npatch
            IF (root == 1) THEN
               tf%reference_x(:, 1) = xyz(:, 1)
            ELSE
               tf%reference_x(:, root) = tf%reference_x(:, 1) + &
                                         pbc(xyz(:, 1), xyz(:, root), tf%cell)
            END IF
            head = 1; tail = 1; queue(1) = root
            DO WHILE (head <= tail .AND. tail < tric_max_frag_atoms)
               u = queue(head); head = head + 1
               DO k = adj_offset(u), adj_offset(u + 1) - 1
                  v = adj_list(k)
                  IF (patch_id(v) /= 0 .OR. cluster_ids(v) /= cluster_ids(root)) CYCLE
                  cand_x = tf%reference_x(:, u) + pbc(xyz(:, u), xyz(:, v), tf%cell)
                  ok = .TRUE.
                  DO m = adj_offset(v), adj_offset(v + 1) - 1
                     w = adj_list(m)
                     IF (patch_id(w) == npatch) THEN
                        mic = pbc(xyz(:, w), xyz(:, v), tf%cell)
                        IF (ABS(NORM2(cand_x - tf%reference_x(:, w)) - NORM2(mic)) > 1.0E-8_dp*bohr) THEN
                           ok = .FALSE.; EXIT
                        END IF
                     END IF
                  END DO
                  IF (.NOT. ok) CYCLE
                  patch_id(v) = npatch; tf%reference_x(:, v) = cand_x
                  tail = tail + 1; queue(tail) = v
                  IF (tail >= tric_max_frag_atoms) EXIT
               END DO
            END DO
         END DO

         new_ne = 0
         DO e = 1, nedges
            u = edge_u(e); v = edge_v(e)
            IF (patch_id(u) /= patch_id(v)) CYCLE
            mic = pbc(xyz(:, u), xyz(:, v), tf%cell)
            IF (ABS(NORM2(tf%reference_x(:, v) - tf%reference_x(:, u)) - NORM2(mic)) > 1.0E-8_dp*bohr) CYCLE
            new_ne = new_ne + 1; edge_u(new_ne) = u; edge_v(new_ne) = v
         END DO
         nedges = new_ne
         DEALLOCATE (adj_offset, adj_list)
         CALL build_csr_graph(n, edge_u, edge_v, nedges, adj_offset, adj_list)
         eff_cids = MERGE(patch_id, 0, cluster_ids > 0)
         DEALLOCATE (patch_id)
      END IF
      DEALLOCATE (visited, queue)

      ! Build fragment list from effective cluster IDs
      pos_ids = PACK(eff_cids, eff_cids > 0); npos = SIZE(pos_ids)
      IF (npos > 1) THEN
         ALLOCATE (sort_wrk(npos)); CALL sort(pos_ids, npos, sort_wrk); DEALLOCATE (sort_wrk)
      END IF
      nunique = 0
      DO i = 1, npos
         IF (i == 1 .OR. pos_ids(i) /= pos_ids(MAX(1, i - 1))) THEN
            nunique = nunique + 1; pos_ids(nunique) = pos_ids(i)
         END IF
      END DO

      tf%nfrags = nunique + COUNT(eff_cids == 0)
      ALLOCATE (tf%frags(tf%nfrags))
      fidx = 0
      DO g = 1, nunique
         gid = pos_ids(g); fidx = fidx + 1
         tf%frags(fidx)%atoms = PACK([(i, i=1, n)], eff_cids == gid)
         tf%frags(fidx)%natoms = SIZE(tf%frags(fidx)%atoms)
      END DO
      DEALLOCATE (pos_ids)
      DO i = 1, n
         IF (eff_cids(i) == 0) THEN
            fidx = fidx + 1; tf%frags(fidx)%natoms = 1
            ALLOCATE (tf%frags(fidx)%atoms(1)); tf%frags(fidx)%atoms(1) = i
         END IF
      END DO
      DEALLOCATE (eff_cids)

      DO f = 1, tf%nfrags
         IF (tf%frags(f)%natoms >= 2) THEN
            mean = SUM(tf%reference_x(:, tf%frags(f)%atoms), DIM=2)/REAL(tf%frags(f)%natoms, dp)
            sum2 = SUM((tf%reference_x(:, tf%frags(f)%atoms) - SPREAD(mean, 2, tf%frags(f)%natoms))**2)
            IF (sum2 <= 0.0_dp) THEN
               status = tric_err_invalid; RETURN
            END IF
         END IF
      END DO
   END SUBROUTINE build_topology_and_graph

! **************************************************************************************************
!> \brief Build the 14-type primitive internal coordinate list and fragment rotators.
!> \param tf transform structure
!> \param edge_u bond endpoints 1
!> \param edge_v bond endpoints 2
!> \param nedges number of covalent edges
!> \param adj_offset CSR adjacency offsets
!> \param adj_list sorted CSR neighbors
!> \param status tric_ok or tric_err_invalid
! **************************************************************************************************
   SUBROUTINE build_primitives(tf, edge_u, edge_v, nedges, adj_offset, adj_list, status)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      INTEGER, INTENT(IN)                                :: edge_u(:), edge_v(:), nedges, &
                                                            adj_offset(:), adj_list(:)
      INTEGER, INTENT(OUT)                               :: status

      INTEGER, PARAMETER :: &
         perms(3, 6) = RESHAPE([1, 2, 3, 1, 3, 2, 2, 1, 3, 2, 3, 1, 3, 1, 2, 3, 2, 1], [3, 6])

      INTEGER                                            :: a, ad, ax, b, c, dir, e, end_at, f, i, &
                                                            ia, ic, id, j, k, li, nbr, ni, nrot, &
                                                            out_idx, p, pi_idx, pj, plen, q, ridx, &
                                                            s_idx, t_type, tri(3)
      INTEGER, ALLOCATABLE                               :: tmp_ln(:)
      LOGICAL                                            :: all_lin, changed, dup
      REAL(KIND=dp)                                      :: a1, a2, ang, ev(3), mean(3), n1(3), &
                                                            n2(3), nn1, nn2, nv, rg, v(3)
      TYPE(int_line_type), ALLOCATABLE                   :: lines(:)
      TYPE(tric_prim_type)                               :: del_ang, prim
      TYPE(tric_prim_type), ALLOCATABLE                  :: plist(:)

      status = tric_ok; plen = 0

      DO e = 1, nedges
         CALL prim_list_add_unique(plist, plen, &
                                   tric_prim_type(ptype=tric_prim_distance, a=edge_u(e), b=edge_v(e), w=1.0_dp))
      END DO

      DO b = 1, tf%natoms
         s_idx = adj_offset(b); e = adj_offset(b + 1) - 1
         DO ia = s_idx, e
            a = adj_list(ia)
            DO ic = ia + 1, e
               c = adj_list(ic)
               ang = angle_val(tf%reference_x, a, b, c)
               IF (ABS(COS(ang)) < tric_lin_thre) THEN
                  CALL prim_list_add_unique(plist, plen, &
                                            tric_prim_type(ptype=tric_prim_angle, a=a, b=b, c=c, w=1.0_dp))
               ELSE
                  v = tf%reference_x(:, c) - tf%reference_x(:, a); nv = NORM2(v)
                  IF (nv < tric_geom_eps) THEN
                     status = tric_err_invalid; RETURN
                  END IF
                  ev = v/nv
                  DO ax = 1, 2
                     prim = tric_prim_type(ptype=tric_prim_linear_angle, a=a, b=b, c=c, axis=ax, w=1.0_dp)
                     prim%e0(MINLOC(ev*ev, 1)) = 1.0_dp
                     CALL prim_list_add_unique(plist, plen, prim)
                  END DO
               END IF
            END DO
         END DO
      END DO

      DO b = 1, tf%natoms
         s_idx = adj_offset(b); e = adj_offset(b + 1) - 1
         DO ia = s_idx, e
            DO ic = ia + 1, e
               DO id = ic + 1, e
                  tri = [adj_list(ia), adj_list(ic), adj_list(id)]
                  DO pi_idx = 1, 6
                     i = tri(perms(1, pi_idx)); j = tri(perms(2, pi_idx)); k = tri(perms(3, pi_idx))
                     a1 = angle_val(tf%reference_x, b, i, j); a2 = angle_val(tf%reference_x, i, j, k)
                     IF (ABS(COS(a1)) > tric_lin_thre .OR. ABS(COS(a2)) > tric_lin_thre) CYCLE
                     n1 = vector_product(tf%reference_x(:, b) - tf%reference_x(:, i), &
                                         tf%reference_x(:, j) - tf%reference_x(:, i))
                     n2 = vector_product(tf%reference_x(:, i) - tf%reference_x(:, j), &
                                         tf%reference_x(:, k) - tf%reference_x(:, j))
                     nn1 = NORM2(n1); nn2 = NORM2(n2)
                     IF (nn1 < tric_geom_eps .OR. nn2 < tric_geom_eps) CYCLE
                     IF (ABS(DOT_PRODUCT(n1/nn1, n2/nn2)) > tric_lin_thre) THEN
                        del_ang = tric_prim_type(ptype=tric_prim_angle, a=i, b=b, c=j)
                        DO p = plen, 1, -1
                           IF (prim_equal(plist(p), del_ang)) THEN
                              IF (p < plen) plist(p:plen - 1) = plist(p + 1:plen)
                              plen = plen - 1
                           END IF
                        END DO
                        CALL prim_list_add_unique(plist, plen, &
                                                  tric_prim_type(ptype=tric_prim_out_of_plane, &
                                                                 a=b, b=i, c=j, d=k, w=1.0_dp))
                        EXIT
                     END IF
                  END DO
               END DO
            END DO
         END DO
      END DO

      IF (nedges > 0) THEN
         ALLOCATE (lines(nedges))
         DO e = 1, nedges
            lines(e)%n_len = 2; ALLOCATE (lines(e)%atoms(8)); lines(e)%atoms(1:2) = [edge_u(e), edge_v(e)]
         END DO
         changed = .TRUE.
         DO WHILE (changed)
            changed = .FALSE.
            DO li = 1, nedges
               DO dir = 1, 2
                  end_at = MERGE(lines(li)%atoms(1), lines(li)%atoms(lines(li)%n_len), dir == 1)
                  DO ni = adj_offset(end_at), adj_offset(end_at + 1) - 1
                     nbr = adj_list(ni)
                     IF (ANY(lines(li)%atoms(1:lines(li)%n_len) == nbr)) CYCLE
                     all_lin = .TRUE.
                     DO k = 1, lines(li)%n_len
                        IF (lines(li)%atoms(k) == end_at) CYCLE
                        IF (ABS(COS(angle_val(tf%reference_x, nbr, end_at, lines(li)%atoms(k)))) &
                            <= tric_lin_thre) THEN
                           all_lin = .FALSE.; EXIT
                        END IF
                     END DO
                     IF (all_lin) THEN
                        IF (lines(li)%n_len == SIZE(lines(li)%atoms)) THEN
                           ALLOCATE (tmp_ln(2*SIZE(lines(li)%atoms)))
                           tmp_ln(1:lines(li)%n_len) = lines(li)%atoms(1:lines(li)%n_len)
                           CALL MOVE_ALLOC(tmp_ln, lines(li)%atoms)
                        END IF
                        IF (dir == 1) THEN
                           lines(li)%atoms(2:lines(li)%n_len + 1) = lines(li)%atoms(1:lines(li)%n_len)
                           lines(li)%atoms(1) = nbr
                        ELSE
                           lines(li)%atoms(lines(li)%n_len + 1) = nbr
                        END IF
                        lines(li)%n_len = lines(li)%n_len + 1; changed = .TRUE.; end_at = nbr
                     END IF
                  END DO
               END DO
            END DO
         END DO

         DO li = 1, nedges
            dup = .FALSE.
            DO pj = 1, li - 1
               IF (lines(li)%n_len == lines(pj)%n_len) THEN
                  IF (ALL(lines(li)%atoms(1:lines(li)%n_len) == lines(pj)%atoms(1:lines(pj)%n_len))) THEN
                     dup = .TRUE.; EXIT
                  END IF
               END IF
            END DO
            IF (dup) CYCLE
            DO p = 1, lines(li)%n_len
               DO q = p + 1, lines(li)%n_len
                  b = MIN(lines(li)%atoms(p), lines(li)%atoms(q))
                  c = MAX(lines(li)%atoms(p), lines(li)%atoms(q))
                  DO ia = adj_offset(b), adj_offset(b + 1) - 1
                     a = adj_list(ia)
                     IF (ANY(lines(li)%atoms(1:lines(li)%n_len) == a)) CYCLE
                     DO id = adj_offset(c), adj_offset(c + 1) - 1
                        ad = adj_list(id)
                        IF (ANY(lines(li)%atoms(1:lines(li)%n_len) == ad) .OR. a == ad) CYCLE
                        IF (ABS(COS(angle_val(tf%reference_x, a, b, c))) > tric_lin_thre .OR. &
                            ABS(COS(angle_val(tf%reference_x, b, c, ad))) > tric_lin_thre) CYCLE
                        CALL prim_list_add_unique(plist, plen, &
                                                  tric_prim_type(ptype=tric_prim_dihedral, &
                                                                 a=a, b=b, c=c, d=ad, w=1.0_dp))
                     END DO
                  END DO
               END DO
            END DO
         END DO
         DEALLOCATE (lines)
      END IF

      nrot = COUNT([(tf%frags(f)%natoms >= 2, f=1, tf%nfrags)])
      tf%nrotators = nrot; ALLOCATE (tf%rotators(nrot)); ridx = 0
      DO f = 1, tf%nfrags
         IF (tf%frags(f)%natoms == 1) THEN
            DO ax = 1, 3
               CALL prim_list_add_unique(plist, plen, &
                                         tric_prim_type(ptype=tric_prim_cart_x + ax - 1, &
                                                        a=tf%frags(f)%atoms(1), axis=ax, w=1.0_dp))
            END DO
         ELSE
            DO ax = 1, 3
               CALL prim_list_add_unique(plist, plen, &
                                         tric_prim_type(ptype=tric_prim_trans_x + ax - 1, a=f, &
                                                        axis=ax, w=1.0_dp/REAL(tf%frags(f)%natoms, dp)))
            END DO
            mean = SUM(tf%reference_x(:, tf%frags(f)%atoms), DIM=2)/REAL(tf%frags(f)%natoms, dp)
            rg = SQRT(SUM((tf%reference_x(:, tf%frags(f)%atoms) - &
                           SPREAD(mean, 2, tf%frags(f)%natoms))**2)/REAL(tf%frags(f)%natoms, dp))
            IF (rg <= 0.0_dp) THEN
               status = tric_err_invalid; RETURN
            END IF
            ridx = ridx + 1; tf%rotators(ridx)%natoms = tf%frags(f)%natoms
            ALLOCATE (tf%rotators(ridx)%atoms(tf%frags(f)%natoms), &
                      tf%rotators(ridx)%y_centered(3, tf%frags(f)%natoms))
            tf%rotators(ridx)%atoms = tf%frags(f)%atoms
            CALL rotator_reset(tf%rotators(ridx), tf%reference_x)
            DO ax = 1, 3
               CALL prim_list_add_unique(plist, plen, &
                                         tric_prim_type(ptype=tric_prim_rot_a + ax - 1, a=f, &
                                                        axis=ax, rot_idx=ridx, w=rg))
            END DO
         END IF
      END DO

      tf%nprims = plen; ALLOCATE (tf%prims(plen)); out_idx = 0
      DO t_type = tric_prim_distance, tric_prim_rot_c
         DO i = 1, plen
            IF (plist(i)%ptype == t_type) THEN
               out_idx = out_idx + 1; tf%prims(out_idx) = plist(i)
            END IF
         END DO
      END DO
      IF (ALLOCATED(plist)) DEALLOCATE (plist)
   END SUBROUTINE build_primitives

! **************************************************************************************************
!> \brief Assemble a single block's sparse Wilson B action: build B_prim (np x nc) for this block.
!> \param tf transform structure
!> \param blk DLC block (n_atoms <= tric_max_frag_atoms in partitioned mode)
!> \param x_frame unwrapped Cartesian coordinates (3, natoms)
!> \param b_prim output dense block primitive Wilson B-matrix (blk%n_prims, 3*blk%n_atoms)
! **************************************************************************************************
   SUBROUTINE build_block_bprim(tf, blk, x_frame, b_prim)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      TYPE(tric_dlc_block_type), INTENT(IN)              :: blk
      REAL(KIND=dp), INTENT(IN)                          :: x_frame(:, :)
      REAL(KIND=dp), INTENT(OUT) :: b_prim(blk%n_prims, 3*blk%n_atoms)

      INTEGER                                            :: a, ax, f, k, la, last_rot, p_idx, r, &
                                                            r_idx
      REAL(KIND=dp)                                      :: d1(3), d2(3), d3(3), d4(3), dist, u(3), w
      REAL(KIND=dp), ALLOCATABLE                         :: rderiv(:, :, :)

      DO k = 1, blk%n_atoms
         tf%atom_to_local(blk%atom_indices(k)) = k
      END DO
      b_prim = 0.0_dp; last_rot = 0

      DO r = 1, blk%n_prims
         p_idx = blk%prim_indices(r)
         SELECT CASE (tf%prims(p_idx)%ptype)
         CASE (tric_prim_distance)
            u = x_frame(:, tf%prims(p_idx)%a) - x_frame(:, tf%prims(p_idx)%b); dist = NORM2(u)
            IF (dist > tric_geom_eps) THEN
               u = u/dist
               la = 3*(tf%atom_to_local(tf%prims(p_idx)%a) - 1); b_prim(r, la + 1:la + 3) = u
               la = 3*(tf%atom_to_local(tf%prims(p_idx)%b) - 1); b_prim(r, la + 1:la + 3) = -u
            END IF
         CASE (tric_prim_angle)
            CALL angle_deriv(x_frame, tf%prims(p_idx)%a, tf%prims(p_idx)%b, tf%prims(p_idx)%c, &
                             d1, d2, d3)
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%a) - 1); b_prim(r, la + 1:la + 3) = d1
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%b) - 1); b_prim(r, la + 1:la + 3) = d2
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%c) - 1); b_prim(r, la + 1:la + 3) = d3
         CASE (tric_prim_linear_angle)
            CALL linear_angle_eval(tf%prims(p_idx), x_frame, da=d1, db=d2, dc=d3)
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%a) - 1); b_prim(r, la + 1:la + 3) = d1
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%b) - 1); b_prim(r, la + 1:la + 3) = d2
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%c) - 1); b_prim(r, la + 1:la + 3) = d3
         CASE (tric_prim_out_of_plane, tric_prim_dihedral)
            CALL torsion_deriv(x_frame, tf%prims(p_idx)%a, tf%prims(p_idx)%b, tf%prims(p_idx)%c, &
                               tf%prims(p_idx)%d, d1, d2, d3, d4)
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%a) - 1); b_prim(r, la + 1:la + 3) = d1
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%b) - 1); b_prim(r, la + 1:la + 3) = d2
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%c) - 1); b_prim(r, la + 1:la + 3) = d3
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%d) - 1); b_prim(r, la + 1:la + 3) = d4
         CASE (tric_prim_cart_x, tric_prim_cart_y, tric_prim_cart_z)
            la = 3*(tf%atom_to_local(tf%prims(p_idx)%a) - 1) + tf%prims(p_idx)%axis
            b_prim(r, la) = tf%prims(p_idx)%w
         CASE (tric_prim_trans_x, tric_prim_trans_y, tric_prim_trans_z)
            f = tf%prims(p_idx)%a; ax = tf%prims(p_idx)%axis; w = tf%prims(p_idx)%w
            DO k = 1, tf%frags(f)%natoms
               la = 3*(tf%atom_to_local(tf%frags(f)%atoms(k)) - 1) + ax
               b_prim(r, la) = w
            END DO
         CASE (tric_prim_rot_a, tric_prim_rot_b, tric_prim_rot_c)
            r_idx = tf%prims(p_idx)%rot_idx
            IF (r_idx /= last_rot) THEN
               IF (ALLOCATED(rderiv)) DEALLOCATE (rderiv)
               ALLOCATE (rderiv(3, 3, tf%rotators(r_idx)%natoms))
               CALL rotator_eval(tf%rotators(r_idx), x_frame, deriv_out=rderiv)
               last_rot = r_idx
            END IF
            ax = tf%prims(p_idx)%axis; w = tf%prims(p_idx)%w
            DO k = 1, tf%rotators(r_idx)%natoms
               a = tf%rotators(r_idx)%atoms(k)
               la = 3*(tf%atom_to_local(a) - 1)
               b_prim(r, la + 1:la + 3) = w*rderiv(ax, 1:3, k)
            END DO
         END SELECT
      END DO
      IF (ALLOCATED(rderiv)) DEALLOCATE (rderiv)

      ! Without the columns of the fixed Cartesian components, the DLCs span the free components only:
      ! steps, gradients, and the model Hessian all refer to the constrained space.
      DO k = 1, blk%n_atoms
         DO ax = 1, 3
            IF (.NOT. tf%is_free(ax, blk%atom_indices(k))) b_prim(:, 3*(k - 1) + ax) = 0.0_dp
         END DO
      END DO
   END SUBROUTINE build_block_bprim

! **************************************************************************************************
!> \brief Build unified DLC blocks distributed round-robin across MPI ranks via M = B0^T B0.
!> \param tf transform structure
!> \param x_frame unwrapped Cartesian coordinates (3, natoms)
!> \param status tric_ok or tric_err_numerical
! **************************************************************************************************
   SUBROUTINE build_dlc_blocks(tf, x_frame, status)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: x_frame(:, :)
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: a, b, col, f, i, k, mepos, na, nb, nc, &
                                                            np, num_pe, q_cursor, qb, ra, rb, rr
      INTEGER, ALLOCATABLE                               :: first_owner(:), parent(:), q_sizes(:), &
                                                            root_to_block(:), sort_wrk(:)
      LOGICAL                                            :: collapse_to_global
      REAL(KIND=dp), ALLOCATABLE                         :: b_prim(:, :), evals(:), m_loc(:, :), &
                                                            u_col(:)

      status = tric_ok
      IF (ALLOCATED(tf%blocks)) THEN
         DO b = 1, SIZE(tf%blocks)
            IF (ALLOCATED(tf%blocks(b)%prim_indices)) DEALLOCATE (tf%blocks(b)%prim_indices)
            IF (ALLOCATED(tf%blocks(b)%atom_indices)) DEALLOCATE (tf%blocks(b)%atom_indices)
            IF (ALLOCATED(tf%blocks(b)%vectors_t)) DEALLOCATE (tf%blocks(b)%vectors_t)
         END DO
         DEALLOCATE (tf%blocks)
      END IF
      tf%nblocks = 0; tf%q_size = 0

      na = tf%natoms; np = tf%nprims
      mepos = tf%para_env%mepos; num_pe = tf%para_env%num_pe
      IF (np <= 0) THEN
         status = tric_err_numerical; RETURN
      END IF

      ! Union-find over primitives sharing atoms
      ALLOCATE (parent(np), first_owner(na), root_to_block(np))
      parent = [(i, i=1, np)]; first_owner = 0; root_to_block = 0
      DO i = 1, np
         SELECT CASE (tf%prims(i)%ptype)
         CASE (tric_prim_distance)
            CALL touch_atom(tf%prims(i)%a, i); CALL touch_atom(tf%prims(i)%b, i)
         CASE (tric_prim_angle, tric_prim_linear_angle)
            CALL touch_atom(tf%prims(i)%a, i); CALL touch_atom(tf%prims(i)%b, i)
            CALL touch_atom(tf%prims(i)%c, i)
         CASE (tric_prim_out_of_plane, tric_prim_dihedral)
            CALL touch_atom(tf%prims(i)%a, i); CALL touch_atom(tf%prims(i)%b, i)
            CALL touch_atom(tf%prims(i)%c, i); CALL touch_atom(tf%prims(i)%d, i)
         CASE (tric_prim_cart_x, tric_prim_cart_y, tric_prim_cart_z)
            CALL touch_atom(tf%prims(i)%a, i)
         CASE (tric_prim_trans_x, tric_prim_trans_y, tric_prim_trans_z, &
               tric_prim_rot_a, tric_prim_rot_b, tric_prim_rot_c)
            f = tf%prims(i)%a
            DO k = 1, tf%frags(f)%natoms
               CALL touch_atom(tf%frags(f)%atoms(k), i)
            END DO
         END SELECT
      END DO

      nb = 0
      DO i = 1, np
         ra = uf_root(i)
         IF (root_to_block(ra) == 0) THEN
            nb = nb + 1; root_to_block(ra) = nb
         END IF
      END DO

      collapse_to_global = (tf%coord_mode == tric_coord_global) .OR. (nb < 2) .OR. &
                           (tf%coord_mode == tric_coord_auto .AND. na <= tric_max_frag_atoms)
      IF (collapse_to_global) THEN
         tf%nblocks = 1; ALLOCATE (tf%blocks(1))
         tf%blocks(1)%n_prims = np; tf%blocks(1)%n_atoms = na
         tf%blocks(1)%prim_indices = [(i, i=1, np)]
         tf%blocks(1)%atom_indices = [(a, a=1, na)]
      ELSE
         tf%nblocks = nb; ALLOCATE (tf%blocks(nb))
         DO i = 1, np
            b = root_to_block(uf_root(i))
            tf%blocks(b)%n_prims = tf%blocks(b)%n_prims + 1
         END DO
         DO a = 1, na
            IF (first_owner(a) > 0) THEN
               b = root_to_block(uf_root(first_owner(a)))
               tf%blocks(b)%n_atoms = tf%blocks(b)%n_atoms + 1
            END IF
         END DO
         DO b = 1, nb
            ALLOCATE (tf%blocks(b)%prim_indices(tf%blocks(b)%n_prims), &
                      tf%blocks(b)%atom_indices(tf%blocks(b)%n_atoms))
            tf%blocks(b)%n_prims = 0; tf%blocks(b)%n_atoms = 0
         END DO
         DO i = 1, np
            b = root_to_block(uf_root(i))
            tf%blocks(b)%n_prims = tf%blocks(b)%n_prims + 1
            tf%blocks(b)%prim_indices(tf%blocks(b)%n_prims) = i
         END DO
         DO a = 1, na
            IF (first_owner(a) > 0) THEN
               b = root_to_block(uf_root(first_owner(a)))
               tf%blocks(b)%n_atoms = tf%blocks(b)%n_atoms + 1
               tf%blocks(b)%atom_indices(tf%blocks(b)%n_atoms) = a
            END IF
         END DO
         ALLOCATE (sort_wrk(na))
         DO b = 1, nb
            IF (tf%blocks(b)%n_atoms > 1) CALL sort(tf%blocks(b)%atom_indices, tf%blocks(b)%n_atoms, sort_wrk)
         END DO
         DEALLOCATE (sort_wrk)
      END IF
      DEALLOCATE (parent, first_owner, root_to_block)

      ! Build dimension-reduced DLC basis U_b^T = Sigma^{-1} V_b^T B0^T on each block's owner_rank
      ALLOCATE (q_sizes(tf%nblocks)); q_sizes = 0
      DO b = 1, tf%nblocks
         tf%blocks(b)%owner_rank = MOD(b - 1, num_pe)
         IF (mepos /= tf%blocks(b)%owner_rank .OR. status /= tric_ok) CYCLE
         nc = 3*tf%blocks(b)%n_atoms; np = tf%blocks(b)%n_prims
         IF (.NOT. sym_eigh_workspace_ok(nc)) THEN
            status = tric_err_invalid; CYCLE
         END IF
         ALLOCATE (b_prim(np, nc), m_loc(nc, nc), evals(nc))
         CALL build_block_bprim(tf, tf%blocks(b), x_frame, b_prim)
         CALL dgemm('T', 'N', nc, nc, np, 1.0_dp, b_prim, np, b_prim, np, 0.0_dp, m_loc, nc)
         CALL sym_eigh_asc(nc, m_loc, evals, status)
         IF (status == tric_ok) THEN
            qb = COUNT(evals > tric_dlc_eig_tol)
            IF (qb > 0) THEN
               ALLOCATE (tf%blocks(b)%vectors_t(qb, np), u_col(np))
               col = 0
               DO i = 1, nc
                  IF (evals(i) > tric_dlc_eig_tol) THEN
                     col = col + 1
                     CALL dgemv('N', np, nc, 1.0_dp/SQRT(evals(i)), b_prim, np, &
                                m_loc(:, i), 1, 0.0_dp, u_col, 1)
                     tf%blocks(b)%vectors_t(col, :) = u_col
                  END IF
               END DO
               DEALLOCATE (u_col)
               q_sizes(b) = qb
            END IF
         END IF
         DEALLOCATE (b_prim, m_loc, evals)
      END DO

      CALL tf%para_env%max(status)
      IF (status /= tric_ok) THEN
         DEALLOCATE (q_sizes); RETURN
      END IF
      CALL tf%para_env%sum(q_sizes)
      q_cursor = 0
      DO b = 1, tf%nblocks
         tf%blocks(b)%q_size = q_sizes(b); tf%blocks(b)%q_offset = q_cursor
         q_cursor = q_cursor + q_sizes(b)
         IF (q_sizes(b) == 0) tf%blocks(b)%owner_rank = -1
      END DO
      tf%q_size = q_cursor
      DEALLOCATE (q_sizes)
   CONTAINS
! **************************************************************************************************
!> \brief Union-find root with path compression.
!> \param x node index
!> \return root index
! **************************************************************************************************
      FUNCTION uf_root(x) RESULT(r_out)
         INTEGER, INTENT(IN)                                :: x
         INTEGER                                            :: r_out

         INTEGER                                            :: cur, nxt

         r_out = x
         DO WHILE (parent(r_out) /= r_out)
            r_out = parent(r_out)
         END DO
         cur = x
         DO WHILE (parent(cur) /= r_out)
            nxt = parent(cur); parent(cur) = r_out; cur = nxt
         END DO
      END FUNCTION uf_root

! **************************************************************************************************
!> \brief Associate atom a with primitive p_i in union-find.
!> \param at atom index
!> \param p_i primitive index
! **************************************************************************************************
      SUBROUTINE touch_atom(at, p_i)
         INTEGER, INTENT(IN)                                :: at, p_i

         IF (first_owner(at) == 0) THEN
            first_owner(at) = p_i
         ELSE
            ra = uf_root(first_owner(at)); rb = uf_root(p_i)
            IF (ra /= rb) THEN
               rr = MIN(ra, rb); parent(MAX(ra, rb)) = rr
            END IF
         END IF
      END SUBROUTINE touch_atom
   END SUBROUTINE build_dlc_blocks

! **************************************************************************************************
!> \brief Solve (B_dlc B_dlc^T)^+ rhs via local symmetric eigendecomposition.
!> \param qb number of DLC rows
!> \param nc number of Cartesian columns
!> \param b_dlc block DLC Wilson B-matrix (qb, nc)
!> \param rhs right-hand side (qb)
!> \param sol solution (qb)
!> \param status tric_ok or tric_err_numerical
! **************************************************************************************************
   SUBROUTINE solve_metric_eigh(qb, nc, b_dlc, rhs, sol, status)
      INTEGER, INTENT(IN)                                :: qb, nc
      REAL(KIND=dp), INTENT(IN)                          :: b_dlc(qb, nc), rhs(qb)
      REAL(KIND=dp), INTENT(OUT)                         :: sol(qb)
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: k
      REAL(KIND=dp), ALLOCATABLE                         :: evals(:), gmat(:, :), tmp(:)

      status = tric_ok; sol = 0.0_dp
      IF (qb <= 0) RETURN
      IF (.NOT. (ALL(ieee_is_finite(b_dlc)) .AND. ALL(ieee_is_finite(rhs)))) THEN
         status = tric_err_numerical; RETURN
      END IF
      ALLOCATE (gmat(qb, qb), evals(qb), tmp(qb))
      CALL dgemm('N', 'T', qb, qb, nc, 1.0_dp, b_dlc, qb, b_dlc, qb, 0.0_dp, gmat, qb)
      CALL sym_eigh_asc(qb, gmat, evals, status)
      IF (status /= tric_ok) THEN
         DEALLOCATE (gmat, evals, tmp); RETURN
      END IF
      IF (.NOT. ALL(ieee_is_finite(evals)) .OR. ANY(evals <= tric_dlc_eig_tol)) THEN
         status = tric_err_numerical
         DEALLOCATE (gmat, evals, tmp); RETURN
      END IF
      DO k = 1, qb
         tmp(k) = DOT_PRODUCT(gmat(:, k), rhs)/evals(k)
      END DO
      CALL dgemv('N', qb, qb, 1.0_dp, gmat, qb, tmp, 1, 0.0_dp, sol, 1)
      IF (.NOT. ALL(ieee_is_finite(sol))) THEN
         sol = 0.0_dp; status = tric_err_numerical
      END IF
      DEALLOCATE (gmat, evals, tmp)
   END SUBROUTINE solve_metric_eigh

! **************************************************************************************************
!> \brief Initialize a TRIC coordinate transform (topology, primitives, and MPI-distributed DLCs).
!> \param tf transform structure to initialize
!> \param natoms number of atoms
!> \param z_num atomic numbers (natoms)
!> \param xyz initial Cartesian coordinates (3, natoms) in bohr
!> \param cell CP2K simulation cell
!> \param cluster_ids 0=ungrouped, >0=cluster group ID
!> \param bond_scale covalent bond length multiplier
!> \param coord_mode tric_coord_auto, tric_coord_block, or tric_coord_global
!> \param para_env MPI environment
!> \param status tric_ok on success
!> \param pair_elements optional (2, npair) atomic numbers for custom cutoffs
!> \param pair_cutoffs optional (npair) custom cutoffs in bohr
!> \param is_free optional .FALSE. for Cartesian components held by a constraint (3, natoms)
! **************************************************************************************************
   SUBROUTINE tric_transform_init(tf, natoms, z_num, xyz, cell, cluster_ids, bond_scale, &
                                  coord_mode, para_env, status, pair_elements, pair_cutoffs, is_free)
      TYPE(tric_transform_type), INTENT(OUT)             :: tf
      INTEGER, INTENT(IN)                                :: natoms, z_num(natoms)
      REAL(KIND=dp), INTENT(IN)                          :: xyz(3, natoms)
      TYPE(cell_type), POINTER                           :: cell
      INTEGER, INTENT(IN)                                :: cluster_ids(natoms)
      REAL(KIND=dp), INTENT(IN)                          :: bond_scale
      INTEGER, INTENT(IN)                                :: coord_mode
      TYPE(mp_para_env_type), POINTER                    :: para_env
      INTEGER, INTENT(OUT)                               :: status
      INTEGER, INTENT(IN), OPTIONAL                      :: pair_elements(:, :)
      REAL(KIND=dp), INTENT(IN), OPTIONAL                :: pair_cutoffs(:)
      LOGICAL, INTENT(IN), OPTIONAL                      :: is_free(3, natoms)

      INTEGER                                            :: nedges
      INTEGER, ALLOCATABLE                               :: adj_list(:), adj_offset(:), edge_u(:), &
                                                            edge_v(:)

      status = tric_ok
      IF (natoms <= 0 .OR. bond_scale <= 0.0_dp .OR. .NOT. ALL(ieee_is_finite(xyz)) .OR. &
          ANY(z_num <= 0) .OR. ANY(z_num > 118)) THEN
         status = tric_err_invalid; RETURN
      END IF

      tf%natoms = natoms; tf%coord_mode = coord_mode; tf%para_env => para_env
      CALL cell_create(tf%cell)
      CALL cell_copy(cell, tf%cell, tag="TRIC_CELL")
      ALLOCATE (tf%z_num(natoms), tf%atom_to_local(natoms), tf%is_free(3, natoms))
      tf%z_num = z_num; tf%atom_to_local = 0; tf%is_free = .TRUE.
      IF (PRESENT(is_free)) tf%is_free = is_free

      CALL build_topology_and_graph(tf, xyz, cluster_ids, bond_scale, pair_elements, &
                                    pair_cutoffs, edge_u, edge_v, nedges, adj_offset, adj_list, status)
      IF (status == tric_ok) CALL build_primitives(tf, edge_u, edge_v, nedges, adj_offset, adj_list, status)
      IF (ALLOCATED(edge_u)) DEALLOCATE (edge_u, edge_v, adj_offset, adj_list)
      IF (status == tric_ok) CALL build_dlc_blocks(tf, tf%reference_x, status)
      IF (status /= tric_ok) CALL tric_transform_release(tf)
   END SUBROUTINE tric_transform_init

! **************************************************************************************************
!> \brief Release all resources owned by a TRIC coordinate transform.
!> \param tf transform structure
! **************************************************************************************************
   SUBROUTINE tric_transform_release(tf)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf

      INTEGER                                            :: i

      IF (ALLOCATED(tf%blocks)) THEN
         DO i = 1, SIZE(tf%blocks)
            IF (ALLOCATED(tf%blocks(i)%prim_indices)) DEALLOCATE (tf%blocks(i)%prim_indices)
            IF (ALLOCATED(tf%blocks(i)%atom_indices)) DEALLOCATE (tf%blocks(i)%atom_indices)
            IF (ALLOCATED(tf%blocks(i)%vectors_t)) DEALLOCATE (tf%blocks(i)%vectors_t)
         END DO
         DEALLOCATE (tf%blocks)
      END IF
      IF (ALLOCATED(tf%rotators)) THEN
         DO i = 1, SIZE(tf%rotators)
            IF (ALLOCATED(tf%rotators(i)%atoms)) DEALLOCATE (tf%rotators(i)%atoms)
            IF (ALLOCATED(tf%rotators(i)%y_centered)) DEALLOCATE (tf%rotators(i)%y_centered)
         END DO
         DEALLOCATE (tf%rotators)
      END IF
      IF (ALLOCATED(tf%frags)) THEN
         DO i = 1, SIZE(tf%frags)
            IF (ALLOCATED(tf%frags(i)%atoms)) DEALLOCATE (tf%frags(i)%atoms)
         END DO
         DEALLOCATE (tf%frags)
      END IF
      IF (ALLOCATED(tf%prims)) DEALLOCATE (tf%prims)
      IF (ALLOCATED(tf%z_num)) DEALLOCATE (tf%z_num)
      IF (ALLOCATED(tf%reference_x)) DEALLOCATE (tf%reference_x)
      IF (ALLOCATED(tf%atom_to_local)) DEALLOCATE (tf%atom_to_local)
      IF (ALLOCATED(tf%is_free)) DEALLOCATE (tf%is_free)
      IF (ASSOCIATED(tf%cell)) CALL cell_release(tf%cell)
      NULLIFY (tf%para_env, tf%cell)
      tf%natoms = 0; tf%nfrags = 0; tf%nprims = 0; tf%nrotators = 0; tf%nblocks = 0; tf%q_size = 0
   END SUBROUTINE tric_transform_release

! **************************************************************************************************
!> \brief Unwrap coordinates xyz to the nearest periodic image of reference_x.
!> \param tf transform structure
!> \param xyz Cartesian coordinates (3, natoms)
!> \param x_frame unwrapped coordinates (3, natoms)
! **************************************************************************************************
   SUBROUTINE tric_transform_frame_xyz(tf, xyz, x_frame)
      TYPE(tric_transform_type), INTENT(IN)              :: tf
      REAL(KIND=dp), INTENT(IN)                          :: xyz(3, tf%natoms)
      REAL(KIND=dp), INTENT(OUT)                         :: x_frame(3, tf%natoms)

      INTEGER                                            :: i

      IF (ALL(tf%cell%perd == 0)) THEN
         x_frame = xyz; RETURN
      END IF
      DO i = 1, tf%natoms
         x_frame(:, i) = tf%reference_x(:, i) + pbc(tf%reference_x(:, i), xyz(:, i), tf%cell)
      END DO
   END SUBROUTINE tric_transform_frame_xyz

! **************************************************************************************************
!> \brief Evaluate all primitive internal coordinates at unwrapped geometry x_frame.
!> \param tf transform structure
!> \param x_frame unwrapped Cartesian coordinates (3, natoms)
!> \param pvals output primitive values (tf%nprims)
!> \param rot_vals_out optional (3, nrotators) raw rotation vectors
! **************************************************************************************************
   SUBROUTINE prim_set_calculate_frame(tf, x_frame, pvals, rot_vals_out)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: x_frame(:, :)
      REAL(KIND=dp), INTENT(OUT)                         :: pvals(:)
      REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: rot_vals_out(:, :)

      INTEGER                                            :: i, r
      REAL(KIND=dp), ALLOCATABLE                         :: rot_vals(:, :)

      IF (tf%nrotators > 0) THEN
         ALLOCATE (rot_vals(3, tf%nrotators))
         DO r = 1, tf%nrotators
            CALL rotator_eval(tf%rotators(r), x_frame, v_out=rot_vals(:, r))
         END DO
         IF (PRESENT(rot_vals_out)) rot_vals_out = rot_vals
      END IF

      DO i = 1, tf%nprims
         SELECT CASE (tf%prims(i)%ptype)
         CASE (tric_prim_distance)
            pvals(i) = NORM2(x_frame(:, tf%prims(i)%a) - x_frame(:, tf%prims(i)%b))
         CASE (tric_prim_angle)
            pvals(i) = angle_val(x_frame, tf%prims(i)%a, tf%prims(i)%b, tf%prims(i)%c)
         CASE (tric_prim_linear_angle)
            CALL linear_angle_eval(tf%prims(i), x_frame, val_out=pvals(i))
         CASE (tric_prim_out_of_plane, tric_prim_dihedral)
            pvals(i) = torsion_val(x_frame, tf%prims(i)%a, tf%prims(i)%b, &
                                   tf%prims(i)%c, tf%prims(i)%d)
         CASE (tric_prim_cart_x, tric_prim_cart_y, tric_prim_cart_z)
            pvals(i) = x_frame(tf%prims(i)%axis, tf%prims(i)%a)*tf%prims(i)%w
         CASE (tric_prim_trans_x, tric_prim_trans_y, tric_prim_trans_z)
            pvals(i) = SUM(x_frame(tf%prims(i)%axis, tf%frags(tf%prims(i)%a)%atoms))*tf%prims(i)%w
         CASE (tric_prim_rot_a, tric_prim_rot_b, tric_prim_rot_c)
            pvals(i) = rot_vals(tf%prims(i)%axis, tf%prims(i)%rot_idx)*tf%prims(i)%w
         END SELECT
      END DO
      IF (ALLOCATED(rot_vals)) DEALLOCATE (rot_vals)
   END SUBROUTINE prim_set_calculate_frame

! **************************************************************************************************
!> \brief Evaluate primitive differences between xf1 and xf0 (wrapping torsions/rotations).
!> \param tf transform structure
!> \param xf1 first unwrapped coordinates (3, natoms)
!> \param xf0 second unwrapped coordinates (3, natoms)
!> \param pdiff output primitive differences (tf%nprims)
! **************************************************************************************************
   SUBROUTINE prim_set_calc_diff_frame(tf, xf1, xf0, pdiff)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: xf1(:, :), xf0(:, :)
      REAL(KIND=dp), INTENT(OUT)                         :: pdiff(:)

      INTEGER                                            :: i, r
      REAL(KIND=dp), ALLOCATABLE                         :: p0(:), p1(:), rot_d(:, :), rot_v0(:, :), &
                                                            rot_v1(:, :)

      ALLOCATE (p0(tf%nprims), p1(tf%nprims), rot_v0(3, MAX(1, tf%nrotators)), &
                rot_v1(3, MAX(1, tf%nrotators)), rot_d(3, MAX(1, tf%nrotators)))
      CALL prim_set_calculate_frame(tf, xf0, p0, rot_vals_out=rot_v0)
      CALL prim_set_calculate_frame(tf, xf1, p1, rot_vals_out=rot_v1)
      pdiff = p1 - p0
      DO r = 1, tf%nrotators
         CALL calc_rot_vec_diff(rot_v1(:, r), rot_v0(:, r), rot_d(:, r))
      END DO
      DO i = 1, tf%nprims
         SELECT CASE (tf%prims(i)%ptype)
         CASE (tric_prim_out_of_plane, tric_prim_dihedral)
            IF (ABS(pdiff(i)) > pi) pdiff(i) = MODULO(pdiff(i) + pi, 2.0_dp*pi) - pi
         CASE (tric_prim_rot_a, tric_prim_rot_b, tric_prim_rot_c)
            pdiff(i) = rot_d(tf%prims(i)%axis, tf%prims(i)%rot_idx)*tf%prims(i)%w
         END SELECT
      END DO
      DEALLOCATE (p0, p1, rot_v0, rot_v1, rot_d)
   END SUBROUTINE prim_set_calc_diff_frame

! **************************************************************************************************
!> \brief Evaluate all primitive internal coordinates at Cartesian geometry xyz.
!> \param tf transform structure
!> \param xyz Cartesian coordinates (3, natoms)
!> \param pvals output primitive values (tf%nprims)
!> \param status tric_ok on success
! **************************************************************************************************
   SUBROUTINE tric_transform_calc_prims(tf, xyz, pvals, status)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: xyz(3, tf%natoms)
      REAL(KIND=dp), INTENT(OUT)                         :: pvals(tf%nprims)
      INTEGER, INTENT(OUT)                               :: status

      REAL(KIND=dp), ALLOCATABLE                         :: x_frame(:, :)

      status = tric_ok; ALLOCATE (x_frame(3, tf%natoms))
      CALL tric_transform_frame_xyz(tf, xyz, x_frame)
      CALL prim_set_calculate_frame(tf, x_frame, pvals)
      DEALLOCATE (x_frame)
   END SUBROUTINE tric_transform_calc_prims

! **************************************************************************************************
!> \brief Project primitive vector pvec(1:nprims) onto DLC basis qvec = U^T pvec (MPI-parallel).
!> \param tf transform structure
!> \param pvec primitive vector (tf%nprims)
!> \param qvec output DLC vector (tf%q_size), identical on all MPI ranks
! **************************************************************************************************
   SUBROUTINE tric_transform_project_prim(tf, pvec, qvec)
      TYPE(tric_transform_type), INTENT(IN)              :: tf
      REAL(KIND=dp), INTENT(IN)                          :: pvec(tf%nprims)
      REAL(KIND=dp), INTENT(OUT)                         :: qvec(tf%q_size)

      INTEGER                                            :: b, np, qb, qo
      REAL(KIND=dp), ALLOCATABLE                         :: p_blk(:)

      qvec = 0.0_dp
      IF (tf%q_size == 0) RETURN
      DO b = 1, tf%nblocks
         IF (tf%para_env%mepos /= tf%blocks(b)%owner_rank) CYCLE
         np = tf%blocks(b)%n_prims; qb = tf%blocks(b)%q_size; qo = tf%blocks(b)%q_offset
         p_blk = pvec(tf%blocks(b)%prim_indices)
         CALL dgemv('N', qb, np, 1.0_dp, tf%blocks(b)%vectors_t, qb, p_blk, 1, &
                    0.0_dp, qvec(qo + 1), 1)
         DEALLOCATE (p_blk)
      END DO
      CALL tf%para_env%sum(qvec)
   END SUBROUTINE tric_transform_project_prim

! **************************************************************************************************
!> \brief Evaluate DLC difference dq = q(xyz1) - q(xyz0) with periodic torsion/rotation wrapping.
!> \param tf transform structure
!> \param xyz1 target Cartesian coordinates (3, natoms)
!> \param xyz0 reference Cartesian coordinates (3, natoms)
!> \param dq_out DLC difference (tf%q_size)
!> \param status tric_ok on success
! **************************************************************************************************
   SUBROUTINE tric_transform_diff(tf, xyz1, xyz0, dq_out, status)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: xyz1(3, tf%natoms), xyz0(3, tf%natoms)
      REAL(KIND=dp), INTENT(OUT)                         :: dq_out(tf%q_size)
      INTEGER, INTENT(OUT)                               :: status

      REAL(KIND=dp), ALLOCATABLE                         :: pdiff(:), xf0(:, :), xf1(:, :)

      status = tric_ok
      IF (tf%q_size == 0) RETURN
      ALLOCATE (xf1(3, tf%natoms), xf0(3, tf%natoms), pdiff(tf%nprims))
      CALL tric_transform_frame_xyz(tf, xyz1, xf1)
      CALL tric_transform_frame_xyz(tf, xyz0, xf0)
      CALL prim_set_calc_diff_frame(tf, xf1, xf0, pdiff)
      CALL tric_transform_project_prim(tf, pdiff, dq_out)
      DEALLOCATE (xf1, xf0, pdiff)
   END SUBROUTINE tric_transform_diff

! **************************************************************************************************
!> \brief Map Cartesian gradient g_cart to DLC gradient g_q = (B^T)^+ g_cart (MPI-parallel).
!> \param tf transform structure
!> \param xyz Cartesian coordinates (3, natoms)
!> \param g_cart Cartesian gradient (3, natoms)
!> \param g_q internal DLC gradient (tf%q_size)
!> \param status tric_ok or tric_err_numerical
! **************************************************************************************************
   SUBROUTINE tric_transform_grad(tf, xyz, g_cart, g_q, status)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: xyz(3, tf%natoms), g_cart(3, tf%natoms)
      REAL(KIND=dp), INTENT(OUT)                         :: g_q(tf%q_size)
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: b, nc, np, qb, qo, st_b
      REAL(KIND=dp), ALLOCATABLE                         :: b_dlc(:, :), b_prim(:, :), g_loc(:), &
                                                            rhs(:), x_frame(:, :)

      status = tric_ok; g_q = 0.0_dp
      IF (tf%q_size == 0) RETURN
      IF (.NOT. ALL(ieee_is_finite(g_cart))) status = tric_err_numerical
      ALLOCATE (x_frame(3, tf%natoms))
      IF (status == tric_ok) CALL tric_transform_frame_xyz(tf, xyz, x_frame)
      DO b = 1, tf%nblocks
         IF (tf%para_env%mepos /= tf%blocks(b)%owner_rank .OR. status /= tric_ok) CYCLE
         np = tf%blocks(b)%n_prims; qb = tf%blocks(b)%q_size
         qo = tf%blocks(b)%q_offset; nc = 3*tf%blocks(b)%n_atoms
         ALLOCATE (b_prim(np, nc), b_dlc(qb, nc), rhs(qb))
         CALL build_block_bprim(tf, tf%blocks(b), x_frame, b_prim)
         CALL dgemm('N', 'N', qb, nc, np, 1.0_dp, tf%blocks(b)%vectors_t, qb, b_prim, np, &
                    0.0_dp, b_dlc, qb)
         g_loc = RESHAPE(g_cart(:, tf%blocks(b)%atom_indices), [nc])
         CALL dgemv('N', qb, nc, 1.0_dp, b_dlc, qb, g_loc, 1, 0.0_dp, rhs, 1)
         CALL solve_metric_eigh(qb, nc, b_dlc, rhs, g_q(qo + 1:qo + qb), st_b)
         IF (st_b /= tric_ok) status = st_b
         DEALLOCATE (b_prim, b_dlc, g_loc, rhs)
      END DO
      CALL tf%para_env%max(status)
      IF (status == tric_ok) THEN
         CALL tf%para_env%sum(g_q)
      ELSE
         g_q = 0.0_dp
      END IF
      DEALLOCATE (x_frame)
   END SUBROUTINE tric_transform_grad

! **************************************************************************************************
!> \brief Linearized Cartesian step dx = B^+ dq from unwrapped or raw Cartesian coordinates.
!> \param tf transform structure
!> \param x_in Cartesian coordinates (3, natoms)
!> \param dq DLC displacement (tf%q_size)
!> \param dx_out Cartesian displacement (3, natoms)
!> \param status tric_ok or tric_err_numerical
!> \param already_unwrapped optional .TRUE. if x_in is already unwrapped in reference frame
! **************************************************************************************************
   SUBROUTINE tric_transform_cart_step(tf, x_in, dq, dx_out, status, already_unwrapped)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: x_in(3, tf%natoms), dq(tf%q_size)
      REAL(KIND=dp), INTENT(OUT)                         :: dx_out(3, tf%natoms)
      INTEGER, INTENT(OUT)                               :: status
      LOGICAL, INTENT(IN), OPTIONAL                      :: already_unwrapped

      INTEGER                                            :: b, nc, np, qb, qo, st_b
      LOGICAL                                            :: is_unwrapped
      REAL(KIND=dp), ALLOCATABLE                         :: b_dlc(:, :), b_prim(:, :), dx_loc(:), &
                                                            sol(:), x_frame(:, :)

      status = tric_ok; dx_out = 0.0_dp; is_unwrapped = .FALSE.
      IF (tf%q_size == 0) RETURN
      IF (PRESENT(already_unwrapped)) is_unwrapped = already_unwrapped
      ALLOCATE (x_frame(3, tf%natoms))
      IF (is_unwrapped) THEN
         x_frame = x_in
      ELSE
         CALL tric_transform_frame_xyz(tf, x_in, x_frame)
      END IF

      DO b = 1, tf%nblocks
         IF (tf%para_env%mepos /= tf%blocks(b)%owner_rank .OR. status /= tric_ok) CYCLE
         np = tf%blocks(b)%n_prims; qb = tf%blocks(b)%q_size
         qo = tf%blocks(b)%q_offset; nc = 3*tf%blocks(b)%n_atoms
         ALLOCATE (b_prim(np, nc), b_dlc(qb, nc), sol(qb), dx_loc(nc))
         CALL build_block_bprim(tf, tf%blocks(b), x_frame, b_prim)
         CALL dgemm('N', 'N', qb, nc, np, 1.0_dp, tf%blocks(b)%vectors_t, qb, b_prim, np, &
                    0.0_dp, b_dlc, qb)
         CALL solve_metric_eigh(qb, nc, b_dlc, dq(qo + 1:qo + qb), sol, st_b)
         IF (st_b == tric_ok) THEN
            CALL dgemv('T', qb, nc, 1.0_dp, b_dlc, qb, sol, 1, 0.0_dp, dx_loc, 1)
            dx_out(:, tf%blocks(b)%atom_indices) = &
               dx_out(:, tf%blocks(b)%atom_indices) + RESHAPE(dx_loc, [3, tf%blocks(b)%n_atoms])
         ELSE
            status = st_b
         END IF
         DEALLOCATE (b_prim, b_dlc, sol, dx_loc)
      END DO
      CALL tf%para_env%max(status)
      IF (status == tric_ok) THEN
         CALL tf%para_env%sum(dx_out)
      ELSE
         dx_out = 0.0_dp
      END IF
      DEALLOCATE (x_frame)
   END SUBROUTINE tric_transform_cart_step

! **************************************************************************************************
!> \brief Nonlinear damped-Newton back-transform from DLC step dq to Cartesian coordinates x_out.
!> \param tf transform structure
!> \param xyz0 starting Cartesian coordinates (3, natoms)
!> \param dq requested DLC step (tf%q_size)
!> \param x_out realized Cartesian coordinates in unwrapped frame (3, natoms)
!> \param bork .TRUE. if back-transform failed to realize dq within tolerance
!> \param status tric_ok unless a fatal error occurs
! **************************************************************************************************
   SUBROUTINE tric_transform_attempt_realize(tf, xyz0, dq, x_out, bork, status)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: xyz0(3, tf%natoms), dq(tf%q_size)
      REAL(KIND=dp), INTENT(OUT)                         :: x_out(3, tf%natoms)
      LOGICAL, INTENT(OUT)                               :: bork
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: bad_step, fail_counter, i, microiter, &
                                                            nc, q
      REAL(KIND=dp)                                      :: c1, c2, damp, n1, n2, n3, ndq, ndqt, nv, &
                                                            rmsd, v(3), v1(3), v2(3), v3(3), &
                                                            vba(3), vbc(3)
      REAL(KIND=dp), ALLOCATABLE                         :: dq1(:), dq_act(:), dxyz(:, :), pdiff(:), &
                                                            xyz1(:, :), xyz2(:, :), &
                                                            xyz_iter1(:, :), xyzsave(:, :)

      status = tric_ok; nc = 3*tf%natoms; q = tf%q_size; bork = .FALSE.
      IF (q == 0) THEN
         CALL tric_transform_frame_xyz(tf, xyz0, x_out); RETURN
      END IF
      ALLOCATE (xyz1(3, tf%natoms), xyz2(3, tf%natoms), xyzsave(3, tf%natoms), &
                xyz_iter1(3, tf%natoms), dxyz(3, tf%natoms), dq1(q), dq_act(q), pdiff(tf%nprims))
      CALL tric_transform_frame_xyz(tf, xyz0, xyz1)
      dq1 = dq; xyzsave = xyz1; xyz_iter1 = xyz1
      damp = 1.0_dp; fail_counter = 0; ndqt = HUGE(1.0_dp)

      DO microiter = 1, 50
         CALL tric_transform_cart_step(tf, xyz1, dq1, dxyz, status, already_unwrapped=.TRUE.)
         IF (status /= tric_ok) THEN
            bork = .TRUE.; IF (status == tric_err_numerical) status = tric_ok
            EXIT
         END IF
         xyz2 = xyz1 + damp*dxyz
         bad_step = 0
         IF (.NOT. ALL(ieee_is_finite(xyz2))) THEN
            bad_step = 1
         ELSE
            DO i = 1, tf%nprims
               SELECT CASE (tf%prims(i)%ptype)
               CASE (tric_prim_linear_angle)
                  v = xyz2(:, tf%prims(i)%c) - xyz2(:, tf%prims(i)%a)
                  vba = xyz2(:, tf%prims(i)%a) - xyz2(:, tf%prims(i)%b)
                  vbc = xyz2(:, tf%prims(i)%c) - xyz2(:, tf%prims(i)%b)
                  nv = NORM2(v)
                  IF (nv < tric_geom_eps .OR. NORM2(vba) < tric_geom_eps .OR. &
                      NORM2(vbc) < tric_geom_eps) THEN
                     bad_step = 1; EXIT
                  END IF
                  IF (ABS(DOT_PRODUCT(v, tf%prims(i)%e0)) > tric_lin_axis_singular*nv) THEN
                     bad_step = 1; EXIT
                  END IF
               CASE (tric_prim_dihedral, tric_prim_out_of_plane)
                  v1 = xyz2(:, tf%prims(i)%b) - xyz2(:, tf%prims(i)%a)
                  v2 = xyz2(:, tf%prims(i)%c) - xyz2(:, tf%prims(i)%b)
                  v3 = xyz2(:, tf%prims(i)%d) - xyz2(:, tf%prims(i)%c)
                  n1 = NORM2(v1); n2 = NORM2(v2); n3 = NORM2(v3)
                  IF (n1 < tric_geom_eps .OR. n2 < tric_geom_eps .OR. n3 < tric_geom_eps) THEN
                     bad_step = 1; EXIT
                  END IF
                  c1 = NORM2(vector_product(v2, v3))
                  c2 = NORM2(vector_product(v1, v2))
                  IF (c1 < tric_torsion_sin_singular*n2*n3 .OR. &
                      c2 < tric_torsion_sin_singular*n1*n2) THEN
                     bad_step = 1; EXIT
                  END IF
               END SELECT
            END DO
         END IF
         CALL tf%para_env%max(bad_step)
         IF (bad_step /= 0) THEN
            bork = .TRUE.; EXIT
         END IF
         IF (microiter == 1) THEN
            xyzsave = xyz2; xyz_iter1 = xyz2
         END IF
         CALL prim_set_calc_diff_frame(tf, xyz2, xyz1, pdiff)
         CALL tric_transform_project_prim(tf, pdiff, dq_act)
         rmsd = SQRT(SUM((xyz2 - xyz1)**2)/REAL(nc, dp))
         ndq = NORM2(dq1 - dq_act)
         ! All ranks must leave this loop in the same iteration
         CALL tf%para_env%bcast(rmsd, tf%para_env%source)
         CALL tf%para_env%bcast(ndq, tf%para_env%source)
         IF (.NOT. (ieee_is_finite(rmsd) .AND. ieee_is_finite(ndq))) THEN
            bork = .TRUE.; EXIT
         END IF
         IF (microiter > 1) THEN
            IF (ndq > ndqt) THEN
               damp = 0.5_dp*damp; fail_counter = fail_counter + 1
            ELSE
               fail_counter = 0; damp = MIN(1.2_dp*damp, 1.0_dp); ndqt = ndq; xyzsave = xyz2
            END IF
         ELSE
            ndqt = ndq
         END IF
         IF (rmsd < 1.0E-6_dp .OR. ndq < 1.0E-6_dp .OR. fail_counter >= 5) EXIT
         dq1 = dq1 - dq_act; xyz1 = xyz2
      END DO

      IF (bork .OR. ndqt > tric_bt_max_res) THEN
         bork = .TRUE.; x_out = xyz_iter1
      ELSE
         bork = .FALSE.; x_out = xyzsave
      END IF
      DEALLOCATE (xyz1, xyz2, xyzsave, xyz_iter1, dxyz, dq1, dq_act, pdiff)
   END SUBROUTINE tric_transform_attempt_realize

! **************************************************************************************************
!> \brief Accept coordinates xyz as the new periodic reference and test if a coordinate gets singular.
!> \param tf transform structure
!> \param xyz accepted Cartesian coordinates (3, natoms)
!> \param needs_rebuild .TRUE. on all ranks if the coordinates have to be rebuilt
! **************************************************************************************************
   SUBROUTINE tric_transform_needs_rebuild(tf, xyz, needs_rebuild)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: xyz(3, tf%natoms)
      LOGICAL, INTENT(OUT)                               :: needs_rebuild

      INTEGER                                            :: i
      REAL(KIND=dp)                                      :: v(3)
      REAL(KIND=dp), ALLOCATABLE                         :: pvals(:), rot_vals(:, :), x_frame(:, :)

      needs_rebuild = .FALSE.
      ALLOCATE (x_frame(3, tf%natoms))
      ! An atom that drifts by more than half a cell from a fixed reference would jump to another image
      CALL tric_transform_frame_xyz(tf, xyz, x_frame)
      tf%reference_x = x_frame
      IF (tf%q_size == 0) THEN
         DEALLOCATE (x_frame); RETURN
      END IF
      ALLOCATE (pvals(tf%nprims), rot_vals(3, tf%nrotators))
      CALL prim_set_calculate_frame(tf, x_frame, pvals, rot_vals_out=rot_vals)

      ! Rebuild before a fragment has rotated by pi, before a linear angle is parallel to its reference
      ! axis e0, and when a regular angle gets linear
      needs_rebuild = ANY(NORM2(rot_vals, DIM=1) > tric_rot_rebuild_frac*pi)
      DO i = 1, tf%nprims
         SELECT CASE (tf%prims(i)%ptype)
         CASE (tric_prim_angle)
            IF (ABS(COS(pvals(i))) > tric_lin_rebuild) needs_rebuild = .TRUE.
         CASE (tric_prim_linear_angle)
            v = x_frame(:, tf%prims(i)%c) - x_frame(:, tf%prims(i)%a)
            IF (ABS(DOT_PRODUCT(v, tf%prims(i)%e0)) > tric_lin_axis_rebuild*NORM2(v)) THEN
               needs_rebuild = .TRUE.
            END IF
         END SELECT
      END DO
      CALL tf%para_env%bcast(needs_rebuild, tf%para_env%source)
      DEALLOCATE (x_frame, pvals, rot_vals)
   END SUBROUTINE tric_transform_needs_rebuild

! **************************************************************************************************
!> \brief Compute projected Schlegel initial Hessian diagonal diag(U^T H_prim U) (MPI-parallel).
!> \param tf transform structure
!> \param xyz Cartesian coordinates (3, natoms)
!> \param hdiag output DLC Hessian diagonal (tf%q_size)
!> \param status tric_ok on success
! **************************************************************************************************
   SUBROUTINE tric_transform_guess_hess_diag(tf, xyz, hdiag, status)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      REAL(KIND=dp), INTENT(IN)                          :: xyz(3, tf%natoms)
      REAL(KIND=dp), INTENT(OUT)                         :: hdiag(tf%q_size)
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: b, e1, e2, i, k, m, np, qb, qo
      REAL(KIND=dp)                                      :: denom, r, slope
      REAL(KIND=dp), ALLOCATABLE                         :: p_blk(:), pdiag(:), x_frame(:, :)

      status = tric_ok; hdiag = 0.0_dp
      IF (tf%q_size == 0) RETURN
      ALLOCATE (x_frame(3, tf%natoms), pdiag(tf%nprims))
      CALL tric_transform_frame_xyz(tf, xyz, x_frame)

      DO i = 1, tf%nprims
         SELECT CASE (tf%prims(i)%ptype)
         CASE (tric_prim_distance)
            r = NORM2(x_frame(:, tf%prims(i)%a) - x_frame(:, tf%prims(i)%b))
            e1 = MIN(tf%z_num(tf%prims(i)%a), tf%z_num(tf%prims(i)%b))
            e2 = MAX(tf%z_num(tf%prims(i)%a), tf%z_num(tf%prims(i)%b))
            IF (e1 < 3) THEN
               slope = MERGE(-0.244_dp, MERGE(0.352_dp, 0.660_dp, e2 < 11), e2 < 3)
            ELSE IF (e1 < 11) THEN
               slope = MERGE(1.085_dp, 1.522_dp, e2 < 11)
            ELSE
               slope = 2.068_dp
            END IF
            IF (geom_is_covalent(tf%prims(i)%a, tf%prims(i)%b)) THEN
               denom = MAX(1.0E-3_dp, r - slope); pdiag(i) = 1.734_dp/(denom*denom*denom)
            ELSE
               pdiag(i) = 0.1_dp
            END IF
         CASE (tric_prim_angle, tric_prim_linear_angle)
            m = MIN(tf%z_num(tf%prims(i)%a), tf%z_num(tf%prims(i)%b), tf%z_num(tf%prims(i)%c))
            IF (geom_is_covalent(tf%prims(i)%a, tf%prims(i)%b) .AND. &
                geom_is_covalent(tf%prims(i)%b, tf%prims(i)%c)) THEN
               pdiag(i) = MERGE(0.160_dp, 0.250_dp, m < 3)
            ELSE
               pdiag(i) = 0.1_dp
            END IF
         CASE (tric_prim_dihedral)
            pdiag(i) = 0.023_dp
         CASE (tric_prim_out_of_plane)
            IF (geom_is_covalent(tf%prims(i)%a, tf%prims(i)%b) .AND. &
                geom_is_covalent(tf%prims(i)%a, tf%prims(i)%c) .AND. &
                geom_is_covalent(tf%prims(i)%a, tf%prims(i)%d)) THEN
               pdiag(i) = 0.045_dp
            ELSE
               pdiag(i) = 0.023_dp
            END IF
         CASE DEFAULT
            pdiag(i) = 0.05_dp
         END SELECT
      END DO

      DO b = 1, tf%nblocks
         IF (tf%para_env%mepos /= tf%blocks(b)%owner_rank) CYCLE
         np = tf%blocks(b)%n_prims; qb = tf%blocks(b)%q_size; qo = tf%blocks(b)%q_offset
         p_blk = pdiag(tf%blocks(b)%prim_indices)
         DO k = 1, qb
            hdiag(qo + k) = SUM((tf%blocks(b)%vectors_t(k, 1:np)**2)*p_blk)
         END DO
         DEALLOCATE (p_blk)
      END DO
      CALL tf%para_env%sum(hdiag)
      DEALLOCATE (x_frame, pdiag)
   CONTAINS
! **************************************************************************************************
!> \brief Test geomeTRIC covalent bond criterion (< 1.2 * sum_rcov).
!> \param a atom 1
!> \param b atom 2
!> \return .TRUE. if covalently bonded
! **************************************************************************************************
      PURE FUNCTION geom_is_covalent(a, b) RESULT(bonded)
         INTEGER, INTENT(IN)                                :: a, b
         LOGICAL                                            :: bonded

         INTEGER                                            :: idx, z
         REAL(KIND=dp)                                      :: rad(2), rcov

         DO idx = 1, 2
            z = tf%z_num(MERGE(a, b, idx == 1))
            SELECT CASE (z)
            CASE (11); rad(idx) = 0.00_dp
            CASE (25); rad(idx) = 1.61_dp
            CASE (26); rad(idx) = 1.52_dp
            CASE (27); rad(idx) = 1.50_dp
            CASE DEFAULT; rad(idx) = ase_cov_rad_ang(z)
            END SELECT
         END DO
         rcov = (rad(1) + rad(2))*bohr
         bonded = (rcov > 0.0_dp) .AND. (NORM2(x_frame(:, a) - x_frame(:, b)) < 1.2_dp*rcov)
      END FUNCTION geom_is_covalent
   END SUBROUTINE tric_transform_guess_hess_diag

END MODULE tric_coords
