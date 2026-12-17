! SPDX-License-Identifier: GPL-2.0-or-later
! Check the local Hirshfeld quadrature against an explicit periodic lattice sum.
PROGRAM test_pw_hirshfeld
   USE grid_api, ONLY: grid_layout_subpatch_bounds, grid_layout_type, grid_library_finalize, &
                       grid_library_init, grid_pw_layout, integrate_pgf_product
   USE hirshfeld_methods, ONLY: hirshfeld_intersects_rsgrid
   USE kinds, ONLY: dp
   USE message_passing, ONLY: mp_comm_type, mp_world_init, mp_world_finalize
   USE offload_api, ONLY: offload_init
   USE pw_grid_types, ONLY: FULLSPACE, pw_grid_type
   USE pw_grids, ONLY: pw_grid_create, pw_grid_release
   USE pw_types, ONLY: pw_r3d_rs_type
   IMPLICIT NONE

   TYPE(mp_comm_type) :: world
   INTEGER :: np
   REAL(dp) :: cell(3, 3)

   CALL mp_world_init(world)
   CALL offload_init()
   CALL grid_library_init()
   np = world%num_pe
   cell = 0.0_dp
   cell(1, 1) = 8.0_dp
   cell(2, 2) = 8.5_dp
   cell(3, 3) = 9.0_dp
   CALL check_grid([14, 12, 16], [np, 1])
   ! Keep both Gaussian diameters above the grid resolution even with
   ! one X point. This case also contains several images of the same point.
   IF (np > 1) THEN
      cell(1, 1) = 2.0_dp*(np - 1)
      CALL check_grid([np - 1, 12, 16], [np, 1])
      cell(1, 1) = 8.0_dp
   END IF
   cell(1, 2) = 2.1_dp
   cell(1:2, 3) = [1.3_dp, -1.7_dp]
   CALL check_grid([14, 12, 16], [np, 1])
   IF (np >= 4 .AND. MOD(np, 2) == 0) CALL check_grid([14, 12, 16], [2, np/2])
   IF (world%mepos == 0) PRINT *, "PW Hirshfeld quadrature passed"
   CALL grid_library_finalize()
   CALL mp_world_finalize()

CONTAINS
   ! An asymmetric field exposes index shifts, transposed axes and duplicate points.
   PURE FUNCTION field(index) RESULT(value)
      INTEGER, INTENT(IN) :: index(3)
      REAL(dp) :: value

      value = 0.1_dp + 0.01_dp*DOT_PRODUCT(index, [1, 2, 5])
   END FUNCTION field

   SUBROUTINE check_grid(npts, dims)
      INTEGER, INTENT(IN) :: npts(3), dims(2)
      REAL(dp), PARAMETER :: alpha = 0.7_dp, radii(2) = [1.23_dp, 4.37_dp]
      REAL(dp), PARAMETER :: center(3) = [-0.27_dp, 0.33_dp, -0.52_dp]
      TYPE(pw_grid_type), POINTER :: grid
      TYPE(pw_r3d_rs_type) :: density
      TYPE(grid_layout_type) :: layout
      INTEGER :: i, j, k, m, nx, global(3), shift(3), lo(3), hi(3), perd(3)
      LOGICAL :: owned
      REAL(dp), POINTER :: hab(:, :)
      REAL(dp) :: displacement(3), r2, actual(2), reference(2)

      NULLIFY (grid)
      CALL pw_grid_create(grid, world, cell, grid_span=FULLSPACE, npts=npts, &
                          spherical=.FALSE., rs_dims=dims)
      CALL density%create(grid)
      CALL grid_pw_layout(density, layout)
      CALL grid_layout_subpatch_bounds(layout, 0, global, shift, lo, hi, perd, owned)
      DO k = grid%bounds_local(1, 3), grid%bounds_local(2, 3)
         DO j = grid%bounds_local(1, 2), grid%bounds_local(2, 2)
            DO i = grid%bounds_local(1, 1), grid%bounds_local(2, 1)
               density%array(i, j, k) = field([i, j, k] - grid%bounds(1, :))
            END DO
         END DO
      END DO

      ALLOCATE (hab(1, 1))
      actual = 0.0_dp
      DO m = 1, SIZE(radii)
         IF (.NOT. owned) CYCLE
         IF (.NOT. hirshfeld_intersects_rsgrid(center, radii(m), layout%dh_inv, global, &
                                               shift, lo, hi, perd)) CYCLE
         hab = 0.0_dp
         CALL integrate_pgf_product(0, alpha, 0, 0, 0.0_dp, 0, center, [0.0_dp, 0.0_dp, 0.0_dp], &
                                    layout, density%array, hab, o1=0, o2=0, radius=radii(m), &
                                    calculate_forces=.FALSE., use_subpatch=.TRUE., subpatch_pattern=0)
         actual(m) = hab(1, 1)*grid%dvol
      END DO
      CALL world%sum(actual)

      ! For the narrow cell include at least three X mesh spacings on either
      ! side. Wrap only the field index, counting all images inside the cutoff.
      nx = MAX(3, npts(1))
      reference = 0.0_dp
      DO k = -npts(3), npts(3)
         DO j = -npts(2), npts(2)
            DO i = -nx, nx
               displacement = MATMUL(cell, REAL([i, j, k], dp)/npts) - center
               r2 = DOT_PRODUCT(displacement, displacement)
               WHERE (r2 <= radii**2)
                  reference = reference + EXP(-alpha*r2)*field(MODULO([i, j, k], npts))
               END WHERE
            END DO
         END DO
      END DO
      reference = reference*cell(1, 1)*cell(2, 2)*cell(3, 3)/PRODUCT(npts)
      IF (.NOT. ALL(ABS(actual - reference) < 1.0e-12_dp)) THEN
         PRINT *, npts, dims, actual, reference
         ERROR STOP "PW Hirshfeld quadrature mismatch"
      END IF
      DEALLOCATE (hab)
      CALL density%release()
      CALL pw_grid_release(grid)
   END SUBROUTINE check_grid
END PROGRAM test_pw_hirshfeld
