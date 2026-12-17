! SPDX-License-Identifier: GPL-2.0-or-later
! Verify each direction separately. A round trip alone misses a shared permutation.
PROGRAM test_pw_plane_layout
   USE kinds, ONLY: dp
   USE message_passing, ONLY: mp_comm_type, mp_world_init, mp_world_finalize
   USE pw_plane_layout, ONLY: pw_plane_layout_type, pw_plane_layout_init, pw_plane_gather, &
                              pw_plane_scatter, pw_plane_buffers_release
   USE util, ONLY: get_limit
   IMPLICIT NONE
   TYPE(mp_comm_type) :: world
   INTEGER :: np

   CALL mp_world_init(world)
   np = world%num_pe
   CALL check([11, 7, 5], np)
   IF (np > 1) CALL check([3, 5, 7], 1)
   IF (MOD(np, 2) == 0) CALL check([np + 1, 9, 4], np/2)
   IF (world%mepos == 0) PRINT *, 'PW plane layout passed', np
   CALL mp_world_finalize()
CONTAINS
   SUBROUTINE check(n, px)
      INTEGER, INTENT(IN) :: n(3), px
      TYPE(pw_plane_layout_type) :: layout
      INTEGER :: bounds(2, 3, 0:np-1), p, r, i, j, k, offset(3), extent(3)
      REAL(dp), ALLOCATABLE :: xyz(:, :, :), zyx(:, :, :)
      DO p = 0, np - 1
         r = np - 1 - p
         bounds(:, 1, p) = get_limit(n(1), px, MOD(r, px))
         bounds(:, 2, p) = get_limit(n(2), np/px, r/px)
         bounds(:, 3, p) = [1, n(3)]
      END DO
      r = world%mepos
      offset = bounds(1, :, r) - 1
      extent = bounds(2, :, r) - offset
      CALL pw_plane_layout_init(layout, n, bounds, r)
      IF (layout%redistribute .NEQV. (px /= np)) ERROR STOP 'layout selection'
      IF (px == np) THEN
         IF (layout%nx_loc /= extent(1) .OR. layout%x_off /= offset(1)) ERROR STOP 'slab ownership'
         RETURN
      END IF
      ALLOCATE (xyz(extent(1), extent(2), extent(3)), zyx(n(3), n(2), layout%nx_loc))
      DO k = 1, n(3)
         DO j = 1, extent(2)
            DO i = 1, extent(1)
               xyz(i,j,k) = i + offset(1) + n(1)*(j + offset(2) + n(2)*k)
            END DO
         END DO
      END DO
      CALL pw_plane_gather(layout, world, xyz, zyx)
      DO i = 1, layout%nx_loc
         DO j = 1, n(2)
            DO k = 1, n(3)
               IF (NINT(zyx(k,j,i)) /= i + layout%x_off + n(1)*(j + n(2)*k)) ERROR STOP 'gather'
               zyx(k,j,i) = k + n(3)*(j + n(2)*(i + layout%x_off))
            END DO
         END DO
      END DO
      CALL pw_plane_buffers_release(layout)
      CALL pw_plane_scatter(layout, world, zyx, xyz)
      DO k = 1, n(3)
         DO j = 1, extent(2)
            DO i = 1, extent(1)
               IF (NINT(xyz(i,j,k)) /= k + n(3)*(j + offset(2) + n(2)*(i + offset(1)))) ERROR STOP 'scatter'
            END DO
         END DO
      END DO
   END SUBROUTINE check
END PROGRAM test_pw_plane_layout
