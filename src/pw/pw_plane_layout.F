!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

!> \brief Reversible real-space remap between PW XY pencils and complete YZ planes.
MODULE pw_plane_layout
   USE kinds,                           ONLY: dp, int_8
   USE message_passing,                 ONLY: mp_comm_type
   USE util,                            ONLY: get_limit
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE
   CHARACTER(LEN=*), PARAMETER :: moduleN = 'pw_plane_layout'
   PUBLIC :: pw_plane_layout_type, pw_plane_layout_init, pw_plane_gather, pw_plane_scatter
   PUBLIC :: pw_plane_buffers_release

   ! Local, one-based bounds. A transfer always covers the full Z axis.
   TYPE plane_map
      INTEGER, ALLOCATABLE :: x1(:), x2(:), y1(:), y2(:), count(:), displ(:)
      INTEGER :: size = 0
      REAL(dp), ALLOCATABLE :: data(:)
   END TYPE plane_map

   TYPE pw_plane_layout_type
      LOGICAL :: redistribute = .FALSE.
      INTEGER :: nx_loc = 0, x_off = 0
      TYPE(plane_map) :: pencils, planes
   END TYPE pw_plane_layout_type

CONTAINS

! **************************************************************************************************
!> \brief Use the grid's actual rank-ordered box table, including reordered/empty ranks.
!>        A slab layout retains its original ownership and needs no exchange buffers.
! **************************************************************************************************
   SUBROUTINE pw_plane_layout_init(layout, npts, boxes, me)
      TYPE(pw_plane_layout_type), INTENT(OUT) :: layout
      INTEGER, INTENT(IN) :: npts(3), boxes(:, :, 0:), me

      INTEGER :: p, np, local(2), other(2)

      np = SIZE(boxes, 3)
      CPASSERT(ALL(boxes(1, 3, :) == 1) .AND. ALL(boxes(2, 3, :) == npts(3)))
      layout%redistribute = ANY(boxes(1, 2, :) /= 1) .OR. ANY(boxes(2, 2, :) /= npts(2))
      local = boxes(:, 1, me)
      IF (layout%redistribute) local = get_limit(npts(1), np, me)
      layout%nx_loc = local(2) - local(1) + 1
      layout%x_off = local(1) - 1
      IF (.NOT. layout%redistribute) RETURN

      CALL init_map(layout%pencils, np)
      CALL init_map(layout%planes, np)
      DO p = 0, np - 1
         other = get_limit(npts(1), np, p)
         CALL intersection(layout%pencils, p, boxes(:, 1:2, me), other, boxes(1, 1:2, me), npts(3))
         CALL intersection(layout%planes, p, boxes(:, 1:2, p), local, [local(1), 1], npts(3))
      END DO
      CALL set_offsets(layout%pencils, boxes(2, :, me) - boxes(1, :, me) + 1)
      CALL set_offsets(layout%planes, [layout%nx_loc, npts(2:3)])
   END SUBROUTINE pw_plane_layout_init

   SUBROUTINE init_map(map, np)
      TYPE(plane_map), INTENT(OUT) :: map
      INTEGER, INTENT(IN) :: np

      ALLOCATE (map%x1(0:np-1), map%x2(0:np-1), map%y1(0:np-1), map%y2(0:np-1))
      ALLOCATE (map%count(0:np-1), map%displ(0:np-1))
   END SUBROUTINE init_map

   SUBROUTINE intersection(map, p, box, slab, origin, nz)
      TYPE(plane_map), INTENT(INOUT) :: map
      INTEGER, INTENT(IN) :: p, box(:, :), slab(2), origin(:), nz

      INTEGER(int_8) :: n

      map%x1(p) = MAX(box(1, 1), slab(1)) - origin(1) + 1
      map%x2(p) = MIN(box(2, 1), slab(2)) - origin(1) + 1
      map%y1(p) = box(1, 2) - origin(2) + 1
      map%y2(p) = box(2, 2) - origin(2) + 1
      n = INT(MAX(0, map%x2(p) - map%x1(p) + 1), int_8)*(box(2, 2) - box(1, 2) + 1)
      CPASSERT(n <= HUGE(0)/nz)
      map%count(p) = INT(n)*nz
   END SUBROUTINE intersection

   SUBROUTINE set_offsets(map, dims)
      TYPE(plane_map), INTENT(INOUT) :: map
      INTEGER, INTENT(IN) :: dims(3)

      INTEGER :: p
      INTEGER(int_8) :: total

      total = SUM(INT(map%count, int_8))
      CPASSERT(total <= HUGE(0) .AND. total == PRODUCT(INT(dims, int_8)))
      map%displ(0) = 0
      DO p = 1, SIZE(map%count) - 1
         map%displ(p) = map%displ(p-1) + map%count(p-1)
      END DO
      map%size = MAX(1, INT(total))
   END SUBROUTINE set_offsets

   SUBROUTINE pw_plane_buffers_release(layout)
      TYPE(pw_plane_layout_type), INTENT(INOUT) :: layout

      IF (ALLOCATED(layout%pencils%data)) DEALLOCATE (layout%pencils%data, layout%planes%data)
   END SUBROUTINE pw_plane_buffers_release

   SUBROUTINE ensure_buffers(layout)
      TYPE(pw_plane_layout_type), INTENT(INOUT) :: layout

      CPASSERT(layout%redistribute)
      ASSOCIATE (a => layout%pencils, b => layout%planes)
         IF (.NOT. ALLOCATED(a%data)) ALLOCATE (a%data(a%size), b%data(b%size))
      END ASSOCIATE
   END SUBROUTINE ensure_buffers

! **************************************************************************************************
!> \brief The wire order is Z, Y, X in both directions. Only pencil owners transpose.
! **************************************************************************************************
   SUBROUTINE pw_plane_gather(layout, group, xyz, zyx)
      TYPE(pw_plane_layout_type), INTENT(INOUT) :: layout
      CLASS(mp_comm_type), INTENT(IN) :: group
      REAL(dp), CONTIGUOUS, INTENT(IN) :: xyz(:, :, :)
      REAL(dp), CONTIGUOUS, INTENT(OUT) :: zyx(:, :, :)

      INTEGER :: p, i, j, k, nz

      nz = SIZE(xyz, 3)
      CALL ensure_buffers(layout)
      ASSOCIATE (a => layout%pencils, b => layout%planes)
         DO p = 0, group%num_pe - 1
            k = a%displ(p)
            DO i = a%x1(p), a%x2(p)
               DO j = a%y1(p), a%y2(p)
                  a%data(k+1:k+nz) = xyz(i, j, :)
                  k = k + nz
               END DO
            END DO
         END DO
         CALL group%alltoall(a%data, a%count, a%displ, b%data, b%count, b%displ)
         DO p = 0, group%num_pe - 1
            k = b%displ(p)
            DO i = b%x1(p), b%x2(p)
               DO j = b%y1(p), b%y2(p)
                  zyx(:, j, i) = b%data(k+1:k+nz)
                  k = k + nz
               END DO
            END DO
         END DO
      END ASSOCIATE
   END SUBROUTINE pw_plane_gather

   SUBROUTINE pw_plane_scatter(layout, group, zyx, xyz)
      TYPE(pw_plane_layout_type), INTENT(INOUT) :: layout
      CLASS(mp_comm_type), INTENT(IN) :: group
      REAL(dp), CONTIGUOUS, INTENT(IN) :: zyx(:, :, :)
      REAL(dp), CONTIGUOUS, INTENT(OUT) :: xyz(:, :, :)

      INTEGER :: p, i, j, k, nz

      nz = SIZE(xyz, 3)
      CALL ensure_buffers(layout)
      ASSOCIATE (a => layout%planes, b => layout%pencils)
         DO p = 0, group%num_pe - 1
            k = a%displ(p)
            DO i = a%x1(p), a%x2(p)
               DO j = a%y1(p), a%y2(p)
                  a%data(k+1:k+nz) = zyx(:, j, i)
                  k = k + nz
               END DO
            END DO
         END DO
         CALL group%alltoall(a%data, a%count, a%displ, b%data, b%count, b%displ)
         DO p = 0, group%num_pe - 1
            k = b%displ(p)
            DO i = b%x1(p), b%x2(p)
               DO j = b%y1(p), b%y2(p)
                  xyz(i, j, :) = b%data(k+1:k+nz)
                  k = k + nz
               END DO
            END DO
         END DO
      END ASSOCIATE
   END SUBROUTINE pw_plane_scatter
END MODULE pw_plane_layout
