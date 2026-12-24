!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Fourier transform of real fields between planes in real space and rays in G space.
!>
!>        Real space is distributed in planes of constant x, G space in rays along x. The transform
!>        F of a real field obeys F(-G) = CONJG(F(G)), so that one ray of every pair (y,z), (-y,-z)
!>        determines the other one. If both rays of a pair are on the same process, only one of them
!>        is transformed and communicated.
!>
!>        The FFTs run over the lines in y (real to complex), z, and x. Lines are handled in strips,
!>        which are contiguous in memory both in the messages and in the planes in between.
! **************************************************************************************************
MODULE fft_real_rays

   USE fft_api,                         ONLY: fft_1d_c2r_local,&
                                              fft_1d_local,&
                                              fft_1d_r2c_local,&
                                              fft_allocate,&
                                              fft_deallocate
   USE kinds,                           ONLY: dp
   USE mathconstants,                   ONLY: z_zero
   USE message_passing,                 ONLY: mp_comm_type

!$ USE OMP_LIB, ONLY: omp_get_max_threads, omp_get_thread_num

#include "../base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'fft_real_rays'

   ! number of lines in a strip
   INTEGER, PARAMETER, PRIVATE          :: n_strip = 8

! **************************************************************************************************
!> \brief Layout of the transformed rays. Every process stores them in strips of n_strip rays; the
!>        last strip is padded in the messages.
! **************************************************************************************************
   TYPE fft_real_rays_type
      PRIVATE
      LOGICAL, PUBLIC                                    :: usable = .FALSE.
      INTEGER, DIMENSION(3)                              :: n = 0
      INTEGER                                            :: n_planes = 0, n_rays = 0
      ! contribution of each of the two coefficients that belong to a point of a transformed ray
      REAL(KIND=dp)                                      :: weight = 0.0_dp
      ! planes of every process
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: x_first, x_count
      ! messages in the plane and in the ray distribution
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: plane_counts, plane_displs, &
                                                            ray_counts, ray_displs
      ! position of (z,y) in the messages of the first plane, negative if the conjugate is stored,
      ! zero if there is no such ray
      INTEGER, ALLOCATABLE, DIMENSION(:, :)              :: slot
      ! position in the messages in the ray distribution of every coefficient after the FFT along x,
      ! which is in place, negative for the conjugate
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: position
      ! coefficients at G and -G for every point of the transformed rays, zero if there is none
      INTEGER, ALLOCATABLE, DIMENSION(:, :, :)           :: member
   END TYPE fft_real_rays_type

   ! work space of all grids, it has the size that the largest grid needs
   COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER, SAVE :: work_1 => NULL(), work_2 => NULL()

   PUBLIC :: fft_real_rays_type
   PUBLIC :: fft_real_rays_create, fft_real_rays_finalize, fft_real_rays_pair_hermitian, &
             fft_real_to_rays, fft_rays_to_real

CONTAINS

! **************************************************************************************************
!> \brief Set up the layout. The transform is not usable if a pair of rays is distributed over two
!>        processes; all processes come to the same result.
!> \param rays ...
!> \param n number of grid points
!> \param planes first and last plane x of every process
!> \param yzp mapped coordinates y and z of the rays of every process
!> \param n_yz number of rays of every process
!> \param g_index position of the coefficients in the rays of this process, starting from zero
!> \param half_space whether only one of the coefficients at G and -G is stored
!> \param my_pos ...
! **************************************************************************************************
   SUBROUTINE fft_real_rays_create(rays, n, planes, yzp, n_yz, g_index, half_space, my_pos)
      TYPE(fft_real_rays_type), INTENT(OUT)              :: rays
      INTEGER, DIMENSION(3), INTENT(IN)                  :: n
      INTEGER, DIMENSION(:, 0:), INTENT(IN)              :: planes
      INTEGER, DIMENSION(:, :, 0:), INTENT(IN)           :: yzp
      INTEGER, DIMENSION(0:), INTENT(IN)                 :: n_yz
      INTEGER, DIMENSION(:), INTENT(IN)                  :: g_index
      LOGICAL, INTENT(IN)                                :: half_space
      INTEGER, INTENT(IN)                                :: my_pos

      CHARACTER(LEN=*), PARAMETER :: routineN = 'fft_real_rays_create'

      INTEGER                                            :: handle, ig, ip, ir, iy, iz, k, km, my, &
                                                            mz, n_proc, ny_half
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: n_rays, padded, ray, x_owner
      INTEGER, ALLOCATABLE, DIMENSION(:, :)              :: owner
      LOGICAL, ALLOCATABLE, DIMENSION(:)                 :: self_conjugate

      CALL timeset(routineN, handle)

      n_proc = SIZE(n_yz)
      ny_half = n(2)/2 + 1

      ! the transformed ray of every pair
      ALLOCATE (owner(n(3), ny_half), SOURCE=-1)
      rays%usable = .TRUE.
      DO ip = 0, n_proc - 1
         DO ir = 1, n_yz(ip)
            iy = yzp(1, ir, ip)
            iz = yzp(2, ir, ip)
            IF (.NOT. is_transformed(iy, iz, n)) THEN
               iy = mirror(iy, n(2))
               iz = mirror(iz, n(3))
            END IF
            IF (owner(iz, iy) == -1) owner(iz, iy) = ip
            IF (owner(iz, iy) /= ip) rays%usable = .FALSE.
         END DO
      END DO

      IF (rays%usable) THEN
         rays%n = n
         rays%weight = MERGE(1.0_dp, 0.5_dp, half_space)
         ALLOCATE (rays%x_first(0:n_proc - 1), rays%x_count(0:n_proc - 1))
         rays%x_first(:) = planes(1, :)
         rays%x_count(:) = planes(2, :) - planes(1, :) + 1
         rays%n_planes = rays%x_count(my_pos)

         ! number the rays of every process in the order in which the planes are transformed
         ALLOCATE (rays%slot(n(3), ny_half), SOURCE=0)
         ALLOCATE (n_rays(0:n_proc - 1), SOURCE=0)
         DO iy = 1, ny_half
            DO iz = 1, n(3)
               ip = owner(iz, iy)
               IF (ip < 0) CYCLE
               n_rays(ip) = n_rays(ip) + 1
               rays%slot(iz, iy) = n_rays(ip)
            END DO
         END DO
         rays%n_rays = n_rays(my_pos)

         ! messages
         ALLOCATE (padded(0:n_proc - 1))
         padded(:) = n_strip*((n_rays + n_strip - 1)/n_strip)
         ALLOCATE (rays%plane_counts(0:n_proc - 1), rays%plane_displs(0:n_proc - 1), &
                   rays%ray_counts(0:n_proc - 1), rays%ray_displs(0:n_proc - 1))
         rays%plane_counts(:) = padded*rays%n_planes
         rays%ray_counts(:) = padded(my_pos)*rays%x_count
         rays%plane_displs(0) = 0
         rays%ray_displs(0) = 0
         DO ip = 1, n_proc - 1
            rays%plane_displs(ip) = rays%plane_displs(ip - 1) + rays%plane_counts(ip - 1)
            rays%ray_displs(ip) = rays%ray_displs(ip - 1) + rays%ray_counts(ip - 1)
         END DO

         ! map the coefficients to the transformed rays
         ALLOCATE (ray(n_yz(my_pos)), self_conjugate(n_yz(my_pos)))
         DO ir = 1, n_yz(my_pos)
            iy = yzp(1, ir, my_pos)
            iz = yzp(2, ir, my_pos)
            my = mirror(iy, n(2))
            mz = mirror(iz, n(3))
            self_conjugate(ir) = iy == my .AND. iz == mz
            IF (is_transformed(iy, iz, n)) THEN
               ray(ir) = rays%slot(iz, iy)
            ELSE
               ray(ir) = -rays%slot(mz, my)
            END IF
         END DO
         ALLOCATE (x_owner(n(1)))
         DO ip = 0, n_proc - 1
            x_owner(rays%x_first(ip):rays%x_first(ip) + rays%x_count(ip) - 1) = ip
         END DO
         ALLOCATE (rays%position(SIZE(g_index)))
         ALLOCATE (rays%member(2, n(1), rays%n_rays), SOURCE=0)
         DO ig = 1, SIZE(g_index)
            k = MOD(g_index(ig), n(1)) + 1
            km = mirror(k, n(1))
            ir = g_index(ig)/n(1) + 1
            IF (ray(ir) > 0) THEN
               rays%position(ig) = position_in_strips(rays, k, ray(ir), x_owner(k))
               rays%member(1, k, ray(ir)) = ig
               IF (self_conjugate(ir) .AND. .NOT. (half_space .AND. k == km)) THEN
                  rays%member(2, km, ray(ir)) = ig
               END IF
            ELSE
               rays%position(ig) = -position_in_strips(rays, km, -ray(ir), x_owner(km))
               rays%member(2, km, -ray(ir)) = ig
            END IF
         END DO

         ! positions in the messages
         DO iy = 1, ny_half
            DO iz = 1, n(3)
               ip = owner(iz, iy)
               IF (ip < 0) CYCLE
               ir = rays%slot(iz, iy) - 1
               rays%slot(iz, iy) = rays%plane_displs(ip) + (ir/n_strip)*n_strip*rays%n_planes + MOD(ir, n_strip) + 1
            END DO
            IF (iy /= mirror(iy, n(2))) CYCLE
            DO iz = 1, n(3)
               IF (iz > mirror(iz, n(3))) rays%slot(iz, iy) = -rays%slot(mirror(iz, n(3)), iy)
            END DO
         END DO
      END IF

      CALL timestop(handle)

   END SUBROUTINE fft_real_rays_create

! **************************************************************************************************
!> \brief Release the work space.
! **************************************************************************************************
   SUBROUTINE fft_real_rays_finalize()

      IF (ASSOCIATED(work_1)) CALL fft_deallocate(work_1)
      IF (ASSOCIATED(work_2)) CALL fft_deallocate(work_2)
      NULLIFY (work_1, work_2)

   END SUBROUTINE fft_real_rays_finalize

! **************************************************************************************************
!> \brief Position of a point of a transformed ray in the messages in the ray distribution.
!> \param rays ...
!> \param ix ...
!> \param ir ray
!> \param ip process that has the plane ix
!> \return ...
! **************************************************************************************************
   PURE FUNCTION position_in_strips(rays, ix, ir, ip) RESULT(position)
      TYPE(fft_real_rays_type), INTENT(IN)               :: rays
      INTEGER, INTENT(IN)                                :: ix, ir, ip
      INTEGER                                            :: position

      position = rays%ray_displs(ip) + ((ir - 1)/n_strip)*n_strip*rays%x_count(ip) + &
                 n_strip*(ix - rays%x_first(ip)) + MOD(ir - 1, n_strip) + 1

   END FUNCTION position_in_strips

! **************************************************************************************************
!> \brief Mapped index of -i.
!> \param i ...
!> \param n ...
!> \return ...
! **************************************************************************************************
   ELEMENTAL FUNCTION mirror(i, n) RESULT(m)
      INTEGER, INTENT(IN)                                :: i, n
      INTEGER                                            :: m

      m = MOD(n - i + 1, n) + 1

   END FUNCTION mirror

! **************************************************************************************************
!> \brief Whether the ray (y,z) is the one of the pair (y,z), (-y,-z) that is transformed.
!> \param iy ...
!> \param iz ...
!> \param n ...
!> \return ...
! **************************************************************************************************
   PURE FUNCTION is_transformed(iy, iz, n) RESULT(transformed)
      INTEGER, INTENT(IN)                                :: iy, iz
      INTEGER, DIMENSION(3), INTENT(IN)                  :: n
      LOGICAL                                            :: transformed

      INTEGER                                            :: my

      my = mirror(iy, n(2))
      transformed = iy < my .OR. (iy == my .AND. iz <= mirror(iz, n(3)))

   END FUNCTION is_transformed

! **************************************************************************************************
!> \brief Provide the work space: transformed planes or messages in the ray distribution in work_1,
!>        messages in the plane distribution in work_2.
!> \param rays ...
! **************************************************************************************************
   SUBROUTINE get_work_space(rays)
      TYPE(fft_real_rays_type), INTENT(IN)               :: rays

      CALL reserve(work_1, MAX(n_strip*((rays%n(2)/2)/n_strip + 1)*rays%n(3)*rays%n_planes, &
                               SUM(rays%ray_counts)))
      CALL reserve(work_2, SUM(rays%plane_counts))

   CONTAINS

! **************************************************************************************************
!> \brief ...
!> \param work ...
!> \param length ...
! **************************************************************************************************
      SUBROUTINE reserve(work, length)
         COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), &
            POINTER                                         :: work
         INTEGER, INTENT(IN)                                :: length

         IF (ASSOCIATED(work)) THEN
            IF (SIZE(work) >= length) RETURN
            CALL fft_deallocate(work)
            NULLIFY (work)
         END IF
         CALL fft_allocate(work, [MAX(length, 1)])

      END SUBROUTINE reserve

   END SUBROUTINE get_work_space

! **************************************************************************************************
!> \brief Forward transform of a real field, including the normalisation.
!> \param rays ...
!> \param group ...
!> \param field local planes of the field
!> \param coefficients ...
! **************************************************************************************************
   SUBROUTINE fft_real_to_rays(rays, group, field, coefficients)
      TYPE(fft_real_rays_type), INTENT(IN)               :: rays
      CLASS(mp_comm_type), INTENT(IN)                    :: group
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: field
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(OUT)                                     :: coefficients

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'fft_real_to_rays'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: half_lines, strip, strip_out
      COMPLEX(KIND=dp), CONTIGUOUS, &
         DIMENSION(:, :, :, :), POINTER                  :: planes
      INTEGER                                            :: first, handle, i, ig, ip, is, it, ix, &
                                                            iy, iz, m, n_threads, nx, ny, nys, nz, &
                                                            offset
      REAL(KIND=dp)                                      :: norm
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: lines

      CALL timeset(routineN, handle)

      nx = rays%n(1)
      ny = rays%n(2)
      nz = rays%n(3)
      nys = (ny/2)/n_strip + 1
      norm = 1.0_dp/(REAL(nx, KIND=dp)*REAL(ny, KIND=dp)*REAL(nz, KIND=dp))
      n_threads = 1
!$    n_threads = omp_get_max_threads()

      CALL get_work_space(rays)
      planes(1:n_strip, 1:nz, 1:nys, 1:rays%n_planes) => work_1
      NULLIFY (lines, half_lines, strip, strip_out)
      CALL fft_allocate(lines, [ny + MOD(ny, 2), MAX(rays%n_planes, 1), n_threads])
      CALL fft_allocate(half_lines, [n_strip*nys, MAX(rays%n_planes, 1), n_threads])
      CALL fft_allocate(strip, [MAX(nx, nz), n_strip, n_threads])
      CALL fft_allocate(strip_out, [nx, n_strip, n_threads])

!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(rays, field, lines, half_lines, planes, strip, work_2, nx, ny, nys, nz) &
!$OMP          PRIVATE(i, is, it, ix, iy, iz, m, offset)
      it = 1
!$    it = omp_get_thread_num() + 1

      ! real to complex FFT along y
!$OMP DO SCHEDULE(STATIC)
      DO iz = 1, nz
         DO offset = 0, ny - 1, n_strip
            DO ix = 1, rays%n_planes
               DO iy = offset + 1, MIN(offset + n_strip, ny)
                  lines(iy, ix, it) = field(ix, iy, iz)
               END DO
            END DO
         END DO
         CALL fft_1d_r2c_local(ny, rays%n_planes, .FALSE., .FALSE., SIZE(lines, 1), SIZE(half_lines, 1), &
                               lines(:, :, it), half_lines(:, :, it))
         DO ix = 1, rays%n_planes
            DO is = 1, nys
               DO i = 1, n_strip
                  planes(i, iz, is, ix) = half_lines(n_strip*(is - 1) + i, ix, it)
               END DO
            END DO
         END DO
      END DO
!$OMP END DO

      ! FFT along z
!$OMP DO COLLAPSE(2) SCHEDULE(STATIC)
      DO ix = 1, rays%n_planes
         DO is = 1, nys
            m = MIN(n_strip, ny/2 + 1 - n_strip*(is - 1))
            CALL fft_1d_local(.TRUE., nz, m, .TRUE., .FALSE., n_strip, SIZE(strip, 1), &
                              planes(:, :, is, ix), strip(:, :, it))
            offset = n_strip*(ix - 1)
            DO i = 1, m
               iy = n_strip*(is - 1) + i
               DO iz = 1, nz
                  IF (rays%slot(iz, iy) > 0) work_2(offset + rays%slot(iz, iy)) = strip(iz, i, it)
               END DO
            END DO
         END DO
      END DO
!$OMP END DO
!$OMP END PARALLEL

      CALL group%alltoall(work_2, rays%plane_counts, rays%plane_displs, &
                          work_1, rays%ray_counts, rays%ray_displs)

      ! FFT along x
!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(rays, coefficients, norm, nx, strip, strip_out, work_1) &
!$OMP          PRIVATE(first, i, ig, ip, it, ix, m, offset)
      it = 1
!$    it = omp_get_thread_num() + 1
!$OMP DO SCHEDULE(STATIC)
      DO first = 0, rays%n_rays - 1, n_strip
         m = MIN(n_strip, rays%n_rays - first)
         DO ip = 0, SIZE(rays%x_count) - 1
            offset = rays%ray_displs(ip) + first*rays%x_count(ip)
            DO ix = 1, rays%x_count(ip)
               DO i = 1, m
                  strip(rays%x_first(ip) + ix - 1, i, it) = work_1(offset + n_strip*(ix - 1) + i)
               END DO
            END DO
         END DO
         CALL fft_1d_local(.TRUE., nx, m, .FALSE., .FALSE., SIZE(strip, 1), nx, &
                           strip(:, :, it), strip_out(:, :, it))
         DO ip = 0, SIZE(rays%x_count) - 1
            offset = rays%ray_displs(ip) + first*rays%x_count(ip)
            DO ix = 1, rays%x_count(ip)
               DO i = 1, m
                  work_1(offset + n_strip*(ix - 1) + i) = strip_out(rays%x_first(ip) + ix - 1, i, it)
               END DO
            END DO
         END DO
      END DO
!$OMP END DO

!$OMP DO SCHEDULE(STATIC)
      DO ig = 1, SIZE(coefficients)
         IF (rays%position(ig) > 0) THEN
            coefficients(ig) = norm*work_1(rays%position(ig))
         ELSE
            coefficients(ig) = norm*CONJG(work_1(-rays%position(ig)))
         END IF
      END DO
!$OMP END DO
!$OMP END PARALLEL

      CALL fft_deallocate(lines)
      CALL fft_deallocate(half_lines)
      CALL fft_deallocate(strip)
      CALL fft_deallocate(strip_out)

      CALL timestop(handle)

   END SUBROUTINE fft_real_to_rays

! **************************************************************************************************
!> \brief Real part of the backward transform.
!> \param rays ...
!> \param group ...
!> \param coefficients ...
!> \param field local planes of the field
! **************************************************************************************************
   SUBROUTINE fft_rays_to_real(rays, group, coefficients, field)
      TYPE(fft_real_rays_type), INTENT(IN)               :: rays
      CLASS(mp_comm_type), INTENT(IN)                    :: group
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(IN)                                      :: coefficients
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(OUT)                                     :: field

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'fft_rays_to_real'

      COMPLEX(KIND=dp)                                   :: c
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: half_lines, strip, strip_out
      COMPLEX(KIND=dp), CONTIGUOUS, &
         DIMENSION(:, :, :, :), POINTER                  :: planes
      INTEGER                                            :: first, handle, i, ig, ip, is, it, ix, &
                                                            iy, iz, m, n_threads, nx, ny, nys, nz, &
                                                            offset, slot
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: lines

      CALL timeset(routineN, handle)

      nx = rays%n(1)
      ny = rays%n(2)
      nz = rays%n(3)
      nys = (ny/2)/n_strip + 1
      n_threads = 1
!$    n_threads = omp_get_max_threads()

      CALL get_work_space(rays)
      planes(1:n_strip, 1:nz, 1:nys, 1:rays%n_planes) => work_1
      NULLIFY (lines, half_lines, strip, strip_out)
      CALL fft_allocate(lines, [ny + MOD(ny, 2), MAX(rays%n_planes, 1), n_threads])
      CALL fft_allocate(half_lines, [n_strip*nys, MAX(rays%n_planes, 1), n_threads])
      CALL fft_allocate(strip, [MAX(nx, nz), n_strip, n_threads])
      CALL fft_allocate(strip_out, [nx, n_strip, n_threads])

      ! FFT along x. Only the Hermitian part of the coefficients contributes to the real part.
!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(rays, coefficients, nx, strip, strip_out, work_1) &
!$OMP             PRIVATE(c, first, i, ig, ip, it, ix, m, offset)
      DO first = 0, rays%n_rays - 1, n_strip
         it = 1
!$       it = omp_get_thread_num() + 1
         m = MIN(n_strip, rays%n_rays - first)
         DO i = 1, m
            DO ix = 1, nx
               c = z_zero
               ig = rays%member(1, ix, first + i)
               IF (ig > 0) c = coefficients(ig)
               ig = rays%member(2, ix, first + i)
               IF (ig > 0) c = c + CONJG(coefficients(ig))
               strip(ix, i, it) = rays%weight*c
            END DO
         END DO
         CALL fft_1d_local(.FALSE., nx, m, .FALSE., .FALSE., SIZE(strip, 1), nx, &
                           strip(:, :, it), strip_out(:, :, it))
         DO ip = 0, SIZE(rays%x_count) - 1
            offset = rays%ray_displs(ip) + first*rays%x_count(ip)
            DO ix = 1, rays%x_count(ip)
               DO i = 1, m
                  work_1(offset + n_strip*(ix - 1) + i) = strip_out(rays%x_first(ip) + ix - 1, i, it)
               END DO
               work_1(offset + n_strip*(ix - 1) + m + 1:offset + n_strip*ix) = z_zero
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO

      CALL group%alltoall(work_1, rays%ray_counts, rays%ray_displs, &
                          work_2, rays%plane_counts, rays%plane_displs)

!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(rays, field, lines, half_lines, planes, strip, work_2, ny, nys, nz) &
!$OMP          PRIVATE(i, is, it, ix, iy, iz, m, offset, slot)
      it = 1
!$    it = omp_get_thread_num() + 1

      ! FFT along z
!$OMP DO COLLAPSE(2) SCHEDULE(STATIC)
      DO ix = 1, rays%n_planes
         DO is = 1, nys
            m = MIN(n_strip, ny/2 + 1 - n_strip*(is - 1))
            offset = n_strip*(ix - 1)
            DO i = 1, m
               iy = n_strip*(is - 1) + i
               DO iz = 1, nz
                  slot = rays%slot(iz, iy)
                  IF (slot > 0) THEN
                     strip(iz, i, it) = work_2(offset + slot)
                  ELSE IF (slot < 0) THEN
                     strip(iz, i, it) = CONJG(work_2(offset - slot))
                  ELSE
                     strip(iz, i, it) = z_zero
                  END IF
               END DO
            END DO
            CALL fft_1d_local(.FALSE., nz, m, .FALSE., .TRUE., SIZE(strip, 1), n_strip, &
                              strip(:, :, it), planes(:, :, is, ix))
         END DO
      END DO
!$OMP END DO

      ! complex to real FFT along y
!$OMP DO SCHEDULE(STATIC)
      DO iz = 1, nz
         DO ix = 1, rays%n_planes
            DO is = 1, nys
               DO i = 1, n_strip
                  half_lines(n_strip*(is - 1) + i, ix, it) = planes(i, iz, is, ix)
               END DO
            END DO
         END DO
         CALL fft_1d_c2r_local(ny, rays%n_planes, .FALSE., .FALSE., SIZE(half_lines, 1), SIZE(lines, 1), &
                               half_lines(:, :, it), lines(:, :, it))
         DO offset = 0, ny - 1, n_strip
            DO iy = offset + 1, MIN(offset + n_strip, ny)
               DO ix = 1, rays%n_planes
                  field(ix, iy, iz) = lines(iy, ix, it)
               END DO
            END DO
         END DO
      END DO
!$OMP END DO
!$OMP END PARALLEL

      CALL fft_deallocate(lines)
      CALL fft_deallocate(half_lines)
      CALL fft_deallocate(strip)
      CALL fft_deallocate(strip_out)

      CALL timestop(handle)

   END SUBROUTINE fft_rays_to_real

! **************************************************************************************************
!> \brief Combines two FULLSPACE G-space spectra into z_g = Herm(a_g) + i*Herm(b_g) using the
!>        local conjugate ray-pair map, avoiding a forward FFT when pairing UKS gradients.
!> \param rays real-ray layout (must have rays%usable == .TRUE. on a FULLSPACE grid)
!> \param a_g first G-space spectrum (alpha spin)
!> \param b_g second G-space spectrum (beta spin)
!> \param z_g paired Hermitian-projected G-space spectrum
! **************************************************************************************************
   SUBROUTINE fft_real_rays_pair_hermitian(rays, a_g, b_g, z_g)
      TYPE(fft_real_rays_type), INTENT(IN)               :: rays
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(IN)                                      :: a_g, b_g
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), &
         INTENT(OUT)                                     :: z_g

      CHARACTER(LEN=*), PARAMETER :: routineN = 'fft_real_rays_pair_hermitian'

      COMPLEX(KIND=dp)                                   :: ca1, ca2, cb1, cb2, ha, hb
      INTEGER                                            :: handle, i1, i2, ir, ix, nx

      CALL timeset(routineN, handle)

      CPASSERT(rays%usable)
      CPASSERT(SIZE(a_g) == SIZE(z_g))
      CPASSERT(SIZE(b_g) == SIZE(z_g))

      nx = rays%n(1)

!$OMP PARALLEL DO IF(SIZE(z_g) >= 8192) DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(rays, a_g, b_g, z_g, nx) &
!$OMP             PRIVATE(ir, ix, i1, i2, ca1, ca2, cb1, cb2, ha, hb)
      DO ir = 1, rays%n_rays
         DO ix = 1, nx
            i1 = rays%member(1, ix, ir)
            i2 = rays%member(2, ix, ir)
            IF (i1 == 0 .AND. i2 == 0) CYCLE
            IF (i1 > 0) THEN
               ca1 = a_g(i1)
               cb1 = b_g(i1)
            ELSE
               ca1 = z_zero
               cb1 = z_zero
            END IF
            IF (i2 > 0) THEN
               ca2 = a_g(i2)
               cb2 = b_g(i2)
            ELSE
               ca2 = z_zero
               cb2 = z_zero
            END IF
            ha = 0.5_dp*(ca1 + CONJG(ca2))
            hb = 0.5_dp*(cb1 + CONJG(cb2))
            IF (i1 > 0) THEN
               z_g(i1) = CMPLX(REAL(ha, KIND=dp) - AIMAG(hb), &
                               AIMAG(ha) + REAL(hb, KIND=dp), KIND=dp)
            END IF
            IF (i2 > 0 .AND. i2 /= i1) THEN
               z_g(i2) = CMPLX(REAL(ha, KIND=dp) + AIMAG(hb), &
                               -AIMAG(ha) + REAL(hb, KIND=dp), KIND=dp)
            END IF
         END DO
      END DO
!$OMP END PARALLEL DO

      CALL timestop(handle)

   END SUBROUTINE fft_real_rays_pair_hermitian

END MODULE fft_real_rays
