!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Inverse Laplacian for homogeneous Neumann boundaries in z and periodic boundaries in x, y.
!>
!>        The grid points are cell centres, z_j = (j + 1/2)*dz with j = 0, ..., nz - 1 counted from
!>        the lower boundary, so that the eigenfunctions in z are cos(pi*k*(j + 1/2)/nz). The
!>        boundaries are half a spacing below the first and above the last grid point. The transform
!>        is a DCT-II forward and a DCT-III backward on the original grid; the grid is not doubled.
!>
!>        Each DCT is one real FFT of the same length (J. Makhoul, IEEE Trans. Acoust., Speech,
!>        Signal Process. 28, 27 (1980)): with v = (x_0, x_2, x_4, ..., x_5, x_3, x_1) and its FFT V,
!>        w_k = exp(-i*pi*k/(2*nz))*V_k holds the DCT coefficients k and nz - k in its real and
!>        negative imaginary part.
! **************************************************************************************************
MODULE pw_dct_z

   USE fft_api,                         ONLY: fft_1d_c2r_local,&
                                              fft_1d_r2c_local,&
                                              fft_2d_c2r_local,&
                                              fft_2d_r2c_local,&
                                              fft_allocate,&
                                              fft_deallocate
   USE kinds,                           ONLY: dp
   USE mathconstants,                   ONLY: pi,&
                                              twopi
   USE pw_grid_types,                   ONLY: pw_grid_type
   USE pw_types,                        ONLY: pw_r3d_rs_type

!$ USE OMP_LIB, ONLY: omp_get_max_threads

#include "../base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'pw_dct_z'

   ! columns along z that one thread transforms at a time, and that are copied at a time
   INTEGER, PARAMETER, PRIVATE          :: columns_per_thread = 32, n_strip = 8

! **************************************************************************************************
!> \brief Data layout and tables; the grid is distributed over columns along z in real space and
!>        over planes of constant k in between.
! **************************************************************************************************
   TYPE pw_dct_z_type
      PRIVATE
      INTEGER                                            :: nx = 0, ny = 0, nz = 0
      ! first index and number of points in x and y, and the planes k, of every rank
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: x_first, x_count, y_first, y_count, &
                                                            k_first, k_count
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: column_counts, column_displs, &
                                                            plane_counts, plane_displs
      ! position of plane z in the reordered sequence v
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: position
      COMPLEX(KIND=dp), ALLOCATABLE, DIMENSION(:)        :: twiddle
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: gxy2
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: gz2, planes
   END TYPE pw_dct_z_type

   PUBLIC :: pw_dct_z_type, pw_dct_z_create, pw_dct_z_inv_laplace

CONTAINS

! **************************************************************************************************
!> \brief Set up the distribution and the tables.
!> \param dct_z ...
!> \param pw_grid ...
! **************************************************************************************************
   SUBROUTINE pw_dct_z_create(dct_z, pw_grid)
      TYPE(pw_dct_z_type), INTENT(OUT)                   :: dct_z
      TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid

      INTEGER                                            :: i, ip, ix, iy, k, my_columns, my_planes, &
                                                            np, nx, ny, nz
      REAL(KIND=dp), DIMENSION(2)                        :: gx, gy

      ! otherwise the Laplacian mixes derivatives in the plane and along z
      IF (ANY(ABS([pw_grid%dh(1:2, 3), pw_grid%dh(3, 1:2)]) > 1.0E-8_dp*ABS(pw_grid%dh(3, 3)))) THEN
         CPABORT("Neumann boundaries in z require cell vectors A and B in the xy plane and C along z.")
      END IF

      nx = pw_grid%npts(1)
      ny = pw_grid%npts(2)
      nz = pw_grid%npts(3)
      dct_z%nx = nx
      dct_z%ny = ny
      dct_z%nz = nz

      np = pw_grid%para%group%num_pe
      ALLOCATE (dct_z%x_first(0:np - 1), dct_z%x_count(0:np - 1), &
                dct_z%y_first(0:np - 1), dct_z%y_count(0:np - 1), &
                dct_z%k_first(0:np - 1), dct_z%k_count(0:np - 1))
      DO ip = 0, np - 1
         ASSOCIATE (bo => pw_grid%para%bo(:, :, ip, 1))
            dct_z%x_first(ip) = bo(1, 1)
            dct_z%x_count(ip) = MAX(0, bo(2, 1) - bo(1, 1) + 1)
            dct_z%y_first(ip) = bo(1, 2)
            dct_z%y_count(ip) = MAX(0, bo(2, 2) - bo(1, 2) + 1)
         END ASSOCIATE
         dct_z%k_first(ip) = (ip*nz)/np + 1
         dct_z%k_count(ip) = ((ip + 1)*nz)/np - (ip*nz)/np
      END DO

      ASSOCIATE (my_pos => pw_grid%para%group%mepos)
         my_columns = dct_z%x_count(my_pos)*dct_z%y_count(my_pos)
         my_planes = dct_z%k_count(my_pos)
      END ASSOCIATE
      ALLOCATE (dct_z%column_counts(np), dct_z%column_displs(np), &
                dct_z%plane_counts(np), dct_z%plane_displs(np))
      dct_z%column_counts(:) = my_columns*dct_z%k_count
      dct_z%column_displs(:) = my_columns*(dct_z%k_first - 1)
      dct_z%plane_counts(:) = my_planes*dct_z%x_count*dct_z%y_count
      dct_z%plane_displs(1) = 0
      DO ip = 2, np
         dct_z%plane_displs(ip) = dct_z%plane_displs(ip - 1) + dct_z%plane_counts(ip - 1)
      END DO
      IF (np > 1) ALLOCATE (dct_z%planes(SUM(dct_z%plane_counts)))

      ALLOCATE (dct_z%position(nz), dct_z%twiddle(0:nz/2))
      DO i = 1, nz
         IF (MOD(i, 2) == 1) THEN
            dct_z%position(i) = (i + 1)/2
         ELSE
            dct_z%position(i) = nz + 1 - i/2
         END IF
      END DO
      DO k = 0, nz/2
         dct_z%twiddle(k) = CMPLX(COS(0.5_dp*pi*k/nz), -SIN(0.5_dp*pi*k/nz), KIND=dp)
      END DO

      ALLOCATE (dct_z%gxy2(nx/2 + 1, ny), dct_z%gz2(nz))
      DO iy = 1, ny
         ! the frequencies above ny/2 are negative
         i = MODULO(iy - 1 + (ny - 1)/2, ny) - (ny - 1)/2
         gy(:) = twopi*REAL(i, KIND=dp)/ny*pw_grid%dh_inv(2, 1:2)
         DO ix = 1, nx/2 + 1
            gx(:) = twopi*REAL(ix - 1, KIND=dp)/nx*pw_grid%dh_inv(1, 1:2)
            dct_z%gxy2(ix, iy) = SUM((gx + gy)**2)
            ! the frequencies nx/2 and ny/2 have both signs: the average keeps the potential real
            IF (2*(ix - 1) == nx .OR. 2*i == ny) dct_z%gxy2(ix, iy) = SUM(gx**2 + gy**2)
         END DO
      END DO
      DO k = 1, nz
         dct_z%gz2(k) = (pi*(k - 1)/(nz*pw_grid%dh(3, 3)))**2
      END DO

   END SUBROUTINE pw_dct_z_create

! **************************************************************************************************
!> \brief v = (-Laplacian)^-1 rho. The average of rho is dropped and that of v is zero.
!> \param dct_z ...
!> \param rho ...
!> \param v ...
! **************************************************************************************************
   SUBROUTINE pw_dct_z_inv_laplace(dct_z, rho, v)
      TYPE(pw_dct_z_type), INTENT(INOUT)                 :: dct_z
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: v

      CHARACTER(LEN=*), PARAMETER :: routineN = 'pw_dct_z_inv_laplace'

      INTEGER                                            :: handle, my_columns, my_pos, np
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER   :: v_1d

      CALL timeset(routineN, handle)

      np = v%pw_grid%para%group%num_pe
      my_pos = v%pw_grid%para%group%mepos
      my_columns = dct_z%x_count(my_pos)*dct_z%y_count(my_pos)

      ! v holds the DCT coefficients of the local columns until the last step
      CALL dct_forward(dct_z, my_columns, rho%array, v%array)
      IF (np > 1) THEN
         v_1d(1:SIZE(v%array)) => v%array
         CALL v%pw_grid%para%group%alltoall(v_1d, dct_z%column_counts, dct_z%column_displs, &
                                            dct_z%planes, dct_z%plane_counts, dct_z%plane_displs)
         CALL solve_planes(dct_z, my_pos, dct_z%planes)
         CALL v%pw_grid%para%group%alltoall(dct_z%planes, dct_z%plane_counts, dct_z%plane_displs, &
                                            v_1d, dct_z%column_counts, dct_z%column_displs)
      ELSE
         CALL solve_planes(dct_z, my_pos, v%array)
      END IF
      CALL dct_backward(dct_z, my_columns, v%array)

      CALL timestop(handle)

   END SUBROUTINE pw_dct_z_inv_laplace

! **************************************************************************************************
!> \brief DCT-II of all local columns, without the factor of two that FFTW includes.
!> \param dct_z ...
!> \param n_columns ...
!> \param rho ...
!> \param coef ...
! **************************************************************************************************
   SUBROUTINE dct_forward(dct_z, n_columns, rho, coef)
      TYPE(pw_dct_z_type), INTENT(IN)                    :: dct_z
      INTEGER, INTENT(IN)                                :: n_columns
      REAL(KIND=dp), INTENT(IN)                          :: rho(n_columns, dct_z%nz)
      REAL(KIND=dp), INTENT(INOUT)                       :: coef(n_columns, dct_z%nz)

      COMPLEX(KIND=dp)                                   :: w
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: spectrum
      INTEGER                                            :: first, hi, i, j, k, lo, n_batch, nz
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: samples

      IF (n_columns == 0) RETURN
      nz = dct_z%nz
      CALL create_column_buffers(nz, n_batch, samples, spectrum)

      DO first = 0, n_columns - 1, n_batch
!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(dct_z, first, n_batch, n_columns, nz, rho, samples) PRIVATE(hi, i, j, k, lo)
         DO lo = 1, MIN(n_batch, n_columns - first), n_strip
            hi = MIN(lo + n_strip - 1, n_columns - first)
            DO i = 1, nz
               k = dct_z%position(i)
               DO j = lo, hi
                  samples(k, j) = rho(first + j, i)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO

         ! The last batch is transformed in full: every block then keeps the alignment of the plan.
         CALL fft_1d_r2c_local(nz, n_batch, .FALSE., .FALSE., SIZE(samples, 1), SIZE(spectrum, 1), &
                               samples, spectrum)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(coef, dct_z, first, n_batch, n_columns, nz, spectrum) PRIVATE(hi, j, k, lo, w)
         DO lo = 1, MIN(n_batch, n_columns - first), n_strip
            hi = MIN(lo + n_strip - 1, n_columns - first)
            DO j = lo, hi
               coef(first + j, 1) = REAL(spectrum(0, j), KIND=dp)
            END DO
            DO k = 1, nz/2
               DO j = lo, hi
                  w = dct_z%twiddle(k)*spectrum(k, j)
                  coef(first + j, nz - k + 1) = -AIMAG(w)
                  coef(first + j, k + 1) = REAL(w, KIND=dp)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO
      END DO

      CALL fft_deallocate(samples)
      CALL fft_deallocate(spectrum)

   END SUBROUTINE dct_forward

! **************************************************************************************************
!> \brief nz times the inverse of dct_forward, in place.
!> \param dct_z ...
!> \param n_columns ...
!> \param v DCT coefficients on input, potential on output
! **************************************************************************************************
   SUBROUTINE dct_backward(dct_z, n_columns, v)
      TYPE(pw_dct_z_type), INTENT(IN)                    :: dct_z
      INTEGER, INTENT(IN)                                :: n_columns
      REAL(KIND=dp), INTENT(INOUT)                       :: v(n_columns, dct_z%nz)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: spectrum
      INTEGER                                            :: first, hi, i, j, k, lo, n_batch, nz
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: samples

      IF (n_columns == 0) RETURN
      nz = dct_z%nz
      CALL create_column_buffers(nz, n_batch, samples, spectrum)

      DO first = 0, n_columns - 1, n_batch
!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(dct_z, first, n_batch, n_columns, nz, spectrum, v) PRIVATE(hi, j, k, lo)
         DO lo = 1, MIN(n_batch, n_columns - first), n_strip
            hi = MIN(lo + n_strip - 1, n_columns - first)
            DO j = lo, hi
               spectrum(0, j) = CMPLX(v(first + j, 1), 0.0_dp, KIND=dp)
            END DO
            DO k = 1, nz/2
               DO j = lo, hi
                  spectrum(k, j) = CONJG(dct_z%twiddle(k))* &
                                   CMPLX(v(first + j, k + 1), -v(first + j, nz - k + 1), KIND=dp)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO

         CALL fft_1d_c2r_local(nz, n_batch, .FALSE., .FALSE., SIZE(spectrum, 1), SIZE(samples, 1), &
                               spectrum, samples)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(dct_z, first, n_batch, n_columns, nz, samples, v) PRIVATE(hi, i, j, k, lo)
         DO lo = 1, MIN(n_batch, n_columns - first), n_strip
            hi = MIN(lo + n_strip - 1, n_columns - first)
            DO i = 1, nz
               k = dct_z%position(i)
               DO j = lo, hi
                  v(first + j, i) = samples(k, j)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO
      END DO

      CALL fft_deallocate(samples)
      CALL fft_deallocate(spectrum)

   END SUBROUTINE dct_backward

! **************************************************************************************************
!> \brief Allocate the buffers for one batch of columns.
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

      n_batch = columns_per_thread
!$    n_batch = columns_per_thread*omp_get_max_threads()
      NULLIFY (samples, spectrum)
      ! an even leading dimension keeps every column aligned to 16 bytes
      CALL fft_allocate(samples, [nz + MOD(nz, 2), n_batch])
      CALL fft_allocate(spectrum, [nz/2 + 1, n_batch])
      spectrum(0:nz/2, 1:n_batch) => spectrum
      ! columns past the end of the last batch are transformed as well
      samples(:, :) = 0.0_dp
      spectrum(:, :) = 0.0_dp

   END SUBROUTINE create_column_buffers

! **************************************************************************************************
!> \brief Divide by G^2 in the local planes of constant k.
!> \param dct_z ...
!> \param my_pos ...
!> \param planes the planes, one block of columns per rank
! **************************************************************************************************
   SUBROUTINE solve_planes(dct_z, my_pos, planes)
      TYPE(pw_dct_z_type), INTENT(IN)                    :: dct_z
      INTEGER, INTENT(IN)                                :: my_pos
      REAL(KIND=dp), INTENT(INOUT)                       :: planes(*)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_g
      INTEGER                                            :: first, ip, ix, iy, k, my_planes, &
                                                            n_batch, n_fft, n_plane, n_threads, &
                                                            nx, ny
      REAL(KIND=dp)                                      :: g2, gz2, norm
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: plane_r

      my_planes = dct_z%k_count(my_pos)
      IF (my_planes == 0) RETURN
      nx = dct_z%nx
      ny = dct_z%ny
      norm = 1.0_dp/(REAL(nx, KIND=dp)*REAL(ny, KIND=dp)*REAL(dct_z%nz, KIND=dp))

      n_threads = 1
!$    n_threads = omp_get_max_threads()
      ! Threads transform blocks of planes with the same plan, so that every block has to start at a
      ! multiple of 16 bytes: use blocks of two planes if a plane has an odd number of points.
      n_batch = MERGE(2*n_threads, MIN(n_threads, my_planes), MOD(nx*ny, 2) == 1)
      NULLIFY (plane_r, plane_g)
      CALL fft_allocate(plane_r, [nx, ny, n_batch])
      CALL fft_allocate(plane_g, [nx/2 + 1, ny, n_batch])
      plane_r(:, :, :) = 0.0_dp

      DO first = 0, my_planes - 1, n_batch
         n_plane = MIN(n_batch, my_planes - first)
         n_fft = MERGE(n_batch, n_plane, MOD(nx*ny, 2) == 1)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(dct_z, first, n_plane, plane_r, planes) PRIVATE(ip, k)
         DO k = 1, n_plane
            DO ip = 0, SIZE(dct_z%x_count) - 1
               CALL copy_block(dct_z, ip, first + k, planes, plane_r(:, :, k), to_plane=.TRUE.)
            END DO
         END DO
!$OMP END PARALLEL DO

         CALL fft_2d_r2c_local([nx, ny], n_fft, .FALSE., .FALSE., plane_r, plane_g)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(dct_z, first, my_pos, n_plane, norm, nx, ny, plane_g) &
!$OMP             PRIVATE(g2, gz2, ix, iy, k)
         DO k = 1, n_plane
            gz2 = dct_z%gz2(dct_z%k_first(my_pos) - 1 + first + k)
            DO iy = 1, ny
               DO ix = 1, nx/2 + 1
                  g2 = dct_z%gxy2(ix, iy) + gz2
                  plane_g(ix, iy, k) = plane_g(ix, iy, k)*MERGE(norm/MAX(g2, TINY(g2)), 0.0_dp, g2 > 0.0_dp)
               END DO
            END DO
         END DO
!$OMP END PARALLEL DO

         CALL fft_2d_c2r_local([nx, ny], n_fft, .FALSE., .FALSE., plane_g, plane_r)

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(STATIC) &
!$OMP             SHARED(dct_z, first, n_plane, plane_r, planes) PRIVATE(ip, k)
         DO k = 1, n_plane
            DO ip = 0, SIZE(dct_z%x_count) - 1
               CALL copy_block(dct_z, ip, first + k, planes, plane_r(:, :, k), to_plane=.FALSE.)
            END DO
         END DO
!$OMP END PARALLEL DO
      END DO

      CALL fft_deallocate(plane_r)
      CALL fft_deallocate(plane_g)

   END SUBROUTINE solve_planes

! **************************************************************************************************
!> \brief Copy the points that belong to the columns of one rank between its block and the plane.
!> \param dct_z ...
!> \param ip rank
!> \param k local index of the plane
!> \param planes ...
!> \param plane ...
!> \param to_plane ...
! **************************************************************************************************
   PURE SUBROUTINE copy_block(dct_z, ip, k, planes, plane, to_plane)
      TYPE(pw_dct_z_type), INTENT(IN)                    :: dct_z
      INTEGER, INTENT(IN)                                :: ip, k
      REAL(KIND=dp), INTENT(INOUT)                       :: planes(*), plane(dct_z%nx, dct_z%ny)
      LOGICAL, INTENT(IN)                                :: to_plane

      INTEGER                                            :: iy, nx_block, ny_block, offset, x0, y0

      nx_block = dct_z%x_count(ip)
      ny_block = dct_z%y_count(ip)
      x0 = dct_z%x_first(ip) - 1
      y0 = dct_z%y_first(ip) - 1
      offset = dct_z%plane_displs(ip + 1) + (k - 1)*nx_block*ny_block
      DO iy = 1, ny_block
         IF (to_plane) THEN
            plane(x0 + 1:x0 + nx_block, y0 + iy) = planes(offset + 1:offset + nx_block)
         ELSE
            planes(offset + 1:offset + nx_block) = plane(x0 + 1:x0 + nx_block, y0 + iy)
         END IF
         offset = offset + nx_block
      END DO

   END SUBROUTINE copy_block

END MODULE pw_dct_z
