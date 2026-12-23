!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Becke partitioning of a regular grid. Atom i has the cell function
!>           P_i = PROD_j s(nu_ij), nu = mu + a_ij*(1 - mu**2), mu = (d_i - d_j)/R_ij
!>        within its cutoff, d_i is its distance from the grid point. An atom beyond its cutoff
!>        has no cell of its own but still limits the cells of the others.
!>
!>        The points are handled in strips along X, so that all loops over points vectorize.
! **************************************************************************************************
MODULE qs_cdft_becke
   USE cell_types,                      ONLY: cell_type,&
                                              pbc
   USE kinds,                           ONLY: dp
   USE particle_types,                  ONLY: particle_type
   USE pw_grid_types,                   ONLY: pw_grid_type
   USE qs_cdft_types,                   ONLY: becke_constraint_type
   USE util,                            ONLY: sort
#include "./base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'qs_cdft_becke'

   ! number of points in a strip
   INTEGER, PARAMETER, PUBLIC           :: nstrip = 8
   ! the weights are zero where the sum of the cell functions is smaller
   REAL(KIND=dp), PARAMETER             :: eps_sum = 1.0E-6_dp
   ! a cell function is zero as soon as the product falls below this value
   REAL(KIND=dp), PARAMETER             :: eps_cell = 1.0E-25_dp
   ! points at the cutoff distance belong to the cell, whatever the rounding
   REAL(KIND=dp), PARAMETER             :: eps_cutoff = 1.0E-10_dp

   PUBLIC :: becke_partition_type, becke_strip_type, becke_partition_create, becke_strip_create, &
             becke_strip_cells, becke_strip_weight, becke_strip_gradient

! **************************************************************************************************
!> \brief Atoms that divide the space
!> \param atoms atoms whose weights are needed
!> \param neighbor all other atoms, sorted by the distance: the first ones reject most points
!> \param cutoff the cell functions are zero beyond this distance
!> \param r positions
!> \param a size adjustment for each neighbor
!> \param r_inv inverse distance of each neighbor
!> \param vec_ij unit vector from each neighbor to the atom
!> \param cell ...
!> \param pw_grid ...
!> \param cavity if associated, the weights are zero where it is smaller than eps_cavity
!> \param eps_cavity ...
! **************************************************************************************************
   TYPE becke_partition_type
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: atoms
      INTEGER, ALLOCATABLE, DIMENSION(:, :)              :: neighbor
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: cutoff
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: r, a, r_inv
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: vec_ij
      TYPE(cell_type), POINTER                           :: cell => NULL()
      TYPE(pw_grid_type), POINTER                        :: pw_grid => NULL()
      REAL(KIND=dp), DIMENSION(:, :, :), POINTER         :: cavity => NULL()
      REAL(KIND=dp)                                      :: eps_cavity = 0.0_dp
   END TYPE becke_partition_type

! **************************************************************************************************
!> \brief Cell functions on a strip of points
!> \param empty all weights are zero
!> \param sum_inv inverse sum of the cell functions, zero where the weights are zero
!> \param p cell functions (point, atom)
!> \param dist distances of the atoms
!> \param vec vectors to the atoms (point, direction, atom)
! **************************************************************************************************
   TYPE becke_strip_type
      LOGICAL                                            :: empty = .TRUE.
      REAL(KIND=dp), DIMENSION(nstrip)                   :: sum_inv = 0.0_dp
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: p, dist
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: vec
   END TYPE becke_strip_type

CONTAINS

! **************************************************************************************************
!> \brief Collect the data of the atoms
!> \param becke ...
!> \param becke_control cutoffs and size adjustment
!> \param atoms atoms whose weights are needed
!> \param particle_set ...
!> \param cell ...
!> \param pw_grid ...
! **************************************************************************************************
   SUBROUTINE becke_partition_create(becke, becke_control, atoms, particle_set, cell, pw_grid)
      TYPE(becke_partition_type), INTENT(OUT)            :: becke
      TYPE(becke_constraint_type), INTENT(IN)            :: becke_control
      INTEGER, DIMENSION(:), INTENT(IN)                  :: atoms
      TYPE(particle_type), DIMENSION(:), INTENT(IN)      :: particle_set
      TYPE(cell_type), POINTER                           :: cell
      TYPE(pw_grid_type), POINTER                        :: pw_grid

      INTEGER                                            :: iatom, j, jatom, natom
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: order
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: dist
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: vec

      natom = SIZE(particle_set)
      becke%cell => cell
      becke%pw_grid => pw_grid
      becke%eps_cavity = becke_control%eps_cavity
      ALLOCATE (becke%atoms(SIZE(atoms)), becke%cutoff(natom), becke%r(3, natom))
      becke%atoms(:) = atoms
      becke%cutoff(:) = becke_control%cutoffs + eps_cutoff
      DO iatom = 1, natom
         becke%r(:, iatom) = pbc(particle_set(iatom)%r, cell, positive_range=.TRUE.)
      END DO

      ALLOCATE (becke%neighbor(natom - 1, natom), becke%a(natom - 1, natom), &
                becke%r_inv(natom - 1, natom), becke%vec_ij(3, natom - 1, natom))
      ALLOCATE (dist(natom), order(natom), vec(3, natom))
      becke%a = 0.0_dp
      DO iatom = 1, natom
         DO jatom = 1, natom
            vec(:, jatom) = pbc(becke%r(:, jatom), becke%r(:, iatom), cell)
            dist(jatom) = NORM2(vec(:, jatom))
         END DO
         dist(iatom) = -1.0_dp ! comes first
         CALL sort(dist, natom, order)
         becke%neighbor(:, iatom) = order(2:)
         becke%r_inv(:, iatom) = 1.0_dp/dist(2:)
         DO j = 1, natom - 1
            becke%vec_ij(:, j, iatom) = vec(:, order(j + 1))/dist(j + 1)
            IF (becke_control%adjust) becke%a(j, iatom) = becke_control%aij(iatom, order(j + 1))
         END DO
      END DO

   END SUBROUTINE becke_partition_create

! **************************************************************************************************
!> \brief ...
!> \param strip ...
!> \param becke ...
! **************************************************************************************************
   SUBROUTINE becke_strip_create(strip, becke)
      TYPE(becke_strip_type), INTENT(OUT)                :: strip
      TYPE(becke_partition_type), INTENT(IN)             :: becke

      INTEGER                                            :: natom

      natom = SIZE(becke%cutoff)
      ALLOCATE (strip%p(nstrip, natom), strip%dist(nstrip, natom), strip%vec(nstrip, 3, natom))

   END SUBROUTINE becke_strip_create

! **************************************************************************************************
!> \brief Calculate the cell functions of all atoms
!> \param strip ...
!> \param becke ...
!> \param first grid indices of the first point
!> \param n number of points of the strip that are on the grid
! **************************************************************************************************
   SUBROUTINE becke_strip_cells(strip, becke, first, n)
      TYPE(becke_strip_type), INTENT(INOUT)              :: strip
      TYPE(becke_partition_type), INTENT(IN)             :: becke
      INTEGER, DIMENSION(3), INTENT(IN)                  :: first
      INTEGER, INTENT(IN)                                :: n

      INTEGER                                            :: i, iatom, j, jatom
      LOGICAL, DIMENSION(n)                              :: outside
      REAL(KIND=dp)                                      :: a, mu, p_max, r_inv, y
      REAL(KIND=dp), DIMENSION(3)                        :: r

      strip%empty = .TRUE.
      outside = .FALSE.
      IF (ASSOCIATED(becke%cavity)) THEN
         outside(:) = becke%cavity(first(1):first(1) + n - 1, first(2), first(3)) < becke%eps_cavity
         IF (ALL(outside)) RETURN
      END IF

      r(:) = MATMUL(becke%pw_grid%dh, REAL(first - becke%pw_grid%bounds(1, :), dp))
      DO i = 1, SIZE(becke%atoms)
         iatom = becke%atoms(i)
         CALL strip_distances(strip%vec(:, :, iatom), strip%dist(:, iatom), becke, iatom, r)
         IF (ANY(strip%dist(:, iatom) <= becke%cutoff(iatom))) strip%empty = .FALSE.
      END DO
      ! all weights are zero beyond the cutoffs of the needed atoms
      IF (strip%empty) RETURN

      DO iatom = 1, SIZE(becke%cutoff)
         IF (ANY(becke%atoms == iatom)) CYCLE
         CALL strip_distances(strip%vec(:, :, iatom), strip%dist(:, iatom), becke, iatom, r)
      END DO

      strip%sum_inv = 0.0_dp

      DO iatom = 1, SIZE(becke%cutoff)
         strip%p(:, iatom) = MERGE(1.0_dp, 0.0_dp, strip%dist(:, iatom) <= becke%cutoff(iatom))
         p_max = MAXVAL(strip%p(:, iatom))
         DO j = 1, SIZE(becke%neighbor, 1)
            IF (p_max < eps_cell) EXIT
            jatom = becke%neighbor(j, iatom)
            a = becke%a(j, iatom)
            r_inv = becke%r_inv(j, iatom)
            p_max = 0.0_dp
!$OMP SIMD PRIVATE(mu, y) REDUCTION(MAX:p_max)
            DO i = 1, nstrip
               mu = (strip%dist(i, iatom) - strip%dist(i, jatom))*r_inv
               ! y = 1 - nu, one step 3/2*nu - 1/2*nu**3 becomes y**2*(3 - y)/2, finally s = y/2
               y = 1.0_dp - mu - a*(1.0_dp - mu*mu)
               y = 0.5_dp*y*y*(3.0_dp - y)
               y = 0.5_dp*y*y*(3.0_dp - y)
               y = 0.5_dp*y*y*(3.0_dp - y)
               strip%p(i, iatom) = strip%p(i, iatom)*0.5_dp*y
               p_max = MAX(p_max, strip%p(i, iatom))
            END DO
         END DO
         IF (p_max < eps_cell) strip%p(:, iatom) = 0.0_dp
         strip%sum_inv(:) = strip%sum_inv + strip%p(:, iatom)
      END DO

      WHERE (strip%sum_inv > eps_sum)
         strip%sum_inv = 1.0_dp/strip%sum_inv
      ELSE WHERE
         strip%sum_inv = 0.0_dp
      END WHERE
      WHERE (outside) strip%sum_inv(1:n) = 0.0_dp

   END SUBROUTINE becke_strip_cells

! **************************************************************************************************
!> \brief Vectors from the points of a strip to the nearest image of an atom
!> \param vec ...
!> \param dist ...
!> \param becke ...
!> \param iatom ...
!> \param r first point
! **************************************************************************************************
   SUBROUTINE strip_distances(vec, dist, becke, iatom, r)
      REAL(KIND=dp), DIMENSION(nstrip, 3), INTENT(OUT)   :: vec
      REAL(KIND=dp), DIMENSION(nstrip), INTENT(OUT)      :: dist
      TYPE(becke_partition_type), INTENT(IN)             :: becke
      INTEGER, INTENT(IN)                                :: iatom
      REAL(KIND=dp), DIMENSION(3), INTENT(IN)            :: r

      INTEGER                                            :: i
      REAL(KIND=dp), DIMENSION(3)                        :: dr, dvec, first, last

      ! The points next to one image form a convex region, so the image is the same for the whole
      ! strip if it is the same for the first and the last point
      dr(:) = becke%pw_grid%dh(:, 1)
      dvec(:) = REAL(nstrip - 1, dp)*dr
      first(:) = pbc(r, becke%r(:, iatom), becke%cell)
      last(:) = pbc(r + dvec, becke%r(:, iatom), becke%cell)
      IF (ALL(ABS(first - last - dvec) < 1.0E-6_dp)) THEN
!$OMP SIMD
         DO i = 1, nstrip
            vec(i, 1) = first(1) - REAL(i - 1, dp)*dr(1)
            vec(i, 2) = first(2) - REAL(i - 1, dp)*dr(2)
            vec(i, 3) = first(3) - REAL(i - 1, dp)*dr(3)
         END DO
      ELSE
         DO i = 1, nstrip
            vec(i, :) = pbc(r + REAL(i - 1, dp)*dr, becke%r(:, iatom), becke%cell)
         END DO
      END IF
!$OMP SIMD
      DO i = 1, nstrip
         dist(i) = SQRT(vec(i, 1)**2 + vec(i, 2)**2 + vec(i, 3)**2)
      END DO

   END SUBROUTINE strip_distances

! **************************************************************************************************
!> \brief Weight SUM_i c_i*P_i/SUM_i P_i of a group of atoms
!> \param strip ...
!> \param atoms ...
!> \param coeff ...
!> \return ...
! **************************************************************************************************
   PURE FUNCTION becke_strip_weight(strip, atoms, coeff) RESULT(weight)
      TYPE(becke_strip_type), INTENT(IN)                 :: strip
      INTEGER, DIMENSION(:), INTENT(IN)                  :: atoms
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: coeff
      REAL(KIND=dp), DIMENSION(nstrip)                   :: weight

      INTEGER                                            :: i

      weight = 0.0_dp
      DO i = 1, SIZE(atoms)
         weight(:) = weight + coeff(i)*strip%p(:, atoms(i))
      END DO
      weight(:) = weight*strip%sum_inv

   END FUNCTION becke_strip_weight

! **************************************************************************************************
!> \brief Add the derivative of a function of the cell functions with respect to the atoms
!> \param strip cell functions of the strip
!> \param becke ...
!> \param dcell derivative of the function with respect to the cell functions (point, atom)
!> \param gradient ...
! **************************************************************************************************
   SUBROUTINE becke_strip_gradient(strip, becke, dcell, gradient)
      TYPE(becke_strip_type), INTENT(IN)                 :: strip
      TYPE(becke_partition_type), INTENT(IN)             :: becke
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: dcell
      REAL(KIND=dp), DIMENSION(:, :), INTENT(INOUT)      :: gradient

      INTEGER                                            :: i, iatom, idir, j, jatom
      REAL(KIND=dp)                                      :: a, df, df_mu, mu, r_inv, y0, y1, y2, y3
      REAL(KIND=dp), DIMENSION(nstrip)                   :: q
      REAL(KIND=dp), DIMENSION(nstrip, SIZE(strip%p, 2)) :: dd

      ! dd is the derivative with respect to the distances of the atoms
      dd = 0.0_dp
      DO iatom = 1, SIZE(strip%p, 2)
         q(:) = dcell(:, iatom)*strip%p(:, iatom)
         IF (ALL(q == 0.0_dp)) CYCLE
         DO j = 1, SIZE(becke%neighbor, 1)
            jatom = becke%neighbor(j, iatom)
            a = becke%a(j, iatom)
            r_inv = becke%r_inv(j, iatom)
            df_mu = 0.0_dp
!$OMP SIMD PRIVATE(df, mu, y0, y1, y2, y3) REDUCTION(+:df_mu)
            DO i = 1, nstrip
               mu = (strip%dist(i, iatom) - strip%dist(i, jatom))*r_inv
               y0 = 1.0_dp - mu - a*(1.0_dp - mu*mu)
               y1 = 0.5_dp*y0*y0*(3.0_dp - y0)
               y2 = 0.5_dp*y1*y1*(3.0_dp - y1)
               y3 = 0.5_dp*y2*y2*(3.0_dp - y2)
               ! P_i*(ds/dmu)/s, s is not smaller than P_i
               df = -q(i)*3.375_dp*y0*(2.0_dp - y0)*y1*(2.0_dp - y1)*y2*(2.0_dp - y2)/ &
                    MAX(y3, eps_cell)*(1.0_dp - 2.0_dp*a*mu)*r_inv
               dd(i, iatom) = dd(i, iatom) + df
               dd(i, jatom) = dd(i, jatom) - df
               df_mu = df_mu + df*mu
            END DO
            ! derivative with respect to the distance between the atoms
            gradient(:, iatom) = gradient(:, iatom) - df_mu*becke%vec_ij(:, j, iatom)
            gradient(:, jatom) = gradient(:, jatom) + df_mu*becke%vec_ij(:, j, iatom)
         END DO
      END DO
      DO iatom = 1, SIZE(strip%p, 2)
         DO idir = 1, 3
            gradient(idir, iatom) = gradient(idir, iatom) + &
                                    SUM(dd(:, iatom)*strip%vec(:, idir, iatom)/ &
                                        MAX(strip%dist(:, iatom), EPSILON(1.0_dp)))
         END DO
      END DO

   END SUBROUTINE becke_strip_gradient

END MODULE qs_cdft_becke
