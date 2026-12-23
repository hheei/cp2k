!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Calculate Hirshfeld charges and related functions
!> \par History
!>      11.2014 created [JGH]
!> \author JGH
! **************************************************************************************************
MODULE hirshfeld_methods
   USE ao_util,                         ONLY: exp_radius
   USE atom_kind_orbitals,              ONLY: calculate_atomic_density
   USE atomic_kind_types,               ONLY: atomic_kind_type,&
                                              get_atomic_kind
   USE cell_types,                      ONLY: cell_type,&
                                              pbc
   USE cp_control_types,                ONLY: dft_control_type
   USE cp_result_methods,               ONLY: cp_results_erase,&
                                              put_results
   USE cp_result_types,                 ONLY: cp_result_type
   USE cp_units,                        ONLY: cp_unit_to_cp2k
   USE grid_api,                        ONLY: GRID_FUNC_AB,&
                                              collocate_pgf_product,&
                                              integrate_pgf_product
   USE hirshfeld_types,                 ONLY: get_hirshfeld_info,&
                                              hirshfeld_type,&
                                              set_hirshfeld_info
   USE input_constants,                 ONLY: radius_covalent,&
                                              radius_default,&
                                              radius_single,&
                                              radius_user,&
                                              radius_vdw,&
                                              shape_function_density,&
                                              shape_function_gaussian
   USE kinds,                           ONLY: default_string_length,&
                                              dp
   USE mathconstants,                   ONLY: pi
   USE message_passing,                 ONLY: mp_para_env_type
   USE particle_types,                  ONLY: particle_type
   USE periodic_table,                  ONLY: get_ptable_info
   USE pw_env_types,                    ONLY: pw_env_get,&
                                              pw_env_type
   USE pw_methods,                      ONLY: pw_integrate_function,&
                                              pw_zero
   USE pw_pool_types,                   ONLY: pw_pool_type
   USE pw_types,                        ONLY: pw_r3d_rs_type
   USE qs_environment_types,            ONLY: get_qs_env,&
                                              qs_environment_type
   USE qs_kind_types,                   ONLY: get_qs_kind,&
                                              qs_kind_type
   USE qs_rho_types,                    ONLY: qs_rho_get,&
                                              qs_rho_type
   USE realspace_grid_types,            ONLY: realspace_grid_desc_type,&
                                              realspace_grid_type
   USE util,                            ONLY: get_limit

!$ USE OMP_LIB, ONLY: omp_get_max_threads
#include "./base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'hirshfeld_methods'

   PUBLIC :: create_shape_function, comp_hirshfeld_charges, &
             comp_hirshfeld_i_charges, write_hirshfeld_charges, &
             save_hirshfeld_charges, calculate_hirshfeld_normalization, &
             promolecule_density, hirshfeld_integration, hfun_scale

! **************************************************************************************************
!> \brief One term of the promolecule density
!> \param atom the atom it belongs to
!> \param r center
!> \param zeta exponent
!> \param coef height, including the charge of the atom
!> \param radius cutoff radius
! **************************************************************************************************
   TYPE gaussian_type
      INTEGER                                            :: atom = 0
      REAL(KIND=dp), DIMENSION(3)                        :: r = 0.0_dp
      REAL(KIND=dp)                                      :: zeta = 0.0_dp, coef = 0.0_dp, radius = 0.0_dp
   END TYPE gaussian_type

! **************************************************************************************************

CONTAINS

! **************************************************************************************************
!> \brief ...
!> \param charges ...
!> \param hirshfeld_env ...
!> \param particle_set ...
!> \param qs_kind_set ...
!> \param unit_nr ...
! **************************************************************************************************
   SUBROUTINE write_hirshfeld_charges(charges, hirshfeld_env, particle_set, &
                                      qs_kind_set, unit_nr)
      REAL(KIND=dp), DIMENSION(:, :), INTENT(INOUT)      :: charges
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(qs_kind_type), DIMENSION(:), POINTER          :: qs_kind_set
      INTEGER, INTENT(IN)                                :: unit_nr

      CHARACTER(LEN=2)                                   :: element_symbol
      INTEGER                                            :: iatom, ikind, natom, nspin
      REAL(KIND=dp)                                      :: refc, tc1, zeff

      natom = SIZE(charges, 1)
      nspin = SIZE(charges, 2)
      WRITE (unit_nr, '(/,T2,A)') '!-----------------------------------------------------------------------------!'
      WRITE (UNIT=unit_nr, FMT="(T28,A)") "Hirshfeld Charges"
      IF (nspin == 1) THEN
         WRITE (UNIT=unit_nr, FMT="(/,T3,A,A)") &
            "#Atom  Element  Kind ", " Ref Charge     Population                    Net charge"
      ELSE
         WRITE (UNIT=unit_nr, FMT="(/,T3,A,A)") &
            "#Atom  Element  Kind ", " Ref Charge     Population       Spin moment  Net charge"
      END IF
      tc1 = 0.0_dp
      DO iatom = 1, natom
         CALL get_atomic_kind(atomic_kind=particle_set(iatom)%atomic_kind, &
                              element_symbol=element_symbol, kind_number=ikind)
         refc = hirshfeld_env%charges(iatom)
         CALL get_qs_kind(qs_kind_set(ikind), zeff=zeff)
         IF (nspin == 1) THEN
            WRITE (UNIT=unit_nr, FMT="(i7,T15,A2,T20,i3,T27,F8.3,T42,F8.3,T72,F8.3)") &
               iatom, element_symbol, ikind, refc, charges(iatom, 1), zeff - charges(iatom, 1)
         ELSE
            WRITE (UNIT=unit_nr, FMT="(i7,T15,A2,T20,i3,T27,F8.3,T36,2F8.3,T61,F8.3,T72,F8.3)") &
               iatom, element_symbol, ikind, refc, charges(iatom, 1), charges(iatom, 2), &
               charges(iatom, 1) - charges(iatom, 2), zeff - SUM(charges(iatom, :))
         END IF
         tc1 = tc1 + (zeff - SUM(charges(iatom, :)))
      END DO
      WRITE (UNIT=unit_nr, FMT="(/,T3,A,T72,F8.3)") "Total Charge ", tc1
      WRITE (unit_nr, '(T2,A)') '!-----------------------------------------------------------------------------!'

   END SUBROUTINE write_hirshfeld_charges

! **************************************************************************************************
!> \brief saves the Hirshfeld charges to the results structure
!> \param charges the calculated Hirshfeld charges
!> \param particle_set the particle set
!> \param qs_kind_set the kind set
!> \param qs_env the environment
! **************************************************************************************************
   SUBROUTINE save_hirshfeld_charges(charges, particle_set, qs_kind_set, qs_env)
      REAL(KIND=dp), DIMENSION(:, :), INTENT(INOUT)      :: charges
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(qs_kind_type), DIMENSION(:), POINTER          :: qs_kind_set
      TYPE(qs_environment_type), POINTER                 :: qs_env

      CHARACTER(LEN=default_string_length)               :: description
      INTEGER                                            :: iatom, ikind, natom
      REAL(KIND=dp)                                      :: zeff
      REAL(KIND=dp), DIMENSION(:), POINTER               :: charges_save
      TYPE(cp_result_type), POINTER                      :: results

      NULLIFY (results)
      CALL get_qs_env(qs_env, results=results)

      natom = SIZE(charges, 1)
      ALLOCATE (charges_save(natom))

      DO iatom = 1, natom
         CALL get_atomic_kind(atomic_kind=particle_set(iatom)%atomic_kind, &
                              kind_number=ikind)
         CALL get_qs_kind(qs_kind_set(ikind), zeff=zeff)
         charges_save(iatom) = zeff - SUM(charges(iatom, :))
      END DO

      ! Store charges in results
      description = "[HIRSHFELD-CHARGES]"
      CALL cp_results_erase(results=results, description=description)
      CALL put_results(results=results, description=description, &
                       values=charges_save)

      DEALLOCATE (charges_save)

   END SUBROUTINE save_hirshfeld_charges

! **************************************************************************************************
!> \brief creates kind specific shape functions for Hirshfeld charges
!> \param hirshfeld_env the env that holds information about Hirshfeld
!> \param qs_kind_set the qs_kind_set
!> \param atomic_kind_set the atomic_kind_set
!> \param radius optional radius parameter to use for all atomic kinds
!> \param radii_list optional list of radii to use for different atomic kinds
! **************************************************************************************************
   SUBROUTINE create_shape_function(hirshfeld_env, qs_kind_set, atomic_kind_set, radius, radii_list)
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(qs_kind_type), DIMENSION(:), POINTER          :: qs_kind_set
      TYPE(atomic_kind_type), DIMENSION(:), POINTER      :: atomic_kind_set
      REAL(KIND=dp), OPTIONAL                            :: radius
      REAL(KIND=dp), DIMENSION(:), OPTIONAL, POINTER     :: radii_list

      INTEGER, PARAMETER                                 :: ngto = 8

      CHARACTER(LEN=2)                                   :: esym
      INTEGER                                            :: ikind, nkind
      LOGICAL                                            :: found
      REAL(KIND=dp)                                      :: al, rco, zeff
      REAL(KIND=dp), DIMENSION(ngto, 2)                  :: ppdens
      TYPE(atomic_kind_type), POINTER                    :: atomic_kind
      TYPE(qs_kind_type), POINTER                        :: qs_kind

      CPASSERT(ASSOCIATED(hirshfeld_env))

      nkind = SIZE(qs_kind_set)
      ALLOCATE (hirshfeld_env%kind_shape_fn(nkind))

      SELECT CASE (hirshfeld_env%shape_function_type)
      CASE (shape_function_gaussian)
         DO ikind = 1, nkind
            hirshfeld_env%kind_shape_fn(ikind)%numexp = 1
            ALLOCATE (hirshfeld_env%kind_shape_fn(ikind)%zet(1))
            ALLOCATE (hirshfeld_env%kind_shape_fn(ikind)%coef(1))
            CALL get_qs_kind(qs_kind_set(ikind), element_symbol=esym)
            rco = 2.0_dp
            SELECT CASE (hirshfeld_env%radius_type)
            CASE (radius_default)
               CALL get_ptable_info(symbol=esym, covalent_radius=rco, found=found)
               rco = MAX(rco, 1.0_dp)
            CASE (radius_user)
               CPASSERT(PRESENT(radii_list))
               CPASSERT(ASSOCIATED(radii_list))
               CPASSERT(SIZE(radii_list) == nkind)
               ! Note we assume that radii_list is correctly ordered
               rco = radii_list(ikind)
            CASE (radius_vdw)
               CALL get_ptable_info(symbol=esym, vdw_radius=rco, found=found)
               IF (.NOT. found) THEN
                  rco = MAX(rco, 1.0_dp)
               ELSE
                  IF (hirshfeld_env%use_bohr) THEN
                     rco = cp_unit_to_cp2k(rco, "angstrom")
                  END IF
               END IF
            CASE (radius_covalent)
               CALL get_ptable_info(symbol=esym, covalent_radius=rco, found=found)
               IF (.NOT. found) THEN
                  rco = MAX(rco, 1.0_dp)
               ELSE
                  IF (hirshfeld_env%use_bohr) THEN
                     rco = cp_unit_to_cp2k(rco, "angstrom")
                  END IF
               END IF
            CASE (radius_single)
               CPASSERT(PRESENT(radius))
               rco = radius
            END SELECT
            al = 0.5_dp/rco**2
            hirshfeld_env%kind_shape_fn(ikind)%zet(1) = al
            hirshfeld_env%kind_shape_fn(ikind)%coef(1) = (al/pi)**1.5_dp
         END DO
      CASE (shape_function_density)
         ! calculate atomic density
         DO ikind = 1, nkind
            atomic_kind => atomic_kind_set(ikind)
            qs_kind => qs_kind_set(ikind)
            CALL calculate_atomic_density(ppdens(:, :), atomic_kind, qs_kind, ngto, &
                                          confine=.FALSE.)
            hirshfeld_env%kind_shape_fn(ikind)%numexp = ngto
            ALLOCATE (hirshfeld_env%kind_shape_fn(ikind)%zet(ngto))
            ALLOCATE (hirshfeld_env%kind_shape_fn(ikind)%coef(ngto))
            hirshfeld_env%kind_shape_fn(ikind)%zet(:) = ppdens(:, 1)
            CALL get_qs_kind(qs_kind, zeff=zeff)
            hirshfeld_env%kind_shape_fn(ikind)%coef(:) = ppdens(:, 2)/zeff
         END DO

      CASE DEFAULT
         CPABORT("Unknown shape function")
      END SELECT

   END SUBROUTINE create_shape_function

! **************************************************************************************************
!> \brief ...
!> \param qs_env ...
!> \param hirshfeld_env ...
!> \param charges ...
! **************************************************************************************************
   SUBROUTINE comp_hirshfeld_charges(qs_env, hirshfeld_env, charges)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      REAL(KIND=dp), DIMENSION(:, :), INTENT(INOUT)      :: charges

      INTEGER                                            :: is
      LOGICAL                                            :: rho_r_valid
      REAL(KIND=dp)                                      :: tnfun
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type)                               :: rhonorm
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(qs_rho_type), POINTER                         :: rho

      NULLIFY (rho_r)
      ! normalization function on grid
      CALL calculate_hirshfeld_normalization(qs_env, hirshfeld_env)
      ! check normalization
      tnfun = pw_integrate_function(hirshfeld_env%fnorm)
      tnfun = ABS(tnfun - SUM(hirshfeld_env%charges))
      !
      CALL get_qs_env(qs_env=qs_env, pw_env=pw_env, rho=rho)
      CALL qs_rho_get(rho, rho_r=rho_r, rho_r_valid=rho_r_valid)
      CALL pw_env_get(pw_env=pw_env, auxbas_pw_pool=auxbas_pw_pool)
      CALL auxbas_pw_pool%create_pw(rhonorm)
      ! loop over spins
      DO is = 1, SIZE(rho_r)
         IF (rho_r_valid) THEN
            CALL hfun_scale(rhonorm, rho_r(is), hirshfeld_env%fnorm, 1.0e-12_dp)
         ELSE
            CPABORT("We need rho in real space")
         END IF
         CALL hirshfeld_integration(qs_env, hirshfeld_env, rhonorm, charges(:, is))
      END DO
      CALL auxbas_pw_pool%give_back_pw(rhonorm)

   END SUBROUTINE comp_hirshfeld_charges

! **************************************************************************************************
!> \brief Calculate fout = fun1/fun2
!> \param fout ...
!> \param fun1 ...
!> \param fun2 ...
!> \param small fout is zero where fun2 is not larger than this
! **************************************************************************************************
   SUBROUTINE hfun_scale(fout, fun1, fun2, small)
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: fout
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: fun1, fun2
      REAL(KIND=dp), INTENT(IN)                          :: small

      INTEGER                                            :: k

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(fout, fun1, fun2, small)
      DO k = LBOUND(fout%array, 3), UBOUND(fout%array, 3)
         WHERE (fun2%array(:, :, k) > small)
            fout%array(:, :, k) = fun1%array(:, :, k)/fun2%array(:, :, k)
         ELSE WHERE
            fout%array(:, :, k) = 0.0_dp
         END WHERE
      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE hfun_scale

! **************************************************************************************************
!> \brief ...
!> \param qs_env ...
!> \param hirshfeld_env ...
!> \param charges ...
!> \param ounit ...
! **************************************************************************************************
   SUBROUTINE comp_hirshfeld_i_charges(qs_env, hirshfeld_env, charges, ounit)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      REAL(KIND=dp), DIMENSION(:, :), INTENT(INOUT)      :: charges
      INTEGER, INTENT(IN)                                :: ounit

      INTEGER, PARAMETER                                 :: maxloop = 100
      REAL(KIND=dp), PARAMETER                           :: maxres = 1.0e-2_dp

      CHARACTER(LEN=3)                                   :: yesno
      INTEGER                                            :: iat, iloop, is, natom
      LOGICAL                                            :: rho_r_valid
      REAL(KIND=dp)                                      :: res, tnfun
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type)                               :: rhonorm
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(qs_rho_type), POINTER                         :: rho

      NULLIFY (rho_r)

      natom = SIZE(charges, 1)

      IF (ounit > 0) WRITE (ounit, "(/,T2,A)") "Hirshfeld charge iterations: Residuals ..."
      !
      CALL get_qs_env(qs_env=qs_env, pw_env=pw_env, rho=rho)
      CALL qs_rho_get(rho, rho_r=rho_r, rho_r_valid=rho_r_valid)
      CALL pw_env_get(pw_env=pw_env, auxbas_pw_pool=auxbas_pw_pool)
      CALL auxbas_pw_pool%create_pw(rhonorm)
      !
      DO iloop = 1, maxloop

         ! normalization function on grid
         CALL calculate_hirshfeld_normalization(qs_env, hirshfeld_env)
         ! check normalization
         tnfun = pw_integrate_function(hirshfeld_env%fnorm)
         tnfun = ABS(tnfun - SUM(hirshfeld_env%charges))
         ! loop over spins
         DO is = 1, SIZE(rho_r)
            IF (rho_r_valid) THEN
               CALL hfun_scale(rhonorm, rho_r(is), hirshfeld_env%fnorm, 1.0e-12_dp)
            ELSE
               CPABORT("We need rho in real space")
            END IF
            CALL hirshfeld_integration(qs_env, hirshfeld_env, rhonorm, charges(:, is))
         END DO
         ! residual
         res = 0.0_dp
         DO iat = 1, natom
            res = res + (SUM(charges(iat, :)) - hirshfeld_env%charges(iat))**2
         END DO
         res = SQRT(res/REAL(natom, KIND=dp))
         IF (ounit > 0) THEN
            yesno = "NO "
            IF (MOD(iloop, 10) == 0) yesno = "YES"
            WRITE (ounit, FMT="(F8.3)", ADVANCE=yesno) res
         END IF
         ! update
         DO iat = 1, natom
            hirshfeld_env%charges(iat) = SUM(charges(iat, :))
         END DO
         IF (res < maxres) EXIT

      END DO
      !
      CALL auxbas_pw_pool%give_back_pw(rhonorm)

   END SUBROUTINE comp_hirshfeld_i_charges

! **************************************************************************************************
!> \brief List the Gaussians that add up to the promolecule density
!> \param qs_env ...
!> \param hirshfeld_env shape functions and charges of the atoms
!> \param gaussians ...
!> \param eps the Gaussians are cut off at this value, EPS_RHO_RSPACE by default
!> \param atoms use only these atoms
! **************************************************************************************************
   SUBROUTINE promolecule_gaussians(qs_env, hirshfeld_env, gaussians, eps, atoms)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(gaussian_type), ALLOCATABLE, DIMENSION(:), &
         INTENT(OUT)                                     :: gaussians
      REAL(KIND=dp), INTENT(IN), OPTIONAL                :: eps
      INTEGER, DIMENSION(:), INTENT(IN), OPTIONAL        :: atoms

      INTEGER                                            :: iatom, iex, ikind, n
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: numexp
      REAL(KIND=dp)                                      :: coef, my_eps, zeta
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set

      CALL get_qs_env(qs_env=qs_env, cell=cell, dft_control=dft_control, particle_set=particle_set)
      my_eps = dft_control%qs_control%eps_rho_rspace
      IF (PRESENT(eps)) my_eps = eps

      ALLOCATE (numexp(SIZE(particle_set)))
      DO iatom = 1, SIZE(particle_set)
         CALL get_atomic_kind(particle_set(iatom)%atomic_kind, kind_number=ikind)
         numexp(iatom) = MAX(0, hirshfeld_env%kind_shape_fn(ikind)%numexp)
         IF (PRESENT(atoms)) THEN
            IF (ALL(atoms /= iatom)) numexp(iatom) = 0
         END IF
      END DO
      ALLOCATE (gaussians(SUM(numexp)))

      n = 0
      DO iatom = 1, SIZE(particle_set)
         CALL get_atomic_kind(particle_set(iatom)%atomic_kind, kind_number=ikind)
         DO iex = 1, numexp(iatom)
            n = n + 1
            zeta = hirshfeld_env%kind_shape_fn(ikind)%zet(iex)
            coef = hirshfeld_env%kind_shape_fn(ikind)%coef(iex)*hirshfeld_env%charges(iatom)
            gaussians(n)%atom = iatom
            gaussians(n)%r(:) = pbc(particle_set(iatom)%r, cell)
            gaussians(n)%zeta = zeta
            gaussians(n)%coef = coef
            gaussians(n)%radius = exp_radius(0, zeta, my_eps, 1.0_dp, epsabs=0.01_dp, polycoef=[ABS(coef)])
         END DO
      END DO

   END SUBROUTINE promolecule_gaussians

! **************************************************************************************************
!> \brief Use planes of a PW grid as a real-space grid without borders. Gaussians are then evaluated
!>        at the points of this process, without any communication.
!> \param pw holds the data, which are not copied
!> \param planes first and last plane in the third dimension
!> \param desc descriptor of the real-space grid
!> \param rs the real-space grid, not to be released
! **************************************************************************************************
   SUBROUTINE pw_as_rs_grid(pw, planes, desc, rs)
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: pw
      INTEGER, DIMENSION(2), INTENT(IN)                  :: planes
      TYPE(realspace_grid_desc_type), INTENT(OUT), &
         TARGET                                          :: desc
      TYPE(realspace_grid_type), INTENT(OUT)             :: rs

      desc%lb(:) = pw%pw_grid%bounds(1, :)
      desc%ub(:) = pw%pw_grid%bounds(2, :)
      desc%perd(:) = 0
      desc%dh(:, :) = pw%pw_grid%dh
      desc%dh_inv(:, :) = pw%pw_grid%dh_inv
      desc%orthorhombic = pw%pw_grid%orthorhombic

      rs%desc => desc
      rs%lb_local(:) = [pw%pw_grid%bounds_local(1, 1:2), planes(1)]
      rs%ub_local(:) = [pw%pw_grid%bounds_local(2, 1:2), planes(2)]
      rs%lb_real(:) = rs%lb_local
      rs%ub_real(:) = rs%ub_local
      rs%r(rs%lb_local(1):, rs%lb_local(2):, rs%lb_local(3):) => pw%array(:, :, planes(1):planes(2))

   END SUBROUTINE pw_as_rs_grid

! **************************************************************************************************
!> \brief Calculate the density of all or some atoms in the promolecule
!> \param qs_env ...
!> \param hirshfeld_env ...
!> \param density ...
!> \param eps cutoff of the Gaussians
!> \param atoms use only these atoms
!> \param coeff factors for these atoms
! **************************************************************************************************
   SUBROUTINE promolecule_density(qs_env, hirshfeld_env, density, eps, atoms, coeff)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: density
      REAL(KIND=dp), INTENT(IN), OPTIONAL                :: eps
      INTEGER, DIMENSION(:), INTENT(IN), OPTIONAL        :: atoms
      REAL(KIND=dp), DIMENSION(:), INTENT(IN), OPTIONAL  :: coeff

      CHARACTER(LEN=*), PARAMETER :: routineN = 'promolecule_density'

      INTEGER                                            :: handle, i, iblock, nblock
      INTEGER, DIMENSION(2)                              :: planes
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: pab
      TYPE(gaussian_type), ALLOCATABLE, DIMENSION(:)     :: gaussians
      TYPE(realspace_grid_desc_type)                     :: desc
      TYPE(realspace_grid_type)                          :: rs

      CALL timeset(routineN, handle)

      CALL promolecule_gaussians(qs_env, hirshfeld_env, gaussians, eps, atoms)
      IF (PRESENT(atoms)) THEN
         DO i = 1, SIZE(gaussians)
            gaussians(i)%coef = gaussians(i)%coef*SUM(coeff, MASK=(atoms == gaussians(i)%atom))
         END DO
      END IF
      CALL pw_zero(density)

      ! each thread adds the Gaussians to planes of its own, a few blocks per thread balance the load
      nblock = 1
!$    nblock = MIN(4*omp_get_max_threads(), SIZE(density%array, 3))
!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(DYNAMIC) SHARED(density, gaussians, nblock) &
!$OMP             PRIVATE(desc, i, iblock, pab, planes, rs)
      DO iblock = 0, nblock - 1
         IF (SIZE(density%array) == 0) CYCLE
         planes(:) = get_limit(SIZE(density%array, 3), nblock, iblock) + LBOUND(density%array, 3) - 1
         CALL pw_as_rs_grid(density, planes, desc, rs)
         ALLOCATE (pab(1, 1))
         pab(1, 1) = 1.0_dp
         DO i = 1, SIZE(gaussians)
            CALL collocate_pgf_product(0, gaussians(i)%zeta, 0, 0, 0.0_dp, 0, gaussians(i)%r, &
                                       [0.0_dp, 0.0_dp, 0.0_dp], gaussians(i)%coef, pab, 0, 0, rs, &
                                       radius=gaussians(i)%radius, ga_gb_function=GRID_FUNC_AB, &
                                       use_subpatch=.TRUE., subpatch_pattern=0)
         END DO
         DEALLOCATE (pab)
      END DO
!$OMP END PARALLEL DO

      CALL timestop(handle)

   END SUBROUTINE promolecule_density

! **************************************************************************************************
!> \brief Calculate the promolecule density and keep it as the normalization function
!> \param qs_env ...
!> \param hirshfeld_env ...
!> \param eps cutoff of the Gaussians
! **************************************************************************************************
   SUBROUTINE calculate_hirshfeld_normalization(qs_env, hirshfeld_env, eps)

      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      REAL(KIND=dp), INTENT(IN), OPTIONAL                :: eps

      CHARACTER(LEN=*), PARAMETER :: routineN = 'calculate_hirshfeld_normalization'

      INTEGER                                            :: handle
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_pool_type), POINTER                        :: auxbas_pw_pool
      TYPE(pw_r3d_rs_type), POINTER                      :: fnorm

      CALL timeset(routineN, handle)

      CALL get_qs_env(qs_env=qs_env, pw_env=pw_env)
      CALL pw_env_get(pw_env, auxbas_pw_pool=auxbas_pw_pool)

      NULLIFY (fnorm)
      CALL get_hirshfeld_info(hirshfeld_env, fnorm=fnorm)
      IF (ASSOCIATED(fnorm)) THEN
         CALL fnorm%release()
         DEALLOCATE (fnorm)
      END IF
      ALLOCATE (fnorm)
      CALL auxbas_pw_pool%create_pw(fnorm)
      CALL set_hirshfeld_info(hirshfeld_env, fnorm=fnorm)

      CALL promolecule_density(qs_env, hirshfeld_env, fnorm, eps)

      CALL timestop(handle)

   END SUBROUTINE calculate_hirshfeld_normalization

! **************************************************************************************************
!> \brief Integrate a function with the density that each atom adds to the promolecule
!> \param qs_env ...
!> \param hirshfeld_env ...
!> \param rfun the function
!> \param fval integral for each atom
!> \param fderiv its derivative with respect to the position of the atom is added here,
!>        not summed over the processes
!> \param eps cutoff of the Gaussians
!> \param atoms use only these atoms, the integrals of the others are zero
! **************************************************************************************************
   SUBROUTINE hirshfeld_integration(qs_env, hirshfeld_env, rfun, fval, fderiv, eps, atoms)

      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(hirshfeld_type), POINTER                      :: hirshfeld_env
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rfun
      REAL(KIND=dp), DIMENSION(:), INTENT(OUT)           :: fval
      REAL(KIND=dp), DIMENSION(:, :), INTENT(INOUT), &
         OPTIONAL                                        :: fderiv
      REAL(KIND=dp), INTENT(IN), OPTIONAL                :: eps
      INTEGER, DIMENSION(:), INTENT(IN), OPTIONAL        :: atoms

      CHARACTER(LEN=*), PARAMETER :: routineN = 'hirshfeld_integration'

      INTEGER                                            :: handle, i, iatom
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: val
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: deriv
      REAL(KIND=dp), DIMENSION(3)                        :: force_b
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: hab, pab
      TYPE(gaussian_type), ALLOCATABLE, DIMENSION(:)     :: gaussians
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(realspace_grid_desc_type)                     :: desc
      TYPE(realspace_grid_type)                          :: rs

      CALL timeset(routineN, handle)

      CALL get_qs_env(qs_env=qs_env, para_env=para_env)
      CALL promolecule_gaussians(qs_env, hirshfeld_env, gaussians, eps, atoms)

      fval = 0.0_dp
      IF (SIZE(rfun%array) > 0) THEN
         CALL pw_as_rs_grid(rfun, rfun%pw_grid%bounds_local(:, 3), desc, rs)
         ALLOCATE (val(SIZE(gaussians)), deriv(3, SIZE(gaussians)))
!$OMP PARALLEL DEFAULT(NONE) SHARED(deriv, fderiv, gaussians, rs, val) PRIVATE(force_b, hab, i, pab)
         ALLOCATE (hab(1, 1), pab(1, 1))
         pab(1, 1) = 1.0_dp
!$OMP DO SCHEDULE(DYNAMIC)
         DO i = 1, SIZE(gaussians)
            hab(1, 1) = 0.0_dp
            deriv(:, i) = 0.0_dp
            force_b(:) = 0.0_dp
            CALL integrate_pgf_product(0, gaussians(i)%zeta, 0, 0, 0.0_dp, 0, gaussians(i)%r, &
                                       [0.0_dp, 0.0_dp, 0.0_dp], rs, hab, pab=pab, o1=0, o2=0, &
                                       radius=gaussians(i)%radius, calculate_forces=PRESENT(fderiv), &
                                       force_a=deriv(:, i), force_b=force_b, use_virial=.FALSE., &
                                       use_subpatch=.TRUE., subpatch_pattern=0)
            val(i) = hab(1, 1)
         END DO
!$OMP END DO
         DEALLOCATE (hab, pab)
!$OMP END PARALLEL
         DO i = 1, SIZE(gaussians)
            iatom = gaussians(i)%atom
            ASSOCIATE (weight => gaussians(i)%coef*rfun%pw_grid%dvol)
               fval(iatom) = fval(iatom) + weight*val(i)
               IF (PRESENT(fderiv)) fderiv(:, iatom) = fderiv(:, iatom) + weight*deriv(:, i)
            END ASSOCIATE
         END DO
      END IF
      CALL para_env%sum(fval)

      CALL timestop(handle)

   END SUBROUTINE hirshfeld_integration

END MODULE hirshfeld_methods
