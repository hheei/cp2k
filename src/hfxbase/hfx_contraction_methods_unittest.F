!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Unit tests for canonical C2S contraction and staged radial contraction.
! **************************************************************************************************
PROGRAM hfx_contraction_methods_unittest
#if defined(__LIBINT)
   USE hfx_contraction_methods, ONLY: accumulate_ket_stage, &
                                      accumulate_spherical, &
                                      contract, &
                                      contract_canonical, &
                                      transform_c2s_canonical
   USE kinds, ONLY: dp
   USE libint_wrapper, ONLY: get_eri_permutation
   USE orbital_pointers, ONLY: deallocate_orbital_pointers, &
                               init_orbital_pointers, &
                               nco, &
                               nso
   USE orbital_transformation_matrices, ONLY: deallocate_spherical_harmonics, &
                                              init_spherical_harmonics, &
                                              orbtramat
#endif

   IMPLICIT NONE

#if !defined(__LIBINT)
   PRINT *, "SKIP: hfx_contraction_methods_unittest requires __LIBINT"
#else
   INTEGER, PARAMETER :: max_l = 5
   INTEGER, PARAMETER :: stage_cap = 131072
   REAL(KIND=dp), PARAMETER :: c2s_tol = 1.0E-13_dp
   REAL(KIND=dp), PARAMETER :: stage_abs_tol = 1.0E-10_dp
   REAL(KIND=dp), PARAMETER :: stage_rel_tol = 1.0E-11_dp
   REAL(KIND=dp), PARAMETER :: rel_floor = 1.0E-12_dp

   INTEGER :: a, b, c, d, i, ip, j, k, n_c2s_cases, n_stage_cases, output_unit, perm(4), &
              perms(4, 24)
   REAL(KIND=dp) :: max_abs_a, max_abs_b, max_rel_a, max_rel_b, max_term_rel_b

   CALL init_orbital_pointers(max_l)
   output_unit = -1
   CALL init_spherical_harmonics(max_l, output_unit)

   ! Enumerate all 24 permutations of (1, 2, 3, 4).
   ip = 0
   DO a = 1, 4
      DO b = 1, 4
         IF (b == a) CYCLE
         DO c = 1, 4
            IF (c == a .OR. c == b) CYCLE
            d = 10 - a - b - c
            ip = ip + 1
            perms(:, ip) = [a, b, c, d]
         END DO
      END DO
   END DO

   n_c2s_cases = 0
   max_abs_a = 0.0_dp
   max_rel_a = 0.0_dp

   ! Part A: canonical C2S contraction against independent 4D tensor-product reference.
   ! 1) All 24 permutations on (s, p, d, f) with non-trivial contractions and padding.
   DO ip = 1, 24
      CALL check_c2s_case([0, 1, 2, 3], [2, 1, 2, 1], perms(:, ip), 100 + ip, &
                          .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   END DO

   ! 2) n_active == 1: s-only (single and multi-contraction) and single p/d/f/g/h axes.
   CALL check_c2s_case([0, 0, 0, 0], [1, 1, 1, 1], [4, 3, 2, 1], 201, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 0, 0, 0], [2, 3, 2, 4], [4, 3, 2, 1], 202, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 0, 0, 0], [5, 2, 2, 2], [4, 3, 2, 1], 203, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   DO i = 1, 4
      perm = [0, 0, 0, 0]
      perm(i) = 1
      CALL check_c2s_case(perm, [1, 1, 1, 1], [0, 0, 0, 0], 210 + i, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
      CALL check_c2s_case(perm, [2, 2, 2, 2], [0, 0, 0, 0], 220 + i, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   END DO
   CALL check_c2s_case([2, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], 231, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 2, 0, 0], [2, 2, 2, 2], [0, 0, 0, 0], 232, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 0, 3, 0], [1, 2, 1, 2], [0, 0, 0, 0], 233, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 0, 0, 4], [2, 1, 2, 1], [0, 0, 0, 0], 234, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([5, 0, 0, 0], [2, 2, 1, 1], [0, 0, 0, 0], 235, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)

   ! 3) n_active == 2: all 6 p-p pairs (both direct u < v and transposed u > v) + mixed p-d.
   ip = 0
   DO j = 1, 3
      DO k = j + 1, 4
         perm = [0, 0, 0, 0]
         perm(j) = 1
         perm(k) = 1
         ip = ip + 1
         CALL check_c2s_case(perm, [1, 1, 1, 1], [4, 3, 2, 1], 300 + ip, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
         CALL check_c2s_case(perm, [3, 2, 2, 1], [1, 2, 3, 4], 320 + ip, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
         CALL check_c2s_case(perm, [2, 2, 2, 2], [0, 0, 0, 0], 340 + ip, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
      END DO
   END DO
   CALL check_c2s_case([1, 2, 0, 0], [3, 2, 1, 2], [0, 0, 0, 0], 361, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 1, 0, 2], [2, 1, 2, 2], [0, 0, 0, 0], 362, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([2, 0, 1, 0], [2, 2, 2, 1], [2, 4, 1, 3], 363, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)

   ! 4) 3 and 4 p-axes (sp_canon fast path and transform_sp_canonical + accumulate_s/p).
   CALL check_c2s_case([1, 1, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0], 401, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([1, 1, 1, 0], [4, 2, 2, 1], [2, 3, 1, 4], 402, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], 403, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 1, 1, 1], [2, 2, 2, 2], [3, 1, 4, 2], 404, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([1, 1, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], 405, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([1, 1, 1, 1], [3, 2, 2, 2], [2, 4, 1, 3], 406, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)

   ! 5) d, f, g sparse kernels (including accumulate_d/hi/s branches).
   CALL check_c2s_case([2, 2, 0, 0], [1, 2, 1, 1], [0, 0, 0, 0], 501, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([2, 0, 2, 0], [2, 1, 2, 1], [3, 1, 4, 2], 502, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([2, 1, 2, 1], [1, 1, 1, 1], [0, 0, 0, 0], 503, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([3, 2, 1, 0], [1, 2, 1, 2], [0, 0, 0, 0], 504, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([3, 3, 0, 0], [1, 1, 2, 1], [4, 2, 1, 3], 505, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([4, 1, 0, 0], [1, 2, 1, 1], [0, 0, 0, 0], 506, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([4, 2, 0, 0], [1, 1, 1, 2], [2, 1, 4, 3], 507, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([4, 1, 1, 0], [1, 1, 1, 1], [0, 0, 0, 0], 508, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 3, 1, 0], [3, 1, 1, 2], [0, 0, 0, 0], 509, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)

   ! 6) > g (l = 5, h-shell) generic fallback across inner/outer and reordered axes.
   CALL check_c2s_case([5, 1, 0, 0], [1, 1, 2, 1], [0, 0, 0, 0], 601, .TRUE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([1, 5, 0, 0], [2, 1, 1, 1], [2, 1, 3, 4], 602, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)
   CALL check_c2s_case([0, 5, 1, 0], [4, 1, 1, 1], [3, 2, 4, 1], 603, .FALSE., n_c2s_cases, max_abs_a, max_rel_a)

   ! 7) Legacy contract() wrapper check with identity permutation [4, 3, 2, 1].
   CALL check_legacy_contract([1, 2, 0, 1], [2, 1, 2, 2], 701, n_c2s_cases, max_abs_a, max_rel_a)

   PRINT '(A,I0,A,ES12.4,A,ES12.4)', "Part A (C2S): cases=", n_c2s_cases, &
      " max_abs=", max_abs_a, " max_rel=", max_rel_a
   IF (.NOT. (max_abs_a <= c2s_tol .AND. max_rel_a <= c2s_tol)) THEN
      ERROR STOP "Part A canonical C2S error exceeded tolerance"
   END IF

   ! Part B: direct vs staged radial contraction with strong cancellation weights.
   n_stage_cases = 0
   max_abs_b = 0.0_dp
   max_rel_b = 0.0_dp
   max_term_rel_b = 0.0_dp

   CALL check_stage_case([0, 0, 0, 0], [3, 3, 3, 3], 4, 8, 801, n_stage_cases, &
                         max_abs_b, max_rel_b, max_term_rel_b)
   CALL check_stage_case([2, 1, 1, 0], [3, 2, 3, 2], 5, 7, 802, n_stage_cases, &
                         max_abs_b, max_rel_b, max_term_rel_b)
   CALL check_stage_case([1, 1, 2, 1], [3, 3, 3, 2], 4, 9, 803, n_stage_cases, &
                         max_abs_b, max_rel_b, max_term_rel_b)
   CALL check_stage_case([1, 1, 1, 1], [3, 2, 2, 2], 4, 8, 804, n_stage_cases, &
                         max_abs_b, max_rel_b, max_term_rel_b)

   PRINT '(A,I0,A,ES12.4,A,ES12.4,A,ES12.4)', "Part B (stage): cases=", n_stage_cases, &
      " max_abs=", max_abs_b, " max_rel=", max_rel_b, " max_term_rel=", max_term_rel_b
   IF (.NOT. (max_abs_b <= stage_abs_tol .AND. max_rel_b <= stage_rel_tol)) THEN
      ERROR STOP "Part B direct vs staged radial error exceeded tolerance"
   END IF

   CALL deallocate_spherical_harmonics()
   CALL deallocate_orbital_pointers()

CONTAINS

! **************************************************************************************************
!> \brief Fill a 1D array with deterministic values in [-1, 1].
!> \param arr output array
!> \param seed deterministic seed integer
! **************************************************************************************************
   SUBROUTINE fill_deterministic(arr, seed)
      REAL(KIND=dp), INTENT(OUT)                         :: arr(:)
      INTEGER, INTENT(IN)                                :: seed

      INTEGER                                            :: idx
      REAL(KIND=dp)                                      :: x

      DO idx = 1, SIZE(arr)
         x = REAL(seed*131 + idx*17, KIND=dp)*0.1732050807568877_dp
         arr(idx) = SIN(x) + 0.37_dp*COS(1.73_dp*x + 0.5_dp)
         arr(idx) = arr(idx)/1.37_dp
      END DO
   END SUBROUTINE fill_deterministic

! **************************************************************************************************
!> \brief Fill a 4D array with deterministic values in [-1, 1].
!> \param arr output 4D array
!> \param seed deterministic seed integer
! **************************************************************************************************
   SUBROUTINE fill_deterministic_4d(arr, seed)
      REAL(KIND=dp), INTENT(OUT)                         :: arr(:, :, :, :)
      INTEGER, INTENT(IN)                                :: seed

      REAL(KIND=dp), ALLOCATABLE                         :: flat(:)

      ALLOCATE (flat(SIZE(arr)))
      CALL fill_deterministic(flat, seed)
      arr = RESHAPE(flat, SHAPE(arr))
   END SUBROUTINE fill_deterministic_4d

! **************************************************************************************************
!> \brief Build angular transform TRANSPOSE(orbtramat(l)%c2s) with non-unit Cartesian norms for l>0.
!> \param l angular momentum
!> \param ang output matrix of shape (nco(l), nso(l))
! **************************************************************************************************
   SUBROUTINE build_angular(l, ang)
      INTEGER, INTENT(IN)                                :: l
      REAL(KIND=dp), INTENT(OUT)                         :: ang(:, :)

      INTEGER                                            :: ic, m
      REAL(KIND=dp)                                      :: norm_ic

      ang = TRANSPOSE(orbtramat(l)%c2s)
      IF (l == 0) RETURN
      DO ic = 1, nco(l)
         norm_ic = 1.0_dp + 0.03_dp*REAL(ic, KIND=dp)
         DO m = 1, nso(l)
            ang(ic, m) = ang(ic, m)*norm_ic
         END DO
      END DO
   END SUBROUTINE build_angular

! **************************************************************************************************
!> \brief Pack original-order (A,B,C,D) Cartesian tensor into Libint C-order (p1,p2,p3,p4).
!> \param nc Cartesian sizes in original A,B,C,D order
!> \param perm original center index for each Libint canonical center
!> \param work_orig original-order Cartesian integrals
!> \param work_canon canonical-order Cartesian integrals
! **************************************************************************************************
   SUBROUTINE pack_canonical(nc, perm, work_orig, work_canon)
      INTEGER, INTENT(IN)                                :: nc(4), perm(4)
      REAL(KIND=dp), INTENT(IN) :: work_orig(nc(1), nc(2), nc(3), nc(4))
      REAL(KIND=dp), INTENT(OUT)                         :: work_canon(:)

      INTEGER                                            :: i1, i2, i3, i4, idx(4), pos, q(4)

      q = [perm(4), perm(3), perm(2), perm(1)]
      pos = 0
      DO i4 = 1, nc(q(4))
         idx(q(4)) = i4
         DO i3 = 1, nc(q(3))
            idx(q(3)) = i3
            DO i2 = 1, nc(q(2))
               idx(q(2)) = i2
               DO i1 = 1, nc(q(1))
                  idx(q(1)) = i1
                  pos = pos + 1
                  work_canon(pos) = work_orig(idx(1), idx(2), idx(3), idx(4))
               END DO
            END DO
         END DO
      END DO
   END SUBROUTINE pack_canonical

! **************************************************************************************************
!> \brief Independent naive 4D tensor-product C2S transform and radial accumulation reference.
!> \param nc Cartesian sizes on A,B,C,D
!> \param ns spherical sizes on A,B,C,D
!> \param nl contraction multiplicities on A,B,C,D
!> \param work_orig original-order Cartesian integrals
!> \param ang_a angular matrix on A
!> \param ang_b angular matrix on B
!> \param ang_c angular matrix on C
!> \param ang_d angular matrix on D
!> \param wa radial weights on A
!> \param wb radial weights on B
!> \param wc radial weights on C
!> \param wd radial weights on D
!> \param prim accumulated target array (may have padded extents)
! **************************************************************************************************
   SUBROUTINE ref_4d_contract(nc, ns, nl, work_orig, ang_a, ang_b, ang_c, ang_d, &
                              wa, wb, wc, wd, prim)
      INTEGER, INTENT(IN)                                :: nc(4), ns(4), nl(4)
      REAL(KIND=dp), INTENT(IN) :: work_orig(nc(1), nc(2), nc(3), nc(4)), ang_a(nc(1), ns(1)), &
         ang_b(nc(2), ns(2)), ang_c(nc(3), ns(3)), ang_d(nc(4), ns(4)), wa(nl(1)), wb(nl(2)), &
         wc(nl(3)), wd(nl(4))
      REAL(KIND=dp), INTENT(INOUT)                       :: prim(:, :, :, :)

      INTEGER                                            :: ia, ib, ic, id, ja, jb, jc, jd, ma, mb, &
                                                            mc, md
      REAL(KIND=dp) :: s_val, sph(ns(1), ns(2), ns(3), ns(4)), w

      DO md = 1, ns(4)
         DO mc = 1, ns(3)
            DO mb = 1, ns(2)
               DO ma = 1, ns(1)
                  s_val = 0.0_dp
                  DO id = 1, nc(4)
                     DO ic = 1, nc(3)
                        DO ib = 1, nc(2)
                           DO ia = 1, nc(1)
                              s_val = s_val + ang_a(ia, ma)*ang_b(ib, mb)* &
                                      ang_c(ic, mc)*ang_d(id, md)*work_orig(ia, ib, ic, id)
                           END DO
                        END DO
                     END DO
                  END DO
                  sph(ma, mb, mc, md) = s_val
               END DO
            END DO
         END DO
      END DO

      DO jd = 1, nl(4)
         DO md = 1, ns(4)
            DO jc = 1, nl(3)
               DO mc = 1, ns(3)
                  DO jb = 1, nl(2)
                     DO mb = 1, ns(2)
                        DO ja = 1, nl(1)
                           w = wa(ja)*wb(jb)*wc(jc)*wd(jd)
                           DO ma = 1, ns(1)
                              prim(ma + (ja - 1)*ns(1), mb + (jb - 1)*ns(2), &
                                   mc + (jc - 1)*ns(3), md + (jd - 1)*ns(4)) = &
                                 prim(ma + (ja - 1)*ns(1), mb + (jb - 1)*ns(2), &
                                      mc + (jc - 1)*ns(3), md + (jd - 1)*ns(4)) + &
                                 w*sph(ma, mb, mc, md)
                           END DO
                        END DO
                     END DO
                  END DO
               END DO
            END DO
         END DO
      END DO
   END SUBROUTINE ref_4d_contract

! **************************************************************************************************
!> \brief Compare contract_canonical against the independent 4D tensor-product reference.
!> \param l angular momenta on A,B,C,D
!> \param nl contraction multiplicities on A,B,C,D
!> \param perm_in explicit permutation when use_get_perm is false
!> \param seed deterministic seed
!> \param use_get_perm use get_eri_permutation(l) when true
!> \param n_cases running count of checked cases
!> \param max_abs running maximum absolute error
!> \param max_rel running maximum relative error
! **************************************************************************************************
   SUBROUTINE check_c2s_case(l, nl, perm_in, seed, use_get_perm, n_cases, max_abs, max_rel)
      INTEGER, INTENT(IN)                                :: l(4), nl(4), perm_in(4), seed
      LOGICAL, INTENT(IN)                                :: use_get_perm
      INTEGER, INTENT(INOUT)                             :: n_cases
      REAL(KIND=dp), INTENT(INOUT)                       :: max_abs, max_rel

      INTEGER                                            :: nc(4), ncart, ns(4), nsgf(4), perm(4)
      REAL(KIND=dp)                                      :: case_abs, case_rel, ref_max
      REAL(KIND=dp), ALLOCATABLE :: ang_a(:, :), ang_b(:, :), ang_c(:, :), ang_d(:, :), buf1(:), &
         buf2(:), prim_got(:, :, :, :), prim_ref(:, :, :, :), wa(:), wb(:), wc(:), wd(:), &
         work_canon(:), work_orig(:)

      nc = nco(l)
      ns = nso(l)
      ncart = PRODUCT(nc)
      nsgf = [ns(1)*nl(1) + 2, ns(2)*nl(2) + 1, ns(3)*nl(3) + 3, ns(4)*nl(4) + 1]
      IF (use_get_perm) THEN
         CALL get_eri_permutation(l(1), l(2), l(3), l(4), perm)
      ELSE
         perm = perm_in
      END IF

      ALLOCATE (ang_a(nc(1), ns(1)), ang_b(nc(2), ns(2)), ang_c(nc(3), ns(3)), ang_d(nc(4), ns(4)))
      ALLOCATE (wa(nl(1)), wb(nl(2)), wc(nl(3)), wd(nl(4)))
      ALLOCATE (work_orig(ncart), work_canon(ncart), buf1(ncart), buf2(ncart))
      ALLOCATE (prim_got(nsgf(1), nsgf(2), nsgf(3), nsgf(4)))
      ALLOCATE (prim_ref(nsgf(1), nsgf(2), nsgf(3), nsgf(4)))

      CALL build_angular(l(1), ang_a)
      CALL build_angular(l(2), ang_b)
      CALL build_angular(l(3), ang_c)
      CALL build_angular(l(4), ang_d)
      CALL fill_deterministic(wa, seed + 1)
      CALL fill_deterministic(wb, seed + 2)
      CALL fill_deterministic(wc, seed + 3)
      CALL fill_deterministic(wd, seed + 4)
      IF (nl(1) >= 2) wa(2) = 0.0_dp
      CALL fill_deterministic(work_orig, seed + 5)
      CALL pack_canonical(nc, perm, work_orig, work_canon)

      ! Pre-populate with non-zero values to verify accumulation and untouched padding.
      CALL fill_deterministic_4d(prim_ref, seed + 6)
      prim_got = prim_ref
      buf1 = 1.0E9_dp
      buf2 = -1.0E9_dp

      CALL ref_4d_contract(nc, ns, nl, work_orig, ang_a, ang_b, ang_c, ang_d, &
                           wa, wb, wc, wd, prim_ref)
      CALL contract_canonical(nc(1), nc(2), nc(3), nc(4), ns(1), ns(2), ns(3), ns(4), &
                              nl(1), nl(2), nl(3), nl(4), work_canon, perm, &
                              ang_a, ang_b, ang_c, ang_d, wa, wb, wc, wd, &
                              nsgf(1), nsgf(2), nsgf(3), prim_got, buf1, buf2)

      case_abs = MAXVAL(ABS(prim_got - prim_ref))
      ref_max = MAX(MAXVAL(ABS(prim_ref)), rel_floor)
      case_rel = case_abs/ref_max
      max_abs = MAX(max_abs, case_abs)
      max_rel = MAX(max_rel, case_rel)
      n_cases = n_cases + 1

      IF (.NOT. (case_abs <= c2s_tol .AND. case_rel <= c2s_tol)) THEN
         PRINT '(A,4I2,A,4I2,A,4I2,A,ES12.4,A,ES12.4)', "FAIL C2S l=", l, " nl=", nl, &
            " perm=", perm, " abs=", case_abs, " rel=", case_rel
         ERROR STOP 1
      END IF
   END SUBROUTINE check_c2s_case

! **************************************************************************************************
!> \brief Check legacy contract() wrapper against the independent 4D tensor-product reference.
!> \param l angular momenta on A,B,C,D
!> \param nl contraction multiplicities on A,B,C,D
!> \param seed deterministic seed
!> \param n_cases running count of checked cases
!> \param max_abs running maximum absolute error
!> \param max_rel running maximum relative error
! **************************************************************************************************
   SUBROUTINE check_legacy_contract(l, nl, seed, n_cases, max_abs, max_rel)
      INTEGER, INTENT(IN)                                :: l(4), nl(4), seed
      INTEGER, INTENT(INOUT)                             :: n_cases
      REAL(KIND=dp), INTENT(INOUT)                       :: max_abs, max_rel

      INTEGER                                            :: nc(4), ncart, ns(4), nsgf(4)
      REAL(KIND=dp)                                      :: case_abs, case_rel
      REAL(KIND=dp), ALLOCATABLE :: ang_a(:, :), ang_b(:, :), ang_c(:, :), ang_d(:, :), buf1(:), &
         buf2(:), prim_got(:, :, :, :), prim_ref(:, :, :, :), wa(:), wb(:), wc(:), wd(:), &
         work_orig(:)

      nc = nco(l)
      ns = nso(l)
      ncart = PRODUCT(nc)
      nsgf = ns*nl
      ALLOCATE (ang_a(nc(1), ns(1)), ang_b(nc(2), ns(2)), ang_c(nc(3), ns(3)), ang_d(nc(4), ns(4)))
      ALLOCATE (wa(nl(1)), wb(nl(2)), wc(nl(3)), wd(nl(4)))
      ALLOCATE (work_orig(ncart), buf1(ncart), buf2(ncart))
      ALLOCATE (prim_got(nsgf(1), nsgf(2), nsgf(3), nsgf(4)))
      ALLOCATE (prim_ref(nsgf(1), nsgf(2), nsgf(3), nsgf(4)))

      CALL build_angular(l(1), ang_a)
      CALL build_angular(l(2), ang_b)
      CALL build_angular(l(3), ang_c)
      CALL build_angular(l(4), ang_d)
      CALL fill_deterministic(wa, seed + 1)
      CALL fill_deterministic(wb, seed + 2)
      CALL fill_deterministic(wc, seed + 3)
      CALL fill_deterministic(wd, seed + 4)
      CALL fill_deterministic(work_orig, seed + 5)
      prim_ref = 0.0_dp
      prim_got = 0.0_dp

      CALL ref_4d_contract(nc, ns, nl, work_orig, ang_a, ang_b, ang_c, ang_d, &
                           wa, wb, wc, wd, prim_ref)
      CALL contract(nc(1), nc(2), nc(3), nc(4), ns(1), ns(2), ns(3), ns(4), &
                    l(1), l(2), l(3), l(4), nl(1), nl(2), nl(3), nl(4), work_orig, &
                    ang_a, ang_b, ang_c, ang_d, wa, wb, wc, wd, &
                    nsgf(1), nsgf(2), nsgf(3), prim_got, buf1, buf2)

      case_abs = MAXVAL(ABS(prim_got - prim_ref))
      case_rel = case_abs/MAX(MAXVAL(ABS(prim_ref)), rel_floor)
      max_abs = MAX(max_abs, case_abs)
      max_rel = MAX(max_rel, case_rel)
      n_cases = n_cases + 1

      IF (.NOT. (case_abs <= c2s_tol .AND. case_rel <= c2s_tol)) THEN
         ERROR STOP "FAIL legacy contract()"
      END IF
   END SUBROUTINE check_legacy_contract

! **************************************************************************************************
!> \brief Compare direct radial contraction against staged accumulate_ket_stage + bra flush.
!> \param l angular momenta on A,B,C,D
!> \param nl contraction multiplicities on A,B,C,D
!> \param nij number of bra primitive pairs
!> \param nkl number of ket primitive pairs (must be >= 3)
!> \param seed deterministic seed
!> \param n_cases running count of checked cases
!> \param max_abs running maximum absolute error (staged vs direct)
!> \param max_rel running maximum relative error (staged vs direct)
!> \param max_term_rel running maximum error scaled by peak weight*integral magnitude
! **************************************************************************************************
   SUBROUTINE check_stage_case(l, nl, nij, nkl, seed, n_cases, max_abs, max_rel, max_term_rel)
      INTEGER, INTENT(IN)                                :: l(4), nl(4), nij, nkl, seed
      INTEGER, INTENT(INOUT)                             :: n_cases
      REAL(KIND=dp), INTENT(INOUT)                       :: max_abs, max_rel, max_term_rel

      REAL(KIND=dp), PARAMETER                           :: unit_w(1) = [1.0_dp]

      INTEGER                                            :: i, ij, kl, min_r_stage, n_abc, nc(4), &
                                                            ncart, ns(4), nsgf(4), out_buf, &
                                                            perm(4), stage_total
      LOGICAL                                            :: first_hit
      REAL(KIND=dp)                                      :: case_abs, case_rel, ref_err, term_scale
      REAL(KIND=dp), ALLOCATABLE :: ang_a(:, :), ang_b(:, :), ang_c(:, :), ang_d(:, :), buf1(:), &
         buf2(:), prim_direct(:, :, :, :), prim_ref(:, :, :, :), prim_staged(:, :, :, :), &
         stage(:), wa(:, :), wb(:, :), wc(:, :), wd(:, :), work_canon(:), work_orig(:)

      nc = nco(l)
      ns = nso(l)
      ncart = PRODUCT(nc)
      n_abc = ns(1)*ns(2)*ns(3)
      nsgf = [ns(1)*nl(1) + 1, ns(2)*nl(2) + 2, ns(3)*nl(3) + 1, ns(4)*nl(4) + 1]
      stage_total = PRODUCT(ns)*nl(3)*nl(4)

      ! Enforce the exact coulomb4 staging predicate: pure s/p (MAX(l) <= 1) excludes R <= 4.
      IF (nkl < 3) ERROR STOP "Stage test requires nelements_kl >= 3"
      min_r_stage = 3 + 4/(nkl - 2)
      IF (MAXVAL(l) <= 1) min_r_stage = MAX(min_r_stage, 5)
      IF (nl(1)*nl(2) < min_r_stage) ERROR STOP "Stage test requires nl_a*nl_b >= min_r_stage"
      IF (stage_total > stage_cap) ERROR STOP "Stage test exceeded stage_cap"

      CALL get_eri_permutation(l(1), l(2), l(3), l(4), perm)

      ALLOCATE (ang_a(nc(1), ns(1)), ang_b(nc(2), ns(2)), ang_c(nc(3), ns(3)), ang_d(nc(4), ns(4)))
      ALLOCATE (wa(nl(1), nij), wb(nl(2), nij), wc(nl(3), nkl), wd(nl(4), nkl))
      ALLOCATE (work_orig(ncart), work_canon(ncart), buf1(ncart), buf2(ncart), stage(stage_total))
      ALLOCATE (prim_direct(nsgf(1), nsgf(2), nsgf(3), nsgf(4)))
      ALLOCATE (prim_staged(nsgf(1), nsgf(2), nsgf(3), nsgf(4)))
      ALLOCATE (prim_ref(nsgf(1), nsgf(2), nsgf(3), nsgf(4)))

      CALL build_angular(l(1), ang_a)
      CALL build_angular(l(2), ang_b)
      CALL build_angular(l(3), ang_c)
      CALL build_angular(l(4), ang_d)

      ! Build strong cancellation weights (large alternating signs + exact zeros).
      DO ij = 1, nij
         CALL fill_deterministic(wa(:, ij), seed + 10*ij + 1)
         CALL fill_deterministic(wb(:, ij), seed + 10*ij + 2)
         DO i = 1, nl(1)
            wa(i, ij) = SIGN(10.0_dp - 0.03_dp*REAL(i + ij, KIND=dp), REAL((-1)**(i + ij), KIND=dp)) &
                        + 0.2_dp*wa(i, ij)
         END DO
         DO i = 1, nl(2)
            wb(i, ij) = SIGN(9.97_dp - 0.05_dp*REAL(i + ij, KIND=dp), REAL((-1)**(i + 2*ij), KIND=dp)) &
                        + 0.15_dp*wb(i, ij)
         END DO
      END DO
      wa(1, 1) = 0.0_dp
      DO kl = 1, nkl
         CALL fill_deterministic(wc(:, kl), seed + 100 + 10*kl + 1)
         CALL fill_deterministic(wd(:, kl), seed + 100 + 10*kl + 2)
         DO i = 1, nl(3)
            wc(i, kl) = SIGN(8.0_dp - 0.04_dp*REAL(i + kl, KIND=dp), REAL((-1)**(i + kl), KIND=dp)) &
                        + 0.25_dp*wc(i, kl)
         END DO
         DO i = 1, nl(4)
            wd(i, kl) = SIGN(7.95_dp - 0.02_dp*REAL(i + kl, KIND=dp), REAL((-1)**(kl), KIND=dp)) &
                        + 0.2_dp*wd(i, kl)
         END DO
      END DO
      wd(1, 2) = 0.0_dp

      CALL fill_deterministic_4d(prim_ref, seed + 500)
      prim_direct = prim_ref
      prim_staged = prim_ref
      stage = 1.0E9_dp
      term_scale = rel_floor

      DO ij = 1, nij
         first_hit = .TRUE.
         DO kl = 1, nkl
            ! Skip kl = 1 to verify first_hit overwrites stale stage_buf on first surviving ket.
            IF (kl == 1) CYCLE
            CALL fill_deterministic(work_orig, seed + 1000*ij + 37*kl)
            CALL pack_canonical(nc, perm, work_orig, work_canon)
            term_scale = MAX(term_scale, &
                             MAXVAL(ABS(wa(:, ij)))*MAXVAL(ABS(wb(:, ij)))* &
                             MAXVAL(ABS(wc(:, kl)))*MAXVAL(ABS(wd(:, kl)))*MAXVAL(ABS(work_orig)))

            CALL ref_4d_contract(nc, ns, nl, work_orig, ang_a, ang_b, ang_c, ang_d, &
                                 wa(:, ij), wb(:, ij), wc(:, kl), wd(:, kl), prim_ref)
            CALL contract_canonical(nc(1), nc(2), nc(3), nc(4), ns(1), ns(2), ns(3), ns(4), &
                                    nl(1), nl(2), nl(3), nl(4), work_canon, perm, &
                                    ang_a, ang_b, ang_c, ang_d, &
                                    wa(:, ij), wb(:, ij), wc(:, kl), wd(:, kl), &
                                    nsgf(1), nsgf(2), nsgf(3), prim_direct, buf1, buf2)

            CALL transform_c2s_canonical(nc, ns, perm, work_canon, &
                                         ang_a, ang_b, ang_c, ang_d, buf1, buf2, out_buf)
            IF (out_buf == 1) THEN
               CALL accumulate_ket_stage(n_abc, ns(4), nl(3), nl(4), &
                                         wc(:, kl), wd(:, kl), buf1, stage, first_hit)
            ELSE
               CALL accumulate_ket_stage(n_abc, ns(4), nl(3), nl(4), &
                                         wc(:, kl), wd(:, kl), buf2, stage, first_hit)
            END IF
            first_hit = .FALSE.
         END DO

         IF (.NOT. first_hit) THEN
            CALL accumulate_spherical(ns(1), ns(2), ns(3)*nl(3), ns(4)*nl(4), &
                                      nl(1), nl(2), 1, 1, wa(:, ij), wb(:, ij), unit_w, unit_w, &
                                      nsgf(1), nsgf(2), nsgf(3), stage, prim_staged)
         END IF
      END DO

      case_abs = MAXVAL(ABS(prim_staged - prim_direct))
      case_rel = case_abs/MAX(MAXVAL(ABS(prim_direct)), rel_floor)
      ref_err = MAXVAL(ABS(prim_direct - prim_ref))
      max_abs = MAX(max_abs, case_abs)
      max_rel = MAX(max_rel, case_rel)
      max_term_rel = MAX(max_term_rel, case_abs/term_scale)
      n_cases = n_cases + 1

      IF (.NOT. (case_abs <= stage_abs_tol .AND. case_rel <= stage_rel_tol .AND. &
                 ref_err <= stage_abs_tol)) THEN
         PRINT '(A,4I2,A,ES12.4,A,ES12.4,A,ES12.4)', "FAIL stage l=", l, &
            " abs=", case_abs, " rel=", case_rel, " ref_err=", ref_err
         ERROR STOP 1
      END IF
   END SUBROUTINE check_stage_case
#endif

END PROGRAM hfx_contraction_methods_unittest
