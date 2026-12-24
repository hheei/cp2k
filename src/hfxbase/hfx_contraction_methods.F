!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Contains routines for contraction without dgemms.
!> \notes Contracts Cartesian Gaussian integral blocks into spherical basis functions using
!>        separable 1D Cartesian-to-spherical transforms along non-s axes (compressing canonical
!>        Libint axes first and reordering active spherical axes only when needed) followed by
!>        radial weight accumulation into the
!>        target primitive block. Explicit sparse 1D transforms cover l = 1..4 (p..g); higher
!>        angular momenta fall back to a general unit-stride loop. Skipping s axes relies on
!>        CP2K's angular-preparation convention (T^(s)_11 = 1, with the common Cartesian
!>        normalization absorbed into radial weights in four_center_integral_preparation.F).
!>        The legacy -D__MAX_CONTR macro is no longer needed for code generation and is ignored
!>        here for backward compatibility.
!> \par History
!>      07.2009 created [Manuel Guidon]
!>      12.2026 replaced 4-axis Cartesian-product specializations with separable 1D transforms
!> \author Manuel Guidon
! **************************************************************************************************

#:set sparse_pd = [ &
   (3, [(2,), (3,), (1,)]), &
   (6, [(2,), (5,), (1, 4, 6), (3,), (1, 4)]) &
   ]
#:set sparse_fg = [ &
   (10, [(2, 7), (5,), (2, 7, 9), (3, 8, 10), (1, 4, 6), (3, 8), (1, 4)]), &
   (15, [(2, 7), (5, 12), (2, 7, 9), (5, 12, 14), (1, 4, 6, 11, 13, 15), &
         (3, 8, 10), (1, 6, 11, 13), (3, 8), (1, 4, 11)]) &
   ]
#:set sparse_all = sparse_pd + sparse_fg
#:set axis_info = [ &
   ("ncoa", "nsoa", "angular_a", "1"), &
   ("ncob", "nsob", "angular_b", "nsgfa"), &
   ("ncoc", "nsoc", "angular_c", "nsgfa*nsgfb"), &
   ("ncod", "nsod", "angular_d", "nsgfa*nsgfb*nsgfc") &
   ]
#:set pairs_2p = [(i + 1, j + 1, axis_info[i][2], axis_info[i][3], &
   axis_info[j][2], axis_info[j][3]) &
   for i in range(4) for j in range(i + 1, 4)]
#:set p_perm = (2, 3, 1)
#:def emit_canon_stage(ang)
   IF (ni == 1) THEN
      IF (buf == 0) THEN
         CALL transform_first(nc_r, ns_r, no, src_canon, ${ang}$, buf1)
         buf = 1
      ELSE IF (buf == 1) THEN
         CALL transform_first(nc_r, ns_r, no, buf1, ${ang}$, buf2)
         buf = 2
      ELSE
         CALL transform_first(nc_r, ns_r, no, buf2, ${ang}$, buf1)
         buf = 1
      END IF
   ELSE
      IF (buf == 0) THEN
         CALL transform_outer(ni, nc_r, ns_r, no, src_canon, ${ang}$, buf1)
         buf = 1
      ELSE IF (buf == 1) THEN
         CALL transform_outer(ni, nc_r, ns_r, no, buf1, ${ang}$, buf2)
         buf = 2
      ELSE
         CALL transform_outer(ni, nc_r, ns_r, no, buf2, ${ang}$, buf1)
         buf = 1
      END IF
   END IF
#:enddef
#:def emit_sparse_outer_loop(rows)
   DO j = 1, no
      #:for m_idx, ks in enumerate(rows, start=1)
         DO i = 1, ni
            dst(i, ${m_idx}$, j) = ${" + ".join([f"src(i, {k}, j)*tmat({k}, {m_idx})" for k in ks])}$
         END DO
      #:endfor
   END DO
#:enddef
#:def emit_sparse_outer_fixed(rows, n_fixed)
   DO j = 1, no
      #:for m_idx, ks in enumerate(rows, start=1)
         dst(1:${n_fixed}$, ${m_idx}$, j) = ${" + ".join([f"src(1:{n_fixed}, {k}, j)*tmat({k}, {m_idx})" for k in ks])}$
      #:endfor
   END DO
#:enddef
#:def emit_sparse_outer(table, ni_max)
   #:for nc_v, rows in table
      CASE (${nc_v}$)
      #:if nc_v <= ni_max
         IF (ni == 3) THEN
            $:emit_sparse_outer_fixed(rows, 3)
         ELSE IF (ni == 6) THEN
            $:emit_sparse_outer_fixed(rows, 6)
            #:if nc_v == 10
         ELSE IF (ni == 10) THEN
               $:emit_sparse_outer_fixed(rows, 10)
            #:endif
         ELSE
            $:emit_sparse_outer_loop(rows)
         END IF
      #:else
         $:emit_sparse_outer_loop(rows)
      #:endif
   #:endfor
#:enddef

MODULE hfx_contraction_methods

   USE kinds,                           ONLY: dp
#include "../base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE
   PUBLIC :: contract, contract_canonical, transform_c2s_canonical, &
             accumulate_spherical, accumulate_ket_stage

#if defined(__LIBINT)
   INTEGER, PARAMETER :: nc_sparse_max = 15, &
                         ns_sparse_max = 9
#endif

CONTAINS

! **************************************************************************************************
!> \brief Contract Cartesian integrals into spherical basis functions.
!> \param ncoa Number of Cartesian functions on center A
!> \param ncob Number of Cartesian functions on center B
!> \param ncoc Number of Cartesian functions on center C
!> \param ncod Number of Cartesian functions on center D
!> \param nsoa Number of spherical functions on center A
!> \param nsob Number of spherical functions on center B
!> \param nsoc Number of spherical functions on center C
!> \param nsod Number of spherical functions on center D
!> \param n_a Angular momentum on center A
!> \param n_b Angular momentum on center B
!> \param n_c Angular momentum on center C
!> \param n_d Angular momentum on center D
!> \param nl_a Number of contractions on center A
!> \param nl_b Number of contractions on center B
!> \param nl_c Number of contractions on center C
!> \param nl_d Number of contractions on center D
!> \param work Cartesian integrals
!> \param angular_a Cartesian-to-spherical transformation on center A
!> \param angular_b Cartesian-to-spherical transformation on center B
!> \param angular_c Cartesian-to-spherical transformation on center C
!> \param angular_d Cartesian-to-spherical transformation on center D
!> \param weight_a Radial weights for the current primitive on center A
!> \param weight_b Radial weights for the current primitive on center B
!> \param weight_c Radial weights for the current primitive on center C
!> \param weight_d Radial weights for the current primitive on center D
!> \param nsgfa Leading dimension along center A in the full shell set
!> \param nsgfb Leading dimension along center B in the full shell set
!> \param nsgfc Leading dimension along center C in the full shell set
!> \param primitives Spherical integrals starting at the first element of the target block
!> \param buffer1 Work buffer
!> \param buffer2 Work buffer
! **************************************************************************************************
   SUBROUTINE contract(ncoa, ncob, ncoc, ncod, nsoa, nsob, nsoc, nsod, &
                       n_a, n_b, n_c, n_d, nl_a, nl_b, nl_c, nl_d, work, &
                       angular_a, angular_b, angular_c, angular_d, weight_a, weight_b, weight_c, weight_d, &
                       nsgfa, nsgfb, nsgfc, primitives, &
                       buffer1, buffer2)

      INTEGER, INTENT(IN)                                :: ncoa, ncob, ncoc, ncod, &
                                                            nsoa, nsob, nsoc, nsod, &
                                                            n_a, n_b, n_c, n_d, &
                                                            nl_a, nl_b, nl_c, nl_d
      REAL(dp), DIMENSION(ncoa*ncob*ncoc*ncod), INTENT(IN) :: work
      REAL(dp), DIMENSION(ncoa, nsoa), INTENT(IN)        :: angular_a
      REAL(dp), DIMENSION(ncob, nsob), INTENT(IN)        :: angular_b
      REAL(dp), DIMENSION(ncoc, nsoc), INTENT(IN)        :: angular_c
      REAL(dp), DIMENSION(ncod, nsod), INTENT(IN)        :: angular_d

      INTEGER, INTENT(IN)                                :: nsgfa, nsgfb, nsgfc
      REAL(dp), INTENT(INOUT) :: primitives(nsgfa, nsgfb, nsgfc, *)
      REAL(dp), DIMENSION(ncoa*ncob*ncoc*ncod)           :: buffer1, buffer2
      REAL(dp), INTENT(IN)                               :: weight_a(nl_a), weight_b(nl_b), &
                                                            weight_c(nl_c), weight_d(nl_d)

      MARK_USED(n_a)
      MARK_USED(n_b)
      MARK_USED(n_c)
      MARK_USED(n_d)
      CALL contract_canonical(ncoa, ncob, ncoc, ncod, nsoa, nsob, nsoc, nsod, &
                              nl_a, nl_b, nl_c, nl_d, work, [4, 3, 2, 1], &
                              angular_a, angular_b, angular_c, angular_d, &
                              weight_a, weight_b, weight_c, weight_d, &
                              nsgfa, nsgfb, nsgfc, primitives, &
                              buffer1, buffer2)

   END SUBROUTINE contract

! **************************************************************************************************
!> \brief Contract Cartesian integrals in Libint canonical order into spherical basis functions.
!> \param ncoa Number of Cartesian functions on center A
!> \param ncob Number of Cartesian functions on center B
!> \param ncoc Number of Cartesian functions on center C
!> \param ncod Number of Cartesian functions on center D
!> \param nsoa Number of spherical functions on center A
!> \param nsob Number of spherical functions on center B
!> \param nsoc Number of spherical functions on center C
!> \param nsod Number of spherical functions on center D
!> \param nl_a Number of contractions on center A
!> \param nl_b Number of contractions on center B
!> \param nl_c Number of contractions on center C
!> \param nl_d Number of contractions on center D
!> \param work_canon Cartesian integrals in Libint canonical order
!> \param permutation Original center index for each Libint canonical center
!> \param angular_a Cartesian-to-spherical transformation on center A
!> \param angular_b Cartesian-to-spherical transformation on center B
!> \param angular_c Cartesian-to-spherical transformation on center C
!> \param angular_d Cartesian-to-spherical transformation on center D
!> \param weight_a Radial weights for the current primitive on center A
!> \param weight_b Radial weights for the current primitive on center B
!> \param weight_c Radial weights for the current primitive on center C
!> \param weight_d Radial weights for the current primitive on center D
!> \param nsgfa Leading dimension along center A in the full shell set
!> \param nsgfb Leading dimension along center B in the full shell set
!> \param nsgfc Leading dimension along center C in the full shell set
!> \param primitives Spherical integrals starting at the first element of the target block
!> \param buffer1 Work buffer (must not alias work_canon)
!> \param buffer2 Work buffer (must not alias work_canon)
! **************************************************************************************************
   SUBROUTINE contract_canonical(ncoa, ncob, ncoc, ncod, nsoa, nsob, nsoc, nsod, &
                                 nl_a, nl_b, nl_c, nl_d, work_canon, permutation, &
                                 angular_a, angular_b, angular_c, angular_d, &
                                 weight_a, weight_b, weight_c, weight_d, &
                                 nsgfa, nsgfb, nsgfc, primitives, &
                                 buffer1, buffer2)

      INTEGER, INTENT(IN)                                :: ncoa, ncob, ncoc, ncod, &
                                                            nsoa, nsob, nsoc, nsod, &
                                                            nl_a, nl_b, nl_c, nl_d
      REAL(dp), DIMENSION(ncoa*ncob*ncoc*ncod), INTENT(IN) :: work_canon
      INTEGER, INTENT(IN)                                :: permutation(4)
      REAL(dp), DIMENSION(ncoa, nsoa), INTENT(IN)        :: angular_a
      REAL(dp), DIMENSION(ncob, nsob), INTENT(IN)        :: angular_b
      REAL(dp), DIMENSION(ncoc, nsoc), INTENT(IN)        :: angular_c
      REAL(dp), DIMENSION(ncod, nsod), INTENT(IN)        :: angular_d
      REAL(dp), INTENT(IN)                               :: weight_a(nl_a), weight_b(nl_b), &
                                                            weight_c(nl_c), weight_d(nl_d)
      INTEGER, INTENT(IN)                                :: nsgfa, nsgfb, nsgfc
      REAL(dp), INTENT(INOUT) :: primitives(nsgfa, nsgfb, nsgfc, *)
      REAL(dp), DIMENSION(ncoa*ncob*ncoc*ncod)           :: buffer1, buffer2

#if !defined(__LIBINT)
      MARK_USED(ncoa)
      MARK_USED(ncob)
      MARK_USED(ncoc)
      MARK_USED(ncod)
      MARK_USED(nsoa)
      MARK_USED(nsob)
      MARK_USED(nsoc)
      MARK_USED(nsod)
      MARK_USED(nl_a)
      MARK_USED(nl_b)
      MARK_USED(nl_c)
      MARK_USED(nl_d)
      MARK_USED(work_canon)
      MARK_USED(permutation)
      MARK_USED(angular_a)
      MARK_USED(angular_b)
      MARK_USED(angular_c)
      MARK_USED(angular_d)
      MARK_USED(weight_a)
      MARK_USED(weight_b)
      MARK_USED(weight_c)
      MARK_USED(weight_d)
      MARK_USED(nsgfa)
      MARK_USED(nsgfb)
      MARK_USED(nsgfc)
      MARK_USED(primitives(1, 1, 1, 1))
      MARK_USED(buffer1)
      MARK_USED(buffer2)
      CPABORT("HFX requires a CP2K build with libint.")
#else
      INTEGER                                            :: cs(4), cs_q(4), i, j, n_active, &
                                                            n_found, nc_orig(4), nc_q(4), &
                                                            ns_orig(4), out_buf, p_axes(2), q(4), &
                                                            r, u, v
      REAL(dp)                                           :: s2p(3, 3)

      IF (ncoa == 1 .AND. ncob == 1 .AND. ncoc == 1 .AND. ncod == 1) THEN
         IF (nl_a == 1 .AND. nl_b == 1 .AND. nl_c == 1 .AND. nl_d == 1) THEN
            primitives(1, 1, 1, 1) = primitives(1, 1, 1, 1) + &
                                     (((weight_d(1)*weight_c(1))*weight_b(1))*weight_a(1))*work_canon(1)
         ELSE
            CALL contract_ssss(nl_a, nl_b, nl_c, nl_d, work_canon(1), &
                               weight_a, weight_b, weight_c, weight_d, &
                               nsgfa, nsgfb, nsgfc, primitives)
         END IF
         RETURN
      END IF

      n_active = MERGE(1, 0, ncoa > 1) + MERGE(1, 0, ncob > 1) + &
                 MERGE(1, 0, ncoc > 1) + MERGE(1, 0, ncod > 1)

      IF (n_active == 1) THEN
         #:for nc_i, ns_i, ang_i, s_i in axis_info
            IF (${nc_i}$ > 1 .AND. ${nc_i}$ <= nc_sparse_max) THEN
               CALL contract_1axis(${s_i}$, nsoa, nsob, nsoc, nsod, ${nc_i}$, ${ns_i}$, &
                                   nl_a, nl_b, nl_c, nl_d, work_canon, ${ang_i}$, &
                                   weight_a, weight_b, weight_c, weight_d, &
                                   nsgfa, nsgfb, nsgfc, primitives)
               RETURN
            END IF
         #:endfor
      END IF

      ! Libint C-order (p1, p2, p3, p4) has Fortran column-major axes q = (p4, p3, p2, p1).
      q = [permutation(4), permutation(3), permutation(2), permutation(1)]
      nc_orig = [ncoa, ncob, ncoc, ncod]

      IF (MAX(ncoa, ncob, ncoc, ncod) == 3) THEN
         IF (n_active == 2) THEN
            n_found = 0
            DO r = 1, 4
               IF (nc_orig(q(r)) == 3) THEN
                  n_found = n_found + 1
                  p_axes(n_found) = q(r)
               END IF
            END DO
            u = p_axes(1)
            v = p_axes(2)
            IF (u < v) THEN
               CALL dispatch_2p(u, v, ncoa, ncob, ncoc, ncod, nl_a, nl_b, nl_c, nl_d, &
                                work_canon, angular_a, angular_b, angular_c, angular_d, &
                                weight_a, weight_b, weight_c, weight_d, &
                                nsgfa, nsgfb, nsgfc, primitives)
            ELSE
               DO j = 1, 3
                  DO i = 1, 3
                     s2p(j, i) = work_canon(i + 3*(j - 1))
                  END DO
               END DO
               CALL dispatch_2p(v, u, ncoa, ncob, ncoc, ncod, nl_a, nl_b, nl_c, nl_d, &
                                s2p, angular_a, angular_b, angular_c, angular_d, &
                                weight_a, weight_b, weight_c, weight_d, &
                                nsgfa, nsgfb, nsgfc, primitives)
            END IF
         ELSE
            nc_q = nc_orig(q)
            cs_q = [1, nc_q(1), nc_q(1)*nc_q(2), nc_q(1)*nc_q(2)*nc_q(3)]
            DO r = 1, 4
               cs(q(r)) = cs_q(r)
            END DO
            CALL contract_sp_canon(ncoa, ncob, ncoc, ncod, cs, nl_a, nl_b, nl_c, nl_d, work_canon, &
                                   angular_a, angular_b, angular_c, angular_d, &
                                   weight_a, weight_b, weight_c, weight_d, &
                                   nsgfa, nsgfb, nsgfc, primitives)
         END IF
         RETURN
      END IF

      ns_orig = [nsoa, nsob, nsoc, nsod]
      CALL transform_c2s_canonical(nc_orig, ns_orig, permutation, work_canon, &
                                   angular_a, angular_b, angular_c, angular_d, &
                                   buffer1, buffer2, out_buf)
      IF (out_buf == 1) THEN
         CALL accumulate_spherical(nsoa, nsob, nsoc, nsod, nl_a, nl_b, nl_c, nl_d, &
                                   weight_a, weight_b, weight_c, weight_d, &
                                   nsgfa, nsgfb, nsgfc, buffer1, primitives)
      ELSE
         CALL accumulate_spherical(nsoa, nsob, nsoc, nsod, nl_a, nl_b, nl_c, nl_d, &
                                   weight_a, weight_b, weight_c, weight_d, &
                                   nsgfa, nsgfb, nsgfc, buffer2, primitives)
      END IF
#endif

   END SUBROUTINE contract_canonical

! **************************************************************************************************
!> \brief Transform a canonical Cartesian block to an original-order spherical block.
!> \param nc_orig Cartesian sizes in original A,B,C,D order
!> \param ns_orig Spherical sizes in original A,B,C,D order
!> \param permutation Original center index for each Libint canonical center
!> \param src_canon Canonical Cartesian integral block
!> \param angular_a Cartesian-to-spherical transformation on center A
!> \param angular_b Cartesian-to-spherical transformation on center B
!> \param angular_c Cartesian-to-spherical transformation on center C
!> \param angular_d Cartesian-to-spherical transformation on center D
!> \param buf1 Scratch buffer (must not alias src_canon)
!> \param buf2 Scratch buffer (must not alias src_canon)
!> \param out_buf Which buffer holds the output spherical block (1 or 2)
! **************************************************************************************************
   SUBROUTINE transform_c2s_canonical(nc_orig, ns_orig, permutation, src_canon, &
                                      angular_a, angular_b, angular_c, angular_d, &
                                      buf1, buf2, out_buf)
      INTEGER, INTENT(IN)                                :: nc_orig(4), ns_orig(4), permutation(4)
      REAL(dp), INTENT(IN)                               :: src_canon(*)
      REAL(dp), DIMENSION(nc_orig(1), ns_orig(1)), &
         INTENT(IN)                                      :: angular_a
      REAL(dp), DIMENSION(nc_orig(2), ns_orig(2)), &
         INTENT(IN)                                      :: angular_b
      REAL(dp), DIMENSION(nc_orig(3), ns_orig(3)), &
         INTENT(IN)                                      :: angular_c
      REAL(dp), DIMENSION(nc_orig(4), ns_orig(4)), &
         INTENT(IN)                                      :: angular_d
      REAL(dp), INTENT(INOUT)                            :: buf1(*), buf2(*)
      INTEGER, INTENT(OUT)                               :: out_buf

#if !defined(__LIBINT)
      MARK_USED(nc_orig)
      MARK_USED(ns_orig)
      MARK_USED(permutation)
      MARK_USED(src_canon(1))
      MARK_USED(angular_a)
      MARK_USED(angular_b)
      MARK_USED(angular_c)
      MARK_USED(angular_d)
      MARK_USED(buf1(1))
      MARK_USED(buf2(1))
      out_buf = 1
      CPABORT("HFX requires a CP2K build with libint.")
#else
      INTEGER                                            :: buf, cs(4), cs_q(4), d(4), last_orig, &
                                                            max_nc, nc_q(4), nc_r, ni, no, &
                                                            ns_q(4), ns_r, pass, q(4), r, t
      LOGICAL                                            :: needs_reorder

      q = [permutation(4), permutation(3), permutation(2), permutation(1)]
      max_nc = MAXVAL(nc_orig)
      IF (max_nc == 1) THEN
         buf1(1) = src_canon(1)
         out_buf = 1
         RETURN
      END IF

      IF (max_nc == 3) THEN
         nc_q = nc_orig(q)
         cs_q = [1, nc_q(1), nc_q(1)*nc_q(2), nc_q(1)*nc_q(2)*nc_q(3)]
         DO r = 1, 4
            cs(q(r)) = cs_q(r)
         END DO
         CALL transform_sp_canonical(nc_orig(1), nc_orig(2), nc_orig(3), nc_orig(4), cs, &
                                     src_canon, angular_a, angular_b, angular_c, angular_d, buf1)
         out_buf = 1
         RETURN
      END IF

      ! Transform compressing axes (d, f, g, ...) before p axes to minimize intermediate size.
      d = nc_orig(q)
      ns_q = ns_orig(q)
      buf = 0
      DO pass = 1, 2
         DO r = 4, 1, -1
            nc_r = d(r)
            IF (pass == 1 .AND. nc_r <= 3) CYCLE
            IF (pass == 2 .AND. nc_r /= 3) CYCLE
            ns_r = ns_q(r)
            ni = 1
            DO t = 1, r - 1
               ni = ni*d(t)
            END DO
            no = 1
            DO t = r + 1, 4
               no = no*d(t)
            END DO
            SELECT CASE (q(r))
            CASE (1)
               $:emit_canon_stage("angular_a")
            CASE (2)
               $:emit_canon_stage("angular_b")
            CASE (3)
               $:emit_canon_stage("angular_c")
            CASE (4)
               $:emit_canon_stage("angular_d")
            END SELECT
            d(r) = ns_r
         END DO
      END DO

      ! Skip reordering when all non-s axes are already in ascending original center order.
      needs_reorder = .FALSE.
      last_orig = 0
      DO r = 1, 4
         IF (ns_q(r) > 1) THEN
            IF (q(r) < last_orig) THEN
               needs_reorder = .TRUE.
               EXIT
            END IF
            last_orig = q(r)
         END IF
      END DO
      IF (needs_reorder) THEN
         IF (buf == 1) THEN
            CALL reorder_sph_block(buf1, buf2, ns_orig, q)
            buf = 2
         ELSE
            CALL reorder_sph_block(buf2, buf1, ns_orig, q)
            buf = 1
         END IF
      END IF
      out_buf = buf
#endif
   END SUBROUTINE transform_c2s_canonical

! **************************************************************************************************
!> \brief Accumulate ket radial contractions of a spherical block into a contiguous stage buffer.
!> \param n_abc Product nsoa*nsob*nsoc (unit-stride leading extent)
!> \param nsod Number of spherical functions on center D
!> \param nl_c Number of contractions on center C
!> \param nl_d Number of contractions on center D
!> \param weight_c Radial weights for the current primitive on center C
!> \param weight_d Radial weights for the current primitive on center D
!> \param sph Original-order spherical block of shape (n_abc, nsod)
!> \param stage Contiguous stage buffer of shape (n_abc, nl_c, nsod, nl_d)
!> \param first_hit Overwrite stage instead of accumulating when true
! **************************************************************************************************
   PURE SUBROUTINE accumulate_ket_stage(n_abc, nsod, nl_c, nl_d, weight_c, weight_d, &
                                        sph, stage, first_hit)
      INTEGER, INTENT(IN)                                :: n_abc, nsod, nl_c, nl_d
      REAL(dp), INTENT(IN)                               :: weight_c(nl_c), weight_d(nl_d), &
                                                            sph(n_abc, nsod)
      REAL(dp), INTENT(INOUT)                            :: stage(n_abc, nl_c, nsod, nl_d)
      LOGICAL, INTENT(IN)                                :: first_hit

      INTEGER                                            :: jc, jd, md
      REAL(dp)                                           :: w_cd, w_d

      IF (first_hit) THEN
         DO jd = 1, nl_d
            w_d = weight_d(jd)
            DO md = 1, nsod
               DO jc = 1, nl_c
                  w_cd = w_d*weight_c(jc)
                  IF (ABS(w_cd) <= 0.0_dp) THEN
                     stage(1:n_abc, jc, md, jd) = 0.0_dp
                  ELSE
                     stage(1:n_abc, jc, md, jd) = w_cd*sph(1:n_abc, md)
                  END IF
               END DO
            END DO
         END DO
      ELSE
         DO jd = 1, nl_d
            w_d = weight_d(jd)
            IF (ABS(w_d) <= 0.0_dp) CYCLE
            DO md = 1, nsod
               DO jc = 1, nl_c
                  w_cd = w_d*weight_c(jc)
                  IF (ABS(w_cd) <= 0.0_dp) CYCLE
                  stage(1:n_abc, jc, md, jd) = stage(1:n_abc, jc, md, jd) + w_cd*sph(1:n_abc, md)
               END DO
            END DO
         END DO
      END IF
   END SUBROUTINE accumulate_ket_stage

! **************************************************************************************************
!> \brief Dispatch radial accumulation for a transformed original-order spherical block.
!> \param nsoa ...
!> \param nsob ...
!> \param nsoc ...
!> \param nsod ...
!> \param nl_a ...
!> \param nl_b ...
!> \param nl_c ...
!> \param nl_d ...
!> \param weight_a ...
!> \param weight_b ...
!> \param weight_c ...
!> \param weight_d ...
!> \param nsgfa ...
!> \param nsgfb ...
!> \param nsgfc ...
!> \param sph ...
!> \param primitives ...
! **************************************************************************************************
   SUBROUTINE accumulate_spherical(nsoa, nsob, nsoc, nsod, nl_a, nl_b, nl_c, nl_d, &
                                   weight_a, weight_b, weight_c, weight_d, &
                                   nsgfa, nsgfb, nsgfc, sph, primitives)
      INTEGER, INTENT(IN)                                :: nsoa, nsob, nsoc, nsod, nl_a, nl_b, &
                                                            nl_c, nl_d
      REAL(dp), INTENT(IN)                               :: weight_a(nl_a), weight_b(nl_b), &
                                                            weight_c(nl_c), weight_d(nl_d)
      INTEGER, INTENT(IN)                                :: nsgfa, nsgfb, nsgfc
      REAL(dp), INTENT(IN)                               :: sph(*)
      REAL(dp), INTENT(INOUT)                            :: primitives(*)

#if !defined(__LIBINT)
      MARK_USED(nsoa)
      MARK_USED(nsob)
      MARK_USED(nsoc)
      MARK_USED(nsod)
      MARK_USED(nl_a)
      MARK_USED(nl_b)
      MARK_USED(nl_c)
      MARK_USED(nl_d)
      MARK_USED(weight_a)
      MARK_USED(weight_b)
      MARK_USED(weight_c)
      MARK_USED(weight_d)
      MARK_USED(nsgfa)
      MARK_USED(nsgfb)
      MARK_USED(nsgfc)
      MARK_USED(sph(1))
      MARK_USED(primitives(1))
      CPABORT("HFX requires a CP2K build with libint.")
#else
      SELECT CASE (nsoa)
      CASE (1)
         CALL accumulate_s(nsob, nsoc, nsod, nl_a, nl_b, nl_c, nl_d, &
                           weight_a, weight_b, weight_c, weight_d, &
                           nsgfa, nsgfb, nsgfc, sph, primitives)
      CASE (3)
         CALL accumulate_p(nsob, nsoc, nsod, nl_a, nl_b, nl_c, nl_d, &
                           weight_a, weight_b, weight_c, weight_d, &
                           nsgfa, nsgfb, nsgfc, sph, primitives)
      CASE (5)
         CALL accumulate_d(nsob, nsoc, nsod, nl_a, nl_b, nl_c, nl_d, &
                           weight_a, weight_b, weight_c, weight_d, &
                           nsgfa, nsgfb, nsgfc, sph, primitives)
      CASE DEFAULT
         CALL accumulate_hi(nsoa, nsob, nsoc, nsod, nl_a, nl_b, nl_c, nl_d, &
                            weight_a, weight_b, weight_c, weight_d, &
                            nsgfa, nsgfb, nsgfc, sph, primitives)
      END SELECT
#endif
   END SUBROUTINE accumulate_spherical

#if defined(__LIBINT)

! **************************************************************************************************
!> \brief Reorder a compact spherical block from canonical Fortran order q to original A,B,C,D order.
!> \param src Input spherical block in canonical axis order q
!> \param dst Output spherical block in original A,B,C,D column-major order
!> \param ns_orig Spherical sizes in original A,B,C,D order
!> \param q Original center index for each axis of src
! **************************************************************************************************
   PURE SUBROUTINE reorder_sph_block(src, dst, ns_orig, q)
      REAL(dp), INTENT(IN)                               :: src(*)
      REAL(dp), INTENT(OUT)                              :: dst(*)
      INTEGER, INTENT(IN)                                :: ns_orig(4), q(4)

      INTEGER                                            :: cs_q(4), idst, ma, mb, mc, md, nsa, &
                                                            nsb, nsc, nsd, p1, p2, p3, r, ss(4), &
                                                            ss1, ss2, ss3, ss4

      cs_q(1) = 1
      cs_q(2) = ns_orig(q(1))
      cs_q(3) = cs_q(2)*ns_orig(q(2))
      cs_q(4) = cs_q(3)*ns_orig(q(3))
      DO r = 1, 4
         ss(q(r)) = cs_q(r)
      END DO
      nsa = ns_orig(1)
      nsb = ns_orig(2)
      nsc = ns_orig(3)
      nsd = ns_orig(4)
      ss1 = ss(1)
      ss2 = ss(2)
      ss3 = ss(3)
      ss4 = ss(4)

      #:def emit_sph_reorder(mode)
         DO md = 0, nsd - 1
            p3 = 1 + md*ss4
            DO mc = 0, nsc - 1
               p2 = p3 + mc*ss3
               DO mb = 0, nsb - 1
                  p1 = p2 + mb*ss2
                  #:if mode == "unit"
                     dst(idst + 1:idst + nsa) = src(p1:p1 + nsa - 1)
                     idst = idst + nsa
                  #:elif mode == "s1"
                     idst = idst + 1
                     dst(idst) = src(p1)
                  #:elif mode == "fixed3"
                     dst(idst + 1) = src(p1)
                     dst(idst + 2) = src(p1 + ss1)
                     dst(idst + 3) = src(p1 + 2*ss1)
                     idst = idst + 3
                  #:elif mode == "fixed5"
                     dst(idst + 1) = src(p1)
                     dst(idst + 2) = src(p1 + ss1)
                     dst(idst + 3) = src(p1 + 2*ss1)
                     dst(idst + 4) = src(p1 + 3*ss1)
                     dst(idst + 5) = src(p1 + 4*ss1)
                     idst = idst + 5
                  #:else
                     DO ma = 1, nsa
                        idst = idst + 1
                        dst(idst) = src(p1)
                        p1 = p1 + ss1
                     END DO
                  #:endif
               END DO
            END DO
         END DO
      #:enddef

      idst = 0
      IF (ss1 == 1) THEN
         $:emit_sph_reorder("unit")
      ELSE IF (nsa == 1) THEN
         $:emit_sph_reorder("s1")
      ELSE IF (nsa == 3) THEN
         $:emit_sph_reorder("fixed3")
      ELSE IF (nsa == 5) THEN
         $:emit_sph_reorder("fixed5")
      ELSE
         $:emit_sph_reorder("generic")
      END IF
   END SUBROUTINE reorder_sph_block

! **************************************************************************************************
!> \brief Dispatch two-p contraction for an ordered pair of active centers u < v.
!> \param u Inner active p-center index (1..3)
!> \param v Outer active p-center index (2..4, v > u)
!> \param ncoa ...
!> \param ncob ...
!> \param ncoc ...
!> \param ncod ...
!> \param nl_a ...
!> \param nl_b ...
!> \param nl_c ...
!> \param nl_d ...
!> \param src ...
!> \param angular_a ...
!> \param angular_b ...
!> \param angular_c ...
!> \param angular_d ...
!> \param weight_a ...
!> \param weight_b ...
!> \param weight_c ...
!> \param weight_d ...
!> \param nsgfa ...
!> \param nsgfb ...
!> \param nsgfc ...
!> \param primitives ...
! **************************************************************************************************
   PURE SUBROUTINE dispatch_2p(u, v, ncoa, ncob, ncoc, ncod, nl_a, nl_b, nl_c, nl_d, src, &
                               angular_a, angular_b, angular_c, angular_d, &
                               weight_a, weight_b, weight_c, weight_d, &
                               nsgfa, nsgfb, nsgfc, primitives)
      INTEGER, INTENT(IN)                                :: u, v, ncoa, ncob, ncoc, ncod, nl_a, &
                                                            nl_b, nl_c, nl_d
      REAL(dp), INTENT(IN)                               :: src(3, 3), angular_a(ncoa, ncoa), &
                                                            angular_b(ncob, ncob), &
                                                            angular_c(ncoc, ncoc), &
                                                            angular_d(ncod, ncod), weight_a(nl_a), &
                                                            weight_b(nl_b), weight_c(nl_c), &
                                                            weight_d(nl_d)
      INTEGER, INTENT(IN)                                :: nsgfa, nsgfb, nsgfc
      REAL(dp), INTENT(INOUT)                            :: primitives(*)

      #:for u_i, v_i, ang_u, s_u, ang_v, s_v in pairs_2p[:-1]
         IF (u == ${u_i}$ .AND. v == ${v_i}$) THEN
            CALL contract_2p(${s_u}$, ${s_v}$, ncoa, ncob, ncoc, ncod, &
                             nl_a, nl_b, nl_c, nl_d, src, ${ang_u}$, ${ang_v}$, &
                             weight_a, weight_b, weight_c, weight_d, &
                             nsgfa, nsgfb, nsgfc, primitives)
            RETURN
         END IF
      #:endfor
      CALL contract_2p(${pairs_2p[-1][3]}$, ${pairs_2p[-1][5]}$, ncoa, ncob, ncoc, ncod, &
                       nl_a, nl_b, nl_c, nl_d, src, ${pairs_2p[-1][2]}$, ${pairs_2p[-1][4]}$, &
                       weight_a, weight_b, weight_c, weight_d, &
                       nsgfa, nsgfb, nsgfc, primitives)
   END SUBROUTINE dispatch_2p

! **************************************************************************************************
!> \brief Contracted (s, s, s, s) quartet accumulation.
!> \param na ...
!> \param nb ...
!> \param nc_l ...
!> \param nd_l ...
!> \param val ...
!> \param wa ...
!> \param wb ...
!> \param wc ...
!> \param wd ...
!> \param na_s ...
!> \param nb_s ...
!> \param nc_s ...
!> \param prim ...
! **************************************************************************************************
   PURE SUBROUTINE contract_ssss(na, nb, nc_l, nd_l, val, wa, wb, wc, wd, na_s, nb_s, nc_s, prim)
      INTEGER, INTENT(IN)                                :: na, nb, nc_l, nd_l
      REAL(dp), INTENT(IN)                               :: val, wa(na), wb(nb), wc(nc_l), wd(nd_l)
      INTEGER, INTENT(IN)                                :: na_s, nb_s, nc_s
      REAL(dp), INTENT(INOUT)                            :: prim(*)

      INTEGER                                            :: ja, jb, jc, jd, ob, oc, od, s1, s2, s3
      REAL(dp)                                           :: w2, w3

      s1 = na_s
      s2 = na_s*nb_s
      s3 = s2*nc_s
      DO jd = 1, nd_l
         od = 1 + (jd - 1)*s3
         DO jc = 1, nc_l
            oc = od + (jc - 1)*s2
            w2 = (wd(jd)*wc(jc))*val
            DO jb = 1, nb
               ob = oc + (jb - 1)*s1
               w3 = w2*wb(jb)
               DO ja = 0, na - 1
                  prim(ob + ja) = prim(ob + ja) + w3*wa(ja + 1)
               END DO
            END DO
         END DO
      END DO
   END SUBROUTINE contract_ssss

! **************************************************************************************************
!> \brief Outer/middle-axis 1D Cartesian-to-spherical transform for p and d shells (ni >= 2).
!> \param ni Leading inner extent (product of untransformed inner axes)
!> \param nc Cartesian basis size on the transformed axis
!> \param ns Spherical basis size on the transformed axis
!> \param no Trailing outer extent (product of already-transformed outer axes)
!> \param src Input tensor of shape (ni, nc, no)
!> \param tmat Cartesian-to-spherical transformation matrix (nc, ns)
!> \param dst Output tensor of shape (ni, ns, no)
! **************************************************************************************************
   PURE SUBROUTINE transform_outer(ni, nc, ns, no, src, tmat, dst)
      INTEGER, INTENT(IN)                                :: ni, nc, ns, no
      REAL(dp), INTENT(IN)                               :: src(ni, nc, no), tmat(nc, ns)
      REAL(dp), INTENT(OUT)                              :: dst(ni, ns, no)

      INTEGER                                            :: i, j

      SELECT CASE (nc)
         $:emit_sparse_outer(sparse_pd, 10)
      CASE DEFAULT
         CALL transform_outer_fg(ni, nc, ns, no, src, tmat, dst)
      END SELECT
   END SUBROUTINE transform_outer

! **************************************************************************************************
!> \brief Outer/middle-axis 1D Cartesian-to-spherical transform for f, g, and l >= 5 shells.
!> \param ni Leading inner extent (product of untransformed inner axes)
!> \param nc Cartesian basis size on the transformed axis
!> \param ns Spherical basis size on the transformed axis
!> \param no Trailing outer extent (product of already-transformed outer axes)
!> \param src Input tensor of shape (ni, nc, no)
!> \param tmat Cartesian-to-spherical transformation matrix (nc, ns)
!> \param dst Output tensor of shape (ni, ns, no)
! **************************************************************************************************
   PURE SUBROUTINE transform_outer_fg(ni, nc, ns, no, src, tmat, dst)
      INTEGER, INTENT(IN)                                :: ni, nc, ns, no
      REAL(dp), INTENT(IN)                               :: src(ni, nc, no), tmat(nc, ns)
      REAL(dp), INTENT(OUT)                              :: dst(ni, ns, no)

      INTEGER                                            :: i, j, k, m
      REAL(dp)                                           :: c1

      SELECT CASE (nc)
         $:emit_sparse_outer(sparse_fg, 10)
      CASE DEFAULT
         DO j = 1, no
            DO m = 1, ns
               c1 = tmat(1, m)
               DO i = 1, ni
                  dst(i, m, j) = src(i, 1, j)*c1
               END DO
               DO k = 2, nc
                  c1 = tmat(k, m)
                  IF (ABS(c1) <= 0.0_dp) CYCLE
                  DO i = 1, ni
                     dst(i, m, j) = dst(i, m, j) + src(i, k, j)*c1
                  END DO
               END DO
            END DO
         END DO
      END SELECT
   END SUBROUTINE transform_outer_fg

! **************************************************************************************************
!> \brief Innermost-axis 1D Cartesian-to-spherical transform (ni == 1).
!> \param nc ...
!> \param ns ...
!> \param no ...
!> \param src ...
!> \param tmat ...
!> \param dst ...
! **************************************************************************************************
   PURE SUBROUTINE transform_first(nc, ns, no, src, tmat, dst)
      INTEGER, INTENT(IN)                                :: nc, ns, no
      REAL(dp), INTENT(IN)                               :: src(nc, no), tmat(nc, ns)
      REAL(dp), INTENT(OUT)                              :: dst(ns, no)

      INTEGER                                            :: j, k, m
      REAL(dp)                                           :: acc

      SELECT CASE (nc)
         #:for nc_v, rows in sparse_all
            CASE (${nc_v}$)
            DO j = 1, no
               #:for m_idx, ks in enumerate(rows, start=1)
                  dst(${m_idx}$, j) = ${" + ".join([f"src({k}, j)*tmat({k}, {m_idx})" for k in ks])}$
               #:endfor
            END DO
         #:endfor
      CASE DEFAULT
         DO j = 1, no
            DO m = 1, ns
               acc = 0.0_dp
               DO k = 1, nc
                  acc = acc + src(k, j)*tmat(k, m)
               END DO
               dst(m, j) = acc
            END DO
         END DO
      END SELECT
   END SUBROUTINE transform_first

! **************************************************************************************************
!> \brief Fused transform and accumulation for quartets with a single non-s axis (p..g).
!> \param s_m Linear stride in prim along the active spherical axis (1, na_s, na_s*nb_s, or na_s*nb_s*nc_s)
!> \param nsa ...
!> \param nsb ...
!> \param nsc ...
!> \param nsd ...
!> \param nc ...
!> \param ns ...
!> \param na ...
!> \param nb ...
!> \param nc_l ...
!> \param nd_l ...
!> \param src ...
!> \param tmat ...
!> \param wa ...
!> \param wb ...
!> \param wc ...
!> \param wd ...
!> \param na_s Leading dimension of primitives along axis A
!> \param nb_s Leading dimension of primitives along axis B
!> \param nc_s Leading dimension of primitives along axis C
!> \param prim ...
! **************************************************************************************************
   PURE SUBROUTINE contract_1axis(s_m, nsa, nsb, nsc, nsd, nc, ns, na, nb, nc_l, nd_l, &
                                  src, tmat, wa, wb, wc, wd, na_s, nb_s, nc_s, prim)
      INTEGER, INTENT(IN)                                :: s_m, nsa, nsb, nsc, nsd, nc, ns, &
                                                            na, nb, nc_l, nd_l
      REAL(dp), INTENT(IN)                               :: src(nc), tmat(nc, ns), wa(na), &
                                                            wb(nb), wc(nc_l), wd(nd_l)
      INTEGER, INTENT(IN)                                :: na_s, nb_s, nc_s
      REAL(dp), INTENT(INOUT)                            :: prim(*)

      INTEGER                                            :: base, ja, jb, jc, jd, m, ob, oc, od, &
                                                            s_a, s_b, s_c, s_d
      REAL(dp)                                           :: tmp(ns_sparse_max), w, w2, w3

      SELECT CASE (nc)
         #:for nc_v, rows in sparse_all
            CASE (${nc_v}$)
            #:for m_idx, ks in enumerate(rows, start=1)
               tmp(${m_idx}$) = ${" + ".join([f"src({k})*tmat({k}, {m_idx})" for k in ks])}$
            #:endfor
         #:endfor
      END SELECT

      IF (na == 1 .AND. nb == 1 .AND. nc_l == 1 .AND. nd_l == 1) THEN
         w = ((wd(1)*wc(1))*wb(1))*wa(1)
         IF (s_m == 1) THEN
            prim(1:ns) = prim(1:ns) + w*tmp(1:ns)
         ELSE
            DO m = 0, ns - 1
               prim(1 + m*s_m) = prim(1 + m*s_m) + w*tmp(m + 1)
            END DO
         END IF
         RETURN
      END IF

      s_a = nsa
      s_b = nsb*na_s
      s_c = nsc*na_s*nb_s
      s_d = nsd*na_s*nb_s*nc_s
      #:def emit_1axis_unit(k_fixed)
         DO jd = 1, nd_l
            od = 1 + (jd - 1)*s_d
            DO jc = 1, nc_l
               oc = od + (jc - 1)*s_c
               w2 = wd(jd)*wc(jc)
               DO jb = 1, nb
                  ob = oc + (jb - 1)*s_b
                  w3 = w2*wb(jb)
                  DO ja = 1, na
                     #:if k_fixed > 0
                        base = ob + (ja - 1)*${k_fixed}$
                        w = w3*wa(ja)
                        #:for i in range(k_fixed)
                           prim(base + ${i}$) = prim(base + ${i}$) + w*tmp(${i + 1}$)
                        #:endfor
                     #:else
                        base = ob + (ja - 1)*s_a
                        w = w3*wa(ja)
                        prim(base:base + ns - 1) = prim(base:base + ns - 1) + w*tmp(1:ns)
                     #:endif
                  END DO
               END DO
            END DO
         END DO
      #:enddef

      IF (s_m == 1) THEN
         SELECT CASE (ns)
         CASE (3)
            $:emit_1axis_unit(3)
         CASE (5)
            $:emit_1axis_unit(5)
         CASE DEFAULT
            $:emit_1axis_unit(0)
         END SELECT
      ELSE
         DO jd = 1, nd_l
            od = 1 + (jd - 1)*s_d
            DO jc = 1, nc_l
               oc = od + (jc - 1)*s_c
               w2 = wd(jd)*wc(jc)
               DO jb = 1, nb
                  ob = oc + (jb - 1)*s_b
                  w3 = w2*wb(jb)
                  DO ja = 1, na
                     base = ob + (ja - 1)*s_a
                     w = w3*wa(ja)
                     DO m = 0, ns - 1
                        prim(base + m*s_m) = prim(base + m*s_m) + w*tmp(m + 1)
                     END DO
                  END DO
               END DO
            END DO
         END DO
      END IF
   END SUBROUTINE contract_1axis

! **************************************************************************************************
!> \brief Fused contraction for two-p quartets (ppss, psps, pssp, spps, spsp, sspp).
!> \param su Linear stride in prim along the inner active p axis
!> \param sv Linear stride in prim along the outer active p axis
!> \param na_c ...
!> \param nb_c ...
!> \param nc_c ...
!> \param nd_c ...
!> \param na ...
!> \param nb ...
!> \param nc_l ...
!> \param nd_l ...
!> \param src ...
!> \param ang_u ...
!> \param ang_v ...
!> \param wa ...
!> \param wb ...
!> \param wc ...
!> \param wd ...
!> \param na_s Leading dimension of primitives along axis A
!> \param nb_s Leading dimension of primitives along axis B
!> \param nc_s Leading dimension of primitives along axis C
!> \param prim ...
! **************************************************************************************************
   PURE SUBROUTINE contract_2p(su, sv, na_c, nb_c, nc_c, nd_c, na, nb, nc_l, nd_l, &
                               src, ang_u, ang_v, wa, wb, wc, wd, na_s, nb_s, nc_s, prim)
      INTEGER, INTENT(IN)                                :: su, sv, na_c, nb_c, nc_c, nd_c, &
                                                            na, nb, nc_l, nd_l
      REAL(dp), INTENT(IN)                               :: src(3, 3), ang_u(3, 3), ang_v(3, 3), &
                                                            wa(na), wb(nb), wc(nc_l), wd(nd_l)
      INTEGER, INTENT(IN)                                :: na_s, nb_s, nc_s
      REAL(dp), INTENT(INOUT)                            :: prim(*)

      INTEGER                                            :: ja, jb, jc, jd, ob, oc, od, p, p2, &
                                                            p3, s1, s2, s3, sa_l, sb_l, sc_l, &
                                                            sd_l, su2
      REAL(dp)                                           :: u1, u2, u3, v1, v11, v12, v13, v2, &
                                                            v21, v22, v23, v3, v31, v32, v33, &
                                                            w, w2, w3

      u1 = ang_u(2, 1)
      u2 = ang_u(3, 2)
      u3 = ang_u(1, 3)
      v1 = ang_v(2, 1)
      v2 = ang_v(3, 2)
      v3 = ang_v(1, 3)
      #:for j, kj in enumerate(p_perm, start=1)
         #:for i, ki in enumerate(p_perm, start=1)
            v${i}$${j}$ = (src(${ki}$, ${kj}$)*u${i}$)*v${j}$
         #:endfor
      #:endfor
      su2 = 2*su

      s1 = na_s
      s2 = na_s*nb_s
      s3 = s2*nc_s
      sa_l = na_c
      sb_l = nb_c*s1
      sc_l = nc_c*s2
      sd_l = nd_c*s3

      DO jd = 1, nd_l
         od = 1 + (jd - 1)*sd_l
         DO jc = 1, nc_l
            oc = od + (jc - 1)*sc_l
            w2 = wd(jd)*wc(jc)
            DO jb = 1, nb
               ob = oc + (jb - 1)*sb_l
               w3 = w2*wb(jb)
               DO ja = 1, na
                  p = ob + (ja - 1)*sa_l
                  w = w3*wa(ja)
                  #:for j, ptr in [(1, "p"), (2, "p2"), (3, "p3")]
                     #:if j == 2
                        p2 = p + sv
                     #:elif j == 3
                        p3 = p2 + sv
                     #:endif
                     prim(${ptr}$) = prim(${ptr}$) + w*v1${j}$
                     prim(${ptr}$+su) = prim(${ptr}$+su) + w*v2${j}$
                     prim(${ptr}$+su2) = prim(${ptr}$+su2) + w*v3${j}$
                  #:endfor
               END DO
            END DO
         END DO
      END DO
   END SUBROUTINE contract_2p

! **************************************************************************************************
!> \brief Transform a canonical s/p quartet directly into an original-order spherical block.
!> \param na_c ...
!> \param nb_c ...
!> \param nc_c ...
!> \param nd_c ...
!> \param cs Linear strides of original centers A,B,C,D inside src
!> \param src ...
!> \param ang_a ...
!> \param ang_b ...
!> \param ang_c ...
!> \param ang_d ...
!> \param sph Output spherical block in original A,B,C,D column-major order
! **************************************************************************************************
   PURE SUBROUTINE transform_sp_canonical(na_c, nb_c, nc_c, nd_c, cs, src, &
                                          ang_a, ang_b, ang_c, ang_d, sph)
      INTEGER, INTENT(IN)                                :: na_c, nb_c, nc_c, nd_c, cs(4)
      REAL(dp), INTENT(IN) :: src(*), ang_a(na_c, na_c), ang_b(nb_c, nb_c), ang_c(nc_c, nc_c), &
         ang_d(nd_c, nd_c)
      REAL(dp), INTENT(OUT)                              :: sph(*)

      INTEGER, PARAMETER                                 :: perm_p(3) = [2, 3, 1]

      INTEGER                                            :: cs1, cs1_2, idx, mb, mc, md, off_b, &
                                                            off_c, off_d, pb(3), pc(3), pd(3)
      REAL(dp)                                           :: ta(3), tb(3), tc(3), td(3), w2

      #:for ax in ["a", "b", "c", "d"]
         IF (n${ax}$_c == 3) THEN
            #:if ax != "a"
               p${ax}$ = perm_p
            #:endif
            t${ax}$ = [ang_${ax}$ (2, 1), ang_${ax}$ (3, 2), ang_${ax}$ (1, 3)]
         ELSE
            #:if ax != "a"
               p${ax}$ (1) = 1
            #:endif
            t${ax}$ (1) = 1.0_dp
         END IF
      #:endfor

      cs1 = cs(1)
      cs1_2 = 2*cs1
      idx = 0
      DO md = 1, nd_c
         off_d = 1 + (pd(md) - 1)*cs(4)
         DO mc = 1, nc_c
            off_c = off_d + (pc(mc) - 1)*cs(3)
            DO mb = 1, nb_c
               off_b = off_c + (pb(mb) - 1)*cs(2)
               w2 = (tb(mb)*tc(mc))*td(md)
               IF (na_c == 3) THEN
                  sph(idx + 1) = (src(off_b + cs1)*ta(1))*w2
                  sph(idx + 2) = (src(off_b + cs1_2)*ta(2))*w2
                  sph(idx + 3) = (src(off_b)*ta(3))*w2
                  idx = idx + 3
               ELSE
                  idx = idx + 1
                  sph(idx) = src(off_b)*w2
               END IF
            END DO
         END DO
      END DO
   END SUBROUTINE transform_sp_canonical

! **************************************************************************************************
!> \brief Fused contraction for 3-p and 4-p quartets in Libint canonical order.
!> \param na_c ...
!> \param nb_c ...
!> \param nc_c ...
!> \param nd_c ...
!> \param cs Linear strides of original centers A,B,C,D inside src
!> \param na ...
!> \param nb ...
!> \param nc_l ...
!> \param nd_l ...
!> \param src ...
!> \param ang_a ...
!> \param ang_b ...
!> \param ang_c ...
!> \param ang_d ...
!> \param wa ...
!> \param wb ...
!> \param wc ...
!> \param wd ...
!> \param na_s ...
!> \param nb_s ...
!> \param nc_s ...
!> \param prim ...
! **************************************************************************************************
   PURE SUBROUTINE contract_sp_canon(na_c, nb_c, nc_c, nd_c, cs, na, nb, nc_l, nd_l, src, &
                                     ang_a, ang_b, ang_c, ang_d, wa, wb, wc, wd, &
                                     na_s, nb_s, nc_s, prim)
      INTEGER, INTENT(IN)                                :: na_c, nb_c, nc_c, nd_c, cs(4), na, &
                                                            nb, nc_l, nd_l
      REAL(dp), INTENT(IN) :: src(*), ang_a(na_c, na_c), ang_b(nb_c, nb_c), ang_c(nc_c, nc_c), &
         ang_d(nd_c, nd_c), wa(na), wb(nb), wc(nc_l), wd(nd_l)
      INTEGER, INTENT(IN)                                :: na_s, nb_s, nc_s
      REAL(dp), INTENT(INOUT)                            :: prim(*)

      INTEGER, PARAMETER                                 :: perm_p(3) = [2, 3, 1]

      INTEGER                                            :: cs1, cs1_2, mb, mc, md, off_b, off_c, &
                                                            off_d, p, pb(3), pc(3), pc_b, pd(3), &
                                                            pd_b, s1, s2, s3
      REAL(dp)                                           :: sph(81), ta(3), tb(3), tc(3), td(3), &
                                                            w, w2

      IF (na == 1 .AND. nb == 1 .AND. nc_l == 1 .AND. nd_l == 1) THEN
         #:for ax in ["a", "b", "c", "d"]
            IF (n${ax}$_c == 3) THEN
               #:if ax != "a"
                  p${ax}$ = perm_p
               #:endif
               t${ax}$ = [ang_${ax}$ (2, 1), ang_${ax}$ (3, 2), ang_${ax}$ (1, 3)]
            ELSE
               #:if ax != "a"
                  p${ax}$ (1) = 1
               #:endif
               t${ax}$ (1) = 1.0_dp
            END IF
         #:endfor
         s1 = na_s
         s2 = na_s*nb_s
         s3 = s2*nc_s
         cs1 = cs(1)
         cs1_2 = 2*cs1
         w = ((wd(1)*wc(1))*wb(1))*wa(1)
         DO md = 1, nd_c
            off_d = 1 + (pd(md) - 1)*cs(4)
            pd_b = 1 + (md - 1)*s3
            DO mc = 1, nc_c
               off_c = off_d + (pc(mc) - 1)*cs(3)
               pc_b = pd_b + (mc - 1)*s2
               DO mb = 1, nb_c
                  off_b = off_c + (pb(mb) - 1)*cs(2)
                  p = pc_b + (mb - 1)*s1
                  w2 = (tb(mb)*tc(mc))*td(md)
                  IF (na_c == 3) THEN
                     prim(p) = prim(p) + w*((src(off_b + cs1)*ta(1))*w2)
                     prim(p + 1) = prim(p + 1) + w*((src(off_b + cs1_2)*ta(2))*w2)
                     prim(p + 2) = prim(p + 2) + w*((src(off_b)*ta(3))*w2)
                  ELSE
                     prim(p) = prim(p) + w*(src(off_b)*w2)
                  END IF
               END DO
            END DO
         END DO
         RETURN
      END IF

      CALL transform_sp_canonical(na_c, nb_c, nc_c, nd_c, cs, src, &
                                  ang_a, ang_b, ang_c, ang_d, sph)

      IF (na_c == 3) THEN
         CALL accumulate_p(nb_c, nc_c, nd_c, na, nb, nc_l, nd_l, &
                           wa, wb, wc, wd, na_s, nb_s, nc_s, sph, prim)
      ELSE
         CALL accumulate_s(nb_c, nc_c, nd_c, na, nb, nc_l, nd_l, &
                           wa, wb, wc, wd, na_s, nb_s, nc_s, sph, prim)
      END IF
   END SUBROUTINE contract_sp_canon

   #:def emit_fixed_accum_body(k, na_max)
      INTEGER, INTENT(IN)                                :: nsb, nsc, nsd, na, nb, nc_l, nd_l
      REAL(dp), INTENT(IN)                               :: wa(na), wb(nb), wc(nc_l), wd(nd_l)
      INTEGER, INTENT(IN)                                :: na_s, nb_s, nc_s
      REAL(dp), INTENT(IN)                               :: src(${k}$, nsb, nsc, nsd)
      REAL(dp), INTENT(INOUT)                            :: prim(*)

      INTEGER                                            :: ja, jb, jc, jd, mb, mc, md, ob, &
                                                            oc, od, p, pc_b, pd_b, s1, s2, s3, &
                                                            sb_l, sc_l, sd_l
      REAL(dp)                                           :: w, w1, w2, w3, &
                                                            ${", ".join([f"wa{j}" for j in range(1, na_max + 1)])}$

      s1 = na_s
      s2 = na_s*nb_s
      s3 = s2*nc_s
      sb_l = nsb*s1
      sc_l = nsc*s2
      sd_l = nsd*s3

      #:def emit_mb(nsb_fixed, base_expr)
         #:if nsb_fixed > 0
            #:for mb_i in range(1, nsb_fixed + 1)
               #:set pe = base_expr if mb_i == 1 else f"{base_expr} + {mb_i - 1}*s1"
               #:for i in range(k)
                  prim(${pe}$ + ${i}$) = prim(${pe}$ + ${i}$) + w*src(${i + 1}$, ${mb_i}$, mc, md)
               #:endfor
            #:endfor
         #:else
            p = ${base_expr}$
            DO mb = 1, nsb
               prim(p:p + ${k - 1}$) = prim(p:p + ${k - 1}$) + w*src(1:${k}$, mb, mc, md)
               p = p + s1
            END DO
         #:endif
      #:enddef

      #:def emit_nest(nsb_fixed, na_fixed)
         DO jd = 1, nd_l
            od = 1 + (jd - 1)*sd_l
            w1 = wd(jd)
            DO md = 1, nsd
               pd_b = od + (md - 1)*s3
               DO jc = 1, nc_l
                  oc = pd_b + (jc - 1)*sc_l
                  w2 = w1*wc(jc)
                  DO mc = 1, nsc
                     pc_b = oc + (mc - 1)*s2
                     DO jb = 1, nb
                        ob = pc_b + (jb - 1)*sb_l
                        w3 = w2*wb(jb)
                        #:if na_fixed > 0
                           IF (ABS(w3) <= 0.0_dp) CYCLE
                           #:for ja_i in range(1, na_fixed + 1)
                              w = w3*wa${ja_i}$
                              $:emit_mb(nsb_fixed, "ob" if ja_i == 1 else f"ob + {(ja_i - 1)*k}")
                           #:endfor
                        #:else
                           DO ja = 1, na
                              w = w3*wa(ja)
                              IF (ABS(w) <= 0.0_dp) CYCLE
                              $:emit_mb(nsb_fixed, f"ob + (ja - 1)*{k}")
                           END DO
                        #:endif
                     END DO
                  END DO
               END DO
            END DO
         END DO
      #:enddef

      SELECT CASE (nsb)
         #:for nsb_v in [1, 3, 5]
            CASE (${nsb_v}$)
            SELECT CASE (na)
               #:for na_v in range(1, na_max + 1)
                  CASE (${na_v}$)
                  #:for j in range(1, na_v + 1)
                     wa${j}$ = wa(${j}$)
                  #:endfor
                  $:emit_nest(nsb_v, na_v)
               #:endfor
            CASE DEFAULT
               $:emit_nest(nsb_v, 0)
            END SELECT
         #:endfor
      CASE DEFAULT
         $:emit_nest(0, 0)
      END SELECT
   #:enddef

! **************************************************************************************************
!> \brief Accumulate a transformed spherical block with nsa == 3 in L1-tiled column-major order.
!> \param nsb ...
!> \param nsc ...
!> \param nsd ...
!> \param na ...
!> \param nb ...
!> \param nc_l ...
!> \param nd_l ...
!> \param wa ...
!> \param wb ...
!> \param wc ...
!> \param wd ...
!> \param na_s Leading dimension of primitives along axis A
!> \param nb_s Leading dimension of primitives along axis B
!> \param nc_s Leading dimension of primitives along axis C
!> \param src ...
!> \param prim ...
! **************************************************************************************************
   PURE SUBROUTINE accumulate_p(nsb, nsc, nsd, na, nb, nc_l, nd_l, &
                                wa, wb, wc, wd, na_s, nb_s, nc_s, src, prim)
      $:emit_fixed_accum_body(3, 3)
   END SUBROUTINE accumulate_p

! **************************************************************************************************
!> \brief Accumulate a transformed spherical block with nsa == 5 in L1-tiled column-major order.
!> \param nsb ...
!> \param nsc ...
!> \param nsd ...
!> \param na ...
!> \param nb ...
!> \param nc_l ...
!> \param nd_l ...
!> \param wa ...
!> \param wb ...
!> \param wc ...
!> \param wd ...
!> \param na_s Leading dimension of primitives along axis A
!> \param nb_s Leading dimension of primitives along axis B
!> \param nc_s Leading dimension of primitives along axis C
!> \param src ...
!> \param prim ...
! **************************************************************************************************
   PURE SUBROUTINE accumulate_d(nsb, nsc, nsd, na, nb, nc_l, nd_l, &
                                wa, wb, wc, wd, na_s, nb_s, nc_s, src, prim)
      $:emit_fixed_accum_body(5, 1)
   END SUBROUTINE accumulate_d

! **************************************************************************************************
!> \brief Accumulate a transformed spherical block with nsa >= 7 in L1-tiled column-major order.
!> \param nsa ...
!> \param nsb ...
!> \param nsc ...
!> \param nsd ...
!> \param na ...
!> \param nb ...
!> \param nc_l ...
!> \param nd_l ...
!> \param wa ...
!> \param wb ...
!> \param wc ...
!> \param wd ...
!> \param na_s Leading dimension of primitives along axis A
!> \param nb_s Leading dimension of primitives along axis B
!> \param nc_s Leading dimension of primitives along axis C
!> \param src ...
!> \param prim ...
! **************************************************************************************************
   PURE SUBROUTINE accumulate_hi(nsa, nsb, nsc, nsd, na, nb, nc_l, nd_l, &
                                 wa, wb, wc, wd, na_s, nb_s, nc_s, src, prim)
      INTEGER, INTENT(IN)                                :: nsa, nsb, nsc, nsd, na, nb, nc_l, &
                                                            nd_l
      REAL(dp), INTENT(IN)                               :: wa(na), wb(nb), wc(nc_l), wd(nd_l)
      INTEGER, INTENT(IN)                                :: na_s, nb_s, nc_s
      REAL(dp), INTENT(IN)                               :: src(nsa, nsb, nsc, nsd)
      REAL(dp), INTENT(INOUT)                            :: prim(*)

      INTEGER                                            :: ja, jb, jc, jd, ma, mb, mc, md, ob, &
                                                            oc, od, p, pc_b, pd_b, s1, s2, s3, &
                                                            sa_l, sb_l, sc_l, sd_l
      REAL(dp)                                           :: w, w1, w2, w3

      s1 = na_s
      s2 = na_s*nb_s
      s3 = s2*nc_s
      sa_l = nsa
      sb_l = nsb*s1
      sc_l = nsc*s2
      sd_l = nsd*s3

      #:def emit_hi(k)
         DO jd = 1, nd_l
            od = 1 + (jd - 1)*sd_l
            w1 = wd(jd)
            DO md = 1, nsd
               pd_b = od + (md - 1)*s3
               DO jc = 1, nc_l
                  oc = pd_b + (jc - 1)*sc_l
                  w2 = w1*wc(jc)
                  DO mc = 1, nsc
                     pc_b = oc + (mc - 1)*s2
                     DO jb = 1, nb
                        ob = pc_b + (jb - 1)*sb_l
                        w3 = w2*wb(jb)
                        DO ja = 1, na
                           w = w3*wa(ja)
                           p = ob + (ja - 1)*sa_l
                           DO mb = 1, nsb
                              #:if k > 0
                                 prim(p:p + ${k - 1}$) = prim(p:p + ${k - 1}$) + w*src(1:${k}$, mb, mc, md)
                              #:else
                                 DO ma = 1, nsa
                                    prim(p + ma - 1) = prim(p + ma - 1) + w*src(ma, mb, mc, md)
                                 END DO
                              #:endif
                              p = p + s1
                           END DO
                        END DO
                     END DO
                  END DO
               END DO
            END DO
         END DO
      #:enddef

      SELECT CASE (nsa)
      CASE (7)
         $:emit_hi(7)
      CASE (9)
         $:emit_hi(9)
      CASE DEFAULT
         $:emit_hi(0)
      END SELECT
   END SUBROUTINE accumulate_hi

! **************************************************************************************************
!> \brief Accumulate a transformed spherical block with nsa == 1 in monotonic column-major order.
!> \param nsb ...
!> \param nsc ...
!> \param nsd ...
!> \param na ...
!> \param nb ...
!> \param nc_l ...
!> \param nd_l ...
!> \param wa ...
!> \param wb ...
!> \param wc ...
!> \param wd ...
!> \param na_s Leading dimension of primitives along axis A
!> \param nb_s Leading dimension of primitives along axis B
!> \param nc_s Leading dimension of primitives along axis C
!> \param src ...
!> \param prim ...
! **************************************************************************************************
   PURE SUBROUTINE accumulate_s(nsb, nsc, nsd, na, nb, nc_l, nd_l, &
                                wa, wb, wc, wd, na_s, nb_s, nc_s, src, prim)
      INTEGER, INTENT(IN)                                :: nsb, nsc, nsd, na, nb, nc_l, nd_l
      REAL(dp), INTENT(IN)                               :: wa(na), wb(nb), wc(nc_l), wd(nd_l)
      INTEGER, INTENT(IN)                                :: na_s, nb_s, nc_s
      REAL(dp), INTENT(IN)                               :: src(nsb, nsc, nsd)
      REAL(dp), INTENT(INOUT)                            :: prim(*)

      INTEGER                                            :: ja, jb, jc, jd, mb, mc, md, oc, od, &
                                                            p, pc_b, pd_b, s1, s2, s3, sb_l, &
                                                            sc_l, sd_l
      REAL(dp)                                           :: v, w1, w2, w3, wa1, wa2, wa3, wa4

      s1 = na_s
      s2 = na_s*nb_s
      s3 = s2*nc_s
      sb_l = nsb*s1
      sc_l = nsc*s2
      sd_l = nsd*s3

      #:def emit_s_inner(na_mode, mb_expr, p_expr)
         #:if na_mode == 1
            prim(${p_expr}$) = prim(${p_expr}$) + w3*src(${mb_expr}$, mc, md)
         #:elif na_mode > 1
            v = w3*src(${mb_expr}$, mc, md)
            #:for j in range(1, na_mode + 1)
               prim(${p_expr}$ + ${j - 1}$) = prim(${p_expr}$ + ${j - 1}$) + v*wa${j}$
            #:endfor
         #:else
            v = w3*src(${mb_expr}$, mc, md)
            DO ja = 0, na - 1
               prim(${p_expr}$ + ja) = prim(${p_expr}$ + ja) + v*wa(ja + 1)
            END DO
         #:endif
      #:enddef

      #:def emit_acc_s(na_mode, nsb_fixed)
         DO jd = 1, nd_l
            od = 1 + (jd - 1)*sd_l
            #:if na_mode == 1
               w1 = wd(jd)*wa1
            #:else
               w1 = wd(jd)
            #:endif
            DO md = 1, nsd
               pd_b = od + (md - 1)*s3
               DO jc = 1, nc_l
                  oc = pd_b + (jc - 1)*sc_l
                  w2 = w1*wc(jc)
                  DO mc = 1, nsc
                     pc_b = oc + (mc - 1)*s2
                     DO jb = 1, nb
                        p = pc_b + (jb - 1)*sb_l
                        w3 = w2*wb(jb)
                        #:if nsb_fixed > 0
                           #:for mb_i in range(1, nsb_fixed + 1)
                              $:emit_s_inner(na_mode, str(mb_i), "p" if mb_i == 1 else f"p + {mb_i - 1}*s1")
                           #:endfor
                        #:else
                           DO mb = 1, nsb
                              $:emit_s_inner(na_mode, "mb", "p")
                              p = p + s1
                           END DO
                        #:endif
                     END DO
                  END DO
               END DO
            END DO
         END DO
      #:enddef

      SELECT CASE (na)
         #:for na_v in [1, 2, 3, 4]
            CASE (${na_v}$)
            #:for j in range(1, na_v + 1)
               wa${j}$ = wa(${j}$)
            #:endfor
            SELECT CASE (nsb)
               #:for nsb_v in [1, 3, 5]
                  CASE (${nsb_v}$)
                  $:emit_acc_s(na_v, nsb_v)
               #:endfor
            CASE DEFAULT
               $:emit_acc_s(na_v, 0)
            END SELECT
         #:endfor
      CASE DEFAULT
         $:emit_acc_s(0, 0)
      END SELECT
   END SUBROUTINE accumulate_s
#endif

END MODULE hfx_contraction_methods
