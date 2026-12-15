!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief CP2K MLIR Pilot — Region 6 (SCF / OT / Preconditioner) Fortran Bridge
!>        Isolated behind #if defined(__MLIR_PILOT); compiles as zero-overhead fallback stubs
!>        when -DCP2K_USE_MLIR_PILOT=OFF.
! **************************************************************************************************
MODULE qs_ot_mlir
   USE cp_array_utils,                  ONLY: cp_1d_r_p_type
   USE cp_dbcsr_api,                    ONLY: &
        dbcsr_get_info, dbcsr_get_num_blocks, dbcsr_get_occupation, dbcsr_iterator_blocks_left, &
        dbcsr_iterator_next_block, dbcsr_iterator_start, dbcsr_iterator_stop, dbcsr_iterator_type, &
        dbcsr_p_type, dbcsr_type, dbcsr_type_no_symmetry, dbcsr_type_symmetric
   USE cp_dbcsr_contrib,                ONLY: dbcsr_reserve_all_blocks
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_get_default_unit_nr,&
                                              cp_logger_type
   USE input_constants,                 ONLY: ot_precond_full_all,&
                                              ot_precond_full_kinetic,&
                                              ot_precond_full_single,&
                                              ot_precond_full_single_inverse,&
                                              ot_precond_s_inverse,&
                                              ot_precond_solver_inv_chol,&
                                              ot_precond_solver_update
   USE ISO_C_BINDING,                   ONLY: C_ASSOCIATED,&
                                              C_DOUBLE,&
                                              C_INT,&
                                              C_LOC,&
                                              C_NULL_PTR,&
                                              C_PTR
   USE kinds,                           ONLY: dp
   USE message_passing,                 ONLY: mp_comm_type
   USE preconditioner_types,            ONLY: preconditioner_type
   USE qs_mo_types,                     ONLY: get_mo_set,&
                                              mo_set_type
   USE qs_ot_types,                     ONLY: qs_ot_type
#include "./base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'qs_ot_mlir'

   PUBLIC :: ot_mlir_precond_invalidate
   PUBLIC :: ot_mlir_precond_ensure
   PUBLIC :: ot_mlir_hotelling_update
   PUBLIC :: ot_mlir_session_init
   PUBLIC :: ot_mlir_session_set_active
   PUBLIC :: ot_mlir_session_is_active
   PUBLIC :: ot_mlir_session_sync_preconds
   PUBLIC :: ot_mlir_calc_hc
   PUBLIC :: ot_mlir_compute_derivative
   PUBLIC :: ot_mlir_diis_step
   PUBLIC :: ot_mlir_cg_direction
   PUBLIC :: ot_mlir_sd_direction
   PUBLIC :: ot_mlir_take_step
   PUBLIC :: ot_mlir_update_orbitals
   PUBLIC :: ot_mlir_compute_dm
   PUBLIC :: ot_mlir_sync_to_dbcsr

#if defined(__MLIR_PILOT)
   INTEGER(C_INT), PARAMETER :: CP2K_MLIR_OT_PRECOND_NONE = 0_C_INT
   INTEGER(C_INT), PARAMETER :: CP2K_MLIR_OT_PRECOND_SINGLE = 1_C_INT
   INTEGER(C_INT), PARAMETER :: CP2K_MLIR_OT_PRECOND_ALL = 2_C_INT

   TYPE :: dbcsr_blocks_t
      INTEGER(C_INT)                                     :: is_sym = 0_C_INT
      INTEGER(C_INT)                                     :: nblk = 0_C_INT
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:)          :: cb, co, cs, rb, ro, rs
      TYPE(C_PTR), ALLOCATABLE, DIMENSION(:)             :: ptrs
   END TYPE dbcsr_blocks_t

   INTERFACE
      FUNCTION cp2k_mlir_ot_is_enabled() RESULT(res) BIND(C, name="cp2k_mlir_ot_is_enabled")
         IMPORT :: C_INT
         INTEGER(C_INT) :: res
      END FUNCTION cp2k_mlir_ot_is_enabled

      FUNCTION cp2k_mlir_ot_hotelling_enabled() RESULT(res) BIND(C, name="cp2k_mlir_ot_hotelling_enabled")
         IMPORT :: C_INT
         INTEGER(C_INT) :: res
      END FUNCTION cp2k_mlir_ot_hotelling_enabled

      FUNCTION cp2k_mlir_ot_dm_enabled() RESULT(res) BIND(C, name="cp2k_mlir_ot_dm_enabled")
         IMPORT :: C_INT
         INTEGER(C_INT) :: res
      END FUNCTION cp2k_mlir_ot_dm_enabled

      SUBROUTINE cp2k_mlir_ot_precond_destroy(handle) BIND(C, name="cp2k_mlir_ot_precond_destroy")
         IMPORT :: C_PTR
         TYPE(C_PTR), INTENT(INOUT) :: handle
      END SUBROUTINE cp2k_mlir_ot_precond_destroy

      FUNCTION cp2k_mlir_ot_precond_import(handle, f_comm, kind, n_blk_rows, row_blk_size, n_ao, &
                                           is_sym, nblk_loc, row_blk, col_blk, row_off, col_off, &
                                           row_sz, col_sz, blk_ptrs, full_evals, n_occ, occ_evals, &
                                           energy_gap) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_precond_import")
         IMPORT :: C_DOUBLE, C_INT, C_PTR
         TYPE(C_PTR), INTENT(INOUT)        :: handle
         INTEGER(C_INT), VALUE             :: f_comm, kind, n_blk_rows, n_ao, is_sym, nblk_loc, n_occ
         INTEGER(C_INT), INTENT(IN)        :: row_blk_size(*), row_blk(*), col_blk(*)
         INTEGER(C_INT), INTENT(IN)        :: row_off(*), col_off(*), row_sz(*), col_sz(*)
         TYPE(C_PTR), INTENT(IN)           :: blk_ptrs(*)
         TYPE(C_PTR), VALUE                :: full_evals, occ_evals
         REAL(C_DOUBLE), VALUE             :: energy_gap
         INTEGER(C_INT)                    :: res
      END FUNCTION cp2k_mlir_ot_precond_import

      FUNCTION cp2k_mlir_ot_hotelling_update(handle, f_comm, n_blk_rows, row_blk_size, n_ao, &
                                             use_guess, norm_convergence, a_is_sym, a_nblk_loc, &
                                             a_row_blk, a_col_blk, a_row_off, a_col_off, a_row_sz, &
                                             a_col_sz, a_blk_ptrs, x_is_sym, x_nblk_loc, x_row_blk, &
                                             x_col_blk, x_row_off, x_col_off, x_row_sz, x_col_sz, &
                                             x_blk_ptrs) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_hotelling_update")
         IMPORT :: C_DOUBLE, C_INT, C_PTR
         TYPE(C_PTR), INTENT(INOUT)        :: handle
         INTEGER(C_INT), VALUE             :: f_comm, n_blk_rows, n_ao, use_guess
         INTEGER(C_INT), VALUE             :: a_is_sym, a_nblk_loc, x_is_sym, x_nblk_loc
         REAL(C_DOUBLE), VALUE             :: norm_convergence
         INTEGER(C_INT), INTENT(IN)        :: row_blk_size(*)
         INTEGER(C_INT), INTENT(IN)        :: a_row_blk(*), a_col_blk(*), a_row_off(*), a_col_off(*)
         INTEGER(C_INT), INTENT(IN)        :: a_row_sz(*), a_col_sz(*)
         TYPE(C_PTR), INTENT(IN)           :: a_blk_ptrs(*)
         INTEGER(C_INT), INTENT(IN)        :: x_row_blk(*), x_col_blk(*), x_row_off(*), x_col_off(*)
         INTEGER(C_INT), INTENT(IN)        :: x_row_sz(*), x_col_sz(*)
         TYPE(C_PTR), INTENT(IN)           :: x_blk_ptrs(*)
         INTEGER(C_INT)                    :: res
      END FUNCTION cp2k_mlir_ot_hotelling_update

      FUNCTION cp2k_mlir_ot_session_create(f_comm, nspin, n_blk_rows, row_blk_size, n_ao, &
                                           k_per_spin, ot_method_id, diis_m, safer_diis, ds_min, &
                                           eps_taylor, max_taylor, has_unit_metric, &
                                           occupation_precond) RESULT(sess) &
         BIND(C, name="cp2k_mlir_ot_session_create")
         IMPORT :: C_DOUBLE, C_INT, C_PTR
         INTEGER(C_INT), VALUE             :: f_comm, nspin, n_blk_rows, n_ao, ot_method_id
         INTEGER(C_INT), VALUE             :: diis_m, safer_diis, max_taylor, has_unit_metric
         INTEGER(C_INT), VALUE             :: occupation_precond
         INTEGER(C_INT), INTENT(IN)        :: row_blk_size(*), k_per_spin(*)
         REAL(C_DOUBLE), VALUE             :: ds_min, eps_taylor
         TYPE(C_PTR)                       :: sess
      END FUNCTION cp2k_mlir_ot_session_create

      SUBROUTINE cp2k_mlir_ot_session_destroy(session) BIND(C, name="cp2k_mlir_ot_session_destroy")
         IMPORT :: C_PTR
         TYPE(C_PTR), INTENT(INOUT) :: session
      END SUBROUTINE cp2k_mlir_ot_session_destroy

      FUNCTION cp2k_mlir_ot_session_set_s(session, is_sym, nblk_loc, row_blk, col_blk, row_off, &
                                          col_off, row_sz, col_sz, blk_ptrs) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_session_set_s")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE         :: session
         INTEGER(C_INT), VALUE      :: is_sym, nblk_loc
         INTEGER(C_INT), INTENT(IN) :: row_blk(*), col_blk(*), row_off(*), col_off(*)
         INTEGER(C_INT), INTENT(IN) :: row_sz(*), col_sz(*)
         TYPE(C_PTR), INTENT(IN)    :: blk_ptrs(*)
         INTEGER(C_INT)             :: res
      END FUNCTION cp2k_mlir_ot_session_set_s

      FUNCTION cp2k_mlir_ot_session_init_spin(session, ispin, nblk_loc, row_off, col_off, row_sz, &
                                              col_sz, blk_ptrs) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_session_init_spin")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE         :: session
         INTEGER(C_INT), VALUE      :: ispin, nblk_loc
         INTEGER(C_INT), INTENT(IN) :: row_off(*), col_off(*), row_sz(*), col_sz(*)
         TYPE(C_PTR), INTENT(IN)    :: blk_ptrs(*)
         INTEGER(C_INT)             :: res
      END FUNCTION cp2k_mlir_ot_session_init_spin

      SUBROUTINE cp2k_mlir_ot_session_set_precond(session, ispin, precond) &
         BIND(C, name="cp2k_mlir_ot_session_set_precond")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE    :: session, precond
         INTEGER(C_INT), VALUE :: ispin
      END SUBROUTINE cp2k_mlir_ot_session_set_precond

      SUBROUTINE cp2k_mlir_ot_session_set_active(session, active) &
         BIND(C, name="cp2k_mlir_ot_session_set_active")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE    :: session
         INTEGER(C_INT), VALUE :: active
      END SUBROUTINE cp2k_mlir_ot_session_set_active

      FUNCTION cp2k_mlir_ot_session_is_active(session) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_session_is_active")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE :: session
         INTEGER(C_INT)     :: res
      END FUNCTION cp2k_mlir_ot_session_is_active

      FUNCTION cp2k_mlir_ot_calc_hc(session, ispin, is_sym, nblk_loc, row_blk, col_blk, row_off, &
                                    col_off, row_sz, col_sz, blk_ptrs) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_calc_hc")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE         :: session
         INTEGER(C_INT), VALUE      :: ispin, is_sym, nblk_loc
         INTEGER(C_INT), INTENT(IN) :: row_blk(*), col_blk(*), row_off(*), col_off(*)
         INTEGER(C_INT), INTENT(IN) :: row_sz(*), col_sz(*)
         TYPE(C_PTR), INTENT(IN)    :: blk_ptrs(*)
         INTEGER(C_INT)             :: res
      END FUNCTION cp2k_mlir_ot_calc_hc

      FUNCTION cp2k_mlir_ot_import_hc(session, ispin, nblk_loc, row_off, col_off, row_sz, &
                                      col_sz, blk_ptrs) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_import_hc")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE         :: session
         INTEGER(C_INT), VALUE      :: ispin, nblk_loc
         INTEGER(C_INT), INTENT(IN) :: row_off(*), col_off(*), row_sz(*), col_sz(*)
         TYPE(C_PTR), INTENT(IN)    :: blk_ptrs(*)
         INTEGER(C_INT)             :: res
      END FUNCTION cp2k_mlir_ot_import_hc

      FUNCTION cp2k_mlir_ot_is_hc_ready(session, ispin) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_is_hc_ready")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE    :: session
         INTEGER(C_INT), VALUE :: ispin
         INTEGER(C_INT)        :: res
      END FUNCTION cp2k_mlir_ot_is_hc_ready

      FUNCTION cp2k_mlir_ot_compute_derivative(session, ispin, scaling_factor, use_dx, &
                                               grad_contrib) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_compute_derivative")
         IMPORT :: C_DOUBLE, C_INT, C_PTR
         TYPE(C_PTR), VALUE          :: session
         INTEGER(C_INT), VALUE       :: ispin, use_dx
         REAL(C_DOUBLE), INTENT(IN)  :: scaling_factor(*)
         REAL(C_DOUBLE), INTENT(OUT) :: grad_contrib
         INTEGER(C_INT)              :: res
      END FUNCTION cp2k_mlir_ot_compute_derivative

      FUNCTION cp2k_mlir_ot_diis_step(session, diis_iter_inout, ds_min, ls_diis, ld_diis, &
                                      gnorm_out, delta_out, gradient_out, is_sd_out, &
                                      singular_out, neg_prec_out) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_diis_step")
         IMPORT :: C_DOUBLE, C_INT, C_PTR
         TYPE(C_PTR), VALUE             :: session
         INTEGER(C_INT), INTENT(INOUT)  :: diis_iter_inout
         REAL(C_DOUBLE), VALUE          :: ds_min
         REAL(C_DOUBLE), INTENT(INOUT)  :: ls_diis(*)
         INTEGER(C_INT), VALUE          :: ld_diis
         REAL(C_DOUBLE), INTENT(OUT)    :: gnorm_out, delta_out, gradient_out
         INTEGER(C_INT), INTENT(OUT)    :: is_sd_out, singular_out, neg_prec_out
         INTEGER(C_INT)                 :: res
      END FUNCTION cp2k_mlir_ot_diis_step

      FUNCTION cp2k_mlir_ot_cg_direction(session, gnorm_inout, gnorm_old_inout, delta_out, &
                                         gradient_inout, neg_prec_out) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_cg_direction")
         IMPORT :: C_DOUBLE, C_INT, C_PTR
         TYPE(C_PTR), VALUE            :: session
         REAL(C_DOUBLE), INTENT(INOUT) :: gnorm_inout, gnorm_old_inout, gradient_inout
         REAL(C_DOUBLE), INTENT(OUT)   :: delta_out
         INTEGER(C_INT), INTENT(OUT)   :: neg_prec_out
         INTEGER(C_INT)                :: res
      END FUNCTION cp2k_mlir_ot_cg_direction

      FUNCTION cp2k_mlir_ot_sd_direction(session, use_dx, gnorm_out, delta_out, gradient_out, &
                                         neg_prec_out) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_sd_direction")
         IMPORT :: C_DOUBLE, C_INT, C_PTR
         TYPE(C_PTR), VALUE          :: session
         INTEGER(C_INT), VALUE       :: use_dx
         REAL(C_DOUBLE), INTENT(OUT) :: gnorm_out, delta_out, gradient_out
         INTEGER(C_INT), INTENT(OUT) :: neg_prec_out
         INTEGER(C_INT)              :: res
      END FUNCTION cp2k_mlir_ot_sd_direction

      SUBROUTINE cp2k_mlir_ot_take_step(session, ds, use_dx) &
         BIND(C, name="cp2k_mlir_ot_take_step")
         IMPORT :: C_DOUBLE, C_INT, C_PTR
         TYPE(C_PTR), VALUE    :: session
         REAL(C_DOUBLE), VALUE :: ds
         INTEGER(C_INT), VALUE :: use_dx
      END SUBROUTINE cp2k_mlir_ot_take_step

      FUNCTION cp2k_mlir_ot_update_orbitals(session, ispin) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_update_orbitals")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE    :: session
         INTEGER(C_INT), VALUE :: ispin
         INTEGER(C_INT)        :: res
      END FUNCTION cp2k_mlir_ot_update_orbitals

      FUNCTION cp2k_mlir_ot_compute_dm(session, ispin, uniform_occ, maxocc, occ_numbers, &
                                       nblk_loc, row_off, col_off, row_sz, col_sz, &
                                       blk_ptrs) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_compute_dm")
         IMPORT :: C_DOUBLE, C_INT, C_PTR
         TYPE(C_PTR), VALUE         :: session
         INTEGER(C_INT), VALUE      :: ispin, uniform_occ, nblk_loc
         REAL(C_DOUBLE), VALUE      :: maxocc
         REAL(C_DOUBLE), INTENT(IN) :: occ_numbers(*)
         INTEGER(C_INT), INTENT(IN) :: row_off(*), col_off(*), row_sz(*), col_sz(*)
         TYPE(C_PTR), INTENT(IN)    :: blk_ptrs(*)
         INTEGER(C_INT)             :: res
      END FUNCTION cp2k_mlir_ot_compute_dm

      FUNCTION cp2k_mlir_ot_sync_c_to_dbcsr(session, ispin, nblk_loc, row_off, col_off, row_sz, &
                                            col_sz, blk_ptrs) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_sync_c_to_dbcsr")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE         :: session
         INTEGER(C_INT), VALUE      :: ispin, nblk_loc
         INTEGER(C_INT), INTENT(IN) :: row_off(*), col_off(*), row_sz(*), col_sz(*)
         TYPE(C_PTR), INTENT(IN)    :: blk_ptrs(*)
         INTEGER(C_INT)             :: res
      END FUNCTION cp2k_mlir_ot_sync_c_to_dbcsr

      FUNCTION cp2k_mlir_ot_sync_hc_to_dbcsr(session, ispin, nblk_loc, row_off, col_off, row_sz, &
                                             col_sz, blk_ptrs) RESULT(res) &
         BIND(C, name="cp2k_mlir_ot_sync_hc_to_dbcsr")
         IMPORT :: C_INT, C_PTR
         TYPE(C_PTR), VALUE         :: session
         INTEGER(C_INT), VALUE      :: ispin, nblk_loc
         INTEGER(C_INT), INTENT(IN) :: row_off(*), col_off(*), row_sz(*), col_sz(*)
         TYPE(C_PTR), INTENT(IN)    :: blk_ptrs(*)
         INTEGER(C_INT)             :: res
      END FUNCTION cp2k_mlir_ot_sync_hc_to_dbcsr
   END INTERFACE
#endif

CONTAINS

#if defined(__MLIR_PILOT)
! **************************************************************************************************
!> \brief Release heap storage owned by a dbcsr_blocks_t descriptor.
! **************************************************************************************************
   SUBROUTINE release_dbcsr_blocks(blks)
      TYPE(dbcsr_blocks_t), INTENT(INOUT)                :: blks

      IF (ALLOCATED(blks%rb)) DEALLOCATE (blks%rb, blks%cb, blks%ro, blks%co, &
                                          blks%rs, blks%cs, blks%ptrs)
      blks%is_sym = 0_C_INT
      blks%nblk = 0_C_INT
   END SUBROUTINE release_dbcsr_blocks

! **************************************************************************************************
!> \brief Extract 0-based DBCSR local block metadata and C data pointers (all-rank consensus).
! **************************************************************************************************
   SUBROUTINE extract_dbcsr_blocks(matrix, blks, ok)
      TYPE(dbcsr_type), INTENT(INOUT)                    :: matrix
      TYPE(dbcsr_blocks_t), INTENT(OUT)                  :: blks
      LOGICAL, INTENT(OUT)                               :: ok

      CHARACTER                                          :: mtype
      INTEGER                                            :: col, coff, csz, idx, n_alloc, ok_int, &
                                                            roff, row, rsz
      LOGICAL                                            :: tr
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: blk
      TYPE(dbcsr_iterator_type)                          :: iter
      TYPE(mp_comm_type)                                 :: mp_comm

      ok_int = 1
      CALL dbcsr_get_info(matrix, matrix_type=mtype, group=mp_comm)
      IF (mtype == dbcsr_type_symmetric) THEN
         blks%is_sym = 1_C_INT
      ELSE IF (mtype == dbcsr_type_no_symmetry) THEN
         blks%is_sym = 0_C_INT
      ELSE
         blks%is_sym = 0_C_INT
         ok_int = 0
      END IF

      blks%nblk = INT(dbcsr_get_num_blocks(matrix), C_INT)
      n_alloc = MAX(INT(blks%nblk), 1)
      ALLOCATE (blks%rb(n_alloc), blks%cb(n_alloc), blks%ro(n_alloc), blks%co(n_alloc), &
                blks%rs(n_alloc), blks%cs(n_alloc), blks%ptrs(n_alloc))
      blks%rb = 0_C_INT; blks%cb = 0_C_INT; blks%ro = 0_C_INT; blks%co = 0_C_INT
      blks%rs = 0_C_INT; blks%cs = 0_C_INT; blks%ptrs = C_NULL_PTR

      IF (ok_int == 1 .AND. blks%nblk > 0_C_INT) THEN
         idx = 0
         CALL dbcsr_iterator_start(iter, matrix)
         DO WHILE (dbcsr_iterator_blocks_left(iter))
            CALL dbcsr_iterator_next_block(iter, row=row, column=col, block=blk, &
                                           row_size=rsz, col_size=csz, &
                                           row_offset=roff, col_offset=coff, &
                                           transposed=tr)
            IF (tr .OR. .NOT. ASSOCIATED(blk) .OR. rsz <= 0 .OR. csz <= 0) THEN
               ok_int = 0
               EXIT
            END IF
            IF (SIZE(blk, 1) /= rsz .OR. SIZE(blk, 2) /= csz .OR. .NOT. IS_CONTIGUOUS(blk)) THEN
               ok_int = 0
               EXIT
            END IF
            idx = idx + 1
            IF (idx > blks%nblk) THEN
               ok_int = 0
               EXIT
            END IF
            blks%rb(idx) = INT(row - 1, C_INT)
            blks%cb(idx) = INT(col - 1, C_INT)
            blks%ro(idx) = INT(roff - 1, C_INT)
            blks%co(idx) = INT(coff - 1, C_INT)
            blks%rs(idx) = INT(rsz, C_INT)
            blks%cs(idx) = INT(csz, C_INT)
            blks%ptrs(idx) = C_LOC(blk(1, 1))
         END DO
         CALL dbcsr_iterator_stop(iter)
         IF (ok_int == 1 .AND. idx /= blks%nblk) ok_int = 0
      END IF

      CALL mp_comm%min(ok_int)
      ok = (ok_int == 1)
   END SUBROUTINE extract_dbcsr_blocks

! **************************************************************************************************
!> \brief Emit standard CP2K OT warning messages returned from C++ direction/DIIS steps.
! **************************************************************************************************
   SUBROUTINE log_ot_warnings(negp, sing)
      INTEGER(C_INT), INTENT(IN)                         :: negp
      INTEGER(C_INT), INTENT(IN), OPTIONAL               :: sing

      TYPE(cp_logger_type), POINTER                      :: logger

      IF (negp /= 0_C_INT) THEN
         logger => cp_get_default_logger()
         WRITE (cp_logger_get_default_unit_nr(logger), *) &
            "WARNING Preconditioner not positive definite !"
      END IF
      IF (PRESENT(sing)) THEN
         IF (sing /= 0_C_INT) THEN
            logger => cp_get_default_logger()
            WRITE (cp_logger_get_default_unit_nr(logger), *) "Singular DIIS matrix"
         END IF
      END IF
   END SUBROUTINE log_ot_warnings
#endif

! **************************************************************************************************
!> \brief Destroy/invalidate cached MLIR preconditioner on preconditioner_env.
! **************************************************************************************************
   SUBROUTINE ot_mlir_precond_invalidate(preconditioner_env)
      TYPE(preconditioner_type), INTENT(INOUT)           :: preconditioner_env

#if defined(__MLIR_PILOT)
      IF (C_ASSOCIATED(preconditioner_env%mlir_ot_precond)) THEN
         CALL cp2k_mlir_ot_precond_destroy(preconditioner_env%mlir_ot_precond)
      END IF
#else
      MARK_USED(preconditioner_env)
#endif
   END SUBROUTINE ot_mlir_precond_invalidate

! **************************************************************************************************
!> \brief Ensure preconditioner_env%mlir_ot_precond is populated from dbcsr_matrix.
! **************************************************************************************************
   SUBROUTINE ot_mlir_precond_ensure(preconditioner_env, nmo_k, ok)
      TYPE(preconditioner_type), INTENT(INOUT)           :: preconditioner_env
      INTEGER, INTENT(IN)                                :: nmo_k
      LOGICAL, INTENT(OUT)                               :: ok

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle, nao, nbr, nocc
      INTEGER(C_INT)                                     :: f_comm, kind_c, res
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:)          :: rbs_c
      INTEGER, DIMENSION(:), POINTER                     :: rbs
      REAL(C_DOUBLE), ALLOCATABLE, DIMENSION(:), TARGET  :: fe_c, oe_c
      TYPE(C_PTR)                                        :: fe_ptr, oe_ptr
      TYPE(dbcsr_blocks_t)                               :: blks
      TYPE(mp_comm_type)                                 :: mp_comm

      ok = .FALSE.
      IF (cp2k_mlir_ot_is_enabled() == 0_C_INT) RETURN

      ! Already populated (e.g. from prior step or from ot_mlir_hotelling_update)
      IF (C_ASSOCIATED(preconditioner_env%mlir_ot_precond)) THEN
         ok = .TRUE.
         RETURN
      END IF

      IF (.NOT. ASSOCIATED(preconditioner_env%dbcsr_matrix)) RETURN

      SELECT CASE (preconditioner_env%in_use)
      CASE (ot_precond_full_single)
         kind_c = CP2K_MLIR_OT_PRECOND_SINGLE
      CASE (ot_precond_full_kinetic, ot_precond_full_single_inverse, ot_precond_s_inverse)
         IF (preconditioner_env%solver /= ot_precond_solver_inv_chol .AND. &
             preconditioner_env%solver /= ot_precond_solver_update) RETURN
         kind_c = CP2K_MLIR_OT_PRECOND_SINGLE
      CASE (ot_precond_full_all)
         IF (.NOT. ASSOCIATED(preconditioner_env%full_evals) .OR. &
             .NOT. ASSOCIATED(preconditioner_env%occ_evals)) RETURN
         IF (SIZE(preconditioner_env%occ_evals) < nmo_k) RETURN
         kind_c = CP2K_MLIR_OT_PRECOND_ALL
      CASE DEFAULT
         RETURN
      END SELECT

      CALL timeset("ot_mlir_precond_import", handle)
      CALL dbcsr_get_info(preconditioner_env%dbcsr_matrix, nblkrows_total=nbr, &
                          nfullrows_total=nao, row_blk_size=rbs, group=mp_comm)
      f_comm = INT(mp_comm%get_handle(), C_INT)
      ALLOCATE (rbs_c(nbr))
      rbs_c(:) = INT(rbs(1:nbr), C_INT)

      CALL extract_dbcsr_blocks(preconditioner_env%dbcsr_matrix, blks, ok)
      IF (ok) THEN
         fe_ptr = C_NULL_PTR
         oe_ptr = C_NULL_PTR
         nocc = 0
         IF (kind_c == CP2K_MLIR_OT_PRECOND_ALL) THEN
            IF (SIZE(preconditioner_env%full_evals) /= nao) THEN
               ok = .FALSE.
            ELSE
               ALLOCATE (fe_c(nao))
               fe_c(:) = REAL(preconditioner_env%full_evals(1:nao), C_DOUBLE)
               nocc = SIZE(preconditioner_env%occ_evals)
               ALLOCATE (oe_c(nocc))
               oe_c(:) = REAL(preconditioner_env%occ_evals(1:nocc), C_DOUBLE)
               fe_ptr = C_LOC(fe_c(1))
               oe_ptr = C_LOC(oe_c(1))
            END IF
         END IF
         IF (ok) THEN
            res = cp2k_mlir_ot_precond_import( &
                  preconditioner_env%mlir_ot_precond, f_comm, kind_c, &
                  INT(nbr, C_INT), rbs_c, INT(nao, C_INT), blks%is_sym, blks%nblk, &
                  blks%rb, blks%cb, blks%ro, blks%co, blks%rs, blks%cs, blks%ptrs, &
                  fe_ptr, INT(nocc, C_INT), oe_ptr, REAL(preconditioner_env%energy_gap, C_DOUBLE))
            ok = (res /= 0_C_INT)
         END IF
      END IF
      CALL release_dbcsr_blocks(blks)
      CALL timestop(handle)
#else
      MARK_USED(preconditioner_env)
      MARK_USED(nmo_k)
      ok = .FALSE.
#endif
   END SUBROUTINE ot_mlir_precond_ensure

! **************************************************************************************************
!> \brief 1D row-slab ring-pipelined BLAS3 Hotelling inverse update for make_inverse_update.
! **************************************************************************************************
   SUBROUTINE ot_mlir_hotelling_update(preconditioner_env, matrix_a, matrix_x, use_guess, &
                                       norm_convergence, handled)
      TYPE(preconditioner_type), INTENT(INOUT)           :: preconditioner_env
      TYPE(dbcsr_type), INTENT(INOUT)                    :: matrix_a
      TYPE(dbcsr_type), INTENT(INOUT)                    :: matrix_x
      LOGICAL, INTENT(IN)                                :: use_guess
      REAL(KIND=dp), INTENT(IN)                          :: norm_convergence
      LOGICAL, INTENT(OUT)                               :: handled

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle, nao, nbr
      INTEGER(C_INT)                                     :: f_comm, res, ug_c
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:)          :: rbs_c
      INTEGER, DIMENSION(:), POINTER                     :: rbs
      LOGICAL                                            :: ok_a, ok_x
      REAL(KIND=dp)                                      :: occ_a
      TYPE(dbcsr_blocks_t)                               :: a_blks, x_blks
      TYPE(mp_comm_type)                                 :: mp_comm

      handled = .FALSE.
      IF (cp2k_mlir_ot_is_enabled() == 0_C_INT .OR. cp2k_mlir_ot_hotelling_enabled() == 0_C_INT) RETURN
      IF (.NOT. use_guess) RETURN

      CALL dbcsr_get_info(matrix_a, nblkrows_total=nbr, nfullrows_total=nao, &
                          row_blk_size=rbs, group=mp_comm)
      IF (nao <= 0 .OR. nao > 12288) RETURN
      occ_a = dbcsr_get_occupation(matrix_a)
      IF (occ_a < 0.15_dp) RETURN
      ! Require existing blocks in matrix_x so scatter-back keeps DBCSR consistent
      IF (dbcsr_get_occupation(matrix_x) <= 0.0_dp) RETURN

      CALL timeset("ot_mlir_hotelling_update", handle)
      f_comm = INT(mp_comm%get_handle(), C_INT)
      ALLOCATE (rbs_c(nbr))
      rbs_c(:) = INT(rbs(1:nbr), C_INT)

      CALL extract_dbcsr_blocks(matrix_a, a_blks, ok_a)
      CALL extract_dbcsr_blocks(matrix_x, x_blks, ok_x)
      IF (ok_a .AND. ok_x) THEN
         ug_c = 1_C_INT
         res = cp2k_mlir_ot_hotelling_update( &
               preconditioner_env%mlir_ot_precond, f_comm, INT(nbr, C_INT), rbs_c, &
               INT(nao, C_INT), ug_c, REAL(norm_convergence, C_DOUBLE), &
               a_blks%is_sym, a_blks%nblk, a_blks%rb, a_blks%cb, a_blks%ro, a_blks%co, &
               a_blks%rs, a_blks%cs, a_blks%ptrs, &
               x_blks%is_sym, x_blks%nblk, x_blks%rb, x_blks%cb, x_blks%ro, x_blks%co, &
               x_blks%rs, x_blks%cs, x_blks%ptrs)
         handled = (res /= 0_C_INT)
      END IF
      CALL release_dbcsr_blocks(a_blks)
      CALL release_dbcsr_blocks(x_blks)
      CALL timestop(handle)
#else
      MARK_USED(preconditioner_env)
      MARK_USED(matrix_a)
      MARK_USED(matrix_x)
      MARK_USED(use_guess)
      MARK_USED(norm_convergence)
      handled = .FALSE.
#endif
   END SUBROUTINE ot_mlir_hotelling_update

! **************************************************************************************************
!> \brief Create & initialize persistent multi-spin OT session (called in ot_scf_init).
! **************************************************************************************************
   SUBROUTINE ot_mlir_session_init(qs_ot_env, mo_array, matrix_s, ok)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      TYPE(mo_set_type), DIMENSION(:), INTENT(IN)        :: mo_array
      TYPE(dbcsr_type), POINTER                          :: matrix_s
      LOGICAL, INTENT(OUT)                               :: ok

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle, ispin, k, nao, nbr, nspin
      INTEGER(C_INT)                                     :: f_comm, meth_id, occ_prec_c, res, &
                                                            safer_c, unit_m_c
      INTEGER(C_INT), ALLOCATABLE, DIMENSION(:)          :: k_arr, rbs_c
      INTEGER, DIMENSION(:), POINTER                     :: rbs
      TYPE(C_PTR)                                        :: sess
      TYPE(dbcsr_blocks_t)                               :: blks
      TYPE(dbcsr_type), POINTER                          :: mo_coeff
      TYPE(mp_comm_type)                                 :: mp_comm

      ok = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      IF (C_ASSOCIATED(qs_ot_env(1)%mlir_ot_session)) THEN
         CALL cp2k_mlir_ot_session_destroy(qs_ot_env(1)%mlir_ot_session)
      END IF
      IF (cp2k_mlir_ot_is_enabled() == 0_C_INT) RETURN

      nspin = SIZE(qs_ot_env)
      IF (nspin < 1 .OR. nspin > 2 .OR. SIZE(mo_array) /= nspin) RETURN
      IF (qs_ot_env(1)%restricted .OR. .NOT. qs_ot_env(1)%settings%ks) RETURN
      IF (qs_ot_env(1)%settings%do_rotation .OR. qs_ot_env(1)%settings%do_ener .OR. &
          qs_ot_env(1)%settings%add_nondiag_energy) RETURN
      IF (qs_ot_env(1)%settings%ot_algorithm /= "TOD") RETURN

      SELECT CASE (TRIM(qs_ot_env(1)%settings%ot_method))
      CASE ("DIIS")
         meth_id = 0_C_INT
      CASE ("CG")
         meth_id = 1_C_INT
      CASE ("SD")
         meth_id = 2_C_INT
      CASE DEFAULT
         RETURN
      END SELECT

      CALL timeset("ot_mlir_session_init", handle)
      CALL get_mo_set(mo_set=mo_array(1), mo_coeff_b=mo_coeff)
      IF (.NOT. ASSOCIATED(mo_coeff)) THEN
         CALL timestop(handle)
         RETURN
      END IF
      CALL dbcsr_get_info(mo_coeff, nblkrows_total=nbr, nfullrows_total=nao, &
                          row_blk_size=rbs, group=mp_comm)
      f_comm = INT(mp_comm%get_handle(), C_INT)
      ALLOCATE (rbs_c(nbr), k_arr(nspin))
      rbs_c(:) = INT(rbs(1:nbr), C_INT)
      DO ispin = 1, nspin
         CALL get_mo_set(mo_set=mo_array(ispin), mo_coeff_b=mo_coeff)
         CALL dbcsr_get_info(mo_coeff, nfullcols_total=k)
         k_arr(ispin) = INT(k, C_INT)
      END DO

      safer_c = MERGE(1_C_INT, 0_C_INT, qs_ot_env(1)%settings%safer_diis)
      unit_m_c = MERGE(0_C_INT, 1_C_INT, ASSOCIATED(matrix_s))
      occ_prec_c = MERGE(1_C_INT, 0_C_INT, qs_ot_env(1)%settings%occupation_preconditioner)

      sess = cp2k_mlir_ot_session_create( &
             f_comm, INT(nspin, C_INT), INT(nbr, C_INT), rbs_c, INT(nao, C_INT), &
             k_arr, meth_id, INT(qs_ot_env(1)%settings%diis_m, C_INT), safer_c, &
             REAL(qs_ot_env(1)%settings%ds_min, C_DOUBLE), &
             REAL(qs_ot_env(1)%settings%eps_taylor, C_DOUBLE), &
             INT(qs_ot_env(1)%settings%max_taylor, C_INT), unit_m_c, occ_prec_c)
      IF (.NOT. C_ASSOCIATED(sess)) THEN
         CALL timestop(handle)
         RETURN
      END IF

      ok = .TRUE.
      IF (ASSOCIATED(matrix_s)) THEN
         CALL extract_dbcsr_blocks(matrix_s, blks, ok)
         IF (ok) THEN
            res = cp2k_mlir_ot_session_set_s(sess, blks%is_sym, blks%nblk, blks%rb, blks%cb, &
                                             blks%ro, blks%co, blks%rs, blks%cs, blks%ptrs)
            ok = (res /= 0_C_INT)
         END IF
         CALL release_dbcsr_blocks(blks)
      END IF

      IF (ok) THEN
         DO ispin = 1, nspin
            CALL get_mo_set(mo_set=mo_array(ispin), mo_coeff_b=mo_coeff)
            CALL extract_dbcsr_blocks(mo_coeff, blks, ok)
            IF (.NOT. ok) THEN
               CALL release_dbcsr_blocks(blks)
               EXIT
            END IF
            res = cp2k_mlir_ot_session_init_spin(sess, INT(ispin - 1, C_INT), blks%nblk, &
                                                 blks%ro, blks%co, blks%rs, blks%cs, blks%ptrs)
            CALL release_dbcsr_blocks(blks)
            ok = (res /= 0_C_INT)
            IF (.NOT. ok) EXIT
         END DO
      END IF

      IF (ok) THEN
         qs_ot_env(1)%mlir_ot_session = sess
      ELSE
         CALL cp2k_mlir_ot_session_destroy(sess)
      END IF
      CALL timestop(handle)
#else
      MARK_USED(qs_ot_env)
      MARK_USED(mo_array)
      MARK_USED(matrix_s)
      ok = .FALSE.
#endif
   END SUBROUTINE ot_mlir_session_init

! **************************************************************************************************
!> \brief Activate or deactivate persistent OT session around inner SCF loop.
! **************************************************************************************************
   SUBROUTINE ot_mlir_session_set_active(qs_ot_env, active)
      TYPE(qs_ot_type), INTENT(INOUT)                    :: qs_ot_env
      LOGICAL, INTENT(IN)                                :: active

#if defined(__MLIR_PILOT)
      IF (C_ASSOCIATED(qs_ot_env%mlir_ot_session)) THEN
         CALL cp2k_mlir_ot_session_set_active(qs_ot_env%mlir_ot_session, &
                                              MERGE(1_C_INT, 0_C_INT, active))
      END IF
#else
      MARK_USED(qs_ot_env)
      MARK_USED(active)
#endif
   END SUBROUTINE ot_mlir_session_set_active

! **************************************************************************************************
!> \brief Query whether persistent OT session is active.
! **************************************************************************************************
   FUNCTION ot_mlir_session_is_active(qs_ot_env) RESULT(res)
      TYPE(qs_ot_type), INTENT(IN)                       :: qs_ot_env
      LOGICAL                                            :: res

#if defined(__MLIR_PILOT)
      res = .FALSE.
      IF (C_ASSOCIATED(qs_ot_env%mlir_ot_session)) THEN
         res = (cp2k_mlir_ot_session_is_active(qs_ot_env%mlir_ot_session) /= 0_C_INT)
      END IF
#else
      MARK_USED(qs_ot_env)
      res = .FALSE.
#endif
   END FUNCTION ot_mlir_session_is_active

! **************************************************************************************************
!> \brief Ensure and attach all spin preconditioner caches to the persistent OT session.
! **************************************************************************************************
   SUBROUTINE ot_mlir_session_sync_preconds(qs_ot_env, mos, ok)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      TYPE(mo_set_type), DIMENSION(:), INTENT(IN)        :: mos
      LOGICAL, INTENT(OUT)                               :: ok

#if defined(__MLIR_PILOT)
      INTEGER                                            :: ispin, k, nspin
      LOGICAL                                            :: pc_ok
      TYPE(C_PTR)                                        :: sess

      ok = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      sess = qs_ot_env(1)%mlir_ot_session
      IF (.NOT. C_ASSOCIATED(sess)) RETURN
      nspin = SIZE(qs_ot_env)
      ok = .TRUE.
      DO ispin = 1, nspin
         IF (ASSOCIATED(qs_ot_env(ispin)%preconditioner)) THEN
            CALL get_mo_set(mo_set=mos(ispin), nmo=k)
            CALL ot_mlir_precond_ensure(qs_ot_env(ispin)%preconditioner, k, pc_ok)
            IF (.NOT. pc_ok) THEN
               ok = .FALSE.
               RETURN
            END IF
            CALL cp2k_mlir_ot_session_set_precond(sess, INT(ispin - 1, C_INT), &
                                                  qs_ot_env(ispin)%preconditioner%mlir_ot_precond)
         ELSE
            CALL cp2k_mlir_ot_session_set_precond(sess, INT(ispin - 1, C_INT), C_NULL_PTR)
         END IF
      END DO
#else
      MARK_USED(qs_ot_env)
      MARK_USED(mos)
      ok = .FALSE.
#endif
   END SUBROUTINE ot_mlir_session_sync_preconds

! **************************************************************************************************
!> \brief Compute HC = ks_matrix @ C directly into resident OT session (zero DBCSR multiply).
! **************************************************************************************************
   SUBROUTINE ot_mlir_calc_hc(qs_ot_env, ks_matrix, handled)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      TYPE(dbcsr_p_type), DIMENSION(:), POINTER          :: ks_matrix
      LOGICAL, INTENT(OUT)                               :: handled

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle, ispin, nspin
      INTEGER(C_INT)                                     :: res
      LOGICAL                                            :: ok
      TYPE(C_PTR)                                        :: sess
      TYPE(dbcsr_blocks_t)                               :: blks

      handled = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      IF (.NOT. ot_mlir_session_is_active(qs_ot_env(1))) RETURN
      nspin = SIZE(qs_ot_env)
      IF (SIZE(ks_matrix) < nspin) RETURN

      CALL timeset("ot_mlir_calc_hc", handle)
      sess = qs_ot_env(1)%mlir_ot_session
      handled = .TRUE.
      DO ispin = 1, nspin
         CALL extract_dbcsr_blocks(ks_matrix(ispin)%matrix, blks, ok)
         IF (.NOT. ok) THEN
            CALL release_dbcsr_blocks(blks)
            handled = .FALSE.
            EXIT
         END IF
         res = cp2k_mlir_ot_calc_hc(sess, INT(ispin - 1, C_INT), blks%is_sym, blks%nblk, &
                                    blks%rb, blks%cb, blks%ro, blks%co, blks%rs, blks%cs, blks%ptrs)
         CALL release_dbcsr_blocks(blks)
         IF (res == 0_C_INT) THEN
            handled = .FALSE.
            EXIT
         END IF
      END DO
      CALL timestop(handle)
#else
      MARK_USED(qs_ot_env)
      MARK_USED(ks_matrix)
      handled = .FALSE.
#endif
   END SUBROUTINE ot_mlir_calc_hc

! **************************************************************************************************
!> \brief Compute OT derivative GX + directional gradient across all spins in resident session.
! **************************************************************************************************
   SUBROUTINE ot_mlir_compute_derivative(qs_ot_env, matrix_dedc, scaling_factor, handled)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      TYPE(dbcsr_p_type), DIMENSION(:), POINTER          :: matrix_dedc
      TYPE(cp_1d_r_p_type), DIMENSION(:), INTENT(IN)     :: scaling_factor
      LOGICAL, INTENT(OUT)                               :: handled

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle, ispin, nspin
      INTEGER(C_INT)                                     :: res, udx_c
      LOGICAL                                            :: ok
      REAL(C_DOUBLE)                                     :: g_contrib
      TYPE(C_PTR)                                        :: sess
      TYPE(dbcsr_blocks_t)                               :: blks

      handled = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      IF (.NOT. ot_mlir_session_is_active(qs_ot_env(1))) RETURN

      CALL timeset("ot_mlir_derivative", handle)
      sess = qs_ot_env(1)%mlir_ot_session
      nspin = SIZE(qs_ot_env)
      udx_c = MERGE(1_C_INT, 0_C_INT, qs_ot_env(1)%use_dx)

      qs_ot_env(1)%gradient = 0.0_dp
      handled = .TRUE.
      DO ispin = 1, nspin
         ! Step 1 after init_scf_loop: import pre-existing mo_derivs if calc_hc did not run yet
         IF (cp2k_mlir_ot_is_hc_ready(sess, INT(ispin - 1, C_INT)) == 0_C_INT) THEN
            CALL extract_dbcsr_blocks(matrix_dedc(ispin)%matrix, blks, ok)
            IF (.NOT. ok) THEN
               CALL release_dbcsr_blocks(blks)
               handled = .FALSE.
               EXIT
            END IF
            res = cp2k_mlir_ot_import_hc(sess, INT(ispin - 1, C_INT), blks%nblk, &
                                         blks%ro, blks%co, blks%rs, blks%cs, blks%ptrs)
            CALL release_dbcsr_blocks(blks)
            IF (res == 0_C_INT) THEN
               handled = .FALSE.
               EXIT
            END IF
         END IF

         res = cp2k_mlir_ot_compute_derivative(sess, INT(ispin - 1, C_INT), &
                                               scaling_factor(ispin)%array, udx_c, g_contrib)
         IF (res == 0_C_INT) THEN
            handled = .FALSE.
            EXIT
         END IF
         qs_ot_env(1)%gradient = qs_ot_env(1)%gradient + REAL(g_contrib, dp)
      END DO
      CALL timestop(handle)
#else
      MARK_USED(qs_ot_env)
      MARK_USED(matrix_dedc)
      MARK_USED(scaling_factor)
      handled = .FALSE.
#endif
   END SUBROUTINE ot_mlir_compute_derivative

! **************************************************************************************************
!> \brief Execute fused MLIR OT-DIIS step across all spins.
! **************************************************************************************************
   SUBROUTINE ot_mlir_diis_step(qs_ot_env, handled)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      LOGICAL, INTENT(OUT)                               :: handled

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle
      INTEGER(C_INT)                                     :: diter, is_sd, ld, negp, res, sing
      REAL(C_DOUBLE)                                     :: delta_c, gnorm_c, grad_c

      handled = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      IF (.NOT. ot_mlir_session_is_active(qs_ot_env(1))) RETURN

      CALL timeset("ot_mlir_diis_step", handle)
      diter = INT(qs_ot_env(1)%diis_iter, C_INT)
      ld = INT(SIZE(qs_ot_env(1)%ls_diis, 1), C_INT)
      res = cp2k_mlir_ot_diis_step(qs_ot_env(1)%mlir_ot_session, diter, &
                                   REAL(qs_ot_env(1)%ds_min, C_DOUBLE), &
                                   qs_ot_env(1)%ls_diis, ld, gnorm_c, delta_c, grad_c, &
                                   is_sd, sing, negp)
      IF (res /= 0_C_INT) THEN
         qs_ot_env(1)%diis_iter = INT(diter)
         qs_ot_env(1)%gnorm = REAL(gnorm_c, dp)
         qs_ot_env(1)%delta = REAL(delta_c, dp)
         qs_ot_env(1)%gradient = REAL(grad_c, dp)
         CALL log_ot_warnings(negp, sing)
         IF (is_sd /= 0_C_INT) qs_ot_env(1)%OT_METHOD_FULL = "OT SD"
         handled = .TRUE.
      END IF
      CALL timestop(handle)
#else
      MARK_USED(qs_ot_env)
      handled = .FALSE.
#endif
   END SUBROUTINE ot_mlir_diis_step

! **************************************************************************************************
!> \brief Execute fused MLIR OT-CG direction update across all spins.
! **************************************************************************************************
   SUBROUTINE ot_mlir_cg_direction(qs_ot_env, handled)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      LOGICAL, INTENT(OUT)                               :: handled

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle
      INTEGER(C_INT)                                     :: negp, res
      REAL(C_DOUBLE)                                     :: delta_c, gnorm_c, gnorm_old_c, grad_c

      handled = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      IF (.NOT. ot_mlir_session_is_active(qs_ot_env(1))) RETURN

      CALL timeset("ot_mlir_cg_direction", handle)
      gnorm_c = REAL(qs_ot_env(1)%gnorm, C_DOUBLE)
      gnorm_old_c = REAL(qs_ot_env(1)%gnorm_old, C_DOUBLE)
      grad_c = REAL(qs_ot_env(1)%gradient, C_DOUBLE)
      res = cp2k_mlir_ot_cg_direction(qs_ot_env(1)%mlir_ot_session, gnorm_c, gnorm_old_c, &
                                      delta_c, grad_c, negp)
      IF (res /= 0_C_INT) THEN
         qs_ot_env(1)%gnorm = REAL(gnorm_c, dp)
         qs_ot_env(1)%gnorm_old = REAL(gnorm_old_c, dp)
         qs_ot_env(1)%delta = REAL(delta_c, dp)
         qs_ot_env(1)%gradient = REAL(grad_c, dp)
         CALL log_ot_warnings(negp)
         handled = .TRUE.
      END IF
      CALL timestop(handle)
#else
      MARK_USED(qs_ot_env)
      handled = .FALSE.
#endif
   END SUBROUTINE ot_mlir_cg_direction

! **************************************************************************************************
!> \brief Execute fused MLIR OT-SD direction update across all spins.
! **************************************************************************************************
   SUBROUTINE ot_mlir_sd_direction(qs_ot_env, handled)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      LOGICAL, INTENT(OUT)                               :: handled

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle
      INTEGER(C_INT)                                     :: negp, res, udx_c
      REAL(C_DOUBLE)                                     :: delta_c, gnorm_c, grad_c

      handled = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      IF (.NOT. ot_mlir_session_is_active(qs_ot_env(1))) RETURN

      CALL timeset("ot_mlir_sd_direction", handle)
      udx_c = MERGE(1_C_INT, 0_C_INT, qs_ot_env(1)%use_dx)
      res = cp2k_mlir_ot_sd_direction(qs_ot_env(1)%mlir_ot_session, udx_c, &
                                      gnorm_c, delta_c, grad_c, negp)
      IF (res /= 0_C_INT) THEN
         qs_ot_env(1)%gnorm = REAL(gnorm_c, dp)
         qs_ot_env(1)%delta = REAL(delta_c, dp)
         qs_ot_env(1)%gradient = REAL(grad_c, dp)
         CALL log_ot_warnings(negp)
         handled = .TRUE.
      END IF
      CALL timestop(handle)
#else
      MARK_USED(qs_ot_env)
      handled = .FALSE.
#endif
   END SUBROUTINE ot_mlir_sd_direction

! **************************************************************************************************
!> \brief Line-search step X += ds * DX (or X -= ds * GX) inside resident OT session.
! **************************************************************************************************
   SUBROUTINE ot_mlir_take_step(qs_ot_env, ds, handled)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      REAL(KIND=dp), INTENT(IN)                          :: ds
      LOGICAL, INTENT(OUT)                               :: handled

#if defined(__MLIR_PILOT)
      handled = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      IF (.NOT. ot_mlir_session_is_active(qs_ot_env(1))) RETURN
      CALL cp2k_mlir_ot_take_step(qs_ot_env(1)%mlir_ot_session, REAL(ds, C_DOUBLE), &
                                  MERGE(1_C_INT, 0_C_INT, qs_ot_env(1)%use_dx))
      handled = .TRUE.
#else
      MARK_USED(qs_ot_env)
      MARK_USED(ds)
      handled = .FALSE.
#endif
   END SUBROUTINE ot_mlir_take_step

! **************************************************************************************************
!> \brief Update SX = S@X, P = X^T@SX, cosp/sinp/b-matrices, and C = C0@cosp + X@sinp.
! **************************************************************************************************
   SUBROUTINE ot_mlir_update_orbitals(qs_ot_env, handled)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      LOGICAL, INTENT(OUT)                               :: handled

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle, ispin, nspin
      INTEGER(C_INT)                                     :: res

      handled = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      IF (.NOT. ot_mlir_session_is_active(qs_ot_env(1))) RETURN

      CALL timeset("ot_mlir_update_orbitals", handle)
      nspin = SIZE(qs_ot_env)
      handled = .TRUE.
      DO ispin = 1, nspin
         res = cp2k_mlir_ot_update_orbitals(qs_ot_env(1)%mlir_ot_session, INT(ispin - 1, C_INT))
         IF (res == 0_C_INT) THEN
            handled = .FALSE.
            EXIT
         END IF
      END DO
      CALL timestop(handle)
#else
      MARK_USED(qs_ot_env)
      handled = .FALSE.
#endif
   END SUBROUTINE ot_mlir_update_orbitals

! **************************************************************************************************
!> \brief Compute density matrix P = C @ diag(occ) @ C^T directly into DBCSR blocks (zero MPI!).
! **************************************************************************************************
   SUBROUTINE ot_mlir_compute_dm(qs_ot_env, ispin, mo_set, density_matrix, handled)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      INTEGER, INTENT(IN)                                :: ispin
      TYPE(mo_set_type), INTENT(IN)                      :: mo_set
      TYPE(dbcsr_type), INTENT(INOUT)                    :: density_matrix
      LOGICAL, INTENT(OUT)                               :: handled

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle
      INTEGER(C_INT)                                     :: res, unif_c
      LOGICAL                                            :: ok
      TYPE(dbcsr_blocks_t)                               :: blks

      handled = .FALSE.
      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      IF (.NOT. ot_mlir_session_is_active(qs_ot_env(1))) RETURN
      IF (cp2k_mlir_ot_dm_enabled() == 0_C_INT) RETURN
      IF (ispin < 1 .OR. ispin > SIZE(qs_ot_env)) RETURN
      IF (.NOT. ASSOCIATED(mo_set%occupation_numbers)) RETURN

      CALL timeset("ot_mlir_compute_dm", handle)
      CALL extract_dbcsr_blocks(density_matrix, blks, ok)
      IF (ok) THEN
         unif_c = MERGE(1_C_INT, 0_C_INT, &
                        mo_set%uniform_occupation .AND. (mo_set%homo == mo_set%nmo))
         res = cp2k_mlir_ot_compute_dm(qs_ot_env(1)%mlir_ot_session, INT(ispin - 1, C_INT), &
                                       unif_c, REAL(mo_set%maxocc, C_DOUBLE), &
                                       mo_set%occupation_numbers, blks%nblk, blks%ro, blks%co, &
                                       blks%rs, blks%cs, blks%ptrs)
         handled = (res /= 0_C_INT)
      END IF
      CALL release_dbcsr_blocks(blks)
      CALL timestop(handle)
#else
      MARK_USED(qs_ot_env)
      MARK_USED(ispin)
      MARK_USED(mo_set)
      MARK_USED(density_matrix)
      handled = .FALSE.
#endif
   END SUBROUTINE ot_mlir_compute_dm

! **************************************************************************************************
!> \brief Sync resident orbitals C -> mo_coeff_b (and optionally HC -> mo_derivs) to DBCSR.
! **************************************************************************************************
   SUBROUTINE ot_mlir_sync_to_dbcsr(qs_ot_env, mos, mo_derivs)
      TYPE(qs_ot_type), DIMENSION(:), POINTER            :: qs_ot_env
      TYPE(mo_set_type), DIMENSION(:), INTENT(INOUT)     :: mos
      TYPE(dbcsr_p_type), DIMENSION(:), OPTIONAL, &
         POINTER                                         :: mo_derivs

#if defined(__MLIR_PILOT)
      INTEGER                                            :: handle, ispin, nspin
      INTEGER(C_INT)                                     :: res
      LOGICAL                                            :: ok
      TYPE(C_PTR)                                        :: sess
      TYPE(dbcsr_blocks_t)                               :: blks
      TYPE(dbcsr_type), POINTER                          :: mo_coeff_b

      IF (.NOT. ASSOCIATED(qs_ot_env)) RETURN
      sess = qs_ot_env(1)%mlir_ot_session
      IF (.NOT. C_ASSOCIATED(sess)) RETURN
      IF (.NOT. ot_mlir_session_is_active(qs_ot_env(1))) RETURN

      CALL timeset("ot_mlir_sync_dbcsr", handle)
      nspin = SIZE(qs_ot_env)
      DO ispin = 1, nspin
         CALL get_mo_set(mo_set=mos(ispin), mo_coeff_b=mo_coeff_b)
         IF (ASSOCIATED(mo_coeff_b)) THEN
            CALL dbcsr_reserve_all_blocks(mo_coeff_b)
            CALL extract_dbcsr_blocks(mo_coeff_b, blks, ok)
            IF (ok) THEN
               res = cp2k_mlir_ot_sync_c_to_dbcsr(sess, INT(ispin - 1, C_INT), blks%nblk, &
                                                  blks%ro, blks%co, blks%rs, blks%cs, blks%ptrs)
               CPASSERT(res /= 0_C_INT)
            END IF
            CALL release_dbcsr_blocks(blks)
         END IF
         IF (PRESENT(mo_derivs)) THEN
            IF (ASSOCIATED(mo_derivs)) THEN
               IF (ispin <= SIZE(mo_derivs)) THEN
                  IF (ASSOCIATED(mo_derivs(ispin)%matrix)) THEN
                     CALL dbcsr_reserve_all_blocks(mo_derivs(ispin)%matrix)
                     CALL extract_dbcsr_blocks(mo_derivs(ispin)%matrix, blks, ok)
                     IF (ok) THEN
                        res = cp2k_mlir_ot_sync_hc_to_dbcsr(sess, INT(ispin - 1, C_INT), &
                                                            blks%nblk, blks%ro, blks%co, blks%rs, &
                                                            blks%cs, blks%ptrs)
                     END IF
                     CALL release_dbcsr_blocks(blks)
                  END IF
               END IF
            END IF
         END IF
      END DO
      CALL timestop(handle)
#else
      MARK_USED(qs_ot_env)
      MARK_USED(mos)
      IF (PRESENT(mo_derivs)) THEN
         MARK_USED(mo_derivs)
      END IF
#endif
   END SUBROUTINE ot_mlir_sync_to_dbcsr

END MODULE qs_ot_mlir
