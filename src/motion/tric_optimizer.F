!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Lightweight native Fortran 2008 CP2K TRIC geometry and cell optimizer (L-BFGS only).
!> \details Reuses CP2K's native gopt_f_methods (cp_eval_at, gopt_f_io_*, gopt_f_set_h_ref,
!>          gopt_f_restore_cell_manifold, gopt_f_project_*), cell_manifold_utils for CELL_OPT,
!>          fix_atom_control, and periodic_table, paired with an O(m*q) L-BFGS trust-region
!>          backend and zero modifications to Quickstep modules.
! **************************************************************************************************
MODULE tric_optimizer

   USE atomic_kind_list_types,          ONLY: atomic_kind_list_type
   USE atomic_kind_types,               ONLY: get_atomic_kind,&
                                              get_atomic_kind_set
   USE cell_manifold_utils,             ONLY: cell_manifold_chart_eval,&
                                              info_ok,&
                                              n_slot,&
                                              slot_bx,&
                                              slot_cx,&
                                              slot_cy
   USE cell_types,                      ONLY: cell_type,&
                                              pbc
   USE constraint_fxd,                  ONLY: fix_atom_control
   USE cp_external_control,             ONLY: external_control
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_type,&
                                              cp_to_string
   USE cp_output_handling,              ONLY: cp_iterate,&
                                              cp_print_key_finished_output,&
                                              cp_print_key_unit_nr
   USE cp_subsys_types,                 ONLY: cp_subsys_get,&
                                              cp_subsys_type,&
                                              unpack_subsys_particles
   USE force_env_types,                 ONLY: force_env_get,&
                                              force_env_type
   USE global_types,                    ONLY: global_environment_type
   USE gopt_f_methods,                  ONLY: &
        apply_cell_change, cp_eval_at, gopt_f_ii, gopt_f_io, gopt_f_io_finalize, gopt_f_io_init, &
        gopt_f_project_coord, gopt_f_project_vector, gopt_f_restore_cell_manifold, &
        gopt_f_set_h_ref, print_geo_opt_header, print_geo_opt_nc
   USE gopt_f_types,                    ONLY: gopt_f_type
   USE gopt_param_types,                ONLY: gopt_param_type
   USE ieee_arithmetic,                 ONLY: ieee_is_finite
   USE input_constants,                 ONLY: default_cell_method_id,&
                                              default_minimization_method_id
   USE input_section_types,             ONLY: section_vals_get,&
                                              section_vals_get_subs_vals,&
                                              section_vals_type,&
                                              section_vals_val_get,&
                                              section_vals_val_set
   USE kinds,                           ONLY: default_string_length,&
                                              dp
   USE machine,                         ONLY: m_flush,&
                                              m_walltime
   USE mathlib,                         ONLY: inv_3x3
   USE message_passing,                 ONLY: mp_para_env_type
   USE particle_list_types,             ONLY: particle_list_type
   USE particle_types,                  ONLY: particle_type
   USE periodic_table,                  ONLY: get_ptable_info
   USE tric_coords,                     ONLY: &
        tric_err_invalid, tric_err_numerical, tric_err_unrealizable, tric_geom_eps, tric_ok, &
        tric_transform_attempt_realize, tric_transform_cart_step, tric_transform_diff, &
        tric_transform_grad, tric_transform_guess_hess_diag, tric_transform_init, &
        tric_transform_needs_rebuild, tric_transform_release, tric_transform_type
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'tric_optimizer'

   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_cell_distort_tol = 0.05_dp
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_max_strain_step = 0.05_dp
   ! Trust-region actual/predicted energy change ratio thresholds
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_rho_good = 0.75_dp
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_rho_okay = 0.25_dp
   REAL(KIND=dp), PARAMETER, PRIVATE :: tric_rho_reject = -1.0_dp
   INTEGER, PARAMETER, PRIVATE       :: tric_history_reset_rejects = 3
   INTEGER, PARAMETER, PRIVATE       :: tric_quality_good = 1, &
                                        tric_quality_okay = 2, &
                                        tric_quality_poor = 3, &
                                        tric_quality_reject = 4

   TYPE, PUBLIC :: tric_backend_type
      INTEGER                            :: q_size = 0
      INTEGER                            :: lbfgs_history = 10
      INTEGER                            :: lbfgs_count = 0
      REAL(KIND=dp)                      :: trust = 0.1_dp
      REAL(KIND=dp)                      :: trust_min = 1.0E-5_dp
      REAL(KIND=dp)                      :: trust_max = 1.0_dp
      REAL(KIND=dp)                      :: energy_tol = 1.0E-6_dp
      REAL(KIND=dp)                      :: accepted_e = 0.0_dp
      REAL(KIND=dp), ALLOCATABLE         :: accepted_grad(:)
      REAL(KIND=dp), ALLOCATABLE         :: init_diag(:)
      REAL(KIND=dp), ALLOCATABLE         :: lbfgs_step(:, :)
      REAL(KIND=dp), ALLOCATABLE         :: lbfgs_dg(:, :)
      REAL(KIND=dp), ALLOCATABLE         :: lbfgs_bstep(:, :)
      REAL(KIND=dp), ALLOCATABLE         :: lbfgs_sbs(:)
      REAL(KIND=dp), ALLOCATABLE         :: lbfgs_sy(:)
      INTEGER                            :: reject_count = 0
   END TYPE tric_backend_type

   PUBLIC :: geoopt_tric, &
             tric_backend_init, &
             tric_backend_release, &
             tric_backend_observe_initial, &
             tric_backend_raw_step, &
             tric_backend_observe_trial

CONTAINS

! **************************************************************************************************
!> \brief Initialize L-BFGS trust-region backend.
!> \param be backend state
!> \param q_size total internal coordinate dimension
!> \param lbfgs_history number of L-BFGS secant pairs
!> \param trust_init initial trust radius
!> \param trust_min minimum trust radius
!> \param trust_max maximum trust radius
!> \param energy_tol near-convergence energy tolerance
!> \param init_diag initial diagonal Hessian estimate (q_size)
!> \param status tric_ok on success
! **************************************************************************************************
   SUBROUTINE tric_backend_init(be, q_size, lbfgs_history, trust_init, trust_min, trust_max, &
                                energy_tol, init_diag, status)
      TYPE(tric_backend_type), INTENT(OUT)               :: be
      INTEGER, INTENT(IN)                                :: q_size, lbfgs_history
      REAL(KIND=dp), INTENT(IN)                          :: trust_init, trust_min, trust_max, &
                                                            energy_tol, init_diag(q_size)
      INTEGER, INTENT(OUT)                               :: status

      status = tric_ok
      IF (q_size <= 0 .OR. lbfgs_history <= 0 .OR. &
          .NOT. (trust_min > 0.0_dp .AND. trust_min <= trust_init .AND. trust_init <= trust_max)) THEN
         status = tric_err_invalid; RETURN
      END IF
      IF (.NOT. ALL(ieee_is_finite(init_diag)) .OR. ANY(init_diag <= 0.0_dp)) THEN
         status = tric_err_numerical; RETURN
      END IF
      be%q_size = q_size; be%lbfgs_history = lbfgs_history; be%lbfgs_count = 0
      be%trust = trust_init; be%trust_min = trust_min; be%trust_max = trust_max
      be%energy_tol = energy_tol; be%reject_count = 0
      ALLOCATE (be%accepted_grad(q_size), be%init_diag(q_size), &
                be%lbfgs_step(q_size, lbfgs_history), be%lbfgs_dg(q_size, lbfgs_history), &
                be%lbfgs_bstep(q_size, lbfgs_history), be%lbfgs_sbs(lbfgs_history), &
                be%lbfgs_sy(lbfgs_history))
      be%accepted_grad = 0.0_dp; be%init_diag = init_diag
      be%lbfgs_step = 0.0_dp; be%lbfgs_dg = 0.0_dp; be%lbfgs_bstep = 0.0_dp
      be%lbfgs_sbs = 0.0_dp; be%lbfgs_sy = 0.0_dp
   END SUBROUTINE tric_backend_init

! **************************************************************************************************
!> \brief Release L-BFGS backend allocations.
!> \param be backend state
! **************************************************************************************************
   SUBROUTINE tric_backend_release(be)
      TYPE(tric_backend_type), INTENT(INOUT)             :: be

      IF (ALLOCATED(be%accepted_grad)) DEALLOCATE (be%accepted_grad, be%init_diag, be%lbfgs_step, &
                                                   be%lbfgs_dg, be%lbfgs_bstep, be%lbfgs_sbs, &
                                                   be%lbfgs_sy)
      be%q_size = 0; be%lbfgs_count = 0
   END SUBROUTINE tric_backend_release

! **************************************************************************************************
!> \brief Register initial energy and internal gradient with backend.
!> \param be backend state
!> \param energy initial objective energy
!> \param grad initial internal gradient (be%q_size)
! **************************************************************************************************
   SUBROUTINE tric_backend_observe_initial(be, energy, grad)
      TYPE(tric_backend_type), INTENT(INOUT)             :: be
      REAL(KIND=dp), INTENT(IN)                          :: energy, grad(be%q_size)

      be%accepted_e = energy; be%accepted_grad = grad; be%reject_count = 0
   END SUBROUTINE tric_backend_observe_initial

! **************************************************************************************************
!> \brief Apply forward L-BFGS Hessian approximation out_vec = B * v_in.
!> \param be backend state
!> \param v_in input vector (be%q_size)
!> \param out_vec output vector (be%q_size)
! **************************************************************************************************
   PURE SUBROUTINE lbfgs_hess_action(be, v_in, out_vec)
      TYPE(tric_backend_type), INTENT(IN)                :: be
      REAL(KIND=dp), INTENT(IN)                          :: v_in(be%q_size)
      REAL(KIND=dp), INTENT(OUT)                         :: out_vec(be%q_size)

      INTEGER                                            :: k
      REAL(KIND=dp)                                      :: s_res, y_v

      out_vec = be%init_diag*v_in
      DO k = 1, be%lbfgs_count
         s_res = DOT_PRODUCT(be%lbfgs_step(:, k), out_vec)/be%lbfgs_sbs(k)
         y_v = DOT_PRODUCT(be%lbfgs_dg(:, k), v_in)/be%lbfgs_sy(k)
         out_vec = out_vec - be%lbfgs_bstep(:, k)*s_res + be%lbfgs_dg(:, k)*y_v
      END DO
   END SUBROUTINE lbfgs_hess_action

! **************************************************************************************************
!> \brief Compute unconstrained L-BFGS step via two-loop recursion.
!> \param be backend state
!> \param raw_dq output step (be%q_size)
!> \param status tric_ok or tric_err_numerical
! **************************************************************************************************
   SUBROUTINE tric_backend_raw_step(be, raw_dq, status)
      TYPE(tric_backend_type), INTENT(IN)                :: be
      REAL(KIND=dp), INTENT(OUT)                         :: raw_dq(be%q_size)
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: k, m
      REAL(KIND=dp)                                      :: beta
      REAL(KIND=dp), ALLOCATABLE                         :: alpha(:)

      status = tric_ok; m = be%lbfgs_count
      ALLOCATE (alpha(MAX(1, m)))
      raw_dq = be%accepted_grad
      DO k = m, 1, -1
         alpha(k) = DOT_PRODUCT(be%lbfgs_step(:, k), raw_dq)/be%lbfgs_sy(k)
         raw_dq = raw_dq - alpha(k)*be%lbfgs_dg(:, k)
      END DO
      raw_dq = raw_dq/be%init_diag
      DO k = 1, m
         beta = DOT_PRODUCT(be%lbfgs_dg(:, k), raw_dq)/be%lbfgs_sy(k)
         raw_dq = raw_dq + (alpha(k) - beta)*be%lbfgs_step(:, k)
      END DO
      raw_dq = -raw_dq
      DEALLOCATE (alpha)
      IF (.NOT. ALL(ieee_is_finite(raw_dq))) status = tric_err_numerical
   END SUBROUTINE tric_backend_raw_step

! **************************************************************************************************
!> \brief Evaluate trust-region step quality, decide acceptance, update L-BFGS and trust radius.
!> \param be backend state
!> \param energy trial objective energy
!> \param grad trial internal gradient (be%q_size)
!> \param realized_dq actual realized internal step (be%q_size)
!> \param actual_rms actual Cartesian step RMSD
!> \param pred_de predicted quadratic energy change
!> \param accepted .TRUE. if trial step is accepted
!> \param status tric_ok or error code
! **************************************************************************************************
   SUBROUTINE tric_backend_observe_trial(be, energy, grad, realized_dq, actual_rms, pred_de, &
                                         accepted, status)
      TYPE(tric_backend_type), INTENT(INOUT)             :: be
      REAL(KIND=dp), INTENT(IN)                          :: energy, grad(be%q_size), &
                                                            realized_dq(be%q_size), actual_rms
      REAL(KIND=dp), INTENT(OUT)                         :: pred_de
      LOGICAL, INTENT(OUT)                               :: accepted
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: k, quality
      REAL(KIND=dp)                                      :: actual_de, q_ratio, sbs, sn, step_trust, &
                                                            sy, yn
      REAL(KIND=dp), ALLOCATABLE                         :: bs(:), y(:)

      status = tric_ok; accepted = .FALSE.; pred_de = 0.0_dp
      IF (.NOT. (ieee_is_finite(energy) .AND. ieee_is_finite(actual_rms) .AND. &
                 actual_rms >= 0.0_dp)) THEN
         status = tric_err_invalid; RETURN
      END IF
      IF (.NOT. (ALL(ieee_is_finite(grad)) .AND. ALL(ieee_is_finite(realized_dq)))) THEN
         status = tric_err_numerical; RETURN
      END IF

      actual_de = energy - be%accepted_e
      ALLOCATE (bs(be%q_size))
      CALL lbfgs_hess_action(be, realized_dq, bs)
      pred_de = DOT_PRODUCT(be%accepted_grad, realized_dq) + 0.5_dp*DOT_PRODUCT(realized_dq, bs)
      IF (.NOT. ieee_is_finite(pred_de)) THEN
         DEALLOCATE (bs); status = tric_err_numerical; RETURN
      END IF

      IF (pred_de >= 0.0_dp) THEN
         ! The ratio has no meaning if the model does not predict a decrease
         quality = MERGE(tric_quality_poor, tric_quality_reject, actual_de < 0.0_dp)
      ELSE
         q_ratio = actual_de/pred_de
         IF (q_ratio > tric_rho_good) THEN
            quality = tric_quality_good
         ELSE IF (q_ratio > tric_rho_okay) THEN
            quality = tric_quality_okay
         ELSE IF (q_ratio < tric_rho_reject) THEN
            quality = tric_quality_reject
         ELSE
            quality = tric_quality_poor
         END IF
      END IF

      accepted = quality == tric_quality_good .OR. &
                 quality == tric_quality_okay .OR. &
                 energy < be%accepted_e .OR. &
                 ABS(actual_de) < be%energy_tol
      step_trust = MIN(be%trust, actual_rms)

      IF (accepted) THEN
         y = grad - be%accepted_grad
         sy = DOT_PRODUCT(realized_dq, y)
         sn = NORM2(realized_dq); yn = NORM2(y)
         sbs = DOT_PRODUCT(realized_dq, bs)
         ! Relative criterion: the steps close to convergence are tiny, but still carry the curvature
         IF (sy > 1.0E-4_dp*sn*yn .AND. ieee_is_finite(sbs) .AND. sbs > 0.0_dp) THEN
            IF (be%lbfgs_count < be%lbfgs_history) THEN
               be%lbfgs_count = be%lbfgs_count + 1; k = be%lbfgs_count
               be%lbfgs_step(:, k) = realized_dq; be%lbfgs_dg(:, k) = y
               be%lbfgs_bstep(:, k) = bs; be%lbfgs_sbs(k) = sbs; be%lbfgs_sy(k) = sy
            ELSE
               be%lbfgs_step(:, 1:be%lbfgs_history - 1) = be%lbfgs_step(:, 2:be%lbfgs_history)
               be%lbfgs_dg(:, 1:be%lbfgs_history - 1) = be%lbfgs_dg(:, 2:be%lbfgs_history)
               be%lbfgs_step(:, be%lbfgs_history) = realized_dq
               be%lbfgs_dg(:, be%lbfgs_history) = y
               be%lbfgs_count = 0
               DO k = 1, be%lbfgs_history
                  CALL lbfgs_hess_action(be, be%lbfgs_step(:, k), be%lbfgs_bstep(:, k))
                  be%lbfgs_sbs(k) = DOT_PRODUCT(be%lbfgs_step(:, k), be%lbfgs_bstep(:, k))
                  be%lbfgs_sy(k) = DOT_PRODUCT(be%lbfgs_step(:, k), be%lbfgs_dg(:, k))
                  be%lbfgs_count = k
               END DO
            END IF
         END IF
         DEALLOCATE (y)
         be%accepted_e = energy; be%accepted_grad = grad; be%reject_count = 0
      ELSE
         be%reject_count = be%reject_count + 1
         IF (be%reject_count == tric_history_reset_rejects) be%lbfgs_count = 0
      END IF
      DEALLOCATE (bs)

      IF (quality == tric_quality_good .AND. actual_rms >= 0.75_dp*be%trust) THEN
         be%trust = MIN(SQRT(2.0_dp)*be%trust, be%trust_max)
      ELSE IF (quality == tric_quality_poor .OR. quality == tric_quality_reject) THEN
         be%trust = MAX(0.5_dp*step_trust, be%trust_min)
      END IF
   END SUBROUTINE tric_backend_observe_trial

! **************************************************************************************************
!> \brief Read &TRIC/&CLUSTER and &TRIC/&PAIR_CUTOFF input subsections.
!> \param tric_section &TRIC input section
!> \param natom number of atoms
!> \param cluster_ids output per-atom group IDs (0=ungrouped, >0=group ID)
!> \param pair_elements output (2, npair) atomic numbers
!> \param pair_cutoffs output (npair) cutoffs in bohr
! **************************************************************************************************
   SUBROUTINE read_tric_topology_input(tric_section, natom, cluster_ids, pair_elements, &
                                       pair_cutoffs)
      TYPE(section_vals_type), POINTER                   :: tric_section
      INTEGER, INTENT(IN)                                :: natom
      INTEGER, INTENT(OUT)                               :: cluster_ids(natom)
      INTEGER, ALLOCATABLE, INTENT(OUT)                  :: pair_elements(:, :)
      REAL(KIND=dp), ALLOCATABLE, INTENT(OUT)            :: pair_cutoffs(:)

      CHARACTER(LEN=2)                                   :: sym
      CHARACTER(LEN=default_string_length)               :: clean
      CHARACTER(LEN=default_string_length), &
         DIMENSION(:), POINTER                           :: elem_tokens
      INTEGER                                            :: i, idx, ig, ios, k, n_ids, n_list, &
                                                            npair, z_val
      INTEGER, DIMENSION(:), POINTER                     :: tmplist
      LOGICAL                                            :: cut_explicit, elem_explicit, explicit, &
                                                            found, has_ids, has_list
      REAL(KIND=dp)                                      :: cutoff
      TYPE(section_vals_type), POINTER                   :: sub_sec

      cluster_ids = 0; NULLIFY (sub_sec, tmplist, elem_tokens)
      sub_sec => section_vals_get_subs_vals(tric_section, "CLUSTER")
      CALL section_vals_get(sub_sec, explicit=explicit)
      IF (explicit) THEN
         CALL section_vals_val_get(sub_sec, "LIST", n_rep_val=n_list)
         CALL section_vals_val_get(sub_sec, "IDS", explicit=has_ids, n_rep_val=n_ids)
         has_list = (n_list > 0)
         IF (has_list .EQV. has_ids) CPABORT("TRIC &CLUSTER must specify either LIST or IDS.")
         IF (has_list) THEN
            DO ig = 1, n_list
               NULLIFY (tmplist)
               CALL section_vals_val_get(sub_sec, "LIST", i_rep_val=ig, i_vals=tmplist)
               IF (.NOT. ASSOCIATED(tmplist)) CPABORT("TRIC &CLUSTER LIST entry is empty.")
               IF (SIZE(tmplist) == 0) CPABORT("TRIC &CLUSTER LIST entry is empty.")
               DO k = 1, SIZE(tmplist)
                  idx = tmplist(k)
                  IF (idx < 1 .OR. idx > natom) THEN
                     CALL cp_abort(__LOCATION__, "TRIC &CLUSTER LIST atom index "// &
                                   TRIM(ADJUSTL(cp_to_string(idx)))//" out of range.")
                  END IF
                  IF (cluster_ids(idx) /= 0) THEN
                     CALL cp_abort(__LOCATION__, "TRIC &CLUSTER LIST duplicate atom "// &
                                   TRIM(ADJUSTL(cp_to_string(idx)))//".")
                  END IF
                  cluster_ids(idx) = ig
               END DO
            END DO
         ELSE
            IF (n_ids /= 1) CPABORT("TRIC &CLUSTER IDS must appear once.")
            CALL section_vals_val_get(sub_sec, "IDS", i_vals=tmplist)
            IF (.NOT. ASSOCIATED(tmplist)) CPABORT("TRIC &CLUSTER IDS must not be empty.")
            IF (SIZE(tmplist) /= natom .OR. ANY(tmplist < 0)) THEN
               CPABORT("TRIC &CLUSTER IDS must provide natom non-negative integers.")
            END IF
            cluster_ids = tmplist(1:natom)
         END IF
      END IF

      sub_sec => section_vals_get_subs_vals(tric_section, "PAIR_CUTOFF")
      CALL section_vals_get(sub_sec, explicit=explicit, n_repetition=npair)
      IF (.NOT. explicit) npair = 0
      ALLOCATE (pair_elements(2, npair), pair_cutoffs(npair))
      DO i = 1, npair
         CALL section_vals_val_get(sub_sec, "ELEMENTS", i_rep_section=i, c_vals=elem_tokens, &
                                   explicit=elem_explicit)
         CALL section_vals_val_get(sub_sec, "CUTOFF", i_rep_section=i, r_val=cutoff, &
                                   explicit=cut_explicit)
         IF (.NOT. elem_explicit .OR. .NOT. ASSOCIATED(elem_tokens) .OR. .NOT. cut_explicit .OR. &
             cutoff <= 0.0_dp) CPABORT("TRIC &PAIR_CUTOFF requires ELEMENTS (2) and CUTOFF > 0.")
         IF (SIZE(elem_tokens) /= 2) CPABORT("TRIC &PAIR_CUTOFF ELEMENTS requires two entries.")
         DO k = 1, 2
            clean = ADJUSTL(elem_tokens(k))
            READ (clean, *, IOSTAT=ios) z_val
            IF (ios /= 0) THEN
               IF (LEN_TRIM(clean) == 0 .OR. LEN_TRIM(clean) > 2) THEN
                  CPABORT("TRIC &PAIR_CUTOFF invalid element: "//TRIM(clean))
               END IF
               sym = clean(1:2)
               CALL get_ptable_info(symbol=sym, number=z_val, found=found)
               IF (.NOT. found) CPABORT("TRIC &PAIR_CUTOFF unknown element: "//TRIM(clean))
            END IF
            IF (z_val < 1 .OR. z_val > 118) CPABORT("TRIC &PAIR_CUTOFF Z out of [1, 118].")
            pair_elements(k, i) = z_val
         END DO
         pair_cutoffs(i) = cutoff
      END DO
   END SUBROUTINE read_tric_topology_input

! **************************************************************************************************
!> \brief Compute actual step RMSD (bohr) and optional max per-atom displacement.
!> \param natom number of atoms
!> \param ndof_cell number of cell manifold DOFs
!> \param x_eval evaluated optimizer coordinates
!> \param x_acc accepted optimizer coordinates
!> \param max_atom_out optional maximum per-atom displacement
!> \return per-atom RMS displacement in bohr
! **************************************************************************************************
   FUNCTION compute_step_rms(natom, ndof_cell, x_eval, x_acc, max_atom_out) RESULT(rms)
      INTEGER, INTENT(IN)                                :: natom, ndof_cell
      REAL(KIND=dp), INTENT(IN)                          :: x_eval(:), x_acc(:)
      REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: max_atom_out
      REAL(KIND=dp)                                      :: rms

      INTEGER                                            :: i
      REAL(KIND=dp)                                      :: d2, max_a, sum2

      sum2 = 0.0_dp; max_a = 0.0_dp
      DO i = 1, natom
         d2 = SUM((x_eval(3*(i - 1) + 1:3*i) - x_acc(3*(i - 1) + 1:3*i))**2)
         sum2 = sum2 + d2; max_a = MAX(max_a, SQRT(d2))
      END DO
      sum2 = sum2 + SUM((x_eval(3*natom + 1:3*natom + ndof_cell) - &
                         x_acc(3*natom + 1:3*natom + ndof_cell))**2)
      rms = SQRT(sum2/REAL(natom, dp))
      IF (PRESENT(max_atom_out)) max_atom_out = max_a
   END FUNCTION compute_step_rms

! **************************************************************************************************
!> \brief Realize a joint internal step dq_joint into CP2K coordinates x_trial and compute RMS metric.
!> \param tf TRIC coordinate transform
!> \param gopt_env optimization environment
!> \param natom number of atoms
!> \param ndof_cell number of cell manifold DOFs
!> \param x_acc accepted optimizer coordinates
!> \param cell_scale cell coordinate scale s_c
!> \param max_disp maximum per-atom displacement cap
!> \param trust_eff current trust radius target
!> \param dq_joint requested joint internal step
!> \param linear_only .TRUE. for fast linear Cartesian estimate
!> \param x_trial output trial optimizer coordinates
!> \param rms_out effective step RMSD for trust-region scaling
!> \param bork .TRUE. if realization or cell chart failed
!> \param status tric_ok unless fatal error
! **************************************************************************************************
   SUBROUTINE realize_joint_step(tf, gopt_env, natom, ndof_cell, x_acc, cell_scale, max_disp, &
                                 trust_eff, dq_joint, linear_only, x_trial, rms_out, bork, status)
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      TYPE(gopt_f_type), POINTER                         :: gopt_env
      INTEGER, INTENT(IN)                                :: natom, ndof_cell
      REAL(KIND=dp), INTENT(IN)                          :: x_acc(:), cell_scale, max_disp, &
                                                            trust_eff, dq_joint(:)
      LOGICAL, INTENT(IN)                                :: linear_only
      REAL(KIND=dp), INTENT(OUT)                         :: x_trial(:), rms_out
      LOGICAL, INTENT(OUT)                               :: bork
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: i, info, qa
      REAL(KIND=dp)                                      :: max_atom, q_cell(n_slot), strain_norm
      REAL(KIND=dp), ALLOCATABLE                         :: dx(:, :), xyz_acc(:, :), xyz_new(:, :)

      status = tric_ok; bork = .FALSE.; rms_out = 0.0_dp; qa = tf%q_size
      ALLOCATE (xyz_acc(3, natom), xyz_new(3, natom), dx(3, natom))
      xyz_acc = RESHAPE(x_acc(1:3*natom), [3, natom])

      IF (qa == 0) THEN
         dx = 0.0_dp
      ELSE IF (linear_only) THEN
         CALL tric_transform_cart_step(tf, xyz_acc, dq_joint(1:qa), dx, status)
         IF (status /= tric_ok) THEN
            bork = .TRUE.; IF (status == tric_err_numerical) status = tric_ok
            DEALLOCATE (xyz_acc, xyz_new, dx); RETURN
         END IF
      ELSE
         CALL tric_transform_attempt_realize(tf, xyz_acc, dq_joint(1:qa), xyz_new, bork, status)
         IF (status /= tric_ok .OR. bork) THEN
            DEALLOCATE (xyz_acc, xyz_new, dx); RETURN
         END IF
         DO i = 1, natom
            dx(:, i) = pbc(xyz_acc(:, i), xyz_new(:, i), tf%cell)
         END DO
      END IF

      ! dx vanishes for fixed components up to rounding, which must not accumulate over the steps
      x_trial(1:3*natom) = RESHAPE(xyz_acc + MERGE(dx, 0.0_dp, tf%is_free), [3*natom])
      strain_norm = 0.0_dp
      IF (ndof_cell > 0) THEN
         x_trial(3*natom + 1:3*natom + ndof_cell) = &
            x_acc(3*natom + 1:3*natom + ndof_cell) + dq_joint(qa + 1:qa + ndof_cell)/cell_scale
         strain_norm = NORM2(dq_joint(qa + 1:qa + ndof_cell))
         CALL cell_manifold_chart_eval(gopt_env%cell_env%manifold, &
                                       x_trial(3*natom + 1:3*natom + ndof_cell), q_cell, info)
         IF (info /= info_ok) THEN
            bork = .TRUE.; DEALLOCATE (xyz_acc, xyz_new, dx); RETURN
         END IF
      END IF

      CALL gopt_f_project_coord(gopt_env, x_trial)
      rms_out = compute_step_rms(natom, ndof_cell, x_trial, x_acc, max_atom_out=max_atom)
      IF (max_disp > 0.0_dp .AND. max_atom > max_disp) THEN
         rms_out = MAX(rms_out, trust_eff*(max_atom/max_disp))
      END IF
      IF (strain_norm > tric_max_strain_step) THEN
         rms_out = MAX(rms_out, trust_eff*(strain_norm/tric_max_strain_step))
      END IF
      ! The caller branches on this value and calls collective routines
      CALL tf%para_env%bcast(rms_out, tf%para_env%source)
      DEALLOCATE (xyz_acc, xyz_new, dx)
   END SUBROUTINE realize_joint_step

! **************************************************************************************************
!> \brief Propose a trust-region-scaled joint trial geometry x_trial via bisection scaling.
!> \param be L-BFGS backend
!> \param tf TRIC coordinate transform
!> \param gopt_env optimization environment
!> \param natom number of atoms
!> \param ndof_cell number of cell manifold DOFs
!> \param x_acc accepted optimizer coordinates
!> \param cell_scale cell coordinate scale s_c
!> \param max_disp maximum per-atom displacement cap
!> \param x_trial output trial optimizer coordinates
!> \param status tric_ok, tric_err_unrealizable, or tric_err_numerical
! **************************************************************************************************
   SUBROUTINE propose_joint_trial(be, tf, gopt_env, natom, ndof_cell, x_acc, cell_scale, max_disp, &
                                  x_trial, status)
      TYPE(tric_backend_type), INTENT(IN)                :: be
      TYPE(tric_transform_type), INTENT(INOUT)           :: tf
      TYPE(gopt_f_type), POINTER                         :: gopt_env
      INTEGER, INTENT(IN)                                :: natom, ndof_cell
      REAL(KIND=dp), INTENT(IN)                          :: x_acc(:), cell_scale, max_disp
      REAL(KIND=dp), INTENT(OUT)                         :: x_trial(:)
      INTEGER, INTENT(OUT)                               :: status

      INTEGER                                            :: iter, max_bisect, qt
      LOGICAL                                            :: bork
      REAL(KIND=dp)                                      :: est_rms, hi, init_s, lo, mid, rms, &
                                                            target_r, tol_b
      REAL(KIND=dp), ALLOCATABLE                         :: cand_dq(:), cand_x(:), raw_dq(:)

      status = tric_ok; qt = be%q_size; target_r = MAX(be%trust, be%trust_min)
      ALLOCATE (raw_dq(qt), cand_dq(qt), cand_x(SIZE(x_acc)))
      CALL tric_backend_raw_step(be, raw_dq, status)
      IF (status /= tric_ok) THEN
         DEALLOCATE (raw_dq, cand_dq, cand_x); RETURN
      END IF
      CALL tf%para_env%bcast(raw_dq, tf%para_env%source)
      IF (NORM2(raw_dq) == 0.0_dp) THEN
         x_trial = x_acc; DEALLOCATE (raw_dq, cand_dq, cand_x); RETURN
      END IF

      lo = 0.0_dp; hi = 1.0_dp; x_trial = x_acc
      max_bisect = 60; tol_b = 1.0E-8_dp
      IF (tf%nblocks > 1) THEN
         CALL realize_joint_step(tf, gopt_env, natom, ndof_cell, x_acc, cell_scale, max_disp, &
                                 target_r, raw_dq, .TRUE., cand_x, &
                                 est_rms, bork, status)
         IF (status == tric_ok .AND. .NOT. bork .AND. ieee_is_finite(est_rms) .AND. &
             est_rms > 0.0_dp) THEN
            init_s = MIN(1.0_dp, MAX(EPSILON(1.0_dp), target_r/est_rms))
            cand_dq = init_s*raw_dq
            CALL realize_joint_step(tf, gopt_env, natom, ndof_cell, x_acc, cell_scale, max_disp, &
                                    target_r, cand_dq, .FALSE., cand_x, &
                                    rms, bork, status)
            IF (status == tric_ok .AND. .NOT. bork .AND. ieee_is_finite(rms) .AND. &
                rms >= 0.0_dp .AND. rms <= target_r) THEN
               x_trial = cand_x
               IF (init_s >= 1.0_dp) THEN
                  DEALLOCATE (raw_dq, cand_dq, cand_x); RETURN
               END IF
               lo = init_s
               hi = MIN(1.0_dp, init_s*MAX(1.25_dp, 1.05_dp*target_r/MAX(rms, EPSILON(1.0_dp))))
            ELSE
               hi = init_s
            END IF
            max_bisect = 12; tol_b = 1.0E-4_dp
         END IF
      ELSE
         CALL realize_joint_step(tf, gopt_env, natom, ndof_cell, x_acc, cell_scale, max_disp, &
                                 target_r, raw_dq, .FALSE., cand_x, rms, &
                                 bork, status)
         IF (status == tric_ok .AND. .NOT. bork .AND. ieee_is_finite(rms) .AND. &
             rms >= 0.0_dp .AND. rms <= target_r) THEN
            x_trial = cand_x; DEALLOCATE (raw_dq, cand_dq, cand_x); RETURN
         END IF
      END IF

      DO iter = 1, max_bisect
         mid = 0.5_dp*(lo + hi)
         IF (mid == lo .OR. mid == hi) EXIT
         cand_dq = mid*raw_dq
         CALL realize_joint_step(tf, gopt_env, natom, ndof_cell, x_acc, cell_scale, max_disp, &
                                 target_r, cand_dq, .FALSE., cand_x, rms, &
                                 bork, status)
         IF (status == tric_ok .AND. .NOT. bork .AND. ieee_is_finite(rms) .AND. &
             rms >= 0.0_dp .AND. rms <= target_r) THEN
            lo = mid; x_trial = cand_x
         ELSE
            hi = mid
         END IF
         IF (lo > 0.0_dp .AND. (hi - lo) <= tol_b*MAX(1.0_dp, hi)) EXIT
      END DO
      IF (lo <= 0.0_dp) status = tric_err_unrealizable
      DEALLOCATE (raw_dq, cand_dq, cand_x)
   END SUBROUTINE propose_joint_trial

! **************************************************************************************************
!> \brief Make the current cell the reference cell H_ref and transform x_acc and g_acc accordingly.
!> \param gopt_env optimization environment
!> \param cell current simulation cell
!> \param natom number of atoms
!> \param ndof_cell number of cell manifold DOFs
!> \param x_acc accepted optimizer coordinates (updated in place)
!> \param g_acc accepted optimizer gradient (updated in place)
!> \param cell_scale cell scale s_c (updated in place)
! **************************************************************************************************
   SUBROUTINE refresh_cell_reference_frame(gopt_env, cell, natom, ndof_cell, x_acc, g_acc, &
                                           cell_scale)
      TYPE(gopt_f_type), POINTER                         :: gopt_env
      TYPE(cell_type), POINTER                           :: cell
      INTEGER, INTENT(IN)                                :: natom, ndof_cell
      REAL(KIND=dp), INTENT(INOUT)                       :: x_acc(:), g_acc(:), cell_scale

      REAL(KIND=dp)                                      :: h_cur(3, 3), h_cur_inv(3, 3), &
                                                            h_ref_old(3, 3), h_ref_old_inv(3, 3), &
                                                            opt_hmat_cur(3, 3)
      REAL(KIND=dp), ALLOCATABLE                         :: g_u_old(:), overlap(:, :), z_new(:, :), &
                                                            z_old(:, :)

      h_ref_old = gopt_env%h_ref; h_cur = cell%hmat
      opt_hmat_cur = gopt_env%cell_env%opt_cell%hmat
      h_ref_old_inv = inv_3x3(h_ref_old); h_cur_inv = inv_3x3(h_cur)

      IF (ndof_cell > 0) THEN
         z_old = gopt_env%cell_env%manifold%Z(1:n_slot, 1:ndof_cell)
         g_u_old = g_acc(3*natom + 1:3*natom + ndof_cell)
      END IF

      x_acc(1:3*natom) = RESHAPE(MATMUL(MATMUL(h_cur, h_ref_old_inv), &
                                        RESHAPE(x_acc(1:3*natom), [3, natom])), [3*natom])
      g_acc(1:3*natom) = RESHAPE(MATMUL(MATMUL(TRANSPOSE(h_cur_inv), TRANSPOSE(h_ref_old)), &
                                        RESHAPE(g_acc(1:3*natom), [3, natom])), [3*natom])
      CALL gopt_f_set_h_ref(gopt_env, h_cur)
      CALL gopt_f_restore_cell_manifold(gopt_env, opt_hmat_cur, x_acc)

      IF (ndof_cell > 0) THEN
         z_new = gopt_env%cell_env%manifold%Z(1:n_slot, 1:ndof_cell)
         ALLOCATE (overlap(ndof_cell, ndof_cell))
         overlap = MATMUL(TRANSPOSE(z_old), z_new)
         ! du_old = overlap * du_new => virtual work invariance requires g_new = overlap^T * g_old
         g_acc(3*natom + 1:3*natom + ndof_cell) = MATMUL(TRANSPOSE(overlap), g_u_old)
         DEALLOCATE (overlap, z_new, z_old, g_u_old)
      END IF

      cell_scale = 1.0_dp/MAX(1.0E-8_dp, ABS(cell%deth)**(1.0_dp/3.0_dp))
   END SUBROUTINE refresh_cell_reference_frame

! **************************************************************************************************
!> \brief Native Fortran 2008 TRIC optimizer driver for CP2K GEO_OPT and CELL_OPT (L-BFGS).
!> \param force_env CP2K force environment
!> \param gopt_param geometry/cell convergence parameters
!> \param globenv global environment
!> \param geo_section GEO_OPT or CELL_OPT input section
!> \param gopt_env shared optimization environment
!> \param x0 current optimizer coordinate vector [x_ref] or [x_ref, u]
! **************************************************************************************************
   RECURSIVE SUBROUTINE geoopt_tric(force_env, gopt_param, globenv, geo_section, gopt_env, x0)
      TYPE(force_env_type), POINTER                      :: force_env
      TYPE(gopt_param_type), POINTER                     :: gopt_param
      TYPE(global_environment_type), POINTER             :: globenv
      TYPE(section_vals_type), POINTER                   :: geo_section
      TYPE(gopt_f_type), POINTER                         :: gopt_env
      REAL(KIND=dp), DIMENSION(:), POINTER               :: x0

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'geoopt_tric'

      CHARACTER(LEN=5)                                   :: wildcard
      INTEGER :: coord_mode, eval_count, handle, i, ireject, iter_nr, its, last_accepted_its, &
                 lbfgs_history, max_consecutive_rejects, max_evaluations, maxiter, natom, ndf, &
                 ndof_cell, nfree_atom, output_unit, status
      INTEGER, ALLOCATABLE                               :: atomic_numbers(:), cluster_ids(:), &
                                                            pair_elements(:, :)
      LOGICAL :: accepted, conv, force_env_dirty, hit_eval_limit, hit_reject_limit, is_cell_opt, &
                 needs_rebuild, rebuilt, shell_present, should_stop, stop_after_failure
      LOGICAL, ALLOCATABLE                               :: is_free(:, :)
      REAL(KIND=dp) :: actual_rms, bond_scale, cell_scale, cell_stiffness, emin, energy_obj_acc, &
                       energy_obj_trial, energy_tolerance, eold, etot_acc, etot_trial, &
                       f_def(3, 3), max_displacement, pred_de, pres_constr_acc, pres_int_acc, &
                       t_diff, t_now, t_old, trust_initial, trust_max, trust_min
      REAL(KIND=dp), ALLOCATABLE :: dr_cp2k(:), fixed_w(:, :), g_joint(:), pair_cutoffs(:), &
                                    realized_dq(:), x_acc(:), xyz_acc(:, :), xyz_eval(:, :)
      REAL(KIND=dp), DIMENSION(:), POINTER               :: g_acc, g_trial, x_trial
      TYPE(atomic_kind_list_type), POINTER               :: atomic_kinds
      TYPE(cell_type), POINTER                           :: cell
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(cp_subsys_type), POINTER                      :: subsys
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(particle_list_type), POINTER                  :: particles
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(section_vals_type), POINTER                   :: root_section, tric_section
      TYPE(tric_backend_type)                            :: be
      TYPE(tric_transform_type)                          :: tf

      CALL timeset(routineN, handle)
      SELECT CASE (gopt_env%type_id)
      CASE (default_minimization_method_id); is_cell_opt = .FALSE.
      CASE (default_cell_method_id); is_cell_opt = .TRUE.
      CASE DEFAULT
         CPABORT("TRIC optimizer only supports GEO_OPT MINIMIZATION and CELL_OPT.")
      END SELECT

      NULLIFY (atomic_kinds, cell, g_acc, g_trial, logger, para_env, particles, particle_set, &
               root_section, subsys, tric_section, x_trial)
      logger => cp_get_default_logger(); para_env => force_env%para_env
      root_section => force_env%root_section
      tric_section => section_vals_get_subs_vals(geo_section, "TRIC")
      t_old = m_walltime()

      CALL force_env_get(force_env=force_env, subsys=subsys, cell=cell)
      CALL cp_subsys_get(subsys=subsys, atomic_kinds=atomic_kinds, particles=particles)
      CALL get_atomic_kind_set(atomic_kind_set=atomic_kinds%els, shell_present=shell_present)
      IF (shell_present) CPABORT("TRIC optimizer does not support core-shell particles.")

      particle_set => particles%els; natom = particles%n_els; ndf = SIZE(x0)
      ndof_cell = 0
      IF (is_cell_opt) ndof_cell = gopt_env%cell_env%manifold%ndof
      CPASSERT(ndf == 3*natom + ndof_cell)
      maxiter = gopt_param%max_iter; wildcard = " TRIC"

      CALL section_vals_val_get(tric_section, "COORDINATE_MODE", i_val=coord_mode)
      CALL section_vals_val_get(tric_section, "LBFGS_HISTORY", i_val=lbfgs_history)
      CALL section_vals_val_get(tric_section, "MAX_EVALUATIONS", i_val=max_evaluations)
      CALL section_vals_val_get(tric_section, "MAX_CONSECUTIVE_REJECTS", &
                                i_val=max_consecutive_rejects)
      CALL section_vals_val_get(tric_section, "TRUST_INITIAL", r_val=trust_initial)
      CALL section_vals_val_get(tric_section, "TRUST_MIN", r_val=trust_min)
      CALL section_vals_val_get(tric_section, "TRUST_MAX", r_val=trust_max)
      CALL section_vals_val_get(tric_section, "MAX_DISPLACEMENT", r_val=max_displacement)
      CALL section_vals_val_get(tric_section, "BOND_SCALE", r_val=bond_scale)
      CALL section_vals_val_get(tric_section, "ENERGY_TOLERANCE", r_val=energy_tolerance)
      CALL section_vals_val_get(tric_section, "CELL_STIFFNESS", r_val=cell_stiffness)

      IF (lbfgs_history <= 0 .OR. max_consecutive_rejects <= 0 .OR. max_evaluations < 0 .OR. &
          ANY([trust_min, max_displacement, bond_scale, energy_tolerance, cell_stiffness] &
              <= 0.0_dp)) CPABORT("Invalid TRIC input parameter.")
      IF (.NOT. (trust_min <= trust_initial .AND. trust_initial <= trust_max)) THEN
         CPABORT("TRIC trust radii must satisfy TRUST_MIN <= TRUST_INITIAL <= TRUST_MAX.")
      END IF

      ALLOCATE (cluster_ids(natom), atomic_numbers(natom), fixed_w(3, natom))
      CALL read_tric_topology_input(tric_section, natom, cluster_ids, pair_elements, &
                                    pair_cutoffs)
      DO i = 1, natom
         CALL get_atomic_kind(atomic_kind=particle_set(i)%atomic_kind, z=atomic_numbers(i))
      END DO
      fixed_w = 1.0_dp
      CALL fix_atom_control(force_env, fixed_w)
      CALL para_env%min(fixed_w)
      is_free = fixed_w > 0.5_dp
      nfree_atom = COUNT(is_free)
      IF (is_cell_opt .AND. ANY(ANY(is_free, DIM=1) .AND. .NOT. ALL(is_free, DIM=1))) THEN
         IF (.NOT. cell%orthorhombic .OR. &
             (ndof_cell > 0 .AND. &
              ANY(ABS(gopt_env%cell_env%manifold%Z([slot_bx, slot_cx, slot_cy], &
                                                   1:ndof_cell)) > tric_geom_eps))) THEN
            CPABORT("TRIC: partial FIXED_ATOMS needs non-shearing orthorhombic CELL_OPT.")
         END IF
      END IF
      IF (gopt_env%spgr%keep_space_group .AND. ANY(.NOT. is_free)) THEN
         CPABORT("TRIC does not support combining FIXED_ATOMS with KEEP_SPACE_GROUP.")
      END IF

      output_unit = cp_print_key_unit_nr(logger, geo_section, "PRINT%PROGRAM_RUN_INFO", &
                                         extension=".geoLog")
      ALLOCATE (x_acc(ndf), x_trial(ndf), g_acc(ndf), g_trial(ndf), dr_cp2k(ndf))
      ALLOCATE (xyz_acc(3, natom), xyz_eval(3, natom))
      x_acc = x0; x_trial = x0; g_acc = 0.0_dp; g_trial = 0.0_dp

      CALL cp_iterate(logger%iter_info, increment=0, iter_nr_out=iter_nr)
      CALL print_geo_opt_header(gopt_env, output_unit, wildcard)

      CALL gopt_f_project_coord(gopt_env, x0)
      CALL cp_eval_at(gopt_env, x0, etot_acc, g_acc, master=para_env%source, para_env=para_env)
      CALL para_env%bcast(etot_acc, para_env%source)
      CALL para_env%bcast(x0, para_env%source)
      CALL para_env%bcast(g_acc, para_env%source)
      CALL gopt_f_project_vector(gopt_env, g_acc)
      eval_count = 1; x_acc = x0; xyz_acc = RESHAPE(x_acc(1:3*natom), [3, natom])
      energy_obj_acc = obj_energy(etot_acc)
      pres_int_acc = 0.0_dp; pres_constr_acc = 0.0_dp; cell_scale = 1.0_dp
      IF (is_cell_opt) THEN
         pres_int_acc = gopt_env%cell_env%pres_int; pres_constr_acc = gopt_env%cell_env%pres_constr
         IF (ndof_cell > 0) cell_scale = 1.0_dp/MAX(1.0E-8_dp, ABS(cell%deth)**(1.0_dp/3.0_dp))
      END IF

      conv = .FALSE.; force_env_dirty = .FALSE.; hit_eval_limit = .FALSE.
      hit_reject_limit = .FALSE.; stop_after_failure = .FALSE.; last_accepted_its = iter_nr

      IF (nfree_atom + ndof_cell == 0) THEN
         emin = etot_acc; t_now = m_walltime(); t_diff = t_now - t_old; t_old = t_now
         CALL gopt_f_io_init(gopt_env, output_unit, etot_acc, wildcard=wildcard, its=iter_nr, &
                             used_time=t_diff)
         IF (output_unit > 0) THEN
            WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
               "TRIC| No free degrees of freedom; optimization converged."
            CALL m_flush(output_unit)
         END IF
         conv = .TRUE.
      ELSE
         CALL build_coordinates(trust_initial, status)
         IF (status == tric_err_invalid) THEN
            CPABORT("TRIC coordinate construction failed (invalid input or LP64 LAPACK limit).")
         ELSE IF (status /= tric_ok) THEN
            CPABORT("TRIC coordinates do not span all free degrees of freedom.")
         END IF

         IF (output_unit > 0) THEN
            WRITE (UNIT=output_unit, FMT="(/,T2,A,T61,I20)") "TRIC| Number of atoms: ", natom
            WRITE (UNIT=output_unit, FMT="(T2,A,T61,I20)") "TRIC| Number of primitives: ", tf%nprims
            WRITE (UNIT=output_unit, FMT="(T2,A,T61,I20)") "TRIC| Number of DLCs: ", tf%q_size
            WRITE (UNIT=output_unit, FMT="(T2,A,T61,I20)") "TRIC| Number of DLC blocks: ", tf%nblocks
            IF (is_cell_opt) WRITE (UNIT=output_unit, FMT="(T2,A,T61,I20)") &
               "TRIC| Cell manifold DOFs: ", ndof_cell
            CALL m_flush(output_unit)
         END IF

         emin = etot_acc; t_now = m_walltime(); t_diff = t_now - t_old; t_old = t_now
         CALL gopt_f_io_init(gopt_env, output_unit, etot_acc, wildcard=wildcard, its=iter_nr, &
                             used_time=t_diff)
      END IF

      outer_loop: DO its = iter_nr + 1, maxiter
         IF (conv) EXIT outer_loop
         CALL external_control(should_stop, "GEO", globenv=globenv)
         IF (should_stop) EXIT outer_loop
         IF (max_evaluations > 0 .AND. eval_count >= max_evaluations) THEN
            hit_eval_limit = .TRUE.; EXIT outer_loop
         END IF

         ireject = 0
         trial_loop: DO
            IF (max_evaluations > 0 .AND. eval_count >= max_evaluations) THEN
               hit_eval_limit = .TRUE.; EXIT outer_loop
            END IF

            rebuilt = .FALSE.
            DO
               CALL propose_joint_trial(be, tf, gopt_env, natom, ndof_cell, x_acc, cell_scale, &
                                        max_displacement, x_trial, status)
               IF (status == tric_ok) EXIT
               IF (status == tric_err_unrealizable .AND. .NOT. rebuilt) THEN
                  rebuilt = .TRUE.
                  CALL rebuild_coordinates(status)
                  IF (status == tric_ok) CYCLE
               END IF
               IF (output_unit > 0) THEN
                  WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
                     "TRIC| Stopping optimization: could not realize trial step."
                  CALL m_flush(output_unit)
               END IF
               stop_after_failure = .TRUE.; EXIT outer_loop
            END DO

            CALL para_env%bcast(x_trial, para_env%source)
            CALL cp_eval_at(gopt_env, x_trial, etot_trial, g_trial, master=para_env%source, &
                            para_env=para_env)
            force_env_dirty = .TRUE.
            CALL para_env%bcast(etot_trial, para_env%source)
            CALL para_env%bcast(x_trial, para_env%source)
            CALL para_env%bcast(g_trial, para_env%source)
            CALL gopt_f_project_vector(gopt_env, g_trial)
            eval_count = eval_count + 1
            energy_obj_trial = obj_energy(etot_trial)
            xyz_eval = RESHAPE(x_trial(1:3*natom), [3, natom])

            ALLOCATE (g_joint(be%q_size), realized_dq(be%q_size))
            CALL eval_joint_grad(x_trial, g_trial, g_joint, status)
            IF (status == tric_ok .AND. tf%q_size > 0) THEN
               CALL tric_transform_diff(tf, xyz_eval, xyz_acc, realized_dq(1:tf%q_size), status)
            END IF
            IF (status == tric_ok .AND. ndof_cell > 0) THEN
               realized_dq(tf%q_size + 1:be%q_size) = &
                  cell_scale*(x_trial(3*natom + 1:ndf) - x_acc(3*natom + 1:ndf))
            END IF
            IF (status == tric_ok) THEN
               actual_rms = compute_step_rms(natom, ndof_cell, x_trial, x_acc)
               CALL tric_backend_observe_trial(be, energy_obj_trial, g_joint, realized_dq, &
                                               actual_rms, pred_de, accepted, status)
               CALL para_env%bcast(accepted, para_env%source)
               CALL para_env%bcast(be%trust, para_env%source)
            END IF
            DEALLOCATE (g_joint, realized_dq)

            IF (status /= tric_ok) THEN
               CALL revert_accepted()
               IF (output_unit > 0) THEN
                  WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
                     "TRIC| Stopping optimization due to numerical failure during observation."
                  CALL m_flush(output_unit)
               END IF
               stop_after_failure = .TRUE.; EXIT outer_loop
            END IF

            IF (accepted) THEN
               force_env_dirty = .FALSE.
               dr_cp2k = x_trial - x_acc; eold = etot_acc
               x_acc = x_trial; x0 = x_acc; g_acc = g_trial; xyz_acc = xyz_eval
               etot_acc = etot_trial; energy_obj_acc = energy_obj_trial
               IF (is_cell_opt) THEN
                  pres_int_acc = gopt_env%cell_env%pres_int
                  pres_constr_acc = gopt_env%cell_env%pres_constr
               END IF
               last_accepted_its = its

               CALL cp_iterate(logger%iter_info, last=(its == maxiter), iter_nr=its)
               CALL section_vals_val_set(geo_section, "STEP_START_VAL", i_val=its)
               CALL gopt_f_ii(its, output_unit)
               t_now = m_walltime(); t_diff = t_now - t_old; t_old = t_now
               CALL gopt_f_io(gopt_env, force_env, root_section, its, etot_acc, output_unit, &
                              eold, emin, wildcard, gopt_param, ndf, dr_cp2k, g_acc, conv, &
                              pred=pred_de, step=actual_rms, rad=be%trust, used_time=t_diff)
               CALL para_env%bcast(conv, para_env%source)
               IF (etot_acc < emin) emin = etot_acc
               IF (conv .OR. its == maxiter) EXIT outer_loop

               needs_rebuild = .FALSE.
               IF (tf%q_size > 0) CALL tric_transform_needs_rebuild(tf, xyz_acc, needs_rebuild)
               IF (ndof_cell > 0) THEN
                  f_def = MATMUL(cell%hmat, inv_3x3(gopt_env%h_ref))
                  f_def(1, 1) = f_def(1, 1) - 1.0_dp
                  f_def(2, 2) = f_def(2, 2) - 1.0_dp
                  f_def(3, 3) = f_def(3, 3) - 1.0_dp
                  IF (SQRT(SUM(f_def*f_def)) > tric_cell_distort_tol) needs_rebuild = .TRUE.
                  CALL para_env%bcast(needs_rebuild, para_env%source)
               END IF
               IF (needs_rebuild) THEN
                  CALL rebuild_coordinates(status)
                  IF (status /= tric_ok) THEN
                     IF (output_unit > 0) THEN
                        WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
                           "TRIC| Stopping optimization: could not rebuild the coordinates."
                        CALL m_flush(output_unit)
                     END IF
                     stop_after_failure = .TRUE.; EXIT outer_loop
                  END IF
               END IF
               EXIT trial_loop
            ELSE
               CALL revert_accepted()
               ireject = ireject + 1
               IF (output_unit > 0) THEN
                  WRITE (UNIT=output_unit, FMT="(T2,A,I6,A,F20.10,A,I3,A,I3,A,ES10.3)") &
                     "TRIC| Rejected trial (eval ", eval_count, ", E = ", etot_trial, &
                     ", reject ", ireject, "/", max_consecutive_rejects, ", trust = ", be%trust
                  CALL m_flush(output_unit)
               END IF
               CALL external_control(should_stop, "GEO", globenv=globenv)
               IF (should_stop) EXIT outer_loop
               IF (ireject >= max_consecutive_rejects) THEN
                  hit_reject_limit = .TRUE.; EXIT outer_loop
               END IF
            END IF
         END DO trial_loop
      END DO outer_loop

      ! Restore force_env (energy, forces, virial) to match the returned accepted geometry x_acc
      ! for callers such as glbopt_worker when exiting after a rejected trial evaluation.
      IF (.NOT. conv .AND. force_env_dirty) THEN
         IF (output_unit > 0) THEN
            WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
               "TRIC| Re-evaluating accepted geometry to restore force environment."
            CALL m_flush(output_unit)
         END IF
         CALL revert_accepted()
         CALL cp_eval_at(gopt_env, x0, etot_acc, g_acc, master=para_env%source, para_env=para_env)
         CALL para_env%bcast(etot_acc, para_env%source)
         CALL para_env%bcast(x0, para_env%source)
         CALL para_env%bcast(g_acc, para_env%source)
         CALL gopt_f_project_vector(gopt_env, g_acc)
         x_acc = x0
         force_env_dirty = .FALSE.
      END IF

      IF (.NOT. conv) THEN
         IF (hit_eval_limit .AND. output_unit > 0) THEN
            WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
               "*** TRIC MAXIMUM NUMBER OF FORCE EVALUATIONS REACHED ***"
            CALL m_flush(output_unit)
         ELSE IF (hit_reject_limit .AND. output_unit > 0) THEN
            WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
               "*** TRIC MAXIMUM NUMBER OF CONSECUTIVE REJECTIONS REACHED ***"
            CALL m_flush(output_unit)
         ELSE IF (last_accepted_its >= maxiter .AND. .NOT. stop_after_failure) THEN
            CALL print_geo_opt_nc(gopt_env, output_unit)
         END IF
      END IF

      CALL cp_iterate(logger%iter_info, last=.TRUE., increment=0)
      CALL gopt_f_io_finalize(gopt_env, force_env, x0, conv, last_accepted_its, root_section, &
                              para_env, para_env%source, output_unit)
      CALL tric_backend_release(be)
      CALL tric_transform_release(tf)
      DEALLOCATE (atomic_numbers, cluster_ids, fixed_w, is_free, pair_elements, pair_cutoffs)
      DEALLOCATE (x_acc, x_trial, g_acc, g_trial, dr_cp2k, xyz_acc, xyz_eval)
      CALL cp_print_key_finished_output(output_unit, logger, geo_section, &
                                        "PRINT%PROGRAM_RUN_INFO")
      CALL timestop(handle)
   CONTAINS
! **************************************************************************************************
!> \brief Objective energy (potential energy for GEO_OPT, enthalpy for CELL_OPT).
!> \param etot CP2K potential energy
!> \return scalar objective energy
! **************************************************************************************************
      PURE FUNCTION obj_energy(etot) RESULT(e_obj)
         REAL(KIND=dp), INTENT(IN)                          :: etot
         REAL(KIND=dp)                                      :: e_obj

         e_obj = etot
         IF (is_cell_opt) THEN
            e_obj = e_obj + gopt_env%cell_env%pres_ext*cell%deth
            IF (ANY(ABS(gopt_env%cell_env%mtrx) > 0.0_dp)) THEN
               e_obj = e_obj + 0.5_dp*SUM(gopt_env%cell_env%opt_cell%hmat* &
                                          MATMUL(gopt_env%cell_env%opt_cell%hmat, &
                                                 gopt_env%cell_env%mtrx))
            END IF
         END IF
      END FUNCTION obj_energy

! **************************************************************************************************
!> \brief Map CP2K optimizer gradient to joint internal gradient [g_atom, g_u/s_c].
!> \param x_v optimizer coordinates
!> \param g_v optimizer gradient
!> \param gj output joint internal gradient
!> \param st status code
! **************************************************************************************************
      SUBROUTINE eval_joint_grad(x_v, g_v, gj, st)
         REAL(KIND=dp), INTENT(IN)                          :: x_v(:), g_v(:)
         REAL(KIND=dp), INTENT(OUT)                         :: gj(:)
         INTEGER, INTENT(OUT)                               :: st

         st = tric_ok; gj = 0.0_dp
         IF (.NOT. ALL(ieee_is_finite(g_v))) st = tric_err_numerical
         CALL para_env%max(st)
         IF (st == tric_ok .AND. tf%q_size > 0) THEN
            CALL tric_transform_grad(tf, RESHAPE(x_v(1:3*natom), [3, natom]), &
                                     RESHAPE(g_v(1:3*natom), [3, natom]), gj(1:tf%q_size), st)
         END IF
         IF (st == tric_ok .AND. ndof_cell > 0) THEN
            gj(tf%q_size + 1:tf%q_size + ndof_cell) = &
               g_v(3*natom + 1:3*natom + ndof_cell)/cell_scale
         END IF
         IF (st == tric_ok .AND. .NOT. ALL(ieee_is_finite(gj))) st = tric_err_numerical
         CALL para_env%max(st)
         IF (st /= tric_ok) gj = 0.0_dp
      END SUBROUTINE eval_joint_grad

! **************************************************************************************************
!> \brief Build the coordinates and a new L-BFGS model at the accepted geometry.
!> \param trust_val trust radius to start with
!> \param st tric_ok, or an error code if the coordinates do not span all free degrees of freedom
! **************************************************************************************************
      SUBROUTINE build_coordinates(trust_val, st)
         REAL(KIND=dp), INTENT(IN)                          :: trust_val
         INTEGER, INTENT(OUT)                               :: st

         INTEGER                                            :: qa, qt
         REAL(KIND=dp), ALLOCATABLE                         :: gj(:), hdiag(:)

         CALL tric_backend_release(be)
         CALL tric_transform_release(tf)
         CALL tric_transform_init(tf, natom, atomic_numbers, xyz_acc, cell, cluster_ids, bond_scale, &
                                  coord_mode, para_env, st, pair_elements, pair_cutoffs, is_free)
         IF (st == tric_ok .AND. tf%q_size /= COUNT(is_free)) st = tric_err_numerical
         IF (st /= tric_ok) RETURN

         qa = tf%q_size; qt = qa + ndof_cell
         ALLOCATE (hdiag(qt), gj(qt))
         IF (qa > 0) CALL tric_transform_guess_hess_diag(tf, xyz_acc, hdiag(1:qa), st)
         IF (ndof_cell > 0) hdiag(qa + 1:qt) = MAX(1.0_dp, cell_stiffness*ABS(cell%deth))
         IF (st == tric_ok) CALL tric_backend_init(be, qt, lbfgs_history, trust_val, trust_min, &
                                                   trust_max, energy_tolerance, hdiag, st)
         IF (st == tric_ok) CALL eval_joint_grad(x_acc, g_acc, gj, st)
         IF (st == tric_ok) CALL tric_backend_observe_initial(be, energy_obj_acc, gj)
         DEALLOCATE (hdiag, gj)
      END SUBROUTINE build_coordinates

! **************************************************************************************************
!> \brief Rebuild the coordinates at the accepted geometry and cell, keeping the trust radius.
!> \param st tric_ok or error code
! **************************************************************************************************
      SUBROUTINE rebuild_coordinates(st)
         INTEGER, INTENT(OUT)                               :: st

         REAL(KIND=dp)                                      :: trust

         trust = be%trust
         IF (is_cell_opt) THEN
            CALL refresh_cell_reference_frame(gopt_env, cell, natom, ndof_cell, x_acc, g_acc, cell_scale)
            x0 = x_acc; xyz_acc = RESHAPE(x_acc(1:3*natom), [3, natom])
         END IF
         CALL build_coordinates(trust, st)
      END SUBROUTINE rebuild_coordinates

! **************************************************************************************************
!> \brief Restore CP2K subsys/cell geometry back to accepted coordinates x_acc.
! **************************************************************************************************
      SUBROUTINE revert_accepted()
         x0(:) = x_acc(:)
         IF (is_cell_opt) THEN
            CALL apply_cell_change(gopt_env, cell, x0, update_forces=.FALSE.)
            gopt_env%cell_env%pres_int = pres_int_acc
            gopt_env%cell_env%pres_constr = pres_constr_acc
         ELSE
            CALL unpack_subsys_particles(subsys=subsys, r=x0)
         END IF
      END SUBROUTINE revert_accepted
   END SUBROUTINE geoopt_tric

END MODULE tric_optimizer
