!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Per-rank Quickstep accepted electronic-state snapshot and rollback manager for TRIC
!>        fixed-cell (GEO_OPT) and variable-cell (DIRECT_CELL_OPT) optimization.
! **************************************************************************************************
MODULE qs_tric_state
   USE cell_types,                      ONLY: cell_type
   USE cp_control_types,                ONLY: ddapc_restraint_type,&
                                              dft_control_type
   USE cp_dbcsr_api,                    ONLY: dbcsr_copy,&
                                              dbcsr_deallocate_matrix,&
                                              dbcsr_init_p,&
                                              dbcsr_p_type,&
                                              dbcsr_release_p,&
                                              dbcsr_type
   USE cp_dbcsr_operations,             ONLY: copy_dbcsr_to_fm,&
                                              dbcsr_allocate_matrix_set,&
                                              dbcsr_deallocate_matrix_set
   USE cp_fm_struct,                    ONLY: cp_fm_struct_equivalent
   USE cp_fm_types,                     ONLY: cp_fm_create,&
                                              cp_fm_release,&
                                              cp_fm_to_fm,&
                                              cp_fm_type
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_type
   USE cp_output_handling,              ONLY: &
        add_last_symbolic, cp_add_iter_level, cp_iterate, cp_p_file, cp_p_file_each, cp_p_file_if, &
        cp_print_key_finished_output, cp_print_key_should_output, cp_print_key_unit_nr, &
        cp_printkey_is_on, cp_rm_iter_level
   USE cp_output_handling_openpmd,      ONLY: cp_openpmd_close_iterations
   USE input_constants,                 ONLY: do_ddapc_constraint,&
                                              outer_scf_ddapc_constraint,&
                                              outer_scf_s2_constraint,&
                                              wfi_frozen_method_nr
   USE input_section_types,             ONLY: section_vals_get_subs_vals,&
                                              section_vals_type,&
                                              section_vals_val_get
   USE kinds,                           ONLY: dp
   USE message_passing,                 ONLY: mp_para_env_type
   USE particle_types,                  ONLY: particle_type
   USE preconditioner_types,            ONLY: destroy_preconditioner
   USE pw_env_types,                    ONLY: pw_env_get,&
                                              pw_env_type
   USE pw_grid_types,                   ONLY: pw_grid_type
   USE pw_types,                        ONLY: pw_r3d_rs_type
   USE qs_cdft_types,                   ONLY: cdft_checkpoint_capture,&
                                              cdft_checkpoint_release,&
                                              cdft_checkpoint_restore,&
                                              cdft_checkpoint_type,&
                                              cdft_control_type
   USE qs_density_mixing_types,         ONLY: mixing_storage_release
   USE qs_environment_methods,          ONLY: qs_env_rebuild_pw_env
   USE qs_environment_types,            ONLY: get_qs_env,&
                                              qs_environment_type,&
                                              set_qs_env
   USE qs_kind_types,                   ONLY: qs_kind_type
   USE qs_ks_types,                     ONLY: qs_ks_did_change,&
                                              qs_ks_env_type
   USE qs_mo_io,                        ONLY: write_mo_set_low,&
                                              write_mo_set_to_restart
   USE qs_mo_types,                     ONLY: mo_set_type
   USE qs_rho_methods,                  ONLY: qs_rho_rebuild
   USE qs_rho_types,                    ONLY: qs_rho_get,&
                                              qs_rho_release,&
                                              qs_rho_set,&
                                              qs_rho_type
   USE qs_scf_post_gpw,                 ONLY: qs_scf_post_e_density_cube,&
                                              qs_scf_post_v_hartree_cube
   USE qs_scf_types,                    ONLY: qs_scf_env_type,&
                                              scf_env_did_change
   USE qs_wf_history_methods,           ONLY: wfi_create
   USE qs_wf_history_types,             ONLY: qs_wf_history_type,&
                                              qs_wf_snapshot_type,&
                                              wfi_release,&
                                              wfs_clear_sc
   USE scf_control_types,               ONLY: scf_control_type
#include "./base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'qs_tric_state'

   TYPE, PRIVATE :: qs_tric_mo_snap_type
      LOGICAL                                            :: has_mo_coeff = .FALSE.
      TYPE(cp_fm_type)                                   :: mo_coeff = cp_fm_type()
      TYPE(dbcsr_type), POINTER                          :: mo_coeff_b => NULL()
      LOGICAL                                            :: use_mo_coeff_b = .FALSE.
      INTEGER                                            :: nmo = -1
      INTEGER                                            :: nao = -1
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: eigenvalues
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: occupation_numbers
      REAL(KIND=dp)                                      :: maxocc = -1.0_dp
      INTEGER                                            :: nelectron = -1
      REAL(KIND=dp)                                      :: n_el_f = -1.0_dp
      INTEGER                                            :: homo = -1
      INTEGER                                            :: lfomo = -1
      LOGICAL                                            :: uniform_occupation = .FALSE.
      REAL(KIND=dp)                                      :: kTS = -1.0_dp
      REAL(KIND=dp)                                      :: mu = 0.0_dp
      REAL(KIND=dp)                                      :: flexible_electron_count = -1.0_dp
   END TYPE qs_tric_mo_snap_type

   TYPE, PRIVATE :: qs_tric_wfs_snap_type
      LOGICAL                                            :: populated = .FALSE.
      REAL(KIND=dp)                                      :: dt = 1.0_dp
      LOGICAL                                            :: has_wf = .FALSE.
      TYPE(cp_fm_type), ALLOCATABLE, DIMENSION(:)        :: wf
      TYPE(dbcsr_type), POINTER                          :: overlap => NULL()
      TYPE(dbcsr_p_type), DIMENSION(:), POINTER          :: rho_ao => NULL()
   END TYPE qs_tric_wfs_snap_type

   TYPE, PRIVATE :: qs_tric_grid_layout_type
      INTEGER, DIMENSION(3)                              :: npts = 0
      INTEGER, DIMENSION(3)                              :: npts_local = 0
      INTEGER, DIMENSION(2, 3)                           :: bounds = 0
      INTEGER, DIMENSION(2, 3)                           :: bounds_local = 0
      INTEGER                                            :: grid_span = 0
      LOGICAL                                            :: orthorhombic = .TRUE.
      LOGICAL                                            :: spherical = .FALSE.
      LOGICAL                                            :: para_ray_distribution = .FALSE.
      LOGICAL                                            :: para_blocked = .FALSE.
      REAL(KIND=dp), DIMENSION(3)                        :: dr = 0.0_dp
      REAL(KIND=dp), DIMENSION(3, 3)                     :: dh = 0.0_dp
      REAL(KIND=dp)                                      :: dvol = 0.0_dp
      REAL(KIND=dp)                                      :: vol = 0.0_dp
   END TYPE qs_tric_grid_layout_type

   TYPE, PRIVATE :: qs_tric_grid3d_type
      LOGICAL                                            :: has_data = .FALSE.
      LOGICAL                                            :: is_empty = .FALSE.
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: vals
   END TYPE qs_tric_grid3d_type

   TYPE :: qs_tric_state_type
      PRIVATE
      LOGICAL                                            :: active = .FALSE.
      LOGICAL                                            :: initialized = .FALSE.
      LOGICAL                                            :: defer_prev = .FALSE.
      LOGICAL                                            :: cubes_eligible = .FALSE.
      LOGICAL                                            :: need_e_density_grid = .FALSE.
      LOGICAL                                            :: need_v_hartree_grid = .FALSE.
      LOGICAL                                            :: need_wfn_output = .FALSE.
      INTEGER                                            :: nspins = 0
      INTEGER                                            :: scf_iter_count = 1
      INTEGER                                            :: last_wfn_restart_its = -HUGE(0)
      INTEGER                                            :: last_wfn_history_its = -HUGE(0)
      INTEGER                                            :: last_e_dens_its = -HUGE(0)
      INTEGER                                            :: last_v_hart_its = -HUGE(0)
      INTEGER                                            :: n_accept_saves = 0
      INTEGER                                            :: n_reject_restores = 0
      INTEGER                                            :: n_local_copy_passes = 0
      ! Accepted MOs
      TYPE(qs_tric_mo_snap_type), ALLOCATABLE, DIMENSION(:) :: mos
      LOGICAL                                            :: has_mos_last_converged = .FALSE.
      TYPE(qs_tric_mo_snap_type), ALLOCATABLE, DIMENSION(:) :: mos_last_converged
      ! Accepted wavefunction extrapolation history
      LOGICAL                                            :: has_wf_history = .FALSE.
      TYPE(qs_wf_history_type), POINTER                  :: wf_history_ref => NULL()
      INTEGER                                            :: wf_memory_depth = 0
      INTEGER                                            :: wf_snapshot_count = 0
      INTEGER                                            :: wf_last_state_index = 1
      INTEGER                                            :: wf_interpolation_method_nr = -1
      TYPE(qs_tric_wfs_snap_type), ALLOCATABLE, DIMENSION(:) :: wf_slots
      ! Cross-step SCF and outer-SCF state
      REAL(KIND=dp)                                      :: broyden_adaptive_sigma = -1.0_dp
      INTEGER                                            :: scf_ctrl_max_scf = 0
      REAL(KIND=dp)                                      :: scf_ctrl_eps_scf = 0.0_dp
      REAL(KIND=dp)                                      :: scf_ctrl_outer_eps_scf = 0.0_dp
      LOGICAL                                            :: scf_ctrl_outer_have_scf = .FALSE.
      LOGICAL                                            :: has_outer_scf = .FALSE.
      INTEGER                                            :: outer_scf_ihistory = 0
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: outer_scf_history
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: gradient_history
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: variable_history
      LOGICAL                                            :: has_ddapc_strength = .FALSE.
      INTEGER                                            :: ddapc_restraint_idx = 0
      REAL(KIND=dp)                                      :: ddapc_strength = 0.0_dp
      LOGICAL                                            :: has_s2_strength = .FALSE.
      REAL(KIND=dp)                                      :: s2_strength = 0.0_dp
      TYPE(cdft_checkpoint_type)                         :: cdft_snap = cdft_checkpoint_type()
      ! Accepted cell, grid layout, and pool-independent local 3D grid data
      REAL(KIND=dp), DIMENSION(3, 3)                     :: cell_hmat = 0.0_dp
      LOGICAL                                            :: has_grid_layout = .FALSE.
      TYPE(qs_tric_grid_layout_type)                     :: grid_layout = qs_tric_grid_layout_type()
      TYPE(qs_tric_grid3d_type), ALLOCATABLE, DIMENSION(:) :: rho_r
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: tot_rho_r
      TYPE(qs_tric_grid3d_type)                          :: v_hartree = qs_tric_grid3d_type()
   END TYPE qs_tric_state_type

   PUBLIC :: qs_tric_state_type, &
             qs_tric_state_init, &
             qs_tric_state_resolve, &
             qs_tric_state_write_outputs, &
             qs_tric_state_release, &
             qs_tric_state_get_stats

CONTAINS

! **************************************************************************************************
!> \brief Initializes per-rank TRIC Quickstep state manager, validates capability boundaries,
!>        determines required output grids, and enables deferred trial output mode.
!> \param qs_env ...
!> \param state ...
! **************************************************************************************************
   SUBROUTINE qs_tric_state_init(qs_env, state, is_cell_opt)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_tric_state_type), INTENT(INOUT)            :: state
      LOGICAL, INTENT(IN), OPTIONAL                      :: is_cell_opt

      CHARACTER(len=*), PARAMETER                        :: routineN = 'qs_tric_state_init'

      INTEGER                                            :: handle
      LOGICAL                                            :: do_kpoints, my_is_cell_opt
      TYPE(cdft_control_type), POINTER                   :: cdft_control
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(section_vals_type), POINTER                   :: dft_section, input

      CALL timeset(routineN, handle)
      CPASSERT(ASSOCIATED(qs_env))

      my_is_cell_opt = .FALSE.
      IF (PRESENT(is_cell_opt)) my_is_cell_opt = is_cell_opt

      IF (state%active) THEN
         CALL qs_tric_state_release(state, qs_env=qs_env)
      END IF

      NULLIFY (cdft_control, dft_control, input, dft_section, logger)
      logger => cp_get_default_logger()
      CALL get_qs_env(qs_env, &
                      dft_control=dft_control, &
                      do_kpoints=do_kpoints, &
                      input=input)
      CPASSERT(ASSOCIATED(dft_control))
      CPASSERT(ASSOCIATED(input))

      ! Diagnose Quickstep configurations whose extra electronic state is not covered by rollback
      IF (do_kpoints) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support k-point calculations.")
      END IF
      IF (dft_control%qs_control%cdft) THEN
         cdft_control => dft_control%qs_control%cdft_control
         CPASSERT(ASSOCIATED(cdft_control))
         IF (my_is_cell_opt) THEN
            CALL cp_abort(__LOCATION__, &
                          "TRIC Quickstep electronic-state rollback does not support CELL_OPT with CDFT.")
         END IF
         IF (cdft_control%do_et .OR. cdft_control%external_control .OR. cdft_control%transfer_pot) THEN
            CALL cp_abort(__LOCATION__, &
                          "TRIC Quickstep electronic-state rollback does not support multi-state/shared-potential CDFT.")
         END IF
         IF (cdft_control%purge_history) THEN
            CALL cp_abort(__LOCATION__, &
                          "TRIC Quickstep electronic-state rollback does not support CDFT PURGE_HISTORY.")
         END IF
         IF (cdft_control%reuse_precond) THEN
            CALL cp_abort(__LOCATION__, &
                          "TRIC Quickstep electronic-state rollback does not support CDFT REUSE_PRECOND.")
         END IF
      END IF
      IF (dft_control%qs_control%do_ls_scf) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support LS_SCF.")
      END IF
      IF (dft_control%qs_control%do_almo_scf) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support ALMO_SCF.")
      END IF
      IF (dft_control%qs_control%ofgpw) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support OFGPW.")
      END IF
      IF (dft_control%qs_control%lrigpw .OR. dft_control%qs_control%rigpw) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support LRIGPW/RIGPW.")
      END IF
      IF (dft_control%qs_control%gapw) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support GAPW.")
      END IF
      IF (dft_control%qs_control%xtb .AND. dft_control%qs_control%xtb_control%do_tblite) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support TBLite xTB.")
      END IF
      IF (qs_env%harris_method) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support Harris functional.")
      END IF
      IF (qs_env%energy_correction) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support ENERGY_CORRECTION.")
      END IF
      IF (qs_env%excited_state) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support EXCITED_STATES.")
      END IF
      IF (qs_env%run_rtp .OR. qs_env%do_transport) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support RTP or transport.")
      END IF
      IF (qs_env%qmmm) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support QM/MM.")
      END IF
      IF (ASSOCIATED(qs_env%mp2_env) .OR. ASSOCIATED(qs_env%xas_env) .OR. ASSOCIATED(qs_env%admm_env)) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support MP2, XAS, or ADMM.")
      END IF
      IF (dft_control%qs_control%wf_interpolation_method_nr == wfi_frozen_method_nr) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep electronic-state rollback does not support FROZEN extrapolation.")
      END IF

      dft_section => section_vals_get_subs_vals(input, "DFT")

      ! Match scf_post_calculation_gpw eligibility in qs_scf_post_scf.F
      state%cubes_eligible = .NOT. (dft_control%qs_control%semi_empirical .OR. &
                                    dft_control%qs_control%dftb .OR. &
                                    dft_control%qs_control%xtb .OR. &
                                    dft_control%qs_control%ofgpw .OR. &
                                    (dft_control%qs_control%lri_optbas .AND. dft_control%qs_control%gpw))

      IF (state%cubes_eligible) THEN
         state%need_e_density_grid = print_key_could_output(logger, input, "DFT%PRINT%E_DENSITY_CUBE") .OR. &
                                     print_key_could_output(logger, input, "DFT%PRINT%E_DENSITY_OPENPMD")
         state%need_v_hartree_grid = print_key_could_output(logger, input, "DFT%PRINT%V_HARTREE_CUBE") .OR. &
                                     print_key_could_output(logger, input, "DFT%PRINT%V_HARTREE_OPENPMD")
      ELSE
         state%need_e_density_grid = .FALSE.
         state%need_v_hartree_grid = .FALSE.
      END IF

      state%need_wfn_output = print_key_could_output(logger, dft_section, "SCF%PRINT%RESTART") .OR. &
                              print_key_could_output(logger, dft_section, "SCF%PRINT%RESTART_HISTORY")

      state%nspins = dft_control%nspins
      state%scf_iter_count = 1
      state%last_wfn_restart_its = -HUGE(0)
      state%last_wfn_history_its = -HUGE(0)
      state%last_e_dens_its = -HUGE(0)
      state%last_v_hart_its = -HUGE(0)
      state%n_accept_saves = 0
      state%n_reject_restores = 0
      state%n_local_copy_passes = 0
      state%initialized = .FALSE.
      state%has_grid_layout = .FALSE.
      state%has_wf_history = .FALSE.
      state%has_outer_scf = .FALSE.
      state%has_mos_last_converged = .FALSE.
      NULLIFY (state%wf_history_ref)

      CALL get_qs_env(qs_env, defer_tric_cubes=state%defer_prev)
      CALL set_qs_env(qs_env, defer_tric_cubes=.TRUE.)
      state%active = .TRUE.

      CALL timestop(handle)

   END SUBROUTINE qs_tric_state_init

! **************************************************************************************************
!> \brief Collective per-rank resolution of a Quickstep trial evaluation after TRIC decision.
!>        accepted=.TRUE.:  copies live -> accepted (one local pass).
!>        accepted=.FALSE.: restores accepted -> live (one local pass), rebuilding pw_env and rho
!>                          grids if the cell changed, validating layout, and invalidating caches.
!>        Caller must restore accepted coordinates and cell before calling with accepted=.FALSE.
!> \param qs_env ...
!> \param state ...
!> \param accepted ...
! **************************************************************************************************
   SUBROUTINE qs_tric_state_resolve(qs_env, state, accepted)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_tric_state_type), INTENT(INOUT)            :: state
      LOGICAL, INTENT(IN)                                :: accepted

      CHARACTER(len=*), PARAMETER                        :: routineN = 'qs_tric_state_resolve'

      INTEGER                                            :: handle

      CALL timeset(routineN, handle)
      CPASSERT(ASSOCIATED(qs_env))
      CPASSERT(state%active)

      IF (accepted) THEN
         CALL capture_accepted_state(qs_env, state)
         state%initialized = .TRUE.
         state%n_accept_saves = state%n_accept_saves + 1
         state%n_local_copy_passes = state%n_local_copy_passes + 1
      ELSE
         IF (.NOT. state%initialized) THEN
            CALL cp_abort(__LOCATION__, &
                          "Cannot roll back Quickstep electronic state before an accepted snapshot exists.")
         END IF
         CALL restore_accepted_state(qs_env, state)
         state%n_reject_restores = state%n_reject_restores + 1
         state%n_local_copy_passes = state%n_local_copy_passes + 1
      END IF

      CALL timestop(handle)

   END SUBROUTINE qs_tric_state_resolve

! **************************************************************************************************
!> \brief Writes accepted-step Quickstep electronic outputs (deferred cubes and WFN restarts)
!>        using native CP2K writers without triggering extra SCF or duplicate finalize backups.
!> \param qs_env ...
!> \param state ...
!> \param accepted_its ...
!> \param is_finalize ...
! **************************************************************************************************
   SUBROUTINE qs_tric_state_write_outputs(qs_env, state, accepted_its, is_finalize)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_tric_state_type), INTENT(INOUT)            :: state
      INTEGER, INTENT(IN)                                :: accepted_its
      LOGICAL, INTENT(IN), OPTIONAL                      :: is_finalize

      CHARACTER(len=*), PARAMETER :: routineN = 'qs_tric_state_write_outputs'

      INTEGER                                            :: add_last, handle
      LOGICAL                                            :: do_cube, do_openpmd, my_finalize, &
                                                            should_write_e, should_write_v, &
                                                            wrote_openpmd
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(section_vals_type), POINTER                   :: input, pk

      CALL timeset(routineN, handle)
      CPASSERT(ASSOCIATED(qs_env))
      IF (.NOT. state%active .OR. .NOT. state%initialized) THEN
         CALL timestop(handle)
         RETURN
      END IF

      my_finalize = .FALSE.
      IF (PRESENT(is_finalize)) my_finalize = is_finalize
      wrote_openpmd = .FALSE.

      NULLIFY (input, pk, logger)
      logger => cp_get_default_logger()
      CALL get_qs_env(qs_env, input=input)

      IF (state%cubes_eligible) THEN
         ! E_DENSITY_CUBE / E_DENSITY_OPENPMD
         IF (state%need_e_density_grid) THEN
            do_cube = BTEST(cp_print_key_should_output(logger%iter_info, input, &
                                                       "DFT%PRINT%E_DENSITY_CUBE"), cp_p_file)
            do_openpmd = BTEST(cp_print_key_should_output(logger%iter_info, input, &
                                                          "DFT%PRINT%E_DENSITY_OPENPMD"), cp_p_file)
            should_write_e = do_cube .OR. do_openpmd
            IF (should_write_e .AND. my_finalize .AND. state%last_e_dens_its == accepted_its) THEN
               IF (do_openpmd .AND. .NOT. do_cube) THEN
                  should_write_e = .FALSE.
               ELSE IF (do_cube .AND. .NOT. do_openpmd) THEN
                  pk => section_vals_get_subs_vals(input, "DFT%PRINT%E_DENSITY_CUBE")
                  CALL section_vals_val_get(pk, "ADD_LAST", i_val=add_last)
                  IF (add_last /= add_last_symbolic) should_write_e = .FALSE.
               END IF
            END IF
            IF (should_write_e) THEN
               CALL qs_scf_post_e_density_cube(qs_env)
               state%last_e_dens_its = accepted_its
               IF (do_openpmd) wrote_openpmd = .TRUE.
            END IF
         END IF

         ! V_HARTREE_CUBE / V_HARTREE_OPENPMD
         IF (state%need_v_hartree_grid) THEN
            do_cube = BTEST(cp_print_key_should_output(logger%iter_info, input, &
                                                       "DFT%PRINT%V_HARTREE_CUBE"), cp_p_file)
            do_openpmd = BTEST(cp_print_key_should_output(logger%iter_info, input, &
                                                          "DFT%PRINT%V_HARTREE_OPENPMD"), cp_p_file)
            should_write_v = do_cube .OR. do_openpmd
            IF (should_write_v .AND. my_finalize .AND. state%last_v_hart_its == accepted_its) THEN
               IF (do_openpmd .AND. .NOT. do_cube) THEN
                  should_write_v = .FALSE.
               ELSE IF (do_cube .AND. .NOT. do_openpmd) THEN
                  pk => section_vals_get_subs_vals(input, "DFT%PRINT%V_HARTREE_CUBE")
                  CALL section_vals_val_get(pk, "ADD_LAST", i_val=add_last)
                  IF (add_last /= add_last_symbolic) should_write_v = .FALSE.
               END IF
            END IF
            IF (should_write_v) THEN
               CALL qs_scf_post_v_hartree_cube(qs_env)
               state%last_v_hart_its = accepted_its
               IF (do_openpmd) wrote_openpmd = .TRUE.
            END IF
         END IF
      END IF

      IF (state%need_wfn_output) THEN
         CALL write_accepted_wfn(qs_env, state, accepted_its, my_finalize)
      END IF

      IF (wrote_openpmd) THEN
         CALL cp_openpmd_close_iterations()
      END IF

      CALL timestop(handle)

   END SUBROUTINE qs_tric_state_write_outputs

! **************************************************************************************************
!> \brief Releases all per-rank snapshot storage and restores qs_env%defer_tric_cubes if supplied.
!> \param state ...
!> \param qs_env ...
! **************************************************************************************************
   SUBROUTINE qs_tric_state_release(state, qs_env)
      TYPE(qs_tric_state_type), INTENT(INOUT)            :: state
      TYPE(qs_environment_type), OPTIONAL, POINTER       :: qs_env

      CHARACTER(len=*), PARAMETER                        :: routineN = 'qs_tric_state_release'

      INTEGER                                            :: handle, i

      CALL timeset(routineN, handle)

      IF (ALLOCATED(state%mos)) THEN
         DO i = 1, SIZE(state%mos)
            CALL release_mo_snap(state%mos(i))
         END DO
         DEALLOCATE (state%mos)
      END IF

      IF (ALLOCATED(state%mos_last_converged)) THEN
         DO i = 1, SIZE(state%mos_last_converged)
            CALL release_mo_snap(state%mos_last_converged(i))
         END DO
         DEALLOCATE (state%mos_last_converged)
      END IF

      IF (ALLOCATED(state%wf_slots)) THEN
         DO i = 1, SIZE(state%wf_slots)
            CALL release_wfs_snap(state%wf_slots(i))
         END DO
         DEALLOCATE (state%wf_slots)
      END IF

      IF (ALLOCATED(state%outer_scf_history)) DEALLOCATE (state%outer_scf_history)
      IF (ALLOCATED(state%gradient_history)) DEALLOCATE (state%gradient_history)
      IF (ALLOCATED(state%variable_history)) DEALLOCATE (state%variable_history)
      CALL cdft_checkpoint_release(state%cdft_snap)

      IF (ALLOCATED(state%rho_r)) THEN
         DO i = 1, SIZE(state%rho_r)
            CALL release_grid3d(state%rho_r(i))
         END DO
         DEALLOCATE (state%rho_r)
      END IF
      IF (ALLOCATED(state%tot_rho_r)) DEALLOCATE (state%tot_rho_r)
      CALL release_grid3d(state%v_hartree)

      IF (PRESENT(qs_env)) THEN
         IF (ASSOCIATED(qs_env) .AND. state%active) THEN
            CALL set_qs_env(qs_env, defer_tric_cubes=state%defer_prev)
         END IF
      END IF

      NULLIFY (state%wf_history_ref)
      state%active = .FALSE.
      state%initialized = .FALSE.
      state%has_grid_layout = .FALSE.
      state%has_wf_history = .FALSE.
      state%has_outer_scf = .FALSE.
      state%has_mos_last_converged = .FALSE.
      state%has_ddapc_strength = .FALSE.
      state%has_s2_strength = .FALSE.

      CALL timestop(handle)

   END SUBROUTINE qs_tric_state_release

! **************************************************************************************************
!> \brief Read-only diagnostic accessor for snapshot pass counts and stored grid layout metadata.
!> \param state ...
!> \param n_accept_saves ...
!> \param n_reject_restores ...
!> \param n_local_copy_passes ...
!> \param cell_hmat ...
!> \param grid_npts ...
!> \param grid_bounds_local ...
! **************************************************************************************************
   SUBROUTINE qs_tric_state_get_stats(state, n_accept_saves, n_reject_restores, &
                                      n_local_copy_passes, cell_hmat, grid_npts, grid_bounds_local)
      TYPE(qs_tric_state_type), INTENT(IN)               :: state
      INTEGER, INTENT(OUT), OPTIONAL                     :: n_accept_saves, n_reject_restores, &
                                                            n_local_copy_passes
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(OUT), &
         OPTIONAL                                        :: cell_hmat
      INTEGER, DIMENSION(3), INTENT(OUT), OPTIONAL       :: grid_npts
      INTEGER, DIMENSION(2, 3), INTENT(OUT), OPTIONAL    :: grid_bounds_local

      IF (PRESENT(n_accept_saves)) n_accept_saves = state%n_accept_saves
      IF (PRESENT(n_reject_restores)) n_reject_restores = state%n_reject_restores
      IF (PRESENT(n_local_copy_passes)) n_local_copy_passes = state%n_local_copy_passes
      IF (PRESENT(cell_hmat)) cell_hmat = state%cell_hmat
      IF (PRESENT(grid_npts)) grid_npts = state%grid_layout%npts
      IF (PRESENT(grid_bounds_local)) grid_bounds_local = state%grid_layout%bounds_local

   END SUBROUTINE qs_tric_state_get_stats

! **************************************************************************************************
!> \brief Captures current live Quickstep electronic state into the single reusable accepted buffer.
! **************************************************************************************************
   SUBROUTINE capture_accepted_state(qs_env, state)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_tric_state_type), INTENT(INOUT)            :: state

      INTEGER                                            :: ispin, n, nspins
      REAL(KIND=dp), DIMENSION(:), POINTER               :: tot_rho_r
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: gradient_history, outer_scf_history, &
                                                            variable_history
      TYPE(cell_type), POINTER                           :: cell
      TYPE(ddapc_restraint_type), POINTER                :: ddapc_ctrl
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mo_set_type), DIMENSION(:), POINTER           :: mos, mos_last_converged
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_r3d_rs_type), POINTER                      :: v_hartree_rspace
      TYPE(qs_rho_type), POINTER                         :: rho
      TYPE(qs_scf_env_type), POINTER                     :: scf_env
      TYPE(scf_control_type), POINTER                    :: scf_control

      NULLIFY (cell, dft_control, mos, mos_last_converged, rho, rho_r, tot_rho_r, &
               v_hartree_rspace, scf_env, scf_control, outer_scf_history, &
               gradient_history, variable_history, ddapc_ctrl)

      CALL get_qs_env(qs_env, &
                      cell=cell, &
                      dft_control=dft_control, &
                      mos=mos, &
                      rho=rho, &
                      v_hartree_rspace=v_hartree_rspace, &
                      scf_env=scf_env, &
                      scf_control=scf_control)
      CPASSERT(ASSOCIATED(cell))
      CPASSERT(ASSOCIATED(dft_control))
      CPASSERT(ASSOCIATED(mos))

      nspins = SIZE(mos)
      state%nspins = nspins
      state%cell_hmat = cell%hmat
      IF (ASSOCIATED(scf_env)) THEN
         state%scf_iter_count = MAX(1, scf_env%iter_count)
      ELSE
         state%scf_iter_count = 1
      END IF

      ! 1. MOs (FM + DBCSR + eigenvalues + occupations + scalars)
      IF (ALLOCATED(state%mos)) THEN
         IF (SIZE(state%mos) /= nspins) THEN
            DO ispin = 1, SIZE(state%mos)
               CALL release_mo_snap(state%mos(ispin))
            END DO
            DEALLOCATE (state%mos)
            ALLOCATE (state%mos(nspins))
         END IF
      ELSE
         ALLOCATE (state%mos(nspins))
      END IF
      DO ispin = 1, nspins
         CALL capture_mo_set(mos(ispin), state%mos(ispin))
      END DO

      ! Optional mos_last_converged (surface dipole switch)
      IF (dft_control%switch_surf_dip) THEN
         CALL get_qs_env(qs_env, mos_last_converged=mos_last_converged)
         IF (ASSOCIATED(mos_last_converged)) THEN
            IF (ALLOCATED(state%mos_last_converged)) THEN
               IF (SIZE(state%mos_last_converged) /= SIZE(mos_last_converged)) THEN
                  DO ispin = 1, SIZE(state%mos_last_converged)
                     CALL release_mo_snap(state%mos_last_converged(ispin))
                  END DO
                  DEALLOCATE (state%mos_last_converged)
                  ALLOCATE (state%mos_last_converged(SIZE(mos_last_converged)))
               END IF
            ELSE
               ALLOCATE (state%mos_last_converged(SIZE(mos_last_converged)))
            END IF
            DO ispin = 1, SIZE(mos_last_converged)
               CALL capture_mo_set(mos_last_converged(ispin), state%mos_last_converged(ispin))
            END DO
            state%has_mos_last_converged = .TRUE.
         END IF
      END IF

      ! 2. Wavefunction extrapolation history
      CALL capture_wf_history(qs_env, state)

      ! 3. Cross-step SCF & outer-SCF state
      state%broyden_adaptive_sigma = qs_env%broyden_adaptive_sigma
      IF (ASSOCIATED(scf_control)) THEN
         state%scf_ctrl_max_scf = scf_control%max_scf
         state%scf_ctrl_eps_scf = scf_control%eps_scf
         state%scf_ctrl_outer_have_scf = scf_control%outer_scf%have_scf
         state%scf_ctrl_outer_eps_scf = scf_control%outer_scf%eps_scf
      END IF

      CALL get_qs_env(qs_env, &
                      outer_scf_history=outer_scf_history, &
                      outer_scf_ihistory=state%outer_scf_ihistory, &
                      gradient_history=gradient_history, &
                      variable_history=variable_history)
      state%has_outer_scf = ASSOCIATED(outer_scf_history)
      IF (state%has_outer_scf) THEN
         CALL copy_real2d_alloc(outer_scf_history, state%outer_scf_history)
         IF (ASSOCIATED(gradient_history)) CALL copy_real2d_alloc(gradient_history, state%gradient_history)
         IF (ASSOCIATED(variable_history)) CALL copy_real2d_alloc(variable_history, state%variable_history)
         state%has_ddapc_strength = .FALSE.
         state%has_s2_strength = .FALSE.
         IF (ASSOCIATED(scf_control)) THEN
            SELECT CASE (scf_control%outer_scf%type)
            CASE (outer_scf_ddapc_constraint)
               IF (ASSOCIATED(dft_control%qs_control%ddapc_restraint_control)) THEN
                  DO n = 1, SIZE(dft_control%qs_control%ddapc_restraint_control)
                     ddapc_ctrl => dft_control%qs_control%ddapc_restraint_control(n)
                     IF (ddapc_ctrl%functional_form == do_ddapc_constraint) THEN
                        state%has_ddapc_strength = .TRUE.
                        state%ddapc_restraint_idx = n
                        state%ddapc_strength = ddapc_ctrl%strength
                        EXIT
                     END IF
                  END DO
               END IF
            CASE (outer_scf_s2_constraint)
               IF (ASSOCIATED(dft_control%qs_control%s2_restraint_control)) THEN
                  state%has_s2_strength = .TRUE.
                  state%s2_strength = dft_control%qs_control%s2_restraint_control%strength
               END IF
            END SELECT
         END IF
      END IF

      IF (dft_control%qs_control%cdft .AND. ASSOCIATED(dft_control%qs_control%cdft_control) .AND. &
          ASSOCIATED(scf_env) .AND. ASSOCIATED(scf_control)) THEN
         CALL cdft_checkpoint_capture(dft_control%qs_control%cdft_control, &
                                      scf_env%outer_scf, scf_control%outer_scf, &
                                      state%cdft_snap)
      END IF

      ! 4. Output-driven density and Hartree grids (pool-independent local 3D buffers)
      state%has_grid_layout = .FALSE.
      IF (state%need_e_density_grid) THEN
         CPASSERT(ASSOCIATED(rho))
         CALL qs_rho_get(rho, rho_r=rho_r, tot_rho_r=tot_rho_r)
         CPASSERT(ASSOCIATED(rho_r))
         CALL capture_grid_layout(rho_r(1)%pw_grid, state%grid_layout)
         state%has_grid_layout = .TRUE.

         IF (ALLOCATED(state%rho_r)) THEN
            IF (SIZE(state%rho_r) /= SIZE(rho_r)) THEN
               DO ispin = 1, SIZE(state%rho_r)
                  CALL release_grid3d(state%rho_r(ispin))
               END DO
               DEALLOCATE (state%rho_r)
               ALLOCATE (state%rho_r(SIZE(rho_r)))
            END IF
         ELSE
            ALLOCATE (state%rho_r(SIZE(rho_r)))
         END IF
         DO ispin = 1, SIZE(rho_r)
            CALL capture_grid3d(rho_r(ispin), state%rho_r(ispin))
         END DO

         IF (ASSOCIATED(tot_rho_r)) THEN
            IF (ALLOCATED(state%tot_rho_r)) THEN
               IF (SIZE(state%tot_rho_r) /= SIZE(tot_rho_r)) THEN
                  DEALLOCATE (state%tot_rho_r)
                  ALLOCATE (state%tot_rho_r(SIZE(tot_rho_r)))
               END IF
            ELSE
               ALLOCATE (state%tot_rho_r(SIZE(tot_rho_r)))
            END IF
            state%tot_rho_r(:) = tot_rho_r(:)
         END IF
      END IF

      IF (state%need_v_hartree_grid) THEN
         CPASSERT(ASSOCIATED(v_hartree_rspace))
         IF (.NOT. state%has_grid_layout) THEN
            CALL capture_grid_layout(v_hartree_rspace%pw_grid, state%grid_layout)
            state%has_grid_layout = .TRUE.
         END IF
         CALL capture_grid3d(v_hartree_rspace, state%v_hartree)
      END IF

   END SUBROUTINE capture_accepted_state

! **************************************************************************************************
!> \brief Restores the single per-rank accepted electronic state into live qs_env, rebuilding
!>        plane-wave and density buffers if the cell changed, verifying layout, and invalidating
!>        derived trial caches.
! **************************************************************************************************
   SUBROUTINE restore_accepted_state(qs_env, state)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_tric_state_type), INTENT(INOUT)            :: state

      REAL(KIND=dp), PARAMETER                           :: cell_tol = 1.0E-11_dp

      INTEGER                                            :: i, ispin
      LOGICAL                                            :: cell_changed
      REAL(KIND=dp), DIMENSION(:), POINTER               :: tot_rho_r
      REAL(KIND=dp), DIMENSION(:, :), POINTER            :: gradient_history, outer_scf_history, &
                                                            variable_history
      TYPE(cell_type), POINTER                           :: cell
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(mo_set_type), DIMENSION(:), POINTER           :: mos, mos_last_converged
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_r3d_rs_type), POINTER                      :: v_hartree_rspace
      TYPE(qs_ks_env_type), POINTER                      :: ks_env
      TYPE(qs_rho_type), POINTER                         :: rho
      TYPE(qs_scf_env_type), POINTER                     :: scf_env
      TYPE(scf_control_type), POINTER                    :: scf_control

      NULLIFY (cell, dft_control, mos, mos_last_converged, para_env, pw_env, rho, rho_r, &
               tot_rho_r, v_hartree_rspace, ks_env, scf_env, scf_control, &
               outer_scf_history, gradient_history, variable_history)

      CALL get_qs_env(qs_env, &
                      cell=cell, &
                      dft_control=dft_control, &
                      ks_env=ks_env, &
                      mos=mos, &
                      para_env=para_env, &
                      pw_env=pw_env, &
                      rho=rho, &
                      scf_env=scf_env, &
                      scf_control=scf_control)
      CPASSERT(ASSOCIATED(cell))
      CPASSERT(ASSOCIATED(ks_env))
      CPASSERT(ASSOCIATED(mos))
      CPASSERT(ASSOCIATED(para_env))

      ! Confirm caller restored the accepted cell before rolling back electronic state
      IF (MAXVAL(ABS(cell%hmat - state%cell_hmat)) > cell_tol*MAX(1.0_dp, MAXVAL(ABS(state%cell_hmat)))) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep rollback requires restoring the accepted cell before electronic rollback.")
      END IF

      ! Rebuild plane-wave environment and density grid allocations if the trial changed the cell
      cell_changed = .FALSE.
      IF (ASSOCIATED(pw_env)) THEN
         cell_changed = ANY(pw_env%cell_hmat /= cell%hmat)
      END IF
      IF (cell_changed) THEN
         CALL qs_env_rebuild_pw_env(qs_env)
         IF (ASSOCIATED(rho)) THEN
            CALL qs_rho_rebuild(rho, qs_env=qs_env, rebuild_ao=.FALSE., rebuild_grids=.TRUE.)
         END IF
         IF (ASSOCIATED(scf_env)) THEN
            IF (ASSOCIATED(scf_env%mixing_store)) THEN
               CALL mixing_storage_release(scf_env%mixing_store)
               DEALLOCATE (scf_env%mixing_store)
            END IF
         END IF
      END IF

      ! 1. Verify and restore output-driven density and Hartree grids
      IF (state%need_e_density_grid) THEN
         CPASSERT(ASSOCIATED(rho))
         CALL qs_rho_get(rho, rho_r=rho_r, tot_rho_r=tot_rho_r)
         CPASSERT(ASSOCIATED(rho_r))
         CPASSERT(ALLOCATED(state%rho_r))
         CPASSERT(SIZE(rho_r) == SIZE(state%rho_r))
         CALL verify_grid_layout(rho_r(1)%pw_grid, state%grid_layout, para_env, "rho_r")
         DO ispin = 1, SIZE(rho_r)
            CALL restore_grid3d(state%rho_r(ispin), rho_r(ispin))
         END DO
         IF (ASSOCIATED(tot_rho_r) .AND. ALLOCATED(state%tot_rho_r)) THEN
            CPASSERT(SIZE(tot_rho_r) == SIZE(state%tot_rho_r))
            tot_rho_r(:) = state%tot_rho_r(:)
         END IF
      END IF

      IF (state%need_v_hartree_grid) THEN
         CALL get_qs_env(qs_env, v_hartree_rspace=v_hartree_rspace)
         CPASSERT(ASSOCIATED(v_hartree_rspace))
         CALL verify_grid_layout(v_hartree_rspace%pw_grid, state%grid_layout, para_env, "v_hartree_rspace")
         CALL restore_grid3d(state%v_hartree, v_hartree_rspace)
      END IF

      ! 2. Restore MOs (FM + DBCSR + eigenvalues + occupations + scalars)
      CPASSERT(ALLOCATED(state%mos))
      CPASSERT(SIZE(mos) == SIZE(state%mos))
      DO ispin = 1, SIZE(mos)
         CALL restore_mo_set(state%mos(ispin), mos(ispin))
      END DO

      IF (state%has_mos_last_converged .AND. dft_control%switch_surf_dip) THEN
         CALL get_qs_env(qs_env, mos_last_converged=mos_last_converged)
         IF (ASSOCIATED(mos_last_converged)) THEN
            CPASSERT(SIZE(mos_last_converged) == SIZE(state%mos_last_converged))
            DO ispin = 1, SIZE(mos_last_converged)
               CALL restore_mo_set(state%mos_last_converged(ispin), mos_last_converged(ispin))
            END DO
         END IF
      END IF

      ! 3. Restore wavefunction extrapolation history and native counters
      CALL restore_wf_history(qs_env, state)

      ! 4. Restore cross-step SCF & outer-SCF state
      qs_env%broyden_adaptive_sigma = state%broyden_adaptive_sigma
      IF (ASSOCIATED(scf_control)) THEN
         scf_control%max_scf = state%scf_ctrl_max_scf
         scf_control%eps_scf = state%scf_ctrl_eps_scf
         scf_control%outer_scf%have_scf = state%scf_ctrl_outer_have_scf
         scf_control%outer_scf%eps_scf = state%scf_ctrl_outer_eps_scf
      END IF

      IF (state%has_outer_scf) THEN
         CALL get_qs_env(qs_env, &
                         outer_scf_history=outer_scf_history, &
                         gradient_history=gradient_history, &
                         variable_history=variable_history)
         IF (ASSOCIATED(outer_scf_history) .AND. ALLOCATED(state%outer_scf_history)) THEN
            CPASSERT(ALL(SHAPE(outer_scf_history) == SHAPE(state%outer_scf_history)))
            outer_scf_history(:, :) = state%outer_scf_history(:, :)
         END IF
         IF (ASSOCIATED(gradient_history) .AND. ALLOCATED(state%gradient_history)) THEN
            CPASSERT(ALL(SHAPE(gradient_history) == SHAPE(state%gradient_history)))
            gradient_history(:, :) = state%gradient_history(:, :)
         END IF
         IF (ASSOCIATED(variable_history) .AND. ALLOCATED(state%variable_history)) THEN
            CPASSERT(ALL(SHAPE(variable_history) == SHAPE(state%variable_history)))
            variable_history(:, :) = state%variable_history(:, :)
         END IF
         CALL set_qs_env(qs_env, outer_scf_ihistory=state%outer_scf_ihistory)

         IF (state%has_ddapc_strength .AND. ASSOCIATED(dft_control%qs_control%ddapc_restraint_control)) THEN
            dft_control%qs_control%ddapc_restraint_control(state%ddapc_restraint_idx)%strength = &
               state%ddapc_strength
         END IF
         IF (state%has_s2_strength .AND. ASSOCIATED(dft_control%qs_control%s2_restraint_control)) THEN
            dft_control%qs_control%s2_restraint_control%strength = state%s2_strength
         END IF
      END IF

      IF (dft_control%qs_control%cdft .AND. ASSOCIATED(dft_control%qs_control%cdft_control) .AND. &
          ASSOCIATED(scf_env) .AND. ASSOCIATED(scf_control)) THEN
         CALL cdft_checkpoint_restore(state%cdft_snap, &
                                      dft_control%qs_control%cdft_control, &
                                      scf_env%outer_scf, scf_control%outer_scf)
      END IF

      ! 5. Invalidate derived trial caches via native Quickstep ownership APIs
      IF (ASSOCIATED(rho)) THEN
         CALL qs_rho_set(rho, &
                         rho_r_valid=state%need_e_density_grid, &
                         rho_g_valid=.FALSE., &
                         drho_r_valid=.FALSE., &
                         drho_g_valid=.FALSE., &
                         tau_r_valid=.FALSE., &
                         tau_g_valid=.FALSE., &
                         soft_valid=.FALSE.)
      END IF

      CALL qs_ks_did_change(ks_env, &
                            s_mstruct_changed=.TRUE., &
                            rho_changed=.TRUE., &
                            potential_changed=.TRUE.)

      IF (ASSOCIATED(scf_env)) THEN
         CALL scf_env_did_change(scf_env)
         IF (ASSOCIATED(scf_env%ot_preconditioner)) THEN
            DO i = 1, SIZE(scf_env%ot_preconditioner)
               CALL destroy_preconditioner(scf_env%ot_preconditioner(i)%preconditioner)
               DEALLOCATE (scf_env%ot_preconditioner(i)%preconditioner)
            END DO
            DEALLOCATE (scf_env%ot_preconditioner)
         END IF
      END IF

   END SUBROUTINE restore_accepted_state

! **************************************************************************************************
!> \brief Writes formal WFN restart files from the accepted live MOs using CP2K's native writer.
! **************************************************************************************************
   SUBROUTINE write_accepted_wfn(qs_env, state, accepted_its, is_finalize)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_tric_state_type), INTENT(INOUT)            :: state
      INTEGER, INTENT(IN)                                :: accepted_its
      LOGICAL, INTENT(IN)                                :: is_finalize

      CHARACTER(LEN=30), DIMENSION(2), PARAMETER :: &
         keys = ["SCF%PRINT%RESTART_HISTORY", "SCF%PRINT%RESTART        "]

      INTEGER                                            :: add_last, ikey, ires, ispin
      LOGICAL                                            :: want_hist, want_rest, write_hist, &
                                                            write_rest
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(mo_set_type), DIMENSION(:), POINTER           :: mos
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(qs_kind_type), DIMENSION(:), POINTER          :: qs_kind_set
      TYPE(section_vals_type), POINTER                   :: dft_section, input, pk

      NULLIFY (dft_section, input, mos, particle_set, qs_kind_set, pk, logger)
      logger => cp_get_default_logger()
      CALL get_qs_env(qs_env, &
                      input=input, &
                      mos=mos, &
                      particle_set=particle_set, &
                      qs_kind_set=qs_kind_set)
      CPASSERT(ASSOCIATED(input))
      CPASSERT(ASSOCIATED(mos))
      dft_section => section_vals_get_subs_vals(input, "DFT")

      ! Push terminal QS_SCF iteration level matching the accepted SCF step so native EACH/ADD_LAST
      ! and COMMON_ITERATION_LEVELS rules behave identically to native CP2K SCF WFN output.
      CALL cp_add_iter_level(logger%iter_info, "QS_SCF")
      CALL cp_iterate(logger%iter_info, last=.TRUE., iter_nr=state%scf_iter_count)

      want_hist = BTEST(cp_print_key_should_output(logger%iter_info, dft_section, keys(1)), cp_p_file)
      want_rest = BTEST(cp_print_key_should_output(logger%iter_info, dft_section, keys(2)), cp_p_file)

      write_hist = want_hist
      IF (write_hist .AND. is_finalize .AND. state%last_wfn_history_its == accepted_its) THEN
         pk => section_vals_get_subs_vals(dft_section, TRIM(keys(1)))
         CALL section_vals_val_get(pk, "ADD_LAST", i_val=add_last)
         IF (add_last /= add_last_symbolic) write_hist = .FALSE.
      END IF

      write_rest = want_rest
      IF (write_rest .AND. is_finalize .AND. state%last_wfn_restart_its == accepted_its) THEN
         pk => section_vals_get_subs_vals(dft_section, TRIM(keys(2)))
         CALL section_vals_val_get(pk, "ADD_LAST", i_val=add_last)
         IF (add_last /= add_last_symbolic) write_rest = .FALSE.
      END IF

      IF (write_hist .OR. write_rest) THEN
         IF ((write_hist .EQV. want_hist) .AND. (write_rest .EQV. want_rest)) THEN
            ! Standard path: delegate directly to CP2K's native write_mo_set_to_restart
            ! (OT eigenvalues were already prepared while matrix_ks was valid).
            CALL write_mo_set_to_restart(mos, particle_set, dft_section=dft_section, &
                                         qs_kind_set=qs_kind_set)
         ELSE
            ! Rare mixed-key finalize case where one key already wrote at accepted_its and the
            ! other is newly activated by last=.TRUE.: write only the unwritten key.
            IF (mos(1)%use_mo_coeff_b) THEN
               DO ispin = 1, SIZE(mos)
                  CPASSERT(ASSOCIATED(mos(ispin)%mo_coeff_b))
                  CALL copy_dbcsr_to_fm(mos(ispin)%mo_coeff_b, mos(ispin)%mo_coeff)
               END DO
            END IF
            DO ikey = 1, 2
               IF ((ikey == 1 .AND. write_hist) .OR. (ikey == 2 .AND. write_rest)) THEN
                  ires = cp_print_key_unit_nr(logger, dft_section, keys(ikey), &
                                              extension=".wfn", file_status="REPLACE", &
                                              file_action="WRITE", do_backup=.TRUE., &
                                              file_form="UNFORMATTED")
                  CALL write_mo_set_low(mos, particle_set=particle_set, &
                                        qs_kind_set=qs_kind_set, ires=ires)
                  CALL cp_print_key_finished_output(ires, logger, dft_section, TRIM(keys(ikey)))
               END IF
            END DO
         END IF

         IF (write_hist) state%last_wfn_history_its = accepted_its
         IF (write_rest) state%last_wfn_restart_its = accepted_its
      END IF

      CALL cp_rm_iter_level(logger%iter_info, level_name="QS_SCF")

   END SUBROUTINE write_accepted_wfn

! **************************************************************************************************
!> \brief Returns .TRUE. if a print key can produce file output on any iteration.
! **************************************************************************************************
   FUNCTION print_key_could_output(logger, basis_section, print_key_path) RESULT(could)
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(section_vals_type), POINTER                   :: basis_section
      CHARACTER(LEN=*), INTENT(IN)                       :: print_key_path
      LOGICAL                                            :: could

      INTEGER                                            :: ctrl_val
      LOGICAL                                            :: is_on
      TYPE(section_vals_type), POINTER                   :: print_key

      could = .FALSE.
      NULLIFY (print_key)
      print_key => section_vals_get_subs_vals(basis_section, print_key_path)
      IF (.NOT. ASSOCIATED(print_key)) RETURN

      CALL section_vals_val_get(print_key, "__CONTROL_VAL", i_val=ctrl_val)
      is_on = cp_printkey_is_on(logger%iter_info, print_key)
      could = BTEST(ctrl_val, cp_p_file) .OR. &
              (BTEST(ctrl_val, cp_p_file_if) .AND. is_on) .OR. &
              BTEST(ctrl_val, cp_p_file_each)

   END FUNCTION print_key_could_output

! **************************************************************************************************
!> \brief Copies one live mo_set_type into a reusable accepted snapshot slot (FM + DBCSR + metadata).
! **************************************************************************************************
   SUBROUTINE capture_mo_set(src, dst)
      TYPE(mo_set_type), INTENT(IN)                      :: src
      TYPE(qs_tric_mo_snap_type), INTENT(INOUT)          :: dst

      INTEGER                                            :: nmo

      dst%maxocc = src%maxocc
      dst%nelectron = src%nelectron
      dst%n_el_f = src%n_el_f
      dst%nao = src%nao
      dst%nmo = src%nmo
      dst%homo = src%homo
      dst%lfomo = src%lfomo
      dst%uniform_occupation = src%uniform_occupation
      dst%kTS = src%kTS
      dst%mu = src%mu
      dst%flexible_electron_count = src%flexible_electron_count
      dst%use_mo_coeff_b = src%use_mo_coeff_b

      CPASSERT(ASSOCIATED(src%mo_coeff))
      IF (dst%has_mo_coeff) THEN
         IF (.NOT. cp_fm_struct_equivalent(dst%mo_coeff%matrix_struct, src%mo_coeff%matrix_struct)) THEN
            CALL cp_fm_release(dst%mo_coeff)
            CALL cp_fm_create(dst%mo_coeff, src%mo_coeff%matrix_struct, name="tric_acc_mo")
         END IF
      ELSE
         CALL cp_fm_create(dst%mo_coeff, src%mo_coeff%matrix_struct, name="tric_acc_mo")
         dst%has_mo_coeff = .TRUE.
      END IF
      CALL cp_fm_to_fm(src%mo_coeff, dst%mo_coeff)

      IF (ASSOCIATED(src%mo_coeff_b)) THEN
         IF (ASSOCIATED(dst%mo_coeff_b)) CALL dbcsr_release_p(dst%mo_coeff_b)
         CALL dbcsr_init_p(dst%mo_coeff_b)
         CALL dbcsr_copy(dst%mo_coeff_b, src%mo_coeff_b)
      ELSE IF (ASSOCIATED(dst%mo_coeff_b)) THEN
         CALL dbcsr_release_p(dst%mo_coeff_b)
      END IF

      nmo = src%nmo
      IF (ASSOCIATED(src%eigenvalues)) THEN
         CALL copy_real1d_alloc(src%eigenvalues(1:nmo), dst%eigenvalues)
      ELSE IF (ALLOCATED(dst%eigenvalues)) THEN
         DEALLOCATE (dst%eigenvalues)
      END IF

      IF (ASSOCIATED(src%occupation_numbers)) THEN
         CALL copy_real1d_alloc(src%occupation_numbers(1:nmo), dst%occupation_numbers)
      ELSE IF (ALLOCATED(dst%occupation_numbers)) THEN
         DEALLOCATE (dst%occupation_numbers)
      END IF

   END SUBROUTINE capture_mo_set

! **************************************************************************************************
!> \brief Restores one accepted MO snapshot into a live mo_set_type (FM + DBCSR + metadata).
! **************************************************************************************************
   SUBROUTINE restore_mo_set(src, dst)
      TYPE(qs_tric_mo_snap_type), INTENT(IN)             :: src
      TYPE(mo_set_type), INTENT(INOUT)                   :: dst

      INTEGER                                            :: nmo

      dst%maxocc = src%maxocc
      dst%nelectron = src%nelectron
      dst%n_el_f = src%n_el_f
      dst%nao = src%nao
      dst%nmo = src%nmo
      dst%homo = src%homo
      dst%lfomo = src%lfomo
      dst%uniform_occupation = src%uniform_occupation
      dst%kTS = src%kTS
      dst%mu = src%mu
      dst%flexible_electron_count = src%flexible_electron_count
      dst%use_mo_coeff_b = src%use_mo_coeff_b

      CPASSERT(src%has_mo_coeff)
      CPASSERT(ASSOCIATED(dst%mo_coeff))
      IF (.NOT. cp_fm_struct_equivalent(dst%mo_coeff%matrix_struct, src%mo_coeff%matrix_struct)) THEN
         CALL cp_fm_release(dst%mo_coeff)
         CALL cp_fm_create(dst%mo_coeff, src%mo_coeff%matrix_struct)
      END IF
      CALL cp_fm_to_fm(src%mo_coeff, dst%mo_coeff)

      IF (ASSOCIATED(src%mo_coeff_b)) THEN
         IF (ASSOCIATED(dst%mo_coeff_b)) CALL dbcsr_release_p(dst%mo_coeff_b)
         CALL dbcsr_init_p(dst%mo_coeff_b)
         CALL dbcsr_copy(dst%mo_coeff_b, src%mo_coeff_b)
      ELSE IF (ASSOCIATED(dst%mo_coeff_b)) THEN
         CALL dbcsr_release_p(dst%mo_coeff_b)
      END IF

      nmo = src%nmo
      IF (ALLOCATED(src%eigenvalues) .AND. ASSOCIATED(dst%eigenvalues)) THEN
         CPASSERT(SIZE(dst%eigenvalues) >= nmo)
         dst%eigenvalues(1:nmo) = src%eigenvalues(1:nmo)
      END IF
      IF (ALLOCATED(src%occupation_numbers) .AND. ASSOCIATED(dst%occupation_numbers)) THEN
         CPASSERT(SIZE(dst%occupation_numbers) >= nmo)
         dst%occupation_numbers(1:nmo) = src%occupation_numbers(1:nmo)
      END IF

   END SUBROUTINE restore_mo_set

! **************************************************************************************************
!> \brief Releases one MO snapshot slot.
! **************************************************************************************************
   SUBROUTINE release_mo_snap(snap)
      TYPE(qs_tric_mo_snap_type), INTENT(INOUT)          :: snap

      IF (snap%has_mo_coeff) THEN
         CALL cp_fm_release(snap%mo_coeff)
         snap%has_mo_coeff = .FALSE.
      END IF
      IF (ASSOCIATED(snap%mo_coeff_b)) THEN
         CALL dbcsr_release_p(snap%mo_coeff_b)
      END IF
      IF (ALLOCATED(snap%eigenvalues)) DEALLOCATE (snap%eigenvalues)
      IF (ALLOCATED(snap%occupation_numbers)) DEALLOCATE (snap%occupation_numbers)

   END SUBROUTINE release_mo_snap

! **************************************************************************************************
!> \brief Captures wf_history into accepted snapshot (single-slot sync when exactly one update
!>        occurred on the same history object, full sync otherwise).
! **************************************************************************************************
   SUBROUTINE capture_wf_history(qs_env, state)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_tric_state_type), INTENT(INOUT)            :: state

      INTEGER                                            :: i, mdepth, slot
      LOGICAL                                            :: single_slot_fast
      TYPE(qs_wf_history_type), POINTER                  :: wfh

      wfh => qs_env%wf_history
      IF (.NOT. ASSOCIATED(wfh)) THEN
         state%has_wf_history = .FALSE.
         NULLIFY (state%wf_history_ref)
         RETURN
      END IF

      mdepth = wfh%memory_depth
      single_slot_fast = state%has_wf_history .AND. &
                         ASSOCIATED(wfh, state%wf_history_ref) .AND. &
                         (mdepth == state%wf_memory_depth) .AND. &
                         (wfh%interpolation_method_nr == state%wf_interpolation_method_nr) .AND. &
                         (wfh%snapshot_count == state%wf_snapshot_count + 1) .AND. &
                         (mdepth > 0) .AND. ALLOCATED(state%wf_slots)

      IF (.NOT. single_slot_fast) THEN
         IF (ALLOCATED(state%wf_slots)) THEN
            IF (SIZE(state%wf_slots) /= mdepth) THEN
               DO i = 1, SIZE(state%wf_slots)
                  CALL release_wfs_snap(state%wf_slots(i))
               END DO
               DEALLOCATE (state%wf_slots)
               ALLOCATE (state%wf_slots(mdepth))
            END IF
         ELSE
            ALLOCATE (state%wf_slots(mdepth))
         END IF
         DO i = 1, mdepth
            CALL capture_wfs_slot(wfh%past_states(i)%snapshot, state%wf_slots(i))
         END DO
      ELSE
         slot = wfh%last_state_index
         CPASSERT(slot >= 1 .AND. slot <= mdepth)
         CALL capture_wfs_slot(wfh%past_states(slot)%snapshot, state%wf_slots(slot))
      END IF

      state%has_wf_history = .TRUE.
      state%wf_history_ref => wfh
      state%wf_memory_depth = mdepth
      state%wf_snapshot_count = wfh%snapshot_count
      state%wf_last_state_index = wfh%last_state_index
      state%wf_interpolation_method_nr = wfh%interpolation_method_nr

   END SUBROUTINE capture_wf_history

! **************************************************************************************************
!> \brief Restores wf_history from accepted snapshot (single-slot restore when exactly one update
!>        occurred on the same history object, full restore otherwise).
! **************************************************************************************************
   SUBROUTINE restore_wf_history(qs_env, state)
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_tric_state_type), INTENT(INOUT)            :: state

      INTEGER                                            :: i, mdepth, slot
      LOGICAL                                            :: single_slot_fast
      TYPE(dft_control_type), POINTER                    :: dft_control
      TYPE(qs_wf_history_type), POINTER                  :: wfh

      IF (.NOT. state%has_wf_history) RETURN

      wfh => qs_env%wf_history
      IF (.NOT. ASSOCIATED(wfh)) THEN
         CALL get_qs_env(qs_env, dft_control=dft_control)
         CALL wfi_create(wfh, &
                         interpolation_method_nr=state%wf_interpolation_method_nr, &
                         extrapolation_order=dft_control%qs_control%wf_extrapolation_order, &
                         has_unit_metric=qs_env%has_unit_metric)
         CALL set_qs_env(qs_env, wf_history=wfh)
         CALL wfi_release(wfh)
         wfh => qs_env%wf_history
      END IF

      mdepth = state%wf_memory_depth
      CPASSERT(wfh%memory_depth == mdepth)

      single_slot_fast = ASSOCIATED(wfh, state%wf_history_ref) .AND. &
                         (wfh%snapshot_count == state%wf_snapshot_count + 1) .AND. &
                         (mdepth > 0)

      IF (single_slot_fast) THEN
         slot = wfh%last_state_index
         CPASSERT(slot >= 1 .AND. slot <= mdepth)
         CALL restore_wfs_slot(state%wf_slots(slot), wfh%past_states(slot)%snapshot)
      ELSE
         DO i = 1, mdepth
            CALL restore_wfs_slot(state%wf_slots(i), wfh%past_states(i)%snapshot)
         END DO
      END IF

      wfh%snapshot_count = state%wf_snapshot_count
      wfh%last_state_index = state%wf_last_state_index
      state%wf_history_ref => wfh

   END SUBROUTINE restore_wf_history

! **************************************************************************************************
!> \brief Copies one live qs_wf_snapshot_type into a reusable snapshot slot.
! **************************************************************************************************
   SUBROUTINE capture_wfs_slot(src, dst)
      TYPE(qs_wf_snapshot_type), POINTER                 :: src
      TYPE(qs_tric_wfs_snap_type), INTENT(INOUT)         :: dst

      INTEGER                                            :: i, nspins

      IF (.NOT. ASSOCIATED(src)) THEN
         CALL release_wfs_snap(dst)
         dst%populated = .FALSE.
         RETURN
      END IF

      IF (ASSOCIATED(src%rho_r) .OR. ASSOCIATED(src%rho_g) .OR. ASSOCIATED(src%rho_frozen) .OR. &
          ASSOCIATED(src%rho_ao_kp) .OR. ASSOCIATED(src%wf_kp) .OR. ASSOCIATED(src%overlap_cfm_kp)) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep rollback encountered an unsupported wf_history snapshot component.")
      END IF

      dst%populated = .TRUE.
      dst%dt = src%dt

      ! FM wavefunctions
      IF (ASSOCIATED(src%wf)) THEN
         nspins = SIZE(src%wf)
         IF (dst%has_wf) THEN
            IF (SIZE(dst%wf) /= nspins) THEN
               DO i = 1, SIZE(dst%wf)
                  CALL cp_fm_release(dst%wf(i))
               END DO
               DEALLOCATE (dst%wf)
               ALLOCATE (dst%wf(nspins))
               DO i = 1, nspins
                  CALL cp_fm_create(dst%wf(i), src%wf(i)%matrix_struct, name="tric_acc_wfs")
               END DO
            ELSE
               DO i = 1, nspins
                  IF (.NOT. cp_fm_struct_equivalent(dst%wf(i)%matrix_struct, src%wf(i)%matrix_struct)) THEN
                     CALL cp_fm_release(dst%wf(i))
                     CALL cp_fm_create(dst%wf(i), src%wf(i)%matrix_struct, name="tric_acc_wfs")
                  END IF
               END DO
            END IF
         ELSE
            ALLOCATE (dst%wf(nspins))
            DO i = 1, nspins
               CALL cp_fm_create(dst%wf(i), src%wf(i)%matrix_struct, name="tric_acc_wfs")
            END DO
            dst%has_wf = .TRUE.
         END IF
         DO i = 1, nspins
            CALL cp_fm_to_fm(src%wf(i), dst%wf(i))
         END DO
      ELSE IF (dst%has_wf) THEN
         DO i = 1, SIZE(dst%wf)
            CALL cp_fm_release(dst%wf(i))
         END DO
         DEALLOCATE (dst%wf)
         dst%has_wf = .FALSE.
      END IF

      ! Overlap DBCSR matrix (sparsity may vary across steps/cells)
      IF (ASSOCIATED(dst%overlap)) CALL dbcsr_deallocate_matrix(dst%overlap)
      IF (ASSOCIATED(src%overlap)) THEN
         ALLOCATE (dst%overlap)
         CALL dbcsr_copy(dst%overlap, src%overlap)
      END IF

      ! AO density DBCSR matrix set (USE_PREV_P / LINEAR_P)
      IF (ASSOCIATED(dst%rho_ao)) CALL dbcsr_deallocate_matrix_set(dst%rho_ao)
      IF (ASSOCIATED(src%rho_ao)) THEN
         nspins = SIZE(src%rho_ao)
         CALL dbcsr_allocate_matrix_set(dst%rho_ao, nspins)
         DO i = 1, nspins
            ALLOCATE (dst%rho_ao(i)%matrix)
            CALL dbcsr_copy(dst%rho_ao(i)%matrix, src%rho_ao(i)%matrix)
         END DO
      END IF

   END SUBROUTINE capture_wfs_slot

! **************************************************************************************************
!> \brief Restores one accepted wf_history slot into a live qs_wf_snapshot_type pointer.
! **************************************************************************************************
   SUBROUTINE restore_wfs_slot(src, dst)
      TYPE(qs_tric_wfs_snap_type), INTENT(IN)            :: src
      TYPE(qs_wf_snapshot_type), POINTER                 :: dst

      INTEGER                                            :: i, nspins

      IF (.NOT. src%populated) THEN
         IF (ASSOCIATED(dst)) THEN
            CALL release_live_wfs(dst)
            DEALLOCATE (dst)
            NULLIFY (dst)
         END IF
         RETURN
      END IF

      IF (.NOT. ASSOCIATED(dst)) THEN
         ALLOCATE (dst)
      END IF

      CALL wfs_clear_sc(dst)

      dst%dt = src%dt

      ! FM wavefunctions
      IF (src%has_wf) THEN
         nspins = SIZE(src%wf)
         IF (ASSOCIATED(dst%wf)) THEN
            IF (SIZE(dst%wf) /= nspins) THEN
               CALL cp_fm_release(dst%wf)
               ALLOCATE (dst%wf(nspins))
               DO i = 1, nspins
                  CALL cp_fm_create(dst%wf(i), src%wf(i)%matrix_struct, name="ws_snap-ws")
               END DO
            ELSE
               DO i = 1, nspins
                  IF (.NOT. cp_fm_struct_equivalent(dst%wf(i)%matrix_struct, src%wf(i)%matrix_struct)) THEN
                     CALL cp_fm_release(dst%wf(i))
                     CALL cp_fm_create(dst%wf(i), src%wf(i)%matrix_struct, name="ws_snap-ws")
                  END IF
               END DO
            END IF
         ELSE
            ALLOCATE (dst%wf(nspins))
            DO i = 1, nspins
               CALL cp_fm_create(dst%wf(i), src%wf(i)%matrix_struct, name="ws_snap-ws")
            END DO
         END IF
         DO i = 1, nspins
            CALL cp_fm_to_fm(src%wf(i), dst%wf(i))
         END DO
      ELSE IF (ASSOCIATED(dst%wf)) THEN
         CALL cp_fm_release(dst%wf)
      END IF

      ! Overlap DBCSR matrix
      IF (ASSOCIATED(dst%overlap)) CALL dbcsr_deallocate_matrix(dst%overlap)
      IF (ASSOCIATED(src%overlap)) THEN
         ALLOCATE (dst%overlap)
         CALL dbcsr_copy(dst%overlap, src%overlap)
      END IF

      ! AO density DBCSR matrix set
      IF (ASSOCIATED(dst%rho_ao)) CALL dbcsr_deallocate_matrix_set(dst%rho_ao)
      IF (ASSOCIATED(src%rho_ao)) THEN
         nspins = SIZE(src%rho_ao)
         CALL dbcsr_allocate_matrix_set(dst%rho_ao, nspins)
         DO i = 1, nspins
            ALLOCATE (dst%rho_ao(i)%matrix)
            CALL dbcsr_copy(dst%rho_ao(i)%matrix, src%rho_ao(i)%matrix)
         END DO
      END IF

   END SUBROUTINE restore_wfs_slot

! **************************************************************************************************
!> \brief Releases one saved wf_history slot.
! **************************************************************************************************
   SUBROUTINE release_wfs_snap(snap)
      TYPE(qs_tric_wfs_snap_type), INTENT(INOUT)         :: snap

      INTEGER                                            :: i

      IF (snap%has_wf) THEN
         DO i = 1, SIZE(snap%wf)
            CALL cp_fm_release(snap%wf(i))
         END DO
         DEALLOCATE (snap%wf)
         snap%has_wf = .FALSE.
      END IF
      IF (ASSOCIATED(snap%overlap)) CALL dbcsr_deallocate_matrix(snap%overlap)
      IF (ASSOCIATED(snap%rho_ao)) CALL dbcsr_deallocate_matrix_set(snap%rho_ao)
      snap%populated = .FALSE.

   END SUBROUTINE release_wfs_snap

! **************************************************************************************************
!> \brief Releases components of a live qs_wf_snapshot_type (mirrors private wfs_release).
! **************************************************************************************************
   SUBROUTINE release_live_wfs(snapshot)
      TYPE(qs_wf_snapshot_type), INTENT(INOUT)           :: snapshot

      INTEGER                                            :: i

      CALL wfs_clear_sc(snapshot)
      CALL cp_fm_release(snapshot%wf)
      IF (ASSOCIATED(snapshot%rho_r)) THEN
         DO i = 1, SIZE(snapshot%rho_r)
            CALL snapshot%rho_r(i)%release()
         END DO
         DEALLOCATE (snapshot%rho_r)
      END IF
      IF (ASSOCIATED(snapshot%rho_g)) THEN
         DO i = 1, SIZE(snapshot%rho_g)
            CALL snapshot%rho_g(i)%release()
         END DO
         DEALLOCATE (snapshot%rho_g)
      END IF
      IF (ASSOCIATED(snapshot%rho_ao)) CALL dbcsr_deallocate_matrix_set(snapshot%rho_ao)
      IF (ASSOCIATED(snapshot%rho_ao_kp)) CALL dbcsr_deallocate_matrix_set(snapshot%rho_ao_kp)
      IF (ASSOCIATED(snapshot%overlap)) CALL dbcsr_deallocate_matrix(snapshot%overlap)
      IF (ASSOCIATED(snapshot%rho_frozen)) THEN
         CALL qs_rho_release(snapshot%rho_frozen)
         DEALLOCATE (snapshot%rho_frozen)
      END IF

   END SUBROUTINE release_live_wfs

! **************************************************************************************************
!> \brief Captures pw_grid layout metadata for collective validation on rollback.
! **************************************************************************************************
   SUBROUTINE capture_grid_layout(pw_grid, layout)
      TYPE(pw_grid_type), POINTER                        :: pw_grid
      TYPE(qs_tric_grid_layout_type), INTENT(OUT)        :: layout

      CPASSERT(ASSOCIATED(pw_grid))
      layout%npts = pw_grid%npts
      layout%npts_local = pw_grid%npts_local
      layout%bounds = pw_grid%bounds
      layout%bounds_local = pw_grid%bounds_local
      layout%grid_span = pw_grid%grid_span
      layout%orthorhombic = pw_grid%orthorhombic
      layout%spherical = pw_grid%spherical
      layout%para_ray_distribution = pw_grid%para%ray_distribution
      layout%para_blocked = pw_grid%para%blocked
      layout%dr = pw_grid%dr
      layout%dh = pw_grid%dh
      layout%dvol = pw_grid%dvol
      layout%vol = pw_grid%vol

   END SUBROUTINE capture_grid_layout

! **************************************************************************************************
!> \brief Collectively validates pw_grid integer bounds, parallel layout, and metric against snapshot.
! **************************************************************************************************
   SUBROUTINE verify_grid_layout(pw_grid, expected, para_env, label)
      TYPE(pw_grid_type), POINTER                        :: pw_grid
      TYPE(qs_tric_grid_layout_type), INTENT(IN)         :: expected
      TYPE(mp_para_env_type), POINTER                    :: para_env
      CHARACTER(LEN=*), INTENT(IN)                       :: label

      REAL(KIND=dp), PARAMETER                           :: metric_tol = 1.0E-11_dp

      INTEGER                                            :: ok_int
      LOGICAL                                            :: ok

      CPASSERT(ASSOCIATED(pw_grid))

      ok = ALL(pw_grid%npts == expected%npts) .AND. &
           ALL(pw_grid%npts_local == expected%npts_local) .AND. &
           ALL(pw_grid%bounds == expected%bounds) .AND. &
           ALL(pw_grid%bounds_local == expected%bounds_local) .AND. &
           (pw_grid%grid_span == expected%grid_span) .AND. &
           (pw_grid%orthorhombic .EQV. expected%orthorhombic) .AND. &
           (pw_grid%spherical .EQV. expected%spherical) .AND. &
           (pw_grid%para%ray_distribution .EQV. expected%para_ray_distribution) .AND. &
           (pw_grid%para%blocked .EQV. expected%para_blocked) .AND. &
           (MAXVAL(ABS(pw_grid%dr - expected%dr)) <= metric_tol*MAX(1.0_dp, MAXVAL(ABS(expected%dr)))) .AND. &
           (MAXVAL(ABS(pw_grid%dh - expected%dh)) <= metric_tol*MAX(1.0_dp, MAXVAL(ABS(expected%dh)))) .AND. &
           (ABS(pw_grid%dvol - expected%dvol) <= metric_tol*MAX(1.0_dp, ABS(expected%dvol))) .AND. &
           (ABS(pw_grid%vol - expected%vol) <= metric_tol*MAX(1.0_dp, ABS(expected%vol)))

      ok_int = MERGE(1, 0, ok)
      CALL para_env%min(ok_int)
      IF (ok_int == 0) THEN
         CALL cp_abort(__LOCATION__, &
                       "TRIC Quickstep rollback detected a grid layout or metric mismatch for "// &
                       TRIM(label)//" after cell/pw_env restoration.")
      END IF

   END SUBROUTINE verify_grid_layout

! **************************************************************************************************
!> \brief Captures a local 3D real-space pw array into an independent Fortran ALLOCATABLE buffer.
! **************************************************************************************************
   SUBROUTINE capture_grid3d(src, dst)
      TYPE(pw_r3d_rs_type), INTENT(IN)                   :: src
      TYPE(qs_tric_grid3d_type), INTENT(INOUT)           :: dst

      INTEGER, DIMENSION(2, 3)                           :: bo
      LOGICAL                                            :: need_alloc

      CPASSERT(ASSOCIATED(src%pw_grid))
      CPASSERT(ASSOCIATED(src%array))
      bo = src%pw_grid%bounds_local

      IF (ANY(bo(1, :) > bo(2, :))) THEN
         IF (ALLOCATED(dst%vals)) DEALLOCATE (dst%vals)
         dst%has_data = .TRUE.
         dst%is_empty = .TRUE.
         RETURN
      END IF

      CPASSERT(ALL(LBOUND(src%array) == bo(1, :)))
      CPASSERT(ALL(UBOUND(src%array) == bo(2, :)))

      need_alloc = .NOT. ALLOCATED(dst%vals)
      IF (.NOT. need_alloc) THEN
         need_alloc = ANY(LBOUND(dst%vals) /= bo(1, :)) .OR. ANY(UBOUND(dst%vals) /= bo(2, :))
      END IF
      IF (need_alloc) THEN
         IF (ALLOCATED(dst%vals)) DEALLOCATE (dst%vals)
         ALLOCATE (dst%vals(bo(1, 1):bo(2, 1), bo(1, 2):bo(2, 2), bo(1, 3):bo(2, 3)))
      END IF

!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(dst, src)
      dst%vals(:, :, :) = src%array(:, :, :)
!$OMP END PARALLEL WORKSHARE
      dst%has_data = .TRUE.
      dst%is_empty = .FALSE.

   END SUBROUTINE capture_grid3d

! **************************************************************************************************
!> \brief Restores a local 3D real-space snapshot buffer into a validated live pw_r3d_rs_type array.
! **************************************************************************************************
   SUBROUTINE restore_grid3d(src, dst)
      TYPE(qs_tric_grid3d_type), INTENT(IN)              :: src
      TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: dst

      INTEGER, DIMENSION(2, 3)                           :: bo

      CPASSERT(src%has_data)
      CPASSERT(ASSOCIATED(dst%pw_grid))
      CPASSERT(ASSOCIATED(dst%array))
      bo = dst%pw_grid%bounds_local

      IF (src%is_empty) THEN
         CPASSERT(ANY(bo(1, :) > bo(2, :)))
         RETURN
      END IF

      CPASSERT(ALLOCATED(src%vals))
      CPASSERT(ALL(LBOUND(dst%array) == LBOUND(src%vals)))
      CPASSERT(ALL(UBOUND(dst%array) == UBOUND(src%vals)))

!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(dst, src)
      dst%array(:, :, :) = src%vals(:, :, :)
!$OMP END PARALLEL WORKSHARE

   END SUBROUTINE restore_grid3d

! **************************************************************************************************
!> \brief Releases one local 3D real-space grid buffer.
! **************************************************************************************************
   SUBROUTINE release_grid3d(grid)
      TYPE(qs_tric_grid3d_type), INTENT(INOUT)           :: grid

      IF (ALLOCATED(grid%vals)) DEALLOCATE (grid%vals)
      grid%has_data = .FALSE.
      grid%is_empty = .FALSE.

   END SUBROUTINE release_grid3d

! **************************************************************************************************
!> \brief Copies a 1D real array into a reusable allocatable buffer.
! **************************************************************************************************
   SUBROUTINE copy_real1d_alloc(src, dst)
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: src
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:), &
         INTENT(INOUT)                                   :: dst

      IF (ALLOCATED(dst)) THEN
         IF (SIZE(dst) /= SIZE(src)) THEN
            DEALLOCATE (dst)
            ALLOCATE (dst(SIZE(src)))
         END IF
      ELSE
         ALLOCATE (dst(SIZE(src)))
      END IF
      dst(:) = src(:)

   END SUBROUTINE copy_real1d_alloc

! **************************************************************************************************
!> \brief Copies a 2D real array into a reusable allocatable buffer.
! **************************************************************************************************
   SUBROUTINE copy_real2d_alloc(src, dst)
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: src
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :), &
         INTENT(INOUT)                                   :: dst

      IF (ALLOCATED(dst)) THEN
         IF (ANY(SHAPE(dst) /= SHAPE(src))) THEN
            DEALLOCATE (dst)
            ALLOCATE (dst(SIZE(src, 1), SIZE(src, 2)))
         END IF
      ELSE
         ALLOCATE (dst(SIZE(src, 1), SIZE(src, 2)))
      END IF
      dst(:, :) = src(:, :)

   END SUBROUTINE copy_real2d_alloc

END MODULE qs_tric_state
