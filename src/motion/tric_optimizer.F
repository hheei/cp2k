!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Native CP2K geometry and cell optimization driver backed by libtric.
! **************************************************************************************************
MODULE tric_optimizer
   USE ISO_C_BINDING, ONLY: C_INT, &
                            C_NULL_PTR, &
                            C_PTR
   USE atomic_kind_list_types, ONLY: atomic_kind_list_type
   USE atomic_kind_types, ONLY: get_atomic_kind, &
                                get_atomic_kind_set
   USE cell_opt_types, ONLY: cell_opt_env_type
   USE cell_types, ONLY: cell_sym_cubic, &
                         cell_sym_hexagonal_gamma_120, &
                         cell_sym_hexagonal_gamma_60, &
                         cell_sym_monoclinic, &
                         cell_sym_monoclinic_gamma_ab, &
                         cell_sym_none, &
                         cell_sym_orthorhombic, &
                         cell_sym_rhombohedral, &
                         cell_sym_tetragonal_ab, &
                         cell_sym_tetragonal_ac, &
                         cell_sym_tetragonal_bc, &
                         cell_sym_triclinic, &
                         cell_type, &
                         use_perd_x, &
                         use_perd_xy, &
                         use_perd_xyz, &
                         use_perd_xz, &
                         use_perd_y, &
                         use_perd_yz, &
                         use_perd_z
   USE constraint_fxd, ONLY: fix_atom_control
   USE cp_external_control, ONLY: external_control
   USE cp_log_handling, ONLY: cp_get_default_logger, &
                              cp_logger_type, &
                              cp_to_string
   USE cp_output_handling, ONLY: cp_iterate, &
                                 cp_print_key_finished_output, &
                                 cp_print_key_unit_nr
   USE cp_subsys_types, ONLY: cp_subsys_get, &
                              cp_subsys_type, &
                              pack_subsys_particles, &
                              unpack_subsys_particles
   USE force_env_types, ONLY: force_env_get, &
                              force_env_type, &
                              use_qs_force
   USE global_types, ONLY: global_environment_type
   USE gopt_f_methods, ONLY: apply_cell_change, &
                             check_converg, &
                             gopt_f_ii, &
                             gopt_f_io, &
                             gopt_f_io_init, &
                             print_geo_opt_header, &
                             print_geo_opt_nc
   USE gopt_f_types, ONLY: gopt_f_type
   USE gopt_param_types, ONLY: gopt_param_type
   USE input_constants, ONLY: default_cell_method_id, &
                              default_minimization_method_id, &
                              fix_none, &
                              fix_x, &
                              fix_xy, &
                              fix_xz, &
                              fix_y, &
                              fix_yz, &
                              fix_z, &
                              tric_cell_auto, &
                              tric_cell_custom, &
                              tric_cell_fixed, &
                              tric_cell_full, &
                              tric_cell_in_plane_iso, &
                              tric_cell_orthorhombic, &
                              tric_cell_z_only
   USE input_cp2k_restarts, ONLY: write_restart
   USE input_section_types, ONLY: section_vals_get, &
                                  section_vals_get_subs_vals, &
                                  section_vals_type, &
                                  section_vals_val_get, &
                                  section_vals_val_set
   USE kinds, ONLY: default_string_length, &
                    dp, &
                    int_8
   USE machine, ONLY: m_flush, &
                      m_walltime
   USE mathlib, ONLY: angle, &
                      inv_3x3, &
                      jacobi
   USE message_passing, ONLY: mp_para_env_type
   USE particle_list_types, ONLY: particle_list_type
   USE particle_methods, ONLY: write_final_structure
   USE particle_types, ONLY: particle_type
   USE periodic_table, ONLY: get_ptable_info
   USE qs_tric_state, ONLY: qs_tric_state_init, &
                            qs_tric_state_release, &
                            qs_tric_state_resolve, &
                            qs_tric_state_type, &
                            qs_tric_state_write_outputs
   USE space_groups, ONLY: identify_space_group, &
                           print_spgr, &
                           spgr_apply_rotations_coord, &
                           spgr_apply_rotations_force, &
                           spgr_apply_rotations_stress
   USE space_groups_types, ONLY: spgr_type
   USE tric_interface, ONLY: TRIC_STATUS_NUMERICAL_FAILURE, &
                             TRIC_STATUS_OK, &
                             TRIC_STATUS_UNREALIZABLE_TRIAL, &
                             tric_create_f, &
                             tric_destroy_f, &
                             tric_is_available, &
                             tric_observe_f, &
                             tric_options_c, &
                             tric_propose_f, &
                             tric_status_message
   USE virial_methods, ONLY: virial_update
   USE virial_types, ONLY: virial_type
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   #:include "gopt_f77_methods.fypp"

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'tric_optimizer'

   PUBLIC :: geoopt_tric, &
             tric_parse_cluster_ids_checked, &
             tric_read_cluster_ids, &
             tric_build_strain_basis, &
             tric_canonicalize_cell, &
             tric_pack_cell_trial_x, &
             tric_compute_cell_objective_and_strain_grad

CONTAINS

! **************************************************************************************************
!> \brief Main driver for native TRIC geometry and cell optimization.
!> \param force_env ...
!> \param gopt_param ...
!> \param globenv ...
!> \param geo_section ...
!> \param gopt_env ...
!> \param x0 ...
! **************************************************************************************************
   RECURSIVE SUBROUTINE geoopt_tric(force_env, gopt_param, globenv, geo_section, gopt_env, x0)
      TYPE(force_env_type), POINTER                      :: force_env
      TYPE(gopt_param_type), POINTER                     :: gopt_param
      TYPE(global_environment_type), POINTER             :: globenv
      TYPE(section_vals_type), POINTER                   :: geo_section
      TYPE(gopt_f_type), POINTER                         :: gopt_env
      REAL(KIND=dp), DIMENSION(:), POINTER               :: x0

      CHARACTER(len=*), PARAMETER                        :: routineN = 'geoopt_tric'

      CHARACTER(LEN=4)                                   :: constraint_label
      CHARACTER(LEN=5)                                   :: wildcard
      INTEGER :: eval_count, handle, i, ireject, is_cell_int, iter_nr, its, last_accepted_its, &
                 lbfgs_history, max_consecutive_rejects, max_evaluations, maxiter, natom, ndf, npair, &
                 nstrain, output_unit, trial_id
      INTEGER(KIND=C_INT)                                :: status_c
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: atomic_numbers, cluster_ids
      INTEGER, ALLOCATABLE, DIMENSION(:, :)              :: fixed_cart, fixed_frac, pair_elements
      INTEGER, DIMENSION(3)                              :: pbc_flags
      LOGICAL :: accepted, conv, eval_limit_explicit, final_cubes_written, has_fixed_cart, &
                 has_fixed_frac, has_qs_state, hit_eval_limit, hit_reject_limit, ionode, &
                 is_cell_opt, is_last_step, keep_angles, keep_symmetry, keep_volume, &
                 qs_grid_matches_acc, shell_present, should_stop, stop_after_failure, will_conv
      REAL(KIND=dp) :: bond_scale, cell_stiffness, emin, energy_obj, energy_tolerance, eold, &
                       etot_acc, etot_trial, max_displacement, pres_constr_acc, pres_int_acc, res_max_dr, &
                       res_rms_dr, t_diff, t_now, t_old, trust_initial, trust_max, trust_min
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: dr_cp2k, pair_cutoffs, strain_grad
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: fixed_w, grad_cart_acc, grad_cart_eval, &
                                                            grad_eval_tric, xyz_acc, xyz_canon, &
                                                            xyz_eval, xyz_eval_tric, xyz_trial
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: strain_basis
      REAL(KIND=dp), DIMENSION(3, 3)                     :: av_ptens, hmat_acc, hmat_canon, &
                                                            hmat_eval, hmat_eval_tric, hmat_trial, &
                                                            q_rot
      REAL(KIND=dp), DIMENSION(:), POINTER               :: g_acc, g_trial, x_acc, x_trial
      TYPE(atomic_kind_list_type), POINTER               :: atomic_kinds
      TYPE(C_PTR)                                        :: tric_handle
      TYPE(cell_type), POINTER                           :: cell
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(cp_subsys_type), POINTER                      :: subsys
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(particle_list_type), POINTER                  :: particles
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(qs_tric_state_type)                           :: qs_state
      TYPE(section_vals_type), POINTER                   :: root_section, tric_section
      TYPE(spgr_type), POINTER                           :: spgr
      TYPE(tric_options_c)                               :: tric_opts
      TYPE(virial_type), POINTER                         :: virial

      CALL timeset(routineN, handle)

      IF (.NOT. tric_is_available()) THEN
         CPABORT("CP2K was compiled without TRIC support (-DCP2K_USE_TRIC=ON).")
      END IF

      SELECT CASE (gopt_env%type_id)
      CASE (default_minimization_method_id)
         is_cell_opt = .FALSE.
      CASE (default_cell_method_id)
         is_cell_opt = .TRUE.
      CASE DEFAULT
         CPABORT("TRIC optimizer only supports GEO_OPT MINIMIZATION and CELL_OPT.")
      END SELECT

      NULLIFY (atomic_kinds, cell, g_acc, g_trial, logger, para_env, particles, particle_set, &
               root_section, spgr, subsys, tric_section, virial, x_acc, x_trial)
      tric_handle = C_NULL_PTR

      logger => cp_get_default_logger()
      para_env => force_env%para_env
      root_section => force_env%root_section
      spgr => gopt_env%spgr
      tric_section => section_vals_get_subs_vals(geo_section, "TRIC")
      ionode = para_env%is_source()
      t_old = m_walltime()

      CALL force_env_get(force_env=force_env, subsys=subsys, cell=cell)
      CALL cp_subsys_get(subsys=subsys, atomic_kinds=atomic_kinds, particles=particles, virial=virial)
      CALL get_atomic_kind_set(atomic_kind_set=atomic_kinds%els, shell_present=shell_present)
      IF (shell_present) THEN
         CPABORT("TRIC optimizer does not support core-shell particles.")
      END IF

      particle_set => particles%els
      natom = particles%n_els
      ndf = SIZE(x0)
      maxiter = gopt_param%max_iter
      wildcard = " TRIC"

      ! Read &TRIC scalar options
      CALL section_vals_val_get(tric_section, "MAX_EVALUATIONS", i_val=max_evaluations, &
                                explicit=eval_limit_explicit)
      IF (eval_limit_explicit .AND. max_evaluations <= 0) THEN
         CPABORT("TRIC MAX_EVALUATIONS must be a positive integer when specified.")
      END IF
      CALL section_vals_val_get(tric_section, "MAX_CONSECUTIVE_REJECTS", i_val=max_consecutive_rejects)
      IF (max_consecutive_rejects <= 0) THEN
         CPABORT("TRIC MAX_CONSECUTIVE_REJECTS must be a positive integer.")
      END IF
      CALL section_vals_val_get(tric_section, "HESSIAN_MODE", i_val=is_cell_int)
      tric_opts%hessian_mode = INT(is_cell_int, KIND=C_INT)
      CALL section_vals_val_get(tric_section, "COORDINATE_MODE", i_val=is_cell_int)
      tric_opts%coordinate_mode = INT(is_cell_int, KIND=C_INT)
      CALL section_vals_val_get(tric_section, "LBFGS_HISTORY", i_val=lbfgs_history)
      IF (lbfgs_history < 0) CPABORT("TRIC LBFGS_HISTORY must be non-negative.")
      tric_opts%lbfgs_history = INT(lbfgs_history, KIND=C_INT)

      CALL section_vals_val_get(tric_section, "TRUST_INITIAL", r_val=trust_initial)
      CALL section_vals_val_get(tric_section, "TRUST_MIN", r_val=trust_min)
      CALL section_vals_val_get(tric_section, "TRUST_MAX", r_val=trust_max)
      CALL section_vals_val_get(tric_section, "MAX_DISPLACEMENT", r_val=max_displacement)
      CALL section_vals_val_get(tric_section, "BOND_SCALE", r_val=bond_scale)
      CALL section_vals_val_get(tric_section, "ENERGY_TOLERANCE", r_val=energy_tolerance)
      CALL section_vals_val_get(tric_section, "CELL_STIFFNESS", r_val=cell_stiffness)

      IF (trust_initial < 0.0_dp .OR. trust_min < 0.0_dp .OR. trust_max < 0.0_dp .OR. &
          max_displacement < 0.0_dp .OR. bond_scale < 0.0_dp .OR. energy_tolerance < 0.0_dp .OR. &
          cell_stiffness < 0.0_dp) THEN
         CPABORT("TRIC scalar options must be non-negative (0 selects defaults).")
      END IF

      tric_opts%trust_initial = REAL(trust_initial, KIND=KIND(tric_opts%trust_initial))
      tric_opts%trust_min = REAL(trust_min, KIND=KIND(tric_opts%trust_min))
      tric_opts%trust_max = REAL(trust_max, KIND=KIND(tric_opts%trust_max))
      tric_opts%max_displacement = REAL(max_displacement, KIND=KIND(tric_opts%max_displacement))
      tric_opts%bond_scale = REAL(bond_scale, KIND=KIND(tric_opts%bond_scale))
      tric_opts%energy_tolerance = REAL(energy_tolerance, KIND=KIND(tric_opts%energy_tolerance))
      tric_opts%cell_stiffness = REAL(cell_stiffness, KIND=KIND(tric_opts%cell_stiffness))

      ! Read clusters, pair cutoffs, and constraints collectively on all ranks for consistent validation
      ALLOCATE (cluster_ids(natom))
      CALL tric_read_cluster_ids(tric_section, natom, cluster_ids)

      CALL tric_read_pair_cutoffs(tric_section, pair_elements, pair_cutoffs, npair)
      CALL tric_read_fixed_fractional(tric_section, natom, fixed_frac, has_fixed_frac)

      ALLOCATE (fixed_w(3, natom), fixed_cart(3, natom))
      fixed_w = 1.0_dp
      CALL fix_atom_control(force_env, fixed_w)
      CALL para_env%min(fixed_w)
      fixed_cart = 0
      WHERE (fixed_w < 0.5_dp) fixed_cart = 1
      has_fixed_cart = ANY(fixed_cart /= 0)
      DEALLOCATE (fixed_w)

      ! Build strain basis for CELL_OPT (nstrain = 0 for GEO_OPT)
      IF (is_cell_opt) THEN
         CALL tric_build_strain_basis(cell, gopt_env%cell_env, tric_section, strain_basis, nstrain)
      ELSE
         nstrain = 0
         ALLOCATE (strain_basis(3, 3, 0))
      END IF

      tric_opts%natoms = INT(natom, KIND=C_INT)
      tric_opts%nstrain = INT(nstrain, KIND=C_INT)
      tric_opts%npair_cutoffs = INT(npair, KIND=C_INT)

      ALLOCATE (atomic_numbers(natom))
      DO i = 1, natom
         CALL get_atomic_kind(atomic_kind=particle_set(i)%atomic_kind, z=atomic_numbers(i))
      END DO

      ALLOCATE (x_acc(ndf), x_trial(ndf), g_acc(ndf), g_trial(ndf), dr_cp2k(ndf))
      ALLOCATE (xyz_acc(3, natom), xyz_trial(3, natom), xyz_canon(3, natom), &
                xyz_eval(3, natom), xyz_eval_tric(3, natom))
      ALLOCATE (grad_cart_acc(3, natom), grad_cart_eval(3, natom), grad_eval_tric(3, natom))
      ALLOCATE (strain_grad(MAX(1, nstrain)))
      x_acc = x0
      x_trial = x0
      g_acc = 0.0_dp
      g_trial = 0.0_dp
      dr_cp2k = 0.0_dp
      strain_grad = 0.0_dp

      output_unit = cp_print_key_unit_nr(logger, geo_section, "PRINT%PROGRAM_RUN_INFO", &
                                         extension=".geoLog")

      ! Space group detection (mirrors BFGS/CG)
      CALL section_vals_val_get(geo_section, "KEEP_SPACE_GROUP", l_val=spgr%keep_space_group)
      IF (spgr%keep_space_group) THEN
         CALL identify_space_group(subsys, geo_section, gopt_env, output_unit)
         CALL spgr_apply_rotations_coord(spgr, x0)
         x_acc = x0
         x_trial = x0
         CALL print_spgr(spgr)
      END IF

      IF (output_unit > 0) THEN
         WRITE (UNIT=output_unit, FMT="(/,T2,A,T61,I20)") &
            "TRIC| Number of atoms: ", natom
         WRITE (UNIT=output_unit, FMT="(T2,A,T61,I20)") &
            "TRIC| Number of strain degrees of freedom: ", nstrain
         WRITE (UNIT=output_unit, FMT="(T2,A,T61,I20)") &
            "TRIC| Number of explicit clusters: ", MAXVAL([0, cluster_ids])
         IF (max_evaluations > 0) THEN
            WRITE (UNIT=output_unit, FMT="(T2,A,T61,I20)") &
               "TRIC| Maximum force evaluations: ", max_evaluations
         END IF
         WRITE (UNIT=output_unit, FMT="(T2,A,T61,I20)") &
            "TRIC| Maximum consecutive rejections: ", max_consecutive_rejects
         CALL m_flush(output_unit)
      END IF

      ! Prepare initial geometry in atomic units (bohr)
      DO i = 1, natom
         xyz_acc(1:3, i) = particle_set(i)%r(1:3)
      END DO
      hmat_acc = cell%hmat
      pbc_flags(1:3) = MERGE(1, 0, cell%perd(1:3) /= 0)

      ! Create libtric C handle on I/O rank only
      status_c = TRIC_STATUS_OK
      IF (ionode) THEN
         status_c = tric_create_dispatch(tric_opts, atomic_numbers, xyz_acc, hmat_acc, pbc_flags, &
                                         cluster_ids, fixed_cart, has_fixed_cart, &
                                         fixed_frac, has_fixed_frac, strain_basis, nstrain, &
                                         pair_elements, pair_cutoffs, npair, tric_handle)
      END IF
      CALL para_env%bcast(status_c, para_env%source)
      IF (status_c /= TRIC_STATUS_OK) THEN
         IF (ionode) CALL tric_destroy_f(tric_handle)
         CALL cp_abort(__LOCATION__, &
                       "libtric tric_create failed: "//TRIM(tric_status_message(status_c)))
      END IF

      ! Initialize per-rank Quickstep accepted-state manager and defer trial electronic outputs
      has_qs_state = (force_env%in_use == use_qs_force .AND. ASSOCIATED(force_env%qs_env))
      IF (has_qs_state) THEN
         CALL qs_tric_state_init(force_env%qs_env, qs_state, is_cell_opt=is_cell_opt)
      END IF

      CALL cp_iterate(logger%iter_info, increment=0, iter_nr_out=iter_nr)
      CALL print_geo_opt_header(gopt_env, output_unit, wildcard)

      ! Initial evaluation (trial_id = 0)
      eval_count = 0
      conv = .FALSE.
      hit_eval_limit = .FALSE.
      hit_reject_limit = .FALSE.
      stop_after_failure = .FALSE.
      final_cubes_written = .FALSE.
      qs_grid_matches_acc = .FALSE.
      last_accepted_its = iter_nr
      pres_int_acc = 0.0_dp
      pres_constr_acc = 0.0_dp
      q_rot = identity_3x3()

      CALL cp_eval_at(gopt_env, x0, etot_acc, g_acc, para_env%mepos, .FALSE., para_env)
      eval_count = eval_count + 1
      IF (spgr%keep_space_group) THEN
         CALL spgr_apply_rotations_coord(spgr, x0)
         CALL spgr_apply_rotations_force(spgr, g_acc)
      END IF

      CALL extract_evaluated_state(force_env, gopt_env, is_cell_opt, para_env, &
                                   xyz_eval, hmat_eval, grad_cart_eval, av_ptens)
      IF (is_cell_opt) THEN
         CALL tric_compute_cell_objective_and_strain_grad(etot_acc, av_ptens, cell, &
                                                          gopt_env%cell_env, q_rot, strain_basis, &
                                                          nstrain, energy_obj, strain_grad)
         pres_int_acc = gopt_env%cell_env%pres_int
         pres_constr_acc = gopt_env%cell_env%pres_constr
      ELSE
         energy_obj = etot_acc
      END IF

      accepted = .FALSE.
      res_max_dr = 0.0_dp
      res_rms_dr = 0.0_dp
      IF (ionode) THEN
         IF (nstrain > 0) THEN
            status_c = tric_observe_f(tric_handle, 0, energy_obj, xyz_eval, hmat_eval, &
                                      grad_cart_eval, accepted, res_max_dr, res_rms_dr, &
                                      strain_gradient=strain_grad(1:nstrain))
         ELSE
            status_c = tric_observe_f(tric_handle, 0, energy_obj, xyz_eval, hmat_eval, &
                                      grad_cart_eval, accepted, res_max_dr, res_rms_dr)
         END IF
      END IF
      CALL bcast_observe_result(para_env, status_c, accepted, res_max_dr, res_rms_dr)
      IF (status_c /= TRIC_STATUS_OK .OR. .NOT. accepted) THEN
         IF (has_qs_state) CALL qs_tric_state_release(qs_state, qs_env=force_env%qs_env)
         IF (ionode) CALL tric_destroy_f(tric_handle)
         CALL cp_abort(__LOCATION__, &
                       "libtric failed to register initial configuration (trial 0): "// &
                       TRIM(tric_status_message(status_c)))
      END IF

      x_acc = x0
      xyz_acc = xyz_eval
      hmat_acc = hmat_eval
      grad_cart_acc = grad_cart_eval
      IF (has_qs_state) THEN
         CALL qs_tric_state_resolve(force_env%qs_env, qs_state, accepted=.TRUE.)
      END IF
      qs_grid_matches_acc = .TRUE.
      emin = etot_acc

      t_now = m_walltime()
      t_diff = t_now - t_old
      t_old = t_now
      CALL gopt_f_io_init(gopt_env, output_unit, etot_acc, wildcard=wildcard, its=iter_nr, &
                          used_time=t_diff)

      ! Write step-0 cubes and WFN if EACH requests step 0 (unless MAX_ITER==0, handled in finalize)
      IF (iter_nr < maxiter .AND. .NOT. (max_evaluations > 0 .AND. eval_count >= max_evaluations)) THEN
         IF (has_qs_state) THEN
            CALL qs_tric_state_write_outputs(force_env%qs_env, qs_state, iter_nr, &
                                             is_finalize=.FALSE.)
         END IF
      END IF

      ! Main optimization loop: its counts accepted geometry steps
      outer_loop: DO its = iter_nr + 1, maxiter
         CALL external_control(should_stop, "GEO", globenv=globenv)
         IF (should_stop) EXIT outer_loop

         IF (max_evaluations > 0 .AND. eval_count >= max_evaluations) THEN
            hit_eval_limit = .TRUE.
            EXIT outer_loop
         END IF

         ireject = 0
         trial_loop: DO
            IF (max_evaluations > 0 .AND. eval_count >= max_evaluations) THEN
               hit_eval_limit = .TRUE.
               EXIT outer_loop
            END IF

            ! Propose next trial on I/O rank and broadcast
            trial_id = 0
            IF (ionode) THEN
               xyz_trial = xyz_acc
               hmat_trial = hmat_acc
               status_c = tric_propose_f(tric_handle, xyz_trial, hmat_trial, trial_id)
            END IF
            CALL para_env%bcast(status_c, para_env%source)
            CALL para_env%bcast(trial_id, para_env%source)
            IF (status_c == TRIC_STATUS_UNREALIZABLE_TRIAL .OR. &
                status_c == TRIC_STATUS_NUMERICAL_FAILURE) THEN
               IF (output_unit > 0) THEN
                  WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
                     "TRIC| Stopping optimization: tric_propose returned "// &
                     TRIM(tric_status_message(status_c))
                  CALL m_flush(output_unit)
               END IF
               stop_after_failure = .TRUE.
               EXIT outer_loop
            ELSE IF (status_c /= TRIC_STATUS_OK) THEN
               IF (has_qs_state) CALL qs_tric_state_release(qs_state, qs_env=force_env%qs_env)
               IF (ionode) CALL tric_destroy_f(tric_handle)
               CALL cp_abort(__LOCATION__, &
                             "libtric tric_propose failed: "//TRIM(tric_status_message(status_c)))
            END IF
            CALL para_env%bcast(xyz_trial, para_env%source)
            CALL para_env%bcast(hmat_trial, para_env%source)

            ! Encode trial into CP2K evaluator representation
            IF (is_cell_opt) THEN
               CALL tric_canonicalize_cell(hmat_trial, hmat_canon, q_rot)
               DO i = 1, natom
                  xyz_canon(1:3, i) = MATMUL(TRANSPOSE(q_rot), xyz_trial(1:3, i))
               END DO
               CALL tric_pack_cell_trial_x(xyz_canon, hmat_canon, gopt_env%h_ref, x_trial)
            ELSE
               q_rot = identity_3x3()
               x_trial(1:3*natom) = RESHAPE(xyz_trial, [3*natom])
            END IF

            IF (spgr%keep_space_group) THEN
               CALL spgr_apply_rotations_coord(spgr, x_trial)
            END IF

            ! Evaluate trial collectively with CP2K (cubes deferred until acceptance)
            qs_grid_matches_acc = .FALSE.
            CALL cp_eval_at(gopt_env, x_trial, etot_trial, g_trial, para_env%mepos, .FALSE., &
                            para_env)
            eval_count = eval_count + 1

            IF (spgr%keep_space_group) THEN
               CALL spgr_apply_rotations_coord(spgr, x_trial)
               CALL spgr_apply_rotations_force(spgr, g_trial)
            END IF

            CALL extract_evaluated_state(force_env, gopt_env, is_cell_opt, para_env, &
                                         xyz_eval, hmat_eval, grad_cart_eval, av_ptens)

            ! Map evaluated coordinates/cell/forces back to TRIC frame when QR-rotated
            IF (is_cell_opt) THEN
               hmat_eval_tric = MATMUL(q_rot, hmat_eval)
               DO i = 1, natom
                  xyz_eval_tric(1:3, i) = MATMUL(q_rot, xyz_eval(1:3, i))
                  grad_eval_tric(1:3, i) = MATMUL(q_rot, grad_cart_eval(1:3, i))
               END DO
               CALL tric_compute_cell_objective_and_strain_grad(etot_trial, av_ptens, cell, &
                                                                gopt_env%cell_env, q_rot, &
                                                                strain_basis, nstrain, &
                                                                energy_obj, strain_grad)
            ELSE
               hmat_eval_tric = hmat_eval
               xyz_eval_tric = xyz_eval
               grad_eval_tric = grad_cart_eval
               energy_obj = etot_trial
            END IF

            ! Observe evaluation on I/O rank and synchronize decision
            accepted = .FALSE.
            res_max_dr = 0.0_dp
            res_rms_dr = 0.0_dp
            IF (ionode) THEN
               IF (nstrain > 0) THEN
                  status_c = tric_observe_f(tric_handle, trial_id, energy_obj, xyz_eval_tric, &
                                            hmat_eval_tric, grad_eval_tric, accepted, res_max_dr, &
                                            res_rms_dr, strain_gradient=strain_grad(1:nstrain))
               ELSE
                  status_c = tric_observe_f(tric_handle, trial_id, energy_obj, xyz_eval_tric, &
                                            hmat_eval_tric, grad_eval_tric, accepted, res_max_dr, &
                                            res_rms_dr)
               END IF
            END IF
            CALL bcast_observe_result(para_env, status_c, accepted, res_max_dr, res_rms_dr)

            IF (status_c == TRIC_STATUS_NUMERICAL_FAILURE .OR. &
                status_c == TRIC_STATUS_UNREALIZABLE_TRIAL) THEN
               CALL tric_restore_accepted_geometry(gopt_env, cell, subsys, is_cell_opt, natom, &
                                                   x0, x_acc, g_acc, grad_cart_acc, &
                                                   pres_int_acc, pres_constr_acc)
               IF (has_qs_state) THEN
                  CALL qs_tric_state_resolve(force_env%qs_env, qs_state, accepted=.FALSE.)
               END IF
               qs_grid_matches_acc = .TRUE.
               IF (output_unit > 0) THEN
                  WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
                     "TRIC| Stopping optimization: tric_observe returned "// &
                     TRIM(tric_status_message(status_c))
                  CALL m_flush(output_unit)
               END IF
               stop_after_failure = .TRUE.
               EXIT outer_loop
            ELSE IF (status_c /= TRIC_STATUS_OK) THEN
               IF (has_qs_state) CALL qs_tric_state_release(qs_state, qs_env=force_env%qs_env)
               IF (ionode) CALL tric_destroy_f(tric_handle)
               CALL cp_abort(__LOCATION__, &
                             "libtric tric_observe failed: "//TRIM(tric_status_message(status_c)))
            END IF

            IF (accepted) THEN
               dr_cp2k(:) = x_trial(:) - x_acc(:)
               eold = etot_acc

               ! Update accepted state
               x_acc(:) = x_trial(:)
               x0(:) = x_acc(:)
               g_acc(:) = g_trial(:)
               xyz_acc = xyz_eval_tric
               hmat_acc = hmat_eval_tric
               grad_cart_acc = grad_cart_eval
               etot_acc = etot_trial
               IF (is_cell_opt) THEN
                  pres_int_acc = gopt_env%cell_env%pres_int
                  pres_constr_acc = gopt_env%cell_env%pres_constr
               END IF
               last_accepted_its = its
               IF (has_qs_state) THEN
                  CALL qs_tric_state_resolve(force_env%qs_env, qs_state, accepted=.TRUE.)
               END IF
               qs_grid_matches_acc = .TRUE.

               ! Evaluate native CP2K convergence criteria before setting last flag
               CALL tric_check_converg_silent(gopt_env, gopt_param, ndf, dr_cp2k, g_acc, will_conv)
               CALL para_env%bcast(will_conv, para_env%source)

               is_last_step = will_conv .OR. (its == maxiter) .OR. &
                              (max_evaluations > 0 .AND. eval_count >= max_evaluations)
               IF (max_evaluations > 0 .AND. eval_count >= max_evaluations .AND. .NOT. will_conv) THEN
                  hit_eval_limit = .TRUE.
               END IF

               ! Advance iteration counter only after acceptance, marking last step before I/O
               CALL cp_iterate(logger%iter_info, iter_nr=its, last=is_last_step)
               CALL section_vals_val_set(geo_section, "STEP_START_VAL", i_val=its)
               CALL gopt_f_ii(its, output_unit)

               t_now = m_walltime()
               t_diff = t_now - t_old
               t_old = t_now
               CALL gopt_f_io(gopt_env, force_env, root_section, its, etot_acc, output_unit, &
                              eold, emin, wildcard, gopt_param, ndf, dr_cp2k, g_acc, conv, &
                              step=res_rms_dr, used_time=t_diff)
               CALL para_env%bcast(conv, para_env%source)
               IF (etot_acc < emin) emin = etot_acc

               ! Write accepted-step Quickstep cubes and WFN (no extra SCF)
               IF (has_qs_state) THEN
                  CALL qs_tric_state_write_outputs(force_env%qs_env, qs_state, its, &
                                                   is_finalize=is_last_step)
               END IF
               IF (is_last_step) final_cubes_written = .TRUE.

               IF (conv .OR. is_last_step) EXIT outer_loop
               EXIT trial_loop
            ELSE
               ! Immediately roll back geometry, cell, and Quickstep electronic state to accepted
               CALL tric_restore_accepted_geometry(gopt_env, cell, subsys, is_cell_opt, natom, &
                                                   x0, x_acc, g_acc, grad_cart_acc, &
                                                   pres_int_acc, pres_constr_acc)
               IF (has_qs_state) THEN
                  CALL qs_tric_state_resolve(force_env%qs_env, qs_state, accepted=.FALSE.)
               END IF
               qs_grid_matches_acc = .TRUE.

               ireject = ireject + 1
               IF (output_unit > 0) THEN
                  WRITE (UNIT=output_unit, FMT="(T2,A,I6,A,I6,A,F20.10,A,I3,A,I3)") &
                     "TRIC| Rejected trial ", trial_id, " (eval ", eval_count, &
                     ", E = ", etot_trial, ", reject ", ireject, "/", max_consecutive_rejects, ")"
                  CALL m_flush(output_unit)
               END IF
               CALL external_control(should_stop, "GEO", globenv=globenv)
               IF (should_stop) EXIT outer_loop
               IF (ireject >= max_consecutive_rejects) THEN
                  hit_reject_limit = .TRUE.
                  EXIT outer_loop
               END IF
            END IF
         END DO trial_loop
      END DO outer_loop

      ! Emit unconverged termination notices matching CP2K conventions
      IF (.NOT. conv) THEN
         IF (hit_eval_limit .AND. output_unit > 0) THEN
            WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
               "*** TRIC MAXIMUM NUMBER OF FORCE EVALUATIONS REACHED ***"
            CALL m_flush(output_unit)
         ELSE IF (hit_reject_limit .AND. output_unit > 0) THEN
            WRITE (UNIT=output_unit, FMT="(/,T2,A)") &
               "*** TRIC MAXIMUM NUMBER OF CONSECUTIVE REJECTIONS REACHED ***"
            CALL m_flush(output_unit)
         ELSE IF (last_accepted_its == maxiter .AND. .NOT. stop_after_failure) THEN
            CALL print_geo_opt_nc(gopt_env, output_unit)
         END IF
      END IF

      ! Defensive guard: ensure geometry matches the last accepted configuration
      IF (.NOT. qs_grid_matches_acc) THEN
         CALL tric_restore_accepted_geometry(gopt_env, cell, subsys, is_cell_opt, natom, &
                                             x0, x_acc, g_acc, grad_cart_acc, &
                                             pres_int_acc, pres_constr_acc)
      END IF

      ! Mark final iteration level on the last accepted step
      CALL cp_iterate(logger%iter_info, iter_nr=last_accepted_its, last=.TRUE.)
      CALL section_vals_val_set(geo_section, "STEP_START_VAL", i_val=last_accepted_its)

      ! Ensure final geometry restart and electronic outputs reflect the restored last accepted state
      IF (.NOT. final_cubes_written) THEN
         CALL write_restart(force_env=force_env, root_section=root_section)
         IF (qs_grid_matches_acc) THEN
            IF (has_qs_state) THEN
               CALL qs_tric_state_write_outputs(force_env%qs_env, qs_state, last_accepted_its, &
                                                is_finalize=.TRUE.)
            END IF
            final_cubes_written = .TRUE.
         END IF
      END IF

      ! Space group summary if requested
      CALL section_vals_val_get(geo_section, "SHOW_SPACE_GROUP", l_val=spgr%show_space_group)
      IF (spgr%show_space_group) THEN
         CALL identify_space_group(subsys, geo_section, gopt_env, output_unit)
         CALL print_spgr(spgr)
      END IF

      ! Write final structure summary without triggering an extra SCF evaluation
      IF (gopt_env%eval_opt_geo) THEN
         keep_angles = .TRUE.
         keep_symmetry = .TRUE.
         keep_volume = .TRUE.
         constraint_label = "NONE"
         IF (is_cell_opt) THEN
            keep_angles = gopt_env%cell_env%keep_angles
            keep_symmetry = gopt_env%cell_env%keep_symmetry
            keep_volume = gopt_env%cell_env%keep_volume
            constraint_label = constraint_id_label(gopt_env%cell_env%constraint_id)
         END IF
         CALL write_final_structure(particle_set, cell, gopt_env%motion_section, conv, &
                                    keep_angles, keep_symmetry, keep_volume, &
                                    gopt_env%label, constraint_label)
      END IF

      IF (has_qs_state) CALL qs_tric_state_release(qs_state, qs_env=force_env%qs_env)
      IF (ionode) CALL tric_destroy_f(tric_handle)

      DEALLOCATE (atomic_numbers, cluster_ids, fixed_cart, fixed_frac, pair_elements, pair_cutoffs)
      DEALLOCATE (strain_basis, strain_grad, x_acc, x_trial, g_acc, g_trial, dr_cp2k)
      DEALLOCATE (xyz_acc, xyz_trial, xyz_canon, xyz_eval, xyz_eval_tric)
      DEALLOCATE (grad_cart_acc, grad_cart_eval, grad_eval_tric)

      CALL cp_print_key_finished_output(output_unit, logger, geo_section, &
                                        "PRINT%PROGRAM_RUN_INFO")
      CALL timestop(handle)

   END SUBROUTINE geoopt_tric

! **************************************************************************************************
!> \brief Reads and validates &TRIC/&CLUSTER into per-atom group IDs, returning error status.
!> \param tric_section ...
!> \param natom ...
!> \param cluster_ids ...
!> \param ierr ...
!> \param errmsg ...
! **************************************************************************************************
   SUBROUTINE tric_parse_cluster_ids_checked(tric_section, natom, cluster_ids, ierr, errmsg)
      TYPE(section_vals_type), POINTER                   :: tric_section
      INTEGER, INTENT(IN)                                :: natom
      INTEGER, DIMENSION(:), INTENT(OUT)                 :: cluster_ids
      INTEGER, INTENT(OUT)                               :: ierr
      CHARACTER(LEN=*), INTENT(OUT)                      :: errmsg

      INTEGER                                            :: idx, ig, k, n_ids, n_list
      INTEGER, DIMENSION(:), POINTER                     :: tmplist
      LOGICAL                                            :: cluster_explicit, has_ids, has_list
      TYPE(section_vals_type), POINTER                   :: cluster_section

      CPASSERT(ASSOCIATED(tric_section))
      CPASSERT(SIZE(cluster_ids) == natom)

      ierr = 0
      errmsg = ""
      cluster_ids(:) = 0
      NULLIFY (cluster_section, tmplist)

      cluster_section => section_vals_get_subs_vals(tric_section, "CLUSTER")
      CALL section_vals_get(cluster_section, explicit=cluster_explicit)
      IF (.NOT. cluster_explicit) RETURN

      CALL section_vals_val_get(cluster_section, "LIST", n_rep_val=n_list)
      CALL section_vals_val_get(cluster_section, "IDS", explicit=has_ids, n_rep_val=n_ids)
      has_list = (n_list > 0)

      IF (has_list .AND. has_ids) THEN
         ierr = 1
         errmsg = "TRIC &CLUSTER cannot specify both LIST and IDS."
         RETURN
      END IF

      IF (.NOT. has_list .AND. .NOT. has_ids) THEN
         ierr = 2
         errmsg = "TRIC &CLUSTER must specify either LIST or IDS."
         RETURN
      END IF

      IF (has_list) THEN
         DO ig = 1, n_list
            NULLIFY (tmplist)
            CALL section_vals_val_get(cluster_section, "LIST", i_rep_val=ig, i_vals=tmplist)
            IF (.NOT. ASSOCIATED(tmplist)) THEN
               ierr = 3
               errmsg = "TRIC &CLUSTER LIST entry "//TRIM(ADJUSTL(cp_to_string(ig)))//" is empty."
               RETURN
            END IF
            IF (SIZE(tmplist) == 0) THEN
               ierr = 3
               errmsg = "TRIC &CLUSTER LIST entry "//TRIM(ADJUSTL(cp_to_string(ig)))//" is empty."
               RETURN
            END IF
            DO k = 1, SIZE(tmplist)
               idx = tmplist(k)
               IF (idx < 1 .OR. idx > natom) THEN
                  ierr = 4
                  errmsg = "TRIC &CLUSTER LIST atom index "//TRIM(ADJUSTL(cp_to_string(idx)))// &
                           " is out of range [1, "//TRIM(ADJUSTL(cp_to_string(natom)))//"]."
                  RETURN
               END IF
               IF (cluster_ids(idx) /= 0) THEN
                  IF (cluster_ids(idx) == ig) THEN
                     ierr = 5
                     errmsg = "TRIC &CLUSTER LIST entry "//TRIM(ADJUSTL(cp_to_string(ig)))// &
                              " contains duplicate atom index "//TRIM(ADJUSTL(cp_to_string(idx)))//"."
                  ELSE
                     ierr = 6
                     errmsg = "TRIC &CLUSTER LIST assigns atom "//TRIM(ADJUSTL(cp_to_string(idx)))// &
                              " to multiple groups ("//TRIM(ADJUSTL(cp_to_string(cluster_ids(idx))))// &
                              " and "//TRIM(ADJUSTL(cp_to_string(ig)))//")."
                  END IF
                  RETURN
               END IF
               cluster_ids(idx) = ig
            END DO
         END DO
      ELSE
         IF (n_ids /= 1) THEN
            ierr = 7
            errmsg = "TRIC &CLUSTER IDS must appear exactly once."
            RETURN
         END IF
         NULLIFY (tmplist)
         CALL section_vals_val_get(cluster_section, "IDS", i_vals=tmplist)
         IF (.NOT. ASSOCIATED(tmplist)) THEN
            ierr = 8
            errmsg = "TRIC &CLUSTER IDS must not be empty."
            RETURN
         END IF
         IF (SIZE(tmplist) == 0) THEN
            ierr = 8
            errmsg = "TRIC &CLUSTER IDS must not be empty."
            RETURN
         END IF
         IF (SIZE(tmplist) /= natom) THEN
            ierr = 9
            errmsg = "TRIC &CLUSTER IDS length ("//TRIM(ADJUSTL(cp_to_string(SIZE(tmplist))))// &
                     ") does not match number of atoms ("//TRIM(ADJUSTL(cp_to_string(natom)))//")."
            RETURN
         END IF
         IF (ANY(tmplist < 0)) THEN
            ierr = 10
            errmsg = "TRIC &CLUSTER IDS must contain non-negative integer group IDs."
            RETURN
         END IF
         cluster_ids(1:natom) = tmplist(1:natom)
      END IF

   END SUBROUTINE tric_parse_cluster_ids_checked

! **************************************************************************************************
!> \brief Reads &TRIC/&CLUSTER and aborts with a descriptive error on invalid input.
!> \param tric_section ...
!> \param natom ...
!> \param cluster_ids ...
! **************************************************************************************************
   SUBROUTINE tric_read_cluster_ids(tric_section, natom, cluster_ids)
      TYPE(section_vals_type), POINTER                   :: tric_section
      INTEGER, INTENT(IN)                                :: natom
      INTEGER, DIMENSION(:), INTENT(OUT)                 :: cluster_ids

      CHARACTER(LEN=default_string_length)               :: errmsg
      INTEGER                                            :: ierr

      CALL tric_parse_cluster_ids_checked(tric_section, natom, cluster_ids, ierr, errmsg)
      IF (ierr /= 0) THEN
         CALL cp_abort(__LOCATION__, TRIM(errmsg))
      END IF
   END SUBROUTINE tric_read_cluster_ids

! **************************************************************************************************
!> \brief Reads optional &TRIC/&PAIR_CUTOFF subsections.
!> \param tric_section ...
!> \param pair_elements ...
!> \param pair_cutoffs ...
!> \param npair ...
! **************************************************************************************************
   SUBROUTINE tric_read_pair_cutoffs(tric_section, pair_elements, pair_cutoffs, npair)
      TYPE(section_vals_type), POINTER                   :: tric_section
      INTEGER, ALLOCATABLE, DIMENSION(:, :), INTENT(OUT) :: pair_elements
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:), &
         INTENT(OUT)                                     :: pair_cutoffs
      INTEGER, INTENT(OUT)                               :: npair

      CHARACTER(LEN=default_string_length), &
         DIMENSION(:), POINTER                           :: elem_tokens
      INTEGER                                            :: i, nrep, z1, z2
      LOGICAL                                            :: cut_explicit, elem_explicit, explicit
      REAL(KIND=dp)                                      :: cutoff
      TYPE(section_vals_type), POINTER                   :: pair_section

      NULLIFY (pair_section, elem_tokens)
      pair_section => section_vals_get_subs_vals(tric_section, "PAIR_CUTOFF")
      CALL section_vals_get(pair_section, explicit=explicit, n_repetition=nrep)
      IF (.NOT. explicit .OR. nrep == 0) THEN
         npair = 0
         ALLOCATE (pair_elements(2, 0), pair_cutoffs(0))
         RETURN
      END IF

      npair = nrep
      ALLOCATE (pair_elements(2, npair), pair_cutoffs(npair))
      DO i = 1, npair
         CALL section_vals_val_get(pair_section, "ELEMENTS", i_rep_section=i, &
                                   c_vals=elem_tokens, explicit=elem_explicit)
         CALL section_vals_val_get(pair_section, "CUTOFF", i_rep_section=i, &
                                   r_val=cutoff, explicit=cut_explicit)
         IF (.NOT. elem_explicit .OR. .NOT. ASSOCIATED(elem_tokens)) THEN
            CPABORT("TRIC &PAIR_CUTOFF requires ELEMENTS.")
         END IF
         IF (SIZE(elem_tokens) /= 2) THEN
            CPABORT("TRIC &PAIR_CUTOFF ELEMENTS requires exactly two entries.")
         END IF
         IF (.NOT. cut_explicit .OR. cutoff <= 0.0_dp) THEN
            CPABORT("TRIC &PAIR_CUTOFF requires a positive CUTOFF.")
         END IF
         z1 = parse_element_number(elem_tokens(1))
         z2 = parse_element_number(elem_tokens(2))
         pair_elements(1, i) = z1
         pair_elements(2, i) = z2
         pair_cutoffs(i) = cutoff
      END DO

   END SUBROUTINE tric_read_pair_cutoffs

! **************************************************************************************************
!> \brief Reads optional &TRIC/&FIXED_FRACTIONAL subsections.
!> \param tric_section ...
!> \param natom ...
!> \param fixed_frac ...
!> \param has_fixed_frac ...
! **************************************************************************************************
   SUBROUTINE tric_read_fixed_fractional(tric_section, natom, fixed_frac, has_fixed_frac)
      TYPE(section_vals_type), POINTER                   :: tric_section
      INTEGER, INTENT(IN)                                :: natom
      INTEGER, ALLOCATABLE, DIMENSION(:, :), INTENT(OUT) :: fixed_frac
      LOGICAL, INTENT(OUT)                               :: has_fixed_frac

      INTEGER                                            :: idx, ig, itype, jg, k, n_list, nrep
      INTEGER, DIMENSION(:), POINTER                     :: tmplist
      LOGICAL                                            :: explicit
      TYPE(section_vals_type), POINTER                   :: fix_section

      ALLOCATE (fixed_frac(3, natom))
      fixed_frac = 0
      has_fixed_frac = .FALSE.

      NULLIFY (fix_section, tmplist)
      fix_section => section_vals_get_subs_vals(tric_section, "FIXED_FRACTIONAL")
      CALL section_vals_get(fix_section, explicit=explicit, n_repetition=nrep)
      IF (.NOT. explicit .OR. nrep == 0) RETURN

      DO ig = 1, nrep
         CALL section_vals_val_get(fix_section, "COMPONENTS_TO_FIX", i_rep_section=ig, i_val=itype)
         CALL section_vals_val_get(fix_section, "LIST", i_rep_section=ig, n_rep_val=n_list)
         IF (n_list == 0) CPABORT("TRIC &FIXED_FRACTIONAL requires at least one LIST.")
         DO jg = 1, n_list
            NULLIFY (tmplist)
            CALL section_vals_val_get(fix_section, "LIST", i_rep_section=ig, i_rep_val=jg, &
                                      i_vals=tmplist)
            IF (.NOT. ASSOCIATED(tmplist) .OR. SIZE(tmplist) == 0) THEN
               CPABORT("TRIC &FIXED_FRACTIONAL LIST must not be empty.")
            END IF
            DO k = 1, SIZE(tmplist)
               idx = tmplist(k)
               IF (idx < 1 .OR. idx > natom) THEN
                  CPABORT("TRIC &FIXED_FRACTIONAL atom index out of range.")
               END IF
               SELECT CASE (itype)
               CASE (use_perd_x)
                  fixed_frac(1, idx) = 1
               CASE (use_perd_y)
                  fixed_frac(2, idx) = 1
               CASE (use_perd_z)
                  fixed_frac(3, idx) = 1
               CASE (use_perd_xy)
                  fixed_frac(1, idx) = 1
                  fixed_frac(2, idx) = 1
               CASE (use_perd_xz)
                  fixed_frac(1, idx) = 1
                  fixed_frac(3, idx) = 1
               CASE (use_perd_yz)
                  fixed_frac(2, idx) = 1
                  fixed_frac(3, idx) = 1
               CASE (use_perd_xyz)
                  fixed_frac(1:3, idx) = 1
               END SELECT
               has_fixed_frac = .TRUE.
            END DO
         END DO
      END DO

   END SUBROUTINE tric_read_fixed_fractional

! **************************************************************************************************
!> \brief Builds symmetric infinitesimal strain basis tensors (3,3,nstrain) for CELL_OPT.
!> \param cell ...
!> \param cell_env ...
!> \param tric_section ...
!> \param strain_basis ...
!> \param nstrain ...
! **************************************************************************************************
   SUBROUTINE tric_build_strain_basis(cell, cell_env, tric_section, strain_basis, nstrain)
      TYPE(cell_type), POINTER                           :: cell
      TYPE(cell_opt_env_type), POINTER                   :: cell_env
      TYPE(section_vals_type), POINTER                   :: tric_section
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(OUT)                                     :: strain_basis
      INTEGER, INTENT(OUT)                               :: nstrain

      INTEGER                                            :: cell_mode, i, k, n_basis_rep, ncons
      INTEGER, DIMENSION(:), POINTER                     :: mask_vals
      LOGICAL                                            :: has_mask, has_non_trivial_cons
      REAL(KIND=dp)                                      :: cos_ij, cosg, gamma_ang, norm_v, sing
      REAL(KIND=dp), DIMENSION(3)                        :: a1, a2, a3, u_vec
      REAL(KIND=dp), DIMENSION(3, 3)                     :: e_mat
      REAL(KIND=dp), DIMENSION(6, 6)                     :: basis_vecs
      REAL(KIND=dp), DIMENSION(12, 6)                    :: cons_rows
      REAL(KIND=dp), DIMENSION(:), POINTER               :: r_vals

      NULLIFY (mask_vals, r_vals)
      CALL section_vals_val_get(tric_section, "CELL_MODE", i_val=cell_mode)

      basis_vecs = 0.0_dp
      nstrain = 0

      SELECT CASE (cell_mode)
      CASE (tric_cell_fixed)
         nstrain = 0
         ALLOCATE (strain_basis(3, 3, 0))
         RETURN
      CASE (tric_cell_full)
         nstrain = 6
         DO k = 1, 6
            basis_vecs(k, k) = 1.0_dp
         END DO
      CASE (tric_cell_z_only)
         nstrain = 1
         basis_vecs(3, 1) = 1.0_dp
      CASE (tric_cell_orthorhombic)
         nstrain = 3
         basis_vecs(1, 1) = 1.0_dp
         basis_vecs(2, 2) = 1.0_dp
         basis_vecs(3, 3) = 1.0_dp
      CASE (tric_cell_in_plane_iso)
         nstrain = 2
         basis_vecs(1, 1) = 1.0_dp
         basis_vecs(2, 1) = 1.0_dp
         basis_vecs(3, 2) = 1.0_dp
      CASE (tric_cell_custom)
         CALL section_vals_val_get(tric_section, "STRAIN_BASIS", n_rep_val=n_basis_rep)
         CALL section_vals_val_get(tric_section, "STRAIN_MASK", i_vals=mask_vals, explicit=has_mask)
         IF (n_basis_rep > 0 .AND. has_mask) THEN
            CPABORT("TRIC CELL_MODE CUSTOM cannot specify both STRAIN_BASIS and STRAIN_MASK.")
         END IF
         IF (n_basis_rep > 0) THEN
            IF (n_basis_rep > 6) THEN
               CPABORT("TRIC STRAIN_BASIS supports at most 6 independent basis tensors.")
            END IF
            nstrain = n_basis_rep
            DO k = 1, n_basis_rep
               CALL section_vals_val_get(tric_section, "STRAIN_BASIS", i_rep_val=k, r_vals=r_vals)
               IF (.NOT. ASSOCIATED(r_vals) .OR. SIZE(r_vals) /= 6) THEN
                  CPABORT("Each TRIC STRAIN_BASIS entry must provide 6 real components.")
               END IF
               norm_v = SQRT(SUM(r_vals(1:6)**2))
               IF (norm_v <= 1.0E-14_dp) THEN
                  CPABORT("TRIC STRAIN_BASIS entry must be non-zero.")
               END IF
               basis_vecs(1:6, k) = r_vals(1:6)
            END DO
         ELSE IF (has_mask) THEN
            IF (.NOT. ASSOCIATED(mask_vals) .OR. SIZE(mask_vals) /= 6) THEN
               CPABORT("TRIC STRAIN_MASK requires exactly 6 integers.")
            END IF
            DO k = 1, 6
               IF (mask_vals(k) /= 0) THEN
                  nstrain = nstrain + 1
                  basis_vecs(k, nstrain) = 1.0_dp
               END IF
            END DO
         ELSE
            CPABORT("TRIC CELL_MODE CUSTOM requires STRAIN_BASIS or STRAIN_MASK.")
         END IF
      CASE (tric_cell_auto)
         ! Derive initial subspace from CP2K KEEP_SYMMETRY
         IF (cell_env%keep_symmetry) THEN
            SELECT CASE (cell%symmetry_id)
            CASE (cell_sym_cubic)
               nstrain = 1
               basis_vecs(1:3, 1) = 1.0_dp
            CASE (cell_sym_tetragonal_ab, cell_sym_hexagonal_gamma_60, cell_sym_hexagonal_gamma_120)
               nstrain = 2
               basis_vecs(1, 1) = 1.0_dp
               basis_vecs(2, 1) = 1.0_dp
               basis_vecs(3, 2) = 1.0_dp
            CASE (cell_sym_tetragonal_ac)
               nstrain = 2
               basis_vecs(1, 1) = 1.0_dp
               basis_vecs(3, 1) = 1.0_dp
               basis_vecs(2, 2) = 1.0_dp
            CASE (cell_sym_tetragonal_bc)
               nstrain = 2
               basis_vecs(2, 1) = 1.0_dp
               basis_vecs(3, 1) = 1.0_dp
               basis_vecs(1, 2) = 1.0_dp
            CASE (cell_sym_orthorhombic)
               nstrain = 3
               basis_vecs(1, 1) = 1.0_dp
               basis_vecs(2, 2) = 1.0_dp
               basis_vecs(3, 3) = 1.0_dp
            CASE (cell_sym_monoclinic)
               nstrain = 4
               basis_vecs(1, 1) = 1.0_dp
               basis_vecs(2, 2) = 1.0_dp
               basis_vecs(3, 3) = 1.0_dp
               basis_vecs(5, 4) = 1.0_dp
            CASE (cell_sym_monoclinic_gamma_ab)
               gamma_ang = angle(cell%hmat(:, 1), cell%hmat(:, 2))
               cosg = COS(gamma_ang)
               sing = SIN(gamma_ang)
               nstrain = 3
               basis_vecs(1, 1) = 1.0_dp
               basis_vecs(2, 1) = 1.0_dp
               basis_vecs(3, 2) = 1.0_dp
               basis_vecs(2, 3) = -2.0_dp*cosg
               basis_vecs(4, 3) = sing
            CASE (cell_sym_rhombohedral)
               a1 = cell%hmat(:, 1)/SQRT(SUM(cell%hmat(:, 1)**2))
               a2 = cell%hmat(:, 2)/SQRT(SUM(cell%hmat(:, 2)**2))
               a3 = cell%hmat(:, 3)/SQRT(SUM(cell%hmat(:, 3)**2))
               u_vec = a1 + a2 + a3
               u_vec = u_vec/SQRT(SUM(u_vec**2))
               nstrain = 2
               basis_vecs(1:3, 1) = 1.0_dp
               basis_vecs(1, 2) = 3.0_dp*u_vec(1)*u_vec(1) - 1.0_dp
               basis_vecs(2, 2) = 3.0_dp*u_vec(2)*u_vec(2) - 1.0_dp
               basis_vecs(3, 2) = 3.0_dp*u_vec(3)*u_vec(3) - 1.0_dp
               basis_vecs(4, 2) = 3.0_dp*u_vec(1)*u_vec(2)
               basis_vecs(5, 2) = 3.0_dp*u_vec(1)*u_vec(3)
               basis_vecs(6, 2) = 3.0_dp*u_vec(2)*u_vec(3)
            CASE (cell_sym_triclinic, cell_sym_none)
               nstrain = 6
               DO k = 1, 6
                  basis_vecs(k, k) = 1.0_dp
               END DO
            CASE DEFAULT
               nstrain = 6
               DO k = 1, 6
                  basis_vecs(k, k) = 1.0_dp
               END DO
            END SELECT
         ELSE
            nstrain = 6
            DO k = 1, 6
               basis_vecs(k, k) = 1.0_dp
            END DO
         END IF

         ! Intersect with CP2K CELL_OPT constraints, KEEP_ANGLES, and KEEP_VOLUME
         ncons = 0
         cons_rows = 0.0_dp
         has_non_trivial_cons = .FALSE.

         ! Fast axis-aligned constraint shortcut when no triclinic angle/volume coupling
         IF (.NOT. cell_env%keep_volume .AND. &
             (.NOT. cell_env%keep_angles .OR. cell%orthorhombic) .AND. &
             .NOT. cell_env%keep_symmetry) THEN
            CALL build_axis_constrained_basis(cell_env%constraint_id, cell_env%keep_angles, &
                                              basis_vecs, nstrain)
         ELSE
            IF (cell_env%keep_angles) THEN
               a1 = cell%hmat(:, 1)/SQRT(SUM(cell%hmat(:, 1)**2))
               a2 = cell%hmat(:, 2)/SQRT(SUM(cell%hmat(:, 2)**2))
               a3 = cell%hmat(:, 3)/SQRT(SUM(cell%hmat(:, 3)**2))
               cos_ij = DOT_PRODUCT(a1, a2)
               ncons = ncons + 1
               cons_rows(ncons, :) = angle_constraint_row(a1, a2, cos_ij)
               cos_ij = DOT_PRODUCT(a1, a3)
               ncons = ncons + 1
               cons_rows(ncons, :) = angle_constraint_row(a1, a3, cos_ij)
               cos_ij = DOT_PRODUCT(a2, a3)
               ncons = ncons + 1
               cons_rows(ncons, :) = angle_constraint_row(a2, a3, cos_ij)
               has_non_trivial_cons = .TRUE.
            END IF

            CALL append_axis_constraint_rows(cell_env%constraint_id, cons_rows, ncons)
            IF (ncons > 0) has_non_trivial_cons = .TRUE.

            IF (cell_env%keep_volume) THEN
               ncons = ncons + 1
               cons_rows(ncons, 1:3) = 1.0_dp
               has_non_trivial_cons = .TRUE.
            END IF

            IF (has_non_trivial_cons .AND. nstrain > 0) THEN
               CALL intersect_strain_subspace(basis_vecs, nstrain, cons_rows(1:ncons, 1:6), ncons)
            END IF
         END IF
      CASE DEFAULT
         CPABORT("Unsupported TRIC CELL_MODE.")
      END SELECT

      ! Also apply KEEP_VOLUME if requested together with an explicit CELL_MODE
      IF (cell_mode /= tric_cell_auto .AND. cell_env%keep_volume .AND. nstrain > 0) THEN
         cons_rows = 0.0_dp
         cons_rows(1, 1:3) = 1.0_dp
         CALL intersect_strain_subspace(basis_vecs, nstrain, cons_rows(1:1, 1:6), 1)
      END IF

      ALLOCATE (strain_basis(3, 3, nstrain))
      DO i = 1, nstrain
         e_mat = strain_vec_to_mat(basis_vecs(1:6, i))
         strain_basis(:, :, i) = e_mat(:, :)
      END DO

   END SUBROUTINE tric_build_strain_basis

! **************************************************************************************************
!> \brief Right-handed QR canonicalization H_in = Q * H_canon with H_canon upper-triangular.
!> \param hmat_in ...
!> \param hmat_canon ...
!> \param q_rot ...
! **************************************************************************************************
   SUBROUTINE tric_canonicalize_cell(hmat_in, hmat_canon, q_rot)
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: hmat_in
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(OUT)        :: hmat_canon, q_rot

      REAL(KIND=dp), PARAMETER                           :: tol = 1.0E-14_dp

      REAL(KIND=dp)                                      :: n1, n2
      REAL(KIND=dp), DIMENSION(3)                        :: q1, q2, q3, u2

      ! Fast path when already canonical upper-triangular with positive diagonal
      IF (MAX(ABS(hmat_in(2, 1)), ABS(hmat_in(3, 1)), ABS(hmat_in(3, 2))) <= tol .AND. &
          hmat_in(1, 1) > 0.0_dp .AND. hmat_in(2, 2) > 0.0_dp .AND. hmat_in(3, 3) > 0.0_dp) THEN
         q_rot = identity_3x3()
         hmat_canon = hmat_in
         hmat_canon(2, 1) = 0.0_dp
         hmat_canon(3, 1) = 0.0_dp
         hmat_canon(3, 2) = 0.0_dp
         RETURN
      END IF

      n1 = SQRT(SUM(hmat_in(1:3, 1)**2))
      IF (n1 <= tol) CPABORT("Degenerate first lattice vector in TRIC cell canonicalization.")
      q1 = hmat_in(1:3, 1)/n1

      u2 = hmat_in(1:3, 2) - DOT_PRODUCT(q1, hmat_in(1:3, 2))*q1
      n2 = SQRT(SUM(u2**2))
      IF (n2 <= tol) CPABORT("Degenerate second lattice vector in TRIC cell canonicalization.")
      q2 = u2/n2

      q3(1) = q1(2)*q2(3) - q1(3)*q2(2)
      q3(2) = q1(3)*q2(1) - q1(1)*q2(3)
      q3(3) = q1(1)*q2(2) - q1(2)*q2(1)

      q_rot(1:3, 1) = q1
      q_rot(1:3, 2) = q2
      q_rot(1:3, 3) = q3

      hmat_canon = MATMUL(TRANSPOSE(q_rot), hmat_in)
      hmat_canon(2, 1) = 0.0_dp
      hmat_canon(3, 1) = 0.0_dp
      hmat_canon(3, 2) = 0.0_dp

   END SUBROUTINE tric_canonicalize_cell

! **************************************************************************************************
!> \brief Encodes canonical trial (xyz, hmat) into CP2K CELL_OPT reference-cell vector x_trial.
!> \param xyz_canon ...
!> \param hmat_canon ...
!> \param h_ref ...
!> \param x_trial ...
! **************************************************************************************************
   SUBROUTINE tric_pack_cell_trial_x(xyz_canon, hmat_canon, h_ref, x_trial)
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: xyz_canon
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: hmat_canon, h_ref
      REAL(KIND=dp), DIMENSION(:), INTENT(OUT)           :: x_trial

      INTEGER                                            :: i, iatom, idg, j, natom
      REAL(KIND=dp), DIMENSION(3)                        :: r_ref, s
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_inv_canon

      natom = SIZE(xyz_canon, 2)
      CPASSERT(SIZE(x_trial) == 3*natom + 6)

      h_inv_canon = inv_3x3(hmat_canon)
      idg = 1
      DO iatom = 1, natom
         s = MATMUL(h_inv_canon, xyz_canon(1:3, iatom))
         r_ref = MATMUL(h_ref, s)
         x_trial(idg:idg + 2) = r_ref(1:3)
         idg = idg + 3
      END DO

      idg = 3*natom
      DO i = 1, 3
         DO j = 1, i
            idg = idg + 1
            x_trial(idg) = hmat_canon(j, i)
         END DO
      END DO

   END SUBROUTINE tric_pack_cell_trial_x

! **************************************************************************************************
!> \brief Computes CELL_OPT enthalpy objective and exact strain_gradient along strain_basis.
!> \param etot ...
!> \param av_ptens ...
!> \param cell ...
!> \param cell_env ...
!> \param q_rot ...
!> \param strain_basis ...
!> \param nstrain ...
!> \param energy_obj ...
!> \param strain_grad ...
! **************************************************************************************************
   SUBROUTINE tric_compute_cell_objective_and_strain_grad(etot, av_ptens, cell, cell_env, q_rot, &
                                                          strain_basis, nstrain, energy_obj, &
                                                          strain_grad)
      REAL(KIND=dp), INTENT(IN)                          :: etot
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: av_ptens
      TYPE(cell_type), POINTER                           :: cell
      TYPE(cell_opt_env_type), POINTER                   :: cell_env
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: q_rot
      REAL(KIND=dp), DIMENSION(:, :, :), INTENT(IN)      :: strain_basis
      INTEGER, INTENT(IN)                                :: nstrain
      REAL(KIND=dp), INTENT(OUT)                         :: energy_obj
      REAL(KIND=dp), DIMENSION(:), INTENT(OUT)           :: strain_grad

      INTEGER                                            :: i, k
      REAL(KIND=dp)                                      :: aniso_work, vol
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_mtrx_ht, m_cp2k, m_tric, ptens_eff

      vol = cell%deth
      h_mtrx_ht = MATMUL(cell%hmat, MATMUL(cell_env%mtrx, TRANSPOSE(cell%hmat)))
      aniso_work = 0.5_dp*(h_mtrx_ht(1, 1) + h_mtrx_ht(2, 2) + h_mtrx_ht(3, 3))
      energy_obj = etot + cell_env%pres_ext*vol + aniso_work

      IF (nstrain <= 0) RETURN

      ptens_eff = av_ptens
      DO i = 1, 3
         ptens_eff(i, i) = ptens_eff(i, i) - cell_env%pres_ext
      END DO

      ! M_cp2k = -V*(P_int - P_ext*I) + sym(H * mtrx * H^T)
      m_cp2k = -vol*ptens_eff + 0.5_dp*(h_mtrx_ht + TRANSPOSE(h_mtrx_ht))
      m_tric = MATMUL(q_rot, MATMUL(m_cp2k, TRANSPOSE(q_rot)))

      DO k = 1, nstrain
         strain_grad(k) = SUM(m_tric(:, :)*strain_basis(:, :, k))
      END DO

   END SUBROUTINE tric_compute_cell_objective_and_strain_grad

! **************************************************************************************************
!> \brief Uses native convergence criteria to mark the last step before I/O.
!> \param gopt_env ...
!> \param gopt_param ...
!> \param ndf ...
!> \param dr ...
!> \param g ...
!> \param conv ...
! **************************************************************************************************
   SUBROUTINE tric_check_converg_silent(gopt_env, gopt_param, ndf, dr, g, conv)
      TYPE(gopt_f_type), POINTER                         :: gopt_env
      TYPE(gopt_param_type), POINTER                     :: gopt_param
      INTEGER, INTENT(IN)                                :: ndf
      REAL(KIND=dp), DIMENSION(ndf), INTENT(IN)          :: dr, g
      LOGICAL, INTENT(OUT)                               :: conv

      CHARACTER(LEN=default_string_length), PARAMETER    :: stress_unit = ""
      REAL(KIND=dp)                                      :: pres_diff

      IF (gopt_env%type_id == default_cell_method_id) THEN
         IF (gopt_env%cell_env%constraint_id == fix_none) THEN
            pres_diff = gopt_env%cell_env%pres_int - gopt_env%cell_env%pres_ext
         ELSE
            pres_diff = gopt_env%cell_env%pres_constr - gopt_env%cell_env%pres_ext
         END IF
         CALL check_converg(ndf, dr, g, 0, conv, gopt_param, 0_int_8, stress_unit, &
                            pres_diff, gopt_env%cell_env%pres_tol)
      ELSE
         CALL check_converg(ndf, dr, g, 0, conv, gopt_param, 0_int_8, stress_unit)
      END IF

   END SUBROUTINE tric_check_converg_silent

! **************************************************************************************************
!> \brief Restores CP2K coordinates, cell, forces, and pressures to the last accepted TRIC state.
! **************************************************************************************************
   SUBROUTINE tric_restore_accepted_geometry(gopt_env, cell, subsys, is_cell_opt, natom, &
                                             x0, x_acc, g_acc, grad_cart_acc, &
                                             pres_int_acc, pres_constr_acc)
      TYPE(gopt_f_type), POINTER                         :: gopt_env
      TYPE(cell_type), POINTER                           :: cell
      TYPE(cp_subsys_type), POINTER                      :: subsys
      LOGICAL, INTENT(IN)                                :: is_cell_opt
      INTEGER, INTENT(IN)                                :: natom
      REAL(KIND=dp), DIMENSION(:), POINTER               :: x0, x_acc, g_acc
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: grad_cart_acc
      REAL(KIND=dp), INTENT(IN)                          :: pres_int_acc, pres_constr_acc

      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: grad_1d

      x0(:) = x_acc(:)
      IF (is_cell_opt) THEN
         CALL apply_cell_change(gopt_env, cell, x_acc, update_forces=.FALSE.)
         ALLOCATE (grad_1d(3*natom))
         grad_1d(:) = RESHAPE(grad_cart_acc, [3*natom])
         CALL unpack_subsys_particles(subsys=subsys, f=grad_1d, fscale=-1.0_dp)
         DEALLOCATE (grad_1d)
         gopt_env%cell_env%pres_int = pres_int_acc
         gopt_env%cell_env%pres_constr = pres_constr_acc
      ELSE
         CALL unpack_subsys_particles(subsys=subsys, r=x_acc)
         CALL unpack_subsys_particles(subsys=subsys, f=g_acc, fscale=-1.0_dp)
      END IF

   END SUBROUTINE tric_restore_accepted_geometry

! **************************************************************************************************
!> \brief Helper to extract evaluated Cartesian coordinates, cell, gradient, and stress tensor.
! **************************************************************************************************
   SUBROUTINE extract_evaluated_state(force_env, gopt_env, is_cell_opt, para_env, &
                                      xyz_eval, hmat_eval, grad_cart_eval, av_ptens)
      TYPE(force_env_type), POINTER                      :: force_env
      TYPE(gopt_f_type), POINTER                         :: gopt_env
      LOGICAL, INTENT(IN)                                :: is_cell_opt
      TYPE(mp_para_env_type), POINTER                    :: para_env
      REAL(KIND=dp), DIMENSION(:, :), INTENT(OUT)        :: xyz_eval, grad_cart_eval
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(OUT)        :: hmat_eval, av_ptens

      INTEGER                                            :: i, natom
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: grad_1d
      TYPE(cell_type), POINTER                           :: cell
      TYPE(cp_subsys_type), POINTER                      :: subsys
      TYPE(particle_list_type), POINTER                  :: particles
      TYPE(virial_type), POINTER                         :: virial
      TYPE(virial_type)                                  :: virial_avg

      NULLIFY (cell, particles, subsys, virial)
      CALL force_env_get(force_env=force_env, subsys=subsys, cell=cell)
      CALL cp_subsys_get(subsys=subsys, particles=particles, virial=virial)

      natom = particles%n_els
      DO i = 1, natom
         xyz_eval(1:3, i) = particles%els(i)%r(1:3)
      END DO
      hmat_eval = cell%hmat

      ALLOCATE (grad_1d(3*natom))
      CALL pack_subsys_particles(subsys=subsys, f=grad_1d, fscale=-1.0_dp)
      IF (gopt_env%spgr%keep_space_group) THEN
         CALL spgr_apply_rotations_force(gopt_env%spgr, grad_1d)
      END IF
      grad_cart_eval = RESHAPE(grad_1d, [3, natom])
      DEALLOCATE (grad_1d)

      av_ptens = 0.0_dp
      IF (is_cell_opt) THEN
         virial_avg = virial
         CALL virial_update(virial_avg, subsys, para_env)
         av_ptens(:, :) = virial_avg%pv_total(:, :)/cell%deth
         IF (gopt_env%spgr%keep_space_group) THEN
            CALL spgr_apply_rotations_stress(gopt_env%spgr, cell, av_ptens)
         END IF
      END IF

   END SUBROUTINE extract_evaluated_state

! **************************************************************************************************
!> \brief Dispatches optional nullable buffers to tric_create_f cleanly.
! **************************************************************************************************
   FUNCTION tric_create_dispatch(opts, z, xyz, hmat, pbc, cluster_ids, fixed_cart, has_fixed_cart, &
                                 fixed_frac, has_fixed_frac, strain_basis, nstrain, &
                                 pair_elements, pair_cutoffs, npair, handle) RESULT(status)
      TYPE(tric_options_c), INTENT(IN)                   :: opts
      INTEGER, DIMENSION(:), INTENT(IN)                  :: z, cluster_ids
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: xyz
      REAL(KIND=dp), DIMENSION(3, 3), INTENT(IN)         :: hmat
      INTEGER, DIMENSION(3), INTENT(IN)                  :: pbc
      INTEGER, DIMENSION(:, :), INTENT(IN)               :: fixed_cart, fixed_frac, pair_elements
      LOGICAL, INTENT(IN)                                :: has_fixed_cart, has_fixed_frac
      REAL(KIND=dp), DIMENSION(:, :, :), INTENT(IN)      :: strain_basis
      INTEGER, INTENT(IN)                                :: nstrain, npair
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: pair_cutoffs
      TYPE(C_PTR), INTENT(OUT)                           :: handle
      INTEGER(KIND=C_INT)                                :: status

      INTEGER, ALLOCATABLE, DIMENSION(:, :)              :: empty_2d
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: empty_1d
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: empty_3d

      ALLOCATE (empty_2d(0, 0), empty_1d(0), empty_3d(3, 3, 0))

      IF (has_fixed_cart .AND. has_fixed_frac) THEN
         IF (nstrain > 0 .AND. npair > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_cartesian=fixed_cart, fixed_fractional=fixed_frac, &
                                   strain_basis=strain_basis, pair_elements=pair_elements, &
                                   pair_cutoffs=pair_cutoffs)
         ELSE IF (nstrain > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_cartesian=fixed_cart, fixed_fractional=fixed_frac, &
                                   strain_basis=strain_basis)
         ELSE IF (npair > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_cartesian=fixed_cart, fixed_fractional=fixed_frac, &
                                   pair_elements=pair_elements, pair_cutoffs=pair_cutoffs)
         ELSE
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_cartesian=fixed_cart, fixed_fractional=fixed_frac)
         END IF
      ELSE IF (has_fixed_cart) THEN
         IF (nstrain > 0 .AND. npair > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_cartesian=fixed_cart, strain_basis=strain_basis, &
                                   pair_elements=pair_elements, pair_cutoffs=pair_cutoffs)
         ELSE IF (nstrain > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_cartesian=fixed_cart, strain_basis=strain_basis)
         ELSE IF (npair > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_cartesian=fixed_cart, pair_elements=pair_elements, &
                                   pair_cutoffs=pair_cutoffs)
         ELSE
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_cartesian=fixed_cart)
         END IF
      ELSE IF (has_fixed_frac) THEN
         IF (nstrain > 0 .AND. npair > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_fractional=fixed_frac, strain_basis=strain_basis, &
                                   pair_elements=pair_elements, pair_cutoffs=pair_cutoffs)
         ELSE IF (nstrain > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_fractional=fixed_frac, strain_basis=strain_basis)
         ELSE IF (npair > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_fractional=fixed_frac, pair_elements=pair_elements, &
                                   pair_cutoffs=pair_cutoffs)
         ELSE
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   fixed_fractional=fixed_frac)
         END IF
      ELSE
         IF (nstrain > 0 .AND. npair > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   strain_basis=strain_basis, pair_elements=pair_elements, &
                                   pair_cutoffs=pair_cutoffs)
         ELSE IF (nstrain > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   strain_basis=strain_basis)
         ELSE IF (npair > 0) THEN
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids, &
                                   pair_elements=pair_elements, pair_cutoffs=pair_cutoffs)
         ELSE
            status = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids)
         END IF
      END IF

      DEALLOCATE (empty_2d, empty_1d, empty_3d)

   END FUNCTION tric_create_dispatch

! **************************************************************************************************
!> \brief Broadcasts tric_observe status, acceptance, and displacement norms across para_env.
! **************************************************************************************************
   SUBROUTINE bcast_observe_result(para_env, status_c, accepted, max_dr, rms_dr)
      TYPE(mp_para_env_type), POINTER                    :: para_env
      INTEGER(KIND=C_INT), INTENT(INOUT)                 :: status_c
      LOGICAL, INTENT(INOUT)                             :: accepted
      REAL(KIND=dp), INTENT(INOUT)                       :: max_dr, rms_dr

      INTEGER                                            :: acc_int
      REAL(KIND=dp), DIMENSION(2)                        :: dr_pair

      acc_int = MERGE(1, 0, accepted)
      dr_pair = [max_dr, rms_dr]
      CALL para_env%bcast(status_c, para_env%source)
      CALL para_env%bcast(acc_int, para_env%source)
      CALL para_env%bcast(dr_pair, para_env%source)
      accepted = (acc_int /= 0)
      max_dr = dr_pair(1)
      rms_dr = dr_pair(2)
   END SUBROUTINE bcast_observe_result

! **************************************************************************************************
!> \brief Parses an element symbol or atomic number string into Z.
! **************************************************************************************************
   FUNCTION parse_element_number(token) RESULT(z)
      CHARACTER(LEN=*), INTENT(IN)                       :: token
      INTEGER                                            :: z

      INTEGER                                            :: ios

      z = 0
      READ (token, *, IOSTAT=ios) z
      IF (ios /= 0) THEN
         CALL get_ptable_info(TRIM(ADJUSTL(token)), number=z)
      END IF
      IF (z < 1) THEN
         CALL cp_abort(__LOCATION__, "Invalid element specification in TRIC &PAIR_CUTOFF: "// &
                       TRIM(ADJUSTL(token)))
      END IF
   END FUNCTION parse_element_number

! **************************************************************************************************
!> \brief Builds clean axis-aligned strain basis for CONSTRAINT and orthorhombic KEEP_ANGLES.
! **************************************************************************************************
   SUBROUTINE build_axis_constrained_basis(constraint_id, keep_angles, basis_vecs, nstrain)
      INTEGER, INTENT(IN)                                :: constraint_id
      LOGICAL, INTENT(IN)                                :: keep_angles
      REAL(KIND=dp), DIMENSION(6, 6), INTENT(OUT)        :: basis_vecs
      INTEGER, INTENT(OUT)                               :: nstrain

      INTEGER                                            :: k
      LOGICAL, DIMENSION(6)                              :: active

      active = .TRUE.
      IF (keep_angles) active(4:6) = .FALSE.

      SELECT CASE (constraint_id)
      CASE (fix_x)
         active([1, 4, 5]) = .FALSE.
      CASE (fix_y)
         active([2, 4, 6]) = .FALSE.
      CASE (fix_z)
         active([3, 5, 6]) = .FALSE.
      CASE (fix_xy)
         active([1, 2, 4, 5, 6]) = .FALSE.
      CASE (fix_xz)
         active([1, 3, 4, 5, 6]) = .FALSE.
      CASE (fix_yz)
         active([2, 3, 4, 5, 6]) = .FALSE.
      CASE (fix_none)
         ! All active
      END SELECT

      basis_vecs = 0.0_dp
      nstrain = 0
      DO k = 1, 6
         IF (active(k)) THEN
            nstrain = nstrain + 1
            basis_vecs(k, nstrain) = 1.0_dp
         END IF
      END DO
   END SUBROUTINE build_axis_constrained_basis

! **************************************************************************************************
!> \brief Appends linear constraint rows for CP2K CELL_OPT CONSTRAINT enum.
! **************************************************************************************************
   SUBROUTINE append_axis_constraint_rows(constraint_id, cons_rows, ncons)
      INTEGER, INTENT(IN)                                :: constraint_id
      REAL(KIND=dp), DIMENSION(:, :), INTENT(INOUT)      :: cons_rows
      INTEGER, INTENT(INOUT)                             :: ncons

      SELECT CASE (constraint_id)
      CASE (fix_x)
         ncons = ncons + 1; cons_rows(ncons, 1) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 4) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 5) = 1.0_dp
      CASE (fix_y)
         ncons = ncons + 1; cons_rows(ncons, 2) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 4) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 6) = 1.0_dp
      CASE (fix_z)
         ncons = ncons + 1; cons_rows(ncons, 3) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 5) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 6) = 1.0_dp
      CASE (fix_xy)
         ncons = ncons + 1; cons_rows(ncons, 1) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 2) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 4) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 5) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 6) = 1.0_dp
      CASE (fix_xz)
         ncons = ncons + 1; cons_rows(ncons, 1) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 3) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 4) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 5) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 6) = 1.0_dp
      CASE (fix_yz)
         ncons = ncons + 1; cons_rows(ncons, 2) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 3) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 4) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 5) = 1.0_dp
         ncons = ncons + 1; cons_rows(ncons, 6) = 1.0_dp
      CASE (fix_none)
         ! Nothing to append
      END SELECT
   END SUBROUTINE append_axis_constraint_rows

! **************************************************************************************************
!> \brief Linearized constant-angle constraint row on [exx, eyy, ezz, exy, exz, eyz].
! **************************************************************************************************
   PURE FUNCTION angle_constraint_row(u, v, cos_uv) RESULT(row)
      REAL(KIND=dp), DIMENSION(3), INTENT(IN)            :: u, v
      REAL(KIND=dp), INTENT(IN)                          :: cos_uv
      REAL(KIND=dp), DIMENSION(6)                        :: row

      ! 2 * u^T E v - cos_uv * (u^T E u + v^T E v) = 0
      row(1) = 2.0_dp*u(1)*v(1) - cos_uv*(u(1)*u(1) + v(1)*v(1))
      row(2) = 2.0_dp*u(2)*v(2) - cos_uv*(u(2)*u(2) + v(2)*v(2))
      row(3) = 2.0_dp*u(3)*v(3) - cos_uv*(u(3)*u(3) + v(3)*v(3))
      row(4) = 2.0_dp*(u(1)*v(2) + u(2)*v(1)) - 2.0_dp*cos_uv*(u(1)*u(2) + v(1)*v(2))
      row(5) = 2.0_dp*(u(1)*v(3) + u(3)*v(1)) - 2.0_dp*cos_uv*(u(1)*u(3) + v(1)*v(3))
      row(6) = 2.0_dp*(u(2)*v(3) + u(3)*v(2)) - 2.0_dp*cos_uv*(u(2)*u(3) + v(2)*v(3))
   END FUNCTION angle_constraint_row

! **************************************************************************************************
!> \brief Intersects basis_vecs(:,1:nstrain) with nullspace of cons_rows(1:ncons,1:6).
! **************************************************************************************************
   SUBROUTINE intersect_strain_subspace(basis_vecs, nstrain, cons_rows, ncons)
      REAL(KIND=dp), DIMENSION(6, 6), INTENT(INOUT)      :: basis_vecs
      INTEGER, INTENT(INOUT)                             :: nstrain
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: cons_rows
      INTEGER, INTENT(IN)                                :: ncons

      INTEGER                                            :: i, new_n
      REAL(KIND=dp)                                      :: norm_v, thresh
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: evals
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: a_mat, ata, evecs
      REAL(KIND=dp), DIMENSION(6, 6)                     :: new_basis

      IF (nstrain <= 0 .OR. ncons <= 0) RETURN

      ALLOCATE (a_mat(ncons, nstrain), ata(nstrain, nstrain), evals(nstrain), evecs(nstrain, nstrain))
      a_mat = MATMUL(cons_rows(1:ncons, 1:6), basis_vecs(1:6, 1:nstrain))
      ata = MATMUL(TRANSPOSE(a_mat), a_mat)
      CALL jacobi(ata, evals, evecs)

      thresh = 1.0E-12_dp*MAX(1.0_dp, MAXVAL(ABS(evals)))
      new_basis = 0.0_dp
      new_n = 0
      DO i = 1, nstrain
         IF (ABS(evals(i)) <= thresh) THEN
            new_n = new_n + 1
            new_basis(1:6, new_n) = MATMUL(basis_vecs(1:6, 1:nstrain), evecs(1:nstrain, i))
            norm_v = SQRT(SUM(new_basis(1:6, new_n)**2))
            IF (norm_v > 1.0E-14_dp) THEN
               new_basis(1:6, new_n) = new_basis(1:6, new_n)/norm_v
               WHERE (ABS(new_basis(1:6, new_n)) < 1.0E-14_dp) new_basis(1:6, new_n) = 0.0_dp
            ELSE
               new_n = new_n - 1
            END IF
         END IF
      END DO

      basis_vecs = new_basis
      nstrain = new_n
      DEALLOCATE (a_mat, ata, evals, evecs)
   END SUBROUTINE intersect_strain_subspace

! **************************************************************************************************
!> \brief Converts 6-component symmetric strain vector [xx,yy,zz,xy,xz,yz] to 3x3 matrix.
! **************************************************************************************************
   PURE FUNCTION strain_vec_to_mat(v) RESULT(mat)
      REAL(KIND=dp), DIMENSION(6), INTENT(IN)            :: v
      REAL(KIND=dp), DIMENSION(3, 3)                     :: mat

      mat(1, 1) = v(1)
      mat(2, 2) = v(2)
      mat(3, 3) = v(3)
      mat(1, 2) = v(4)
      mat(2, 1) = v(4)
      mat(1, 3) = v(5)
      mat(3, 1) = v(5)
      mat(2, 3) = v(6)
      mat(3, 2) = v(6)
   END FUNCTION strain_vec_to_mat

! **************************************************************************************************
!> \brief Returns the 3x3 identity matrix.
! **************************************************************************************************
   PURE FUNCTION identity_3x3() RESULT(eye)
      REAL(KIND=dp), DIMENSION(3, 3)                     :: eye

      eye = 0.0_dp
      eye(1, 1) = 1.0_dp
      eye(2, 2) = 1.0_dp
      eye(3, 3) = 1.0_dp
   END FUNCTION identity_3x3

! **************************************************************************************************
!> \brief Formats CELL_OPT constraint ID for write_final_structure.
! **************************************************************************************************
   PURE FUNCTION constraint_id_label(constraint_id) RESULT(label)
      INTEGER, INTENT(IN)                                :: constraint_id
      CHARACTER(LEN=4)                                   :: label

      SELECT CASE (constraint_id)
      CASE (fix_x)
         label = "   X"
      CASE (fix_y)
         label = "   Y"
      CASE (fix_z)
         label = "   Z"
      CASE (fix_xy)
         label = "  XY"
      CASE (fix_xz)
         label = "  XZ"
      CASE (fix_yz)
         label = "  YZ"
      CASE DEFAULT
         label = "NONE"
      END SELECT
   END FUNCTION constraint_id_label

END MODULE tric_optimizer
