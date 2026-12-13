!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Unit tests for Fortran TRIC integration: schema, &CLUSTER validation, CELL_OPT mapping,
!>        strain basis/gradient finite-difference check, and ISO_C_BINDING ABI roundtrip.
! **************************************************************************************************
PROGRAM tric_unittest
   USE ISO_C_BINDING,                   ONLY: C_INT,&
                                              C_NULL_PTR,&
                                              C_PTR
   USE cell_methods,                    ONLY: cell_create,&
                                              init_cell
   USE cell_opt_types,                  ONLY: cell_opt_env_type
   USE cell_types,                      ONLY: cell_release,&
                                              cell_sym_cubic,&
                                              cell_sym_hexagonal_gamma_120,&
                                              cell_sym_orthorhombic,&
                                              cell_sym_tetragonal_ab,&
                                              cell_sym_triclinic,&
                                              cell_type
   USE cp_control_types,                ONLY: dft_control_type
   USE cp_log_handling,                 ONLY: cp_get_default_logger,&
                                              cp_logger_type
   USE cp_output_handling,              ONLY: cp_add_iter_level,&
                                              cp_iterate,&
                                              cp_rm_iter_level
   USE cp_parser_types,                 ONLY: cp_parser_type,&
                                              parser_create,&
                                              parser_release
   USE cp_units,                        ONLY: cp_unit_set_create,&
                                              cp_unit_set_release,&
                                              cp_unit_set_type
   USE f77_interface,                   ONLY: create_force_env,&
                                              default_para_env,&
                                              destroy_force_env,&
                                              f_env_add_defaults,&
                                              f_env_rm_defaults,&
                                              f_env_type,&
                                              finalize_cp2k,&
                                              init_cp2k
   USE force_env_methods,               ONLY: force_env_calc_energy_force
   USE force_env_types,                 ONLY: force_env_get,&
                                              force_env_type
   USE gopt_f_methods,                  ONLY: apply_cell_change,&
                                              gopt_f_create_x0
   USE gopt_f_types,                    ONLY: gopt_f_create,&
                                              gopt_f_release,&
                                              gopt_f_type
   USE gopt_param_types,                ONLY: gopt_param_read,&
                                              gopt_param_type
   USE input_constants,                 ONLY: &
        default_bfgs_method_id, default_cell_method_id, default_tric_method_id, fix_none, fix_xy, &
        fix_z, tric_cell_auto, tric_cell_in_plane_iso, tric_cell_orthorhombic, tric_cell_z_only
   USE input_cp2k,                      ONLY: create_cp2k_root_section
   USE input_parsing,                   ONLY: section_vals_parse
   USE input_section_types,             ONLY: section_release,&
                                              section_type,&
                                              section_vals_create,&
                                              section_vals_get_subs_vals,&
                                              section_vals_release,&
                                              section_vals_type,&
                                              section_vals_val_get,&
                                              section_vals_val_set
   USE kinds,                           ONLY: default_path_length,&
                                              default_string_length,&
                                              dp
   USE mathlib,                         ONLY: det_3x3,&
                                              inv_3x3
   USE message_passing,                 ONLY: mp_para_env_type
   USE particle_types,                  ONLY: particle_type
   USE pw_env_types,                    ONLY: pw_env_type
   USE pw_types,                        ONLY: pw_r3d_rs_type
   USE qs_cdft_types,                   ONLY: cdft_control_type
   USE qs_environment_types,            ONLY: get_qs_env,&
                                              qs_environment_type
   USE qs_mo_types,                     ONLY: mo_set_type
   USE qs_rho_types,                    ONLY: qs_rho_get,&
                                              qs_rho_type
   USE qs_scf_types,                    ONLY: qs_scf_env_type
   USE qs_tric_state,                   ONLY: qs_tric_state_get_stats,&
                                              qs_tric_state_init,&
                                              qs_tric_state_release,&
                                              qs_tric_state_resolve,&
                                              qs_tric_state_type,&
                                              qs_tric_state_write_outputs
   USE scf_control_types,               ONLY: scf_control_type
   USE tric_interface,                  ONLY: TRIC_STATUS_OK,&
                                              tric_create_f,&
                                              tric_destroy_f,&
                                              tric_is_available,&
                                              tric_observe_f,&
                                              tric_options_c,&
                                              tric_propose_f
   USE tric_optimizer,                  ONLY: tric_build_strain_basis,&
                                              tric_canonicalize_cell,&
                                              tric_compute_cell_objective_and_strain_grad,&
                                              tric_pack_cell_trial_x,&
                                              tric_parse_cluster_ids_checked
#include "../base/base_uses.f90"

   IMPLICIT NONE

   CHARACTER(LEN=default_path_length) :: data_dir
   INTEGER                            :: env_len, env_stat, ierr
   LOGICAL                            :: has_basis, has_pot
   TYPE(mp_para_env_type), POINTER    :: para_env

   CALL init_cp2k(.TRUE., ierr)
   IF (ierr /= 0) CPABORT("init_cp2k failed in tric_unittest.")
   para_env => default_para_env

   IF (para_env%is_source()) THEN
      WRITE (*, '(A)') "Running tric_unittest..."
   END IF

   CALL test_schema_registration_and_cluster_validation(para_env)
   CALL test_cell_canonicalization_and_packing()
   CALL test_strain_basis_modes_and_constraints()
   CALL test_cell_enthalpy_and_strain_gradient_fd()
   IF (tric_is_available()) THEN
      CALL test_libtric_abi_roundtrip(para_env)
   END IF

   data_dir = ""
   CALL GET_ENVIRONMENT_VARIABLE("CP2K_DATA_DIR", data_dir, LENGTH=env_len, STATUS=env_stat)
   has_basis = .FALSE.
   has_pot = .FALSE.
   IF (env_stat == 0 .AND. env_len > 0) THEN
      INQUIRE (FILE=TRIM(data_dir)//"/BASIS_MOLOPT", EXIST=has_basis)
      INQUIRE (FILE=TRIM(data_dir)//"/GTH_POTENTIALS", EXIST=has_pot)
   END IF
   IF (has_basis .AND. has_pot) THEN
      CALL test_qs_cell_opt_changed_fft_rollback(para_env, TRIM(data_dir), use_cell_ref=.FALSE.)
      CALL test_qs_cell_opt_changed_fft_rollback(para_env, TRIM(data_dir), use_cell_ref=.TRUE.)
      CALL test_qs_cdft_rollback_equivalence(para_env, TRIM(data_dir), "HIRSHFELD", &
                                             test_jac_restart=.FALSE.)
      CALL test_qs_cdft_rollback_equivalence(para_env, TRIM(data_dir), "BECKE", &
                                             test_jac_restart=.FALSE.)
      CALL test_qs_cdft_rollback_equivalence(para_env, TRIM(data_dir), "HIRSHFELD", &
                                             test_jac_restart=.TRUE.)
   END IF

   IF (para_env%is_source()) THEN
      WRITE (*, '(A)') "tric_unittest: ALL PASSED"
   END IF

   CALL finalize_cp2k(.TRUE., ierr)
   IF (ierr /= 0) CPABORT("finalize_cp2k failed in tric_unittest.")

CONTAINS

! **************************************************************************************************
!> \brief Parse an inline CP2K input snippet into root section_vals.
! **************************************************************************************************
   SUBROUTINE parse_input_text(para_env, root_section, text, root_vals)
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(section_type), POINTER                        :: root_section
      CHARACTER(LEN=*), INTENT(IN)                       :: text
      TYPE(section_vals_type), POINTER                   :: root_vals

      CHARACTER(LEN=default_string_length)               :: fname
      INTEGER                                            :: unit_nr
      TYPE(cp_parser_type)                               :: parser
      TYPE(cp_unit_set_type)                             :: default_units

      fname = "tric_unittest_tmp.inp"
      IF (para_env%is_source()) THEN
         OPEN (NEWUNIT=unit_nr, FILE=TRIM(fname), STATUS="REPLACE", ACTION="WRITE")
         WRITE (unit_nr, '(A)') text
         CLOSE (unit_nr)
      END IF
      CALL para_env%sync()

      NULLIFY (root_vals)
      CALL section_vals_create(root_vals, root_section)
      CALL parser_create(parser, TRIM(fname), para_env=para_env)
      CALL cp_unit_set_create(default_units, "OUTPUT")
      CALL section_vals_parse(root_vals, parser, root_section=.FALSE., &
                              default_units=default_units)
      CALL cp_unit_set_release(default_units)
      CALL parser_release(parser)

      CALL para_env%sync()
      IF (para_env%is_source()) THEN
         OPEN (NEWUNIT=unit_nr, FILE=TRIM(fname), STATUS="OLD")
         CLOSE (unit_nr, STATUS="DELETE")
      END IF
      CALL para_env%sync()
   END SUBROUTINE parse_input_text

! **************************************************************************************************
!> \brief Tests GEO_OPT/CELL_OPT TRIC schema and all &CLUSTER valid/invalid cases.
! **************************************************************************************************
   SUBROUTINE test_schema_registration_and_cluster_validation(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      CHARACTER(LEN=default_string_length)               :: errmsg
      INTEGER                                            :: ierr, opt_id
      INTEGER, DIMENSION(6)                              :: ids_default, ids_explicit, ids_list, &
                                                            ids_list_rev
      TYPE(section_type), POINTER                        :: root_section
      TYPE(section_vals_type), POINTER                   :: root_vals, tric_sec

      NULLIFY (root_section, root_vals, tric_sec)
      CALL create_cp2k_root_section(root_section)

      ! 1. Default optimizer preserved as BFGS; omitted &CLUSTER -> all 0
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &GEO_OPT"//NEW_LINE('A')// &
                            "  &END GEO_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      CALL section_vals_val_get(root_vals, "MOTION%GEO_OPT%OPTIMIZER", i_val=opt_id)
      IF (opt_id /= default_bfgs_method_id) CPABORT("Default GEO_OPT OPTIMIZER must remain BFGS.")
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%GEO_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_default, ierr, errmsg)
      IF (ierr /= 0 .OR. ANY(ids_default /= 0)) CPABORT("Omitted &CLUSTER must default to all 0.")
      CALL section_vals_release(root_vals)

      ! 2. GEO_OPT OPTIMIZER TRIC + LIST ranges 2..3 and 5..6
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &GEO_OPT"//NEW_LINE('A')// &
                            "    OPTIMIZER TRIC"//NEW_LINE('A')// &
                            "    &TRIC"//NEW_LINE('A')// &
                            "      &CLUSTER"//NEW_LINE('A')// &
                            "        LIST 2..3"//NEW_LINE('A')// &
                            "        LIST 5..6"//NEW_LINE('A')// &
                            "      &END CLUSTER"//NEW_LINE('A')// &
                            "    &END TRIC"//NEW_LINE('A')// &
                            "  &END GEO_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      CALL section_vals_val_get(root_vals, "MOTION%GEO_OPT%OPTIMIZER", i_val=opt_id)
      IF (opt_id /= default_tric_method_id) CPABORT("GEO_OPT OPTIMIZER TRIC did not parse.")
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%GEO_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_list, ierr, errmsg)
      IF (ierr /= 0) CPABORT("Valid LIST cluster failed: "//TRIM(errmsg))
      IF (ANY(ids_list /= [0, 1, 1, 0, 2, 2])) CPABORT("LIST cluster mapping mismatch.")
      CALL section_vals_release(root_vals)

      ! 3. Reversed LIST order assigns sequential IDs starting at 1
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &CELL_OPT"//NEW_LINE('A')// &
                            "    OPTIMIZER TRIC"//NEW_LINE('A')// &
                            "    &TRIC"//NEW_LINE('A')// &
                            "      &CLUSTER"//NEW_LINE('A')// &
                            "        LIST 5..6"//NEW_LINE('A')// &
                            "        LIST 2..3"//NEW_LINE('A')// &
                            "      &END CLUSTER"//NEW_LINE('A')// &
                            "    &END TRIC"//NEW_LINE('A')// &
                            "  &END CELL_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      CALL section_vals_val_get(root_vals, "MOTION%CELL_OPT%OPTIMIZER", i_val=opt_id)
      IF (opt_id /= default_tric_method_id) CPABORT("CELL_OPT OPTIMIZER TRIC did not parse.")
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%CELL_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_list_rev, ierr, errmsg)
      IF (ierr /= 0) CPABORT("Valid reversed LIST cluster failed: "//TRIM(errmsg))
      IF (ANY(ids_list_rev /= [0, 2, 2, 0, 1, 1])) CPABORT("Reversed LIST order mapping mismatch.")
      CALL section_vals_release(root_vals)

      ! 4. Equivalent IDS mode
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &GEO_OPT"//NEW_LINE('A')// &
                            "    OPTIMIZER TRIC"//NEW_LINE('A')// &
                            "    &TRIC"//NEW_LINE('A')// &
                            "      &CLUSTER"//NEW_LINE('A')// &
                            "        IDS 0 1 1 0 2 2"//NEW_LINE('A')// &
                            "      &END CLUSTER"//NEW_LINE('A')// &
                            "    &END TRIC"//NEW_LINE('A')// &
                            "  &END GEO_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%GEO_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_explicit, ierr, errmsg)
      IF (ierr /= 0) CPABORT("Valid IDS cluster failed: "//TRIM(errmsg))
      IF (ANY(ids_explicit /= ids_list)) CPABORT("IDS and LIST equivalence failed.")
      CALL section_vals_release(root_vals)

      ! 5. Error: mixing LIST and IDS
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &GEO_OPT"//NEW_LINE('A')// &
                            "    &TRIC"//NEW_LINE('A')// &
                            "      &CLUSTER"//NEW_LINE('A')// &
                            "        LIST 1..2"//NEW_LINE('A')// &
                            "        IDS 1 1 0 0 0 0"//NEW_LINE('A')// &
                            "      &END CLUSTER"//NEW_LINE('A')// &
                            "    &END TRIC"//NEW_LINE('A')// &
                            "  &END GEO_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%GEO_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_explicit, ierr, errmsg)
      IF (ierr == 0) CPABORT("Mixing LIST and IDS must be rejected.")
      CALL section_vals_release(root_vals)

      ! 6. Error: empty &CLUSTER
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &GEO_OPT"//NEW_LINE('A')// &
                            "    &TRIC"//NEW_LINE('A')// &
                            "      &CLUSTER"//NEW_LINE('A')// &
                            "      &END CLUSTER"//NEW_LINE('A')// &
                            "    &END TRIC"//NEW_LINE('A')// &
                            "  &END GEO_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%GEO_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_explicit, ierr, errmsg)
      IF (ierr == 0) CPABORT("Empty &CLUSTER must be rejected.")
      CALL section_vals_release(root_vals)

      ! 7. Error: out-of-range LIST index
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &GEO_OPT"//NEW_LINE('A')// &
                            "    &TRIC"//NEW_LINE('A')// &
                            "      &CLUSTER"//NEW_LINE('A')// &
                            "        LIST 1 7"//NEW_LINE('A')// &
                            "      &END CLUSTER"//NEW_LINE('A')// &
                            "    &END TRIC"//NEW_LINE('A')// &
                            "  &END GEO_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%GEO_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_explicit, ierr, errmsg)
      IF (ierr == 0) CPABORT("Out-of-range LIST index must be rejected.")
      CALL section_vals_release(root_vals)

      ! 8. Error: cross-group conflict in LIST
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &GEO_OPT"//NEW_LINE('A')// &
                            "    &TRIC"//NEW_LINE('A')// &
                            "      &CLUSTER"//NEW_LINE('A')// &
                            "        LIST 1..3"//NEW_LINE('A')// &
                            "        LIST 3..5"//NEW_LINE('A')// &
                            "      &END CLUSTER"//NEW_LINE('A')// &
                            "    &END TRIC"//NEW_LINE('A')// &
                            "  &END GEO_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%GEO_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_explicit, ierr, errmsg)
      IF (ierr == 0) CPABORT("Cross-group LIST conflict must be rejected.")
      CALL section_vals_release(root_vals)

      ! 9. Error: IDS wrong length
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &GEO_OPT"//NEW_LINE('A')// &
                            "    &TRIC"//NEW_LINE('A')// &
                            "      &CLUSTER"//NEW_LINE('A')// &
                            "        IDS 0 1 1 0"//NEW_LINE('A')// &
                            "      &END CLUSTER"//NEW_LINE('A')// &
                            "    &END TRIC"//NEW_LINE('A')// &
                            "  &END GEO_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%GEO_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_explicit, ierr, errmsg)
      IF (ierr == 0) CPABORT("Wrong-length IDS must be rejected.")
      CALL section_vals_release(root_vals)

      ! 10. Error: negative IDS
      CALL parse_input_text(para_env, root_section, &
                            "&MOTION"//NEW_LINE('A')// &
                            "  &GEO_OPT"//NEW_LINE('A')// &
                            "    &TRIC"//NEW_LINE('A')// &
                            "      &CLUSTER"//NEW_LINE('A')// &
                            "        IDS 0 -1 1 0 2 2"//NEW_LINE('A')// &
                            "      &END CLUSTER"//NEW_LINE('A')// &
                            "    &END TRIC"//NEW_LINE('A')// &
                            "  &END GEO_OPT"//NEW_LINE('A')// &
                            "&END MOTION", root_vals)
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%GEO_OPT%TRIC")
      CALL tric_parse_cluster_ids_checked(tric_sec, 6, ids_explicit, ierr, errmsg)
      IF (ierr == 0) CPABORT("Negative IDS must be rejected.")
      CALL section_vals_release(root_vals)

      CALL section_release(root_section)
      IF (para_env%is_source()) WRITE (*, '(A)') "  [PASS] schema & &CLUSTER validation"
   END SUBROUTINE test_schema_registration_and_cluster_validation

! **************************************************************************************************
!> \brief Tests QR canonicalization and reference-cell packing roundtrip (no double scaling).
! **************************************************************************************************
   SUBROUTINE test_cell_canonicalization_and_packing()
      INTEGER                                            :: i, idg, j
      REAL(KIND=dp), DIMENSION(12)                       :: x_trial
      REAL(KIND=dp), DIMENSION(3)                        :: s
      REAL(KIND=dp), DIMENSION(3, 2)                     :: xyz_canon, xyz_out, xyz_trial
      REAL(KIND=dp), DIMENSION(3, 3)                     :: h_canon, h_in, h_rebuilt, h_ref, &
                                                            h_ref_inv, q_rot, qtq

      h_ref = RESHAPE([10.0_dp, 0.0_dp, 0.0_dp, &
                       1.5_dp, 9.5_dp, 0.0_dp, &
                       0.4_dp, -0.7_dp, 12.0_dp], [3, 3])
      ! Sheared non-upper-triangular cell
      h_in = RESHAPE([10.2_dp, 0.3_dp, -0.1_dp, &
                      1.8_dp, 9.6_dp, 0.2_dp, &
                      0.5_dp, -0.6_dp, 12.3_dp], [3, 3])

      CALL tric_canonicalize_cell(h_in, h_canon, q_rot)
      qtq = MATMUL(TRANSPOSE(q_rot), q_rot)
      IF (MAXVAL(ABS(qtq - RESHAPE([1.0_dp, 0.0_dp, 0.0_dp, &
                                    0.0_dp, 1.0_dp, 0.0_dp, &
                                    0.0_dp, 0.0_dp, 1.0_dp], [3, 3]))) > 1.0E-12_dp) THEN
         CPABORT("q_rot is not orthogonal.")
      END IF
      IF (ABS(det_3x3(q_rot) - 1.0_dp) > 1.0E-12_dp) CPABORT("det(q_rot) != +1.")
      IF (MAX(ABS(h_canon(2, 1)), ABS(h_canon(3, 1)), ABS(h_canon(3, 2))) > 1.0E-14_dp) THEN
         CPABORT("h_canon is not upper-triangular.")
      END IF
      IF (MAXVAL(ABS(MATMUL(q_rot, h_canon) - h_in)) > 1.0E-12_dp) THEN
         CPABORT("Q * H_canon != H_in.")
      END IF

      xyz_trial(:, 1) = [1.2_dp, 2.3_dp, 3.4_dp]
      xyz_trial(:, 2) = [5.1_dp, 4.2_dp, 7.8_dp]
      DO i = 1, 2
         xyz_canon(:, i) = MATMUL(TRANSPOSE(q_rot), xyz_trial(:, i))
      END DO

      CALL tric_pack_cell_trial_x(xyz_canon, h_canon, h_ref, x_trial)

      ! Simulate apply_cell_change(..., update_forces=.FALSE.)
      h_rebuilt = 0.0_dp
      idg = 6
      DO i = 1, 3
         DO j = 1, i
            idg = idg + 1
            h_rebuilt(j, i) = x_trial(idg)
         END DO
      END DO
      h_ref_inv = inv_3x3(h_ref)
      DO i = 1, 2
         s = MATMUL(h_ref_inv, x_trial(3*i - 2:3*i))
         xyz_out(:, i) = MATMUL(h_rebuilt, s)
      END DO

      IF (MAXVAL(ABS(h_rebuilt - h_canon)) > 1.0E-12_dp) CPABORT("Packed cell roundtrip mismatch.")
      IF (MAXVAL(ABS(xyz_out - xyz_canon)) > 1.0E-12_dp) &
         CPABORT("Packed coords roundtrip mismatch.")

      IF (para_env%is_source()) WRITE (*, '(A)') "  [PASS] CELL_OPT canonicalization & packing"
   END SUBROUTINE test_cell_canonicalization_and_packing

! **************************************************************************************************
!> \brief Tests strain basis generation across CP2K CELL_OPT constraints, symmetry, and KEEP_VOLUME.
! **************************************************************************************************
   SUBROUTINE test_strain_basis_modes_and_constraints()
      INTEGER                                            :: nstrain
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: sb
      REAL(KIND=dp), DIMENSION(3, 3)                     :: hmat
      TYPE(cell_opt_env_type), POINTER                   :: cell_env
      TYPE(cell_type), POINTER                           :: cell
      TYPE(section_type), POINTER                        :: root_section
      TYPE(section_vals_type), POINTER                   :: root_vals, tric_sec

      NULLIFY (cell, cell_env, root_section, root_vals, tric_sec)
      CALL create_cp2k_root_section(root_section)
      CALL section_vals_create(root_vals, root_section)
      tric_sec => section_vals_get_subs_vals(root_vals, "MOTION%CELL_OPT%TRIC")

      ALLOCATE (cell_env)
      hmat = RESHAPE([10.0_dp, 0.0_dp, 0.0_dp, &
                      0.0_dp, 10.0_dp, 0.0_dp, &
                      0.0_dp, 0.0_dp, 14.0_dp], [3, 3])
      CALL cell_create(cell, hmat=hmat)
      cell%symmetry_id = cell_sym_orthorhombic

      ! AUTO + fix_xy -> Z_ONLY (1 DOF)
      cell_env%constraint_id = fix_xy
      cell_env%keep_angles = .FALSE.
      cell_env%keep_symmetry = .FALSE.
      cell_env%keep_volume = .FALSE.
      CALL tric_build_strain_basis(cell, cell_env, tric_sec, sb, nstrain)
      IF (nstrain /= 1 .OR. ABS(sb(3, 3, 1) - 1.0_dp) > 1.0E-12_dp) THEN
         CPABORT("AUTO + CONSTRAINT XY must yield Z_ONLY strain basis.")
      END IF
      DEALLOCATE (sb)

      ! AUTO + fix_z (2D slab) -> 3 in-plane DOFs (xx, yy, xy)
      cell_env%constraint_id = fix_z
      CALL tric_build_strain_basis(cell, cell_env, tric_sec, sb, nstrain)
      IF (nstrain /= 3) CPABORT("AUTO + CONSTRAINT Z must yield 3 in-plane DOFs.")
      DEALLOCATE (sb)

      ! AUTO + KEEP_SYMMETRY (tetragonal_ab) -> 2 DOFs (xx=yy, zz)
      cell_env%constraint_id = fix_none
      cell_env%keep_symmetry = .TRUE.
      cell%symmetry_id = cell_sym_tetragonal_ab
      CALL tric_build_strain_basis(cell, cell_env, tric_sec, sb, nstrain)
      IF (nstrain /= 2) CPABORT("AUTO + tetragonal_ab must yield 2 DOFs.")
      IF (ABS(sb(1, 1, 1) - sb(2, 2, 1)) > 1.0E-12_dp) CPABORT("tetragonal_ab must couple xx=yy.")
      DEALLOCATE (sb)

      ! AUTO + KEEP_SYMMETRY (cubic) + KEEP_VOLUME -> 0 DOFs
      cell%symmetry_id = cell_sym_cubic
      cell_env%keep_volume = .TRUE.
      CALL tric_build_strain_basis(cell, cell_env, tric_sec, sb, nstrain)
      IF (nstrain /= 0) CPABORT("Cubic + KEEP_VOLUME must yield 0 strain DOFs.")
      DEALLOCATE (sb)

      ! AUTO + triclinic + KEEP_VOLUME -> 5 traceless DOFs
      cell%symmetry_id = cell_sym_triclinic
      cell_env%keep_symmetry = .FALSE.
      cell_env%keep_volume = .TRUE.
      CALL tric_build_strain_basis(cell, cell_env, tric_sec, sb, nstrain)
      IF (nstrain /= 5) CPABORT("Triclinic + KEEP_VOLUME must yield 5 traceless DOFs.")
      IF (ABS(sb(1, 1, 1) + sb(2, 2, 1) + sb(3, 3, 1)) > 1.0E-11_dp) THEN
         CPABORT("KEEP_VOLUME basis must be traceless.")
      END IF
      DEALLOCATE (sb)

      ! Explicit IN_PLANE_ISOTROPIC without KEEP_VOLUME -> 2 DOFs
      cell_env%keep_volume = .FALSE.
      CALL section_vals_val_set(tric_sec, "CELL_MODE", i_val=tric_cell_in_plane_iso)
      CALL tric_build_strain_basis(cell, cell_env, tric_sec, sb, nstrain)
      IF (nstrain /= 2) CPABORT("IN_PLANE_ISOTROPIC must yield 2 DOFs.")
      DEALLOCATE (sb)

      ! Explicit Z_ONLY -> 1 DOF
      CALL section_vals_val_set(tric_sec, "CELL_MODE", i_val=tric_cell_z_only)
      CALL tric_build_strain_basis(cell, cell_env, tric_sec, sb, nstrain)
      IF (nstrain /= 1) CPABORT("Z_ONLY must yield 1 DOF.")
      DEALLOCATE (sb)

      ! Explicit ORTHORHOMBIC -> 3 DOFs
      CALL section_vals_val_set(tric_sec, "CELL_MODE", i_val=tric_cell_orthorhombic)
      CALL tric_build_strain_basis(cell, cell_env, tric_sec, sb, nstrain)
      IF (nstrain /= 3) CPABORT("ORTHORHOMBIC must yield 3 DOFs.")
      DEALLOCATE (sb)

      CALL section_vals_val_set(tric_sec, "CELL_MODE", i_val=tric_cell_auto)
      cell%symmetry_id = cell_sym_hexagonal_gamma_120
      cell_env%keep_symmetry = .TRUE.
      CALL tric_build_strain_basis(cell, cell_env, tric_sec, sb, nstrain)
      IF (nstrain /= 2) CPABORT("Hexagonal gamma=120 must yield 2 DOFs.")
      DEALLOCATE (sb)

      DEALLOCATE (cell_env)
      CALL cell_release(cell)
      CALL section_vals_release(root_vals)
      CALL section_release(root_section)
      IF (para_env%is_source()) WRITE (*, '(A)') "  [PASS] CELL_OPT strain basis modes & constraints"
   END SUBROUTINE test_strain_basis_modes_and_constraints

! **************************************************************************************************
!> \brief Finite-difference verification of enthalpy objective and strain gradient (including shear
!>        and isotropic + anisotropic external pressure on a triclinic cell).
! **************************************************************************************************
   SUBROUTINE test_cell_enthalpy_and_strain_gradient_fd()
      REAL(KIND=dp), PARAMETER                           :: eps_fd = 1.0E-6_dp

      INTEGER                                            :: k
      REAL(KIND=dp)                                      :: e_base, e_minus, e_plus, fd_grad, &
                                                            obj_base, obj_minus, obj_plus
      REAL(KIND=dp), DIMENSION(3, 3)                     :: av_ptens, h0, h_canon, h_minus, h_plus, &
                                                            q_rot, sigma_model
      REAL(KIND=dp), DIMENSION(3, 3, 6)                  :: sb
      REAL(KIND=dp), DIMENSION(6)                        :: strain_grad
      TYPE(cell_opt_env_type), POINTER                   :: cell_env
      TYPE(cell_type), POINTER                           :: cell, cell_tmp

      NULLIFY (cell, cell_tmp)
      ALLOCATE (cell_env)

      ! Triclinic cell
      h0 = RESHAPE([10.0_dp, 0.0_dp, 0.0_dp, &
                    1.2_dp, 9.5_dp, 0.0_dp, &
                    -0.5_dp, 0.8_dp, 11.0_dp], [3, 3])
      CALL cell_create(cell, hmat=h0)
      cell_env%pres_ext = 0.0025_dp
      ! Symmetric anisotropic pressure matrix
      cell_env%mtrx = RESHAPE([0.010_dp, 0.002_dp, -0.001_dp, &
                               0.002_dp, -0.006_dp, 0.003_dp, &
                               -0.001_dp, 0.003_dp, -0.004_dp], [3, 3])

      ! Full 6 symmetric strain basis tensors
      sb = 0.0_dp
      sb(1, 1, 1) = 1.0_dp
      sb(2, 2, 2) = 1.0_dp
      sb(3, 3, 3) = 1.0_dp
      sb(1, 2, 4) = 1.0_dp; sb(2, 1, 4) = 1.0_dp
      sb(1, 3, 5) = 1.0_dp; sb(3, 1, 5) = 1.0_dp
      sb(2, 3, 6) = 1.0_dp; sb(3, 2, 6) = 1.0_dp

      ! Analytic model energy E(H) = 0.5 * Tr(H^T * A * H) with symmetric A
      ! Exact stress tensor: dE/d_eps = Tr(H * H^T * A * d_eps) => -V*P_int = sym(A * H * H^T)
      sigma_model = RESHAPE([0.030_dp, 0.005_dp, -0.004_dp, &
                             0.005_dp, 0.020_dp, 0.007_dp, &
                             -0.004_dp, 0.007_dp, 0.040_dp], [3, 3])

      e_base = 0.5_dp*SUM(h0*MATMUL(sigma_model, h0))
      av_ptens = -MATMUL(sigma_model, MATMUL(h0, TRANSPOSE(h0)))/cell%deth
      av_ptens = 0.5_dp*(av_ptens + TRANSPOSE(av_ptens))

      q_rot = RESHAPE([1.0_dp, 0.0_dp, 0.0_dp, &
                       0.0_dp, 1.0_dp, 0.0_dp, &
                       0.0_dp, 0.0_dp, 1.0_dp], [3, 3])

      CALL tric_compute_cell_objective_and_strain_grad(e_base, av_ptens, cell, cell_env, q_rot, &
                                                       sb, 6, obj_base, strain_grad)

      CALL cell_create(cell_tmp, hmat=h0)
      DO k = 1, 6
         ! Apply H_plus = (I + eps*E_k + 0.5*eps^2*E_k^2) * H0, then canonicalize
         h_plus = MATMUL(q_rot + eps_fd*sb(:, :, k) + &
                         0.5_dp*eps_fd*eps_fd*MATMUL(sb(:, :, k), sb(:, :, k)), h0)
         CALL tric_canonicalize_cell(h_plus, h_canon, q_rot)
         CALL init_cell(cell_tmp, hmat=h_canon)
         e_plus = 0.5_dp*SUM(h_plus*MATMUL(sigma_model, h_plus))
         ! Note: h_mtrx_ht uses cell_tmp%hmat in CP2K frame when mtrx is cell-frame fixed;
         ! verify against exact unrotated h_plus for mtrx=0 AND canonical for mtrx/=0
         obj_plus = e_plus + cell_env%pres_ext*cell_tmp%deth + &
                    0.5_dp*SUM(h_plus*MATMUL(h_plus, cell_env%mtrx))

         h_minus = MATMUL(RESHAPE([1.0_dp, 0.0_dp, 0.0_dp, &
                                   0.0_dp, 1.0_dp, 0.0_dp, &
                                   0.0_dp, 0.0_dp, 1.0_dp], [3, 3]) - eps_fd*sb(:, :, k) + &
                          0.5_dp*eps_fd*eps_fd*MATMUL(sb(:, :, k), sb(:, :, k)), h0)
         CALL tric_canonicalize_cell(h_minus, h_canon, q_rot)
         CALL init_cell(cell_tmp, hmat=h_canon)
         e_minus = 0.5_dp*SUM(h_minus*MATMUL(sigma_model, h_minus))
         obj_minus = e_minus + cell_env%pres_ext*cell_tmp%deth + &
                     0.5_dp*SUM(h_minus*MATMUL(h_minus, cell_env%mtrx))

         fd_grad = (obj_plus - obj_minus)/(2.0_dp*eps_fd)
         IF (ABS(fd_grad - strain_grad(k)) > 1.0E-6_dp*MAX(1.0_dp, ABS(fd_grad))) THEN
            CPABORT("Strain gradient finite-difference mismatch.")
         END IF
         q_rot = RESHAPE([1.0_dp, 0.0_dp, 0.0_dp, &
                          0.0_dp, 1.0_dp, 0.0_dp, &
                          0.0_dp, 0.0_dp, 1.0_dp], [3, 3])
      END DO

      CALL cell_release(cell_tmp)
      CALL cell_release(cell)
      DEALLOCATE (cell_env)
      IF (para_env%is_source()) WRITE (*, '(A)') "  [PASS] CELL_OPT enthalpy & strain gradient FD"
   END SUBROUTINE test_cell_enthalpy_and_strain_gradient_fd

! **************************************************************************************************
!> \brief Verifies ISO_C_BINDING ABI roundtrip on a stretched H2 molecule with real libtric.
! **************************************************************************************************
   SUBROUTINE test_libtric_abi_roundtrip(para_env)
      TYPE(mp_para_env_type), POINTER                    :: para_env

      INTEGER                                            :: iter, trial_id
      INTEGER(KIND=C_INT)                                :: status_c
      INTEGER, DIMENSION(2)                              :: cluster_ids, z
      INTEGER, DIMENSION(3)                              :: pbc
      LOGICAL                                            :: accepted
      REAL(KIND=dp)                                      :: dist, energy, max_dr, r0, rms_dr
      REAL(KIND=dp), DIMENSION(3, 2)                     :: grad, xyz
      REAL(KIND=dp), DIMENSION(3, 3)                     :: hmat
      TYPE(C_PTR)                                        :: handle
      TYPE(tric_options_c)                               :: opts

      IF (.NOT. para_env%is_source()) RETURN

      z = [1, 1]
      cluster_ids = [0, 0]
      pbc = [0, 0, 0]
      hmat = RESHAPE([20.0_dp, 0.0_dp, 0.0_dp, &
                      0.0_dp, 20.0_dp, 0.0_dp, &
                      0.0_dp, 0.0_dp, 20.0_dp], [3, 3])
      r0 = 1.4_dp
      xyz(:, 1) = [0.0_dp, 0.0_dp, 0.0_dp]
      xyz(:, 2) = [1.8_dp, 0.0_dp, 0.0_dp]

      opts%natoms = 2_C_INT
      opts%nstrain = 0_C_INT
      opts%hessian_mode = 0_C_INT
      opts%coordinate_mode = 0_C_INT

      handle = C_NULL_PTR
      status_c = tric_create_f(opts, z, xyz, hmat, pbc, handle, cluster_ids=cluster_ids)
      IF (status_c /= TRIC_STATUS_OK) CPABORT("ABI tric_create_f failed.")

      ! Observe trial 0
      dist = SQRT(SUM((xyz(:, 2) - xyz(:, 1))**2))
      energy = 0.5_dp*(dist - r0)**2
      grad(:, 1) = -(dist - r0)*(xyz(:, 2) - xyz(:, 1))/dist
      grad(:, 2) = +(dist - r0)*(xyz(:, 2) - xyz(:, 1))/dist
      status_c = tric_observe_f(handle, 0, energy, xyz, hmat, grad, accepted, max_dr, rms_dr)
      IF (status_c /= TRIC_STATUS_OK .OR. .NOT. accepted) CPABORT("ABI trial 0 observe failed.")

      DO iter = 1, 15
         status_c = tric_propose_f(handle, xyz, hmat, trial_id)
         IF (status_c /= TRIC_STATUS_OK .OR. trial_id <= 0) CPABORT("ABI tric_propose_f failed.")
         dist = SQRT(SUM((xyz(:, 2) - xyz(:, 1))**2))
         energy = 0.5_dp*(dist - r0)**2
         grad(:, 1) = -(dist - r0)*(xyz(:, 2) - xyz(:, 1))/dist
         grad(:, 2) = +(dist - r0)*(xyz(:, 2) - xyz(:, 1))/dist
         status_c = tric_observe_f(handle, trial_id, energy, xyz, hmat, grad, accepted, max_dr, rms_dr)
         IF (status_c /= TRIC_STATUS_OK) CPABORT("ABI tric_observe_f failed.")
         IF (MAXVAL(ABS(grad)) < 1.0E-6_dp) EXIT
      END DO

      IF (ABS(dist - r0) > 1.0E-4_dp) CPABORT("ABI H2 harmonic optimization did not converge.")
      CALL tric_destroy_f(handle)
      WRITE (*, '(A)') "  [PASS] libtric ISO_C_BINDING ABI roundtrip"
   END SUBROUTINE test_libtric_abi_roundtrip

! **************************************************************************************************
!> \brief Exercises real Quickstep DIRECT_CELL_OPT rollback through the production qs_tric_state
!>        interface when a rejected cell trial changes FFT grid shape (use_cell_ref=.FALSE.) or
!>        preserves FFT npts while changing cell metrics (use_cell_ref=.TRUE.).
! **************************************************************************************************
   SUBROUTINE test_qs_cell_opt_changed_fft_rollback(para_env, data_dir, use_cell_ref)
      TYPE(mp_para_env_type), POINTER                    :: para_env
      CHARACTER(LEN=*), INTENT(IN)                       :: data_dir
      LOGICAL, INTENT(IN)                                :: use_cell_ref

      INTEGER, PARAMETER                                 :: rejected_trials = 2

      CHARACTER(LEN=default_path_length)                 :: inp_file, out_file, proj
      INTEGER                                            :: env_id, f_handle, i, ierr, lsi_a, &
                                                            n_acc, n_passes, n_rej, snap_a, &
                                                            trial, unit_nr
      INTEGER, DIMENSION(2, 3)                           :: bo_a, bo_loc_a
      INTEGER, DIMENSION(3)                              :: npts_a, npts_b, npts_snap
      LOGICAL                                            :: exists_cube_e, exists_cube_v, &
                                                            exists_wfn, fft_changed, metric_changed
      REAL(KIND=dp)                                      :: diff_max, dvol_a, dvol_b, e_a, e_b, e_c
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: evals_a, occ_a
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: mo_a
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :)     :: rho_a, vh_a
      REAL(KIND=dp), DIMENSION(3, 3)                     :: dh_a, hmat_a, hmat_b, hmat_c, hmat_snap
      REAL(KIND=dp), DIMENSION(3, 3)                     :: xyz_a, xyz_b, xyz_c
      REAL(KIND=dp), DIMENSION(:), POINTER               :: x0, x_acc, x_trial
      TYPE(cell_type), POINTER                           :: cell
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(f_env_type), POINTER                          :: f_env
      TYPE(force_env_type), POINTER                      :: force_env
      TYPE(gopt_f_type), POINTER                         :: gopt_env
      TYPE(gopt_param_type), POINTER                     :: gopt_param
      TYPE(mo_set_type), DIMENSION(:), POINTER           :: mos
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(pw_env_type), POINTER                         :: pw_env
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_r3d_rs_type), POINTER                      :: v_hartree
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_rho_type), POINTER                         :: rho
      TYPE(qs_tric_state_type)                           :: qs_state
      TYPE(section_type), POINTER                        :: root_section
      TYPE(section_vals_type), POINTER                   :: geo_section

      NULLIFY (cell, f_env, force_env, geo_section, gopt_env, gopt_param, logger, mos, &
               particle_set, pw_env, qs_env, rho, rho_r, root_section, v_hartree, x0, x_acc, x_trial)

      IF (use_cell_ref) THEN
         proj = "tric_ut_cellref"
      ELSE
         proj = "tric_ut_fftchg"
      END IF
      inp_file = TRIM(proj)//".inp"
      out_file = TRIM(proj)//".out"

      IF (para_env%is_source()) THEN
         OPEN (NEWUNIT=unit_nr, FILE=TRIM(inp_file), STATUS="REPLACE", ACTION="WRITE")
         WRITE (unit_nr, '(A)') "&GLOBAL"
         WRITE (unit_nr, '(A)') "  PROJECT "//TRIM(proj)
         WRITE (unit_nr, '(A)') "  RUN_TYPE CELL_OPT"
         WRITE (unit_nr, '(A)') "  PRINT_LEVEL LOW"
         WRITE (unit_nr, '(A)') "&END GLOBAL"
         WRITE (unit_nr, '(A)') "&MOTION"
         WRITE (unit_nr, '(A)') "  &CELL_OPT"
         WRITE (unit_nr, '(A)') "    OPTIMIZER TRIC"
         WRITE (unit_nr, '(A)') "    MAX_ITER 2"
         WRITE (unit_nr, '(A)') "  &END CELL_OPT"
         WRITE (unit_nr, '(A)') "&END MOTION"
         WRITE (unit_nr, '(A)') "&FORCE_EVAL"
         WRITE (unit_nr, '(A)') "  METHOD Quickstep"
         WRITE (unit_nr, '(A)') "  STRESS_TENSOR ANALYTICAL"
         WRITE (unit_nr, '(A)') "  &DFT"
         WRITE (unit_nr, '(A)') "    BASIS_SET_FILE_NAME "//TRIM(data_dir)//"/BASIS_MOLOPT"
         WRITE (unit_nr, '(A)') "    POTENTIAL_FILE_NAME "//TRIM(data_dir)//"/GTH_POTENTIALS"
         WRITE (unit_nr, '(A)') "    &MGRID"
         WRITE (unit_nr, '(A)') "      CUTOFF 160"
         WRITE (unit_nr, '(A)') "      REL_CUTOFF 40"
         WRITE (unit_nr, '(A)') "    &END MGRID"
         WRITE (unit_nr, '(A)') "    &QS"
         WRITE (unit_nr, '(A)') "      EPS_DEFAULT 1.0E-10"
         WRITE (unit_nr, '(A)') "    &END QS"
         WRITE (unit_nr, '(A)') "    &SCF"
         WRITE (unit_nr, '(A)') "      SCF_GUESS ATOMIC"
         WRITE (unit_nr, '(A)') "      EPS_SCF 1.0E-8"
         WRITE (unit_nr, '(A)') "      MAX_SCF 40"
         WRITE (unit_nr, '(A)') "      &OT"
         WRITE (unit_nr, '(A)') "        MINIMIZER DIIS"
         WRITE (unit_nr, '(A)') "        PRECONDITIONER FULL_SINGLE_INVERSE"
         WRITE (unit_nr, '(A)') "      &END OT"
         WRITE (unit_nr, '(A)') "      &PRINT"
         WRITE (unit_nr, '(A)') "        &RESTART"
         WRITE (unit_nr, '(A)') "          ADD_LAST NUMERIC"
         WRITE (unit_nr, '(A)') "          BACKUP_COPIES 0"
         WRITE (unit_nr, '(A)') "          &EACH"
         WRITE (unit_nr, '(A)') "            CELL_OPT 0"
         WRITE (unit_nr, '(A)') "            QS_SCF 0"
         WRITE (unit_nr, '(A)') "          &END EACH"
         WRITE (unit_nr, '(A)') "        &END RESTART"
         WRITE (unit_nr, '(A)') "      &END PRINT"
         WRITE (unit_nr, '(A)') "    &END SCF"
         WRITE (unit_nr, '(A)') "    &XC"
         WRITE (unit_nr, '(A)') "      &XC_FUNCTIONAL PBE"
         WRITE (unit_nr, '(A)') "      &END XC_FUNCTIONAL"
         WRITE (unit_nr, '(A)') "    &END XC"
         WRITE (unit_nr, '(A)') "    &PRINT"
         WRITE (unit_nr, '(A)') "      &E_DENSITY_CUBE"
         WRITE (unit_nr, '(A)') "        STRIDE 2 2 2"
         WRITE (unit_nr, '(A)') "        ADD_LAST NUMERIC"
         WRITE (unit_nr, '(A)') "        &EACH"
         WRITE (unit_nr, '(A)') "          CELL_OPT 0"
         WRITE (unit_nr, '(A)') "        &END EACH"
         WRITE (unit_nr, '(A)') "      &END E_DENSITY_CUBE"
         WRITE (unit_nr, '(A)') "      &V_HARTREE_CUBE"
         WRITE (unit_nr, '(A)') "        STRIDE 2 2 2"
         WRITE (unit_nr, '(A)') "        ADD_LAST NUMERIC"
         WRITE (unit_nr, '(A)') "        &EACH"
         WRITE (unit_nr, '(A)') "          CELL_OPT 0"
         WRITE (unit_nr, '(A)') "        &END EACH"
         WRITE (unit_nr, '(A)') "      &END V_HARTREE_CUBE"
         WRITE (unit_nr, '(A)') "    &END PRINT"
         WRITE (unit_nr, '(A)') "  &END DFT"
         WRITE (unit_nr, '(A)') "  &SUBSYS"
         WRITE (unit_nr, '(A)') "    &CELL"
         WRITE (unit_nr, '(A)') "      ABC 8.0 8.0 8.0"
         IF (use_cell_ref) THEN
            WRITE (unit_nr, '(A)') "      &CELL_REF"
            WRITE (unit_nr, '(A)') "        ABC 9.0 9.0 9.0"
            WRITE (unit_nr, '(A)') "      &END CELL_REF"
         END IF
         WRITE (unit_nr, '(A)') "    &END CELL"
         WRITE (unit_nr, '(A)') "    &COORD"
         WRITE (unit_nr, '(A)') "      O  0.000000  0.000000  0.000000"
         WRITE (unit_nr, '(A)') "      H  0.790000  0.610000  0.000000"
         WRITE (unit_nr, '(A)') "      H -0.790000  0.610000  0.000000"
         WRITE (unit_nr, '(A)') "    &END COORD"
         WRITE (unit_nr, '(A)') "    &KIND H"
         WRITE (unit_nr, '(A)') "      BASIS_SET SZV-MOLOPT-GTH"
         WRITE (unit_nr, '(A)') "      POTENTIAL GTH-PBE-q1"
         WRITE (unit_nr, '(A)') "    &END KIND"
         WRITE (unit_nr, '(A)') "    &KIND O"
         WRITE (unit_nr, '(A)') "      BASIS_SET SZV-MOLOPT-GTH"
         WRITE (unit_nr, '(A)') "      POTENTIAL GTH-PBE-q6"
         WRITE (unit_nr, '(A)') "    &END KIND"
         WRITE (unit_nr, '(A)') "  &END SUBSYS"
         WRITE (unit_nr, '(A)') "&END FORCE_EVAL"
         CLOSE (unit_nr)
      END IF
      CALL para_env%sync()

      CALL create_cp2k_root_section(root_section)
      CALL create_force_env(env_id, root_section, TRIM(inp_file), TRIM(out_file), ierr=ierr)
      CALL section_release(root_section)
      IF (ierr /= 0) CPABORT("create_force_env failed in CELL_OPT rollback test.")

      CALL f_env_add_defaults(env_id, f_env, f_handle)
      force_env => f_env%force_env
      qs_env => force_env%qs_env
      logger => cp_get_default_logger()

      geo_section => section_vals_get_subs_vals(force_env%root_section, "MOTION%CELL_OPT")
      ALLOCATE (gopt_param)
      CALL gopt_param_read(gopt_param, geo_section, type_id=default_cell_method_id)
      CALL gopt_f_create(gopt_env, gopt_param, force_env=force_env, globenv=force_env%globenv, &
                         geo_opt_section=geo_section)
      CALL gopt_f_create_x0(gopt_env, x0)
      ALLOCATE (x_acc(SIZE(x0)), x_trial(SIZE(x0)))
      x_acc(:) = x0(:)

      CALL cp_add_iter_level(logger%iter_info, "CELL_OPT")
      CALL cp_iterate(logger%iter_info, iter_nr=0, last=.FALSE.)

      ! Initialize production Quickstep TRIC state manager
      CALL qs_tric_state_init(qs_env, qs_state)

      ! 1. Accepted state A (SCF #1)
      CALL force_env_calc_energy_force(force_env, calc_force=.TRUE.)
      CALL force_env_get(force_env, potential_energy=e_a, cell=cell)
      CALL qs_tric_state_resolve(qs_env, qs_state, accepted=.TRUE.)

      ! Verify no trial outputs written during SCF #1
      CALL para_env%sync()
      IF (para_env%is_source()) THEN
         INQUIRE (FILE=TRIM(proj)//"-RESTART.wfn", EXIST=exists_wfn)
         INQUIRE (FILE=TRIM(proj)//"-ELECTRON_DENSITY-1_0.cube", EXIST=exists_cube_e)
         INQUIRE (FILE=TRIM(proj)//"-v_hartree-1_0.cube", EXIST=exists_cube_v)
         IF (exists_wfn .OR. exists_cube_e .OR. exists_cube_v) THEN
            CPABORT("Trial SCF wrote deferred WFN or cube output unexpectedly.")
         END IF
      END IF

      ! Capture exact per-rank reference A arrays and metadata
      CALL get_qs_env(qs_env, cell=cell, particle_set=particle_set, pw_env=pw_env, &
                      rho=rho, v_hartree_rspace=v_hartree, mos=mos)
      CALL qs_rho_get(rho, rho_r=rho_r)
      hmat_a = cell%hmat
      DO i = 1, 3
         xyz_a(1:3, i) = particle_set(i)%r(1:3)
      END DO
      npts_a = rho_r(1)%pw_grid%npts
      bo_a = rho_r(1)%pw_grid%bounds
      bo_loc_a = rho_r(1)%pw_grid%bounds_local
      dh_a = rho_r(1)%pw_grid%dh
      dvol_a = rho_r(1)%pw_grid%dvol
      snap_a = qs_env%wf_history%snapshot_count
      lsi_a = qs_env%wf_history%last_state_index
      IF (snap_a /= 1) CPABORT("Expected wf_history snapshot_count == 1 after initial SCF.")

      ALLOCATE (rho_a(bo_loc_a(1, 1):bo_loc_a(2, 1), bo_loc_a(1, 2):bo_loc_a(2, 2), &
                      bo_loc_a(1, 3):bo_loc_a(2, 3)))
      ALLOCATE (vh_a(bo_loc_a(1, 1):bo_loc_a(2, 1), bo_loc_a(1, 2):bo_loc_a(2, 2), &
                     bo_loc_a(1, 3):bo_loc_a(2, 3)))
      rho_a(:, :, :) = rho_r(1)%array(:, :, :)
      vh_a(:, :, :) = v_hartree%array(:, :, :)
      ALLOCATE (mo_a(SIZE(mos(1)%mo_coeff%local_data, 1), SIZE(mos(1)%mo_coeff%local_data, 2)))
      mo_a(:, :) = mos(1)%mo_coeff%local_data(:, :)
      ALLOCATE (evals_a(mos(1)%nmo), occ_a(mos(1)%nmo))
      evals_a(:) = mos(1)%eigenvalues(1:mos(1)%nmo)
      occ_a(:) = mos(1)%occupation_numbers(1:mos(1)%nmo)

      ! 2. Trial B: deform cell Z (large stretch to force FFT npts change when no CELL_REF)
      hmat_b = hmat_a
      IF (use_cell_ref) THEN
         hmat_b(3, 3) = hmat_a(3, 3)*1.10_dp
      ELSE
         hmat_b(3, 3) = hmat_a(3, 3)*1.32_dp
      END IF
      xyz_b = xyz_a
      xyz_b(3, :) = xyz_a(3, :)*(hmat_b(3, 3)/hmat_a(3, 3))
      CALL tric_pack_cell_trial_x(xyz_b, hmat_b, gopt_env%h_ref, x_trial)
      DO trial = 1, rejected_trials
         CALL apply_cell_change(gopt_env, cell, x_trial, update_forces=.FALSE.)
         CALL force_env_calc_energy_force(force_env, calc_force=.TRUE.)
         CALL force_env_get(force_env, potential_energy=e_b)

         CALL get_qs_env(qs_env, rho=rho, v_hartree_rspace=v_hartree)
         CALL qs_rho_get(rho, rho_r=rho_r)
         npts_b = rho_r(1)%pw_grid%npts
         dvol_b = rho_r(1)%pw_grid%dvol
         fft_changed = ANY(npts_b /= npts_a)
         metric_changed = ABS(dvol_b - dvol_a) > 1.0E-4_dp
         IF (use_cell_ref) THEN
            IF (fft_changed .OR. .NOT. metric_changed) THEN
               CPABORT("CELL_REF trial must preserve FFT npts while changing dvol/cell metrics.")
            END IF
         ELSE
            IF (.NOT. fft_changed) THEN
               CPABORT("Unconstrained cell trial did not change FFT grid shape.")
            END IF
         END IF
         IF (qs_env%wf_history%snapshot_count /= 2) THEN
            CPABORT("Expected wf_history snapshot_count == 2 after trial B.")
         END IF

         ! Verify trial B still produced zero electronic output files
         CALL para_env%sync()
         IF (para_env%is_source()) THEN
            INQUIRE (FILE=TRIM(proj)//"-RESTART.wfn", EXIST=exists_wfn)
            INQUIRE (FILE=TRIM(proj)//"-ELECTRON_DENSITY-1_0.cube", EXIST=exists_cube_e)
            INQUIRE (FILE=TRIM(proj)//"-v_hartree-1_0.cube", EXIST=exists_cube_v)
            IF (exists_wfn .OR. exists_cube_e .OR. exists_cube_v) THEN
               CPABORT("Rejected trial B wrote deferred WFN or cube output unexpectedly.")
            END IF
         END IF

         ! 3. Force rollback via the real production TRIC geometry+cell + Quickstep interface
         CALL apply_cell_change(gopt_env, cell, x_acc, update_forces=.FALSE.)
         CALL qs_tric_state_resolve(qs_env, qs_state, accepted=.FALSE.)

         ! Verify per-rank restoration across all ranks
         CALL get_qs_env(qs_env, cell=cell, pw_env=pw_env, rho=rho, &
                         v_hartree_rspace=v_hartree, mos=mos)
         CALL qs_rho_get(rho, rho_r=rho_r)
         IF (MAXVAL(ABS(cell%hmat - hmat_a)) > 1.0E-12_dp) CPABORT("Restored cell%hmat mismatch.")
         IF (MAXVAL(ABS(pw_env%cell_hmat - hmat_a)) > 1.0E-12_dp) &
            CPABORT("Restored pw_env%cell_hmat mismatch.")
         IF (ANY(rho_r(1)%pw_grid%npts /= npts_a)) CPABORT("Restored rho_r npts mismatch.")
         IF (ANY(rho_r(1)%pw_grid%bounds /= bo_a)) CPABORT("Restored rho_r bounds mismatch.")
         IF (ANY(rho_r(1)%pw_grid%bounds_local /= bo_loc_a)) &
            CPABORT("Restored rho_r bounds_local mismatch.")
         IF (MAXVAL(ABS(rho_r(1)%pw_grid%dh - dh_a)) > 1.0E-12_dp) &
            CPABORT("Restored rho_r dh mismatch.")
         IF (ABS(rho_r(1)%pw_grid%dvol - dvol_a) > 1.0E-12_dp) &
            CPABORT("Restored rho_r dvol mismatch.")
         IF (ANY(v_hartree%pw_grid%npts /= npts_a)) CPABORT("Restored v_hartree npts mismatch.")
         IF (ANY(v_hartree%pw_grid%bounds_local /= bo_loc_a)) &
            CPABORT("Restored v_hartree bounds_local mismatch.")
         IF (ABS(v_hartree%pw_grid%dvol - dvol_a) > 1.0E-12_dp) &
            CPABORT("Restored v_hartree dvol mismatch.")

         diff_max = MAXVAL(ABS(rho_r(1)%array - rho_a))
         CALL para_env%max(diff_max)
         IF (diff_max > 1.0E-14_dp) CPABORT("Restored per-rank rho_r values mismatch accepted A.")

         diff_max = MAXVAL(ABS(v_hartree%array - vh_a))
         CALL para_env%max(diff_max)
         IF (diff_max > 1.0E-14_dp) &
            CPABORT("Restored per-rank v_hartree values mismatch accepted A.")

         diff_max = 0.0_dp
         IF (SIZE(mo_a) > 0) diff_max = MAXVAL(ABS(mos(1)%mo_coeff%local_data - mo_a))
         CALL para_env%max(diff_max)
         IF (diff_max > 1.0E-14_dp) CPABORT("Restored per-rank mo_coeff mismatch accepted A.")

         IF (MAXVAL(ABS(mos(1)%eigenvalues(1:mos(1)%nmo) - evals_a)) > 1.0E-14_dp) THEN
            CPABORT("Restored MO eigenvalues mismatch accepted A.")
         END IF
         IF (MAXVAL(ABS(mos(1)%occupation_numbers(1:mos(1)%nmo) - occ_a)) > 1.0E-14_dp) THEN
            CPABORT("Restored MO occupations mismatch accepted A.")
         END IF
         IF (qs_env%wf_history%snapshot_count /= snap_a .OR. &
             qs_env%wf_history%last_state_index /= lsi_a) THEN
            CPABORT("Restored wf_history counters mismatch accepted A.")
         END IF
      END DO

      CALL qs_tric_state_get_stats(qs_state, n_accept_saves=n_acc, n_reject_restores=n_rej, &
                                   n_local_copy_passes=n_passes, cell_hmat=hmat_snap, &
                                   grid_npts=npts_snap)
      IF (n_acc /= 1 .OR. n_rej /= rejected_trials .OR. n_passes /= 1 + rejected_trials) THEN
         CPABORT("Expected exactly one local copy for each acceptance or rejection.")
      END IF
      IF (ANY(npts_snap /= npts_a) .OR. MAXVAL(ABS(hmat_snap - hmat_a)) > 1.0E-12_dp) THEN
         CPABORT("Snapshot layout stats mismatch accepted A.")
      END IF

      ! 4. Write terminal cubes and WFN directly from restored accepted state (zero extra SCF)
      CALL cp_iterate(logger%iter_info, iter_nr=0, last=.TRUE.)
      CALL qs_tric_state_write_outputs(qs_env, qs_state, accepted_its=0, is_finalize=.TRUE.)
      CALL para_env%sync()
      IF (para_env%is_source()) THEN
         INQUIRE (FILE=TRIM(proj)//"-RESTART.wfn", EXIST=exists_wfn)
         INQUIRE (FILE=TRIM(proj)//"-ELECTRON_DENSITY-1_0.cube", EXIST=exists_cube_e)
         INQUIRE (FILE=TRIM(proj)//"-v_hartree-1_0.cube", EXIST=exists_cube_v)
         IF (.NOT. (exists_wfn .AND. exists_cube_e .AND. exists_cube_v)) THEN
            CPABORT("Terminal accepted WFN/cube outputs missing after CELL_OPT rollback.")
         END IF
      END IF

      ! 5. Verify subsequent warm-started SCF step C after rollback works cleanly
      hmat_c = hmat_a
      hmat_c(3, 3) = hmat_a(3, 3)*1.03_dp
      xyz_c = xyz_a
      xyz_c(3, :) = xyz_a(3, :)*(hmat_c(3, 3)/hmat_a(3, 3))
      CALL tric_pack_cell_trial_x(xyz_c, hmat_c, gopt_env%h_ref, x_trial)
      CALL apply_cell_change(gopt_env, cell, x_trial, update_forces=.FALSE.)
      CALL force_env_calc_energy_force(force_env, calc_force=.TRUE.)
      CALL force_env_get(force_env, potential_energy=e_c)
      IF (qs_env%wf_history%snapshot_count /= 2) THEN
         CPABORT("Expected wf_history snapshot_count == 2 after follow-up step C.")
      END IF

      CALL qs_tric_state_release(qs_state, qs_env=qs_env)
      CALL cp_rm_iter_level(logger%iter_info, "CELL_OPT")

      DEALLOCATE (x0, x_acc, x_trial, rho_a, vh_a, mo_a, evals_a, occ_a)
      CALL gopt_f_release(gopt_env)
      DEALLOCATE (gopt_param)
      CALL f_env_rm_defaults(f_env, ierr, f_handle)
      IF (ierr /= 0) CPABORT("f_env_rm_defaults failed.")
      CALL destroy_force_env(env_id, ierr=ierr)
      IF (ierr /= 0) CPABORT("destroy_force_env failed.")

      IF (para_env%is_source()) THEN
         IF (use_cell_ref) THEN
            WRITE (*, '(A,3I4,A,ES12.4,A,ES12.4,A,F14.8)') &
               "  [PASS] QS CELL_OPT CELL_REF rollback: npts=", npts_a, &
               " dvol A=", dvol_a, " B=", dvol_b, " E_C=", e_c
         ELSE
            WRITE (*, '(A,3I4,A,3I4,A,F14.8)') &
               "  [PASS] QS CELL_OPT changed-FFT rollback: npts A=", npts_a, &
               " -> B=", npts_b, " -> A restored, E_C=", e_c
         END IF
      END IF

   END SUBROUTINE test_qs_cell_opt_changed_fft_rollback

! **************************************************************************************************
!> \brief Verifies CDFT rollback equivalence: (A -> reject B x2 -> eval C) == (A -> eval C),
!>        including unconsumed jacobian_vector preservation when test_jac_restart is enabled.
! **************************************************************************************************
   SUBROUTINE test_qs_cdft_rollback_equivalence(para_env, data_dir, constraint_kind, test_jac_restart)
      TYPE(mp_para_env_type), POINTER                    :: para_env
      CHARACTER(LEN=*), INTENT(IN)                       :: data_dir, constraint_kind
      LOGICAL, INTENT(IN)                                :: test_jac_restart

      INTEGER, PARAMETER                                 :: nat = 6

      CHARACTER(LEN=default_path_length)                 :: inp_file, out_file, proj_rb, proj_ref
      INTEGER                                            :: env_rb, env_ref, f_handle, i, ierr, &
                                                            ien_rb, ien_ref, ijac_rb(2), &
                                                            ijac_ref(2), trial, unit_nr
      LOGICAL                                            :: had_jvec_a, had_jvec_after_rb
      REAL(KIND=dp)                                      :: e_rb, e_ref, f_diff, f_rb(3, nat), &
                                                            f_ref(3, nat), str_rb, str_ref, &
                                                            val_rb, val_ref, xyz_a(3, nat), &
                                                            xyz_b(3, nat), xyz_c(3, nat)
      TYPE(cdft_control_type), POINTER                   :: cdft_ctrl
      TYPE(cp_logger_type), POINTER                      :: logger
      TYPE(dft_control_type), POINTER                    :: dft_ctrl
      TYPE(f_env_type), POINTER                          :: f_env
      TYPE(force_env_type), POINTER                      :: force_env
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set
      TYPE(qs_environment_type), POINTER                 :: qs_env
      TYPE(qs_scf_env_type), POINTER                     :: scf_env
      TYPE(qs_tric_state_type)                           :: qs_state
      TYPE(scf_control_type), POINTER                    :: scf_ctrl
      TYPE(section_type), POINTER                        :: root_section

      IF (test_jac_restart) THEN
         proj_rb = "/tmp/tric_cdft_jvec_rb"
         proj_ref = "/tmp/tric_cdft_jvec_ref"
      ELSE IF (TRIM(constraint_kind) == "HIRSHFELD") THEN
         proj_rb = "/tmp/tric_cdft_hirsh_rb"
         proj_ref = "/tmp/tric_cdft_hirsh_ref"
      ELSE
         proj_rb = "/tmp/tric_cdft_becke_rb"
         proj_ref = "/tmp/tric_cdft_becke_ref"
      END IF

      ! Helper write of identical CDFT input for both rollback and reference runs
      DO i = 1, 2
         IF (i == 1) THEN
            inp_file = TRIM(proj_rb)//".inp"
         ELSE
            inp_file = TRIM(proj_ref)//".inp"
         END IF
         IF (para_env%is_source()) THEN
            OPEN (NEWUNIT=unit_nr, FILE=TRIM(inp_file), STATUS="REPLACE", ACTION="WRITE")
            WRITE (unit_nr, '(A)') "&GLOBAL"
            IF (i == 1) THEN
               WRITE (unit_nr, '(A)') "  PROJECT "//TRIM(proj_rb)
            ELSE
               WRITE (unit_nr, '(A)') "  PROJECT "//TRIM(proj_ref)
            END IF
            WRITE (unit_nr, '(A)') "  RUN_TYPE GEO_OPT"
            WRITE (unit_nr, '(A)') "  PRINT_LEVEL LOW"
            WRITE (unit_nr, '(A)') "&END GLOBAL"
            WRITE (unit_nr, '(A)') "&MOTION"
            WRITE (unit_nr, '(A)') "  &GEO_OPT"
            WRITE (unit_nr, '(A)') "    OPTIMIZER TRIC"
            WRITE (unit_nr, '(A)') "    MAX_ITER 2"
            WRITE (unit_nr, '(A)') "  &END GEO_OPT"
            WRITE (unit_nr, '(A)') "&END MOTION"
            WRITE (unit_nr, '(A)') "&FORCE_EVAL"
            WRITE (unit_nr, '(A)') "  METHOD Quickstep"
            WRITE (unit_nr, '(A)') "  &DFT"
            WRITE (unit_nr, '(A)') "    BASIS_SET_FILE_NAME "//TRIM(data_dir)//"/BASIS_MOLOPT"
            WRITE (unit_nr, '(A)') "    POTENTIAL_FILE_NAME "//TRIM(data_dir)//"/GTH_POTENTIALS"
            WRITE (unit_nr, '(A)') "    CHARGE 1"
            WRITE (unit_nr, '(A)') "    UKS T"
            WRITE (unit_nr, '(A)') "    MULTIPLICITY 2"
            WRITE (unit_nr, '(A)') "    &MGRID"
            WRITE (unit_nr, '(A)') "      CUTOFF 160"
            WRITE (unit_nr, '(A)') "      REL_CUTOFF 40"
            WRITE (unit_nr, '(A)') "    &END MGRID"
            WRITE (unit_nr, '(A)') "    &QS"
            WRITE (unit_nr, '(A)') "      EPS_DEFAULT 1.0E-10"
            WRITE (unit_nr, '(A)') "      &CDFT"
            WRITE (unit_nr, '(A)') "        TYPE_OF_CONSTRAINT "//TRIM(constraint_kind)
            WRITE (unit_nr, '(A)') "        STRENGTH 0.0"
            IF (test_jac_restart) THEN
               WRITE (unit_nr, '(A)') "        TARGET 7.5"
            ELSE
               WRITE (unit_nr, '(A)') "        TARGET 7.2"
            END IF
            WRITE (unit_nr, '(A)') "        &ATOM_GROUP"
            WRITE (unit_nr, '(A)') "          ATOMS 1 2 3"
            WRITE (unit_nr, '(A)') "          COEFF 1 1 1"
            WRITE (unit_nr, '(A)') "          CONSTRAINT_TYPE CHARGE"
            WRITE (unit_nr, '(A)') "        &END ATOM_GROUP"
            IF (TRIM(constraint_kind) == "HIRSHFELD") THEN
               WRITE (unit_nr, '(A)') "        &HIRSHFELD_CONSTRAINT"
               WRITE (unit_nr, '(A)') "          SHAPE_FUNCTION GAUSSIAN"
               WRITE (unit_nr, '(A)') "          GAUSSIAN_SHAPE DEFAULT"
               WRITE (unit_nr, '(A)') "        &END HIRSHFELD_CONSTRAINT"
            ELSE
               WRITE (unit_nr, '(A)') "        &BECKE_CONSTRAINT"
               WRITE (unit_nr, '(A)') "          CUTOFF_TYPE GLOBAL"
               WRITE (unit_nr, '(A)') "          GLOBAL_CUTOFF 3.0"
               WRITE (unit_nr, '(A)') "        &END BECKE_CONSTRAINT"
            END IF
            WRITE (unit_nr, '(A)') "        &OUTER_SCF ON"
            WRITE (unit_nr, '(A)') "          TYPE CDFT_CONSTRAINT"
            IF (test_jac_restart) THEN
               WRITE (unit_nr, '(A)') "          EPS_SCF 0.30"
            ELSE
               WRITE (unit_nr, '(A)') "          EPS_SCF 1.0E-4"
            END IF
            WRITE (unit_nr, '(A)') "          MAX_SCF 25"
            IF (TRIM(constraint_kind) == "BECKE") THEN
               WRITE (unit_nr, '(A)') "          OPTIMIZER BISECT"
               WRITE (unit_nr, '(A)') "          BISECT_TRUST_COUNT 8"
               WRITE (unit_nr, '(A)') "          STEP_SIZE -0.2"
            ELSE
               WRITE (unit_nr, '(A)') "          OPTIMIZER BROYDEN"
               WRITE (unit_nr, '(A)') "          STEP_SIZE -0.5"
               WRITE (unit_nr, '(A)') "          &CDFT_OPT"
               WRITE (unit_nr, '(A)') "            BROYDEN_TYPE BT1"
               WRITE (unit_nr, '(A)') "            JACOBIAN_STEP 1.0E-2"
               WRITE (unit_nr, '(A)') "            JACOBIAN_FREQ 10 3"
               IF (test_jac_restart) THEN
                  WRITE (unit_nr, '(A)') "            JACOBIAN_RESTART T"
                  WRITE (unit_nr, '(A)') "            JACOBIAN_VECTOR -0.1"
               END IF
               WRITE (unit_nr, '(A)') "          &END CDFT_OPT"
            END IF
            WRITE (unit_nr, '(A)') "        &END OUTER_SCF"
            WRITE (unit_nr, '(A)') "      &END CDFT"
            WRITE (unit_nr, '(A)') "    &END QS"
            WRITE (unit_nr, '(A)') "    &SCF"
            WRITE (unit_nr, '(A)') "      SCF_GUESS ATOMIC"
            WRITE (unit_nr, '(A)') "      EPS_SCF 1.0E-6"
            WRITE (unit_nr, '(A)') "      MAX_SCF 40"
            WRITE (unit_nr, '(A)') "      &OT"
            IF (TRIM(constraint_kind) == "BECKE") THEN
               WRITE (unit_nr, '(A)') "        MINIMIZER CG"
               WRITE (unit_nr, '(A)') "        LINESEARCH 2PNT"
            ELSE
               WRITE (unit_nr, '(A)') "        MINIMIZER DIIS"
            END IF
            WRITE (unit_nr, '(A)') "        PRECONDITIONER FULL_SINGLE_INVERSE"
            WRITE (unit_nr, '(A)') "      &END OT"
            WRITE (unit_nr, '(A)') "      &OUTER_SCF"
            WRITE (unit_nr, '(A)') "        EPS_SCF 1.0E-6"
            WRITE (unit_nr, '(A)') "        MAX_SCF 10"
            WRITE (unit_nr, '(A)') "      &END OUTER_SCF"
            WRITE (unit_nr, '(A)') "    &END SCF"
            WRITE (unit_nr, '(A)') "    &XC"
            WRITE (unit_nr, '(A)') "      &XC_FUNCTIONAL PBE"
            WRITE (unit_nr, '(A)') "      &END XC_FUNCTIONAL"
            WRITE (unit_nr, '(A)') "    &END XC"
            WRITE (unit_nr, '(A)') "  &END DFT"
            WRITE (unit_nr, '(A)') "  &SUBSYS"
            WRITE (unit_nr, '(A)') "    &CELL"
            WRITE (unit_nr, '(A)') "      ABC 9.0 9.0 9.0"
            WRITE (unit_nr, '(A)') "    &END CELL"
            WRITE (unit_nr, '(A)') "    &COORD"
            WRITE (unit_nr, '(A)') "      O  2.500000  4.000000  2.500000"
            WRITE (unit_nr, '(A)') "      H  3.460000  4.000000  2.500000"
            WRITE (unit_nr, '(A)') "      H  2.260000  4.920000  2.500000"
            WRITE (unit_nr, '(A)') "      O  5.600000  4.000000  2.500000"
            WRITE (unit_nr, '(A)') "      H  6.560000  4.000000  2.500000"
            WRITE (unit_nr, '(A)') "      H  5.360000  4.920000  2.500000"
            WRITE (unit_nr, '(A)') "    &END COORD"
            WRITE (unit_nr, '(A)') "    &KIND H"
            WRITE (unit_nr, '(A)') "      BASIS_SET SZV-MOLOPT-GTH"
            WRITE (unit_nr, '(A)') "      POTENTIAL GTH-PBE-q1"
            WRITE (unit_nr, '(A)') "    &END KIND"
            WRITE (unit_nr, '(A)') "    &KIND O"
            WRITE (unit_nr, '(A)') "      BASIS_SET SZV-MOLOPT-GTH"
            WRITE (unit_nr, '(A)') "      POTENTIAL GTH-PBE-q6"
            WRITE (unit_nr, '(A)') "    &END KIND"
            WRITE (unit_nr, '(A)') "  &END SUBSYS"
            WRITE (unit_nr, '(A)') "&END FORCE_EVAL"
            CLOSE (unit_nr)
         END IF
      END DO
      CALL para_env%sync()

      ! ---- Path 1: A -> reject B (twice) -> eval C ----
      inp_file = TRIM(proj_rb)//".inp"
      out_file = TRIM(proj_rb)//".out"
      NULLIFY (root_section)
      CALL create_cp2k_root_section(root_section)
      CALL create_force_env(env_rb, root_section, TRIM(inp_file), TRIM(out_file), ierr=ierr)
      CALL section_release(root_section)
      IF (ierr /= 0) CPABORT("create_force_env failed for CDFT rollback path.")

      CALL f_env_add_defaults(env_rb, f_env, f_handle)
      force_env => f_env%force_env
      qs_env => force_env%qs_env
      logger => cp_get_default_logger()
      CALL cp_add_iter_level(logger%iter_info, "GEO_OPT")
      CALL cp_iterate(logger%iter_info, iter_nr=0, last=.FALSE.)

      CALL qs_tric_state_init(qs_env, qs_state, is_cell_opt=.FALSE.)

      ! Evaluate and accept A
      CALL force_env_calc_energy_force(force_env, calc_force=.TRUE.)
      CALL qs_tric_state_resolve(qs_env, qs_state, accepted=.TRUE.)

      CALL get_qs_env(qs_env, particle_set=particle_set, dft_control=dft_ctrl, &
                      scf_env=scf_env, scf_control=scf_ctrl)
      cdft_ctrl => dft_ctrl%qs_control%cdft_control
      DO i = 1, nat
         xyz_a(1:3, i) = particle_set(i)%r(1:3)
      END DO
      xyz_b = xyz_a
      xyz_b(1, 4:6) = xyz_a(1, 4:6) - 0.45_dp ! substantial rejected move
      xyz_c = xyz_a
      xyz_c(1, 4:6) = xyz_a(1, 4:6) + 0.18_dp ! clean follow-up step C

      had_jvec_a = .FALSE.
      IF (ASSOCIATED(scf_ctrl%outer_scf%cdft_opt_control)) THEN
         had_jvec_a = scf_ctrl%outer_scf%cdft_opt_control%jacobian_restart .AND. &
                      ASSOCIATED(scf_ctrl%outer_scf%cdft_opt_control%jacobian_vector)
      END IF
      IF (test_jac_restart .AND. .NOT. had_jvec_a) THEN
         CPABORT("Expected unconsumed jacobian_vector after step-0 convergence.")
      END IF

      ! Evaluate and reject B twice (consecutive rejections)
      DO trial = 1, 2
         DO i = 1, nat
            particle_set(i)%r(1:3) = xyz_b(1:3, i)
         END DO
         CALL force_env_calc_energy_force(force_env, calc_force=.TRUE.)
         ! Roll back geometry then Quickstep + CDFT state
         DO i = 1, nat
            particle_set(i)%r(1:3) = xyz_a(1:3, i)
         END DO
         CALL qs_tric_state_resolve(qs_env, qs_state, accepted=.FALSE.)

         IF (test_jac_restart) THEN
            had_jvec_after_rb = scf_ctrl%outer_scf%cdft_opt_control%jacobian_restart .AND. &
                                ASSOCIATED(scf_ctrl%outer_scf%cdft_opt_control%jacobian_vector)
            IF (.NOT. had_jvec_after_rb) THEN
               CPABORT("CDFT rollback failed to restore unconsumed jacobian_vector.")
            END IF
         END IF
      END DO

      ! Evaluate C after rollback
      DO i = 1, nat
         particle_set(i)%r(1:3) = xyz_c(1:3, i)
      END DO
      CALL force_env_calc_energy_force(force_env, calc_force=.TRUE.)
      CALL force_env_get(force_env, potential_energy=e_rb)
      DO i = 1, nat
         f_rb(1:3, i) = particle_set(i)%f(1:3)
      END DO
      str_rb = cdft_ctrl%strength(1)
      val_rb = cdft_ctrl%value(1)
      ien_rb = cdft_ctrl%ienergy
      ijac_rb(:) = 0
      IF (ASSOCIATED(scf_ctrl%outer_scf%cdft_opt_control)) THEN
         ijac_rb(:) = scf_ctrl%outer_scf%cdft_opt_control%ijacobian(:)
      END IF

      CALL qs_tric_state_release(qs_state, qs_env=qs_env)
      CALL cp_rm_iter_level(logger%iter_info, "GEO_OPT")
      CALL f_env_rm_defaults(f_env, ierr, f_handle)
      IF (ierr /= 0) CPABORT("f_env_rm_defaults failed (CDFT rb).")
      CALL destroy_force_env(env_rb, ierr=ierr)
      IF (ierr /= 0) CPABORT("destroy_force_env failed (CDFT rb).")

      ! ---- Path 2: Fresh reference A -> directly eval same C ----
      inp_file = TRIM(proj_ref)//".inp"
      out_file = TRIM(proj_ref)//".out"
      NULLIFY (root_section)
      CALL create_cp2k_root_section(root_section)
      CALL create_force_env(env_ref, root_section, TRIM(inp_file), TRIM(out_file), ierr=ierr)
      CALL section_release(root_section)
      IF (ierr /= 0) CPABORT("create_force_env failed for CDFT reference path.")

      CALL f_env_add_defaults(env_ref, f_env, f_handle)
      force_env => f_env%force_env
      qs_env => force_env%qs_env
      logger => cp_get_default_logger()
      CALL cp_add_iter_level(logger%iter_info, "GEO_OPT")
      CALL cp_iterate(logger%iter_info, iter_nr=0, last=.FALSE.)

      CALL force_env_calc_energy_force(force_env, calc_force=.TRUE.)
      CALL get_qs_env(qs_env, particle_set=particle_set, dft_control=dft_ctrl, &
                      scf_control=scf_ctrl)
      cdft_ctrl => dft_ctrl%qs_control%cdft_control
      DO i = 1, nat
         particle_set(i)%r(1:3) = xyz_c(1:3, i)
      END DO
      CALL force_env_calc_energy_force(force_env, calc_force=.TRUE.)
      CALL force_env_get(force_env, potential_energy=e_ref)
      DO i = 1, nat
         f_ref(1:3, i) = particle_set(i)%f(1:3)
      END DO
      str_ref = cdft_ctrl%strength(1)
      val_ref = cdft_ctrl%value(1)
      ien_ref = cdft_ctrl%ienergy
      ijac_ref(:) = 0
      IF (ASSOCIATED(scf_ctrl%outer_scf%cdft_opt_control)) THEN
         ijac_ref(:) = scf_ctrl%outer_scf%cdft_opt_control%ijacobian(:)
      END IF

      CALL cp_rm_iter_level(logger%iter_info, "GEO_OPT")
      CALL f_env_rm_defaults(f_env, ierr, f_handle)
      IF (ierr /= 0) CPABORT("f_env_rm_defaults failed (CDFT ref).")
      CALL destroy_force_env(env_ref, ierr=ierr)
      IF (ierr /= 0) CPABORT("destroy_force_env failed (CDFT ref).")

      ! Assert equivalence between (A -> reject B x2 -> eval C) and (A -> eval C)
      ! within outer CDFT convergence tolerance (EPS_SCF = 1e-4)
      f_diff = MAXVAL(ABS(f_rb - f_ref))
      IF (ABS(e_rb - e_ref) > 1.0E-8_dp) &
         CPABORT("CDFT rollback energy mismatch: (A->reject B->C) /= (A->C).")
      IF (f_diff > 1.0E-4_dp) &
         CPABORT("CDFT rollback force mismatch: (A->reject B->C) /= (A->C).")
      IF (ABS(str_rb - str_ref) > 2.0E-4_dp) &
         CPABORT("CDFT rollback strength mismatch: (A->reject B->C) /= (A->C).")
      IF (ABS(val_rb - val_ref) > 2.0E-4_dp) &
         CPABORT("CDFT rollback constraint value mismatch: (A->reject B->C) /= (A->C).")
      IF (ien_rb /= ien_ref) &
         CPABORT("CDFT rollback ienergy mismatch: (A->reject B->C) /= (A->C).")
      IF (ANY(ijac_rb /= ijac_ref)) &
         CPABORT("CDFT rollback ijacobian mismatch: (A->reject B->C) /= (A->C).")

      IF (para_env%is_source()) THEN
         WRITE (*, '(A,A,L1,A,ES10.2,A,ES10.2,A,ES10.2)') &
            "  [PASS] QS CDFT rollback equivalence (", TRIM(constraint_kind), &
            test_jac_restart, "): |dE|=", ABS(e_rb - e_ref), &
            " |dF|=", f_diff, " |dStrength|=", ABS(str_rb - str_ref)
      END IF

   END SUBROUTINE test_qs_cdft_rollback_equivalence

END PROGRAM tric_unittest
