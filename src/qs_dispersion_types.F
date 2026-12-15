!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Definition of disperson types for DFT calculations
!> \author JGH (20.10.2008)
! **************************************************************************************************
MODULE qs_dispersion_types

   USE ISO_C_BINDING,                   ONLY: C_DOUBLE,&
                                              C_DOUBLE_COMPLEX,&
                                              C_INT8_T,&
                                              C_NULL_PTR,&
                                              C_PTR
   USE eeq_input,                       ONLY: eeq_solver_type
   USE fft_lib,                         ONLY: fft_destroy_plan
   USE fft_plan,                        ONLY: fft_plan_type
   USE fftw3_lib,                       ONLY: fftw3_destroy_raw_plan,&
                                              fftw_dealloc
   USE input_section_types,             ONLY: section_vals_type
   USE kinds,                           ONLY: default_path_length,&
                                              default_string_length,&
                                              dp,&
                                              int_4
   USE message_passing,                 ONLY: mp_comm_type
   USE qs_neighbor_list_types,          ONLY: neighbor_list_set_p_type,&
                                              release_neighbor_list_sets
#include "./base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'qs_dispersion_types'

! **************************************************************************************************
   INTEGER, PARAMETER                       :: dftd2_pp = 1
   INTEGER, PARAMETER                       :: dftd3_pp = 2
   INTEGER, PARAMETER                       :: dftd4_pp = 3

   ! Thread-local aligned 2D R2C/C2R and ray-tiled 1D C2C scratch buffers
   TYPE r2c_plane_buf_type
      REAL(KIND=C_DOUBLE), DIMENSION(:, :), CONTIGUOUS, POINTER    :: r_pl => NULL()
      REAL(KIND=C_DOUBLE), DIMENSION(:, :), CONTIGUOUS, POINTER    :: r_pl2 => NULL()
      REAL(KIND=C_DOUBLE), DIMENSION(:, :, :), CONTIGUOUS, POINTER :: r_pl_blk => NULL()
      COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(:, :), CONTIGUOUS, &
         POINTER                                                   :: c_pl => NULL()
      COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(:), CONTIGUOUS, &
         POINTER                                                   :: x_tmp_a => NULL()
      COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(:), CONTIGUOUS, &
         POINTER                                                   :: x_tmp_b => NULL()
   END TYPE r2c_plane_buf_type

   ! Cached FFTW3 half-Z R2C/C2R plans, ray layout, and reusable persistent workspace for non-local vdW
   TYPE vdw_r2c_plan_type
      LOGICAL                                :: valid = .FALSE.
      INTEGER                                :: nx = 0, ny = 0, nz = 0, nz_h = 0
      INTEGER                                :: num_pe = 0, my_pos = 0, nthreads = 0
      INTEGER                                :: plan_style = 0
      TYPE(mp_comm_type)                     :: group = mp_comm_type()
      INTEGER                                :: nx_loc = 0, x_off_loc = 0
      INTEGER                                :: nray_loc = 0, pitch_loc = 0, nray_alloc = 0
      INTEGER                                :: nray_rem = 0
      INTEGER, DIMENSION(:), ALLOCATABLE     :: x_cnt, x_off
      INTEGER, DIMENSION(:), ALLOCATABLE     :: nray_h, ray_off, pitch_h
      INTEGER, DIMENSION(:), ALLOCATABLE     :: scount, sdispl, rcount, rdispl
      INTEGER                                :: send_total = 0, recv_total = 0
      INTEGER                                :: k_eff = 1
      INTEGER, DIMENSION(:), ALLOCATABLE     :: scount_k2, sdispl_k2, rcount_k2, rdispl_k2
      TYPE(C_PTR)                            :: plan_r2c_2d = C_NULL_PTR
      TYPE(C_PTR)                            :: plan_c2r_2d = C_NULL_PTR
      TYPE(C_PTR)                            :: plan_x_fw_b16 = C_NULL_PTR
      TYPE(C_PTR)                            :: plan_x_fw_rem = C_NULL_PTR
      TYPE(C_PTR)                            :: plan_x_bw_b16 = C_NULL_PTR
      TYPE(C_PTR)                            :: plan_x_bw_rem = C_NULL_PTR
      COMPLEX(KIND=C_DOUBLE_COMPLEX), &
         DIMENSION(:, :, :), CONTIGUOUS, &
         POINTER                             :: x_scratch_a => NULL()
      COMPLEX(KIND=C_DOUBLE_COMPLEX), &
         DIMENSION(:, :, :), CONTIGUOUS, &
         POINTER                             :: x_scratch_b => NULL()
      TYPE(fft_plan_type)                    :: plan_x_fw = fft_plan_type()
      TYPE(fft_plan_type)                    :: plan_x_bw = fft_plan_type()
      ! Ray-tiled batched C2C plans (bcur = 3, 4, 8; r_tile = 8) for Region 2A + 2B
      INTEGER                                :: r_tile = 8
      INTEGER                                :: nrt_loc = 0, pitch_rt_loc = 0
      INTEGER, DIMENSION(:), ALLOCATABLE     :: nrt_h, pitch_rt_h
      INTEGER, DIMENSION(:), ALLOCATABLE     :: scount_rt, sdispl_rt, rcount_rt, rdispl_rt
      INTEGER                                :: send_total_rt = 0, recv_total_rt = 0
      TYPE(C_PTR)                            :: plan_x_fw_b3 = C_NULL_PTR
      TYPE(C_PTR)                            :: plan_x_fw_b4 = C_NULL_PTR
      TYPE(C_PTR)                            :: plan_x_bw_b4 = C_NULL_PTR
      TYPE(C_PTR)                            :: plan_x_fw_b8 = C_NULL_PTR
      TYPE(C_PTR)                            :: plan_x_bw_b8 = C_NULL_PTR
      ! Persistent reusable workspace (allocated lazily, freed in vdw_r2c_plan_release)
      LOGICAL                                :: ws_valid = .FALSE.
      INTEGER                                :: ws_batch = 0, ws_layout = 0
      INTEGER                                :: ws_nqs = 0, ws_nqs_pad = 0
      INTEGER                                :: ws_rr_cap = 0, ws_sbuf_cap = 0
      TYPE(r2c_plane_buf_type), DIMENSION(:), ALLOCATABLE :: ws_pbuf
      COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(:), CONTIGUOUS, POINTER :: ws_rr_h => NULL()
      COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(:), CONTIGUOUS, POINTER :: ws_sbuf_h => NULL()
      COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(:, :, :), CONTIGUOUS, POINTER :: ws_thetas_h => NULL()
      REAL(KIND=C_DOUBLE), DIMENSION(:, :, :, :), CONTIGUOUS, POINTER :: ws_thetas_ri => NULL()
      ! Disjoint-lifetime shared real-space slabs: ws_slab_a serves rho_t (Stage 1-4) & potential_t (Stage 6-8)
      REAL(KIND=dp), DIMENSION(:, :, :), ALLOCATABLE :: ws_slab_a
      REAL(KIND=dp), DIMENSION(:, :, :, :), ALLOCATABLE :: ws_drho_t
      REAL(KIND=dp), DIMENSION(:, :, :), ALLOCATABLE :: ws_q0_t
      REAL(KIND=dp), DIMENSION(:, :, :), ALLOCATABLE :: ws_dq0_drho_t, ws_dq0_dgradrho_t, ws_hpot_t
      INTEGER(KIND=int_4), DIMENSION(:, :, :), ALLOCATABLE :: ws_spline_bin_t
      INTEGER(KIND=C_INT8_T), DIMENSION(:, :, :), ALLOCATABLE :: ws_spline_bin8_t
      ! Cached padded kernel/d2phi_dk2 tables for NQS_PAD = 24 (built once per dispersion_env)
      INTEGER                                :: ws_kpad_nr = -1
      REAL(KIND=C_DOUBLE), DIMENSION(:, :, :), CONTIGUOUS, POINTER :: ws_kernel_pad => NULL()
      REAL(KIND=C_DOUBLE), DIMENSION(:, :, :), CONTIGUOUS, POINTER :: ws_d2phi_pad => NULL()
   END TYPE vdw_r2c_plan_type

   TYPE qs_dispersion_type
      INTEGER                                :: TYPE = -1
      INTEGER                                :: pp_type = -1
      INTEGER                                :: nl_type = -1
      CHARACTER(LEN=default_string_length)   :: ref_functional = ""
      REAL(KIND=dp)                          :: scaling = -1.0_dp
      REAL(KIND=dp)                          :: rc_disp = -1.0_dp
      REAL(KIND=dp)                          :: rc_d4 = -1.0_dp
      REAL(KIND=dp)                          :: rc_cn = -1.0_dp
      REAL(KIND=dp)                          :: exp_pre = -1.0_dp
      TYPE(section_vals_type), POINTER       :: dftd_section => NULL()
      LOGICAL                                :: verbose = .FALSE. !extended output
      CHARACTER(LEN=default_path_length)     :: parameter_file_name = ""
      CHARACTER(LEN=default_path_length)     :: kernel_file_name = ""
      !charges
      LOGICAL                                :: ext_charges = .FALSE.
      REAL(KIND=dp), DIMENSION(:), POINTER   :: charges => NULL() !charges for D4
      REAL(KIND=dp), DIMENSION(:), POINTER   :: dcharges => NULL() !derivatives of D4 energy wrt charges
      TYPE(eeq_solver_type)                  :: eeq_sparam ! parameters for EEQ solver
      !DFT-D3 global parameters
      INTEGER                                :: max_elem = -1 !elements parametrized
      INTEGER                                :: maxc = -1 !max coordination number references per element
      REAL(KIND=dp)                          :: k1 = -1.0_dp, k2 = -1.0_dp, k3 = -1.0_dp !ad hoc parameters
      REAL(KIND=dp)                          :: alp = -1.0_dp !ad hoc parameters
      REAL(KIND=dp)                          :: s6 = -1.0_dp, s8 = -1.0_dp, sr6 = -1.0_dp !scaling parameters
      REAL(KIND=dp)                          :: a1 = -1.0_dp, a2 = -1.0_dp !BJ scaling parameters
      REAL(KIND=dp)                          :: eps_cn = -1.0_dp
      LOGICAL                                :: d4_reference_code = .FALSE. !Use D4 calculation from ext. library
      LOGICAL                                :: d4_debug = .FALSE. !Output debug information for D4
      LOGICAL                                :: d3_reference_code = .FALSE. !Use D3 parameters from s-dftd3 library
      LOGICAL                                :: d3_scaling_explicit = .FALSE. !Scaling parameters were explicitly set
      LOGICAL                                :: doabc = .FALSE. !neglect C9 terms
      LOGICAL                                :: c9cnst = .FALSE. !use constant c9 terms
      LOGICAL                                :: lrc = .FALSE. !calculate a long range correction
      LOGICAL                                :: srb = .FALSE. !calculate a short range bond correction
      REAL(KIND=dp), DIMENSION(4)            :: srb_params = -1.0_dp ! parameters for SRB (s,g,t1,t2)
      REAL(KIND=dp)                          :: s9 = -1.0_dp !scale the many-body dispersion energy (default=1.0), dftd4
      TYPE(neighbor_list_set_p_type), &
         DIMENSION(:), POINTER               :: sab_vdw => NULL(), sab_cn => NULL() ! neighborlists for pair interactions
      REAL(KIND=dp), DIMENSION(:, :, :, :, :), POINTER &
         :: c6ab => NULL()
      INTEGER, DIMENSION(:), POINTER         :: maxci => NULL()
      REAL(KIND=dp), DIMENSION(:, :), POINTER :: r0ab => NULL()
      REAL(KIND=dp), DIMENSION(:), POINTER   :: rcov => NULL() !covalent radii
      REAL(KIND=dp), DIMENSION(:), POINTER   :: eneg => NULL() !electronegativity
      REAL(KIND=dp), DIMENSION(:), POINTER   :: r2r4 => NULL() !atomic <r^2>/<r^4> values
      INTEGER                                :: cnfun = 1 ! CN function to be used
      REAL(KIND=dp), DIMENSION(:), POINTER   :: cn => NULL()
      TYPE(cn_kind_list), DIMENSION(:), POINTER  :: cnkind => NULL()
      TYPE(cn_atom_list), DIMENSION(:), POINTER  :: cnlist => NULL()
      ! KG molecular corrections
      LOGICAL                                :: domol = .FALSE.
      REAL(KIND=dp)                          :: kgc8 = -1.0_dp !s8 scaling parameter
      !vdW-DF variables
      REAL(KIND=dp)                          :: pw_cutoff = -1.0_dp
      !parameters for the rVV10 functional
      REAL(KIND=dp)                          :: b_value = -1.0_dp, c_value = -1.0_dp, scale_rvv10 = -1.0_dp
      INTEGER                                :: nqs = -1, nr_points = -1
      !! The number of q points and radial points
      !! used in generating the kernel phi(q1*r, q2*r)
      !! (see DION 14-16 and SOLER 3)
      REAL(KIND=dp)                          :: r_max = -1.0_dp, q_cut = -1.0_dp, q_min = -1.0_dp, dk = -1.0_dp
      !! The maximum value of r, the maximum and minimum
      !! values of q and the k-space spacing of grid points.
      !! Note that, during a vdW run, values of q0 found
      !! larger than q_cut will be saturated (SOLER 6-7) to
      !! q_cut
      REAL(KIND=dp), DIMENSION(:), POINTER    :: q_mesh => NULL() !! The values of all the q points used
      REAL(KIND=dp), DIMENSION(:, :, :), POINTER &
         :: kernel => NULL() !! A matrix holding the Fourier transformed kernel function
      !! for each pair of q values.  The ordering is
      !! kernel(q1_value, q2_value, k_point)
      REAL(KIND=dp), DIMENSION(:, :, :), POINTER &
         :: d2phi_dk2 => NULL() !! A matrix holding the second derivatives of the above
      !! kernel matrix at each of the q points.  Stored as
      !! d2phi_dk2(q1_value, q2_value, k_point)
      REAL(KIND=dp), DIMENSION(:, :), POINTER  :: d2y_dx2 => NULL() !! 2nd derivatives of q_mesh for interpolation
      INTEGER, DIMENSION(:, :), POINTER  :: d3_exclude_pair => NULL()
      INTEGER  :: nd3_exclude_pair = -1
      TYPE(vdw_r2c_plan_type)            :: r2c_plan = vdw_r2c_plan_type()
   END TYPE qs_dispersion_type

   TYPE qs_atom_dispersion_type
      INTEGER                                :: TYPE = -1
      LOGICAL                                :: defined = .FALSE.
      REAL(KIND=dp)                          :: vdw_radii = -1.0_dp !van der Waals radii
      REAL(KIND=dp)                          :: c6 = -1.0_dp !c6 coefficients
   END TYPE qs_atom_dispersion_type

   TYPE cn_kind_list
      REAL(KIND=dp)                          :: cnum = -1.0_dp
      INTEGER                                :: kind = -1
   END TYPE cn_kind_list
   TYPE cn_atom_list
      REAL(KIND=dp)                          :: cnum = -1.0_dp
      INTEGER                                :: natom = -1
      INTEGER, DIMENSION(:), POINTER          :: atom => NULL()
   END TYPE cn_atom_list

! **************************************************************************************************

   PUBLIC :: qs_atom_dispersion_type, qs_dispersion_type, r2c_plane_buf_type, vdw_r2c_plan_type
   PUBLIC :: dftd2_pp, dftd3_pp, dftd4_pp
   PUBLIC :: qs_dispersion_release, vdw_r2c_plan_release, vdw_r2c_ws_release

! **************************************************************************************************
CONTAINS
! **************************************************************************************************
!> \brief ...
!> \param dispersion_env ...
! **************************************************************************************************
   SUBROUTINE qs_dispersion_release(dispersion_env)

      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER                                            :: i

      IF (ASSOCIATED(dispersion_env)) THEN
         ! DFT-D3 arrays
         IF (ASSOCIATED(dispersion_env%maxci)) THEN
            DEALLOCATE (dispersion_env%maxci)
         END IF
         IF (ASSOCIATED(dispersion_env%c6ab)) THEN
            DEALLOCATE (dispersion_env%c6ab)
         END IF
         IF (ASSOCIATED(dispersion_env%r0ab)) THEN
            DEALLOCATE (dispersion_env%r0ab)
         END IF
         IF (ASSOCIATED(dispersion_env%rcov)) THEN
            DEALLOCATE (dispersion_env%rcov)
         END IF
         IF (ASSOCIATED(dispersion_env%eneg)) THEN
            DEALLOCATE (dispersion_env%eneg)
         END IF
         IF (ASSOCIATED(dispersion_env%r2r4)) THEN
            DEALLOCATE (dispersion_env%r2r4)
         END IF
         IF (ASSOCIATED(dispersion_env%cn)) THEN
            DEALLOCATE (dispersion_env%cn)
         END IF
         IF (ASSOCIATED(dispersion_env%cnkind)) THEN
            DEALLOCATE (dispersion_env%cnkind)
         END IF
         IF (ASSOCIATED(dispersion_env%cnlist)) THEN
            DO i = 1, SIZE(dispersion_env%cnlist)
               DEALLOCATE (dispersion_env%cnlist(i)%atom)
            END DO
            DEALLOCATE (dispersion_env%cnlist)
         END IF
         ! vdD-DF
         IF (ASSOCIATED(dispersion_env%q_mesh)) THEN
            DEALLOCATE (dispersion_env%q_mesh)
         END IF
         IF (ASSOCIATED(dispersion_env%kernel)) THEN
            DEALLOCATE (dispersion_env%kernel)
         END IF
         IF (ASSOCIATED(dispersion_env%d2phi_dk2)) THEN
            DEALLOCATE (dispersion_env%d2phi_dk2)
         END IF
         IF (ASSOCIATED(dispersion_env%d2y_dx2)) THEN
            DEALLOCATE (dispersion_env%d2y_dx2)
         END IF
         IF (ASSOCIATED(dispersion_env%d3_exclude_pair)) THEN
            DEALLOCATE (dispersion_env%d3_exclude_pair)
         END IF
         ! neighborlists
         CALL release_neighbor_list_sets(dispersion_env%sab_vdw)
         CALL release_neighbor_list_sets(dispersion_env%sab_cn)
         ! charges
         IF (ASSOCIATED(dispersion_env%charges)) THEN
            DEALLOCATE (dispersion_env%charges)
         END IF
         IF (ASSOCIATED(dispersion_env%dcharges)) THEN
            DEALLOCATE (dispersion_env%dcharges)
         END IF

         ! vdW-DF R2C plans
         CALL vdw_r2c_plan_release(dispersion_env%r2c_plan)

         DEALLOCATE (dispersion_env)

      END IF

   END SUBROUTINE qs_dispersion_release

! **************************************************************************************************
!> \brief Destroy cached FFTW3 half-Z R2C/C2R plans and metadata for non-local vdW.
!> \param plan cached R2C plan container
! **************************************************************************************************
   SUBROUTINE vdw_r2c_ws_release(plan)
      TYPE(vdw_r2c_plan_type), INTENT(INOUT)             :: plan

      INTEGER                                            :: tid

      IF (ALLOCATED(plan%ws_pbuf)) THEN
         DO tid = LBOUND(plan%ws_pbuf, 1), UBOUND(plan%ws_pbuf, 1)
            IF (ASSOCIATED(plan%ws_pbuf(tid)%r_pl_blk)) CALL fftw_dealloc(plan%ws_pbuf(tid)%r_pl_blk)
            NULLIFY (plan%ws_pbuf(tid)%r_pl)
            IF (ASSOCIATED(plan%ws_pbuf(tid)%r_pl2)) CALL fftw_dealloc(plan%ws_pbuf(tid)%r_pl2)
            IF (ASSOCIATED(plan%ws_pbuf(tid)%c_pl)) CALL fftw_dealloc(plan%ws_pbuf(tid)%c_pl)
            IF (ASSOCIATED(plan%ws_pbuf(tid)%x_tmp_a)) CALL fftw_dealloc(plan%ws_pbuf(tid)%x_tmp_a)
            IF (ASSOCIATED(plan%ws_pbuf(tid)%x_tmp_b)) CALL fftw_dealloc(plan%ws_pbuf(tid)%x_tmp_b)
         END DO
         DEALLOCATE (plan%ws_pbuf)
      END IF
      IF (ASSOCIATED(plan%ws_rr_h)) CALL fftw_dealloc(plan%ws_rr_h)
      IF (ASSOCIATED(plan%ws_sbuf_h)) CALL fftw_dealloc(plan%ws_sbuf_h)
      IF (ASSOCIATED(plan%ws_thetas_h)) CALL fftw_dealloc(plan%ws_thetas_h)
      IF (ASSOCIATED(plan%ws_thetas_ri)) CALL fftw_dealloc(plan%ws_thetas_ri)
      IF (ASSOCIATED(plan%ws_kernel_pad)) CALL fftw_dealloc(plan%ws_kernel_pad)
      IF (ASSOCIATED(plan%ws_d2phi_pad)) CALL fftw_dealloc(plan%ws_d2phi_pad)
      IF (ALLOCATED(plan%ws_slab_a)) DEALLOCATE (plan%ws_slab_a)
      IF (ALLOCATED(plan%ws_drho_t)) DEALLOCATE (plan%ws_drho_t)
      IF (ALLOCATED(plan%ws_q0_t)) DEALLOCATE (plan%ws_q0_t)
      IF (ALLOCATED(plan%ws_dq0_drho_t)) DEALLOCATE (plan%ws_dq0_drho_t)
      IF (ALLOCATED(plan%ws_dq0_dgradrho_t)) DEALLOCATE (plan%ws_dq0_dgradrho_t)
      IF (ALLOCATED(plan%ws_hpot_t)) DEALLOCATE (plan%ws_hpot_t)
      IF (ALLOCATED(plan%ws_spline_bin_t)) DEALLOCATE (plan%ws_spline_bin_t)
      IF (ALLOCATED(plan%ws_spline_bin8_t)) DEALLOCATE (plan%ws_spline_bin8_t)
      plan%ws_valid = .FALSE.
      plan%ws_batch = 0; plan%ws_layout = 0
      plan%ws_nqs = 0; plan%ws_nqs_pad = 0
      plan%ws_rr_cap = 0; plan%ws_sbuf_cap = 0
      plan%ws_kpad_nr = -1
   END SUBROUTINE vdw_r2c_ws_release

! **************************************************************************************************
!> \brief Destroy cached FFTW3 half-Z R2C/C2R plans and metadata for non-local vdW.
!> \param plan cached R2C plan container
! **************************************************************************************************
   SUBROUTINE vdw_r2c_plan_release(plan)
      TYPE(vdw_r2c_plan_type), INTENT(INOUT)             :: plan

      CALL vdw_r2c_ws_release(plan)
      CALL fftw3_destroy_raw_plan(plan%plan_r2c_2d)
      CALL fftw3_destroy_raw_plan(plan%plan_c2r_2d)
      CALL fftw3_destroy_raw_plan(plan%plan_x_fw_b3)
      CALL fftw3_destroy_raw_plan(plan%plan_x_fw_b4)
      CALL fftw3_destroy_raw_plan(plan%plan_x_bw_b4)
      CALL fftw3_destroy_raw_plan(plan%plan_x_fw_b8)
      CALL fftw3_destroy_raw_plan(plan%plan_x_bw_b8)
      CALL fftw3_destroy_raw_plan(plan%plan_x_fw_b16)
      CALL fftw3_destroy_raw_plan(plan%plan_x_fw_rem)
      CALL fftw3_destroy_raw_plan(plan%plan_x_bw_b16)
      CALL fftw3_destroy_raw_plan(plan%plan_x_bw_rem)
      IF (ASSOCIATED(plan%x_scratch_a)) CALL fftw_dealloc(plan%x_scratch_a)
      IF (ASSOCIATED(plan%x_scratch_b)) CALL fftw_dealloc(plan%x_scratch_b)
      CALL fft_destroy_plan(plan%plan_x_fw)
      CALL fft_destroy_plan(plan%plan_x_bw)
      IF (ALLOCATED(plan%x_cnt)) DEALLOCATE (plan%x_cnt)
      IF (ALLOCATED(plan%x_off)) DEALLOCATE (plan%x_off)
      IF (ALLOCATED(plan%nray_h)) DEALLOCATE (plan%nray_h)
      IF (ALLOCATED(plan%ray_off)) DEALLOCATE (plan%ray_off)
      IF (ALLOCATED(plan%pitch_h)) DEALLOCATE (plan%pitch_h)
      IF (ALLOCATED(plan%scount)) DEALLOCATE (plan%scount)
      IF (ALLOCATED(plan%sdispl)) DEALLOCATE (plan%sdispl)
      IF (ALLOCATED(plan%rcount)) DEALLOCATE (plan%rcount)
      IF (ALLOCATED(plan%rdispl)) DEALLOCATE (plan%rdispl)
      IF (ALLOCATED(plan%nrt_h)) DEALLOCATE (plan%nrt_h)
      IF (ALLOCATED(plan%pitch_rt_h)) DEALLOCATE (plan%pitch_rt_h)
      IF (ALLOCATED(plan%scount_rt)) DEALLOCATE (plan%scount_rt)
      IF (ALLOCATED(plan%sdispl_rt)) DEALLOCATE (plan%sdispl_rt)
      IF (ALLOCATED(plan%rcount_rt)) DEALLOCATE (plan%rcount_rt)
      IF (ALLOCATED(plan%rdispl_rt)) DEALLOCATE (plan%rdispl_rt)
      IF (ALLOCATED(plan%scount_k2)) DEALLOCATE (plan%scount_k2)
      IF (ALLOCATED(plan%sdispl_k2)) DEALLOCATE (plan%sdispl_k2)
      IF (ALLOCATED(plan%rcount_k2)) DEALLOCATE (plan%rcount_k2)
      IF (ALLOCATED(plan%rdispl_k2)) DEALLOCATE (plan%rdispl_k2)
      plan%valid = .FALSE.
      plan%nx = 0; plan%ny = 0; plan%nz = 0; plan%nz_h = 0
      plan%num_pe = 0; plan%my_pos = 0; plan%nthreads = 0
      plan%plan_style = 0
      plan%nx_loc = 0; plan%x_off_loc = 0
      plan%nray_loc = 0; plan%pitch_loc = 0; plan%nray_alloc = 0; plan%nray_rem = 0
      plan%send_total = 0; plan%recv_total = 0; plan%k_eff = 1
      plan%nrt_loc = 0; plan%pitch_rt_loc = 0
      plan%send_total_rt = 0; plan%recv_total_rt = 0
   END SUBROUTINE vdw_r2c_plan_release

END MODULE qs_dispersion_types

