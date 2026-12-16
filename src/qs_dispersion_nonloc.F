!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Calculation of non local dispersion functionals
!>  Some routines adapted from:
!>  Copyright (C) 2001-2009 Quantum ESPRESSO group
!>  Copyright (C) 2009 Brian Kolb, Timo Thonhauser - Wake Forest University
!>  This file is distributed under the terms of the
!>  GNU General Public License. See the file `License'
!>  in the root directory of the present distribution,
!>  or http://www.gnu.org/copyleft/gpl.txt .
!> \author JGH
! **************************************************************************************************
MODULE qs_dispersion_nonloc
   USE IEEE_ARITHMETIC,                 ONLY: IEEE_IS_FINITE,&
                                              IEEE_IS_NAN
   USE ISO_C_BINDING,                   ONLY: C_DOUBLE,&
                                              C_DOUBLE_COMPLEX,&
                                              C_INT,&
                                              C_INT8_T,&
                                              C_LOC,&
                                              C_PTR
   USE ISO_C_BINDING,                   ONLY: C_ASSOCIATED,&
                                              C_F_POINTER,&
                                              C_INT32_T,&
                                              C_INT64_T,&
                                              C_NULL_PTR,&
                                              C_SIZE_T
   USE bibliography,                    ONLY: Dion2004,&
                                              Romanperez2009,&
                                              Sabatini2013,&
                                              cite_reference
   USE cp_array_utils,                  ONLY: cp_3d_r_cp_type
   USE cp_files,                        ONLY: close_file,&
                                              open_file
#if !defined(__FFTW3)
   USE fft_lib,                         ONLY: fft_1dm,&
                                              fft_create_plan_1dm
#endif
   USE fft_tools,                       ONLY: BWFFT,&
                                              FWFFT,&
                                              fft_get_config,&
                                              ps_ray_align,&
                                              ray_pitch
   USE fftw3_lib,                       ONLY: fftw3_create_plan_c2c_1d_many,&
                                              fftw3_create_plan_c2r_2d,&
                                              fftw3_create_plan_r2c_2d,&
                                              fftw3_destroy_raw_plan,&
                                              fftw3_execute_c2r_2d,&
                                              fftw3_execute_r2c_2d,&
                                              fftw_alloc,&
                                              fftw_dealloc
   USE fftw3_lib,                       ONLY: fftw3_create_plan_1dm_contig,&
                                              fftw3_execute_c2c_raw
   USE input_constants,                 ONLY: vdw_nl_DRSLL,&
                                              vdw_nl_LMKLL,&
                                              vdw_nl_RVV10,&
                                              xc_vdw_fun_nonloc
   USE kinds,                           ONLY: default_path_length,&
                                              dp,&
                                              int_4,&
                                              int_8
   USE mathconstants,                   ONLY: pi,&
                                              rootpi,&
                                              twopi,&
                                              z_zero
   USE message_passing,                 ONLY: mp_para_env_type
   USE pw_grid_types,                   ONLY: FULLSPACE,&
                                              HALFSPACE,&
                                              PW_MODE_DISTRIBUTED,&
                                              pw_grid_type
   USE pw_methods,                      ONLY: pw_axpy,&
                                              pw_copy_derive,&
                                              pw_derive,&
                                              pw_derive_axpy,&
                                              pw_transfer,&
                                              pw_zero
   USE pw_pool_types,                   ONLY: pw_pool_type
   USE pw_types,                        ONLY: pw_c1d_gs_type,&
                                              pw_r3d_rs_type
   USE qs_dispersion_types,             ONLY: qs_dispersion_type,&
                                              r2c_plane_buf_type,&
                                              vdw_r2c_plan_release,&
                                              vdw_r2c_plan_type,&
                                              vdw_r2c_ws_release
   USE virial_types,                    ONLY: virial_type
   USE xc,                              ONLY: xc_div_handoff_type

!$ USE OMP_LIB, ONLY: omp_get_max_threads, omp_get_num_threads, omp_get_thread_num

#include "./base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   REAL(KIND=dp), PARAMETER :: epsr = 1.e-12_dp

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'qs_dispersion_nonloc'

   PUBLIC :: qs_dispersion_nonloc_init, calculate_dispersion_nonloc, &
             qs_dispersion_nonloc_can_fuse_xc
   ! u = kernel*theta for one or two theta vectors, split real/imaginary parts (C kernels)
   INTERFACE
      SUBROUTINE cp2k_vdw_matvec_b2(nqs, kernel, t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im) &
         BIND(C, name="cp2k_vdw_matvec_b2")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nqs
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: kernel, t1_re, t1_im, t2_re, t2_im
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: u1_re, u1_im, u2_re, u2_im
      END SUBROUTINE cp2k_vdw_matvec_b2
      SUBROUTINE cp2k_vdw_matvec_b1(nqs, kernel, t_re, t_im, u_re, u_im) &
         BIND(C, name="cp2k_vdw_matvec_b1")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nqs
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: kernel, t_re, t_im
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: u_re, u_im
      END SUBROUTINE cp2k_vdw_matvec_b1
      SUBROUTINE cp2k_vdw_spline_theta_plane(n_plane, nqs, ch0, q_mesh, d2y_ch, q0, rho, &
                                             spline_bin, r_pl) &
         BIND(C, name="cp2k_vdw_spline_theta_plane")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: n_plane, nqs, ch0
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: q_mesh, d2y_ch, q0, rho
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: spline_bin
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: r_pl
      END SUBROUTINE cp2k_vdw_spline_theta_plane
      SUBROUTINE cp2k_vdw_accum_pot_plane(n_plane, nqs, ch0, q_mesh, d2y_ch, q0, dq0_drho, &
                                          dq0_dgradrho, spline_bin, u_pl, potential, hpot) &
         BIND(C, name="cp2k_vdw_accum_pot_plane")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: n_plane, nqs, ch0
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: q_mesh, d2y_ch, q0, dq0_drho, &
                                                               dq0_dgradrho, u_pl
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: spline_bin
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: potential, hpot
      END SUBROUTINE cp2k_vdw_accum_pot_plane
      SUBROUTINE cp2k_vdw_spline_theta_plane_b8(n_plane, nqs, ch0, q_mesh, d2y_ch, q0, rho, &
                                                bin8, r_pl) &
         BIND(C, name="cp2k_vdw_spline_theta_plane_b8")
         IMPORT :: C_DOUBLE, C_INT, C_INT8_T
         INTEGER(KIND=C_INT), VALUE                         :: n_plane, nqs, ch0
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: q_mesh, d2y_ch, q0, rho
         INTEGER(KIND=C_INT8_T), DIMENSION(*), INTENT(IN)   :: bin8
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: r_pl
      END SUBROUTINE cp2k_vdw_spline_theta_plane_b8
      SUBROUTINE cp2k_vdw_accum_pot_plane_b8(n_plane, nqs, ch0, q_mesh, d2y_ch, q0, dq0_drho, &
                                             dq0_dgradrho, bin8, u_pl, potential, hpot) &
         BIND(C, name="cp2k_vdw_accum_pot_plane_b8")
         IMPORT :: C_DOUBLE, C_INT, C_INT8_T
         INTEGER(KIND=C_INT), VALUE                         :: n_plane, nqs, ch0
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: q_mesh, d2y_ch, q0, dq0_drho, &
                                                               dq0_dgradrho, u_pl
         INTEGER(KIND=C_INT8_T), DIMENSION(*), INTENT(IN)   :: bin8
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: potential, hpot
      END SUBROUTINE cp2k_vdw_accum_pot_plane_b8
      SUBROUTINE cp2k_vdw_spline_theta_plane_k2(n_plane, nqs, ch0, q_mesh, d2y_ch0, d2y_ch1, &
                                                   q0, rho, bin8, r_pl0, r_pl1) &
         BIND(C, name="cp2k_vdw_spline_theta_plane_k2")
         IMPORT :: C_DOUBLE, C_INT, C_INT8_T
         INTEGER(KIND=C_INT), VALUE                         :: n_plane, nqs, ch0
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: q_mesh, d2y_ch0, d2y_ch1, q0, rho
         INTEGER(KIND=C_INT8_T), DIMENSION(*), INTENT(IN)   :: bin8
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: r_pl0, r_pl1
      END SUBROUTINE cp2k_vdw_spline_theta_plane_k2
      SUBROUTINE cp2k_vdw_accum_pot_plane_k2(n_plane, nqs, ch0, q_mesh, d2y_ch0, d2y_ch1, q0, &
                                                dq0_drho, dq0_dgradrho, bin8, u_pl0, u_pl1, &
                                                potential, hpot) &
         BIND(C, name="cp2k_vdw_accum_pot_plane_k2")
         IMPORT :: C_DOUBLE, C_INT, C_INT8_T
         INTEGER(KIND=C_INT), VALUE                         :: n_plane, nqs, ch0
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: q_mesh, d2y_ch0, d2y_ch1, q0, &
                                                               dq0_drho, dq0_dgradrho, u_pl0, u_pl1
         INTEGER(KIND=C_INT8_T), DIMENSION(*), INTENT(IN)   :: bin8
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: potential, hpot
      END SUBROUTINE cp2k_vdw_accum_pot_plane_k2
      SUBROUTINE cp2k_vdw_spline_theta_plane_k4(n_plane, nqs, ch0, q_mesh, d2y_ch0, d2y_ch1, &
                                                d2y_ch2, d2y_ch3, q0, rho, bin8, r_pl0, r_pl1, &
                                                r_pl2, r_pl3) &
         BIND(C, name="cp2k_vdw_spline_theta_plane_k4")
         IMPORT :: C_DOUBLE, C_INT, C_INT8_T
         INTEGER(KIND=C_INT), VALUE                         :: n_plane, nqs, ch0
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: q_mesh, d2y_ch0, d2y_ch1, d2y_ch2, &
                                                               d2y_ch3, q0, rho
         INTEGER(KIND=C_INT8_T), DIMENSION(*), INTENT(IN)   :: bin8
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: r_pl0, r_pl1, r_pl2, r_pl3
      END SUBROUTINE cp2k_vdw_spline_theta_plane_k4
      SUBROUTINE cp2k_vdw_accum_pot_plane_k4(n_plane, nqs, ch0, q_mesh, d2y_ch0, d2y_ch1, &
                                             d2y_ch2, d2y_ch3, q0, dq0_drho, dq0_dgradrho, bin8, &
                                             u_pl0, u_pl1, u_pl2, u_pl3, potential, hpot) &
         BIND(C, name="cp2k_vdw_accum_pot_plane_k4")
         IMPORT :: C_DOUBLE, C_INT, C_INT8_T
         INTEGER(KIND=C_INT), VALUE                         :: n_plane, nqs, ch0
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: q_mesh, d2y_ch0, d2y_ch1, d2y_ch2, &
                                                               d2y_ch3, q0, dq0_drho, &
                                                               dq0_dgradrho, u_pl0, u_pl1, u_pl2, &
                                                               u_pl3
         INTEGER(KIND=C_INT8_T), DIMENSION(*), INTENT(IN)   :: bin8
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: potential, hpot
      END SUBROUTINE cp2k_vdw_accum_pot_plane_k4
      SUBROUTINE cp2k_vdw_interp_kernel(n, a, b, c, d, k_lo, k_hi, d2_lo, d2_hi, kernel_of_k) &
         BIND(C, name="cp2k_vdw_interp_kernel")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: n
         REAL(KIND=C_DOUBLE), VALUE                         :: a, b, c, d
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: k_lo, k_hi, d2_lo, d2_hi
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: kernel_of_k
      END SUBROUTINE cp2k_vdw_interp_kernel
      SUBROUTINE cp2k_vdw_get_q0_vdw(n, q_cut, q_min, Z_ab, epsr_in, total_rho, gx, gy, gz, &
                                     q0, dq0_drho, dq0_dgradrho) &
         BIND(C, name="cp2k_vdw_get_q0_vdw")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: n
         REAL(KIND=C_DOUBLE), VALUE                         :: q_cut, q_min, Z_ab, epsr_in
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: total_rho, gx, gy, gz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: q0, dq0_drho, dq0_dgradrho
      END SUBROUTINE cp2k_vdw_get_q0_vdw
#if defined(__FFTW3)
      SUBROUTINE cp2k_vdw_x_fft_fw_chunk(nx, pitch_loc, r0, nb, plan, sbuf_h, g_2d, scratch_a) &
         BIND(C, name="cp2k_vdw_x_fft_fw_chunk")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, pitch_loc, r0, nb
         TYPE(C_PTR), VALUE                                 :: plan
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: sbuf_h
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: g_2d, scratch_a
      END SUBROUTINE cp2k_vdw_x_fft_fw_chunk
      SUBROUTINE cp2k_vdw_x_fft_bw_chunk(nx, pitch_loc, r0, nb, plan, g_2d, sbuf_h, &
                                         scratch_a, scratch_b) &
         BIND(C, name="cp2k_vdw_x_fft_bw_chunk")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, pitch_loc, r0, nb
         TYPE(C_PTR), VALUE                                 :: plan
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: g_2d
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: sbuf_h, scratch_a, scratch_b
      END SUBROUTINE cp2k_vdw_x_fft_bw_chunk
      SUBROUTINE cp2k_vdw_x_fft_fw_chunk_pe(nx, pitch_loc, r0, nb, num_pe, x_cnt, x_off, rcount, &
                                            rdispl, kc, k_ch, plan, sbuf_h, g_2d, scratch_a) &
         BIND(C, name="cp2k_vdw_x_fft_fw_chunk_pe")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, pitch_loc, r0, nb, num_pe, kc, &
                                                               k_ch
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: x_cnt, x_off, rcount, rdispl
         TYPE(C_PTR), VALUE                                 :: plan
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: sbuf_h
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: g_2d, scratch_a
      END SUBROUTINE cp2k_vdw_x_fft_fw_chunk_pe
      SUBROUTINE cp2k_vdw_x_fft_bw_chunk_pe(nx, nray_loc, pitch_loc, r0, nb, num_pe, x_cnt, x_off, &
                                            rcount, rdispl, kc, k_ch, plan, g_2d, sbuf_h, &
                                            scratch_a, scratch_b) &
         BIND(C, name="cp2k_vdw_x_fft_bw_chunk_pe")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, nray_loc, pitch_loc, r0, nb, &
                                                               num_pe, kc, k_ch
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: x_cnt, x_off, rcount, rdispl
         TYPE(C_PTR), VALUE                                 :: plan
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: g_2d
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: sbuf_h, scratch_a, scratch_b
      END SUBROUTINE cp2k_vdw_x_fft_bw_chunk_pe
      SUBROUTINE cp2k_vdw_x_fft_fw_chunk_pe_2ch(nx, pitch_loc, r0, nb, num_pe, x_cnt, x_off, &
                                                rcount, rdispl, plan, sbuf_h, g_2d_0, g_2d_1, &
                                                scratch_a) &
         BIND(C, name="cp2k_vdw_x_fft_fw_chunk_pe_2ch")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, pitch_loc, r0, nb, num_pe
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: x_cnt, x_off, rcount, rdispl
         TYPE(C_PTR), VALUE                                 :: plan
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: sbuf_h
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: g_2d_0, g_2d_1, scratch_a
      END SUBROUTINE cp2k_vdw_x_fft_fw_chunk_pe_2ch
      SUBROUTINE cp2k_vdw_x_fft_bw_chunk_pe_2ch(nx, nray_loc, pitch_loc, r0, nb, num_pe, x_cnt, &
                                                x_off, rcount, rdispl, plan, g_2d_0, g_2d_1, &
                                                sbuf_h, scratch_a, scratch_b) &
         BIND(C, name="cp2k_vdw_x_fft_bw_chunk_pe_2ch")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, nray_loc, pitch_loc, r0, nb, &
                                                               num_pe
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: x_cnt, x_off, rcount, rdispl
         TYPE(C_PTR), VALUE                                 :: plan
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: g_2d_0, g_2d_1
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: sbuf_h, scratch_a, scratch_b
      END SUBROUTINE cp2k_vdw_x_fft_bw_chunk_pe_2ch
      SUBROUTINE cp2k_vdw_x_fft_fw_chunk_contig(nx, pitch_loc, r0, nb, kc, k_ch, plan, sbuf_h, &
                                                g_2d, scratch_a) &
         BIND(C, name="cp2k_vdw_x_fft_fw_chunk_contig")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, pitch_loc, r0, nb, kc, k_ch
         TYPE(C_PTR), VALUE                                 :: plan
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: sbuf_h
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: g_2d, scratch_a
      END SUBROUTINE cp2k_vdw_x_fft_fw_chunk_contig
      SUBROUTINE cp2k_vdw_x_fft_bw_chunk_contig(nx, nray_loc, pitch_loc, r0, nb, kc, k_ch, plan, &
                                                g_2d, sbuf_h, scratch_a, scratch_b) &
         BIND(C, name="cp2k_vdw_x_fft_bw_chunk_contig")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, nray_loc, pitch_loc, r0, nb, &
                                                               kc, k_ch
         TYPE(C_PTR), VALUE                                 :: plan
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: g_2d
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: sbuf_h, scratch_a, scratch_b
      END SUBROUTINE cp2k_vdw_x_fft_bw_chunk_contig
      FUNCTION cp2k_vdw_get_k4_rpl_scratch(nthreads, n_plane, plane_stride_out) RESULT(p) &
         BIND(C, name="cp2k_vdw_get_k4_rpl_scratch")
         IMPORT :: C_INT32_T, C_INT64_T, C_PTR
         INTEGER(KIND=C_INT32_T), VALUE                     :: nthreads
         INTEGER(KIND=C_INT64_T), VALUE                     :: n_plane
         INTEGER(KIND=C_INT64_T), INTENT(OUT)               :: plane_stride_out
         TYPE(C_PTR)                                        :: p
      END FUNCTION cp2k_vdw_get_k4_rpl_scratch
#endif
      SUBROUTINE cp2k_vdw_pack_rtile_plane(num_pe, ix0, idir0, nray_h, pitch_rt_h, ray_off, sd3, &
                                           c_flat, rr_h) &
         BIND(C, name="cp2k_vdw_pack_rtile_plane")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: num_pe, ix0, idir0
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: nray_h, pitch_rt_h, ray_off, sd3
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: c_flat
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: rr_h
      END SUBROUTINE cp2k_vdw_pack_rtile_plane
      SUBROUTINE cp2k_vdw_unpack_plane(num_pe, ix0, nray_h, pitch_h, ray_off, sdispl, rr_h, &
                                       c_flat) &
         BIND(C, name="cp2k_vdw_unpack_plane")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: num_pe, ix0
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: nray_h, pitch_h, ray_off, sdispl
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: rr_h
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: c_flat
      END SUBROUTINE cp2k_vdw_unpack_plane
      SUBROUTINE cp2k_vdw_pack_plane_2ch(num_pe, ix0, k_ch, nray_h, pitch_h, ray_off, scount, &
                                         sdispl, c_flat, rr_h) &
         BIND(C, name="cp2k_vdw_pack_plane_2ch")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: num_pe, ix0, k_ch
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: nray_h, pitch_h, ray_off, scount, &
                                                               sdispl
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: c_flat
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: rr_h
      END SUBROUTINE cp2k_vdw_pack_plane_2ch
      SUBROUTINE cp2k_vdw_unpack_plane_2ch(num_pe, ix0, k_ch, nray_h, pitch_h, ray_off, scount, &
                                           sdispl, rr_h, c_flat) &
         BIND(C, name="cp2k_vdw_unpack_plane_2ch")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: num_pe, ix0, k_ch
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: nray_h, pitch_h, ray_off, scount, &
                                                               sdispl
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: rr_h
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: c_flat
      END SUBROUTINE cp2k_vdw_unpack_plane_2ch
      SUBROUTINE cp2k_vdw_pack_plane_contig(num_pe, ix0, kc, k_ch, nray_h, pitch_h, ray_off, &
                                            sdispl, c_flat, rr_h) &
         BIND(C, name="cp2k_vdw_pack_plane_contig")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: num_pe, ix0, kc, k_ch
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: nray_h, pitch_h, ray_off, sdispl
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: c_flat
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: rr_h
      END SUBROUTINE cp2k_vdw_pack_plane_contig
      SUBROUTINE cp2k_vdw_unpack_plane_contig(num_pe, ix0, kc, k_ch, nray_h, pitch_h, ray_off, &
                                              sdispl, rr_h, c_flat) &
         BIND(C, name="cp2k_vdw_unpack_plane_contig")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: num_pe, ix0, kc, k_ch
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: nray_h, pitch_h, ray_off, sdispl
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: rr_h
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: c_flat
      END SUBROUTINE cp2k_vdw_unpack_plane_contig
      SUBROUTINE cp2k_vdw_transpose_xyz_to_zyx(nx_loc, ny, nz, src_xyz, dst_zyx) &
         BIND(C, name="cp2k_vdw_transpose_xyz_to_zyx")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nx_loc, ny, nz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: src_xyz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: dst_zyx
      END SUBROUTINE cp2k_vdw_transpose_xyz_to_zyx
      SUBROUTINE cp2k_vdw_transpose_xyz_sum2_to_zyx(nx_loc, ny, nz, src1_xyz, src2_xyz, dst_zyx) &
         BIND(C, name="cp2k_vdw_transpose_xyz_sum2_to_zyx")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nx_loc, ny, nz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: src1_xyz, src2_xyz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: dst_zyx
      END SUBROUTINE cp2k_vdw_transpose_xyz_sum2_to_zyx
      SUBROUTINE cp2k_vdw_transpose_xyz_add_to_zyx(nx_loc, ny, nz, src_xyz, dst_zyx) &
         BIND(C, name="cp2k_vdw_transpose_xyz_add_to_zyx")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nx_loc, ny, nz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: src_xyz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: dst_zyx
      END SUBROUTINE cp2k_vdw_transpose_xyz_add_to_zyx
      SUBROUTINE cp2k_vdw_transpose_zyx_add_to_xyz(nx_loc, ny, nz, src_zyx, dst_xyz) &
         BIND(C, name="cp2k_vdw_transpose_zyx_add_to_xyz")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nx_loc, ny, nz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: src_zyx
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: dst_xyz
      END SUBROUTINE cp2k_vdw_transpose_zyx_add_to_xyz
      SUBROUTINE cp2k_vdw_transpose_xyz3_to_zyx3(nx_loc, ny, nz, src0_xyz, src1_xyz, src2_xyz, &
                                                 dst0_zyx, dst1_zyx, dst2_zyx) &
         BIND(C, name="cp2k_vdw_transpose_xyz3_to_zyx3")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nx_loc, ny, nz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: src0_xyz, src1_xyz, src2_xyz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: dst0_zyx, dst1_zyx, dst2_zyx
      END SUBROUTINE cp2k_vdw_transpose_xyz3_to_zyx3
      SUBROUTINE cp2k_vdw_transpose_zyx2_add_to_xyz(nx_loc, ny, nz, src0_zyx, src1_zyx, &
                                                  dst0_xyz, dst1_xyz) &
         BIND(C, name="cp2k_vdw_transpose_zyx2_add_to_xyz")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: nx_loc, ny, nz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: src0_zyx, src1_zyx
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: dst0_xyz, dst1_xyz
      END SUBROUTINE cp2k_vdw_transpose_zyx2_add_to_xyz
      SUBROUTINE cp2k_vdw_add_out_plane(n, a, b, out) BIND(C, name="cp2k_vdw_add_out_plane")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: n
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: a, b
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: out
      END SUBROUTINE cp2k_vdw_add_out_plane
      SUBROUTINE cp2k_vdw_add_inplace_plane(n, out, src) &
         BIND(C, name="cp2k_vdw_add_inplace_plane")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: n
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: out
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: src
      END SUBROUTINE cp2k_vdw_add_inplace_plane
      SUBROUTINE cp2k_vdw_mul_plane(n, a, b, out) BIND(C, name="cp2k_vdw_mul_plane")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: n
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: a, b
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: out
      END SUBROUTINE cp2k_vdw_mul_plane
      SUBROUTINE cp2k_vdw_fma_plane(n, hpot, drho, flux, out) &
         BIND(C, name="cp2k_vdw_fma_plane")
         IMPORT :: C_DOUBLE, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: n
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: hpot, drho, flux
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: out
      END SUBROUTINE cp2k_vdw_fma_plane
      FUNCTION cp2k_hpc_vdw_energy_half_workspace_bytes(nx, nqs, nthreads) RESULT(nbytes) &
         BIND(C, name="cp2k_hpc_vdw_energy_half_workspace_bytes")
         IMPORT :: C_INT32_T, C_INT64_T, C_SIZE_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: nx, nqs
         INTEGER(KIND=C_INT32_T), VALUE                     :: nthreads
         INTEGER(KIND=C_SIZE_T)                             :: nbytes
      END FUNCTION cp2k_hpc_vdw_energy_half_workspace_bytes
      FUNCTION cp2k_hpc_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc, &
                                         nqs, nr_points, dk, b2, inv_N, energy_only, &
                                         kernel_ptr, d2phi_ptr, thetas_h, workspace, &
                                         workspace_elems, e_acc_out) RESULT(status) &
         BIND(C, name="cp2k_hpc_vdw_energy_half")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT32_T, C_INT64_T, C_PTR
         INTEGER(KIND=C_INT64_T), VALUE                     :: nx, ny, nz, nz_h, nray_loc, &
                                                               nray_alloc, ray_off_loc, nqs, nr_points
         REAL(KIND=C_DOUBLE), VALUE                         :: dk, inv_N
         REAL(KIND=C_DOUBLE), DIMENSION(3), INTENT(IN)      :: b2
         INTEGER(KIND=C_INT32_T), VALUE                     :: energy_only
         TYPE(C_PTR), VALUE                                 :: kernel_ptr, d2phi_ptr
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(INOUT) :: thetas_h
         TYPE(C_PTR), VALUE                                 :: workspace
         INTEGER(KIND=C_INT64_T), VALUE                     :: workspace_elems
         REAL(KIND=C_DOUBLE), INTENT(OUT)                   :: e_acc_out
         INTEGER(KIND=C_INT32_T)                            :: status
      END FUNCTION cp2k_hpc_vdw_energy_half
      FUNCTION cp2k_hpc_vdw_get_persist_ws() RESULT(v) &
         BIND(C, name="cp2k_hpc_vdw_get_persist_ws")
         IMPORT :: C_INT32_T
         INTEGER(KIND=C_INT32_T)                            :: v
      END FUNCTION cp2k_hpc_vdw_get_persist_ws
      FUNCTION cp2k_hpc_vdw_get_persist_thetas() RESULT(v) &
         BIND(C, name="cp2k_hpc_vdw_get_persist_thetas")
         IMPORT :: C_INT32_T
         INTEGER(KIND=C_INT32_T)                            :: v
      END FUNCTION cp2k_hpc_vdw_get_persist_thetas
      FUNCTION cp2k_hpc_vdw_get_batch() RESULT(v) &
         BIND(C, name="cp2k_hpc_vdw_get_batch")
         IMPORT :: C_INT32_T
         INTEGER(KIND=C_INT32_T)                            :: v
      END FUNCTION cp2k_hpc_vdw_get_batch
      SUBROUTINE cp2k_hpc_vdw_q0_bin(n, nqs, compute_bw, q_cut, q_min, Z_ab, epsr_c, q_mesh, &
                                      rho, gx, gy, gz, q0, dq0_drho, dq0_dgradrho, bin8_fw, &
                                      bin8_bw) &
         BIND(C, name="cp2k_hpc_vdw_q0_bin")
         IMPORT :: C_DOUBLE, C_INT32_T, C_INT8_T
         INTEGER(KIND=C_INT32_T), VALUE                     :: n, nqs, compute_bw
         REAL(KIND=C_DOUBLE), VALUE                         :: q_cut, q_min, Z_ab, epsr_c
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: q_mesh, rho, gx, gy, gz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: q0, dq0_drho, dq0_dgradrho
         INTEGER(KIND=C_INT8_T), DIMENSION(*), INTENT(OUT)  :: bin8_fw, bin8_bw
      END SUBROUTINE cp2k_hpc_vdw_q0_bin
      SUBROUTINE cp2k_hpc_vdw_rtile_fw_gather(nx, nrt, it, bcur, r_tile, sbuf_ri, tmp_a_ri) &
         BIND(C, name="cp2k_hpc_vdw_rtile_fw_gather")
         IMPORT :: C_INT32_T, C_PTR
         INTEGER(KIND=C_INT32_T), VALUE                     :: nx, nrt, it, bcur, r_tile
         TYPE(C_PTR), VALUE                                 :: sbuf_ri, tmp_a_ri
      END SUBROUTINE cp2k_hpc_vdw_rtile_fw_gather
      SUBROUTINE cp2k_hpc_vdw_div_hpot_accum_tile(nx, ny, nz_h, r_tile, rcur, ir0, ray_off_self, &
                                                   nyq_x, nyq_y, nyq_z, b_vec, inv_N, tb_ri, div_h_ri) &
         BIND(C, name="cp2k_hpc_vdw_div_hpot_accum_tile")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT32_T
         INTEGER(KIND=C_INT32_T), VALUE                     :: nx, ny, nz_h, r_tile, rcur, ir0, &
                                                               ray_off_self, nyq_x, nyq_y, nyq_z
         REAL(KIND=C_DOUBLE), DIMENSION(9), INTENT(IN)      :: b_vec
         REAL(KIND=C_DOUBLE), VALUE                         :: inv_N
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: tb_ri
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: div_h_ri
      END SUBROUTINE cp2k_hpc_vdw_div_hpot_accum_tile
   END INTERFACE

! **************************************************************************************************

CONTAINS

! **************************************************************************************************
!> \brief ...
!> \param dispersion_env ...
!> \param para_env ...
! **************************************************************************************************
   SUBROUTINE qs_dispersion_nonloc_init(dispersion_env, para_env)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      TYPE(mp_para_env_type), POINTER                    :: para_env

      CHARACTER(len=*), PARAMETER :: routineN = 'qs_dispersion_nonloc_init'

      CHARACTER(LEN=default_path_length)                 :: filename
      INTEGER                                            :: funit, handle, nqs, nr_points, q1_i, q2_i
      INTEGER(KIND=int_8)                                :: max_table_size, nqs2, nqs8, nr_pts8, &
                                                            table_size, vdw_type
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: phi

      CALL timeset(routineN, handle)

      SELECT CASE (dispersion_env%nl_type)
      CASE DEFAULT
         CPABORT("Unknown vdW-DF functional")
      CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
         CALL cite_reference(Dion2004)
      CASE (vdw_nl_RVV10)
         CALL cite_reference(Sabatini2013)
      END SELECT
      CALL cite_reference(RomanPerez2009)

      vdw_type = dispersion_env%type
      SELECT CASE (vdw_type)
      CASE DEFAULT
         ! do nothing
      CASE (xc_vdw_fun_nonloc)
         ! setup information on non local functionals
         filename = dispersion_env%kernel_file_name
         IF (para_env%is_source()) THEN
            ! Read the kernel information from file "filename"
            CALL open_file(file_name=filename, unit_number=funit, file_form="FORMATTED")
            READ (funit, *) nqs, nr_points
            READ (funit, *) dispersion_env%r_max
         END IF
         CALL para_env%bcast(nqs)
         CPASSERT(nqs >= 2)
         CALL para_env%bcast(nr_points)
         CPASSERT(nr_points >= 0)
         max_table_size = INT(HUGE(0), KIND=int_8)
         nqs8 = INT(nqs, KIND=int_8)
         nr_pts8 = INT(nr_points, KIND=int_8) + 1_int_8
         CPASSERT(nqs8 <= max_table_size/nqs8)
         nqs2 = nqs8*nqs8
         CPASSERT(nr_pts8 <= max_table_size/nqs2)
         table_size = nqs2*nr_pts8
         CPASSERT(table_size <= max_table_size)
         CALL para_env%bcast(dispersion_env%r_max)
         ALLOCATE (dispersion_env%q_mesh(nqs), dispersion_env%kernel(nqs, nqs, 0:nr_points), &
                   dispersion_env%d2phi_dk2(nqs, nqs, 0:nr_points))
         dispersion_env%nqs = nqs
         dispersion_env%nr_points = nr_points
         IF (para_env%is_source()) THEN
            ALLOCATE (phi(0:nr_points))
            !! Read in the values of the q points used to generate this kernel
            READ (funit, "(1p, 4e23.14)") dispersion_env%q_mesh
            !! For each pair of q values, read in the function phi_q1_q2(k).
            !! That is, the fourier transformed kernel function assuming q1 and q2
            !! for all the values of r used.
            DO q1_i = 1, nqs
               DO q2_i = 1, q1_i
                  READ (funit, "(1p, 4e23.14)") phi
                  dispersion_env%kernel(q1_i, q2_i, 0:nr_points) = phi
                  dispersion_env%kernel(q2_i, q1_i, 0:nr_points) = phi
               END DO
            END DO
            !! Again, for each pair of q values (q1 and q2), read in the value
            !! of the second derivative of the above mentiond Fourier transformed
            !! kernel function phi_alpha_beta(k).  These are used for spline
            !! interpolation of the Fourier transformed kernel.
            DO q1_i = 1, nqs
               DO q2_i = 1, q1_i
                  READ (funit, "(1p, 4e23.14)") phi
                  dispersion_env%d2phi_dk2(q1_i, q2_i, 0:nr_points) = phi
                  dispersion_env%d2phi_dk2(q2_i, q1_i, 0:nr_points) = phi
               END DO
            END DO
            CALL close_file(unit_number=funit)
            DEALLOCATE (phi)
         END IF
         CALL para_env%bcast(dispersion_env%q_mesh)
         CALL para_env%bcast(dispersion_env%kernel)
         CALL para_env%bcast(dispersion_env%d2phi_dk2)
         ! 2nd derivates for interpolation
         ALLOCATE (dispersion_env%d2y_dx2(nqs, nqs))
         CALL initialize_spline_interpolation(dispersion_env%q_mesh, dispersion_env%d2y_dx2)
         !
         dispersion_env%q_cut = dispersion_env%q_mesh(nqs)
         dispersion_env%q_min = dispersion_env%q_mesh(1)
         dispersion_env%dk = 2.0_dp*pi/dispersion_env%r_max

      END SELECT

      CALL timestop(handle)

   END SUBROUTINE qs_dispersion_nonloc_init

! **************************************************************************************************
!> \brief Calculates the non-local vdW functional using the method of Soler
!>        For spin polarized cases we use E(a,b) = E(a+b), i.e. total density
!> \param vxc_rho ...
!> \param rho_r ...
!> \param rho_g ...
!> \param edispersion ...
!> \param dispersion_env ...
!> \param energy_only ...
!> \param pw_pool ...
!> \param xc_pw_pool ...
!> \param para_env ...
!> \param virial ...
!> \param drho_tot optional gradient of the total density, as computed for the XC functional
!>        on the same grid from rho_g (XC_DERIV PW, no smoothing, no core density), in the
!>        storage order of the local grid; if allocated it is used (and deallocated) instead
!>        of transforming the gradient again
!> \param rho_r_valid optional explicit flag asserting that rho_r is valid, unsmoothed, NLCC-free,
!>        and co-sourced with rho_g on the same grid (enables skipping rho_tot_g -> tmp_r BWFFT)
! **************************************************************************************************
! **************************************************************************************************
!> \brief Returns .TRUE. when calculate_dispersion_nonloc_r2c_opt can consume deferred XC GGA flux.
! **************************************************************************************************
   FUNCTION qs_dispersion_nonloc_can_fuse_xc(dispersion_env, grid, para_env, nspin) RESULT(ok)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(mp_para_env_type), POINTER                    :: para_env
      INTEGER, INTENT(IN)                                :: nspin
      LOGICAL                                            :: ok

#if defined(__FFTW3) && !(defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW))
      INTEGER                                            :: batch_cfg, fft_type_cur, flag_ok, &
                                                            nl_type, nx_loc, ny, nz, plan_style_cur
      INTEGER(KIND=int_8)                                :: max_int4, np_r2c_8
      LOGICAL                                            :: alltoall_sgl_cur

      ok = .FALSE.
      IF (.NOT. ASSOCIATED(dispersion_env) .OR. .NOT. ASSOCIATED(grid) .OR. &
          .NOT. ASSOCIATED(para_env)) RETURN
      IF (nspin /= 1 .AND. nspin /= 2) RETURN

      nl_type = dispersion_env%nl_type
      IF (nl_type /= vdw_nl_DRSLL .AND. nl_type /= vdw_nl_LMKLL) RETURN

      CALL fft_get_config(ftype=fft_type_cur, a2a_sgl=alltoall_sgl_cur, pstyle=plan_style_cur)
      nx_loc = grid%npts_local(1); ny = grid%npts(2); nz = grid%npts(3)
      np_r2c_8 = INT(nx_loc, KIND=int_8)*INT(ny, KIND=int_8)*INT(nz, KIND=int_8)
      max_int4 = INT(HUGE(0), KIND=int_8)

      ok = (cp2k_hpc_vdw_get_persist_ws() /= 0_C_INT32_T) .AND. &
           (fft_type_cur == 3) .AND. (.NOT. alltoall_sgl_cur) .AND. &
           (np_r2c_8 <= max_int4) .AND. &
           grid%orthorhombic .AND. (grid%grid_span == FULLSPACE) .AND. (.NOT. grid%spherical) .AND. &
           (grid%para%mode == PW_MODE_DISTRIBUTED) .AND. (.NOT. grid%para%blocked) .AND. &
           (grid%para%group%num_pe == para_env%num_pe)
      IF (ok .AND. nx_loc > 0) THEN
         ok = (grid%npts_local(2) == ny) .AND. (grid%npts_local(3) == nz)
      END IF
      flag_ok = MERGE(1, 0, ok)
      CALL grid%para%group%min(flag_ok)
      ok = (flag_ok == 1)
      IF (.NOT. ok) RETURN

      ! Ensure R2C plan exists so UKS B=2 and INT32 MPI overflow limits are checked identically
      CALL vdw_r2c_plan_ensure(dispersion_env%r2c_plan, grid, plan_style_cur, dispersion_env%nqs)
      IF (nspin == 2) THEN
         batch_cfg = INT(cp2k_hpc_vdw_get_batch())
         ok = (batch_cfg >= 2) .AND. (dispersion_env%nqs >= 2) .AND. &
              (dispersion_env%r2c_plan%k_eff == 2) .AND. &
              (3_int_8*INT(dispersion_env%r2c_plan%send_total_rt, KIND=int_8) <= max_int4) .AND. &
              (3_int_8*INT(dispersion_env%r2c_plan%recv_total_rt, KIND=int_8) <= max_int4)
         flag_ok = MERGE(1, 0, ok)
         CALL grid%para%group%min(flag_ok)
         ok = (flag_ok == 1)
      END IF
#else
      ok = .FALSE.
      MARK_USED(dispersion_env)
      MARK_USED(grid)
      MARK_USED(para_env)
      MARK_USED(nspin)
#endif
   END FUNCTION qs_dispersion_nonloc_can_fuse_xc

   SUBROUTINE calculate_dispersion_nonloc(vxc_rho, rho_r, rho_g, edispersion, &
                                          dispersion_env, energy_only, pw_pool, xc_pw_pool, para_env, virial, &
                                          drho_tot, rho_r_valid, xc_div_handoff)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: vxc_rho, rho_r
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      REAL(KIND=dp), INTENT(OUT)                         :: edispersion
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      LOGICAL, INTENT(IN)                                :: energy_only
      TYPE(pw_pool_type), POINTER                        :: pw_pool, xc_pw_pool
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(virial_type), OPTIONAL, POINTER               :: virial
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :), &
         INTENT(INOUT), OPTIONAL                         :: drho_tot
      LOGICAL, INTENT(IN), OPTIONAL                      :: rho_r_valid
      TYPE(xc_div_handoff_type), INTENT(IN), OPTIONAL    :: xc_div_handoff

      CHARACTER(LEN=*), PARAMETER :: routineN = 'calculate_dispersion_nonloc'
      INTEGER, DIMENSION(3, 3), PARAMETER :: nd = RESHAPE([1, 0, 0, 0, 1, 0, 0, 0, 1], [3, 3])

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: rr_h, sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :, :), POINTER                     :: thetas_h
      INTEGER                                            :: fft_type_cur, handle, i, i_grid, idir, &
                                                            ispin, ix, k_eff, nl_type, np, nspin, &
                                                            nx_loc, ny, nz, plan_style_cur, s, tid
      INTEGER(int_4), ALLOCATABLE                        :: spline_bin(:)
      INTEGER(int_4), ALLOCATABLE, DIMENSION(:, :, :), &
         TARGET                                          :: spline_bin_t
      INTEGER(int_4), CONTIGUOUS, DIMENSION(:), POINTER  :: spline_bin_t1d
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :), TARGET                      :: spline_bin8_t
      INTEGER(KIND=C_INT8_T), CONTIGUOUS, DIMENSION(:), &
         POINTER                                         :: spline_bin8_t1d
      INTEGER(KIND=int_8)                                :: np_8, np_r2c_8
      INTEGER, DIMENSION(1:3)                            :: hi, lo
      INTEGER, DIMENSION(1:4)                            :: iok_flags
      LOGICAL :: alltoall_sgl_cur, have_drho, my_rho_r_valid, same_xc_grid, stream_thetas, &
         use_direct_rho_r, use_r2c, use_virial
      REAL(KIND=dp)                                      :: b_value, beta, const, Ec_nl, sumnp
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: dq0_dgradrho, dq0_drho, hpot, potential, &
                                                            q0, rho
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: drho, thetas
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :, :), &
         TARGET                                          :: dq0_dgradrho_t, dq0_drho_t, hpot_t, &
                                                            potential_t, q0_t, rho_t
      REAL(KIND=dp), ALLOCATABLE, &
         DIMENSION(:, :, :, :), TARGET                   :: drho_t
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER   :: dq0_dgradrho_t1d, dq0_drho_t1d, q0_t1d, &
                                                            rho_t1d
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: drho_t2d
      REAL(KIND=dp), CONTIGUOUS, POINTER                 :: theta_r(:), tmp_r1d(:), vxc_r1d(:)
      TYPE(pw_c1d_gs_type)                               :: div_g, rho_tot_g, tmp_g, vxc_g
      TYPE(pw_c1d_gs_type), ALLOCATABLE, DIMENSION(:)    :: thetas_g
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(pw_r3d_rs_type)                               :: tmp_r, vxc_r
      TYPE(r2c_plane_buf_type), ALLOCATABLE, &
         DIMENSION(:)                                    :: pbuf

      CALL timeset(routineN, handle)

      CPASSERT(ASSOCIATED(rho_r))
      CPASSERT(ASSOCIATED(rho_g))
      CPASSERT(ASSOCIATED(pw_pool))

      IF (PRESENT(virial)) THEN
         use_virial = virial%pv_calculate .AND. (.NOT. virial%pv_numer)
      ELSE
         use_virial = .FALSE.
      END IF
      IF (use_virial) THEN
         CPASSERT(.NOT. energy_only)
      END IF
      IF (.NOT. energy_only) THEN
         CPASSERT(ASSOCIATED(vxc_rho))
      END IF

      nl_type = dispersion_env%nl_type
      stream_thetas = (.NOT. use_virial) .AND. (nl_type == vdw_nl_DRSLL .OR. nl_type == vdw_nl_LMKLL)

      b_value = dispersion_env%b_value
      beta = 0.03125_dp*(3.0_dp/(b_value**2.0_dp))**0.75_dp
      nspin = SIZE(rho_r)

      const = 1.0_dp/(3.0_dp*rootpi*b_value**1.5_dp)/(pi**0.75_dp)

      grid => pw_pool%pw_grid
      same_xc_grid = ASSOCIATED(xc_pw_pool)
      IF (same_xc_grid) same_xc_grid = ASSOCIATED(pw_pool%pw_grid, xc_pw_pool%pw_grid)
      IF (same_xc_grid) same_xc_grid = .NOT. grid%spherical

      have_drho = .FALSE.
      IF (PRESENT(drho_tot)) have_drho = ALLOCATED(drho_tot)
      my_rho_r_valid = .FALSE.
      IF (PRESENT(rho_r_valid)) my_rho_r_valid = rho_r_valid

      lo(:) = grid%bounds_local(1, :)
      hi(:) = grid%bounds_local(2, :)
      nx_loc = grid%npts_local(1)
      ny = grid%npts(2)
      nz = grid%npts(3)
      np_8 = PRODUCT(INT(grid%npts_local, KIND=int_8))
      np_r2c_8 = INT(nx_loc, KIND=int_8)*INT(ny, KIND=int_8)*INT(nz, KIND=int_8)
      CPASSERT(np_8 <= INT(HUGE(0), KIND=int_8))
      np = INT(np_8)

      use_r2c = .FALSE.
      use_direct_rho_r = .FALSE.
      fft_type_cur = 0
      alltoall_sgl_cur = .FALSE.
      plan_style_cur = 1
      CALL fft_get_config(ftype=fft_type_cur, a2a_sgl=alltoall_sgl_cur, pstyle=plan_style_cur)
      ! ALLTOALL_SGL uses single-precision FFT alltoall; disable linear-combination FFT shortcuts
      IF (alltoall_sgl_cur) have_drho = .FALSE.
#if defined(__FFTW3) && !(defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW))
      use_r2c = (fft_type_cur == 3) .AND. (.NOT. alltoall_sgl_cur) .AND. &
                (np_r2c_8 <= INT(HUGE(0), KIND=int_8)) .AND. &
                grid%orthorhombic .AND. (grid%grid_span == FULLSPACE) .AND. (.NOT. grid%spherical) .AND. &
                (grid%para%mode == PW_MODE_DISTRIBUTED) .AND. (.NOT. grid%para%blocked) .AND. &
                (grid%para%group%num_pe == para_env%num_pe) .AND. &
                stream_thetas .AND. same_xc_grid
      IF (use_r2c .AND. nx_loc > 0) THEN
         use_r2c = (grid%npts_local(2) == ny) .AND. (grid%npts_local(3) == nz)
      END IF
      use_direct_rho_r = use_r2c .AND. have_drho .AND. same_xc_grid .AND. my_rho_r_valid .AND. &
                         (nspin == 1 .OR. nspin == 2)
      IF (use_direct_rho_r) THEN
         DO ispin = 1, nspin
            IF (.NOT. ASSOCIATED(rho_r(ispin)%pw_grid, grid)) THEN
               use_direct_rho_r = .FALSE.
            ELSE IF (np > 0) THEN
               IF (ANY(LBOUND(rho_r(ispin)%array) /= lo) .OR. &
                   ANY(UBOUND(rho_r(ispin)%array) /= hi)) use_direct_rho_r = .FALSE.
            ELSE
               IF (SIZE(rho_r(ispin)%array) /= 0) use_direct_rho_r = .FALSE.
            END IF
         END DO
      END IF
#else
      MARK_USED(fft_type_cur)
      MARK_USED(alltoall_sgl_cur)
      MARK_USED(plan_style_cur)
      MARK_USED(tid)
#endif
      iok_flags(1) = MERGE(1, 0, use_r2c)
      iok_flags(2) = MERGE(1, 0, use_direct_rho_r)
      iok_flags(3) = MERGE(1, 0, have_drho)
      iok_flags(4) = MERGE(1, 0, cp2k_hpc_vdw_get_persist_ws() /= 0_C_INT32_T)
      CALL grid%para%group%min(iok_flags)
      use_r2c = (iok_flags(1) == 1)
      have_drho = (iok_flags(3) == 1)
      use_direct_rho_r = use_r2c .AND. have_drho .AND. (iok_flags(2) == 1)

      IF (use_r2c) THEN
         IF (iok_flags(4) == 1) THEN
            CALL calculate_dispersion_nonloc_r2c_opt( &
               vxc_rho, rho_r, rho_g, edispersion, dispersion_env, energy_only, &
               pw_pool, para_env, grid, plan_style_cur, use_direct_rho_r, have_drho, &
               lo, hi, drho_tot=drho_tot, xc_div_handoff=xc_div_handoff)
            CALL timestop(handle)
            RETURN
         END IF
         ALLOCATE (rho_t(nz, ny, nx_loc))
         ALLOCATE (drho_t(nz, ny, nx_loc, 3))
         CALL vdw_r2c_prepare_rho_drho(rho_r, rho_g, pw_pool, use_direct_rho_r, have_drho, &
                                       nx_loc, ny, nz, rho_t, drho_t, drho_tot=drho_tot)

         NULLIFY (rho_t1d, drho_t2d, q0_t1d, dq0_drho_t1d, dq0_dgradrho_t1d, spline_bin_t1d, &
                  spline_bin8_t1d)
         IF (energy_only) THEN
            ALLOCATE (q0_t(nz, ny, nx_loc))
            IF (np > 0) THEN
               rho_t1d(1:np) => rho_t
               drho_t2d(1:np, 1:3) => drho_t
               q0_t1d(1:np) => q0_t
               CALL get_q0_on_grid_eo_vdw(rho_t1d, drho_t2d, q0_t1d, dispersion_env)
               NULLIFY (rho_t1d, drho_t2d, q0_t1d)
            END IF
            DEALLOCATE (drho_t)
         ELSE
            ALLOCATE (q0_t(nz, ny, nx_loc), dq0_drho_t(nz, ny, nx_loc), dq0_dgradrho_t(nz, ny, nx_loc))
            IF (np > 0) THEN
               rho_t1d(1:np) => rho_t
               drho_t2d(1:np, 1:3) => drho_t
               q0_t1d(1:np) => q0_t
               dq0_drho_t1d(1:np) => dq0_drho_t
               dq0_dgradrho_t1d(1:np) => dq0_dgradrho_t
               CALL get_q0_on_grid_vdw(rho_t1d, drho_t2d, q0_t1d, dq0_drho_t1d, dq0_dgradrho_t1d, &
                                       dispersion_env)
               NULLIFY (rho_t1d, drho_t2d, q0_t1d, dq0_drho_t1d, dq0_dgradrho_t1d)
            END IF
         END IF

         CALL vdw_r2c_plan_ensure(dispersion_env%r2c_plan, grid, plan_style_cur, dispersion_env%nqs)
         ALLOCATE (spline_bin_t(nz, ny, nx_loc))
         ! int8 spline bins with vacuum sentinel if they can hold all intervals, int32 otherwise
         IF (dispersion_env%nqs <= 128) ALLOCATE (spline_bin8_t(nz, ny, nx_loc))
         IF (np > 0) THEN
            q0_t1d(1:np) => q0_t
            spline_bin_t1d(1:np) => spline_bin_t
            CALL spline_intervals(dispersion_env%q_mesh, q0_t1d, spline_bin_t1d)
            IF (ALLOCATED(spline_bin8_t)) THEN
               spline_bin8_t1d(1:np) => spline_bin8_t
               CALL spline_bins8_forward(dispersion_env%q_mesh, q0_t1d, spline_bin_t1d, spline_bin8_t1d)
               NULLIFY (spline_bin8_t1d)
            END IF
            NULLIFY (q0_t1d, spline_bin_t1d)
         END IF

         NULLIFY (rr_h, sbuf_h, thetas_h)
         k_eff = dispersion_env%r2c_plan%k_eff
         CALL fftw_alloc(rr_h, [MAX(1, k_eff*dispersion_env%r2c_plan%send_total)])
         IF (.NOT. ASSOCIATED(rr_h)) CPABORT("fftw_alloc failed for vdW rr_h buffer")
         CALL fftw_alloc(sbuf_h, [MAX(1, k_eff*dispersion_env%r2c_plan%recv_total)])
         IF (.NOT. ASSOCIATED(sbuf_h)) CPABORT("fftw_alloc failed for vdW sbuf_h buffer")
         CALL fftw_alloc(thetas_h, [dispersion_env%r2c_plan%nx, &
                                    dispersion_env%r2c_plan%nray_alloc, dispersion_env%nqs])
         IF (.NOT. ASSOCIATED(thetas_h)) CPABORT("fftw_alloc failed for vdW thetas_h buffer")
         ALLOCATE (pbuf(0:dispersion_env%r2c_plan%nthreads - 1))
         IF (nx_loc > 0) THEN
            DO tid = 0, dispersion_env%r2c_plan%nthreads - 1
               CALL fftw_alloc(pbuf(tid)%r_pl, [nz, ny])
               IF (.NOT. ASSOCIATED(pbuf(tid)%r_pl)) &
                  CPABORT("fftw_alloc failed for vdW r_pl buffer")
               IF (k_eff > 1) THEN
                  CALL fftw_alloc(pbuf(tid)%r_pl2, [nz, ny])
                  IF (.NOT. ASSOCIATED(pbuf(tid)%r_pl2)) &
                     CPABORT("fftw_alloc failed for vdW r_pl2 buffer")
               END IF
               CALL fftw_alloc(pbuf(tid)%c_pl, [dispersion_env%r2c_plan%nz_h, ny])
               IF (.NOT. ASSOCIATED(pbuf(tid)%c_pl)) &
                  CPABORT("fftw_alloc failed for vdW c_pl buffer")
            END DO
         END IF

         DO i = 1, dispersion_env%nqs, k_eff
            IF (MIN(k_eff, dispersion_env%nqs - i + 1) == 2) THEN
               CALL vdw_r2c_fw_2ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                   dispersion_env%d2y_dx2, q0_t, rho_t, spline_bin_t, &
                                   spline_bin8_t, i, pbuf, rr_h, sbuf_h, &
                                   thetas_h(:, :, i), thetas_h(:, :, i + 1))
            ELSE
               CALL vdw_r2c_fw_1ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                   dispersion_env%d2y_dx2, q0_t, rho_t, spline_bin_t, &
                                   spline_bin8_t, i, pbuf, rr_h, sbuf_h, thetas_h(:, :, i))
            END IF
         END DO
         ! Early free: rho_t is no longer needed after the forward theta sweep
         DEALLOCATE (rho_t)

         CALL vdW_energy_half(thetas_h, dispersion_env%r2c_plan, grid, dispersion_env, Ec_nl, energy_only)
         CALL para_env%sum(Ec_nl)
         edispersion = Ec_nl

         IF (energy_only) THEN
            CALL fftw_dealloc(thetas_h)
            DEALLOCATE (q0_t, spline_bin_t)
            IF (ALLOCATED(spline_bin8_t)) DEALLOCATE (spline_bin8_t)
         ELSE
            ALLOCATE (potential_t(nz, ny, nx_loc), hpot_t(nz, ny, nx_loc))
            IF (np > 0) THEN
               q0_t1d(1:np) => q0_t
               spline_bin_t1d(1:np) => spline_bin_t
               CALL spline_intervals_backward(dispersion_env%q_mesh, q0_t1d, spline_bin_t1d)
               IF (ALLOCATED(spline_bin8_t)) THEN
                  dq0_drho_t1d(1:np) => dq0_drho_t
                  dq0_dgradrho_t1d(1:np) => dq0_dgradrho_t
                  spline_bin8_t1d(1:np) => spline_bin8_t
                  CALL spline_bins8_backward(dispersion_env%q_mesh, q0_t1d, dq0_drho_t1d, &
                                             dq0_dgradrho_t1d, spline_bin_t1d, spline_bin8_t1d)
                  NULLIFY (dq0_drho_t1d, dq0_dgradrho_t1d, spline_bin8_t1d)
               END IF
               NULLIFY (q0_t1d, spline_bin_t1d)
            END IF
            IF (nx_loc > 0) THEN
!$OMP PARALLEL DO DEFAULT(NONE) NUM_THREADS(dispersion_env%r2c_plan%nthreads) &
!$OMP             SHARED(nx_loc, potential_t, hpot_t) PRIVATE(ix) SCHEDULE(STATIC)
               DO ix = 1, nx_loc
                  potential_t(:, :, ix) = 0.0_dp
                  hpot_t(:, :, ix) = 0.0_dp
               END DO
!$OMP END PARALLEL DO
            END IF
            DO i = 1, dispersion_env%nqs, k_eff
               IF (MIN(k_eff, dispersion_env%nqs - i + 1) == 2) THEN
                  CALL vdw_r2c_bw_2ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                      dispersion_env%d2y_dx2, q0_t, dq0_drho_t, dq0_dgradrho_t, &
                                      spline_bin_t, spline_bin8_t, i, thetas_h(:, :, i), &
                                      thetas_h(:, :, i + 1), sbuf_h, rr_h, pbuf, potential_t, &
                                      hpot_t)
               ELSE
                  CALL vdw_r2c_bw_1ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                      dispersion_env%d2y_dx2, q0_t, dq0_drho_t, dq0_dgradrho_t, &
                                      spline_bin_t, spline_bin8_t, i, thetas_h(:, :, i), sbuf_h, &
                                      rr_h, pbuf, potential_t, hpot_t)
               END IF
            END DO
            CALL fftw_dealloc(thetas_h)
            ! Early free: spline/q0 arrays are no longer needed before div(hpot * grad rho)
            DEALLOCATE (q0_t, dq0_drho_t, dq0_dgradrho_t, spline_bin_t)
            IF (ALLOCATED(spline_bin8_t)) DEALLOCATE (spline_bin8_t)

            ! -div(hpot * grad rho) in half-spectrum R2C/C2R, accumulated into potential_t
            CALL vdw_r2c_div_hpot(dispersion_env%r2c_plan, grid, hpot_t, drho_t, potential_t, &
                                  pbuf, rr_h, sbuf_h)
            DEALLOCATE (hpot_t, drho_t)

            ! Single tiled transpose back (nz, ny, nx_loc) -> (nx_loc, ny, nz), adding to vxc_rho
            CALL vdw_r2c_scatter_vxc(vxc_rho, potential_t, nx_loc, ny, nz, lo, hi)
            DEALLOCATE (potential_t)
         END IF

         IF (nx_loc > 0) THEN
            DO tid = 0, dispersion_env%r2c_plan%nthreads - 1
               CALL fftw_dealloc(pbuf(tid)%r_pl)
               IF (ASSOCIATED(pbuf(tid)%r_pl2)) CALL fftw_dealloc(pbuf(tid)%r_pl2)
               CALL fftw_dealloc(pbuf(tid)%c_pl)
            END DO
         END IF
         DEALLOCATE (pbuf)
         CALL fftw_dealloc(rr_h)
         CALL fftw_dealloc(sbuf_h)
         IF (ALLOCATED(rho_t)) DEALLOCATE (rho_t)
         IF (ALLOCATED(drho_t)) DEALLOCATE (drho_t)
         IF (ALLOCATED(q0_t)) DEALLOCATE (q0_t)
         IF (ALLOCATED(dq0_drho_t)) DEALLOCATE (dq0_drho_t)
         IF (ALLOCATED(dq0_dgradrho_t)) DEALLOCATE (dq0_dgradrho_t)
         IF (ALLOCATED(spline_bin_t)) DEALLOCATE (spline_bin_t)
         IF (ALLOCATED(spline_bin8_t)) DEALLOCATE (spline_bin8_t)
         IF (ALLOCATED(potential_t)) DEALLOCATE (potential_t)
         IF (ALLOCATED(hpot_t)) DEALLOCATE (hpot_t)
         IF (ALLOCATED(drho)) DEALLOCATE (drho)
         CALL timestop(handle)
         RETURN
      END IF

      ! temporary arrays for FFT (fallback path when use_r2c is false)
      CALL pw_pool%create_pw(tmp_g)
      CALL pw_pool%create_pw(tmp_r)
      lo(:) = LBOUND(tmp_r%array)
      hi(:) = UBOUND(tmp_r%array)

      IF (have_drho) THEN
         ! the gradient the XC part computed from the same rho_g on this grid
         CPASSERT(SIZE(drho_tot, 1) == np .AND. SIZE(drho_tot, 2) == 3)
         CALL MOVE_ALLOC(drho_tot, drho)
         ALLOCATE (rho(np))
      ELSE
         ALLOCATE (rho(np), drho(np, 3)) !in the following loops, rho and drho _will_ have the same bounds
      END IF
      ! the point index s of rho, drho, thetas, potential and hpot is the storage order of tmp_r
      tmp_r1d(1:np) => tmp_r%array
      IF (alltoall_sgl_cur) THEN
         ! ALLTOALL_SGL fallback: exact per-spin density and gradient FFTs
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, rho, drho)
         DO s = 1, np
            rho(s) = 0.0_dp
            drho(s, 1) = 0.0_dp
            drho(s, 2) = 0.0_dp
            drho(s, 3) = 0.0_dp
         END DO
!$OMP END PARALLEL DO
         DO ispin = 1, nspin
            CALL pw_transfer(rho_g(ispin), tmp_g)
            CALL pw_transfer(tmp_g, tmp_r)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, rho, tmp_r1d)
            DO s = 1, np
               rho(s) = rho(s) + tmp_r1d(s)
            END DO
!$OMP END PARALLEL DO
            DO idir = 1, 3
               CALL pw_transfer(rho_g(ispin), tmp_g)
               CALL pw_derive(tmp_g, nd(:, idir))
               CALL pw_transfer(tmp_g, tmp_r)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, drho, tmp_r1d, idir)
               DO s = 1, np
                  drho(s, idir) = drho(s, idir) + tmp_r1d(s)
               END DO
!$OMP END PARALLEL DO
            END DO
         END DO
      ELSE
         CALL pw_pool%create_pw(rho_tot_g)
         CALL pw_transfer(rho_g(1), rho_tot_g)
         DO ispin = 2, nspin
            CALL pw_transfer(rho_g(ispin), tmp_g)
            CALL pw_axpy(tmp_g, rho_tot_g)
         END DO
         CALL pw_transfer(rho_tot_g, tmp_r)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, rho, tmp_r1d)
         DO s = 1, np
            rho(s) = tmp_r1d(s)
         END DO
!$OMP END PARALLEL DO
         IF (.NOT. have_drho) THEN
            DO idir = 1, 3
               CALL pw_copy_derive(rho_tot_g, tmp_g, idir)
               CALL pw_transfer(tmp_g, tmp_r)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, drho, tmp_r1d, idir)
               DO s = 1, np
                  drho(s, idir) = tmp_r1d(s)
               END DO
!$OMP END PARALLEL DO
            END DO
         END IF
         CALL pw_pool%give_back_pw(rho_tot_g)
      END IF
      !! ---------------------------------------------------------------------------------
      !! Find the value of q0 for all assigned grid points.  q is defined in equations
      !! 11 and 12 of DION and q0 is the saturated version of q defined in equation
      !! 5 of SOLER.  This routine also returns the derivatives of the q0s with respect
      !! to the charge-density and the gradient of the charge-density.  These are needed
      !! for the potential calculated below.
      !! ---------------------------------------------------------------------------------

      IF (energy_only) THEN
         ALLOCATE (q0(np))
         SELECT CASE (nl_type)
         CASE DEFAULT
            CPABORT("Unknown vdW-DF functional")
         CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
            CALL get_q0_on_grid_eo_vdw(rho, drho, q0, dispersion_env)
         CASE (vdw_nl_RVV10)
            CALL get_q0_on_grid_eo_rvv10(rho, drho, q0, dispersion_env)
         END SELECT
      ELSE
         ALLOCATE (q0(np), dq0_drho(np), dq0_dgradrho(np))
         SELECT CASE (nl_type)
         CASE DEFAULT
            CPABORT("Unknown vdW-DF functional")
         CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
            CALL get_q0_on_grid_vdw(rho, drho, q0, dq0_drho, dq0_dgradrho, dispersion_env)
         CASE (vdw_nl_RVV10)
            CALL get_q0_on_grid_rvv10(rho, drho, q0, dq0_drho, dq0_dgradrho, dispersion_env)
         END SELECT
      END IF

      !! ---------------------------------------------------------------------------------------------
      !! Here we allocate and calculate the theta functions appearing in equations 8-12 of SOLER.
      !! They are defined as rho*P_i(q0(rho, gradient_rho)) for vdW and vdW2 or
      !! constant*rho^(3/4)*P_i(q0(rho, gradient_rho)) for rVV10 where P_i is a polynomial that
      !! interpolates a Kronecker delta function at the point q_i (taken from the q_mesh) and q0 is
      !! the saturated version of q.
      !! q is defined in equations 11 and 12 of DION and the saturation procedure is defined in equation 5
      !! of soler.  This is the biggest memory consumer in the method since the thetas array is
      !! (total # of FFT points)*Nqs complex numbers.  In a parallel run, each processor will hold the
      !! values of all the theta functions on just the points assigned to it.
      !! --------------------------------------------------------------------------------------------------
      !! thetas are stored in reciprocal space as  theta_i(k) because this is the way they are used later
      !! for the convolution (equation 11 of SOLER).
      !! --------------------------------------------------------------------------------------------------

      ALLOCATE (thetas_g(dispersion_env%nqs))
      IF (stream_thetas) THEN
         ALLOCATE (spline_bin(np))
         CALL spline_intervals(dispersion_env%q_mesh, q0, spline_bin)
         theta_r => tmp_r1d
         DO i = 1, dispersion_env%nqs
            CALL spline_theta_channel(dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0, rho, spline_bin, i, theta_r)
            CALL pw_pool%create_pw(thetas_g(i))
            CALL pw_transfer(tmp_r, thetas_g(i))
         END DO
      ELSE
         ALLOCATE (thetas(np, dispersion_env%nqs))
         !! Interpolate the P_i polynomials defined in equation 3 in SOLER for the particular
         !! q0 values we have.
         CALL spline_interpolation(dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0, thetas)

         !! Form the thetas where theta is defined as rho*p_i(q0) for vdW and vdW2 or
         !! constant*rho^(3/4)*p_i(q0) for rVV10
         !! ------------------------------------------------------------------------------------
         SELECT CASE (nl_type)
         CASE DEFAULT
            CPABORT("Unknown vdW-DF functional")
         CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
!$OMP PARALLEL DO DEFAULT( NONE )                          &
!$OMP             SHARED( dispersion_env, thetas, rho)
            DO i = 1, dispersion_env%nqs
               thetas(:, i) = thetas(:, i)*rho(:)
            END DO
!$OMP END PARALLEL DO
         CASE (vdw_nl_RVV10)
!$OMP PARALLEL DO DEFAULT( NONE )                                  &
!$OMP             SHARED( np, rho, dispersion_env, thetas, const ) &
!$OMP             PRIVATE( i )                                     &
!$OMP             SCHEDULE(DYNAMIC)    ! use dynamic to allow for possibility of cases having   (rho(i_grid) <= epsr)
            DO i_grid = 1, np
               IF (rho(i_grid) > epsr) THEN
                  DO i = 1, dispersion_env%nqs
                     thetas(i_grid, i) = thetas(i_grid, i)*const*rho(i_grid)**(0.75_dp)
                  END DO
               ELSE
                  thetas(i_grid, :) = 0.0_dp
               END IF
            END DO
!$OMP END PARALLEL DO
         END SELECT
         !! ------------------------------------------------------------------------------------
         !! Get thetas in reciprocal space.
         DO i = 1, dispersion_env%nqs
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(i, np, thetas, tmp_r1d)
            DO s = 1, np
               tmp_r1d(s) = thetas(s, i)
            END DO
!$OMP END PARALLEL DO
            CALL pw_pool%create_pw(thetas_g(i))
            CALL pw_transfer(tmp_r, thetas_g(i))
         END DO
      END IF
      grid => thetas_g(1)%pw_grid
      !! ---------------------------------------------------------------------------------------------
      !! Carry out the integration in equation 8 of SOLER.  This also turns the thetas array into the
      !! precursor to the u_i(k) array which is inverse fourier transformed to get the u_i(r) functions
      !! of SOLER equation 11.  Add the energy we find to the output variable etxc.
      !! --------------------------------------------------------------------------------------------------
      sumnp = np
      CALL para_env%sum(sumnp)
      IF (use_virial) THEN
         ! calculates kernel contribution to stress
         CALL vdW_energy(thetas_g, dispersion_env, Ec_nl, energy_only, virial)
         SELECT CASE (nl_type)
         CASE (vdw_nl_RVV10)
            Ec_nl = 0.5_dp*Ec_nl + beta*SUM(rho(:))*grid%vol/sumnp
         END SELECT
         ! calculates energy contribution to stress
         ! potential contribution to stress is calculated together with other potentials (Hxc)
         DO idir = 1, 3
            virial%pv_xc(idir, idir) = virial%pv_xc(idir, idir) + Ec_nl
         END DO
      ELSE
         CALL vdW_energy(thetas_g, dispersion_env, Ec_nl, energy_only)
         SELECT CASE (nl_type)
         CASE (vdw_nl_RVV10)
            Ec_nl = 0.5_dp*Ec_nl + beta*SUM(rho(:))*grid%vol/sumnp
         END SELECT
      END IF
      CALL para_env%sum(Ec_nl)
      IF (nl_type == vdw_nl_RVV10) Ec_nl = Ec_nl*dispersion_env%scale_rvv10
      edispersion = Ec_nl

      IF (energy_only) THEN
         DEALLOCATE (q0)
      ELSE
         ALLOCATE (potential(np), hpot(np))
         IF (stream_thetas) THEN
            CALL spline_intervals_backward(dispersion_env%q_mesh, q0, spline_bin)
            potential = 0.0_dp
            hpot = 0.0_dp
            DO i = 1, dispersion_env%nqs
               CALL pw_transfer(thetas_g(i), tmp_r)
               CALL pw_pool%give_back_pw(thetas_g(i))
               CALL accumulate_vdw_potential(dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0, &
                                             dq0_drho, dq0_dgradrho, spline_bin, i, theta_r, potential, hpot)
            END DO
         ELSE
            !! ----------------------------------------------------------------------------
            !! Inverse Fourier transform the u_i(k) to get the u_i(r) of SOLER equation 11.
            !!-----------------------------------------------------------------------------
            DO i = 1, dispersion_env%nqs
               CALL pw_transfer(thetas_g(i), tmp_r)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(i, np, thetas, tmp_r1d)
               DO s = 1, np
                  thetas(s, i) = tmp_r1d(s)
               END DO
!$OMP END PARALLEL DO
            END DO
            !! -------------------------------------------------------------------------
            !! Here we allocate the array to hold the potential. This is calculated via
            !! equation 10 of SOLER, using the u_i(r) calculated from equations 11 and
            !! 12 of SOLER.  Each processor allocates the array to be the size of the
            !! full grid  because, as can be seen in SOLER equation 9, processors need
            !! to access grid points outside their allocated regions.
            !! -------------------------------------------------------------------------
            IF (use_virial) THEN
               ! calculates gradient contribution to stress
               grid => tmp_g%pw_grid
               CALL get_potential(q0, dq0_drho, dq0_dgradrho, rho, thetas, potential, hpot, &
                                  dispersion_env, drho, grid%dvol, virial)
            ELSE
               CALL get_potential(q0, dq0_drho, dq0_dgradrho, rho, thetas, potential, hpot, &
                                  dispersion_env)
            END IF
         END IF
         SELECT CASE (nl_type)
         CASE (vdw_nl_RVV10)
            potential(:) = (0.5_dp*potential(:) + beta)*dispersion_env%scale_rvv10
            hpot(:) = 0.5_dp*dispersion_env%scale_rvv10*hpot(:)
         END SELECT
         IF (alltoall_sgl_cur) THEN
            ! ALLTOALL_SGL fallback: per-direction divergence FFTs and full end round-trip
            CALL pw_pool%create_pw(vxc_r)
            vxc_r1d(1:np) => vxc_r%array
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, vxc_r1d, potential)
            DO s = 1, np
               vxc_r1d(s) = potential(s)
            END DO
!$OMP END PARALLEL DO
            NULLIFY (vxc_r1d)
            DO idir = 1, 3
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, tmp_r1d, hpot, drho, idir)
               DO s = 1, np
                  tmp_r1d(s) = hpot(s)*drho(s, idir)
               END DO
!$OMP END PARALLEL DO
               CALL pw_transfer(tmp_r, tmp_g)
               CALL pw_derive(tmp_g, nd(:, idir))
               CALL pw_transfer(tmp_g, tmp_r)
               CALL pw_axpy(tmp_r, vxc_r, -1._dp)
            END DO
            CALL pw_transfer(vxc_r, tmp_g)
            CALL pw_pool%give_back_pw(vxc_r)
            CALL xc_pw_pool%create_pw(vxc_r)
            CALL xc_pw_pool%create_pw(vxc_g)
            CALL pw_transfer(tmp_g, vxc_g)
            CALL pw_transfer(vxc_g, vxc_r)
            DO ispin = 1, nspin
               CALL pw_axpy(vxc_r, vxc_rho(ispin), 1._dp)
            END DO
            CALL xc_pw_pool%give_back_pw(vxc_r)
            CALL xc_pw_pool%give_back_pw(vxc_g)
         ELSE
            ! -div(hpot*grad rho), summed over the directions in reciprocal space
            CALL pw_pool%create_pw(div_g)
            CALL pw_zero(div_g)
            DO idir = 1, 3
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, tmp_r1d, hpot, drho, idir)
               DO s = 1, np
                  tmp_r1d(s) = hpot(s)*drho(s, idir)
               END DO
!$OMP END PARALLEL DO
               CALL pw_transfer(tmp_r, tmp_g)
               CALL pw_derive_axpy(tmp_g, div_g, idir, -1.0_dp)
            END DO
            ! Back to real space before adding the potential: the real part keeps only the
            ! Hermitian part of the derivatives (Nyquist planes of even grids), as before.
            CALL pw_transfer(div_g, tmp_r)
            CALL pw_pool%give_back_pw(div_g)
            same_xc_grid = ASSOCIATED(pw_pool%pw_grid, xc_pw_pool%pw_grid)
            IF (same_xc_grid) same_xc_grid = .NOT. pw_pool%pw_grid%spherical
            IF (same_xc_grid) THEN
               ! a real-space round trip through a full non-spherical grid is the identity
               DO ispin = 1, nspin
                  CPASSERT(ALL(LBOUND(vxc_rho(ispin)%array) == lo))
                  CPASSERT(ALL(UBOUND(vxc_rho(ispin)%array) == hi))
                  vxc_r1d(1:np) => vxc_rho(ispin)%array
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, tmp_r1d, potential, vxc_r1d)
                  DO s = 1, np
                     vxc_r1d(s) = vxc_r1d(s) + (potential(s) + tmp_r1d(s))
                  END DO
!$OMP END PARALLEL DO
                  NULLIFY (vxc_r1d)
               END DO
            ELSE
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(np, tmp_r1d, potential)
               DO s = 1, np
                  tmp_r1d(s) = potential(s) + tmp_r1d(s)
               END DO
!$OMP END PARALLEL DO
               CALL pw_transfer(tmp_r, tmp_g)
               CALL xc_pw_pool%create_pw(vxc_r)
               CALL xc_pw_pool%create_pw(vxc_g)
               CALL pw_transfer(tmp_g, vxc_g)
               CALL pw_transfer(vxc_g, vxc_r)
               DO ispin = 1, nspin
                  CALL pw_axpy(vxc_r, vxc_rho(ispin), 1._dp)
               END DO
               CALL xc_pw_pool%give_back_pw(vxc_r)
               CALL xc_pw_pool%give_back_pw(vxc_g)
            END IF
         END IF
         DEALLOCATE (q0, dq0_drho, dq0_dgradrho)
      END IF

      NULLIFY (tmp_r1d)
      IF (stream_thetas) THEN
         DEALLOCATE (spline_bin)
         NULLIFY (theta_r)
      ELSE
         DEALLOCATE (thetas)
      END IF

      IF ((.NOT. stream_thetas) .OR. energy_only) THEN
         DO i = 1, dispersion_env%nqs
            CALL pw_pool%give_back_pw(thetas_g(i))
         END DO
      END IF
      CALL pw_pool%give_back_pw(tmp_r)
      CALL pw_pool%give_back_pw(tmp_g)

      DEALLOCATE (rho, drho, thetas_g)

      CALL timestop(handle)

   END SUBROUTINE calculate_dispersion_nonloc

! **************************************************************************************************
!> \brief This routine carries out the integration of equation 8 of SOLER.  It returns the non-local
!> exchange-correlation energy and the u_alpha(k) arrays used to find the u_alpha(r) arrays via
!> equations 11 and 12 in SOLER.
!> energy contribution to stress is added in qs_force
!> \param thetas_g ...
!> \param dispersion_env ...
!> \param vdW_xc_energy ...
!> \param energy_only ...
!> \param virial ...
!> \par History
!>    OpenMP added: Aug 2016  MTucker
! **************************************************************************************************
   SUBROUTINE vdW_energy(thetas_g, dispersion_env, vdW_xc_energy, energy_only, virial)
      TYPE(pw_c1d_gs_type), DIMENSION(:), INTENT(IN)     :: thetas_g
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      REAL(KIND=dp), INTENT(OUT)                         :: vdW_xc_energy
      LOGICAL, INTENT(IN)                                :: energy_only
      TYPE(virial_type), OPTIONAL, POINTER               :: virial

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdW_energy'

      INTEGER                                            :: handle, iq, l, m, nl_type, nqs, nth, &
                                                            q1_i, q2_i, tid
      INTEGER(KIND=int_8)                                :: ig, ig_end, ig_start, nchunk, nrem
      LOGICAL                                            :: use_virial
      REAL(KIND=dp)                                      :: g, g2, g2_last, g_multiplier, gm
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: t1_im, t1_re, t2_im, t2_re, u1_im, &
                                                            u1_re, u2_im, u2_re
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: dkernel_of_dk, kernel_of_k
      REAL(KIND=dp), DIMENSION(3, 3)                     :: virial_thread
      TYPE(pw_grid_type), POINTER                        :: grid

      CALL timeset(routineN, handle)
      nqs = dispersion_env%nqs

      use_virial = PRESENT(virial)
      virial_thread(:, :) = 0.0_dp ! always initialize to avoid floating point exceptions in OMP REDUCTION

      vdW_xc_energy = 0._dp
      grid => thetas_g(1)%pw_grid

      IF (grid%grid_span == HALFSPACE) THEN
         g_multiplier = 2._dp
      ELSE
         g_multiplier = 1._dp
      END IF

      nl_type = dispersion_env%nl_type

!$OMP PARALLEL DEFAULT( NONE )                                             &
!$OMP           SHARED( nqs, energy_only, grid, dispersion_env             &
!$OMP                 , use_virial, thetas_g, g_multiplier, nl_type        &
!$OMP                 )                                                    &
!$OMP          PRIVATE( g2_last, kernel_of_k, dkernel_of_dk                &
!$OMP                 , t1_re, t1_im, t2_re, t2_im                         &
!$OMP                 , u1_re, u1_im, u2_re, u2_im                         &
!$OMP                 , g2, g, iq, ig, ig_start, ig_end, tid, nth          &
!$OMP                 , nchunk, nrem, q2_i, q1_i, gm, l, m                 &
!$OMP                 )                                                    &
!$OMP        REDUCTION( +: vdW_xc_energy, virial_thread                    &
!$OMP                 )

      g2_last = HUGE(0._dp)

      ALLOCATE (kernel_of_k(nqs, nqs), dkernel_of_dk(nqs, nqs))
      ALLOCATE (t1_re(nqs), t1_im(nqs), t2_re(nqs), t2_im(nqs))
      ALLOCATE (u1_re(nqs), u1_im(nqs), u2_re(nqs), u2_im(nqs))

      ! static contiguous partition of the G vectors, same split as the default !$OMP DO schedule
      tid = 0
      nth = 1
!$    tid = omp_get_thread_num()
!$    nth = omp_get_num_threads()
      nchunk = INT(grid%ngpts_cut_local, KIND=int_8)/INT(nth, KIND=int_8)
      nrem = MOD(INT(grid%ngpts_cut_local, KIND=int_8), INT(nth, KIND=int_8))
      IF (INT(tid, KIND=int_8) < nrem) THEN
         nchunk = nchunk + 1_int_8
         ig_start = INT(tid, KIND=int_8)*nchunk + 1_int_8
      ELSE
         ig_start = INT(tid, KIND=int_8)*nchunk + nrem + 1_int_8
      END IF
      ig_end = ig_start + nchunk - 1_int_8

      ig = ig_start
      DO WHILE (ig <= ig_end)
         g2 = grid%gsq(ig)
         IF ((.NOT. IEEE_IS_FINITE(g2)) .OR. ABS(g2 - g2_last) > 1.e-10_dp) THEN
            g2_last = g2
            g = SQRT(g2)
            CALL interpolate_kernel(g, kernel_of_k, dispersion_env)
            IF (use_virial) CALL interpolate_dkernel_dk(g, dkernel_of_dk, dispersion_env)
         END IF
         IF (.NOT. use_virial .AND. ig >= INT(grid%first_gne0, KIND=int_8) .AND. ig + 1_int_8 <= ig_end) THEN
            IF (IEEE_IS_FINITE(g2_last) .AND. IEEE_IS_FINITE(grid%gsq(ig + 1_int_8)) .AND. &
                ABS(grid%gsq(ig + 1_int_8) - g2_last) <= 1.e-10_dp) THEN
               ! ig and ig + 1 share the same shell kernel: one sweep over kernel_of_k for both
               DO iq = 1, nqs
                  t1_re(iq) = REAL(thetas_g(iq)%array(ig), KIND=dp)
                  t1_im(iq) = AIMAG(thetas_g(iq)%array(ig))
                  t2_re(iq) = REAL(thetas_g(iq)%array(ig + 1_int_8), KIND=dp)
                  t2_im(iq) = AIMAG(thetas_g(iq)%array(ig + 1_int_8))
               END DO
               CALL cp2k_vdw_matvec_b2(INT(nqs, KIND=C_INT), kernel_of_k, t1_re, t1_im, t2_re, t2_im, &
                                       u1_re, u1_im, u2_re, u2_im)
               ! REAL(u*CONJG(theta)) = u_re*theta_re + u_im*theta_im
               DO q2_i = 1, nqs
                  vdW_xc_energy = vdW_xc_energy + g_multiplier*(u1_re(q2_i)*t1_re(q2_i) + u1_im(q2_i)*t1_im(q2_i))
               END DO
               DO q2_i = 1, nqs
                  vdW_xc_energy = vdW_xc_energy + g_multiplier*(u2_re(q2_i)*t2_re(q2_i) + u2_im(q2_i)*t2_im(q2_i))
               END DO
               IF (.NOT. energy_only) THEN
                  DO q2_i = 1, nqs
                     thetas_g(q2_i)%array(ig) = CMPLX(u1_re(q2_i), u1_im(q2_i), KIND=dp)
                     thetas_g(q2_i)%array(ig + 1_int_8) = CMPLX(u2_re(q2_i), u2_im(q2_i), KIND=dp)
                  END DO
               END IF
               ig = ig + 2_int_8
               CYCLE
            END IF
         END IF
         DO iq = 1, nqs
            t1_re(iq) = REAL(thetas_g(iq)%array(ig), KIND=dp)
            t1_im(iq) = AIMAG(thetas_g(iq)%array(ig))
         END DO
         ! u = kernel_of_k*theta, each u(q2_i) summed over q1_i in increasing order
         CALL cp2k_vdw_matvec_b1(INT(nqs, KIND=C_INT), kernel_of_k, t1_re, t1_im, u1_re, u1_im)
         DO q2_i = 1, nqs
            IF (ig < grid%first_gne0) THEN
               vdW_xc_energy = vdW_xc_energy + (u1_re(q2_i)*t1_re(q2_i) + u1_im(q2_i)*t1_im(q2_i))
            ELSE
               vdW_xc_energy = vdW_xc_energy + g_multiplier*(u1_re(q2_i)*t1_re(q2_i) + u1_im(q2_i)*t1_im(q2_i))
            END IF
            IF (.NOT. energy_only) thetas_g(q2_i)%array(ig) = CMPLX(u1_re(q2_i), u1_im(q2_i), KIND=dp)

            IF (use_virial .AND. ig >= grid%first_gne0) THEN
               DO q1_i = 1, nqs
                  gm = 0.5_dp*g_multiplier*grid%vol*dkernel_of_dk(q1_i, q2_i)* &
                       (t1_re(q1_i)*t1_re(q2_i) + t1_im(q1_i)*t1_im(q2_i))
                  IF (nl_type == vdw_nl_RVV10) THEN
                     gm = 0.5_dp*gm
                  END IF
                  DO l = 1, 3
                     DO m = 1, l
                        virial_thread(l, m) = virial_thread(l, m) - gm*(grid%g(l, ig)*grid%g(m, ig))/g
                     END DO
                  END DO
               END DO
            END IF

         END DO
         ig = ig + 1_int_8
      END DO

      DEALLOCATE (t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im)
      DEALLOCATE (kernel_of_k, dkernel_of_dk)

!$OMP END PARALLEL

      vdW_xc_energy = vdW_xc_energy*grid%vol*0.5_dp

      IF (use_virial) THEN
         DO l = 1, 3
            DO m = 1, (l - 1)
               virial%pv_xc(l, m) = virial%pv_xc(l, m) + virial_thread(l, m)
               virial%pv_xc(m, l) = virial%pv_xc(l, m)
            END DO
            m = l
            virial%pv_xc(l, m) = virial%pv_xc(l, m) + virial_thread(l, m)
         END DO
      END IF

      CALL timestop(handle)

   END SUBROUTINE vdW_energy

! **************************************************************************************************
!> \brief Build or validate the cached half-Z R2C/C2R plan and ray layout on dispersion_env.
!> \param plan cached plan structure
!> \param grid plane-wave grid
!> \param plan_style CP2K FFTW plan style (1..4)
!> \param nqs number of q-mesh points (sizes the plan-owned vdW_energy_half workspace)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_plan_ensure(plan, grid, plan_style, nqs)
      TYPE(vdw_r2c_plan_type), INTENT(INOUT)             :: plan
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      INTEGER, INTENT(IN)                                :: plan_style, nqs

      CHARACTER(LEN=*), PARAMETER :: routineN = 'vdw_r2c_plan_ensure'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
#if !defined(__FFTW3)
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: sbuf_tmp, th_tmp
#endif
      INTEGER                                            :: base_r, handle, ip, k_cand, my_pos, &
                                                            nr, nray_tot, nthreads, num_pe, nx, &
                                                            nx_loc, ny, nz, nz_h, off_r, rem_r, &
                                                            x_off_loc
      INTEGER(KIND=C_SIZE_T)                             :: eh_bytes
      INTEGER(KIND=int_8)                                :: cnt_8, disp_8, eh_elems, max_int4, &
                                                            nray_alloc_8, nray_tot_8
#if defined(__FFTW3)
      INTEGER(KIND=int_8)                                :: max_peer_cnt_8, max_tot_8
#endif
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: x_cnt, x_off
      LOGICAL                                            :: need_rebuild
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl

      CALL timeset(routineN, handle)

      nx = grid%npts(1)
      ny = grid%npts(2)
      nz = grid%npts(3)
      nz_h = nz/2 + 1
      num_pe = grid%para%group%num_pe
      my_pos = grid%para%group%mepos
      nx_loc = grid%npts_local(1)
      IF (nx_loc > 0) THEN
         x_off_loc = grid%bounds_local(1, 1) - grid%bounds(1, 1)
      ELSE
         x_off_loc = 0
      END IF

      nthreads = 1
!$    nthreads = MAX(1, omp_get_max_threads())

      ALLOCATE (x_cnt(0:num_pe - 1), x_off(0:num_pe - 1))
      CALL grid%para%group%allgather(nx_loc, x_cnt)
      CALL grid%para%group%allgather(x_off_loc, x_off)
      CPASSERT(SUM(x_cnt) == nx)

      need_rebuild = .NOT. plan%valid
      IF (.NOT. need_rebuild) THEN
         need_rebuild = (plan%nx /= nx) .OR. (plan%ny /= ny) .OR. (plan%nz /= nz) .OR. &
                        (plan%num_pe /= num_pe) .OR. (plan%my_pos /= my_pos) .OR. &
                        (plan%nthreads /= nthreads) .OR. (plan%plan_style /= plan_style) .OR. &
                        (plan%group /= grid%para%group) .OR. &
                        (plan%nx_loc /= nx_loc) .OR. (plan%x_off_loc /= x_off_loc)
      END IF
      IF (.NOT. need_rebuild) THEN
         need_rebuild = ANY(plan%x_cnt /= x_cnt) .OR. ANY(plan%x_off /= x_off)
      END IF

      k_cand = MERGE(1, 0, need_rebuild)
      CALL grid%para%group%max(k_cand)
      need_rebuild = (k_cand /= 0)

      IF (.NOT. need_rebuild) THEN
         DEALLOCATE (x_cnt, x_off)
         CALL timestop(handle)
         RETURN
      END IF

      CALL vdw_r2c_plan_release(plan)

      plan%nx = nx
      plan%ny = ny
      plan%nz = nz
      plan%nz_h = nz_h
      plan%num_pe = num_pe
      plan%my_pos = my_pos
      plan%nthreads = nthreads
      plan%plan_style = plan_style
      plan%group = grid%para%group
      plan%nx_loc = nx_loc
      plan%x_off_loc = x_off_loc

      ALLOCATE (plan%x_cnt(0:num_pe - 1), plan%x_off(0:num_pe - 1))
      plan%x_cnt(:) = x_cnt(:)
      plan%x_off(:) = x_off(:)
      DEALLOCATE (x_cnt, x_off)

      max_int4 = INT(HUGE(0), KIND=int_8)
      ALLOCATE (plan%nray_h(0:num_pe - 1), plan%ray_off(0:num_pe - 1), plan%pitch_h(0:num_pe - 1))
      nray_tot_8 = INT(ny, KIND=int_8)*INT(nz_h, KIND=int_8)
      CPASSERT(nray_tot_8 <= max_int4)
      nray_tot = INT(nray_tot_8)
      base_r = nray_tot/num_pe
      rem_r = MOD(nray_tot, num_pe)
      off_r = 0
      DO ip = 0, num_pe - 1
         nr = base_r + MERGE(1, 0, ip < rem_r)
         CPASSERT(INT(nr, KIND=int_8) <= max_int4 - 7_int_8)
         plan%nray_h(ip) = nr
         plan%ray_off(ip) = off_r
         plan%pitch_h(ip) = ray_pitch(nr, ps_ray_align)
         off_r = off_r + nr
      END DO
      plan%nray_loc = plan%nray_h(my_pos)
      plan%pitch_loc = plan%pitch_h(my_pos)
      ! 64-byte aligned channel stride for thetas_h(nx, nray_alloc, nqs)
      nray_alloc_8 = ((INT(MAX(1, plan%nray_loc), KIND=int_8) + 3_int_8)/4_int_8)*4_int_8
      CPASSERT(nray_alloc_8 <= max_int4)
      plan%nray_alloc = INT(nray_alloc_8)

      ALLOCATE (plan%scount(0:num_pe - 1), plan%sdispl(0:num_pe - 1), &
                plan%rcount(0:num_pe - 1), plan%rdispl(0:num_pe - 1))
      disp_8 = 0_int_8
      DO ip = 0, num_pe - 1
         cnt_8 = INT(plan%pitch_h(ip), KIND=int_8)*INT(nx_loc, KIND=int_8)
         CPASSERT(cnt_8 <= max_int4 .AND. disp_8 <= max_int4)
         plan%scount(ip) = INT(cnt_8)
         plan%sdispl(ip) = INT(disp_8)
         disp_8 = disp_8 + cnt_8
      END DO
      CPASSERT(disp_8 <= max_int4)
      plan%send_total = INT(disp_8)

      DO ip = 0, num_pe - 1
         cnt_8 = INT(plan%pitch_loc, KIND=int_8)*INT(plan%x_cnt(ip), KIND=int_8)
         disp_8 = INT(plan%pitch_loc, KIND=int_8)*INT(plan%x_off(ip), KIND=int_8)
         CPASSERT(cnt_8 <= max_int4 .AND. disp_8 <= max_int4)
         plan%rcount(ip) = INT(cnt_8)
         plan%rdispl(ip) = INT(disp_8)
      END DO
      cnt_8 = INT(plan%pitch_loc, KIND=int_8)*INT(nx, KIND=int_8)
      CPASSERT(cnt_8 <= max_int4)
      plan%recv_total = INT(cnt_8)

      ! Ray-tiled Alltoall metadata (r_tile = 8 rays per tile) for batched nonlocal vdW path
      plan%r_tile = 8
      ALLOCATE (plan%nrt_h(0:num_pe - 1), plan%pitch_rt_h(0:num_pe - 1), &
                plan%scount_rt(0:num_pe - 1), plan%sdispl_rt(0:num_pe - 1), &
                plan%rcount_rt(0:num_pe - 1), plan%rdispl_rt(0:num_pe - 1))
      DO ip = 0, num_pe - 1
         nr = plan%nray_h(ip)
         IF (nr > 0) THEN
            plan%nrt_h(ip) = (nr + plan%r_tile - 1)/plan%r_tile
         ELSE
            plan%nrt_h(ip) = 0
         END IF
         plan%pitch_rt_h(ip) = plan%nrt_h(ip)*plan%r_tile
      END DO
      plan%nrt_loc = plan%nrt_h(my_pos)
      plan%pitch_rt_loc = plan%pitch_rt_h(my_pos)
      disp_8 = 0_int_8
      DO ip = 0, num_pe - 1
         cnt_8 = INT(plan%pitch_rt_h(ip), KIND=int_8)*INT(nx_loc, KIND=int_8)
         CPASSERT(cnt_8 <= max_int4 .AND. disp_8 <= max_int4)
         plan%scount_rt(ip) = INT(cnt_8)
         plan%sdispl_rt(ip) = INT(disp_8)
         disp_8 = disp_8 + cnt_8
      END DO
      CPASSERT(disp_8 <= max_int4)
      plan%send_total_rt = INT(disp_8)
      DO ip = 0, num_pe - 1
         cnt_8 = INT(plan%pitch_rt_loc, KIND=int_8)*INT(plan%x_cnt(ip), KIND=int_8)
         disp_8 = INT(plan%pitch_rt_loc, KIND=int_8)*INT(plan%x_off(ip), KIND=int_8)
         CPASSERT(cnt_8 <= max_int4 .AND. disp_8 <= max_int4)
         plan%rcount_rt(ip) = INT(cnt_8)
         plan%rdispl_rt(ip) = INT(disp_8)
      END DO
      cnt_8 = INT(plan%pitch_rt_loc, KIND=int_8)*INT(nx, KIND=int_8)
      CPASSERT(cnt_8 <= max_int4)
      plan%recv_total_rt = INT(cnt_8)

      ! Collective K_eff in {1, 2} consensus guarding INT4 MPI counts and displacements
#if defined(__FFTW3)
      max_peer_cnt_8 = 0_int_8
      DO ip = 0, num_pe - 1
         max_peer_cnt_8 = MAX(max_peer_cnt_8, INT(plan%scount(ip), KIND=int_8), &
                              INT(plan%rcount(ip), KIND=int_8))
      END DO
      max_tot_8 = MAX(INT(plan%send_total, KIND=int_8), INT(plan%recv_total, KIND=int_8))
      IF (2_int_8*max_tot_8 <= max_int4 .AND. &
          2_int_8*max_peer_cnt_8 <= max_int4) THEN
         k_cand = 2
      ELSE
         k_cand = 1
      END IF
#else
      k_cand = 1
#endif
      CALL grid%para%group%min(k_cand)
      plan%k_eff = k_cand
      IF (plan%k_eff == 2) THEN
         ALLOCATE (plan%scount_k2(0:num_pe - 1), plan%sdispl_k2(0:num_pe - 1), &
                   plan%rcount_k2(0:num_pe - 1), plan%rdispl_k2(0:num_pe - 1))
         plan%scount_k2(:) = 2*plan%scount(:)
         plan%sdispl_k2(:) = 2*plan%sdispl(:)
         plan%rcount_k2(:) = 2*plan%rcount(:)
         plan%rdispl_k2(:) = 2*plan%rdispl(:)
      END IF

      ! 2D single-threaded R2C/C2R plans for each local X-plane (nz contiguous, ny outer)
      IF (nx_loc > 0) THEN
         NULLIFY (r_pl, c_pl)
         CALL fftw_alloc(r_pl, [nz, ny])
         IF (.NOT. ASSOCIATED(r_pl)) CPABORT("fftw_alloc failed for vdW plan r_pl buffer")
         CALL fftw_alloc(c_pl, [nz_h, ny])
         IF (.NOT. ASSOCIATED(c_pl)) CPABORT("fftw_alloc failed for vdW plan c_pl buffer")
         r_pl = 0.0_dp
         c_pl = z_zero
         CALL fftw3_create_plan_r2c_2d(plan%plan_r2c_2d, nz, ny, r_pl, c_pl, plan_style)
         CALL fftw3_create_plan_c2r_2d(plan%plan_c2r_2d, nz, ny, c_pl, r_pl, plan_style)
         CALL fftw_dealloc(r_pl)
         CALL fftw_dealloc(c_pl)
      END IF

      ! 1D batched C2C X-plans: B=16 chunked unit-stride FFTW3 plans (no FFTW_UNALIGNED)
      ! with fallback to fft_1dm when built without FFTW3.
      IF (plan%nray_loc > 0) THEN
#if defined(__FFTW3)
         plan%nray_rem = MOD(plan%nray_loc, 16)
         cnt_8 = INT(nx, KIND=int_8)*16_int_8*INT(plan%nthreads, KIND=int_8)
         CPASSERT(cnt_8 <= max_int4)
         CALL fftw_alloc(plan%x_scratch_a, [nx, 16, plan%nthreads])
         IF (.NOT. ASSOCIATED(plan%x_scratch_a)) &
            CPABORT("fftw_alloc failed for vdW x_scratch_a buffer")
         CALL fftw_alloc(plan%x_scratch_b, [nx, 16, plan%nthreads])
         IF (.NOT. ASSOCIATED(plan%x_scratch_b)) &
            CPABORT("fftw_alloc failed for vdW x_scratch_b buffer")
         plan%x_scratch_a = z_zero
         plan%x_scratch_b = z_zero
         IF (plan%nray_loc >= 16) THEN
            CALL fftw3_create_plan_c2c_1d_many(plan%plan_x_fw_b16, nx, 16, &
                                               C_LOC(plan%x_scratch_a(1, 1, 1)), &
                                               C_LOC(plan%x_scratch_a(1, 1, 1)), FWFFT, plan_style)
            CALL fftw3_create_plan_c2c_1d_many(plan%plan_x_bw_b16, nx, 16, &
                                               C_LOC(plan%x_scratch_b(1, 1, 1)), &
                                               C_LOC(plan%x_scratch_a(1, 1, 1)), BWFFT, plan_style)
         END IF
         IF (plan%nray_rem > 0) THEN
            CALL fftw3_create_plan_c2c_1d_many(plan%plan_x_fw_rem, nx, plan%nray_rem, &
                                               C_LOC(plan%x_scratch_a(1, 1, 1)), &
                                               C_LOC(plan%x_scratch_a(1, 1, 1)), FWFFT, plan_style)
            CALL fftw3_create_plan_c2c_1d_many(plan%plan_x_bw_rem, nx, plan%nray_rem, &
                                               C_LOC(plan%x_scratch_b(1, 1, 1)), &
                                               C_LOC(plan%x_scratch_a(1, 1, 1)), BWFFT, plan_style)
         END IF
#else
         NULLIFY (sbuf_tmp, th_tmp)
         CALL fftw_alloc(sbuf_tmp, [plan%pitch_loc, nx])
         IF (.NOT. ASSOCIATED(sbuf_tmp)) CPABORT("fftw_alloc failed for vdW sbuf_tmp buffer")
         CALL fftw_alloc(th_tmp, [nx, plan%nray_alloc])
         IF (.NOT. ASSOCIATED(th_tmp)) CPABORT("fftw_alloc failed for vdW th_tmp buffer")
         sbuf_tmp = z_zero
         th_tmp = z_zero
         CALL fft_create_plan_1dm(plan%plan_x_fw, 3, FWFFT, .TRUE., nx, plan%nray_loc, &
                                  sbuf_tmp, th_tmp, plan_style, pitch=plan%pitch_loc)
         CALL fft_create_plan_1dm(plan%plan_x_bw, 3, BWFFT, .TRUE., nx, plan%nray_loc, &
                                  th_tmp, sbuf_tmp, plan_style, pitch=plan%pitch_loc)
         CALL fftw_dealloc(sbuf_tmp)
         CALL fftw_dealloc(th_tmp)
#endif
      END IF

      ! Plan-owned vdW_energy_half scratch: sized once per rebuild for this (nx, nqs, nthreads)
      ! plan so the fused SCF-step contraction never allocates; NULL selects the Fortran path.
      eh_bytes = cp2k_hpc_vdw_energy_half_workspace_bytes(INT(nx, KIND=C_INT64_T), &
                                                           INT(nqs, KIND=C_INT64_T), &
                                                           INT(nthreads, KIND=C_INT32_T))
      eh_elems = INT(eh_bytes/8_C_SIZE_T, KIND=int_8)
      IF (eh_elems > 0 .AND. eh_elems <= INT(HUGE(0), KIND=int_8)) THEN
         CALL fftw_alloc(plan%ws_eh, [INT(eh_elems)])
         IF (.NOT. ASSOCIATED(plan%ws_eh)) THEN
            CPABORT("fftw_alloc failed for vdW energy_half workspace")
         END IF
      END IF

      plan%valid = .TRUE.

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_plan_ensure

! **************************************************************************************************
!> \brief Cache-blocked OMP transpose from (nx_loc, ny, nz) to (nz, ny, nx_loc).
!> \param nx_loc local X slab thickness
!> \param ny global Y grid points
!> \param nz global Z grid points
!> \param src contiguous input slab in (nx_loc, ny, nz) storage order
!> \param dst contiguous output slab in (nz, ny, nx_loc) storage order
! **************************************************************************************************
   SUBROUTINE transpose_xyz_to_zyx(nx_loc, ny, nz, src, dst)
      INTEGER, INTENT(IN)                                :: nx_loc, ny, nz
      REAL(KIND=dp), DIMENSION(nx_loc, ny, nz), &
         INTENT(IN)                                      :: src
      REAL(KIND=dp), DIMENSION(nz, ny, nx_loc), &
         INTENT(OUT)                                     :: dst

      IF (nx_loc <= 0 .OR. ny <= 0 .OR. nz <= 0) RETURN
      CALL cp2k_vdw_transpose_xyz_to_zyx(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                         INT(nz, KIND=C_INT), src, dst)

   END SUBROUTINE transpose_xyz_to_zyx

! **************************************************************************************************
!> \brief Cache-blocked OMP transpose+sum of two (nx_loc, ny, nz) slabs into (nz, ny, nx_loc).
!> \param nx_loc local X slab thickness
!> \param ny global Y grid points
!> \param nz global Z grid points
!> \param src1 first contiguous input slab in (nx_loc, ny, nz) storage order
!> \param src2 second contiguous input slab in (nx_loc, ny, nz) storage order
!> \param dst contiguous output slab in (nz, ny, nx_loc) storage order
! **************************************************************************************************
   SUBROUTINE transpose_xyz_sum2_to_zyx(nx_loc, ny, nz, src1, src2, dst)
      INTEGER, INTENT(IN)                                :: nx_loc, ny, nz
      REAL(KIND=dp), DIMENSION(nx_loc, ny, nz), &
         INTENT(IN)                                      :: src1, src2
      REAL(KIND=dp), DIMENSION(nz, ny, nx_loc), &
         INTENT(OUT)                                     :: dst

      IF (nx_loc <= 0 .OR. ny <= 0 .OR. nz <= 0) RETURN
      CALL cp2k_vdw_transpose_xyz_sum2_to_zyx(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                              INT(nz, KIND=C_INT), src1, src2, dst)

   END SUBROUTINE transpose_xyz_sum2_to_zyx

! **************************************************************************************************
!> \brief Cache-blocked OMP transpose-add from (nz, ny, nx_loc) into (nx_loc, ny, nz).
!> \param nx_loc local X slab thickness
!> \param ny global Y grid points
!> \param nz global Z grid points
!> \param src contiguous input slab in (nz, ny, nx_loc) storage order
!> \param dst contiguous target slab in (nx_loc, ny, nz) storage order (accumulated in place)
! **************************************************************************************************
   SUBROUTINE transpose_zyx_add_to_xyz(nx_loc, ny, nz, src, dst)
      INTEGER, INTENT(IN)                                :: nx_loc, ny, nz
      REAL(KIND=dp), DIMENSION(nz, ny, nx_loc), &
         INTENT(IN)                                      :: src
      REAL(KIND=dp), DIMENSION(nx_loc, ny, nz), &
         INTENT(INOUT)                                   :: dst

      IF (nx_loc <= 0 .OR. ny <= 0 .OR. nz <= 0) RETURN
      CALL cp2k_vdw_transpose_zyx_add_to_xyz(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                             INT(nz, KIND=C_INT), src, dst)

   END SUBROUTINE transpose_zyx_add_to_xyz

! **************************************************************************************************
!> \brief Shared Stage 1 helper: prepare transposed density rho_t(nz,ny,nx_loc) and gradient
!>        drho_t(nz,ny,nx_loc,3) for both baseline and persistent-workspace R2C paths.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_prepare_rho_drho(rho_r, rho_g, pw_pool, use_direct_rho_r, have_drho, &
                                       nx_loc, ny, nz, rho_t, drho_t, drho_tot)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: rho_r
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      LOGICAL, INTENT(IN)                                :: use_direct_rho_r, have_drho
      INTEGER, INTENT(IN)                                :: nx_loc, ny, nz
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(OUT)                                     :: rho_t
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :, :), &
         INTENT(OUT)                                     :: drho_t
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :), &
         INTENT(INOUT), OPTIONAL                         :: drho_tot

      INTEGER                                            :: idir, ispin, np, nspin
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: drho
      TYPE(pw_c1d_gs_type)                               :: rho_tot_g, tmp_g
      TYPE(pw_r3d_rs_type)                               :: tmp_r

      np = nx_loc*ny*nz
      nspin = SIZE(rho_r)

      IF (use_direct_rho_r) THEN
         IF (nspin == 1) THEN
            CALL transpose_xyz_to_zyx(nx_loc, ny, nz, rho_r(1)%array, rho_t)
         ELSE
            CALL transpose_xyz_sum2_to_zyx(nx_loc, ny, nz, rho_r(1)%array, rho_r(2)%array, rho_t)
         END IF
         CPASSERT(SIZE(drho_tot, 1) == np .AND. SIZE(drho_tot, 2) == 3)
         CALL MOVE_ALLOC(drho_tot, drho)
         IF (nx_loc > 0) THEN
            CALL cp2k_vdw_transpose_xyz3_to_zyx3(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                                 INT(nz, KIND=C_INT), drho(:, 1), drho(:, 2), &
                                                 drho(:, 3), drho_t(:, :, :, 1), &
                                                 drho_t(:, :, :, 2), drho_t(:, :, :, 3))
         END IF
         DEALLOCATE (drho)
      ELSE
         CALL pw_pool%create_pw(tmp_g)
         CALL pw_pool%create_pw(tmp_r)
         CALL pw_pool%create_pw(rho_tot_g)
         CALL pw_transfer(rho_g(1), rho_tot_g)
         DO ispin = 2, nspin
            CALL pw_transfer(rho_g(ispin), tmp_g)
            CALL pw_axpy(tmp_g, rho_tot_g)
         END DO
         CALL pw_transfer(rho_tot_g, tmp_r)
         CALL transpose_xyz_to_zyx(nx_loc, ny, nz, tmp_r%array, rho_t)

         IF (have_drho) THEN
            CPASSERT(SIZE(drho_tot, 1) == np .AND. SIZE(drho_tot, 2) == 3)
            CALL MOVE_ALLOC(drho_tot, drho)
            IF (nx_loc > 0) THEN
               CALL cp2k_vdw_transpose_xyz3_to_zyx3(INT(nx_loc, KIND=C_INT), &
                                                    INT(ny, KIND=C_INT), INT(nz, KIND=C_INT), &
                                                    drho(:, 1), drho(:, 2), drho(:, 3), &
                                                    drho_t(:, :, :, 1), drho_t(:, :, :, 2), &
                                                    drho_t(:, :, :, 3))
            END IF
            DEALLOCATE (drho)
         ELSE
            DO idir = 1, 3
               CALL pw_copy_derive(rho_tot_g, tmp_g, idir)
               CALL pw_transfer(tmp_g, tmp_r)
               CALL transpose_xyz_to_zyx(nx_loc, ny, nz, tmp_r%array, drho_t(:, :, :, idir))
            END DO
         END IF
         CALL pw_pool%give_back_pw(rho_tot_g)
         CALL pw_pool%give_back_pw(tmp_r)
         CALL pw_pool%give_back_pw(tmp_g)
      END IF

   END SUBROUTINE vdw_r2c_prepare_rho_drho

! **************************************************************************************************
!> \brief Shared Stage 8 helper: validate bounds and scatter transposed potential_t into vxc_rho.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_scatter_vxc(vxc_rho, potential_t, nx_loc, ny, nz, lo, hi)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: vxc_rho
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: potential_t
      INTEGER, INTENT(IN)                                :: nx_loc, ny, nz
      INTEGER, DIMENSION(1:3), INTENT(IN)                :: lo, hi

      INTEGER                                            :: ispin, np

      np = nx_loc*ny*nz
      DO ispin = 1, SIZE(vxc_rho)
         IF (np > 0) THEN
            CPASSERT(ALL(LBOUND(vxc_rho(ispin)%array) == lo))
            CPASSERT(ALL(UBOUND(vxc_rho(ispin)%array) == hi))
         ELSE
            CPASSERT(SIZE(vxc_rho(ispin)%array) == 0)
         END IF
         CALL transpose_zyx_add_to_xyz(nx_loc, ny, nz, potential_t, vxc_rho(ispin)%array)
      END DO

   END SUBROUTINE vdw_r2c_scatter_vxc

! **************************************************************************************************
!> \brief Chunked B=16 16x16 L1-tiled transpose + unit-stride forward 1D X-FFT:
!>        sbuf_h(pitch_loc, nx) -> g_2d(nx, nray_alloc).
!> \param plan cached R2C plan
!> \param sbuf_h received X-ray buffer
!> \param g_2d half-spectrum output (nx, nray_alloc)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_x_fw(plan, sbuf_h, g_2d)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d

#if defined(__FFTW3)
      INTEGER                                            :: ichunk, nb, nchunks, r0, tid
      TYPE(C_PTR)                                        :: p_x

      IF (plan%nray_loc <= 0) RETURN
      nchunks = (plan%nray_loc + 15)/16
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, sbuf_h, g_2d, nchunks) &
!$OMP          PRIVATE(tid, ichunk, r0, nb, p_x)
      tid = 0
!$    tid = omp_get_thread_num()
!$OMP DO SCHEDULE(STATIC)
      DO ichunk = 0, nchunks - 1
         r0 = ichunk*16
         nb = MIN(16, plan%nray_loc - r0)
         IF (nb == 16) THEN
            p_x = plan%plan_x_fw_b16
         ELSE
            p_x = plan%plan_x_fw_rem
         END IF
         CALL cp2k_vdw_x_fft_fw_chunk(INT(plan%nx, KIND=C_INT), INT(plan%pitch_loc, KIND=C_INT), &
                                      INT(r0, KIND=C_INT), INT(nb, KIND=C_INT), p_x, sbuf_h, g_2d, &
                                      plan%x_scratch_a(:, :, tid + 1))
      END DO
!$OMP END DO
!$OMP END PARALLEL
#else
      INTEGER                                            :: stat

      IF (plan%nray_loc <= 0) RETURN
      CALL fft_1dm(plan%plan_x_fw, sbuf_h, g_2d, 1.0_dp, stat)
#endif
   END SUBROUTINE vdw_r2c_x_fw

! **************************************************************************************************
!> \brief Chunked B=16 out-of-place unit-stride backward 1D X-FFT + 16x16 L1-tiled transpose:
!>        g_2d(nx, nray_alloc) [read-only] -> sbuf_h(pitch_loc, nx) with padding zeroed.
!> \param plan cached R2C plan
!> \param g_2d half-spectrum input (nx, nray_alloc), preserved read-only
!> \param sbuf_h X-ray send buffer
! **************************************************************************************************
   SUBROUTINE vdw_r2c_x_bw(plan, g_2d, sbuf_h)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: sbuf_h

      INTEGER                                            :: base, ix, nray_loc, nx, pitch_loc
#if defined(__FFTW3)
      INTEGER                                            :: ichunk, nb, nchunks, r0, tid
      TYPE(C_PTR)                                        :: p_x
#else
      INTEGER                                            :: stat
#endif

      nray_loc = plan%nray_loc
      IF (nray_loc <= 0) RETURN
      nx = plan%nx
      pitch_loc = plan%pitch_loc

#if defined(__FFTW3)
      nchunks = (nray_loc + 15)/16
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, g_2d, sbuf_h, nray_loc, nx, pitch_loc, nchunks) &
!$OMP          PRIVATE(tid, ichunk, r0, nb, p_x)
      tid = 0
!$    tid = omp_get_thread_num()
!$OMP DO SCHEDULE(STATIC)
      DO ichunk = 0, nchunks - 1
         r0 = ichunk*16
         nb = MIN(16, nray_loc - r0)
         IF (nb == 16) THEN
            p_x = plan%plan_x_bw_b16
         ELSE
            p_x = plan%plan_x_bw_rem
         END IF
         CALL cp2k_vdw_x_fft_bw_chunk(INT(nx, KIND=C_INT), INT(pitch_loc, KIND=C_INT), &
                                      INT(r0, KIND=C_INT), INT(nb, KIND=C_INT), p_x, g_2d, sbuf_h, &
                                      plan%x_scratch_a(:, :, tid + 1), &
                                      plan%x_scratch_b(:, :, tid + 1))
      END DO
!$OMP END DO
!$OMP END PARALLEL
#else
      CALL fft_1dm(plan%plan_x_bw, g_2d, sbuf_h, 1.0_dp, stat)
#endif

      IF (pitch_loc > nray_loc) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(nx, nray_loc, pitch_loc, sbuf_h) PRIVATE(ix, base)
         DO ix = 1, nx
            base = pitch_loc*(ix - 1)
            sbuf_h(base + nray_loc + 1:base + pitch_loc) = z_zero
         END DO
!$OMP END PARALLEL DO
      END IF
   END SUBROUTINE vdw_r2c_x_bw

! **************************************************************************************************
!> \brief Fused spline theta evaluation + forward 3D half-Z R2C FFT for one channel -> g_2d.
!>        Evaluates each X-plane directly into thread-local r_pl(nz, ny) from transposed arrays.
!>        Unnormalized (scale = 1.0); normalization by 1/N is applied in G space.
!> \param plan cached R2C plan
!> \param q_mesh spline knots
!> \param d2y_dx2 second derivatives of spline basis
!> \param q0_t transposed q0(nz, ny, nx_loc)
!> \param rho_t transposed total density rho(nz, ny, nx_loc)
!> \param spline_bin_t transposed forward spline bin indices(nz, ny, nx_loc)
!> \param spline_bin8_t if allocated: int8 forward spline bins with vacuum sentinel, used instead
!> \param channel spline channel index (1..nqs)
!> \param pbuf thread-local aligned 2D scratch buffers
!> \param rr_h packed send buffer
!> \param sbuf_h received X-ray buffer
!> \param g_2d half-spectrum output (nx, nray_alloc)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_fw_1ch(plan, q_mesh, d2y_dx2, q0_t, rho_t, spline_bin_t, spline_bin8_t, &
                             channel, pbuf, rr_h, sbuf_h, g_2d)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: q_mesh
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: d2y_dx2
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: q0_t, rho_t
      INTEGER(int_4), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: spline_bin_t
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :), INTENT(IN)                  :: spline_bin8_t
      INTEGER, INTENT(IN)                                :: channel
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: rr_h, sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_fw_1ch'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER                                            :: base, handle, ip, ix, lo, n_plane, nqs, &
                                                            nr, num_pe, nx_loc, ny, nz, nz_h, ro, &
                                                            tid
      LOGICAL                                            :: use_bin8
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl
      REAL(KIND=C_DOUBLE), DIMENSION(SIZE(q_mesh))       :: d2y_ch, q_mesh_loc

      CALL timeset(routineN, handle)

      use_bin8 = ALLOCATED(spline_bin8_t)
      CPASSERT(use_bin8 .OR. ALLOCATED(spline_bin_t))
      nx_loc = plan%nx_loc
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      num_pe = plan%num_pe
      nqs = SIZE(q_mesh)
      CPASSERT(nqs >= 2)
      CPASSERT(INT(nz, int_8)*INT(ny, int_8) <= INT(HUGE(0_C_INT), int_8))
      n_plane = nz*ny
      DO lo = 1, nqs
         q_mesh_loc(lo) = q_mesh(lo)
         d2y_ch(lo) = d2y_dx2(channel, lo)
      END DO

      IF (nx_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, q_mesh_loc, d2y_ch, q0_t, rho_t, spline_bin_t, spline_bin8_t, use_bin8, &
!$OMP                 channel, pbuf, rr_h, nx_loc, ny, nz_h, n_plane, num_pe, nqs) &
!$OMP          PRIVATE(tid, r_pl, c_pl, c_flat, ix, ip, nr, base, ro)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => pbuf(tid)%r_pl
         c_pl => pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            IF (use_bin8) THEN
               CALL cp2k_vdw_spline_theta_plane_b8(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                   INT(channel - 1, KIND=C_INT), q_mesh_loc, d2y_ch, &
                                                   q0_t(:, :, ix), rho_t(:, :, ix), &
                                                   spline_bin8_t(:, :, ix), r_pl)
            ELSE
               CALL cp2k_vdw_spline_theta_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                INT(channel - 1, KIND=C_INT), q_mesh_loc, d2y_ch, &
                                                q0_t(:, :, ix), rho_t(:, :, ix), &
                                                spline_bin_t(:, :, ix), r_pl)
            END IF
            CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl, c_pl)
            DO ip = 0, num_pe - 1
               nr = plan%nray_h(ip)
               IF (nr == 0) CYCLE
               base = plan%sdispl(ip) + plan%pitch_h(ip)*(ix - 1)
               ro = plan%ray_off(ip)
               rr_h(base + 1:base + nr) = c_flat(ro + 1:ro + nr)
               IF (plan%pitch_h(ip) > nr) THEN
                  rr_h(base + nr + 1:base + plan%pitch_h(ip)) = z_zero
               END IF
            END DO
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

      CALL plan%group%alltoall(rr_h, plan%scount, plan%sdispl, sbuf_h, plan%rcount, plan%rdispl)

      IF (plan%nray_loc > 0) THEN
         CALL vdw_r2c_x_fw(plan, sbuf_h, g_2d)
      END IF

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_fw_1ch

! **************************************************************************************************
!> \brief Backward 3D half-Z C2R FFT + fused potential/hpot accumulation for one channel.
!>        Accumulates each X-plane directly from thread-local r_pl(nz, ny) into transposed arrays.
!> \param plan cached R2C plan
!> \param q_mesh spline knots
!> \param d2y_dx2 second derivatives of spline basis
!> \param q0_t transposed q0(nz, ny, nx_loc)
!> \param dq0_drho_t transposed dq0_drho(nz, ny, nx_loc)
!> \param dq0_dgradrho_t transposed dq0_dgradrho(nz, ny, nx_loc)
!> \param spline_bin_t transposed backward spline bin indices(nz, ny, nx_loc)
!> \param spline_bin8_t if allocated: int8 backward spline bins with vacuum sentinel, used instead
!> \param channel spline channel index (1..nqs, ascending order)
!> \param g_2d half-spectrum input (nx, nray_alloc)
!> \param sbuf_h X-ray send buffer
!> \param rr_h received YZ buffer
!> \param pbuf thread-local aligned 2D scratch buffers
!> \param potential_t transposed accumulated potential(nz, ny, nx_loc)
!> \param hpot_t transposed accumulated gradient prefactor(nz, ny, nx_loc)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_bw_1ch(plan, q_mesh, d2y_dx2, q0_t, dq0_drho_t, dq0_dgradrho_t, &
                             spline_bin_t, spline_bin8_t, channel, g_2d, sbuf_h, rr_h, pbuf, &
                             potential_t, hpot_t)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: q_mesh
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: d2y_dx2
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: q0_t, dq0_drho_t, dq0_dgradrho_t
      INTEGER(int_4), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: spline_bin_t
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :), INTENT(IN)                  :: spline_bin8_t
      INTEGER, INTENT(IN)                                :: channel
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: sbuf_h, rr_h
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: potential_t, hpot_t

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_bw_1ch'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER                                            :: base, handle, ip, ix, lo, n_plane, nqs, &
                                                            nr, nray_loc, num_pe, nx_loc, ny, nz, &
                                                            nz_h, ro, tid
      LOGICAL                                            :: use_bin8
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl
      REAL(KIND=C_DOUBLE), DIMENSION(SIZE(q_mesh))       :: d2y_ch, q_mesh_loc

      CALL timeset(routineN, handle)

      use_bin8 = ALLOCATED(spline_bin8_t)
      CPASSERT(use_bin8 .OR. ALLOCATED(spline_bin_t))
      nx_loc = plan%nx_loc
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      num_pe = plan%num_pe
      nray_loc = plan%nray_loc
      nqs = SIZE(q_mesh)
      CPASSERT(nqs >= 2)
      CPASSERT(INT(nz, int_8)*INT(ny, int_8) <= INT(HUGE(0_C_INT), int_8))
      n_plane = nz*ny
      DO lo = 1, nqs
         q_mesh_loc(lo) = q_mesh(lo)
         d2y_ch(lo) = d2y_dx2(channel, lo)
      END DO

      IF (nray_loc > 0) THEN
         CALL vdw_r2c_x_bw(plan, g_2d, sbuf_h)
      END IF

      CALL plan%group%alltoall(sbuf_h, plan%rcount, plan%rdispl, rr_h, plan%scount, plan%sdispl)

      IF (nx_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, q_mesh_loc, d2y_ch, q0_t, dq0_drho_t, dq0_dgradrho_t, spline_bin_t, &
!$OMP                 spline_bin8_t, use_bin8, channel, rr_h, pbuf, potential_t, hpot_t, nx_loc, ny, &
!$OMP                 nz_h, n_plane, num_pe, nqs) &
!$OMP          PRIVATE(tid, r_pl, c_pl, c_flat, ix, ip, nr, base, ro)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => pbuf(tid)%r_pl
         c_pl => pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            DO ip = 0, num_pe - 1
               nr = plan%nray_h(ip)
               IF (nr == 0) CYCLE
               base = plan%sdispl(ip) + plan%pitch_h(ip)*(ix - 1)
               ro = plan%ray_off(ip)
               c_flat(ro + 1:ro + nr) = rr_h(base + 1:base + nr)
            END DO
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl)
            IF (use_bin8) THEN
               CALL cp2k_vdw_accum_pot_plane_b8(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                INT(channel - 1, KIND=C_INT), q_mesh_loc, d2y_ch, &
                                                q0_t(:, :, ix), dq0_drho_t(:, :, ix), &
                                                dq0_dgradrho_t(:, :, ix), spline_bin8_t(:, :, ix), &
                                                r_pl, potential_t(:, :, ix), hpot_t(:, :, ix))
            ELSE
               CALL cp2k_vdw_accum_pot_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                             INT(channel - 1, KIND=C_INT), q_mesh_loc, d2y_ch, &
                                             q0_t(:, :, ix), dq0_drho_t(:, :, ix), &
                                             dq0_dgradrho_t(:, :, ix), spline_bin_t(:, :, ix), &
                                             r_pl, potential_t(:, :, ix), hpot_t(:, :, ix))
            END IF
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_bw_1ch

! **************************************************************************************************
!> \brief Chunked B=16 forward 1D X-FFT for K=2 channels directly from peer-interleaved sbuf_h.
!> \param plan cached R2C plan
!> \param sbuf_h peer-interleaved received X-ray buffer (kc = 2)
!> \param g_2d_0 half-spectrum output for channel 0 (nx, nray_alloc)
!> \param g_2d_1 half-spectrum output for channel 1 (nx, nray_alloc)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_x_fw_2ch(plan, sbuf_h, g_2d_0, g_2d_1)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(IN)                        :: sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d_0, g_2d_1

#if defined(__FFTW3)
      INTEGER                                            :: ichunk, nb, nchunks, r0, tid
      TYPE(C_PTR)                                        :: p_x

      IF (plan%nray_loc <= 0) RETURN
      nchunks = (plan%nray_loc + 15)/16
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, sbuf_h, g_2d_0, g_2d_1, nchunks) &
!$OMP          PRIVATE(tid, ichunk, r0, nb, p_x)
      tid = 0
!$    tid = omp_get_thread_num()
!$OMP DO SCHEDULE(STATIC)
      DO ichunk = 0, nchunks - 1
         r0 = ichunk*16
         nb = MIN(16, plan%nray_loc - r0)
         IF (nb == 16) THEN
            p_x = plan%plan_x_fw_b16
         ELSE
            p_x = plan%plan_x_fw_rem
         END IF
         CALL cp2k_vdw_x_fft_fw_chunk_contig(INT(plan%nx, KIND=C_INT), &
                                             INT(plan%pitch_loc, KIND=C_INT), &
                                             INT(r0, KIND=C_INT), INT(nb, KIND=C_INT), &
                                             2_C_INT, 0_C_INT, p_x, sbuf_h, g_2d_0, &
                                             plan%x_scratch_a(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_fw_chunk_contig(INT(plan%nx, KIND=C_INT), &
                                             INT(plan%pitch_loc, KIND=C_INT), &
                                             INT(r0, KIND=C_INT), INT(nb, KIND=C_INT), &
                                             2_C_INT, 1_C_INT, p_x, sbuf_h, g_2d_1, &
                                             plan%x_scratch_a(:, :, tid + 1))
      END DO
!$OMP END DO
!$OMP END PARALLEL
#else
      MARK_USED(plan)
      MARK_USED(sbuf_h)
      MARK_USED(g_2d_0)
      MARK_USED(g_2d_1)
      CPABORT("vdw_r2c_x_fw_2ch requires FFTW3")
#endif
   END SUBROUTINE vdw_r2c_x_fw_2ch

! **************************************************************************************************
!> \brief Chunked B=16 backward 1D X-FFT for K=2 contiguous [ix][k_ch][ray] into sbuf_h.
!> \param plan cached R2C plan
!> \param g_2d_0 half-spectrum input for channel 0 (nx, nray_alloc), preserved read-only
!> \param g_2d_1 half-spectrum input for channel 1 (nx, nray_alloc), preserved read-only
!> \param sbuf_h contiguous [ix][k_ch][ray] X-ray send buffer (kc = 2) with padding zeroed
! **************************************************************************************************
   SUBROUTINE vdw_r2c_x_bw_2ch(plan, g_2d_0, g_2d_1, sbuf_h)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(IN)                     :: g_2d_0, g_2d_1
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: sbuf_h

#if defined(__FFTW3)
      INTEGER                                            :: ichunk, nb, nchunks, nray_loc, nx, &
                                                            pitch_loc, r0, tid
      TYPE(C_PTR)                                        :: p_x

      nray_loc = plan%nray_loc
      IF (nray_loc <= 0) RETURN
      nx = plan%nx
      pitch_loc = plan%pitch_loc
      nchunks = (nray_loc + 15)/16
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, g_2d_0, g_2d_1, sbuf_h, nray_loc, nx, pitch_loc, nchunks) &
!$OMP          PRIVATE(tid, ichunk, r0, nb, p_x)
      tid = 0
!$    tid = omp_get_thread_num()
!$OMP DO SCHEDULE(STATIC)
      DO ichunk = 0, nchunks - 1
         r0 = ichunk*16
         nb = MIN(16, nray_loc - r0)
         IF (nb == 16) THEN
            p_x = plan%plan_x_bw_b16
         ELSE
            p_x = plan%plan_x_bw_rem
         END IF
         CALL cp2k_vdw_x_fft_bw_chunk_contig(INT(nx, KIND=C_INT), INT(nray_loc, KIND=C_INT), &
                                             INT(pitch_loc, KIND=C_INT), INT(r0, KIND=C_INT), &
                                             INT(nb, KIND=C_INT), 2_C_INT, 0_C_INT, p_x, g_2d_0, &
                                             sbuf_h, plan%x_scratch_a(:, :, tid + 1), &
                                             plan%x_scratch_b(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_bw_chunk_contig(INT(nx, KIND=C_INT), INT(nray_loc, KIND=C_INT), &
                                             INT(pitch_loc, KIND=C_INT), INT(r0, KIND=C_INT), &
                                             INT(nb, KIND=C_INT), 2_C_INT, 1_C_INT, p_x, g_2d_1, &
                                             sbuf_h, plan%x_scratch_a(:, :, tid + 1), &
                                             plan%x_scratch_b(:, :, tid + 1))
      END DO
!$OMP END DO
!$OMP END PARALLEL
#else
      MARK_USED(plan)
      MARK_USED(g_2d_0)
      MARK_USED(g_2d_1)
      MARK_USED(sbuf_h)
      CPABORT("vdw_r2c_x_bw_2ch requires FFTW3")
#endif
   END SUBROUTINE vdw_r2c_x_bw_2ch

! **************************************************************************************************
!> \brief Chunked B=16 forward 1D X-FFT for K=4 contiguous [ix][k_ch][ray] layout.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_x_fw_4ch(plan, sbuf_h, g_2d_0, g_2d_1, g_2d_2, g_2d_3)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(IN)                        :: sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d_0, g_2d_1, g_2d_2, g_2d_3

#if defined(__FFTW3)
      INTEGER                                            :: ichunk, nb, nchunks, r0, tid
      TYPE(C_PTR)                                        :: p_x

      IF (plan%nray_loc <= 0) RETURN
      nchunks = (plan%nray_loc + 15)/16
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, sbuf_h, g_2d_0, g_2d_1, g_2d_2, g_2d_3, nchunks) &
!$OMP          PRIVATE(tid, ichunk, r0, nb, p_x)
      tid = 0
!$    tid = omp_get_thread_num()
!$OMP DO SCHEDULE(STATIC)
      DO ichunk = 0, nchunks - 1
         r0 = ichunk*16
         nb = MIN(16, plan%nray_loc - r0)
         IF (nb == 16) THEN
            p_x = plan%plan_x_fw_b16
         ELSE
            p_x = plan%plan_x_fw_rem
         END IF
         CALL cp2k_vdw_x_fft_fw_chunk_contig(INT(plan%nx, KIND=C_INT), &
                                             INT(plan%pitch_loc, KIND=C_INT), &
                                             INT(r0, KIND=C_INT), INT(nb, KIND=C_INT), &
                                             4_C_INT, 0_C_INT, p_x, sbuf_h, g_2d_0, &
                                             plan%x_scratch_a(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_fw_chunk_contig(INT(plan%nx, KIND=C_INT), &
                                             INT(plan%pitch_loc, KIND=C_INT), &
                                             INT(r0, KIND=C_INT), INT(nb, KIND=C_INT), &
                                             4_C_INT, 1_C_INT, p_x, sbuf_h, g_2d_1, &
                                             plan%x_scratch_a(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_fw_chunk_contig(INT(plan%nx, KIND=C_INT), &
                                             INT(plan%pitch_loc, KIND=C_INT), &
                                             INT(r0, KIND=C_INT), INT(nb, KIND=C_INT), &
                                             4_C_INT, 2_C_INT, p_x, sbuf_h, g_2d_2, &
                                             plan%x_scratch_a(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_fw_chunk_contig(INT(plan%nx, KIND=C_INT), &
                                             INT(plan%pitch_loc, KIND=C_INT), &
                                             INT(r0, KIND=C_INT), INT(nb, KIND=C_INT), &
                                             4_C_INT, 3_C_INT, p_x, sbuf_h, g_2d_3, &
                                             plan%x_scratch_a(:, :, tid + 1))
      END DO
!$OMP END DO
!$OMP END PARALLEL
#else
      MARK_USED(plan)
      MARK_USED(sbuf_h)
      MARK_USED(g_2d_0)
      MARK_USED(g_2d_1)
      MARK_USED(g_2d_2)
      MARK_USED(g_2d_3)
      CPABORT("vdw_r2c_x_fw_4ch requires FFTW3")
#endif
   END SUBROUTINE vdw_r2c_x_fw_4ch

! **************************************************************************************************
!> \brief Chunked B=16 backward 1D X-FFT for K=4 contiguous [ix][k_ch][ray] into sbuf_h.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_x_bw_4ch(plan, g_2d_0, g_2d_1, g_2d_2, g_2d_3, sbuf_h)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(IN)                     :: g_2d_0, g_2d_1, g_2d_2, g_2d_3
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: sbuf_h

#if defined(__FFTW3)
      INTEGER                                            :: ichunk, nb, nchunks, nray_loc, nx, &
                                                            pitch_loc, r0, tid
      TYPE(C_PTR)                                        :: p_x

      nray_loc = plan%nray_loc
      IF (nray_loc <= 0) RETURN
      nx = plan%nx
      pitch_loc = plan%pitch_loc
      nchunks = (nray_loc + 15)/16
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, g_2d_0, g_2d_1, g_2d_2, g_2d_3, sbuf_h, nray_loc, nx, pitch_loc, &
!$OMP                 nchunks) &
!$OMP          PRIVATE(tid, ichunk, r0, nb, p_x)
      tid = 0
!$    tid = omp_get_thread_num()
!$OMP DO SCHEDULE(STATIC)
      DO ichunk = 0, nchunks - 1
         r0 = ichunk*16
         nb = MIN(16, nray_loc - r0)
         IF (nb == 16) THEN
            p_x = plan%plan_x_bw_b16
         ELSE
            p_x = plan%plan_x_bw_rem
         END IF
         CALL cp2k_vdw_x_fft_bw_chunk_contig(INT(nx, KIND=C_INT), INT(nray_loc, KIND=C_INT), &
                                             INT(pitch_loc, KIND=C_INT), INT(r0, KIND=C_INT), &
                                             INT(nb, KIND=C_INT), 4_C_INT, 0_C_INT, p_x, g_2d_0, &
                                             sbuf_h, plan%x_scratch_a(:, :, tid + 1), &
                                             plan%x_scratch_b(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_bw_chunk_contig(INT(nx, KIND=C_INT), INT(nray_loc, KIND=C_INT), &
                                             INT(pitch_loc, KIND=C_INT), INT(r0, KIND=C_INT), &
                                             INT(nb, KIND=C_INT), 4_C_INT, 1_C_INT, p_x, g_2d_1, &
                                             sbuf_h, plan%x_scratch_a(:, :, tid + 1), &
                                             plan%x_scratch_b(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_bw_chunk_contig(INT(nx, KIND=C_INT), INT(nray_loc, KIND=C_INT), &
                                             INT(pitch_loc, KIND=C_INT), INT(r0, KIND=C_INT), &
                                             INT(nb, KIND=C_INT), 4_C_INT, 2_C_INT, p_x, g_2d_2, &
                                             sbuf_h, plan%x_scratch_a(:, :, tid + 1), &
                                             plan%x_scratch_b(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_bw_chunk_contig(INT(nx, KIND=C_INT), INT(nray_loc, KIND=C_INT), &
                                             INT(pitch_loc, KIND=C_INT), INT(r0, KIND=C_INT), &
                                             INT(nb, KIND=C_INT), 4_C_INT, 3_C_INT, p_x, g_2d_3, &
                                             sbuf_h, plan%x_scratch_a(:, :, tid + 1), &
                                             plan%x_scratch_b(:, :, tid + 1))
      END DO
!$OMP END DO
!$OMP END PARALLEL
#else
      MARK_USED(plan)
      MARK_USED(g_2d_0)
      MARK_USED(g_2d_1)
      MARK_USED(g_2d_2)
      MARK_USED(g_2d_3)
      MARK_USED(sbuf_h)
      CPABORT("vdw_r2c_x_bw_4ch requires FFTW3")
#endif
   END SUBROUTINE vdw_r2c_x_bw_4ch

! **************************************************************************************************
!> \brief Fused K=2 spline theta evaluation + forward 3D half-Z R2C FFT for channels (ch, ch + 1).
!> \param plan cached R2C plan (plan%k_eff == 2)
!> \param q_mesh spline knots
!> \param d2y_dx2 second derivatives of spline basis
!> \param q0_t transposed q0(nz, ny, nx_loc)
!> \param rho_t transposed total density rho(nz, ny, nx_loc)
!> \param spline_bin_t transposed forward spline bin indices(nz, ny, nx_loc)
!> \param spline_bin8_t if allocated: int8 forward spline bins with vacuum sentinel
!> \param channel first spline channel index (1..nqs - 1)
!> \param pbuf thread-local aligned 2D scratch buffers (r_pl, r_pl2, c_pl)
!> \param rr_h peer-interleaved packed send buffer (size >= 2 * send_total)
!> \param sbuf_h peer-interleaved received X-ray buffer (size >= 2 * recv_total)
!> \param g_2d_0 half-spectrum output for channel (nx, nray_alloc)
!> \param g_2d_1 half-spectrum output for channel + 1 (nx, nray_alloc)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_fw_2ch(plan, q_mesh, d2y_dx2, q0_t, rho_t, spline_bin_t, spline_bin8_t, &
                             channel, pbuf, rr_h, sbuf_h, g_2d_0, g_2d_1)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: q_mesh
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: d2y_dx2
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: q0_t, rho_t
      INTEGER(int_4), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: spline_bin_t
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :), INTENT(IN)                  :: spline_bin8_t
      INTEGER, INTENT(IN)                                :: channel
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: rr_h, sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d_0, g_2d_1

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_fw_2ch'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER                                            :: handle, ix, lo, n_plane, nqs, num_pe, &
                                                            nx_loc, ny, nz, nz_h, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_h_c, ray_off_c, &
                                                            scount_c, sdispl_c
      LOGICAL                                            :: use_bin8
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl, r_pl2
      REAL(KIND=C_DOUBLE), DIMENSION(SIZE(q_mesh))       :: d2y_ch0, d2y_ch1, q_mesh_loc

      CALL timeset(routineN, handle)

      use_bin8 = ALLOCATED(spline_bin8_t)
      CPASSERT(use_bin8 .OR. ALLOCATED(spline_bin_t))
      nx_loc = plan%nx_loc
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      num_pe = plan%num_pe
      nqs = SIZE(q_mesh)
      CPASSERT(nqs >= 2 .AND. channel >= 1 .AND. channel + 1 <= nqs)
      CPASSERT(plan%k_eff == 2)
      CPASSERT(INT(nz, int_8)*INT(ny, int_8) <= INT(HUGE(0_C_INT), int_8))
      n_plane = nz*ny
      DO lo = 1, nqs
         q_mesh_loc(lo) = q_mesh(lo)
         d2y_ch0(lo) = d2y_dx2(channel, lo)
         d2y_ch1(lo) = d2y_dx2(channel + 1, lo)
      END DO

      IF (nx_loc > 0) THEN
         nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
         pitch_h_c(:) = INT(plan%pitch_h(:), KIND=C_INT)
         ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
         scount_c(:) = INT(plan%scount(:), KIND=C_INT)
         sdispl_c(:) = INT(plan%sdispl(:), KIND=C_INT)
         MARK_USED(scount_c)
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, q_mesh_loc, d2y_ch0, d2y_ch1, q0_t, rho_t, spline_bin_t, &
!$OMP                 spline_bin8_t, use_bin8, channel, pbuf, rr_h, nx_loc, ny, nz_h, n_plane, &
!$OMP                 num_pe, nqs, nray_h_c, pitch_h_c, ray_off_c, sdispl_c) &
!$OMP          PRIVATE(tid, r_pl, r_pl2, c_pl, c_flat, ix)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => pbuf(tid)%r_pl
         r_pl2 => pbuf(tid)%r_pl2
         c_pl => pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            IF (use_bin8) THEN
               CALL cp2k_vdw_spline_theta_plane_k2(INT(n_plane, KIND=C_INT), &
                                                      INT(nqs, KIND=C_INT), &
                                                      INT(channel - 1, KIND=C_INT), q_mesh_loc, &
                                                      d2y_ch0, d2y_ch1, q0_t(:, :, ix), &
                                                      rho_t(:, :, ix), spline_bin8_t(:, :, ix), &
                                                      r_pl, r_pl2)
            ELSE
               CALL cp2k_vdw_spline_theta_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                INT(channel - 1, KIND=C_INT), q_mesh_loc, d2y_ch0, &
                                                q0_t(:, :, ix), rho_t(:, :, ix), &
                                                spline_bin_t(:, :, ix), r_pl)
               CALL cp2k_vdw_spline_theta_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                INT(channel, KIND=C_INT), q_mesh_loc, d2y_ch1, &
                                                q0_t(:, :, ix), rho_t(:, :, ix), &
                                                spline_bin_t(:, :, ix), r_pl2)
            END IF
            CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl, c_pl)
            CALL cp2k_vdw_pack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                            2_C_INT, 0_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                            sdispl_c, c_flat, rr_h)
            CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl2, c_pl)
            CALL cp2k_vdw_pack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                            2_C_INT, 1_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                            sdispl_c, c_flat, rr_h)
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

      CALL plan%group%alltoall(rr_h, plan%scount_k2, plan%sdispl_k2, &
                               sbuf_h, plan%rcount_k2, plan%rdispl_k2)

      IF (plan%nray_loc > 0) THEN
         CALL vdw_r2c_x_fw_2ch(plan, sbuf_h, g_2d_0, g_2d_1)
      END IF

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_fw_2ch

! **************************************************************************************************
!> \brief Backward 3D half-Z C2R FFT + fused K=2 potential/hpot accumulation for (ch, ch + 1).
!> \param plan cached R2C plan (plan%k_eff == 2)
!> \param q_mesh spline knots
!> \param d2y_dx2 second derivatives of spline basis
!> \param q0_t transposed q0(nz, ny, nx_loc)
!> \param dq0_drho_t transposed dq0_drho(nz, ny, nx_loc)
!> \param dq0_dgradrho_t transposed dq0_dgradrho(nz, ny, nx_loc)
!> \param spline_bin_t transposed backward spline bin indices(nz, ny, nx_loc)
!> \param spline_bin8_t if allocated: int8 backward spline bins with vacuum sentinel
!> \param channel first spline channel index (1..nqs - 1, ascending order)
!> \param g_2d_0 half-spectrum input for channel (nx, nray_alloc)
!> \param g_2d_1 half-spectrum input for channel + 1 (nx, nray_alloc)
!> \param sbuf_h peer-interleaved X-ray send buffer (size >= 2 * recv_total)
!> \param rr_h peer-interleaved received YZ buffer (size >= 2 * send_total)
!> \param pbuf thread-local aligned 2D scratch buffers (r_pl, r_pl2, c_pl)
!> \param potential_t transposed accumulated potential(nz, ny, nx_loc)
!> \param hpot_t transposed accumulated gradient prefactor(nz, ny, nx_loc)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_bw_2ch(plan, q_mesh, d2y_dx2, q0_t, dq0_drho_t, dq0_dgradrho_t, &
                             spline_bin_t, spline_bin8_t, channel, g_2d_0, g_2d_1, sbuf_h, rr_h, &
                             pbuf, potential_t, hpot_t)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: q_mesh
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: d2y_dx2
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: q0_t, dq0_drho_t, dq0_dgradrho_t
      INTEGER(int_4), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: spline_bin_t
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :), INTENT(IN)                  :: spline_bin8_t
      INTEGER, INTENT(IN)                                :: channel
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(IN)                     :: g_2d_0, g_2d_1
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: sbuf_h, rr_h
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: potential_t, hpot_t

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_bw_2ch'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER                                            :: handle, ix, lo, n_plane, nqs, &
                                                            nray_loc, num_pe, nx_loc, ny, nz, &
                                                            nz_h, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_h_c, ray_off_c, &
                                                            scount_c, sdispl_c
      LOGICAL                                            :: use_bin8
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl, r_pl2
      REAL(KIND=C_DOUBLE), DIMENSION(SIZE(q_mesh))       :: d2y_ch0, d2y_ch1, q_mesh_loc

      CALL timeset(routineN, handle)

      use_bin8 = ALLOCATED(spline_bin8_t)
      CPASSERT(use_bin8 .OR. ALLOCATED(spline_bin_t))
      nx_loc = plan%nx_loc
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      num_pe = plan%num_pe
      nray_loc = plan%nray_loc
      nqs = SIZE(q_mesh)
      CPASSERT(nqs >= 2 .AND. channel >= 1 .AND. channel + 1 <= nqs)
      CPASSERT(plan%k_eff == 2)
      CPASSERT(INT(nz, int_8)*INT(ny, int_8) <= INT(HUGE(0_C_INT), int_8))
      n_plane = nz*ny
      DO lo = 1, nqs
         q_mesh_loc(lo) = q_mesh(lo)
         d2y_ch0(lo) = d2y_dx2(channel, lo)
         d2y_ch1(lo) = d2y_dx2(channel + 1, lo)
      END DO

      IF (nray_loc > 0) THEN
         CALL vdw_r2c_x_bw_2ch(plan, g_2d_0, g_2d_1, sbuf_h)
      END IF

      CALL plan%group%alltoall(sbuf_h, plan%rcount_k2, plan%rdispl_k2, &
                               rr_h, plan%scount_k2, plan%sdispl_k2)

      IF (nx_loc > 0) THEN
         nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
         pitch_h_c(:) = INT(plan%pitch_h(:), KIND=C_INT)
         ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
         scount_c(:) = INT(plan%scount(:), KIND=C_INT)
         sdispl_c(:) = INT(plan%sdispl(:), KIND=C_INT)
         MARK_USED(scount_c)
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, q_mesh_loc, d2y_ch0, d2y_ch1, q0_t, dq0_drho_t, dq0_dgradrho_t, &
!$OMP                 spline_bin_t, spline_bin8_t, use_bin8, channel, rr_h, pbuf, potential_t, &
!$OMP                 hpot_t, nx_loc, ny, nz_h, n_plane, num_pe, nqs, nray_h_c, pitch_h_c, &
!$OMP                 ray_off_c, sdispl_c) &
!$OMP          PRIVATE(tid, r_pl, r_pl2, c_pl, c_flat, ix)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => pbuf(tid)%r_pl
         r_pl2 => pbuf(tid)%r_pl2
         c_pl => pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                              2_C_INT, 0_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                              sdispl_c, rr_h, c_flat)
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl)
            CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                              2_C_INT, 1_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                              sdispl_c, rr_h, c_flat)
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl2)
            IF (use_bin8) THEN
               CALL cp2k_vdw_accum_pot_plane_k2(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                   INT(channel - 1, KIND=C_INT), q_mesh_loc, &
                                                   d2y_ch0, d2y_ch1, q0_t(:, :, ix), &
                                                   dq0_drho_t(:, :, ix), dq0_dgradrho_t(:, :, ix), &
                                                   spline_bin8_t(:, :, ix), r_pl, r_pl2, &
                                                   potential_t(:, :, ix), hpot_t(:, :, ix))
            ELSE
               CALL cp2k_vdw_accum_pot_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                             INT(channel - 1, KIND=C_INT), q_mesh_loc, d2y_ch0, &
                                             q0_t(:, :, ix), dq0_drho_t(:, :, ix), &
                                             dq0_dgradrho_t(:, :, ix), spline_bin_t(:, :, ix), &
                                             r_pl, potential_t(:, :, ix), hpot_t(:, :, ix))
               CALL cp2k_vdw_accum_pot_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                             INT(channel, KIND=C_INT), q_mesh_loc, d2y_ch1, &
                                             q0_t(:, :, ix), dq0_drho_t(:, :, ix), &
                                             dq0_dgradrho_t(:, :, ix), spline_bin_t(:, :, ix), &
                                             r_pl2, potential_t(:, :, ix), hpot_t(:, :, ix))
            END IF
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_bw_2ch

! **************************************************************************************************
!> \brief Fused K=4 spline theta evaluation + forward 3D half-Z R2C FFT for channels (ch..ch+3).
! **************************************************************************************************
   SUBROUTINE vdw_r2c_fw_4ch(plan, q_mesh, d2y_dx2, q0_t, rho_t, spline_bin_t, spline_bin8_t, &
                             channel, pbuf, rr_h, sbuf_h, g_2d_0, g_2d_1, g_2d_2, g_2d_3)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: q_mesh
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: d2y_dx2
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: q0_t, rho_t
      INTEGER(int_4), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: spline_bin_t
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :), INTENT(IN)                  :: spline_bin8_t
      INTEGER, INTENT(IN)                                :: channel
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: rr_h, sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d_0, g_2d_1, g_2d_2, g_2d_3

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_fw_2ch'

#if defined(__FFTW3)
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER                                            :: handle, ix, lo, n_plane, nqs, num_pe, &
                                                            nx_loc, ny, nz, nz_h, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_h_c, ray_off_c, sdispl_c
      INTEGER(KIND=C_INT64_T)                            :: plane_stride
      INTEGER, DIMENSION(0:plan%num_pe - 1)              :: rc_k4, rd_k4, sc_k4, sd_k4
      LOGICAL                                            :: use_bin8
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl, r_pl2, r_pl3, r_pl4
      REAL(KIND=C_DOUBLE), CONTIGUOUS, &
         DIMENSION(:, :, :), POINTER                     :: k4_scr
      REAL(KIND=C_DOUBLE), DIMENSION(SIZE(q_mesh))       :: d2y_ch0, d2y_ch1, d2y_ch2, d2y_ch3, &
                                                            q_mesh_loc
      TYPE(C_PTR)                                        :: scr_ptr

      CALL timeset(routineN, handle)

      use_bin8 = ALLOCATED(spline_bin8_t)
      CPASSERT(use_bin8 .OR. ALLOCATED(spline_bin_t))
      nx_loc = plan%nx_loc
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      num_pe = plan%num_pe
      nqs = SIZE(q_mesh)
      CPASSERT(nqs >= 4 .AND. channel >= 1 .AND. channel + 3 <= nqs)
      CPASSERT(INT(nz, int_8)*INT(ny, int_8) <= INT(HUGE(0_C_INT), int_8))
      n_plane = nz*ny
      DO lo = 1, nqs
         q_mesh_loc(lo) = q_mesh(lo)
         d2y_ch0(lo) = d2y_dx2(channel, lo)
         d2y_ch1(lo) = d2y_dx2(channel + 1, lo)
         d2y_ch2(lo) = d2y_dx2(channel + 2, lo)
         d2y_ch3(lo) = d2y_dx2(channel + 3, lo)
      END DO

      IF (nx_loc > 0) THEN
         scr_ptr = cp2k_vdw_get_k4_rpl_scratch(INT(plan%nthreads, KIND=C_INT32_T), &
                                               INT(n_plane, KIND=C_INT64_T), plane_stride)
         CPASSERT(C_ASSOCIATED(scr_ptr))
         CALL C_F_POINTER(scr_ptr, k4_scr, [INT(plane_stride), 2, plan%nthreads])
         nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
         pitch_h_c(:) = INT(plan%pitch_h(:), KIND=C_INT)
         ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
         sdispl_c(:) = INT(plan%sdispl(:), KIND=C_INT)
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, q_mesh_loc, d2y_ch0, d2y_ch1, d2y_ch2, d2y_ch3, q0_t, rho_t, &
!$OMP                 spline_bin_t, spline_bin8_t, use_bin8, channel, pbuf, k4_scr, rr_h, &
!$OMP                 nx_loc, ny, nz, nz_h, n_plane, num_pe, nqs, nray_h_c, pitch_h_c, &
!$OMP                 ray_off_c, sdispl_c) &
!$OMP          PRIVATE(tid, r_pl, r_pl2, r_pl3, r_pl4, c_pl, c_flat, ix)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => pbuf(tid)%r_pl
         r_pl2 => pbuf(tid)%r_pl2
         CALL C_F_POINTER(C_LOC(k4_scr(1, 1, tid + 1)), r_pl3, [nz, ny])
         CALL C_F_POINTER(C_LOC(k4_scr(1, 2, tid + 1)), r_pl4, [nz, ny])
         c_pl => pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            IF (use_bin8) THEN
               CALL cp2k_vdw_spline_theta_plane_k4(INT(n_plane, KIND=C_INT), &
                                                   INT(nqs, KIND=C_INT), &
                                                   INT(channel - 1, KIND=C_INT), q_mesh_loc, &
                                                   d2y_ch0, d2y_ch1, d2y_ch2, d2y_ch3, &
                                                   q0_t(:, :, ix), rho_t(:, :, ix), &
                                                   spline_bin8_t(:, :, ix), r_pl, r_pl2, r_pl3, &
                                                   r_pl4)
            ELSE
               CALL cp2k_vdw_spline_theta_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                INT(channel - 1, KIND=C_INT), q_mesh_loc, d2y_ch0, &
                                                q0_t(:, :, ix), rho_t(:, :, ix), &
                                                spline_bin_t(:, :, ix), r_pl)
               CALL cp2k_vdw_spline_theta_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                INT(channel, KIND=C_INT), q_mesh_loc, d2y_ch1, &
                                                q0_t(:, :, ix), rho_t(:, :, ix), &
                                                spline_bin_t(:, :, ix), r_pl2)
               CALL cp2k_vdw_spline_theta_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                INT(channel + 1, KIND=C_INT), q_mesh_loc, d2y_ch2, &
                                                q0_t(:, :, ix), rho_t(:, :, ix), &
                                                spline_bin_t(:, :, ix), r_pl3)
               CALL cp2k_vdw_spline_theta_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                INT(channel + 2, KIND=C_INT), q_mesh_loc, d2y_ch3, &
                                                q0_t(:, :, ix), rho_t(:, :, ix), &
                                                spline_bin_t(:, :, ix), r_pl4)
            END IF
            CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl, c_pl)
            CALL cp2k_vdw_pack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                            4_C_INT, 0_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                            sdispl_c, c_flat, rr_h)
            CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl2, c_pl)
            CALL cp2k_vdw_pack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                            4_C_INT, 1_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                            sdispl_c, c_flat, rr_h)
            CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl3, c_pl)
            CALL cp2k_vdw_pack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                            4_C_INT, 2_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                            sdispl_c, c_flat, rr_h)
            CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl4, c_pl)
            CALL cp2k_vdw_pack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                            4_C_INT, 3_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                            sdispl_c, c_flat, rr_h)
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

      sc_k4(:) = 4*plan%scount(:)
      sd_k4(:) = 4*plan%sdispl(:)
      rc_k4(:) = 4*plan%rcount(:)
      rd_k4(:) = 4*plan%rdispl(:)
      CALL plan%group%alltoall(rr_h, sc_k4, sd_k4, sbuf_h, rc_k4, rd_k4)

      IF (plan%nray_loc > 0) THEN
         CALL vdw_r2c_x_fw_4ch(plan, sbuf_h, g_2d_0, g_2d_1, g_2d_2, g_2d_3)
      END IF

      CALL timestop(handle)
#else
      MARK_USED(plan)
      MARK_USED(q_mesh)
      MARK_USED(d2y_dx2)
      MARK_USED(q0_t)
      MARK_USED(rho_t)
      MARK_USED(spline_bin_t)
      MARK_USED(spline_bin8_t)
      MARK_USED(channel)
      MARK_USED(pbuf)
      MARK_USED(rr_h)
      MARK_USED(sbuf_h)
      MARK_USED(g_2d_0)
      MARK_USED(g_2d_1)
      MARK_USED(g_2d_2)
      MARK_USED(g_2d_3)
      CPABORT("vdw_r2c_fw_4ch requires FFTW3")
#endif
   END SUBROUTINE vdw_r2c_fw_4ch

! **************************************************************************************************
!> \brief Backward 3D half-Z C2R FFT + fused K=4 potential/hpot accumulation for (ch..ch+3).
! **************************************************************************************************
   SUBROUTINE vdw_r2c_bw_4ch(plan, q_mesh, d2y_dx2, q0_t, dq0_drho_t, dq0_dgradrho_t, &
                             spline_bin_t, spline_bin8_t, channel, g_2d_0, g_2d_1, g_2d_2, &
                             g_2d_3, sbuf_h, rr_h, pbuf, potential_t, hpot_t)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: q_mesh
      REAL(KIND=dp), DIMENSION(:, :), INTENT(IN)         :: d2y_dx2
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: q0_t, dq0_drho_t, dq0_dgradrho_t
      INTEGER(int_4), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: spline_bin_t
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :), INTENT(IN)                  :: spline_bin8_t
      INTEGER, INTENT(IN)                                :: channel
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(IN)                     :: g_2d_0, g_2d_1, g_2d_2, g_2d_3
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: sbuf_h, rr_h
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: potential_t, hpot_t

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_bw_2ch'

#if defined(__FFTW3)
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER                                            :: handle, ix, lo, n_plane, nqs, &
                                                            nray_loc, num_pe, nx_loc, ny, nz, &
                                                            nz_h, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_h_c, ray_off_c, sdispl_c
      INTEGER(KIND=C_INT64_T)                            :: plane_stride
      INTEGER, DIMENSION(0:plan%num_pe - 1)              :: rc_k4, rd_k4, sc_k4, sd_k4
      LOGICAL                                            :: use_bin8
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl, r_pl2, r_pl3, r_pl4
      REAL(KIND=C_DOUBLE), CONTIGUOUS, &
         DIMENSION(:, :, :), POINTER                     :: k4_scr
      REAL(KIND=C_DOUBLE), DIMENSION(SIZE(q_mesh))       :: d2y_ch0, d2y_ch1, d2y_ch2, d2y_ch3, &
                                                            q_mesh_loc
      TYPE(C_PTR)                                        :: scr_ptr

      CALL timeset(routineN, handle)

      use_bin8 = ALLOCATED(spline_bin8_t)
      CPASSERT(use_bin8 .OR. ALLOCATED(spline_bin_t))
      nx_loc = plan%nx_loc
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      num_pe = plan%num_pe
      nray_loc = plan%nray_loc
      nqs = SIZE(q_mesh)
      CPASSERT(nqs >= 4 .AND. channel >= 1 .AND. channel + 3 <= nqs)
      CPASSERT(INT(nz, int_8)*INT(ny, int_8) <= INT(HUGE(0_C_INT), int_8))
      n_plane = nz*ny
      DO lo = 1, nqs
         q_mesh_loc(lo) = q_mesh(lo)
         d2y_ch0(lo) = d2y_dx2(channel, lo)
         d2y_ch1(lo) = d2y_dx2(channel + 1, lo)
         d2y_ch2(lo) = d2y_dx2(channel + 2, lo)
         d2y_ch3(lo) = d2y_dx2(channel + 3, lo)
      END DO

      IF (nray_loc > 0) THEN
         CALL vdw_r2c_x_bw_4ch(plan, g_2d_0, g_2d_1, g_2d_2, g_2d_3, sbuf_h)
      END IF

      rc_k4(:) = 4*plan%rcount(:)
      rd_k4(:) = 4*plan%rdispl(:)
      sc_k4(:) = 4*plan%scount(:)
      sd_k4(:) = 4*plan%sdispl(:)
      CALL plan%group%alltoall(sbuf_h, rc_k4, rd_k4, rr_h, sc_k4, sd_k4)

      IF (nx_loc > 0) THEN
         scr_ptr = cp2k_vdw_get_k4_rpl_scratch(INT(plan%nthreads, KIND=C_INT32_T), &
                                               INT(n_plane, KIND=C_INT64_T), plane_stride)
         CPASSERT(C_ASSOCIATED(scr_ptr))
         CALL C_F_POINTER(scr_ptr, k4_scr, [INT(plane_stride), 2, plan%nthreads])
         nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
         pitch_h_c(:) = INT(plan%pitch_h(:), KIND=C_INT)
         ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
         sdispl_c(:) = INT(plan%sdispl(:), KIND=C_INT)
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, q_mesh_loc, d2y_ch0, d2y_ch1, d2y_ch2, d2y_ch3, q0_t, dq0_drho_t, &
!$OMP                 dq0_dgradrho_t, spline_bin_t, spline_bin8_t, use_bin8, channel, rr_h, &
!$OMP                 pbuf, k4_scr, potential_t, hpot_t, nx_loc, ny, nz, nz_h, n_plane, num_pe, &
!$OMP                 nqs, nray_h_c, pitch_h_c, ray_off_c, sdispl_c) &
!$OMP          PRIVATE(tid, r_pl, r_pl2, r_pl3, r_pl4, c_pl, c_flat, ix)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => pbuf(tid)%r_pl
         r_pl2 => pbuf(tid)%r_pl2
         CALL C_F_POINTER(C_LOC(k4_scr(1, 1, tid + 1)), r_pl3, [nz, ny])
         CALL C_F_POINTER(C_LOC(k4_scr(1, 2, tid + 1)), r_pl4, [nz, ny])
         c_pl => pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                              4_C_INT, 0_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                              sdispl_c, rr_h, c_flat)
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl)
            CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                              4_C_INT, 1_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                              sdispl_c, rr_h, c_flat)
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl2)
            CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                              4_C_INT, 2_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                              sdispl_c, rr_h, c_flat)
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl3)
            CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                              4_C_INT, 3_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                              sdispl_c, rr_h, c_flat)
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl4)
            IF (use_bin8) THEN
               CALL cp2k_vdw_accum_pot_plane_k4(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                                INT(channel - 1, KIND=C_INT), q_mesh_loc, &
                                                d2y_ch0, d2y_ch1, d2y_ch2, d2y_ch3, &
                                                q0_t(:, :, ix), dq0_drho_t(:, :, ix), &
                                                dq0_dgradrho_t(:, :, ix), &
                                                spline_bin8_t(:, :, ix), r_pl, r_pl2, r_pl3, &
                                                r_pl4, potential_t(:, :, ix), hpot_t(:, :, ix))
            ELSE
               CALL cp2k_vdw_accum_pot_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                             INT(channel - 1, KIND=C_INT), q_mesh_loc, d2y_ch0, &
                                             q0_t(:, :, ix), dq0_drho_t(:, :, ix), &
                                             dq0_dgradrho_t(:, :, ix), spline_bin_t(:, :, ix), &
                                             r_pl, potential_t(:, :, ix), hpot_t(:, :, ix))
               CALL cp2k_vdw_accum_pot_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                             INT(channel, KIND=C_INT), q_mesh_loc, d2y_ch1, &
                                             q0_t(:, :, ix), dq0_drho_t(:, :, ix), &
                                             dq0_dgradrho_t(:, :, ix), spline_bin_t(:, :, ix), &
                                             r_pl2, potential_t(:, :, ix), hpot_t(:, :, ix))
               CALL cp2k_vdw_accum_pot_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                             INT(channel + 1, KIND=C_INT), q_mesh_loc, d2y_ch2, &
                                             q0_t(:, :, ix), dq0_drho_t(:, :, ix), &
                                             dq0_dgradrho_t(:, :, ix), spline_bin_t(:, :, ix), &
                                             r_pl3, potential_t(:, :, ix), hpot_t(:, :, ix))
               CALL cp2k_vdw_accum_pot_plane(INT(n_plane, KIND=C_INT), INT(nqs, KIND=C_INT), &
                                             INT(channel + 2, KIND=C_INT), q_mesh_loc, d2y_ch3, &
                                             q0_t(:, :, ix), dq0_drho_t(:, :, ix), &
                                             dq0_dgradrho_t(:, :, ix), spline_bin_t(:, :, ix), &
                                             r_pl4, potential_t(:, :, ix), hpot_t(:, :, ix))
            END IF
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

      CALL timestop(handle)
#else
      MARK_USED(plan)
      MARK_USED(q_mesh)
      MARK_USED(d2y_dx2)
      MARK_USED(q0_t)
      MARK_USED(dq0_drho_t)
      MARK_USED(dq0_dgradrho_t)
      MARK_USED(spline_bin_t)
      MARK_USED(spline_bin8_t)
      MARK_USED(channel)
      MARK_USED(g_2d_0)
      MARK_USED(g_2d_1)
      MARK_USED(g_2d_2)
      MARK_USED(g_2d_3)
      MARK_USED(sbuf_h)
      MARK_USED(rr_h)
      MARK_USED(pbuf)
      MARK_USED(potential_t)
      MARK_USED(hpot_t)
      CPABORT("vdw_r2c_bw_4ch requires FFTW3")
#endif
   END SUBROUTINE vdw_r2c_bw_4ch

! **************************************************************************************************
!> \brief Half-spectrum non-local vdW energy and u_i(k) convolution on orthorhombic NS-FULLSPACE.
!>        Pairs (+kx, -kx) with identical |G| via cp2k_vdw_matvec_b2 and folds 1/N normalization
!>        into energy (1/N^2) and u_h (1/N) without scaling u_h by the Hermitian weight w.
!> \param thetas_h half-spectrum theta(nx, nray_alloc, nqs) on input, u_h on output
!> \param plan cached R2C plan
!> \param grid plane-wave grid (supplies live dh_inv and vol on every call)
!> \param dispersion_env dispersion environment
!> \param vdW_xc_energy local energy contribution (caller sums across ranks)
!> \param energy_only skip writing u_h back into thetas_h if true
! **************************************************************************************************
   SUBROUTINE vdW_energy_half(thetas_h, plan, grid, dispersion_env, vdW_xc_energy, energy_only)
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :, :), INTENT(INOUT)               :: thetas_h
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      REAL(KIND=dp), INTENT(OUT)                         :: vdW_xc_energy
      LOGICAL, INTENT(IN)                                :: energy_only

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdW_energy_half'

      INTEGER                                            :: g_ray, handle, iq, iray, ix1, ix2, &
                                                            iy0, iz_h0, j, ky, l, l_half, nqs, &
                                                            nray_loc, nx, ny, nz, nz_h, ray_off_loc
      INTEGER(KIND=int_8)                                :: ngpts
      LOGICAL                                            :: even_nx, even_nz
      REAL(KIND=dp)                                      :: b2(3), b_vec(3), e_acc, g, g2, g2_yz, &
                                                            inv_N, inv_N2, w
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: t1_im, t1_re, t2_im, t2_re, u1_im, &
                                                            u1_re, u2_im, u2_re
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: kernel_of_k
      INTEGER(KIND=C_INT32_T)                            :: hpc_eo, hpc_rc
      INTEGER(KIND=C_INT64_T)                            :: ws_elems
      REAL(KIND=C_DOUBLE)                                :: hpc_b2(3), hpc_e_acc
      TYPE(C_PTR)                                        :: ws_ptr

      CALL timeset(routineN, handle)

      nqs = dispersion_env%nqs
      nx = plan%nx
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      nray_loc = plan%nray_loc
      ray_off_loc = plan%ray_off(plan%my_pos)
      even_nx = (MOD(nx, 2) == 0)
      even_nz = (MOD(nz, 2) == 0)
      l_half = (nx - 1)/2

      ! Recompute reciprocal lattice squared lengths on every call (cell-change safe)
      DO j = 1, 3
         b_vec(:) = twopi*grid%dh_inv(j, :)/REAL(grid%npts(j), KIND=dp)
         b2(j) = DOT_PRODUCT(b_vec, b_vec)
      END DO

      ngpts = INT(nx, KIND=int_8)*INT(ny, KIND=int_8)*INT(nz, KIND=int_8)
      inv_N = 1.0_dp/REAL(ngpts, KIND=dp)
      inv_N2 = inv_N*inv_N
      e_acc = 0.0_dp

      IF (nray_loc > 0 .AND. nqs == 20 .AND. dispersion_env%nr_points >= 1 .AND. &
          SIZE(thetas_h, 1) == nx .AND. SIZE(thetas_h, 2) >= nray_loc .AND. &
          SIZE(thetas_h, 3) == nqs .AND. &
          ASSOCIATED(dispersion_env%kernel) .AND. ASSOCIATED(dispersion_env%d2phi_dk2) .AND. &
          LBOUND(dispersion_env%kernel, 3) == 0 .AND. &
          UBOUND(dispersion_env%kernel, 3) >= dispersion_env%nr_points .AND. &
          LBOUND(dispersion_env%d2phi_dk2, 3) == 0 .AND. &
          UBOUND(dispersion_env%d2phi_dk2, 3) >= dispersion_env%nr_points .AND. &
          IS_CONTIGUOUS(dispersion_env%kernel) .AND. IS_CONTIGUOUS(dispersion_env%d2phi_dk2)) THEN
         hpc_eo = MERGE(1_C_INT32_T, 0_C_INT32_T, energy_only)
         hpc_b2(:) = REAL(b2(:), KIND=C_DOUBLE)
         hpc_e_acc = 0.0_C_DOUBLE
         ws_ptr = C_NULL_PTR
         ws_elems = 0_C_INT64_T
         IF (ASSOCIATED(plan%ws_eh)) THEN
            ws_ptr = C_LOC(plan%ws_eh(1))
            ws_elems = SIZE(plan%ws_eh, KIND=C_INT64_T)
         END IF
         hpc_rc = cp2k_hpc_vdw_energy_half( &
                   INT(nx, KIND=C_INT64_T), INT(ny, KIND=C_INT64_T), &
                   INT(nz, KIND=C_INT64_T), INT(nz_h, KIND=C_INT64_T), &
                   INT(nray_loc, KIND=C_INT64_T), INT(SIZE(thetas_h, 2), KIND=C_INT64_T), &
                   INT(ray_off_loc, KIND=C_INT64_T), INT(nqs, KIND=C_INT64_T), &
                   INT(dispersion_env%nr_points, KIND=C_INT64_T), &
                   REAL(dispersion_env%dk, KIND=C_DOUBLE), &
                   hpc_b2, REAL(inv_N, KIND=C_DOUBLE), hpc_eo, &
                   C_LOC(dispersion_env%kernel(1, 1, 0)), &
                   C_LOC(dispersion_env%d2phi_dk2(1, 1, 0)), &
                   thetas_h, ws_ptr, ws_elems, hpc_e_acc)
         IF (hpc_rc == 0_C_INT32_T) THEN
            vdW_xc_energy = REAL(hpc_e_acc, KIND=dp)*(0.5_dp*grid%vol*inv_N2)
            CALL timestop(handle)
            RETURN
         ELSE IF (hpc_rc == 2_C_INT32_T) THEN
            CPABORT("vdW_energy_half C++20 kernel: |G| >= nr_points * dk")
         END IF
      END IF

      IF (nray_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) &
!$OMP          SHARED(thetas_h, dispersion_env, energy_only, nqs, nx, ny, nz, nz_h, nray_loc, &
!$OMP                 ray_off_loc, even_nx, even_nz, l_half, b2, inv_N) &
!$OMP          PRIVATE(kernel_of_k, t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im, &
!$OMP                  iray, g_ray, iz_h0, iy0, ky, g2_yz, w, g2, g, l, ix1, ix2, iq) &
!$OMP          REDUCTION(+: e_acc)

         ALLOCATE (kernel_of_k(nqs, nqs))
         ALLOCATE (t1_re(nqs), t1_im(nqs), t2_re(nqs), t2_im(nqs))
         ALLOCATE (u1_re(nqs), u1_im(nqs), u2_re(nqs), u2_im(nqs))

!$OMP DO SCHEDULE(STATIC)
         DO iray = 1, nray_loc
            g_ray = ray_off_loc + iray
            iz_h0 = MOD(g_ray - 1, nz_h)
            iy0 = (g_ray - 1)/nz_h
            ky = iy0
            IF (ky > (ny - 1)/2) ky = ky - ny
            g2_yz = REAL(ky, dp)**2*b2(2) + REAL(iz_h0, dp)**2*b2(3)
            IF (iz_h0 == 0 .OR. (even_nz .AND. iz_h0 == nz/2)) THEN
               w = 1.0_dp
            ELSE
               w = 2.0_dp
            END IF

            ! l = 0 (ix = 1, kx = 0)
            g = SQRT(g2_yz)
            CALL interpolate_kernel(g, kernel_of_k, dispersion_env)
            DO iq = 1, nqs
               t1_re(iq) = REAL(thetas_h(1, iray, iq), KIND=dp)
               t1_im(iq) = AIMAG(thetas_h(1, iray, iq))
            END DO
            CALL cp2k_vdw_matvec_b1(INT(nqs, KIND=C_INT), kernel_of_k, t1_re, t1_im, u1_re, u1_im)
            DO iq = 1, nqs
               e_acc = e_acc + w*(u1_re(iq)*t1_re(iq) + u1_im(iq)*t1_im(iq))
            END DO
            IF (.NOT. energy_only) THEN
               DO iq = 1, nqs
                  thetas_h(1, iray, iq) = CMPLX(inv_N*u1_re(iq), inv_N*u1_im(iq), KIND=C_DOUBLE_COMPLEX)
               END DO
            END IF

            ! l = 1 .. (nx - 1)/2: pair kx = +l (ix1 = l + 1) and kx = -l (ix2 = nx + 1 - l)
            DO l = 1, l_half
               ix1 = l + 1
               ix2 = nx + 1 - l
               g2 = REAL(l, dp)**2*b2(1) + g2_yz
               g = SQRT(g2)
               CALL interpolate_kernel(g, kernel_of_k, dispersion_env)
               DO iq = 1, nqs
                  t1_re(iq) = REAL(thetas_h(ix1, iray, iq), KIND=dp)
                  t1_im(iq) = AIMAG(thetas_h(ix1, iray, iq))
                  t2_re(iq) = REAL(thetas_h(ix2, iray, iq), KIND=dp)
                  t2_im(iq) = AIMAG(thetas_h(ix2, iray, iq))
               END DO
               CALL cp2k_vdw_matvec_b2(INT(nqs, KIND=C_INT), kernel_of_k, t1_re, t1_im, t2_re, t2_im, &
                                       u1_re, u1_im, u2_re, u2_im)
               DO iq = 1, nqs
                  e_acc = e_acc + w*(u1_re(iq)*t1_re(iq) + u1_im(iq)*t1_im(iq))
               END DO
               DO iq = 1, nqs
                  e_acc = e_acc + w*(u2_re(iq)*t2_re(iq) + u2_im(iq)*t2_im(iq))
               END DO
               IF (.NOT. energy_only) THEN
                  DO iq = 1, nqs
                     thetas_h(ix1, iray, iq) = CMPLX(inv_N*u1_re(iq), inv_N*u1_im(iq), KIND=C_DOUBLE_COMPLEX)
                     thetas_h(ix2, iray, iq) = CMPLX(inv_N*u2_re(iq), inv_N*u2_im(iq), KIND=C_DOUBLE_COMPLEX)
                  END DO
               END IF
            END DO

            ! Even nx Nyquist mode: l = nx/2 (ix = nx/2 + 1)
            IF (even_nx) THEN
               ix1 = nx/2 + 1
               g2 = REAL(nx/2, dp)**2*b2(1) + g2_yz
               g = SQRT(g2)
               CALL interpolate_kernel(g, kernel_of_k, dispersion_env)
               DO iq = 1, nqs
                  t1_re(iq) = REAL(thetas_h(ix1, iray, iq), KIND=dp)
                  t1_im(iq) = AIMAG(thetas_h(ix1, iray, iq))
               END DO
               CALL cp2k_vdw_matvec_b1(INT(nqs, KIND=C_INT), kernel_of_k, t1_re, t1_im, u1_re, u1_im)
               DO iq = 1, nqs
                  e_acc = e_acc + w*(u1_re(iq)*t1_re(iq) + u1_im(iq)*t1_im(iq))
               END DO
               IF (.NOT. energy_only) THEN
                  DO iq = 1, nqs
                     thetas_h(ix1, iray, iq) = CMPLX(inv_N*u1_re(iq), inv_N*u1_im(iq), KIND=C_DOUBLE_COMPLEX)
                  END DO
               END IF
            END IF
         END DO
!$OMP END DO

         DEALLOCATE (t1_re, t1_im, t2_re, t2_im, u1_re, u1_im, u2_re, u2_im)
         DEALLOCATE (kernel_of_k)
!$OMP END PARALLEL
      END IF

      vdW_xc_energy = e_acc*(0.5_dp*grid%vol*inv_N2)

      CALL timestop(handle)

   END SUBROUTINE vdW_energy_half

! **************************************************************************************************
!> \brief Half-spectrum R2C/C2R evaluation of -div(hpot_t * drho_t), accumulated into potential_t.
!>        Fuses hpot_t * drho_t directly into thread-local r_pl(nz, ny) per X-plane and zeroes only
!>        the Nyquist axis component on even axes so C2R matches Re(BWFFT(-i*G*F)).
!> \param plan cached R2C plan
!> \param grid plane-wave grid
!> \param hpot_t transposed gradient prefactor(nz, ny, nx_loc)
!> \param drho_t transposed total density gradient(nz, ny, nx_loc, 3)
!> \param potential_t transposed potential(nz, ny, nx_loc), updated in place with -div(hpot*drho)
!> \param pbuf thread-local aligned 2D scratch buffers
!> \param rr_h packed MPI send/recv buffer
!> \param sbuf_h X-ray buffer
! **************************************************************************************************
   SUBROUTINE vdw_r2c_div_hpot(plan, grid, hpot_t, drho_t, potential_t, pbuf, rr_h, sbuf_h, &
                               div_h_ext, tmp_h_ext)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      REAL(KIND=dp), DIMENSION(:, :, :), INTENT(IN)      :: hpot_t
      REAL(KIND=dp), DIMENSION(:, :, :, :), INTENT(IN)   :: drho_t
      REAL(KIND=dp), DIMENSION(:, :, :), INTENT(INOUT)   :: potential_t
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: rr_h, sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT), OPTIONAL, &
         TARGET                                          :: div_h_ext, tmp_h_ext

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_div_hpot'

      COMPLEX(KIND=C_DOUBLE_COMPLEX)                     :: z
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl, div_h, tmp_h
      INTEGER :: base, g_ray, handle, idir, ip, iray, ix, iy, iy0, iz, iz_h0, j, kx, kx_eff, ky, &
         ky_eff, kz_eff, nr, nray_loc, num_pe, nx, nx_loc, ny, nyq_x, nyq_y, nyq_z, nz, nz_h, &
         ray_off_loc, ro, tid
      INTEGER(KIND=int_8)                                :: ngpts
      LOGICAL                                            :: own_bufs
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl
      REAL(KIND=dp)                                      :: b_vec(3, 3), g_scaled, inv_N

      CALL timeset(routineN, handle)

      nx = plan%nx
      nx_loc = plan%nx_loc
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      num_pe = plan%num_pe
      nray_loc = plan%nray_loc
      ray_off_loc = plan%ray_off(plan%my_pos)

      ngpts = INT(nx, KIND=int_8)*INT(ny, KIND=int_8)*INT(nz, KIND=int_8)
      inv_N = 1.0_dp/REAL(ngpts, KIND=dp)

      DO j = 1, 3
         b_vec(:, j) = twopi*grid%dh_inv(j, :)/REAL(grid%npts(j), KIND=dp)
      END DO
      nyq_x = MERGE(-nx/2, HUGE(1), MOD(nx, 2) == 0)
      nyq_y = MERGE(-ny/2, HUGE(1), MOD(ny, 2) == 0)
      nyq_z = MERGE(nz/2, HUGE(1), MOD(nz, 2) == 0)

      NULLIFY (div_h, tmp_h)
      own_bufs = .NOT. (PRESENT(div_h_ext) .AND. PRESENT(tmp_h_ext))
      IF (own_bufs) THEN
         CALL fftw_alloc(div_h, [nx, plan%nray_alloc])
         IF (.NOT. ASSOCIATED(div_h)) CPABORT("fftw_alloc failed for vdW div_h buffer")
         CALL fftw_alloc(tmp_h, [nx, plan%nray_alloc])
         IF (.NOT. ASSOCIATED(tmp_h)) CPABORT("fftw_alloc failed for vdW tmp_h buffer")
      ELSE
         div_h => div_h_ext
         tmp_h => tmp_h_ext
      END IF
      div_h = z_zero

      DO idir = 1, 3
         IF (nx_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, hpot_t, drho_t, idir, pbuf, rr_h, nx_loc, ny, nz, nz_h, num_pe) &
!$OMP          PRIVATE(tid, r_pl, c_pl, c_flat, ix, iy, iz, ip, nr, base, ro)
            tid = 0
!$          tid = omp_get_thread_num()
            r_pl => pbuf(tid)%r_pl
            c_pl => pbuf(tid)%c_pl
            c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
            DO ix = 1, nx_loc
               DO iy = 1, ny
                  DO iz = 1, nz
                     r_pl(iz, iy) = hpot_t(iz, iy, ix)*drho_t(iz, iy, ix, idir)
                  END DO
               END DO
               CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl, c_pl)
               DO ip = 0, num_pe - 1
                  nr = plan%nray_h(ip)
                  IF (nr == 0) CYCLE
                  base = plan%sdispl(ip) + plan%pitch_h(ip)*(ix - 1)
                  ro = plan%ray_off(ip)
                  rr_h(base + 1:base + nr) = c_flat(ro + 1:ro + nr)
                  IF (plan%pitch_h(ip) > nr) THEN
                     rr_h(base + nr + 1:base + plan%pitch_h(ip)) = z_zero
                  END IF
               END DO
            END DO
!$OMP END DO
!$OMP END PARALLEL
         END IF

         CALL plan%group%alltoall(rr_h, plan%scount, plan%sdispl, sbuf_h, plan%rcount, plan%rdispl)

         IF (nray_loc > 0) THEN
            CALL vdw_r2c_x_fw(plan, sbuf_h, tmp_h)
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(nray_loc, ray_off_loc, nx, ny, nz_h, nyq_x, nyq_y, nyq_z, &
!$OMP                    b_vec, idir, inv_N, tmp_h, div_h) &
!$OMP             PRIVATE(iray, g_ray, iz_h0, iy0, ky, ky_eff, kz_eff, ix, kx, kx_eff, g_scaled, z)
            DO iray = 1, nray_loc
               g_ray = ray_off_loc + iray
               iz_h0 = MOD(g_ray - 1, nz_h)
               iy0 = (g_ray - 1)/nz_h
               ky = iy0
               IF (ky > (ny - 1)/2) ky = ky - ny
               ky_eff = MERGE(0, ky, ky == nyq_y)
               kz_eff = MERGE(0, iz_h0, iz_h0 == nyq_z)
               DO ix = 1, nx
                  kx = ix - 1
                  IF (kx > (nx - 1)/2) kx = kx - nx
                  kx_eff = MERGE(0, kx, kx == nyq_x)
                  g_scaled = (REAL(kx_eff, dp)*b_vec(idir, 1) + &
                              REAL(ky_eff, dp)*b_vec(idir, 2) + &
                              REAL(kz_eff, dp)*b_vec(idir, 3))*inv_N
                  z = tmp_h(ix, iray)
                  ! -i * g_eff * inv_N * z
                  div_h(ix, iray) = div_h(ix, iray) + &
                                    CMPLX(AIMAG(z)*g_scaled, -REAL(z, KIND=dp)*g_scaled, KIND=C_DOUBLE_COMPLEX)
               END DO
            END DO
!$OMP END PARALLEL DO
         END IF
      END DO

      CALL vdw_r2c_div_hpot_bw(plan, div_h, potential_t, pbuf, rr_h, sbuf_h)

      IF (own_bufs) THEN
         CALL fftw_dealloc(div_h)
         CALL fftw_dealloc(tmp_h)
      END IF

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_div_hpot

! **************************************************************************************************
!> \brief Shared backward tail for -div(hpot * grad rho): 1D X-IFFT -> Alltoall -> 2D C2R -> add.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_div_hpot_bw(plan, div_h, potential_t, pbuf, rr_h, sbuf_h)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: div_h
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: potential_t
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: rr_h, sbuf_h

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER                                            :: ix, nray_loc, num_pe, nx, nx_loc, ny, &
                                                            nz, nz_h, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_h_c, ray_off_c, sdispl_c
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl

      nx = plan%nx; nx_loc = plan%nx_loc; ny = plan%ny; nz = plan%nz; nz_h = plan%nz_h
      num_pe = plan%num_pe; nray_loc = plan%nray_loc
      nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
      pitch_h_c(:) = INT(plan%pitch_h(:), KIND=C_INT)
      ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
      sdispl_c(:) = INT(plan%sdispl(:), KIND=C_INT)

      IF (nray_loc > 0) THEN
         CALL vdw_r2c_x_bw(plan, div_h, sbuf_h)
      END IF

      CALL plan%group%alltoall(sbuf_h, plan%rcount, plan%rdispl, rr_h, plan%scount, plan%sdispl)

      IF (nx_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, rr_h, pbuf, potential_t, nx_loc, ny, nz, nz_h, num_pe, &
!$OMP                 nray_h_c, pitch_h_c, ray_off_c, sdispl_c) &
!$OMP          PRIVATE(tid, r_pl, c_pl, c_flat, ix)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => pbuf(tid)%r_pl
         c_pl => pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            CALL cp2k_vdw_unpack_plane(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                       nray_h_c, pitch_h_c, ray_off_c, sdispl_c, rr_h, c_flat)
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl)
            CALL cp2k_vdw_add_inplace_plane(INT(ny*nz, KIND=C_INT), potential_t(:, :, ix), r_pl)
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

   END SUBROUTINE vdw_r2c_div_hpot_bw

! **************************************************************************************************
!> \brief This routine finds the non-local correlation contribution to the potential
!> (i.e. the derivative of the non-local piece of the energy with respect to
!> density) given in SOLER equation 10.  The u_alpha(k) functions were found
!> while calculating the energy. They are passed in as the matrix u_vdW.
!> Most of the required derivatives were calculated in the "get_q0_on_grid"
!> routine, but the derivative of the interpolation polynomials, P_alpha(q),
!> (SOLER equation 3) with respect to q is interpolated here, along with the
!> polynomials themselves.
!> \param q0 ...
!> \param dq0_drho ...
!> \param dq0_dgradrho ...
!> \param total_rho ...
!> \param u_vdW ...
!> \param potential ...
!> \param h_prefactor ...
!> \param dispersion_env ...
!> \param drho ...
!> \param dvol ...
!> \param virial ...
!> \par History
!> OpenMP added: Aug 2016  MTucker
! **************************************************************************************************
   SUBROUTINE get_potential(q0, dq0_drho, dq0_dgradrho, total_rho, u_vdW, potential, h_prefactor, &
                            dispersion_env, drho, dvol, virial)

      REAL(dp), DIMENSION(:), INTENT(in)                 :: q0, dq0_drho, dq0_dgradrho, total_rho
      REAL(dp), DIMENSION(:, :), INTENT(in)              :: u_vdW
      REAL(dp), DIMENSION(:), INTENT(out)                :: potential, h_prefactor
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      REAL(dp), DIMENSION(:, :), INTENT(in), OPTIONAL    :: drho
      REAL(dp), INTENT(IN), OPTIONAL                     :: dvol
      TYPE(virial_type), OPTIONAL, POINTER               :: virial

      CHARACTER(len=*), PARAMETER                        :: routineN = 'get_potential'

      INTEGER                                            :: handle, i_grid, l, m, nl_type, nqs, P_i, &
                                                            q, q_hi, q_low
      LOGICAL                                            :: use_virial
      REAL(dp)                                           :: a, b, b_value, c, const, d, dP_dq0, dq, &
                                                            dq_6, e, f, P, prefactor, tmp_1_2, &
                                                            tmp_1_4, tmp_3_4
      REAL(dp), ALLOCATABLE, DIMENSION(:)                :: y
      REAL(dp), DIMENSION(3, 3)                          :: virial_thread
      REAL(dp), DIMENSION(:), POINTER                    :: q_mesh
      REAL(dp), DIMENSION(:, :), POINTER                 :: d2y_dx2

      CALL timeset(routineN, handle)

      use_virial = PRESENT(virial)
      CPASSERT(.NOT. use_virial .OR. PRESENT(drho))
      CPASSERT(.NOT. use_virial .OR. PRESENT(dvol))

      virial_thread(:, :) = 0.0_dp ! always initialize to avoid floating point exceptions in OMP REDUCTION
      b_value = dispersion_env%b_value
      const = 1.0_dp/(3.0_dp*b_value**(3.0_dp/2.0_dp)*pi**(5.0_dp/4.0_dp))
      potential = 0.0_dp
      h_prefactor = 0.0_dp

      d2y_dx2 => dispersion_env%d2y_dx2
      q_mesh => dispersion_env%q_mesh
      nqs = dispersion_env%nqs
      nl_type = dispersion_env%nl_type

!$OMP PARALLEL DEFAULT( NONE )                                         &
!$OMP           SHARED( nqs, u_vdW, q_mesh, q0, d2y_dx2, nl_type       &
!$OMP                 , potential, h_prefactor                         &
!$OMP                 , dq0_drho, dq0_dgradrho, total_rho, const       &
!$OMP                 , use_virial, drho, dvol, virial                 &
!$OMP                 )                                                &
!$OMP          PRIVATE( y                                              &
!$OMP                 , q_low, q_hi, q, dq, dq_6, A, b, c, d, e, f     &
!$OMP                 , P_i, dP_dq0, P, prefactor, l, m                &
!$OMP                 , tmp_1_2, tmp_1_4, tmp_3_4                      &
!$OMP                 )                                                &
!$OMP        REDUCTION(+: virial_thread                                &
!$OMP                 )

      ALLOCATE (y(nqs))

!$OMP DO
      DO i_grid = 1, SIZE(u_vdW, 1)
         q_low = 1
         q_hi = nqs
         ! Figure out which bin our value of q0 is in in the q_mesh
         DO WHILE ((q_hi - q_low) > 1)
            q = INT((q_hi + q_low)/2)
            IF (q_mesh(q) > q0(i_grid)) THEN
               q_hi = q
            ELSE
               q_low = q
            END IF
         END DO
         IF (q_hi == q_low) CPABORT("get_potential:  qhi == qlow")

         dq = q_mesh(q_hi) - q_mesh(q_low)
         dq_6 = dq/6.0_dp

         a = (q_mesh(q_hi) - q0(i_grid))/dq
         b = (q0(i_grid) - q_mesh(q_low))/dq
         c = (a**3 - a)*dq*dq_6
         d = (b**3 - b)*dq*dq_6
         e = (3.0_dp*a**2 - 1.0_dp)*dq_6
         f = (3.0_dp*b**2 - 1.0_dp)*dq_6

         DO P_i = 1, nqs
            y = 0.0_dp
            y(P_i) = 1.0_dp
            dP_dq0 = (y(q_hi) - y(q_low))/dq - e*d2y_dx2(P_i, q_low) + f*d2y_dx2(P_i, q_hi)
            P = a*y(q_low) + b*y(q_hi) + c*d2y_dx2(P_i, q_low) + d*d2y_dx2(P_i, q_hi)
            !! The first term in equation 13 of SOLER
            SELECT CASE (nl_type)
            CASE DEFAULT
               CPABORT("Unknown vdW-DF functional")
            CASE (vdw_nl_DRSLL, vdw_nl_LMKLL)
               potential(i_grid) = potential(i_grid) + u_vdW(i_grid, P_i)*(P + dP_dq0*dq0_drho(i_grid))
               prefactor = u_vdW(i_grid, P_i)*dP_dq0*dq0_dgradrho(i_grid)
            CASE (vdw_nl_RVV10)
               IF (total_rho(i_grid) > epsr) THEN
                  tmp_1_2 = SQRT(total_rho(i_grid))
                  tmp_1_4 = SQRT(tmp_1_2) ! == total_rho(i_grid)**(1.0_dp/4.0_dp)
                  tmp_3_4 = tmp_1_4*tmp_1_4*tmp_1_4 ! == total_rho(i_grid)**(3.0_dp/4.0_dp)
                  potential(i_grid) = potential(i_grid) &
                                      + u_vdW(i_grid, P_i)*(const*0.75_dp/tmp_1_4*P &
                                                            + const*tmp_3_4*dP_dq0*dq0_drho(i_grid))
                  prefactor = u_vdW(i_grid, P_i)*const*tmp_3_4*dP_dq0*dq0_dgradrho(i_grid)
               ELSE
                  prefactor = 0.0_dp
               END IF
            END SELECT
            IF (q0(i_grid) /= q_mesh(nqs)) THEN
               h_prefactor(i_grid) = h_prefactor(i_grid) + prefactor
            END IF

            IF (use_virial .AND. ABS(prefactor) > 0.0_dp) THEN
               SELECT CASE (nl_type)
               CASE DEFAULT
                  ! do nothing
               CASE (vdw_nl_RVV10)
                  prefactor = 0.5_dp*prefactor
               END SELECT
               prefactor = prefactor*dvol
               DO l = 1, 3
                  DO m = 1, l
                     virial_thread(l, m) = virial_thread(l, m) - prefactor*drho(i_grid, l)*drho(i_grid, m)
                  END DO
               END DO
            END IF

         END DO ! P_i = 1, nqs
      END DO ! i_grid = 1, SIZE(u_vdW, 1)
!$OMP END DO

      DEALLOCATE (y)
!$OMP END PARALLEL

      IF (use_virial) THEN
         DO l = 1, 3
            DO m = 1, (l - 1)
               virial%pv_xc(l, m) = virial%pv_xc(l, m) + virial_thread(l, m)
               virial%pv_xc(m, l) = virial%pv_xc(l, m)
            END DO
            m = l
            virial%pv_xc(l, m) = virial%pv_xc(l, m) + virial_thread(l, m)
         END DO
      END IF

      CALL timestop(handle)
   END SUBROUTINE get_potential

! **************************************************************************************************
!> \brief calculates exponent = sum(from i=1 to hi, ((alpha)**i)/i) ) without <<< calling power >>>
!> \param hi = upper index for sum
!> \param alpha ...
!> \param exponent = output value
!> \par History
!>     Created:  MTucker, Aug 2016
! **************************************************************************************************
   ELEMENTAL SUBROUTINE calculate_exponent(hi, alpha, exponent)
      INTEGER, INTENT(in)                                :: hi
      REAL(dp), INTENT(in)                               :: alpha
      REAL(dp), INTENT(out)                              :: exponent

      INTEGER                                            :: i
      REAL(dp)                                           :: multiplier

      multiplier = alpha
      exponent = alpha

      DO i = 2, hi
         multiplier = multiplier*alpha
         exponent = exponent + (multiplier/i)
      END DO
   END SUBROUTINE calculate_exponent

! **************************************************************************************************
!> \brief calculate exponent = sum(from i=1 to hi, ((alpha)**i)/i) )  without calling power
!>        also calculates derivative using similar series
!> \param hi = upper index for sum
!> \param alpha ...
!> \param exponent = output value
!> \param derivative ...
!> \par History
!>     Created:  MTucker, Aug 2016
! **************************************************************************************************
   ELEMENTAL SUBROUTINE calculate_exponent_derivative(hi, alpha, exponent, derivative)
      INTEGER, INTENT(in)                                :: hi
      REAL(dp), INTENT(in)                               :: alpha
      REAL(dp), INTENT(out)                              :: exponent, derivative

      INTEGER                                            :: i
      REAL(dp)                                           :: multiplier

      derivative = 0.0d0
      multiplier = 1.0d0
      exponent = 0.0d0

      DO i = 1, hi
         derivative = derivative + multiplier
         multiplier = multiplier*alpha
         exponent = exponent + (multiplier/i)
      END DO
   END SUBROUTINE calculate_exponent_derivative

   !! This routine first calculates the q value defined in (DION equations 11 and 12), then
   !! saturates it according to (SOLER equation 5).
! **************************************************************************************************
!> \brief OpenMP-chunked C kernel dispatch for contiguous get_q0_on_grid_vdw arrays.
!> \param n ...
!> \param q_cut ...
!> \param q_min ...
!> \param Z_ab ...
!> \param total_rho ...
!> \param gx ...
!> \param gy ...
!> \param gz ...
!> \param q0 ...
!> \param dq0_drho ...
!> \param dq0_dgradrho ...
! **************************************************************************************************
   SUBROUTINE get_q0_on_grid_vdw_contig(n, q_cut, q_min, Z_ab, total_rho, gx, gy, gz, &
                                        q0, dq0_drho, dq0_dgradrho)
      INTEGER, INTENT(IN)                                :: n
      REAL(dp), INTENT(IN)                               :: q_cut, q_min, Z_ab
      REAL(dp), DIMENSION(n), INTENT(IN)                 :: total_rho, gx, gy, gz
      REAL(dp), DIMENSION(n), INTENT(OUT)                :: q0, dq0_drho, dq0_dgradrho

      INTEGER, PARAMETER                                 :: chunk_size = 4096

      INTEGER                                            :: chunk_len, i_grid

!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(DYNAMIC, 1) &
!$OMP             SHARED(total_rho, gx, gy, gz, q0, dq0_drho, dq0_dgradrho, n, q_cut, q_min, Z_ab) &
!$OMP             PRIVATE(i_grid, chunk_len)
      DO i_grid = 1, n, chunk_size
         chunk_len = MIN(chunk_size, n - i_grid + 1)
         CALL cp2k_vdw_get_q0_vdw(INT(chunk_len, KIND=C_INT), q_cut, q_min, Z_ab, epsr, &
                                  total_rho(i_grid), gx(i_grid), gy(i_grid), gz(i_grid), &
                                  q0(i_grid), dq0_drho(i_grid), dq0_dgradrho(i_grid))
      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE get_q0_on_grid_vdw_contig

! **************************************************************************************************
!> \brief This routine first calculates the q value defined in (DION equations 11 and 12), then
!> saturates it according to (SOLER equation 5).
!> \param total_rho ...
!> \param gradient_rho ...
!> \param q0 ...
!> \param dq0_drho ...
!> \param dq0_dgradrho ...
!> \param dispersion_env ...
! **************************************************************************************************
   SUBROUTINE get_q0_on_grid_vdw(total_rho, gradient_rho, q0, dq0_drho, dq0_dgradrho, dispersion_env)
      !!
      !! more specifically it calculates the following
      !!
      !!     q0(ir) = q0 as defined above
      !!     dq0_drho(ir) = total_rho * d q0 /d rho
      !!     dq0_dgradrho = total_rho / |gradient_rho| * d q0 / d |gradient_rho|
      !!
      REAL(dp), INTENT(IN)                               :: total_rho(:), gradient_rho(:, :)
      REAL(dp), INTENT(OUT)                              :: q0(:), dq0_drho(:), dq0_dgradrho(:)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER, PARAMETER                                 :: m_cut = 12
      REAL(dp), PARAMETER :: LDA_A = 0.031091_dp, LDA_a1 = 0.2137_dp, LDA_b1 = 7.5957_dp, &
         LDA_b2 = 3.5876_dp, LDA_b3 = 1.6382_dp, LDA_b4 = 0.49294_dp

      INTEGER                                            :: i_grid, n
      REAL(dp)                                           :: dq0_dq, exponent, gradient_correction, &
                                                            kF, LDA_1, LDA_2, q, q__q_cut, q_cut, &
                                                            q_min, r_s, sqrt_r_s, Z_ab

      q_cut = dispersion_env%q_cut
      q_min = dispersion_env%q_min
      SELECT CASE (dispersion_env%nl_type)
      CASE DEFAULT
         CPABORT("Unknown vdW-DF functional")
      CASE (vdw_nl_DRSLL)
         Z_ab = -0.8491_dp
      CASE (vdw_nl_LMKLL)
         Z_ab = -1.887_dp
      END SELECT

      n = SIZE(total_rho)
      IF (n <= 0) RETURN
      IF (IS_CONTIGUOUS(total_rho) .AND. &
          IS_CONTIGUOUS(gradient_rho(1:n, 1)) .AND. &
          IS_CONTIGUOUS(gradient_rho(1:n, 2)) .AND. &
          IS_CONTIGUOUS(gradient_rho(1:n, 3)) .AND. &
          IS_CONTIGUOUS(q0) .AND. &
          IS_CONTIGUOUS(dq0_drho) .AND. &
          IS_CONTIGUOUS(dq0_dgradrho)) THEN
         CALL get_q0_on_grid_vdw_contig(n, q_cut, q_min, Z_ab, total_rho, &
                                        gradient_rho(1:n, 1), gradient_rho(1:n, 2), &
                                        gradient_rho(1:n, 3), q0, dq0_drho, dq0_dgradrho)
         RETURN
      END IF

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(total_rho, gradient_rho, q0, dq0_drho, dq0_dgradrho, q_cut, q_min, Z_ab) &
!$OMP             PRIVATE(dq0_dq, exponent, gradient_correction, kF, LDA_1, LDA_2, q, q__q_cut, r_s, sqrt_r_s)
      DO i_grid = 1, SIZE(total_rho)

         !! This prevents numerical problems.  If the charge density is negative (an
         !! unphysical situation), we simply treat it as very small.  In that case,
         !! q0 will be very large and will be saturated.  For a saturated q0 the derivative
         !! dq0_dq will be 0 so we set q0 = q_cut and dq0_drho = dq0_dgradrho = 0 and go on
         !! to the next point.
         !! ------------------------------------------------------------------------------------
         IF (total_rho(i_grid) < epsr) THEN
            q0(i_grid) = q_cut
            dq0_drho(i_grid) = 0.0_dp
            dq0_dgradrho(i_grid) = 0.0_dp
            CYCLE
         END IF
         !! ------------------------------------------------------------------------------------
         !! Calculate some intermediate values needed to find q
         !! ------------------------------------------------------------------------------------
         kF = (3.0_dp*pi*pi*total_rho(i_grid))**(1.0_dp/3.0_dp)
         r_s = (3.0_dp/(4.0_dp*pi*total_rho(i_grid)))**(1.0_dp/3.0_dp)
         sqrt_r_s = SQRT(r_s)

         gradient_correction = -Z_ab/(36.0_dp*kF*total_rho(i_grid)**2) &
                               *(gradient_rho(i_grid, 1)**2 + gradient_rho(i_grid, 2)**2 + gradient_rho(i_grid, 3)**2)

         LDA_1 = 8.0_dp*pi/3.0_dp*(LDA_A*(1.0_dp + LDA_a1*r_s))
         LDA_2 = 2.0_dp*LDA_A*(LDA_b1*sqrt_r_s + LDA_b2*r_s + LDA_b3*r_s*sqrt_r_s + LDA_b4*r_s*r_s)
         !! ---------------------------------------------------------------
         !! This is the q value defined in equations 11 and 12 of DION
         !! ---------------------------------------------------------------
         q = kF + LDA_1*LOG(1.0_dp + 1.0_dp/LDA_2) + gradient_correction
         !! ---------------------------------------------------------------
         !! Here, we calculate q0 by saturating q according to equation 5 of SOLER.  Also, we find
         !! the derivative dq0_dq needed for the derivatives dq0_drho and dq0_dgradrh0 discussed below.
         !! ---------------------------------------------------------------------------------------
         q__q_cut = q/q_cut
         CALL calculate_exponent_derivative(m_cut, q__q_cut, exponent, dq0_dq)
         q0(i_grid) = q_cut*(1.0_dp - EXP(-exponent))
         dq0_dq = dq0_dq*EXP(-exponent)
         !! ---------------------------------------------------------------------------------------
         !! This is to handle a case with q0 too small.  We simply set it to the smallest q value in
         !! out q_mesh.  Hopefully this doesn't get used often (ever)
         !! ---------------------------------------------------------------------------------------
         IF (q0(i_grid) < q_min) THEN
            q0(i_grid) = q_min
         END IF
         !! ---------------------------------------------------------------------------------------
         !! Here we find derivatives.  These are actually the density times the derivative of q0 with respect
         !! to rho and gradient_rho.  The density factor comes in since we are really differentiating
         !! theta = (rho)*P(q0) with respect to density (or its gradient) which will be
         !! dtheta_drho = P(q0) + dP_dq0 * [rho * dq0_dq * dq_drho]   and
         !! dtheta_dgradient_rho =  dP_dq0  * [rho * dq0_dq * dq_dgradient_rho]
         !! The parts in square brackets are what is calculated here.  The dP_dq0 term will be interpolated
         !! later.  There should actually be a factor of the magnitude of the gradient in the gradient_rho derivative
         !! but that cancels out when we differentiate the magnitude of the gradient with respect to a particular
         !! component.
         !! ------------------------------------------------------------------------------------------------

         dq0_drho(i_grid) = dq0_dq*(kF/3.0_dp - 7.0_dp/3.0_dp*gradient_correction &
                                    - 8.0_dp*pi/9.0_dp*LDA_A*LDA_a1*r_s*LOG(1.0_dp + 1.0_dp/LDA_2) &
                                    + LDA_1/(LDA_2*(1.0_dp + LDA_2)) &
                                    *(2.0_dp*LDA_A*(LDA_b1/6.0_dp*sqrt_r_s + LDA_b2/3.0_dp*r_s + LDA_b3/2.0_dp*r_s*sqrt_r_s &
                                                    + 2.0_dp*LDA_b4/3.0_dp*r_s**2)))

         dq0_dgradrho(i_grid) = total_rho(i_grid)*dq0_dq*2.0_dp*(-Z_ab)/(36.0_dp*kF*total_rho(i_grid)**2)

      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE get_q0_on_grid_vdw

! **************************************************************************************************
!> \brief ...
!> \param total_rho ...
!> \param gradient_rho ...
!> \param q0 ...
!> \param dq0_drho ...
!> \param dq0_dgradrho ...
!> \param dispersion_env ...
! **************************************************************************************************
   SUBROUTINE get_q0_on_grid_rvv10(total_rho, gradient_rho, q0, dq0_drho, dq0_dgradrho, dispersion_env)
      !!
      !! more specifically it calculates the following
      !!
      !!     q0(ir) = q0 as defined above
      !!     dq0_drho(ir) = total_rho * d q0 /d rho
      !!     dq0_dgradrho = total_rho / |gradient_rho| * d q0 / d |gradient_rho|
      !!
      REAL(dp), INTENT(IN)                               :: total_rho(:), gradient_rho(:, :)
      REAL(dp), INTENT(OUT)                              :: q0(:), dq0_drho(:), dq0_dgradrho(:)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER, PARAMETER                                 :: m_cut = 12

      INTEGER                                            :: i_grid
      REAL(dp)                                           :: b_value, C_value, dk_dn, dq0_dq, dw0_dn, &
                                                            exponent, gmod2, k, mod_grad, q, &
                                                            q__q_cut, q_cut, q_min, w0, wg2, wp2

      q_cut = dispersion_env%q_cut
      q_min = dispersion_env%q_min
      b_value = dispersion_env%b_value
      C_value = dispersion_env%c_value

!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(total_rho, gradient_rho, q0, dq0_drho, dq0_dgradrho, q_cut, q_min, b_value, C_value) &
!$OMP             PRIVATE(dk_dn, dq0_dq, dw0_dn, exponent, gmod2, k, mod_grad, q, q__q_cut, w0, wg2, wp2)
      DO i_grid = 1, SIZE(total_rho)

         gmod2 = gradient_rho(i_grid, 1)**2 + gradient_rho(i_grid, 2)**2 + gradient_rho(i_grid, 3)**2

         !if (total_rho(i_grid) > epsr .and. gmod2 > epsr) cycle
         IF (total_rho(i_grid) > epsr) THEN

            !! Calculate some intermediate values needed to find q
            !! ------------------------------------------------------------------------------------
            mod_grad = SQRT(gmod2)

            wp2 = 16.0_dp*pi*total_rho(i_grid)
            wg2 = 4_dp*C_value*(mod_grad/total_rho(i_grid))**4

            k = b_value*3.0_dp*pi*((total_rho(i_grid)/(9.0_dp*pi))**(1.0_dp/6.0_dp))
            w0 = SQRT(wg2 + wp2/3.0_dp)

            q = w0/k

            !! Here, we calculate q0 by saturating q according
            !! ---------------------------------------------------------------------------------------
            q__q_cut = q/q_cut
            CALL calculate_exponent_derivative(m_cut, q__q_cut, exponent, dq0_dq)
            q0(i_grid) = q_cut*(1.0_dp - EXP(-exponent))
            dq0_dq = dq0_dq*EXP(-exponent)

            !! ---------------------------------------------------------------------------------------
            IF (q0(i_grid) < q_min) THEN
               q0(i_grid) = q_min
            END IF

            !!---------------------------------Final values---------------------------------
            dw0_dn = 1.0_dp/(2.0_dp*w0)*(16.0_dp/3.0_dp*pi - 4.0_dp*wg2/total_rho(i_grid))
            dk_dn = k/(6.0_dp*total_rho(i_grid))

            dq0_drho(i_grid) = dq0_dq*1.0_dp/(k**2.0)*(dw0_dn*k - dk_dn*w0)
            IF (gmod2 > 0.0_dp) THEN
               dq0_dgradrho(i_grid) = dq0_dq*1.0_dp/(2.0_dp*k*w0)*4.0_dp*wg2/gmod2
            ELSE
               dq0_dgradrho(i_grid) = 0.0_dp
            END IF
         ELSE
            q0(i_grid) = q_cut
            dq0_drho(i_grid) = 0.0_dp
            dq0_dgradrho(i_grid) = 0.0_dp
         END IF

      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE get_q0_on_grid_rvv10

! **************************************************************************************************
!> \brief ...
!> \param total_rho ...
!> \param gradient_rho ...
!> \param q0 ...
!> \param dispersion_env ...
! **************************************************************************************************
   SUBROUTINE get_q0_on_grid_eo_vdw(total_rho, gradient_rho, q0, dispersion_env)

      REAL(dp), INTENT(IN)                               :: total_rho(:), gradient_rho(:, :)
      REAL(dp), INTENT(OUT)                              :: q0(:)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER, PARAMETER                                 :: m_cut = 12
      REAL(dp), PARAMETER :: LDA_A = 0.031091_dp, LDA_a1 = 0.2137_dp, LDA_b1 = 7.5957_dp, &
         LDA_b2 = 3.5876_dp, LDA_b3 = 1.6382_dp, LDA_b4 = 0.49294_dp

      INTEGER                                            :: i_grid
      REAL(dp)                                           :: exponent, gradient_correction, kF, &
                                                            LDA_1, LDA_2, q, q__q_cut, q_cut, &
                                                            q_min, r_s, sqrt_r_s, Z_ab

      q_cut = dispersion_env%q_cut
      q_min = dispersion_env%q_min
      SELECT CASE (dispersion_env%nl_type)
      CASE DEFAULT
         CPABORT("Unknown vdW-DF functional")
      CASE (vdw_nl_DRSLL)
         Z_ab = -0.8491_dp
      CASE (vdw_nl_LMKLL)
         Z_ab = -1.887_dp
      END SELECT

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(total_rho, gradient_rho, q0, q_cut, q_min, Z_ab) &
!$OMP             PRIVATE(exponent, gradient_correction, kF, LDA_1, LDA_2, q, q__q_cut, r_s, sqrt_r_s)
      DO i_grid = 1, SIZE(total_rho)
         !! This prevents numerical problems.  If the charge density is negative (an
         !! unphysical situation), we simply treat it as very small.  In that case,
         !! q0 will be very large and will be saturated.  For a saturated q0 the derivative
         !! dq0_dq will be 0 so we set q0 = q_cut and dq0_drho = dq0_dgradrho = 0 and go on
         !! to the next point.
         !! ------------------------------------------------------------------------------------
         IF (total_rho(i_grid) < epsr) THEN
            q0(i_grid) = q_cut
            CYCLE
         END IF
         !! ------------------------------------------------------------------------------------
         !! Calculate some intermediate values needed to find q
         !! ------------------------------------------------------------------------------------
         kF = (3.0_dp*pi*pi*total_rho(i_grid))**(1.0_dp/3.0_dp)
         r_s = (3.0_dp/(4.0_dp*pi*total_rho(i_grid)))**(1.0_dp/3.0_dp)
         sqrt_r_s = SQRT(r_s)

         gradient_correction = -Z_ab/(36.0_dp*kF*total_rho(i_grid)**2) &
                               *(gradient_rho(i_grid, 1)**2 + gradient_rho(i_grid, 2)**2 + gradient_rho(i_grid, 3)**2)

         LDA_1 = 8.0_dp*pi/3.0_dp*(LDA_A*(1.0_dp + LDA_a1*r_s))
         LDA_2 = 2.0_dp*LDA_A*(LDA_b1*sqrt_r_s + LDA_b2*r_s + LDA_b3*r_s*sqrt_r_s + LDA_b4*r_s*r_s)
         !! ------------------------------------------------------------------------------------
         !! This is the q value defined in equations 11 and 12 of DION
         !! ---------------------------------------------------------------
         q = kF + LDA_1*LOG(1.0_dp + 1.0_dp/LDA_2) + gradient_correction

         !! ---------------------------------------------------------------
         !! Here, we calculate q0 by saturating q according to equation 5 of SOLER.  Also, we find
         !! the derivative dq0_dq needed for the derivatives dq0_drho and dq0_dgradrh0 discussed below.
         !! ---------------------------------------------------------------------------------------
         q__q_cut = q/q_cut
         CALL calculate_exponent(m_cut, q__q_cut, exponent)
         q0(i_grid) = q_cut*(1.0_dp - EXP(-exponent))

         !! ---------------------------------------------------------------------------------------
         !! This is to handle a case with q0 too small.  We simply set it to the smallest q value in
         !! out q_mesh.  Hopefully this doesn't get used often (ever)
         !! ---------------------------------------------------------------------------------------
         IF (q0(i_grid) < q_min) THEN
            q0(i_grid) = q_min
         END IF
      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE get_q0_on_grid_eo_vdw

! **************************************************************************************************
!> \brief ...
!> \param total_rho ...
!> \param gradient_rho ...
!> \param q0 ...
!> \param dispersion_env ...
! **************************************************************************************************
   SUBROUTINE get_q0_on_grid_eo_rvv10(total_rho, gradient_rho, q0, dispersion_env)

      REAL(dp), INTENT(IN)                               :: total_rho(:), gradient_rho(:, :)
      REAL(dp), INTENT(OUT)                              :: q0(:)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER, PARAMETER                                 :: m_cut = 12

      INTEGER                                            :: i_grid
      REAL(dp)                                           :: b_value, C_value, exponent, gmod2, k, q, &
                                                            q__q_cut, q_cut, q_min, w0, wg2, wp2

      q_cut = dispersion_env%q_cut
      q_min = dispersion_env%q_min
      b_value = dispersion_env%b_value
      C_value = dispersion_env%c_value

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(total_rho, gradient_rho, q0, q_cut, q_min, b_value, C_value) &
!$OMP             PRIVATE(exponent, gmod2, k, q, q__q_cut, w0, wg2, wp2)
      DO i_grid = 1, SIZE(total_rho)

         gmod2 = gradient_rho(i_grid, 1)**2 + gradient_rho(i_grid, 2)**2 + gradient_rho(i_grid, 3)**2

         !if (total_rho(i_grid) > epsr .and. gmod2 > epsr) cycle
         IF (total_rho(i_grid) > epsr) THEN

            !! Calculate some intermediate values needed to find q
            !! ------------------------------------------------------------------------------------
            wp2 = 16.0_dp*pi*total_rho(i_grid)
            wg2 = 4_dp*C_value*(gmod2*gmod2)/(total_rho(i_grid)**4)

            k = b_value*3.0_dp*pi*((total_rho(i_grid)/(9.0_dp*pi))**(1.0_dp/6.0_dp))
            w0 = SQRT(wg2 + wp2/3.0_dp)

            q = w0/k

            !! Here, we calculate q0 by saturating q according
            !! ---------------------------------------------------------------------------------------
            q__q_cut = q/q_cut
            CALL calculate_exponent(m_cut, q__q_cut, exponent)
            q0(i_grid) = q_cut*(1.0_dp - EXP(-exponent))

            IF (q0(i_grid) < q_min) THEN
               q0(i_grid) = q_min
            END IF

         ELSE
            q0(i_grid) = q_cut
         END IF

      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE get_q0_on_grid_eo_rvv10

! **************************************************************************************************
!> \brief This routine is modeled after an algorithm from "Numerical Recipes in C" by Cambridge University
!> press, page 97.  It was adapted for Fortran, of course and for the problem at hand, in that it finds
!> the bin a particular x value is in and then loops over all the P_i functions so we only have to find
!> the bin once.
!> \param x ...
!> \param d2y_dx2 ...
!> \param evaluation_points ...
!> \param values ...
!> \par History
!>     OpenMP added: Aug 2016  MTucker
! **************************************************************************************************
   SUBROUTINE spline_interpolation(x, d2y_dx2, evaluation_points, values)
      REAL(dp), INTENT(in)                               :: x(:), d2y_dx2(:, :), evaluation_points(:)
      REAL(dp), INTENT(out)                              :: values(:, :)

      INTEGER                                            :: i_grid, index, lower_bound, &
                                                            Ngrid_points, Nx, P_i, upper_bound
      REAL(dp)                                           :: a, b, c, const, d, dx
      REAL(dp), ALLOCATABLE                              :: y(:)

      Nx = SIZE(x)
      Ngrid_points = SIZE(evaluation_points)

!$OMP PARALLEL DEFAULT( NONE )                                         &
!$OMP           SHARED( x, d2y_dx2, evaluation_points, values          &
!$OMP                 , Nx, Ngrid_points                               &
!$OMP                 )                                                &
!$OMP          PRIVATE( y, lower_bound, upper_bound, index             &
!$OMP                 , dx, const, A, b, c, d, P_i                     &
!$OMP                 )

      ALLOCATE (y(Nx))

!$OMP DO
      DO i_grid = 1, Ngrid_points
         lower_bound = 1
         upper_bound = Nx
         DO WHILE ((upper_bound - lower_bound) > 1)
            index = (upper_bound + lower_bound)/2
            IF (evaluation_points(i_grid) > x(index)) THEN
               lower_bound = index
            ELSE
               upper_bound = index
            END IF
         END DO

         dx = x(upper_bound) - x(lower_bound)
         const = dx*dx/6.0_dp

         a = (x(upper_bound) - evaluation_points(i_grid))/dx
         b = (evaluation_points(i_grid) - x(lower_bound))/dx
         c = (a**3 - a)*const
         d = (b**3 - b)*const

         DO P_i = 1, Nx
            y = 0
            y(P_i) = 1
            values(i_grid, P_i) = a*y(lower_bound) + b*y(upper_bound) &
                                  + (c*d2y_dx2(P_i, lower_bound) + d*d2y_dx2(P_i, upper_bound))
         END DO
      END DO
!$OMP END DO

      DEALLOCATE (y)
!$OMP END PARALLEL
   END SUBROUTINE spline_interpolation

! **************************************************************************************************
!> \brief Cache the lower spline interval index for each real-space grid point, with the
!>        convention of spline_interpolation: x(lower) < q0 <= x(lower + 1).
!> \param x Spline knots
!> \param q0 Values to interpolate
!> \param lower Lower index of each interval
! **************************************************************************************************
   SUBROUTINE spline_intervals(x, q0, lower)
      REAL(dp), INTENT(IN)                               :: x(:), q0(:)
      INTEGER(int_4), INTENT(OUT)                        :: lower(:)

      INTEGER                                            :: hi, i, lo, mid, nx

      nx = SIZE(x)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(x, q0, lower, nx) PRIVATE(hi, lo, mid)
      DO i = 1, SIZE(q0)
         lo = 1
         hi = nx
         DO WHILE (hi - lo > 1)
            mid = (hi + lo)/2
            IF (q0(i) > x(mid)) THEN
               lo = mid
            ELSE
               hi = mid
            END IF
         END DO
         lower(i) = lo
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE spline_intervals

! **************************************************************************************************
!> \brief Turn the intervals of spline_intervals into the convention of get_potential,
!>        x(lower) <= q0 < x(lower + 1), which is what its bisection gives: the two differ
!>        only for q0 at an interior knot (one interval to the right) and for NaN (last interval).
!> \param x Spline knots
!> \param q0 Values to interpolate
!> \param lower Lower interval index from spline_intervals on entry, for get_potential on exit
! **************************************************************************************************
   SUBROUTINE spline_intervals_backward(x, q0, lower)
      REAL(dp), INTENT(IN)                               :: x(:), q0(:)
      INTEGER(int_4), INTENT(INOUT)                      :: lower(:)

      INTEGER                                            :: i, lo, nx

      nx = SIZE(x)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(x, q0, lower, nx) PRIVATE(lo)
      DO i = 1, SIZE(q0)
         IF (IEEE_IS_NAN(q0(i))) THEN
            lower(i) = INT(nx - 1, KIND=int_4)
         ELSE
            lo = lower(i)
            ! q0 <= x(lo + 1) holds here unless lo == nx - 1, so >= means q0 is that knot
            IF (lo < nx - 1) THEN
               IF (q0(i) >= x(lo + 1)) lower(i) = INT(lo + 1, KIND=int_4)
            END IF
         END IF
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE spline_intervals_backward

! **************************************************************************************************
!> \brief Int8 forward spline intervals with vacuum sentinel: -1 where q0 is saturated at the last
!>        knot in the last interval, whose theta is exactly 0 or 1 times rho (any rho is kept).
!> \param x Spline knots, at most 128
!> \param q0 Values to interpolate
!> \param lower Forward lower interval index from spline_intervals
!> \param bin8 Lower interval index, or -1
! **************************************************************************************************
   SUBROUTINE spline_bins8_forward(x, q0, lower, bin8)
      REAL(dp), INTENT(IN)                               :: x(:), q0(:)
      INTEGER(int_4), INTENT(IN)                         :: lower(:)
      INTEGER(KIND=C_INT8_T), INTENT(OUT)                :: bin8(:)

      INTEGER                                            :: i, nx
      REAL(dp)                                           :: x_end

      nx = SIZE(x)
      CPASSERT(nx <= 128)
      x_end = x(nx)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(q0, lower, bin8, nx, x_end)
      DO i = 1, SIZE(q0)
         IF (q0(i) == x_end .AND. lower(i) == nx - 1) THEN
            bin8(i) = -1_C_INT8_T
         ELSE
            bin8(i) = INT(lower(i), KIND=C_INT8_T)
         END IF
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE spline_bins8_forward

! **************************************************************************************************
!> \brief Int8 backward spline intervals with vacuum sentinel: -1 where q0 is saturated at the last
!>        knot in the last interval with zero q0 derivatives, i.e. where only the last channel
!>        adds u to the potential and h_prefactor is unchanged.
!> \param x Spline knots, at most 128
!> \param q0 Values to interpolate
!> \param dq0_drho Density derivative of q0
!> \param dq0_dgradrho Density-gradient derivative of q0
!> \param lower Backward lower interval index from spline_intervals_backward
!> \param bin8 Lower interval index, or -1
! **************************************************************************************************
   SUBROUTINE spline_bins8_backward(x, q0, dq0_drho, dq0_dgradrho, lower, bin8)
      REAL(dp), INTENT(IN)                               :: x(:), q0(:), dq0_drho(:), dq0_dgradrho(:)
      INTEGER(int_4), INTENT(IN)                         :: lower(:)
      INTEGER(KIND=C_INT8_T), INTENT(OUT)                :: bin8(:)

      INTEGER                                            :: i, nx
      REAL(dp)                                           :: x_end

      nx = SIZE(x)
      CPASSERT(nx <= 128)
      x_end = x(nx)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(q0, dq0_drho, dq0_dgradrho, lower, bin8, nx, x_end)
      DO i = 1, SIZE(q0)
         IF (q0(i) == x_end .AND. lower(i) == nx - 1 .AND. &
             dq0_drho(i) == 0.0_dp .AND. dq0_dgradrho(i) == 0.0_dp) THEN
            bin8(i) = -1_C_INT8_T
         ELSE
            bin8(i) = INT(lower(i), KIND=C_INT8_T)
         END IF
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE spline_bins8_backward

! **************************************************************************************************
!> \brief Build one real-space DRSLL/LMKLL theta channel directly in the FFT buffer.
!> \param x Spline knots
!> \param d2y_dx2 Second derivatives of the spline basis
!> \param q0 Values to interpolate
!> \param rho Total density
!> \param lower Lower index of each forward interval
!> \param channel Spline basis function index
!> \param theta Theta channel
! **************************************************************************************************
   SUBROUTINE spline_theta_channel(x, d2y_dx2, q0, rho, lower, channel, theta)
      REAL(dp), INTENT(IN)                               :: x(:), d2y_dx2(:, :), q0(:), rho(:)
      INTEGER(int_4), INTENT(IN)                         :: lower(:)
      INTEGER, INTENT(IN)                                :: channel
      REAL(dp), INTENT(OUT)                              :: theta(:)

      INTEGER                                            :: hi, i, lo, nx
      REAL(dp)                                           :: a, b, c, const, d, dx, value, x_end, &
                                                            y_hi, y_lo
      REAL(dp), DIMENSION(SIZE(x)-1)                     :: dx2_6, dx_lo

      nx = SIZE(x)
      x_end = x(nx)
      ! interval widths and the factor dx*dx/6 of each interval
      DO lo = 1, nx - 1
         dx_lo(lo) = x(lo + 1) - x(lo)
         dx2_6(lo) = dx_lo(lo)*dx_lo(lo)/6.0_dp
      END DO
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(x, d2y_dx2, q0, rho, lower, channel, theta, nx, x_end, dx_lo, dx2_6) &
!$OMP             PRIVATE(hi, lo, A, b, c, const, d, dx, value, y_hi, y_lo)
      DO i = 1, SIZE(q0)
         lo = lower(i)
         ! saturated q0 at the last knot: a = 0, b = 1, c = d = 0, so the spline is exactly 0 or 1
         IF (q0(i) == x_end .AND. lo == nx - 1) THEN
            value = MERGE(1.0_dp, 0.0_dp, channel == nx)
            theta(i) = value*rho(i)
            CYCLE
         END IF
         hi = lo + 1
         dx = dx_lo(lo)
         const = dx2_6(lo)
         a = (x(hi) - q0(i))/dx
         b = (q0(i) - x(lo))/dx
         c = (a**3 - a)*const
         d = (b**3 - b)*const
         y_lo = MERGE(1.0_dp, 0.0_dp, channel == lo)
         y_hi = MERGE(1.0_dp, 0.0_dp, channel == hi)
         value = a*y_lo + b*y_hi + (c*d2y_dx2(channel, lo) + d*d2y_dx2(channel, hi))
         theta(i) = value*rho(i)
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE spline_theta_channel

! **************************************************************************************************
!> \brief Accumulate one inverse-transformed DRSLL/LMKLL channel in ascending channel order.
!> \param x Spline knots
!> \param d2y_dx2 Second derivatives of the spline basis
!> \param q0 Values to interpolate
!> \param dq0_drho Density derivative of q0
!> \param dq0_dgradrho Density-gradient derivative of q0
!> \param lower Lower index of each backward interval
!> \param channel Spline basis function index
!> \param u_vdw Inverse-transformed theta channel
!> \param potential Accumulated potential
!> \param h_prefactor Accumulated gradient prefactor
! **************************************************************************************************
   SUBROUTINE accumulate_vdw_potential(x, d2y_dx2, q0, dq0_drho, dq0_dgradrho, lower, channel, &
                                       u_vdw, potential, h_prefactor)
      REAL(dp), INTENT(IN)                               :: x(:), d2y_dx2(:, :), q0(:), dq0_drho(:), &
                                                            dq0_dgradrho(:)
      INTEGER(int_4), INTENT(IN)                         :: lower(:)
      INTEGER, INTENT(IN)                                :: channel
      REAL(dp), INTENT(IN)                               :: u_vdw(:)
      REAL(dp), INTENT(INOUT)                            :: potential(:), h_prefactor(:)

      INTEGER                                            :: hi, i, lo, nqs
      REAL(dp)                                           :: a, b, c, d, dP_dq0, dq, dq_6, e, f, P, &
                                                            prefactor, y_hi, y_lo
      REAL(dp), DIMENSION(SIZE(x)-1)                     :: dq_6_lo, dq_lo

      nqs = SIZE(x)
      ! interval widths and their sixths
      DO lo = 1, nqs - 1
         dq_lo(lo) = x(lo + 1) - x(lo)
         dq_6_lo(lo) = dq_lo(lo)/6.0_dp
      END DO
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             SHARED(x, d2y_dx2, q0, dq0_drho, dq0_dgradrho, lower, channel, u_vdw, potential, h_prefactor, nqs) &
!$OMP             SHARED(dq_lo, dq_6_lo) &
!$OMP             PRIVATE(hi, lo, A, b, c, d, dP_dq0, dq, dq_6, e, f, P, prefactor, y_hi, y_lo)
      DO i = 1, SIZE(q0)
         lo = lower(i)
         ! saturated q0 at the last knot with zero q0 derivatives: P is exactly 0 or 1, dP_dq0 drops
         ! out of the potential, and h_prefactor is skipped at q0 == x(nqs) below anyway
         IF (q0(i) == x(nqs) .AND. lo == nqs - 1) THEN
            IF (dq0_drho(i) == 0.0_dp .AND. dq0_dgradrho(i) == 0.0_dp) THEN
               IF (channel == nqs) potential(i) = potential(i) + u_vdw(i)
               CYCLE
            END IF
         END IF
         hi = lo + 1
         dq = dq_lo(lo)
         dq_6 = dq_6_lo(lo)
         a = (x(hi) - q0(i))/dq
         b = (q0(i) - x(lo))/dq
         c = (a**3 - a)*dq*dq_6
         d = (b**3 - b)*dq*dq_6
         e = (3.0_dp*a**2 - 1.0_dp)*dq_6
         f = (3.0_dp*b**2 - 1.0_dp)*dq_6
         y_lo = MERGE(1.0_dp, 0.0_dp, channel == lo)
         y_hi = MERGE(1.0_dp, 0.0_dp, channel == hi)
         dP_dq0 = (y_hi - y_lo)/dq - e*d2y_dx2(channel, lo) + f*d2y_dx2(channel, hi)
         P = a*y_lo + b*y_hi + c*d2y_dx2(channel, lo) + d*d2y_dx2(channel, hi)
         potential(i) = potential(i) + u_vdw(i)*(P + dP_dq0*dq0_drho(i))
         prefactor = u_vdw(i)*dP_dq0*dq0_dgradrho(i)
         IF (q0(i) /= x(nqs)) THEN
            h_prefactor(i) = h_prefactor(i) + prefactor
         END IF
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE accumulate_vdw_potential

! **************************************************************************************************
!> \brief This routine is modeled after an algorithm from "Numerical Recipes in C" by Cambridge
!> University Press, pages 96-97.  It was adapted for Fortran and for the problem at hand.
!> \param x ...
!> \param d2y_dx2 ...
!> \par History
!>     OpenMP added: Aug 2016  MTucker
! **************************************************************************************************
   SUBROUTINE initialize_spline_interpolation(x, d2y_dx2)

      REAL(dp), INTENT(in)                               :: x(:)
      REAL(dp), INTENT(inout)                            :: d2y_dx2(:, :)

      INTEGER                                            :: index, Nx, P_i
      REAL(dp)                                           :: temp1, temp2
      REAL(dp), ALLOCATABLE                              :: temp_array(:), y(:)

      Nx = SIZE(x)

!$OMP PARALLEL DEFAULT( NONE )                  &
!$OMP           SHARED( x, d2y_dx2, Nx )        &
!$OMP          PRIVATE( temp_array, y           &
!$OMP                 , index, temp1, temp2     &
!$OMP                 )

      ALLOCATE (temp_array(Nx), y(Nx))

!$OMP DO
      DO P_i = 1, Nx
         !! In the Soler method, the polynomials that are interpolated are Kronecker delta functions
         !! at a particular q point.  So, we set all y values to 0 except the one corresponding to
         !! the particular function P_i.
         !! ----------------------------------------------------------------------------------------
         y = 0.0_dp
         y(P_i) = 1.0_dp
         !! ----------------------------------------------------------------------------------------

         d2y_dx2(P_i, 1) = 0.0_dp
         temp_array(1) = 0.0_dp
         DO index = 2, Nx - 1
            temp1 = (x(index) - x(index - 1))/(x(index + 1) - x(index - 1))
            temp2 = temp1*d2y_dx2(P_i, index - 1) + 2.0_dp
            d2y_dx2(P_i, index) = (temp1 - 1.0_dp)/temp2
            temp_array(index) = (y(index + 1) - y(index))/(x(index + 1) - x(index)) &
                                - (y(index) - y(index - 1))/(x(index) - x(index - 1))
            temp_array(index) = (6.0_dp*temp_array(index)/(x(index + 1) - x(index - 1)) &
                                 - temp1*temp_array(index - 1))/temp2
         END DO
         d2y_dx2(P_i, Nx) = 0.0_dp
         DO index = Nx - 1, 1, -1
            d2y_dx2(P_i, index) = d2y_dx2(P_i, index)*d2y_dx2(P_i, index + 1) + temp_array(index)
         END DO
      END DO
!$OMP END DO

      DEALLOCATE (temp_array, y)
!$OMP END PARALLEL

   END SUBROUTINE initialize_spline_interpolation

   ! **************************************************************************************************
   !! This routine is modeled after an algorithm from "Numerical Recipes in C" by Cambridge
   !! University Press, page 97.  Adapted for Fortran and the problem at hand.  This function is used to
   !! find the Phi_alpha_beta needed for equations 8 and 11 of SOLER.
! **************************************************************************************************
!> \brief ...
!> \param k ...
!> \param kernel_of_k ...
!> \param dispersion_env ...
!> \par History
!>     Optimised when adding OpenMP to vdw_energy (which calls this routine): Aug 2016 MTucker
! **************************************************************************************************
   SUBROUTINE interpolate_kernel(k, kernel_of_k, dispersion_env)
      REAL(dp), INTENT(in)                               :: k
      REAL(dp), CONTIGUOUS, INTENT(out)                  :: kernel_of_k(:, :)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER                                            :: k_i, nqs, Nr_points, q1_i, q2_i
      REAL(dp)                                           :: A, B, C, const, D, dk, r_max
      REAL(dp), CONTIGUOUS, DIMENSION(:, :, :), POINTER  :: d2phi_dk2, kernel

      nqs = dispersion_env%Nqs
      CPASSERT(SIZE(kernel_of_k, 1) == nqs .AND. SIZE(kernel_of_k, 2) == nqs)
      Nr_points = dispersion_env%nr_points
      r_max = dispersion_env%r_max
      dk = dispersion_env%dk
      kernel => dispersion_env%kernel
      d2phi_dk2 => dispersion_env%d2phi_dk2

      !! Check to make sure that the kernel table we have is capable of dealing with this
      !! value of k.  If k is larger than Nr_points*2*pi/r_max then we can't perform the
      !! interpolation.  In that case, a kernel file should be generated with a larger number
      !! of radial points.
      !! -------------------------------------------------------------------------------------
      CPASSERT(k < Nr_points*dk)
      !! -------------------------------------------------------------------------------------
      !! This integer division figures out which bin k is in since the kernel
      !! is set on a uniform grid. Clamp to Nr_points - 1 in case k < Nr_points*dk
      !! rounds k/dk up to Nr_points in floating point.
      k_i = MIN(MAX(INT(k/dk), 0), Nr_points - 1)

      !! Test to see if we are trying to interpolate a k that is one of the actual
      !! function points we have.  The value is just the value of the function in that
      !! case.
      !! ----------------------------------------------------------------------------------------
      IF (MOD(k, dk) == 0) THEN
         DO q1_i = 1, dispersion_env%Nqs
            DO q2_i = 1, q1_i
               kernel_of_k(q2_i, q1_i) = kernel(q2_i, q1_i, k_i)
               kernel_of_k(q1_i, q2_i) = kernel(q1_i, q2_i, k_i)
            END DO
         END DO
         RETURN
      END IF
      !! ----------------------------------------------------------------------------------------
      !! If we are not on a function point then we carry out the interpolation
      !! ----------------------------------------------------------------------------------------
      const = dk*dk/6.0_dp
      A = (dk*(k_i + 1.0_dp) - k)/dk
      B = (k - dk*k_i)/dk
      C = (A**3 - A)*const
      D = (B**3 - B)*const
      ! kernel_of_k = A*kernel(k_i) + B*kernel(k_i + 1) + (C*d2phi_dk2(k_i) + D*d2phi_dk2(k_i + 1)),
      ! element by element over the full matrix: the tables are stored symmetric, which gives the
      ! upper triangle mirrored to the lower one
      CALL cp2k_vdw_interp_kernel(INT(nqs*nqs, KIND=C_INT), A, B, C, D, kernel(:, :, k_i), &
                                  kernel(:, :, k_i + 1), d2phi_dk2(:, :, k_i), &
                                  d2phi_dk2(:, :, k_i + 1), kernel_of_k)

   END SUBROUTINE interpolate_kernel

! **************************************************************************************************
!> \brief ...
!> \param k ...
!> \param dkernel_of_dk ...
!> \param dispersion_env ...
!> \par History
!>     Optimised when adding OpenMP to vdw_energy (which calls this routine): Aug 2016 MTucker
! **************************************************************************************************
   SUBROUTINE interpolate_dkernel_dk(k, dkernel_of_dk, dispersion_env)
      REAL(dp), INTENT(in)                               :: k
      REAL(dp), INTENT(out)                              :: dkernel_of_dk(:, :)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env

      INTEGER                                            :: k_i, Nr_points, q1_i, q2_i
      REAL(dp)                                           :: A, B, dAdk, dBdk, dCdk, dDdk, dk, dk_6
      REAL(dp), DIMENSION(:, :, :), POINTER              :: d2phi_dk2, kernel

      Nr_points = dispersion_env%nr_points
      dk = dispersion_env%dk
      kernel => dispersion_env%kernel
      d2phi_dk2 => dispersion_env%d2phi_dk2
      dk_6 = dk/6.0_dp

      CPASSERT(k < Nr_points*dk)

      k_i = MIN(MAX(INT(k/dk), 0), Nr_points - 1)

      A = (dk*(k_i + 1.0_dp) - k)/dk
      B = (k - dk*k_i)/dk
      dAdk = -1.0_dp/dk
      dBdk = 1.0_dp/dk
      dCdk = -(3*A**2 - 1.0_dp)*dk_6
      dDdk = (3*B**2 - 1.0_dp)*dk_6
      DO q1_i = 1, dispersion_env%Nqs
         DO q2_i = 1, q1_i
            dkernel_of_dk(q2_i, q1_i) = dAdk*kernel(q2_i, q1_i, k_i) + dBdk*kernel(q2_i, q1_i, k_i + 1) &
                                        + dCdk*d2phi_dk2(q2_i, q1_i, k_i) + dDdk*d2phi_dk2(q2_i, q1_i, k_i + 1)
            dkernel_of_dk(q1_i, q2_i) = dkernel_of_dk(q2_i, q1_i)
         END DO
      END DO

   END SUBROUTINE interpolate_dkernel_dk

! **************************************************************************************************
!> \brief Ensure persistent reusable workspace and 3-dir ray-tiled C2C FFTW3 plan for Hybrid B=2/1.
!> \param plan cached R2C plan container
!> \param dispersion_env dispersion environment
!> \param batch_cfg channel batch size (2 = Hybrid K=2 + 3-dir div_hpot, 1 = B=1 fallback)
!> \param energy_only whether potential-only slabs can be skipped
!> \param need_thetas whether to ensure ws_thetas_h is currently allocated
! **************************************************************************************************
   SUBROUTINE vdw_r2c_ws_ensure(plan, dispersion_env, batch_cfg, energy_only, need_thetas, &
                                use_q0_bin)
      TYPE(vdw_r2c_plan_type), INTENT(INOUT)             :: plan
      TYPE(qs_dispersion_type), INTENT(IN)               :: dispersion_env
      INTEGER, INTENT(IN)                                :: batch_cfg
      LOGICAL, INTENT(IN)                                :: energy_only, need_thetas, use_q0_bin

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_ws_ensure'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: ta, tb
      INTEGER                                            :: bmax, handle, nqs, nx, nx_loc, ny, nz, &
                                                            nz_h, req_rr, req_sbuf, tid
      LOGICAL                                            :: need_pbuf_rebuild

      CALL timeset(routineN, handle)

      nx = plan%nx
      nx_loc = plan%nx_loc
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      nqs = dispersion_env%nqs
      bmax = MAX(1, batch_cfg)

      ! 1. Persistent real-space slabs (ws_slab_a shared disjointly between rho_t and potential_t)
      IF (.NOT. ALLOCATED(plan%ws_slab_a)) THEN
         ALLOCATE (plan%ws_slab_a(nz, ny, nx_loc))
         ALLOCATE (plan%ws_drho_t(nz, ny, nx_loc, 3))
         ALLOCATE (plan%ws_q0_t(nz, ny, nx_loc))
      END IF
      IF ((.NOT. use_q0_bin) .AND. (.NOT. ALLOCATED(plan%ws_spline_bin_t))) THEN
         ALLOCATE (plan%ws_spline_bin_t(nz, ny, nx_loc))
      END IF
      IF (batch_cfg >= 2 .AND. nqs <= 128 .AND. (.NOT. ALLOCATED(plan%ws_spline_bin8_t))) THEN
         ALLOCATE (plan%ws_spline_bin8_t(nz, ny, nx_loc))
      END IF
      IF (use_q0_bin .AND. (.NOT. energy_only) .AND. (.NOT. ALLOCATED(plan%ws_spline_bin8_bw_t))) THEN
         ALLOCATE (plan%ws_spline_bin8_bw_t(nz, ny, nx_loc))
      END IF
      IF (.NOT. energy_only .AND. .NOT. ALLOCATED(plan%ws_dq0_drho_t)) THEN
         ALLOCATE (plan%ws_dq0_drho_t(nz, ny, nx_loc))
         ALLOCATE (plan%ws_dq0_dgradrho_t(nz, ny, nx_loc))
         ALLOCATE (plan%ws_hpot_t(nz, ny, nx_loc))
      END IF

      ! 2. Persistent thread-local 2D plane + L2-hot 3-dir ray-tile scratch buffers
      need_pbuf_rebuild = (.NOT. ALLOCATED(plan%ws_pbuf)) .OR. (plan%ws_batch < bmax)
      IF ((.NOT. need_pbuf_rebuild) .AND. batch_cfg >= 2 .AND. nx_loc > 0) THEN
         IF (.NOT. ASSOCIATED(plan%ws_pbuf(0)%r_pl2)) need_pbuf_rebuild = .TRUE.
      END IF
      IF ((.NOT. need_pbuf_rebuild) .AND. batch_cfg >= 2 .AND. plan%nray_loc > 0) THEN
         IF (.NOT. ASSOCIATED(plan%ws_pbuf(0)%x_tmp_a)) need_pbuf_rebuild = .TRUE.
      END IF
      IF (need_pbuf_rebuild) THEN
         IF (ALLOCATED(plan%ws_pbuf)) THEN
            DO tid = LBOUND(plan%ws_pbuf, 1), UBOUND(plan%ws_pbuf, 1)
               IF (ASSOCIATED(plan%ws_pbuf(tid)%r_pl)) CALL fftw_dealloc(plan%ws_pbuf(tid)%r_pl)
               IF (ASSOCIATED(plan%ws_pbuf(tid)%r_pl2)) CALL fftw_dealloc(plan%ws_pbuf(tid)%r_pl2)
               IF (ASSOCIATED(plan%ws_pbuf(tid)%c_pl)) CALL fftw_dealloc(plan%ws_pbuf(tid)%c_pl)
               IF (ASSOCIATED(plan%ws_pbuf(tid)%x_tmp_a)) CALL fftw_dealloc(plan%ws_pbuf(tid)%x_tmp_a)
               IF (ASSOCIATED(plan%ws_pbuf(tid)%x_tmp_b)) CALL fftw_dealloc(plan%ws_pbuf(tid)%x_tmp_b)
            END DO
            DEALLOCATE (plan%ws_pbuf)
         END IF
         ALLOCATE (plan%ws_pbuf(0:plan%nthreads - 1))
         DO tid = 0, plan%nthreads - 1
            IF (nx_loc > 0) THEN
               CALL fftw_alloc(plan%ws_pbuf(tid)%r_pl, [nz, ny])
               IF (.NOT. ASSOCIATED(plan%ws_pbuf(tid)%r_pl)) &
                  CPABORT("fftw_alloc failed for vdW persistent r_pl buffer")
               IF (batch_cfg >= 2) THEN
                  CALL fftw_alloc(plan%ws_pbuf(tid)%r_pl2, [nz, ny])
                  IF (.NOT. ASSOCIATED(plan%ws_pbuf(tid)%r_pl2)) &
                     CPABORT("fftw_alloc failed for vdW persistent r_pl2 buffer")
               END IF
               CALL fftw_alloc(plan%ws_pbuf(tid)%c_pl, [nz_h, ny])
               IF (.NOT. ASSOCIATED(plan%ws_pbuf(tid)%c_pl)) &
                  CPABORT("fftw_alloc failed for vdW persistent c_pl buffer")
            END IF
            IF (plan%nray_loc > 0 .AND. bmax >= 2) THEN
               CALL fftw_alloc(plan%ws_pbuf(tid)%x_tmp_a, [nx*plan%r_tile*3])
               IF (.NOT. ASSOCIATED(plan%ws_pbuf(tid)%x_tmp_a)) &
                  CPABORT("fftw_alloc failed for vdW persistent x_tmp_a buffer")
               CALL fftw_alloc(plan%ws_pbuf(tid)%x_tmp_b, [nx*plan%r_tile*3])
               IF (.NOT. ASSOCIATED(plan%ws_pbuf(tid)%x_tmp_b)) &
                  CPABORT("fftw_alloc failed for vdW persistent x_tmp_b buffer")
            END IF
         END DO
         plan%ws_batch = bmax
      END IF

      ! 3. Persistent MPI Alltoall buffers (sized for Hybrid K=2/4 and 3-dir div_hpot)
      IF (batch_cfg >= 2) THEN
         req_rr = MAX(1, MAX(MAX(bmax, MAX(plan%k_eff, 1))*plan%send_total, 3*plan%send_total_rt))
         req_sbuf = MAX(1, MAX(MAX(bmax, MAX(plan%k_eff, 1))*plan%recv_total, 3*plan%recv_total_rt))
      ELSE
         req_rr = MAX(1, plan%send_total)
         req_sbuf = MAX(1, plan%recv_total)
      END IF
      IF ((.NOT. ASSOCIATED(plan%ws_rr_h)) .OR. plan%ws_rr_cap < req_rr) THEN
         IF (ASSOCIATED(plan%ws_rr_h)) CALL fftw_dealloc(plan%ws_rr_h)
         CALL fftw_alloc(plan%ws_rr_h, [req_rr])
         IF (.NOT. ASSOCIATED(plan%ws_rr_h)) CPABORT("fftw_alloc failed for vdW ws_rr_h buffer")
         plan%ws_rr_cap = req_rr
      END IF
      IF ((.NOT. ASSOCIATED(plan%ws_sbuf_h)) .OR. plan%ws_sbuf_cap < req_sbuf) THEN
         IF (ASSOCIATED(plan%ws_sbuf_h)) CALL fftw_dealloc(plan%ws_sbuf_h)
         CALL fftw_alloc(plan%ws_sbuf_h, [req_sbuf])
         IF (.NOT. ASSOCIATED(plan%ws_sbuf_h)) &
            CPABORT("fftw_alloc failed for vdW ws_sbuf_h buffer")
         plan%ws_sbuf_cap = req_sbuf
      END IF

      ! 4. Lazily create unit-stride L2-hot C2C FFTW3 plan for 3-dir div_hpot
      IF (batch_cfg >= 2 .AND. plan%nray_loc > 0) THEN
         IF (.NOT. C_ASSOCIATED(plan%plan_x_fw_b3)) THEN
            ta => plan%ws_pbuf(0)%x_tmp_a
            tb => plan%ws_pbuf(0)%x_tmp_b
            ta = z_zero; tb = z_zero
            CALL fftw3_create_plan_1dm_contig(plan%plan_x_fw_b3, nx, 3*plan%r_tile, &
                                              ta, tb, +1, plan%plan_style)
         END IF
      END IF

      ! 5. Half-spectrum G-space channel_outer storage
      IF (need_thetas) THEN
         IF ((.NOT. ASSOCIATED(plan%ws_thetas_h)) .OR. plan%ws_nqs /= nqs) THEN
            IF (ASSOCIATED(plan%ws_thetas_h)) CALL fftw_dealloc(plan%ws_thetas_h)
            CALL fftw_alloc(plan%ws_thetas_h, [nx, plan%nray_alloc, nqs])
            IF (.NOT. ASSOCIATED(plan%ws_thetas_h)) &
               CPABORT("fftw_alloc failed for vdW ws_thetas_h buffer")
         END IF
      END IF

      plan%ws_nqs = nqs
      plan%ws_valid = .TRUE.

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_ws_ensure

! **************************************************************************************************
!> \brief Disjoint-lifetime zero-alloc vdw_r2c_div_hpot reusing dead ws_thetas_h for div_h/tmp_h,
!>        delegating B=1 to vdw_r2c_div_hpot and batching all 3 directions into 1 Alltoallv when B=2.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_div_hpot_opt(plan, grid, hpot_t, drho_t, potential_t, batch_cfg)
      TYPE(vdw_r2c_plan_type), INTENT(INOUT)             :: plan
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: hpot_t
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :, :), &
         INTENT(IN)                                      :: drho_t
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: potential_t
      INTEGER, INTENT(IN)                                :: batch_cfg

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_div_hpot'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat, ta, tb
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl, div_h, tmp_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :, :), POINTER                     :: alias_3d
      INTEGER                                            :: handle, idir, ir0, it, ix, j, &
                                                            nray_loc, nrt_loc, num_pe, nx, nx_loc, &
                                                            ny, nyq_x, nyq_y, nyq_z, nz, nz_h, &
                                                            r_tile, ray_off_self, rcur, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_rt_h_c, ray_off_c, &
                                                            sd3_c
      INTEGER(KIND=int_8)                                :: ngpts
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: rc3, rd3, sc3, sd3
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl
      REAL(KIND=dp)                                      :: b_vec(3, 3), inv_N

      ! Disjoint-lifetime aliasing: ws_thetas_h is dead after backward sweep -> 0 alloc!
      CALL C_F_POINTER(C_LOC(plan%ws_thetas_h(1, 1, 1)), alias_3d, [plan%nx, plan%nray_alloc, 2])
      div_h => alias_3d(:, :, 1)
      tmp_h => alias_3d(:, :, 2)

      IF (batch_cfg < 2) THEN
         CALL vdw_r2c_div_hpot(plan, grid, hpot_t, drho_t, potential_t, plan%ws_pbuf, &
                               plan%ws_rr_h, plan%ws_sbuf_h, div_h_ext=div_h, tmp_h_ext=tmp_h)
         RETURN
      END IF

      CALL timeset(routineN, handle)

      nx = plan%nx; nx_loc = plan%nx_loc; ny = plan%ny; nz = plan%nz; nz_h = plan%nz_h
      num_pe = plan%num_pe; nray_loc = plan%nray_loc
      nrt_loc = plan%nrt_loc; r_tile = plan%r_tile
      ray_off_self = plan%ray_off(plan%my_pos)

      ngpts = INT(nx, KIND=int_8)*INT(ny, KIND=int_8)*INT(nz, KIND=int_8)
      inv_N = 1.0_dp/REAL(ngpts, KIND=dp)
      DO j = 1, 3
         b_vec(:, j) = twopi*grid%dh_inv(j, :)/REAL(grid%npts(j), KIND=dp)
      END DO
      nyq_x = MERGE(-nx/2, HUGE(1), MOD(nx, 2) == 0)
      nyq_y = MERGE(-ny/2, HUGE(1), MOD(ny, 2) == 0)
      nyq_z = MERGE(nz/2, HUGE(1), MOD(nz, 2) == 0)

      ! Batched 3-direction forward: 1 MPI_Alltoallv instead of 3, fused -i*g accumulation!
      ALLOCATE (sc3(0:num_pe - 1), sd3(0:num_pe - 1), rc3(0:num_pe - 1), rd3(0:num_pe - 1))
      sc3(:) = 3*plan%scount_rt(:); sd3(:) = 3*plan%sdispl_rt(:)
      rc3(:) = 3*plan%rcount_rt(:); rd3(:) = 3*plan%rdispl_rt(:)
      nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
      pitch_rt_h_c(:) = INT(plan%pitch_rt_h(:), KIND=C_INT)
      ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
      sd3_c(:) = INT(sd3(:), KIND=C_INT)

      IF (nx_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, hpot_t, drho_t, nx_loc, ny, nz, nz_h, num_pe, &
!$OMP                 nray_h_c, pitch_rt_h_c, ray_off_c, sd3_c) &
!$OMP          PRIVATE(tid, r_pl, c_pl, c_flat, ix, idir)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => plan%ws_pbuf(tid)%r_pl
         c_pl => plan%ws_pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            DO idir = 1, 3
               CALL cp2k_vdw_mul_plane(INT(ny*nz, KIND=C_INT), hpot_t(:, :, ix), &
                                       drho_t(:, :, ix, idir), r_pl)
               CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl, c_pl)
               CALL cp2k_vdw_pack_rtile_plane(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                              INT(idir - 1, KIND=C_INT), nray_h_c, pitch_rt_h_c, &
                                              ray_off_c, sd3_c, c_flat, plan%ws_rr_h)
            END DO
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

      CALL plan%group%alltoall(plan%ws_rr_h, sc3, sd3, plan%ws_sbuf_h, rc3, rd3)
      DEALLOCATE (sc3, sd3, rc3, rd3)

      IF (nrt_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, nx, ny, nz_h, nray_loc, nrt_loc, r_tile, ray_off_self, &
!$OMP                 nyq_x, nyq_y, nyq_z, b_vec, inv_N, div_h) &
!$OMP          PRIVATE(tid, ta, tb, it, ir0, rcur)
         tid = 0
!$       tid = omp_get_thread_num()
         ta => plan%ws_pbuf(tid)%x_tmp_a
         tb => plan%ws_pbuf(tid)%x_tmp_b
!$OMP DO SCHEDULE(STATIC)
         DO it = 0, nrt_loc - 1
            ir0 = it*r_tile
            rcur = MIN(r_tile, nray_loc - ir0)
            CALL cp2k_hpc_vdw_rtile_fw_gather(INT(nx, KIND=C_INT32_T), INT(nrt_loc, KIND=C_INT32_T), &
                                               INT(it, KIND=C_INT32_T), 3_C_INT32_T, &
                                               INT(r_tile, KIND=C_INT32_T), C_LOC(plan%ws_sbuf_h(1)), C_LOC(ta(1)))
            CALL fftw3_execute_c2c_raw(plan%plan_x_fw_b3, ta, tb)
            CALL cp2k_hpc_vdw_div_hpot_accum_tile(INT(nx, KIND=C_INT32_T), INT(ny, KIND=C_INT32_T), &
                                                   INT(nz_h, KIND=C_INT32_T), INT(r_tile, KIND=C_INT32_T), &
                                                   INT(rcur, KIND=C_INT32_T), INT(ir0, KIND=C_INT32_T), &
                                                   INT(ray_off_self, KIND=C_INT32_T), INT(nyq_x, KIND=C_INT32_T), &
                                                   INT(nyq_y, KIND=C_INT32_T), INT(nyq_z, KIND=C_INT32_T), &
                                                   b_vec, inv_N, tb, div_h)
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

      CALL vdw_r2c_div_hpot_bw(plan, div_h, potential_t, plan%ws_pbuf, plan%ws_rr_h, plan%ws_sbuf_h)

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_div_hpot_opt

! **************************************************************************************************
!> \brief Fused UKS 2-channel 3-dir Half-Z R2C divergence:
!>        spin-s: vxc_rho(s) += potential_t - div((hpot + f_tot)*drho_tot + flux_s)
!>        Reuses dead ws_thetas_h for (div_h_a, div_h_b), 2 batched 3-dir FW Alltoallv + 1 2ch BW.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_div_hpot_opt_uks(plan, grid, hpot_t, drho_t, potential_t, &
                                       xc_flux_a, xc_flux_b, vxc_rho)
      TYPE(vdw_r2c_plan_type), INTENT(INOUT)             :: plan
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: hpot_t
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :, :), &
         INTENT(IN)                                      :: drho_t
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: potential_t
      TYPE(cp_3d_r_cp_type), DIMENSION(3), INTENT(IN)    :: xc_flux_a, xc_flux_b
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: vxc_rho

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_div_hpot'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat, ta, tb
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl, div_h_a, div_h_b, div_h_cur
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :, :), POINTER                     :: alias_3d
      INTEGER                                            :: handle, idir, ir0, ispin, it, ix, j, &
                                                            nplane, nray_loc, nrt_loc, num_pe, &
                                                            nx, nx_loc, ny, nyq_x, nyq_y, nyq_z, &
                                                            nz, nz_h, r_tile, ray_off_self, rcur, &
                                                            tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_h_c, pitch_rt_h_c, &
                                                            ray_off_c, scount_c, sd3_c, sdispl_c
      INTEGER(KIND=int_8)                                :: ngpts
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: rc2, rc3, rd2, rd3, sc2, sc3, sd2, sd3
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl, r_pl2
      REAL(KIND=dp)                                      :: b_vec(3, 3), inv_N

      CALL timeset(routineN, handle)

      CALL C_F_POINTER(C_LOC(plan%ws_thetas_h(1, 1, 1)), alias_3d, [plan%nx, plan%nray_alloc, 2])
      div_h_a => alias_3d(:, :, 1)
      div_h_b => alias_3d(:, :, 2)

      nx = plan%nx; nx_loc = plan%nx_loc; ny = plan%ny; nz = plan%nz; nz_h = plan%nz_h
      num_pe = plan%num_pe; nray_loc = plan%nray_loc
      nrt_loc = plan%nrt_loc; r_tile = plan%r_tile
      nplane = ny*nz
      ray_off_self = plan%ray_off(plan%my_pos)

      ngpts = INT(nx, KIND=int_8)*INT(ny, KIND=int_8)*INT(nz, KIND=int_8)
      inv_N = 1.0_dp/REAL(ngpts, KIND=dp)
      DO j = 1, 3
         b_vec(:, j) = twopi*grid%dh_inv(j, :)/REAL(grid%npts(j), KIND=dp)
      END DO
      nyq_x = MERGE(-nx/2, HUGE(1), MOD(nx, 2) == 0)
      nyq_y = MERGE(-ny/2, HUGE(1), MOD(ny, 2) == 0)
      nyq_z = MERGE(nz/2, HUGE(1), MOD(nz, 2) == 0)

      ALLOCATE (sc3(0:num_pe - 1), sd3(0:num_pe - 1), rc3(0:num_pe - 1), rd3(0:num_pe - 1))
      sc3(:) = 3*plan%scount_rt(:); sd3(:) = 3*plan%sdispl_rt(:)
      rc3(:) = 3*plan%rcount_rt(:); rd3(:) = 3*plan%rdispl_rt(:)
      nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
      pitch_h_c(:) = INT(plan%pitch_h(:), KIND=C_INT)
      pitch_rt_h_c(:) = INT(plan%pitch_rt_h(:), KIND=C_INT)
      ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
      scount_c(:) = INT(plan%scount(:), KIND=C_INT)
      sdispl_c(:) = INT(plan%sdispl(:), KIND=C_INT)
      sd3_c(:) = INT(sd3(:), KIND=C_INT)

      DO ispin = 1, 2
         IF (ispin == 1) THEN
            div_h_cur => div_h_a
            IF (nx_loc > 0) THEN
               CALL cp2k_vdw_transpose_xyz3_to_zyx3(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                                    INT(nz, KIND=C_INT), xc_flux_a(1)%array, &
                                                    xc_flux_a(2)%array, xc_flux_a(3)%array, &
                                                    plan%ws_q0_t, plan%ws_dq0_drho_t, &
                                                    plan%ws_dq0_dgradrho_t)
            END IF
         ELSE
            div_h_cur => div_h_b
            IF (nx_loc > 0) THEN
               CALL cp2k_vdw_transpose_xyz3_to_zyx3(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                                    INT(nz, KIND=C_INT), xc_flux_b(1)%array, &
                                                    xc_flux_b(2)%array, xc_flux_b(3)%array, &
                                                    plan%ws_q0_t, plan%ws_dq0_drho_t, &
                                                    plan%ws_dq0_dgradrho_t)
            END IF
         END IF

         IF (nx_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, hpot_t, drho_t, nx_loc, ny, nz_h, num_pe, nplane, &
!$OMP                 nray_h_c, pitch_rt_h_c, ray_off_c, sd3_c) &
!$OMP          PRIVATE(tid, r_pl, c_pl, c_flat, ix, idir)
            tid = 0
!$          tid = omp_get_thread_num()
            r_pl => plan%ws_pbuf(tid)%r_pl
            c_pl => plan%ws_pbuf(tid)%c_pl
            c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
            DO ix = 1, nx_loc
               DO idir = 1, 3
                  IF (idir == 1) THEN
                     CALL cp2k_vdw_fma_plane(INT(nplane, KIND=C_INT64_T), &
                                             hpot_t(:, :, ix), drho_t(:, :, ix, 1), &
                                             plan%ws_q0_t(:, :, ix), r_pl)
                  ELSE IF (idir == 2) THEN
                     CALL cp2k_vdw_fma_plane(INT(nplane, KIND=C_INT64_T), &
                                             hpot_t(:, :, ix), drho_t(:, :, ix, 2), &
                                             plan%ws_dq0_drho_t(:, :, ix), r_pl)
                  ELSE
                     CALL cp2k_vdw_fma_plane(INT(nplane, KIND=C_INT64_T), &
                                             hpot_t(:, :, ix), drho_t(:, :, ix, 3), &
                                             plan%ws_dq0_dgradrho_t(:, :, ix), r_pl)
                  END IF
                  CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl, c_pl)
                  CALL cp2k_vdw_pack_rtile_plane(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                                 INT(idir - 1, KIND=C_INT), nray_h_c, &
                                                 pitch_rt_h_c, ray_off_c, sd3_c, c_flat, &
                                                 plan%ws_rr_h)
               END DO
            END DO
!$OMP END DO
!$OMP END PARALLEL
         END IF

         CALL plan%group%alltoall(plan%ws_rr_h, sc3, sd3, plan%ws_sbuf_h, rc3, rd3)

         IF (nrt_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, nx, ny, nz_h, nray_loc, nrt_loc, r_tile, ray_off_self, &
!$OMP                 nyq_x, nyq_y, nyq_z, b_vec, inv_N, div_h_cur) &
!$OMP          PRIVATE(tid, ta, tb, it, ir0, rcur)
            tid = 0
!$          tid = omp_get_thread_num()
            ta => plan%ws_pbuf(tid)%x_tmp_a
            tb => plan%ws_pbuf(tid)%x_tmp_b
!$OMP DO SCHEDULE(STATIC)
            DO it = 0, nrt_loc - 1
               ir0 = it*r_tile
               rcur = MIN(r_tile, nray_loc - ir0)
               CALL cp2k_hpc_vdw_rtile_fw_gather(INT(nx, KIND=C_INT32_T), &
                                                  INT(nrt_loc, KIND=C_INT32_T), &
                                                  INT(it, KIND=C_INT32_T), 3_C_INT32_T, &
                                                  INT(r_tile, KIND=C_INT32_T), &
                                                  C_LOC(plan%ws_sbuf_h(1)), C_LOC(ta(1)))
               CALL fftw3_execute_c2c_raw(plan%plan_x_fw_b3, ta, tb)
               CALL cp2k_hpc_vdw_div_hpot_accum_tile(INT(nx, KIND=C_INT32_T), INT(ny, KIND=C_INT32_T), &
                                                      INT(nz_h, KIND=C_INT32_T), INT(r_tile, KIND=C_INT32_T), &
                                                      INT(rcur, KIND=C_INT32_T), INT(ir0, KIND=C_INT32_T), &
                                                      INT(ray_off_self, KIND=C_INT32_T), &
                                                      INT(nyq_x, KIND=C_INT32_T), INT(nyq_y, KIND=C_INT32_T), &
                                                      INT(nyq_z, KIND=C_INT32_T), b_vec, inv_N, tb, &
                                                      div_h_cur)
            END DO
!$OMP END DO
!$OMP END PARALLEL
         END IF
      END DO
      DEALLOCATE (sc3, sd3, rc3, rd3)

      ! Batched 2-channel BW: 1 X-IFFT + 1 Alltoallv + fused C2R & scatter-add into vxc_rho(1:2)
      IF (nray_loc > 0) THEN
         CALL vdw_r2c_x_bw_2ch(plan, div_h_a, div_h_b, plan%ws_sbuf_h)
      END IF
      ALLOCATE (rc2(0:num_pe - 1), rd2(0:num_pe - 1), sc2(0:num_pe - 1), sd2(0:num_pe - 1))
      rc2(:) = 2*plan%rcount(:); rd2(:) = 2*plan%rdispl(:)
      sc2(:) = 2*plan%scount(:); sd2(:) = 2*plan%sdispl(:)
      CALL plan%group%alltoall(plan%ws_sbuf_h, rc2, rd2, plan%ws_rr_h, sc2, sd2)
      DEALLOCATE (rc2, rd2, sc2, sd2)

      IF (nx_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, potential_t, nx_loc, ny, nz_h, num_pe, nplane, &
!$OMP                 nray_h_c, pitch_h_c, ray_off_c, scount_c, sdispl_c) &
!$OMP          PRIVATE(tid, r_pl, r_pl2, c_pl, c_flat, ix)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => plan%ws_pbuf(tid)%r_pl
         r_pl2 => plan%ws_pbuf(tid)%r_pl2
         c_pl => plan%ws_pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                              2_C_INT, 0_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                              sdispl_c, plan%ws_rr_h, c_flat)
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl)
            CALL cp2k_vdw_add_out_plane(INT(nplane, KIND=C_INT), potential_t(:, :, ix), r_pl, &
                                        plan%ws_q0_t(:, :, ix))
            CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                              2_C_INT, 1_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                              sdispl_c, plan%ws_rr_h, c_flat)
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl2)
            CALL cp2k_vdw_add_out_plane(INT(nplane, KIND=C_INT), potential_t(:, :, ix), r_pl2, &
                                        plan%ws_dq0_drho_t(:, :, ix))
         END DO
!$OMP END DO
!$OMP END PARALLEL
         MARK_USED(scount_c)
         CALL cp2k_vdw_transpose_zyx2_add_to_xyz(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                                 INT(nz, KIND=C_INT), plan%ws_q0_t, &
                                                 plan%ws_dq0_drho_t, vxc_rho(1)%array, &
                                                 vxc_rho(2)%array)
      END IF

      CALL timestop(handle)
   END SUBROUTINE vdw_r2c_div_hpot_opt_uks

! **************************************************************************************************
!> \brief Consolidated R2C fast path: persistent workspace + Hybrid K=2 (vpermi2pd spline/accum +
!>        2-ch Alltoallv) + C++20 vdW_energy_half + C++20 q0 + 3-dir batched div_hpot.
! **************************************************************************************************
   SUBROUTINE calculate_dispersion_nonloc_r2c_opt(vxc_rho, rho_r, rho_g, edispersion, &
                                                  dispersion_env, energy_only, pw_pool, para_env, &
                                                  grid, plan_style_cur, use_direct_rho_r, have_drho, &
                                                  lo, hi, drho_tot, xc_div_handoff)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: vxc_rho, rho_r
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER        :: rho_g
      REAL(KIND=dp), INTENT(OUT)                         :: edispersion
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      LOGICAL, INTENT(IN)                                :: energy_only, use_direct_rho_r, have_drho
      TYPE(pw_pool_type), POINTER                        :: pw_pool
      TYPE(mp_para_env_type), POINTER                    :: para_env
      TYPE(pw_grid_type), POINTER                        :: grid
      INTEGER, INTENT(IN)                                :: plan_style_cur
      INTEGER, DIMENSION(1:3), INTENT(IN)                :: lo, hi
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :), &
         INTENT(INOUT), OPTIONAL                         :: drho_tot
      TYPE(xc_div_handoff_type), INTENT(IN), OPTIONAL    :: xc_div_handoff

      INTEGER, PARAMETER                                 :: q0_chunk_size = 4096

      INTEGER                                            :: batch_cfg, chunk_len, i, i_end, &
                                                            i_grid, ix, np, nqs, nx_loc, ny, nz, &
                                                            rem_ch
      INTEGER(KIND=int_8)                                :: max_int4
      INTEGER, DIMENSION(3)                              :: cfg_flags
      INTEGER(int_4), CONTIGUOUS, DIMENSION(:), POINTER  :: spline_bin_t1d
      INTEGER(KIND=C_INT8_T), CONTIGUOUS, DIMENSION(:), &
         POINTER                                         :: spline_bin8_bw_t1d, spline_bin8_t1d
      INTEGER(KIND=C_INT8_T), DIMENSION(1)               :: dummy_i8
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :)                              :: empty_bin8
      LOGICAL                                            :: persist_thetas, use_q0_bin, &
                                                            use_uks_xc_handoff
      REAL(KIND=C_DOUBLE), DIMENSION(1)                  :: dummy_dp
      REAL(KIND=dp)                                      :: Ec_nl, Z_ab
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER   :: dq0_dgradrho_t1d, dq0_drho_t1d, q0_t1d, &
                                                            rho_t1d
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: drho_t2d

      nx_loc = grid%npts_local(1); ny = grid%npts(2); nz = grid%npts(3)
      np = nx_loc*ny*nz
      nqs = dispersion_env%nqs

      ! Ensure FFTW plans & ray-tiled counts exist first so overflow guards can check exact counts
      CALL vdw_r2c_plan_ensure(dispersion_env%r2c_plan, grid, plan_style_cur, dispersion_env%nqs)

      batch_cfg = INT(cp2k_hpc_vdw_get_batch())
      persist_thetas = (cp2k_hpc_vdw_get_persist_thetas() /= 0_C_INT32_T)

      ! Guard Hybrid K=4 / K=2 + 3-dir div_hpot on supported dimensions and 32-bit MPI count limits
      max_int4 = INT(HUGE(0), KIND=int_8)
      IF (batch_cfg >= 4) THEN
         IF (nqs < 4 .OR. dispersion_env%r2c_plan%k_eff /= 2 .OR. &
             4_int_8*INT(dispersion_env%r2c_plan%send_total, KIND=int_8) > max_int4 .OR. &
             4_int_8*INT(dispersion_env%r2c_plan%recv_total, KIND=int_8) > max_int4 .OR. &
             3_int_8*INT(dispersion_env%r2c_plan%send_total_rt, KIND=int_8) > max_int4 .OR. &
             3_int_8*INT(dispersion_env%r2c_plan%recv_total_rt, KIND=int_8) > max_int4) THEN
            batch_cfg = 2
         END IF
      END IF
      IF (batch_cfg == 2) THEN
         IF (nqs < 2 .OR. dispersion_env%r2c_plan%k_eff /= 2 .OR. &
             3_int_8*INT(dispersion_env%r2c_plan%send_total_rt, KIND=int_8) > max_int4 .OR. &
             3_int_8*INT(dispersion_env%r2c_plan%recv_total_rt, KIND=int_8) > max_int4) THEN
            batch_cfg = 1
         END IF
      END IF
      use_q0_bin = (batch_cfg >= 2 .AND. nqs >= 2 .AND. nqs <= 128 .AND. &
                    (dispersion_env%nl_type == vdw_nl_DRSLL .OR. &
                     dispersion_env%nl_type == vdw_nl_LMKLL))
      ! Agree across all MPI ranks
      cfg_flags = [batch_cfg, MERGE(1, 0, persist_thetas), MERGE(1, 0, use_q0_bin)]
      CALL grid%para%group%min(cfg_flags)
      batch_cfg = cfg_flags(1)
      persist_thetas = (cfg_flags(2) == 1)
      use_q0_bin = (cfg_flags(3) == 1) .AND. (batch_cfg >= 2)

      CALL vdw_r2c_ws_ensure(dispersion_env%r2c_plan, dispersion_env, batch_cfg, &
                             energy_only, need_thetas=.TRUE., use_q0_bin=use_q0_bin)

      ! Stage 1: Transpose density & gradient directly into persistent slabs (ws_slab_a = rho_t)
      CALL vdw_r2c_prepare_rho_drho(rho_r, rho_g, pw_pool, use_direct_rho_r, have_drho, &
                                    nx_loc, ny, nz, dispersion_env%r2c_plan%ws_slab_a, &
                                    dispersion_env%r2c_plan%ws_drho_t, drho_tot=drho_tot)

      ! Stage 2-3: q0 (and dq0 derivatives) + forward/backward spline intervals directly into persistent slabs
      IF (np > 0) THEN
         rho_t1d(1:np) => dispersion_env%r2c_plan%ws_slab_a
         drho_t2d(1:np, 1:3) => dispersion_env%r2c_plan%ws_drho_t
         q0_t1d(1:np) => dispersion_env%r2c_plan%ws_q0_t
         IF (use_q0_bin) THEN
            SELECT CASE (dispersion_env%nl_type)
            CASE (vdw_nl_DRSLL)
               Z_ab = -0.8491_dp
            CASE (vdw_nl_LMKLL)
               Z_ab = -1.887_dp
            CASE DEFAULT
               CPABORT("Unknown vdW-DF functional")
            END SELECT
            spline_bin8_t1d(1:np) => dispersion_env%r2c_plan%ws_spline_bin8_t
            IF (energy_only) THEN
!$OMP PARALLEL DO DEFAULT(NONE) NUM_THREADS(dispersion_env%r2c_plan%nthreads) &
!$OMP             SCHEDULE(DYNAMIC, 1) &
!$OMP             SHARED(np, nqs, dispersion_env, Z_ab, rho_t1d, drho_t2d, q0_t1d, &
!$OMP                    spline_bin8_t1d) &
!$OMP             PRIVATE(i_grid, i_end, chunk_len, dummy_dp, dummy_i8)
               DO i_grid = 1, np, q0_chunk_size
                  chunk_len = MIN(q0_chunk_size, np - i_grid + 1)
                  i_end = i_grid + chunk_len - 1
                  CALL cp2k_hpc_vdw_q0_bin(INT(chunk_len, KIND=C_INT32_T), &
                                            INT(nqs, KIND=C_INT32_T), 0_C_INT32_T, &
                                            dispersion_env%q_cut, dispersion_env%q_min, &
                                            Z_ab, epsr, dispersion_env%q_mesh, &
                                            rho_t1d(i_grid:i_end), drho_t2d(i_grid:i_end, 1), &
                                            drho_t2d(i_grid:i_end, 2), drho_t2d(i_grid:i_end, 3), &
                                            q0_t1d(i_grid:i_end), dummy_dp, dummy_dp, &
                                            spline_bin8_t1d(i_grid:i_end), dummy_i8)
               END DO
!$OMP END PARALLEL DO
            ELSE
               dq0_drho_t1d(1:np) => dispersion_env%r2c_plan%ws_dq0_drho_t
               dq0_dgradrho_t1d(1:np) => dispersion_env%r2c_plan%ws_dq0_dgradrho_t
               spline_bin8_bw_t1d(1:np) => dispersion_env%r2c_plan%ws_spline_bin8_bw_t
!$OMP PARALLEL DO DEFAULT(NONE) NUM_THREADS(dispersion_env%r2c_plan%nthreads) &
!$OMP             SCHEDULE(DYNAMIC, 1) &
!$OMP             SHARED(np, nqs, dispersion_env, Z_ab, rho_t1d, drho_t2d, q0_t1d, &
!$OMP                    dq0_drho_t1d, dq0_dgradrho_t1d, spline_bin8_t1d, &
!$OMP                    spline_bin8_bw_t1d) &
!$OMP             PRIVATE(i_grid, i_end, chunk_len)
               DO i_grid = 1, np, q0_chunk_size
                  chunk_len = MIN(q0_chunk_size, np - i_grid + 1)
                  i_end = i_grid + chunk_len - 1
                  CALL cp2k_hpc_vdw_q0_bin(INT(chunk_len, KIND=C_INT32_T), &
                                            INT(nqs, KIND=C_INT32_T), 1_C_INT32_T, &
                                            dispersion_env%q_cut, dispersion_env%q_min, &
                                            Z_ab, epsr, dispersion_env%q_mesh, &
                                            rho_t1d(i_grid:i_end), drho_t2d(i_grid:i_end, 1), &
                                            drho_t2d(i_grid:i_end, 2), drho_t2d(i_grid:i_end, 3), &
                                            q0_t1d(i_grid:i_end), dq0_drho_t1d(i_grid:i_end), &
                                            dq0_dgradrho_t1d(i_grid:i_end), &
                                            spline_bin8_t1d(i_grid:i_end), &
                                            spline_bin8_bw_t1d(i_grid:i_end))
               END DO
!$OMP END PARALLEL DO
               NULLIFY (dq0_drho_t1d, dq0_dgradrho_t1d, spline_bin8_bw_t1d)
            END IF
            NULLIFY (rho_t1d, drho_t2d, q0_t1d, spline_bin8_t1d)
         ELSE
            IF (energy_only) THEN
               CALL get_q0_on_grid_eo_vdw(rho_t1d, drho_t2d, q0_t1d, dispersion_env)
            ELSE
               dq0_drho_t1d(1:np) => dispersion_env%r2c_plan%ws_dq0_drho_t
               dq0_dgradrho_t1d(1:np) => dispersion_env%r2c_plan%ws_dq0_dgradrho_t
               CALL get_q0_on_grid_vdw(rho_t1d, drho_t2d, q0_t1d, dq0_drho_t1d, dq0_dgradrho_t1d, &
                                       dispersion_env)
               NULLIFY (dq0_drho_t1d, dq0_dgradrho_t1d)
            END IF
            spline_bin_t1d(1:np) => dispersion_env%r2c_plan%ws_spline_bin_t
            CALL spline_intervals(dispersion_env%q_mesh, q0_t1d, spline_bin_t1d)
            IF (batch_cfg >= 2 .AND. ALLOCATED(dispersion_env%r2c_plan%ws_spline_bin8_t)) THEN
               spline_bin8_t1d(1:np) => dispersion_env%r2c_plan%ws_spline_bin8_t
               CALL spline_bins8_forward(dispersion_env%q_mesh, q0_t1d, spline_bin_t1d, &
                                         spline_bin8_t1d)
               NULLIFY (spline_bin8_t1d)
            END IF
            NULLIFY (rho_t1d, drho_t2d, q0_t1d, spline_bin_t1d)
         END IF
      END IF

      ! Stage 4: Forward sweep (B=4/B=2 Hybrid + PersistWS, or B=1 fallback)
      IF (batch_cfg >= 2) THEN
         i = 1
         DO WHILE (i <= nqs)
            rem_ch = nqs - i + 1
            IF (batch_cfg >= 4 .AND. rem_ch >= 4) THEN
               CALL vdw_r2c_fw_4ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                   dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                   dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_spline_bin_t, &
                                   dispersion_env%r2c_plan%ws_spline_bin8_t, i, &
                                   dispersion_env%r2c_plan%ws_pbuf, dispersion_env%r2c_plan%ws_rr_h, &
                                   dispersion_env%r2c_plan%ws_sbuf_h, &
                                   dispersion_env%r2c_plan%ws_thetas_h(:, :, i), &
                                   dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 1), &
                                   dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 2), &
                                   dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 3))
               i = i + 4
            ELSE IF (rem_ch >= 2) THEN
               CALL vdw_r2c_fw_2ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                   dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                   dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_spline_bin_t, &
                                   dispersion_env%r2c_plan%ws_spline_bin8_t, i, &
                                   dispersion_env%r2c_plan%ws_pbuf, dispersion_env%r2c_plan%ws_rr_h, &
                                   dispersion_env%r2c_plan%ws_sbuf_h, &
                                   dispersion_env%r2c_plan%ws_thetas_h(:, :, i), &
                                   dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 1))
               i = i + 2
            ELSE
               CALL vdw_r2c_fw_1ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                   dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                   dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_spline_bin_t, &
                                   dispersion_env%r2c_plan%ws_spline_bin8_t, i, &
                                   dispersion_env%r2c_plan%ws_pbuf, dispersion_env%r2c_plan%ws_rr_h, &
                                   dispersion_env%r2c_plan%ws_sbuf_h, &
                                   dispersion_env%r2c_plan%ws_thetas_h(:, :, i))
               i = i + 1
            END IF
         END DO
      ELSE
         DO i = 1, nqs
            CALL vdw_r2c_fw_1ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_spline_bin_t, &
                                empty_bin8, i, dispersion_env%r2c_plan%ws_pbuf, dispersion_env%r2c_plan%ws_rr_h, &
                                dispersion_env%r2c_plan%ws_sbuf_h, dispersion_env%r2c_plan%ws_thetas_h(:, :, i))
         END DO
      END IF
      ! Disjoint lifetime boundary: rho_t in ws_slab_a is now dead; ws_slab_a becomes potential_t below!

      ! Stage 5: Reciprocal-space contraction (C++20 vdW_energy_half on channel_outer ws_thetas_h)
      CALL vdW_energy_half(dispersion_env%r2c_plan%ws_thetas_h, dispersion_env%r2c_plan, &
                           grid, dispersion_env, Ec_nl, energy_only)
      CALL para_env%sum(Ec_nl)
      edispersion = Ec_nl

      ! Stage 6-8: Backward sweep + zero-alloc div_hpot + transpose_add into vxc_rho
      IF (.NOT. energy_only) THEN
         IF (np > 0 .AND. (.NOT. use_q0_bin)) THEN
            q0_t1d(1:np) => dispersion_env%r2c_plan%ws_q0_t
            spline_bin_t1d(1:np) => dispersion_env%r2c_plan%ws_spline_bin_t
            CALL spline_intervals_backward(dispersion_env%q_mesh, q0_t1d, spline_bin_t1d)
            IF (batch_cfg >= 2 .AND. ALLOCATED(dispersion_env%r2c_plan%ws_spline_bin8_t)) THEN
               dq0_drho_t1d(1:np) => dispersion_env%r2c_plan%ws_dq0_drho_t
               dq0_dgradrho_t1d(1:np) => dispersion_env%r2c_plan%ws_dq0_dgradrho_t
               spline_bin8_t1d(1:np) => dispersion_env%r2c_plan%ws_spline_bin8_t
               CALL spline_bins8_backward(dispersion_env%q_mesh, q0_t1d, dq0_drho_t1d, &
                                          dq0_dgradrho_t1d, spline_bin_t1d, spline_bin8_t1d)
               NULLIFY (dq0_drho_t1d, dq0_dgradrho_t1d, spline_bin8_t1d)
            END IF
            NULLIFY (q0_t1d, spline_bin_t1d)
         END IF
         IF (nx_loc > 0) THEN
!$OMP PARALLEL DO DEFAULT(NONE) NUM_THREADS(dispersion_env%r2c_plan%nthreads) &
!$OMP             SHARED(nx_loc, dispersion_env) PRIVATE(ix) SCHEDULE(STATIC)
            DO ix = 1, nx_loc
               dispersion_env%r2c_plan%ws_slab_a(:, :, ix) = 0.0_dp
               dispersion_env%r2c_plan%ws_hpot_t(:, :, ix) = 0.0_dp
            END DO
!$OMP END PARALLEL DO
         END IF
         IF (batch_cfg >= 2) THEN
            i = 1
            DO WHILE (i <= nqs)
               rem_ch = nqs - i + 1
               IF (batch_cfg >= 4 .AND. rem_ch >= 4) THEN
                  IF (use_q0_bin) THEN
                     CALL vdw_r2c_bw_4ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                         dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                         dispersion_env%r2c_plan%ws_dq0_drho_t, &
                                         dispersion_env%r2c_plan%ws_dq0_dgradrho_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin8_bw_t, i, &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i), &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 1), &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 2), &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 3), &
                                         dispersion_env%r2c_plan%ws_sbuf_h, dispersion_env%r2c_plan%ws_rr_h, &
                                         dispersion_env%r2c_plan%ws_pbuf, &
                                         dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_hpot_t)
                  ELSE
                     CALL vdw_r2c_bw_4ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                         dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                         dispersion_env%r2c_plan%ws_dq0_drho_t, &
                                         dispersion_env%r2c_plan%ws_dq0_dgradrho_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin8_t, i, &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i), &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 1), &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 2), &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 3), &
                                         dispersion_env%r2c_plan%ws_sbuf_h, dispersion_env%r2c_plan%ws_rr_h, &
                                         dispersion_env%r2c_plan%ws_pbuf, &
                                         dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_hpot_t)
                  END IF
                  i = i + 4
               ELSE IF (rem_ch >= 2) THEN
                  IF (use_q0_bin) THEN
                     CALL vdw_r2c_bw_2ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                         dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                         dispersion_env%r2c_plan%ws_dq0_drho_t, &
                                         dispersion_env%r2c_plan%ws_dq0_dgradrho_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin8_bw_t, i, &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i), &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 1), &
                                         dispersion_env%r2c_plan%ws_sbuf_h, dispersion_env%r2c_plan%ws_rr_h, &
                                         dispersion_env%r2c_plan%ws_pbuf, &
                                         dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_hpot_t)
                  ELSE
                     CALL vdw_r2c_bw_2ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                         dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                         dispersion_env%r2c_plan%ws_dq0_drho_t, &
                                         dispersion_env%r2c_plan%ws_dq0_dgradrho_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin8_t, i, &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i), &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i + 1), &
                                         dispersion_env%r2c_plan%ws_sbuf_h, dispersion_env%r2c_plan%ws_rr_h, &
                                         dispersion_env%r2c_plan%ws_pbuf, &
                                         dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_hpot_t)
                  END IF
                  i = i + 2
               ELSE
                  IF (use_q0_bin) THEN
                     CALL vdw_r2c_bw_1ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                         dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                         dispersion_env%r2c_plan%ws_dq0_drho_t, &
                                         dispersion_env%r2c_plan%ws_dq0_dgradrho_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin8_bw_t, i, &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i), &
                                         dispersion_env%r2c_plan%ws_sbuf_h, dispersion_env%r2c_plan%ws_rr_h, &
                                         dispersion_env%r2c_plan%ws_pbuf, &
                                         dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_hpot_t)
                  ELSE
                     CALL vdw_r2c_bw_1ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                         dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                         dispersion_env%r2c_plan%ws_dq0_drho_t, &
                                         dispersion_env%r2c_plan%ws_dq0_dgradrho_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin_t, &
                                         dispersion_env%r2c_plan%ws_spline_bin8_t, i, &
                                         dispersion_env%r2c_plan%ws_thetas_h(:, :, i), &
                                         dispersion_env%r2c_plan%ws_sbuf_h, dispersion_env%r2c_plan%ws_rr_h, &
                                         dispersion_env%r2c_plan%ws_pbuf, &
                                         dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_hpot_t)
                  END IF
                  i = i + 1
               END IF
            END DO
         ELSE
            DO i = 1, nqs
               CALL vdw_r2c_bw_1ch(dispersion_env%r2c_plan, dispersion_env%q_mesh, &
                                   dispersion_env%d2y_dx2, dispersion_env%r2c_plan%ws_q0_t, &
                                   dispersion_env%r2c_plan%ws_dq0_drho_t, &
                                   dispersion_env%r2c_plan%ws_dq0_dgradrho_t, &
                                   dispersion_env%r2c_plan%ws_spline_bin_t, empty_bin8, i, &
                                   dispersion_env%r2c_plan%ws_thetas_h(:, :, i), &
                                   dispersion_env%r2c_plan%ws_sbuf_h, dispersion_env%r2c_plan%ws_rr_h, &
                                   dispersion_env%r2c_plan%ws_pbuf, &
                                   dispersion_env%r2c_plan%ws_slab_a, dispersion_env%r2c_plan%ws_hpot_t)
            END DO
         END IF

         ! Stage 7-8: -div(hpot * grad rho) (optionally fused with deferred XC GGA flux)
         use_uks_xc_handoff = .FALSE.
         IF (PRESENT(xc_div_handoff)) THEN
            IF (xc_div_handoff%active) THEN
               IF (ASSOCIATED(xc_div_handoff%f_tot) .AND. nx_loc > 0) THEN
                  CALL cp2k_vdw_transpose_xyz_add_to_zyx(INT(nx_loc, KIND=C_INT), &
                                                         INT(ny, KIND=C_INT), &
                                                         INT(nz, KIND=C_INT), &
                                                         xc_div_handoff%f_tot, &
                                                         dispersion_env%r2c_plan%ws_hpot_t)
               END IF
               use_uks_xc_handoff = (SIZE(vxc_rho) == 2) .AND. &
                                    ASSOCIATED(xc_div_handoff%flux_a(1)%array) .AND. &
                                    ASSOCIATED(xc_div_handoff%flux_b(1)%array)
            END IF
         END IF
         IF (use_uks_xc_handoff) THEN
            CPASSERT(batch_cfg >= 2)
            CALL vdw_r2c_div_hpot_opt_uks(dispersion_env%r2c_plan, grid, &
                                          dispersion_env%r2c_plan%ws_hpot_t, &
                                          dispersion_env%r2c_plan%ws_drho_t, &
                                          dispersion_env%r2c_plan%ws_slab_a, &
                                          xc_div_handoff%flux_a, xc_div_handoff%flux_b, vxc_rho)
         ELSE
            CALL vdw_r2c_div_hpot_opt(dispersion_env%r2c_plan, grid, &
                                      dispersion_env%r2c_plan%ws_hpot_t, &
                                      dispersion_env%r2c_plan%ws_drho_t, &
                                      dispersion_env%r2c_plan%ws_slab_a, batch_cfg)
            CALL vdw_r2c_scatter_vxc(vxc_rho, dispersion_env%r2c_plan%ws_slab_a, &
                                     nx_loc, ny, nz, lo, hi)
         END IF
      END IF

      ! Optional release of large thetas buffer between SCF calls on memory-constrained nodes
      IF (.NOT. persist_thetas) THEN
         IF (ASSOCIATED(dispersion_env%r2c_plan%ws_thetas_h)) THEN
            CALL fftw_dealloc(dispersion_env%r2c_plan%ws_thetas_h)
         END IF
      END IF

   END SUBROUTINE calculate_dispersion_nonloc_r2c_opt

! **************************************************************************************************

END MODULE qs_dispersion_nonloc
