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
   USE pw_exchange,                     ONLY: pw_exchange_acquire,&
                                              pw_exchange_release,&
                                              pw_exchange_sync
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
   USE pw_plane_layout,                 ONLY: pw_plane_gather,&
                                              pw_plane_layout_init,&
                                              pw_plane_layout_type,&
                                              pw_plane_scatter
   USE pw_pool_types,                   ONLY: pw_pool_type
   USE pw_types,                        ONLY: pw_c1d_gs_type,&
                                              pw_r3d_rs_type
   USE qs_dispersion_types,             ONLY: qs_dispersion_type,&
                                              r2c_plane_buf_type,&
                                              vdw_fields_type,&
                                              vdw_r2c_plan_release,&
                                              vdw_r2c_plan_type,&
                                              vdw_r2c_shared_planes_type,&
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
      SUBROUTINE cp2k_vdw_x_fft_fw_chunk_contig(nx, pitch_loc, r0, nb, kc, k_ch, plan, sbuf_h, &
                                                g_2d, scratch_a) &
         BIND(C, name="cp2k_vdw_x_fft_fw_chunk_contig")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_INT64_T, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, r0, nb, kc, k_ch
         INTEGER(KIND=C_INT64_T), VALUE                     :: pitch_loc
         TYPE(C_PTR), VALUE                                 :: plan, sbuf_h
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: g_2d, scratch_a
      END SUBROUTINE cp2k_vdw_x_fft_fw_chunk_contig
      SUBROUTINE cp2k_vdw_x_fft_bw_chunk_contig(nx, nray_loc, pitch_loc, r0, nb, kc, k_ch, &
                                                zero_pad, plan, g_2d, sbuf_h, scratch_a, scratch_b) &
         BIND(C, name="cp2k_vdw_x_fft_bw_chunk_contig")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_INT64_T, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: nx, nray_loc, r0, nb, kc, k_ch, &
                                                               zero_pad
         INTEGER(KIND=C_INT64_T), VALUE                     :: pitch_loc
         TYPE(C_PTR), VALUE                                 :: plan, sbuf_h
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: g_2d
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: scratch_a, scratch_b
      END SUBROUTINE cp2k_vdw_x_fft_bw_chunk_contig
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
!> \brief Returns .TRUE. when an initialized R2C plan supports 2-channel batched transforms and
!>        3-dir ray-tiled div_hpot without overflowing 32-bit MPI counts/displacements.
! **************************************************************************************************
   PURE FUNCTION vdw_r2c_can_batch_2ch(plan, nqs) RESULT(ok)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      INTEGER, INTENT(IN)                                :: nqs
      LOGICAL                                            :: ok

      INTEGER(KIND=int_8)                                :: max_int4

      max_int4 = INT(HUGE(0), KIND=int_8)
      ok = (nqs >= 2) .AND. (plan%k_eff == 2) .AND. &
           (3_int_8*INT(plan%send_total_rt, KIND=int_8) <= max_int4) .AND. &
           (3_int_8*INT(plan%recv_total_rt, KIND=int_8) <= max_int4)
   END FUNCTION vdw_r2c_can_batch_2ch

! **************************************************************************************************
!> \brief Returns .TRUE. when the vdW transform can consume deferred XC GGA flux.
! **************************************************************************************************
   FUNCTION qs_dispersion_nonloc_can_fuse_xc(dispersion_env, grid, para_env, nspin) RESULT(ok)
      TYPE(qs_dispersion_type), POINTER                  :: dispersion_env
      TYPE(pw_grid_type), POINTER                        :: grid
      TYPE(mp_para_env_type), POINTER                    :: para_env
      INTEGER, INTENT(IN)                                :: nspin
      LOGICAL                                            :: ok

#if defined(__FFTW3) && !(defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW))
      INTEGER :: fft_type_cur, flag_ok, plan_style_cur
      LOGICAL :: alltoall_sgl_cur

      ok = .FALSE.
      IF (.NOT. ASSOCIATED(dispersion_env) .OR. .NOT. ASSOCIATED(grid) .OR. &
          .NOT. ASSOCIATED(para_env)) RETURN
      IF (nspin /= 1 .AND. nspin /= 2) RETURN

      CALL fft_get_config(ftype=fft_type_cur, a2a_sgl=alltoall_sgl_cur, pstyle=plan_style_cur)
      ! Deferred XC flux is in caller order; it can be consumed directly only on full YZ planes.
      ok = vdw_half_z_supported(grid, para_env, dispersion_env%nl_type, fft_type_cur, alltoall_sgl_cur) .AND. &
           cp2k_hpc_vdw_get_persist_ws() /= 0 .AND. ALL(grid%npts_local(2:3) == grid%npts(2:3))
      flag_ok = MERGE(1, 0, ok)
      CALL grid%para%group%min(flag_ok)
      ok = (flag_ok == 1)
      IF (.NOT. ok) RETURN

      ! Ensure R2C plan exists so UKS auto 2-ch and INT32 MPI overflow limits are checked identically
      CALL vdw_r2c_plan_ensure(dispersion_env%r2c_plan, grid, plan_style_cur, dispersion_env%nqs)
      IF (nspin == 2) THEN
         ok = vdw_r2c_can_batch_2ch(dispersion_env%r2c_plan, dispersion_env%nqs)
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

      INTEGER :: handle, i, ispin, np, nqs, nspin, plan_style, fft_type_cur, dims(3), flags(5)
      LOGICAL :: use_virial, same_xc_grid, have_drho, direct, single_precision, half_z, paired, compact, rvv10
      REAL(dp) :: energy, beta, npoints, factor
      REAL(dp), ALLOCATABLE :: amplitude(:)
      REAL(dp), CONTIGUOUS, POINTER :: field(:), grad(:, :), q0(:), dq(:), dg(:), hpot(:), channel(:)
      INTEGER(int_4), CONTIGUOUS, POINTER :: bins(:)
      TYPE(pw_grid_type), POINTER :: grid
      TYPE(pw_r3d_rs_type) :: tmp_r
      TYPE(pw_c1d_gs_type), ALLOCATABLE :: thetas_g(:)
      TYPE(vdw_r2c_plan_type), POINTER :: plan
      TYPE(vdw_r2c_shared_planes_type) :: sh_view
      TYPE(vdw_fields_type), TARGET :: local_fields
      TYPE(vdw_fields_type), POINTER :: f

      CALL timeset(routineN, handle)
      CPASSERT(ASSOCIATED(rho_r) .AND. ASSOCIATED(rho_g) .AND. ASSOCIATED(pw_pool))
      use_virial = .FALSE.
      IF (PRESENT(virial)) use_virial = virial%pv_calculate .AND. (.NOT. virial%pv_numer)
      CPASSERT(.NOT. (use_virial .AND. energy_only))
      IF (.NOT. energy_only) THEN
         CPASSERT(ASSOCIATED(vxc_rho))
      END IF
      nspin = SIZE(rho_r)
      grid => pw_pool%pw_grid
      nqs = dispersion_env%nqs
      rvv10 = dispersion_env%nl_type == vdw_nl_RVV10
      dims = grid%npts_local
      CPASSERT(PRODUCT(INT(dims, int_8)) <= HUGE(0))
      same_xc_grid = ASSOCIATED(xc_pw_pool)
      IF (same_xc_grid) same_xc_grid = ASSOCIATED(grid, xc_pw_pool%pw_grid) .AND. .NOT. grid%spherical
      CALL fft_get_config(ftype=fft_type_cur, a2a_sgl=single_precision, pstyle=plan_style)
      have_drho = .FALSE.
      IF (PRESENT(drho_tot)) have_drho = ALLOCATED(drho_tot) .AND. .NOT. single_precision
      direct = .FALSE.
      IF (PRESENT(rho_r_valid)) direct = rho_r_valid .AND. have_drho .AND. same_xc_grid .AND. nspin <= 2
      IF (direct) THEN
         DO ispin = 1, nspin
            IF (.NOT. ASSOCIATED(rho_r(ispin)%pw_grid, grid)) THEN
               direct = .FALSE.
            ELSE IF (PRODUCT(dims) > 0) THEN
               IF (ANY(LBOUND(rho_r(ispin)%array) /= grid%bounds_local(1, :)) .OR. &
                   ANY(UBOUND(rho_r(ispin)%array) /= grid%bounds_local(2, :))) direct = .FALSE.
            ELSE
               IF (SIZE(rho_r(ispin)%array) /= 0) direct = .FALSE.
            END IF
         END DO
      END IF

      ! Choose a spectral representation, not a different functional. The PW representation
      ! carries explicit G vectors for stress, skew cells, cutoffs and grid projection.
      half_z = vdw_half_z_supported(grid, para_env, dispersion_env%nl_type, fft_type_cur, single_precision) &
               .AND. same_xc_grid .AND. .NOT. use_virial
      flags = MERGE(1, 0, [half_z, direct, have_drho, cp2k_hpc_vdw_get_persist_ws() /= 0, &
                           cp2k_hpc_vdw_get_persist_thetas() /= 0])
      CALL grid%para%group%min(flags)
      half_z = flags(1) == 1
      have_drho = flags(3) == 1
      direct = half_z .AND. flags(2) == 1 .AND. have_drho
      plan => dispersion_env%r2c_plan
      paired = .FALSE.
      IF (half_z) THEN
         CALL vdw_r2c_plan_ensure(plan, grid, plan_style, nqs)
         dims = [grid%npts(3), grid%npts(2), plan%nx_loc]
         i = MERGE(1, 0, flags(4) == 1 .AND. vdw_r2c_can_batch_2ch(plan, nqs))
         CALL grid%para%group%min(i)
         paired = i == 1
         CALL vdw_r2c_ws_ensure(plan, paired)
         f => plan%fields
      ELSE
         f => local_fields
      END IF
      compact = half_z .AND. nqs <= 128
      CALL vdw_fields_ensure(f, dims, energy_only, compact)
      np = PRODUCT(dims)
      field(1:np) => f%field
      grad(1:np, 1:3) => f%grad
      q0(1:np) => f%q0
      IF (.NOT. compact) bins(1:np) => f%bins
      IF (.NOT. energy_only) THEN
         dq(1:np) => f%dq
         dg(1:np) => f%dg
         hpot(1:np) => f%hpot
      END IF

      ! The pointwise operations are independent of XYZ / ZYX order. Move pencil data
      ! once before the channel sweep and return only the resulting potential.
      CALL vdw_density(rho_r, rho_g, pw_pool, f, plan%layout, half_z, direct, have_drho, single_precision, drho_tot)
      CALL vdw_prepare_splines(f, dispersion_env, energy_only, compact)
      IF (rvv10) THEN
         beta = 0.03125_dp*(3.0_dp/dispersion_env%b_value**2)**0.75_dp
         factor = 1.0_dp/(3.0_dp*rootpi*dispersion_env%b_value**1.5_dp)/(pi**0.75_dp)
         ALLOCATE (amplitude(np))
         DO i = 1, np
            amplitude(i) = 0.0_dp
            IF (field(i) > epsr) amplitude(i) = factor*field(i)**0.75_dp
         END DO
      END IF

      ! Forward theta channels and contract in their native reciprocal layout.
      IF (half_z) THEN
         CALL vdw_r2c_shared_acquire(plan, grid, para_env, paired, sh_view)
         CALL vdw_r2c_fw_sweep(plan, dispersion_env, paired, f%q0, f%field, f%bins, f%bin8, &
                               plan%ws_pbuf, plan%ws_rr_h, plan%ws_sbuf_h, plan%ws_thetas_h, sh_view)
         CALL vdW_energy_half(plan%ws_thetas_h, plan, grid, dispersion_env, energy, energy_only)
      ELSE
         ALLOCATE (thetas_g(nqs))
         CALL pw_pool%create_pw(tmp_r)
         channel(1:np) => tmp_r%array
         DO i = 1, nqs
            IF (rvv10) THEN
               CALL spline_theta_channel(dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0, amplitude, bins, i, channel)
            ELSE
               CALL spline_theta_channel(dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0, field, bins, i, channel)
            END IF
            CALL pw_pool%create_pw(thetas_g(i))
            CALL pw_transfer(tmp_r, thetas_g(i))
         END DO
         IF (use_virial) THEN
            CALL vdW_energy(thetas_g, dispersion_env, energy, energy_only, virial)
         ELSE
            CALL vdW_energy(thetas_g, dispersion_env, energy, energy_only)
         END IF
      END IF
      IF (rvv10) THEN
         npoints = REAL(np, dp)
         CALL para_env%sum(npoints)
         energy = 0.5_dp*energy + beta*SUM(field)*grid%vol/npoints
      END IF
      IF (use_virial) THEN
         DO i = 1, 3
            virial%pv_xc(i, i) = virial%pv_xc(i, i) + energy
         END DO
      END IF
      CALL para_env%sum(energy)
      IF (rvv10) energy = energy*dispersion_env%scale_rvv10
      edispersion = energy

      IF (.NOT. energy_only) THEN
         ! For theta = A(rho) P(q0), weight the inverse channel by A' and
         ! both derivatives by A/A'. For rVV10, A = C rho^(3/4); DRSLL and
         ! LMKLL already include the corresponding factor rho in dq and dg.
         IF (rvv10) THEN
            DO i = 1, np
               amplitude(i) = 0.0_dp
               IF (field(i) <= epsr) CYCLE
               amplitude(i) = factor*0.75_dp/SQRT(SQRT(field(i)))
               dq(i) = dq(i)*(4.0_dp/3.0_dp)*field(i)
               dg(i) = dg(i)*(4.0_dp/3.0_dp)*field(i)
            END DO
         END IF
         IF (.NOT. compact) CALL spline_intervals_backward(dispersion_env%q_mesh, q0, bins)
         field = 0.0_dp
         hpot = 0.0_dp
         IF (half_z) THEN
            CALL vdw_r2c_bw_sweep(plan, dispersion_env, paired, f%q0, f%dq, f%dg, f%bins, f%bin8_bw, &
                                  plan%ws_thetas_h, plan%ws_sbuf_h, plan%ws_rr_h, plan%ws_pbuf, &
                                  f%field, f%hpot, sh_view)
            CALL vdw_plane_potential(plan, grid, paired, sh_view, vxc_rho, xc_div_handoff)
         ELSE
            DO i = 1, nqs
               CALL pw_transfer(thetas_g(i), tmp_r)
               CALL pw_pool%give_back_pw(thetas_g(i))
               IF (rvv10) channel = channel*amplitude
               CALL accumulate_vdw_potential(dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0, dq, dg, &
                                             bins, i, channel, field, hpot)
            END DO
            IF (use_virial) CALL vdw_gradient_stress(virial, hpot, grad, grid%dvol*MERGE(0.5_dp, 1.0_dp, rvv10))
            WHERE (q0 == dispersion_env%q_mesh(nqs)) hpot = 0.0_dp
            IF (rvv10) THEN
               field = (0.5_dp*field + beta)*dispersion_env%scale_rvv10
               hpot = 0.5_dp*dispersion_env%scale_rvv10*hpot
            END IF
            CALL vdw_pw_potential(pw_pool, xc_pw_pool, tmp_r, vxc_rho, grad, field, hpot, single_precision, same_xc_grid)
         END IF
      END IF

      IF (half_z) THEN
         CALL vdw_r2c_shared_release(sh_view)
         IF (flags(4) == 0) THEN
            CALL vdw_r2c_ws_release(plan)
         ELSE IF (flags(5) == 0) THEN
            CALL fftw_dealloc(plan%ws_thetas_h)
         END IF
      ELSE
         IF (energy_only) THEN
            DO i = 1, nqs
               CALL pw_pool%give_back_pw(thetas_g(i))
            END DO
         END IF
         CALL pw_pool%give_back_pw(tmp_r)
      END IF
      CALL timestop(handle)
   END SUBROUTINE calculate_dispersion_nonloc

! **************************************************************************************************
!> \brief The spectral layout is orthogonal to both the real-space rank grid and transport.
! **************************************************************************************************
   LOGICAL FUNCTION vdw_half_z_supported(grid, para_env, nl_type, fft_type_cur, single_precision) RESULT(ok)
      TYPE(pw_grid_type), INTENT(IN) :: grid
      TYPE(mp_para_env_type), INTENT(IN) :: para_env
      INTEGER, INTENT(IN) :: nl_type, fft_type_cur
      LOGICAL, INTENT(IN) :: single_precision
#if defined(__FFTW3) && !(defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW))
      INTEGER(int_8) :: nx_max

      ok = (fft_type_cur == 3) .AND. .NOT. single_precision .AND. &
           (nl_type == vdw_nl_DRSLL .OR. nl_type == vdw_nl_LMKLL) .AND. &
           grid%orthorhombic .AND. grid%grid_span == FULLSPACE .AND. .NOT. grid%spherical .AND. &
           grid%para%mode == PW_MODE_DISTRIBUTED .AND. grid%para%group%num_pe == para_env%num_pe
      IF (.NOT. ok) RETURN
      nx_max = (INT(grid%npts(1), int_8) + para_env%num_pe - 1)/para_env%num_pe
      IF (grid%para%group%num_pe_cart(2) == 1) nx_max = grid%npts_local(1)
      ok = nx_max*grid%npts(2)*grid%npts(3) <= HUGE(0) .AND. grid%npts_local(3) == grid%npts(3)
#else
      ok = .FALSE.
      MARK_USED(grid)
      MARK_USED(para_env)
      MARK_USED(nl_type)
      MARK_USED(fft_type_cur)
      MARK_USED(single_precision)
#endif
   END FUNCTION vdw_half_z_supported

   SUBROUTINE vdw_fields_ensure(f, dims, energy_only, compact)
      TYPE(vdw_fields_type), INTENT(INOUT) :: f
      INTEGER, INTENT(IN) :: dims(3)
      LOGICAL, INTENT(IN) :: energy_only, compact

      ASSOCIATE (n => dims(1), m => dims(2), k => dims(3))
         IF (.NOT. ALLOCATED(f%field)) THEN
            ALLOCATE (f%field(n, m, k), f%grad(n, m, k, 3), f%q0(n, m, k))
         END IF
         IF (compact) THEN
            IF (.NOT. ALLOCATED(f%bin8)) ALLOCATE (f%bin8(n, m, k))
            IF (.NOT. energy_only .AND. .NOT. ALLOCATED(f%bin8_bw)) ALLOCATE (f%bin8_bw(n, m, k))
         ELSE
            IF (.NOT. ALLOCATED(f%bins)) ALLOCATE (f%bins(n, m, k))
         END IF
         IF (.NOT. energy_only .AND. .NOT. ALLOCATED(f%dq)) THEN
            ALLOCATE (f%dq(n, m, k), f%dg(n, m, k), f%hpot(n, m, k))
         END IF
      END ASSOCIATE
   END SUBROUTINE vdw_fields_ensure

! **************************************************************************************************
!> \brief Prepare total density and gradients once, in the FFT plan's real-space order.
! **************************************************************************************************
   SUBROUTINE vdw_density(rho_r, rho_g, pool, f, layout, half_z, direct, have_drho, single_precision, drho_tot)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER :: rho_r
      TYPE(pw_c1d_gs_type), DIMENSION(:), POINTER :: rho_g
      TYPE(pw_pool_type), POINTER :: pool
      TYPE(vdw_fields_type), INTENT(INOUT) :: f
      TYPE(pw_plane_layout_type), INTENT(INOUT) :: layout
      LOGICAL, INTENT(IN) :: half_z, direct, have_drho, single_precision
      REAL(dp), ALLOCATABLE, TARGET, INTENT(INOUT), OPTIONAL :: drho_tot(:, :)

      INTEGER, PARAMETER :: nd(3, 3) = RESHAPE([1, 0, 0, 0, 1, 0, 0, 0, 1], [3, 3])
      INTEGER :: i, ispin, nx, ny, nz
      TYPE(pw_c1d_gs_type) :: tmp_g, total_g
      TYPE(pw_r3d_rs_type) :: tmp_r
      REAL(dp), CONTIGUOUS, POINTER :: xyz(:, :, :)

      nx = pool%pw_grid%npts_local(1)
      ny = pool%pw_grid%npts_local(2)
      nz = pool%pw_grid%npts_local(3)
      IF (direct) THEN
         IF (SIZE(rho_r) == 1) THEN
            CALL store_field(rho_r(1)%array, f%field)
         ELSE IF (layout%redistribute) THEN
            CALL pool%create_pw(tmp_r)
            tmp_r%array = rho_r(1)%array + rho_r(2)%array
            CALL store_field(tmp_r%array, f%field)
            CALL pool%give_back_pw(tmp_r)
         ELSE
            CALL transpose_xyz_sum2_to_zyx(nx, ny, nz, rho_r(1)%array, rho_r(2)%array, f%field)
         END IF
      ELSE
         CALL pool%create_pw(tmp_g)
         CALL pool%create_pw(tmp_r)
         IF (single_precision) THEN
            ! Preserve the rounding of each spin's single-precision exchange.
            f%field = 0.0_dp
            f%grad = 0.0_dp
            DO ispin = 1, SIZE(rho_g)
               CALL pw_transfer(rho_g(ispin), tmp_g)
               CALL pw_transfer(tmp_g, tmp_r)
               f%field = f%field + tmp_r%array
               DO i = 1, 3
                  CALL pw_transfer(rho_g(ispin), tmp_g)
                  CALL pw_derive(tmp_g, nd(:, i))
                  CALL pw_transfer(tmp_g, tmp_r)
                  f%grad(:, :, :, i) = f%grad(:, :, :, i) + tmp_r%array
               END DO
            END DO
         ELSE
            CALL pool%create_pw(total_g)
            CALL pw_transfer(rho_g(1), total_g)
            DO ispin = 2, SIZE(rho_g)
               CALL pw_transfer(rho_g(ispin), tmp_g)
               CALL pw_axpy(tmp_g, total_g)
            END DO
            CALL pw_transfer(total_g, tmp_r)
            CALL store_field(tmp_r%array, f%field)
            IF (.NOT. have_drho) THEN
               DO i = 1, 3
                  CALL pw_copy_derive(total_g, tmp_g, i)
                  CALL pw_transfer(tmp_g, tmp_r)
                  CALL store_field(tmp_r%array, f%grad(:, :, :, i))
               END DO
            END IF
            CALL pool%give_back_pw(total_g)
         END IF
         CALL pool%give_back_pw(tmp_g)
         CALL pool%give_back_pw(tmp_r)
      END IF
      IF (have_drho) THEN
         CPASSERT(SIZE(drho_tot, 1) == nx*ny*nz .AND. SIZE(drho_tot, 2) == 3)
         IF (half_z .AND. .NOT. layout%redistribute) THEN
            IF (nx > 0) CALL cp2k_vdw_transpose_xyz3_to_zyx3(nx, ny, nz, drho_tot(:, 1), drho_tot(:, 2), &
                                                             drho_tot(:, 3), f%grad(:, :, :, 1), &
                                                             f%grad(:, :, :, 2), f%grad(:, :, :, 3))
         ELSE
            DO i = 1, 3
               xyz(1:nx, 1:ny, 1:nz) => drho_tot(:, i)
               CALL store_field(xyz, f%grad(:, :, :, i))
            END DO
         END IF
         DEALLOCATE (drho_tot)
      END IF
   CONTAINS
      SUBROUTINE store_field(src, dst)
         REAL(dp), CONTIGUOUS, INTENT(IN) :: src(:, :, :)
         REAL(dp), CONTIGUOUS, INTENT(OUT) :: dst(:, :, :)

         IF (.NOT. half_z) THEN
            dst = src
         ELSE IF (layout%redistribute) THEN
            CALL pw_plane_gather(layout, pool%pw_grid%para%group, src, dst)
         ELSE
            CALL transpose_xyz_to_zyx(nx, ny, nz, src, dst)
         END IF
      END SUBROUTINE store_field
   END SUBROUTINE vdw_density

! **************************************************************************************************
!> \brief Evaluate q0 and its density-weighted derivatives before streaming the spline channels.
! **************************************************************************************************
   SUBROUTINE vdw_prepare_splines(f, env, energy_only, compact)
      TYPE(vdw_fields_type), TARGET, INTENT(INOUT) :: f
      TYPE(qs_dispersion_type), POINTER :: env
      LOGICAL, INTENT(IN) :: energy_only, compact

      INTEGER, PARAMETER :: chunk = 4096
      INTEGER :: i, last, np, nqs
      REAL(dp), CONTIGUOUS, POINTER :: rho(:), grad(:, :), q0(:), dq(:), dg(:)
      INTEGER(int_4), CONTIGUOUS, POINTER :: bins(:)
      INTEGER(C_INT8_T), CONTIGUOUS, POINTER :: fw(:), bw(:)
      REAL(dp) :: z_ab, unused_dq(1), unused_dg(1)
      INTEGER(C_INT8_T) :: unused_bin(1)

      np = SIZE(f%field)
      IF (np == 0) RETURN
      nqs = env%nqs
      rho(1:np) => f%field
      grad(1:np, 1:3) => f%grad
      q0(1:np) => f%q0
      IF (.NOT. energy_only) THEN
         dq(1:np) => f%dq
         dg(1:np) => f%dg
      END IF
      IF (env%nl_type == vdw_nl_RVV10) THEN
         IF (energy_only) THEN
            CALL get_q0_on_grid_eo_rvv10(rho, grad, q0, env)
         ELSE
            CALL get_q0_on_grid_rvv10(rho, grad, q0, dq, dg, env)
         END IF
      ELSE
         z_ab = MERGE(-0.8491_dp, -1.887_dp, env%nl_type == vdw_nl_DRSLL)
         IF (compact) THEN
            fw(1:np) => f%bin8
            IF (.NOT. energy_only) bw(1:np) => f%bin8_bw
!$OMP PARALLEL DO DEFAULT(NONE) SCHEDULE(DYNAMIC, 1) &
!$OMP             SHARED(np, nqs, env, z_ab, rho, grad, q0, dq, dg, fw, bw, energy_only) &
!$OMP             PRIVATE(i, last, unused_dq, unused_dg, unused_bin)
            DO i = 1, np, chunk
               last = i + MIN(chunk, np - i + 1) - 1
               IF (energy_only) THEN
                  CALL cp2k_hpc_vdw_q0_bin(last-i+1, nqs, 0, env%q_cut, env%q_min, z_ab, epsr, env%q_mesh, &
                                            rho(i:last), grad(i:last, 1), grad(i:last, 2), grad(i:last, 3), &
                                            q0(i:last), unused_dq, unused_dg, fw(i:last), unused_bin)
               ELSE
                  CALL cp2k_hpc_vdw_q0_bin(last-i+1, nqs, 1, env%q_cut, env%q_min, z_ab, epsr, env%q_mesh, &
                                            rho(i:last), grad(i:last, 1), grad(i:last, 2), grad(i:last, 3), &
                                            q0(i:last), dq(i:last), dg(i:last), fw(i:last), bw(i:last))
               END IF
            END DO
!$OMP END PARALLEL DO
         ELSE IF (energy_only) THEN
            CALL get_q0_on_grid_eo_vdw(rho, grad, q0, env)
         ELSE
            CALL get_q0_on_grid_vdw_contig(np, env%q_cut, env%q_min, z_ab, rho, grad(:, 1), grad(:, 2), &
                                           grad(:, 3), q0, dq, dg)
         END IF
      END IF
      IF (.NOT. compact) THEN
         bins(1:np) => f%bins
         CALL spline_intervals(env%q_mesh, q0, bins)
      END IF
   END SUBROUTINE vdw_prepare_splines

! **************************************************************************************************
!> \brief Stream one channel directly into the PW buffer, preserving the spline evaluation
!>        order also for transforms with single-precision communication.
! **************************************************************************************************
   SUBROUTINE spline_theta_channel(x, d2y_dx2, q0, amplitude, lower, channel, theta)
      REAL(dp), INTENT(IN)                               :: x(:), d2y_dx2(:, :), q0(:), amplitude(:)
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
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(x, d2y_dx2, q0, amplitude, lower, channel, theta, nx, x_end, dx_lo, dx2_6) &
!$OMP             PRIVATE(hi, lo, A, b, c, const, d, dx, value, y_hi, y_lo)
      DO i = 1, SIZE(q0)
         lo = lower(i)
         ! saturated q0 at the last knot: a = 0, b = 1, c = d = 0, so the spline is exactly 0 or 1
         IF (q0(i) == x_end .AND. lo == nx - 1) THEN
            value = MERGE(1.0_dp, 0.0_dp, channel == nx)
            theta(i) = value*amplitude(i)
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
         theta(i) = value*amplitude(i)
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE spline_theta_channel

! **************************************************************************************************
!> \brief Accumulate one inverse-transformed channel in ascending channel order.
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
         ! out of the potential, with no contribution to h_prefactor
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
         h_prefactor(i) = h_prefactor(i) + prefactor
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE accumulate_vdw_potential

! **************************************************************************************************
!> \brief Stress uses the unmasked gradient coefficient, before the saturated endpoint is removed.
! **************************************************************************************************
   SUBROUTINE vdw_gradient_stress(virial, hpot, grad, dvol)
      TYPE(virial_type), POINTER :: virial
      REAL(dp), INTENT(IN) :: hpot(:), grad(:, :), dvol

      INTEGER :: i, l, m
      REAL(dp) :: pv(3, 3)

      pv = 0.0_dp
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(hpot, grad, dvol) REDUCTION(+:pv) PRIVATE(i, l, m)
      DO i = 1, SIZE(hpot)
         IF (hpot(i) == 0.0_dp) CYCLE
         DO l = 1, 3
            DO m = 1, l
               pv(l, m) = pv(l, m) - hpot(i)*dvol*grad(i, l)*grad(i, m)
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO
      DO l = 1, 3
         DO m = 1, l
            virial%pv_xc(l, m) = virial%pv_xc(l, m) + pv(l, m)
            IF (m /= l) virial%pv_xc(m, l) = virial%pv_xc(l, m)
         END DO
      END DO
   END SUBROUTINE vdw_gradient_stress

! **************************************************************************************************
!> \brief Apply -div(hpot grad rho) with explicit G vectors and project onto the XC grid if required.
! **************************************************************************************************
   SUBROUTINE vdw_pw_potential(pw_pool, xc_pw_pool, tmp_r, vxc_rho, drho, potential, hpot, single_precision, same_xc_grid)
      TYPE(pw_pool_type), POINTER :: pw_pool, xc_pw_pool
      TYPE(pw_r3d_rs_type), INTENT(INOUT) :: tmp_r
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER :: vxc_rho
      REAL(dp), CONTIGUOUS, INTENT(IN) :: drho(:, :), potential(:), hpot(:)
      LOGICAL, INTENT(IN) :: single_precision, same_xc_grid

      INTEGER, PARAMETER :: nd(3, 3) = RESHAPE([1, 0, 0, 0, 1, 0, 0, 0, 1], [3, 3])
      INTEGER :: idir, ispin, np
      REAL(dp), CONTIGUOUS, POINTER :: tmp_r1d(:), vxc_r1d(:)
      TYPE(pw_c1d_gs_type) :: div_g, tmp_g, vxc_g
      TYPE(pw_r3d_rs_type) :: vxc_r

      np = SIZE(potential)
      tmp_r1d(1:np) => tmp_r%array
      CALL pw_pool%create_pw(tmp_g)
      IF (single_precision) THEN
         CALL pw_pool%create_pw(vxc_r)
         vxc_r1d(1:np) => vxc_r%array
         vxc_r1d = potential
      ELSE
         CALL pw_pool%create_pw(div_g)
         CALL pw_zero(div_g)
      END IF
      DO idir = 1, 3
         tmp_r1d = hpot*drho(:, idir)
         CALL pw_transfer(tmp_r, tmp_g)
         IF (single_precision) THEN
            CALL pw_derive(tmp_g, nd(:, idir))
            CALL pw_transfer(tmp_g, tmp_r)
            CALL pw_axpy(tmp_r, vxc_r, -1.0_dp)
         ELSE
            CALL pw_derive_axpy(tmp_g, div_g, idir, -1.0_dp)
         END IF
      END DO
      IF (single_precision) THEN
         CALL pw_transfer(vxc_r, tmp_g)
         CALL pw_pool%give_back_pw(vxc_r)
      ELSE
         CALL pw_transfer(div_g, tmp_r)
         CALL pw_pool%give_back_pw(div_g)
         tmp_r1d = potential + tmp_r1d
         IF (.NOT. same_xc_grid) CALL pw_transfer(tmp_r, tmp_g)
      END IF
      IF (single_precision .OR. .NOT. same_xc_grid) THEN
         CALL xc_pw_pool%create_pw(vxc_r)
         CALL xc_pw_pool%create_pw(vxc_g)
         CALL pw_transfer(tmp_g, vxc_g)
         CALL pw_transfer(vxc_g, vxc_r)
         DO ispin = 1, SIZE(vxc_rho)
            CALL pw_axpy(vxc_r, vxc_rho(ispin), 1.0_dp)
         END DO
         CALL xc_pw_pool%give_back_pw(vxc_r)
         CALL xc_pw_pool%give_back_pw(vxc_g)
      ELSE
         DO ispin = 1, SIZE(vxc_rho)
            CALL pw_axpy(tmp_r, vxc_rho(ispin), 1.0_dp)
         END DO
      END IF
      CALL pw_pool%give_back_pw(tmp_g)
   END SUBROUTINE vdw_pw_potential

! **************************************************************************************************
!> \brief Finish the gradient term and return to the caller's real-space layout once per spin-independent field.
! **************************************************************************************************
   SUBROUTINE vdw_plane_potential(plan, grid, paired, sh_view, vxc_rho, handoff)
      TYPE(vdw_r2c_plan_type), INTENT(INOUT) :: plan
      TYPE(pw_grid_type), INTENT(IN) :: grid
      LOGICAL, INTENT(IN) :: paired
      TYPE(vdw_r2c_shared_planes_type), INTENT(INOUT) :: sh_view
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER :: vxc_rho
      TYPE(xc_div_handoff_type), OPTIONAL, INTENT(IN) :: handoff

      INTEGER :: ispin
      LOGICAL :: uks
      REAL(dp), ALLOCATABLE :: local(:, :, :)

      ASSOCIATE (f => plan%fields, layout => plan%layout)
         uks = .FALSE.
         IF (PRESENT(handoff)) THEN
            IF (handoff%active) THEN
               CPASSERT(.NOT. layout%redistribute)
               IF (ASSOCIATED(handoff%f_tot) .AND. plan%nx_loc > 0) THEN
                  CALL cp2k_vdw_transpose_xyz_add_to_zyx(plan%nx_loc, plan%ny, plan%nz, handoff%f_tot, f%hpot)
               END IF
               uks = SIZE(vxc_rho) == 2 .AND. ASSOCIATED(handoff%flux_a(1)%array) .AND. &
                     ASSOCIATED(handoff%flux_b(1)%array)
            END IF
         END IF
         IF (uks) THEN
            CPASSERT(paired)
            CALL vdw_r2c_div_hpot_opt_uks(plan, grid, f%hpot, f%grad, f%field, handoff%flux_a, handoff%flux_b, &
                                          vxc_rho, sh_view=sh_view)
         ELSE
            CALL vdw_r2c_div_hpot_opt(plan, grid, f%hpot, f%grad, f%field, paired)
            IF (layout%redistribute) THEN
               ALLOCATE (local(grid%npts_local(1), grid%npts_local(2), grid%npts_local(3)))
               CALL pw_plane_scatter(layout, grid%para%group, f%field, local)
               DO ispin = 1, SIZE(vxc_rho)
                  vxc_rho(ispin)%array = vxc_rho(ispin)%array + local
               END DO
            ELSE
               CALL vdw_r2c_scatter_vxc(vxc_rho, f%field, plan%nx_loc, plan%ny, plan%nz, &
                                        grid%bounds_local(1, :), grid%bounds_local(2, :))
            END IF
         END IF
      END ASSOCIATE
   END SUBROUTINE vdw_plane_potential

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
                                                            nx_loc, ny, nz, nz_h, off_r, rem_r
      INTEGER(KIND=C_SIZE_T)                             :: eh_bytes
      INTEGER(KIND=int_8)                                :: cnt_8, disp_8, eh_elems, max_int4, &
                                                            nray_alloc_8, nray_tot_8
#if defined(__FFTW3)
      INTEGER(KIND=int_8)                                :: max_peer_cnt_8, max_tot_8
#endif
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

      nthreads = 1
!$    nthreads = MAX(1, omp_get_max_threads())

      ! Each rank compares its own PW box. The collective rebuild decision covers
      ! the whole rank-ordered table, including changes that preserve slab sizes.
      need_rebuild = .NOT. plan%valid
      IF (.NOT. need_rebuild) THEN
         need_rebuild = (plan%nx /= nx) .OR. (plan%ny /= ny) .OR. (plan%nz /= nz) .OR. &
                        (plan%num_pe /= num_pe) .OR. (plan%my_pos /= my_pos) .OR. &
                        (plan%nthreads /= nthreads) .OR. (plan%plan_style /= plan_style) .OR. &
                        (plan%group /= grid%para%group) .OR. (plan%nqs /= nqs) .OR. &
                        ANY(plan%local_box /= grid%para%bo(:, :, my_pos, 1))
      END IF

      k_cand = MERGE(1, 0, need_rebuild)
      CALL grid%para%group%max(k_cand)
      need_rebuild = (k_cand /= 0)

      IF (.NOT. need_rebuild) THEN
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
      plan%nqs = nqs
      plan%local_box = grid%para%bo(:, :, my_pos, 1)
      CALL pw_plane_layout_init(plan%layout, grid%npts, grid%para%bo(:, :, :, 1), my_pos)
      nx_loc = plan%layout%nx_loc
      plan%nx_loc = nx_loc
      plan%x_off_loc = plan%layout%x_off

      ALLOCATE (plan%x_cnt(0:num_pe - 1), plan%x_off(0:num_pe - 1))
      CALL grid%para%group%allgather(nx_loc, plan%x_cnt)
      CALL grid%para%group%allgather(plan%x_off_loc, plan%x_off)
      CPASSERT(SUM(plan%x_cnt) == nx)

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
!> \brief Shared Stage 8 helper: validate bounds and scatter transposed potential_t into vxc_rho.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_scatter_vxc(vxc_rho, potential_t, nx_loc, ny, nz, lo, hi)
      TYPE(pw_r3d_rs_type), DIMENSION(:), POINTER        :: vxc_rho
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: potential_t
      INTEGER, INTENT(IN)                                :: nx_loc, ny, nz
      INTEGER, DIMENSION(:), INTENT(IN)                  :: lo, hi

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
!> \brief Collectively acquire a transient natural shared-plane buffer for one vdW calculation.
!> \param plan cached R2C plan
!> \param grid plane-wave grid owning the exchange context
!> \param para_env parallel environment for communicator consistency check
!> \param use_2ch whether 2-channel batched execution is enabled
!> \param sh_view transient shared-plane view (null planes on fallback)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_shared_acquire(plan, grid, para_env, use_2ch, sh_view)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      TYPE(mp_para_env_type), INTENT(IN)                 :: para_env
      LOGICAL, INTENT(IN)                                :: use_2ch
      TYPE(vdw_r2c_shared_planes_type), INTENT(OUT)      :: sh_view

      INTEGER(KIND=int_8)                                :: nelem_8, nray_tot_8, nx_8, ny_8, &
                                                            nz_h_8, pitch_8
      LOGICAL                                            :: eligible

      eligible = use_2ch .AND. plan%valid .AND. (plan%k_eff == 2) .AND. &
                 (grid%para%mode == PW_MODE_DISTRIBUTED) .AND. &
                 (plan%group == grid%para%group) .AND. &
                 (plan%group%num_pe == para_env%num_pe) .AND. &
                 (plan%nx == grid%npts(1)) .AND. &
                 (plan%ny == grid%npts(2)) .AND. &
                 (plan%nz == grid%npts(3)) .AND. &
                 ASSOCIATED(grid%para%exchange)

      nx_8 = INT(plan%nx, KIND=int_8)
      ny_8 = INT(plan%ny, KIND=int_8)
      nz_h_8 = INT(plan%nz_h, KIND=int_8)
      nray_tot_8 = 0_int_8
      pitch_8 = 0_int_8
      nelem_8 = 0_int_8

      IF (eligible) THEN
         IF (nx_8 <= 0_int_8 .OR. ny_8 <= 0_int_8 .OR. nz_h_8 <= 0_int_8) THEN
            eligible = .FALSE.
         ELSE IF (ny_8 > (HUGE(0_int_8) - 7_int_8)/nz_h_8) THEN
            eligible = .FALSE.
         ELSE
            nray_tot_8 = ny_8*nz_h_8
            pitch_8 = ((nray_tot_8 + 3_int_8)/4_int_8)*4_int_8 + 4_int_8
            IF (pitch_8 > (HUGE(0_int_8)/32_int_8)/nx_8) THEN
               eligible = .FALSE.
            ELSE
               nelem_8 = 2_int_8*pitch_8*nx_8
            END IF
         END IF
      END IF
      IF (eligible .AND. plan%nx_loc > 0) THEN
         eligible = (plan%x_off_loc >= 0) .AND. &
                    (INT(plan%x_off_loc, KIND=int_8) + INT(plan%nx_loc, KIND=int_8) <= nx_8)
      END IF
      IF (eligible .AND. plan%nray_loc > 0) THEN
         eligible = (plan%ray_off(plan%my_pos) >= 0) .AND. &
                    (INT(plan%ray_off(plan%my_pos), KIND=int_8) + INT(plan%nray_loc, KIND=int_8) <= nray_tot_8)
      END IF

      ! The exchange collectively rejects any zero or mismatched extent.
      IF (.NOT. eligible) nelem_8 = 0_int_8
      sh_view%work => grid%para%exchange
      CALL pw_exchange_acquire(sh_view%work, nelem_8, sh_view%planes)
      IF (ASSOCIATED(sh_view%planes)) sh_view%pitch = pitch_8
   END SUBROUTINE vdw_r2c_shared_acquire

! **************************************************************************************************
!> \brief Collectively release a transient natural shared-plane buffer if acquired.
!> \param sh_view transient shared-plane view
! **************************************************************************************************
   SUBROUTINE vdw_r2c_shared_release(sh_view)
      TYPE(vdw_r2c_shared_planes_type), INTENT(INOUT)    :: sh_view

      IF (ASSOCIATED(sh_view%planes)) CALL pw_exchange_release(sh_view%work, sh_view%planes)
      NULLIFY (sh_view%work)
      sh_view%pitch = 0_int_8
   END SUBROUTINE vdw_r2c_shared_release

! **************************************************************************************************
!> \brief Chunked B=16 forward 1D X-FFT for K=2 contiguous [ix][k_ch][ray] layout.
!> \param plan cached R2C plan
!> \param sbuf_h address of the first owned ray in [ix][k_ch][ray] storage
!> \param g_2d_0 half-spectrum output for channel 0 (nx, nray_alloc)
!> \param g_2d_1 half-spectrum output for channel 1 (nx, nray_alloc)
!> \param pitch_in optional 64-bit complex stride (defaults to plan%pitch_loc)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_x_fw_2ch(plan, sbuf_h, g_2d_0, g_2d_1, pitch_in)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      TYPE(C_PTR), INTENT(IN)                            :: sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d_0, g_2d_1
      INTEGER(KIND=int_8), INTENT(IN), OPTIONAL          :: pitch_in

#if defined(__FFTW3)
      INTEGER                                            :: ichunk, nb, nchunks, r0, tid
      INTEGER(KIND=int_8)                                :: pitch_loc
      TYPE(C_PTR)                                        :: p_x

      IF (plan%nray_loc <= 0) RETURN
      IF (PRESENT(pitch_in)) THEN
         pitch_loc = pitch_in
      ELSE
         pitch_loc = INT(plan%pitch_loc, KIND=int_8)
      END IF
      nchunks = (plan%nray_loc + 15)/16
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, sbuf_h, g_2d_0, g_2d_1, pitch_loc, nchunks) &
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
                                             INT(pitch_loc, KIND=C_INT64_T), &
                                             INT(r0, KIND=C_INT), INT(nb, KIND=C_INT), &
                                             2_C_INT, 0_C_INT, p_x, sbuf_h, g_2d_0, &
                                             plan%x_scratch_a(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_fw_chunk_contig(INT(plan%nx, KIND=C_INT), &
                                             INT(pitch_loc, KIND=C_INT64_T), &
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
      MARK_USED(pitch_in)
      CPABORT("vdw_r2c_x_fw_2ch requires FFTW3")
#endif
   END SUBROUTINE vdw_r2c_x_fw_2ch

! **************************************************************************************************
!> \brief Chunked B=16 backward 1D X-FFT for K=2 contiguous [ix][k_ch][ray] into sbuf_h.
!> \param plan cached R2C plan
!> \param g_2d_0 half-spectrum input for channel 0 (nx, nray_alloc), preserved read-only
!> \param g_2d_1 half-spectrum input for channel 1 (nx, nray_alloc), preserved read-only
!> \param sbuf_h address of the first owned ray in [ix][k_ch][ray] storage
!> \param pitch_in optional 64-bit complex stride (defaults to plan%pitch_loc)
!> \param zero_pad whether to zero trailing ray padding [nray_loc, pitch_loc) (default .TRUE.)
! **************************************************************************************************
   SUBROUTINE vdw_r2c_x_bw_2ch(plan, g_2d_0, g_2d_1, sbuf_h, pitch_in, zero_pad)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(IN)                     :: g_2d_0, g_2d_1
      TYPE(C_PTR), INTENT(IN)                            :: sbuf_h
      INTEGER(KIND=int_8), INTENT(IN), OPTIONAL          :: pitch_in
      LOGICAL, INTENT(IN), OPTIONAL                      :: zero_pad

#if defined(__FFTW3)
      INTEGER                                            :: ichunk, nb, nchunks, nray_loc, nx, &
                                                            r0, tid
      INTEGER(KIND=C_INT)                                :: zero_pad_c
      INTEGER(KIND=int_8)                                :: pitch_loc
      TYPE(C_PTR)                                        :: p_x

      nray_loc = plan%nray_loc
      IF (nray_loc <= 0) RETURN
      nx = plan%nx
      IF (PRESENT(pitch_in)) THEN
         pitch_loc = pitch_in
      ELSE
         pitch_loc = INT(plan%pitch_loc, KIND=int_8)
      END IF
      zero_pad_c = 1_C_INT
      IF (PRESENT(zero_pad)) THEN
         IF (.NOT. zero_pad) zero_pad_c = 0_C_INT
      END IF
      nchunks = (nray_loc + 15)/16
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, g_2d_0, g_2d_1, sbuf_h, nray_loc, nx, pitch_loc, zero_pad_c, nchunks) &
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
                                             INT(pitch_loc, KIND=C_INT64_T), INT(r0, KIND=C_INT), &
                                             INT(nb, KIND=C_INT), 2_C_INT, 0_C_INT, zero_pad_c, &
                                             p_x, g_2d_0, sbuf_h, plan%x_scratch_a(:, :, tid + 1), &
                                             plan%x_scratch_b(:, :, tid + 1))
         CALL cp2k_vdw_x_fft_bw_chunk_contig(INT(nx, KIND=C_INT), INT(nray_loc, KIND=C_INT), &
                                             INT(pitch_loc, KIND=C_INT64_T), INT(r0, KIND=C_INT), &
                                             INT(nb, KIND=C_INT), 2_C_INT, 1_C_INT, zero_pad_c, &
                                             p_x, g_2d_1, sbuf_h, plan%x_scratch_a(:, :, tid + 1), &
                                             plan%x_scratch_b(:, :, tid + 1))
      END DO
!$OMP END DO
!$OMP END PARALLEL
#else
      MARK_USED(plan)
      MARK_USED(g_2d_0)
      MARK_USED(g_2d_1)
      MARK_USED(sbuf_h)
      MARK_USED(pitch_in)
      MARK_USED(zero_pad)
      CPABORT("vdw_r2c_x_bw_2ch requires FFTW3")
#endif
   END SUBROUTINE vdw_r2c_x_bw_2ch

! **************************************************************************************************
!> \brief Shared helper for 2-channel backward X-FFT + collective plane exchange.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_bw_2ch_exchange(plan, g_2d_0, g_2d_1, sbuf_h, rr_h, sh_view)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(IN)                     :: g_2d_0, g_2d_1
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, TARGET, &
         DIMENSION(:), INTENT(INOUT)                     :: sbuf_h, rr_h
      TYPE(vdw_r2c_shared_planes_type), INTENT(INOUT), &
         OPTIONAL                                        :: sh_view

      LOGICAL                                            :: use_shared

      use_shared = .FALSE.
      IF (PRESENT(sh_view)) use_shared = ASSOCIATED(sh_view%planes)

      IF (use_shared) THEN
         IF (plan%nray_loc > 0) THEN
            ! A Fortran section from this ray to the end overlaps other owners.
            ! ifx can copy that whole section back, undoing their writes. Pass
            ! only the address; the X kernel visits nray_loc rays per plane.
            CALL vdw_r2c_x_bw_2ch(plan, g_2d_0, g_2d_1, &
                                  C_LOC(sh_view%planes(1_int_8 + plan%ray_off(plan%my_pos))), &
                                  pitch_in=sh_view%pitch, zero_pad=.FALSE.)
         END IF
         CALL pw_exchange_sync(sh_view%work)
      ELSE
         IF (plan%nray_loc > 0) THEN
            CALL vdw_r2c_x_bw_2ch(plan, g_2d_0, g_2d_1, C_LOC(sbuf_h(1)))
         END IF
         CALL plan%group%alltoall(sbuf_h, plan%rcount_k2, plan%rdispl_k2, &
                                  rr_h, plan%scount_k2, plan%sdispl_k2)
      END IF
   END SUBROUTINE vdw_r2c_bw_2ch_exchange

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
                             channel, pbuf, rr_h, sbuf_h, g_2d_0, g_2d_1, sh_view)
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
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, TARGET, &
         DIMENSION(:), INTENT(INOUT)                     :: rr_h, sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: g_2d_0, g_2d_1
      TYPE(vdw_r2c_shared_planes_type), INTENT(INOUT), &
         OPTIONAL                                        :: sh_view

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_fw_2ch'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat, planes
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER                                            :: handle, ix, lo, n_plane, nqs, num_pe, &
                                                            nx_loc, ny, nz, nz_h, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_h_c, ray_off_c, &
                                                            sdispl_c
      INTEGER(KIND=int_8)                                :: ix_glob0, n_cplane_8, off0, off1, &
                                                            pitch_8
      LOGICAL                                            :: use_bin8, use_shared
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
      n_cplane_8 = INT(nz_h, KIND=int_8)*INT(ny, KIND=int_8)
      DO lo = 1, nqs
         q_mesh_loc(lo) = q_mesh(lo)
         d2y_ch0(lo) = d2y_dx2(channel, lo)
         d2y_ch1(lo) = d2y_dx2(channel + 1, lo)
      END DO

      use_shared = .FALSE.
      IF (PRESENT(sh_view)) use_shared = ASSOCIATED(sh_view%planes)
      NULLIFY (planes)
      pitch_8 = 0_int_8
      IF (use_shared) THEN
         planes => sh_view%planes
         pitch_8 = sh_view%pitch
      END IF

      IF (nx_loc > 0) THEN
         IF (.NOT. use_shared) THEN
            nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
            pitch_h_c(:) = INT(plan%pitch_h(:), KIND=C_INT)
            ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
            sdispl_c(:) = INT(plan%sdispl(:), KIND=C_INT)
         END IF
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, q_mesh_loc, d2y_ch0, d2y_ch1, q0_t, rho_t, spline_bin_t, &
!$OMP                 spline_bin8_t, use_bin8, channel, pbuf, rr_h, planes, pitch_8, &
!$OMP                 n_cplane_8, use_shared, nx_loc, ny, nz_h, n_plane, num_pe, nqs, &
!$OMP                 nray_h_c, pitch_h_c, ray_off_c, sdispl_c) &
!$OMP          PRIVATE(tid, r_pl, r_pl2, c_pl, c_flat, ix, ix_glob0, off0, off1)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => pbuf(tid)%r_pl
         r_pl2 => pbuf(tid)%r_pl2
         IF (.NOT. use_shared) THEN
            c_pl => pbuf(tid)%c_pl
            c_flat(1:nz_h*ny) => c_pl
         END IF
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
            IF (use_shared) THEN
               ix_glob0 = INT(plan%x_off_loc, KIND=int_8) + INT(ix - 1, KIND=int_8)
               off0 = (2_int_8*ix_glob0)*pitch_8
               off1 = off0 + pitch_8
               c_pl(1:nz_h, 1:ny) => planes(off0 + 1_int_8:off0 + n_cplane_8)
               CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl, c_pl)
               c_pl(1:nz_h, 1:ny) => planes(off1 + 1_int_8:off1 + n_cplane_8)
               CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl2, c_pl)
            ELSE
               CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl, c_pl)
               CALL cp2k_vdw_pack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                               2_C_INT, 0_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                               sdispl_c, c_flat, rr_h)
               CALL fftw3_execute_r2c_2d(plan%plan_r2c_2d, r_pl2, c_pl)
               CALL cp2k_vdw_pack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                               2_C_INT, 1_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                               sdispl_c, c_flat, rr_h)
            END IF
         END DO
!$OMP END DO
!$OMP END PARALLEL
      END IF

      IF (use_shared) THEN
         CALL pw_exchange_sync(sh_view%work)
         IF (plan%nray_loc > 0) THEN
            CALL vdw_r2c_x_fw_2ch(plan, &
                                  C_LOC(planes(1_int_8 + plan%ray_off(plan%my_pos))), &
                                  g_2d_0, g_2d_1, pitch_in=pitch_8)
         END IF
         CALL pw_exchange_sync(sh_view%work)
      ELSE
         CALL plan%group%alltoall(rr_h, plan%scount_k2, plan%sdispl_k2, &
                                  sbuf_h, plan%rcount_k2, plan%rdispl_k2)
         IF (plan%nray_loc > 0) THEN
            CALL vdw_r2c_x_fw_2ch(plan, C_LOC(sbuf_h(1)), g_2d_0, g_2d_1)
         END IF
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
!> \param sh_view optional active shared-plane view
! **************************************************************************************************
   SUBROUTINE vdw_r2c_bw_2ch(plan, q_mesh, d2y_dx2, q0_t, dq0_drho_t, dq0_dgradrho_t, &
                             spline_bin_t, spline_bin8_t, channel, g_2d_0, g_2d_1, sbuf_h, rr_h, &
                             pbuf, potential_t, hpot_t, sh_view)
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
      TYPE(vdw_r2c_shared_planes_type), INTENT(INOUT), &
         OPTIONAL                                        :: sh_view

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_bw_2ch'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat, planes
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER                                            :: handle, ix, lo, n_plane, nqs, &
                                                            num_pe, nx_loc, ny, nz, nz_h, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_h_c, ray_off_c, &
                                                            sdispl_c
      INTEGER(KIND=int_8)                                :: ix_glob0, n_cplane_8, off0, off1, &
                                                            pitch_8
      LOGICAL                                            :: use_bin8, use_shared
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
      n_cplane_8 = INT(nz_h, KIND=int_8)*INT(ny, KIND=int_8)
      DO lo = 1, nqs
         q_mesh_loc(lo) = q_mesh(lo)
         d2y_ch0(lo) = d2y_dx2(channel, lo)
         d2y_ch1(lo) = d2y_dx2(channel + 1, lo)
      END DO

      use_shared = .FALSE.
      IF (PRESENT(sh_view)) use_shared = ASSOCIATED(sh_view%planes)
      NULLIFY (planes)
      pitch_8 = 0_int_8
      IF (use_shared) THEN
         planes => sh_view%planes
         pitch_8 = sh_view%pitch
      END IF

      CALL vdw_r2c_bw_2ch_exchange(plan, g_2d_0, g_2d_1, sbuf_h, rr_h, sh_view=sh_view)

      IF (nx_loc > 0) THEN
         IF (.NOT. use_shared) THEN
            nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
            pitch_h_c(:) = INT(plan%pitch_h(:), KIND=C_INT)
            ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
            sdispl_c(:) = INT(plan%sdispl(:), KIND=C_INT)
         END IF
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, q_mesh_loc, d2y_ch0, d2y_ch1, q0_t, dq0_drho_t, dq0_dgradrho_t, &
!$OMP                 spline_bin_t, spline_bin8_t, use_bin8, channel, rr_h, pbuf, potential_t, &
!$OMP                 hpot_t, planes, pitch_8, n_cplane_8, use_shared, nx_loc, ny, nz_h, &
!$OMP                 n_plane, num_pe, nqs, nray_h_c, pitch_h_c, ray_off_c, sdispl_c) &
!$OMP          PRIVATE(tid, r_pl, r_pl2, c_pl, c_flat, ix, ix_glob0, off0, off1)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => pbuf(tid)%r_pl
         r_pl2 => pbuf(tid)%r_pl2
         c_pl => pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            IF (use_shared) THEN
               ix_glob0 = INT(plan%x_off_loc, KIND=int_8) + INT(ix - 1, KIND=int_8)
               off0 = (2_int_8*ix_glob0)*pitch_8
               off1 = off0 + pitch_8
               c_flat(1:n_cplane_8) = planes(off0 + 1_int_8:off0 + n_cplane_8)
               CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl)
               c_flat(1:n_cplane_8) = planes(off1 + 1_int_8:off1 + n_cplane_8)
               CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl2)
            ELSE
               CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                                 2_C_INT, 0_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                                 sdispl_c, rr_h, c_flat)
               CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl)
               CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                                 2_C_INT, 1_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                                 sdispl_c, rr_h, c_flat)
               CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl2)
            END IF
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
      IF (use_shared) CALL pw_exchange_sync(sh_view%work)

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_bw_2ch

! **************************************************************************************************
!> \brief Unified forward theta channel sweep: paired 2ch batches with 1ch tail/memory fallback.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_fw_sweep(plan, dispersion_env, use_2ch, q0_t, rho_t, spline_bin_t, &
                               spline_bin8_t, pbuf, rr_h, sbuf_h, thetas_h, sh_view)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      TYPE(qs_dispersion_type), INTENT(IN)               :: dispersion_env
      LOGICAL, INTENT(IN)                                :: use_2ch
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: q0_t, rho_t
      INTEGER(int_4), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: spline_bin_t
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :), INTENT(IN)                  :: spline_bin8_t
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: rr_h, sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :, :), INTENT(INOUT)               :: thetas_h
      TYPE(vdw_r2c_shared_planes_type), INTENT(INOUT), &
         OPTIONAL                                        :: sh_view

      INTEGER                                            :: i, nqs, step_ch

      nqs = dispersion_env%nqs
      step_ch = MERGE(2, 1, use_2ch)
      DO i = 1, nqs, step_ch
         IF (use_2ch .AND. i + 1 <= nqs) THEN
            CALL vdw_r2c_fw_2ch(plan, dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0_t, &
                                rho_t, spline_bin_t, spline_bin8_t, i, pbuf, rr_h, sbuf_h, &
                                thetas_h(:, :, i), thetas_h(:, :, i + 1), sh_view=sh_view)
         ELSE
            CALL vdw_r2c_fw_1ch(plan, dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0_t, &
                                rho_t, spline_bin_t, spline_bin8_t, i, pbuf, rr_h, sbuf_h, &
                                thetas_h(:, :, i))
         END IF
      END DO
   END SUBROUTINE vdw_r2c_fw_sweep

! **************************************************************************************************
!> \brief Unified backward potential/hpot sweep: paired 2ch batches with 1ch tail/memory fallback.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_bw_sweep(plan, dispersion_env, use_2ch, q0_t, dq0_drho_t, dq0_dgradrho_t, &
                               spline_bin_t, spline_bin8_t, thetas_h, sbuf_h, rr_h, pbuf, &
                               potential_t, hpot_t, sh_view)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      TYPE(qs_dispersion_type), INTENT(IN)               :: dispersion_env
      LOGICAL, INTENT(IN)                                :: use_2ch
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: q0_t, dq0_drho_t, dq0_dgradrho_t
      INTEGER(int_4), ALLOCATABLE, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: spline_bin_t
      INTEGER(KIND=C_INT8_T), ALLOCATABLE, &
         DIMENSION(:, :, :), INTENT(IN)                  :: spline_bin8_t
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :, :), INTENT(INOUT)               :: thetas_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: sbuf_h, rr_h
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: potential_t, hpot_t
      TYPE(vdw_r2c_shared_planes_type), INTENT(INOUT), &
         OPTIONAL                                        :: sh_view

      INTEGER                                            :: i, nqs, step_ch

      nqs = dispersion_env%nqs
      step_ch = MERGE(2, 1, use_2ch)
      DO i = 1, nqs, step_ch
         IF (use_2ch .AND. i + 1 <= nqs) THEN
            CALL vdw_r2c_bw_2ch(plan, dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0_t, &
                                dq0_drho_t, dq0_dgradrho_t, spline_bin_t, spline_bin8_t, i, &
                                thetas_h(:, :, i), thetas_h(:, :, i + 1), sbuf_h, rr_h, pbuf, &
                                potential_t, hpot_t, sh_view=sh_view)
         ELSE
            CALL vdw_r2c_bw_1ch(plan, dispersion_env%q_mesh, dispersion_env%d2y_dx2, q0_t, &
                                dq0_drho_t, dq0_dgradrho_t, spline_bin_t, spline_bin8_t, i, &
                                thetas_h(:, :, i), sbuf_h, rr_h, pbuf, potential_t, hpot_t)
         END IF
      END DO
   END SUBROUTINE vdw_r2c_bw_sweep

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
                               div_h, tmp_h)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      REAL(KIND=dp), DIMENSION(:, :, :), INTENT(IN)      :: hpot_t
      REAL(KIND=dp), DIMENSION(:, :, :, :), INTENT(IN)   :: drho_t
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: potential_t
      TYPE(r2c_plane_buf_type), DIMENSION(0:), &
         INTENT(INOUT)                                   :: pbuf
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), INTENT(INOUT)                     :: rr_h, sbuf_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: div_h, tmp_h

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_div_hpot'

      COMPLEX(KIND=C_DOUBLE_COMPLEX)                     :: z
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl
      INTEGER :: base, g_ray, handle, idir, ip, iray, ix, iy, iy0, iz, iz_h0, j, kx, kx_eff, ky, &
         ky_eff, kz_eff, nr, nray_loc, num_pe, nx, nx_loc, ny, nyq_x, nyq_y, nyq_z, nz, nz_h, &
         ray_off_loc, ro, tid
      INTEGER(KIND=int_8)                                :: ngpts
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
!> \brief Cache the lower spline interval index for each real-space grid point, with the
!>        forward convention: x(lower) < q0 <= x(lower + 1).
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
!> \brief Turn the intervals of spline_intervals into the inverse convention,
!>        x(lower) <= q0 < x(lower + 1), which is what its bisection gives: the two differ
!>        only for q0 at an interior knot (one interval to the right) and for NaN (last interval).
!> \param x Spline knots
!> \param q0 Values to interpolate
!> \param lower Lower interval index from spline_intervals on entry, for the inverse sweep on exit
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
!> \param use_2ch whether paired channels and tiled divergence fit in MPI counts
! **************************************************************************************************
   SUBROUTINE vdw_r2c_ws_ensure(plan, use_2ch)
      TYPE(vdw_r2c_plan_type), INTENT(INOUT) :: plan
      LOGICAL, INTENT(IN) :: use_2ch

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_ws_ensure'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: ta, tb
      INTEGER                                            :: bmax, handle, nx, nx_loc, ny, nz, &
                                                            nz_h, req_rr, req_sbuf, tid
      LOGICAL                                            :: need_pbuf_rebuild

      CALL timeset(routineN, handle)

      nx = plan%nx
      nx_loc = plan%nx_loc
      ny = plan%ny
      nz = plan%nz
      nz_h = plan%nz_h
      bmax = MERGE(2, 1, use_2ch)

      ! 2. Persistent thread-local 2D plane + L2-hot 3-dir ray-tile scratch buffers
      need_pbuf_rebuild = (.NOT. ALLOCATED(plan%ws_pbuf)) .OR. (plan%ws_batch < bmax)
      IF ((.NOT. need_pbuf_rebuild) .AND. use_2ch .AND. nx_loc > 0) THEN
         IF (.NOT. ASSOCIATED(plan%ws_pbuf(0)%r_pl2)) need_pbuf_rebuild = .TRUE.
      END IF
      IF ((.NOT. need_pbuf_rebuild) .AND. use_2ch .AND. plan%nray_loc > 0) THEN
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
               IF (use_2ch) THEN
                  CALL fftw_alloc(plan%ws_pbuf(tid)%r_pl2, [nz, ny])
                  IF (.NOT. ASSOCIATED(plan%ws_pbuf(tid)%r_pl2)) &
                     CPABORT("fftw_alloc failed for vdW persistent r_pl2 buffer")
               END IF
               CALL fftw_alloc(plan%ws_pbuf(tid)%c_pl, [nz_h, ny])
               IF (.NOT. ASSOCIATED(plan%ws_pbuf(tid)%c_pl)) &
                  CPABORT("fftw_alloc failed for vdW persistent c_pl buffer")
            END IF
            IF (plan%nray_loc > 0 .AND. use_2ch) THEN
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

      ! 3. Persistent MPI Alltoall buffers (sized for Hybrid K=2 and 3-dir div_hpot)
      IF (use_2ch) THEN
         req_rr = MAX(1, MAX(MAX(plan%k_eff, 1)*plan%send_total, 3*plan%send_total_rt))
         req_sbuf = MAX(1, MAX(MAX(plan%k_eff, 1)*plan%recv_total, 3*plan%recv_total_rt))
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
      IF (use_2ch .AND. plan%nray_loc > 0) THEN
         IF (.NOT. C_ASSOCIATED(plan%plan_x_fw_b3)) THEN
            ta => plan%ws_pbuf(0)%x_tmp_a
            tb => plan%ws_pbuf(0)%x_tmp_b
            ta = z_zero; tb = z_zero
            CALL fftw3_create_plan_1dm_contig(plan%plan_x_fw_b3, nx, 3*plan%r_tile, &
                                              ta, tb, +1, plan%plan_style)
         END IF
      END IF

      ! 5. Half-spectrum G-space channel_outer storage
      IF (.NOT. ASSOCIATED(plan%ws_thetas_h)) THEN
         CALL fftw_alloc(plan%ws_thetas_h, [nx, plan%nray_alloc, plan%nqs])
         IF (.NOT. ASSOCIATED(plan%ws_thetas_h)) &
            CPABORT("fftw_alloc failed for vdW ws_thetas_h buffer")
      END IF

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_ws_ensure

! **************************************************************************************************
!> \brief Ray-tiled 3-dir X-FFT + (-i * g) divergence accumulation into div_h.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_div_hpot_ray_accum(plan, grid, div_h)
      TYPE(vdw_r2c_plan_type), INTENT(IN)                :: plan
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), INTENT(INOUT)                  :: div_h

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: ta, tb
      INTEGER                                            :: ir0, it, j, nray_loc, nrt_loc, nx, ny, &
                                                            nyq_x, nyq_y, nyq_z, nz, nz_h, r_tile, &
                                                            ray_off_self, rcur, tid
      INTEGER(KIND=int_8)                                :: ngpts
      REAL(KIND=dp)                                      :: b_vec(3, 3), inv_N

      nrt_loc = plan%nrt_loc
      IF (nrt_loc <= 0) RETURN

      nx = plan%nx; ny = plan%ny; nz = plan%nz; nz_h = plan%nz_h
      nray_loc = plan%nray_loc; r_tile = plan%r_tile
      ray_off_self = plan%ray_off(plan%my_pos)
      ngpts = INT(nx, KIND=int_8)*INT(ny, KIND=int_8)*INT(nz, KIND=int_8)
      inv_N = 1.0_dp/REAL(ngpts, KIND=dp)
      DO j = 1, 3
         b_vec(:, j) = twopi*grid%dh_inv(j, :)/REAL(grid%npts(j), KIND=dp)
      END DO
      nyq_x = MERGE(-nx/2, HUGE(1), MOD(nx, 2) == 0)
      nyq_y = MERGE(-ny/2, HUGE(1), MOD(ny, 2) == 0)
      nyq_z = MERGE(nz/2, HUGE(1), MOD(nz, 2) == 0)

!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, nx, ny, nz_h, nray_loc, nrt_loc, r_tile, ray_off_self, &
!$OMP                 nyq_x, nyq_y, nyq_z, b_vec, inv_N, div_h) &
!$OMP          PRIVATE(tid, ta, tb, it, ir0, rcur)
      tid = 0
!$    tid = omp_get_thread_num()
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
   END SUBROUTINE vdw_r2c_div_hpot_ray_accum

! **************************************************************************************************
!> \brief Disjoint-lifetime zero-alloc vdw_r2c_div_hpot reusing dead ws_thetas_h for div_h/tmp_h,
!>        delegating non-2ch fallback to vdw_r2c_div_hpot and batching all 3 directions otherwise.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_div_hpot_opt(plan, grid, hpot_t, drho_t, potential_t, use_2ch)
      TYPE(vdw_r2c_plan_type), INTENT(INOUT)             :: plan
      TYPE(pw_grid_type), INTENT(IN)                     :: grid
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN)                                      :: hpot_t
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :, :), &
         INTENT(IN)                                      :: drho_t
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: potential_t
      LOGICAL, INTENT(IN)                                :: use_2ch

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_div_hpot'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl, div_h, tmp_h
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :, :), POINTER                     :: alias_3d
      INTEGER                                            :: handle, idir, ix, num_pe, nx_loc, ny, &
                                                            nz, nz_h, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_rt_h_c, ray_off_c, &
                                                            sd3_c
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: rc3, rd3, sc3, sd3
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl

      ! Disjoint-lifetime aliasing: ws_thetas_h is dead after backward sweep -> 0 alloc!
      CALL C_F_POINTER(C_LOC(plan%ws_thetas_h(1, 1, 1)), alias_3d, [plan%nx, plan%nray_alloc, 2])
      div_h => alias_3d(:, :, 1)
      tmp_h => alias_3d(:, :, 2)

      IF (.NOT. use_2ch) THEN
         CALL vdw_r2c_div_hpot(plan, grid, hpot_t, drho_t, potential_t, plan%ws_pbuf, &
                               plan%ws_rr_h, plan%ws_sbuf_h, div_h, tmp_h)
         RETURN
      END IF

      CALL timeset(routineN, handle)

      nx_loc = plan%nx_loc; ny = plan%ny; nz = plan%nz; nz_h = plan%nz_h
      num_pe = plan%num_pe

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

      CALL vdw_r2c_div_hpot_ray_accum(plan, grid, div_h)
      CALL vdw_r2c_div_hpot_bw(plan, div_h, potential_t, plan%ws_pbuf, plan%ws_rr_h, plan%ws_sbuf_h)

      CALL timestop(handle)

   END SUBROUTINE vdw_r2c_div_hpot_opt

! **************************************************************************************************
!> \brief Fused UKS 2-channel 3-dir Half-Z R2C divergence:
!>        spin-s: vxc_rho(s) += potential_t - div((hpot + f_tot)*drho_tot + flux_s)
!>        Reuses dead ws_thetas_h for (div_h_a, div_h_b), 2 batched 3-dir FW Alltoallv + 1 2ch BW.
! **************************************************************************************************
   SUBROUTINE vdw_r2c_div_hpot_opt_uks(plan, grid, hpot_t, drho_t, potential_t, &
                                       xc_flux_a, xc_flux_b, vxc_rho, sh_view)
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
      TYPE(vdw_r2c_shared_planes_type), INTENT(INOUT), &
         OPTIONAL                                        :: sh_view

      CHARACTER(LEN=*), PARAMETER                        :: routineN = 'vdw_r2c_div_hpot'

      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:), POINTER                           :: c_flat, planes
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :), POINTER                        :: c_pl, div_h_a, div_h_b, div_h_cur
      COMPLEX(KIND=C_DOUBLE_COMPLEX), CONTIGUOUS, &
         DIMENSION(:, :, :), POINTER                     :: alias_3d
      INTEGER                                            :: handle, idir, ispin, ix, nplane, &
                                                            num_pe, nx_loc, ny, nz, nz_h, tid
      INTEGER(KIND=C_INT), DIMENSION(0:plan%num_pe - 1)  :: nray_h_c, pitch_h_c, pitch_rt_h_c, &
                                                            ray_off_c, sd3_c, sdispl_c
      INTEGER(KIND=int_8)                                :: ix_glob0, n_cplane_8, off0, off1, &
                                                            pitch_8
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: rc3, rd3, sc3, sd3
      LOGICAL                                            :: use_shared
      REAL(KIND=C_DOUBLE), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: r_pl, r_pl2

      CALL timeset(routineN, handle)

      CALL C_F_POINTER(C_LOC(plan%ws_thetas_h(1, 1, 1)), alias_3d, [plan%nx, plan%nray_alloc, 2])
      div_h_a => alias_3d(:, :, 1)
      div_h_b => alias_3d(:, :, 2)

      nx_loc = plan%nx_loc; ny = plan%ny; nz = plan%nz; nz_h = plan%nz_h
      num_pe = plan%num_pe
      nplane = ny*nz
      n_cplane_8 = INT(nz_h, KIND=int_8)*INT(ny, KIND=int_8)

      use_shared = .FALSE.
      IF (PRESENT(sh_view)) use_shared = ASSOCIATED(sh_view%planes)
      NULLIFY (planes)
      pitch_8 = 0_int_8
      IF (use_shared) THEN
         planes => sh_view%planes
         pitch_8 = sh_view%pitch
      END IF

      ALLOCATE (sc3(0:num_pe - 1), sd3(0:num_pe - 1), rc3(0:num_pe - 1), rd3(0:num_pe - 1))
      sc3(:) = 3*plan%scount_rt(:); sd3(:) = 3*plan%sdispl_rt(:)
      rc3(:) = 3*plan%rcount_rt(:); rd3(:) = 3*plan%rdispl_rt(:)
      nray_h_c(:) = INT(plan%nray_h(:), KIND=C_INT)
      pitch_h_c(:) = INT(plan%pitch_h(:), KIND=C_INT)
      pitch_rt_h_c(:) = INT(plan%pitch_rt_h(:), KIND=C_INT)
      ray_off_c(:) = INT(plan%ray_off(:), KIND=C_INT)
      sdispl_c(:) = INT(plan%sdispl(:), KIND=C_INT)
      sd3_c(:) = INT(sd3(:), KIND=C_INT)

      DO ispin = 1, 2
         IF (ispin == 1) THEN
            div_h_cur => div_h_a
            IF (nx_loc > 0) THEN
               CALL cp2k_vdw_transpose_xyz3_to_zyx3(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                                    INT(nz, KIND=C_INT), xc_flux_a(1)%array, &
                                                    xc_flux_a(2)%array, xc_flux_a(3)%array, &
                                                    plan%fields%q0, plan%fields%dq, &
                                                    plan%fields%dg)
            END IF
         ELSE
            div_h_cur => div_h_b
            IF (nx_loc > 0) THEN
               CALL cp2k_vdw_transpose_xyz3_to_zyx3(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                                    INT(nz, KIND=C_INT), xc_flux_b(1)%array, &
                                                    xc_flux_b(2)%array, xc_flux_b(3)%array, &
                                                    plan%fields%q0, plan%fields%dq, &
                                                    plan%fields%dg)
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
                                             plan%fields%q0(:, :, ix), r_pl)
                  ELSE IF (idir == 2) THEN
                     CALL cp2k_vdw_fma_plane(INT(nplane, KIND=C_INT64_T), &
                                             hpot_t(:, :, ix), drho_t(:, :, ix, 2), &
                                             plan%fields%dq(:, :, ix), r_pl)
                  ELSE
                     CALL cp2k_vdw_fma_plane(INT(nplane, KIND=C_INT64_T), &
                                             hpot_t(:, :, ix), drho_t(:, :, ix, 3), &
                                             plan%fields%dg(:, :, ix), r_pl)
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
         CALL vdw_r2c_div_hpot_ray_accum(plan, grid, div_h_cur)
      END DO
      DEALLOCATE (sc3, sd3, rc3, rd3)

      ! Batched 2-channel BW: 1 X-IFFT + shared sync/Alltoallv + fused C2R & scatter-add into vxc_rho(1:2)
      CALL vdw_r2c_bw_2ch_exchange(plan, div_h_a, div_h_b, plan%ws_sbuf_h, plan%ws_rr_h, &
                                   sh_view=sh_view)

      IF (nx_loc > 0) THEN
!$OMP PARALLEL DEFAULT(NONE) NUM_THREADS(plan%nthreads) &
!$OMP          SHARED(plan, potential_t, planes, pitch_8, n_cplane_8, use_shared, &
!$OMP                 nx_loc, ny, nz_h, num_pe, nplane, nray_h_c, pitch_h_c, &
!$OMP                 ray_off_c, sdispl_c) &
!$OMP          PRIVATE(tid, r_pl, r_pl2, c_pl, c_flat, ix, ix_glob0, off0, off1)
         tid = 0
!$       tid = omp_get_thread_num()
         r_pl => plan%ws_pbuf(tid)%r_pl
         r_pl2 => plan%ws_pbuf(tid)%r_pl2
         c_pl => plan%ws_pbuf(tid)%c_pl
         c_flat(1:nz_h*ny) => c_pl
!$OMP DO SCHEDULE(STATIC)
         DO ix = 1, nx_loc
            IF (use_shared) THEN
               ix_glob0 = INT(plan%x_off_loc, KIND=int_8) + INT(ix - 1, KIND=int_8)
               off0 = (2_int_8*ix_glob0)*pitch_8
               off1 = off0 + pitch_8
               c_flat(1:n_cplane_8) = planes(off0 + 1_int_8:off0 + n_cplane_8)
            ELSE
               CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                                 2_C_INT, 0_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                                 sdispl_c, plan%ws_rr_h, c_flat)
            END IF
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl)
            CALL cp2k_vdw_add_out_plane(INT(nplane, KIND=C_INT), potential_t(:, :, ix), r_pl, &
                                        plan%fields%q0(:, :, ix))
            IF (use_shared) THEN
               c_flat(1:n_cplane_8) = planes(off1 + 1_int_8:off1 + n_cplane_8)
            ELSE
               CALL cp2k_vdw_unpack_plane_contig(INT(num_pe, KIND=C_INT), INT(ix - 1, KIND=C_INT), &
                                                 2_C_INT, 1_C_INT, nray_h_c, pitch_h_c, ray_off_c, &
                                                 sdispl_c, plan%ws_rr_h, c_flat)
            END IF
            CALL fftw3_execute_c2r_2d(plan%plan_c2r_2d, c_pl, r_pl2)
            CALL cp2k_vdw_add_out_plane(INT(nplane, KIND=C_INT), potential_t(:, :, ix), r_pl2, &
                                        plan%fields%dq(:, :, ix))
         END DO
!$OMP END DO
!$OMP END PARALLEL
         CALL cp2k_vdw_transpose_zyx2_add_to_xyz(INT(nx_loc, KIND=C_INT), INT(ny, KIND=C_INT), &
                                                 INT(nz, KIND=C_INT), plan%fields%q0, &
                                                 plan%fields%dq, vxc_rho(1)%array, &
                                                 vxc_rho(2)%array)
      END IF
      IF (use_shared) CALL pw_exchange_sync(sh_view%work)

      CALL timestop(handle)
   END SUBROUTINE vdw_r2c_div_hpot_opt_uks

! **************************************************************************************************

END MODULE qs_dispersion_nonloc
