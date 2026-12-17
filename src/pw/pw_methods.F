!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \note
!>      If parallel mode is distributed certain combination of
!>      "in_use" and "in_space" can not be used.
!>      For performance reasons it would be better to have the loops
!>      over g-vectors in the gather/scatter routines in new subprograms
!>      with the actual arrays (also the addressing) in the parameter list
!> \par History
!>      JGH (29-Dec-2000) : Changes for parallel use
!>      JGH (13-Mar-2001) : added timing calls
!>      JGH (26-Feb-2003) : OpenMP enabled
!>      JGH (17-Nov-2007) : Removed mass arrays
!>      JGH (01-Dec-2007) : Removed and renamed routines
!>      JGH (04-Jul-2019) : added pw_multiply routine
!>      03.2008 [tlaino] : Splitting pw_types into pw_types and pw_methods
!> \author apsi
! **************************************************************************************************
MODULE pw_methods
   #:include "pw_types.fypp"
   USE ISO_C_BINDING, ONLY: C_ASSOCIATED, &
                            C_DOUBLE, &
                            C_DOUBLE_COMPLEX, &
                            C_F_POINTER, &
                            C_INT, &
                            C_INT64_T, &
                            C_LOC, &
                            C_PTR
   USE cp_log_handling, ONLY: cp_logger_get_default_io_unit, &
                              cp_to_string
   USE fft_tools, ONLY: BWFFT, &
                        FWFFT, &
                        fft3d, &
                        fft_c3d_buffer_get, &
                        fft_c3d_buffer_put, &
                        fft_copy_c2r, &
                        fft_copy_r2c, &
                        fft_get_config
   USE kahan_sum, ONLY: accurate_dot_product, &
                        accurate_sum
   USE kinds, ONLY: dp, &
                    int_8
   USE machine, ONLY: m_memory
   USE mathconstants, ONLY: gaussi, &
                            z_zero
   USE pw_copy_all, ONLY: pw_copy_match
   USE pw_exchange, ONLY: pw_exchange_acquire, &
                          pw_exchange_release, &
                          pw_exchange_sync, &
                          pw_exchange_type
   USE pw_fpga, ONLY: pw_fpga_c1dr3d_3d_dp, &
                      pw_fpga_c1dr3d_3d_sp, &
                      pw_fpga_init_bitstream, &
                      pw_fpga_r3dc1d_3d_dp, &
                      pw_fpga_r3dc1d_3d_sp
   USE pw_gpu, ONLY: pw_gpu_c1dr3d_3d, &
                     pw_gpu_c1dr3d_3d_ps, &
                     pw_gpu_r3dc1d_3d, &
                     pw_gpu_r3dc1d_3d_ps
   USE pw_grid_types, ONLY: FULLSPACE, &
                            HALFSPACE, &
                            PW_MODE_DISTRIBUTED, &
                            PW_MODE_LOCAL, &
                            pw_grid_type
   #:for space in pw_spaces
      #:for kind in pw_kinds
         USE pw_types, ONLY: pw_${kind}$_${space}$_type
      #:endfor
   #:endfor
#include "../base/base_uses.f90"

!$ USE OMP_LIB, ONLY: omp_get_num_threads, omp_get_thread_num

   IMPLICIT NONE

   PRIVATE

   PUBLIC :: pw_zero, pw_structure_factor, pw_smoothing
   PUBLIC :: pw_copy, pw_axpy, pw_transfer, pw_scale
   PUBLIC :: pw_gauss_damp, pw_compl_gauss_damp, pw_derive, pw_laplace, pw_dr2, pw_write, pw_multiply
   PUBLIC :: pw_copy_derive, pw_derive_axpy
   PUBLIC :: pw_log_deriv_gauss, pw_log_deriv_compl_gauss, pw_log_deriv_mix_cl, pw_log_deriv_trunc
   PUBLIC :: pw_gauss_damp_mix, pw_multiply_with
   PUBLIC :: pw_integral_ab, pw_integral_a2b
   PUBLIC :: pw_dr2_gg, pw_integrate_function
   PUBLIC :: pw_set, pw_truncated
   PUBLIC :: pw_scatter, pw_gather
   PUBLIC :: pw_copy_to_array, pw_copy_from_array
   PUBLIC :: pw_hpc_xc_grad_spin_paired, pw_hpc_xc_div_spin_paired, &
             pw_hpc_xc_grad_rks, pw_hpc_xc_div_rks, &
             pw_hpc_fft_r3d_to_c1d_gidx_add, pw_hpc_fft_c1d_gidx_to_r3d_scale, &
             pw_accum_plane_modes

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'pw_methods'
   LOGICAL, PARAMETER, PRIVATE :: debug_this_module = .FALSE.
   INTEGER, PARAMETER, PUBLIC  ::  do_accurate_sum = 0, &
                                  do_standard_sum = 1

   TYPE :: pw_hpc_mpi_ctx_t
      INTEGER(KIND=C_INT)                                :: plan_h = -1_C_INT
      LOGICAL                                            :: buf_bound = .FALSE.
      LOGICAL                                            :: owner_mode = .FALSE.
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER :: owner_buf => NULL()
      TYPE(pw_exchange_type), POINTER                    :: exchange => NULL()
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER :: rr_f => NULL(), sb_f => NULL()
      INTEGER(KIND=C_INT), CONTIGUOUS, DIMENSION(:), POINTER :: bw_rc => NULL(), bw_rd => NULL(), &
                                                                bw_sc => NULL(), bw_sd => NULL(), &
                                                                fw_rc => NULL(), fw_rd => NULL(), &
                                                                fw_sc => NULL(), fw_sd => NULL()
   END TYPE pw_hpc_mpi_ctx_t

   INTERFACE
      SUBROUTINE cp2k_pw_gather_map_c1d(ngpts, gmap, c, pw, has_scale, scale) &
         BIND(C, name="cp2k_pw_gather_map_c1d")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: ngpts
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: gmap
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: c
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: pw
         INTEGER(KIND=C_INT), VALUE                         :: has_scale
         REAL(KIND=C_DOUBLE), VALUE                         :: scale
      END SUBROUTINE cp2k_pw_gather_map_c1d
      SUBROUTINE cp2k_pw_scatter_map_c1d(ngpts, gmap, pw, c, negative, has_scale, scale) &
         BIND(C, name="cp2k_pw_scatter_map_c1d")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: ngpts
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: gmap
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: pw
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: c
         INTEGER(KIND=C_INT), VALUE                         :: negative, has_scale
         REAL(KIND=C_DOUBLE), VALUE                         :: scale
      END SUBROUTINE cp2k_pw_scatter_map_c1d
      FUNCTION cp2k_hpc_pw_plan_ensure(grid_id, nx, ny, nz, nx_loc, np, my_pos, max_nray, &
                                        yzp, nyzray, x_start, x_cnt, grid_span, spherical, &
                                        ngpts, g_hat, plan_style, want_half, out_is_half) &
         RESULT(handle) BIND(C, name="cp2k_hpc_pw_plan_ensure")
         IMPORT :: C_INT
         INTEGER(KIND=C_INT), VALUE                         :: grid_id, nx, ny, nz, nx_loc, np, my_pos, max_nray
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: yzp, nyzray, x_start, x_cnt
         INTEGER(KIND=C_INT), VALUE                         :: grid_span, spherical, ngpts
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: g_hat
         INTEGER(KIND=C_INT), VALUE                         :: plan_style, want_half
         INTEGER(KIND=C_INT), INTENT(OUT)                   :: out_is_half
         INTEGER(KIND=C_INT)                                :: handle
      END FUNCTION cp2k_hpc_pw_plan_ensure
      SUBROUTINE cp2k_hpc_pw_plan_release(handle) &
         BIND(C, name="cp2k_hpc_pw_plan_release")
         IMPORT :: C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
      END SUBROUTINE cp2k_hpc_pw_plan_release
      FUNCTION cp2k_hpc_pw_acquire_mpi_bufs(handle, use_half, need_yz, rr_buf, rr_len, sb_buf, &
                                             sb_len, fw_sc, fw_sd, fw_rc, fw_rd, bw_sc, bw_sd, &
                                             bw_rc, bw_rd) RESULT(ok) &
         BIND(C, name="cp2k_hpc_pw_acquire_mpi_bufs")
         IMPORT :: C_INT, C_INT64_T, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: handle, use_half, need_yz
         TYPE(C_PTR), INTENT(OUT)                           :: rr_buf, sb_buf
         INTEGER(KIND=C_INT64_T), INTENT(OUT)               :: rr_len, sb_len
         TYPE(C_PTR), INTENT(OUT)                           :: fw_sc, fw_sd, fw_rc, fw_rd
         TYPE(C_PTR), INTENT(OUT)                           :: bw_sc, bw_sd, bw_rc, bw_rd
         INTEGER(KIND=C_INT)                                :: ok
      END FUNCTION cp2k_hpc_pw_acquire_mpi_bufs
      SUBROUTINE cp2k_hpc_pw_release_mpi_bufs(handle) &
         BIND(C, name="cp2k_hpc_pw_release_mpi_bufs")
         IMPORT :: C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
      END SUBROUTINE cp2k_hpc_pw_release_mpi_bufs
      FUNCTION cp2k_hpc_pw_owner_nelem(handle, yz_mode) RESULT(nelem) &
         BIND(C, name="cp2k_hpc_pw_owner_nelem")
         IMPORT :: C_INT, C_INT64_T
         INTEGER(KIND=C_INT), VALUE                         :: handle, yz_mode
         INTEGER(KIND=C_INT64_T)                            :: nelem
      END FUNCTION cp2k_hpc_pw_owner_nelem
      FUNCTION cp2k_hpc_pw_bind_owner_buf(handle, yz_mode, owner_buf, owner_len) RESULT(ok) &
         BIND(C, name="cp2k_hpc_pw_bind_owner_buf")
         IMPORT :: C_INT, C_INT64_T, C_PTR
         INTEGER(KIND=C_INT), VALUE                         :: handle, yz_mode
         TYPE(C_PTR), VALUE                                 :: owner_buf
         INTEGER(KIND=C_INT64_T), VALUE                     :: owner_len
         INTEGER(KIND=C_INT)                                :: ok
      END FUNCTION cp2k_hpc_pw_bind_owner_buf
      SUBROUTINE cp2k_hpc_pw_r3d_yz_fw_pack(handle, r3d) BIND(C, name="cp2k_hpc_pw_r3d_yz_fw_pack")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: r3d
      END SUBROUTINE cp2k_hpc_pw_r3d_yz_fw_pack
      SUBROUTINE cp2k_hpc_pw_r3d_x_fw_gather(handle, scale, pw_c1d) BIND(C, name="cp2k_hpc_pw_r3d_x_fw_gather")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), VALUE                         :: scale
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(INOUT) :: pw_c1d
      END SUBROUTINE cp2k_hpc_pw_r3d_x_fw_gather
      SUBROUTINE cp2k_hpc_pw_r3d_scatter_x_bw(handle, pw_c1d) BIND(C, name="cp2k_hpc_pw_r3d_scatter_x_bw")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(IN) :: pw_c1d
      END SUBROUTINE cp2k_hpc_pw_r3d_scatter_x_bw
      SUBROUTINE cp2k_hpc_pw_r3d_yz_bw_unpack(handle, r3d) BIND(C, name="cp2k_hpc_pw_r3d_yz_bw_unpack")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: r3d
      END SUBROUTINE cp2k_hpc_pw_r3d_yz_bw_unpack
      SUBROUTINE cp2k_hpc_pw_r3d_x_fw_gather_gidx_add(handle, scale, gidx, pw_c1d_fine) &
         BIND(C, name="cp2k_hpc_pw_r3d_x_fw_gather_gidx_add")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), VALUE                         :: scale
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: gidx
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: pw_c1d_fine
      END SUBROUTINE cp2k_hpc_pw_r3d_x_fw_gather_gidx_add
      SUBROUTINE cp2k_hpc_pw_r3d_scatter_gidx_x_bw(handle, pw_c1d_fine, gidx) &
         BIND(C, name="cp2k_hpc_pw_r3d_scatter_gidx_x_bw")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: pw_c1d_fine
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: gidx
      END SUBROUTINE cp2k_hpc_pw_r3d_scatter_gidx_x_bw
      SUBROUTINE cp2k_hpc_pw_r3d_yz_bw_unpack_scale(handle, scale, r3d) &
         BIND(C, name="cp2k_hpc_pw_r3d_yz_bw_unpack_scale")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), VALUE                         :: scale
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: r3d
      END SUBROUTINE cp2k_hpc_pw_r3d_yz_bw_unpack_scale
      SUBROUTINE cp2k_hpc_pw_c3d_yz_fw_pack(handle, c3d) BIND(C, name="cp2k_hpc_pw_c3d_yz_fw_pack")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(IN) :: c3d
      END SUBROUTINE cp2k_hpc_pw_c3d_yz_fw_pack
      SUBROUTINE cp2k_hpc_pw_c3d_x_fw(handle, gin) BIND(C, name="cp2k_hpc_pw_c3d_x_fw")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(INOUT) :: gin
      END SUBROUTINE cp2k_hpc_pw_c3d_x_fw
      SUBROUTINE cp2k_hpc_pw_c3d_x_bw(handle, gin) BIND(C, name="cp2k_hpc_pw_c3d_x_bw")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(IN) :: gin
      END SUBROUTINE cp2k_hpc_pw_c3d_x_bw
      SUBROUTINE cp2k_hpc_pw_c3d_yz_bw_unpack(handle, c3d) BIND(C, name="cp2k_hpc_pw_c3d_yz_bw_unpack")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(INOUT) :: c3d
      END SUBROUTINE cp2k_hpc_pw_c3d_yz_bw_unpack
      SUBROUTINE cp2k_hpc_pw_pair_yz_fw_pack(handle, a, b, sa, sb) BIND(C, name="cp2k_hpc_pw_pair_yz_fw_pack")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: a, b
         REAL(KIND=C_DOUBLE), VALUE                         :: sa, sb
      END SUBROUTINE cp2k_hpc_pw_pair_yz_fw_pack
      SUBROUTINE cp2k_hpc_pw_pair_scaled_yz_fw_pack(handle, a, b, scale_a, scale_b, sa, sb) &
         BIND(C, name="cp2k_hpc_pw_pair_scaled_yz_fw_pack")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: a, b, scale_a, scale_b
         REAL(KIND=C_DOUBLE), VALUE                         :: sa, sb
      END SUBROUTINE cp2k_hpc_pw_pair_scaled_yz_fw_pack
      SUBROUTINE cp2k_hpc_pw_xc_div_post_yz_fw_pack(handle, is_first, has_tot, drho_cutoff, &
                                                     da, na, db, nb, dt, nt, dra, drb) &
         BIND(C, name="cp2k_hpc_pw_xc_div_post_yz_fw_pack")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle, is_first, has_tot
         REAL(KIND=C_DOUBLE), VALUE                         :: drho_cutoff
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: da, db, dt
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: na, nb, nt, dra, drb
      END SUBROUTINE cp2k_hpc_pw_xc_div_post_yz_fw_pack
      SUBROUTINE cp2k_hpc_pw_ray_x_fw_store(handle, scale) BIND(C, name="cp2k_hpc_pw_ray_x_fw_store")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), VALUE                         :: scale
      END SUBROUTINE cp2k_hpc_pw_ray_x_fw_store
      SUBROUTINE cp2k_hpc_pw_ray_derive_x_bw(handle, dir0, b_dir, nyq) BIND(C, name="cp2k_hpc_pw_ray_derive_x_bw")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle, dir0, nyq
         REAL(KIND=C_DOUBLE), VALUE                         :: b_dir
      END SUBROUTINE cp2k_hpc_pw_ray_derive_x_bw
      SUBROUTINE cp2k_hpc_pw_ray_x_fw_derive_accum(handle, dir0, b_dir, nyq, scale, accum) &
         BIND(C, name="cp2k_hpc_pw_ray_x_fw_derive_accum")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle, dir0, nyq, accum
         REAL(KIND=C_DOUBLE), VALUE                         :: b_dir, scale
      END SUBROUTINE cp2k_hpc_pw_ray_x_fw_derive_accum
      SUBROUTINE cp2k_hpc_pw_ray_x_bw_from_store(handle) BIND(C, name="cp2k_hpc_pw_ray_x_bw_from_store")
         IMPORT :: C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
      END SUBROUTINE cp2k_hpc_pw_ray_x_bw_from_store
      SUBROUTINE cp2k_hpc_pw_pair_yz_bw_unpack(handle, a, b, add_mode) BIND(C, name="cp2k_hpc_pw_pair_yz_bw_unpack")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle, add_mode
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: a, b
      END SUBROUTINE cp2k_hpc_pw_pair_yz_bw_unpack
      FUNCTION cp2k_hpc_pw_pair_scatter_store(handle, rho_g1, rho_g2) RESULT(ok) &
         BIND(C, name="cp2k_hpc_pw_pair_scatter_store")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(IN) :: rho_g1, rho_g2
         INTEGER(KIND=C_INT)                                :: ok
      END FUNCTION cp2k_hpc_pw_pair_scatter_store
      SUBROUTINE cp2k_hpc_pw_derive_strided(ng, dir0, g3, z_in, z_out, alpha, accum) &
         BIND(C, name="cp2k_hpc_pw_derive_strided")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: ng
         INTEGER(KIND=C_INT), VALUE                         :: dir0, accum
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: g3
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(IN) :: z_in
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(INOUT) :: z_out
         REAL(KIND=C_DOUBLE), VALUE                         :: alpha
      END SUBROUTINE cp2k_hpc_pw_derive_strided
      SUBROUTINE cp2k_hpc_pw_r3d_scatter_store(handle, pw_c1d) &
         BIND(C, name="cp2k_hpc_pw_r3d_scatter_store")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(IN) :: pw_c1d
      END SUBROUTINE cp2k_hpc_pw_r3d_scatter_store
      SUBROUTINE cp2k_hpc_pw_ray_x_fw_store_rks(handle, scale) &
         BIND(C, name="cp2k_hpc_pw_ray_x_fw_store_rks")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), VALUE                         :: scale
      END SUBROUTINE cp2k_hpc_pw_ray_x_fw_store_rks
      SUBROUTINE cp2k_hpc_pw_ray_derive_x_bw_rks(handle, dir0, b_dir, nyq) &
         BIND(C, name="cp2k_hpc_pw_ray_derive_x_bw_rks")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle, dir0, nyq
         REAL(KIND=C_DOUBLE), VALUE                         :: b_dir
      END SUBROUTINE cp2k_hpc_pw_ray_derive_x_bw_rks
      SUBROUTINE cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm(handle, dz, dx, dy, norm_drho, &
                                                         has_tot, tx, ty, tz) &
         BIND(C, name="cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle, has_tot
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(OUT)     :: dz, norm_drho, tx, ty, tz
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: dx, dy
      END SUBROUTINE cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm
      SUBROUTINE cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(handle, is_first, drho_cutoff, &
                                                         dt, nt, drho) &
         BIND(C, name="cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle, is_first
         REAL(KIND=C_DOUBLE), VALUE                         :: drho_cutoff
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: dt
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: nt, drho
      END SUBROUTINE cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack
      SUBROUTINE cp2k_hpc_pw_ray_x_fw_derive_accum_rks(handle, dir0, b_dir, nyq, scale, accum) &
         BIND(C, name="cp2k_hpc_pw_ray_x_fw_derive_accum_rks")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle, dir0, nyq, accum
         REAL(KIND=C_DOUBLE), VALUE                         :: b_dir, scale
      END SUBROUTINE cp2k_hpc_pw_ray_x_fw_derive_accum_rks
      SUBROUTINE cp2k_hpc_pw_ray_x_bw_from_store_rks(handle) &
         BIND(C, name="cp2k_hpc_pw_ray_x_bw_from_store_rks")
         IMPORT :: C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
      END SUBROUTINE cp2k_hpc_pw_ray_x_bw_from_store_rks
      SUBROUTINE cp2k_hpc_pw_r3d_yz_bw_unpack_add(handle, r3d) &
         BIND(C, name="cp2k_hpc_pw_r3d_yz_bw_unpack_add")
         IMPORT :: C_DOUBLE, C_INT
         INTEGER(KIND=C_INT), VALUE                         :: handle
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: r3d
      END SUBROUTINE cp2k_hpc_pw_r3d_yz_bw_unpack_add
      SUBROUTINE cp2k_hpc_pw_axpy_f64_r(n, alpha, beta, x, y) &
         BIND(C, name="cp2k_hpc_pw_axpy_f64")
         IMPORT :: C_DOUBLE, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: n
         REAL(KIND=C_DOUBLE), VALUE                         :: alpha, beta
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: x
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: y
      END SUBROUTINE cp2k_hpc_pw_axpy_f64_r
      SUBROUTINE cp2k_hpc_pw_axpy_f64_c(n, alpha, beta, x, y) &
         BIND(C, name="cp2k_hpc_pw_axpy_f64")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: n
         REAL(KIND=C_DOUBLE), VALUE                         :: alpha, beta
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(IN) :: x
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(INOUT) :: y
      END SUBROUTINE cp2k_hpc_pw_axpy_f64_c
      SUBROUTINE cp2k_hpc_pw_axpy_c1d_gidx(ng, alpha, mode, gidx, src, dst) &
         BIND(C, name="cp2k_hpc_pw_axpy_c1d_gidx")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: ng
         REAL(KIND=C_DOUBLE), VALUE                         :: alpha
         INTEGER(KIND=C_INT), VALUE                         :: mode
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: gidx
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(IN) :: src
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), INTENT(INOUT) :: dst
      END SUBROUTINE cp2k_hpc_pw_axpy_c1d_gidx
   END INTERFACE

   INTERFACE pw_zero
      #:for space in pw_spaces
         #:for kind in pw_kinds
            MODULE PROCEDURE pw_zero_${kind}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_scale
      #:for space in pw_spaces
         #:for kind in pw_kinds
            MODULE PROCEDURE pw_scale_${kind}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_write
      #:for space in pw_spaces
         #:for kind in pw_kinds
            MODULE PROCEDURE pw_write_${kind}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_integrate_function
      #:for space in pw_spaces
         #:for kind in pw_kinds
            MODULE PROCEDURE pw_integrate_function_${kind}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_set
      #:for space in pw_spaces
         #:for kind in pw_kinds
            MODULE PROCEDURE pw_set_value_${kind}$_${space}$
            MODULE PROCEDURE pw_zero_${kind}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_copy
      #:for space in pw_spaces
         #:for kind, kind2 in pw_kinds2_sameD
            MODULE PROCEDURE pw_copy_${kind}$_${kind2}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_axpy
      #:for space in pw_spaces
         #:for kind, kind2 in pw_kinds2_sameD
            MODULE PROCEDURE pw_axpy_${kind}$_${kind2}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_multiply
      #:for space in pw_spaces
         #:for kind, kind2 in pw_kinds2_sameD
            MODULE PROCEDURE pw_multiply_${kind}$_${kind2}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_multiply_with
      #:for space in pw_spaces
         #:for kind, kind2 in pw_kinds2_sameD
            MODULE PROCEDURE pw_multiply_with_${kind}$_${kind2}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_integral_ab
      #:for space in pw_spaces
         #:for kind, kind2 in pw_kinds2_sameD
            MODULE PROCEDURE pw_integral_ab_${kind}$_${kind2}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_integral_a2b
      #:for kind, kind2 in pw_kinds2_sameD
         #:if kind[1]=="1"
            MODULE PROCEDURE pw_integral_a2b_${kind}$_${kind2}$
         #:endif
      #:endfor
   END INTERFACE

   INTERFACE pw_gather
      #:for kind in pw_kinds
         #:if kind[1]=="1"
            MODULE PROCEDURE pw_gather_p_${kind}$
         #:endif
      #:endfor
      #:for kind, kind2 in pw_kinds2
         #:if kind[1]=="1" and kind2[1]=="3"
            MODULE PROCEDURE pw_gather_s_${kind}$_${kind2}$
         #:endif
      #:endfor
   END INTERFACE

   INTERFACE pw_scatter
      #:for kind in pw_kinds
         #:if kind[1]=="1"
            MODULE PROCEDURE pw_scatter_p_${kind}$
         #:endif
      #:endfor
      #:for kind, kind2 in pw_kinds2
         #:if kind[1]=="1" and kind2[1]=="3"
            MODULE PROCEDURE pw_scatter_s_${kind}$_${kind2}$
         #:endif
      #:endfor
   END INTERFACE

   INTERFACE pw_copy_to_array
      #:for space in pw_spaces
         #:for kind, kind2 in pw_kinds2_sameD
            MODULE PROCEDURE pw_copy_to_array_${kind}$_${kind2}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_copy_from_array
      #:for space in pw_spaces
         #:for kind, kind2 in pw_kinds2_sameD
            MODULE PROCEDURE pw_copy_from_array_${kind}$_${kind2}$_${space}$
         #:endfor
      #:endfor
   END INTERFACE

   INTERFACE pw_transfer
      #:for kind, kind2 in pw_kinds2
         #:if kind[1]=="1" and kind2[1]=="3"
            MODULE PROCEDURE pw_gather_s_${kind}$_${kind2}$_2
            MODULE PROCEDURE pw_scatter_s_${kind}$_${kind2}$_2
         #:endif
         #:for space in pw_spaces
            #:if kind[1]==kind2[1]
               MODULE PROCEDURE pw_copy_${kind}$_${kind2}$_${space}$
            #:endif
         #:endfor
         #:if kind2[0]=="c" and kind[1]=="3"
            MODULE PROCEDURE fft_wrap_pw1pw2_${kind}$_${kind2}$_rs_gs
         #:endif
         #:if kind[0]=="c" and kind2[1]=="3"
            MODULE PROCEDURE fft_wrap_pw1pw2_${kind}$_${kind2}$_gs_rs
         #:endif
      #:endfor
   END INTERFACE

CONTAINS
   #:for kind, type in pw_list
      #:for space in pw_spaces
! **************************************************************************************************
!> \brief Set values of a pw type to zero
!> \param pw ...
!> \par History
!>      none
!> \author apsi
! **************************************************************************************************
         SUBROUTINE pw_zero_${kind}$_${space}$ (pw)

            TYPE(pw_${kind}$_${space}$_type), INTENT(INOUT)                       :: pw

            CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_zero'

            INTEGER                                            :: handle

            CALL timeset(routineN, handle)

#if !defined(__INTEL_LLVM_COMPILER) || (20250000 <= __INTEL_LLVM_COMPILER)
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw)
            pw%array = ${type2type("0.0_dp", "r3d", kind)}$
!$OMP END PARALLEL WORKSHARE
#else
            pw%array = ${type2type("0.0_dp", "r3d", kind)}$
#endif

            CALL timestop(handle)

         END SUBROUTINE pw_zero_${kind}$_${space}$

! **************************************************************************************************
!> \brief multiplies pw coeffs with a number
!> \param pw ...
!> \param a ...
!> \par History
!>      11.2004 created [Joost VandeVondele]
! **************************************************************************************************
         SUBROUTINE pw_scale_${kind}$_${space}$ (pw, a)

            TYPE(pw_${kind}$_${space}$_type), INTENT(INOUT)                       :: pw
            REAL(KIND=dp), INTENT(IN)                          :: a

            CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_scale'

            INTEGER                                            :: handle

            CALL timeset(routineN, handle)

!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(A, pw)
            pw%array = a*pw%array
!$OMP END PARALLEL WORKSHARE

            CALL timestop(handle)

         END SUBROUTINE pw_scale_${kind}$_${space}$

! **************************************************************************************************
!> \brief writes a small description of the actual grid
!>      (change to output the data as cube file, maybe with an
!>      optional long_description arg?)
!> \param pw the pw data to output
!> \param unit_nr the unit to output to
!> \par History
!>      08.2002 created [fawzi]
!> \author Fawzi Mohamed
! **************************************************************************************************
         SUBROUTINE pw_write_${kind}$_${space}$ (pw, unit_nr)

            TYPE(pw_${kind}$_${space}$_type), INTENT(in)                          :: pw
            INTEGER, INTENT(in)                                :: unit_nr

            INTEGER                                            :: iostatus

            WRITE (unit=unit_nr, fmt="('<pw>:{ ')", iostat=iostatus)

            WRITE (unit=unit_nr, fmt="(a)", iostat=iostatus) " in_use=${kind}$"
            IF (ASSOCIATED(pw%array)) THEN
               #:if kind[1]=='1'
                  WRITE (unit=unit_nr, fmt="(' array=<${kind[0]}$(',i8,':',i8,')>')") &
                     LBOUND(pw%array, 1), UBOUND(pw%array, 1)
               #:else
                  WRITE (unit=unit_nr, fmt="(' array=<${kind[0]}$(',i8,':',i8,',',i8,':',i8,',',i8,':',i8,')>')") &
                     LBOUND(pw%array, 1), UBOUND(pw%array, 1), LBOUND(pw%array, 2), UBOUND(pw%array, 2), &
                     LBOUND(pw%array, 3), UBOUND(pw%array, 3)
               #:endif
            ELSE
               WRITE (unit=unit_nr, fmt="(' array=*null*')")
            END IF

         END SUBROUTINE pw_write_${kind}$_${space}$

! **************************************************************************************************
!> \brief ...
!> \param fun ...
!> \param isign ...
!> \param oprt ...
!> \return ...
! **************************************************************************************************
         FUNCTION pw_integrate_function_${kind}$_${space}$ (fun, isign, oprt) RESULT(total_fun)

            TYPE(pw_${kind}$_${space}$_type), INTENT(IN)                          :: fun
            INTEGER, INTENT(IN), OPTIONAL                      :: isign
            CHARACTER(len=*), INTENT(IN), OPTIONAL             :: oprt
            REAL(KIND=dp)                                      :: total_fun

            INTEGER                                            :: iop

            iop = 0

            IF (PRESENT(oprt)) THEN
               SELECT CASE (oprt)
               CASE ("ABS", "abs")
                  iop = 1
               CASE DEFAULT
                  CPABORT("Unknown operator")
               END SELECT
            END IF

            total_fun = 0.0_dp

            #:if space == "rs"
               ! do reduction using maximum accuracy
               IF (iop == 1) THEN
                  total_fun = fun%pw_grid%dvol*accurate_sum(ABS(fun%array))
               ELSE
                  total_fun = fun%pw_grid%dvol*accurate_sum(${type2type("fun%array", kind, "r1d")}$)
               END IF
            #:elif space == "gs"
               IF (iop == 1) &
                  CPABORT("Operator ABS not implemented")
               #:if kind[1:]=="1d"
                  IF (fun%pw_grid%have_g0) total_fun = fun%pw_grid%vol*${type2type("fun%array(1)", kind, "r1d")}$
               #:else
                  CPABORT("Reciprocal space integration for 3D grids not implemented!")
               #:endif
            #:else
               CPABORT("No space defined")
            #:endif

            IF (fun%pw_grid%para%mode /= PW_MODE_LOCAL) THEN
               CALL fun%pw_grid%para%group%sum(total_fun)
            END IF

            IF (PRESENT(isign)) THEN
               total_fun = total_fun*SIGN(1._dp, REAL(isign, dp))
            END IF

         END FUNCTION pw_integrate_function_${kind}$_${space}$

! **************************************************************************************************
!> \brief ...
!> \param pw ...
!> \param value ...
! **************************************************************************************************
         SUBROUTINE pw_set_value_${kind}$_${space}$ (pw, value)
            TYPE(pw_${kind}$_${space}$_type), INTENT(IN)                          :: pw
            REAL(KIND=dp), INTENT(IN)                          :: value

            CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_set_value'

            INTEGER                                            :: handle

            CALL timeset(routineN, handle)

!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw,value)
            pw%array = ${type2type("value", "r3d", kind)}$
!$OMP END PARALLEL WORKSHARE

            CALL timestop(handle)

         END SUBROUTINE pw_set_value_${kind}$_${space}$
      #:endfor

      #:if kind[1]=="1"
! **************************************************************************************************
!> \brief ...
!> \param pw ...
!> \param c ...
!> \param scale ...
! **************************************************************************************************
         SUBROUTINE pw_gather_p_${kind}$ (pw, c, scale)

            TYPE(pw_${kind}$_gs_type), INTENT(INOUT)                       :: pw
            COMPLEX(KIND=dp), DIMENSION(:, :), CONTIGUOUS, INTENT(IN), &
               TARGET                                                      :: c
            REAL(KIND=dp), INTENT(IN), OPTIONAL                :: scale

            CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_gather_p'

            INTEGER                                            :: gpt, handle, l, m, mn, n

            CALL timeset(routineN, handle)

            IF (pw%pw_grid%para%mode /= PW_MODE_DISTRIBUTED) THEN
               CPABORT("This grid type is not distributed")
            END IF

            IF (ghatmap_fits(pw%pw_grid, c, 1)) THEN
               ! Precomputed linear ray index replaces the ghat -> map -> yzq lookups.
               CALL pw_gather_map_${kind}$ (SIZE(pw%pw_grid%gsq), pw%pw_grid%g_hatmap(:, 1), c, pw%array, scale)
               CALL timestop(handle)
               RETURN
            END IF

            ASSOCIATE (mapl => pw%pw_grid%mapl%pos, mapm => pw%pw_grid%mapm%pos, mapn => pw%pw_grid%mapn%pos, &
                       ngpts => SIZE(pw%pw_grid%gsq), ghat => pw%pw_grid%g_hat, yzq => pw%pw_grid%para%yzq)

               IF (PRESENT(scale)) THEN
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             PRIVATE(l, m, mn, n) &
!$OMP             SHARED(c, pw, scale)
                  DO gpt = 1, ngpts
                     l = mapl(ghat(1, gpt)) + 1
                     m = mapm(ghat(2, gpt)) + 1
                     n = mapn(ghat(3, gpt)) + 1
                     mn = yzq(m, n)
                     #:if kind=="c1d"
                        pw%array(gpt) = CMPLX(scale*REAL(c(l, mn), KIND=dp), scale*AIMAG(c(l, mn)), KIND=dp)
                     #:else
                        pw%array(gpt) = scale*${type2type("c(l, mn)", "c3d", kind)}$
                     #:endif
                  END DO
!$OMP END PARALLEL DO
               ELSE
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             PRIVATE(l, m, mn, n) &
!$OMP             SHARED(c, pw)
                  DO gpt = 1, ngpts
                     l = mapl(ghat(1, gpt)) + 1
                     m = mapm(ghat(2, gpt)) + 1
                     n = mapn(ghat(3, gpt)) + 1
                     mn = yzq(m, n)
                     pw%array(gpt) = ${type2type("c(l, mn)", "c3d", kind)}$
                  END DO
!$OMP END PARALLEL DO
               END IF

            END ASSOCIATE

            CALL timestop(handle)

         END SUBROUTINE pw_gather_p_${kind}$

! **************************************************************************************************
!> \brief ...
!> \param pw ...
!> \param c ...
!> \param scale ...
! **************************************************************************************************
         SUBROUTINE pw_scatter_p_${kind}$ (pw, c, scale)
            TYPE(pw_${kind}$_gs_type), INTENT(IN)                          :: pw
            COMPLEX(KIND=dp), DIMENSION(:, :), CONTIGUOUS, INTENT(INOUT), &
               TARGET                                                      :: c
            REAL(KIND=dp), INTENT(IN), OPTIONAL                :: scale

            CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_scatter_p'

            INTEGER                                            :: gpt, handle, l, m, mn, n, nmaps

            CALL timeset(routineN, handle)

            IF (pw%pw_grid%para%mode /= PW_MODE_DISTRIBUTED) THEN
               CPABORT("This grid type is not distributed")
            END IF

            ! A non-spherical FULLSPACE grid owns every point of its rays, so the
            ! g-vector loops below overwrite all of c and the zero fill is dead.
            IF (.NOT. PRESENT(scale)) THEN
               IF (pw%pw_grid%grid_span /= FULLSPACE .OR. pw%pw_grid%spherical .OR. &
                   SIZE(pw%pw_grid%gsq, KIND=int_8) /= SIZE(c, KIND=int_8)) c = z_zero
            END IF

            nmaps = 1
            IF (pw%pw_grid%grid_span == HALFSPACE) nmaps = 2
            IF (ghatmap_fits(pw%pw_grid, c, nmaps)) THEN
               ! Precomputed linear ray index replaces the ghat -> map -> yzq lookups,
               ! in the same pass order (positive map, then HALFSPACE negative map).
               CALL pw_scatter_map_${kind}$ (SIZE(pw%pw_grid%gsq), pw%pw_grid%g_hatmap(:, 1), pw%array, c, &
                                             .FALSE., scale)
               IF (nmaps == 2) THEN
                  CALL pw_scatter_map_${kind}$ (SIZE(pw%pw_grid%gsq), pw%pw_grid%g_hatmap(:, 2), pw%array, c, &
                                                .TRUE., scale)
               END IF
               CALL timestop(handle)
               RETURN
            END IF

            ASSOCIATE (mapl => pw%pw_grid%mapl%pos, mapm => pw%pw_grid%mapm%pos, mapn => pw%pw_grid%mapn%pos, &
                       ghat => pw%pw_grid%g_hat, yzq => pw%pw_grid%para%yzq, ngpts => SIZE(pw%pw_grid%gsq))

               IF (PRESENT(scale)) THEN
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             PRIVATE(l, m, mn, n) &
!$OMP             SHARED(c, pw, scale)
                  DO gpt = 1, ngpts
                     l = mapl(ghat(1, gpt)) + 1
                     m = mapm(ghat(2, gpt)) + 1
                     n = mapn(ghat(3, gpt)) + 1
                     mn = yzq(m, n)
                     c(l, mn) = ${type2type("scale*pw%array(gpt)", kind, "c3d")}$
                  END DO
!$OMP END PARALLEL DO
               ELSE
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             PRIVATE(l, m, mn, n) &
!$OMP             SHARED(c, pw)
                  DO gpt = 1, ngpts
                     l = mapl(ghat(1, gpt)) + 1
                     m = mapm(ghat(2, gpt)) + 1
                     n = mapn(ghat(3, gpt)) + 1
                     mn = yzq(m, n)
                     c(l, mn) = ${type2type("pw%array(gpt)", kind, "c3d")}$
                  END DO
!$OMP END PARALLEL DO
               END IF

            END ASSOCIATE

            IF (pw%pw_grid%grid_span == HALFSPACE) THEN

               ASSOCIATE (mapm => pw%pw_grid%mapm%neg, mapn => pw%pw_grid%mapn%neg, mapl => pw%pw_grid%mapl%neg, &
                          ghat => pw%pw_grid%g_hat, ngpts => SIZE(pw%pw_grid%gsq), yzq => pw%pw_grid%para%yzq)

                  IF (PRESENT(scale)) THEN
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             PRIVATE(l, m, mn, n) &
!$OMP             SHARED(c, pw, scale)
                     DO gpt = 1, ngpts
                        l = mapl(ghat(1, gpt)) + 1
                        m = mapm(ghat(2, gpt)) + 1
                        n = mapn(ghat(3, gpt)) + 1
                        mn = yzq(m, n)
                        c(l, mn) = scale*#{if kind[0]=="c"}#CONJG#{endif}#(${type2type("pw%array(gpt)", kind, "c3d")}$)
                     END DO
!$OMP END PARALLEL DO
                  ELSE
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             PRIVATE(l, m, mn, n) &
!$OMP             SHARED(c, pw)
                     DO gpt = 1, ngpts
                        l = mapl(ghat(1, gpt)) + 1
                        m = mapm(ghat(2, gpt)) + 1
                        n = mapn(ghat(3, gpt)) + 1
                        mn = yzq(m, n)
                        c(l, mn) = #{if kind[0]=="c"}#CONJG#{endif}#(${type2type("pw%array(gpt)", kind, "c3d")}$)
                     END DO
!$OMP END PARALLEL DO
                  END IF
               END ASSOCIATE
            END IF

            CALL timestop(handle)

         END SUBROUTINE pw_scatter_p_${kind}$

! **************************************************************************************************
!> \brief pw = c(gmap) for the 0-based linear ray indices gmap of the g-vectors, with an
!>        optional scale applied to the real and imaginary parts.
!> \param ngpts number of g-vectors
!> \param gmap 0-based index into c of each g-vector
!> \param c rays, as one contiguous array
!> \param pw coefficients
!> \param scale ...
! **************************************************************************************************
         SUBROUTINE pw_gather_map_${kind}$ (ngpts, gmap, c, pw, scale)
            INTEGER, INTENT(IN)                                :: ngpts
            INTEGER, DIMENSION(ngpts), INTENT(IN)              :: gmap
            COMPLEX(KIND=dp), DIMENSION(0:*), INTENT(IN)       :: c
            ${type.split(",")[0]}$, DIMENSION(ngpts), INTENT(INOUT) :: pw
            REAL(KIND=dp), INTENT(IN), OPTIONAL                :: scale

            #:if kind=="c1d"
               INTEGER(KIND=C_INT)                             :: has_scale
               INTEGER(KIND=int_8)                             :: chunk, i0, i1, ng8, nth, tid
               REAL(KIND=dp)                                   :: sc

               IF (ngpts <= 0) RETURN
               IF (PRESENT(scale)) THEN
                  has_scale = 1_C_INT
                  sc = scale
               ELSE
                  has_scale = 0_C_INT
                  sc = 1.0_dp
               END IF
               ng8 = INT(ngpts, KIND=int_8)
!$OMP PARALLEL DEFAULT(NONE) SHARED(ng8, gmap, c, pw, has_scale, sc) PRIVATE(tid, nth, chunk, i0, i1)
               tid = 0_int_8
               nth = 1_int_8
!$             tid = INT(omp_get_thread_num(), KIND=int_8)
!$             nth = INT(omp_get_num_threads(), KIND=int_8)
               chunk = (ng8 + nth - 1_int_8)/nth
               i0 = tid*chunk + 1_int_8
               i1 = MIN(ng8, i0 + chunk - 1_int_8)
               IF (i1 >= i0) THEN
                  CALL cp2k_pw_gather_map_c1d(INT(i1 - i0 + 1_int_8, KIND=C_INT64_T), &
                                              gmap(i0), c, pw(i0), has_scale, sc)
               END IF
!$OMP END PARALLEL
            #:else
               INTEGER                                         :: gpt

               IF (PRESENT(scale)) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ngpts, gmap, c, pw, scale)
                  DO gpt = 1, ngpts
                     pw(gpt) = scale*${type2type("c(gmap(gpt))", "c3d", kind)}$
                  END DO
!$OMP END PARALLEL DO
               ELSE
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ngpts, gmap, c, pw)
                  DO gpt = 1, ngpts
                     pw(gpt) = ${type2type("c(gmap(gpt))", "c3d", kind)}$
                  END DO
!$OMP END PARALLEL DO
               END IF
            #:endif

         END SUBROUTINE pw_gather_map_${kind}$

! **************************************************************************************************
!> \brief c(gmap) = pw (or its complex conjugate for the negative HALFSPACE map), with an
!>        optional scale, for the 0-based linear ray indices gmap of the g-vectors.
!> \param ngpts number of g-vectors
!> \param gmap 0-based index into c of each g-vector
!> \param pw coefficients
!> \param c rays, as one contiguous array
!> \param negative map of -G: store the complex conjugate
!> \param scale ...
! **************************************************************************************************
         SUBROUTINE pw_scatter_map_${kind}$ (ngpts, gmap, pw, c, negative, scale)
            INTEGER, INTENT(IN)                                :: ngpts
            INTEGER, DIMENSION(ngpts), INTENT(IN)              :: gmap
            ${type.split(",")[0]}$, DIMENSION(ngpts), INTENT(IN) :: pw
            COMPLEX(KIND=dp), DIMENSION(0:*), INTENT(INOUT)    :: c
            LOGICAL, INTENT(IN)                                :: negative
            REAL(KIND=dp), INTENT(IN), OPTIONAL                :: scale

            #:if kind=="c1d"
               INTEGER(KIND=C_INT)                             :: has_scale, ineg
               INTEGER(KIND=int_8)                             :: chunk, i0, i1, ng8, nth, tid
               REAL(KIND=dp)                                   :: sc

               IF (ngpts <= 0) RETURN
               ineg = MERGE(1_C_INT, 0_C_INT, negative)
               IF (PRESENT(scale)) THEN
                  has_scale = 1_C_INT
                  sc = scale
               ELSE
                  has_scale = 0_C_INT
                  sc = 1.0_dp
               END IF
               ng8 = INT(ngpts, KIND=int_8)
!$OMP PARALLEL DEFAULT(NONE) SHARED(ng8, gmap, pw, c, ineg, has_scale, sc) PRIVATE(tid, nth, chunk, i0, i1)
               tid = 0_int_8
               nth = 1_int_8
!$             tid = INT(omp_get_thread_num(), KIND=int_8)
!$             nth = INT(omp_get_num_threads(), KIND=int_8)
               chunk = (ng8 + nth - 1_int_8)/nth
               i0 = tid*chunk + 1_int_8
               i1 = MIN(ng8, i0 + chunk - 1_int_8)
               IF (i1 >= i0) THEN
                  CALL cp2k_pw_scatter_map_c1d(INT(i1 - i0 + 1_int_8, KIND=C_INT64_T), &
                                               gmap(i0), pw(i0), c, ineg, has_scale, sc)
               END IF
!$OMP END PARALLEL
            #:else
               INTEGER                                         :: gpt

               IF (.NOT. negative) THEN
                  IF (PRESENT(scale)) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ngpts, gmap, c, pw, scale)
                     DO gpt = 1, ngpts
                        c(gmap(gpt)) = ${type2type("scale*pw(gpt)", kind, "c3d")}$
                     END DO
!$OMP END PARALLEL DO
                  ELSE
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ngpts, gmap, c, pw)
                     DO gpt = 1, ngpts
                        c(gmap(gpt)) = ${type2type("pw(gpt)", kind, "c3d")}$
                     END DO
!$OMP END PARALLEL DO
                  END IF
               ELSE
                  IF (PRESENT(scale)) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ngpts, gmap, c, pw, scale)
                     DO gpt = 1, ngpts
                        c(gmap(gpt)) = scale*#{if kind[0]=="c"}#CONJG#{endif}#(${type2type("pw(gpt)", kind, "c3d")}$)
                     END DO
!$OMP END PARALLEL DO
                  ELSE
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(ngpts, gmap, c, pw)
                     DO gpt = 1, ngpts
                        c(gmap(gpt)) = #{if kind[0]=="c"}#CONJG#{endif}#(${type2type("pw(gpt)", kind, "c3d")}$)
                     END DO
!$OMP END PARALLEL DO
                  END IF
               END IF
            #:endif

         END SUBROUTINE pw_scatter_map_${kind}$
      #:endif
   #:endfor

   #:for kind, type, kind2, type2 in pw_list2_sameD
      #:for space in pw_spaces
! **************************************************************************************************
!> \brief copy a pw type variable
!> \param pw1 ...
!> \param pw2 ...
!> \par History
!>      JGH (7-Mar-2001) : check for pw_grid %id_nr, allow copy if
!>        in_use == COMPLEXDATA1D and in_space == RECIPROCALSPACE
!>      JGH (21-Feb-2003) : Code for generalized reference grids
!> \author apsi
!> \note
!>      Currently only copying of respective types allowed,
!>      in order to avoid errors
! **************************************************************************************************
         SUBROUTINE pw_copy_${kind}$_${kind2}$_${space}$ (pw1, pw2)

            TYPE(pw_${kind}$_${space}$_type), INTENT(IN)                          :: pw1
            TYPE(pw_${kind2}$_${space}$_type), INTENT(INOUT)                       :: pw2

            CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_copy'

            INTEGER                                            :: handle
            #:if kind[1:]=='1d'
               INTEGER :: i, j, ng, ng1, ng2, ns
            #:endif

            CALL timeset(routineN, handle)

            IF (pw1%pw_grid%spherical .neqv. pw2%pw_grid%spherical) &
               CPABORT("Both grids must be either spherical or non-spherical!")
            #:if space != "gs"
               IF (pw1%pw_grid%spherical) &
                  CPABORT("Spherical grids only exist in reciprocal space!")
            #:endif

            #:if kind[1]=='1'
               IF (.NOT. ASSOCIATED(pw1%pw_grid, pw2%pw_grid)) THEN
                  IF (pw1%pw_grid%spherical .AND. pw2%pw_grid%spherical) THEN
                     IF (pw_compatible(pw1%pw_grid, pw2%pw_grid)) THEN
                        ng1 = SIZE(pw1%array)
                        ng2 = SIZE(pw2%array)
                        ng = MIN(ng1, ng2)
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(ng, pw1, pw2)
                        pw2%array(1:ng) = ${type2type("pw1%array(1:ng)", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
                        IF (ng2 > ng) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(ng, ng2, pw2)
                           pw2%array(ng + 1:ng2) = ${type2type("0.0_dp", "r3d", kind2)}$
!$OMP END PARALLEL WORKSHARE
                        END IF
                     ELSE
                        CPABORT("Copies between spherical grids require compatible grids!")
                     END IF
                  ELSE
                     ng1 = SIZE(pw1%array)
                     ng2 = SIZE(pw2%array)
                     ns = 2*MAX(ng1, ng2)

                     IF ((pw1%pw_grid%id_nr == pw2%pw_grid%reference)) THEN
                        IF (ng1 >= ng2) THEN
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             PRIVATE(i,j) &
!$OMP             SHARED(ng2, pw1, pw2)
                           DO i = 1, ng2
                              j = pw2%pw_grid%gidx(i)
                              pw2%array(i) = ${type2type("pw1%array(j)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        ELSE
                           CALL pw_zero(pw2)
!$OMP PARALLEL DO DEFAULT(NONE) &
!$OMP             PRIVATE(i,j) &
!$OMP             SHARED(ng1, pw1, pw2)
                           DO i = 1, ng1
                              j = pw2%pw_grid%gidx(i)
                              pw2%array(j) = ${type2type("pw1%array(i)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        END IF
                     ELSE IF ((pw2%pw_grid%id_nr == pw1%pw_grid%reference)) THEN
                        IF (ng1 >= ng2) THEN
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(ng2, pw1, pw2)
                           DO i = 1, ng2
                              j = pw1%pw_grid%gidx(i)
                              pw2%array(i) = ${type2type("pw1%array(j)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        ELSE
                           CALL pw_zero(pw2)
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(ng1, pw1, pw2)
                           DO i = 1, ng1
                              j = pw1%pw_grid%gidx(i)
                              pw2%array(j) = ${type2type("pw1%array(i)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        END IF
                     ELSE
                        #:if kind=='c1d' and kind2=='c1d' and space=="gs"
                           CALL pw_copy_match(pw1, pw2)
                        #:else
                           CPABORT("Copy not implemented!")
                        #:endif
                     END IF

                  END IF

               ELSE
!$OMP PARALLEL WORKSHARE PRIVATE(i) DEFAULT(NONE) SHARED(pw1, pw2)
                  pw2%array = ${type2type("pw1%array", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
               END IF
            #:else
               IF (ANY(SHAPE(pw2%array) /= SHAPE(pw1%array))) &
                  CPABORT("3D grids must be compatible!")
               IF (pw1%pw_grid%spherical) &
                  CPABORT("3D grids must not be spherical!")
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw1,pw2)
               pw2%array(:, :, :) = ${type2type("pw1%array(:, :, :)", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
            #:endif

            CALL timestop(handle)

         END SUBROUTINE pw_copy_${kind}$_${kind2}$_${space}$

! **************************************************************************************************
!> \brief ...
!> \param pw ...
!> \param array ...
! **************************************************************************************************
         SUBROUTINE pw_copy_to_array_${kind}$_${kind2}$_${space}$ (pw, array)
            TYPE(pw_${kind}$_${space}$_type), INTENT(IN)                          :: pw
            ${type2}$, INTENT(INOUT)   :: array

            CHARACTER(len=*), PARAMETER :: routineN = 'pw_copy_to_array'

            INTEGER                                            :: handle

            CALL timeset(routineN, handle)

            #:if kind[1]=="1"
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw, array)
               array(:) = ${type2type("pw%array(:)", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
            #:elif kind=="r3d" and kind2=="c3d"
               CPASSERT(ALL(SHAPE(array) == SHAPE(pw%array)))
               CALL fft_copy_r2c(SIZE(pw%array, KIND=int_8), pw%array, array)
            #:else
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw, array)
               array(:, :, :) = ${type2type("pw%array(:, :, :)", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
            #:endif

            CALL timestop(handle)
         END SUBROUTINE pw_copy_to_array_${kind}$_${kind2}$_${space}$

! **************************************************************************************************
!> \brief ...
!> \param pw ...
!> \param array ...
! **************************************************************************************************
         SUBROUTINE pw_copy_from_array_${kind}$_${kind2}$_${space}$ (pw, array)
            TYPE(pw_${kind}$_${space}$_type), INTENT(IN)                          :: pw
            ${type2}$, INTENT(IN)      :: array

            CHARACTER(len=*), PARAMETER :: routineN = 'pw_copy_from_array'

            INTEGER                                            :: handle

            CALL timeset(routineN, handle)

            #:if kind=="r3d" and kind2=="c3d"
               CPASSERT(ALL(SHAPE(array) == SHAPE(pw%array)))
               CALL fft_copy_c2r(SIZE(pw%array, KIND=int_8), array, pw%array)
            #:else
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw, array)
               pw%array = ${type2type("array", kind2, kind)}$
!$OMP END PARALLEL WORKSHARE
            #:endif

            CALL timestop(handle)
         END SUBROUTINE pw_copy_from_array_${kind}$_${kind2}$_${space}$

! **************************************************************************************************
!> \brief pw2 = alpha*pw1 + beta*pw2
!>      alpha defaults to 1, beta defaults to 1
!> \param pw1 ...
!> \param pw2 ...
!> \param alpha ...
!> \param beta ...
!> \param allow_noncompatible_grids ...
!> \par History
!>      JGH (21-Feb-2003) : added reference grid functionality
!>      JGH (01-Dec-2007) : rename and remove complex alpha
!> \author apsi
!> \note
!>      Currently only summing up of respective types allowed,
!>      in order to avoid errors
! **************************************************************************************************
         SUBROUTINE pw_axpy_${kind}$_${kind2}$_${space}$ (pw1, pw2, alpha, beta, allow_noncompatible_grids)

            TYPE(pw_${kind}$_${space}$_type), INTENT(IN)                          :: pw1
            TYPE(pw_${kind2}$_${space}$_type), INTENT(INOUT)                       :: pw2
            REAL(KIND=dp), INTENT(in), OPTIONAL                :: alpha, beta
            LOGICAL, INTENT(IN), OPTIONAL                      :: allow_noncompatible_grids

            CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_axpy'

            INTEGER                                            :: handle
            LOGICAL                                            :: my_allow_noncompatible_grids
            REAL(KIND=dp)                                      :: my_alpha, my_beta
            #:if kind[1]=='1'
               INTEGER                                            :: i, j, ng, ng1, ng2
            #:endif

            CALL timeset(routineN, handle)

            my_alpha = 1.0_dp
            IF (PRESENT(alpha)) my_alpha = alpha

            my_beta = 1.0_dp
            IF (PRESENT(beta)) my_beta = beta

            my_allow_noncompatible_grids = .FALSE.
            IF (PRESENT(allow_noncompatible_grids)) my_allow_noncompatible_grids = allow_noncompatible_grids

            #:if kind == 'r3d' and kind2 == 'r3d'
            IF (ASSOCIATED(pw1%pw_grid, pw2%pw_grid)) THEN
               IF (SIZE(pw2%array) > 0) THEN
                  CALL cp2k_hpc_pw_axpy_f64_r(SIZE(pw2%array, KIND=C_INT64_T), &
                                               my_alpha, my_beta, pw1%array, pw2%array)
               END IF
               CALL timestop(handle)
               RETURN
            ELSE IF (pw_compatible(pw1%pw_grid, pw2%pw_grid) .OR. my_allow_noncompatible_grids) THEN
               IF (ANY(SHAPE(pw1%array) /= SHAPE(pw2%array))) &
                  CPABORT("Noncommensurate grids not implemented for 3D grids!")
               IF (SIZE(pw2%array) > 0) THEN
                  CALL cp2k_hpc_pw_axpy_f64_r(SIZE(pw2%array, KIND=C_INT64_T), &
                                               my_alpha, my_beta, pw1%array, pw2%array)
               END IF
               CALL timestop(handle)
               RETURN
            END IF
            #:elif kind == 'c1d' and kind2 == 'c1d'
            IF (ASSOCIATED(pw1%pw_grid, pw2%pw_grid)) THEN
               IF (SIZE(pw2%array) > 0) THEN
                  CALL cp2k_hpc_pw_axpy_f64_c(2_C_INT64_T*SIZE(pw2%array, KIND=C_INT64_T), &
                                               my_alpha, my_beta, pw1%array, pw2%array)
               END IF
               CALL timestop(handle)
               RETURN
            END IF
            #:endif

            IF (my_beta /= 1.0_dp) THEN
               IF (my_beta == 0.0_dp) THEN
                  CALL pw_zero(pw2)
               ELSE
                  #:if kind == 'r3d' and kind2 == 'r3d'
                     CALL pw_scale_r1d(SIZE(pw2%array), pw2%array, my_beta)
                  #:else
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw2,my_beta)
                     pw2%array = pw2%array*my_beta
!$OMP END PARALLEL WORKSHARE
                  #:endif
               END IF
            END IF

            #:if kind[1]=='1'
               IF (ASSOCIATED(pw1%pw_grid, pw2%pw_grid)) THEN

                  IF (my_alpha == 1.0_dp) THEN
!$OMP PARALLEL WORKSHARE PRIVATE(i) DEFAULT(NONE) SHARED(pw1, pw2)
                     pw2%array = pw2%array + ${type2type("pw1%array", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
                  ELSE IF (my_alpha /= 0.0_dp) THEN
!$OMP PARALLEL WORKSHARE PRIVATE(i) DEFAULT(NONE) SHARED(pw2,pw1,my_alpha)
                     pw2%array = pw2%array + my_alpha*${type2type("pw1%array", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
                  END IF

               ELSE IF (pw_compatible(pw1%pw_grid, pw2%pw_grid) .OR. my_allow_noncompatible_grids) THEN

                  ng1 = SIZE(pw1%array)
                  ng2 = SIZE(pw2%array)
                  ng = MIN(ng1, ng2)

                  IF (pw1%pw_grid%spherical) THEN
                     IF (my_alpha == 1.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i) DEFAULT(NONE) SHARED(ng, pw1, pw2)
                        DO i = 1, ng
                           pw2%array(i) = pw2%array(i) + ${type2type("pw1%array(i)", kind, kind2)}$
                        END DO
!$OMP END PARALLEL DO
                     ELSE IF (my_alpha /= 0.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i) DEFAULT(NONE) SHARED(pw2,pw1,my_alpha,ng)
                        DO i = 1, ng
                           pw2%array(i) = pw2%array(i) + my_alpha*${type2type("pw1%array(i)", kind, kind2)}$
                        END DO
!$OMP END PARALLEL DO
                     END IF
                  ELSE IF ((pw1%pw_grid%id_nr == pw2%pw_grid%reference)) THEN
                     #:if kind == 'c1d' and kind2 == 'c1d'
                     IF (.TRUE.) THEN
                        IF (ng > 0 .AND. my_alpha /= 0.0_dp) THEN
                           CALL cp2k_hpc_pw_axpy_c1d_gidx(INT(ng, KIND=C_INT64_T), my_alpha, &
                                                           MERGE(0_C_INT, 1_C_INT, ng1 >= ng2), &
                                                           pw2%pw_grid%gidx, pw1%array, pw2%array)
                        END IF
                     ELSE IF (ng1 >= ng2) THEN
                     #:else
                     IF (ng1 >= ng2) THEN
                     #:endif
                        IF (my_alpha == 1.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(ng, pw1, pw2)
                           DO i = 1, ng
                              j = pw2%pw_grid%gidx(i)
                              pw2%array(i) = pw2%array(i) + ${type2type("pw1%array(j)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        ELSE IF (my_alpha /= 0.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(my_alpha, ng, pw1, pw2)
                           DO i = 1, ng
                              j = pw2%pw_grid%gidx(i)
                              pw2%array(i) = pw2%array(i) + my_alpha*${type2type("pw1%array(j)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        END IF
                     ELSE
                        IF (my_alpha == 1.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(ng, pw1, pw2)
                           DO i = 1, ng
                              j = pw2%pw_grid%gidx(i)
                              pw2%array(j) = pw2%array(j) + ${type2type("pw1%array(i)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        ELSE IF (my_alpha /= 0.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(my_alpha, ng, pw1, pw2)
                           DO i = 1, ng
                              j = pw2%pw_grid%gidx(i)
                              pw2%array(j) = pw2%array(j) + my_alpha*${type2type("pw1%array(i)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        END IF
                     END IF
                  ELSE IF ((pw2%pw_grid%id_nr == pw1%pw_grid%reference)) THEN
                     #:if kind == 'c1d' and kind2 == 'c1d'
                     IF (.TRUE.) THEN
                        IF (ng > 0 .AND. my_alpha /= 0.0_dp) THEN
                           CALL cp2k_hpc_pw_axpy_c1d_gidx(INT(ng, KIND=C_INT64_T), my_alpha, &
                                                           MERGE(0_C_INT, 1_C_INT, ng1 >= ng2), &
                                                           pw1%pw_grid%gidx, pw1%array, pw2%array)
                        END IF
                     ELSE IF (ng1 >= ng2) THEN
                     #:else
                     IF (ng1 >= ng2) THEN
                     #:endif
                        IF (my_alpha == 1.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(ng, pw1, pw2)
                           DO i = 1, ng
                              j = pw1%pw_grid%gidx(i)
                              pw2%array(i) = pw2%array(i) + ${type2type("pw1%array(j)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        ELSE IF (my_alpha /= 0.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(my_alpha, ng, pw1, pw2)
                           DO i = 1, ng
                              j = pw1%pw_grid%gidx(i)
                              pw2%array(i) = pw2%array(i) + my_alpha*${type2type("pw1%array(j)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        END IF
                     ELSE
                        IF (my_alpha == 1.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(ng, pw1, pw2)
                           DO i = 1, ng
                              j = pw1%pw_grid%gidx(i)
                              pw2%array(j) = pw2%array(j) + ${type2type("pw1%array(i)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        ELSE IF (my_alpha /= 0.0_dp) THEN
!$OMP PARALLEL DO PRIVATE(i,j) DEFAULT(NONE) SHARED(my_alpha, ng, pw1, pw2)
                           DO i = 1, ng
                              j = pw1%pw_grid%gidx(i)
                              pw2%array(j) = pw2%array(j) + my_alpha*${type2type("pw1%array(i)", kind, kind2)}$
                           END DO
!$OMP END PARALLEL DO
                        END IF
                     END IF
                  ELSE
                     CPABORT("Grids not compatible")
                  END IF
                  #:else
                  IF (ASSOCIATED(pw1%pw_grid, pw2%pw_grid)) THEN
                     #:if kind == 'r3d' and kind2 == 'r3d'
                        CALL pw_axpy_r1d(SIZE(pw2%array), pw1%array, pw2%array, my_alpha)
                     #:else
                        IF (my_alpha == 1.0_dp) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw1, pw2)
                           pw2%array = pw2%array + ${type2type("pw1%array", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
                        ELSE IF (my_alpha /= 0.0_dp) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw1, pw2, my_alpha)
                           pw2%array = pw2%array + my_alpha*${type2type("pw1%array", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
                        END IF
                     #:endif

                  ELSE IF (pw_compatible(pw1%pw_grid, pw2%pw_grid) .OR. my_allow_noncompatible_grids) THEN

                     IF (ANY(SHAPE(pw1%array) /= SHAPE(pw2%array))) &
                        CPABORT("Noncommensurate grids not implemented for 3D grids!")

                     #:if kind == 'r3d' and kind2 == 'r3d'
                        CALL pw_axpy_r1d(SIZE(pw2%array), pw1%array, pw2%array, my_alpha)
                     #:else
                        IF (my_alpha == 1.0_dp) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw1,pw2)
                           pw2%array = pw2%array + ${type2type("pw1%array", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
                        ELSE IF (my_alpha /= 0.0_dp) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw1,pw2,my_alpha)
                           pw2%array = pw2%array + my_alpha*${type2type("pw1%array", kind, kind2)}$
!$OMP END PARALLEL WORKSHARE
                        END IF
                     #:endif
                     #:endif

                  ELSE

                     CPABORT("Grids not compatible")

                  END IF

                  CALL timestop(handle)

                  END SUBROUTINE pw_axpy_${kind}$_${kind2}$_${space}$

! **************************************************************************************************
!> \brief pw_out = pw_out + alpha * pw1 * pw2
!>      alpha defaults to 1
!> \param pw_out ...
!> \param pw1 ...
!> \param pw2 ...
!> \param alpha ...
!> \author JGH
! **************************************************************************************************
                  SUBROUTINE pw_multiply_${kind}$_${kind2}$_${space}$ (pw_out, pw1, pw2, alpha)

                     TYPE(pw_${kind}$_${space}$_type), INTENT(INOUT)                       :: pw_out
                     TYPE(pw_${kind}$_${space}$_type), INTENT(IN)                          :: pw1
                     TYPE(pw_${kind2}$_${space}$_type), INTENT(IN) :: pw2
                     REAL(KIND=dp), INTENT(IN), OPTIONAL                :: alpha

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_multiply'

                     INTEGER                                            :: handle
                     REAL(KIND=dp)                                      :: my_alpha

                     CALL timeset(routineN, handle)

                     my_alpha = 1.0_dp
                     IF (PRESENT(alpha)) my_alpha = alpha

                     IF (.NOT. ASSOCIATED(pw_out%pw_grid, pw1%pw_grid) .OR. .NOT. ASSOCIATED(pw_out%pw_grid, pw2%pw_grid)) &
                        CPABORT("pw_multiply not implemented for non-identical grids!")

#if !defined(__INTEL_LLVM_COMPILER) || (20250000 <= __INTEL_LLVM_COMPILER)
                     IF (my_alpha == 1.0_dp) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw_out, pw1, pw2)
                        pw_out%array = pw_out%array + pw1%array*${type2type("pw2%array", kind2, kind)}$
!$OMP END PARALLEL WORKSHARE
                     ELSE
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(my_alpha, pw_out, pw1, pw2)
                        pw_out%array = pw_out%array + my_alpha*pw1%array*${type2type("pw2%array", kind2, kind)}$
!$OMP END PARALLEL WORKSHARE
                     END IF
#else
                     IF (my_alpha == 1.0_dp) THEN
                        pw_out%array = pw_out%array + pw1%array*${type2type("pw2%array", kind2, kind)}$
                     ELSE
                        pw_out%array = pw_out%array + my_alpha*pw1%array*${type2type("pw2%array", kind2, kind)}$
                     END IF
#endif

                     CALL timestop(handle)

                  END SUBROUTINE pw_multiply_${kind}$_${kind2}$_${space}$

! **************************************************************************************************
!> \brief ...
!> \param pw1 ...
!> \param pw2 ...
! **************************************************************************************************
                  SUBROUTINE pw_multiply_with_${kind}$_${kind2}$_${space}$ (pw1, pw2)
                     TYPE(pw_${kind}$_${space}$_type), INTENT(INOUT)                       :: pw1
                     TYPE(pw_${kind2}$_${space}$_type), INTENT(IN)                          :: pw2

                     CHARACTER(LEN=*), PARAMETER                        :: routineN = 'pw_multiply_with'

                     INTEGER                                            :: handle

                     CALL timeset(routineN, handle)

                     IF (.NOT. ASSOCIATED(pw1%pw_grid, pw2%pw_grid)) &
                        CPABORT("Incompatible grids!")

!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw1,pw2)
                     pw1%array = pw1%array*${type2type("pw2%array", kind2, kind)}$
!$OMP END PARALLEL WORKSHARE

                     CALL timestop(handle)

                  END SUBROUTINE pw_multiply_with_${kind}$_${kind2}$_${space}$

! **************************************************************************************************
!> \brief Calculate integral over unit cell for functions in plane wave basis
!>      only returns the real part of it ......
!> \param pw1 ...
!> \param pw2 ...
!> \param sumtype ...
!> \param just_sum ...
!> \param local_only ...
!> \return ...
!> \par History
!>      JGH (14-Mar-2001) : Parallel sum and some tests, HALFSPACE case
!> \author apsi
! **************************************************************************************************
               FUNCTION pw_integral_ab_${kind}$_${kind2}$_${space}$ (pw1, pw2, sumtype, just_sum, local_only) RESULT(integral_value)

                     TYPE(pw_${kind}$_${space}$_type), INTENT(IN)                          :: pw1
                     TYPE(pw_${kind2}$_${space}$_type), INTENT(IN)                          :: pw2
                     INTEGER, INTENT(IN), OPTIONAL                      :: sumtype
                     LOGICAL, INTENT(IN), OPTIONAL                      :: just_sum, local_only
                     REAL(KIND=dp)                                      :: integral_value

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_integral_ab_${kind}$_${kind2}$_${space}$'

                     INTEGER                                            :: handle, loc_sumtype
                     LOGICAL                                            :: my_just_sum, my_local_only

                     CALL timeset(routineN, handle)

                     loc_sumtype = do_accurate_sum
                     IF (PRESENT(sumtype)) loc_sumtype = sumtype

                     my_local_only = .FALSE.
                     IF (PRESENT(local_only)) my_local_only = local_only

                     IF (.NOT. ASSOCIATED(pw1%pw_grid, pw2%pw_grid)) THEN
                        CPABORT("Grids incompatible")
                     END IF

                     my_just_sum = .FALSE.
                     IF (PRESENT(just_sum)) my_just_sum = just_sum

                     ! do standard sum
                     IF (loc_sumtype == do_standard_sum) THEN

                        ! Do standard sum

                        #:if kind=="r1d" and kind2=="r1d"
                           integral_value = DOT_PRODUCT(pw1%array, pw2%array)
                        #:elif kind=="r3d" and kind2=="r3d"
                           integral_value = SUM(pw1%array*pw2%array)
                        #:elif kind[0]=="r"
                           integral_value = SUM(pw1%array*REAL(pw2%array, KIND=dp)) !? complex bit
                        #:elif kind2[0]=="r"
                           integral_value = SUM(REAL(pw1%array, KIND=dp)*pw2%array) !? complex bit
                        #:else
                           integral_value = SUM(REAL(CONJG(pw1%array) &
                                                     *pw2%array, KIND=dp)) !? complex bit
                        #:endif

                     ELSE

                        ! Do accurate sum
                        #:if kind[0]=="r" and kind2[0]=="r"
                           integral_value = accurate_dot_product(pw1%array, pw2%array)
                        #:elif kind[0]=="r"
                           integral_value = accurate_sum(pw1%array*REAL(pw2%array, KIND=dp)) !? complex bit
                        #:elif kind2[0]=="r"
                           integral_value = accurate_sum(REAL(pw1%array, KIND=dp)*pw2%array) !? complex bit
                        #:else
                           integral_value = accurate_sum(REAL(CONJG(pw1%array)*pw2%array, KIND=dp))
                        #:endif

                     END IF

                     IF (.NOT. my_just_sum) THEN
                        #:if space == "rs"
                           integral_value = integral_value*pw1%pw_grid%dvol
                        #:elif space == "gs"
                           integral_value = integral_value*pw1%pw_grid%vol
                        #:else
                           #:stop "Unknown space: "+space
                        #:endif
                     END IF

                     #:if kind[1]=="1"
                        IF (pw1%pw_grid%grid_span == HALFSPACE) THEN
                           integral_value = 2.0_dp*integral_value
                           IF (pw1%pw_grid%have_g0) integral_value = integral_value - &
                           #:if kind[0]=="c"
                                                                     REAL(CONJG(pw1%array(1))*pw2%array(1), KIND=dp)
                              #:elif kind2[0]=="r"
                              pw1%array(1)*pw2%array(1)
                              #:else
                              pw1%array(1)*REAL(pw2%array(1), KIND=dp)
                              #:endif
                           END IF
                        #:endif

                        IF (.NOT. my_local_only .AND. pw1%pw_grid%para%mode == PW_MODE_DISTRIBUTED) &
                           CALL pw1%pw_grid%para%group%sum(integral_value)

                        CALL timestop(handle)

                     END FUNCTION pw_integral_ab_${kind}$_${kind2}$_${space}$
                     #:endfor

                     #:if kind[1]=="1"
! **************************************************************************************************
!> \brief ...
!> \param pw1 ...
!> \param pw2 ...
!> \return ...
! **************************************************************************************************
                        FUNCTION pw_integral_a2b_${kind}$_${kind2}$ (pw1, pw2) RESULT(integral_value)

                           TYPE(pw_${kind}$_gs_type), INTENT(IN)                          :: pw1
                           TYPE(pw_${kind2}$_gs_type), INTENT(IN) :: pw2
                           REAL(KIND=dp)                                      :: integral_value

                           CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_integral_a2b'

                           INTEGER                                            :: handle

                           CALL timeset(routineN, handle)

                           IF (.NOT. ASSOCIATED(pw1%pw_grid, pw2%pw_grid)) THEN
                              CPABORT("Grids incompatible")
                           END IF

                           #:if kind[0]=="c"
                              #:if kind2[0]=="c"
                                 integral_value = accurate_sum(REAL(CONJG(pw1%array)*pw2%array, KIND=dp)*pw1%pw_grid%gsq)
                              #:else
                                 integral_value = accurate_sum(REAL(CONJG(pw1%array), KIND=dp)*pw2%array*pw1%pw_grid%gsq)
                              #:endif
                           #:elif kind2[0]=="c"
                              integral_value = accurate_sum(pw1%array*REAL(pw2%array, KIND=dp)*pw1%pw_grid%gsq)
                           #:else
                              integral_value = accurate_sum(pw1%array*pw2%array*pw1%pw_grid%gsq)
                           #:endif
                           IF (pw1%pw_grid%grid_span == HALFSPACE) THEN
                              integral_value = 2.0_dp*integral_value
                           END IF

                           integral_value = integral_value*pw1%pw_grid%vol

                           IF (pw1%pw_grid%para%mode == PW_MODE_DISTRIBUTED) &
                              CALL pw1%pw_grid%para%group%sum(integral_value)
                           CALL timestop(handle)

                        END FUNCTION pw_integral_a2b_${kind}$_${kind2}$
                     #:endif
                  #:endfor

                  #:for kind, type, kind2, type2 in pw_list2
                     #:for space in pw_spaces
                        #:for space2 in pw_spaces

                           #:if space != space2 and ((space=="rs" and kind[1]=="3" and kind2[0]=="c") or (space=="gs" and kind2[1]=="3" and kind[0]=="c"))
! **************************************************************************************************
!> \brief Generic function for 3d FFT of a coefficient_type or pw_r3d_rs_type
!> \param pw1 ...
!> \param pw2 ...
!> \param debug ...
!> \par History
!>      JGH (30-12-2000): New setup of functions and adaptation to parallelism
!>      JGH (04-01-2001): Moved routine from pws to this module, only covers
!>                        pw_types, no more coefficient types
!> \author apsi
!> \note
!>       fft_wrap_pw1pw2
! **************************************************************************************************
                              SUBROUTINE fft_wrap_pw1pw2_${kind}$_${kind2}$_${space}$_${space2}$ (pw1, pw2, debug)

                                 TYPE(pw_${kind}$_${space}$_type), INTENT(IN)                  :: pw1
                                 TYPE(pw_${kind2}$_${space2}$_type), INTENT(INOUT)               :: pw2
                                 LOGICAL, INTENT(IN), OPTIONAL                      :: debug

                                 CHARACTER(len=*), PARAMETER                        :: routineN = 'fft_wrap_pw1pw2'

                                 COMPLEX(KIND=dp), DIMENSION(:, :), CONTIGUOUS, POINTER         :: grays
                                 COMPLEX(KIND=dp), DIMENSION(:, :, :), CONTIGUOUS, POINTER      :: c_in, c_out
                                 INTEGER                                            ::  handle, handle2, my_pos, nrays, &
                                                                                       out_unit
                                 #:if (space=="rs" and kind=="r3d" and kind2=="c1d") or (space=="gs" and kind=="c1d" and kind2=="r3d")
                                    INTEGER, DIMENSION(3)                              :: nloc
                                    LOGICAL                                            :: c_in_leased
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
                                    LOGICAL                                            :: use_pw_gpu
#endif
                                 #:endif
                                 #:if space=="rs" and (kind=="r3d" or kind=="c3d") and kind2=="c1d"
                                    REAL(KIND=dp)                                      :: gscale
                                 #:endif
                                 INTEGER, DIMENSION(:), POINTER                     :: n
                                 LOGICAL                                            :: test

                                 CALL timeset(routineN, handle2)
                                 out_unit = cp_logger_get_default_io_unit()
                                 CALL timeset(routineN//"_"//TRIM(ADJUSTL(cp_to_string( &
                                                                          CEILING(pw1%pw_grid%cutoff/10)*10))), handle)

                                 NULLIFY (c_in)
                                 NULLIFY (c_out)

                                 IF (PRESENT(debug)) THEN
                                    test = debug
                                 ELSE
                                    test = .FALSE.
                                 END IF

                                 !..check if grids are compatible
                                 IF (.NOT. ASSOCIATED(pw1%pw_grid, pw2%pw_grid)) THEN
                                    IF (pw1%pw_grid%dvol /= pw2%pw_grid%dvol) THEN
                                       CPABORT("PW grids not compatible")
                                    END IF
                                    IF (pw1%pw_grid%para%group /= pw2%pw_grid%para%group) THEN
                                       CPABORT("PW grids have not compatible MPI groups")
                                    END IF
                                 END IF

                                 n => pw1%pw_grid%npts

                                 IF (pw1%pw_grid%para%mode == PW_MODE_LOCAL) THEN

                                    !
                                    !..replicated data, use local FFT
                                    !

                                    IF (test .AND. out_unit > 0) THEN
                                       WRITE (out_unit, '(A)') " FFT Protocol "
                                       #:if space=="rs"
                                          WRITE (out_unit, '(A,T76,A)') "  Transform direction ", "FWFFT"
                                          WRITE (out_unit, '(A,T72,A)') "  in space ", "REALSPACE"
                                          WRITE (out_unit, '(A,T72,A)') "  out space ", "REALSPACE"
                                       #:else
                                          WRITE (out_unit, '(A,T76,A)') "  Transform direction ", "BWFFT"
                                          WRITE (out_unit, '(A,T66,A)') "  in space ", "RECIPROCALSPACE"
                                          WRITE (out_unit, '(A,T66,A)') "  out space ", "RECIPROCALSPACE"
                                       #:endif
                                    END IF

                                    #:if space=="rs"
                                       #:if kind==kind2=="c3d"
                                          c_in => pw1%array
                                          c_out => pw2%array
                                          CALL fft3d(FWFFT, n, c_in, c_out, debug=test)
                                       #:elif kind=="r3d" and kind2=="c3d"
                                          pw2%array = CMPLX(pw1%array, 0.0_dp, KIND=dp)
                                          c_out => pw2%array
                                          CALL fft3d(FWFFT, n, c_out, debug=test)
                                       #:elif kind=="c3d" and kind2=="c1d"
                                          c_in => pw1%array
                                          ALLOCATE (c_out(n(1), n(2), n(3)))
                                          ! transform
                                          CALL fft3d(FWFFT, n, c_in, c_out, debug=test)
                                          ! gather results
                                          IF (test .AND. out_unit > 0) WRITE (out_unit, '(A)') "  PW_GATHER : 3d -> 1d "
                                          CALL pw_gather_s_${kind2}$_c3d(pw2, c_out)
                                          DEALLOCATE (c_out)
                                       #:elif kind=="r3d" and kind2=="c1d"
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
                                          CALL pw_gpu_r3dc1d_3d(pw1, pw2)
#elif defined (__PW_FPGA)
                                          ALLOCATE (c_out(n(1), n(2), n(3)))
                                          ! check if bitstream for the fft size is present
                                          ! if not, perform fft3d in CPU
                                          IF (pw_fpga_init_bitstream(n) == 1) THEN
                                             CALL pw_copy_to_array(pw1, c_out)
#if (__PW_FPGA_SP && __PW_FPGA)
                                             CALL pw_fpga_r3dc1d_3d_sp(n, c_out)
#else
                                             CALL pw_fpga_r3dc1d_3d_dp(n, c_out)
#endif
                                             CALL zdscal(n(1)*n(2)*n(3), 1.0_dp/pw1%pw_grid%ngpts, c_out, 1)
                                             CALL pw_gather_s_${kind2}$_c3d(pw2, c_out)
                                          ELSE
                                             CALL pw_copy_to_array(pw1, c_out)
                                             CALL fft3d(FWFFT, n, c_out, debug=test)
                                             CALL pw_gather_s_${kind2}$_c3d(pw2, c_out)
                                          END IF
                                          DEALLOCATE (c_out)
#else
                                          ALLOCATE (c_out(n(1), n(2), n(3)))
                                          c_out = 0.0_dp
                                          CALL pw_copy_to_array(pw1, c_out)
                                          CALL fft3d(FWFFT, n, c_out, debug=test)
                                          CALL pw_gather_s_${kind2}$_c3d(pw2, c_out)
                                          DEALLOCATE (c_out)
#endif
                                       #:endif
                                    #:else
                                       #:if kind=="c3d" and kind2=="c3d"
                                          c_in => pw1%array
                                          c_out => pw2%array
                                          CALL fft3d(BWFFT, n, c_in, c_out, debug=test)
                                       #:elif kind=="c3d" and kind2=="r3d"
                                          c_in => pw1%array
                                          ALLOCATE (c_out(n(1), n(2), n(3)))
                                          CALL fft3d(BWFFT, n, c_in, c_out, debug=test)
                                          ! use real part only
                                          IF (test .AND. out_unit > 0) WRITE (out_unit, '(A)') "  REAL part "
                                          pw2%array = REAL(c_out, KIND=dp)
                                          DEALLOCATE (c_out)
                                       #:elif kind=="c1d" and kind2=="c3d"
                                          c_out => pw2%array
                                          IF (test .AND. out_unit > 0) WRITE (out_unit, '(A)') "  PW_SCATTER : 3d -> 1d "
                                          CALL pw_scatter_s_${kind}$_c3d(pw1, c_out)
                                          CALL fft3d(BWFFT, n, c_out, debug=test)
                                       #:elif kind=="c1d" and kind2=="r3d"
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
                                          CALL pw_gpu_c1dr3d_3d(pw1, pw2)
#elif defined (__PW_FPGA)
                                          ALLOCATE (c_out(n(1), n(2), n(3)))
                                          ! check if bitstream for the fft size is present
                                          ! if not, perform fft3d in CPU
                                          IF (pw_fpga_init_bitstream(n) == 1) THEN
                                             CALL pw_scatter_s_${kind}$_c3d(pw1, c_out)
                                             ! transform using FPGA
#if (__PW_FPGA_SP && __PW_FPGA)
                                             CALL pw_fpga_c1dr3d_3d_sp(n, c_out)
#else
                                             CALL pw_fpga_c1dr3d_3d_dp(n, c_out)
#endif
                                             CALL zdscal(n(1)*n(2)*n(3), 1.0_dp, c_out, 1)
                                             ! use real part only
                                             CALL pw_copy_from_array(pw2, c_out)
                                          ELSE
                                             IF (test .AND. out_unit > 0) WRITE (out_unit, '(A)') "  PW_SCATTER : 3d -> 1d "
                                             CALL pw_scatter_s_${kind}$_c3d(pw1, c_out)
                                             ! transform
                                             CALL fft3d(BWFFT, n, c_out, debug=test)
                                             ! use real part only
                                             IF (test .AND. out_unit > 0) WRITE (out_unit, '(A)') "  REAL part "
                                             CALL pw_copy_from_array(pw2, c_out)
                                          END IF
                                          DEALLOCATE (c_out)
#else
                                          ALLOCATE (c_out(n(1), n(2), n(3)))
                                          IF (test .AND. out_unit > 0) WRITE (out_unit, '(A)') "  PW_SCATTER : 3d -> 1d "
                                          CALL pw_scatter_s_${kind}$_c3d(pw1, c_out)
                                          ! transform
                                          CALL fft3d(BWFFT, n, c_out, debug=test)
                                          ! use real part only
                                          IF (test .AND. out_unit > 0) WRITE (out_unit, '(A)') "  REAL part "
                                          CALL pw_copy_from_array(pw2, c_out)
                                          DEALLOCATE (c_out)
#endif
                                       #:endif
                                    #:endif

                                    IF (test .AND. out_unit > 0) WRITE (out_unit, '(A)') " End of FFT Protocol "

                                 ELSE

                                    !
                                    !..parallel FFT
                                    !

                                    IF (test .AND. out_unit > 0) THEN
                                       WRITE (out_unit, '(A)') " FFT Protocol "
                                       #:if space=="rs"
                                          WRITE (out_unit, '(A,T76,A)') "  Transform direction ", "FWFFT"
                                          WRITE (out_unit, '(A,T72,A)') "  in space ", "REALSPACE"
                                          WRITE (out_unit, '(A,T72,A)') "  out space ", "REALSPACE"
                                       #:else
                                          WRITE (out_unit, '(A,T76,A)') "  Transform direction ", "BWFFT"
                                          WRITE (out_unit, '(A,T66,A)') "  in space ", "RECIPROCALSPACE"
                                          WRITE (out_unit, '(A,T66,A)') "  out space ", "RECIPROCALSPACE"
                                       #:endif
                                    END IF

                                    my_pos = pw1%pw_grid%para%group%mepos
                                    nrays = pw1%pw_grid%para%nyzray(my_pos)
                                    grays => pw1%pw_grid%grays

                                    #:if space=="rs"
                                       #:if kind=="c3d" and kind2=="c1d"
                                          !..prepare input
                                          c_in => pw1%array
                                          IF (.NOT. ps_plane_fills_grays(pw1%pw_grid, grays)) grays = z_zero
                                          !..transform
                                          gscale = 1.0_dp
                                          IF (pw1%pw_grid%para%ray_distribution) THEN
                                             IF (.NOT. test .AND. &
                                                 pw_hpc_fft_c3d_c1d(FWFFT, pw1%pw_grid, c_in, grays, gscale)) THEN
                                                CONTINUE
                                             ELSE
                                             CALL fft3d(FWFFT, n, c_in, grays, pw1%pw_grid%para%group, &
                                                        pw1%pw_grid%para%yzp, pw1%pw_grid%para%nyzray, &
                                                        pw1%pw_grid%para%bo, debug=test, &
                                                        yz_lin=pw1%pw_grid%para%yz_lin, &
                                                        yz_tile=pw1%pw_grid%para%yz_tile, scale_out=gscale)
                                             END IF
                                          ELSE
                                             CALL fft3d(FWFFT, n, c_in, grays, pw1%pw_grid%para%group, &
                                                        pw1%pw_grid%para%bo, debug=test)
                                          END IF
                                          !..prepare output
                                          IF (test .AND. out_unit > 0) &
                                             WRITE (out_unit, '(A)') "  PW_GATHER : 2d -> 1d "
                                          ! gscale is 1 unless fft3d left the normalization to the gather (exact either way)
                                          CALL pw_gather_p_${kind2}$ (pw2, grays, scale=gscale)
                                       #:elif kind=="r3d" and kind2=="c1d"
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
                                          ! (no ray dist. is not efficient in CUDA)
                                          use_pw_gpu = pw1%pw_grid%para%ray_distribution
                                          IF (use_pw_gpu) THEN
                                             CALL pw_gpu_r3dc1d_3d_ps(pw1, pw2)
                                          ELSE
#endif
                                             IF (.NOT. test .AND. pw1%pw_grid%para%ray_distribution .AND. &
                                                 pw_hpc_fft_r3d_c1d(FWFFT, pw1%pw_grid, pw1%array, pw2%array)) THEN
                                                CALL timestop(handle)
                                                CALL timestop(handle2)
                                                RETURN
                                             END IF
                                             IF (.NOT. ps_plane_fills_grays(pw1%pw_grid, grays)) grays = z_zero
                                             gscale = 1.0_dp
                                             IF (pw1%pw_grid%para%ray_distribution) THEN
                                                ! fft3d stages the real input itself
                                                CALL fft3d(FWFFT, n, gin=grays, rs_group=pw1%pw_grid%para%group, &
                                                           yzp=pw1%pw_grid%para%yzp, nyzray=pw1%pw_grid%para%nyzray, &
                                                           bo=pw1%pw_grid%para%bo, debug=test, &
                                                           yz_lin=pw1%pw_grid%para%yz_lin, &
                                                           yz_tile=pw1%pw_grid%para%yz_tile, r3d=pw1%array, scale_out=gscale)
                                             ELSE
!..   prepare input
                                                nloc = pw1%pw_grid%npts_local
                                                CALL fft_c3d_buffer_get(nloc, c_in, c_in_leased)
                                                CALL pw_copy_to_array(pw1, c_in)
                                                CALL fft3d(FWFFT, n, c_in, grays, pw1%pw_grid%para%group, &
                                                           pw1%pw_grid%para%bo, debug=test)
                                                CALL fft_c3d_buffer_put(c_in, c_in_leased)
                                             END IF
                                             !..prepare output
                                             IF (test .AND. out_unit > 0) &
                                                WRITE (out_unit, '(A)') "  PW_GATHER : 2d -> 1d "
                                             ! gscale is 1 unless fft3d left the normalization to the gather (exact either way)
                                             CALL pw_gather_p_${kind2}$ (pw2, grays, scale=gscale)

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
                                          END IF
#endif
                                       #:endif
                                    #:else
                                       #:if kind=="c1d" and kind2=="c3d"
                                          !..prepare input
                                          IF (test .AND. out_unit > 0) &
                                             WRITE (out_unit, '(A)') "  PW_SCATTER : 2d -> 1d "
                                          CALL pw_scatter_p_${kind}$ (pw1, grays)
                                          c_in => pw2%array
                                          !..transform
                                          IF (pw1%pw_grid%para%ray_distribution) THEN
                                             IF (.NOT. test .AND. &
                                                 pw_hpc_fft_c3d_c1d(BWFFT, pw1%pw_grid, c_in, grays)) THEN
                                                CONTINUE
                                             ELSE
                                             CALL fft3d(BWFFT, n, c_in, grays, pw1%pw_grid%para%group, &
                                                        pw1%pw_grid%para%yzp, pw1%pw_grid%para%nyzray, &
                                                        pw1%pw_grid%para%bo, debug=test, &
                                                        yz_lin=pw1%pw_grid%para%yz_lin, &
                                                        yz_tile=pw1%pw_grid%para%yz_tile)
                                             END IF
                                          ELSE
                                             CALL fft3d(BWFFT, n, c_in, grays, pw1%pw_grid%para%group, &
                                                        pw1%pw_grid%para%bo, debug=test)
                                          END IF
                                          !..prepare output (nothing to do)
                                       #:elif kind=="c1d" and kind2=="r3d"
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
                                          ! (no ray dist. is not efficient in CUDA)
                                          use_pw_gpu = pw1%pw_grid%para%ray_distribution
                                          IF (use_pw_gpu) THEN
                                             CALL pw_gpu_c1dr3d_3d_ps(pw1, pw2)
                                          ELSE
#endif
                                             IF (.NOT. test .AND. pw1%pw_grid%para%ray_distribution .AND. &
                                                 pw_hpc_fft_r3d_c1d(BWFFT, pw1%pw_grid, pw2%array, pw1%array)) THEN
                                                CALL timestop(handle)
                                                CALL timestop(handle2)
                                                RETURN
                                             END IF
!..   prepare input
                                             IF (test .AND. out_unit > 0) &
                                                WRITE (out_unit, '(A)') "  PW_SCATTER : 2d -> 1d "
                                             CALL pw_scatter_p_${kind}$ (pw1, grays)
                                             !..transform
                                             IF (pw1%pw_grid%para%ray_distribution) THEN
                                                ! fft3d writes the real part of the result itself
                                                IF (test .AND. out_unit > 0) &
                                                   WRITE (out_unit, '(A)') "  Real part "
                                                CALL fft3d(BWFFT, n, gin=grays, rs_group=pw1%pw_grid%para%group, &
                                                           yzp=pw1%pw_grid%para%yzp, nyzray=pw1%pw_grid%para%nyzray, &
                                                           bo=pw1%pw_grid%para%bo, debug=test, &
                                                           yz_lin=pw1%pw_grid%para%yz_lin, &
                                                           yz_tile=pw1%pw_grid%para%yz_tile, r3d=pw2%array)
                                             ELSE
                                                nloc = pw2%pw_grid%npts_local
                                                CALL fft_c3d_buffer_get(nloc, c_in, c_in_leased)
                                                CALL fft3d(BWFFT, n, c_in, grays, pw1%pw_grid%para%group, &
                                                           pw1%pw_grid%para%bo, debug=test)
                                                !..prepare output
                                                IF (test .AND. out_unit > 0) &
                                                   WRITE (out_unit, '(A)') "  Real part "
                                                CALL pw_copy_from_array(pw2, c_in)
                                                CALL fft_c3d_buffer_put(c_in, c_in_leased)
                                             END IF
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
                                          END IF
#endif
                                       #:endif
                                    #:endif
                                 END IF

                                 IF (test .AND. out_unit > 0) THEN
                                    WRITE (out_unit, '(A)') " End of FFT Protocol "
                                 END IF

                                 CALL timestop(handle)
                                 CALL timestop(handle2)

                              END SUBROUTINE fft_wrap_pw1pw2_${kind}$_${kind2}$_${space}$_${space2}$
                           #:endif
                        #:endfor
                     #:endfor

                     #:if kind[1]=='1' and kind2[1]=='3'

! **************************************************************************************************
!> \brief Gathers the pw vector from a 3d data field
!> \param pw ...
!> \param c ...
!> \param scale ...
!> \par History
!>      none
!> \author JGH
! **************************************************************************************************
                        SUBROUTINE pw_gather_s_${kind}$_${kind2}$_2(pw1, pw2, scale)

                           TYPE(pw_${kind2}$_gs_type), INTENT(IN)                       :: pw1
                           TYPE(pw_${kind}$_gs_type), INTENT(INOUT)   :: pw2
                           REAL(KIND=dp), INTENT(IN), OPTIONAL                :: scale

                           CALL pw_gather_s_${kind}$_${kind2}$ (pw2, pw1%array, scale)

                        END SUBROUTINE pw_gather_s_${kind}$_${kind2}$_2

! **************************************************************************************************
!> \brief Gathers the pw vector from a 3d data field
!> \param pw ...
!> \param c ...
!> \param scale ...
!> \par History
!>      none
!> \author JGH
! **************************************************************************************************
                        SUBROUTINE pw_gather_s_${kind}$_${kind2}$ (pw, c, scale)

                           TYPE(pw_${kind}$_gs_type), INTENT(INOUT)                       :: pw
                           ${type2}$, CONTIGUOUS, INTENT(IN)   :: c
                           REAL(KIND=dp), INTENT(IN), OPTIONAL                :: scale

                           CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_gather_s'

                           INTEGER                                            :: gpt, handle, l, m, n

                           CALL timeset(routineN, handle)

                           ASSOCIATE (mapl => pw%pw_grid%mapl%pos, mapm => pw%pw_grid%mapm%pos, mapn => pw%pw_grid%mapn%pos, &
                                      ngpts => SIZE(pw%pw_grid%gsq), ghat => pw%pw_grid%g_hat)

                              IF (PRESENT(scale)) THEN
!$OMP PARALLEL DO PRIVATE(gpt, l, m, n) DEFAULT(NONE) SHARED(c, pw, scale)
                                 DO gpt = 1, ngpts
                                    l = mapl(ghat(1, gpt)) + 1
                                    m = mapm(ghat(2, gpt)) + 1
                                    n = mapn(ghat(3, gpt)) + 1
                                    pw%array(gpt) = scale*${type2type("c(l, m, n)", kind2, kind)}$
                                 END DO
!$OMP END PARALLEL DO
                              ELSE
!$OMP PARALLEL DO PRIVATE(gpt, l, m, n) DEFAULT(NONE) SHARED(c, pw)
                                 DO gpt = 1, ngpts
                                    l = mapl(ghat(1, gpt)) + 1
                                    m = mapm(ghat(2, gpt)) + 1
                                    n = mapn(ghat(3, gpt)) + 1
                                    pw%array(gpt) = ${type2type("c(l, m, n)", kind2, kind)}$
                                 END DO
!$OMP END PARALLEL DO
                              END IF

                           END ASSOCIATE

                           CALL timestop(handle)

                        END SUBROUTINE pw_gather_s_${kind}$_${kind2}$

! **************************************************************************************************
!> \brief Scatters a pw vector to a 3d data field
!> \param pw ...
!> \param c ...
!> \param scale ...
!> \par History
!>      none
!> \author JGH
! **************************************************************************************************
                        SUBROUTINE pw_scatter_s_${kind}$_${kind2}$_2(pw1, pw2, scale)

                           TYPE(pw_${kind}$_gs_type), INTENT(IN)                 :: pw1
                           TYPE(pw_${kind2}$_gs_type), INTENT(INOUT)               :: pw2
                           REAL(KIND=dp), INTENT(IN), OPTIONAL                :: scale

                           CALL pw_scatter_s_${kind}$_${kind2}$ (pw1, pw2%array, scale)

                        END SUBROUTINE pw_scatter_s_${kind}$_${kind2}$_2

! **************************************************************************************************
!> \brief Scatters a pw vector to a 3d data field
!> \param pw ...
!> \param c ...
!> \param scale ...
!> \par History
!>      none
!> \author JGH
! **************************************************************************************************
                        SUBROUTINE pw_scatter_s_${kind}$_${kind2}$ (pw, c, scale)

                           TYPE(pw_${kind}$_gs_type), INTENT(IN)                 :: pw
                           ${type2}$, CONTIGUOUS, INTENT(INOUT)               :: c
                           REAL(KIND=dp), INTENT(IN), OPTIONAL                :: scale

                           CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_scatter_s'

                           INTEGER                                            :: gpt, handle, l, m, n

                           CALL timeset(routineN, handle)

                           ASSOCIATE (mapl => pw%pw_grid%mapl%pos, mapm => pw%pw_grid%mapm%pos, mapn => pw%pw_grid%mapn%pos, &
                                      ghat => pw%pw_grid%g_hat, ngpts => SIZE(pw%pw_grid%gsq))

                              ! should only zero the unused bits (but the zero is needed)
                              IF (.NOT. PRESENT(scale)) c = 0.0_dp

                              IF (PRESENT(scale)) THEN
!$OMP PARALLEL DO PRIVATE(gpt, l, m, n) DEFAULT(NONE) SHARED(c, pw, scale)
                                 DO gpt = 1, ngpts
                                    l = mapl(ghat(1, gpt)) + 1
                                    m = mapm(ghat(2, gpt)) + 1
                                    n = mapn(ghat(3, gpt)) + 1
                                    c(l, m, n) = scale*${type2type("pw%array(gpt)", kind, kind2)}$
                                 END DO
!$OMP END PARALLEL DO
                              ELSE
!$OMP PARALLEL DO PRIVATE(gpt, l, m, n) DEFAULT(NONE) SHARED(c, pw)
                                 DO gpt = 1, ngpts
                                    l = mapl(ghat(1, gpt)) + 1
                                    m = mapm(ghat(2, gpt)) + 1
                                    n = mapn(ghat(3, gpt)) + 1
                                    c(l, m, n) = ${type2type("pw%array(gpt)", kind, kind2)}$
                                 END DO
!$OMP END PARALLEL DO
                              END IF

                           END ASSOCIATE

                           IF (pw%pw_grid%grid_span == HALFSPACE) THEN

                              ASSOCIATE (mapl => pw%pw_grid%mapl%neg, mapm => pw%pw_grid%mapm%neg, mapn => pw%pw_grid%mapn%neg, &
                                         ghat => pw%pw_grid%g_hat, ngpts => SIZE(pw%pw_grid%gsq))

                                 IF (PRESENT(scale)) THEN
!$OMP PARALLEL DO PRIVATE(gpt, l, m, n) DEFAULT(NONE) SHARED(c, pw, scale)
                                    DO gpt = 1, ngpts
                                       l = mapl(ghat(1, gpt)) + 1
                                       m = mapm(ghat(2, gpt)) + 1
                                       n = mapn(ghat(3, gpt)) + 1
                                       c(l, m, n) = scale*#{if kind[0]=="c" and kind2[0]=="c"}#CONJG#{endif}#(${type2type("pw%array(gpt)", kind, kind2)}$)
                                    END DO
!$OMP END PARALLEL DO
                                 ELSE
!$OMP PARALLEL DO PRIVATE(gpt, l, m, n) DEFAULT(NONE) SHARED(c, pw)
                                    DO gpt = 1, ngpts
                                       l = mapl(ghat(1, gpt)) + 1
                                       m = mapm(ghat(2, gpt)) + 1
                                       n = mapn(ghat(3, gpt)) + 1
                                       c(l, m, n) = #{if kind[0]=="c" and kind2[0]=="c"}#CONJG#{endif}#(${type2type("pw%array(gpt)", kind, kind2)}$)
                                    END DO
!$OMP END PARALLEL DO
                                 END IF

                              END ASSOCIATE

                           END IF

                           CALL timestop(handle)

                        END SUBROUTINE pw_scatter_s_${kind}$_${kind2}$
                     #:endif
                  #:endfor

! **************************************************************************************************
!> \brief Multiply all data points with a Gaussian damping factor
!>        Needed for longrange Coulomb potential
!>        V(\vec r)=erf(omega*r)/r
!>        V(\vec g)=\frac{4*\pi}{g**2}*exp(-g**2/omega**2)
!> \param pw ...
!> \param omega ...
!> \par History
!>      Frederick Stein (12-04-2019) created
!> \author Frederick Stein (12-Apr-2019)
!> \note
!>      Performs a Gaussian damping
! **************************************************************************************************
                  SUBROUTINE pw_gauss_damp(pw, omega)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: pw
                     REAL(KIND=dp), INTENT(IN)                          :: omega

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_gauss_damp'

                     INTEGER                                            :: handle, i
                     REAL(KIND=dp)                                      :: omega_2, tmp

                     CALL timeset(routineN, handle)
                     CPASSERT(omega >= 0)

                     omega_2 = omega*omega
                     omega_2 = 0.25_dp/omega_2

!$OMP PARALLEL DO DEFAULT(NONE) PRIVATE(i,tmp) SHARED(pw,omega_2)
                     DO i = 1, SIZE(pw%array)
                        tmp = EXP(-pw%pw_grid%gsq(i)*omega_2)
                        pw%array(i) = pw%array(i)*tmp
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_gauss_damp

! **************************************************************************************************
!> \brief Multiply all data points with the logarithmic derivative of a Gaussian
!> \param pw ...
!> \param omega ...
!> \note
!>      Performs a Gaussian damping
! **************************************************************************************************
                  SUBROUTINE pw_log_deriv_gauss(pw, omega)

                     TYPE(pw_c1d_gs_type), INTENT(IN)                          :: pw
                     REAL(KIND=dp), INTENT(IN)                          :: omega

                     CHARACTER(len=*), PARAMETER :: routineN = 'pw_log_deriv_gauss'

                     INTEGER                                            :: handle, i
                     REAL(KIND=dp)                                      :: omega_2, tmp

                     CALL timeset(routineN, handle)
                     CPASSERT(omega >= 0)

                     omega_2 = omega*omega
                     omega_2 = 0.25_dp/omega_2

!$OMP PARALLEL DO DEFAULT(NONE) PRIVATE(i,tmp) SHARED(pw,omega_2)
                     DO i = 1, SIZE(pw%array)
                        tmp = 1.0_dp + omega_2*pw%pw_grid%gsq(i)
                        pw%array(i) = pw%array(i)*tmp
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)
                  END SUBROUTINE pw_log_deriv_gauss

! **************************************************************************************************
!> \brief Multiply all data points with a Gaussian damping factor
!>        Needed for longrange Coulomb potential
!>        V(\vec r)=erf(omega*r)/r
!>        V(\vec g)=\frac{4*\pi}{g**2}*exp(-g**2/omega**2)
!> \param pw ...
!> \param omega ...
!> \par History
!>      Frederick Stein (12-04-2019) created
!> \author Frederick Stein (12-Apr-2019)
!> \note
!>      Performs a Gaussian damping
! **************************************************************************************************
                  SUBROUTINE pw_compl_gauss_damp(pw, omega)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: pw
                     REAL(KIND=dp), INTENT(IN)                          :: omega

                     CHARACTER(len=*), PARAMETER :: routineN = 'pw_compl_gauss_damp'

                     INTEGER                                            :: cnt, handle, i
                     REAL(KIND=dp)                                      :: omega_2, tmp, tmp2

                     CALL timeset(routineN, handle)

                     omega_2 = omega*omega
                     omega_2 = 0.25_dp/omega_2

                     cnt = SIZE(pw%array)

!$OMP PARALLEL DO PRIVATE(i, tmp, tmp2) DEFAULT(NONE) SHARED(cnt, pw,omega_2)
                     DO i = 1, cnt
                        tmp = -omega_2*pw%pw_grid%gsq(i)
                        IF (ABS(tmp) > 1.0E-5_dp) THEN
                           tmp2 = 1.0_dp - EXP(tmp)
                        ELSE
                           tmp2 = tmp + 0.5_dp*tmp*(tmp + (1.0_dp/3.0_dp)*tmp**2)
                        END IF
                        pw%array(i) = pw%array(i)*tmp2
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_compl_gauss_damp

! **************************************************************************************************
!> \brief Multiply all data points with the logarithmic derivative of the complementary Gaussian damping factor
!> \param pw ...
!> \param omega ...
!> \note
! **************************************************************************************************
                  SUBROUTINE pw_log_deriv_compl_gauss(pw, omega)

                     TYPE(pw_c1d_gs_type), INTENT(IN)                          :: pw
                     REAL(KIND=dp), INTENT(IN)                          :: omega

                     CHARACTER(len=*), PARAMETER :: routineN = 'pw_log_deriv_compl_gauss'

                     INTEGER                                            :: handle, i
                     REAL(KIND=dp)                                      :: omega_2, tmp, tmp2

                     CALL timeset(routineN, handle)

                     omega_2 = omega*omega
                     omega_2 = 0.25_dp/omega_2

!$OMP PARALLEL DO DEFAULT(NONE) PRIVATE(i,tmp,tmp2) &
!$OMP             SHARED(pw,omega_2)
                     DO i = 1, SIZE(pw%array)
                        tmp = omega_2*pw%pw_grid%gsq(i)
                        ! For too small arguments, use the Taylor polynomial to prevent division by zero
                        IF (ABS(tmp) >= 0.003_dp) THEN
                           tmp2 = 1.0_dp - tmp*EXP(-tmp)/(1.0_dp - EXP(-tmp))
                        ELSE
                           tmp2 = 0.5_dp*tmp - tmp**2/12.0_dp
                        END IF
                        pw%array(i) = pw%array(i)*tmp2
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_log_deriv_compl_gauss

! **************************************************************************************************
!> \brief Multiply all data points with a Gaussian damping factor and mixes it with the original function
!>        Needed for mixed longrange/Coulomb potential
!>        V(\vec r)=(a+b*erf(omega*r))/r
!>        V(\vec g)=\frac{4*\pi}{g**2}*(a+b*exp(-g**2/omega**2))
!> \param pw ...
!> \param omega ...
!> \param scale_coul ...
!> \param scale_long ...
!> \par History
!>      Frederick Stein (16-Dec-2021) created
!> \author Frederick Stein (16-Dec-2021)
!> \note
!>      Performs a Gaussian damping
! **************************************************************************************************
                  SUBROUTINE pw_gauss_damp_mix(pw, omega, scale_coul, scale_long)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: pw
                     REAL(KIND=dp), INTENT(IN)                          :: omega, scale_coul, scale_long

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_gauss_damp_mix'

                     INTEGER                                            :: handle, i
                     REAL(KIND=dp)                                      :: omega_2, tmp

                     CALL timeset(routineN, handle)

                     omega_2 = omega*omega
                     omega_2 = 0.25_dp/omega_2

!$OMP PARALLEL DO DEFAULT(NONE) SHARED(pw, omega_2, scale_coul, scale_long) PRIVATE(i,tmp)
                     DO i = 1, SIZE(pw%array)
                        tmp = scale_coul + scale_long*EXP(-pw%pw_grid%gsq(i)*omega_2)
                        pw%array(i) = pw%array(i)*tmp
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_gauss_damp_mix

! **************************************************************************************************
!> \brief Multiply all data points with the logarithmic derivative of the mixed longrange/Coulomb potential
!>        Needed for mixed longrange/Coulomb potential
!> \param pw ...
!> \param omega ...
!> \param scale_coul ...
!> \param scale_long ...
!> \note
! **************************************************************************************************
                  SUBROUTINE pw_log_deriv_mix_cl(pw, omega, scale_coul, scale_long)

                     TYPE(pw_c1d_gs_type), INTENT(IN)                          :: pw
                     REAL(KIND=dp), INTENT(IN)                          :: omega, scale_coul, scale_long

                     CHARACTER(len=*), PARAMETER :: routineN = 'pw_log_deriv_mix_cl'

                     INTEGER                                            :: handle, i
                     REAL(KIND=dp)                                      :: omega_2, tmp, tmp2

                     CALL timeset(routineN, handle)

                     omega_2 = omega*omega
                     omega_2 = 0.25_dp/omega_2

!$OMP PARALLEL DO DEFAULT(NONE) PRIVATE(i,tmp,tmp2) &
!$OMP             SHARED(pw,omega_2,scale_long,scale_coul)
                     DO i = 1, SIZE(pw%array)
                        tmp = omega_2*pw%pw_grid%gsq(i)
                        tmp2 = 1.0_dp + scale_long*tmp*EXP(-tmp)/(scale_coul + scale_long*EXP(-tmp))
                        pw%array(i) = pw%array(i)*tmp2
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_log_deriv_mix_cl

! **************************************************************************************************
!> \brief Multiply all data points with a complementary cosine
!>        Needed for truncated Coulomb potential
!>        V(\vec r)=1/r if r<rc, 0 else
!>        V(\vec g)=\frac{4*\pi}{g**2}*(1-cos(g*rc))
!> \param pw ...
!> \param rcutoff ...
!> \par History
!>      Frederick Stein (07-06-2021) created
!> \author Frederick Stein (07-Jun-2021)
!> \note
!>      Multiplies by complementary cosine
! **************************************************************************************************
                  SUBROUTINE pw_truncated(pw, rcutoff)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: pw
                     REAL(KIND=dp), INTENT(IN)                          :: rcutoff

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_truncated'

                     INTEGER                                            :: handle, i
                     REAL(KIND=dp)                                      :: tmp, tmp2

                     CALL timeset(routineN, handle)
                     CPASSERT(rcutoff >= 0)

!$OMP PARALLEL DO PRIVATE(i,tmp,tmp2) DEFAULT(NONE) SHARED(pw, rcutoff)
                     DO i = 1, SIZE(pw%array)
                        tmp = SQRT(pw%pw_grid%gsq(i))*rcutoff
                        IF (tmp >= 0.005_dp) THEN
                           tmp2 = 1.0_dp - COS(tmp)
                        ELSE
                           tmp2 = tmp**2/2.0_dp*(1.0 - tmp**2/12.0_dp)
                        END IF
                        pw%array(i) = pw%array(i)*tmp2
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_truncated

! **************************************************************************************************
!> \brief Multiply all data points with the logarithmic derivative of the complementary cosine
!>        This function is needed for virials using truncated Coulomb potentials
!> \param pw ...
!> \param rcutoff ...
!> \note
! **************************************************************************************************
                  SUBROUTINE pw_log_deriv_trunc(pw, rcutoff)

                     TYPE(pw_c1d_gs_type), INTENT(IN)                          :: pw
                     REAL(KIND=dp), INTENT(IN)                          :: rcutoff

                     CHARACTER(len=*), PARAMETER :: routineN = 'pw_log_deriv_trunc'

                     INTEGER                                            :: handle, i
                     REAL(KIND=dp)                                      :: rchalf, tmp, tmp2

                     CALL timeset(routineN, handle)
                     CPASSERT(rcutoff >= 0)

                     rchalf = 0.5_dp*rcutoff
!$OMP PARALLEL DO DEFAULT(NONE) PRIVATE(i,tmp,tmp2) &
!$OMP             SHARED(pw,rchalf)
                     DO i = 1, SIZE(pw%array)
                        tmp = rchalf*SQRT(pw%pw_grid%gsq(i))
                        ! For too small arguments, use the Taylor polynomial to prevent division by zero
                        IF (ABS(tmp) >= 0.0001_dp) THEN
                           tmp2 = 1.0_dp - tmp/TAN(tmp)
                        ELSE
                           tmp2 = tmp**2*(1.0_dp + tmp**2/15.0_dp)/3.0_dp
                        END IF
                        pw%array(i) = pw%array(i)*tmp2
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_log_deriv_trunc

! **************************************************************************************************
!> \brief Calculate the derivative of a plane wave vector
!> \param pw ...
!> \param n ...
!> \par History
!>      JGH (06-10-2002) allow only for inplace derivatives
!> \author JGH (25-Feb-2001)
!> \note
!>      Calculate the derivative dx^n(1) dy^n(2) dz^n(3) PW
! **************************************************************************************************
                  SUBROUTINE pw_derive(pw, n)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: pw
                     INTEGER, DIMENSION(3), INTENT(IN)                  :: n

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_derive'

                     COMPLEX(KIND=dp)                                   :: im, z
                     INTEGER                                            :: handle, m, idx, idir
                     REAL(KIND=dp)                                      :: g

                     CALL timeset(routineN, handle)

                     IF (ANY(n < 0)) &
                        CPABORT("Nonnegative exponents are not supported!")

                     m = SUM(n)
                     im = gaussi**m

                     ! first derivative: one pass, i*(z*g) = (-Im(z)*g, Re(z)*g)
                     IF (m == 1) THEN
                        idir = MAXLOC(n, 1)
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(pw, idir) PRIVATE(idx, g, z)
                        DO idx = 1, SIZE(pw%array)
                           g = pw%pw_grid%g(idir, idx)
                           z = pw%array(idx)
                           pw%array(idx) = CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
                        END DO
!$OMP END PARALLEL DO
                        CALL timestop(handle)
                        RETURN
                     END IF

                     DO idir = 1, 3
                        IF (n(idir) == 1) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(pw,idir) PRIVATE(idx)
                           DO idx = 1, SIZE(pw%array)
                              pw%array(idx) = pw%array(idx)*pw%pw_grid%g(idir, idx)
                           END DO
!$OMP END PARALLEL DO
                        ELSE IF (n(idir) > 1) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(n, pw,idir) PRIVATE(idx)
                           DO idx = 1, SIZE(pw%array)
                              pw%array(idx) = pw%array(idx)*pw%pw_grid%g(idir, idx)**n(idir)
                           END DO
!$OMP END PARALLEL DO
                        END IF
                     END DO

                     ! im can take the values 1, -1, i, -i
                     ! skip this if im == 1
                     IF (ABS(REAL(im, KIND=dp) - 1.0_dp) > 1.0E-10_dp) THEN
!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(im, pw)
                        pw%array(:) = im*pw%array(:)
!$OMP END PARALLEL WORKSHARE
                     END IF

                     CALL timestop(handle)

                  END SUBROUTINE pw_derive

! **************************************************************************************************
!> \brief pw_out = d/dx_idir pw_in, i.e. pw_copy followed by a first-order pw_derive
!> \param pw_in input function in reciprocal space
!> \param pw_out derivative, on the same grid as pw_in
!> \param idir direction of the derivative
! **************************************************************************************************
                  SUBROUTINE pw_copy_derive(pw_in, pw_out, idir)

                     TYPE(pw_c1d_gs_type), INTENT(IN)                   :: pw_in
                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: pw_out
                     INTEGER, INTENT(IN)                                :: idir

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_copy_derive'

                     COMPLEX(KIND=dp)                                   :: z
                     INTEGER                                            :: handle, idx
                     REAL(KIND=dp)                                      :: g

                     CALL timeset(routineN, handle)

                     CPASSERT(idir >= 1 .AND. idir <= 3)
                     CPASSERT(ASSOCIATED(pw_in%pw_grid, pw_out%pw_grid))

                     IF (SIZE(pw_out%array) > 0) THEN
                        CALL cp2k_hpc_pw_derive_strided(SIZE(pw_out%array, KIND=C_INT64_T), &
                                                         INT(idir - 1, KIND=C_INT), &
                                                         pw_out%pw_grid%g, pw_in%array, &
                                                         pw_out%array, 1.0_dp, 0_C_INT)
                        CALL timestop(handle)
                        RETURN
                     END IF
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(pw_in, pw_out, idir) PRIVATE(idx, g, z)
                     DO idx = 1, SIZE(pw_out%array)
                        g = pw_out%pw_grid%g(idir, idx)
                        z = pw_in%array(idx)
                        pw_out%array(idx) = CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_copy_derive

! **************************************************************************************************
!> \brief pw_out = pw_out + alpha * d/dx_idir pw_in, i.e. a first-order pw_derive followed by
!>        pw_axpy, without modifying pw_in
!> \param pw_in input function in reciprocal space
!> \param pw_out accumulated result, on the same grid as pw_in
!> \param idir direction of the derivative
!> \param alpha scaling factor
! **************************************************************************************************
                  SUBROUTINE pw_derive_axpy(pw_in, pw_out, idir, alpha)

                     TYPE(pw_c1d_gs_type), INTENT(IN)                   :: pw_in
                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: pw_out
                     INTEGER, INTENT(IN)                                :: idir
                     REAL(KIND=dp), INTENT(IN)                          :: alpha

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_derive_axpy'

                     COMPLEX(KIND=dp)                                   :: z
                     INTEGER                                            :: handle, idx
                     REAL(KIND=dp)                                      :: g

                     CALL timeset(routineN, handle)

                     CPASSERT(idir >= 1 .AND. idir <= 3)
                     CPASSERT(ASSOCIATED(pw_in%pw_grid, pw_out%pw_grid))

                     IF (SIZE(pw_out%array) > 0) THEN
                        IF (alpha /= 0.0_dp) THEN
                           CALL cp2k_hpc_pw_derive_strided(SIZE(pw_out%array, KIND=C_INT64_T), &
                                                            INT(idir - 1, KIND=C_INT), &
                                                            pw_out%pw_grid%g, pw_in%array, &
                                                            pw_out%array, alpha, 1_C_INT)
                        END IF
                        CALL timestop(handle)
                        RETURN
                     END IF
                     ! same branches as pw_axpy
                     IF (alpha == 1.0_dp) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(pw_in, pw_out, idir) PRIVATE(idx, g, z)
                        DO idx = 1, SIZE(pw_out%array)
                           g = pw_out%pw_grid%g(idir, idx)
                           z = pw_in%array(idx)
                           pw_out%array(idx) = pw_out%array(idx) + CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
                        END DO
!$OMP END PARALLEL DO
                     ELSE IF (alpha /= 0.0_dp) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(pw_in, pw_out, idir, alpha) PRIVATE(idx, g, z)
                        DO idx = 1, SIZE(pw_out%array)
                           g = pw_out%pw_grid%g(idir, idx)
                           z = pw_in%array(idx)
                           pw_out%array(idx) = pw_out%array(idx) + alpha*CMPLX(-AIMAG(z)*g, REAL(z, KIND=dp)*g, KIND=dp)
                        END DO
!$OMP END PARALLEL DO
                     END IF

                     CALL timestop(handle)

                  END SUBROUTINE pw_derive_axpy

! **************************************************************************************************
!> \brief Calculate the Laplacian of a plane wave vector
!> \param pw ...
!> \par History
!>      Frederick Stein (01-02-2022) created
!> \author JGH (25-Feb-2001)
!> \note
!>      Calculate the derivative DELTA PW
! **************************************************************************************************
                  SUBROUTINE pw_laplace(pw)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: pw

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_laplace'

                     INTEGER                                            :: handle

                     CALL timeset(routineN, handle)

!$OMP PARALLEL WORKSHARE DEFAULT(NONE) SHARED(pw)
                     pw%array(:) = -pw%array(:)*pw%pw_grid%gsq(:)
!$OMP END PARALLEL WORKSHARE

                     CALL timestop(handle)

                  END SUBROUTINE pw_laplace

! **************************************************************************************************
!> \brief Calculate the tensorial 2nd derivative of a plane wave vector
!> \param pw ...
!> \param pwdr2 ...
!> \param i ...
!> \param j ...
!> \par History
!>      none
!> \author JGH (05-May-2006)
!> \note
! **************************************************************************************************
                  SUBROUTINE pw_dr2(pw, pwdr2, i, j)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: pw, pwdr2
                     INTEGER, INTENT(IN)                                :: i, j

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_dr2'

                     INTEGER                                            :: cnt, handle, ig
                     REAL(KIND=dp)                                      :: gg, o3

                     CALL timeset(routineN, handle)

                     o3 = 1.0_dp/3.0_dp

                     cnt = SIZE(pw%array)

                     IF (i == j) THEN
!$OMP PARALLEL DO DEFAULT(NONE) PRIVATE(ig,gg) SHARED(cnt, i, o3, pw, pwdr2)
                        DO ig = 1, cnt
                           gg = pw%pw_grid%g(i, ig)**2 - o3*pw%pw_grid%gsq(ig)
                           pwdr2%array(ig) = gg*pw%array(ig)
                        END DO
!$OMP END PARALLEL DO
                     ELSE
!$OMP PARALLEL DO PRIVATE (ig) DEFAULT(NONE) SHARED(cnt, i, j, pw, pwdr2)
                        DO ig = 1, cnt
                           pwdr2%array(ig) = pw%array(ig)*(pw%pw_grid%g(i, ig)*pw%pw_grid%g(j, ig))
                        END DO
!$OMP END PARALLEL DO
                     END IF

                     CALL timestop(handle)

                  END SUBROUTINE pw_dr2

! **************************************************************************************************
!> \brief Calculate the tensorial 2nd derivative of a plane wave vector
!>      and divides by |G|^2. pwdr2_gg(G=0) is put to zero.
!> \param pw ...
!> \param pwdr2_gg ...
!> \param i ...
!> \param j ...
!> \par History
!>      none
!> \author RD (20-Nov-2006)
!> \note
!>      Adapted from pw_dr2
! **************************************************************************************************
                  SUBROUTINE pw_dr2_gg(pw, pwdr2_gg, i, j)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: pw, pwdr2_gg
                     INTEGER, INTENT(IN)                                :: i, j

                     INTEGER                                            :: cnt, handle, ig
                     REAL(KIND=dp)                                      :: gg, o3
                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_dr2_gg'

                     CALL timeset(routineN, handle)

                     o3 = 1.0_dp/3.0_dp

                     cnt = SIZE(pw%array)

                     IF (i == j) THEN
!$OMP PARALLEL DO PRIVATE (ig) DEFAULT(NONE) PRIVATE(gg) SHARED(cnt, i, o3, pw, pwdr2_gg)
                        DO ig = pw%pw_grid%first_gne0, cnt
                           gg = pw%pw_grid%g(i, ig)**2 - o3*pw%pw_grid%gsq(ig)
                           pwdr2_gg%array(ig) = gg/pw%pw_grid%gsq(ig)*pw%array(ig)
                        END DO
!$OMP END PARALLEL DO
                     ELSE
!$OMP PARALLEL DO PRIVATE (ig) DEFAULT(NONE) SHARED(cnt, i, j, pw, pwdr2_gg)
                        DO ig = pw%pw_grid%first_gne0, cnt
                           pwdr2_gg%array(ig) = pw%array(ig)*((pw%pw_grid%g(i, ig)*pw%pw_grid%g(j, ig)) &
                                                              /pw%pw_grid%gsq(ig))
                        END DO
!$OMP END PARALLEL DO
                     END IF

                     IF (pw%pw_grid%have_g0) pwdr2_gg%array(1) = 0.0_dp

                     CALL timestop(handle)

                  END SUBROUTINE pw_dr2_gg

! **************************************************************************************************
!> \brief Multiplies a G-space function with a smoothing factor of the form
!>      f(|G|) = exp((ecut - G^2)/sigma)/(1+exp((ecut - G^2)/sigma))
!> \param pw ...
!> \param ecut ...
!> \param sigma ...
!> \par History
!>      none
!> \author JGH (09-June-2006)
!> \note
! **************************************************************************************************
                  SUBROUTINE pw_smoothing(pw, ecut, sigma)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: pw
                     REAL(KIND=dp), INTENT(IN)                          :: ecut, sigma

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_smoothing'

                     INTEGER                                            :: cnt, handle, ig
                     REAL(KIND=dp)                                      :: arg, f

                     CALL timeset(routineN, handle)

                     cnt = SIZE(pw%array)

!$OMP PARALLEL DO DEFAULT(NONE) PRIVATE(ig, arg, f) SHARED(cnt, ecut, pw, sigma)
                     DO ig = 1, cnt
                        arg = (ecut - pw%pw_grid%gsq(ig))/sigma
                        f = EXP(arg)/(1 + EXP(arg))
                        pw%array(ig) = f*pw%array(ig)
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_smoothing

! **************************************************************************************************
!> \brief ...
!> \param grida ...
!> \param gridb ...
!> \return ...
! **************************************************************************************************
                  ELEMENTAL FUNCTION pw_compatible(grida, gridb) RESULT(compat)

                     TYPE(pw_grid_type), INTENT(IN)                     :: grida, gridb
                     LOGICAL                                            :: compat

                     compat = .FALSE.

                     IF (grida%id_nr == gridb%id_nr) THEN
                        compat = .TRUE.
                     ELSE IF (grida%reference == gridb%id_nr) THEN
                        compat = .TRUE.
                     ELSE IF (gridb%reference == grida%id_nr) THEN
                        compat = .TRUE.
                     END IF

                  END FUNCTION pw_compatible

! **************************************************************************************************
!> \brief Calculate the structure factor for point r
!> \param sf ...
!> \param r ...
!> \par History
!>      none
!> \author JGH (05-May-2006)
!> \note
! **************************************************************************************************
                  SUBROUTINE pw_structure_factor(sf, r)

                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                       :: sf
                     REAL(KIND=dp), DIMENSION(:), INTENT(IN)            :: r

                     CHARACTER(len=*), PARAMETER :: routineN = 'pw_structure_factor'

                     INTEGER                                            :: cnt, handle, ig
                     REAL(KIND=dp)                                      :: arg

                     CALL timeset(routineN, handle)

                     cnt = SIZE(sf%array)

!$OMP PARALLEL DO PRIVATE (ig, arg) DEFAULT(NONE) SHARED(cnt, r, sf)
                     DO ig = 1, cnt
                        arg = DOT_PRODUCT(sf%pw_grid%g(:, ig), r)
                        sf%array(ig) = CMPLX(COS(arg), -SIN(arg), KIND=dp)
                     END DO
!$OMP END PARALLEL DO

                     CALL timestop(handle)

                  END SUBROUTINE pw_structure_factor

! **************************************************************************************************
!> \brief True when the grid's precomputed g_hatmap can index the ray buffer c directly:
!>        map built for every local g-vector (nmaps columns) and c shaped (npts(1), nrays).
!> \param pw_grid ...
!> \param c ...
!> \param nmaps ...
!> \return ...
! **************************************************************************************************
                  FUNCTION ghatmap_fits(pw_grid, c, nmaps) RESULT(fits)
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     COMPLEX(KIND=dp), DIMENSION(:, :), INTENT(IN)      :: c
                     INTEGER, INTENT(IN)                                :: nmaps
                     LOGICAL                                            :: fits

                     fits = .FALSE.
                     IF (.NOT. ASSOCIATED(pw_grid%g_hatmap)) RETURN
                     IF (SIZE(pw_grid%gsq) == 0) RETURN
                     IF (SIZE(pw_grid%g_hatmap, 1) /= SIZE(pw_grid%gsq)) RETURN
                     IF (SIZE(pw_grid%g_hatmap, 2) < nmaps) RETURN
                     IF (SIZE(c, 1) /= pw_grid%npts(1)) RETURN
                     IF (SIZE(c, 2) /= pw_grid%para%nyzray(pw_grid%para%group%mepos)) RETURN
                     fits = SIZE(c, KIND=int_8) <= INT(HUGE(0), KIND=int_8)

                  END FUNCTION ghatmap_fits

! **************************************************************************************************
!> \brief True when the distributed forward FFT is guaranteed to overwrite all of grays:
!>        fft3d_ps plane distribution, where the final x-transform writes n(1)*nrays points.
!> \param pw_grid ...
!> \param grays ...
!> \return ...
! **************************************************************************************************
                  FUNCTION ps_plane_fills_grays(pw_grid, grays) RESULT(fills)
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     COMPLEX(KIND=dp), DIMENSION(:, :), INTENT(IN)      :: grays
                     LOGICAL                                            :: fills

                     INTEGER                                            :: nrays

                     fills = .FALSE.
                     IF (.NOT. pw_grid%para%ray_distribution) RETURN
                     IF (pw_grid%para%group%num_pe_cart(2) /= 1) RETURN
                     nrays = pw_grid%para%nyzray(pw_grid%para%group%mepos)
                     fills = nrays > 0 .AND. SIZE(grays, 1) == pw_grid%npts(1) .AND. SIZE(grays, 2) == nrays

                  END FUNCTION ps_plane_fills_grays

! **************************************************************************************************
!> \brief Contiguous 1D OMP scaling y(i) = y(i) * beta.
!> \param n number of elements
!> \param y target array
!> \param beta scaling factor
! **************************************************************************************************
                  SUBROUTINE pw_scale_r1d(n, y, beta)
                     INTEGER, INTENT(IN)                                :: n
                     REAL(KIND=dp), DIMENSION(n), INTENT(INOUT)         :: y
                     REAL(KIND=dp), INTENT(IN)                          :: beta

                     INTEGER                                            :: i

                     IF (n <= 0) RETURN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(n, y, beta) PRIVATE(i)
                     DO i = 1, n
                        y(i) = y(i)*beta
                     END DO
!$OMP END PARALLEL DO
                  END SUBROUTINE pw_scale_r1d

! **************************************************************************************************
!> \brief Contiguous 1D OMP axpy y(i) = y(i) + alpha * x(i).
!> \param n number of elements
!> \param x source array
!> \param y target array
!> \param alpha scaling factor
! **************************************************************************************************
                  SUBROUTINE pw_axpy_r1d(n, x, y, alpha)
                     INTEGER, INTENT(IN)                                :: n
                     REAL(KIND=dp), DIMENSION(n), INTENT(IN)            :: x
                     REAL(KIND=dp), DIMENSION(n), INTENT(INOUT)         :: y
                     REAL(KIND=dp), INTENT(IN)                          :: alpha

                     INTEGER                                            :: i

                     IF (n <= 0 .OR. alpha == 0.0_dp) RETURN
                     IF (alpha == 1.0_dp) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(n, x, y) PRIVATE(i)
                        DO i = 1, n
                           y(i) = y(i) + x(i)
                        END DO
!$OMP END PARALLEL DO
                     ELSE IF (alpha == -1.0_dp) THEN
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(n, x, y) PRIVATE(i)
                        DO i = 1, n
                           y(i) = y(i) - x(i)
                        END DO
!$OMP END PARALLEL DO
                     ELSE
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(n, x, y, alpha) PRIVATE(i)
                        DO i = 1, n
                           y(i) = y(i) + alpha*x(i)
                        END DO
!$OMP END PARALLEL DO
                     END IF
                  END SUBROUTINE pw_axpy_r1d

! **************************************************************************************************
!> \brief Ensure C/FFTW3 distributed plane-FFT plan handle for a PW grid.
!>        All eligibility checks use global grid/FFT config so MPI ranks never diverge.
! **************************************************************************************************
                  FUNCTION pw_hpc_plan_get(pw_grid, want_half, is_half) RESULT(plan_h)
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     LOGICAL, INTENT(IN)                                :: want_half
                     INTEGER(KIND=C_INT), INTENT(OUT)                   :: is_half
                     INTEGER(KIND=C_INT)                                :: plan_h

                     INTEGER                                            :: ftype, ip, max_nray, my_pos, &
                                                                           ngpts, np, pstyle, rp
                     INTEGER, ALLOCATABLE, DIMENSION(:)                 :: p2p, x_cnt, x_start
                     INTEGER(KIND=C_INT), DIMENSION(3)                  :: dummy_ghat
                     LOGICAL                                            :: a2a_sgl

                     plan_h = -1_C_INT
                     is_half = 0_C_INT
                     CALL fft_get_config(ftype=ftype, a2a_sgl=a2a_sgl, pstyle=pstyle)
                     IF (ftype /= 3 .OR. a2a_sgl) RETURN
                     IF (pw_grid%para%mode /= PW_MODE_DISTRIBUTED) RETURN
                     IF (.NOT. pw_grid%para%ray_distribution) RETURN
                     IF (pw_grid%para%group%num_pe_cart(2) /= 1) RETURN
                     IF (.NOT. ALLOCATED(pw_grid%para%yzp) .OR. .NOT. ALLOCATED(pw_grid%para%nyzray)) RETURN
                     IF (INT(pw_grid%npts(2), KIND=int_8)*INT(pw_grid%npts(3), KIND=int_8) > &
                         INT(HUGE(0), KIND=int_8)/2_int_8) RETURN
                     IF (INT(pw_grid%npts(1), KIND=int_8)*INT(MAXVAL(pw_grid%para%nyzray), KIND=int_8) > &
                         INT(HUGE(0), KIND=int_8)/2_int_8) RETURN

                     np = pw_grid%para%group%num_pe
                     my_pos = pw_grid%para%group%mepos
                     max_nray = SIZE(pw_grid%para%yzp, 2)
                     ngpts = SIZE(pw_grid%gsq)
                     ALLOCATE (p2p(0:np - 1), x_start(0:np - 1), x_cnt(0:np - 1))
                     CALL pw_grid%para%group%rank_compare(pw_grid%para%group, p2p)
                     DO ip = 0, np - 1
                        rp = p2p(ip)
                        x_start(ip) = pw_grid%para%bo(1, 1, rp, 2) - 1
                        x_cnt(ip) = pw_grid%para%bo(2, 1, rp, 2) - pw_grid%para%bo(1, 1, rp, 2) + 1
                     END DO

                     dummy_ghat = 0_C_INT
                     IF (ngpts > 0 .AND. ALLOCATED(pw_grid%g_hat)) THEN
                        plan_h = cp2k_hpc_pw_plan_ensure( &
                                 INT(pw_grid%id_nr, KIND=C_INT), &
                                 INT(pw_grid%npts(1), KIND=C_INT), INT(pw_grid%npts(2), KIND=C_INT), &
                                 INT(pw_grid%npts(3), KIND=C_INT), INT(pw_grid%npts_local(1), KIND=C_INT), &
                                 INT(np, KIND=C_INT), INT(my_pos, KIND=C_INT), INT(max_nray, KIND=C_INT), &
                                 pw_grid%para%yzp, pw_grid%para%nyzray, x_start, x_cnt, &
                                 INT(pw_grid%grid_span, KIND=C_INT), &
                                 MERGE(1_C_INT, 0_C_INT, pw_grid%spherical), &
                                 INT(ngpts, KIND=C_INT), pw_grid%g_hat, INT(pstyle, KIND=C_INT), &
                                 MERGE(1_C_INT, 0_C_INT, want_half), &
                                 is_half)
                     ELSE
                        plan_h = cp2k_hpc_pw_plan_ensure( &
                                 INT(pw_grid%id_nr, KIND=C_INT), &
                                 INT(pw_grid%npts(1), KIND=C_INT), INT(pw_grid%npts(2), KIND=C_INT), &
                                 INT(pw_grid%npts(3), KIND=C_INT), INT(pw_grid%npts_local(1), KIND=C_INT), &
                                 INT(np, KIND=C_INT), INT(my_pos, KIND=C_INT), INT(max_nray, KIND=C_INT), &
                                 pw_grid%para%yzp, pw_grid%para%nyzray, x_start, x_cnt, &
                                 INT(pw_grid%grid_span, KIND=C_INT), &
                                 MERGE(1_C_INT, 0_C_INT, pw_grid%spherical), &
                                 0_C_INT, dummy_ghat, INT(pstyle, KIND=C_INT), &
                                 MERGE(1_C_INT, 0_C_INT, want_half), &
                                 is_half)
                     END IF
                     DEALLOCATE (p2p, x_start, x_cnt)
                  END FUNCTION pw_hpc_plan_get

! **************************************************************************************************
!> \brief Bind persistent C++ MPI buffers and Alltoallv count/displacement tables for a PW plan.
! **************************************************************************************************
                  SUBROUTINE pw_hpc_mpi_bind(plan_h, use_half, yz_mode, pw_grid, ctx, ok, allow_bind, allow_owner)
                     INTEGER(KIND=C_INT), INTENT(IN)                    :: plan_h, use_half, yz_mode
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     TYPE(pw_hpc_mpi_ctx_t), INTENT(OUT)               :: ctx
                     LOGICAL, INTENT(OUT)                               :: ok
                     LOGICAL, INTENT(IN), OPTIONAL                      :: allow_bind, allow_owner

                     INTEGER                                            :: chk(3), mode_i, np
                     INTEGER(KIND=C_INT)                                :: rc
                     INTEGER(KIND=C_INT64_T)                            :: owner_nelem, rr_len, sb_len
                     INTEGER(KIND=int_8)                                :: ochk(5)
                     LOGICAL                                            :: do_bind, local_ok, &
                                                                           local_owner_ok, &
                                                                           try_owner, want_owner
                     TYPE(C_PTR)                                        :: bw_rc_p, bw_rd_p, bw_sc_p, &
                                                                           bw_sd_p, fw_rc_p, fw_rd_p, &
                                                                           fw_sc_p, fw_sd_p, rr_ptr, &
                                                                           sb_ptr

                     np = pw_grid%para%group%num_pe
                     ctx%plan_h = plan_h
                     ctx%buf_bound = .FALSE.
                     ctx%owner_mode = .FALSE.
                     NULLIFY (ctx%owner_buf, ctx%exchange)
                     do_bind = (plan_h >= 0_C_INT .AND. np > 0)
                     IF (PRESENT(allow_bind)) do_bind = do_bind .AND. allow_bind
                     want_owner = .FALSE.
                     IF (PRESENT(allow_owner)) want_owner = allow_owner

                     IF (want_owner) THEN
                        owner_nelem = 0_C_INT64_T
                        local_owner_ok = (do_bind .AND. use_half /= 0_C_INT .AND. &
                                          yz_mode == 1_C_INT .AND. ASSOCIATED(pw_grid%para%exchange))
                        IF (local_owner_ok) THEN
                           owner_nelem = cp2k_hpc_pw_owner_nelem(plan_h, yz_mode)
                           local_owner_ok = (owner_nelem > 0_C_INT64_T)
                        END IF
                        ochk(1) = MERGE(1_int_8, 0_int_8, local_owner_ok)
                        ochk(2) = MERGE(1_int_8, 0_int_8, use_half /= 0_C_INT)
                        ochk(3) = -ochk(2)
                        ochk(4) = INT(owner_nelem, KIND=int_8)
                        ochk(5) = -ochk(4)
                        CALL pw_grid%para%group%min(ochk)
                        try_owner = (ochk(1) == 1_int_8 .AND. ochk(2) == -ochk(3) .AND. &
                                     ochk(4) == -ochk(5) .AND. ochk(4) > 0_int_8)
                        IF (try_owner) THEN
                           CALL pw_exchange_acquire(pw_grid%para%exchange, INT(owner_nelem, KIND=int_8), &
                                                    ctx%owner_buf)
                           local_ok = .FALSE.
                           IF (ASSOCIATED(ctx%owner_buf)) THEN
                              IF (SIZE(ctx%owner_buf, KIND=int_8) >= INT(owner_nelem, KIND=int_8)) THEN
                                 rc = cp2k_hpc_pw_bind_owner_buf( &
                                      plan_h, yz_mode, C_LOC(ctx%owner_buf(1)), &
                                      INT(SIZE(ctx%owner_buf, KIND=int_8), KIND=C_INT64_T))
                                 IF (rc /= 0_C_INT) THEN
                                    ctx%buf_bound = .TRUE.
                                    local_ok = .TRUE.
                                 END IF
                              END IF
                           END IF
                           chk(1) = MERGE(1, 0, local_ok)
                           CALL pw_grid%para%group%min(chk(1))
                           IF (chk(1) == 1) THEN
                              ctx%owner_mode = .TRUE.
                              ctx%exchange => pw_grid%para%exchange
                              ok = .TRUE.
                              RETURN
                           END IF
                           IF (ctx%buf_bound) THEN
                              CALL cp2k_hpc_pw_release_mpi_bufs(plan_h)
                              ctx%buf_bound = .FALSE.
                           END IF
                           IF (ASSOCIATED(ctx%owner_buf)) THEN
                              CALL pw_exchange_release(pw_grid%para%exchange, ctx%owner_buf)
                           END IF
                        END IF
                     END IF

                     local_ok = .FALSE.
                     IF (do_bind) THEN
                        rc = cp2k_hpc_pw_acquire_mpi_bufs(plan_h, use_half, yz_mode, rr_ptr, &
                                                           rr_len, sb_ptr, sb_len, &
                                                           fw_sc_p, fw_sd_p, fw_rc_p, fw_rd_p, &
                                                           bw_sc_p, bw_sd_p, bw_rc_p, bw_rd_p)
                        IF (rc /= 0_C_INT) ctx%buf_bound = .TRUE.
                        local_ok = (rc /= 0_C_INT .AND. C_ASSOCIATED(rr_ptr) .AND. &
                                    C_ASSOCIATED(sb_ptr) .AND. rr_len > 0_C_INT64_T .AND. &
                                    sb_len > 0_C_INT64_T .AND. &
                                    C_ASSOCIATED(fw_sc_p) .AND. C_ASSOCIATED(fw_sd_p) .AND. &
                                    C_ASSOCIATED(fw_rc_p) .AND. C_ASSOCIATED(fw_rd_p) .AND. &
                                    C_ASSOCIATED(bw_sc_p) .AND. C_ASSOCIATED(bw_sd_p) .AND. &
                                    C_ASSOCIATED(bw_rc_p) .AND. C_ASSOCIATED(bw_rd_p))
                     END IF
                     mode_i = MERGE(1, 0, use_half /= 0_C_INT)
                     chk(1) = MERGE(1, 0, local_ok)
                     chk(2) = mode_i
                     chk(3) = -mode_i
                     CALL pw_grid%para%group%min(chk)
                     ok = (chk(1) == 1 .AND. chk(2) == -chk(3))
                     IF (ok) THEN
                        CALL C_F_POINTER(rr_ptr, ctx%rr_f, [rr_len])
                        CALL C_F_POINTER(sb_ptr, ctx%sb_f, [sb_len])
                        CALL C_F_POINTER(fw_sc_p, ctx%fw_sc, [np])
                        CALL C_F_POINTER(fw_sd_p, ctx%fw_sd, [np])
                        CALL C_F_POINTER(fw_rc_p, ctx%fw_rc, [np])
                        CALL C_F_POINTER(fw_rd_p, ctx%fw_rd, [np])
                        CALL C_F_POINTER(bw_sc_p, ctx%bw_sc, [np])
                        CALL C_F_POINTER(bw_sd_p, ctx%bw_sd, [np])
                        CALL C_F_POINTER(bw_rc_p, ctx%bw_rc, [np])
                        CALL C_F_POINTER(bw_rd_p, ctx%bw_rd, [np])
                     ELSE
                        CALL pw_hpc_mpi_release(ctx)
                     END IF
                  END SUBROUTINE pw_hpc_mpi_bind

! **************************************************************************************************
!> \brief Release Alltoallv metadata bindings and plan pin owned by a pw_hpc_mpi_ctx_t.
! **************************************************************************************************
                  SUBROUTINE pw_hpc_mpi_release(ctx)
                     TYPE(pw_hpc_mpi_ctx_t), INTENT(INOUT)             :: ctx

                     NULLIFY (ctx%rr_f, ctx%sb_f, ctx%fw_sc, ctx%fw_sd, ctx%fw_rc, ctx%fw_rd, &
                              ctx%bw_sc, ctx%bw_sd, ctx%bw_rc, ctx%bw_rd)
                     IF (ctx%buf_bound .AND. ctx%plan_h >= 0_C_INT) THEN
                        CALL cp2k_hpc_pw_release_mpi_bufs(ctx%plan_h)
                        ctx%buf_bound = .FALSE.
                     END IF
                     IF (ASSOCIATED(ctx%owner_buf)) THEN
                        CALL pw_exchange_release(ctx%exchange, ctx%owner_buf)
                     END IF
                     ctx%owner_mode = .FALSE.
                     NULLIFY (ctx%exchange)
                     IF (ctx%plan_h >= 0_C_INT) THEN
                        CALL cp2k_hpc_pw_plan_release(ctx%plan_h)
                        ctx%plan_h = -1_C_INT
                     END IF
                  END SUBROUTINE pw_hpc_mpi_release

! **************************************************************************************************
!> \brief Distributed real 3D FFT (true 2x1D R2C/C2R + half-Z MPI/X-FFT + fused gather/scatter).
! **************************************************************************************************
                  FUNCTION pw_hpc_fft_r3d_c1d(fsign, pw_grid, r3d, pw_c1d) RESULT(done)
                     INTEGER, INTENT(IN)                                :: fsign
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(INOUT)                                   :: r3d
                     COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), &
                        INTENT(INOUT)                                   :: pw_c1d
                     LOGICAL                                            :: done

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'fft3d_ps_hpc_r2c'

                     COMPLEX(KIND=dp), DIMENSION(1)                     :: dummy_c
                     INTEGER                                            :: handle
                     INTEGER(KIND=C_INT)                                :: is_half, plan_h
                     REAL(KIND=dp)                                      :: norm
                     REAL(KIND=dp), DIMENSION(1)                        :: dummy_r
                     LOGICAL                                            :: bind_ok, local_ok
                     TYPE(pw_hpc_mpi_ctx_t)                            :: mpi

                     done = .FALSE.
                     local_ok = (SIZE(r3d, 2) == pw_grid%npts(2) .AND. SIZE(r3d, 3) == pw_grid%npts(3) .AND. &
                                 INT(SIZE(r3d, 1), KIND=int_8)*INT(SIZE(r3d, 2), KIND=int_8)* &
                                 INT(SIZE(r3d, 3), KIND=int_8) <= 1073741824_int_8)
                     plan_h = -1_C_INT
                     is_half = 0_C_INT
                     IF (local_ok) plan_h = pw_hpc_plan_get(pw_grid, .TRUE., is_half)
                     CALL pw_hpc_mpi_bind(plan_h, is_half, 1_C_INT, pw_grid, mpi, bind_ok, &
                                          allow_bind=local_ok, allow_owner=.TRUE.)
                     IF (.NOT. bind_ok) RETURN

                     CALL timeset(routineN, handle)

                     dummy_r = 0.0_dp
                     dummy_c = z_zero
                     IF (fsign == FWFFT) THEN
                        norm = 1.0_dp/REAL(PRODUCT(INT(pw_grid%npts, KIND=int_8)), KIND=dp)
                        IF (SIZE(r3d) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, r3d)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, dummy_r)
                        END IF
                        IF (mpi%owner_mode) THEN
                           CALL pw_exchange_sync(mpi%exchange)
                        ELSE
                           CALL pw_grid%para%group%alltoall(mpi%rr_f, mpi%fw_sc, mpi%fw_sd, &
                                                            mpi%sb_f, mpi%fw_rc, mpi%fw_rd)
                        END IF
                        IF (SIZE(pw_c1d) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_x_fw_gather(plan_h, norm, pw_c1d)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_x_fw_gather(plan_h, norm, dummy_c)
                        END IF
                     ELSE
                        IF (SIZE(pw_c1d) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_scatter_x_bw(plan_h, pw_c1d)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_scatter_x_bw(plan_h, dummy_c)
                        END IF
                        IF (mpi%owner_mode) THEN
                           CALL pw_exchange_sync(mpi%exchange)
                        ELSE
                           CALL pw_grid%para%group%alltoall(mpi%sb_f, mpi%bw_sc, mpi%bw_sd, &
                                                            mpi%rr_f, mpi%bw_rc, mpi%bw_rd)
                        END IF
                        IF (SIZE(r3d) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_yz_bw_unpack(plan_h, r3d)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_yz_bw_unpack(plan_h, dummy_r)
                        END IF
                     END IF

                     CALL pw_hpc_mpi_release(mpi)
                     done = .TRUE.
                     CALL timestop(handle)
                  END FUNCTION pw_hpc_fft_r3d_c1d

! **************************************************************************************************
!> \brief Fused coarse r3d FWFFT + gidx scatter-add into fine c1d_fine (skips coarse c1d buffer).
!> \param r3d_coarse real-space input on coarse multigrid
!> \param c1d_fine G-space accumulator on fine multigrid
!> \return .TRUE. if fused path executed, .FALSE. if caller must fall back
! **************************************************************************************************
                  FUNCTION pw_hpc_fft_r3d_to_c1d_gidx_add(r3d_coarse, c1d_fine) RESULT(done)
                     TYPE(pw_r3d_rs_type), INTENT(IN)                   :: r3d_coarse
                     TYPE(pw_c1d_gs_type), INTENT(INOUT)                :: c1d_fine
                     LOGICAL                                            :: done

                     CHARACTER(len=*), PARAMETER :: routineN = 'fft3d_ps_hpc_r2c_gidx_add'

                     COMPLEX(KIND=dp), DIMENSION(1)                     :: dummy_c
                     INTEGER                                            :: handle, ng_coarse, ng_fine
                     INTEGER(KIND=C_INT)                                :: dummy_i(1), is_half, plan_h
                     INTEGER, DIMENSION(:), POINTER                     :: gidx
                     LOGICAL                                            :: bind_ok, local_ok
                     REAL(KIND=dp)                                      :: norm
                     REAL(KIND=dp), DIMENSION(1)                        :: dummy_r
                     TYPE(pw_grid_type), POINTER                        :: pg_c, pg_f
                     TYPE(pw_hpc_mpi_ctx_t)                            :: mpi

                     done = .FALSE.
                     pg_c => r3d_coarse%pw_grid
                     pg_f => c1d_fine%pw_grid
                     ng_coarse = pg_c%ngpts_cut_local
                     ng_fine = SIZE(c1d_fine%array)
                     local_ok = ((.NOT. pg_c%spherical) .AND. (.NOT. pg_f%spherical) .AND. &
                                 pg_c%ngpts_cut <= pg_f%ngpts_cut .AND. &
                                 ng_coarse <= ng_fine .AND. &
                                 SIZE(r3d_coarse%array, 2) == pg_c%npts(2) .AND. &
                                 SIZE(r3d_coarse%array, 3) == pg_c%npts(3))

                     NULLIFY (gidx)
                     IF (local_ok) THEN
                        IF (pg_f%id_nr == pg_c%reference) THEN
                           IF (ASSOCIATED(pg_c%gidx)) THEN
                              IF (SIZE(pg_c%gidx) >= ng_coarse) gidx => pg_c%gidx
                           END IF
                        ELSE IF (pg_c%id_nr == pg_f%reference) THEN
                           IF (ASSOCIATED(pg_f%gidx)) THEN
                              IF (SIZE(pg_f%gidx) >= ng_coarse) gidx => pg_f%gidx
                           END IF
                        END IF
                        local_ok = ASSOCIATED(gidx)
                     END IF

                     plan_h = -1_C_INT
                     is_half = 0_C_INT
                     IF (local_ok) plan_h = pw_hpc_plan_get(pg_c, .TRUE., is_half)
                     CALL pw_hpc_mpi_bind(plan_h, is_half, 1_C_INT, pg_c, mpi, bind_ok, allow_bind=local_ok)
                     IF (.NOT. bind_ok) RETURN

                     CALL timeset(routineN, handle)

                     dummy_r = 0.0_dp
                     dummy_c = z_zero
                     dummy_i = 1_C_INT
                     norm = 1.0_dp/REAL(PRODUCT(INT(pg_c%npts, KIND=int_8)), KIND=dp)
                     IF (SIZE(r3d_coarse%array) > 0) THEN
                        CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, r3d_coarse%array)
                     ELSE
                        CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, dummy_r)
                     END IF
                     CALL pg_c%para%group%alltoall(mpi%rr_f, mpi%fw_sc, mpi%fw_sd, &
                                                   mpi%sb_f, mpi%fw_rc, mpi%fw_rd)
                     IF (ng_coarse > 0 .AND. ng_fine > 0) THEN
                        CALL cp2k_hpc_pw_r3d_x_fw_gather_gidx_add(plan_h, norm, gidx, c1d_fine%array)
                     ELSE
                        CALL cp2k_hpc_pw_r3d_x_fw_gather_gidx_add(plan_h, norm, dummy_i, dummy_c)
                     END IF

                     CALL pw_hpc_mpi_release(mpi)
                     done = .TRUE.
                     CALL timestop(handle)
                  END FUNCTION pw_hpc_fft_r3d_to_c1d_gidx_add

! **************************************************************************************************
!> \brief Fused fine c1d gidx-gather + coarse BWFFT + real-space scale unpack into r3d_coarse.
!> \param c1d_fine G-space input on fine multigrid
!> \param scale volume-ratio multiplier applied at final real-space unpack
!> \param r3d_coarse real-space output on coarse multigrid
!> \return .TRUE. if fused path executed, .FALSE. if caller must fall back
! **************************************************************************************************
                  FUNCTION pw_hpc_fft_c1d_gidx_to_r3d_scale(c1d_fine, scale, r3d_coarse) RESULT(done)
                     TYPE(pw_c1d_gs_type), INTENT(IN)                   :: c1d_fine
                     REAL(KIND=dp), INTENT(IN)                          :: scale
                     TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: r3d_coarse
                     LOGICAL                                            :: done

                     CHARACTER(len=*), PARAMETER :: routineN = 'fft3d_ps_hpc_c2r_gidx_scale'

                     COMPLEX(KIND=dp), DIMENSION(1)                     :: dummy_c
                     INTEGER                                            :: handle, ng_coarse, ng_fine
                     INTEGER(KIND=C_INT)                                :: dummy_i(1), is_half, plan_h
                     INTEGER, DIMENSION(:), POINTER                     :: gidx
                     LOGICAL                                            :: bind_ok, local_ok
                     REAL(KIND=dp), DIMENSION(1)                        :: dummy_r
                     TYPE(pw_grid_type), POINTER                        :: pg_c, pg_f
                     TYPE(pw_hpc_mpi_ctx_t)                            :: mpi

                     done = .FALSE.
                     pg_c => r3d_coarse%pw_grid
                     pg_f => c1d_fine%pw_grid
                     ng_coarse = pg_c%ngpts_cut_local
                     ng_fine = SIZE(c1d_fine%array)
                     local_ok = ((.NOT. pg_c%spherical) .AND. (.NOT. pg_f%spherical) .AND. &
                                 pg_c%ngpts_cut <= pg_f%ngpts_cut .AND. &
                                 ng_coarse <= ng_fine .AND. &
                                 SIZE(r3d_coarse%array, 2) == pg_c%npts(2) .AND. &
                                 SIZE(r3d_coarse%array, 3) == pg_c%npts(3))

                     NULLIFY (gidx)
                     IF (local_ok) THEN
                        IF (pg_f%id_nr == pg_c%reference) THEN
                           IF (ASSOCIATED(pg_c%gidx)) THEN
                              IF (SIZE(pg_c%gidx) >= ng_coarse) gidx => pg_c%gidx
                           END IF
                        ELSE IF (pg_c%id_nr == pg_f%reference) THEN
                           IF (ASSOCIATED(pg_f%gidx)) THEN
                              IF (SIZE(pg_f%gidx) >= ng_coarse) gidx => pg_f%gidx
                           END IF
                        END IF
                        local_ok = ASSOCIATED(gidx)
                     END IF

                     plan_h = -1_C_INT
                     is_half = 0_C_INT
                     IF (local_ok) plan_h = pw_hpc_plan_get(pg_c, .TRUE., is_half)
                     CALL pw_hpc_mpi_bind(plan_h, is_half, 1_C_INT, pg_c, mpi, bind_ok, allow_bind=local_ok)
                     IF (.NOT. bind_ok) RETURN

                     CALL timeset(routineN, handle)

                     dummy_r = 0.0_dp
                     dummy_c = z_zero
                     dummy_i = 1_C_INT
                     IF (ng_coarse > 0 .AND. ng_fine > 0) THEN
                        CALL cp2k_hpc_pw_r3d_scatter_gidx_x_bw(plan_h, c1d_fine%array, gidx)
                     ELSE
                        CALL cp2k_hpc_pw_r3d_scatter_gidx_x_bw(plan_h, dummy_c, dummy_i)
                     END IF
                     CALL pg_c%para%group%alltoall(mpi%sb_f, mpi%bw_sc, mpi%bw_sd, &
                                                   mpi%rr_f, mpi%bw_rc, mpi%bw_rd)
                     IF (SIZE(r3d_coarse%array) > 0) THEN
                        CALL cp2k_hpc_pw_r3d_yz_bw_unpack_scale(plan_h, scale, r3d_coarse%array)
                     ELSE
                        CALL cp2k_hpc_pw_r3d_yz_bw_unpack_scale(plan_h, scale, dummy_r)
                     END IF

                     CALL pw_hpc_mpi_release(mpi)
                     done = .TRUE.
                     CALL timestop(handle)
                  END FUNCTION pw_hpc_fft_c1d_gidx_to_r3d_scale

! **************************************************************************************************
!> \brief Distributed complex 3D FFT (cache-local 2x1D C2C + adaptive X-FFT).
! **************************************************************************************************
                  FUNCTION pw_hpc_fft_c3d_c1d(fsign, pw_grid, c3d, gin, scale_out) RESULT(done)
                     INTEGER, INTENT(IN)                                :: fsign
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(INOUT)                                   :: c3d
                     COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
                        INTENT(INOUT)                                   :: gin
                     REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: scale_out
                     LOGICAL                                            :: done

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'fft3d_ps_hpc_c2c'

                     COMPLEX(KIND=dp), DIMENSION(1)                     :: dummy_c
                     INTEGER                                            :: handle
                     INTEGER(KIND=C_INT)                                :: is_half, plan_h
                     LOGICAL                                            :: bind_ok, local_ok
                     TYPE(pw_hpc_mpi_ctx_t)                            :: mpi

                     done = .FALSE.
                     local_ok = (SIZE(c3d, 2) == pw_grid%npts(2) .AND. &
                                 SIZE(c3d, 3) == pw_grid%npts(3) .AND. &
                                 SIZE(gin, 1) == pw_grid%npts(1) .AND. &
                                 2_int_8*INT(SIZE(c3d, 1), KIND=int_8)* &
                                 INT(SIZE(c3d, 2), KIND=int_8)* &
                                 INT(SIZE(c3d, 3), KIND=int_8) <= 1073741824_int_8)
                     plan_h = -1_C_INT
                     is_half = 0_C_INT
                     IF (local_ok) plan_h = pw_hpc_plan_get(pw_grid, .FALSE., is_half)
                     CALL pw_hpc_mpi_bind(plan_h, 0_C_INT, 2_C_INT, pw_grid, mpi, bind_ok, allow_bind=local_ok)
                     IF (.NOT. bind_ok) RETURN

                     CALL timeset(routineN, handle)

                     dummy_c = z_zero
                     IF (fsign == FWFFT) THEN
                        IF (PRESENT(scale_out)) THEN
                           scale_out = 1.0_dp/REAL(PRODUCT(INT(pw_grid%npts, KIND=int_8)), KIND=dp)
                        END IF
                        IF (SIZE(c3d) > 0) THEN
                           CALL cp2k_hpc_pw_c3d_yz_fw_pack(plan_h, c3d)
                        ELSE
                           CALL cp2k_hpc_pw_c3d_yz_fw_pack(plan_h, dummy_c)
                        END IF
                        CALL pw_grid%para%group%alltoall(mpi%rr_f, mpi%fw_sc, mpi%fw_sd, &
                                                         mpi%sb_f, mpi%fw_rc, mpi%fw_rd)
                        IF (SIZE(gin) > 0) THEN
                           CALL cp2k_hpc_pw_c3d_x_fw(plan_h, gin)
                        ELSE
                           CALL cp2k_hpc_pw_c3d_x_fw(plan_h, dummy_c)
                        END IF
                     ELSE
                        IF (SIZE(gin) > 0) THEN
                           CALL cp2k_hpc_pw_c3d_x_bw(plan_h, gin)
                        ELSE
                           CALL cp2k_hpc_pw_c3d_x_bw(plan_h, dummy_c)
                        END IF
                        CALL pw_grid%para%group%alltoall(mpi%sb_f, mpi%bw_sc, mpi%bw_sd, &
                                                         mpi%rr_f, mpi%bw_rc, mpi%bw_rd)
                        IF (SIZE(c3d) > 0) THEN
                           CALL cp2k_hpc_pw_c3d_yz_bw_unpack(plan_h, c3d)
                        ELSE
                           CALL cp2k_hpc_pw_c3d_yz_bw_unpack(plan_h, dummy_c)
                        END IF
                     END IF

                     CALL pw_hpc_mpi_release(mpi)
                     done = .TRUE.
                     CALL timestop(handle)
                  END FUNCTION pw_hpc_fft_c3d_c1d

! **************************************************************************************************
!> \brief Fused ray-space spin-paired XC gradient (zero tmp_c/tmp_g/z_g/gather/scatter).
! **************************************************************************************************
                  FUNCTION pw_hpc_xc_grad_spin_paired(pw_grid, rho_ra, rho_rb, b_vec, nyq, &
                                                       drho_a, drho_b, rho_ga, rho_gb) RESULT(done)
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_ra, rho_rb
                     REAL(KIND=dp), DIMENSION(3), INTENT(IN)            :: b_vec
                     INTEGER, DIMENSION(3), INTENT(IN)                  :: nyq
                     TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(INOUT)  :: drho_a, drho_b
                     TYPE(pw_c1d_gs_type), INTENT(IN), OPTIONAL         :: rho_ga, rho_gb
                     LOGICAL                                            :: done

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_hpc_xc_grad_ray'

                     COMPLEX(KIND=dp), DIMENSION(1)                     :: dummy_c
                     INTEGER                                            :: flags(2), handle, idir
                     INTEGER(KIND=C_INT)                                :: is_half, plan_h
                     LOGICAL                                            :: bind_ok, local_ok, use_rho_g
                     REAL(KIND=dp)                                      :: norm
                     REAL(KIND=dp), DIMENSION(1)                        :: dummy_r
                     TYPE(pw_hpc_mpi_ctx_t)                            :: mpi

                     done = .FALSE.
                     local_ok = (pw_grid%grid_span == FULLSPACE .AND. (.NOT. pw_grid%spherical) .AND. &
                                 SIZE(rho_ra%array, 2) == pw_grid%npts(2) .AND. &
                                 SIZE(rho_ra%array, 3) == pw_grid%npts(3))

                     dummy_r = 0.0_dp
                     dummy_c = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     use_rho_g = PRESENT(rho_ga) .AND. PRESENT(rho_gb)
                     IF (use_rho_g) THEN
                        use_rho_g = ASSOCIATED(rho_ga%pw_grid, rho_ra%pw_grid) .AND. &
                                    ASSOCIATED(rho_gb%pw_grid, rho_rb%pw_grid)
                     END IF

                     ! Collectively agree on ray-XC eligibility and use_rho_g before any rank
                     ! branches into Half-Z Alltoallv calls (~16-19% faster than PairFullZ on 8x2T).
                     flags(1) = MERGE(1, 0, local_ok)
                     flags(2) = MERGE(1, 0, use_rho_g)
                     CALL pw_grid%para%group%min(flags)
                     IF (flags(1) == 0) RETURN
                     use_rho_g = (flags(2) == 1)

                     plan_h = pw_hpc_plan_get(pw_grid, .TRUE., is_half)
                     CALL pw_hpc_mpi_bind(plan_h, 1_C_INT, 1_C_INT, pw_grid, mpi, bind_ok, &
                                           allow_bind=(is_half /= 0_C_INT), allow_owner=.TRUE.)
                     IF (.NOT. bind_ok) RETURN

                     CALL timeset(routineN, handle)
                     norm = 1.0_dp/REAL(PRODUCT(INT(pw_grid%npts, KIND=int_8)), KIND=dp)

                     ! Spin alpha
                     IF (use_rho_g) THEN
                        IF (SIZE(rho_ga%array) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_scatter_store(plan_h, rho_ga%array)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_scatter_store(plan_h, dummy_c)
                        END IF
                     ELSE
                        IF (SIZE(rho_ra%array) > 0 .AND. SIZE(rho_rb%array) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, rho_ra%array)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, dummy_r)
                        END IF
                        IF (mpi%owner_mode) THEN
                           CALL pw_exchange_sync(mpi%exchange)
                        ELSE
                           CALL pw_grid%para%group%alltoall(mpi%rr_f, mpi%fw_sc, mpi%fw_sd, &
                                                            mpi%sb_f, mpi%fw_rc, mpi%fw_rd)
                        END IF
                        CALL cp2k_hpc_pw_ray_x_fw_store_rks(plan_h, norm)
                     END IF
                     DO idir = 1, 3
                        CALL cp2k_hpc_pw_ray_derive_x_bw_rks(plan_h, INT(idir - 1, KIND=C_INT), &
                                                              b_vec(idir), INT(nyq(idir), KIND=C_INT))
                        IF (mpi%owner_mode) THEN
                           CALL pw_exchange_sync(mpi%exchange)
                        ELSE
                           CALL pw_grid%para%group%alltoall(mpi%sb_f, mpi%bw_sc, mpi%bw_sd, &
                                                            mpi%rr_f, mpi%bw_rc, mpi%bw_rd)
                        END IF
                        IF (SIZE(drho_a(idir)%array) > 0 .AND. SIZE(drho_b(idir)%array) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_yz_bw_unpack(plan_h, drho_a(idir)%array)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_yz_bw_unpack(plan_h, dummy_r)
                        END IF
                        IF (mpi%owner_mode) CALL pw_exchange_sync(mpi%exchange)
                     END DO

                     ! Spin beta
                     IF (use_rho_g) THEN
                        IF (SIZE(rho_gb%array) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_scatter_store(plan_h, rho_gb%array)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_scatter_store(plan_h, dummy_c)
                        END IF
                     ELSE
                        IF (SIZE(rho_rb%array) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, rho_rb%array)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, dummy_r)
                        END IF
                        IF (mpi%owner_mode) THEN
                           CALL pw_exchange_sync(mpi%exchange)
                        ELSE
                           CALL pw_grid%para%group%alltoall(mpi%rr_f, mpi%fw_sc, mpi%fw_sd, &
                                                            mpi%sb_f, mpi%fw_rc, mpi%fw_rd)
                        END IF
                        CALL cp2k_hpc_pw_ray_x_fw_store_rks(plan_h, norm)
                     END IF
                     DO idir = 1, 3
                        CALL cp2k_hpc_pw_ray_derive_x_bw_rks(plan_h, INT(idir - 1, KIND=C_INT), &
                                                              b_vec(idir), INT(nyq(idir), KIND=C_INT))
                        IF (mpi%owner_mode) THEN
                           CALL pw_exchange_sync(mpi%exchange)
                        ELSE
                           CALL pw_grid%para%group%alltoall(mpi%sb_f, mpi%bw_sc, mpi%bw_sd, &
                                                            mpi%rr_f, mpi%bw_rc, mpi%bw_rd)
                        END IF
                        IF (SIZE(drho_b(idir)%array) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_yz_bw_unpack(plan_h, drho_b(idir)%array)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_yz_bw_unpack(plan_h, dummy_r)
                        END IF
                        IF (mpi%owner_mode .AND. idir < 3) CALL pw_exchange_sync(mpi%exchange)
                     END DO

                     CALL pw_hpc_mpi_release(mpi)
                     done = .TRUE.
                     CALL timestop(handle)
                  END FUNCTION pw_hpc_xc_grad_spin_paired

! **************************************************************************************************
!> \brief Fused ray-space spin-paired XC divergence (plain, scaled, or post-LibXC LSD).
! **************************************************************************************************
                  FUNCTION pw_hpc_xc_div_spin_paired(pw_grid, mode, b_vec, nyq, &
                                                      a1, a2, a3, b1, b2, b3, sa, sb, &
                                                      vxc_a, vxc_b, &
                                                      scale_a, scale_b, &
                                                      has_tot, drho_cutoff, &
                                                      da, na, db, nb, dt, nt) RESULT(done)
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     INTEGER, INTENT(IN)                                :: mode
                     REAL(KIND=dp), DIMENSION(3), INTENT(IN)            :: b_vec
                     INTEGER, DIMENSION(3), INTENT(IN)                  :: nyq
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(IN)                                      :: a1, a2, a3, b1, b2, b3
                     REAL(KIND=dp), INTENT(IN)                          :: sa, sb
                     TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: vxc_a, vxc_b
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(IN), OPTIONAL                            :: scale_a, scale_b
                     LOGICAL, INTENT(IN), OPTIONAL                      :: has_tot
                     REAL(KIND=dp), INTENT(IN), OPTIONAL                :: drho_cutoff
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(INOUT), OPTIONAL                         :: da, db, dt
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(IN), OPTIONAL                            :: na, nb, nt
                     LOGICAL                                            :: done

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_hpc_xc_div_ray'

                     INTEGER                                            :: handle, idir
                     INTEGER(KIND=C_INT)                                :: is_half, plan_h, tot_flag
                     LOGICAL                                            :: bind_ok, local_ok
                     REAL(KIND=dp)                                      :: cut, norm
                     REAL(KIND=dp), DIMENSION(1)                        :: dummy_r
                     TYPE(pw_hpc_mpi_ctx_t)                            :: mpi

                     done = .FALSE.
                     local_ok = (pw_grid%grid_span == FULLSPACE .AND. (.NOT. pw_grid%spherical) .AND. &
                                 SIZE(vxc_a%array, 2) == pw_grid%npts(2) .AND. &
                                 SIZE(vxc_a%array, 3) == pw_grid%npts(3))
                     plan_h = -1_C_INT
                     is_half = 0_C_INT
                     IF (local_ok) plan_h = pw_hpc_plan_get(pw_grid, .FALSE., is_half)
                     CALL pw_hpc_mpi_bind(plan_h, 0_C_INT, 2_C_INT, pw_grid, mpi, bind_ok, allow_bind=local_ok)
                     IF (.NOT. bind_ok) RETURN

                     CALL timeset(routineN, handle)

                     dummy_r = 0.0_dp
                     norm = 1.0_dp/REAL(PRODUCT(INT(pw_grid%npts, KIND=int_8)), KIND=dp)
                     tot_flag = 0_C_INT
                     cut = 0.0_dp
                     IF (PRESENT(has_tot)) tot_flag = MERGE(1_C_INT, 0_C_INT, has_tot)
                     IF (PRESENT(drho_cutoff)) cut = drho_cutoff

                     DO idir = 1, 3
                        IF (SIZE(vxc_a%array) > 0) THEN
                           IF (mode == 0) THEN
                              IF (idir == 1) CALL cp2k_hpc_pw_pair_yz_fw_pack(plan_h, a1, b1, sa, sb)
                              IF (idir == 2) CALL cp2k_hpc_pw_pair_yz_fw_pack(plan_h, a2, b2, sa, sb)
                              IF (idir == 3) CALL cp2k_hpc_pw_pair_yz_fw_pack(plan_h, a3, b3, sa, sb)
                           ELSE IF (mode == 1) THEN
                              IF (idir == 1) CALL cp2k_hpc_pw_pair_scaled_yz_fw_pack(plan_h, a1, b1, scale_a, scale_b, sa, sb)
                              IF (idir == 2) CALL cp2k_hpc_pw_pair_scaled_yz_fw_pack(plan_h, a2, b2, scale_a, scale_b, sa, sb)
                              IF (idir == 3) CALL cp2k_hpc_pw_pair_scaled_yz_fw_pack(plan_h, a3, b3, scale_a, scale_b, sa, sb)
                           ELSE
                              IF (idir == 1) CALL cp2k_hpc_pw_xc_div_post_yz_fw_pack( &
                                 plan_h, 1_C_INT, tot_flag, cut, da, na, db, nb, dt, nt, a1, b1)
                              IF (idir == 2) CALL cp2k_hpc_pw_xc_div_post_yz_fw_pack( &
                                 plan_h, 0_C_INT, tot_flag, cut, da, na, db, nb, dt, nt, a2, b2)
                              IF (idir == 3) CALL cp2k_hpc_pw_xc_div_post_yz_fw_pack( &
                                 plan_h, 0_C_INT, tot_flag, cut, da, na, db, nb, dt, nt, a3, b3)
                           END IF
                        ELSE
                           CALL cp2k_hpc_pw_pair_yz_fw_pack(plan_h, dummy_r, dummy_r, 1.0_dp, 1.0_dp)
                        END IF
                        CALL pw_grid%para%group%alltoall(mpi%rr_f, mpi%fw_sc, mpi%fw_sd, &
                                                         mpi%sb_f, mpi%fw_rc, mpi%fw_rd)
                        CALL cp2k_hpc_pw_ray_x_fw_derive_accum( &
                           plan_h, INT(idir - 1, KIND=C_INT), b_vec(idir), INT(nyq(idir), KIND=C_INT), &
                           norm, MERGE(1_C_INT, 0_C_INT, idir > 1))
                     END DO

                     CALL cp2k_hpc_pw_ray_x_bw_from_store(plan_h)
                     CALL pw_grid%para%group%alltoall(mpi%sb_f, mpi%bw_sc, mpi%bw_sd, &
                                                      mpi%rr_f, mpi%bw_rc, mpi%bw_rd)
                     IF (SIZE(vxc_a%array) > 0) THEN
                        CALL cp2k_hpc_pw_pair_yz_bw_unpack(plan_h, vxc_a%array, vxc_b%array, 1_C_INT)
                     ELSE
                        CALL cp2k_hpc_pw_pair_yz_bw_unpack(plan_h, dummy_r, dummy_r, 1_C_INT)
                     END IF

                     CALL pw_hpc_mpi_release(mpi)
                     done = .TRUE.
                     CALL timestop(handle)
                  END FUNCTION pw_hpc_xc_div_spin_paired

! **************************************************************************************************
!> \brief Fused ray-space RKS XC gradient (Half-Z R2C/C2R, zero tmp_g, fused norm_drho).
! **************************************************************************************************
                  FUNCTION pw_hpc_xc_grad_rks(pw_grid, rho_r, rho_g, has_rho_g, b_vec, nyq, &
                                               drho, norm_drho, has_tot, tx, ty, tz) RESULT(done)
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     TYPE(pw_r3d_rs_type), INTENT(IN)                   :: rho_r
                     TYPE(pw_c1d_gs_type), INTENT(IN)                   :: rho_g
                     LOGICAL, INTENT(IN)                                :: has_rho_g
                     REAL(KIND=dp), DIMENSION(3), INTENT(IN)            :: b_vec
                     INTEGER, DIMENSION(3), INTENT(IN)                  :: nyq
                     TYPE(pw_r3d_rs_type), DIMENSION(3), INTENT(INOUT)  :: drho
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(OUT), OPTIONAL                           :: norm_drho
                     LOGICAL, INTENT(IN), OPTIONAL                      :: has_tot
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), &
                        INTENT(OUT), OPTIONAL                           :: tx, ty, tz
                     LOGICAL                                            :: done

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_hpc_xc_grad_rks'

                     COMPLEX(KIND=dp), DIMENSION(1)                     :: dummy_c
                     INTEGER                                            :: flags(2), handle, idir
                     INTEGER(KIND=C_INT)                                :: is_half, plan_h, tot_flag
                     LOGICAL                                            :: bind_ok, local_ok, use_rho_g
                     REAL(KIND=dp)                                      :: norm
                     REAL(KIND=dp), DIMENSION(1)                        :: dummy_r
                     TYPE(pw_hpc_mpi_ctx_t)                            :: mpi

                     done = .FALSE.
                     local_ok = ((.NOT. pw_grid%spherical) .AND. &
                                 SIZE(drho(1)%array, 2) == pw_grid%npts(2) .AND. &
                                 SIZE(drho(1)%array, 3) == pw_grid%npts(3))
                     flags(1) = MERGE(1, 0, local_ok)
                     flags(2) = MERGE(1, 0, has_rho_g)
                     CALL pw_grid%para%group%min(flags)
                     IF (flags(1) == 0) RETURN
                     use_rho_g = (flags(2) == 1)

                     plan_h = pw_hpc_plan_get(pw_grid, .TRUE., is_half)
                     CALL pw_hpc_mpi_bind(plan_h, is_half, 1_C_INT, pw_grid, mpi, bind_ok)
                     IF (.NOT. bind_ok) RETURN

                     CALL timeset(routineN, handle)

                     dummy_r = 0.0_dp
                     dummy_c = CMPLX(0.0_dp, 0.0_dp, KIND=dp)
                     IF (use_rho_g) THEN
                        IF (SIZE(rho_g%array) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_scatter_store(plan_h, rho_g%array)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_scatter_store(plan_h, dummy_c)
                        END IF
                     ELSE
                        norm = 1.0_dp/REAL(PRODUCT(INT(pw_grid%npts, KIND=int_8)), KIND=dp)
                        IF (SIZE(rho_r%array) > 0) THEN
                           CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, rho_r%array)
                        ELSE
                           CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, dummy_r)
                        END IF
                        CALL pw_grid%para%group%alltoall(mpi%rr_f, mpi%fw_sc, mpi%fw_sd, &
                                                         mpi%sb_f, mpi%fw_rc, mpi%fw_rd)
                        CALL cp2k_hpc_pw_ray_x_fw_store_rks(plan_h, norm)
                     END IF

                     tot_flag = 0_C_INT
                     IF (PRESENT(has_tot)) tot_flag = MERGE(1_C_INT, 0_C_INT, has_tot)

                     DO idir = 1, 3
                        CALL cp2k_hpc_pw_ray_derive_x_bw_rks(plan_h, INT(idir - 1, KIND=C_INT), &
                                                              b_vec(idir), INT(nyq(idir), KIND=C_INT))
                        CALL pw_grid%para%group%alltoall(mpi%sb_f, mpi%bw_sc, mpi%bw_sd, &
                                                         mpi%rr_f, mpi%bw_rc, mpi%bw_rd)
                        IF (idir == 3 .AND. PRESENT(norm_drho)) THEN
                           IF (SIZE(drho(3)%array) > 0) THEN
                              IF (tot_flag /= 0_C_INT .AND. PRESENT(tx) .AND. PRESENT(ty) .AND. PRESENT(tz)) THEN
                                 CALL cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm( &
                                    plan_h, drho(3)%array, drho(1)%array, drho(2)%array, &
                                    norm_drho, 1_C_INT, tx, ty, tz)
                              ELSE
                                 CALL cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm( &
                                    plan_h, drho(3)%array, drho(1)%array, drho(2)%array, &
                                    norm_drho, 0_C_INT, dummy_r, dummy_r, dummy_r)
                              END IF
                           ELSE
                              CALL cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm( &
                                 plan_h, dummy_r, dummy_r, dummy_r, dummy_r, &
                                 0_C_INT, dummy_r, dummy_r, dummy_r)
                           END IF
                        ELSE
                           IF (SIZE(drho(idir)%array) > 0) THEN
                              CALL cp2k_hpc_pw_r3d_yz_bw_unpack(plan_h, drho(idir)%array)
                           ELSE
                              CALL cp2k_hpc_pw_r3d_yz_bw_unpack(plan_h, dummy_r)
                           END IF
                        END IF
                     END DO

                     CALL pw_hpc_mpi_release(mpi)
                     done = .TRUE.
                     CALL timestop(handle)
                  END FUNCTION pw_hpc_xc_grad_rks

! **************************************************************************************************
!> \brief Fused ray-space RKS XC divergence (Half-Z R2C/C2R, zero tmp_g/vxc_g/pw_axpy).
! **************************************************************************************************
                  FUNCTION pw_hpc_xc_div_rks(pw_grid, mode, b_vec, nyq, &
                                              d1, d2, d3, vxc_r, &
                                              drho_cutoff, dt, nt) RESULT(done)
                     TYPE(pw_grid_type), INTENT(IN)                     :: pw_grid
                     INTEGER, INTENT(IN)                                :: mode
                     REAL(KIND=dp), DIMENSION(3), INTENT(IN)            :: b_vec
                     INTEGER, DIMENSION(3), INTENT(IN)                  :: nyq
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(IN)                                      :: d1, d2, d3
                     TYPE(pw_r3d_rs_type), INTENT(INOUT)                :: vxc_r
                     REAL(KIND=dp), INTENT(IN), OPTIONAL                :: drho_cutoff
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(INOUT), OPTIONAL                         :: dt
                     REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
                        INTENT(IN), OPTIONAL                            :: nt
                     LOGICAL                                            :: done

                     CHARACTER(len=*), PARAMETER                        :: routineN = 'pw_hpc_xc_div_rks'

                     INTEGER                                            :: handle, idir
                     INTEGER(KIND=C_INT)                                :: is_half, plan_h
                     LOGICAL                                            :: bind_ok, local_ok
                     REAL(KIND=dp)                                      :: cut, norm
                     REAL(KIND=dp), DIMENSION(1)                        :: dummy_r
                     TYPE(pw_hpc_mpi_ctx_t)                            :: mpi

                     done = .FALSE.
                     local_ok = ((.NOT. pw_grid%spherical) .AND. &
                                 SIZE(vxc_r%array, 2) == pw_grid%npts(2) .AND. &
                                 SIZE(vxc_r%array, 3) == pw_grid%npts(3))
                     plan_h = -1_C_INT
                     is_half = 0_C_INT
                     IF (local_ok) plan_h = pw_hpc_plan_get(pw_grid, .TRUE., is_half)
                     CALL pw_hpc_mpi_bind(plan_h, is_half, 1_C_INT, pw_grid, mpi, bind_ok, allow_bind=local_ok)
                     IF (.NOT. bind_ok) RETURN

                     CALL timeset(routineN, handle)

                     dummy_r = 0.0_dp
                     norm = 1.0_dp/REAL(PRODUCT(INT(pw_grid%npts, KIND=int_8)), KIND=dp)
                     cut = 0.0_dp
                     IF (PRESENT(drho_cutoff)) cut = drho_cutoff

                     DO idir = 1, 3
                        IF (SIZE(vxc_r%array) > 0) THEN
                           IF (mode == 0) THEN
                              IF (idir == 1) CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, d1)
                              IF (idir == 2) CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, d2)
                              IF (idir == 3) CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, d3)
                           ELSE
                              IF (idir == 1) CALL cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(plan_h, 1_C_INT, cut, dt, nt, d1)
                              IF (idir == 2) CALL cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(plan_h, 0_C_INT, cut, dt, nt, d2)
                              IF (idir == 3) CALL cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(plan_h, 0_C_INT, cut, dt, nt, d3)
                           END IF
                        ELSE
                           CALL cp2k_hpc_pw_r3d_yz_fw_pack(plan_h, dummy_r)
                        END IF
                        CALL pw_grid%para%group%alltoall(mpi%rr_f, mpi%fw_sc, mpi%fw_sd, &
                                                         mpi%sb_f, mpi%fw_rc, mpi%fw_rd)
                        CALL cp2k_hpc_pw_ray_x_fw_derive_accum_rks( &
                           plan_h, INT(idir - 1, KIND=C_INT), b_vec(idir), INT(nyq(idir), KIND=C_INT), &
                           norm, MERGE(1_C_INT, 0_C_INT, idir > 1))
                     END DO

                     CALL cp2k_hpc_pw_ray_x_bw_from_store_rks(plan_h)
                     CALL pw_grid%para%group%alltoall(mpi%sb_f, mpi%bw_sc, mpi%bw_sd, &
                                                      mpi%rr_f, mpi%bw_rc, mpi%bw_rd)
                     IF (SIZE(vxc_r%array) > 0) THEN
                        CALL cp2k_hpc_pw_r3d_yz_bw_unpack_add(plan_h, vxc_r%array)
                     ELSE
                        CALL cp2k_hpc_pw_r3d_yz_bw_unpack_add(plan_h, dummy_r)
                     END IF

                     CALL pw_hpc_mpi_release(mpi)
                     done = .TRUE.
                     CALL timestop(handle)
                  END FUNCTION pw_hpc_xc_div_rks

! **************************************************************************************************
!> \brief Accumulate transverse-plane-averaged (0,0,k) Fourier modes along axis idir into c_1d.
! **************************************************************************************************
                  SUBROUTINE pw_accum_plane_modes(pw_gs, idir, isurf, jsurf, n_dir, c_1d)
                     TYPE(pw_c1d_gs_type), INTENT(IN)                   :: pw_gs
                     INTEGER, INTENT(IN)                                :: idir, isurf, jsurf, n_dir
                     COMPLEX(KIND=dp), DIMENSION(0:), INTENT(INOUT)     :: c_1d

                     COMPLEX(KIND=dp)                                   :: cv
                     INTEGER                                            :: idx, ig, k, ng
                     LOGICAL                                            :: is_half

                     IF (.NOT. ASSOCIATED(pw_gs%array) .OR. .NOT. ASSOCIATED(pw_gs%pw_grid)) RETURN
                     ng = SIZE(pw_gs%array)
                     IF (ng <= 0) RETURN
                     is_half = (pw_gs%pw_grid%grid_span == HALFSPACE)
                     IF (.NOT. is_half .AND. pw_gs%pw_grid%grid_span /= FULLSPACE) RETURN

                     DO ig = 1, ng
                        IF (pw_gs%pw_grid%g_hat(isurf, ig) == 0 .AND. &
                            pw_gs%pw_grid%g_hat(jsurf, ig) == 0) THEN
                           k = pw_gs%pw_grid%g_hat(idir, ig)
                           idx = MERGE(k, k + n_dir, k >= 0)
                           cv = pw_gs%array(ig)
                           c_1d(idx) = c_1d(idx) + cv
                           IF (is_half .AND. idx /= 0 .AND. 2*idx /= n_dir) THEN
                              c_1d(n_dir - idx) = c_1d(n_dir - idx) + CONJG(cv)
                           END IF
                        END IF
                     END DO
                  END SUBROUTINE pw_accum_plane_modes

                  END MODULE pw_methods
