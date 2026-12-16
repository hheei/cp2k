!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \par History
!>      JGH (30-Nov-2000): ESSL FFT Library added
!>      JGH (05-Jan-2001): Added SGI library FFT
!>      JGH (14-Jan-2001): Added parallel 3d FFT
!>      JGH (10-Feb-2006): New interface type
!>      JGH (31-Mar-2008): Remove local allocates and reshapes (performance)
!>                         Possible problems can be related with setting arrays
!>                         not to zero
!>                         Some interfaces could be further simplified by avoiding
!>                         an initial copy. However, this assumes contiguous arrays
!>      IAB (15-Oct-2008): Moved mp_cart_sub calls out of cube_tranpose_* and into
!>                         fft_scratch type, reducing number of calls dramatically
!>      IAB (05-Dec-2008): Moved all other non-essential MPI calls into scratch type
!>      IAB (09-Jan-2009): Added fft_plan_type to store FFT data, including cached FFTW plans
!>      IAB (13-Feb-2009): Extended plan caching to serial 3D FFT (fft3d_s)
!>      IAB (09-Oct-2009): Added OpenMP directives to parallel 3D FFT
!>                         (c) The Numerical Algorithms Group (NAG) Ltd, 2008-2009 on behalf of the HECToR project
!>      HFP (17-Oct-2024): Thread-safety insurance (CPASSERT), and OMP ATOMIC (tick_fft_pool)
!> \author JGH
! **************************************************************************************************
MODULE fft_tools
   USE ISO_C_BINDING,                   ONLY: &
        C_CHAR, C_DOUBLE, C_DOUBLE_COMPLEX, C_F_POINTER, C_INT, C_INT64_T, C_LOC, C_NULL_CHAR, &
        C_PTR, C_SIZE_T
   USE cp_log_handling,                 ONLY: cp_logger_get_default_io_unit
   USE fft_lib,                         ONLY: &
        fft_1dm, fft_3d, fft_alloc, fft_create_plan_1dm, fft_create_plan_3d, fft_dealloc, &
        fft_destroy_plan, fft_do_cleanup, fft_do_init, fft_get_lengths, fft_library
   USE fft_plan,                        ONLY: fft_plan_type
   USE fftw3_lib,                       ONLY: fftw3_can_export_wisdom,&
                                              fftw3_export_wisdom_to_string,&
                                              fftw3_import_wisdom_from_string
   USE kinds,                           ONLY: dp,&
                                              dp_size,&
                                              int_4,&
                                              int_8,&
                                              sp
   USE mathconstants,                   ONLY: z_zero
   USE message_passing,                 ONLY: mp_cart_type,&
                                              mp_comm_null,&
                                              mp_comm_type,&
                                              mp_request_type,&
                                              mp_waitall
   USE offload_api,                     ONLY: offload_free_pinned_mem,&
                                              offload_malloc_pinned_mem

!$ USE OMP_LIB, ONLY: omp_get_max_threads, omp_get_thread_num, omp_in_parallel

#include "../base/base_uses.f90"

   IMPLICIT NONE

   CHARACTER(len=*), PARAMETER, PRIVATE :: moduleN = 'fft_tools'

   ! Types for the pool of scratch data needed in FFT routines
   ! keep the subroutine "is_equal" up-to-date
   ! needs a default initialization
   TYPE fft_scratch_sizes
      INTEGER                              :: nx = 0, ny = 0, nz = 0
      INTEGER                              :: lmax = 0, mmax = 0, nmax = 0
      INTEGER                              :: mx1 = 0, mx2 = 0, mx3 = 0
      INTEGER                              :: my1 = 0, my2 = 0, my3 = 0
      INTEGER                              :: mz1 = 0, mz2 = 0, mz3 = 0
      INTEGER                              :: mcz1 = 0, mcz2 = 0, mcy3 = 0, mcx2 = 0
      INTEGER                              :: lg = 0, mg = 0
      INTEGER                              :: nbx = 0, nbz = 0
      INTEGER                              :: nmray = 0, nyzray = 0
      ! plane distribution: rays of each rank stored ray_pitch(nray, ray_align) apart (0: nray)
      INTEGER                              :: ray_align = 0
      TYPE(mp_cart_type)                   :: rs_group = mp_cart_type()
      INTEGER, DIMENSION(2)                :: g_pos = 0, r_pos = 0, r_dim = 0
      INTEGER                              :: numtask = 0
   END TYPE fft_scratch_sizes

   TYPE fft_scratch_type
      INTEGER                              :: fft_scratch_id = 0
      INTEGER                              :: tf_type = -1
      LOGICAL                              :: in_use = .TRUE.
      TYPE(mp_comm_type)                   :: group = mp_comm_type()
      INTEGER, DIMENSION(3)                :: nfft = -1
      ! to be used in cube_transpose_* routines
      TYPE(mp_cart_type), DIMENSION(2)     :: cart_sub_comm = mp_cart_type()
      INTEGER, DIMENSION(2)                :: dim = -1, pos = -1
      ! to be used in fft3d_s
      COMPLEX(KIND=dp), DIMENSION(:, :, :), POINTER, CONTIGUOUS &
         :: ziptr => NULL(), zoptr => NULL()
      ! to be used in fft3d_ps : block distribution
      COMPLEX(KIND=dp), DIMENSION(:, :), CONTIGUOUS, POINTER &
         :: p1buf => NULL(), p2buf => NULL(), p3buf => NULL(), p4buf => NULL(), &
            p5buf => NULL(), p6buf => NULL(), p7buf => NULL()
      ! to be used in fft3d_ps : plane distribution
      COMPLEX(KIND=dp), DIMENSION(:, :), POINTER, CONTIGUOUS &
         :: r1buf => NULL(), r2buf => NULL()
      COMPLEX(KIND=dp), DIMENSION(:, :, :), POINTER, CONTIGUOUS &
         :: tbuf => NULL()
      ! to be used in fft3d_pb
      COMPLEX(KIND=dp), DIMENSION(:, :), POINTER, CONTIGUOUS &
         :: a1buf => NULL(), a2buf => NULL(), a3buf => NULL(), &
            a4buf => NULL(), a5buf => NULL(), a6buf => NULL()
      ! to be used in communication routines
      INTEGER, DIMENSION(:), CONTIGUOUS, POINTER    :: scount => NULL(), rcount => NULL(), sdispl => NULL(), rdispl => NULL()
      INTEGER, DIMENSION(:, :), CONTIGUOUS, POINTER :: pgcube => NULL()
      INTEGER, DIMENSION(:), CONTIGUOUS, POINTER    :: xzcount => NULL(), yzcount => NULL(), xzdispl => NULL(), yzdispl => NULL()
      INTEGER                                       :: in = 0, mip = -1
      REAL(KIND=dp)                                 :: rsratio = 1.0_dp
      COMPLEX(KIND=dp), DIMENSION(:), POINTER, CONTIGUOUS &
         :: xzbuf => NULL(), yzbuf => NULL()
      COMPLEX(KIND=sp), DIMENSION(:), POINTER, CONTIGUOUS &
         :: xzbuf_sgl => NULL(), yzbuf_sgl => NULL()
      COMPLEX(KIND=dp), DIMENSION(:, :), POINTER, CONTIGUOUS &
         :: rbuf1 => NULL(), rbuf2 => NULL(), rbuf3 => NULL(), rbuf4 => NULL(), &
            rbuf5 => NULL(), rbuf6 => NULL(), rr => NULL()
      COMPLEX(KIND=sp), DIMENSION(:, :), POINTER, CONTIGUOUS &
         :: ss => NULL(), tt => NULL()
      INTEGER, DIMENSION(:, :), POINTER, CONTIGUOUS :: pgrid => NULL()
      INTEGER, DIMENSION(:), POINTER, CONTIGUOUS    :: xcor => NULL(), zcor => NULL(), pzcoord => NULL()
      TYPE(fft_scratch_sizes)                       :: sizes = fft_scratch_sizes()
      TYPE(fft_plan_type), DIMENSION(6)             :: fft_plan = fft_plan_type()
      INTEGER                                       :: last_tick = -1
   END TYPE fft_scratch_type

   TYPE fft_scratch_pool_type
      TYPE(fft_scratch_type), POINTER       :: fft_scratch => NULL()
      TYPE(fft_scratch_pool_type), POINTER  :: fft_scratch_next => NULL()
   END TYPE fft_scratch_pool_type

   INTEGER, SAVE                              :: init_fft_pool = 0
   ! the clock for fft pool. Allows to identify the least recently used scratch
   INTEGER, SAVE                              :: tick_fft_pool = 0
   ! limit the number of scratch pools to fft_pool_scratch_limit.
   INTEGER, SAVE                              :: fft_pool_scratch_limit = 15
   TYPE(fft_scratch_pool_type), POINTER, SAVE :: fft_scratch_first
   ! END of types for the pool of scratch data needed in FFT routines

   PRIVATE
   PUBLIC :: init_fft, fft3d, finalize_fft
   PUBLIC :: fft_alloc, fft_dealloc
   PUBLIC :: init_fft_scratch_pool
   PUBLIC :: fft_radix_operations, fft_fw1d
   PUBLIC :: FWFFT, BWFFT
   PUBLIC :: FFT_RADIX_CLOSEST, FFT_RADIX_NEXT
   PUBLIC :: FFT_RADIX_NEXT_ODD
   PUBLIC :: fft_c3d_buffer_get, fft_c3d_buffer_put
   PUBLIC :: fft_copy_r2c, fft_copy_c2r
   PUBLIC :: fft_get_config, ray_pitch, ps_ray_align

   INTEGER, PARAMETER :: FWFFT = +1, BWFFT = -1
   INTEGER, PARAMETER :: FFT_RADIX_CLOSEST = 493, FFT_RADIX_NEXT = 494
   INTEGER, PARAMETER :: FFT_RADIX_ALLOWED = 495, FFT_RADIX_DISALLOWED = 496
   INTEGER, PARAMETER :: FFT_RADIX_NEXT_ODD = 497

   REAL(KIND=dp), PARAMETER :: ratio_sparse_alltoall = 0.5_dp

   ! FFTW3 x transforms of the plane distribution read and write their rows padded to a
   ! multiple of this many rays (64 bytes); the pad rows are zero. See ray_pitch.
   INTEGER, PARAMETER :: ps_ray_align = 4

   ! these saved variables are FFT globals
   INTEGER, SAVE :: fft_type = 0
   LOGICAL, SAVE :: alltoall_sgl = .FALSE.
   LOGICAL, SAVE :: use_fftsg_sizes = .TRUE.
   INTEGER, SAVE :: fft_plan_style = 1

   ! one cached complex buffer for the 3D input/output of parallel real <-> complex transfers
   COMPLEX(KIND=dp), DIMENSION(:), CONTIGUOUS, POINTER, SAVE :: c3d_buffer => NULL()
   LOGICAL, SAVE :: c3d_buffer_in_use = .FALSE.

   ! these are only needed for pw_gpu (-D__OFFLOAD)
   PUBLIC :: get_fft_scratch, release_fft_scratch
   PUBLIC :: cube_transpose_1, cube_transpose_2
   PUBLIC :: yz_to_x, x_to_yz, xz_to_yz, yz_to_xz
   PUBLIC :: fft_scratch_sizes, fft_scratch_type
   PUBLIC :: fft_type, fft_plan_style

   INTERFACE fft3d
      MODULE PROCEDURE fft3d_s, fft3d_ps, fft3d_pb
   END INTERFACE

   ! real <-> complex copies (direct MLIR BIND(C) kernels in pw_kernels_mlir.o)
   INTERFACE
      SUBROUTINE cp2k_real_to_complex_dp(n, src, dst) BIND(C, name="pw_r2c")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: n
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(IN)      :: src
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: dst
      END SUBROUTINE cp2k_real_to_complex_dp
      SUBROUTINE cp2k_complex_to_real_dp(n, src, dst) BIND(C, name="pw_c2r")
         IMPORT :: C_DOUBLE, C_DOUBLE_COMPLEX, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: n
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: src
         REAL(KIND=C_DOUBLE), DIMENSION(*), INTENT(INOUT)   :: dst
      END SUBROUTINE cp2k_complex_to_real_dp
      SUBROUTINE cp2k_rays_to_yz_tile_dp(len, yz_lin, rr_seg, tb_plane, strictly_increasing) &
         BIND(C, name="cp2k_rays_to_yz_tile_dp")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: len
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: yz_lin
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: rr_seg
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: tb_plane
         INTEGER(KIND=C_INT), VALUE                         :: strictly_increasing
      END SUBROUTINE cp2k_rays_to_yz_tile_dp
      SUBROUTINE cp2k_yz_to_rays_tile_dp(len, yz_lin, tb_plane, rr_seg, strictly_increasing) &
         BIND(C, name="cp2k_yz_to_rays_tile_dp")
         IMPORT :: C_DOUBLE_COMPLEX, C_INT, C_INT64_T
         INTEGER(KIND=C_INT64_T), VALUE                     :: len
         INTEGER(KIND=C_INT), DIMENSION(*), INTENT(IN)      :: yz_lin
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(IN)                                      :: tb_plane
         COMPLEX(KIND=C_DOUBLE_COMPLEX), DIMENSION(*), &
            INTENT(INOUT)                                   :: rr_seg
         INTEGER(KIND=C_INT), VALUE                         :: strictly_increasing
      END SUBROUTINE cp2k_yz_to_rays_tile_dp
      SUBROUTINE cp2k_mlir_pw_finalize() BIND(C, name="cp2k_mlir_pw_finalize")
      END SUBROUTINE cp2k_mlir_pw_finalize
   END INTERFACE

! **************************************************************************************************

CONTAINS

! **************************************************************************************************
!> \brief ...
!> \param fftlib ...
!> \param alltoall ...
!> \param fftsg_sizes ...
!> \param pool_limit ...
!> \param wisdom_file ...
!> \param plan_style ...
!> \author JGH
! **************************************************************************************************
   SUBROUTINE init_fft(fftlib, alltoall, fftsg_sizes, pool_limit, wisdom_file, &
                       plan_style)

      CHARACTER(LEN=*), INTENT(IN)                       :: fftlib
      LOGICAL, INTENT(IN)                                :: alltoall, fftsg_sizes
      INTEGER, INTENT(IN)                                :: pool_limit
      CHARACTER(LEN=*), INTENT(IN)                       :: wisdom_file
      INTEGER, INTENT(IN)                                :: plan_style

      use_fftsg_sizes = fftsg_sizes
      alltoall_sgl = alltoall
      fft_pool_scratch_limit = pool_limit
      fft_type = fft_library(fftlib)
      fft_plan_style = plan_style

      IF (fft_type <= 0) CPABORT("Unknown FFT library: "//TRIM(fftlib))

      CALL fft_do_init(fft_type, wisdom_file)

      ! setup the FFT scratch pool, if one is associated, clear first
      CALL init_fft_scratch_pool() ! CALLs release_fft_scratch_pool()

   END SUBROUTINE init_fft

! **************************************************************************************************
!> \brief Read-only getter for global FFT configuration flags.
!> \param ftype active FFT library id (3 = FFTW3)
!> \param a2a_sgl whether single-precision MPI alltoall is enabled
!> \param pstyle active FFTW plan style (1..4)
! **************************************************************************************************
   SUBROUTINE fft_get_config(ftype, a2a_sgl, pstyle)
      INTEGER, INTENT(OUT), OPTIONAL                     :: ftype
      LOGICAL, INTENT(OUT), OPTIONAL                     :: a2a_sgl
      INTEGER, INTENT(OUT), OPTIONAL                     :: pstyle

      IF (PRESENT(ftype)) ftype = fft_type
      IF (PRESENT(a2a_sgl)) a2a_sgl = alltoall_sgl
      IF (PRESENT(pstyle)) pstyle = fft_plan_style
   END SUBROUTINE fft_get_config

! **************************************************************************************************
!> \brief does whatever is needed to finalize the current fft setup
!> \param para_env ...
!> \param wisdom_file ...
!> \par History
!>      10.2007 created [Joost VandeVondele]
! **************************************************************************************************
   SUBROUTINE finalize_fft(para_env, wisdom_file)
      CLASS(mp_comm_type)                    :: para_env
      CHARACTER(LEN=*), INTENT(IN)           :: wisdom_file

! release the FFT scratch pool

      CALL release_fft_scratch_pool()

      CPASSERT(.NOT. c3d_buffer_in_use)
      IF (ASSOCIATED(c3d_buffer)) DEALLOCATE (c3d_buffer)

      ! merge FFTW3 wisdom across ranks onto the export rank before writing
      IF (fft_type == 3 .AND. para_env%num_pe > 1) THEN
         CALL merge_fftw3_wisdom(para_env, wisdom_file)
      END IF

      ! finalize fft libs

      CALL fft_do_cleanup(fft_type, wisdom_file, para_env%is_source())

   END SUBROUTINE finalize_fft

! **************************************************************************************************
!> \brief Gather FFTW3 wisdom strings from all ranks onto the export rank and merge them into its
!>        in-memory FFTW3 wisdom before fftw3_do_cleanup writes the wisdom file.
!> \param para_env MPI communicator whose source rank exports wisdom_file
!> \param wisdom_file path to wisdom file
! **************************************************************************************************
   SUBROUTINE merge_fftw3_wisdom(para_env, wisdom_file)
      CLASS(mp_comm_type), INTENT(IN)                    :: para_env
      CHARACTER(LEN=*), INTENT(IN)                       :: wisdom_file

      CHARACTER(LEN=1, KIND=C_CHAR), ALLOCATABLE, &
         DIMENSION(:)                                    :: local_wisdom, remote_wisdom
      INTEGER                                            :: i, ib, irank, iw, nfailed
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: displs, rcounts
      INTEGER(KIND=int_4)                                :: my_nbytes, my_nwords, rbytes
      INTEGER(KIND=int_4), ALLOCATABLE, DIMENSION(:)     :: all_nbytes, recvbuf, sendbuf
      INTEGER(KIND=int_8)                                :: alloc_len, max_words, rwords, &
                                                            total_words
      LOGICAL                                            :: do_export, do_gather, import_ok, &
                                                            overflow

      do_export = .FALSE.
      IF (para_env%is_source()) THEN
         do_export = fftw3_can_export_wisdom(wisdom_file)
      END IF
      CALL para_env%bcast(do_export)
      IF (.NOT. do_export) RETURN

      IF (.NOT. para_env%is_source()) THEN
         CALL fftw3_export_wisdom_to_string(local_wisdom)
         my_nbytes = INT(SIZE(local_wisdom), KIND=int_4)
      ELSE
         my_nbytes = 0_int_4
      END IF
      my_nwords = INT((INT(my_nbytes, KIND=int_8) + 3_int_8)/4_int_8, KIND=int_4)

      IF (para_env%is_source()) THEN
         ALLOCATE (all_nbytes(para_env%num_pe))
      ELSE
         ALLOCATE (all_nbytes(1))
      END IF
      CALL para_env%gather(my_nbytes, all_nbytes)

      do_gather = .FALSE.
      total_words = 0_int_8
      IF (para_env%is_source()) THEN
         ALLOCATE (rcounts(para_env%num_pe), displs(para_env%num_pe))
         max_words = MIN(INT(HUGE(0), KIND=int_8), INT(HUGE(0_int_4), KIND=int_8))
         overflow = .FALSE.
         DO irank = 1, para_env%num_pe
            rbytes = all_nbytes(irank)
            IF (rbytes > 0_int_4) THEN
               IF (INT(rbytes, KIND=int_8) >= INT(HUGE(0), KIND=int_8)) THEN
                  overflow = .TRUE.
                  EXIT
               END IF
               rwords = (INT(rbytes, KIND=int_8) + 3_int_8)/4_int_8
               IF (total_words > max_words - rwords) THEN
                  overflow = .TRUE.
                  EXIT
               END IF
               rcounts(irank) = INT(rwords)
               displs(irank) = INT(total_words)
               total_words = total_words + rwords
            ELSE
               rcounts(irank) = 0
               displs(irank) = INT(total_words)
            END IF
         END DO
         IF (overflow) THEN
            CALL cp_warn(__LOCATION__, &
                         "Total multi-rank FFTW3 wisdom size exceeds 32-bit MPI gatherv limit; "// &
                         "skipping multi-rank wisdom merge.")
         ELSE IF (total_words > 0_int_8) THEN
            do_gather = .TRUE.
         END IF
      ELSE
         ALLOCATE (rcounts(1), displs(1))
      END IF

      CALL para_env%bcast(do_gather)
      IF (.NOT. do_gather) RETURN

      ALLOCATE (sendbuf(my_nwords))
      IF (my_nbytes > 0_int_4) THEN
         sendbuf(:) = 0_int_4
         DO i = 1, my_nbytes
            iw = (i - 1)/4 + 1
            ib = MOD(i - 1, 4)*8
            CALL MVBITS(INT(ICHAR(local_wisdom(i)), KIND=int_4), 0, 8, sendbuf(iw), ib)
         END DO
      END IF
      IF (ALLOCATED(local_wisdom)) DEALLOCATE (local_wisdom)

      IF (para_env%is_source()) THEN
         ALLOCATE (recvbuf(INT(total_words)))
      ELSE
         ALLOCATE (recvbuf(1))
      END IF

      CALL para_env%gatherv(sendbuf, recvbuf, rcounts, displs)
      DEALLOCATE (sendbuf)

      IF (para_env%is_source()) THEN
         nfailed = 0
         DO irank = 1, para_env%num_pe
            rbytes = all_nbytes(irank)
            IF (irank - 1 == para_env%source .OR. rbytes <= 0_int_4) CYCLE
            alloc_len = INT(rbytes, KIND=int_8) + 1_int_8
            CPASSERT(alloc_len > 1_int_8 .AND. alloc_len <= INT(HUGE(0), KIND=int_8))
            ALLOCATE (remote_wisdom(alloc_len))
            DO i = 1, rbytes
               iw = displs(irank) + (i - 1)/4 + 1
               ib = MOD(i - 1, 4)*8
               remote_wisdom(i) = CHAR(IBITS(recvbuf(iw), ib, 8), KIND=C_CHAR)
            END DO
            remote_wisdom(alloc_len) = C_NULL_CHAR
            CALL fftw3_import_wisdom_from_string(remote_wisdom, import_ok)
            IF (.NOT. import_ok) nfailed = nfailed + 1
            DEALLOCATE (remote_wisdom)
         END DO
         IF (nfailed > 0) THEN
            CALL cp_warn(__LOCATION__, &
                         "Failed to import FFTW3 wisdom from one or more MPI ranks during wisdom merge.")
         END IF
      END IF
   END SUBROUTINE merge_fftw3_wisdom

! **************************************************************************************************
!> \brief Get a complex array of shape nloc, viewing the cached buffer if it is free.
!> \param nloc shape of the array
!> \param c3d the array
!> \param leased whether c3d views the cached buffer; pass it to fft_c3d_buffer_put
!> \note The buffer is grown to the largest size requested and kept until finalize_fft.
!>       Nested or threaded requests and empty arrays get a separate allocation.
! **************************************************************************************************
   SUBROUTINE fft_c3d_buffer_get(nloc, c3d, leased)
      INTEGER, DIMENSION(3), INTENT(IN)                  :: nloc
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: c3d
      LOGICAL, INTENT(OUT)                               :: leased

      INTEGER(KIND=int_8)                                :: ntot

      ntot = PRODUCT(INT(MAX(nloc, 0), KIND=int_8))
      leased = ntot > 0 .AND. .NOT. c3d_buffer_in_use
!$    IF (omp_in_parallel()) leased = .FALSE.
      IF (.NOT. leased) THEN
         ALLOCATE (c3d(nloc(1), nloc(2), nloc(3)))
         RETURN
      END IF
      IF (ASSOCIATED(c3d_buffer)) THEN
         IF (SIZE(c3d_buffer, KIND=int_8) < ntot) DEALLOCATE (c3d_buffer)
      END IF
      IF (.NOT. ASSOCIATED(c3d_buffer)) ALLOCATE (c3d_buffer(ntot))
      c3d_buffer_in_use = .TRUE.
      c3d(1:nloc(1), 1:nloc(2), 1:nloc(3)) => c3d_buffer(1:ntot)
   END SUBROUTINE fft_c3d_buffer_get

! **************************************************************************************************
!> \brief Return an array obtained from fft_c3d_buffer_get.
!> \param c3d the array, nullified on return
!> \param leased the value returned by fft_c3d_buffer_get
! **************************************************************************************************
   SUBROUTINE fft_c3d_buffer_put(c3d, leased)
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: c3d
      LOGICAL, INTENT(IN)                                :: leased

      IF (leased) THEN
         CPASSERT(c3d_buffer_in_use)
         c3d_buffer_in_use = .FALSE.
         NULLIFY (c3d)
      ELSE
         DEALLOCATE (c3d)
      END IF
   END SUBROUTINE fft_c3d_buffer_put

! **************************************************************************************************
!> \brief c(i) = CMPLX(r(i), 0.0_dp) for i = 1..n, threaded over contiguous chunks.
!> \param n number of elements
!> \param r real input
!> \param c complex output
! **************************************************************************************************
   SUBROUTINE fft_copy_r2c(n, r, c)
      INTEGER(KIND=int_8), INTENT(IN)                    :: n
      REAL(KIND=dp), DIMENSION(*), INTENT(IN)            :: r
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(INOUT)      :: c

      INTEGER(KIND=int_8), PARAMETER                     :: max_chunk = 268435456_int_8
      INTEGER                                            :: it, nt
      INTEGER(KIND=int_8)                                :: i0, i1, pos, seg

      IF (n <= 0) RETURN
      nt = 1
!$    IF (n >= 4096_int_8) THEN
!$       IF (.NOT. omp_in_parallel()) nt = omp_get_max_threads()
!$    END IF
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(n, nt, r, c) PRIVATE(i0, i1, pos, seg) NUM_THREADS(nt) IF(nt > 1)
      DO it = 0, nt - 1
         i0 = (n*it)/nt + 1
         i1 = (n*(it + 1))/nt
         pos = i0
         DO WHILE (pos <= i1)
            seg = MIN(max_chunk, i1 - pos + 1_int_8)
            CALL cp2k_real_to_complex_dp(seg, r(pos), c(pos))
            pos = pos + seg
         END DO
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE fft_copy_r2c

! **************************************************************************************************
!> \brief r(i) = REAL(c(i)) for i = 1..n, threaded over contiguous chunks.
!> \param n number of elements
!> \param c complex input
!> \param r real output
! **************************************************************************************************
   SUBROUTINE fft_copy_c2r(n, c, r)
      INTEGER(KIND=int_8), INTENT(IN)                    :: n
      COMPLEX(KIND=dp), DIMENSION(*), INTENT(IN)         :: c
      REAL(KIND=dp), DIMENSION(*), INTENT(INOUT)         :: r

      INTEGER(KIND=int_8), PARAMETER                     :: max_chunk = 268435456_int_8
      INTEGER                                            :: it, nt
      INTEGER(KIND=int_8)                                :: i0, i1, pos, seg

      IF (n <= 0) RETURN
      nt = 1
!$    IF (n >= 4096_int_8) THEN
!$       IF (.NOT. omp_in_parallel()) nt = omp_get_max_threads()
!$    END IF
!$OMP PARALLEL DO DEFAULT(NONE) SHARED(n, nt, r, c) PRIVATE(i0, i1, pos, seg) NUM_THREADS(nt) IF(nt > 1)
      DO it = 0, nt - 1
         i0 = (n*it)/nt + 1
         i1 = (n*(it + 1))/nt
         pos = i0
         DO WHILE (pos <= i1)
            seg = MIN(max_chunk, i1 - pos + 1_int_8)
            CALL cp2k_complex_to_real_dp(seg, c(pos), r(pos))
            pos = pos + seg
         END DO
      END DO
!$OMP END PARALLEL DO
   END SUBROUTINE fft_copy_c2r

! **************************************************************************************************
!> \brief Determine the allowed lengths of FFT's   '''
!> \param radix_in ...
!> \param radix_out ...
!> \param operation ...
!> \par History
!>      new library structure (JGH)
!> \author Ari Seitsonen
! **************************************************************************************************
   SUBROUTINE fft_radix_operations(radix_in, radix_out, operation)

      INTEGER, INTENT(IN)                                :: radix_in
      INTEGER, INTENT(OUT)                               :: radix_out
      INTEGER, INTENT(IN)                                :: operation

      INTEGER, PARAMETER                                 :: fft_type_sg = 1

      INTEGER                                            :: i, iloc, ldata
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: DATA

      ldata = 1024
      ALLOCATE (DATA(ldata))
      DATA = -1

      ! if the user wants to use fftsg sizes go for it
      IF (use_fftsg_sizes) THEN
         CALL fft_get_lengths(fft_type_sg, DATA, ldata)
      ELSE
         CALL fft_get_lengths(fft_type, DATA, ldata)
      END IF

      iloc = 0
      DO i = 1, ldata
         IF (DATA(i) == radix_in) THEN
            iloc = i
            EXIT
         ELSE
            IF (OPERATION == FFT_RADIX_ALLOWED) THEN
               CYCLE
            ELSE IF (DATA(i) > radix_in) THEN
               iloc = i
               EXIT
            END IF
         END IF
      END DO

      IF (iloc == 0) THEN
         CPABORT("Index to radix array not found.")
      END IF

      IF (OPERATION == FFT_RADIX_ALLOWED) THEN
         IF (DATA(iloc) == radix_in) THEN
            radix_out = FFT_RADIX_ALLOWED
         ELSE
            radix_out = FFT_RADIX_DISALLOWED
         END IF

      ELSE IF (OPERATION == FFT_RADIX_CLOSEST) THEN
         IF (DATA(iloc) == radix_in) THEN
            radix_out = DATA(iloc)
         ELSE
            IF (ABS(DATA(iloc - 1) - radix_in) <= &
                ABS(DATA(iloc) - radix_in)) THEN
               radix_out = DATA(iloc - 1)
            ELSE
               radix_out = DATA(iloc)
            END IF
         END IF

      ELSE IF (OPERATION == FFT_RADIX_NEXT) THEN
         radix_out = DATA(iloc)

      ELSE IF (OPERATION == FFT_RADIX_NEXT_ODD) THEN
         DO i = iloc, ldata
            IF (MOD(DATA(i), 2) == 1) THEN
               radix_out = DATA(i)
               EXIT
            END IF
         END DO
         IF (MOD(radix_out, 2) == 0) THEN
            CPABORT("No odd radix found.")
         END IF

      ELSE
         CPABORT("Disallowed radix operation.")
      END IF

      DEALLOCATE (DATA)

   END SUBROUTINE fft_radix_operations

! **************************************************************************************************
!> \brief Performs m 1-D forward FFT-s of size n.
!> \param n      size of the FFT
!> \param m      number of FFT-s
!> \param trans  shape of input and output arrays: [n x m] if it is FALSE, [m x n] if it is TRUE
!> \param zin    input array
!> \param zout   output array
!> \param scale  scaling factor
!> \param stat   status of the operation, non-zero code indicates an error
! **************************************************************************************************
   SUBROUTINE fft_fw1d(n, m, trans, zin, zout, scale, stat)
      INTEGER, INTENT(in)                                :: n, m
      LOGICAL, INTENT(in)                                :: trans
      COMPLEX(kind=dp), DIMENSION(*), INTENT(inout)      :: zin, zout
      REAL(kind=dp), INTENT(in)                          :: scale
      INTEGER, INTENT(out)                               :: stat

      CHARACTER(len=*), PARAMETER                        :: routineN = 'fft_fw1d'

      INTEGER                                            :: handle
      TYPE(fft_plan_type)                                :: fft_plan

      CALL timeset(routineN, handle)

      IF (fft_type == 3) THEN
         CALL fft_create_plan_1dm(fft_plan, fft_type, FWFFT, trans, n, m, zin, zout, fft_plan_style)
         CALL fft_1dm(fft_plan, zin, zout, scale, stat)
         CALL fft_destroy_plan(fft_plan)
      ELSE
         CALL cp_warn(__LOCATION__, &
                      "FFT library in use cannot handle transformation of an arbitrary length.")
         stat = 1
      END IF

      CALL timestop(handle)
   END SUBROUTINE fft_fw1d

! **************************************************************************************************
!> \brief Calls the 3D-FFT function from the initialized library
!> \param fsign ...
!> \param n ...
!> \param zin ...
!> \param zout ...
!> \param status ...
!> \param debug ...
!> \par History
!>      none
!> \author JGH
! **************************************************************************************************
   SUBROUTINE fft3d_s(fsign, n, zin, zout, status, debug)

      INTEGER, INTENT(IN)                                :: fsign
      INTEGER, DIMENSION(:), INTENT(INOUT)               :: n
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: zin
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT), OPTIONAL, TARGET                 :: zout
      INTEGER, INTENT(OUT), OPTIONAL                     :: status
      LOGICAL, INTENT(IN), OPTIONAL                      :: debug

      CHARACTER(len=*), PARAMETER                        :: routineN = 'fft3d_s'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: zoptr
      COMPLEX(KIND=dp), DIMENSION(1, 1, 1), TARGET       :: zdum
      INTEGER                                            :: handle, ld(3), lo(3), output_unit, sign, &
                                                            stat
      LOGICAL                                            :: fft_in_place, test
      REAL(KIND=dp)                                      :: in_sum, norm, out_sum
      TYPE(fft_scratch_type), POINTER                    :: fft_scratch

      CALL timeset(routineN, handle)
      output_unit = cp_logger_get_default_io_unit()

      IF (fsign == FWFFT) THEN
         norm = 1.0_dp/REAL(PRODUCT(n), KIND=dp)
      ELSE IF (fsign == BWFFT) THEN
         norm = 1.0_dp
      ELSE
         CPABORT("Unknown FFT direction!")
      END IF

      IF (PRESENT(debug)) THEN
         test = debug
      ELSE
         test = .FALSE.
      END IF

      IF (PRESENT(zout)) THEN
         fft_in_place = .FALSE.
      ELSE
         fft_in_place = .TRUE.
      END IF

      IF (test) THEN
         in_sum = SUM(ABS(zin))
      END IF

      ld(1) = SIZE(zin, 1)
      ld(2) = SIZE(zin, 2)
      ld(3) = SIZE(zin, 3)

      IF (n(1) /= ld(1) .OR. n(2) /= ld(2) .OR. n(3) /= ld(3)) THEN
         CPABORT("Size and dimension (zin) have to be the same.")
      END IF

      sign = fsign
      CALL get_fft_scratch(fft_scratch, tf_type=400, n=n)

      IF (fft_in_place) THEN
         zoptr => zdum
         IF (fsign == FWFFT) THEN
            CALL fft_3d(fft_scratch%fft_plan(1), norm, zin, zoptr, stat)
         ELSE
            CALL fft_3d(fft_scratch%fft_plan(2), norm, zin, zoptr, stat)
         END IF
      ELSE
         IF (fsign == FWFFT) THEN
            CALL fft_3d(fft_scratch%fft_plan(3), norm, zin, zout, stat)
         ELSE
            CALL fft_3d(fft_scratch%fft_plan(4), norm, zin, zout, stat)
         END IF
      END IF

      CALL release_fft_scratch(fft_scratch)

      IF (PRESENT(zout)) THEN
         lo(1) = SIZE(zout, 1)
         lo(2) = SIZE(zout, 2)
         lo(3) = SIZE(zout, 3)
         IF (n(1) /= lo(1) .OR. n(2) /= lo(2) .OR. n(3) /= lo(3)) THEN
            CPABORT("Size and dimension (zout) have to be the same.")
         END IF
      END IF

      IF (PRESENT(status)) THEN
         status = stat
      END IF

      IF (test .AND. output_unit > 0) THEN
         IF (PRESENT(zout)) THEN
            out_sum = SUM(ABS(zout))
            WRITE (output_unit, '(A)') "  Out of place 3D FFT (local)  : fft3d_s"
            WRITE (output_unit, '(A,T60,3I7)') "     Transform lengths ", n
            WRITE (output_unit, '(A,T60,3I7)') "     Input array dimensions ", ld
            WRITE (output_unit, '(A,T60,3I7)') "     Output array dimensions ", lo
            WRITE (output_unit, '(A,T61,E20.14)') "     Sum of input data ", in_sum
            WRITE (output_unit, '(A,T61,E20.14)') "     Sum of output data ", out_sum
         ELSE
            out_sum = SUM(ABS(zin))
            WRITE (output_unit, '(A)') "  In place 3D FFT (local)  : fft3d_s"
            WRITE (output_unit, '(A,T60,3I7)') "     Transform lengths ", n
            WRITE (output_unit, '(A,T60,3I7)') "     Input/output array dimensions ", ld
            WRITE (output_unit, '(A,T61,E20.14)') "     Sum of input data ", in_sum
            WRITE (output_unit, '(A,T61,E20.14)') "     Sum of output data ", out_sum
         END IF
      END IF

      CALL timestop(handle)

   END SUBROUTINE fft3d_s

! **************************************************************************************************
!> \brief ...
!> \param fsign ...
!> \param n ...
!> \param cin ...
!> \param gin ...
!> \param rs_group ...
!> \param yzp ...
!> \param nyzray ...
!> \param bo ...
!> \param status ...
!> \param debug ...
!> \param yz_lin optional linear yz offsets of the rays (iy + n(2)*(iz - 1)), same layout as yzp
!> \param yz_tile optional first ray of each yz-plane tile per rank (with yz_lin)
!> \param r3d real-space data as real array, instead of cin
!> \param scale_out if present, a forward transform may leave the normalization to the caller:
!>        gin then has to be multiplied by scale_out (1 if already normalized)
! **************************************************************************************************
   SUBROUTINE fft3d_ps(fsign, n, cin, gin, rs_group, yzp, nyzray, &
                       bo, status, debug, yz_lin, yz_tile, r3d, scale_out)

      INTEGER, INTENT(IN)                                :: fsign
      INTEGER, DIMENSION(:), INTENT(IN)                  :: n
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT), OPTIONAL, TARGET                 :: cin
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(INOUT)                                   :: gin
      TYPE(mp_cart_type), INTENT(IN)                     :: rs_group
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), &
         INTENT(IN)                                      :: yzp
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)     :: nyzray
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:, :), &
         INTENT(IN)                                      :: bo
      INTEGER, INTENT(OUT), OPTIONAL                     :: status
      LOGICAL, INTENT(IN), OPTIONAL                      :: debug
      INTEGER, CONTIGUOUS, DIMENSION(:, 0:), &
         INTENT(IN), OPTIONAL                            :: yz_lin, yz_tile
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT), OPTIONAL                         :: r3d
      REAL(KIND=dp), INTENT(OUT), OPTIONAL               :: scale_out

      CHARACTER(len=*), PARAMETER                        :: routineN = 'fft3d_ps'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: pbuf, qbuf, rbuf, sbuf
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         POINTER                                         :: c3d, tbuf
      INTEGER :: g_pos, handle, lg, lmax, mcx2, mcz1, mcz2, mg, mmax, mx1, mx2, my1, mz2, n1, n2, &
         nmax, numtask, nx, ny, nz, output_unit, pitch, r_dim(2), r_pos(2), rp, sign, stat
      INTEGER(KIND=int_8)                                :: lmax_8
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: p2p
      LOGICAL                                            :: c3d_leased, test, use_r3d_tbuf, &
                                                            use_yz_lin
      REAL(KIND=dp)                                      :: norm, norm_x, sum_data
      TYPE(fft_scratch_sizes)                            :: fft_scratch_size
      TYPE(fft_scratch_type), POINTER                    :: fft_scratch

      CALL timeset(routineN, handle)
      output_unit = cp_logger_get_default_io_unit()

      IF (PRESENT(debug)) THEN
         test = debug
      ELSE
         test = .FALSE.
      END IF

      g_pos = rs_group%mepos
      numtask = rs_group%num_pe
      r_dim = rs_group%num_pe_cart
      r_pos = rs_group%mepos_cart

      IF (fsign == FWFFT) THEN
         norm = 1.0_dp/REAL(PRODUCT(INT(n, KIND=int_8)), KIND=dp)
      ELSE IF (fsign == BWFFT) THEN
         norm = 1.0_dp
      ELSE
         CPABORT("Unknown FFT direction!")
      END IF

      sign = fsign

      lg = SIZE(gin, 1)
      mg = SIZE(gin, 2)

      ! The real-space data is either the complex cin, or the real r3d. For the plane
      ! distribution r3d is staged through tbuf, which has the layout of cin as seen by
      ! fft_plan(1) and fft_plan(6); otherwise through a complex copy of r3d.
      c3d_leased = .FALSE.
      use_r3d_tbuf = .FALSE.
      NULLIFY (c3d)
      IF (PRESENT(cin)) THEN
         CPASSERT(.NOT. PRESENT(r3d))
         c3d => cin
         nx = SIZE(cin, 1)
         ny = SIZE(cin, 2)
         nz = SIZE(cin, 3)
      ELSE
         CPASSERT(PRESENT(r3d))
         nx = SIZE(r3d, 1)
         ny = SIZE(r3d, 2)
         nz = SIZE(r3d, 3)
         use_r3d_tbuf = r_dim(2) == 1 .AND. .NOT. test .AND. .NOT. alltoall_sgl .AND. mg > 0 .AND. &
                        SIZE(r3d, KIND=int_8) > 0
         IF (.NOT. use_r3d_tbuf) THEN
            CALL fft_c3d_buffer_get([nx, ny, nz], c3d, c3d_leased)
            IF (fsign == FWFFT) CALL fft_copy_r2c(SIZE(r3d, KIND=int_8), r3d, c3d)
         END IF
      END IF
      IF (PRESENT(scale_out)) scale_out = 1.0_dp

      ! yz_lin offsets assume the (n(2), n(3)) yz plane that tbuf spans.
      use_yz_lin = .FALSE.
      IF (PRESENT(yz_lin)) use_yz_lin = (ny == n(2) .AND. nz == n(3))

      IF (mg == 0) THEN
         mmax = 1
      ELSE
         mmax = mg
      END IF
      lmax_8 = MAX(INT(lg, KIND=int_8), &
                   (INT(nx, KIND=int_8)*INT(ny, KIND=int_8)*INT(nz, KIND=int_8))/INT(mmax, KIND=int_8) + 1_int_8)
      CPASSERT(lmax_8 <= INT(HUGE(0), KIND=int_8))
      lmax = INT(lmax_8)

      ALLOCATE (p2p(0:numtask - 1))

      CALL rs_group%rank_compare(rs_group, p2p)

      rp = p2p(g_pos)
      mx1 = bo(2, 1, rp, 1) - bo(1, 1, rp, 1) + 1
      my1 = bo(2, 2, rp, 1) - bo(1, 2, rp, 1) + 1
      mx2 = bo(2, 1, rp, 2) - bo(1, 1, rp, 2) + 1
      mz2 = bo(2, 3, rp, 2) - bo(1, 3, rp, 2) + 1

      n1 = MAXVAL(bo(2, 1, :, 1) - bo(1, 1, :, 1) + 1)
      n2 = MAXVAL(bo(2, 2, :, 1) - bo(1, 2, :, 1) + 1)
      nmax = MAX((2*n2)/numtask, 2)*mx2*mz2
      nmax = MAX(nmax, n1*MAXVAL(nyzray))
      n1 = MAXVAL(bo(2, 1, :, 2))
      n2 = MAXVAL(bo(2, 3, :, 2))

      fft_scratch_size%nx = nx
      fft_scratch_size%ny = ny
      fft_scratch_size%nz = nz
      fft_scratch_size%lmax = lmax
      fft_scratch_size%mmax = mmax
      fft_scratch_size%mx1 = mx1
      fft_scratch_size%mx2 = mx2
      fft_scratch_size%my1 = my1
      fft_scratch_size%mz2 = mz2
      fft_scratch_size%lg = lg
      fft_scratch_size%mg = mg
      fft_scratch_size%nbx = n1
      fft_scratch_size%nbz = n2
      mcz1 = MAXVAL(bo(2, 3, :, 1) - bo(1, 3, :, 1) + 1)
      mcx2 = MAXVAL(bo(2, 1, :, 2) - bo(1, 1, :, 2) + 1)
      mcz2 = MAXVAL(bo(2, 3, :, 2) - bo(1, 3, :, 2) + 1)
      fft_scratch_size%mcz1 = mcz1
      fft_scratch_size%mcx2 = mcx2
      fft_scratch_size%mcz2 = mcz2
      fft_scratch_size%nmax = nmax
      fft_scratch_size%nmray = MAXVAL(nyzray)
      fft_scratch_size%nyzray = nyzray(g_pos)
      fft_scratch_size%rs_group = rs_group
      fft_scratch_size%g_pos = g_pos
      fft_scratch_size%r_pos = r_pos
      fft_scratch_size%r_dim = r_dim
      fft_scratch_size%numtask = numtask

      IF (test) THEN
         IF (g_pos == 0 .AND. output_unit > 0) THEN
            WRITE (output_unit, '(A)') "  Parallel 3D FFT : fft3d_ps"
            WRITE (output_unit, '(A,T60,3I7)') "     Transform lengths ", n
            WRITE (output_unit, '(A,T67,2I7)') "     Array dimensions (gin) ", lg, mg
            WRITE (output_unit, '(A,T60,3I7)') "     Array dimensions (c3d) ", nx, ny, nz
         END IF
      END IF

      IF (r_dim(2) > 1) THEN

         !
         ! real space is distributed over x and y coordinate
         ! we have two stages of communication
         !

         IF (r_dim(1) == 1) THEN
            CPABORT("This processor distribution is not supported.")
         END IF
         CALL get_fft_scratch(fft_scratch, tf_type=300, n=n, fft_sizes=fft_scratch_size)

         IF (sign == FWFFT) THEN
            ! c3d -> gin

            IF (test) THEN
               sum_data = ABS(SUM(c3d))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A)') "  Two step communication algorithm "
                  WRITE (output_unit, '(A,T60,3I7)') "     Transform Z ", n(3), mx1*my1
                  WRITE (output_unit, '(A,T60,3I7)') "     Transform Y ", n(2), mx2*mz2
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform X ", n(1), nyzray(g_pos)
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(1) ", sum_data
               END IF
            END IF

            pbuf => fft_scratch%p1buf
            qbuf => fft_scratch%p2buf

            ! FFT along z
            CALL fft_1dm(fft_scratch%fft_plan(1), c3d, qbuf, norm, stat)

            rbuf => fft_scratch%p3buf

            IF (test) THEN
               sum_data = ABS(SUM(qbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(2) T", sum_data
               END IF
            END IF

            ! Exchange data ( transpose of matrix )
            CALL cube_transpose_2(qbuf, bo(:, :, :, 1), bo(:, :, :, 2), rbuf, fft_scratch)

            IF (test) THEN
               sum_data = ABS(SUM(rbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(3) T", sum_data
               END IF
            END IF

            pbuf => fft_scratch%p4buf

            ! FFT along y
            CALL fft_1dm(fft_scratch%fft_plan(2), rbuf, pbuf, 1.0_dp, stat)

            qbuf => fft_scratch%p5buf

            IF (test) THEN
               sum_data = ABS(SUM(pbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(4) TS", sum_data
               END IF
            END IF

            ! Exchange data ( transpose of matrix ) and sort
            CALL xz_to_yz(pbuf, rs_group, r_dim, g_pos, p2p, yzp, nyzray, &
                          bo(:, :, :, 2), qbuf, fft_scratch)

            IF (test) THEN
               sum_data = ABS(SUM(qbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(5) TS", sum_data
               END IF
            END IF

            ! FFT along x
            CALL fft_1dm(fft_scratch%fft_plan(3), qbuf, gin, 1.0_dp, stat)

            IF (test) THEN
               sum_data = ABS(SUM(gin))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(6) ", sum_data
               END IF
            END IF

         ELSE IF (sign == BWFFT) THEN
            ! gin -> c3d

            IF (test) THEN
               sum_data = ABS(SUM(gin))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A)') "  Two step communication algorithm "
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform X ", n(1), nyzray(g_pos)
                  WRITE (output_unit, '(A,T60,3I7)') "     Transform Y ", n(2), mx2*mz2
                  WRITE (output_unit, '(A,T60,3I7)') "     Transform Z ", n(3), mx1*my1
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(1) ", sum_data
               END IF
            END IF

            pbuf => fft_scratch%p7buf

            ! FFT along x
            CALL fft_1dm(fft_scratch%fft_plan(4), gin, pbuf, norm, stat)

            qbuf => fft_scratch%p4buf

            IF (test) THEN
               sum_data = ABS(SUM(pbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(2) TS", sum_data
               END IF
            END IF

            ! Exchange data ( transpose of matrix ) and sort
            CALL yz_to_xz(pbuf, rs_group, r_dim, g_pos, p2p, yzp, nyzray, &
                          bo(:, :, :, 2), qbuf, fft_scratch)

            IF (test) THEN
               sum_data = ABS(SUM(qbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(3) TS", sum_data
               END IF
            END IF

            rbuf => fft_scratch%p3buf

            ! FFT along y
            CALL fft_1dm(fft_scratch%fft_plan(5), qbuf, rbuf, 1.0_dp, stat)

            pbuf => fft_scratch%p2buf

            IF (test) THEN
               sum_data = ABS(SUM(rbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(4) T", sum_data
               END IF
            END IF

            ! Exchange data ( transpose of matrix )
            CALL cube_transpose_1(rbuf, bo(:, :, :, 2), bo(:, :, :, 1), pbuf, fft_scratch)

            IF (test) THEN
               sum_data = ABS(SUM(pbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(5) T", sum_data
               END IF
            END IF

            qbuf => fft_scratch%p1buf

            ! FFT along z
            CALL fft_1dm(fft_scratch%fft_plan(6), pbuf, c3d, 1.0_dp, stat)

            IF (test) THEN
               sum_data = ABS(SUM(c3d))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(6) ", sum_data
               END IF
            END IF

         ELSE

            CPABORT("Illegal fsign parameter.")

         END IF

         CALL release_fft_scratch(fft_scratch)

      ELSE

         !
         ! real space is only distributed over x coordinate
         ! we have one stage of communication, after the transform of
         ! direction x
         !

         ! The x transforms of FFTW3 work on rows padded to ps_ray_align: sbuf(pitch, n(1)).
#if !(defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW))
         IF (fft_type == 3 .AND. .NOT. test .AND. .NOT. alltoall_sgl) fft_scratch_size%ray_align = ps_ray_align
#endif
         pitch = ray_pitch(nyzray(g_pos), fft_scratch_size%ray_align)

         CALL get_fft_scratch(fft_scratch, tf_type=200, n=n, fft_sizes=fft_scratch_size)

         sbuf => fft_scratch%r1buf
         tbuf => fft_scratch%tbuf

         ! Zero fills are only needed where a stage reads points no earlier stage wrote.
         ! FWFFT: plan(1) fills nx*ny*nz of sbuf, plan(2) all of tbuf, yz_to_x n(1)*mg of sbuf.
         ! BWFFT: plan(4) fills n(1)*pitch of sbuf (pad rows zeroed after it), plan(5) nx*ny*nz
         ! of sbuf; x_to_yz covers tbuf
         ! only when the rays span the full yz plane. Debug sums and the single-precision
         ! all-to-all read whole buffers, so they keep the fills.
         IF (test .OR. alltoall_sgl .OR. mg == 0) THEN
            sbuf = z_zero
            tbuf = z_zero
         ELSE IF (sign == BWFFT .AND. SUM(INT(nyzray, KIND=int_8)) /= INT(ny, KIND=int_8)*INT(nz, KIND=int_8)) THEN
            tbuf = z_zero
         END IF

         IF (sign == FWFFT) THEN
            ! c3d -> gin

            IF (test) THEN
               sum_data = ABS(SUM(c3d))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A)') "     One step communication algorithm "
                  WRITE (output_unit, '(A,T60,3I7)') "     Transform YZ ", n(2), n(3), nx
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform X ", n(1), nyzray(g_pos)
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(1) ", sum_data
               END IF
            END IF

            ! FFT along y and z
            IF (use_r3d_tbuf) THEN
               ! tbuf is free until fft_plan(2) writes it
               CALL fft_copy_r2c(SIZE(r3d, KIND=int_8), r3d, tbuf)
               CALL fft_1dm(fft_scratch%fft_plan(1), tbuf, sbuf, 1._dp, stat)
            ELSE
               CALL fft_1dm(fft_scratch%fft_plan(1), c3d, sbuf, 1._dp, stat)
            END IF
            CALL fft_1dm(fft_scratch%fft_plan(2), sbuf, tbuf, 1._dp, stat)

            IF (test) THEN
               sum_data = ABS(SUM(tbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(2) TS", sum_data
               END IF
            END IF

            ! Exchange data ( transpose of matrix ) and sort
            IF (use_yz_lin) THEN
               CALL yz_to_x(tbuf, rs_group, g_pos, p2p, yzp, nyzray, &
                            bo(:, :, :, 2), sbuf, fft_scratch, yz_lin, yz_tile)
            ELSE
               CALL yz_to_x(tbuf, rs_group, g_pos, p2p, yzp, nyzray, &
                            bo(:, :, :, 2), sbuf, fft_scratch)
            END IF

            IF (test) THEN
               sum_data = ABS(SUM(sbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(3) TS", sum_data
               END IF
            END IF
            ! FFT along x; FFTW scales the output with zdscal, which the caller can do
            ! instead while gathering
            norm_x = norm
            IF (PRESENT(scale_out) .AND. .NOT. test .AND. fft_scratch%fft_plan(3)%fft_type == 3) THEN
               scale_out = norm
               norm_x = 1.0_dp
            END IF
            CALL fft_1dm(fft_scratch%fft_plan(3), sbuf, gin, norm_x, stat)

            IF (test) THEN
               sum_data = ABS(SUM(gin))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(4) ", sum_data
               END IF
            END IF

         ELSE IF (sign == BWFFT) THEN
            ! gin -> c3d

            IF (test) THEN
               sum_data = ABS(SUM(gin))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A)') "  One step communication algorithm "
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform X ", n(1), nyzray(g_pos)
                  WRITE (output_unit, '(A,T60,3I7)') "     Transform YZ ", n(2), n(3), nx
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(1) ", sum_data
               END IF
            END IF

            ! FFT along x
            CALL fft_1dm(fft_scratch%fft_plan(4), gin, sbuf, norm, stat)
            ! the pad rows are sent along with the rays
            IF (pitch > nyzray(g_pos)) CALL zero_pad_rows(nyzray(g_pos), pitch, n(1), sbuf)

            IF (test) THEN
               sum_data = ABS(SUM(sbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(2) TS", sum_data
               END IF
            END IF

            ! Exchange data ( transpose of matrix ) and sort
            IF (use_yz_lin) THEN
               CALL x_to_yz(sbuf, rs_group, g_pos, p2p, yzp, nyzray, &
                            bo(:, :, :, 2), tbuf, fft_scratch, yz_lin, yz_tile)
            ELSE
               CALL x_to_yz(sbuf, rs_group, g_pos, p2p, yzp, nyzray, &
                            bo(:, :, :, 2), tbuf, fft_scratch)
            END IF

            IF (test) THEN
               sum_data = ABS(SUM(tbuf))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(3) TS", sum_data
               END IF
            END IF

            ! FFT along y and z
            CALL fft_1dm(fft_scratch%fft_plan(5), tbuf, sbuf, 1._dp, stat)
            IF (use_r3d_tbuf) THEN
               ! tbuf is free after fft_plan(5) read it
               CALL fft_1dm(fft_scratch%fft_plan(6), sbuf, tbuf, 1._dp, stat)
               CALL fft_copy_c2r(SIZE(r3d, KIND=int_8), tbuf, r3d)
            ELSE
               CALL fft_1dm(fft_scratch%fft_plan(6), sbuf, c3d, 1._dp, stat)
            END IF

            IF (test) THEN
               sum_data = ABS(SUM(c3d))
               CALL rs_group%sum(sum_data)
               IF (g_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(4) ", sum_data
               END IF
            END IF
         ELSE
            CPABORT("Illegal fsign parameter.")
         END IF

         CALL release_fft_scratch(fft_scratch)

      END IF

      DEALLOCATE (p2p)

      IF (PRESENT(r3d) .AND. .NOT. use_r3d_tbuf) THEN
         IF (fsign == BWFFT) CALL fft_copy_c2r(SIZE(r3d, KIND=int_8), c3d, r3d)
         CALL fft_c3d_buffer_put(c3d, c3d_leased)
      END IF

      IF (PRESENT(status)) THEN
         status = stat
      END IF
      CALL timestop(handle)

   END SUBROUTINE fft3d_ps

! **************************************************************************************************
!> \brief ...
!> \param fsign ...
!> \param n ...
!> \param zin ...
!> \param gin ...
!> \param group ...
!> \param bo ...
!> \param status ...
!> \param debug ...
! **************************************************************************************************
   SUBROUTINE fft3d_pb(fsign, n, zin, gin, group, bo, status, debug)

      INTEGER, INTENT(IN)                                :: fsign
      INTEGER, DIMENSION(3), INTENT(IN)                  :: n
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT)                                   :: zin
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(INOUT)                                   :: gin
      TYPE(mp_cart_type), INTENT(IN)                     :: group
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:, :), &
         INTENT(IN)                                      :: bo
      INTEGER, INTENT(OUT), OPTIONAL                     :: status
      LOGICAL, INTENT(IN), OPTIONAL                      :: debug

      CHARACTER(len=*), PARAMETER                        :: routineN = 'fft3d_pb'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: abuf, bbuf
      INTEGER                                            :: handle, lg(2), lz(3), mcx2, mcy3, mcz1, &
                                                            mcz2, mx1, mx2, mx3, my1, my2, my3, &
                                                            my_pos, mz1, mz2, mz3, output_unit, &
                                                            sign, stat
      INTEGER, DIMENSION(2)                              :: dim
      LOGICAL                                            :: test
      REAL(KIND=dp)                                      :: norm, sum_data
      TYPE(fft_scratch_sizes)                            :: fft_scratch_size
      TYPE(fft_scratch_type), POINTER                    :: fft_scratch

!------------------------------------------------------------------------------
! "Real Space"  1) xyZ      or      1) xYZ
!               2) xYz      or         not used
! "G Space"     3) Xyz      or      3) XYz
!
! There is one communicator (2-dimensional) for all distributions
! np = n1 * n2, where np is the total number of processors
! If n2 = 1, we have the second case and only one transpose step is needed
!
! Assignment of dimensions to axis for different steps
! First case: 1) n1=x; n2=y
!             2) n1=x; n2=z
!             3) n1=y; n2=z
! Second case 1) n1=x
!             3) n1=z
!
! The more general case with two communicators for the initial and final
! distribution is not covered.
!------------------------------------------------------------------------------

      CALL timeset(routineN, handle)
      output_unit = cp_logger_get_default_io_unit()

      dim = group%num_pe_cart
      my_pos = group%mepos

      IF (PRESENT(debug)) THEN
         test = debug
      ELSE
         test = .FALSE.
      END IF

      IF (fsign == FWFFT) THEN
         norm = 1.0_dp/REAL(PRODUCT(n), KIND=dp)
      ELSE IF (fsign == BWFFT) THEN
         norm = 1.0_dp
      ELSE
         CPABORT("Unknown FFT direction!")
      END IF

      sign = fsign

      IF (test) THEN
         lg(1) = SIZE(gin, 1)
         lg(2) = SIZE(gin, 2)
         lz(1) = SIZE(zin, 1)
         lz(2) = SIZE(zin, 2)
         lz(3) = SIZE(zin, 3)
         IF (my_pos == 0 .AND. output_unit > 0) THEN
            WRITE (output_unit, '(A)') "  Parallel 3D FFT : fft3d_pb"
            WRITE (output_unit, '(A,T60,3I7)') "     Transform lengths ", n
            WRITE (output_unit, '(A,T67,2I7)') "     Array dimensions (gin) ", lg
            WRITE (output_unit, '(A,T60,3I7)') "     Array dimensions (cin) ", lz
         END IF
      END IF

      mx1 = bo(2, 1, my_pos, 1) - bo(1, 1, my_pos, 1) + 1
      my1 = bo(2, 2, my_pos, 1) - bo(1, 2, my_pos, 1) + 1
      mz1 = bo(2, 3, my_pos, 1) - bo(1, 3, my_pos, 1) + 1
      mx2 = bo(2, 1, my_pos, 2) - bo(1, 1, my_pos, 2) + 1
      my2 = bo(2, 2, my_pos, 2) - bo(1, 2, my_pos, 2) + 1
      mz2 = bo(2, 3, my_pos, 2) - bo(1, 3, my_pos, 2) + 1
      mx3 = bo(2, 1, my_pos, 3) - bo(1, 1, my_pos, 3) + 1
      my3 = bo(2, 2, my_pos, 3) - bo(1, 2, my_pos, 3) + 1
      mz3 = bo(2, 3, my_pos, 3) - bo(1, 3, my_pos, 3) + 1
      fft_scratch_size%mx1 = mx1
      fft_scratch_size%mx2 = mx2
      fft_scratch_size%mx3 = mx3
      fft_scratch_size%my1 = my1
      fft_scratch_size%my2 = my2
      fft_scratch_size%my3 = my3
      fft_scratch_size%mz1 = mz1
      fft_scratch_size%mz2 = mz2
      fft_scratch_size%mz3 = mz3
      mcz1 = MAXVAL(bo(2, 3, :, 1) - bo(1, 3, :, 1) + 1)
      mcx2 = MAXVAL(bo(2, 1, :, 2) - bo(1, 1, :, 2) + 1)
      mcz2 = MAXVAL(bo(2, 3, :, 2) - bo(1, 3, :, 2) + 1)
      mcy3 = MAXVAL(bo(2, 2, :, 3) - bo(1, 2, :, 3) + 1)
      fft_scratch_size%mcz1 = mcz1
      fft_scratch_size%mcx2 = mcx2
      fft_scratch_size%mcz2 = mcz2
      fft_scratch_size%mcy3 = mcy3
      fft_scratch_size%rs_group = group
      fft_scratch_size%g_pos = my_pos
      fft_scratch_size%numtask = DIM(1)*DIM(2)

      IF (DIM(1) > 1 .AND. DIM(2) > 1) THEN

         !
         ! First case; two stages of communication
         !

         CALL get_fft_scratch(fft_scratch, tf_type=100, n=n, fft_sizes=fft_scratch_size)

         IF (sign == FWFFT) THEN
            ! Stage 1 -> 3

            bbuf => fft_scratch%a2buf

            IF (test) THEN
               sum_data = ABS(SUM(zin))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A)') "  Two step communication algorithm "
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform Z ", n(3), mx1*my1
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(1) ", sum_data
               END IF
            END IF

            ! FFT along z
            CALL fft_1dm(fft_scratch%fft_plan(1), zin, bbuf, norm, stat)

            abuf => fft_scratch%a3buf

            IF (test) THEN
               sum_data = ABS(SUM(bbuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(2) T", sum_data
               END IF
            END IF

            CALL cube_transpose_2(bbuf, bo(:, :, :, 1), bo(:, :, :, 2), abuf, fft_scratch)

            bbuf => fft_scratch%a4buf

            IF (test) THEN
               sum_data = ABS(SUM(abuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform Y ", n(2), mx2*mz2
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(3) ", sum_data
               END IF
            END IF

            ! FFT along y
            CALL fft_1dm(fft_scratch%fft_plan(2), abuf, bbuf, 1.0_dp, stat)

            abuf => fft_scratch%a5buf

            IF (test) THEN
               sum_data = ABS(SUM(bbuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(4) T", sum_data
               END IF
            END IF

            CALL cube_transpose_4(bbuf, bo(:, :, :, 2), bo(:, :, :, 3), abuf, fft_scratch)

            IF (test) THEN
               sum_data = ABS(SUM(abuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform X ", n(1), my3*mz3
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(5) ", sum_data
               END IF
            END IF

            ! FFT along x
            CALL fft_1dm(fft_scratch%fft_plan(3), abuf, gin, 1.0_dp, stat)

            IF (test) THEN
               sum_data = ABS(SUM(gin))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(6) ", sum_data
               END IF
            END IF

         ELSEIF (sign == BWFFT) THEN
            ! Stage 3 -> 1

            bbuf => fft_scratch%a5buf

            IF (test) THEN
               sum_data = ABS(SUM(gin))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A)') "  Two step communication algorithm "
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform X ", n(1), my3*mz3
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(1) ", sum_data
               END IF
            END IF

            ! FFT along x
            CALL fft_1dm(fft_scratch%fft_plan(4), gin, bbuf, 1.0_dp, stat)

            abuf => fft_scratch%a4buf

            IF (test) THEN
               sum_data = ABS(SUM(bbuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(2) T", sum_data
               END IF
            END IF

            CALL cube_transpose_3(bbuf, bo(:, :, :, 3), bo(:, :, :, 2), abuf, fft_scratch)

            bbuf => fft_scratch%a3buf

            IF (test) THEN
               sum_data = ABS(SUM(abuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform Y ", n(2), mx2*mz2
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(3) ", sum_data
               END IF
            END IF

            ! FFT along y
            CALL fft_1dm(fft_scratch%fft_plan(5), abuf, bbuf, 1.0_dp, stat)

            abuf => fft_scratch%a2buf

            IF (test) THEN
               sum_data = ABS(SUM(bbuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(4) T", sum_data
               END IF
            END IF

            CALL cube_transpose_1(bbuf, bo(:, :, :, 2), bo(:, :, :, 1), abuf, fft_scratch)

            IF (test) THEN
               sum_data = ABS(SUM(abuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform Z ", n(3), mx1*my1
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(5) ", sum_data
               END IF
            END IF

            ! FFT along z
            CALL fft_1dm(fft_scratch%fft_plan(6), abuf, zin, norm, stat)

            IF (test) THEN
               sum_data = ABS(SUM(zin))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(6) ", sum_data
               END IF
            END IF

         ELSE
            CPABORT("Illegal fsign parameter.")
         END IF

         CALL release_fft_scratch(fft_scratch)

      ELSEIF (DIM(2) == 1) THEN

         !
         ! Second case; one stage of communication
         !

         CALL get_fft_scratch(fft_scratch, tf_type=101, n=n, fft_sizes=fft_scratch_size)

         IF (sign == FWFFT) THEN
            ! Stage 1 -> 3

            IF (test) THEN
               sum_data = ABS(SUM(zin))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A)') "  one step communication algorithm "
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform Z ", n(3), mx1*my1
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform Y ", n(2), mx1*mz1
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(1) ", sum_data
               END IF
            END IF

            abuf => fft_scratch%a3buf
            bbuf => fft_scratch%a4buf
            ! FFT along z and y
            CALL fft_1dm(fft_scratch%fft_plan(1), zin, abuf, norm, stat)
            CALL fft_1dm(fft_scratch%fft_plan(2), abuf, bbuf, 1.0_dp, stat)

            abuf => fft_scratch%a5buf

            IF (test) THEN
               sum_data = ABS(SUM(bbuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(2) T", sum_data
               END IF
            END IF

            CALL cube_transpose_6(bbuf, group, bo(:, :, :, 1), bo(:, :, :, 3), abuf, fft_scratch)

            IF (test) THEN
               sum_data = ABS(SUM(abuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform X ", n(1), my3*mz3
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(3) ", sum_data
               END IF
            END IF

            ! FFT along x
            CALL fft_1dm(fft_scratch%fft_plan(3), abuf, gin, 1.0_dp, stat)

            IF (test) THEN
               sum_data = ABS(SUM(gin))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(4) ", sum_data
               END IF
            END IF

         ELSEIF (sign == BWFFT) THEN
            ! Stage 3 -> 1

            IF (test) THEN
               sum_data = ABS(SUM(gin))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A)') "  one step communication algorithm "
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform X ", n(1), my3*mz3
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(1) ", sum_data
               END IF
            END IF

            bbuf => fft_scratch%a5buf

            ! FFT along x
            CALL fft_1dm(fft_scratch%fft_plan(4), gin, bbuf, 1.0_dp, stat)

            abuf => fft_scratch%a4buf

            IF (test) THEN
               sum_data = ABS(SUM(bbuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(2) T", sum_data
               END IF
            END IF

            CALL cube_transpose_5(bbuf, group, bo(:, :, :, 3), bo(:, :, :, 1), abuf, fft_scratch)

            bbuf => fft_scratch%a3buf

            IF (test) THEN
               sum_data = ABS(SUM(abuf))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform Y ", n(2), mx1*mz1
                  WRITE (output_unit, '(A,T67,2I7)') "     Transform Z ", n(3), mx1*my1
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(3) ", sum_data
               END IF
            END IF

            ! FFT along y
            CALL fft_1dm(fft_scratch%fft_plan(5), abuf, bbuf, 1.0_dp, stat)

            ! FFT along z
            CALL fft_1dm(fft_scratch%fft_plan(6), bbuf, zin, norm, stat)

            IF (test) THEN
               sum_data = ABS(SUM(zin))
               CALL group%sum(sum_data)
               IF (my_pos == 0 .AND. output_unit > 0) THEN
                  WRITE (output_unit, '(A,T61,E20.14)') "     Sum of data(4) ", sum_data
               END IF
            END IF

         ELSE
            CPABORT("Illegal fsign parameter.")
         END IF

         CALL release_fft_scratch(fft_scratch)

      ELSE

         CPABORT("Partition not implemented.")

      END IF

      IF (PRESENT(status)) THEN
         status = stat
      END IF

      CALL timestop(handle)

   END SUBROUTINE fft3d_pb

! **************************************************************************************************
!> \brief Storage distance of the nray rays of a rank: nray rounded up to a multiple of align,
!>        but not to a multiple of 4*align (0 stays 0); nray itself for align <= 1.
!> \param nray ...
!> \param align ...
!> \return ...
!> \note The x transforms step through memory by the pitch. A pitch of a multiple of 16 complex
!>       numbers (256 bytes) puts these accesses into at most 1/4 of the cache sets: on Zen 5 a
!>       pitch of 4096, 2048 or 1408 slows the backward transform down 8 to 30 times.
! **************************************************************************************************
   ELEMENTAL FUNCTION ray_pitch(nray, align) RESULT(pitch)
      INTEGER, INTENT(IN)                                :: nray, align
      INTEGER                                            :: pitch

      INTEGER(KIND=int_8)                                :: align_8, pitch_8

      IF (align > 1 .AND. nray > 0) THEN
         align_8 = INT(align, KIND=int_8)
         pitch_8 = ((INT(nray, KIND=int_8) + align_8 - 1_int_8)/align_8)*align_8
         IF (MOD(pitch_8, 4_int_8*align_8) == 0_int_8) pitch_8 = pitch_8 + align_8
         IF (pitch_8 <= INT(HUGE(0), KIND=int_8)) THEN
            pitch = INT(pitch_8)
         ELSE
            pitch = nray
         END IF
      ELSE
         pitch = nray
      END IF

   END FUNCTION ray_pitch

! **************************************************************************************************
!> \brief Zeroes the pad rows nr+1..ld of z(ld, ncol).
!> \param nr ...
!> \param ld ...
!> \param ncol ...
!> \param z ...
! **************************************************************************************************
   SUBROUTINE zero_pad_rows(nr, ld, ncol, z)
      INTEGER, INTENT(IN)                                :: nr, ld, ncol
      COMPLEX(KIND=dp), DIMENSION(ld, ncol), &
         INTENT(INOUT)                                   :: z

      INTEGER                                            :: k

      DO k = 1, ncol
         z(nr + 1:ld, k) = z_zero
      END DO

   END SUBROUTINE zero_pad_rows

! **************************************************************************************************
!> \brief True when the optional yz_lin table covers every ray of every rank.
!> \param yz_lin ...
!> \param nm maximum number of rays per rank
!> \param np number of ranks
!> \return ...
! **************************************************************************************************
   PURE FUNCTION yz_lin_usable(yz_lin, nm, np) RESULT(usable)
      INTEGER, CONTIGUOUS, DIMENSION(:, 0:), &
         INTENT(IN), OPTIONAL                            :: yz_lin
      INTEGER, INTENT(IN)                                :: nm, np
      LOGICAL                                            :: usable

      usable = .FALSE.
      IF (.NOT. PRESENT(yz_lin)) RETURN
      usable = SIZE(yz_lin, 1) >= nm .AND. SIZE(yz_lin, 2) == np

   END FUNCTION yz_lin_usable

! **************************************************************************************************
!> \brief True when the optional yz_tile table covers the rays nray of every rank.
!> \param yz_tile ...
!> \param nray ...
!> \param np number of ranks
!> \return ...
! **************************************************************************************************
   PURE FUNCTION yz_tile_usable(yz_tile, nray, np) RESULT(usable)
      INTEGER, CONTIGUOUS, DIMENSION(:, 0:), &
         INTENT(IN), OPTIONAL                            :: yz_tile
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)     :: nray
      INTEGER, INTENT(IN)                                :: np
      LOGICAL                                            :: usable

      INTEGER                                            :: ip

      usable = .FALSE.
      IF (.NOT. PRESENT(yz_tile)) RETURN
      IF (SIZE(yz_tile, 1) < 2 .OR. SIZE(yz_tile, 2) /= np) RETURN
      DO ip = 0, np - 1
         IF (yz_tile(1, ip) /= 1 .OR. yz_tile(SIZE(yz_tile, 1), ip) /= nray(ip) + 1) RETURN
      END DO
      usable = .TRUE.

   END FUNCTION yz_tile_usable

! **************************************************************************************************
!> \brief tb(yz_lin(ir, ip), ix) = rr(ir + ld(ip)*(ix - 1), ip), one yz-plane tile of each
!>        x plane at a time.
!> \param nx number of x planes
!> \param np number of ranks
!> \param nyz points of a yz plane
!> \param ldr leading dimension of rr
!> \param ldl leading dimension of yz_lin
!> \param ntb number of tile bounds (tiles + 1)
!> \param ld distance of the x planes of each rank in rr (its rays, maybe padded)
!> \param yz_lin linear yz offsets of the rays
!> \param yz_tile first ray of each tile
!> \param rr received rays
!> \param tb yz planes
! **************************************************************************************************
   SUBROUTINE rays_to_yz_tiled(nx, np, nyz, ldr, ldl, ntb, ld, yz_lin, yz_tile, rr, tb)
      INTEGER, INTENT(IN)                                :: nx, np, nyz, ldr, ldl, ntb
      INTEGER, DIMENSION(0:np-1), INTENT(IN)             :: ld
      INTEGER, DIMENSION(ldl, 0:np-1), INTENT(IN)        :: yz_lin
      INTEGER, DIMENSION(ntb, 0:np-1), INTENT(IN)        :: yz_tile
      COMPLEX(KIND=dp), DIMENSION(ldr, 0:np-1), &
         INTENT(IN)                                      :: rr
      COMPLEX(KIND=dp), DIMENSION(nyz, nx), &
         INTENT(INOUT)                                   :: tb

      INTEGER                                            :: ip, ir0, ir1, it, ix, seg_len
      INTEGER(KIND=int_8)                                :: ixx

      IF (nx <= 0 .OR. np <= 0 .OR. ntb <= 1) RETURN

!$OMP PARALLEL DO DEFAULT(NONE) COLLAPSE(2) &
!$OMP             PRIVATE(ip, ir0, ir1, seg_len, it, ix, ixx) &
!$OMP             SHARED(nx, np, ntb, ld, yz_lin, yz_tile, rr, tb)
      DO ix = 1, nx
         DO it = 1, ntb - 1
            DO ip = 0, np - 1
               ir0 = yz_tile(it, ip)
               ir1 = yz_tile(it + 1, ip) - 1
               seg_len = ir1 - ir0 + 1
               IF (seg_len <= 0) CYCLE
               ixx = INT(ld(ip), KIND=int_8)*INT(ix - 1, KIND=int_8)
               CALL cp2k_rays_to_yz_tile_dp(INT(seg_len, KIND=C_INT64_T), &
                                            yz_lin(ir0, ip), rr(ir0 + ixx, ip), tb(1, ix), 1_C_INT)
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE rays_to_yz_tiled

! **************************************************************************************************
!> \brief rr(ir + ld(ip)*(ix - 1), ip) = tb(yz_lin(ir, ip), ix), one yz-plane tile of each
!>        x plane at a time.
!> \param nx number of x planes
!> \param np number of ranks
!> \param nyz points of a yz plane
!> \param ldr leading dimension of rr
!> \param ldl leading dimension of yz_lin
!> \param ntb number of tile bounds (tiles + 1)
!> \param ld distance of the x planes of each rank in rr (its rays, maybe padded)
!> \param yz_lin linear yz offsets of the rays
!> \param yz_tile first ray of each tile
!> \param tb yz planes
!> \param rr rays to send
! **************************************************************************************************
   SUBROUTINE yz_to_rays_tiled(nx, np, nyz, ldr, ldl, ntb, ld, yz_lin, yz_tile, tb, rr)
      INTEGER, INTENT(IN)                                :: nx, np, nyz, ldr, ldl, ntb
      INTEGER, DIMENSION(0:np-1), INTENT(IN)             :: ld
      INTEGER, DIMENSION(ldl, 0:np-1), INTENT(IN)        :: yz_lin
      INTEGER, DIMENSION(ntb, 0:np-1), INTENT(IN)        :: yz_tile
      COMPLEX(KIND=dp), DIMENSION(nyz, nx), INTENT(IN)   :: tb
      COMPLEX(KIND=dp), DIMENSION(ldr, 0:np-1), &
         INTENT(INOUT)                                   :: rr

      INTEGER                                            :: ip, ir0, ir1, it, ix, seg_len
      INTEGER(KIND=int_8)                                :: ixx

      IF (nx <= 0 .OR. np <= 0 .OR. ntb <= 1) RETURN

!$OMP PARALLEL DO DEFAULT(NONE) COLLAPSE(2) &
!$OMP             PRIVATE(ip, ir0, ir1, seg_len, it, ix, ixx) &
!$OMP             SHARED(nx, np, ntb, ld, yz_lin, yz_tile, rr, tb)
      DO ix = 1, nx
         DO it = 1, ntb - 1
            DO ip = 0, np - 1
               ir0 = yz_tile(it, ip)
               ir1 = yz_tile(it + 1, ip) - 1
               seg_len = ir1 - ir0 + 1
               IF (seg_len <= 0) CYCLE
               ixx = INT(ld(ip), KIND=int_8)*INT(ix - 1, KIND=int_8)
               CALL cp2k_yz_to_rays_tile_dp(INT(seg_len, KIND=C_INT64_T), &
                                            yz_lin(ir0, ip), tb(1, ix), rr(ir0 + ixx, ip), 1_C_INT)
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO

   END SUBROUTINE yz_to_rays_tiled

! **************************************************************************************************
!> \brief ...
!> \param sb ...
!> \param group ...
!> \param my_pos ...
!> \param p2p ...
!> \param yzp ...
!> \param nray ...
!> \param bo ...
!> \param tb ...
!> \param fft_scratch ...
!> \param yz_lin ...
!> \param yz_tile ...
!> \par History
!>      15. Feb. 2006 : single precision all_to_all
!> \author JGH (14-Jan-2001)
! **************************************************************************************************
   SUBROUTINE x_to_yz(sb, group, my_pos, p2p, yzp, nray, bo, tb, fft_scratch, yz_lin, yz_tile)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: sb

      CLASS(mp_comm_type), INTENT(IN)                    :: group
      INTEGER, INTENT(IN)                                :: my_pos
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)     :: p2p
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), &
         INTENT(IN)                                      :: yzp
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)     :: nray
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), &
         INTENT(IN)                                      :: bo
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(INOUT), TARGET                           :: tb
      TYPE(fft_scratch_type), INTENT(IN)                 :: fft_scratch
      INTEGER, CONTIGUOUS, DIMENSION(:, 0:), INTENT(IN), &
         OPTIONAL                                        :: yz_lin, yz_tile

      CHARACTER(len=*), PARAMETER                        :: routineN = 'x_to_yz'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: rr, tb_yz
      COMPLEX(KIND=sp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: ss, tt
      INTEGER                                            :: handle, ip, ir, ix, ixx, iy, iz, mpr, &
                                                            nm, nmp, np, nx, pr
      INTEGER(KIND=int_8)                                :: cnt_8, disp_8, max_int4
      INTEGER, CONTIGUOUS, DIMENSION(:), POINTER         :: rcount, rdispl, scount, sdispl
      INTEGER, DIMENSION(0:SIZE(p2p) - 1)                :: pitch

      CALL timeset(routineN, handle)

      np = SIZE(p2p)
      ! rays of rank ip are pitch(ip) apart in sb and rr
      pitch(:) = ray_pitch(nray(0:np - 1), fft_scratch%sizes%ray_align)
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl

      IF (alltoall_sgl) THEN
         ss => fft_scratch%ss
         tt => fft_scratch%tt
         ss(:, :) = CMPLX(sb(:, :), KIND=sp)
         tt(:, :) = 0._sp
      ELSE
         rr => fft_scratch%rr
      END IF

      mpr = p2p(my_pos)
      nm = MAXVAL(nray(0:np - 1))
      nmp = MAXVAL(pitch)
      pr = pitch(my_pos)
      max_int4 = INT(HUGE(0), KIND=int_8)
      ! np entries: not worth a parallel region
      DO ip = 0, np - 1
         ix = p2p(ip)
         nx = bo(2, 1, ix) - bo(1, 1, ix) + 1
         cnt_8 = INT(pr, KIND=int_8)*INT(nx, KIND=int_8)
         disp_8 = INT(pr, KIND=int_8)*INT(bo(1, 1, ix) - 1, KIND=int_8)
         CPASSERT(cnt_8 <= max_int4 .AND. disp_8 <= max_int4)
         scount(ip) = INT(cnt_8)
         sdispl(ip) = INT(disp_8)
      END DO
      nx = bo(2, 1, mpr) - bo(1, 1, mpr) + 1
      DO ip = 0, np - 1
         cnt_8 = INT(pitch(ip), KIND=int_8)*INT(nx, KIND=int_8)
         disp_8 = INT(nmp, KIND=int_8)*INT(nx, KIND=int_8)*INT(ip, KIND=int_8)
         CPASSERT(cnt_8 <= max_int4 .AND. disp_8 <= max_int4)
         rcount(ip) = INT(cnt_8)
         rdispl(ip) = INT(disp_8)
      END DO
      IF (alltoall_sgl) THEN
         CALL group%alltoall(ss, scount, sdispl, tt, rcount, rdispl)
      ELSE
         CALL group%alltoall(sb, scount, sdispl, rr, rcount, rdispl)
      END IF

      nx = bo(2, 1, mpr) - bo(1, 1, mpr) + 1
      ! ix outermost: each x plane of tb is filled in one sweep over all sources.
      IF (.NOT. alltoall_sgl .AND. yz_lin_usable(yz_lin, nm, np) .AND. yz_tile_usable(yz_tile, nray, np)) THEN
         CALL rays_to_yz_tiled(nx, np, SIZE(tb, 1)*SIZE(tb, 2), SIZE(rr, 1), SIZE(yz_lin, 1), SIZE(yz_tile, 1), &
                               pitch, yz_lin, yz_tile, rr, tb)
      ELSE IF (yz_lin_usable(yz_lin, nm, np)) THEN
         tb_yz(1:SIZE(tb, 1)*SIZE(tb, 2), 1:SIZE(tb, 3)) => tb
!$OMP PARALLEL DO DEFAULT(NONE) COLLAPSE(2) &
!$OMP             PRIVATE(ixx,ir,ix,ip) &
!$OMP             SHARED(np,nray,pitch,nx,alltoall_sgl,yz_lin,tt,rr,tb_yz)
         DO ix = 1, nx
            DO ip = 0, np - 1
               ixx = pitch(ip)*(ix - 1)
               IF (alltoall_sgl) THEN
                  DO ir = 1, nray(ip)
                     tb_yz(yz_lin(ir, ip), ix) = tt(ir + ixx, ip)
                  END DO
               ELSE
                  DO ir = 1, nray(ip)
                     tb_yz(yz_lin(ir, ip), ix) = rr(ir + ixx, ip)
                  END DO
               END IF
            END DO
         END DO
!$OMP END PARALLEL DO
      ELSE
!$OMP PARALLEL DO DEFAULT(NONE) COLLAPSE(2) &
!$OMP             PRIVATE(ixx,ir,iy,iz,ix,ip) &
!$OMP             SHARED(np,nray,pitch,nx,alltoall_sgl,yzp,tt,rr,tb)
         DO ix = 1, nx
            DO ip = 0, np - 1
               ixx = pitch(ip)*(ix - 1)
               IF (alltoall_sgl) THEN
                  DO ir = 1, nray(ip)
                     iy = yzp(1, ir, ip)
                     iz = yzp(2, ir, ip)
                     tb(iy, iz, ix) = tt(ir + ixx, ip)
                  END DO
               ELSE
                  DO ir = 1, nray(ip)
                     iy = yzp(1, ir, ip)
                     iz = yzp(2, ir, ip)
                     tb(iy, iz, ix) = rr(ir + ixx, ip)
                  END DO
               END IF
            END DO
         END DO
!$OMP END PARALLEL DO
      END IF

      CALL timestop(handle)

   END SUBROUTINE x_to_yz

! **************************************************************************************************
!> \brief ...
!> \param tb ...
!> \param group ...
!> \param my_pos ...
!> \param p2p ...
!> \param yzp ...
!> \param nray ...
!> \param bo ...
!> \param sb ...
!> \param fft_scratch ...
!> \param yz_lin ...
!> \param yz_tile ...
!> \par History
!>      15. Feb. 2006 : single precision all_to_all
!> \author JGH (14-Jan-2001)
! **************************************************************************************************
   SUBROUTINE yz_to_x(tb, group, my_pos, p2p, yzp, nray, bo, sb, fft_scratch, yz_lin, yz_tile)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :, :), &
         INTENT(IN), TARGET                              :: tb

      CLASS(mp_comm_type), INTENT(IN)                    :: group
      INTEGER, INTENT(IN)                                :: my_pos
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)     :: p2p
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), &
         INTENT(IN)                                      :: yzp
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)     :: nray
      INTEGER, DIMENSION(:, :, 0:), INTENT(IN)           :: bo
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(INOUT)                                   :: sb
      TYPE(fft_scratch_type), INTENT(IN)                 :: fft_scratch
      INTEGER, CONTIGUOUS, DIMENSION(:, 0:), INTENT(IN), &
         OPTIONAL                                        :: yz_lin, yz_tile

      CHARACTER(len=*), PARAMETER                        :: routineN = 'yz_to_x'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: rr, tb_yz
      COMPLEX(KIND=sp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: ss, tt
      INTEGER                                            :: handle, ip, ir, ix, ixx, iy, iz, mpr, &
                                                            nm, nmp, np, nx, pr
      INTEGER(KIND=int_8)                                :: cnt_8, disp_8, max_int4
      INTEGER, CONTIGUOUS, DIMENSION(:), POINTER         :: rcount, rdispl, scount, sdispl
      INTEGER, DIMENSION(0:SIZE(p2p) - 1)                :: pitch

      CALL timeset(routineN, handle)

      np = SIZE(p2p)
      ! rays of rank ip are pitch(ip) apart in rr and sb
      pitch(:) = ray_pitch(nray(0:np - 1), fft_scratch%sizes%ray_align)
      mpr = p2p(my_pos)
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl

      IF (alltoall_sgl) THEN
         ss => fft_scratch%ss
         tt => fft_scratch%tt
         ss = 0._sp
         tt = 0._sp
      ELSE
         rr => fft_scratch%rr
      END IF

      nx = bo(2, 1, mpr) - bo(1, 1, mpr) + 1
      nm = MAXVAL(nray(0:np - 1))
      ! ix outermost: each x plane of tb is read in one sweep over all destinations.
      IF (.NOT. alltoall_sgl .AND. yz_lin_usable(yz_lin, nm, np) .AND. yz_tile_usable(yz_tile, nray, np)) THEN
         CALL yz_to_rays_tiled(nx, np, SIZE(tb, 1)*SIZE(tb, 2), SIZE(rr, 1), SIZE(yz_lin, 1), SIZE(yz_tile, 1), &
                               pitch, yz_lin, yz_tile, tb, rr)
      ELSE IF (yz_lin_usable(yz_lin, nm, np)) THEN
         tb_yz(1:SIZE(tb, 1)*SIZE(tb, 2), 1:SIZE(tb, 3)) => tb
!$OMP PARALLEL DO DEFAULT(NONE) COLLAPSE(2) &
!$OMP             PRIVATE(ip, ixx, ir, ix) &
!$OMP             SHARED(np,nray,pitch,nx,alltoall_sgl,yz_lin,tb_yz,tt,rr)
         DO ix = 1, nx
            DO ip = 0, np - 1
               ixx = pitch(ip)*(ix - 1)
               IF (alltoall_sgl) THEN
                  DO ir = 1, nray(ip)
                     tt(ir + ixx, ip) = CMPLX(tb_yz(yz_lin(ir, ip), ix), KIND=sp)
                  END DO
               ELSE
                  DO ir = 1, nray(ip)
                     rr(ir + ixx, ip) = tb_yz(yz_lin(ir, ip), ix)
                  END DO
               END IF
            END DO
         END DO
!$OMP END PARALLEL DO
      ELSE
!$OMP PARALLEL DO DEFAULT(NONE) COLLAPSE(2) &
!$OMP             PRIVATE(ip, ixx, ir, iy, iz, ix) &
!$OMP             SHARED(np,nray,pitch,nx,alltoall_sgl,yzp,tb,tt,rr)
         DO ix = 1, nx
            DO ip = 0, np - 1
               ixx = pitch(ip)*(ix - 1)
               IF (alltoall_sgl) THEN
                  DO ir = 1, nray(ip)
                     iy = yzp(1, ir, ip)
                     iz = yzp(2, ir, ip)
                     tt(ir + ixx, ip) = CMPLX(tb(iy, iz, ix), KIND=sp)
                  END DO
               ELSE
                  DO ir = 1, nray(ip)
                     iy = yzp(1, ir, ip)
                     iz = yzp(2, ir, ip)
                     rr(ir + ixx, ip) = tb(iy, iz, ix)
                  END DO
               END IF
            END DO
         END DO
!$OMP END PARALLEL DO
      END IF
      ! the pad rows go along with the rays: zero them
      DO ip = 0, np - 1
         IF (pitch(ip) > nray(ip)) THEN
            DO ix = 1, nx
               rr(nray(ip) + 1 + pitch(ip)*(ix - 1):pitch(ip)*ix, ip) = z_zero
            END DO
         END IF
      END DO
      nmp = MAXVAL(pitch)
      pr = pitch(my_pos)
      max_int4 = INT(HUGE(0), KIND=int_8)
      ! np entries: not worth a parallel region
      DO ip = 0, np - 1
         ix = p2p(ip)
         nx = bo(2, 1, ix) - bo(1, 1, ix) + 1
         cnt_8 = INT(pr, KIND=int_8)*INT(nx, KIND=int_8)
         disp_8 = INT(pr, KIND=int_8)*INT(bo(1, 1, ix) - 1, KIND=int_8)
         CPASSERT(cnt_8 <= max_int4 .AND. disp_8 <= max_int4)
         rcount(ip) = INT(cnt_8)
         rdispl(ip) = INT(disp_8)
      END DO
      nx = bo(2, 1, mpr) - bo(1, 1, mpr) + 1
      DO ip = 0, np - 1
         cnt_8 = INT(pitch(ip), KIND=int_8)*INT(nx, KIND=int_8)
         disp_8 = INT(nmp, KIND=int_8)*INT(nx, KIND=int_8)*INT(ip, KIND=int_8)
         CPASSERT(cnt_8 <= max_int4 .AND. disp_8 <= max_int4)
         scount(ip) = INT(cnt_8)
         sdispl(ip) = INT(disp_8)
      END DO

      IF (alltoall_sgl) THEN
         CALL group%alltoall(tt, scount, sdispl, ss, rcount, rdispl)
         sb = ss
      ELSE
         CALL group%alltoall(rr, scount, sdispl, sb, rcount, rdispl)
      END IF

      CALL timestop(handle)

   END SUBROUTINE yz_to_x

! **************************************************************************************************
!> \brief ...
!> \param sb ...
!> \param group ...
!> \param dims ...
!> \param my_pos ...
!> \param p2p ...
!> \param yzp ...
!> \param nray ...
!> \param bo ...
!> \param tb ...
!> \param fft_scratch ...
!> \par History
!>      15. Feb. 2006 : single precision all_to_all
!> \author JGH (18-Jan-2001)
! **************************************************************************************************
   SUBROUTINE yz_to_xz(sb, group, dims, my_pos, p2p, yzp, nray, bo, tb, fft_scratch)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: sb

      CLASS(mp_comm_type), INTENT(IN)                    :: group
      INTEGER, DIMENSION(2), INTENT(IN)                  :: dims
      INTEGER, INTENT(IN)                                :: my_pos
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)                 :: p2p
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), INTENT(IN)           :: yzp
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)                 :: nray
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), INTENT(IN)           :: bo
      COMPLEX(KIND=dp), DIMENSION(:, :), INTENT(INOUT), CONTIGUOUS   :: tb
      TYPE(fft_scratch_type), INTENT(INOUT)              :: fft_scratch

      CHARACTER(len=*), PARAMETER                        :: routineN = 'yz_to_xz'

      COMPLEX(KIND=dp), DIMENSION(:), POINTER, CONTIGUOUS            :: xzbuf, yzbuf
      COMPLEX(KIND=sp), DIMENSION(:), POINTER, CONTIGUOUS            :: xzbuf_sgl, yzbuf_sgl
      INTEGER                                            :: handle, icrs, ip, ipl, ipr, ir, ix, iz, &
                                                            jj, jx, jy, jz, myx, myz, np, npx, &
                                                            npz, nx, nz, rs_pos
      INTEGER, DIMENSION(:), POINTER, CONTIGUOUS                     :: pzcoord, rcount, rdispl, scount, sdispl, &
                                                                        xcor, zcor
      INTEGER, DIMENSION(:, :), CONTIGUOUS, POINTER                  :: pgrid

      CALL timeset(routineN, handle)

      np = SIZE(p2p)

      rs_pos = p2p(my_pos)

      IF (alltoall_sgl) THEN
         yzbuf_sgl => fft_scratch%yzbuf_sgl
         xzbuf_sgl => fft_scratch%xzbuf_sgl
      ELSE
         yzbuf => fft_scratch%yzbuf
         xzbuf => fft_scratch%xzbuf
      END IF
      npx = dims(1)
      npz = dims(2)
      pgrid => fft_scratch%pgrid
      xcor => fft_scratch%xcor
      zcor => fft_scratch%zcor
      pzcoord => fft_scratch%pzcoord
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl

      nx = SIZE(sb, 2)

! If the send and recv counts are not already cached, then
! calculate and store them
      IF (fft_scratch%in == 0) THEN

         scount = 0

         DO ix = 0, npx - 1
            ip = pgrid(ix, 0)
            xcor(bo(1, 1, ip):bo(2, 1, ip)) = ix
         END DO
         DO iz = 0, npz - 1
            ip = pgrid(0, iz)
            zcor(bo(1, 3, ip):bo(2, 3, ip)) = iz
         END DO
         DO jx = 1, nx
            IF (alltoall_sgl) THEN
               DO ir = 1, nray(my_pos)
                  jy = yzp(1, ir, my_pos)
                  jz = yzp(2, ir, my_pos)
                  ip = pgrid(xcor(jx), zcor(jz))
                  scount(ip) = scount(ip) + 1
               END DO
            ELSE
               DO ir = 1, nray(my_pos)
                  jy = yzp(1, ir, my_pos)
                  jz = yzp(2, ir, my_pos)
                  ip = pgrid(xcor(jx), zcor(jz))
                  scount(ip) = scount(ip) + 1
               END DO
            END IF
         END DO

         CALL group%alltoall(scount, rcount, 1)
         fft_scratch%yzcount = scount
         fft_scratch%xzcount = rcount

         ! Work out the correct displacements in the buffers
         sdispl(0) = 0
         rdispl(0) = 0
         DO ip = 1, np - 1
            sdispl(ip) = sdispl(ip - 1) + scount(ip - 1)
            rdispl(ip) = rdispl(ip - 1) + rcount(ip - 1)
         END DO

         fft_scratch%yzdispl = sdispl
         fft_scratch%xzdispl = rdispl

         icrs = 0
         DO ip = 0, np - 1
            IF (scount(ip) /= 0) icrs = icrs + 1
            IF (rcount(ip) /= 0) icrs = icrs + 1
         END DO
         CALL group%sum(icrs)
         fft_scratch%rsratio = REAL(icrs, KIND=dp)/(REAL(2*np, KIND=dp)*REAL(np, KIND=dp))

         fft_scratch%in = 1
      ELSE
         scount = fft_scratch%yzcount
         rcount = fft_scratch%xzcount
         sdispl = fft_scratch%yzdispl
         rdispl = fft_scratch%xzdispl
      END IF

! Do the actual packing
!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ipl,jj,nx,ir,jx,jy,jz),&
!$OMP             SHARED(np,p2p,pzcoord,bo,nray,yzp,zcor),&
!$OMP             SHARED(yzbuf,sb,scount,sdispl,my_pos),&
!$OMP             SHARED(yzbuf_sgl,alltoall_sgl)
      DO ip = 0, np - 1
         IF (scount(ip) == 0) CYCLE
         ipl = p2p(ip)
         jj = 0
         nx = bo(2, 1, ipl) - bo(1, 1, ipl) + 1
         DO ir = 1, nray(my_pos)
            jz = yzp(2, ir, my_pos)
            IF (zcor(jz) == pzcoord(ipl)) THEN
               jj = jj + 1
               jy = yzp(1, ir, my_pos)
               IF (alltoall_sgl) THEN
                  DO jx = 0, nx - 1
                     yzbuf_sgl(sdispl(ip) + jj + jx*scount(ip)/nx) = CMPLX(sb(ir, jx + bo(1, 1, ipl)), KIND=sp)
                  END DO
               ELSE
                  DO jx = 0, nx - 1
                     yzbuf(sdispl(ip) + jj + jx*scount(ip)/nx) = sb(ir, jx + bo(1, 1, ipl))
                  END DO
               END IF
            END IF
         END DO
      END DO
!$OMP END PARALLEL DO

      IF (alltoall_sgl) THEN
         CALL group%alltoall(yzbuf_sgl, scount, sdispl, xzbuf_sgl, rcount, rdispl)
      ELSE
         IF (fft_scratch%rsratio < ratio_sparse_alltoall) THEN
            CALL sparse_alltoall(yzbuf, scount, sdispl, xzbuf, rcount, rdispl, group)
         ELSE
            CALL group%alltoall(yzbuf, scount, sdispl, xzbuf, rcount, rdispl)
         END IF
      END IF

      myx = fft_scratch%sizes%r_pos(1)
      myz = fft_scratch%sizes%r_pos(2)
      nz = bo(2, 3, rs_pos) - bo(1, 3, rs_pos) + 1

!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ipr,jj,ir,jx,jy,jz),&
!$OMP             SHARED(tb,np,p2p,bo,rs_pos,nray),&
!$OMP             SHARED(yzp,alltoall_sgl,zcor,myz),&
!$OMP             SHARED(xzbuf,xzbuf_sgl,nz,rdispl)
      DO ip = 0, np - 1
         ipr = p2p(ip)
         jj = 0
         DO jx = 0, bo(2, 1, rs_pos) - bo(1, 1, rs_pos)
            DO ir = 1, nray(ip)
               jz = yzp(2, ir, ip)
               IF (alltoall_sgl) THEN
                  IF (zcor(jz) == myz) THEN
                     jj = jj + 1
                     jy = yzp(1, ir, ip)
                     jz = jz - bo(1, 3, rs_pos) + 1
                     tb(jy, jz + jx*nz) = xzbuf_sgl(jj + rdispl(ipr))
                  END IF
               ELSE
                  IF (zcor(jz) == myz) THEN
                     jj = jj + 1
                     jy = yzp(1, ir, ip)
                     jz = jz - bo(1, 3, rs_pos) + 1
                     tb(jy, jz + jx*nz) = xzbuf(jj + rdispl(ipr))
                  END IF
               END IF
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO

      CALL timestop(handle)

   END SUBROUTINE yz_to_xz

! **************************************************************************************************
!> \brief ...
!> \param sb ...
!> \param group ...
!> \param dims ...
!> \param my_pos ...
!> \param p2p ...
!> \param yzp ...
!> \param nray ...
!> \param bo ...
!> \param tb ...
!> \param fft_scratch ...
!> \par History
!>      15. Feb. 2006 : single precision all_to_all
!> \author JGH (19-Jan-2001)
! **************************************************************************************************
   SUBROUTINE xz_to_yz(sb, group, dims, my_pos, p2p, yzp, nray, bo, tb, fft_scratch)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: sb

      CLASS(mp_comm_type), INTENT(IN)                    :: group
      INTEGER, DIMENSION(2), INTENT(IN)                  :: dims
      INTEGER, INTENT(IN)                                :: my_pos
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)                 :: p2p
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), INTENT(IN)           :: yzp
      INTEGER, CONTIGUOUS, DIMENSION(0:), INTENT(IN)                 :: nray
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), INTENT(IN)           :: bo
      COMPLEX(KIND=dp), DIMENSION(:, :), INTENT(INOUT), CONTIGUOUS   :: tb
      TYPE(fft_scratch_type), INTENT(INOUT)              :: fft_scratch

      CHARACTER(len=*), PARAMETER                        :: routineN = 'xz_to_yz'

      COMPLEX(KIND=dp), DIMENSION(:), POINTER, CONTIGUOUS            :: xzbuf, yzbuf
      COMPLEX(KIND=sp), DIMENSION(:), POINTER, CONTIGUOUS            :: xzbuf_sgl, yzbuf_sgl
      INTEGER                                            :: handle, icrs, ip, ipl, ir, ix, ixx, iz, &
                                                            jj, jx, jy, jz, mp, myx, myz, np, npx, &
                                                            npz, nx, nz
      INTEGER, DIMENSION(:), POINTER, CONTIGUOUS                     :: pzcoord, rcount, rdispl, scount, sdispl, &
                                                                        xcor, zcor
      INTEGER, DIMENSION(:, :), CONTIGUOUS, POINTER                  :: pgrid

      CALL timeset(routineN, handle)

      np = SIZE(p2p)

      IF (alltoall_sgl) THEN
         yzbuf_sgl => fft_scratch%yzbuf_sgl
         xzbuf_sgl => fft_scratch%xzbuf_sgl
      ELSE
         yzbuf => fft_scratch%yzbuf
         xzbuf => fft_scratch%xzbuf
      END IF
      npx = dims(1)
      npz = dims(2)
      pgrid => fft_scratch%pgrid
      xcor => fft_scratch%xcor
      zcor => fft_scratch%zcor
      pzcoord => fft_scratch%pzcoord
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl

! If the send and recv counts are not already cached, then
! calculate and store them
      IF (fft_scratch%in == 0) THEN

         rcount = 0
         nx = MAXVAL(bo(2, 1, :))

         DO ix = 0, npx - 1
            ip = pgrid(ix, 0)
            xcor(bo(1, 1, ip):bo(2, 1, ip)) = ix
         END DO
         DO iz = 0, npz - 1
            ip = pgrid(0, iz)
            zcor(bo(1, 3, ip):bo(2, 3, ip)) = iz
         END DO
         DO jx = 1, nx
            DO ir = 1, nray(my_pos)
               jy = yzp(1, ir, my_pos)
               jz = yzp(2, ir, my_pos)
               ip = pgrid(xcor(jx), zcor(jz))
               rcount(ip) = rcount(ip) + 1
            END DO
         END DO

         CALL group%alltoall(rcount, scount, 1)
         fft_scratch%xzcount = scount
         fft_scratch%yzcount = rcount

         ! Work out the correct displacements in the buffers
         sdispl(0) = 0
         rdispl(0) = 0
         DO ip = 1, np - 1
            sdispl(ip) = sdispl(ip - 1) + scount(ip - 1)
            rdispl(ip) = rdispl(ip - 1) + rcount(ip - 1)
         END DO

         fft_scratch%xzdispl = sdispl
         fft_scratch%yzdispl = rdispl

         icrs = 0
         DO ip = 0, np - 1
            IF (scount(ip) /= 0) icrs = icrs + 1
            IF (rcount(ip) /= 0) icrs = icrs + 1
         END DO
         CALL group%sum(icrs)
         fft_scratch%rsratio = REAL(icrs, KIND=dp)/(REAL(2*np, KIND=dp)*REAL(np, KIND=dp))

         fft_scratch%in = 1
      ELSE
         scount = fft_scratch%xzcount
         rcount = fft_scratch%yzcount
         sdispl = fft_scratch%xzdispl
         rdispl = fft_scratch%yzdispl
      END IF

! Now do the actual packing
      myx = fft_scratch%sizes%r_pos(1)
      myz = fft_scratch%sizes%r_pos(2)
      mp = p2p(my_pos)
      nz = bo(2, 3, mp) - bo(1, 3, mp) + 1
      nx = bo(2, 1, mp) - bo(1, 1, mp) + 1

!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(jj,ipl,ir,jx,jy,jz,ixx),&
!$OMP             SHARED(np,p2p,nray,yzp,zcor,myz,bo,mp),&
!$OMP             SHARED(alltoall_sgl,nx,scount,sdispl),&
!$OMP             SHARED(xzbuf,xzbuf_sgl,sb,nz)
      DO ip = 0, np - 1
         jj = 0
         ipl = p2p(ip)
         DO ir = 1, nray(ip)
            jz = yzp(2, ir, ip)
            IF (zcor(jz) == myz) THEN
               jj = jj + 1
               jy = yzp(1, ir, ip)
               jz = yzp(2, ir, ip) - bo(1, 3, mp) + 1
               IF (alltoall_sgl) THEN
                  DO jx = 0, nx - 1
                     ixx = jj + jx*scount(ipl)/nx
                     xzbuf_sgl(ixx + sdispl(ipl)) = CMPLX(sb(jy, jz + jx*nz), KIND=sp)
                  END DO
               ELSE
                  DO jx = 0, nx - 1
                     ixx = jj + jx*scount(ipl)/nx
                     xzbuf(ixx + sdispl(ipl)) = sb(jy, jz + jx*nz)
                  END DO
               END IF
            END IF
         END DO
      END DO
!$OMP END PARALLEL DO

      IF (alltoall_sgl) THEN
         CALL group%alltoall(xzbuf_sgl, scount, sdispl, yzbuf_sgl, rcount, rdispl)
      ELSE
         IF (fft_scratch%rsratio < ratio_sparse_alltoall) THEN
            CALL sparse_alltoall(xzbuf, scount, sdispl, yzbuf, rcount, rdispl, group)
         ELSE
            CALL group%alltoall(xzbuf, scount, sdispl, yzbuf, rcount, rdispl)
         END IF
      END IF

!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ipl,jj,nx,ir,jx,jy,jz),&
!$OMP             SHARED(p2p,pzcoord,bo,nray,my_pos,yzp),&
!$OMP             SHARED(rcount,rdispl,tb,yzbuf,zcor),&
!$OMP             SHARED(yzbuf_sgl,alltoall_sgl,np)
      DO ip = 0, np - 1
         IF (rcount(ip) == 0) CYCLE
         ipl = p2p(ip)
         jj = 0
         nx = bo(2, 1, ipl) - bo(1, 1, ipl) + 1
         DO ir = 1, nray(my_pos)
            jz = yzp(2, ir, my_pos)
            IF (zcor(jz) == pzcoord(ipl)) THEN
               jj = jj + 1
               jy = yzp(1, ir, my_pos)
               IF (alltoall_sgl) THEN
                  DO jx = 0, nx - 1
                     tb(ir, jx + bo(1, 1, ipl)) = yzbuf_sgl(rdispl(ip) + jj + jx*rcount(ip)/nx)
                  END DO
               ELSE
                  DO jx = 0, nx - 1
                     tb(ir, jx + bo(1, 1, ipl)) = yzbuf(rdispl(ip) + jj + jx*rcount(ip)/nx)
                  END DO
               END IF
            END IF
         END DO
      END DO
!$OMP END PARALLEL DO

      CALL timestop(handle)

   END SUBROUTINE xz_to_yz

! **************************************************************************************************
!> \brief ...
!> \param cin ...
!> \param boin ...
!> \param boout ...
!> \param sout ...
!> \param fft_scratch ...
!> \par History
!>      none
!> \author JGH (20-Jan-2001)
! **************************************************************************************************
   SUBROUTINE cube_transpose_1(cin, boin, boout, sout, fft_scratch)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: cin
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), &
         INTENT(IN)                                      :: boin, boout
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(OUT)                                     :: sout
      TYPE(fft_scratch_type), INTENT(IN)                 :: fft_scratch

      CHARACTER(len=*), PARAMETER                        :: routineN = 'cube_transpose_1'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: rbuf
      INTEGER                                            :: handle, ip, ipl, ir, is, ixy, iz, mip, &
                                                            mz, np, nx, ny, nz
      INTEGER, CONTIGUOUS, DIMENSION(:), POINTER         :: rcount, rdispl, scount, sdispl
      INTEGER, CONTIGUOUS, DIMENSION(:, :), POINTER      :: pgrid
      INTEGER, DIMENSION(2)                              :: dim, pos

      CALL timeset(routineN, handle)

      mip = fft_scratch%mip
      dim = fft_scratch%dim
      pos = fft_scratch%pos
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl
      pgrid => fft_scratch%pgcube
      np = DIM(2)

      nx = boin(2, 1, mip) - boin(1, 1, mip) + 1
      nz = boin(2, 3, mip) - boin(1, 3, mip) + 1

!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ipl,ny), &
!$OMP             SHARED(np,pgrid,boout,scount,sdispl,nx,nz)
      DO ip = 0, np - 1
         ipl = pgrid(ip, 2)
         ny = boout(2, 2, ipl) - boout(1, 2, ipl) + 1
         scount(ip) = nx*nz*ny
         sdispl(ip) = nx*nz*(boout(1, 2, ipl) - 1)
      END DO
!$OMP END PARALLEL DO
      ny = boout(2, 2, mip) - boout(1, 2, mip) + 1
      mz = MAXVAL(boin(2, 3, :) - boin(1, 3, :) + 1)
!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ipl,nz), &
!$OMP             SHARED(np,pgrid,boin,nx,ny,rcount,rdispl,mz)
      DO ip = 0, np - 1
         ipl = pgrid(ip, 2)
         nz = boin(2, 3, ipl) - boin(1, 3, ipl) + 1
         rcount(ip) = nx*nz*ny
         rdispl(ip) = nx*ny*mz*ip
      END DO
!$OMP END PARALLEL DO

      rbuf => fft_scratch%rbuf1

      CALL fft_scratch%cart_sub_comm(2)%alltoall(cin, scount, sdispl, rbuf, rcount, rdispl)

!$OMP PARALLEL DO DEFAULT(NONE) COLLAPSE(2) &
!$OMP             PRIVATE(ip,ipl,nz,iz,is,ir) &
!$OMP             SHARED(nx,ny,np,pgrid,boin,sout,rbuf)
      DO ixy = 1, nx*ny
         DO ip = 0, np - 1
            ipl = pgrid(ip, 2)
            nz = boin(2, 3, ipl) - boin(1, 3, ipl) + 1
            DO iz = 1, nz
               is = boin(1, 3, ipl) + iz - 1
               ir = iz + nz*(ixy - 1)
               sout(is, ixy) = rbuf(ir, ip)
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO

      CALL timestop(handle)

   END SUBROUTINE cube_transpose_1

! **************************************************************************************************
!> \brief ...
!> \param cin ...
!> \param boin ...
!> \param boout ...
!> \param sout ...
!> \param fft_scratch ...
! **************************************************************************************************
   SUBROUTINE cube_transpose_2(cin, boin, boout, sout, fft_scratch)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: cin
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), &
         INTENT(IN)                                      :: boin, boout
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(OUT)                                     :: sout
      TYPE(fft_scratch_type), INTENT(IN)                 :: fft_scratch

      CHARACTER(len=*), PARAMETER                        :: routineN = 'cube_transpose_2'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: rbuf
      INTEGER                                            :: handle, ip, ipl, ir, ixy, iz, mip, mz, &
                                                            np, nx, ny, nz
      INTEGER, CONTIGUOUS, DIMENSION(:), POINTER         :: rcount, rdispl, scount, sdispl
      INTEGER, CONTIGUOUS, DIMENSION(:, :), POINTER      :: pgrid
      INTEGER, DIMENSION(2)                              :: dim, pos
      TYPE(mp_comm_type)                                 :: sub_group

      CALL timeset(routineN, handle)

      sub_group = fft_scratch%cart_sub_comm(2)
      mip = fft_scratch%mip
      dim = fft_scratch%dim
      pos = fft_scratch%pos
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl
      pgrid => fft_scratch%pgcube
      np = DIM(2)

      nx = boin(2, 1, mip) - boin(1, 1, mip) + 1
      ny = boin(2, 2, mip) - boin(1, 2, mip) + 1
      mz = MAXVAL(boout(2, 3, :) - boout(1, 3, :) + 1)

      rbuf => fft_scratch%rbuf2

!$OMP PARALLEL DEFAULT(NONE), &
!$OMP          PRIVATE(ip,ipl,nz,iz,ir), &
!$OMP          SHARED(nx,ny,np,pgrid,boout,rbuf,cin,scount,sdispl,mz)
!$OMP DO COLLAPSE(2)
      DO ixy = 1, nx*ny
         DO ip = 0, np - 1
            ipl = pgrid(ip, 2)
            nz = boout(2, 3, ipl) - boout(1, 3, ipl) + 1
            DO iz = boout(1, 3, ipl), boout(2, 3, ipl)
               ir = iz - boout(1, 3, ipl) + 1 + (ixy - 1)*nz
               rbuf(ir, ip) = cin(iz, ixy)
            END DO
         END DO
      END DO
!$OMP END DO
!$OMP DO
      DO ip = 0, np - 1
         ipl = pgrid(ip, 2)
         nz = boout(2, 3, ipl) - boout(1, 3, ipl) + 1
         scount(ip) = nx*ny*nz
         sdispl(ip) = nx*ny*mz*ip
      END DO
!$OMP END DO
!$OMP END PARALLEL
      nz = boout(2, 3, mip) - boout(1, 3, mip) + 1
!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ipl,ny), &
!$OMP             SHARED(np,pgrid,boin,nx,nz,rcount,rdispl)
      DO ip = 0, np - 1
         ipl = pgrid(ip, 2)
         ny = boin(2, 2, ipl) - boin(1, 2, ipl) + 1
         rcount(ip) = nx*ny*nz
         rdispl(ip) = nx*nz*(boin(1, 2, ipl) - 1)
      END DO
!$OMP END PARALLEL DO

      CALL sub_group%alltoall(rbuf, scount, sdispl, sout, rcount, rdispl)

      CALL timestop(handle)

   END SUBROUTINE cube_transpose_2

! **************************************************************************************************
!> \brief ...
!> \param cin ...
!> \param boin ...
!> \param boout ...
!> \param sout ...
!> \param fft_scratch ...
! **************************************************************************************************
   SUBROUTINE cube_transpose_3(cin, boin, boout, sout, fft_scratch)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: cin
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), &
         INTENT(IN)                                      :: boin, boout
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(OUT)                                     :: sout
      TYPE(fft_scratch_type), INTENT(IN)                 :: fft_scratch

      CHARACTER(len=*), PARAMETER                        :: routineN = 'cube_transpose_3'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: rbuf
      INTEGER                                            :: handle, ip, ipl, ir, is, ixz, iy, lb, &
                                                            mip, my, my_id, np, num_threads, nx, &
                                                            ny, nz, ub
      INTEGER, CONTIGUOUS, DIMENSION(:), POINTER         :: rcount, rdispl, scount, sdispl
      INTEGER, CONTIGUOUS, DIMENSION(:, :), POINTER      :: pgrid
      INTEGER, DIMENSION(2)                              :: dim, pos
      TYPE(mp_comm_type)                                 :: sub_group

      CALL timeset(routineN, handle)

      sub_group = fft_scratch%cart_sub_comm(1)
      mip = fft_scratch%mip
      dim = fft_scratch%dim
      pos = fft_scratch%pos
      np = DIM(1)
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl
      pgrid => fft_scratch%pgcube

      ny = boin(2, 2, mip) - boin(1, 2, mip) + 1
      nz = boin(2, 3, mip) - boin(1, 3, mip) + 1
!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ipl, nx), &
!$OMP             SHARED(np,pgrid,boout,ny,nz,scount,sdispl)
      DO ip = 0, np - 1
         ipl = pgrid(ip, 1)
         nx = boout(2, 1, ipl) - boout(1, 1, ipl) + 1
         scount(ip) = nx*nz*ny
         sdispl(ip) = ny*nz*(boout(1, 1, ipl) - 1)
      END DO
!$OMP END PARALLEL DO
      nx = boout(2, 1, mip) - boout(1, 1, mip) + 1
      my = MAXVAL(boin(2, 2, :) - boin(1, 2, :) + 1)
!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ipl, ny), &
!$OMP             SHARED(np,pgrid,boin,nx,nz,my,rcount,rdispl)
      DO ip = 0, np - 1
         ipl = pgrid(ip, 1)
         ny = boin(2, 2, ipl) - boin(1, 2, ipl) + 1
         rcount(ip) = nx*nz*ny
         rdispl(ip) = nx*my*nz*ip
      END DO
!$OMP END PARALLEL DO

      rbuf => fft_scratch%rbuf3
      num_threads = 1
      my_id = 0
!$OMP PARALLEL DEFAULT(NONE), &
!$OMP          PRIVATE(NUM_THREADS, my_id, lb, ub) &
!$OMP          SHARED(rbuf)
!$    num_threads = MIN(omp_get_max_threads(), SIZE(rbuf, 2))
!$    my_id = omp_get_thread_num()
      IF (my_id < num_threads) THEN
         lb = (SIZE(rbuf, 2)*my_id)/num_threads
         ub = (SIZE(rbuf, 2)*(my_id + 1))/num_threads - 1
         rbuf(:, lb:ub) = 0.0_dp
      END IF
!$OMP END PARALLEL

      CALL sub_group%alltoall(cin, scount, sdispl, rbuf, rcount, rdispl)

!$OMP PARALLEL DO DEFAULT(NONE) COLLAPSE(2) &
!$OMP             PRIVATE(ip,ipl,ny,iy,is,ir) &
!$OMP             SHARED(nx,nz,np,pgrid,boin,rbuf,sout)
      DO ixz = 1, nx*nz
         DO ip = 0, np - 1
            ipl = pgrid(ip, 1)
            ny = boin(2, 2, ipl) - boin(1, 2, ipl) + 1
            DO iy = 1, ny
               is = boin(1, 2, ipl) + iy - 1
               ir = iy + ny*(ixz - 1)
               sout(is, ixz) = rbuf(ir, ip)
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO

      CALL timestop(handle)

   END SUBROUTINE cube_transpose_3

! **************************************************************************************************
!> \brief ...
!> \param cin ...
!> \param boin ...
!> \param boout ...
!> \param sout ...
!> \param fft_scratch ...
! **************************************************************************************************
   SUBROUTINE cube_transpose_4(cin, boin, boout, sout, fft_scratch)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: cin
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), &
         INTENT(IN)                                      :: boin, boout
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(OUT)                                     :: sout
      TYPE(fft_scratch_type), INTENT(IN)                 :: fft_scratch

      CHARACTER(len=*), PARAMETER                        :: routineN = 'cube_transpose_4'

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: rbuf
      INTEGER                                            :: handle, ip, ipl, ir, iy, izx, lb, mip, &
                                                            my, my_id, np, num_threads, nx, ny, &
                                                            nz, ub
      INTEGER, CONTIGUOUS, DIMENSION(:), POINTER         :: rcount, rdispl, scount, sdispl
      INTEGER, CONTIGUOUS, DIMENSION(:, :), POINTER      :: pgrid
      INTEGER, DIMENSION(2)                              :: dim, pos
      TYPE(mp_comm_type)                                 :: sub_group

      CALL timeset(routineN, handle)

      sub_group = fft_scratch%cart_sub_comm(1)
      mip = fft_scratch%mip
      dim = fft_scratch%dim
      pos = fft_scratch%pos
      np = DIM(1)
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl
      pgrid => fft_scratch%pgcube

      nx = boin(2, 1, mip) - boin(1, 1, mip) + 1
      nz = boin(2, 3, mip) - boin(1, 3, mip) + 1
      my = MAXVAL(boout(2, 2, :) - boout(1, 2, :) + 1)

      rbuf => fft_scratch%rbuf4
      num_threads = 1
      my_id = 0
!$OMP PARALLEL DEFAULT(NONE), &
!$OMP          PRIVATE(NUM_THREADS,my_id,lb,ub,ip,ipl,ny,iy,ir), &
!$OMP          SHARED(rbuf,nz,nx,np,pgrid,boout,cin,my,scount,sdispl)
!$    num_threads = MIN(omp_get_max_threads(), SIZE(rbuf, 2))
!$    my_id = omp_get_thread_num()
      IF (my_id < num_threads) THEN
         lb = (SIZE(rbuf, 2)*my_id)/num_threads
         ub = (SIZE(rbuf, 2)*(my_id + 1))/num_threads - 1
         rbuf(:, lb:ub) = 0.0_dp
      END IF
!$OMP BARRIER

!$OMP DO COLLAPSE(2)
      DO izx = 1, nz*nx
         DO ip = 0, np - 1
            ipl = pgrid(ip, 1)
            ny = boout(2, 2, ipl) - boout(1, 2, ipl) + 1
            DO iy = boout(1, 2, ipl), boout(2, 2, ipl)
               ir = iy - boout(1, 2, ipl) + 1 + (izx - 1)*ny
               rbuf(ir, ip) = cin(iy, izx)
            END DO
         END DO
      END DO
!$OMP END DO
!$OMP DO
      DO ip = 0, np - 1
         ipl = pgrid(ip, 1)
         ny = boout(2, 2, ipl) - boout(1, 2, ipl) + 1
         scount(ip) = nx*ny*nz
         sdispl(ip) = nx*nz*my*ip
      END DO
!$OMP END DO
!$OMP END PARALLEL
      ny = boout(2, 2, mip) - boout(1, 2, mip) + 1
!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ipl,nx), &
!$OMP             SHARED(np,pgrid,boin,rcount,rdispl,ny,nz)
      DO ip = 0, np - 1
         ipl = pgrid(ip, 1)
         nx = boin(2, 1, ipl) - boin(1, 1, ipl) + 1
         rcount(ip) = nx*ny*nz
         rdispl(ip) = ny*nz*(boin(1, 1, ipl) - 1)
      END DO
!$OMP END PARALLEL DO

      CALL sub_group%alltoall(rbuf, scount, sdispl, sout, rcount, rdispl)

      CALL timestop(handle)

   END SUBROUTINE cube_transpose_4

! **************************************************************************************************
!> \brief ...
!> \param cin ...
!> \param group ...
!> \param boin ...
!> \param boout ...
!> \param sout ...
!> \param fft_scratch ...
! **************************************************************************************************
   SUBROUTINE cube_transpose_5(cin, group, boin, boout, sout, fft_scratch)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: cin

      CLASS(mp_comm_type), INTENT(IN)                    :: group
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), INTENT(IN)           :: boin, boout
      COMPLEX(KIND=dp), DIMENSION(:, :), INTENT(OUT), CONTIGUOUS     :: sout
      TYPE(fft_scratch_type), INTENT(IN)                 :: fft_scratch

      CHARACTER(len=*), PARAMETER                        :: routineN = 'cube_transpose_5'

      COMPLEX(KIND=dp), DIMENSION(:, :), POINTER, CONTIGUOUS         :: rbuf
      INTEGER                                            :: handle, ip, ir, is, ixz, iy, lb, mip, &
                                                            my, my_id, np, num_threads, nx, ny, &
                                                            nz, ub
      INTEGER, DIMENSION(:), POINTER, CONTIGUOUS                     :: rcount, rdispl, scount, sdispl

      CALL timeset(routineN, handle)

      np = fft_scratch%sizes%numtask
      mip = fft_scratch%mip
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl

      ny = boin(2, 2, mip) - boin(1, 2, mip) + 1
      nz = boin(2, 3, mip) - boin(1, 3, mip) + 1
!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(nx), &
!$OMP             SHARED(np,boout,ny,nz,scount,sdispl)
      DO ip = 0, np - 1
         nx = boout(2, 1, ip) - boout(1, 1, ip) + 1
         scount(ip) = nx*nz*ny
         sdispl(ip) = ny*nz*(boout(1, 1, ip) - 1)
      END DO
!$OMP END PARALLEL DO
      nx = boout(2, 1, mip) - boout(1, 1, mip) + 1
      my = MAXVAL(boin(2, 2, :) - boin(1, 2, :) + 1)
!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(ny), &
!$OMP             SHARED(np,boin,nx,nz,rcount,rdispl,my)
      DO ip = 0, np - 1
         ny = boin(2, 2, ip) - boin(1, 2, ip) + 1
         rcount(ip) = nx*nz*ny
         rdispl(ip) = nx*my*nz*ip
      END DO
!$OMP END PARALLEL DO

      rbuf => fft_scratch%rbuf5
      num_threads = 1
      my_id = 0
!$OMP PARALLEL DEFAULT(NONE), &
!$OMP          PRIVATE(NUM_THREADS, my_id, lb, ub), &
!$OMP          SHARED(rbuf)
!$    num_threads = MIN(omp_get_max_threads(), SIZE(rbuf, 2))
!$    my_id = omp_get_thread_num()
      IF (my_id < num_threads) THEN
         lb = (SIZE(rbuf, 2)*my_id)/num_threads
         ub = (SIZE(rbuf, 2)*(my_id + 1))/num_threads - 1
         rbuf(:, lb:ub) = 0.0_dp
      END IF
!$OMP END PARALLEL

      CALL group%alltoall(cin, scount, sdispl, rbuf, rcount, rdispl)

!$OMP PARALLEL DO DEFAULT(NONE) COLLAPSE(2) &
!$OMP             PRIVATE(ip,ny,iy,is,ir) &
!$OMP             SHARED(nx,nz,np,boin,sout,rbuf)
      DO ixz = 1, nx*nz
         DO ip = 0, np - 1
            ny = boin(2, 2, ip) - boin(1, 2, ip) + 1
            DO iy = 1, ny
               is = boin(1, 2, ip) + iy - 1
               ir = iy + ny*(ixz - 1)
               sout(is, ixz) = rbuf(ir, ip)
            END DO
         END DO
      END DO
!$OMP END PARALLEL DO

      CALL timestop(handle)

   END SUBROUTINE cube_transpose_5

! **************************************************************************************************
!> \brief ...
!> \param cin ...
!> \param group ...
!> \param boin ...
!> \param boout ...
!> \param sout ...
!> \param fft_scratch ...
! **************************************************************************************************
   SUBROUTINE cube_transpose_6(cin, group, boin, boout, sout, fft_scratch)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         INTENT(IN)                                      :: cin

      CLASS(mp_comm_type), INTENT(IN)                    :: group
      INTEGER, CONTIGUOUS, DIMENSION(:, :, 0:), INTENT(IN)           :: boin, boout
      COMPLEX(KIND=dp), DIMENSION(:, :), INTENT(OUT), CONTIGUOUS     :: sout
      TYPE(fft_scratch_type), INTENT(IN)                 :: fft_scratch

      CHARACTER(len=*), PARAMETER                        :: routineN = 'cube_transpose_6'

      COMPLEX(KIND=dp), DIMENSION(:, :), POINTER, CONTIGUOUS         :: rbuf
      INTEGER                                            :: handle, ip, ir, iy, izx, lb, mip, my, &
                                                            my_id, np, num_threads, nx, ny, nz, ub
      INTEGER, DIMENSION(:), POINTER, CONTIGUOUS                     :: rcount, rdispl, scount, sdispl

      CALL timeset(routineN, handle)

      np = fft_scratch%sizes%numtask
      mip = fft_scratch%mip
      scount => fft_scratch%scount
      rcount => fft_scratch%rcount
      sdispl => fft_scratch%sdispl
      rdispl => fft_scratch%rdispl

      nx = boin(2, 1, mip) - boin(1, 1, mip) + 1
      nz = boin(2, 3, mip) - boin(1, 3, mip) + 1
      my = MAXVAL(boout(2, 2, :) - boout(1, 2, :) + 1)

      rbuf => fft_scratch%rbuf5
      num_threads = 1
      my_id = 0
!$OMP PARALLEL DEFAULT(NONE), &
!$OMP          PRIVATE(NUM_THREADS,my_id,lb,ub,ip,ny,iy,ir), &
!$OMP          SHARED(rbuf,nx,nz,np,boout,cin,my,scount,sdispl)
!$    num_threads = MIN(omp_get_max_threads(), SIZE(rbuf, 2))
!$    my_id = omp_get_thread_num()
      IF (my_id < num_threads) THEN
         lb = (SIZE(rbuf, 2)*my_id)/num_threads
         ub = (SIZE(rbuf, 2)*(my_id + 1))/num_threads - 1
         rbuf(:, lb:ub) = 0.0_dp
      END IF
!$OMP BARRIER

!$OMP DO COLLAPSE(2)
      DO izx = 1, nz*nx
         DO ip = 0, np - 1
            ny = boout(2, 2, ip) - boout(1, 2, ip) + 1
            DO iy = boout(1, 2, ip), boout(2, 2, ip)
               ir = iy - boout(1, 2, ip) + 1 + (izx - 1)*ny
               rbuf(ir, ip) = cin(iy, izx)
            END DO
         END DO
      END DO
!$OMP END DO
!$OMP DO
      DO ip = 0, np - 1
         ny = boout(2, 2, ip) - boout(1, 2, ip) + 1
         scount(ip) = nx*ny*nz
         sdispl(ip) = nx*nz*my*ip
      END DO
!$OMP END DO
!$OMP END PARALLEL
      ny = boout(2, 2, mip) - boout(1, 2, mip) + 1
!$OMP PARALLEL DO DEFAULT(NONE), &
!$OMP             PRIVATE(nx), &
!$OMP             SHARED(np,boin,rcount,rdispl,nz,ny)
      DO ip = 0, np - 1
         nx = boin(2, 1, ip) - boin(1, 1, ip) + 1
         rcount(ip) = nx*ny*nz
         rdispl(ip) = ny*nz*(boin(1, 1, ip) - 1)
      END DO
!$OMP END PARALLEL DO

      CALL group%alltoall(rbuf, scount, sdispl, sout, rcount, rdispl)

      CALL timestop(handle)

   END SUBROUTINE cube_transpose_6

! **************************************************************************************************
!> \brief ...
! **************************************************************************************************
   SUBROUTINE init_fft_scratch_pool()

      CALL release_fft_scratch_pool()

      ! Allocate first scratch and mark it as used
      ALLOCATE (fft_scratch_first)
      ALLOCATE (fft_scratch_first%fft_scratch)
      ! this is a very special scratch, it seems, we always keep it 'most - recent' so we will never delete it
      fft_scratch_first%fft_scratch%last_tick = HUGE(fft_scratch_first%fft_scratch%last_tick)

      init_fft_pool = init_fft_pool + 1

   END SUBROUTINE init_fft_scratch_pool

! **************************************************************************************************
!> \brief ...
!> \param fft_scratch ...
! **************************************************************************************************
   SUBROUTINE deallocate_fft_scratch_type(fft_scratch)
      TYPE(fft_scratch_type), INTENT(INOUT)    :: fft_scratch

#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
      INTEGER                   :: ierr
      COMPLEX(KIND=dp), POINTER :: dummy_ptr_z
#endif

      ! deallocate structures
      IF (ASSOCIATED(fft_scratch%ziptr)) THEN
         CALL fft_dealloc(fft_scratch%ziptr)
      END IF
      IF (ASSOCIATED(fft_scratch%zoptr)) THEN
         CALL fft_dealloc(fft_scratch%zoptr)
      END IF
      IF (ASSOCIATED(fft_scratch%p1buf)) THEN
         CALL fft_dealloc(fft_scratch%p1buf)
      END IF
      IF (ASSOCIATED(fft_scratch%p2buf)) THEN
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
         dummy_ptr_z => fft_scratch%p2buf(1, 1)
         ierr = offload_free_pinned_mem(c_loc(dummy_ptr_z))
#else
         CALL fft_dealloc(fft_scratch%p2buf)
#endif
      END IF
      IF (ASSOCIATED(fft_scratch%p3buf)) THEN
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
         dummy_ptr_z => fft_scratch%p3buf(1, 1)
         ierr = offload_free_pinned_mem(c_loc(dummy_ptr_z))
#else
         CALL fft_dealloc(fft_scratch%p3buf)
#endif
      END IF
      IF (ASSOCIATED(fft_scratch%p4buf)) THEN
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
         dummy_ptr_z => fft_scratch%p4buf(1, 1)
         ierr = offload_free_pinned_mem(c_loc(dummy_ptr_z))
#else
         CALL fft_dealloc(fft_scratch%p4buf)
#endif
      END IF
      IF (ASSOCIATED(fft_scratch%p5buf)) THEN
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
         dummy_ptr_z => fft_scratch%p5buf(1, 1)
         ierr = offload_free_pinned_mem(c_loc(dummy_ptr_z))
#else
         CALL fft_dealloc(fft_scratch%p5buf)
#endif
      END IF
      IF (ASSOCIATED(fft_scratch%p6buf)) THEN
         CALL fft_dealloc(fft_scratch%p6buf)
      END IF
      IF (ASSOCIATED(fft_scratch%p7buf)) THEN
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
         dummy_ptr_z => fft_scratch%p7buf(1, 1)
         ierr = offload_free_pinned_mem(c_loc(dummy_ptr_z))
#else
         CALL fft_dealloc(fft_scratch%p7buf)
#endif
      END IF
      IF (ASSOCIATED(fft_scratch%r1buf)) THEN
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
         dummy_ptr_z => fft_scratch%r1buf(1, 1)
         ierr = offload_free_pinned_mem(c_loc(dummy_ptr_z))
#else
         CALL fft_dealloc(fft_scratch%r1buf)
#endif
      END IF
      IF (ASSOCIATED(fft_scratch%r2buf)) THEN
         CALL fft_dealloc(fft_scratch%r2buf)
      END IF
      IF (ASSOCIATED(fft_scratch%tbuf)) THEN
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
         dummy_ptr_z => fft_scratch%tbuf(1, 1, 1)
         ierr = offload_free_pinned_mem(c_loc(dummy_ptr_z))
#else
         CALL fft_dealloc(fft_scratch%tbuf)
#endif
      END IF
      IF (ASSOCIATED(fft_scratch%a1buf)) THEN
         CALL fft_dealloc(fft_scratch%a1buf)
      END IF
      IF (ASSOCIATED(fft_scratch%a2buf)) THEN
         CALL fft_dealloc(fft_scratch%a2buf)
      END IF
      IF (ASSOCIATED(fft_scratch%a3buf)) THEN
         CALL fft_dealloc(fft_scratch%a3buf)
      END IF
      IF (ASSOCIATED(fft_scratch%a4buf)) THEN
         CALL fft_dealloc(fft_scratch%a4buf)
      END IF
      IF (ASSOCIATED(fft_scratch%a5buf)) THEN
         CALL fft_dealloc(fft_scratch%a5buf)
      END IF
      IF (ASSOCIATED(fft_scratch%a6buf)) THEN
         CALL fft_dealloc(fft_scratch%a6buf)
      END IF
      IF (ASSOCIATED(fft_scratch%scount)) THEN
         DEALLOCATE (fft_scratch%scount, fft_scratch%rcount, &
                     fft_scratch%sdispl, fft_scratch%rdispl)
      END IF
      IF (ASSOCIATED(fft_scratch%rr)) THEN
         DEALLOCATE (fft_scratch%rr)
      END IF
      IF (ASSOCIATED(fft_scratch%xzbuf)) THEN
         DEALLOCATE (fft_scratch%xzbuf)
      END IF
      IF (ASSOCIATED(fft_scratch%yzbuf)) THEN
         DEALLOCATE (fft_scratch%yzbuf)
      END IF
      IF (ASSOCIATED(fft_scratch%xzbuf_sgl)) THEN
         DEALLOCATE (fft_scratch%xzbuf_sgl)
      END IF
      IF (ASSOCIATED(fft_scratch%yzbuf_sgl)) THEN
         DEALLOCATE (fft_scratch%yzbuf_sgl)
      END IF
      IF (ASSOCIATED(fft_scratch%ss)) THEN
         DEALLOCATE (fft_scratch%ss)
      END IF
      IF (ASSOCIATED(fft_scratch%tt)) THEN
         DEALLOCATE (fft_scratch%tt)
      END IF
      IF (ASSOCIATED(fft_scratch%pgrid)) THEN
         DEALLOCATE (fft_scratch%pgrid)
      END IF
      IF (ASSOCIATED(fft_scratch%pgcube)) THEN
         DEALLOCATE (fft_scratch%pgcube)
      END IF
      IF (ASSOCIATED(fft_scratch%xcor)) THEN
         DEALLOCATE (fft_scratch%xcor, fft_scratch%zcor)
      END IF
      IF (ASSOCIATED(fft_scratch%pzcoord)) THEN
         DEALLOCATE (fft_scratch%pzcoord)
      END IF
      IF (ASSOCIATED(fft_scratch%xzcount)) THEN
         DEALLOCATE (fft_scratch%xzcount, fft_scratch%yzcount)
         DEALLOCATE (fft_scratch%xzdispl, fft_scratch%yzdispl)
         fft_scratch%in = 0
         fft_scratch%rsratio = 1._dp
      END IF
      IF (ASSOCIATED(fft_scratch%rbuf1)) THEN
         DEALLOCATE (fft_scratch%rbuf1)
      END IF
      IF (ASSOCIATED(fft_scratch%rbuf2)) THEN
         DEALLOCATE (fft_scratch%rbuf2)
      END IF
      IF (ASSOCIATED(fft_scratch%rbuf3)) THEN
         DEALLOCATE (fft_scratch%rbuf3)
      END IF
      IF (ASSOCIATED(fft_scratch%rbuf4)) THEN
         DEALLOCATE (fft_scratch%rbuf4)
      END IF
      IF (ASSOCIATED(fft_scratch%rbuf5)) THEN
         DEALLOCATE (fft_scratch%rbuf5)
      END IF
      IF (ASSOCIATED(fft_scratch%rbuf6)) THEN
         DEALLOCATE (fft_scratch%rbuf6)
      END IF

      IF (fft_scratch%cart_sub_comm(1) /= mp_comm_null) THEN
         CALL fft_scratch%cart_sub_comm(1)%free()
      END IF
      IF (fft_scratch%cart_sub_comm(2) /= mp_comm_null) THEN
         CALL fft_scratch%cart_sub_comm(2)%free()
      END IF

      CALL fft_destroy_plan(fft_scratch%fft_plan(1))
      CALL fft_destroy_plan(fft_scratch%fft_plan(2))
      CALL fft_destroy_plan(fft_scratch%fft_plan(3))
      CALL fft_destroy_plan(fft_scratch%fft_plan(4))
      CALL fft_destroy_plan(fft_scratch%fft_plan(5))
      CALL fft_destroy_plan(fft_scratch%fft_plan(6))

   END SUBROUTINE deallocate_fft_scratch_type

! **************************************************************************************************
!> \brief ...
! **************************************************************************************************
   SUBROUTINE release_fft_scratch_pool()
      TYPE(fft_scratch_pool_type), POINTER               :: fft_scratch, fft_scratch_current

!$    CPASSERT(.NOT. omp_in_parallel() .OR. 0 == omp_get_thread_num())

      IF (init_fft_pool == 0) NULLIFY (fft_scratch_first)

      fft_scratch => fft_scratch_first
      DO
         IF (ASSOCIATED(fft_scratch)) THEN
            fft_scratch_current => fft_scratch
            fft_scratch => fft_scratch_current%fft_scratch_next
            NULLIFY (fft_scratch_current%fft_scratch_next)

            CALL deallocate_fft_scratch_type(fft_scratch_current%fft_scratch)

            DEALLOCATE (fft_scratch_current%fft_scratch)
            DEALLOCATE (fft_scratch_current)
         ELSE
            EXIT
         END IF
      END DO

      init_fft_pool = 0
      CALL cp2k_mlir_pw_finalize()

   END SUBROUTINE release_fft_scratch_pool

! **************************************************************************************************
!> \brief ...
! **************************************************************************************************
   SUBROUTINE resize_fft_scratch_pool()

      INTEGER                                            :: last_tick, nscratch
      TYPE(fft_scratch_pool_type), POINTER               :: fft_scratch_current, fft_scratch_old

      nscratch = 0

      last_tick = HUGE(last_tick)
      NULLIFY (fft_scratch_old)

      ! start at the global pool, count, and find a deletion candidate
      fft_scratch_current => fft_scratch_first
      DO
         IF (ASSOCIATED(fft_scratch_current)) THEN
            nscratch = nscratch + 1
            ! is this a candidate for deletion (i.e. least recently used, and not in use)
            IF (.NOT. fft_scratch_current%fft_scratch%in_use) THEN
               IF (fft_scratch_current%fft_scratch%last_tick < last_tick) THEN
                  last_tick = fft_scratch_current%fft_scratch%last_tick
                  fft_scratch_old => fft_scratch_current
               END IF
            END IF
            fft_scratch_current => fft_scratch_current%fft_scratch_next
         ELSE
            EXIT
         END IF
      END DO

      ! we should delete a scratch
      IF (nscratch > fft_pool_scratch_limit) THEN
         ! note that we never deallocate the first (special) element of the list
         IF (ASSOCIATED(fft_scratch_old)) THEN
            fft_scratch_current => fft_scratch_first
            DO
               IF (ASSOCIATED(fft_scratch_current)) THEN
                  ! should we delete the next in the list?
                  IF (ASSOCIATED(fft_scratch_current%fft_scratch_next, fft_scratch_old)) THEN
                     ! fix the linked list
                     fft_scratch_current%fft_scratch_next => fft_scratch_old%fft_scratch_next

                     ! deallocate the element
                     CALL deallocate_fft_scratch_type(fft_scratch_old%fft_scratch)
                     DEALLOCATE (fft_scratch_old%fft_scratch)
                     DEALLOCATE (fft_scratch_old)

                  ELSE
                     fft_scratch_current => fft_scratch_current%fft_scratch_next
                  END IF
               ELSE
                  EXIT
               END IF
            END DO

         ELSE
            CPWARN("The number of the scratches exceeded the limit, but none could be deallocated")
         END IF
      END IF

   END SUBROUTINE resize_fft_scratch_pool

! **************************************************************************************************
!> \brief ...
!> \param fft_scratch ...
!> \param tf_type ...
!> \param n ...
!> \param fft_sizes ...
! **************************************************************************************************
   SUBROUTINE get_fft_scratch(fft_scratch, tf_type, n, fft_sizes)
      TYPE(fft_scratch_type), POINTER          :: fft_scratch
      INTEGER, INTENT(IN)                      :: tf_type
      INTEGER, DIMENSION(:), INTENT(IN)        :: n
      TYPE(fft_scratch_sizes), INTENT(IN), &
         OPTIONAL                              :: fft_sizes

      CHARACTER(len=*), PARAMETER :: routineN = 'get_fft_scratch'

      INTEGER :: coord(2), DIM(2), handle, i, ix, iz, lg, lmax, lsb, m1, m2, &
                 mcx2, mcy3, mcz1, mcz2, mg, mmax, mx1, mx2, my1, my3, mz1, mz2, mz3, &
                 nbx, nbz, nm, nmax, nmray, np, nx, ny, nyzray, nz, pitch, pos(2)
      INTEGER(KIND=int_8)                      :: lsb_8, max_int4, nm_8
      INTEGER, DIMENSION(3)                    :: pcoord
      LOGICAL                                  :: equal
      LOGICAL, DIMENSION(2)                    :: dims
      TYPE(fft_scratch_pool_type), POINTER     :: fft_scratch_current, &
                                                  fft_scratch_last, &
                                                  fft_scratch_new
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
      INTEGER                   :: ierr
      INTEGER(KIND=C_SIZE_T)    :: length
      TYPE(C_PTR)               :: cptr_r1buf, cptr_tbuf, &
                                   cptr_p2buf, cptr_p3buf, cptr_p4buf, cptr_p5buf, cptr_p7buf
#endif
      CALL timeset(routineN, handle)

      ! this is the place to check that the scratch_pool does not grow without limits
      ! before we add a new scratch check the size of the pool and release some of the list if needed
      CALL resize_fft_scratch_pool()

      ! get the required scratch
!$OMP ATOMIC
      tick_fft_pool = tick_fft_pool + 1
      fft_scratch_current => fft_scratch_first
      DO
         IF (ASSOCIATED(fft_scratch_current)) THEN
            IF (fft_scratch_current%fft_scratch%in_use) THEN
               fft_scratch_last => fft_scratch_current
               fft_scratch_current => fft_scratch_current%fft_scratch_next
               CYCLE
            END IF
            IF (tf_type /= fft_scratch_current%fft_scratch%tf_type) THEN
               fft_scratch_last => fft_scratch_current
               fft_scratch_current => fft_scratch_current%fft_scratch_next
               CYCLE
            END IF
            IF (.NOT. ALL(n == fft_scratch_current%fft_scratch%nfft)) THEN
               fft_scratch_last => fft_scratch_current
               fft_scratch_current => fft_scratch_current%fft_scratch_next
               CYCLE
            END IF
            IF (PRESENT(fft_sizes)) THEN
               IF (fft_sizes%rs_group /= fft_scratch_current%fft_scratch%group) THEN
                  fft_scratch_last => fft_scratch_current
                  fft_scratch_current => fft_scratch_current%fft_scratch_next
                  CYCLE
               END IF
               CALL is_equal(fft_sizes, fft_scratch_current%fft_scratch%sizes, equal)
               IF (.NOT. equal) THEN
                  fft_scratch_last => fft_scratch_current
                  fft_scratch_current => fft_scratch_current%fft_scratch_next
                  CYCLE
               END IF
            END IF
            ! Success
            fft_scratch => fft_scratch_current%fft_scratch
            fft_scratch_current%fft_scratch%in_use = .TRUE.
            EXIT
         ELSE
            ! We cannot find the scratch type in this pool
            ! Generate a new scratch set
            ALLOCATE (fft_scratch_new)
            ALLOCATE (fft_scratch_new%fft_scratch)

            IF (tf_type /= 400) THEN
               fft_scratch_new%fft_scratch%sizes = fft_sizes
               np = fft_sizes%numtask
               ALLOCATE (fft_scratch_new%fft_scratch%scount(0:np - 1), fft_scratch_new%fft_scratch%rcount(0:np - 1), &
                         fft_scratch_new%fft_scratch%sdispl(0:np - 1), fft_scratch_new%fft_scratch%rdispl(0:np - 1), &
                         fft_scratch_new%fft_scratch%pgcube(0:np - 1, 2))
            END IF

            SELECT CASE (tf_type)
            CASE DEFAULT
               CPABORT("Invalid scratch type.")
            CASE (100) ! fft3d_pb: full cube distribution
               CPASSERT(PRESENT(fft_sizes))
               mx1 = fft_sizes%mx1
               my1 = fft_sizes%my1
               mx2 = fft_sizes%mx2
               mz2 = fft_sizes%mz2
               my3 = fft_sizes%my3
               mz3 = fft_sizes%mz3
               CALL fft_alloc(fft_scratch_new%fft_scratch%a1buf, [mx1*my1, n(3)])
               CALL fft_alloc(fft_scratch_new%fft_scratch%a2buf, [n(3), mx1*my1])
               CALL fft_alloc(fft_scratch_new%fft_scratch%a3buf, [mx2*mz2, n(2)])
               CALL fft_alloc(fft_scratch_new%fft_scratch%a4buf, [n(2), mx2*mz2])
               CALL fft_alloc(fft_scratch_new%fft_scratch%a5buf, [my3*mz3, n(1)])
               CALL fft_alloc(fft_scratch_new%fft_scratch%a6buf, [n(1), my3*mz3])
               fft_scratch_new%fft_scratch%group = fft_sizes%rs_group

               dim = fft_sizes%rs_group%num_pe_cart
               pos = fft_sizes%rs_group%mepos_cart
               fft_scratch_new%fft_scratch%mip = fft_sizes%rs_group%mepos
               fft_scratch_new%fft_scratch%dim = dim
               fft_scratch_new%fft_scratch%pos = pos
               mcz1 = fft_sizes%mcz1
               mcx2 = fft_sizes%mcx2
               mcz2 = fft_sizes%mcz2
               mcy3 = fft_sizes%mcy3
               ALLOCATE (fft_scratch_new%fft_scratch%rbuf1(mx2*my1*mcz2, 0:DIM(2) - 1))
               ALLOCATE (fft_scratch_new%fft_scratch%rbuf2(mx1*my1*mcz2, 0:DIM(2) - 1))
               ALLOCATE (fft_scratch_new%fft_scratch%rbuf3(mx2*mz3*mcy3, 0:DIM(1) - 1))
               ALLOCATE (fft_scratch_new%fft_scratch%rbuf4(mx2*mz2*mcy3, 0:DIM(1) - 1))

               dims = [.TRUE., .FALSE.]
               CALL fft_scratch_new%fft_scratch%cart_sub_comm(1)%from_sub(fft_sizes%rs_group, dims)
               dims = [.FALSE., .TRUE.]
               CALL fft_scratch_new%fft_scratch%cart_sub_comm(2)%from_sub(fft_sizes%rs_group, dims)

               !initialise pgcube
               DO i = 0, DIM(1) - 1
                  coord = [i, pos(2)]
                  CALL fft_sizes%rs_group%rank_cart(coord, fft_scratch_new%fft_scratch%pgcube(i, 1))
               END DO
               DO i = 0, DIM(2) - 1
                  coord = [pos(1), i]
                  CALL fft_sizes%rs_group%rank_cart(coord, fft_scratch_new%fft_scratch%pgcube(i, 2))
               END DO

               !set up fft plans
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(1), fft_type, FWFFT, .TRUE., n(3), mx1*my1, &
                                        fft_scratch_new%fft_scratch%a1buf, fft_scratch_new%fft_scratch%a2buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(2), fft_type, FWFFT, .TRUE., n(2), mx2*mz2, &
                                        fft_scratch_new%fft_scratch%a3buf, fft_scratch_new%fft_scratch%a4buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(3), fft_type, FWFFT, .TRUE., n(1), my3*mz3, &
                                        fft_scratch_new%fft_scratch%a5buf, fft_scratch_new%fft_scratch%a6buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(4), fft_type, BWFFT, .TRUE., n(1), my3*mz3, &
                                        fft_scratch_new%fft_scratch%a6buf, fft_scratch_new%fft_scratch%a5buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(5), fft_type, BWFFT, .TRUE., n(2), mx2*mz2, &
                                        fft_scratch_new%fft_scratch%a4buf, fft_scratch_new%fft_scratch%a3buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(6), fft_type, BWFFT, .TRUE., n(3), mx1*my1, &
                                        fft_scratch_new%fft_scratch%a2buf, fft_scratch_new%fft_scratch%a1buf, fft_plan_style)

            CASE (101) ! fft3d_pb: full cube distribution (dim 1)
               CPASSERT(PRESENT(fft_sizes))
               mx1 = fft_sizes%mx1
               my1 = fft_sizes%my1
               mz1 = fft_sizes%mz1
               my3 = fft_sizes%my3
               mz3 = fft_sizes%mz3
               CALL fft_alloc(fft_scratch_new%fft_scratch%a1buf, [mx1*my1, n(3)])
               CALL fft_alloc(fft_scratch_new%fft_scratch%a2buf, [n(3), mx1*my1])
               fft_scratch_new%fft_scratch%group = fft_sizes%rs_group
               CALL fft_alloc(fft_scratch_new%fft_scratch%a3buf, [mx1*mz1, n(2)])
               CALL fft_alloc(fft_scratch_new%fft_scratch%a4buf, [n(2), mx1*mz1])
               CALL fft_alloc(fft_scratch_new%fft_scratch%a5buf, [my3*mz3, n(1)])
               CALL fft_alloc(fft_scratch_new%fft_scratch%a6buf, [n(1), my3*mz3])

               dim = fft_sizes%rs_group%num_pe_cart
               pos = fft_sizes%rs_group%mepos_cart
               fft_scratch_new%fft_scratch%mip = fft_sizes%rs_group%mepos
               fft_scratch_new%fft_scratch%dim = dim
               fft_scratch_new%fft_scratch%pos = pos
               mcy3 = fft_sizes%mcy3
               ALLOCATE (fft_scratch_new%fft_scratch%rbuf5(mx1*mz3*mcy3, 0:DIM(1) - 1))
               ALLOCATE (fft_scratch_new%fft_scratch%rbuf6(mx1*mz1*mcy3, 0:DIM(1) - 1))

               !set up fft plans
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(1), fft_type, FWFFT, .TRUE., n(3), mx1*my1, &
                                        fft_scratch_new%fft_scratch%a1buf, fft_scratch_new%fft_scratch%a3buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(2), fft_type, FWFFT, .TRUE., n(2), mx1*mz1, &
                                        fft_scratch_new%fft_scratch%a3buf, fft_scratch_new%fft_scratch%a4buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(3), fft_type, FWFFT, .TRUE., n(1), my3*mz3, &
                                        fft_scratch_new%fft_scratch%a5buf, fft_scratch_new%fft_scratch%a6buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(4), fft_type, BWFFT, .TRUE., n(1), my3*mz3, &
                                        fft_scratch_new%fft_scratch%a6buf, fft_scratch_new%fft_scratch%a5buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(5), fft_type, BWFFT, .TRUE., n(2), mx1*mz1, &
                                        fft_scratch_new%fft_scratch%a4buf, fft_scratch_new%fft_scratch%a3buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(6), fft_type, BWFFT, .TRUE., n(3), mx1*my1, &
                                        fft_scratch_new%fft_scratch%a3buf, fft_scratch_new%fft_scratch%a1buf, fft_plan_style)

            CASE (200) ! fft3d_ps: plane distribution
               CPASSERT(PRESENT(fft_sizes))
               nx = fft_sizes%nx
               ny = fft_sizes%ny
               nz = fft_sizes%nz
               mx2 = fft_sizes%mx2
               lmax = fft_sizes%lmax
               mmax = fft_sizes%mmax
               lg = fft_sizes%lg
               mg = fft_sizes%mg
               np = fft_sizes%numtask
               nmray = fft_sizes%nmray
               nyzray = fft_sizes%nyzray
               ! the x transforms see r1buf as (pitch, n(1)); rr holds the padded rays of each rank
               pitch = ray_pitch(nyzray, fft_sizes%ray_align)
               max_int4 = INT(HUGE(0), KIND=int_8)
               lsb_8 = MAX(INT(mmax, KIND=int_8)*INT(lmax, KIND=int_8), &
                           INT(pitch, KIND=int_8)*INT(n(1), KIND=int_8) + INT(mmax, KIND=int_8) - 1_int_8)/ &
                       INT(mmax, KIND=int_8)
               CPASSERT(lsb_8 <= max_int4)
               lsb = INT(lsb_8)
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
               length = INT(2*dp_size*MAX(mmax, 1)*MAX(lmax, 1), KIND=C_SIZE_T)
               ierr = offload_malloc_pinned_mem(cptr_r1buf, length)
               CPASSERT(ierr == 0)
               CALL c_f_pointer(cptr_r1buf, fft_scratch_new%fft_scratch%r1buf, [MAX(mmax, 1), MAX(lmax, 1)])
               length = INT(2*dp_size*MAX(ny, 1)*MAX(nz, 1)*MAX(nx, 1), KIND=C_SIZE_T)
               ierr = offload_malloc_pinned_mem(cptr_tbuf, length)
               CPASSERT(ierr == 0)
               CALL c_f_pointer(cptr_tbuf, fft_scratch_new%fft_scratch%tbuf, [MAX(ny, 1), MAX(nz, 1), MAX(nx, 1)])
#else
               CALL fft_alloc(fft_scratch_new%fft_scratch%r1buf, [mmax, lsb])
               CALL fft_alloc(fft_scratch_new%fft_scratch%tbuf, [ny, nz, nx])
#endif
               fft_scratch_new%fft_scratch%group = fft_sizes%rs_group
               CALL fft_alloc(fft_scratch_new%fft_scratch%r2buf, [lg, mg])
               nm_8 = INT(ray_pitch(nmray, fft_sizes%ray_align), KIND=int_8)*INT(mx2, KIND=int_8)
               CPASSERT(nm_8 <= max_int4)
               nm = INT(nm_8)
               IF (alltoall_sgl) THEN
                  ALLOCATE (fft_scratch_new%fft_scratch%ss(mmax, lmax))
                  ALLOCATE (fft_scratch_new%fft_scratch%tt(nm, 0:np - 1))
               ELSE
                  ALLOCATE (fft_scratch_new%fft_scratch%rr(nm, 0:np - 1))
               END IF

               !set up fft plans
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(1), fft_type, FWFFT, .TRUE., nz, nx*ny, &
                                        fft_scratch_new%fft_scratch%tbuf, fft_scratch_new%fft_scratch%r1buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(2), fft_type, FWFFT, .TRUE., ny, nx*nz, &
                                        fft_scratch_new%fft_scratch%r1buf, fft_scratch_new%fft_scratch%tbuf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(3), fft_type, FWFFT, .TRUE., n(1), nyzray, &
                                        fft_scratch_new%fft_scratch%r1buf, fft_scratch_new%fft_scratch%r2buf, fft_plan_style, &
                                        pitch=pitch)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(4), fft_type, BWFFT, .TRUE., n(1), nyzray, &
                                        fft_scratch_new%fft_scratch%r2buf, fft_scratch_new%fft_scratch%r1buf, fft_plan_style, &
                                        pitch=pitch)
               ! r2buf only stands in for gin while planning; execution always passes gin itself.
               CALL fft_dealloc(fft_scratch_new%fft_scratch%r2buf)
               NULLIFY (fft_scratch_new%fft_scratch%r2buf)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(5), fft_type, BWFFT, .TRUE., ny, nx*nz, &
                                        fft_scratch_new%fft_scratch%tbuf, fft_scratch_new%fft_scratch%r1buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(6), fft_type, BWFFT, .TRUE., nz, nx*ny, &
                                        fft_scratch_new%fft_scratch%r1buf, fft_scratch_new%fft_scratch%tbuf, fft_plan_style)

            CASE (300) ! fft3d_ps: block distribution
               CPASSERT(PRESENT(fft_sizes))
               mx1 = fft_sizes%mx1
               mx2 = fft_sizes%mx2
               my1 = fft_sizes%my1
               mz2 = fft_sizes%mz2
               mcx2 = fft_sizes%mcx2
               lg = fft_sizes%lg
               mg = fft_sizes%mg
               nmax = fft_sizes%nmax
               nmray = fft_sizes%nmray
               nyzray = fft_sizes%nyzray
               m1 = fft_sizes%r_dim(1)
               m2 = fft_sizes%r_dim(2)
               nbx = fft_sizes%nbx
               nbz = fft_sizes%nbz
               CALL fft_alloc(fft_scratch_new%fft_scratch%p1buf, [mx1*my1, n(3)])
               CALL fft_alloc(fft_scratch_new%fft_scratch%p6buf, [lg, mg])
#if defined(__OFFLOAD) && !defined(__NO_OFFLOAD_PW)
               length = INT(2*dp_size*MAX(n(3), 1)*MAX(mx1*my1, 1), KIND=C_SIZE_T)
               ierr = offload_malloc_pinned_mem(cptr_p2buf, length)
               CPASSERT(ierr == 0)
               CALL c_f_pointer(cptr_p2buf, fft_scratch_new%fft_scratch%p2buf, [MAX(n(3), 1), MAX(mx1*my1, 1)])
               length = INT(2*dp_size*MAX(mx2*mz2, 1)*MAX(n(2), 1), KIND=C_SIZE_T)
               ierr = offload_malloc_pinned_mem(cptr_p3buf, length)
               CPASSERT(ierr == 0)
               CALL c_f_pointer(cptr_p3buf, fft_scratch_new%fft_scratch%p3buf, [MAX(mx2*mz2, 1), MAX(n(2), 1)])
               length = INT(2*dp_size*MAX(n(2), 1)*MAX(mx2*mz2, 1), KIND=C_SIZE_T)
               ierr = offload_malloc_pinned_mem(cptr_p4buf, length)
               CPASSERT(ierr == 0)
               CALL c_f_pointer(cptr_p4buf, fft_scratch_new%fft_scratch%p4buf, [MAX(n(2), 1), MAX(mx2*mz2, 1)])
               length = INT(2*dp_size*MAX(nyzray, 1)*MAX(n(1), 1), KIND=C_SIZE_T)
               ierr = offload_malloc_pinned_mem(cptr_p5buf, length)
               CPASSERT(ierr == 0)
               CALL c_f_pointer(cptr_p5buf, fft_scratch_new%fft_scratch%p5buf, [MAX(nyzray, 1), MAX(n(1), 1)])
               length = INT(2*dp_size*MAX(mg, 1)*MAX(lg, 1), KIND=C_SIZE_T)
               ierr = offload_malloc_pinned_mem(cptr_p7buf, length)
               CPASSERT(ierr == 0)
               CALL c_f_pointer(cptr_p7buf, fft_scratch_new%fft_scratch%p7buf, [MAX(mg, 1), MAX(lg, 1)])
#else
               CALL fft_alloc(fft_scratch_new%fft_scratch%p2buf, [n(3), mx1*my1])
               CALL fft_alloc(fft_scratch_new%fft_scratch%p3buf, [mx2*mz2, n(2)])
               CALL fft_alloc(fft_scratch_new%fft_scratch%p4buf, [n(2), mx2*mz2])
               CALL fft_alloc(fft_scratch_new%fft_scratch%p5buf, [nyzray, n(1)])
               CALL fft_alloc(fft_scratch_new%fft_scratch%p7buf, [mg, lg])
#endif
               IF (alltoall_sgl) THEN
                  ALLOCATE (fft_scratch_new%fft_scratch%yzbuf_sgl(mg*lg))
                  ALLOCATE (fft_scratch_new%fft_scratch%xzbuf_sgl(n(2)*mx2*mz2))
               ELSE
                  ALLOCATE (fft_scratch_new%fft_scratch%yzbuf(mg*lg))
                  ALLOCATE (fft_scratch_new%fft_scratch%xzbuf(n(2)*mx2*mz2))
               END IF
               ALLOCATE (fft_scratch_new%fft_scratch%pgrid(0:m1 - 1, 0:m2 - 1))
               ALLOCATE (fft_scratch_new%fft_scratch%xcor(nbx))
               ALLOCATE (fft_scratch_new%fft_scratch%zcor(nbz))
               ALLOCATE (fft_scratch_new%fft_scratch%pzcoord(0:np - 1))
               ALLOCATE (fft_scratch_new%fft_scratch%xzcount(0:np - 1), &
                         fft_scratch_new%fft_scratch%yzcount(0:np - 1))
               ALLOCATE (fft_scratch_new%fft_scratch%xzdispl(0:np - 1), &
                         fft_scratch_new%fft_scratch%yzdispl(0:np - 1))
               fft_scratch_new%fft_scratch%group = fft_sizes%rs_group

               dim = fft_sizes%rs_group%num_pe_cart
               pos = fft_sizes%rs_group%mepos_cart
               fft_scratch_new%fft_scratch%mip = fft_sizes%rs_group%mepos
               fft_scratch_new%fft_scratch%dim = dim
               fft_scratch_new%fft_scratch%pos = pos
               mcz1 = fft_sizes%mcz1
               mcz2 = fft_sizes%mcz2
               ALLOCATE (fft_scratch_new%fft_scratch%rbuf1(mx2*my1*mcz2, 0:DIM(2) - 1))
               ALLOCATE (fft_scratch_new%fft_scratch%rbuf2(mx1*my1*mcz2, 0:DIM(2) - 1))

               dims = [.FALSE., .TRUE.]
               CALL fft_scratch_new%fft_scratch%cart_sub_comm(2)%from_sub(fft_sizes%rs_group, dims)

               !initialise pgcube
               DO i = 0, DIM(2) - 1
                  coord = [pos(1), i]
                  CALL fft_sizes%rs_group%rank_cart(coord, fft_scratch_new%fft_scratch%pgcube(i, 2))
               END DO

               !initialise pgrid
               DO ix = 0, m1 - 1
                  DO iz = 0, m2 - 1
                     coord = [ix, iz]
                     CALL fft_sizes%rs_group%rank_cart(coord, fft_scratch_new%fft_scratch%pgrid(ix, iz))
                  END DO
               END DO

               !initialise pzcoord
               DO i = 0, np - 1
                  CALL fft_sizes%rs_group%coords(i, pcoord)
                  fft_scratch_new%fft_scratch%pzcoord(i) = pcoord(2)
               END DO

               !set up fft plans
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(1), fft_type, FWFFT, .TRUE., n(3), mx1*my1, &
                                        fft_scratch_new%fft_scratch%p1buf, fft_scratch_new%fft_scratch%p2buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(2), fft_type, FWFFT, .TRUE., n(2), mx2*mz2, &
                                        fft_scratch_new%fft_scratch%p3buf, fft_scratch_new%fft_scratch%p4buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(3), fft_type, FWFFT, .TRUE., n(1), nyzray, &
                                        fft_scratch_new%fft_scratch%p5buf, fft_scratch_new%fft_scratch%p6buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(4), fft_type, BWFFT, .TRUE., n(1), nyzray, &
                                        fft_scratch_new%fft_scratch%p6buf, fft_scratch_new%fft_scratch%p7buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(5), fft_type, BWFFT, .TRUE., n(2), mx2*mz2, &
                                        fft_scratch_new%fft_scratch%p4buf, fft_scratch_new%fft_scratch%p3buf, fft_plan_style)
               CALL fft_create_plan_1dm(fft_scratch_new%fft_scratch%fft_plan(6), fft_type, BWFFT, .TRUE., n(3), mx1*my1, &
                                        fft_scratch_new%fft_scratch%p3buf, fft_scratch_new%fft_scratch%p1buf, fft_plan_style)

            CASE (400) ! serial FFT
               np = 0
               CALL fft_alloc(fft_scratch_new%fft_scratch%ziptr, n)
               CALL fft_alloc(fft_scratch_new%fft_scratch%zoptr, n)

               !in place plans
               CALL fft_create_plan_3d(fft_scratch_new%fft_scratch%fft_plan(1), fft_type, .TRUE., FWFFT, n, &
                                       fft_scratch_new%fft_scratch%ziptr, fft_scratch_new%fft_scratch%ziptr, fft_plan_style)
               CALL fft_create_plan_3d(fft_scratch_new%fft_scratch%fft_plan(2), fft_type, .TRUE., BWFFT, n, &
                                       fft_scratch_new%fft_scratch%ziptr, fft_scratch_new%fft_scratch%ziptr, fft_plan_style)
               ! out of place plans
               CALL fft_create_plan_3d(fft_scratch_new%fft_scratch%fft_plan(3), fft_type, .FALSE., FWFFT, n, &
                                       fft_scratch_new%fft_scratch%ziptr, fft_scratch_new%fft_scratch%zoptr, fft_plan_style)
               CALL fft_create_plan_3d(fft_scratch_new%fft_scratch%fft_plan(4), fft_type, .FALSE., BWFFT, n, &
                                       fft_scratch_new%fft_scratch%ziptr, fft_scratch_new%fft_scratch%zoptr, fft_plan_style)

            END SELECT

            NULLIFY (fft_scratch_new%fft_scratch_next)
            fft_scratch_new%fft_scratch%fft_scratch_id = &
               fft_scratch_last%fft_scratch%fft_scratch_id + 1
            fft_scratch_new%fft_scratch%in_use = .TRUE.
            fft_scratch_new%fft_scratch%nfft = n
            fft_scratch_last%fft_scratch_next => fft_scratch_new
            fft_scratch_new%fft_scratch%tf_type = tf_type
            fft_scratch => fft_scratch_new%fft_scratch
            EXIT

         END IF
      END DO

!$OMP ATOMIC READ
      fft_scratch%last_tick = tick_fft_pool

      CALL timestop(handle)

   END SUBROUTINE get_fft_scratch

! **************************************************************************************************
!> \brief ...
!> \param fft_scratch ...
! **************************************************************************************************
   SUBROUTINE release_fft_scratch(fft_scratch)

      TYPE(fft_scratch_type), POINTER                    :: fft_scratch

      INTEGER                                            :: scratch_id
      TYPE(fft_scratch_pool_type), POINTER               :: fft_scratch_current

      scratch_id = fft_scratch%fft_scratch_id

      fft_scratch_current => fft_scratch_first
      DO
         IF (ASSOCIATED(fft_scratch_current)) THEN
            IF (scratch_id == fft_scratch_current%fft_scratch%fft_scratch_id) THEN
               fft_scratch%in_use = .FALSE.
               NULLIFY (fft_scratch)
               EXIT
            END IF
            fft_scratch_current => fft_scratch_current%fft_scratch_next
         ELSE
            ! We cannot find the scratch type in this pool
            CPABORT("Invalid scratch type.")
            EXIT
         END IF
      END DO

   END SUBROUTINE release_fft_scratch

! **************************************************************************************************
!> \brief ...
!> \param rs ...
!> \param scount ...
!> \param sdispl ...
!> \param rq ...
!> \param rcount ...
!> \param rdispl ...
!> \param group ...
! **************************************************************************************************
   SUBROUTINE sparse_alltoall(rs, scount, sdispl, rq, rcount, rdispl, group)
      COMPLEX(KIND=dp), DIMENSION(:), POINTER            :: rs
      INTEGER, DIMENSION(:), POINTER                     :: scount, sdispl
      COMPLEX(KIND=dp), DIMENSION(:), POINTER            :: rq
      INTEGER, DIMENSION(:), POINTER                     :: rcount, rdispl

      CLASS(mp_comm_type), INTENT(IN)                    :: group

      COMPLEX(KIND=dp), DIMENSION(:), POINTER            :: msgin, msgout
      INTEGER                                            :: ip, n, nr, ns, pos
      TYPE(mp_request_type), ALLOCATABLE, DIMENSION(:)   :: rreq, sreq

      CALL group%sync()
      n = group%num_pe
      pos = group%mepos
      ALLOCATE (sreq(0:n - 1))
      ALLOCATE (rreq(0:n - 1))
      nr = 0
      DO ip = 0, n - 1
         IF (rcount(ip) == 0) CYCLE
         IF (ip == pos) CYCLE
         msgout => rq(rdispl(ip) + 1:rdispl(ip) + rcount(ip))
         CALL group%irecv(msgout, ip, rreq(nr))
         nr = nr + 1
      END DO
      ns = 0
      DO ip = 0, n - 1
         IF (scount(ip) == 0) CYCLE
         IF (ip == pos) CYCLE
         msgin => rs(sdispl(ip) + 1:sdispl(ip) + scount(ip))
         CALL group%isend(msgin, ip, sreq(ns))
         ns = ns + 1
      END DO
      IF (rcount(pos) /= 0) THEN
         IF (rcount(pos) /= scount(pos)) CPABORT("Invalid count.")
         rq(rdispl(pos) + 1:rdispl(pos) + rcount(pos)) = rs(sdispl(pos) + 1:sdispl(pos) + scount(pos))
      END IF
      CALL mp_waitall(sreq(0:ns - 1))
      CALL mp_waitall(rreq(0:nr - 1))
      DEALLOCATE (sreq)
      DEALLOCATE (rreq)
      CALL group%sync()

   END SUBROUTINE sparse_alltoall

! **************************************************************************************************
!> \brief  test data structures for equality. It is assumed that if they are
!>         different for one mpi task they are different for all (??)
!> \param fft_size_1 ...
!> \param fft_size_2 ...
!> \param equal ...
! **************************************************************************************************
   SUBROUTINE is_equal(fft_size_1, fft_size_2, equal)
      TYPE(fft_scratch_sizes)                            :: fft_size_1, fft_size_2
      LOGICAL                                            :: equal

      equal = .TRUE.

      equal = equal .AND. fft_size_1%nx == fft_size_2%nx
      equal = equal .AND. fft_size_1%ny == fft_size_2%ny
      equal = equal .AND. fft_size_1%nz == fft_size_2%nz

      equal = equal .AND. fft_size_1%lmax == fft_size_2%lmax
      equal = equal .AND. fft_size_1%mmax == fft_size_2%mmax
      equal = equal .AND. fft_size_1%nmax == fft_size_2%nmax

      equal = equal .AND. fft_size_1%mx1 == fft_size_2%mx1
      equal = equal .AND. fft_size_1%mx2 == fft_size_2%mx2
      equal = equal .AND. fft_size_1%mx3 == fft_size_2%mx3

      equal = equal .AND. fft_size_1%my1 == fft_size_2%my1
      equal = equal .AND. fft_size_1%my2 == fft_size_2%my2
      equal = equal .AND. fft_size_1%my3 == fft_size_2%my3

      equal = equal .AND. fft_size_1%mcz1 == fft_size_2%mcz1
      equal = equal .AND. fft_size_1%mcx2 == fft_size_2%mcx2
      equal = equal .AND. fft_size_1%mcz2 == fft_size_2%mcz2
      equal = equal .AND. fft_size_1%mcy3 == fft_size_2%mcy3

      equal = equal .AND. fft_size_1%lg == fft_size_2%lg
      equal = equal .AND. fft_size_1%mg == fft_size_2%mg

      equal = equal .AND. fft_size_1%nbx == fft_size_2%nbx
      equal = equal .AND. fft_size_1%nbz == fft_size_2%nbz

      equal = equal .AND. fft_size_1%nmray == fft_size_2%nmray
      equal = equal .AND. fft_size_1%nyzray == fft_size_2%nyzray
      equal = equal .AND. fft_size_1%ray_align == fft_size_2%ray_align

      equal = equal .AND. fft_size_1%rs_group == fft_size_2%rs_group

      equal = equal .AND. ALL(fft_size_1%g_pos == fft_size_2%g_pos)
      equal = equal .AND. ALL(fft_size_1%r_pos == fft_size_2%r_pos)
      equal = equal .AND. ALL(fft_size_1%r_dim == fft_size_2%r_dim)

      equal = equal .AND. fft_size_1%numtask == fft_size_2%numtask

   END SUBROUTINE is_equal

END MODULE fft_tools
