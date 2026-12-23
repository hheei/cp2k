!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Interface to cp_blas_threads.c, which lets BLAS use the OpenMP threads in ScaLAPACK calls
! **************************************************************************************************
MODULE cp_blas_threads_api
   USE ISO_C_BINDING,                   ONLY: C_INT
#include "../base/base_uses.f90"

   IMPLICIT NONE

   PRIVATE

   PUBLIC :: cp_blas_threads_setup, cp_blas_threads_raise, cp_blas_threads_restore

   INTERFACE
      FUNCTION cp_blas_threads_setup(enable) RESULT(nthreads) BIND(C, name="cp_blas_threads_setup")
         IMPORT :: C_INT
         INTEGER(KIND=C_INT), VALUE                         :: enable
         INTEGER(KIND=C_INT)                                :: nthreads
      END FUNCTION cp_blas_threads_setup
      SUBROUTINE cp_blas_threads_raise() BIND(C, name="cp_blas_threads_raise")
      END SUBROUTINE cp_blas_threads_raise
      SUBROUTINE cp_blas_threads_restore() BIND(C, name="cp_blas_threads_restore")
      END SUBROUTINE cp_blas_threads_restore
   END INTERFACE

END MODULE cp_blas_threads_api
