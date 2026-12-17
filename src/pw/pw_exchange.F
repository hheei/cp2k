!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Collective scratch for plane FFTs on one shared-memory domain.
!>        Owned by the grid communicator, independently of local FFT plan eviction.
! **************************************************************************************************
MODULE pw_exchange
   USE ISO_C_BINDING, ONLY: C_ASSOCIATED, C_F_POINTER, C_INT, C_INT64_T, C_NULL_PTR, C_PTR
   USE kinds, ONLY: dp, int_8
#include "../base/base_uses.f90"
   IMPLICIT NONE
   PRIVATE
   PUBLIC :: pw_exchange_type, pw_exchange_init, pw_exchange_destroy, &
             pw_exchange_acquire, pw_exchange_sync, pw_exchange_release

   TYPE pw_exchange_type
      PRIVATE
      INTEGER(C_INT) :: comm
      TYPE(C_PTR) :: handle = C_NULL_PTR
      LOGICAL :: initialized = .FALSE., leased = .FALSE.
   END TYPE

   INTERFACE
      FUNCTION create_workspace(comm) BIND(C, name="cp2k_pw_exchange_create") RESULT(handle)
         IMPORT :: C_INT, C_PTR
         INTEGER(C_INT), VALUE :: comm
         TYPE(C_PTR) :: handle
      END FUNCTION
      FUNCTION reserve_workspace(handle, n) BIND(C, name="cp2k_pw_exchange_reserve") RESULT(base)
         IMPORT :: C_INT64_T, C_PTR
         TYPE(C_PTR), VALUE :: handle
         INTEGER(C_INT64_T), VALUE :: n
         TYPE(C_PTR) :: base
      END FUNCTION
      SUBROUTINE sync_workspace(handle) BIND(C, name="cp2k_pw_exchange_sync")
         IMPORT :: C_PTR
         TYPE(C_PTR), VALUE :: handle
      END SUBROUTINE
      SUBROUTINE destroy_workspace(handle) BIND(C, name="cp2k_pw_exchange_destroy")
         IMPORT :: C_PTR
         TYPE(C_PTR), VALUE :: handle
      END SUBROUTINE
   END INTERFACE

CONTAINS

! **************************************************************************************************
!> \brief Borrow the communicator. Discover topology only on first use.
! **************************************************************************************************
   SUBROUTINE pw_exchange_init(work, comm)
      TYPE(pw_exchange_type), POINTER, INTENT(INOUT) :: work
      INTEGER, INTENT(IN) :: comm

      CPASSERT(.NOT. ASSOCIATED(work))
      ALLOCATE (work)
      work%comm = INT(comm, C_INT)
   END SUBROUTINE pw_exchange_init

! **************************************************************************************************
!> \brief All ranks request the same number of complex doubles. A null view
!>        selects the original MPI path, including for nested use of a grid.
! **************************************************************************************************
   SUBROUTINE pw_exchange_acquire(work, nelem, buffer)
      TYPE(pw_exchange_type), POINTER, INTENT(IN) :: work
      INTEGER(int_8), INTENT(IN) :: nelem
      COMPLEX(dp), CONTIGUOUS, POINTER, INTENT(OUT) :: buffer(:)
      TYPE(C_PTR) :: base

      NULLIFY (buffer)
      IF (.NOT. ASSOCIATED(work)) RETURN
      IF (work%leased) RETURN
      IF (.NOT. work%initialized) THEN
         work%handle = create_workspace(work%comm)
         work%initialized = .TRUE.
      END IF
      IF (.NOT. C_ASSOCIATED(work%handle)) RETURN
      base = reserve_workspace(work%handle, nelem)
      IF (.NOT. C_ASSOCIATED(base)) RETURN
      CALL C_F_POINTER(base, buffer, [nelem])
      work%leased = .TRUE.
   END SUBROUTINE pw_exchange_acquire

! **************************************************************************************************
!> \brief Publish completed writes or finish all readers before overwrite.
! **************************************************************************************************
   SUBROUTINE pw_exchange_sync(work)
      TYPE(pw_exchange_type), POINTER, INTENT(IN) :: work

      CPASSERT(work%leased)
      CALL sync_workspace(work%handle)
   END SUBROUTINE pw_exchange_sync

! **************************************************************************************************
!> \brief End a successful lease, retaining capacity for the next transform.
! **************************************************************************************************
   SUBROUTINE pw_exchange_release(work, buffer)
      TYPE(pw_exchange_type), POINTER, INTENT(IN) :: work
      COMPLEX(dp), CONTIGUOUS, POINTER, INTENT(INOUT) :: buffer(:)

      CPASSERT(ASSOCIATED(buffer))
      CALL pw_exchange_sync(work)
      NULLIFY (buffer)
      work%leased = .FALSE.
   END SUBROUTINE pw_exchange_release

! **************************************************************************************************
!> \brief Collective teardown before freeing the grid communicator.
! **************************************************************************************************
   SUBROUTINE pw_exchange_destroy(work)
      TYPE(pw_exchange_type), POINTER, INTENT(INOUT) :: work

      IF (.NOT. ASSOCIATED(work)) RETURN
      CPASSERT(.NOT. work%leased)
      IF (C_ASSOCIATED(work%handle)) CALL destroy_workspace(work%handle)
      DEALLOCATE (work)
   END SUBROUTINE pw_exchange_destroy
END MODULE pw_exchange
