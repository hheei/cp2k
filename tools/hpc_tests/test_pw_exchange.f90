! SPDX-License-Identifier: GPL-2.0-or-later
! Run with a parallel MPI-3 CP2K build. Across domains only local teams
! may lease a window; the full communicator must fall back to native MPI.
PROGRAM test_pw_exchange
   USE ISO_C_BINDING, ONLY: C_INTPTR_T, C_LOC
   USE kinds, ONLY: dp, int_8
   USE mpi
   USE pw_exchange, ONLY: pw_exchange_type, pw_exchange_init, pw_exchange_destroy, &
                          pw_exchange_acquire, pw_exchange_sync, pw_exchange_release
   IMPLICIT NONE
   INTEGER :: comm, err, rank, local, local_rank, local_size, world_size

   CALL MPI_Init(err)
   CALL MPI_Comm_rank(MPI_COMM_WORLD, rank, err)
   CALL MPI_Comm_size(MPI_COMM_WORLD, world_size, err)
   CALL MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, local, err)
   CALL MPI_Comm_rank(local, local_rank, err)
   CALL MPI_Comm_size(local, local_size, err)
   CALL exercise(MPI_COMM_SELF)
   CALL exercise(local)
   IF (world_size > local_size) CALL check_fallback()
   ! Different team sizes and different rank ordering from the world.
   CALL MPI_Comm_split(local, MOD(local_rank, 2), -local_rank, comm, err)
   CALL exercise(comm)
   CALL MPI_Comm_free(comm, err)
   CALL MPI_Comm_free(local, err)
   IF (rank == 0) PRINT *, "PW exchange passed"
   CALL MPI_Finalize(err)
CONTAINS
   SUBROUTINE check_fallback()
      TYPE(pw_exchange_type), POINTER :: work
      COMPLEX(dp), CONTIGUOUS, POINTER :: buffer(:)

      NULLIFY (work)
      CALL pw_exchange_init(work, MPI_COMM_WORLD)
      CALL pw_exchange_acquire(work, 8_int_8, buffer)
      IF (ASSOCIATED(buffer)) ERROR STOP "window spans shared-memory domains"
      CALL pw_exchange_destroy(work)
   END SUBROUTINE check_fallback

   SUBROUTINE exercise(group)
      INTEGER, INTENT(IN) :: group
      INTEGER :: me, np, ierr, i
      INTEGER(C_INTPTR_T) :: address
      INTEGER(int_8) :: n
      TYPE(pw_exchange_type), POINTER :: work, other
      COMPLEX(dp), CONTIGUOUS, POINTER :: a(:), b(:)

      NULLIFY (work, other)
      CALL MPI_Comm_rank(group, me, ierr)
      CALL MPI_Comm_size(group, np, ierr)
      CALL pw_exchange_acquire(work, 1_int_8, a)
      IF (ASSOCIATED(a)) ERROR STOP "uninitialized grid"
      CALL pw_exchange_init(work, group)
      CALL pw_exchange_acquire(work, 0_int_8, a)
      IF (ASSOCIATED(a)) ERROR STOP "zero extent"
      CALL pw_exchange_acquire(work, HUGE(n), a)
      IF (ASSOCIATED(a)) ERROR STOP "byte overflow"
      CALL pw_exchange_acquire(work, 1_int_8 + me, a)
      IF (ASSOCIATED(a)) ERROR STOP "singleton or inconsistent extent"
      IF (np > 1) THEN
         n = np
         CALL pw_exchange_acquire(work, n, a)
         IF (.NOT. ASSOCIATED(a)) ERROR STOP "missing shared window"
         address = TRANSFER(C_LOC(a(1)), address)
         IF (MOD(address, 64_C_INTPTR_T) /= 0) ERROR STOP "alignment"
         CALL pw_exchange_acquire(work, n, b)
         IF (ASSOCIATED(b)) ERROR STOP "nested lease"
         CALL pw_exchange_init(other, group)
         CALL pw_exchange_acquire(other, n, b)
         IF (.NOT. ASSOCIATED(b)) ERROR STOP "independent window"
         a(me + 1) = CMPLX(me, -me, dp)
         b(me + 1) = CMPLX(-me, me, dp)
         CALL pw_exchange_sync(work)
         CALL pw_exchange_sync(other)
         DO i = 0, np - 1
            IF (ABS(a(i + 1) - CMPLX(i, -i, dp)) > 0) ERROR STOP "visibility"
            IF (ABS(a(i + 1) + b(i + 1)) > 0) ERROR STOP "aliased windows"
         END DO
         CALL pw_exchange_release(other, b)
         CALL pw_exchange_destroy(other)
         CALL pw_exchange_release(work, a)
         IF (ASSOCIATED(a)) ERROR STOP "stale view"
         ! One rank vetoes an otherwise valid request for the cached buffer.
         CALL pw_exchange_acquire(work, MERGE(0_int_8, n, me == np - 1), a)
         IF (ASSOCIATED(a)) ERROR STOP "ignored local veto"
         CALL pw_exchange_acquire(work, 1_int_8, a)
         IF (TRANSFER(C_LOC(a(1)), address) /= address) ERROR STOP "reuse"
         CALL pw_exchange_release(work, a)
         n = n + 4096
         CALL pw_exchange_acquire(work, n, a)
         IF (SIZE(a, KIND=int_8) /= n) ERROR STOP "growth"
         IF (me == np - 1) a(n) = CMPLX(2, 3, dp)
         CALL pw_exchange_sync(work)
         IF (ABS(a(n) - CMPLX(2, 3, dp)) > 0) ERROR STOP "idle readers"
         CALL pw_exchange_release(work, a)
      END IF
      CALL pw_exchange_destroy(work)
      IF (ASSOCIATED(work)) ERROR STOP "teardown"
   END SUBROUTINE exercise
END PROGRAM test_pw_exchange
