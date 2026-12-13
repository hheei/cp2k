!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

#include "cp2k_build_info.h"

! External procedures with explicit interfaces in cp2k_info. This file must
! not provide a module, since it is recompiled on each revision change.
FUNCTION compile_revision() RESULT(revision)
   IMPLICIT NONE
   CHARACTER(LEN=40) :: revision

   revision = __COMPILE_REVISION
END FUNCTION compile_revision

FUNCTION compile_date() RESULT(build_date)
   IMPLICIT NONE
   CHARACTER(LEN=50) :: build_date

   build_date = __COMPILE_DATE
END FUNCTION compile_date
