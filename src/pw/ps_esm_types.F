!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Types for the native 2+1D Effective Screening Medium (ESM) Poisson solver.
!>
!>        Separates immutable grid/operator metadata (host-built once, independent of voltage,
!>        time, or precision) from mutable single-owner execution workspace buffers. CPU-only
!>        builds carry zero offload dependencies.
!>
!>        Note on discrete operator definition (M1):
!>        ESM uses an explicit continuum spectral eigenvalue table lambda_z(m) = (pi*m/Lz)^2 for
!>        m = 1, ..., Nz together with the cell-centered DST-II/III basis
!>        S_m(t_j) = sin(pi*m*(j + 1/2)/Nz) at t_j = (j + 1/2)*dz in (0, Lz), corresponding to
!>        physical boundary planes z_left_cp2k = -dz/2 and z_right_cp2k = Lz - dz/2.
! **************************************************************************************************
MODULE ps_esm_types

   USE fft_api,                         ONLY: fft_deallocate
   USE kinds,                           ONLY: dp,&
                                              int_8
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'ps_esm_types'

   INTEGER, PARAMETER, PUBLIC :: ESM_BC_VAC_VAC = 1, &
                                 ESM_BC_MET_MET = 2, &
                                 ESM_BC_VAC_MET = 3, &
                                 ESM_BC_MET_VAC = 4

   INTEGER, PARAMETER, PUBLIC :: ESM_GCE_REF_LEFT = 1, &
                                 ESM_GCE_REF_RIGHT = 2

   PUBLIC :: ps_esm_parameters, &
             ps_esm_metadata_type, &
             ps_esm_workspace_type, &
             ps_esm_type, &
             ps_esm_release

! **************************************************************************************************
!> \brief Runtime parameters for ESM boundary conditions, electrode bias, and diagnostics.
! **************************************************************************************************
   TYPE :: ps_esm_parameters
      INTEGER                        :: bc = ESM_BC_VAC_VAC
      REAL(KIND=dp)                  :: v_left = 0.0_dp
      REAL(KIND=dp)                  :: v_right = 0.0_dp
      REAL(KIND=dp)                  :: osc_frac_left = 0.0_dp
      REAL(KIND=dp)                  :: osc_frac_right = 0.0_dp
      REAL(KIND=dp)                  :: freq_left = 0.0_dp
      REAL(KIND=dp)                  :: freq_right = 0.0_dp
      REAL(KIND=dp)                  :: phase_left = 0.0_dp
      REAL(KIND=dp)                  :: phase_right = 0.0_dp
      REAL(KIND=dp)                  :: time = 0.0_dp
      INTEGER                        :: gce_ref = ESM_GCE_REF_RIGHT
      REAL(KIND=dp)                  :: density_check_tol = 1.0E-5_dp
      LOGICAL                        :: density_check_abort = .FALSE.
   END TYPE ps_esm_parameters

! **************************************************************************************************
!> \brief Immutable ESM operator metadata (rebuilt only on grid, cell, MPI layout, or BC change).
! **************************************************************************************************
   TYPE :: ps_esm_metadata_type
      INTEGER                                            :: bc = ESM_BC_VAC_VAC
      INTEGER                                            :: nx = 0, ny = 0, nz = 0
      INTEGER                                            :: ng_tot = 0
      INTEGER                                            :: np = 0, mepos = 0
      INTEGER                                            :: my_columns = 0, my_planes = 0, my_gcols = 0
      INTEGER(KIND=int_8)                                :: total_npts = 0_int_8
      REAL(KIND=dp)                                      :: area = 0.0_dp
      REAL(KIND=dp)                                      :: lz = 0.0_dp
      REAL(KIND=dp)                                      :: dz = 0.0_dp
      REAL(KIND=dp)                                      :: dvol = 0.0_dp
      REAL(KIND=dp)                                      :: z_left_cp2k = 0.0_dp
      REAL(KIND=dp)                                      :: z_right_cp2k = 0.0_dp
      ! MPI partition tables across ranks 0:np-1
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: x_first, x_count, y_first, y_count
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: z_first, z_count
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: g_first, g_count
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: column_counts, column_displs
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: plane_counts, plane_displs
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: gplane_counts, gplane_displs
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: gcol_counts, gcol_displs
      ! Makhoul real-FFT DST-II/III tables (length nz / nz/2+1)
      INTEGER, ALLOCATABLE, DIMENSION(:)                 :: position
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: sign_z
      COMPLEX(KIND=dp), ALLOCATABLE, DIMENSION(:)        :: twiddle
      ! Explicit continuum spectral z-eigenvalue table: lambda_z(m) = (pi*m/Lz)^2, m = 1..nz
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:)           :: lambda_z
      ! Reciprocal in-plane metric & symmetrized Nyquist strain tensor: (nx/2 + 1, ny)
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: gxy2
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: k_xx, k_xy, k_yy
      ! Compact O(Nx*Ny) per-mode boundary update scalars for local g_par modes (no 3D s_left!)
      !   BC3/BC3L: m_coeff(1, ig_loc) = (2*pi/g)*(1 - exp(-2*g*Lz)) [4*pi*Lz at g=0]
      !   BC1:      m_coeff(1, ig_loc) = 2*pi/g, m_coeff(2, ig_loc) = exp(-g*Lz) [-2*pi*Lz at g=0]
      REAL(KIND=dp), ALLOCATABLE, DIMENSION(:, :)        :: m_coeff
   END TYPE ps_esm_metadata_type

! **************************************************************************************************
!> \brief Mutable single-owner workspace buffers (fft_api-aligned; reused directly for CPU MPI).
! **************************************************************************************************
   TYPE :: ps_esm_workspace_type
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER    :: planes => NULL()
      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:), POINTER :: gcols => NULL()
   END TYPE ps_esm_workspace_type

! **************************************************************************************************
!> \brief Top-level native ESM environment holding metadata, workspace, and per-solve diagnostics.
! **************************************************************************************************
   TYPE :: ps_esm_type
      TYPE(ps_esm_metadata_type)                         :: metadata = ps_esm_metadata_type()
      TYPE(ps_esm_workspace_type)                        :: work = ps_esm_workspace_type()
      REAL(KIND=dp)                                      :: ehartree = 0.0_dp
      REAL(KIND=dp)                                      :: electric_enthalpy = 0.0_dp
      REAL(KIND=dp)                                      :: e_hom = 0.0_dp
      REAL(KIND=dp)                                      :: e_bias = 0.0_dp
      REAL(KIND=dp)                                      :: slab_enthalpy = 0.0_dp
      REAL(KIND=dp)                                      :: omega_cap = 0.0_dp
      REAL(KIND=dp)                                      :: field_energy_full = 0.0_dp
      REAL(KIND=dp)                                      :: q_left = 0.0_dp
      REAL(KIND=dp)                                      :: q_right = 0.0_dp
      REAL(KIND=dp)                                      :: q_slab = 0.0_dp
      REAL(KIND=dp)                                      :: v_vac_left = 0.0_dp
      REAL(KIND=dp)                                      :: v_vac_right = 0.0_dp
      REAL(KIND=dp)                                      :: v_left_eff = 0.0_dp
      REAL(KIND=dp)                                      :: v_right_eff = 0.0_dp
      REAL(KIND=dp)                                      :: dv_left_dt = 0.0_dp
      REAL(KIND=dp)                                      :: dv_right_dt = 0.0_dp
      REAL(KIND=dp)                                      :: p_elec = 0.0_dp
      REAL(KIND=dp)                                      :: max_bnd_rho_e = 0.0_dp
      REAL(KIND=dp)                                      :: max_bnd_rho_core = 0.0_dp
   END TYPE ps_esm_type

CONTAINS

! **************************************************************************************************
!> \brief Idempotently release an ESM environment (workspace, metadata, and environment pointer).
!> \param esm_env ...
! **************************************************************************************************
   SUBROUTINE ps_esm_release(esm_env)
      TYPE(ps_esm_type), POINTER                         :: esm_env

      IF (.NOT. ASSOCIATED(esm_env)) RETURN

      IF (ASSOCIATED(esm_env%work%planes)) CALL fft_deallocate(esm_env%work%planes)
      IF (ASSOCIATED(esm_env%work%gcols)) CALL fft_deallocate(esm_env%work%gcols)

      IF (ALLOCATED(esm_env%metadata%x_first)) DEALLOCATE (esm_env%metadata%x_first)
      IF (ALLOCATED(esm_env%metadata%x_count)) DEALLOCATE (esm_env%metadata%x_count)
      IF (ALLOCATED(esm_env%metadata%y_first)) DEALLOCATE (esm_env%metadata%y_first)
      IF (ALLOCATED(esm_env%metadata%y_count)) DEALLOCATE (esm_env%metadata%y_count)
      IF (ALLOCATED(esm_env%metadata%z_first)) DEALLOCATE (esm_env%metadata%z_first)
      IF (ALLOCATED(esm_env%metadata%z_count)) DEALLOCATE (esm_env%metadata%z_count)
      IF (ALLOCATED(esm_env%metadata%g_first)) DEALLOCATE (esm_env%metadata%g_first)
      IF (ALLOCATED(esm_env%metadata%g_count)) DEALLOCATE (esm_env%metadata%g_count)
      IF (ALLOCATED(esm_env%metadata%column_counts)) DEALLOCATE (esm_env%metadata%column_counts)
      IF (ALLOCATED(esm_env%metadata%column_displs)) DEALLOCATE (esm_env%metadata%column_displs)
      IF (ALLOCATED(esm_env%metadata%plane_counts)) DEALLOCATE (esm_env%metadata%plane_counts)
      IF (ALLOCATED(esm_env%metadata%plane_displs)) DEALLOCATE (esm_env%metadata%plane_displs)
      IF (ALLOCATED(esm_env%metadata%gplane_counts)) DEALLOCATE (esm_env%metadata%gplane_counts)
      IF (ALLOCATED(esm_env%metadata%gplane_displs)) DEALLOCATE (esm_env%metadata%gplane_displs)
      IF (ALLOCATED(esm_env%metadata%gcol_counts)) DEALLOCATE (esm_env%metadata%gcol_counts)
      IF (ALLOCATED(esm_env%metadata%gcol_displs)) DEALLOCATE (esm_env%metadata%gcol_displs)
      IF (ALLOCATED(esm_env%metadata%position)) DEALLOCATE (esm_env%metadata%position)
      IF (ALLOCATED(esm_env%metadata%sign_z)) DEALLOCATE (esm_env%metadata%sign_z)
      IF (ALLOCATED(esm_env%metadata%twiddle)) DEALLOCATE (esm_env%metadata%twiddle)
      IF (ALLOCATED(esm_env%metadata%lambda_z)) DEALLOCATE (esm_env%metadata%lambda_z)
      IF (ALLOCATED(esm_env%metadata%gxy2)) DEALLOCATE (esm_env%metadata%gxy2)
      IF (ALLOCATED(esm_env%metadata%k_xx)) DEALLOCATE (esm_env%metadata%k_xx)
      IF (ALLOCATED(esm_env%metadata%k_xy)) DEALLOCATE (esm_env%metadata%k_xy)
      IF (ALLOCATED(esm_env%metadata%k_yy)) DEALLOCATE (esm_env%metadata%k_yy)
      IF (ALLOCATED(esm_env%metadata%m_coeff)) DEALLOCATE (esm_env%metadata%m_coeff)

      DEALLOCATE (esm_env)

   END SUBROUTINE ps_esm_release

END MODULE ps_esm_types
