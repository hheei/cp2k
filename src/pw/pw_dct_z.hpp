/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Zero-Expansion Cell-Centred Z-DCT (FFTW_REDFT10/01 + 2D-XY R2C/C2R)       */
/*----------------------------------------------------------------------------*/
#ifndef PW_DCT_Z_HPP
#define PW_DCT_Z_HPP

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Ensure/reuse a persistent cell-centred Z-DCT + 2D-XY inverse-Laplacian plan.
 * Returns opaque handle >= 0 on success, or -1 if unsupported / OOM.
 * MPI-agnostic: rank geometry is supplied by Fortran and MPI alltoallv
 * executes on the Fortran side using the borrowed buffer/count pointers. */
int32_t cp2k_pw_dct_z_plan_ensure(
    int32_t nx, int32_t ny, int32_t nz, int32_t np, int32_t my_pos,
    const int32_t *x_start, const int32_t *x_cnt, const int32_t *y_start,
    const int32_t *y_cnt, double lx, double ly, double lz, int32_t plan_style);

void cp2k_pw_dct_z_plan_release(int32_t handle);
void cp2k_pw_dct_z_finalize(void);

/* Borrow persistent send/recv buffers and MPI_Alltoallv count/displ arrays. */
int32_t cp2k_pw_dct_z_get_mpi_bufs(
    int32_t handle, double **send_buf, int64_t *send_len, double **recv_buf,
    int64_t *recv_len, const int32_t **scount, const int32_t **sdispl,
    const int32_t **rcount, const int32_t **rdispl);

/* Stage 1: Forward 1D FFTW_REDFT10(nz) along Z and pack into send_buf. */
void cp2k_pw_dct_z_stage1_fw(int32_t handle, const double *in_r3d);

/* Stage 2: Execute 2D-XY R2C -> scale/(g^2 * 2*nx*ny*nz) -> 2D-XY C2R
 * across local kz planes in recv_buf (or send_buf when np == 1). */
void cp2k_pw_dct_z_stage2_xy_solve(int32_t handle, double scale);

/* Stage 3: Unpack send_buf and execute inverse 1D FFTW_REDFT01(nz) into
 * out_r3d[0..nz-1]. */
void cp2k_pw_dct_z_stage3_bw(int32_t handle, double *out_r3d);

#ifdef __cplusplus
}
#endif

#endif /* PW_DCT_Z_HPP */
