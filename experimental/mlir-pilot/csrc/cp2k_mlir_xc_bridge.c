/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 3 GPW XC GGA C ABI Bridge                        */
/*  - Runtime switch CP2K_MLIR_XC=0|1 via shared cp2k_mlir_common.h           */
/*  - Dispatches 64-element chunks to Schedule-Library MLIR AOT kernels       */
/*  - Zero heap allocations; exact <64 scalar tails; MPI-dominant 1T/2T safe  */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_xc.h"
#include "cp2k_mlir_common.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#define XC_TILE 64
#define XC_OMP_MIN_CHUNKS 32 /* 2048 points: skip OMP fork on tiny grids */

/* AOT-compiled MLIR Schedule Library kernels (xc_gga_kernels_mlir.o) */
extern void xc_grad_norm_lsd_full_tile64(
    const double *ax, const double *ay, const double *az,
    const double *bx, const double *by, const double *bz,
    double *na, double *nb, double *nt,
    double *tx, double *ty, double *tz);

extern void xc_grad_norm_lsd_vdw_tile64(
    const double *ax, const double *ay, const double *az,
    const double *bx, const double *by, const double *bz,
    double *na, double *nb,
    double *tx, double *ty, double *tz);

extern void xc_grad_norm_lsd_pbe_tile64(
    const double *ax, const double *ay, const double *az,
    const double *bx, const double *by, const double *bz,
    double *na, double *nb, double *nt);

extern void xc_grad_norm_lsd_spin_tile64(
    const double *ax, const double *ay, const double *az,
    const double *bx, const double *by, const double *bz,
    double *na, double *nb);

extern void xc_grad_norm_rks_vdw_tile64(
    const double *dx, const double *dy, const double *dz,
    double *nt, double *tx, double *ty, double *tz);

extern void xc_grad_norm_rks_tile64(
    const double *dx, const double *dy, const double *dz,
    double *nt);

extern void xc_post_div_pack_spin_chunk64(
    const double *na, const double *nb, double cut,
    const double *dra, const double *drb,
    double *da, double *db, double *tmp_c);

extern void xc_post_div_pack_full_chunk64(
    const double *na, const double *nb, const double *nt, double cut,
    const double *dra, const double *drb,
    double *da, double *db, double *dt, double *tmp_c);

extern void xc_post_mul_pack_spin_tile64(
    const double *fa, const double *fb,
    const double *dra, const double *drb, double *tmp_c);

extern void xc_post_mul_pack_full_tile64(
    const double *fa, const double *fb, const double *ft,
    const double *dra, const double *drb, double *tmp_c);

extern void xc_post_div_scale_rks_tile64(
    const double *dt, const double *nt, double cut,
    double *dx, double *dy, double *dz);

extern void xc_ig_mul_ortho_over_tile64(
    const int32_t *g_hat, const double *z_in,
    int64_t dir_off, double b_dir, int32_t nyq, double *z_out);

extern void xc_ig_mul_ortho_accum_tile64(
    const int32_t *g_hat, const double *z_in,
    int64_t dir_off, double b_dir, int32_t nyq, double *z_out);

/* ============================================================================
 * 1. Runtime Control
 * ============================================================================ */
int32_t cp2k_mlir_xc_is_enabled(void) {
  return cp2k_mlir_parse_env_int("CP2K_MLIR_XC", 1) != 0 ? 1 : 0;
}

/* ============================================================================
 * 2. Pre-LibXC: Fused Gradient Norms + Total Gradient
 * ============================================================================ */
void cp2k_mlir_xc_grad_norm_lsd(
    int64_t n, int32_t has_nt, int32_t has_drho_tot,
    const double *ax, const double *ay, const double *az,
    const double *bx, const double *by, const double *bz,
    double *na, double *nb, double *nt,
    double *tx, double *ty, double *tz) {
  if (n <= 0)
    return;
  const int64_t n_chunks = n / XC_TILE;
  const int64_t n_vec = n_chunks * XC_TILE;

#ifdef _OPENMP
#pragma omp parallel if (n_chunks >= XC_OMP_MIN_CHUNKS)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t c0 = 0, c1 = n_chunks;
    cp2k_mlir_omp_chunk_bounds(n_chunks, tid, nthr, &c0, &c1);
#else
  {
    const int64_t c0 = 0, c1 = n_chunks;
#endif
    if (has_nt && has_drho_tot) {
      for (int64_t c = c0; c < c1; ++c) {
        const int64_t o = c * XC_TILE;
        xc_grad_norm_lsd_full_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                     bz + o, na + o, nb + o, nt + o, tx + o,
                                     ty + o, tz + o);
      }
    } else if (has_drho_tot) {
      for (int64_t c = c0; c < c1; ++c) {
        const int64_t o = c * XC_TILE;
        xc_grad_norm_lsd_vdw_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                    bz + o, na + o, nb + o, tx + o, ty + o,
                                    tz + o);
      }
    } else if (has_nt) {
      for (int64_t c = c0; c < c1; ++c) {
        const int64_t o = c * XC_TILE;
        xc_grad_norm_lsd_pbe_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                    bz + o, na + o, nb + o, nt + o);
      }
    } else {
      for (int64_t c = c0; c < c1; ++c) {
        const int64_t o = c * XC_TILE;
        xc_grad_norm_lsd_spin_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                     bz + o, na + o, nb + o);
      }
    }
  }

  for (int64_t i = n_vec; i < n; ++i) {
    const double vx = ax[i], vy = ay[i], vz = az[i];
    const double wx = bx[i], wy = by[i], wz = bz[i];
    na[i] = sqrt(vx * vx + vy * vy + vz * vz);
    nb[i] = sqrt(wx * wx + wy * wy + wz * wz);
    if (has_nt || has_drho_tot) {
      const double sx = vx + wx, sy = vy + wy, sz = vz + wz;
      if (has_nt)
        nt[i] = sqrt(sx * sx + sy * sy + sz * sz);
      if (has_drho_tot) {
        tx[i] = sx;
        ty[i] = sy;
        tz[i] = sz;
      }
    }
  }
}

void cp2k_mlir_xc_grad_norm_rks(
    int64_t n, int32_t has_drho_tot,
    const double *dx, const double *dy, const double *dz,
    double *nt, double *tx, double *ty, double *tz) {
  if (n <= 0)
    return;
  const int64_t n_chunks = n / XC_TILE;
  const int64_t n_vec = n_chunks * XC_TILE;

#ifdef _OPENMP
#pragma omp parallel if (n_chunks >= XC_OMP_MIN_CHUNKS)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t c0 = 0, c1 = n_chunks;
    cp2k_mlir_omp_chunk_bounds(n_chunks, tid, nthr, &c0, &c1);
#else
  {
    const int64_t c0 = 0, c1 = n_chunks;
#endif
    if (has_drho_tot) {
      for (int64_t c = c0; c < c1; ++c) {
        const int64_t o = c * XC_TILE;
        xc_grad_norm_rks_vdw_tile64(dx + o, dy + o, dz + o, nt + o, tx + o,
                                    ty + o, tz + o);
      }
    } else {
      for (int64_t c = c0; c < c1; ++c) {
        const int64_t o = c * XC_TILE;
        xc_grad_norm_rks_tile64(dx + o, dy + o, dz + o, nt + o);
      }
    }
  }

  for (int64_t i = n_vec; i < n; ++i) {
    const double vx = dx[i], vy = dy[i], vz = dz[i];
    nt[i] = sqrt(vx * vx + vy * vy + vz * vz);
    if (has_drho_tot) {
      tx[i] = vx;
      ty[i] = vy;
      tz[i] = vz;
    }
  }
}

/* ============================================================================
 * 3. Post-LibXC: Fused Normalization + Multiply + Spin-Pair Complex Pack / RKS
 * ============================================================================ */
void cp2k_mlir_xc_post_div_pack_lsd(
    int64_t n, int32_t is_first, int32_t has_tot, double drho_cutoff,
    double *da, const double *na,
    double *db, const double *nb,
    double *dt, const double *nt,
    const double *dra, const double *drb,
    double *tmp_c) {
  if (n <= 0)
    return;
  const int64_t n_chunks = n / XC_TILE;
  const int64_t n_vec = n_chunks * XC_TILE;

#ifdef _OPENMP
#pragma omp parallel if (n_chunks >= XC_OMP_MIN_CHUNKS)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t c0 = 0, c1 = n_chunks;
    cp2k_mlir_omp_chunk_bounds(n_chunks, tid, nthr, &c0, &c1);
#else
  {
    const int64_t c0 = 0, c1 = n_chunks;
#endif
    if (is_first) {
      if (has_tot) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * XC_TILE;
          xc_post_div_pack_full_chunk64(na + o, nb + o, nt + o, drho_cutoff,
                                        dra + o, drb + o, da + o, db + o,
                                        dt + o, tmp_c + 2 * o);
        }
      } else {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * XC_TILE;
          xc_post_div_pack_spin_chunk64(na + o, nb + o, drho_cutoff,
                                        dra + o, drb + o, da + o, db + o,
                                        tmp_c + 2 * o);
        }
      }
    } else {
      if (has_tot) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * XC_TILE;
          xc_post_mul_pack_full_tile64(da + o, db + o, dt + o, dra + o, drb + o,
                                       tmp_c + 2 * o);
        }
      } else {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * XC_TILE;
          xc_post_mul_pack_spin_tile64(da + o, db + o, dra + o, drb + o,
                                       tmp_c + 2 * o);
        }
      }
    }
  }

  for (int64_t i = n_vec; i < n; ++i) {
    double fa = da[i];
    double fb = db[i];
    if (is_first) {
      const double dena = (na[i] > drho_cutoff) ? na[i] : drho_cutoff;
      const double denb = (nb[i] > drho_cutoff) ? nb[i] : drho_cutoff;
      fa = -fa / dena;
      fb = -fb / denb;
      da[i] = fa;
      db[i] = fb;
    }
    const double va = dra[i], vb = drb[i];
    if (has_tot) {
      double ft = dt[i];
      if (is_first) {
        const double dent = (nt[i] > drho_cutoff) ? nt[i] : drho_cutoff;
        ft = -ft / dent;
        dt[i] = ft;
      }
      const double tt = ft * (va + vb);
      tmp_c[2 * i] = fa * va + tt;
      tmp_c[2 * i + 1] = fb * vb + tt;
    } else {
      tmp_c[2 * i] = fa * va;
      tmp_c[2 * i + 1] = fb * vb;
    }
  }
}

void cp2k_mlir_xc_post_div_scale_rks(
    int64_t n, double drho_cutoff,
    const double *dt, const double *nt,
    double *dx, double *dy, double *dz) {
  if (n <= 0)
    return;
  const int64_t n_chunks = n / XC_TILE;
  const int64_t n_vec = n_chunks * XC_TILE;

#ifdef _OPENMP
#pragma omp parallel if (n_chunks >= XC_OMP_MIN_CHUNKS)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t c0 = 0, c1 = n_chunks;
    cp2k_mlir_omp_chunk_bounds(n_chunks, tid, nthr, &c0, &c1);
#else
  {
    const int64_t c0 = 0, c1 = n_chunks;
#endif
    for (int64_t c = c0; c < c1; ++c) {
      const int64_t o = c * XC_TILE;
      xc_post_div_scale_rks_tile64(dt + o, nt + o, drho_cutoff, dx + o, dy + o,
                                   dz + o);
    }
  }

  for (int64_t i = n_vec; i < n; ++i) {
    const double den = (nt[i] > drho_cutoff) ? nt[i] : drho_cutoff;
    const double ft = -dt[i] / den;
    dx[i] *= ft;
    dy[i] *= ft;
    dz[i] *= ft;
  }
}

/* ============================================================================
 * 4. G-Space: Orthorhombic i*G Multiplication without g_vec Loads
 * ============================================================================ */
void cp2k_mlir_xc_ig_mul_ortho(
    int64_t ng, int32_t dir0, double b_dir, int32_t nyq,
    const int32_t *g_hat, const double *z_in, double *z_out, int32_t accum) {
  if (ng <= 0)
    return;
  const int64_t n_chunks = ng / XC_TILE;
  const int64_t n_vec = n_chunks * XC_TILE;
  const int64_t d64 = (int64_t)dir0;

#ifdef _OPENMP
#pragma omp parallel if (n_chunks >= XC_OMP_MIN_CHUNKS)
  {
    const int tid = omp_get_thread_num();
    const int nthr = omp_get_num_threads();
    int64_t c0 = 0, c1 = n_chunks;
    cp2k_mlir_omp_chunk_bounds(n_chunks, tid, nthr, &c0, &c1);
#else
  {
    const int64_t c0 = 0, c1 = n_chunks;
#endif
    if (accum) {
      for (int64_t c = c0; c < c1; ++c) {
        const int64_t o = c * XC_TILE;
        xc_ig_mul_ortho_accum_tile64(g_hat + 3 * o, z_in + 2 * o, d64, b_dir,
                                     nyq, z_out + 2 * o);
      }
    } else {
      for (int64_t c = c0; c < c1; ++c) {
        const int64_t o = c * XC_TILE;
        xc_ig_mul_ortho_over_tile64(g_hat + 3 * o, z_in + 2 * o, d64, b_dir,
                                    nyq, z_out + 2 * o);
      }
    }
  }

  for (int64_t i = n_vec; i < ng; ++i) {
    const int32_t k = g_hat[3 * i + dir0];
    const double g = (k == nyq) ? 0.0 : b_dir * (double)k;
    const double zr = z_in[2 * i];
    const double zi = z_in[2 * i + 1];
    if (accum) {
      z_out[2 * i] += -g * zi;
      z_out[2 * i + 1] += g * zr;
    } else {
      z_out[2 * i] = -g * zi;
      z_out[2 * i + 1] = g * zr;
    }
  }
}
