/*----------------------------------------------------------------------------*/
/*  CP2K HPC — Distributed PW / FFT Standalone ASan + UBSan Legality Test    */
/*  Simulates np=4 distributed plane-decomposed MPI_Alltoallv in memory and   */
/*  validates every PW/FFT kernel bit-for-bit (<1e-12) against 3D FFTW3:      */
/*    1. HALFSPACE r3d <-> c1d (even, odd, mixed, spherical, non-Hermitian)   */
/*    2. Paired NS-FULLSPACE r3d <-> c1d (is_half=1, incl. anti-Hermitian!)   */
/*    3. Unpaired NS-FULLSPACE fallback (is_half=0, incl. anti-Hermitian!)    */
/*    4. Complex c3d <-> c1d (plane-local 2x1D C2C + B=8 X-FFT)               */
/*    5. Fused Ray-Space Spin-Paired XC Gradient & Divergence (C++20 kernels)  */
/*    6. C++20 G-space derive + RS<->PW 3D box/halo kernels + 0-leak finalize  */
/*----------------------------------------------------------------------------*/
#include "cp2k_pw_c_api.h"
#include "cp2k_xc_pw_c_api.h"

#include <fenv.h>
#include <fftw3.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NP 4
#define PW_HALFSPACE 211
#define PW_FULLSPACE 212
#define TWOPI 6.283185307179586476925286766559

static inline double accum_abs_err(double cur, double val, double ref) {
  if (!isfinite(cur) || !isfinite(val) || !isfinite(ref))
    return NAN;
  return fmax(cur, fabs(val - ref));
}

static double max_abs_diff(const double *a, const double *b, int64_t n) {
  double m = 0.0;
  for (int64_t i = 0; i < n; i++) {
    m = accum_abs_err(m, a[i], b[i]);
  }
  return m;
}

typedef struct {
  int32_t nx, ny, nz, grid_span, spherical;
  int32_t x_start[NP], x_cnt[NP];
  int32_t max_nray;
  int32_t nyzray[NP];
  int32_t *yzp; /* [NP * max_nray * 2] */
  int32_t ngpts[NP];
  int32_t *g_hat[NP]; /* [3 * ngpts[ip]] */
  int32_t handles[NP];
  int32_t is_half[NP];
  int32_t leased;
  void *rr[NP], *sb[NP];
  int64_t rr_len[NP], sb_len[NP];
  const int32_t *fw_sc[NP], *fw_sd[NP], *fw_rc[NP], *fw_rd[NP];
  const int32_t *bw_sc[NP], *bw_sd[NP], *bw_rc[NP], *bw_rd[NP];
} sim_grid_t;

static void build_sim_grid(sim_grid_t *g, int32_t grid_id, int32_t nx,
                           int32_t ny, int32_t nz, int32_t grid_span,
                           int32_t spherical, int32_t pair_full,
                           int32_t want_half) {
  memset(g, 0, sizeof(*g));
  g->nx = nx;
  g->ny = ny;
  g->nz = nz;
  g->grid_span = grid_span;
  g->spherical = spherical;

  int32_t cur = 0;
  for (int ip = 0; ip < NP; ip++) {
    int32_t cnt = nx / NP + (ip < (nx % NP) ? 1 : 0);
    g->x_start[ip] = cur;
    g->x_cnt[ip] = cnt;
    cur += cnt;
  }

  int32_t lbx = -(nx / 2), ubx = lbx + nx - 1;
  int32_t lby = -(ny / 2), uby = lby + ny - 1;
  int32_t lbz = -(nz / 2), ubz = lbz + nz - 1;
  double r2_cut = 0.22 * (double)(nx * nx + ny * ny + nz * nz) / 3.0;

  int32_t *owner = (int32_t *)malloc((size_t)(ny * nz) * sizeof(int32_t));
  int32_t *mask = (int32_t *)calloc((size_t)(ny * nz), sizeof(int32_t));
  for (int k = 0; k < ny * nz; k++)
    owner[k] = -1;

  /* Mark active (iy0, iz0) rays matching CP2K pw_grid_count + pw_grid_remap */
  for (int n = lbz; n <= (grid_span == PW_HALFSPACE ? 0 : ubz); n++) {
    int iz0 = (n >= 0) ? n : (n + nz);
    int izc = (iz0 == 0) ? 0 : (nz - iz0);
    for (int m = lby; m <= uby; m++) {
      int iy0 = (m >= 0) ? m : (m + ny);
      int iyc = (iy0 == 0) ? 0 : (ny - iy0);
      for (int l = lbx; l <= ubx; l++) {
        if (grid_span == PW_HALFSPACE && n == 0 && (m > 0 || (m == 0 && l > 0)))
          continue;
        if (spherical && (double)(l * l + m * m + n * n) > r2_cut)
          continue;
        mask[iz0 * ny + iy0]++;
        if (grid_span == PW_HALFSPACE)
          mask[izc * ny + iyc]++;
      }
    }
  }

  /* Distribute rays round-robin (paired if HALFSPACE or pair_full) */
  int rr = 0;
  for (int iz0 = 0; iz0 < nz; iz0++) {
    for (int iy0 = 0; iy0 < ny; iy0++) {
      if (mask[iz0 * ny + iy0] == 0 || owner[iz0 * ny + iy0] >= 0)
        continue;
      int ip = (rr++) % NP;
      owner[iz0 * ny + iy0] = ip;
      if (grid_span == PW_HALFSPACE || pair_full) {
        int iyc = (iy0 == 0) ? 0 : (ny - iy0);
        int izc = (iz0 == 0) ? 0 : (nz - iz0);
        if (mask[izc * ny + iyc] > 0)
          owner[izc * ny + iyc] = ip;
      }
    }
  }

  g->max_nray = 0;
  for (int ip = 0; ip < NP; ip++)
    g->nyzray[ip] = 0;
  for (int k = 0; k < ny * nz; k++) {
    if (owner[k] >= 0)
      g->nyzray[owner[k]]++;
  }
  for (int ip = 0; ip < NP; ip++) {
    if (g->nyzray[ip] > g->max_nray)
      g->max_nray = g->nyzray[ip];
  }
  g->yzp = (int32_t *)calloc((size_t)(NP * g->max_nray * 2), sizeof(int32_t));
  int cnt[NP] = {0};
  for (int iz0 = 0; iz0 < nz; iz0++) {
    for (int iy0 = 0; iy0 < ny; iy0++) {
      int ip = owner[iz0 * ny + iy0];
      if (ip >= 0) {
        int ir = cnt[ip]++;
        g->yzp[2 * (ip * g->max_nray + ir) + 0] = iy0 + 1;
        g->yzp[2 * (ip * g->max_nray + ir) + 1] = iz0 + 1;
      }
    }
  }

  /* Build g_hat per rank */
  for (int ip = 0; ip < NP; ip++) {
    int32_t cap = nx * ny * nz;
    g->g_hat[ip] = (int32_t *)malloc((size_t)(3 * cap) * sizeof(int32_t));
    int32_t ng = 0;
    for (int n = lbz; n <= (grid_span == PW_HALFSPACE ? 0 : ubz); n++) {
      int iz0 = (n >= 0) ? n : (n + nz);
      for (int m = lby; m <= uby; m++) {
        int iy0 = (m >= 0) ? m : (m + ny);
        if (owner[iz0 * ny + iy0] != ip)
          continue;
        for (int l = lbx; l <= ubx; l++) {
          if (grid_span == PW_HALFSPACE && n == 0 &&
              (m > 0 || (m == 0 && l > 0)))
            continue;
          if (spherical && (double)(l * l + m * m + n * n) > r2_cut)
            continue;
          g->g_hat[ip][3 * ng + 0] = l;
          g->g_hat[ip][3 * ng + 1] = m;
          g->g_hat[ip][3 * ng + 2] = n;
          ng++;
        }
      }
    }
    g->ngpts[ip] = ng;
  }

  for (int ip = 0; ip < NP; ip++) {
    g->handles[ip] = cp2k_hpc_pw_plan_ensure(
        grid_id * 10 + ip, nx, ny, nz, g->x_cnt[ip], NP, ip, g->max_nray,
        g->yzp, g->nyzray, g->x_start, g->x_cnt, grid_span, spherical,
        g->ngpts[ip], g->g_hat[ip], 1, want_half, &g->is_half[ip]);
    if (g->handles[ip] < 0) {
      fprintf(stderr, "FAIL: plan_ensure returned -1\n");
      exit(1);
    }
  }
  free(owner);
  free(mask);
}

static void sim_acquire_grid(sim_grid_t *g, int use_half, int need_yz) {
  if (g->leased) {
    fprintf(stderr, "FAIL: sim_acquire_grid called on already leased grid\n");
    exit(1);
  }
  for (int ip = 0; ip < NP; ip++) {
    int32_t rc = cp2k_hpc_pw_acquire_mpi_bufs(
        g->handles[ip], use_half, need_yz, &g->rr[ip], &g->rr_len[ip],
        &g->sb[ip], &g->sb_len[ip], &g->fw_sc[ip], &g->fw_sd[ip], &g->fw_rc[ip],
        &g->fw_rd[ip], &g->bw_sc[ip], &g->bw_sd[ip], &g->bw_rc[ip],
        &g->bw_rd[ip]);
    if (rc != 1 || !g->rr[ip] || !g->sb[ip] || !g->fw_sc[ip] || !g->fw_sd[ip] ||
        !g->fw_rc[ip] || !g->fw_rd[ip] || !g->bw_sc[ip] || !g->bw_sd[ip] ||
        !g->bw_rc[ip] || !g->bw_rd[ip]) {
      fprintf(stderr, "FAIL: sim_acquire_grid failed on rank %d\n", ip);
      exit(1);
    }
  }
  g->leased = 1;
}

static void sim_release_grid(sim_grid_t *g) {
  if (!g->leased)
    return;
  for (int ip = 0; ip < NP; ip++) {
    if (g->handles[ip] >= 0)
      cp2k_hpc_pw_release_mpi_bufs(g->handles[ip]);
    g->rr[ip] = NULL;
    g->sb[ip] = NULL;
    g->fw_sc[ip] = g->fw_sd[ip] = g->fw_rc[ip] = g->fw_rd[ip] = NULL;
    g->bw_sc[ip] = g->bw_sd[ip] = g->bw_rc[ip] = g->bw_rd[ip] = NULL;
  }
  g->leased = 0;
}

static void free_sim_grid(sim_grid_t *g) {
  sim_release_grid(g);
  for (int ip = 0; ip < NP; ip++) {
    if (g->handles[ip] >= 0) {
      cp2k_hpc_pw_plan_release(g->handles[ip]);
      g->handles[ip] = -1;
    }
  }
  free(g->yzp);
  for (int ip = 0; ip < NP; ip++)
    free(g->g_hat[ip]);
}

/* Simulate exact MPI_Alltoallv across NP ranks (dir=0: FW rr->sb, dir=1: BW
 * sb->rr) */
static void sim_alltoallv(const sim_grid_t *g, int use_half, int dir) {
  (void)use_half;
  if (!g->leased) {
    fprintf(stderr, "FAIL: sim_alltoallv called without active MPI lease\n");
    exit(1);
  }
  for (int src = 0; src < NP; src++) {
    for (int dst = 0; dst < NP; dst++) {
      if (dir == 0) {
        if (g->fw_sc[src][dst] != g->fw_rc[dst][src]) {
          fprintf(stderr, "FAIL: FW count mismatch %d vs %d\n",
                  g->fw_sc[src][dst], g->fw_rc[dst][src]);
          exit(1);
        }
        memcpy((fftw_complex *)g->sb[dst] + g->fw_rd[dst][src],
               (const fftw_complex *)g->rr[src] + g->fw_sd[src][dst],
               (size_t)g->fw_sc[src][dst] * sizeof(fftw_complex));
      } else {
        if (g->bw_sc[src][dst] != g->bw_rc[dst][src]) {
          fprintf(stderr, "FAIL: BW count mismatch %d vs %d\n",
                  g->bw_sc[src][dst], g->bw_rc[dst][src]);
          exit(1);
        }
        memcpy((fftw_complex *)g->rr[dst] + g->bw_rd[dst][src],
               (const fftw_complex *)g->sb[src] + g->bw_sd[src][dst],
               (size_t)g->bw_sc[src][dst] * sizeof(fftw_complex));
      }
    }
  }
}

/* All simulated ranks bind the same window. Each loop over ranks completes
 * before the next stage, standing in for the shared-window synchronization. */
static void *sim_acquire_owner(sim_grid_t *g) {
  const int64_t n = cp2k_hpc_pw_owner_nelem(g->handles[0], 1);
  if (n <= 0 || n % 4 != 0) {
    fprintf(stderr, "FAIL: invalid shared window extent\n");
    exit(1);
  }
  void *base = aligned_alloc(64, (size_t)n * sizeof(fftw_complex));
  for (int ip = 0; ip < NP; ++ip) {
    const int h = g->handles[ip];
    if (!base || cp2k_hpc_pw_owner_nelem(h, 1) != n ||
        cp2k_hpc_pw_owner_nelem(h, 2) != 0 ||
        cp2k_hpc_pw_bind_owner_buf(h, 1, (char *)base + 16, n) ||
        cp2k_hpc_pw_bind_owner_buf(h, 1, base, n - 1) ||
        !cp2k_hpc_pw_bind_owner_buf(h, 1, base, n) ||
        cp2k_hpc_pw_bind_owner_buf(h, 1, base, n)) {
      fprintf(stderr, "FAIL: shared owner binding on rank %d\n", ip);
      exit(1);
    }
  }
  g->leased = 1;
  return base;
}

static void test_real_transport(const char *label, int grid_id, int nx, int ny,
                                int nz, int grid_span, int spherical,
                                int pair_full, int want_half, int owner) {
  sim_grid_t g;
  build_sim_grid(&g, grid_id, nx, ny, nz, grid_span, spherical, pair_full,
                 want_half);
  void *window = NULL;
  if (owner)
    window = sim_acquire_owner(&g);
  else
    sim_acquire_grid(&g, g.is_half[0], 1);
  const int64_t ntot = (int64_t)nx * ny * nz;
  const double scale = 1.0 / (double)ntot;

  /* 1. Build real 3D field & compute reference 3D FFTW3 (note row-major C
   * [iz][iy][ix]) */
  double *r_full = (double *)malloc((size_t)ntot * sizeof(double));
  fftw_complex *c_in = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  fftw_complex *c_ref = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  for (int iz = 0; iz < nz; iz++)
    for (int iy = 0; iy < ny; iy++)
      for (int ix = 0; ix < nx; ix++) {
        int64_t idx = ((int64_t)iz * ny + iy) * nx + ix;
        double v = sin(0.31 * ix + 0.17 * iy - 0.23 * iz) +
                   0.4 * cos(0.7 * ix * iy + 0.11 * iz);
        r_full[idx] = v;
        c_in[idx][0] = v;
        c_in[idx][1] = 0.0;
      }
  fftw_plan p3fw =
      fftw_plan_dft_3d(nz, ny, nx, c_in, c_ref, FFTW_FORWARD, FFTW_ESTIMATE);
  fftw_execute(p3fw);

  /* Split r_full into rank slabs & run distributed PW FWFFT */
  double *r_loc[NP], *pw_loc[NP];
  for (int ip = 0; ip < NP; ip++) {
    int nxl = g.x_cnt[ip];
    r_loc[ip] =
        (double *)malloc((size_t)((int64_t)nxl * ny * nz) * sizeof(double));
    for (int iz = 0; iz < nz; iz++)
      for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nxl; ix++)
          r_loc[ip][((int64_t)iz * ny + iy) * nxl + ix] =
              r_full[((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix)];
    pw_loc[ip] = (double *)calloc(
        (size_t)(2 * (g.ngpts[ip] > 0 ? g.ngpts[ip] : 1)), sizeof(double));
    cp2k_hpc_pw_r3d_yz_fw_pack(g.handles[ip], r_loc[ip]);
  }
  if (!owner)
    sim_alltoallv(&g, g.is_half[0], 0);
  double fw_err = 0.0;
  for (int ip = 0; ip < NP; ip++) {
    cp2k_hpc_pw_r3d_x_fw_gather(g.handles[ip], scale, pw_loc[ip]);
    for (int k = 0; k < g.ngpts[ip]; k++) {
      int l = g.g_hat[ip][3 * k + 0], m = g.g_hat[ip][3 * k + 1],
          n = g.g_hat[ip][3 * k + 2];
      int lx0 = (l >= 0) ? l : (l + nx);
      int iy0 = (m >= 0) ? m : (m + ny);
      int iz0 = (n >= 0) ? n : (n + nz);
      int64_t ref_i = ((int64_t)iz0 * ny + iy0) * nx + lx0;
      double er = fabs(pw_loc[ip][2 * k + 0] - scale * c_ref[ref_i][0]);
      double ei = fabs(pw_loc[ip][2 * k + 1] - scale * c_ref[ref_i][1]);
      if (er > fw_err)
        fw_err = er;
      if (ei > fw_err)
        fw_err = ei;
    }
  }

  /* 2. Test BWFFT on ARBITRARY NON-HERMITIAN input (incl. anti-Hermitian
   * Nyquist modes!) */
  memset(c_in, 0, (size_t)ntot * sizeof(fftw_complex));
  for (int ip = 0; ip < NP; ip++) {
    for (int k = 0; k < g.ngpts[ip]; k++) {
      int l = g.g_hat[ip][3 * k + 0], m = g.g_hat[ip][3 * k + 1],
          n = g.g_hat[ip][3 * k + 2];
      /* Deliberately non-Hermitian with non-zero Im on Nyquist & corners! */
      double vr = cos(0.19 * l - 0.27 * m + 0.13 * n);
      double vi = sin(0.29 * l + 0.11 * m - 0.37 * n) + 0.35;
      pw_loc[ip][2 * k + 0] = vr;
      pw_loc[ip][2 * k + 1] = vi;
      int lx0 = (l >= 0) ? l : (l + nx);
      int iy0 = (m >= 0) ? m : (m + ny);
      int iz0 = (n >= 0) ? n : (n + nz);
      c_in[((int64_t)iz0 * ny + iy0) * nx + lx0][0] = vr;
      c_in[((int64_t)iz0 * ny + iy0) * nx + lx0][1] = vi;
    }
  }
  if (grid_span == PW_HALFSPACE) {
    /* Match CP2K pw_scatter_p pass 2 (neg overwrites with conj) */
    for (int ip = 0; ip < NP; ip++) {
      for (int k = 0; k < g.ngpts[ip]; k++) {
        int l = g.g_hat[ip][3 * k + 0], m = g.g_hat[ip][3 * k + 1],
            n = g.g_hat[ip][3 * k + 2];
        int lx0 = (l >= 0) ? l : (l + nx), lxc = (lx0 == 0) ? 0 : (nx - lx0);
        int iy0 = (m >= 0) ? m : (m + ny), iyc = (iy0 == 0) ? 0 : (ny - iy0);
        int iz0 = (n >= 0) ? n : (n + nz), izc = (iz0 == 0) ? 0 : (nz - iz0);
        c_in[((int64_t)izc * ny + iyc) * nx + lxc][0] = pw_loc[ip][2 * k + 0];
        c_in[((int64_t)izc * ny + iyc) * nx + lxc][1] = -pw_loc[ip][2 * k + 1];
      }
    }
  }
  fftw_plan p3bw =
      fftw_plan_dft_3d(nz, ny, nx, c_in, c_ref, FFTW_BACKWARD, FFTW_ESTIMATE);
  fftw_execute(p3bw);

  for (int ip = 0; ip < NP; ip++) {
    cp2k_hpc_pw_r3d_scatter_x_bw(g.handles[ip], pw_loc[ip]);
  }
  if (!owner)
    sim_alltoallv(&g, g.is_half[0], 1);
  double bw_err = 0.0;
  for (int ip = 0; ip < NP; ip++) {
    int nxl = g.x_cnt[ip];
    memset(r_loc[ip], 0, (size_t)((int64_t)nxl * ny * nz) * sizeof(double));
    cp2k_hpc_pw_r3d_yz_bw_unpack(g.handles[ip], r_loc[ip]);
    for (int iz = 0; iz < nz; iz++)
      for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nxl; ix++) {
          int64_t ref_i = ((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix);
          double got = r_loc[ip][((int64_t)iz * ny + iy) * nxl + ix];
          double err = fabs(got - c_ref[ref_i][0]);
          if (err > bw_err)
            bw_err = err;
        }
  }

  double bw_rel = bw_err * scale;
  printf("[%-38s] is_half=%d owner=%d | fw_err=%.3e | bw_nonherm_rel=%.3e\n",
         label, g.is_half[0], owner, fw_err, bw_rel);
  if (fw_err > 1e-13 || bw_rel > 1e-13) {
    fprintf(stderr, "FAIL: tolerance exceeded for %s\n", label);
    exit(1);
  }

  fftw_destroy_plan(p3fw);
  fftw_destroy_plan(p3bw);
  fftw_free(c_in);
  fftw_free(c_ref);
  free(r_full);
  for (int ip = 0; ip < NP; ip++) {
    free(r_loc[ip]);
    free(pw_loc[ip]);
  }
  free_sim_grid(&g);
  free(window);
}

static void test_real_case(const char *label, int grid_id, int nx, int ny,
                           int nz, int grid_span, int spherical, int pair_full,
                           int want_half) {
  test_real_transport(label, grid_id, nx, ny, nz, grid_span, spherical,
                      pair_full, want_half, 0);
  if (want_half && pair_full)
    test_real_transport(label, grid_id, nx, ny, nz, grid_span, spherical,
                        pair_full, want_half, 1);
}

static void test_complex_and_ray_xc(int grid_id, int nx, int ny, int nz) {
  sim_grid_t g;
  build_sim_grid(&g, grid_id, nx, ny, nz, PW_FULLSPACE, 0, 1, 1);
  sim_acquire_grid(&g, 0, 2);
  const int64_t ntot = (int64_t)nx * ny * nz;
  const double scale = 1.0 / (double)ntot;
  const double b[3] = {TWOPI / 11.3, TWOPI / 12.7, TWOPI / 15.1};
  const int32_t nyq[3] = {
      (nx % 2 == 0) ? -(nx / 2) : INT32_MAX,
      (ny % 2 == 0) ? -(ny / 2) : INT32_MAX,
      (nz % 2 == 0) ? -(nz / 2) : INT32_MAX,
  };

  double *ra_full = (double *)malloc((size_t)ntot * sizeof(double));
  double *rb_full = (double *)malloc((size_t)ntot * sizeof(double));
  fftw_complex *c_in = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  fftw_complex *c_hat = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  fftw_complex *c_tmp = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  fftw_complex *c_out = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  for (int64_t i = 0; i < ntot; i++) {
    ra_full[i] = sin(0.13 * i) + 0.5 * cos(0.07 * i);
    rb_full[i] = cos(0.17 * i) - 0.3 * sin(0.11 * i);
    c_in[i][0] = ra_full[i];
    c_in[i][1] = rb_full[i];
  }
  fftw_plan p3fw =
      fftw_plan_dft_3d(nz, ny, nx, c_in, c_hat, FFTW_FORWARD, FFTW_ESTIMATE);
  fftw_plan p3bw =
      fftw_plan_dft_3d(nz, ny, nx, c_tmp, c_out, FFTW_BACKWARD, FFTW_ESTIMATE);
  fftw_execute(p3fw);

  /* Split ra/rb into rank slabs & run fused Ray-Space Spin-Paired Gradient */
  double *ra_loc[NP], *rb_loc[NP], *da_loc[NP], *db_loc[NP];
  for (int ip = 0; ip < NP; ip++) {
    int nxl = g.x_cnt[ip];
    int64_t np_loc = (int64_t)nxl * ny * nz;
    ra_loc[ip] = (double *)malloc((size_t)np_loc * sizeof(double));
    rb_loc[ip] = (double *)malloc((size_t)np_loc * sizeof(double));
    da_loc[ip] = (double *)calloc((size_t)np_loc, sizeof(double));
    db_loc[ip] = (double *)calloc((size_t)np_loc, sizeof(double));
    for (int iz = 0; iz < nz; iz++)
      for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nxl; ix++) {
          int64_t fi = ((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix);
          int64_t li = ((int64_t)iz * ny + iy) * nxl + ix;
          ra_loc[ip][li] = ra_full[fi];
          rb_loc[ip][li] = rb_full[fi];
        }
    cp2k_hpc_pw_pair_yz_fw_pack(g.handles[ip], ra_loc[ip], rb_loc[ip], 1.0,
                                 1.0);
  }
  sim_alltoallv(&g, 0, 0);
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_ray_x_fw_store(g.handles[ip], scale);

  double grad_err = 0.0;
  for (int dir0 = 0; dir0 < 3; dir0++) {
    /* Reference 3D Nyquist-safe derivative along dir0 */
    for (int iz0 = 0; iz0 < nz; iz0++) {
      int n = (iz0 <= (nz - 1) / 2) ? iz0 : (iz0 - nz);
      for (int iy0 = 0; iy0 < ny; iy0++) {
        int m = (iy0 <= (ny - 1) / 2) ? iy0 : (iy0 - ny);
        for (int lx0 = 0; lx0 < nx; lx0++) {
          int l = (lx0 <= (nx - 1) / 2) ? lx0 : (lx0 - nx);
          int k = (dir0 == 0) ? l : (dir0 == 1 ? m : n);
          double gv = (k == nyq[dir0]) ? 0.0 : (b[dir0] * (double)k);
          int64_t idx = ((int64_t)iz0 * ny + iy0) * nx + lx0;
          c_tmp[idx][0] = -scale * gv * c_hat[idx][1];
          c_tmp[idx][1] = scale * gv * c_hat[idx][0];
        }
      }
    }
    fftw_execute(p3bw);

    for (int ip = 0; ip < NP; ip++) {
      cp2k_hpc_pw_ray_derive_x_bw(g.handles[ip], dir0, b[dir0], nyq[dir0]);
    }
    sim_alltoallv(&g, 0, 1);
    for (int ip = 0; ip < NP; ip++) {
      cp2k_hpc_pw_pair_yz_bw_unpack(g.handles[ip], da_loc[ip], db_loc[ip], 0);
      int nxl = g.x_cnt[ip];
      for (int iz = 0; iz < nz; iz++)
        for (int iy = 0; iy < ny; iy++)
          for (int ix = 0; ix < nxl; ix++) {
            int64_t fi = ((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix);
            int64_t li = ((int64_t)iz * ny + iy) * nxl + ix;
            double ea = fabs(da_loc[ip][li] - c_out[fi][0]);
            double eb = fabs(db_loc[ip][li] - c_out[fi][1]);
            if (ea > grad_err)
              grad_err = ea;
            if (eb > grad_err)
              grad_err = eb;
          }
    }
  }

  /* Test Fused Ray-Space Divergence (sum_{dir=0..2} d/dx_dir (-ra - i*rb)) */
  memset(c_tmp, 0, (size_t)ntot * sizeof(fftw_complex));
  for (int dir0 = 0; dir0 < 3; dir0++) {
    for (int64_t i = 0; i < ntot; i++) {
      c_in[i][0] = -ra_full[i] * (dir0 + 1);
      c_in[i][1] = -rb_full[i] * (dir0 + 2);
    }
    fftw_execute(p3fw);
    for (int iz0 = 0; iz0 < nz; iz0++) {
      int n = (iz0 <= (nz - 1) / 2) ? iz0 : (iz0 - nz);
      for (int iy0 = 0; iy0 < ny; iy0++) {
        int m = (iy0 <= (ny - 1) / 2) ? iy0 : (iy0 - ny);
        for (int lx0 = 0; lx0 < nx; lx0++) {
          int l = (lx0 <= (nx - 1) / 2) ? lx0 : (lx0 - nx);
          int k = (dir0 == 0) ? l : (dir0 == 1 ? m : n);
          double gv = (k == nyq[dir0]) ? 0.0 : (b[dir0] * (double)k);
          int64_t idx = ((int64_t)iz0 * ny + iy0) * nx + lx0;
          c_tmp[idx][0] += -scale * gv * c_hat[idx][1];
          c_tmp[idx][1] += scale * gv * c_hat[idx][0];
        }
      }
    }
    for (int ip = 0; ip < NP; ip++) {
      cp2k_hpc_pw_pair_yz_fw_pack(g.handles[ip], ra_loc[ip], rb_loc[ip],
                                   -(double)(dir0 + 1), -(double)(dir0 + 2));
    }
    sim_alltoallv(&g, 0, 0);
    for (int ip = 0; ip < NP; ip++) {
      cp2k_hpc_pw_ray_x_fw_derive_accum(g.handles[ip], dir0, b[dir0],
                                         nyq[dir0], scale, dir0 > 0 ? 1 : 0);
    }
  }
  fftw_execute(p3bw);
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_ray_x_bw_from_store(g.handles[ip]);
  sim_alltoallv(&g, 0, 1);
  double div_err = 0.0;
  for (int ip = 0; ip < NP; ip++) {
    int nxl = g.x_cnt[ip];
    int64_t np_loc = (int64_t)nxl * ny * nz;
    for (int64_t i = 0; i < np_loc; i++) {
      da_loc[ip][i] = 1.25;
      db_loc[ip][i] = -0.75;
    }
    cp2k_hpc_pw_pair_yz_bw_unpack(g.handles[ip], da_loc[ip], db_loc[ip], 1);
    for (int iz = 0; iz < nz; iz++)
      for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nxl; ix++) {
          int64_t fi = ((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix);
          int64_t li = ((int64_t)iz * ny + iy) * nxl + ix;
          double ea = fabs(da_loc[ip][li] - (1.25 + c_out[fi][0]));
          double eb = fabs(db_loc[ip][li] - (-0.75 + c_out[fi][1]));
          if (ea > div_err)
            div_err = ea;
          if (eb > div_err)
            div_err = eb;
        }
  }
  printf("[Ray-Space XC Grad+Div %dx%dx%d] grad_err=%.3e | div_add_err=%.3e\n",
         nx, ny, nz, grad_err, div_err);
  if (grad_err > 1e-12 || div_err > 1e-11) {
    fprintf(stderr, "FAIL: Ray-Space XC tolerance exceeded!\n");
    exit(1);
  }

  fftw_destroy_plan(p3fw);
  fftw_destroy_plan(p3bw);
  fftw_free(c_in);
  fftw_free(c_hat);
  fftw_free(c_tmp);
  fftw_free(c_out);
  free(ra_full);
  free(rb_full);
  for (int ip = 0; ip < NP; ip++) {
    free(ra_loc[ip]);
    free(rb_loc[ip]);
    free(da_loc[ip]);
    free(db_loc[ip]);
  }
  free_sim_grid(&g);
}

static void test_derive_and_boxes(void) {
  const int64_t ng =
      197; /* non-multiple of 64 to exercise vector + scalar tail */
  double *g1 = (double *)malloc((size_t)ng * sizeof(double));
  double *g3 = (double *)malloc((size_t)(3 * ng) * sizeof(double));
  double *zin = (double *)malloc((size_t)(2 * ng) * sizeof(double));
  double *zout = (double *)malloc((size_t)(2 * ng) * sizeof(double));
  double *zref = (double *)malloc((size_t)(2 * ng) * sizeof(double));
  for (int64_t i = 0; i < ng; i++) {
    g1[i] = 0.25 * sin((double)i);
    g3[3 * i + 0] = g1[i];
    g3[3 * i + 1] = -0.3 * cos((double)i);
    g3[3 * i + 2] = 0.5 * sin(0.7 * i);
    zin[2 * i + 0] = cos(0.3 * i);
    zin[2 * i + 1] = sin(0.4 * i);
    zout[2 * i + 0] = 0.7;
    zout[2 * i + 1] = -0.2;
    zref[2 * i + 0] = 0.7;
    zref[2 * i + 1] = -0.2;
  }
  cp2k_hpc_pw_derive_gvec(ng, g1, zin, zout, 1.5, 1);
  for (int64_t i = 0; i < ng; i++) {
    double gv = g1[i] * 1.5;
    zref[2 * i + 0] += -gv * zin[2 * i + 1];
    zref[2 * i + 1] += gv * zin[2 * i + 0];
  }
  double e1 = max_abs_diff(zout, zref, 2 * ng);

  cp2k_hpc_pw_derive_strided(ng, 1, g3, zin, zout, -2.0, 0);
  for (int64_t i = 0; i < ng; i++) {
    double gv = g3[3 * i + 1] * (-2.0);
    zref[2 * i + 0] = -gv * zin[2 * i + 1];
    zref[2 * i + 1] = gv * zin[2 * i + 0];
  }
  double e2 = max_abs_diff(zout, zref, 2 * ng);

  /* Test 3D box pack, unpack, unpack_add, copy */
  const int nx = 17, ny = 13, nz = 11;
  double *src = (double *)malloc((size_t)(nx * ny * nz) * sizeof(double));
  double *dst = (double *)calloc((size_t)(nx * ny * nz), sizeof(double));
  double *buf = (double *)malloc((size_t)(nx * ny * nz) * sizeof(double));
  for (int i = 0; i < nx * ny * nz; i++)
    src[i] = 0.01 * (double)i + 1.0;
  cp2k_hpc_pack_3d_box_dp(src, nx, ny, 3, 2, 1, 9, 7, 5, buf);
  cp2k_hpc_unpack_3d_box_dp(buf, dst, nx, ny, 3, 2, 1, 9, 7, 5);
  cp2k_hpc_unpack_add_3d_box_dp(buf, dst, nx, ny, 3, 2, 1, 9, 7, 5);
  double e3 = 0.0;
    for (int iz = 1; iz < 6; iz++)
      for (int iy = 2; iy < 9; iy++)
        for (int ix = 3; ix < 12; ix++) {
          int idx = (iz * ny + iy) * nx + ix;
          e3 = accum_abs_err(e3, dst[idx], 2.0 * src[idx]);
        }

  /* Test copy_3d_box_dp: unequal strides/origins, sentinel border, empty boxes,
   * nz < threads, and 1T/2T/4T Z-split */
  const int nxd = 19, nyd = 15, nzd = 12;
  double *cdst = (double *)malloc((size_t)(nxd * nyd * nzd) * sizeof(double));
  const int bzs[3] = {5, 2, 1};
  const int nts[3] = {1, 2, 4};
  for (int ib = 0; ib < 3; ++ib) {
    int bz = bzs[ib];
    for (int it = 0; it < 3; ++it) {
      for (int i = 0; i < nxd * nyd * nzd; ++i)
        cdst[i] = 77.0;
      /* Empty-box no-ops must leave sentinels untouched */
      cp2k_hpc_copy_3d_box_dp(src, nx, ny, 3, 2, 1, cdst, nxd, nyd, 1, 4, 2, 0,
                               7, bz);
      cp2k_hpc_copy_3d_box_dp(src, nx, ny, 3, 2, 1, cdst, nxd, nyd, 1, 4, 2, 9,
                               0, bz);
      cp2k_hpc_copy_3d_box_dp(src, nx, ny, 3, 2, 1, cdst, nxd, nyd, 1, 4, 2, 9,
                               7, 0);
      int req_t = nts[it];
#pragma omp parallel num_threads(req_t)
      {
        int nt = omp_get_num_threads();
        if (bz < nt)
          nt = bz;
        int tid = omp_get_thread_num();
        if (tid < nt) {
          int zlo = (bz * tid) / nt;
          int zhi = (bz * (tid + 1)) / nt;
          cp2k_hpc_copy_3d_box_dp(src, nx, ny, 3, 2, 1 + zlo, cdst, nxd, nyd,
                                   1, 4, 2 + zlo, 9, 7, zhi - zlo);
        }
      }
      for (int z = 0; z < nzd; ++z)
        for (int y = 0; y < nyd; ++y)
          for (int x = 0; x < nxd; ++x) {
            int di = (z * nyd + y) * nxd + x;
            int in_b = (x >= 1 && x < 10 && y >= 4 && y < 11 && z >= 2 &&
                        z < 2 + bz);
            double exp_v =
                in_b ? src[((1 + z - 2) * ny + (2 + y - 4)) * nx + (3 + x - 1)]
                     : 77.0;
            e3 = accum_abs_err(e3, cdst[di], exp_v);
          }
    }
  }
  free(cdst);

  /* Large OpenMP 3D box pack/unpack/unpack_add/copy paths (box_pts >= 65536) */
  {
    const int lx = 68, ly = 52, lz = 28;
    const size_t ltot = (size_t)lx * ly * lz;
    double *lsrc = (double *)malloc(ltot * sizeof(double));
    double *ldst = (double *)calloc(ltot, sizeof(double));
    double *ldst2 = (double *)calloc(ltot, sizeof(double));
    double *lbuf = (double *)malloc(ltot * sizeof(double));
    for (size_t i = 0; i < ltot; ++i)
      lsrc[i] = 0.001 * (double)(i % 997) - 0.3;
    /* Partial x (bx < lx): 59*47*24 = 66552 >= 65536 */
    cp2k_hpc_pack_3d_box_dp(lsrc, lx, ly, 5, 3, 2, 59, 47, 24, lbuf);
    cp2k_hpc_unpack_3d_box_dp(lbuf, ldst, lx, ly, 5, 3, 2, 59, 47, 24);
    cp2k_hpc_unpack_add_3d_box_dp(lbuf, ldst, lx, ly, 5, 3, 2, 59, 47, 24);
    cp2k_hpc_copy_3d_box_dp(lsrc, lx, ly, 5, 3, 2, ldst2, lx, ly, 5, 3, 2, 59,
                            47, 24);
    for (int iz = 2; iz < 26; ++iz)
      for (int iy = 3; iy < 50; ++iy)
        for (int ix = 5; ix < 64; ++ix) {
          size_t idx = ((size_t)iz * ly + iy) * lx + ix;
          e3 = accum_abs_err(e3, ldst[idx], 2.0 * lsrc[idx]);
          e3 = accum_abs_err(e3, ldst2[idx], lsrc[idx]);
        }
    /* Full x (bx == lx): 68*45*24 = 73440 >= 65536 */
    memset(ldst, 0, ltot * sizeof(double));
    cp2k_hpc_pack_3d_box_dp(lsrc, lx, ly, 0, 4, 1, lx, 45, 24, lbuf);
    cp2k_hpc_unpack_3d_box_dp(lbuf, ldst, lx, ly, 0, 4, 1, lx, 45, 24);
    cp2k_hpc_unpack_add_3d_box_dp(lbuf, ldst, lx, ly, 0, 4, 1, lx, 45, 24);
    for (int iz = 1; iz < 25; ++iz)
      for (int iy = 4; iy < 49; ++iy)
        for (int ix = 0; ix < lx; ++ix) {
          size_t idx = ((size_t)iz * ly + iy) * lx + ix;
          e3 = accum_abs_err(e3, ldst[idx], 2.0 * lsrc[idx]);
        }
    /* Empty-box and NULL-pointer guards across all 4 box kernels */
    cp2k_hpc_pack_3d_box_dp(NULL, lx, ly, 0, 0, 0, 0, 4, 4, NULL);
    cp2k_hpc_unpack_3d_box_dp(NULL, NULL, lx, ly, 0, 0, 0, 4, 0, 4);
    cp2k_hpc_unpack_add_3d_box_dp(NULL, NULL, lx, ly, 0, 0, 0, 4, 4, 0);
    cp2k_hpc_copy_3d_box_dp(NULL, lx, ly, 0, 0, 0, NULL, lx, ly, 0, 0, 0, 0, 4,
                            4);
    /* Full-row coalesced copy_3d_box_dp across unequal Y extents (full_rows) */
    {
      const int c_nyd = ly + 7, c_nzd = 30;
      double *cd2 = (double *)malloc((size_t)(lx * c_nyd * c_nzd) * sizeof(double));
      for (int i = 0; i < lx * c_nyd * c_nzd; ++i)
        cd2[i] = -55.0;
      cp2k_hpc_copy_3d_box_dp(lsrc, lx, ly, 0, 4, 1, cd2, lx, c_nyd, 0, 6, 3,
                              lx, 45, 24);
      for (int iz = 0; iz < c_nzd; ++iz)
        for (int iy = 0; iy < c_nyd; ++iy)
          for (int ix = 0; ix < lx; ++ix) {
            size_t di = ((size_t)iz * c_nyd + iy) * lx + ix;
            int inside = (iy >= 6 && iy < 51 && iz >= 3 && iz < 27);
            double exp_v =
                inside ? lsrc[((size_t)(1 + iz - 3) * ly + (4 + iy - 6)) * lx +
                              ix]
                       : -55.0;
            e3 = accum_abs_err(e3, cd2[di], exp_v);
          }
      free(cd2);
    }
    /* A full XY slab coalesces across Z but must preserve both borders. */
    memset(ldst, 0, ltot * sizeof(double));
    memset(ldst2, 0, ltot * sizeof(double));
    cp2k_hpc_pack_3d_box_dp(lsrc, lx, ly, 0, 0, 1, lx, ly, 23, lbuf);
    cp2k_hpc_unpack_3d_box_dp(lbuf, ldst, lx, ly, 0, 0, 3, lx, ly, 23);
    cp2k_hpc_unpack_add_3d_box_dp(lbuf, ldst, lx, ly, 0, 0, 3, lx, ly, 23);
    cp2k_hpc_copy_3d_box_dp(lsrc, lx, ly, 0, 0, 1, ldst2, lx, ly, 0, 0, 3,
                            lx, ly, 23);
    for (size_t i = 0; i < ltot; ++i) {
      const size_t z = i / (lx * ly);
      const double expected = z >= 3 && z < 26 ? lsrc[i - 2 * lx * ly] : 0.0;
      e3 = accum_abs_err(e3, ldst[i], 2 * expected);
      e3 = accum_abs_err(e3, ldst2[i], expected);
    }
    free(lsrc);
    free(ldst);
    free(ldst2);
    free(lbuf);
  }

  printf("[C++20 Derive & 3D Box/Halo Kernels   ] gvec=%.3e | strided=%.3e | "
         "box=%.3e\n",
         e1, e2, e3);
  if (!isfinite(e1) || !isfinite(e2) || !isfinite(e3) || e1 > 1e-13 ||
      e2 > 1e-13 || e3 > 1e-14) {
    fprintf(stderr, "FAIL: derive/box tolerance exceeded!\n");
    exit(1);
  }
  free(g1);
  free(g3);
  free(zin);
  free(zout);
  free(zref);
  free(src);
  free(dst);
  free(buf);
}

static void test_pw_copy_pack_kernels(void) {
  const int64_t sizes[] = {0, 1, 7, 8, 63, 64, 65, 131, 197, 5003};
  double max_err = 0.0;
  for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
    const int64_t n = sizes[is];
    const size_t sz = (size_t)(n > 0 ? n : 1);
    double *a = (double *)calloc(sz, sizeof(double));
    double *b = (double *)calloc(sz, sizeof(double));
    double *sa_arr = (double *)calloc(sz, sizeof(double));
    double *sb_arr = (double *)calloc(sz, sizeof(double));
    double *oa = (double *)calloc(sz, sizeof(double));
    double *ob = (double *)calloc(sz, sizeof(double));
    double *z = (double *)calloc(2 * sz, sizeof(double));
    double *z2 = (double *)calloc(2 * sz, sizeof(double));
    double *zr = (double *)calloc(2 * sz, sizeof(double));
    for (int64_t i = 0; i < n; i++) {
      a[i] = sin(0.23 * (double)i + 0.1);
      b[i] = cos(0.37 * (double)i - 0.2);
      sa_arr[i] = 0.5 + 0.4 * sin(0.11 * (double)i);
      sb_arr[i] = -0.3 + 0.6 * cos(0.19 * (double)i);
    }

    /* 1. r2c & c2r */
    cp2k_pw_r2c_dp(n, a, z);
    cp2k_pw_c2r_dp(n, z, oa);
    for (int64_t i = 0; i < n; i++) {
      double e = fmax(fabs(z[2 * i] - a[i]),
                      fmax(fabs(z[2 * i + 1]), fabs(oa[i] - a[i])));
      if (e > max_err)
        max_err = e;
    }

    /* 2. pack_pair & unpack_pair (overwrite + accum) */
    cp2k_pw_pack_pair_dp(n, a, b, 1.0, 1.0, z);
    cp2k_pw_unpack_pair_dp(n, z, oa, ob, 0);
    cp2k_pw_unpack_pair_dp(n, z, oa, ob, 1);
    for (int64_t i = 0; i < n; i++) {
      double e = fmax(fabs(oa[i] - 2.0 * a[i]), fabs(ob[i] - 2.0 * b[i]));
      if (e > max_err)
        max_err = e;
    }
    cp2k_pw_pack_pair_dp(n, a, b, -1.5, 2.25, z);
    for (int64_t i = 0; i < n; i++) {
      double e = fmax(fabs(z[2 * i] - (-1.5 * a[i])),
                      fabs(z[2 * i + 1] - (2.25 * b[i])));
      if (e > max_err)
        max_err = e;
    }

    /* 3. pack_pair_scaled (sa=sb=-1, +1, general) */
    const double scs[3][2] = {{-1.0, -1.0}, {1.0, 1.0}, {-0.75, 1.25}};
    for (int k = 0; k < 3; k++) {
      cp2k_pw_pack_pair_scaled_dp(n, a, b, sa_arr, sb_arr, scs[k][0], scs[k][1],
                                  z);
      for (int64_t i = 0; i < n; i++) {
        double rr = scs[k][0] * (sa_arr[i] * a[i]);
        double ri = scs[k][1] * (sb_arr[i] * b[i]);
        double e = fmax(fabs(z[2 * i] - rr), fabs(z[2 * i + 1] - ri));
        if (e > max_err)
          max_err = e;
      }
    }

    /* 4. ig_mul_ortho (overwrite + accum) */
    cp2k_pw_ig_mul_ortho_dp(n, sa_arr, z, z2, 0);
    cp2k_pw_ig_mul_ortho_dp(n, sa_arr, z, z2, 1);
    for (int64_t i = 0; i < n; i++) {
      double rr = -(z[2 * i + 1] * sa_arr[i]);
      double ri = z[2 * i] * sa_arr[i];
      double e =
          fmax(fabs(z2[2 * i] - 2.0 * rr), fabs(z2[2 * i + 1] - 2.0 * ri));
      if (e > max_err)
        max_err = e;
    }

    free(a);
    free(b);
    free(sa_arr);
    free(sb_arr);
    free(oa);
    free(ob);
    free(z);
    free(z2);
    free(zr);
  }
  printf("[HPC PW Real/Complex Pack & iG Kernels ] 7 sizes, max_err=%.3e\n",
         max_err);
  if (max_err > 1e-14) {
    fprintf(stderr, "FAIL: PW copy/pack/iG tolerance exceeded (%.3e)!\n",
            max_err);
    exit(1);
  }
}

static void test_rks_ray_xc(const char *label, int grid_id, int nx, int ny,
                            int nz, int grid_span, int spherical, int pair_full,
                            int want_half, int has_tot) {
  sim_grid_t g;
  build_sim_grid(&g, grid_id, nx, ny, nz, grid_span, spherical, pair_full,
                 want_half);
  sim_acquire_grid(&g, g.is_half[0], 1);
  const int64_t ntot = (int64_t)nx * ny * nz;
  const double scale = 1.0 / (double)ntot;
  const double b[3] = {TWOPI / 11.0, TWOPI / 13.0, TWOPI / 15.0};
  const int nyq[3] = {(nx % 2 == 0) ? (-nx / 2) : 999999,
                      (ny % 2 == 0) ? (-ny / 2) : 999999,
                      (nz % 2 == 0) ? (-nz / 2) : 999999};

  double *r_full = (double *)malloc((size_t)ntot * sizeof(double));
  fftw_complex *c_in = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  fftw_complex *c_hat = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  fftw_complex *c_tmp = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  fftw_complex *c_out = (fftw_complex *)fftw_alloc_complex((size_t)ntot);
  for (int iz = 0; iz < nz; iz++)
    for (int iy = 0; iy < ny; iy++)
      for (int ix = 0; ix < nx; ix++) {
        int64_t idx = ((int64_t)iz * ny + iy) * nx + ix;
        r_full[idx] = 0.5 + 0.3 * sin(0.23 * ix + 0.19 * iy - 0.17 * iz) +
                      0.2 * cos(0.31 * ix - 0.13 * iy + 0.29 * iz);
        c_in[idx][0] = r_full[idx];
        c_in[idx][1] = 0.0;
      }
  fftw_plan p3fw =
      fftw_plan_dft_3d(nz, ny, nx, c_in, c_hat, FFTW_FORWARD, FFTW_ESTIMATE);
  fftw_plan p3bw =
      fftw_plan_dft_3d(nz, ny, nx, c_tmp, c_out, FFTW_BACKWARD, FFTW_ESTIMATE);
  fftw_execute(p3fw);

  /* Reference 3D gradient of r_full */
  double *gref[3];
  for (int dir0 = 0; dir0 < 3; dir0++) {
    gref[dir0] = (double *)malloc((size_t)ntot * sizeof(double));
    for (int iz0 = 0; iz0 < nz; iz0++) {
      int n = (iz0 <= (nz - 1) / 2) ? iz0 : (iz0 - nz);
      for (int iy0 = 0; iy0 < ny; iy0++) {
        int m = (iy0 <= (ny - 1) / 2) ? iy0 : (iy0 - ny);
        for (int lx0 = 0; lx0 < nx; lx0++) {
          int l = (lx0 <= (nx - 1) / 2) ? lx0 : (lx0 - nx);
          int k = (dir0 == 0) ? l : (dir0 == 1 ? m : n);
          double gv = (k == nyq[dir0]) ? 0.0 : (b[dir0] * (double)k);
          int64_t idx = ((int64_t)iz0 * ny + iy0) * nx + lx0;
          c_tmp[idx][0] = -scale * gv * c_hat[idx][1];
          c_tmp[idx][1] = scale * gv * c_hat[idx][0];
        }
      }
    }
    fftw_execute(p3bw);
    for (int64_t i = 0; i < ntot; i++)
      gref[dir0][i] = c_out[i][0];
  }

  double *r_loc[NP], *pw_loc[NP], *dx_loc[NP], *dy_loc[NP], *dz_loc[NP];
  double *norm_loc[NP], *tx_loc[NP], *ty_loc[NP], *tz_loc[NP];
  double *dt_loc[NP], *v_loc[NP];
  for (int ip = 0; ip < NP; ip++) {
    int nxl = g.x_cnt[ip];
    int64_t np_loc = (int64_t)nxl * ny * nz;
    size_t nsz = (size_t)(np_loc > 0 ? np_loc : 1);
    r_loc[ip] = (double *)malloc(nsz * sizeof(double));
    dx_loc[ip] = (double *)calloc(nsz, sizeof(double));
    dy_loc[ip] = (double *)calloc(nsz, sizeof(double));
    dz_loc[ip] = (double *)calloc(nsz, sizeof(double));
    norm_loc[ip] = (double *)calloc(nsz, sizeof(double));
    tx_loc[ip] = (double *)calloc(nsz, sizeof(double));
    ty_loc[ip] = (double *)calloc(nsz, sizeof(double));
    tz_loc[ip] = (double *)calloc(nsz, sizeof(double));
    dt_loc[ip] = (double *)calloc(nsz, sizeof(double));
    v_loc[ip] = (double *)calloc(nsz, sizeof(double));
    pw_loc[ip] = (double *)calloc(
        (size_t)(2 * (g.ngpts[ip] > 0 ? g.ngpts[ip] : 1)), sizeof(double));
    for (int iz = 0; iz < nz; iz++)
      for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nxl; ix++) {
          int64_t fi = ((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix);
          int64_t li = ((int64_t)iz * ny + iy) * nxl + ix;
          r_loc[ip][li] = r_full[fi];
        }
  }

  /* Path A: real-space r3d -> yz_fw_pack -> ray_x_fw_store_rks ->
   * derive_x_bw_rks -> unpack_grad_norm */
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_yz_fw_pack(g.handles[ip], r_loc[ip]);
  sim_alltoallv(&g, g.is_half[0], 0);
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_ray_x_fw_store_rks(g.handles[ip], scale);

  for (int dir0 = 0; dir0 < 3; dir0++) {
    for (int ip = 0; ip < NP; ip++)
      cp2k_hpc_pw_ray_derive_x_bw_rks(g.handles[ip], dir0, b[dir0], nyq[dir0]);
    sim_alltoallv(&g, g.is_half[0], 1);
    for (int ip = 0; ip < NP; ip++) {
      if (dir0 == 0) {
        cp2k_hpc_pw_r3d_yz_bw_unpack(g.handles[ip], dx_loc[ip]);
      } else if (dir0 == 1) {
        cp2k_hpc_pw_r3d_yz_bw_unpack(g.handles[ip], dy_loc[ip]);
      } else {
        cp2k_hpc_pw_r3d_yz_bw_unpack_grad_norm(
            g.handles[ip], dz_loc[ip], dx_loc[ip], dy_loc[ip], norm_loc[ip],
            has_tot, has_tot ? tx_loc[ip] : NULL, has_tot ? ty_loc[ip] : NULL,
            has_tot ? tz_loc[ip] : NULL);
      }
    }
  }

  double grad_err = 0.0;
  for (int ip = 0; ip < NP; ip++) {
    int nxl = g.x_cnt[ip];
    for (int iz = 0; iz < nz; iz++)
      for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nxl; ix++) {
          int64_t fi = ((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix);
          int64_t li = ((int64_t)iz * ny + iy) * nxl + ix;
          double rx = gref[0][fi], ry = gref[1][fi], rz = gref[2][fi];
          double rn = sqrt(rx * rx + ry * ry + rz * rz);
          grad_err = fmax(grad_err, fabs(dx_loc[ip][li] - rx));
          grad_err = fmax(grad_err, fabs(dy_loc[ip][li] - ry));
          grad_err = fmax(grad_err, fabs(dz_loc[ip][li] - rz));
          grad_err = fmax(grad_err, fabs(norm_loc[ip][li] - rn));
          if (has_tot) {
            grad_err = fmax(grad_err, fabs(tx_loc[ip][li] - rx));
            grad_err = fmax(grad_err, fabs(ty_loc[ip][li] - ry));
            grad_err = fmax(grad_err, fabs(tz_loc[ip][li] - rz));
          }
        }
  }

  /* Path B: G-space rho_g -> r3d_scatter_store -> derive_x_bw_rks (when
   * non-spherical) */
  double scatter_err = 0.0;
  if (!spherical) {
    for (int ip = 0; ip < NP; ip++) {
      for (int k = 0; k < g.ngpts[ip]; k++) {
        int l = g.g_hat[ip][3 * k + 0], m = g.g_hat[ip][3 * k + 1],
            n = g.g_hat[ip][3 * k + 2];
        int lx0 = (l >= 0) ? l : (l + nx);
        int iy0 = (m >= 0) ? m : (m + ny);
        int iz0 = (n >= 0) ? n : (n + nz);
        int64_t ref_i = ((int64_t)iz0 * ny + iy0) * nx + lx0;
        pw_loc[ip][2 * k + 0] = scale * c_hat[ref_i][0];
        pw_loc[ip][2 * k + 1] = scale * c_hat[ref_i][1];
      }
      cp2k_hpc_pw_r3d_scatter_store(g.handles[ip], pw_loc[ip]);
      cp2k_hpc_pw_ray_derive_x_bw_rks(g.handles[ip], 0, b[0], nyq[0]);
    }
    sim_alltoallv(&g, g.is_half[0], 1);
    for (int ip = 0; ip < NP; ip++) {
      cp2k_hpc_pw_r3d_yz_bw_unpack(g.handles[ip], v_loc[ip]);
      int nxl = g.x_cnt[ip];
      for (int iz = 0; iz < nz; iz++)
        for (int iy = 0; iy < ny; iy++)
          for (int ix = 0; ix < nxl; ix++) {
            int64_t fi = ((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix);
            int64_t li = ((int64_t)iz * ny + iy) * nxl + ix;
            scatter_err = fmax(scatter_err, fabs(v_loc[ip][li] - gref[0][fi]));
          }
    }
  }

  /* Path C: Fused RKS post-XC divergence (dt <- -dt/max(nt,cut), dt*drho -> R2C
   * -> div -> += v_loc) */
  const double drho_cut = 1.0e-2;
  double *dt_full = (double *)malloc((size_t)ntot * sizeof(double));
  double *nt_full = (double *)malloc((size_t)ntot * sizeof(double));
  for (int64_t i = 0; i < ntot; i++) {
    dt_full[i] = 0.25 * cos(0.17 * (double)(i % 97)) - 0.1;
    nt_full[i] =
        (i % 13 == 0) ? 1.0e-5 : (0.05 + 0.3 * fabs(sin(0.11 * (double)i)));
  }
  memset(c_tmp, 0, (size_t)ntot * sizeof(fftw_complex));
  for (int dir0 = 0; dir0 < 3; dir0++) {
    for (int64_t i = 0; i < ntot; i++) {
      double denom = (nt_full[i] > drho_cut) ? nt_full[i] : drho_cut;
      double ft = -dt_full[i] / denom;
      c_in[i][0] = ft * gref[dir0][i];
      c_in[i][1] = 0.0;
    }
    fftw_execute(p3fw);
    for (int iz0 = 0; iz0 < nz; iz0++) {
      int n = (iz0 <= (nz - 1) / 2) ? iz0 : (iz0 - nz);
      for (int iy0 = 0; iy0 < ny; iy0++) {
        int m = (iy0 <= (ny - 1) / 2) ? iy0 : (iy0 - ny);
        for (int lx0 = 0; lx0 < nx; lx0++) {
          int l = (lx0 <= (nx - 1) / 2) ? lx0 : (lx0 - nx);
          int k = (dir0 == 0) ? l : (dir0 == 1 ? m : n);
          double gv = (k == nyq[dir0]) ? 0.0 : (b[dir0] * (double)k);
          int64_t idx = ((int64_t)iz0 * ny + iy0) * nx + lx0;
          c_tmp[idx][0] += -scale * gv * c_hat[idx][1];
          c_tmp[idx][1] += scale * gv * c_hat[idx][0];
        }
      }
    }
  }
  fftw_execute(p3bw);

  for (int ip = 0; ip < NP; ip++) {
    int nxl = g.x_cnt[ip];
    for (int iz = 0; iz < nz; iz++)
      for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nxl; ix++) {
          int64_t fi = ((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix);
          int64_t li = ((int64_t)iz * ny + iy) * nxl + ix;
          dt_loc[ip][li] = dt_full[fi];
          norm_loc[ip][li] = nt_full[fi];
          v_loc[ip][li] = 1.25;
        }
  }
  for (int dir0 = 0; dir0 < 3; dir0++) {
    for (int ip = 0; ip < NP; ip++) {
      const double *drho_d =
          (dir0 == 0) ? dx_loc[ip] : (dir0 == 1 ? dy_loc[ip] : dz_loc[ip]);
      cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(g.handles[ip], dir0 == 0 ? 1 : 0,
                                              drho_cut, dt_loc[ip],
                                              norm_loc[ip], drho_d);
    }
    sim_alltoallv(&g, g.is_half[0], 0);
    for (int ip = 0; ip < NP; ip++) {
      cp2k_hpc_pw_ray_x_fw_derive_accum_rks(
          g.handles[ip], dir0, b[dir0], nyq[dir0], scale, dir0 > 0 ? 1 : 0);
    }
  }
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_ray_x_bw_from_store_rks(g.handles[ip]);
  sim_alltoallv(&g, g.is_half[0], 1);
  double div_err = 0.0;
  for (int ip = 0; ip < NP; ip++) {
    cp2k_hpc_pw_r3d_yz_bw_unpack_add(g.handles[ip], v_loc[ip]);
    int nxl = g.x_cnt[ip];
    for (int iz = 0; iz < nz; iz++)
      for (int iy = 0; iy < ny; iy++)
        for (int ix = 0; ix < nxl; ix++) {
          int64_t fi = ((int64_t)iz * ny + iy) * nx + (g.x_start[ip] + ix);
          int64_t li = ((int64_t)iz * ny + iy) * nxl + ix;
          div_err = fmax(div_err, fabs(v_loc[ip][li] - (1.25 + c_out[fi][0])));
        }
  }

  printf("[RKS Ray-XC %-30s] is_half=%d grad=%.3e scat=%.3e div=%.3e\n", label,
         g.is_half[0], grad_err, scatter_err, div_err);
  if (grad_err > 1e-12 || scatter_err > 1e-12 || div_err > 1e-11) {
    fprintf(stderr, "FAIL: RKS Ray-Space XC tolerance exceeded (%s)!\n", label);
    exit(1);
  }

  fftw_destroy_plan(p3fw);
  fftw_destroy_plan(p3bw);
  fftw_free(c_in);
  fftw_free(c_hat);
  fftw_free(c_tmp);
  fftw_free(c_out);
  free(r_full);
  free(dt_full);
  free(nt_full);
  for (int d = 0; d < 3; d++)
    free(gref[d]);
  for (int ip = 0; ip < NP; ip++) {
    free(r_loc[ip]);
    free(pw_loc[ip]);
    free(dx_loc[ip]);
    free(dy_loc[ip]);
    free(dz_loc[ip]);
    free(norm_loc[ip]);
    free(tx_loc[ip]);
    free(ty_loc[ip]);
    free(tz_loc[ip]);
    free(dt_loc[ip]);
    free(v_loc[ip]);
  }
  free_sim_grid(&g);
}

static void test_pw_axpy_and_gidx(void) {
  const int64_t sizes[] = {0, 1, 7, 63, 64, 65, 4200};
  const double betas[] = {0.0, 1.0, -0.75};
  const double alphas[] = {0.0, 1.0, 2.5};
  double axpy_err = 0.0;

  for (size_t is = 0; is < sizeof(sizes) / sizeof(sizes[0]); is++) {
    const int64_t n = sizes[is];
    const size_t sz = (size_t)(n > 0 ? n : 1);
    double *x = (double *)malloc(sz * sizeof(double));
    double *y = (double *)malloc(sz * sizeof(double));
    double *y0 = (double *)malloc(sz * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
      x[i] = sin(0.19 * (double)i + 0.3);
      y0[i] = cos(0.27 * (double)i - 0.4);
    }
    for (size_t ib = 0; ib < 3; ib++) {
      for (size_t ia = 0; ia < 3; ia++) {
        const double beta = betas[ib], alpha = alphas[ia];
        for (int64_t i = 0; i < n; i++) {
          /* Poison y with NaN when beta == 0 to prove the scale path never
           * reads y! */
          y[i] = (beta == 0.0) ? NAN : y0[i];
        }
        cp2k_hpc_pw_axpy_f64(n, alpha, beta, x, y);
        for (int64_t i = 0; i < n; i++) {
          double ref =
              (beta == 0.0) ? (alpha * x[i]) : (beta * y0[i] + alpha * x[i]);
          if (isnan(y[i]) || isinf(y[i])) {
            fprintf(stderr,
                    "FAIL: pw_axpy_f64 NaN/Inf (n=%lld a=%g b=%g i=%lld)\n",
                    (long long)n, alpha, beta, (long long)i);
            exit(1);
          }
          axpy_err = fmax(axpy_err, fabs(y[i] - ref));
        }
      }
    }
    free(x);
    free(y);
    free(y0);
  }

  /* Self-alias (x == y, beta == 0, alpha == 1) and no-op (alpha == 0, beta == 1) */
  {
    double yself[17];
    for (int i = 0; i < 17; i++)
      yself[i] = 0.25 * (double)(i + 1);
    cp2k_hpc_pw_axpy_f64(17, 1.0, 0.0, yself, yself);
    cp2k_hpc_pw_axpy_f64(17, 0.0, 1.0, NULL, yself);
    for (int i = 0; i < 17; i++)
      axpy_err = fmax(axpy_err, fabs(yself[i] - 0.25 * (double)(i + 1)));
  }

  /* Indirect c1d gidx gather (mode=0) and scatter (mode=1) */
  const int64_t ng_list[] = {0, 1, 17, 197, 4500};
  const double g_alphas[] = {0.0, 1.0, -1.75};
  double gidx_err = 0.0;
  for (size_t is = 0; is < sizeof(ng_list) / sizeof(ng_list[0]); is++) {
    const int64_t ng = ng_list[is];
    const int64_t nbig = ng * 2 + 17;
    int32_t *gidx =
        (int32_t *)malloc((size_t)(ng > 0 ? ng : 1) * sizeof(int32_t));
    double *src = (double *)malloc((size_t)(2 * nbig) * sizeof(double));
    double *dst = (double *)malloc((size_t)(2 * nbig) * sizeof(double));
    double *ref = (double *)malloc((size_t)(2 * nbig) * sizeof(double));
    for (int64_t i = 0; i < nbig; i++) {
      src[2 * i + 0] = sin(0.13 * (double)i + 0.1);
      src[2 * i + 1] = cos(0.21 * (double)i - 0.2);
    }
    for (int64_t i = 0; i < ng; i++) {
      /* Non-monotone unique 1-based Fortran indices (permutes odd/even pairs) */
      const int64_t pi = (i ^ 1) < ng ? (i ^ 1) : i;
      gidx[i] = (int32_t)(2 * pi + 5);
    }
    cp2k_hpc_pw_axpy_c1d_gidx(0, 1.0, 0, NULL, NULL, NULL);
    cp2k_hpc_pw_axpy_c1d_gidx(ng, 0.0, 1, NULL, NULL, NULL);
    for (int mode = 0; mode <= 1; mode++) {
      for (size_t ia = 0; ia < 3; ia++) {
        const double alpha = g_alphas[ia];
        for (int64_t i = 0; i < 2 * nbig; i++)
          dst[i] = ref[i] = 0.3 * sin(0.07 * (double)i);
        cp2k_hpc_pw_axpy_c1d_gidx(ng, alpha, mode, gidx, src, dst);
        for (int64_t i = 0; i < ng; i++) {
          int64_t j = (int64_t)(gidx[i] - 1);
          if (mode == 0) {
            ref[2 * i + 0] += alpha * src[2 * j + 0];
            ref[2 * i + 1] += alpha * src[2 * j + 1];
          } else {
            ref[2 * j + 0] += alpha * src[2 * i + 0];
            ref[2 * j + 1] += alpha * src[2 * i + 1];
          }
        }
        gidx_err = fmax(gidx_err, max_abs_diff(dst, ref, 2 * nbig));
      }
    }
    free(gidx);
    free(src);
    free(dst);
    free(ref);
  }

  printf("[PW Linalg AXPY & Gidx Gather/Scatter  ] axpy=%.3e | gidx=%.3e\n",
         axpy_err, gidx_err);
  if (axpy_err > 1e-14 || gidx_err > 1e-14) {
    fprintf(stderr, "FAIL: PW axpy/gidx tolerance exceeded!\n");
    exit(1);
  }
}

static void test_pair_scatter_store(const char *label, int grid_id, int nx,
                                    int ny, int nz, int pair_rays,
                                    int drop_partial) {
  sim_grid_t g_full, g_half;
  build_sim_grid(&g_full, grid_id, nx, ny, nz, PW_FULLSPACE, 0, pair_rays, 0);
  build_sim_grid(&g_half, grid_id + 100, nx, ny, nz, PW_FULLSPACE, 0, pair_rays,
                 1);

  /* Optionally prune asymmetric modes (including unpaired Nyquist and absent
   * conjugate partners) and rebuild both plans on the pruned g_hat. */
  if (drop_partial) {
    for (int ip = 0; ip < NP; ip++) {
      int32_t ng_in = g_full.ngpts[ip];
      int32_t ng_out = 0;
      for (int32_t k = 0; k < ng_in; k++) {
        int32_t l = g_full.g_hat[ip][3 * k + 0];
        int32_t m = g_full.g_hat[ip][3 * k + 1];
        int32_t n = g_full.g_hat[ip][3 * k + 2];
        /* Drop an asymmetric subset including some Nyquist & positive modes */
        if ((l > 0 && ((l + 2 * m + 3 * n) & 3) == 0) ||
            (l == -(nx / 2) && m > 0 && (n & 1) == 0)) {
          continue;
        }
        g_full.g_hat[ip][3 * ng_out + 0] = l;
        g_full.g_hat[ip][3 * ng_out + 1] = m;
        g_full.g_hat[ip][3 * ng_out + 2] = n;
        g_half.g_hat[ip][3 * ng_out + 0] = l;
        g_half.g_hat[ip][3 * ng_out + 1] = m;
        g_half.g_hat[ip][3 * ng_out + 2] = n;
        ng_out++;
      }
      g_full.ngpts[ip] = ng_out;
      g_half.ngpts[ip] = ng_out;
      cp2k_hpc_pw_plan_release(g_full.handles[ip]);
      g_full.handles[ip] = cp2k_hpc_pw_plan_ensure(
          (grid_id + 200) * 10 + ip, nx, ny, nz, g_full.x_cnt[ip], NP, ip,
          g_full.max_nray, g_full.yzp, g_full.nyzray, g_full.x_start,
          g_full.x_cnt, PW_FULLSPACE, 0, ng_out, g_full.g_hat[ip], 1, 0,
          &g_full.is_half[ip]);
      cp2k_hpc_pw_plan_release(g_half.handles[ip]);
      g_half.handles[ip] = cp2k_hpc_pw_plan_ensure(
          (grid_id + 300) * 10 + ip, nx, ny, nz, g_half.x_cnt[ip], NP, ip,
          g_half.max_nray, g_half.yzp, g_half.nyzray, g_half.x_start,
          g_half.x_cnt, PW_FULLSPACE, 0, ng_out, g_half.g_hat[ip], 1, 1,
          &g_half.is_half[ip]);
    }
  }
  sim_acquire_grid(&g_full, 0, 2);
  sim_acquire_grid(&g_half, 1, 1);

  /* Populate arbitrary NON-Hermitian rho_g1, rho_g2 (including non-zero Im on
   * DC and Nyquist self-conjugate modes) */
  double *g1[NP], *g2[NP], *r1_ref[NP], *r2_ref[NP];
  double *da_ref[NP], *db_ref[NP], *da_tst[NP], *db_tst[NP];
  for (int ip = 0; ip < NP; ip++) {
    int32_t ng = g_full.ngpts[ip];
    int64_t np_loc = (int64_t)g_full.x_cnt[ip] * ny * nz;
    g1[ip] = (double *)malloc((size_t)(2 * (ng > 0 ? ng : 1)) * sizeof(double));
    g2[ip] = (double *)malloc((size_t)(2 * (ng > 0 ? ng : 1)) * sizeof(double));
    r1_ref[ip] = (double *)calloc((size_t)(np_loc > 0 ? np_loc : 1), sizeof(double));
    r2_ref[ip] = (double *)calloc((size_t)(np_loc > 0 ? np_loc : 1), sizeof(double));
    da_ref[ip] = (double *)calloc((size_t)(np_loc > 0 ? np_loc : 1), sizeof(double));
    db_ref[ip] = (double *)calloc((size_t)(np_loc > 0 ? np_loc : 1), sizeof(double));
    da_tst[ip] = (double *)calloc((size_t)(np_loc > 0 ? np_loc : 1), sizeof(double));
    db_tst[ip] = (double *)calloc((size_t)(np_loc > 0 ? np_loc : 1), sizeof(double));
    for (int32_t k = 0; k < ng; k++) {
      int32_t l = g_full.g_hat[ip][3 * k + 0];
      int32_t m = g_full.g_hat[ip][3 * k + 1];
      int32_t n = g_full.g_hat[ip][3 * k + 2];
      g1[ip][2 * k + 0] = sin(0.31 * l - 0.17 * m + 0.23 * n + 0.5);
      g1[ip][2 * k + 1] = cos(0.19 * l + 0.41 * m - 0.13 * n + 0.7);
      g2[ip][2 * k + 0] = cos(0.27 * l + 0.11 * m + 0.37 * n - 0.4);
      g2[ip][2 * k + 1] = sin(0.43 * l - 0.29 * m + 0.17 * n + 0.9);
    }
  }

  /* Verify unpaired ray distribution cleanly returns 0 (fallback) */
  if (!pair_rays) {
    for (int ip = 0; ip < NP; ip++) {
      int32_t ok = cp2k_hpc_pw_pair_scatter_store(g_full.handles[ip], g1[ip],
                                                   g2[ip]);
      if (ok != 0) {
        fprintf(stderr, "FAIL [%s]: expected fallback (0), got %d\n", label,
                ok);
        exit(1);
      }
    }
    printf("[%-38s] fallback=0 OK\n", label);
    goto cleanup;
  }

  /* Reference: r1 = IFFT_c2r(g1), r2 = IFFT_c2r(g2) via r3d_scatter_x_bw +
   * r3d_yz_bw_unpack, then pair_yz_fw_pack + alltoall + ray_x_fw_store */
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_scatter_x_bw(g_half.handles[ip], g1[ip]);
  sim_alltoallv(&g_half, 1, 1);
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_yz_bw_unpack(g_half.handles[ip], r1_ref[ip]);

  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_scatter_x_bw(g_half.handles[ip], g2[ip]);
  sim_alltoallv(&g_half, 1, 1);
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_yz_bw_unpack(g_half.handles[ip], r2_ref[ip]);

  /* Direct test: pair_scatter_store -> ray_x_bw_from_store -> pair_yz_bw_unpack
   * must match (r1_ref, r2_ref) AND ray_derive_x_bw must match c2r+pair_fw */
  double scale = 1.0 / ((double)nx * (double)ny * (double)nz);
  double b[3] = {0.73, 0.61, 0.53};
  int nyq[3] = {(nx % 2 == 0) ? (-nx / 2) : (nx + 1),
                (ny % 2 == 0) ? (-ny / 2) : (ny + 1),
                (nz % 2 == 0) ? (-nz / 2) : (nz + 1)};

  double roundtrip_err = 0.0, rt_ref_max = 0.0;
  double grad_err = 0.0, grad_ref_max = 0.0;
  for (int ip = 0; ip < NP; ip++) {
    int32_t ok =
        cp2k_hpc_pw_pair_scatter_store(g_full.handles[ip], g1[ip], g2[ip]);
    if (ok != 1) {
      fprintf(stderr, "FAIL [%s]: pair_scatter_store returned %d\n", label, ok);
      exit(1);
    }
    cp2k_hpc_pw_ray_x_bw_from_store(g_full.handles[ip]);
  }
  sim_alltoallv(&g_full, 0, 1);
  for (int ip = 0; ip < NP; ip++) {
    cp2k_hpc_pw_pair_yz_bw_unpack(g_full.handles[ip], da_tst[ip], db_tst[ip],
                                   0);
    int64_t np_loc = (int64_t)g_full.x_cnt[ip] * ny * nz;
    for (int64_t i = 0; i < np_loc; i++) {
      if (!isfinite(r1_ref[ip][i]) || !isfinite(r2_ref[ip][i]) ||
          !isfinite(da_tst[ip][i]) || !isfinite(db_tst[ip][i])) {
        fprintf(stderr, "FAIL [%s]: non-finite roundtrip value\n", label);
        exit(1);
      }
      rt_ref_max = fmax(rt_ref_max, fabs(r1_ref[ip][i]));
      rt_ref_max = fmax(rt_ref_max, fabs(r2_ref[ip][i]));
      roundtrip_err = fmax(roundtrip_err, fabs(da_tst[ip][i] - r1_ref[ip][i]));
      roundtrip_err = fmax(roundtrip_err, fabs(db_tst[ip][i] - r2_ref[ip][i]));
    }
  }

  for (int dir0 = 0; dir0 < 3; dir0++) {
    /* Reference gradient via real-space pair_yz_fw_pack + ray_x_fw_store */
    for (int ip = 0; ip < NP; ip++)
      cp2k_hpc_pw_pair_yz_fw_pack(g_full.handles[ip], r1_ref[ip], r2_ref[ip],
                                   1.0, 1.0);
    sim_alltoallv(&g_full, 0, 0);
    for (int ip = 0; ip < NP; ip++) {
      cp2k_hpc_pw_ray_x_fw_store(g_full.handles[ip], scale);
      cp2k_hpc_pw_ray_derive_x_bw(g_full.handles[ip], dir0, b[dir0],
                                   nyq[dir0]);
    }
    sim_alltoallv(&g_full, 0, 1);
    for (int ip = 0; ip < NP; ip++)
      cp2k_hpc_pw_pair_yz_bw_unpack(g_full.handles[ip], da_ref[ip], db_ref[ip],
                                     0);

    /* Direct gradient via pair_scatter_store */
    for (int ip = 0; ip < NP; ip++) {
      cp2k_hpc_pw_pair_scatter_store(g_full.handles[ip], g1[ip], g2[ip]);
      cp2k_hpc_pw_ray_derive_x_bw(g_full.handles[ip], dir0, b[dir0],
                                   nyq[dir0]);
    }
    sim_alltoallv(&g_full, 0, 1);
    for (int ip = 0; ip < NP; ip++) {
      cp2k_hpc_pw_pair_yz_bw_unpack(g_full.handles[ip], da_tst[ip], db_tst[ip],
                                     0);
      int64_t np_loc = (int64_t)g_full.x_cnt[ip] * ny * nz;
      for (int64_t i = 0; i < np_loc; i++) {
        if (!isfinite(da_ref[ip][i]) || !isfinite(db_ref[ip][i]) ||
            !isfinite(da_tst[ip][i]) || !isfinite(db_tst[ip][i])) {
          fprintf(stderr, "FAIL [%s]: non-finite grad value\n", label);
          exit(1);
        }
        grad_ref_max = fmax(grad_ref_max, fabs(da_ref[ip][i]));
        grad_ref_max = fmax(grad_ref_max, fabs(db_ref[ip][i]));
        grad_err = fmax(grad_err, fabs(da_tst[ip][i] - da_ref[ip][i]));
        grad_err = fmax(grad_err, fabs(db_tst[ip][i] - db_ref[ip][i]));
      }
    }
  }

  double rt_rel = roundtrip_err / fmax(rt_ref_max, 1.0);
  double grad_rel = grad_err / fmax(grad_ref_max, 1.0);
  printf("[%-38s] rt_rel=%.3e | grad_rel=%.3e\n", label, rt_rel, grad_rel);
  if (rt_rel > 1e-14 || grad_rel > 1e-14) {
    fprintf(stderr, "FAIL [%s]: pair_scatter_store tolerance exceeded!\n",
            label);
    exit(1);
  }

cleanup:
  for (int ip = 0; ip < NP; ip++) {
    free(g1[ip]);
    free(g2[ip]);
    free(r1_ref[ip]);
    free(r2_ref[ip]);
    free(da_ref[ip]);
    free(db_ref[ip]);
    free(da_tst[ip]);
    free(db_tst[ip]);
  }
  free_sim_grid(&g_full);
  free_sim_grid(&g_half);
}

static void test_pair_scatter_store_empty_ngpts(void) {
  /* Verify ngpts == 0 rank with nrays_self_full > 0 still agrees (returns 1)
   * and zeroes z_rays cleanly without touching rho_g1/rho_g2 or OOB. */
  const int nx = 12, ny = 10, nz = 8;
  sim_grid_t g;
  build_sim_grid(&g, 25, nx, ny, nz, PW_FULLSPACE, 0, 1, 0);
  /* Rebuild rank 0 plan with ngpts = 0 while keeping its full rays intact */
  g.ngpts[0] = 0;
  cp2k_hpc_pw_plan_release(g.handles[0]);
  g.handles[0] = cp2k_hpc_pw_plan_ensure(
      2500, nx, ny, nz, g.x_cnt[0], NP, 0, g.max_nray, g.yzp, g.nyzray,
      g.x_start, g.x_cnt, PW_FULLSPACE, 0, 0, NULL, 1, 0, &g.is_half[0]);
  if (g.handles[0] < 0) {
    fprintf(stderr, "FAIL [empty_ngpts]: plan_ensure returned -1\n");
    exit(1);
  }
  sim_acquire_grid(&g, 0, 2);
  /* First pollute z_rays on rank 0 via pair_yz_fw_pack + ray_x_fw_store */
  double *ra[NP], *rb[NP], *da[NP], *db[NP];
  for (int ip = 0; ip < NP; ip++) {
    int64_t np_loc = (int64_t)g.x_cnt[ip] * ny * nz;
    ra[ip] = (double *)malloc((size_t)(np_loc > 0 ? np_loc : 1) * sizeof(double));
    rb[ip] = (double *)malloc((size_t)(np_loc > 0 ? np_loc : 1) * sizeof(double));
    da[ip] = (double *)calloc((size_t)(np_loc > 0 ? np_loc : 1), sizeof(double));
    db[ip] = (double *)calloc((size_t)(np_loc > 0 ? np_loc : 1), sizeof(double));
    for (int64_t i = 0; i < np_loc; i++) {
      ra[ip][i] = 3.5 + 0.01 * (double)i;
      rb[ip][i] = -2.25 + 0.02 * (double)i;
    }
    cp2k_hpc_pw_pair_yz_fw_pack(g.handles[ip], ra[ip], rb[ip], 1.0, 1.0);
  }
  sim_alltoallv(&g, 0, 0);
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_ray_x_fw_store(g.handles[ip], 1.0 / (double)(nx * ny * nz));

  /* Now call pair_scatter_store on all ranks: rank 0 has ngpts=0, NULL ptrs;
   * other ranks pass zero spectra. All ranks must return 1 and produce 0.0. */
  for (int ip = 0; ip < NP; ip++) {
    int32_t ng = g.ngpts[ip];
    double *zbuf = (ng > 0) ? (double *)calloc((size_t)(2 * ng), sizeof(double))
                            : NULL;
    int32_t ok = cp2k_hpc_pw_pair_scatter_store(g.handles[ip], zbuf, zbuf);
    free(zbuf);
    if (ok != 1) {
      fprintf(stderr, "FAIL [empty_ngpts]: rank %d returned %d (expected 1)\n",
              ip, ok);
      exit(1);
    }
    cp2k_hpc_pw_ray_x_bw_from_store(g.handles[ip]);
  }
  sim_alltoallv(&g, 0, 1);
  double max_v = 0.0;
  for (int ip = 0; ip < NP; ip++) {
    cp2k_hpc_pw_pair_yz_bw_unpack(g.handles[ip], da[ip], db[ip], 0);
    int64_t np_loc = (int64_t)g.x_cnt[ip] * ny * nz;
    for (int64_t i = 0; i < np_loc; i++) {
      if (!isfinite(da[ip][i]) || !isfinite(db[ip][i])) {
        fprintf(stderr, "FAIL [empty_ngpts]: non-finite output\n");
        exit(1);
      }
      max_v = fmax(max_v, fmax(fabs(da[ip][i]), fabs(db[ip][i])));
    }
  }
  if (max_v > 0.0) {
    fprintf(stderr, "FAIL [empty_ngpts]: stale z_rays not zeroed (%.3e)\n",
            max_v);
    exit(1);
  }
  printf("[PAIR_SCATTER ngpts==0 empty rank      ] ok=1 | max_v=%.3e\n", max_v);
  for (int ip = 0; ip < NP; ip++) {
    free(ra[ip]);
    free(rb[ip]);
    free(da[ip]);
    free(db[ip]);
  }
  free_sim_grid(&g);
}

static void test_rs_pw_gidx_fuse(const char *label, int grid_id, int nx, int ny,
                                 int nz, int grid_span, int want_half) {
  sim_grid_t g;
  build_sim_grid(&g, grid_id, nx, ny, nz, grid_span, 0, 1, want_half);
  sim_acquire_grid(&g, g.is_half[0], 1);
  const int64_t ntot = (int64_t)nx * ny * nz;
  const double norm = 1.0 / (double)ntot;
  const double bw_scale = 8.0;

  double *r_in[NP], *r_ref[NP], *r_got[NP];
  double *c_coarse[NP], *c_fine_ref[NP], *c_fine_got[NP];
  int32_t *gidx[NP];
  int ng_fine[NP];

  for (int ip = 0; ip < NP; ip++) {
    int64_t nloc = (int64_t)g.x_cnt[ip] * ny * nz;
    r_in[ip] = (double *)malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(double));
    r_ref[ip] =
        (double *)malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(double));
    r_got[ip] =
        (double *)malloc((size_t)(nloc > 0 ? nloc : 1) * sizeof(double));
    for (int64_t i = 0; i < nloc; i++) {
      r_in[ip][i] = sin(0.17 * (double)(i + 1) + 0.3 * ip) +
                    0.4 * cos(0.23 * (double)i - 0.5 * ip);
      r_ref[ip][i] = NAN;
      r_got[ip][i] = NAN;
    }
    int ngc = g.ngpts[ip];
    ng_fine[ip] = ngc * 2 + 7;
    c_coarse[ip] =
        (double *)calloc((size_t)(ngc > 0 ? 2 * ngc : 2), sizeof(double));
    c_fine_ref[ip] =
        (double *)malloc((size_t)(2 * ng_fine[ip]) * sizeof(double));
    c_fine_got[ip] =
        (double *)malloc((size_t)(2 * ng_fine[ip]) * sizeof(double));
    gidx[ip] = (int32_t *)malloc((size_t)(ngc > 0 ? ngc : 1) * sizeof(int32_t));
    for (int k = 0; k < 2 * ng_fine[ip]; k++) {
      double v = 0.25 * sin(0.11 * (double)k + 0.7 * ip);
      c_fine_ref[ip][k] = v;
      c_fine_got[ip][k] = v;
    }
    /* Injective 1-based strided mapping into fine grid (leaves odd/tail slots
     * untouched) */
    for (int k = 0; k < ngc; k++) {
      gidx[ip][k] = 2 * k + 4; /* 1-based in [4, 2*ngc + 2] <= ng_fine */
    }
  }

  /* 1. FW: unfused vs fused gidx_add */
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_yz_fw_pack(g.handles[ip], r_in[ip]);
  sim_alltoallv(&g, g.is_half[0], 0);
  for (int ip = 0; ip < NP; ip++) {
    cp2k_hpc_pw_r3d_x_fw_gather(g.handles[ip], norm, c_coarse[ip]);
    for (int k = 0; k < g.ngpts[ip]; k++) {
      int fg = gidx[ip][k] - 1;
      c_fine_ref[ip][2 * fg + 0] += c_coarse[ip][2 * k + 0];
      c_fine_ref[ip][2 * fg + 1] += c_coarse[ip][2 * k + 1];
    }
  }
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_yz_fw_pack(g.handles[ip], r_in[ip]);
  sim_alltoallv(&g, g.is_half[0], 0);
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_x_fw_gather_gidx_add(g.handles[ip], norm, gidx[ip],
                                          c_fine_got[ip]);

  double fw_err = 0.0;
  for (int ip = 0; ip < NP; ip++) {
    for (int k = 0; k < 2 * ng_fine[ip]; k++) {
      if (!isfinite(c_fine_got[ip][k]) || !isfinite(c_fine_ref[ip][k])) {
        fprintf(stderr, "FAIL [%s] FW non-finite\n", label);
        exit(1);
      }
      fw_err = fmax(fw_err, fabs(c_fine_got[ip][k] - c_fine_ref[ip][k]));
    }
  }

  /* 2. BW: unfused gather + bw + scale vs fused scatter_gidx + unpack_scale */
  for (int ip = 0; ip < NP; ip++) {
    for (int k = 0; k < g.ngpts[ip]; k++) {
      int fg = gidx[ip][k] - 1;
      c_coarse[ip][2 * k + 0] = c_fine_ref[ip][2 * fg + 0];
      c_coarse[ip][2 * k + 1] = c_fine_ref[ip][2 * fg + 1];
    }
    cp2k_hpc_pw_r3d_scatter_x_bw(g.handles[ip], c_coarse[ip]);
  }
  sim_alltoallv(&g, g.is_half[0], 1);
  for (int ip = 0; ip < NP; ip++) {
    cp2k_hpc_pw_r3d_yz_bw_unpack(g.handles[ip], r_ref[ip]);
    int64_t nloc = (int64_t)g.x_cnt[ip] * ny * nz;
    for (int64_t i = 0; i < nloc; i++)
      r_ref[ip][i] *= bw_scale;
  }

  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_scatter_gidx_x_bw(g.handles[ip], c_fine_ref[ip], gidx[ip]);
  sim_alltoallv(&g, g.is_half[0], 1);
  for (int ip = 0; ip < NP; ip++)
    cp2k_hpc_pw_r3d_yz_bw_unpack_scale(g.handles[ip], bw_scale, r_got[ip]);

  double bw_err = 0.0;
  for (int ip = 0; ip < NP; ip++) {
    int64_t nloc = (int64_t)g.x_cnt[ip] * ny * nz;
    for (int64_t i = 0; i < nloc; i++) {
      if (!isfinite(r_got[ip][i]) || !isfinite(r_ref[ip][i])) {
        fprintf(stderr, "FAIL [%s] BW non-finite\n", label);
        exit(1);
      }
      bw_err = fmax(bw_err, fabs(r_got[ip][i] - r_ref[ip][i]));
    }
  }

  printf("[%-38s] fw_err=%.3e | bw_err=%.3e\n", label, fw_err, bw_err);
  if (fw_err > 1e-14 || bw_err > 1e-14) {
    fprintf(stderr, "FAIL [%s]: fw_err=%.3e bw_err=%.3e\n", label, fw_err,
            bw_err);
    exit(1);
  }
  for (int ip = 0; ip < NP; ip++) {
    free(r_in[ip]);
    free(r_ref[ip]);
    free(r_got[ip]);
    free(c_coarse[ip]);
    free(c_fine_ref[ip]);
    free(c_fine_got[ip]);
    free(gidx[ip]);
  }
  free_sim_grid(&g);
}

static void test_scratch_pool_and_pinning(void) {
  cp2k_hpc_pw_finalize();
  int64_t prr = -1, psb = -1, paux = -1;
  int32_t ppin = -1, nplans_pin = -1;
  cp2k_hpc_pw_scratch_stats(&prr, &psb, &paux, &ppin, &nplans_pin);
  if (prr != 0 || psb != 0 || paux != 0 || ppin != 0 || nplans_pin != 0) {
    fprintf(stderr, "FAIL: scratch pool not empty after finalize\n");
    exit(1);
  }

  /* 1. Half-Z right-sizing -> Full-Z on-demand growth */
  sim_grid_t g_big, g_small;
  build_sim_grid(&g_big, 501, 20, 20, 24, PW_FULLSPACE, 0, 1, 1);
  build_sim_grid(&g_small, 502, 12, 12, 14, PW_FULLSPACE, 0, 1, 1);
  if (!g_big.is_half[0] || !g_small.is_half[0]) {
    fprintf(stderr, "FAIL: expected Half-Z plans for scratch pool test\n");
    exit(1);
  }
  /* Before acquire, ensure_plan allocates 0 pool bytes */
  cp2k_hpc_pw_scratch_stats(&prr, &psb, &paux, &ppin, &nplans_pin);
  if (prr != 0 || psb != 0 || paux != 0) {
    fprintf(stderr, "FAIL: ensure_plan eagerly allocated scratch pool\n");
    exit(1);
  }

  void *rr1 = NULL, *sb1 = NULL, *rr2 = NULL, *sb2 = NULL;
  int64_t rrl1 = 0, sbl1 = 0, rrl2 = 0, sbl2 = 0;
  const int32_t *fsc = NULL, *fsd = NULL, *frc = NULL, *frd = NULL;
  const int32_t *bsc = NULL, *bsd = NULL, *brc = NULL, *brd = NULL;

  /* Release non-zero rank handles so only rank-0 handles of g_big/g_small
   * remain pinned in this single-rank pool test. */
  for (int ip = 1; ip < NP; ip++) {
    cp2k_hpc_pw_plan_release(g_big.handles[ip]);
    g_big.handles[ip] = -1;
    cp2k_hpc_pw_plan_release(g_small.handles[ip]);
    g_small.handles[ip] = -1;
  }

  /* 0. Lookup-pin protection BEFORE acquire: LRU flood must NOT evict
   * g_big.handles[0] even before acquire_mpi_bufs is called. */
  int32_t pinned_h = g_big.handles[0];
  for (int id = 600; id < 635; id++) {
    int32_t is_h = 0;
    int32_t h = cp2k_hpc_pw_plan_ensure(
        id, g_small.nx, g_small.ny, g_small.nz, g_small.x_cnt[0], NP, 0,
        g_small.max_nray, g_small.yzp, g_small.nyzray, g_small.x_start,
        g_small.x_cnt, PW_FULLSPACE, 0, g_small.ngpts[0], g_small.g_hat[0], 1,
        1, &is_h);
    if (h == pinned_h || h == g_small.handles[0]) {
      fprintf(stderr, "FAIL: LRU evicted lookup-pinned plan slot %d!\n", h);
      exit(1);
    }
    if (h >= 0)
      cp2k_hpc_pw_plan_release(h);
  }

  /* 0b. Incompatible use_half=1 + need_yz=2 (C2C) MUST be rejected cleanly */
  {
    void *rr_bad = (void *)0x1, *sb_bad = (void *)0x1;
    int64_t rrl_bad = -1, sbl_bad = -1;
    const int32_t *fsc_b = (const int32_t *)0x1;
    int32_t bad_rc = cp2k_hpc_pw_acquire_mpi_bufs(
        g_big.handles[0], 1, 2, &rr_bad, &rrl_bad, &sb_bad, &sbl_bad, &fsc_b,
        NULL, NULL, NULL, NULL, NULL, NULL, NULL);
    if (bad_rc != 0 || rr_bad != NULL || sb_bad != NULL || rrl_bad != 0 ||
        sbl_bad != 0 || fsc_b != NULL) {
      fprintf(stderr,
              "FAIL: use_half=1 + need_yz=2 was not rejected (rc=%d)\n",
              bad_rc);
      exit(1);
    }
  }

  /* 1. Acquire Half-Z on g_big rank 0 (with R2C YZ preflight) */
  if (cp2k_hpc_pw_acquire_mpi_bufs(g_big.handles[0], 1, 1, &rr1, &rrl1, &sb1,
                                    &sbl1, &fsc, &fsd, &frc, &frd, &bsc, &bsd,
                                    &brc, &brd) != 1 ||
      !fsc || !fsd || !frc || !frd || !bsc || !bsd || !brc || !brd) {
    fprintf(stderr, "FAIL: Half-Z acquire_mpi_bufs failed\n");
    exit(1);
  }
  cp2k_hpc_pw_scratch_stats(&prr, &psb, &paux, &ppin, &nplans_pin);
  int64_t full_rr_est = (int64_t)g_big.x_cnt[0] * g_big.ny * g_big.nz;
  if (ppin != 1 || nplans_pin != 2 || prr <= 0 || prr >= full_rr_est ||
      paux <= 0 || paux >= (int64_t)g_big.nx * g_big.nyzray[0]) {
    fprintf(stderr,
            "FAIL: Half-Z right-sizing failed (prr=%lld full_est=%lld "
            "paux=%lld ppin=%d nplans_pin=%d)\n",
            (long long)prr, (long long)full_rr_est, (long long)paux, ppin,
            nplans_pin);
    exit(1);
  }
  int64_t half_rr_cap = prr;
  int64_t half_sb_cap = psb;

  /* 1b. Nested same-handle acquisition (Half-Z -> Full-Z) MUST be rejected
   * cleanly without sharing or underrunning live Half-Z buffers. */
  void *rr_nest = (void *)0x1, *sb_nest = (void *)0x1;
  int64_t rrl_nest = -1, sbl_nest = -1;
  const int32_t *fsc_n = (const int32_t *)0x1, *bsd_n = (const int32_t *)0x1;
  int32_t nest_rc = cp2k_hpc_pw_acquire_mpi_bufs(
      g_big.handles[0], 0, 2, &rr_nest, &rrl_nest, &sb_nest, &sbl_nest, &fsc_n,
      NULL, NULL, NULL, NULL, &bsd_n, NULL, NULL);
  if (nest_rc != 0 || rr_nest != NULL || sb_nest != NULL || rrl_nest != 0 ||
      sbl_nest != 0 || fsc_n != NULL || bsd_n != NULL) {
    fprintf(stderr,
            "FAIL: nested same-handle Half-Z->Full-Z acquire was not rejected "
            "(rc=%d)\n",
            nest_rc);
    exit(1);
  }
  /* Live Half-Z buffers must remain intact & writable under ASan */
  memset(rr1, 0, (size_t)rrl1 * sizeof(fftw_complex));
  memset(sb1, 0, (size_t)sbl1 * sizeof(fftw_complex));

  /* Trigger aux_buf (gin_half / z_rays shared) while pinned */
  double *dummy_c1d = (double *)calloc(
      (size_t)(g_big.ngpts[0] > 0 ? g_big.ngpts[0] : 1) * 2, sizeof(double));
  cp2k_hpc_pw_r3d_scatter_store(g_big.handles[0], dummy_c1d);
  cp2k_hpc_pw_r3d_x_fw_gather(g_big.handles[0], 1.0, dummy_c1d);
  cp2k_hpc_pw_scratch_stats(&prr, &psb, &paux, &ppin, &nplans_pin);
  if (paux <= 0 || paux >= (int64_t)g_big.nx * g_big.nyzray[0]) {
    fprintf(stderr, "FAIL: aux_buf not right-sized to Half-Z (paux=%lld)\n",
            (long long)paux);
    exit(1);
  }
  free(dummy_c1d);

  /* 2. Concurrent different-handle borrow fallback on g_small while g_big
   * holds pool */
  if (cp2k_hpc_pw_acquire_mpi_bufs(g_small.handles[0], 1, 1, &rr2, &rrl2, &sb2,
                                    &sbl2, &fsc, &fsd, &frc, &frd, &bsc, &bsd,
                                    &brc, &brd) != 1) {
    fprintf(stderr, "FAIL: different-handle nested borrow failed\n");
    exit(1);
  }
  if (rr2 == NULL || sb2 == NULL || rr2 == rr1 || sb2 == sb1) {
    fprintf(stderr, "FAIL: nested borrow did not fall back to private buf\n");
    exit(1);
  }
  cp2k_hpc_pw_scratch_stats(&prr, &psb, &paux, &ppin, &nplans_pin);
  if (ppin != 1 || nplans_pin != 2) {
    fprintf(stderr, "FAIL: nested pin count wrong (%d, %d)\n", ppin,
            nplans_pin);
    exit(1);
  }
  cp2k_hpc_pw_release_mpi_bufs(g_small.handles[0]);
  cp2k_hpc_pw_release_mpi_bufs(g_big.handles[0]);
  cp2k_hpc_pw_scratch_stats(&prr, &psb, &paux, &ppin, &nplans_pin);
  if (ppin != 0 || nplans_pin != 2) {
    fprintf(stderr, "FAIL: pool not unpinned after buffer release\n");
    exit(1);
  }

  /* 3. Multi-grid scratch sharing: g_small now borrows exact same pool bufs */
  if (cp2k_hpc_pw_acquire_mpi_bufs(g_small.handles[0], 1, 1, &rr2, &rrl2, &sb2,
                                    &sbl2, &fsc, &fsd, &frc, &frd, &bsc, &bsd,
                                    &brc, &brd) != 1) {
    fprintf(stderr, "FAIL: g_small acquire failed\n");
    exit(1);
  }
  if (rr2 != rr1 || sb2 != sb1) {
    fprintf(stderr, "FAIL: g_small did not reuse shared pool buffers\n");
    exit(1);
  }
  cp2k_hpc_pw_release_mpi_bufs(g_small.handles[0]);
  cp2k_hpc_pw_plan_release(g_small.handles[0]);
  g_small.handles[0] = -1;

  /* 4. On-demand Full-Z growth when use_half=0 requested on g_big (with C2C YZ preflight) */
  if (cp2k_hpc_pw_acquire_mpi_bufs(g_big.handles[0], 0, 2, &rr1, &rrl1, &sb1,
                                    &sbl1, &fsc, &fsd, &frc, &frd, &bsc, &bsd,
                                    &brc, &brd) != 1) {
    fprintf(stderr, "FAIL: Full-Z acquire failed\n");
    exit(1);
  }
  cp2k_hpc_pw_scratch_stats(&prr, &psb, &paux, &ppin, &nplans_pin);
  if (prr <= half_rr_cap || psb <= half_sb_cap) {
    fprintf(stderr,
            "FAIL: Full-Z growth failed (prr=%lld<=%lld psb=%lld<=%lld)\n",
            (long long)prr, (long long)half_rr_cap, (long long)psb,
            (long long)half_sb_cap);
    exit(1);
  }

  /* 5. Re-lookup g_big.handles[0]: must still hit exact same slot */
  int32_t is_h_chk = 0;
  int32_t h_chk = cp2k_hpc_pw_plan_ensure(
      5010, g_big.nx, g_big.ny, g_big.nz, g_big.x_cnt[0], NP, 0, g_big.max_nray,
      g_big.yzp, g_big.nyzray, g_big.x_start, g_big.x_cnt, PW_FULLSPACE, 0,
      g_big.ngpts[0], g_big.g_hat[0], 1, 1, &is_h_chk);
  if (h_chk != pinned_h) {
    fprintf(stderr, "FAIL: pinned plan lost after LRU pressure (%d != %d)\n",
            h_chk, pinned_h);
    exit(1);
  }
  cp2k_hpc_pw_plan_release(h_chk);

  /* 6. Clean finalize after releasing all leases & plan pins: immediate free
   *    before fftw_cleanup() (no deferred live FFTW plan handles). */
  cp2k_hpc_pw_release_mpi_bufs(pinned_h);
  cp2k_hpc_pw_plan_release(pinned_h);
  g_big.handles[0] = -1;
  cp2k_hpc_pw_scratch_stats(&prr, &psb, &paux, &ppin, &nplans_pin);
  if (ppin != 0 || nplans_pin != 0 || prr <= 0) {
    fprintf(stderr, "FAIL: unexpected pin state before finalize (%d/%d)\n", ppin,
            nplans_pin);
    exit(1);
  }
  cp2k_hpc_pw_finalize();
  cp2k_hpc_pw_scratch_stats(&prr, &psb, &paux, &ppin, &nplans_pin);
  if (ppin != 0 || nplans_pin != 0 || prr != 0 || psb != 0 || paux != 0) {
    fprintf(stderr,
            "FAIL: finalize did not immediately free pool & plans "
            "(rr=%lld sb=%lld aux=%lld pin=%d/%d)\n",
            (long long)prr, (long long)psb, (long long)paux, ppin, nplans_pin);
    exit(1);
  }

  free_sim_grid(&g_big);
  free_sim_grid(&g_small);
  printf("PASS [scratch_pool]: Half-Z right-size -> Full-Z grow, multi-grid "
         "sharing, aux reuse, nested/legacy conflict, LRU pin, clean finalize\n");
}

static void test_uks_grad_half_vs_full_and_empty(void) {
  /* 1. Parity between Half-Z per-spin Hermitian gradient and Full-Z paired
   * gradient on both even (16x16x18) and odd (15x17x19) grids. */
  const int dims[2][3] = {{16, 16, 18}, {15, 17, 19}};
  const double b_vec[3] = {0.57, 0.43, 0.39};
  for (int ic = 0; ic < 2; ic++) {
    const int nx = dims[ic][0], ny = dims[ic][1], nz = dims[ic][2];
    const int nyq[3] = {(nx & 1) ? (nx + 1) : -(nx / 2),
                        (ny & 1) ? (ny + 1) : -(ny / 2),
                        (nz & 1) ? (nz + 1) : -(nz / 2)};
    sim_grid_t g_full, g_half;
    build_sim_grid(&g_full, 710 + ic * 2, nx, ny, nz, PW_FULLSPACE, 0, 1, 0);
    build_sim_grid(&g_half, 711 + ic * 2, nx, ny, nz, PW_FULLSPACE, 0, 1, 1);
    sim_acquire_grid(&g_full, 0, 2);
    sim_acquire_grid(&g_half, 1, 1);
    if (!g_half.is_half[0]) {
      fprintf(stderr, "FAIL: expected is_half=1 for UKS grad half parity\n");
      exit(1);
    }

    double *rg1[NP], *rg2[NP];
    double *da_f[3][NP], *db_f[3][NP], *da_h[3][NP], *db_h[3][NP];
    for (int ip = 0; ip < NP; ip++) {
      int ng = g_full.ngpts[ip];
      rg1[ip] = (double *)calloc((size_t)(ng > 0 ? ng : 1) * 2, sizeof(double));
      rg2[ip] = (double *)calloc((size_t)(ng > 0 ? ng : 1) * 2, sizeof(double));
      for (int g = 0; g < ng; g++) {
        rg1[ip][2 * g + 0] = sin(0.13 * (g + 1) + 0.7 * ip);
        rg1[ip][2 * g + 1] = cos(0.19 * (g + 1) - 0.5 * ip);
        rg2[ip][2 * g + 0] = cos(0.17 * (g + 1) + 0.3 * ip);
        rg2[ip][2 * g + 1] = sin(0.23 * (g + 1) + 0.9 * ip);
      }
      size_t rsz = (size_t)g_full.x_cnt[ip] * (size_t)ny * (size_t)nz;
      for (int d = 0; d < 3; d++) {
        da_f[d][ip] = (double *)calloc(rsz > 0 ? rsz : 1, sizeof(double));
        db_f[d][ip] = (double *)calloc(rsz > 0 ? rsz : 1, sizeof(double));
        da_h[d][ip] = (double *)calloc(rsz > 0 ? rsz : 1, sizeof(double));
        db_h[d][ip] = (double *)calloc(rsz > 0 ? rsz : 1, sizeof(double));
      }
    }

    /* Full-Z paired reference */
    for (int ip = 0; ip < NP; ip++) {
      if (cp2k_hpc_pw_pair_scatter_store(g_full.handles[ip], rg1[ip],
                                          rg2[ip]) != 1) {
        fprintf(stderr, "FAIL: pair_scatter_store failed in parity test\n");
        exit(1);
      }
    }
    for (int d = 0; d < 3; d++) {
      for (int ip = 0; ip < NP; ip++)
        cp2k_hpc_pw_ray_derive_x_bw(g_full.handles[ip], d, b_vec[d], nyq[d]);
      sim_alltoallv(&g_full, 0, 1);
      for (int ip = 0; ip < NP; ip++)
        cp2k_hpc_pw_pair_yz_bw_unpack(g_full.handles[ip], da_f[d][ip],
                                       db_f[d][ip], 0);
    }

    /* Half-Z per-spin path */
    for (int ispin = 0; ispin < 2; ispin++) {
      for (int ip = 0; ip < NP; ip++)
        cp2k_hpc_pw_r3d_scatter_store(g_half.handles[ip],
                                       ispin == 0 ? rg1[ip] : rg2[ip]);
      for (int d = 0; d < 3; d++) {
        for (int ip = 0; ip < NP; ip++)
          cp2k_hpc_pw_ray_derive_x_bw_rks(g_half.handles[ip], d, b_vec[d],
                                           nyq[d]);
        sim_alltoallv(&g_half, 1, 1);
        for (int ip = 0; ip < NP; ip++)
          cp2k_hpc_pw_r3d_yz_bw_unpack(
              g_half.handles[ip], ispin == 0 ? da_h[d][ip] : db_h[d][ip]);
      }
    }

    double max_err = 0.0, max_ref = 0.0;
    for (int d = 0; d < 3; d++) {
      for (int ip = 0; ip < NP; ip++) {
        size_t rsz = (size_t)g_full.x_cnt[ip] * (size_t)ny * (size_t)nz;
        for (size_t k = 0; k < rsz; k++) {
          if (!isfinite(da_h[d][ip][k]) || !isfinite(db_h[d][ip][k]) ||
              !isfinite(da_f[d][ip][k]) || !isfinite(db_f[d][ip][k])) {
            fprintf(stderr, "FAIL: non-finite UKS grad at d=%d ip=%d k=%zu\n",
                    d, ip, k);
            exit(1);
          }
          double ea = fabs(da_h[d][ip][k] - da_f[d][ip][k]);
          double eb = fabs(db_h[d][ip][k] - db_f[d][ip][k]);
          if (ea > max_err) max_err = ea;
          if (eb > max_err) max_err = eb;
          double ra = fabs(da_f[d][ip][k]);
          double rb = fabs(db_f[d][ip][k]);
          if (ra > max_ref) max_ref = ra;
          if (rb > max_ref) max_ref = rb;
        }
      }
    }
    double rel = max_err / (max_ref + 1e-30);
    if (rel > 1e-13) {
      fprintf(stderr, "FAIL: UKS Half-Z vs Full-Z grad %dx%dx%d rel=%.3e\n", nx,
              ny, nz, rel);
      exit(1);
    }
    printf("[UKS Half-Z vs Full-Z Grad %2dx%2dx%2d   ] rel=%.3e PASS\n", nx, ny,
           nz, rel);

    for (int ip = 0; ip < NP; ip++) {
      free(rg1[ip]);
      free(rg2[ip]);
      for (int d = 0; d < 3; d++) {
        free(da_f[d][ip]);
        free(db_f[d][ip]);
        free(da_h[d][ip]);
        free(db_h[d][ip]);
      }
    }
    free_sim_grid(&g_full);
    free_sim_grid(&g_half);
  }

  /* 2. Empty-rank safety: ngpts == 0 && nrays_self_half > 0 on Half-Z plan */
  sim_grid_t g_e;
  build_sim_grid(&g_e, 720, 16, 16, 18, PW_FULLSPACE, 0, 1, 1);
  int32_t is_h = 0;
  int32_t h_empty = cp2k_hpc_pw_plan_ensure(
      721, g_e.nx, g_e.ny, g_e.nz, g_e.x_cnt[0], NP, 0, g_e.max_nray, g_e.yzp,
      g_e.nyzray, g_e.x_start, g_e.x_cnt, PW_FULLSPACE, 0, 0, NULL, 1, 1,
      &is_h);
  if (h_empty < 0 || !is_h) {
    fprintf(stderr, "FAIL: empty-rank Half-Z plan_ensure failed\n");
    exit(1);
  }
  void *rr_e = NULL, *sb_e = NULL;
  int64_t rrl_e = 0, sbl_e = 0;
  const int32_t *fsc_e = NULL, *fsd_e = NULL, *frc_e = NULL, *frd_e = NULL;
  const int32_t *bsc_e = NULL, *bsd_e = NULL, *brc_e = NULL, *brd_e = NULL;
  if (cp2k_hpc_pw_acquire_mpi_bufs(h_empty, 1, 1, &rr_e, &rrl_e, &sb_e, &sbl_e,
                                    &fsc_e, &fsd_e, &frc_e, &frd_e, &bsc_e,
                                    &bsd_e, &brc_e, &brd_e) != 1 ||
      !sb_e || sbl_e <= 0 || !bsc_e || !bsd_e) {
    fprintf(stderr, "FAIL: empty-rank acquire_mpi_bufs failed\n");
    exit(1);
  }
  /* Poison sb_e with non-zero values before empty-rank scatter + backward X */
  double *sb_d = (double *)sb_e;
  for (int64_t k = 0; k < 2 * sbl_e; ++k)
    sb_d[k] = 123.45;
  double dummy_c[2] = {0.0, 0.0};
  cp2k_hpc_pw_r3d_scatter_store(h_empty, dummy_c);
  cp2k_hpc_pw_ray_derive_x_bw_rks(h_empty, 0, 0.5, 8);
  int64_t checked_elems = 0;
  for (int ip = 0; ip < NP; ++ip) {
    for (int32_t k = 0; k < bsc_e[ip]; ++k) {
      int64_t idx = (int64_t)bsd_e[ip] + k;
      if (sb_d[2 * idx] != 0.0 || sb_d[2 * idx + 1] != 0.0) {
        fprintf(stderr,
                "FAIL: empty-rank backward ray [%lld] not zeroed (%g, %g)\n",
                (long long)idx, sb_d[2 * idx], sb_d[2 * idx + 1]);
        exit(1);
      }
      checked_elems++;
    }
  }
  if (checked_elems <= 0) {
    fprintf(stderr, "FAIL: empty-rank test checked 0 backward-ray elements\n");
    exit(1);
  }
  cp2k_hpc_pw_release_mpi_bufs(h_empty);
  cp2k_hpc_pw_plan_release(h_empty);
  free_sim_grid(&g_e);
  printf("[UKS Half-Z ngpts==0 && nrays_half>0  ] ASan-clean + zero-fill PASS "
         "(%lld elems)\n",
         (long long)checked_elems);
}

static void test_pw_stationary_grad0_cutoff0(void) {
  const int nx = 36, ny = 24, nz = 26;
  sim_grid_t gr, gc;
  build_sim_grid(&gr, 29, nx, ny, nz, PW_HALFSPACE, 0, 1, 1);
  sim_acquire_grid(&gr, gr.is_half[0], 1);
  build_sim_grid(&gc, 30, nx, ny, nz, PW_FULLSPACE, 0, 1, 1);
  sim_acquire_grid(&gc, 0, 2);

  for (int ip = 0; ip < NP; ip++) {
    int nxl_r = gr.x_cnt[ip];
    int64_t np_r = (int64_t)nxl_r * ny * nz;
    if (np_r > 0) {
      double *dt = (double *)malloc((size_t)np_r * sizeof(double));
      double *nt = (double *)calloc((size_t)np_r, sizeof(double));
      double *dr = (double *)calloc((size_t)np_r, sizeof(double));
      for (int64_t i = 0; i < np_r; i++)
        dt[i] = 0.7;
      feclearexcept(FE_ALL_EXCEPT);
      cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(gr.handles[ip], 1, 0.0, dt, nt,
                                              dr);
      int fpe = fetestexcept(FE_DIVBYZERO | FE_INVALID);
      if (fpe != 0) {
        fprintf(stderr, "FAIL [pw r3d stationary cutoff=0]: fpe=0x%x\n", fpe);
        exit(1);
      }
      for (int64_t i = 0; i < np_r; i++) {
        if (dt[i] != 0.0) {
          fprintf(stderr, "FAIL [pw r3d stationary cutoff=0]: nonzero\n");
          exit(1);
        }
      }
      dt[0] = 0.5;
      dt[np_r - 1] = 0.5;
      nt[0] = NAN;
      nt[np_r - 1] = NAN;
      cp2k_hpc_pw_r3d_xc_div_post_yz_fw_pack(gr.handles[ip], 1, 0.0, dt, nt,
                                              dr);
      if (!isnan(dt[0]) || !isnan(dt[np_r - 1])) {
        fprintf(stderr, "FAIL [pw r3d_div_post active norm=NaN]\n");
        exit(1);
      }
      free(dt);
      free(nt);
      free(dr);
    }

    int nxl_c = gc.x_cnt[ip];
    int64_t np_c = (int64_t)nxl_c * ny * nz;
    if (np_c > 0) {
      double *dt = (double *)malloc((size_t)np_c * sizeof(double));
      double *nt = (double *)calloc((size_t)np_c, sizeof(double));
      double *da = (double *)malloc((size_t)np_c * sizeof(double));
      double *na = (double *)calloc((size_t)np_c, sizeof(double));
      double *db = (double *)malloc((size_t)np_c * sizeof(double));
      double *nb = (double *)calloc((size_t)np_c, sizeof(double));
      double *dra = (double *)calloc((size_t)np_c, sizeof(double));
      double *drb = (double *)calloc((size_t)np_c, sizeof(double));
      for (int64_t i = 0; i < np_c; i++) {
        dt[i] = 0.7;
        da[i] = -0.4;
        db[i] = 0.6;
      }
      feclearexcept(FE_ALL_EXCEPT);
      cp2k_hpc_pw_xc_div_post_yz_fw_pack(gc.handles[ip], 1, 1, 0.0, da, na, db,
                                          nb, dt, nt, dra, drb);
      int fpe = fetestexcept(FE_DIVBYZERO | FE_INVALID);
      if (fpe != 0) {
        fprintf(stderr, "FAIL [pw xc stationary cutoff=0]: fpe=0x%x\n", fpe);
        exit(1);
      }
      for (int64_t i = 0; i < np_c; i++) {
        if (dt[i] != 0.0 || da[i] != 0.0 || db[i] != 0.0) {
          fprintf(stderr, "FAIL [pw xc stationary cutoff=0]: nonzero\n");
          exit(1);
        }
      }
      da[0] = 0.5;
      da[np_c - 1] = 0.5;
      na[0] = NAN;
      na[np_c - 1] = NAN;
      cp2k_hpc_pw_xc_div_post_yz_fw_pack(gc.handles[ip], 1, 0, 0.0, da, na, db,
                                          nb, NULL, NULL, dra, drb);
      if (!isnan(da[0]) || !isnan(da[np_c - 1])) {
        fprintf(stderr, "FAIL [pw xc_div_post active norm=NaN]\n");
        exit(1);
      }
      free(dt);
      free(nt);
      free(da);
      free(na);
      free(db);
      free(nb);
      free(dra);
      free(drb);
    }
  }
  free_sim_grid(&gr);
  free_sim_grid(&gc);
  printf("[PW Stationary grad==0 cutoff==0 + NaN norm] ASan+FPE PASS\n");
}

int main(void) {
  test_real_case("FULLSPACE empty X slabs", 101, 2, 8, 8, PW_FULLSPACE, 0, 1, 1);
  test_real_case("HALFSPACE even 16x16x18 (sph=0)", 1, 16, 16, 18, PW_HALFSPACE,
                 0, 1, 1);
  test_real_case("HALFSPACE even 16x16x18 (sph=1)", 2, 16, 16, 18, PW_HALFSPACE,
                 1, 1, 1);
  test_real_case("HALFSPACE odd  15x17x19 (sph=1)", 3, 15, 17, 19, PW_HALFSPACE,
                 1, 1, 1);
  test_real_case("HALFSPACE mix  16x15x20 (sph=0)", 4, 16, 15, 20, PW_HALFSPACE,
                 0, 1, 1);
  test_real_case("FULLSPACE paired even 16x16x18", 5, 16, 16, 18, PW_FULLSPACE,
                 0, 1, 1);
  test_real_case("FULLSPACE paired odd  15x17x19", 6, 15, 17, 19, PW_FULLSPACE,
                 0, 1, 1);
  test_real_case("FULLSPACE paired sph  16x16x18", 7, 16, 16, 18, PW_FULLSPACE,
                 1, 1, 1);
  test_real_case("FULLSPACE unpaired fallback 16x16x18", 8, 16, 16, 18,
                 PW_FULLSPACE, 0, 0, 1);
  test_real_case("FULLSPACE want_half=0 16x16x18", 9, 16, 16, 18, PW_FULLSPACE,
                 0, 1, 0);
  test_real_case("HALFSPACE 8x8-SIMD 36x24x26 (sph=1)", 12, 36, 24, 26,
                 PW_HALFSPACE, 1, 1, 1);
  test_real_case("FULLSPACE 8x8-SIMD 36x24x26 (pair=1)", 13, 36, 24, 26,
                 PW_FULLSPACE, 0, 1, 1);
  test_real_case("FULLSPACE tiled-pack 16x128x130", 15, 16, 128, 130,
                 PW_FULLSPACE, 0, 1, 1);
  test_complex_and_ray_xc(10, 16, 16, 18);
  test_complex_and_ray_xc(11, 15, 17, 19);
  test_complex_and_ray_xc(14, 36, 24, 26);
  test_complex_and_ray_xc(16, 16, 128, 130);
  test_rks_ray_xc("HALFSPACE even 16x16x18 tot=1", 17, 16, 16, 18, PW_HALFSPACE,
                  0, 1, 1, 1);
  test_rks_ray_xc("HALFSPACE odd  15x17x19 tot=0", 18, 15, 17, 19, PW_HALFSPACE,
                  0, 1, 1, 0);
  test_rks_ray_xc("HALFSPACE 8x8  36x24x26 tot=1", 19, 36, 24, 26, PW_HALFSPACE,
                  0, 1, 1, 1);
  test_rks_ray_xc("FULLSPACE full 16x16x18 tot=0", 20, 16, 16, 18, PW_FULLSPACE,
                  0, 1, 0, 0);
  test_pair_scatter_store("PAIR_SCATTER even 16x16x18 full", 21, 16, 16, 18, 1,
                          0);
  test_pair_scatter_store("PAIR_SCATTER odd  15x17x19 full", 22, 15, 17, 19, 1,
                          0);
  test_pair_scatter_store("PAIR_SCATTER even 16x16x18 partial", 23, 16, 16, 18,
                          1, 1);
  test_pair_scatter_store("PAIR_SCATTER unpaired fallback", 24, 16, 16, 18, 0,
                          0);
  test_pair_scatter_store_empty_ngpts();
  test_rs_pw_gidx_fuse("RS_PW_FUSE HALFSPACE even 16x16x18", 25, 16, 16, 18,
                       PW_HALFSPACE, 1);
  test_rs_pw_gidx_fuse("RS_PW_FUSE FULLSPACE even 16x16x18", 26, 16, 16, 18,
                       PW_FULLSPACE, 1);
  test_rs_pw_gidx_fuse("RS_PW_FUSE FULLSPACE odd  15x17x19", 27, 15, 17, 19,
                       PW_FULLSPACE, 1);
  test_rs_pw_gidx_fuse("RS_PW_FUSE FULLSPACE full 16x16x18", 28, 16, 16, 18,
                       PW_FULLSPACE, 0);
  test_derive_and_boxes();
  test_pw_copy_pack_kernels();
  test_pw_axpy_and_gidx();
  test_scratch_pool_and_pinning();
  test_uks_grad_half_vs_full_and_empty();
  test_pw_stationary_grad0_cutoff0();
  cp2k_hpc_pw_finalize();
  printf("ALL PW/FFT LEGALITY TESTS PASSED (0 leaks expected under "
         "ASan/UBSan)!\n");
  return 0;
}
