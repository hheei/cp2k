/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 4 (Grid Collocate/Integrate) Thin C Bridge       */
/*                                                                            */
/*  Zero heap allocations, thread-safe const lookup tables, bare-ptr AOT ABI. */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_grid.h"
#include "cp2k_mlir_common.h"

#include <string.h>

#define MLIR_MC_STRIDE 64
#define MLIR_MC_MAX_L 4
#define MLIR_Z2XY_MAX_LP 6
#define MLIR_COL_FUSED_MAX_LP 5
#define MLIR_INT_FUSED_MAX_LP 6

typedef void (*mc_fn_t)(const double *, double *, int64_t, double, double,
                        double);
typedef void (*z2xy_fn_t)(const double *, int64_t, int64_t, int64_t,
                          const double *, double *);
typedef void (*col_plane_fn_t)(const double *, const double *, const double *,
                               const int32_t *, const int32_t *,
                               const int32_t *, const int32_t *, int64_t,
                               int64_t, int64_t, int64_t, int64_t, int64_t,
                               double *);
typedef void (*int_plane_fn_t)(const double *, const double *, const int32_t *,
                               const int32_t *, const int32_t *,
                               const int32_t *, int64_t, int64_t, int64_t,
                               int64_t, int64_t, int64_t, const double *,
                               double *);

/* AOT-compiled MLIR kernel declarations (bare-ptr C ABI) */
#define DECL_MC(L)                                                             \
  extern void mlir_grid_move_center_l##L##_fwd(const double *, double *,       \
                                               int64_t, double, double,        \
                                               double);                        \
  extern void mlir_grid_move_center_l##L##_adj(const double *, double *,       \
                                               int64_t, double, double,        \
                                               double)
DECL_MC(1);
DECL_MC(2);
DECL_MC(3);
DECL_MC(4);
#undef DECL_MC

#define DECL_Z2XY(LP)                                                          \
  extern void mlir_grid_cxyz_to_cxy_col_lp##LP(const double *, int64_t,        \
                                               int64_t, int64_t,               \
                                               const double *, double *);      \
  extern void mlir_grid_cxy_to_cxyz_int_lp##LP(const double *, int64_t,        \
                                               int64_t, int64_t,               \
                                               const double *, double *)
DECL_Z2XY(0);
DECL_Z2XY(1);
DECL_Z2XY(2);
DECL_Z2XY(3);
DECL_Z2XY(4);
DECL_Z2XY(5);
DECL_Z2XY(6);
#undef DECL_Z2XY

#define DECL_COL(LP)                                                           \
  extern void mlir_grid_plane_col_lp##LP(                                      \
      const double *, const double *, const double *, const int32_t *,         \
      const int32_t *, const int32_t *, const int32_t *, int64_t, int64_t,     \
      int64_t, int64_t, int64_t, int64_t, double *)
DECL_COL(0);
DECL_COL(1);
DECL_COL(2);
DECL_COL(3);
DECL_COL(4);
DECL_COL(5);
#undef DECL_COL

#define DECL_INT(LP)                                                           \
  extern void mlir_grid_plane_int_lp##LP(                                      \
      const double *, const double *, const int32_t *, const int32_t *,        \
      const int32_t *, const int32_t *, int64_t, int64_t, int64_t, int64_t,    \
      int64_t, int64_t, const double *, double *)
DECL_INT(0);
DECL_INT(1);
DECL_INT(2);
DECL_INT(3);
DECL_INT(4);
DECL_INT(5);
DECL_INT(6);
#undef DECL_INT

static const mc_fn_t kMcFwd[MLIR_MC_MAX_L + 1] = {
    NULL, mlir_grid_move_center_l1_fwd, mlir_grid_move_center_l2_fwd,
    mlir_grid_move_center_l3_fwd, mlir_grid_move_center_l4_fwd};
static const mc_fn_t kMcAdj[MLIR_MC_MAX_L + 1] = {
    NULL, mlir_grid_move_center_l1_adj, mlir_grid_move_center_l2_adj,
    mlir_grid_move_center_l3_adj, mlir_grid_move_center_l4_adj};

static const z2xy_fn_t kZ2xyCol[MLIR_Z2XY_MAX_LP + 1] = {
    mlir_grid_cxyz_to_cxy_col_lp0, mlir_grid_cxyz_to_cxy_col_lp1,
    mlir_grid_cxyz_to_cxy_col_lp2, mlir_grid_cxyz_to_cxy_col_lp3,
    mlir_grid_cxyz_to_cxy_col_lp4, mlir_grid_cxyz_to_cxy_col_lp5,
    mlir_grid_cxyz_to_cxy_col_lp6};
static const z2xy_fn_t kZ2xyInt[MLIR_Z2XY_MAX_LP + 1] = {
    mlir_grid_cxy_to_cxyz_int_lp0, mlir_grid_cxy_to_cxyz_int_lp1,
    mlir_grid_cxy_to_cxyz_int_lp2, mlir_grid_cxy_to_cxyz_int_lp3,
    mlir_grid_cxy_to_cxyz_int_lp4, mlir_grid_cxy_to_cxyz_int_lp5,
    mlir_grid_cxy_to_cxyz_int_lp6};

static const col_plane_fn_t kColPlane[MLIR_COL_FUSED_MAX_LP + 1] = {
    mlir_grid_plane_col_lp0, mlir_grid_plane_col_lp1, mlir_grid_plane_col_lp2,
    mlir_grid_plane_col_lp3, mlir_grid_plane_col_lp4, mlir_grid_plane_col_lp5};
static const int_plane_fn_t kIntPlane[MLIR_INT_FUSED_MAX_LP + 1] = {
    mlir_grid_plane_int_lp0, mlir_grid_plane_int_lp1, mlir_grid_plane_int_lp2,
    mlir_grid_plane_int_lp3, mlir_grid_plane_int_lp4, mlir_grid_plane_int_lp5,
    mlir_grid_plane_int_lp6};

/* Compile-time constant orbital exponent LUT for coset(lx, ly, lz), l = 0..4
 * (ncoset(4) = 35). Exact match to CP2K grid_common.h coset() ordering. */
static const int kNcoset[6] = {0, 1, 4, 10, 20, 35}; /* index = l + 1 */
static const uint8_t kCosetLx[35] = {
    0,                                                 /* l=0 */
    1, 0, 0,                                           /* l=1 */
    2, 1, 1, 0, 0, 0,                                  /* l=2 */
    3, 2, 2, 1, 1, 1, 0, 0, 0, 0,                      /* l=3 */
    4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0        /* l=4 */
};
static const uint8_t kCosetLy[35] = {
    0,                                                 /* l=0 */
    0, 1, 0,                                           /* l=1 */
    0, 1, 0, 2, 1, 0,                                  /* l=2 */
    0, 1, 0, 2, 1, 0, 3, 2, 1, 0,                      /* l=3 */
    0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0        /* l=4 */
};
static const uint8_t kCosetLz[35] = {
    0,                                                 /* l=0 */
    0, 0, 1,                                           /* l=1 */
    0, 0, 1, 0, 1, 2,                                  /* l=2 */
    0, 0, 1, 0, 1, 2, 0, 1, 2, 3,                      /* l=3 */
    0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4        /* l=4 */
};

static int g_grid_mode = -1;

int cp2k_mlir_grid_mode(void) {
  int v = __atomic_load_n(&g_grid_mode, __ATOMIC_RELAXED);
  if (v < 0) {
    /* CP2K_MLIR_GRID=0 disables; =1 or unset enables all (7);
     * bitmask: 1=cab<->cxyz, 2=z<->xy, 4=cxy<->grid (use 1/2/4/7 or 10+mask). */
    const char *env = getenv("CP2K_MLIR_GRID");
    if (env == NULL || env[0] == '\0') {
      v = 7;
    } else if (strcmp(env, "1") == 0 || strcmp(env, "true") == 0 ||
               strcmp(env, "on") == 0) {
      v = 7;
    } else if (strcmp(env, "0") == 0 || strcmp(env, "false") == 0 ||
               strcmp(env, "off") == 0) {
      v = 0;
    } else {
      v = atoi(env);
      if (v >= 10) v -= 10; /* e.g. 11 -> bit0 only (cab), 12 -> z2xy, 14 -> cxy_grid */
    }
    __atomic_store_n(&g_grid_mode, v, __ATOMIC_RELAXED);
  }
  return v;
}

bool cp2k_mlir_grid_cab_to_cxyz(int la_max, int la_min, int lb_max, int lb_min,
                                double prefactor, const double ra[3],
                                const double rb[3], const double rp[3],
                                const double *cab, double *cxyz) {
  if (!(cp2k_mlir_grid_mode() & 1) || la_max < 0 || lb_max < 0 ||
      la_max > MLIR_MC_MAX_L || lb_max > MLIR_MC_MAX_L) {
    return false;
  }
  if (la_min > la_max || lb_min > lb_max) {
    return true;
  }
  if (la_max == 0 && lb_max == 0) {
    cxyz[0] += prefactor * cab[0];
    return true;
  }

  const int n1 = kNcoset[la_max + 1];
  const int n2 = kNcoset[lb_max + 1];
  const int i0 = (la_min > 0) ? kNcoset[la_min] : 0;
  const int j0 = (lb_min > 0) ? kNcoset[lb_min] : 0;
  const int lp = la_max + lb_max;
  const int lp1 = lp + 1;
  const int lp1_2 = lp1 * lp1;
  const int nmax = (n1 > n2) ? n1 : n2;

  double buf1[(size_t)nmax * MLIR_MC_STRIDE];
  double buf2[(size_t)nmax * MLIR_MC_STRIDE];

  /* Pack cab[n2][n1] into stride-64 buf1, zeroing l < lmin entries if any. */
  if (i0 == 0 && j0 == 0) {
    for (int j = 0; j < n2; ++j) {
      memcpy(&buf1[j * MLIR_MC_STRIDE], &cab[j * n1],
             (size_t)n1 * sizeof(double));
    }
  } else {
    for (int j = 0; j < j0; ++j) {
      memset(&buf1[j * MLIR_MC_STRIDE], 0, (size_t)n1 * sizeof(double));
    }
    for (int j = j0; j < n2; ++j) {
      if (i0 > 0) {
        memset(&buf1[j * MLIR_MC_STRIDE], 0, (size_t)i0 * sizeof(double));
      }
      memcpy(&buf1[j * MLIR_MC_STRIDE + i0], &cab[j * n1 + i0],
             (size_t)(n1 - i0) * sizeof(double));
    }
  }

  const double *after_b = buf1;
  if (lb_max >= 1) {
    kMcFwd[lb_max](buf1, buf2, n1, rp[0] - rb[0], rp[1] - rb[1], rp[2] - rb[2]);
    after_b = buf2;
  }

  /* Accumulate into local delta so pre-existing cxyz entries are untouched. */
  double cxyz_tmp[9 * 9 * 9]; /* max lp=8 -> 729 doubles */
  const int cxyz_len = lp1 * lp1_2;
  memset(cxyz_tmp, 0, (size_t)cxyz_len * sizeof(double));

  if (la_max >= 1) {
    for (int i = 0; i < n1; ++i) {
      for (int j = 0; j < n2; ++j) {
        buf1[i * MLIR_MC_STRIDE + j] = after_b[j * MLIR_MC_STRIDE + i];
      }
    }
    kMcFwd[la_max](buf1, buf2, n2, rp[0] - ra[0], rp[1] - ra[1], rp[2] - ra[2]);
    int joff[35];
    for (int j = 0; j < n2; ++j) {
      joff[j] = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];
    }
    for (int i = 0; i < n1; ++i) {
      const double *row = &buf2[i * MLIR_MC_STRIDE];
      const int ioff = kCosetLz[i] * lp1_2 + kCosetLy[i] * lp1 + kCosetLx[i];
      for (int j = 0; j < n2; ++j) {
        cxyz_tmp[ioff + joff[j]] += row[j];
      }
    }
  } else {
    for (int j = 0; j < n2; ++j) {
      const int joff = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];
      cxyz_tmp[joff] += after_b[j * MLIR_MC_STRIDE];
    }
  }

  for (int lz = 0; lz <= lp; ++lz) {
    for (int ly = 0; ly <= lp - lz; ++ly) {
      const int base = lz * lp1_2 + ly * lp1;
      for (int lx = 0; lx <= lp - lz - ly; ++lx) {
        cxyz[base + lx] += prefactor * cxyz_tmp[base + lx];
      }
    }
  }
  return true;
}

bool cp2k_mlir_grid_cxyz_to_cab(int la_max, int la_min, int lb_max, int lb_min,
                                double prefactor, const double ra[3],
                                const double rb[3], const double rp[3],
                                double *cab, const double *cxyz) {
  if (!(cp2k_mlir_grid_mode() & 1) || la_max < 0 || lb_max < 0 ||
      la_max > MLIR_MC_MAX_L || lb_max > MLIR_MC_MAX_L) {
    return false;
  }
  if (la_min > la_max || lb_min > lb_max) {
    return true;
  }
  if (la_max == 0 && lb_max == 0) {
    cab[0] += prefactor * cxyz[0];
    return true;
  }

  const int n1 = kNcoset[la_max + 1];
  const int n2 = kNcoset[lb_max + 1];
  const int i0 = (la_min > 0) ? kNcoset[la_min] : 0;
  const int j0 = (lb_min > 0) ? kNcoset[lb_min] : 0;
  const int lp = la_max + lb_max;
  const int lp1 = lp + 1;
  const int lp1_2 = lp1 * lp1;
  const int nmax = (n1 > n2) ? n1 : n2;

  double buf1[(size_t)nmax * MLIR_MC_STRIDE];
  double buf2[(size_t)nmax * MLIR_MC_STRIDE];
  int joff[35];
  for (int j = 0; j < n2; ++j) {
    joff[j] = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];
  }

  if (la_max >= 1) {
    for (int i = 0; i < n1; ++i) {
      double *row = &buf1[i * MLIR_MC_STRIDE];
      const int ioff = kCosetLz[i] * lp1_2 + kCosetLy[i] * lp1 + kCosetLx[i];
      for (int j = 0; j < n2; ++j) {
        row[j] = prefactor * cxyz[ioff + joff[j]];
      }
    }
    kMcAdj[la_max](buf1, buf2, n2, rp[0] - ra[0], rp[1] - ra[1], rp[2] - ra[2]);
    for (int j = 0; j < n2; ++j) {
      for (int i = 0; i < n1; ++i) {
        buf1[j * MLIR_MC_STRIDE + i] = buf2[i * MLIR_MC_STRIDE + j];
      }
    }
  } else {
    for (int j = 0; j < n2; ++j) {
      buf1[j * MLIR_MC_STRIDE] = prefactor * cxyz[joff[j]];
    }
  }

  const double *out_b = buf1;
  if (lb_max >= 1) {
    kMcAdj[lb_max](buf1, buf2, n1, rp[0] - rb[0], rp[1] - rb[1], rp[2] - rb[2]);
    out_b = buf2;
  }

  for (int j = j0; j < n2; ++j) {
    const double *src = &out_b[j * MLIR_MC_STRIDE];
    double *dst = &cab[j * n1];
    for (int i = i0; i < n1; ++i) {
      dst[i] += src[i];
    }
  }
  return true;
}

bool cp2k_mlir_grid_cxyz_to_cxy_col(int lp, int k1_off, int k2_off,
                                    int pol_stride, const double *polz,
                                    const double *cxyz, double *cxy) {
  if (!(cp2k_mlir_grid_mode() & 2) || lp < 0 || lp > MLIR_Z2XY_MAX_LP) {
    return false;
  }
  kZ2xyCol[lp](polz, k1_off, k2_off, pol_stride, cxyz, cxy);
  return true;
}

bool cp2k_mlir_grid_cxy_to_cxyz_int(int lp, int k1_off, int k2_off,
                                    int pol_stride, const double *polz,
                                    const double *cxy, double *cxyz) {
  if (!(cp2k_mlir_grid_mode() & 2) || lp < 0 || lp > MLIR_Z2XY_MAX_LP) {
    return false;
  }
  kZ2xyInt[lp](polz, k1_off, k2_off, pol_stride, cxy, cxyz);
  return true;
}

bool cp2k_mlir_grid_plane_col(int lp, const double *cxy, const double *polx,
                              const double *poly, const int *mapx,
                              const int *mapy, const int *secx,
                              const int *sb_lb, int jstart, int cmax,
                              int pol_stride, int nx, int64_t p0_off,
                              int64_t p1_off, double *grid) {
  _Static_assert(sizeof(int) == sizeof(int32_t), "CP2K int must be 32-bit");
  if (!(cp2k_mlir_grid_mode() & 4) || lp < 0 || lp > MLIR_COL_FUSED_MAX_LP) {
    return false;
  }
  kColPlane[lp](cxy, polx, poly, (const int32_t *)mapx, (const int32_t *)mapy,
                (const int32_t *)secx, (const int32_t *)sb_lb, jstart, cmax,
                pol_stride, nx, p0_off, p1_off, grid);
  return true;
}

bool cp2k_mlir_grid_plane_int(int lp, const double *polx, const double *poly,
                              const int *mapx, const int *mapy, const int *secx,
                              const int *sb_lb, int jstart, int cmax,
                              int pol_stride, int nx, int64_t p0_off,
                              int64_t p1_off, const double *grid, double *cxy) {
  _Static_assert(sizeof(int) == sizeof(int32_t), "CP2K int must be 32-bit");
  if (!(cp2k_mlir_grid_mode() & 4) || lp < 0 || lp > MLIR_INT_FUSED_MAX_LP) {
    return false;
  }
  kIntPlane[lp](polx, poly, (const int32_t *)mapx, (const int32_t *)mapy,
                (const int32_t *)secx, (const int32_t *)sb_lb, jstart, cmax,
                pol_stride, nx, p0_off, p1_off, grid, cxy);
  return true;
}
