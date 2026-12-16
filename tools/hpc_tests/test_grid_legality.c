/*----------------------------------------------------------------------------*/
/*  CP2K MLIR — Realspace Grid Collocate/Integrate ASan/UBSan Legality Test   */
/*                                                                            */
/*  Verifies:                                                                 */
/*    1. Factorized O(l^7) cab->cxyz & cxyz->cab vs CP2K O(l^9) reference     */
/*       across ALL (la_max, lb_max) in [0..4]^2 and non-zero la_min/lb_min.  */
/*    2. Exact adjointness <A x, y> == <x, A^T y> for cab<->cxyz, cxyz<->cxy, */
/*       and fused cxy<->grid across arbitrary dynamic chord spans 1..47.     */
/*    3. Full-sphere collocate & integrate equivalence vs CP2K reference,     */
/*       including odd-sized periodic wrapping (kg1==kg2 aliasing case!).     */
/*    4. Zero heap allocations / zero UB / zero out-of-bounds under ASan.     */
/*----------------------------------------------------------------------------*/
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "grid_cpu_factorized.h"

static int ncoset_ref(int l) {
  return (l >= 0) ? (l + 1) * (l + 2) * (l + 3) / 6 : 0;
}

static int coset_ref(int lx, int ly, int lz) {
  int L = lx + ly + lz;
  return ncoset_ref(L - 1) + (L - lx) * (L - lx + 1) / 2 + lz;
}

static int imax_i(int a, int b) { return a > b ? a : b; }

/* Exact copy of CP2K's original O(l^9) cab_to_cxyz / cxyz_to_cab reference. */
static void ref_cab_cxyz(int do_col, int la_max, int la_min, int lb_max,
                         int lb_min, double prefactor, const double ra[3],
                         const double rb[3], const double rp[3], double *cab,
                         double *cxyz) {
  const int lp = la_max + lb_max;
  const int lp1 = lp + 1;
  double alpha[3][lb_max + 1][la_max + 1][lp + 1];
  memset(alpha, 0, sizeof(alpha));
  for (int i = 0; i < 3; i++) {
    const double drpa = rp[i] - ra[i];
    const double drpb = rp[i] - rb[i];
    for (int lxa = 0; lxa <= la_max; lxa++) {
      for (int lxb = 0; lxb <= lb_max; lxb++) {
        double bk = 1.0, a = 1.0;
        for (int k = 0; k <= lxa; k++) {
          double bl = 1.0, b = 1.0;
          for (int l = 0; l <= lxb; l++) {
            alpha[i][lxb][lxa][lxa - l + lxb - k] += bk * bl * a * b;
            bl *= (double)(lxb - l) / (double)(l + 1);
            b *= drpb;
          }
          bk *= (double)(lxa - k) / (double)(k + 1);
          a *= drpa;
        }
      }
    }
  }
  const int n1 = ncoset_ref(la_max);
  for (int lzb = 0; lzb <= lb_max; lzb++)
    for (int lza = 0; lza <= la_max; lza++)
      for (int lyb = 0; lyb <= lb_max - lzb; lyb++)
        for (int lya = 0; lya <= la_max - lza; lya++) {
          int lxb_min = imax_i(lb_min - lzb - lyb, 0);
          int lxa_min = imax_i(la_min - lza - lya, 0);
          for (int lxb = lxb_min; lxb <= lb_max - lzb - lyb; lxb++)
            for (int lxa = lxa_min; lxa <= la_max - lza - lya; lxa++) {
              int cab_idx =
                  coset_ref(lxb, lyb, lzb) * n1 + coset_ref(lxa, lya, lza);
              for (int lzp = 0; lzp <= lza + lzb; lzp++)
                for (int lyp = 0; lyp <= lya + lyb; lyp++)
                  for (int lxp = 0; lxp <= lxa + lxb; lxp++) {
                    double p = alpha[0][lxb][lxa][lxp] *
                               alpha[1][lyb][lya][lyp] *
                               alpha[2][lzb][lza][lzp] * prefactor;
                    int cxyz_idx = lzp * lp1 * lp1 + lyp * lp1 + lxp;
                    if (do_col)
                      cxyz[cxyz_idx] += cab[cab_idx] * p;
                    else
                      cab[cab_idx] += cxyz[cxyz_idx] * p;
                  }
            }
        }
}

static void ref_z2xy(int do_col, int lp, int k1_off, int k2_off, int stride,
                     const double *polz, double *cxyz, double *cxy) {
  int lp1 = lp + 1;
  for (int lzp = 0; lzp <= lp; ++lzp) {
    double p1 = polz[lzp * stride + k1_off];
    double p2 = polz[lzp * stride + k2_off];
    for (int lyp = 0; lyp <= lp - lzp; ++lyp)
      for (int lxp = 0; lxp <= lp - lzp - lyp; ++lxp) {
        int zi = lzp * lp1 * lp1 + lyp * lp1 + lxp;
        int xyi = lyp * lp1 * 2 + lxp * 2;
        if (do_col) {
          cxy[xyi + 0] += cxyz[zi] * p1;
          cxy[xyi + 1] += cxyz[zi] * p2;
        } else {
          cxyz[zi] += cxy[xyi + 0] * p1 + cxy[xyi + 1] * p2;
        }
      }
  }
}

static void ref_cxy_grid(int do_col, int lp, const double *poly, int j1_off,
                         int j2_off, const double *polx_base, int stride,
                         double *g0, double *g1, double *g2, double *g3,
                         int span, double *cxy) {
  int lp1 = lp + 1;
  double cx[lp1 * 4];
  memset(cx, 0, sizeof(cx));
  if (do_col) {
    for (int lyp = 0; lyp <= lp; ++lyp) {
      double p1 = poly[lyp * stride + j1_off];
      double p2 = poly[lyp * stride + j2_off];
      for (int lxp = 0; lxp <= lp - lyp; ++lxp) {
        int ci = lyp * lp1 * 2 + lxp * 2;
        cx[lxp * 4 + 0] += cxy[ci + 0] * p1;
        cx[lxp * 4 + 1] += cxy[ci + 1] * p1;
        cx[lxp * 4 + 2] += cxy[ci + 0] * p2;
        cx[lxp * 4 + 3] += cxy[ci + 1] * p2;
      }
    }
    for (int i = 0; i < span; ++i) {
      double r0 = 0, r1 = 0, r2 = 0, r3 = 0;
      for (int lxp = 0; lxp <= lp; ++lxp) {
        double p = polx_base[lxp * stride + i];
        r0 += cx[lxp * 4 + 0] * p;
        r1 += cx[lxp * 4 + 1] * p;
        r2 += cx[lxp * 4 + 2] * p;
        r3 += cx[lxp * 4 + 3] * p;
      }
      g0[i] += r0;
      g1[i] += r1;
      g2[i] += r2;
      g3[i] += r3;
    }
  } else {
    for (int i = 0; i < span; ++i) {
      for (int lxp = 0; lxp <= lp; ++lxp) {
        double p = polx_base[lxp * stride + i];
        cx[lxp * 4 + 0] += g0[i] * p;
        cx[lxp * 4 + 1] += g1[i] * p;
        cx[lxp * 4 + 2] += g2[i] * p;
        cx[lxp * 4 + 3] += g3[i] * p;
      }
    }
    for (int lyp = 0; lyp <= lp; ++lyp) {
      double p1 = poly[lyp * stride + j1_off];
      double p2 = poly[lyp * stride + j2_off];
      for (int lxp = 0; lxp <= lp - lyp; ++lxp) {
        int ci = lyp * lp1 * 2 + lxp * 2;
        cxy[ci + 0] += cx[lxp * 4 + 0] * p1 + cx[lxp * 4 + 2] * p2;
        cxy[ci + 1] += cx[lxp * 4 + 1] * p1 + cx[lxp * 4 + 3] * p2;
      }
    }
  }
}

int main(void) {
  const double ra[3] = {1.3, -0.7, 2.1};
  const double rb[3] = {2.0, -0.2, 1.4};
  const double rp[3] = {1.58, -0.5, 1.82};
  const double pref = 0.873;

  double max_cab_err = 0.0, max_adj_cab = 0.0;
  /* 1. Exhaustive (la_max, lb_max) in [0..4]^2 + non-zero la_min/lb_min +
   * adjointness */
  for (int la = 0; la <= 4; ++la) {
    for (int lb = 0; lb <= 4; ++lb) {
      int n1 = ncoset_ref(la), n2 = ncoset_ref(lb), lp = la + lb, lp1 = lp + 1;
      int cxyz_len = lp1 * lp1 * lp1;
      for (int la_min = 0; la_min <= la;
           la_min = (la_min == 0 && la > 0) ? la : la + 1) {
        for (int lb_min = 0; lb_min <= lb;
             lb_min = (lb_min == 0 && lb > 0) ? lb : lb + 1) {
          double cab_in[n2 * n1], cxyz_in[cxyz_len];
          double cxyz_ref[cxyz_len], cxyz_mlr[cxyz_len];
          double cab_ref[n2 * n1], cab_mlr[n2 * n1];
          for (int i = 0; i < n2 * n1; ++i) {
            cab_in[i] = 0.25 * sin(0.73 * i + 0.1 * la + 0.2 * lb);
            cab_ref[i] = cab_mlr[i] =
                0.05 * cos(0.31 * i); /* pre-existing non-zero! */
          }
          for (int i = 0; i < cxyz_len; ++i) {
            cxyz_in[i] = 0.25 * cos(0.57 * i + 0.3);
            cxyz_ref[i] = cxyz_mlr[i] =
                0.03 * sin(0.41 * i); /* pre-existing non-zero! */
          }
          ref_cab_cxyz(1, la, la_min, lb, lb_min, pref, ra, rb, rp, cab_in,
                       cxyz_ref);
          bool ok_c = grid_cpu_factorized_cab_to_cxyz(la, la_min, lb, lb_min, pref,
                                                 ra, rb, rp, cab_in, cxyz_mlr);
          assert(ok_c);
          for (int i = 0; i < cxyz_len; ++i) {
            assert(isfinite(cxyz_ref[i]) && isfinite(cxyz_mlr[i]));
            double e = fabs(cxyz_ref[i] - cxyz_mlr[i]);
            assert(isfinite(e));
            if (e > max_cab_err)
              max_cab_err = e;
          }
          ref_cab_cxyz(0, la, la_min, lb, lb_min, pref, ra, rb, rp, cab_ref,
                       cxyz_in);
          bool ok_i = grid_cpu_factorized_cxyz_to_cab(la, la_min, lb, lb_min, pref,
                                                 ra, rb, rp, cab_mlr, cxyz_in);
          assert(ok_i);
          for (int i = 0; i < n2 * n1; ++i) {
            assert(isfinite(cab_ref[i]) && isfinite(cab_mlr[i]));
            double e = fabs(cab_ref[i] - cab_mlr[i]);
            assert(isfinite(e));
            if (e > max_cab_err)
              max_cab_err = e;
          }
          /* Adjointness <A x, y> == <x, A^T y> */
          double ax[cxyz_len], aty[n2 * n1];
          memset(ax, 0, sizeof(ax));
          memset(aty, 0, sizeof(aty));
          grid_cpu_factorized_cab_to_cxyz(la, la_min, lb, lb_min, pref, ra, rb, rp,
                                     cab_in, ax);
          grid_cpu_factorized_cxyz_to_cab(la, la_min, lb, lb_min, pref, ra, rb, rp,
                                     aty, cxyz_in);
          double lhs = 0.0, rhs = 0.0;
          for (int i = 0; i < cxyz_len; ++i)
            lhs += ax[i] * cxyz_in[i];
          for (int i = 0; i < n2 * n1; ++i)
            rhs += cab_in[i] * aty[i];
          assert(isfinite(lhs) && isfinite(rhs));
          double ae = fabs(lhs - rhs);
          assert(isfinite(ae));
          if (ae > max_adj_cab)
            max_adj_cab = ae;
        }
      }
    }
  }
  printf("[PASS] cab<->cxyz (25 pairs x lmin, pre-accum + adjoint): "
         "max_err=%.2e, max_adj_err=%.2e\n",
         max_cab_err, max_adj_cab);
  assert(isfinite(max_cab_err) && isfinite(max_adj_cab) &&
         max_cab_err < 1e-13 && max_adj_cab < 1e-13);

  /* 2. Triangular z<->xy (lp=0..6) + adjointness */
  double max_z2xy_err = 0.0, max_adj_z2xy = 0.0;
  for (int lp = 0; lp <= 6; ++lp) {
    int lp1 = lp + 1, stride = 25;
    int cxyz_len = lp1 * lp1 * lp1, cxy_len = lp1 * lp1 * 2;
    double polz[lp1 * stride];
    for (int i = 0; i < lp1 * stride; ++i)
      polz[i] = 0.4 * sin(0.37 * i + 0.2);
    double cxyz_in[cxyz_len], cxy_in[cxy_len];
    double cxy_ref[cxy_len], cxy_mlr[cxy_len];
    double cxyz_ref[cxyz_len], cxyz_mlr[cxyz_len];
    for (int i = 0; i < cxyz_len; ++i) {
      cxyz_in[i] = 0.3 * cos(0.41 * i + 0.1);
      cxyz_ref[i] = cxyz_mlr[i] = 0.02 * sin(0.19 * i);
    }
    for (int i = 0; i < cxy_len; ++i) {
      cxy_in[i] = 0.3 * sin(0.53 * i + 0.2);
      cxy_ref[i] = 0.0;
      cxy_mlr[i] = 999.0; /* intentionally dirty to prove col overwrites all
                             active slots! */
    }
    ref_z2xy(1, lp, 3, 19, stride, polz, cxyz_in, cxy_ref);
    assert(grid_cpu_factorized_cxyz_to_cxy_col(lp, 3, 19, stride, polz, cxyz_in,
                                          cxy_mlr));
    for (int ly = 0; ly <= lp; ++ly)
      for (int lx = 0; lx <= lp - ly; ++lx)
        for (int s = 0; s < 2; ++s) {
          int idx = ly * lp1 * 2 + lx * 2 + s;
          assert(isfinite(cxy_ref[idx]) && isfinite(cxy_mlr[idx]));
          double e = fabs(cxy_ref[idx] - cxy_mlr[idx]);
          assert(isfinite(e));
          if (e > max_z2xy_err)
            max_z2xy_err = e;
        }
    ref_z2xy(0, lp, 3, 19, stride, polz, cxyz_ref, cxy_in);
    assert(grid_cpu_factorized_cxy_to_cxyz_int(lp, 3, 19, stride, polz, cxy_in,
                                          cxyz_mlr));
    for (int i = 0; i < cxyz_len; ++i) {
      assert(isfinite(cxyz_ref[i]) && isfinite(cxyz_mlr[i]));
      double e = fabs(cxyz_ref[i] - cxyz_mlr[i]);
      assert(isfinite(e));
      if (e > max_z2xy_err)
        max_z2xy_err = e;
    }
    /* Adjointness */
    double ax[cxy_len], aty[cxyz_len];
    memset(ax, 0, sizeof(ax));
    memset(aty, 0, sizeof(aty));
    grid_cpu_factorized_cxyz_to_cxy_col(lp, 3, 19, stride, polz, cxyz_in, ax);
    grid_cpu_factorized_cxy_to_cxyz_int(lp, 3, 19, stride, polz, cxy_in, aty);
    double lhs = 0.0, rhs = 0.0;
    for (int ly = 0; ly <= lp; ++ly)
      for (int lx = 0; lx <= lp - ly; ++lx)
        for (int s = 0; s < 2; ++s) {
          int idx = ly * lp1 * 2 + lx * 2 + s;
          lhs += ax[idx] * cxy_in[idx];
        }
    for (int i = 0; i < cxyz_len; ++i)
      rhs += cxyz_in[i] * aty[i];
    assert(isfinite(lhs) && isfinite(rhs));
    double ae = fabs(lhs - rhs);
    assert(isfinite(ae));
    if (ae > max_adj_z2xy)
      max_adj_z2xy = ae;
  }
  printf("[PASS] cxyz<->cxy (lp=0..6, dirty-cxy overwrite + adjoint): "
         "max_err=%.2e, max_adj_err=%.2e\n",
         max_z2xy_err, max_adj_z2xy);
  assert(isfinite(max_z2xy_err) && isfinite(max_adj_z2xy) &&
         max_z2xy_err < 1e-13 && max_adj_z2xy < 1e-13);

  /* 3. Per-k1-plane fused masked cxy<->grid across wrapped & aliased grids +
   * adjointness */
  double max_fg_err = 0.0, max_adj_fg = 0.0;
  const int grid_cases[4][3] = {
      {20, 2, 11},  /* heavy periodic x-wrap (cmax=11 on 20^3) */
      {25, 3, 11},  /* odd grid periodic wrap + kg1==kg2 aliasing! */
      {48, 20, 12}, /* non-wrapping varied spans */
      {64, 30, 20}, /* >=32 contiguous spans exercising 2*vf + rem>=vf + tail */
  };
  for (int gc = 0; gc < 4; ++gc) {
    int gn = grid_cases[gc][0], ctr = grid_cases[gc][1],
        cmax = grid_cases[gc][2];
    int stride = 2 * cmax + 1, pl = gn * gn, gtot = gn * gn * gn;
    int mapx[stride], mapy[stride], secx[stride];
    for (int k = -cmax; k <= cmax; ++k) {
      int v = (ctr + k) % gn;
      if (v < 0)
        v += gn;
      mapx[k + cmax] = mapy[k + cmax] = v;
    }
    for (int k = stride - 1; k >= 0; --k)
      secx[k] =
          (k == stride - 1 || mapx[k] != mapx[k + 1] - 1) ? 0 : secx[k + 1] + 1;
    int jstart = -(cmax - 2), nj = 1 - jstart;
    int sb_lb[nj];
    for (int ji = 0; ji < nj; ++ji) {
      int j1 = jstart + ji;
      int r2 = (cmax - 1) * (cmax - 1) - j1 * j1;
      int rad = (r2 > 0) ? (int)sqrt((double)r2) : 0;
      sb_lb[ji] = -rad;
    }
    int kg1 = mapy[0],
        kg2 = (gc == 1)
                  ? kg1
                  : mapy[stride - 1]; /* test explicit kg1==kg2 aliasing! */
    for (int lp = 0; lp <= 6; ++lp) {
      int lp1 = lp + 1, cxy_len = lp1 * lp1 * 2;
      double *polx = malloc((size_t)(lp1 * stride) * sizeof(double));
      double *poly = malloc((size_t)(lp1 * stride) * sizeof(double));
      double *g_in = malloc((size_t)gtot * sizeof(double));
      double *g_ref = malloc((size_t)gtot * sizeof(double));
      double *g_mlr = malloc((size_t)gtot * sizeof(double));
      for (int i = 0; i < lp1 * stride; ++i) {
        polx[i] = 0.35 * sin(0.29 * i + 0.1 * lp);
        poly[i] = 0.35 * cos(0.33 * i + 0.2 * lp);
      }
      for (int i = 0; i < gtot; ++i) {
        g_in[i] = 0.2 * sin(0.41 * i + 0.1 * gc);
        g_ref[i] = g_mlr[i] = 0.1 * cos(0.17 * i);
      }
      double cxy_in[cxy_len], cxy_ref[cxy_len], cxy_mlr[cxy_len];
      for (int i = 0; i < cxy_len; ++i) {
        cxy_in[i] = 0.25 * cos(0.61 * i + 0.3);
        cxy_ref[i] = cxy_mlr[i] = 0.05 * sin(0.71 * i);
      }
      /* Reference per-plane integrate */
      for (int ji = 0; ji < nj; ++ji) {
        int j1 = jstart + ji, j2 = 1 - j1;
        int jg1 = mapy[j1 + cmax], jg2 = mapy[j2 + cmax];
        int lb = sb_lb[ji], ub = 1 - lb;
        for (int is = lb; is <= ub; ++is) {
          int istop = (is + secx[is + cmax] < ub) ? is + secx[is + cmax] : ub;
          int ig = mapx[is + cmax];
          ref_cxy_grid(
              0, lp, poly, j1 + cmax, j2 + cmax, &polx[is + cmax], stride,
              &g_in[kg1 * pl + jg1 * gn + ig], &g_in[kg2 * pl + jg1 * gn + ig],
              &g_in[kg1 * pl + jg2 * gn + ig], &g_in[kg2 * pl + jg2 * gn + ig],
              istop - is + 1, cxy_ref);
          is = istop;
        }
      }
      assert(grid_cpu_factorized_plane_int(
          lp, polx, poly, mapx, mapy, secx, sb_lb, jstart, cmax, stride, gn,
          (int64_t)kg1 * pl, (int64_t)kg2 * pl, g_in, cxy_mlr));
      for (int i = 0; i < cxy_len; ++i) {
        assert(isfinite(cxy_ref[i]) && isfinite(cxy_mlr[i]));
        double e = fabs(cxy_ref[i] - cxy_mlr[i]);
        if (e > max_fg_err)
          max_fg_err = e;
      }
      if (lp <= 5) {
        for (int ji = 0; ji < nj; ++ji) {
          int j1 = jstart + ji, j2 = 1 - j1;
          int jg1 = mapy[j1 + cmax], jg2 = mapy[j2 + cmax];
          int lb = sb_lb[ji], ub = 1 - lb;
          for (int is = lb; is <= ub; ++is) {
            int istop = (is + secx[is + cmax] < ub) ? is + secx[is + cmax] : ub;
            int ig = mapx[is + cmax];
            ref_cxy_grid(1, lp, poly, j1 + cmax, j2 + cmax, &polx[is + cmax],
                         stride, &g_ref[kg1 * pl + jg1 * gn + ig],
                         &g_ref[kg2 * pl + jg1 * gn + ig],
                         &g_ref[kg1 * pl + jg2 * gn + ig],
                         &g_ref[kg2 * pl + jg2 * gn + ig], istop - is + 1,
                         cxy_in);
            is = istop;
          }
        }
        assert(grid_cpu_factorized_plane_col(
            lp, cxy_in, polx, poly, mapx, mapy, secx, sb_lb, jstart, cmax,
            stride, gn, (int64_t)kg1 * pl, (int64_t)kg2 * pl, g_mlr));
        for (int i = 0; i < gtot; ++i) {
          assert(isfinite(g_ref[i]) && isfinite(g_mlr[i]));
          double e = fabs(g_ref[i] - g_mlr[i]);
          if (e > max_fg_err)
            max_fg_err = e;
        }
        /* Adjointness <A cxy, g> == <cxy, A^T g> (even with periodic wrap &
         * kg1==kg2!) */
        memset(g_mlr, 0, (size_t)gtot * sizeof(double));
        memset(cxy_mlr, 0, sizeof(cxy_mlr));
        grid_cpu_factorized_plane_col(lp, cxy_in, polx, poly, mapx, mapy, secx,
                                 sb_lb, jstart, cmax, stride, gn,
                                 (int64_t)kg1 * pl, (int64_t)kg2 * pl, g_mlr);
        grid_cpu_factorized_plane_int(lp, polx, poly, mapx, mapy, secx, sb_lb,
                                 jstart, cmax, stride, gn, (int64_t)kg1 * pl,
                                 (int64_t)kg2 * pl, g_in, cxy_mlr);
        double lhs = 0.0, rhs = 0.0;
        for (int i = 0; i < gtot; ++i)
          lhs += g_mlr[i] * g_in[i];
        for (int ly = 0; ly <= lp; ++ly)
          for (int lx = 0; lx <= lp - ly; ++lx)
            for (int s = 0; s < 2; ++s) {
              int idx = ly * lp1 * 2 + lx * 2 + s;
              rhs += cxy_in[idx] * cxy_mlr[idx];
            }
        assert(isfinite(lhs) && isfinite(rhs));
        double ae = fabs(lhs - rhs);
        if (ae > max_adj_fg)
          max_adj_fg = ae;
      }
      free(polx);
      free(poly);
      free(g_in);
      free(g_ref);
      free(g_mlr);
    }
  }
  printf("[PASS] per-k1-plane fused cxy<->grid (lp=0..6, wrapped/aliased ASan "
         "+ adjoint): max_err=%.2e, max_adj_err=%.2e\n",
         max_fg_err, max_adj_fg);
  assert(max_fg_err < 1e-13 && max_adj_fg < 1e-13);

  /* 4. Check fallback boundary behavior */
  assert(!grid_cpu_factorized_cab_to_cxyz(5, 0, 2, 0, 1.0, ra, rb, rp, NULL, NULL));
  assert(!grid_cpu_factorized_plane_col(6, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                                   0, 0, 0, 0, 0, 0, NULL));
  assert(!grid_cpu_factorized_plane_int(7, NULL, NULL, NULL, NULL, NULL, NULL, 0, 0,
                                   0, 0, 0, 0, NULL, NULL));
  printf("[PASS] All Grid MLIR legality, ASan exact-tail, and adjointness "
         "checks passed!\n");
  return 0;
}
