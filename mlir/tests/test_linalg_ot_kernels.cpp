/*----------------------------------------------------------------------------*/
/*  CP2K MLIR — Linalg & OT Kernel Legality & ABI Parity Test                 */
/*  Verifies under ASan + UBSan against generated `cp2k_mlir_kernels_abi.h`:  */
/*    1. Reusable `linalg_kernels`: axpby, scale, scale_dot, cg_update_dot,   */
/*       hadamard_sum2 (incl. in-place aliasing & NaN-safe overwrite)         */
/*    2. Specialized `ot_kernels`: ot_diis_comb_dot_m{1..7}_tile64 and        */
/*       zero-libm ot_p2m_b_row_tile64 across all 3 qs_ot_sincf branches      */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_kernels_abi.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

double ref_sinc(double x) {
  if (std::abs(x) > 0.5)
    return std::sin(x) / x;
  double q = 1.0, sum = 1.0, y = x * x, yp = 1.0;
  for (int i = 1; i <= 9; ++i) {
    q = -q / static_cast<double>((2 * i) * (2 * i + 1));
    yp *= y;
    sum += q * yp;
  }
  return sum;
}

double ref_sincf(double xa, double ya) {
  const double x = std::max(xa, ya);
  const double y = std::min(xa, ya);
  if (x < 0.5) {
    const double ybx = (x > 0.0) ? (y / x) : 0.0;
    double sf = -1.0 / ((1.0 + ybx) * 6.0);
    double rs = 1.0, ybxs = ybx, xs = 1.0, out = 0.0;
    for (int i = 1; i <= 10; ++i) {
      out += sf * rs * xs * (1.0 + ybxs);
      sf = -sf / static_cast<double>((2 * i + 2) * (2 * i + 3));
      rs += ybxs;
      ybxs *= ybx;
      xs *= x * x;
    }
    return out;
  }
  if (x - y > 0.1) {
    return (ref_sinc(x) - ref_sinc(y)) / ((x + y) * (x - y));
  }
  const double a = 0.5 * (x + y);
  const double b = 0.5 * (x - y);
  return (ref_sinc(b) * std::cos(a) - ref_sinc(a) * std::cos(b)) /
         (2.0 * x * y);
}

void check_tol(const char *tag, const double *got, const double *ref,
               double tol, int n = CP2K_MLIR_TILE) {
  double max_err = 0.0;
  for (int i = 0; i < n; ++i) {
    if (std::isnan(got[i]) || std::isinf(got[i])) {
      std::fprintf(stderr, "FAIL [%s]: NaN/Inf at i=%d\n", tag, i);
      std::exit(1);
    }
    max_err = std::max(max_err, std::abs(got[i] - ref[i]));
  }
  if (max_err > tol) {
    std::fprintf(stderr, "FAIL [%s]: max_err=%.3e > tol=%.3e\n", tag, max_err,
                 tol);
    std::exit(1);
  }
}

} // namespace

int main() {
  static_assert(CP2K_MLIR_TILE == 64);
  static_assert(CP2K_MLIR_OT_DIIS_MAX_M == 7);

  constexpr int T = CP2K_MLIR_TILE;
  alignas(64) double he[7][T], hx[7][T], gx[T];
  const double c[7] = {0.31, -0.27, 0.45, -0.19, 0.22, 0.13, 0.35};
  for (int i = 0; i < T; ++i) {
    gx[i] = std::sin(0.13 * i + 0.7);
    for (int r = 0; r < 7; ++r) {
      he[r][i] = std::sin(0.10 * (i + 1) * (r + 1));
      hx[r][i] = std::cos(0.07 * (i + 3) * (r + 2));
    }
  }

  /* 1. Reusable dynamic-n linalg_kernels across boundary sizes */
  const int64_t linalg_sizes[] = {0, 1, 7, 8, 63, 64, 65, 131};
  for (int64_t n : linalg_sizes) {
    std::vector<double> vx(n), vy0(n), vgx(n), vox(n), vsb(n), voc(n), vcb(n);
    for (int64_t i = 0; i < n; ++i) {
      vgx[i] = std::sin(0.13 * i + 0.7);
      vx[i] = std::cos(0.17 * i - 0.3);
      vy0[i] = std::sin(0.29 * i + 1.1);
      vox[i] = std::cos(0.23 * i + 0.2);
      vsb[i] = std::sin(0.11 * i - 0.5);
      voc[i] = std::cos(0.31 * i + 0.9);
      vcb[i] = std::sin(0.19 * i + 0.4);
    }
    std::vector<double> got = vy0, ref(n);
    linalg_axpby(n, vx.data(), -0.73, 1.42, got.data());
    for (int64_t i = 0; i < n; ++i)
      ref[i] = -0.73 * vy0[i] + 1.42 * vx[i];
    for (int64_t i = 0; i < n; ++i)
      if (std::fabs(got[i] - ref[i]) > 1e-14)
        std::exit(1);

    /* Pure overwrite scale (NaN-safe) */
    std::fill(got.begin(), got.end(), std::numeric_limits<double>::quiet_NaN());
    linalg_scale(n, vx.data(), -1.75, got.data());
    for (int64_t i = 0; i < n; ++i)
      if (std::fabs(got[i] - (-1.75 * vx[i])) > 1e-14)
        std::exit(1);

    /* add_inplace */
    got = vy0;
    linalg_add_inplace(n, vx.data(), got.data());
    for (int64_t i = 0; i < n; ++i)
      if (std::fabs(got[i] - (vy0[i] + vx[i])) > 1e-14)
        std::exit(1);

    /* scale_dot */
    double dg = linalg_scale_dot(n, vgx.data(), vy0.data(), 0.85, got.data());
    double dr = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      dr += vgx[i] * vy0[i];
      if (std::fabs(got[i] - 0.85 * vy0[i]) > 1e-14)
        std::exit(1);
    }
    if (std::fabs(dg - dr) > 1e-12)
      std::exit(1);

    /* cg_update_dot (in-place aliasing dx == dx) */
    got = vy0;
    double cg_d = linalg_cg_update_dot(n, vgx.data(), got.data(), 0.62, got.data());
    double cg_r = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      const double nd = 0.62 * vy0[i] - vgx[i];
      cg_r += vgx[i] * nd;
      if (std::fabs(got[i] - nd) > 1e-14)
        std::exit(1);
    }
    if (std::fabs(cg_d - cg_r) > 1e-12)
      std::exit(1);

    /* hadamard_sum2 */
    linalg_hadamard_sum2(n, vox.data(), vsb.data(), voc.data(), vcb.data(), got.data());
    for (int64_t i = 0; i < n; ++i)
      if (std::fabs(got[i] - (vox[i] * vsb[i] + voc[i] * vcb[i])) > 1e-14)
        std::exit(1);
  }

  /* 3. Specialized ot_diis_comb_dot_m{1..7}_tile64 */
  for (int m = 1; m <= CP2K_MLIR_OT_DIIS_MAX_M; ++m) {
    alignas(64) double xg[T], xr[T], dg[T], dr[T];
    for (int i = 0; i < T; ++i)
      dg[i] = dr[i] = 0.05 * i;
    switch (m) {
    case 1:
      ot_diis_comb_dot_m1_tile64(he[0], hx[0], c[0], gx, xg, dg);
      break;
    case 2:
      ot_diis_comb_dot_m2_tile64(he[0], hx[0], he[1], hx[1], c[0], c[1], gx, xg,
                                 dg);
      break;
    case 3:
      ot_diis_comb_dot_m3_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2], c[0],
                                 c[1], c[2], gx, xg, dg);
      break;
    case 4:
      ot_diis_comb_dot_m4_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2],
                                 he[3], hx[3], c[0], c[1], c[2], c[3], gx, xg,
                                 dg);
      break;
    case 5:
      ot_diis_comb_dot_m5_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2],
                                 he[3], hx[3], he[4], hx[4], c[0], c[1], c[2],
                                 c[3], c[4], gx, xg, dg);
      break;
    case 6:
      ot_diis_comb_dot_m6_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2],
                                 he[3], hx[3], he[4], hx[4], he[5], hx[5], c[0],
                                 c[1], c[2], c[3], c[4], c[5], gx, xg, dg);
      break;
    case 7:
      ot_diis_comb_dot_m7_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2],
                                 he[3], hx[3], he[4], hx[4], he[5], hx[5],
                                 he[6], hx[6], c[0], c[1], c[2], c[3], c[4],
                                 c[5], c[6], gx, xg, dg);
      break;
    }
    for (int i = 0; i < T; ++i) {
      double xv = 0.0;
      for (int r = 0; r < m; ++r)
        xv += c[r] * (he[r][i] + hx[r][i]);
      xr[i] = xv;
      dr[i] += xv * gx[i];
    }
    check_tol("ot_diis_comb_dot.x", xg, xr, 1e-14);
    check_tol("ot_diis_comb_dot.dot", dg, dr, 1e-14);
  }

  /* 4. Zero-libm ot_p2m_b_row_tile64 across all 3 qs_ot_sincf branches */
  alignas(64) double s[T], sinc_s[T], sh[T], ch[T];
  const double special[] = {0.0,  1e-12,  1e-8, 0.05, 0.25, 0.49, 0.4999,
                            0.50, 0.5001, 0.55, 0.60, 0.99, 1.00, 1.05,
                            1.2,  2.5,    5.0,  10.0, 25.0, 50.0};
  for (int i = 0; i < T; ++i) {
    s[i] = (i < 20) ? special[i] : (0.04 * (i - 19) + 0.003 * i * i);
    sinc_s[i] = ref_sinc(s[i]);
    sh[i] = std::sin(0.5 * s[i]);
    ch[i] = std::cos(0.5 * s[i]);
  }
  double max_cb = 0.0, max_sb = 0.0;
  for (int j = 0; j < T; ++j) {
    alignas(64) double cb_out[T], sb_out[T];
    ot_p2m_b_row_tile64(s[j], sinc_s[j], sh[j], ch[j], s, sinc_s, sh, ch,
                        cb_out, sb_out);
    for (int i = 0; i < T; ++i) {
      const double rc =
          -0.5 * ref_sinc(0.5 * (s[j] - s[i])) * ref_sinc(0.5 * (s[j] + s[i]));
      const double rs = ref_sincf(s[j], s[i]);
      max_cb = std::max(max_cb, std::abs(cb_out[i] - rc));
      max_sb = std::max(max_sb, std::abs(sb_out[i] - rs));
    }
  }
  if (max_cb >= 1e-13 || max_sb >= 1e-13) {
    std::fprintf(stderr,
                 "FAIL [ot_p2m_b_row_tile64]: max_cb=%.3e max_sb=%.3e\n",
                 max_cb, max_sb);
    return 1;
  }

  std::printf("PASS test_linalg_ot_kernels (5 linalg + 8 OT; p2m_b max_cb=%.3e "
              "max_sb=%.3e)\n",
              max_cb, max_sb);
  return 0;
}
