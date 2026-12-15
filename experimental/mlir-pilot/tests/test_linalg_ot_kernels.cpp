/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Phase 1 Linalg & OT Kernel Legality & ABI Parity Test   */
/*  Verifies under ASan + UBSan against generated `cp2k_mlir_kernels_abi.h`:  */
/*    1. Zero-overhead ELF alias identity (`ot_*` -> canonical `linalg_*`)    */
/*    2. Reusable `linalg_kernels`: axpby, scale_dot, cg_update_dot,          */
/*       hadamard_sum2 (incl. in-place aliasing)                              */
/*    3. Specialized `ot_kernels`: ot_diis_comb_dot_m{1..7}_tile64 and        */
/*       zero-libm ot_p2m_b_row_tile64 across all 3 qs_ot_sincf branches      */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_kernels_abi.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace {

double ref_sinc(double x) {
  if (std::abs(x) > 0.5) return std::sin(x) / x;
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
  return (ref_sinc(b) * std::cos(a) - ref_sinc(a) * std::cos(b)) / (2.0 * x * y);
}

void check_tol(const char *tag, const double *got, const double *ref, double tol,
               int n = CP2K_MLIR_TILE) {
  double max_err = 0.0;
  for (int i = 0; i < n; ++i) {
    if (std::isnan(got[i]) || std::isinf(got[i])) {
      std::fprintf(stderr, "FAIL [%s]: NaN/Inf at i=%d\n", tag, i);
      std::exit(1);
    }
    max_err = std::max(max_err, std::abs(got[i] - ref[i]));
  }
  if (max_err > tol) {
    std::fprintf(stderr, "FAIL [%s]: max_err=%.3e > tol=%.3e\n", tag, max_err, tol);
    std::exit(1);
  }
}

}  // namespace

int main() {
  static_assert(CP2K_MLIR_TILE == 64);
  static_assert(CP2K_MLIR_OT_DIIS_MAX_M == 7);

  /* 1. Zero-overhead ELF alias address identity */
  assert(reinterpret_cast<void *>(ot_axpy_tile64) ==
         reinterpret_cast<void *>(linalg_axpby_tile64));
  assert(reinterpret_cast<void *>(ot_scale_dot_tile64) ==
         reinterpret_cast<void *>(linalg_scale_dot_tile64));
  assert(reinterpret_cast<void *>(ot_cg_dx_dot_tile64) ==
         reinterpret_cast<void *>(linalg_cg_update_dot_tile64));
  assert(reinterpret_cast<void *>(ot_diag_combine_b_tile64) ==
         reinterpret_cast<void *>(linalg_hadamard_sum2_tile64));

  constexpr int T = CP2K_MLIR_TILE;
  alignas(64) double he[7][T], hx[7][T], gx[T], x[T], y0[T], ox[T], sb[T], oc[T], cb[T];
  const double c[7] = {0.31, -0.27, 0.45, -0.19, 0.22, 0.13, 0.35};
  for (int i = 0; i < T; ++i) {
    gx[i] = std::sin(0.13 * i + 0.7);
    x[i]  = std::cos(0.17 * i - 0.3);
    y0[i] = std::sin(0.29 * i + 1.1);
    ox[i] = std::cos(0.23 * i + 0.2);
    sb[i] = std::sin(0.11 * i - 0.5);
    oc[i] = std::cos(0.31 * i + 0.9);
    cb[i] = std::sin(0.19 * i + 0.4);
    for (int r = 0; r < 7; ++r) {
      he[r][i] = std::sin(0.10 * (i + 1) * (r + 1));
      hx[r][i] = std::cos(0.07 * (i + 3) * (r + 2));
    }
  }

  /* 2. Reusable linalg_kernels (+ compatibility aliases) */
  {
    alignas(64) double got[T], ref[T];
    std::memcpy(got, y0, sizeof(got));
    linalg_axpby_tile64(x, -0.73, 1.42, got);
    for (int i = 0; i < T; ++i) ref[i] = -0.73 * y0[i] + 1.42 * x[i];
    check_tol("linalg_axpby_tile64", got, ref, 1e-15);

    std::memcpy(got, y0, sizeof(got));
    ot_axpy_tile64(x, 0.0, 2.5, got);
    for (int i = 0; i < T; ++i) ref[i] = 2.5 * x[i];
    check_tol("ot_axpy_tile64(alpha=0)", got, ref, 1e-15);

    /* Pure overwrite scale (zero load of y): poison dst with NaN */
    for (int i = 0; i < T; ++i) got[i] = std::numeric_limits<double>::quiet_NaN();
    linalg_scale_tile64(x, -1.75, got);
    for (int i = 0; i < T; ++i) ref[i] = -1.75 * x[i];
    check_tol("linalg_scale_tile64(NaN-safe)", got, ref, 1e-15);
  }
  {
    alignas(64) double yg[T], yr[T], dg[T], dr[T];
    for (int i = 0; i < T; ++i) dg[i] = dr[i] = 0.25 * i;
    linalg_scale_dot_tile64(gx, y0, 0.85, yg, dg);
    for (int i = 0; i < T; ++i) {
      yr[i] = 0.85 * y0[i];
      dr[i] += gx[i] * y0[i];
    }
    check_tol("linalg_scale_dot_tile64.y", yg, yr, 1e-15);
    check_tol("linalg_scale_dot_tile64.dot", dg, dr, 1e-14);
  }
  {
    alignas(64) double dx_g[T], dx_r[T], dg[T], dr[T];
    std::memcpy(dx_g, y0, sizeof(dx_g));
    std::memcpy(dx_r, y0, sizeof(dx_r));
    for (int i = 0; i < T; ++i) dg[i] = dr[i] = -0.1 * i;
    linalg_cg_update_dot_tile64(gx, dx_g, 0.62, dx_g, dg);
    for (int i = 0; i < T; ++i) {
      dx_r[i] = 0.62 * dx_r[i] - gx[i];
      dr[i] += gx[i] * dx_r[i];
    }
    check_tol("linalg_cg_update_dot_tile64.dx", dx_g, dx_r, 1e-15);
    check_tol("linalg_cg_update_dot_tile64.dot", dg, dr, 1e-14);
  }
  {
    alignas(64) double got[T], ref[T];
    linalg_hadamard_sum2_tile64(ox, sb, oc, cb, got);
    for (int i = 0; i < T; ++i) ref[i] = ox[i] * sb[i] + oc[i] * cb[i];
    check_tol("linalg_hadamard_sum2_tile64", got, ref, 1e-15);
  }

  /* 3. Specialized ot_diis_comb_dot_m{1..7}_tile64 */
  for (int m = 1; m <= CP2K_MLIR_OT_DIIS_MAX_M; ++m) {
    alignas(64) double xg[T], xr[T], dg[T], dr[T];
    for (int i = 0; i < T; ++i) dg[i] = dr[i] = 0.05 * i;
    switch (m) {
      case 1:
        ot_diis_comb_dot_m1_tile64(he[0], hx[0], c[0], gx, xg, dg);
        break;
      case 2:
        ot_diis_comb_dot_m2_tile64(he[0], hx[0], he[1], hx[1], c[0], c[1], gx, xg, dg);
        break;
      case 3:
        ot_diis_comb_dot_m3_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2],
                                   c[0], c[1], c[2], gx, xg, dg);
        break;
      case 4:
        ot_diis_comb_dot_m4_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2], he[3], hx[3],
                                   c[0], c[1], c[2], c[3], gx, xg, dg);
        break;
      case 5:
        ot_diis_comb_dot_m5_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2], he[3], hx[3],
                                   he[4], hx[4], c[0], c[1], c[2], c[3], c[4], gx, xg, dg);
        break;
      case 6:
        ot_diis_comb_dot_m6_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2], he[3], hx[3],
                                   he[4], hx[4], he[5], hx[5], c[0], c[1], c[2], c[3], c[4],
                                   c[5], gx, xg, dg);
        break;
      case 7:
        ot_diis_comb_dot_m7_tile64(he[0], hx[0], he[1], hx[1], he[2], hx[2], he[3], hx[3],
                                   he[4], hx[4], he[5], hx[5], he[6], hx[6], c[0], c[1], c[2],
                                   c[3], c[4], c[5], c[6], gx, xg, dg);
        break;
    }
    for (int i = 0; i < T; ++i) {
      double xv = 0.0;
      for (int r = 0; r < m; ++r) xv += c[r] * (he[r][i] + hx[r][i]);
      xr[i] = xv;
      dr[i] += xv * gx[i];
    }
    check_tol("ot_diis_comb_dot.x", xg, xr, 1e-14);
    check_tol("ot_diis_comb_dot.dot", dg, dr, 1e-14);
  }

  /* 4. Zero-libm ot_p2m_b_row_tile64 across all 3 qs_ot_sincf branches */
  alignas(64) double s[T], sinc_s[T], sh[T], ch[T];
  const double special[] = {0.0, 1e-12, 1e-8, 0.05, 0.25, 0.49, 0.4999, 0.50, 0.5001,
                            0.55, 0.60, 0.99, 1.00, 1.05, 1.2, 2.5, 5.0, 10.0, 25.0, 50.0};
  for (int i = 0; i < T; ++i) {
    s[i] = (i < 20) ? special[i] : (0.04 * (i - 19) + 0.003 * i * i);
    sinc_s[i] = ref_sinc(s[i]);
    sh[i] = std::sin(0.5 * s[i]);
    ch[i] = std::cos(0.5 * s[i]);
  }
  double max_cb = 0.0, max_sb = 0.0;
  for (int j = 0; j < T; ++j) {
    alignas(64) double cb_out[T], sb_out[T];
    ot_p2m_b_row_tile64(s[j], sinc_s[j], sh[j], ch[j], s, sinc_s, sh, ch, cb_out, sb_out);
    for (int i = 0; i < T; ++i) {
      const double rc = -0.5 * ref_sinc(0.5 * (s[j] - s[i])) * ref_sinc(0.5 * (s[j] + s[i]));
      const double rs = ref_sincf(s[j], s[i]);
      max_cb = std::max(max_cb, std::abs(cb_out[i] - rc));
      max_sb = std::max(max_sb, std::abs(sb_out[i] - rs));
    }
  }
  if (max_cb >= 1e-13 || max_sb >= 1e-13) {
    std::fprintf(stderr, "FAIL [ot_p2m_b_row_tile64]: max_cb=%.3e max_sb=%.3e\n", max_cb, max_sb);
    return 1;
  }

  std::printf("PASS test_linalg_ot_kernels (5 linalg + 4 ELF aliases + 8 OT; p2m_b max_cb=%.3e max_sb=%.3e)\n",
              max_cb, max_sb);
  return 0;
}
