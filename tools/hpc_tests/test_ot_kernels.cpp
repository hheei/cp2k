/*----------------------------------------------------------------------------*/
/*  CP2K OT Kernel Legality Test (ASan + UBSan)                               */
/*    1. Portable C++ streaming helpers in `src/ot/ot_linalg_kernels.hpp`:    */
/*       axpy, scale_dot, cg_dx_dot, diag_combine_b, diis_comb_dot (m=1..8),  */
/*       incl. in-place aliasing, NaN-poisoned outputs and OpenMP sizes       */
/*    2. C++20 `ot_linalg_kernels`: zero-libm ot_p2m_b_row across all 3 qs_ot_sincf   */
/*       branches, plus zero FE_DIVBYZERO / FE_INVALID on equal eigenvalues,  */
/*       all-zero spectra and padded tail lanes (n = 1, 63, 64, 65)           */
/*----------------------------------------------------------------------------*/
#include "ot_linalg_kernels.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using cp2k::ot::ot_p2m_b_row;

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
               double tol, size_t n) {
  double max_err = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (std::isnan(got[i]) || std::isinf(got[i])) {
      std::fprintf(stderr, "FAIL [%s]: NaN/Inf at i=%zu\n", tag, i);
      std::exit(1);
    }
    max_err = std::max(max_err, std::abs(got[i] - ref[i]));
  }
  if (!std::isfinite(max_err) || !(max_err <= tol)) {
    std::fprintf(stderr, "FAIL [%s]: max_err=%.3e > tol=%.3e\n", tag, max_err,
                 tol);
    std::exit(1);
  }
}

/* Run the portable C++ OT streaming helpers over boundary sizes against plain
 * scalar references (exact in-place aliasing, NaN-poisoned outputs). */
void check_ot_streaming_helpers() {
  using namespace cp2k::ot;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const size_t sizes[] = {0, 1, 7, 8, 9, 63, 64, 65, 131, 1000, 20000};
  for (size_t n : sizes) {
    std::vector<double> vx(n), vy0(n), vgx(n), vox(n), vsb(n), voc(n), vcb(n);
    for (size_t i = 0; i < n; ++i) {
      vgx[i] = std::sin(0.13 * i + 0.7);
      vx[i] = std::cos(0.17 * i - 0.3);
      vy0[i] = std::sin(0.29 * i + 1.1);
      vox[i] = std::cos(0.23 * i + 0.2);
      vsb[i] = std::sin(0.11 * i - 0.5);
      voc[i] = std::cos(0.31 * i + 0.9);
      vcb[i] = std::sin(0.19 * i + 0.4);
    }
    const double dot_tol = 1e-13 * static_cast<double>(n + 1);

    /* axpy: y = alpha*y + beta*x */
    std::vector<double> got = vy0, ref(n);
    ot_axpy(n, -0.73, got.data(), 1.42, vx.data());
    for (size_t i = 0; i < n; ++i)
      ref[i] = -0.73 * vy0[i] + 1.42 * vx[i];
    check_tol("ot_axpy", got.data(), ref.data(), 1e-14, n);

    /* scale_dot into a NaN-poisoned output (pure overwrite) */
    std::fill(got.begin(), got.end(), nan);
    double dg = ot_scale_dot(n, vgx.data(), vy0.data(), 0.85, got.data());
    double dr = 0.0;
    for (size_t i = 0; i < n; ++i) {
      dr += vgx[i] * vy0[i];
      ref[i] = 0.85 * vy0[i];
    }
    check_tol("ot_scale_dot.y", got.data(), ref.data(), 1e-14, n);
    check_tol("ot_scale_dot.dot", &dg, &dr, dot_tol, 1);

    /* scale_dot in place (y_in == y_out) */
    got = vy0;
    dg = ot_scale_dot(n, vgx.data(), got.data(), -1.0, got.data());
    for (size_t i = 0; i < n; ++i)
      ref[i] = -vy0[i];
    check_tol("ot_scale_dot.inplace", got.data(), ref.data(), 0.0, n);
    check_tol("ot_scale_dot.inplace_dot", &dg, &dr, dot_tol, 1);

    /* cg update + dot (in place: d_in == d_out) */
    got = vy0;
    const double cg_d = ot_cg_dx_dot(n, vgx.data(), got.data(), 0.62);
    double cg_r = 0.0;
    for (size_t i = 0; i < n; ++i) {
      ref[i] = 0.62 * vy0[i] - vgx[i];
      cg_r += vgx[i] * ref[i];
    }
    check_tol("ot_cg_dx_dot.d", got.data(), ref.data(), 1e-14, n);
    check_tol("ot_cg_dx_dot.dot", &cg_d, &cg_r, dot_tol, 1);

    /* Hadamard pair sum into a NaN-poisoned output */
    std::fill(got.begin(), got.end(), nan);
    ot_diag_combine_b(n, vox.data(), vsb.data(), voc.data(), vcb.data(),
                      got.data());
    for (size_t i = 0; i < n; ++i)
      ref[i] = vox[i] * vsb[i] + voc[i] * vcb[i];
    check_tol("ot_diag_combine_b", got.data(), ref.data(), 1e-14, n);

    /* Fused DIIS combination + safer-DIIS dot for every history depth */
    std::vector<std::vector<double>> he(8, std::vector<double>(n)),
        hx(8, std::vector<double>(n));
    const double c[8] = {0.31, -0.27, 0.45, -0.19, 0.22, 0.13, 0.35, -0.41};
    const double *pe[8], *px[8];
    for (int r = 0; r < 8; ++r) {
      for (size_t i = 0; i < n; ++i) {
        he[r][i] = std::sin(0.10 * (i + 1) * (r + 1));
        hx[r][i] = std::cos(0.07 * (i + 3) * (r + 2));
      }
      pe[r] = he[r].data();
      px[r] = hx[r].data();
    }
    for (int m = 1; m <= 8; ++m) {
      std::fill(got.begin(), got.end(), nan);
      const double xd =
          ot_diis_comb_dot(n, m, pe, px, c, vgx.data(), got.data());
      double xr = 0.0;
      for (size_t i = 0; i < n; ++i) {
        double xv = 0.0;
        for (int r = 0; r < m; ++r)
          xv += c[r] * (he[r][i] + hx[r][i]);
        ref[i] = xv;
        xr += xv * vgx[i];
      }
      check_tol("ot_diis_comb_dot.x", got.data(), ref.data(), 1e-14, n);
      check_tol("ot_diis_comb_dot.dot", &xd, &xr, dot_tol, 1);
    }
  }
}

/* Independent long double (extended precision on x86_64) high-order series
 * reference for cos(sqrt(x)), sinc(sqrt(x)), and sqrt(x)*d/dx cos(sqrt(x)). */
void check_taylor_order_selection() {
  using cp2k::ot::taylor_order_for_bound;
  constexpr double eps = 1.0e-16;
  constexpr int max_t = 4;

  auto eval_ref_cos_sinc_dcos = [](long double x, long double &cos_exact,
                                   long double &sinc_exact,
                                   long double &sx_dcos_exact,
                                   long double &x_dsinc_exact) {
    const long double sx = std::sqrt(x);
    /* Independent trigonometric form; half-angle avoids cos(sx)-1 cancellation */
    const long double s_half = std::sin(0.5L * sx);
    cos_exact = 1.0L - 2.0L * s_half * s_half;
    if (x == 0.0L) {
      sinc_exact = 1.0L;
      sx_dcos_exact = 0.0L;
      x_dsinc_exact = 0.0L;
    } else {
      sinc_exact = std::sin(sx) / sx;
      sx_dcos_exact = -0.5L * sx * sinc_exact;
      x_dsinc_exact = 0.5L * (cos_exact - sinc_exact);
    }
  };
  auto eval_taylor_trunc = [](long double x, int ord, long double &t_cos,
                              long double &t_sinc, long double &sx_dt_cos,
                              long double &x_dt_sinc) {
    const long double sx = std::sqrt(x);
    long double f_even = 1.0L, xp = 1.0L, sign = 1.0L;
    t_cos = 0.0L;
    t_sinc = 0.0L;
    sx_dt_cos = 0.0L;
    x_dt_sinc = 0.0L;
    for (int k = 0; k <= ord; ++k) {
      if (k > 0) {
        f_even *= static_cast<long double>(2 * k - 1) *
                  static_cast<long double>(2 * k);
        xp *= x;
        sign = -sign;
      }
      t_cos += sign * xp / f_even;
      const long double denom_s = f_even * static_cast<long double>(2 * k + 1);
      t_sinc += sign * xp / denom_s;
      if (k > 0) {
        const long double xp_m1 = (k == 1) ? 1.0L : (xp / x);
        sx_dt_cos += sx * sign * static_cast<long double>(k) * xp_m1 / f_even;
        x_dt_sinc += sign * static_cast<long double>(k) * xp / denom_s;
      }
    }
  };

  /* 1. Underestimate regression (C2 step-11 spin 1/2 spiked P eigenvalues):
   * legacy unscaled arnoldi returned ~3.56e-5 -> N=2 (~2.38e-9 error at true
   * lambda_max=1.1968273e-2). Certified bound triggers exact diag (N > 4). */
  const double spiked_x[2] = {1.1968273084454384e-2, 6.9430321170634154e-3};
  for (int i = 0; i < 2; ++i) {
    if (taylor_order_for_bound(spiked_x[i], eps, max_t) <= max_t) {
      std::fprintf(stderr,
                   "FAIL [taylor_order]: spiked x=%.6e must reject N<=%d\n",
                   spiked_x[i], max_t);
      std::exit(1);
    }
  }
  {
    long double ce, se, de, dse, tc, ts, dt, dts;
    eval_ref_cos_sinc_dcos(spiked_x[0], ce, se, de, dse);
    eval_taylor_trunc(spiked_x[0], 2, tc, ts, dt, dts);
    const double err_n2 = static_cast<double>(std::abs(ce - tc));
    if (!(err_n2 > 1.0e-9 && err_n2 < 5.0e-9)) {
      std::fprintf(stderr, "FAIL [taylor_order]: unexpected N=2 error %.3e\n",
                   err_n2);
      std::exit(1);
    }
  }

  /* 2. Gradient threshold & derivative monotonicity boundary:
   * - For N=1..4 gradient error gates order before value error (1e-8 -> N=2,
   *   1e-3 -> N=4, 1.1968e-2 -> diag).
   * - Derivative ratio is x/[(2N+2)(2N+3)]: for N=0 (max_taylor=0), at x=8.0
   *   (6 < 8 < 12) value terms decrease but derivative terms grow, so N=0 is
   *   rejected even with loose eps; x=5.0 (< 6) passes N=0. */
  if (taylor_order_for_bound(1.0e-8, eps, max_t) != 2 ||
      taylor_order_for_bound(1.0e-3, eps, max_t) != 4 ||
      taylor_order_for_bound(8.0, 100.0, 0) != 1 ||
      taylor_order_for_bound(5.0, 100.0, 0) != 0) {
    std::fprintf(stderr,
                 "FAIL [taylor_order]: gradient gate or mono_limit failed\n");
    std::exit(1);
  }

  /* 3. Retained Taylor: small steps keep N <= 4 with all errors <= eps. */
  const struct {
    double x;
    int expected_n;
  } retained[] = {
      {0.0, 0},
      {1.0e-10, 1},
      {2.307330e-3, 4},
      {5.359723e-3, 4},
  };
  for (const auto &rc : retained) {
    const int n = taylor_order_for_bound(rc.x, eps, max_t);
    if (n != rc.expected_n || n > max_t) {
      std::fprintf(stderr, "FAIL [taylor_order]: x=%.3e got N=%d exp %d\n",
                   rc.x, n, rc.expected_n);
      std::exit(1);
    }
    long double ce, se, de, dse, tc, ts, dt, dts;
    eval_ref_cos_sinc_dcos(rc.x, ce, se, de, dse);
    eval_taylor_trunc(rc.x, n, tc, ts, dt, dts);
    if (!(std::abs(ce - tc) <= 2.0e-16L && std::abs(se - ts) <= 2.0e-16L &&
          std::abs(de - dt) <= 2.0e-16L && std::abs(dse - dts) <= 2.0e-16L)) {
      std::fprintf(stderr,
                   "FAIL [taylor_order]: N=%d truncation exceeds tol at %.3e\n",
                   n, rc.x);
      std::exit(1);
    }
  }

  /* 4. Boundary settings preservation: MAX_TAYLOR -1, EPS_TAYLOR 0, NaN/Inf. */
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  if (taylor_order_for_bound(0.0, eps, -1) != 0 ||
      taylor_order_for_bound(1.0e-6, eps, -1) != 0 ||
      taylor_order_for_bound(0.0, 0.0, max_t) != 0 ||
      taylor_order_for_bound(1.0e-6, 0.0, max_t) != max_t + 1 ||
      taylor_order_for_bound(nan, eps, max_t) != max_t + 1 ||
      taylor_order_for_bound(inf, eps, max_t) != max_t + 1) {
    std::fprintf(stderr, "FAIL [taylor_order]: flag/non-finite handling\n");
    std::exit(1);
  }
}

/* Equal eigenvalues (s_i == s_j), all-zero spectra and the padded n % 64 tail
 * must not raise FE_DIVBYZERO / FE_INVALID: LLVM is free to evaluate quotients
 * on every SIMD lane, so every denominator must be safe on discarded lanes. */
void check_p2m_fp_exceptions() {
  const int sizes[] = {1, 63, 64, 65};
  const double probes[] = {0.0, 1e-12, 0.3, 0.4999, 0.5, 0.55, 0.7, 1.0, 5.0};
  for (int n : sizes) {
    std::vector<double> s(n), sinc_s(n), sh(n), ch(n), cb(n), sb(n);
    for (int mode = 0; mode < 3; ++mode) {
      for (double si : probes) {
        for (int i = 0; i < n; ++i) {
          /* mode 0: diagonal (s_j == s_i); 1: all zero; 2: mixed with zeros */
          s[i] = (mode == 0) ? si : (mode == 1) ? 0.0 : ((i % 3 == 0) ? 0.0 : si + 0.01 * i);
          sinc_s[i] = ref_sinc(s[i]);
          sh[i] = std::sin(0.5 * s[i]);
          ch[i] = std::cos(0.5 * s[i]);
        }
        const double sinc_i = ref_sinc(si);
        const double sh_i = std::sin(0.5 * si), ch_i = std::cos(0.5 * si);
        std::feclearexcept(FE_ALL_EXCEPT);
        ot_p2m_b_row(n, si, sinc_i, sh_i, ch_i, s.data(), sinc_s.data(),
                     sh.data(), ch.data(), cb.data(), sb.data());
        const int raised = std::fetestexcept(FE_DIVBYZERO | FE_INVALID);
        if (raised != 0) {
          std::fprintf(stderr,
                       "FAIL [ot_p2m_b_row FP]: n=%d mode=%d s_i=%g raised%s%s\n",
                       n, mode, si, (raised & FE_DIVBYZERO) ? " FE_DIVBYZERO" : "",
                       (raised & FE_INVALID) ? " FE_INVALID" : "");
          std::exit(1);
        }
        for (int i = 0; i < n; ++i) {
          const double rc = -0.5 * ref_sinc(0.5 * (si - s[i])) *
                            ref_sinc(0.5 * (si + s[i]));
          const double rs = ref_sincf(si, s[i]);
          if (!std::isfinite(cb[i]) || !std::isfinite(sb[i]) ||
              !(std::abs(cb[i] - rc) < 1e-13) || !(std::abs(sb[i] - rs) < 1e-13)) {
            std::fprintf(stderr,
                         "FAIL [ot_p2m_b_row FP]: n=%d mode=%d s_i=%g i=%d cb=%g "
                         "(ref %g) sb=%g (ref %g)\n",
                         n, mode, si, i, cb[i], rc, sb[i], rs);
            std::exit(1);
          }
        }
      }
    }
  }
}

} // namespace

int main() {
  check_ot_streaming_helpers();

  constexpr int T = 64;
  /* Zero-libm ot_p2m_b_row across all 3 qs_ot_sincf branches */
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
    ot_p2m_b_row(T, s[j], sinc_s[j], sh[j], ch[j], s, sinc_s, sh, ch, cb_out,
                 sb_out);
    for (int i = 0; i < T; ++i) {
      const double rc =
          -0.5 * ref_sinc(0.5 * (s[j] - s[i])) * ref_sinc(0.5 * (s[j] + s[i]));
      const double rs = ref_sincf(s[j], s[i]);
      if (!std::isfinite(cb_out[i]) || !std::isfinite(sb_out[i])) {
        std::fprintf(stderr, "FAIL [ot_p2m_b_row]: non-finite at j=%d i=%d\n",
                     j, i);
        return 1;
      }
      max_cb = std::max(max_cb, std::abs(cb_out[i] - rc));
      max_sb = std::max(max_sb, std::abs(sb_out[i] - rs));
    }
  }
  if (!(max_cb < 1e-13) || !(max_sb < 1e-13)) {
    std::fprintf(stderr, "FAIL [ot_p2m_b_row]: max_cb=%.3e max_sb=%.3e\n",
                 max_cb, max_sb);
    return 1;
  }

  check_taylor_order_selection();
  check_p2m_fp_exceptions();

  std::printf("PASS test_ot_kernels (5 C++ helpers + ot_p2m_b_row + taylor_order"
              " + FE_DIVBYZERO/FE_INVALID-free tails; max_cb=%.3e max_sb=%.3e)\n",
              max_cb, max_sb);
  return 0;
}
