/*----------------------------------------------------------------------------*/
/*  CP2K MLIR — Core Pseudopotential MLIR Kernel Legality Test                */
/*  Verifies `core_ppl_aux_tile8` against generated `cp2k_mlir_kernels_abi.h` */
/*  and 80-bit `long double` analytical formulas under ASan + UBSan:          */
/*    1. Normal range across nct in {1..4}, t=0, sab_arg=0, wide rho/zetc     */
/*    2. Subnormal transition (-746 < x < -708 -> ok==0)                      */
/*    3. Deep underflow (x <= -746 -> cc==0.0, ok==1, zero NaN/Inf)           */
/*----------------------------------------------------------------------------*/
#include "core_ppl_aux.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr long double kPiLd = 3.141592653589793238462643383279502884197L;

double rel_err(double got, long double ref) {
  const long double den = std::max(
      1.0L, std::max(std::abs(static_cast<long double>(got)), std::abs(ref)));
  return static_cast<double>(std::abs(static_cast<long double>(got) - ref) /
                             den);
}

void ref_ppl_aux(double rho_d, double t_d, double sab_d, double zetc_d,
                 double c1_d, double c2_d, double c3_d, double c4_d,
                 long double &cc, long double &f, long double &p0,
                 long double &p1, long double &p2, long double &p3) {
  const long double rho = rho_d, t = t_d, sab = sab_d, zetc = zetc_d;
  const long double c1 = c1_d, c2 = c2_d, c3 = c3_d, c4 = c4_d;
  const long double q = rho + zetc;
  f = zetc / q;
  cc = std::pow(kPiLd / q, 1.5L) * std::exp(-(sab + t * f));

  const long double q2 = q * q, q3 = q2 * q, q4 = q2 * q2, q6 = q4 * q2;
  const long double r2 = rho * rho, r3 = r2 * rho, t2 = t * t, t3 = t2 * t;
  const long double a2 = 0.5L / q2 * c2;
  const long double a3 = 0.25L / q4 * c3;
  const long double a4 = 0.125L / q6 * c4;

  p0 = c1 + a2 * (2.0L * rho * t + 3.0L * q) +
       a3 * (4.0L * r2 * t2 + 20.0L * rho * t * q + 15.0L * q2) +
       a4 * (8.0L * r3 * t3 + 84.0L * r2 * t2 * q + 210.0L * rho * t * q2 +
             105.0L * q3);
  p1 = -a2 * 2.0L * rho - a3 * (8.0L * r2 * t + 20.0L * rho * q) -
       a4 * (24.0L * r3 * t2 + 168.0L * r2 * t * q + 210.0L * rho * q2);
  p2 = a3 * 8.0L * r2 + a4 * (48.0L * r3 * t + 168.0L * r2 * q);
  p3 = -a4 * 48.0L * r3;
}

} // namespace

int main() {
  using cp2k::aobasis::core_ppl_aux_tile8;
  using cp2k::aobasis::kCorePplBatch;
  static_assert(kCorePplBatch == 8);
  constexpr int B = kCorePplBatch;

  /* Lanes 0..5: normal range (incl. t=0, sab=0, large/small rho);
   * Lane 6: subnormal band (-746 < x < -708 -> ok==0);
   * Lane 7: deep underflow (x <= -746 -> cc==0.0, ok==1). */
  alignas(64)
      const double rho[B] = {0.05, 0.35, 1.8, 12.5, 85.0, 420.0, 2.0, 3.0};
  alignas(64) const double tv[B] = {0.0, 0.4, 2.7, 18.0, 0.1, 35.0, 10.0, 20.0};
  alignas(64)
      const double sab[B] = {0.0, 0.2, 3.5, 45.0, 120.0, 600.0, 720.0, 800.0};

  const double zetcs[] = {0.35, 1.8, 6.4};
  const double coeffs[4][4] = {
      {-12.5, 0.0, 0.0, 0.0},   /* nct = 1 */
      {-12.5, 4.3, 0.0, 0.0},   /* nct = 2 */
      {-12.5, 4.3, -0.9, 0.0},  /* nct = 3 */
      {-12.5, 4.3, -0.9, 0.15}, /* nct = 4 */
  };

  double max_cc_err = 0.0, max_poly_err = 0.0;
  for (double zetc : zetcs) {
    for (int ic = 0; ic < 4; ++ic) {
      const double c1 = coeffs[ic][0], c2 = coeffs[ic][1];
      const double c3 = coeffs[ic][2], c4 = coeffs[ic][3];
      alignas(64) double cc[B], fv[B], p0[B], p1[B], p2[B], p3[B];
      alignas(64) int8_t ok[B];

      core_ppl_aux_tile8(rho, tv, sab, zetc, c1, c2, c3, c4, cc, fv, p0, p1, p2,
                         p3, ok);

      for (int l = 0; l < B; ++l) {
        long double rcc, rf, rp0, rp1, rp2, rp3;
        ref_ppl_aux(rho[l], tv[l], sab[l], zetc, c1, c2, c3, c4, rcc, rf, rp0,
                    rp1, rp2, rp3);
        const double x = -(sab[l] + tv[l] * (zetc / (rho[l] + zetc)));
        const int8_t expect_ok =
            (x <= -746.0 || (x >= -708.0 && x <= 708.0)) ? 1 : 0;
        if (ok[l] != expect_ok) {
          std::fprintf(stderr,
                       "FAIL: ok mismatch at zetc=%g ic=%d lane=%d (x=%.2f "
                       "got=%d exp=%d)\n",
                       zetc, ic, l, x, (int)ok[l], (int)expect_ok);
          return 1;
        }
        if (ok[l]) {
          if (std::isnan(cc[l]) || std::isinf(cc[l])) {
            std::fprintf(stderr, "FAIL: non-finite cc at lane=%d\n", l);
            return 1;
          }
          if (x <= -746.0 && cc[l] != 0.0) {
            std::fprintf(
                stderr,
                "FAIL: expected exact 0.0 on underflow lane=%d (got %.3e)\n", l,
                cc[l]);
            return 1;
          }
          max_cc_err = std::max(max_cc_err, rel_err(cc[l], rcc));
        }
        max_poly_err = std::max({
            max_poly_err,
            rel_err(fv[l], rf),
            rel_err(p0[l], rp0),
            rel_err(p1[l], rp1),
            rel_err(p2[l], rp2),
            rel_err(p3[l], rp3),
        });
      }
    }
  }

  std::printf("PASS test_core_kernels (core_ppl_aux_tile8, 4 nct x 3 zetc x 8 "
              "lanes: max_cc=%.3e max_poly=%.3e)\n",
              max_cc_err, max_poly_err);
  if (max_cc_err > 1.0e-14 || max_poly_err > 1.0e-14) {
    std::fprintf(stderr, "FAIL: core_ppl_aux_tile8 error exceeds tolerance!\n");
    return 1;
  }
  return 0;
}
