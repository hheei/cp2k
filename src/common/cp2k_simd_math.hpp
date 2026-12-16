/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 <= 1-2 ULP FP64 Transcendental Math Ops                        */
/*                                                                            */
/*  Transliterated faithfully from mlir/schedule-library/mlir_math_ops.py.    */
/*  Zero <immintrin.h>, zero libm transcendentals, zero -ffast-math.          */
/*  Uses only +, -, *, /, std::fma, std::sqrt, and std::bit_cast so GCC/Clang */
/*  auto-vectorize straight to AVX-512 ZMM / AVX2 YMM / ARM SVE & NEON with   */
/*  0 @plt calls and full IEEE-754 bit provenance.                            */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_SIMD_MATH_HPP
#define CP2K_SIMD_MATH_HPP

#include <bit>
#include <cmath>
#include <cstdint>

namespace cp2k::math {

// ---------------------------------------------------------------------------
// IEEE-754 Binary64 Layout & Range-Reduction Constants
// ---------------------------------------------------------------------------
inline constexpr uint64_t kF64ExpShift = 52U;
inline constexpr uint64_t kF64ExpBias = 1023ULL;
inline constexpr uint64_t kF64ExpMask = 0x7FF0000000000000ULL;
inline constexpr uint64_t kF64MantissaMask = 0x000FFFFFFFFFFFFFULL;
inline constexpr uint64_t kF64OneBits = 0x3FF0000000000000ULL;
inline constexpr uint64_t kF64IntToFpMagicBits = 0x4330000000000000ULL;
inline constexpr double kF64IntToFpMagic = 4503599627370496.0;  // 2^52
inline constexpr double kF64ExpBiasPlusMagic = kF64IntToFpMagic + 1023.0;

// log_pos centering onto m in [sqrt(1/2), sqrt(2))
inline constexpr uint64_t kLogSqrtHalfBits = 0x3FE6A09E667F3BCDULL;
inline constexpr uint64_t kLogSqrt2Offset = kF64OneBits - kLogSqrtHalfBits;  // 0x00095F619980C433

// Cody-Waite split of ln(2) = kLn2Hi + kLn2Lo (> 85 bits)
inline constexpr double kLn2Hi = 6.93147180485539138e-01;  // 0x3FE62E42FEFA0000
inline constexpr double kLn2Lo = 7.44061711001239685e-11;
inline constexpr double kInvLn2 = 1.44269504088896339e+00;

// exp_f64 IEEE-754 magic round-to-nearest-even (1.5 * 2^52)
inline constexpr uint64_t kExpRoundMagicBits = 0x4338000000000000ULL;
inline constexpr double kExpRoundMagic = 1.5 * kF64IntToFpMagic;  // 6755399441055744.0

// Exact integer division by 3 and 5 for 11-bit exponents (0 <= e <= 2047)
inline constexpr uint64_t kDiv3RecipMul = 21846ULL;
inline constexpr uint64_t kDiv5RecipMul = 13108ULL;
inline constexpr uint64_t kRecipDivShift = 16U;

// Exact ((double)0.8 - 4/5) * ln(2) correction for LibXC pow(x, -0.8)
inline constexpr double kPowM08ExpCorr = 3.07819175343062752e-17;

// Degree-5 Chebyshev minimax for m^(1/3) on [1, 2)
inline constexpr double kCbrtPoly[6] = {
    4.75146936240594231e-01,  8.31743144241996801e-01, -4.60297726761411674e-01,
    1.96654797007998539e-01, -4.83183206797737838e-02,  5.07295332502621932e-03,
};
inline constexpr double kCbrtPow2Hi[3] = {
    1.0, 1.25992104989487319e+00, 1.58740105196819958e+00,
};
inline constexpr double kCbrtPow2Lo[3] = {
    0.0, -2.58993337530050692e-17, -1.08690081941978230e-16,
};

// Minimax odd-power coefficients for log(m) = 2*s * (1 + s^2 * P(s^2))
inline constexpr double kLogPoly[7] = {
    3.33333333333333259e-01,
    1.99999999999551148e-01,
    1.42857143127516462e-01,
    1.11111055182857757e-01,
    9.09145090015862356e-02,
    7.66560092188171838e-02,
    7.31176284758713740e-02,
};

// Degree-6 Chebyshev minimax for m^(-1/5) on [1, 2)
inline constexpr double kPowM02Poly[7] = {
    1.48149490587367749e+00, -1.03806808941863871e+00, 9.81887463829555274e-01,
   -6.18121297535013992e-01,  2.40201171542580194e-01, -5.22703799745186451e-02,
    4.87571948838364834e-03,
};
inline constexpr double kPowM08RemHi[4] = {
    5.74349177498517549e-01, 3.29876977693223550e-01,
    1.89464570813799749e-01, 1.08818820412015516e-01,
};
inline constexpr double kPowM08RemLo[4] = {
    -4.56904269681701487e-17, 1.50511220577214178e-17,
     1.16658480368445926e-17, 1.80574340374735341e-18,
};

// Exact Maclaurin coefficients in u^2 for sinc(u) = sum_{k=0}^9 (-1)^k/(2k+1)! u^(2k)
inline constexpr double kSincTaylorCoeffs[10] = {
    1.0,
   -1.0 / 6.0,
    1.0 / 120.0,
   -1.0 / 5040.0,
    1.0 / 362880.0,
   -1.0 / 39916800.0,
    1.0 / 6227020800.0,
   -1.0 / 1307674368000.0,
    1.0 / 355687428096000.0,
   -1.0 / 121645100408832000.0,
};

// Exact Maclaurin coefficients in u^2 for cos(u) = sum_{k=0}^8 (-1)^k/(2k)! u^(2k)
inline constexpr double kCosTaylorCoeffs[9] = {
    1.0,
   -1.0 / 2.0,
    1.0 / 24.0,
   -1.0 / 720.0,
    1.0 / 40320.0,
   -1.0 / 3628800.0,
    1.0 / 479001600.0,
   -1.0 / 87178291200.0,
    1.0 / 20922789888000.0,
};

// ---------------------------------------------------------------------------
// Internal FMA Helpers
// ---------------------------------------------------------------------------
namespace detail {

[[gnu::always_inline]] inline double fms(double a, double b, double c) noexcept {
  return std::fma(a, b, -c);
}

[[gnu::always_inline]] inline double fnma(double a, double b, double c) noexcept {
  return std::fma(-a, b, c);
}

// Branchless bit-level conditional select (prevents GCC GIMPLE branchification and
// LLVM SimplifyCFG switch lowering so outer loops auto-vectorize cleanly to ZMM).
[[gnu::always_inline]] inline double select_bits(bool cond, double a, double b) noexcept {
  const uint64_t m = -static_cast<uint64_t>(cond);
  return std::bit_cast<double>((std::bit_cast<uint64_t>(a) & m) |
                               (std::bit_cast<uint64_t>(b) & ~m));
}

template <int N>
[[gnu::always_inline]] inline double horner_mul(double x, const double (&c)[N]) noexcept {
  double acc = c[N - 1];
  for (int i = N - 2; i >= 0; --i) {
    acc = c[i] + x * acc;
  }
  return acc;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Non-Speculative IEEE-754 Bit-Level Guards
// ---------------------------------------------------------------------------
[[gnu::always_inline]] inline bool is_finite_bits(double x) noexcept {
  return (std::bit_cast<uint64_t>(x) & kF64ExpMask) != kF64ExpMask;
}

[[gnu::always_inline]] inline double select_bits(bool cond, double a, double b) noexcept {
  return detail::select_bits(cond, a, b);
}

// Vectorizable bit-level zeroing for non-finite inputs (+0.0 if Inf/NaN).
[[gnu::always_inline]] inline double zero_if_nonfinite(double x) noexcept {
  const uint64_t xi = std::bit_cast<uint64_t>(x);
  const uint64_t mask = -static_cast<uint64_t>((xi & kF64ExpMask) != kF64ExpMask);
  return std::bit_cast<double>(xi & mask);
}

// Masks non-finite inputs to +0.0 cleanly at the integer bit level and inserts a
// scalar register barrier on x86/aarch64 (note: scalar asm barrier blocks loop
// auto-vectorization; prefer zero_if_nonfinite() inside vectorized loops).
[[gnu::always_inline]] inline double zero_if_nonfinite_barrier(double x) noexcept {
  const uint64_t xi = std::bit_cast<uint64_t>(x);
  const uint64_t mask = -static_cast<uint64_t>((xi & kF64ExpMask) != kF64ExpMask);
  double res = std::bit_cast<double>(xi & mask);
#if defined(__x86_64__) || defined(_M_X64)
  __asm__ volatile("" : "+x"(res));
#elif defined(__aarch64__)
  __asm__ volatile("" : "+w"(res));
#endif
  return res;
}

// ---------------------------------------------------------------------------
// 1. Trig Taylor Helpers (|u| <= 0.5, given u2 = u * u)
// ---------------------------------------------------------------------------
[[gnu::always_inline]] inline double sinc_taylor_u2(double u2) noexcept {
  return detail::horner_mul(u2, kSincTaylorCoeffs);
}

[[gnu::always_inline]] inline double cos_taylor_u2(double u2) noexcept {
  return detail::horner_mul(u2, kCosTaylorCoeffs);
}

// ---------------------------------------------------------------------------
// 2. cbrt_pos(x): <= 1 ULP for positive finite normal FP64 x
// ---------------------------------------------------------------------------
[[gnu::always_inline]] inline double cbrt_pos(double x) noexcept {
  const uint64_t bits = std::bit_cast<uint64_t>(x);
  const uint64_t eu = bits >> kF64ExpShift;
  const double m = std::bit_cast<double>((bits & kF64MantissaMask) | kF64OneBits);

  const double m2 = m * m;
  const double m4 = m2 * m2;
  const double p01 = std::fma(kCbrtPoly[1], m, kCbrtPoly[0]);
  const double p23 = std::fma(kCbrtPoly[3], m, kCbrtPoly[2]);
  const double p45 = std::fma(kCbrtPoly[5], m, kCbrtPoly[4]);
  const double y = std::fma(m4, p45, std::fma(m2, p23, p01));

  // 1 Dekker-compensated Halley step
  const double y2 = y * y;
  const double y2_lo = detail::fms(y, y, y2);
  const double y3 = y2 * y;
  const double res_m = std::fma(y, y2_lo, detail::fms(y2, y, m));
  const double corr = y * (res_m / std::fma(2.0, y3, m));

  // eu = 3 * q + r
  const uint64_t q = (eu * kDiv3RecipMul) >> kRecipDivShift;
  const uint64_t r = eu - ((q << 1U) + q);
  const uint64_t mk1 = -static_cast<uint64_t>(r == 1ULL);
  const uint64_t mk2 = -static_cast<uint64_t>(r == 2ULL);
  const uint64_t mk0 = ~(mk1 | mk2);
  const double sr = std::bit_cast<double>(
      (mk0 & std::bit_cast<uint64_t>(kCbrtPow2Hi[0])) |
      (mk1 & std::bit_cast<uint64_t>(kCbrtPow2Hi[1])) |
      (mk2 & std::bit_cast<uint64_t>(kCbrtPow2Hi[2])));
  const double sr_lo = std::bit_cast<double>(
      (mk1 & std::bit_cast<uint64_t>(kCbrtPow2Lo[1])) |
      (mk2 & std::bit_cast<uint64_t>(kCbrtPow2Lo[2])));
  const double p2 = std::bit_cast<double>((q + (kF64ExpBias - 341ULL)) << kF64ExpShift);

  const double p_hi = y * sr;
  const double p_lo = detail::fms(y, sr, p_hi);
  const double scaled = p_hi + std::fma(y, sr_lo, detail::fnma(corr, sr, p_lo));
  return scaled * p2;
}

// ---------------------------------------------------------------------------
// 3. log_pos(u): <= 2 ULP for positive finite normal FP64 u
// ---------------------------------------------------------------------------
[[gnu::always_inline]] inline double log_pos(double u) noexcept {
  const uint64_t adj = std::bit_cast<uint64_t>(u) + kLogSqrt2Offset;
  const double ef = std::bit_cast<double>((adj >> kF64ExpShift) | kF64IntToFpMagicBits);
  const double ed = ef - kF64ExpBiasPlusMagic;
  const double m = std::bit_cast<double>((adj & kF64MantissaMask) + kLogSqrtHalfBits);

  const double s = (m - 1.0) / (m + 1.0);
  const double w = s * s;
  const double w2 = w * w;
  const double w4 = w2 * w2;

  const double q01 = std::fma(kLogPoly[1], w, kLogPoly[0]);
  const double q23 = std::fma(kLogPoly[3], w, kLogPoly[2]);
  const double q45 = std::fma(kLogPoly[5], w, kLogPoly[4]);
  const double poly = std::fma(w4, std::fma(kLogPoly[6], w2, q45), std::fma(w2, q23, q01));

  const double s2 = s + s;
  const double lo = std::fma(ed, kLn2Lo, std::fma(s2 * w, poly, s2));
  return std::fma(ed, kLn2Hi, lo);
}

// ---------------------------------------------------------------------------
// 4. log1p_f64(u): <= 2.7 ULP for finite FP64 u > -1.0
// ---------------------------------------------------------------------------
[[gnu::always_inline]] inline double log1p_f64(double u) noexcept {
  const double x = 1.0 + u;
  const uint64_t adj = std::bit_cast<uint64_t>(x) + kLogSqrt2Offset;
  const uint64_t e_biased = adj >> kF64ExpShift;
  const double ef = std::bit_cast<double>(e_biased | kF64IntToFpMagicBits);
  const double ed = ef - kF64ExpBiasPlusMagic;
  const double m = std::bit_cast<double>((adj & kF64MantissaMask) + kLogSqrtHalfBits);

  const bool is_e0 = (e_biased == kF64ExpBias);
  const double num = detail::select_bits(is_e0, u, m - 1.0);
  const double den = detail::select_bits(is_e0, 2.0 + u, m + 1.0);
  const double s = num / den;

  const double w = s * s;
  const double w2 = w * w;
  const double w4 = w2 * w2;

  const double q01 = std::fma(kLogPoly[1], w, kLogPoly[0]);
  const double q23 = std::fma(kLogPoly[3], w, kLogPoly[2]);
  const double q45 = std::fma(kLogPoly[5], w, kLogPoly[4]);
  const double poly = std::fma(w4, std::fma(kLogPoly[6], w2, q45), std::fma(w2, q23, q01));

  const double s2 = s + s;
  const double lo = std::fma(ed, kLn2Lo, std::fma(s2 * w, poly, s2));
  return std::fma(ed, kLn2Hi, lo);
}

// ---------------------------------------------------------------------------
// 5. exp_expm1_f64 / exp_f64 / expm1_f64
// ---------------------------------------------------------------------------
struct ExpExpm1 {
  double exp_val;
  double expm1_val;
  bool is_ok;  // (x <= -746.0) || (-708.0 <= x && x <= 708.0), matching mlir_math_ops.py
};

[[gnu::always_inline]] inline ExpExpm1 exp_expm1_f64(double x) noexcept {
  const bool under = (x <= -746.0);
  const bool ge_lo = (x >= -708.0);
  const bool norm = ge_lo & (x <= 708.0);
  const bool is_ok = under | norm;

  const double xc = detail::select_bits(norm, x, 0.0);
  const double z = std::fma(xc, kInvLn2, kExpRoundMagic);
  const double k = z - kExpRoundMagic;
  const double r = detail::fnma(k, kLn2Lo, detail::fnma(k, kLn2Hi, xc));

  const double r2 = r * r;
  const double r4 = r2 * r2;
  const double r8 = r4 * r4;
  const double p0_hi = std::fma(1.0 / 6.0, r, 0.5);
  const double p1 = std::fma(
      r2, std::fma(1.0 / 5040.0, r, 1.0 / 720.0),
      std::fma(1.0 / 120.0, r, 1.0 / 24.0));
  const double p2 = std::fma(
      r2, std::fma(1.0 / 39916800.0, r, 1.0 / 3628800.0),
      std::fma(1.0 / 362880.0, r, 1.0 / 40320.0));
  const double p3 = std::fma(1.0 / 6227020800.0, r, 1.0 / 479001600.0);
  const double tail = std::fma(r8, std::fma(r4, p3, p2), std::fma(r4, p1, r2 * p0_hi));

  // FastTwoSum(r, tail)
  const double poly_m1 = r + tail;
  const double poly_m1_lo = (r - poly_m1) + tail;

  const uint64_t kp = std::bit_cast<uint64_t>(z) - (kExpRoundMagicBits - kF64ExpBias);
  const double pw2 = std::bit_cast<double>(kp << kF64ExpShift);

  const double e_val = detail::select_bits(under, 0.0, (1.0 + poly_m1) * pw2);
  const double em1_hi = std::fma(pw2, poly_m1, pw2 - 1.0);
  const double em1_comp = std::fma(pw2, poly_m1_lo, em1_hi);
  const double em1_val = detail::select_bits(ge_lo, em1_comp, -1.0);
  return {e_val, em1_val, is_ok};
}

[[gnu::always_inline]] inline double exp_f64(double x, bool *is_ok = nullptr) noexcept {
  const ExpExpm1 r = exp_expm1_f64(x);
  if (is_ok != nullptr) {
    *is_ok = r.is_ok;
  }
  return r.exp_val;
}

[[gnu::always_inline]] inline double expm1_f64(double x, bool *is_ok = nullptr) noexcept {
  const ExpExpm1 r = exp_expm1_f64(x);
  if (is_ok != nullptr) {
    *is_ok = (x <= 708.0);
  }
  return r.expm1_val;
}

// ---------------------------------------------------------------------------
// 6. pow_m08_ge1(x): <= 2 ULP vs pow(x, -0.8) for x in [1.0, 1e30]
// ---------------------------------------------------------------------------
[[gnu::always_inline]] inline double pow_m08_ge1(double x) noexcept {
  const uint64_t bits = std::bit_cast<uint64_t>(x);
  const uint64_t e = (bits >> kF64ExpShift) - kF64ExpBias;
  const double m = std::bit_cast<double>((bits & kF64MantissaMask) | kF64OneBits);

  const double m2 = m * m;
  const double m4 = m2 * m2;
  const double p01 = std::fma(kPowM02Poly[1], m, kPowM02Poly[0]);
  const double p23 = std::fma(kPowM02Poly[3], m, kPowM02Poly[2]);
  const double p45 = std::fma(kPowM02Poly[5], m, kPowM02Poly[4]);
  const double y = std::fma(m4, std::fma(kPowM02Poly[6], m2, p45), std::fma(m2, p23, p01));

  // Double-double residual m * y^5 - 1 and 1 Halley step
  const double y2_hi = y * y;
  const double y2_lo = detail::fms(y, y, y2_hi);
  const double y4_hi = y2_hi * y2_hi;
  const double y4_lo = std::fma(y2_hi + y2_hi, y2_lo, detail::fms(y2_hi, y2_hi, y4_hi));
  const double my_hi = m * y;
  const double my_lo = detail::fms(m, y, my_hi);
  const double ph = y4_hi * my_hi;
  const double pl = std::fma(y4_hi, my_lo, std::fma(y4_lo, my_hi, detail::fms(y4_hi, my_hi, ph)));
  const double res = (ph - 1.0) + pl;

  const double delta = (-y) * (res / std::fma(3.0, res, 5.0));
  const double y1 = y + delta;
  const double y1_lo = (y - y1) + delta;

  // Double-double u = y1^4 ~= m^(-4/5)
  const double z_hi = y1 * y1;
  const double z_lo = std::fma(y1 + y1, y1_lo, detail::fms(y1, y1, z_hi));
  const double u_hi = z_hi * z_hi;
  const double u_lo = std::fma(z_hi + z_hi, z_lo, detail::fms(z_hi, z_hi, u_hi));

  // e = 5 * q + r
  const uint64_t q = (e * kDiv5RecipMul) >> kRecipDivShift;
  const uint64_t q4 = q << 2U;
  const uint64_t r = e - (q4 + q);

  const uint64_t mk1 = -static_cast<uint64_t>(r == 1ULL);
  const uint64_t mk2 = -static_cast<uint64_t>(r == 2ULL);
  const uint64_t mk3 = -static_cast<uint64_t>(r == 3ULL);
  const uint64_t mk4 = -static_cast<uint64_t>(r == 4ULL);
  const uint64_t mk0 = ~(mk1 | mk2 | mk3 | mk4);
  const double sr_hi = std::bit_cast<double>(
      (mk0 & kF64OneBits) |
      (mk1 & std::bit_cast<uint64_t>(kPowM08RemHi[0])) |
      (mk2 & std::bit_cast<uint64_t>(kPowM08RemHi[1])) |
      (mk3 & std::bit_cast<uint64_t>(kPowM08RemHi[2])) |
      (mk4 & std::bit_cast<uint64_t>(kPowM08RemHi[3])));
  const double sr_lo = std::bit_cast<double>(
      (mk1 & std::bit_cast<uint64_t>(kPowM08RemLo[0])) |
      (mk2 & std::bit_cast<uint64_t>(kPowM08RemLo[1])) |
      (mk3 & std::bit_cast<uint64_t>(kPowM08RemLo[2])) |
      (mk4 & std::bit_cast<uint64_t>(kPowM08RemLo[3])));

  const double s_hi = u_hi * sr_hi;
  const double e_d = std::bit_cast<double>(e | kF64IntToFpMagicBits) - kF64IntToFpMagic;
  const double s_lo = detail::fnma(
      e_d * kPowM08ExpCorr,
      s_hi,
      std::fma(u_hi, sr_lo, std::fma(u_lo, sr_hi, detail::fms(u_hi, sr_hi, s_hi))));
  const double pow2 = std::bit_cast<double>((kF64ExpBias - q4) << kF64ExpShift);
  return (s_hi + s_lo) * pow2;
}

}  // namespace cp2k::math

#endif  // CP2K_SIMD_MATH_HPP
