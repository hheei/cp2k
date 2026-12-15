/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/*******************************************************************************
 * \brief LibXC 7.0.0 hybrid SIMD fast path for spin-polarized (UKS) exc+vxc of:
 *          - XC_LDA_C_PW         (id = 12)
 *          - XC_GGA_X_OPTB86B_VDW (id = 171)
 *
 *        Gated strictly on compile-time AND runtime LibXC version 7.0.0, exact
 *        default thresholds, and exact default external parameters. Every lane
 *        outside the safe interior domain (near-threshold, extreme spin,
 *        huge/tiny sigma, non-finite) is sanitized before SIMD evaluation (zero
 *        FE_INVALID) and evaluated by real LibXC xc_lda_exc_vxc / xc_gga_exc_vxc.
 ******************************************************************************/

#if !defined(__GNUC__) || defined(__clang__) || defined(__INTEL_LLVM_COMPILER)
#pragma STDC FP_CONTRACT OFF
#endif

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

#if defined(__LIBXC)
#include <xc.h>
#include <xc_version.h>
#if (XC_MAJOR_VERSION == 7) && (XC_MINOR_VERSION == 0) && (XC_MICRO_VERSION == 0)
#define CP2K_LIBXC_FAST_V700 1
#endif
#endif

// Exact LibXC 7.0.0 constants (src/util.h, src/lda_c_pw.c, src/gga_x_b86.c)
#define XC7_PI 3.141592653589793238462643383279502884197
#define XC7_M_CBRTPI 1.464591887561523263020142527263790391739
#define XC7_M_CBRT2 1.259921049894873164767210607278228350570
#define XC7_M_CBRT3 1.442249570307408382321638310780109588392
#define XC7_M_CBRT4 1.587401051968199474751705639272308260391
#define XC7_MU_GE 0.1234567901234567901234567901234567901235
#define XC7_X2S 0.1282782438530421943003109254455883701296
#define XC7_B86_BETA (XC7_MU_GE * XC7_X2S * XC7_X2S)
#define XC7_B86_CX (-0.375 * (XC7_M_CBRT3 / XC7_M_CBRTPI) * 2.0 * XC7_M_CBRT2)

// 1-ULP cbrt/log constants
#define XC_CBRT2_HI 1.25992104989487319e+00
#define XC_CBRT2_LO (-2.58993337530050692e-17)
#define XC_CBRT4_HI 1.58740105196819958e+00
#define XC_CBRT4_LO (-1.08690081941978230e-16)
#define XC_CBRT_P0 4.75146936240594231e-01
#define XC_CBRT_P1 8.31743144241996801e-01
#define XC_CBRT_P2 (-4.60297726761411674e-01)
#define XC_CBRT_P3 1.96654797007998539e-01
#define XC_CBRT_P4 (-4.83183206797737838e-02)
#define XC_CBRT_P5 5.07295332502621932e-03

#define XC_LN2_HI 6.93147180485539138e-01
#define XC_LN2_LO 7.44061711001239685e-11
#define XC_LOG_P0 3.33333333333333259e-01
#define XC_LOG_P1 1.99999999999551148e-01
#define XC_LOG_P2 1.42857143127516462e-01
#define XC_LOG_P3 1.11111055182857757e-01
#define XC_LOG_P4 9.09145090015862356e-02
#define XC_LOG_P5 7.66560092188171838e-02
#define XC_LOG_P6 7.31176284758713740e-02

// Exact hi+lo table for 2^(-4*r/5), r = 0..4, and degree-6 Chebyshev polynomial
// for m^(-1/5) on [1, 2] (max rel err 5.06e-7 before 1 Dekker Halley step).
#define XC_P5_R1_HI 5.74349177498517549e-01
#define XC_P5_R1_LO (-4.56904269681701487e-17)
#define XC_P5_R2_HI 3.29876977693223550e-01
#define XC_P5_R2_LO 1.50511220577214178e-17
#define XC_P5_R3_HI 1.89464570813799749e-01
#define XC_P5_R3_LO 1.16658480368445926e-17
#define XC_P5_R4_HI 1.08818820412015516e-01
#define XC_P5_R4_LO 1.80574340374735341e-18

#define XC_M15_P0 1.48149490587367749e+00
#define XC_M15_P1 (-1.03806808941863871e+00)
#define XC_M15_P2 9.81887463829555274e-01
#define XC_M15_P3 (-6.18121297535013992e-01)
#define XC_M15_P4 2.40201171542580194e-01
#define XC_M15_P5 (-5.22703799745186451e-02)
#define XC_M15_P6 4.87571948838364834e-03
// Exact correction for (double)(4.0/5.0) - 4/5 = +1/(5*2^52) times ln(2),
// so x^(-4/5) matches LibXC's 1.0 / pow(x, 0.8) to <= 1-2 ULP up to x = 1e30.
#define XC_P5_EPS_LN2 3.07819175343062752e-17

#if defined(CP2K_LIBXC_FAST_V700)

static const char *const xc7_pw_names[22] = {
    "_pp[0]",     "_pp[1]",     "_pp[2]",     "_a[0]",      "_a[1]",
    "_a[2]",      "_alpha1[0]", "_alpha1[1]", "_alpha1[2]", "_beta1[0]",
    "_beta1[1]",  "_beta1[2]",  "_beta2[0]",  "_beta2[1]",  "_beta2[2]",
    "_beta3[0]",  "_beta3[1]",  "_beta3[2]",  "_beta4[0]",  "_beta4[1]",
    "_beta4[2]",  "_fz20"};

static const double xc7_pw_vals[22] = {
    1.0,      1.0,      1.0,      0.031091, 0.015545, 0.016887,
    0.21370,  0.20548,  0.11125,  7.5957,   14.1189,  10.357,
    3.5876,   6.1977,   3.6231,   1.6382,   3.3662,   0.88026,
    0.49294,  0.62517,  0.49671,  1.709921};

static const char *const xc7_b86_names[3] = {"_beta", "_gamma", "_omega"};
static const double xc7_b86_vals[3] = {XC7_B86_BETA, XC7_B86_BETA, 4.0 / 5.0};

/*******************************************************************************
 * \brief Verify runtime LibXC 7.0.0 version, functional id, spin polarization,
 *        default thresholds, and exact default external parameters.
 ******************************************************************************/
int cp2k_libxc_is_checked_pol(const void *func_ptr, const int expected_id) {
  if (func_ptr == NULL)
    return 0;
  int maj = 0, min = 0, mic = 0;
  xc_version(&maj, &min, &mic);
  if (maj != 7 || min != 0 || mic != 0)
    return 0;

  const xc_func_type *func = (const xc_func_type *)func_ptr;
  if (func->info == NULL || func->ext_params == NULL)
    return 0;
  if (func->nspin != XC_POLARIZED)
    return 0;
  if (func->info->number != expected_id)
    return 0;
  if (!(func->info->flags & XC_FLAGS_HAVE_EXC) ||
      !(func->info->flags & XC_FLAGS_HAVE_VXC))
    return 0;

  const double exp_dens_thr = 1e-15;
  const double exp_zeta_thr = DBL_EPSILON;
  const double exp_sigma_thr = pow(exp_dens_thr, 4.0 / 3.0);
  if (func->dens_threshold != exp_dens_thr ||
      func->zeta_threshold != exp_zeta_thr ||
      func->sigma_threshold != exp_sigma_thr)
    return 0;

  if (expected_id == 12) {
    if (func->info->ext_params.n != 22)
      return 0;
    for (int i = 0; i < 22; i++) {
      if (func->info->ext_params.names[i] == NULL ||
          strcmp(func->info->ext_params.names[i], xc7_pw_names[i]) != 0)
        return 0;
      if (func->info->ext_params.values[i] != xc7_pw_vals[i] ||
          func->ext_params[i] != xc7_pw_vals[i])
        return 0;
    }
    return 1;
  }

  if (expected_id == 171) {
    if (func->info->ext_params.n != 3)
      return 0;
    for (int i = 0; i < 3; i++) {
      if (func->info->ext_params.names[i] == NULL ||
          strcmp(func->info->ext_params.names[i], xc7_b86_names[i]) != 0)
        return 0;
      if (func->info->ext_params.values[i] != xc7_b86_vals[i] ||
          func->ext_params[i] != xc7_b86_vals[i])
        return 0;
    }
    return 1;
  }

  return 0;
}

void *cp2k_libxc_create_checked_pol(const int func_id) {
  if (func_id != 12 && func_id != 171)
    return NULL;
  int maj = 0, min = 0, mic = 0;
  xc_version(&maj, &min, &mic);
  if (maj != 7 || min != 0 || mic != 0)
    return NULL;

  xc_func_type *func = xc_func_alloc();
  if (func == NULL)
    return NULL;
  if (xc_func_init(func, func_id, XC_POLARIZED) != 0) {
    xc_func_free(func);
    return NULL;
  }
  if (!cp2k_libxc_is_checked_pol(func, func_id)) {
    xc_func_end(func);
    xc_func_free(func);
    return NULL;
  }
  return (void *)func;
}

void cp2k_libxc_destroy(void *func_ptr) {
  if (func_ptr != NULL) {
    xc_func_type *func = (xc_func_type *)func_ptr;
    xc_func_end(func);
    xc_func_free(func);
  }
}

#else

int cp2k_libxc_is_checked_pol(const void *func_ptr, const int expected_id) {
  (void)func_ptr;
  (void)expected_id;
  return 0;
}

void *cp2k_libxc_create_checked_pol(const int func_id) {
  (void)func_id;
  return NULL;
}

void cp2k_libxc_destroy(void *func_ptr) { (void)func_ptr; }

#endif

/*******************************************************************************
 * \brief SIMD math primitives (1-ULP cbrt, log, and x^(-0.8) for x >= 1).
 *        Inputs to these helpers are guaranteed positive finite normals.
 ******************************************************************************/

#if defined(__AVX512F__)

#if defined(CP2K_LIBXC_FAST_V700)
static inline __m512d xc_cbrt_pos_avx512(const __m512d x) {
  const __m512i bits = _mm512_castpd_si512(x);
  const __m512i eu = _mm512_srli_epi64(bits, 52);

  const __m512i m_bits = _mm512_or_si512(
      _mm512_and_si512(bits, _mm512_set1_epi64(0x000FFFFFFFFFFFFFLL)),
      _mm512_set1_epi64(0x3FF0000000000000LL));
  const __m512d m = _mm512_castsi512_pd(m_bits);

  const __m512d m2 = _mm512_mul_pd(m, m);
  const __m512d m4 = _mm512_mul_pd(m2, m2);
  const __m512d p01 = _mm512_fmadd_pd(_mm512_set1_pd(XC_CBRT_P1), m,
                                      _mm512_set1_pd(XC_CBRT_P0));
  const __m512d p23 = _mm512_fmadd_pd(_mm512_set1_pd(XC_CBRT_P3), m,
                                      _mm512_set1_pd(XC_CBRT_P2));
  const __m512d p45 = _mm512_fmadd_pd(_mm512_set1_pd(XC_CBRT_P5), m,
                                      _mm512_set1_pd(XC_CBRT_P4));
  const __m512d y = _mm512_fmadd_pd(m4, p45, _mm512_fmadd_pd(m2, p23, p01));

  const __m512d y2 = _mm512_mul_pd(y, y);
  const __m512d y2_lo = _mm512_fmsub_pd(y, y, y2);
  const __m512d y3 = _mm512_mul_pd(y2, y);
  const __m512d res_m = _mm512_fmadd_pd(y, y2_lo, _mm512_fmsub_pd(y2, y, m));
  const __m512d den = _mm512_fmadd_pd(_mm512_set1_pd(2.0), y3, m);
  const __m512d corr = _mm512_mul_pd(y, _mm512_div_pd(res_m, den));

  const __m512i q = _mm512_srli_epi64(
      _mm512_mullo_epi32(eu, _mm512_set1_epi64(21846)), 16);
  const __m512i q3 = _mm512_add_epi64(_mm512_slli_epi64(q, 1), q);
  const __m512i r = _mm512_sub_epi64(eu, q3);
  const __m512d scale_r = _mm512_permutexvar_pd(
      r, _mm512_setr_pd(1.0, XC_CBRT2_HI, XC_CBRT4_HI, 1.0, 1.0, 1.0, 1.0, 1.0));
  const __m512d scale_r_lo = _mm512_permutexvar_pd(
      r,
      _mm512_setr_pd(0.0, XC_CBRT2_LO, XC_CBRT4_LO, 0.0, 0.0, 0.0, 0.0, 0.0));
  const __m512d pow2q = _mm512_castsi512_pd(
      _mm512_slli_epi64(_mm512_add_epi64(q, _mm512_set1_epi64(682)), 52));
  const __m512d p_hi = _mm512_mul_pd(y, scale_r);
  const __m512d p_lo = _mm512_fmsub_pd(y, scale_r, p_hi);
  const __m512d scaled = _mm512_add_pd(
      p_hi,
      _mm512_fmadd_pd(y, scale_r_lo, _mm512_fnmadd_pd(corr, scale_r, p_lo)));
  return _mm512_mul_pd(scaled, pow2q);
}

static inline __m512d xc_log_pos_avx512(const __m512d u) {
  const __m512i bits = _mm512_castpd_si512(u);
  const __m512i adj =
      _mm512_add_epi64(bits, _mm512_set1_epi64(0x00095F619980C433LL));
  const __m512i e_adj = _mm512_srli_epi64(adj, 52);
  const __m512d e_d = _mm512_sub_pd(
      _mm512_castsi512_pd(
          _mm512_or_si512(e_adj, _mm512_set1_epi64(0x4330000000000000LL))),
      _mm512_set1_pd(4503599627371519.0));
  const __m512d m = _mm512_castsi512_pd(_mm512_add_epi64(
      _mm512_and_si512(adj, _mm512_set1_epi64(0x000FFFFFFFFFFFFFLL)),
      _mm512_set1_epi64(0x3FE6A09E667F3BCDLL)));

  const __m512d one = _mm512_set1_pd(1.0);
  const __m512d s = _mm512_div_pd(_mm512_sub_pd(m, one), _mm512_add_pd(m, one));
  const __m512d w = _mm512_mul_pd(s, s);
  const __m512d w2 = _mm512_mul_pd(w, w);
  const __m512d w4 = _mm512_mul_pd(w2, w2);

  const __m512d q01 = _mm512_fmadd_pd(_mm512_set1_pd(XC_LOG_P1), w,
                                      _mm512_set1_pd(XC_LOG_P0));
  const __m512d q23 = _mm512_fmadd_pd(_mm512_set1_pd(XC_LOG_P3), w,
                                      _mm512_set1_pd(XC_LOG_P2));
  const __m512d q45 = _mm512_fmadd_pd(_mm512_set1_pd(XC_LOG_P5), w,
                                      _mm512_set1_pd(XC_LOG_P4));
  const __m512d q456 = _mm512_fmadd_pd(_mm512_set1_pd(XC_LOG_P6), w2, q45);
  const __m512d poly =
      _mm512_fmadd_pd(w4, q456, _mm512_fmadd_pd(w2, q23, q01));

  const __m512d s2 = _mm512_add_pd(s, s);
  const __m512d lo = _mm512_fmadd_pd(
      e_d, _mm512_set1_pd(XC_LN2_LO),
      _mm512_fmadd_pd(_mm512_mul_pd(s2, w), poly, s2));
  return _mm512_fmadd_pd(e_d, _mm512_set1_pd(XC_LN2_HI), lo);
}
#endif

// High-precision x^(-4/5) for x >= 1.0 (x = 2^(5*q+r) * m, m in [1, 2)):
// deg-6 Chebyshev + 1 Dekker-compensated Halley step on m^(-1/5) -> <= 2 ULP vs 1/pow(x, 0.8).
static inline __m512d xc_pow_m08_ge1_avx512(const __m512d x) {
  const __m512i bits = _mm512_castpd_si512(x);
  const __m512i e =
      _mm512_sub_epi64(_mm512_srli_epi64(bits, 52), _mm512_set1_epi64(1023));
  const __m512i m_bits = _mm512_or_si512(
      _mm512_and_si512(bits, _mm512_set1_epi64(0x000FFFFFFFFFFFFFLL)),
      _mm512_set1_epi64(0x3FF0000000000000LL));
  const __m512d m = _mm512_castsi512_pd(m_bits);

  const __m512d m2 = _mm512_mul_pd(m, m);
  const __m512d m4 = _mm512_mul_pd(m2, m2);
  const __m512d p01 = _mm512_fmadd_pd(_mm512_set1_pd(XC_M15_P1), m,
                                      _mm512_set1_pd(XC_M15_P0));
  const __m512d p23 = _mm512_fmadd_pd(_mm512_set1_pd(XC_M15_P3), m,
                                      _mm512_set1_pd(XC_M15_P2));
  const __m512d p45 = _mm512_fmadd_pd(_mm512_set1_pd(XC_M15_P5), m,
                                      _mm512_set1_pd(XC_M15_P4));
  const __m512d p456 = _mm512_fmadd_pd(_mm512_set1_pd(XC_M15_P6), m2, p45);
  const __m512d y = _mm512_fmadd_pd(m4, p456, _mm512_fmadd_pd(m2, p23, p01));

  // Error-free r = m * y^5 - 1 via Dekker TwoProd + Sterbenz subtraction
  const __m512d y2_hi = _mm512_mul_pd(y, y);
  const __m512d y2_lo = _mm512_fmsub_pd(y, y, y2_hi);
  const __m512d y4_hi = _mm512_mul_pd(y2_hi, y2_hi);
  const __m512d y4_lo = _mm512_fmadd_pd(_mm512_add_pd(y2_hi, y2_hi), y2_lo,
                                        _mm512_fmsub_pd(y2_hi, y2_hi, y4_hi));
  const __m512d my_hi = _mm512_mul_pd(m, y);
  const __m512d my_lo = _mm512_fmsub_pd(m, y, my_hi);
  const __m512d ph = _mm512_mul_pd(y4_hi, my_hi);
  const __m512d pl = _mm512_fmadd_pd(
      y4_hi, my_lo,
      _mm512_fmadd_pd(y4_lo, my_hi, _mm512_fmsub_pd(y4_hi, my_hi, ph)));
  const __m512d res = _mm512_add_pd(_mm512_sub_pd(ph, _mm512_set1_pd(1.0)), pl);

  // Halley update: delta = -y * res / (3*res + 5), FastTwoSum(y, delta)
  const __m512d den =
      _mm512_fmadd_pd(_mm512_set1_pd(3.0), res, _mm512_set1_pd(5.0));
  const __m512d delta =
      _mm512_mul_pd(_mm512_sub_pd(_mm512_setzero_pd(), y),
                    _mm512_div_pd(res, den));
  const __m512d y1 = _mm512_add_pd(y, delta);
  const __m512d y1_lo = _mm512_add_pd(_mm512_sub_pd(y, y1), delta);

  // (y1 + y1_lo)^4 = m^(-4/5) in hi+lo
  const __m512d z_hi = _mm512_mul_pd(y1, y1);
  const __m512d z_lo = _mm512_fmadd_pd(_mm512_add_pd(y1, y1), y1_lo,
                                       _mm512_fmsub_pd(y1, y1, z_hi));
  const __m512d u_hi = _mm512_mul_pd(z_hi, z_hi);
  const __m512d u_lo = _mm512_fmadd_pd(_mm512_add_pd(z_hi, z_hi), z_lo,
                                       _mm512_fmsub_pd(z_hi, z_hi, u_hi));

  // e = 5*q + r (exact for 0 <= e <= 2047)
  const __m512i q = _mm512_srli_epi64(
      _mm512_mullo_epi32(e, _mm512_set1_epi64(13108)), 16);
  const __m512i q4 = _mm512_slli_epi64(q, 2);
  const __m512i r = _mm512_sub_epi64(e, _mm512_add_epi64(q4, q));
  const __m512d sr_hi = _mm512_permutexvar_pd(
      r, _mm512_setr_pd(1.0, XC_P5_R1_HI, XC_P5_R2_HI, XC_P5_R3_HI, XC_P5_R4_HI,
                        1.0, 1.0, 1.0));
  const __m512d sr_lo = _mm512_permutexvar_pd(
      r, _mm512_setr_pd(0.0, XC_P5_R1_LO, XC_P5_R2_LO, XC_P5_R3_LO, XC_P5_R4_LO,
                        0.0, 0.0, 0.0));
  const __m512d s_hi = _mm512_mul_pd(u_hi, sr_hi);
  const __m512d e_d = _mm512_sub_pd(
      _mm512_castsi512_pd(
          _mm512_or_si512(e, _mm512_set1_epi64(0x4330000000000000LL))),
      _mm512_set1_pd(4503599627370496.0));
  const __m512d s_lo = _mm512_fnmadd_pd(
      _mm512_mul_pd(e_d, _mm512_set1_pd(XC_P5_EPS_LN2)), s_hi,
      _mm512_fmadd_pd(
          u_hi, sr_lo,
          _mm512_fmadd_pd(u_lo, sr_hi, _mm512_fmsub_pd(u_hi, sr_hi, s_hi))));
  const __m512d pow2 = _mm512_castsi512_pd(
      _mm512_slli_epi64(_mm512_sub_epi64(_mm512_set1_epi64(1023), q4), 52));
  return _mm512_mul_pd(_mm512_add_pd(s_hi, s_lo), pow2);
}

#elif defined(__AVX2__) && defined(__FMA__)

#if defined(CP2K_LIBXC_FAST_V700)
static inline __m256d xc_cbrt_pos_avx2(const __m256d x) {
  const __m256i bits = _mm256_castpd_si256(x);
  const __m256i eu = _mm256_srli_epi64(bits, 52);

  const __m256i m_bits = _mm256_or_si256(
      _mm256_and_si256(bits, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
      _mm256_set1_epi64x(0x3FF0000000000000LL));
  const __m256d m = _mm256_castsi256_pd(m_bits);

  const __m256d m2 = _mm256_mul_pd(m, m);
  const __m256d m4 = _mm256_mul_pd(m2, m2);
  const __m256d p01 = _mm256_fmadd_pd(_mm256_set1_pd(XC_CBRT_P1), m,
                                      _mm256_set1_pd(XC_CBRT_P0));
  const __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(XC_CBRT_P3), m,
                                      _mm256_set1_pd(XC_CBRT_P2));
  const __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(XC_CBRT_P5), m,
                                      _mm256_set1_pd(XC_CBRT_P4));
  const __m256d y = _mm256_fmadd_pd(m4, p45, _mm256_fmadd_pd(m2, p23, p01));

  const __m256d y2 = _mm256_mul_pd(y, y);
  const __m256d y2_lo = _mm256_fmsub_pd(y, y, y2);
  const __m256d y3 = _mm256_mul_pd(y2, y);
  const __m256d res_m = _mm256_fmadd_pd(y, y2_lo, _mm256_fmsub_pd(y2, y, m));
  const __m256d den = _mm256_fmadd_pd(_mm256_set1_pd(2.0), y3, m);
  const __m256d corr = _mm256_mul_pd(y, _mm256_div_pd(res_m, den));

  const __m256i q = _mm256_srli_epi64(
      _mm256_mullo_epi32(eu, _mm256_set1_epi64x(21846)), 16);
  const __m256i q3 = _mm256_add_epi64(_mm256_slli_epi64(q, 1), q);
  const __m256i r = _mm256_sub_epi64(eu, q3);
  const __m256d m_r1 =
      _mm256_castsi256_pd(_mm256_cmpeq_epi64(r, _mm256_set1_epi64x(1)));
  const __m256d m_r2 =
      _mm256_castsi256_pd(_mm256_cmpeq_epi64(r, _mm256_set1_epi64x(2)));
  __m256d scale_r =
      _mm256_blendv_pd(_mm256_set1_pd(1.0), _mm256_set1_pd(XC_CBRT2_HI), m_r1);
  scale_r = _mm256_blendv_pd(scale_r, _mm256_set1_pd(XC_CBRT4_HI), m_r2);
  __m256d scale_r_lo = _mm256_blendv_pd(_mm256_setzero_pd(),
                                        _mm256_set1_pd(XC_CBRT2_LO), m_r1);
  scale_r_lo = _mm256_blendv_pd(scale_r_lo, _mm256_set1_pd(XC_CBRT4_LO), m_r2);
  const __m256d pow2q = _mm256_castsi256_pd(
      _mm256_slli_epi64(_mm256_add_epi64(q, _mm256_set1_epi64x(682)), 52));
  const __m256d p_hi = _mm256_mul_pd(y, scale_r);
  const __m256d p_lo = _mm256_fmsub_pd(y, scale_r, p_hi);
  const __m256d scaled = _mm256_add_pd(
      p_hi,
      _mm256_fmadd_pd(y, scale_r_lo, _mm256_fnmadd_pd(corr, scale_r, p_lo)));
  return _mm256_mul_pd(scaled, pow2q);
}

static inline __m256d xc_log_pos_avx2(const __m256d u) {
  const __m256i bits = _mm256_castpd_si256(u);
  const __m256i adj =
      _mm256_add_epi64(bits, _mm256_set1_epi64x(0x00095F619980C433LL));
  const __m256i e_adj = _mm256_srli_epi64(adj, 52);
  const __m256d e_d = _mm256_sub_pd(
      _mm256_castsi256_pd(
          _mm256_or_si256(e_adj, _mm256_set1_epi64x(0x4330000000000000LL))),
      _mm256_set1_pd(4503599627371519.0));
  const __m256d m = _mm256_castsi256_pd(_mm256_add_epi64(
      _mm256_and_si256(adj, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
      _mm256_set1_epi64x(0x3FE6A09E667F3BCDLL)));

  const __m256d one = _mm256_set1_pd(1.0);
  const __m256d s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
  const __m256d w = _mm256_mul_pd(s, s);
  const __m256d w2 = _mm256_mul_pd(w, w);
  const __m256d w4 = _mm256_mul_pd(w2, w2);

  const __m256d q01 = _mm256_fmadd_pd(_mm256_set1_pd(XC_LOG_P1), w,
                                      _mm256_set1_pd(XC_LOG_P0));
  const __m256d q23 = _mm256_fmadd_pd(_mm256_set1_pd(XC_LOG_P3), w,
                                      _mm256_set1_pd(XC_LOG_P2));
  const __m256d q45 = _mm256_fmadd_pd(_mm256_set1_pd(XC_LOG_P5), w,
                                      _mm256_set1_pd(XC_LOG_P4));
  const __m256d q456 = _mm256_fmadd_pd(_mm256_set1_pd(XC_LOG_P6), w2, q45);
  const __m256d poly =
      _mm256_fmadd_pd(w4, q456, _mm256_fmadd_pd(w2, q23, q01));

  const __m256d s2 = _mm256_add_pd(s, s);
  const __m256d lo = _mm256_fmadd_pd(
      e_d, _mm256_set1_pd(XC_LN2_LO),
      _mm256_fmadd_pd(_mm256_mul_pd(s2, w), poly, s2));
  return _mm256_fmadd_pd(e_d, _mm256_set1_pd(XC_LN2_HI), lo);
}
#endif

static inline __m256d xc_pow_m08_ge1_avx2(const __m256d x) {
  const __m256i bits = _mm256_castpd_si256(x);
  const __m256i e =
      _mm256_sub_epi64(_mm256_srli_epi64(bits, 52), _mm256_set1_epi64x(1023));
  const __m256i m_bits = _mm256_or_si256(
      _mm256_and_si256(bits, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
      _mm256_set1_epi64x(0x3FF0000000000000LL));
  const __m256d m = _mm256_castsi256_pd(m_bits);

  const __m256d m2 = _mm256_mul_pd(m, m);
  const __m256d m4 = _mm256_mul_pd(m2, m2);
  const __m256d p01 = _mm256_fmadd_pd(_mm256_set1_pd(XC_M15_P1), m,
                                      _mm256_set1_pd(XC_M15_P0));
  const __m256d p23 = _mm256_fmadd_pd(_mm256_set1_pd(XC_M15_P3), m,
                                      _mm256_set1_pd(XC_M15_P2));
  const __m256d p45 = _mm256_fmadd_pd(_mm256_set1_pd(XC_M15_P5), m,
                                      _mm256_set1_pd(XC_M15_P4));
  const __m256d p456 = _mm256_fmadd_pd(_mm256_set1_pd(XC_M15_P6), m2, p45);
  const __m256d y = _mm256_fmadd_pd(m4, p456, _mm256_fmadd_pd(m2, p23, p01));

  const __m256d y2_hi = _mm256_mul_pd(y, y);
  const __m256d y2_lo = _mm256_fmsub_pd(y, y, y2_hi);
  const __m256d y4_hi = _mm256_mul_pd(y2_hi, y2_hi);
  const __m256d y4_lo = _mm256_fmadd_pd(_mm256_add_pd(y2_hi, y2_hi), y2_lo,
                                        _mm256_fmsub_pd(y2_hi, y2_hi, y4_hi));
  const __m256d my_hi = _mm256_mul_pd(m, y);
  const __m256d my_lo = _mm256_fmsub_pd(m, y, my_hi);
  const __m256d ph = _mm256_mul_pd(y4_hi, my_hi);
  const __m256d pl = _mm256_fmadd_pd(
      y4_hi, my_lo,
      _mm256_fmadd_pd(y4_lo, my_hi, _mm256_fmsub_pd(y4_hi, my_hi, ph)));
  const __m256d res = _mm256_add_pd(_mm256_sub_pd(ph, _mm256_set1_pd(1.0)), pl);

  const __m256d den =
      _mm256_fmadd_pd(_mm256_set1_pd(3.0), res, _mm256_set1_pd(5.0));
  const __m256d delta =
      _mm256_mul_pd(_mm256_sub_pd(_mm256_setzero_pd(), y),
                    _mm256_div_pd(res, den));
  const __m256d y1 = _mm256_add_pd(y, delta);
  const __m256d y1_lo = _mm256_add_pd(_mm256_sub_pd(y, y1), delta);

  const __m256d z_hi = _mm256_mul_pd(y1, y1);
  const __m256d z_lo = _mm256_fmadd_pd(_mm256_add_pd(y1, y1), y1_lo,
                                       _mm256_fmsub_pd(y1, y1, z_hi));
  const __m256d u_hi = _mm256_mul_pd(z_hi, z_hi);
  const __m256d u_lo = _mm256_fmadd_pd(_mm256_add_pd(z_hi, z_hi), z_lo,
                                       _mm256_fmsub_pd(z_hi, z_hi, u_hi));

  const __m256i q = _mm256_srli_epi64(
      _mm256_mullo_epi32(e, _mm256_set1_epi64x(13108)), 16);
  const __m256i q4 = _mm256_slli_epi64(q, 2);
  const __m256i r = _mm256_sub_epi64(e, _mm256_add_epi64(q4, q));

  const __m256d m_r1 =
      _mm256_castsi256_pd(_mm256_cmpeq_epi64(r, _mm256_set1_epi64x(1)));
  const __m256d m_r2 =
      _mm256_castsi256_pd(_mm256_cmpeq_epi64(r, _mm256_set1_epi64x(2)));
  const __m256d m_r3 =
      _mm256_castsi256_pd(_mm256_cmpeq_epi64(r, _mm256_set1_epi64x(3)));
  const __m256d m_r4 =
      _mm256_castsi256_pd(_mm256_cmpeq_epi64(r, _mm256_set1_epi64x(4)));
  __m256d sr_hi =
      _mm256_blendv_pd(_mm256_set1_pd(1.0), _mm256_set1_pd(XC_P5_R1_HI), m_r1);
  sr_hi = _mm256_blendv_pd(sr_hi, _mm256_set1_pd(XC_P5_R2_HI), m_r2);
  sr_hi = _mm256_blendv_pd(sr_hi, _mm256_set1_pd(XC_P5_R3_HI), m_r3);
  sr_hi = _mm256_blendv_pd(sr_hi, _mm256_set1_pd(XC_P5_R4_HI), m_r4);
  __m256d sr_lo =
      _mm256_blendv_pd(_mm256_setzero_pd(), _mm256_set1_pd(XC_P5_R1_LO), m_r1);
  sr_lo = _mm256_blendv_pd(sr_lo, _mm256_set1_pd(XC_P5_R2_LO), m_r2);
  sr_lo = _mm256_blendv_pd(sr_lo, _mm256_set1_pd(XC_P5_R3_LO), m_r3);
  sr_lo = _mm256_blendv_pd(sr_lo, _mm256_set1_pd(XC_P5_R4_LO), m_r4);

  const __m256d s_hi = _mm256_mul_pd(u_hi, sr_hi);
  const __m256d e_d = _mm256_sub_pd(
      _mm256_castsi256_pd(
          _mm256_or_si256(e, _mm256_set1_epi64x(0x4330000000000000LL))),
      _mm256_set1_pd(4503599627370496.0));
  const __m256d s_lo = _mm256_fnmadd_pd(
      _mm256_mul_pd(e_d, _mm256_set1_pd(XC_P5_EPS_LN2)), s_hi,
      _mm256_fmadd_pd(
          u_hi, sr_lo,
          _mm256_fmadd_pd(u_lo, sr_hi, _mm256_fmsub_pd(u_hi, sr_hi, s_hi))));
  const __m256d pow2 = _mm256_castsi256_pd(
      _mm256_slli_epi64(_mm256_sub_epi64(_mm256_set1_epi64x(1023), q4), 52));
  return _mm256_mul_pd(_mm256_add_pd(s_hi, s_lo), pow2);
}

#else

static inline double xc_pow_m08_ge1_scalar(const double x) {
  return 1.0 / pow(x, 0.8);
}

#endif

void cp2k_libxc_test_pow_m08(const size_t n, const double *x, double *out) {
  size_t i = 0;
#if defined(__AVX512F__)
  for (; i + 8 <= n; i += 8) {
    _mm512_storeu_pd(out + i, xc_pow_m08_ge1_avx512(_mm512_loadu_pd(x + i)));
  }
  for (; i < n; i++) {
    double buf[8] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    double res[8];
    buf[0] = x[i];
    _mm512_storeu_pd(res, xc_pow_m08_ge1_avx512(_mm512_loadu_pd(buf)));
    out[i] = res[0];
  }
#elif defined(__AVX2__) && defined(__FMA__)
  for (; i + 4 <= n; i += 4) {
    _mm256_storeu_pd(out + i, xc_pow_m08_ge1_avx2(_mm256_loadu_pd(x + i)));
  }
  for (; i < n; i++) {
    double buf[4] = {1.0, 1.0, 1.0, 1.0};
    double res[4];
    buf[0] = x[i];
    _mm256_storeu_pd(res, xc_pow_m08_ge1_avx2(_mm256_loadu_pd(buf)));
    out[i] = res[0];
  }
#else
  for (; i < n; i++) {
    out[i] = xc_pow_m08_ge1_scalar(x[i]);
  }
#endif
}

/*******************************************************************************
 * \brief XC_LDA_C_PW (id=12) UKS exc+vxc hybrid SIMD kernel (LibXC 7.0.0).
 ******************************************************************************/
void cp2k_libxc_lda_c_pw_pol_exc_vxc(const void *func_ptr, const size_t np,
                                     const double *rho, double *zk,
                                     double *vrho) {
#if defined(CP2K_LIBXC_FAST_V700)
  const xc_func_type *func = (const xc_func_type *)func_ptr;
  size_t i = 0;

  // Exact constants from LibXC 7.0.0 maple2c/lda_exc/lda_c_pw.c
  const double c_t3 = XC7_M_CBRT3;
  const double c_t6 = cbrt(1.0 / XC7_PI);
  const double c_t8 = XC7_M_CBRT4 * XC7_M_CBRT4;
  const double c_t9 = c_t6 * c_t8;
  const double c_t20 = c_t3 * c_t6;
  const double c_t20_t8 = c_t20 * c_t8;
  const double c_t73 = 1.0 / (2.0 * XC7_M_CBRT2 - 2.0);
  const double c_t134 = 1.0 / 1.709921;

  const double a0 = 0.031091, a1 = 0.015545, a2 = 0.016887;
  const double al0 = 0.21370, al1 = 0.20548, al2 = 0.11125;
  const double b10 = 7.5957, b11 = 14.1189, b12 = 10.357;
  const double b20 = 3.5876, b21 = 6.1977, b22 = 3.6231;
  const double b30 = 1.6382, b31 = 3.3662, b32 = 0.88026;
  const double b40 = 0.49294, b41 = 0.62517, b42 = 0.49671;

#if defined(__AVX512F__)
  const __m512i idx_lo = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
  const __m512i idx_hi = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
  const __m512i idx_i0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
  const __m512i idx_i1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);

  const __m512d v_one = _mm512_set1_pd(1.0);
  const __m512d v_two = _mm512_set1_pd(2.0);
  const __m512d v_four = _mm512_set1_pd(4.0);
  const __m512d v_05 = _mm512_set1_pd(0.5);
  const __m512d v_025 = _mm512_set1_pd(0.25);
  const __m512d v_0125 = _mm512_set1_pd(0.125);
  const __m512d v_00625 = _mm512_set1_pd(0.0625);
  const __m512d v_inv6 = _mm512_set1_pd(1.0 / 6.0);
  const __m512d v_inv12 = _mm512_set1_pd(1.0 / 12.0);
  const __m512d v_2_3 = _mm512_set1_pd(2.0 / 3.0);
  const __m512d v_4_3 = _mm512_set1_pd(4.0 / 3.0);
  const __m512d v_thr = _mm512_set1_pd(1e-15);
  const __m512d v_rsum_min = _mm512_set1_pd(1e-6);
  const __m512d v_rmax = _mm512_set1_pd(1e50);
  const __m512d v_smin = _mm512_set1_pd(1e-2);

  for (; i + 8 <= np; i += 8) {
    const __m512d r_in0 = _mm512_loadu_pd(rho + 2 * i);
    const __m512d r_in1 = _mm512_loadu_pd(rho + 2 * i + 8);
    const __m512d ra_raw = _mm512_permutex2var_pd(r_in0, idx_lo, r_in1);
    const __m512d rb_raw = _mm512_permutex2var_pd(r_in0, idx_hi, r_in1);

    // Pre-SIMD eligibility mask (Quiet Ordered -> zero FE_INVALID on NaN/Inf).
    // Also require rsum > 1e-6 so log(1 + 0.5/(a*t40)) avoids low-density
    // cancellation amplification across compilers/libm implementations.
    const __mmask8 m_fin =
        _mm512_cmp_pd_mask(ra_raw, v_thr, _CMP_GT_OQ) &
        _mm512_cmp_pd_mask(ra_raw, v_rmax, _CMP_LT_OQ) &
        _mm512_cmp_pd_mask(rb_raw, v_thr, _CMP_GT_OQ) &
        _mm512_cmp_pd_mask(rb_raw, v_rmax, _CMP_LT_OQ);
    const __m512d ra_0 = _mm512_mask_mov_pd(v_one, m_fin, ra_raw);
    const __m512d rb_0 = _mm512_mask_mov_pd(v_one, m_fin, rb_raw);
    const __m512d rsum_0 = _mm512_add_pd(ra_0, rb_0);
    const __mmask8 m_fast =
        m_fin &
        _mm512_cmp_pd_mask(rsum_0, v_rsum_min, _CMP_GT_OQ) &
        _mm512_cmp_pd_mask(_mm512_min_pd(ra_0, rb_0),
                           _mm512_mul_pd(v_smin, rsum_0), _CMP_GT_OQ);
    if (__builtin_expect(m_fast == 0, 0)) {
      xc_lda_exc_vxc(func, 8, rho + 2 * i, zk + i, vrho + 2 * i);
      continue;
    }

    const __m512d ra = _mm512_mask_mov_pd(v_one, m_fast, ra_0);
    const __m512d rb = _mm512_mask_mov_pd(v_one, m_fast, rb_0);
    const __m512d t10 = _mm512_add_pd(ra, rb);
    const __m512d t11 = xc_cbrt_pos_avx512(t10);
    const __m512d t12 = _mm512_div_pd(v_one, t11);
    const __m512d t13 = _mm512_mul_pd(_mm512_set1_pd(c_t9), t12);
    const __m512d t22 = _mm512_mul_pd(_mm512_set1_pd(c_t20_t8), t12);
    const __m512d t23 = _mm512_sqrt_pd(t22);
    const __m512d t31 = _mm512_mul_pd(t22, t23);
    const __m512d t35 = _mm512_mul_pd(v_025, t22);
    const __m512d t38 = _mm512_mul_pd(t35, t35); // pp[0..2] == 1 -> t35^2

    const __m512d t13_q = _mm512_mul_pd(v_025, t13);
    const __m512d t23_h = _mm512_mul_pd(v_05, t23);
    const __m512d t31_e = _mm512_mul_pd(v_0125, t31);

    // Channel 0 (paramagnetic)
    const __m512d t16 =
        _mm512_fmadd_pd(_mm512_set1_pd(al0 * c_t3), t13_q, v_one);
    const __m512d t39 = _mm512_mul_pd(_mm512_set1_pd(b40), t38);
    const __m512d t40 = _mm512_fmadd_pd(
        _mm512_set1_pd(b10), t23_h,
        _mm512_fmadd_pd(_mm512_set1_pd(b20 * c_t3), t13_q,
                        _mm512_fmadd_pd(_mm512_set1_pd(b30), t31_e, t39)));
    const __m512d t44 =
        _mm512_add_pd(v_one, _mm512_div_pd(_mm512_set1_pd(0.5 / a0), t40));
    const __m512d t45 = xc_log_pos_avx512(t44);
    const __m512d t46 = _mm512_mul_pd(_mm512_set1_pd(a0), _mm512_mul_pd(t16, t45));
    const __m512d t47 = _mm512_add_pd(t46, t46);

    // Channel 1 (ferromagnetic)
    const __m512d t80 =
        _mm512_fmadd_pd(_mm512_set1_pd(al1 * c_t3), t13_q, v_one);
    const __m512d t97 = _mm512_mul_pd(_mm512_set1_pd(b41), t38);
    const __m512d t98 = _mm512_fmadd_pd(
        _mm512_set1_pd(b11), t23_h,
        _mm512_fmadd_pd(_mm512_set1_pd(b21 * c_t3), t13_q,
                        _mm512_fmadd_pd(_mm512_set1_pd(b31), t31_e, t97)));
    const __m512d t102 =
        _mm512_add_pd(v_one, _mm512_div_pd(_mm512_set1_pd(0.5 / a1), t98));
    const __m512d t103 = xc_log_pos_avx512(t102);

    // Channel 2 (spin stiffness)
    const __m512d t110 =
        _mm512_fmadd_pd(_mm512_set1_pd(al2 * c_t3), t13_q, v_one);
    const __m512d t127 = _mm512_mul_pd(_mm512_set1_pd(b42), t38);
    const __m512d t128 = _mm512_fmadd_pd(
        _mm512_set1_pd(b12), t23_h,
        _mm512_fmadd_pd(_mm512_set1_pd(b22 * c_t3), t13_q,
                        _mm512_fmadd_pd(_mm512_set1_pd(b32), t31_e, t127)));
    const __m512d t132 =
        _mm512_add_pd(v_one, _mm512_div_pd(_mm512_set1_pd(0.5 / a2), t128));
    const __m512d t133 = xc_log_pos_avx512(t132);
    const __m512d t135 = _mm512_mul_pd(t133, _mm512_set1_pd(c_t134));

    // Spin interpolation f(zeta) (m_fast guarantees 1+-zeta > 0.02 >> zeta_thr)
    const __m512d t48 = _mm512_sub_pd(ra, rb);
    const __m512d t49 = _mm512_mul_pd(t48, t48);
    const __m512d t50 = _mm512_mul_pd(t49, t49);
    const __m512d t51 = _mm512_mul_pd(t10, t10);
    const __m512d t52 = _mm512_mul_pd(t51, t51);
    const __m512d t53 = _mm512_div_pd(v_one, t52);
    const __m512d t54 = _mm512_mul_pd(t50, t53);
    const __m512d t55 = _mm512_div_pd(v_one, t10);
    const __m512d t56 = _mm512_mul_pd(t48, t55);
    const __m512d t57 = _mm512_add_pd(v_one, t56);
    const __m512d t64 = _mm512_sub_pd(v_one, t56);
    const __m512d t61 = xc_cbrt_pos_avx512(t57);
    const __m512d t66 = xc_cbrt_pos_avx512(t64);
    const __m512d t69 = _mm512_sub_pd(
        _mm512_fmadd_pd(t61, t57, _mm512_mul_pd(t66, t64)), v_two);
    const __m512d t74 = _mm512_mul_pd(t69, _mm512_set1_pd(c_t73));

    const __m512d t138 = _mm512_add_pd(
        _mm512_fnmadd_pd(
            _mm512_set1_pd(2.0 * a1), _mm512_mul_pd(t80, t103),
            _mm512_fnmadd_pd(_mm512_set1_pd(2.0 * a2), _mm512_mul_pd(t110, t135),
                             t47)),
        _mm512_setzero_pd());
    const __m512d t139 = _mm512_mul_pd(t74, t138);
    const __m512d t140 = _mm512_mul_pd(t54, t139);
    const __m512d t143 = _mm512_mul_pd(t110, t135);
    const __m512d t145 =
        _mm512_mul_pd(_mm512_set1_pd(2.0 * a2), _mm512_mul_pd(t74, t143));
    const __m512d tzk0 = _mm512_add_pd(_mm512_sub_pd(t140, t47), t145);

    // Derivatives (maple2c/lda_exc/lda_c_pw.c:1241-1324)
    const __m512d t149 = _mm512_mul_pd(t12, t55);
    const __m512d t160 = _mm512_mul_pd(_mm512_set1_pd(c_t9), t149);
    const __m512d t157 = _mm512_div_pd(v_one, t23);
    const __m512d t160_12 = _mm512_mul_pd(v_inv12, t160);
    const __m512d t160_0625 = _mm512_mul_pd(v_00625, t160);
    const __m512d t55_2_3 = _mm512_mul_pd(v_2_3, t55);

    const __m512d t153 =
        _mm512_mul_pd(_mm512_set1_pd(a0 * al0 * c_t3),
                      _mm512_mul_pd(t160, _mm512_mul_pd(t45, v_inv6)));
    const __m512d t173 = _mm512_sub_pd(
        _mm512_setzero_pd(),
        _mm512_fmadd_pd(
            _mm512_set1_pd(b10 * c_t3), _mm512_mul_pd(t157, t160_12),
            _mm512_fmadd_pd(
                _mm512_set1_pd(b20 * c_t3), t160_12,
                _mm512_fmadd_pd(_mm512_set1_pd(b30 * c_t3),
                                _mm512_mul_pd(t23, t160_0625),
                                _mm512_mul_pd(t39, t55_2_3)))));
    const __m512d t176 =
        _mm512_mul_pd(_mm512_div_pd(t16, _mm512_mul_pd(t40, t40)),
                      _mm512_div_pd(t173, t44));

    const __m512d t222 = _mm512_sub_pd(
        _mm512_setzero_pd(),
        _mm512_fmadd_pd(
            _mm512_set1_pd(b11 * c_t3), _mm512_mul_pd(t157, t160_12),
            _mm512_fmadd_pd(
                _mm512_set1_pd(b21 * c_t3), t160_12,
                _mm512_fmadd_pd(_mm512_set1_pd(b31 * c_t3),
                                _mm512_mul_pd(t23, t160_0625),
                                _mm512_mul_pd(t97, t55_2_3)))));
    const __m512d t208_224 =
        _mm512_mul_pd(_mm512_div_pd(t80, _mm512_mul_pd(t98, t98)),
                      _mm512_div_pd(t222, t102));

    const __m512d t248 = _mm512_sub_pd(
        _mm512_setzero_pd(),
        _mm512_fmadd_pd(
            _mm512_set1_pd(b12 * c_t3), _mm512_mul_pd(t157, t160_12),
            _mm512_fmadd_pd(
                _mm512_set1_pd(b22 * c_t3), t160_12,
                _mm512_fmadd_pd(_mm512_set1_pd(b32 * c_t3),
                                _mm512_mul_pd(t23, t160_0625),
                                _mm512_mul_pd(t127, t55_2_3)))));
    const __m512d t233 = _mm512_div_pd(v_one, _mm512_mul_pd(t128, t128));
    const __m512d t268 = _mm512_div_pd(_mm512_set1_pd(c_t134), t132);
    const __m512d t269 = _mm512_mul_pd(_mm512_mul_pd(t233, t248), t268);
    const __m512d t234_251 = _mm512_mul_pd(t110, t269);

    const __m512d t253_1 = _mm512_fmadd_pd(
        _mm512_set1_pd(a1 * al1 * c_t3),
        _mm512_mul_pd(t160, _mm512_mul_pd(t103, v_inv6)),
        _mm512_sub_pd(t208_224, _mm512_add_pd(t153, t176)));
    const __m512d t265_base = _mm512_mul_pd(
        _mm512_set1_pd(a2 * al2 * c_t3),
        _mm512_mul_pd(t160, _mm512_mul_pd(t135, v_inv6)));
    const __m512d t253 =
        _mm512_add_pd(_mm512_add_pd(t253_1, t265_base), t234_251);
    const __m512d t255 = _mm512_mul_pd(t54, _mm512_mul_pd(t74, t253));
    const __m512d t265 = _mm512_mul_pd(t74, t265_base);
    const __m512d t270 = _mm512_mul_pd(t74, t234_251);

    const __m512d t180 = _mm512_mul_pd(
        v_four, _mm512_mul_pd(_mm512_mul_pd(_mm512_mul_pd(t49, t48), t53), t139));
    const __m512d t185 = _mm512_mul_pd(
        v_four, _mm512_mul_pd(_mm512_mul_pd(t54, t55), t139));

    const __m512d t187 = _mm512_mul_pd(t48, _mm512_mul_pd(t55, t55));
    const __m512d t188 = _mm512_sub_pd(t55, t187);
    const __m512d t273 = _mm512_sub_pd(_mm512_sub_pd(_mm512_setzero_pd(), t55),
                                       t187);
    const __m512d df_dz =
        _mm512_mul_pd(_mm512_mul_pd(v_4_3, _mm512_sub_pd(t61, t66)),
                      _mm512_set1_pd(c_t73));
    const __m512d t197 = _mm512_mul_pd(df_dz, t188);
    const __m512d t282 = _mm512_mul_pd(df_dz, t273);

    const __m512d t199 = _mm512_mul_pd(t54, _mm512_mul_pd(t197, t138));
    const __m512d t258 =
        _mm512_mul_pd(_mm512_set1_pd(2.0 * a2), _mm512_mul_pd(t197, t143));
    const __m512d t284 = _mm512_mul_pd(t54, _mm512_mul_pd(t282, t138));
    const __m512d t287 =
        _mm512_mul_pd(_mm512_set1_pd(2.0 * a2), _mm512_mul_pd(t282, t143));

    const __m512d common = _mm512_sub_pd(
        _mm512_add_pd(_mm512_sub_pd(_mm512_add_pd(t153, t176), t185), t255),
        _mm512_add_pd(t265, t270));
    const __m512d tvrho0 = _mm512_fmadd_pd(
        t10, _mm512_add_pd(_mm512_add_pd(common, t180), _mm512_add_pd(t199, t258)),
        tzk0);
    const __m512d tvrho1 = _mm512_fmadd_pd(
        t10, _mm512_add_pd(_mm512_sub_pd(common, t180), _mm512_add_pd(t284, t287)),
        tzk0);

    _mm512_storeu_pd(zk + i, tzk0);
    _mm512_storeu_pd(vrho + 2 * i,
                     _mm512_permutex2var_pd(tvrho0, idx_i0, tvrho1));
    _mm512_storeu_pd(vrho + 2 * i + 8,
                     _mm512_permutex2var_pd(tvrho0, idx_i1, tvrho1));

    if (__builtin_expect(m_fast != 0xFF, 0)) {
      unsigned bad = (unsigned)(~m_fast) & 0xFFU;
      for (size_t l = 0; l < 8; l++) {
        if ((bad >> l) & 1U) {
          xc_lda_exc_vxc(func, 1, rho + 2 * (i + l), zk + i + l,
                         vrho + 2 * (i + l));
        }
      }
    }
  }
#elif defined(__AVX2__) && defined(__FMA__)
  const __m256d v_one = _mm256_set1_pd(1.0);
  const __m256d v_two = _mm256_set1_pd(2.0);
  const __m256d v_four = _mm256_set1_pd(4.0);
  const __m256d v_05 = _mm256_set1_pd(0.5);
  const __m256d v_025 = _mm256_set1_pd(0.25);
  const __m256d v_0125 = _mm256_set1_pd(0.125);
  const __m256d v_00625 = _mm256_set1_pd(0.0625);
  const __m256d v_inv6 = _mm256_set1_pd(1.0 / 6.0);
  const __m256d v_inv12 = _mm256_set1_pd(1.0 / 12.0);
  const __m256d v_2_3 = _mm256_set1_pd(2.0 / 3.0);
  const __m256d v_4_3 = _mm256_set1_pd(4.0 / 3.0);
  const __m256d v_thr = _mm256_set1_pd(1e-15);
  const __m256d v_rsum_min = _mm256_set1_pd(1e-6);
  const __m256d v_rmax = _mm256_set1_pd(1e50);
  const __m256d v_smin = _mm256_set1_pd(1e-2);

  for (; i + 4 <= np; i += 4) {
    const __m256d p0 = _mm256_loadu_pd(rho + 2 * i);     // [a0, b0, a1, b1]
    const __m256d p1 = _mm256_loadu_pd(rho + 2 * i + 4); // [a2, b2, a3, b3]
    const __m256d u0 = _mm256_unpacklo_pd(p0, p1);       // [a0, a2, a1, a3]
    const __m256d u1 = _mm256_unpackhi_pd(p0, p1);       // [b0, b2, b1, b3]
    const __m256d ra_raw = _mm256_permute4x64_pd(u0, 0xD8);
    const __m256d rb_raw = _mm256_permute4x64_pd(u1, 0xD8);

    const __m256d m_fin = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd(ra_raw, v_thr, _CMP_GT_OQ),
                      _mm256_cmp_pd(ra_raw, v_rmax, _CMP_LT_OQ)),
        _mm256_and_pd(_mm256_cmp_pd(rb_raw, v_thr, _CMP_GT_OQ),
                      _mm256_cmp_pd(rb_raw, v_rmax, _CMP_LT_OQ)));
    const __m256d ra_0 = _mm256_blendv_pd(v_one, ra_raw, m_fin);
    const __m256d rb_0 = _mm256_blendv_pd(v_one, rb_raw, m_fin);
    const __m256d rsum_0 = _mm256_add_pd(ra_0, rb_0);
    const __m256d m_fast = _mm256_and_pd(
        _mm256_and_pd(m_fin, _mm256_cmp_pd(rsum_0, v_rsum_min, _CMP_GT_OQ)),
        _mm256_cmp_pd(_mm256_min_pd(ra_0, rb_0),
                      _mm256_mul_pd(v_smin, rsum_0), _CMP_GT_OQ));
    const int fast_bits = _mm256_movemask_pd(m_fast);
    if (__builtin_expect(fast_bits == 0, 0)) {
      xc_lda_exc_vxc(func, 4, rho + 2 * i, zk + i, vrho + 2 * i);
      continue;
    }

    const __m256d ra = _mm256_blendv_pd(v_one, ra_0, m_fast);
    const __m256d rb = _mm256_blendv_pd(v_one, rb_0, m_fast);
    const __m256d t10 = _mm256_add_pd(ra, rb);
    const __m256d t11 = xc_cbrt_pos_avx2(t10);
    const __m256d t12 = _mm256_div_pd(v_one, t11);
    const __m256d t13 = _mm256_mul_pd(_mm256_set1_pd(c_t9), t12);
    const __m256d t22 = _mm256_mul_pd(_mm256_set1_pd(c_t20_t8), t12);
    const __m256d t23 = _mm256_sqrt_pd(t22);
    const __m256d t31 = _mm256_mul_pd(t22, t23);
    const __m256d t35 = _mm256_mul_pd(v_025, t22);
    const __m256d t38 = _mm256_mul_pd(t35, t35);

    const __m256d t13_q = _mm256_mul_pd(v_025, t13);
    const __m256d t23_h = _mm256_mul_pd(v_05, t23);
    const __m256d t31_e = _mm256_mul_pd(v_0125, t31);

    const __m256d t16 =
        _mm256_fmadd_pd(_mm256_set1_pd(al0 * c_t3), t13_q, v_one);
    const __m256d t39 = _mm256_mul_pd(_mm256_set1_pd(b40), t38);
    const __m256d t40 = _mm256_fmadd_pd(
        _mm256_set1_pd(b10), t23_h,
        _mm256_fmadd_pd(_mm256_set1_pd(b20 * c_t3), t13_q,
                        _mm256_fmadd_pd(_mm256_set1_pd(b30), t31_e, t39)));
    const __m256d t44 =
        _mm256_add_pd(v_one, _mm256_div_pd(_mm256_set1_pd(0.5 / a0), t40));
    const __m256d t45 = xc_log_pos_avx2(t44);
    const __m256d t46 = _mm256_mul_pd(_mm256_set1_pd(a0), _mm256_mul_pd(t16, t45));
    const __m256d t47 = _mm256_add_pd(t46, t46);

    const __m256d t80 =
        _mm256_fmadd_pd(_mm256_set1_pd(al1 * c_t3), t13_q, v_one);
    const __m256d t97 = _mm256_mul_pd(_mm256_set1_pd(b41), t38);
    const __m256d t98 = _mm256_fmadd_pd(
        _mm256_set1_pd(b11), t23_h,
        _mm256_fmadd_pd(_mm256_set1_pd(b21 * c_t3), t13_q,
                        _mm256_fmadd_pd(_mm256_set1_pd(b31), t31_e, t97)));
    const __m256d t102 =
        _mm256_add_pd(v_one, _mm256_div_pd(_mm256_set1_pd(0.5 / a1), t98));
    const __m256d t103 = xc_log_pos_avx2(t102);

    const __m256d t110 =
        _mm256_fmadd_pd(_mm256_set1_pd(al2 * c_t3), t13_q, v_one);
    const __m256d t127 = _mm256_mul_pd(_mm256_set1_pd(b42), t38);
    const __m256d t128 = _mm256_fmadd_pd(
        _mm256_set1_pd(b12), t23_h,
        _mm256_fmadd_pd(_mm256_set1_pd(b22 * c_t3), t13_q,
                        _mm256_fmadd_pd(_mm256_set1_pd(b32), t31_e, t127)));
    const __m256d t132 =
        _mm256_add_pd(v_one, _mm256_div_pd(_mm256_set1_pd(0.5 / a2), t128));
    const __m256d t133 = xc_log_pos_avx2(t132);
    const __m256d t135 = _mm256_mul_pd(t133, _mm256_set1_pd(c_t134));

    const __m256d t48 = _mm256_sub_pd(ra, rb);
    const __m256d t49 = _mm256_mul_pd(t48, t48);
    const __m256d t50 = _mm256_mul_pd(t49, t49);
    const __m256d t51 = _mm256_mul_pd(t10, t10);
    const __m256d t52 = _mm256_mul_pd(t51, t51);
    const __m256d t53 = _mm256_div_pd(v_one, t52);
    const __m256d t54 = _mm256_mul_pd(t50, t53);
    const __m256d t55 = _mm256_div_pd(v_one, t10);
    const __m256d t56 = _mm256_mul_pd(t48, t55);
    const __m256d t57 = _mm256_add_pd(v_one, t56);
    const __m256d t64 = _mm256_sub_pd(v_one, t56);
    const __m256d t61 = xc_cbrt_pos_avx2(t57);
    const __m256d t66 = xc_cbrt_pos_avx2(t64);
    const __m256d t69 = _mm256_sub_pd(
        _mm256_fmadd_pd(t61, t57, _mm256_mul_pd(t66, t64)), v_two);
    const __m256d t74 = _mm256_mul_pd(t69, _mm256_set1_pd(c_t73));

    const __m256d t138 = _mm256_fnmadd_pd(
        _mm256_set1_pd(2.0 * a1), _mm256_mul_pd(t80, t103),
        _mm256_fnmadd_pd(_mm256_set1_pd(2.0 * a2), _mm256_mul_pd(t110, t135),
                         t47));
    const __m256d t139 = _mm256_mul_pd(t74, t138);
    const __m256d t140 = _mm256_mul_pd(t54, t139);
    const __m256d t143 = _mm256_mul_pd(t110, t135);
    const __m256d t145 =
        _mm256_mul_pd(_mm256_set1_pd(2.0 * a2), _mm256_mul_pd(t74, t143));
    const __m256d tzk0 = _mm256_add_pd(_mm256_sub_pd(t140, t47), t145);

    const __m256d t149 = _mm256_mul_pd(t12, t55);
    const __m256d t160 = _mm256_mul_pd(_mm256_set1_pd(c_t9), t149);
    const __m256d t157 = _mm256_div_pd(v_one, t23);
    const __m256d t160_12 = _mm256_mul_pd(v_inv12, t160);
    const __m256d t160_0625 = _mm256_mul_pd(v_00625, t160);
    const __m256d t55_2_3 = _mm256_mul_pd(v_2_3, t55);

    const __m256d t153 =
        _mm256_mul_pd(_mm256_set1_pd(a0 * al0 * c_t3),
                      _mm256_mul_pd(t160, _mm256_mul_pd(t45, v_inv6)));
    const __m256d t173 = _mm256_sub_pd(
        _mm256_setzero_pd(),
        _mm256_fmadd_pd(
            _mm256_set1_pd(b10 * c_t3), _mm256_mul_pd(t157, t160_12),
            _mm256_fmadd_pd(
                _mm256_set1_pd(b20 * c_t3), t160_12,
                _mm256_fmadd_pd(_mm256_set1_pd(b30 * c_t3),
                                _mm256_mul_pd(t23, t160_0625),
                                _mm256_mul_pd(t39, t55_2_3)))));
    const __m256d t176 =
        _mm256_mul_pd(_mm256_div_pd(t16, _mm256_mul_pd(t40, t40)),
                      _mm256_div_pd(t173, t44));

    const __m256d t222 = _mm256_sub_pd(
        _mm256_setzero_pd(),
        _mm256_fmadd_pd(
            _mm256_set1_pd(b11 * c_t3), _mm256_mul_pd(t157, t160_12),
            _mm256_fmadd_pd(
                _mm256_set1_pd(b21 * c_t3), t160_12,
                _mm256_fmadd_pd(_mm256_set1_pd(b31 * c_t3),
                                _mm256_mul_pd(t23, t160_0625),
                                _mm256_mul_pd(t97, t55_2_3)))));
    const __m256d t208_224 =
        _mm256_mul_pd(_mm256_div_pd(t80, _mm256_mul_pd(t98, t98)),
                      _mm256_div_pd(t222, t102));

    const __m256d t248 = _mm256_sub_pd(
        _mm256_setzero_pd(),
        _mm256_fmadd_pd(
            _mm256_set1_pd(b12 * c_t3), _mm256_mul_pd(t157, t160_12),
            _mm256_fmadd_pd(
                _mm256_set1_pd(b22 * c_t3), t160_12,
                _mm256_fmadd_pd(_mm256_set1_pd(b32 * c_t3),
                                _mm256_mul_pd(t23, t160_0625),
                                _mm256_mul_pd(t127, t55_2_3)))));
    const __m256d t233 = _mm256_div_pd(v_one, _mm256_mul_pd(t128, t128));
    const __m256d t268 = _mm256_div_pd(_mm256_set1_pd(c_t134), t132);
    const __m256d t269 = _mm256_mul_pd(_mm256_mul_pd(t233, t248), t268);
    const __m256d t234_251 = _mm256_mul_pd(t110, t269);

    const __m256d t253_1 = _mm256_fmadd_pd(
        _mm256_set1_pd(a1 * al1 * c_t3),
        _mm256_mul_pd(t160, _mm256_mul_pd(t103, v_inv6)),
        _mm256_sub_pd(t208_224, _mm256_add_pd(t153, t176)));
    const __m256d t265_base = _mm256_mul_pd(
        _mm256_set1_pd(a2 * al2 * c_t3),
        _mm256_mul_pd(t160, _mm256_mul_pd(t135, v_inv6)));
    const __m256d t253 =
        _mm256_add_pd(_mm256_add_pd(t253_1, t265_base), t234_251);
    const __m256d t255 = _mm256_mul_pd(t54, _mm256_mul_pd(t74, t253));
    const __m256d t265 = _mm256_mul_pd(t74, t265_base);
    const __m256d t270 = _mm256_mul_pd(t74, t234_251);

    const __m256d t180 = _mm256_mul_pd(
        v_four, _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(t49, t48), t53), t139));
    const __m256d t185 = _mm256_mul_pd(
        v_four, _mm256_mul_pd(_mm256_mul_pd(t54, t55), t139));

    const __m256d t187 = _mm256_mul_pd(t48, _mm256_mul_pd(t55, t55));
    const __m256d t188 = _mm256_sub_pd(t55, t187);
    const __m256d t273 = _mm256_sub_pd(_mm256_sub_pd(_mm256_setzero_pd(), t55),
                                       t187);
    const __m256d df_dz =
        _mm256_mul_pd(_mm256_mul_pd(v_4_3, _mm256_sub_pd(t61, t66)),
                      _mm256_set1_pd(c_t73));
    const __m256d t197 = _mm256_mul_pd(df_dz, t188);
    const __m256d t282 = _mm256_mul_pd(df_dz, t273);

    const __m256d t199 = _mm256_mul_pd(t54, _mm256_mul_pd(t197, t138));
    const __m256d t258 =
        _mm256_mul_pd(_mm256_set1_pd(2.0 * a2), _mm256_mul_pd(t197, t143));
    const __m256d t284 = _mm256_mul_pd(t54, _mm256_mul_pd(t282, t138));
    const __m256d t287 =
        _mm256_mul_pd(_mm256_set1_pd(2.0 * a2), _mm256_mul_pd(t282, t143));

    const __m256d common = _mm256_sub_pd(
        _mm256_add_pd(_mm256_sub_pd(_mm256_add_pd(t153, t176), t185), t255),
        _mm256_add_pd(t265, t270));
    const __m256d tvrho0 = _mm256_fmadd_pd(
        t10, _mm256_add_pd(_mm256_add_pd(common, t180), _mm256_add_pd(t199, t258)),
        tzk0);
    const __m256d tvrho1 = _mm256_fmadd_pd(
        t10, _mm256_add_pd(_mm256_sub_pd(common, t180), _mm256_add_pd(t284, t287)),
        tzk0);

    _mm256_storeu_pd(zk + i, tzk0);
    const __m256d o0 = _mm256_unpacklo_pd(tvrho0, tvrho1); // [v00,v10, v02,v12]
    const __m256d o1 = _mm256_unpackhi_pd(tvrho0, tvrho1); // [v01,v11, v03,v13]
    _mm256_storeu_pd(vrho + 2 * i, _mm256_permute2f128_pd(o0, o1, 0x20));
    _mm256_storeu_pd(vrho + 2 * i + 4, _mm256_permute2f128_pd(o0, o1, 0x31));

    if (__builtin_expect(fast_bits != 0xF, 0)) {
      unsigned bad = (unsigned)(~fast_bits) & 0xFU;
      for (size_t l = 0; l < 4; l++) {
        if ((bad >> l) & 1U) {
          xc_lda_exc_vxc(func, 1, rho + 2 * (i + l), zk + i + l,
                         vrho + 2 * (i + l));
        }
      }
    }
  }
#else
  (void)c_t3;
  (void)c_t6;
  (void)c_t8;
  (void)c_t9;
  (void)c_t20;
  (void)c_t20_t8;
  (void)c_t73;
  (void)c_t134;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)al0;
  (void)al1;
  (void)al2;
  (void)b10;
  (void)b11;
  (void)b12;
  (void)b20;
  (void)b21;
  (void)b22;
  (void)b30;
  (void)b31;
  (void)b32;
  (void)b40;
  (void)b41;
  (void)b42;
#endif
  if (i < np) {
    xc_lda_exc_vxc(func, np - i, rho + 2 * i, zk + i, vrho + 2 * i);
  }
#elif defined(__LIBXC)
  xc_lda_exc_vxc((const xc_func_type *)func_ptr, np, rho, zk, vrho);
#else
  (void)func_ptr;
  (void)np;
  (void)rho;
  (void)zk;
  (void)vrho;
#endif
}

/*******************************************************************************
 * \brief XC_GGA_X_OPTB86B_VDW (id=171) UKS exc+vxc hybrid SIMD kernel (7.0.0).
 ******************************************************************************/
void cp2k_libxc_gga_x_optb86b_pol_exc_vxc(const void *func_ptr, const size_t np,
                                          const double *rho,
                                          const double *sigma, double *zk,
                                          double *vrho, double *vsigma) {
#if defined(CP2K_LIBXC_FAST_V700)
  const xc_func_type *func = (const xc_func_type *)func_ptr;
  size_t i = 0;

#if defined(__AVX512F__)
  const __m512i idx_lo = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
  const __m512i idx_hi = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
  const __m512i idx_i0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
  const __m512i idx_i1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);

  const __m512d v_zero = _mm512_setzero_pd();
  const __m512d v_one = _mm512_set1_pd(1.0);
  const __m512d v_02 = _mm512_set1_pd(0.2);
  const __m512d v_06 = _mm512_set1_pd(0.6);
  const __m512d v_4_3 = _mm512_set1_pd(4.0 / 3.0);
  const __m512d v_beta = _mm512_set1_pd(XC7_B86_BETA);
  const __m512d v_cx = _mm512_set1_pd(XC7_B86_CX);
  const __m512d v_cx_beta = _mm512_set1_pd(XC7_B86_CX * XC7_B86_BETA);
  const __m512d v_thr = _mm512_set1_pd(1e-15);
  const __m512d v_rmax = _mm512_set1_pd(1e50);
  const __m512d v_smin = _mm512_set1_pd(1e-2);
  const __m512d v_sig_lo = _mm512_set1_pd(1e-38);
  const __m512d v_sig_hi = _mm512_set1_pd(1e60);
  const __m512d v_sab_hi = _mm512_set1_pd(1e300);
  const __m512d v_sab_lo = _mm512_set1_pd(-1e300);
  const __m512d v_umax = _mm512_set1_pd(1e16);

  for (; i + 8 <= np; i += 8) {
    const __m512d r_in0 = _mm512_loadu_pd(rho + 2 * i);
    const __m512d r_in1 = _mm512_loadu_pd(rho + 2 * i + 8);
    const __m512d ra_raw = _mm512_permutex2var_pd(r_in0, idx_lo, r_in1);
    const __m512d rb_raw = _mm512_permutex2var_pd(r_in0, idx_hi, r_in1);

    double saa_buf[8], sab_buf[8], sbb_buf[8];
    const double *sp = sigma + 3 * i;
    for (int l = 0; l < 8; l++) {
      saa_buf[l] = sp[3 * l];
      sab_buf[l] = sp[3 * l + 1];
      sbb_buf[l] = sp[3 * l + 2];
    }
    const __m512d saa_raw = _mm512_loadu_pd(saa_buf);
    const __m512d sab_raw = _mm512_loadu_pd(sab_buf);
    const __m512d sbb_raw = _mm512_loadu_pd(sbb_buf);

    // Pre-SIMD eligibility mask (Quiet Ordered -> zero FE_INVALID)
    const __mmask8 m_fin =
        _mm512_cmp_pd_mask(ra_raw, v_thr, _CMP_GT_OQ) &
        _mm512_cmp_pd_mask(ra_raw, v_rmax, _CMP_LT_OQ) &
        _mm512_cmp_pd_mask(rb_raw, v_thr, _CMP_GT_OQ) &
        _mm512_cmp_pd_mask(rb_raw, v_rmax, _CMP_LT_OQ) &
        _mm512_cmp_pd_mask(saa_raw, v_sig_lo, _CMP_GE_OQ) &
        _mm512_cmp_pd_mask(saa_raw, v_sig_hi, _CMP_LE_OQ) &
        _mm512_cmp_pd_mask(sbb_raw, v_sig_lo, _CMP_GE_OQ) &
        _mm512_cmp_pd_mask(sbb_raw, v_sig_hi, _CMP_LE_OQ) &
        _mm512_cmp_pd_mask(sab_raw, v_sab_lo, _CMP_GE_OQ) &
        _mm512_cmp_pd_mask(sab_raw, v_sab_hi, _CMP_LE_OQ);
    const __m512d ra_0 = _mm512_mask_mov_pd(v_one, m_fin, ra_raw);
    const __m512d rb_0 = _mm512_mask_mov_pd(v_one, m_fin, rb_raw);
    const __m512d rsum_0 = _mm512_add_pd(ra_0, rb_0);
    const __mmask8 m_pre =
        m_fin &
        _mm512_cmp_pd_mask(_mm512_min_pd(ra_0, rb_0),
                           _mm512_mul_pd(v_smin, rsum_0), _CMP_GT_OQ);
    if (__builtin_expect(m_pre == 0, 0)) {
      xc_gga_exc_vxc(func, 8, rho + 2 * i, sp, zk + i, vrho + 2 * i,
                     vsigma + 3 * i);
      continue;
    }

    const __m512d ra = _mm512_mask_mov_pd(v_one, m_pre, ra_0);
    const __m512d rb = _mm512_mask_mov_pd(v_one, m_pre, rb_0);
    const __m512d saa = _mm512_mask_mov_pd(v_one, m_pre, saa_raw);
    const __m512d sbb = _mm512_mask_mov_pd(v_one, m_pre, sbb_raw);

    const __m512d ca = xc_cbrt_pos_avx512(ra);
    const __m512d cb = xc_cbrt_pos_avx512(rb);
    const __m512d ra43 = _mm512_mul_pd(ra, ca);
    const __m512d rb43 = _mm512_mul_pd(rb, cb);
    const __m512d inv_ra43 = _mm512_div_pd(v_one, ra43);
    const __m512d inv_rb43 = _mm512_div_pd(v_one, rb43);
    const __m512d inv_ra83 = _mm512_mul_pd(inv_ra43, inv_ra43);
    const __m512d inv_rb83 = _mm512_mul_pd(inv_rb43, inv_rb43);

    const __m512d ua_raw =
        _mm512_mul_pd(_mm512_mul_pd(v_beta, saa), inv_ra83);
    const __m512d ub_raw =
        _mm512_mul_pd(_mm512_mul_pd(v_beta, sbb), inv_rb83);
    const __mmask8 m_fast =
        m_pre & _mm512_cmp_pd_mask(ua_raw, v_umax, _CMP_LT_OQ) &
        _mm512_cmp_pd_mask(ub_raw, v_umax, _CMP_LT_OQ);
    if (__builtin_expect(m_fast == 0, 0)) {
      xc_gga_exc_vxc(func, 8, rho + 2 * i, sp, zk + i, vrho + 2 * i,
                     vsigma + 3 * i);
      continue;
    }

    const __m512d ua = _mm512_mask_mov_pd(v_zero, m_fast, ua_raw);
    const __m512d ub = _mm512_mask_mov_pd(v_zero, m_fast, ub_raw);
    const __m512d xa = _mm512_add_pd(v_one, ua);
    const __m512d xb = _mm512_add_pd(v_one, ub);
    const __m512d wa = xc_pow_m08_ge1_avx512(xa);
    const __m512d wb = xc_pow_m08_ge1_avx512(xb);

    // Spin a: e_a = c_x * ra^(4/3) * (1 + ua * wa)
    const __m512d uwa = _mm512_mul_pd(ua, wa);
    const __m512d fa = _mm512_add_pd(v_one, uwa);
    const __m512d ea = _mm512_mul_pd(_mm512_mul_pd(v_cx, ra43), fa);
    const __m512d inv_xa = _mm512_div_pd(v_one, xa);
    const __m512d fpa =
        _mm512_mul_pd(_mm512_mul_pd(wa, _mm512_fmadd_pd(v_02, ua, v_one)),
                      inv_xa);
    const __m512d vra = _mm512_mul_pd(
        _mm512_mul_pd(v_cx, ca),
        _mm512_mul_pd(v_4_3,
                      _mm512_fmadd_pd(uwa,
                                      _mm512_mul_pd(_mm512_fmsub_pd(v_06, ua, v_one),
                                                    inv_xa),
                                      v_one)));
    const __m512d vsa = _mm512_mul_pd(_mm512_mul_pd(v_cx_beta, inv_ra43), fpa);

    // Spin b
    const __m512d uwb = _mm512_mul_pd(ub, wb);
    const __m512d fb = _mm512_add_pd(v_one, uwb);
    const __m512d eb = _mm512_mul_pd(_mm512_mul_pd(v_cx, rb43), fb);
    const __m512d inv_xb = _mm512_div_pd(v_one, xb);
    const __m512d fpb =
        _mm512_mul_pd(_mm512_mul_pd(wb, _mm512_fmadd_pd(v_02, ub, v_one)),
                      inv_xb);
    const __m512d vrb = _mm512_mul_pd(
        _mm512_mul_pd(v_cx, cb),
        _mm512_mul_pd(v_4_3,
                      _mm512_fmadd_pd(uwb,
                                      _mm512_mul_pd(_mm512_fmsub_pd(v_06, ub, v_one),
                                                    inv_xb),
                                      v_one)));
    const __m512d vsb = _mm512_mul_pd(_mm512_mul_pd(v_cx_beta, inv_rb43), fpb);

    const __m512d tzk = _mm512_div_pd(_mm512_add_pd(ea, eb), _mm512_add_pd(ra, rb));
    _mm512_storeu_pd(zk + i, tzk);
    _mm512_storeu_pd(vrho + 2 * i, _mm512_permutex2var_pd(vra, idx_i0, vrb));
    _mm512_storeu_pd(vrho + 2 * i + 8, _mm512_permutex2var_pd(vra, idx_i1, vrb));

    double vsa_buf[8], vsb_buf[8];
    _mm512_storeu_pd(vsa_buf, vsa);
    _mm512_storeu_pd(vsb_buf, vsb);
    double *vp = vsigma + 3 * i;
    for (int l = 0; l < 8; l++) {
      vp[3 * l] = vsa_buf[l];
      vp[3 * l + 1] = 0.0;
      vp[3 * l + 2] = vsb_buf[l];
    }

    if (__builtin_expect(m_fast != 0xFF, 0)) {
      unsigned bad = (unsigned)(~m_fast) & 0xFFU;
      for (size_t l = 0; l < 8; l++) {
        if ((bad >> l) & 1U) {
          xc_gga_exc_vxc(func, 1, rho + 2 * (i + l), sigma + 3 * (i + l),
                         zk + i + l, vrho + 2 * (i + l), vsigma + 3 * (i + l));
        }
      }
    }
  }
#elif defined(__AVX2__) && defined(__FMA__)
  const __m256d v_zero = _mm256_setzero_pd();
  const __m256d v_one = _mm256_set1_pd(1.0);
  const __m256d v_02 = _mm256_set1_pd(0.2);
  const __m256d v_06 = _mm256_set1_pd(0.6);
  const __m256d v_4_3 = _mm256_set1_pd(4.0 / 3.0);
  const __m256d v_beta = _mm256_set1_pd(XC7_B86_BETA);
  const __m256d v_cx = _mm256_set1_pd(XC7_B86_CX);
  const __m256d v_cx_beta = _mm256_set1_pd(XC7_B86_CX * XC7_B86_BETA);
  const __m256d v_thr = _mm256_set1_pd(1e-15);
  const __m256d v_rmax = _mm256_set1_pd(1e50);
  const __m256d v_smin = _mm256_set1_pd(1e-2);
  const __m256d v_sig_lo = _mm256_set1_pd(1e-38);
  const __m256d v_sig_hi = _mm256_set1_pd(1e60);
  const __m256d v_sab_hi = _mm256_set1_pd(1e300);
  const __m256d v_sab_lo = _mm256_set1_pd(-1e300);
  const __m256d v_umax = _mm256_set1_pd(1e16);

  for (; i + 4 <= np; i += 4) {
    const __m256d p0 = _mm256_loadu_pd(rho + 2 * i);
    const __m256d p1 = _mm256_loadu_pd(rho + 2 * i + 4);
    const __m256d ra_raw =
        _mm256_permute4x64_pd(_mm256_unpacklo_pd(p0, p1), 0xD8);
    const __m256d rb_raw =
        _mm256_permute4x64_pd(_mm256_unpackhi_pd(p0, p1), 0xD8);

    double saa_buf[4], sab_buf[4], sbb_buf[4];
    const double *sp = sigma + 3 * i;
    for (int l = 0; l < 4; l++) {
      saa_buf[l] = sp[3 * l];
      sab_buf[l] = sp[3 * l + 1];
      sbb_buf[l] = sp[3 * l + 2];
    }
    const __m256d saa_raw = _mm256_loadu_pd(saa_buf);
    const __m256d sab_raw = _mm256_loadu_pd(sab_buf);
    const __m256d sbb_raw = _mm256_loadu_pd(sbb_buf);

    const __m256d m_r = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd(ra_raw, v_thr, _CMP_GT_OQ),
                      _mm256_cmp_pd(ra_raw, v_rmax, _CMP_LT_OQ)),
        _mm256_and_pd(_mm256_cmp_pd(rb_raw, v_thr, _CMP_GT_OQ),
                      _mm256_cmp_pd(rb_raw, v_rmax, _CMP_LT_OQ)));
    const __m256d m_s = _mm256_and_pd(
        _mm256_and_pd(_mm256_cmp_pd(saa_raw, v_sig_lo, _CMP_GE_OQ),
                      _mm256_cmp_pd(saa_raw, v_sig_hi, _CMP_LE_OQ)),
        _mm256_and_pd(_mm256_cmp_pd(sbb_raw, v_sig_lo, _CMP_GE_OQ),
                      _mm256_cmp_pd(sbb_raw, v_sig_hi, _CMP_LE_OQ)));
    const __m256d m_sab = _mm256_and_pd(
        _mm256_cmp_pd(sab_raw, v_sab_lo, _CMP_GE_OQ),
        _mm256_cmp_pd(sab_raw, v_sab_hi, _CMP_LE_OQ));
    const __m256d m_fin = _mm256_and_pd(_mm256_and_pd(m_r, m_s), m_sab);

    const __m256d ra_0 = _mm256_blendv_pd(v_one, ra_raw, m_fin);
    const __m256d rb_0 = _mm256_blendv_pd(v_one, rb_raw, m_fin);
    const __m256d rsum_0 = _mm256_add_pd(ra_0, rb_0);
    const __m256d m_pre = _mm256_and_pd(
        m_fin, _mm256_cmp_pd(_mm256_min_pd(ra_0, rb_0),
                             _mm256_mul_pd(v_smin, rsum_0), _CMP_GT_OQ));
    if (__builtin_expect(_mm256_movemask_pd(m_pre) == 0, 0)) {
      xc_gga_exc_vxc(func, 4, rho + 2 * i, sp, zk + i, vrho + 2 * i,
                     vsigma + 3 * i);
      continue;
    }

    const __m256d ra = _mm256_blendv_pd(v_one, ra_0, m_pre);
    const __m256d rb = _mm256_blendv_pd(v_one, rb_0, m_pre);
    const __m256d saa = _mm256_blendv_pd(v_one, saa_raw, m_pre);
    const __m256d sbb = _mm256_blendv_pd(v_one, sbb_raw, m_pre);

    const __m256d ca = xc_cbrt_pos_avx2(ra);
    const __m256d cb = xc_cbrt_pos_avx2(rb);
    const __m256d ra43 = _mm256_mul_pd(ra, ca);
    const __m256d rb43 = _mm256_mul_pd(rb, cb);
    const __m256d inv_ra43 = _mm256_div_pd(v_one, ra43);
    const __m256d inv_rb43 = _mm256_div_pd(v_one, rb43);
    const __m256d inv_ra83 = _mm256_mul_pd(inv_ra43, inv_ra43);
    const __m256d inv_rb83 = _mm256_mul_pd(inv_rb43, inv_rb43);

    const __m256d ua_raw =
        _mm256_mul_pd(_mm256_mul_pd(v_beta, saa), inv_ra83);
    const __m256d ub_raw =
        _mm256_mul_pd(_mm256_mul_pd(v_beta, sbb), inv_rb83);
    const __m256d m_fast = _mm256_and_pd(
        m_pre, _mm256_and_pd(_mm256_cmp_pd(ua_raw, v_umax, _CMP_LT_OQ),
                             _mm256_cmp_pd(ub_raw, v_umax, _CMP_LT_OQ)));
    const int fast_bits = _mm256_movemask_pd(m_fast);
    if (__builtin_expect(fast_bits == 0, 0)) {
      xc_gga_exc_vxc(func, 4, rho + 2 * i, sp, zk + i, vrho + 2 * i,
                     vsigma + 3 * i);
      continue;
    }

    const __m256d ua = _mm256_blendv_pd(v_zero, ua_raw, m_fast);
    const __m256d ub = _mm256_blendv_pd(v_zero, ub_raw, m_fast);
    const __m256d xa = _mm256_add_pd(v_one, ua);
    const __m256d xb = _mm256_add_pd(v_one, ub);
    const __m256d wa = xc_pow_m08_ge1_avx2(xa);
    const __m256d wb = xc_pow_m08_ge1_avx2(xb);

    const __m256d uwa = _mm256_mul_pd(ua, wa);
    const __m256d fa = _mm256_add_pd(v_one, uwa);
    const __m256d ea = _mm256_mul_pd(_mm256_mul_pd(v_cx, ra43), fa);
    const __m256d inv_xa = _mm256_div_pd(v_one, xa);
    const __m256d fpa =
        _mm256_mul_pd(_mm256_mul_pd(wa, _mm256_fmadd_pd(v_02, ua, v_one)),
                      inv_xa);
    const __m256d vra = _mm256_mul_pd(
        _mm256_mul_pd(v_cx, ca),
        _mm256_mul_pd(v_4_3,
                      _mm256_fmadd_pd(uwa,
                                      _mm256_mul_pd(_mm256_fmsub_pd(v_06, ua, v_one),
                                                    inv_xa),
                                      v_one)));
    const __m256d vsa = _mm256_mul_pd(_mm256_mul_pd(v_cx_beta, inv_ra43), fpa);

    const __m256d uwb = _mm256_mul_pd(ub, wb);
    const __m256d fb = _mm256_add_pd(v_one, uwb);
    const __m256d eb = _mm256_mul_pd(_mm256_mul_pd(v_cx, rb43), fb);
    const __m256d inv_xb = _mm256_div_pd(v_one, xb);
    const __m256d fpb =
        _mm256_mul_pd(_mm256_mul_pd(wb, _mm256_fmadd_pd(v_02, ub, v_one)),
                      inv_xb);
    const __m256d vrb = _mm256_mul_pd(
        _mm256_mul_pd(v_cx, cb),
        _mm256_mul_pd(v_4_3,
                      _mm256_fmadd_pd(uwb,
                                      _mm256_mul_pd(_mm256_fmsub_pd(v_06, ub, v_one),
                                                    inv_xb),
                                      v_one)));
    const __m256d vsb = _mm256_mul_pd(_mm256_mul_pd(v_cx_beta, inv_rb43), fpb);

    const __m256d tzk = _mm256_div_pd(_mm256_add_pd(ea, eb), _mm256_add_pd(ra, rb));
    _mm256_storeu_pd(zk + i, tzk);
    const __m256d o0 = _mm256_unpacklo_pd(vra, vrb);
    const __m256d o1 = _mm256_unpackhi_pd(vra, vrb);
    _mm256_storeu_pd(vrho + 2 * i, _mm256_permute2f128_pd(o0, o1, 0x20));
    _mm256_storeu_pd(vrho + 2 * i + 4, _mm256_permute2f128_pd(o0, o1, 0x31));

    double vsa_buf[4], vsb_buf[4];
    _mm256_storeu_pd(vsa_buf, vsa);
    _mm256_storeu_pd(vsb_buf, vsb);
    double *vp = vsigma + 3 * i;
    for (int l = 0; l < 4; l++) {
      vp[3 * l] = vsa_buf[l];
      vp[3 * l + 1] = 0.0;
      vp[3 * l + 2] = vsb_buf[l];
    }

    if (__builtin_expect(fast_bits != 0xF, 0)) {
      unsigned bad = (unsigned)(~fast_bits) & 0xFU;
      for (size_t l = 0; l < 4; l++) {
        if ((bad >> l) & 1U) {
          xc_gga_exc_vxc(func, 1, rho + 2 * (i + l), sigma + 3 * (i + l),
                         zk + i + l, vrho + 2 * (i + l), vsigma + 3 * (i + l));
        }
      }
    }
  }
#endif
  if (i < np) {
    xc_gga_exc_vxc(func, np - i, rho + 2 * i, sigma + 3 * i, zk + i,
                   vrho + 2 * i, vsigma + 3 * i);
  }
#elif defined(__LIBXC)
  xc_gga_exc_vxc((const xc_func_type *)func_ptr, np, rho, sigma, zk, vrho,
                 vsigma);
#else
  (void)func_ptr;
  (void)np;
  (void)rho;
  (void)sigma;
  (void)zk;
  (void)vrho;
  (void)vsigma;
#endif
}

// EOF
