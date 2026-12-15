/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/

/*******************************************************************************
 * \brief Real/complex pack-unpack, orthorhombic i*G multiplication, indirect
 *        G-space gather/scatter, and ray-tile kernels for plane-wave FFTs.
 *
 *        Dense elementwise/pack/unpack/i*G kernels delegate to target-agnostic
 *        AOT MLIR kernels (pw_kernels_mlir.o) when __MLIR_PILOT is enabled,
 *        with portable C17 fallbacks (zero AVX-512/AVX2 intrinsics).
 *        Indirect 16-byte complex gather/scatter kernels retain evidence-
 *        justified 4x-unrolled 128-bit SSE2 loads/stores + software prefetch
 *        (never split-complex vgatherqpd/vscatterqpd).
 ******************************************************************************/

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#if !defined(__GNUC__) || defined(__clang__) || defined(__INTEL_LLVM_COMPILER)
#pragma STDC FP_CONTRACT OFF
#endif

#include <complex.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__SSE2__)
#include <emmintrin.h>
#include <xmmintrin.h>
#endif

#if defined(__MLIR_PILOT)
#include "cp2k_pw_c_api.h"
#endif

/*******************************************************************************
 * \brief dst[i] = (src[i], 0.0) for i < n.
 ******************************************************************************/
void cp2k_real_to_complex_dp(const int64_t n, const double *restrict src,
                             double _Complex *restrict dst) {
#if defined(__MLIR_PILOT)
  if (cp2k_mlir_pw_is_enabled()) {
    cp2k_mlir_pw_r2c(n, src, (double *)dst);
    return;
  }
#endif
  for (int64_t i = 0; i < n; i++) {
    const double v[2] = {src[i], 0.0};
    memcpy(dst + i, v, sizeof(v));
  }
}

/*******************************************************************************
 * \brief dst[i] = real part of src[i] for i < n.
 ******************************************************************************/
void cp2k_complex_to_real_dp(const int64_t n,
                             const double _Complex *restrict src,
                             double *restrict dst) {
#if defined(__MLIR_PILOT)
  if (cp2k_mlir_pw_is_enabled()) {
    cp2k_mlir_pw_c2r(n, (const double *)src, dst);
    return;
  }
#endif
  for (int64_t i = 0; i < n; i++) {
    double v[2];
    memcpy(v, src + i, sizeof(v));
    dst[i] = v[0];
  }
}

/*******************************************************************************
 * \brief dst[i] = (sa * a[i], sb * b[i]) for i < n.
 ******************************************************************************/
void cp2k_pack_r2c_pair_dp(const int64_t n, const double *restrict a,
                           const double *restrict b, const double sa,
                           const double sb, double _Complex *restrict dst) {
#if defined(__MLIR_PILOT)
  if (cp2k_mlir_pw_is_enabled()) {
    cp2k_mlir_pw_pack_pair(n, a, b, sa, sb, (double *)dst);
    return;
  }
#endif
  if (sa == 1.0 && sb == 1.0) {
    for (int64_t i = 0; i < n; i++) {
      const double v[2] = {a[i], b[i]};
      memcpy(dst + i, v, sizeof(v));
    }
  } else {
    for (int64_t i = 0; i < n; i++) {
      const double v[2] = {sa * a[i], sb * b[i]};
      memcpy(dst + i, v, sizeof(v));
    }
  }
}

/*******************************************************************************
 * \brief Unpack src[i] -> (a[i], b[i]) (add_mode==0) or accumulate (add_mode!=0).
 ******************************************************************************/
void cp2k_unpack_c2r_pair_dp(const int64_t n,
                             const double _Complex *restrict src,
                             double *restrict a, double *restrict b,
                             const int add_mode) {
#if defined(__MLIR_PILOT)
  if (cp2k_mlir_pw_is_enabled()) {
    cp2k_mlir_pw_unpack_pair(n, (const double *)src, a, b, add_mode);
    return;
  }
#endif
  if (add_mode) {
    for (int64_t i = 0; i < n; i++) {
      double v[2];
      memcpy(v, src + i, sizeof(v));
      a[i] += v[0];
      b[i] += v[1];
    }
  } else {
    for (int64_t i = 0; i < n; i++) {
      double v[2];
      memcpy(v, src + i, sizeof(v));
      a[i] = v[0];
      b[i] = v[1];
    }
  }
}

/*******************************************************************************
 * \brief Fused scaled pack: dst[i] = (sa*(scale_a[i]*a[i]), sb*(scale_b[i]*b[i])).
 *        Matches xc_mul_deriv + cp2k_pack_r2c_pair_dp bit-for-bit.
 ******************************************************************************/
void cp2k_pack_r2c_pair_scaled_dp(const int64_t n, const double *restrict a,
                                  const double *restrict b,
                                  const double *restrict scale_a,
                                  const double *restrict scale_b,
                                  const double sa, const double sb,
                                  double _Complex *restrict dst) {
#if defined(__MLIR_PILOT)
  if (cp2k_mlir_pw_is_enabled()) {
    cp2k_mlir_pw_pack_pair_scaled(n, a, b, scale_a, scale_b, sa, sb,
                                  (double *)dst);
    return;
  }
#endif
  if (sa == -1.0 && sb == -1.0) {
    for (int64_t i = 0; i < n; i++) {
      const double v[2] = {-(scale_a[i] * a[i]), -(scale_b[i] * b[i])};
      memcpy(dst + i, v, sizeof(v));
    }
  } else if (sa == 1.0 && sb == 1.0) {
    for (int64_t i = 0; i < n; i++) {
      const double v[2] = {scale_a[i] * a[i], scale_b[i] * b[i]};
      memcpy(dst + i, v, sizeof(v));
    }
  } else {
    for (int64_t i = 0; i < n; i++) {
      const double v[2] = {sa * (scale_a[i] * a[i]), sb * (scale_b[i] * b[i])};
      memcpy(dst + i, v, sizeof(v));
    }
  }
}

/*******************************************************************************
 * \brief Orthorhombic Nyquist-safe i*G multiplication using contiguous DP
 *        g_nyq[i]:
 *          accum == 0: z_out[i]  = (-Im(z_in[i])*g_nyq[i], Re(z_in[i])*g_nyq[i])
 *          accum != 0: z_out[i] += (-Im(z_in[i])*g_nyq[i], Re(z_in[i])*g_nyq[i])
 *        FP contraction is disabled to preserve exact IEEE-754 parity.
 ******************************************************************************/
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void cp2k_ig_mul_ortho_dp(const int64_t ng, const double *restrict g_nyq,
                          const double _Complex *restrict z_in,
                          double _Complex *restrict z_out, const int accum) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#if defined(__MLIR_PILOT)
  if (cp2k_mlir_pw_is_enabled()) {
    cp2k_mlir_pw_ig_mul_ortho_local(ng, g_nyq, (const double *)z_in,
                                    (double *)z_out, accum);
    return;
  }
#endif
  if (accum) {
    for (int64_t i = 0; i < ng; i++) {
      const double g = g_nyq[i];
      double zin[2], zout[2];
      memcpy(zin, z_in + i, sizeof(zin));
      memcpy(zout, z_out + i, sizeof(zout));
      zout[0] = zout[0] + (-(zin[1] * g));
      zout[1] = zout[1] + (zin[0] * g);
      memcpy(z_out + i, zout, sizeof(zout));
    }
  } else {
    for (int64_t i = 0; i < ng; i++) {
      const double g = g_nyq[i];
      double zin[2];
      memcpy(zin, z_in + i, sizeof(zin));
      const double zout[2] = {-(zin[1] * g), zin[0] * g};
      memcpy(z_out + i, zout, sizeof(zout));
    }
  }
}

/*******************************************************************************
 * \brief Gather 1D complex G-space coefficients from 0-based ray map:
 *          pw[i] = c[gmap[i]]  (or scale * c[gmap[i]] when has_scale != 0).
 *        Uses 4x-unrolled 128-bit loads/stores (never split-complex vgatherqpd).
 ******************************************************************************/
void cp2k_pw_gather_map_c1d(const int64_t ngpts, const int *restrict gmap,
                            const double _Complex *restrict c,
                            double _Complex *restrict pw, const int has_scale,
                            const double scale) {
  if (ngpts <= 0) {
    return;
  }
  const double *cd = (const double *)c;
  double *pwd = (double *)pw;
  int64_t i = 0;
#if defined(__SSE2__)
  if (has_scale) {
    const __m128d vscale = _mm_set1_pd(scale);
    for (; i <= ngpts - 20; i += 4) {
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 16]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 17]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 18]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 19]), _MM_HINT_T0);
      const __m128d v0 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 0]));
      const __m128d v1 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 1]));
      const __m128d v2 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 2]));
      const __m128d v3 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 3]));
      _mm_storeu_pd(pwd + 2 * (i + 0), v0);
      _mm_storeu_pd(pwd + 2 * (i + 1), v1);
      _mm_storeu_pd(pwd + 2 * (i + 2), v2);
      _mm_storeu_pd(pwd + 2 * (i + 3), v3);
    }
    for (; i <= ngpts - 4; i += 4) {
      const __m128d v0 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 0]));
      const __m128d v1 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 1]));
      const __m128d v2 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 2]));
      const __m128d v3 = _mm_mul_pd(vscale, _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 3]));
      _mm_storeu_pd(pwd + 2 * (i + 0), v0);
      _mm_storeu_pd(pwd + 2 * (i + 1), v1);
      _mm_storeu_pd(pwd + 2 * (i + 2), v2);
      _mm_storeu_pd(pwd + 2 * (i + 3), v3);
    }
  } else {
    for (; i <= ngpts - 20; i += 4) {
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 16]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 17]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 18]), _MM_HINT_T0);
      _mm_prefetch((const char *)(cd + 2 * (int64_t)gmap[i + 19]), _MM_HINT_T0);
      const __m128d v0 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 0]);
      const __m128d v1 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 1]);
      const __m128d v2 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 2]);
      const __m128d v3 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 3]);
      _mm_storeu_pd(pwd + 2 * (i + 0), v0);
      _mm_storeu_pd(pwd + 2 * (i + 1), v1);
      _mm_storeu_pd(pwd + 2 * (i + 2), v2);
      _mm_storeu_pd(pwd + 2 * (i + 3), v3);
    }
    for (; i <= ngpts - 4; i += 4) {
      const __m128d v0 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 0]);
      const __m128d v1 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 1]);
      const __m128d v2 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 2]);
      const __m128d v3 = _mm_loadu_pd(cd + 2 * (int64_t)gmap[i + 3]);
      _mm_storeu_pd(pwd + 2 * (i + 0), v0);
      _mm_storeu_pd(pwd + 2 * (i + 1), v1);
      _mm_storeu_pd(pwd + 2 * (i + 2), v2);
      _mm_storeu_pd(pwd + 2 * (i + 3), v3);
    }
  }
#endif
  if (has_scale) {
    for (; i < ngpts; i++) {
      double v[2];
      memcpy(v, cd + 2 * (int64_t)gmap[i], sizeof(v));
      v[0] = scale * v[0];
      v[1] = scale * v[1];
      memcpy(pwd + 2 * i, v, sizeof(v));
    }
  } else {
    for (; i < ngpts; i++) {
      memcpy(pwd + 2 * i, cd + 2 * (int64_t)gmap[i], 2 * sizeof(double));
    }
  }
}

/*******************************************************************************
 * \brief Scatter 1D complex G-space coefficients to 0-based ray map:
 *          c[gmap[i]] = [scale *] [CONJG(] pw[i] [)]
 *        Uses 4x-unrolled 128-bit loads/stores (never split-complex vscatterqpd).
 ******************************************************************************/
void cp2k_pw_scatter_map_c1d(const int64_t ngpts, const int *restrict gmap,
                             const double _Complex *restrict pw,
                             double _Complex *restrict c, const int negative,
                             const int has_scale, const double scale) {
  if (ngpts <= 0) {
    return;
  }
  const double *pwd = (const double *)pw;
  double *cd = (double *)c;
  int64_t i = 0;
#if defined(__SSE2__)
  if (!negative) {
    if (has_scale) {
      const __m128d vscale = _mm_set1_pd(scale);
      for (; i <= ngpts - 28; i += 4) {
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 24], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 25], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 26], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 27], 1, 3);
        const __m128d v0 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 0)));
        const __m128d v1 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 1)));
        const __m128d v2 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 2)));
        const __m128d v3 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 3)));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
      for (; i <= ngpts - 4; i += 4) {
        const __m128d v0 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 0)));
        const __m128d v1 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 1)));
        const __m128d v2 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 2)));
        const __m128d v3 = _mm_mul_pd(vscale, _mm_loadu_pd(pwd + 2 * (i + 3)));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
    } else {
      for (; i <= ngpts - 28; i += 4) {
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 24], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 25], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 26], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 27], 1, 3);
        const __m128d v0 = _mm_loadu_pd(pwd + 2 * (i + 0));
        const __m128d v1 = _mm_loadu_pd(pwd + 2 * (i + 1));
        const __m128d v2 = _mm_loadu_pd(pwd + 2 * (i + 2));
        const __m128d v3 = _mm_loadu_pd(pwd + 2 * (i + 3));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
      for (; i <= ngpts - 4; i += 4) {
        const __m128d v0 = _mm_loadu_pd(pwd + 2 * (i + 0));
        const __m128d v1 = _mm_loadu_pd(pwd + 2 * (i + 1));
        const __m128d v2 = _mm_loadu_pd(pwd + 2 * (i + 2));
        const __m128d v3 = _mm_loadu_pd(pwd + 2 * (i + 3));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
    }
  } else {
    const __m128d conj_mask = _mm_setr_pd(0.0, -0.0);
    if (has_scale) {
      const __m128d vscale = _mm_set1_pd(scale);
      for (; i <= ngpts - 28; i += 4) {
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 24], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 25], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 26], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 27], 1, 3);
        const __m128d v0 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 0)), conj_mask));
        const __m128d v1 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 1)), conj_mask));
        const __m128d v2 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 2)), conj_mask));
        const __m128d v3 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 3)), conj_mask));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
      for (; i <= ngpts - 4; i += 4) {
        const __m128d v0 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 0)), conj_mask));
        const __m128d v1 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 1)), conj_mask));
        const __m128d v2 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 2)), conj_mask));
        const __m128d v3 = _mm_mul_pd(
            vscale, _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 3)), conj_mask));
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
    } else {
      for (; i <= ngpts - 28; i += 4) {
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 24], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 25], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 26], 1, 3);
        __builtin_prefetch(cd + 2 * (int64_t)gmap[i + 27], 1, 3);
        const __m128d v0 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 0)), conj_mask);
        const __m128d v1 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 1)), conj_mask);
        const __m128d v2 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 2)), conj_mask);
        const __m128d v3 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 3)), conj_mask);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
      for (; i <= ngpts - 4; i += 4) {
        const __m128d v0 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 0)), conj_mask);
        const __m128d v1 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 1)), conj_mask);
        const __m128d v2 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 2)), conj_mask);
        const __m128d v3 = _mm_xor_pd(_mm_loadu_pd(pwd + 2 * (i + 3)), conj_mask);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 0], v0);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 1], v1);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 2], v2);
        _mm_storeu_pd(cd + 2 * (int64_t)gmap[i + 3], v3);
      }
    }
  }
#endif
  for (; i < ngpts; i++) {
    double v[2];
    memcpy(v, pwd + 2 * i, sizeof(v));
    if (negative) {
      v[1] = -v[1];
    }
    if (has_scale) {
      v[0] = scale * v[0];
      v[1] = scale * v[1];
    }
    memcpy(cd + 2 * (int64_t)gmap[i], v, sizeof(v));
  }
}

/*******************************************************************************
 * \brief Scatter one tile of rays into a yz plane using 1-based yz_lin offsets:
 *          tb_plane[yz_lin[k] - 1] = rr_seg[k]  for 0 <= k < len.
 ******************************************************************************/
void cp2k_rays_to_yz_tile_dp(const int64_t len, const int *restrict yz_lin,
                             const double _Complex *restrict rr_seg,
                             double _Complex *restrict tb_plane,
                             const int strictly_increasing) {
  if (len <= 0) {
    return;
  }
  if (strictly_increasing &&
      ((int64_t)yz_lin[len - 1] - (int64_t)yz_lin[0] == len - 1)) {
    memcpy(tb_plane + ((int64_t)yz_lin[0] - 1), rr_seg,
           (size_t)len * sizeof(double _Complex));
    return;
  }
  const double *src = (const double *)rr_seg;
  double *dst = (double *)tb_plane;
  int64_t k = 0;
#if defined(__SSE2__)
  for (; k <= len - 4; k += 4) {
    const __m128d v0 = _mm_loadu_pd(src + 2 * (k + 0));
    const __m128d v1 = _mm_loadu_pd(src + 2 * (k + 1));
    const __m128d v2 = _mm_loadu_pd(src + 2 * (k + 2));
    const __m128d v3 = _mm_loadu_pd(src + 2 * (k + 3));
    _mm_storeu_pd(dst + 2 * ((int64_t)yz_lin[k + 0] - 1), v0);
    _mm_storeu_pd(dst + 2 * ((int64_t)yz_lin[k + 1] - 1), v1);
    _mm_storeu_pd(dst + 2 * ((int64_t)yz_lin[k + 2] - 1), v2);
    _mm_storeu_pd(dst + 2 * ((int64_t)yz_lin[k + 3] - 1), v3);
  }
#endif
  for (; k < len; k++) {
    memcpy(dst + 2 * ((int64_t)yz_lin[k] - 1), src + 2 * k, 2 * sizeof(double));
  }
}

/*******************************************************************************
 * \brief Gather one tile of rays from a yz plane using 1-based yz_lin offsets:
 *          rr_seg[k] = tb_plane[yz_lin[k] - 1]  for 0 <= k < len.
 ******************************************************************************/
void cp2k_yz_to_rays_tile_dp(const int64_t len, const int *restrict yz_lin,
                             const double _Complex *restrict tb_plane,
                             double _Complex *restrict rr_seg,
                             const int strictly_increasing) {
  if (len <= 0) {
    return;
  }
  if (strictly_increasing &&
      ((int64_t)yz_lin[len - 1] - (int64_t)yz_lin[0] == len - 1)) {
    memcpy(rr_seg, tb_plane + ((int64_t)yz_lin[0] - 1),
           (size_t)len * sizeof(double _Complex));
    return;
  }
  const double *src = (const double *)tb_plane;
  double *dst = (double *)rr_seg;
  int64_t k = 0;
#if defined(__SSE2__)
  for (; k <= len - 4; k += 4) {
    const __m128d v0 = _mm_loadu_pd(src + 2 * ((int64_t)yz_lin[k + 0] - 1));
    const __m128d v1 = _mm_loadu_pd(src + 2 * ((int64_t)yz_lin[k + 1] - 1));
    const __m128d v2 = _mm_loadu_pd(src + 2 * ((int64_t)yz_lin[k + 2] - 1));
    const __m128d v3 = _mm_loadu_pd(src + 2 * ((int64_t)yz_lin[k + 3] - 1));
    _mm_storeu_pd(dst + 2 * (k + 0), v0);
    _mm_storeu_pd(dst + 2 * (k + 1), v1);
    _mm_storeu_pd(dst + 2 * (k + 2), v2);
    _mm_storeu_pd(dst + 2 * (k + 3), v3);
  }
#endif
  for (; k < len; k++) {
    memcpy(dst + 2 * k, src + 2 * ((int64_t)yz_lin[k] - 1), 2 * sizeof(double));
  }
}

static int cp2k_effective_access(const char *path, const int mode) {
#if defined(AT_EACCESS) && defined(AT_FDCWD)
  return faccessat(AT_FDCWD, path, mode, AT_EACCESS);
#else
  return access(path, mode);
#endif
}

/*******************************************************************************
 * \brief Check whether path can be opened for writing without creating it.
 ******************************************************************************/
int cp2k_path_can_write(const char *path) {
  if (path == NULL || path[0] == '\0') {
    return 0;
  }

  size_t cur_len = strlen(path);
  char *cur = (char *)malloc(cur_len + 1);
  if (cur == NULL) {
    return 0;
  }
  memcpy(cur, path, cur_len + 1);

  int ok = 0;
  const int max_hops = 40;
  for (int hop = 0; hop <= max_hops; hop++) {
    cur_len = strlen(cur);
    if (cur_len == 0 || cur[cur_len - 1] == '/') {
      ok = 0;
      break;
    }

    struct stat st;
    if (lstat(cur, &st) == 0) {
      if (S_ISLNK(st.st_mode)) {
        if (hop == max_hops) {
          ok = 0;
          break;
        }
        size_t cap = (st.st_size > 0 && (size_t)st.st_size < (size_t)65536)
                         ? ((size_t)st.st_size + 2)
                         : (size_t)256;
        char *link_buf = NULL;
        ssize_t nread = -1;
        for (;;) {
          char *tmp = (char *)realloc(link_buf, cap);
          if (tmp == NULL) {
            free(link_buf);
            link_buf = NULL;
            break;
          }
          link_buf = tmp;
          nread = readlink(cur, link_buf, cap - 1);
          if (nread < 0) {
            free(link_buf);
            link_buf = NULL;
            break;
          }
          if ((size_t)nread < cap - 1) {
            link_buf[nread] = '\0';
            break;
          }
          if (cap > ((size_t)1 << 20)) {
            free(link_buf);
            link_buf = NULL;
            break;
          }
          cap *= 2;
        }
        if (link_buf == NULL || nread == 0) {
          free(link_buf);
          ok = 0;
          break;
        }

        char *next = NULL;
        if (link_buf[0] == '/') {
          next = link_buf;
        } else {
          const char *slash = strrchr(cur, '/');
          if (slash == NULL) {
            next = link_buf;
          } else {
            const size_t prefix_len = (size_t)(slash - cur) + 1;
            const size_t target_len = (size_t)nread;
            next = (char *)malloc(prefix_len + target_len + 1);
            if (next != NULL) {
              memcpy(next, cur, prefix_len);
              memcpy(next + prefix_len, link_buf, target_len + 1);
            }
            free(link_buf);
          }
        }
        if (next == NULL) {
          ok = 0;
          break;
        }
        free(cur);
        cur = next;
        continue;
      }

      if (S_ISDIR(st.st_mode)) {
        ok = 0;
      } else {
        ok = (cp2k_effective_access(cur, W_OK) == 0) ? 1 : 0;
      }
      break;
    }

    if (errno != ENOENT) {
      ok = 0;
      break;
    }

    const char *slash = strrchr(cur, '/');
    const char *dir = ".";
    char *dir_buf = NULL;
    if (slash != NULL) {
      if (slash == cur) {
        dir = "/";
      } else {
        const size_t dir_len = (size_t)(slash - cur);
        dir_buf = (char *)malloc(dir_len + 1);
        if (dir_buf == NULL) {
          ok = 0;
          break;
        }
        memcpy(dir_buf, cur, dir_len);
        dir_buf[dir_len] = '\0';
        dir = dir_buf;
      }
    }

    struct stat dst;
    ok = (stat(dir, &dst) == 0 && S_ISDIR(dst.st_mode) &&
          cp2k_effective_access(dir, W_OK | X_OK) == 0)
             ? 1
             : 0;
    free(dir_buf);
    break;
  }

  free(cur);
  return ok;
}

// EOF
