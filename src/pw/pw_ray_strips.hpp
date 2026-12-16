/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 Fused 3D Slab <-> YZ-Plane Strip Transfer & XC Kernels         */
/*----------------------------------------------------------------------------*/
#ifndef PW_RAY_STRIPS_HPP
#define PW_RAY_STRIPS_HPP

#include "../common/cp2k_simd_math.hpp"
#include "pw_transpose.hpp"

#include <cmath>
#include <cstdint>

namespace cp2k::pw {

namespace detail {

#if defined(__AVX512F__)
[[gnu::always_inline]] inline __m512d
select_gt_pd(__m512d a, __m512d b, __m512d if_true, __m512d if_false) noexcept {
  const __mmask8 m = _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ);
  return _mm512_mask_blend_pd(m, if_false, if_true);
}
#elif defined(__AVX2__)
[[gnu::always_inline]] inline __m256d
select_gt_pd(__m256d a, __m256d b, __m256d if_true, __m256d if_false) noexcept {
  const __m256d m = _mm256_cmp_pd(a, b, _CMP_GT_OQ);
  return _mm256_blendv_pd(if_false, if_true, m);
}
#endif

// Generic fused forward pair strip shell (matches gen_pw_payloads.py).
// VecPairFn(int64_t roff, __m256d &va, __m256d &vb) for AVX-512 (4-wide),
// Vec2PairFn(int64_t roff, __m128d &va, __m128d &vb) for AVX2 (2-wide),
// ScalarPairFn(int64_t roff, double &re, double &im).
template <class VecPairFn, class ScalarPairFn>
inline void pair_yz_fw_strip_impl(int64_t nx_loc, int64_t ny, int64_t nz,
                                  int64_t x0, int64_t bx, int64_t ny_pad,
                                  double *__restrict__ c_pl, VecPairFn &&vec_fn,
                                  ScalarPairFn &&scalar_fn) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  const int64_t plane_d = 2 * nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;

#if defined(__AVX512F__)
  const int64_t bx_vec_end = (bx / 4) * 4;
  const int64_t ny_vec_end = (ny / 4) * 4;
  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += 4) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0 + b0;
      const int64_t z_pl = 2 * iz * ny_pad;
      for (int64_t iy = 0; iy < ny_vec_end; iy += 4) {
        __m256d va0, vb0, va1, vb1, va2, vb2, va3, vb3;
        vec_fn(zb + (iy + 0) * nx_loc, va0, vb0);
        vec_fn(zb + (iy + 1) * nx_loc, va1, vb1);
        vec_fn(zb + (iy + 2) * nx_loc, va2, vb2);
        vec_fn(zb + (iy + 3) * nx_loc, va3, vb3);
        __m512d r0 = pack_pair4_vals_to_zmm(va0, vb0);
        __m512d r1 = pack_pair4_vals_to_zmm(va1, vb1);
        __m512d r2 = pack_pair4_vals_to_zmm(va2, vb2);
        __m512d r3 = pack_pair4_vals_to_zmm(va3, vb3);
        transpose_4x4_c128_zmm(r0, r1, r2, r3);
        const int64_t off = z_pl + 2 * iy;
        _mm512_storeu_pd(c_pl + (b0 + 0) * plane_d + off, r0);
        _mm512_storeu_pd(c_pl + (b0 + 1) * plane_d + off, r1);
        _mm512_storeu_pd(c_pl + (b0 + 2) * plane_d + off, r2);
        _mm512_storeu_pd(c_pl + (b0 + 3) * plane_d + off, r3);
      }
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx_loc;
        const int64_t off = z_pl + 2 * iy;
        for (int64_t k = 0; k < 4; ++k) {
          double re = 0.0, im = 0.0;
          scalar_fn(roff + k, re, im);
          const int64_t doff = (b0 + k) * plane_d + off;
          c_pl[doff + 0] = re;
          c_pl[doff + 1] = im;
        }
      }
    }
  }
#elif defined(__AVX2__)
  (void)vec_fn;
  const int64_t bx_vec_end = (bx / 2) * 2;
  const int64_t ny_vec_end = (ny / 2) * 2;
  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += 2) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0 + b0;
      const int64_t z_pl = 2 * iz * ny_pad;
      for (int64_t iy = 0; iy < ny_vec_end; iy += 2) {
        double r0_re, r0_im, r1_re, r1_im, r2_re, r2_im, r3_re, r3_im;
        scalar_fn(zb + (iy + 0) * nx_loc + 0, r0_re, r0_im);
        scalar_fn(zb + (iy + 0) * nx_loc + 1, r1_re, r1_im);
        scalar_fn(zb + (iy + 1) * nx_loc + 0, r2_re, r2_im);
        scalar_fn(zb + (iy + 1) * nx_loc + 1, r3_re, r3_im);
        const int64_t off = z_pl + 2 * iy;
        double *d0 = c_pl + (b0 + 0) * plane_d + off;
        double *d1 = c_pl + (b0 + 1) * plane_d + off;
        d0[0] = r0_re;
        d0[1] = r0_im;
        d0[2] = r2_re;
        d0[3] = r2_im;
        d1[0] = r1_re;
        d1[1] = r1_im;
        d1[2] = r3_re;
        d1[3] = r3_im;
      }
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx_loc;
        const int64_t off = z_pl + 2 * iy;
        for (int64_t k = 0; k < 2; ++k) {
          double re = 0.0, im = 0.0;
          scalar_fn(roff + k, re, im);
          const int64_t doff = (b0 + k) * plane_d + off;
          c_pl[doff + 0] = re;
          c_pl[doff + 1] = im;
        }
      }
    }
  }
#else
  (void)vec_fn;
  const int64_t bx_vec_end = 0;
#endif

  for (int64_t iz = 0; iz < nz; ++iz) {
    const int64_t zb = iz * ny_nx + x0;
    const int64_t z_pl = 2 * iz * ny_pad;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t roff = zb + iy * nx_loc;
      const int64_t off = z_pl + 2 * iy;
      for (int64_t b = bx_vec_end; b < bx; ++b) {
        double re = 0.0, im = 0.0;
        scalar_fn(roff + b, re, im);
        const int64_t doff = b * plane_d + off;
        c_pl[doff + 0] = re;
        c_pl[doff + 1] = im;
      }
    }
  }
}

template <int Mode>
inline void pw_scatter_r3d_strip_impl(const double *__restrict__ r_pl,
                                      int64_t nx_loc, int64_t ny, int64_t nz,
                                      int64_t x0, int64_t bx, int64_t ny_pad,
                                      double scale,
                                      double *__restrict__ r3d) noexcept {
  const int64_t plane_sz = nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;

  auto store_scalar = [&](int64_t off, double val) noexcept {
    if constexpr (Mode == 2)
      r3d[off] += val;
    else if constexpr (Mode == 1)
      r3d[off] = val * scale;
    else
      r3d[off] = val;
  };

#if defined(__AVX512F__)
  constexpr int64_t kW = 8;
  const __m512d vscale = _mm512_set1_pd(scale);
#elif defined(__AVX2__)
  constexpr int64_t kW = 4;
  const __m256d vscale = _mm256_set1_pd(scale);
#else
  constexpr int64_t kW = 1;
#endif

  const int64_t bx_vec_end = (kW > 1) ? (bx / kW) * kW : 0;
  const int64_t ny_vec_end = (kW > 1) ? (ny / kW) * kW : 0;

  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += kW) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0 + b0;
      const int64_t z_pl = iz * ny_pad;
#if defined(__AVX512F__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 8) {
        const int64_t off = z_pl + iy;
        __m512d v0 = _mm512_loadu_pd(r_pl + (b0 + 0) * plane_sz + off);
        __m512d v1 = _mm512_loadu_pd(r_pl + (b0 + 1) * plane_sz + off);
        __m512d v2 = _mm512_loadu_pd(r_pl + (b0 + 2) * plane_sz + off);
        __m512d v3 = _mm512_loadu_pd(r_pl + (b0 + 3) * plane_sz + off);
        __m512d v4 = _mm512_loadu_pd(r_pl + (b0 + 4) * plane_sz + off);
        __m512d v5 = _mm512_loadu_pd(r_pl + (b0 + 5) * plane_sz + off);
        __m512d v6 = _mm512_loadu_pd(r_pl + (b0 + 6) * plane_sz + off);
        __m512d v7 = _mm512_loadu_pd(r_pl + (b0 + 7) * plane_sz + off);
        transpose_8x8_zmm(v0, v1, v2, v3, v4, v5, v6, v7);
        auto store_v = [&](int64_t k, __m512d val) noexcept {
          double *d = r3d + zb + (iy + k) * nx_loc;
          if constexpr (Mode == 2)
            _mm512_storeu_pd(d, _mm512_add_pd(_mm512_loadu_pd(d), val));
          else if constexpr (Mode == 1)
            _mm512_storeu_pd(d, _mm512_mul_pd(val, vscale));
          else
            _mm512_storeu_pd(d, val);
        };
        store_v(0, v0);
        store_v(1, v1);
        store_v(2, v2);
        store_v(3, v3);
        store_v(4, v4);
        store_v(5, v5);
        store_v(6, v6);
        store_v(7, v7);
      }
#elif defined(__AVX2__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 4) {
        const int64_t off = z_pl + iy;
        __m256d v0 = _mm256_loadu_pd(r_pl + (b0 + 0) * plane_sz + off);
        __m256d v1 = _mm256_loadu_pd(r_pl + (b0 + 1) * plane_sz + off);
        __m256d v2 = _mm256_loadu_pd(r_pl + (b0 + 2) * plane_sz + off);
        __m256d v3 = _mm256_loadu_pd(r_pl + (b0 + 3) * plane_sz + off);
        transpose_4x4_ymm(v0, v1, v2, v3);
        auto store_v = [&](int64_t k, __m256d val) noexcept {
          double *d = r3d + zb + (iy + k) * nx_loc;
          if constexpr (Mode == 2)
            _mm256_storeu_pd(d, _mm256_add_pd(_mm256_loadu_pd(d), val));
          else if constexpr (Mode == 1)
            _mm256_storeu_pd(d, _mm256_mul_pd(val, vscale));
          else
            _mm256_storeu_pd(d, val);
        };
        store_v(0, v0);
        store_v(1, v1);
        store_v(2, v2);
        store_v(3, v3);
      }
#endif
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx_loc;
        const int64_t off = z_pl + iy;
        for (int64_t k = 0; k < kW; ++k)
          store_scalar(roff + k, r_pl[(b0 + k) * plane_sz + off]);
      }
    }
  }

  for (int64_t b = bx_vec_end; b < bx; ++b) {
    const int64_t pb = b * plane_sz;
    const int64_t xb = x0 + b;
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + xb;
      const int64_t z_pl = pb + iz * ny_pad;
      for (int64_t iy = 0; iy < ny; ++iy)
        store_scalar(zb + iy * nx_loc, r_pl[z_pl + iy]);
    }
  }
}

template <bool IsFirst>
inline void pw_extract_r3d_strip_div_post_impl(
    double cut, double *__restrict__ dt, const double *__restrict__ nt,
    const double *__restrict__ drho, int64_t nx_loc, int64_t ny, int64_t nz,
    int64_t x0, int64_t bx, int64_t ny_pad,
    double *__restrict__ r_pl) noexcept {
  const int64_t plane_sz = nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;

  auto eval_s = [&](int64_t roff) noexcept -> double {
    double ft = dt[roff];
    if constexpr (IsFirst) {
      const double nv = nt[roff];
      const double den = std::isgreater(nv, cut) ? nv : cut;
      ft = (-ft) / den;
      dt[roff] = ft;
    }
    return ft * drho[roff];
  };

#if defined(__AVX512F__)
  constexpr int64_t kW = 8;
  const __m512d vcut = _mm512_set1_pd(cut);
  const __m512i vneg0_i = _mm512_castpd_si512(_mm512_set1_pd(-0.0));
#elif defined(__AVX2__)
  constexpr int64_t kW = 4;
  const __m256d vcut = _mm256_set1_pd(cut);
  const __m256d vneg0 = _mm256_set1_pd(-0.0);
#else
  constexpr int64_t kW = 1;
#endif

  const int64_t bx_vec_end = (kW > 1) ? (bx / kW) * kW : 0;
  const int64_t ny_vec_end = (kW > 1) ? (ny / kW) * kW : 0;

  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += kW) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0 + b0;
      const int64_t z_pl = iz * ny_pad;
#if defined(__AVX512F__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 8) {
        auto eval_v = [&](int64_t k) noexcept -> __m512d {
          const int64_t roff = zb + (iy + k) * nx_loc;
          __m512d vft = _mm512_loadu_pd(dt + roff);
          if constexpr (IsFirst) {
            const __m512d vn = _mm512_loadu_pd(nt + roff);
            const __m512d den = select_gt_pd(vn, vcut, vn, vcut);
            const __m512d neg_vft = _mm512_castsi512_pd(
                _mm512_xor_si512(_mm512_castpd_si512(vft), vneg0_i));
            vft = _mm512_div_pd(neg_vft, den);
            _mm512_storeu_pd(dt + roff, vft);
          }
          return _mm512_mul_pd(vft, _mm512_loadu_pd(drho + roff));
        };
        __m512d v0 = eval_v(0), v1 = eval_v(1), v2 = eval_v(2), v3 = eval_v(3);
        __m512d v4 = eval_v(4), v5 = eval_v(5), v6 = eval_v(6), v7 = eval_v(7);
        transpose_8x8_zmm(v0, v1, v2, v3, v4, v5, v6, v7);
        const int64_t off = z_pl + iy;
        _mm512_storeu_pd(r_pl + (b0 + 0) * plane_sz + off, v0);
        _mm512_storeu_pd(r_pl + (b0 + 1) * plane_sz + off, v1);
        _mm512_storeu_pd(r_pl + (b0 + 2) * plane_sz + off, v2);
        _mm512_storeu_pd(r_pl + (b0 + 3) * plane_sz + off, v3);
        _mm512_storeu_pd(r_pl + (b0 + 4) * plane_sz + off, v4);
        _mm512_storeu_pd(r_pl + (b0 + 5) * plane_sz + off, v5);
        _mm512_storeu_pd(r_pl + (b0 + 6) * plane_sz + off, v6);
        _mm512_storeu_pd(r_pl + (b0 + 7) * plane_sz + off, v7);
      }
#elif defined(__AVX2__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 4) {
        auto eval_v = [&](int64_t k) noexcept -> __m256d {
          const int64_t roff = zb + (iy + k) * nx_loc;
          __m256d vft = _mm256_loadu_pd(dt + roff);
          if constexpr (IsFirst) {
            const __m256d vn = _mm256_loadu_pd(nt + roff);
            const __m256d den = select_gt_pd(vn, vcut, vn, vcut);
            vft = _mm256_div_pd(_mm256_xor_pd(vft, vneg0), den);
            _mm256_storeu_pd(dt + roff, vft);
          }
          return _mm256_mul_pd(vft, _mm256_loadu_pd(drho + roff));
        };
        __m256d v0 = eval_v(0), v1 = eval_v(1), v2 = eval_v(2), v3 = eval_v(3);
        transpose_4x4_ymm(v0, v1, v2, v3);
        const int64_t off = z_pl + iy;
        _mm256_storeu_pd(r_pl + (b0 + 0) * plane_sz + off, v0);
        _mm256_storeu_pd(r_pl + (b0 + 1) * plane_sz + off, v1);
        _mm256_storeu_pd(r_pl + (b0 + 2) * plane_sz + off, v2);
        _mm256_storeu_pd(r_pl + (b0 + 3) * plane_sz + off, v3);
      }
#endif
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx_loc;
        const int64_t off = z_pl + iy;
        for (int64_t k = 0; k < kW; ++k)
          r_pl[(b0 + k) * plane_sz + off] = eval_s(roff + k);
      }
    }
  }

  for (int64_t b = bx_vec_end; b < bx; ++b) {
    const int64_t pb = b * plane_sz;
    const int64_t xb = x0 + b;
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + xb;
      const int64_t z_pl = pb + iz * ny_pad;
      for (int64_t iy = 0; iy < ny; ++iy)
        r_pl[z_pl + iy] = eval_s(zb + iy * nx_loc);
    }
  }
}

template <bool HasTot>
inline void pw_scatter_r3d_strip_grad_norm_impl(
    const double *__restrict__ r_pl, int64_t nx_loc, int64_t ny, int64_t nz,
    int64_t x0, int64_t bx, int64_t ny_pad, double *__restrict__ dz,
    const double *__restrict__ dx, const double *__restrict__ dy,
    double *__restrict__ norm_drho, double *__restrict__ tx,
    double *__restrict__ ty, double *__restrict__ tz) noexcept {
  const int64_t plane_sz = nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;

  auto store_s = [&](int64_t roff, double vz) noexcept {
    const double vx = dx[roff];
    const double vy = dy[roff];
    dz[roff] = vz;
    const double sq = (vx * vx + vy * vy) + vz * vz;
    norm_drho[roff] = std::sqrt(sq);
    if constexpr (HasTot) {
      tx[roff] = vx;
      ty[roff] = vy;
      tz[roff] = vz;
    }
  };

#if defined(__AVX512F__)
  constexpr int64_t kW = 8;
#elif defined(__AVX2__)
  constexpr int64_t kW = 4;
#else
  constexpr int64_t kW = 1;
#endif

  const int64_t bx_vec_end = (kW > 1) ? (bx / kW) * kW : 0;
  const int64_t ny_vec_end = (kW > 1) ? (ny / kW) * kW : 0;

  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += kW) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0 + b0;
      const int64_t z_pl = iz * ny_pad;
#if defined(__AVX512F__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 8) {
        const int64_t off = z_pl + iy;
        __m512d v0 = _mm512_loadu_pd(r_pl + (b0 + 0) * plane_sz + off);
        __m512d v1 = _mm512_loadu_pd(r_pl + (b0 + 1) * plane_sz + off);
        __m512d v2 = _mm512_loadu_pd(r_pl + (b0 + 2) * plane_sz + off);
        __m512d v3 = _mm512_loadu_pd(r_pl + (b0 + 3) * plane_sz + off);
        __m512d v4 = _mm512_loadu_pd(r_pl + (b0 + 4) * plane_sz + off);
        __m512d v5 = _mm512_loadu_pd(r_pl + (b0 + 5) * plane_sz + off);
        __m512d v6 = _mm512_loadu_pd(r_pl + (b0 + 6) * plane_sz + off);
        __m512d v7 = _mm512_loadu_pd(r_pl + (b0 + 7) * plane_sz + off);
        transpose_8x8_zmm(v0, v1, v2, v3, v4, v5, v6, v7);
        auto store_v = [&](int64_t k, __m512d vz) noexcept {
          const int64_t roff = zb + (iy + k) * nx_loc;
          const __m512d vx = _mm512_loadu_pd(dx + roff);
          const __m512d vy = _mm512_loadu_pd(dy + roff);
          _mm512_storeu_pd(dz + roff, vz);
          const __m512d sq = _mm512_fmadd_pd(
              vz, vz, _mm512_fmadd_pd(vy, vy, _mm512_mul_pd(vx, vx)));
          _mm512_storeu_pd(norm_drho + roff, _mm512_sqrt_pd(sq));
          if constexpr (HasTot) {
            _mm512_storeu_pd(tx + roff, vx);
            _mm512_storeu_pd(ty + roff, vy);
            _mm512_storeu_pd(tz + roff, vz);
          }
        };
        store_v(0, v0);
        store_v(1, v1);
        store_v(2, v2);
        store_v(3, v3);
        store_v(4, v4);
        store_v(5, v5);
        store_v(6, v6);
        store_v(7, v7);
      }
#elif defined(__AVX2__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 4) {
        const int64_t off = z_pl + iy;
        __m256d v0 = _mm256_loadu_pd(r_pl + (b0 + 0) * plane_sz + off);
        __m256d v1 = _mm256_loadu_pd(r_pl + (b0 + 1) * plane_sz + off);
        __m256d v2 = _mm256_loadu_pd(r_pl + (b0 + 2) * plane_sz + off);
        __m256d v3 = _mm256_loadu_pd(r_pl + (b0 + 3) * plane_sz + off);
        transpose_4x4_ymm(v0, v1, v2, v3);
        auto store_v = [&](int64_t k, __m256d vz) noexcept {
          const int64_t roff = zb + (iy + k) * nx_loc;
          const __m256d vx = _mm256_loadu_pd(dx + roff);
          const __m256d vy = _mm256_loadu_pd(dy + roff);
          _mm256_storeu_pd(dz + roff, vz);
          const __m256d sq = _mm256_add_pd(
              _mm256_add_pd(_mm256_mul_pd(vx, vx), _mm256_mul_pd(vy, vy)),
              _mm256_mul_pd(vz, vz));
          _mm256_storeu_pd(norm_drho + roff, _mm256_sqrt_pd(sq));
          if constexpr (HasTot) {
            _mm256_storeu_pd(tx + roff, vx);
            _mm256_storeu_pd(ty + roff, vy);
            _mm256_storeu_pd(tz + roff, vz);
          }
        };
        store_v(0, v0);
        store_v(1, v1);
        store_v(2, v2);
        store_v(3, v3);
      }
#endif
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx_loc;
        const int64_t off = z_pl + iy;
        for (int64_t k = 0; k < kW; ++k)
          store_s(roff + k, r_pl[(b0 + k) * plane_sz + off]);
      }
    }
  }

  for (int64_t b = bx_vec_end; b < bx; ++b) {
    const int64_t pb = b * plane_sz;
    const int64_t xb = x0 + b;
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + xb;
      const int64_t z_pl = pb + iz * ny_pad;
      for (int64_t iy = 0; iy < ny; ++iy)
        store_s(zb + iy * nx_loc, r_pl[z_pl + iy]);
    }
  }
}

template <bool IsFirst, bool HasTot>
#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("fp-contract=off")]]
#endif
inline void pw_xc_div_post_yz_fw_strip_impl(
    double cut, double *__restrict__ da, const double *__restrict__ na,
    double *__restrict__ db, const double *__restrict__ nb,
    double *__restrict__ dt, const double *__restrict__ nt,
    const double *__restrict__ dra, const double *__restrict__ drb,
    int64_t nx_loc, int64_t ny, int64_t nz, int64_t x0, int64_t bx,
    int64_t ny_pad, double *__restrict__ c_pl) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#if defined(__AVX512F__)
  const __m256d vcut = _mm256_set1_pd(cut);
  const __m256d vneg0 = _mm256_set1_pd(-0.0);
  auto upd_v = [&](double *__restrict__ d_buf,
                   const double *__restrict__ n_buf,
                   int64_t r) noexcept -> __m256d {
    __m256d vf0 = _mm256_loadu_pd(d_buf + r);
    if constexpr (IsFirst) {
      const __m256d vn = _mm256_loadu_pd(n_buf + r);
      const __m256d m = _mm256_cmp_pd(vn, vcut, _CMP_GT_OQ);
      const __m256d den = _mm256_blendv_pd(vcut, vn, m);
      vf0 = _mm256_div_pd(_mm256_xor_pd(vf0, vneg0), den);
      _mm256_storeu_pd(d_buf + r, vf0);
    }
    return vf0;
  };
  auto vec_fn = [&](int64_t r, __m256d &vre, __m256d &vim) noexcept {
    const __m256d vfa = upd_v(da, na, r);
    const __m256d vfb = upd_v(db, nb, r);
    const __m256d vva = _mm256_loadu_pd(dra + r);
    const __m256d vvb = _mm256_loadu_pd(drb + r);
    vre = _mm256_mul_pd(vfa, vva);
    vim = _mm256_mul_pd(vfb, vvb);
    if constexpr (HasTot) {
      const __m256d vft = upd_v(dt, nt, r);
      const __m256d vtt = _mm256_mul_pd(vft, _mm256_add_pd(vva, vvb));
      vre = _mm256_add_pd(vre, vtt);
      vim = _mm256_add_pd(vim, vtt);
    }
  };
#else
  struct DummyVecFn {};
  DummyVecFn vec_fn{};
#endif

  auto upd_s = [&](double *__restrict__ d_buf,
                   const double *__restrict__ n_buf,
                   int64_t r) noexcept -> double {
    double fv = d_buf[r];
    if constexpr (IsFirst) {
      const double nv = n_buf[r];
      const double den = std::isgreater(nv, cut) ? nv : cut;
      fv = (-fv) / den;
      d_buf[r] = fv;
    }
    return fv;
  };
  auto scalar_fn = [&](int64_t r, double &re, double &im) noexcept {
    const double fa = upd_s(da, na, r);
    const double fb = upd_s(db, nb, r);
    const double va = dra[r];
    const double vb = drb[r];
    re = fa * va;
    im = fb * vb;
    if constexpr (HasTot) {
      const double ft = upd_s(dt, nt, r);
      const double tt = ft * (va + vb);
      re += tt;
      im += tt;
    }
  };

  pair_yz_fw_strip_impl(nx_loc, ny, nz, x0, bx, ny_pad, c_pl, vec_fn,
                        scalar_fn);
}

template <bool AddMode>
inline void pw_pair_yz_bw_strip_impl(const double *__restrict__ c_pl,
                                     int64_t nx_loc, int64_t ny, int64_t nz,
                                     int64_t x0, int64_t bx, int64_t ny_pad,
                                     double *__restrict__ out_a,
                                     double *__restrict__ out_b) noexcept {
  const int64_t plane_d = 2 * nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;

  auto store_pair_s = [&](int64_t roff, double re, double im) noexcept {
    if constexpr (AddMode) {
      out_a[roff] += re;
      out_b[roff] += im;
    } else {
      out_a[roff] = re;
      out_b[roff] = im;
    }
  };

#if defined(__AVX512F__)
  const int64_t bx_vec_end = (bx / 4) * 4;
  const int64_t ny_vec_end = (ny / 4) * 4;
  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += 4) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0 + b0;
      const int64_t z_pl = 2 * iz * ny_pad;
      for (int64_t iy = 0; iy < ny_vec_end; iy += 4) {
        const int64_t off = z_pl + 2 * iy;
        __m512d r0 = _mm512_loadu_pd(c_pl + (b0 + 0) * plane_d + off);
        __m512d r1 = _mm512_loadu_pd(c_pl + (b0 + 1) * plane_d + off);
        __m512d r2 = _mm512_loadu_pd(c_pl + (b0 + 2) * plane_d + off);
        __m512d r3 = _mm512_loadu_pd(c_pl + (b0 + 3) * plane_d + off);
        transpose_4x4_c128_zmm(r0, r1, r2, r3);
        store_zmm_to_pair4<AddMode>(r0, out_a + zb + (iy + 0) * nx_loc,
                                    out_b + zb + (iy + 0) * nx_loc);
        store_zmm_to_pair4<AddMode>(r1, out_a + zb + (iy + 1) * nx_loc,
                                    out_b + zb + (iy + 1) * nx_loc);
        store_zmm_to_pair4<AddMode>(r2, out_a + zb + (iy + 2) * nx_loc,
                                    out_b + zb + (iy + 2) * nx_loc);
        store_zmm_to_pair4<AddMode>(r3, out_a + zb + (iy + 3) * nx_loc,
                                    out_b + zb + (iy + 3) * nx_loc);
      }
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx_loc;
        const int64_t off = z_pl + 2 * iy;
        for (int64_t k = 0; k < 4; ++k) {
          const int64_t soff = (b0 + k) * plane_d + off;
          store_pair_s(roff + k, c_pl[soff + 0], c_pl[soff + 1]);
        }
      }
    }
  }
#elif defined(__AVX2__)
  const int64_t bx_vec_end = (bx / 2) * 2;
  const int64_t ny_vec_end = (ny / 2) * 2;
  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += 2) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0 + b0;
      const int64_t z_pl = 2 * iz * ny_pad;
      for (int64_t iy = 0; iy < ny_vec_end; iy += 2) {
        const int64_t off = z_pl + 2 * iy;
        const double *s0 = c_pl + (b0 + 0) * plane_d + off;
        const double *s1 = c_pl + (b0 + 1) * plane_d + off;
        const int64_t r0 = zb + (iy + 0) * nx_loc;
        const int64_t r1 = zb + (iy + 1) * nx_loc;
        store_pair_s(r0 + 0, s0[0], s0[1]);
        store_pair_s(r0 + 1, s1[0], s1[1]);
        store_pair_s(r1 + 0, s0[2], s0[3]);
        store_pair_s(r1 + 1, s1[2], s1[3]);
      }
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx_loc;
        const int64_t off = z_pl + 2 * iy;
        for (int64_t k = 0; k < 2; ++k) {
          const int64_t soff = (b0 + k) * plane_d + off;
          store_pair_s(roff + k, c_pl[soff + 0], c_pl[soff + 1]);
        }
      }
    }
  }
#else
  const int64_t bx_vec_end = 0;
#endif

  for (int64_t iz = 0; iz < nz; ++iz) {
    const int64_t zb = iz * ny_nx + x0;
    const int64_t z_pl = 2 * iz * ny_pad;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t roff = zb + iy * nx_loc;
      const int64_t off = z_pl + 2 * iy;
      for (int64_t b = bx_vec_end; b < bx; ++b) {
        const int64_t soff = b * plane_d + off;
        store_pair_s(roff + b, c_pl[soff + 0], c_pl[soff + 1]);
      }
    }
  }
}

} // namespace detail

/* ============================================================================
 * 1. Real 3D Slab <-> YZ Plane Strip Kernels
 * ============================================================================
 */
inline void pw_extract_r3d_strip(const double *__restrict__ r3d, int64_t nx_loc,
                                 int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                                 int64_t ny_pad,
                                 double *__restrict__ r_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  const int64_t plane_sz = nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;

#if defined(__AVX512F__)
  constexpr int64_t kW = 8;
#elif defined(__AVX2__)
  constexpr int64_t kW = 4;
#else
  constexpr int64_t kW = 1;
#endif

  const int64_t bx_vec_end = (kW > 1) ? (bx / kW) * kW : 0;
  const int64_t ny_vec_end = (kW > 1) ? (ny / kW) * kW : 0;

  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += kW) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + x0 + b0;
      const int64_t z_pl = iz * ny_pad;
#if defined(__AVX512F__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 8) {
        __m512d v0 = _mm512_loadu_pd(r3d + zb + (iy + 0) * nx_loc);
        __m512d v1 = _mm512_loadu_pd(r3d + zb + (iy + 1) * nx_loc);
        __m512d v2 = _mm512_loadu_pd(r3d + zb + (iy + 2) * nx_loc);
        __m512d v3 = _mm512_loadu_pd(r3d + zb + (iy + 3) * nx_loc);
        __m512d v4 = _mm512_loadu_pd(r3d + zb + (iy + 4) * nx_loc);
        __m512d v5 = _mm512_loadu_pd(r3d + zb + (iy + 5) * nx_loc);
        __m512d v6 = _mm512_loadu_pd(r3d + zb + (iy + 6) * nx_loc);
        __m512d v7 = _mm512_loadu_pd(r3d + zb + (iy + 7) * nx_loc);
        detail::transpose_8x8_zmm(v0, v1, v2, v3, v4, v5, v6, v7);
        const int64_t off = z_pl + iy;
        _mm512_storeu_pd(r_pl + (b0 + 0) * plane_sz + off, v0);
        _mm512_storeu_pd(r_pl + (b0 + 1) * plane_sz + off, v1);
        _mm512_storeu_pd(r_pl + (b0 + 2) * plane_sz + off, v2);
        _mm512_storeu_pd(r_pl + (b0 + 3) * plane_sz + off, v3);
        _mm512_storeu_pd(r_pl + (b0 + 4) * plane_sz + off, v4);
        _mm512_storeu_pd(r_pl + (b0 + 5) * plane_sz + off, v5);
        _mm512_storeu_pd(r_pl + (b0 + 6) * plane_sz + off, v6);
        _mm512_storeu_pd(r_pl + (b0 + 7) * plane_sz + off, v7);
      }
#elif defined(__AVX2__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 4) {
        __m256d v0 = _mm256_loadu_pd(r3d + zb + (iy + 0) * nx_loc);
        __m256d v1 = _mm256_loadu_pd(r3d + zb + (iy + 1) * nx_loc);
        __m256d v2 = _mm256_loadu_pd(r3d + zb + (iy + 2) * nx_loc);
        __m256d v3 = _mm256_loadu_pd(r3d + zb + (iy + 3) * nx_loc);
        detail::transpose_4x4_ymm(v0, v1, v2, v3);
        const int64_t off = z_pl + iy;
        _mm256_storeu_pd(r_pl + (b0 + 0) * plane_sz + off, v0);
        _mm256_storeu_pd(r_pl + (b0 + 1) * plane_sz + off, v1);
        _mm256_storeu_pd(r_pl + (b0 + 2) * plane_sz + off, v2);
        _mm256_storeu_pd(r_pl + (b0 + 3) * plane_sz + off, v3);
      }
#endif
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx_loc;
        const int64_t off = z_pl + iy;
        for (int64_t k = 0; k < kW; ++k)
          r_pl[(b0 + k) * plane_sz + off] = r3d[roff + k];
      }
    }
  }

  for (int64_t b = bx_vec_end; b < bx; ++b) {
    const int64_t pb = b * plane_sz;
    const int64_t xb = x0 + b;
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = iz * ny_nx + xb;
      const int64_t z_pl = pb + iz * ny_pad;
      for (int64_t iy = 0; iy < ny; ++iy)
        r_pl[z_pl + iy] = r3d[zb + iy * nx_loc];
    }
  }
}

inline void pw_scatter_r3d_strip(const double *__restrict__ r_pl,
                                 int64_t nx_loc, int64_t ny, int64_t nz,
                                 int64_t x0, int64_t bx, int64_t ny_pad,
                                 double scale, int32_t mode,
                                 double *__restrict__ r3d) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (mode == 2)
    detail::pw_scatter_r3d_strip_impl<2>(r_pl, nx_loc, ny, nz, x0, bx, ny_pad,
                                         scale, r3d);
  else if (mode == 1)
    detail::pw_scatter_r3d_strip_impl<1>(r_pl, nx_loc, ny, nz, x0, bx, ny_pad,
                                         scale, r3d);
  else
    detail::pw_scatter_r3d_strip_impl<0>(r_pl, nx_loc, ny, nz, x0, bx, ny_pad,
                                         scale, r3d);
}

inline void pw_extract_r3d_strip_div_post(
    int32_t is_first, double cut, double *__restrict__ dt,
    const double *__restrict__ nt, const double *__restrict__ drho,
    int64_t nx_loc, int64_t ny, int64_t nz, int64_t x0, int64_t bx,
    int64_t ny_pad, double *__restrict__ r_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (is_first != 0)
    detail::pw_extract_r3d_strip_div_post_impl<true>(
        cut, dt, nt, drho, nx_loc, ny, nz, x0, bx, ny_pad, r_pl);
  else
    detail::pw_extract_r3d_strip_div_post_impl<false>(
        cut, dt, nt, drho, nx_loc, ny, nz, x0, bx, ny_pad, r_pl);
}

inline void pw_scatter_r3d_strip_grad_norm(
    const double *__restrict__ r_pl, int64_t nx_loc, int64_t ny, int64_t nz,
    int64_t x0, int64_t bx, int64_t ny_pad, double *__restrict__ dz,
    const double *__restrict__ dx, const double *__restrict__ dy,
    double *__restrict__ norm_drho, int32_t has_tot, double *__restrict__ tx,
    double *__restrict__ ty, double *__restrict__ tz) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (has_tot != 0)
    detail::pw_scatter_r3d_strip_grad_norm_impl<true>(
        r_pl, nx_loc, ny, nz, x0, bx, ny_pad, dz, dx, dy, norm_drho, tx, ty,
        tz);
  else
    detail::pw_scatter_r3d_strip_grad_norm_impl<false>(
        r_pl, nx_loc, ny, nz, x0, bx, ny_pad, dz, dx, dy, norm_drho, tx, ty,
        tz);
}

/* ============================================================================
 * 2. Complex 3D Slab <-> YZ Plane Strip Kernels
 * ============================================================================
 */
inline void pw_extract_c3d_strip(const double *__restrict__ c3d, int64_t nx_loc,
                                 int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                                 int64_t ny_pad,
                                 double *__restrict__ c_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  const int64_t plane_d = 2 * nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;
  const int64_t nx2 = 2 * nx_loc;

#if defined(__AVX512F__)
  constexpr int64_t kW = 4;
#elif defined(__AVX2__)
  constexpr int64_t kW = 2;
#else
  constexpr int64_t kW = 1;
#endif

  const int64_t bx_vec_end = (kW > 1) ? (bx / kW) * kW : 0;
  const int64_t ny_vec_end = (kW > 1) ? (ny / kW) * kW : 0;

  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += kW) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = 2 * (iz * ny_nx + x0 + b0);
      const int64_t z_pl = 2 * iz * ny_pad;
#if defined(__AVX512F__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 4) {
        __m512d v0 = _mm512_loadu_pd(c3d + zb + (iy + 0) * nx2);
        __m512d v1 = _mm512_loadu_pd(c3d + zb + (iy + 1) * nx2);
        __m512d v2 = _mm512_loadu_pd(c3d + zb + (iy + 2) * nx2);
        __m512d v3 = _mm512_loadu_pd(c3d + zb + (iy + 3) * nx2);
        detail::transpose_4x4_c128_zmm(v0, v1, v2, v3);
        const int64_t off = z_pl + 2 * iy;
        _mm512_storeu_pd(c_pl + (b0 + 0) * plane_d + off, v0);
        _mm512_storeu_pd(c_pl + (b0 + 1) * plane_d + off, v1);
        _mm512_storeu_pd(c_pl + (b0 + 2) * plane_d + off, v2);
        _mm512_storeu_pd(c_pl + (b0 + 3) * plane_d + off, v3);
      }
#elif defined(__AVX2__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 2) {
        __m256d v0 = _mm256_loadu_pd(c3d + zb + (iy + 0) * nx2);
        __m256d v1 = _mm256_loadu_pd(c3d + zb + (iy + 1) * nx2);
        detail::transpose_2x2_c128_ymm(v0, v1);
        const int64_t off = z_pl + 2 * iy;
        _mm256_storeu_pd(c_pl + (b0 + 0) * plane_d + off, v0);
        _mm256_storeu_pd(c_pl + (b0 + 1) * plane_d + off, v1);
      }
#endif
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx2;
        const int64_t off = z_pl + 2 * iy;
        for (int64_t k = 0; k < kW; ++k) {
          const int64_t doff = (b0 + k) * plane_d + off;
          c_pl[doff + 0] = c3d[roff + 2 * k + 0];
          c_pl[doff + 1] = c3d[roff + 2 * k + 1];
        }
      }
    }
  }

  for (int64_t iz = 0; iz < nz; ++iz) {
    const int64_t zb = 2 * (iz * ny_nx + x0);
    const int64_t z_pl = 2 * iz * ny_pad;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t roff = zb + iy * nx2;
      const int64_t off = z_pl + 2 * iy;
      for (int64_t b = bx_vec_end; b < bx; ++b) {
        const int64_t doff = b * plane_d + off;
        c_pl[doff + 0] = c3d[roff + 2 * b + 0];
        c_pl[doff + 1] = c3d[roff + 2 * b + 1];
      }
    }
  }
}

inline void pw_scatter_c3d_strip(const double *__restrict__ c_pl,
                                 int64_t nx_loc, int64_t ny, int64_t nz,
                                 int64_t x0, int64_t bx, int64_t ny_pad,
                                 double *__restrict__ c3d) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  const int64_t plane_d = 2 * nz * ny_pad;
  const int64_t ny_nx = ny * nx_loc;
  const int64_t nx2 = 2 * nx_loc;

#if defined(__AVX512F__)
  constexpr int64_t kW = 4;
#elif defined(__AVX2__)
  constexpr int64_t kW = 2;
#else
  constexpr int64_t kW = 1;
#endif

  const int64_t bx_vec_end = (kW > 1) ? (bx / kW) * kW : 0;
  const int64_t ny_vec_end = (kW > 1) ? (ny / kW) * kW : 0;

  for (int64_t b0 = 0; b0 < bx_vec_end; b0 += kW) {
    for (int64_t iz = 0; iz < nz; ++iz) {
      const int64_t zb = 2 * (iz * ny_nx + x0 + b0);
      const int64_t z_pl = 2 * iz * ny_pad;
#if defined(__AVX512F__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 4) {
        const int64_t off = z_pl + 2 * iy;
        __m512d v0 = _mm512_loadu_pd(c_pl + (b0 + 0) * plane_d + off);
        __m512d v1 = _mm512_loadu_pd(c_pl + (b0 + 1) * plane_d + off);
        __m512d v2 = _mm512_loadu_pd(c_pl + (b0 + 2) * plane_d + off);
        __m512d v3 = _mm512_loadu_pd(c_pl + (b0 + 3) * plane_d + off);
        detail::transpose_4x4_c128_zmm(v0, v1, v2, v3);
        _mm512_storeu_pd(c3d + zb + (iy + 0) * nx2, v0);
        _mm512_storeu_pd(c3d + zb + (iy + 1) * nx2, v1);
        _mm512_storeu_pd(c3d + zb + (iy + 2) * nx2, v2);
        _mm512_storeu_pd(c3d + zb + (iy + 3) * nx2, v3);
      }
#elif defined(__AVX2__)
      for (int64_t iy = 0; iy < ny_vec_end; iy += 2) {
        const int64_t off = z_pl + 2 * iy;
        __m256d v0 = _mm256_loadu_pd(c_pl + (b0 + 0) * plane_d + off);
        __m256d v1 = _mm256_loadu_pd(c_pl + (b0 + 1) * plane_d + off);
        detail::transpose_2x2_c128_ymm(v0, v1);
        _mm256_storeu_pd(c3d + zb + (iy + 0) * nx2, v0);
        _mm256_storeu_pd(c3d + zb + (iy + 1) * nx2, v1);
      }
#endif
      for (int64_t iy = ny_vec_end; iy < ny; ++iy) {
        const int64_t roff = zb + iy * nx2;
        const int64_t off = z_pl + 2 * iy;
        for (int64_t k = 0; k < kW; ++k) {
          const int64_t soff = (b0 + k) * plane_d + off;
          c3d[roff + 2 * k + 0] = c_pl[soff + 0];
          c3d[roff + 2 * k + 1] = c_pl[soff + 1];
        }
      }
    }
  }

  for (int64_t iz = 0; iz < nz; ++iz) {
    const int64_t zb = 2 * (iz * ny_nx + x0);
    const int64_t z_pl = 2 * iz * ny_pad;
    for (int64_t iy = 0; iy < ny; ++iy) {
      const int64_t roff = zb + iy * nx2;
      const int64_t off = z_pl + 2 * iy;
      for (int64_t b = bx_vec_end; b < bx; ++b) {
        const int64_t soff = b * plane_d + off;
        c3d[roff + 2 * b + 0] = c_pl[soff + 0];
        c3d[roff + 2 * b + 1] = c_pl[soff + 1];
      }
    }
  }
}

/* ============================================================================
 * 3. Spin-Paired UKS Ray-Space XC Strip Kernels
 * ============================================================================
 */
inline void pw_pair_yz_fw_strip(const double *__restrict__ a,
                                const double *__restrict__ b, double sa,
                                double sb, int64_t nx_loc, int64_t ny,
                                int64_t nz, int64_t x0, int64_t bx,
                                int64_t ny_pad,
                                double *__restrict__ c_pl) noexcept {
#if defined(__AVX512F__)
  const __m256d vsa = _mm256_set1_pd(sa);
  const __m256d vsb = _mm256_set1_pd(sb);
  auto vec_fn = [&](int64_t r, __m256d &va, __m256d &vb) noexcept {
    va = _mm256_mul_pd(_mm256_loadu_pd(a + r), vsa);
    vb = _mm256_mul_pd(_mm256_loadu_pd(b + r), vsb);
  };
#else
  struct DummyVecFn {};
  DummyVecFn vec_fn{};
#endif
  auto scalar_fn = [&](int64_t r, double &re, double &im) noexcept {
    re = a[r] * sa;
    im = b[r] * sb;
  };
  detail::pair_yz_fw_strip_impl(nx_loc, ny, nz, x0, bx, ny_pad, c_pl, vec_fn,
                                scalar_fn);
}

inline void pw_pair_scaled_yz_fw_strip(
    const double *__restrict__ a, const double *__restrict__ b,
    const double *__restrict__ scale_a, const double *__restrict__ scale_b,
    double sa, double sb, int64_t nx_loc, int64_t ny, int64_t nz, int64_t x0,
    int64_t bx, int64_t ny_pad, double *__restrict__ c_pl) noexcept {
#if defined(__AVX512F__)
  const __m256d vsa = _mm256_set1_pd(sa);
  const __m256d vsb = _mm256_set1_pd(sb);
  auto vec_fn = [&](int64_t r, __m256d &va, __m256d &vb) noexcept {
    va = _mm256_mul_pd(
        vsa, _mm256_mul_pd(_mm256_loadu_pd(scale_a + r), _mm256_loadu_pd(a + r)));
    vb = _mm256_mul_pd(
        vsb, _mm256_mul_pd(_mm256_loadu_pd(scale_b + r), _mm256_loadu_pd(b + r)));
  };
#else
  struct DummyVecFn {};
  DummyVecFn vec_fn{};
#endif
  auto scalar_fn = [&](int64_t r, double &re, double &im) noexcept {
    re = sa * (scale_a[r] * a[r]);
    im = sb * (scale_b[r] * b[r]);
  };
  detail::pair_yz_fw_strip_impl(nx_loc, ny, nz, x0, bx, ny_pad, c_pl, vec_fn,
                                scalar_fn);
}

inline void pw_xc_div_post_yz_fw_strip(
    int32_t is_first, int32_t has_tot, double cut, double *__restrict__ da,
    const double *__restrict__ na, double *__restrict__ db,
    const double *__restrict__ nb, double *__restrict__ dt,
    const double *__restrict__ nt, const double *__restrict__ dra,
    const double *__restrict__ drb, int64_t nx_loc, int64_t ny, int64_t nz,
    int64_t x0, int64_t bx, int64_t ny_pad,
    double *__restrict__ c_pl) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (is_first != 0) {
    if (has_tot != 0)
      detail::pw_xc_div_post_yz_fw_strip_impl<true, true>(
          cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, bx, ny_pad,
          c_pl);
    else
      detail::pw_xc_div_post_yz_fw_strip_impl<true, false>(
          cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, bx, ny_pad,
          c_pl);
  } else {
    if (has_tot != 0)
      detail::pw_xc_div_post_yz_fw_strip_impl<false, true>(
          cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, bx, ny_pad,
          c_pl);
    else
      detail::pw_xc_div_post_yz_fw_strip_impl<false, false>(
          cut, da, na, db, nb, dt, nt, dra, drb, nx_loc, ny, nz, x0, bx, ny_pad,
          c_pl);
  }
}

inline void pw_pair_yz_bw_strip(const double *__restrict__ c_pl, int64_t nx_loc,
                                int64_t ny, int64_t nz, int64_t x0, int64_t bx,
                                int64_t ny_pad, int32_t add_mode,
                                double *__restrict__ out_a,
                                double *__restrict__ out_b) noexcept {
  if (nx_loc <= 0 || ny <= 0 || nz <= 0 || bx <= 0)
    return;
  if (add_mode != 0)
    detail::pw_pair_yz_bw_strip_impl<true>(c_pl, nx_loc, ny, nz, x0, bx, ny_pad,
                                           out_a, out_b);
  else
    detail::pw_pair_yz_bw_strip_impl<false>(c_pl, nx_loc, ny, nz, x0, bx,
                                            ny_pad, out_a, out_b);
}

} // namespace cp2k::pw

#endif // PW_RAY_STRIPS_HPP
