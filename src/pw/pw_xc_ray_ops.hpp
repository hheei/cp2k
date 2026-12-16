/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Register-hot XC ray-space strip helpers (RKS gradient norm & divergence   */
/*  post-scale fused directly with 8x8 AVX-512 strip transposes).             */
/*----------------------------------------------------------------------------*/
#pragma once

#include "../common/cp2k_simd_transpose.h"

#include <cmath>
#include <cstdint>

namespace cp2k::pw::xc_ray {

/* Fused RKS divergence pack: on is_first, overwrites dt <- -dt/max(nt,cut),
 * then computes dt * drho and transposes directly into 8-plane R2C r_pl_buf. */
inline void extract_r3d_strip_div_post(int32_t is_first, double drho_cutoff,
                                       double *dt, const double *nt,
                                       const double *drho, int32_t nx_loc,
                                       int32_t ny, int32_t nz, int32_t x0,
                                       int32_t bx, int32_t ny_pad,
                                       double *r_pl_buf) noexcept {
  const int64_t plane_sz = static_cast<int64_t>(nz) * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    const __m512d vcut = _mm512_set1_pd(drho_cutoff);
    const __m512i vsign = _mm512_castpd_si512(_mm512_set1_pd(-0.0));
    double *dsts[8];
    for (int b = 0; b < 8; ++b)
      dsts[b] = r_pl_buf + static_cast<int64_t>(b) * plane_sz;
    for (int32_t iz = 0; iz < nz; ++iz) {
      const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        __m512d r[8];
        for (int m = 0; m < 8; ++m) {
          const int64_t roff = zoff + static_cast<int64_t>(iy + m) * nx_loc;
          __m512d vft = _mm512_loadu_pd(dt + roff);
          if (is_first) {
            const __m512d neg_vft = _mm512_castsi512_pd(
                _mm512_xor_si512(_mm512_castpd_si512(vft), vsign));
            vft = _mm512_div_pd(
                neg_vft, _mm512_max_pd(_mm512_loadu_pd(nt + roff), vcut));
            _mm512_storeu_pd(dt + roff, vft);
          }
          r[m] = _mm512_mul_pd(vft, _mm512_loadu_pd(drho + roff));
        }
        cp2k_transpose_8x8_zmm(&r[0], &r[1], &r[2], &r[3], &r[4], &r[5], &r[6],
                               &r[7]);
        const int64_t off = static_cast<int64_t>(iz) * ny_pad + iy;
        for (int b = 0; b < 8; ++b)
          _mm512_storeu_pd(dsts[b] + off, r[b]);
      }
      for (; iy < ny; ++iy) {
        const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
        const int64_t off = static_cast<int64_t>(iz) * ny_pad + iy;
        for (int b = 0; b < 8; ++b) {
          double ft = dt[roff + b];
          if (is_first) {
            const double nv = nt[roff + b];
            ft = -ft / ((nv > drho_cutoff) ? nv : drho_cutoff);
            dt[roff + b] = ft;
          }
          dsts[b][off] = ft * drho[roff + b];
        }
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; ++iy) {
      const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
      for (int32_t b = 0; b < bx; ++b) {
        double ft = dt[roff + b];
        if (is_first) {
          const double nv = nt[roff + b];
          ft = -ft / ((nv > drho_cutoff) ? nv : drho_cutoff);
          dt[roff + b] = ft;
        }
        r_pl_buf[static_cast<int64_t>(b) * plane_sz +
                 static_cast<int64_t>(iz) * ny_pad + iy] = ft * drho[roff + b];
      }
    }
  }
}

/* Fused RKS 3rd gradient unpack: writes dz AND computes norm_drho =
 * sqrt(dx^2+dy^2+dz^2) (+ optional drho_tot copy) while dz is register-hot. */
inline void scatter_r3d_strip_grad_norm(double *r_pl_buf, int32_t nx_loc,
                                        int32_t ny, int32_t nz, int32_t x0,
                                        int32_t bx, int32_t ny_pad, double *dz,
                                        const double *dx, const double *dy,
                                        double *norm_drho, int32_t has_tot,
                                        double *tx, double *ty,
                                        double *tz) noexcept {
  const int64_t plane_sz = static_cast<int64_t>(nz) * ny_pad;
#if defined(__AVX512F__)
  if (bx == 8) {
    double *srcs[8];
    for (int b = 0; b < 8; ++b)
      srcs[b] = r_pl_buf + static_cast<int64_t>(b) * plane_sz;
    for (int32_t iz = 0; iz < nz; ++iz) {
      const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
      int32_t iy = 0;
      for (; iy + 8 <= ny; iy += 8) {
        const int64_t off = static_cast<int64_t>(iz) * ny_pad + iy;
        __m512d r[8];
        for (int b = 0; b < 8; ++b)
          r[b] = _mm512_loadu_pd(srcs[b] + off);
        cp2k_transpose_8x8_zmm(&r[0], &r[1], &r[2], &r[3], &r[4], &r[5], &r[6],
                               &r[7]);
        for (int m = 0; m < 8; ++m) {
          const int64_t roff = zoff + static_cast<int64_t>(iy + m) * nx_loc;
          const __m512d vz = r[m];
          const __m512d vx = _mm512_loadu_pd(dx + roff);
          const __m512d vy = _mm512_loadu_pd(dy + roff);
          _mm512_storeu_pd(dz + roff, vz);
          const __m512d sq = _mm512_fmadd_pd(
              vz, vz, _mm512_fmadd_pd(vy, vy, _mm512_mul_pd(vx, vx)));
          _mm512_storeu_pd(norm_drho + roff, _mm512_sqrt_pd(sq));
          if (has_tot) {
            _mm512_storeu_pd(tx + roff, vx);
            _mm512_storeu_pd(ty + roff, vy);
            _mm512_storeu_pd(tz + roff, vz);
          }
        }
      }
      for (; iy < ny; ++iy) {
        const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
        const int64_t off = static_cast<int64_t>(iz) * ny_pad + iy;
        for (int b = 0; b < 8; ++b) {
          const double vx = dx[roff + b], vy = dy[roff + b], vz = srcs[b][off];
          dz[roff + b] = vz;
          norm_drho[roff + b] = std::sqrt(vx * vx + vy * vy + vz * vz);
          if (has_tot) {
            tx[roff + b] = vx;
            ty[roff + b] = vy;
            tz[roff + b] = vz;
          }
        }
      }
    }
    return;
  }
#endif
  for (int32_t iz = 0; iz < nz; ++iz) {
    const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
    for (int32_t iy = 0; iy < ny; ++iy) {
      const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
      for (int32_t b = 0; b < bx; ++b) {
        const double vx = dx[roff + b], vy = dy[roff + b];
        const double vz = r_pl_buf[static_cast<int64_t>(b) * plane_sz +
                                   static_cast<int64_t>(iz) * ny_pad + iy];
        dz[roff + b] = vz;
        norm_drho[roff + b] = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (has_tot) {
          tx[roff + b] = vx;
          ty[roff + b] = vy;
          tz[roff + b] = vz;
        }
      }
    }
  }
}

} // namespace cp2k::pw::xc_ray
