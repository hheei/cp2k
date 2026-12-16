/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  CP2K CPU Grid — Pure C++20 Factorized Collocate/Integrate Kernels         */
/*  Zero heap allocations, constexpr LUTs, fixed stack scratch (zero VLAs).   */
/*  Replaces 35 AOT MLIR Grid kernels with 3 clean C++20 function templates.  */
/*----------------------------------------------------------------------------*/
#include "../../common/cp2k_hpc_runtime.hpp"
#include "grid_cpu_factorized.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace {

constexpr int kGridMcStride = 64;
constexpr int kMcMaxL = 4;
constexpr int kMaxNcoset = 35;
constexpr int kZ2xyMaxLp = 6;
constexpr int kColFusedMaxLp = 5;
constexpr int kIntFusedMaxLp = 6;

#if defined(__GNUC__) || defined(__clang__)
using Vec8 = double __attribute__((vector_size(64)));
[[gnu::always_inline]] inline Vec8 vec8_zero() noexcept {
  return Vec8{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
}
[[gnu::always_inline]] inline Vec8 vec8_splat(double s) noexcept {
  return Vec8{s, s, s, s, s, s, s, s};
}
[[gnu::always_inline]] inline Vec8 vec8_load(const double *p) noexcept {
  Vec8 v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}
[[gnu::always_inline]] inline Vec8 vec8_load_partial(const double *p,
                                                      int rem) noexcept {
  Vec8 v = vec8_zero();
#pragma GCC unroll 8
  for (int k = 0; k < 8; ++k)
    if (k < rem)
      v[k] = p[k];
  return v;
}
[[gnu::always_inline]] inline void vec8_store(double *p, Vec8 v) noexcept {
  std::memcpy(p, &v, sizeof(v));
}
[[gnu::always_inline]] inline void vec8_add_store(double *p, Vec8 v) noexcept {
  vec8_store(p, vec8_load(p) + v);
}
[[gnu::always_inline]] inline Vec8 vec8_mul_s(Vec8 a, double s) noexcept {
  return a * vec8_splat(s);
}
[[gnu::always_inline]] inline Vec8 vec8_fma_s(Vec8 a, double s,
                                                Vec8 c) noexcept {
  return a * vec8_splat(s) + c;
}
[[gnu::always_inline]] inline Vec8 vec8_fma_v(Vec8 a, Vec8 b, Vec8 c) noexcept {
  return a * b + c;
}
[[gnu::always_inline]] inline double vec8_hsum(Vec8 a) noexcept {
  return (((a[0] + a[4]) + (a[2] + a[6])) +
          ((a[1] + a[5]) + (a[3] + a[7])));
}
#else
struct alignas(64) Vec8 {
  double d[8];
  double operator[](int k) const noexcept { return d[k]; }
  double &operator[](int k) noexcept { return d[k]; }
  Vec8 operator+(const Vec8 &o) const noexcept {
    Vec8 r;
    for (int k = 0; k < 8; ++k) r.d[k] = d[k] + o.d[k];
    return r;
  }
};
[[gnu::always_inline]] inline Vec8 vec8_zero() noexcept {
  return {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
}
[[gnu::always_inline]] inline Vec8 vec8_load(const double *p) noexcept {
  Vec8 v;
  for (int k = 0; k < 8; ++k) v.d[k] = p[k];
  return v;
}
[[gnu::always_inline]] inline Vec8 vec8_load_partial(const double *p,
                                                      int rem) noexcept {
  Vec8 v = vec8_zero();
  for (int k = 0; k < rem; ++k) v.d[k] = p[k];
  return v;
}
[[gnu::always_inline]] inline void vec8_store(double *p, Vec8 v) noexcept {
  for (int k = 0; k < 8; ++k) p[k] = v.d[k];
}
[[gnu::always_inline]] inline void vec8_add_store(double *p, Vec8 v) noexcept {
  for (int k = 0; k < 8; ++k) p[k] += v.d[k];
}
[[gnu::always_inline]] inline Vec8 vec8_mul_s(Vec8 a, double s) noexcept {
  Vec8 r;
  for (int k = 0; k < 8; ++k) r.d[k] = a.d[k] * s;
  return r;
}
[[gnu::always_inline]] inline Vec8 vec8_fma_s(Vec8 a, double s,
                                                Vec8 c) noexcept {
  Vec8 r;
  for (int k = 0; k < 8; ++k) r.d[k] = std::fma(a.d[k], s, c.d[k]);
  return r;
}
[[gnu::always_inline]] inline Vec8 vec8_fma_v(Vec8 a, Vec8 b, Vec8 c) noexcept {
  Vec8 r;
  for (int k = 0; k < 8; ++k) r.d[k] = std::fma(a.d[k], b.d[k], c.d[k]);
  return r;
}
[[gnu::always_inline]] inline double vec8_hsum(Vec8 a) noexcept {
  return (((a.d[0] + a.d[4]) + (a.d[2] + a.d[6])) +
          ((a.d[1] + a.d[5]) + (a.d[3] + a.d[7])));
}
#endif

consteval int mc_ncoset(int l) noexcept {
  return (l >= 0) ? (l + 1) * (l + 2) * (l + 3) / 6 : 0;
}

consteval int mc_coset(int lx, int ly, int lz) noexcept {
  const int l = lx + ly + lz;
  return mc_ncoset(l - 1) + (l - lx) * (l - lx + 1) / 2 + lz;
}

consteval int mc_idx_dir(int ax, int a, int p, int q) noexcept {
  if (ax == 0)
    return mc_coset(a, p, q);
  if (ax == 1)
    return mc_coset(p, a, q);
  return mc_coset(p, q, a);
}

struct RuffiniStep {
  uint8_t ax;
  uint8_t dst;
  uint8_t src;
};

template <int L, bool Adjoint>
consteval auto make_ruffini_plan() noexcept {
  constexpr int kMaxSteps = 128;  // Exact for L=4: 3 * 35 = 105 steps
  struct Plan {
    std::array<RuffiniStep, kMaxSteps> steps{};
    int count = 0;
  } plan;
  for (int ax = 0; ax < 3; ++ax) {
    for (int p = 0; p < L; ++p) {
      for (int q = 0; q < L - p; ++q) {
        for (int i = 0; i < L - p - q; ++i) {
          for (int j = L - p - q - 1; j >= i; --j) {
            plan.steps[plan.count++] = {
                static_cast<uint8_t>(ax),
                static_cast<uint8_t>(mc_idx_dir(ax, j, p, q)),
                static_cast<uint8_t>(mc_idx_dir(ax, j + 1, p, q))};
          }
        }
      }
    }
  }
  if constexpr (Adjoint) {
    for (int lo = 0, hi = plan.count - 1; lo <= hi; ++lo, --hi) {
      auto a = plan.steps[lo];
      auto b = plan.steps[hi];
      plan.steps[lo] = {b.ax, b.src, b.dst};
      if (lo != hi)
        plan.steps[hi] = {a.ax, a.src, a.dst};
    }
  }
  return plan;
}

// ----------------------------------------------------------------------------
// 1. Ruffini-Horner 3D Center Shift (l=1..4, forward & adjoint)
// ----------------------------------------------------------------------------
template <int L, bool Adjoint>
#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("fp-contract=fast")]]
#endif
void move_center_impl(const double *__restrict__ inp, double *__restrict__ out,
                      int64_t m, double dx, double dy, double dz) noexcept {
#if defined(__clang__)
#pragma clang fp contract(fast)
#endif
  constexpr int kNc = mc_ncoset(L);
  static constexpr auto kPlan = make_ruffini_plan<L, Adjoint>();
  const double d_vals[3] = {dx, dy, dz};

  for (int64_t b = 0; b < m; b += 8) {
    const int rem = (m - b < 8) ? static_cast<int>(m - b) : 8;
    Vec8 cur[kNc];
    if (rem == 8) {
      for (int r = 0; r < kNc; ++r)
        cur[r] = vec8_load(inp + r * kGridMcStride + b);
    } else {
      for (int r = 0; r < kNc; ++r) {
        const double *__restrict__ row = inp + r * kGridMcStride + b;
        Vec8 v = vec8_zero();
#pragma GCC unroll 8
        for (int k = 0; k < 8; ++k)
          if (k < rem)
            v[k] = row[k];
        cur[r] = v;
      }
    }

    // Apply along each axis; compile-time step expansion vectorizes to ZMM.
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
      ((cur[kPlan.steps[Is].dst] =
            vec8_fma_s(cur[kPlan.steps[Is].src], d_vals[kPlan.steps[Is].ax],
                       cur[kPlan.steps[Is].dst])),
       ...);
    }(std::make_index_sequence<static_cast<std::size_t>(kPlan.count)>{});

    if (rem == 8) {
      for (int r = 0; r < kNc; ++r)
        vec8_store(out + r * kGridMcStride + b, cur[r]);
    } else {
      for (int r = 0; r < kNc; ++r) {
        double *__restrict__ row = out + r * kGridMcStride + b;
#pragma GCC unroll 8
        for (int k = 0; k < 8; ++k)
          if (k < rem)
            row[k] = cur[r][k];
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 2. Triangular z <-> xy Contraction (lp=0..6, forward & adjoint)
// ----------------------------------------------------------------------------
template <int LP, bool Integrate>
void z2xy_impl(const double *__restrict__ polz, int64_t k1_off, int64_t k2_off,
               int64_t pol_stride, const double *__restrict__ src,
               double *__restrict__ dst) noexcept {
  constexpr int kLp1 = LP + 1;
  double pz1[kLp1], pz2[kLp1];
#pragma GCC unroll 8
  for (int lzp = 0; lzp < kLp1; ++lzp) {
    pz1[lzp] = polz[lzp * pol_stride + k1_off];
    pz2[lzp] = polz[lzp * pol_stride + k2_off];
  }

#pragma GCC unroll 8
  for (int lyp = 0; lyp < kLp1; ++lyp) {
#pragma GCC unroll 8
    for (int lxp = 0; lxp < kLp1 - lyp; ++lxp) {
      const int cxy_i0 = lyp * kLp1 * 2 + lxp * 2;
      if constexpr (!Integrate) {
        const double cv0 = src[lyp * kLp1 + lxp];
        double s0 = cv0 * pz1[0];
        double s1 = cv0 * pz2[0];
#pragma GCC unroll 8
        for (int lzp = 1; lzp < kLp1 - lyp - lxp; ++lzp) {
          const double cv = src[lzp * kLp1 * kLp1 + lyp * kLp1 + lxp];
          s0 = std::fma(cv, pz1[lzp], s0);
          s1 = std::fma(cv, pz2[lzp], s1);
        }
        dst[cxy_i0 + 0] = s0;
        dst[cxy_i0 + 1] = s1;
      } else {
        const double v0 = src[cxy_i0 + 0];
        const double v1 = src[cxy_i0 + 1];
#pragma GCC unroll 8
        for (int lzp = 0; lzp < kLp1 - lyp - lxp; ++lzp) {
          const int zi = lzp * kLp1 * kLp1 + lyp * kLp1 + lxp;
          const double cur = std::fma(v0, pz1[lzp], dst[zi]);
          dst[zi] = std::fma(v1, pz2[lzp], cur);
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 3. Fused Per-k1-Plane Masked cxy <-> cx <-> grid (Collocate & Integrate)
// ----------------------------------------------------------------------------
template <int LP, bool Integrate>
#if defined(__GNUC__) && !defined(__clang__)
[[gnu::optimize("fp-contract=fast")]]
#endif
void plane_impl(const double *__restrict__ cxy_in, const double *__restrict__ polx,
                const double *__restrict__ poly,
                const int32_t *__restrict__ mapx,
                const int32_t *__restrict__ mapy,
                const int32_t *__restrict__ secx,
                const int32_t *__restrict__ sb_lb, int64_t jstart, int64_t cmax,
                int64_t pol_stride, int64_t nx, int64_t p0_off, int64_t p1_off,
                double *grid_inout, double *__restrict__ cxy_out) noexcept {
#if defined(__clang__)
#pragma clang fp contract(fast)
#endif
  constexpr int kLp1 = LP + 1;
  const int64_t nj = 1 - jstart;

  for (int64_t ji = 0; ji < nj; ++ji) {
    const int64_t j1 = jstart + ji;
    const int64_t j2 = 1 - j1;
    const int64_t j1c = j1 + cmax;
    const int64_t j2c = j2 + cmax;
    const int64_t jg1 = mapy[j1c];
    const int64_t jg2 = mapy[j2c];
    const int64_t lb = sb_lb[ji];
    const int64_t ub = 1 - lb;
    const int64_t jg1_nx = jg1 * nx;
    const int64_t jg2_nx = jg2 * nx;
    const int64_t gb0 = p0_off + jg1_nx;
    const int64_t gb1 = p1_off + jg1_nx;
    const int64_t gb2 = p0_off + jg2_nx;
    const int64_t gb3 = p1_off + jg2_nx;

    double py1[kLp1], py2[kLp1];
#pragma GCC unroll 8
    for (int l = 0; l < kLp1; ++l) {
      py1[l] = poly[l * pol_stride + j1c];
      py2[l] = poly[l * pol_stride + j2c];
    }

    if constexpr (!Integrate) {
      alignas(64) double cx[kLp1][4];
#pragma GCC unroll 8
      for (int lxp = 0; lxp < kLp1; ++lxp) {
        const double c0 = cxy_in[lxp * 2 + 0];
        const double c1 = cxy_in[lxp * 2 + 1];
        double r0 = c0 * py1[0];
        double r1 = c1 * py1[0];
        double r2 = c0 * py2[0];
        double r3 = c1 * py2[0];
#pragma GCC unroll 8
        for (int lyp = 1; lyp < kLp1 - lxp; ++lyp) {
          const int idx = lyp * kLp1 * 2 + lxp * 2;
          const double a0 = cxy_in[idx + 0];
          const double a1 = cxy_in[idx + 1];
          r0 = std::fma(a0, py1[lyp], r0);
          r1 = std::fma(a1, py1[lyp], r1);
          r2 = std::fma(a0, py2[lyp], r2);
          r3 = std::fma(a1, py2[lyp], r3);
        }
        cx[lxp][0] = r0;
        cx[lxp][1] = r1;
        cx[lxp][2] = r2;
        cx[lxp][3] = r3;
      }

      int64_t istart = lb;
      while (istart <= ub) {
        const int64_t isc = istart + cmax;
        const int64_t istop =
            std::min(ub, istart + static_cast<int64_t>(secx[isc]));
        const int64_t span = istop - istart + 1;
        const int64_t ig = mapx[isc];
        // Line pointers g0..g3 can alias each other when kg1 == kg2 or jg1 == jg2.
        double *g0 = grid_inout + gb0 + ig;
        double *g1 = grid_inout + gb1 + ig;
        double *g2 = grid_inout + gb2 + ig;
        double *g3 = grid_inout + gb3 + ig;

        int64_t x = 0;
        for (; x + 16 <= span; x += 16) {
          const Vec8 p0a = vec8_load(polx + isc + x);
          const Vec8 p0b = vec8_load(polx + isc + x + 8);
          Vec8 r0a = vec8_mul_s(p0a, cx[0][0]), r0b = vec8_mul_s(p0b, cx[0][0]);
          Vec8 r1a = vec8_mul_s(p0a, cx[0][1]), r1b = vec8_mul_s(p0b, cx[0][1]);
          Vec8 r2a = vec8_mul_s(p0a, cx[0][2]), r2b = vec8_mul_s(p0b, cx[0][2]);
          Vec8 r3a = vec8_mul_s(p0a, cx[0][3]), r3b = vec8_mul_s(p0b, cx[0][3]);
#pragma GCC unroll 8
          for (int l = 1; l < kLp1; ++l) {
            const double *__restrict__ pl = polx + l * pol_stride + isc + x;
            const Vec8 pa = vec8_load(pl), pb = vec8_load(pl + 8);
            const double c0 = cx[l][0], c1 = cx[l][1], c2 = cx[l][2],
                         c3 = cx[l][3];
            r0a = vec8_fma_s(pa, c0, r0a);
            r0b = vec8_fma_s(pb, c0, r0b);
            r1a = vec8_fma_s(pa, c1, r1a);
            r1b = vec8_fma_s(pb, c1, r1b);
            r2a = vec8_fma_s(pa, c2, r2a);
            r2b = vec8_fma_s(pb, c2, r2b);
            r3a = vec8_fma_s(pa, c3, r3a);
            r3b = vec8_fma_s(pb, c3, r3b);
          }
          vec8_add_store(g0 + x, r0a);
          vec8_add_store(g0 + x + 8, r0b);
          vec8_add_store(g1 + x, r1a);
          vec8_add_store(g1 + x + 8, r1b);
          vec8_add_store(g2 + x, r2a);
          vec8_add_store(g2 + x + 8, r2b);
          vec8_add_store(g3 + x, r3a);
          vec8_add_store(g3 + x + 8, r3b);
        }
        if (x + 8 <= span) {
          const Vec8 p0 = vec8_load(polx + isc + x);
          Vec8 r0 = vec8_mul_s(p0, cx[0][0]);
          Vec8 r1 = vec8_mul_s(p0, cx[0][1]);
          Vec8 r2 = vec8_mul_s(p0, cx[0][2]);
          Vec8 r3 = vec8_mul_s(p0, cx[0][3]);
#pragma GCC unroll 8
          for (int l = 1; l < kLp1; ++l) {
            const Vec8 pv = vec8_load(polx + l * pol_stride + isc + x);
            r0 = vec8_fma_s(pv, cx[l][0], r0);
            r1 = vec8_fma_s(pv, cx[l][1], r1);
            r2 = vec8_fma_s(pv, cx[l][2], r2);
            r3 = vec8_fma_s(pv, cx[l][3], r3);
          }
          vec8_add_store(g0 + x, r0);
          vec8_add_store(g1 + x, r1);
          vec8_add_store(g2 + x, r2);
          vec8_add_store(g3 + x, r3);
          x += 8;
        }
        for (; x < span; ++x) {
          const double pv0 = polx[isc + x];
          double r0 = pv0 * cx[0][0];
          double r1 = pv0 * cx[0][1];
          double r2 = pv0 * cx[0][2];
          double r3 = pv0 * cx[0][3];
#pragma GCC unroll 8
          for (int l = 1; l < kLp1; ++l) {
            const double pv = polx[l * pol_stride + isc + x];
            r0 = std::fma(pv, cx[l][0], r0);
            r1 = std::fma(pv, cx[l][1], r1);
            r2 = std::fma(pv, cx[l][2], r2);
            r3 = std::fma(pv, cx[l][3], r3);
          }
          g0[x] += r0;
          g1[x] += r1;
          g2[x] += r2;
          g3[x] += r3;
        }
        istart = istop + 1;
      }
    } else {
      Vec8 acc[kLp1][4];
#pragma GCC unroll 8
      for (int l = 0; l < kLp1; ++l)
        for (int k = 0; k < 4; ++k)
          acc[l][k] = vec8_zero();

      int64_t istart = lb;
      while (istart <= ub) {
        const int64_t isc = istart + cmax;
        const int64_t istop =
            std::min(ub, istart + static_cast<int64_t>(secx[isc]));
        const int64_t span = istop - istart + 1;
        const int64_t ig = mapx[isc];
        const double *g0 = grid_inout + gb0 + ig;
        const double *g1 = grid_inout + gb1 + ig;
        const double *g2 = grid_inout + gb2 + ig;
        const double *g3 = grid_inout + gb3 + ig;

        int64_t x = 0;
        if constexpr (LP >= 2 && LP <= 5) {
          for (; x + 16 <= span; x += 16) {
            const Vec8 g0a = vec8_load(g0 + x), g0b = vec8_load(g0 + x + 8);
            const Vec8 g1a = vec8_load(g1 + x), g1b = vec8_load(g1 + x + 8);
            const Vec8 g2a = vec8_load(g2 + x), g2b = vec8_load(g2 + x + 8);
            const Vec8 g3a = vec8_load(g3 + x), g3b = vec8_load(g3 + x + 8);
#pragma GCC unroll 8
            for (int l = 0; l < kLp1; ++l) {
              const double *__restrict__ pl = polx + l * pol_stride + isc + x;
              const Vec8 pva = vec8_load(pl), pvb = vec8_load(pl + 8);
              acc[l][0] = vec8_fma_v(pvb, g0b, vec8_fma_v(pva, g0a, acc[l][0]));
              acc[l][1] = vec8_fma_v(pvb, g1b, vec8_fma_v(pva, g1a, acc[l][1]));
              acc[l][2] = vec8_fma_v(pvb, g2b, vec8_fma_v(pva, g2a, acc[l][2]));
              acc[l][3] = vec8_fma_v(pvb, g3b, vec8_fma_v(pva, g3a, acc[l][3]));
            }
          }
        }
        for (; x + 8 <= span; x += 8) {
          const Vec8 gv0 = vec8_load(g0 + x);
          const Vec8 gv1 = vec8_load(g1 + x);
          const Vec8 gv2 = vec8_load(g2 + x);
          const Vec8 gv3 = vec8_load(g3 + x);
#pragma GCC unroll 8
          for (int l = 0; l < kLp1; ++l) {
            const Vec8 pv = vec8_load(polx + l * pol_stride + isc + x);
            acc[l][0] = vec8_fma_v(pv, gv0, acc[l][0]);
            acc[l][1] = vec8_fma_v(pv, gv1, acc[l][1]);
            acc[l][2] = vec8_fma_v(pv, gv2, acc[l][2]);
            acc[l][3] = vec8_fma_v(pv, gv3, acc[l][3]);
          }
        }
        if (x < span) {
          const int rem = static_cast<int>(span - x);
          const Vec8 gv0 = vec8_load_partial(g0 + x, rem);
          const Vec8 gv1 = vec8_load_partial(g1 + x, rem);
          const Vec8 gv2 = vec8_load_partial(g2 + x, rem);
          const Vec8 gv3 = vec8_load_partial(g3 + x, rem);
#pragma GCC unroll 8
          for (int l = 0; l < kLp1; ++l) {
            const Vec8 pv = vec8_load_partial(polx + l * pol_stride + isc + x, rem);
            acc[l][0] = vec8_fma_v(pv, gv0, acc[l][0]);
            acc[l][1] = vec8_fma_v(pv, gv1, acc[l][1]);
            acc[l][2] = vec8_fma_v(pv, gv2, acc[l][2]);
            acc[l][3] = vec8_fma_v(pv, gv3, acc[l][3]);
          }
        }
        istart = istop + 1;
      }

      alignas(64) double cx_r[kLp1][4];
#pragma GCC unroll 8
      for (int l = 0; l < kLp1; ++l) {
        for (int k = 0; k < 4; ++k)
          cx_r[l][k] = vec8_hsum(acc[l][k]);
      }
#pragma GCC unroll 8
      for (int lyp = 0; lyp < kLp1; ++lyp) {
#pragma GCC unroll 8
        for (int lxp = 0; lxp < kLp1 - lyp; ++lxp) {
          const int idx = lyp * kLp1 * 2 + lxp * 2;
          cxy_out[idx + 0] = std::fma(
              cx_r[lxp][2], py2[lyp],
              std::fma(cx_r[lxp][0], py1[lyp], cxy_out[idx + 0]));
          cxy_out[idx + 1] = std::fma(
              cx_r[lxp][3], py2[lyp],
              std::fma(cx_r[lxp][1], py1[lyp], cxy_out[idx + 1]));
        }
      }
    }
  }
}

template <int LP>
void plane_col_entry(const double *cxy, const double *polx, const double *poly,
                     const int32_t *mapx, const int32_t *mapy,
                     const int32_t *secx, const int32_t *sb_lb, int64_t jstart,
                     int64_t cmax, int64_t pol_stride, int64_t nx,
                     int64_t p0_off, int64_t p1_off, double *grid) noexcept {
  plane_impl<LP, false>(cxy, polx, poly, mapx, mapy, secx, sb_lb, jstart, cmax,
                        pol_stride, nx, p0_off, p1_off, grid, nullptr);
}

template <int LP>
void plane_int_entry(const double *polx, const double *poly,
                     const int32_t *mapx, const int32_t *mapy,
                     const int32_t *secx, const int32_t *sb_lb, int64_t jstart,
                     int64_t cmax, int64_t pol_stride, int64_t nx,
                     int64_t p0_off, int64_t p1_off, const double *grid,
                     double *cxy) noexcept {
  plane_impl<LP, true>(nullptr, polx, poly, mapx, mapy, secx, sb_lb, jstart,
                       cmax, pol_stride, nx, p0_off, p1_off,
                       const_cast<double *>(grid), cxy);
}

using mc_fn_t = void (*)(const double *, double *, int64_t, double, double,
                         double);
using z2xy_fn_t = void (*)(const double *, int64_t, int64_t, int64_t,
                           const double *, double *);
using col_plane_fn_t = void (*)(const double *, const double *, const double *,
                                const int32_t *, const int32_t *,
                                const int32_t *, const int32_t *, int64_t,
                                int64_t, int64_t, int64_t, int64_t, int64_t,
                                double *);
using int_plane_fn_t = void (*)(const double *, const double *, const int32_t *,
                                const int32_t *, const int32_t *,
                                const int32_t *, int64_t, int64_t, int64_t,
                                int64_t, int64_t, int64_t, const double *,
                                double *);

constexpr std::array<mc_fn_t, kMcMaxL + 1> kMcFwd = {
    nullptr, move_center_impl<1, false>, move_center_impl<2, false>,
    move_center_impl<3, false>, move_center_impl<4, false>};
constexpr std::array<mc_fn_t, kMcMaxL + 1> kMcAdj = {
    nullptr, move_center_impl<1, true>, move_center_impl<2, true>,
    move_center_impl<3, true>, move_center_impl<4, true>};
constexpr std::array<z2xy_fn_t, kZ2xyMaxLp + 1> kZ2xyCol = {
    z2xy_impl<0, false>, z2xy_impl<1, false>, z2xy_impl<2, false>,
    z2xy_impl<3, false>, z2xy_impl<4, false>, z2xy_impl<5, false>,
    z2xy_impl<6, false>};
constexpr std::array<z2xy_fn_t, kZ2xyMaxLp + 1> kZ2xyInt = {
    z2xy_impl<0, true>, z2xy_impl<1, true>, z2xy_impl<2, true>,
    z2xy_impl<3, true>, z2xy_impl<4, true>, z2xy_impl<5, true>,
    z2xy_impl<6, true>};
constexpr std::array<col_plane_fn_t, kColFusedMaxLp + 1> kColPlane = {
    plane_col_entry<0>, plane_col_entry<1>, plane_col_entry<2>,
    plane_col_entry<3>, plane_col_entry<4>, plane_col_entry<5>};
constexpr std::array<int_plane_fn_t, kIntFusedMaxLp + 1> kIntPlane = {
    plane_int_entry<0>, plane_int_entry<1>, plane_int_entry<2>,
    plane_int_entry<3>, plane_int_entry<4>, plane_int_entry<5>,
    plane_int_entry<6>};

constexpr std::array<int, 6> kNcoset = {0, 1, 4, 10, 20, 35};
constexpr std::array<uint8_t, kMaxNcoset> kCosetLx = {
    0, 1, 0, 0, 2, 1, 1, 0, 0, 0, 3, 2, 2, 1, 1, 1, 0, 0,
    0, 0, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0};
constexpr std::array<uint8_t, kMaxNcoset> kCosetLy = {
    0, 0, 1, 0, 0, 1, 0, 2, 1, 0, 0, 1, 0, 2, 1, 0, 3, 2,
    1, 0, 0, 1, 0, 2, 1, 0, 3, 2, 1, 0, 4, 3, 2, 1, 0};
constexpr std::array<uint8_t, kMaxNcoset> kCosetLz = {
    0, 0, 0, 1, 0, 0, 1, 0, 1, 2, 0, 0, 1, 0, 1, 2, 0, 1,
    2, 3, 0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4};

std::atomic<int> g_grid_mode{-1};

} // namespace

extern "C" {

int grid_cpu_factorized_mode(void) {
  int v = g_grid_mode.load(std::memory_order_relaxed);
  if (v < 0) [[unlikely]] {
    const int parsed = cp2k::hpc::parse_env_int("CP2K_MLIR_GRID", 7);
    if (parsed == 1)
      v = 7;
    else if (parsed >= 10)
      v = parsed - 10;
    else
      v = parsed;
    g_grid_mode.store(v, std::memory_order_relaxed);
  }
  return v;
}

bool grid_cpu_factorized_cab_to_cxyz(int la_max, int la_min, int lb_max,
                                     int lb_min, double prefactor,
                                     const double ra[3], const double rb[3],
                                     const double rp[3], const double *cab,
                                     double *cxyz) {
  const bool mc_enabled = (grid_cpu_factorized_mode() & 1) != 0;
  if (!mc_enabled || la_max < 0 || lb_max < 0 || la_max > kMcMaxL ||
      lb_max > kMcMaxL) {
    if (cp2k::hpc::diag_enabled()) [[unlikely]] {
      if (mc_enabled)
        cp2k::hpc::runtime_diag().grid_mc_fb_l.fetch_add(
            1, std::memory_order_relaxed);
    }
    return false;
  }
  if (cp2k::hpc::diag_enabled()) [[unlikely]] {
    cp2k::hpc::runtime_diag().grid_mc_accel.fetch_add(
        1, std::memory_order_relaxed);
  }
  if (la_min > la_max || lb_min > lb_max)
    return true;
  if (la_max == 0 && lb_max == 0) {
    cxyz[0] += prefactor * cab[0];
    return true;
  }

  const int n1 = kNcoset[la_max + 1], n2 = kNcoset[lb_max + 1];
  const int i0 = (la_min > 0) ? kNcoset[la_min] : 0;
  const int j0 = (lb_min > 0) ? kNcoset[lb_min] : 0;
  const int lp = la_max + lb_max, lp1 = lp + 1, lp1_2 = lp1 * lp1;

  alignas(64) double buf1[kMaxNcoset * kGridMcStride];
  alignas(64) double buf2[kMaxNcoset * kGridMcStride];

  if (i0 == 0 && j0 == 0) {
    for (int j = 0; j < n2; ++j)
      std::memcpy(&buf1[j * kGridMcStride], &cab[j * n1],
                  static_cast<size_t>(n1) * sizeof(double));
  } else {
    for (int j = 0; j < j0; ++j)
      std::memset(&buf1[j * kGridMcStride], 0,
                  static_cast<size_t>(n1) * sizeof(double));
    for (int j = j0; j < n2; ++j) {
      if (i0 > 0)
        std::memset(&buf1[j * kGridMcStride], 0,
                    static_cast<size_t>(i0) * sizeof(double));
      std::memcpy(&buf1[j * kGridMcStride + i0], &cab[j * n1 + i0],
                  static_cast<size_t>(n1 - i0) * sizeof(double));
    }
  }

  const double *after_b = buf1;
  if (lb_max >= 1) {
    kMcFwd[lb_max](buf1, buf2, n1, rp[0] - rb[0], rp[1] - rb[1], rp[2] - rb[2]);
    after_b = buf2;
  }

  alignas(64) double cxyz_tmp[9 * 9 * 9];
  std::memset(cxyz_tmp, 0, static_cast<size_t>(lp1 * lp1_2) * sizeof(double));

  if (la_max >= 1) {
    for (int i = 0; i < n1; ++i)
      for (int j = 0; j < n2; ++j)
        buf1[i * kGridMcStride + j] = after_b[j * kGridMcStride + i];
    kMcFwd[la_max](buf1, buf2, n2, rp[0] - ra[0], rp[1] - ra[1], rp[2] - ra[2]);
    int joff[kMaxNcoset];
    for (int j = 0; j < n2; ++j)
      joff[j] = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];
    for (int i = 0; i < n1; ++i) {
      const double *row = &buf2[i * kGridMcStride];
      const int ioff = kCosetLz[i] * lp1_2 + kCosetLy[i] * lp1 + kCosetLx[i];
      for (int j = 0; j < n2; ++j)
        cxyz_tmp[ioff + joff[j]] += row[j];
    }
  } else {
    for (int j = 0; j < n2; ++j) {
      const int joff = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];
      cxyz_tmp[joff] += after_b[j * kGridMcStride];
    }
  }

  for (int lz = 0; lz <= lp; ++lz)
    for (int ly = 0; ly <= lp - lz; ++ly) {
      const int base = lz * lp1_2 + ly * lp1;
      for (int lx = 0; lx <= lp - lz - ly; ++lx)
        cxyz[base + lx] += prefactor * cxyz_tmp[base + lx];
    }
  return true;
}

bool grid_cpu_factorized_cxyz_to_cab(int la_max, int la_min, int lb_max,
                                     int lb_min, double prefactor,
                                     const double ra[3], const double rb[3],
                                     const double rp[3], double *cab,
                                     const double *cxyz) {
  if (!(grid_cpu_factorized_mode() & 1) || la_max < 0 || lb_max < 0 ||
      la_max > kMcMaxL || lb_max > kMcMaxL)
    return false;
  if (la_min > la_max || lb_min > lb_max)
    return true;
  if (la_max == 0 && lb_max == 0) {
    cab[0] += prefactor * cxyz[0];
    return true;
  }

  const int n1 = kNcoset[la_max + 1], n2 = kNcoset[lb_max + 1];
  const int i0 = (la_min > 0) ? kNcoset[la_min] : 0;
  const int j0 = (lb_min > 0) ? kNcoset[lb_min] : 0;
  const int lp = la_max + lb_max, lp1 = lp + 1, lp1_2 = lp1 * lp1;

  alignas(64) double buf1[kMaxNcoset * kGridMcStride];
  alignas(64) double buf2[kMaxNcoset * kGridMcStride];
  int joff[kMaxNcoset];
  for (int j = 0; j < n2; ++j)
    joff[j] = kCosetLz[j] * lp1_2 + kCosetLy[j] * lp1 + kCosetLx[j];

  if (la_max >= 1) {
    for (int i = 0; i < n1; ++i) {
      double *row = &buf1[i * kGridMcStride];
      const int ioff = kCosetLz[i] * lp1_2 + kCosetLy[i] * lp1 + kCosetLx[i];
      for (int j = 0; j < n2; ++j)
        row[j] = prefactor * cxyz[ioff + joff[j]];
    }
    kMcAdj[la_max](buf1, buf2, n2, rp[0] - ra[0], rp[1] - ra[1], rp[2] - ra[2]);
    for (int j = 0; j < n2; ++j)
      for (int i = 0; i < n1; ++i)
        buf1[j * kGridMcStride + i] = buf2[i * kGridMcStride + j];
  } else {
    for (int j = 0; j < n2; ++j)
      buf1[j * kGridMcStride] = prefactor * cxyz[joff[j]];
  }

  const double *out_b = buf1;
  if (lb_max >= 1) {
    kMcAdj[lb_max](buf1, buf2, n1, rp[0] - rb[0], rp[1] - rb[1], rp[2] - rb[2]);
    out_b = buf2;
  }

  for (int j = j0; j < n2; ++j) {
    const double *src = &out_b[j * kGridMcStride];
    double *dst = &cab[j * n1];
    for (int i = i0; i < n1; ++i)
      dst[i] += src[i];
  }
  return true;
}

bool grid_cpu_factorized_cxyz_to_cxy_col(int lp, int k1_off, int k2_off,
                                         int pol_stride, const double *polz,
                                         const double *cxyz, double *cxy) {
  if (!(grid_cpu_factorized_mode() & 2) || lp < 0 || lp > kZ2xyMaxLp)
    return false;
  kZ2xyCol[lp](polz, k1_off, k2_off, pol_stride, cxyz, cxy);
  return true;
}

bool grid_cpu_factorized_cxy_to_cxyz_int(int lp, int k1_off, int k2_off,
                                         int pol_stride, const double *polz,
                                         const double *cxy, double *cxyz) {
  if (!(grid_cpu_factorized_mode() & 2) || lp < 0 || lp > kZ2xyMaxLp)
    return false;
  kZ2xyInt[lp](polz, k1_off, k2_off, pol_stride, cxy, cxyz);
  return true;
}

bool grid_cpu_factorized_plane_col(int lp, const double *cxy, const double *polx,
                                   const double *poly, const int *mapx,
                                   const int *mapy, const int *secx,
                                   const int *sb_lb, int jstart, int cmax,
                                   int pol_stride, int nx, int64_t p0_off,
                                   int64_t p1_off, double *grid) {
  static_assert(sizeof(int) == sizeof(int32_t), "CP2K int must be 32-bit");
  const bool enabled = (grid_cpu_factorized_mode() & 4) != 0;
  if (!enabled || lp < 0 || lp > kColFusedMaxLp) {
    if (cp2k::hpc::diag_enabled()) [[unlikely]] {
      auto &d = cp2k::hpc::runtime_diag();
      if (!enabled)
        d.grid_col_fb_disabled.fetch_add(1, std::memory_order_relaxed);
      else
        d.grid_col_fb_lp.fetch_add(1, std::memory_order_relaxed);
    }
    return false;
  }
  if (cp2k::hpc::diag_enabled()) [[unlikely]] {
    cp2k::hpc::runtime_diag().grid_col_accel.fetch_add(
        1, std::memory_order_relaxed);
  }
  kColPlane[lp](cxy, polx, poly, reinterpret_cast<const int32_t *>(mapx),
                reinterpret_cast<const int32_t *>(mapy),
                reinterpret_cast<const int32_t *>(secx),
                reinterpret_cast<const int32_t *>(sb_lb), jstart, cmax,
                pol_stride, nx, p0_off, p1_off, grid);
  return true;
}

bool grid_cpu_factorized_plane_int(int lp, const double *polx,
                                   const double *poly, const int *mapx,
                                   const int *mapy, const int *secx,
                                   const int *sb_lb, int jstart, int cmax,
                                   int pol_stride, int nx, int64_t p0_off,
                                   int64_t p1_off, const double *grid,
                                   double *cxy) {
  static_assert(sizeof(int) == sizeof(int32_t), "CP2K int must be 32-bit");
  const bool enabled = (grid_cpu_factorized_mode() & 4) != 0;
  if (!enabled || lp < 0 || lp > kIntFusedMaxLp) {
    if (cp2k::hpc::diag_enabled()) [[unlikely]] {
      auto &d = cp2k::hpc::runtime_diag();
      if (!enabled)
        d.grid_int_fb_disabled.fetch_add(1, std::memory_order_relaxed);
      else
        d.grid_int_fb_lp.fetch_add(1, std::memory_order_relaxed);
    }
    return false;
  }
  if (cp2k::hpc::diag_enabled()) [[unlikely]] {
    cp2k::hpc::runtime_diag().grid_int_accel.fetch_add(
        1, std::memory_order_relaxed);
  }
  kIntPlane[lp](polx, poly, reinterpret_cast<const int32_t *>(mapx),
                reinterpret_cast<const int32_t *>(mapy),
                reinterpret_cast<const int32_t *>(secx),
                reinterpret_cast<const int32_t *>(sb_lb), jstart, cmax,
                pol_stride, nx, p0_off, p1_off, grid, cxy);
  return true;
}

} // extern "C"
