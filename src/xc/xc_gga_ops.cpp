/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Pure C++20 OpenMP & LibXC Edge-Repair Drivers for XC GGA / Fast-Path      */
/*----------------------------------------------------------------------------*/
#include "../common/cp2k_hpc_runtime.hpp"
#include "../common/cp2k_simd_math.hpp"
#include "cp2k_xc_c_api.h"
#include "xc_libxc_fast.hpp"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace {

constexpr int64_t kXcOmpMin = 2048;
constexpr int64_t kEdgeChunk = 512;

template <class RunChunk, class RepairOne>
inline void run_libxc_chunked(size_t np, RunChunk &&run_chunk,
                              RepairOne &&repair_one) {
  alignas(64) int8_t edge[kEdgeChunk];
  for (size_t off = 0; off < np; off += static_cast<size_t>(kEdgeChunk)) {
    const size_t len = (np - off < static_cast<size_t>(kEdgeChunk))
                           ? (np - off)
                           : static_cast<size_t>(kEdgeChunk);
    if (__builtin_expect(run_chunk(off, len, edge) != 0, 0)) {
      for (size_t l = 0; l < len; ++l) {
        if (edge[l])
          repair_one(off + l);
      }
    }
  }
}

/* Branchless NaN/zero-cutoff safe divider: guards denominator before divide
 * (FE_DIVBYZERO-safe at drho_cutoff==0), zeros finite 0-norm when cut<=0,
 * and preserves active-lane NaN when norm is NaN. */
[[gnu::always_inline]] inline double safe_div_cut(double num, double norm,
                                                  double cut) noexcept {
  const double den = cp2k::math::select_bits(std::isgreater(norm, cut), norm, cut);
  const bool safe_ok = std::isgreater(den, 0.0);
  const double safe_den = cp2k::math::select_bits(safe_ok, den, 1.0);
  const double q = num / safe_den;
  const bool zero_norm = (norm == 0.0) & !safe_ok;
  const double r0 = cp2k::math::select_bits(zero_norm & (num == num), 0.0, q);
  return cp2k::math::select_bits(norm == norm, r0, norm);
}

template <bool HasNt, bool HasTot>
[[gnu::noinline]] inline void grad_norm_lsd_impl(
    int64_t n, const double *__restrict__ ax, const double *__restrict__ ay,
    const double *__restrict__ az, const double *__restrict__ bx,
    const double *__restrict__ by, const double *__restrict__ bz,
    double *__restrict__ na, double *__restrict__ nb, double *__restrict__ nt,
    double *__restrict__ tx, double *__restrict__ ty,
    double *__restrict__ tz) noexcept {
  for (int64_t i = 0; i < n; ++i) {
    const double vx = ax[i], vy = ay[i], vz = az[i];
    const double wx = bx[i], wy = by[i], wz = bz[i];
    na[i] = std::sqrt(std::fma(vx, vx, std::fma(vy, vy, vz * vz)));
    nb[i] = std::sqrt(std::fma(wx, wx, std::fma(wy, wy, wz * wz)));
    if constexpr (HasNt || HasTot) {
      const double sx = vx + wx, sy = vy + wy, sz = vz + wz;
      if constexpr (HasNt)
        nt[i] = std::sqrt(std::fma(sx, sx, std::fma(sy, sy, sz * sz)));
      if constexpr (HasTot) {
        tx[i] = sx;
        ty[i] = sy;
        tz[i] = sz;
      }
    }
  }
}

template <bool HasTot>
[[gnu::noinline]] inline void grad_norm_rks_impl(
    int64_t n, const double *__restrict__ dx, const double *__restrict__ dy,
    const double *__restrict__ dz, double *__restrict__ nt,
    double *__restrict__ tx, double *__restrict__ ty,
    double *__restrict__ tz) noexcept {
  for (int64_t i = 0; i < n; ++i) {
    const double vx = dx[i], vy = dy[i], vz = dz[i];
    nt[i] = std::sqrt(std::fma(vx, vx, std::fma(vy, vy, vz * vz)));
    if constexpr (HasTot) {
      tx[i] = vx;
      ty[i] = vy;
      tz[i] = vz;
    }
  }
}

template <bool IsFirst, bool HasTot>
[[gnu::noinline]] inline void post_div_pack_lsd_impl(
    int64_t n, double drho_cutoff, double *__restrict__ da,
    const double *__restrict__ na, double *__restrict__ db,
    const double *__restrict__ nb, double *__restrict__ dt,
    const double *__restrict__ nt, const double *__restrict__ dra,
    const double *__restrict__ drb, double *__restrict__ tmp_c) noexcept {
  for (int64_t i = 0; i < n; ++i) {
    double fa = da[i];
    double fb = db[i];
    if constexpr (IsFirst) {
      fa = safe_div_cut(-fa, na[i], drho_cutoff);
      fb = safe_div_cut(-fb, nb[i], drho_cutoff);
      da[i] = fa;
      db[i] = fb;
    }
    const double va = dra[i];
    const double vb = drb[i];
    double re = fa * va;
    double im = fb * vb;
    if constexpr (HasTot) {
      double ft = dt[i];
      if constexpr (IsFirst) {
        ft = safe_div_cut(-ft, nt[i], drho_cutoff);
        dt[i] = ft;
      }
      const double tt = ft * (va + vb);
      re += tt;
      im += tt;
    }
    tmp_c[2 * i] = re;
    tmp_c[2 * i + 1] = im;
  }
}

template <bool Accum>
[[gnu::noinline]] inline void ig_mul_ortho_disjoint(
    int64_t ng, int32_t dir0, double b_dir, int32_t nyq,
    const int32_t *__restrict__ g_hat, const double *__restrict__ z_in,
    double *__restrict__ z_out) noexcept {
  const int64_t d = static_cast<int64_t>(dir0);
  for (int64_t i = 0; i < ng; ++i) {
    const int32_t k = g_hat[3 * i + d];
    const double g = cp2k::math::select_bits(
        k == nyq, 0.0, b_dir * static_cast<double>(k));
    const double zr = z_in[2 * i];
    const double zi = z_in[2 * i + 1];
    const double re = (-g) * zi;
    const double im = g * zr;
    if constexpr (Accum) {
      z_out[2 * i] += re;
      z_out[2 * i + 1] += im;
    } else {
      z_out[2 * i] = re;
      z_out[2 * i + 1] = im;
    }
  }
}

template <bool Accum>
[[gnu::noinline]] inline void ig_mul_ortho_inplace_safe(
    int64_t ng, int32_t dir0, double b_dir, int32_t nyq,
    const int32_t *__restrict__ g_hat, const double *z_in,
    double *z_out) noexcept {
  const int64_t d = static_cast<int64_t>(dir0);
  for (int64_t i = 0; i < ng; ++i) {
    const int32_t k = g_hat[3 * i + d];
    const double g = cp2k::math::select_bits(
        k == nyq, 0.0, b_dir * static_cast<double>(k));
    const double zr = z_in[2 * i];
    const double zi = z_in[2 * i + 1];
    const double re = (-g) * zi;
    const double im = g * zr;
    if constexpr (Accum) {
      z_out[2 * i] += re;
      z_out[2 * i + 1] += im;
    } else {
      z_out[2 * i] = re;
      z_out[2 * i + 1] = im;
    }
  }
}

} // namespace

extern "C" {

void cp2k_mlir_xc_vdw_rks_fxc(int64_t n, double drho_cutoff, const double *nt,
                              double *dt) {
  if (n <= 0)
    return;
  cp2k::hpc::parallel_range(n, kXcOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    const double *__restrict__ pn = nt;
    double *__restrict__ pd = dt;
    for (int64_t i = lo; i < hi; ++i)
      pd[i] = safe_div_cut(pd[i], pn[i], drho_cutoff);
  });
}

void cp2k_mlir_xc_vdw_uks_flux(int64_t n, double drho_cutoff, const double *da,
                               const double *na, const double *db,
                               const double *nb, double *ax, double *ay,
                               double *az, double *bx, double *by, double *bz) {
  if (n <= 0)
    return;
  cp2k::hpc::parallel_range(n, kXcOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    const double *__restrict__ pda = da, *__restrict__ pna = na;
    const double *__restrict__ pdb = db, *__restrict__ pnb = nb;
    double *__restrict__ pax = ax, *__restrict__ pay = ay,
                         *__restrict__ paz = az;
    double *__restrict__ pbx = bx, *__restrict__ pby = by,
                         *__restrict__ pbz = bz;
    for (int64_t i = lo; i < hi; ++i) {
      const double fa = safe_div_cut(pda[i], pna[i], drho_cutoff);
      const double fb = safe_div_cut(pdb[i], pnb[i], drho_cutoff);
      pax[i] *= fa;
      pay[i] *= fa;
      paz[i] *= fa;
      pbx[i] *= fb;
      pby[i] *= fb;
      pbz[i] *= fb;
    }
  });
}

void cp2k_mlir_xc_grad_norm_lsd(int64_t n, int32_t has_nt, int32_t has_drho_tot,
                                const double *ax, const double *ay,
                                const double *az, const double *bx,
                                const double *by, const double *bz, double *na,
                                double *nb, double *nt, double *tx, double *ty,
                                double *tz) {
  if (n <= 0)
    return;
  cp2k::hpc::parallel_range(n, kXcOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    const int64_t len = hi - lo;
    double *pnt = has_nt ? (nt + lo) : nullptr;
    double *ptx = has_drho_tot ? (tx + lo) : nullptr;
    double *pty = has_drho_tot ? (ty + lo) : nullptr;
    double *ptz = has_drho_tot ? (tz + lo) : nullptr;
    if (has_nt && has_drho_tot) {
      grad_norm_lsd_impl<true, true>(len, ax + lo, ay + lo, az + lo, bx + lo,
                                     by + lo, bz + lo, na + lo, nb + lo, pnt,
                                     ptx, pty, ptz);
    } else if (has_nt) {
      grad_norm_lsd_impl<true, false>(len, ax + lo, ay + lo, az + lo, bx + lo,
                                      by + lo, bz + lo, na + lo, nb + lo, pnt,
                                      ptx, pty, ptz);
    } else if (has_drho_tot) {
      grad_norm_lsd_impl<false, true>(len, ax + lo, ay + lo, az + lo, bx + lo,
                                      by + lo, bz + lo, na + lo, nb + lo, pnt,
                                      ptx, pty, ptz);
    } else {
      grad_norm_lsd_impl<false, false>(len, ax + lo, ay + lo, az + lo, bx + lo,
                                       by + lo, bz + lo, na + lo, nb + lo, pnt,
                                       ptx, pty, ptz);
    }
  });
}

void cp2k_mlir_xc_grad_norm_rks(int64_t n, int32_t has_drho_tot,
                                const double *dx, const double *dy,
                                const double *dz, double *nt, double *tx,
                                double *ty, double *tz) {
  if (n <= 0)
    return;
  cp2k::hpc::parallel_range(n, kXcOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    const int64_t len = hi - lo;
    if (has_drho_tot) {
      grad_norm_rks_impl<true>(len, dx + lo, dy + lo, dz + lo, nt + lo,
                               tx + lo, ty + lo, tz + lo);
    } else {
      grad_norm_rks_impl<false>(len, dx + lo, dy + lo, dz + lo, nt + lo,
                                nullptr, nullptr, nullptr);
    }
  });
}

void cp2k_mlir_xc_post_div_pack_lsd(int64_t n, int32_t is_first,
                                    int32_t has_tot, double drho_cutoff,
                                    double *da, const double *na, double *db,
                                    const double *nb, double *dt,
                                    const double *nt, const double *dra,
                                    const double *drb, double *tmp_c) {
  if (n <= 0)
    return;
  cp2k::hpc::parallel_range(n, kXcOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    const int64_t len = hi - lo;
    double *pdt = has_tot ? (dt + lo) : nullptr;
    const double *pnt = has_tot ? (nt + lo) : nullptr;
    if (is_first && has_tot) {
      post_div_pack_lsd_impl<true, true>(len, drho_cutoff, da + lo, na + lo,
                                         db + lo, nb + lo, pdt, pnt, dra + lo,
                                         drb + lo, tmp_c + 2 * lo);
    } else if (is_first) {
      post_div_pack_lsd_impl<true, false>(len, drho_cutoff, da + lo, na + lo,
                                          db + lo, nb + lo, pdt, pnt, dra + lo,
                                          drb + lo, tmp_c + 2 * lo);
    } else if (has_tot) {
      post_div_pack_lsd_impl<false, true>(len, drho_cutoff, da + lo, na + lo,
                                          db + lo, nb + lo, pdt, pnt, dra + lo,
                                          drb + lo, tmp_c + 2 * lo);
    } else {
      post_div_pack_lsd_impl<false, false>(len, drho_cutoff, da + lo, na + lo,
                                           db + lo, nb + lo, pdt, pnt, dra + lo,
                                           drb + lo, tmp_c + 2 * lo);
    }
  });
}

void cp2k_mlir_xc_post_div_scale_rks(int64_t n, double drho_cutoff,
                                     const double *dt, const double *nt,
                                     double *dx, double *dy, double *dz) {
  if (n <= 0)
    return;
  cp2k::hpc::parallel_range(n, kXcOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    const double *__restrict__ pt = dt, *__restrict__ pn = nt;
    double *__restrict__ px = dx, *__restrict__ py = dy, *__restrict__ pz = dz;
    for (int64_t i = lo; i < hi; ++i) {
      const double ft = safe_div_cut(-pt[i], pn[i], drho_cutoff);
      px[i] *= ft;
      py[i] *= ft;
      pz[i] *= ft;
    }
  });
}

void cp2k_mlir_xc_ig_mul_ortho(int64_t ng, int32_t dir0, double b_dir,
                               int32_t nyq, const int32_t *g_hat,
                               const double *z_in, double *z_out,
                               int32_t accum) {
  if (ng <= 0)
    return;
  const uintptr_t in_b = reinterpret_cast<uintptr_t>(z_in);
  const uintptr_t in_e =
      reinterpret_cast<uintptr_t>(z_in + 2 * ng);
  const uintptr_t out_b = reinterpret_cast<uintptr_t>(z_out);
  const uintptr_t out_e =
      reinterpret_cast<uintptr_t>(z_out + 2 * ng);
  const bool disjoint = (out_e <= in_b) || (in_e <= out_b);
  if (disjoint) {
    cp2k::hpc::parallel_range(ng, kXcOmpMin, 0,
                              [&](int, int64_t lo, int64_t hi) {
                                const int64_t len = hi - lo;
                                if (accum != 0) {
                                  ig_mul_ortho_disjoint<true>(
                                      len, dir0, b_dir, nyq, g_hat + 3 * lo,
                                      z_in + 2 * lo, z_out + 2 * lo);
                                } else {
                                  ig_mul_ortho_disjoint<false>(
                                      len, dir0, b_dir, nyq, g_hat + 3 * lo,
                                      z_in + 2 * lo, z_out + 2 * lo);
                                }
                              });
  } else if (z_in == z_out) {
    cp2k::hpc::parallel_range(ng, kXcOmpMin, 0,
                              [&](int, int64_t lo, int64_t hi) {
                                const int64_t len = hi - lo;
                                if (accum != 0) {
                                  ig_mul_ortho_inplace_safe<true>(
                                      len, dir0, b_dir, nyq, g_hat + 3 * lo,
                                      z_in + 2 * lo, z_out + 2 * lo);
                                } else {
                                  ig_mul_ortho_inplace_safe<false>(
                                      len, dir0, b_dir, nyq, g_hat + 3 * lo,
                                      z_in + 2 * lo, z_out + 2 * lo);
                                }
                              });
  } else {
    if (accum != 0) {
      ig_mul_ortho_inplace_safe<true>(ng, dir0, b_dir, nyq, g_hat, z_in, z_out);
    } else {
      ig_mul_ortho_inplace_safe<false>(ng, dir0, b_dir, nyq, g_hat, z_in,
                                       z_out);
    }
  }
}

void cp2k_mlir_xc_lda_c_pw_pol_fast(const void *func, size_t np,
                                    const double *rho, double *zk, double *vrho,
                                    cp2k_mlir_xc_lda_fallback_fn fallback_fn) {
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  run_libxc_chunked(
      np,
      [&](size_t off, size_t len, int8_t *edge) {
        return cp2k::xc::xc_lda_c_pw_pol(static_cast<int64_t>(len),
                                         rho + 2 * off, zk + off,
                                         vrho + 2 * off, edge);
      },
      [&](size_t j) {
        fallback_fn(func, 1, rho + 2 * j, zk + j, vrho + 2 * j);
      });
}

void cp2k_mlir_xc_gga_x_optb86b_pol_fast(
    const void *func, size_t np, const double *rho, const double *sigma,
    double *zk, double *vrho, double *vsigma,
    cp2k_mlir_xc_gga_fallback_fn fallback_fn) {
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  run_libxc_chunked(
      np,
      [&](size_t off, size_t len, int8_t *edge) {
        return cp2k::xc::xc_gga_x_optb86b_pol(
            static_cast<int64_t>(len), rho + 2 * off, sigma + 3 * off,
            zk + off, vrho + 2 * off, vsigma + 3 * off, edge);
      },
      [&](size_t j) {
        fallback_fn(func, 1, rho + 2 * j, sigma + 3 * j, zk + j, vrho + 2 * j,
                    vsigma + 3 * j);
      });
}

void cp2k_mlir_xc_lda_c_pw_unpol_fast(
    const void *func, size_t np, const double *rho, double *zk, double *vrho,
    cp2k_mlir_xc_lda_fallback_fn fallback_fn) {
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  run_libxc_chunked(
      np,
      [&](size_t off, size_t len, int8_t *edge) {
        return cp2k::xc::xc_lda_c_pw_unpol(static_cast<int64_t>(len), rho + off,
                                           zk + off, vrho + off, edge);
      },
      [&](size_t j) { fallback_fn(func, 1, rho + j, zk + j, vrho + j); });
}

void cp2k_mlir_xc_gga_x_optb86b_unpol_fast(
    const void *func, size_t np, const double *rho, const double *sigma,
    double *zk, double *vrho, double *vsigma,
    cp2k_mlir_xc_gga_fallback_fn fallback_fn) {
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  run_libxc_chunked(
      np,
      [&](size_t off, size_t len, int8_t *edge) {
        return cp2k::xc::xc_gga_x_optb86b_unpol(
            static_cast<int64_t>(len), rho + off, sigma + off, zk + off,
            vrho + off, vsigma + off, edge);
      },
      [&](size_t j) {
        fallback_fn(func, 1, rho + j, sigma + j, zk + j, vrho + j, vsigma + j);
      });
}

void cp2k_mlir_xc_fused_optb86b_pw92_unpol(
    const void *f_lda, const void *f_gga, int64_t n, double rho_cutoff,
    double drho_cutoff, const double *rho, const double *drx, const double *dry,
    const double *drz, double *vxc, double *f_tot, int32_t want_drho_tot,
    double *tot_x, double *tot_y, double *tot_z, double *exc_out,
    cp2k_mlir_xc_lda_fallback_fn lda_fb, cp2k_mlir_xc_gga_fallback_fn gga_fb) {
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  auto eval_point = [&](int64_t j) -> double {
    const double r = rho[j];
    if (r <= rho_cutoff) {
      vxc[j] = 0.0;
      f_tot[j] = 0.0;
      return 0.0;
    }
    const double gx = drx[j], gy = dry[j], gz = drz[j];
    const double sig = gx * gx + gy * gy + gz * gz;
    double ec = 0.0, vc = 0.0, ex = 0.0, vx = 0.0, vsx = 0.0;
    lda_fb(f_lda, 1, &r, &ec, &vc);
    gga_fb(f_gga, 1, &r, &sig, &ex, &vx, &vsx);
    vxc[j] = vc + vx;
    const double nd = std::sqrt(sig);
    const double safe_cut = (drho_cutoff > 0.0) ? drho_cutoff : 1.0;
    f_tot[j] =
        (nd > drho_cutoff)
            ? (2.0 * vsx)
            : (((nd == 0.0) && !(drho_cutoff > 0.0) && (vsx == vsx))
                   ? 0.0
                   : ((2.0 * vsx * nd) / safe_cut));
    return (ec + ex) * r;
  };

  double exc_sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : exc_sum) if (n >= kXcOmpMin)
#endif
  {
    int64_t lo = 0, hi = 0;
    cp2k::hpc::omp_chunk_bounds(n, lo, hi);
    alignas(64) double e0[kEdgeChunk];
    alignas(64) int8_t edge[kEdgeChunk];
    for (int64_t off = lo; off < hi; off += kEdgeChunk) {
      const int64_t len = (hi - off < kEdgeChunk) ? (hi - off) : kEdgeChunk;
      const int32_t any_e = cp2k::xc::xc_fused_optb86b_pw92_unpol(
          len, rho_cutoff, drho_cutoff, rho + off, drx + off, dry + off,
          drz + off, vxc + off, f_tot + off, want_drho_tot,
          want_drho_tot ? (tot_x + off) : nullptr,
          want_drho_tot ? (tot_y + off) : nullptr,
          want_drho_tot ? (tot_z + off) : nullptr, e0, edge);
      if (__builtin_expect(any_e != 0, 0)) {
        for (int64_t l = 0; l < len; ++l)
          if (edge[l])
            e0[l] = eval_point(off + l);
      }
      double c_sum = 0.0;
      for (int64_t l = 0; l < len; ++l)
        c_sum += e0[l];
      exc_sum += c_sum;
    }
  }
  *exc_out = exc_sum;
}

void cp2k_mlir_xc_fused_optb86b_pw92_pol(
    const void *f_lda, const void *f_gga, int64_t n, double rho_cutoff,
    double drho_cutoff, const double *rhoa, const double *rhob, double *dra_x,
    double *dra_y, double *dra_z, double *drb_x, double *drb_y, double *drb_z,
    double *vxa, double *vxb, int32_t want_drho_tot, double *tot_x,
    double *tot_y, double *tot_z, double *exc_out,
    cp2k_mlir_xc_lda_fallback_fn lda_fb, cp2k_mlir_xc_gga_fallback_fn gga_fb) {
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  constexpr double kEpsFloor = DBL_EPSILON * 1.0e4;
  auto eval_point = [&](int64_t j) -> double {
    const double ax = dra_x[j], ay = dra_y[j], az = dra_z[j];
    const double bx = drb_x[j], by = drb_y[j], bz = drb_z[j];
    const double ra_in = rhoa[j], rb_in = rhob[j];
    if (!std::isfinite(ra_in) || !std::isfinite(rb_in) || !std::isfinite(ax) ||
        !std::isfinite(ay) || !std::isfinite(az) || !std::isfinite(bx) ||
        !std::isfinite(by) || !std::isfinite(bz)) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      vxa[j] = vxb[j] = qnan;
      dra_x[j] = dra_y[j] = dra_z[j] = qnan;
      drb_x[j] = drb_y[j] = drb_z[j] = qnan;
      return qnan;
    }
    const double my_ra = (ra_in > 0.0) ? ra_in : 0.0;
    const double my_rb = (rb_in > 0.0) ? rb_in : 0.0;
    if ((my_ra + my_rb) <= rho_cutoff) {
      vxa[j] = vxb[j] = 0.0;
      dra_x[j] = dra_y[j] = dra_z[j] = 0.0;
      drb_x[j] = drb_y[j] = drb_z[j] = 0.0;
      return 0.0;
    }
    const double rp2[2] = {(my_ra > kEpsFloor) ? my_ra : kEpsFloor,
                           (my_rb > kEpsFloor) ? my_rb : kEpsFloor};
    const double na_raw = std::sqrt(ax * ax + ay * ay + az * az);
    const double nb_raw = std::sqrt(bx * bx + by * by + bz * bz);
    const double nda = (na_raw > kEpsFloor) ? na_raw : kEpsFloor;
    const double ndb = (nb_raw > kEpsFloor) ? nb_raw : kEpsFloor;
    const double sp3[3] = {nda * nda, 0.0, ndb * ndb};
    double ec = 0.0, vc2[2] = {0.0, 0.0};
    double ex = 0.0, vx2[2] = {0.0, 0.0}, vs3[3] = {0.0, 0.0, 0.0};
    lda_fb(f_lda, 1, rp2, &ec, vc2);
    gga_fb(f_gga, 1, rp2, sp3, &ex, vx2, vs3);
    vxa[j] = vc2[0] + vx2[0];
    vxb[j] = vc2[1] + vx2[1];
    const double safe_cut = (drho_cutoff > 0.0) ? drho_cutoff : 1.0;
    const double fa_v = (nda > drho_cutoff)
                            ? (2.0 * vs3[0])
                            : ((drho_cutoff > 0.0)
                                   ? ((2.0 * vs3[0] * nda) / safe_cut)
                                   : 0.0);
    const double fb_v = (ndb > drho_cutoff)
                            ? (2.0 * vs3[2])
                            : ((drho_cutoff > 0.0)
                                   ? ((2.0 * vs3[2] * ndb) / safe_cut)
                                   : 0.0);
    dra_x[j] = ax * fa_v;
    dra_y[j] = ay * fa_v;
    dra_z[j] = az * fa_v;
    drb_x[j] = bx * fb_v;
    drb_y[j] = by * fb_v;
    drb_z[j] = bz * fb_v;
    return (ec + ex) * (rp2[0] + rp2[1]);
  };

  double exc_sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : exc_sum) if (n >= kXcOmpMin)
#endif
  {
    int64_t lo = 0, hi = 0;
    cp2k::hpc::omp_chunk_bounds(n, lo, hi);
    alignas(64) double e0[kEdgeChunk];
    alignas(64) int8_t edge[kEdgeChunk];
    for (int64_t off = lo; off < hi; off += kEdgeChunk) {
      const int64_t len = (hi - off < kEdgeChunk) ? (hi - off) : kEdgeChunk;
      const int32_t any_e = cp2k::xc::xc_fused_optb86b_pw92_pol(
          len, rho_cutoff, drho_cutoff, rhoa + off, rhob + off, dra_x + off,
          dra_y + off, dra_z + off, drb_x + off, drb_y + off, drb_z + off,
          vxa + off, vxb + off, want_drho_tot,
          want_drho_tot ? (tot_x + off) : nullptr,
          want_drho_tot ? (tot_y + off) : nullptr,
          want_drho_tot ? (tot_z + off) : nullptr, e0, edge);
      if (__builtin_expect(any_e != 0, 0)) {
        for (int64_t l = 0; l < len; ++l)
          if (edge[l])
            e0[l] = eval_point(off + l);
      }
      double c_sum = 0.0;
      for (int64_t l = 0; l < len; ++l)
        c_sum += e0[l];
      exc_sum += c_sum;
    }
  }
  *exc_out = exc_sum;
}

} // extern "C"
