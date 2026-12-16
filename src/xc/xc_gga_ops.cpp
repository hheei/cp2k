/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  GPW XC GGA Real/G-Space & LibXC UKS Fast-Path Drivers                     */
/*----------------------------------------------------------------------------*/
#include "../common/cp2k_hpc_runtime.hpp"
#include "cp2k_xc_c_api.h"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "cp2k_mlir_kernels_abi.h"

namespace {

constexpr int64_t kXcTile = CP2K_MLIR_TILE;
static_assert(kXcTile == 64);
constexpr int64_t kXcOmpMinChunks = 32; /* 2048 points */

cp2k::hpc::CachedEnvFlag g_xc_enabled("CP2K_MLIR_XC", 1);
cp2k::hpc::CachedEnvFlag g_xc_vdw_fuse_enabled("CP2K_MLIR_XC_VDW_FUSE", 1);
cp2k::hpc::CachedEnvFlag g_xc_fused_enabled("CP2K_MLIR_XC_FUSED", 1);

inline bool any_edge_set(const int8_t *edge) noexcept {
  uint64_t any_e = 0;
  for (int k = 0; k < kXcTile; k += 8) {
    uint64_t word;
    std::memcpy(&word, edge + k, sizeof(word));
    any_e |= word;
  }
  return any_e != 0;
}

struct alignas(64) PaddedDouble {
  double v = 0.0;
};

} // namespace

extern "C" {

int32_t cp2k_mlir_xc_is_enabled(void) { return g_xc_enabled.get() ? 1 : 0; }

int32_t cp2k_mlir_xc_vdw_fuse_is_enabled(void) {
  return (g_xc_enabled.get() && g_xc_vdw_fuse_enabled.get()) ? 1 : 0;
}

int32_t cp2k_mlir_xc_fused_is_enabled(void) {
  return (g_xc_enabled.get() && g_xc_fused_enabled.get()) ? 1 : 0;
}

void cp2k_mlir_xc_vdw_rks_fxc(int64_t n, double drho_cutoff, const double *nt,
                              double *dt) {
  cp2k::hpc::parallel_tile<kXcTile>(
      n, kXcOmpMinChunks,
      [&](int64_t o) { xc_vdw_rks_fxc_tile64(nt + o, drho_cutoff, dt + o); },
      [&](int64_t i) {
        dt[i] = dt[i] / ((nt[i] > drho_cutoff) ? nt[i] : drho_cutoff);
      });
}

void cp2k_mlir_xc_vdw_uks_flux(int64_t n, double drho_cutoff, const double *da,
                               const double *na, const double *db,
                               const double *nb, double *ax, double *ay,
                               double *az, double *bx, double *by, double *bz) {
  cp2k::hpc::parallel_tile<kXcTile>(
      n, kXcOmpMinChunks,
      [&](int64_t o) {
        xc_vdw_uks_flux_tile64(da + o, na + o, db + o, nb + o, drho_cutoff,
                               ax + o, ay + o, az + o, bx + o, by + o, bz + o);
      },
      [&](int64_t i) {
        const double fa =
            da[i] / ((na[i] > drho_cutoff) ? na[i] : drho_cutoff);
        const double fb =
            db[i] / ((nb[i] > drho_cutoff) ? nb[i] : drho_cutoff);
        ax[i] *= fa;
        ay[i] *= fa;
        az[i] *= fa;
        bx[i] *= fb;
        by[i] *= fb;
        bz[i] *= fb;
      });
}

void cp2k_mlir_xc_vdw_fma_plane(int64_t n, const double *hpot,
                                const double *drho, const double *flux,
                                double *out) {
  const int64_t n64 = (n / kXcTile) * kXcTile;
  for (int64_t o = 0; o < n64; o += kXcTile) {
    xc_vdw_fma_plane_tile64(hpot + o, drho + o, flux + o, out + o);
  }
  for (int64_t i = n64; i < n; ++i) {
    out[i] = hpot[i] * drho[i] + flux[i];
  }
}

void cp2k_mlir_xc_grad_norm_lsd(int64_t n, int32_t has_nt, int32_t has_drho_tot,
                                const double *ax, const double *ay,
                                const double *az, const double *bx,
                                const double *by, const double *bz, double *na,
                                double *nb, double *nt, double *tx, double *ty,
                                double *tz) {
  auto tail = [&](int64_t i) {
    const double vx = ax[i], vy = ay[i], vz = az[i];
    const double wx = bx[i], wy = by[i], wz = bz[i];
    na[i] = std::sqrt(vx * vx + vy * vy + vz * vz);
    nb[i] = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (has_nt || has_drho_tot) {
      const double sx = vx + wx, sy = vy + wy, sz = vz + wz;
      if (has_nt)
        nt[i] = std::sqrt(sx * sx + sy * sy + sz * sz);
      if (has_drho_tot) {
        tx[i] = sx;
        ty[i] = sy;
        tz[i] = sz;
      }
    }
  };
  if (has_nt && has_drho_tot) {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_grad_norm_lsd_full_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                       bz + o, na + o, nb + o, nt + o, tx + o,
                                       ty + o, tz + o);
        },
        tail);
  } else if (has_drho_tot) {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_grad_norm_lsd_vdw_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                      bz + o, na + o, nb + o, tx + o, ty + o,
                                      tz + o);
        },
        tail);
  } else if (has_nt) {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_grad_norm_lsd_pbe_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                      bz + o, na + o, nb + o, nt + o);
        },
        tail);
  } else {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_grad_norm_lsd_spin_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                       bz + o, na + o, nb + o);
        },
        tail);
  }
}

void cp2k_mlir_xc_grad_norm_rks(int64_t n, int32_t has_drho_tot,
                                const double *dx, const double *dy,
                                const double *dz, double *nt, double *tx,
                                double *ty, double *tz) {
  auto tail = [&](int64_t i) {
    const double vx = dx[i], vy = dy[i], vz = dz[i];
    nt[i] = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (has_drho_tot) {
      tx[i] = vx;
      ty[i] = vy;
      tz[i] = vz;
    }
  };
  if (has_drho_tot) {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_grad_norm_rks_vdw_tile64(dx + o, dy + o, dz + o, nt + o, tx + o,
                                      ty + o, tz + o);
        },
        tail);
  } else {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_grad_norm_rks_tile64(dx + o, dy + o, dz + o, nt + o);
        },
        tail);
  }
}

void cp2k_mlir_xc_post_div_pack_lsd(int64_t n, int32_t is_first,
                                    int32_t has_tot, double drho_cutoff,
                                    double *da, const double *na, double *db,
                                    const double *nb, double *dt,
                                    const double *nt, const double *dra,
                                    const double *drb, double *tmp_c) {
  auto tail = [&](int64_t i) {
    double fa = da[i], fb = db[i];
    if (is_first) {
      fa = -fa / ((na[i] > drho_cutoff) ? na[i] : drho_cutoff);
      fb = -fb / ((nb[i] > drho_cutoff) ? nb[i] : drho_cutoff);
      da[i] = fa;
      db[i] = fb;
    }
    const double va = dra[i], vb = drb[i];
    if (has_tot) {
      double ft = dt[i];
      if (is_first) {
        ft = -ft / ((nt[i] > drho_cutoff) ? nt[i] : drho_cutoff);
        dt[i] = ft;
      }
      const double tt = ft * (va + vb);
      tmp_c[2 * i] = fa * va + tt;
      tmp_c[2 * i + 1] = fb * vb + tt;
    } else {
      tmp_c[2 * i] = fa * va;
      tmp_c[2 * i + 1] = fb * vb;
    }
  };
  if (is_first && has_tot) {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_post_div_pack_full_chunk64(na + o, nb + o, nt + o, drho_cutoff,
                                        dra + o, drb + o, da + o, db + o,
                                        dt + o, tmp_c + 2 * o);
        },
        tail);
  } else if (is_first) {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_post_div_pack_spin_chunk64(na + o, nb + o, drho_cutoff, dra + o,
                                        drb + o, da + o, db + o, tmp_c + 2 * o);
        },
        tail);
  } else if (has_tot) {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_post_mul_pack_full_tile64(da + o, db + o, dt + o, dra + o, drb + o,
                                       tmp_c + 2 * o);
        },
        tail);
  } else {
    cp2k::hpc::parallel_tile<kXcTile>(
        n, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_post_mul_pack_spin_tile64(da + o, db + o, dra + o, drb + o,
                                       tmp_c + 2 * o);
        },
        tail);
  }
}

void cp2k_mlir_xc_post_div_scale_rks(int64_t n, double drho_cutoff,
                                     const double *dt, const double *nt,
                                     double *dx, double *dy, double *dz) {
  cp2k::hpc::parallel_tile<kXcTile>(
      n, kXcOmpMinChunks,
      [&](int64_t o) {
        xc_post_div_scale_rks_tile64(dt + o, nt + o, drho_cutoff, dx + o,
                                     dy + o, dz + o);
      },
      [&](int64_t i) {
        const double ft =
            -dt[i] / ((nt[i] > drho_cutoff) ? nt[i] : drho_cutoff);
        dx[i] *= ft;
        dy[i] *= ft;
        dz[i] *= ft;
      });
}

void cp2k_mlir_xc_ig_mul_ortho(int64_t ng, int32_t dir0, double b_dir,
                               int32_t nyq, const int32_t *g_hat,
                               const double *z_in, double *z_out,
                               int32_t accum) {
  const int64_t d64 = static_cast<int64_t>(dir0);
  auto tail = [&](int64_t i) {
    const int32_t k = g_hat[3 * i + dir0];
    const double g = (k == nyq) ? 0.0 : b_dir * static_cast<double>(k);
    const double zr = z_in[2 * i], zi = z_in[2 * i + 1];
    if (accum) {
      z_out[2 * i] += -g * zi;
      z_out[2 * i + 1] += g * zr;
    } else {
      z_out[2 * i] = -g * zi;
      z_out[2 * i + 1] = g * zr;
    }
  };
  if (accum) {
    cp2k::hpc::parallel_tile<kXcTile>(
        ng, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_ig_mul_ortho_accum_tile64(g_hat + 3 * o, z_in + 2 * o, d64, b_dir,
                                       nyq, z_out + 2 * o);
        },
        tail);
  } else {
    cp2k::hpc::parallel_tile<kXcTile>(
        ng, kXcOmpMinChunks,
        [&](int64_t o) {
          xc_ig_mul_ortho_over_tile64(g_hat + 3 * o, z_in + 2 * o, d64, b_dir,
                                      nyq, z_out + 2 * o);
        },
        tail);
  }
}

void cp2k_mlir_xc_lda_c_pw_pol_fast(const void *func, size_t np,
                                    const double *rho, double *zk, double *vrho,
                                    cp2k_mlir_xc_lda_fallback_fn fallback_fn) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  alignas(64) double ra[kXcTile], rb[kXcTile], vra[kXcTile], vrb[kXcTile];
  alignas(64) uint8_t ok_arr[kXcTile];
  size_t i = 0;
  for (; i + kXcTile <= np; i += kXcTile) {
    const double *rp = rho + 2 * i;
    unsigned any_ok = 0, all_ok = 1;
    for (int l = 0; l < kXcTile; ++l) {
      const double a = rp[2 * l], b = rp[2 * l + 1];
      const unsigned ok = static_cast<unsigned>(
          (a > 1e-15) & (a < 1e50) & (b > 1e-15) & (b < 1e50) &
          ((a < b ? a : b) > 1e-2 * (a + b)));
      ra[l] = ok ? a : 1.0;
      rb[l] = ok ? b : 1.0;
      ok_arr[l] = static_cast<uint8_t>(ok);
      any_ok |= ok;
      all_ok &= ok;
    }
    if (__builtin_expect(!any_ok, 0)) {
      fallback_fn(func, kXcTile, rp, zk + i, vrho + 2 * i);
      continue;
    }
    xc_lda_c_pw_pol_tile64(ra, rb, zk + i, vra, vrb);
    double *vp = vrho + 2 * i;
    for (int l = 0; l < kXcTile; ++l) {
      vp[2 * l] = vra[l];
      vp[2 * l + 1] = vrb[l];
    }
    if (__builtin_expect(!all_ok, 0)) {
      for (int l = 0; l < kXcTile; ++l) {
        if (!ok_arr[l]) {
          fallback_fn(func, 1, rp + 2 * l, zk + i + l, vp + 2 * l);
        }
      }
    }
  }
  if (i < np) {
    fallback_fn(func, np - i, rho + 2 * i, zk + i, vrho + 2 * i);
  }
}

void cp2k_mlir_xc_gga_x_optb86b_pol_fast(
    const void *func, size_t np, const double *rho, const double *sigma,
    double *zk, double *vrho, double *vsigma,
    cp2k_mlir_xc_gga_fallback_fn fallback_fn) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  alignas(64) double ra[kXcTile], rb[kXcTile], saa[kXcTile], sbb[kXcTile];
  alignas(64) double vra[kXcTile], vrb[kXcTile], vsa[kXcTile], vsb[kXcTile];
  alignas(64) uint8_t ok_arr[kXcTile];
  alignas(64) int8_t edge[kXcTile];
  size_t i = 0;
  for (; i + kXcTile <= np; i += kXcTile) {
    const double *rp = rho + 2 * i;
    const double *sp = sigma + 3 * i;
    unsigned any_ok = 0, all_ok = 1;
    for (int l = 0; l < kXcTile; ++l) {
      const double a = rp[2 * l], b = rp[2 * l + 1];
      const double sa = sp[3 * l], sab = sp[3 * l + 1], sb = sp[3 * l + 2];
      const unsigned ok = static_cast<unsigned>(
          (a > 1e-15) & (a < 1e50) & (b > 1e-15) & (b < 1e50) & (sa >= 1e-38) &
          (sa <= 1e60) & (sb >= 1e-38) & (sb <= 1e60) & (sab >= -1e300) &
          (sab <= 1e300) & ((a < b ? a : b) > 1e-2 * (a + b)));
      ra[l] = ok ? a : 1.0;
      rb[l] = ok ? b : 1.0;
      saa[l] = ok ? sa : 1.0;
      sbb[l] = ok ? sb : 1.0;
      ok_arr[l] = static_cast<uint8_t>(ok);
      any_ok |= ok;
      all_ok &= ok;
    }
    if (__builtin_expect(!any_ok, 0)) {
      fallback_fn(func, kXcTile, rp, sp, zk + i, vrho + 2 * i, vsigma + 3 * i);
      continue;
    }
    xc_gga_x_optb86b_pol_tile64(ra, rb, saa, sbb, zk + i, vra, vrb, vsa, vsb,
                                edge);
    double *vp = vrho + 2 * i;
    double *vsp = vsigma + 3 * i;
    for (int l = 0; l < kXcTile; ++l) {
      vp[2 * l] = vra[l];
      vp[2 * l + 1] = vrb[l];
      vsp[3 * l] = vsa[l];
      vsp[3 * l + 1] = 0.0;
      vsp[3 * l + 2] = vsb[l];
    }
    if (__builtin_expect(!all_ok || any_edge_set(edge), 0)) {
      for (int l = 0; l < kXcTile; ++l) {
        if (!ok_arr[l] || edge[l]) {
          fallback_fn(func, 1, rp + 2 * l, sp + 3 * l, zk + i + l, vp + 2 * l,
                      vsp + 3 * l);
        }
      }
    }
  }
  if (i < np) {
    fallback_fn(func, np - i, rho + 2 * i, sigma + 3 * i, zk + i, vrho + 2 * i,
                vsigma + 3 * i);
  }
}

void cp2k_mlir_xc_lda_c_pw_unpol_fast(
    const void *func, size_t np, const double *rho, double *zk, double *vrho,
    cp2k_mlir_xc_lda_fallback_fn fallback_fn) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  alignas(64) double r_buf[kXcTile];
  alignas(64) uint8_t ok_arr[kXcTile];
  size_t i = 0;
  for (; i + kXcTile <= np; i += kXcTile) {
    const double *rp = rho + i;
    unsigned any_ok = 0, all_ok = 1;
    for (int l = 0; l < kXcTile; ++l) {
      const double r = rp[l];
      const unsigned ok = static_cast<unsigned>((r > 1e-15) & (r < 1e50));
      r_buf[l] = ok ? r : 1.0;
      ok_arr[l] = static_cast<uint8_t>(ok);
      any_ok |= ok;
      all_ok &= ok;
    }
    if (__builtin_expect(!any_ok, 0)) {
      fallback_fn(func, kXcTile, rp, zk + i, vrho + i);
      continue;
    }
    xc_lda_c_pw_unpol_tile64(all_ok ? rp : r_buf, zk + i, vrho + i);
    if (__builtin_expect(!all_ok, 0)) {
      for (int l = 0; l < kXcTile; ++l) {
        if (!ok_arr[l]) {
          fallback_fn(func, 1, rp + l, zk + i + l, vrho + i + l);
        }
      }
    }
  }
  if (i < np) {
    fallback_fn(func, np - i, rho + i, zk + i, vrho + i);
  }
}

void cp2k_mlir_xc_gga_x_optb86b_unpol_fast(
    const void *func, size_t np, const double *rho, const double *sigma,
    double *zk, double *vrho, double *vsigma,
    cp2k_mlir_xc_gga_fallback_fn fallback_fn) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  alignas(64) double r_buf[kXcTile], s_buf[kXcTile];
  alignas(64) uint8_t ok_arr[kXcTile];
  alignas(64) int8_t edge[kXcTile];
  size_t i = 0;
  for (; i + kXcTile <= np; i += kXcTile) {
    const double *rp = rho + i;
    const double *sp = sigma + i;
    unsigned any_ok = 0, all_ok = 1;
    for (int l = 0; l < kXcTile; ++l) {
      const double r = rp[l], s = sp[l];
      /* LibXC 7.0.0 work_gga_inc.c compares sigma against sigma_threshold^2 = 1e-40 */
      const unsigned ok = static_cast<unsigned>(
          (r > 2e-15) & (r < 1e50) & (s > 1e-40) & (s <= 1e60));
      r_buf[l] = ok ? r : 1.0;
      s_buf[l] = ok ? s : 1.0;
      ok_arr[l] = static_cast<uint8_t>(ok);
      any_ok |= ok;
      all_ok &= ok;
    }
    if (__builtin_expect(!any_ok, 0)) {
      fallback_fn(func, kXcTile, rp, sp, zk + i, vrho + i, vsigma + i);
      continue;
    }
    xc_gga_x_optb86b_unpol_tile64(all_ok ? rp : r_buf, all_ok ? sp : s_buf,
                                  zk + i, vrho + i, vsigma + i, edge);
    if (__builtin_expect(!all_ok || any_edge_set(edge), 0)) {
      for (int l = 0; l < kXcTile; ++l) {
        if (!ok_arr[l] || edge[l]) {
          fallback_fn(func, 1, rp + l, sp + l, zk + i + l, vrho + i + l,
                      vsigma + i + l);
        }
      }
    }
  }
  if (i < np) {
    fallback_fn(func, np - i, rho + i, sigma + i, zk + i, vrho + i, vsigma + i);
  }
}

void cp2k_mlir_xc_fused_optb86b_pw92_unpol(
    const void *f_lda, const void *f_gga, int64_t n, double rho_cutoff,
    double drho_cutoff, const double *rho, const double *drx, const double *dry,
    const double *drz, double *vxc, double *f_tot, int32_t want_drho_tot,
    double *tot_x, double *tot_y, double *tot_z, double *exc_out,
    cp2k_mlir_xc_lda_fallback_fn lda_fb, cp2k_mlir_xc_gga_fallback_fn gga_fb) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  constexpr int kMaxStackThr = 256;
  const int nthr = cp2k::hpc::omp_max_threads();
  const int nthr_stack = (nthr < kMaxStackThr) ? nthr : kMaxStackThr;
  PaddedDouble thr_exc[kMaxStackThr]{};
  double overflow_exc = 0.0;

  auto eval_point = [&](int64_t j, bool write_tot) -> double {
    const double r = rho[j];
    const double gx = drx[j], gy = dry[j], gz = drz[j];
    if (write_tot && want_drho_tot) {
      tot_x[j] = gx;
      tot_y[j] = gy;
      tot_z[j] = gz;
    }
    if (r <= rho_cutoff) {
      vxc[j] = 0.0;
      f_tot[j] = 0.0;
      return 0.0;
    }
    const double sig = gx * gx + gy * gy + gz * gz;
    double ec = 0.0, vc = 0.0, ex = 0.0, vx = 0.0, vsx = 0.0;
    lda_fb(f_lda, 1, &r, &ec, &vc);
    gga_fb(f_gga, 1, &r, &sig, &ex, &vx, &vsx);
    vxc[j] = vc + vx;
    const double nd = std::sqrt(sig);
    f_tot[j] = (nd > drho_cutoff) ? (2.0 * vsx)
                                  : ((2.0 * vsx * nd) / drho_cutoff);
    return (ec + ex) * r;
  };

  double tail_exc = 0.0;
  cp2k::hpc::parallel_tile<kXcTile>(
      n, kXcOmpMinChunks,
      [&](int64_t i) {
        alignas(64) double r_s[kXcTile], gx_s[kXcTile], gy_s[kXcTile],
            gz_s[kXcTile], e0[kXcTile];
        alignas(64) uint8_t ok_arr[kXcTile];
        alignas(64) int8_t edge[kXcTile];

        if (want_drho_tot) {
          std::memcpy(tot_x + i, drx + i, kXcTile * sizeof(double));
          std::memcpy(tot_y + i, dry + i, kXcTile * sizeof(double));
          std::memcpy(tot_z + i, drz + i, kXcTile * sizeof(double));
        }

        unsigned any_act = 0, any_ok = 0, all_ok = 1;
        for (int l = 0; l < kXcTile; ++l) {
          const double r = rho[i + l];
          const double gx = drx[i + l], gy = dry[i + l], gz = drz[i + l];
          const unsigned act = static_cast<unsigned>(!(r <= rho_cutoff));
          const double sig = gx * gx + gy * gy + gz * gz;
          const unsigned ok = static_cast<unsigned>(
              act & (r > 2e-15) & (r < 1e50) & (sig > 1e-40) & (sig <= 1e60));
          r_s[l] = ok ? r : 1.0;
          gx_s[l] = ok ? gx : 1.0;
          gy_s[l] = ok ? gy : 0.0;
          gz_s[l] = ok ? gz : 0.0;
          ok_arr[l] = static_cast<uint8_t>(ok);
          any_act |= act;
          any_ok |= ok;
          all_ok &= ok;
        }

        if (!any_act) {
          std::memset(vxc + i, 0, kXcTile * sizeof(double));
          std::memset(f_tot + i, 0, kXcTile * sizeof(double));
          return;
        }

        double t_sum = 0.0;
        if (any_ok) {
          xc_fused_optb86b_pw92_unpol_tile64(
              all_ok ? (rho + i) : r_s, all_ok ? (drx + i) : gx_s,
              all_ok ? (dry + i) : gy_s, all_ok ? (drz + i) : gz_s, drho_cutoff,
              e0, vxc + i, f_tot + i, edge);
          if (__builtin_expect(!all_ok || any_edge_set(edge), 0)) {
            for (int l = 0; l < kXcTile; ++l) {
              if (!ok_arr[l] || edge[l]) {
                e0[l] = eval_point(i + l, false);
              }
            }
          }
          for (int l = 0; l < kXcTile; ++l)
            t_sum += e0[l];
        } else {
          for (int l = 0; l < kXcTile; ++l)
            t_sum += eval_point(i + l, false);
        }
        const int tid = cp2k::hpc::omp_thread_num();
        if (tid < kMaxStackThr) {
          thr_exc[tid].v += t_sum;
        } else {
#ifdef _OPENMP
#pragma omp atomic
#endif
          overflow_exc += t_sum;
        }
      },
      [&](int64_t j) { tail_exc += eval_point(j, true); });

  double exc_sum = tail_exc + overflow_exc;
  for (int t = 0; t < nthr_stack; ++t)
    exc_sum += thr_exc[t].v;
  *exc_out = exc_sum;
}

void cp2k_mlir_xc_fused_optb86b_pw92_pol(
    const void *f_lda, const void *f_gga, int64_t n, double rho_cutoff,
    double drho_cutoff, const double *rhoa, const double *rhob, double *dra_x,
    double *dra_y, double *dra_z, double *drb_x, double *drb_y, double *drb_z,
    double *vxa, double *vxb, int32_t want_drho_tot, double *tot_x,
    double *tot_y, double *tot_z, double *exc_out,
    cp2k_mlir_xc_lda_fallback_fn lda_fb, cp2k_mlir_xc_gga_fallback_fn gga_fb) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().xc_libxc_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  constexpr double kEpsFloor = DBL_EPSILON * 1.0e4;
  constexpr int kMaxStackThr = 256;
  const int nthr = cp2k::hpc::omp_max_threads();
  const int nthr_stack = (nthr < kMaxStackThr) ? nthr : kMaxStackThr;
  PaddedDouble thr_exc[kMaxStackThr]{};
  double overflow_exc = 0.0;

  auto eval_point = [&](int64_t j, bool write_tot, double *fa_out,
                        double *fb_out) -> double {
    const double ax = dra_x[j], ay = dra_y[j], az = dra_z[j];
    const double bx = drb_x[j], by = drb_y[j], bz = drb_z[j];
    if (write_tot && want_drho_tot) {
      tot_x[j] = ax + bx;
      tot_y[j] = ay + by;
      tot_z[j] = az + bz;
    }
    const double ra_in = rhoa[j], rb_in = rhob[j];
    if (!std::isfinite(ra_in) || !std::isfinite(rb_in) || !std::isfinite(ax) ||
        !std::isfinite(ay) || !std::isfinite(az) || !std::isfinite(bx) ||
        !std::isfinite(by) || !std::isfinite(bz)) {
      const double qnan = std::numeric_limits<double>::quiet_NaN();
      vxa[j] = qnan;
      vxb[j] = qnan;
      if (fa_out && fb_out) {
        *fa_out = qnan;
        *fb_out = qnan;
      } else {
        dra_x[j] = dra_y[j] = dra_z[j] = qnan;
        drb_x[j] = drb_y[j] = drb_z[j] = qnan;
      }
      return qnan;
    }
    const double my_ra = (ra_in > 0.0) ? ra_in : 0.0;
    const double my_rb = (rb_in > 0.0) ? rb_in : 0.0;
    if ((my_ra + my_rb) <= rho_cutoff) {
      vxa[j] = 0.0;
      vxb[j] = 0.0;
      dra_x[j] = 0.0;
      dra_y[j] = 0.0;
      dra_z[j] = 0.0;
      drb_x[j] = 0.0;
      drb_y[j] = 0.0;
      drb_z[j] = 0.0;
      if (fa_out && fb_out) {
        *fa_out = 0.0;
        *fb_out = 0.0;
      }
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
    const double fa_v = (nda > drho_cutoff)
                            ? (2.0 * vs3[0])
                            : ((2.0 * vs3[0] * nda) / drho_cutoff);
    const double fb_v = (ndb > drho_cutoff)
                            ? (2.0 * vs3[2])
                            : ((2.0 * vs3[2] * ndb) / drho_cutoff);
    if (fa_out && fb_out) {
      *fa_out = fa_v;
      *fb_out = fb_v;
    } else {
      dra_x[j] = ax * fa_v;
      dra_y[j] = ay * fa_v;
      dra_z[j] = az * fa_v;
      drb_x[j] = bx * fb_v;
      drb_y[j] = by * fb_v;
      drb_z[j] = bz * fb_v;
    }
    return (ec + ex) * (rp2[0] + rp2[1]);
  };

  double tail_exc = 0.0;
  cp2k::hpc::parallel_tile<kXcTile>(
      n, kXcOmpMinChunks,
      [&](int64_t i) {
        alignas(64) double ra_s[kXcTile], rb_s[kXcTile], saa_s[kXcTile],
            sbb_s[kXcTile], nda_s[kXcTile], ndb_s[kXcTile];
        alignas(64) double e0[kXcTile], fa[kXcTile], fb[kXcTile];
        alignas(64) uint8_t ok_arr[kXcTile];
        alignas(64) int8_t edge[kXcTile];

        if (want_drho_tot) {
          for (int l = 0; l < kXcTile; ++l) {
            tot_x[i + l] = dra_x[i + l] + drb_x[i + l];
            tot_y[i + l] = dra_y[i + l] + drb_y[i + l];
            tot_z[i + l] = dra_z[i + l] + drb_z[i + l];
          }
        }

        unsigned any_act = 0, any_ok = 0, all_ok = 1;
        for (int l = 0; l < kXcTile; ++l) {
          const double ra_in = rhoa[i + l], rb_in = rhob[i + l];
          const double ax = dra_x[i + l], ay = dra_y[i + l], az = dra_z[i + l];
          const double bx = drb_x[i + l], by = drb_y[i + l], bz = drb_z[i + l];
          if (!std::isfinite(ra_in) || !std::isfinite(rb_in) ||
              !std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(az) ||
              !std::isfinite(bx) || !std::isfinite(by) || !std::isfinite(bz)) {
            any_act = 1;
            ra_s[l] = rb_s[l] = saa_s[l] = sbb_s[l] = nda_s[l] = ndb_s[l] = 1.0;
            ok_arr[l] = 0;
            all_ok = 0;
            continue;
          }
          const double my_ra = (ra_in > 0.0) ? ra_in : 0.0;
          const double my_rb = (rb_in > 0.0) ? rb_in : 0.0;
          const unsigned act =
              static_cast<unsigned>((my_ra + my_rb) > rho_cutoff);
          any_act |= act;
          if (!act) {
            ra_s[l] = rb_s[l] = saa_s[l] = sbb_s[l] = nda_s[l] = ndb_s[l] = 1.0;
            ok_arr[l] = 0;
            all_ok = 0;
            continue;
          }
          const double ra = (my_ra > kEpsFloor) ? my_ra : kEpsFloor;
          const double rb = (my_rb > kEpsFloor) ? my_rb : kEpsFloor;
          const double na_raw = std::sqrt(ax * ax + ay * ay + az * az);
          const double nb_raw = std::sqrt(bx * bx + by * by + bz * bz);
          const double nda = (na_raw > kEpsFloor) ? na_raw : kEpsFloor;
          const double ndb = (nb_raw > kEpsFloor) ? nb_raw : kEpsFloor;
          const double saa = nda * nda, sbb = ndb * ndb;
          const unsigned ok = static_cast<unsigned>(
              (ra > 1e-15) & (ra < 1e50) & (rb > 1e-15) & (rb < 1e50) &
              (saa >= 1e-38) & (saa <= 1e60) & (sbb >= 1e-38) & (sbb <= 1e60) &
              ((ra < rb ? ra : rb) > 1e-2 * (ra + rb)));
          ra_s[l] = ok ? ra : 1.0;
          rb_s[l] = ok ? rb : 1.0;
          saa_s[l] = ok ? saa : 1.0;
          sbb_s[l] = ok ? sbb : 1.0;
          nda_s[l] = ok ? nda : 1.0;
          ndb_s[l] = ok ? ndb : 1.0;
          ok_arr[l] = static_cast<uint8_t>(ok);
          any_ok |= ok;
          all_ok &= ok;
        }

        if (!any_act) {
          std::memset(vxa + i, 0, kXcTile * sizeof(double));
          std::memset(vxb + i, 0, kXcTile * sizeof(double));
          std::memset(dra_x + i, 0, kXcTile * sizeof(double));
          std::memset(dra_y + i, 0, kXcTile * sizeof(double));
          std::memset(dra_z + i, 0, kXcTile * sizeof(double));
          std::memset(drb_x + i, 0, kXcTile * sizeof(double));
          std::memset(drb_y + i, 0, kXcTile * sizeof(double));
          std::memset(drb_z + i, 0, kXcTile * sizeof(double));
          return;
        }

        double t_sum = 0.0;
        if (any_ok) {
          xc_fused_optb86b_pw92_pol_tile64(ra_s, rb_s, saa_s, sbb_s, nda_s,
                                           ndb_s, drho_cutoff, e0, vxa + i,
                                           vxb + i, fa, fb, edge);
          if (__builtin_expect(!all_ok || any_edge_set(edge), 0)) {
            for (int l = 0; l < kXcTile; ++l) {
              if (!ok_arr[l] || edge[l]) {
                e0[l] = eval_point(i + l, false, &fa[l], &fb[l]);
              }
            }
          }
          for (int l = 0; l < kXcTile; ++l) {
            t_sum += e0[l];
            dra_x[i + l] *= fa[l];
            dra_y[i + l] *= fa[l];
            dra_z[i + l] *= fa[l];
            drb_x[i + l] *= fb[l];
            drb_y[i + l] *= fb[l];
            drb_z[i + l] *= fb[l];
          }
        } else {
          for (int l = 0; l < kXcTile; ++l)
            t_sum += eval_point(i + l, false, nullptr, nullptr);
        }
        const int tid = cp2k::hpc::omp_thread_num();
        if (tid < kMaxStackThr) {
          thr_exc[tid].v += t_sum;
        } else {
#ifdef _OPENMP
#pragma omp atomic
#endif
          overflow_exc += t_sum;
        }
      },
      [&](int64_t j) { tail_exc += eval_point(j, true, nullptr, nullptr); });

  double exc_sum = tail_exc + overflow_exc;
  for (int t = 0; t < nthr_stack; ++t)
    exc_sum += thr_exc[t].v;
  *exc_out = exc_sum;
}

} // extern "C"
