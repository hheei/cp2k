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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "cp2k_mlir_kernels_abi.h"

namespace {

constexpr int64_t kXcTile = CP2K_MLIR_TILE;
static_assert(kXcTile == 64);
constexpr int64_t kXcOmpMinChunks = 32; /* 2048 points */

cp2k::hpc::CachedEnvFlag g_xc_enabled("CP2K_MLIR_XC", 1);
cp2k::hpc::CachedEnvFlag g_xc_vdw_fuse_enabled("CP2K_MLIR_XC_VDW_FUSE", 1);

} // namespace

extern "C" {

int32_t cp2k_mlir_xc_is_enabled(void) { return g_xc_enabled.get() ? 1 : 0; }

int32_t cp2k_mlir_xc_vdw_fuse_is_enabled(void) {
  return (g_xc_enabled.get() && g_xc_vdw_fuse_enabled.get()) ? 1 : 0;
}

void cp2k_mlir_xc_vdw_rks_fxc(int64_t n, double drho_cutoff, const double *dt,
                              const double *nt, double *out) {
  cp2k::hpc::parallel_tile<kXcTile>(
      n, kXcOmpMinChunks,
      [&](int64_t o) {
        xc_vdw_rks_fxc_tile64(dt + o, nt + o, drho_cutoff, out + o);
      },
      [&](int64_t i) {
        out[i] = dt[i] / ((nt[i] > drho_cutoff) ? nt[i] : drho_cutoff);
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
    uint64_t any_e = 0;
    for (int k = 0; k < kXcTile; k += 8) {
      uint64_t word;
      std::memcpy(&word, edge + k, sizeof(word));
      any_e |= word;
    }
    if (__builtin_expect(!all_ok || any_e != 0, 0)) {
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
    uint64_t any_e = 0;
    for (int k = 0; k < kXcTile; k += 8) {
      uint64_t word;
      std::memcpy(&word, edge + k, sizeof(word));
      any_e |= word;
    }
    if (__builtin_expect(!all_ok || any_e != 0, 0)) {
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

} // extern "C"
