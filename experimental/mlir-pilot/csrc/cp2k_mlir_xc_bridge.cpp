/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 3 GPW XC GGA & LibXC UKS Modern C++20 Bridge     */
/*  - Uses shared cp2k::mlir::parallel_tile (zero duplicated OMP boilerplate) */
/*  - Adds target-agnostic MLIR LibXC 7.0.0 UKS drivers (LDA_C_PW & OPTB86B)  */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_xc.h"
#include "cp2k_mlir_runtime.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__has_include)
#if __has_include("cp2k_mlir_kernels_abi.h")
#include "cp2k_mlir_kernels_abi.h"
#define CP2K_MLIR_HAVE_GENERATED_ABI 1
#endif
#endif

namespace {

constexpr int64_t kXcTile = 64;
constexpr int64_t kXcOmpMinChunks = 32; /* 2048 points */

#if !defined(CP2K_MLIR_HAVE_GENERATED_ABI)
extern "C" {
void xc_grad_norm_lsd_full_tile64(const double *, const double *, const double *,
                                  const double *, const double *, const double *,
                                  double *, double *, double *, double *,
                                  double *, double *);
void xc_grad_norm_lsd_vdw_tile64(const double *, const double *, const double *,
                                 const double *, const double *, const double *,
                                 double *, double *, double *, double *,
                                 double *);
void xc_grad_norm_lsd_pbe_tile64(const double *, const double *, const double *,
                                 const double *, const double *, const double *,
                                 double *, double *, double *);
void xc_grad_norm_lsd_spin_tile64(const double *, const double *, const double *,
                                  const double *, const double *, const double *,
                                  double *, double *);
void xc_grad_norm_rks_vdw_tile64(const double *, const double *, const double *,
                                 double *, double *, double *, double *);
void xc_grad_norm_rks_tile64(const double *, const double *, const double *,
                             double *);
void xc_post_div_pack_spin_chunk64(const double *, const double *, double,
                                   const double *, const double *, double *,
                                   double *, double *);
void xc_post_div_pack_full_chunk64(const double *, const double *, const double *,
                                   double, const double *, const double *,
                                   double *, double *, double *, double *);
void xc_post_mul_pack_spin_tile64(const double *, const double *, const double *,
                                  const double *, double *);
void xc_post_mul_pack_full_tile64(const double *, const double *, const double *,
                                  const double *, const double *, double *);
void xc_post_div_scale_rks_tile64(const double *, const double *, double,
                                  double *, double *, double *);
void xc_ig_mul_ortho_over_tile64(const int32_t *, const double *, int64_t,
                                 double, int32_t, double *);
void xc_ig_mul_ortho_accum_tile64(const int32_t *, const double *, int64_t,
                                  double, int32_t, double *);

void xc_lda_c_pw_pol_tile64(const double *ra, const double *rb, double *zk,
                            double *vra, double *vrb);
void xc_gga_x_optb86b_pol_tile64(const double *ra, const double *rb,
                                 const double *saa, const double *sbb,
                                 double *zk, double *vra, double *vrb,
                                 double *vsa, double *vsb, int8_t *edge);
void xc_pbe_lda_d1_tile64(const double *, const double *, double, double, double,
                          double, double, double, double *, double *, double *);
void xc_pbe_lda_d0_tile64(const double *, const double *, double, double, double,
                          double, double, double, double *);
void xc_pbe_lsd_d1_tile64(const double *, const double *, const double *,
                          const double *, const double *, double, double, double,
                          double, double, double, double *, double *, double *,
                          double *, double *, double *);
void xc_pbe_lsd_d0_tile64(const double *, const double *, const double *,
                          const double *, const double *, double, double, double,
                          double, double, double, double *);
}
#endif

} // namespace

extern "C" {

int32_t cp2k_mlir_xc_is_enabled(void) {
  return cp2k::mlir::parse_env_int("CP2K_MLIR_XC", 1) != 0 ? 1 : 0;
}

void cp2k_mlir_xc_grad_norm_lsd(
    int64_t n, int32_t has_nt, int32_t has_drho_tot,
    const double *ax, const double *ay, const double *az,
    const double *bx, const double *by, const double *bz,
    double *na, double *nb, double *nt, double *tx, double *ty, double *tz) {
  auto tail = [&](int64_t i) {
    const double vx = ax[i], vy = ay[i], vz = az[i];
    const double wx = bx[i], wy = by[i], wz = bz[i];
    na[i] = std::sqrt(vx * vx + vy * vy + vz * vz);
    nb[i] = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (has_nt || has_drho_tot) {
      const double sx = vx + wx, sy = vy + wy, sz = vz + wz;
      if (has_nt) nt[i] = std::sqrt(sx * sx + sy * sy + sz * sz);
      if (has_drho_tot) { tx[i] = sx; ty[i] = sy; tz[i] = sz; }
    }
  };
  if (has_nt && has_drho_tot) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_lsd_full_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                   bz + o, na + o, nb + o, nt + o, tx + o,
                                   ty + o, tz + o);
    }, tail);
  } else if (has_drho_tot) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_lsd_vdw_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                  bz + o, na + o, nb + o, tx + o, ty + o,
                                  tz + o);
    }, tail);
  } else if (has_nt) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_lsd_pbe_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                  bz + o, na + o, nb + o, nt + o);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_lsd_spin_tile64(ax + o, ay + o, az + o, bx + o, by + o,
                                   bz + o, na + o, nb + o);
    }, tail);
  }
}

void cp2k_mlir_xc_grad_norm_rks(int64_t n, int32_t has_drho_tot,
                                const double *dx, const double *dy,
                                const double *dz, double *nt, double *tx,
                                double *ty, double *tz) {
  auto tail = [&](int64_t i) {
    const double vx = dx[i], vy = dy[i], vz = dz[i];
    nt[i] = std::sqrt(vx * vx + vy * vy + vz * vz);
    if (has_drho_tot) { tx[i] = vx; ty[i] = vy; tz[i] = vz; }
  };
  if (has_drho_tot) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_rks_vdw_tile64(dx + o, dy + o, dz + o, nt + o, tx + o,
                                  ty + o, tz + o);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_grad_norm_rks_tile64(dx + o, dy + o, dz + o, nt + o);
    }, tail);
  }
}

void cp2k_mlir_xc_post_div_pack_lsd(
    int64_t n, int32_t is_first, int32_t has_tot, double drho_cutoff,
    double *da, const double *na, double *db, const double *nb, double *dt,
    const double *nt, const double *dra, const double *drb, double *tmp_c) {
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
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_post_div_pack_full_chunk64(na + o, nb + o, nt + o, drho_cutoff,
                                    dra + o, drb + o, da + o, db + o, dt + o,
                                    tmp_c + 2 * o);
    }, tail);
  } else if (is_first) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_post_div_pack_spin_chunk64(na + o, nb + o, drho_cutoff, dra + o,
                                    drb + o, da + o, db + o, tmp_c + 2 * o);
    }, tail);
  } else if (has_tot) {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_post_mul_pack_full_tile64(da + o, db + o, dt + o, dra + o, drb + o,
                                   tmp_c + 2 * o);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(n, kXcOmpMinChunks, [&](int64_t o) {
      xc_post_mul_pack_spin_tile64(da + o, db + o, dra + o, drb + o,
                                   tmp_c + 2 * o);
    }, tail);
  }
}

void cp2k_mlir_xc_post_div_scale_rks(int64_t n, double drho_cutoff,
                                     const double *dt, const double *nt,
                                     double *dx, double *dy, double *dz) {
  cp2k::mlir::parallel_tile<kXcTile>(
      n, kXcOmpMinChunks,
      [&](int64_t o) {
        xc_post_div_scale_rks_tile64(dt + o, nt + o, drho_cutoff, dx + o,
                                     dy + o, dz + o);
      },
      [&](int64_t i) {
        const double ft = -dt[i] / ((nt[i] > drho_cutoff) ? nt[i] : drho_cutoff);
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
    cp2k::mlir::parallel_tile<kXcTile>(ng, kXcOmpMinChunks, [&](int64_t o) {
      xc_ig_mul_ortho_accum_tile64(g_hat + 3 * o, z_in + 2 * o, d64, b_dir, nyq,
                                   z_out + 2 * o);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kXcTile>(ng, kXcOmpMinChunks, [&](int64_t o) {
      xc_ig_mul_ortho_over_tile64(g_hat + 3 * o, z_in + 2 * o, d64, b_dir, nyq,
                                  z_out + 2 * o);
    }, tail);
  }
}

void cp2k_mlir_xc_lda_c_pw_pol_fast(const void *func, size_t np,
                                    const double *rho, double *zk,
                                    double *vrho,
                                    cp2k_mlir_xc_lda_fallback_fn fallback_fn) {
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
          (a > 1e-15) & (a < 1e50) & (b > 1e-15) & (b < 1e50) &
          (sa >= 1e-38) & (sa <= 1e60) & (sb >= 1e-38) & (sb <= 1e60) &
          (sab >= -1e300) & (sab <= 1e300) &
          ((a < b ? a : b) > 1e-2 * (a + b)));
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

/* Region 7: Built-in PBE RKS/UKS drivers reusing consolidated d0/d1 MLIR kernels
 * for both interior 64-wide tiles and padded < 64 tails (zero duplicated C++ math). */
void cp2k_mlir_xc_pbe_lda(
    int64_t n, int32_t grad_deriv,
    double eps_rho, double kappa, double beta, double mu,
    double scale_ex, double scale_ec,
    const double *rho, const double *norm_drho,
    double *e_0, double *e_rho, double *e_ndrho) {
  const bool do_e0 = (grad_deriv >= 0);
  const bool do_d1 = (grad_deriv >= 1 || grad_deriv == -1);
  if (n <= 0 || (!do_e0 && !do_d1)) return;

  const int64_t n_chunks = n / kXcTile;
  const int64_t n_vec = n_chunks * kXcTile;
  const int64_t rem = n - n_vec;

  if (n_chunks > 0) {
    if (do_e0 && do_d1) {
      cp2k::mlir::parallel_range(n_chunks, kXcOmpMinChunks, 0, [&](int, int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lda_d1_tile64(rho + o, norm_drho + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, e_0 + o, e_rho + o, e_ndrho + o);
        }
      });
    } else if (do_e0) {
      cp2k::mlir::parallel_range(n_chunks, kXcOmpMinChunks, 0, [&](int, int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lda_d0_tile64(rho + o, norm_drho + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, e_0 + o);
        }
      });
    } else {
      cp2k::mlir::parallel_range(n_chunks, kXcOmpMinChunks, 0, [&](int, int64_t c0, int64_t c1) {
        alignas(64) double s0[kXcTile] = {};
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lda_d1_tile64(rho + o, norm_drho + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, s0, e_rho + o, e_ndrho + o);
        }
      });
    }
  }

  if (rem > 0) {
    const double r_pad = (eps_rho < 0.0) ? eps_rho : 0.0;
    alignas(64) double br[kXcTile], bnd[kXcTile] = {};
    alignas(64) double be0[kXcTile] = {}, ber[kXcTile] = {}, bend[kXcTile] = {};
    for (int64_t i = 0; i < kXcTile; ++i) br[i] = r_pad;
    std::memcpy(br, rho + n_vec, static_cast<size_t>(rem) * sizeof(double));
    std::memcpy(bnd, norm_drho + n_vec, static_cast<size_t>(rem) * sizeof(double));
    if (do_e0) std::memcpy(be0, e_0 + n_vec, static_cast<size_t>(rem) * sizeof(double));
    if (do_d1) {
      std::memcpy(ber, e_rho + n_vec, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(bend, e_ndrho + n_vec, static_cast<size_t>(rem) * sizeof(double));
    }
    if (do_d1) {
      xc_pbe_lda_d1_tile64(br, bnd, eps_rho, kappa, beta, mu, scale_ex, scale_ec, be0, ber, bend);
    } else {
      xc_pbe_lda_d0_tile64(br, bnd, eps_rho, kappa, beta, mu, scale_ex, scale_ec, be0);
    }
    if (do_e0) std::memcpy(e_0 + n_vec, be0, static_cast<size_t>(rem) * sizeof(double));
    if (do_d1) {
      std::memcpy(e_rho + n_vec, ber, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(e_ndrho + n_vec, bend, static_cast<size_t>(rem) * sizeof(double));
    }
  }
}

void cp2k_mlir_xc_pbe_lsd(
    int64_t n, int32_t grad_deriv,
    double eps_rho, double kappa, double beta, double mu,
    double scale_ex, double scale_ec,
    const double *rhoa, const double *rhob,
    const double *norm_drho, const double *norm_drhoa, const double *norm_drhob,
    double *e_0, double *e_ra, double *e_rb,
    double *e_ndr, double *e_ndra, double *e_ndrb) {
  const bool do_e0 = (grad_deriv >= 0);
  const bool do_d1 = (grad_deriv >= 1 || grad_deriv == -1);
  if (n <= 0 || (!do_e0 && !do_d1)) return;

  const int64_t n_chunks = n / kXcTile;
  const int64_t n_vec = n_chunks * kXcTile;
  const int64_t rem = n - n_vec;

  if (n_chunks > 0) {
    if (do_e0 && do_d1) {
      cp2k::mlir::parallel_range(n_chunks, kXcOmpMinChunks, 0, [&](int, int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lsd_d1_tile64(rhoa + o, rhob + o, norm_drho + o, norm_drhoa + o,
                               norm_drhob + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, e_0 + o, e_ra + o, e_rb + o,
                               e_ndr + o, e_ndra + o, e_ndrb + o);
        }
      });
    } else if (do_e0) {
      cp2k::mlir::parallel_range(n_chunks, kXcOmpMinChunks, 0, [&](int, int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lsd_d0_tile64(rhoa + o, rhob + o, norm_drho + o, norm_drhoa + o,
                               norm_drhob + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, e_0 + o);
        }
      });
    } else {
      cp2k::mlir::parallel_range(n_chunks, kXcOmpMinChunks, 0, [&](int, int64_t c0, int64_t c1) {
        alignas(64) double s0[kXcTile] = {};
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lsd_d1_tile64(rhoa + o, rhob + o, norm_drho + o, norm_drhoa + o,
                               norm_drhob + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, s0, e_ra + o, e_rb + o,
                               e_ndr + o, e_ndra + o, e_ndrb + o);
        }
      });
    }
  }

  if (rem > 0) {
    alignas(64) double bra[kXcTile] = {}, brb[kXcTile] = {};
    alignas(64) double bndt[kXcTile] = {}, bnda[kXcTile] = {}, bndb[kXcTile] = {};
    alignas(64) double be0[kXcTile] = {}, bera[kXcTile] = {}, berb[kXcTile] = {};
    alignas(64) double bendr[kXcTile] = {}, bendra[kXcTile] = {}, bendrb[kXcTile] = {};
    std::memcpy(bra, rhoa + n_vec, static_cast<size_t>(rem) * sizeof(double));
    std::memcpy(brb, rhob + n_vec, static_cast<size_t>(rem) * sizeof(double));
    std::memcpy(bndt, norm_drho + n_vec, static_cast<size_t>(rem) * sizeof(double));
    std::memcpy(bnda, norm_drhoa + n_vec, static_cast<size_t>(rem) * sizeof(double));
    std::memcpy(bndb, norm_drhob + n_vec, static_cast<size_t>(rem) * sizeof(double));
    if (do_e0) std::memcpy(be0, e_0 + n_vec, static_cast<size_t>(rem) * sizeof(double));
    if (do_d1) {
      std::memcpy(bera, e_ra + n_vec, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(berb, e_rb + n_vec, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(bendr, e_ndr + n_vec, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(bendra, e_ndra + n_vec, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(bendrb, e_ndrb + n_vec, static_cast<size_t>(rem) * sizeof(double));
    }
    if (do_d1) {
      xc_pbe_lsd_d1_tile64(bra, brb, bndt, bnda, bndb, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, be0, bera, berb, bendr, bendra, bendrb);
    } else {
      xc_pbe_lsd_d0_tile64(bra, brb, bndt, bnda, bndb, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, be0);
    }
    if (do_e0) std::memcpy(e_0 + n_vec, be0, static_cast<size_t>(rem) * sizeof(double));
    if (do_d1) {
      std::memcpy(e_ra + n_vec, bera, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(e_rb + n_vec, berb, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(e_ndr + n_vec, bendr, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(e_ndra + n_vec, bendra, static_cast<size_t>(rem) * sizeof(double));
      std::memcpy(e_ndrb + n_vec, bendrb, static_cast<size_t>(rem) * sizeof(double));
    }
  }
}

} // extern "C"
