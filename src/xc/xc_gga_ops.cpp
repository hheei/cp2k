/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Thin OpenMP & LibXC Edge-Repair Drivers for Dynamic-Length XC MLIR Kernels*/
/*----------------------------------------------------------------------------*/
#include "../common/cp2k_hpc_runtime.hpp"
#include "cp2k_xc_c_api.h"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "cp2k_mlir_kernels_abi.h"

namespace {

constexpr int64_t kXcOmpMin = 2048;
constexpr int64_t kEdgeChunk = 512;
constexpr int64_t kMaxStridedChunk = 1LL << 28; /* 3 * chunk < GRID_MAX_1D (2^30) */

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

/* NaN-propagating-to-cutoff clamp shared with the MLIR GGA kernels:
 * returns v when v > cut, else cut (NaN v selects cut). */
inline double max_cut(double v, double cut) noexcept {
  return (v > cut) ? v : cut;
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
      pd[i] = pd[i] / max_cut(pn[i], drho_cutoff);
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
      const double fa = pda[i] / max_cut(pna[i], drho_cutoff);
      const double fb = pdb[i] / max_cut(pnb[i], drho_cutoff);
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
    xc_grad_norm_lsd(hi - lo, has_nt, has_drho_tot, ax + lo, ay + lo, az + lo,
                     bx + lo, by + lo, bz + lo, na + lo, nb + lo,
                     has_nt ? (nt + lo) : nt, has_drho_tot ? (tx + lo) : tx,
                     has_drho_tot ? (ty + lo) : ty,
                     has_drho_tot ? (tz + lo) : tz);
  });
}

void cp2k_mlir_xc_grad_norm_rks(int64_t n, int32_t has_drho_tot,
                                const double *dx, const double *dy,
                                const double *dz, double *nt, double *tx,
                                double *ty, double *tz) {
  if (n <= 0)
    return;
  cp2k::hpc::parallel_range(n, kXcOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    xc_grad_norm_rks(hi - lo, has_drho_tot, dx + lo, dy + lo, dz + lo, nt + lo,
                     has_drho_tot ? (tx + lo) : tx,
                     has_drho_tot ? (ty + lo) : ty,
                     has_drho_tot ? (tz + lo) : tz);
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
    for (int64_t off = lo; off < hi; off += kMaxStridedChunk) {
      const int64_t len = (hi - off < kMaxStridedChunk) ? (hi - off) : kMaxStridedChunk;
      xc_post_div_pack_lsd(len, is_first, has_tot, drho_cutoff, da + off,
                           na + off, db + off, nb + off, has_tot ? (dt + off) : dt,
                           has_tot ? (nt + off) : nt, dra + off, drb + off,
                           tmp_c + 2LL * off);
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
      const double ft = -pt[i] / max_cut(pn[i], drho_cutoff);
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
  cp2k::hpc::parallel_range(ng, kXcOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    for (int64_t off = lo; off < hi; off += kMaxStridedChunk) {
      const int64_t len = (hi - off < kMaxStridedChunk) ? (hi - off) : kMaxStridedChunk;
      xc_ig_mul_ortho(len, dir0, b_dir, nyq, g_hat + 3LL * off,
                      z_in + 2LL * off, z_out + 2LL * off, accum);
    }
  });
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
        return xc_lda_c_pw_pol_dyn(static_cast<int64_t>(len), rho + 2 * off,
                                   zk + off, vrho + 2 * off, edge);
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
        return xc_gga_x_optb86b_pol_dyn(static_cast<int64_t>(len),
                                        rho + 2 * off, sigma + 3 * off,
                                        zk + off, vrho + 2 * off,
                                        vsigma + 3 * off, edge);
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
        return xc_lda_c_pw_unpol_dyn(static_cast<int64_t>(len), rho + off,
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
        return xc_gga_x_optb86b_unpol_dyn(static_cast<int64_t>(len), rho + off,
                                          sigma + off, zk + off, vrho + off,
                                          vsigma + off, edge);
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
    f_tot[j] = (nd > drho_cutoff) ? (2.0 * vsx)
                                  : ((2.0 * vsx * nd) / drho_cutoff);
    return (ec + ex) * r;
  };

  double exc_sum = 0.0;
#pragma omp parallel reduction(+ : exc_sum) if (n >= kXcOmpMin)
  {
    int64_t lo = 0, hi = 0;
    cp2k::hpc::omp_chunk_bounds(n, lo, hi);
    alignas(64) double e0[kEdgeChunk];
    alignas(64) int8_t edge[kEdgeChunk];
    for (int64_t off = lo; off < hi; off += kEdgeChunk) {
      const int64_t len = (hi - off < kEdgeChunk) ? (hi - off) : kEdgeChunk;
      const int32_t any_e = xc_fused_optb86b_pw92_unpol_dyn(
          len, rho_cutoff, drho_cutoff, rho + off, drx + off, dry + off,
          drz + off, vxc + off, f_tot + off, want_drho_tot,
          want_drho_tot ? (tot_x + off) : tot_x,
          want_drho_tot ? (tot_y + off) : tot_y,
          want_drho_tot ? (tot_z + off) : tot_z, e0, edge);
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
    const double fa_v = (nda > drho_cutoff)
                            ? (2.0 * vs3[0])
                            : ((2.0 * vs3[0] * nda) / drho_cutoff);
    const double fb_v = (ndb > drho_cutoff)
                            ? (2.0 * vs3[2])
                            : ((2.0 * vs3[2] * ndb) / drho_cutoff);
    dra_x[j] = ax * fa_v;
    dra_y[j] = ay * fa_v;
    dra_z[j] = az * fa_v;
    drb_x[j] = bx * fb_v;
    drb_y[j] = by * fb_v;
    drb_z[j] = bz * fb_v;
    return (ec + ex) * (rp2[0] + rp2[1]);
  };

  double exc_sum = 0.0;
#pragma omp parallel reduction(+ : exc_sum) if (n >= kXcOmpMin)
  {
    int64_t lo = 0, hi = 0;
    cp2k::hpc::omp_chunk_bounds(n, lo, hi);
    alignas(64) double e0[kEdgeChunk];
    alignas(64) int8_t edge[kEdgeChunk];
    for (int64_t off = lo; off < hi; off += kEdgeChunk) {
      const int64_t len = (hi - off < kEdgeChunk) ? (hi - off) : kEdgeChunk;
      const int32_t any_e = xc_fused_optb86b_pw92_pol_dyn(
          len, rho_cutoff, drho_cutoff, rhoa + off, rhob + off, dra_x + off,
          dra_y + off, dra_z + off, drb_x + off, drb_y + off, drb_z + off,
          vxa + off, vxb + off, want_drho_tot,
          want_drho_tot ? (tot_x + off) : tot_x,
          want_drho_tot ? (tot_y + off) : tot_y,
          want_drho_tot ? (tot_z + off) : tot_z, e0, edge);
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
