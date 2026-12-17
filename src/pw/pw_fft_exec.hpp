/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Distributed 3D Plane-FFT & Ray-Space Execution Engines                    */
/*----------------------------------------------------------------------------*/
#ifndef PW_FFT_EXEC_HPP
#define PW_FFT_EXEC_HPP

#include "pw_fft_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cp2k::pw {

#if defined(__FFTW3)

/* Distributed Real (r3d <-> c1d) 3D FFT stages */
void r3d_yz_fw_pack(PwPlan &p, const double *r3d);
void r3d_x_fw_gather(PwPlan &p, double scale, double *pw_c1d);
void r3d_scatter_x_bw(PwPlan &p, const double *pw_c1d);
void r3d_yz_bw_unpack(PwPlan &p, double *r3d);
void r3d_x_fw_gather_gidx_add(PwPlan &p, double scale, const int32_t *gidx,
                              double *pw_c1d_fine);
void r3d_scatter_gidx_x_bw(PwPlan &p, const double *pw_c1d_fine,
                           const int32_t *gidx);
void r3d_yz_bw_unpack_scale(PwPlan &p, double scale, double *r3d);

/* Distributed Complex (c3d <-> c1d) 3D FFT stages */
void c3d_yz_fw_pack(PwPlan &p, const double *c3d);
void c3d_x_fw(PwPlan &p, double *gin);
void c3d_x_bw(PwPlan &p, const double *gin);
void c3d_yz_bw_unpack(PwPlan &p, double *c3d);

/* Shared YZ plane <-> ray-transfer & loop drivers */
template <bool IsPack>
inline void transfer_plane_rr(const PwPlan &p, fftw_complex *rr_base,
                              int32_t ix, fftw_complex *c_out,
                              bool use_half) noexcept {
  const int32_t np = p.np;
  const bool use_owner = use_half && p.lease.using_owner;
  const int32_t *nray = use_half ? p.nray_half.data() : p.nray_full.data();
  const int32_t *pitch = use_half ? p.pitch_half.data() : p.pitch_full.data();
  const int32_t *disp32 =
      IsPack ? (use_half ? p.fw_sd_half.data() : p.fw_sd_full.data())
             : (use_half ? p.bw_rd_half.data() : p.bw_rd_full.data());
  const int64_t *disp64 = use_owner ? p.owner_write_disp.data() : nullptr;
  auto disp_of = [&](int32_t ip) noexcept -> int64_t {
    return use_owner ? disp64[ip] : static_cast<int64_t>(disp32[ip]);
  };
  const int32_t *lin = use_half ? p.half_lin.data() : p.full_lin.data();
  const int32_t *off = use_half ? p.half_lin_off.data() : p.full_lin_off.data();
  const int32_t *toff =
      use_half ? (p.half_tile_off.empty() ? nullptr : p.half_tile_off.data())
               : (p.full_tile_off.empty() ? nullptr : p.full_tile_off.data());
  const int32_t ntiles = use_half ? p.half_ntiles : p.full_ntiles;
  double *plane = reinterpret_cast<double *>(c_out);

  if constexpr (!IsPack) {
    if (!p.is_full_plane) {
      const int64_t npts =
          static_cast<int64_t>(p.ny) * (use_half ? p.nz_h : p.nz);
      std::memset(plane, 0, static_cast<size_t>(npts) * 2 * sizeof(double));
    }
  }

  auto copy_seg = [&](const int32_t *idx, double *rr_seg, int32_t len,
                      bool check_contig) {
    if (check_contig && idx[len - 1] - idx[0] == len - 1) {
      if constexpr (IsPack)
        std::memcpy(rr_seg, plane + 2LL * idx[0],
                    static_cast<size_t>(len) * 2 * sizeof(double));
      else
        std::memcpy(plane + 2LL * idx[0], rr_seg,
                    static_cast<size_t>(len) * 2 * sizeof(double));
      return;
    }
    int32_t k = 0;
    for (; k + 4 <= len; k += 4) {
      if constexpr (IsPack) {
        std::memcpy(rr_seg + 2LL * (k + 0), plane + 2LL * idx[k + 0],
                    2 * sizeof(double));
        std::memcpy(rr_seg + 2LL * (k + 1), plane + 2LL * idx[k + 1],
                    2 * sizeof(double));
        std::memcpy(rr_seg + 2LL * (k + 2), plane + 2LL * idx[k + 2],
                    2 * sizeof(double));
        std::memcpy(rr_seg + 2LL * (k + 3), plane + 2LL * idx[k + 3],
                    2 * sizeof(double));
      } else {
        std::memcpy(plane + 2LL * idx[k + 0], rr_seg + 2LL * (k + 0),
                    2 * sizeof(double));
        std::memcpy(plane + 2LL * idx[k + 1], rr_seg + 2LL * (k + 1),
                    2 * sizeof(double));
        std::memcpy(plane + 2LL * idx[k + 2], rr_seg + 2LL * (k + 2),
                    2 * sizeof(double));
        std::memcpy(plane + 2LL * idx[k + 3], rr_seg + 2LL * (k + 3),
                    2 * sizeof(double));
      }
    }
    for (; k < len; ++k) {
      if constexpr (IsPack) {
        rr_seg[2LL * k + 0] = plane[2LL * idx[k] + 0];
        rr_seg[2LL * k + 1] = plane[2LL * idx[k] + 1];
      } else {
        plane[2LL * idx[k] + 0] = rr_seg[2LL * k + 0];
        plane[2LL * idx[k] + 1] = rr_seg[2LL * k + 1];
      }
    }
  };

  if (toff && ntiles > 0) {
    for (int32_t it = 0; it < ntiles; ++it) {
      const int32_t *row0 = toff + static_cast<int64_t>(it) * np;
      const int32_t *row1 = row0 + np;
      for (int32_t ip = 0; ip < np; ++ip) {
        const int32_t ir0 = row0[ip], len = row1[ip] - ir0;
        if (len <= 0)
          continue;
        double *rr_seg = reinterpret_cast<double *>(
            rr_base + disp_of(ip) + static_cast<int64_t>(ix) * pitch[ip] + ir0);
        copy_seg(lin + off[ip] + ir0, rr_seg, len, true);
      }
    }
    if constexpr (IsPack) {
      for (int32_t ip = 0; ip < np; ++ip) {
        const int32_t nr = nray[ip], pr = pitch[ip];
        if (pr > nr && nr > 0) {
          double *dst = reinterpret_cast<double *>(
              rr_base + disp_of(ip) + static_cast<int64_t>(ix) * pr);
          for (int32_t r = nr; r < pr; ++r)
            dst[2LL * r + 0] = dst[2LL * r + 1] = 0.0;
        }
      }
    }
    return;
  }

  for (int32_t ip = 0; ip < np; ++ip) {
    const int32_t nr = nray[ip];
    if (nr <= 0)
      continue;
    const int32_t pr = pitch[ip];
    double *rr_seg = reinterpret_cast<double *>(
        rr_base + disp_of(ip) + static_cast<int64_t>(ix) * pr);
    copy_seg(lin + off[ip], rr_seg, nr, false);
    if constexpr (IsPack) {
      for (int32_t r = nr; r < pr; ++r)
        rr_seg[2LL * r + 0] = rr_seg[2LL * r + 1] = 0.0;
    }
  }
}

inline int64_t select_c_pl_step(FftwBuffer<fftw_complex> &c_pl,
                                int64_t plane_c) noexcept {
  if (plane_c <= 0)
    return 0;
  const size_t uplane = static_cast<size_t>(plane_c);
  if (uplane <= SIZE_MAX / 8ULL && c_pl.ensure(8ULL * uplane))
    return 8;
  if (uplane <= SIZE_MAX / 4ULL) {
    const size_t need4 = 4ULL * uplane;
    if ((c_pl.data() && c_pl.size() >= need4) || c_pl.ensure(need4))
      return 4;
  }
  return 0;
}

template <class PackStrip>
inline void run_pair_yz_fw(PwPlan &p, PackStrip &&pack_strip) {
  const int32_t nx_loc = p.nx_loc, nz = p.nz;
  if (nx_loc <= 0)
    return;
  if (!p.fftw.c2c_ready && !PwPlanRegistry::instance().ensure_c2c_plans(p))
    return;
  const int64_t plane_c = static_cast<int64_t>(nz) * p.ny_pad_c;
  fftw_complex *rr_base = p.rr_data(true);
  if (!rr_base)
    return;

  cp2k::hpc::parallel_range(
      nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
        auto &ws = p.fftw.thr[tid];
        const int64_t x_step = select_c_pl_step(ws.c_pl, plane_c);
        if (x_step <= 0)
          return;
        double *pl = ws.c_pl.as_double();
        for (int64_t x0 = x_lo; x0 < x_hi; x0 += x_step) {
          const int32_t bx = (x0 + x_step <= x_hi)
                                 ? static_cast<int32_t>(x_step)
                                 : static_cast<int32_t>(x_hi - x0);
          pack_strip(static_cast<int32_t>(x0), bx, pl);
          for (int32_t k = 0; k < bx; ++k) {
            fftw_execute_dft(p.fftw.c2c_z_fw.get(), ws.c_pl.data() + k * plane_c,
                             ws.c_tmp.data());
            fftw_execute_dft(p.fftw.c2c_y_fw.get(), ws.c_tmp.data(),
                             ws.c_out.data());
            transfer_plane_rr<true>(p, rr_base, static_cast<int32_t>(x0 + k),
                                    ws.c_out.data(), false);
          }
        }
      });
}

template <class ExtractStrip>
inline void run_r3d_yz_fw(PwPlan &p, ExtractStrip &&extract_strip) {
  if (p.nx_loc <= 0)
    return;
  if (!p.fftw.r2c_ready && !PwPlanRegistry::instance().ensure_r2c_plans(p))
    return;
  const int64_t plane_sz = static_cast<int64_t>(p.nz) * p.ny_pad_r;
  fftw_complex *rr_base = p.rr_data(!p.is_half);
  if (!rr_base)
    return;

  cp2k::hpc::parallel_range(
      p.nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
        auto &ws = p.fftw.thr[tid];
        for (int64_t x0 = x_lo; x0 < x_hi; x0 += 8) {
          const int32_t bx =
              (x0 + 8 <= x_hi) ? 8 : static_cast<int32_t>(x_hi - x0);
          extract_strip(static_cast<int32_t>(x0), bx, ws.r_pl.data());
          for (int32_t b = 0; b < bx; ++b) {
            fftw_execute_dft_r2c(p.fftw.r2c_z.get(), ws.r_pl.data() + b * plane_sz,
                                 ws.c_tmp.data());
            fftw_execute_dft(p.fftw.c2c_y_half_fw.get(), ws.c_tmp.data(),
                             ws.c_out.data());
            if (p.is_half) {
              transfer_plane_rr<true>(p, rr_base, static_cast<int32_t>(x0 + b),
                                      ws.c_out.data(), true);
            } else {
              const double *src = ws.c_out.as_double();
              for (int32_t ip = 0; ip < p.np; ++ip) {
                const int32_t nr = p.nray_full[ip];
                if (nr <= 0)
                  continue;
                const int32_t pr = p.pitch_full[ip];
                const int32_t *rmap =
                    p.full_r2c_src.data() + p.full_lin_off[ip];
                double *dst = reinterpret_cast<double *>(
                    rr_base + p.fw_sd_full[ip] + (x0 + b) * pr);
                for (int32_t ir = 0; ir < nr; ++ir) {
                  const int32_t m = rmap[ir];
                  if (m >= 0) {
                    dst[2LL * ir + 0] = src[2LL * m + 0];
                    dst[2LL * ir + 1] = src[2LL * m + 1];
                  } else {
                    const int32_t mc = ~m;
                    dst[2LL * ir + 0] = src[2LL * mc + 0];
                    dst[2LL * ir + 1] = -src[2LL * mc + 1];
                  }
                }
                for (int32_t r = nr; r < pr; ++r)
                  dst[2LL * r + 0] = dst[2LL * r + 1] = 0.0;
              }
            }
          }
        }
      });
}

template <class ScatterStrip>
inline void run_r3d_yz_bw(PwPlan &p, ScatterStrip &&scatter_strip) {
  if (p.nx_loc <= 0)
    return;
  if (!p.fftw.r2c_ready && !PwPlanRegistry::instance().ensure_r2c_plans(p))
    return;
  const int64_t plane_sz = static_cast<int64_t>(p.nz) * p.ny_pad_r;
  const int64_t half_plane_pts = static_cast<int64_t>(p.ny) * p.nz_h;
  fftw_complex *rr_base = p.rr_data(!p.is_half);
  if (!rr_base)
    return;

  cp2k::hpc::parallel_range(
      p.nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
        auto &ws = p.fftw.thr[tid];
        for (int64_t x0 = x_lo; x0 < x_hi; x0 += 8) {
          const int32_t bx =
              (x0 + 8 <= x_hi) ? 8 : static_cast<int32_t>(x_hi - x0);
          for (int32_t b = 0; b < bx; ++b) {
            if (p.is_half) {
              transfer_plane_rr<false>(p, rr_base, static_cast<int32_t>(x0 + b),
                                       ws.c_out.data(), true);
            } else {
              double *dst = ws.c_out.as_double();
              std::memset(dst, 0,
                          static_cast<size_t>(half_plane_pts) * 2 *
                              sizeof(double));
              for (int32_t ip = 0; ip < p.np; ++ip) {
                const int32_t nr = p.nray_full[ip];
                if (nr <= 0)
                  continue;
                const int32_t pr = p.pitch_full[ip], off = p.full_lin_off[ip];
                const int32_t *dmap = p.full_c2r_dst.data() + off;
                const int32_t *cmap = p.full_c2r_conj.data() + off;
                const int32_t *mmap = p.full_c2r_mir.data() + off;
                const double *src = reinterpret_cast<const double *>(
                    rr_base + p.bw_rd_full[ip] + (x0 + b) * pr);
                for (int32_t ir = 0; ir < nr; ++ir) {
                  const double vr = 0.5 * src[2LL * ir + 0];
                  const double vi = 0.5 * src[2LL * ir + 1];
                  const int32_t d = dmap[ir], c = cmap[ir];
                  dst[2LL * d + 0] += vr;
                  dst[2LL * d + 1] += (c == 1) ? -vi : vi;
                  if (c == 2) {
                    const int32_t m = mmap[ir];
                    dst[2LL * m + 0] += vr;
                    dst[2LL * m + 1] -= vi;
                  }
                }
              }
            }
            fftw_execute_dft(p.fftw.c2c_y_half_bw.get(), ws.c_out.data(),
                             ws.c_tmp.data());
            fftw_execute_dft_c2r(p.fftw.c2r_z.get(), ws.c_tmp.data(),
                                 ws.r_pl.data() + b * plane_sz);
          }
          scatter_strip(static_cast<int32_t>(x0), bx, ws.r_pl.data());
        }
      });
}

/* Paired real-pair ray-space YZ stages */
void pair_yz_fw_pack(PwPlan &p, const double *a, const double *b, double sa,
                     double sb);
void pair_scaled_yz_fw_pack(PwPlan &p, const double *a, const double *b,
                            const double *scale_a, const double *scale_b,
                            double sa, double sb);
void pair_yz_bw_unpack(PwPlan &p, double *a, double *b, int32_t add_mode);
int32_t pair_scatter_store(PwPlan &p, const double *rho_g1,
                           const double *rho_g2);

/* Unified ray-space X-FFT & derivative operations (use_half_mode: false=pair,
 * true=r3d-half) */
void ray_x_fw_store(PwPlan &p, double scale, bool use_half_mode);
void ray_derive_x_bw(PwPlan &p, int32_t dir0, double b_dir, int32_t nyq,
                     bool use_half_mode);
void ray_x_fw_derive_accum(PwPlan &p, int32_t dir0, double b_dir, int32_t nyq,
                           double scale, int32_t accum, bool use_half_mode);
void ray_x_bw_from_store(PwPlan &p, bool use_half_mode);

/* Real 3D ray-space helper stages */
void r3d_scatter_store(PwPlan &p, const double *pw_c1d);
void r3d_yz_bw_unpack_add(PwPlan &p, double *r3d);

#endif /* __FFTW3 */

} // namespace cp2k::pw

#endif /* PW_FFT_EXEC_HPP */
