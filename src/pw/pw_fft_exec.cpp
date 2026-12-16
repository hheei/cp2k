/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Distributed 3D Plane-FFT & Ray-Space Execution Engines                    */
/*----------------------------------------------------------------------------*/
#include "pw_fft_exec.hpp"
#include "pw_ops.hpp"
#include "pw_ray_strips.hpp"
#include "pw_transpose.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace cp2k::pw {

#if defined(__FFTW3)

namespace {

using cp2k::hpc::parallel_range;

inline double miller_g_eff(int32_t k0, int32_t n, double b_dir,
                           int32_t nyq) noexcept {
  const int32_t k = (k0 <= (n - 1) / 2) ? k0 : (k0 - n);
  return (k == nyq) ? 0.0 : (b_dir * static_cast<double>(k));
}

inline void zero_sb_pad(fftw_complex *sb, int32_t nx, int32_t nr,
                        int32_t pr) noexcept {
  if (pr <= nr)
    return;
  for (int32_t ix = 0; ix < nx; ++ix) {
    for (int32_t r = nr; r < pr; ++r) {
      sb[static_cast<int64_t>(ix) * pr + r][0] = 0.0;
      sb[static_cast<int64_t>(ix) * pr + r][1] = 0.0;
    }
  }
}

/* Unified templated plane <-> rr_buf pack/unpack */
template <class OnBatch, class OnSingle>
inline void run_x_fw_chunked(PwPlan &p, int32_t nrays, int32_t pitch,
                             const fftw_complex *sb, OnBatch &&on_batch,
                             OnSingle &&on_single) {
  if (nrays <= 0)
    return;
  const int32_t nx = p.nx;
  const double *sb_d = reinterpret_cast<const double *>(sb);
  parallel_range(nrays, 32, p.nthreads,
                 [&](int tid, int64_t r_lo, int64_t r_hi) {
                   fftw_complex *xa = p.fftw.thr[tid].x_a.data();
                   fftw_complex *xb = p.fftw.thr[tid].x_b.data();
                   int64_t r0 = r_lo;
                   for (; r0 + kPwXChunk <= r_hi; r0 += kPwXChunk) {
                     pw_transpose_c128_2d(kPwXChunk, nx, sb_d + 2LL * r0, pitch,
                                          reinterpret_cast<double *>(xa), nx);
                     on_batch(r0, xa, xb);
                   }
                   for (; r0 < r_hi; ++r0) {
                     for (int32_t ix = 0; ix < nx; ++ix) {
                       xa[ix][0] = sb[static_cast<int64_t>(ix) * pitch + r0][0];
                       xa[ix][1] = sb[static_cast<int64_t>(ix) * pitch + r0][1];
                     }
                     on_single(r0, xa, xb);
                   }
                 });
}

template <class ExecBatch, class ExecSingle>
inline void run_x_bw_chunked(PwPlan &p, int32_t nrays, int32_t pitch,
                             fftw_complex *sb, ExecBatch &&exec_batch,
                             ExecSingle &&exec_single) {
  if (nrays <= 0)
    return;
  const int32_t nx = p.nx;
  double *sb_d = reinterpret_cast<double *>(sb);
  parallel_range(
      nrays, 32, p.nthreads, [&](int tid, int64_t r_lo, int64_t r_hi) {
        auto &ws = p.fftw.thr[tid];
        const size_t need8 =
            static_cast<size_t>(kPwXChunk) * static_cast<size_t>(nx);
        const bool can_b16 =
            (need8 <= SIZE_MAX / 2ULL) && ws.x_b.ensure(2ULL * need8);
        const bool can_b8 =
            can_b16 || (ws.x_b.data() && ws.x_b.size() >= need8) ||
            ws.x_b.ensure(need8);
        if (!ws.x_a.ensure(need8) ||
            (!can_b8 && !ws.x_b.ensure(static_cast<size_t>(nx))))
          return;
        fftw_complex *xa = ws.x_a.data();
        fftw_complex *xb = ws.x_b.data();
        int64_t r0 = r_lo;
        if (can_b16) {
          for (; r0 + 2 * kPwXChunk <= r_hi; r0 += 2 * kPwXChunk) {
            exec_batch(r0, xa, xb);
            exec_batch(r0 + kPwXChunk, xa, xb + static_cast<int64_t>(kPwXChunk) * nx);
            pw_transpose_c128_2d(nx, 2 * kPwXChunk,
                                 reinterpret_cast<const double *>(xb), nx,
                                 sb_d + 2LL * r0, pitch);
          }
        }
        if (can_b8) {
          for (; r0 + kPwXChunk <= r_hi; r0 += kPwXChunk) {
            exec_batch(r0, xa, xb);
            pw_transpose_c128_2d(nx, kPwXChunk,
                                 reinterpret_cast<const double *>(xb), nx,
                                 sb_d + 2LL * r0, pitch);
          }
        }
        for (; r0 < r_hi; ++r0) {
          exec_single(r0, xa, xb);
          for (int32_t ix = 0; ix < nx; ++ix) {
            sb[static_cast<int64_t>(ix) * pitch + r0][0] = xb[ix][0];
            sb[static_cast<int64_t>(ix) * pitch + r0][1] = xb[ix][1];
          }
        }
      });
  zero_sb_pad(sb, nx, nrays, pitch);
}

inline void scatter_c1d_to_rays(const PwPlan &p, const double *pw_c1d,
                                double *dst) {
  const int32_t nx = p.nx, ngpts = p.ngpts;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0)
    return;
  const int64_t n_pts = static_cast<int64_t>(nx) * nr;
  if (ngpts <= 0) {
    std::memset(dst, 0, static_cast<size_t>(n_pts) * 2 * sizeof(double));
    return;
  }

  if (p.is_half) {
    if (p.grid_span == kPwGridHalfspace) {
      std::memset(dst, 0, static_cast<size_t>(n_pts) * 2 * sizeof(double));
      for (size_t k = 0; k < p.hs_scat_pos_gpt.size(); ++k) {
        const int32_t g = p.hs_scat_pos_gpt[k], d = p.hs_scat_pos_dst[k];
        dst[2LL * d + 0] = pw_c1d[2LL * g + 0];
        dst[2LL * d + 1] = pw_c1d[2LL * g + 1];
      }
      const int32_t *sneg = p.hs_scat_neg.data();
      parallel_range(ngpts, 4096, p.nthreads, [&](int, int64_t g0, int64_t g1) {
        for (int64_t g = g0; g < g1; ++g) {
          if (g + 24 < g1)
            __builtin_prefetch(dst + 2LL * sneg[g + 24], 1, 3);
          const int32_t d = sneg[g];
          dst[2LL * d + 0] = pw_c1d[2LL * g + 0];
          dst[2LL * d + 1] = -pw_c1d[2LL * g + 1];
        }
      });
      for (size_t k = 0; k < p.hs_nyq_pair_a.size(); ++k) {
        const int32_t a = p.hs_nyq_pair_a[k], b = p.hs_nyq_pair_b[k];
        const double sr = 0.5 * (dst[2LL * a] + dst[2LL * b]);
        const double si = 0.5 * (dst[2LL * a + 1] - dst[2LL * b + 1]);
        dst[2LL * a] = sr;
        dst[2LL * a + 1] = si;
        dst[2LL * b] = sr;
        dst[2LL * b + 1] = -si;
      }
      for (int32_t k = 0; k < p.hs_n_self_conj; ++k)
        dst[2LL * p.hs_self_conj_dst[k] + 1] = 0.0;
    } else {
      if (p.fs_sym_pos.empty() || p.fs_sym_neg.empty()) {
        std::memset(dst, 0, static_cast<size_t>(n_pts) * 2 * sizeof(double));
        return;
      }
      const int32_t *spos = p.fs_sym_pos.data();
      const int32_t *sneg = p.fs_sym_neg.data();
      if (p.fs_sym_all_present) {
        parallel_range(
            n_pts, 4096, p.nthreads, [&](int, int64_t k0, int64_t k1) {
              for (int64_t k = k0; k < k1; ++k) {
                if (k + 16 < k1) {
                  __builtin_prefetch(pw_c1d + 2LL * spos[k + 16], 0, 3);
                  __builtin_prefetch(pw_c1d + 2LL * sneg[k + 16], 0, 3);
                }
                const int32_t gp = spos[k], gn = sneg[k];
                dst[2LL * k + 0] =
                    0.5 * (pw_c1d[2LL * gp + 0] + pw_c1d[2LL * gn + 0]);
                dst[2LL * k + 1] =
                    0.5 * (pw_c1d[2LL * gp + 1] - pw_c1d[2LL * gn + 1]);
              }
            });
      } else {
        parallel_range(
            n_pts, 4096, p.nthreads, [&](int, int64_t k0, int64_t k1) {
              for (int64_t k = k0; k < k1; ++k) {
                const int32_t gp = spos[k], gn = sneg[k];
                const double pr_v = (gp >= 0) ? pw_c1d[2LL * gp + 0] : 0.0;
                const double pi_v = (gp >= 0) ? pw_c1d[2LL * gp + 1] : 0.0;
                const double nr_v = (gn >= 0) ? pw_c1d[2LL * gn + 0] : 0.0;
                const double ni_v = (gn >= 0) ? pw_c1d[2LL * gn + 1] : 0.0;
                dst[2LL * k + 0] = 0.5 * (pr_v + nr_v);
                dst[2LL * k + 1] = 0.5 * (pi_v - ni_v);
              }
            });
      }
    }
  } else {
    if (p.grid_span != kPwGridFullspace || p.spherical ||
        static_cast<int64_t>(ngpts) != n_pts)
      std::memset(dst, 0, static_cast<size_t>(n_pts) * 2 * sizeof(double));
    for (int64_t g = 0; g < static_cast<int64_t>(p.gmap_full_pos.size()); ++g) {
      const int32_t d = p.gmap_full_pos[g];
      dst[2LL * d + 0] = pw_c1d[2LL * g + 0];
      dst[2LL * d + 1] = pw_c1d[2LL * g + 1];
    }
    for (int64_t g = 0; g < static_cast<int64_t>(p.gmap_full_neg.size()); ++g) {
      const int32_t d = p.gmap_full_neg[g];
      dst[2LL * d + 0] = pw_c1d[2LL * g + 0];
      dst[2LL * d + 1] = -pw_c1d[2LL * g + 1];
    }
  }
}

/* Fused gidx-gather + scatter_c1d_to_rays: reads fine[gidx[g]-1] for each
 * coarse mode g in [0, p.ngpts), preserving exact zeroing & Hermitian proj. */
inline void scatter_c1d_gidx_to_rays(const PwPlan &p, const double *pw_c1d_fine,
                                     const int32_t *gidx, double *dst) {
  const int32_t nx = p.nx, ngpts = p.ngpts;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0)
    return;
  const int64_t n_pts = static_cast<int64_t>(nx) * nr;
  if (ngpts <= 0) {
    std::memset(dst, 0, static_cast<size_t>(n_pts) * 2 * sizeof(double));
    return;
  }

  if (p.is_half) {
    if (p.grid_span == kPwGridHalfspace) {
      std::memset(dst, 0, static_cast<size_t>(n_pts) * 2 * sizeof(double));
      for (size_t k = 0; k < p.hs_scat_pos_gpt.size(); ++k) {
        const int32_t g = p.hs_scat_pos_gpt[k], d = p.hs_scat_pos_dst[k];
        const int64_t fg = static_cast<int64_t>(gidx[g]) - 1;
        dst[2LL * d + 0] = pw_c1d_fine[2LL * fg + 0];
        dst[2LL * d + 1] = pw_c1d_fine[2LL * fg + 1];
      }
      const int32_t *sneg = p.hs_scat_neg.data();
      parallel_range(ngpts, 4096, p.nthreads, [&](int, int64_t g0, int64_t g1) {
        for (int64_t g = g0; g < g1; ++g) {
          if (g + 24 < g1) {
            __builtin_prefetch(dst + 2LL * sneg[g + 24], 1, 3);
            __builtin_prefetch(
                pw_c1d_fine + 2LL * (static_cast<int64_t>(gidx[g + 24]) - 1), 0,
                3);
          }
          const int32_t d = sneg[g];
          const int64_t fg = static_cast<int64_t>(gidx[g]) - 1;
          dst[2LL * d + 0] = pw_c1d_fine[2LL * fg + 0];
          dst[2LL * d + 1] = -pw_c1d_fine[2LL * fg + 1];
        }
      });
      for (size_t k = 0; k < p.hs_nyq_pair_a.size(); ++k) {
        const int32_t a = p.hs_nyq_pair_a[k], b = p.hs_nyq_pair_b[k];
        const double sr = 0.5 * (dst[2LL * a] + dst[2LL * b]);
        const double si = 0.5 * (dst[2LL * a + 1] - dst[2LL * b + 1]);
        dst[2LL * a] = sr;
        dst[2LL * a + 1] = si;
        dst[2LL * b] = sr;
        dst[2LL * b + 1] = -si;
      }
      for (int32_t k = 0; k < p.hs_n_self_conj; ++k)
        dst[2LL * p.hs_self_conj_dst[k] + 1] = 0.0;
    } else {
      const int32_t *spos = p.fs_sym_pos.data();
      const int32_t *sneg = p.fs_sym_neg.data();
      if (p.fs_sym_all_present) {
        parallel_range(
            n_pts, 4096, p.nthreads, [&](int, int64_t k0, int64_t k1) {
              for (int64_t k = k0; k < k1; ++k) {
                if (k + 16 < k1) {
                  __builtin_prefetch(
                      pw_c1d_fine +
                          2LL * (static_cast<int64_t>(gidx[spos[k + 16]]) - 1),
                      0, 3);
                  __builtin_prefetch(
                      pw_c1d_fine +
                          2LL * (static_cast<int64_t>(gidx[sneg[k + 16]]) - 1),
                      0, 3);
                }
                const int64_t fp = static_cast<int64_t>(gidx[spos[k]]) - 1;
                const int64_t fn = static_cast<int64_t>(gidx[sneg[k]]) - 1;
                dst[2LL * k + 0] =
                    0.5 * (pw_c1d_fine[2LL * fp + 0] + pw_c1d_fine[2LL * fn + 0]);
                dst[2LL * k + 1] =
                    0.5 * (pw_c1d_fine[2LL * fp + 1] - pw_c1d_fine[2LL * fn + 1]);
              }
            });
      } else {
        parallel_range(
            n_pts, 4096, p.nthreads, [&](int, int64_t k0, int64_t k1) {
              for (int64_t k = k0; k < k1; ++k) {
                const int32_t gp = spos[k], gn = sneg[k];
                const int64_t fp =
                    (gp >= 0) ? (static_cast<int64_t>(gidx[gp]) - 1) : -1;
                const int64_t fn =
                    (gn >= 0) ? (static_cast<int64_t>(gidx[gn]) - 1) : -1;
                const double pr_v =
                    (fp >= 0) ? pw_c1d_fine[2LL * fp + 0] : 0.0;
                const double pi_v =
                    (fp >= 0) ? pw_c1d_fine[2LL * fp + 1] : 0.0;
                const double nr_v =
                    (fn >= 0) ? pw_c1d_fine[2LL * fn + 0] : 0.0;
                const double ni_v =
                    (fn >= 0) ? pw_c1d_fine[2LL * fn + 1] : 0.0;
                dst[2LL * k + 0] = 0.5 * (pr_v + nr_v);
                dst[2LL * k + 1] = 0.5 * (pi_v - ni_v);
              }
            });
      }
    }
  } else {
    if (p.grid_span != kPwGridFullspace || p.spherical ||
        static_cast<int64_t>(ngpts) != n_pts)
      std::memset(dst, 0, static_cast<size_t>(n_pts) * 2 * sizeof(double));
    for (int64_t g = 0; g < static_cast<int64_t>(p.gmap_full_pos.size()); ++g) {
      const int32_t d = p.gmap_full_pos[g];
      const int64_t fg = static_cast<int64_t>(gidx[g]) - 1;
      dst[2LL * d + 0] = pw_c1d_fine[2LL * fg + 0];
      dst[2LL * d + 1] = pw_c1d_fine[2LL * fg + 1];
    }
    for (int64_t g = 0; g < static_cast<int64_t>(p.gmap_full_neg.size()); ++g) {
      const int32_t d = p.gmap_full_neg[g];
      const int64_t fg = static_cast<int64_t>(gidx[g]) - 1;
      dst[2LL * d + 0] = pw_c1d_fine[2LL * fg + 0];
      dst[2LL * d + 1] = -pw_c1d_fine[2LL * fg + 1];
    }
  }
}

inline void exec_x_bw_r3d(PwPlan &p, fftw_complex *src_rays) {
  const int32_t nx = p.nx;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0)
    return;
  const int32_t pr =
      p.is_half ? p.pitch_half[p.my_pos] : p.pitch_full[p.my_pos];
  const bool use_chunk = p.is_half ? (p.use_chunk_x_half || !p.fftw.x_str_bw_half)
                                   : (p.use_chunk_x_full || !p.fftw.x_str_bw_full);
  fftw_complex *sb_base = p.sb_data(!p.is_half);
  if (!sb_base || !src_rays)
    return;
  if (use_chunk) {
    run_x_bw_chunked(
        p, nr, pr, sb_base,
        [&](int64_t r0, fftw_complex *, fftw_complex *xb) {
          fftw_execute_dft(p.fftw.x_bw_b8.get(), src_rays + r0 * nx, xb);
        },
        [&](int64_t r0, fftw_complex *, fftw_complex *xb) {
          fftw_execute_dft(p.fftw.x_bw_b1.get(), src_rays + r0 * nx, xb);
        });
  } else {
    fftw_execute_dft((p.is_half ? p.fftw.x_str_bw_half : p.fftw.x_str_bw_full).get(),
                     src_rays, sb_base);
    zero_sb_pad(sb_base, nx, nr, pr);
  }
}

/* Unified ray-space derivative kernel (replaces 4x duplicated gx/apply_ray
 * code). */
struct RayDerivParams {
  int32_t nr;
  int32_t pr;
  const int32_t *ky0;
  const int32_t *kz0;
};

inline RayDerivParams select_ray_mode(const PwPlan &p,
                                      bool use_half_mode) noexcept {
  const bool half = use_half_mode && (p.is_half != 0);
  return {
      half ? p.nrays_self_half : p.nrays_self_full,
      half ? p.pitch_half[p.my_pos] : p.pitch_full[p.my_pos],
      half ? p.self_ky0_half.data() : p.self_ky0.data(),
      half ? p.self_kz0_half.data() : p.self_kz0.data(),
  };
}

inline void apply_ray_ig(int32_t nx, int32_t ny, int32_t nz, int32_t dir0,
                         double b_dir, int32_t nyq, double scale, int32_t accum,
                         const int32_t *ky0, const int32_t *kz0, int64_t ray,
                         const double *src, double *dst) noexcept {
  if (dir0 == 0) {
    constexpr int32_t kStrip = 64;
    alignas(64) double gx_strip[kStrip];
    for (int32_t lx0 = 0; lx0 < nx; lx0 += kStrip) {
      const int32_t chunk = (nx - lx0 < kStrip) ? (nx - lx0) : kStrip;
      for (int32_t k = 0; k < chunk; ++k)
        gx_strip[k] = miller_g_eff(lx0 + k, nx, b_dir, nyq);
      ig_mul<1>(chunk, gx_strip, scale, src + 2LL * lx0, dst + 2LL * lx0,
                accum);
    }
  } else {
    const double gv =
        scale * ((dir0 == 1) ? miller_g_eff(ky0[ray], ny, b_dir, nyq)
                             : miller_g_eff(kz0[ray], nz, b_dir, nyq));
    ig_mul<0>(nx, &gv, 1.0, src, dst, accum);
  }
}

} // namespace

/* ============================================================================
 * 1. Distributed Real (r3d <-> c1d) 3D FFT Stages
 * ============================================================================
 */
void r3d_yz_fw_pack(PwPlan &p, const double *r3d) {
  run_r3d_yz_fw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    pw_extract_r3d_strip(r3d, p.nx_loc, p.ny, p.nz, x0, bx, p.ny_pad_r, r_pl);
  });
}

void r3d_x_fw_gather(PwPlan &p, double scale, double *pw_c1d) {
  const int32_t nx = p.nx, ngpts = p.ngpts;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  const int32_t pr =
      p.is_half ? p.pitch_half[p.my_pos] : p.pitch_full[p.my_pos];
  const bool use_chunk = p.is_half ? (p.use_chunk_x_half || !p.fftw.x_str_fw_half)
                                   : (p.use_chunk_x_full || !p.fftw.x_str_fw_full);
  if (nr > 0) {
    if (!p.ensure_aux(static_cast<size_t>(nx) * nr))
      return;
    fftw_complex *sb_base = p.sb_data(!p.is_half);
    fftw_complex *aux_base = p.aux_data();
    if (!sb_base || !aux_base)
      return;
    if (use_chunk) {
      run_x_fw_chunked(
          p, nr, pr, sb_base,
          [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
            fftw_execute_dft(p.fftw.x_fw_b8.get(), xa, aux_base + r0 * nx);
          },
          [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
            fftw_execute_dft(p.fftw.x_fw_b1.get(), xa, aux_base + r0 * nx);
          });
    } else {
      fftw_execute_dft(
          (p.is_half ? p.fftw.x_str_fw_half : p.fftw.x_str_fw_full).get(), sb_base,
          aux_base);
    }
  }
  if (ngpts <= 0)
    return;
  const double *src = p.aux_as_double();
  if (!src)
    return;
  if (p.is_half) {
    if (p.gmap_half_gather.empty())
      return;
    const int32_t *gmap = p.gmap_half_gather.data();
    parallel_range(ngpts, 4096, p.nthreads, [&](int, int64_t g0, int64_t g1) {
      for (int64_t g = g0; g < g1; ++g) {
        if (g + 16 < g1) {
          const int32_t pm = gmap[g + 16];
          __builtin_prefetch(src + 2LL * (pm >= 0 ? pm : ~pm), 0, 3);
        }
        const int32_t m = gmap[g];
        if (m >= 0) {
          pw_c1d[2LL * g + 0] = scale * src[2LL * m + 0];
          pw_c1d[2LL * g + 1] = scale * src[2LL * m + 1];
        } else {
          const int32_t mc = ~m;
          pw_c1d[2LL * g + 0] = scale * src[2LL * mc + 0];
          pw_c1d[2LL * g + 1] = -scale * src[2LL * mc + 1];
        }
      }
    });
  } else {
    if (p.gmap_full_pos.empty())
      return;
    const int32_t *gmap = p.gmap_full_pos.data();
    parallel_range(ngpts, 4096, p.nthreads, [&](int, int64_t g0, int64_t g1) {
      for (int64_t g = g0; g < g1; ++g) {
        if (g + 16 < g1)
          __builtin_prefetch(src + 2LL * gmap[g + 16], 0, 3);
        const int32_t idx = gmap[g];
        pw_c1d[2LL * g + 0] = scale * src[2LL * idx + 0];
        pw_c1d[2LL * g + 1] = scale * src[2LL * idx + 1];
      }
    });
  }
}

void r3d_scatter_x_bw(PwPlan &p, const double *pw_c1d) {
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0)
    return;
  if (!p.ensure_aux(static_cast<size_t>(p.nx) * nr) || !p.aux_data())
    return;
  scatter_c1d_to_rays(p, pw_c1d, p.aux_as_double());
  exec_x_bw_r3d(p, p.aux_data());
}

void r3d_yz_bw_unpack(PwPlan &p, double *r3d) {
  run_r3d_yz_bw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    pw_scatter_r3d_strip(r_pl, p.nx_loc, p.ny, p.nz, x0, bx, p.ny_pad_r, 1.0, 0,
                         r3d);
  });
}

void r3d_x_fw_gather_gidx_add(PwPlan &p, double scale, const int32_t *gidx,
                              double *pw_c1d_fine) {
  const int32_t nx = p.nx, ngpts = p.ngpts;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  const int32_t pr =
      p.is_half ? p.pitch_half[p.my_pos] : p.pitch_full[p.my_pos];
  const bool use_chunk = p.is_half ? (p.use_chunk_x_half || !p.fftw.x_str_fw_half)
                                   : (p.use_chunk_x_full || !p.fftw.x_str_fw_full);
  if (nr > 0) {
    if (!p.ensure_aux(static_cast<size_t>(nx) * nr))
      return;
    fftw_complex *sb_base = p.sb_data(!p.is_half);
    fftw_complex *aux_base = p.aux_data();
    if (!sb_base || !aux_base)
      return;
    if (use_chunk) {
      run_x_fw_chunked(
          p, nr, pr, sb_base,
          [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
            fftw_execute_dft(p.fftw.x_fw_b8.get(), xa, aux_base + r0 * nx);
          },
          [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
            fftw_execute_dft(p.fftw.x_fw_b1.get(), xa, aux_base + r0 * nx);
          });
    } else {
      fftw_execute_dft(
          (p.is_half ? p.fftw.x_str_fw_half : p.fftw.x_str_fw_full).get(), sb_base,
          aux_base);
    }
  }
  if (ngpts <= 0)
    return;
  const double *src = p.aux_as_double();
  if (!src)
    return;
  if (p.is_half) {
    if (p.gmap_half_gather.empty())
      return;
    const int32_t *gmap = p.gmap_half_gather.data();
    parallel_range(ngpts, 4096, p.nthreads, [&](int, int64_t g0, int64_t g1) {
      for (int64_t g = g0; g < g1; ++g) {
        if (g + 16 < g1) {
          const int32_t pm = gmap[g + 16];
          __builtin_prefetch(src + 2LL * (pm >= 0 ? pm : ~pm), 0, 3);
          __builtin_prefetch(
              pw_c1d_fine + 2LL * (static_cast<int64_t>(gidx[g + 16]) - 1), 1,
              3);
        }
        const int32_t m = gmap[g];
        const int64_t fg = static_cast<int64_t>(gidx[g]) - 1;
        if (m >= 0) {
          pw_c1d_fine[2LL * fg + 0] += scale * src[2LL * m + 0];
          pw_c1d_fine[2LL * fg + 1] += scale * src[2LL * m + 1];
        } else {
          const int32_t mc = ~m;
          pw_c1d_fine[2LL * fg + 0] += scale * src[2LL * mc + 0];
          pw_c1d_fine[2LL * fg + 1] -= scale * src[2LL * mc + 1];
        }
      }
    });
  } else {
    if (p.gmap_full_pos.empty())
      return;
    const int32_t *gmap = p.gmap_full_pos.data();
    parallel_range(ngpts, 4096, p.nthreads, [&](int, int64_t g0, int64_t g1) {
      for (int64_t g = g0; g < g1; ++g) {
        if (g + 16 < g1) {
          __builtin_prefetch(src + 2LL * gmap[g + 16], 0, 3);
          __builtin_prefetch(
              pw_c1d_fine + 2LL * (static_cast<int64_t>(gidx[g + 16]) - 1), 1,
              3);
        }
        const int32_t idx = gmap[g];
        const int64_t fg = static_cast<int64_t>(gidx[g]) - 1;
        pw_c1d_fine[2LL * fg + 0] += scale * src[2LL * idx + 0];
        pw_c1d_fine[2LL * fg + 1] += scale * src[2LL * idx + 1];
      }
    });
  }
}

void r3d_scatter_gidx_x_bw(PwPlan &p, const double *pw_c1d_fine,
                           const int32_t *gidx) {
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0)
    return;
  if (!p.ensure_aux(static_cast<size_t>(p.nx) * nr) || !p.aux_data())
    return;
  scatter_c1d_gidx_to_rays(p, pw_c1d_fine, gidx, p.aux_as_double());
  exec_x_bw_r3d(p, p.aux_data());
}

void r3d_yz_bw_unpack_scale(PwPlan &p, double scale, double *r3d) {
  run_r3d_yz_bw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    pw_scatter_r3d_strip(r_pl, p.nx_loc, p.ny, p.nz, x0, bx, p.ny_pad_r, scale,
                         1, r3d);
  });
}

/* ============================================================================
 * 2. Distributed Complex (c3d <-> c1d) 3D FFT Stages
 * ============================================================================
 */
void c3d_yz_fw_pack(PwPlan &p, const double *c3d) {
  if (p.nx_loc <= 0)
    return;
  constexpr int64_t kMaxC3dPts = (1LL << 29);
  if (static_cast<int64_t>(p.nx_loc) * p.ny * p.nz > kMaxC3dPts)
    return;
  if (!p.fftw.c2c_ready && !PwPlanRegistry::instance().ensure_c2c_plans(p))
    return;
  const int64_t plane_c = static_cast<int64_t>(p.nz) * p.ny_pad_c;
  fftw_complex *rr_base = p.rr_data(true);
  if (!rr_base)
    return;

  parallel_range(
      p.nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
        auto &ws = p.fftw.thr[tid];
        const int64_t x_step = select_c_pl_step(ws.c_pl, plane_c);
        if (x_step <= 0)
          return;
        for (int64_t x0 = x_lo; x0 < x_hi; x0 += x_step) {
          const int32_t bx = (x0 + x_step <= x_hi)
                                 ? static_cast<int32_t>(x_step)
                                 : static_cast<int32_t>(x_hi - x0);
          /* Rebase slab pointer to strip x0 so local strip offsets start at 0. */
          pw_extract_c3d_strip(c3d + 2LL * x0, p.nx_loc, p.ny, p.nz, 0, bx,
                               p.ny_pad_c, ws.c_pl.as_double());
          for (int32_t b = 0; b < bx; ++b) {
            fftw_execute_dft(p.fftw.c2c_z_fw.get(), ws.c_pl.data() + b * plane_c,
                             ws.c_tmp.data());
            fftw_execute_dft(p.fftw.c2c_y_fw.get(), ws.c_tmp.data(),
                             ws.c_out.data());
            transfer_plane_rr<true>(p, rr_base, static_cast<int32_t>(x0 + b),
                                    ws.c_out.data(), false);
          }
        }
      });
}

void c3d_x_fw(PwPlan &p, double *gin) {
  const int32_t nr = p.nrays_self_full, pr = p.pitch_full[p.my_pos], nx = p.nx;
  if (nr <= 0)
    return;
  auto *g_c = reinterpret_cast<fftw_complex *>(gin);
  fftw_complex *sb_base = p.sb_data(true);
  if (!sb_base)
    return;
  if (p.use_chunk_x_full || !p.fftw.x_str_fw_full) {
    run_x_fw_chunked(
        p, nr, pr, sb_base,
        [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
          fftw_execute_dft(p.fftw.x_fw_b8.get(), xa, g_c + r0 * nx);
        },
        [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
          fftw_execute_dft(p.fftw.x_fw_b1.get(), xa, g_c + r0 * nx);
        });
  } else {
    fftw_execute_dft(p.fftw.x_str_fw_full.get(), sb_base, g_c);
  }
}

void c3d_x_bw(PwPlan &p, const double *gin) {
  const int32_t nr = p.nrays_self_full, pr = p.pitch_full[p.my_pos], nx = p.nx;
  if (nr <= 0)
    return;
  auto *g_c =
      const_cast<fftw_complex *>(reinterpret_cast<const fftw_complex *>(gin));
  fftw_complex *sb_base = p.sb_data(true);
  if (!sb_base)
    return;
  if (p.use_chunk_x_full || !p.fftw.x_str_bw_full) {
    run_x_bw_chunked(
        p, nr, pr, sb_base,
        [&](int64_t r0, fftw_complex *, fftw_complex *xb) {
          fftw_execute_dft(p.fftw.x_bw_b8.get(), g_c + r0 * nx, xb);
        },
        [&](int64_t r0, fftw_complex *, fftw_complex *xb) {
          fftw_execute_dft(p.fftw.x_bw_b1.get(), g_c + r0 * nx, xb);
        });
  } else {
    fftw_execute_dft(p.fftw.x_str_bw_full.get(), g_c, sb_base);
    zero_sb_pad(sb_base, nx, nr, pr);
  }
}

void c3d_yz_bw_unpack(PwPlan &p, double *c3d) {
  if (p.nx_loc <= 0)
    return;
  constexpr int64_t kMaxC3dPts = (1LL << 29);
  if (static_cast<int64_t>(p.nx_loc) * p.ny * p.nz > kMaxC3dPts)
    return;
  if (!p.fftw.c2c_ready && !PwPlanRegistry::instance().ensure_c2c_plans(p))
    return;
  const int64_t plane_c = static_cast<int64_t>(p.nz) * p.ny_pad_c;
  fftw_complex *rr_base = p.rr_data(true);
  if (!rr_base)
    return;

  parallel_range(
      p.nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
        auto &ws = p.fftw.thr[tid];
        const int64_t x_step = select_c_pl_step(ws.c_pl, plane_c);
        if (x_step <= 0)
          return;
        for (int64_t x0 = x_lo; x0 < x_hi; x0 += x_step) {
          const int32_t bx = (x0 + x_step <= x_hi)
                                 ? static_cast<int32_t>(x_step)
                                 : static_cast<int32_t>(x_hi - x0);
          for (int32_t b = 0; b < bx; ++b) {
            transfer_plane_rr<false>(p, rr_base, static_cast<int32_t>(x0 + b),
                                     ws.c_out.data(), false);
            fftw_execute_dft(p.fftw.c2c_y_bw.get(), ws.c_out.data(),
                             ws.c_tmp.data());
            fftw_execute_dft(p.fftw.c2c_z_bw.get(), ws.c_tmp.data(),
                             ws.c_pl.data() + b * plane_c);
          }
          pw_scatter_c3d_strip(ws.c_pl.as_double(), p.nx_loc, p.ny, p.nz, 0, bx,
                               p.ny_pad_c, c3d + 2LL * x0);
        }
      });
}

/* ============================================================================
 * 3. Paired Real-Pair YZ Stages
 * ============================================================================
 */
void pair_yz_fw_pack(PwPlan &p, const double *a, const double *b, double sa,
                     double sb) {
  run_pair_yz_fw(p, [&](int32_t x0, int32_t bx, double *pl) {
    pw_pair_yz_fw_strip(a, b, sa, sb, p.nx_loc, p.ny, p.nz, x0, bx, p.ny_pad_c,
                        pl);
  });
}

void pair_scaled_yz_fw_pack(PwPlan &p, const double *a, const double *b,
                            const double *scale_a, const double *scale_b,
                            double sa, double sb) {
  run_pair_yz_fw(p, [&](int32_t x0, int32_t bx, double *pl) {
    pw_pair_scaled_yz_fw_strip(a, b, scale_a, scale_b, sa, sb, p.nx_loc, p.ny,
                               p.nz, x0, bx, p.ny_pad_c, pl);
  });
}

void pair_yz_bw_unpack(PwPlan &p, double *a, double *b, int32_t add_mode) {
  const int32_t nx_loc = p.nx_loc, ny = p.ny, nz = p.nz;
  if (nx_loc <= 0)
    return;
  if (!p.fftw.c2c_ready && !PwPlanRegistry::instance().ensure_c2c_plans(p))
    return;
  const int64_t plane_c = static_cast<int64_t>(nz) * p.ny_pad_c;
  const int32_t ny_pad = p.ny_pad_c;
  fftw_complex *rr_base = p.rr_data(true);
  if (!rr_base)
    return;

  parallel_range(
      nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
        auto &ws = p.fftw.thr[tid];
        const int64_t x_step = select_c_pl_step(ws.c_pl, plane_c);
        if (x_step <= 0)
          return;
        for (int64_t x0 = x_lo; x0 < x_hi; x0 += x_step) {
          const int32_t bx = (x0 + x_step <= x_hi)
                                 ? static_cast<int32_t>(x_step)
                                 : static_cast<int32_t>(x_hi - x0);
          for (int32_t k = 0; k < bx; ++k) {
            transfer_plane_rr<false>(p, rr_base, static_cast<int32_t>(x0 + k),
                                     ws.c_out.data(), false);
            fftw_execute_dft(p.fftw.c2c_y_bw.get(), ws.c_out.data(),
                             ws.c_tmp.data());
            fftw_execute_dft(p.fftw.c2c_z_bw.get(), ws.c_tmp.data(),
                             ws.c_pl.data() + k * plane_c);
          }
          pw_pair_yz_bw_strip(ws.c_pl.as_double(), nx_loc, ny, nz,
                              static_cast<int32_t>(x0), bx, ny_pad, add_mode, a,
                              b);
        }
      });
}

/* ============================================================================
 * 4. Unified Ray-Space X-FFT & Derivative Engines (Pair Full & Half-Z)
 * ============================================================================
 */
void ray_x_fw_store(PwPlan &p, double scale, bool use_half_mode) {
  const auto rm = select_ray_mode(p, use_half_mode);
  const int32_t nx = p.nx;
  if (rm.nr <= 0)
    return;
  if (!p.ensure_aux(static_cast<size_t>(nx) * rm.nr))
    return;
  fftw_complex *sb_base = p.sb_data(!(use_half_mode && p.is_half));
  double *aux_d = p.aux_as_double();
  if (!sb_base || !aux_d)
    return;
  run_x_fw_chunked(
      p, rm.nr, rm.pr, sb_base,
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.fftw.x_fw_b8.get(), xa, xb);
        scale_dp(2LL * kPwXChunk * nx, reinterpret_cast<const double *>(xb),
                 scale, aux_d + 2LL * r0 * nx);
      },
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.fftw.x_fw_b1.get(), xa, xb);
        scale_dp(2LL * nx, reinterpret_cast<const double *>(xb), scale,
                 aux_d + 2LL * r0 * nx);
      });
}

void ray_derive_x_bw(PwPlan &p, int32_t dir0, double b_dir, int32_t nyq,
                     bool use_half_mode) {
  const auto rm = select_ray_mode(p, use_half_mode);
  const int32_t nx = p.nx;
  if (rm.nr <= 0 || !p.has_aux())
    return;
  fftw_complex *sb_base = p.sb_data(!(use_half_mode && p.is_half));
  const double *aux_d = p.aux_as_double();
  if (!sb_base || !aux_d)
    return;
  run_x_bw_chunked(
      p, rm.nr, rm.pr, sb_base,
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        for (int b = 0; b < kPwXChunk; ++b) {
          apply_ray_ig(
              nx, p.ny, p.nz, dir0, b_dir, nyq, 1.0, 0, rm.ky0, rm.kz0, r0 + b,
              aux_d + 2LL * (r0 + b) * nx,
              reinterpret_cast<double *>(xa + static_cast<int64_t>(b) * nx));
        }
        fftw_execute_dft(p.fftw.x_bw_b8.get(), xa, xb);
      },
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        apply_ray_ig(nx, p.ny, p.nz, dir0, b_dir, nyq, 1.0, 0, rm.ky0, rm.kz0,
                     r0, aux_d + 2LL * r0 * nx, reinterpret_cast<double *>(xa));
        fftw_execute_dft(p.fftw.x_bw_b1.get(), xa, xb);
      });
}

void ray_x_fw_derive_accum(PwPlan &p, int32_t dir0, double b_dir, int32_t nyq,
                           double scale, int32_t accum, bool use_half_mode) {
  const auto rm = select_ray_mode(p, use_half_mode);
  const int32_t nx = p.nx;
  if (rm.nr <= 0)
    return;
  if (!p.ensure_aux(static_cast<size_t>(nx) * rm.nr))
    return;
  fftw_complex *sb_base = p.sb_data(!(use_half_mode && p.is_half));
  double *aux_d = p.aux_as_double();
  if (!sb_base || !aux_d)
    return;
  run_x_fw_chunked(
      p, rm.nr, rm.pr, sb_base,
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.fftw.x_fw_b8.get(), xa, xb);
        for (int b = 0; b < kPwXChunk; ++b) {
          apply_ray_ig(nx, p.ny, p.nz, dir0, b_dir, nyq, scale, accum, rm.ky0,
                       rm.kz0, r0 + b,
                       reinterpret_cast<const double *>(
                           xb + static_cast<int64_t>(b) * nx),
                       aux_d + 2LL * (r0 + b) * nx);
        }
      },
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.fftw.x_fw_b1.get(), xa, xb);
        apply_ray_ig(nx, p.ny, p.nz, dir0, b_dir, nyq, scale, accum, rm.ky0,
                     rm.kz0, r0, reinterpret_cast<const double *>(xb),
                     aux_d + 2LL * r0 * nx);
      });
}

void ray_x_bw_from_store(PwPlan &p, bool use_half_mode) {
  if (!p.has_aux())
    return;
  if (use_half_mode) {
    exec_x_bw_r3d(p, p.aux_data());
  } else {
    c3d_x_bw(p, p.aux_as_double());
  }
}

/* ============================================================================
 * 5. Direct G-Space Scatter-Store Helpers
 * ============================================================================
 */
int32_t pair_scatter_store(PwPlan &p, const double *rho_g1,
                           const double *rho_g2) {
  if (p.is_half || !p.full_conj_ok)
    return 0;
  const int64_t n_pts = static_cast<int64_t>(p.nx) * p.nrays_self_full;
  if (n_pts <= 0)
    return 1;
  if (!p.ensure_aux(static_cast<size_t>(n_pts)))
    return 0;
  double *dst = p.aux_as_double();
  if (!dst)
    return 0;
  if (p.ngpts <= 0 || p.full_sym_pos.empty()) {
    std::memset(dst, 0, static_cast<size_t>(n_pts) * 2U * sizeof(double));
    return 1;
  }
  const int32_t *pos = p.full_sym_pos.data();
  const int32_t *neg = p.full_sym_neg.data();
  if (p.full_sym_all_present) {
    cp2k::hpc::parallel_range(
        n_pts, 4096, p.nthreads, [&](int, int64_t s, int64_t e) {
      for (int64_t k = s; k < e; ++k) {
        if (k + 16 < e) {
          const int32_t gp_p = pos[k + 16], gn_p = neg[k + 16];
          __builtin_prefetch(rho_g1 + 2LL * gp_p, 0, 3);
          __builtin_prefetch(rho_g1 + 2LL * gn_p, 0, 3);
          __builtin_prefetch(rho_g2 + 2LL * gp_p, 0, 3);
          __builtin_prefetch(rho_g2 + 2LL * gn_p, 0, 3);
        }
        const int32_t gp = pos[k], gn = neg[k];
        const double a1r = rho_g1[2LL * gp], a1i = rho_g1[2LL * gp + 1];
        const double b1r = rho_g1[2LL * gn], b1i = rho_g1[2LL * gn + 1];
        const double a2r = rho_g2[2LL * gp], a2i = rho_g2[2LL * gp + 1];
        const double b2r = rho_g2[2LL * gn], b2i = rho_g2[2LL * gn + 1];
        const double p1r = 0.5 * (a1r + b1r), p1i = 0.5 * (a1i - b1i);
        const double p2r = 0.5 * (a2r + b2r), p2i = 0.5 * (a2i - b2i);
        dst[2LL * k] = p1r - p2i;
        dst[2LL * k + 1] = p1i + p2r;
      }
    });
  } else {
    cp2k::hpc::parallel_range(
        n_pts, 4096, p.nthreads, [&](int, int64_t s, int64_t e) {
      for (int64_t k = s; k < e; ++k) {
        const int32_t gp = pos[k], gn = neg[k];
        const double a1r = (gp >= 0) ? rho_g1[2LL * gp] : 0.0;
        const double a1i = (gp >= 0) ? rho_g1[2LL * gp + 1] : 0.0;
        const double b1r = (gn >= 0) ? rho_g1[2LL * gn] : 0.0;
        const double b1i = (gn >= 0) ? rho_g1[2LL * gn + 1] : 0.0;
        const double a2r = (gp >= 0) ? rho_g2[2LL * gp] : 0.0;
        const double a2i = (gp >= 0) ? rho_g2[2LL * gp + 1] : 0.0;
        const double b2r = (gn >= 0) ? rho_g2[2LL * gn] : 0.0;
        const double b2i = (gn >= 0) ? rho_g2[2LL * gn + 1] : 0.0;
        const double p1r = 0.5 * (a1r + b1r), p1i = 0.5 * (a1i - b1i);
        const double p2r = 0.5 * (a2r + b2r), p2i = 0.5 * (a2i - b2i);
        dst[2LL * k] = p1r - p2i;
        dst[2LL * k + 1] = p1i + p2r;
      }
    });
  }
  return 1;
}

void r3d_scatter_store(PwPlan &p, const double *pw_c1d) {
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0)
    return;
  if (!p.ensure_aux(static_cast<size_t>(p.nx) * nr) || !p.aux_data())
    return;
  scatter_c1d_to_rays(p, pw_c1d, p.aux_as_double());
}

void r3d_yz_bw_unpack_add(PwPlan &p, double *r3d) {
  run_r3d_yz_bw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    pw_scatter_r3d_strip(r_pl, p.nx_loc, p.ny, p.nz, x0, bx, p.ny_pad_r, 1.0, 2,
                         r3d);
  });
}

#endif /* __FFTW3 */

} // namespace cp2k::pw
