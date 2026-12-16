/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Zero-Expansion Cell-Centred Z-DCT (FFTW_REDFT10/01 + 2D-XY R2C/C2R)       */
/*----------------------------------------------------------------------------*/
#include "pw_dct_z.hpp"
#include "pw_fft_plan.hpp"
#include "pw_transpose.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

namespace cp2k::pw {

#if defined(__FFTW3)

namespace {

constexpr int kDctZSoftCacheLimit = 16;
constexpr int32_t kZChunk = 8;
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kPi = 3.1415926535897932384626433832795;

inline unsigned dct_fftw_flag(int32_t plan_style) noexcept {
  switch (plan_style) {
  case 2:
    return FFTW_MEASURE;
  case 3:
    return FFTW_PATIENT;
  case 4:
    return FFTW_EXHAUSTIVE;
  default:
    return FFTW_ESTIMATE;
  }
}

struct DctZThrWs {
  FftwBuffer<double> z_wrk;         /* [kZChunk * ldz] */
  FftwBuffer<double> plane_r;       /* [ny * nx] */
  FftwBuffer<fftw_complex> plane_c; /* [ny * (nx/2 + 1)] */
};

struct DctZPlan {
  bool in_use = false;
  bool retired = false;
  int32_t pin_count = 0;
  uint64_t lru_tick = 0;

  /* Lookup key */
  int32_t nx = 0, ny = 0, nz = 0, np = 0, my_pos = 0;
  int32_t nx_loc = 0, ny_loc = 0;
  int32_t plan_style = 0, plan_nth = 1;
  double lx = 0.0, ly = 0.0, lz = 0.0;
  uint64_t layout_hash = 0;

  /* Derived sizes */
  int32_t ldz = 0;  /* 8-aligned padded row stride >= nz */
  int32_t nx_h = 0; /* nx / 2 + 1 */
  int64_t nxy_loc = 0;
  int32_t kz_my_start = 0, kz_my_cnt = 0;

  /* Per-rank tile bounds & kz partitions */
  std::vector<int32_t> x_start, x_cnt, y_start, y_cnt;
  std::vector<int32_t> kz_start, kz_cnt;
  std::vector<int32_t> scount, sdispl, rcount, rdispl;

  /* Precomputed squared wavevector tables */
  std::vector<double> gx2, gy2, gz2;

  /* Persistent MPI-exchangeable buffers */
  FftwBuffer<double> send_buf;
  FftwBuffer<double> recv_buf;

  /* Single-threaded FFTW plans & thread-local scratch */
  FftwPlan z_dct_fw_b8;
  FftwPlan z_dct_fw_b1;
  FftwPlan z_dct_bw_b8;
  FftwPlan z_dct_bw_b1;
  FftwPlan xy_r2c;
  FftwPlan xy_c2r;
  std::vector<DctZThrWs> thr;
};

uint64_t hash_rank_boxes(int32_t np, const int32_t *xs, const int32_t *xc,
                         const int32_t *ys, const int32_t *yc) noexcept {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](int32_t v) {
    h = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(v))) *
        1099511628211ULL;
  };
  for (int32_t r = 0; r < np; ++r) {
    mix(xs[r]);
    mix(xc[r]);
    mix(ys[r]);
    mix(yc[r]);
  }
  return h;
}

class DctZRegistry {
public:
  static DctZRegistry &instance() noexcept {
    static DctZRegistry reg;
    return reg;
  }

  int32_t ensure_plan(int32_t nx, int32_t ny, int32_t nz, int32_t np,
                      int32_t my_pos, const int32_t *xs, const int32_t *xc,
                      const int32_t *ys, const int32_t *yc, double lx,
                      double ly, double lz, int32_t plan_style) noexcept {
    if (nx <= 0 || ny <= 0 || nz <= 1 || np <= 0 || my_pos < 0 || my_pos >= np)
      return -1;
    if (!xs || !xc || !ys || !yc || lx <= 0.0 || ly <= 0.0 || lz <= 0.0)
      return -1;
    for (int32_t r = 0; r < np; ++r) {
      if (xc[r] < 0 || yc[r] < 0 || xc[r] > nx || yc[r] > ny)
        return -1;
      if (xc[r] > 0 && (xs[r] < 0 || xs[r] > nx - xc[r]))
        return -1;
      if (yc[r] > 0 && (ys[r] < 0 || ys[r] > ny - yc[r]))
        return -1;
    }

    const int32_t nx_loc = xc[my_pos];
    const int32_t ny_loc = yc[my_pos];
    const int32_t cur_nth = cp2k::hpc::omp_max_threads();
    const uint64_t lhash = hash_rank_boxes(np, xs, xc, ys, yc);

    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto &sp = slots_[i];
      if (!sp)
        continue;
      DctZPlan &p = *sp;
      if (p.in_use && !p.retired && p.pin_count == 0 && p.nx == nx &&
          p.ny == ny && p.nz == nz && p.np == np && p.my_pos == my_pos &&
          p.nx_loc == nx_loc && p.ny_loc == ny_loc &&
          p.plan_style == plan_style && p.plan_nth == cur_nth && p.lx == lx &&
          p.ly == ly && p.lz == lz && p.layout_hash == lhash) {
        p.lru_tick = ++lru_clock_;
        ++p.pin_count;
        return static_cast<int32_t>(i);
      }
    }

    int32_t empty_slot = -1;
    int32_t lru_slot = -1;
    uint64_t best_tick = UINT64_MAX;
    size_t active_cached = 0;
    for (size_t i = 0; i < slots_.size(); ++i) {
      const auto &sp = slots_[i];
      if (!sp) {
        if (empty_slot < 0)
          empty_slot = static_cast<int32_t>(i);
        continue;
      }
      ++active_cached;
      if (!sp->retired && sp->pin_count == 0 && sp->lru_tick < best_tick) {
        best_tick = sp->lru_tick;
        lru_slot = static_cast<int32_t>(i);
      }
    }

    int32_t slot = -1;
    if (empty_slot >= 0) {
      slot = empty_slot;
    } else if (active_cached >= static_cast<size_t>(kDctZSoftCacheLimit) &&
               lru_slot >= 0) {
      slot = lru_slot;
    } else if (slots_.size() >= static_cast<size_t>(INT32_MAX)) {
      return -1;
    }

    std::shared_ptr<DctZPlan> fresh;
    try {
      fresh = std::make_shared<DctZPlan>();
    } catch (...) {
      return -1;
    }
    if (!build_plan(*fresh, nx, ny, nz, np, my_pos, xs, xc, ys, yc, lx, ly, lz,
                    plan_style, cur_nth, lhash))
      return -1;

    fresh->in_use = true;
    fresh->retired = false;
    fresh->pin_count = 1;
    fresh->lru_tick = ++lru_clock_;
    if (slot >= 0) {
      slots_[slot] = std::move(fresh);
      return slot;
    }
    try {
      slots_.push_back(std::move(fresh));
    } catch (...) {
      return -1;
    }
    return static_cast<int32_t>(slots_.size() - 1);
  }

  void release_plan(int32_t handle) noexcept {
    if (handle < 0)
      return;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = static_cast<size_t>(handle);
    if (idx >= slots_.size() || !slots_[idx])
      return;
    DctZPlan &p = *slots_[idx];
    if (p.pin_count > 0)
      --p.pin_count;
    if (p.pin_count == 0) {
      if (p.retired) {
        slots_[idx].reset();
      } else {
        size_t unpinned = 0;
        for (const auto &sp : slots_) {
          if (sp && sp->pin_count == 0 && !sp->retired)
            ++unpinned;
        }
        if (unpinned > static_cast<size_t>(kDctZSoftCacheLimit))
          slots_[idx].reset();
      }
      while (!slots_.empty() && !slots_.back())
        slots_.pop_back();
    }
  }

  void clear() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto &sp : slots_) {
      if (!sp)
        continue;
      if (sp->pin_count > 0) {
        sp->retired = true;
      } else {
        sp.reset();
      }
    }
    while (!slots_.empty() && !slots_.back())
      slots_.pop_back();
  }

  std::shared_ptr<DctZPlan> acquire(int32_t handle) noexcept {
    if (handle < 0)
      return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    const size_t idx = static_cast<size_t>(handle);
    if (idx >= slots_.size())
      return nullptr;
    const auto &sp = slots_[idx];
    if (!sp || !sp->in_use || sp->pin_count <= 0)
      return nullptr;
    return sp;
  }

private:
  DctZRegistry() = default;
  DctZRegistry(const DctZRegistry &) = delete;
  DctZRegistry &operator=(const DctZRegistry &) = delete;

  static bool build_plan(DctZPlan &p, int32_t nx, int32_t ny, int32_t nz,
                         int32_t np, int32_t my_pos, const int32_t *xs,
                         const int32_t *xc, const int32_t *ys,
                         const int32_t *yc, double lx, double ly, double lz,
                         int32_t plan_style, int32_t nth,
                         uint64_t lhash) noexcept {
    try {
      p.nx = nx;
      p.ny = ny;
      p.nz = nz;
      p.np = np;
      p.my_pos = my_pos;
      p.nx_loc = xc[my_pos];
      p.ny_loc = yc[my_pos];
      p.plan_style = plan_style;
      p.plan_nth = nth;
      p.lx = lx;
      p.ly = ly;
      p.lz = lz;
      p.layout_hash = lhash;

      p.ldz = (nz + 7) & ~7;
      p.nx_h = nx / 2 + 1;
      p.nxy_loc = static_cast<int64_t>(p.nx_loc) * p.ny_loc;

      p.x_start.assign(xs, xs + np);
      p.x_cnt.assign(xc, xc + np);
      p.y_start.assign(ys, ys + np);
      p.y_cnt.assign(yc, yc + np);

      p.kz_start.assign(np, 0);
      p.kz_cnt.assign(np, 0);
      for (int32_t r = 0; r < np; ++r) {
        const auto [b, e] = cp2k::hpc::chunk_bounds(nz, r, np);
        p.kz_start[r] = static_cast<int32_t>(b);
        p.kz_cnt[r] = static_cast<int32_t>(e - b);
      }
      p.kz_my_start = p.kz_start[my_pos];
      p.kz_my_cnt = p.kz_cnt[my_pos];

      p.scount.assign(np, 0);
      p.sdispl.assign(np, 0);
      p.rcount.assign(np, 0);
      p.rdispl.assign(np, 0);

      int64_t sd = 0, rd = 0;
      for (int32_t r = 0; r < np; ++r) {
        const int64_t sc = p.nxy_loc * p.kz_cnt[r];
        const int64_t rxy =
            static_cast<int64_t>(p.x_cnt[r]) * static_cast<int64_t>(p.y_cnt[r]);
        const int64_t rc = rxy * p.kz_my_cnt;
        if (sc > INT32_MAX || sd > INT32_MAX || rc > INT32_MAX ||
            rd > INT32_MAX)
          return false;
        p.scount[r] = static_cast<int32_t>(sc);
        p.sdispl[r] = static_cast<int32_t>(sd);
        p.rcount[r] = static_cast<int32_t>(rc);
        p.rdispl[r] = static_cast<int32_t>(rd);
        sd += sc;
        rd += rc;
      }

      if (!p.send_buf.allocate(static_cast<size_t>(std::max<int64_t>(sd, 1))))
        return false;
      if (np > 1) {
        if (!p.recv_buf.allocate(static_cast<size_t>(std::max<int64_t>(rd, 1))))
          return false;
      }

      /* Wavevector squared tables matching pw_grids.F (no Nyquist zeroing) */
      p.gx2.resize(p.nx_h);
      const double bx = kTwoPi / lx;
      for (int32_t kx0 = 0; kx0 < p.nx_h; ++kx0) {
        const double gx = bx * static_cast<double>(kx0);
        p.gx2[kx0] = gx * gx;
      }
      p.gy2.resize(ny);
      const double by = kTwoPi / ly;
      for (int32_t iy0 = 0; iy0 < ny; ++iy0) {
        const int32_t ky = (iy0 <= (ny - 1) / 2) ? iy0 : (iy0 - ny);
        const double gy = by * static_cast<double>(ky);
        p.gy2[iy0] = gy * gy;
      }
      p.gz2.resize(nz);
      const double bz = kPi / lz;
      for (int32_t kz = 0; kz < nz; ++kz) {
        const double gz = bz * static_cast<double>(kz);
        p.gz2[kz] = gz * gz;
      }

      p.thr.resize(static_cast<size_t>(nth));
      const size_t z_sz =
          static_cast<size_t>(kZChunk) * static_cast<size_t>(p.ldz);
      const size_t pr_sz = static_cast<size_t>(ny) * static_cast<size_t>(nx);
      const size_t pc_sz =
          static_cast<size_t>(ny) * static_cast<size_t>(p.nx_h);
      for (auto &w : p.thr) {
        if (!w.z_wrk.allocate(z_sz, true) || !w.plane_r.allocate(pr_sz) ||
            !w.plane_c.allocate(pc_sz))
          return false;
      }

      int saved_nth = 1;
#if defined(CP2K_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
      saved_nth = fftw_planner_nthreads();
#endif
      FftwSingleThreadGuard st_guard(saved_nth);
      const unsigned flag = dct_fftw_flag(plan_style);

      int n_arr[1] = {nz};
      fftw_r2r_kind kind_fw[1] = {FFTW_REDFT10};
      fftw_r2r_kind kind_bw[1] = {FFTW_REDFT01};
      double *z0 = p.thr[0].z_wrk.data();
      p.z_dct_fw_b8.reset(fftw_plan_many_r2r(1, n_arr, kZChunk, z0, nullptr, 1,
                                              p.ldz, z0, nullptr, 1, p.ldz,
                                              kind_fw, flag));
      p.z_dct_fw_b1.reset(fftw_plan_r2r_1d(nz, z0, z0, FFTW_REDFT10, flag));
      p.z_dct_bw_b8.reset(fftw_plan_many_r2r(1, n_arr, kZChunk, z0, nullptr, 1,
                                              p.ldz, z0, nullptr, 1, p.ldz,
                                              kind_bw, flag));
      p.z_dct_bw_b1.reset(fftw_plan_r2r_1d(nz, z0, z0, FFTW_REDFT01, flag));
      p.xy_r2c.reset(fftw_plan_dft_r2c_2d(ny, nx, p.thr[0].plane_r.data(),
                                          p.thr[0].plane_c.data(), flag));
      p.xy_c2r.reset(fftw_plan_dft_c2r_2d(ny, nx, p.thr[0].plane_c.data(),
                                          p.thr[0].plane_r.data(), flag));

      return static_cast<bool>(p.z_dct_fw_b8) &&
             static_cast<bool>(p.z_dct_fw_b1) &&
             static_cast<bool>(p.z_dct_bw_b8) &&
             static_cast<bool>(p.z_dct_bw_b1) &&
             static_cast<bool>(p.xy_r2c) && static_cast<bool>(p.xy_c2r);
    } catch (...) {
      return false;
    }
  }

  std::mutex mu_;
  std::vector<std::shared_ptr<DctZPlan>> slots_;
  uint64_t lru_clock_ = 0;
};

} // namespace

#endif /* __FFTW3 */

} // namespace cp2k::pw

extern "C" {

int32_t cp2k_pw_dct_z_plan_ensure(
    int32_t nx, int32_t ny, int32_t nz, int32_t np, int32_t my_pos,
    const int32_t *x_start, const int32_t *x_cnt, const int32_t *y_start,
    const int32_t *y_cnt, double lx, double ly, double lz, int32_t plan_style) {
#if defined(__FFTW3)
  return cp2k::pw::DctZRegistry::instance().ensure_plan(
      nx, ny, nz, np, my_pos, x_start, x_cnt, y_start, y_cnt, lx, ly, lz,
      plan_style);
#else
  (void)nx;
  (void)ny;
  (void)nz;
  (void)np;
  (void)my_pos;
  (void)x_start;
  (void)x_cnt;
  (void)y_start;
  (void)y_cnt;
  (void)lx;
  (void)ly;
  (void)lz;
  (void)plan_style;
  return -1;
#endif
}

void cp2k_pw_dct_z_plan_release(int32_t handle) {
#if defined(__FFTW3)
  cp2k::pw::DctZRegistry::instance().release_plan(handle);
#else
  (void)handle;
#endif
}

void cp2k_pw_dct_z_finalize(void) {
#if defined(__FFTW3)
  cp2k::pw::DctZRegistry::instance().clear();
#endif
}

int32_t cp2k_pw_dct_z_get_mpi_bufs(
    int32_t handle, double **send_buf, int64_t *send_len, double **recv_buf,
    int64_t *recv_len, const int32_t **scount, const int32_t **sdispl,
    const int32_t **rcount, const int32_t **rdispl) {
  if (send_buf)
    *send_buf = nullptr;
  if (send_len)
    *send_len = 0;
  if (recv_buf)
    *recv_buf = nullptr;
  if (recv_len)
    *recv_len = 0;
  if (scount)
    *scount = nullptr;
  if (sdispl)
    *sdispl = nullptr;
  if (rcount)
    *rcount = nullptr;
  if (rdispl)
    *rdispl = nullptr;
#if defined(__FFTW3)
  auto sp = cp2k::pw::DctZRegistry::instance().acquire(handle);
  if (!sp)
    return -1;
  auto &p = *sp;
  if (send_buf)
    *send_buf = p.send_buf.data();
  if (send_len)
    *send_len = static_cast<int64_t>(p.send_buf.size());
  if (recv_buf)
    *recv_buf = (p.np > 1) ? p.recv_buf.data() : p.send_buf.data();
  if (recv_len)
    *recv_len = (p.np > 1) ? static_cast<int64_t>(p.recv_buf.size()) : 0;
  if (scount)
    *scount = p.scount.data();
  if (sdispl)
    *sdispl = p.sdispl.data();
  if (rcount)
    *rcount = p.rcount.data();
  if (rdispl)
    *rdispl = p.rdispl.data();
  return 0;
#else
  (void)handle;
  return -1;
#endif
}

void cp2k_pw_dct_z_stage1_fw(int32_t handle, const double *in_r3d) {
#if defined(__FFTW3)
  auto sp = cp2k::pw::DctZRegistry::instance().acquire(handle);
  if (!sp)
    return;
  auto &p = *sp;
  const int32_t nx_loc = p.nx_loc, ny_loc = p.ny_loc, nz = p.nz;
  const int32_t ldz = p.ldz, np = p.np;
  const int64_t nxy_loc = p.nxy_loc;
  if (nxy_loc <= 0 || !in_r3d)
    return;

  const int32_t nxc = (nx_loc + cp2k::pw::kZChunk - 1) / cp2k::pw::kZChunk;
  const int64_t n_strips = static_cast<int64_t>(ny_loc) * nxc;
  double *sbuf = p.send_buf.data();
  const int32_t *sdispl = p.sdispl.data();
  const int32_t *kz_start = p.kz_start.data();
  const int32_t *kz_cnt = p.kz_cnt.data();

  cp2k::hpc::parallel_range(
      n_strips, 1, p.plan_nth, [&](int tid, int64_t s0, int64_t s1) {
        double *z_wrk = p.thr[tid].z_wrk.data();
        for (int64_t s = s0; s < s1; ++s) {
          const int32_t iy = static_cast<int32_t>(s / nxc);
          const int32_t ix0 = static_cast<int32_t>(s % nxc) * cp2k::pw::kZChunk;
          const int32_t bx = std::min(cp2k::pw::kZChunk, nx_loc - ix0);
          const int64_t xy_off = static_cast<int64_t>(iy) * nx_loc + ix0;

          if (bx == cp2k::pw::kZChunk) {
            cp2k::pw::pw_transpose_f64_2d(cp2k::pw::kZChunk, nz, in_r3d + xy_off,
                                          nullptr, 0, nxy_loc, z_wrk, ldz, 0);

            fftw_execute_r2r(p.z_dct_fw_b8.get(), z_wrk, z_wrk);

            for (int32_t r = 0; r < np; ++r) {
              const int32_t kc = kz_cnt[r];
              if (kc > 0) {
                cp2k::pw::pw_transpose_f64_2d(
                    kc, cp2k::pw::kZChunk, z_wrk + kz_start[r], nullptr, 0, ldz,
                    sbuf + sdispl[r] + xy_off, nxy_loc, 0);
              }
            }
          } else {
            for (int32_t b = 0; b < bx; ++b) {
              double *zb = z_wrk + b * ldz;
              for (int32_t iz = 0; iz < nz; ++iz)
                zb[iz] = in_r3d[static_cast<int64_t>(iz) * nxy_loc + xy_off + b];
              fftw_execute_r2r(p.z_dct_fw_b1.get(), zb, zb);
            }
            for (int32_t r = 0; r < np; ++r) {
              const int32_t k0 = kz_start[r], kc = kz_cnt[r];
              if (kc <= 0)
                continue;
              double *dst_blk = sbuf + sdispl[r] + xy_off;
              for (int32_t kr = 0; kr < kc; ++kr) {
                double *dst = dst_blk + static_cast<int64_t>(kr) * nxy_loc;
                for (int32_t b = 0; b < bx; ++b)
                  dst[b] = z_wrk[b * ldz + k0 + kr];
              }
            }
          }
        }
      });
#else
  (void)handle;
  (void)in_r3d;
#endif
}

void cp2k_pw_dct_z_stage2_xy_solve(int32_t handle, double scale) {
#if defined(__FFTW3)
  auto sp = cp2k::pw::DctZRegistry::instance().acquire(handle);
  if (!sp)
    return;
  auto &p = *sp;
  const int32_t nx = p.nx, ny = p.ny, nz = p.nz, nx_h = p.nx_h, np = p.np;
  const int32_t kz_cnt = p.kz_my_cnt, kz_start = p.kz_my_start;
  if (kz_cnt <= 0)
    return;

  double *buf = (np > 1) ? p.recv_buf.data() : p.send_buf.data();
  const double inv_norm =
      scale / (2.0 * static_cast<double>(nx) * static_cast<double>(ny) *
               static_cast<double>(nz));
  const double *gx2 = p.gx2.data();
  const double *gy2 = p.gy2.data();
  const double *gz2_arr = p.gz2.data();

  cp2k::hpc::parallel_range(
      kz_cnt, 1, p.plan_nth, [&](int tid, int64_t k0, int64_t k1) {
        double *pr = p.thr[tid].plane_r.data();
        fftw_complex *pc = p.thr[tid].plane_c.data();

        for (int64_t kz_rel = k0; kz_rel < k1; ++kz_rel) {
          const int32_t kz = kz_start + static_cast<int32_t>(kz_rel);
          const double gz2 = gz2_arr[kz];

          if (np == 1) {
            std::memcpy(pr, buf + kz_rel * p.nxy_loc,
                        static_cast<size_t>(nx) * ny * sizeof(double));
          } else {
            for (int32_t r = 0; r < np; ++r) {
              const int32_t xc = p.x_cnt[r], yc = p.y_cnt[r];
              if (xc <= 0 || yc <= 0)
                continue;
              const int32_t xs = p.x_start[r], ys = p.y_start[r];
              const double *src_blk = buf + p.rdispl[r] +
                                      kz_rel * static_cast<int64_t>(xc) * yc;
              for (int32_t iy_l = 0; iy_l < yc; ++iy_l) {
                std::memcpy(pr + static_cast<int64_t>(ys + iy_l) * nx + xs,
                            src_blk + static_cast<int64_t>(iy_l) * xc,
                            static_cast<size_t>(xc) * sizeof(double));
              }
            }
          }

          fftw_execute_dft_r2c(p.xy_r2c.get(), pr, pc);

          double *pc_d = reinterpret_cast<double *>(pc);
          if (kz == 0) {
            for (int32_t iy0 = 0; iy0 < ny; ++iy0) {
              const double gyz2 = gy2[iy0] + gz2;
              double *row = pc_d + 2LL * iy0 * nx_h;
              const int32_t kx_beg = (iy0 == 0) ? 1 : 0;
              if (iy0 == 0) {
                row[0] = 0.0;
                row[1] = 0.0;
              }
              for (int32_t kx0 = kx_beg; kx0 < nx_h; ++kx0) {
                const double w = inv_norm / (gx2[kx0] + gyz2);
                row[2LL * kx0 + 0] *= w;
                row[2LL * kx0 + 1] *= w;
              }
            }
          } else {
            for (int32_t iy0 = 0; iy0 < ny; ++iy0) {
              const double gyz2 = gy2[iy0] + gz2;
              double *row = pc_d + 2LL * iy0 * nx_h;
              for (int32_t kx0 = 0; kx0 < nx_h; ++kx0) {
                const double w = inv_norm / (gx2[kx0] + gyz2);
                row[2LL * kx0 + 0] *= w;
                row[2LL * kx0 + 1] *= w;
              }
            }
          }

          fftw_execute_dft_c2r(p.xy_c2r.get(), pc, pr);

          if (np == 1) {
            std::memcpy(buf + kz_rel * p.nxy_loc, pr,
                        static_cast<size_t>(nx) * ny * sizeof(double));
          } else {
            for (int32_t r = 0; r < np; ++r) {
              const int32_t xc = p.x_cnt[r], yc = p.y_cnt[r];
              if (xc <= 0 || yc <= 0)
                continue;
              const int32_t xs = p.x_start[r], ys = p.y_start[r];
              double *dst_blk = buf + p.rdispl[r] +
                                kz_rel * static_cast<int64_t>(xc) * yc;
              for (int32_t iy_l = 0; iy_l < yc; ++iy_l) {
                std::memcpy(dst_blk + static_cast<int64_t>(iy_l) * xc,
                            pr + static_cast<int64_t>(ys + iy_l) * nx + xs,
                            static_cast<size_t>(xc) * sizeof(double));
              }
            }
          }
        }
      });
#else
  (void)handle;
  (void)scale;
#endif
}

void cp2k_pw_dct_z_stage3_bw(int32_t handle, double *out_r3d) {
#if defined(__FFTW3)
  auto sp = cp2k::pw::DctZRegistry::instance().acquire(handle);
  if (!sp)
    return;
  auto &p = *sp;
  const int32_t nx_loc = p.nx_loc, ny_loc = p.ny_loc, nz = p.nz;
  const int32_t ldz = p.ldz, np = p.np;
  const int64_t nxy_loc = p.nxy_loc;
  if (nxy_loc <= 0 || !out_r3d)
    return;

  const int32_t nxc = (nx_loc + cp2k::pw::kZChunk - 1) / cp2k::pw::kZChunk;
  const int64_t n_strips = static_cast<int64_t>(ny_loc) * nxc;
  const double *sbuf = p.send_buf.data();
  const int32_t *sdispl = p.sdispl.data();
  const int32_t *kz_start = p.kz_start.data();
  const int32_t *kz_cnt = p.kz_cnt.data();

  cp2k::hpc::parallel_range(
      n_strips, 1, p.plan_nth, [&](int tid, int64_t s0, int64_t s1) {
        double *z_wrk = p.thr[tid].z_wrk.data();
        for (int64_t s = s0; s < s1; ++s) {
          const int32_t iy = static_cast<int32_t>(s / nxc);
          const int32_t ix0 = static_cast<int32_t>(s % nxc) * cp2k::pw::kZChunk;
          const int32_t bx = std::min(cp2k::pw::kZChunk, nx_loc - ix0);
          const int64_t xy_off = static_cast<int64_t>(iy) * nx_loc + ix0;

          if (bx == cp2k::pw::kZChunk) {
            for (int32_t r = 0; r < np; ++r) {
              const int32_t kc = kz_cnt[r];
              if (kc > 0) {
                cp2k::pw::pw_transpose_f64_2d(
                    cp2k::pw::kZChunk, kc, sbuf + sdispl[r] + xy_off, nullptr,
                    0, nxy_loc, z_wrk + kz_start[r], ldz, 0);
              }
            }

            fftw_execute_r2r(p.z_dct_bw_b8.get(), z_wrk, z_wrk);

            cp2k::pw::pw_transpose_f64_2d(nz, cp2k::pw::kZChunk, z_wrk, nullptr,
                                          0, ldz, out_r3d + xy_off, nxy_loc, 0);
          } else {
            for (int32_t r = 0; r < np; ++r) {
              const int32_t k0 = kz_start[r], kc = kz_cnt[r];
              if (kc <= 0)
                continue;
              const double *src_blk = sbuf + sdispl[r] + xy_off;
              for (int32_t kr = 0; kr < kc; ++kr) {
                const double *src = src_blk + static_cast<int64_t>(kr) * nxy_loc;
                for (int32_t b = 0; b < bx; ++b)
                  z_wrk[b * ldz + k0 + kr] = src[b];
              }
            }
            for (int32_t b = 0; b < bx; ++b) {
              double *zb = z_wrk + b * ldz;
              fftw_execute_r2r(p.z_dct_bw_b1.get(), zb, zb);
              for (int32_t iz = 0; iz < nz; ++iz)
                out_r3d[static_cast<int64_t>(iz) * nxy_loc + xy_off + b] = zb[iz];
            }
          }
        }
      });
#else
  (void)handle;
  (void)out_r3d;
#endif
}

} // extern "C"
