/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Distributed PW Plane-FFT Planning, Geometry Maps, & LRU Registry          */
/*----------------------------------------------------------------------------*/
#include "pw_fft_plan.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace cp2k::pw {

#if defined(__FFTW3)

namespace {

inline unsigned cp2k_fftw_flag(int32_t plan_style) noexcept {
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

inline int32_t pw_ray_pitch(int32_t nr) noexcept {
  return (nr <= 0) ? 0 : (((nr & 31) == 0) ? (nr + 1) : nr);
}

uint64_t compute_layout_hash(int32_t np, int32_t max_nray, const int32_t *yzp,
                             const int32_t *nyzray, const int32_t *x_start,
                             const int32_t *x_cnt, int32_t ngpts,
                             const int32_t *g_hat) noexcept {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](int32_t v) {
    h = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(v))) *
        1099511628211ULL;
  };
  for (int32_t ip = 0; ip < np; ++ip) {
    mix(nyzray[ip]);
    mix(x_start[ip]);
    mix(x_cnt[ip]);
    if (nyzray[ip] > 0) {
      const int32_t *p0 = yzp + 2LL * static_cast<int64_t>(ip) * max_nray;
      const int32_t *p1 = p0 + 2LL * (nyzray[ip] - 1);
      mix(p0[0]);
      mix(p0[1]);
      mix(p1[0]);
      mix(p1[1]);
    }
  }
  if (ngpts > 0 && g_hat != nullptr) {
    const int32_t step = (ngpts > 64) ? (ngpts / 64) : 1;
    for (int32_t g = 0; g < ngpts; g += step) {
      mix(g_hat[3LL * g + 0]);
      mix(g_hat[3LL * g + 1]);
      mix(g_hat[3LL * g + 2]);
    }
  }
  return h;
}

void build_tile_offsets(int32_t np, int64_t plane_pts,
                        const std::vector<int32_t> &nray,
                        const std::vector<int32_t> &lin,
                        const std::vector<int32_t> &lin_off,
                        std::vector<int32_t> &tile_off, int32_t &ntiles) {
  constexpr int32_t kTileSz = 8192;
  ntiles = 0;
  tile_off.clear();
  if (plane_pts <= kTileSz)
    return;
  for (int32_t ip = 0; ip < np; ++ip) {
    const int32_t nr = nray[ip];
    const int32_t *l = lin.data() + lin_off[ip];
    for (int32_t ir = 1; ir < nr; ++ir)
      if (l[ir] <= l[ir - 1])
        return;
  }
  ntiles = static_cast<int32_t>((plane_pts - 1) / kTileSz + 1);
  tile_off.resize(static_cast<size_t>(ntiles + 1) * static_cast<size_t>(np));
  for (int32_t ip = 0; ip < np; ++ip) {
    const int32_t nr = nray[ip];
    const int32_t *l = lin.data() + lin_off[ip];
    int32_t ir = 0;
    for (int32_t it = 0; it < ntiles; ++it) {
      while (ir < nr && l[ir] < it * kTileSz)
        ++ir;
      tile_off[static_cast<size_t>(it) * np + ip] = ir;
    }
    tile_off[static_cast<size_t>(ntiles) * np + ip] = nr;
  }
}

void build_gspace_maps(PwPlan &p, int32_t ngpts, const int32_t *g_hat,
                       const std::vector<int32_t> &self_yz_to_full,
                       const std::vector<int32_t> &self_yz_to_half) {
  if (ngpts <= 0 || g_hat == nullptr) {
    if (!p.is_half && p.full_conj_ok) {
      p.full_sym_pos.clear();
      p.full_sym_neg.clear();
      p.full_sym_all_present = false;
    }
    return;
  }
  const int32_t nx = p.nx, ny = p.ny, nz = p.nz, nz_h = p.nz_h;

  if (p.is_half) {
    p.gmap_half_gather.resize(ngpts);
    if (p.grid_span == kPwGridHalfspace) {
      p.hs_scat_neg.resize(ngpts);
      for (int32_t g = 0; g < ngpts; ++g) {
        const int32_t l = g_hat[3LL * g + 0], m = g_hat[3LL * g + 1],
                      n = g_hat[3LL * g + 2];
        const int32_t lx0 = (l >= 0) ? l : (l + nx);
        const int32_t iy0 = (m >= 0) ? m : (m + ny);
        const int32_t iz0 = (n >= 0) ? n : (n + nz);
        const int32_t lxc = (lx0 == 0) ? 0 : (nx - lx0);
        const int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
        const int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
        const int32_t dst_neg = self_yz_to_half[izc * ny + iyc] * nx + lxc;
        p.hs_scat_neg[g] = dst_neg;
        if (iz0 < nz_h) {
          const int32_t dst_pos = self_yz_to_half[iz0 * ny + iy0] * nx + lx0;
          p.gmap_half_gather[g] = dst_pos;
          p.hs_scat_pos_gpt.push_back(g);
          p.hs_scat_pos_dst.push_back(dst_pos);
          if (dst_pos == dst_neg && p.hs_n_self_conj < 16)
            p.hs_self_conj_dst[p.hs_n_self_conj++] = dst_pos;
        } else {
          p.gmap_half_gather[g] = ~dst_neg;
        }
      }
      if ((nz & 1) == 0) {
        for (int32_t g = 0; g < ngpts; ++g) {
          if (g_hat[3LL * g + 2] != -(nz / 2))
            continue;
          const int32_t l = g_hat[3LL * g + 0], m = g_hat[3LL * g + 1];
          const int32_t lx0 = (l >= 0) ? l : (l + nx);
          const int32_t iy0 = (m >= 0) ? m : (m + ny);
          const int32_t lxc = (lx0 == 0) ? 0 : (nx - lx0);
          const int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
          const int32_t da = self_yz_to_half[(nz / 2) * ny + iy0] * nx + lx0;
          const int32_t db = self_yz_to_half[(nz / 2) * ny + iyc] * nx + lxc;
          if (da < db) {
            p.hs_nyq_pair_a.push_back(da);
            p.hs_nyq_pair_b.push_back(db);
          }
        }
      }
    } else {
      const int64_t n_half_pts = static_cast<int64_t>(nx) * p.nrays_self_half;
      p.fs_sym_pos.assign(static_cast<size_t>(std::max<int64_t>(n_half_pts, 1)),
                          -1);
      p.fs_sym_neg.assign(static_cast<size_t>(std::max<int64_t>(n_half_pts, 1)),
                          -1);
      for (int32_t g = 0; g < ngpts; ++g) {
        const int32_t l = g_hat[3LL * g + 0], m = g_hat[3LL * g + 1],
                      n = g_hat[3LL * g + 2];
        const int32_t lx0 = (l >= 0) ? l : (l + nx);
        const int32_t iy0 = (m >= 0) ? m : (m + ny);
        const int32_t iz0 = (n >= 0) ? n : (n + nz);
        const int32_t lxc = (lx0 == 0) ? 0 : (nx - lx0);
        const int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
        const int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
        if (iz0 < nz_h) {
          const int32_t dst_pos = self_yz_to_half[iz0 * ny + iy0] * nx + lx0;
          p.gmap_half_gather[g] = dst_pos;
          p.fs_sym_pos[dst_pos] = g;
          if (izc < nz_h)
            p.fs_sym_neg[self_yz_to_half[izc * ny + iyc] * nx + lxc] = g;
        } else {
          const int32_t dst_neg = self_yz_to_half[izc * ny + iyc] * nx + lxc;
          p.gmap_half_gather[g] = ~dst_neg;
          p.fs_sym_neg[dst_neg] = g;
        }
      }
      p.fs_sym_all_present = true;
      for (int64_t k = 0; k < n_half_pts; ++k) {
        if (p.fs_sym_pos[k] < 0 || p.fs_sym_neg[k] < 0) {
          p.fs_sym_all_present = false;
          break;
        }
      }
    }
  } else {
    p.gmap_full_pos.resize(ngpts);
    if (p.grid_span == kPwGridHalfspace)
      p.gmap_full_neg.resize(ngpts);
    const int64_t n_full_pts = static_cast<int64_t>(nx) * p.nrays_self_full;
    if (p.full_conj_ok) {
      p.full_sym_pos.assign(
          static_cast<size_t>(std::max<int64_t>(n_full_pts, 1)), -1);
      p.full_sym_neg.assign(
          static_cast<size_t>(std::max<int64_t>(n_full_pts, 1)), -1);
    }
    for (int32_t g = 0; g < ngpts; ++g) {
      const int32_t l = g_hat[3LL * g + 0], m = g_hat[3LL * g + 1],
                    n = g_hat[3LL * g + 2];
      const int32_t lx0 = (l >= 0) ? l : (l + nx);
      const int32_t iy0 = (m >= 0) ? m : (m + ny);
      const int32_t iz0 = (n >= 0) ? n : (n + nz);
      const int32_t dst_pos = self_yz_to_full[iz0 * ny + iy0] * nx + lx0;
      p.gmap_full_pos[g] = dst_pos;
      if (!p.gmap_full_neg.empty() || p.full_conj_ok) {
        const int32_t lxc = (lx0 == 0) ? 0 : (nx - lx0);
        const int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
        const int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
        const int32_t dst_neg = self_yz_to_full[izc * ny + iyc] * nx + lxc;
        if (!p.gmap_full_neg.empty())
          p.gmap_full_neg[g] = dst_neg;
        if (p.full_conj_ok) {
          p.full_sym_pos[dst_pos] = g;
          p.full_sym_neg[dst_neg] = g;
        }
      }
    }
    if (p.full_conj_ok) {
      p.full_sym_all_present = true;
      for (int64_t k = 0; k < n_full_pts; ++k) {
        if (p.full_sym_pos[k] < 0 || p.full_sym_neg[k] < 0) {
          p.full_sym_all_present = false;
          break;
        }
      }
    }
  }
}

bool build_x_plans(PwPlan &p, int cur_nth, int32_t pf_self, int32_t ph_self) {
  const int32_t nx = p.nx;
  p.use_chunk_x_full =
      (static_cast<int64_t>(pf_self) * nx * 16LL > kPwXChunkThresholdBytes ||
       cur_nth > 1)
          ? 1
          : 0;
  p.use_chunk_x_half =
      (static_cast<int64_t>(ph_self) * nx * 16LL > kPwXChunkThresholdBytes ||
       cur_nth > 1)
          ? 1
          : 0;

  FftwSingleThreadGuard guard(cur_nth);
  const unsigned flag = cp2k_fftw_flag(p.plan_style);
  int n_x[1] = {nx};
  p.fftw.x_fw_b8.reset(fftw_plan_many_dft(
      1, n_x, kPwXChunk, p.fftw.thr[0].x_a.data(), nullptr, 1, nx,
      p.fftw.thr[0].x_b.data(), nullptr, 1, nx, FFTW_FORWARD, flag));
  p.fftw.x_fw_b1.reset(fftw_plan_many_dft(
      1, n_x, 1, p.fftw.thr[0].x_a.data(), nullptr, 1, nx,
      p.fftw.thr[0].x_b.data(), nullptr, 1, nx, FFTW_FORWARD, flag));
  p.fftw.x_bw_b8.reset(fftw_plan_many_dft(
      1, n_x, kPwXChunk, p.fftw.thr[0].x_a.data(), nullptr, 1, nx,
      p.fftw.thr[0].x_b.data(), nullptr, 1, nx, FFTW_BACKWARD, flag));
  p.fftw.x_bw_b1.reset(fftw_plan_many_dft(
      1, n_x, 1, p.fftw.thr[0].x_a.data(), nullptr, 1, nx,
      p.fftw.thr[0].x_b.data(), nullptr, 1, nx, FFTW_BACKWARD, flag));
  if (!p.fftw.x_fw_b8 || !p.fftw.x_fw_b1 || !p.fftw.x_bw_b8 ||
      !p.fftw.x_bw_b1) {
    p.fftw.x_fw_b8.reset();
    p.fftw.x_fw_b1.reset();
    p.fftw.x_bw_b8.reset();
    p.fftw.x_bw_b1.reset();
    return false;
  }

  if (p.is_half && !p.use_chunk_x_half && p.nrays_self_half > 0) {
    FftwBuffer<fftw_complex> plan_sb, plan_aux;
    if (plan_sb.allocate(p.sb_len_half) && plan_aux.allocate(p.aux_len_half)) {
      p.fftw.x_str_fw_half.reset(fftw_plan_many_dft(
          1, n_x, p.nrays_self_half, plan_sb.data(), nullptr, ph_self, 1,
          plan_aux.data(), nullptr, 1, nx, FFTW_FORWARD, flag));
      p.fftw.x_str_bw_half.reset(fftw_plan_many_dft(
          1, n_x, p.nrays_self_half, plan_aux.data(), nullptr, 1, nx,
          plan_sb.data(), nullptr, ph_self, 1, FFTW_BACKWARD, flag));
    }
    if (!p.fftw.x_str_fw_half || !p.fftw.x_str_bw_half) {
      p.fftw.x_str_fw_half.reset();
      p.fftw.x_str_bw_half.reset();
      p.use_chunk_x_half = 1;
    }
  }
  if (!p.is_half && !p.use_chunk_x_full && p.nrays_self_full > 0) {
    FftwBuffer<fftw_complex> plan_sb, plan_aux;
    if (plan_sb.allocate(p.sb_len_full) && plan_aux.allocate(p.aux_len_full)) {
      p.fftw.x_str_fw_full.reset(fftw_plan_many_dft(
          1, n_x, p.nrays_self_full, plan_sb.data(), nullptr, pf_self, 1,
          plan_aux.data(), nullptr, 1, nx, FFTW_FORWARD, flag));
      p.fftw.x_str_bw_full.reset(fftw_plan_many_dft(
          1, n_x, p.nrays_self_full, plan_aux.data(), nullptr, 1, nx,
          plan_sb.data(), nullptr, pf_self, 1, FFTW_BACKWARD, flag));
    }
    if (!p.fftw.x_str_fw_full || !p.fftw.x_str_bw_full) {
      p.fftw.x_str_fw_full.reset();
      p.fftw.x_str_bw_full.reset();
      p.use_chunk_x_full = 1;
    }
  }
  return true;
}

} // namespace

fftw_complex *PwPlan::rr_data(bool full_z) noexcept {
  if (lease.leased && lease.using_owner)
    return (!full_z && is_half && owner_ok) ? lease.owner_base : nullptr;
  const size_t need = (full_z || !is_half) ? rr_len_full : rr_len_half;
  if (lease.leased)
    return (lease.rr_ptr && lease.rr_cap >= need) ? lease.rr_ptr : nullptr;
  if (!priv.rr_buf.ensure(need, true)) {
    lease.rr_ptr = nullptr;
    lease.rr_cap = 0;
    return nullptr;
  }
  lease.rr_ptr = priv.rr_buf.data();
  lease.rr_cap = priv.rr_buf.size();
  return lease.rr_ptr;
}

fftw_complex *PwPlan::sb_data(bool full_z) noexcept {
  const size_t need = (full_z || !is_half) ? sb_len_full : sb_len_half;
  if (lease.leased) {
    if (lease.using_owner && (full_z || !is_half))
      return nullptr;
    return (lease.sb_ptr && lease.sb_cap >= need) ? lease.sb_ptr : nullptr;
  }
  if (!priv.sb_buf.ensure(need, true)) {
    lease.sb_ptr = nullptr;
    lease.sb_cap = 0;
    return nullptr;
  }
  lease.sb_ptr = priv.sb_buf.data();
  lease.sb_cap = priv.sb_buf.size();
  return lease.sb_ptr;
}

bool PwPlan::ensure_aux(size_t need) noexcept {
  if (need == 0)
    need = 1;
  if (lease.aux_ptr && lease.aux_cap >= need)
    return true;
  return PwPlanRegistry::instance().ensure_aux(*this, need);
}

PwPlanRegistry &PwPlanRegistry::instance() noexcept {
  static PwPlanRegistry reg;
  return reg;
}

void PwPlanRegistry::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  bool leaked = pool_.pinned;
  for (int i = 0; i < kPwMaxPlans; ++i) {
    const PwPlan &p = plans_[i];
    if (p.lease.pin_count > 0 || p.lease.leased) {
      std::fprintf(stderr,
                   "[CP2K-HPC-PW] FATAL: cp2k_hpc_pw_finalize() called with "
                   "active pin/lease on slot %d (pin_count=%d buf_leased=%d "
                   "pool_pinned=%d)\n",
                   i, p.lease.pin_count, p.lease.leased ? 1 : 0,
                   pool_.pinned ? 1 : 0);
      leaked = true;
    }
  }
  if (leaked) {
    std::fflush(stderr);
    std::abort();
  }
  for (int i = 0; i < kPwMaxPlans; ++i) {
    PwPlan &p = plans_[i];
    /* Destroy all live FFTW plan handles immediately before fftw_cleanup() */
    p.fftw.destroy_plans();
    p = PwPlan{};
  }
  pool_.rr_buf.reset();
  pool_.sb_buf.reset();
  pool_.aux_buf.reset();
  pool_.owner_handle = -1;
  pool_.pinned = false;
  lru_clock_ = 0;
}

bool PwPlanRegistry::ensure_r2c_plans_locked(PwPlan &p) noexcept {
  if (p.fftw.r2c_ready)
    return true;
  try {
    const size_t nthr = p.fftw.thr.size();
    const size_t r_pl_sz = 8ULL * static_cast<size_t>(p.nz) * p.ny_pad_r;
    const size_t need_c = static_cast<size_t>(p.ny) * p.nz_h;
    const bool grow_c = (p.fftw.c_wrk_cap < need_c);

    std::vector<FftwBuffer<double>> new_r_pl(nthr);
    std::vector<FftwBuffer<fftw_complex>> new_tmp, new_out;
    if (grow_c) {
      new_tmp.resize(nthr);
      new_out.resize(nthr);
    }
    for (size_t t = 0; t < nthr; ++t) {
      if (!p.fftw.thr[t].r_pl && !new_r_pl[t].allocate(r_pl_sz))
        return false;
      if (grow_c &&
          (!new_tmp[t].allocate(need_c) || !new_out[t].allocate(need_c)))
        return false;
    }

    double *r_pl0 =
        p.fftw.thr[0].r_pl ? p.fftw.thr[0].r_pl.data() : new_r_pl[0].data();
    fftw_complex *c_tmp0 =
        grow_c ? new_tmp[0].data() : p.fftw.thr[0].c_tmp.data();
    fftw_complex *c_out0 =
        grow_c ? new_out[0].data() : p.fftw.thr[0].c_out.data();

    FftwSingleThreadGuard guard(p.nthreads);
    const unsigned flag = cp2k_fftw_flag(p.plan_style);
    int n_z[1] = {p.nz}, n_y[1] = {p.ny};
    FftwPlan pr2c(fftw_plan_many_dft_r2c(1, n_z, p.ny, r_pl0, nullptr,
                                         p.ny_pad_r, 1, c_tmp0, nullptr, 1,
                                         p.nz_h, flag));
    FftwPlan pyfw(fftw_plan_many_dft(1, n_y, p.nz_h, c_tmp0, nullptr, p.nz_h, 1,
                                     c_out0, nullptr, 1, p.ny, FFTW_FORWARD,
                                     flag));
    FftwPlan pybw(fftw_plan_many_dft(1, n_y, p.nz_h, c_out0, nullptr, 1, p.ny,
                                     c_tmp0, nullptr, p.nz_h, 1, FFTW_BACKWARD,
                                     flag));
    FftwPlan pc2r(fftw_plan_many_dft_c2r(1, n_z, p.ny, c_tmp0, nullptr, 1,
                                         p.nz_h, r_pl0, nullptr, p.ny_pad_r, 1,
                                         flag));
    if (!pr2c || !pyfw || !pybw || !pc2r)
      return false;

    for (size_t t = 0; t < nthr; ++t) {
      if (new_r_pl[t])
        p.fftw.thr[t].r_pl = std::move(new_r_pl[t]);
      if (grow_c) {
        p.fftw.thr[t].c_tmp = std::move(new_tmp[t]);
        p.fftw.thr[t].c_out = std::move(new_out[t]);
      }
    }
    if (grow_c)
      p.fftw.c_wrk_cap = need_c;
    p.fftw.r2c_z = std::move(pr2c);
    p.fftw.c2c_y_half_fw = std::move(pyfw);
    p.fftw.c2c_y_half_bw = std::move(pybw);
    p.fftw.c2r_z = std::move(pc2r);
    p.fftw.r2c_ready = true;
    return true;
  } catch (const std::bad_alloc &) {
    return false;
  }
}

bool PwPlanRegistry::ensure_r2c_plans(PwPlan &p) noexcept {
  if (p.fftw.r2c_ready)
    return true;
  std::lock_guard<std::mutex> lk(mu_);
  return ensure_r2c_plans_locked(p);
}

bool PwPlanRegistry::ensure_c2c_plans_locked(PwPlan &p) noexcept {
  if (p.fftw.c2c_ready)
    return true;
  try {
    const size_t nthr = p.fftw.thr.size();
    const size_t c_pl_sz = 4ULL * static_cast<size_t>(p.nz) * p.ny_pad_c;
    const size_t need_c = static_cast<size_t>(p.ny) * p.nz;
    const bool grow_c = (p.fftw.c_wrk_cap < need_c);

    std::vector<FftwBuffer<fftw_complex>> new_c_pl(nthr);
    std::vector<FftwBuffer<fftw_complex>> new_tmp, new_out;
    if (grow_c) {
      new_tmp.resize(nthr);
      new_out.resize(nthr);
    }
    for (size_t t = 0; t < nthr; ++t) {
      if (!p.fftw.thr[t].c_pl && !new_c_pl[t].allocate(c_pl_sz))
        return false;
      if (grow_c &&
          (!new_tmp[t].allocate(need_c) || !new_out[t].allocate(need_c)))
        return false;
    }

    fftw_complex *c_pl0 =
        p.fftw.thr[0].c_pl ? p.fftw.thr[0].c_pl.data() : new_c_pl[0].data();
    fftw_complex *c_tmp0 =
        grow_c ? new_tmp[0].data() : p.fftw.thr[0].c_tmp.data();
    fftw_complex *c_out0 =
        grow_c ? new_out[0].data() : p.fftw.thr[0].c_out.data();

    FftwSingleThreadGuard guard(p.nthreads);
    const unsigned flag = cp2k_fftw_flag(p.plan_style);
    int n_z[1] = {p.nz}, n_y[1] = {p.ny};
    FftwPlan pzfw(fftw_plan_many_dft(1, n_z, p.ny, c_pl0, nullptr, p.ny_pad_c,
                                     1, c_tmp0, nullptr, 1, p.nz, FFTW_FORWARD,
                                     flag));
    FftwPlan pyfw(fftw_plan_many_dft(1, n_y, p.nz, c_tmp0, nullptr, p.nz, 1,
                                     c_out0, nullptr, 1, p.ny, FFTW_FORWARD,
                                     flag));
    FftwPlan pybw(fftw_plan_many_dft(1, n_y, p.nz, c_out0, nullptr, 1, p.ny,
                                     c_tmp0, nullptr, p.nz, 1, FFTW_BACKWARD,
                                     flag));
    FftwPlan pzbw(fftw_plan_many_dft(1, n_z, p.ny, c_tmp0, nullptr, 1, p.nz,
                                     c_pl0, nullptr, p.ny_pad_c, 1,
                                     FFTW_BACKWARD, flag));
    if (!pzfw || !pyfw || !pybw || !pzbw)
      return false;

    for (size_t t = 0; t < nthr; ++t) {
      if (new_c_pl[t])
        p.fftw.thr[t].c_pl = std::move(new_c_pl[t]);
      if (grow_c) {
        p.fftw.thr[t].c_tmp = std::move(new_tmp[t]);
        p.fftw.thr[t].c_out = std::move(new_out[t]);
      }
    }
    if (grow_c)
      p.fftw.c_wrk_cap = need_c;
    p.fftw.c2c_z_fw = std::move(pzfw);
    p.fftw.c2c_y_fw = std::move(pyfw);
    p.fftw.c2c_y_bw = std::move(pybw);
    p.fftw.c2c_z_bw = std::move(pzbw);
    p.fftw.c2c_ready = true;
    return true;
  } catch (const std::bad_alloc &) {
    return false;
  }
}

bool PwPlanRegistry::ensure_c2c_plans(PwPlan &p) noexcept {
  if (p.fftw.c2c_ready)
    return true;
  std::lock_guard<std::mutex> lk(mu_);
  return ensure_c2c_plans_locked(p);
}

int32_t PwPlanRegistry::ensure_plan(
    int32_t grid_id, int32_t nx, int32_t ny, int32_t nz, int32_t nx_loc,
    int32_t np, int32_t my_pos, int32_t max_nray, const int32_t *yzp,
    const int32_t *nyzray, const int32_t *x_start, const int32_t *x_cnt,
    int32_t grid_span, int32_t spherical, int32_t ngpts, const int32_t *g_hat,
    int32_t plan_style, int32_t want_half, int32_t *out_is_half) {
  if (out_is_half)
    *out_is_half = 0;
  if (nx <= 0 || ny <= 0 || nz <= 0 || np <= 0 || my_pos < 0 || my_pos >= np)
    return -1;
  if (static_cast<int64_t>(ny) * nz > static_cast<int64_t>(INT32_MAX) / 2)
    return -1;
  const int32_t nrays_self_full = nyzray[my_pos];
  if (static_cast<int64_t>(nx) * nrays_self_full >
      static_cast<int64_t>(INT32_MAX) - 1)
    return -1;

  const uint64_t lhash = compute_layout_hash(np, max_nray, yzp, nyzray, x_start,
                                             x_cnt, ngpts, g_hat);
  const int cur_nth = cp2k::hpc::omp_max_threads();

  std::lock_guard<std::mutex> lk(mu_);
  for (int i = 0; i < kPwMaxPlans; ++i) {
    PwPlan &p = plans_[i];
    if (p.in_use && p.grid_id == grid_id && p.nx == nx && p.ny == ny &&
        p.nz == nz && p.nx_loc == nx_loc && p.np == np && p.my_pos == my_pos &&
        p.ngpts == ngpts && p.grid_span == grid_span &&
        p.spherical == spherical && p.plan_style == plan_style &&
        p.want_half == want_half && p.nrays_self_full == nrays_self_full &&
        p.plan_nth == cur_nth && p.layout_hash == lhash) {
      p.lru_tick = ++lru_clock_;
      ++p.lease.pin_count;
      if (out_is_half)
        *out_is_half = p.is_half;
      return i;
    }
  }

  int32_t slot = -1;
  uint64_t best_tick = UINT64_MAX;
  for (int i = 0; i < kPwMaxPlans; ++i) {
    if (!plans_[i].in_use && plans_[i].lease.pin_count == 0) {
      slot = i;
      break;
    }
    if (plans_[i].lease.pin_count == 0 && plans_[i].lru_tick < best_tick) {
      best_tick = plans_[i].lru_tick;
      slot = i;
    }
  }
  if (slot < 0)
    return -1;

  plans_[slot] = PwPlan{};
  PwPlan &p = plans_[slot];
  p.in_use = true;
  p.lease.pin_count = 1;
  p.lru_tick = ++lru_clock_;
  p.grid_id = grid_id;
  p.nx = nx;
  p.ny = ny;
  p.nz = nz;
  p.nx_loc = nx_loc;
  p.np = np;
  p.my_pos = my_pos;
  p.grid_span = grid_span;
  p.spherical = spherical;
  p.ngpts = ngpts;
  p.plan_style = plan_style;
  p.want_half = want_half;
  p.nrays_self_full = nrays_self_full;
  p.plan_nth = cur_nth;
  p.nthreads = cur_nth;
  p.layout_hash = lhash;

  const int32_t nz_h = nz / 2 + 1;
  p.nz_h = nz_h;
  const int32_t ny_r8 = ((ny + 7) / 8) * 8;
  p.ny_pad_r = (ny_r8 % 16 == 0) ? (ny_r8 + 8) : ny_r8;
  const int32_t ny_c4 = ((ny + 3) / 4) * 4;
  p.ny_pad_c = (ny_c4 % 8 == 0) ? (ny_c4 + 4) : ny_c4;

  const int64_t nyz = static_cast<int64_t>(ny) * nz;
  std::vector<int32_t> yz_owner(static_cast<size_t>(nyz), -1);
  p.nray_full.assign(np, 0);
  p.pitch_full.assign(np, 0);
  p.nray_half.assign(np, 0);
  p.pitch_half.assign(np, 0);
  p.full_lin_off.assign(np + 1, 0);
  p.half_lin_off.assign(np + 1, 0);

  int64_t tot_full_rays = 0;
  for (int32_t ip = 0; ip < np; ++ip) {
    const int32_t nr = nyzray[ip];
    p.nray_full[ip] = nr;
    p.pitch_full[ip] = pw_ray_pitch(nr);
    p.full_lin_off[ip] = static_cast<int32_t>(tot_full_rays);
    tot_full_rays += nr;
    int32_t nh = 0;
    for (int32_t ir = 0; ir < nr; ++ir) {
      const int32_t iy0 =
          yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 0] - 1;
      const int32_t iz0 =
          yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 1] - 1;
      yz_owner[static_cast<int64_t>(iz0) * ny + iy0] = ip;
      if (iz0 < nz_h)
        ++nh;
    }
    p.nray_half[ip] = nh;
    p.pitch_half[ip] = pw_ray_pitch(nh);
    p.half_lin_off[ip + 1] = p.half_lin_off[ip] + nh;
  }
  p.full_lin_off[np] = static_cast<int32_t>(tot_full_rays);
  p.is_full_plane = (tot_full_rays == nyz) ? 1 : 0;
  p.nrays_self_half = p.nray_half[my_pos];

  int32_t conj_ok =
      (grid_span == kPwGridHalfspace || grid_span == kPwGridFullspace) ? 1 : 0;
  for (int32_t ip = 0; ip < np && conj_ok; ++ip) {
    for (int32_t ir = 0; ir < nyzray[ip]; ++ir) {
      const int32_t iy0 =
          yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 0] - 1;
      const int32_t iz0 =
          yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 1] - 1;
      const int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
      const int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
      if (yz_owner[static_cast<int64_t>(izc) * ny + iyc] != ip) {
        conj_ok = 0;
        break;
      }
    }
  }
  p.is_half = (want_half && conj_ok) ? 1 : 0;
  p.full_conj_ok =
      (!p.is_half && conj_ok && grid_span == kPwGridFullspace && !spherical);

  const size_t nf = static_cast<size_t>(std::max<int64_t>(tot_full_rays, 1));
  const size_t nh_tot =
      static_cast<size_t>(std::max<int32_t>(p.half_lin_off[np], 1));
  p.full_lin.resize(nf);
  p.full_r2c_src.resize(nf);
  p.full_c2r_dst.resize(nf);
  p.full_c2r_conj.resize(nf);
  p.full_c2r_mir.resize(nf);
  p.half_lin.resize(nh_tot);
  p.self_ky0.resize(static_cast<size_t>(std::max(nrays_self_full, 1)));
  p.self_kz0.resize(static_cast<size_t>(std::max(nrays_self_full, 1)));
  p.self_ky0_half.resize(static_cast<size_t>(std::max(p.nrays_self_half, 1)));
  p.self_kz0_half.resize(static_cast<size_t>(std::max(p.nrays_self_half, 1)));

  std::vector<int32_t> self_yz_to_full(static_cast<size_t>(nyz), -1);
  std::vector<int32_t> self_yz_to_half(static_cast<size_t>(ny) * nz_h, -1);

  int64_t pos_f = 0, pos_h = 0;
  const int32_t z_nyq = ((nz & 1) == 0) ? (nz / 2) : -1;
  for (int32_t ip = 0; ip < np; ++ip) {
    int32_t h_local = 0;
    for (int32_t ir = 0; ir < nyzray[ip]; ++ir) {
      const int32_t iy0 =
          yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 0] - 1;
      const int32_t iz0 =
          yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 1] - 1;
      const int32_t lin = iz0 * ny + iy0;
      p.full_lin[pos_f] = lin;
      if (iz0 < nz_h) {
        p.full_r2c_src[pos_f] = lin;
        p.full_c2r_dst[pos_f] = lin;
        if (iz0 == 0 || iz0 == z_nyq) {
          const int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
          p.full_c2r_conj[pos_f] = 2;
          p.full_c2r_mir[pos_f] = iz0 * ny + iyc;
        } else {
          p.full_c2r_conj[pos_f] = 0;
          p.full_c2r_mir[pos_f] = lin;
        }
        p.half_lin[pos_h++] = lin;
        if (ip == my_pos) {
          self_yz_to_half[lin] = h_local;
          p.self_ky0_half[h_local] = iy0;
          p.self_kz0_half[h_local] = iz0;
        }
        ++h_local;
      } else {
        const int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
        const int32_t linc = (nz - iz0) * ny + iyc;
        p.full_r2c_src[pos_f] = ~linc;
        p.full_c2r_dst[pos_f] = linc;
        p.full_c2r_conj[pos_f] = 1;
        p.full_c2r_mir[pos_f] = linc;
      }
      if (ip == my_pos) {
        self_yz_to_full[lin] = ir;
        p.self_ky0[ir] = iy0;
        p.self_kz0[ir] = iz0;
      }
      ++pos_f;
    }
  }

  p.fw_sc_full.assign(np, 0);
  p.fw_sd_full.assign(np, 0);
  p.fw_rc_full.assign(np, 0);
  p.fw_rd_full.assign(np, 0);
  p.bw_sc_full.assign(np, 0);
  p.bw_sd_full.assign(np, 0);
  p.bw_rc_full.assign(np, 0);
  p.bw_rd_full.assign(np, 0);
  p.fw_sc_half.assign(np, 0);
  p.fw_sd_half.assign(np, 0);
  p.fw_rc_half.assign(np, 0);
  p.fw_rd_half.assign(np, 0);
  p.bw_sc_half.assign(np, 0);
  p.bw_sd_half.assign(np, 0);
  p.bw_rc_half.assign(np, 0);
  p.bw_rd_half.assign(np, 0);

  int64_t sd_f = 0, sd_h = 0;
  const int32_t pf_self = p.pitch_full[my_pos];
  const int32_t ph_self = p.pitch_half[my_pos];
  constexpr int64_t kMaxI32 = INT32_MAX;
  for (int32_t ip = 0; ip < np; ++ip) {
    const int64_t c_sf = static_cast<int64_t>(p.pitch_full[ip]) * nx_loc;
    const int64_t c_rf = static_cast<int64_t>(pf_self) * x_cnt[ip];
    const int64_t d_rf = static_cast<int64_t>(pf_self) * x_start[ip];
    const int64_t c_sh = static_cast<int64_t>(p.pitch_half[ip]) * nx_loc;
    const int64_t c_rh = static_cast<int64_t>(ph_self) * x_cnt[ip];
    const int64_t d_rh = static_cast<int64_t>(ph_self) * x_start[ip];
    if (c_sf > kMaxI32 || sd_f > kMaxI32 || c_rf > kMaxI32 || d_rf > kMaxI32 ||
        c_sh > kMaxI32 || sd_h > kMaxI32 || c_rh > kMaxI32 || d_rh > kMaxI32) {
      plans_[slot] = PwPlan{};
      return -1;
    }
    p.fw_sc_full[ip] = p.bw_rc_full[ip] = static_cast<int32_t>(c_sf);
    p.fw_sd_full[ip] = p.bw_rd_full[ip] = static_cast<int32_t>(sd_f);
    p.fw_rc_full[ip] = p.bw_sc_full[ip] = static_cast<int32_t>(c_rf);
    p.fw_rd_full[ip] = p.bw_sd_full[ip] = static_cast<int32_t>(d_rf);
    sd_f += c_sf;

    p.fw_sc_half[ip] = p.bw_rc_half[ip] = static_cast<int32_t>(c_sh);
    p.fw_sd_half[ip] = p.bw_rd_half[ip] = static_cast<int32_t>(sd_h);
    p.fw_rc_half[ip] = p.bw_sc_half[ip] = static_cast<int32_t>(c_rh);
    p.fw_rd_half[ip] = p.bw_sd_half[ip] = static_cast<int32_t>(d_rh);
    sd_h += c_sh;
  }

  build_gspace_maps(p, ngpts, g_hat, self_yz_to_full, self_yz_to_half);

  build_tile_offsets(np, nyz, p.nray_full, p.full_lin, p.full_lin_off,
                     p.full_tile_off, p.full_ntiles);
  build_tile_offsets(np, static_cast<int64_t>(ny) * nz_h, p.nray_half,
                     p.half_lin, p.half_lin_off, p.half_tile_off,
                     p.half_ntiles);

  p.rr_len_half = static_cast<size_t>(std::max<int64_t>(sd_h, 1));
  p.rr_len_full = static_cast<size_t>(std::max<int64_t>(sd_f, 1));
  p.sb_len_half = static_cast<size_t>(
      std::max<int64_t>(static_cast<int64_t>(ph_self) * nx, 1));
  p.sb_len_full = static_cast<size_t>(
      std::max<int64_t>(static_cast<int64_t>(pf_self) * nx, 1));
  p.aux_len_half = static_cast<size_t>(
      std::max<int64_t>(static_cast<int64_t>(nx) * p.nrays_self_half, 1));
  p.aux_len_full = static_cast<size_t>(
      std::max<int64_t>(static_cast<int64_t>(nx) * p.nrays_self_full, 1));

  p.owner_block_off.assign(np, 0);
  p.owner_block_len.assign(np, 0);
  p.owner_write_disp.assign(np, 0);
  p.owner_total = 0;
  p.owner_local_off = 0;
  p.owner_local_cap = 0;
  p.owner_ok = false;
  if (p.is_half && nx_loc == x_cnt[my_pos]) {
    std::vector<uint8_t> x_seen(static_cast<size_t>(nx), 0);
    bool x_disjoint = true;
    for (int32_t ip = 0; ip < np && x_disjoint; ++ip) {
      if (x_cnt[ip] < 0) {
        x_disjoint = false;
        break;
      }
      if (x_cnt[ip] == 0)
        continue;
      if (x_start[ip] < 0 ||
          static_cast<int64_t>(x_start[ip]) + x_cnt[ip] > nx) {
        x_disjoint = false;
        break;
      }
      for (int32_t x = x_start[ip]; x < x_start[ip] + x_cnt[ip]; ++x) {
        if (x_seen[static_cast<size_t>(x)]) {
          x_disjoint = false;
          break;
        }
        x_seen[static_cast<size_t>(x)] = 1;
      }
    }
    if (x_disjoint) {
      constexpr int64_t kMaxOwnerElems = INT64_MAX / 2;
      int64_t total = 0;
      bool ok = true;
      const int64_t x0_me =
          (nx_loc > 0) ? static_cast<int64_t>(x_start[my_pos]) : 0;
      for (int32_t ip = 0; ip < np; ++ip) {
        const int64_t ph = p.pitch_half[ip];
        if (ph < 0 ||
            static_cast<int64_t>(nx) >
                kMaxOwnerElems / std::max<int64_t>(ph, 1)) {
          ok = false;
          break;
        }
        const int64_t raw = static_cast<int64_t>(nx) * ph;
        if (raw > kMaxOwnerElems - 4) {
          ok = false;
          break;
        }
        const int64_t blk = std::max<int64_t>(((raw + 3) / 4) * 4, 4);
        if (total > kMaxOwnerElems - blk) {
          ok = false;
          break;
        }
        p.owner_block_off[ip] = total;
        p.owner_block_len[ip] = blk;
        p.owner_write_disp[ip] = (nx_loc > 0) ? (total + x0_me * ph) : total;
        total += blk;
      }
      if (ok && total > 0 &&
          p.owner_block_len[my_pos] >=
              static_cast<int64_t>(p.sb_len_half)) {
        p.owner_total = total;
        p.owner_local_off = p.owner_block_off[my_pos];
        p.owner_local_cap = p.owner_block_len[my_pos];
        p.owner_ok = true;
      }
    }
  }

  p.fftw.thr.resize(static_cast<size_t>(cur_nth));
  const size_t x_wrk_sz = static_cast<size_t>(kPwXChunk) * nx;
  for (auto &w : p.fftw.thr) {
    if (!w.x_a.allocate(x_wrk_sz) || !w.x_b.allocate(x_wrk_sz)) {
      plans_[slot] = PwPlan{};
      return -1;
    }
  }

  if (!build_x_plans(p, cur_nth, pf_self, ph_self)) {
    plans_[slot] = PwPlan{};
    return -1;
  }

  if (out_is_half)
    *out_is_half = p.is_half;
  return slot;
}

void PwPlanRegistry::release_plan(int32_t handle) noexcept {
  if (handle < 0 || handle >= kPwMaxPlans)
    return;
  std::lock_guard<std::mutex> lk(mu_);
  PwPlan &p = plans_[handle];
  if (p.lease.pin_count <= 0)
    return;
  --p.lease.pin_count;
}

int32_t PwPlanRegistry::acquire_mpi_bufs(
    int32_t handle, int32_t use_half, int32_t need_yz, void **rr_buf,
    int64_t *rr_len, void **sb_buf, int64_t *sb_len, const int32_t **fw_scount,
    const int32_t **fw_sdispl, const int32_t **fw_rcount,
    const int32_t **fw_rdispl, const int32_t **bw_scount,
    const int32_t **bw_sdispl, const int32_t **bw_rcount,
    const int32_t **bw_rdispl) noexcept {
  if (rr_buf)
    *rr_buf = nullptr;
  if (rr_len)
    *rr_len = 0;
  if (sb_buf)
    *sb_buf = nullptr;
  if (sb_len)
    *sb_len = 0;
  if (fw_scount)
    *fw_scount = nullptr;
  if (fw_sdispl)
    *fw_sdispl = nullptr;
  if (fw_rcount)
    *fw_rcount = nullptr;
  if (fw_rdispl)
    *fw_rdispl = nullptr;
  if (bw_scount)
    *bw_scount = nullptr;
  if (bw_sdispl)
    *bw_sdispl = nullptr;
  if (bw_rcount)
    *bw_rcount = nullptr;
  if (bw_rdispl)
    *bw_rdispl = nullptr;
  if (handle < 0 || handle >= kPwMaxPlans || (use_half != 0 && need_yz == 2))
    return 0;

  std::lock_guard<std::mutex> lk(mu_);
  PwPlan &p = plans_[handle];
  if (!p.in_use || p.lease.leased)
    return 0;

  /* Preflight required YZ FFTW plans before committing lease so any OOM/plan
   * failure is caught prior to collective MPI Alltoallv consensus. */
  if (need_yz == 1 && !ensure_r2c_plans_locked(p))
    return 0;
  if (need_yz == 2 && !ensure_c2c_plans_locked(p))
    return 0;

  const bool half = (use_half && p.is_half);
  const size_t need_rr = half ? p.rr_len_half : p.rr_len_full;
  const size_t need_sb = half ? p.sb_len_half : p.sb_len_full;
  const size_t need_aux = half ? p.aux_len_half : p.aux_len_full;

  if (!pool_.pinned) {
    if (!pool_.rr_buf.ensure(need_rr, true) ||
        !pool_.sb_buf.ensure(need_sb, true) ||
        !pool_.aux_buf.ensure(need_aux)) {
      return 0;
    }
    pool_.pinned = true;
    pool_.owner_handle = handle;
    p.lease.using_pool = true;
    p.lease.rr_ptr = pool_.rr_buf.data();
    p.lease.rr_cap = pool_.rr_buf.size();
    p.lease.sb_ptr = pool_.sb_buf.data();
    p.lease.sb_cap = pool_.sb_buf.size();
    p.lease.aux_ptr = pool_.aux_buf.data();
    p.lease.aux_cap = pool_.aux_buf.size();
  } else {
    if (!p.priv.rr_buf.ensure(need_rr, true) ||
        !p.priv.sb_buf.ensure(need_sb, true) ||
        !p.priv.aux_buf.ensure(need_aux)) {
      p.priv.reset();
      return 0;
    }
    p.lease.using_pool = false;
    p.lease.rr_ptr = p.priv.rr_buf.data();
    p.lease.rr_cap = p.priv.rr_buf.size();
    p.lease.sb_ptr = p.priv.sb_buf.data();
    p.lease.sb_cap = p.priv.sb_buf.size();
    p.lease.aux_ptr = p.priv.aux_buf.data();
    p.lease.aux_cap = p.priv.aux_buf.size();
  }
  p.lease.leased = true;
  ++p.lease.pin_count;

  if (rr_buf)
    *rr_buf = p.lease.rr_ptr;
  if (rr_len)
    *rr_len = static_cast<int64_t>(p.lease.rr_cap);
  if (sb_buf)
    *sb_buf = p.lease.sb_ptr;
  if (sb_len)
    *sb_len = static_cast<int64_t>(p.lease.sb_cap);
  if (fw_scount)
    *fw_scount = (half ? p.fw_sc_half : p.fw_sc_full).data();
  if (fw_sdispl)
    *fw_sdispl = (half ? p.fw_sd_half : p.fw_sd_full).data();
  if (fw_rcount)
    *fw_rcount = (half ? p.fw_rc_half : p.fw_rc_full).data();
  if (fw_rdispl)
    *fw_rdispl = (half ? p.fw_rd_half : p.fw_rd_full).data();
  if (bw_scount)
    *bw_scount = (half ? p.bw_sc_half : p.bw_sc_full).data();
  if (bw_sdispl)
    *bw_sdispl = (half ? p.bw_sd_half : p.bw_sd_full).data();
  if (bw_rcount)
    *bw_rcount = (half ? p.bw_rc_half : p.bw_rc_full).data();
  if (bw_rdispl)
    *bw_rdispl = (half ? p.bw_rd_half : p.bw_rd_full).data();
  return 1;
}

void PwPlanRegistry::release_mpi_bufs(int32_t handle) noexcept {
  if (handle < 0 || handle >= kPwMaxPlans)
    return;
  std::lock_guard<std::mutex> lk(mu_);
  PwPlan &p = plans_[handle];
  if (!p.lease.leased)
    return;
  const bool was_pool = p.lease.using_pool;
  p.lease.clear_binding();
  if (was_pool && pool_.owner_handle == handle) {
    pool_.pinned = false;
    pool_.owner_handle = -1;
  } else if (!was_pool) {
    p.priv.reset();
  }
  if (p.lease.pin_count > 0)
    --p.lease.pin_count;
}

int64_t PwPlanRegistry::owner_nelem(int32_t handle, int32_t yz_mode) noexcept {
  if (handle < 0 || handle >= kPwMaxPlans || yz_mode != 1)
    return 0;
  std::lock_guard<std::mutex> lk(mu_);
  PwPlan &p = plans_[handle];
  if (!p.in_use || p.lease.leased || !p.is_half || !p.owner_ok ||
      p.owner_total <= 0)
    return 0;
  if (!ensure_r2c_plans_locked(p))
    return 0;
  return p.owner_total;
}

int32_t PwPlanRegistry::bind_owner_buf(int32_t handle, int32_t yz_mode,
                                       void *owner_buf,
                                       int64_t owner_len) noexcept {
  if (handle < 0 || handle >= kPwMaxPlans || yz_mode != 1 ||
      owner_buf == nullptr || owner_len <= 0)
    return 0;
  if ((reinterpret_cast<uintptr_t>(owner_buf) & 63U) != 0)
    return 0;

  std::lock_guard<std::mutex> lk(mu_);
  PwPlan &p = plans_[handle];
  if (!p.in_use || p.lease.leased || !p.is_half || !p.owner_ok ||
      p.owner_total <= 0 || owner_len < p.owner_total)
    return 0;
  if (p.owner_local_off < 0 ||
      p.owner_local_cap < static_cast<int64_t>(p.sb_len_half) ||
      p.owner_local_off + p.owner_local_cap > p.owner_total)
    return 0;
  if (!ensure_r2c_plans_locked(p))
    return 0;

  const size_t need_aux = p.aux_len_half;
  if (!pool_.pinned) {
    if (!pool_.aux_buf.ensure(need_aux))
      return 0;
    pool_.pinned = true;
    pool_.owner_handle = handle;
    p.lease.using_pool = true;
    p.lease.aux_ptr = pool_.aux_buf.data();
    p.lease.aux_cap = pool_.aux_buf.size();
  } else {
    if (!p.priv.aux_buf.ensure(need_aux)) {
      p.priv.reset();
      return 0;
    }
    p.lease.using_pool = false;
    p.lease.aux_ptr = p.priv.aux_buf.data();
    p.lease.aux_cap = p.priv.aux_buf.size();
  }

  auto *base = static_cast<fftw_complex *>(owner_buf);
  p.lease.leased = true;
  p.lease.using_owner = true;
  p.lease.owner_base = base;
  p.lease.owner_cap = static_cast<size_t>(owner_len);
  p.lease.rr_ptr = nullptr;
  p.lease.rr_cap = 0;
  p.lease.sb_ptr = base + p.owner_local_off;
  p.lease.sb_cap = static_cast<size_t>(p.owner_local_cap);
  ++p.lease.pin_count;
  return 1;
}

bool PwPlanRegistry::ensure_aux(PwPlan &p, size_t need) noexcept {
  if (p.lease.leased && p.lease.using_pool) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pool_.aux_buf.ensure(need)) {
      p.lease.aux_ptr = nullptr;
      p.lease.aux_cap = 0;
      return false;
    }
    p.lease.aux_ptr = pool_.aux_buf.data();
    p.lease.aux_cap = pool_.aux_buf.size();
    return true;
  }
  if (!p.priv.aux_buf.ensure(need)) {
    p.lease.aux_ptr = nullptr;
    p.lease.aux_cap = 0;
    return false;
  }
  p.lease.aux_ptr = p.priv.aux_buf.data();
  p.lease.aux_cap = p.priv.aux_buf.size();
  return true;
}

void PwPlanRegistry::get_scratch_stats(int64_t *pool_rr_cap,
                                       int64_t *pool_sb_cap,
                                       int64_t *pool_aux_cap,
                                       int32_t *pool_pinned,
                                       int32_t *pinned_plans) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (pool_rr_cap)
    *pool_rr_cap = static_cast<int64_t>(pool_.rr_buf.size());
  if (pool_sb_cap)
    *pool_sb_cap = static_cast<int64_t>(pool_.sb_buf.size());
  if (pool_aux_cap)
    *pool_aux_cap = static_cast<int64_t>(pool_.aux_buf.size());
  if (pool_pinned)
    *pool_pinned = pool_.pinned ? 1 : 0;
  if (pinned_plans) {
    int32_t n = 0;
    for (const auto &p : plans_)
      if (p.lease.pin_count > 0)
        ++n;
    *pinned_plans = n;
  }
}

#endif /* __FFTW3 */

} // namespace cp2k::pw
