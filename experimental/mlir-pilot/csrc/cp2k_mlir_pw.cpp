/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 5 Distributed FFT / PW & RS<->PW Modern C++20    */
/*  - RAII FFTW3 plans/workspaces & std::vector maps (zero manual free lists) */
/*  - Templated X-FFT chunking, plane<->rr pack/unpack, and paired YZ FFTs    */
/*  - Shared evidence-justified SIMD transpose (cp2k_mlir_simd_transpose.hpp) */
/*  - AOT MLIR Schedule Library pw_kernels for ray derivatives, halo, & copy  */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_pw.h"
#include "cp2k_mlir_runtime.hpp"
#include "cp2k_mlir_simd_transpose.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__FFTW3)
#include <fftw3.h>
#endif

#if defined(__has_include)
#if __has_include("cp2k_mlir_kernels_abi.h")
#include "cp2k_mlir_kernels_abi.h"
#define CP2K_MLIR_PW_HAVE_GENERATED_ABI 1
#endif
#endif

namespace {

constexpr int64_t kPwTile = 64;
constexpr int kPwXChunk = 8;
constexpr int kPwMaxPlans = 32;
constexpr int32_t kPwGridHalfspace = 211;
constexpr int32_t kPwGridFullspace = 212;
constexpr int64_t kPwXChunkThresholdBytes = 4LL * 1024LL * 1024LL;

#if !defined(CP2K_MLIR_PW_HAVE_GENERATED_ABI)
extern "C" {
void pw_ray_ig_vec_over_tile64(const double *, const double *, double, double *);
void pw_ray_ig_vec_accum_tile64(const double *, const double *, double, double *);
void pw_ray_ig_const_over_tile64(const double *, double, double *);
void pw_ray_ig_const_accum_tile64(const double *, double, double *);
void pw_scale_complex_tile64(const double *, double, double *);
void pw_halo_add_tile64(const double *, double *);
void pw_r2c_tile64(const double *, double *);
void pw_c2r_tile64(const double *, double *);
void pw_pack_pair_tile64(const double *, const double *, double, double, double *);
void pw_pack_pair_scaled_tile64(const double *, const double *, const double *,
                                const double *, double, double, double *);
void pw_unpack_pair_over_tile64(const double *, double *, double *);
void pw_unpack_pair_accum_tile64(const double *, double *, double *);
void linalg_axpby_tile64(const double *, double, double, double *);
void linalg_scale_tile64(const double *, double, double *);
}
#endif

inline void call_mlir_ig_vec(int64_t n, const double *g_vec, const double *z_in,
                             double alpha, double *z_out, int32_t accum) noexcept {
  int64_t i = 0;
  if (accum) {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_ray_ig_vec_accum_tile64(g_vec + i, z_in + 2LL * i, alpha, z_out + 2LL * i);
    for (; i < n; ++i) {
      const double g = g_vec[i] * alpha;
      z_out[2LL * i + 0] += -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] += g * z_in[2LL * i + 0];
    }
  } else {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_ray_ig_vec_over_tile64(g_vec + i, z_in + 2LL * i, alpha, z_out + 2LL * i);
    for (; i < n; ++i) {
      const double g = g_vec[i] * alpha;
      z_out[2LL * i + 0] = -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] = g * z_in[2LL * i + 0];
    }
  }
}

inline void call_mlir_ig_const(int32_t n, const double *z_in, double g_val,
                               double *z_out, int32_t accum) noexcept {
  int32_t i = 0;
  if (accum) {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_ray_ig_const_accum_tile64(z_in + 2LL * i, g_val, z_out + 2LL * i);
    for (; i < n; ++i) {
      z_out[2LL * i + 0] += -g_val * z_in[2LL * i + 1];
      z_out[2LL * i + 1] += g_val * z_in[2LL * i + 0];
    }
  } else {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_ray_ig_const_over_tile64(z_in + 2LL * i, g_val, z_out + 2LL * i);
    for (; i < n; ++i) {
      z_out[2LL * i + 0] = -g_val * z_in[2LL * i + 1];
      z_out[2LL * i + 1] = g_val * z_in[2LL * i + 0];
    }
  }
}

inline void call_mlir_scale_complex(int32_t n, const double *z_in, double scale,
                                    double *z_out) noexcept {
  int32_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile)
    pw_scale_complex_tile64(z_in + 2LL * i, scale, z_out + 2LL * i);
  for (; i < n; ++i) {
    z_out[2LL * i + 0] = scale * z_in[2LL * i + 0];
    z_out[2LL * i + 1] = scale * z_in[2LL * i + 1];
  }
}

inline void add_vec_dp(const double *src, double *dst, int64_t n) noexcept {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile) pw_halo_add_tile64(src + i, dst + i);
  for (; i < n; ++i) dst[i] += src[i];
}

#if defined(__FFTW3)

using cp2k::mlir::FftwBuffer;
using cp2k::mlir::FftwPlan;
using cp2k::mlir::parallel_range;

struct FftwSingleThreadGuard {
  int saved_nth = 1;
  explicit FftwSingleThreadGuard(int nth) noexcept : saved_nth(nth) {
#if defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
    if (saved_nth > 1) fftw_plan_with_nthreads(1);
#endif
  }
  ~FftwSingleThreadGuard() {
#if defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
    if (saved_nth > 1) fftw_plan_with_nthreads(saved_nth);
#endif
  }
};

struct PwThrWs {
  FftwBuffer<double> r_pl;       /* [8 * nz * ny_pad_r] */
  FftwBuffer<fftw_complex> c_tmp;/* [ny * nz] */
  FftwBuffer<fftw_complex> c_out;/* [ny * nz] */
  FftwBuffer<fftw_complex> c_pl; /* [4 * nz * ny_pad_c] */
  FftwBuffer<fftw_complex> x_a;  /* [kPwXChunk * nx] */
  FftwBuffer<fftw_complex> x_b;  /* [kPwXChunk * nx] */
};

struct PwPlan {
  bool in_use = false;
  uint64_t lru_tick = 0;

  /* Lookup key */
  int32_t grid_id = 0, nx = 0, ny = 0, nz = 0, nx_loc = 0;
  int32_t np = 0, my_pos = 0, grid_span = 0, spherical = 0, ngpts = 0;
  int32_t plan_style = 0, want_half = 0, nrays_self_full = 0, plan_nth = 0;
  uint64_t layout_hash = 0;

  /* Derived geometry */
  int32_t nz_h = 0, ny_pad_r = 0, ny_pad_c = 0;
  int32_t is_half = 0, is_full_plane = 0;
  int32_t use_chunk_x_full = 0, use_chunk_x_half = 0;
  int32_t nthreads = 1, nrays_self_half = 0;
  int32_t full_ntiles = 0, half_ntiles = 0;
  bool r2c_plans_ready = false, c2c_plans_ready = false;
  size_t c_wrk_cap = 0;

  /* Per-rank counts, pitches, and MPI Alltoallv tables */
  std::vector<int32_t> nray_full, pitch_full, nray_half, pitch_half;
  std::vector<int32_t> fw_sc_full, fw_sd_full, fw_rc_full, fw_rd_full;
  std::vector<int32_t> bw_sc_full, bw_sd_full, bw_rc_full, bw_rd_full;
  std::vector<int32_t> fw_sc_half, fw_sd_half, fw_rc_half, fw_rd_half;
  std::vector<int32_t> bw_sc_half, bw_sd_half, bw_rc_half, bw_rd_half;

  /* Persistent MPI & internal ray buffers */
  FftwBuffer<fftw_complex> rr_buf, sb_buf, gin_half, z_rays;

  /* Ray-plane linear index tables */
  std::vector<int32_t> full_lin, full_lin_off, full_tile_off;
  std::vector<int32_t> full_r2c_src, full_c2r_dst, full_c2r_conj, full_c2r_mir;
  std::vector<int32_t> half_lin, half_lin_off, half_tile_off;
  std::vector<int32_t> self_ky0, self_kz0;
  std::vector<int32_t> self_ky0_half, self_kz0_half;

  /* Precomputed G-space <-> ray-space gather/scatter maps */
  std::vector<int32_t> gmap_half_gather, gmap_full_pos, gmap_full_neg;
  std::vector<int32_t> hs_scat_neg, hs_scat_pos_gpt, hs_scat_pos_dst;
  std::array<int32_t, 16> hs_self_conj_dst{};
  int32_t hs_n_self_conj = 0;
  std::vector<int32_t> hs_nyq_pair_a, hs_nyq_pair_b;
  std::vector<int32_t> fs_sym_pos, fs_sym_neg;
  bool fs_sym_all_present = false;

  /* FFTW3 Plans (all single-threaded, executed across OpenMP threads) */
  FftwPlan p_r2c_z, p_c2c_y_half_fw, p_c2c_y_half_bw, p_c2r_z;
  FftwPlan p_c2c_z_fw, p_c2c_y_fw, p_c2c_y_bw, p_c2c_z_bw;
  FftwPlan p_x_fw_b8, p_x_fw_b1, p_x_bw_b8, p_x_bw_b1;
  FftwPlan p_x_str_fw_half, p_x_str_bw_half, p_x_str_fw_full, p_x_str_bw_full;

  std::vector<PwThrWs> thr;
};

std::array<PwPlan, kPwMaxPlans> g_plans;
uint64_t g_lru_clock = 0;

inline unsigned cp2k_fftw_flag(int32_t plan_style) noexcept {
  switch (plan_style) {
    case 2: return FFTW_MEASURE;
    case 3: return FFTW_PATIENT;
    case 4: return FFTW_EXHAUSTIVE;
    default: return FFTW_ESTIMATE;
  }
}

inline int32_t pw_ray_pitch(int32_t nr) noexcept {
  return (nr <= 0) ? 0 : (((nr & 31) == 0) ? (nr + 1) : nr);
}

inline double miller_g_eff(int32_t k0, int32_t n, double b_dir,
                           int32_t nyq) noexcept {
  const int32_t k = (k0 <= (n - 1) / 2) ? k0 : (k0 - n);
  return (k == nyq) ? 0.0 : (b_dir * static_cast<double>(k));
}

inline void zero_sb_pad(fftw_complex *sb, int32_t nx, int32_t nr,
                        int32_t pr) noexcept {
  if (pr <= nr) return;
  for (int32_t ix = 0; ix < nx; ++ix) {
    for (int32_t r = nr; r < pr; ++r) {
      sb[static_cast<int64_t>(ix) * pr + r][0] = 0.0;
      sb[static_cast<int64_t>(ix) * pr + r][1] = 0.0;
    }
  }
}

uint64_t compute_layout_hash(int32_t np, int32_t max_nray, const int32_t *yzp,
                             const int32_t *nyzray, const int32_t *x_start,
                             const int32_t *x_cnt, int32_t ngpts,
                             const int32_t *g_hat) noexcept {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&](int32_t v) {
    h = (h ^ static_cast<uint64_t>(static_cast<uint32_t>(v))) * 1099511628211ULL;
  };
  for (int32_t ip = 0; ip < np; ++ip) {
    mix(nyzray[ip]);
    mix(x_start[ip]);
    mix(x_cnt[ip]);
    if (nyzray[ip] > 0) {
      const int32_t *p0 = yzp + 2LL * static_cast<int64_t>(ip) * max_nray;
      const int32_t *p1 = p0 + 2LL * (nyzray[ip] - 1);
      mix(p0[0] * 65537 + p0[1]);
      mix(p1[0] * 65537 + p1[1]);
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
  if (plane_pts <= kTileSz) return;
  for (int32_t ip = 0; ip < np; ++ip) {
    const int32_t nr = nray[ip];
    const int32_t *l = lin.data() + lin_off[ip];
    for (int32_t ir = 1; ir < nr; ++ir)
      if (l[ir] <= l[ir - 1]) return;
  }
  ntiles = static_cast<int32_t>((plane_pts - 1) / kTileSz + 1);
  tile_off.resize(static_cast<size_t>(ntiles + 1) * static_cast<size_t>(np));
  for (int32_t ip = 0; ip < np; ++ip) {
    const int32_t nr = nray[ip];
    const int32_t *l = lin.data() + lin_off[ip];
    int32_t ir = 0;
    for (int32_t it = 0; it < ntiles; ++it) {
      while (ir < nr && l[ir] < it * kTileSz) ++ir;
      tile_off[static_cast<size_t>(it) * np + ip] = ir;
    }
    tile_off[static_cast<size_t>(ntiles) * np + ip] = nr;
  }
}

void ensure_r2c_plans(PwPlan &p) {
  if (p.r2c_plans_ready) return;
#ifdef _OPENMP
#pragma omp critical(cp2k_mlir_pw_plan_lock)
#endif
  if (!p.r2c_plans_ready) {
    const size_t r_pl_sz = 8ULL * static_cast<size_t>(p.nz) * p.ny_pad_r;
    const size_t need_c = static_cast<size_t>(p.ny) * p.nz_h;
    const bool grow_c = (p.c_wrk_cap < need_c);
    for (auto &w : p.thr) {
      if (!w.r_pl) w.r_pl.allocate(r_pl_sz);
      if (grow_c) {
        w.c_tmp.allocate(need_c);
        w.c_out.allocate(need_c);
      }
    }
    if (grow_c) p.c_wrk_cap = need_c;

    FftwSingleThreadGuard guard(p.nthreads);
    const unsigned flag = cp2k_fftw_flag(p.plan_style);
    int n_z[1] = {p.nz}, n_y[1] = {p.ny};
    p.p_r2c_z.reset(fftw_plan_many_dft_r2c(
        1, n_z, p.ny, p.thr[0].r_pl.data(), nullptr, p.ny_pad_r, 1,
        p.thr[0].c_tmp.data(), nullptr, 1, p.nz_h, flag));
    p.p_c2c_y_half_fw.reset(fftw_plan_many_dft(
        1, n_y, p.nz_h, p.thr[0].c_tmp.data(), nullptr, p.nz_h, 1,
        p.thr[0].c_out.data(), nullptr, 1, p.ny, FFTW_FORWARD, flag));
    p.p_c2c_y_half_bw.reset(fftw_plan_many_dft(
        1, n_y, p.nz_h, p.thr[0].c_out.data(), nullptr, 1, p.ny,
        p.thr[0].c_tmp.data(), nullptr, p.nz_h, 1, FFTW_BACKWARD, flag));
    p.p_c2r_z.reset(fftw_plan_many_dft_c2r(
        1, n_z, p.ny, p.thr[0].c_tmp.data(), nullptr, 1, p.nz_h,
        p.thr[0].r_pl.data(), nullptr, p.ny_pad_r, 1, flag));
    p.r2c_plans_ready = true;
  }
}

void ensure_c2c_plans(PwPlan &p) {
  if (p.c2c_plans_ready) return;
#ifdef _OPENMP
#pragma omp critical(cp2k_mlir_pw_plan_lock)
#endif
  if (!p.c2c_plans_ready) {
    const size_t c_pl_sz = 4ULL * static_cast<size_t>(p.nz) * p.ny_pad_c;
    const size_t need_c = static_cast<size_t>(p.ny) * p.nz;
    const bool grow_c = (p.c_wrk_cap < need_c);
    for (auto &w : p.thr) {
      if (!w.c_pl) w.c_pl.allocate(c_pl_sz);
      if (grow_c) {
        w.c_tmp.allocate(need_c);
        w.c_out.allocate(need_c);
      }
    }
    if (grow_c) p.c_wrk_cap = need_c;

    FftwSingleThreadGuard guard(p.nthreads);
    const unsigned flag = cp2k_fftw_flag(p.plan_style);
    int n_z[1] = {p.nz}, n_y[1] = {p.ny};
    p.p_c2c_z_fw.reset(fftw_plan_many_dft(
        1, n_z, p.ny, p.thr[0].c_pl.data(), nullptr, p.ny_pad_c, 1,
        p.thr[0].c_tmp.data(), nullptr, 1, p.nz, FFTW_FORWARD, flag));
    p.p_c2c_y_fw.reset(fftw_plan_many_dft(
        1, n_y, p.nz, p.thr[0].c_tmp.data(), nullptr, p.nz, 1,
        p.thr[0].c_out.data(), nullptr, 1, p.ny, FFTW_FORWARD, flag));
    p.p_c2c_y_bw.reset(fftw_plan_many_dft(
        1, n_y, p.nz, p.thr[0].c_out.data(), nullptr, 1, p.ny,
        p.thr[0].c_tmp.data(), nullptr, p.nz, 1, FFTW_BACKWARD, flag));
    p.p_c2c_z_bw.reset(fftw_plan_many_dft(
        1, n_z, p.ny, p.thr[0].c_tmp.data(), nullptr, 1, p.nz,
        p.thr[0].c_pl.data(), nullptr, p.ny_pad_c, 1, FFTW_BACKWARD, flag));
    p.c2c_plans_ready = true;
  }
}

/* Unified templated plane <-> rr_buf pack/unpack (replaces ~170 LOC duplication). */
template <bool IsPack>
inline void transfer_plane_rr(const PwPlan &p, int32_t ix, fftw_complex *c_out,
                              bool use_half) noexcept {
  const int32_t np = p.np;
  const int32_t *nray = use_half ? p.nray_half.data() : p.nray_full.data();
  const int32_t *pitch = use_half ? p.pitch_half.data() : p.pitch_full.data();
  const int32_t *disp =
      IsPack ? (use_half ? p.fw_sd_half.data() : p.fw_sd_full.data())
             : (use_half ? p.bw_rd_half.data() : p.bw_rd_full.data());
  const int32_t *lin = use_half ? p.half_lin.data() : p.full_lin.data();
  const int32_t *off = use_half ? p.half_lin_off.data() : p.full_lin_off.data();
  const int32_t *toff =
      use_half ? (p.half_tile_off.empty() ? nullptr : p.half_tile_off.data())
               : (p.full_tile_off.empty() ? nullptr : p.full_tile_off.data());
  const int32_t ntiles = use_half ? p.half_ntiles : p.full_ntiles;
  double *plane = reinterpret_cast<double *>(c_out);

  if constexpr (!IsPack) {
    if (!p.is_full_plane) {
      const int64_t npts = static_cast<int64_t>(p.ny) * (use_half ? p.nz_h : p.nz);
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
#if defined(__SSE2__)
    for (; k + 4 <= len; k += 4) {
      if constexpr (IsPack) {
        const __m128d v0 = _mm_loadu_pd(plane + 2LL * idx[k + 0]);
        const __m128d v1 = _mm_loadu_pd(plane + 2LL * idx[k + 1]);
        const __m128d v2 = _mm_loadu_pd(plane + 2LL * idx[k + 2]);
        const __m128d v3 = _mm_loadu_pd(plane + 2LL * idx[k + 3]);
        _mm_storeu_pd(rr_seg + 2LL * (k + 0), v0);
        _mm_storeu_pd(rr_seg + 2LL * (k + 1), v1);
        _mm_storeu_pd(rr_seg + 2LL * (k + 2), v2);
        _mm_storeu_pd(rr_seg + 2LL * (k + 3), v3);
      } else {
        const __m128d v0 = _mm_loadu_pd(rr_seg + 2LL * (k + 0));
        const __m128d v1 = _mm_loadu_pd(rr_seg + 2LL * (k + 1));
        const __m128d v2 = _mm_loadu_pd(rr_seg + 2LL * (k + 2));
        const __m128d v3 = _mm_loadu_pd(rr_seg + 2LL * (k + 3));
        _mm_storeu_pd(plane + 2LL * idx[k + 0], v0);
        _mm_storeu_pd(plane + 2LL * idx[k + 1], v1);
        _mm_storeu_pd(plane + 2LL * idx[k + 2], v2);
        _mm_storeu_pd(plane + 2LL * idx[k + 3], v3);
      }
    }
#endif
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
        if (len <= 0) continue;
        double *rr_seg = reinterpret_cast<double *>(
            const_cast<fftw_complex *>(p.rr_buf.data()) +
            static_cast<int64_t>(disp[ip]) +
            static_cast<int64_t>(ix) * pitch[ip] + ir0);
        copy_seg(lin + off[ip] + ir0, rr_seg, len, true);
      }
    }
    if constexpr (IsPack) {
      for (int32_t ip = 0; ip < np; ++ip) {
        const int32_t nr = nray[ip], pr = pitch[ip];
        if (pr > nr && nr > 0) {
          double *dst = reinterpret_cast<double *>(
              const_cast<fftw_complex *>(p.rr_buf.data()) +
              static_cast<int64_t>(disp[ip]) + static_cast<int64_t>(ix) * pr);
          for (int32_t r = nr; r < pr; ++r)
            dst[2LL * r + 0] = dst[2LL * r + 1] = 0.0;
        }
      }
    }
    return;
  }

  for (int32_t ip = 0; ip < np; ++ip) {
    const int32_t nr = nray[ip];
    if (nr <= 0) continue;
    const int32_t pr = pitch[ip];
    double *rr_seg = reinterpret_cast<double *>(
        const_cast<fftw_complex *>(p.rr_buf.data()) +
        static_cast<int64_t>(disp[ip]) + static_cast<int64_t>(ix) * pr);
    copy_seg(lin + off[ip], rr_seg, nr, false);
    if constexpr (IsPack) {
      for (int32_t r = nr; r < pr; ++r)
        rr_seg[2LL * r + 0] = rr_seg[2LL * r + 1] = 0.0;
    }
  }
}

/* Unified templated chunked forward X-FFT (replaces 3 copies). */
template <class OnBatch, class OnSingle>
inline void run_x_fw_chunked(PwPlan &p, int32_t nrays, int32_t pitch,
                             const fftw_complex *sb, OnBatch &&on_batch,
                             OnSingle &&on_single) {
  if (nrays <= 0) return;
  const int32_t nx = p.nx;
  const double *sb_d = reinterpret_cast<const double *>(sb);
  parallel_range(nrays, 32, p.nthreads, [&](int tid, int64_t r_lo, int64_t r_hi) {
    fftw_complex *xa = p.thr[tid].x_a.data();
    fftw_complex *xb = p.thr[tid].x_b.data();
    int64_t r0 = r_lo;
    for (; r0 + kPwXChunk <= r_hi; r0 += kPwXChunk) {
      cp2k::mlir::simd::gather_x_rays_cd<kPwXChunk>(
          sb_d, nx, pitch, r0, reinterpret_cast<double *>(xa));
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

/* Unified templated chunked backward X-FFT (replaces 2 copies). */
template <class ExecBatch, class ExecSingle>
inline void run_x_bw_chunked(PwPlan &p, int32_t nrays, int32_t pitch,
                             fftw_complex *sb, ExecBatch &&exec_batch,
                             ExecSingle &&exec_single) {
  if (nrays <= 0) return;
  const int32_t nx = p.nx;
  double *sb_d = reinterpret_cast<double *>(sb);
  parallel_range(nrays, 32, p.nthreads, [&](int tid, int64_t r_lo, int64_t r_hi) {
    fftw_complex *xa = p.thr[tid].x_a.data();
    fftw_complex *xb = p.thr[tid].x_b.data();
    int64_t r0 = r_lo;
    for (; r0 + kPwXChunk <= r_hi; r0 += kPwXChunk) {
      exec_batch(r0, xa, xb);
      cp2k::mlir::simd::scatter_x_rays_cd<kPwXChunk>(
          reinterpret_cast<const double *>(xb), nx, pitch, r0, sb_d);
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

/* Unified templated 4-plane paired YZ forward FFT (replaces 3x105-LOC copies). */
template <class Pack4, class Pack1>
inline void run_pair_yz_fw(PwPlan &p, Pack4 &&pack4, Pack1 &&pack1) {
  const int32_t nx_loc = p.nx_loc, ny = p.ny, nz = p.nz;
  if (nx_loc <= 0) return;
  if (!p.c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = static_cast<int64_t>(nz) * p.ny_pad_c;
  const int32_t ny_pad = p.ny_pad_c;

  parallel_range(nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
    auto &ws = p.thr[tid];
    double *pl = ws.c_pl.as_double();
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      const int32_t bx = (x0 + 4 <= x_hi) ? 4 : static_cast<int32_t>(x_hi - x0);
#if defined(__AVX512F__)
      if (bx == 4) {
        double *dsts[4];
        for (int k = 0; k < 4; ++k) dsts[k] = pl + 2LL * k * plane_c;
        for (int32_t iz = 0; iz < nz; ++iz) {
          const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
          int32_t iy = 0;
          for (; iy + 4 <= ny; iy += 4) {
            __m512d r[4];
            for (int m = 0; m < 4; ++m)
              r[m] = pack4(zoff + static_cast<int64_t>(iy + m) * nx_loc);
            cp2k::mlir::simd::transpose_4x4_store_cd(
                r[0], r[1], r[2], r[3], dsts,
                2LL * (static_cast<int64_t>(iz) * ny_pad + iy));
          }
          for (; iy < ny; ++iy) {
            const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
            for (int k = 0; k < 4; ++k)
              pack1(roff + k, dsts[k] + 2LL * (static_cast<int64_t>(iz) * ny_pad + iy));
          }
        }
      } else
#endif
      {
        for (int32_t iz = 0; iz < nz; ++iz) {
          const int64_t zoff = static_cast<int64_t>(iz) * ny * nx_loc + x0;
          for (int32_t iy = 0; iy < ny; ++iy) {
            const int64_t roff = zoff + static_cast<int64_t>(iy) * nx_loc;
            for (int32_t k = 0; k < bx; ++k)
              pack1(roff + k, pl + 2LL * (static_cast<int64_t>(k) * plane_c +
                                          static_cast<int64_t>(iz) * ny_pad + iy));
          }
        }
      }
      for (int32_t k = 0; k < bx; ++k) {
        fftw_execute_dft(p.p_c2c_z_fw.get(), ws.c_pl.data() + k * plane_c,
                         ws.c_tmp.data());
        fftw_execute_dft(p.p_c2c_y_fw.get(), ws.c_tmp.data(), ws.c_out.data());
        transfer_plane_rr<true>(p, static_cast<int32_t>(x0 + k), ws.c_out.data(),
                                false);
      }
    }
  });
}

template <class ExtractStrip>
inline void run_r3d_yz_fw(PwPlan &p, ExtractStrip &&extract_strip) {
  if (p.nx_loc <= 0) return;
  if (!p.r2c_plans_ready) ensure_r2c_plans(p);
  const int64_t plane_sz = static_cast<int64_t>(p.nz) * p.ny_pad_r;

  parallel_range(p.nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
    auto &ws = p.thr[tid];
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 8) {
      const int32_t bx = (x0 + 8 <= x_hi) ? 8 : static_cast<int32_t>(x_hi - x0);
      extract_strip(static_cast<int32_t>(x0), bx, ws.r_pl.data());
      for (int32_t b = 0; b < bx; ++b) {
        fftw_execute_dft_r2c(p.p_r2c_z.get(), ws.r_pl.data() + b * plane_sz,
                             ws.c_tmp.data());
        fftw_execute_dft(p.p_c2c_y_half_fw.get(), ws.c_tmp.data(), ws.c_out.data());
        if (p.is_half) {
          transfer_plane_rr<true>(p, static_cast<int32_t>(x0 + b),
                                  ws.c_out.data(), true);
        } else {
          const double *src = ws.c_out.as_double();
          for (int32_t ip = 0; ip < p.np; ++ip) {
            const int32_t nr = p.nray_full[ip];
            if (nr <= 0) continue;
            const int32_t pr = p.pitch_full[ip];
            const int32_t *rmap = p.full_r2c_src.data() + p.full_lin_off[ip];
            double *dst = reinterpret_cast<double *>(
                p.rr_buf.data() + p.fw_sd_full[ip] + (x0 + b) * pr);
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

inline void scatter_c1d_to_rays(const PwPlan &p, const double *pw_c1d,
                                double *dst) {
  const int32_t nx = p.nx, ngpts = p.ngpts;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0) return;
  const int64_t n_pts = static_cast<int64_t>(nx) * nr;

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
          if (g + 24 < g1) __builtin_prefetch(dst + 2LL * sneg[g + 24], 1, 3);
          const int32_t d = sneg[g];
          dst[2LL * d + 0] = pw_c1d[2LL * g + 0];
          dst[2LL * d + 1] = -pw_c1d[2LL * g + 1];
        }
      });
      for (size_t k = 0; k < p.hs_nyq_pair_a.size(); ++k) {
        const int32_t a = p.hs_nyq_pair_a[k], b = p.hs_nyq_pair_b[k];
        const double sr = 0.5 * (dst[2LL * a] + dst[2LL * b]);
        const double si = 0.5 * (dst[2LL * a + 1] - dst[2LL * b + 1]);
        dst[2LL * a] = sr; dst[2LL * a + 1] = si;
        dst[2LL * b] = sr; dst[2LL * b + 1] = -si;
      }
      for (int32_t k = 0; k < p.hs_n_self_conj; ++k)
        dst[2LL * p.hs_self_conj_dst[k] + 1] = 0.0;
    } else {
      const int32_t *spos = p.fs_sym_pos.data();
      const int32_t *sneg = p.fs_sym_neg.data();
      if (p.fs_sym_all_present) {
        parallel_range(n_pts, 4096, p.nthreads, [&](int, int64_t k0, int64_t k1) {
          for (int64_t k = k0; k < k1; ++k) {
            if (k + 16 < k1) {
              __builtin_prefetch(pw_c1d + 2LL * spos[k + 16], 0, 3);
              __builtin_prefetch(pw_c1d + 2LL * sneg[k + 16], 0, 3);
            }
            const int32_t gp = spos[k], gn = sneg[k];
            dst[2LL * k + 0] = 0.5 * (pw_c1d[2LL * gp + 0] + pw_c1d[2LL * gn + 0]);
            dst[2LL * k + 1] = 0.5 * (pw_c1d[2LL * gp + 1] - pw_c1d[2LL * gn + 1]);
          }
        });
      } else {
        parallel_range(n_pts, 4096, p.nthreads, [&](int, int64_t k0, int64_t k1) {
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

inline void exec_x_bw_r3d(PwPlan &p, fftw_complex *src_rays) {
  const int32_t nx = p.nx;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0) return;
  const int32_t pr = p.is_half ? p.pitch_half[p.my_pos] : p.pitch_full[p.my_pos];
  const bool use_chunk = p.is_half ? (p.use_chunk_x_half || !p.p_x_str_bw_half)
                                   : (p.use_chunk_x_full || !p.p_x_str_bw_full);
  if (use_chunk) {
    run_x_bw_chunked(
        p, nr, pr, p.sb_buf.data(),
        [&](int64_t r0, fftw_complex *, fftw_complex *xb) {
          fftw_execute_dft(p.p_x_bw_b8.get(), src_rays + r0 * nx, xb);
        },
        [&](int64_t r0, fftw_complex *, fftw_complex *xb) {
          fftw_execute_dft(p.p_x_bw_b1.get(), src_rays + r0 * nx, xb);
        });
  } else {
    fftw_execute_dft((p.is_half ? p.p_x_str_bw_half : p.p_x_str_bw_full).get(),
                     src_rays, p.sb_buf.data());
    zero_sb_pad(p.sb_buf.data(), nx, nr, pr);
  }
}

template <class ScatterStrip>
inline void run_r3d_yz_bw(PwPlan &p, ScatterStrip &&scatter_strip) {
  if (p.nx_loc <= 0) return;
  if (!p.r2c_plans_ready) ensure_r2c_plans(p);
  const int64_t plane_sz = static_cast<int64_t>(p.nz) * p.ny_pad_r;
  const int64_t half_plane_pts = static_cast<int64_t>(p.ny) * p.nz_h;

  parallel_range(p.nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
    auto &ws = p.thr[tid];
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 8) {
      const int32_t bx = (x0 + 8 <= x_hi) ? 8 : static_cast<int32_t>(x_hi - x0);
      for (int32_t b = 0; b < bx; ++b) {
        if (p.is_half) {
          transfer_plane_rr<false>(p, static_cast<int32_t>(x0 + b),
                                   ws.c_out.data(), true);
        } else {
          double *dst = ws.c_out.as_double();
          std::memset(dst, 0,
                      static_cast<size_t>(half_plane_pts) * 2 * sizeof(double));
          for (int32_t ip = 0; ip < p.np; ++ip) {
            const int32_t nr = p.nray_full[ip];
            if (nr <= 0) continue;
            const int32_t pr = p.pitch_full[ip], off = p.full_lin_off[ip];
            const int32_t *dmap = p.full_c2r_dst.data() + off;
            const int32_t *cmap = p.full_c2r_conj.data() + off;
            const int32_t *mmap = p.full_c2r_mir.data() + off;
            const double *src = reinterpret_cast<const double *>(
                p.rr_buf.data() + p.bw_rd_full[ip] + (x0 + b) * pr);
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
        fftw_execute_dft(p.p_c2c_y_half_bw.get(), ws.c_out.data(), ws.c_tmp.data());
        fftw_execute_dft_c2r(p.p_c2r_z.get(), ws.c_tmp.data(),
                             ws.r_pl.data() + b * plane_sz);
      }
      scatter_strip(static_cast<int32_t>(x0), bx, ws.r_pl.data());
    }
  });
}

#endif /* __FFTW3 */

} // namespace

extern "C" {

/* ============================================================================
 * 1. Runtime Control
 * ============================================================================ */
int32_t cp2k_mlir_pw_is_enabled(void) {
#if defined(__FFTW3)
  return cp2k::mlir::parse_env_int("CP2K_MLIR_PW", 1) != 0 ? 1 : 0;
#else
  return 0;
#endif
}

int32_t cp2k_mlir_pw_half_is_enabled(void) {
  return cp2k::mlir::parse_env_int("CP2K_MLIR_PW_HALF", 1) != 0 ? 1 : 0;
}

int32_t cp2k_mlir_pw_ray_xc_is_enabled(void) {
  return cp2k::mlir::parse_env_int("CP2K_MLIR_PW_RAY_XC", 1) != 0 ? 1 : 0;
}

int32_t cp2k_mlir_pw_rspw_is_enabled(void) {
  return cp2k::mlir::parse_env_int("CP2K_MLIR_PW_RSPW", 1) != 0 ? 1 : 0;
}

#if defined(__FFTW3)

void cp2k_mlir_pw_finalize(void) {
#ifdef _OPENMP
#pragma omp critical(cp2k_mlir_pw_plan_lock)
#endif
  {
    for (auto &p : g_plans) p = PwPlan{};
    g_lru_clock = 0;
  }
}

int32_t cp2k_mlir_pw_plan_ensure(
    int32_t grid_id, int32_t nx, int32_t ny, int32_t nz, int32_t nx_loc,
    int32_t np, int32_t my_pos, int32_t max_nray, const int32_t *yzp,
    const int32_t *nyzray, const int32_t *x_start, const int32_t *x_cnt,
    int32_t grid_span, int32_t spherical, int32_t ngpts, const int32_t *g_hat,
    int32_t plan_style, int32_t want_half, int32_t *out_is_half) {
  if (out_is_half) *out_is_half = 0;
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
  int cur_nth = 1;
#ifdef _OPENMP
  cur_nth = std::max(1, omp_get_max_threads());
#endif
  int32_t slot = -1;

#ifdef _OPENMP
#pragma omp critical(cp2k_mlir_pw_plan_lock)
#endif
  {
    for (int i = 0; i < kPwMaxPlans; ++i) {
      PwPlan &p = g_plans[i];
      if (p.in_use && p.grid_id == grid_id && p.nx == nx && p.ny == ny &&
          p.nz == nz && p.nx_loc == nx_loc && p.np == np &&
          p.my_pos == my_pos && p.ngpts == ngpts && p.grid_span == grid_span &&
          p.spherical == spherical && p.plan_style == plan_style &&
          p.want_half == want_half && p.nrays_self_full == nrays_self_full &&
          p.plan_nth == cur_nth && p.layout_hash == lhash) {
        p.lru_tick = ++g_lru_clock;
        if (out_is_half) *out_is_half = p.is_half;
        slot = i;
        break;
      }
    }

    if (slot < 0) {
      uint64_t best_tick = UINT64_MAX;
      for (int i = 0; i < kPwMaxPlans; ++i) {
        if (!g_plans[i].in_use) { slot = i; break; }
        if (g_plans[i].lru_tick < best_tick) {
          best_tick = g_plans[i].lru_tick;
          slot = i;
        }
      }
      g_plans[slot] = PwPlan{};
      PwPlan &p = g_plans[slot];
      p.in_use = true;
      p.lru_tick = ++g_lru_clock;
      p.grid_id = grid_id;
      p.nx = nx; p.ny = ny; p.nz = nz; p.nx_loc = nx_loc;
      p.np = np; p.my_pos = my_pos;
      p.grid_span = grid_span; p.spherical = spherical;
      p.ngpts = ngpts; p.plan_style = plan_style; p.want_half = want_half;
      p.nrays_self_full = nrays_self_full;
      p.plan_nth = cur_nth;
      p.nthreads = cur_nth;
      p.layout_hash = lhash;

      const int32_t nz_h = nz / 2 + 1;
      p.nz_h = nz_h;
      p.ny_pad_r = (ny % 16 == 0) ? (ny + 8) : ny;
      p.ny_pad_c = (ny % 8 == 0) ? (ny + 4) : ny;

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
          const int32_t iy0 = yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 0] - 1;
          const int32_t iz0 = yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 1] - 1;
          yz_owner[static_cast<int64_t>(iz0) * ny + iy0] = ip;
          if (iz0 < nz_h) ++nh;
        }
        p.nray_half[ip] = nh;
        p.pitch_half[ip] = pw_ray_pitch(nh);
        p.half_lin_off[ip + 1] = p.half_lin_off[ip] + nh;
      }
      p.full_lin_off[np] = static_cast<int32_t>(tot_full_rays);
      p.is_full_plane = (tot_full_rays == nyz) ? 1 : 0;
      p.nrays_self_half = p.nray_half[my_pos];

      int32_t conj_ok = (want_half && (grid_span == kPwGridHalfspace ||
                                       grid_span == kPwGridFullspace)) ? 1 : 0;
      for (int32_t ip = 0; ip < np && conj_ok; ++ip) {
        for (int32_t ir = 0; ir < nyzray[ip]; ++ir) {
          const int32_t iy0 = yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 0] - 1;
          const int32_t iz0 = yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 1] - 1;
          const int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
          const int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
          if (yz_owner[static_cast<int64_t>(izc) * ny + iyc] != ip) {
            conj_ok = 0;
            break;
          }
        }
      }
      p.is_half = conj_ok;

      const size_t nf = static_cast<size_t>(std::max<int64_t>(tot_full_rays, 1));
      const size_t nh_tot = static_cast<size_t>(std::max<int32_t>(p.half_lin_off[np], 1));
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
          const int32_t iy0 = yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 0] - 1;
          const int32_t iz0 = yzp[2LL * (static_cast<int64_t>(ip) * max_nray + ir) + 1] - 1;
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

      p.fw_sc_full.assign(np, 0); p.fw_sd_full.assign(np, 0);
      p.fw_rc_full.assign(np, 0); p.fw_rd_full.assign(np, 0);
      p.bw_sc_full.assign(np, 0); p.bw_sd_full.assign(np, 0);
      p.bw_rc_full.assign(np, 0); p.bw_rd_full.assign(np, 0);
      p.fw_sc_half.assign(np, 0); p.fw_sd_half.assign(np, 0);
      p.fw_rc_half.assign(np, 0); p.fw_rd_half.assign(np, 0);
      p.bw_sc_half.assign(np, 0); p.bw_sd_half.assign(np, 0);
      p.bw_rc_half.assign(np, 0); p.bw_rd_half.assign(np, 0);

      int64_t sd_f = 0, sd_h = 0;
      const int32_t pf_self = p.pitch_full[my_pos];
      const int32_t ph_self = p.pitch_half[my_pos];
      constexpr int64_t kMaxI32 = INT32_MAX;
      bool mpi_overflow = false;
      for (int32_t ip = 0; ip < np; ++ip) {
        const int64_t c_sf = static_cast<int64_t>(p.pitch_full[ip]) * nx_loc;
        const int64_t c_rf = static_cast<int64_t>(pf_self) * x_cnt[ip];
        const int64_t d_rf = static_cast<int64_t>(pf_self) * x_start[ip];
        const int64_t c_sh = static_cast<int64_t>(p.pitch_half[ip]) * nx_loc;
        const int64_t c_rh = static_cast<int64_t>(ph_self) * x_cnt[ip];
        const int64_t d_rh = static_cast<int64_t>(ph_self) * x_start[ip];
        if (c_sf > kMaxI32 || sd_f > kMaxI32 || c_rf > kMaxI32 || d_rf > kMaxI32 ||
            c_sh > kMaxI32 || sd_h > kMaxI32 || c_rh > kMaxI32 || d_rh > kMaxI32) {
          mpi_overflow = true;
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

      if (mpi_overflow) {
        g_plans[slot] = PwPlan{};
        slot = -1;
      } else {
        /* Build G-space <-> ray-space gather/scatter maps on self rank */
        if (ngpts > 0 && g_hat != nullptr) {
          if (p.is_half) {
            p.gmap_half_gather.resize(ngpts);
            if (grid_span == kPwGridHalfspace) {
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
                  if (g_hat[3LL * g + 2] != -(nz / 2)) continue;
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
              p.fs_sym_pos.assign(static_cast<size_t>(std::max<int64_t>(n_half_pts, 1)), -1);
              p.fs_sym_neg.assign(static_cast<size_t>(std::max<int64_t>(n_half_pts, 1)), -1);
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
            if (grid_span == kPwGridHalfspace) p.gmap_full_neg.resize(ngpts);
            for (int32_t g = 0; g < ngpts; ++g) {
              const int32_t l = g_hat[3LL * g + 0], m = g_hat[3LL * g + 1],
                            n = g_hat[3LL * g + 2];
              const int32_t lx0 = (l >= 0) ? l : (l + nx);
              const int32_t iy0 = (m >= 0) ? m : (m + ny);
              const int32_t iz0 = (n >= 0) ? n : (n + nz);
              p.gmap_full_pos[g] = self_yz_to_full[iz0 * ny + iy0] * nx + lx0;
              if (!p.gmap_full_neg.empty()) {
                const int32_t lxc = (lx0 == 0) ? 0 : (nx - lx0);
                const int32_t iyc = (iy0 == 0) ? 0 : (ny - iy0);
                const int32_t izc = (iz0 == 0) ? 0 : (nz - iz0);
                p.gmap_full_neg[g] = self_yz_to_full[izc * ny + iyc] * nx + lxc;
              }
            }
          }
        }

        build_tile_offsets(np, nyz, p.nray_full, p.full_lin, p.full_lin_off,
                           p.full_tile_off, p.full_ntiles);
        build_tile_offsets(np, static_cast<int64_t>(ny) * nz_h, p.nray_half,
                           p.half_lin, p.half_lin_off, p.half_tile_off,
                           p.half_ntiles);

        p.rr_buf.allocate(static_cast<size_t>(std::max<int64_t>(sd_f, 1)), true);
        p.sb_buf.allocate(
            static_cast<size_t>(std::max<int64_t>(static_cast<int64_t>(pf_self) * nx, 1)),
            true);
        const int64_t gh_len = std::max<int64_t>(
            1, static_cast<int64_t>(nx) *
                   (p.is_half ? p.nrays_self_half : p.nrays_self_full));
        p.gin_half.allocate(static_cast<size_t>(gh_len));

        p.thr.resize(static_cast<size_t>(cur_nth));
        const size_t x_wrk_sz = static_cast<size_t>(kPwXChunk) * nx;
        for (auto &w : p.thr) {
          w.x_a.allocate(x_wrk_sz);
          w.x_b.allocate(x_wrk_sz);
        }

        p.use_chunk_x_full =
            (static_cast<int64_t>(pf_self) * nx * 16LL > kPwXChunkThresholdBytes ||
             cur_nth > 1) ? 1 : 0;
        p.use_chunk_x_half =
            (static_cast<int64_t>(ph_self) * nx * 16LL > kPwXChunkThresholdBytes ||
             cur_nth > 1) ? 1 : 0;

        FftwSingleThreadGuard guard(cur_nth);
        const unsigned flag = cp2k_fftw_flag(plan_style);
        int n_x[1] = {nx};
        p.p_x_fw_b8.reset(fftw_plan_many_dft(
            1, n_x, kPwXChunk, p.thr[0].x_a.data(), nullptr, 1, nx,
            p.thr[0].x_b.data(), nullptr, 1, nx, FFTW_FORWARD, flag));
        p.p_x_fw_b1.reset(fftw_plan_many_dft(
            1, n_x, 1, p.thr[0].x_a.data(), nullptr, 1, nx, p.thr[0].x_b.data(),
            nullptr, 1, nx, FFTW_FORWARD, flag));
        p.p_x_bw_b8.reset(fftw_plan_many_dft(
            1, n_x, kPwXChunk, p.thr[0].x_a.data(), nullptr, 1, nx,
            p.thr[0].x_b.data(), nullptr, 1, nx, FFTW_BACKWARD, flag));
        p.p_x_bw_b1.reset(fftw_plan_many_dft(
            1, n_x, 1, p.thr[0].x_a.data(), nullptr, 1, nx, p.thr[0].x_b.data(),
            nullptr, 1, nx, FFTW_BACKWARD, flag));

        if (p.is_half && !p.use_chunk_x_half && p.nrays_self_half > 0) {
          p.p_x_str_fw_half.reset(fftw_plan_many_dft(
              1, n_x, p.nrays_self_half, p.sb_buf.data(), nullptr, ph_self, 1,
              p.gin_half.data(), nullptr, 1, nx, FFTW_FORWARD, flag));
          p.p_x_str_bw_half.reset(fftw_plan_many_dft(
              1, n_x, p.nrays_self_half, p.gin_half.data(), nullptr, 1, nx,
              p.sb_buf.data(), nullptr, ph_self, 1, FFTW_BACKWARD, flag));
        }
        if (!p.is_half && !p.use_chunk_x_full && p.nrays_self_full > 0) {
          p.p_x_str_fw_full.reset(fftw_plan_many_dft(
              1, n_x, p.nrays_self_full, p.sb_buf.data(), nullptr, pf_self, 1,
              p.gin_half.data(), nullptr, 1, nx, FFTW_FORWARD, flag));
          p.p_x_str_bw_full.reset(fftw_plan_many_dft(
              1, n_x, p.nrays_self_full, p.gin_half.data(), nullptr, 1, nx,
              p.sb_buf.data(), nullptr, pf_self, 1, FFTW_BACKWARD, flag));
        }

        if (out_is_half) *out_is_half = p.is_half;
      }
    }
  }
  return slot;
}

void cp2k_mlir_pw_get_mpi_bufs(
    int32_t handle, int32_t use_half, void **rr_buf, int64_t *rr_len,
    void **sb_buf, int64_t *sb_len, int32_t *fw_scount, int32_t *fw_sdispl,
    int32_t *fw_rcount, int32_t *fw_rdispl, int32_t *bw_scount,
    int32_t *bw_sdispl, int32_t *bw_rcount, int32_t *bw_rdispl) {
  PwPlan &p = g_plans[handle];
  *rr_buf = p.rr_buf.data();
  *rr_len = static_cast<int64_t>(p.rr_buf.size());
  *sb_buf = p.sb_buf.data();
  *sb_len = static_cast<int64_t>(p.sb_buf.size());
  const size_t sz = static_cast<size_t>(p.np) * sizeof(int32_t);
  const bool half = (use_half && p.is_half);
  std::memcpy(fw_scount, (half ? p.fw_sc_half : p.fw_sc_full).data(), sz);
  std::memcpy(fw_sdispl, (half ? p.fw_sd_half : p.fw_sd_full).data(), sz);
  std::memcpy(fw_rcount, (half ? p.fw_rc_half : p.fw_rc_full).data(), sz);
  std::memcpy(fw_rdispl, (half ? p.fw_rd_half : p.fw_rd_full).data(), sz);
  std::memcpy(bw_scount, (half ? p.bw_sc_half : p.bw_sc_full).data(), sz);
  std::memcpy(bw_sdispl, (half ? p.bw_sd_half : p.bw_sd_full).data(), sz);
  std::memcpy(bw_rcount, (half ? p.bw_rc_half : p.bw_rc_full).data(), sz);
  std::memcpy(bw_rdispl, (half ? p.bw_rd_half : p.bw_rd_full).data(), sz);
}

/* ============================================================================
 * 2. Distributed Real (r3d <-> c1d) 3D FFT Stages
 * ============================================================================ */
void cp2k_mlir_pw_r3d_yz_fw_pack(int32_t handle, const double *r3d) {
  PwPlan &p = g_plans[handle];
  run_r3d_yz_fw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    cp2k::mlir::simd::extract_r3d_strip(r3d, p.nx_loc, p.ny, p.nz, x0, bx,
                                        p.ny_pad_r, r_pl);
  });
}

void cp2k_mlir_pw_r3d_x_fw_gather(int32_t handle, double scale, double *pw_c1d) {
  PwPlan &p = g_plans[handle];
  const int32_t nx = p.nx, ngpts = p.ngpts;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  const int32_t pr = p.is_half ? p.pitch_half[p.my_pos] : p.pitch_full[p.my_pos];
  const bool use_chunk = p.is_half ? (p.use_chunk_x_half || !p.p_x_str_fw_half)
                                   : (p.use_chunk_x_full || !p.p_x_str_fw_full);
  if (nr > 0) {
    if (use_chunk) {
      run_x_fw_chunked(
          p, nr, pr, p.sb_buf.data(),
          [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
            fftw_execute_dft(p.p_x_fw_b8.get(), xa, p.gin_half.data() + r0 * nx);
          },
          [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
            fftw_execute_dft(p.p_x_fw_b1.get(), xa, p.gin_half.data() + r0 * nx);
          });
    } else {
      fftw_execute_dft(
          (p.is_half ? p.p_x_str_fw_half : p.p_x_str_fw_full).get(),
          p.sb_buf.data(), p.gin_half.data());
    }
  }
  if (ngpts <= 0) return;
  const double *src = p.gin_half.as_double();
  if (p.is_half) {
    if (p.gmap_half_gather.empty()) return;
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
    if (p.gmap_full_pos.empty()) return;
    const int32_t *gmap = p.gmap_full_pos.data();
    parallel_range(ngpts, 4096, p.nthreads, [&](int, int64_t g0, int64_t g1) {
      for (int64_t g = g0; g < g1; ++g) {
        if (g + 16 < g1) __builtin_prefetch(src + 2LL * gmap[g + 16], 0, 3);
        const int32_t idx = gmap[g];
        pw_c1d[2LL * g + 0] = scale * src[2LL * idx + 0];
        pw_c1d[2LL * g + 1] = scale * src[2LL * idx + 1];
      }
    });
  }
}

void cp2k_mlir_pw_r3d_scatter_x_bw(int32_t handle, const double *pw_c1d) {
  PwPlan &p = g_plans[handle];
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0) return;
  scatter_c1d_to_rays(p, pw_c1d, p.gin_half.as_double());
  exec_x_bw_r3d(p, p.gin_half.data());
}

void cp2k_mlir_pw_r3d_yz_bw_unpack(int32_t handle, double *r3d) {
  PwPlan &p = g_plans[handle];
  run_r3d_yz_bw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    cp2k::mlir::simd::scatter_r3d_strip(r_pl, p.nx_loc, p.ny, p.nz, x0, bx,
                                        p.ny_pad_r, r3d);
  });
}

/* ============================================================================
 * 3. Distributed Complex (c3d <-> c1d) 3D FFT Stages
 * ============================================================================ */
void cp2k_mlir_pw_c3d_yz_fw_pack(int32_t handle, const double *c3d) {
  PwPlan &p = g_plans[handle];
  if (p.nx_loc <= 0) return;
  if (!p.c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = static_cast<int64_t>(p.nz) * p.ny_pad_c;

  parallel_range(p.nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
    auto &ws = p.thr[tid];
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      const int32_t bx = (x0 + 4 <= x_hi) ? 4 : static_cast<int32_t>(x_hi - x0);
      cp2k::mlir::simd::extract_c3d_strip(c3d, p.nx_loc, p.ny, p.nz,
                                          static_cast<int32_t>(x0), bx,
                                          p.ny_pad_c, ws.c_pl.as_double());
      for (int32_t b = 0; b < bx; ++b) {
        fftw_execute_dft(p.p_c2c_z_fw.get(), ws.c_pl.data() + b * plane_c,
                         ws.c_tmp.data());
        fftw_execute_dft(p.p_c2c_y_fw.get(), ws.c_tmp.data(), ws.c_out.data());
        transfer_plane_rr<true>(p, static_cast<int32_t>(x0 + b),
                                ws.c_out.data(), false);
      }
    }
  });
}

void cp2k_mlir_pw_c3d_x_fw(int32_t handle, double *gin) {
  PwPlan &p = g_plans[handle];
  const int32_t nr = p.nrays_self_full, pr = p.pitch_full[p.my_pos], nx = p.nx;
  if (nr <= 0) return;
  auto *g_c = reinterpret_cast<fftw_complex *>(gin);
  if (p.use_chunk_x_full || !p.p_x_str_fw_full) {
    run_x_fw_chunked(
        p, nr, pr, p.sb_buf.data(),
        [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
          fftw_execute_dft(p.p_x_fw_b8.get(), xa, g_c + r0 * nx);
        },
        [&](int64_t r0, fftw_complex *xa, fftw_complex *) {
          fftw_execute_dft(p.p_x_fw_b1.get(), xa, g_c + r0 * nx);
        });
  } else {
    fftw_execute_dft(p.p_x_str_fw_full.get(), p.sb_buf.data(), g_c);
  }
}

void cp2k_mlir_pw_c3d_x_bw(int32_t handle, const double *gin) {
  PwPlan &p = g_plans[handle];
  const int32_t nr = p.nrays_self_full, pr = p.pitch_full[p.my_pos], nx = p.nx;
  if (nr <= 0) return;
  auto *g_c = const_cast<fftw_complex *>(reinterpret_cast<const fftw_complex *>(gin));
  if (p.use_chunk_x_full || !p.p_x_str_bw_full) {
    run_x_bw_chunked(
        p, nr, pr, p.sb_buf.data(),
        [&](int64_t r0, fftw_complex *, fftw_complex *xb) {
          fftw_execute_dft(p.p_x_bw_b8.get(), g_c + r0 * nx, xb);
        },
        [&](int64_t r0, fftw_complex *, fftw_complex *xb) {
          fftw_execute_dft(p.p_x_bw_b1.get(), g_c + r0 * nx, xb);
        });
  } else {
    fftw_execute_dft(p.p_x_str_bw_full.get(), g_c, p.sb_buf.data());
    zero_sb_pad(p.sb_buf.data(), nx, nr, pr);
  }
}

void cp2k_mlir_pw_c3d_yz_bw_unpack(int32_t handle, double *c3d) {
  PwPlan &p = g_plans[handle];
  if (p.nx_loc <= 0) return;
  if (!p.c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = static_cast<int64_t>(p.nz) * p.ny_pad_c;

  parallel_range(p.nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
    auto &ws = p.thr[tid];
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      const int32_t bx = (x0 + 4 <= x_hi) ? 4 : static_cast<int32_t>(x_hi - x0);
      for (int32_t b = 0; b < bx; ++b) {
        transfer_plane_rr<false>(p, static_cast<int32_t>(x0 + b),
                                 ws.c_out.data(), false);
        fftw_execute_dft(p.p_c2c_y_bw.get(), ws.c_out.data(), ws.c_tmp.data());
        fftw_execute_dft(p.p_c2c_z_bw.get(), ws.c_tmp.data(),
                         ws.c_pl.data() + b * plane_c);
      }
      cp2k::mlir::simd::scatter_c3d_strip(ws.c_pl.as_double(), p.nx_loc, p.ny,
                                          p.nz, static_cast<int32_t>(x0), bx,
                                          p.ny_pad_c, c3d);
    }
  });
}

/* ============================================================================
 * 4. Fused Ray-Space Spin-Paired XC Gradient & Divergence
 * ============================================================================ */
void cp2k_mlir_pw_pair_yz_fw_pack(int32_t handle, const double *a,
                                  const double *b, double sa, double sb) {
#if defined(__AVX512F__)
  const __m256d vsa = _mm256_set1_pd(sa), vsb = _mm256_set1_pd(sb);
  auto pack4 = [&](int64_t roff) noexcept {
    return cp2k::mlir::simd::pack_pair4_vals_to_zmm(
        _mm256_mul_pd(_mm256_loadu_pd(a + roff), vsa),
        _mm256_mul_pd(_mm256_loadu_pd(b + roff), vsb));
  };
#else
  auto pack4 = [&](int64_t) noexcept { return 0; };
#endif
  run_pair_yz_fw(g_plans[handle], pack4, [&](int64_t idx, double *dst) noexcept {
    dst[0] = sa * a[idx];
    dst[1] = sb * b[idx];
  });
}

void cp2k_mlir_pw_pair_scaled_yz_fw_pack(int32_t handle, const double *a,
                                         const double *b, const double *scale_a,
                                         const double *scale_b, double sa,
                                         double sb) {
#if defined(__AVX512F__)
  const __m256d vsa = _mm256_set1_pd(sa), vsb = _mm256_set1_pd(sb);
  auto pack4 = [&](int64_t roff) noexcept {
    const __m256d va = _mm256_mul_pd(
        vsa, _mm256_mul_pd(_mm256_loadu_pd(scale_a + roff), _mm256_loadu_pd(a + roff)));
    const __m256d vb = _mm256_mul_pd(
        vsb, _mm256_mul_pd(_mm256_loadu_pd(scale_b + roff), _mm256_loadu_pd(b + roff)));
    return cp2k::mlir::simd::pack_pair4_vals_to_zmm(va, vb);
  };
#else
  auto pack4 = [&](int64_t) noexcept { return 0; };
#endif
  run_pair_yz_fw(g_plans[handle], pack4, [&](int64_t idx, double *dst) noexcept {
    dst[0] = sa * (scale_a[idx] * a[idx]);
    dst[1] = sb * (scale_b[idx] * b[idx]);
  });
}

void cp2k_mlir_pw_xc_div_post_yz_fw_pack(
    int32_t handle, int32_t is_first, int32_t has_tot, double drho_cutoff,
    double *da, const double *na, double *db, const double *nb, double *dt,
    const double *nt, const double *dra, const double *drb) {
#if defined(__AVX512F__)
  const __m256d vcut = _mm256_set1_pd(drho_cutoff);
  const __m256d vsign = _mm256_set1_pd(-0.0);
  auto pack4 = [&](int64_t roff) noexcept {
    __m256d vfa = _mm256_loadu_pd(da + roff);
    __m256d vfb = _mm256_loadu_pd(db + roff);
    if (is_first) {
      vfa = _mm256_div_pd(_mm256_xor_pd(vfa, vsign),
                          _mm256_max_pd(_mm256_loadu_pd(na + roff), vcut));
      vfb = _mm256_div_pd(_mm256_xor_pd(vfb, vsign),
                          _mm256_max_pd(_mm256_loadu_pd(nb + roff), vcut));
      _mm256_storeu_pd(da + roff, vfa);
      _mm256_storeu_pd(db + roff, vfb);
    }
    const __m256d vva = _mm256_loadu_pd(dra + roff);
    const __m256d vvb = _mm256_loadu_pd(drb + roff);
    __m256d vre = _mm256_mul_pd(vfa, vva);
    __m256d vim = _mm256_mul_pd(vfb, vvb);
    if (has_tot) {
      __m256d vft = _mm256_loadu_pd(dt + roff);
      if (is_first) {
        vft = _mm256_div_pd(_mm256_xor_pd(vft, vsign),
                            _mm256_max_pd(_mm256_loadu_pd(nt + roff), vcut));
        _mm256_storeu_pd(dt + roff, vft);
      }
      const __m256d vtt = _mm256_mul_pd(vft, _mm256_add_pd(vva, vvb));
      vre = _mm256_add_pd(vre, vtt);
      vim = _mm256_add_pd(vim, vtt);
    }
    return cp2k::mlir::simd::pack_pair4_vals_to_zmm(vre, vim);
  };
#else
  auto pack4 = [&](int64_t) noexcept { return 0; };
#endif
  run_pair_yz_fw(g_plans[handle], pack4, [&](int64_t idx, double *dst) noexcept {
    double fa = da[idx], fb = db[idx];
    if (is_first) {
      fa = -fa / ((na[idx] > drho_cutoff) ? na[idx] : drho_cutoff);
      fb = -fb / ((nb[idx] > drho_cutoff) ? nb[idx] : drho_cutoff);
      da[idx] = fa;
      db[idx] = fb;
    }
    const double va = dra[idx], vb = drb[idx];
    double re = fa * va, im = fb * vb;
    if (has_tot) {
      double ft = dt[idx];
      if (is_first) {
        ft = -ft / ((nt[idx] > drho_cutoff) ? nt[idx] : drho_cutoff);
        dt[idx] = ft;
      }
      const double tt = ft * (va + vb);
      re += tt;
      im += tt;
    }
    dst[0] = re;
    dst[1] = im;
  });
}

void cp2k_mlir_pw_ray_x_fw_store(int32_t handle, double scale) {
  PwPlan &p = g_plans[handle];
  const int32_t nx = p.nx, nr = p.nrays_self_full, pr = p.pitch_full[p.my_pos];
  if (nr <= 0) return;
  p.z_rays.ensure(static_cast<size_t>(nx) * nr);
  run_x_fw_chunked(
      p, nr, pr, p.sb_buf.data(),
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.p_x_fw_b8.get(), xa, xb);
        call_mlir_scale_complex(kPwXChunk * nx, reinterpret_cast<const double *>(xb),
                                scale, p.z_rays.as_double() + 2LL * r0 * nx);
      },
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.p_x_fw_b1.get(), xa, xb);
        call_mlir_scale_complex(nx, reinterpret_cast<const double *>(xb), scale,
                                p.z_rays.as_double() + 2LL * r0 * nx);
      });
}

void cp2k_mlir_pw_ray_derive_x_bw(int32_t handle, int32_t dir0, double b_dir,
                                  int32_t nyq) {
  PwPlan &p = g_plans[handle];
  const int32_t nx = p.nx, nr = p.nrays_self_full, pr = p.pitch_full[p.my_pos];
  if (nr <= 0 || !p.z_rays) return;
  std::vector<double> gx;
  if (dir0 == 0) {
    gx.resize(nx);
    for (int32_t lx0 = 0; lx0 < nx; ++lx0) gx[lx0] = miller_g_eff(lx0, nx, b_dir, nyq);
  }
  auto apply_ray = [&](int64_t ray, double *dst) {
    const double *src = p.z_rays.as_double() + 2LL * ray * nx;
    if (dir0 == 0) {
      call_mlir_ig_vec(nx, gx.data(), src, 1.0, dst, 0);
    } else {
      const double gv = (dir0 == 1)
                            ? miller_g_eff(p.self_ky0[ray], p.ny, b_dir, nyq)
                            : miller_g_eff(p.self_kz0[ray], p.nz, b_dir, nyq);
      call_mlir_ig_const(nx, src, gv, dst, 0);
    }
  };
  run_x_bw_chunked(
      p, nr, pr, p.sb_buf.data(),
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        for (int b = 0; b < kPwXChunk; ++b)
          apply_ray(r0 + b, reinterpret_cast<double *>(xa + static_cast<int64_t>(b) * nx));
        fftw_execute_dft(p.p_x_bw_b8.get(), xa, xb);
      },
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        apply_ray(r0, reinterpret_cast<double *>(xa));
        fftw_execute_dft(p.p_x_bw_b1.get(), xa, xb);
      });
}

void cp2k_mlir_pw_ray_x_fw_derive_accum(int32_t handle, int32_t dir0,
                                        double b_dir, int32_t nyq, double scale,
                                        int32_t accum) {
  PwPlan &p = g_plans[handle];
  const int32_t nx = p.nx, nr = p.nrays_self_full, pr = p.pitch_full[p.my_pos];
  if (nr <= 0) return;
  p.z_rays.ensure(static_cast<size_t>(nx) * nr);
  std::vector<double> gx;
  if (dir0 == 0) {
    gx.resize(nx);
    for (int32_t lx0 = 0; lx0 < nx; ++lx0) gx[lx0] = miller_g_eff(lx0, nx, b_dir, nyq);
  }
  auto apply_ray = [&](int64_t ray, const double *src) {
    double *dst = p.z_rays.as_double() + 2LL * ray * nx;
    if (dir0 == 0) {
      call_mlir_ig_vec(nx, gx.data(), src, scale, dst, accum);
    } else {
      const double gv =
          scale * ((dir0 == 1) ? miller_g_eff(p.self_ky0[ray], p.ny, b_dir, nyq)
                               : miller_g_eff(p.self_kz0[ray], p.nz, b_dir, nyq));
      call_mlir_ig_const(nx, src, gv, dst, accum);
    }
  };
  run_x_fw_chunked(
      p, nr, pr, p.sb_buf.data(),
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.p_x_fw_b8.get(), xa, xb);
        for (int b = 0; b < kPwXChunk; ++b)
          apply_ray(r0 + b, reinterpret_cast<const double *>(xb + static_cast<int64_t>(b) * nx));
      },
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.p_x_fw_b1.get(), xa, xb);
        apply_ray(r0, reinterpret_cast<const double *>(xb));
      });
}

void cp2k_mlir_pw_ray_x_bw_from_store(int32_t handle) {
  PwPlan &p = g_plans[handle];
  if (!p.z_rays) return;
  cp2k_mlir_pw_c3d_x_bw(handle, p.z_rays.as_double());
}

void cp2k_mlir_pw_pair_yz_bw_unpack(int32_t handle, double *a, double *b,
                                    int32_t add_mode) {
  PwPlan &p = g_plans[handle];
  const int32_t nx_loc = p.nx_loc, ny = p.ny, nz = p.nz;
  if (nx_loc <= 0) return;
  if (!p.c2c_plans_ready) ensure_c2c_plans(p);
  const int64_t plane_c = static_cast<int64_t>(nz) * p.ny_pad_c;
  const int32_t ny_pad = p.ny_pad_c;

  parallel_range(nx_loc, 2, p.nthreads, [&](int tid, int64_t x_lo, int64_t x_hi) {
    auto &ws = p.thr[tid];
    for (int64_t x0 = x_lo; x0 < x_hi; x0 += 4) {
      const int32_t bx = (x0 + 4 <= x_hi) ? 4 : static_cast<int32_t>(x_hi - x0);
      for (int32_t k = 0; k < bx; ++k) {
        transfer_plane_rr<false>(p, static_cast<int32_t>(x0 + k),
                                 ws.c_out.data(), false);
        fftw_execute_dft(p.p_c2c_y_bw.get(), ws.c_out.data(), ws.c_tmp.data());
        fftw_execute_dft(p.p_c2c_z_bw.get(), ws.c_tmp.data(),
                         ws.c_pl.data() + k * plane_c);
      }
      const double *pl = ws.c_pl.as_double();
#if defined(__AVX512F__)
      if (bx == 4) {
        const double *srcs[4];
        for (int k = 0; k < 4; ++k) srcs[k] = pl + 2LL * k * plane_c;
        for (int32_t iz = 0; iz < nz; ++iz) {
          double *za = a + static_cast<int64_t>(iz) * ny * nx_loc + x0;
          double *zb = b + static_cast<int64_t>(iz) * ny * nx_loc + x0;
          int32_t iy = 0;
          for (; iy + 4 <= ny; iy += 4) {
            const int64_t off = 2LL * (static_cast<int64_t>(iz) * ny_pad + iy);
            __m512d r0 = _mm512_loadu_pd(srcs[0] + off);
            __m512d r1 = _mm512_loadu_pd(srcs[1] + off);
            __m512d r2 = _mm512_loadu_pd(srcs[2] + off);
            __m512d r3 = _mm512_loadu_pd(srcs[3] + off);
            cp2k::mlir::simd::transpose_4x4_c128_zmm(r0, r1, r2, r3);
            const bool add = (add_mode != 0);
            cp2k::mlir::simd::store_zmm_to_pair4(r0, za + static_cast<int64_t>(iy + 0) * nx_loc, zb + static_cast<int64_t>(iy + 0) * nx_loc, add);
            cp2k::mlir::simd::store_zmm_to_pair4(r1, za + static_cast<int64_t>(iy + 1) * nx_loc, zb + static_cast<int64_t>(iy + 1) * nx_loc, add);
            cp2k::mlir::simd::store_zmm_to_pair4(r2, za + static_cast<int64_t>(iy + 2) * nx_loc, zb + static_cast<int64_t>(iy + 2) * nx_loc, add);
            cp2k::mlir::simd::store_zmm_to_pair4(r3, za + static_cast<int64_t>(iy + 3) * nx_loc, zb + static_cast<int64_t>(iy + 3) * nx_loc, add);
          }
          for (; iy < ny; ++iy) {
            double *ra = za + static_cast<int64_t>(iy) * nx_loc;
            double *rb = zb + static_cast<int64_t>(iy) * nx_loc;
            for (int k = 0; k < 4; ++k) {
              const double *s = srcs[k] + 2LL * (static_cast<int64_t>(iz) * ny_pad + iy);
              if (add_mode) { ra[k] += s[0]; rb[k] += s[1]; }
              else          { ra[k]  = s[0]; rb[k]  = s[1]; }
            }
          }
        }
      } else
#endif
      {
        for (int32_t iz = 0; iz < nz; ++iz) {
          double *za = a + static_cast<int64_t>(iz) * ny * nx_loc + x0;
          double *zb = b + static_cast<int64_t>(iz) * ny * nx_loc + x0;
          for (int32_t iy = 0; iy < ny; ++iy) {
            double *ra = za + static_cast<int64_t>(iy) * nx_loc;
            double *rb = zb + static_cast<int64_t>(iy) * nx_loc;
            for (int32_t k = 0; k < bx; ++k) {
              const double *s = pl + 2LL * (static_cast<int64_t>(k) * plane_c +
                                            static_cast<int64_t>(iz) * ny_pad + iy);
              if (add_mode) { ra[k] += s[0]; rb[k] += s[1]; }
              else          { ra[k]  = s[0]; rb[k]  = s[1]; }
            }
          }
        }
      }
    }
  });
}

/* ============================================================================
 * 4b. Region 7: Fused Ray-Space RKS XC Gradient & Divergence (Half-Z R2C/C2R)
 * ============================================================================ */
void cp2k_mlir_pw_r3d_scatter_store(int32_t handle, const double *pw_c1d) {
  PwPlan &p = g_plans[handle];
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  if (nr <= 0) return;
  p.z_rays.ensure(static_cast<size_t>(p.nx) * nr);
  scatter_c1d_to_rays(p, pw_c1d, p.z_rays.as_double());
}

void cp2k_mlir_pw_ray_x_fw_store_rks(int32_t handle, double scale) {
  PwPlan &p = g_plans[handle];
  const int32_t nx = p.nx;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  const int32_t pr = p.is_half ? p.pitch_half[p.my_pos] : p.pitch_full[p.my_pos];
  if (nr <= 0) return;
  p.z_rays.ensure(static_cast<size_t>(nx) * nr);
  run_x_fw_chunked(
      p, nr, pr, p.sb_buf.data(),
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.p_x_fw_b8.get(), xa, xb);
        call_mlir_scale_complex(kPwXChunk * nx, reinterpret_cast<const double *>(xb),
                                scale, p.z_rays.as_double() + 2LL * r0 * nx);
      },
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.p_x_fw_b1.get(), xa, xb);
        call_mlir_scale_complex(nx, reinterpret_cast<const double *>(xb), scale,
                                p.z_rays.as_double() + 2LL * r0 * nx);
      });
}

void cp2k_mlir_pw_ray_derive_x_bw_rks(int32_t handle, int32_t dir0,
                                      double b_dir, int32_t nyq) {
  PwPlan &p = g_plans[handle];
  const int32_t nx = p.nx;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  const int32_t pr = p.is_half ? p.pitch_half[p.my_pos] : p.pitch_full[p.my_pos];
  if (nr <= 0 || !p.z_rays) return;
  const int32_t *ky0 = p.is_half ? p.self_ky0_half.data() : p.self_ky0.data();
  const int32_t *kz0 = p.is_half ? p.self_kz0_half.data() : p.self_kz0.data();
  std::vector<double> gx;
  if (dir0 == 0) {
    gx.resize(nx);
    for (int32_t lx0 = 0; lx0 < nx; ++lx0) gx[lx0] = miller_g_eff(lx0, nx, b_dir, nyq);
  }
  auto apply_ray = [&](int64_t ray, double *dst) {
    const double *src = p.z_rays.as_double() + 2LL * ray * nx;
    if (dir0 == 0) {
      call_mlir_ig_vec(nx, gx.data(), src, 1.0, dst, 0);
    } else {
      const double gv = (dir0 == 1) ? miller_g_eff(ky0[ray], p.ny, b_dir, nyq)
                                    : miller_g_eff(kz0[ray], p.nz, b_dir, nyq);
      call_mlir_ig_const(nx, src, gv, dst, 0);
    }
  };
  run_x_bw_chunked(
      p, nr, pr, p.sb_buf.data(),
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        for (int b = 0; b < kPwXChunk; ++b)
          apply_ray(r0 + b, reinterpret_cast<double *>(xa + static_cast<int64_t>(b) * nx));
        fftw_execute_dft(p.p_x_bw_b8.get(), xa, xb);
      },
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        apply_ray(r0, reinterpret_cast<double *>(xa));
        fftw_execute_dft(p.p_x_bw_b1.get(), xa, xb);
      });
}

void cp2k_mlir_pw_r3d_yz_bw_unpack_grad_norm(
    int32_t handle, double *dz, const double *dx, const double *dy,
    double *norm_drho, int32_t has_tot, double *tx, double *ty, double *tz) {
  PwPlan &p = g_plans[handle];
  run_r3d_yz_bw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    cp2k::mlir::simd::scatter_r3d_strip_grad_norm(
        r_pl, p.nx_loc, p.ny, p.nz, x0, bx, p.ny_pad_r,
        dz, dx, dy, norm_drho, has_tot, tx, ty, tz);
  });
}

void cp2k_mlir_pw_r3d_xc_div_post_yz_fw_pack(
    int32_t handle, int32_t is_first, double drho_cutoff,
    double *dt, const double *nt, const double *drho) {
  PwPlan &p = g_plans[handle];
  run_r3d_yz_fw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    cp2k::mlir::simd::extract_r3d_strip_div_post(
        is_first, drho_cutoff, dt, nt, drho,
        p.nx_loc, p.ny, p.nz, x0, bx, p.ny_pad_r, r_pl);
  });
}

void cp2k_mlir_pw_ray_x_fw_derive_accum_rks(
    int32_t handle, int32_t dir0, double b_dir, int32_t nyq,
    double scale, int32_t accum) {
  PwPlan &p = g_plans[handle];
  const int32_t nx = p.nx;
  const int32_t nr = p.is_half ? p.nrays_self_half : p.nrays_self_full;
  const int32_t pr = p.is_half ? p.pitch_half[p.my_pos] : p.pitch_full[p.my_pos];
  if (nr <= 0) return;
  p.z_rays.ensure(static_cast<size_t>(nx) * nr);
  const int32_t *ky0 = p.is_half ? p.self_ky0_half.data() : p.self_ky0.data();
  const int32_t *kz0 = p.is_half ? p.self_kz0_half.data() : p.self_kz0.data();
  std::vector<double> gx;
  if (dir0 == 0) {
    gx.resize(nx);
    for (int32_t lx0 = 0; lx0 < nx; ++lx0) gx[lx0] = miller_g_eff(lx0, nx, b_dir, nyq);
  }
  auto apply_ray = [&](int64_t ray, const double *src) {
    double *dst = p.z_rays.as_double() + 2LL * ray * nx;
    if (dir0 == 0) {
      call_mlir_ig_vec(nx, gx.data(), src, scale, dst, accum);
    } else {
      const double gv = scale * ((dir0 == 1) ? miller_g_eff(ky0[ray], p.ny, b_dir, nyq)
                                             : miller_g_eff(kz0[ray], p.nz, b_dir, nyq));
      call_mlir_ig_const(nx, src, gv, dst, accum);
    }
  };
  run_x_fw_chunked(
      p, nr, pr, p.sb_buf.data(),
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.p_x_fw_b8.get(), xa, xb);
        for (int b = 0; b < kPwXChunk; ++b)
          apply_ray(r0 + b, reinterpret_cast<const double *>(xb + static_cast<int64_t>(b) * nx));
      },
      [&](int64_t r0, fftw_complex *xa, fftw_complex *xb) {
        fftw_execute_dft(p.p_x_fw_b1.get(), xa, xb);
        apply_ray(r0, reinterpret_cast<const double *>(xb));
      });
}

void cp2k_mlir_pw_ray_x_bw_from_store_rks(int32_t handle) {
  PwPlan &p = g_plans[handle];
  if (!p.z_rays) return;
  exec_x_bw_r3d(p, p.z_rays.data());
}

void cp2k_mlir_pw_r3d_yz_bw_unpack_add(int32_t handle, double *r3d) {
  PwPlan &p = g_plans[handle];
  run_r3d_yz_bw(p, [&](int32_t x0, int32_t bx, double *r_pl) {
    cp2k::mlir::simd::scatter_r3d_strip_add(r_pl, p.nx_loc, p.ny, p.nz, x0, bx,
                                            p.ny_pad_r, r3d);
  });
}

#else /* !__FFTW3 stubs */

void cp2k_mlir_pw_finalize(void) {}
int32_t cp2k_mlir_pw_plan_ensure(int32_t, int32_t, int32_t, int32_t, int32_t,
                                 int32_t, int32_t, int32_t, const int32_t *,
                                 const int32_t *, const int32_t *,
                                 const int32_t *, int32_t, int32_t, int32_t,
                                 const int32_t *, int32_t, int32_t,
                                 int32_t *out_is_half) {
  if (out_is_half) *out_is_half = 0;
  return -1;
}
void cp2k_mlir_pw_get_mpi_bufs(int32_t, int32_t, void **, int64_t *, void **,
                               int64_t *, int32_t *, int32_t *, int32_t *,
                               int32_t *, int32_t *, int32_t *, int32_t *,
                               int32_t *) {}
void cp2k_mlir_pw_r3d_yz_fw_pack(int32_t, const double *) {}
void cp2k_mlir_pw_r3d_x_fw_gather(int32_t, double, double *) {}
void cp2k_mlir_pw_r3d_scatter_x_bw(int32_t, const double *) {}
void cp2k_mlir_pw_r3d_yz_bw_unpack(int32_t, double *) {}
void cp2k_mlir_pw_c3d_yz_fw_pack(int32_t, const double *) {}
void cp2k_mlir_pw_c3d_x_fw(int32_t, double *) {}
void cp2k_mlir_pw_c3d_x_bw(int32_t, const double *) {}
void cp2k_mlir_pw_c3d_yz_bw_unpack(int32_t, double *) {}
void cp2k_mlir_pw_pair_yz_fw_pack(int32_t, const double *, const double *, double, double) {}
void cp2k_mlir_pw_pair_scaled_yz_fw_pack(int32_t, const double *, const double *, const double *, const double *, double, double) {}
void cp2k_mlir_pw_xc_div_post_yz_fw_pack(int32_t, int32_t, int32_t, double, double *, const double *, double *, const double *, double *, const double *, const double *, const double *) {}
void cp2k_mlir_pw_ray_x_fw_store(int32_t, double) {}
void cp2k_mlir_pw_ray_derive_x_bw(int32_t, int32_t, double, int32_t) {}
void cp2k_mlir_pw_ray_x_fw_derive_accum(int32_t, int32_t, double, int32_t, double, int32_t) {}
void cp2k_mlir_pw_ray_x_bw_from_store(int32_t) {}
void cp2k_mlir_pw_pair_yz_bw_unpack(int32_t, double *, double *, int32_t) {}
void cp2k_mlir_pw_r3d_scatter_store(int32_t, const double *) {}
void cp2k_mlir_pw_ray_x_fw_store_rks(int32_t, double) {}
void cp2k_mlir_pw_ray_derive_x_bw_rks(int32_t, int32_t, double, int32_t) {}
void cp2k_mlir_pw_r3d_yz_bw_unpack_grad_norm(int32_t, double *, const double *, const double *, double *, int32_t, double *, double *, double *) {}
void cp2k_mlir_pw_r3d_xc_div_post_yz_fw_pack(int32_t, int32_t, double, double *, const double *, const double *) {}
void cp2k_mlir_pw_ray_x_fw_derive_accum_rks(int32_t, int32_t, double, int32_t, double, int32_t) {}
void cp2k_mlir_pw_ray_x_bw_from_store_rks(int32_t) {}
void cp2k_mlir_pw_r3d_yz_bw_unpack_add(int32_t, double *) {}

#endif /* __FFTW3 */

/* ============================================================================
 * 5. MLIR-Backed G-Space Derivatives, RS<->PW 3D Box/Halo, & Pack/Unpack
 * ============================================================================ */
void cp2k_mlir_pw_derive_gvec(int64_t ng, const double *g_vec,
                              const double *z_in, double *z_out, double alpha,
                              int32_t accum) {
  auto tail = [&](int64_t i) {
    const double g = g_vec[i] * alpha;
    if (accum) {
      z_out[2LL * i + 0] += -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] += g * z_in[2LL * i + 0];
    } else {
      z_out[2LL * i + 0] = -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] = g * z_in[2LL * i + 0];
    }
  };
  if (accum) {
    cp2k::mlir::parallel_tile<kPwTile>(ng, 32, [&](int64_t o) {
      pw_ray_ig_vec_accum_tile64(g_vec + o, z_in + 2LL * o, alpha, z_out + 2LL * o);
    }, tail);
  } else {
    cp2k::mlir::parallel_tile<kPwTile>(ng, 32, [&](int64_t o) {
      pw_ray_ig_vec_over_tile64(g_vec + o, z_in + 2LL * o, alpha, z_out + 2LL * o);
    }, tail);
  }
}

void cp2k_mlir_pw_derive_strided(int64_t ng, int32_t dir0, const double *g3,
                                 const double *z_in, double *z_out,
                                 double alpha, int32_t accum) {
  if (ng <= 0) return;
  const int64_t n_chunks = ng / kPwTile, n_vec = n_chunks * kPwTile;
  if (n_chunks > 0) {
    cp2k::mlir::parallel_range(n_chunks, 32, 0, [&](int, int64_t c0, int64_t c1) {
      alignas(64) double g_buf[kPwTile];
      for (int64_t c = c0; c < c1; ++c) {
        const int64_t o = c * kPwTile;
        const double *gp = g3 + 3LL * o + dir0;
        for (int k = 0; k < kPwTile; ++k) g_buf[k] = gp[3 * k];
        if (accum)
          pw_ray_ig_vec_accum_tile64(g_buf, z_in + 2LL * o, alpha, z_out + 2LL * o);
        else
          pw_ray_ig_vec_over_tile64(g_buf, z_in + 2LL * o, alpha, z_out + 2LL * o);
      }
    });
  }
  for (int64_t i = n_vec; i < ng; ++i) {
    const double g = g3[3LL * i + dir0] * alpha;
    if (accum) {
      z_out[2LL * i + 0] += -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] += g * z_in[2LL * i + 0];
    } else {
      z_out[2LL * i + 0] = -g * z_in[2LL * i + 1];
      z_out[2LL * i + 1] = g * z_in[2LL * i + 0];
    }
  }
}

void cp2k_mlir_pack_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s,
                              int32_t x0, int32_t y0, int32_t z0, int32_t bx,
                              int32_t by, int32_t bz, double *dst) {
  if (bx <= 0 || by <= 0 || bz <= 0) return;
  const int64_t s_xy = static_cast<int64_t>(nx_s) * ny_s;
  if (bx == nx_s && by == ny_s) {
    std::memcpy(dst, src + static_cast<int64_t>(z0) * s_xy,
                static_cast<size_t>(static_cast<int64_t>(bz) * s_xy) * sizeof(double));
    return;
  }
  if (bx == nx_s) {
    const size_t pb = static_cast<size_t>(static_cast<int64_t>(bx) * by) * sizeof(double);
    for (int32_t iz = 0; iz < bz; ++iz)
      std::memcpy(dst + static_cast<int64_t>(iz) * bx * by,
                  src + static_cast<int64_t>(z0 + iz) * s_xy + static_cast<int64_t>(y0) * nx_s,
                  pb);
    return;
  }
  const size_t rb = static_cast<size_t>(bx) * sizeof(double);
  double *out = dst;
  for (int32_t iz = 0; iz < bz; ++iz) {
    const double *zp = src + static_cast<int64_t>(z0 + iz) * s_xy +
                       static_cast<int64_t>(y0) * nx_s + x0;
    for (int32_t iy = 0; iy < by; ++iy, out += bx)
      std::memcpy(out, zp + static_cast<int64_t>(iy) * nx_s, rb);
  }
}

void cp2k_mlir_unpack_3d_box_dp(const double *src, double *dst, int32_t nx_d,
                                int32_t ny_d, int32_t x0, int32_t y0,
                                int32_t z0, int32_t bx, int32_t by,
                                int32_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0) return;
  const int64_t d_xy = static_cast<int64_t>(nx_d) * ny_d;
  if (bx == nx_d && by == ny_d) {
    std::memcpy(dst + static_cast<int64_t>(z0) * d_xy, src,
                static_cast<size_t>(static_cast<int64_t>(bz) * d_xy) * sizeof(double));
    return;
  }
  if (bx == nx_d) {
    const size_t pb = static_cast<size_t>(static_cast<int64_t>(bx) * by) * sizeof(double);
    for (int32_t iz = 0; iz < bz; ++iz)
      std::memcpy(dst + static_cast<int64_t>(z0 + iz) * d_xy + static_cast<int64_t>(y0) * nx_d,
                  src + static_cast<int64_t>(iz) * bx * by, pb);
    return;
  }
  const size_t rb = static_cast<size_t>(bx) * sizeof(double);
  const double *in = src;
  for (int32_t iz = 0; iz < bz; ++iz) {
    double *zp = dst + static_cast<int64_t>(z0 + iz) * d_xy +
                 static_cast<int64_t>(y0) * nx_d + x0;
    for (int32_t iy = 0; iy < by; ++iy, in += bx)
      std::memcpy(zp + static_cast<int64_t>(iy) * nx_d, in, rb);
  }
}

void cp2k_mlir_unpack_add_3d_box_dp(const double *src, double *dst,
                                    int32_t nx_d, int32_t ny_d, int32_t x0,
                                    int32_t y0, int32_t z0, int32_t bx,
                                    int32_t by, int32_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0) return;
  const int64_t d_xy = static_cast<int64_t>(nx_d) * ny_d;
  if (bx == nx_d && by == ny_d) {
    add_vec_dp(src, dst + static_cast<int64_t>(z0) * d_xy,
               static_cast<int64_t>(bz) * d_xy);
    return;
  }
  if (bx == nx_d) {
    const int64_t p = static_cast<int64_t>(bx) * by;
    for (int32_t iz = 0; iz < bz; ++iz)
      add_vec_dp(src + static_cast<int64_t>(iz) * p,
                 dst + static_cast<int64_t>(z0 + iz) * d_xy +
                     static_cast<int64_t>(y0) * nx_d, p);
    return;
  }
  const double *in = src;
  for (int32_t iz = 0; iz < bz; ++iz) {
    double *zp = dst + static_cast<int64_t>(z0 + iz) * d_xy +
                 static_cast<int64_t>(y0) * nx_d + x0;
    for (int32_t iy = 0; iy < by; ++iy, in += bx)
      add_vec_dp(in, zp + static_cast<int64_t>(iy) * nx_d, bx);
  }
}

void cp2k_mlir_copy_3d_box_dp(const double *src, int32_t nx_s, int32_t ny_s,
                              int32_t sx0, int32_t sy0, int32_t sz0,
                              double *dst, int32_t nx_d, int32_t ny_d,
                              int32_t dx0, int32_t dy0, int32_t dz0,
                              int32_t bx, int32_t by, int32_t bz) {
  if (bx <= 0 || by <= 0 || bz <= 0) return;
  const int64_t s_xy = static_cast<int64_t>(nx_s) * ny_s;
  const int64_t d_xy = static_cast<int64_t>(nx_d) * ny_d;
  const size_t rb = static_cast<size_t>(bx) * sizeof(double);
  for (int32_t iz = 0; iz < bz; ++iz) {
    const double *sp = src + static_cast<int64_t>(sz0 + iz) * s_xy +
                       static_cast<int64_t>(sy0) * nx_s + sx0;
    double *dp = dst + static_cast<int64_t>(dz0 + iz) * d_xy +
                 static_cast<int64_t>(dy0) * nx_d + dx0;
    for (int32_t iy = 0; iy < by; ++iy)
      std::memcpy(dp + static_cast<int64_t>(iy) * nx_d,
                  sp + static_cast<int64_t>(iy) * nx_s, rb);
  }
}

/* Single-threaded MLIR tile64 drivers for callers already inside !$OMP PARALLEL */
void cp2k_mlir_pw_r2c(int64_t n, const double *src, double *dst_ri) {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile) pw_r2c_tile64(src + i, dst_ri + 2LL * i);
  for (; i < n; ++i) { dst_ri[2LL * i] = src[i]; dst_ri[2LL * i + 1] = 0.0; }
}

void cp2k_mlir_pw_c2r(int64_t n, const double *src_ri, double *dst) {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile) pw_c2r_tile64(src_ri + 2LL * i, dst + i);
  for (; i < n; ++i) dst[i] = src_ri[2LL * i];
}

void cp2k_mlir_pw_pack_pair(int64_t n, const double *a, const double *b,
                            double sa, double sb, double *dst_ri) {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile)
    pw_pack_pair_tile64(a + i, b + i, sa, sb, dst_ri + 2LL * i);
  for (; i < n; ++i) {
    dst_ri[2LL * i] = sa * a[i];
    dst_ri[2LL * i + 1] = sb * b[i];
  }
}

void cp2k_mlir_pw_pack_pair_scaled(int64_t n, const double *a, const double *b,
                                   const double *scale_a, const double *scale_b,
                                   double sa, double sb, double *dst_ri) {
  int64_t i = 0;
  for (; i + kPwTile <= n; i += kPwTile)
    pw_pack_pair_scaled_tile64(a + i, b + i, scale_a + i, scale_b + i, sa, sb,
                               dst_ri + 2LL * i);
  for (; i < n; ++i) {
    dst_ri[2LL * i] = sa * (scale_a[i] * a[i]);
    dst_ri[2LL * i + 1] = sb * (scale_b[i] * b[i]);
  }
}

void cp2k_mlir_pw_unpack_pair(int64_t n, const double *src_ri, double *a,
                              double *b, int32_t add_mode) {
  int64_t i = 0;
  if (add_mode) {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_unpack_pair_accum_tile64(src_ri + 2LL * i, a + i, b + i);
    for (; i < n; ++i) { a[i] += src_ri[2LL * i]; b[i] += src_ri[2LL * i + 1]; }
  } else {
    for (; i + kPwTile <= n; i += kPwTile)
      pw_unpack_pair_over_tile64(src_ri + 2LL * i, a + i, b + i);
    for (; i < n; ++i) { a[i] = src_ri[2LL * i]; b[i] = src_ri[2LL * i + 1]; }
  }
}

void cp2k_mlir_pw_ig_mul_ortho_local(int64_t ng, const double *g_nyq,
                                     const double *z_in_ri, double *z_out_ri,
                                     int32_t accum) {
  call_mlir_ig_vec(ng, g_nyq, z_in_ri, 1.0, z_out_ri, accum);
}

void cp2k_mlir_pw_axpy_f64(int64_t n, double alpha, double beta,
                           const double *x, double *y) {
  if (n <= 0) return;
  constexpr int64_t kOmpMin = 4096;
  if (beta == 1.0 && alpha == 0.0) return;
  /* Reuses domain-neutral linalg_kernels (zero OT dependency):
   *   beta == 0: linalg_scale_tile64(x, alpha, y)  -> y = alpha * x (no load of y)
   *   beta != 0: linalg_axpby_tile64(x, beta, alpha, y) -> y = beta * y + alpha * x */
  if (beta == 0.0) {
    if (alpha == 0.0) {
      std::memset(y, 0, static_cast<size_t>(n) * sizeof(double));
    } else if (alpha == 1.0) {
      std::memcpy(y, x, static_cast<size_t>(n) * sizeof(double));
    } else {
      cp2k::mlir::parallel_tile<kPwTile>(
          n, kOmpMin / kPwTile,
          [&](int64_t o) { linalg_scale_tile64(x + o, alpha, y + o); },
          [&](int64_t i) { y[i] = alpha * x[i]; });
    }
  } else {
    cp2k::mlir::parallel_tile<kPwTile>(
        n, kOmpMin / kPwTile,
        [&](int64_t o) { linalg_axpby_tile64(x + o, beta, alpha, y + o); },
        [&](int64_t i) { y[i] = beta * y[i] + alpha * x[i]; });
  }
}

void cp2k_mlir_pw_axpy_c1d_gidx(int64_t ng, double alpha, int32_t mode,
                                const int32_t *gidx, const double *src,
                                double *dst) {
  if (ng <= 0 || alpha == 0.0) return;
  constexpr int64_t kOmpMin = 4096;
  if (mode == 0) {
    /* Gather: dst[i] += alpha * src[gidx[i] - 1] */
    if (alpha == 1.0) {
      cp2k::mlir::parallel_range(ng, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
          if (i + 16 < hi)
            __builtin_prefetch(src + 2LL * (gidx[i + 16] - 1), 0, 3);
          const int64_t j = static_cast<int64_t>(gidx[i] - 1);
          dst[2LL * i + 0] += src[2LL * j + 0];
          dst[2LL * i + 1] += src[2LL * j + 1];
        }
      });
    } else {
      cp2k::mlir::parallel_range(ng, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
          if (i + 16 < hi)
            __builtin_prefetch(src + 2LL * (gidx[i + 16] - 1), 0, 3);
          const int64_t j = static_cast<int64_t>(gidx[i] - 1);
          dst[2LL * i + 0] += alpha * src[2LL * j + 0];
          dst[2LL * i + 1] += alpha * src[2LL * j + 1];
        }
      });
    }
  } else {
    /* Scatter: dst[gidx[i] - 1] += alpha * src[i] */
    if (alpha == 1.0) {
      cp2k::mlir::parallel_range(ng, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
          if (i + 16 < hi)
            __builtin_prefetch(dst + 2LL * (gidx[i + 16] - 1), 1, 3);
          const int64_t j = static_cast<int64_t>(gidx[i] - 1);
          dst[2LL * j + 0] += src[2LL * i + 0];
          dst[2LL * j + 1] += src[2LL * i + 1];
        }
      });
    } else {
      cp2k::mlir::parallel_range(ng, kOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
        for (int64_t i = lo; i < hi; ++i) {
          if (i + 16 < hi)
            __builtin_prefetch(dst + 2LL * (gidx[i + 16] - 1), 1, 3);
          const int64_t j = static_cast<int64_t>(gidx[i] - 1);
          dst[2LL * j + 0] += alpha * src[2LL * i + 0];
          dst[2LL * j + 1] += alpha * src[2LL * i + 1];
        }
      });
    }
  }
}

} // extern "C"
