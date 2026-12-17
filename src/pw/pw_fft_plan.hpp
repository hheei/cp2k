/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Distributed PW Plane-FFT Plan, Geometry Tables, & Explicit LRU Registry   */
/*----------------------------------------------------------------------------*/
#ifndef PW_FFT_PLAN_HPP
#define PW_FFT_PLAN_HPP

#include "../common/cp2k_hpc_runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#if defined(__FFTW3)
#include <fftw3.h>
#endif

namespace cp2k::pw {

constexpr int kPwXChunk = 8;
constexpr int kPwMaxPlans = 32;
constexpr int32_t kPwGridHalfspace = 211;
constexpr int32_t kPwGridFullspace = 212;
constexpr int64_t kPwXChunkThresholdBytes = 4LL * 1024LL * 1024LL;

#if defined(__FFTW3)

/*----------------------------------------------------------------------------*/
/* FFTW3 RAII Buffer, Plan, & Thread-Count Guard (owned by PW/FFT subsystem)  */
/*----------------------------------------------------------------------------*/
template <class T> class FftwBuffer {
public:
  FftwBuffer() = default;
  ~FftwBuffer() { reset(); }
  FftwBuffer(const FftwBuffer &) = delete;
  FftwBuffer &operator=(const FftwBuffer &) = delete;
  FftwBuffer(FftwBuffer &&o) noexcept
      : ptr_(std::exchange(o.ptr_, nullptr)), len_(std::exchange(o.len_, 0)),
        alloc_bytes_(std::exchange(o.alloc_bytes_, 0)) {}
  FftwBuffer &operator=(FftwBuffer &&o) noexcept {
    if (this != &o) {
      reset();
      ptr_ = std::exchange(o.ptr_, nullptr);
      len_ = std::exchange(o.len_, 0);
      alloc_bytes_ = std::exchange(o.alloc_bytes_, 0);
    }
    return *this;
  }

  void reset() noexcept {
    if (alloc_bytes_ > 0) {
      cp2k::hpc::runtime_diag().record_free(cp2k::hpc::MemTag::PwFft,
                                            alloc_bytes_);
      alloc_bytes_ = 0;
    }
    if (ptr_)
      fftw_free(ptr_);
    ptr_ = nullptr;
    len_ = 0;
  }

  bool allocate(size_t count, bool zero = false) noexcept {
    reset();
    return ensure(count, zero);
  }

  bool ensure(size_t count, bool zero = false) noexcept {
    if (ptr_ && len_ >= count)
      return true;
    const size_t n = count > 0 ? count : 1;
    if (n > SIZE_MAX / sizeof(T)) {
      cp2k::hpc::report_alloc_failure(cp2k::hpc::MemTag::PwFft, SIZE_MAX);
      return false;
    }
    const size_t bytes = n * sizeof(T);
    T *new_ptr = static_cast<T *>(fftw_malloc(bytes));
    if (!new_ptr) {
      cp2k::hpc::report_alloc_failure(cp2k::hpc::MemTag::PwFft, bytes);
      return false;
    }
    if (zero)
      std::memset(new_ptr, 0, bytes);
    reset();
    ptr_ = new_ptr;
    len_ = count;
    alloc_bytes_ = bytes;
    cp2k::hpc::runtime_diag().record_alloc(cp2k::hpc::MemTag::PwFft, bytes);
    return true;
  }

  T *data() noexcept { return ptr_; }
  const T *data() const noexcept { return ptr_; }
  double *as_double() noexcept { return reinterpret_cast<double *>(ptr_); }
  const double *as_double() const noexcept {
    return reinterpret_cast<const double *>(ptr_);
  }
  size_t size() const noexcept { return len_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
  T *ptr_ = nullptr;
  size_t len_ = 0;
  size_t alloc_bytes_ = 0;
};

class FftwPlan {
public:
  FftwPlan() = default;
  explicit FftwPlan(fftw_plan p) noexcept : plan_(p) {}
  ~FftwPlan() { reset(); }
  FftwPlan(const FftwPlan &) = delete;
  FftwPlan &operator=(const FftwPlan &) = delete;
  FftwPlan(FftwPlan &&o) noexcept : plan_(std::exchange(o.plan_, nullptr)) {}
  FftwPlan &operator=(FftwPlan &&o) noexcept {
    if (this != &o) {
      reset();
      plan_ = std::exchange(o.plan_, nullptr);
    }
    return *this;
  }

  void reset(fftw_plan p = nullptr) noexcept {
    if (plan_)
      fftw_destroy_plan(plan_);
    plan_ = p;
  }

  fftw_plan get() const noexcept { return plan_; }
  explicit operator bool() const noexcept { return plan_ != nullptr; }

private:
  fftw_plan plan_ = nullptr;
};

class FftwSingleThreadGuard {
public:
  explicit FftwSingleThreadGuard(int saved_nth) noexcept
      : saved_nth_(saved_nth) {
#if defined(CP2K_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
    if (saved_nth_ > 1)
      fftw_plan_with_nthreads(1);
#endif
  }
  ~FftwSingleThreadGuard() {
#if defined(CP2K_PW_HAVE_FFTW_THREADS) && defined(_OPENMP)
    if (saved_nth_ > 1)
      fftw_plan_with_nthreads(saved_nth_);
#endif
  }
  FftwSingleThreadGuard(const FftwSingleThreadGuard &) = delete;
  FftwSingleThreadGuard &operator=(const FftwSingleThreadGuard &) = delete;

private:
  int saved_nth_ = 1;
};

/* Per-OpenMP-thread scratch buffers owned by a PwPlan */
struct PwThrWs {
  FftwBuffer<double> r_pl;        /* [8 * nz * ny_pad_r] */
  FftwBuffer<fftw_complex> c_tmp; /* [ny * nz] */
  FftwBuffer<fftw_complex> c_out; /* [ny * nz] */
  FftwBuffer<fftw_complex> c_pl;  /* [4 * nz * ny_pad_c] */
  FftwBuffer<fftw_complex> x_a;   /* [kPwXChunk * nx] */
  FftwBuffer<fftw_complex> x_b;   /* [kPwXChunk * nx] */
};

/* Explicit-ownership plan for a distributed plane-decomposed 3D PW grid */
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

  /* Per-rank counts, pitches, and MPI Alltoallv tables */
  std::vector<int32_t> nray_full, pitch_full, nray_half, pitch_half;
  std::vector<int32_t> fw_sc_full, fw_sd_full, fw_rc_full, fw_rd_full;
  std::vector<int32_t> bw_sc_full, bw_sd_full, bw_rc_full, bw_rd_full;
  std::vector<int32_t> fw_sc_half, fw_sd_half, fw_rc_half, fw_rd_half;
  std::vector<int32_t> bw_sc_half, bw_sd_half, bw_rc_half, bw_rd_half;

  /* Required scratch capacities (in fftw_complex elements) */
  size_t rr_len_half = 1, rr_len_full = 1;
  size_t sb_len_half = 1, sb_len_full = 1;
  size_t aux_len_half = 1, aux_len_full = 1;

  /* Precomputed Half-Z shared owner-block layout (checked complex offsets) */
  std::vector<int64_t> owner_block_off, owner_block_len, owner_write_disp;
  int64_t owner_total = 0;
  int64_t owner_local_off = 0;
  int64_t owner_local_cap = 0;
  bool owner_ok = false;

  /* Active scratch binding (borrowed from PwScratchPool, owner window, or
   * private fallback) */
  struct ScratchLease {
    int32_t pin_count = 0;
    bool leased = false;
    bool using_pool = false;
    bool using_owner = false;
    fftw_complex *rr_ptr = nullptr;
    size_t rr_cap = 0;
    fftw_complex *sb_ptr = nullptr;
    size_t sb_cap = 0;
    fftw_complex *aux_ptr = nullptr;
    size_t aux_cap = 0;
    fftw_complex *owner_base = nullptr;
    size_t owner_cap = 0;

    void clear_binding() noexcept {
      leased = false;
      using_pool = false;
      using_owner = false;
      rr_ptr = nullptr;
      rr_cap = 0;
      sb_ptr = nullptr;
      sb_cap = 0;
      aux_ptr = nullptr;
      aux_cap = 0;
      owner_base = nullptr;
      owner_cap = 0;
    }
  } lease{};

  /* Private fallback buffers (nested borrow when shared pool is pinned) */
  struct PrivateScratch {
    FftwBuffer<fftw_complex> rr_buf, sb_buf, aux_buf;

    void reset() noexcept {
      rr_buf.reset();
      sb_buf.reset();
      aux_buf.reset();
    }
  } priv{};

  fftw_complex *rr_data(bool full_z = false) noexcept;
  fftw_complex *sb_data(bool full_z = false) noexcept;
  fftw_complex *aux_data() noexcept { return lease.aux_ptr; }
  double *aux_as_double() noexcept {
    return reinterpret_cast<double *>(lease.aux_ptr);
  }
  bool has_aux() const noexcept { return lease.aux_ptr != nullptr; }
  bool ensure_aux(size_t need) noexcept;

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
  std::vector<int32_t> full_sym_pos, full_sym_neg;
  bool full_conj_ok = false, full_sym_all_present = false;

  /* Single-threaded FFTW3 plans & per-thread workspaces */
  struct FftwResources {
    bool r2c_ready = false, c2c_ready = false;
    size_t c_wrk_cap = 0;
    FftwPlan r2c_z, c2c_y_half_fw, c2c_y_half_bw, c2r_z;
    FftwPlan c2c_z_fw, c2c_y_fw, c2c_y_bw, c2c_z_bw;
    FftwPlan x_fw_b8, x_fw_b1, x_bw_b8, x_bw_b1;
    FftwPlan x_str_fw_half, x_str_bw_half;
    FftwPlan x_str_fw_full, x_str_bw_full;
    std::vector<PwThrWs> thr;

    void destroy_plans() noexcept {
      r2c_z.reset();
      c2c_y_half_fw.reset();
      c2c_y_half_bw.reset();
      c2r_z.reset();
      c2c_z_fw.reset();
      c2c_y_fw.reset();
      c2c_y_bw.reset();
      c2c_z_bw.reset();
      x_fw_b8.reset();
      x_fw_b1.reset();
      x_bw_b8.reset();
      x_bw_b1.reset();
      x_str_fw_half.reset();
      x_str_bw_half.reset();
      x_str_fw_full.reset();
      x_str_bw_full.reset();
      r2c_ready = false;
      c2c_ready = false;
    }
  } fftw{};
};

/* Thread-safe LRU cache owning all active PwPlan instances (no naked globals).
 */
class PwPlanRegistry {
public:
  static PwPlanRegistry &instance() noexcept;

  int32_t ensure_plan(int32_t grid_id, int32_t nx, int32_t ny, int32_t nz,
                      int32_t nx_loc, int32_t np, int32_t my_pos,
                      int32_t max_nray, const int32_t *yzp,
                      const int32_t *nyzray, const int32_t *x_start,
                      const int32_t *x_cnt, int32_t grid_span,
                      int32_t spherical, int32_t ngpts, const int32_t *g_hat,
                      int32_t plan_style, int32_t want_half,
                      int32_t *out_is_half);

  PwPlan &get(int32_t handle) noexcept { return plans_[handle]; }

  void release_plan(int32_t handle) noexcept;

  int32_t acquire_mpi_bufs(
      int32_t handle, int32_t use_half, int32_t need_yz, void **rr_buf,
      int64_t *rr_len, void **sb_buf, int64_t *sb_len,
      const int32_t **fw_scount, const int32_t **fw_sdispl,
      const int32_t **fw_rcount, const int32_t **fw_rdispl,
      const int32_t **bw_scount, const int32_t **bw_sdispl,
      const int32_t **bw_rcount, const int32_t **bw_rdispl) noexcept;

  void release_mpi_bufs(int32_t handle) noexcept;

  int64_t owner_nelem(int32_t handle, int32_t yz_mode) noexcept;
  int32_t bind_owner_buf(int32_t handle, int32_t yz_mode, void *owner_buf,
                         int64_t owner_len) noexcept;

  bool ensure_aux(PwPlan &p, size_t need) noexcept;

  void get_scratch_stats(int64_t *pool_rr_cap, int64_t *pool_sb_cap,
                         int64_t *pool_aux_cap, int32_t *pool_pinned,
                         int32_t *pinned_plans) noexcept;

  bool ensure_r2c_plans(PwPlan &p) noexcept;
  bool ensure_c2c_plans(PwPlan &p) noexcept;
  void clear();

private:
  struct PwScratchPool {
    FftwBuffer<fftw_complex> rr_buf;
    FftwBuffer<fftw_complex> sb_buf;
    FftwBuffer<fftw_complex> aux_buf; /* exclusive gin_half / z_rays */
    int32_t owner_handle = -1;
    bool pinned = false;
  };

  bool ensure_r2c_plans_locked(PwPlan &p) noexcept;
  bool ensure_c2c_plans_locked(PwPlan &p) noexcept;

  PwPlanRegistry() = default;
  PwPlanRegistry(const PwPlanRegistry &) = delete;
  PwPlanRegistry &operator=(const PwPlanRegistry &) = delete;

  std::mutex mu_;
  std::array<PwPlan, kPwMaxPlans> plans_{};
  PwScratchPool pool_{};
  uint64_t lru_clock_ = 0;
};

#endif /* __FFTW3 */

} // namespace cp2k::pw

#endif /* PW_FFT_PLAN_HPP */
