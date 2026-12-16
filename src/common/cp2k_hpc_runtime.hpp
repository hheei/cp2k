/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Shared Modern C++ HPC Runtime & Explicit-Ownership RAII Primitives        */
/*  Reused across OT, PW/FFT, XC, Core PP, Grid, and vdW subsystems.          */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_HPC_RUNTIME_HPP
#define CP2K_HPC_RUNTIME_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace cp2k::hpc {

/*----------------------------------------------------------------------------*/
/* Runtime Environment Controls                                               */
/*----------------------------------------------------------------------------*/
inline int parse_env_int(const char *name, int def_val) noexcept {
  const char *env = std::getenv(name);
  if (env == nullptr || env[0] == '\0')
    return def_val;
  if (std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0 ||
      std::strcmp(env, "off") == 0)
    return 0;
  if (std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0 ||
      std::strcmp(env, "on") == 0)
    return 1;
  return std::atoi(env);
}

/* Lock-free cached boolean environment flag (eliminates repeated getenv()). */
class CachedEnvFlag {
public:
  constexpr CachedEnvFlag(const char *name, int def_val) noexcept
      : name_(name), def_(def_val ? 1 : 0) {}

  int get() noexcept {
    int v = val_.load(std::memory_order_relaxed);
    if (v < 0) [[unlikely]] {
      v = parse_env_int(name_, def_) != 0 ? 1 : 0;
      val_.store(v, std::memory_order_relaxed);
    }
    return v;
  }

  bool enabled() noexcept { return get() != 0; }

private:
  const char *name_;
  int def_;
  std::atomic<int> val_{-1};
};

/*----------------------------------------------------------------------------*/
/* OpenMP Work Partitioning & Tiled Execution                                 */
/*----------------------------------------------------------------------------*/
inline int omp_max_threads() noexcept {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

inline int omp_thread_num() noexcept {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

inline std::pair<int64_t, int64_t> chunk_bounds(int64_t n, int tid,
                                                int nthr) noexcept {
  const int64_t q = n / nthr;
  const int64_t r = n % nthr;
  const int64_t beg = static_cast<int64_t>(tid) * q + (tid < r ? tid : r);
  return {beg, beg + q + (tid < r ? 1 : 0)};
}

template <class Int>
inline void omp_chunk_bounds(Int n, Int &lo, Int &hi) noexcept {
#ifdef _OPENMP
  const auto [b, e] = chunk_bounds(static_cast<int64_t>(n),
                                   omp_get_thread_num(), omp_get_num_threads());
  lo = static_cast<Int>(b);
  hi = static_cast<Int>(e);
#else
  lo = 0;
  hi = n;
#endif
}

/* Partition [0, count) across OpenMP threads when count >= min_par.
 * Callback signature: fn(int tid, int64_t beg, int64_t end). */
template <class Fn>
inline void parallel_range(int64_t count, int64_t min_par, int nthr_cap,
                           Fn &&fn) {
  if (count <= 0)
    return;
#ifdef _OPENMP
  if (nthr_cap > 0) {
#pragma omp parallel num_threads(nthr_cap) if (nthr_cap > 1 && count >= min_par)
    {
      const int tid = omp_get_thread_num();
      const auto [lo, hi] = chunk_bounds(count, tid, omp_get_num_threads());
      fn(tid, lo, hi);
    }
  } else {
#pragma omp parallel if (count >= min_par)
    {
      const int tid = omp_get_thread_num();
      const auto [lo, hi] = chunk_bounds(count, tid, omp_get_num_threads());
      fn(tid, lo, hi);
    }
  }
#else
  (void)min_par;
  (void)nthr_cap;
  fn(0, 0, count);
#endif
}

/* Execute a fixed-width tiled kernel in parallel over [0, n) with scalar tail.
 *   tile_fn(int64_t offset) : invokes Tile-wide kernel at element `offset`
 *   tail_fn(int64_t idx)    : computes scalar element `idx` */
template <int64_t Tile = 64, class TileFn, class TailFn>
inline void parallel_tile(int64_t n, int64_t min_chunks_par, TileFn &&tile_fn,
                          TailFn &&tail_fn) {
  if (n <= 0)
    return;
  const int64_t n_chunks = n / Tile;
  const int64_t n_vec = n_chunks * Tile;
  if (n_chunks > 0) {
    parallel_range(n_chunks, min_chunks_par, 0,
                   [&](int, int64_t c0, int64_t c1) {
                     for (int64_t c = c0; c < c1; ++c)
                       tile_fn(c * Tile);
                   });
  }
  for (int64_t i = n_vec; i < n; ++i)
    tail_fn(i);
}

/*----------------------------------------------------------------------------*/
/* Opt-In Runtime Diagnostics & Low-Cost Workspace Memory Accounting          */
/* Low-overhead opt-in checks (zero locks / zero atomic RMWs when disabled).  */
/*----------------------------------------------------------------------------*/
enum class MemTag : uint8_t {
  Uncategorized = 0,
  OtPersistent = 1,
  OtTemp = 2,
  PwFft = 3,
  VdwWorkspace = 4,
  GridWorkspace = 5,
  XcWorkspace = 6,
  CoreWorkspace = 7,
  Count = 8
};

inline const char *mem_tag_name(MemTag tag) noexcept {
  switch (tag) {
  case MemTag::OtPersistent:
    return "OT persistent";
  case MemTag::OtTemp:
    return "OT temporary";
  case MemTag::PwFft:
    return "PW FFT buffers";
  case MemTag::VdwWorkspace:
    return "vdW workspace";
  case MemTag::GridWorkspace:
    return "Grid workspace";
  case MemTag::XcWorkspace:
    return "XC workspace";
  case MemTag::CoreWorkspace:
    return "Core PP workspace";
  default:
    return "Other workspace";
  }
}

struct RuntimeDiag {
  static constexpr size_t kNumTags = static_cast<size_t>(MemTag::Count);

  CachedEnvFlag diag_flag{"CP2K_MLIR_DIAG", 0};
  CachedEnvFlag mem_flag{"CP2K_MLIR_MEM_STATS", 0};

  /* Workspace allocation counters (updated only on heap allocate/free). */
  std::atomic<int64_t> mem_cur[kNumTags]{};
  std::atomic<int64_t> mem_peak[kNumTags]{};
  std::atomic<int64_t> mem_total_cur{0};
  std::atomic<int64_t> mem_total_peak{0};

  /* Opt-in dispatch & fallback counters (updated only when CP2K_MLIR_DIAG=1).
   */
  std::atomic<uint64_t> grid_col_accel{0};
  std::atomic<uint64_t> grid_col_fb_lp{0};
  std::atomic<uint64_t> grid_col_fb_disabled{0};
  std::atomic<uint64_t> grid_int_accel{0};
  std::atomic<uint64_t> grid_int_fb_lp{0};
  std::atomic<uint64_t> grid_int_fb_disabled{0};
  std::atomic<uint64_t> grid_mc_accel{0};
  std::atomic<uint64_t> grid_mc_fb_l{0};

  std::atomic<uint64_t> pw_half_calls{0};
  std::atomic<uint64_t> pw_full_calls{0};
  std::atomic<uint64_t> pw_ray_xc_calls{0};

  std::atomic<uint64_t> ot_schulz_calls{0};
  std::atomic<uint64_t> ot_cholesky_calls{0};
  std::atomic<uint64_t> ot_diis_pulay_calls{0};
  std::atomic<uint64_t> ot_diis_qr_fallbacks{0};

  std::atomic<uint64_t> xc_pbe_calls{0};
  std::atomic<uint64_t> xc_libxc_calls{0};
  std::atomic<uint64_t> vdw_energy_calls{0};
  std::atomic<uint64_t> vdw_q0_calls{0};
  std::atomic<uint64_t> core_ppl_calls{0};
  std::atomic<uint64_t> core_ppnl_calls{0};

  static void update_max(std::atomic<int64_t> &peak, int64_t val) noexcept {
    int64_t cur = peak.load(std::memory_order_relaxed);
    while (val > cur &&
           !peak.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
    }
  }

  bool mem_tracking_active() noexcept {
    return mem_flag.enabled() || diag_flag.enabled();
  }

  void record_alloc(MemTag tag, size_t bytes) noexcept {
    if (!mem_tracking_active() || bytes == 0) [[likely]]
      return;
    const size_t idx =
        static_cast<size_t>(tag) < kNumTags ? static_cast<size_t>(tag) : 0U;
    const int64_t b = static_cast<int64_t>(bytes);
    const int64_t c = mem_cur[idx].fetch_add(b, std::memory_order_relaxed) + b;
    update_max(mem_peak[idx], c);
    const int64_t tc =
        mem_total_cur.fetch_add(b, std::memory_order_relaxed) + b;
    update_max(mem_total_peak, tc);
  }

  void record_free(MemTag tag, size_t bytes) noexcept {
    if (!mem_tracking_active() || bytes == 0) [[likely]]
      return;
    const size_t idx =
        static_cast<size_t>(tag) < kNumTags ? static_cast<size_t>(tag) : 0U;
    const int64_t b = static_cast<int64_t>(bytes);
    mem_cur[idx].fetch_sub(b, std::memory_order_relaxed);
    mem_total_cur.fetch_sub(b, std::memory_order_relaxed);
  }

  void reset_counters() noexcept {
    grid_col_accel.store(0, std::memory_order_relaxed);
    grid_col_fb_lp.store(0, std::memory_order_relaxed);
    grid_col_fb_disabled.store(0, std::memory_order_relaxed);
    grid_int_accel.store(0, std::memory_order_relaxed);
    grid_int_fb_lp.store(0, std::memory_order_relaxed);
    grid_int_fb_disabled.store(0, std::memory_order_relaxed);
    grid_mc_accel.store(0, std::memory_order_relaxed);
    grid_mc_fb_l.store(0, std::memory_order_relaxed);
    pw_half_calls.store(0, std::memory_order_relaxed);
    pw_full_calls.store(0, std::memory_order_relaxed);
    pw_ray_xc_calls.store(0, std::memory_order_relaxed);
    ot_schulz_calls.store(0, std::memory_order_relaxed);
    ot_cholesky_calls.store(0, std::memory_order_relaxed);
    ot_diis_pulay_calls.store(0, std::memory_order_relaxed);
    ot_diis_qr_fallbacks.store(0, std::memory_order_relaxed);
    xc_pbe_calls.store(0, std::memory_order_relaxed);
    xc_libxc_calls.store(0, std::memory_order_relaxed);
    vdw_energy_calls.store(0, std::memory_order_relaxed);
    vdw_q0_calls.store(0, std::memory_order_relaxed);
    core_ppl_calls.store(0, std::memory_order_relaxed);
    core_ppnl_calls.store(0, std::memory_order_relaxed);
  }
};

/* Constant-initialized inline storage: eliminates function-local static guard
 * branches on every diag_enabled() / mem_stats_enabled() check. */
inline RuntimeDiag g_runtime_diag{};

inline RuntimeDiag &runtime_diag() noexcept { return g_runtime_diag; }

inline bool diag_enabled() noexcept {
  return g_runtime_diag.diag_flag.enabled();
}

inline bool mem_stats_enabled() noexcept {
  return g_runtime_diag.mem_tracking_active();
}

inline void report_alloc_failure(MemTag tag, size_t bytes) noexcept {
  std::fprintf(stderr,
               "[CP2K-HPC] Allocation failed: subsystem=%s requested=%zu B "
               "(%.2f MiB)\n",
               mem_tag_name(tag), bytes,
               static_cast<double>(bytes) / (1024.0 * 1024.0));
}

/*----------------------------------------------------------------------------*/
/* 64-Byte Aligned RAII Heap Buffer                                           */
/*----------------------------------------------------------------------------*/
template <class T> class AlignedBuf {
public:
  AlignedBuf() = default;
  explicit AlignedBuf(MemTag tag) noexcept : tag_(tag) {}
  explicit AlignedBuf(size_t count, bool zero = false,
                      MemTag tag = MemTag::Uncategorized) noexcept
      : tag_(tag) {
    allocate(count, zero);
  }
  ~AlignedBuf() { reset(); }
  AlignedBuf(const AlignedBuf &) = delete;
  AlignedBuf &operator=(const AlignedBuf &) = delete;
  AlignedBuf(AlignedBuf &&o) noexcept
      : ptr_(std::exchange(o.ptr_, nullptr)), len_(std::exchange(o.len_, 0)),
        alloc_bytes_(std::exchange(o.alloc_bytes_, 0)), tag_(o.tag_) {}
  AlignedBuf &operator=(AlignedBuf &&o) noexcept {
    if (this != &o) {
      reset();
      ptr_ = std::exchange(o.ptr_, nullptr);
      len_ = std::exchange(o.len_, 0);
      alloc_bytes_ = std::exchange(o.alloc_bytes_, 0);
      tag_ = o.tag_;
    }
    return *this;
  }

  void set_tag(MemTag tag) noexcept {
    if (tag_ == tag)
      return;
    if (alloc_bytes_ > 0) {
      runtime_diag().record_free(tag_, alloc_bytes_);
      runtime_diag().record_alloc(tag, alloc_bytes_);
    }
    tag_ = tag;
  }

  void reset() noexcept {
    if (alloc_bytes_ > 0) {
      runtime_diag().record_free(tag_, alloc_bytes_);
      alloc_bytes_ = 0;
    }
    std::free(ptr_);
    ptr_ = nullptr;
    len_ = 0;
  }

  bool allocate(size_t count, bool zero = false) noexcept {
    reset();
    const size_t n = count > 0 ? count : 1;
    const size_t bytes = ((n * sizeof(T) + 63U) / 64U) * 64U;
    ptr_ = static_cast<T *>(std::aligned_alloc(64, bytes));
    if (!ptr_) {
      report_alloc_failure(tag_, bytes);
      return false;
    }
    len_ = count;
    alloc_bytes_ = bytes;
    runtime_diag().record_alloc(tag_, bytes);
    if (zero)
      std::memset(ptr_, 0, bytes);
    return true;
  }

  bool ensure(size_t count) noexcept {
    if (!ptr_ || len_ < count)
      return allocate(count, false);
    return true;
  }

  T &operator[](size_t idx) noexcept { return ptr_[idx]; }
  const T &operator[](size_t idx) const noexcept { return ptr_[idx]; }
  T *data() noexcept { return ptr_; }
  const T *data() const noexcept { return ptr_; }
  size_t size() const noexcept { return len_; }
  size_t allocated_bytes() const noexcept { return alloc_bytes_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
  T *ptr_ = nullptr;
  size_t len_ = 0;
  size_t alloc_bytes_ = 0;
  MemTag tag_ = MemTag::Uncategorized;
};

/*----------------------------------------------------------------------------*/
/* Weak-Symbol OpenBLAS Single-Thread RAII Guard                              */
/*----------------------------------------------------------------------------*/
namespace detail {
extern "C" {
#if defined(__GNUC__) || defined(__clang__)
int openblas_get_parallel(void) __attribute__((weak));
int openblas_get_num_threads(void) __attribute__((weak));
void openblas_set_num_threads(int num_threads) __attribute__((weak));
#endif
}
} // namespace detail

class OpenBlasSingleThreadGuard {
public:
  OpenBlasSingleThreadGuard() noexcept {
#if defined(__GNUC__) || defined(__clang__)
    if (detail::openblas_get_parallel && detail::openblas_get_num_threads &&
        detail::openblas_set_num_threads &&
        detail::openblas_get_parallel() == 1) {
      const int cur = detail::openblas_get_num_threads();
      if (cur > 1) {
        prev_ = cur;
        detail::openblas_set_num_threads(1);
      }
    }
#endif
  }
  ~OpenBlasSingleThreadGuard() {
#if defined(__GNUC__) || defined(__clang__)
    if (prev_ > 0 && detail::openblas_set_num_threads) {
      detail::openblas_set_num_threads(prev_);
    }
#endif
  }
  OpenBlasSingleThreadGuard(const OpenBlasSingleThreadGuard &) = delete;
  OpenBlasSingleThreadGuard &
  operator=(const OpenBlasSingleThreadGuard &) = delete;

private:
  int prev_ = -1;
};

} // namespace cp2k::hpc

#endif /* CP2K_HPC_RUNTIME_HPP */
