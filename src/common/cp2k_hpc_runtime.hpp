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
#include <cstdlib>
#include <cstring>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__FFTW3)
#include <fftw3.h>
#endif

namespace cp2k::hpc {

/*----------------------------------------------------------------------------*/
/* Runtime Environment Controls                                               */
/*----------------------------------------------------------------------------*/
inline int parse_env_int(const char *name, int def_val) noexcept {
  const char *env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') return def_val;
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
    if (v < 0) {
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
  const auto [b, e] =
      chunk_bounds(static_cast<int64_t>(n), omp_get_thread_num(),
                   omp_get_num_threads());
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
  if (count <= 0) return;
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
  if (n <= 0) return;
  const int64_t n_chunks = n / Tile;
  const int64_t n_vec = n_chunks * Tile;
  if (n_chunks > 0) {
    parallel_range(n_chunks, min_chunks_par, 0,
                   [&](int, int64_t c0, int64_t c1) {
                     for (int64_t c = c0; c < c1; ++c) tile_fn(c * Tile);
                   });
  }
  for (int64_t i = n_vec; i < n; ++i) tail_fn(i);
}

/*----------------------------------------------------------------------------*/
/* 64-Byte Aligned RAII Heap Buffer                                           */
/*----------------------------------------------------------------------------*/
template <class T> class AlignedBuf {
public:
  AlignedBuf() = default;
  explicit AlignedBuf(size_t count, bool zero = false) noexcept {
    allocate(count, zero);
  }
  ~AlignedBuf() { reset(); }
  AlignedBuf(const AlignedBuf &) = delete;
  AlignedBuf &operator=(const AlignedBuf &) = delete;
  AlignedBuf(AlignedBuf &&o) noexcept
      : ptr_(std::exchange(o.ptr_, nullptr)), len_(std::exchange(o.len_, 0)) {}
  AlignedBuf &operator=(AlignedBuf &&o) noexcept {
    if (this != &o) {
      reset();
      ptr_ = std::exchange(o.ptr_, nullptr);
      len_ = std::exchange(o.len_, 0);
    }
    return *this;
  }

  void reset() noexcept {
    std::free(ptr_);
    ptr_ = nullptr;
    len_ = 0;
  }

  bool allocate(size_t count, bool zero = false) noexcept {
    reset();
    const size_t n = count > 0 ? count : 1;
    const size_t bytes = ((n * sizeof(T) + 63U) / 64U) * 64U;
    ptr_ = static_cast<T *>(std::aligned_alloc(64, bytes));
    if (!ptr_) return false;
    len_ = count;
    if (zero) std::memset(ptr_, 0, bytes);
    return true;
  }

  bool ensure(size_t count) noexcept {
    if (!ptr_ || len_ < count) return allocate(count, false);
    return true;
  }

  T &operator[](size_t idx) noexcept { return ptr_[idx]; }
  const T &operator[](size_t idx) const noexcept { return ptr_[idx]; }
  T *data() noexcept { return ptr_; }
  const T *data() const noexcept { return ptr_; }
  size_t size() const noexcept { return len_; }
  explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
  T *ptr_ = nullptr;
  size_t len_ = 0;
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

#if defined(__FFTW3)
/*----------------------------------------------------------------------------*/
/* FFTW3 RAII Buffer, Plan, & Thread-Count Guard                              */
/*----------------------------------------------------------------------------*/
template <class T> class FftwBuffer {
public:
  FftwBuffer() = default;
  ~FftwBuffer() { reset(); }
  FftwBuffer(const FftwBuffer &) = delete;
  FftwBuffer &operator=(const FftwBuffer &) = delete;
  FftwBuffer(FftwBuffer &&o) noexcept
      : ptr_(std::exchange(o.ptr_, nullptr)), len_(std::exchange(o.len_, 0)) {}
  FftwBuffer &operator=(FftwBuffer &&o) noexcept {
    if (this != &o) {
      reset();
      ptr_ = std::exchange(o.ptr_, nullptr);
      len_ = std::exchange(o.len_, 0);
    }
    return *this;
  }

  void reset() noexcept {
    if (ptr_) fftw_free(ptr_);
    ptr_ = nullptr;
    len_ = 0;
  }

  void allocate(size_t count, bool zero = false) noexcept {
    reset();
    const size_t n = count > 0 ? count : 1;
    ptr_ = static_cast<T *>(fftw_malloc(n * sizeof(T)));
    len_ = ptr_ ? count : 0;
    if (ptr_ && zero) std::memset(ptr_, 0, n * sizeof(T));
  }

  void ensure(size_t count) noexcept {
    if (!ptr_ || len_ < count) allocate(count, false);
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
    if (plan_) fftw_destroy_plan(plan_);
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
#if (defined(CP2K_PW_HAVE_FFTW_THREADS) || defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS)) && defined(_OPENMP)
    if (saved_nth_ > 1) fftw_plan_with_nthreads(1);
#endif
  }
  ~FftwSingleThreadGuard() {
#if (defined(CP2K_PW_HAVE_FFTW_THREADS) || defined(CP2K_MLIR_PW_HAVE_FFTW_THREADS)) && defined(_OPENMP)
    if (saved_nth_ > 1) fftw_plan_with_nthreads(saved_nth_);
#endif
  }
  FftwSingleThreadGuard(const FftwSingleThreadGuard &) = delete;
  FftwSingleThreadGuard &operator=(const FftwSingleThreadGuard &) = delete;

private:
  int saved_nth_ = 1;
};
#endif /* __FFTW3 */

} // namespace cp2k::hpc

#endif /* CP2K_HPC_RUNTIME_HPP */
