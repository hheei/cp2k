#ifndef CP2K_QS_CDFT_BECKE_CACHE_HPP
#define CP2K_QS_CDFT_BECKE_CACHE_HPP

#include "qs_cdft_becke_kernels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

struct cp2k_hpc_becke_charge_cache {
  int64_t ngrid = 0;
  int32_t ncatom = 0;
  // Row-per-active-point CSR-free flat representation:
  // Each active point stores point_idx[p], run_len[p] non-zero entries
  // (or dense catom subset): catom[e] and weight[e] for e in [run_off, run_off + run_len).
  std::vector<int64_t> point_idx;
  std::vector<uint32_t> point_offsets;
  std::vector<int32_t> catom_idx;
  std::vector<double> weights;
};

namespace cp2k_becke_internal {

inline bool checked_mul_size(size_t a, size_t b, size_t &out) {
  if (a == 0 || b == 0) {
    out = 0;
    return true;
  }
  if (a > std::numeric_limits<size_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

inline size_t compute_sparse_cache_cap(int32_t ncatom, size_t ngrid) {
  constexpr size_t kHardMaxCacheEntries = 16ULL * 1024ULL * 1024ULL;
  if (ncatom <= 0 || ngrid == 0) {
    return 0;
  }
  size_t dense_entries = 0;
  if (!checked_mul_size(static_cast<size_t>(ncatom), ngrid, dense_entries)) {
    return kHardMaxCacheEntries;
  }
  return std::min(kHardMaxCacheEntries, dense_entries / 4);
}

struct ThreadSparseBuffer {
  std::vector<int64_t> point_idx;
  std::vector<uint32_t> point_counts;
  std::vector<int32_t> catom_idx;
  std::vector<double> weights;

  void reserve_initial(size_t pts) {
    point_idx.reserve(pts);
    point_counts.reserve(pts);
  }
};

struct SparseCacheCollector {
  int32_t ncatom = 0;
  size_t ngrid = 0;
  size_t max_entries = 0;
  std::atomic<size_t> total_entries{0};
  std::atomic<bool> aborted{false};
  std::vector<ThreadSparseBuffer> per_thread;

  void init(int32_t ncatom_in, size_t ngrid_in, int max_threads) {
    ncatom = ncatom_in;
    ngrid = ngrid_in;
    max_entries = compute_sparse_cache_cap(ncatom_in, ngrid_in);
    total_entries.store(0, std::memory_order_relaxed);
    aborted.store(false, std::memory_order_relaxed);
    per_thread.resize(static_cast<size_t>(std::max(1, max_threads)));
  }

  // Append active point (with already-normalized catom weights) into thread buffer.
  void append_point(int tid, int64_t gidx, const double *catom_weights) {
    if (aborted.load(std::memory_order_relaxed)) {
      return;
    }
    uint32_t nnz_pt = 0;
    for (int32_t m = 0; m < ncatom; ++m) {
      if (catom_weights[m] != 0.0) {
        ++nnz_pt;
      }
    }
    if (nnz_pt == 0) {
      return;
    }
    const size_t new_total =
        total_entries.fetch_add(nnz_pt, std::memory_order_relaxed) + nnz_pt;
    if (new_total > max_entries) {
      aborted.store(true, std::memory_order_relaxed);
      return;
    }
    ThreadSparseBuffer &buf = per_thread[static_cast<size_t>(tid)];
    buf.point_idx.push_back(gidx);
    buf.point_counts.push_back(nnz_pt);
    for (int32_t m = 0; m < ncatom; ++m) {
      if (catom_weights[m] != 0.0) {
        buf.catom_idx.push_back(m);
        buf.weights.push_back(catom_weights[m]);
      }
    }
  }

  // Finalize sparse cache; returns nullptr cleanly if aborted due to entry budget.
  cp2k_hpc_becke_charge_cache *finalize() const {
    if (aborted.load(std::memory_order_relaxed)) {
      return nullptr;
    }
    size_t npts = 0;
    size_t nnz = 0;
    for (const auto &buf : per_thread) {
      npts += buf.point_idx.size();
      nnz += buf.weights.size();
    }
    if (nnz > max_entries) {
      return nullptr;
    }
    auto *cache = new cp2k_hpc_becke_charge_cache();
    cache->ngrid = static_cast<int64_t>(ngrid);
    cache->ncatom = ncatom;
    cache->point_idx.resize(npts);
    cache->point_offsets.resize(npts + 1);
    cache->catom_idx.resize(nnz);
    cache->weights.resize(nnz);
    size_t p_off = 0;
    size_t e_off = 0;
    for (const auto &buf : per_thread) {
      const size_t bnpts = buf.point_idx.size();
      const size_t bnnz = buf.weights.size();
      for (size_t i = 0; i < bnpts; ++i) {
        cache->point_idx[p_off + i] = buf.point_idx[i];
        cache->point_offsets[p_off + i] = static_cast<uint32_t>(e_off);
        e_off += buf.point_counts[i];
      }
      if (bnnz > 0) {
        const size_t dst_e = e_off - bnnz;
        std::copy(buf.catom_idx.begin(), buf.catom_idx.end(),
                  cache->catom_idx.begin() + static_cast<ptrdiff_t>(dst_e));
        std::copy(buf.weights.begin(), buf.weights.end(),
                  cache->weights.begin() + static_cast<ptrdiff_t>(dst_e));
      }
      p_off += bnpts;
    }
    cache->point_offsets[npts] = static_cast<uint32_t>(nnz);
    return cache;
  }
};

inline int32_t eval_charges_from_cache(
    const cp2k_hpc_becke_charge_cache *cache, int64_t ngrid, int32_t ncatom,
    int32_t nspins, double dvol, const double *rho_alpha,
    const double *rho_beta, double *charges_out) {
  if (!cache || ngrid < 0 || cache->ngrid != ngrid || ncatom <= 0 ||
      cache->ncatom != ncatom || (nspins != 1 && nspins != 2) ||
      !std::isfinite(dvol) || dvol < 0.0 || !rho_alpha ||
      (nspins == 2 && !rho_beta) || !charges_out) {
    return -1;
  }

  const size_t total_out = static_cast<size_t>(nspins) * ncatom;
  std::fill(charges_out, charges_out + total_out, 0.0);

  const size_t npts = cache->point_idx.size();
  if (npts == 0) {
    return 0;
  }

#ifdef _OPENMP
  const int max_threads = std::max(1, omp_get_max_threads());
#else
  const int max_threads = 1;
#endif
  std::vector<double> tls_q(static_cast<size_t>(max_threads) * total_out, 0.0);

  if (nspins == 1) {
#ifdef _OPENMP
#pragma omp parallel default(none)                                              \
    shared(cache, npts, rho_alpha, ncatom, total_out, tls_q)
#endif
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double *lq = tls_q.data() + static_cast<size_t>(tid) * total_out;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (size_t p = 0; p < npts; ++p) {
        const int64_t gidx = cache->point_idx[p];
        const double ra = rho_alpha[gidx];
        const uint32_t beg = cache->point_offsets[p];
        const uint32_t end = cache->point_offsets[p + 1];
        for (uint32_t e = beg; e < end; ++e) {
          lq[cache->catom_idx[e]] += cache->weights[e] * ra;
        }
      }
    }
  } else {
#ifdef _OPENMP
#pragma omp parallel default(none)                                              \
    shared(cache, npts, rho_alpha, rho_beta, ncatom, total_out, tls_q)
#endif
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double *lq = tls_q.data() + static_cast<size_t>(tid) * total_out;
      double *lqb = lq + ncatom;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (size_t p = 0; p < npts; ++p) {
        const int64_t gidx = cache->point_idx[p];
        const double ra = rho_alpha[gidx];
        const double rb = rho_beta[gidx];
        const uint32_t beg = cache->point_offsets[p];
        const uint32_t end = cache->point_offsets[p + 1];
        for (uint32_t e = beg; e < end; ++e) {
          const int32_t m = cache->catom_idx[e];
          const double w = cache->weights[e];
          lq[m] += w * ra;
          lqb[m] += w * rb;
        }
      }
    }
  }

  for (int t = 0; t < max_threads; ++t) {
    const double *lq = tls_q.data() + static_cast<size_t>(t) * total_out;
    for (size_t k = 0; k < total_out; ++k) {
      charges_out[k] += lq[k];
    }
  }
  for (size_t k = 0; k < total_out; ++k) {
    charges_out[k] *= dvol;
  }
  return 0;
}

} // namespace cp2k_becke_internal

#endif // CP2K_QS_CDFT_BECKE_CACHE_HPP
