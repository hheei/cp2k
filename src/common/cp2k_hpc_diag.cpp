/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Runtime Diagnostics & Accelerated Workspace Memory Summary Formatter      */
/*----------------------------------------------------------------------------*/
#include "cp2k_hpc_runtime.hpp"
#include "cp2k_mlir_kernels_abi.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace {

/* Return OS process peak RSS (ru_maxrss) in bytes, or 0 if unavailable. */
double query_process_peak_rss_bytes() noexcept {
#if defined(__unix__) || defined(__APPLE__)
  struct rusage ru {};
  if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
#if defined(__APPLE__)
    return static_cast<double>(ru.ru_maxrss);
#else
    return static_cast<double>(ru.ru_maxrss) * 1024.0;
#endif
  }
#endif
  return 0.0;
}

/* Return OS process current RSS in bytes via /proc/self/statm on Linux, or 0. */
double query_process_cur_rss_bytes() noexcept {
#if defined(__linux__)
  if (std::FILE *fp = std::fopen("/proc/self/statm", "r")) {
    unsigned long size_pages = 0;
    unsigned long resident_pages = 0;
    const int n = std::fscanf(fp, "%lu %lu", &size_pages, &resident_pages);
    std::fclose(fp);
    if (n == 2 && resident_pages > 0) {
      const long page_sz = sysconf(_SC_PAGESIZE);
      if (page_sz > 0) {
        return static_cast<double>(resident_pages) *
               static_cast<double>(page_sz);
      }
    }
  }
#endif
  return 0.0;
}

class StrBuf {
public:
  StrBuf(char *data, int cap) noexcept : data_(data), cap_(cap) {
    if (data_ && cap_ > 0)
      data_[0] = '\0';
  }

  void appendf(const char *fmt, ...) noexcept {
    if (!data_ || pos_ >= cap_ - 1)
      return;
    va_list ap;
    va_start(ap, fmt);
    const int n =
        std::vsnprintf(data_ + pos_, static_cast<size_t>(cap_ - pos_), fmt, ap);
    va_end(ap);
    if (n > 0) {
      pos_ += (n < cap_ - pos_) ? n : (cap_ - 1 - pos_);
    }
  }

  int length() const noexcept { return pos_; }

private:
  char *data_;
  int cap_;
  int pos_ = 0;
};

/* Rank-0 startup hints for user-controlled runtime settings that silently cost
 * performance. Evaluated once at startup and written to the CP2K output unit
 * only (never stderr, never on hot paths). */
void append_runtime_advice(StrBuf &out, int mpi_ranks,
                           int omp_threads) noexcept {
  if (mpi_ranks > 1 || omp_threads > 1) {
    for (const char *var : {"OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"}) {
      const int nblas = cp2k::hpc::parse_env_int(var, 0);
      if (nblas > 1) {
        out.appendf("MLIR| Advice: %s=%d with MPI=%d x OMP=%d oversubscribes "
                    "cores; set %s=1\n",
                    var, nblas, mpi_ranks, omp_threads, var);
      }
    }
  }
  if (omp_threads > 1) {
    const char *bind = std::getenv("OMP_PROC_BIND");
    if (bind == nullptr || bind[0] == '\0') {
      out.appendf("MLIR| Advice: OMP_PROC_BIND unset with OMP=%d; set "
                  "OMP_PROC_BIND=close OMP_PLACES=cores\n",
                  omp_threads);
    }
  }
}

} // namespace

extern "C" {

int cp2k_mlir_format_startup_summary(int mpi_ranks, int omp_threads, char *buf,
                                     int buf_len) {
  StrBuf out(buf, buf_len);

  const int grid_mode = cp2k::hpc::parse_env_int("CP2K_MLIR_GRID", 7);
  const int xc_on = cp2k::hpc::parse_env_int("CP2K_MLIR_XC", 1) != 0;
  const int pw_on = cp2k::hpc::parse_env_int("CP2K_MLIR_PW", 1) != 0;
  const int pw_half = cp2k::hpc::parse_env_int("CP2K_MLIR_PW_HALF", 1) != 0;
  const int pw_ray_xc = cp2k::hpc::parse_env_int("CP2K_MLIR_PW_RAY_XC", 1) != 0;
  const int vdw_on = cp2k::hpc::parse_env_int("CP2K_MLIR_VDW", 1) != 0;
  const int vdw_batch = cp2k::hpc::parse_env_int("CP2K_VDW_BATCH", 2);
  const int ot_on = cp2k::hpc::parse_env_int("CP2K_MLIR_OT", 1) != 0;
  const int core_on = cp2k::hpc::parse_env_int("CP2K_MLIR_CORE", 1) != 0;

  char grid_desc[32];
  if (grid_mode != 0)
    std::snprintf(grid_desc, sizeof(grid_desc), "MLIR (mode=%d)", grid_mode);
  else
    std::snprintf(grid_desc, sizeof(grid_desc), "fallback (CP2K)");

  const char *pw_desc = "fallback (CP2K)";
  if (pw_on) {
    if (pw_half && pw_ray_xc)
      pw_desc = "Half-Z + Ray-XC";
    else if (pw_half)
      pw_desc = "Half-Z FFT";
    else
      pw_desc = "Full-Z FFT";
  }

  char vdw_desc[32];
  if (vdw_on)
    std::snprintf(vdw_desc, sizeof(vdw_desc), "MLIR (batch=%d)", vdw_batch);
  else
    std::snprintf(vdw_desc, sizeof(vdw_desc), "fallback (CP2K)");

  out.appendf("MLIR| Accelerated Subsystems (target=%s, mcpu=%s, MPI=%d, "
              "OMP=%d)\n",
              CP2K_MLIR_COMPILED_TARGET, CP2K_MLIR_COMPILED_MCPU, mpi_ranks,
              omp_threads);
  out.appendf("MLIR|   Grid     : %-20s  XC       : %s\n", grid_desc,
              xc_on ? "MLIR (PBE + LibXC)" : "fallback (CP2K)");
  out.appendf("MLIR|   PW/FFT   : %-20s  vdW      : %s\n", pw_desc, vdw_desc);
  out.appendf("MLIR|   OT       : %-20s  Core PP  : %s\n",
              ot_on ? "1D row-slab" : "fallback (CP2K)",
              core_on ? "C++20 Vec8 / MLIR" : "fallback (CP2K)");
  append_runtime_advice(out, mpi_ranks, omp_threads);
  return out.length();
}

int cp2k_mlir_mem_stats_active(void) {
  return cp2k::hpc::mem_stats_enabled() ? 1 : 0;
}

void cp2k_mlir_query_rank_mem_bytes(double out_bytes[4]) {
  if (!out_bytes)
    return;
  auto &d = cp2k::hpc::runtime_diag();
  out_bytes[0] =
      static_cast<double>(d.mem_total_peak.load(std::memory_order_relaxed));
  out_bytes[1] =
      static_cast<double>(d.mem_total_cur.load(std::memory_order_relaxed));
  out_bytes[2] = query_process_peak_rss_bytes();
  out_bytes[3] = query_process_cur_rss_bytes();
}

int cp2k_mlir_format_finalize_summary(int mpi_ranks, const double *rank0_bytes,
                                      const double *min_bytes,
                                      const double *max_bytes,
                                      const double *sum_bytes, char *buf,
                                      int buf_len) {
  auto &d = cp2k::hpc::runtime_diag();
  const bool want_diag = cp2k::hpc::diag_enabled();
  const bool want_mem = cp2k::hpc::mem_stats_enabled();
  if (!want_diag && !want_mem)
    return 0;

  StrBuf out(buf, buf_len);

  if (want_diag) {
    out.appendf("MLIR| Runtime Dispatch & Fallback Diagnostics (rank 0)\n");

    const uint64_t gmc_a = d.grid_mc_accel.load(std::memory_order_relaxed);
    const uint64_t gmc_fb = d.grid_mc_fb_l.load(std::memory_order_relaxed);
    const uint64_t gmc_tot = gmc_a + gmc_fb;
    if (gmc_tot > 0) {
      const double pct = 100.0 * static_cast<double>(gmc_a) / gmc_tot;
      out.appendf("MLIR|   Grid move_cnt  : %5.1f%% accel (%llu/%llu)", pct,
                  static_cast<unsigned long long>(gmc_a),
                  static_cast<unsigned long long>(gmc_tot));
      if (gmc_fb > 0) {
        out.appendf("  [fallback: l>4=%llu]",
                    static_cast<unsigned long long>(gmc_fb));
      }
      out.appendf("\n");
    }

    const uint64_t gc_a = d.grid_col_accel.load(std::memory_order_relaxed);
    const uint64_t gc_lp = d.grid_col_fb_lp.load(std::memory_order_relaxed);
    const uint64_t gc_dis =
        d.grid_col_fb_disabled.load(std::memory_order_relaxed);
    const uint64_t gc_tot = gc_a + gc_lp + gc_dis;
    if (gc_tot > 0) {
      const double pct = 100.0 * static_cast<double>(gc_a) / gc_tot;
      out.appendf("MLIR|   Grid collocate : %5.1f%% accel (%llu/%llu)", pct,
                  static_cast<unsigned long long>(gc_a),
                  static_cast<unsigned long long>(gc_tot));
      if (gc_lp > 0 || gc_dis > 0) {
        out.appendf("  [fallback: lp>5=%llu, disabled=%llu]",
                    static_cast<unsigned long long>(gc_lp),
                    static_cast<unsigned long long>(gc_dis));
      }
      out.appendf("\n");
    }

    const uint64_t gi_a = d.grid_int_accel.load(std::memory_order_relaxed);
    const uint64_t gi_lp = d.grid_int_fb_lp.load(std::memory_order_relaxed);
    const uint64_t gi_dis =
        d.grid_int_fb_disabled.load(std::memory_order_relaxed);
    const uint64_t gi_tot = gi_a + gi_lp + gi_dis;
    if (gi_tot > 0) {
      const double pct = 100.0 * static_cast<double>(gi_a) / gi_tot;
      out.appendf("MLIR|   Grid integrate : %5.1f%% accel (%llu/%llu)", pct,
                  static_cast<unsigned long long>(gi_a),
                  static_cast<unsigned long long>(gi_tot));
      if (gi_lp > 0 || gi_dis > 0) {
        out.appendf("  [fallback: lp>6=%llu, disabled=%llu]",
                    static_cast<unsigned long long>(gi_lp),
                    static_cast<unsigned long long>(gi_dis));
      }
      out.appendf("\n");
    }

    const uint64_t pw_h = d.pw_half_calls.load(std::memory_order_relaxed);
    const uint64_t pw_f = d.pw_full_calls.load(std::memory_order_relaxed);
    const uint64_t pw_rx = d.pw_ray_xc_calls.load(std::memory_order_relaxed);
    if (pw_h + pw_f + pw_rx > 0) {
      out.appendf("MLIR|   PW/FFT         : half-Z=%llu  full-Z=%llu  "
                  "ray-XC=%llu\n",
                  static_cast<unsigned long long>(pw_h),
                  static_cast<unsigned long long>(pw_f),
                  static_cast<unsigned long long>(pw_rx));
    }

    const uint64_t ot_p = d.ot_diis_pulay_calls.load(std::memory_order_relaxed);
    const uint64_t ot_q =
        d.ot_diis_qr_fallbacks.load(std::memory_order_relaxed);
    if (ot_p + ot_q > 0) {
      out.appendf("MLIR|   OT solvers     : Pulay-DIIS=%llu  QR-DIIS-fb=%llu\n",
                  static_cast<unsigned long long>(ot_p),
                  static_cast<unsigned long long>(ot_q));
    }

    const uint64_t xc_p = d.xc_pbe_calls.load(std::memory_order_relaxed);
    const uint64_t xc_l = d.xc_libxc_calls.load(std::memory_order_relaxed);
    const uint64_t vw_e = d.vdw_energy_calls.load(std::memory_order_relaxed);
    const uint64_t vw_q = d.vdw_q0_calls.load(std::memory_order_relaxed);
    const uint64_t cp_l = d.core_ppl_calls.load(std::memory_order_relaxed);
    const uint64_t cp_n = d.core_ppnl_calls.load(std::memory_order_relaxed);
    if (xc_p + xc_l + vw_e + vw_q + cp_l + cp_n > 0) {
      out.appendf("MLIR|   Kernels        : PBE=%llu  LibXC=%llu  vdW-E=%llu  "
                  "vdW-q0=%llu  PPL=%llu  PPNL=%llu\n",
                  static_cast<unsigned long long>(xc_p),
                  static_cast<unsigned long long>(xc_l),
                  static_cast<unsigned long long>(vw_e),
                  static_cast<unsigned long long>(vw_q),
                  static_cast<unsigned long long>(cp_l),
                  static_cast<unsigned long long>(cp_n));
    }
  }

  if (want_mem) {
    constexpr double kInvMiB = 1.0 / (1024.0 * 1024.0);
    double local_fallback[4] = {0.0, 0.0, 0.0, 0.0};
    if (!rank0_bytes) {
      cp2k_mlir_query_rank_mem_bytes(local_fallback);
      rank0_bytes = local_fallback;
    }
    const double r0_ws_pk = rank0_bytes[0] * kInvMiB;
    const double r0_ws_cur = rank0_bytes[1] * kInvMiB;
    const double r0_rss_pk = rank0_bytes[2] * kInvMiB;
    const double r0_rss_cur = rank0_bytes[3] * kInvMiB;

    out.appendf("MLIR| Memory Accounting (tracked C++/MLIR workspaces are a "
                "subset of OS process RSS)\n");
    out.appendf("MLIR|   Rank 0 tracked workspace : peak=%8.2f MiB  "
                "(live=%7.2f MiB)\n",
                r0_ws_pk, r0_ws_cur);
    if (r0_rss_pk > 0.0 || r0_rss_cur > 0.0) {
      if (r0_rss_cur > 0.0) {
        out.appendf("MLIR|   Rank 0 process RSS (OS)  : peak=%8.2f MiB  "
                    "(cur =%7.2f MiB)\n",
                    r0_rss_pk, r0_rss_cur);
      } else {
        out.appendf("MLIR|   Rank 0 process RSS (OS)  : peak=%8.2f MiB\n",
                    r0_rss_pk);
      }
    }
    if (mpi_ranks > 1 && min_bytes && max_bytes && sum_bytes) {
      const double inv_n = 1.0 / static_cast<double>(mpi_ranks);
      out.appendf("MLIR|   All ranks (%d) ws peak   : min=%7.2f  avg=%7.2f  "
                  "max=%7.2f  sum=%8.2f MiB\n",
                  mpi_ranks, min_bytes[0] * kInvMiB,
                  sum_bytes[0] * inv_n * kInvMiB, max_bytes[0] * kInvMiB,
                  sum_bytes[0] * kInvMiB);
      if (max_bytes[2] > 0.0) {
        out.appendf("MLIR|   All ranks (%d) OS RSS pk : min=%7.2f  avg=%7.2f  "
                    "max=%7.2f  sum=%8.2f MiB\n",
                    mpi_ranks, min_bytes[2] * kInvMiB,
                    sum_bytes[2] * inv_n * kInvMiB, max_bytes[2] * kInvMiB,
                    sum_bytes[2] * kInvMiB);
      }
    }
    bool printed_header = false;
    for (size_t i = 0; i < cp2k::hpc::RuntimeDiag::kNumTags; ++i) {
      const int64_t pk = d.mem_peak[i].load(std::memory_order_relaxed);
      if (pk <= 0)
        continue;
      if (!printed_header) {
        out.appendf("MLIR|   Rank 0 workspace breakdown:\n");
        printed_header = true;
      }
      const int64_t cur = d.mem_cur[i].load(std::memory_order_relaxed);
      out.appendf("MLIR|     %-18s : peak=%8.2f MiB  (live=%7.2f MiB)\n",
                  cp2k::hpc::mem_tag_name(static_cast<cp2k::hpc::MemTag>(i)),
                  static_cast<double>(pk) * kInvMiB,
                  static_cast<double>(cur) * kInvMiB);
    }
  }

  d.reset_counters();
  return out.length();
}

} // extern "C"
