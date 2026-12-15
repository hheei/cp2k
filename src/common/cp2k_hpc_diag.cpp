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

namespace {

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
  return out.length();
}

int cp2k_mlir_format_finalize_summary(char *buf, int buf_len) {
  auto &d = cp2k::hpc::runtime_diag();
  const bool want_diag = cp2k::hpc::diag_enabled();
  const bool want_mem = cp2k::hpc::mem_stats_enabled();
  if (!want_diag && !want_mem)
    return 0;

  StrBuf out(buf, buf_len);

  if (want_diag) {
    out.appendf("MLIR| Runtime Dispatch & Fallback Diagnostics (rank 0)\n");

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

    const uint64_t ot_s = d.ot_schulz_calls.load(std::memory_order_relaxed);
    const uint64_t ot_c = d.ot_cholesky_calls.load(std::memory_order_relaxed);
    const uint64_t ot_p = d.ot_diis_pulay_calls.load(std::memory_order_relaxed);
    const uint64_t ot_q =
        d.ot_diis_qr_fallbacks.load(std::memory_order_relaxed);
    if (ot_s + ot_c + ot_p + ot_q > 0) {
      out.appendf("MLIR|   OT solvers     : Schulz=%llu  Cholesky=%llu  "
                  "Pulay-DIIS=%llu  QR-DIIS-fb=%llu\n",
                  static_cast<unsigned long long>(ot_s),
                  static_cast<unsigned long long>(ot_c),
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
    const int64_t tot_pk = d.mem_total_peak.load(std::memory_order_relaxed);
    const int64_t tot_cur = d.mem_total_cur.load(std::memory_order_relaxed);
    out.appendf("MLIR| Accelerated Workspace Summary (rank 0, tracked "
                "peak=%.2f MiB, live=%.2f MiB)\n",
                static_cast<double>(tot_pk) * kInvMiB,
                static_cast<double>(tot_cur) * kInvMiB);
    for (size_t i = 0; i < cp2k::hpc::RuntimeDiag::kNumTags; ++i) {
      const int64_t pk = d.mem_peak[i].load(std::memory_order_relaxed);
      if (pk <= 0)
        continue;
      const int64_t cur = d.mem_cur[i].load(std::memory_order_relaxed);
      out.appendf("MLIR|   %-18s : peak=%8.2f MiB  (live=%7.2f MiB)\n",
                  cp2k::hpc::mem_tag_name(static_cast<cp2k::hpc::MemTag>(i)),
                  static_cast<double>(pk) * kInvMiB,
                  static_cast<double>(cur) * kInvMiB);
    }
  }

  d.reset_counters();
  return out.length();
}

} // extern "C"
