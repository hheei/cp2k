/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Factorized Core PPNL Contraction & Force Kernels (Zero MLIR Dependency)   */
/*  - Computes PB = P*B and PA = P^T*A once (3x fewer FLOPs vs 6x MATMUL)     */
/*  - Zero heap allocation on small blocks; explicit TLS fallback otherwise   */
/*----------------------------------------------------------------------------*/
#include "../common/cp2k_hpc_runtime.hpp"
#include "cp2k_core_pp_c_api.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct PpnlScratch {
  std::vector<double> pb_pa;

  static PpnlScratch &tls() {
    thread_local PpnlScratch ws;
    return ws;
  }
};

} // namespace

extern "C" {

void cp2k_mlir_core_ppnl_h_accum(int32_t na, int32_t nb, int32_t np,
                                 int32_t swap_ab, const double *acint0,
                                 int32_t ld_ac, const double *achint0,
                                 int32_t ld_ach, const double *bcint0,
                                 int32_t ld_bc, const double *bchint0,
                                 int32_t ld_bch, double *h_loc, int32_t ld_h) {
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().core_ppnl_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  if (swap_ab == 0) {
    /* h_loc(na, nb) += achint0(na, np) * bcint0(nb, np)^T */
    for (int32_t p = 0; p < np; ++p) {
      const double *a_col = achint0 + static_cast<int64_t>(p) * ld_ach;
      const double *b_col = bcint0 + static_cast<int64_t>(p) * ld_bc;
      for (int32_t j = 0; j < nb; ++j) {
        const double bj = b_col[j];
        double *h_col = h_loc + static_cast<int64_t>(j) * ld_h;
        for (int32_t i = 0; i < na; ++i)
          h_col[i] += a_col[i] * bj;
      }
    }
  } else {
    /* h_loc(nb, na) += bchint0(nb, np) * acint0(na, np)^T */
    for (int32_t p = 0; p < np; ++p) {
      const double *b_col = bchint0 + static_cast<int64_t>(p) * ld_bch;
      const double *a_col = acint0 + static_cast<int64_t>(p) * ld_ac;
      for (int32_t i = 0; i < na; ++i) {
        const double ai = a_col[i];
        double *h_col = h_loc + static_cast<int64_t>(i) * ld_h;
        for (int32_t j = 0; j < nb; ++j)
          h_col[j] += b_col[j] * ai;
      }
    }
  }
}

void cp2k_mlir_core_ppnl_forces(int32_t na, int32_t nb, int32_t np,
                                int32_t swap_ab, const double *p_block,
                                int32_t ld_p, const double *acint,
                                int32_t ld_ac1, int32_t ld_ac2,
                                const double *achint0, int32_t ld_ach,
                                const double *bcint, int32_t ld_bc1,
                                int32_t ld_bc2, const double *bchint0,
                                int32_t ld_bch, double *fa, double *fb) {
  const size_t need = static_cast<size_t>(na + nb) * static_cast<size_t>(np);
  double stack_buf[512];
  double *buf = stack_buf;
  if (need > 512) {
    auto &ws = PpnlScratch::tls();
    if (ws.pb_pa.size() < need)
      ws.pb_pa.resize(need);
    buf = ws.pb_pa.data();
  }
  double *pb = buf;                                 /* na x np */
  double *pa = buf + static_cast<int64_t>(na) * np; /* nb x np */
  std::memset(buf, 0, need * sizeof(double));

  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().core_ppnl_calls.fetch_add(
        1, std::memory_order_relaxed);
  }
  if (swap_ab == 0) {
    /* p_block is (na, nb) column-major:
     * PB(i, p) = sum_j P(i, j) * bchint0(j, p)
     * PA(j, p) = sum_i P(i, j) * achint0(i, p) */
    for (int32_t p = 0; p < np; ++p) {
      double *pb_col = pb + static_cast<int64_t>(p) * na;
      double *pa_col = pa + static_cast<int64_t>(p) * nb;
      const double *b0 = bchint0 + static_cast<int64_t>(p) * ld_bch;
      const double *a0 = achint0 + static_cast<int64_t>(p) * ld_ach;
      for (int32_t j = 0; j < nb; ++j) {
        const double *p_col = p_block + static_cast<int64_t>(j) * ld_p;
        const double bj = b0[j];
        double dot_a = 0.0;
        for (int32_t i = 0; i < na; ++i) {
          const double pij = p_col[i];
          pb_col[i] += pij * bj;
          dot_a += pij * a0[i];
        }
        pa_col[j] = dot_a;
      }
    }
  } else {
    /* p_block is (nb, na) column-major:
     * PB(i, p) = sum_j P(j, i) * bchint0(j, p)
     * PA(j, p) = sum_i P(j, i) * achint0(i, p) */
    for (int32_t p = 0; p < np; ++p) {
      double *pb_col = pb + static_cast<int64_t>(p) * na;
      double *pa_col = pa + static_cast<int64_t>(p) * nb;
      const double *b0 = bchint0 + static_cast<int64_t>(p) * ld_bch;
      const double *a0 = achint0 + static_cast<int64_t>(p) * ld_ach;
      for (int32_t i = 0; i < na; ++i) {
        const double *p_col = p_block + static_cast<int64_t>(i) * ld_p;
        const double ai = a0[i];
        double dot_b = 0.0;
        for (int32_t j = 0; j < nb; ++j) {
          const double pji = p_col[j];
          dot_b += pji * b0[j];
          pa_col[j] += pji * ai;
        }
        pb_col[i] = dot_b;
      }
    }
  }

  const int64_t ac_plane = static_cast<int64_t>(ld_ac1) * ld_ac2;
  const int64_t bc_plane = static_cast<int64_t>(ld_bc1) * ld_bc2;
  for (int d = 0; d < 3; ++d) {
    const double *ac_d = acint + static_cast<int64_t>(d + 1) * ac_plane;
    const double *bc_d = bcint + static_cast<int64_t>(d + 1) * bc_plane;
    double sa = 0.0, sb = 0.0;
    for (int32_t p = 0; p < np; ++p) {
      const double *ac_col = ac_d + static_cast<int64_t>(p) * ld_ac1;
      const double *pb_col = pb + static_cast<int64_t>(p) * na;
      for (int32_t i = 0; i < na; ++i)
        sa += ac_col[i] * pb_col[i];
      const double *bc_col = bc_d + static_cast<int64_t>(p) * ld_bc1;
      const double *pa_col = pa + static_cast<int64_t>(p) * nb;
      for (int32_t j = 0; j < nb; ++j)
        sb += bc_col[j] * pa_col[j];
    }
    fa[d] = sa;
    fb[d] = sb;
  }
}

} // extern "C"
