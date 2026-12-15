/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  8-Wide SIMD Primitive-Pair Batched Obara-Saika Core PPL Integral Engine   */
/*  - Backed by AOT MLIR core_ppl_aux_tile8                                   */
/*  - Lock-free CachedEnvFlag (eliminates 50,000+ std::getenv calls/step)     */
/*  - Stack workspace for mmax <= 6 (s/p/d + forces), explicit TLS fallback   */
/*----------------------------------------------------------------------------*/
#include "../common/cp2k_hpc_runtime.hpp"
#include "core_os_tables.hpp"
#include "cp2k_core_pp_c_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "cp2k_mlir_kernels_abi.h"

namespace {

using cp2k::aobasis::DerivInfo;
using cp2k::aobasis::FlatHrrStep;
using cp2k::aobasis::FlatVrrStep;
using cp2k::aobasis::kOsMaxL;
using cp2k::aobasis::kOsMaxM;
using cp2k::aobasis::ncoset;
using cp2k::aobasis::os_tables;
using cp2k::aobasis::OsTables;

constexpr int kBatch = CP2K_MLIR_CORE_PPL_BATCH;
static_assert(kBatch == 8);
constexpr double kPi = 3.141592653589793238462643383279502884197;

cp2k::hpc::CachedEnvFlag g_core_enabled("CP2K_MLIR_CORE", 1);

/* 64-byte-aligned 8-wide primitive-pair value tile. Passing Vec8 by value into
 * inner loops proves non-aliasing to GCC/Clang, generating portable full-width
 * SIMD (AVX-512 / AVX2 / SVE / NEON) with zero target-specific intrinsics. */
struct alignas(64) Vec8 {
  double d[kBatch];
};

inline void vec8_zero(Vec8 &dst) noexcept {
  for (int k = 0; k < kBatch; ++k)
    dst.d[k] = 0.0;
}

inline void vrr_step0_span(Vec8 p, Vec8 c, const Vec8 *s1, Vec8 *dst,
                           int m_cnt) noexcept {
  for (int m = 0; m < m_cnt; ++m) {
    const Vec8 a = s1[m];
    const Vec8 b = s1[m + 1];
    Vec8 r;
    for (int k = 0; k < kBatch; ++k)
      r.d[k] = p.d[k] * a.d[k] - c.d[k] * b.d[k];
    dst[m] = r;
  }
}

inline void vrr_step1_span(Vec8 p, Vec8 c, Vec8 aai, const Vec8 *s1,
                           const Vec8 *s2, Vec8 *dst, int m_cnt) noexcept {
  for (int m = 0; m < m_cnt; ++m) {
    const Vec8 a1 = s1[m];
    const Vec8 b1 = s1[m + 1];
    const Vec8 a2 = s2[m];
    const Vec8 b2 = s2[m + 1];
    Vec8 r;
    for (int k = 0; k < kBatch; ++k) {
      r.d[k] =
          p.d[k] * a1.d[k] - c.d[k] * b1.d[k] + aai.d[k] * (a2.d[k] - b2.d[k]);
    }
    dst[m] = r;
  }
}

inline void hrr_col_span(double abx, const std::array<uint16_t, 3> *iiap,
                         int ax, const Vec8 *src_col, Vec8 *dst_col,
                         int nca) noexcept {
  for (int ia = 0; ia < nca; ++ia) {
    const Vec8 a = src_col[iiap[ia][ax]];
    const Vec8 b = src_col[ia];
    Vec8 r;
    for (int k = 0; k < kBatch; ++k)
      r.d[k] = a.d[k] + abx * b.d[k];
    dst_col[ia] = r;
  }
}

struct ActivePair {
  int32_t ip;
  int32_t jp;
};

/* Explicit thread-local fallback workspace for high angular momentum (mmax > 6)
 */
struct PplWorkspace {
  std::vector<Vec8> vrr;
  std::vector<Vec8> hrr;

  static PplWorkspace &tls() {
    thread_local PplWorkspace ws;
    return ws;
  }
};

} // namespace

extern "C" {

int32_t cp2k_mlir_core_is_enabled(void) { return g_core_enabled.get() ? 1 : 0; }

int32_t cp2k_mlir_core_ppl_integral(
    int32_t la_max_set, int32_t la_min_set, int32_t npgfa, const double *rpgfa,
    const double *zeta, int32_t lb_max_set, int32_t lb_min_set, int32_t npgfb,
    const double *rpgfb, const double *zetb, int32_t nexp_ppl,
    const double *alpha_ppl, const int32_t *nct_ppl, const double *cexp_ppl,
    int32_t ld_cexp, double rpgfc, const double *rab, double dab,
    const double *rac, double dac, const double *rbc, double dbc, double *vab,
    int32_t ld_vab, int32_t do_force_a, int32_t do_force_b, const double *pab,
    int32_t ld_pab, double *force_a, double *force_b) {
  if (!g_core_enabled.get())
    return 0;

  const int da_max = do_force_a ? 1 : 0;
  const int db_max = do_force_b ? 1 : 0;
  const int la_max = la_max_set + da_max;
  const int lb_max = lb_max_set + db_max;
  /* First derivatives only require la+lb <= la_set+lb_set+1, never cross-deriv
   * +2 */
  const int mmax = la_max_set + lb_max_set + std::max(da_max, db_max);
  if (mmax > kOsMaxM || la_max > kOsMaxL || lb_max > kOsMaxL || nexp_ppl <= 0)
    return 0;
  for (int iexp = 0; iexp < nexp_ppl; ++iexp) {
    if (nct_ppl[iexp] <= 0 || nct_ppl[iexp] > 4)
      return 0;
  }

  if (do_force_a)
    force_a[0] = force_a[1] = force_a[2] = 0.0;
  if (do_force_b)
    force_b[0] = force_b[1] = force_b[2] = 0.0;
  if (cp2k::hpc::diag_enabled()) {
    cp2k::hpc::runtime_diag().core_ppl_calls.fetch_add(
        1, std::memory_order_relaxed);
  }

  /* Screen primitive pairs upfront */
  ActivePair stack_pairs[256];
  std::vector<ActivePair> heap_pairs;
  const int64_t max_pairs = static_cast<int64_t>(npgfa) * npgfb;
  ActivePair *pairs = stack_pairs;
  if (max_pairs > 256) {
    heap_pairs.resize(static_cast<size_t>(max_pairs));
    pairs = heap_pairs.data();
  }
  int32_t n_act = 0;
  for (int32_t ip = 0; ip < npgfa; ++ip) {
    if (rpgfa[ip] + rpgfc < dac)
      continue;
    for (int32_t jp = 0; jp < npgfb; ++jp) {
      if (rpgfb[jp] + rpgfc < dbc || rpgfa[ip] + rpgfb[jp] < dab)
        continue;
      pairs[n_act++] = {ip, jp};
    }
  }
  if (n_act == 0)
    return 1;

  const OsTables &tab = os_tables();
  const int ncoa_set = ncoset(la_max_set);
  const int ncob_set = ncoset(lb_max_set);
  const int ia_beg = ncoset(la_min_set - 1);
  const int ib_beg = ncoset(lb_min_set - 1);
  const double dab2 = dab * dab;

  /* Stack workspace for mmax <= 6 (s/p/d + forces), TLS otherwise */
  alignas(64) Vec8 vrr_stack[256];
  alignas(64) Vec8 hrr_stack[768];
  const int vrr_sz = tab.vrr_size[mmax];
  const int ncb_max = ncoset(lb_max);
  const int hrr_sz = (la_max > 0) ? (tab.hrr_col_off[mmax][ncb_max - 1] +
                                     ncoset(mmax - tab.shell_of[ncb_max - 1]))
                                  : 0;
  Vec8 *vrr = vrr_stack;
  Vec8 *hrr = hrr_stack;
  if (vrr_sz > 256 || hrr_sz > 768) {
    PplWorkspace &ws = PplWorkspace::tls();
    if (vrr_sz > 256) {
      if (static_cast<int>(ws.vrr.size()) < vrr_sz)
        ws.vrr.resize(vrr_sz);
      vrr = ws.vrr.data();
    }
    if (hrr_sz > 768) {
      if (static_cast<int>(ws.hrr.size()) < hrr_sz)
        ws.hrr.resize(hrr_sz);
      hrr = ws.hrr.data();
    }
  }

  double fa0 = 0.0, fa1 = 0.0, fa2 = 0.0;
  double fb0 = 0.0, fb1 = 0.0, fb2 = 0.0;

  /* Process 8 active primitive pairs simultaneously */
  for (int32_t b0 = 0; b0 < n_act; b0 += kBatch) {
    const int nb = std::min(kBatch, n_act - b0);
    alignas(64) double rho_a[kBatch], t_a[kBatch], sab_a[kBatch];
    alignas(64) double za_a[kBatch], zb_a[kBatch];
    Vec8 p_dir[3], pci_v[3], orho_v;

    for (int l = 0; l < kBatch; ++l) {
      const int idx = (l < nb) ? (b0 + l) : (b0 + nb - 1);
      const double za = zeta[pairs[idx].ip];
      const double zb = zetb[pairs[idx].jp];
      const double rho = za + zb;
      const double inv_rho = 1.0 / rho;
      za_a[l] = za;
      zb_a[l] = zb;
      rho_a[l] = rho;
      orho_v.d[l] = 0.5 * inv_rho;
      sab_a[l] = (za * zb * inv_rho) * dab2;
      const double px0 = -(za * rac[0] + zb * rbc[0]) * inv_rho;
      const double px1 = -(za * rac[1] + zb * rbc[1]) * inv_rho;
      const double px2 = -(za * rac[2] + zb * rbc[2]) * inv_rho;
      pci_v[0].d[l] = px0;
      pci_v[1].d[l] = px1;
      pci_v[2].d[l] = px2;
      t_a[l] = rho * (px0 * px0 + px1 * px1 + px2 * px2);
      const double sc = (la_max > 0) ? (zb * inv_rho) : (-za * inv_rho);
      p_dir[0].d[l] = sc * rab[0];
      p_dir[1].d[l] = sc * rab[1];
      p_dir[2].d[l] = sc * rab[2];
    }

    /* Stage 1: Vectorized MLIR ppl_aux -> vrr[0 .. mmax] */
    for (int m = 0; m <= mmax; ++m)
      vec8_zero(vrr[m]);

    for (int iexp = 0; iexp < nexp_ppl; ++iexp) {
      const int nct = nct_ppl[iexp];
      const double zetc = alpha_ppl[iexp];
      const double *c_col = cexp_ppl + static_cast<int64_t>(iexp) * ld_cexp;
      const double c1 = c_col[0];
      const double c2 = (nct > 1) ? c_col[1] : 0.0;
      const double c3 = (nct > 2) ? c_col[2] : 0.0;
      const double c4 = (nct > 3) ? c_col[3] : 0.0;

      Vec8 cc_v, fv_v, p0_v, p1_v, p2_v, p3_v;
      alignas(64) int8_t ok[kBatch];
      core_ppl_aux_tile8(rho_a, t_a, sab_a, zetc, c1, c2, c3, c4, cc_v.d,
                         fv_v.d, p0_v.d, p1_v.d, p2_v.d, p3_v.d, ok);
      for (int l = 0; l < nb; ++l) {
        if (__builtin_expect(!ok[l], 0)) {
          const double q = rho_a[l] + zetc;
          const double pi_q = kPi / q;
          cc_v.d[l] = pi_q * std::sqrt(pi_q) *
                      std::exp(-(sab_a[l] + t_a[l] * fv_v.d[l]));
        }
      }

      /* expder[0..mmax] and binomial combination directly into vrr[0..mmax] */
      Vec8 expd[kOsMaxM + 1];
      expd[0] = cc_v;
      for (int m = 1; m <= mmax; ++m) {
        const Vec8 prev = expd[m - 1];
        Vec8 cur;
        for (int l = 0; l < kBatch; ++l)
          cur.d[l] = fv_v.d[l] * prev.d[l];
        expd[m] = cur;
      }
      const int pmax = nct - 1;
      for (int m = 0; m <= mmax; ++m) {
        Vec8 acc = vrr[m];
        const Vec8 e0 = expd[m];
        for (int l = 0; l < kBatch; ++l)
          acc.d[l] += e0.d[l] * p0_v.d[l];
        if (pmax >= 1 && m >= 1) {
          const double c_ij = static_cast<double>(m);
          const Vec8 e1 = expd[m - 1];
          for (int l = 0; l < kBatch; ++l)
            acc.d[l] += (c_ij * e1.d[l]) * p1_v.d[l];
        }
        if (pmax >= 2 && m >= 2) {
          const double c_ij = static_cast<double>(m * (m - 1) / 2);
          const Vec8 e2 = expd[m - 2];
          for (int l = 0; l < kBatch; ++l)
            acc.d[l] += (c_ij * e2.d[l]) * p2_v.d[l];
        }
        if (pmax >= 3 && m >= 3) {
          const double c_ij = static_cast<double>(m * (m - 1) * (m - 2) / 6);
          const Vec8 e3 = expd[m - 3];
          for (int l = 0; l < kBatch; ++l)
            acc.d[l] += (c_ij * e3.d[l]) * p3_v.d[l];
        }
        vrr[m] = acc;
      }
    }

    /* Stage 2: 8-wide Vertical Recurrence [s|c|s](m) -> [a|c|s](m) (or
     * [s|c|b](m)) */
    if (la_max > 0 || lb_max > 0) {
      for (const FlatVrrStep &st : tab.vrr_flat[mmax]) {
        const Vec8 pv = p_dir[st.axis];
        const Vec8 cv = pci_v[st.axis];
        if (st.n_m1 == 0.0) {
          vrr_step0_span(pv, cv, vrr + st.s1_off, vrr + st.dst_off, st.m_cnt);
        } else {
          Vec8 aai;
          for (int l = 0; l < kBatch; ++l)
            aai.d[l] = st.n_m1 * orho_v.d[l];
          vrr_step1_span(pv, cv, aai, vrr + st.s1_off, vrr + st.s2_off,
                         vrr + st.dst_off, st.m_cnt);
        }
      }
    }

    /* Stage 3: 8-wide Horizontal Recurrence + Fused vab / force_a / force_b */
    if (la_max > 0) {
      const auto &voff = tab.vrr_off[mmax];
      const int nca_m = ncoset(mmax);
      for (int ia = 0; ia < nca_m; ++ia)
        hrr[ia] = vrr[voff[ia]];

      const auto &hoff = tab.hrr_col_off[mmax];
      const auto &hflat = tab.hrr_flat[mmax];
      const int h_end = tab.hrr_lb_end[mmax][lb_max];
      for (int si = 0; si < h_end; ++si) {
        const FlatHrrStep &hs = hflat[si];
        hrr_col_span(-rab[hs.axis], tab.iiap.data(), hs.axis, hrr + hs.src_off,
                     hrr + hs.dst_off, hs.nca);
      }

      /* Scatter into vab & contract forces directly (zero fs scratch) */
      for (int l = 0; l < nb; ++l) {
        const int32_t na = pairs[b0 + l].ip * ncoa_set;
        const int32_t nb_off = pairs[b0 + l].jp * ncob_set;
        const double ftz_a = 2.0 * za_a[l];
        const double ftz_b = 2.0 * zb_a[l];
        for (int ib = ib_beg; ib < ncob_set; ++ib) {
          const Vec8 *col = hrr + hoff[ib];
          double *vcol = vab + static_cast<int64_t>(nb_off + ib) * ld_vab + na;
          if (!do_force_a && !do_force_b) {
            for (int ia = ia_beg; ia < ncoa_set; ++ia)
              vcol[ia] += col[ia].d[l];
          } else {
            const double *pcol =
                pab + static_cast<int64_t>(nb_off + ib) * ld_pab + na;
            const DerivInfo &db = tab.deriv[ib];
            const Vec8 *col_px = do_force_b ? (hrr + hoff[db.cop[0]]) : nullptr;
            const Vec8 *col_py = do_force_b ? (hrr + hoff[db.cop[1]]) : nullptr;
            const Vec8 *col_pz = do_force_b ? (hrr + hoff[db.cop[2]]) : nullptr;
            const Vec8 *col_mx = (do_force_b && db.coef[0] != 0.0)
                                     ? (hrr + hoff[db.com[0]])
                                     : nullptr;
            const Vec8 *col_my = (do_force_b && db.coef[1] != 0.0)
                                     ? (hrr + hoff[db.com[1]])
                                     : nullptr;
            const Vec8 *col_mz = (do_force_b && db.coef[2] != 0.0)
                                     ? (hrr + hoff[db.com[2]])
                                     : nullptr;

            for (int ia = ia_beg; ia < ncoa_set; ++ia) {
              vcol[ia] += col[ia].d[l];
              const double pv = pcol[ia];
              if (do_force_a) {
                const DerivInfo &da = tab.deriv[ia];
                double dx = ftz_a * col[da.cop[0]].d[l];
                double dy = ftz_a * col[da.cop[1]].d[l];
                double dz = ftz_a * col[da.cop[2]].d[l];
                if (da.coef[0] != 0.0)
                  dx -= da.coef[0] * col[da.com[0]].d[l];
                if (da.coef[1] != 0.0)
                  dy -= da.coef[1] * col[da.com[1]].d[l];
                if (da.coef[2] != 0.0)
                  dz -= da.coef[2] * col[da.com[2]].d[l];
                fa0 += pv * dx;
                fa1 += pv * dy;
                fa2 += pv * dz;
              }
              if (do_force_b) {
                double dx = ftz_b * col_px[ia].d[l];
                double dy = ftz_b * col_py[ia].d[l];
                double dz = ftz_b * col_pz[ia].d[l];
                if (col_mx)
                  dx -= db.coef[0] * col_mx[ia].d[l];
                if (col_my)
                  dy -= db.coef[1] * col_my[ia].d[l];
                if (col_mz)
                  dz -= db.coef[2] * col_mz[ia].d[l];
                fb0 += pv * dx;
                fb1 += pv * dy;
                fb2 += pv * dz;
              }
            }
          }
        }
      }
    } else {
      const auto &voff = tab.vrr_off[mmax];
      for (int l = 0; l < nb; ++l) {
        const int32_t na = pairs[b0 + l].ip * ncoa_set;
        const int32_t nb_off = pairs[b0 + l].jp * ncob_set;
        for (int ib = ib_beg; ib < ncob_set; ++ib) {
          vab[static_cast<int64_t>(nb_off + ib) * ld_vab + na] +=
              vrr[voff[ib]].d[l];
        }
      }
    }
  }

  if (do_force_a) {
    force_a[0] = fa0;
    force_a[1] = fa1;
    force_a[2] = fa2;
  }
  if (do_force_b) {
    force_b[0] = fb0;
    force_b[1] = fb1;
    force_b[2] = fb2;
  }
  return 1;
}

} // extern "C"
