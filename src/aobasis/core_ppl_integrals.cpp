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
#include "cp2k_core_pp_c_api.h"
#include "../common/cp2k_hpc_runtime.hpp"
#include "core_os_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#if defined(__has_include)
#if __has_include("cp2k_mlir_kernels_abi.h")
#include "cp2k_mlir_kernels_abi.h"
#define CP2K_CORE_PPL_HAVE_ABI_H 1
#endif
#endif

#ifndef CP2K_CORE_PPL_HAVE_ABI_H
extern "C" {
void core_ppl_aux_tile8(const double *rho, const double *t,
                        const double *sab_arg,
                        double zetc, double c1, double c2, double c3, double c4,
                        double *cc, double *f, double *p0, double *p1,
                        double *p2, double *p3, int8_t *ok);
}
#endif

namespace {

using cp2k::aobasis::DerivInfo;
using cp2k::aobasis::HrrStep;
using cp2k::aobasis::OsTables;
using cp2k::aobasis::VrrStep;
using cp2k::aobasis::kOsMaxL;
using cp2k::aobasis::kOsMaxM;
using cp2k::aobasis::ncoset;
using cp2k::aobasis::os_tables;

constexpr int kBatch = 8;
#ifdef CP2K_MLIR_CORE_PPL_BATCH
static_assert(kBatch == CP2K_MLIR_CORE_PPL_BATCH);
#endif
constexpr double kPi = 3.141592653589793238462643383279502884197;

cp2k::hpc::CachedEnvFlag g_core_enabled("CP2K_MLIR_CORE", 1);

struct alignas(64) Vec8 {
  double d[kBatch];
};

inline void vec8_zero(Vec8 &dst) noexcept {
#if defined(__AVX512F__)
  _mm512_store_pd(dst.d, _mm512_setzero_pd());
#else
  for (int k = 0; k < kBatch; ++k) dst.d[k] = 0.0;
#endif
}

inline void vec8_vrr_step0(const Vec8 &p, const Vec8 &c,
                           const Vec8 &s1_m, const Vec8 &s1_m1,
                           Vec8 &out) noexcept {
#if defined(__AVX512F__)
  const __m512d vp = _mm512_load_pd(p.d);
  const __m512d vc = _mm512_load_pd(c.d);
  const __m512d a = _mm512_mul_pd(vp, _mm512_load_pd(s1_m.d));
  const __m512d r = _mm512_fnmadd_pd(vc, _mm512_load_pd(s1_m1.d), a);
  _mm512_store_pd(out.d, r);
#else
  for (int k = 0; k < kBatch; ++k)
    out.d[k] = p.d[k] * s1_m.d[k] - c.d[k] * s1_m1.d[k];
#endif
}

inline void vec8_vrr_step1(const Vec8 &p, const Vec8 &c, const Vec8 &aai,
                           const Vec8 &s1_m, const Vec8 &s1_m1,
                           const Vec8 &s2_m, const Vec8 &s2_m1,
                           Vec8 &out) noexcept {
#if defined(__AVX512F__)
  const __m512d vp = _mm512_load_pd(p.d);
  const __m512d vc = _mm512_load_pd(c.d);
  const __m512d va = _mm512_load_pd(aai.d);
  const __m512d diff2 = _mm512_sub_pd(_mm512_load_pd(s2_m.d), _mm512_load_pd(s2_m1.d));
  const __m512d t0 = _mm512_fmadd_pd(vp, _mm512_load_pd(s1_m.d),
                                     _mm512_mul_pd(va, diff2));
  const __m512d r = _mm512_fnmadd_pd(vc, _mm512_load_pd(s1_m1.d), t0);
  _mm512_store_pd(out.d, r);
#else
  for (int k = 0; k < kBatch; ++k)
    out.d[k] = p.d[k] * s1_m.d[k] - c.d[k] * s1_m1.d[k] +
               aai.d[k] * (s2_m.d[k] - s2_m1.d[k]);
#endif
}

inline void vec8_hrr_step(double abx, const Vec8 &s_iap, const Vec8 &s_ia,
                          Vec8 &out) noexcept {
#if defined(__AVX512F__)
  const __m512d vab = _mm512_set1_pd(abx);
  const __m512d r = _mm512_fmadd_pd(vab, _mm512_load_pd(s_ia.d),
                                    _mm512_load_pd(s_iap.d));
  _mm512_store_pd(out.d, r);
#else
  for (int k = 0; k < kBatch; ++k)
    out.d[k] = s_iap.d[k] + abx * s_ia.d[k];
#endif
}

struct ActivePair {
  int32_t ip;
  int32_t jp;
};

/* Explicit thread-local fallback workspace for high angular momentum (mmax > 6) */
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

int32_t cp2k_mlir_core_is_enabled(void) {
  return g_core_enabled.get() ? 1 : 0;
}

int32_t cp2k_mlir_core_ppl_integral(
    int32_t la_max_set, int32_t la_min_set, int32_t npgfa,
    const double *rpgfa, const double *zeta,
    int32_t lb_max_set, int32_t lb_min_set, int32_t npgfb,
    const double *rpgfb, const double *zetb,
    int32_t nexp_ppl, const double *alpha_ppl, const int32_t *nct_ppl,
    const double *cexp_ppl, int32_t ld_cexp, double rpgfc,
    const double *rab, double dab, const double *rac, double dac,
    const double *rbc, double dbc,
    double *vab, int32_t ld_vab,
    int32_t do_force_a, int32_t do_force_b,
    const double *pab, int32_t ld_pab,
    double *force_a, double *force_b) {
  if (!g_core_enabled.get()) return 0;

  const int da_max = do_force_a ? 1 : 0;
  const int db_max = do_force_b ? 1 : 0;
  const int la_max = la_max_set + da_max;
  const int lb_max = lb_max_set + db_max;
  /* First derivatives only require la+lb <= la_set+lb_set+1, never cross-deriv +2 */
  const int mmax = la_max_set + lb_max_set + std::max(da_max, db_max);
  if (mmax > kOsMaxM || la_max > kOsMaxL || lb_max > kOsMaxL || nexp_ppl <= 0)
    return 0;
  for (int iexp = 0; iexp < nexp_ppl; ++iexp) {
    if (nct_ppl[iexp] <= 0 || nct_ppl[iexp] > 4) return 0;
  }

  if (do_force_a) force_a[0] = force_a[1] = force_a[2] = 0.0;
  if (do_force_b) force_b[0] = force_b[1] = force_b[2] = 0.0;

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
    if (rpgfa[ip] + rpgfc < dac) continue;
    for (int32_t jp = 0; jp < npgfb; ++jp) {
      if (rpgfb[jp] + rpgfc < dbc || rpgfa[ip] + rpgfb[jp] < dab) continue;
      pairs[n_act++] = {ip, jp};
    }
  }
  if (n_act == 0) return 1;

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
  const int hrr_sz = (la_max > 0)
                         ? (tab.hrr_col_off[mmax][ncb_max - 1] +
                            ncoset(mmax - tab.shell_of[ncb_max - 1]))
                         : 0;
  Vec8 *vrr = vrr_stack;
  Vec8 *hrr = hrr_stack;
  if (vrr_sz > 256 || hrr_sz > 768) {
    PplWorkspace &ws = PplWorkspace::tls();
    if (vrr_sz > 256) {
      if (static_cast<int>(ws.vrr.size()) < vrr_sz) ws.vrr.resize(vrr_sz);
      vrr = ws.vrr.data();
    }
    if (hrr_sz > 768) {
      if (static_cast<int>(ws.hrr.size()) < hrr_sz) ws.hrr.resize(hrr_sz);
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
    for (int m = 0; m <= mmax; ++m) vec8_zero(vrr[m]);

    for (int iexp = 0; iexp < nexp_ppl; ++iexp) {
      const int nct = nct_ppl[iexp];
      const double zetc = alpha_ppl[iexp];
      const double *c_col = cexp_ppl + static_cast<int64_t>(iexp) * ld_cexp;
      const double c1 = c_col[0];
      const double c2 = (nct > 1) ? c_col[1] : 0.0;
      const double c3 = (nct > 2) ? c_col[2] : 0.0;
      const double c4 = (nct > 3) ? c_col[3] : 0.0;

      alignas(64) double cc[kBatch], fv[kBatch];
      alignas(64) double p0[kBatch], p1[kBatch], p2[kBatch], p3[kBatch];
      alignas(64) int8_t ok[kBatch];
      core_ppl_aux_tile8(rho_a, t_a, sab_a, zetc, c1, c2, c3, c4,
                         cc, fv, p0, p1, p2, p3, ok);
      for (int l = 0; l < nb; ++l) {
        if (__builtin_expect(!ok[l], 0)) {
          const double q = rho_a[l] + zetc;
          const double pi_q = kPi / q;
          cc[l] = pi_q * std::sqrt(pi_q) * std::exp(-(sab_a[l] + t_a[l] * fv[l]));
        }
      }

      /* expder[0..mmax] and binomial combination directly into vrr[0..mmax] */
      Vec8 expd[kOsMaxM + 1];
      for (int l = 0; l < kBatch; ++l) expd[0].d[l] = cc[l];
      for (int m = 1; m <= mmax; ++m) {
#if defined(__AVX512F__)
        _mm512_store_pd(expd[m].d,
                        _mm512_mul_pd(_mm512_load_pd(fv), _mm512_load_pd(expd[m - 1].d)));
#else
        for (int l = 0; l < kBatch; ++l) expd[m].d[l] = fv[l] * expd[m - 1].d[l];
#endif
      }
      const int pmax = nct - 1;
#if defined(__AVX512F__)
      const __m512d vp0 = _mm512_load_pd(p0);
      const __m512d vp1 = _mm512_load_pd(p1);
      const __m512d vp2 = _mm512_load_pd(p2);
      const __m512d vp3 = _mm512_load_pd(p3);
      for (int m = 0; m <= mmax; ++m) {
        __m512d acc = _mm512_fmadd_pd(_mm512_load_pd(expd[m].d), vp0,
                                      _mm512_load_pd(vrr[m].d));
        if (pmax >= 1 && m >= 1) {
          acc = _mm512_fmadd_pd(
              _mm512_mul_pd(_mm512_set1_pd(static_cast<double>(m)),
                            _mm512_load_pd(expd[m - 1].d)),
              vp1, acc);
        }
        if (pmax >= 2 && m >= 2) {
          const double c_ij = static_cast<double>(m * (m - 1) / 2);
          acc = _mm512_fmadd_pd(
              _mm512_mul_pd(_mm512_set1_pd(c_ij), _mm512_load_pd(expd[m - 2].d)),
              vp2, acc);
        }
        if (pmax >= 3 && m >= 3) {
          const double c_ij = static_cast<double>(m * (m - 1) * (m - 2) / 6);
          acc = _mm512_fmadd_pd(
              _mm512_mul_pd(_mm512_set1_pd(c_ij), _mm512_load_pd(expd[m - 3].d)),
              vp3, acc);
        }
        _mm512_store_pd(vrr[m].d, acc);
      }
#else
      for (int m = 0; m <= mmax; ++m) {
        for (int l = 0; l < kBatch; ++l) {
          double acc = vrr[m].d[l] + expd[m].d[l] * p0[l];
          if (pmax >= 1 && m >= 1)
            acc += static_cast<double>(m) * expd[m - 1].d[l] * p1[l];
          if (pmax >= 2 && m >= 2)
            acc += static_cast<double>(m * (m - 1) / 2) * expd[m - 2].d[l] * p2[l];
          if (pmax >= 3 && m >= 3)
            acc += static_cast<double>(m * (m - 1) * (m - 2) / 6) * expd[m - 3].d[l] * p3[l];
          vrr[m].d[l] = acc;
        }
      }
#endif
    }

    /* Stage 2: 8-wide Vertical Recurrence [s|c|s](m) -> [a|c|s](m) (or [s|c|b](m)) */
    if (la_max > 0 || lb_max > 0) {
      const auto &voff = tab.vrr_off[mmax];
      for (int llr = 1; llr <= mmax; ++llr) {
        const int m_lim = mmax - llr;
        for (const VrrStep &st : tab.vrr_steps[llr]) {
          const Vec8 &pv = p_dir[st.axis];
          const Vec8 &cv = pci_v[st.axis];
          Vec8 *dst = vrr + voff[st.ir];
          const Vec8 *s1 = vrr + voff[st.ir1];
          if (st.n_m1 == 0) {
            for (int m = 0; m <= m_lim; ++m)
              vec8_vrr_step0(pv, cv, s1[m], s1[m + 1], dst[m]);
          } else {
            Vec8 aai;
            const double fn = static_cast<double>(st.n_m1);
            for (int l = 0; l < kBatch; ++l) aai.d[l] = fn * orho_v.d[l];
            const Vec8 *s2 = vrr + voff[st.ir2];
            for (int m = 0; m <= m_lim; ++m)
              vec8_vrr_step1(pv, cv, aai, s1[m], s1[m + 1], s2[m], s2[m + 1], dst[m]);
          }
        }
      }
    }

    /* Stage 3: 8-wide Horizontal Recurrence + Fused vab / force_a / force_b */
    if (la_max > 0) {
      const auto &voff = tab.vrr_off[mmax];
      const int nca_m = ncoset(mmax);
      for (int ia = 0; ia < nca_m; ++ia) hrr[ia] = vrr[voff[ia]];

      const auto &hoff = tab.hrr_col_off[mmax];
      for (int mb = 1; mb <= lb_max; ++mb) {
        const int nca_cur = ncoset(mmax - mb);
        for (const HrrStep &hs : tab.hrr_steps[mb]) {
          const double abx = -rab[hs.axis];
          const Vec8 *src_col = hrr + hoff[hs.ibm];
          Vec8 *dst_col = hrr + hoff[hs.ib];
          const int ax = hs.axis;
          for (int ia = 0; ia < nca_cur; ++ia) {
            const int iap = tab.iiap[ia][ax];
            vec8_hrr_step(abx, src_col[iap], src_col[ia], dst_col[ia]);
          }
        }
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
            for (int ia = ia_beg; ia < ncoa_set; ++ia) vcol[ia] += col[ia].d[l];
          } else {
            const double *pcol = pab + static_cast<int64_t>(nb_off + ib) * ld_pab + na;
            const DerivInfo &db = tab.deriv[ib];
            const Vec8 *col_px = do_force_b ? (hrr + hoff[db.cop[0]]) : nullptr;
            const Vec8 *col_py = do_force_b ? (hrr + hoff[db.cop[1]]) : nullptr;
            const Vec8 *col_pz = do_force_b ? (hrr + hoff[db.cop[2]]) : nullptr;
            const Vec8 *col_mx = (do_force_b && db.coef[0] != 0.0) ? (hrr + hoff[db.com[0]]) : nullptr;
            const Vec8 *col_my = (do_force_b && db.coef[1] != 0.0) ? (hrr + hoff[db.com[1]]) : nullptr;
            const Vec8 *col_mz = (do_force_b && db.coef[2] != 0.0) ? (hrr + hoff[db.com[2]]) : nullptr;

            for (int ia = ia_beg; ia < ncoa_set; ++ia) {
              vcol[ia] += col[ia].d[l];
              const double pv = pcol[ia];
              if (do_force_a) {
                const DerivInfo &da = tab.deriv[ia];
                double dx = ftz_a * col[da.cop[0]].d[l];
                double dy = ftz_a * col[da.cop[1]].d[l];
                double dz = ftz_a * col[da.cop[2]].d[l];
                if (da.coef[0] != 0.0) dx -= da.coef[0] * col[da.com[0]].d[l];
                if (da.coef[1] != 0.0) dy -= da.coef[1] * col[da.com[1]].d[l];
                if (da.coef[2] != 0.0) dz -= da.coef[2] * col[da.com[2]].d[l];
                fa0 += pv * dx;
                fa1 += pv * dy;
                fa2 += pv * dz;
              }
              if (do_force_b) {
                double dx = ftz_b * col_px[ia].d[l];
                double dy = ftz_b * col_py[ia].d[l];
                double dz = ftz_b * col_pz[ia].d[l];
                if (col_mx) dx -= db.coef[0] * col_mx[ia].d[l];
                if (col_my) dy -= db.coef[1] * col_my[ia].d[l];
                if (col_mz) dz -= db.coef[2] * col_mz[ia].d[l];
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
          vab[static_cast<int64_t>(nb_off + ib) * ld_vab + na] += vrr[voff[ib]].d[l];
        }
      }
    }
  }

  if (do_force_a) { force_a[0] = fa0; force_a[1] = fa1; force_a[2] = fa2; }
  if (do_force_b) { force_b[0] = fb0; force_b[1] = fb1; force_b[2] = fb2; }
  return 1;
}

} // extern "C"
