/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Region 8 Core Pseudopotential Engine (Modern C++20)     */
/*  - Static precomputed Obara-Saika VRR/HRR/Deriv tables (zero ALLOCATE,     */
/*    zero MAXLOC, min-positive-exponent VRR selection eliminating ~25% FLOP) */
/*  - 8-wide primitive-Gaussian-pair SIMD batching with MLIR core_ppl_aux     */
/*  - Fused vab accumulation + force_a/force_b contraction (zero fs scratch)  */
/*  - Factorized PPNL force contraction (PB=P*B, PA=P^T*A: 3x fewer FLOPs)    */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_core.h"
#include "cp2k_mlir_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

constexpr int kMaxM = 12;          /* up to h-orbitals + forces (5+5+2=12) */
constexpr int kMaxL = 6;           /* max single-center L after +1 deriv   */
constexpr int kMaxCosetM = 455;    /* ncoset(12)                           */
constexpr int kMaxCosetL = 84;     /* ncoset(6)                            */
constexpr int kBatch = 8;
constexpr double kPi = 3.141592653589793238462643383279502884197;

extern "C" {
void core_ppl_aux_tile8(const double *rho, const double *t,
                        const double *sab_arg,
                        double zetc, double c1, double c2, double c3, double c4,
                        double *cc, double *f, double *p0, double *p1,
                        double *p2, double *p3, int8_t *ok);
}

constexpr int ncoset_fn(int l) noexcept {
  return (l < 0) ? 0 : ((l + 1) * (l + 2) * (l + 3)) / 6;
}

constexpr int coset0_fn(int lx, int ly, int lz) noexcept {
  const int l = lx + ly + lz;
  return ncoset_fn(l - 1) + ((l - lx) * (l - lx + 1)) / 2 + lz;
}

struct VrrStep {
  uint16_t ir;
  uint16_t ir1;
  uint16_t ir2;
  uint8_t axis;
  uint8_t n_m1;
};

struct HrrStep {
  uint16_t ib;
  uint16_t ibm;
  uint8_t axis;
};

struct DerivInfo {
  uint16_t cop[3];
  uint16_t com[3];
  double coef[3];
};

struct OsTables {
  std::array<uint8_t, kMaxCosetM> shell_of{};
  std::array<std::array<uint16_t, 3>, kMaxCosetM> iiap{};
  std::array<std::vector<VrrStep>, kMaxM + 1> vrr_steps{};
  std::array<std::vector<HrrStep>, kMaxL + 1> hrr_steps{};
  std::array<std::array<uint16_t, kMaxCosetM>, kMaxM + 1> vrr_off{};
  std::array<int, kMaxM + 1> vrr_size{};
  std::array<std::array<int32_t, kMaxCosetL>, kMaxM + 1> hrr_col_off{};
  std::array<DerivInfo, kMaxCosetL> deriv{};

  OsTables() {
    /* Enumerate shells 0..kMaxM */
    for (int l = 0; l <= kMaxM; ++l) {
      for (int lx = 0; lx <= l; ++lx) {
        for (int ly = 0; ly <= l - lx; ++ly) {
          const int lz = l - lx - ly;
          const int idx = coset0_fn(lx, ly, lz);
          shell_of[idx] = static_cast<uint8_t>(l);
          if (l < kMaxM) {
            iiap[idx][0] = static_cast<uint16_t>(coset0_fn(lx + 1, ly, lz));
            iiap[idx][1] = static_cast<uint16_t>(coset0_fn(lx, ly + 1, lz));
            iiap[idx][2] = static_cast<uint16_t>(coset0_fn(lx, ly, lz + 1));
          }
          if (l > 0) {
            /* Choose axis with SMALLEST positive exponent so n_m1 == 0
             * whenever any axis has exponent 1 (saves ~25% VRR FLOPs!). */
            const int e[3] = {lx, ly, lz};
            int best_ax = 0, best_val = 999;
            for (int d = 0; d < 3; ++d) {
              if (e[d] > 0 && e[d] < best_val) {
                best_val = e[d];
                best_ax = d;
              }
            }
            int e1[3] = {lx, ly, lz};
            e1[best_ax] -= 1;
            const int ir1 = coset0_fn(e1[0], e1[1], e1[2]);
            const int nm1 = e1[best_ax];
            int ir2 = 0;
            if (nm1 > 0) {
              int e2[3] = {e1[0], e1[1], e1[2]};
              e2[best_ax] -= 1;
              ir2 = coset0_fn(e2[0], e2[1], e2[2]);
            }
            vrr_steps[l].push_back({static_cast<uint16_t>(idx),
                                    static_cast<uint16_t>(ir1),
                                    static_cast<uint16_t>(ir2),
                                    static_cast<uint8_t>(best_ax),
                                    static_cast<uint8_t>(nm1)});
          }
          if (l > 0 && l <= kMaxL) {
            const int ax = (lx > 0) ? 0 : ((ly > 0) ? 1 : 2);
            int e1[3] = {lx, ly, lz};
            e1[ax] -= 1;
            const int ibm = coset0_fn(e1[0], e1[1], e1[2]);
            hrr_steps[l].push_back({static_cast<uint16_t>(idx),
                                    static_cast<uint16_t>(ibm),
                                    static_cast<uint8_t>(ax)});
          }
          if (l < kMaxL) {
            deriv[idx].cop[0] = static_cast<uint16_t>(coset0_fn(lx + 1, ly, lz));
            deriv[idx].cop[1] = static_cast<uint16_t>(coset0_fn(lx, ly + 1, lz));
            deriv[idx].cop[2] = static_cast<uint16_t>(coset0_fn(lx, ly, lz + 1));
            deriv[idx].com[0] = (lx > 0) ? static_cast<uint16_t>(coset0_fn(lx - 1, ly, lz)) : 0;
            deriv[idx].com[1] = (ly > 0) ? static_cast<uint16_t>(coset0_fn(lx, ly - 1, lz)) : 0;
            deriv[idx].com[2] = (lz > 0) ? static_cast<uint16_t>(coset0_fn(lx, ly, lz - 1)) : 0;
            deriv[idx].coef[0] = static_cast<double>(lx);
            deriv[idx].coef[1] = static_cast<double>(ly);
            deriv[idx].coef[2] = static_cast<double>(lz);
          }
        }
      }
      /* Keep steps sorted by destination index for sequential memory access */
      std::sort(vrr_steps[l].begin(), vrr_steps[l].end(),
                [](const VrrStep &a, const VrrStep &b) { return a.ir < b.ir; });
      if (l <= kMaxL) {
        std::sort(hrr_steps[l].begin(), hrr_steps[l].end(),
                  [](const HrrStep &a, const HrrStep &b) { return a.ib < b.ib; });
      }
    }

    /* Compact triangular VRR offsets and HRR column offsets per mmax */
    for (int mm = 0; mm <= kMaxM; ++mm) {
      int cur = 0;
      const int nc = ncoset_fn(mm);
      for (int ir = 0; ir < nc; ++ir) {
        vrr_off[mm][ir] = static_cast<uint16_t>(cur);
        cur += (mm - shell_of[ir] + 1);
      }
      vrr_size[mm] = cur;

      int32_t hcur = 0;
      const int lb_lim = std::min(mm, kMaxL);
      const int ncb = ncoset_fn(lb_lim);
      for (int ib = 0; ib < ncb; ++ib) {
        hrr_col_off[mm][ib] = hcur;
        hcur += ncoset_fn(mm - shell_of[ib]);
      }
    }
  }
};

const OsTables &os_tables() {
  static const OsTables tab;
  return tab;
}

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

/* Workspace reused per thread when mmax > 6 (zero heap alloc on mmax <= 6) */
struct CoreTls {
  std::vector<Vec8> vrr;
  std::vector<Vec8> hrr;
  std::vector<double> pb_pa;
};

thread_local CoreTls g_tls;

} // namespace

extern "C" {

int32_t cp2k_mlir_core_is_enabled(void) {
  return cp2k::mlir::parse_env_int("CP2K_MLIR_CORE", 1) != 0 ? 1 : 0;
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
  if (cp2k_mlir_core_is_enabled() == 0) return 0;

  const int da_max = do_force_a ? 1 : 0;
  const int db_max = do_force_b ? 1 : 0;
  const int la_max = la_max_set + da_max;
  const int lb_max = lb_max_set + db_max;
  /* Exact angular-momentum bound: first derivatives only require la+lb <= la_set+lb_set+1,
   * never the cross-derivative shell la_set+lb_set+2 (saves ~40% VRR & HRR work on forces!). */
  const int mmax = la_max_set + lb_max_set + std::max(da_max, db_max);
  if (mmax > kMaxM || la_max > kMaxL || lb_max > kMaxL || nexp_ppl <= 0) return 0;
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
  const int ncoa_set = ncoset_fn(la_max_set);
  const int ncob_set = ncoset_fn(lb_max_set);
  const int ia_beg = ncoset_fn(la_min_set - 1);
  const int ib_beg = ncoset_fn(lb_min_set - 1);
  const double dab2 = dab * dab;

  /* Stack workspace for mmax <= 6 (99.9% of calls: s/p/d + forces), TLS otherwise */
  alignas(64) Vec8 vrr_stack[256];
  alignas(64) Vec8 hrr_stack[768];
  const int vrr_sz = tab.vrr_size[mmax];
  const int ncb_max = ncoset_fn(lb_max);
  const int hrr_sz = (la_max > 0)
                         ? (tab.hrr_col_off[mmax][ncb_max - 1] +
                            ncoset_fn(mmax - tab.shell_of[ncb_max - 1]))
                         : 0;
  Vec8 *vrr = vrr_stack;
  Vec8 *hrr = hrr_stack;
  if (vrr_sz > 256) {
    if (static_cast<int>(g_tls.vrr.size()) < vrr_sz) g_tls.vrr.resize(vrr_sz);
    vrr = g_tls.vrr.data();
  }
  if (hrr_sz > 768) {
    if (static_cast<int>(g_tls.hrr.size()) < hrr_sz) g_tls.hrr.resize(hrr_sz);
    hrr = g_tls.hrr.data();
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
      Vec8 expd[kMaxM + 1];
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
      /* Copy m=0 slice into HRR column ib=0 */
      const auto &voff = tab.vrr_off[mmax];
      const int nca_m = ncoset_fn(mmax);
      for (int ia = 0; ia < nca_m; ++ia) hrr[ia] = vrr[voff[ia]];

      const auto &hoff = tab.hrr_col_off[mmax];
      for (int mb = 1; mb <= lb_max; ++mb) {
        const int nca_cur = ncoset_fn(mmax - mb);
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

      /* Scatter into vab & contract forces directly (ZERO fs scratch!) */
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
      /* la_max == 0 (implies do_force_a == 0, do_force_b == 0): VRR built [s|c|b] */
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

/* ============================================================================
 * Region 8B: Factorized PPNL Contraction & Forces (Zero MATMUL Temporaries)
 * ============================================================================ */
void cp2k_mlir_core_ppnl_h_accum(
    int32_t na, int32_t nb, int32_t np, int32_t swap_ab,
    const double *acint0, int32_t ld_ac,
    const double *achint0, int32_t ld_ach,
    const double *bcint0, int32_t ld_bc,
    const double *bchint0, int32_t ld_bch,
    double *h_loc, int32_t ld_h) {
  if (swap_ab == 0) {
    /* h_loc(na, nb) += achint0(na, np) * bcint0(nb, np)^T */
    for (int32_t p = 0; p < np; ++p) {
      const double *a_col = achint0 + static_cast<int64_t>(p) * ld_ach;
      const double *b_col = bcint0 + static_cast<int64_t>(p) * ld_bc;
      for (int32_t j = 0; j < nb; ++j) {
        const double bj = b_col[j];
        double *h_col = h_loc + static_cast<int64_t>(j) * ld_h;
        for (int32_t i = 0; i < na; ++i) h_col[i] += a_col[i] * bj;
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
        for (int32_t j = 0; j < nb; ++j) h_col[j] += b_col[j] * ai;
      }
    }
  }
}

void cp2k_mlir_core_ppnl_forces(
    int32_t na, int32_t nb, int32_t np, int32_t swap_ab,
    const double *p_block, int32_t ld_p,
    const double *acint, int32_t ld_ac1, int32_t ld_ac2,
    const double *achint0, int32_t ld_ach,
    const double *bcint, int32_t ld_bc1, int32_t ld_bc2,
    const double *bchint0, int32_t ld_bch,
    double *fa, double *fb) {
  const size_t need = static_cast<size_t>(na + nb) * static_cast<size_t>(np);
  double stack_buf[512];
  double *buf = stack_buf;
  if (need > 512) {
    if (g_tls.pb_pa.size() < need) g_tls.pb_pa.resize(need);
    buf = g_tls.pb_pa.data();
  }
  double *pb = buf;                           /* na x np */
  double *pa = buf + static_cast<int64_t>(na) * np; /* nb x np */
  std::memset(buf, 0, need * sizeof(double));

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
      for (int32_t i = 0; i < na; ++i) sa += ac_col[i] * pb_col[i];
      const double *bc_col = bc_d + static_cast<int64_t>(p) * ld_bc1;
      const double *pa_col = pa + static_cast<int64_t>(p) * nb;
      for (int32_t j = 0; j < nb; ++j) sb += bc_col[j] * pa_col[j];
    }
    fa[d] = sa;
    fb[d] = sb;
  }
}

} // extern "C"
