/*----------------------------------------------------------------------------*/
/*  CP2K MLIR — Core PPL & PPNL Standalone Legality Test                      */
/*  Verifies 8-wide SIMD Obara-Saika PPL & factorized PPNL against verbatim   */
/*  CP2K reference algorithms under ASan + UBSan across all L, screening,     */
/*  force, subnormal/underflow, and swap_ab combinations.                     */
/*----------------------------------------------------------------------------*/
#include "cp2k_core_pp_c_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int ncoset(int l) { return (l < 0) ? 0 : (l + 1) * (l + 2) * (l + 3) / 6; }

int coset1(int lx, int ly, int lz) {
  if (lx < 0 || ly < 0 || lz < 0)
    return 1; /* Fortran coset(-1,:,:)=1 */
  const int l = lx + ly + lz;
  return ncoset(l - 1) + 1 + (l - lx) * (l - lx + 1) / 2 + lz;
}

double binom(int n, int k) {
  if (k < 0 || k > n)
    return 0.0;
  double r = 1.0;
  for (int i = 1; i <= k; ++i)
    r = r * (n - k + i) / i;
  return r;
}

/* Verbatim CP2K ppl_aux + os_3center reference (templated on double / long
 * double) */
template <typename Real>
void ref_ppl_integral(int la_max_set, int la_min_set, int npgfa,
                      const double *rpgfa, const double *zeta, int lb_max_set,
                      int lb_min_set, int npgfb, const double *rpgfb,
                      const double *zetb, int nexp_ppl, const double *alpha_ppl,
                      const int *nct_ppl, const double *cexp_ppl, int ld_cexp,
                      double rpgfc, const double *rab, double dab,
                      const double *rac, double dac, const double *rbc,
                      double dbc, Real *vab, int ld_vab, bool do_fa, bool do_fb,
                      const double *pab, int ld_pab, Real *force_a,
                      Real *force_b) {
  constexpr Real kPiR =
      static_cast<Real>(3.141592653589793238462643383279502884197L);
  const int da_max = do_fa ? 1 : 0;
  const int db_max = do_fb ? 1 : 0;
  if (do_fa)
    force_a[0] = force_a[1] = force_a[2] = Real(0);
  if (do_fb)
    force_b[0] = force_b[1] = force_b[2] = Real(0);
  const int la_max = la_max_set + da_max;
  const int lb_max = lb_max_set + db_max;
  const int mmax = la_max + lb_max;
  const int nc_m = ncoset(mmax);

  /* iiap(1..nc_m, 0..2) 1-based */
  std::vector<int> iiap((nc_m + 1) * 3, 0);
  for (int ma = 0; ma <= mmax; ++ma) {
    for (int ax = 0; ax <= ma; ++ax) {
      for (int ay = 0; ay <= ma - ax; ++ay) {
        const int az = ma - ax - ay;
        const int ia = coset1(ax, ay, az);
        iiap[ia * 3 + 0] = coset1(ax + 1, ay, az);
        iiap[ia * 3 + 1] = coset1(ax, ay + 1, az);
        iiap[ia * 3 + 2] = coset1(ax, ay, az + 1);
      }
    }
  }

  /* s(1..nc_m, 1..nc_m, 0..mmax) */
  const int s_dim = nc_m + 1;
  std::vector<Real> s(static_cast<size_t>(s_dim) * s_dim * (mmax + 1), Real(0));
  auto S = [&](int i, int j, int m) -> Real & {
    return s[(static_cast<size_t>(m) * s_dim + j) * s_dim + i];
  };

  int na = 0;
  for (int ip = 0; ip < npgfa; ++ip) {
    if (rpgfa[ip] + rpgfc < dac) {
      na += ncoset(la_max_set);
      continue;
    }
    int nb = 0;
    for (int jp = 0; jp < npgfb; ++jp) {
      if (rpgfb[jp] + rpgfc < dbc || rpgfa[ip] + rpgfb[jp] < dab) {
        nb += ncoset(lb_max_set);
        continue;
      }
      const Real za = static_cast<Real>(zeta[ip]);
      const Real zb = static_cast<Real>(zetb[jp]);
      const Real rho = za + zb;
      const Real orho = Real(0.5) / rho;
      const Real pai[3] = {zb / rho * static_cast<Real>(rab[0]),
                           zb / rho * static_cast<Real>(rab[1]),
                           zb / rho * static_cast<Real>(rab[2])};
      const Real pbi[3] = {-za / rho * static_cast<Real>(rab[0]),
                           -za / rho * static_cast<Real>(rab[1]),
                           -za / rho * static_cast<Real>(rab[2])};
      const Real pci[3] = {
          -(za * static_cast<Real>(rac[0]) + zb * static_cast<Real>(rbc[0])) /
              rho,
          -(za * static_cast<Real>(rac[1]) + zb * static_cast<Real>(rbc[1])) /
              rho,
          -(za * static_cast<Real>(rac[2]) + zb * static_cast<Real>(rbc[2])) /
              rho};
      const Real dab_r = static_cast<Real>(dab);
      const Real sab = std::exp(-(za * zb / rho * dab_r * dab_r));
      const Real t =
          rho * (pci[0] * pci[0] + pci[1] * pci[1] + pci[2] * pci[2]);

      std::vector<Real> aux(mmax + 1, Real(0));
      for (int iexp = 0; iexp < nexp_ppl; ++iexp) {
        const int nct = nct_ppl[iexp];
        const Real zetc = static_cast<Real>(alpha_ppl[iexp]);
        const double *c = cexp_ppl + iexp * ld_cexp;
        const Real q = rho + zetc;
        Real polder[4] = {Real(0), Real(0), Real(0), Real(0)};
        polder[0] += static_cast<Real>(c[0]);
        int pmax = 0;
        if (nct > 1) {
          const Real q2 = q * q, a2 = Real(0.5) / q2 * static_cast<Real>(c[1]);
          polder[0] += a2 * (Real(2) * rho * t + Real(3) * q);
          polder[1] -= a2 * Real(2) * rho;
          pmax = 1;
        }
        if (nct > 2) {
          const Real q2 = q * q, q4 = q2 * q2, r2 = rho * rho, t2 = t * t;
          const Real a3 = Real(0.25) / q4 * static_cast<Real>(c[2]);
          polder[0] +=
              a3 * (Real(4) * r2 * t2 + Real(20) * rho * t * q + Real(15) * q2);
          polder[1] -= a3 * (Real(8) * r2 * t + Real(20) * rho * q);
          polder[2] += a3 * Real(8) * r2;
          pmax = 2;
        }
        if (nct > 3) {
          const Real q2 = q * q, q4 = q2 * q2, q6 = q4 * q2;
          const Real r2 = rho * rho, r3 = r2 * rho, t2 = t * t, t3 = t2 * t;
          const Real a4 = Real(0.125) / q6 * static_cast<Real>(c[3]);
          polder[0] += a4 * (Real(8) * r3 * t3 + Real(84) * r2 * t2 * q +
                             Real(210) * rho * t * q2 + Real(105) * q * q2);
          polder[1] -= a4 * (Real(24) * r3 * t2 + Real(168) * r2 * t * q +
                             Real(210) * rho * q2);
          polder[2] += a4 * (Real(48) * r3 * t + Real(168) * r2 * q);
          polder[3] -= a4 * Real(48) * r3;
          pmax = 3;
        }
        const Real f = zetc / q;
        const Real cc = std::pow(kPiR / q, Real(1.5)) * std::exp(-t * f);
        std::vector<Real> expd(mmax + 1, Real(0));
        expd[0] = cc;
        for (int m = 1; m <= mmax; ++m)
          expd[m] = f * expd[m - 1];
        for (int i = 0; i <= mmax; ++i)
          for (int j = 0; j <= std::min(i, pmax); ++j)
            aux[i] += expd[i - j] * polder[j] * static_cast<Real>(binom(i, j));
      }
      for (int m = 0; m <= mmax; ++m)
        S(1, 1, m) = sab * aux[m];

      if (la_max > 0) {
        for (int llr = 1; llr <= mmax; ++llr) {
          for (int rx = 0; rx <= llr; ++rx) {
            for (int ry = 0; ry <= llr - rx; ++ry) {
              const int rz = llr - rx - ry;
              int irr[3] = {rx, ry, rz};
              int ix = 0;
              if (irr[1] > irr[ix])
                ix = 1;
              if (irr[2] > irr[ix])
                ix = 2;
              const int ir = coset1(rx, ry, rz);
              irr[ix] -= 1;
              const Real aai = static_cast<Real>(std::max(irr[ix], 0)) * orho;
              const int ir1 = coset1(irr[0], irr[1], irr[2]);
              irr[ix] -= 1;
              const int ir2 = coset1(irr[0], irr[1], irr[2]);
              for (int m = 0; m <= mmax - llr; ++m)
                S(ir, 1, m) = pai[ix] * S(ir1, 1, m) -
                              pci[ix] * S(ir1, 1, m + 1) +
                              aai * (S(ir2, 1, m) - S(ir2, 1, m + 1));
            }
          }
        }
        for (int mb = 1; mb <= lb_max; ++mb) {
          for (int bx = 0; bx <= mb; ++bx) {
            for (int by = 0; by <= mb - bx; ++by) {
              const int bz = mb - bx - by;
              const int ib = coset1(bx, by, bz);
              int ii[3] = {bx, by, bz};
              int ix = 0;
              if (ii[1] > ii[ix])
                ix = 1;
              if (ii[2] > ii[ix])
                ix = 2;
              const Real abx = -static_cast<Real>(rab[ix]);
              ii[ix] -= 1;
              const int ibm = coset1(ii[0], ii[1], ii[2]);
              for (int ia = 1; ia <= ncoset(mmax - mb); ++ia)
                S(ia, ib, 0) =
                    S(iiap[ia * 3 + ix], ibm, 0) + abx * S(ia, ibm, 0);
            }
          }
        }
      } else if (lb_max > 0) {
        for (int llr = 1; llr <= lb_max; ++llr) {
          for (int rx = 0; rx <= llr; ++rx) {
            for (int ry = 0; ry <= llr - rx; ++ry) {
              const int rz = llr - rx - ry;
              int irr[3] = {rx, ry, rz};
              int ix = 0;
              if (irr[1] > irr[ix])
                ix = 1;
              if (irr[2] > irr[ix])
                ix = 2;
              const int ir = coset1(rx, ry, rz);
              irr[ix] -= 1;
              const Real aai = static_cast<Real>(std::max(irr[ix], 0)) * orho;
              const int ir1 = coset1(irr[0], irr[1], irr[2]);
              irr[ix] -= 1;
              const int ir2 = coset1(irr[0], irr[1], irr[2]);
              for (int m = 0; m <= lb_max - llr; ++m)
                S(1, ir, m) = pbi[ix] * S(1, ir1, m) -
                              pci[ix] * S(1, ir1, m + 1) +
                              aai * (S(1, ir2, m) - S(1, ir2, m + 1));
            }
          }
        }
      }

      for (int j = ncoset(lb_min_set - 1) + 1; j <= ncoset(lb_max_set); ++j)
        for (int i = ncoset(la_min_set - 1) + 1; i <= ncoset(la_max_set); ++i)
          vab[(nb + j - 1) * ld_vab + (na + i - 1)] += S(i, j, 0);

      if (do_fa) {
        const Real ftz = Real(2) * za;
        for (int la = la_min_set; la <= la_max_set; ++la) {
          for (int ax = 0; ax <= la; ++ax) {
            for (int ay = 0; ay <= la - ax; ++ay) {
              const int az = la - ax - ay;
              const int coa = coset1(ax, ay, az);
              for (int cob = ncoset(lb_min_set - 1) + 1;
                   cob <= ncoset(lb_max_set); ++cob) {
                const Real pv = static_cast<Real>(
                    pab[(nb + cob - 1) * ld_pab + (na + coa - 1)]);
                force_a[0] +=
                    pv * (ftz * S(coset1(ax + 1, ay, az), cob, 0) -
                          Real(ax) * S(coset1(ax - 1, ay, az), cob, 0));
                force_a[1] +=
                    pv * (ftz * S(coset1(ax, ay + 1, az), cob, 0) -
                          Real(ay) * S(coset1(ax, ay - 1, az), cob, 0));
                force_a[2] +=
                    pv * (ftz * S(coset1(ax, ay, az + 1), cob, 0) -
                          Real(az) * S(coset1(ax, ay, az - 1), cob, 0));
              }
            }
          }
        }
      }
      if (do_fb) {
        const Real ftz = Real(2) * zb;
        for (int lb = lb_min_set; lb <= lb_max_set; ++lb) {
          for (int bx = 0; bx <= lb; ++bx) {
            for (int by = 0; by <= lb - bx; ++by) {
              const int bz = lb - bx - by;
              const int cob = coset1(bx, by, bz);
              for (int coa = ncoset(la_min_set - 1) + 1;
                   coa <= ncoset(la_max_set); ++coa) {
                const Real pv = static_cast<Real>(
                    pab[(nb + cob - 1) * ld_pab + (na + coa - 1)]);
                force_b[0] +=
                    pv * (ftz * S(coa, coset1(bx + 1, by, bz), 0) -
                          Real(bx) * S(coa, coset1(bx - 1, by, bz), 0));
                force_b[1] +=
                    pv * (ftz * S(coa, coset1(bx, by + 1, bz), 0) -
                          Real(by) * S(coa, coset1(bx, by - 1, bz), 0));
                force_b[2] +=
                    pv * (ftz * S(coa, coset1(bx, by, bz + 1), 0) -
                          Real(bz) * S(coa, coset1(bx, by, bz - 1), 0));
              }
            }
          }
        }
      }

      nb += ncoset(lb_max_set);
    }
    na += ncoset(la_max_set);
  }
}

double rel_err(double a, double b) {
  return std::abs(a - b) / std::max(1.0, std::max(std::abs(a), std::abs(b)));
}

double rel_err_ld(double a, long double b) {
  const long double den = std::max(
      1.0L, std::max(std::abs(static_cast<long double>(a)), std::abs(b)));
  return static_cast<double>(std::abs(static_cast<long double>(a) - b) / den);
}

} // namespace

int main() {
  double max_vab_m6 = 0.0, max_f_m6 = 0.0;
  double max_vab_ld_m = 0.0, max_vab_ld_r = 0.0;
  double max_f_ld_m = 0.0, max_f_ld_r = 0.0;

  /* 1. Test PPL integral across diverse (la, lb), npgf, nexp, nct, forces, edge
   * cases */
  struct Case {
    int la_max, la_min, npgfa, lb_max, lb_min, npgfb, nexp;
    int nct[3];
    bool do_f;
    double scale_r;
  };
  const Case cases[] = {
      {0, 0, 7, 0, 0, 7, 1, {2, 0, 0}, false, 1.0},
      {0, 0, 7, 2, 0, 7, 1, {3, 0, 0}, false, 1.0}, /* la_max==0, lb_max>0
                                                       branch */
      {0, 0, 7, 2, 1, 7, 1, {4, 0, 0}, true, 1.0},
      {2, 0, 7, 2, 0, 7, 1, {2, 0, 0}, true, 1.0}, /* MOLOPT O-O forces (mmax=6)
                                                    */
      {2, 1, 5, 3, 2, 4, 2, {4, 2, 0}, true, 1.0}, /* multi-exp + non-zero lmin
                                                    */
      {3, 0, 3, 3, 0, 3, 1, {4, 0, 0}, true, 1.0}, /* QZV3P f-f forces (mmax=8)
                                                    */
      {4, 0, 2, 4, 0, 2, 1, {3, 0, 0}, true, 1.0}, /* g-g forces (mmax=10) */
      {2, 0, 1, 1, 0, 13, 3, {1, 2, 4}, true, 0.0}, /* dab=0, dac=0, non-mult-8
                                                     */
      {2, 0, 7, 2, 0, 7, 1, {2, 0, 0}, true, 8.5},  /* extreme decay
                                                       (subnormal/underflow) */
  };

  for (size_t ic = 0; ic < sizeof(cases) / sizeof(cases[0]); ++ic) {
    const auto &c = cases[ic];
    std::vector<double> zeta(c.npgfa), zetb(c.npgfb), rpgfa(c.npgfa),
        rpgfb(c.npgfb);
    for (int i = 0; i < c.npgfa; ++i) {
      zeta[i] = 0.08 * std::pow(2.7, i);
      rpgfa[i] = (i == 1 && c.npgfa > 3) ? 0.1 : 100.0; /* exercise screening */
    }
    for (int j = 0; j < c.npgfb; ++j) {
      zetb[j] = 0.11 * std::pow(2.3, j % 6);
      rpgfb[j] = (j == 2 && c.npgfb > 3) ? 0.1 : 100.0;
    }
    const double rab[3] = {0.7 * c.scale_r, -0.4 * c.scale_r, 0.5 * c.scale_r};
    const double rac[3] = {0.3 * c.scale_r, 0.8 * c.scale_r, -0.2 * c.scale_r};
    const double rbc[3] = {rac[0] - rab[0], rac[1] - rab[1], rac[2] - rab[2]};
    const double dab =
        std::sqrt(rab[0] * rab[0] + rab[1] * rab[1] + rab[2] * rab[2]);
    const double dac =
        std::sqrt(rac[0] * rac[0] + rac[1] * rac[1] + rac[2] * rac[2]);
    const double dbc =
        std::sqrt(rbc[0] * rbc[0] + rbc[1] * rbc[1] + rbc[2] * rbc[2]);
    const double alpha_ppl[3] = {1.8, 0.65, 3.1};
    const int ld_cexp = 4;
    double cexp_ppl[4 * 3] = {-12.5, 4.3, -0.9, 0.15, 3.2,  -1.1,
                              0.0,   0.0, -2.4, 0.8,  -0.3, 0.05};
    const int ncoa = c.npgfa * ncoset(c.la_max);
    const int ncob = c.npgfb * ncoset(c.lb_max);
    const int ld_vab = ncoa + 3;
    const int ld_pab = ncoa + 5;
    std::vector<double> vab_m(static_cast<size_t>(ld_vab) * ncob, 0.123);
    std::vector<double> vab_r = vab_m;
    std::vector<long double> vab_ld(static_cast<size_t>(ld_vab) * ncob, 0.123L);
    std::vector<double> pab(static_cast<size_t>(ld_pab) * ncob, 0.0);
    for (int j = 0; j < ncob; ++j)
      for (int i = 0; i < ncoa; ++i)
        pab[j * ld_pab + i] = std::sin(0.17 * (i + 1) + 0.31 * (j + 1));

    double fa_m[3] = {}, fb_m[3] = {}, fa_r[3] = {}, fb_r[3] = {};
    long double fa_ld[3] = {}, fb_ld[3] = {};
    const int rc = cp2k_mlir_core_ppl_integral(
        c.la_max, c.la_min, c.npgfa, rpgfa.data(), zeta.data(), c.lb_max,
        c.lb_min, c.npgfb, rpgfb.data(), zetb.data(), c.nexp, alpha_ppl, c.nct,
        cexp_ppl, ld_cexp, 50.0, rab, dab, rac, dac, rbc, dbc, vab_m.data(),
        ld_vab, c.do_f ? 1 : 0, c.do_f ? 1 : 0, c.do_f ? pab.data() : nullptr,
        ld_pab, fa_m, fb_m);
    if (rc != 1) {
      std::fprintf(stderr, "FAIL: case %zu returned rc=%d\n", ic, rc);
      return 1;
    }
    ref_ppl_integral<double>(c.la_max, c.la_min, c.npgfa, rpgfa.data(),
                             zeta.data(), c.lb_max, c.lb_min, c.npgfb,
                             rpgfb.data(), zetb.data(), c.nexp, alpha_ppl,
                             c.nct, cexp_ppl, ld_cexp, 50.0, rab, dab, rac, dac,
                             rbc, dbc, vab_r.data(), ld_vab, c.do_f, c.do_f,
                             c.do_f ? pab.data() : nullptr, ld_pab, fa_r, fb_r);
    ref_ppl_integral<long double>(
        c.la_max, c.la_min, c.npgfa, rpgfa.data(), zeta.data(), c.lb_max,
        c.lb_min, c.npgfb, rpgfb.data(), zetb.data(), c.nexp, alpha_ppl, c.nct,
        cexp_ppl, ld_cexp, 50.0, rab, dab, rac, dac, rbc, dbc, vab_ld.data(),
        ld_vab, c.do_f, c.do_f, c.do_f ? pab.data() : nullptr, ld_pab, fa_ld,
        fb_ld);

    const int mmax = c.la_max + c.lb_max + (c.do_f ? 2 : 0);
    double cv_m = 0.0, cv_r = 0.0, cf_m = 0.0, cf_r = 0.0;
    for (int j = 0; j < ncob; ++j) {
      for (int i = 0; i < ncoa; ++i) {
        const size_t idx = static_cast<size_t>(j) * ld_vab + i;
        if (mmax <= 6)
          max_vab_m6 = std::max(max_vab_m6, rel_err(vab_m[idx], vab_r[idx]));
        cv_m = std::max(cv_m, rel_err_ld(vab_m[idx], vab_ld[idx]));
        cv_r = std::max(cv_r, rel_err_ld(vab_r[idx], vab_ld[idx]));
      }
    }
    if (c.do_f) {
      for (int d = 0; d < 3; ++d) {
        if (mmax <= 6) {
          max_f_m6 = std::max(max_f_m6, rel_err(fa_m[d], fa_r[d]));
          max_f_m6 = std::max(max_f_m6, rel_err(fb_m[d], fb_r[d]));
        }
        cf_m = std::max(cf_m, std::max(rel_err_ld(fa_m[d], fa_ld[d]),
                                       rel_err_ld(fb_m[d], fb_ld[d])));
        cf_r = std::max(cf_r, std::max(rel_err_ld(fa_r[d], fa_ld[d]),
                                       rel_err_ld(fb_r[d], fb_ld[d])));
      }
    }
    if (cv_m > 2.5 * std::max(cv_r, 1.0e-14) ||
        cf_m > 2.5 * std::max(cf_r, 1.0e-14)) {
      std::fprintf(stderr,
                   "FAIL: case %zu (mmax=%d) mlir_vs_ld=(%.3e,%.3e) > "
                   "ref_vs_ld=(%.3e,%.3e)\n",
                   ic, mmax, cv_m, cf_m, cv_r, cf_r);
      return 1;
    }
    max_vab_ld_m = std::max(max_vab_ld_m, cv_m);
    max_vab_ld_r = std::max(max_vab_ld_r, cv_r);
    max_f_ld_m = std::max(max_f_ld_m, cf_m);
    max_f_ld_r = std::max(max_f_ld_r, cf_r);
  }

  /* 2. Test PPNL H accumulation & factorized forces for swap_ab = 0 and 1 */
  double max_ppnl_err = 0.0;
  for (int swap_ab = 0; swap_ab <= 1; ++swap_ab) {
    const int na = 23, nb = 17, np = 5;
    const int ld_ac = 25, ld_bc = 19, ld_p = swap_ab ? 21 : 27,
              ld_h = swap_ab ? 20 : 26;
    std::vector<double> acint(static_cast<size_t>(ld_ac) * np * 4);
    std::vector<double> achint(static_cast<size_t>(ld_ac) * np);
    std::vector<double> bcint(static_cast<size_t>(ld_bc) * np * 4);
    std::vector<double> bchint(static_cast<size_t>(ld_bc) * np);
    for (size_t i = 0; i < acint.size(); ++i)
      acint[i] = std::sin(0.13 * (i + 1));
    for (size_t i = 0; i < achint.size(); ++i)
      achint[i] = std::cos(0.19 * (i + 1));
    for (size_t i = 0; i < bcint.size(); ++i)
      bcint[i] = std::sin(0.23 * (i + 1));
    for (size_t i = 0; i < bchint.size(); ++i)
      bchint[i] = std::cos(0.29 * (i + 1));
    const int pr = swap_ab ? nb : na, pc = swap_ab ? na : nb;
    std::vector<double> pblk(static_cast<size_t>(ld_p) * pc);
    for (size_t i = 0; i < pblk.size(); ++i)
      pblk[i] = std::sin(0.37 * (i + 1));
    std::vector<double> hm(static_cast<size_t>(ld_h) * pc, 0.25), hr = hm;

    cp2k_mlir_core_ppnl_h_accum(na, nb, np, swap_ab, acint.data(), ld_ac,
                                achint.data(), ld_ac, bcint.data(), ld_bc,
                                bchint.data(), ld_bc, hm.data(), ld_h);
    double fa_m[3] = {}, fb_m[3] = {}, fa_r[3] = {}, fb_r[3] = {};
    cp2k_mlir_core_ppnl_forces(na, nb, np, swap_ab, pblk.data(), ld_p,
                               acint.data(), ld_ac, np, achint.data(), ld_ac,
                               bcint.data(), ld_bc, np, bchint.data(), ld_bc,
                               fa_m, fb_m);

    /* Naive MATMUL reference */
    for (int i = 0; i < pr; ++i)
      for (int j = 0; j < pc; ++j)
        for (int p = 0; p < np; ++p)
          hr[j * ld_h + i] +=
              swap_ab ? (bchint[p * ld_bc + i] * acint[p * ld_ac + j])
                      : (achint[p * ld_ac + i] * bcint[p * ld_bc + j]);
    for (int d = 0; d < 3; ++d) {
      const double *acd =
          acint.data() + static_cast<size_t>(d + 1) * ld_ac * np;
      const double *bcd =
          bcint.data() + static_cast<size_t>(d + 1) * ld_bc * np;
      for (int i = 0; i < pr; ++i) {
        for (int j = 0; j < pc; ++j) {
          double va = 0.0, vb = 0.0;
          for (int p = 0; p < np; ++p) {
            if (!swap_ab) {
              va += acd[p * ld_ac + i] * bchint[p * ld_bc + j];
              vb += achint[p * ld_ac + i] * bcd[p * ld_bc + j];
            } else {
              va += bchint[p * ld_bc + i] * acd[p * ld_ac + j];
              vb += bcd[p * ld_bc + i] * achint[p * ld_ac + j];
            }
          }
          fa_r[d] += pblk[j * ld_p + i] * va;
          fb_r[d] += pblk[j * ld_p + i] * vb;
        }
      }
      max_ppnl_err = std::max(max_ppnl_err, rel_err(fa_m[d], fa_r[d]));
      max_ppnl_err = std::max(max_ppnl_err, rel_err(fb_m[d], fb_r[d]));
    }
    for (int j = 0; j < pc; ++j)
      for (int i = 0; i < pr; ++i)
        max_ppnl_err =
            std::max(max_ppnl_err, rel_err(hm[j * ld_h + i], hr[j * ld_h + i]));
  }

  std::printf("[PASS] Core PPL & PPNL legality: "
              "mmax<=6(vab=%.3e, f=%.3e), all<=10 vs 80b-LD(mlir=[%.3e,%.3e], "
              "ref=[%.3e,%.3e]), ppnl=%.3e\n",
              max_vab_m6, max_f_m6, max_vab_ld_m, max_f_ld_m, max_vab_ld_r,
              max_f_ld_r, max_ppnl_err);
  if (max_vab_m6 > 1.0e-13 || max_f_m6 > 1.0e-13 || max_ppnl_err > 1.0e-14) {
    std::fprintf(stderr, "FAIL: error exceeds tolerance!\n");
    return 1;
  }
  return 0;
}
