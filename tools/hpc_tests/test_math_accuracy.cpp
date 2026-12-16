/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Independent 113-bit Quad-Precision & FD Accuracy Suite  */
/*  Validates all math-bearing AOT MLIR kernels directly against independent  */
/*  113-bit IEEE binary128 (`__float128` / libquadmath) mathematical formulas */
/*  and central finite-difference energy-derivative consistency across normal */
/*  and numerically challenging scientific regimes:                           */
/*    1. PBE RKS (`xc_pbe_lda_{d0,d1}`): low-rho, large/huge-y, small-t       */
/*    2. PBE UKS (`xc_pbe_lsd_{d0,d1}`): weak-chi, high-chi, EPS_CLAMP        */
/*    3. vdW-DF (`cp2k_mlir_vdw_q0`): epsr edge, sat, FD                      */
/*    4. LibXC PW92 (`xc_lda_c_pw_pol_dyn`): large rs, weak spin, FD          */
/*    5. OT Taylor (`ot_p2m_b_row`) & Core PPL (`core_ppl_aux_tile8`)         */
/*----------------------------------------------------------------------------*/
#include "core_ppl_aux.hpp"
#include "ot_linalg_kernels.hpp"
#include "qs_dispersion_nonloc_ops.h"
#include "xc_libxc_fast.hpp"
#include "xc_pbe_kernels.hpp"

#include <quadmath.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include <vector>

namespace {

using cp2k::aobasis::core_ppl_aux_tile8;
using cp2k::ot::ot_p2m_b_row;
using cp2k::xc::xc_pbe_lda_d0;
using cp2k::xc::xc_pbe_lda_d1;
using cp2k::xc::xc_pbe_lsd_d0;
using cp2k::xc::xc_pbe_lsd_d1;

constexpr double kPi = 3.141592653589793238462643383279502884197;
constexpr double kEpsClamp = 2.2204460492503131e-16 * 1.0e4;

void fail_msg(const char *msg) {
  std::fprintf(stderr, "FAIL [test_math_accuracy]: %s\n", msg);
  std::exit(1);
}

double true_rel_q(double got, __float128 ref) {
  if (!std::isfinite(got))
    return 1.0e30;
  const __float128 diff = fabsq(static_cast<__float128>(got) - ref);
  const __float128 scale = fabsq(ref);
  return static_cast<double>(scale > 1.0e-30Q ? diff / scale : diff);
}

double fd_rel(double analytic, double fd) {
  const double scale = std::max({std::abs(analytic), std::abs(fd), 1.0e-18});
  return std::abs(analytic - fd) / scale;
}

// ---------------------------------------------------------------------------
// 113-bit __float128 PW92 helper (shared by PBE RKS/UKS and LibXC LDA_C_PW)
// ---------------------------------------------------------------------------
constexpr __float128 kPw92[3][6] = {
    {0.031091Q, 0.21370Q, 7.5957Q, 3.5876Q, 1.6382Q, 0.49294Q},
    {0.015545Q, 0.20548Q, 14.1189Q, 6.1977Q, 3.3662Q, 0.62517Q},
    {0.016887Q, 0.11125Q, 10.357Q, 3.6231Q, 0.88026Q, 0.49671Q},
};

std::pair<__float128, __float128> pw92_channel_q(__float128 rs, int idx,
                                                 __float128 sign) {
  const __float128 A = kPw92[idx][0], a1 = kPw92[idx][1];
  const __float128 b1 = kPw92[idx][2], b2 = kPw92[idx][3];
  const __float128 b3 = kPw92[idx][4], b4 = kPw92[idx][5];
  const __float128 rsh = sqrtq(rs);
  const __float128 gp = b1 * rsh + b2 * rs + b3 * rsh * rs + b4 * rs * rs;
  const __float128 u = 0.5Q / (A * gp);
  const __float128 lg = log1pq(u);
  const __float128 tlin = 1.0Q + a1 * rs;
  const __float128 val = sign * 2.0Q * A * tlin * lg;
  const __float128 dgp =
      0.5Q * b1 / rsh + b2 + 1.5Q * b3 * rsh + 2.0Q * b4 * rs;
  const __float128 dval =
      sign * (2.0Q * A * a1 * lg - tlin * dgp / (gp * gp * (1.0Q + u)));
  return {val, dval};
}

// ---------------------------------------------------------------------------
// 1. PBE RKS (`xc_pbe_lda_d1` & `xc_pbe_lda_d0`)
// ---------------------------------------------------------------------------
struct PbeLdaQ {
  __float128 e0, er, end, end_mag;
};

PbeLdaQ pbe_lda_quad(double rho_d, double nd_d, double kappa_d, double beta_d,
                     double mu_d, double sc_ex_d, double sc_ec_d) {
  const __float128 r = rho_d, nd = nd_d;
  const __float128 kappa = kappa_d, beta = beta_d, mu = mu_d;
  const __float128 sc_ex = sc_ex_d, sc_ec = sc_ec_d;
  const __float128 PI = M_PIq;
  const __float128 GAMMA = (1.0Q - logq(2.0Q)) / (PI * PI);
  const __float128 r13 = cbrtq(r);
  const __float128 rs = cbrtq(3.0Q / (4.0Q * PI)) / r13;
  auto [ec0, dec0_drs] = pw92_channel_q(rs, 0, -1.0Q);

  const __float128 kf = cbrtq(3.0Q * PI * PI) * r13;
  const __float128 ks = 2.0Q * sqrtq(kf / PI);
  const __float128 t_nd = 0.5Q / (ks * r);
  const __float128 tv = nd * t_nd;
  const __float128 x = -ec0 / GAMMA;
  const __float128 em1 = expm1q(x), ev = 1.0Q + em1;
  const __float128 A = (beta / GAMMA) / em1;
  const __float128 y = A * tv * tv;
  const __float128 den = 1.0Q + y + y * y;
  const __float128 O = 1.0Q + ev * (y + y * y);
  const __float128 ec_gga = -GAMMA * log1pq(em1 / O);
  const __float128 d_ec_decu = (den + ev * (y + 2.0Q * y * y)) / (den * O);
  const __float128 dh_dt = 2.0Q * beta * tv * (1.0Q + 2.0Q * y) / (den * O);
  const __float128 ec0_rho = dec0_drs * (-rs / (3.0Q * r));
  const __float128 t_rho = (-7.0Q / 6.0Q) * tv / r;
  const __float128 ec_gga_rho = d_ec_decu * ec0_rho + dh_dt * t_rho;

  const __float128 exu = -0.75Q * kf / PI;
  const __float128 s_nd = 0.5Q / (kf * r);
  const __float128 sv = nd * s_nd;
  const __float128 dx = 1.0Q + (mu / kappa) * sv * sv;
  const __float128 fx = 1.0Q + mu * sv * sv / dx;
  const __float128 dfx = 2.0Q * mu * sv / (dx * dx);
  const __float128 e0x = r * exu * fx;
  const __float128 erx = (4.0Q / 3.0Q) * exu * (fx - sv * dfx);
  const __float128 endx = r * exu * dfx * s_nd;

  const __float128 end_c = sc_ec * r * dh_dt * t_nd;
  const __float128 end_x = sc_ex * endx;
  return {sc_ex * e0x + sc_ec * r * ec_gga,
          sc_ex * erx + sc_ec * (ec_gga + r * ec_gga_rho), end_x + end_c,
          fabsq(end_x) + fabsq(end_c)};
}

void test_pbe_rks_quad_and_fd() {
  struct Param {
    const char *name;
    double kappa, beta, mu;
  };
  const Param params[] = {
      {"PBE_orig", 0.804, 0.06672455060314922,
       0.06672455060314922 * kPi * kPi / 3.0},
      {"revPBE", 1.245, 0.06672455060314922,
       0.06672455060314922 * kPi * kPi / 3.0},
      {"PBEsol", 0.804, 0.046, 10.0 / 81.0},
  };
  const double scales[][2] = {{1.0, 1.0}, {0.0, 1.0}, {1.0, 0.0}};

  alignas(64) double rho[64], nd[64];
  struct Case {
    double r, g;
    bool fd_ok;
  };
  const Case cases[] = {
      {0.20, 0.09, true},       // normal valence
      {100.0, 50.0, true},      // high core density
      {2.0e-10, 1.0e-13, true}, // low density (rs ~ 1060)
      {2.0e-10, 1.0e-16, true}, // low density + tiny grad
      {0.10, 1.0e-8, true},     // tiny grad (t ~ 1e-7)
      {0.10, 0.0, false},       // zero gradient
      {2.0e-6, 1.0e-3, true},   // molecular tail large grad (y ~ 1e6)
      {2.0e-9, 1.0e-3, true},   // extreme tail huge grad (y ~ 1e14)
      {1.0e-4, 1.0e-2, true},   // intermediate large grad
      {1.0e-7, 1.0e-4, true},   // low density + large grad
  };
  constexpr int ncases = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
  for (int i = 0; i < 64; ++i) {
    if (i < ncases) {
      rho[i] = cases[i].r;
      nd[i] = cases[i].g;
    } else {
      const double u = static_cast<double>(i - ncases) / 54.0;
      rho[i] = std::pow(10.0, -9.5 + 11.5 * u);
      nd[i] = std::pow(rho[i], 4.0 / 3.0) *
              std::pow(10.0, -4.0 + 7.0 * ((i * 7) % 13) / 12.0);
    }
  }

  double max_rel_pure = 0.0, max_rel_comb = 0.0, max_d0_d1 = 0.0, max_fd = 0.0;
  const double eps_rho = 1.0e-12;
  for (const auto &p : params) {
    for (const auto &sc : scales) {
      const bool is_pure = (sc[0] == 0.0 || sc[1] == 0.0);
      alignas(64) double e0[64] = {}, er[64] = {}, end[64] = {}, e0_d0[64] = {};
      xc_pbe_lda_d1(64, 1, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1], rho,
                    nd, e0, er, end);
      xc_pbe_lda_d0(64, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1], rho, nd,
                    e0_d0);
      for (int i = 0; i < 64; ++i) {
        const PbeLdaQ q =
            pbe_lda_quad(rho[i], nd[i], p.kappa, p.beta, p.mu, sc[0], sc[1]);
        const double e_e0 = true_rel_q(e0[i], q.e0);
        const double e_er = true_rel_q(er[i], q.er);
        // For combined (1,1), PBE's exact linear-response identity cancels
        // end_x + end_c -> O(|grad|^3); normalize by |end_x| + |end_c| in
        // combined mode, and true |end| in pure (0,1)/(1,0) modes.
        const double e_end =
            is_pure ? true_rel_q(end[i], q.end)
                    : static_cast<double>(
                          fabsq(static_cast<__float128>(end[i]) - q.end) /
                          (q.end_mag > 1.0e-30Q ? q.end_mag : 1.0Q));
        const double emax = std::max({e_e0, e_er, e_end});
        if (is_pure)
          max_rel_pure = std::max(max_rel_pure, emax);
        else
          max_rel_comb = std::max(max_rel_comb, emax);
        max_d0_d1 = std::max(
            max_d0_d1, true_rel_q(e0_d0[i], static_cast<__float128>(e0[i])));

        if (i < ncases && cases[i].fd_ok) {
          alignas(64) double rp[64] = {}, rm[64] = {}, np[64] = {}, nm[64] = {};
          alignas(64) double ep[64] = {}, em[64] = {}, epn[64] = {},
                             emn[64] = {};
          const double hr = rho[i] * 1.0e-6;
          const double hn = nd[i] * 1.0e-6;
          for (int k = 0; k < 64; ++k) {
            rp[k] = rho[i] + hr;
            rm[k] = rho[i] - hr;
            np[k] = nd[i] + hn;
            nm[k] = nd[i] - hn;
          }
          alignas(64) double r0[64], n0[64];
          std::fill_n(r0, 64, rho[i]);
          std::fill_n(n0, 64, nd[i]);
          xc_pbe_lda_d0(64, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1], rp,
                        n0, ep);
          xc_pbe_lda_d0(64, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1], rm,
                        n0, em);
          xc_pbe_lda_d0(64, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1], r0,
                        np, epn);
          xc_pbe_lda_d0(64, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1], r0,
                        nm, emn);
          const double fd_r = (ep[0] - em[0]) / (2.0 * hr);
          const double fd_n = (epn[0] - emn[0]) / (2.0 * hn);
          if (std::abs(2.0 * hr * er[i]) > 1.0e-8 * std::abs(e0[i])) {
            max_fd = std::max(max_fd, fd_rel(er[i], fd_r));
          }
          if (std::abs(2.0 * hn * end[i]) > 1.0e-8 * std::abs(e0[i])) {
            max_fd = std::max(max_fd, fd_rel(end[i], fd_n));
          }
        }
      }
    }
  }
  std::printf("PASS [1/5]: PBE RKS (64-pt x 3 func x 3 scales) vs 113-bit "
              "quad: pure=%.2e, comb=%.2e, d0_d1=%.2e, max_FD=%.2e\n",
              max_rel_pure, max_rel_comb, max_d0_d1, max_fd);
  if (max_rel_pure > 5.0e-15 || max_rel_comb > 5.0e-15 || max_d0_d1 > 1.0e-15 ||
      max_fd > 1.0e-7) {
    fail_msg(
        "PBE RKS quad-precision or FD consistency check exceeded tolerance");
  }
}

// ---------------------------------------------------------------------------
// 2. PBE UKS (`xc_pbe_lsd_d1` & `xc_pbe_lsd_d0`)
// ---------------------------------------------------------------------------
struct PbeLsdQ {
  __float128 e0, era, erb, endr, endra, endrb;
};

PbeLsdQ pbe_lsd_quad(double ra_d, double rb_d, double ndt_d, double nda_d,
                     double ndb_d, double kappa_d, double beta_d, double mu_d,
                     double sc_ex_d, double sc_ec_d) {
  const __float128 ra = std::max(ra_d, kEpsClamp);
  const __float128 rb = std::max(rb_d, kEpsClamp);
  const __float128 ndt = ndt_d, nda = nda_d, ndb = ndb_d;
  const __float128 kappa = kappa_d, beta = beta_d, mu = mu_d;
  const __float128 sc_ex = sc_ex_d, sc_ec = sc_ec_d;
  const __float128 PI = M_PIq;
  const __float128 GAMMA = (1.0Q - logq(2.0Q)) / (PI * PI);
  const __float128 CBRT2 = cbrtq(2.0Q);
  const __float128 C_RS = cbrtq(3.0Q / (4.0Q * PI));
  const __float128 C_KF = cbrtq(3.0Q * PI * PI);

  const __float128 r = ra + rb, chi = (ra - rb) / r;
  const __float128 r13 = cbrtq(r), rs = C_RS / r13;
  auto [ec0, dec0] = pw92_channel_q(rs, 0, -1.0Q);
  auto [ec1, dec1] = pw92_channel_q(rs, 1, -1.0Q);
  auto [alc, dalc] = pw92_channel_q(rs, 2, +1.0Q);

  const __float128 op = 2.0Q * ra / r, om = 2.0Q * rb / r;
  const __float128 a = cbrtq(op), b = cbrtq(om);
  const __float128 fden = 2.0Q * CBRT2 - 2.0Q;
  const __float128 c_fpp0 = 9.0Q / 8.0Q * fden;
  const __float128 a2 = a * a, b2 = b * b, ab = a * b;
  const __float128 d_ab = 2.0Q * chi / (a2 + ab + b2);
  const __float128 f_spin = chi * d_ab * (ab * (ab + a + b + 1.0Q) + a2 + b2) /
                            ((a2 + a + 1.0Q) * (b2 + b + 1.0Q) * fden);
  const __float128 chi2 = chi * chi, chi4 = chi2 * chi2;
  const __float128 om_chi4 = op * om * (1.0Q + chi2);
  const __float128 ec_u =
      ec0 + alc * f_spin * c_fpp0 * om_chi4 + (ec1 - ec0) * f_spin * chi4;

  const __float128 phi = 0.5Q * (a2 + b2), phi3 = phi * phi * phi;
  const __float128 kf = C_KF * r13, ks = 2.0Q * sqrtq(kf / PI);
  const __float128 t_nd = 0.5Q / (phi * ks * r), tv = ndt * t_nd;
  const __float128 x = -ec_u / (GAMMA * phi3);
  const __float128 em1 = expm1q(x), ev = 1.0Q + em1;
  const __float128 A = (beta / GAMMA) / em1, y = A * tv * tv;
  const __float128 den = 1.0Q + y + y * y, O = 1.0Q + ev * (y + y * y);
  const __float128 ec_gga = -GAMMA * phi3 * log1pq(em1 / O);
  const __float128 d_ec_decu = (den + ev * (y + 2.0Q * y * y)) / (den * O);
  const __float128 dh_dt =
      2.0Q * beta * phi3 * tv * (1.0Q + 2.0Q * y) / (den * O);
  const __float128 u_h = em1 * (y + y * y) / den;
  const __float128 d_ec_dphi =
      (y > 1.0Q)
          ? (3.0Q / phi) * (ec_gga - ec_u * d_ec_decu)
          : (3.0Q * GAMMA * phi * phi * log1pq(u_h) +
             (3.0Q * ec_u / phi) * (ev * y * y * y * (2.0Q + y)) / (den * O));

  auto pbe_x =
      [&](__float128 rs_s,
          __float128 nd_s) -> std::tuple<__float128, __float128, __float128> {
    const __float128 kfs = C_KF * CBRT2 * cbrtq(rs_s);
    const __float128 exu = -0.75Q * kfs / PI;
    const __float128 s_nd = 0.5Q / (kfs * rs_s), sv = nd_s * s_nd;
    const __float128 dx = 1.0Q + (mu / kappa) * sv * sv;
    const __float128 fx = 1.0Q + mu * sv * sv / dx;
    const __float128 dfx = 2.0Q * mu * sv / (dx * dx);
    return {rs_s * exu * fx, (4.0Q / 3.0Q) * exu * (fx - sv * dfx),
            rs_s * exu * dfx * s_nd};
  };
  auto [e0xa, erxa, endxa] = pbe_x(ra, nda);
  auto [e0xb, erxb, endxb] = pbe_x(rb, ndb);

  const __float128 dchi_dra = 2.0Q * rb / (r * r),
                   dchi_drb = -2.0Q * ra / (r * r);
  const __float128 rs_rho = -rs / (3.0Q * r);
  const __float128 df_dchi = (4.0Q / 3.0Q) * d_ab / fden;
  const __float128 dec_drs =
      dec0 + dalc * f_spin * c_fpp0 * om_chi4 + (dec1 - dec0) * f_spin * chi4;
  const __float128 dec_dchi =
      (ec1 - ec0) * (df_dchi * chi4 + 4.0Q * f_spin * chi2 * chi) +
      alc * c_fpp0 * (df_dchi * om_chi4 - 4.0Q * f_spin * chi2 * chi);
  const __float128 dec_dra = dec_drs * rs_rho + dec_dchi * dchi_dra;
  const __float128 dec_drb = dec_drs * rs_rho + dec_dchi * dchi_drb;
  const __float128 dphi_dchi = -d_ab / (3.0Q * ab);
  const __float128 dphi_dra = dphi_dchi * dchi_dra,
                   dphi_drb = dphi_dchi * dchi_drb;
  const __float128 t_dr = (-7.0Q / 6.0Q) * tv / r;
  const __float128 t_dra = t_dr - (tv / phi) * dphi_dra;
  const __float128 t_drb = t_dr - (tv / phi) * dphi_drb;

  const __float128 ecg_dra =
      d_ec_decu * dec_dra + d_ec_dphi * dphi_dra + dh_dt * t_dra;
  const __float128 ecg_drb =
      d_ec_decu * dec_drb + d_ec_dphi * dphi_drb + dh_dt * t_drb;

  return {sc_ex * (e0xa + e0xb) + sc_ec * r * ec_gga,
          sc_ex * erxa + sc_ec * (ec_gga + r * ecg_dra),
          sc_ex * erxb + sc_ec * (ec_gga + r * ecg_drb),
          sc_ec * r * dh_dt * t_nd,
          sc_ex * endxa,
          sc_ex * endxb};
}

void test_pbe_uks_quad_and_fd() {
  struct Param {
    const char *name;
    double kappa, beta, mu;
  };
  const Param params[] = {
      {"PBE_orig", 0.804, 0.06672455060314922,
       0.06672455060314922 * kPi * kPi / 3.0},
      {"revPBE", 1.245, 0.06672455060314922,
       0.06672455060314922 * kPi * kPi / 3.0},
      {"PBEsol", 0.804, 0.046, 10.0 / 81.0},
  };
  const double scales[][2] = {{1.0, 1.0}, {0.0, 1.0}, {1.0, 0.0}};

  struct Case {
    double ra, rb, ndt, nda, ndb;
    bool fd_ok;
  };
  const Case cases[] = {
      {0.12, 0.08, 0.09, 0.05, 0.04, true},                // normal valence
      {60.0, 40.0, 40.0, 25.0, 18.0, true},                // high density
      {1.0e-10, 1.0e-10, 1.0e-13, 5.0e-14, 5.0e-14, true}, // low rho (rs~1060)
      {1.0e-10, 1.0e-10, 1.0e-16, 5.0e-17, 5.0e-17,
       true},                                         // low rho + tiny grad
      {0.05, 0.05, 1.0e-8, 5.0e-9, 5.0e-9, true},     // tiny grad (t~1e-7)
      {0.05, 0.05, 0.0, 0.0, 0.0, false},             // exact unpol, zero grad
      {1.0e-6, 1.0e-6, 1.0e-3, 5.0e-4, 5.0e-4, true}, // large grad (y~1e6)
      {1.0e-9, 1.0e-9, 1.0e-3, 5.0e-4, 5.0e-4, true}, // huge grad (y~1e14)
      {0.1 + 1.0e-9, 0.1 - 1.0e-9, 0.05, 0.025, 0.025,
       true},                                  // weak spin (|chi|=1e-8)
      {0.5, 1.0e-11, 0.1, 0.1, 1.0e-12, true}, // near-full pol (> clamp)
      {1.0, kEpsClamp, 0.2, 0.2, 0.0, false},  // at EPS_CLAMP
      {1.0, 0.0, 0.2, 0.2, 0.0, false},        // below EPS_CLAMP (frozen)
  };
  constexpr int ncases = static_cast<int>(sizeof(cases) / sizeof(cases[0]));

  alignas(64) double ra[64], rb[64], ndt[64], nda[64], ndb[64];
  for (int i = 0; i < 64; ++i) {
    if (i < ncases) {
      ra[i] = cases[i].ra;
      rb[i] = cases[i].rb;
      ndt[i] = cases[i].ndt;
      nda[i] = cases[i].nda;
      ndb[i] = cases[i].ndb;
    } else {
      const double u = static_cast<double>(i - ncases) / 52.0;
      const double rtot = std::pow(10.0, -9.0 + 11.0 * u);
      const double pol =
          0.02 + 0.96 * (static_cast<double>((i * 19) % 53) / 52.0);
      ra[i] = rtot * pol;
      rb[i] = rtot * (1.0 - pol);
      nda[i] = std::pow(ra[i], 4.0 / 3.0) * (0.1 + static_cast<double>(i % 7));
      ndb[i] = std::pow(rb[i], 4.0 / 3.0) * (0.1 + static_cast<double>(i % 5));
      ndt[i] = 0.85 * (nda[i] + ndb[i]);
    }
  }

  double max_rel_core = 0.0, max_rel_erb = 0.0, max_d0_d1 = 0.0, max_fd = 0.0;
  const double eps_rho = 1.0e-12;
  for (const auto &p : params) {
    for (const auto &sc : scales) {
      alignas(64) double e0[64] = {}, era[64] = {}, erb[64] = {};
      alignas(64) double endr[64] = {}, endra[64] = {}, endrb[64] = {},
                         e0_d0[64] = {};
      xc_pbe_lsd_d1(64, 1, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1], ra, rb,
                    ndt, nda, ndb, e0, era, erb, endr, endra, endrb);
      xc_pbe_lsd_d0(64, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1], ra, rb,
                    ndt, nda, ndb, e0_d0);

      // Verify physical regularization floor invariance: rb=0 gives identical
      // output to rb=EPS_CLAMP
      if (e0[11] != e0[10] || era[11] != era[10] || erb[11] != erb[10]) {
        fail_msg("PBE UKS EPS_CLAMP floor invariance violated");
      }

      for (int i = 0; i < 64; ++i) {
        const PbeLsdQ q = pbe_lsd_quad(ra[i], rb[i], ndt[i], nda[i], ndb[i],
                                       p.kappa, p.beta, p.mu, sc[0], sc[1]);
        max_rel_core = std::max(max_rel_core, true_rel_q(e0[i], q.e0));
        max_rel_core = std::max(max_rel_core, true_rel_q(era[i], q.era));
        max_rel_core = std::max(max_rel_core, true_rel_q(endr[i], q.endr));
        max_rel_core = std::max(max_rel_core, true_rel_q(endra[i], q.endra));
        max_rel_core = std::max(max_rel_core, true_rel_q(endrb[i], q.endrb));
        max_rel_erb = std::max(max_rel_erb, true_rel_q(erb[i], q.erb));
        max_d0_d1 = std::max(
            max_d0_d1, true_rel_q(e0_d0[i], static_cast<__float128>(e0[i])));

        if (i < ncases && cases[i].fd_ok) {
          auto eval_e0 = [&](double xa, double xb, double xt, double xna,
                             double xnb) {
            alignas(64) double a1[64], b1[64], t1[64], na1[64], nb1[64],
                out[64] = {};
            std::fill_n(a1, 64, xa);
            std::fill_n(b1, 64, xb);
            std::fill_n(t1, 64, xt);
            std::fill_n(na1, 64, xna);
            std::fill_n(nb1, 64, xnb);
            xc_pbe_lsd_d0(64, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1], a1,
                          b1, t1, na1, nb1, out);
            return out[0];
          };
          const double ha = ra[i] * 1.0e-6;
          const double hb = rb[i] * 1.0e-6;
          const double ht = ndt[i] * 1.0e-6;
          const double fd_ra =
              (eval_e0(ra[i] + ha, rb[i], ndt[i], nda[i], ndb[i]) -
               eval_e0(ra[i] - ha, rb[i], ndt[i], nda[i], ndb[i])) /
              (2.0 * ha);
          const double fd_rb =
              (eval_e0(ra[i], rb[i] + hb, ndt[i], nda[i], ndb[i]) -
               eval_e0(ra[i], rb[i] - hb, ndt[i], nda[i], ndb[i])) /
              (2.0 * hb);
          const double fd_nt =
              (eval_e0(ra[i], rb[i], ndt[i] + ht, nda[i], ndb[i]) -
               eval_e0(ra[i], rb[i], ndt[i] - ht, nda[i], ndb[i])) /
              (2.0 * ht);
          if (std::abs(2.0 * ha * era[i]) > 1.0e-8 * std::abs(e0[i])) {
            max_fd = std::max(max_fd, fd_rel(era[i], fd_ra));
          }
          if (rb[i] > 1.0e-3 * ra[i] &&
              std::abs(2.0 * hb * erb[i]) > 1.0e-8 * std::abs(e0[i])) {
            max_fd = std::max(max_fd, fd_rel(erb[i], fd_rb));
          }
          if (std::abs(2.0 * ht * endr[i]) > 1.0e-8 * std::abs(e0[i])) {
            max_fd = std::max(max_fd, fd_rel(endr[i], fd_nt));
          }
        }
      }
    }
  }
  std::printf(
      "PASS [2/5]: PBE UKS (64-pt x 3 func x 3 scales + clamp floor) vs "
      "113-bit quad: max_rel=%.2e (erb=%.2e), d0_d1=%.2e, max_FD=%.2e\n",
      max_rel_core, max_rel_erb, max_d0_d1, max_fd);
  if (max_rel_core > 5.0e-15 || max_rel_erb > 1.0e-13 || max_d0_d1 > 1.0e-15 ||
      max_fd > 1.0e-7) {
    fail_msg(
        "PBE UKS quad-precision or FD consistency check exceeded tolerance");
  }
}

// ---------------------------------------------------------------------------
// 3. vdW-DF (`cp2k_mlir_vdw_q0` = `vdw_q0_dyn` + scalar fallback)
// ---------------------------------------------------------------------------
struct VdwQ {
  __float128 q0, dr, dg;
};

VdwQ vdw_q0_quad(double rho_d, double gxi_d, double gyi_d, double gzi_d,
                 double q_cut_d, double q_min_d, double z_ab_d, double epsr_d) {
  if (rho_d < epsr_d)
    return {static_cast<__float128>(q_cut_d), 0.0Q, 0.0Q};
  const __float128 pi = M_PIq;
  const __float128 rho = rho_d, gx = gxi_d, gy = gyi_d, gz = gzi_d;
  const __float128 q_cut = q_cut_d, q_min = q_min_d, z_ab = z_ab_d;
  const __float128 lda_a = 0.031091Q, lda_a1 = 0.2137Q;
  const __float128 b1 = 7.5957Q, b2 = 3.5876Q, b3 = 1.6382Q, b4 = 0.49294Q;
  const __float128 kf = cbrtq(3.0Q * pi * pi * rho);
  const __float128 rs = cbrtq(3.0Q / (4.0Q * pi * rho));
  const __float128 srs = sqrtq(rs);
  const __float128 g2 = gx * gx + gy * gy + gz * gz;
  const __float128 gpref = (-z_ab) / (36.0Q * kf * rho * rho);
  const __float128 gcorr = gpref * g2;
  const __float128 lda1 = 8.0Q * pi / 3.0Q * lda_a * (1.0Q + lda_a1 * rs);
  const __float128 lda2 =
      2.0Q * lda_a * (b1 * srs + b2 * rs + b3 * rs * srs + b4 * rs * rs);
  const __float128 lgt = log1pq(1.0Q / lda2);
  const __float128 q = kf + lda1 * lgt + gcorr;
  const __float128 alpha = q / q_cut;
  __float128 deriv = 0.0Q, mult = 1.0Q, expon = 0.0Q;
  for (int m = 1; m <= 12; ++m) {
    deriv += mult;
    mult *= alpha;
    expon += mult / static_cast<__float128>(m);
  }
  const __float128 exp_neg = expq(-expon);
  __float128 q0 = -q_cut * expm1q(-expon);
  const __float128 dq0_dq = deriv * exp_neg;
  if (q0 < q_min)
    q0 = q_min;
  const __float128 dlda2 = 2.0Q * lda_a *
                           (b1 / 6.0Q * srs + b2 / 3.0Q * rs +
                            b3 / 2.0Q * rs * srs + 2.0Q * b4 / 3.0Q * rs * rs);
  const __float128 dq_dr = kf / 3.0Q - 7.0Q / 3.0Q * gcorr -
                           8.0Q * pi / 9.0Q * lda_a * lda_a1 * rs * lgt +
                           lda1 / (lda2 * (1.0Q + lda2)) * dlda2;
  return {q0, dq0_dq * dq_dr, 2.0Q * rho * gpref * dq0_dq};
}

void test_vdw_q0_quad_and_fd() {
  const double q_cut = 5.0, q_min = 1.0e-5, epsr = 1.0e-12;
  const double zabs[2] = {-0.8491, -1.887};
  struct Case {
    double r, gx, gy, gz;
    bool fd_ok;
  };
  const Case cases[] = {
      {1.0e-12, 0.0, 0.0, 0.0, false}, // exact epsr floor (reachability check!)
      {1.0e-12, 1.0e-15, 0.0, 0.0,
       true}, // epsr edge (previously 9.5e-12 error!)
      {2.0e-12, 1.0e-14, 1.0e-14, 1.0e-14, true}, // near epsr
      {1.0e-10, 1.0e-13, 2.0e-13, 0.0,
       true}, // low density (previously 2.9e-12 error!)
      {1.0e-6, 1.0e-8, 0.0, 0.0, true}, // small q
      {0.05, 0.03, -0.02, 0.01, true},  // normal valence
      {1.65, 0.2, 0.1, -0.1,
       true}, // saturation transition [35, 40] (fallback!)
      {80.0, 5.0, -5.0, 3.0, false},   // high-density underflow (expon >> 750)
      {1.0e-16, 1.0, 1.0, 1.0, false}, // vacuum (< epsr)
  };
  constexpr int n = 64;
  constexpr int ncases = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
  alignas(64) double rho[n], gx[n], gy[n], gz[n], q0[n], dr[n], dg[n];
  for (int i = 0; i < n; ++i) {
    if (i < ncases) {
      rho[i] = cases[i].r;
      gx[i] = cases[i].gx;
      gy[i] = cases[i].gy;
      gz[i] = cases[i].gz;
    } else {
      const double u = static_cast<double>(i - ncases) / 55.0;
      rho[i] = std::pow(10.0, -11.9 + 12.5 * u);
      const double gs = std::pow(rho[i], 4.0 / 3.0) * (0.2 + 0.3 * (i % 5));
      gx[i] = gs;
      gy[i] = -0.5 * gs;
      gz[i] = 0.25 * gs;
    }
  }

  double max_q0 = 0.0, max_dr = 0.0, max_dg = 0.0, max_fd = 0.0;
  for (double Z_ab : zabs) {
    cp2k_mlir_vdw_q0(n, q_cut, q_min, Z_ab, epsr, rho, gx, gy, gz, q0, dr, dg);
    // Verify analytical reachability: at rho = epsr = 1e-12, grad = 0, q0 >>
    // q_min = 1e-5
    if (!(q0[0] > 50.0 * q_min)) {
      fail_msg("vdW q0 at rho=epsr unexpectedly near q_min");
    }
    for (int i = 0; i < n; ++i) {
      const VdwQ q =
          vdw_q0_quad(rho[i], gx[i], gy[i], gz[i], q_cut, q_min, Z_ab, epsr);
      max_q0 = std::max(max_q0, true_rel_q(q0[i], q.q0));
      if (fabsq(q.dr) > 1.0e-20Q)
        max_dr = std::max(max_dr, true_rel_q(dr[i], q.dr));
      if (fabsq(q.dg) > 1.0e-20Q)
        max_dg = std::max(max_dg, true_rel_q(dg[i], q.dg));

      if (i < ncases && cases[i].fd_ok && rho[i] > 1.001 * epsr) {
        auto eval_q0 = [&](double rr, double x, double y, double z) {
          double oq = 0.0, odr = 0.0, odg = 0.0;
          cp2k_mlir_vdw_q0(1, q_cut, q_min, Z_ab, epsr, &rr, &x, &y, &z, &oq,
                           &odr, &odg);
          return oq;
        };
        const double hr = rho[i] * 1.0e-6;
        const double fd_rho = rho[i] *
                              (eval_q0(rho[i] + hr, gx[i], gy[i], gz[i]) -
                               eval_q0(rho[i] - hr, gx[i], gy[i], gz[i])) /
                              (2.0 * hr);
        if (std::abs(2.0 * (hr / rho[i]) * dr[i]) > 1.0e-8 * std::abs(q0[i])) {
          max_fd = std::max(max_fd, fd_rel(dr[i], fd_rho));
        }
        if (std::abs(gx[i]) > 1.0e-14) {
          const double hg = std::abs(gx[i]) * 1.0e-6;
          if (std::abs(2.0 * (hg / rho[i]) * dg[i] * gx[i]) >
              1.0e-8 * std::abs(q0[i])) {
            const double fd_gx = rho[i] *
                                 (eval_q0(rho[i], gx[i] + hg, gy[i], gz[i]) -
                                  eval_q0(rho[i], gx[i] - hg, gy[i], gz[i])) /
                                 (2.0 * hg);
            max_fd = std::max(max_fd, fd_rel(dg[i] * gx[i], fd_gx));
          }
        }
      }
    }
  }
  std::printf("PASS [3/5]: vdW q0 (DRSLL+LMKLL, epsr..sat..underflow) vs "
              "113-bit quad: max_rel=(%.2e, %.2e, %.2e), max_FD=%.2e\n",
              max_q0, max_dr, max_dg, max_fd);
  if (max_q0 > 2.0e-15 || max_dr > 5.0e-15 || max_dg > 2.0e-15 ||
      max_fd > 2.0e-8) {
    fail_msg(
        "vdW q0 quad-precision or FD consistency check exceeded tolerance");
  }
}

// ---------------------------------------------------------------------------
// 4. LibXC PW92 (`xc_lda_c_pw_pol_dyn`, preserving LibXC fz20 = 1.709921)
// ---------------------------------------------------------------------------
// Spin-split wrapper over the interleaved public ABI; `edge[i] != 0` marks
// points the fast path hands back to LibXC (outputs there are not checked),
// which includes every point of a partial (`n % 64`) tail.
void pw92_pol_dyn(int n, const double *ra, const double *rb, double *zk,
                  double *va, double *vb, int8_t *edge) {
  std::vector<double> rho(2 * static_cast<size_t>(n)), vrho(rho.size());
  for (int i = 0; i < n; ++i) {
    rho[2 * i] = ra[i];
    rho[2 * i + 1] = rb[i];
  }
  cp2k::xc::xc_lda_c_pw_pol(n, rho.data(), zk, vrho.data(), edge);
  for (int i = 0; i < n; ++i) {
    va[i] = vrho[2 * i];
    vb[i] = vrho[2 * i + 1];
  }
}

void test_libxc_pw92_quad_and_fd() {
  struct Case {
    double ra, rb;
    bool fd_ok;
  };
  const Case cases[] = {
      {0.12, 0.08, true},
      {50.0, 50.0, true},
      {1.0e-10, 1.0e-10, true},           // large rs (~1060)
      {1.0e-10, 2.0e-11, true},           // large rs + spin polarized
      {0.1 + 1.0e-9, 0.1 - 1.0e-9, true}, // weak spin (|chi|=1e-8)
      {0.5, 1.0e-11, false}, // high spin polarization -> LibXC edge lane
      {1.0e-11, 0.5, false}, // mirrored high spin -> LibXC edge lane
  };
  constexpr int nfast = 5; // leading cases that must take the fast path
  constexpr int ncases = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
  alignas(64) double ra[64], rb[64], zk[64], va[64], vb[64];
  alignas(64) int8_t edge[64];
  for (int i = 0; i < 64; ++i) {
    if (i < ncases) {
      ra[i] = cases[i].ra;
      rb[i] = cases[i].rb;
    } else {
      const double u = static_cast<double>(i - ncases) / 57.0;
      const double rtot = std::pow(10.0, -9.5 + 11.5 * u);
      const double pol =
          0.01 + 0.98 * (static_cast<double>((i * 23) % 59) / 58.0);
      ra[i] = rtot * pol;
      rb[i] = rtot * (1.0 - pol);
    }
  }
  pw92_pol_dyn(64, ra, rb, zk, va, vb, edge);

  const __float128 PI = M_PIq, CBRT2 = cbrtq(2.0Q),
                   C_RS = cbrtq(3.0Q / (4.0Q * PI));
  const __float128 fden = 2.0Q * CBRT2 - 2.0Q, inv_fz20 = 1.0Q / 1.709921Q;
  double max_rel = 0.0, max_fd = 0.0;
  int n_fast = 0;
  for (int i = 0; i < 64; ++i) {
    if (edge[i] != 0) {
      if (i < nfast)
        fail_msg("LibXC PW92 fast path rejected a regular test point");
      continue;
    }
    ++n_fast;
    const __float128 a_r = ra[i], b_r = rb[i], r = a_r + b_r,
                     chi = (a_r - b_r) / r;
    const __float128 rs = C_RS / cbrtq(r);
    auto [ec0, dec0] = pw92_channel_q(rs, 0, -1.0Q);
    auto [ec1, dec1] = pw92_channel_q(rs, 1, -1.0Q);
    auto [alc, dalc] = pw92_channel_q(rs, 2, +1.0Q);
    const __float128 op = 2.0Q * a_r / r, om = 2.0Q * b_r / r;
    const __float128 ca = cbrtq(op), cb = cbrtq(om);
    const __float128 a2 = ca * ca, b2 = cb * cb, ab = ca * cb;
    const __float128 d_ab = 2.0Q * chi / (a2 + ab + b2);
    const __float128 f_spin = chi * d_ab *
                              (ab * (ab + ca + cb + 1.0Q) + a2 + b2) /
                              ((a2 + ca + 1.0Q) * (b2 + cb + 1.0Q) * fden);
    const __float128 chi2 = chi * chi, chi4 = chi2 * chi2;
    const __float128 om_chi4 = op * om * (1.0Q + chi2);
    const __float128 zq =
        ec0 + alc * inv_fz20 * f_spin * om_chi4 + (ec1 - ec0) * f_spin * chi4;
    const __float128 df = (4.0Q / 3.0Q) * d_ab / fden;
    const __float128 dec_drs = dec0 + dalc * inv_fz20 * f_spin * om_chi4 +
                               (dec1 - dec0) * f_spin * chi4;
    const __float128 dec_dchi =
        (ec1 - ec0) * (df * chi4 + 4.0Q * f_spin * chi2 * chi) +
        alc * inv_fz20 * (df * om_chi4 - 4.0Q * f_spin * chi2 * chi);
    const __float128 vcom = zq - (rs / 3.0Q) * dec_drs;
    const __float128 vaq = vcom + dec_dchi * om;
    const __float128 vbq = vcom - dec_dchi * op;

    max_rel = std::max(max_rel, true_rel_q(zk[i], zq));
    max_rel = std::max(max_rel, true_rel_q(va[i], vaq));
    max_rel = std::max(max_rel, true_rel_q(vb[i], vbq));

    if (i < ncases && cases[i].fd_ok) {
      auto eval_rzk = [](double xa, double xb) {
        // One full 64-point tile: the `n % 64` tail is always a LibXC edge.
        alignas(64) double a1[64], b1[64], z1[64], va1[64], vb1[64];
        alignas(64) int8_t e1[64];
        std::fill_n(a1, 64, xa);
        std::fill_n(b1, 64, xb);
        pw92_pol_dyn(64, a1, b1, z1, va1, vb1, e1);
        if (e1[0] != 0)
          fail_msg("LibXC PW92 FD probe fell off the fast path");
        return (xa + xb) * z1[0];
      };
      const double ha = ra[i] * 1.0e-6, hb = rb[i] * 1.0e-6;
      const double fd_va =
          (eval_rzk(ra[i] + ha, rb[i]) - eval_rzk(ra[i] - ha, rb[i])) /
          (2.0 * ha);
      const double fd_vb =
          (eval_rzk(ra[i], rb[i] + hb) - eval_rzk(ra[i], rb[i] - hb)) /
          (2.0 * hb);
      max_fd = std::max(max_fd, fd_rel(va[i], fd_va));
      max_fd = std::max(max_fd, fd_rel(vb[i], fd_vb));
    }
  }
  std::printf("PASS [4/5]: LibXC PW92 (`xc_lda_c_pw_pol_dyn`, %d fast-path "
              "pts) vs 113-bit quad: max_rel=%.2e, max_FD=%.2e\n",
              n_fast, max_rel, max_fd);
  if (n_fast < 32 || max_rel > 5.0e-15 || max_fd > 5.0e-8) {
    fail_msg(
        "LibXC PW92 quad-precision or FD consistency check exceeded tolerance");
  }
}

// ---------------------------------------------------------------------------
// 5. OT `ot_p2m_b_row` & Core `core_ppl_aux_tile8` vs 113-bit quad
// ---------------------------------------------------------------------------
void test_ot_and_core_quad() {
  // 5a. OT `ot_p2m_b_row` across all 3 branches (small, close, normal)
  alignas(64) double sj[64], sinc_j[64], sh_j[64], ch_j[64], cb[64], sb[64];
  const double si_cases[] = {0.0, 1.0e-7, 0.25, 0.75, 2.3};
  for (int j = 0; j < 64; ++j) {
    if (j == 0)
      sj[j] = 0.0;
    else if (j < 20)
      sj[j] = std::pow(10.0, -9.0 + 8.5 * j / 19.0);
    else if (j < 44)
      sj[j] = 0.75 + 0.005 * (j - 32); // tests close branch around 0.75
    else
      sj[j] = 0.15 * (j - 40);
    sinc_j[j] = (sj[j] == 0.0) ? 1.0 : std::sin(sj[j]) / sj[j];
    sh_j[j] = std::sin(0.5 * sj[j]);
    ch_j[j] = std::cos(0.5 * sj[j]);
  }
  double max_ot = 0.0;
  for (double si : si_cases) {
    const double sinc_i = (si == 0.0) ? 1.0 : std::sin(si) / si;
    ot_p2m_b_row(64, si, sinc_i, std::sin(0.5 * si), std::cos(0.5 * si), sj,
                 sinc_j, sh_j, ch_j, cb, sb);
    for (int j = 0; j < 64; ++j) {
      const __float128 a = 0.5Q * (static_cast<__float128>(si) + sj[j]);
      const __float128 b = 0.5Q * fabsq(static_cast<__float128>(si) - sj[j]);
      const __float128 sa = (a == 0.0Q) ? 1.0Q : sinq(a) / a;
      const __float128 sbq = (b == 0.0Q) ? 1.0Q : sinq(b) / b;
      const __float128 cb_ref = -0.5Q * sa * sbq;
      const __float128 x =
          fmaxq(static_cast<__float128>(si), static_cast<__float128>(sj[j]));
      const __float128 y =
          fminq(static_cast<__float128>(si), static_cast<__float128>(sj[j]));
      __float128 sb_ref = 0.0Q;
      if (x == 0.0Q && y == 0.0Q) {
        sb_ref = -1.0Q / 6.0Q;
      } else if (fabsq(x - y) < 1.0e-12Q * (1.0Q + x)) {
        // Diagonal limit: d(sinc(x))/d(x^2) = (x*cos(x) - sin(x)) / (2 * x^3)
        sb_ref = (x < 1.0e-5Q) ? (-1.0Q / 6.0Q + x * x / 60.0Q)
                               : (x * cosq(x) - sinq(x)) / (2.0Q * x * x * x);
      } else {
        const __float128 sx = (x == 0.0Q) ? 1.0Q : sinq(x) / x;
        const __float128 sy = (y == 0.0Q) ? 1.0Q : sinq(y) / y;
        sb_ref = (sx - sy) / ((x + y) * (x - y));
      }
      max_ot = std::max(max_ot, true_rel_q(cb[j], cb_ref));
      max_ot = std::max(max_ot, true_rel_q(sb[j], sb_ref));
    }
  }

  // 5b. Core PPL `core_ppl_aux_tile8` across [0, 707.5] + exact underflow >=
  // 746
  alignas(64) double rho[8] = {0.5, 1.0, 2.0, 4.0, 0.25, 3.5, 1.5, 2.5};
  alignas(64) double tv[8] = {0.0,   1.0e-10, 0.5,   10.0,
                              100.0, 400.0,   700.0, 900.0};
  alignas(64) double sab[8] = {0.0,  1.0e-12, 0.1,   2.5,
                               50.0, 100.0,   200.0, 400.0};
  alignas(64) double cc[8] = {}, ff[8] = {}, p0[8] = {}, p1[8] = {}, p2[8] = {},
                     p3[8] = {};
  alignas(64) int8_t ok[8] = {};
  const double zetc = 1.25, c1 = -1.5, c2 = 0.8, c3 = -0.3, c4 = 0.05;
  core_ppl_aux_tile8(rho, tv, sab, zetc, c1, c2, c3, c4, cc, ff, p0, p1, p2, p3,
                     ok);
  double max_core = 0.0;
  for (int i = 0; i < 8; ++i) {
    if (ok[i] != 1)
      fail_msg("core_ppl_aux_tile8 unexpectedly flagged ok=0 on valid range");
    const __float128 q = static_cast<__float128>(rho[i]) + zetc;
    const __float128 fq = static_cast<__float128>(zetc) / q;
    const __float128 xarg = -(static_cast<__float128>(sab[i]) +
                              static_cast<__float128>(tv[i]) * fq);
    const __float128 piq = M_PIq / q;
    const __float128 cc_ref =
        (xarg <= -746.0Q) ? 0.0Q : (piq * sqrtq(piq) * expq(xarg));
    max_core = std::max(max_core, true_rel_q(ff[i], fq));
    max_core = std::max(max_core, true_rel_q(cc[i], cc_ref));
  }
  std::printf("PASS [5/5]: OT `ot_p2m_b_row` (max_rel=%.2e) & Core "
              "`core_ppl_aux_tile8` (max_rel=%.2e) vs 113-bit quad\n",
              max_ot, max_core);
  if (max_ot > 5.0e-15 || max_core > 2.0e-15) {
    fail_msg("OT or Core PPL aux quad-precision check exceeded tolerance");
  }
}

} // namespace

int main() {
  test_pbe_rks_quad_and_fd();
  test_pbe_uks_quad_and_fd();
  test_vdw_q0_quad_and_fd();
  test_libxc_pw92_quad_and_fd();
  test_ot_and_core_quad();
  std::printf("ALL 5 INDEPENDENT 113-BIT QUAD-PRECISION & FINITE-DIFFERENCE "
              "SUITES PASSED.\n");
  return 0;
}
