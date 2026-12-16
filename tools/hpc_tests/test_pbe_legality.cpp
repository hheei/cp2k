/*----------------------------------------------------------------------------*/
/*  CP2K MLIR — Built-in PBE (RKS & UKS) Legality Test                        */
/*  Verifies MLIR `xc_pbe_lda_d1` & `xc_pbe_lsd_d1` (dynamic ABI) against     */
/*  verbatim CP2K Maple reference formulas (`src/xc/xc_pbe.F`) under ASan+UB. */
/*----------------------------------------------------------------------------*/
#include "cp2k_xc_c_api.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884197;

/* Verbatim translation of CP2K src/xc/xc_pbe.F pbe_lda_calc lines 489-659 */
void ref_pbe_lda(int64_t n, int32_t grad_deriv, double eps_rho, double kappa,
                 double beta, double mu, double scale_ex, double scale_ec,
                 const double *rho, const double *norm_drho, double *e_0,
                 double *e_rho, double *e_ndrho) {
  const double gamma_var = (1.0 - std::log(2.0)) / (kPi * kPi);
  const double p_1 = 1.0, A_1 = 0.031091, alpha_1_1 = 0.21370;
  const double beta_1_1 = 7.5957, beta_2_1 = 3.5876, beta_3_1 = 1.6382,
               beta_4_1 = 0.49294;
  const double t1 = std::pow(3.0, 1.0 / 3.0);
  const double t2 = std::pow(4.0, 1.0 / 3.0);
  const double t3 = t2 * t2;
  const double t4 = t1 * t3;
  const double t5 = 1.0 / kPi;
  const double t69 = kPi * kPi;

  for (int64_t ii = 0; ii < n; ++ii) {
    const double my_rho = rho[ii];
    if (my_rho > eps_rho) {
      const double my_norm_drho = norm_drho[ii];
      const double t6 = 1.0 / my_rho;
      const double t7 = t5 * t6;
      const double t8 = std::pow(t7, 1.0 / 3.0);
      const double rs = t4 * t8 / 4.0;
      const double t11 = 1.0 + alpha_1_1 * rs;
      const double t13 = 1.0 / A_1;
      const double t14 = std::sqrt(rs);
      const double t17 = t14 * rs;
      const double t19 = p_1 + 1.0;
      const double t20 = std::pow(rs, t19);
      const double t21 = beta_4_1 * t20;
      const double t22 = beta_1_1 * t14 + beta_2_1 * rs + beta_3_1 * t17 + t21;
      const double t26 = 1.0 + t13 / t22 / 2.0;
      const double t27 = std::log(t26);
      const double e_c_u_0 = -2.0 * A_1 * t11 * t27;
      const double t70 = t69 * my_rho;
      const double t71 = std::pow(t70, 1.0 / 3.0);
      const double k_f = t1 * t71;
      const double t72 = k_f * t5;
      const double t73 = std::sqrt(t72);
      const double k_s = 2.0 * t73;
      const double t74 = 1.0 / k_s;
      const double t75 = my_norm_drho * t74;
      const double t = t75 * t6 / 2.0;
      const double t77 = 1.0 / gamma_var;
      const double t78 = beta * t77;
      const double t80 = std::exp(-e_c_u_0 * t77);
      const double t81 = -1.0 + t80;
      const double A = t78 / t81;
      const double t83 = t * t;
      const double t84 = A * t83;
      const double t85 = 1.0 + t84;
      const double t86 = t83 * t85;
      const double t87 = A * A;
      const double t88 = t83 * t83;
      const double t90 = 1.0 + t84 + t87 * t88;
      const double t91 = 1.0 / t90;
      const double t94 = 1.0 + t78 * t86 * t91;
      const double t95 = std::log(t94);
      const double epsilon_cGGA = e_c_u_0 + gamma_var * t95;
      const double kf = k_f;
      const double ex_unif = -0.75 * t5 * kf;
      const double t98 = 1.0 / kf;
      const double t99 = my_norm_drho * t98;
      const double s = t99 * t6 / 2.0;
      const double t101 = s * s;
      const double t103 = 1.0 / kappa;
      const double t105 = 1.0 + mu * t101 * t103;
      const double Fx = 1.0 + kappa - kappa / t105;
      const double t108 = my_rho * ex_unif;

      if (grad_deriv >= 0) {
        e_0[ii] += scale_ex * t108 * Fx + scale_ec * my_rho * epsilon_cGGA;
      }

      const double t111 = t8 * t8;
      const double t113 = (1.0 / t111) * t5;
      const double t114 = my_rho * my_rho;
      const double t115 = 1.0 / t114;
      const double rsrho = -t4 * t113 * t115 / 12.0;
      const double t119 = A_1 * alpha_1_1;
      const double t123 = t22 * t22;
      const double t124 = 1.0 / t123;
      const double t125 = t11 * t124;
      const double t126 = 1.0 / t14;
      const double t127 = beta_1_1 * t126;
      const double t131 = beta_3_1 * t14;
      const double t135 = 1.0 / rs;
      const double t138 = t127 * rsrho / 2.0 + beta_2_1 * rsrho +
                          1.5 * t131 * rsrho + t21 * t19 * rsrho * t135;
      const double t139 = 1.0 / t26;
      const double t140 = t138 * t139;
      const double e_c_u_0rho = -2.0 * t119 * rsrho * t27 + t125 * t140;
      const double t142 = t71 * t71;
      const double k_frho = t1 / t142 * t69 / 3.0;
      const double t146 = 1.0 / t73;
      const double k_srho = t146 * k_frho * t5;
      const double t148 = k_s * k_s;
      const double t149 = 1.0 / t148;
      const double t150 = my_norm_drho * t149;
      const double t151 = t6 * k_srho;
      const double t153 = t75 * t115;
      const double trho = -t150 * t151 / 2.0 - t153 / 2.0;
      const double t155 = gamma_var * gamma_var;
      const double t157 = beta / t155;
      const double t158 = t81 * t81;
      const double t159 = 1.0 / t158;
      const double Arho = t157 * t159 * e_c_u_0rho * t80;
      const double t162 = t78 * t;
      const double t163 = t85 * t91;
      const double t164 = t163 * trho;
      const double t167 = Arho * t83;
      const double t168 = A * t;
      const double t170 = 2.0 * t168 * trho;
      const double t171 = t167 + t170;
      const double t175 = t78 * t83;
      const double t176 = t90 * t90;
      const double t177 = 1.0 / t176;
      const double t178 = t85 * t177;
      const double t179 = A * t88;
      const double t182 = t83 * t;
      const double t183 = t87 * t182;
      const double t186 = t167 + t170 + 2.0 * t179 * Arho + 4.0 * t183 * trho;
      const double t187 = t178 * t186;
      const double t189 =
          2.0 * t162 * t164 + t78 * t83 * t171 * t91 - t175 * t187;
      const double t190 = gamma_var * t189;
      const double t191 = 1.0 / t94;
      const double epsilon_cGGArho = e_c_u_0rho + t190 * t191;
      const double kfrho = k_frho;
      const double ex_unifrho = -0.75 * t5 * kfrho;
      const double t195 = kf * kf;
      const double t196 = 1.0 / t195;
      const double t197 = my_norm_drho * t196;
      const double t198 = t6 * kfrho;
      const double t200 = t99 * t115;
      const double srho = -t197 * t198 / 2.0 - t200 / 2.0;
      const double t202 = t105 * t105;
      const double t204 = (1.0 / t202) * mu;
      const double Fxrho = 2.0 * t204 * s * srho;
      const double t208 = my_rho * ex_unifrho;

      if (grad_deriv >= 1 || grad_deriv == -1) {
        e_rho[ii] += scale_ex * (ex_unif * Fx + t208 * Fx + t108 * Fxrho) +
                     scale_ec * (epsilon_cGGA + my_rho * epsilon_cGGArho);
      }

      const double tnorm_drho = t74 * t6 / 2.0;
      const double t214 = t163 * tnorm_drho;
      const double t217 = t78 * t182;
      const double t218 = A * tnorm_drho;
      const double t226 = 2.0 * t168 * tnorm_drho + 4.0 * t183 * tnorm_drho;
      const double t229 =
          2.0 * t162 * t214 + 2.0 * t217 * t218 * t91 - t175 * t178 * t226;
      const double Hnorm_drho = gamma_var * t229 * t191;
      const double snorm_drho = t98 * t6 / 2.0;
      const double Fxnorm_drho = 2.0 * t204 * s * snorm_drho;

      if (grad_deriv >= 1 || grad_deriv == -1) {
        e_ndrho[ii] +=
            scale_ex * t108 * Fxnorm_drho + scale_ec * my_rho * Hnorm_drho;
      }
    }
  }
}

/* Verbatim translation of CP2K src/xc/xc_pbe.F pbe_lsd_calc lines 1575-1956 */
void ref_pbe_lsd(int64_t n, int32_t grad_deriv, double eps_rho, double kappa,
                 double beta, double mu, double scale_ex, double scale_ec,
                 const double *rhoa, const double *rhob,
                 const double *norm_drho, const double *norm_drhoa,
                 const double *norm_drhob, double *e_0, double *e_ra,
                 double *e_rb, double *e_ndr, double *e_ndra, double *e_ndrb) {
  const double gamma_var = (1.0 - std::log(2.0)) / (kPi * kPi);
  const double p_1 = 1.0, A_1 = 0.031091, alpha_1_1 = 0.21370;
  const double beta_1_1 = 7.5957, beta_2_1 = 3.5876, beta_3_1 = 1.6382,
               beta_4_1 = 0.49294;
  const double p_2 = 1.0, A_2 = 0.015545, alpha_1_2 = 0.20548;
  const double beta_1_2 = 14.1189, beta_2_2 = 6.1977, beta_3_2 = 3.3662,
               beta_4_2 = 0.62517;
  const double p_3 = 1.0, A_3 = 0.016887, alpha_1_3 = 0.11125;
  const double beta_1_3 = 10.357, beta_2_3 = 3.6231, beta_3_3 = 0.88026,
               beta_4_3 = 0.49671;
  const double t3 = std::pow(3.0, 1.0 / 3.0);
  const double t4 = std::pow(4.0, 1.0 / 3.0);
  const double t5 = t4 * t4;
  const double t6 = t3 * t5;
  const double t7 = 1.0 / kPi;
  const double t90 = kPi * kPi;
  const double eps_clamp = std::numeric_limits<double>::epsilon() * 1.0e4;

  for (int64_t ii = 0; ii < n; ++ii) {
    double my_rhoa = rhoa[ii] > 0.0 ? rhoa[ii] : 0.0;
    double my_rhob = rhob[ii] > 0.0 ? rhob[ii] : 0.0;
    double my_rho = my_rhoa + my_rhob;
    if (my_rho > eps_rho) {
      if (my_rhoa < eps_clamp)
        my_rhoa = eps_clamp;
      if (my_rhob < eps_clamp)
        my_rhob = eps_clamp;
      my_rho = my_rhoa + my_rhob;
      const double my_norm_drho = norm_drho[ii];
      const double my_norm_drhoa = norm_drhoa[ii];
      const double my_norm_drhob = norm_drhob[ii];

      const double t1 = my_rhoa - my_rhob;
      const double t2 = 1.0 / my_rho;
      const double chi = t1 * t2;
      const double t8 = t7 * t2;
      const double t9 = std::pow(t8, 1.0 / 3.0);
      const double rs = t6 * t9 / 4.0;
      const double t12 = 1.0 + alpha_1_1 * rs;
      const double t14 = 1.0 / A_1;
      const double t15 = std::sqrt(rs);
      const double t18 = t15 * rs;
      const double t20 = p_1 + 1.0;
      const double t21 = std::pow(rs, t20);
      const double t22 = beta_4_1 * t21;
      const double t23 = beta_1_1 * t15 + beta_2_1 * rs + beta_3_1 * t18 + t22;
      const double t27 = 1.0 + t14 / t23 / 2.0;
      const double t28 = std::log(t27);
      const double e_c_u_0 = -2.0 * A_1 * t12 * t28;
      const double t32 = 1.0 + alpha_1_2 * rs;
      const double t34 = 1.0 / A_2;
      const double t38 = p_2 + 1.0;
      const double t39 = std::pow(rs, t38);
      const double t40 = beta_4_2 * t39;
      const double t41 = beta_1_2 * t15 + beta_2_2 * rs + beta_3_2 * t18 + t40;
      const double t45 = 1.0 + t34 / t41 / 2.0;
      const double t46 = std::log(t45);
      const double t50 = 1.0 + alpha_1_3 * rs;
      const double t52 = 1.0 / A_3;
      const double t56 = p_3 + 1.0;
      const double t57 = std::pow(rs, t56);
      const double t58 = beta_4_3 * t57;
      const double t59 = beta_1_3 * t15 + beta_2_3 * rs + beta_3_3 * t18 + t58;
      const double t63 = 1.0 + t52 / t59 / 2.0;
      const double t64 = std::log(t63);
      const double alpha_c = 2.0 * A_3 * t50 * t64;
      const double t66 = std::pow(2.0, 1.0 / 3.0);
      const double t69 = 1.0 / (2.0 * t66 - 2.0);
      const double t70 = 1.0 + chi;
      const double t71 = std::pow(t70, 1.0 / 3.0);
      const double t72 = t71 * t70;
      const double t73 = 1.0 - chi;
      const double t74 = std::pow(t73, 1.0 / 3.0);
      const double t75 = t74 * t73;
      const double f = (t72 + t75 - 2.0) * t69;
      const double t77 = alpha_c * f;
      const double t78 = (9.0 / 8.0) / t69;
      const double t79 = chi * chi;
      const double t80 = t79 * t79;
      const double t82 = t78 * (1.0 - t80);
      const double t84 = -2.0 * A_2 * t32 * t46 - e_c_u_0;
      const double t85 = t84 * f;
      const double epsilon_c_unif = e_c_u_0 + t77 * t82 + t85 * t80;
      const double t87 = t71 * t71;
      const double t88 = t74 * t74;
      const double phi = t87 / 2.0 + t88 / 2.0;
      const double t91 = t90 * my_rho;
      const double t92 = std::pow(t91, 1.0 / 3.0);
      const double t93 = t3 * t92 * t7;
      const double t94 = std::sqrt(t93);
      const double k_s = 2.0 * t94;
      const double t95 = 1.0 / phi;
      const double t96 = my_norm_drho * t95;
      const double t97 = 1.0 / k_s;
      const double t98 = t97 * t2;
      const double t = t96 * t98 / 2.0;
      const double t100 = 1.0 / gamma_var;
      const double t101 = beta * t100;
      const double t102 = epsilon_c_unif * t100;
      const double t103 = phi * phi;
      const double t104 = t103 * phi;
      const double t105 = 1.0 / t104;
      const double t107 = std::exp(-t102 * t105);
      const double t108 = t107 - 1.0;
      const double A = t101 / t108;
      const double t110 = gamma_var * t104;
      const double t111 = t * t;
      const double t112 = A * t111;
      const double t113 = 1.0 + t112;
      const double t115 = A * A;
      const double t116 = t111 * t111;
      const double t118 = 1.0 + t112 + t115 * t116;
      const double t119 = 1.0 / t118;
      const double t122 = 1.0 + t101 * t111 * t113 * t119;
      const double t123 = std::log(t122);
      const double epsilon_cGGA = epsilon_c_unif + t110 * t123;
      const double t124 = t3 * t66;
      const double t125 = t90 * my_rhoa;
      const double t126 = std::pow(t125, 1.0 / 3.0);
      const double kf_a = t124 * t126;
      const double ex_unif_a = -0.75 * t7 * kf_a;
      const double t129 = 1.0 / kf_a;
      const double t130 = my_norm_drhoa * t129;
      const double t131 = 1.0 / my_rhoa;
      const double s_a = t130 * t131 / 2.0;
      const double t133 = s_a * s_a;
      const double t135 = 1.0 / kappa;
      const double t137 = 1.0 + mu * t133 * t135;
      const double Fx_a = 1.0 + kappa - kappa / t137;
      const double t140 = my_rhoa * ex_unif_a;
      const double t142 = t90 * my_rhob;
      const double t143 = std::pow(t142, 1.0 / 3.0);
      const double kf_b = t124 * t143;
      const double ex_unif_b = -0.75 * t7 * kf_b;
      const double t146 = 1.0 / kf_b;
      const double t147 = my_norm_drhob * t146;
      const double t148 = 1.0 / my_rhob;
      const double s_b = t147 * t148 / 2.0;
      const double t150 = s_b * s_b;
      const double t153 = 1.0 + mu * t150 * t135;
      const double Fx_b = 1.0 + kappa - kappa / t153;
      const double t156 = my_rhob * ex_unif_b;

      if (grad_deriv >= 0) {
        e_0[ii] += scale_ex * (t140 * Fx_a + t156 * Fx_b) +
                   scale_ec * my_rho * epsilon_cGGA;
      }

      const double t162 = my_rho * my_rho;
      const double t163 = 1.0 / t162;
      const double t164 = t1 * t163;
      const double chirhoa = t2 - t164;
      const double t165 = t9 * t9;
      const double t167 = (1.0 / t165) * t7;
      const double rsrhoa = -t6 * t167 * t163 / 12.0;
      const double t171 = A_1 * alpha_1_1;
      const double t175 = t23 * t23;
      const double t176 = 1.0 / t175;
      const double t177 = t12 * t176;
      const double t178 = 1.0 / t15;
      const double t179 = beta_1_1 * t178;
      const double t183 = beta_3_1 * t15;
      const double t187 = 1.0 / rs;
      const double t190 = t179 * rsrhoa / 2.0 + beta_2_1 * rsrhoa +
                          1.5 * t183 * rsrhoa + t22 * t20 * rsrhoa * t187;
      const double t191 = 1.0 / t27;
      const double e_c_u_0rhoa =
          -2.0 * t171 * rsrhoa * t28 + t177 * t190 * t191;
      const double t194 = A_2 * alpha_1_2;
      const double t198 = t41 * t41;
      const double t199 = 1.0 / t198;
      const double t200 = t32 * t199;
      const double t201 = beta_1_2 * t178;
      const double t205 = beta_3_2 * t15;
      const double t211 = t201 * rsrhoa / 2.0 + beta_2_2 * rsrhoa +
                          1.5 * t205 * rsrhoa + t40 * t38 * rsrhoa * t187;
      const double t212 = 1.0 / t45;
      const double e_c_u_1rhoa =
          -2.0 * t194 * rsrhoa * t46 + t200 * t211 * t212;
      const double t215 = A_3 * alpha_1_3;
      const double t219 = t59 * t59;
      const double t220 = 1.0 / t219;
      const double t221 = t50 * t220;
      const double t222 = beta_1_3 * t178;
      const double t226 = beta_3_3 * t15;
      const double t232 = t222 * rsrhoa / 2.0 + beta_2_3 * rsrhoa +
                          1.5 * t226 * rsrhoa + t58 * t56 * rsrhoa * t187;
      const double t233 = 1.0 / t63;
      const double alpha_crhoa = 2.0 * t215 * rsrhoa * t64 - t221 * t232 * t233;
      const double frhoa =
          (4.0 / 3.0 * t71 * chirhoa - 4.0 / 3.0 * t74 * chirhoa) * t69;
      const double t244 = t79 * chi;
      const double t245 = t78 * t244;
      const double epsilon_c_unifrhoa =
          e_c_u_0rhoa + alpha_crhoa * f * t82 + alpha_c * frhoa * t82 -
          4.0 * t77 * t245 * chirhoa + (e_c_u_1rhoa - e_c_u_0rhoa) * f * t80 +
          t84 * frhoa * t80 + 4.0 * t85 * t244 * chirhoa;
      const double t257 = 1.0 / t71;
      const double t259 = 1.0 / t74;
      const double phirhoa = t257 * chirhoa / 3.0 - t259 * chirhoa / 3.0;
      const double t262 = t92 * t92;
      const double k_frhoa = t3 / t262 * t90 / 3.0;
      const double t266 = 1.0 / t94;
      const double k_srhoa = t266 * k_frhoa * t7;
      const double t268 = 1.0 / t103;
      const double t269 = my_norm_drho * t268;
      const double t272 = k_s * k_s;
      const double t273 = 1.0 / t272;
      const double t274 = t273 * t2;
      const double t277 = t97 * t163;
      const double t278 = t96 * t277;
      const double trhoa =
          -t269 * t98 * phirhoa / 2.0 - t96 * t274 * k_srhoa / 2.0 - t278 / 2.0;
      const double t280 = t108 * t108;
      const double t281 = 1.0 / t280;
      const double t282 = epsilon_c_unifrhoa * t100;
      const double t284 = t103 * t103;
      const double t285 = 1.0 / t284;
      const double t289 = -t282 * t105 + 3.0 * t102 * t285 * phirhoa;
      const double Arhoa = -t101 * t281 * t289 * t107;
      const double t293 = gamma_var * t103;
      const double t297 = t101 * t;
      const double t298 = t113 * t119;
      const double t302 = Arhoa * t111;
      const double t303 = A * t;
      const double t305 = 2.0 * t303 * trhoa;
      const double t306 = t302 + t305;
      const double t310 = t101 * t111;
      const double t311 = t118 * t118;
      const double t312 = 1.0 / t311;
      const double t313 = t113 * t312;
      const double t314 = A * t116;
      const double t317 = t111 * t;
      const double t318 = t115 * t317;
      const double t321 = t302 + t305 + 2.0 * t314 * Arhoa + 4.0 * t318 * trhoa;
      const double t324 = 2.0 * t297 * t298 * trhoa +
                          t101 * t111 * t306 * t119 - t310 * t313 * t321;
      const double t325 = 1.0 / t122;
      const double epsilon_cGGArhoa =
          epsilon_c_unifrhoa + 3.0 * t293 * t123 * phirhoa + t110 * t324 * t325;
      const double t329 = t126 * t126;
      const double kf_arhoa = t124 / t329 * t90 / 3.0;
      const double ex_unif_arhoa = -0.75 * t7 * kf_arhoa;
      const double t335 = kf_a * kf_a;
      const double t337 = my_norm_drhoa / t335;
      const double t340 = my_rhoa * my_rhoa;
      const double s_arhoa = -t337 * t131 * kf_arhoa / 2.0 - t130 / t340 / 2.0;
      const double t344 = t137 * t137;
      const double t346 = (1.0 / t344) * mu;
      const double Fx_arhoa = 2.0 * t346 * s_a * s_arhoa;
      const double t350 = my_rhoa * ex_unif_arhoa;

      const double chirhob = -t2 - t164;
      const double e_c_u_0rhob = e_c_u_0rhoa;
      const double e_c_u_1rhob = e_c_u_1rhoa;
      const double alpha_crhob = alpha_crhoa;
      const double frhob =
          (4.0 / 3.0 * t71 * chirhob - 4.0 / 3.0 * t74 * chirhob) * t69;
      const double epsilon_c_unifrhob =
          e_c_u_0rhob + alpha_crhob * f * t82 + alpha_c * frhob * t82 -
          4.0 * t77 * t245 * chirhob + (e_c_u_1rhob - e_c_u_0rhob) * f * t80 +
          t84 * frhob * t80 + 4.0 * t85 * t244 * chirhob;
      const double phirhob = t257 * chirhob / 3.0 - t259 * chirhob / 3.0;
      const double trhob =
          -t269 * t98 * phirhob / 2.0 - t96 * t274 * k_srhoa / 2.0 - t278 / 2.0;
      const double t427 = epsilon_c_unifrhob * t100;
      const double t432 = -t427 * t105 + 3.0 * t102 * t285 * phirhob;
      const double Arhob = -t101 * t281 * t432 * t107;
      const double t442 = Arhob * t111;
      const double t444 = 2.0 * t303 * trhob;
      const double t445 = t442 + t444;
      const double t453 = t442 + t444 + 2.0 * t314 * Arhob + 4.0 * t318 * trhob;
      const double t456 = 2.0 * t297 * t298 * trhob +
                          t101 * t111 * t445 * t119 - t310 * t313 * t453;
      const double epsilon_cGGArhob =
          epsilon_c_unifrhob + 3.0 * t293 * t123 * phirhob + t110 * t456 * t325;
      const double t460 = t143 * t143;
      const double kf_brhob = t124 / t460 * t90 / 3.0;
      const double ex_unif_brhob = -0.75 * t7 * kf_brhob;
      const double t466 = kf_b * kf_b;
      const double t468 = my_norm_drhob / t466;
      const double t471 = my_rhob * my_rhob;
      const double s_brhob = -t468 * t148 * kf_brhob / 2.0 - t147 / t471 / 2.0;
      const double t475 = t153 * t153;
      const double t477 = (1.0 / t475) * mu;
      const double Fx_brhob = 2.0 * t477 * s_b * s_brhob;
      const double t481 = my_rhob * ex_unif_brhob;

      const double tnorm_drho = t95 * t97 * t2 / 2.0;
      const double t493 = t101 * t317;
      const double t494 = A * tnorm_drho;
      const double t502 = 2.0 * t303 * tnorm_drho + 4.0 * t318 * tnorm_drho;
      const double t505 = 2.0 * t297 * t298 * tnorm_drho +
                          2.0 * t493 * t494 * t119 - t310 * t313 * t502;
      const double Hnorm_drho = t110 * t505 * t325;
      const double Fx_anorm_drhoa = 2.0 * t346 * s_a * (t129 * t131 / 2.0);
      const double Fx_bnorm_drhob = 2.0 * t477 * s_b * (t146 * t148 / 2.0);

      if (grad_deriv >= 1 || grad_deriv == -1) {
        e_ra[ii] +=
            scale_ex * (ex_unif_a * Fx_a + t350 * Fx_a + t140 * Fx_arhoa) +
            scale_ec * (epsilon_cGGA + my_rho * epsilon_cGGArhoa);
        e_rb[ii] +=
            scale_ex * (ex_unif_b * Fx_b + t481 * Fx_b + t156 * Fx_brhob) +
            scale_ec * (epsilon_cGGA + my_rho * epsilon_cGGArhob);
        e_ndr[ii] += scale_ec * my_rho * Hnorm_drho;
        e_ndra[ii] += scale_ex * t140 * Fx_anorm_drhoa;
        e_ndrb[ii] += scale_ex * t156 * Fx_bnorm_drhob;
      }
    }
  }
}

double rel_err(double a, double b) {
  const double denom = std::max(1.0, std::max(std::abs(a), std::abs(b)));
  return std::abs(a - b) / denom;
}

} // namespace

int main() {
  struct PbeParam {
    const char *name;
    double kappa, beta, mu;
  };
  const PbeParam params[] = {
      {"PBE_orig", 0.804, 0.066725, 0.066725 * kPi * kPi / 3.0},
      {"revPBE", 1.245, 0.066725, 0.066725 * kPi * kPi / 3.0},
      {"PBEsol", 0.804, 0.046, 10.0 / 81.0},
  };
  const double scales[][2] = {{1.0, 1.0}, {0.75, 1.0}, {1.0, 0.0}, {0.0, 1.0}};
  const int32_t derivs[] = {1, 0, -1};
  const int64_t lengths[] = {1, 13, 64, 137, 4099};
  const double eps_rho = 1.0e-10;

  double max_lda = 0.0, max_lsd_int = 0.0, max_lsd_clamp = 0.0;

  for (const auto &p : params) {
    for (const auto &sc : scales) {
      for (int32_t gd : derivs) {
        for (int64_t n : lengths) {
          std::vector<double> rho(n), ndrho(n);
          std::vector<double> e0_m(n), er_m(n), end_m(n);
          std::vector<double> e0_r(n), er_r(n), end_r(n);

          for (int64_t i = 0; i < n; ++i) {
            if (i % 17 == 0) {
              rho[i] = 0.0;
              ndrho[i] = 1.0;
            } else if (i % 17 == 1) {
              rho[i] = -1.0e-6;
              ndrho[i] = 0.5;
            } else if (i % 17 == 2) {
              rho[i] = 0.5 * eps_rho;
              ndrho[i] = 0.1;
            } else if (i % 17 == 3) {
              rho[i] = 1.0001 * eps_rho;
              ndrho[i] = 0.0;
            } else {
              const double u = static_cast<double>((i * 37) % 1000) / 1000.0;
              rho[i] = std::pow(10.0, -9.8 + 11.8 * u);
              const double v =
                  static_cast<double>((i * 53 + 11) % 1000) / 1000.0;
              ndrho[i] = (i % 11 == 0) ? 0.0
                                       : std::pow(10.0, -6.0 + 9.0 * v) *
                                             std::min(1.0, rho[i] * 1e4);
            }
            e0_m[i] = e0_r[i] = 0.125 * static_cast<double>(i % 7) - 0.3;
            er_m[i] = er_r[i] = -0.25 * static_cast<double>(i % 5) + 0.1;
            end_m[i] = end_r[i] = 0.05 * static_cast<double>(i % 9);
          }

          cp2k_mlir_xc_pbe_lda(n, gd, eps_rho, p.kappa, p.beta, p.mu, sc[0],
                               sc[1], rho.data(), ndrho.data(), e0_m.data(),
                               er_m.data(), end_m.data());
          ref_pbe_lda(n, gd, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1],
                      rho.data(), ndrho.data(), e0_r.data(), er_r.data(),
                      end_r.data());

          for (int64_t i = 0; i < n; ++i) {
            if (!std::isfinite(e0_m[i]) || !std::isfinite(er_m[i]) ||
                !std::isfinite(end_m[i])) {
              std::fprintf(stderr,
                           "FAIL LDA non-finite (%s gd=%d n=%lld i=%lld)\n",
                           p.name, gd, (long long)n, (long long)i);
              return 1;
            }
            max_lda = std::max(max_lda, rel_err(e0_m[i], e0_r[i]));
            max_lda = std::max(max_lda, rel_err(er_m[i], er_r[i]));
            max_lda = std::max(max_lda, rel_err(end_m[i], end_r[i]));
          }

          /* LSD test */
          std::vector<double> rhoa(n), rhob(n), ndt(n), nda(n), ndb(n);
          std::vector<double> le0_m(n), lra_m(n), lrb_m(n), lndr_m(n),
              lnda_m(n), lndb_m(n);
          std::vector<double> le0_r(n), lra_r(n), lrb_r(n), lndr_r(n),
              lnda_r(n), lndb_r(n);

          for (int64_t i = 0; i < n; ++i) {
            if (i % 19 == 0) {
              rhoa[i] = 0.0;
              rhob[i] = 0.0;
            } else if (i % 19 == 1) {
              rhoa[i] = 1.0;
              rhob[i] = 0.0; /* tests EPSILON*1e4 clamp! */
            } else if (i % 19 == 2) {
              rhoa[i] = -1e-4;
              rhob[i] = 0.25;
            } else if (i % 19 == 3) {
              rhoa[i] = 1e-12;
              rhob[i] = 5e-3;
            } else {
              const double u = static_cast<double>((i * 41) % 1000) / 1000.0;
              const double rtot = std::pow(10.0, -9.5 + 11.5 * u);
              const double pol = static_cast<double>((i * 29) % 1000) / 1000.0;
              rhoa[i] = rtot * pol;
              rhob[i] = rtot * (1.0 - pol);
            }
            const double s_lim = std::min(
                1.0, (std::max(0.0, rhoa[i]) + std::max(0.0, rhob[i])) * 1e4);
            nda[i] = (i % 13 == 0) ? 0.0 : 0.3 * s_lim * (1.0 + (i % 7));
            ndb[i] = (i % 11 == 0) ? 0.0 : 0.25 * s_lim * (1.0 + (i % 5));
            ndt[i] = 0.8 * (nda[i] + ndb[i]);
            le0_m[i] = le0_r[i] = 0.2 * (i % 5);
            lra_m[i] = lra_r[i] = -0.1 * (i % 7);
            lrb_m[i] = lrb_r[i] = 0.3 * (i % 3);
            lndr_m[i] = lndr_r[i] = -0.05 * (i % 4);
            lnda_m[i] = lnda_r[i] = 0.07 * (i % 6);
            lndb_m[i] = lndb_r[i] = -0.09 * (i % 8);
          }

          cp2k_mlir_xc_pbe_lsd(n, gd, eps_rho, p.kappa, p.beta, p.mu, sc[0],
                               sc[1], rhoa.data(), rhob.data(), ndt.data(),
                               nda.data(), ndb.data(), le0_m.data(),
                               lra_m.data(), lrb_m.data(), lndr_m.data(),
                               lnda_m.data(), lndb_m.data());
          ref_pbe_lsd(n, gd, eps_rho, p.kappa, p.beta, p.mu, sc[0], sc[1],
                      rhoa.data(), rhob.data(), ndt.data(), nda.data(),
                      ndb.data(), le0_r.data(), lra_r.data(), lrb_r.data(),
                      lndr_r.data(), lnda_r.data(), lndb_r.data());

          for (int64_t i = 0; i < n; ++i) {
            if (!std::isfinite(le0_m[i]) || !std::isfinite(lra_m[i]) ||
                !std::isfinite(lrb_m[i]) || !std::isfinite(lndr_m[i]) ||
                !std::isfinite(lnda_m[i]) || !std::isfinite(lndb_m[i])) {
              std::fprintf(stderr,
                           "FAIL LSD non-finite (%s gd=%d n=%lld i=%lld)\n",
                           p.name, gd, (long long)n, (long long)i);
              return 1;
            }
            const double e_pt = std::max(
                {rel_err(le0_m[i], le0_r[i]), rel_err(lra_m[i], lra_r[i]),
                 rel_err(lrb_m[i], lrb_r[i]), rel_err(lndr_m[i], lndr_r[i]),
                 rel_err(lnda_m[i], lnda_r[i]), rel_err(lndb_m[i], lndb_r[i])});
            if (rhoa[i] > 1.0e-8 && rhob[i] > 1.0e-8) {
              max_lsd_int = std::max(max_lsd_int, e_pt);
            } else {
              max_lsd_clamp = std::max(max_lsd_clamp, e_pt);
            }
          }
        }
      }
    }
  }

  std::printf(
      "[PASS] MLIR PBE legality (vs verbatim Maple xc_pbe.F): "
      "max_rel_lda=%.3e, max_rel_lsd_int=%.3e, max_rel_lsd_clamp=%.3e\n",
      max_lda, max_lsd_int, max_lsd_clamp);
  /* Verbatim Maple ref_pbe_lda itself loses ~4.7e-14 on rho~1e-10 via exp(x)-1
   * / log(1+u); independent 113-bit quad-precision accuracy (<= 5e-15) is
   * verified in test_math_accuracy. */
  if (max_lda > 1.0e-13 || max_lsd_int > 1.0e-14 || max_lsd_clamp > 1.0e-11) {
    std::fprintf(stderr, "FAIL: error exceeds tolerance!\n");
    return 1;
  }

  /* Regression: UKS d0 & d1 with NaN total gradient (ndrho) and finite spin
   * gradients (ndrhoa, ndrhob) must propagate NaN into e_0 (not finite ~710.188
   * from log1p_f64 bit decomposition), while inactive vacuum lanes stay 0. */
  for (int64_t n : {int64_t(1), int64_t(8), int64_t(65)}) {
    for (int sc_idx = 0; sc_idx < 2; ++sc_idx) {
      const double sc_ex = (sc_idx == 0) ? 1.0 : 0.0;
      const double sc_ec = 1.0;
      std::vector<double> ra(n, 0.25), rb(n, 0.20);
      std::vector<double> ndt(n, 0.1), nda(n, 0.05), ndb(n, 0.05);
      std::vector<double> e0(n, 0.0), era(n, 0.0), erb(n, 0.0);
      std::vector<double> endr(n, 0.0), enda(n, 0.0), endb(n, 0.0);
      const int64_t p = n - 1;
      ndt[p] = std::numeric_limits<double>::quiet_NaN();
      cp2k_mlir_xc_pbe_lsd(n, 0, eps_rho, 0.804, 0.066725, 0.219515, sc_ex,
                           sc_ec, ra.data(), rb.data(), ndt.data(), nda.data(),
                           ndb.data(), e0.data(), nullptr, nullptr, nullptr,
                           nullptr, nullptr);
      if (!std::isnan(e0[p])) {
        std::fprintf(stderr,
                     "FAIL PBE UKS d0 active NaN total grad gave finite %g "
                     "(n=%lld sc_ex=%.1f)\n",
                     e0[p], (long long)n, sc_ex);
        return 1;
      }
      std::fill(e0.begin(), e0.end(), 0.0);
      cp2k_mlir_xc_pbe_lsd(n, 1, eps_rho, 0.804, 0.066725, 0.219515, sc_ex,
                           sc_ec, ra.data(), rb.data(), ndt.data(), nda.data(),
                           ndb.data(), e0.data(), era.data(), erb.data(),
                           endr.data(), enda.data(), endb.data());
      if (!std::isnan(e0[p]) || !std::isnan(era[p]) || !std::isnan(erb[p]) ||
          !std::isnan(endr[p])) {
        std::fprintf(stderr, "FAIL PBE UKS d1 active NaN total grad\n");
        return 1;
      }
    }

    /* Inactive vacuum lane with NaN total gradient stays 0 with 0 FPE flags */
    std::vector<double> ra(n, 0.0), rb(n, 0.0), ndt(n, NAN), nda(n, 0.1),
        ndb(n, 0.1), e0(n, 0.0);
    std::feclearexcept(FE_ALL_EXCEPT);
    cp2k_mlir_xc_pbe_lsd(n, 0, eps_rho, 0.804, 0.066725, 0.219515, 1.0, 1.0,
                         ra.data(), rb.data(), ndt.data(), nda.data(),
                         ndb.data(), e0.data(), nullptr, nullptr, nullptr,
                         nullptr, nullptr);
    if (std::fetestexcept(FE_DIVBYZERO | FE_INVALID) != 0 || e0[n - 1] != 0.0) {
      std::fprintf(stderr, "FAIL PBE UKS d0 vacuum NaN grad trapped/nonzero\n");
      return 1;
    }
  }
  return 0;
}
