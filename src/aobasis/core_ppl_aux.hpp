/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  8-Wide SIMD GTH Local Pseudopotential Auxiliary Polynomial Kernel        */
/*----------------------------------------------------------------------------*/
#ifndef CP2K_CORE_PPL_AUX_HPP
#define CP2K_CORE_PPL_AUX_HPP

#include "../common/cp2k_simd_math.hpp"

#include <cmath>
#include <cstdint>

namespace cp2k::aobasis {

inline constexpr int kCorePplBatch = 8;

/* 8-wide vectorized GTH local pseudopotential auxiliary kernel. */
inline void core_ppl_aux_tile8(
    const double *__restrict__ rho_in, const double *__restrict__ t_in,
    const double *__restrict__ sab_in, double zetc, double c1, double c2,
    double c3, double c4, double *__restrict__ cc_out,
    double *__restrict__ f_out, double *__restrict__ p0_out,
    double *__restrict__ p1_out, double *__restrict__ p2_out,
    double *__restrict__ p3_out, int8_t *__restrict__ ok_out) noexcept {
  constexpr double kPi = 3.141592653589793238462643383279502884197;
#pragma GCC unroll 8
  for (int k = 0; k < kCorePplBatch; ++k) {
    const double rho = rho_in[k];
    const double tv = t_in[k];
    const double sab_arg = sab_in[k];

    const double q = rho + zetc;
    const double inv_q = 1.0 / q;
    const double f = zetc * inv_q;

    const double x_arg = -std::fma(tv, f, sab_arg);
    bool is_ok = false;
    const double e_val = cp2k::math::exp_f64(x_arg, &is_ok);

    const double pi_ov_q = kPi * inv_q;
    const double cc = (pi_ov_q * std::sqrt(pi_ov_q)) * e_val;

    const double inv_q2 = inv_q * inv_q;
    const double inv_q4 = inv_q2 * inv_q2;
    const double inv_q6 = inv_q4 * inv_q2;

    const double a2 = (0.5 * inv_q2) * c2;
    const double a3 = (0.25 * inv_q4) * c3;
    const double a4 = (0.125 * inv_q6) * c4;

    const double rt = rho * tv;
    const double r2 = rho * rho;
    const double r3 = r2 * rho;
    const double t2 = tv * tv;
    const double q2 = q * q;
    const double q3 = q2 * q;
    const double r2t = r2 * tv;
    const double r2t2 = r2 * t2;
    const double r3t = r3 * tv;
    const double r3t2 = r3 * t2;
    const double r3t3 = r3t2 * tv;

    double p0 = std::fma(a2, std::fma(2.0, rt, 3.0 * q), c1);
    const double p0_3 =
        std::fma(4.0, r2t2, std::fma(20.0, rt * q, 15.0 * q2));
    p0 = std::fma(a3, p0_3, p0);
    const double p0_4 = std::fma(
        8.0, r3t3,
        std::fma(84.0, r2t2 * q, std::fma(210.0, rt * q2, 105.0 * q3)));
    p0 = std::fma(a4, p0_4, p0);

    double p1 = (-2.0 * a2) * rho;
    const double p1_3 = std::fma(8.0, r2t, 20.0 * (rho * q));
    p1 = std::fma(-a3, p1_3, p1);
    const double p1_4 =
        std::fma(24.0, r3t2, std::fma(168.0, r2t * q, 210.0 * (rho * q2)));
    p1 = std::fma(-a4, p1_4, p1);

    const double p2_init = (8.0 * a3) * r2;
    const double p2_4 = std::fma(48.0, r3t, 168.0 * (r2 * q));
    const double p2 = std::fma(a4, p2_4, p2_init);

    const double p3 = (-48.0 * a4) * r3;

    cc_out[k] = cc;
    f_out[k] = f;
    p0_out[k] = p0;
    p1_out[k] = p1;
    p2_out[k] = p2;
    p3_out[k] = p3;
    ok_out[k] = static_cast<int8_t>(is_ok);
  }
}

} // namespace cp2k::aobasis

#endif // CP2K_CORE_PPL_AUX_HPP
