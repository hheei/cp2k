/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Thin OpenMP Dispatch for Dynamic-Length Built-in PBE C++20 Kernels        */
/*----------------------------------------------------------------------------*/
#include "../common/cp2k_hpc_runtime.hpp"
#include "cp2k_xc_c_api.h"
#include "xc_pbe_kernels.hpp"

#include <cstdint>

namespace {
constexpr int64_t kPbeOmpMin = 2048;
} // namespace

extern "C" {

void cp2k_mlir_xc_pbe_lda(int64_t n, int32_t grad_deriv, double eps_rho,
                          double kappa, double beta, double mu, double scale_ex,
                          double scale_ec, const double *rho,
                          const double *norm_drho, double *e_0, double *e_rho,
                          double *e_ndrho) {
  const bool do_e0 = (grad_deriv >= 0);
  const bool do_d1 = (grad_deriv >= 1 || grad_deriv == -1);
  if (n <= 0 || (!do_e0 && !do_d1))
    return;
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().xc_pbe_calls.fetch_add(1,
                                                     std::memory_order_relaxed);
  cp2k::hpc::parallel_range(n, kPbeOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    const int64_t len = hi - lo;
    if (do_d1) {
      cp2k::xc::xc_pbe_lda_d1(len, do_e0 ? 1 : 0, eps_rho, kappa, beta, mu,
                              scale_ex, scale_ec, rho + lo, norm_drho + lo,
                              do_e0 ? (e_0 + lo) : e_0, e_rho + lo,
                              e_ndrho + lo);
    } else {
      cp2k::xc::xc_pbe_lda_d0(len, eps_rho, kappa, beta, mu, scale_ex, scale_ec,
                              rho + lo, norm_drho + lo, e_0 + lo);
    }
  });
}

void cp2k_mlir_xc_pbe_lsd(int64_t n, int32_t grad_deriv, double eps_rho,
                          double kappa, double beta, double mu, double scale_ex,
                          double scale_ec, const double *rhoa,
                          const double *rhob, const double *norm_drho,
                          const double *norm_drhoa, const double *norm_drhob,
                          double *e_0, double *e_ra, double *e_rb,
                          double *e_ndr, double *e_ndra, double *e_ndrb) {
  const bool do_e0 = (grad_deriv >= 0);
  const bool do_d1 = (grad_deriv >= 1 || grad_deriv == -1);
  if (n <= 0 || (!do_e0 && !do_d1))
    return;
  if (cp2k::hpc::diag_enabled())
    cp2k::hpc::runtime_diag().xc_pbe_calls.fetch_add(1,
                                                     std::memory_order_relaxed);
  cp2k::hpc::parallel_range(n, kPbeOmpMin, 0, [&](int, int64_t lo, int64_t hi) {
    const int64_t len = hi - lo;
    if (do_d1) {
      cp2k::xc::xc_pbe_lsd_d1(len, do_e0 ? 1 : 0, eps_rho, kappa, beta, mu,
                              scale_ex, scale_ec, rhoa + lo, rhob + lo,
                              norm_drho + lo, norm_drhoa + lo, norm_drhob + lo,
                              do_e0 ? (e_0 + lo) : e_0, e_ra + lo, e_rb + lo,
                              e_ndr + lo, e_ndra + lo, e_ndrb + lo);
    } else {
      cp2k::xc::xc_pbe_lsd_d0(len, eps_rho, kappa, beta, mu, scale_ex, scale_ec,
                              rhoa + lo, rhob + lo, norm_drho + lo,
                              norm_drhoa + lo, norm_drhob + lo, e_0 + lo);
    }
  });
}

} // extern "C"
