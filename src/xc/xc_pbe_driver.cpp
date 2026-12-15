/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  Single-Source-of-Truth Built-in PBE (RKS & UKS) MLIR Driver               */
/*  - Interior tiles execute AOT MLIR xc_pbe_{lda,lsd}_d{1,0}_tile64 (OpenMP) */
/*    with dedicated energy-only d0 kernels for grad_deriv == 0               */
/*  - Tail (n % 64) executes the SAME MLIR kernels on a cutoff-padded         */
/*    64-lane stack tile, eliminating duplicated scalar PBE math.             */
/*----------------------------------------------------------------------------*/
#include "cp2k_xc_c_api.h"
#include "../common/cp2k_hpc_runtime.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__has_include)
#if __has_include("cp2k_mlir_kernels_abi.h")
#include "cp2k_mlir_kernels_abi.h"
#define CP2K_XC_PBE_HAVE_ABI_H 1
#endif
#endif

#ifndef CP2K_XC_PBE_HAVE_ABI_H
extern "C" {
void xc_pbe_lda_d1_tile64(const double *rho, const double *ndrho,
                          double eps_rho, double kappa, double beta, double mu,
                          double scale_ex, double scale_ec,
                          double *e0, double *erho, double *endrho);
void xc_pbe_lda_d0_tile64(const double *rho, const double *ndrho,
                          double eps_rho, double kappa, double beta, double mu,
                          double scale_ex, double scale_ec,
                          double *e0);
void xc_pbe_lsd_d1_tile64(const double *rhoa, const double *rhob,
                          const double *ndrho, const double *ndrhoa,
                          const double *ndrhob,
                          double eps_rho, double kappa, double beta, double mu,
                          double scale_ex, double scale_ec,
                          double *e0, double *era, double *erb,
                          double *endr, double *endra, double *endrb);
void xc_pbe_lsd_d0_tile64(const double *rhoa, const double *rhob,
                          const double *ndrho, const double *ndrhoa,
                          const double *ndrhob,
                          double eps_rho, double kappa, double beta, double mu,
                          double scale_ex, double scale_ec,
                          double *e0);
}
#endif

namespace {

constexpr int64_t kXcTile = 64;
constexpr int64_t kXcOmpMinChunks = 32; /* 2048 points */

} // namespace

extern "C" {

void cp2k_mlir_xc_pbe_lda(
    int64_t n, int32_t grad_deriv,
    double eps_rho, double kappa, double beta, double mu,
    double scale_ex, double scale_ec,
    const double *rho, const double *norm_drho,
    double *e_0, double *e_rho, double *e_ndrho) {
  const bool do_e0 = (grad_deriv >= 0);
  const bool do_d1 = (grad_deriv >= 1 || grad_deriv == -1);
  if (n <= 0 || (!do_e0 && !do_d1)) return;

  const int64_t n_chunks = n / kXcTile;
  const int64_t n_vec = n_chunks * kXcTile;

  if (n_chunks > 0) {
    if (do_e0 && do_d1) {
      cp2k::hpc::parallel_range(n_chunks, kXcOmpMinChunks, 0,
                                [&](int, int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lda_d1_tile64(rho + o, norm_drho + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, e_0 + o, e_rho + o, e_ndrho + o);
        }
      });
    } else if (do_e0) {
      cp2k::hpc::parallel_range(n_chunks, kXcOmpMinChunks, 0,
                                [&](int, int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lda_d0_tile64(rho + o, norm_drho + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, e_0 + o);
        }
      });
    } else {
      cp2k::hpc::parallel_range(n_chunks, kXcOmpMinChunks, 0,
                                [&](int, int64_t c0, int64_t c1) {
        alignas(64) double s0[kXcTile] = {};
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lda_d1_tile64(rho + o, norm_drho + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, s0, e_rho + o, e_ndrho + o);
        }
      });
    }
  }

  /* Padded MLIR tile for tail elements (single source of truth; inactive lanes masked) */
  const int64_t rem = n - n_vec;
  if (rem > 0) {
    alignas(64) double rho_t[kXcTile], nd_t[kXcTile] = {};
    alignas(64) double e0_t[kXcTile] = {};
    const double pad_rho = std::min(0.0, eps_rho);
    for (int64_t k = 0; k < kXcTile; ++k) rho_t[k] = pad_rho;
    std::memcpy(rho_t, rho + n_vec, static_cast<size_t>(rem) * sizeof(double));
    std::memcpy(nd_t, norm_drho + n_vec, static_cast<size_t>(rem) * sizeof(double));

    if (!do_d1) {
      xc_pbe_lda_d0_tile64(rho_t, nd_t, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, e0_t);
      for (int64_t k = 0; k < rem; ++k) e_0[n_vec + k] += e0_t[k];
    } else {
      alignas(64) double er_t[kXcTile] = {}, end_t[kXcTile] = {};
      xc_pbe_lda_d1_tile64(rho_t, nd_t, eps_rho, kappa, beta, mu,
                           scale_ex, scale_ec, e0_t, er_t, end_t);
      for (int64_t k = 0; k < rem; ++k) {
        if (do_e0) e_0[n_vec + k] += e0_t[k];
        e_rho[n_vec + k] += er_t[k];
        e_ndrho[n_vec + k] += end_t[k];
      }
    }
  }
}

void cp2k_mlir_xc_pbe_lsd(
    int64_t n, int32_t grad_deriv,
    double eps_rho, double kappa, double beta, double mu,
    double scale_ex, double scale_ec,
    const double *rhoa, const double *rhob,
    const double *norm_drho, const double *norm_drhoa, const double *norm_drhob,
    double *e_0, double *e_ra, double *e_rb,
    double *e_ndr, double *e_ndra, double *e_ndrb) {
  const bool do_e0 = (grad_deriv >= 0);
  const bool do_d1 = (grad_deriv >= 1 || grad_deriv == -1);
  if (n <= 0 || (!do_e0 && !do_d1)) return;

  const int64_t n_chunks = n / kXcTile;
  const int64_t n_vec = n_chunks * kXcTile;

  if (n_chunks > 0) {
    if (do_e0 && do_d1) {
      cp2k::hpc::parallel_range(n_chunks, kXcOmpMinChunks, 0,
                                [&](int, int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lsd_d1_tile64(rhoa + o, rhob + o, norm_drho + o, norm_drhoa + o,
                               norm_drhob + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, e_0 + o, e_ra + o, e_rb + o,
                               e_ndr + o, e_ndra + o, e_ndrb + o);
        }
      });
    } else if (do_e0) {
      cp2k::hpc::parallel_range(n_chunks, kXcOmpMinChunks, 0,
                                [&](int, int64_t c0, int64_t c1) {
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lsd_d0_tile64(rhoa + o, rhob + o, norm_drho + o, norm_drhoa + o,
                               norm_drhob + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, e_0 + o);
        }
      });
    } else {
      cp2k::hpc::parallel_range(n_chunks, kXcOmpMinChunks, 0,
                                [&](int, int64_t c0, int64_t c1) {
        alignas(64) double s0[kXcTile] = {};
        for (int64_t c = c0; c < c1; ++c) {
          const int64_t o = c * kXcTile;
          xc_pbe_lsd_d1_tile64(rhoa + o, rhob + o, norm_drho + o, norm_drhoa + o,
                               norm_drhob + o, eps_rho, kappa, beta, mu,
                               scale_ex, scale_ec, s0, e_ra + o, e_rb + o,
                               e_ndr + o, e_ndra + o, e_ndrb + o);
        }
      });
    }
  }

  /* Padded MLIR tile for tail elements (single source of truth; inactive lanes masked) */
  const int64_t rem = n - n_vec;
  if (rem > 0) {
    alignas(64) double ra_t[kXcTile], rb_t[kXcTile];
    alignas(64) double ndt_t[kXcTile] = {}, nda_t[kXcTile] = {}, ndb_t[kXcTile] = {};
    alignas(64) double e0_t[kXcTile] = {};
    const double pad_r = std::min(0.0, 0.5 * eps_rho);
    for (int64_t k = 0; k < kXcTile; ++k) {
      ra_t[k] = pad_r;
      rb_t[k] = pad_r;
    }
    const size_t bytes = static_cast<size_t>(rem) * sizeof(double);
    std::memcpy(ra_t, rhoa + n_vec, bytes);
    std::memcpy(rb_t, rhob + n_vec, bytes);
    std::memcpy(ndt_t, norm_drho + n_vec, bytes);
    std::memcpy(nda_t, norm_drhoa + n_vec, bytes);
    std::memcpy(ndb_t, norm_drhob + n_vec, bytes);

    if (!do_d1) {
      xc_pbe_lsd_d0_tile64(ra_t, rb_t, ndt_t, nda_t, ndb_t, eps_rho, kappa, beta,
                           mu, scale_ex, scale_ec, e0_t);
      for (int64_t k = 0; k < rem; ++k) e_0[n_vec + k] += e0_t[k];
    } else {
      alignas(64) double era_t[kXcTile] = {}, erb_t[kXcTile] = {};
      alignas(64) double endr_t[kXcTile] = {}, endra_t[kXcTile] = {}, endrb_t[kXcTile] = {};
      xc_pbe_lsd_d1_tile64(ra_t, rb_t, ndt_t, nda_t, ndb_t, eps_rho, kappa, beta,
                           mu, scale_ex, scale_ec, e0_t, era_t, erb_t, endr_t,
                           endra_t, endrb_t);
      for (int64_t k = 0; k < rem; ++k) {
        if (do_e0) e_0[n_vec + k] += e0_t[k];
        e_ra[n_vec + k] += era_t[k];
        e_rb[n_vec + k] += erb_t[k];
        e_ndr[n_vec + k] += endr_t[k];
        e_ndra[n_vec + k] += endra_t[k];
        e_ndrb[n_vec + k] += endrb_t[k];
      }
    }
  }
}

} // extern "C"
