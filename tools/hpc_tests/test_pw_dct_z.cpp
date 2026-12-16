/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  ASan+UBSan Legality & Math Verification for Cell-Centred Z-DCT Solver     */
/*----------------------------------------------------------------------------*/
#include "pw_dct_z.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fenv.h>
#include <fftw3.h>
#include <vector>

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kFourPi = 12.566370614359172953850573533118;

// Independent reference: 2*nz even half-sample mirror extension
// [z_0..z_{nz-1}, z_{nz-1}..z_0] solved via full 3D FFTW R2C/C2R on [lx, ly, 2*lz].
void reference_cell_centred_2nz_solve(int nx, int ny, int nz, double lx,
                                      double ly, double lz, double scale,
                                      const std::vector<double> &in,
                                      std::vector<double> &out_r3d) {
  const int nz2 = 2 * nz;
  const int nxh = nx / 2 + 1;
  std::vector<double> exp_r(static_cast<size_t>(nz2) * ny * nx, 0.0);
  for (int iz = 0; iz < nz; ++iz) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        const double v = in[static_cast<size_t>(ix) +
                            nx * (static_cast<size_t>(iy) + ny * iz)];
        exp_r[(static_cast<size_t>(iz) * ny + iy) * nx + ix] = v;
        exp_r[(static_cast<size_t>(nz2 - 1 - iz) * ny + iy) * nx + ix] = v;
      }
    }
  }

  std::vector<fftw_complex> freq(static_cast<size_t>(nz2) * ny * nxh);
  fftw_plan pf =
      fftw_plan_dft_r2c_3d(nz2, ny, nx, exp_r.data(), freq.data(), FFTW_ESTIMATE);
  fftw_plan pb =
      fftw_plan_dft_c2r_3d(nz2, ny, nx, freq.data(), exp_r.data(), FFTW_ESTIMATE);
  fftw_execute(pf);

  const double norm = 1.0 / static_cast<double>(static_cast<int64_t>(nx) * ny * nz2);
  const double dgx = kTwoPi / lx;
  const double dgy = kTwoPi / ly;
  const double dgz = kTwoPi / (2.0 * lz);

  for (int kz = 0; kz < nz2; ++kz) {
    const int mz = (kz <= nz) ? kz : (kz - nz2);
    const double gz2 = (mz * dgz) * (mz * dgz);
    for (int ky = 0; ky < ny; ++ky) {
      const int my = (ky <= ny / 2) ? ky : (ky - ny);
      const double gy2 = (my * dgy) * (my * dgy);
      for (int kx = 0; kx < nxh; ++kx) {
        const double gx2 = (kx * dgx) * (kx * dgx);
        const double g2 = gx2 + gy2 + gz2;
        const size_t idx = (static_cast<size_t>(kz) * ny + ky) * nxh + kx;
        if (g2 > 0.0) {
          const double f = (scale / g2) * norm;
          freq[idx][0] *= f;
          freq[idx][1] *= f;
        } else {
          freq[idx][0] = 0.0;
          freq[idx][1] = 0.0;
        }
      }
    }
  }

  fftw_execute(pb);
  fftw_destroy_plan(pf);
  fftw_destroy_plan(pb);

  out_r3d.assign(static_cast<size_t>(nx) * ny * nz, 0.0);
  for (int iz = 0; iz < nz; ++iz) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        out_r3d[static_cast<size_t>(ix) +
                nx * (static_cast<size_t>(iy) + ny * iz)] =
            exp_r[(static_cast<size_t>(iz) * ny + iy) * nx + ix];
      }
    }
  }
}

void solve_distributed(int nx, int ny, int nz, int px, int py, double lx,
                       double ly, double lz, double scale,
                       const std::vector<double> &in_global,
                       std::vector<double> &out_global) {
  const int np = px * py;
  std::vector<int32_t> xs(np), xc(np), ys(np), yc(np);
  for (int ry = 0; ry < py; ++ry) {
    const int y0 = (ny * ry) / py;
    const int y1 = (ny * (ry + 1)) / py;
    for (int rx = 0; rx < px; ++rx) {
      const int x0 = (nx * rx) / px;
      const int x1 = (nx * (rx + 1)) / px;
      const int r = rx + px * ry;
      xs[r] = x0;
      xc[r] = x1 - x0;
      ys[r] = y0;
      yc[r] = y1 - y0;
    }
  }

  std::vector<int32_t> handles(np, -1);
  std::vector<double *> sbuf(np, nullptr), rbuf(np, nullptr);
  std::vector<int64_t> slen(np, 0), rlen(np, 0);
  std::vector<const int32_t *> sc(np, nullptr), sd(np, nullptr), rc(np, nullptr),
      rd(np, nullptr);
  std::vector<std::vector<double>> loc_in(np), loc_out(np);

  for (int r = 0; r < np; ++r) {
    handles[r] = cp2k_pw_dct_z_plan_ensure(nx, ny, nz, np, r, xs.data(),
                                           xc.data(), ys.data(), yc.data(), lx,
                                           ly, lz, 1);
    if (handles[r] < 0) {
      std::fprintf(stderr, "FAIL: plan_ensure failed for %dx%dx%d rank %d/%d\n",
                   nx, ny, nz, r, np);
      std::exit(1);
    }
    if (cp2k_pw_dct_z_get_mpi_bufs(handles[r], &sbuf[r], &slen[r], &rbuf[r],
                                   &rlen[r], &sc[r], &sd[r], &rc[r],
                                   &rd[r]) != 0) {
      std::fprintf(stderr, "FAIL: get_mpi_bufs failed\n");
      std::exit(1);
    }
    const size_t nloc_xy = static_cast<size_t>(xc[r]) * yc[r];
    loc_in[r].resize(nloc_xy * nz);
    loc_out[r].assign(nloc_xy * nz, 0.0);
    for (int iz = 0; iz < nz; ++iz) {
      for (int ly_i = 0; ly_i < yc[r]; ++ly_i) {
        for (int lx_i = 0; lx_i < xc[r]; ++lx_i) {
          loc_in[r][static_cast<size_t>(lx_i) +
                    xc[r] * (static_cast<size_t>(ly_i) + yc[r] * iz)] =
              in_global[static_cast<size_t>(xs[r] + lx_i) +
                        nx * (static_cast<size_t>(ys[r] + ly_i) + ny * iz)];
        }
      }
    }
  }

  for (int r = 0; r < np; ++r) {
    cp2k_pw_dct_z_stage1_fw(handles[r],
                            loc_in[r].empty() ? nullptr : loc_in[r].data());
  }
  if (np > 1) {
    for (int src = 0; src < np; ++src) {
      for (int dst = 0; dst < np; ++dst) {
        const int32_t cnt = sc[src][dst];
        if (cnt != rc[dst][src]) {
          std::fprintf(stderr, "FAIL: mismatched alltoallv counts\n");
          std::exit(1);
        }
        if (cnt > 0) {
          std::memcpy(rbuf[dst] + rd[dst][src], sbuf[src] + sd[src][dst],
                      static_cast<size_t>(cnt) * sizeof(double));
        }
      }
    }
  }
  for (int r = 0; r < np; ++r) {
    cp2k_pw_dct_z_stage2_xy_solve(handles[r], scale);
  }
  if (np > 1) {
    for (int src = 0; src < np; ++src) {
      for (int dst = 0; dst < np; ++dst) {
        const int32_t cnt = rc[src][dst];
        if (cnt > 0) {
          std::memcpy(sbuf[dst] + sd[dst][src], rbuf[src] + rd[src][dst],
                      static_cast<size_t>(cnt) * sizeof(double));
        }
      }
    }
  }
  for (int r = 0; r < np; ++r) {
    cp2k_pw_dct_z_stage3_bw(handles[r],
                            loc_out[r].empty() ? nullptr : loc_out[r].data());
  }

  out_global.assign(static_cast<size_t>(nx) * ny * nz, 0.0);
  for (int r = 0; r < np; ++r) {
    for (int iz = 0; iz < nz; ++iz) {
      for (int ly_i = 0; ly_i < yc[r]; ++ly_i) {
        for (int lx_i = 0; lx_i < xc[r]; ++lx_i) {
          out_global[static_cast<size_t>(xs[r] + lx_i) +
                     nx * (static_cast<size_t>(ys[r] + ly_i) + ny * iz)] =
              loc_out[r][static_cast<size_t>(lx_i) +
                         xc[r] * (static_cast<size_t>(ly_i) + yc[r] * iz)];
        }
      }
    }
    cp2k_pw_dct_z_plan_release(handles[r]);
  }
}

void run_parity_case(int nx, int ny, int nz, int px, int py, double lx,
                     double ly, double lz, double scale) {
  std::vector<double> in_global(static_cast<size_t>(nx) * ny * nz);
  for (int iz = 0; iz < nz; ++iz) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        const double x = static_cast<double>(ix) / nx;
        const double y = static_cast<double>(iy) / ny;
        const double z = (static_cast<double>(iz) + 0.5) / nz;
        const double val =
            0.37 +
            std::sin(kTwoPi * (x + 2.0 * y)) * std::cos(kPi * 2.0 * z) +
            0.4 * std::exp(-12.0 * ((x - 0.3) * (x - 0.3) + (y - 0.6) * (y - 0.6) +
                                    (z - 0.4) * (z - 0.4))) -
            0.25 * std::cos(kTwoPi * (3.0 * x - y)) * (z - 0.5);
        in_global[static_cast<size_t>(ix) +
                  nx * (static_cast<size_t>(iy) + ny * iz)] = val;
      }
    }
  }

  std::vector<double> ref_r3d, got_r3d;
  reference_cell_centred_2nz_solve(nx, ny, nz, lx, ly, lz, scale, in_global,
                                   ref_r3d);
  solve_distributed(nx, ny, nz, px, py, lx, ly, lz, scale, in_global, got_r3d);

  double max_err = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < got_r3d.size(); ++i) {
    if (!std::isfinite(got_r3d[i]) || !std::isfinite(ref_r3d[i])) {
      std::fprintf(stderr, "FAIL: non-finite value in parity test\n");
      std::exit(1);
    }
    max_err = std::fmax(max_err, std::fabs(got_r3d[i] - ref_r3d[i]));
    max_ref = std::fmax(max_ref, std::fabs(ref_r3d[i]));
  }

  const double rel = max_err / std::fmax(max_ref, 1.0);
  std::printf("pw_dct_z parity %dx%dx%d (%dx%d): rel=%.3e\n", nx, ny, nz, px,
              py, rel);
  if (!std::isfinite(rel) || rel > 1e-13) {
    std::fprintf(stderr, "FAIL: parity threshold exceeded\n");
    std::exit(1);
  }
}

void test_analytic_modes_zero_mode_and_adjoint() {
  const int nx = 16, ny = 14, nz = 20;
  const double lx = 11.0, ly = 13.0, lz = 17.0;
  const size_t ntot = static_cast<size_t>(nx) * ny * nz;
  std::vector<double> rho(ntot), v_got(ntot), rho_shifted(ntot), v_shifted(ntot);

  // Eigenmode: cos(2*pi*kx*x/lx) * cos(2*pi*ky*y/ly) * cos(pi*mz*z/lz)
  // at cell centres z_j = (j + 0.5) * lz / nz
  const int kx = 2, ky = 1, mz = 3;
  const double gx = kTwoPi * kx / lx;
  const double gy = kTwoPi * ky / ly;
  const double gz = kPi * mz / lz;
  const double inv_g2 = kFourPi / (gx * gx + gy * gy + gz * gz);

  double mean_rho = 0.0;
  for (int iz = 0; iz < nz; ++iz) {
    const double z = (static_cast<double>(iz) + 0.5) * (lz / nz);
    for (int iy = 0; iy < ny; ++iy) {
      const double y = static_cast<double>(iy) * (ly / ny);
      for (int ix = 0; ix < nx; ++ix) {
        const double x = static_cast<double>(ix) * (lx / nx);
        const size_t idx = static_cast<size_t>(ix) +
                           nx * (static_cast<size_t>(iy) + ny * iz);
        const double val = std::cos(gx * x) * std::cos(gy * y) * std::cos(gz * z);
        rho[idx] = val;
        rho_shifted[idx] = val + 2.75; // add non-zero net charge
        mean_rho += val;
      }
    }
  }
  mean_rho /= static_cast<double>(ntot);
  if (std::fabs(mean_rho) > 1e-14) {
    std::fprintf(stderr, "FAIL: test eigenmode mean not zero (%g)\n", mean_rho);
    std::exit(1);
  }

  solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, kFourPi, rho, v_got);
  solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, kFourPi, rho_shifted, v_shifted);

  double err_mode = 0.0, err_shift = 0.0, sum_v = 0.0;
  for (size_t i = 0; i < ntot; ++i) {
    const double ref = inv_g2 * rho[i];
    err_mode = std::fmax(err_mode, std::fabs(v_got[i] - ref));
    err_shift = std::fmax(err_shift, std::fabs(v_shifted[i] - v_got[i]));
    sum_v += v_got[i];
  }

  // Constant input -> identically zero potential
  std::vector<double> ones(ntot, 1.5), v_zero;
  solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, kFourPi, ones, v_zero);
  double err_const = 0.0;
  for (double v : v_zero)
    err_const = std::fmax(err_const, std::fabs(v));

  // Unweighted l2 self-adjointness: <u, Q w> == <Q u, w>
  std::vector<double> u(ntot), w(ntot), Qu, Qw;
  for (size_t i = 0; i < ntot; ++i) {
    u[i] = 0.4 + std::sin(0.11 * static_cast<double>(i));
    w[i] = -0.7 + std::cos(0.17 * static_cast<double>(i));
  }
  solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, 1.0, u, Qu);
  solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, 1.0, w, Qw);
  double ip_uw = 0.0, ip_wu = 0.0;
  for (size_t i = 0; i < ntot; ++i) {
    ip_uw += u[i] * Qw[i];
    ip_wu += Qu[i] * w[i];
  }
  const double err_adj = std::fabs(ip_uw - ip_wu) / std::fmax(std::fabs(ip_uw), 1.0);

  // Energy functional derivative: (E(u + eps*du) - E(u - eps*du)) / (2*eps) == dvol * <Q(4pi u), du>
  const double dvol = (lx / nx) * (ly / ny) * (lz / nz);
  auto energy_fn = [&](const std::vector<double> &r) {
    std::vector<double> v;
    solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, kFourPi, r, v);
    double s = 0.0;
    for (size_t i = 0; i < ntot; ++i)
      s += r[i] * v[i];
    return 0.5 * dvol * s;
  };
  const double eps = 1e-2;
  std::vector<double> up(ntot), um(ntot), vu;
  for (size_t i = 0; i < ntot; ++i) {
    up[i] = u[i] + eps * w[i];
    um[i] = u[i] - eps * w[i];
  }
  const double fd_deriv = (energy_fn(up) - energy_fn(um)) / (2.0 * eps);
  solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, kFourPi, u, vu);
  double ana_deriv = 0.0;
  for (size_t i = 0; i < ntot; ++i)
    ana_deriv += dvol * vu[i] * w[i];
  const double err_ed =
      std::fabs(fd_deriv - ana_deriv) / std::fmax(std::fabs(ana_deriv), 1.0);

  std::printf("pw_dct_z physics: mode=%.3e shift=%.3e const=%.3e zero_mean=%.3e "
              "adjoint=%.3e dE/drho=%.3e\n",
              err_mode, err_shift, err_const, std::fabs(sum_v) / ntot, err_adj,
              err_ed);
  if (!std::isfinite(err_mode) || err_mode > 1e-13 || err_shift > 1e-13 ||
      err_const > 1e-14 || std::fabs(sum_v) / ntot > 1e-14 ||
      err_adj > 1e-13 || err_ed > 1e-9) {
    std::fprintf(stderr, "FAIL: analytic/adjoint/energy-derivative check\n");
    std::exit(1);
  }
}

void test_grid_refinement_and_fd_residual() {
  const double lx = 10.0, ly = 10.0, lz = 12.0;
  const int ns[3] = {16, 32, 64};
  double prev_res = 0.0;
  for (int k = 0; k < 3; ++k) {
    const int n = ns[k];
    const double dx = lx / n, dy = ly / n, dz = lz / n;
    std::vector<double> rho(static_cast<size_t>(n) * n * n), v;
    double mean = 0.0;
    for (int iz = 0; iz < n; ++iz) {
      const double z = (static_cast<double>(iz) + 0.5) * dz;
      for (int iy = 0; iy < n; ++iy) {
        const double y = static_cast<double>(iy) * dy;
        for (int ix = 0; ix < n; ++ix) {
          const double x = static_cast<double>(ix) * dx;
          const double r =
              0.25 + std::sin(kTwoPi * x / lx) * std::cos(kPi * 2.0 * z / lz) +
              0.5 * std::cos(kTwoPi * y / ly) * std::cos(kPi * 3.0 * z / lz);
          rho[static_cast<size_t>(ix) + n * (static_cast<size_t>(iy) + n * iz)] = r;
          mean += r;
        }
      }
    }
    mean /= static_cast<double>(rho.size());
    solve_distributed(n, n, n, 2, 2, lx, ly, lz, kFourPi, rho, v);

    // Second-order FD Laplacian residual with cell-centred Neumann ghosts:
    // v(-1) = v(0), v(n) = v(n-1)
    double l2_res = 0.0;
    auto at = [&](int ix, int iy, int iz) -> double {
      const int px = (ix + n) % n;
      const int py = (iy + n) % n;
      const int pz = (iz < 0) ? 0 : (iz >= n ? n - 1 : iz);
      return v[static_cast<size_t>(px) + n * (static_cast<size_t>(py) + n * pz)];
    };
    for (int iz = 0; iz < n; ++iz) {
      for (int iy = 0; iy < n; ++iy) {
        for (int ix = 0; ix < n; ++ix) {
          const double lap =
              (at(ix + 1, iy, iz) - 2.0 * at(ix, iy, iz) + at(ix - 1, iy, iz)) /
                  (dx * dx) +
              (at(ix, iy + 1, iz) - 2.0 * at(ix, iy, iz) + at(ix, iy - 1, iz)) /
                  (dy * dy) +
              (at(ix, iy, iz + 1) - 2.0 * at(ix, iy, iz) + at(ix, iy, iz - 1)) /
                  (dz * dz);
          const double rhs =
              -kFourPi * (rho[static_cast<size_t>(ix) +
                              n * (static_cast<size_t>(iy) + n * iz)] -
                          mean);
          const double res = lap - rhs;
          l2_res += res * res;
        }
      }
    }
    l2_res = std::sqrt(l2_res / static_cast<double>(rho.size()));
    std::printf("pw_dct_z FD refine n=%d: L2(-Delta_FD v - 4pi*rho_perp)=%.3e\n",
                n, l2_res);
    if (k > 0) {
      const double ratio = prev_res / l2_res;
      if (!std::isfinite(ratio) || ratio < 3.6) {
        std::fprintf(stderr, "FAIL: expected O(h^2) ~4x refinement ratio, got %g\n",
                     ratio);
        std::exit(1);
      }
    }
    prev_res = l2_res;
  }
}

void test_charged_mixed_schur_constraints() {
  // Two planar Dirichlet contacts on z=1 and z=nz-2 in a charged cell (mean(rho) != 0)
  const int nx = 10, ny = 10, nz = 16;
  const double lx = 10.0, ly = 10.0, lz = 16.0;
  const size_t ntot = static_cast<size_t>(nx) * ny * nz;
  const double nxy = static_cast<double>(nx * ny);

  std::vector<double> b0(ntot, 0.0), b1(ntot, 0.0), q0, q1;
  for (int iy = 0; iy < ny; ++iy) {
    for (int ix = 0; ix < nx; ++ix) {
      b0[static_cast<size_t>(ix) + nx * (static_cast<size_t>(iy) + ny * 1)] =
          1.0 / nxy;
      b1[static_cast<size_t>(ix) +
         nx * (static_cast<size_t>(iy) + ny * (nz - 2))] = 1.0 / nxy;
    }
  }
  solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, 1.0, b0, q0);
  solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, 1.0, b1, q1);

  auto dot = [](const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
      s += a[i] * b[i];
    return s;
  };
  const double qs00 = -dot(b0, q0), qs01 = -dot(b0, q1);
  const double qs10 = -dot(b1, q0), qs11 = -dot(b1, q1);
  if (std::fabs(qs01 - qs10) > 1e-14) {
    std::fprintf(stderr, "FAIL: Schur QS asymmetry (%g)\n",
                 std::fabs(qs01 - qs10));
    std::exit(1);
  }
  const double b1_0 = 1.0 / static_cast<double>(ntot);
  const double b1_1 = 1.0 / static_cast<double>(ntot);

  // Charged density + unequal voltages v_D = [0.4, -0.9]
  std::vector<double> rho(ntot), v_free;
  double sum_rho = 0.0;
  for (int iz = 0; iz < nz; ++iz) {
    const double z = (static_cast<double>(iz) + 0.5) * (lz / nz);
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        const double val =
            0.05 + 0.2 * std::exp(-0.5 * (z - 0.5 * lz) * (z - 0.5 * lz));
        rho[static_cast<size_t>(ix) + nx * (static_cast<size_t>(iy) + ny * iz)] =
            val;
        sum_rho += val;
      }
    }
  }
  const double g_avg = kFourPi * sum_rho / static_cast<double>(ntot);
  solve_distributed(nx, ny, nz, 2, 2, lx, ly, lz, kFourPi, rho, v_free);

  const double vd[2] = {0.4, -0.9};
  const double rhs[3] = {vd[0] - dot(b0, v_free), vd[1] - dot(b1, v_free),
                         g_avg};
  // Exact 3x3 solve for [lambda0, lambda1, eta]
  double R[3][4] = {{qs00, qs01, b1_0, rhs[0]},
                    {qs10, qs11, b1_1, rhs[1]},
                    {b1_0, b1_1, 0.0, rhs[2]}};
  for (int col = 0; col < 3; ++col) {
    int piv = col;
    for (int r = col + 1; r < 3; ++r)
      if (std::fabs(R[r][col]) > std::fabs(R[piv][col]))
        piv = r;
    for (int c = col; c < 4; ++c)
      std::swap(R[col][c], R[piv][c]);
    const double inv = 1.0 / R[col][col];
    for (int r = 0; r < 3; ++r) {
      if (r == col)
        continue;
      const double f = R[r][col] * inv;
      for (int c = col; c < 4; ++c)
        R[r][c] -= f * R[col][c];
    }
  }
  const double lam0 = R[0][3] / R[0][0];
  const double lam1 = R[1][3] / R[1][1];
  const double eta = R[2][3] / R[2][2];

  std::vector<double> v_sol(ntot);
  double net_rhs = 0.0;
  for (size_t i = 0; i < ntot; ++i) {
    v_sol[i] = v_free[i] - (lam0 * q0[i] + lam1 * q1[i]) +
               eta / static_cast<double>(ntot);
    net_rhs += kFourPi * rho[i] - (lam0 * b0[i] + lam1 * b1[i]);
  }
  const double res_cstr0 = std::fabs(dot(b0, v_sol) - vd[0]);
  const double res_cstr1 = std::fabs(dot(b1, v_sol) - vd[1]);
  const double res_neut = std::fabs(net_rhs) / ntot;

  std::printf("pw_dct_z charged mixed Schur: cstr=(%.3e, %.3e) neut=%.3e\n",
              res_cstr0, res_cstr1, res_neut);
  if (!std::isfinite(res_cstr0) || res_cstr0 > 1e-13 || res_cstr1 > 1e-13 ||
      res_neut > 1e-13) {
    std::fprintf(stderr, "FAIL: charged MIXED_BC Schur residual\n");
    std::exit(1);
  }
}

void test_concurrent_plan_pinning() {
  int32_t xs = 0, xc = 8, ys = 0, yc = 8;
  const int32_t h1 = cp2k_pw_dct_z_plan_ensure(8, 8, 8, 1, 0, &xs, &xc, &ys,
                                               &yc, 10.0, 10.0, 10.0, 1);
  const int32_t h2 = cp2k_pw_dct_z_plan_ensure(8, 8, 8, 1, 0, &xs, &xc, &ys,
                                               &yc, 10.0, 10.0, 10.0, 1);
  if (h1 < 0 || h2 < 0 || h1 == h2) {
    std::fprintf(stderr,
                 "FAIL: concurrent pinned plans shared handle (h1=%d, h2=%d)\n",
                 h1, h2);
    std::exit(1);
  }
  double *s1 = nullptr, *r1 = nullptr, *s2 = nullptr, *r2 = nullptr;
  int64_t sl1 = 0, rl1 = 0, sl2 = 0, rl2 = 0;
  const int32_t *dmy = nullptr;
  if (cp2k_pw_dct_z_get_mpi_bufs(h1, &s1, &sl1, &r1, &rl1, &dmy, &dmy, &dmy,
                                 &dmy) != 0 ||
      cp2k_pw_dct_z_get_mpi_bufs(h2, &s2, &sl2, &r2, &rl2, &dmy, &dmy, &dmy,
                                 &dmy) != 0 ||
      !s1 || !r1 || !s2 || !r2 || s1 == s2 || r1 == r2) {
    std::fprintf(stderr,
                 "FAIL: concurrent pinned plans share scratch buffers\n");
    std::exit(1);
  }
  cp2k_pw_dct_z_plan_release(h1);
  const int32_t h3 = cp2k_pw_dct_z_plan_ensure(8, 8, 8, 1, 0, &xs, &xc, &ys,
                                               &yc, 10.0, 10.0, 10.0, 1);
  if (h3 != h1) {
    std::fprintf(stderr,
                 "FAIL: released plan slot was not reused (h1=%d, h3=%d)\n",
                 h1, h3);
    std::exit(1);
  }
  cp2k_pw_dct_z_plan_release(h2);
  cp2k_pw_dct_z_plan_release(h3);
}

void test_clear_while_active_and_validation() {
  constexpr int nx = 8, ny = 8, nz = 8;
  constexpr double lx = 10.0, ly = 10.0, lz = 12.0;
  int32_t xs = 0, xc = nx, ys = 0, yc = ny;

  const int32_t h_live = cp2k_pw_dct_z_plan_ensure(nx, ny, nz, 1, 0, &xs, &xc,
                                                   &ys, &yc, lx, ly, lz, 1);
  if (h_live < 0) {
    std::fprintf(stderr, "FAIL: clear-while-active initial ensure failed\n");
    std::exit(1);
  }

  std::vector<double> rho(static_cast<size_t>(nx) * ny * nz, 0.0);
  std::vector<double> v_before(rho.size(), 0.0), v_after(rho.size(), 0.0);
  const double gx = kTwoPi / lx, gz = kPi / lz;
  for (int iz = 0; iz < nz; ++iz) {
    const double cz = std::cos(gz * (iz + 0.5) * (lz / nz));
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        const size_t idx =
            (static_cast<size_t>(iz) * ny + iy) * nx + ix;
        rho[idx] = std::cos(gx * ix * (lx / nx)) * cz;
      }
    }
  }

  cp2k_pw_dct_z_stage1_fw(h_live, rho.data());
  cp2k_pw_dct_z_stage2_xy_solve(h_live, kFourPi);
  cp2k_pw_dct_z_stage3_bw(h_live, v_before.data());

  // Finalize while h_live is still pinned: must NOT destroy live plan.
  cp2k_pw_dct_z_finalize();

  double *s = nullptr, *r = nullptr;
  int64_t sl = 0, rl = 0;
  const int32_t *dmy = nullptr;
  if (cp2k_pw_dct_z_get_mpi_bufs(h_live, &s, &sl, &r, &rl, &dmy, &dmy, &dmy,
                                 &dmy) != 0 ||
      !s || !r || sl <= 0) {
    std::fprintf(stderr, "FAIL: finalize() invalidated live pinned plan\n");
    std::exit(1);
  }

  cp2k_pw_dct_z_stage1_fw(h_live, rho.data());
  cp2k_pw_dct_z_stage2_xy_solve(h_live, kFourPi);
  cp2k_pw_dct_z_stage3_bw(h_live, v_after.data());

  double max_diff = 0.0;
  for (size_t i = 0; i < v_before.size(); ++i)
    max_diff = std::max(max_diff, std::fabs(v_before[i] - v_after[i]));
  if (!std::isfinite(max_diff) || max_diff > 1e-15) {
    std::fprintf(stderr,
                 "FAIL: live plan solve degraded after finalize() (%e)\n",
                 max_diff);
    std::exit(1);
  }

  const int32_t h_fresh = cp2k_pw_dct_z_plan_ensure(nx, ny, nz, 1, 0, &xs, &xc,
                                                    &ys, &yc, lx, ly, lz, 1);
  if (h_fresh < 0 || h_fresh == h_live) {
    std::fprintf(stderr,
                 "FAIL: ensure after finalize reused/failed live retired slot\n");
    std::exit(1);
  }

  cp2k_pw_dct_z_plan_release(h_live);

  // Released / retired handle and out-of-range handles must fail safely.
  if (cp2k_pw_dct_z_get_mpi_bufs(h_live, &s, &sl, &r, &rl, &dmy, &dmy, &dmy,
                                 &dmy) == 0 ||
      s != nullptr || sl != 0 ||
      cp2k_pw_dct_z_get_mpi_bufs(-1, &s, &sl, &r, &rl, &dmy, &dmy, &dmy,
                                 &dmy) == 0 ||
      cp2k_pw_dct_z_get_mpi_bufs(99999, &s, &sl, &r, &rl, &dmy, &dmy, &dmy,
                                 &dmy) == 0) {
    std::fprintf(stderr, "FAIL: invalid/released handle was accepted\n");
    std::exit(1);
  }
  cp2k_pw_dct_z_stage1_fw(h_live, rho.data());
  cp2k_pw_dct_z_stage2_xy_solve(-1, kFourPi);
  cp2k_pw_dct_z_stage3_bw(99999, v_after.data());

  // h_fresh must remain valid after releasing retired h_live.
  std::fill(v_after.begin(), v_after.end(), 0.0);
  cp2k_pw_dct_z_stage1_fw(h_fresh, rho.data());
  cp2k_pw_dct_z_stage2_xy_solve(h_fresh, kFourPi);
  cp2k_pw_dct_z_stage3_bw(h_fresh, v_after.data());
  max_diff = 0.0;
  for (size_t i = 0; i < v_before.size(); ++i)
    max_diff = std::max(max_diff, std::fabs(v_before[i] - v_after[i]));
  if (!std::isfinite(max_diff) || max_diff > 1e-15) {
    std::fprintf(stderr, "FAIL: fresh plan degraded (%e)\n", max_diff);
    std::exit(1);
  }
  cp2k_pw_dct_z_plan_release(h_fresh);
  cp2k_pw_dct_z_finalize();
}

void test_many_concurrent_leases() {
  constexpr int kLeases = 24;
  constexpr int nx = 8, ny = 8;
  constexpr double lx = 10.0, ly = 10.0, lz = 12.0;
  int32_t xs = 0, xc = nx, ys = 0, yc = ny;

  std::vector<int32_t> handles(kLeases, -1);
  std::vector<double *> sptrs(kLeases, nullptr);
  for (int i = 0; i < kLeases; ++i) {
    const int nz = 6 + 2 * (i % 4);
    handles[i] = cp2k_pw_dct_z_plan_ensure(nx, ny, nz, 1, 0, &xs, &xc, &ys,
                                           &yc, lx, ly, lz, 1);
    if (handles[i] < 0) {
      std::fprintf(stderr, "FAIL: >16 concurrent lease failed at %d\n", i);
      std::exit(1);
    }
    double *r = nullptr;
    int64_t sl = 0, rl = 0;
    const int32_t *dmy = nullptr;
    if (cp2k_pw_dct_z_get_mpi_bufs(handles[i], &sptrs[i], &sl, &r, &rl, &dmy,
                                   &dmy, &dmy, &dmy) != 0 ||
        !sptrs[i]) {
      std::fprintf(stderr, "FAIL: get_mpi_bufs failed for lease %d\n", i);
      std::exit(1);
    }
    for (int j = 0; j < i; ++j) {
      if (handles[i] == handles[j] || sptrs[i] == sptrs[j]) {
        std::fprintf(stderr, "FAIL: concurrent lease collision (%d vs %d)\n",
                     j, i);
        std::exit(1);
      }
    }
  }

  for (int idx : {0, kLeases - 1}) {
    const int nz = 6 + 2 * (idx % 4);
    std::vector<double> rho(static_cast<size_t>(nx) * ny * nz, 0.0);
    std::vector<double> pot(rho.size(), 0.0);
    const double gx = kTwoPi / lx, gz = kPi / lz, dz = lz / nz;
    const double g2 = gx * gx + gz * gz;
    for (int iz = 0; iz < nz; ++iz) {
      const double cz = std::cos(gz * (iz + 0.5) * dz);
      for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
          rho[(static_cast<size_t>(iz) * ny + iy) * nx + ix] =
              std::cos(gx * ix * (lx / nx)) * cz;
        }
      }
    }
    cp2k_pw_dct_z_stage1_fw(handles[idx], rho.data());
    cp2k_pw_dct_z_stage2_xy_solve(handles[idx], kFourPi);
    cp2k_pw_dct_z_stage3_bw(handles[idx], pot.data());
    double max_err = 0.0;
    for (size_t i = 0; i < rho.size(); ++i)
      max_err = std::max(max_err, std::fabs(pot[i] - (kFourPi / g2) * rho[i]));
    if (!std::isfinite(max_err) || max_err > 1e-13) {
      std::fprintf(stderr, "FAIL: lease %d solve error %e\n", idx, max_err);
      std::exit(1);
    }
  }

  for (int h : handles)
    cp2k_pw_dct_z_plan_release(h);
  cp2k_pw_dct_z_finalize();
}

} // namespace

int main() {
  feenableexcept(FE_DIVBYZERO | FE_INVALID);

  // Invalid parameter guardrails
  int32_t z0 = 0, z1 = 1, bad_s = -1, oob_c = 9;
  if (cp2k_pw_dct_z_plan_ensure(0, 8, 8, 1, 0, &z0, &z1, &z0, &z1, 1.0, 1.0,
                                1.0, 1) >= 0) {
    std::fprintf(stderr, "FAIL: accepted nx=0\n");
    return 1;
  }
  if (cp2k_pw_dct_z_plan_ensure(8, 8, 1, 1, 0, &z0, &z1, &z0, &z1, 1.0, 1.0,
                                1.0, 1) >= 0) {
    std::fprintf(stderr, "FAIL: accepted nz=1\n");
    return 1;
  }
  if (cp2k_pw_dct_z_plan_ensure(8, 8, 8, 1, 0, &bad_s, &z1, &z0, &z1, 1.0, 1.0,
                                1.0, 1) >= 0 ||
      cp2k_pw_dct_z_plan_ensure(8, 8, 8, 1, 0, &z0, &oob_c, &z0, &z1, 1.0, 1.0,
                                1.0, 1) >= 0) {
    std::fprintf(stderr, "FAIL: accepted out-of-range rank box\n");
    return 1;
  }

  test_concurrent_plan_pinning();
  test_clear_while_active_and_validation();
  test_many_concurrent_leases();

  run_parity_case(16, 16, 16, 1, 1, 12.0, 14.0, 18.0, kFourPi);
  run_parity_case(15, 17, 19, 1, 1, 11.3, 13.7, 21.1, kFourPi);
  run_parity_case(24, 20, 28, 4, 1, 18.0, 15.0, 24.0, kFourPi);
  run_parity_case(27, 25, 29, 4, 2, 19.5, 17.5, 27.5, kFourPi);
  // Also test np > nz (idle ranks in kz partition)
  run_parity_case(18, 16, 4, 4, 2, 10.0, 10.0, 8.0, kFourPi);

  test_analytic_modes_zero_mode_and_adjoint();
  test_grid_refinement_and_fd_residual();
  test_charged_mixed_schur_constraints();

  cp2k_pw_dct_z_finalize();
  std::printf("PASS: test_pw_dct_z\n");
  return 0;
}
