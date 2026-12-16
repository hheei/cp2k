/*----------------------------------------------------------------------------*/
/*  CP2K: A general program to perform molecular dynamics simulations         */
/*  Copyright 2000-2026 CP2K developers group <https://cp2k.org>              */
/*                                                                            */
/*  SPDX-License-Identifier: GPL-2.0-or-later                                 */
/*----------------------------------------------------------------------------*/
/*  ASan+UBSan Legality & Numerical Parity Test for Native Z-DCT Solver       */
/*----------------------------------------------------------------------------*/
#include "pw_dct_z.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fftw3.h>
#include <vector>

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

// Reference: exact CP2K dct.F 2*nz even-symmetric expansion (z[nz] = z[nz-1],
// z[nz+1..2*nz-1] = z[nz-1..1]) solved via full 3D FFTW R2C/C2R inverse
// Laplacian in a [lx, ly, 2*lz] periodic box.
void reference_2nz_solve(int nx, int ny, int nz, double lx, double ly,
                         double lz, double scale, const std::vector<double> &in,
                         std::vector<double> &out_r3d,
                         std::vector<double> &out_nyq) {
  const int nz2 = 2 * nz;
  const int nxh = nx / 2 + 1;
  std::vector<double> exp_r(static_cast<size_t>(nz2) * ny * nx, 0.0);
  // Fortran layout: ix + nx*(iy + ny*iz) -> C row-major [iz][iy][ix]
  for (int iy = 0; iy < ny; ++iy) {
    for (int ix = 0; ix < nx; ++ix) {
      for (int iz = 0; iz < nz; ++iz) {
        const double v = in[static_cast<size_t>(ix) +
                            nx * (static_cast<size_t>(iy) + ny * iz)];
        exp_r[(static_cast<size_t>(iz) * ny + iy) * nx + ix] = v;
        if (iz > 0) {
          exp_r[(static_cast<size_t>(nz2 - iz) * ny + iy) * nx + ix] = v;
        }
      }
      // dct.F places z = nz copy of z = nz-1 (matches REDFT00(nz+1) z[nz]=z[nz-1])
      const double v_top = in[static_cast<size_t>(ix) +
                              nx * (static_cast<size_t>(iy) + ny * (nz - 1))];
      exp_r[(static_cast<size_t>(nz) * ny + iy) * nx + ix] = v_top;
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
  out_nyq.assign(static_cast<size_t>(nx) * ny, 0.0);
  for (int iz = 0; iz < nz; ++iz) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        out_r3d[static_cast<size_t>(ix) +
                nx * (static_cast<size_t>(iy) + ny * iz)] =
            exp_r[(static_cast<size_t>(iz) * ny + iy) * nx + ix];
      }
    }
  }
  for (int iy = 0; iy < ny; ++iy) {
    for (int ix = 0; ix < nx; ++ix) {
      out_nyq[static_cast<size_t>(ix) + nx * iy] =
          exp_r[(static_cast<size_t>(nz) * ny + iy) * nx + ix];
    }
  }
}

void run_case(int nx, int ny, int nz, int px, int py, double lx, double ly,
              double lz, double scale) {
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

  // Smooth + oscillatory non-zero-mean input (also stresses G=0 mode removal)
  std::vector<double> in_global(static_cast<size_t>(nx) * ny * nz);
  for (int iz = 0; iz < nz; ++iz) {
    for (int iy = 0; iy < ny; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        const double x = static_cast<double>(ix) / nx;
        const double y = static_cast<double>(iy) / ny;
        const double z = static_cast<double>(iz) / nz;
        const double val =
            0.37 + std::sin(kTwoPi * (x + 2.0 * y)) * std::cos(kTwoPi * 0.5 * z) +
            0.4 * std::exp(-12.0 * ((x - 0.3) * (x - 0.3) + (y - 0.6) * (y - 0.6) +
                                    (z - 0.4) * (z - 0.4))) -
            0.25 * std::cos(kTwoPi * (3.0 * x - y)) * (z - 0.5);
        in_global[static_cast<size_t>(ix) +
                  nx * (static_cast<size_t>(iy) + ny * iz)] = val;
      }
    }
  }

  std::vector<double> ref_r3d, ref_nyq;
  reference_2nz_solve(nx, ny, nz, lx, ly, lz, scale, in_global, ref_r3d,
                      ref_nyq);

  std::vector<int32_t> handles(np, -1);
  std::vector<double *> sbuf(np, nullptr), rbuf(np, nullptr);
  std::vector<int64_t> slen(np, 0), rlen(np, 0);
  std::vector<const int32_t *> sc(np, nullptr), sd(np, nullptr), rc(np, nullptr),
      rd(np, nullptr);
  std::vector<std::vector<double>> loc_in(np), loc_out(np), loc_nyq(np);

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
    loc_nyq[r].assign(nloc_xy, 0.0);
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

  // Stage 1: forward Z-DCT
  for (int r = 0; r < np; ++r) {
    cp2k_pw_dct_z_stage1_fw(handles[r],
                            loc_in[r].empty() ? nullptr : loc_in[r].data());
  }
  // Simulated forward MPI_Alltoallv (sbuf -> rbuf)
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
  // Stage 2: 2D-XY R2C -> Green's op -> C2R
  for (int r = 0; r < np; ++r) {
    cp2k_pw_dct_z_stage2_xy_solve(handles[r], scale);
  }
  // Simulated reverse MPI_Alltoallv (rbuf -> sbuf)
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
  // Stage 3: backward Z-DCT (with Nyquist plane)
  for (int r = 0; r < np; ++r) {
    cp2k_pw_dct_z_stage3_bw(handles[r],
                            loc_out[r].empty() ? nullptr : loc_out[r].data(),
                            loc_nyq[r].empty() ? nullptr : loc_nyq[r].data());
  }

  double max_err = 0.0, max_ref = 0.0;
  double max_nyq_err = 0.0, max_nyq_ref = 0.0;
  for (int r = 0; r < np; ++r) {
    for (int iz = 0; iz < nz; ++iz) {
      for (int ly_i = 0; ly_i < yc[r]; ++ly_i) {
        for (int lx_i = 0; lx_i < xc[r]; ++lx_i) {
          const double got =
              loc_out[r][static_cast<size_t>(lx_i) +
                         xc[r] * (static_cast<size_t>(ly_i) + yc[r] * iz)];
          const double ref =
              ref_r3d[static_cast<size_t>(xs[r] + lx_i) +
                      nx * (static_cast<size_t>(ys[r] + ly_i) + ny * iz)];
          max_err = std::fmax(max_err, std::fabs(got - ref));
          max_ref = std::fmax(max_ref, std::fabs(ref));
        }
      }
    }
    for (int ly_i = 0; ly_i < yc[r]; ++ly_i) {
      for (int lx_i = 0; lx_i < xc[r]; ++lx_i) {
        const double got =
            loc_nyq[r][static_cast<size_t>(lx_i) + xc[r] * ly_i];
        const double ref =
            ref_nyq[static_cast<size_t>(xs[r] + lx_i) + nx * (ys[r] + ly_i)];
        max_nyq_err = std::fmax(max_nyq_err, std::fabs(got - ref));
        max_nyq_ref = std::fmax(max_nyq_ref, std::fabs(ref));
      }
    }
  }

  const double rel = max_err / std::fmax(max_ref, 1.0);
  const double rel_nyq = max_nyq_err / std::fmax(max_nyq_ref, 1.0);
  std::printf("pw_dct_z %dx%dx%d (%dx%d): rel=%.3e rel_nyq=%.3e\n", nx, ny, nz,
              px, py, rel, rel_nyq);
  if (rel > 1e-13 || rel_nyq > 1e-13) {
    std::fprintf(stderr, "FAIL: accuracy threshold exceeded\n");
    std::exit(1);
  }

  for (int r = 0; r < np; ++r) {
    cp2k_pw_dct_z_plan_release(handles[r]);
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

} // namespace

int main() {
  // Invalid parameter guardrails
  int32_t z0 = 0, z1 = 1;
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

  test_concurrent_plan_pinning();

  run_case(16, 16, 16, 1, 1, 12.0, 14.0, 18.0, 4.0 * 3.14159265358979323846);
  run_case(15, 17, 19, 1, 1, 11.3, 13.7, 21.1, 4.0 * 3.14159265358979323846);
  run_case(24, 20, 28, 4, 1, 18.0, 15.0, 24.0, 4.0 * 3.14159265358979323846);
  run_case(27, 25, 29, 4, 2, 19.5, 17.5, 27.5, 4.0 * 3.14159265358979323846);
  // Also test np > nz (idle ranks in kz partition)
  run_case(18, 16, 4, 4, 2, 10.0, 10.0, 8.0, 4.0 * 3.14159265358979323846);

  cp2k_pw_dct_z_finalize();
  std::printf("PASS: test_pw_dct_z\n");
  return 0;
}
