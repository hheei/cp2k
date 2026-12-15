/*----------------------------------------------------------------------------*/
/*  CP2K MLIR Pilot — Standalone Correctness Verification & Microbenchmark    */
/*----------------------------------------------------------------------------*/
#include "cp2k_mlir_vdw.h"
#include "cp2k_mlir_kernels_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

extern "C" {
void cp2k_vdw_matvec_b2(int nqs, const double *kernel,
                        const double *t1_re, const double *t1_im,
                        const double *t2_re, const double *t2_im,
                        double *u1_re, double *u1_im,
                        double *u2_re, double *u2_im);

void cp2k_fortran_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h,
    int64_t nray_loc, int64_t nray_alloc, int64_t ray_off_loc,
    int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2,
    double *thetas_h_ri, double *e_acc_out);

int32_t cpp_unfused_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h,
    int64_t nray_loc, int64_t nray_alloc, int64_t ray_off_loc,
    int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2,
    double *thetas_h_ri, double *e_acc_out);

int32_t cpp_fused_vdw_energy_half(
    int64_t nx, int64_t ny, int64_t nz, int64_t nz_h,
    int64_t nray_loc, int64_t nray_alloc, int64_t ray_off_loc,
    int64_t nqs, int64_t nr_points,
    double dk, const double *b2, double inv_N, int32_t energy_only,
    const double *kernel, const double *d2phi_dk2,
    double *thetas_h_ri, double *e_acc_out);
}

struct VdwTable {
  int64_t nqs = 0;
  int64_t nr_points = 0;
  double r_max = 0.0;
  double dk = 0.0;
  std::vector<double> q_mesh;
  std::vector<double> kernel;    // [nr_points+1][nqs][nqs]
  std::vector<double> d2phi_dk2; // [nr_points+1][nqs][nqs]
};

static bool load_vdw_kernel_table(const std::string &path, VdwTable &tab) {
  std::ifstream in(path);
  if (!in) return false;
  in >> tab.nqs >> tab.nr_points >> tab.r_max;
  if (!in || tab.nqs != 20 || tab.nr_points < 1) return false;
  tab.dk = 2.0 * M_PI / tab.r_max;
  tab.q_mesh.resize(tab.nqs);
  for (int64_t i = 0; i < tab.nqs; ++i) in >> tab.q_mesh[i];
  const size_t total = static_cast<size_t>(tab.nr_points + 1) * tab.nqs * tab.nqs;
  tab.kernel.assign(total, 0.0);
  tab.d2phi_dk2.assign(total, 0.0);
  std::vector<double> phi(tab.nr_points + 1);
  for (int64_t q1 = 0; q1 < tab.nqs; ++q1) {
    for (int64_t q2 = 0; q2 <= q1; ++q2) {
      for (int64_t k = 0; k <= tab.nr_points; ++k) in >> phi[k];
      for (int64_t k = 0; k <= tab.nr_points; ++k) {
        const size_t base = static_cast<size_t>(k) * tab.nqs * tab.nqs;
        tab.kernel[base + q1 * tab.nqs + q2] = phi[k];
        tab.kernel[base + q2 * tab.nqs + q1] = phi[k];
      }
    }
  }
  for (int64_t q1 = 0; q1 < tab.nqs; ++q1) {
    for (int64_t q2 = 0; q2 <= q1; ++q2) {
      for (int64_t k = 0; k <= tab.nr_points; ++k) in >> phi[k];
      for (int64_t k = 0; k <= tab.nr_points; ++k) {
        const size_t base = static_cast<size_t>(k) * tab.nqs * tab.nqs;
        tab.d2phi_dk2[base + q1 * tab.nqs + q2] = phi[k];
        tab.d2phi_dk2[base + q2 * tab.nqs + q1] = phi[k];
      }
    }
  }
  return static_cast<bool>(in);
}

static void fill_deterministic(std::vector<double> &buf, uint64_t seed) {
  uint64_t x = seed;
  for (double &v : buf) {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    const double u = static_cast<double>((x * 2685821657736338717ULL) >> 11) *
                     (1.0 / 9007199254740992.0);
    v = (u - 0.5) * 2.0;
  }
}

struct Stats {
  double median_ms, mean_ms, min_ms, max_ms, stdev_ms;
};

static Stats compute_stats(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  const double mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
  double sq = 0.0;
  for (double x : v) sq += (x - mean) * (x - mean);
  return {v[n / 2], mean, v.front(), v.back(), std::sqrt(sq / std::max<size_t>(1, n - 1))};
}

static bool run_correctness_case(const VdwTable &tab, const char *label,
                                 int64_t nx, int64_t ny, int64_t nz,
                                 int64_t nray_loc, int64_t nray_alloc,
                                 int64_t ray_off_loc, const double b2[3],
                                 int32_t energy_only) {
  const int64_t nz_h = nz / 2 + 1;
  const double inv_N = 1.0 / (static_cast<double>(nx) * ny * nz);
  const size_t n_doubles = static_cast<size_t>(tab.nqs) * nray_alloc * nx * 2U;

  std::vector<double> orig(n_doubles);
  fill_deterministic(orig, 0x123456789abcdef0ULL ^ static_cast<uint64_t>(nx * 31 + ny * 7 + nz + energy_only));

  std::vector<double> th_f = orig, th_u = orig, th_c = orig, th_m = orig;
  double e_f = 0, e_u = 0, e_c = 0, e_m = 0;

  cp2k_fortran_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc,
                               tab.nqs, tab.nr_points, tab.dk, b2, inv_N, energy_only,
                               tab.kernel.data(), tab.d2phi_dk2.data(), th_f.data(), &e_f);
  cpp_unfused_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc,
                              tab.nqs, tab.nr_points, tab.dk, b2, inv_N, energy_only,
                              tab.kernel.data(), tab.d2phi_dk2.data(), th_u.data(), &e_u);
  cpp_fused_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc,
                            tab.nqs, tab.nr_points, tab.dk, b2, inv_N, energy_only,
                            tab.kernel.data(), tab.d2phi_dk2.data(), th_c.data(), &e_c);
  int32_t rc = cp2k_mlir_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc,
                                         tab.nqs, tab.nr_points, tab.dk, b2, inv_N, energy_only,
                                         tab.kernel.data(), tab.d2phi_dk2.data(), th_m.data(), &e_m);
  if (rc != 0) {
    std::printf("[FAIL] %s: MLIR returned rc=%d\n", label, rc);
    return false;
  }

  const double e_scale = std::max(1.0, std::fabs(e_f));
  const double rel_e_m = std::fabs(e_m - e_f) / e_scale;
  const double rel_e_u = std::fabs(e_u - e_f) / e_scale;
  const double rel_e_c = std::fabs(e_c - e_f) / e_scale;

  double max_th_m = 0.0, max_th_ref = 1e-30;
  for (size_t i = 0; i < n_doubles; ++i) {
    max_th_ref = std::max(max_th_ref, std::fabs(th_f[i]));
    max_th_m = std::max(max_th_m, std::fabs(th_m[i] - th_f[i]));
  }
  const double rel_th_m = max_th_m / max_th_ref;

  // For energy_only=1, verify thetas_h was not modified at all
  bool eo_clean = true;
  if (energy_only) {
    eo_clean = (std::memcmp(orig.data(), th_m.data(), n_doubles * sizeof(double)) == 0);
  }

  const bool ok = (rel_e_m < 1e-13) && (rel_th_m < 1e-13) && eo_clean;
  std::printf("[%s] %-26s eo=%d  rel_dE(mlir)=%.3e  rel_dTheta(mlir)=%.3e  rel_dE(cpp_u)=%.3e  rel_dE(cpp_f)=%.3e\n",
              ok ? "PASS" : "FAIL", label, energy_only, rel_e_m, rel_th_m, rel_e_u, rel_e_c);
  return ok;
}

int main(int argc, char **argv) {
  std::string table_path = "/home/chlo/.local/share/cp2k/source/2026.2.1-mlir-pilot/worktree/data/vdW_kernel_table.dat";
  std::string mode = "all"; // "test", "kernel", "bench", "bench_mlir", "bench_fortran", "bench_cpp_unfused", "bench_cpp_fused"
  int reps = 7;
  int64_t bench_nx = 400, bench_ny = 360, bench_nz = 625, bench_nray = 3521;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--table" && i + 1 < argc) table_path = argv[++i];
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (a == "--nray" && i + 1 < argc) bench_nray = std::atoll(argv[++i]);
    else if (a == "--nx" && i + 1 < argc) bench_nx = std::atoll(argv[++i]);
  }

  VdwTable tab;
  if (!load_vdw_kernel_table(table_path, tab)) {
    std::fprintf(stderr, "Failed to load vdW kernel table: %s\n", table_path.c_str());
    return 1;
  }

  if (mode == "all" || mode == "test") {
    std::printf("=== Correctness Suite (vdW_kernel_table.dat: nqs=%ld, nr_points=%ld, dk=%.10f) ===\n",
                tab.nqs, tab.nr_points, tab.dk);
    bool all_ok = true;
    const double b2_std[3] = {0.015, 0.018, 0.008};
    // Exact knot test: b2_x = (2*dk)^2 so l=1,2,3... hit exact multiples of dk!
    const double b2_knot[3] = {tab.dk * tab.dk, 4.0 * tab.dk * tab.dk, 0.0};

    all_ok &= run_correctness_case(tab, "even_even_even", 16, 12, 14, 24, 28, 7, b2_std, 0);
    all_ok &= run_correctness_case(tab, "even_even_even", 16, 12, 14, 24, 28, 7, b2_std, 1);
    all_ok &= run_correctness_case(tab, "odd_odd_odd",    17, 13, 15, 25, 29, 11, b2_std, 0);
    all_ok &= run_correctness_case(tab, "odd_odd_odd",    17, 13, 15, 25, 29, 11, b2_std, 1);
    all_ok &= run_correctness_case(tab, "even_odd_odd",   20, 15, 19, 30, 32, 0, b2_std, 0);
    all_ok &= run_correctness_case(tab, "odd_even_even",  21, 16, 18, 30, 32, 5, b2_std, 0);
    all_ok &= run_correctness_case(tab, "exact_knots_m*dk", 32, 10, 10, 12, 16, 0, b2_knot, 0);
    all_ok &= run_correctness_case(tab, "exact_knots_m*dk", 32, 10, 10, 12, 16, 0, b2_knot, 1);
    all_ok &= run_correctness_case(tab, "prod_slice_400x360x625", 400, 360, 625, 64, 68, 1000, b2_std, 0);

    // Error guard tests
    double dummy_e = 0.0;
    std::vector<double> tiny(20 * 2 * 4 * 2, 0.1);
    const double b2_huge[3] = {1e8, 0.0, 0.0};
    int32_t rc_nqs = cp2k_mlir_vdw_energy_half(4, 4, 4, 3, 2, 2, 0, 16, tab.nr_points,
                                               tab.dk, b2_std, 1.0/64.0, 0,
                                               tab.kernel.data(), tab.d2phi_dk2.data(),
                                               tiny.data(), &dummy_e);
    int32_t rc_oob = cp2k_mlir_vdw_energy_half(4, 4, 4, 3, 2, 2, 0, 20, tab.nr_points,
                                               tab.dk, b2_huge, 1.0/64.0, 0,
                                               tab.kernel.data(), tab.d2phi_dk2.data(),
                                               tiny.data(), &dummy_e);
    bool guards_ok = (rc_nqs == 1 && rc_oob == 2);
    std::printf("[%s] error_guards               rc_nqs=%d (expect 1), rc_oob=%d (expect 2)\n",
                guards_ok ? "PASS" : "FAIL", rc_nqs, rc_oob);
    all_ok &= guards_ok;
    if (!all_ok) return 2;
  }

  if (mode == "all" || mode == "kernel") {
    // Isolated kernel benchmark on real symmetrized vdW_kernel_table.dat planes
    // (16-mode batch cycling through 256 planes = ~800 KiB L2 working set, 700,000 mode evaluations)
    constexpr int B = 16;
    constexpr int n_batches = 43750; // 43,750 * 16 = 700,000 paired modes (matches 400x360x625 slice)
    alignas(64) double T_batch[B * 80], Y_ref[B * 80], Y_cpp[B * 80], Y_mlir[B * 80];
    alignas(64) int64_t k_idx[B];
    alignas(64) double Av[B], Bv[B], Cv[B], Dv[B];
    std::vector<double> tmp_t(B * 80);
    fill_deterministic(tmp_t, 0xabcdef0123456789ULL);
    std::memcpy(T_batch, tmp_t.data(), sizeof(T_batch));
    const double inv_N = 1.0 / (400.0 * 360.0 * 625.0);
    const double dk2_6 = (tab.dk * tab.dk) / 6.0;
    for (int m = 0; m < B; ++m) {
      k_idx[m] = 5 + m * 12;
      Av[m] = 0.31 + 0.03 * m;
      Bv[m] = 1.0 - Av[m];
      Cv[m] = (Av[m] * Av[m] * Av[m] - Av[m]) * dk2_6;
      Dv[m] = (Bv[m] * Bv[m] * Bv[m] - Bv[m]) * dk2_6;
    }

    auto unfused_batch = [&](int64_t off, double *Y) {
      double e = 0.0;
      double k_buf[400], u[80];
      for (int m = 0; m < B; ++m) {
        const int64_t ki = (k_idx[m] + off) % 256;
        const double *K0 = tab.kernel.data() + ki * 400;
        const double *K1 = K0 + 400;
        const double *D0 = tab.d2phi_dk2.data() + ki * 400;
        const double *D1 = D0 + 400;
        const double A = Av[m], Bm = Bv[m], C = Cv[m], D = Dv[m];
        for (int q1 = 0; q1 < 20; ++q1) {
          for (int q2 = 0; q2 <= q1; ++q2) {
            const double v = (A * K0[q1 * 20 + q2] + Bm * K1[q1 * 20 + q2]) +
                             (C * D0[q1 * 20 + q2] + D * D1[q1 * 20 + q2]);
            k_buf[q1 * 20 + q2] = v;
            k_buf[q2 * 20 + q1] = v;
          }
        }
        const double *T = T_batch + m * 80;
        double *Ym = Y + m * 80;
        cp2k_vdw_matvec_b2(20, k_buf, T, T + 20, T + 40, T + 60, u, u + 20, u + 40, u + 60);
        for (int i = 0; i < 80; ++i) {
          e += u[i] * T[i];
          Ym[i] = inv_N * u[i];
        }
      }
      return e;
    };

    auto cpp_fused_batch = [&](int64_t off, double *Y) {
      double e = 0.0;
      for (int m = 0; m < B; ++m) {
        const int64_t ki = (k_idx[m] + off) % 256;
        const double *K0 = tab.kernel.data() + ki * 400;
        const double *K1 = K0 + 400;
        const double *D0 = tab.d2phi_dk2.data() + ki * 400;
        const double *D1 = D0 + 400;
        const double A = Av[m], Bm = Bv[m], C = Cv[m], D = Dv[m];
        const double *T = T_batch + m * 80;
        double *Ym = Y + m * 80;
        double u[4][20] = {{0.0}};
        for (int q1 = 0; q1 < 20; ++q1) {
          const double t0 = T[q1], t1 = T[20 + q1], t2 = T[40 + q1], t3 = T[60 + q1];
          const int ro = q1 * 20;
          for (int q2 = 0; q2 < 20; ++q2) {
            const double kv = (A * K0[ro + q2] + Bm * K1[ro + q2]) +
                              (C * D0[ro + q2] + D * D1[ro + q2]);
            u[0][q2] += t0 * kv; u[1][q2] += t1 * kv;
            u[2][q2] += t2 * kv; u[3][q2] += t3 * kv;
          }
        }
        for (int c = 0; c < 4; ++c) {
          for (int q2 = 0; q2 < 20; ++q2) {
            Ym[c * 20 + q2] = inv_N * u[c][q2];
            e += u[c][q2] * T[c * 20 + q2];
          }
        }
      }
      return e;
    };

    auto mlir_single_batch = [&](int64_t off, double *Y) {
      double e = 0.0;
      for (int m = 0; m < B; ++m) {
        const int64_t ki = (k_idx[m] + off) % 256;
        const double *K0 = tab.kernel.data() + ki * 400;
        const double *D0 = tab.d2phi_dk2.data() + ki * 400;
        e += vdw_kernel_b2_full(K0, K0 + 400, D0, D0 + 400, T_batch + m * 80,
                                Y + m * 80, Av[m], Bv[m], Cv[m], Dv[m], inv_N);
      }
      return e;
    };

    alignas(64) int64_t k_idx_off[B];
    auto mlir_batched_fn = [&](int64_t off, double *Y) {
      for (int m = 0; m < B; ++m) k_idx_off[m] = (k_idx[m] + off) % 256;
      return vdw_batch_b2_full(tab.kernel.data(), tab.d2phi_dk2.data(), k_idx_off,
                               Av, Bv, Cv, Dv, T_batch, Y, B, inv_N);
    };

    const double kernel_flops = static_cast<double>(n_batches) * B * 5840.0;
    std::printf("\n=== Isolated Kernel Benchmark (700,000 paired-mode b2_full evals, real symmetrized table, reps=%d) ===\n", reps);
    auto run_k = [&](const char *name, auto fn, double *Y) -> std::pair<Stats, double> {
      double acc = 0.0;
      for (int b = 0; b < 500; ++b) acc += fn(b & 63, Y);
      std::vector<double> times;
      for (int r = 0; r < reps; ++r) {
        acc = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int b = 0; b < n_batches; ++b) acc += fn(b & 63, Y);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
      Stats s = compute_stats(times);
      const double ns_per_mode = s.median_ms * 1e6 / (static_cast<double>(n_batches) * B);
      const double gflops = (kernel_flops / 1e9) / (s.median_ms / 1e3);
      std::printf("%-30s median=%6.2f ms (mean=%6.2f ± %4.2f ms)  %6.2f ns/mode  %5.1f GFLOP/s  acc=%.10e\n",
                  name, s.median_ms, s.mean_ms, s.stdev_ms, ns_per_mode, gflops, acc);
      return {s, acc};
    };

    auto [su, eu] = run_k("Unfused (interp+AVX512mv+dot)", unfused_batch, Y_ref);
    auto [sc, ec] = run_k("C++ Fused Control", cpp_fused_batch, Y_cpp);
    std::printf("   -> speedup vs Unfused: %.2fx  (|dE|/|E|=%.3e)\n",
                su.median_ms / sc.median_ms, std::fabs(ec - eu) / std::max(1.0, std::fabs(eu)));
    auto [sm1, em1] = run_k("MLIR AOT Single-Mode", mlir_single_batch, Y_mlir);
    std::printf("   -> speedup vs Unfused: %.2fx  (|dE|/|E|=%.3e)\n",
                su.median_ms / sm1.median_ms, std::fabs(em1 - eu) / std::max(1.0, std::fabs(eu)));
    auto [smb, emb] = run_k("MLIR AOT Batched-16", mlir_batched_fn, Y_mlir);
    std::printf("   -> speedup vs Unfused: %.2fx  (|dE|/|E|=%.3e)\n",
                su.median_ms / smb.median_ms, std::fabs(emb - eu) / std::max(1.0, std::fabs(eu)));
  }

  if (mode != "test" && mode != "kernel") {
    const int64_t nx = bench_nx, ny = bench_ny, nz = bench_nz;
    const int64_t nz_h = nz / 2 + 1;
    const int64_t nray_loc = bench_nray;
    const int64_t nray_alloc = nray_loc + 1; // realistic CP2K padded pitch
    const int64_t ray_off_loc = 3521;        // representative interior rank
    // Realistic 921-atom CuPc/ice box (27.4 x 24.8 x 43.0 Angstrom -> ~51.8 x 46.9 x 81.3 Bohr)
    const double b2_prod[3] = {
        (2.0 * M_PI / 51.8) * (2.0 * M_PI / 51.8),
        (2.0 * M_PI / 46.9) * (2.0 * M_PI / 46.9),
        (2.0 * M_PI / 81.3) * (2.0 * M_PI / 81.3)};
    const double inv_N = 1.0 / (static_cast<double>(nx) * ny * nz);
    const size_t n_doubles = static_cast<size_t>(tab.nqs) * nray_alloc * nx * 2U;
    std::vector<double> init(n_doubles), work(n_doubles);
    fill_deterministic(init, 0xdeadbeefcafe1234ULL);

    const double thetas_mb = static_cast<double>(n_doubles * sizeof(double)) / (1024.0 * 1024.0);
    // Compute exact FLOPs: per paired l: interp 6*400=2400 + matvec 4*2*400=3200 + dot 2*80=160 + scale 80 = 5840 FLOPs
    // per single l (2 per ray for even nx): interp 2400 + matvec 2*2*400=1600 + dot 80 + scale 40 = 4120 FLOPs
    const int64_t l_half = (nx - 1) / 2;
    const int64_t n_single = (nx % 2 == 0) ? 2 : 1;
    const double total_flops = static_cast<double>(nray_loc) * (l_half * 5840.0 + n_single * 4120.0);
    // Minimum algorithmic bytes: read+write thetas_h (2 * thetas_mb) + 4 kernel slices per l
    const double min_thetas_bytes = 2.0 * static_cast<double>(nray_loc) * nx * tab.nqs * 16.0;

    std::printf("\n=== Optimization-Region Benchmark (nx=%ld ny=%ld nz=%ld, nray_loc=%ld, thetas_h=%.1f MiB, reps=%d) ===\n",
                nx, ny, nz, nray_loc, thetas_mb, reps);

    auto run_impl = [&](const char *name, auto fn) -> std::pair<Stats, double> {
      double e = 0.0;
      // 1 warmup iteration
      std::memcpy(work.data(), init.data(), n_doubles * sizeof(double));
      fn(work.data(), &e);
      std::vector<double> times;
      times.reserve(reps);
      for (int r = 0; r < reps; ++r) {
        std::memcpy(work.data(), init.data(), n_doubles * sizeof(double));
        auto t0 = std::chrono::steady_clock::now();
        fn(work.data(), &e);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      }
      Stats s = compute_stats(times);
      const double gflops = (total_flops / 1e9) / (s.median_ms / 1e3);
      const double eff_bw = (min_thetas_bytes / 1e9) / (s.median_ms / 1e3);
      std::printf("%-24s median=%7.2f ms  mean=%7.2f ± %5.2f ms  [min=%6.2f, max=%6.2f]  %.1f GFLOP/s  eff_theta_BW=%5.2f GB/s  e=%.12e\n",
                  name, s.median_ms, s.mean_ms, s.stdev_ms, s.min_ms, s.max_ms, gflops, eff_bw, e);
      return {s, e};
    };

    double e_ref = 0.0;
    Stats s_ref{};
    if (mode == "all" || mode == "bench" || mode == "bench_fortran") {
      auto [s, e] = run_impl("CP2K Fortran (213fd76)", [&](double *p, double *out) {
        cp2k_fortran_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc,
                                     tab.nqs, tab.nr_points, tab.dk, b2_prod, inv_N, 0,
                                     tab.kernel.data(), tab.d2phi_dk2.data(), p, out);
      });
      s_ref = s; e_ref = e;
    }
    if (mode == "all" || mode == "bench" || mode == "bench_cpp_unfused") {
      auto [s, e] = run_impl("C++ Unfused Control", [&](double *p, double *out) {
        cpp_unfused_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc,
                                    tab.nqs, tab.nr_points, tab.dk, b2_prod, inv_N, 0,
                                    tab.kernel.data(), tab.d2phi_dk2.data(), p, out);
      });
      if (s_ref.median_ms > 0)
        std::printf("   -> speedup vs CP2K Fortran: %.2fx  (|dE|/|E|=%.3e)\n",
                    s_ref.median_ms / s.median_ms, std::fabs(e - e_ref) / std::max(1.0, std::fabs(e_ref)));
    }
    if (mode == "all" || mode == "bench" || mode == "bench_cpp_fused") {
      auto [s, e] = run_impl("C++ Fused Control", [&](double *p, double *out) {
        cpp_fused_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc,
                                  tab.nqs, tab.nr_points, tab.dk, b2_prod, inv_N, 0,
                                  tab.kernel.data(), tab.d2phi_dk2.data(), p, out);
      });
      if (s_ref.median_ms > 0)
        std::printf("   -> speedup vs CP2K Fortran: %.2fx  (|dE|/|E|=%.3e)\n",
                    s_ref.median_ms / s.median_ms, std::fabs(e - e_ref) / std::max(1.0, std::fabs(e_ref)));
    }
    if (mode == "all" || mode == "bench" || mode == "bench_mlir") {
      auto [s, e] = run_impl("MLIR AOT Fused (Pilot)", [&](double *p, double *out) {
        cp2k_mlir_vdw_energy_half(nx, ny, nz, nz_h, nray_loc, nray_alloc, ray_off_loc,
                                  tab.nqs, tab.nr_points, tab.dk, b2_prod, inv_N, 0,
                                  tab.kernel.data(), tab.d2phi_dk2.data(), p, out);
      });
      if (s_ref.median_ms > 0)
        std::printf("   -> speedup vs CP2K Fortran: %.2fx  (|dE|/|E|=%.3e)\n",
                    s_ref.median_ms / s.median_ms, std::fabs(e - e_ref) / std::max(1.0, std::fabs(e_ref)));
    }
  }
  return 0;
}
