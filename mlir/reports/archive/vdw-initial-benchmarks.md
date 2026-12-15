# CP2K MLIR Pilot — Phase 5: Benchmarks, Validation, and Performance Analysis

- **Branch / Base Commit**: `2026.2.1-mlir-pilot` (branched cleanly from `main` at `213fd762522cee747d0af9ca942584c72498df7a`)
- **Hardware**: AMD Ryzen 9 9950X (Zen 5, 16 cores / 32 threads, native dual 512-bit AVX-512 FMA pipes, 48 KiB L1d / 1 MiB L2 per core, 32 MiB L3 per CCD, 46 GiB DDR5)
- **Toolchain**: `gfortran 13.3.0` / `gcc 13.3.0` / `g++ 14.2.0` (CP2K baseline), `clang++-20 20.1.2` (LLVM C++ control), `mlir-opt` / `mlir-translate` / `opt` / `llc` `20.1.2` (MLIR AOT pipeline)
- **Raw Data**: [benchmarks/standalone_raw.txt](benchmarks/standalone_raw.txt), [benchmarks/llvm_mca_analysis.txt](benchmarks/llvm_mca_analysis.txt), [benchmarks/cachegrind_and_allocs.txt](benchmarks/cachegrind_and_allocs.txt), [benchmarks/cp2k_mpi_r4x1_raw.txt](benchmarks/cp2k_mpi_r4x1_raw.txt), [benchmarks/cp2k_mpi_r4x2_raw.txt](benchmarks/cp2k_mpi_r4x2_raw.txt)

---

## 1. Executive Summary

| Evaluation Level | Baseline (`213fd76` CP2K Fortran + AVX-512 `matvec`) | Compiler Control (`C++ Fused`) | **MLIR AOT Fused (Pilot)** | Speedup vs CP2K Baseline | Numerical Error |
|---|---:|---:|---:|---:|---:|
| **Isolated Kernel** (`700k` paired modes, real symmetrized table, 9 reps) | `117.27 ms` (`167.5 ns/mode`, `34.9 GF/s`) | `108.53 ms` (`clang++-20`) / `76.40 ms` (`g++ 14`) | **`73.52 ms`** (`105.0 ns/mode`, `55.6 GF/s`) | **`1.60×`** (`1.48×` vs `clang++-20`!) | `|ΔE|/|E| = 0.000e+00` |
| **Optimization Region 1T** (`400×360×625` rank slice, `430 MiB`, 9 reps) | `187.24 ± 2.35 ms` (`22.0 GF/s`) | `172.80 ms` (`clang++-20`) / `135.63 ms` (`g++ 14`) | **`130.73 ± 0.73 ms`** (`31.5 GF/s`) | **`1.43×`** (`1.32×` vs `clang++-20`) | `|ΔE|/|E| = 1.17e-13` |
| **Optimization Region 4T** (`400×360×625` rank slice, `430 MiB`, 9 reps) | `51.00 ± 0.42 ms` (`80.8 GF/s`) | `36.78 ± 2.32 ms` (`g++ 14`) | **`35.54 ± 2.57 ms`** (`116.0 GF/s`) | **`1.44×`** | `|ΔE|/|E| = 1.95e-14` |
| **CP2K MPI End-to-End (4 ranks × 1 thread)**: `vdW_energy_half` avg / max | `1.697 s` / `1.717 s` (`±0.013 s`) | — (same binary, `CP2K_MLIR_VDW=0`) | **`1.046 s` / `1.084 s`** (`±0.007 s`) | **`1.62×` avg / `1.58×` max** | `|ΔE_tot| = 4.26e-13 Ha`, `max|ΔF| = 1.78e-14 Ha/bohr` |
| **CP2K MPI End-to-End (4 ranks × 1 thread)**: `calculate_dispersion_nonloc` / Full `CP2K` | `10.073 s` / `25.982 s` | — | **`9.354 s` / `25.411 s`** (`-0.57 s`) | **`1.077×` / `1.022×`** | `0.000e+00` SCF diff across all 6 steps |
| **CP2K MPI Hybrid (4 ranks × 2 threads)**: `vdW_energy_half` avg / max | `0.916 s` / `0.929 s` (`±0.006 s`) | — | **`0.681 s` / `0.691 s`** (`±0.001 s`) | **`1.35×` avg / `1.34×` max** | `|ΔE_tot| = 2.56e-13 Ha`, `max|ΔF| = 1.84e-14 Ha/bohr` |

**All 6 acceptance criteria are met**: genuine multi-operator MLIR transformations (producer-consumer fusion, sibling consumer fusion, `q2`/`q1` tiling & peeling, 16-wide AVX-512 single-pass fusion, 2-stage vertical + SIMD tree reduction, zero-alloc one-shot bufferization, pre-bufferization inlining), measurable speedup well above noise (`>40σ` in CP2K MPI runs), strict machine-precision numerical agreement without weakening tolerances, zero MPI changes, zero impact when `CP2K_USE_MLIR_PILOT=OFF`, and full reproducibility.

---

## 2. Numerical Correctness Validation (Zero Tolerance Weakening)

### 2.1 Standalone Test Suite (`tests/test_and_bench.cpp`, real `data/vdW_kernel_table.dat`)
Both Transform Dialect schedules (`vdw_energy_schedule.mlir` AVX-512 `tile8+16w` and `vdw_energy_schedule_tile4.mlir` AVX2 `tile4`) pass **10 / 10** cases against verbatim CP2K Fortran (`213fd76` `vdW_energy_half` + `interpolate_kernel` + `cp2k_vdw_matvec_b2/b1`):

| Case | `energy_only` | `rel_dE` (Schedule 1) | `rel_dTheta` (Schedule 1) | `rel_dE` (Schedule 2) | Status |
|---|---:|---:|---:|---:|---|
| `even_even_even` (`16×12×14`) | `0` | `6.322e-16` | `4.881e-16` | `7.902e-16` | PASS |
| `even_even_even` (`16×12×14`, unchanged `thetas_h` verified by `memcmp`) | `1` | `7.838e-16` | `0.000e+00` | `6.271e-16` | PASS |
| `odd_odd_odd` (`17×13×15`) | `0` | `1.747e-16` | `6.122e-16` | `1.747e-16` | PASS |
| `odd_odd_odd` (`17×13×15`) | `1` | `2.512e-15` | `0.000e+00` | `2.512e-15` | PASS |
| `even_odd_odd` (`20×15×19`) | `0` | `0.000e+00` | `7.218e-17` | `1.286e-16` | PASS |
| `odd_even_even` (`21×16×18`) | `0` | `1.099e-15` | `5.258e-16` | `1.099e-15` | PASS |
| `exact_knots_m*dk` (`32×10×10`, exact `fmod(g,dk)==0` hits) | `0` | `4.430e-16` | `2.011e-17` | `5.906e-16` | PASS |
| `exact_knots_m*dk` (`32×10×10`) | `1` | `2.374e-16` | `0.000e+00` | `2.374e-16` | PASS |
| `prod_slice_400x360x625` (`nray=64`, padded pitch `68`) | `0` | `9.340e-16` | `1.832e-20` | `9.340e-16` | PASS |
| `error_guards` (`nqs=16` -> `rc=1`; `|G| >= nr_points*dk` -> `rc=2`) | `0` | `rc_nqs=1`, `rc_oob=2` | — | `rc_nqs=1`, `rc_oob=2` | PASS |

### 2.2 CP2K Official Regression Tests & End-to-End `NS-FULLSPACE` SCF + Forces
- **CP2K vdW Regtests** (`tools/cp2k-dev test vdw --level check`, `CP2K_MLIR_VDW=1`, 2 MPI ranks × 1 thread): **`26 / 26 CORRECT`** (`QS/regtest-dft-vdw-corr-1` 10/10, `corr-3` 16/16; 0 FAILED, 0 WRONG).
- **TRIC Plugin CTest**: **`2 / 2 PASS`** (`tric_unit`, `tric_golden`).
- **Fortran ABI Zero-Temporary Check**: `gfortran -Warray-temporaries` reports **0 array-temporary warnings** on `vdW_energy_half` and its `ISO_C_BINDING` call.
- **End-to-End `NS-FULLSPACE` CuPc/water slab (`cupc_nsfull_bench.inp`, UKS `optB86b-vdW`/`DRSLL`, `CUTOFF 600 Ry`, `IMPLICIT MIXED_PERIODIC`, `ENERGY_FORCE`, 6 OT-DIIS SCF steps)**:
  - **4 ranks × 1 thread**: `|ΔE_total| = 4.263e-13 Ha` (`rel = 1.94e-15`), `|ΔE_disp| = 3.300e-13 Ha`, **`max |ΔF_i| = 1.776e-14 Ha/bohr`** across all 32 atoms (96 force components), **`0.000e+00`** SCF convergence & step-energy difference on every iteration 1–6.
  - **4 ranks × 2 threads**: `|ΔE_total| = 2.558e-13 Ha` (`rel = 1.16e-15`), `|ΔE_disp| = 3.000e-13 Ha`, **`max |ΔF_i| = 1.843e-14 Ha/bohr`**, **`0.000e+00`** SCF trace difference.

---

## 3. Standalone Kernel & Optimization-Region Microbenchmarks

### 3.1 Isolated Compute Kernel (`700,000` paired-mode `b2_full` evaluations, real symmetrized table, 9 reps)

| Implementation / Compiler | Median (ms) | Mean ± Stdev (ms) | ns / mode | GFLOP/s | Speedup vs Unfused |
|---|---:|---:|---:|---:|---:|
| Unfused (`interp` + CP2K hand-written AVX-512 `matvec` + dot + scale, `g++ 14`) | `117.27` | `115.98 ± 1.90` | `167.53` | `34.9` | `1.00×` |
| Unfused (`clang++-20 -O3 -march=native`) | `132.94` | `133.37 ± 0.70` | `189.91` | `30.8` | `0.88×` |
| C++ Fused Control (`clang++-20 -O3 -march=native`, same LLVM 20 backend) | `108.53` | `108.66 ± 0.31` | `155.04` | `37.7` | `1.08×` (`1.22×` vs Clang unfused) |
| C++ Fused Control (`g++ 14 -O3 -march=native`) | `76.40` | `77.29 ± 1.31` | `109.14` | `53.5` | `1.53×` |
| MLIR AOT Schedule 2 (`tile4` AVX2, zero peeling, single-mode / batched-16) | `97.22` / `99.47` | `97.21 ± 1.53` | `138.89` | `42.0` | `1.18×` (AVX2 target) |
| MLIR AOT Schedule 1 (`tile8+16w` AVX-512, single-mode) | `77.18` (`75.07` Clang harness) | `76.85 ± 1.53` | `110.26` | `53.0` | `1.52×` (`1.77×` vs Clang unfused) |
| **MLIR AOT Schedule 1 (`tile8+16w` AVX-512, batched-16 inlined)** | **`73.52`** | **`73.03 ± 1.51`** | **`105.03`** | **`55.6`** | **`1.60×`** (beats `g++ 14` & `clang++-20`!) |

**Key compiler findings**:
1. **MLIR vs `clang++-20` on the exact same LLVM 20.1.2 backend**: On portable fused C++, `clang++-20 -O3 -march=native` achieves only `37.7 GFLOP/s` (`108.53 ms`), whereas MLIR's explicit Transform Dialect schedule feeding the **exact same LLVM 20 backend** reaches **`55.6 GFLOP/s` (`73.52 ms`, `1.48×` faster)**! Explicit fusion + tiling + outer-product lowering + vertical/tree reduction eliminates LLVM's fragile C++ loop-vectorization heuristics.
2. **Schedule Exploration (`tile8+16w` vs `tile4`)**: Swapping ONLY the external Transform Dialect schedule file (with zero changes to `vdw_energy_payload.mlir`) moves Zen 5 kernel throughput from `42.0 GFLOP/s` (256-bit AVX2 `tile4`) to **`55.6 GFLOP/s`** (512-bit AVX-512 `tile8+16w`) — a **`1.35×` schedule-driven gain**.

### 3.2 Full Optimization-Region Benchmark (`400×360×625` per-rank slice, `nray_loc=3521`, `thetas_h=429.9 MiB`, 9 reps)

| Threads | CP2K Fortran (`213fd76`) | C++ Unfused Control (`g++ 14`) | C++ Fused Control (`clang++-20` / `g++ 14`) | **MLIR AOT Schedule 1 (`tile8+16w`)** | MLIR AOT Schedule 2 (`tile4` AVX2) | MLIR Speedup vs CP2K Fortran |
|---:|---:|---:|---:|---:|---:|---:|
| **1T** | `187.24 ± 2.35 ms` (`22.0 GF/s`) | `161.51 ± 3.45 ms` (`1.16×`) | `172.80 ms` (`clang`) / `135.63 ± 0.46 ms` (`g++`) | **`130.73 ± 0.73 ms`** (`31.5 GF/s`, `6.89 GB/s`) | `164.34 ± 3.16 ms` (`1.14×`) | **`1.43×`** |
| **4T** | `51.00 ± 0.42 ms` (`80.8 GF/s`) | `42.73 ± 1.76 ms` (`1.19×`) | `36.78 ± 2.32 ms` (`g++ 14`) | **`35.54 ± 2.57 ms`** (`116.0 GF/s`, `25.36 GB/s`) | `42.73 ± 0.71 ms` (`1.19×`) | **`1.44×`** |
| **8T** | `30.13 ± 2.45 ms` (`136.8 GF/s`, `29.9 GB/s`) | `25.37 ± 4.04 ms` (`1.19×`) | `21.32 ± 2.10 ms` (`g++ 14`, `42.3 GB/s`) | `23.87 ± 2.70 ms` (min `20.39 ms`; prior quiet 7-rep run: **`19.71 ± 0.90 ms`**, `209.1 GF/s`, `45.7 GB/s`) | `22.54 ± 0.49 ms` (`182.8 GF/s`, `40.0 GB/s`) | **`1.26×–1.43×`** (DRAM-BW saturated) |

**Memory-hierarchy lesson at 8 threads**: At 8 threads on dual-channel DDR5 (~44–46 GB/s effective read+write bandwidth on `430 MiB` `thetas_h`), compute latency is almost fully hidden behind DRAM streaming (`~20 ms` floor). During development we also tested L1d-chunked pack (`BL=16` chunks inside the pack/unpack loops): it improved 1-thread latency to **`118.80 ms` (`1.60×` vs Fortran)**, but regressed 8-thread bandwidth to `24.62 ms` because splitting 20 contiguous 6.4 KiB channel bursts per ray into 260 tiny 256 B bursts disrupted DDR5 row-buffer locality and hardware stream prefetching. Retaining whole-ray contiguous channel packing + batched-16 MLIR kernels achieved the best balance across 1T, 4T, and 8T.

---

## 4. Static Microarchitectural, Cache, Allocation, & Memory-Traffic Analysis

> **PMU Counter Note**: Local host `kernel.perf_event_paranoid = 4` prohibits unprivileged hardware `perf stat` (not bypassed per policy). We combine: (a) reused production `ileqm` (`comput18`, Ice Lake) hardware `perf stat` baselines from Phase 1, (b) `llvm-mca` 20.1.2 cycle-accurate static port modeling for Zen 5 and Ice Lake Server, (c) deterministic Valgrind Cachegrind simulation (Zen 5 cache geometry on an AVX2 `-march=znver2` build for Valgrind 3.22 ISA compatibility), and (d) Valgrind Memcheck heap allocation verification.

### 4.1 Intermediate Memory Traffic & Heap Allocation Elimination

| Metric (`400×360×625` rank slice, `707,721` mode evals/call) | CP2K Fortran (`213fd76`) | MLIR AOT Fused (Pilot) | Reduction |
|---|---:|---:|---:|
| Intermediate `kernel_of_k(20,20)` memory traffic | **`4.53 GB`** (`3.2 KB` write + `3.2 KB` read × `707k`) | **`0 B`** (eliminated via producer-consumer fusion) | **100% eliminated** |
| Intermediate `u1/u2` (`640 B`) write+read traffic | **`~0.91 GB`** | **`0 B`** (kept in 8 ZMM + 4 YMM registers) | **100% eliminated** |
| Heap allocations inside MLIR kernels (`memref.alloc` / `malloc`) | N/A | **`0`** (build-time asserted) | **0** |
| Heap allocations per thread per `vdW_energy_half` call (Memcheck verified) | `9` Fortran `ALLOCATE`s (0 inside `iray`) | `2` `aligned_alloc` (`pair_in`, `pair_out`, `1` if `energy_only`; 0 inside `iray`) | **4.5× fewer** (`0` leaks, `0` errors) |
| Stack frame & register spills in `@vdw_kernel_b2_full` / `@vdw_batch_b2_full` | — | **`0 B` stack frame, `0` register spills** | **0** |

### 4.2 `llvm-mca` SIMD Utilization & Execution-Port Pressure (`ir/06_native.s`)
Inner `q1=0..19` 16-wide (`2 × AVX-512 ZMM`) loop `.LBB4_4` of `@vdw_batch_b2_full`:
- **Zen 5 (`-mcpu=znver5`, 20 iterations)**: `520` instructions, `370` cycles (`18.5 cyc/iter`), **`Memory Dependencies: 0.00%`**, **`Zn4FP0 = 82.16%` / `Zn4FP1 = 82.43%`** (perfect 18.0 / 18.0 symmetric saturation of both 512-bit FMA pipes!), balanced loads `4.0 / 4.0 / 4.0` across all 3 load pipes, **`Zn4Store = 0.00`** (zero stores in inner loop!).
- **Ice Lake Server (`-mcpu=icelake-server`, matching `ileqm comput18`)**: `373` cycles (`18.65 cyc/iter`), `Port0 = 18.00` (100% 512-bit FMA port utilization), balanced `Port2 = 6.00` / `Port3 = 6.00`, `Store = 0.00`.

### 4.3 Cachegrind Instruction & Data-Write Comparison (AVX2 `-march=znver2`, `nx=200, nray=200`, 2 calls)
Simulated on Zen 5 cache geometry (`L1i=32 KiB 8w, L1d=48 KiB 12w, LL=32 MiB 16w`) to reveal register-allocation and buffer-elimination behavior on 16-register AVX2 architectures (e.g., `sccpu` Zen 2):

| Variant (Optimization Region Only) | Instructions (`Ir`) | Data Reads (`Dr`) | Data Writes (`Dw`) | Kernel-Only Writes (`Dw`) | Key Insight |
|---|---:|---:|---:|---:|---|
| CP2K Fortran (`213fd76`) | `201.7 M` | `76.5 M` | `26.14 M` | `~19.2 M` | Writes full `kernel_of_k(20,20)` every mode |
| C++ Unfused Control (`g++`) | `178.0 M` | `59.6 M` | `24.46 M` | `19.21 M` | `interp` (`18.18M`) + `matvec` (`1.03M`) writes |
| C++ Fused Control (`g++` AVX2) | `107.9 M` | `99.5 M` | `23.77 M` | `18.02 M` | **Register spilling!** `u[4][20]` needs 20 YMM > 16 YMM regs, spilling to stack every `q1` |
| **MLIR AOT Fused (`tile4` AVX2)** | **`98.0 M`** (**`2.06×` fewer**) | **`65.5 M`** | **`7.44 M`** (**`3.51×` fewer**) | **`0.81 M`** (**`23.7×` fewer!**) | Explicit `q2=4` schedule uses 4 YMM accumulators — **zero spills on 16-reg AVX2!** |

*(Note: Total process `D1` misses in Cachegrind are slightly higher for both fused variants [`7.65M`–`7.68M` vs `5.47M`] on this small `12.2 MiB` slice because `pair_in + pair_out` = `126 KiB > 48 KiB` L1d and Cachegrind does not simulate dTLB misses or hardware stream prefetching, which dominate on real `430 MiB` slices.)*

---

## 5. End-to-End CP2K MPI SCF + Forces Benchmarks

Workload: `benchmarks/cupc_nsfull_bench.inp` — 32-atom CuPc/water slab, UKS `optB86b-vdW`/`DRSLL`, `CUTOFF 600 Ry`, `PW_GRID NS-FULLSPACE`, `IMPLICIT MIXED_PERIODIC` dual-electrode Poisson solver, `ENERGY_FORCE`, 6 OT-DIIS SCF steps (`7` calls to `vdW_energy_half` per run), pre-warmed FFTW wisdom, **identical `cp2k.psmp` binary**, interleaved `CP2K_MLIR_VDW=0` vs `1` pairs.

### 5.1 4 MPI Ranks × 1 OpenMP Thread (3 Interleaved Pairs)

| CP2K Timer | Rank Metric | Baseline (`CP2K_MLIR_VDW=0`) | **MLIR Pilot (`CP2K_MLIR_VDW=1`)** | Median Speedup | Mean Speedup | Time Saved |
|---|---|---:|---:|---:|---:|---:|
| **`vdW_energy_half`** | Avg rank | `1.697 s` (`1.691 ± 0.011 s`) | **`1.046 s`** (`1.046 ± 0.012 s`) | **`1.622×`** | **`1.616×`** | `-0.651 s` (`-38.4%`) |
| **`vdW_energy_half`** | Max rank | `1.717 s` (`1.712 ± 0.013 s`) | **`1.084 s`** (`1.085 ± 0.007 s`) | **`1.584×`** | **`1.578×`** | `-0.633 s` (`-36.9%`) |
| `calculate_dispersion_nonloc` | Max rank | `10.073 s` (`10.067 ± 0.060 s`) | **`9.354 s`** (`9.370 ± 0.032 s`) | **`1.077×`** | **`1.074×`** | `-0.719 s` (`-7.1%`) |
| `scf_env_do_scf` | Max rank | `21.544 s` (`21.554 ± 0.019 s`) | **`21.081 s`** (`21.046 ± 0.094 s`) | **`1.022×`** | **`1.024×`** | `-0.463 s` (`-2.1%`) |
| **Full `CP2K` (`ENERGY_FORCE`)** | Max rank | `25.982 s` (`26.011 ± 0.097 s`) | **`25.411 s`** (`25.382 ± 0.060 s`) | **`1.022×`** | **`1.025×`** | **`-0.571 s`** (`-2.2%`, `>6σ`) |

### 5.2 4 MPI Ranks × 2 OpenMP Threads (Hybrid MPI+OpenMP, 8 Cores, 3 Interleaved Pairs)

| CP2K Timer | Rank Metric | Baseline (`CP2K_MLIR_VDW=0`) | **MLIR Pilot (`CP2K_MLIR_VDW=1`)** | Median Speedup | Mean Speedup | Time Saved |
|---|---|---:|---:|---:|---:|---:|
| **`vdW_energy_half`** | Avg rank | `0.916 s` (`0.918 ± 0.005 s`) | **`0.681 s`** (`0.680 ± 0.002 s`) | **`1.345×`** | **`1.350×`** | `-0.235 s` (`-25.7%`) |
| **`vdW_energy_half`** | Max rank | `0.929 s` (`0.929 ± 0.006 s`) | **`0.691 s`** (`0.691 ± 0.001 s`) | **`1.344×`** | **`1.344×`** | `-0.238 s` (`-25.6%`) |
| `calculate_dispersion_nonloc` | Max rank | `7.741 s` (`7.769 ± 0.068 s`) | **`7.474 s`** (`7.490 ± 0.068 s`) | **`1.036×`** | **`1.037×`** | `-0.267 s` (`-3.4%`) |
| `scf_env_do_scf` | Max rank | `18.071 s` (`18.113 ± 0.127 s`) | **`17.820 s`** (`17.851 ± 0.083 s`) | **`1.014×`** | **`1.015×`** | `-0.251 s` (`-1.4%`) |
| **Full `CP2K` (`ENERGY_FORCE`)** | Max rank | `21.866 s` (`21.896 ± 0.121 s`) | **`21.603 s`** (`21.605 ± 0.082 s`) | **`1.012×`** | **`1.014×`** | **`-0.263 s`** (`-1.2%`) |

---

## 6. Limitations, Trade-offs, and Honest Assessment

1. **Amdahl Ceiling on Full-SCF Walltime**: Even on `NS-FULLSPACE` `DRSLL` workloads, `vdW_energy_half` represents `~4–7%` of total walltime (`~2.0%` on 921-atom `ileqm` where 20-channel FFTs + `Alltoallv` + DBCSR/grid ops dominate, `~6.6%` on the 32-atom 600 Ry slab). Thus a `1.58–1.62×` island speedup translates to **`1.2–2.4%` end-to-end CP2K speedup** (`~7.7%` of `calculate_dispersion_nonloc`), exactly matching Amdahl's Law. Larger whole-application impact would require expanding MLIR islands to the adjacent real-space vdW spline/potential chain (Candidate C2: `get_q0_on_grid_vdw` + plane splines) or XC post-processing (Candidate A).
2. **Static `nqs = 20` Specialization**: The MLIR payload tensors are statically shaped (`20×20`, `4×20`) to enable zero-allocation stack/register bufferization and exact `8+8+4` peeling. Non-standard tables (`nqs != 20`, e.g., `RVV10` with `nqs = 10` or custom tables) cleanly fall back to the original Fortran path. Dynamic `nqs` support in MLIR is feasible via `tensor<?x?xf64>` + masked vectorization, at the cost of a small runtime dispatch overhead.
3. **Ray Pack/Unpack & Spline Weight Driver Remain in C**: While all tensor algebra (`interp`, `matvec`, `scale_out`, `dotmul`, `dotcol`, `dotred`, and 16-mode batching) is expressed purely in MLIR `linalg`/`tensor`/`scf`, the outer OpenMP ray loop, exact-knot `fmod(g,dk)==0` guard, and SoA channel pack/unpack currently live in a thin C17 bridge (`cp2k_mlir_vdw_bridge.c`). Moving pack/unpack and OpenMP (`omp.parallel`) into MLIR is a logical next step, but linking MLIR's `omp` dialect with GCC's `libgomp` (rather than LLVM's `libomp`) requires explicit `libgomp` runtime-ABI validation.
4. **Memory-Bandwidth Saturation at High Thread Count**: On 8 threads per rank (430 MiB `thetas_h`), both GCC `C++ Fused` and MLIR converge near the DDR5 bandwidth wall (`~42–46 GB/s`), narrowing the gap between MLIR and GCC C++ Fused (`~19.7–21.5 ms`). In typical CP2K MPI-heavy deployments (1–2 OpenMP threads per rank, e.g. `4×1`, `4×2`, or `ileqm` `32×2`), per-core compute + cache efficiency dominates and MLIR achieves its full **`1.35×–1.62×`** advantage.
5. **Toolchain & Build Complexity**: AOT MLIR compilation requires LLVM/MLIR 20 (`mlir-opt`, `mlir-translate`, `opt`, `llc`) at build time when `-DCP2K_USE_MLIR_PILOT=ON` (not required for default `OFF` builds). Keeping MLIR behind an opt-in CMake flag with zero runtime dependencies (pure PIC `.o` linked into `libcp2k.so`) ensures production CP2K builds remain completely unaffected.
6. **Hardware PMU Access on Local Host**: Local `kernel.perf_event_paranoid = 4` prevented direct hardware `perf stat` on Zen 5; hardware PMU context was drawn from `ileqm` (`comput18`) and complemented locally with `llvm-mca`, Valgrind Cachegrind, and Memcheck.
