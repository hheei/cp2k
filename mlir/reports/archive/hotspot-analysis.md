# CP2K MLIR Pilot — Phase 1: Hotspot Discovery and Candidate Ranking

- **Repository / Commit**: `hheei/cp2k` fork, branch `2026.2.1-mlir-pilot`, baseline commit `213fd76` (CP2K 2026.2.1)
- **Profiling Sources Reused & Verified**:
  - **Production 921-atom CuPc/ice slab (UKS, `optB86b-vdW`/`DRSLL`, `CUTOFF 600 Ry`, `PW_GRID NS-FULLSPACE`, `400×360×625` = 90M grid points, `IMPLICIT MIXED_PERIODIC`, OT-DIIS + `FULL_SINGLE_INVERSE`)** profiled on `ileqm` (`comput18`, 32 MPI ranks × 1 OMP thread, Intel Xeon Gold 6326 Ice Lake, AVX-512; `/tmp/ileqm-perf/`):
    - `cp2k_timers.txt` (9 KS builds = 8 SCF + 1 force step, `160.98 s` walltime)
    - `perf_stat_rank1.txt` (`446.94B cycles:u`, `604.43B insns`, IPC `1.35`, `17.45B L1d misses (9.56%)`, `895.9M LLC misses (66.26%)`, `151.5M dTLB load misses`)
    - `perf_report_flat.txt` & `perf_report_dso.txt` (`57.30% libcp2k.so`, `18.29% libmkl_avx512.so`, `9.93% libmpi.so`, `4.03% libimf.so`, `3.88% LIBXSMM JIT`, `1.51% libxc.so`)
    - Dimension 1–4 hardware `perf annotate` reports (`neon_dim1_report.md`..`neon_dim3_report.md`, `phaseB_wfi_timers.txt`)
  - **Cross-architecture reference (`sccpu`)**: 32 MPI ranks on AMD EPYC 7542 (Zen 2, AVX2), 19 KS builds (`388.79 s` single-frame; 15-frame `GEO_OPT` `1,812–2,461 s`).
  - **Local Zen 5 compiler diagnostics (`Ryzen 9 9950X`, GCC 13.3/14.2 `-O3 -march=native -fopt-info-vec-optimized -fopt-info-vec-missed`)** and local Zen 5 CP2K `TIMING` (`GLOBAL%TIMINGS%THRESHOLD 0.0`, see `compiler-baseline.md`).
- **Context on Concurrent Manual Tuning**: Sibling branch work (`CP2K Hot Paths and Assembly Tuning`, Phase 5) is actively targeting manual C/SIMD fixes in `grid_cpu_collint.h` (Hirshfeld `INT_MIN-1` UB & `ortho_cxy`), `qs_wf_history_methods.F`/`arnoldi_vector.F`, and `xc.F`/`xc_util.F`. This report evaluates candidate MLIR optimization islands independently on cross-operator compiler suitability, explicitly avoiding redundant overlap with opaque external libraries (FFTW3/MKL, DBCSR/LIBXSMM, ScaLAPACK, LibXC) and MPI communication boundaries.

---

## 1. Workload Runtime & Hardware Counter Overview (`213fd76`)

### 1.1 CP2K TIMING Summary (`ileqm`, 32 ranks × 1 thread, 9 KS builds)

| Subroutine | Calls | SELF Avg (s) | SELF Max (s) | TOTAL Avg (s) | TOTAL Max (s) | Rank Imbalance (Max/Avg) | Category |
|---|---:|---:|---:|---:|---:|---:|---|
| `CP2K` | 1 | 0.165 | 0.284 | 160.966 | 160.980 | 1.00× | Total |
| `qs_ks_build_kohn_sham_matrix` | 9 | 0.002 | 0.004 | 89.221 | 89.271 | 1.00× | KS build |
| `calculate_dispersion_nonloc` | 9 | 6.025 | 6.451 | 35.804 | 35.883 | 1.00× | Non-local vdW (22.3%) |
| `grid_integrate_task_list` | 18 | 16.170 | 16.563 | 16.170 | 16.563 | 1.02× | GPW Grid (10.3%) |
| `grid_collocate_task_list` | 18 | 14.745 | 15.080 | 14.745 | 15.080 | 1.02× | GPW Grid (9.4%) |
| `hirshfeld_integration` | 2 | 14.140 | 15.490 | 15.813 | 15.814 | 1.10× self | Post-SCF (upstream UB bug) |
| `dbcsr_multiply_generic` | 317 | 0.022 | 0.027 | 20.607 | 20.734 | 1.01× | DBCSR + LIBXSMM/MKL |
| `fft3d_ps` | 293 | 10.815 | 11.560 | 18.668 | 19.467 | 1.04× | Distributed 3D FFT |
| `xc_vxc_pw_create` | 9 | 0.757 | 0.837 | 18.448 | 18.455 | 1.00× | GPW XC (11.5%, ~10s FFT) |
| `vdw_r2c_bw_1ch` | 180 | 9.996 | 10.331 | 11.974 | 11.987 | 1.00× | vdW C2R + spline accum |
| `vdw_r2c_fw_1ch` | 180 | 8.085 | 8.247 | 9.896 | 9.909 | 1.00× | vdW R2C + spline theta |
| `ot_mini` | 8 | 0.000 | 0.000 | 8.024 | 8.071 | 1.01× | OT minimizer (DBCSR) |
| `libxc_lsd_eval` | 18 | 5.051 | 5.893 | 5.051 | 5.893 | 1.17× | External LibXC |
| **`vdW_energy_half`** | **9** | **4.836** | **5.273** | **4.836** | **5.273** | **1.09×** | **vdW G-space kernel island** |
| `apply_preconditioner_dbcsr` | 18 | 0.000 | 0.000 | 3.831 | 3.963 | 1.03× | OT preconditioner (DBCSR) |
| `ot_diis_step` | 8 | 0.001 | 0.001 | 3.753 | 3.753 | 1.00× | OT-DIIS (DBCSR + DGESV) |

### 1.2 Hardware Counter Signature (`perf_stat_rank1.txt`, rank 1)

- **IPC = 1.35** (`604.4B insns / 446.9B cycles`), confirming severe memory/TLB stall sensitivity alongside scalar math stalls.
- **LLC load miss rate = 66.26%** (`895.9M / 1.352B`), **L1d load miss rate = 9.56%** (`17.45B / 182.6B`), **dTLB load misses = 151.5M**.
- **Memory & temporary-array pressure**: `19.97 s` kernel/sys time (`12.2%` of walltime) reflects repeated `ALLOCATE/DEALLOCATE` (`mmap`/`munmap` minor page faults) and large transient grid buffers (`22.5 MB` real / `45 MB` complex per rank on `400×360×625`).

---

## 2. Detailed Evaluation of Candidate Optimization Regions

Four concrete candidate regions spanning all required categories (A: GPW real-space, B: OT-DIIS/Preconditioner, C: high-frequency local operator chains) were audited against source code, `perf` profiles, and `gfortran -fopt-info-vec` compiler diagnostics.

---

### Candidate A: GPW Real-Space XC Post-Processing Chain (`xc_rho_set_update` + `divide_by_norm_drho` + `xc_mul_deriv` + `xc_pack_r2c_pair`)

- **Source files and functions**:
  - `src/xc/xc_rho_set_types.F`: `xc_rho_set_update` (lines 604–1028; `norm_drhoa`/`norm_drhob` loops at lines 938–969)
  - `src/xc/xc.F`: `xc_vxc_pw_create` (lines 490–953; `drho_tot` add at lines 580–590, `xc_mul_deriv` at lines 651–654 & 723–725), `divide_by_norm_drho` (lines 3787–3880)
  - `src/xc/xc_util.F`: `xc_pack_r2c_pair` (lines 149–171), `xc_ig_mul_ortho` (lines 218–251)
- **Call count & runtime contribution**:
  - 9 calls per 9-KS-step frame (`18.45 s` total `xc_vxc_pw_create`, of which `~10.0 s` is 8 C2C 3D FFTs and `5.89 s` is external `libxc_lsd_eval`).
  - Addressable local pointwise sub-chain (`xc_rho_set_update` norms `0.20 s` + `xc_add_r1d` `0.13 s` + `divide_by_norm_drho` `0.21 s` + `xc_mul_deriv` `0.26 s` + `xc_pack_r2c_pair` `~0.15 s`): **`~0.95 s` (`0.6%` walltime on `ileqm`, `~2.5 s` on `sccpu`)**.
- **Input/output data structures & layout**:
  - 3D contiguous Fortran `REAL(dp)` PW real-space slabs `bounds_local(1:2, 1:3)` (`2.8125M` points = `22.5 MB` per field on `400×360×625`).
  - Owned by `pw_pool` (`rho_set`, `deriv_set`, `vxc_rho`).
- **Read/write dependencies & MPI boundaries**:
  - Local pointwise sweeps have zero MPI inside each sweep, **but** the full XC chain is split across two major opaque barriers: (1) distributed 3D FFTs (`xc_pw_gradient_spin_paired` before, `xc_pw_divergence_spin_paired` after) and (2) external C library `libxc_lsd_eval` in the middle between `xc_rho_set_update` and `divide_by_norm_drho`.
- **Potential fusion & buffer elimination**:
  - Fusing `divide_by_norm_drho` → `xc_mul_deriv` (6 passes = `405 MB` DRAM traffic) → `xc_pack_r2c_pair` eliminates the `22.5 MB` `ifx` `WORKSHARE` stack temporary (`xc.F:3840`) and eliminates 6 in-place read-modify-write passes over `drhoa/b(1..3)`.
  - However, every fused op is strictly 1D elementwise streaming (`arith.divf`/`mulf`/pack) with arithmetic intensity `< 0.15 FLOP/B` — no contraction/tiling hierarchy beyond bandwidth streaming.
- **Existing library dependencies**: `libxc.so.15` (opaque C functional evaluator), `FFTW3`/MKL (distributed 3D FFT).
- **Estimated difficulty & suitability**: **Low difficulty**, **Medium-Low MLIR showcase value** (small runtime fraction `~0.6%`, pure bandwidth-bound elementwise chain, split by opaque `libxc`, and partially overlapped by sibling Phase 5 `D3-4a/b`).

---

### Candidate B: OT-DIIS / Preconditioner (`ot_diis_step`, `apply_preconditioner_dbcsr`, `apply_full_all`)

- **Source files and functions**:
  - `src/qs_ot_minimizer.F`: `ot_mini` (lines 62–161), `ot_diis_step` (lines 954–1269)
  - `src/preconditioner_apply.F`: `apply_preconditioner_dbcsr` / `apply_single` (lines 93–177), `apply_full_all` (lines 216–260)
  - `src/qs_ot.F`: `qs_ot_get_derivative` / `qs_ot_get_orbitals_ref` (lines 514–601)
- **Call count & runtime contribution**:
  - `ot_mini`: 8 calls, `8.07 s` total (`5.0%` walltime on `ileqm`).
  - `apply_preconditioner_dbcsr` (`apply_single`): 18 calls, `3.96 s` (`2.5%`).
  - `ot_diis_step`: 8 calls, `3.75 s` total, **`0.001 s` self time**.
- **Input/output data structures & layout**:
  - Almost all large operands (`matrix_x`, `matrix_gx`, `matrix_h_x(1:m)`, `matrix_h_e(1:m)`, `preconditioner_env%dbcsr_matrix`) are **distributed block-sparse `dbcsr_type` matrices** (2D MPI process grid, CSR-like block index + variable atomic block sizes).
  - Dense `cp_fm_type` (`apply_full_all`, 2D block-cyclic ScaLAPACK distribution) is used only when `FULL_ALL` is selected (not active in `FULL_SINGLE_INVERSE` production runs).
- **Read/write dependencies & MPI boundaries**:
  - **Heavily MPI-coupled**: Every `dbcsr_dot` (lines 1094–1125, 1204–1217) invokes an MPI global reduction (`mp_sum`); every `dbcsr_multiply` (`apply_single`, `qs_ot_get_derivative`) executes Cannon's 2D MPI communication (`multiply_cannon_metrocomm3`) + LIBXSMM JIT small-block GEMMs.
  - The DIIS linear solve (`DGESV` on `(diis_bound+1)×(diis_bound+1)`, `m ≤ 7`, line 1145) is an 8×8 dense solve taking microseconds.
  - The local linear combination `matrix_x = sum_i c_diis(i) * (h_e(i) + h_x(i))` (lines 1156–1166) iterates over block-sparse DBCSR structures via `dbcsr_add`, which manages dynamic block insertion/sparsity structure inside DBCSR.
- **Potential fusion & buffer elimination**:
  - Fusing the `2 × diis_bound` `dbcsr_add` sweeps or batching multiple `dbcsr_dot` reductions requires invasive changes inside DBCSR's sparse block data structures or MPI reduction grouping — explicitly violating the pilot's non-goals (*"Avoid rewriting existing DBCSR, LIBXSMM, BLAS or FFT implementations"*, *"Avoid MPI operations inside the initial pilot"*).
  - In `apply_full_all` (lines 244–250), the only local loop between two ScaLAPACK `parallel_gemm` calls is a single diagonal scaling loop (`local_data(i,j) *= 1/max(gap, eval_i - eval_j)`), with zero cross-operator fusion opportunity without touching ScaLAPACK.
- **Existing library dependencies**: DBCSR, LIBXSMM, ScaLAPACK/OpenBLAS, MPI.
- **Estimated difficulty & suitability**: **High difficulty / Poor MLIR pilot fit** (virtually 100% of runtime is inside opaque distributed DBCSR/LIBXSMM/ScaLAPACK/MPI calls; `ot_diis_step` self time is `0.001 s`).

---

### Candidate C1 (SELECTED): Non-Local vdW-DF G-Space Kernel Island (`vdW_energy_half` + `interpolate_kernel` + `cp2k_vdw_matvec_b2/b1` + Energy Reduction + Scaled Writeback)

- **Source files and functions**:
  - `src/qs_dispersion_nonloc.F`:
    - `vdW_energy_half` (lines 1640–1790) — caller at `calculate_dispersion_nonloc` line 512
    - `interpolate_kernel` (lines 2870–2926)
  - `src/qs_dispersion_nonloc_kernels.c`:
    - `cp2k_vdw_matvec_b2`, `cp2k_vdw_matvec_b1` (lines 41–363 — 258 lines of hand-written AVX-512/AVX2/scalar intrinsics for a *single* isolated operator)
- **Call count & runtime contribution**:
  - **9 calls/frame** (every KS build; 268 calls in a 40-step TRIC relaxation).
  - **`ileqm` (32 ranks, `400×360×625`)**: **`4.836 s` avg / `5.273 s` max** (`3.47%` of all user CPU cycles in `perf_report_flat.txt`, 100% self time, 0% MPI):
    - `interpolate_kernel`: `2.35%` (`3.27 s`) — 100% scalar on `ifx`, 128-bit SSE2 + alias-versioned on `gfortran -O3 -march=native`
    - `vdw_energy_half` Fortran gather/dot/scatter: `0.83%` (`1.16 s`) — `54.9%` in 40-stream multi-MB gather, `~25%` in serial `vaddsd` dot-product chain, `8.5%` in 40-stream scatter
    - `cp2k_vdw_matvec_b2/b1` (hand-written AVX-512 C kernel): only `0.27%` (`0.38 s`) — proving that hand-optimizing one operator in isolation left **92% of the region's runtime** trapped in unfused neighbors and intermediate memory traffic!
  - **`sccpu` (32 ranks Zen 2, 19 KS builds)**: `~13–15 s` (amplified by 512 KB L2 & 64-entry L1 dTLB thrashing from 40 simultaneous multi-MB streams).
- **Compiler vectorization report evidence (`gfortran 13.3 -O3 -march=native -fopt-info-vec-missed`)**:
  - `qs_dispersion_nonloc.F:2902,2918`: `missed: not vectorized: inner-loop count not invariant` (triangular `q2_i = 1..q1_i`).
  - `qs_dispersion_nonloc.F:2919`: `optimized: loop vectorized using 16 byte vectors` + `loop versioned for vectorization because of possible aliasing` (capped at 128-bit SSE2 on a 512-bit AVX-512 CPU!).
  - `qs_dispersion_nonloc.F:1743`: `missed: statement clobbers memory: cp2k_vdw_matvec_b2(...)` (opaque C ABI boundary blocks all cross-operator fusion!).
  - `qs_dispersion_nonloc.F:1725,1774`: `missed: not vectorized: no vectype for stmt` on strided complex writeback into `thetas_h`.
- **Input/output data structures & layout**:
  - `thetas_h(nx, nray_alloc, nqs)` (`COMPLEX(C_DOUBLE_COMPLEX)`, contiguous): channel stride is `nx * nray_alloc * 16 B ≈ 6–22 MB/channel` (`451 MB/rank` on `400×360×625`).
  - `dispersion_env%kernel(nqs, nqs, 0:nr_points)` and `dispersion_env%d2phi_dk2(nqs, nqs, 0:nr_points)` (`REAL(dp)`, contiguous, symmetric in `(q1, q2)`, `nqs = 20`, `nr_points = 1024`, `3.28 MB` each).
  - Outputs: scalar `vdW_xc_energy` (rank-local sum before external `para_env%sum`) and in-place updated `thetas_h` (when `.NOT. energy_only`).
- **Read/write dependencies & MPI boundaries**:
  - **100% rank-local, zero MPI inside `vdW_energy_half`**: `para_env%sum(Ec_nl)` executes strictly *after* return at line 513; forward/backward R2C FFTs and `MPI_Alltoallv` execute strictly *before* (lines 504–508) and *after* (lines 536–541).
  - Rays `iray = 1..nray_loc` are embarrassingly parallel (OpenMP `REDUCTION(+:e_acc)`). Within each ray, mode `l = 0`, paired modes `(+l, -l)` for `l = 1..(nx-1)/2`, and even-`nx` Nyquist mode `l = nx/2` touch strictly disjoint `ix` slices!
- **Potential fusion, layout, and buffer elimination**:
  1. **Producer-consumer fusion**: Fuse 4-term cubic spline `interpolate_kernel` (`tensor<20x20xf64>`) directly into `U = T @ K` (`tensor<4x20xf64>`) and into energy dot reduction (`E += w * sum(U * T)`) and scaled writeback (`Y = inv_N * U`).
  2. **Intermediate array elimination**: Completely eliminates `kernel_of_k(20, 20)` (`3,200 B × ~1.4M calls/frame = 4.5 GB` intermediate traffic per KS build!) and `u1_re/im, u2_re/im` (`640 B × ~1.4M = 0.9 GB`).
  3. **Memory layout optimization**: Ray-local channel-by-channel pack/unpack (`thetas_h(nx, iray, iq)` ↔ L2-hot `ray_t(2, nqs, nx)`, `~128 KB` per thread) reduces **40 concurrent multi-MB strided streams → 1 contiguous stream**, eliminating dTLB thrashing.
  4. **Tiling + SIMD vectorization + Reduction optimization**: Tiling `q2` by vector width (`8` for AVX-512, `4` for AVX2) keeps interpolated `K` slices and `U` accumulators purely in SIMD registers (`vector.fma`), replaces serial `vaddsd` dot reduction with SIMD `vector.fma` + `vector.reduction <add>`, and separates math semantics from schedule via MLIR Transform Dialect.
- **Existing library dependencies**: None inside the island (FFTW3 sits outside).
- **Estimated difficulty & suitability**: **Medium difficulty / Ideal MLIR pilot target**.

---

### Candidate C2: Non-Local vdW Real-Space `get_q0_on_grid_vdw` + `spline_intervals` + Plane Splines

- **Source files and functions**:
  - `src/qs_dispersion_nonloc.F`: `get_q0_on_grid_vdw` (lines 2210–2312), `spline_intervals` (lines 483–489), `vdw_r2c_fw_1ch` / `vdw_r2c_bw_1ch` (lines 1423–1627)
  - `src/qs_dispersion_nonloc_kernels.c`: `cp2k_vdw_spline_theta_plane`, `cp2k_vdw_accum_pot_plane` (lines 409–786)
- **Call count & runtime contribution**:
  - `get_q0_on_grid_vdw`: 9 calls, `~4.0–4.3 s` on `ileqm` (`0.74%` self + `~2.2%` scalar `libimf` `pow/log/exp/sqrt`).
  - `cp2k_vdw_spline_theta_plane` + `cp2k_vdw_accum_pot_plane`: 180 calls each, `4.79 s` (`3.44%`), already hand-vectorized with AVX-512 intrinsics.
- **Data structures, dependencies, & MLIR suitability**:
  - `get_q0_on_grid_vdw` + `spline_intervals` is rank-local and has zero MPI inside, but its bottleneck is overwhelmingly **transcendental scalar math library calls** (`cbrt`, `log`, `exp`, `pow`) and branchy vacuum skipping (`rho < epsr`), NOT linear-algebra / producer-consumer tensor fusion. Standard LLVM/MLIR lowering of `math.log`/`math.exp`/`math.cbrt` without a vector math library (SVML/SLEEF/libmvec ABI integration) still scalarizes transcendental calls.
  - Furthermore, `vdw_r2c_fw_1ch` / `bw_1ch` wrap 2D FFTW3 + `MPI_Alltoallv` around each channel, preventing cross-channel fusion without altering the FFT/MPI communication schedule, and sibling Phase 5 (`P5-4`, `P5-5`) is already optimizing these exact routines in C.
- **Estimated difficulty & suitability**: **Medium difficulty / Lower MLIR showcase value** (dominated by libm transcendentals rather than cross-operator `linalg` fusion/tiling/bufferization).

---

## 3. Candidate Ranking Matrix

Scoring scale: `1` (poor) to `5` (excellent).

| Criterion (Weight) | Cand. A: XC Post-Proc Chain | Cand. B: OT-DIIS / Precond | **Cand. C1: `vdW_energy_half` Island** | Cand. C2: vdW `get_q0` + Spline |
|---|---:|---:|---:|---:|
| Measured runtime impact (20%) | 2 (`~0.6%`) | 4 (`5.0%`, inside DBCSR) | **4** (`3.5%` `ileqm`, `~4%` `sccpu`) | 4 (`~2.6%`) |
| Cross-operator fusion richness (25%) | 3 (elementwise only) | 1 (opaque DBCSR/BLAS) | **5** (4-stage spline→matmul→dot→scale) | 2 (libm dominated) |
| Buffer / layout / tiling opportunity (20%) | 3 (temp elimination) | 1 (sparse CSR) | **5** (`K`+`U` elim + 40→1 stream layout + `q2` tiling) | 3 (vacuum skip) |
| MPI & external-lib boundary cleanliness (15%) | 3 (split by LibXC/FFT) | 1 (MPI inside `dbcsr_dot`/Cannon) | **5** (100% rank-local, 0 MPI, 0 external libs) | 3 (FFTW/MPI between ch) |
| Suitability for MLIR `linalg`+`vector`+`bufferize` (15%) | 3 | 1 | **5** (static `20×20`, `4×20` dense tensors) | 2 (needs SVML/SLEEF) |
| Low conflict w/ active Phase 5 work (5%) | 2 (overlap w/ `D3-4`) | 3 (overlap w/ `D4-2`) | **5** (`D1-2` deferred; full compiler vs manual contrast) | 1 (overlap w/ `D1-3a/5`) |
| **Weighted Score (max 5.00)** | **2.75** | **1.70** | **4.80 (Rank #1)** | **2.75** |

---

## 4. Selection Decision

**Selected Optimization Island: Candidate C1 — `vdW_energy_half` (`src/qs_dispersion_nonloc.F:1640-1790`).**

Why this is the strongest pilot for CP2K:
1. It directly tests the pilot's central thesis: CP2K `213fd76` already hand-tuned a single operator (`cp2k_vdw_matvec_b2/b1`, 258 LOC of AVX-512/AVX2 intrinsics), yet **92% of the region's cycles** remained stuck in unfused Fortran producer (`interpolate_kernel`), consumers (dot-product reduction, `inv_N` writeback), and 40-stream memory gather/scatter.
2. Representing the entire multi-operator computation in MLIR (`linalg` + `scf` + `memref` + `arith` + `vector`) with an explicit Transform Dialect schedule exercises **every single target compiler transformation**: producer-consumer fusion, loop tiling, SIMD vectorization, memory layout optimization, one-shot bufferization with zero inner-loop allocations, intermediate array elimination, and reduction optimization.
3. It requires **zero changes** to MPI decomposition, FFTW3/MKL, DBCSR, LIBXSMM, or numerical algorithms, and preserves an exact Fortran fallback.
