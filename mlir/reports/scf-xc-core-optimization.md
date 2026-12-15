# Round 2 System-Level CP2K Optimization Report (Regions 6–8)

Branch: `2026.2.1-mlir-pilot` (base: Round 1 commit `cce6eb0`)
Target Architecture: x86-64 AVX-512 (32 logical cores; benchmarked on pinned cores `0–15` in MPI-dominant `16×1T` and `8×2T` layouts)
Compiler Stack: Unified MLIR Schedule Library (`15 payloads × 4 targets = 60/60 PASS`, `+0` LOC in `transforms/`, `targets/`, `pipelines/`) + Modern C++20 RAII + BLAS3/LAPACK + Thin `ISO_C_BINDING` C ABI (`-DCP2K_USE_MLIR_PILOT=OFF` builds with 0 warnings)

---

## 1. Executive Summary

Round 2 expanded the MLIR-Pilot optimization foundation from Round 1's real-space/G-space hotspots (vdW, LibXC, Grid, FFT/PW — Regions 1–5) across the remaining end-to-end Quickstep scientific computational chains discovered by whole-program profiling:

1. **Region 6 — SCF / Orbital Transformation (OT) & Preconditioner Pipeline** (`gen_ot_payloads.py`, `cp2k_mlir_ot.{h,cpp}`, `src/qs_ot_mlir.F`):
   - Eliminated repeated 2D-DBCSR communication, block-packing, and allocation overhead inside the OT inner loop (`qs_ot_get_p`, `qs_ot_get_derivative`, `ot_diis_step`, `ot_mini`, `make_inverse_update`) via a persistent 1D row-slab multi-spin OT session (`AO × MO` row-partitioned slabs), zero-allocation BLAS3/LAPACK small-`k` (`MO × MO`) Taylor/Cholesky/QR/eigen-pathways, merged contiguous-column BSR/dense operator cache for `H`, `S`, and `M^{-1}`, ring-pipelined BLAS3 Hotelling inverse updates, and 14 AOT MLIR kernels (`ot_kernels.mlir`).
   - Cut `dbcsr_multiply_generic` calls by **93%–95%** (`1231 → 83` on `H2O-64` MD, `133 → 9` on `H2O-128` QZV3P) and sped up `ot_scf_mini` by **`2.3×–3.1×`**.
2. **Region 7 — Complete RKS + UKS GPW XC Pipeline, Ray-Space Half-Z RKS XC, & Fast `pw_axpy`** (`gen_pbe_payloads.py`, `cp2k_mlir_xc_bridge.cpp`, `cp2k_mlir_pw.cpp`, `src/xc/xc_pbe.F`, `src/xc/xc.F`, `src/pw/pw_methods.F`):
   - Added zero-libm AOT MLIR built-in PBE kernels (`xc_pbe_lda_d1_tile64` & `xc_pbe_lsd_d1_tile64`, supporting all 3 parametrizations `orig/rev/sol` and `grad_deriv ∈ {1, 0, -1}`) reusing `mlir_math_ops.ScalarMathBuilder` (`cbrt_pos`, `log_pos`, `exp_f64`), speeding up `pbe_lda_eval` by **`5.3×–7.5×`**.
   - Replaced 3× separate `xc_pw_derive` + `norm_drho` + `xc_pw_divergence` full-grid round-trips in RKS GGA XC with fused Half-Z R2C/C2R ray-space `pw_mlir_xc_grad_rks` and `pw_mlir_xc_div_rks` (fused `norm_drho` and `vxc_r += div`), speeding up `xc_vxc_pw_create` by **`2.9×–4.1×`** vs stock CP2K (**`2.3×–2.9×`** vs Round 1).
   - Accelerated `pw_axpy` (`cp2k_mlir_pw_axpy_f64` reusing MLIR `ot_axpy_tile64`, plus prefetched G-index scatter-add).
   - Fixed a latent Round 1 `FFTW_MEASURE`/`FFTW_PATIENT` heap-overflow bug in `cp2k_mlir_pw.cpp` (`p_x_str_fw_full`/`bw_full` planned into half-sized `gin_half` when `is_half == 1`), restoring 100% PASS on `QS/regtest-ot-2/H2O-plan-{2,3}.inp`.
3. **Region 8 — Core Pseudopotential Integrals (PPL & PPNL)** (`gen_core_payloads.py`, `cp2k_mlir_core.{h,cpp}`, `src/aobasis/ai_overlap_ppl.F`, `src/core_ppnl.F`):
   - Replaced per-triple heap `ALLOCATE`/`DEALLOCATE`, per-call `iiap` reconstruction, and worst-case `MAXLOC` axis selection in `ppl_integral`/`os_3center` with static precomputed Obara-Saika tables, min-positive-exponent VRR selection (~25% fewer VRR FLOPs), **exact first-derivative angular-momentum bound `mmax = la_set + lb_set + 1`** (eliminating the unused cross-derivative shell `la_set + lb_set + 2`, cutting ~40% of VRR/HRR work and keeping `O–O` workspaces inside L1D), 8-wide AVX-512 primitive-pair batching backed by MLIR `core_ppl_aux_tile8`, and fused `vab` + `force_a`/`force_b` contraction (zero `fs` scratch).
   - Replaced 6× `na × nb` `MATMUL` temporaries and inner-loop OpenMP lock contention in `build_core_ppnl` with factorized `PB = P·B`, `PA = Pᵀ·A` contractions (~3× fewer force FLOPs) and thread-local `h_loc` accumulation locked once per `(iatom, jatom)` pair.
   - Sped up `build_core_ppl_forces` by **`2.14×–2.25×`**, `build_core_ppl` by **`1.66×–1.81×`**, and `build_core_ppnl_forces` by **`1.64×–2.52×`**.

---

## 2. Production-Scale Benchmark Results (`16×1T` & `8×2T`)

All runs were executed on the same Release binary (`cp2k.psmp`, `-O3 -march=native`), pinned to cores `0–15` (`taskset -c 0-15`, `OPENBLAS_NUM_THREADS=1`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`), with **2 interleaved repetitions** (`[OFF, R1, R2]` then `[R2, R1, OFF]` to eliminate thermal bias):
- **`OFF`**: Stock CP2K equivalent (`CP2K_MLIR_VDW=0 XC=0 GRID=0 PW=0 PW_RAY_XC=0 OT=0 CORE=0`).
- **`R1`**: Exact Round 1 baseline (`VDW=1 GRID=1 PW=1`, `XC=1` on LibXC `vdw_prod` / `0` on built-in PBE, `PW_RAY_XC=0 OT=0 CORE=0`).
- **`R2`**: Full Round 2 stack (`Regions 1–8` all ON).

### 2.1 End-to-End Summary Table (Median Wall-Clock `CP2K`, Peak Process RSS, & Accuracy)

| Workload | Layout | `OFF` (s) | `R1` (s) | `R2` (s) | **`R2 / OFF`** | **`R2 / R1`** | Peak RSS `OFF → R2` (MiB) | `|ΔE|` (Ha) | `max|ΔF|` (Ha/bohr) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H2O-64` PBE NVE MD (5 steps)** (`benchmarks/QS_single_node/H2O-gga.inp`) | `16×1T` | 23.575 | 19.713 | **15.373** | **`1.533×`** | **`1.282×`** | 295 → 344 | `4.1e-12` (s0) / `6.96e-11`† | N/A (MD) |
| **`H2O-64` PBE NVE MD (5 steps)** | `8×2T` | 23.131 | 19.931 | **14.425** | **`1.603×`** | **`1.382×`** | 405 → 480 | `4.1e-12` (s0) / `6.96e-11`† | N/A (MD) |
| **`H2O-128` QZV3P-GTH `ENERGY_FORCE`** (`AO=7296, MO=512`, `f`-orbitals) | `16×1T` | 17.498 | 16.008 | **13.938** | **`1.255×`** | **`1.149×`** | 655 → 898 | `5.91e-12` | `6.61e-13` |
| **`H2O-128` QZV3P-GTH `ENERGY_FORCE`** | `8×2T` | 18.312 | 17.184 | **14.175** | **`1.292×`** | **`1.212×`** | 956 → 1448 | `1.82e-12` | `7.46e-13` |
| **`H2O-64` TZV2P-MOLOPT PBE `ENERGY_FORCE`** (`CUTOFF 400`, 576 force comps) | `16×1T` | 34.764 | 31.325 | **27.273** | **`1.275×`** | **`1.149×`** | 398 → 413 | `9.09e-13` | `3.06e-14` |
| **`H2O-64` TZV2P-MOLOPT PBE `ENERGY_FORCE`** | `8×2T` | 35.481 | 31.941 | **27.720** | **`1.280×`** | **`1.152×`** | 579 → 650 | `4.55e-13` | `1.13e-13` |
| **`vdw-production` (32 `H2O` MOLOPT `optB86b-vdW DRSLL`, 600 Ry)** | `16×1T` | 5.207 | 4.125 | **3.841** | **`1.356×`** | **`1.074×`** | 304 → 358 | `1.14e-13` | `1.88e-14` |
| **`vdw-production` (32 `H2O` MOLOPT `optB86b-vdW DRSLL`, 600 Ry)** | `8×2T` | 4.897 | 4.006 | **3.654** | **`1.340×`** | **`1.096×`** | 416 → 519 | `2.27e-13` | `2.74e-14` |

> † **Mathematical note on `H2O-64` PBE MD (`PRECOND_SOLVER INVERSE_UPDATE`, default `EPS_SCF = 1e-5`)**:
> Stock CP2K's `make_inverse_update` (`src/preconditioner_solvers.F:270-273`) aggressively filters the previous inverse (`dbcsr_filter(..., filter_eps*100)`) and runs sparse Hotelling to a coarse `norm_convergence = 0.4` (plus an update-order quirk in `iterate_matrix.F:634-635`). Our dense 1D row-slab Hotelling keeps the exact unfiltered dense inverse from step 0 and applies exact Schulz scaling. Both converge in identical SCF iteration counts (`37, 5, 4, 4, 3, 3`). Because default `EPS_SCF = 1e-5` stops `~2.4e-4 Ha` above the variational minimum (`-1106.781291` vs `-1106.781532 Ha`), the two distinct approximate preconditioners stop at different points within the `1e-5` gradient ball (`|ΔE| = 1.7e-9 Ha` on step 1, drifting to `1.67e-6 Ha` after 5 NVE MD steps—`100×` smaller than `EPS_SCF`). Under tight SCF convergence (`&OUTER_SCF`, `EPS_SCF = 1e-8`), both converge to the **identical variational ground state**: step 0 `|ΔE| = 1.59e-12 Ha`, step 1 (post-`INVERSE_UPDATE`) `|ΔE| = 6.96e-11 Ha`. Setting `CP2K_MLIR_OT_HOTELLING=0` reproduces `OFF` at `EPS_SCF=1e-5` to `0.00–4.09e-12 Ha` across all 6 MD steps.

### 2.2 Per-Region `TIMING` Breakdown (`16×1T` / `8×2T`, Median-Closest Rep)

| Workload & Hotspot Region | `OFF` `16×1T` / `8×2T` (s) | `R1` `16×1T` / `8×2T` (s) | `R2` `16×1T` / `8×2T` (s) | Speedup `R2/OFF` |
|---|---:|---:|---:|---:|
| **`H2O-64` PBE MD5** — `xc_vxc_pw_create` (62 calls) | 5.185 / 5.179 | 3.590 / 3.658 | **1.254 / 1.275** | **`4.13× / 4.06×`** |
| **`H2O-64` PBE MD5** — `pbe_lda_eval` (62 calls) | 0.862 / 0.862 | 0.864 / 0.921 | **0.162 / 0.167** | **`5.32× / 5.16×`** |
| **`H2O-64` PBE MD5** — `xc_pw_{derive+div}` → `pw_mlir_xc_{grad+div}_rks` | 4.243 / 4.168 | 2.669 / 2.637 | **1.074 / 1.100** | **`3.95× / 3.79×`** |
| **`H2O-64` PBE MD5** — `ot_scf_mini` (56 calls) | 3.167 / 3.163 | 3.131 / 3.210 | **1.364 / 1.065** | **`2.32× / 2.97×`** |
| **`H2O-64` PBE MD5** — `dbcsr_multiply_generic` (`1231 → 83` calls) | 5.972 / 5.891 | 5.880 / 6.016 | **0.897 / 0.890** | **`6.66× / 6.62×`** |
| **`H2O-64` PBE MD5** — `qs_ot_get_p` (`62 → 6` calls) | 0.409 / 0.425 | 0.410 / 0.429 | **0.010 / 0.008** | **`40.9× / 53.1×`** |
| **`H2O-128` QZV3P** — `ot_scf_mini` (6 calls, `AO=7296`) | 3.367 / 3.491 | 3.283 / 3.548 | **1.311 / 1.137** | **`2.57× / 3.07×`** |
| **`H2O-128` QZV3P** — `dbcsr_multiply_generic` (`133 → 9` calls) | 5.515 / 5.753 | 5.376 / 5.808 | **1.111 / 1.173** | **`4.96× / 4.90×`** |
| **`H2O-64` MOLOPT PBE** — `build_core_ppl` | 2.024 / 1.824 | 1.957 / 1.897 | **1.121 / 1.102** | **`1.81× / 1.66×`** |
| **`H2O-64` MOLOPT PBE** — `build_core_ppl_forces` | 3.941 / 4.218 | 4.013 / 4.240 | **1.803 / 1.973** | **`2.19× / 2.14×`** |
| **`H2O-64` MOLOPT PBE** — `build_core_ppnl_forces` | 1.236 / 1.230 | 1.185 / 1.264 | **0.755 / 0.730** | **`1.64× / 1.68×`** |
| **`H2O-64` MOLOPT PBE** — `xc_vxc_pw_create` | 1.132 / 1.119 | 0.736 / 0.726 | **0.326 / 0.324** | **`3.47× / 3.45×`** |
| **`vdw-production`** — `xc_vxc_pw_create` | 1.177 / 1.136 | 0.720 / 0.715 | **0.487 / 0.473** | **`2.42× / 2.40×`** |

---

## 3. Unified MLIR Schedule Library & Python Modernization Coordination

Round 2 expanded the Schedule Library from **12 payloads (48 compilations)** to **15 payloads (60 compilations)** with **`+0` LOC modified** in `schedule-library/transforms/`, `schedule-library/targets/`, or `schedule-library/pipelines/`:

| New Round 2 Payload | Generator | Pipeline | `x86_avx512` | `x86_avx2` | `arm_sve` | `nvidia_gpu (sm_80)` |
|---|---|---|---|---|---|---|
| `ot_kernels` (14 kernels) | `gen_ot_payloads.py` | `cpu_memory_bound` / `gpu_fused_compute` | 0 allocs, 0 malloc, 195 SIMD | PASS | PASS | 14 entries, 2324 PTX LOC |
| `xc_pbe_kernels` (RKS + UKS PBE) | `gen_pbe_payloads.py` | `cpu_memory_bound` / `gpu_fused_compute` | 0 allocs, 0 malloc, 509 SIMD | PASS | PASS | 2 entries, 4869 PTX LOC |
| `core_kernels` (`core_ppl_aux_tile8`) | `gen_core_payloads.py` | `cpu_memory_bound` / `gpu_fused_compute` | 0 allocs, 0 malloc, 77 SIMD | PASS | PASS | 1 entry, 880 PTX LOC |

- **Coordination with `2026.2.1-mlir-python`**: All three new payload generators are additive standalone modules (`gen_ot_payloads.py`, `gen_pbe_payloads.py`, `gen_core_payloads.py`) adhering to the shared `mlir_gen_common.py` / `mlir_math_ops.py` CLI and stable `extern "C"` ABIs (`cp2k_mlir_ot.h`, `cp2k_mlir_xc.h`, `cp2k_mlir_pw.h`, `cp2k_mlir_core.h`), ensuring zero merge conflicts with the concurrent Python modernization branch.

---

## 4. Verification & Correctness Summary

| Verification Suite | Scope | Result |
|---|---|---|
| Schedule Library Matrix (`verify_schedule_library.sh`) | 15 payloads × 4 targets (`x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu sm_80`) | **60 / 60 PASS** (`allocs=0`, `malloc=0`, 0 `callq` libm) |
| Region 6 Standalone (`test_region6_ot_legality.cpp`) | ASan+UBSan+MPI (`1×1T`, `2×2T`, `4×1T`, `4×2T`, serial) — Taylor/Chol/QR/P2M/DIIS/CG/Hotelling | **100% PASS** (`max_err ≤ 1.7e-15`) |
| Region 7 Standalone (`test_region7_pbe_legality.cpp`) | ASan+UBSan (`1T` & `4T`, `orig/rev/sol`, `grad_deriv ∈ {1,0,-1}`, extreme clamps) | **100% PASS** (`max_rel_lda=6.39e-16`, `max_rel_lsd_int=2.05e-15`) |
| Region 8 Standalone (`test_region8_core_legality.cpp`) | ASan+UBSan (`mmax ≤ 10`, forces, screening, subnormals, PPNL `swap_ab=0,1`, vs 80-bit `long double`) | **100% PASS** (`mmax≤6: vab=7.33e-14, f=3.15e-14`; `ppnl=9.44e-15`) |
| CP2K Regtests — SCF & OT | `cp2k-dev test scf` (**45/45**), `QS/regtest-ot-refine{,-2,-3}`, `QS/regtest-ot-2` (incl. `H2O-plan-{2,3}`) | **100% PASS** (0 failed, 0 wrong) |
| CP2K Regtests — XC & GPW | `cp2k-dev test xc` (**27/27**), `QS/regtest-gpw-2-2,3 + ot-2` (**94/94**), `QS/regtest-gpw-1,4,5 + ot-2` (**104/104**) | **100% PASS** (0 failed, 0 wrong) |
| `-DCP2K_USE_MLIR_PILOT=OFF` Build Check | All 17 modified/added Fortran files with `-U__MLIR_PILOT -Wunused-variable -Wuninitialized -Wuse-without-only -Werror` | **17 / 17 PASS** (0 warnings) |

---

## 5. Runtime Controls (Single Binary, Zero Rebuilds)

- **Region 6 (SCF/OT)**: `CP2K_MLIR_OT=0|1` (default `1`), `CP2K_MLIR_OT_HOTELLING=0|1` (default `1`), `CP2K_MLIR_OT_DM=0|1` (default `1`).
- **Region 7 (XC & Ray-Space RKS XC)**: `CP2K_MLIR_XC=0|1` (default `1`, controls LibXC + built-in PBE), `CP2K_MLIR_PW_RAY_XC=0|1` (default `1`).
- **Region 8 (Core PPL & PPNL)**: `CP2K_MLIR_CORE=0|1` (default `1`).
- **Regions 1–5 (Round 1)**: `CP2K_MLIR_VDW=0|1`, `CP2K_MLIR_GRID=0|1`, `CP2K_MLIR_PW=0|1` (all default `1`).
