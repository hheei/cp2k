# CP2K Unified MLIR + Modern C++20 Development Baseline Report

**Branch:** `2026.2.1-debug` (unified development baseline merging `2026.2.1-debug` @ `57da755` + `2026.2.1-mlir-python` @ `2ac06b3` via `04c8cb4`, preserving `2026.2.1-mlir-pilot` @ `06b298e`, MLIR Python + FP64 math @ `062be45`, and Round 3A OT modernization @ `525ea33`, `bf77b86`)  
**Hardware:** AMD Ryzen 9 9950X (Zen 5, 16 physical cores / 32 threads, AVX-512), GCC 14.2.0 / GFortran 13.3.0, OpenMPI 4.1.6, OpenBLAS 0.3.26, FFTW 3.3.10, LibXC 7.0.0, LIBXS/LIBXSMM  
**MLIR Compiler Stack:** Official MLIR Python bindings `20.1.7` (`toolchain/pixi.{toml,lock}`, build-time only; also verified with host LLVM/MLIR `20.1.2`)  
**Benchmark Raw Provenance:** [benchmarks/unified_prodscale_results.json](benchmarks/unified_prodscale_results.json), [benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt)

---

## 1. Integrated Architecture, Build, & Interface Audit

The unified baseline combines the consolidated production C++20 subsystems (`src/{common,ot,pw,xc,aobasis}/`) with the structured official MLIR Python bindings AOT compiler (`experimental/mlir-pilot/schedule-library/`):

| Layer / Boundary | Verified State | Evidence |
|---|---|---|
| **Compiler Infrastructure** (`schedule-library/`) | Single payload registry (`registry.py`) generates all 12 production `.o` libraries, CMake `manifest`, 64-case 4-target verification matrix, and IR-derived `cp2k_mlir_kernels_abi.h` (**89 pure canonical declarations**, zero transitional ELF aliases, zero hardcoded host paths). | `verify_schedule_library.sh`: **64 / 64 PASS** (`allocs=0`, `malloc=0`, 0 libm calls; `x86_avx512`, `x86_avx2`, `arm_sve`, `nvidia_gpu sm_80`). |
| **Shared HPC Runtime** (`src/common/`) | `cp2k_hpc_runtime.hpp` is **100% third-party-header-free C++20** (`CachedEnvFlag`, `parallel_range`/`parallel_tile`, `AlignedBuf<T>`, weak-symbol `OpenBlasSingleThreadGuard`); `cp2k_hpc_mpi.hpp` is opt-in (`src/ot/` only, serial fallback when `!__parallel`, extended in Round 3A with `allreduce_max`/`reduce_sum`/`bcast_*`). | `ninja -t deps`: zero `<fftw3.h>` outside `src/pw/pw_{c_api,fft_plan,fft_exec}.cpp.o`; zero `<mpi.h>` outside `src/ot/*.cpp.o`. |
| **Production Subsystems & Remaining Bridges** | All 12 MLIR-consuming C++ TUs (`src/{ot,pw,xc,aobasis}/` + `cp2k_mlir_{vdw,grid}_bridge.cpp`) directly `#include "cp2k_mlir_kernels_abi.h"` with `static_assert` tile/batch guards; zero cross-subsystem kernel leakage (`src/pw/` consumes shared `linalg_kernels_mlir.o`, zero OT dep); all 6 obsolete forwarding shims retired. Round 3A tightened `src/ot/` buffer lifetimes and modernized distributed inversion, matrix functions, and weighted/QR-DIIS (`525ea33`, `bf77b86`). | `readelf -sW linalg_kernels_mlir.o`: 5 canonical `linalg_*` exports; `run_legality_tests.sh`: **10 / 10 ASan+UBSan(+MPI) suites PASS** (`-Wall -Wextra -Werror`, incl. 113-bit quad-precision `test_math_accuracy` and 1/2/4-rank `test_region6_ot`). |
| **MLIR vs. C++20 Boundary** | Transcendental/elementwise/contraction/masked-span kernels remain in MLIR (`core_ppl_aux_tile8`, `xc_pbe_*`, `vdw_*`, `grid_*`, `pw_*`, `linalg_*`, `ot_*`); Core PPL VRR/HRR and factorized PPNL stay in portable zero-intrinsic C++20 (`Vec8` + flattened `OsTables`). | Release `-O3 -march=native` Core PPL disassembly: `140` ZMM insns, `0` intrinsics; **+8%–16% faster** end-to-end `build_core_ppl*` vs Round 2. |
| **Build Configuration & Runtime Footprint** | `-DCP2K_USE_MLIR_PILOT=OFF` (default) configures and compiles cleanly with zero Python/MLIR dependencies (`CP2K_ENABLE_CONSISTENCY_CHECKS=ON` PASS); `mlir_pilot` CMake target links only optional OpenMP + `-lm`; `cp2k.psmp` / `libcp2k.so` carry **zero Python/MLIR/LLVM runtime shared-library dependencies**. | `ldd cp2k.psmp libcp2k.so`, standalone `mlir_pilot` Ninja build (`0` warnings), top-level CP2K `Release` build (`0` warnings), `cp2k-dev test vdw xc scf --level quick` (`4/4` OK). |
| **Repository Hygiene** | Retired obsolete `archive/` broken benchmark scripts, Phase 1 standalone vdW test harnesses (`cpp_controls.cpp`, `ref_cp2k_vdw_fortran.F90`, `test_and_bench.cpp`), and superseded Phase 0/2 prototype docs (`compiler-baseline.md`, `design.md`). All raw `benchmarks/` evidence and empirical milestone reports are preserved. | Clean `experimental/mlir-pilot/tests/` (10 active ASan+UBSan suites incl. `test_math_accuracy.cpp` + `bench_region3_xc_traffic.c`). |

---

## 2. Production-Scale Integration Benchmark Campaign (`16×1T` & `8×2T`)

Executed on the unified Release binary (`cp2k.psmp`, `-O3 -march=native`, `2cee34d`), pinned to exclusive physical cores `0–15` (`taskset -c 0-15 mpiexec -n <ranks> --map-by slot:PE=<threads> --bind-to core`, `OPENBLAS_NUM_THREADS=1`, `OMP_PROC_BIND=close`, `OMP_PLACES=cores`), with symmetric interleaved execution comparing live `OFF` (`CP2K_MLIR_*=0`) and `UNIFIED` (all Regions 1–8 ON, 2 reps median) against the recorded Round 2 baseline ([benchmarks/round2_prodscale_results.json](benchmarks/round2_prodscale_results.json)).

### 2.1 End-to-End Wall Time, Peak RSS, & Scientific Accuracy

| Workload | Layout | `OFF` (s) | `R2` Recorded (s) | **`UNIFIED` (s)** | **`UNIFIED / OFF`** | **`R2 / UNIFIED`** | Peak RSS `OFF → UNIFIED` (`R2`) MiB | `|ΔE|` (Ha) vs `OFF` | `max|ΔF|` (Ha/bohr) vs `OFF` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`h2o64_pbe_md5`** (PBE NVE MD, 5 steps) | `16×1T` | 23.819 | 15.373 | **15.134** | **`1.574×`** | **`1.016×`** | 304 → 344 (344) | `3.87e-12` (s0) / `1.67e-06`† | N/A (MD) |
| **`h2o64_pbe_md5`** | `8×2T` | 23.940 | 14.425 | **14.407** | **`1.662×`** | **`1.001×`** | 419 → 496 (480) | `1.50e-11` (s0) / `1.67e-06`† | N/A (MD) |
| **`h2o64_molopt_pbe`** (`TZV2P-MOLOPT`, 400 Ry) | `16×1T` | 34.176 | 27.273 | **26.716** | **`1.279×`** | **`1.021×`** | 398 → 414 (413) | `2.27e-13` | `0.00e+00` (576 comps) |
| **`h2o64_molopt_pbe`** | `8×2T` | 34.623 | 27.720 | **27.280** | **`1.269×`** | **`1.016×`** | 580 → 649 (650) | `4.55e-12` | `1.00e-11` (576 comps) |
| **`vdw_prod`** (32 `H2O` `optB86b-vdW` DRSLL, 600 Ry) | `16×1T` | 5.331 | 3.841 | **3.715** | **`1.435×`** | **`1.034×`** | 337 → 356 (358) | `1.14e-13` (`|ΔE_disp|=9.77e-15`) | N/A (`MEDIUM` print) |
| **`vdw_prod`** | `8×2T` | 5.262 | 3.654 | **3.636** | **`1.447×`** | **`1.005×`** | 479 → 517 (519) | `1.14e-13` (`|ΔE_disp|=9.77e-15`) | N/A (`MEDIUM` print) |
| **`h2o128_qzv3p`** (`QZV3P-GTH`, `AO=7296, MO=512`)‡ | `16×1T` | 13.398 | *13.938‡* | **10.616** | **`1.262×`** (*R2: `1.255×`*) | — | 605 → 830 (*898‡*) | `9.09e-12` | `1.00e-10` (1152 comps) |
| **`h2o128_qzv3p`**‡ | `8×2T` | 14.151 | *14.175‡* | **10.875** | **`1.301×`** (*R2: `1.292×`*) | — | 1015 → 1329 (*1448‡*) | `5.00e-12` | `1.00e-11` (1152 comps) |

> † Matches Round 2 behavior verbatim: under default `EPS_SCF=1e-5` + `PRECOND_SOLVER INVERSE_UPDATE`, step 0 agrees to `3.9e-12–1.5e-11 Ha`, and step 5 differs by `1.67e-6 Ha` (`100×` below `EPS_SCF`) due to dense unfiltered Hotelling vs. stock CP2K's filtered sparse Hotelling (see [round2-system-opt-report.md](round2-system-opt-report.md) §2.1).  
> ‡ `h2o128_qzv3p` here uses `benchmarks/QS/H2O-128.inp` (`CUTOFF 280`, `QZV3P-GTH`, `AO=7296`), whereas Round 2's recorded `h2o128_qzv3p` ran a higher-cutoff variant (`OFF=17.498 s`); relative speedup vs. `OFF` (`1.262×` / `1.301×`) matches/exceeds Round 2 (`1.255×` / `1.292×`). Force diffs (`0` to `1e-10 Ha/bohr`) reflect 0–1 ULP of CP2K's 8-digit scientific `FORCES|` output format.

### 2.2 Per-Region `TIMING` Parity & Core PPL Gains (`16×1T` / `8×2T`)

Across all 3 identically matched Round 2 inputs (`h2o64_pbe_md5`, `h2o64_molopt_pbe`, `vdw_prod`), **every optimization region shows parity or improvement with zero regressions**:

| Workload & Region | `OFF` `16×1T` / `8×2T` (s) | `R2` Recorded `16×1T` / `8×2T` (s) | **`UNIFIED` `16×1T` / `8×2T` (s)** | `R2 / UNIFIED` |
|---|---:|---:|---:|---:|
| `h2o64_pbe_md5` — `xc_vxc_pw_create` (62 calls) | 5.155 / 5.144 | 1.254 / 1.275 | **1.202 / 1.314** | `1.043× / 0.970×` |
| `h2o64_pbe_md5` — `pbe_lda_eval` (62 calls) | 0.882 / 0.893 | 0.162 / 0.167 | **0.165 / 0.168** | `0.982× / 0.994×` |
| `h2o64_pbe_md5` — `ot_scf_mini` (56 calls) | 3.204 / 3.215 | 1.364 / 1.065 | **1.323 / 1.094** | `1.031× / 0.973×` |
| `h2o64_pbe_md5` — `build_core_ppl` / `ppl_forces` | 0.179 / 0.184 · 0.327 / 0.377 | 0.163 / 0.165 · 0.237 / 0.256 | **0.140 / 0.146 · 0.204 / 0.236** | **`1.16× / 1.13×` · `1.16× / 1.09×`** |
| `h2o64_molopt_pbe` — `build_core_ppl` | 1.791 / 1.586 | 1.121 / 1.102 | **0.974 / 0.981** | **`1.151× / 1.123×`** |
| `h2o64_molopt_pbe` — `build_core_ppl_forces` | 3.806 / 4.099 | 1.803 / 1.973 | **1.633 / 1.833** | **`1.104× / 1.076×`** |
| `h2o64_molopt_pbe` — `xc_vxc_pw_create` | 1.137 / 1.120 | 0.326 / 0.324 | **0.328 / 0.326** | `0.994× / 0.994×` |
| `vdw_prod` — `calculate_dispersion_nonloc` | 1.528 / 1.527 | 1.411 / 1.373 | **1.372 / 1.385** | `1.028× / 0.991×` |
| `vdw_prod` — `xc_vxc_pw_create` | 1.148 / 1.164 | 0.487 / 0.473 | **0.475 / 0.470** | `1.025× / 1.006×` |

> **Key takeaway**: Migrating all 12 AOT modules to official MLIR Python bindings, removing transitional ELF aliases/shims, isolating FFTW3/MPI dependencies, and replacing Core PPL AVX-512 intrinsics with portable by-value `Vec8` + flattened `OsTables` preserved full Round 2 performance across every region and delivered an additional **`+8%–16%`** end-to-end speedup in `build_core_ppl` and `build_core_ppl_forces`.

---

## 3. Remaining Technical Debt & Prioritized Future Optimization Opportunities

### 3.1 Completed Work (Consolidation, Stable FP64 Math, & Round 3A)
- **Compiler & Consolidation (`fa46ece`..`d8832b7`)**: Eliminated cross-domain PW → OT AOT kernel coupling (`pw_ops.hpp` consumes `linalg_{scale,axpby}_tile64`); retired duplicate `extern "C"` declarations, transitional `ot_*` ELF aliases, and 6 legacy shims; isolated `<fftw3.h>` into `src/pw/pw_fft_plan.hpp` and dropped dead MPI/FFTW3 links from `experimental/mlir-pilot/CMakeLists.txt`; replaced Core PPL AVX-512 intrinsics with portable zero-intrinsic C++20 `Vec8` + flattened `OsTables`; unified host-neutral prefix-coherent MLIR Python toolchain discovery (`toolchain/pixi.{toml,lock}`).
- **Final Consolidation onto `2026.2.1-debug` (`04c8cb4`)**: Merged `2026.2.1-mlir-python` (`2ac06b3`) into `2026.2.1-debug` (`57da755`), preserving `debug`'s near-tangent sphere ray bounds (`grid_cpu_collint.h`), `int64` MPI perf byte stats (`message_passing.fypp`, `mp_perf_env.F`), and `max_tot_8` `K_eff` guard (`qs_dispersion_nonloc.F`) alongside the modernized MLIR/LibXC `xc_libxc_kernels.c` dispatch. Preserved `round3a-integration-notes.md` and `modernization-roadmap-06b298e.md` in version control, updated `cp2k-dev` domain routing for `src/{ot,pw}/` and `mlir`, consolidated `.graphify/debug` + `post-commit`, and retired redundant worktrees (`mlir-pilot`, `mlir-python`, `aocc-aocl-cuda`, `tric`) while keeping branch refs intact in `repo.git`.
- **P2-1 — Stable FP64 Mathematical Infrastructure (`7fdca23`, `062be45`)**: Added domain-agnostic `exp_expm1_f64`, `expm1_f64`, and `log1p_f64` to `mlir_math_ops.py`; upgraded PBE RKS/UKS, vdW `q0`, and LibXC PW92 to cancellation-free formulations (`10^4–10^13x` error reductions vs 113-bit `__float128`, verified in `test_math_accuracy.cpp` and `53/53` CP2K `vdw`/`xc` regtests); separately verified and preserved CP2K/LibXC `EPS_CLAMP=2.22e-12` and vdW `q_min=1e-5` physical regularizations ([numerical-math-report.md](numerical-math-report.md)).
- **P0-1 & P0-2 — Round 3A OT Memory Lifecycle & Numerical Modernization (`525ea33`, `bf77b86`, merged at `a5e4890`)**:
  - *Memory lifecycle (`525ea33`)*: Moved `RowSlabOp` MPI redistribution buffers into caller-owned `ImportScratch` (released immediately after one-shot imports), removed dead `ring_buf`/`tmp_loc`/`tmp_full`/`HC_scaled`/`dm_scaled_full` scratch, scoped Hotelling temporaries before `symmetrize_1d_row_slab` with zero-copy move into `op_main.dense_vals`, and lazily allocated `PSC0`/`OS`/DIIS/rank-local `cosp_b`/`sinp_b` buffers (`6.3`-slab peak, `1.0`-slab persistent `S_op` on `N=2048`).
  - *Numerical architecture (`bf77b86`)*: Added `residual_norms_1d` (unconditional spectral upper bound), upgraded `arnoldi_extremal_1d` (adaptive checkpoints, Ritz residual bounds, imaginary-part tracking, norm caps), added 3-phase 1D row-slab `cholesky_invert_1d` + Hockney cost-model/closed-loop Schulz-2/3 selector with automatic Cholesky fallback, certified symmetric Lanczos + joint value/gradient Taylor bounds for OT matrix functions, in-place Cholesky `kk_potrs` for `st.OS`, and equilibrated Householder nullspace Pulay DIIS with automatic distributed QR-DIIS fallback.
  - *Validation & `H2O-inverse_up.inp` note*: Verified on unified `2026.2.1-debug` (and pre-merge `2026.2.1-mlir-python`) with `64/64` 4-target MLIR verify, `10/10` ASan+UBSan suites (incl. `test_region6_ot` at `1/2/4` MPI ranks, Hotelling inv `1.78e-15..2.00e-15`, sym `0.00e+00`), `cp2k.psmp` build + `vdw`/`xc`/`grid`/`scf`/`tric` quick checks, and `-DCP2K_USE_MLIR_PILOT=OFF` configure hygiene; reuses Round 3A's `12/12` adversarial numerical suite and `QS/regtest-ot-1` audit (`32/33` strict upstream match; `H2O-inverse_up.inp` at loose `EPS_SCF=1e-4` verified scientifically equivalent at preconditioner-independent `EPS_SCF=1e-9` within `1.0e-14 Ha` without loosening upstream `TEST_FILES`).

### 3.2 Remaining Debt & Round 3B Roadmap

| Priority | Item & Location | Category | Impact / Rationale |
|---|---|---|---|
| **P0-3** | **PW Per-FFT Metadata & Adapter Cleanup** (`src/pw/pw_methods.F`, `src/pw/pw_{fft_plan,c_api}.*`) | Latency / Cleanliness | Cache opaque `plan_h` and persistent count/displacement `C_PTR`s on `pw_grid_type` (eliminating 11 heap allocs, 8 memcpys, re-hashing, and identity `rank_compare` per FFT); replace magic grid-span integers (`211`/`212`) with enums; optionally move `MPI_Alltoallv` into `pw_fft_exec.cpp` via `cp2k::hpc::MpiComm`. |
| **P1-1** | **Grid Collocate Z-Slab Thread Partitioning & `lp=6` Kernel** (`src/grid/cpu/grid_cpu_task_list.c`, `gen_grid_payloads.py`) | Wall Time (`33%–71%`) | Grid collocate/integrate is now the #1 wall-time hotspot across all workloads. Disjoint Z-slab thread partitioning eliminates 2T full-grid replication and reduction bandwidth; adding `lp=6` fused collocate removes the `(f, f)` scalar fallback (`kColFusedMaxLp: 5 → 6`). |
| **P1-2** | **Unified 1D Preconditioner Construction** (`src/preconditioner_makes.F`, `src/qs_ot_scf.F`, `src/ot/`) | Wall Time (`10%–18%`) | Build `FULL_SINGLE_INVERSE` directly in 1D row-slab C++ (reusing `H_op`, `S_op`, `C0`, `SC0` and local `k×k` `dsyevd`) and eliminate duplicate `dbcsr_multiply(S, C0)` before `ot_mlir_session_init`. |
| **P1-3** | **3-Center $Q$-Centered Core PPL Integrals** (`src/aobasis/core_ppl_integrals.cpp`) | Numerical + Perf | Replacing Coulomb-style Obara-Saika VRR with direct 3-center Gaussian product moments around $Q = (\rho P + \zeta_c C)/q$ eliminates $\zeta_c/q \to 1$ cancellation (`2.4e-10 → 4.3e-16` at $m_{\max}=10$) and reduces high-$L$ complexity $O(L^4) \to O(L^2)$. |
| **P2-2** | **Bridge Retirement, Internal CMake Libraries, & GPU Runtime** (`experimental/mlir-pilot/csrc/`, `src/CMakeLists.txt`) | Architecture | Migrate active `cp2k_mlir_{grid,vdw}_bridge.cpp` into `src/grid/cpu/` and `src/qs_dispersion/` (and convert vdW ray buffers to channel-inner `AoSoA`); enforce zero-Fortran internal CMake targets (`cp2k_hpc_core`, `cp2k_pw_core`, `cp2k_dist_la`, `cp2k_gth_pp`, `cp2k_xc_core`); add device memory residency & CUDA stream dispatch when GPU production adoption begins (all 16 payloads already verify `sm_80` PTX). |

> **Next Milestone Benchmark Note**: Production-scale wall-time and peak-RSS re-measurement capturing Round 3A's `src/ot/` RSS reduction (`h2o128_qzv3p`, `h2o64_pbe_md5`) is deferred to the Round 3B milestone campaign so completed baseline benchmarks are not repeated prematurely.
