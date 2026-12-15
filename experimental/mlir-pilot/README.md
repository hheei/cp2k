# CP2K MLIR Optimization Island Pilot (`vdW` + `GPW XC/PBE` + `Grid` + `Distributed FFT/PW` + `SCF/OT` + `Core PP`)

Isolated compiler-driven optimization stack inside CP2K (`-DCP2K_USE_MLIR_PILOT=OFF` by default), uniting:
- **Official MLIR Python Bindings Compiler Infrastructure** (`experimental/mlir-pilot/schedule-library/`): structured `tensor`/`linalg` payloads + reusable FP64 transcendental math + Transform Dialect schedules with explicit pre-transform contracts + IR-derived `cp2k_mlir_kernels_abi.h` compiled AOT into 12 native object libraries (`64/64` 4-target verified).
- **Consolidated Production C++20 Subsystems** (`src/{common,ot,pw,xc,aobasis}/`) + thin `ISO_C_BINDING` / C ABI boundaries, with active `vdW` and `Grid` bridges under `experimental/mlir-pilot/csrc/`.

## Active Entry Points

### 1. Reproducible Toolchain Setup (Shared External Environment)

Supported and tested combination: `python 3.12.*`, `mlir-python-bindings 20.1.7`, and `mlir 20.1.7` (also verified compatible with host Ubuntu LLVM/MLIR `20.1.2`). See [toolchain/README.md](toolchain/README.md) for details.

```bash
# Install once outside git worktrees (auto-discovered by CMake and scripts)
mkdir -p <cp2k-root>/dependencies/mlir-20-python
cp experimental/mlir-pilot/toolchain/pixi.toml experimental/mlir-pilot/toolchain/pixi.lock \
   <cp2k-root>/dependencies/mlir-20-python/
pixi install --locked --manifest-path <cp2k-root>/dependencies/mlir-20-python/pixi.toml
```

Override locations explicitly with `MLIR_PYTHON=/path/to/python3` or `MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin` (or `-DCP2K_MLIR_PYTHON=...` / `-DCP2K_MLIR_TOOLCHAIN_BIN=...` in CMake).

### 2. Build, Verify, & Test Commands

```bash
# 1. AOT compile all 12 production MLIR object libraries + cp2k_mlir_kernels_abi.h
./experimental/mlir-pilot/scripts/build_mlir_kernels.sh /tmp/cp2k-mlir-ir

# 2. Verify full 64/64 Schedule Library matrix (16 payloads x 4 targets incl. x86_avx512, x86_avx2, arm_sve, sm_80 PTX)
./experimental/mlir-pilot/schedule-library/verify_schedule_library.sh /tmp/cp2k-mlir-verify

# 3. Run all 10 standalone ASan + UBSan legality & 113-bit quad-precision accuracy suites (Regions 2-8 + Linalg/OT/Core/Math, 1T & 2T + MPI)
./experimental/mlir-pilot/scripts/run_legality_tests.sh

# 4. Build CP2K with opt-in MLIR pilot enabled (default is OFF)
cmake -S . -B <build_dir> -DCP2K_USE_MLIR_PILOT=ON
cmake --build <build_dir> --target cp2k-bin -j 16
```

For full CP2K builds, regression tests, and production-scale MPI/OpenMP benchmarks, use [tools/cp2k-dev](../../docs/development/cp2k-dev.md).

### 3. Active Components

| Component | Path | Role |
|---|---|---|
| Single Payload Registry & Kernel ABI Metadata | [schedule-library/registry.py](schedule-library/registry.py), [schedule-library/abi.py](schedule-library/abi.py) | Canonical `PayloadSpec` table deriving 12 AOT `.o` libraries, 64-case verify matrix, CMake `manifest`, and generated `cp2k_mlir_kernels_abi.h` (89 canonical decls) |
| Coherent Toolchain Discovery & Pixi Lockfile | [schedule-library/toolchain.py](schedule-library/toolchain.py), [schedule-library/_find_mlir_python.sh](schedule-library/_find_mlir_python.sh), [toolchain/pixi.toml](toolchain/pixi.toml), [toolchain/pixi.lock](toolchain/pixi.lock) | Host-neutral prefix-coherent `{mlir-translate, opt, llc}` and Python bindings discovery (zero hardcoded user paths) |
| Generic IR & FP64 Math Helpers | [schedule-library/mlir_ir.py](schedule-library/mlir_ir.py), [schedule-library/mlir_math_ops.py](schedule-library/mlir_math_ops.py) | Thin upstream `mlir.ir` builders (`ConstPool`, `emit_func`, `emit_generic`, `emit_matmul`) + documented `≤ 1–2.7 ULP` FP64 `cbrt`/`log`/`log1p`/`exp`/`expm1`/`pow` & Horner `sinc`/`cos` Taylor helpers |
| Schedules, Target Specs, & Contracts | [schedule-library/schedules.py](schedule-library/schedules.py) | `TargetSpec` table, explicit `PatternContract` pre-transform validator, upstream Transform Dialect schedules, and PassManager pipelines |
| Unified AOT Compiler & Verifier CLI | [schedule-library/compile_mlir.py](schedule-library/compile_mlir.py), [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh), [schedule-library/verify_schedule_library.sh](schedule-library/verify_schedule_library.sh) | `build`, `verify`, `manifest`, and `abi-header` subcommands with `-v/--verbose` diagnostics |
| Domain Payload Generators & Static Fixtures | [schedule-library/generators/](schedule-library/generators/), [schedule-library/payloads/](schedule-library/payloads/) | `vdW`, `XC/LibXC`, `PBE` (`d1`+`d0`), `PW/FFT`, reusable `Linalg`, specialized `OT`, `Core` PPL, and `TargetSpec`-aware `Grid` generators + 4 conceptual `.mlir` fixtures |
| Production C++20 Subsystems | `src/common/`, `src/ot/`, `src/pw/`, `src/xc/`, `src/aobasis/` | Dependency-free HPC runtime (`cp2k_hpc_runtime.hpp`), opt-in MPI wrapper (`cp2k_hpc_mpi.hpp`), Region 6 SCF/OT (Round 3A memory lifecycle, closed-loop Schulz/Cholesky inversion, certified Lanczos/Taylor, nullspace/QR-DIIS), Region 5+7B/C PW/FFT/Ray-XC (owns FFTW3 RAII), Region 3+7A XC/PBE, and Region 8 portable Core PPL/PPNL |
| CMake Integration & Remaining Bridges | [CMakeLists.txt](CMakeLists.txt), [csrc/](csrc/) | Opt-in `cp2k::mlir_pilot` target (`mlir_pilot_codegen` + 12 `.o` + `vdW` & `Grid` bridges + `PUBLIC` generated `cp2k_mlir_kernels_abi.h`; links only optional OpenMP + `-lm`) |
| Standalone Legality & Accuracy Suites | [scripts/run_legality_tests.sh](scripts/run_legality_tests.sh), [tests/](tests/) | ASan + UBSan (`detect_leaks=1` non-MPI; MPI `1×1T`/`2×2T` for OT) numerical parity, adjointness, and 113-bit `__float128` + finite-difference accuracy (`test_math_accuracy.cpp`) tests for Regions 2–8 and Linalg/OT/Core kernels |

## Runtime Attribution Switches

Single binary, zero rebuilds:
- `CP2K_MLIR_CORE=0|1` (default `1`): Region 8 core pseudopotentials (8-wide MLIR+SIMD Obara-Saika PPL with exact `mmax` force bound + factorized PPNL forces & hoisted lock)
- `CP2K_MLIR_OT=0|1` (default `1`): Region 6 persistent 1D row-slab SCF/OT/preconditioner engine (`CP2K_MLIR_OT_HOTELLING=0|1`, `CP2K_MLIR_OT_DM=0|1`)
- `CP2K_MLIR_PW=0|1` (default `1`): Region 5 & 7B/7C distributed FFT/PW pipeline, Half-Z R2C/C2R ray-space RKS XC grad/div, & fast `pw_axpy` (`CP2K_MLIR_PW_HALF=0|1`, `CP2K_MLIR_PW_RAY_XC=0|1`, `CP2K_MLIR_PW_RSPW=0|1`)
- `CP2K_MLIR_GRID=0|1|7|11|12|14` (default `1`=`7` all stages): Region 4 Grid Collocate/Integrate MLIR pipeline (`0` = CP2K native fallback)
- `CP2K_MLIR_XC=0|1` (default `1`): Region 3 & 7A GPW XC GGA real-space/G-space + MLIR LibXC (`LDA_C_PW`, `GGA_X_OPTB86B_VDW`) + MLIR built-in PBE RKS/UKS (`0` = fallback)
- `CP2K_MLIR_VDW=0|1` (default `1`): Consolidated non-local vdW pipeline (MLIR `q0`, MLIR `vdW_energy_half`, persistent workspace, Hybrid `K=2` + 3-dir batched `div_hpot`; `0` = portable fallback)
- `CP2K_VDW_PERSIST_WS=0|1`, `CP2K_VDW_PERSIST_THETAS=0|1`, `CP2K_VDW_BATCH=1|2` (**default `2`**)

## Research Reports & Experimental Evidence

Completed empirical milestone reports and raw benchmark artifacts under [benchmarks/](benchmarks/) are preserved for provenance; obsolete historical benchmark scripts (`archive/`), Phase 1 standalone vdW test harnesses, and superseded Phase 0/2 prototype docs have been retired.

| Phase / Milestone | Report / Artifact |
|---|---|
| **Numerical Math Infrastructure (`expm1`/`log1p`, Cancellation-Free Algebra, Physical Limits)** | **[numerical-math-report.md](numerical-math-report.md)**, [tests/test_math_accuracy.cpp](tests/test_math_accuracy.cpp) |
| **Unified Baseline Review, Integration Benchmarks, & Round 3B Roadmap** | **[unified-baseline-report.md](unified-baseline-report.md)**, [benchmarks/unified_prodscale_results.json](benchmarks/unified_prodscale_results.json) |
| **Round 3A OT Modernization Notes & Pre-3A Architecture Roadmap** | [round3a-integration-notes.md](round3a-integration-notes.md), [modernization-roadmap-06b298e.md](modernization-roadmap-06b298e.md) |
| MLIR Python Bindings Infrastructure Modernization & Consolidation | [mlir-python-report.md](mlir-python-report.md), [benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt) |
| Round 2 System-Level Optimizations (Regions 6–8: SCF/OT, PBE/Ray-XC, Core PPL/PPNL) | [round2-system-opt-report.md](round2-system-opt-report.md), [benchmarks/round2_prodscale_results.json](benchmarks/round2_prodscale_results.json) |
| Post-Region 5 Systematic Modernization (`-6,226 LOC`, `-85.6%` Handwritten SIMD) | [modernization-report.md](modernization-report.md), [benchmarks/modernization_prodscale_raw.txt](benchmarks/modernization_prodscale_raw.txt) |
| Region 5 — Distributed FFT/PW Pipeline & Hybrid vdW (`K=2`) | [region5-pw-fft-report.md](region5-pw-fft-report.md), [benchmarks/region5_pw_prodscale_raw.txt](benchmarks/region5_pw_prodscale_raw.txt) |
| Region 4 — Grid Collocate/Integrate (`src/grid/cpu/`) | [region4-grid-report.md](region4-grid-report.md) |
| Region 3 — GPW XC GGA Real-Space & G-Space Pipeline | [region3-xc-report.md](region3-xc-report.md) |
| Region 2A + 2B — Consolidated vdW Pipeline & Consolidation Audit | [region2-report.md](region2-report.md), [consolidation-and-next-hotspot.md](consolidation-and-next-hotspot.md) |
| Phase 1 & 5 Empirical Studies (Hotspots, Benchmarks, Schedule Library, vdW Lifecycle) | [hotspot-report.md](hotspot-report.md), [benchmark-report.md](benchmark-report.md), [schedule-library-study.md](schedule-library-study.md), [vdw-lifecycle-analysis.md](vdw-lifecycle-analysis.md) |
