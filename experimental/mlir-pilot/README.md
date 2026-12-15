# CP2K MLIR Optimization Island Pilot (`vdW` + `GPW XC GGA` + `Grid Collocate/Integrate` + `Distributed FFT/PW`)

Isolated compiler-driven optimization pilot inside CP2K (`-DCP2K_USE_MLIR_PILOT=OFF` by default), combining **official MLIR Python bindings** (`tensor`/`linalg` payloads + reusable FP64 transcendental math + Transform Dialect schedules with explicit pre-transform contracts) compiled AOT into native machine code alongside modern C++20 RAII bridges and zero-copy Fortran `ISO_C_BINDING` / C ABI boundaries.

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
# 1. AOT compile all 12 production MLIR object libraries + internal C ABI header (pass --verbose or MLIR_VERBOSE=1 for LLVM diagnostics)
./experimental/mlir-pilot/scripts/build_mlir_kernels.sh /tmp/cp2k-mlir-ir

# 2. Verify full 64/64 Schedule Library matrix (16 payloads x 4 targets incl. x86_avx512, x86_avx2, arm_sve, sm_80 PTX)
./experimental/mlir-pilot/schedule-library/verify_schedule_library.sh /tmp/cp2k-mlir-verify

# 3. Run all 7 standalone ASan + UBSan legality & numerical parity suites (Regions 2-8 + Linalg/OT/Core kernels, 1T & 2T)
./experimental/mlir-pilot/scripts/run_legality_tests.sh

# 4. Build CP2K with opt-in MLIR pilot enabled (default is OFF)
cmake -S . -B <build_dir> -DCP2K_USE_MLIR_PILOT=ON
cmake --build <build_dir> --target cp2k-bin -j 16
```

For full CP2K builds, regression tests, and production-scale MPI/OpenMP benchmarks, use the shared `cp2k-dev` CLI.

### 3. Active Components

| Component | Path | Role |
|---|---|---|
| Single Payload Registry & Kernel ABI Metadata | [schedule-library/registry.py](schedule-library/registry.py), [schedule-library/abi.py](schedule-library/abi.py) | Canonical `PayloadSpec` table deriving production build, 64-case verify matrix, CMake `manifest`, zero-overhead ELF compatibility aliases, and generated `cp2k_mlir_kernels_abi.h` |
| Coherent Toolchain Discovery & Pixi Lockfile | [schedule-library/toolchain.py](schedule-library/toolchain.py), [schedule-library/_find_mlir_python.sh](schedule-library/_find_mlir_python.sh), [toolchain/pixi.toml](toolchain/pixi.toml), [toolchain/pixi.lock](toolchain/pixi.lock) | Host-neutral prefix-coherent `{mlir-translate, opt, llc}` and Python bindings discovery (zero hardcoded user paths) |
| Generic IR & FP64 Math Helpers | [schedule-library/mlir_ir.py](schedule-library/mlir_ir.py), [schedule-library/mlir_math_ops.py](schedule-library/mlir_math_ops.py) | Thin upstream `mlir.ir` builders (`ConstPool`, `emit_func`, `emit_generic`, `emit_matmul`) + documented `≤ 1–2 ULP` FP64 `cbrt`/`log`/`exp`/`pow` & Horner `sinc`/`cos` Taylor helpers |
| Schedules, Target Specs, & Contracts | [schedule-library/schedules.py](schedule-library/schedules.py) | `TargetSpec` table, explicit `PatternContract` pre-transform validator, upstream Transform Dialect schedules, and PassManager pipelines |
| Unified AOT Compiler & Verifier CLI | [schedule-library/compile_mlir.py](schedule-library/compile_mlir.py), [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh), [schedule-library/verify_schedule_library.sh](schedule-library/verify_schedule_library.sh) | `build`, `verify`, `manifest`, and `abi-header` subcommands with `-v/--verbose` diagnostics |
| Domain Payload Generators & Static Fixtures | [schedule-library/generators/](schedule-library/generators/), [schedule-library/payloads/](schedule-library/payloads/) | `vdW`, `XC/LibXC`, `PBE`, `PW/FFT`, reusable `Linalg`, specialized `OT`, `Core` PPL, and `TargetSpec`-aware `Grid` generators + 4 conceptual `.mlir` fixtures |
| CMake Integration & C++20 Bridges | [CMakeLists.txt](CMakeLists.txt), [csrc/](csrc/) | Opt-in `cp2k::mlir_pilot` library (`vdW`, `XC/PBE`, `Grid`, `PW` bridges + shared RAII runtime & SIMD transpose) |
| Standalone Legality & Accuracy Suites | [scripts/run_legality_tests.sh](scripts/run_legality_tests.sh), [tests/](tests/) | ASan + UBSan (`detect_leaks=1`) numerical parity & adjointness tests for Regions 2–8 (incl. RKS ray-space XC, PBE, Linalg/OT, and Core PPL kernels) |

## Runtime Attribution Switches

Single binary, zero rebuilds:
- `CP2K_MLIR_PW=0|1` (default `1`): Region 5 distributed FFT/PW pipeline & MLIR real/complex pack-unpack/`i*G` kernels (`CP2K_MLIR_PW_HALF=0|1`, `CP2K_MLIR_PW_RAY_XC=0|1`, `CP2K_MLIR_PW_RSPW=0|1`)
- `CP2K_MLIR_GRID=0|1|7|11|12|14` (default `1`=`7` all stages): Region 4 Grid Collocate/Integrate MLIR pipeline (`0` = CP2K native fallback)
- `CP2K_MLIR_XC=0|1` (default `1`): Region 3 GPW XC GGA real-space/G-space + MLIR LibXC (`LDA_C_PW`, `GGA_X_OPTB86B_VDW`) pipeline (`0` = direct LibXC / baseline fallback)
- `CP2K_MLIR_VDW=0|1` (default `1`): Consolidated non-local vdW pipeline (MLIR `q0`, MLIR `vdW_energy_half`, persistent workspace, Hybrid `K=2` + 3-dir batched `div_hpot`; `0` = portable fallback)
- `CP2K_VDW_PERSIST_WS=0|1`, `CP2K_VDW_PERSIST_THETAS=0|1`, `CP2K_VDW_BATCH=1|2` (**default `2`**)

## Historical Research Reports & Archive

Completed research phase reports are preserved for provenance; historical benchmark scripts have been archived under [archive/](archive/) (see [archive/README.md](archive/README.md) — **do not use archived scripts as active entry points**).

| Phase / Milestone | Report / Artifact |
|---|---|
| MLIR Python Bindings Infrastructure Modernization & Hardening | [mlir-python-report.md](mlir-python-report.md), [benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt) |
| Post-Region 5 Systematic Modernization (`-6,226 LOC`, `-85.6%` Handwritten SIMD) | [modernization-report.md](modernization-report.md), [benchmarks/modernization_prodscale_raw.txt](benchmarks/modernization_prodscale_raw.txt) |
| Region 5 — Distributed FFT/PW Pipeline & Hybrid vdW (`K=2`) | [region5-pw-fft-report.md](region5-pw-fft-report.md), [benchmarks/region5_pw_prodscale_raw.txt](benchmarks/region5_pw_prodscale_raw.txt) |
| Region 4 — Grid Collocate/Integrate (`src/grid/cpu/`) | [region4-grid-report.md](region4-grid-report.md) |
| Region 3 — GPW XC GGA Real-Space & G-Space Pipeline | [region3-xc-report.md](region3-xc-report.md) |
| Region 2A + 2B — Consolidated vdW Pipeline & Consolidation Audit | [region2-report.md](region2-report.md), [consolidation-and-next-hotspot.md](consolidation-and-next-hotspot.md) |
| Phase 0–5 & Schedule Library Feasibility Study | [compiler-baseline.md](compiler-baseline.md), [hotspot-report.md](hotspot-report.md), [design.md](design.md), [benchmark-report.md](benchmark-report.md), [schedule-library-study.md](schedule-library-study.md), [vdw-lifecycle-analysis.md](vdw-lifecycle-analysis.md) |
| Archived Historical Benchmark Scripts | [archive/README.md](archive/README.md), [archive/scripts/](archive/scripts/) |
