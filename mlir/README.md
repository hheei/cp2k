# CP2K MLIR AOT Compiler & Accelerated Subsystems

Opt-in MLIR AOT compiler infrastructure (`-DCP2K_USE_MLIR=OFF` by default) and modern C++20 computational subsystems covering **nonlocal vdW**, **GPW XC/PBE**, **realspace Grid**, **distributed PW/FFT**, **SCF/OT**, and **Core pseudopotentials**:

- **Official MLIR Python Bindings AOT Stack** (`mlir/schedule-library/`): structured `tensor`/`linalg` payloads + reusable FP64 transcendental math + upstream Transform Dialect schedules with explicit pre-transform `PatternContract` validation + IR-derived `cp2k_mlir_kernels_abi.h` compiled AOT into 12 native object libraries (`64/64` 4-target verified).
- **Production C++20 Subsystems** (`src/{common,ot,pw,xc,aobasis}/`) + thin `ISO_C_BINDING` / C ABI boundaries, with active `vdW` and `Grid` bridges under `mlir/csrc/`.

## Active Entry Points

### 1. Reproducible Toolchain Setup (Shared External Environment)

Supported and tested combination: `python 3.12.*`, `mlir-python-bindings 20.1.7`, and `mlir 20.1.7` (also verified compatible with host Ubuntu LLVM/MLIR `20.1.2`). See [toolchain/README.md](toolchain/README.md) for details.

```bash
# Install once outside git worktrees (auto-discovered by CMake and scripts)
mkdir -p <cp2k-root>/dependencies/mlir-20-python
cp mlir/toolchain/pixi.toml mlir/toolchain/pixi.lock \
   <cp2k-root>/dependencies/mlir-20-python/
pixi install --locked --manifest-path <cp2k-root>/dependencies/mlir-20-python/pixi.toml
```

Override locations explicitly with `MLIR_PYTHON=/path/to/python3` or `MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin` (or `-DCP2K_MLIR_PYTHON=...` / `-DCP2K_MLIR_TOOLCHAIN_BIN=...` in CMake).

### 2. Build, Verify, & Test Commands

```bash
# 1. AOT compile all 12 production MLIR object libraries + cp2k_mlir_kernels_abi.h
./mlir/scripts/build_mlir_kernels.sh /tmp/cp2k-mlir-ir

# 2. Verify full 64/64 Schedule Library matrix (16 payloads x 4 targets: x86_avx512, x86_avx2, arm_sve, sm_80 PTX)
./mlir/schedule-library/verify_schedule_library.sh /tmp/cp2k-mlir-verify

# 3. Run all 10 standalone ASan + UBSan legality & 113-bit quad-precision accuracy suites (1T & 2T + OT MPI)
./mlir/scripts/run_legality_tests.sh

# 4. Build CP2K with opt-in MLIR enabled (default is OFF)
cmake -S . -B <build_dir> -DCP2K_USE_MLIR=ON
cmake --build <build_dir> --target cp2k-bin -j 16
```

For full CP2K builds, regression tests, and production-scale MPI/OpenMP benchmarks, use [tools/cp2k-dev](../docs/development/cp2k-dev.md).

### 3. Active Components

| Component | Path | Role |
| --- | --- | --- |
| Single Payload Registry & Kernel ABI Metadata | [schedule-library/registry.py](schedule-library/registry.py), [schedule-library/abi.py](schedule-library/abi.py) | Canonical `PayloadSpec` table deriving 12 AOT `.o` libraries, 64-case verify matrix, CMake `manifest`, and generated `cp2k_mlir_kernels_abi.h` (89 canonical declarations) |
| Coherent Toolchain Discovery & Pixi Lockfile | [schedule-library/toolchain.py](schedule-library/toolchain.py), [schedule-library/_find_mlir_python.sh](schedule-library/_find_mlir_python.sh), [toolchain/pixi.toml](toolchain/pixi.toml), [toolchain/pixi.lock](toolchain/pixi.lock) | Host-neutral prefix-coherent `{mlir-translate, opt, llc}` and Python bindings discovery (zero hardcoded user paths) |
| Generic IR & FP64 Math Helpers | [schedule-library/mlir_ir.py](schedule-library/mlir_ir.py), [schedule-library/mlir_math_ops.py](schedule-library/mlir_math_ops.py) | Thin upstream `mlir.ir` builders (`ConstPool`, `emit_func`, `emit_generic`, `emit_matmul`) + documented `≤ 1–2.7 ULP` FP64 `cbrt`/`log`/`log1p`/`exp`/`expm1`/`pow` & Horner `sinc`/`cos` Taylor helpers |
| Schedules, Target Specs, & Contracts | [schedule-library/schedules.py](schedule-library/schedules.py) | `TargetSpec` table, explicit `PatternContract` pre-transform validator (`cp2k.pattern`/`cp2k.role`), upstream Transform Dialect schedules, and PassManager pipelines |
| Unified AOT Compiler & Verifier CLI | [schedule-library/compile_mlir.py](schedule-library/compile_mlir.py), [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh), [schedule-library/verify_schedule_library.sh](schedule-library/verify_schedule_library.sh) | `build`, `verify`, `manifest`, and `abi-header` subcommands with `-v/--verbose` diagnostics |
| Domain Payload Generators & Static Fixtures | [schedule-library/generators/](schedule-library/generators/), [schedule-library/payloads/](schedule-library/payloads/) | `vdW`, `XC/LibXC`, `PBE` (`d1`+`d0`), `PW/FFT`, reusable `Linalg`, specialized `OT`, `Core` PPL, and `TargetSpec`-aware `Grid` generators + 4 conceptual `.mlir` fixtures |
| Production C++20 Subsystems | `src/common/`, `src/ot/`, `src/pw/`, `src/xc/`, `src/aobasis/` | Dependency-free HPC runtime (`cp2k_hpc_runtime.hpp`), opt-in MPI wrapper (`cp2k_hpc_mpi.hpp`), distributed SCF/OT (tight buffer lifecycle, closed-loop Schulz/Cholesky inversion, certified Lanczos/Taylor, nullspace/QR-DIIS), distributed PW/Half-Z FFT/Ray-XC (owns FFTW3 RAII), XC/PBE, and portable Core PPL/PPNL |
| CMake Integration & Active Bridges | [CMakeLists.txt](CMakeLists.txt), [csrc/](csrc/) | Opt-in `cp2k::mlir` target (`cp2k_mlir_codegen` + 12 `.o` + `vdW` & `Grid` bridges + `PUBLIC` generated `cp2k_mlir_kernels_abi.h`; links only optional OpenMP + `-lm`) |
| Standalone Legality & Accuracy Suites | [scripts/run_legality_tests.sh](scripts/run_legality_tests.sh), [tests/](tests/) | ASan + UBSan (`detect_leaks=1` non-MPI; MPI `1×1T`/`2×2T` for OT) numerical parity, adjointness, and 113-bit `__float128` + finite-difference accuracy (`test_math_accuracy.cpp`) tests covering vdW, XC GGA, PBE, Grid, PW/FFT, Linalg, OT, and Core PP |

## Runtime Attribution Switches

Single binary, zero rebuilds:

- `CP2K_MLIR_CORE=0|1` (default `1`): Core pseudopotentials (8-wide MLIR+C++20 `Vec8` Obara–Saika PPL + factorized PPNL forces)
- `CP2K_MLIR_OT=0|1` (default `1`): Persistent 1D row-slab SCF/OT/preconditioner engine (`CP2K_MLIR_OT_HOTELLING=0|1`, `CP2K_MLIR_OT_DM=0|1`)
- `CP2K_MLIR_PW=0|1` (default `1`): Distributed FFT/PW pipeline, Half-Z R2C/C2R ray-space RKS XC grad/div, and fast `pw_axpy` (`CP2K_MLIR_PW_HALF=0|1`, `CP2K_MLIR_PW_RAY_XC=0|1`, `CP2K_MLIR_PW_RSPW=0|1`)
- `CP2K_MLIR_GRID=0|1|7|11|12|14` (default `1`=`7` all stages): Realspace Grid collocate/integrate MLIR pipeline (`0` = CP2K native fallback)
- `CP2K_MLIR_XC=0|1` (default `1`): GPW XC GGA real-space/G-space + MLIR LibXC (`LDA_C_PW`, `GGA_X_OPTB86B_VDW`) + MLIR built-in PBE RKS/UKS (`0` = fallback)
- `CP2K_MLIR_VDW=0|1` (default `1`): Nonlocal vdW pipeline (MLIR `q0`, MLIR `vdW_energy_half`, persistent workspace, hybrid `K=2` LUT + 3-dir batched `div_hpot`; `0` = portable fallback)
- `CP2K_VDW_PERSIST_WS=0|1`, `CP2K_VDW_PERSIST_THETAS=0|1`, `CP2K_VDW_BATCH=1|2` (**default `2`**)

## Technical Reports & Experimental Evidence

Active reports live under [reports/](reports/), historical subsystem studies under [reports/archive/](reports/archive/), and raw benchmark logs/JSON under [benchmarks/](benchmarks/):

| Topic | Report / Artifact |
| --- | --- |
| **Baseline Benchmarks, Integration Audit, & Next Priorities** | [reports/baseline-benchmarks.md](reports/baseline-benchmarks.md), [benchmarks/baseline_prodscale_results.json](benchmarks/baseline_prodscale_results.json) |
| **FP64 Transcendental Math (`expm1`/`log1p`, Cancellation-Free Algebra, Physical Limits)** | [reports/numerical-math-accuracy.md](reports/numerical-math-accuracy.md), [tests/test_math_accuracy.cpp](tests/test_math_accuracy.cpp) |
| **OT Memory Lifecycle & Numerical Stability Modernization** | [reports/ot-numerical-modernization.md](reports/ot-numerical-modernization.md), [reports/architecture-and-roadmap.md](reports/architecture-and-roadmap.md) |
| **MLIR Python Bindings Compiler & Schedule Library** | [reports/mlir-python-compiler.md](reports/mlir-python-compiler.md), [reports/schedule-library-study.md](reports/schedule-library-study.md), [benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt) |
| **SCF/OT, PBE/Ray-XC, & Core PP Optimization Study** | [reports/scf-xc-core-optimization.md](reports/scf-xc-core-optimization.md), [benchmarks/scf_xc_core_prodscale_results.json](benchmarks/scf_xc_core_prodscale_results.json) |
| **Archived Per-Subsystem Studies** | [simd-modernization.md](reports/archive/simd-modernization.md), [pw-distributed-fft.md](reports/archive/pw-distributed-fft.md), [grid-collocate-integrate.md](reports/archive/grid-collocate-integrate.md), [xc-gga-pipeline.md](reports/archive/xc-gga-pipeline.md), [vdw-ray-pipeline.md](reports/archive/vdw-ray-pipeline.md), [vdw-consolidation.md](reports/archive/vdw-consolidation.md), [vdw-lifecycle-analysis.md](reports/archive/vdw-lifecycle-analysis.md), [vdw-initial-benchmarks.md](reports/archive/vdw-initial-benchmarks.md), [hotspot-analysis.md](reports/archive/hotspot-analysis.md) |
