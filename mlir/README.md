# CP2K MLIR AOT Compiler & Accelerated Subsystems

Opt-in MLIR AOT compiler infrastructure (`-DCP2K_USE_MLIR=OFF` by default) paired with modern C++20 computational subsystems for **nonlocal vdW**, **GPW XC/PBE**, **realspace Grid**, **distributed PW/FFT**, **SCF/OT**, and **Core pseudopotentials**.

- **MLIR Python Bindings AOT Stack** (`mlir/schedule-library/`): target-agnostic `tensor`/`linalg` payloads, shared FP64 transcendental math, upstream Transform Dialect schedules validated by pre-transform `PatternContract` checks, and an IR-derived C ABI header (`cp2k_mlir_kernels_abi.h`) compiled AOT into native object libraries.
- **Production C++20 Subsystems** (`src/{common,ot,pw,xc,aobasis}/`): clean `ISO_C_BINDING` / C ABI boundaries, with active `vdW` and `Grid` bridges in `mlir/csrc/`. Zero Python or LLVM/MLIR runtime dependencies in `cp2k.psmp` or `libcp2k.so`.

## Toolchain Setup

Tested combination: `python 3.12.*`, `mlir-python-bindings 20.1.7`, and `mlir 20.1.7` (also compatible with host Ubuntu LLVM/MLIR `20.1.2`; see [toolchain/README.md](toolchain/README.md)).

```bash
# Provision once outside git worktrees (auto-discovered by CMake and scripts)
mkdir -p <cp2k-root>/dependencies/mlir-20-python
cp mlir/toolchain/pixi.toml mlir/toolchain/pixi.lock \
   <cp2k-root>/dependencies/mlir-20-python/
pixi install --locked --manifest-path <cp2k-root>/dependencies/mlir-20-python/pixi.toml
```

Explicit overrides: `MLIR_PYTHON=/path/to/python3`, `MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin` (or `-DCP2K_MLIR_PYTHON=...`, `-DCP2K_MLIR_TOOLCHAIN_BIN=...` in CMake).

## Build, Verification, & Test Commands

Standalone scripts default to worktree-local `tmp/` scratch paths (gitignored via `/tmp/` in `.gitignore`) to avoid multi-worktree collisions:

```bash
# AOT compile all MLIR object libraries + cp2k_mlir_kernels_abi.h (TARGET=auto, portable ISA default)
./mlir/scripts/build_mlir_kernels.sh tmp/mlir-ir

# Verify full multi-target matrix (x86_avx512/x86-64-v4, x86_avx2/x86-64-v3, arm_sve/+sve, sm_80 PTX)
./mlir/schedule-library/verify_schedule_library.sh tmp/mlir-verify

# Run standalone ASan + UBSan (+ MPI for OT) legality and 113-bit quad-precision math suites
./mlir/scripts/run_legality_tests.sh

# Build CP2K with MLIR enabled (portable host-detected target; add -DCP2K_MLIR_MCPU=native for workstation tuning)
cmake -S . -B <build_dir> -DCP2K_USE_MLIR=ON
cmake --build <build_dir> --target cp2k-bin -j 16
```

For HPC clusters and cross-compilation target selection, see [toolchain/README.md](toolchain/README.md). For full CP2K builds, regression tests, and benchmarks, use [tools/cp2k-dev](../docs/development/cp2k-dev.md).

## Directory Layout

| Component | Path | Responsibility |
| --- | --- | --- |
| Payload Registry & ABI Generator | [schedule-library/registry.py](schedule-library/registry.py), [schedule-library/abi.py](schedule-library/abi.py) | Single `PayloadSpec` source of truth driving AOT `.o` builds, multi-target verification, CMake `manifest`, and `cp2k_mlir_kernels_abi.h`. |
| Toolchain Discovery & Lockfile | [schedule-library/toolchain.py](schedule-library/toolchain.py), [schedule-library/_find_mlir_python.sh](schedule-library/_find_mlir_python.sh), [toolchain/pixi.toml](toolchain/pixi.toml), [toolchain/pixi.lock](toolchain/pixi.lock) | Host-neutral, prefix-coherent `{mlir-translate, opt, llc}` and Python bindings discovery. |
| IR & FP64 Math Builders | [schedule-library/mlir_ir.py](schedule-library/mlir_ir.py), [schedule-library/mlir_math_ops.py](schedule-library/mlir_math_ops.py) | Thin upstream `mlir.ir` helpers (`ConstPool`, `emit_func`, `emit_generic`, `emit_matmul`) and zero-libm FP64 `cbrt`/`log`/`log1p`/`exp`/`expm1`/`pow`/Taylor primitives. |
| Schedules & Contracts | [schedule-library/schedules.py](schedule-library/schedules.py) | `TargetSpec` definitions, pre-transform `PatternContract` validation (`cp2k.pattern`/`cp2k.role`), Transform Dialect schedules, and PassManager pipelines. |
| Compiler & Verifier CLI | [schedule-library/compile_mlir.py](schedule-library/compile_mlir.py), [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh), [schedule-library/verify_schedule_library.sh](schedule-library/verify_schedule_library.sh) | `build`, `verify`, `manifest`, and `abi-header` subcommands with `-v/--verbose` diagnostics. |
| Payload Generators & Fixtures | [schedule-library/generators/](schedule-library/generators/), [schedule-library/payloads/](schedule-library/payloads/) | `vdW`, `XC/LibXC`, `PBE`, `PW/FFT`, `Linalg`, `OT`, `Core` PPL, and `Grid` generators plus 4 static `.mlir` test fixtures. |
| Production C++20 Subsystems | `src/common/`, `src/ot/`, `src/pw/`, `src/xc/`, `src/aobasis/` | Header-only HPC runtime, opt-in MPI wrapper, 1D row-slab SCF/OT, Half-Z PW/FFT/Ray-XC, XC/PBE, and portable Core PPL/PPNL. |
| CMake Integration & Bridges | [CMakeLists.txt](CMakeLists.txt), [csrc/](csrc/) | Opt-in `cp2k::mlir` target (`cp2k_mlir_codegen`, AOT `.o` modules, `vdW` & `Grid` bridges, `PUBLIC` generated ABI header). |
| Standalone Verification Suites | [scripts/run_legality_tests.sh](scripts/run_legality_tests.sh), [tests/](tests/) | ASan + UBSan (`-Wall -Wextra -Werror`) parity, adjointness, OT MPI, and 113-bit `__float128` + finite-difference accuracy tests. |

## Runtime Attribution Switches

Single binary, no rebuild required (`1` = enabled by default when built with `-DCP2K_USE_MLIR=ON`, `0` = native CP2K fallback):

- `CP2K_MLIR_CORE=0|1`: Core pseudopotentials (8-wide MLIR + C++20 `Vec8` Obara–Saika PPL and factorized PPNL forces)
- `CP2K_MLIR_OT=0|1`: Persistent 1D row-slab SCF/OT/preconditioner engine (`CP2K_MLIR_OT_HOTELLING=0|1`, `CP2K_MLIR_OT_DM=0|1`)
- `CP2K_MLIR_PW=0|1`: Distributed FFT/PW pipeline, Half-Z R2C/C2R ray-space RKS XC grad/div, and fast `pw_axpy` (`CP2K_MLIR_PW_HALF=0|1`, `CP2K_MLIR_PW_RAY_XC=0|1`, `CP2K_MLIR_PW_RSPW=0|1`)
- `CP2K_MLIR_GRID=0|1|7|11|12|14`: Realspace Grid collocate/integrate pipeline (`1`=`7` enables all stages)
- `CP2K_MLIR_XC=0|1`: GPW XC GGA real-space/G-space, MLIR LibXC (`LDA_C_PW`, `GGA_X_OPTB86B_VDW`), and built-in PBE RKS/UKS
- `CP2K_MLIR_VDW=0|1`: Nonlocal vdW pipeline (`q0`, `vdW_energy_half`, persistent workspace, hybrid `K=2` LUT, batched 3-dir `div_hpot`)
- `CP2K_VDW_PERSIST_WS=0|1`, `CP2K_VDW_PERSIST_THETAS=0|1`, `CP2K_VDW_BATCH=1|2` (**default `2`**)
- `CP2K_MLIR_DIAG=0|1` (**default `0`**): Print per-subsystem dispatch/fallback percentages and tracked workspace peak memory at `cp2k_finalize` (zero hot-path overhead when `0`)
- `CP2K_MLIR_MEM_STATS=0|1` (**default `0`**): Print tracked workspace peak/live MiB summary at `cp2k_finalize` without enabling dispatch counters

See [docs/development/feature-coverage.md](../docs/development/feature-coverage.md) for the complete accelerated vs. fallback coverage matrix (or run `python3 mlir/schedule-library/compile_mlir.py coverage`).

## Technical Reports & Experimental Evidence

`mlir/benchmarks/` stores recorded experimental measurements and verification logs (distinct from upstream workloads in `benchmarks/` and executable `cp2k-dev` profiles in `tools/benchmarks/`).

| Topic | Report / Data |
| --- | --- |
| **Production-Scale Benchmarks & Profiling** | [reports/baseline-benchmarks.md](reports/baseline-benchmarks.md) · [benchmarks/baseline_prodscale_results.json](benchmarks/baseline_prodscale_results.json) |
| **FP64 Transcendental Math & Regularization** | [reports/numerical-math-accuracy.md](reports/numerical-math-accuracy.md) · [tests/test_math_accuracy.cpp](tests/test_math_accuracy.cpp) |
| **OT Numerical Stability & Memory Architecture** | [reports/ot-numerical-modernization.md](reports/ot-numerical-modernization.md) · [reports/architecture-and-roadmap.md](reports/architecture-and-roadmap.md) |
| **MLIR Python Compiler & Schedule Library** | [reports/mlir-python-compiler.md](reports/mlir-python-compiler.md) · [reports/schedule-library-study.md](reports/schedule-library-study.md) · [benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt) |
| **SCF/OT, PBE/Ray-XC, & Core PP Study** | [reports/scf-xc-core-optimization.md](reports/scf-xc-core-optimization.md) · [benchmarks/scf_xc_core_prodscale_results.json](benchmarks/scf_xc_core_prodscale_results.json) |
| **Archived Subsystem Studies** | [simd-modernization.md](reports/archive/simd-modernization.md), [pw-distributed-fft.md](reports/archive/pw-distributed-fft.md), [grid-collocate-integrate.md](reports/archive/grid-collocate-integrate.md), [xc-gga-pipeline.md](reports/archive/xc-gga-pipeline.md), [vdw-ray-pipeline.md](reports/archive/vdw-ray-pipeline.md), [vdw-consolidation.md](reports/archive/vdw-consolidation.md), [vdw-lifecycle-analysis.md](reports/archive/vdw-lifecycle-analysis.md), [vdw-initial-benchmarks.md](reports/archive/vdw-initial-benchmarks.md), [hotspot-analysis.md](reports/archive/hotspot-analysis.md) |
