# Build System, Incremental Compilation, & Developer Experience

Technical reference for CP2K's build-performance architecture, orthogonal configuration model, dependency reuse across environments, and lightweight GitHub Actions CI.

> **Scope boundaries**: This fork retains **single-target AOT compilation** and **hardware-specific local builds** alongside dependency binary caches (Spack buildcaches, Pixi lockfiles, CI dependency caches) and compiler/AOT caches (`ccache`/`sccache`, `CP2K_MLIR_CACHE_DIR`). Prebuilt CP2K binary distribution, kernel multiversioning, runtime ISA dispatch, and JIT compilation are intentionally deferred.

## 1. Measured Build-Performance Baseline & Improvements

Measured on Linux x86-64 (AMD Ryzen 9 9950X 16c/32t, 46 GiB RAM, GCC 14.2 / GFortran 13.3, CMake 3.28.3, Ninja 1.11.1, `ccache` 4.9.1, `mold` 2.30.0, MLIR 20.1.7) against `build/cp2k` (`RelWithDebInfo`, `CP2K_USE_MPI=ON`, `CP2K_USE_MLIR=ON`, `CP2K_USE_TRIC=ON`, `BUILD_SHARED_LIBS=ON`):

| Developer Workflow (`ninja -j 8 cp2k-bin`) | Before | After | Speedup / Reduction | Root Cause Resolved |
| --- | ---: | ---: | ---: | --- |
| **Fortran body edit** (`src/qs_ot.F`) | `1.253s` (`9` steps) | **`0.651s` (`7` steps)** | **`1.92×`** | Direct Fortran bypasses `fypp`; `mold` link; `CMAKE_LINK_DEPENDS_NO_SHARED` skips `cp2k.psmp` relink. |
| **High-fan-out Fortran body edit** (`src/base/kinds.F`, `1,304` dependents) | `0.908s` (`9` steps) | **`0.288s` (`7` steps)** | **`3.15×`** | `0` downstream `.F` cascade via Ninja `Fortran.dd` (`restat = 1`) + gfortran `.mod` stability; `mold` link + direct Fortran. |
| **C++ subsystem edit** (`src/ot/ot_minimizer.cpp`) | `0.869s` (`5` steps) | **`0.276s` (`4` steps)** | **`3.15×`** | `mold` cuts `libcp2k.so` (`185 MiB`) link `0.69s → 0.16s` (`4.3×`), parent RSS `524 MiB → 7.5 MiB`. |
| **Single MLIR generator edit** (`gen_ot_payloads.py`) | `2.128s` (`18` steps) | **`0.556s` (`6` steps)** | **`3.83×`** | Per-payload AOT rules (`1/12` modules), content-stable `cp2k_mlir_kernels_abi.h` (`0/11` C++ recompiles), `mold` link. |
| **Clean build `fypp` invocations** | `1,331` (`51.7s` CPU) | **`78` (`~5s` CPU)** | **`-94.1%` launches** | `CP2K_FYPP_SKIP_PLAIN=ON` compiles the `1,241` plain `.F` sources + `14` programs directly; Ninja order-only barrier shrinks `17×`. |
| **MLIR AOT cache hit** (`CP2K_MLIR_CACHE_DIR`, 2 payloads) | `0.413s` (miss) | **`0.187s` (`2/2` hit)** | **`2.2×`** | Content-addressed `.o` cache keyed by LLVM version, target, `-mcpu`, verified input MLIR, and schedule IR. |
| **No-op incremental build** | `0.048s` | **`0.042s–0.047s`** | **`0` extra steps** | Stamp + `restat = 1` keeps ABI header checks clean across subsequent builds. |

### Observed Compilation Bottlenecks & Memory Peaks

- **Critical-path Fortran compile units** (`.ninja_log` & `/usr/bin/time -v`): `eri_mme_lattice_summation.F` (`13.0s`, `716 MiB` RSS + `4.3s` fypp), `commutator_rpnl.F` (`7.8s`, `490 MiB` RSS), `rpa_im_time_force_types.F` (`9.6s`), `hfx_ri_kp.F` (`6.4s`), `qs_vcd_ao.F` (`5.6s`).
- **Fortran `.mod` interface fan-out** (`Fortran.dd`: `1,312` modules, `19,539` edges): `kinds.mod` (`1,304` transitive), `machine.mod` (`1,296`), `base_hooks.mod` (`1,294`), `mathconstants.mod` (`1,133`), `message_passing.mod` (`1,125`). Implementation-only edits incur **zero** cascade under Ninja + gfortran (and under classic AOCC flang via `tools/build_utils/flang-mod.py`); avoid changing public module interfaces in these roots unnecessarily.
- **Compiler caching scope**: `ccache`/`sccache` is auto-enabled for **C/C++** (and CUDA) only. Fortran is intentionally excluded because `ccache` does not reliably cache Fortran `.mod` side outputs.

---

## 2. Orthogonal Configuration Model (No Preset Sprawl)

Configuration dimensions remain orthogonal—reusing native CMake options and existing `tools/cp2k-dev.toml` build profiles rather than duplicating overlapping preset matrices:

| Dimension | Native CMake / CLI Controls | Default Behavior |
| --- | --- | --- |
| **Optimization / Sanitizers** | `CMAKE_BUILD_TYPE` (`Release`, `RelWithDebInfo`, `Debug`, `Generic`) or `cp2k-dev --build-profile release\|debug\|sanitize\|profile` | Profiles inherit dependencies, MLIR, linker, and feature flags from the primary build while stripping conflicting `local.args` build-type overrides. |
| **Linker** | `CP2K_LINKER=auto\|default\|mold\|lld\|gold\|bfd` (in `cmake/BuildPerformance.cmake`) | `auto` selects `mold` → `lld` when both C++ and Fortran drivers support `-fuse-ld=...`, respecting explicit user `CMAKE_LINKER_TYPE` or `-fuse-ld=`. |
| **Compiler Cache** | `CP2K_COMPILER_CACHE=auto\|ON\|OFF` | `auto` enables `ccache`/`sccache` for C/C++ when `CMAKE_{C,CXX}_COMPILER_LAUNCHER` and `CCACHE_DISABLE` are unset. |
| **Fortran / Dependency Graph** | `CP2K_FYPP_SKIP_PLAIN=ON\|OFF`, `CP2K_OPTIMIZE_DEPENDENCIES=ON\|OFF`, `CP2K_LINK_DEPENDS_NO_SHARED=ON\|OFF` | All `ON` by default; `CP2K_FYPP_SKIP_PLAIN` routes only files containing `#:`, `$:`, `@:`, `${`, `@{`, or leading `#!` through `fypp`. |
| **Resource-Aware Ninja Pools** | `CP2K_LINK_JOBS=auto\|<N>\|0`, `CP2K_COMPILE_JOBS=0\|<N>` | `CP2K_LINK_JOBS=auto` caps concurrent links to `1` (<16 GiB RAM) or `2` (>=16 GiB) via `CMAKE_JOB_POOLS`. |
| **MLIR AOT & Caching** | `CP2K_USE_MLIR=OFF\|ON`, `CP2K_MLIR_TARGET=auto\|x86_avx512\|x86_avx2\|arm_sve`, `CP2K_MLIR_MCPU=""` (or `native` for workstation tuning), `CP2K_MLIR_CACHE_DIR` | Single-target AOT (`OFF` default); when `ON`, compiles only dirty payloads in parallel under Ninja and preserves `cp2k_mlir_kernels_abi.h` mtime when declarations are unchanged. |

---

## 3. Dependency Discovery & Reuse Across Environments

`tools/cp2k-dev doctor` (read-only) and `tools/cp2k-dev configure` reuse installed dependencies automatically in priority order:

1. **Workstations & multi-worktree spaces**: Discovers `CP2K_DEPS_DIR`, worktree-sibling `../deps`, optional `<workspace>/deps`, system `pkg-config` / multiarch libraries (`OpenBLAS`, `FFTW3`, `ScaLAPACK`, `OpenMPI`), and external `<workspace>/dependencies/mlir-20-python`. Automatically resolves split GNU toolchains (e.g. `gcc-14` + `gfortran-13` → coherent `gcc-13`/`g++-13`/`gfortran-13`). For hardware-specific local workstation builds, pass `--build-type Release --mlir-mcpu native`.
2. **Spack & Binary Caches**: Use `./make_cp2k.sh --use_externals --use_cache folder` (or `minio`) to reuse system packages and persist compiled Spack buildcaches across rebuilds (`SPACK_CACHE`). Active `SPACK_ENV` views (`$SPACK_ENV/.spack-env/view`) are discovered automatically by `cp2k-dev doctor` and `cp2k-dev configure`.
3. **HPC Environment Modules**: Loaded `module` paths (`CMAKE_PREFIX_PATH`, `PKG_CONFIG_PATH`, `MKLROOT`, `FFTW_ROOT`, `DBCSR_ROOT`, `LIBXC_ROOT`, `EBROOT*`) are detected automatically without modifying user environments. For heterogeneous clusters, specify `-DCP2K_MLIR_TARGET=x86_avx2` (portable `x86-64-v3`) or target the compute-node ISA explicitly (see [mlir/toolchain/README.md](../../mlir/toolchain/README.md)).
4. **Pixi MLIR Environment**: Provision once outside git worktrees via `tools/cp2k-dev configure --setup-mlir` (wraps `pixi install --locked` on [mlir/toolchain/pixi.toml](../../mlir/toolchain/pixi.toml)); active `$CONDA_PREFIX` / `$PIXI_PROJECT_ROOT` environments are also auto-discovered by `mlir/CMakeLists.txt`.
5. **Minimal CI Dependencies**: Ubuntu 24.04 apt provides `gcc-13`/`g++-13`/`gfortran-13`, `cmake`, `ninja-build`, `ccache`, `mold`, OpenMPI, OpenBLAS, ScaLAPACK, and FFTW3; [tools/ci/ensure_ci_deps.sh](../../tools/ci/ensure_ci_deps.sh) builds only `DBCSR 2.10.0` (`>= 2.9` required) and `Libxc 7.0.0` (`>= 7.0` required) once into a cacheable prefix.

---

## 4. Change-Aware GitHub Actions CI

| Workflow | Trigger | Behavior & Resource Guardrails |
| --- | --- | --- |
| [ci.yml](../../.github/workflows/ci.yml) | `push` / `pull_request` (`dev`, `main`) | `cancel-in-progress: true` per PR/branch. Stage 1 runs `tools/cp2k-dev plan --level quick --json` (~15s). Docs-only PRs skip all builds; CLI/CI edits run only `tools-and-hygiene`; MLIR edits run `mlir-verify` (`64/64` + ASan/UBSan legality suites); source edits run `cp2k-quick` with cached DBCSR/Libxc, `ccache`, `mold`, `-j 4`, `CP2K_LINK_JOBS=1`, `CP2K_COMPILE_JOBS=4`. |
| [extended-validation.yml](../../.github/workflows/extended-validation.yml) | `workflow_dispatch` *(opt-in)* | On-demand `check`/`verify` tiers across `Release`/`RelWithDebInfo`/`Debug`/`Generic` and `CP2K_USE_MLIR=ON|OFF`. |
