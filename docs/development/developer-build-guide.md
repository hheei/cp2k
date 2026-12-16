# Build System, Incremental Compilation, & Developer Experience

Technical reference for CP2K's build-performance architecture, orthogonal configuration model, dependency reuse across environments, and lightweight GitHub Actions CI.

> **Scope boundaries**: This fork builds natively as pure modern Fortran, C, and C++20 with zero MLIR, Python build bindings, or LLVM-20 build dependencies. It retains **single-target hardware-specific local builds** alongside dependency binary caches (Spack buildcaches, CI dependency caches) and `ccache`/`sccache`. Prebuilt binary distribution, kernel multiversioning, runtime ISA dispatch, and JIT compilation are intentionally deferred.

## 1. Measured Build-Performance Baseline & Improvements

Measured on Linux x86-64 (AMD Ryzen 9 9950X 16c/32t, 46 GiB RAM, GCC 14.2 / GFortran 13.3, CMake 3.28.3, Ninja 1.11.1, `ccache` 4.9.1, `mold` 2.30.0) against `build/cp2k` (`RelWithDebInfo`, `CP2K_USE_MPI=ON`, `CP2K_USE_TRIC=ON`, `BUILD_SHARED_LIBS=ON`):

| Developer Workflow (`ninja -j 8 cp2k-bin`) | Before | After | Speedup / Reduction | Root Cause Resolved |
| --- | ---: | ---: | ---: | --- |
| **Fortran body edit** (`src/qs_ot.F`) | `1.253s` (`9` steps) | **`0.651s` (`7` steps)** | **`1.92×`** | Direct Fortran bypasses `fypp`; `mold` link; `CMAKE_LINK_DEPENDS_NO_SHARED` skips `cp2k.psmp` relink. |
| **High-fan-out Fortran body edit** (`src/base/kinds.F`, `1,304` dependents) | `0.908s` (`9` steps) | **`0.288s` (`7` steps)** | **`3.15×`** | `0` downstream `.F` cascade via Ninja `Fortran.dd` (`restat = 1`) + gfortran `.mod` stability; `mold` link + direct Fortran. |
| **C++ subsystem edit** (`src/ot/ot_minimizer.cpp`) | `0.869s` (`5` steps) | **`0.276s` (`4` steps)** | **`3.15×`** | `mold` cuts `libcp2k.so` (`185 MiB`) link `0.69s → 0.16s` (`4.3×`), parent RSS `524 MiB → 7.5 MiB`. |
| **Clean build `fypp` invocations** | `1,331` (`51.7s` CPU) | **`78` (`~5s` CPU)** | **`-94.1%` launches** | `CP2K_FYPP_SKIP_PLAIN=ON` compiles plain `.F` sources directly; Ninja order-only barrier shrinks `17×`. |
| **No-op incremental build** | `0.048s` | **`0.042s–0.047s`** | **`0` extra steps** | `Fortran.dd` + `restat = 1` avoids redundant recompilation and relinks. |

### Observed Compilation Bottlenecks & Memory Peaks

- **Critical-path Fortran compile units** (`.ninja_log` & `/usr/bin/time -v`): `eri_mme_lattice_summation.F` (`13.0s`, `716 MiB` RSS + `4.3s` fypp), `commutator_rpnl.F` (`7.8s`, `490 MiB` RSS), `rpa_im_time_force_types.F` (`9.6s`), `hfx_ri_kp.F` (`6.4s`), `qs_vcd_ao.F` (`5.6s`).
- **Fortran `.mod` interface fan-out** (`Fortran.dd`: `1,312` modules, `19,539` edges): `kinds.mod` (`1,304` transitive), `machine.mod` (`1,296`), `base_hooks.mod` (`1,294`), `mathconstants.mod` (`1,133`), `message_passing.mod` (`1,125`). Implementation-only edits incur **zero** cascade under Ninja + gfortran (and under classic AOCC flang via `tools/build_utils/flang-mod.py`); avoid changing public module interfaces in these roots unnecessarily.
- **Compiler caching scope**: `ccache`/`sccache` is auto-enabled for **C/C++** (and CUDA) only. Fortran is intentionally excluded because `ccache` does not reliably cache Fortran `.mod` side outputs.
- **Strict-FP vectorization flags**: All C++20 SIMD math/compute kernels compile with `-fno-math-errno` (zero `-ffast-math`). Release builds under GCC enable `-march=native`; non-GNU Release builds should pass host ISA flags (`-march=native` / `-mcpu=native`) explicitly (`tools/cp2k-dev doctor` checks this).

---

## 2. Orthogonal Configuration Model (No Preset Sprawl)

Configuration dimensions remain orthogonal—reusing native CMake options and existing `tools/cp2k-dev.toml` build profiles rather than duplicating overlapping preset matrices:

| Dimension | Native CMake / CLI Controls | Default Behavior |
| --- | --- | --- |
| **Optimization / Sanitizers** | `CMAKE_BUILD_TYPE` (`Release`, `RelWithDebInfo`, `Debug`, `Generic`) or `cp2k-dev --build-profile release\|debug\|sanitize\|profile` | Profiles inherit dependencies, linker, and feature flags from the primary build while stripping conflicting `local.args` build-type overrides. |
| **Linker** | `CP2K_LINKER=auto\|default\|mold\|lld\|gold\|bfd` (in `cmake/BuildPerformance.cmake`) | `auto` selects `mold` → `lld` when both C++ and Fortran drivers support `-fuse-ld=...`, respecting explicit user `CMAKE_LINKER_TYPE` or `-fuse-ld=`. |
| **Compiler Cache** | `CP2K_COMPILER_CACHE=auto\|ON\|OFF` | `auto` enables `ccache`/`sccache` for C/C++ when `CMAKE_{C,CXX}_COMPILER_LAUNCHER` and `CCACHE_DISABLE` are unset. |
| **Fortran / Dependency Graph** | `CP2K_FYPP_SKIP_PLAIN=ON\|OFF`, `CP2K_OPTIMIZE_DEPENDENCIES=ON\|OFF`, `CP2K_LINK_DEPENDS_NO_SHARED=ON\|OFF` | All `ON` by default; `CP2K_FYPP_SKIP_PLAIN` routes only files containing `#:`, `$:`, `@:`, `${`, `@{`, or leading `#!` through `fypp` (re-run `cmake <build-dir>` if adding a new fypp directive to a previously plain `.F` file). |
| **Resource-Aware Ninja Pools** | `CP2K_LINK_JOBS=auto\|<N>\|0`, `CP2K_COMPILE_JOBS=0\|<N>` | `CP2K_LINK_JOBS=auto` caps concurrent links to `1` (<16 GiB RAM) or `2` (>=16 GiB) via `CMAKE_JOB_POOLS`. |

---

## 3. Environment Consumption & Native CMake Dependency Resolution

`tools/cp2k-dev` is environment-manager-agnostic: it consumes already-activated Conda, Pixi, Spack, or HPC module environments through standard inherited variables (`PATH`, `CC`/`CXX`/`FC`, `CMAKE_PREFIX_PATH`, `PKG_CONFIG_PATH`) without inspecting internal environment-manager layouts or auto-switching compilers. `tools/cp2k-dev doctor` is strictly diagnostic; `tools/cp2k-dev configure` is a thin CMake wrapper that defers all library resolution to native CMake `find_package()`.

1. **Workstations & multi-worktree spaces**: Inherit standard `CC`/`CXX`/`FC` and `CMAKE_PREFIX_PATH` (plus optional worktree-sibling `../deps` when present). Example: `tools/cp2k-dev configure --build-type Release --mpi --fftw --libxc --tric`.
2. **Spack & Binary Caches**: Use `./make_cp2k.sh --use_externals --use_cache folder` (or `minio`) to reuse system packages and persist compiled Spack buildcaches (`SPACK_CACHE`), or activate an existing Spack environment (`spack env activate ...`) so `PATH` and `CMAKE_PREFIX_PATH` flow straight into CMake.
3. **HPC Environment Modules**: Load site modules (`module load ...`) as usual; CMake consumes exported compiler/library paths natively with standard compiler optimization flags (e.g. `-march=x86-64-v3` on heterogeneous clusters).
4. **Minimal CI Dependencies**: Ubuntu 24.04 apt provides `gcc`/`g++`/`gfortran`, `cmake`, `ninja-build`, `mold`, OpenMPI, OpenBLAS, ScaLAPACK, and FFTW3; [tools/ci/ensure_ci_deps.sh](../../tools/ci/ensure_ci_deps.sh) builds only `DBCSR 2.10.0` (`>= 2.9` required) and `Libxc 7.0.0` (`>= 7.0` required) once into a cacheable prefix passed via `--prefix-path`.

---

## 4. Change-Aware GitHub Actions CI

| Workflow | Trigger | Behavior & Resource Guardrails |
| --- | --- | --- |
| [ci.yml](../../.github/workflows/ci.yml) | `push` / `pull_request` (`dev`, `main`) | `cancel-in-progress: true` per PR/branch, consolidated into 2 jobs. Job 1 (`checks`) runs `tools/check_quality.py --base "$BASE_REF"`, coarse change classification, and CLI self-tests when `tools/` or `.github/` changed. Job 2 (`build-and-test`) runs on code/test changes with minimal Ubuntu deps + cached DBCSR/Libxc prefix, `mold`, `-j 4`, `CP2K_LINK_JOBS=1`, `CP2K_COMPILE_JOBS=4`, `-DTRIC_BUILD_TESTS=ON`, and `tools/cp2k-dev quick --base "$BASE_REF"` (without forcing `--smoketest` on directly modified regtest inputs and without per-SHA `ccache` churn). |
| [extended-validation.yml](../../.github/workflows/extended-validation.yml) | `workflow_dispatch` *(opt-in)* | On-demand standalone ASan+UBSan+MPI legality suites ([tools/hpc_tests/run_legality_tests.sh](../../tools/hpc_tests/run_legality_tests.sh)), `check`/`verify` tiers across `Release`/`RelWithDebInfo`/`Debug`/`Generic`, and optional `tools/check_install_smoke.sh`. |
