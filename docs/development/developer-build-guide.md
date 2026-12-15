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
| **Fortran / Dependency Graph** | `CP2K_FYPP_SKIP_PLAIN=ON\|OFF`, `CP2K_OPTIMIZE_DEPENDENCIES=ON\|OFF`, `CP2K_LINK_DEPENDS_NO_SHARED=ON\|OFF` | All `ON` by default; `CP2K_FYPP_SKIP_PLAIN` routes only files containing `#:`, `$:`, `@:`, `${`, `@{`, or leading `#!` through `fypp` (re-run `cmake <build-dir>` if adding a new fypp directive to a previously plain `.F` file). |
| **Resource-Aware Ninja Pools** | `CP2K_LINK_JOBS=auto\|<N>\|0`, `CP2K_COMPILE_JOBS=0\|<N>` | `CP2K_LINK_JOBS=auto` caps concurrent links to `1` (<16 GiB RAM) or `2` (>=16 GiB) via `CMAKE_JOB_POOLS`. |
| **MLIR AOT & Caching** | `CP2K_USE_MLIR=OFF\|ON`, `CP2K_MLIR_TARGET=auto\|x86_avx512\|x86_avx2\|arm_sve`, `CP2K_MLIR_MCPU=""` (or `native` for workstation tuning), `CP2K_MLIR_CACHE_DIR` | Single-target AOT (`OFF` default); when `ON`, compiles only dirty payloads in parallel under Ninja and preserves `cp2k_mlir_kernels_abi.h` mtime when declarations are unchanged. Shared `CP2K_MLIR_CACHE_DIR` is used for portable/named targets and bypassed for `-mcpu=native`. |

---

## 3. Environment Consumption & Native CMake Dependency Resolution

`tools/cp2k-dev` is environment-manager-agnostic: it consumes already-activated Pixi, Conda, Spack, or HPC module environments through standard inherited variables (`PATH`, `CC`/`CXX`/`FC`, `CMAKE_PREFIX_PATH`, `PKG_CONFIG_PATH`) without inspecting internal environment-manager layouts or auto-switching compilers. `tools/cp2k-dev doctor` is strictly diagnostic; `tools/cp2k-dev configure` is a thin CMake wrapper that defers all library resolution to native CMake `find_package()`.

1. **Workstations & multi-worktree spaces**: Inherit standard `CC`/`CXX`/`FC` and `CMAKE_PREFIX_PATH` (plus optional worktree-sibling `../deps` when present). For hardware-specific local workstation builds, pass explicit overrides as needed (e.g. `tools/cp2k-dev configure --build-type Release --mpi --fftw --libxc --tric --mlir --mlir-mcpu native`).
2. **Spack & Binary Caches**: Use `./make_cp2k.sh --use_externals --use_cache folder` (or `minio`) to reuse system packages and persist compiled Spack buildcaches (`SPACK_CACHE`), or activate an existing Spack environment (`spack env activate ...`) so `PATH` and `CMAKE_PREFIX_PATH` flow straight into CMake.
3. **HPC Environment Modules**: Load site modules (`module load ...`) as usual; CMake consumes exported compiler/library paths natively. For heterogeneous clusters, select an explicit MLIR target (`-DCP2K_MLIR_TARGET=x86_avx2` for portable `x86-64-v3`, or the compute-node ISA; see [mlir/toolchain/README.md](../../mlir/toolchain/README.md)).
4. **Pixi / Conda MLIR Environment**: Both `mlir/CMakeLists.txt` and `mlir/schedule-library/_find_mlir_python.sh` check `$MLIR_PYTHON` first, then the active `python3` on `PATH` (`import mlir.ir`) to honor any activated Pixi/Conda/Spack/module environment directly, falling back only to the optional repo-provisioned `<workspace>/dependencies/mlir-20-python` convenience location (`tools/cp2k-dev configure --mlir --setup-mlir`).
5. **Minimal CI Dependencies**: Ubuntu 24.04 apt provides `gcc-13`/`g++-13`/`gfortran-13`, `cmake`, `ninja-build`, `mold`, OpenMPI, OpenBLAS, ScaLAPACK, and FFTW3; [tools/ci/ensure_ci_deps.sh](../../tools/ci/ensure_ci_deps.sh) builds only `DBCSR 2.10.0` (`>= 2.9` required) and `Libxc 7.0.0` (`>= 7.0` required) once into a cacheable prefix passed via `--prefix-path`.

---

## 4. Change-Aware GitHub Actions CI

| Workflow | Trigger | Behavior & Resource Guardrails |
| --- | --- | --- |
| [ci.yml](../../.github/workflows/ci.yml) | `push` / `pull_request` (`dev`, `main`) | `cancel-in-progress: true` per PR/branch, consolidated into 2 jobs. Job 1 (`checks`) runs `tools/check_quality.py --base "$BASE_REF"`, coarse change classification, and CLI self-tests when `tools/` or `.github/` changed. Job 2 (`build-and-test`) runs only on code/test/MLIR changes using a single shared Pixi MLIR env: single-target (`x86_avx2`) verification of affected MLIR payloads, minimal Ubuntu deps + cached DBCSR/Libxc prefix, `mold`, `-j 4`, `CP2K_LINK_JOBS=1`, `CP2K_COMPILE_JOBS=4`, `-DTRIC_BUILD_TESTS=ON`, and `tools/cp2k-dev quick --base "$BASE_REF"` (without forcing `--smoketest` on directly modified regtest inputs and without per-SHA `ccache`/AOT cache churn). |
| [extended-validation.yml](../../.github/workflows/extended-validation.yml) | `workflow_dispatch` *(opt-in)* | On-demand full 4-target MLIR matrix + ASan/UBSan/MPI legality suites, `check`/`verify` tiers across `Release`/`RelWithDebInfo`/`Debug`/`Generic`, `CP2K_USE_MLIR=ON\|OFF`, and optional `tools/check_install_smoke.sh`. |
