# Incremental Development CLI (`tools/cp2k-dev`)

`tools/cp2k-dev` is a host-neutral, Python-stdlib CLI (with modular diagnostics/setup helpers in `tools/cp2k_dev_lib/`) for environment diagnostics, orthogonal CMake configuration, incremental builds, local installation, change-aware regression testing, reusable on-demand build profiles, declarative benchmarking, and lightweight profiling.

`cp2k-dev` never silently clears existing CMake caches or rebuilds external dependencies such as DBCSR or Libxc. See [docs/development/developer-build-guide.md](developer-build-guide.md) for the measured build-performance baseline, orthogonal CMake build-performance controls, and change-aware CI workflows.

## Prerequisites

- Python 3.11+ on POSIX (standard library only, including `fcntl` and `tomllib`)
- A configured CMake build directory (`CMakeCache.txt` + `build.ninja` or `Makefile`)
- `cmake`, plus `ctest` when running standalone CTest targets (for example `plugins/tric`)
- Native CP2K regression harness (`tests/do_regtest.py`)

## Configuration & Worktree Discovery

`tools/cp2k-dev` works standalone in any single checkout and also supports
multi-worktree workspaces with an optional external `shared/` directory
(`shared/baselines/`, `shared/datasets/`, optional `shared/benchmarks/` overrides):

1. **Configuration precedence** (highest to lowest):
   1. CLI flags (`-j`, `--ranks`, `--threads`, `--maxtasks`, `--level`, `--base`, `--env`)
   2. Environment variables (`CMAKE_BUILD_PARALLEL_LEVEL`, `CP2K_DEV_BUILD_DIR`, `CP2K_DEV_CACHE_DIR`, `CP2K_DEV_MPIEXEC`, `CP2K_DEV_REPO`, `CP2K_DEV_SHARED_DIR`)
   3. Optional worktree-local `../cp2k-dev.local.toml` (disable with `--no-local-config`)
   4. Version-controlled project defaults in [tools/cp2k-dev.toml](../../tools/cp2k-dev.toml)
   5. Conservative built-in fallbacks (`max_auto_build_jobs = 8`, `max_auto_test_maxtasks = 4`)
2. **Build directory**: `--build-dir`, then `CP2K_DEV_BUILD_DIR`, then
   `../build/cp2k`, `../build`, and `./build` (preferring a configured build
   whose `CMAKE_HOME_DIRECTORY` matches the current checkout).
3. **Binary extension & MPI launcher**: inferred from `CMakeCache.txt`
   (`CP2K_USE_MPI`, `CMAKE_BUILD_TYPE`, `MPIEXEC_EXECUTABLE` / `MPI_HOME`) to
   avoid mixing incompatible MPI implementations. Serial builds require no MPI
   launcher.
4. **Locking (no daemon)**:
   - Builds acquire an exclusive POSIX `flock` (`LOCK_EX`) on
     `<build-parent>/local.lock` (or `<build-dir>/.cp2k-dev.lock`).
   - Tests acquire a shared build lock (`LOCK_SH`) plus exclusive CTest and
     regtest scratch locks. All locks fail fast (exit code `4`) unless
     `--wait-resource` / `--wait-lock` is passed.
   - `status` and `plan` are strictly read-only and never create lock, scratch,
     or cache files.

## Commands

| Command | Mutates build? | Purpose |
| --- | --- | --- |
| `tools/cp2k-dev doctor` | No | Read-only environment diagnostics: inherited compilers (`CC`/`CXX`/`FC`/`PATH`), `cmake`/`ninja`/`mold`/`ccache`, active environment context, MLIR Python availability, RAM-aware parallelism, and non-fatal `[ADVISE]` hints (BLAS/OpenMP oversubscription, `OMP_PROC_BIND`/`OMP_STACKSIZE`, ELPA/LIBXSMM/FFTW3, `CP2K_MLIR_MCPU`) (`--json`). |
| `tools/cp2k-dev configure` | Yes | Thin CMake configure wrapper over inherited environment, build profiles, and explicit feature/compiler overrides (`--profile`, `--build-type`, `--mpi`, `--fftw`, `--libxc`, `--tric`, `--mlir`, optional `--setup-mlir`, `--reconfigure`, `--dry-run`). |
| `tools/cp2k-dev install` | Yes | Build (optional `--skip-build`), run `cmake --install`, and verify installed `cp2k.<ext> --version`. |
| `tools/cp2k-dev status` | No | Show worktree, config, git changes, build tree, MPI launcher, locks, cache, and binaries (`--json`). |
| `tools/cp2k-dev plan` | No | Show change routing, build targets, runnable/skipped tests, and exact commands (`--level`, `--base`, `--domain`, `--files`, `--json`). |
| `tools/cp2k-dev build` | Yes | Incrementally build needed or explicit `--target` / `--domain` targets (`--list-profiles`). |
| `tools/cp2k-dev quick` | Yes | **L0 lightweight** change-aware build and test (working-tree changes by default; pass `--base <ref>` for branch diffs). |
| `tools/cp2k-dev check` | Yes | **L1 focused** change-aware build and full domain suites. |
| `tools/cp2k-dev verify` | Yes | **L2 expanded** change-aware build, extended suites, and related domains. |
| `tools/cp2k-dev test <target...>` | Yes | Run named domain(s) (`vdw`, `mlir`, `grid`, `fft`, `xc`, `fm`, `tric`, `scf`, `implicit`, `cdft`, `motion`, `core`, `tools`) or exact `tests/TEST_DIRS` / `UNIT/<name>` batches. |
| `tools/cp2k-dev run <input.inp>` | Optional | Universal CP2K runner (auto binary, MPI launcher, `CP2K_DATA_DIR`, worktree `tmp/runs/`, exact command echo). |
| `tools/cp2k-dev bench [<profile>]` | Optional | Declarative benchmarks from [tools/benchmarks/](../../tools/benchmarks/README.md) (`--list`, `--baselines`, `--level`, `--compare`, `--baseline`, `--save-baseline`). |
| `tools/cp2k-dev compare <A> <B>` | No | Offline comparison of saved benchmark results or baselines (provenance, comparability, `\|dE\|`, speedup). |
| `tools/cp2k-dev profile <input.inp>` | Optional | Lightweight profiler (`--tool timings\|time\|perf-stat\|perf-record`; diagnostic-only `memcheck\|callgrind\|cachegrind` for minimal reproducers). |

## Reusable On-Demand Build Profiles

Use `--build-profile <name>` on `build`, `quick`, `check`, `verify`, `test`,
`run`, `bench`, or `profile`. Profiles are configured lazily into persistent
sibling build directories (`<build-dir>-<profile>`) inheriting dependencies,
MLIR settings, linker/cache options, and feature flags from the primary build
tree (`CMakeCache.txt` + `local.args`, stripping conflicting build-type-specific
overrides when switching profiles) without disturbing the default build:

| Profile | Purpose |
| --- | --- |
| `release` | Optimized release build (`Release`) for development and performance testing. |
| `debug` | Debug symbols, assertions, and Fortran runtime checks (`-fcheck=bounds,recursion`). |
| `sanitize` | ASan + UBSan (~2× overhead; sets `ASAN_OPTIONS`/`UBSAN_OPTIONS`; MLIR AOT objects require separate LLVM sanitizer instrumentation). |
| `profile` | Release optimization (`-O3`) with debug symbols and frame pointers (`-g -fno-omit-frame-pointer`). |

List configured vs. on-demand profiles with `tools/cp2k-dev build --list-profiles`.

## Change Routing & Safety Rules

Routing rules and domain suites are declaratively configured in
[tools/cp2k-dev.toml](../../tools/cp2k-dev.toml):

- **Docs-only changes** (`README.md`, `AGENTS.md`, `DEVELOP.md`, `docs/**`,
  `mlir/**/*.md`, `tools/**/*.md`, etc., excluding `CMakeLists.txt`):
  skip compilation and physics tests cleanly.
- **Test-input-only changes** (`tests/**`): reuse existing binaries when present.
- **Subsystems**: `mlir/**` → `mlir`, `src/ot/**` → `scf`,
  `src/pw/**` → `fft`, `src/xc/**` → `xc`, `src/grid/**` → `grid`,
  `src/fm/**` → `fm`, `src/qs_dispersion_*` → `vdw`, `plugins/tric/**` → `tric`,
  `tools/{cp2k-dev*,test_cp2k_dev.py,benchmarks/**}` → `tools`, and unmatched
  source/build changes conservatively fall back to `core`.
- **No silent false-pass**: clean trees without an explicit `--base <ref>` (or opt-in `git.auto_base_mode = "clean-only"`) exit `2`;
  all-skipped selections print every skip reason and exit `3`; CMake, CTest, and
  regtest failures propagate non-zero exit codes.

## Test Result Cache (`cp2k-dev-test-cache-v2`) & `--keepalive`

- Caches **passing** test results only (never failures, timeouts, all-skipped,
  docs-only, or benchmarks) in `--cache-dir`, `CP2K_DEV_CACHE_DIR`,
  `../cache/cp2k-dev/test-cache`, `<build-dir>/.cp2k-dev-cache` (out-of-tree
  only), or `<tmpdir>/cp2k-dev-cache/<slug>`.
- Hashes source identity, build/binaries/shared libraries, test inputs, `data/`,
  execution options, and runtime environment variables (`CP2K_MLIR_*`, all
  `CP2K_*` except `CP2K_DEV_*`, `DBM_MULTIPLY_*`, `LIBXSMM_*`, `OMP_*`, GPU
  visibility variables) so toggling runtime backends always partitions cache keys.
- Control via `--no-cache` and `--refresh-cache`.
- `--keepalive` defaults conservatively to off and is forwarded to
  `tests/do_regtest.py` only on compatible multi-input batches.

## Common Examples

```shell
# Environment diagnostics & thin CMake configure
tools/cp2k-dev doctor
tools/cp2k-dev configure --mpi --fftw --libxc --tric --dry-run
tools/cp2k-dev configure --build-type Release --mpi --fftw --libxc --tric --mlir --setup-mlir

# Read-only status and change-aware plan
tools/cp2k-dev status
tools/cp2k-dev plan --base main --level check

# Local installation & binary verification
tools/cp2k-dev install --prefix ../install

# Focused domain verification and on-demand sanitizer profile
tools/cp2k-dev test vdw xc grid scf tric --level quick
tools/cp2k-dev --build-profile sanitize test scf --level quick

# Universal CP2K run (isolated in tmp/runs/)
tools/cp2k-dev run my_case.inp --ranks 4 --threads 1 --env CP2K_MLIR_VDW=1

# Declarative benchmarks & interleaved A/B runtime comparison
tools/cp2k-dev bench --list
tools/cp2k-dev bench vdw --compare CP2K_MLIR_VDW=0,1 --repeats 3

# Profiling (CP2K internal timers by default; /usr/bin/time -v with --tool time)
tools/cp2k-dev profile tools/benchmarks/inputs/vdw-quick.inp --ranks 2 --top 20

# Automated CLI self-tests
python3 tools/test_cp2k_dev.py
```
