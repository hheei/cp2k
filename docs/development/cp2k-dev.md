# Incremental Development CLI (`tools/cp2k-dev`)

`tools/cp2k-dev` is a host-neutral, Python-stdlib CLI for incremental CP2K
development builds and change-aware testing against an existing CMake/Ninja
build tree.

It complements — and never replaces or modifies — `tools/build_utils/local-build.sh`
(or any host-specific CMake configure/install workflow). `cp2k-dev` never clears
CMake caches, never runs `cmake --install`, and never rebuilds external
dependencies such as DBCSR or Libxc.

## Prerequisites

- Python 3 (standard library only)
- A configured CMake build directory (`CMakeCache.txt` + `build.ninja` or `Makefile`)
- `cmake`, plus `ctest` when running standalone CTest targets (for example `plugins/tric`)
- Native CP2K regression harness (`tests/do_regtest.py`)

## Build Directory & MPI Discovery

`cp2k-dev` avoids host-specific paths, branch names, compilers, GPU assumptions,
or hardcoded CPU counts:

1. **Build directory**: `--build-dir`, then `CP2K_DEV_BUILD_DIR`, then
   `../build/cp2k`, `../build`, and `./build` (preferring a configured build
   whose `CMAKE_HOME_DIRECTORY` matches the current checkout).
2. **Binary extension**: inferred from `CP2K_USE_MPI` and `CMAKE_BUILD_TYPE`
   (`pdbg`, `psmp`, `sdbg`, `ssmp`), overridable via `--cp2k-version`.
3. **MPI launcher**: for MPI builds, discovered from `CMakeCache.txt`
   (`MPIEXEC_EXECUTABLE`, `MPI_HOME`, or MPI compiler sibling) to avoid mixing
   incompatible MPI implementations. Serial builds (`CP2K_USE_MPI=OFF`) require
   no MPI launcher. Override with `--mpiexec` or `CP2K_DEV_MPIEXEC` (a mismatch
   against the cached launcher emits a warning).
4. **Build locking**: before `cmake --build`, `cp2k-dev` acquires an exclusive
   `flock` on `<build-parent>/local.lock` (matching `local-build.sh`) when
   present, or `<build-dir>/.cp2k-dev.lock` otherwise. By default it fails fast
   (exit code `4`) if another build is active; pass `--wait-lock` to wait.
   `status` and `plan` are strictly read-only and never create lock files.

## Commands

| Command | Mutates build? | Purpose |
| --- | --- | --- |
| `tools/cp2k-dev status` | No | Show git changes, build configuration, MPI launcher, CTest, lock state, and binaries (`--json` supported). |
| `tools/cp2k-dev plan` | No | Show change routing, build targets, runnable/skipped tests, and exact commands (`--level`, `--base`, `--domain`, `--files`, `--json`). |
| `tools/cp2k-dev build` | Yes | Incrementally build only needed CMake targets (or explicit `--target` / `--domain`). |
| `tools/cp2k-dev quick` | Yes | **L0 lightweight** change-aware build and test (fast CTest or `--smoketest` regtests). |
| `tools/cp2k-dev check` | Yes | **L1 focused** change-aware build and full domain suites. |
| `tools/cp2k-dev verify` | Yes | **L2 expanded** change-aware build, extended suites, and related domains. |
| `tools/cp2k-dev test <target...>` | Yes | Run named domain(s) (`tric`, `vdw`, `implicit`, `cdft`, `scf`, `motion`, `core`, `tools`) or exact `tests/TEST_DIRS` / `UNIT/<name>` entries (`--level quick|check|verify`, `--no-build`). |

## Change Routing & Safety Rules

- Git analysis combines staged, unstaged, untracked files, and optional
  `--base <rev>` (`<base>...HEAD`).
- **Docs-only changes** (`docs/**`, `README.md`, `plugins/*/README.md`, etc.,
  excluding `CMakeLists.txt`): skip compilation and physics tests cleanly.
- **Test-input-only changes** (`tests/**`): reuse existing built binaries if
  already present, building only missing required targets.
- **Unmapped or core changes** (`src/**`, `CMakeLists.txt`, `cmake/**`, etc.):
  conservatively route to the `core` domain rather than skipping.
- **No silent false-pass**:
  - `quick`/`check`/`verify` on a clean tree without `--base` exits `2`
    instead of reporting success with zero tests run.
  - If all selected tests are skipped due to unmet build flags or MPI rank
    requirements, `cp2k-dev` prints every skip reason and exits `3`.
  - Any CMake, CTest, or `tests/do_regtest.py` failure propagates its non-zero
    exit code.

## Domain Map Summary

| Domain | `quick` (L0) | `check` (L1) | `verify` (L2) |
| --- | --- | --- | --- |
| `tric` | CTest `tric_unit`, `tric_golden` (+ `QS/regtest-tric --smoketest` for Fortran changes, or `UNIT/tric_unittest` if `tric_unittest.F` changed) | CTest + `UNIT/tric_unittest` + `QS/regtest-tric` | `check` + `Fist/regtest-opt` + `QS/regtest-cdft-hirshfeld` |
| `vdw` | `QS/regtest-dft-vdw-corr-1 --smoketest` | `corr-1`, `corr-3` | `corr-1..4`, `DFTB/regtest-vdw` |
| `implicit` | `QS/regtest-ps-implicit-1-1 --smoketest` | `1-1`, `2-1` | `1-1..1-3`, `2-1..2-3`, `UNIT/realspace_grid_cube_unittest` |
| `cdft` | `QS/regtest-cdft-hirshfeld --smoketest` | `cdft-1`, `cdft-hirshfeld`, `hirshfeld` | `cdft-1..3`, `cdft-hirshfeld{,-2,-3}`, `hirshfeld`, `UNIT/tric_unittest` |
| `scf` | `QS/regtest-gpw-2-1 --smoketest` | `gpw-2-1`, `ot`, `gcscf` | `gpw-2-{1,2}`, `ot`, `ot-1`, `gcscf`, `dm-ls-scf-1`, `cdft-1` |
| `motion` | `Fist/regtest-opt`, `QS/regtest-tric` (`--smoketest`) | `Fist/regtest-opt`, `QS/regtest-tric`, `UNIT/tric_unittest` | CTest TRIC + `check` + `QS/regtest-gpw-2-1` |
| `core` | CTest TRIC + lightweight unit tests + `QS/regtest-tric`, `QS/regtest-gpw-2-1` (`--smoketest`) | CTest TRIC + core unit tests + `UNIT/tric_unittest` + `QS/regtest-tric` + `QS/regtest-gpw-2-1` | `check` + `ps-implicit-1-1`, `dft-vdw-corr-1`, `cdft-hirshfeld` |
| `tools` | `tools/test_cp2k_dev.py` | `tools/test_cp2k_dev.py` | `tools/test_cp2k_dev.py` |

Edited files under any registered `tests/<dir>/` are also routed directly to
that test directory.

## Common Examples

```shell
# Inspect checkout, discovered build dir, MPI launcher, and lock state (read-only)
tools/cp2k-dev status

# Preview what check would build and run relative to main (read-only)
tools/cp2k-dev plan --base main --level check

# Run focused TRIC verification (CTest + UNIT/tric_unittest + QS/regtest-tric)
tools/cp2k-dev test tric --ranks 2 --threads 1

# Run explicit build dir and custom regtest scratch directory under /tmp
tools/cp2k-dev test implicit --build-dir /path/to/build/cp2k --workbasedir /tmp/cp2k-regtest

# Run cp2k-dev's own automated unit tests
python3 tools/test_cp2k_dev.py
```

## Phase 1 Scope & Limitations

- Phase 1 intentionally omits result caching, job/resource schedulers,
  benchmark orchestration, and release/deployment automation.
- Capability filtering reads `cp2k.<ext> --version` when built (or approximates
  flags from `CMakeCache.txt` before the first build); final authoritative
  verification is always performed by CTest and `tests/do_regtest.py`.
- `UNIT/tric_unittest` executes Quickstep CELL_OPT and CDFT rollback checks
  when `CP2K_DATA_DIR` contains `BASIS_MOLOPT` and `GTH_POTENTIALS` (supplied
  automatically by `tests/do_regtest.py`). On unoptimized (`-O1 -g`) debug
  builds this unit test takes several minutes (especially the Becke CDFT
  rollback check) and may exceed `do_regtest.py`'s default 400 s timeout at
  low core counts (`--ranks 2 --threads 1`). Use more ranks/threads (e.g.
  `--ranks 4 --threads 2`) and/or a larger `--timeout` (e.g. `600`) when
  running `UNIT/tric_unittest` on debug builds.
