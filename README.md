# CP2K — Research & Development Fork

This fork of [CP2K v2026.2](https://github.com/cp2k/cp2k/tree/v2026.2) adds a native
**TRIC optimizer** for geometry and cell relaxation and **`cp2k-dev`** for incremental
builds and change-aware testing. It is maintained independently of the
[upstream CP2K project](https://www.cp2k.org/).

**`main` is the only published branch.** Use the same source for development, CPU
and GPU builds. Choose the compiler, libraries and accelerators at configure time.

[Build from source](#getting-started) · [Use TRIC](#geometry-and-cell-optimization) ·
[Develop and test](#development-workflow) · [Documentation](#documentation)

## What's different

| Area | What changes in this fork |
| --- | --- |
| Geometry and cell optimization | Select `OPTIMIZER TRIC` and optionally define fragments by atom index. |
| Quickstep and constrained DFT | Restore the accepted electronic and constraint state after rejected TRIC trials in supported calculations. |
| Incremental compilation | Isolate build timestamps and Git revisions from the Fortran module imported by other source files. |
| Test selection | Map Git changes to CMake targets, CTest cases and CP2K regression directories. |
| Test reuse | Reuse a passing result when the source, build, inputs and execution settings match. |
| Concurrent development | Coordinate builds, CTest and regression work directories with file locks. |

## Getting started

### Downloading CP2K source code

```shell
git clone https://github.com/hheei/cp2k.git
cd cp2k
```

### Build with TRIC

Prepare the dependencies described in [INSTALL.md](INSTALL.md). The MPI example
below uses CMake 3.24 or newer, Ninja, OpenMP-capable Fortran, C and C++ compilers,
MPI, BLAS, LAPACK, ScaLAPACK and an MPI-enabled DBCSR 2.9 or newer. TRIC requires
C17. If DBCSR is outside the default search path, add its installation prefix to
`CMAKE_PREFIX_PATH` before configuring.

```shell
cmake -S . -B build -G Ninja \
  -DCP2K_USE_MPI=ON -DCP2K_USE_DBCSR_CONFIG=ON \
  -DCP2K_USE_TRIC=ON -DTRIC_BUILD_TESTS=ON
cmake --build build --target cp2k-bin test_tric_unit test_tric_golden
```

`CP2K_USE_TRIC` enables the optimizer; `TRIC_BUILD_TESTS` adds its unit and
numerical reference tests. Both are opt-in when building TRIC inside CP2K.
Use a separate build directory for each toolchain so that switching configurations
preserves existing objects and CMake caches.

### Check the build

Run the optimizer tests directly with CTest:

```shell
ctest --test-dir build/plugins/tric --output-on-failure
```

For an end-to-end check, use Python 3.11+ on POSIX with an MPI launcher available.
The following commands work on a clean checkout. The first previews the test
selection; the second runs both CTest cases and a Quickstep smoke test.

```shell
tools/cp2k-dev plan --domain tric --level quick
tools/cp2k-dev test tric --level quick
```

## Geometry and cell optimization

TRIC uses translation, rotation and internal coordinates to describe molecular
motion. In a `RUN_TYPE GEO_OPT` input, select the optimizer under `MOTION / GEO_OPT`.
For example, this fragment groups the six atoms of a water dimer into two molecules:

```text
&MOTION
  &GEO_OPT
    OPTIMIZER TRIC
    &TRIC
      &CLUSTER
        IDS 1 1 1 2 2 2
      &END CLUSTER
    &END TRIC
  &END GEO_OPT
&END MOTION
```

Omit `&CLUSTER` for automatic fragment detection. For cell relaxation, select
`OPTIMIZER TRIC` under `MOTION / CELL_OPT`. Both modes default to limited-memory
BFGS; set `HESSIAN_MODE DENSE` inside `&TRIC` for dense BFGS.

The [water dimer examples](tests/QS/regtest-tric) include both `LIST` and `IDS`
encodings. The [TRIC guide](docs/technologies/tric.md) covers step acceptance,
Quickstep state restoration, output and restrictions on electronic structure methods.

## Development workflow

Run [tools/cp2k-dev](tools/cp2k-dev) from the checkout with a configured CMake
build. It discovers the build directory and MPI launcher, builds selected targets
and tests the build tree directly. It does not install binaries or clear the
CMake cache. Set `CP2K_DEV_BUILD_DIR` to select a different build directory.

After editing source files, inspect the plan before running a focused check:

```shell
tools/cp2k-dev status
tools/cp2k-dev plan --level check
tools/cp2k-dev check
```

`status` and `plan` are read-only. Use `tools/cp2k-dev build` to compile without
testing. Each test level also builds the targets it needs.

| Level | Command | Scope |
| --- | --- | --- |
| L0 | `tools/cp2k-dev quick` | Fast feedback from selected unit tests or smoke tests. |
| L1 | `tools/cp2k-dev check` | Focused regression suites for the affected domains. |
| L2 | `tools/cp2k-dev verify` | Extended checks including related domains. |

Selection includes staged, unstaged and untracked files. Documentation-only edits
skip compilation and physics tests. On a clean checkout, name a test explicitly
or use `--base` to include committed changes since the merge base:

```shell
# Run both optimizer tests and all Quickstep TRIC regression inputs.
tools/cp2k-dev test tric --level check

# On a topic branch, validate changes relative to main with fresh results.
tools/cp2k-dev verify --base main --refresh-cache
```

### Test results and concurrency

`CACHED` identifies a reused pass. `--refresh-cache` reruns the selection and
replaces the previous pass on success. `--no-cache` bypasses reads and writes.
Failures, timeouts and entirely skipped runs are never cached.

Use `--wait-resource` to wait for a busy build or test directory. For compatible
multi-input regression suites, `--keepalive` can reuse a running CP2K process.
See the [CLI guide](docs/development/cp2k-dev.md) for the domain map, cache keys,
parallelism and lock behavior.

## Testing and upstream updates

This fork runs tests manually. Changes from [upstream](https://github.com/cp2k/cp2k)
are integrated and tested locally before publication on `main`. CPU, GPU and debug
worktrees are local build profiles, not separate releases.

For reproducible results, record the Git revision, build options, MPI ranks and
OpenMP threads alongside the input files. The [regression harness](tests/do_regtest.py)
and [test registry](tests/TEST_DIRS) are available for broader validation.

## Documentation

- [Installation and dependencies](INSTALL.md) · [CP2K input reference](https://manual.cp2k.org/)
- [TRIC optimizer](docs/technologies/tric.md) · [Standalone C library](plugins/tric/README.md)
- [Incremental development and testing](docs/development/cp2k-dev.md) · [Maintainer build profiles](docs/development/local-builds.md)

## License and citation

CP2K is distributed under the [GNU GPL v2 or later](LICENSE). The
[TRIC third-party notices](plugins/tric/THIRD_PARTY.md) describe the unresolved
geomeTRIC licensing discrepancy relevant to redistributing combined binaries.

When publishing results, cite the [CP2K paper](https://doi.org/10.1063/5.0007045)
and the method-specific references listed in the CP2K output. Identify this fork
and the exact commit used for your calculations.
