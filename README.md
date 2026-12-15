# CP2K — My Own Fork

This is my fork of [CP2K v2026.2](https://github.com/cp2k/cp2k/tree/v2026.2).
It includes a [TRIC optimizer](plugins/tric/README.md) rewritten and extended for
CP2K, plus [cp2k-dev](docs/development/cp2k-dev.md) for incremental builds and
change-aware testing.

[Build from source](#getting-started) · [Develop and test](#development-workflow) ·
[Documentation](#documentation)

## What's different

| Area | What changes in this fork |
| --- | --- |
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

### Build CP2K

Prepare the dependencies described in [INSTALL.md](INSTALL.md). The MPI example
below uses CMake 3.24 or newer, Ninja, OpenMP-capable Fortran, C and C++ compilers,
MPI, BLAS, LAPACK, ScaLAPACK and an MPI-enabled DBCSR 2.9 or newer.
If DBCSR is outside the default search path, add its installation prefix to
`CMAKE_PREFIX_PATH` before configuring.

```shell
cmake -S . -B build -G Ninja \
  -DCP2K_USE_MPI=ON -DCP2K_USE_DBCSR_CONFIG=ON
cmake --build build --target cp2k-bin
build/bin/cp2k.psmp --version
```

## Development workflow

Run [tools/cp2k-dev](tools/cp2k-dev) with Python 3.11+ on POSIX and a configured
CMake build. It discovers the build directory and MPI launcher, builds selected targets
and tests the build tree directly. It does not install binaries or clear the
CMake cache. Set `CP2K_DEV_BUILD_DIR` to select a different build directory.

On a clean checkout, preview and run a Quickstep smoke test:

```shell
tools/cp2k-dev status
tools/cp2k-dev plan --domain scf --level quick
tools/cp2k-dev test scf --level quick
```

After editing source files, let Git changes determine which tests to run:

```shell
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
skip compilation and physics tests. On a topic branch, use `--base` to include
committed changes since the merge base:

```shell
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
are tested before publication on `main`, the only published branch.

For reproducible results, record the Git revision, build options, MPI ranks and
OpenMP threads alongside the input files. The [regression harness](tests/do_regtest.py)
and [test registry](tests/TEST_DIRS) are available for broader validation.

## Documentation

- [Installation and dependencies](INSTALL.md) · [CP2K input reference](https://manual.cp2k.org/)
- [Development guide](DEVELOP.md) · [Engineering knowledge handbook](docs/development/engineering-knowledge-handbook.md)
- [Incremental development and testing](docs/development/cp2k-dev.md) · [MLIR pilot & compiler infrastructure](experimental/mlir-pilot/README.md)

## License and citation

CP2K is distributed under the [GNU GPL v2 or later](LICENSE).
See also the [plugin's third-party notices](plugins/tric/THIRD_PARTY.md).

When publishing results, cite the [CP2K paper](https://doi.org/10.1063/5.0007045)
and the method-specific references listed in the CP2K output. Identify this fork
and the exact commit used for your calculations.
