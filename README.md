# CP2K — Research Fork

Research-oriented fork of [CP2K v2026.2](https://github.com/cp2k/cp2k/tree/v2026.2) combining modernized C++20 computational subsystems (zero MLIR/LLVM/Python build dependencies), an extended [TRIC geometry optimizer](plugins/tric/README.md), and the [cp2k-dev](docs/development/cp2k-dev.md) incremental build, test, and benchmark CLI.

[Build from source](#getting-started) · [Develop and test](#development-workflow) ·
[Branches and testing](#branches-and-testing) · [Documentation](#documentation)

## What's different

| Area | What changes in this fork |
| --- | --- |
| Modernized C++20 subsystems (`src/`) | Shared header-only HPC runtime (`src/common/`), strict-FP SIMD math (`src/common/cp2k_simd_math.hpp`, `-fno-math-errno`, zero `-ffast-math`), 1D row-slab distributed OT solver (`src/ot/`), factorized orthorhombic Grid (`src/grid/cpu/`), distributed half-spectrum PW/FFT and ray-space XC/PBE (`src/pw/`, `src/xc/`), nonlocal vdW (`src/qs_dispersion_nonloc_ops.{h,cpp}`), and zero-intrinsic Core pseudopotentials (`src/aobasis/`). |
| TRIC optimizer (`plugins/tric/`) | Rewritten and extended Translation-Rotation-Internal-Coordinates geometry optimizer plugin. |
| Incremental workflow (`tools/cp2k-dev`) | Isolated build-timestamp/Git-revision modules, change-aware target and regtest selection, content-hashed pass caching, on-demand build profiles, declarative benchmarks (`tools/benchmarks/`), and lock-coordinated concurrent worktrees. |

## Getting started

### Downloading CP2K source code

```shell
git clone -b dev https://github.com/hheei/cp2k.git
cd cp2k
```

*(The modernized C++20 subsystems live on the `dev` / `cpp-modernization` branches; `main` tracks upstream CP2K v2026.2 + TRIC.)*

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

For host-tuned workstation or cluster builds, pass `-DCMAKE_C_FLAGS="-march=native" -DCMAKE_CXX_FLAGS="-march=native" -DCMAKE_Fortran_FLAGS="-march=native"` (or an explicit ISA baseline such as `-march=x86-64-v3`). See [docs/development/developer-build-guide.md](docs/development/developer-build-guide.md) for fast linker (`mold`/`lld`), `ccache`, and HPC module reuse.

## Development workflow

Run [tools/cp2k-dev](tools/cp2k-dev) with Python 3.11+ on POSIX and a configured
CMake build. It discovers the build directory and MPI launcher, builds selected targets
and tests the build tree directly, without clearing an existing CMake cache. Use
`tools/cp2k-dev configure` to initialize a build tree and `tools/cp2k-dev install --prefix <dir>`
when installing binaries. Set `CP2K_DEV_BUILD_DIR` to select a different build directory.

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

## Branches and testing

Two branches are published in this fork:

- **`main`**: Tracks upstream [CP2K](https://github.com/cp2k/cp2k) (`v2026.2`) with the TRIC plugin and foundational build/test tooling.
- **`dev`**: Unified development branch integrating the modernized C++20 subsystems, repository-versioned `tools/cp2k-dev`, and technical documentation.

Lightweight change-aware CI is defined in [.github/workflows/ci.yml](.github/workflows/ci.yml), with heavier sanitizer and extended regression runs opt-in via [.github/workflows/extended-validation.yml](.github/workflows/extended-validation.yml). Benchmark artifacts are separated by role: upstream workloads in `benchmarks/`, and executable `cp2k-dev` benchmark profiles in [tools/benchmarks/](tools/benchmarks/README.md).

For reproducible results, record the Git revision, build options, MPI ranks and
OpenMP threads alongside the input files. The [regression harness](tests/do_regtest.py)
and [test registry](tests/TEST_DIRS) are available for broader validation.

## Documentation

- [Installation and dependencies](INSTALL.md) · [CP2K input reference](https://manual.cp2k.org/)
- [Development guide](DEVELOP.md) · [Engineering knowledge handbook](docs/development/engineering-knowledge-handbook.md) · [Feature coverage matrix](docs/development/feature-coverage.md)
- [Incremental development and testing](docs/development/cp2k-dev.md) · [Standalone C++20 legality tests](tools/hpc_tests/run_legality_tests.sh) · [Diagnostic models](tools/benchmarks/diagnostic-models.md)

## License and citation

CP2K is distributed under the [GNU GPL v2 or later](LICENSE).
See also the [plugin's third-party notices](plugins/tric/THIRD_PARTY.md).

When publishing results, cite the [CP2K paper](https://doi.org/10.1063/5.0007045)
and the method-specific references listed in the CP2K output. Identify this fork
and the exact commit used for your calculations.
