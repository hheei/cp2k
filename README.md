# CP2K — Research Fork

Research-oriented fork of [CP2K v2026.2](https://github.com/cp2k/cp2k/tree/v2026.2) combining an opt-in [MLIR AOT compiler stack](mlir/README.md), modernized C++20 computational subsystems, an extended [TRIC geometry optimizer](plugins/tric/README.md), and the [cp2k-dev](docs/development/cp2k-dev.md) incremental build, test, and benchmark CLI.

[Build from source](#getting-started) · [Develop and test](#development-workflow) ·
[Branches and testing](#branches-and-testing) · [Documentation](#documentation)

## What's different

| Area | What changes in this fork |
| --- | --- |
| MLIR AOT compiler (`mlir/`) | Official MLIR Python bindings stack with a single payload registry, IR-derived C ABI, portable multi-target schedules (`x86_avx512`, `x86_avx2`, `x86_generic`, VL-agnostic `arm_sve`, `aarch64_neon`, `nvidia_gpu`, `amd_gpu`), and cancellation-free FP64 transcendentals (mandatory build-time AOT, zero runtime Python/MLIR dependency). |
| Modernized C++20 subsystems (`src/`) | Shared header-only HPC runtime (`src/common/`), 1D row-slab distributed OT/preconditioner solver (`src/ot/`), distributed half-spectrum PW/FFT and ray-space XC (`src/pw/`, `src/xc/`), and portable zero-intrinsic Core pseudopotentials (`src/aobasis/`). |
| TRIC optimizer (`plugins/tric/`) | Rewritten and extended Translation-Rotation-Internal-Coordinates geometry optimizer plugin. |
| Incremental workflow (`tools/cp2k-dev`) | Isolated build-timestamp/Git-revision modules, change-aware target and regtest selection, content-hashed pass caching, on-demand build profiles, declarative benchmarks (`tools/benchmarks/`), and lock-coordinated concurrent worktrees. |

## Getting started

### Downloading CP2K source code

```shell
git clone -b dev https://github.com/hheei/cp2k.git
cd cp2k
```

*(The MLIR AOT stack and modernized C++20 subsystems live on the `dev` branch; `main` tracks upstream CP2K v2026.2 + TRIC.)*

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

To enable the opt-in MLIR AOT compiler and accelerated C++20 subsystems (disabled by default; requires build-time MLIR 20 Python bindings provisioned from [mlir/toolchain/pixi.toml](mlir/toolchain/pixi.toml)):

```shell
cmake -S . -B build -G Ninja \
  -DCP2K_USE_MPI=ON -DCP2K_USE_DBCSR_CONFIG=ON
cmake --build build --target cp2k-bin
```

`CP2K_MLIR_TARGET` defaults to `auto` (detecting host ISA and emitting portable `x86-64-v4`, `x86-64-v3`, or `+sve` code). For tuned workstation or cluster builds, pass `-DCP2K_MLIR_MCPU=native` or an explicit target/CPU pair such as `-DCP2K_MLIR_TARGET=x86_avx512 -DCP2K_MLIR_MCPU=znver4` (see [mlir/toolchain/README.md](mlir/toolchain/README.md)).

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
- **`dev`**: Unified development branch integrating the MLIR AOT compiler stack, modernized C++20 subsystems, repository-versioned `tools/cp2k-dev`, and technical documentation.

Lightweight change-aware CI is defined in [.github/workflows/ci.yml](.github/workflows/ci.yml), with heavier multi-target MLIR, sanitizer, and extended regression runs opt-in via [.github/workflows/extended-validation.yml](.github/workflows/extended-validation.yml). Benchmark and experimental artifacts are separated by role: upstream workloads in `benchmarks/`, executable `cp2k-dev` benchmark profiles in [tools/benchmarks/](tools/benchmarks/README.md), and recorded experimental measurements in [mlir/benchmarks/](mlir/README.md#technical-reports--experimental-evidence).

For reproducible results, record the Git revision, build options, MPI ranks and
OpenMP threads alongside the input files. The [regression harness](tests/do_regtest.py)
and [test registry](tests/TEST_DIRS) are available for broader validation.

## Documentation

- [Installation and dependencies](INSTALL.md) · [CP2K input reference](https://manual.cp2k.org/)
- [Development guide](DEVELOP.md) · [Engineering knowledge handbook](docs/development/engineering-knowledge-handbook.md) · [Feature coverage matrix](docs/development/feature-coverage.md)
- [Incremental development and testing](docs/development/cp2k-dev.md) · [MLIR AOT compiler infrastructure](mlir/README.md) · [Diagnostic models](tools/benchmarks/diagnostic-models.md)

## License and citation

CP2K is distributed under the [GNU GPL v2 or later](LICENSE).
See also the [plugin's third-party notices](plugins/tric/THIRD_PARTY.md).

When publishing results, cite the [CP2K paper](https://doi.org/10.1063/5.0007045)
and the method-specific references listed in the CP2K output. Identify this fork
and the exact commit used for your calculations.
