# CP2K Development Guide

Engineering practices for this research-oriented CP2K fork. Consult relevant sections selectively rather than treating this document as a procedural checklist.

**Documentation map:** [AGENTS.md](AGENTS.md) holds durable principles and workspace guardrails · [DEVELOP.md](DEVELOP.md) *(this file)* covers architecture, numerical contracts, compiler infrastructure, performance engineering, and validation · [docs/development/engineering-knowledge-handbook.md](docs/development/engineering-knowledge-handbook.md) documents subsystem boundaries, numerical formulations, empirical hardware trade-offs, benchmarks, and open problems · [docs/development/developer-build-guide.md](docs/development/developer-build-guide.md) covers build performance, incremental compilation, dependency reuse, and CI · [docs/development/cp2k-dev.md](docs/development/cp2k-dev.md) documents the development CLI · [mlir/README.md](mlir/README.md) and `mlir/reports/` cover MLIR entry points and technical reports.

## Architecture & Code Modernization

Modernize incrementally alongside optimization so maintainability improves without disruptive rewrites:

- Follow the [Library-First Charter](#library-first-charter--gpu-ready-separations): mature libraries first, portable modern C++20/Fortran next, MLIR AOT only where measured gains justify it.
- Gradually migrate suitable Fortran computational regions across clean ABI boundaries (`ISO_C_BINDING` / thin C shims) while preserving effective existing Fortran.
- Modernize algorithms, data structures, memory management, and interfaces together—leverage modern C++ (RAII, `std::span`, templates, compile-time specialization) for cohesive module-level improvements rather than mechanical line-by-line Fortran translation.
- **Library-ready subsystem boundaries**: Keep core C++ numerical/HPC modules free of CP2K-specific types, magic Fortran enum integers, 1-based indexing, DBCSR block layouts, and `MPI_Comm_f2c` assumptions; isolate CP2K/Fortran translation inside thin `*_c_api.cpp` adapters. Inject external callbacks/fallbacks and avoid cross-subsystem dependencies on private AOT kernel symbols. Trivial 1D elementwise/BLAS-1 streams (scale, AXPBY, pack/unpack, `i*G`, dot partials) stay portable `__restrict__` C++ loops next to their caller (explicit `std::fma` for fixed contraction); reserve MLIR payloads for kernels the schedule library actually improves (transposes, fused strips, contractions, transcendental math).
- **Runtime isolation & mandatory AOT build hygiene**: Keep shared HPC utilities (`src/common/cp2k_hpc_runtime.hpp`) free of third-party headers (`<mpi.h>`, `<fftw3.h>`) and isolate optional MPI wrappers in `src/common/cp2k_hpc_mpi.hpp`. MLIR AOT compilation (`mlir/`) is a mandatory build-time dependency with zero runtime Python/LLVM dependency in compiled CP2K binaries; keep `CP2K_MLIR_TARGET` / `CP2K_MLIR_MCPU` / `CP2K_MLIR_PYTHON` configurable across all supported targets (CPU: `x86_avx512`, `x86_avx2`, `x86_generic`, VL-agnostic `arm_sve`, `aarch64_neon`; codegen-verified GPU: `nvidia_gpu`, `amd_gpu`). See [engineering-knowledge-handbook.md](docs/development/engineering-knowledge-handbook.md) §1 for the current subsystem map and ownership table.
- **Host-neutral development tooling**: Keep development tooling host-neutral and environment-manager-agnostic. Consume configured environments through standard interfaces and delegate dependency resolution to established build and package-management tools.

| Layer | Primary Responsibility |
| --- | --- |
| **Fortran** | Existing physics framework, high-level drivers, unmigrated modules |
| **C** | Thin ABI boundaries, low-level interfaces, specialized microkernels |
| **C++** | New algorithms, data structures, resource management, module orchestration |
| **MLIR** | Mathematical operators, fusion, scheduling, cross-hardware codegen |
| **Intrinsics / Assembly** | Profiling-verified critical hotspots only |

## Library-First Charter & GPU-Ready Separations

> The best GPU-ready architecture is a CPU architecture that is already clean.

Choose the implementation tier by evidence, in this order:

1. **Mature libraries first**: BLAS/LAPACK, ScaLAPACK/ELPA, DBCSR/DBM, FFTW3, LibXC, LIBXSMM, and CP2K's own solvers own their domains (e.g. OT preconditioner inverses are built by ScaLAPACK/DBCSR and only imported read-only into `src/ot/`). When a build or run leaves a mature library or flag unused, **advise the user instead of writing a fallback library**: configure-time summary (`cmake/PerformanceAdvisories.cmake`), `tools/cp2k-dev doctor` (`[ADVISE]` lines for BLAS/OpenMP oversubscription, `OMP_PROC_BIND`/`OMP_STACKSIZE`, ELPA/LIBXSMM/FFTW3, `CP2K_MLIR_MCPU`), and rank-0 `MLIR| Advice:` / `GLOBAL| Advice:` lines on the CP2K output unit (never stderr, never on hot paths).
2. **Portable C++20 / Fortran** for simple 1D elementwise/BLAS-1 loops, short irregular recurrences, and orchestration (no manual tiling of trivial loops into fixed-size MLIR memrefs).
3. **MLIR AOT** only for the four proven domains—XC/PBE functionals, nonlocal vdW, PW transposes/fused strips, realspace Grid collocate/integrate—plus the frozen `core_ppl_aux_tile8` and dynamic-length `ot_p2m_b_row` math kernels: `11` production payloads, `72` IR-derived ABI symbols, `0` `_tile64`/`_b8` fixed-tile public symbols, verified on `7` targets (`x86_avx512`, `x86_avx2`, `x86_generic`, VL-agnostic `arm_sve`, `aarch64_neon`, `nvidia_gpu` via NVVM/PTX, `amd_gpu` via ROCDL/AMDGCN covering AMD Instinct and HYGON DCU).

**Frozen math library, no universal zero-`libm` rule**: `mlir_math_ops.py` (`467 LOC`) is frozen for fused kernels where it is measured faster. Under CP2K's strict FP model (`-ffast-math` is rejected in `src/environment.F`), GCC 14 emits no `libmvec` vector calls, so fused MLIR transcendentals win by `3.8×`–`6.9×`; for non-fused, general-purpose transcendentals use `libm`/the compiler unless profiling proves a gap.

**Six GPU-ready separations** (each must already pay off on CPU):

| # | Separation | Contract |
| --- | --- | --- |
| 1 | **Mathematical semantics vs. execution size** | Payloads define the math once; tile sizes, vector widths, fusion, and GPU block/thread mapping live in schedules (no duplicated `if is_gpu:` formulas, no fixed-tile public ABI). |
| 2 | **Stateless BLAS-like kernel ABI** | `(int64_t n/shape, pointers, strides)` with explicit read/write roles; kernels contain zero OpenMP, MPI, heap allocation, or host callbacks; no `device_id`/`stream`/`backend` parameters. |
| 3 | **Data layout contracts** | Lightweight POD layout descriptors (XYZ vs. ZYX vs. Half-Z ray vs. 1D row slab) on existing CP2K types (`pw_type`, `rs_grid_type`, `dbcsr_type`, `vdw_r2c_plan_type`); no generic tensor class. |
| 4 | **Caller-owned workspace** | PW plan leases, vdW `workspace_bytes` query with plan-owned scratch, OT session scratch preallocated once at session creation: zero heap allocation in steady-state SCF steps. |
| 5 | **Execution boundaries** | Init-time resource and eligibility decisions agreed collectively → stateless local math → explicit MPI collectives; an active accelerated session that fails aborts instead of silently falling back on stale state. |
| 6 | **Multi-vendor compiler lowering** | Target selection in `mlir/schedule-library/{toolchain,schedules}.py` (NVVM, ROCDL, VL-agnostic SVE) with no runtime abstraction layer. |

**Explicitly deferred** (do not build speculatively): GPU backend class hierarchies, generic tensor runtimes, CPU/GPU task schedulers, VRAM eviction engines, Future/Promise or runtime graph-JIT/autotuning frameworks, and CUDA/HIP compatibility layers duplicating [src/offload/](src/offload/) (reuse it when GPU execution lands). CPU hot paths stay free of virtual dispatch, reference counting, and metadata parsing.

## Numerical Accuracy & Stability Policy

Scientific correctness is evaluated against mathematics and physics, not bit-for-bit reproduction of legacy artifacts:

- **Independent mathematical references**: Validate new or refactored algorithms against independent references—analytic solutions, extended-precision/reference implementations, finite-difference force/stress checks, conservation laws, physical symmetries, and basis/grid convergence—rather than reproducing upstream numerical quirks, unguarded cancellation, or platform-dependent rounding.
- **Benign rounding vs. regressions & physical regularizations**: Floating-point reassociation, FMA contraction, or improved summation order may legitimately change trailing digits. Compare against physically meaningful tolerances per observable (total energy, dispersion energy, atomic forces, stress, SCF convergence) and verify energy–force consistency. Separate intentional physical regularizations (e.g., integrable-singularity density clamps or table floors) from FP64 arithmetic defects, and diagnose preconditioner or solver iteration differences at tight converged tolerances before altering valid algorithms.
- **Explicit stability guards**: Prevent catastrophic cancellation, near-zero divisions, index/size integer overflow (`int64_t` for global grid/buffer arithmetic), boundary/Nyquist edge-case errors, and ill-conditioned linear algebra:
  - *Iterative matrix inverses, matrix functions, & eigensolvers*: evaluate explicit matrix residuals and divergence guards rather than open-loop scalar recurrences; avoid symmetric/uniform start-vector blind spots; verify truncation bounds for both values and derivatives; and choose direct vs. iterative solvers via cost and conditioning gates rather than fixed iteration counts.
  - *Small linear systems & subspaces*: equilibrate poorly scaled saddle/normal systems, guard against $\kappa(E)^2$ conditioning breakdown with zero-squaring orthogonalized fallbacks when needed, and prefer factorized triangular solves (`potrf`/`potrs`) over explicit inverse formation (`potri`).
  - *Special functions & recurrences*: use `expm1`/`log1p` and cancellation-free factorizations near singular limits, and prefer algebraic factorizations that eliminate cancellation over unguarded auxiliary-index recurrences.
  - Current algorithm-specific formulas, bounds, and regularization contracts are maintained in [engineering-knowledge-handbook.md](docs/development/engineering-knowledge-handbook.md) §2.
- **Document divergences**: When a change improves numerical accuracy or intentionally diverges from an upstream CP2K reference artifact, record the mathematical justification, independent verification, and tolerances in the relevant technical document or commit message.

## Compiler & MLIR Infrastructure

- Separate mathematical semantics from execution strategies (Payloads / Transforms / Pipelines / Targets) so optimizations remain reusable across kernels and hardware.
- **MLIR Python bindings AOT stack** (`mlir/schedule-library/`):
  - **Single payload registry & IR-derived ABI**: Register payloads once in `registry.py` (`PayloadSpec`) to drive AOT `.o` compilation, multi-target verification, CMake `manifest`, and generated `cp2k_mlir_kernels_abi.h`. Production C++ must `#include "cp2k_mlir_kernels_abi.h"` directly rather than duplicating manual `extern "C"` prototypes.
  - **Structured IR, shared math, & schedule contracts**: Construct IR via official upstream `mlir.ir` Python bindings (`mlir_ir.py`, shared FP64 math in `mlir_math_ops.py`, pre-transform `PatternContract` checks in `schedules.py`: 7 contracts, with mutually exclusive `dispatch_roles` selecting schedule variants instead of near-duplicate patterns).
  - **Portable toolchain & target selection**: Pin build-time MLIR Python bindings in `mlir/toolchain/pixi.{toml,lock}` (mandatory build-time AOT compiler, zero runtime Python/LLVM dependency in compiled CP2K binaries). Default to portable ISA baselines for the detected target (`x86_avx512`, `x86_avx2`, `x86_generic`, VL-agnostic `arm_sve`, `aarch64_neon`; GPU codegen targets `nvidia_gpu` / `amd_gpu`), with explicit target/CPU overrides for tuned workstations, HPC clusters, and cross-compilation (see [mlir/toolchain/README.md](mlir/toolchain/README.md)).
- **MLIR vs. C++20 boundary**: Use MLIR for fused elementwise chains, SIMD transcendentals, dense contractions, and masked dynamic-span kernels; keep short irregular recurrences and L1-resident factorized contractions in portable C++20 where external kernel calls or bufferization copies degrade performance.
- Prefer upstream MLIR dialects and established libraries (MPI, FFTW, ScaLAPACK, DBCSR, LIBXSMM); introduce custom dialects or hand-tuned intrinsics only when profiling proves a real hardware gap.
- Prefer AOT compilation for production integration; target CPU production while keeping NVIDIA/AMD GPU codegen verification clean without premature GPU runtime coupling (see the deferred list above).
- **Sanitizer boundary**: Compiler sanitizer flags on C/C++/Fortran targets (`--build-profile sanitize`) do not automatically instrument AOT MLIR-generated object files; when sanitizing MLIR kernels, enable sanitizer instrumentation in the LLVM lowering/codegen pipeline as well.

## Performance Engineering

- Optimize root causes and complete computational regions—data layout, memory traffic, allocations, fusion, and communication—accounting for boundary and integration costs.
- **Memory lifetimes & zero-alloc hot paths**: Release transient redistribution and work buffers as soon as their phase finishes, cache immutable plan handles and persistent metadata across repeated calls, and prefer spatial task partitioning over per-thread full-grid replication under OpenMP.
- **Evidence-driven codegen & concurrency trade-offs**: Avoid hand-written SIMD intrinsics where compiler-scheduled portable C++20 or MLIR matches or beats them; avoid external kernel dispatch on short irregular recurrences or strided indirect gathers; and evaluate tiling, batch sizes, and OpenMP parallelism under full-node MPI-dominant `16×1T` / `8×2T` concurrency (not 1-thread latency alone) so DRAM locality and RSS trade-offs are captured.
- Prioritize MPI-dominant 1T/2T execution; use 4T for secondary validation.
- Compare performance only at equivalent numerical accuracy under comparable conditions (same input hash, build type, MPI launcher, ranks/threads, and warmed FFTW wisdom where applicable).
- Reuse version-controlled benchmark profiles in [tools/benchmarks/](tools/benchmarks/README.md) (and optional workspace-shared baselines/datasets in `shared/{baselines,datasets}/`) and preserve provenance (`git_head`, build flags, hardware, energies, timings). Keep exploratory runs, scratch scripts, and profiling outputs in worktree-local `tmp/`.

## Validation & Diagnostics

Use the lowest-cost tool sufficient to answer the current technical question; keep validation proportional to risk and reserve heavy instrumentation and full production benchmarks for major changes.

| Goal | Preferred Tools |
| --- | --- |
| MLIR IR & multi-target AOT | `mlir/schedule-library/verify_schedule_library.sh` (7-target matrix incl. `nvidia_gpu`/`amd_gpu`, zero heap allocations) |
| Subsystem legality & ABI | `mlir/scripts/run_legality_tests.sh` (ASan+UBSan+MPI suites incl. 113-bit quad-precision/FD `test_math_accuracy`, `-Werror`) |
| Numerical correctness | Native unit tests, targeted CP2K regtests (`tools/cp2k-dev quick` / `check` / `test <domain>`) |
| Build & runtime configuration | `tools/cp2k-dev doctor` (`[ADVISE]` hints), CMake configure advisories, rank-0 `MLIR| Advice:` startup lines |
| Memory safety & UB | `--build-profile sanitize` (ASan + UBSan, ~2×), `--build-profile debug` (Fortran bounds/recursion checks) |
| Memory footprint | `/usr/bin/time -v` (`tools/cp2k-dev profile --tool time`) |
| Hotspots & hardware counters | CP2K internal timers (`tools/cp2k-dev profile`), `perf stat` / `perf record` (with `--build-profile profile`) |
| SIMD & microarchitecture | Assembly inspection, `llvm-mca` on isolated kernels |
| Targeted deep diagnostics | Valgrind (`memcheck`, `cachegrind` / `callgrind`, 10–100×) **only** on minimal reproducing workloads |

- When `perf` is unavailable or restricted by kernel permissions, use CP2K internal timers, `/usr/bin/time -v`, assembly inspection, or `llvm-mca` on small kernels—do not run full CP2K workloads under Valgrind/Cachegrind as a fallback.
- Use reusable on-demand build profiles (`release`, `debug`, `sanitize`, `profile`) via `tools/cp2k-dev --build-profile <name>` (configured lazily into persistent sibling build directories) and optional worktree resource budgets in `../cp2k-dev.local.toml`. See [docs/development/cp2k-dev.md](docs/development/cp2k-dev.md) for CLI details.
