# CP2K Development Guide

Engineering practices for this research-oriented CP2K fork. Consult relevant sections selectively rather than treating this document as a procedural checklist.

**Documentation map:** [AGENTS.md](AGENTS.md) holds durable principles and workspace guardrails · [DEVELOP.md](DEVELOP.md) *(this file)* covers architecture, numerical contracts, compiler & vectorization practices, performance engineering, and validation · [docs/development/engineering-knowledge-handbook.md](docs/development/engineering-knowledge-handbook.md) documents subsystem boundaries, numerical formulations, empirical hardware trade-offs, benchmarks, and open problems · [docs/development/developer-build-guide.md](docs/development/developer-build-guide.md) covers build performance, incremental compilation, dependency reuse, and CI · [docs/development/cp2k-dev.md](docs/development/cp2k-dev.md) documents the development CLI.

## Architecture & Code Modernization

Modernize incrementally alongside optimization so maintainability improves without disruptive rewrites. The codebase builds cleanly as pure modern Fortran, C, and C++20 with zero MLIR, Python build bindings, or LLVM-20 build dependencies:

- Follow the [Library-First Charter](#library-first-charter--gpu-ready-separations): mature libraries first, portable modern C++20/Fortran next, minimal intrinsics only where compiler codegen provably trails hardware.
- Gradually migrate suitable Fortran computational regions across clean ABI boundaries (`ISO_C_BINDING` / thin C shims) while preserving effective existing Fortran.
- Modernize algorithms, data structures, memory management, and interfaces together—leverage modern C++20 (RAII, `std::span`, templates, compile-time specialization) for cohesive module-level improvements rather than mechanical line-by-line Fortran translation.
- **Library-ready subsystem boundaries**: Keep core C++ numerical/HPC modules free of CP2K-specific types, magic Fortran enum integers, 1-based indexing, DBCSR block layouts, and `MPI_Comm_f2c` assumptions; isolate CP2K/Fortran translation inside thin `*_c_api.cpp` adapters. Inject external callbacks/fallbacks and keep trivial 1D elementwise/BLAS-1 streams (scale, AXPBY, pack/unpack, `i*G`, dot partials) as portable `__restrict__` C++20 loops (`std::fma` / branchless bit-selection) right beside their callers.
- **Runtime isolation & consolidated C++20 kernels**: Keep shared HPC utilities (`src/common/cp2k_hpc_runtime.hpp`) free of third-party headers (`<mpi.h>`, `<fftw3.h>`) and isolate optional MPI wrappers in `src/common/cp2k_hpc_mpi.hpp`. Standard `libm` is permitted on scalar/cold paths (and `std::sqrt` lowers directly to hardware `vsqrtpd` under `-fno-math-errno`); for hot vectorized transcendental loops where strict-FP `libm` falls back to scalar `@plt` calls, shared strict-FP (`-fno-math-errno`, no `-ffast-math`) FP64 SIMD math lives in `src/common/cp2k_simd_math.hpp`, powering consolidated C++20 compute kernels across all accelerated domains:
  - Core PP (`src/aobasis/core_ppl_integrals.cpp`)
  - SCF / OT (`src/ot/ot_linalg_kernels.hpp`)
  - Realspace Grid (`src/grid/cpu/grid_cpu_factorized.{h,cpp}`)
  - XC & PBE (`src/xc/xc_{pbe_kernels,libxc_fast}.hpp`, `src/xc/xc_{gga_ops,pbe_driver}.cpp`)
  - Nonlocal vdW (`src/qs_dispersion_nonloc_ops.{h,cpp}`)
  - PW / FFT strips & transposes (`src/pw/pw_{transpose,ray_strips}.hpp`, `src/pw/pw_fft_exec.cpp`)
  See [engineering-knowledge-handbook.md](docs/development/engineering-knowledge-handbook.md) §1 for the subsystem map and ownership table.
- **Host-neutral development tooling**: Keep development tooling host-neutral and environment-manager-agnostic. Consume configured environments through standard interfaces and delegate dependency resolution to established build and package-management tools.

| Layer | Primary Responsibility |
| --- | --- |
| **Fortran** | Existing physics framework, high-level drivers, unmigrated modules |
| **C** | Thin ABI boundaries, low-level interfaces, legacy microkernels |
| **C++20** | Algorithms, fused vector kernels (`cp2k_simd_math.hpp`), data structures, RAII resource management |
| **Intrinsics / Assembly** | Empirically verified hardware gaps only (`vpermi2pd` LUT, register transposes, SSE2 gather/scatter) |

## Library-First Charter & GPU-Ready Separations

> The best GPU-ready architecture is a CPU architecture that is already clean.

Choose the implementation tier by evidence, in this order:

1. **Mature libraries first**: BLAS/LAPACK, ScaLAPACK/ELPA, DBCSR/DBM, FFTW3, LibXC, LIBXSMM, and CP2K's own solvers own their domains (e.g. OT preconditioner inverses are built by ScaLAPACK/DBCSR and only imported read-only into `src/ot/`). When a build or run leaves a mature library or flag unused, **advise the user instead of writing a fallback library**: configure-time summary (`cmake/PerformanceAdvisories.cmake`), `tools/cp2k-dev doctor` (`[ADVISE]` lines for BLAS/OpenMP oversubscription, `OMP_PROC_BIND`/`OMP_STACKSIZE`, ELPA/LIBXSMM/FFTW3), and rank-0 `GLOBAL| Advice:` lines on the CP2K output unit (never stderr, never on hot paths).
2. **Portable C++20 / Fortran**: Streaming BLAS-1/elementwise loops, fused functionals, transcendental math (`src/common/cp2k_simd_math.hpp` with branchless `uint64_t` bit-blending `select_bits` and non-speculative `zero_if_nonfinite`), ray strips, and factorized contractions compiled natively by GCC/Clang/LLVM under `-O3 -fno-math-errno` (never `-ffast-math`).
3. **Minimal native microkernels** only where compiler codegen demonstrably lags hardware (`src/qs_dispersion_nonloc_ops.cpp` `vpermi2pd` 24-entry LUT, `src/pw/pw_transpose.hpp` register butterfly transposes, `src/pw/pw_copy_kernels.c` SSE2 gather/scatter).

**Six GPU-ready separations** (each must already pay off on CPU):

| # | Separation | Contract |
| --- | --- | --- |
| 1 | **Mathematical semantics vs. execution tiling** | Keep formulas explicit in C++20 templates/helpers; isolate tiling/strip widths (`vec8`, `tile64`, strip batches) at loop boundaries. |
| 2 | **Stateless BLAS-like kernel ABI** | `(int64_t n/shape, pointers, strides)` with explicit read/write roles; low-level kernels stay free of OpenMP/MPI/heap allocation/`device_id` state. |
| 3 | **Data layout contracts** | Lightweight POD layout descriptors (XYZ vs. ZYX vs. Half-Z ray vs. 1D row slab) on existing CP2K types (`pw_type`, `rs_grid_type`, `dbcsr_type`, `vdw_r2c_plan_type`); no generic tensor class. |
| 4 | **Caller-owned workspace** | PW plan leases, vdW `workspace_bytes` query with plan-owned scratch, OT session scratch preallocated once at session creation: zero heap allocation in steady-state SCF steps. |
| 5 | **Execution boundaries** | Init-time resource and eligibility decisions agreed collectively → stateless local math → explicit MPI collectives; an active accelerated session that fails aborts instead of silently falling back on stale state. |
| 6 | **Offload isolation** | Reuse [src/offload/](src/offload/) and vendor libraries (`cuBLAS`/`rocBLAS`/`cuFFT`/`hipFFT`) when GPU execution is targeted; zero runtime abstraction hierarchies on CPU hot paths. |

**Explicitly deferred** (do not build speculatively): GPU backend class hierarchies, generic tensor runtimes, CPU/GPU task schedulers, VRAM eviction engines, Future/Promise or runtime graph-JIT/autotuning frameworks, and CUDA/HIP compatibility layers duplicating [src/offload/](src/offload/). CPU hot paths stay free of virtual dispatch, reference counting, and metadata parsing.

## Numerical Accuracy & Stability Policy

Scientific correctness is evaluated against mathematics and physics, not bit-for-bit reproduction of legacy artifacts:

- **Independent mathematical references**: Validate new or refactored algorithms against independent references—analytic solutions, extended-precision/reference implementations, finite-difference force/stress checks, conservation laws, physical symmetries, and basis/grid convergence—rather than reproducing upstream numerical quirks, unguarded cancellation, or platform-dependent rounding.
- **Benign rounding vs. regressions & physical regularizations**: Floating-point reassociation, FMA contraction, or improved summation order may legitimately change trailing digits. Compare against physically meaningful tolerances per observable (total energy, dispersion energy, atomic forces, stress, SCF convergence) and verify energy–force consistency. Separate intentional physical regularizations (e.g., integrable-singularity density clamps or table floors) from FP64 arithmetic defects, and diagnose preconditioner or solver iteration differences at tight converged tolerances before altering valid algorithms.
- **Strict FP & explicit stability guards**: `-ffast-math` is strictly prohibited (checked at runtime in `src/environment.F`). Compile strict C++20 kernels with `-fno-math-errno` and guard against catastrophic cancellation, near-zero divisions, index/size integer overflow (`int64_t` for global grid/buffer arithmetic), boundary/Nyquist edge-case errors, `FE_INVALID`/`FE_DIVBYZERO` speculation (`zero_if_nonfinite` bitmasks), and ill-conditioned linear algebra:
  - *Iterative matrix inverses, matrix functions, & eigensolvers*: evaluate explicit matrix residuals and divergence guards rather than open-loop scalar recurrences; avoid symmetric/uniform start-vector blind spots; verify truncation bounds for both values and derivatives; and choose direct vs. iterative solvers via cost and conditioning gates rather than fixed iteration counts.
  - *Small linear systems & subspaces*: equilibrate poorly scaled saddle/normal systems, guard against $\kappa(E)^2$ conditioning breakdown with zero-squaring orthogonalized fallbacks when needed, and prefer factorized triangular solves (`potrf`/`potrs`) over explicit inverse formation (`potri`).
  - *Special functions & recurrences*: use `expm1`/`log1p` and cancellation-free factorizations near singular limits, and prefer algebraic factorizations that eliminate cancellation over unguarded auxiliary-index recurrences.
  - Current algorithm-specific formulas, bounds, and regularization contracts are maintained in [engineering-knowledge-handbook.md](docs/development/engineering-knowledge-handbook.md) §2.
- **Document divergences**: When a change improves numerical accuracy or intentionally diverges from an upstream CP2K reference artifact, record the mathematical justification, independent verification, and tolerances in the relevant technical document or commit message.

## Compiler & Vectorization Practices

- **Standard `libm` & strict-FP portable SIMD math (`src/common/cp2k_simd_math.hpp`)**: Standard `<cmath>`/`libm` is allowed on scalar/cold paths (and `std::sqrt` compiles to hardware `vsqrtpd` under `-fno-math-errno`). Only hot SIMD loops where strict-FP `libm` degrades to scalar `@plt` (`~8.5×` slower on Zen 5, and even `-ffast-math` `libmvec` trails by `~1.5×`) use `cp2k_simd_math.hpp`, which provides 8 verified <= 1–2 ULP FP64 ops (`cbrt_pos`, `log_pos`, `log1p_f64`, `exp_expm1_f64`, `exp_f64`, `expm1_f64`, `pow_m08_ge1`, `sinc_taylor_u2`/`cos_taylor_u2`) using pure `+ - * / std::fma std::sqrt std::bit_cast` (`-fno-math-errno`, zero `-ffast-math`, zero hot-loop `@plt` calls).
- **Auto-vectorization hygiene**: Use branchless `cp2k::math::select_bits` (avoiding chained `?:`/short-circuit `&&`/`||` inside hot loops so GCC 14 and Clang emit ZMM/YMM SIMD cleanly instead of GIMPLE branches or LLVM `switch` ops). When a loop emits `int8_t` edge flags alongside FP64 math, stage flags through a small `uint64_t[64]` tile buffer to keep Vectorization Factor `VF=8` instead of `VF=64` register spilling.
- **Zero-`SIGFPE` non-speculative guards**: Mask inactive/non-finite inputs at the integer bit level (`zero_if_nonfinite`, `select_bits`) prior to arithmetic rather than relying on post-op ternaries or scalar `asm volatile("+x")` barriers inside vector loops.
- **Unified sanitizer coverage**: With pure C++20/C/Fortran compilation (zero external AOT `.o` blobs), `--build-profile sanitize` instruments every kernel uniformly under ASan and UBSan.

## Performance Engineering

- Optimize root causes and complete computational regions—data layout, memory traffic, allocations, fusion, and communication—accounting for boundary and integration costs.
- **Memory lifetimes & zero-alloc hot paths**: Release transient redistribution and work buffers as soon as their phase finishes, cache immutable plan handles and persistent metadata across repeated calls, and prefer spatial task partitioning over per-thread full-grid replication under OpenMP.
- **Evidence-driven codegen & concurrency trade-offs**: Avoid hand-written SIMD intrinsics where compiler-scheduled portable C++20 matches or beats them; avoid external dispatch on short irregular recurrences or strided indirect gathers; and evaluate tiling, batch sizes, and OpenMP parallelism under full-node MPI-dominant `16×1T` / `8×2T` concurrency (not 1-thread latency alone) so DRAM locality and RSS trade-offs are captured.
- Prioritize MPI-dominant 1T/2T execution; use 4T for secondary validation.
- Compare performance only at equivalent numerical accuracy under comparable conditions (same input hash, build type, MPI launcher, ranks/threads, and warmed FFTW wisdom where applicable).
- Reuse version-controlled benchmark profiles in [tools/benchmarks/](tools/benchmarks/README.md) (and optional workspace-shared baselines/datasets in `shared/{baselines,datasets}/`) and preserve provenance (`git_head`, build flags, hardware, energies, timings). Keep exploratory runs, scratch scripts, and profiling outputs in worktree-local `tmp/`.

## Validation & Diagnostics

Use the lowest-cost tool sufficient to answer the current technical question; keep validation proportional to risk and reserve heavy instrumentation and full production benchmarks for major changes.

| Goal | Preferred Tools |
| --- | --- |
| Standalone C++20 HPC legality & ABI | [tools/hpc_tests/run_legality_tests.sh](tools/hpc_tests/run_legality_tests.sh) (ASan+UBSan+MPI suites incl. 113-bit quad-precision/FD `test_math_accuracy`, `-Werror`) |
| Numerical correctness | Native unit tests, targeted CP2K regtests (`tools/cp2k-dev quick` / `check` / `test <domain>`) |
| Build & runtime configuration | `tools/cp2k-dev doctor` (`[ADVISE]` hints), CMake configure advisories, rank-0 `GLOBAL| Advice:` startup lines |
| Memory safety & UB | `--build-profile sanitize` (ASan + UBSan, ~2×, covers all C/C++20/Fortran kernels), `--build-profile debug` (Fortran bounds/recursion checks) |
| Memory footprint | `/usr/bin/time -v` (`tools/cp2k-dev profile --tool time`) |
| Hotspots & hardware counters | CP2K internal timers (`tools/cp2k-dev profile`), `perf stat` / `perf record` (with `--build-profile profile`) |
| SIMD & microarchitecture | Assembly inspection (`-S` / `objdump -d`), `llvm-mca` on isolated kernels |
| Targeted deep diagnostics | Valgrind (`memcheck`, `cachegrind` / `callgrind`, 10–100×) **only** on minimal reproducing workloads |

- When `perf` is unavailable or restricted by kernel permissions, use CP2K internal timers, `/usr/bin/time -v`, assembly inspection, or `llvm-mca` on small kernels—do not run full CP2K workloads under Valgrind/Cachegrind as a fallback.
- Use reusable on-demand build profiles (`release`, `debug`, `sanitize`, `profile`) via `tools/cp2k-dev --build-profile <name>` (configured lazily into persistent sibling build directories) and optional worktree resource budgets in `../cp2k-dev.local.toml`. See [docs/development/cp2k-dev.md](docs/development/cp2k-dev.md) for CLI details.
