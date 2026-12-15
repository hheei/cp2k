# CP2K Development Guide

Engineering practices for this research-oriented CP2K fork. Consult relevant sections selectively rather than treating this document as a procedural checklist.

**Documentation split:** [AGENTS.md](AGENTS.md) holds durable principles and workspace guardrails · [DEVELOP.md](DEVELOP.md) *(this file)* covers actionable architecture, numerical, compiler, performance, and validation practices · [docs/development/engineering-knowledge-handbook.md](docs/development/engineering-knowledge-handbook.md) synthesizes cross-round subsystem maps, mathematical contracts, failed-approach lessons, representative benchmarks, and remaining debt · [docs/development/cp2k-dev.md](docs/development/cp2k-dev.md) documents the development CLI · [experimental/mlir-pilot/README.md](experimental/mlir-pilot/README.md) and `experimental/mlir-pilot/*-report.md` retain active MLIR CLI entry points and original milestone provenance.

## Architecture & Code Modernization

Modernize incrementally alongside optimization so maintainability improves without disruptive rewrites:

- Prefer modern C/C++ and MLIR for new computational implementations and substantial refactoring.
- Gradually migrate suitable Fortran computational regions across clean ABI boundaries (`ISO_C_BINDING` / thin C shims) while preserving effective existing Fortran.
- Modernize algorithms, data structures, memory management, and interfaces together—leverage modern C++ (RAII, `std::span`, templates, compile-time specialization) for cohesive module-level improvements rather than mechanical line-by-line Fortran translation.
- **Library-ready subsystem boundaries**: Keep core C++ numerical/HPC modules free of CP2K-specific types, magic Fortran enum integers, 1-based indexing, DBCSR block layouts, and `MPI_Comm_f2c` assumptions; isolate CP2K/Fortran translation inside thin `*_c_api.cpp` adapters. Inject external callbacks/fallbacks (e.g., LibXC, AOT MLIR kernels) and never let one subsystem depend on another subsystem's private AOT kernel symbols (place shared vector primitives in `linalg_kernels`). Enforce boundaries with internal CMake targets before considering external packaging.
- **Unified runtime & subsystem ownership**:
  - `src/common/cp2k_hpc_runtime.hpp` is 100% third-party-header-free C++20 (`CachedEnvFlag`, `parse_env_int`, `parallel_range`, `parallel_tile`, `AlignedBuf<T>`, weak-symbol `OpenBlasSingleThreadGuard`; never include `<fftw3.h>` or `<mpi.h>` here).
  - `src/common/cp2k_hpc_mpi.hpp` (`MpiComm`, with serial fallback when `!__parallel`) is opt-in for distributed subsystems (currently `src/ot/`).
  - Production C++20 subsystems live in `src/ot/`, `src/pw/` (owns FFTW3 RAII under `CP2K_PW_HAVE_FFTW_THREADS`), `src/xc/`, and `src/aobasis/` (portable zero-intrinsic C++20 `Vec8` VRR/HRR + factorized PPNL), with active `vdW` and `Grid` bridges in `experimental/mlir-pilot/csrc/`.
  - Keep `-DCP2K_USE_MLIR_PILOT=OFF` (the default) building cleanly with zero Python/MLIR dependencies and zero warnings; expose single-binary runtime attribution switches (`CP2K_MLIR_{CORE,OT,PW,GRID,XC,VDW}=0|1`) backed by lock-free `CachedEnvFlag`.

| Layer | Primary Responsibility |
| --- | --- |
| **Fortran** | Existing physics framework, high-level drivers, unmigrated modules |
| **C** | Thin ABI boundaries, low-level interfaces, specialized microkernels |
| **C++** | New algorithms, data structures, resource management, module orchestration |
| **MLIR** | Mathematical operators, fusion, scheduling, cross-hardware codegen |
| **Intrinsics / Assembly** | Profiling-verified critical hotspots only |

## Numerical Accuracy & Stability Policy

Scientific correctness is evaluated against mathematics and physics, not bit-for-bit reproduction of legacy artifacts:

- **Independent mathematical references**: Validate new or refactored algorithms against independent references—analytic solutions, extended-precision/reference implementations, finite-difference force/stress checks, conservation laws, physical symmetries, and basis/grid convergence—rather than reproducing upstream numerical quirks, unguarded cancellation, or platform-dependent rounding.
- **Benign rounding vs. regressions & physical regularizations**: Floating-point reassociation, FMA contraction, or improved summation order may legitimately change trailing digits. Compare against physically meaningful tolerances per observable (total energy, dispersion energy, atomic forces, stress, SCF convergence) and verify energy–force consistency. Separate intentional physical regularizations (e.g., integrable-singularity density clamps or table floors) from FP64 arithmetic defects, and diagnose preconditioner/inversion regtest differences at tight converged tolerances (`EPS_SCF <= 1e-9`) before altering valid algorithms.
- **Explicit stability guards**: Prevent catastrophic cancellation, near-zero divisions, index/size integer overflow (`int64_t` for global grid/buffer arithmetic), boundary/Nyquist edge-case errors, and ill-conditioned linear algebra:
  - *Iterative matrix inverses & eigensolvers* (Hotelling/Schulz, Arnoldi, Lanczos): never rely on open-loop scalar recurrences or uncertified Rayleigh quotients from symmetric/uniform start vectors. Certify actual matrix residuals with unconditional upper bounds ($\|I - XA\|_2 \le \min(\|R\|_F, \sqrt{\|R\|_1 \|R\|_\infty})$, not RMS $/ \sqrt{n}$), check Ritz residuals $h_{k+1,k}|e_k^T y|$ and imaginary parts, enforce rigorous PSD norm bounds ($\max(d_{\max}, \|P\|_F/\sqrt{k}) \le \lambda_{\max}(P) \le \min(\|P\|_1, \|P\|_F)$), check joint value + gradient Taylor remainders ($\max(x^{N+1}, (N+1)x^{N+1/2})/(2N+2)!$ with monotonicity guard $x < (2N+3)(2N+4)$), and select direct Cholesky vs. iterative Schulz using a distributed FLOP/bandwidth/latency cost model and spectral quality gates rather than fixed iteration thresholds.
  - *Small linear systems & subspaces* (DIIS, projections): preserve weighted energy-metric DIIS ($B_{ij} = \Delta s^2 \langle g_i, P g_j \rangle$) via diagonal equilibration and Householder nullspace projection ($M = Z^T \tilde{B} Z$ with rank-revealing eigensolve), falling back automatically to zero-squaring distributed QR-DIIS on error differences when normal equations hit the FP64 conditioning floor; store Cholesky factors (`potrf`) and apply triangular solves (`potrs`) instead of forming explicit inverses (`potri`).
  - *Special functions & recurrences* (XC, vdW, Gaussian integrals): use `expm1`/`log1p` and cancellation-free factorizations (e.g., $(1-\chi)(1+\chi)(1+\chi^2)$) near singular limits; avoid applying $1/r$-style auxiliary-index recurrences where exact Gaussian factorization removes cancellation.
- **Document divergences**: When a change improves numerical accuracy or intentionally diverges from an upstream CP2K reference artifact, record the mathematical justification, independent verification, and tolerances in the relevant technical document or commit message.

## Compiler & MLIR Infrastructure

- Separate mathematical semantics from execution strategies (Payloads / Transforms / Pipelines / Targets) so optimizations remain reusable across kernels and hardware.
- **MLIR Python bindings AOT stack** (`experimental/mlir-pilot/schedule-library/`):
  - **Single payload registry & IR-derived ABI**: Register payloads once in `registry.py` (`PayloadSpec`) to drive AOT `.o` compilation, the 4-target verification matrix (`verify_schedule_library.sh`), CMake `manifest`, and generated `cp2k_mlir_kernels_abi.h`. Production C++ must `#include "cp2k_mlir_kernels_abi.h"` directly with `static_assert` tile/batch guards—do not duplicate manual `extern "C"` prototypes or maintain transitional ELF aliases.
  - **Structured IR, shared math, & schedule contracts**: Construct IR via official upstream `mlir.ir` Python bindings (`mlir_ir.py`, shared FP64 transcendentals in `mlir_math_ops.py`, and pre-transform `PatternContract` validation in `schedules.py`). Keep cross-subsystem vector primitives in `linalg_kernels` (`linalg_*`).
  - **Reproducible build-time toolchain**: Pin Python + MLIR bindings in `experimental/mlir-pilot/toolchain/pixi.{toml,lock}` (provisioned once outside worktrees under `<cp2k-root>/dependencies/mlir-20-python`, resolved with prefix coherence via `toolchain.py`; zero runtime Python dependency in `cp2k.psmp`).
- **MLIR vs. C++20 boundary**: Use MLIR for fused elementwise chains, SIMD transcendentals, dense contractions, and masked dynamic-span kernels; keep short irregular recurrences and L1-resident factorized contractions (e.g., Core PPL VRR/HRR and PPNL) in portable zero-intrinsic C++20 where external kernel calls or bufferization copies degrade performance.
- Prefer upstream MLIR dialects and established libraries (MPI, FFTW, DBCSR, LIBXSMM); introduce custom dialects or hand-tuned intrinsics only when profiling proves a real hardware gap.
- Prefer AOT compilation for production integration; target CPU-production while maintaining GPU-aware PTX verification (`sm_80`) without premature CUDA runtime coupling.
- **Sanitizer boundary**: Compiler sanitizer flags on C/C++/Fortran targets (`--build-profile sanitize`) do not automatically instrument AOT MLIR-generated object files; when sanitizing MLIR kernels, enable sanitizer instrumentation in the LLVM lowering/codegen pipeline as well.

## Performance Engineering

- Optimize root causes and complete computational regions—data layout, memory traffic, allocations, fusion, and communication—accounting for boundary and integration costs.
- **Memory lifetimes & zero-alloc hot paths**: Release transient redistribution buffers (`send_buf`/`recv_buf`) immediately after one-shot operator imports, free dead work slabs before collective symmetrization/reduction phases, cache immutable plan handles and persistent metadata pointers across repeated calls (e.g., per-grid FFT plans), and prefer spatial task partitioning over per-thread full-grid replication under OpenMP.
- **Evidence-driven codegen & concurrency trade-offs**: Avoid hand-written SIMD intrinsics where compiler-scheduled portable C++20 `Vec8` or MLIR `mlir_math_ops` matches or beats them; avoid MLIR kernel dispatch on short irregular recurrences or stride-2/3 indirect gathers; and evaluate loop tiling, batch sizes, and OpenMP parallelism under full-node `16×1T` / `8×2T` memory concurrency (not 1-thread latency alone) so DRAM row-buffer locality and RSS trade-offs are captured.
- Prioritize MPI-dominant 1T/2T execution; use 4T for secondary validation.
- Compare performance only at equivalent numerical accuracy under comparable conditions (same input hash, build type, MPI launcher, ranks/threads, and warmed FFTW wisdom where applicable).
- Reuse version-controlled benchmark profiles in [tools/benchmarks/](tools/benchmarks/README.md) (and optional workspace-shared baselines/datasets in `shared/{baselines,datasets}/`) and preserve provenance (`git_head`, build flags, hardware, energies, timings). Keep exploratory runs, scratch scripts, and profiling outputs in worktree-local `tmp/`.

## Validation & Diagnostics

Use the lowest-cost tool sufficient to answer the current technical question; keep validation proportional to risk and reserve expensive suites, heavy instrumentation, and production benchmarks for milestones.

| Goal | Preferred Tools |
| --- | --- |
| MLIR IR & multi-target AOT | `experimental/mlir-pilot/schedule-library/verify_schedule_library.sh` (`64/64` 4-target matrix, 0 allocs/libm) |
| Subsystem legality & ABI | `experimental/mlir-pilot/scripts/run_legality_tests.sh` (`10/10` ASan+UBSan+MPI suites incl. 113-bit quad-precision/FD `test_math_accuracy`, `-Werror`) |
| Numerical correctness | Native unit tests, targeted CP2K regtests (`tools/cp2k-dev quick` / `check` / `test <domain>`) |
| Opt-in build hygiene | Verify `-DCP2K_USE_MLIR_PILOT=OFF` builds cleanly without Python/MLIR dependencies |
| Memory safety & UB | `--build-profile sanitize` (ASan + UBSan, ~2×), `--build-profile debug` (Fortran bounds/recursion checks) |
| Memory footprint | `/usr/bin/time -v` (`tools/cp2k-dev profile --tool time`) |
| Hotspots & hardware counters | CP2K internal timers (`tools/cp2k-dev profile`), `perf stat` / `perf record` (with `--build-profile profile`) |
| SIMD & microarchitecture | Assembly inspection, `llvm-mca` on isolated kernels |
| Targeted deep diagnostics | Valgrind (`memcheck`, `cachegrind` / `callgrind`, 10–100×) **only** on minimal reproducing workloads |

- When `perf` is unavailable or restricted by kernel permissions, use CP2K internal timers, `/usr/bin/time -v`, assembly inspection, or `llvm-mca` on small kernels—do not run full CP2K workloads under Valgrind/Cachegrind as a fallback.
- Use reusable on-demand build profiles (`release`, `debug`, `sanitize`, `profile`) via `tools/cp2k-dev --build-profile <name>` (configured lazily into persistent sibling build directories) and optional worktree resource budgets in `../cp2k-dev.local.toml`. See [docs/development/cp2k-dev.md](docs/development/cp2k-dev.md) for CLI details.
