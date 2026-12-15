# Historical Research Archive (`experimental/mlir-pilot/archive`)

This directory preserves historical benchmark and profiling scripts from earlier phases
of the CP2K MLIR optimization pilot (`Regions 1–5` and the C++20/MLIR modernization
campaign). They are retained for provenance alongside the milestone reports in the parent
directory and are **not active entry points**.

## Why These Scripts Were Archived

| Archived Script | Historical Phase | Reason Archived |
|---|---|---|
| `scripts/run_standalone_bench.sh` | Phase 3–5 (Region 1 prototype) | Referenced removed pre-modernization `.c` bridges and early vdW `.o` names |
| `scripts/run_microarch_analysis.sh` | Phase 5 (`perf` microarch audit) | Referenced removed pre-modernization `.c` bridges and early vdW `.o` names |
| `scripts/run_cp2k_mpi_bench.sh` | Phase 5 (early MPI scaling) | Superseded by shared `cp2k-dev bench` / `cp2k-dev run` |
| `scripts/run_region2_checkpoints.sh` | Region 2A/2B checkpoint sweeps | Milestone complete; superseded by `cp2k-dev` |
| `scripts/run_region5_prodscale_bench.py` | Region 5 production-scale campaign | Hardcoded specific historical worktree/build paths; superseded by `cp2k-dev` |
| `scripts/run_modernization_prodscale_bench.py` | Post-Region 5 modernization campaign | Hardcoded specific historical worktree/build paths; superseded by `cp2k-dev` |

Also removed: the stale `1.9 MB` `ir/` Phase 3 IR/assembly snapshot directory
(reproducible on demand via `scripts/build_mlir_kernels.sh <out_dir>`).

## Active Entry Points

- **AOT MLIR Kernel Compilation**: `experimental/mlir-pilot/scripts/build_mlir_kernels.sh <out_dir>`
- **48-Case 4-Target Verification Matrix**: `experimental/mlir-pilot/schedule-library/verify_schedule_library.sh <out_dir>`
- **ASan + UBSan Legality & Numerical Parity Suites (`1T` & `2T`)**: `experimental/mlir-pilot/scripts/run_legality_tests.sh [out_dir]`
- **CP2K Build, Regression, & Production Benchmarks**: shared `cp2k-dev` CLI
