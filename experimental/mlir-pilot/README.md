# CP2K MLIR Optimization Island Pilot (`vdW_energy_half`)

Isolated compiler-driven optimization pilot inside CP2K (`branch: 2026.2.1-mlir-pilot`), demonstrating **pure semantic MLIR (`tensor`/`linalg`) + separate Transform Dialect optimization schedules** compiled AOT into native machine code and integrated into CP2K via a minimal zero-copy Fortran `ISO_C_BINDING` / C ABI boundary (`-DCP2K_USE_MLIR_PILOT=OFF` by default).

## Deliverables Index

| # | Deliverable | Path |
|---|---|---|
| 1 | Phase 0 — Repository & Compiler Baseline Audit | [compiler-baseline.md](compiler-baseline.md) |
| 2 | Phase 1 — Hotspot Discovery & Candidate Ranking | [hotspot-report.md](hotspot-report.md) |
| 3 | Phase 2 — Selected Optimization Island Design & ABI Contract | [design.md](design.md) |
| 4 | Phase 3 — MLIR Semantic Payload & Separate Optimization Schedules | [mlir/vdw_energy_payload.mlir](mlir/vdw_energy_payload.mlir), [mlir/vdw_energy_schedule.mlir](mlir/vdw_energy_schedule.mlir), [mlir/vdw_energy_schedule_tile4.mlir](mlir/vdw_energy_schedule_tile4.mlir) |
| 5 | Phase 3/4 — Build, AOT Codegen, & CMake/Fortran Integration | [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh), [CMakeLists.txt](CMakeLists.txt), [csrc/cp2k_mlir_vdw.h](csrc/cp2k_mlir_vdw.h), [csrc/cp2k_mlir_vdw_bridge.c](csrc/cp2k_mlir_vdw_bridge.c), [../../src/qs_dispersion_nonloc.F](../../src/qs_dispersion_nonloc.F) |
| 6 | Phase 3/4 — Standalone Correctness Tests & C++ Controls | [tests/ref_cp2k_vdw_fortran.F90](tests/ref_cp2k_vdw_fortran.F90), [tests/cpp_controls.cpp](tests/cpp_controls.cpp), [tests/test_and_bench.cpp](tests/test_and_bench.cpp) |
| 7 | Phase 5 — Benchmark Scripts & Raw Results | [scripts/run_standalone_bench.sh](scripts/run_standalone_bench.sh), [scripts/run_microarch_analysis.sh](scripts/run_microarch_analysis.sh), [scripts/run_cp2k_mpi_bench.sh](scripts/run_cp2k_mpi_bench.sh), [benchmarks/](benchmarks/) |
| 8 | Phase 3 — Saved Before/After MLIR, LLVM IR, & Native Assembly | [ir/00_input_linalg.mlir](ir/00_input_linalg.mlir) → [ir/01_fused_tiled.mlir](ir/01_fused_tiled.mlir) → [ir/02_vectorized.mlir](ir/02_vectorized.mlir) → [ir/03_bufferized.mlir](ir/03_bufferized.mlir) → [ir/04_llvm_dialect.mlir](ir/04_llvm_dialect.mlir) → [ir/05_llvm_ir.ll](ir/05_llvm_ir.ll) → [ir/06_native.s](ir/06_native.s) |
| 9 | Phase 5 — Performance Analysis, Validation, & Limitations | [benchmark-report.md](benchmark-report.md) |
| 10 | Extension — Hand-Written C/C++ vs MLIR Comparison & Reusable Schedule Library Feasibility + 16-Case PoC | [schedule-library-study.md](schedule-library-study.md), [schedule-library/](schedule-library/) |
| 11 | Next-Stage Analysis — Full vdW Data-Structure Lifecycle, FFT–MLIR Layout Co-Design, & 8-Metric Region Scorecard | [vdw-lifecycle-analysis.md](vdw-lifecycle-analysis.md) |

## Quick Reproduction

```bash
# 1. AOT compile MLIR semantic payload + Transform Dialect schedule (saves ir/00..06)
./experimental/mlir-pilot/scripts/build_mlir_kernels.sh

# 2. Run standalone correctness tests (10/10) + kernel & optimization-region benchmarks
./experimental/mlir-pilot/scripts/run_standalone_bench.sh

# 3. Build CP2K with the opt-in MLIR pilot enabled (default is OFF)
cmake -S . -B <build_dir> -DCP2K_USE_MLIR_PILOT=ON
cmake --build <build_dir> --target cp2k-bin -j 8

# 4. Run CP2K vdW regression tests (26/26) with MLIR active
CP2K_MLIR_VDW=1 ./tools/cp2k-dev test vdw --level check --no-build --build-dir <build_dir>

# 5. Run end-to-end interleaved CP2K MPI SCF + Forces benchmark (CP2K_MLIR_VDW=0 vs 1)
RANKS=4 THREADS=1 PAIRS=3 ./experimental/mlir-pilot/scripts/run_cp2k_mpi_bench.sh
```

Set `CP2K_MLIR_VDW=0` at runtime to select the untouched original Fortran implementation without rebuilding.
