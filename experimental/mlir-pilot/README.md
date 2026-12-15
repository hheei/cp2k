# CP2K MLIR Optimization Island Pilot (`vdW_energy_half`)

Isolated compiler-driven optimization pilot inside CP2K (`branch: 2026.2.1-mlir-pilot`), demonstrating **pure semantic MLIR (`tensor`/`linalg`) + separate Transform Dialect optimization schedules** compiled AOT into native machine code and integrated into CP2K via a minimal zero-copy Fortran `ISO_C_BINDING` / C ABI boundary (`-DCP2K_USE_MLIR_PILOT=OFF` by default).

## Deliverables Index

| # | Deliverable | Path |
|---|---|---|
| 1 | Phase 0 — Repository & Compiler Baseline Audit | [compiler-baseline.md](compiler-baseline.md) |
| 2 | Phase 1 — Hotspot Discovery & Candidate Ranking | [hotspot-report.md](hotspot-report.md) |
| 3 | Phase 2 — Selected Optimization Island Design & ABI Contract | [design.md](design.md) |
| 4 | Phase 3 / Consolidated — Parametric MLIR Payload Generator & Frozen Phase 3 Archive | [schedule-library/generators/gen_vdw_payloads.py](schedule-library/generators/gen_vdw_payloads.py), [mlir/](mlir/) *(Phase 3 archive)* |
| 5 | Phase 3/4 — Unified Build, AOT Codegen, & CMake/Fortran Integration | [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh), [CMakeLists.txt](CMakeLists.txt), [csrc/cp2k_mlir_vdw.h](csrc/cp2k_mlir_vdw.h), [csrc/cp2k_mlir_vdw_bridge.c](csrc/cp2k_mlir_vdw_bridge.c), [../../src/qs_dispersion_nonloc.F](../../src/qs_dispersion_nonloc.F) |
| 6 | Phase 3/4 — Standalone Correctness Tests & C++ Controls | [tests/ref_cp2k_vdw_fortran.F90](tests/ref_cp2k_vdw_fortran.F90), [tests/cpp_controls.cpp](tests/cpp_controls.cpp), [tests/test_and_bench.cpp](tests/test_and_bench.cpp) |
| 7 | Phase 5 — Benchmark Scripts & Raw Results | [scripts/run_standalone_bench.sh](scripts/run_standalone_bench.sh), [scripts/run_microarch_analysis.sh](scripts/run_microarch_analysis.sh), [scripts/run_cp2k_mpi_bench.sh](scripts/run_cp2k_mpi_bench.sh), [benchmarks/](benchmarks/) |
| 8 | Phase 3 — Saved Before/After MLIR, LLVM IR, & Native Assembly | [ir/00_input_linalg.mlir](ir/00_input_linalg.mlir) → [ir/01_fused_tiled.mlir](ir/01_fused_tiled.mlir) → [ir/02_vectorized.mlir](ir/02_vectorized.mlir) → [ir/03_bufferized.mlir](ir/03_bufferized.mlir) → [ir/04_llvm_dialect.mlir](ir/04_llvm_dialect.mlir) → [ir/05_llvm_ir.ll](ir/05_llvm_ir.ll) → [ir/06_native.s](ir/06_native.s) |
| 9 | Phase 5 — Performance Analysis, Validation, & Limitations | [benchmark-report.md](benchmark-report.md) |
| 10 | Extension — Hand-Written C/C++ vs MLIR Comparison & Reusable Schedule Library Feasibility (32/32 Matrix) | [schedule-library-study.md](schedule-library-study.md), [schedule-library/](schedule-library/) |
| 11 | Next-Stage Analysis — Full vdW Data-Structure Lifecycle, FFT–MLIR Layout Co-Design, & 8-Metric Region Scorecard | [vdw-lifecycle-analysis.md](vdw-lifecycle-analysis.md) |
| 12 | Region 2A + 2B Report — Persistent Workspace, Multi-Channel MLIR Spline/Accum, Co-Designed Ray-Tiled FFT/MPI, Legal In-Place Contraction, & Production-Scale Checkpointed Benchmarks | [region2-report.md](region2-report.md), [tests/test_region2_legality.c](tests/test_region2_legality.c), [scripts/run_region2_checkpoints.sh](scripts/run_region2_checkpoints.sh) |
| 13 | **Region 2 Consolidation, Maintenance Audit, & Next Hotspot Selection (Region 3: GPW XC)** | [consolidation-and-next-hotspot.md](consolidation-and-next-hotspot.md) |

## Quick Reproduction

```bash
# 1. AOT compile all 4 MLIR payload libraries via unified Schedule Library (generates payloads via gen_vdw_payloads.py)
./experimental/mlir-pilot/scripts/build_mlir_kernels.sh /tmp/cp2k-mlir-ir

# 2. Verify full 32/32 Schedule Library matrix (8 payloads x 4 targets incl. sm_80 PTX)
./experimental/mlir-pilot/schedule-library/verify_schedule_library.sh

# 3. Build CP2K with opt-in MLIR pilot enabled (default is OFF) via cp2k-dev
cmake -S . -B <build_dir> -DCP2K_USE_MLIR_PILOT=ON
./tools/cp2k-dev build --build-dir <build_dir>

# 4. Run multi-topology CP2K vdW verify suite (30/30 across 2x1T, 1x2T, 2x2T, 4x1T)
CP2K_MLIR_VDW=1 ./tools/cp2k-dev test vdw --level verify --no-build --no-cache --build-dir <build_dir> --ranks 2 --threads 1
CP2K_MLIR_VDW=1 ./tools/cp2k-dev test vdw --level verify --no-build --no-cache --build-dir <build_dir> --ranks 2 --threads 2

# 5. Run Region 2A + 2B checkpointed MPI attribution benchmarks (1T / 2T / production-scale)
OUT_TAG=slab_r4x1 RANKS=4 THREADS=1 REPS=3 ./experimental/mlir-pilot/scripts/run_region2_checkpoints.sh
OUT_TAG=slab_r4x2 RANKS=4 THREADS=2 REPS=3 CHECKPOINTS="CP0a_base CP0b_r1 CP1_ws CP2_b8 CP3_b4_p20 CP3_b8_p24" \
  ./experimental/mlir-pilot/scripts/run_region2_checkpoints.sh
INP_SRC=./experimental/mlir-pilot/benchmarks/cupc_prodscale_bench.inp OUT_TAG=prodscale_r16x1 RANKS=16 THREADS=1 REPS=2 \
  CHECKPOINTS="CP0a_base CP0b_r1 CP1_ws CP2_b8 CP3_b8_p24 CP3_b8_p24_rel" \
  ./experimental/mlir-pilot/scripts/run_region2_checkpoints.sh
```

Runtime attribution switches (single binary, zero rebuilds):
- `CP2K_MLIR_VDW=0`: untouched original CP2K baseline (forces all `CP2K_VDW_*` off)
- `CP2K_VDW_PERSIST_WS=0|1`, `CP2K_VDW_PERSIST_THETAS=0|1` (memory-saver toggle)
- `CP2K_VDW_BATCH=1|4|8`, `CP2K_VDW_LAYOUT=0|1`, `CP2K_VDW_NQS_PAD=20|24`
