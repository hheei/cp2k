# CP2K MLIR Optimization Island Pilot (`vdW` + `GPW XC GGA` + `Grid Collocate/Integrate` + `Distributed FFT/PW`)

Isolated compiler-driven optimization pilot inside CP2K (`branch: 2026.2.1-mlir-pilot`, integrated with `2026.2.1-debug`), demonstrating **pure semantic MLIR (`tensor`/`linalg`) + reusable target-agnostic FP64 transcendental math (`mlir_math_ops.py`) + separate Transform Dialect optimization schedules** compiled AOT into native machine code alongside modern C++20 RAII orchestration, integrated into CP2K via minimal zero-copy Fortran `ISO_C_BINDING` / C ABI boundaries (`-DCP2K_USE_MLIR_PILOT=OFF` by default).

## Deliverables Index

| # | Deliverable | Path |
|---|---|---|
| 1 | Phase 0 — Repository & Compiler Baseline Audit | [compiler-baseline.md](compiler-baseline.md) |
| 2 | Phase 1 — Hotspot Discovery & Candidate Ranking | [hotspot-report.md](hotspot-report.md) |
| 3 | Phase 2 — Selected Optimization Island Design & ABI Contract | [design.md](design.md) |
| 4 | Structured MLIR Python Compiler Infrastructure & Payload Generators (`vdW` + `XC/LibXC` + `Grid` + `PW`) | [schedule-library/mlir_ir.py](schedule-library/mlir_ir.py), [schedule-library/mlir_math_ops.py](schedule-library/mlir_math_ops.py), [schedule-library/schedules.py](schedule-library/schedules.py), [schedule-library/compile_mlir.py](schedule-library/compile_mlir.py), [schedule-library/generators/](schedule-library/generators/) |
| 5 | Unified Build, AOT Codegen, & Modern C++20 RAII Bridges | [scripts/build_mlir_kernels.sh](scripts/build_mlir_kernels.sh), [CMakeLists.txt](CMakeLists.txt), [csrc/cp2k_mlir_runtime.hpp](csrc/cp2k_mlir_runtime.hpp), [csrc/cp2k_mlir_simd_transpose.hpp](csrc/cp2k_mlir_simd_transpose.hpp), [csrc/cp2k_mlir_vdw.{h,cpp}](csrc/cp2k_mlir_vdw_bridge.cpp), [csrc/cp2k_mlir_xc.{h,cpp}](csrc/cp2k_mlir_xc_bridge.cpp), [csrc/cp2k_mlir_grid.{h,cpp}](csrc/cp2k_mlir_grid_bridge.cpp), [csrc/cp2k_mlir_pw.{h,cpp}](csrc/cp2k_mlir_pw.cpp) |
| 6 | Standalone ASan+UBSan Legality & Accuracy Tests | [tests/test_region2_legality.c](tests/test_region2_legality.c), [tests/test_region3_xc_legality.c](tests/test_region3_xc_legality.c), [tests/bench_region3_xc_traffic.c](tests/bench_region3_xc_traffic.c), [tests/test_region4_grid_legality.c](tests/test_region4_grid_legality.c), [tests/test_region5_pw_legality.c](tests/test_region5_pw_legality.c), [tests/test_and_bench.cpp](tests/test_and_bench.cpp) |
| 7 | Benchmark Scripts & Raw Results | [scripts/run_standalone_bench.sh](scripts/run_standalone_bench.sh), [scripts/run_microarch_analysis.sh](scripts/run_microarch_analysis.sh), [scripts/run_cp2k_mpi_bench.sh](scripts/run_cp2k_mpi_bench.sh), [scripts/run_region5_prodscale_bench.py](scripts/run_region5_prodscale_bench.py), [scripts/run_modernization_prodscale_bench.py](scripts/run_modernization_prodscale_bench.py), [benchmarks/](benchmarks/) |
| 8 | Phase 3 — Saved Before/After MLIR, LLVM IR, & Native Assembly | [ir/00_input_linalg.mlir](ir/00_input_linalg.mlir) → [ir/01_fused_tiled.mlir](ir/01_fused_tiled.mlir) → [ir/02_vectorized.mlir](ir/02_vectorized.mlir) → [ir/03_bufferized.mlir](ir/03_bufferized.mlir) → [ir/04_llvm_dialect.mlir](ir/04_llvm_dialect.mlir) → [ir/05_llvm_ir.ll](ir/05_llvm_ir.ll) → [ir/06_native.s](ir/06_native.s) |
| 9 | Phase 5 — Performance Analysis, Validation, & Limitations | [benchmark-report.md](benchmark-report.md) |
| 10 | Extension — Hand-Written C/C++ vs MLIR Comparison & Reusable Schedule Library Feasibility (`48/48` Matrix) | [schedule-library-study.md](schedule-library-study.md), [schedule-library/](schedule-library/) |
| 11 | Next-Stage Analysis — Full vdW Data-Structure Lifecycle, FFT–MLIR Layout Co-Design, & 8-Metric Region Scorecard | [vdw-lifecycle-analysis.md](vdw-lifecycle-analysis.md) |
| 12 | Region 2A + 2B Report — Persistent Workspace, Multi-Channel MLIR Spline/Accum, Co-Designed Ray-Tiled FFT/MPI, Legal In-Place Contraction, & Production-Scale Checkpointed Benchmarks | [region2-report.md](region2-report.md), [scripts/run_region2_checkpoints.sh](scripts/run_region2_checkpoints.sh) |
| 13 | Region 2 Consolidation, Maintenance Audit, & Next Hotspot Selection | [consolidation-and-next-hotspot.md](consolidation-and-next-hotspot.md) |
| 14 | Region 3 Report — GPW XC GGA Real-Space & G-Space Pipeline + Grid Collocate/Integrate (`src/grid/`) Next-Target Assessment | [region3-xc-report.md](region3-xc-report.md) |
| 15 | Region 4 Report — Grid Collocate/Integrate (`src/grid/cpu/`): Factorized `O(l⁷)` Center Shift, Triangular `z↔xy`, Per-`k1`-Plane Fused `cxy↔grid`, & Masked Vectorization | [region4-grid-report.md](region4-grid-report.md) |
| 16 | Region 5 Report — Distributed FFT/PW Pipeline (Half-Z R2C/C2R, Padded `2×1D` Plane FFTs, Ray-Space XC Derivatives) & Hybrid vdW (`CP2K_VDW_BATCH=2`) Follow-Up | [region5-pw-fft-report.md](region5-pw-fft-report.md), [benchmarks/region5_pw_prodscale_raw.txt](benchmarks/region5_pw_prodscale_raw.txt) |
| 17 | Post-Region 5 Systematic Modernization Report — `-6,226 LOC`, `-85.6%` Handwritten SIMD, `mlir_math_ops.py` (`48/48` 4-Target Matrix), Modern C++20 Consolidation, & Production-Scale Validation | [modernization-report.md](modernization-report.md), [benchmarks/modernization_prodscale_raw.txt](benchmarks/modernization_prodscale_raw.txt) |
| 18 | **MLIR Python Bindings Compiler Infrastructure Modernization — Structured IR & Transform Dialect Schedules (`-1,504 LOC`, `-17 files`, `2.9×–7.3×` faster builds, `48/48` PASS, `69/69` ABI parity)** | [mlir-python-report.md](mlir-python-report.md), [benchmarks/schedule_library_verify_raw.txt](benchmarks/schedule_library_verify_raw.txt) |

## Quick Reproduction

```bash
# 1. AOT compile all 8 MLIR payload libraries via unified Schedule Library (vdW + XC/LibXC + Grid + PW)
./experimental/mlir-pilot/scripts/build_mlir_kernels.sh /tmp/cp2k-mlir-ir

# 2. Verify full 48/48 Schedule Library matrix (12 active payloads x 4 targets incl. sm_80 PTX)
./experimental/mlir-pilot/schedule-library/verify_schedule_library.sh

# 3. Build CP2K with opt-in MLIR pilot enabled (default is OFF)
cmake -S . -B <build_dir> -DCP2K_USE_MLIR_PILOT=ON
cmake --build <build_dir> --target cp2k-bin -j 16

# 4. Run post-Region 5 modernization production-scale milestone campaign
python3 ./experimental/mlir-pilot/scripts/run_modernization_prodscale_bench.py
```

Runtime attribution switches (single binary, zero rebuilds):
- `CP2K_MLIR_PW=0|1` (default `1`): Region 5 distributed FFT/PW pipeline & MLIR real/complex pack-unpack/`i*G` kernels (`CP2K_MLIR_PW_HALF=0|1`, `CP2K_MLIR_PW_RAY_XC=0|1`, `CP2K_MLIR_PW_RSPW=0|1`)
- `CP2K_MLIR_GRID=0|1|7|11|12|14` (default `1`=`7` all stages): Region 4 Grid Collocate/Integrate MLIR pipeline (`0` = CP2K native fallback)
- `CP2K_MLIR_XC=0|1` (default `1`): Region 3 GPW XC GGA real-space/G-space + MLIR LibXC (`LDA_C_PW`, `GGA_X_OPTB86B_VDW`) pipeline (`0` = direct LibXC / baseline fallback)
- `CP2K_MLIR_VDW=0|1` (default `1`): Consolidated non-local vdW pipeline (MLIR `q0`, MLIR `vdW_energy_half`, persistent workspace, Hybrid `K=2` + 3-dir batched `div_hpot`; `0` = portable fallback)
- `CP2K_VDW_PERSIST_WS=0|1`, `CP2K_VDW_PERSIST_THETAS=0|1`, `CP2K_VDW_BATCH=1|2` (**default `2`**)
