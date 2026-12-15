#!/usr/bin/env bash
# Reproducible standalone build, correctness verification, and microbenchmark
# runner for the CP2K MLIR vdW_energy_half optimization-island pilot.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$PILOT_DIR/../.." && pwd -P)"
OUT_DIR="${1:-$PILOT_DIR/benchmarks}"
BUILD_TMP="${BUILD_TMP:-/tmp/mlir-pilot-standalone-run}"
REPS="${REPS:-9}"

mkdir -p "$OUT_DIR" "$BUILD_TMP"

GFORTRAN="${GFORTRAN:-/usr/bin/gfortran}"
GCC="${GCC:-/usr/bin/gcc}"
GXX="${GXX:-/usr/bin/g++}"
CLANGXX="${CLANGXX:-/usr/bin/clang++-20}"
GFLIB="$(dirname "$("$GFORTRAN" -print-file-name=libgfortran.so)")"

echo "=== 1. Compiling MLIR AOT Kernels via Unified Schedule Library (x86_avx512 vs x86_avx2) ==="
TARGET=x86_avx512 "$SCRIPT_DIR/build_mlir_kernels.sh" "$BUILD_TMP/ir_avx512"
TARGET=x86_avx2 "$SCRIPT_DIR/build_mlir_kernels.sh" "$BUILD_TMP/ir_avx2"

echo "=== 2. Compiling Reference CP2K Fortran, C++ Controls, and MLIR Bridge ==="
"$GFORTRAN" -O3 -march=native -fopenmp -c \
  "$PILOT_DIR/tests/ref_cp2k_vdw_fortran.F90" -o "$BUILD_TMP/ref_cp2k_vdw_fortran.o"
"$GCC" -O3 -march=native -c \
  "$REPO_ROOT/src/qs_dispersion_nonloc_kernels.c" -o "$BUILD_TMP/qs_dispersion_nonloc_kernels.o"
"$GCC" -O3 -march=native -fopenmp -I"$PILOT_DIR/csrc" -c \
  "$PILOT_DIR/csrc/cp2k_mlir_vdw_bridge.c" -o "$BUILD_TMP/cp2k_mlir_vdw_bridge.o"
"$GXX" -O3 -march=native -fopenmp -c \
  "$PILOT_DIR/tests/cpp_controls.cpp" -o "$BUILD_TMP/cpp_controls_gcc.o"
"$GXX" -O3 -march=native -fopenmp -I"$PILOT_DIR/csrc" -c \
  "$PILOT_DIR/tests/test_and_bench.cpp" -o "$BUILD_TMP/test_and_bench_gcc.o"

# Link Schedule 1 (primary AVX-512 tile8 + 16-wide q1 fusion)
"$GXX" -O3 -march=native -fopenmp -o "$BUILD_TMP/bench_tile8" \
  "$BUILD_TMP/test_and_bench_gcc.o" \
  "$BUILD_TMP/cp2k_mlir_vdw_bridge.o" \
  "$BUILD_TMP/ir_avx512/vdw_energy_mlir.o" \
  "$BUILD_TMP/ir_avx512/vdw_spline_batch_mlir.o" \
  "$BUILD_TMP/ir_avx512/vdw_accum_batch_mlir.o" \
  "$BUILD_TMP/ir_avx512/vdw_energy_inplace_mlir.o" \
  "$BUILD_TMP/ref_cp2k_vdw_fortran.o" \
  "$BUILD_TMP/qs_dispersion_nonloc_kernels.o" \
  "$BUILD_TMP/cpp_controls_gcc.o" \
  -L"$GFLIB" -lgfortran -lm

# Link Schedule 2 (alternative AVX2 tile4, zero peeling)
"$GXX" -O3 -march=native -fopenmp -o "$BUILD_TMP/bench_tile4" \
  "$BUILD_TMP/test_and_bench_gcc.o" \
  "$BUILD_TMP/cp2k_mlir_vdw_bridge.o" \
  "$BUILD_TMP/ir_avx2/vdw_energy_mlir.o" \
  "$BUILD_TMP/ir_avx2/vdw_spline_batch_mlir.o" \
  "$BUILD_TMP/ir_avx2/vdw_accum_batch_mlir.o" \
  "$BUILD_TMP/ir_avx2/vdw_energy_inplace_mlir.o" \
  "$BUILD_TMP/ref_cp2k_vdw_fortran.o" \
  "$BUILD_TMP/qs_dispersion_nonloc_kernels.o" \
  "$BUILD_TMP/cpp_controls_gcc.o" \
  -L"$GFLIB" -lgfortran -lm

# Clang++-20 single-thread C++ compiler control (to compare LLVM C++ backend vs GCC vs MLIR)
if [[ -x "$CLANGXX" ]]; then
  "$CLANGXX" -O3 -march=native -c \
    "$PILOT_DIR/tests/cpp_controls.cpp" -o "$BUILD_TMP/cpp_controls_clang.o"
  "$CLANGXX" -O3 -march=native -I"$PILOT_DIR/csrc" -c \
    "$PILOT_DIR/tests/test_and_bench.cpp" -o "$BUILD_TMP/test_and_bench_clang.o"
  "$GXX" -O3 -march=native -fopenmp -o "$BUILD_TMP/bench_clang_1t" \
    "$BUILD_TMP/test_and_bench_clang.o" \
    "$BUILD_TMP/cp2k_mlir_vdw_bridge.o" \
    "$BUILD_TMP/ir_avx512/vdw_energy_mlir.o" \
    "$BUILD_TMP/ir_avx512/vdw_spline_batch_mlir.o" \
    "$BUILD_TMP/ir_avx512/vdw_accum_batch_mlir.o" \
    "$BUILD_TMP/ir_avx512/vdw_energy_inplace_mlir.o" \
    "$BUILD_TMP/ref_cp2k_vdw_fortran.o" \
    "$BUILD_TMP/qs_dispersion_nonloc_kernels.o" \
    "$BUILD_TMP/cpp_controls_clang.o" \
    -L"$GFLIB" -lgfortran -lm
fi

RAW_LOG="$OUT_DIR/standalone_raw.txt"
{
  echo "# Standalone Correctness & Microbenchmark Raw Results"
  echo "# Date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "# CPU: $(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2); print $2; exit}')"
  echo "# Reps: $REPS"
  echo ""
  echo "=== [Schedule 1: tile8+16w AVX-512] Correctness Suite ==="
  OMP_NUM_THREADS=4 "$BUILD_TMP/bench_tile8" --table "$REPO_ROOT/data/vdW_kernel_table.dat" --mode test
  echo ""
  echo "=== [Schedule 2: tile4 AVX2] Correctness Suite ==="
  OMP_NUM_THREADS=4 "$BUILD_TMP/bench_tile4" --table "$REPO_ROOT/data/vdW_kernel_table.dat" --mode test
  echo ""
  echo "=== [Schedule 1: tile8+16w AVX-512] Isolated Kernel Benchmark (GCC C++ control vs MLIR) ==="
  OMP_NUM_THREADS=1 "$BUILD_TMP/bench_tile8" --table "$REPO_ROOT/data/vdW_kernel_table.dat" --mode kernel --reps "$REPS"
  echo ""
  echo "=== [Schedule 2: tile4 AVX2] Isolated Kernel Benchmark ==="
  OMP_NUM_THREADS=1 "$BUILD_TMP/bench_tile4" --table "$REPO_ROOT/data/vdW_kernel_table.dat" --mode kernel --reps "$REPS"
  if [[ -x "$BUILD_TMP/bench_clang_1t" ]]; then
    echo ""
    echo "=== [Clang++-20 Control, 1T] Isolated Kernel & Optimization-Region Benchmark ==="
    OMP_NUM_THREADS=1 "$BUILD_TMP/bench_clang_1t" --table "$REPO_ROOT/data/vdW_kernel_table.dat" --mode kernel --reps "$REPS"
    OMP_NUM_THREADS=1 "$BUILD_TMP/bench_clang_1t" --table "$REPO_ROOT/data/vdW_kernel_table.dat" --mode bench --reps "$REPS"
  fi
  for nt in 1 4 8; do
    echo ""
    echo "=== [Schedule 1: tile8+16w AVX-512] Optimization-Region Benchmark (OMP_NUM_THREADS=$nt) ==="
    OMP_NUM_THREADS=$nt "$BUILD_TMP/bench_tile8" --table "$REPO_ROOT/data/vdW_kernel_table.dat" --mode bench --reps "$REPS"
    echo ""
    echo "=== [Schedule 2: tile4 AVX2] Optimization-Region Benchmark (OMP_NUM_THREADS=$nt, MLIR only) ==="
    OMP_NUM_THREADS=$nt "$BUILD_TMP/bench_tile4" --table "$REPO_ROOT/data/vdW_kernel_table.dat" --mode bench_mlir --reps "$REPS"
  done
} | tee "$RAW_LOG"

echo "Saved raw standalone results to $RAW_LOG"
