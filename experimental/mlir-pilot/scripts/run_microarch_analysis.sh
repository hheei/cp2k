#!/usr/bin/env bash
# Microarchitectural static analysis (llvm-mca) and simulated cache/allocation
# profiling (valgrind cachegrind & memcheck heap-alloc audit).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$PILOT_DIR/../.." && pwd -P)"
OUT_DIR="${1:-$PILOT_DIR/benchmarks}"
BUILD_TMP="${BUILD_TMP:-/tmp/mlir-pilot-standalone-run}"
MCA="${LLVM_MCA:-/usr/lib/llvm-20/bin/llvm-mca}"

mkdir -p "$OUT_DIR" "$BUILD_TMP"

# 1. Extract MLIR inner loops from 06_native.s for llvm-mca (Zen 5 & Ice Lake)
MCA_IN_16W="$BUILD_TMP/mca_mlir_16w.s"
MCA_IN_4W="$BUILD_TMP/mca_mlir_4w.s"
awk '/^\.LBB4_4:/{f=1; next} /^\.LBB4_5:|# %bb\.5:/{f=0} f{print}' "$PILOT_DIR/ir/06_native.s" \
  | grep -vE '^\s*\.|^\s*#' > "$MCA_IN_16W"
awk '/^\.LBB0_3:/{f=1; next} /^\.LBB0_4:|# %bb\.4:/{f=0} f{print}' "$PILOT_DIR/ir/06_native.s" \
  | grep -vE '^\s*\.|^\s*#' > "$MCA_IN_4W"

MCA_OUT="$OUT_DIR/llvm_mca_analysis.txt"
{
  echo "# LLVM-MCA Static Microarchitectural Analysis (LLVM 20.1.2)"
  echo "# Inner q1 loop of MLIR AOT @vdw_batch_b2_full (16-wide 2x AVX-512 ZMM, 20 iters)"
  echo ""
  echo "=== [Zen 5 (-mcpu=znver5)] MLIR 16-wide AVX-512 inner loop (.LBB4_4) ==="
  "$MCA" -mcpu=znver5 -iterations=20 -bottleneck-analysis "$MCA_IN_16W"
  echo ""
  echo "=== [Ice Lake Server (-mcpu=icelake-server)] MLIR 16-wide AVX-512 inner loop (.LBB4_4) ==="
  "$MCA" -mcpu=icelake-server -iterations=20 "$MCA_IN_16W"
  echo ""
  echo "=== [Zen 5 (-mcpu=znver5)] MLIR 4-wide AVX2 tail loop (.LBB0_3) ==="
  "$MCA" -mcpu=znver5 -iterations=20 "$MCA_IN_4W"
} > "$MCA_OUT" 2>&1
echo "Saved llvm-mca report to $MCA_OUT"

# 2. Build AVX2-only (znver2) binary for Valgrind Cachegrind & Memcheck
#    (Valgrind 3.22 on Ubuntu 24.04 supports AVX2+FMA, not AVX-512 EVEX).
VG_DIR="$BUILD_TMP/vg_avx2"
mkdir -p "$VG_DIR"
MCPU=znver2 TARGET=x86_avx2 \
  "$SCRIPT_DIR/build_mlir_kernels.sh" "$VG_DIR/ir" >/dev/null
GFLIB="$(dirname "$(/usr/bin/gfortran -print-file-name=libgfortran.so)")"
/usr/bin/gfortran -O3 -march=znver2 -fopenmp -c "$PILOT_DIR/tests/ref_cp2k_vdw_fortran.F90" -o "$VG_DIR/ref_f.o"
/usr/bin/gcc -O3 -march=znver2 -c "$REPO_ROOT/src/qs_dispersion_nonloc_kernels.c" -o "$VG_DIR/kern.o"
/usr/bin/gcc -O3 -march=znver2 -fopenmp -I"$PILOT_DIR/csrc" -c "$PILOT_DIR/csrc/cp2k_mlir_vdw_bridge.c" -o "$VG_DIR/bridge.o"
/usr/bin/g++ -O3 -march=znver2 -fopenmp -c "$PILOT_DIR/tests/cpp_controls.cpp" -o "$VG_DIR/cpp_ctrl.o"
/usr/bin/g++ -O3 -march=znver2 -fopenmp -I"$PILOT_DIR/csrc" -c "$PILOT_DIR/tests/test_and_bench.cpp" -o "$VG_DIR/driver.o"
/usr/bin/g++ -O3 -march=znver2 -fopenmp -o "$VG_DIR/bench_avx2" \
  "$VG_DIR/driver.o" "$VG_DIR/bridge.o" \
  "$VG_DIR/ir/vdw_energy_mlir.o" "$VG_DIR/ir/vdw_spline_batch_mlir.o" \
  "$VG_DIR/ir/vdw_accum_batch_mlir.o" "$VG_DIR/ir/vdw_energy_inplace_mlir.o" \
  "$VG_DIR/ref_f.o" "$VG_DIR/kern.o" "$VG_DIR/cpp_ctrl.o" \
  -L"$GFLIB" -lgfortran -lm

CG_OUT="$OUT_DIR/cachegrind_and_allocs.txt"
{
  echo "# Simulated Cache Misses (Valgrind Cachegrind) & Heap Allocation Audit"
  echo "# Target ISA for Valgrind 3.22 compatibility: AVX2+FMA (-march=znver2, tile4 schedule)"
  echo "# Cache geometry modeled: Zen 5 L1i=32 KiB 8w, L1d=48 KiB 12w, L3=32 MiB 16w"
  echo "# Workload: nx=200, ny=360, nz=625, nray_loc=200 (thetas_h=12.2 MiB, 1T, 1 warmup + 1 rep)"
  echo "# Note: Local kernel.perf_event_paranoid=4 blocks unprivileged hardware perf_event_open;"
  echo "#       Cachegrind simulates L1d/LL misses deterministically alongside reused ileqm PMU data."
  echo ""
  for mode in bench_fortran bench_cpp_unfused bench_cpp_fused bench_mlir; do
    echo "=== Cachegrind: $mode ==="
    OMP_NUM_THREADS=1 valgrind --tool=cachegrind --cache-sim=yes \
      --I1=32768,8,64 --D1=49152,12,64 --LL=33554432,16,64 \
      --cachegrind-out-file="$VG_DIR/cg_${mode}.out" \
      "$VG_DIR/bench_avx2" \
      --table "$REPO_ROOT/data/vdW_kernel_table.dat" \
      --mode "$mode" --nx 200 --nray 200 --reps 1 2>&1 \
      | grep -E "I   refs|D   refs|D1  misses|LLd misses|D1  miss rate|LLd miss rate|median="
    echo ""
  done

  echo "=== Valgrind Memcheck Heap Allocation Audit (nx=100, nray=64, 1T, 1 warmup + 1 rep) ==="
  for mode in bench_fortran bench_cpp_unfused bench_cpp_fused bench_mlir; do
    echo "--- Heap summary: $mode ---"
    OMP_NUM_THREADS=1 valgrind --tool=memcheck --leak-check=summary \
      "$VG_DIR/bench_avx2" \
      --table "$REPO_ROOT/data/vdW_kernel_table.dat" \
      --mode "$mode" --nx 100 --nray 64 --reps 1 2>&1 \
      | grep -E "total heap usage|ERROR SUMMARY|definitely lost"
  done
} > "$CG_OUT" 2>&1
echo "Saved cachegrind & alloc report to $CG_OUT"
