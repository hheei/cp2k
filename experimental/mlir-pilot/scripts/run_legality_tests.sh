#!/usr/bin/env bash
# Host-neutral ASan + UBSan standalone legality & numerical parity runner for CP2K MLIR Pilot.
# Builds all 12 production MLIR AOT objects + generated cp2k_mlir_kernels_abi.h, compiles the
# consolidated src/{xc,pw,ot,aobasis}/ production modules + remaining experimental/mlir-pilot
# bridges and Regions 2-8 + Linalg/OT/Core legality tests with -Wall -Wextra -Werror + ASan/UBSan.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$PILOT_DIR/../.." && pwd -P)"
SRC_DIR="$REPO_ROOT/src"
OUT_DIR="${1:-$(mktemp -d "${TMPDIR:-/tmp}/cp2k-mlir-legality.XXXXXX")}"
IR_DIR="$OUT_DIR/ir"
BIN_DIR="$OUT_DIR/bin"
mkdir -p "$IR_DIR" "$BIN_DIR"

# Auto-discover optional shared CP2K dependency prefix containing FFTW3 and LibXC headers/libs.
DEPS_DIR="${CP2K_DEPS_DIR:-}"
if [[ -z "$DEPS_DIR" ]]; then
  dir="$PILOT_DIR"
  while true; do
    if [[ -d "$dir/source/2026.2.1-cpu/deps/include" ]]; then
      DEPS_DIR="$dir/source/2026.2.1-cpu/deps"
      break
    elif [[ -d "$dir/source/2026.2.1-debug/deps/include" ]]; then
      DEPS_DIR="$dir/source/2026.2.1-debug/deps"
      break
    fi
    parent="$(dirname "$dir")"
    [[ "$parent" == "$dir" ]] && break
    dir="$parent"
  done
fi

INC_FLAGS=(-I"$PILOT_DIR/csrc" -I"$IR_DIR" -I"$SRC_DIR/aobasis" -I"$SRC_DIR/ot" -I"$SRC_DIR/pw" -I"$SRC_DIR/xc")
LIB_FLAGS=()
RPATH_FLAGS=()
if [[ -n "$DEPS_DIR" && -d "$DEPS_DIR/include" ]]; then
  INC_FLAGS+=(-I"$DEPS_DIR/include")
  for ld in "$DEPS_DIR/lib" "$DEPS_DIR/lib64"; do
    if [[ -d "$ld" ]]; then
      LIB_FLAGS+=(-L"$ld")
      RPATH_FLAGS+=(-Wl,-rpath,"$ld")
    fi
  done
fi

HAVE_LIBXC_FLAG=()
LIBXC_LINK=()
if [[ -n "$DEPS_DIR" && -f "$DEPS_DIR/include/xc.h" ]] || [[ -f "/usr/include/xc.h" ]]; then
  HAVE_LIBXC_FLAG=(-DHAVE_LIBXC)
  LIBXC_LINK=(-lxc)
fi

CC_BIN="${CC:-gcc}"
CXX_BIN="${CXX:-g++}"
SAN_FLAGS=(-O2 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror)

echo "=== [1/3] Building production MLIR AOT objects + ABI header into $IR_DIR ==="
bash "$PILOT_DIR/scripts/build_mlir_kernels.sh" "$IR_DIR"

echo "=== [2/3] Compiling consolidated src/ subsystems + Regions 2-8 ASan/UBSan legality tests ==="
# Remaining pilot bridges (vdW & Grid)
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$PILOT_DIR/csrc/cp2k_mlir_vdw_bridge.cpp" -o "$BIN_DIR/vdw_bridge.o"
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$PILOT_DIR/csrc/cp2k_mlir_grid_bridge.cpp" -o "$BIN_DIR/grid_bridge.o"

# Consolidated production XC/PBE subsystem (src/xc/)
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$SRC_DIR/xc/xc_gga_ops.cpp" -o "$BIN_DIR/xc_gga_ops.o"
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$SRC_DIR/xc/xc_pbe_driver.cpp" -o "$BIN_DIR/xc_pbe_driver.o"

# Consolidated production PW/FFT subsystem (src/pw/)
for f in pw_fft_plan pw_fft_exec pw_ops pw_c_api; do
  "$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -D__FFTW3 -c \
    "$SRC_DIR/pw/${f}.cpp" -o "$BIN_DIR/${f}.o"
done

# Consolidated production Core PP subsystem (src/aobasis/)
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$SRC_DIR/aobasis/core_ppl_integrals.cpp" -o "$BIN_DIR/core_ppl_integrals.o"
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$SRC_DIR/aobasis/core_ppnl_contraction.cpp" -o "$BIN_DIR/core_ppnl_contraction.o"

# Region 2: vdW
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$PILOT_DIR/tests/test_region2_legality.c" "$BIN_DIR/vdw_bridge.o" \
  "$IR_DIR/vdw_energy_mlir.o" "$IR_DIR/vdw_q0_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ -lfftw3 -lm -o "$BIN_DIR/test_region2"

# Region 3: XC GGA + LibXC
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" "${HAVE_LIBXC_FLAG[@]}" \
  "$PILOT_DIR/tests/test_region3_xc_legality.c" "$BIN_DIR/xc_gga_ops.o" \
  "$IR_DIR/xc_gga_kernels_mlir.o" "$IR_DIR/xc_libxc_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ "${LIBXC_LINK[@]}" -lm -o "$BIN_DIR/test_region3"

# Region 4: Grid Collocate/Integrate
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$PILOT_DIR/tests/test_region4_grid_legality.c" "$BIN_DIR/grid_bridge.o" \
  "$IR_DIR/grid_move_center_mlir.o" "$IR_DIR/grid_collocate_mlir.o" "$IR_DIR/grid_integrate_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ -lm -o "$BIN_DIR/test_region4"

# Region 5 + 7B/C: PW / FFT / RKS Ray-Space XC — linked WITHOUT ot_kernels_mlir.o!
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$PILOT_DIR/tests/test_region5_pw_legality.c" \
  "$BIN_DIR/pw_fft_plan.o" "$BIN_DIR/pw_fft_exec.o" "$BIN_DIR/pw_ops.o" "$BIN_DIR/pw_c_api.o" \
  "$IR_DIR/pw_kernels_mlir.o" "$IR_DIR/linalg_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ -lfftw3 -lm -o "$BIN_DIR/test_region5"

# Region 6 MLIR linalg & OT kernel unit test
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" -I"$IR_DIR" \
  "$PILOT_DIR/tests/test_linalg_ot_kernels.cpp" \
  "$IR_DIR/linalg_kernels_mlir.o" "$IR_DIR/ot_kernels_mlir.o" \
  -lm -o "$BIN_DIR/test_linalg_ot"

# Region 7A: Built-in PBE RKS/UKS (d1 + d0 + padded tails)
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$PILOT_DIR/tests/test_region7_pbe_legality.cpp" "$BIN_DIR/xc_pbe_driver.o" \
  "$IR_DIR/xc_pbe_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lm -o "$BIN_DIR/test_region7_pbe"

# Region 8 MLIR kernel unit test
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" -I"$IR_DIR" \
  "$PILOT_DIR/tests/test_core_kernels.cpp" \
  "$IR_DIR/core_kernels_mlir.o" \
  -lm -o "$BIN_DIR/test_core_kernels"

# Region 8: Core PPL & PPNL subsystem
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$PILOT_DIR/tests/test_region8_core_legality.cpp" \
  "$BIN_DIR/core_ppl_integrals.o" "$BIN_DIR/core_ppnl_contraction.o" \
  "$IR_DIR/core_kernels_mlir.o" \
  -lm -o "$BIN_DIR/test_region8_core"

# Independent 113-bit quad-precision + finite-difference math accuracy suite (when libquadmath is available)
RUN_MATH_QUAD=0
if [[ "$("$CXX_BIN" -print-file-name=libquadmath.so)" != "libquadmath.so" ]]; then
  "$CXX_BIN" -std=gnu++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
    "$PILOT_DIR/tests/test_math_accuracy.cpp" "$BIN_DIR/vdw_bridge.o" \
    "$IR_DIR/vdw_energy_mlir.o" "$IR_DIR/vdw_q0_kernels_mlir.o" \
    "$IR_DIR/xc_libxc_kernels_mlir.o" "$IR_DIR/xc_pbe_kernels_mlir.o" \
    "$IR_DIR/ot_kernels_mlir.o" "$IR_DIR/core_kernels_mlir.o" \
    "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lquadmath -lm -o "$BIN_DIR/test_math_accuracy"
  RUN_MATH_QUAD=1
fi

# Optional Region 6 MPI+BLAS OT subsystem test (when mpicxx + OpenBLAS/LAPACK are available)
RUN_OT_MPI=0
MPICXX_BIN="${MPICXX:-$(command -v mpicxx 2>/dev/null || true)}"
MPIRUN_BIN="${MPIRUN:-$(command -v mpirun 2>/dev/null || true)}"
BLAS_LINK=()
if [[ "$("$CXX_BIN" -print-file-name=libopenblas.so)" != "libopenblas.so" ]]; then
  BLAS_LINK=(-lopenblas)
elif [[ "$("$CXX_BIN" -print-file-name=liblapack.so)" != "liblapack.so" ]]; then
  BLAS_LINK=(-llapack -lblas)
fi
if [[ -n "$MPICXX_BIN" && -n "$MPIRUN_BIN" && ${#BLAS_LINK[@]} -gt 0 ]]; then
  for f in ot_distributed_ops ot_preconditioner ot_minimizer ot_c_api; do
    "$MPICXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -D__parallel -c \
      "$SRC_DIR/ot/${f}.cpp" -o "$BIN_DIR/${f}.o"
  done
  "$MPICXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -D__parallel \
    "$PILOT_DIR/tests/test_region6_ot_legality.cpp" \
    "$BIN_DIR/ot_distributed_ops.o" "$BIN_DIR/ot_preconditioner.o" \
    "$BIN_DIR/ot_minimizer.o" "$BIN_DIR/ot_c_api.o" \
    "$IR_DIR/linalg_kernels_mlir.o" "$IR_DIR/ot_kernels_mlir.o" \
    "${BLAS_LINK[@]}" -lm -o "$BIN_DIR/test_region6_ot"
  RUN_OT_MPI=1
fi

echo "=== [3/3] Running standalone legality suites under ASan+UBSan (1T & 2T) ==="
NON_MPI_SUITES=(
  test_region2 test_region3 test_region4 test_region5
  test_linalg_ot test_region7_pbe test_core_kernels test_region8_core
)
if [[ "$RUN_MATH_QUAD" -eq 1 ]]; then
  NON_MPI_SUITES+=(test_math_accuracy)
fi
for nt in 1 2; do
  echo "--- OMP_NUM_THREADS=$nt (detect_leaks=1) ---"
  for t in "${NON_MPI_SUITES[@]}"; do
    OMP_NUM_THREADS="$nt" ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
      "$BIN_DIR/$t"
  done
done

if [[ "$RUN_OT_MPI" -eq 1 ]]; then
  echo "--- Region 6 OT MPI+ASan+UBSan (1x1T & 2x2T) ---"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ASAN_OPTIONS=detect_leaks=0 \
    UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    "$MPIRUN_BIN" --oversubscribe -np 1 "$BIN_DIR/test_region6_ot"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 ASAN_OPTIONS=detect_leaks=0 \
    UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    "$MPIRUN_BIN" --oversubscribe -np 2 "$BIN_DIR/test_region6_ot"
  echo "ALL $(( ${#NON_MPI_SUITES[@]} + 1 )) ASan+UBSan LEGALITY SUITES PASSED (incl. Region 6 MPI 1x1T & 2x2T)."
else
  echo "ALL ${#NON_MPI_SUITES[@]} NON-MPI ASan+UBSan LEGALITY SUITES PASSED (1T & 2T; mpicxx/BLAS not found for Region 6 MPI)."
fi
