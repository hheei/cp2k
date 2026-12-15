#!/usr/bin/env bash
# Host-neutral ASan + UBSan standalone legality & numerical parity runner for CP2K MLIR Pilot.
# Builds all production MLIR AOT objects + ABI header into a temporary directory, compiles all 4
# C++20 bridges and Regions 2-7 legality tests with -Wall -Wextra -Werror + ASan/UBSan (1T & 2T).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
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
    fi
    parent="$(dirname "$dir")"
    [[ "$parent" == "$dir" ]] && break
    dir="$parent"
  done
fi

INC_FLAGS=(-I"$PILOT_DIR/csrc" -I"$IR_DIR")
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

echo "=== [1/3] Building production MLIR AOT objects into $IR_DIR ==="
bash "$PILOT_DIR/scripts/build_mlir_kernels.sh" "$IR_DIR"

echo "=== [2/3] Compiling C++20 bridges + Regions 2-7 ASan/UBSan legality tests ==="
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -D__FFTW3 -c \
  "$PILOT_DIR/csrc/cp2k_mlir_vdw_bridge.cpp" -o "$BIN_DIR/vdw_bridge.o"
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$PILOT_DIR/csrc/cp2k_mlir_xc_bridge.cpp" -o "$BIN_DIR/xc_bridge.o"
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$PILOT_DIR/csrc/cp2k_mlir_grid_bridge.cpp" -o "$BIN_DIR/grid_bridge.o"
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -D__FFTW3 -c \
  "$PILOT_DIR/csrc/cp2k_mlir_pw.cpp" -o "$BIN_DIR/pw_bridge.o"

"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$PILOT_DIR/tests/test_region2_legality.c" "$BIN_DIR/vdw_bridge.o" \
  "$IR_DIR/vdw_energy_mlir.o" "$IR_DIR/vdw_q0_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ -lfftw3 -lm -o "$BIN_DIR/test_region2"

"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" "${HAVE_LIBXC_FLAG[@]}" \
  "$PILOT_DIR/tests/test_region3_xc_legality.c" "$BIN_DIR/xc_bridge.o" \
  "$IR_DIR/xc_gga_kernels_mlir.o" "$IR_DIR/xc_libxc_kernels_mlir.o" "$IR_DIR/xc_pbe_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ "${LIBXC_LINK[@]}" -lm -o "$BIN_DIR/test_region3"

"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$PILOT_DIR/tests/test_region4_grid_legality.c" "$BIN_DIR/grid_bridge.o" \
  "$IR_DIR/grid_move_center_mlir.o" "$IR_DIR/grid_collocate_mlir.o" "$IR_DIR/grid_integrate_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ -lm -o "$BIN_DIR/test_region4"

# Link PW strictly against pw_kernels_mlir.o + linalg_kernels_mlir.o (NO ot_kernels_mlir.o!)
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$PILOT_DIR/tests/test_region5_pw_legality.c" "$BIN_DIR/pw_bridge.o" \
  "$IR_DIR/pw_kernels_mlir.o" "$IR_DIR/linalg_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ -lfftw3 -lm -o "$BIN_DIR/test_region5"

"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" -I"$IR_DIR" \
  "$PILOT_DIR/tests/test_linalg_ot_kernels.cpp" \
  "$IR_DIR/linalg_kernels_mlir.o" "$IR_DIR/ot_kernels_mlir.o" \
  -lm -o "$BIN_DIR/test_linalg_ot"

"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" -I"$IR_DIR" \
  "$PILOT_DIR/tests/test_core_kernels.cpp" \
  "$IR_DIR/core_kernels_mlir.o" \
  -lm -o "$BIN_DIR/test_core_kernels"

"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$PILOT_DIR/tests/test_region7_pbe_legality.cpp" "$BIN_DIR/xc_bridge.o" \
  "$IR_DIR/xc_gga_kernels_mlir.o" "$IR_DIR/xc_libxc_kernels_mlir.o" "$IR_DIR/xc_pbe_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lm -o "$BIN_DIR/test_region7_pbe"

echo "=== [3/3] Running all 7 legality suites under ASan+UBSan (1T & 2T, detect_leaks=1) ==="
for nt in 1 2; do
  echo "--- OMP_NUM_THREADS=$nt ---"
  for t in test_region2 test_region3 test_region4 test_region5 test_linalg_ot test_core_kernels test_region7_pbe; do
    OMP_NUM_THREADS="$nt" ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
      "$BIN_DIR/$t"
  done
done

echo "ALL 7 ASan+UBSan LEGALITY SUITES PASSED (1T & 2T)."
