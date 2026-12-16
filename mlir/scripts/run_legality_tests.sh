#!/usr/bin/env bash
# Host-neutral ASan + UBSan standalone legality & numerical accuracy runner for CP2K MLIR kernels.
# Builds all registered production MLIR AOT objects + generated cp2k_mlir_kernels_abi.h, compiles the
# consolidated src/{xc,pw,ot,aobasis}/ production modules + mlir/csrc/ bridges and all subsystem
# legality & 113-bit math accuracy tests with -Wall -Wextra -Werror + ASan/UBSan.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
MLIR_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(cd "$MLIR_DIR/.." && pwd -P)"
SRC_DIR="$REPO_ROOT/src"
if [[ $# -gt 0 ]]; then
  OUT_DIR="$1"
else
  mkdir -p "$REPO_ROOT/tmp"
  OUT_DIR="$(mktemp -d "$REPO_ROOT/tmp/mlir-legality.XXXXXX")"
fi
# Keep standalone artifacts in their own subtree so pointing the runner at a CMake build dir
# never mixes test objects into `<build>/bin` or leaves a shadow `<build>/ir` next to `mlir/ir`.
IR_DIR="$OUT_DIR/mlir-legality/ir"
BIN_DIR="$OUT_DIR/mlir-legality/bin"
mkdir -p "$IR_DIR" "$BIN_DIR"

# Auto-discover optional dependency prefix relative to the active repository (FFTW3 / LibXC).
DEPS_DIR="${CP2K_DEPS_DIR:-}"
if [[ -z "$DEPS_DIR" ]]; then
  for cand in "$REPO_ROOT/../deps" "$REPO_ROOT/deps"; do
    if [[ -d "$cand/include" ]]; then
      DEPS_DIR="$(cd "$cand" && pwd -P)"
      break
    fi
  done
fi

INC_FLAGS=(-I"$MLIR_DIR/csrc" -I"$IR_DIR" -I"$SRC_DIR/aobasis" -I"$SRC_DIR/ot" -I"$SRC_DIR/pw" -I"$SRC_DIR/xc")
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
bash "$MLIR_DIR/scripts/build_mlir_kernels.sh" "$IR_DIR"

echo "=== [2/3] Compiling production src/ subsystems, bridges, and ASan/UBSan legality tests ==="
# Active bridges (vdW & Grid)
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$MLIR_DIR/csrc/cp2k_mlir_vdw_bridge.cpp" -o "$BIN_DIR/vdw_bridge.o"
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$MLIR_DIR/csrc/cp2k_mlir_grid_bridge.cpp" -o "$BIN_DIR/grid_bridge.o"

# Production XC/PBE subsystem (src/xc/)
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$SRC_DIR/xc/xc_gga_ops.cpp" -o "$BIN_DIR/xc_gga_ops.o"
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$SRC_DIR/xc/xc_pbe_driver.cpp" -o "$BIN_DIR/xc_pbe_driver.o"

# Production PW/FFT subsystem (src/pw/)
for f in pw_fft_plan pw_fft_exec pw_ops pw_c_api; do
  "$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -D__FFTW3 -c \
    "$SRC_DIR/pw/${f}.cpp" -o "$BIN_DIR/${f}.o"
done

# Production Core PP subsystem (src/aobasis/)
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$SRC_DIR/aobasis/core_ppl_integrals.cpp" -o "$BIN_DIR/core_ppl_integrals.o"
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -c \
  "$SRC_DIR/aobasis/core_ppnl_contraction.cpp" -o "$BIN_DIR/core_ppnl_contraction.o"

# Nonlocal vdW
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -D__FFTW3 -c \
  "$SRC_DIR/qs_dispersion_nonloc_kernels.c" -o "$BIN_DIR/qs_dispersion_nonloc_kernels.o"
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$MLIR_DIR/tests/test_vdw_legality.c" "$BIN_DIR/vdw_bridge.o" \
  "$BIN_DIR/qs_dispersion_nonloc_kernels.o" \
  "$IR_DIR/vdw_energy_mlir.o" "$IR_DIR/vdw_q0_kernels_mlir.o" \
  "$IR_DIR/pw_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ -lfftw3 -lm -o "$BIN_DIR/test_vdw_legality"

# XC GGA + LibXC
XC_LIBXC_OBJ=()
if [[ ${#HAVE_LIBXC_FLAG[@]} -gt 0 ]]; then
  "$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" -D__LIBXC -c \
    "$SRC_DIR/xc/xc_libxc_kernels.c" -o "$BIN_DIR/xc_libxc_kernels.o"
  XC_LIBXC_OBJ=("$BIN_DIR/xc_libxc_kernels.o")
fi
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" "${HAVE_LIBXC_FLAG[@]}" \
  "$MLIR_DIR/tests/test_xc_gga_legality.c" "$BIN_DIR/xc_gga_ops.o" "${XC_LIBXC_OBJ[@]}" \
  "$IR_DIR/xc_gga_kernels_mlir.o" "$IR_DIR/xc_libxc_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ "${LIBXC_LINK[@]}" -lm -o "$BIN_DIR/test_xc_gga_legality"

# Realspace Grid collocate/integrate
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$MLIR_DIR/tests/test_grid_legality.c" "$BIN_DIR/grid_bridge.o" \
  "$IR_DIR/grid_move_center_mlir.o" "$IR_DIR/grid_collocate_mlir.o" "$IR_DIR/grid_integrate_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ -lm -o "$BIN_DIR/test_grid_legality"

# Distributed PW / Half-Z FFT / Ray-Space XC (linked WITHOUT ot_kernels_mlir.o)
"$CC_BIN" -std=c11 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$MLIR_DIR/tests/test_pw_fft_legality.c" \
  "$BIN_DIR/pw_fft_plan.o" "$BIN_DIR/pw_fft_exec.o" "$BIN_DIR/pw_ops.o" "$BIN_DIR/pw_c_api.o" \
  "$IR_DIR/pw_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lstdc++ -lfftw3 -lm -o "$BIN_DIR/test_pw_fft_legality"

# OT portable C++ streaming helpers + MLIR p2m kernel unit test
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$MLIR_DIR/tests/test_ot_kernels.cpp" \
  "$IR_DIR/ot_kernels_mlir.o" \
  -lm -o "$BIN_DIR/test_ot_kernels"

# Built-in PBE RKS/UKS (d1 + d0 + padded tails)
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$MLIR_DIR/tests/test_pbe_legality.cpp" "$BIN_DIR/xc_pbe_driver.o" \
  "$IR_DIR/xc_pbe_kernels_mlir.o" \
  "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lm -o "$BIN_DIR/test_pbe_legality"

# Core PPL MLIR kernel unit test
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" -I"$IR_DIR" \
  "$MLIR_DIR/tests/test_core_kernels.cpp" \
  "$IR_DIR/core_kernels_mlir.o" \
  -lm -o "$BIN_DIR/test_core_kernels"

# Core PPL & PPNL subsystem
"$CXX_BIN" -std=c++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
  "$MLIR_DIR/tests/test_core_pp_legality.cpp" \
  "$BIN_DIR/core_ppl_integrals.o" "$BIN_DIR/core_ppnl_contraction.o" \
  "$IR_DIR/core_kernels_mlir.o" \
  -lm -o "$BIN_DIR/test_core_pp_legality"

# Independent 113-bit quad-precision + finite-difference math accuracy suite (when libquadmath is available)
RUN_MATH_QUAD=0
if [[ "$("$CXX_BIN" -print-file-name=libquadmath.so)" != "libquadmath.so" ]]; then
  "$CXX_BIN" -std=gnu++20 "${SAN_FLAGS[@]}" "${INC_FLAGS[@]}" \
    "$MLIR_DIR/tests/test_math_accuracy.cpp" "$BIN_DIR/vdw_bridge.o" \
    "$IR_DIR/vdw_energy_mlir.o" "$IR_DIR/vdw_q0_kernels_mlir.o" \
    "$IR_DIR/xc_libxc_kernels_mlir.o" "$IR_DIR/xc_pbe_kernels_mlir.o" \
    "$IR_DIR/ot_kernels_mlir.o" "$IR_DIR/core_kernels_mlir.o" \
    "${LIB_FLAGS[@]}" "${RPATH_FLAGS[@]}" -lquadmath -lm -o "$BIN_DIR/test_math_accuracy"
  RUN_MATH_QUAD=1
fi

# Optional MPI+BLAS OT subsystem test (when mpicxx + OpenBLAS/LAPACK are available)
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
    "$MLIR_DIR/tests/test_ot_legality.cpp" \
    "$BIN_DIR/ot_distributed_ops.o" "$BIN_DIR/ot_preconditioner.o" \
    "$BIN_DIR/ot_minimizer.o" "$BIN_DIR/ot_c_api.o" \
    "$IR_DIR/ot_kernels_mlir.o" \
    "${BLAS_LINK[@]}" -lm -o "$BIN_DIR/test_ot_legality"
  RUN_OT_MPI=1
fi

echo "=== [3/3] Running standalone legality suites under ASan+UBSan (1T & 2T) ==="
NON_MPI_SUITES=(
  test_vdw_legality test_xc_gga_legality test_grid_legality test_pw_fft_legality
  test_ot_kernels test_pbe_legality test_core_kernels test_core_pp_legality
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
  echo "--- OT MPI+ASan+UBSan (1x1T & 2x2T) ---"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ASAN_OPTIONS=detect_leaks=0 \
    UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    "$MPIRUN_BIN" --oversubscribe -np 1 "$BIN_DIR/test_ot_legality"
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 ASAN_OPTIONS=detect_leaks=0 \
    UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    "$MPIRUN_BIN" --oversubscribe -np 2 "$BIN_DIR/test_ot_legality"
  echo "ALL $(( ${#NON_MPI_SUITES[@]} + 1 )) ASan+UBSan LEGALITY SUITES PASSED (incl. OT MPI 1x1T & 2x2T)."
else
  echo "ALL ${#NON_MPI_SUITES[@]} NON-MPI ASan+UBSan LEGALITY SUITES PASSED (1T & 2T; mpicxx/BLAS not found for OT MPI)."
fi
