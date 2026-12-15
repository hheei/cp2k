#!/usr/bin/env bash
# Unified AOT MLIR compilation script for CP2K MLIR Pilot (Regions 1, 2A, 2B, 3, 4, 5).
# Generates all parametric vdW + XC + Grid + PW payloads via gen_*_payloads.py,
# compiling them through the SINGLE reusable Schedule Library pipeline and
# asserting 0 heap allocations (memref.alloc / malloc / memrefCopy).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
LIB_DIR="$PILOT_DIR/schedule-library"
GEN_VDW_PY="$LIB_DIR/generators/gen_vdw_payloads.py"
GEN_XC_PY="$LIB_DIR/generators/gen_xc_payloads.py"
GEN_PBE_PY="$LIB_DIR/generators/gen_pbe_payloads.py"
GEN_GRID_PY="$LIB_DIR/generators/gen_grid_payloads.py"
GEN_PW_PY="$LIB_DIR/generators/gen_pw_payloads.py"
GEN_OT_PY="$LIB_DIR/generators/gen_ot_payloads.py"
GEN_CORE_PY="$LIB_DIR/generators/gen_core_payloads.py"
IR_DIR="${1:-$PILOT_DIR/ir}"
MCPU="${MCPU:-native}"
TARGET="${TARGET:-x86_avx512}"

# Discover MLIR 20 tools (system PATH or local self-contained user prefix)
MLIR_LOCAL_ROOT="${MLIR_ROOT:-/home/chlo/.local/share/cp2k/dependencies/mlir-20/root}"
if command -v mlir-opt-20 >/dev/null 2>&1; then
  MLIR_OPT="$(command -v mlir-opt-20)"
  MLIR_TRANSLATE="$(command -v mlir-translate-20)"
elif command -v mlir-opt >/dev/null 2>&1; then
  MLIR_OPT="$(command -v mlir-opt)"
  MLIR_TRANSLATE="$(command -v mlir-translate)"
elif [[ -x "$MLIR_LOCAL_ROOT/usr/lib/llvm-20/bin/mlir-opt" ]]; then
  MLIR_OPT="$MLIR_LOCAL_ROOT/usr/lib/llvm-20/bin/mlir-opt"
  MLIR_TRANSLATE="$MLIR_LOCAL_ROOT/usr/lib/llvm-20/bin/mlir-translate"
  export LD_LIBRARY_PATH="$MLIR_LOCAL_ROOT/usr/lib/llvm-20/lib:$MLIR_LOCAL_ROOT/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  echo "ERROR: mlir-opt (LLVM 20) not found. Set MLIR_ROOT or install mlir-20-tools." >&2
  exit 1
fi

OPT_BIN="${LLVM_OPT:-/usr/lib/llvm-20/bin/opt}"
LLC_BIN="${LLVM_LLC:-/usr/lib/llvm-20/bin/llc}"
[[ -x "$OPT_BIN" ]] || OPT_BIN="$(command -v opt)"
[[ -x "$LLC_BIN" ]] || LLC_BIN="$(command -v llc)"

source "$LIB_DIR/transforms/buffer_elimination.sh"
source "$LIB_DIR/targets/${TARGET}.env"
TARGET_VF="${TARGET_VF:-8}"

GEN_DIR="$IR_DIR/gen_payloads"
mkdir -p "$IR_DIR" "$GEN_DIR"
PYTHONDONTWRITEBYTECODE=1 python3 "$GEN_VDW_PY"  --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$GEN_XC_PY"   --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$GEN_PBE_PY"  --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$GEN_PW_PY"   --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$GEN_OT_PY"   --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$GEN_CORE_PY" --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$GEN_GRID_PY" --out-dir "$GEN_DIR" --payload all --vf "$TARGET_VF"
HOST_TRIPLE="${TARGET_TRIPLE:-}"
if [[ -z "$HOST_TRIPLE" && "$TARGET" == x86_* ]]; then
  HOST_TRIPLE="x86_64-unknown-linux-gnu"
fi
TRIPLE_ARGS=()
[[ -n "$HOST_TRIPLE" ]] && TRIPLE_ARGS=(-mtriple="$HOST_TRIPLE")
BASE_LIBS_CSV="$LIB_DIR/transforms/multi_consumer_fusion.mlir,$LIB_DIR/transforms/producer_consumer_fusion.mlir,$LIB_DIR/transforms/register_tiling.mlir,$LIB_DIR/transforms/small_contraction.mlir,$LIB_DIR/transforms/vector_reduction.mlir,$LIB_DIR/transforms/masked_vectorization.mlir"

build_sched_lib_obj() {
  local payload="$1" pipeline="$2" obj_name="$3"
  local sub="$IR_DIR/$payload"
  mkdir -p "$sub"
  local libs="${BASE_LIBS_CSV},$LIB_DIR/targets/${TARGET}.mlir,$LIB_DIR/pipelines/${pipeline}.mlir"

  cp "$GEN_DIR/${payload}.mlir" "$sub/00_input.mlir"

  "$MLIR_OPT" "$sub/00_input.mlir" \
    --transform-preload-library="transform-library-paths=$libs" \
    --transform-interpreter="entry-point=stage1_fuse_and_tile" \
    --canonicalize --cse \
    -o "$sub/01_tiled.mlir"

  "$MLIR_OPT" "$sub/01_tiled.mlir" \
    --transform-preload-library="transform-library-paths=$libs" \
    --transform-interpreter="entry-point=stage2_vectorize" \
    --loop-invariant-subset-hoisting --canonicalize --cse \
    --transform-interpreter="entry-point=stage3_post_hoist" \
    --canonicalize --cse \
    -o "$sub/02_vec.mlir"

  "$MLIR_OPT" "$sub/02_vec.mlir" "${MLIR_BUFFER_ELIM_PASSES[@]}" -o "$sub/03_buf.mlir"

  "$MLIR_OPT" "$sub/03_buf.mlir" \
    --convert-vector-to-scf="full-unroll=true" \
    --expand-strided-metadata --lower-affine --convert-scf-to-cf \
    "$TARGET_VEC_PASS" \
    --convert-math-to-llvm --finalize-memref-to-llvm \
    --convert-func-to-llvm="use-bare-ptr-memref-call-conv=1" \
    --convert-arith-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts \
    -o "$sub/04_llvm.mlir"

  "$MLIR_TRANSLATE" --mlir-to-llvmir "$sub/04_llvm.mlir" -o "$sub/05_raw.ll"
  "$OPT_BIN" "${TRIPLE_ARGS[@]}" -O3 -mcpu="$MCPU" -S "$sub/05_raw.ll" -o "$sub/05_opt.ll"
  "$LLC_BIN" "${TRIPLE_ARGS[@]}" -O3 -mcpu="$MCPU" -fp-contract=fast -relocation-model=pic "$sub/05_opt.ll" -o "$sub/06_native.s"
  "$LLC_BIN" "${TRIPLE_ARGS[@]}" -O3 -mcpu="$MCPU" -fp-contract=fast -relocation-model=pic -filetype=obj "$sub/05_opt.ll" -o "$IR_DIR/${obj_name}"

  if grep -q "memref\.alloc(" "$sub/03_buf.mlir"; then
    echo "ERROR: Unexpected memref.alloc found in $sub/03_buf.mlir!" >&2
    exit 1
  fi
  if grep -qE "\bmalloc\b|\bmemrefCopy\b" "$sub/05_opt.ll"; then
    echo "ERROR: Unexpected malloc/memrefCopy found in $sub/05_opt.ll!" >&2
    exit 1
  fi
}

build_sched_lib_obj "vdw_energy_packed" "cpu_compute_bound" "vdw_energy_mlir.o"
build_sched_lib_obj "vdw_q0_kernels"    "cpu_memory_bound"  "vdw_q0_kernels_mlir.o"
build_sched_lib_obj "xc_gga_kernels"    "cpu_memory_bound"  "xc_gga_kernels_mlir.o"
build_sched_lib_obj "xc_libxc_kernels"  "cpu_memory_bound"  "xc_libxc_kernels_mlir.o"
build_sched_lib_obj "xc_pbe_kernels"    "cpu_memory_bound"  "xc_pbe_kernels_mlir.o"
build_sched_lib_obj "grid_move_center"  "cpu_masked_span"   "grid_move_center_mlir.o"
build_sched_lib_obj "grid_collocate"    "cpu_masked_span"   "grid_collocate_mlir.o"
build_sched_lib_obj "grid_integrate"    "cpu_masked_span"   "grid_integrate_mlir.o"
build_sched_lib_obj "pw_kernels"        "cpu_memory_bound"  "pw_kernels_mlir.o"
build_sched_lib_obj "ot_kernels"        "cpu_memory_bound"  "ot_kernels_mlir.o"
build_sched_lib_obj "core_kernels"      "cpu_memory_bound"  "core_kernels_mlir.o"

echo "Built unified Schedule-Library MLIR AOT objects in $IR_DIR (target=$TARGET, mcpu=$MCPU): vdw_energy_mlir.o, vdw_q0_kernels_mlir.o, xc_gga_kernels_mlir.o, xc_libxc_kernels_mlir.o, xc_pbe_kernels_mlir.o, grid_move_center_mlir.o, grid_collocate_mlir.o, grid_integrate_mlir.o, pw_kernels_mlir.o, ot_kernels_mlir.o, core_kernels_mlir.o"
