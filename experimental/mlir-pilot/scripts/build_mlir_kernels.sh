#!/usr/bin/env bash
# Reproducible AOT MLIR compilation script for CP2K MLIR Pilot (Region 1 + Region 2A + Region 2B).
# Compiles pure semantic payload IR + reusable Schedule Library transforms/targets into native
# PIC object code while saving every intermediate IR stage and asserting 0 heap allocations.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
MLIR_DIR="$PILOT_DIR/mlir"
LIB_DIR="$PILOT_DIR/schedule-library"
IR_DIR="${1:-$PILOT_DIR/ir}"
SCHEDULE="${SCHEDULE:-$MLIR_DIR/vdw_energy_schedule.mlir}"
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

mkdir -p "$IR_DIR"

# ---------------------------------------------------------------------------
# 1. Region 1 (Pilot v1): vdW_energy_half packed-ray kernel (kept for Checkpoints 0b/1/2)
# ---------------------------------------------------------------------------
cp "$MLIR_DIR/vdw_energy_payload.mlir" "$IR_DIR/00_input_linalg.mlir"

"$MLIR_OPT" "$IR_DIR/00_input_linalg.mlir" \
  --transform-preload-library="transform-library-paths=$SCHEDULE" \
  --transform-interpreter="entry-point=fuse_and_tile" \
  --canonicalize --cse \
  -o "$IR_DIR/01_fused_tiled.mlir"

"$MLIR_OPT" "$IR_DIR/01_fused_tiled.mlir" \
  --transform-preload-library="transform-library-paths=$SCHEDULE" \
  --transform-interpreter="entry-point=vectorize" \
  --loop-invariant-subset-hoisting \
  --canonicalize --cse \
  --transform-interpreter="entry-point=fuse_q1" \
  --canonicalize --cse \
  -o "$IR_DIR/02_vectorized.mlir"

"$MLIR_OPT" "$IR_DIR/02_vectorized.mlir" \
  --inline --canonicalize --cse \
  --empty-tensor-to-alloc-tensor \
  --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops=false" \
  --canonicalize --cse \
  --drop-equivalent-buffer-results \
  --promote-buffers-to-stack \
  --buffer-deallocation-pipeline \
  --convert-bufferization-to-memref \
  --mem2reg \
  --canonicalize --cse --loop-invariant-code-motion \
  -o "$IR_DIR/03_bufferized.mlir"

"$MLIR_OPT" "$IR_DIR/03_bufferized.mlir" \
  --convert-vector-to-scf="full-unroll=true" \
  --expand-strided-metadata \
  --lower-affine \
  --convert-scf-to-cf \
  --convert-vector-to-llvm="reassociate-fp-reductions=true" \
  --convert-math-to-llvm \
  --finalize-memref-to-llvm \
  --convert-func-to-llvm="use-bare-ptr-memref-call-conv=1" \
  --convert-arith-to-llvm \
  --convert-cf-to-llvm \
  --reconcile-unrealized-casts \
  -o "$IR_DIR/04_llvm_dialect.mlir"

"$MLIR_TRANSLATE" --mlir-to-llvmir "$IR_DIR/04_llvm_dialect.mlir" -o "$IR_DIR/05_llvm_ir_raw.ll"
"$OPT_BIN" -O3 -mcpu="$MCPU" -S "$IR_DIR/05_llvm_ir_raw.ll" -o "$IR_DIR/05_llvm_ir.ll"
"$LLC_BIN" -O3 -mcpu="$MCPU" -fp-contract=fast -relocation-model=pic "$IR_DIR/05_llvm_ir.ll" -o "$IR_DIR/06_native.s"
"$LLC_BIN" -O3 -mcpu="$MCPU" -fp-contract=fast -relocation-model=pic -filetype=obj "$IR_DIR/05_llvm_ir.ll" -o "$IR_DIR/vdw_energy_mlir.o"

if grep -q "memref\.alloc(" "$IR_DIR/03_bufferized.mlir"; then
  echo "ERROR: Unexpected memref.alloc found in 03_bufferized.mlir!" >&2
  exit 1
fi
if grep -qE "\bmalloc\b|\bmemcpy\b|\bmemrefCopy\b" "$IR_DIR/05_llvm_ir.ll"; then
  echo "ERROR: Unexpected malloc/memcpy/memrefCopy found in 05_llvm_ir.ll!" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 2. Region 2A + 2B via Reusable Schedule Library
# ---------------------------------------------------------------------------
source "$LIB_DIR/transforms/buffer_elimination.sh"
source "$LIB_DIR/targets/${TARGET}.env"
BASE_LIBS_CSV="$LIB_DIR/transforms/multi_consumer_fusion.mlir,$LIB_DIR/transforms/producer_consumer_fusion.mlir,$LIB_DIR/transforms/register_tiling.mlir,$LIB_DIR/transforms/small_contraction.mlir,$LIB_DIR/transforms/vector_reduction.mlir"

build_sched_lib_obj() {
  local payload="$1" pipeline="$2" obj_name="$3"
  local sub="$IR_DIR/$payload"
  mkdir -p "$sub"
  local libs="${BASE_LIBS_CSV},$LIB_DIR/targets/${TARGET}.mlir,$LIB_DIR/pipelines/${pipeline}.mlir"

  cp "$LIB_DIR/payloads/${payload}.mlir" "$sub/00_input.mlir"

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
  "$OPT_BIN" -O3 -mcpu="$MCPU" -S "$sub/05_raw.ll" -o "$sub/05_opt.ll"
  "$LLC_BIN" -O3 -mcpu="$MCPU" -fp-contract=fast -relocation-model=pic "$sub/05_opt.ll" -o "$sub/06_native.s"
  "$LLC_BIN" -O3 -mcpu="$MCPU" -fp-contract=fast -relocation-model=pic -filetype=obj "$sub/05_opt.ll" -o "$IR_DIR/${obj_name}"

  if grep -q "memref\.alloc(" "$sub/03_buf.mlir"; then
    echo "ERROR: Unexpected memref.alloc found in $sub/03_buf.mlir!" >&2
    exit 1
  fi
  if grep -qE "\bmalloc\b|\bmemrefCopy\b" "$sub/05_opt.ll"; then
    echo "ERROR: Unexpected malloc/memrefCopy found in $sub/05_opt.ll!" >&2
    exit 1
  fi
}

build_sched_lib_obj "vdw_spline_batch"   "cpu_memory_bound"  "vdw_spline_batch_mlir.o"
build_sched_lib_obj "vdw_accum_batch"    "cpu_memory_bound"  "vdw_accum_batch_mlir.o"
build_sched_lib_obj "vdw_energy_inplace" "cpu_compute_bound" "vdw_energy_inplace_mlir.o"

echo "Built MLIR AOT objects in $IR_DIR (target=$TARGET, mcpu=$MCPU): vdw_energy_mlir.o, vdw_spline_batch_mlir.o, vdw_accum_batch_mlir.o, vdw_energy_inplace_mlir.o"
