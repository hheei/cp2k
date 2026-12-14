#!/usr/bin/env bash
# Reproducible AOT MLIR compilation script for CP2K vdW_energy_half pilot.
# Compiles pure semantic payload IR + separate Transform Dialect schedule
# into native PIC object code while saving every intermediate IR stage.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
MLIR_DIR="$PILOT_DIR/mlir"
IR_DIR="${1:-$PILOT_DIR/ir}"
SCHEDULE="${SCHEDULE:-$MLIR_DIR/vdw_energy_schedule.mlir}"
MCPU="${MCPU:-native}"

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
cp "$MLIR_DIR/vdw_energy_payload.mlir" "$IR_DIR/00_input_linalg.mlir"

# Stage 1: Producer-consumer fusion, sibling loop fusion, q2/q1 tiling & peeling
"$MLIR_OPT" "$IR_DIR/00_input_linalg.mlir" \
  --transform-preload-library="transform-library-paths=$SCHEDULE" \
  --transform-interpreter="entry-point=fuse_and_tile" \
  --canonicalize --cse \
  -o "$IR_DIR/01_fused_tiled.mlir"

# Stage 2: 2-stage SIMD vectorization (vertical 2D dotcol + tree 1D dotred),
# transfer hoisting, and sibling q1-loop fusion across AVX-512 tiles
"$MLIR_OPT" "$IR_DIR/01_fused_tiled.mlir" \
  --transform-preload-library="transform-library-paths=$SCHEDULE" \
  --transform-interpreter="entry-point=vectorize" \
  --loop-invariant-subset-hoisting \
  --canonicalize --cse \
  --transform-interpreter="entry-point=fuse_q1" \
  --canonicalize --cse \
  -o "$IR_DIR/02_vectorized.mlir"

# Stage 3: Inline single-mode kernels into batch drivers, one-shot bufferize
# in-place, and eliminate all intermediate tensor allocations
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

# Stage 4: Lower to LLVM dialect with bare-pointer C ABI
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

# Stage 5: Translate to LLVM IR, optimize, and AOT compile to PIC object
"$MLIR_TRANSLATE" --mlir-to-llvmir "$IR_DIR/04_llvm_dialect.mlir" -o "$IR_DIR/05_llvm_ir_raw.ll"
"$OPT_BIN" -O3 -mcpu="$MCPU" -S "$IR_DIR/05_llvm_ir_raw.ll" -o "$IR_DIR/05_llvm_ir.ll"
"$LLC_BIN" -O3 -mcpu="$MCPU" -fp-contract=fast -relocation-model=pic "$IR_DIR/05_llvm_ir.ll" -o "$IR_DIR/06_native.s"
"$LLC_BIN" -O3 -mcpu="$MCPU" -fp-contract=fast -relocation-model=pic -filetype=obj "$IR_DIR/05_llvm_ir.ll" -o "$IR_DIR/vdw_energy_mlir.o"

# Verify zero heap allocations, zero copies, and full inlining into batch drivers
if grep -q "memref\.alloc(" "$IR_DIR/03_bufferized.mlir"; then
  echo "ERROR: Unexpected memref.alloc found in 03_bufferized.mlir!" >&2
  exit 1
fi
if grep -qE "\bmalloc\b|\bmemcpy\b|\bmemrefCopy\b" "$IR_DIR/05_llvm_ir.ll"; then
  echo "ERROR: Unexpected malloc/memcpy/memrefCopy found in 05_llvm_ir.ll!" >&2
  exit 1
fi
if grep -q "call.*@vdw_kernel_" "$IR_DIR/05_llvm_ir.ll"; then
  echo "ERROR: Expected @vdw_kernel_* to be fully inlined into @vdw_batch_*!" >&2
  exit 1
fi

echo "Built MLIR AOT object: $IR_DIR/vdw_energy_mlir.o (schedule=$(basename "$SCHEDULE"), mcpu=$MCPU)"
