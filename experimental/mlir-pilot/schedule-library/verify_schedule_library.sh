#!/usr/bin/env bash
# End-to-end verification matrix for the Reusable MLIR Schedule Library.
# Compiles 13 payloads (4 conceptual + 4 vdW + 1 XC + 3 Grid + 1 PW)
# x 4 pipelines x 4 hardware targets (x86_avx512, x86_avx2, arm_sve, nvidia_gpu)
# using ZERO custom C++ compiler passes!
set -euo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
OUT_ROOT="${1:-/tmp/mlir-sched-lib-verify}"
GEN_DIR="$OUT_ROOT/gen_payloads"
mkdir -p "$OUT_ROOT" "$GEN_DIR"
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_vdw_payloads.py" --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_xc_payloads.py"  --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_pbe_payloads.py" --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_pw_payloads.py"  --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_ot_payloads.py"  --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_core_payloads.py" --out-dir "$GEN_DIR" --payload all
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_grid_payloads.py" --out-dir "$GEN_DIR" --payload all --vf 8
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_grid_payloads.py" --out-dir "$GEN_DIR/vf4" --payload grid_collocate --vf 4
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_grid_payloads.py" --out-dir "$GEN_DIR/vf4" --payload grid_integrate --vf 4
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_grid_payloads.py" --out-dir "$GEN_DIR/gpu" --payload grid_collocate --vf 0
PYTHONDONTWRITEBYTECODE=1 python3 "$LIB_DIR/generators/gen_grid_payloads.py" --out-dir "$GEN_DIR/gpu" --payload grid_integrate --vf 0

resolve_payload_path() {
  local payload="$1" target="${2:-}"
  if [[ ( "$payload" == "grid_collocate" || "$payload" == "grid_integrate" ) && "$target" == "nvidia_gpu" ]]; then
    printf '%s\n' "$GEN_DIR/gpu/${payload}.mlir"
  elif [[ ( "$payload" == "grid_collocate" || "$payload" == "grid_integrate" ) && ( "$target" == "x86_avx2" || "$target" == "arm_sve" ) ]]; then
    printf '%s\n' "$GEN_DIR/vf4/${payload}.mlir"
  elif [[ -f "$GEN_DIR/${payload}.mlir" ]]; then
    printf '%s\n' "$GEN_DIR/${payload}.mlir"
  else
    printf '%s\n' "$LIB_DIR/payloads/${payload}.mlir"
  fi
}

MLIR_LOCAL_ROOT="${MLIR_ROOT:-/home/chlo/.local/share/cp2k/dependencies/mlir-20/root}"
MLIR_OPT="$MLIR_LOCAL_ROOT/usr/lib/llvm-20/bin/mlir-opt"
MLIR_TR="$MLIR_LOCAL_ROOT/usr/lib/llvm-20/bin/mlir-translate"
export LD_LIBRARY_PATH="$MLIR_LOCAL_ROOT/usr/lib/llvm-20/lib:$MLIR_LOCAL_ROOT/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
OPT_BIN="/usr/lib/llvm-20/bin/opt"
LLC_BIN="/usr/lib/llvm-20/bin/llc"

source "$LIB_DIR/transforms/buffer_elimination.sh"

TRANSFORM_LIBS=(
  "$LIB_DIR/transforms/multi_consumer_fusion.mlir"
  "$LIB_DIR/transforms/producer_consumer_fusion.mlir"
  "$LIB_DIR/transforms/register_tiling.mlir"
  "$LIB_DIR/transforms/small_contraction.mlir"
  "$LIB_DIR/transforms/vector_reduction.mlir"
  "$LIB_DIR/transforms/masked_vectorization.mlir"
)
BASE_LIBS_CSV="$(IFS=,; echo "${TRANSFORM_LIBS[*]}")"

run_cpu_case() {
  local payload="$1" pipeline="$2" target="$3"
  local tag="${payload}__${pipeline}__${target}"
  local dir="$OUT_ROOT/$tag"
  mkdir -p "$dir"
  source "$LIB_DIR/targets/${target}.env"

  local libs="${BASE_LIBS_CSV},$LIB_DIR/targets/${target}.mlir,$LIB_DIR/pipelines/${pipeline}.mlir"
  local payload_mlir
  payload_mlir="$(resolve_payload_path "$payload" "$target")"

  "$MLIR_OPT" "$payload_mlir" \
    --transform-preload-library="transform-library-paths=$libs" \
    --transform-interpreter="entry-point=stage1_fuse_and_tile" \
    --canonicalize --cse \
    -o "$dir/01_tiled.mlir"

  "$MLIR_OPT" "$dir/01_tiled.mlir" \
    --transform-preload-library="transform-library-paths=$libs" \
    --transform-interpreter="entry-point=stage2_vectorize" \
    --loop-invariant-subset-hoisting --canonicalize --cse \
    --transform-interpreter="entry-point=stage3_post_hoist" \
    --canonicalize --cse \
    -o "$dir/02_vec.mlir"

  "$MLIR_OPT" "$dir/02_vec.mlir" "${MLIR_BUFFER_ELIM_PASSES[@]}" -o "$dir/03_buf.mlir"

  "$MLIR_OPT" "$dir/03_buf.mlir" \
    --convert-vector-to-scf="full-unroll=true" \
    --expand-strided-metadata --lower-affine --convert-scf-to-cf \
    "$TARGET_VEC_PASS" \
    --convert-math-to-llvm --finalize-memref-to-llvm \
    --convert-func-to-llvm="use-bare-ptr-memref-call-conv=1" \
    --convert-arith-to-llvm --convert-cf-to-llvm --reconcile-unrealized-casts \
    -o "$dir/04_llvm.mlir"

  "$MLIR_TR" --mlir-to-llvmir "$dir/04_llvm.mlir" -o "$dir/05_raw.ll"
  "$OPT_BIN" "${OPT_FLAGS[@]}" -S "$dir/05_raw.ll" -o "$dir/05_opt.ll"
  "$LLC_BIN" "${LLC_FLAGS[@]}" "$dir/05_opt.ll" -o "$dir/06_out.${ASM_EXT}"

  local allocs mallocs asm_lines vec_hits
  allocs=$(grep -c "memref\.alloc(" "$dir/03_buf.mlir" || true)
  mallocs=$(grep -cE "\bmalloc\b|\bmemrefCopy\b" "$dir/05_opt.ll" || true)
  asm_lines=$(wc -l < "$dir/06_out.${ASM_EXT}")
  vec_hits=$(grep -cE "$VERIFY_REGEX" "$dir/06_out.${ASM_EXT}" || true)
  if [[ "$allocs" -ne 0 || "$mallocs" -ne 0 || "$vec_hits" -eq 0 ]]; then
    echo "[FAIL] $tag: allocs=$allocs mallocs=$mallocs vec_hits=$vec_hits" >&2
    exit 1
  fi
  printf "[PASS] %-22s | %-18s | %-10s | allocs=%d | malloc=%d | asm=%4d LOC | target_SIMD_insns=%d\n" \
    "$payload" "$pipeline" "$target" "$allocs" "$mallocs" "$asm_lines" "$vec_hits"
}

run_gpu_case() {
  local payload="$1" entry="$2"
  local tag="${payload}__gpu_fused_compute__nvidia_gpu"
  local dir="$OUT_ROOT/$tag"
  mkdir -p "$dir"
  source "$LIB_DIR/targets/nvidia_gpu.env"

  local libs="$LIB_DIR/targets/nvidia_gpu.mlir,$LIB_DIR/pipelines/gpu_fused_compute.mlir"
  local payload_mlir
  payload_mlir="$(resolve_payload_path "$payload" "nvidia_gpu")"

  "$MLIR_OPT" "$payload_mlir" \
    --transform-preload-library="transform-library-paths=$libs" \
    --transform-interpreter="entry-point=$entry" \
    --canonicalize --cse \
    --empty-tensor-to-alloc-tensor \
    --one-shot-bufferize="bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map" \
    --canonicalize --cse --drop-equivalent-buffer-results --promote-buffers-to-stack \
    --convert-bufferization-to-memref --canonicalize --cse --mem2reg \
    --convert-linalg-to-loops \
    --scf-forall-to-parallel --gpu-map-parallel-loops \
    --convert-parallel-loops-to-gpu --gpu-kernel-outlining \
    -o "$dir/03_gpu_outlined.mlir"

  "$MLIR_OPT" "$dir/03_gpu_outlined.mlir" \
    --pass-pipeline="builtin.module(gpu.module(strip-debuginfo,expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-gpu-to-nvvm,reconcile-unrealized-casts))" \
    -o "$dir/04_nvvm.mlir"

  python3 - "$dir/04_nvvm.mlir" "$dir/04_kernel_only.mlir" << 'PY'
import re, sys
txt = open(sys.argv[1]).read()
mods = re.findall(r"gpu\.module @\w+.*?\{(.*?)\n  \}\n", txt, re.S)
assert mods, "gpu.module not found in " + sys.argv[1]
seen_decls = set()
out_lines = ["module {"]
for m in mods:
    for line in m.splitlines():
        if re.match(r"\s*llvm\.func @__nv_\w+\(", line):
            if line.strip() in seen_decls:
                continue
            seen_decls.add(line.strip())
        out_lines.append(line)
out_lines.append("}")
open(sys.argv[2], "w").write("\n".join(out_lines) + "\n")
PY

  "$MLIR_TR" --mlir-to-llvmir "$dir/04_kernel_only.mlir" -o "$dir/05_raw.ll"
  "$OPT_BIN" "${OPT_FLAGS[@]}" -S "$dir/05_raw.ll" -o "$dir/05_opt.ll"
  "$LLC_BIN" "${LLC_FLAGS[@]}" "$dir/05_opt.ll" -o "$dir/06_out.ptx"

  local ptx_lines entries fmas
  ptx_lines=$(wc -l < "$dir/06_out.ptx")
  entries=$(grep -c "\.visible \.entry" "$dir/06_out.ptx" || true)
  fmas=$(grep -cE "fma\.rn\.f64|add\.(rn\.)?f64|mul\.(rn\.)?f64" "$dir/06_out.ptx" || true)
  if [[ "$entries" -eq 0 || "$fmas" -eq 0 ]]; then
    echo "[FAIL] $tag: entries=$entries fmas=$fmas" >&2
    exit 1
  fi
  printf "[PASS] %-22s | %-18s | %-10s | entries=%d | fp64_ops=%2d | ptx=%4d LOC\n" \
    "$payload" "gpu_fused_compute" "nvidia_gpu" "$entries" "$fmas" "$ptx_lines"
}

echo "=== Reusable MLIR Schedule Library Verification Matrix (15 Payloads x 4 Targets = 60 Compilations) ==="
for payload in vdw_energy weighted_contraction vdw_energy_packed; do
  for target in x86_avx512 x86_avx2 arm_sve; do
    run_cpu_case "$payload" "cpu_compute_bound" "$target"
  done
  run_gpu_case "$payload" "stage1_gpu_compute"
done

for payload in vdw_spline xc_postprocess vdw_q0_kernels xc_gga_kernels xc_libxc_kernels xc_pbe_kernels pw_kernels ot_kernels core_kernels; do
  for target in x86_avx512 x86_avx2 arm_sve; do
    run_cpu_case "$payload" "cpu_memory_bound" "$target"
  done
  run_gpu_case "$payload" "stage1_gpu_memory"
done

for payload in grid_move_center grid_collocate grid_integrate; do
  for target in x86_avx512 x86_avx2 arm_sve; do
    run_cpu_case "$payload" "cpu_masked_span" "$target"
  done
  run_gpu_case "$payload" "stage1_gpu_grid"
done

echo ""
echo "=== Exact LOC Accounting (Schedule Library) ==="
for sub in generators payloads transforms targets pipelines; do
  echo "--- $sub/ ---"
  find "$LIB_DIR/$sub" -maxdepth 1 -type f | sort | xargs wc -l
done
