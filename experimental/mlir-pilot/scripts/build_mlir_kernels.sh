#!/usr/bin/env bash
# Unified AOT MLIR compilation entry point for CP2K MLIR Pilot (Regions 1-8).
# Delegates to the official MLIR Python bindings compiler (`schedule-library/compile_mlir.py`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
LIB_DIR="$PILOT_DIR/schedule-library"
IR_DIR="${1:-$PILOT_DIR/ir}"
if [[ $# -gt 0 ]]; then
  shift
fi

TARGET="${TARGET:-x86_avx512}"
MCPU="${MCPU:-native}"

# shellcheck source=../schedule-library/_find_mlir_python.sh
source "$LIB_DIR/_find_mlir_python.sh"
PY_BIN="$(resolve_mlir_python "$PILOT_DIR")"

EXTRA_ARGS=()
[[ -n "${MLIR_JOBS:-}" ]] && EXTRA_ARGS+=(--jobs "$MLIR_JOBS")
[[ "${MLIR_VERBOSE:-0}" == "1" ]] && EXTRA_ARGS+=(--verbose)
exec env PYTHONDONTWRITEBYTECODE=1 "$PY_BIN" "$LIB_DIR/compile_mlir.py" build \
  --out-dir "$IR_DIR" --target "$TARGET" --mcpu "$MCPU" "${EXTRA_ARGS[@]}" "$@"
