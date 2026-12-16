#!/usr/bin/env bash
# End-to-end multi-target verification matrix (all registered payloads x 7 targets) via official MLIR Python bindings.
set -euo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd "$LIB_DIR/../.." && pwd -P)"
OUT_ROOT="${1:-$REPO_ROOT/tmp/mlir-verify}"
if [[ $# -gt 0 ]]; then
  shift
fi

# shellcheck source=_find_mlir_python.sh
source "$LIB_DIR/_find_mlir_python.sh"
PY_BIN="$(resolve_mlir_python "$LIB_DIR")"

EXTRA_ARGS=()
[[ -n "${MLIR_JOBS:-}" ]] && EXTRA_ARGS+=(--jobs "$MLIR_JOBS")
[[ "${MLIR_VERBOSE:-0}" == "1" ]] && EXTRA_ARGS+=(--verbose)
exec env PYTHONDONTWRITEBYTECODE=1 "$PY_BIN" "$LIB_DIR/compile_mlir.py" verify \
  --out-dir "$OUT_ROOT" "${EXTRA_ARGS[@]}" "$@"
