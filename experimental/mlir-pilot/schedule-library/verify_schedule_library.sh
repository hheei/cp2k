#!/usr/bin/env bash
# End-to-end 48-case verification matrix (12 payloads x 4 targets) via official MLIR Python bindings.
set -euo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
OUT_ROOT="${1:-/tmp/mlir-sched-lib-verify}"

DEFAULT_MLIR_PY="/home/chlo/.local/share/cp2k/dependencies/mlir-20-python/.pixi/envs/default/bin/python3"
if [[ -n "${MLIR_PYTHON:-}" && -x "${MLIR_PYTHON}" ]]; then
  PY_BIN="$MLIR_PYTHON"
elif [[ -x "$DEFAULT_MLIR_PY" ]]; then
  PY_BIN="$DEFAULT_MLIR_PY"
elif command -v python3 >/dev/null 2>&1 && python3 -c "import mlir.ir" >/dev/null 2>&1; then
  PY_BIN="$(command -v python3)"
else
  echo "ERROR: Python with official MLIR bindings (`import mlir.ir`) not found. Set MLIR_PYTHON." >&2
  exit 1
fi

EXTRA_ARGS=()
[[ -n "${MLIR_JOBS:-}" ]] && EXTRA_ARGS+=(--jobs "$MLIR_JOBS")
exec env PYTHONDONTWRITEBYTECODE=1 "$PY_BIN" "$LIB_DIR/compile_mlir.py" verify \
  --out-dir "$OUT_ROOT" "${EXTRA_ARGS[@]}"
