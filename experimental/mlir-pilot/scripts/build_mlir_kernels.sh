#!/usr/bin/env bash
# Unified AOT MLIR compilation entry point for CP2K MLIR Pilot (Regions 1-5).
# Delegates to the official MLIR Python bindings compiler (`schedule-library/compile_mlir.py`).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
PILOT_DIR="$(dirname "$SCRIPT_DIR")"
COMPILER_PY="$PILOT_DIR/schedule-library/compile_mlir.py"
IR_DIR="${1:-$PILOT_DIR/ir}"
TARGET="${TARGET:-x86_avx512}"
MCPU="${MCPU:-native}"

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
exec env PYTHONDONTWRITEBYTECODE=1 "$PY_BIN" "$COMPILER_PY" build \
  --out-dir "$IR_DIR" --target "$TARGET" --mcpu "$MCPU" "${EXTRA_ARGS[@]}"
