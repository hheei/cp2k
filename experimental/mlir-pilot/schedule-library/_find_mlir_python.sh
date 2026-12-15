# Shared host-neutral discovery for the Python interpreter providing official MLIR bindings.
# Sourced by scripts/build_mlir_kernels.sh and schedule-library/verify_schedule_library.sh.
# Resolution order:
#   1. $MLIR_PYTHON (explicit override)
#   2. Ancestor <workspace>/dependencies/mlir-20-python/.pixi/envs/default/bin/python3
#   3. `python3` in PATH with `import mlir.ir` available

resolve_mlir_python() {
  local start_dir="${1:-$(pwd -P)}"
  if [[ -n "${MLIR_PYTHON:-}" && -x "${MLIR_PYTHON}" ]]; then
    printf '%s\n' "$MLIR_PYTHON"
    return 0
  fi

  local dir="$start_dir"
  while true; do
    local cand="$dir/dependencies/mlir-20-python/.pixi/envs/default/bin/python3"
    if [[ -x "$cand" ]]; then
      printf '%s\n' "$cand"
      return 0
    fi
    local parent
    parent="$(dirname "$dir")"
    [[ "$parent" == "$dir" ]] && break
    dir="$parent"
  done

  if command -v python3 >/dev/null 2>&1 && python3 -c "import mlir.ir" >/dev/null 2>&1; then
    command -v python3
    return 0
  fi

  echo "ERROR: Python with official MLIR bindings (import mlir.ir) not found." >&2
  echo "       Provision experimental/mlir-pilot/toolchain/pixi.toml or set MLIR_PYTHON." >&2
  return 1
}
