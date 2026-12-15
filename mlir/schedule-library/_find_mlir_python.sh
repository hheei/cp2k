# Shared host-neutral discovery for the Python interpreter providing official MLIR bindings.
# Sourced by scripts/build_mlir_kernels.sh and schedule-library/verify_schedule_library.sh.
# Resolution order:
#   1. $MLIR_PYTHON (explicit override)
#   2. Active `python3` in PATH with `import mlir.ir` (honors activated Pixi/Conda/Spack/HPC env)
#   3. Optional repo-provisioned `<workspace>/dependencies/mlir-20-python` convenience location

resolve_mlir_python() {
  local start_dir="${1:-$(pwd -P)}"
  if [[ -n "${MLIR_PYTHON:-}" && -x "${MLIR_PYTHON}" ]]; then
    printf '%s\n' "$MLIR_PYTHON"
    return 0
  fi

  if command -v python3 >/dev/null 2>&1 && python3 -c "import mlir.ir" >/dev/null 2>&1; then
    command -v python3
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

  echo "ERROR: Python with official MLIR 20 bindings ('mlir-python-bindings == 20.1.7', import mlir.ir) not found." >&2
  echo "       Provision once outside git worktrees:" >&2
  echo "         tools/cp2k-dev configure --mlir --setup-mlir" >&2
  echo "       or manually via Pixi:" >&2
  echo "         mkdir -p <cp2k-root>/dependencies/mlir-20-python && cp mlir/toolchain/pixi.{toml,lock} <cp2k-root>/dependencies/mlir-20-python/ && pixi install --locked --manifest-path <cp2k-root>/dependencies/mlir-20-python/pixi.toml" >&2
  echo "       or pass MLIR_PYTHON=/path/to/python3 explicitly." >&2
  return 1
}
