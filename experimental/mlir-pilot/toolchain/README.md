# Reproducible MLIR Python Bindings Environment

This directory version-controls the `pixi` manifest and lockfile for the official
upstream MLIR Python bindings used by the CP2K MLIR AOT compiler.

## Supported Toolchain Matrix

| Component | Tested Version | Notes |
|---|---|---|
| `python` | `3.12.*` | Build-time only (zero runtime Python dependency in `cp2k.psmp`) |
| `mlir-python-bindings` | `20.1.7` (`conda-forge`) | Official upstream LLVM/MLIR Python bindings |
| `mlir` (`mlir-translate`, `opt`, `llc`) | `20.1.7` (`conda-forge`) | Coherent primary prefix bundled with the Python bindings |
| Host LLVM/MLIR (optional fallback) | `20.1.2` (Ubuntu `llvm-20` / `mlir-20-tools`) | Verified compatible via `MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin` |

## Shared Provisioning (Outside Git Worktrees)

Install once into a shared directory outside worktrees (auto-discovered by `CMakeLists.txt`,
`toolchain.py`, and shell entry points when placed under `<cp2k-root>/dependencies/mlir-20-python`):

```bash
mkdir -p <cp2k-root>/dependencies/mlir-20-python
cp experimental/mlir-pilot/toolchain/pixi.toml experimental/mlir-pilot/toolchain/pixi.lock \
   <cp2k-root>/dependencies/mlir-20-python/
pixi install --locked --manifest-path <cp2k-root>/dependencies/mlir-20-python/pixi.toml
```

To point at an environment in another location, set `MLIR_PYTHON=/path/to/python3`
(or `-DCP2K_MLIR_PYTHON=/path/to/python3` in CMake).
