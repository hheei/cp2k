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
cp mlir/toolchain/pixi.toml mlir/toolchain/pixi.lock \
   <cp2k-root>/dependencies/mlir-20-python/
pixi install --locked --manifest-path <cp2k-root>/dependencies/mlir-20-python/pixi.toml
```

To point at an environment in another location, set `MLIR_PYTHON=/path/to/python3`
(or `-DCP2K_MLIR_PYTHON=/path/to/python3` in CMake).

## Target & CPU Selection (`CP2K_MLIR_TARGET` / `CP2K_MLIR_MCPU`)

`CP2K_MLIR_TARGET` defaults to `auto` and `CP2K_MLIR_MCPU` defaults to empty (`portable` target ISA: `x86-64-v4` for `x86_avx512`, `x86-64-v3` for `x86_avx2`, `+sve` for `arm_sve`), avoiding silent host-specific codegen leaks between HPC login and compute nodes:

| Scenario | Recommended CMake Options |
| --- | --- |
| Personal workstation (portable default) | `-DCP2K_USE_MLIR=ON` (`TARGET=auto`, `MCPU=""` → `x86-64-v4` / `x86-64-v3` / `+sve`) |
| Personal workstation (host-tuned) | `-DCP2K_USE_MLIR=ON -DCP2K_MLIR_MCPU=native` |
| Homogeneous HPC cluster | `-DCP2K_USE_MLIR=ON -DCP2K_MLIR_TARGET=x86_avx512 -DCP2K_MLIR_MCPU=znver4` (or `sapphirerapids`) |
| Heterogeneous HPC cluster | `-DCP2K_USE_MLIR=ON -DCP2K_MLIR_TARGET=x86_avx2` (`x86-64-v3` common ISA) |
| Cross-compilation | `-DCP2K_USE_MLIR=ON -DCP2K_MLIR_TARGET=arm_sve` (optional `-DCP2K_MLIR_MCPU=neoverse-v2`) |

## Platform & Backend Support Levels

| Capability | Status |
| --- | --- |
| Linux x86-64 MLIR build environment (`pixi.toml` / `pixi.lock`, `linux-64`) | Provisioned & locked |
| Cross-target AOT codegen verification (`x86_avx512`, `x86_avx2`, `arm_sve`, `sm_80` PTX) | Verified on Linux x86-64 |
| Linux ARM64 & macOS native MLIR build environments | No pinned `pixi.lock` yet (supply external `MLIR_PYTHON` / `MLIR_TOOLCHAIN_BIN`) |
| GPU production runtime execution | Not implemented (PTX codegen verified only) |
