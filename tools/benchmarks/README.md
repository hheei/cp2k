# Declarative Benchmark Suite (`tools/benchmarks/`)

Version-controlled TOML benchmark profiles and CP2K input files consumed by `tools/cp2k-dev bench` (and optionally overridden or extended via `<shared>/benchmarks/` or worktree-local `../benchmarks/`).

## Commands

```shell
# List available profiles and levels
tools/cp2k-dev bench --list

# Run the default lightweight level ("quick")
tools/cp2k-dev bench vdw

# Explicitly run a larger level
tools/cp2k-dev bench vdw --level production

# Save a clean, validated baseline with full provenance to shared/baselines/
tools/cp2k-dev bench vdw --save-baseline cpu-vdw-quick

# Compare against a saved baseline
tools/cp2k-dev bench vdw --baseline cpu-vdw-quick

# Interleaved A/B runtime toggle comparison on the same binary
tools/cp2k-dev bench vdw --compare CP2K_VDW_PERSIST_WS=0,1 --repeats 3

# Compare any two saved benchmark results or baselines offline
tools/cp2k-dev compare cpu-vdw-quick tmp/bench/<run>/result.json
```

## Profile Schema

```toml
[mybench]
description = "Short description"
metrics = ["CP2K", "qs_energies", "scf_env_do_scf"]
requires_flags = ["libxc", "fftw3"]

[mybench.quick]
input = "inputs/my-quick.inp"      # relative to tools/benchmarks/, shared/, or repo root
ranks = 2
threads = 1
repeats = 1
warmup = 0
wisdom = false

[mybench.production]
input = "inputs/my-production.inp"
ranks = 8
threads = [1, 2]
repeats = 3
warmup = 1
wisdom = true
```

- Placeholders supported in inputs:
  - `__WISDOM_PATH__`: replaced automatically with a per-`(ranks, threads)` FFTW wisdom file inside worktree-local `tmp/bench/.../`.
  - `__DATASETS_DIR__`: replaced automatically with `<shared>/datasets` when an external `shared/` directory is present.
- All scratch files, logs, wisdom files, and raw `result.json` stay strictly in worktree-local `tmp/bench/`.
