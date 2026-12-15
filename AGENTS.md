# CP2K Development

Research-oriented CP2K fork focused on numerical methods, performance, and maintainability.

## Principles

- Reason from physics, mathematics, and computational structure; treat existing algorithms and architecture as revisable.
- Optimize root causes and complete computational regions (data flow, memory, communication), including integration costs.
- Preserve scientific correctness against independent mathematical references; compare performance at equivalent numerical accuracy.
- Prefer modern C/C++, MLIR, and established libraries for new computational work and substantial refactoring; preserve effective existing Fortran.
- Choose implementation strategies independently and revise plans based on evidence.

## Workspace & Guardrails

- Respect concurrent work and worktree isolation; read `../AGENTS.md` when present for local variant context.
- Use `tools/cp2k-dev` (or a workspace-shared `cp2k-dev` launcher; optional worktree budgets in `../cp2k-dev.local.toml`) by default; drop to native tools when specialized investigation requires it.
- Keep temporary scripts, logs, experiments, profiling, and intermediate outputs in worktree-local `tmp/`; reuse version-controlled benchmark profiles in `tools/benchmarks/` and optional workspace-shared baselines/datasets in `shared/`.
- Keep validation proportional to risk and reuse valid builds, caches, and baselines; avoid redundant runs, exhaustive sweeps, and resource contention.
- Consult [DEVELOP.md](DEVELOP.md) selectively for architecture/modernization, numerical accuracy policy, compiler/MLIR infrastructure, performance engineering, and validation/diagnostics, and [docs/development/engineering-knowledge-handbook.md](docs/development/engineering-knowledge-handbook.md) for subsystem maps, mathematical contracts, and benchmark provenance. Keep detailed derivations, designs, and experimental results in dedicated technical docs.
- Never write external code-index or knowledge-graph artifacts (e.g., `graphify-out/`) inside a git worktree.
