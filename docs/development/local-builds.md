# Local CP2K 2026.2.1 builds

Develop and integrate selected updates from `upstream` (cp2k/cp2k) in
`2026.2.1-debug`. Run tests locally and check that upstream merges have not
restored CI configuration. Fast-forward `main` to a tested commit and
publish that branch to `origin` (hheei/cp2k).

In each production worktree, run `git merge --ff-only main` when ready
to update `2026.2.1-cpu` or `2026.2.1-amd-cuda`. Keep the three local worktrees
at `<cp2k-root>/source/<branch>/worktree` so promotion preserves their build
trees. The published branch needs no separate build directory.

Run `tools/build_utils/local-build.sh` from the desired checkout. Add `install`
to update that profile's `install/`, or `deps` to build only DBCSR and Libxc.
Set `CMAKE_BUILD_PARALLEL_LEVEL` to limit concurrency. `RECONFIGURE=1` reruns
CMake with the existing cache. Each profile keeps its own `build/`, `deps/`,
`install/`, and `cache/`; no cache or object directory needs to be cleared.

## Local launchers

The local commands in `~/.local/bin` link to each profile's
`install/bin/cp2k.psmp`. All three builds include TRIC. Use the matching MPI
launcher, especially when switching between GNU and AOCC:

| Command | Profile | MPI launcher |
| --- | --- | --- |
| `cp2k.psmp`, `cp2k-cpu.psmp` | CPU | `/usr/bin/mpiexec` |
| `cp2k-debug.psmp` | Debug | `/usr/bin/mpiexec` |
| `cp2k-gpu.psmp` | AMD-CUDA | `~/.local/share/openmpi/install/4.1.8-aocc/bin/mpiexec` |

Check the installed revision and features with `cp2k.psmp --version`.
Changing a branch alone does not update the installed executable.

The GNU debug build uses `-O1 -g`; the CPU production build uses `-O3` and
native tuning. AMD-CUDA targets Zen 5 and CUDA `sm_120`. The build uses DBCSR
2.10.0 from the shared DBCSR source directory and Libxc 7.0.0 from
`<cp2k-root>/dependencies/libxc-7.0.0`. The patch
`tools/build_utils/libxc-7-stable-header.patch` is applied to that Libxc source
so reconfiguration preserves the generated header when its content is equal.

For incremental target builds and change-aware local testing without reinstalling, see `docs/development/cp2k-dev.md`.
