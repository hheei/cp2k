# Local CP2K 2026.2.1 builds

Work in `2026.2.1-debug`. Advance `2026.2.1-cpu` and `2026.2.1-amd-cuda`
from a tested debug commit with `git merge --ff-only`. Each branch is checked
out at `<cp2k-root>/source/<branch>/worktree` so promotion preserves all three
build trees.

Run `tools/build_utils/local-build.sh` from the desired checkout. Add `install`
to update that profile's `install/`, or `deps` to build only DBCSR and Libxc.
Set `CMAKE_BUILD_PARALLEL_LEVEL` to limit concurrency. `RECONFIGURE=1` reruns
CMake with the existing cache. Each profile keeps its own `build/`, `deps/`,
`install/`, and `cache/`; no cache or object directory needs to be cleared.
Use the matching `mpiexec` with each installation: `/usr/bin/mpiexec` for GNU
and the AOCC OpenMPI launcher for AMD-CUDA.

The GNU debug build uses `-O1 -g`; the CPU production build uses `-O3` and
native tuning. AMD-CUDA targets Zen 5 and CUDA `sm_120`. The build uses DBCSR
2.10.0 from the shared DBCSR source directory and Libxc 7.0.0 from
`<cp2k-root>/dependencies/libxc-7.0.0`. The patch
`tools/build_utils/libxc-7-stable-header.patch` is applied to that Libxc source
so reconfiguration preserves the generated header when its content is equal.
