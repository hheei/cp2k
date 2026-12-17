# Halo packing: was the temporary inherited from upstream?

**No.** The fork introduced the Z-slice argument in `c088de5` (unpack-add)
and `18d5836` (pack and unpack-copy). The upstream section assignments and
pre-MLIR Fortran loops showed no volume-dependent temporary in the tested
pack and unpack-add extracts. The [compiler comparison](halo-pack-3d-codegen.md)
explains why the fork's slice was expensive with `ifx` but not GNU Fortran.

## Source history

The upstream base is [CP2K v2026.2](https://github.com/cp2k/cp2k/blob/67b5da876dd6a76b8b021d5a04d1c81ba79a4c50/src/pw/realspace_grid_types.F#L1054-L1067).
The local shallow boundary hides its parent `c92cc08b` from traversal; the
commit object still records that parent. The first downstream commit is
`1457d56`. The `2026.2.3` installation used for numerical comparisons reports
`57da755`, already a fork revision.

| Revision | Halo buffer use in `src/pw/realspace_grid_types.F` |
| --- | --- |
| `67b5da8` (`v2026.2`) | Allocate communication buffers per shift. Pack by 3D section assignment (1054–1067); add received data in place (1142–1157). No C boundary. |
| `d5da74a` through `57da755` | Remap persistent scratch to contiguous 3D pointers. Three Fortran wrappers loop over Z and Y, copying or adding contiguous X rows (1155–1272 in `57da755`). |
| `c088de5` (parent `76d37de`) | First `BIND(C)` assumed-size array call with a Z slice: `halo_unpack_add_3d` passes `src(:, :, INT(z_lo):INT(z_hi))`. |
| `18d5836` (parent `42dad1b`) | `halo_pack_3d` passes the `dst` slice and `halo_unpack_copy_3d` the `src` slice. In contrast, `copy_3d_box` passes whole arrays and offsets. |
| `fefa3a3` / `3da5d09` | The three calls remain after removal of the MLIR guards and renaming to `cp2k_hpc_*`. The [C2-64 build](README.md#capture-c2-64) and pre-fix revision have identical file contents (lines 1228, 1275, 1328). |
| `2294a2e` | Explicit-shape packed buffers and first-element association remove the slice temporaries. |
| `7db6057` | The three wrappers share `halo_thread_planes` for OpenMP partitioning. |

See the [current wrappers](../../../src/pw/realspace_grid_types.F#L1227-L1333)
and [C entry points](../../../src/pw/pw_c_api.cpp#L435-L453).

## Upstream `67b5da8` vs. `57da755` Disassembly and Z1-Scale 2T Replay

* **Question**: Does upstream `67b5da8` inline OpenMP 3D section syntax (`send_buf_3d_down(..., lb:ub) = rs%r(..., lb:ub)` and `rs%r(..., lb:ub) = rs%r(..., lb:ub) + recv_buf_3d_down(:, :, lb:ub)`) materialize a volume-scaling (`nx * ny * nz_slice`) stack or heap temporary under ileqm's `ifx` release flags?
* **Extraction & Toolchain**: Faithful module extracting `67b5da8:1054-1067` (`upstream_pack_67b5da8`), `67b5da8:1142-1157` (`upstream_unpack_add_67b5da8`), and `57da755:1155-1229` (`baseline_halo_pack_3d_57da755`, `baseline_halo_unpack_add_3d_57da755`) using matching `rs%r` (`CONTIGUOUS, POINTER`) and `ALLOCATABLE` / `CONTIGUOUS` buffer types, compiled on `comput26` (Xeon Gold 6326, `956744`) with `ifx (IFX) 2026.2.0 20261001` using the exact flags recorded for `realspace_grid_types.F` in the contract build (`-O3 -xHOST -qopenmp -fPIC -g -traceback -free -stand f08 -fpp -D__MAX_CONTR=4 -fp-model consistent -fpscomp logicals -D__HAS_IEEE_EXCEPTIONS -pthread -fiopenmp`).
* **Replay Workload**: Synthetic Z1 Grid-1 scale (`270 x 270 x 450`, `8x8x1`, `border = 35` -> local `rs%r` `104 x 104 x 450`) under `OMP_NUM_THREADS=2`, `OMP_STACKSIZE=64M`, `MKL_NUM_THREADS=1`, pinned via `srun --cpu-bind=cores`, interleaved ABBA repetitions against an independent triple-`DO` FP64 reference with cancellation.

### Observed Disassembly (`objdump -dr -Mintel`, `nm -u`)

* **Undefined runtime calls (`nm -u`)**: Only `__intel_avx_rep_memcpy`, `__kmpc_fork_call`, `omp_get_max_threads`, `omp_get_num_threads`, and `omp_get_thread_num`. Zero calls to `malloc`, `for_alloc_allocatable`, or `__chkstk`.
* **`upstream_pack_67b5da8_.DIR.OMP.PARALLEL.2`** vs. **`baseline_halo_pack_3d_57da755_.DIR.OMP.PARALLEL.2`**:
  * Both allocate a **fixed `152 B` (`sub rsp, 0x98`) of local stack space in addition to saved registers**, independent of box volume.
  * When `nx = ub(1) - lb(1) + 1 > 12` (`cmp r9, 0xc`), both emit an 8x-unrolled `y`-loop calling `__intel_avx_rep_memcpy(dst_row, src_row, nx * 8)` directly per row (`nx = 34 -> 272 B/call`), writing into the final destination buffer without an intermediate temp. When `nx <= 12`, both fall back to inline `vmovups ymm` / `vmovsd xmm` row stores.
* **`upstream_unpack_add_67b5da8_.DIR.OMP.PARALLEL.2`** vs. **`baseline_halo_unpack_add_3d_57da755_.DIR.OMP.PARALLEL.2`**:
  * Both allocate **fixed local stack adjustments (`24 B` via `sub rsp, 0x18` in `67b5da8`; `8 B` alignment push in `57da755`)** with zero `memcpy` or allocator calls.
  * Both fuse the 3D addition into an in-place AVX2 triple loop (`vmovupd ymm0`, `vaddpd ymm0, ymm0, [...]`, `vmovupd`) plus scalar tail.

### Synthetic Z1-Scale 2T Replay Results (`comput26`, `ulimit -s unlimited`)

| Box Case (`nx x ny x nz`, total MiB, MiB/thread) | Repetitions (ABBA) | Kernel | `max \|diff\|` vs. ref | `upstream_67b5da8` min / med / p75 (us) | `baseline_57da755` min / med / p75 (us) |
| --- | --- | --- | --- | --- | --- |
| `Z1-G1-idir2` (`34 x 35 x 450`, `4.086 MiB`, `2.043 MiB`/T) | 40 | Pack | `0.00E+00` | `330.00 / 346.00 / 355.00` | `332.00 / 352.00 / 361.00` |
| `Z1-G1-idir2` (`34 x 35 x 450`, `4.086 MiB`, `2.043 MiB`/T) | 40 | Unpack+Add | `0.00E+00` | `278.00 / 297.00 / 301.00` | `280.00 / 299.00 / 305.00` |
| `Z1-G1-idir1` (`34 x 104 x 450`, `12.140 MiB`, `6.070 MiB`/T) | 30 | Pack | `0.00E+00` | `1277.00 / 1327.00 / 1345.00` | `1297.00 / 1314.00 / 1345.00` |
| `Z1-G1-idir1` (`34 x 104 x 450`, `12.140 MiB`, `6.070 MiB`/T) | 30 | Unpack+Add | `0.00E+00` | `1130.00 / 1153.00 / 1163.00` | `1154.00 / 1165.00 / 1173.00` |

* **Memory:** `VmHWM` was `186220 KiB` after each variant. The high-water mark
  alone cannot exclude temporary allocation. The fixed stack adjustments and
  absence of allocation calls in the outlined loops are the decisive evidence.
* **Interpretation**: In `67b5da8` pack and `57da755` `halo_pack_3d`, `__intel_avx_rep_memcpy` performs **only the necessary `src -> dst` row copy** (`nx * 8` bytes). That is mechanically distinct from the `fefa3a3` fork bug, where passing a `CONTIGUOUS` Z-slice `(:, :, INT(z_lo):INT(z_hi))` to a `BIND(C) DIMENSION(*)` dummy allocates and copies a **volume-scaling per-thread temporary** on top of the C++ box copy.
* **Limitations**: Isolated synthetic OpenMP replay (`OMP_NUM_THREADS=2`, contiguous `rs%r` and `buf` bounds matching Z1 Grid 1) rather than a full upstream `67b5da8` CP2K build/run. Does not test arbitrary non-contiguous actual arguments.

---

## Decision and Reproducibility

* **Decision**: **Close** upstream provenance check. No upstream volume-scaling temporary reproduces in `67b5da8` (`v2026.2`) or `57da755` under CP2K's `ifx` release flags; the [extra copies](intel-avx-rep-memcpy.md) originate in the fork’s `BIND(C)` slice arguments.
* **Reproduce**:

```sh
# 1. Verify git lineage & pre-fix fefa3a3 vs 3da5d09 equivalence
git cat-file -p 'v2026.2^{commit}'
git rev-list --max-parents=0 --all
git merge-base v2026.2 57da755
git merge-base v2026.2 3da5d09
git diff --stat fefa3a3 3da5d09 -- src/pw/realspace_grid_types.F
git log --oneline -S 'INT(z_lo):INT(z_hi)' 67b5da8..3da5d09 -- src/pw/realspace_grid_types.F

# 2. Build, disassemble, and run Z1-scale 2T replay (scratch: tmp/phase2c/affinity/upstream-check/)
ifx -O3 -xHOST -qopenmp -fPIC -g -traceback -free -stand f08 -fpp \
    -D__MAX_CONTR=4 -fp-model consistent -fpscomp logicals -D__HAS_IEEE_EXCEPTIONS \
    -pthread -fiopenmp -c halo_repro_mod.F90 -o halo_repro_mod.o
ifx -O3 -xHOST -qopenmp -fPIC -g -traceback -free -stand f08 -fpp \
    -D__MAX_CONTR=4 -fp-model consistent -fpscomp logicals -D__HAS_IEEE_EXCEPTIONS \
    -pthread -fiopenmp halo_repro_mod.o replay_z1.F90 -o replay_z1
objdump -dr -Mintel halo_repro_mod.o > objdump_dr.txt
OMP_NUM_THREADS=2 OMP_STACKSIZE=64M MKL_NUM_THREADS=1 ./replay_z1
```
