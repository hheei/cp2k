# `halo_pack_3d`: when does the compiler copy the packed buffer?

**Accept the explicit-shape buffer and first-element argument.** The original
slice was contiguous, but `ifx 2026.2.0` copied it at both generic `-O2` and
production `-O3 -xHOST`. GNU Fortran 12.4 and 13.3 passed it directly. Both
compilers passed the new form directly in every tested configuration.

The same generic `ifx` executable reproduced the failure on a Xeon Gold 6326
and a Ryzen 9 9950X with 4 MiB OpenMP worker stacks. With an 8 MiB worker stack
on the Ryzen, the copy remained but the run completed. The stack allocation
belongs to the generated code; the available worker stack determines whether
it fits. Neither Intel hardware nor host-specific optimization is required.

## Background and Tested Code Forms

Previous C2 profiling ([`__intel_avx_rep_memcpy`](intel-avx-rep-memcpy.md))
and Z1 stack debugging ([`Z1 4 MiB thread-stack failure`](../cupc-ileqm-hybrid.md#z1-4-mib-thread-stack-failure))
observed compiler-generated slice copies and stack overflow in the Intel
`ifx` build. Two source forms are compared here:

* **Variant A (baseline `3da5d09:src/pw/realspace_grid_types.F:1197-1238`)**:
  `dst` is `REAL(KIND=dp), DIMENSION(lb(1):, lb(2):, lb(3):), CONTIGUOUS,
  INTENT(OUT)` (remapped by caller as `ASYNCHRONOUS, CONTIGUOUS, POINTER,
  DIMENSION(:, :, :) :: send_buf_3d`, line `1390-1392`). Inside `!$OMP
  PARALLEL`, each active thread calls `cp2k_hpc_pack_3d_box_dp(..., dst(:, :,
  INT(z_lo):INT(z_hi)))`.
* **Variant B (`2294a2e`, [wrapper after refactoring](../../../src/pw/realspace_grid_types.F#L1227-L1253))**:
  `dst` uses explicit bounds `DIMENSION(lb(1):ub(1), lb(2):ub(2),
  lb(3):ub(3))` (without `CONTIGUOUS`), guarded against empty boxes on all
  three axes, and passes scalar element `dst(lb(1), lb(2), INT(z_lo))` to
  `cp2k_hpc_pack_3d_box_dp`. Note that the `CP2K` patch covers
  `halo_pack_3d`, `halo_unpack_add_3d`, and `halo_unpack_copy_3d`; this study
  isolates `halo_pack_3d`.

## Standalone ABI-Faithful Reproducer

Scratch location: `source/dev/worktree/tmp/phase2c/hybrid/halo-repro/`
(remote archive/run under `h-hybrid/halo_repro/`):

* `halo_pack_callee.c`:
  `cp2k_hpc_pack_3d_box_dp` (`BIND(C)` `DIMENSION(*)` ABI). Records the exact
  observed `dst` and `src` pointer received by C per OpenMP thread without
  adding `C_LOC` to Fortran dummy arguments (preserving dummy ABI semantics),
  compares against the expected buffer slice address computed from the caller's
  `halo_buf` base, classifies `DIRECT` vs `STACK_TEMP` (via `pthread_attr_getstack`
  bounds) vs `HEAP_TEMP`, and executes the 3D box copy so Fortran verifies
  `COUNT(packed /= reference) == 0`.
* `halo_pack_repro.F90`:
  Models a Z1-sized per-rank box (`35 x 104 x 450` doubles, `OMP_NUM_THREADS=2`
  -> `225` z-planes/thread = `6,552,000 B = 6.25 MiB` slice/thread) and a small
  box (`35 x 104 x 20` -> `284.4 KiB`/thread) using an `ASYNCHRONOUS,
  CONTIGUOUS, POINTER, DIMENSION(:, :, :)` `send_buf_3d` (matching
  `realspace_grid_types.F:1390-1392`). Tests Variant A (`halo_pack_3d_A`) and
  Variant B (`halo_pack_3d_B`) identically.

## Controlled Compiler, Flag, and Hardware Matrix

Host 1 runs were compiled and executed on `comput26` (dual-socket Intel Xeon
Gold 6326, Slurm job `956744`, serialized via `.hydrogen-956744.lock`, `ulimit -c 0`).
Host 2 runs executed on local AMD Ryzen 9 9950X (`Ubuntu 24.04`, `ulimit -s = 8192 KiB`).

Exact compiler versions and flags tested:

* **`ifx_prod`** (`ifx (IFX) 2026.2.0 20261001`, production flags from
  `compile_commands.json` on `realspace_grid_types.F`):
  `-O3 -xHOST -qopenmp -fPIC -g -traceback -free -stand f08 -fpp -D__MAX_CONTR=4 -fp-model consistent -fpscomp logicals -D__HAS_IEEE_EXCEPTIONS -pthread -fiopenmp`
* **`ifx_o2`** (`ifx 2026.2.0`, generic, no `-xHOST`):
  `-O2 -qopenmp -g -free -stand f08 -pthread -fiopenmp`
* **`ifx_heap`** (`ifx 2026.2.0`): `ifx_prod` flags + `-heap-arrays`
* **`gfortran_o2` / `gfortran_prod`** (`GCC 12.4.0` on `comput26`; `GCC 13.3.0` on AMD):
  `-O2 -fopenmp -g -ffree-form -std=f2008` and `-O3 -march=native -fopenmp -g -ffree-form -std=f2008`

| Build / Host | `OMP_STACKSIZE` (worker `tid=1` bytes) | Variant A (`small`, `0.28 MiB`) | Variant A (`z1_A`, `6.25 MiB`) | Variant B (`z1_B`, `6.25 MiB`) | Value mismatches |
| --- | --- | --- | --- | --- | --- |
| `ifx_prod` / `comput26` | default (`4,194,432`) | `STACK_TEMP` (`tid=0,1`) | **SIGSEGV** (`rc=139`) | `DIRECT`, `rc=0` | `0` (`small` A, `z1_B`) |
| `ifx_o2` / `comput26` | default (`4,194,432`) | `STACK_TEMP` (`tid=0,1`) | **SIGSEGV** (`rc=139`) | `DIRECT`, `rc=0` | `0` (`small` A, `z1_B`) |
| `ifx_heap` / `comput26` | default (`4,194,432`) | `HEAP_TEMP` (`tid=0,1`) | `HEAP_TEMP`, `rc=0` | `DIRECT`, `rc=0` | `0` (`z1_A`, `z1_B`) |
| `gfortran_o2` / `comput26` | default (`2,097,152`) | `DIRECT`, `rc=0` | `DIRECT`, `rc=0` | `DIRECT`, `rc=0` | `0` (all) |
| `gfortran_prod` / `comput26` | default (`2,097,152`) | `DIRECT`, `rc=0` | `DIRECT`, `rc=0` | `DIRECT`, `rc=0` | `0` (all) |
| **`repro_ifx_o2` (exact `comput26` bin) / AMD 9950X** | default (`8,388,736`) | `STACK_TEMP` (`tid=0,1`) | `STACK_TEMP`, `rc=0` | `DIRECT`, `rc=0` | `0` (all) |
| **`repro_ifx_o2` (exact `comput26` bin) / AMD 9950X** | `4M` (`4,194,432`) | — | **SIGSEGV** (`rc=139`) | `DIRECT`, `rc=0` | `0` (`z1_B`) |
| `gfortran_o2` / `13.3.0` / AMD 9950X | `4M` (`4,194,304`) | — | `DIRECT`, `rc=0` | `DIRECT`, `rc=0` | `0` (`z1_A`, `z1_B`) |
| `gfortran_prod` / `13.3.0` / AMD 9950X | `4M` (`4,194,304`) | — | `DIRECT`, `rc=0` | `DIRECT`, `rc=0` | `0` (`z1_A`, `z1_B`) |

Representative pointer probe outputs (`comput26`, `small` box for `ifx_prod`, `z1` for `ifx_heap` and `gfortran_prod`):

```text
ifx_prod small PROBE[A]: tid=1 dst=STACK_TEMP (obs=0x147215611910 exp=0x147215cf54c0 stk=[0x14721525a000..0x14721565a080,4194432B])
ifx_heap z1_A  PROBE[A]: tid=1 dst=HEAP_TEMP  (obs=0x15231644a100 exp=0x15231880ed00 stk=[0x1523170cd000..0x1523174cd080,4194432B])
gfortran_prod  PROBE[A]: tid=1 dst=DIRECT     (obs=0x1499882c1a50 exp=0x1499882c1a50 stk=[0x149986e02000..0x149987002000,2097152B])
```

Note on caller `CONTIGUOUS` sensitivity (observed during reproducer development):
when an earlier draft of `halo_pack_repro.F90` omitted `CONTIGUOUS` on caller
pointer `send_buf_3d`, `gfortran 12.4.0` still emitted zero copies inside
`halo_pack_3d_A._omp_fn.0`, **but** emitted `malloc` + copy in `MAIN__` before
calling `halo_pack_3d_A`. Matching CP2K's `ASYNCHRONOUS, CONTIGUOUS, POINTER`
declaration (`realspace_grid_types.F:1390-1392`) eliminates all `gfortran` copies
both at call site and inside the OpenMP region, whereas `ifx` emits the
callee-side temporary regardless.

## Disassembly Verification

From `nm -n` + `objdump -d` on the `comput26` binaries (archived locally in
`tmp/phase2c/hybrid/halo-repro/remote_out/asm_*.txt`):

1. **`ifx_prod` Variant A (`halo_repro_mod_mp_halo_pack_3d_a_.DIR.OMP.PARALLEL.2`, `0x405c90`, `1344 B`)**:
   * Stack dynamic allocation (`alloca`):
     `405e12: mov %rsp,%r12`, `405e15: sub %rax,%r12`, `405e18: mov %r12,-0x30(%rbp)`, `405e1c: mov %r12,%rsp`.
   * Copy-in before C call: `405f7e: callq 45d610 <__intel_avx_rep_memcpy>` (plus `vmovups`/`vmovsd` for short rows `< 13` doubles).
   * Call to `cp2k_hpc_pack_3d_box_dp`: `40607c: callq 406d70` passing stack temp `-0x30(%rbp)` as the final argument.
   * Copy-out after C call: `40615b: callq 45d610 <__intel_avx_rep_memcpy>`, then restores `rsp` (`40601e: mov -0xd8(%rbp),%rsp`).
2. **`ifx_o2` Variant A (`0x405b10`, `1168 B`)**:
   * Identical structure: stack `alloca` at `405c6a..405c74` (`sub %rax,%r14; mov %r14,%rsp`), copy-in `_intel_fast_memcpy` at `405dd1`, `cp2k_hpc_pack_3d_box_dp` at `405e83`, copy-out `_intel_fast_memcpy` at `405f51`.
3. **`ifx_heap` Variant A (`0x406170`, `1552 B`)**:
   * Replaces stack `alloca` with heap allocation/deallocation (`40638c: callq 40d6b0 <for_allocate_handle>`, `4065e2: jmpq 40dc20 <for_deallocate_handle>`), **still executes both copy-in (`4064e2: callq __intel_avx_rep_memcpy`) and copy-out (`406702: callq __intel_avx_rep_memcpy`)**.
4. **`ifx_prod` Variant B (`halo_repro_mod_mp_halo_pack_3d_b_.DIR.OMP.PARALLEL.2.split201`, `0x4061d0`, `400 B`)**:
   * No dynamic stack or heap allocation and zero `memcpy` calls; computes `406328: lea (%rbx,%r14,8),%rbx` directly into caller buffer and calls `40633f: callq 406d70 <cp2k_hpc_pack_3d_box_dp>`.
5. **`gfortran_prod` Variant A (`__halo_repro_mod_MOD_halo_pack_3d_a._omp_fn.0`, `0x401040`, `352 B`)**:
   * Computes slice pointer directly (`401133: lea (%rdx,%rax,8),%rax`), `push %rax`, `40117b: callq 4023e0 <cp2k_hpc_pack_3d_box_dp>`. The outlined loop has no temporary allocation or `memcpy`. The caller allocates the grid, packed storage and reference array; the observed address matches the original buffer.

## Separating Cause, Placement, Overflow, and Language Standard

1. **Fortran standard legality vs requirement**:
   In Variant A, passing an assumed-shape array section `dst(:, :, INT(z_lo):INT(z_hi))`
   to a `BIND(C)` explicit/assumed-size dummy (`DIMENSION(*)`) invokes sequence
   association. Even when `dst` is declared `CONTIGUOUS`, Fortran does not forbid
   the compiler from inserting a contiguous copy-in/copy-out temporary for a
   subobject array-section actual argument (especially across an `INTENT(OUT)`
   / C interoperability boundary). In Variant B, `dst` is explicit-shape
   `DIMENSION(lb(1):ub(1), lb(2):ub(2), lb(3):ub(3))` and the actual argument is
   the scalar starting element `dst(lb(1), lb(2), INT(z_lo))`, which passes the
   storage-sequence element address directly without creating a section
   temporary (verified identical behavior across both `ifx` and `gfortran`).
2. **Temporary existence vs `-heap-arrays` placement**:
   `-heap-arrays` does **not** eliminate the temporary or the `2x` memory copy
   cost; it only shifts allocation from the worker thread stack to the heap.
3. **Stack overflow condition (`Z1` `4 MiB` crash)**:
   The 6,552,000-byte temporary alone exceeds the 4 MiB stack. The required stack also includes other frames, alignment and runtime overhead; the exact threshold was not measured.
   On `comput26`, `libiomp5` sets OpenMP worker `tid=1` stack size to `4 MiB`
   (`4,194,432 B`), while Z1 `16x2` gives `225` z-planes/thread = `6.25 MiB` ->
   deterministic `SIGSEGV`. Setting `OMP_STACKSIZE=4M` on AMD Ryzen 9 9950X makes
   the exact same `repro_ifx_o2` binary crash identically.
4. **Scope limit**: Results apply to `ifx (IFX) 2026.2.0` and `GNU Fortran 12.4.0 / 13.3.0`
   under the tested flags and `BIND(C)` `DIMENSION(*)` interface; other
   Fortran compilers or future `ifx` releases are not tested here.

## Reproduce the compiler comparison without the cluster

Extract the actual wrapper and interface from each revision into a temporary
module. Compile without linking so that the `BIND(C)` callee stays opaque.
From the repository root, use the two measured revisions:

```bash
work=$(mktemp -d tmp/halo-codegen.XXXXXX)
for rev in 3da5d09 2294a2e; do
  git show "${rev}:src/pw/realspace_grid_types.F" | awk '
    BEGIN {
      print "module probe\nuse iso_c_binding\nuse omp_lib\nimplicit none"
      print "integer, parameter :: dp=c_double, int_8=c_int64_t\ninterface"
    }
    /SUBROUTINE cp2k_hpc_pack_3d_box_dp\(/,/END SUBROUTINE cp2k_hpc_pack_3d_box_dp/
    /END SUBROUTINE cp2k_hpc_pack_3d_box_dp/ {print "end interface\ncontains"}
    /SUBROUTINE halo_pack_3d\(/,/END SUBROUTINE halo_pack_3d/
    END {print "end module"}' > "$work/$rev.F90"
  (cd "$work" && gfortran -O2 -fopenmp -c "$rev.F90" -o "$rev.gnu.o")
  (cd "$work" && ifx -O2 -qopenmp -c "$rev.F90" -o "$rev.ifx.o")
done
objdump -dr "$work"/*.o
```

Inspect each outlined OpenMP function for dynamic stack adjustment and copies
around the call. Repeat with the production flags above, then `-heap-arrays`.
For the runtime comparison, record the original buffer address **in the
caller**, and compare in C against `base + z0 * bx * by` in double elements
(the probe uses equal starting Z indices for the grid and packed box). Compare
the observed pointer to the worker stack range from `pthread_attr_getstack`;
confirm any heap allocation independently in the assembly. Use a small box to
classify the argument before testing the full size. See the [CP2K A/B
measurements](intel-avx-rep-memcpy.md) for the effect on application timing.
