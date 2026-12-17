# Grid collocation: `plane_col_entry<3>`

**Keep the original C2 kernel.** Narrowing the last one to four grid updates
helped the synthetic replay but did not improve application wall time.

None of the 1,758,098,226 sections overlapped (`79.57%` hit the masked tail),
`__restrict__` left `icpx 2026.2.0` scheduling unchanged, and load hoisting ran
slightly slower (`+0.054 s` avg). Narrowing `rem=1..4` grid RMWs to 256-bit
AVX-512VL cuts synthetic C2 replay cycles by `4.20%` and trims C2 `2 × 32`
`grid_collocate_task_list` by `25.5 ms` avg / `35.0 ms` max, well below whole-run
MPI/cluster variance.
The [collocation loop](../../../src/grid/cpu/grid_cpu_factorized_kernels.hpp#L450-L475)
generates AVX-512 arithmetic across four grid row pointers (`g0..g3`). Those
pointers can only alias on odd periodic axes when mapped Y or Z indices
coincide (`kg1 == kg2` or `jg1 == jg2`); the general kernel omits `__restrict__`
to stay safe on such grids.

## C2-64: locate the updates

In [capture C2-64](README.md#capture-c2-64), ranks 0, 31, 32 and 63 recorded
1,174, 1,461, 1,193 and 1,294 unweighted samples in this function (`~45K`
`cycles:u` samples per rank). Its share of rank `cycles:u` sampled period
(`perf report` `Overhead` out of `142.38B`, `142.21B`, `139.45B` and `139.88B`
cycles) was `2.46%`, `3.13%`, `2.43%` and `2.70%` (rank mean `2.68%`). The
call chain runs through `grid_collocate_task_list` and
`grid_cpu_factorized_plane_col`.

Using `perf annotate --percent-type=local-period`, the main `vec8` X loop at
`0x5c8a900`–`0x5c8a9bf` accounted for `55.44%` of the function's local sampled
periods (unweighted rank mean of `58.63%`, `53.89%`, `53.60%` and `55.64%`).
Within that loop, polynomial loads and FMAs accounted for `10.87%` (mean of
instruction shares), four grid updates for `42.71%`, and loop control for
`1.86%`. The separate masked tail at `0x5c8a9c0`–`0x5c8ab26` accounted for
`22.35%` (`19.61%`, `23.35%`, `23.89%`, `22.55%`).

```asm
# AT&T syntax; mean percentage of local sampled periods within plane_col_entry<3>
5c8a97c: vaddpd  0x0(%rbp,%r14,1),%zmm14,%zmm9   #  0.47%
5c8a984: vmovupd %zmm9,0x0(%rbp,%r14,1)          # 14.09%
5c8a98c: vaddpd  (%rsi,%r14,1),%zmm15,%zmm9       #  2.49%
5c8a993: vmovupd %zmm9,(%rsi,%r14,1)              #  8.06%
5c8a99a: vaddpd  (%rdi,%r14,1),%zmm8,%zmm8        #  1.78%
5c8a9a1: vmovupd %zmm8,(%rdi,%r14,1)              #  7.94%
5c8a9a8: vaddpd  0x0(%r13,%r14,1),%zmm13,%zmm8   #  1.31%
5c8a9b0: vmovupd %zmm8,0x0(%r13,%r14,1)          #  6.55%
```

**Observed vs. inferred**: Non-PEBS `cycles:u` samples on `vmovupd` and
architectural reuse of `%zmm9` (`g0`/`g1`) and `%zmm8` (`g2`/`g3`) show that
the compiler emitted sequential load-add-store pairs; they do **not** prove
hardware execution-port stalls, cache-miss serialization or runtime aliasing,
because interrupt skid can move samples onto later instructions and
out-of-order cores rename registers and disambiguate non-overlapping stores.

## C2-64 alias check: mapping proof and runtime counts

**Question**: Do `g0..g3` overlap in C2 `plane_col_entry<3>` (creating
redundant RMWs or true store-to-load aliasing), and would coefficient folding or
an unconditional no-alias assumption apply?

### Mapping and caller invariants

From [`ortho_cxy_to_grid` / `ortho_cxyz_to_grid`](../../../src/grid/cpu/grid_cpu_collint.h#L767-L810),
[grid index mapping](../../../src/grid/cpu/grid_cpu_collint.h#L945-L1040) and
[`plane_impl`](../../../src/grid/cpu/grid_cpu_factorized_kernels.hpp#L395-L454):

1. **`k1 = 0` and `j1 = 0` do not alias**: `k1 <= 0` pairs with `k2 = 1 - k1`
   and `j1 <= 0` pairs with `j2 = 1 - j1`. At `k1 = 0` or `j1 = 0`, the paired
   index is `1`. Adjacent indices remain distinct on the C2 grids.
2. **Exact condition for identical rows (`p0_off == p1_off` or `jg1 == jg2`)**:
   The pair offset `1 - 2 * k1` (or `1 - 2 * j1`) is always a positive **odd**
   integer `>= 1`. Since `map` wraps modulo `npts_global[i]` and
   `plane_stride = npts_local[1] * npts_local[0] > 0`, row coincidence requires
   `npts_global[i]` to be **odd**, divide `1 - 2 * k1` (or `1 - 2 * j1`), and
   both wrapped points to fall within `npts_local[i]` (i.e., non-split periodic
   axis with `2 * cmax + 1 > npts_global[i]`). When `npts_global[i]` is **even**,
   row aliasing is structurally impossible.
3. **No partial row overlap**: `sections[0]` splits X segments at wrap
   discontinuities (`map[0][kg] != map[0][kg + 1] - 1`), and sub-domain checks
   enforce `0 <= offset + lb_cube[0]` and `offset + ub_cube[0] < npts_local[0]`.
   With `nx = npts_local[0]`, every X section satisfies `0 <= ig < ig + span <= nx`
   and each row base `gb_m` is an integer multiple of `nx`, so two rows are
   either identical (`gb_a == gb_b`) or completely disjoint
   (`|gb_a - gb_b| >= nx >= ig + span`).
4. **C2 grid dimensions**: All five C2 grids are even (`216×216×360`,
   `120×120×200`, `72×72×120`, `40×40×72`, `24×24×40`; RS grids 1–2
   distributed `8 × 8` with borders `29` and `30`, grids 3–5 replicated), ruling
   out overlap on C2 by construction.

### Method and instrumented verification

* **Build & launch**: Rebuilt only `grid_cpu_factorized.cpp` +
  `grid_cpu_factorized_kernels.hpp` (unmodified header SHA-256
  `1345946856e2596308fc4c5ff3ecc4e4c339a751fb67319d84f0ce714e047e63`, identical
  to the `dev` worktree) from `/tmp/chlo-fft-956738/src` into isolated scratch
  `h-hybrid/alias_instr/lib/libcp2k.so.2026.2.1`, preloaded via
  `LD_LIBRARY_PATH` in front of `contract/cp2k.psmp` on `ileqm` (`comput[26,29]`,
  job `956744`, `2 × 32` ranks, `1` thread/rank, `block:block`, fixed 30 OT
  steps). Scratch script `tmp/phase2c/hybrid/asm-collocate/alias_check.sh`
  (run `runs/C2-hhybrid-2-64-32x1-rs881-alias`).
* **Input & numerical check**: `case.inp` (SHA-256 `f88b96e6...`, identical to
  [capture C2-64](README.md#capture-c2-64) `d94ca0ed...` aside from one removed
  blank line under `&QS`). `ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]` was
  `-1147.091367848349364` (`|ΔE| = 0.000e+00` vs uninstrumented `C2` `RS 8 8 1`
  capture). Both runs used `ENERGY_FORCE`; the maximum difference across 603
  printed force components was `1e-11` Ha/bohr and across 34 constraint values
  was `1e-12`. With instrumentation,
  `grid_collocate_task_list` wall time rose from `4.085 s` avg / `4.745 s` max to
  `4.809 s` avg / `5.500 s` max (62 calls; total `CP2K` max `45.558 s` vs
  `45.382 s`).

| Metric (`plane_col_entry<3>`, 64-rank sum) | Measured count | Note |
| --- | ---: | --- |
| Calls / `j_iters` | `116,225,076` / `1,162,250,760` | `10.00` j-iters/call avg |
| X `sections` | `1,758,098,226` | `1.51` sections/j-iter avg |
| **`rows4` (4 distinct rows)** | **`1,758,098,226`** | **`100.000000%` of sections** |
| `rows3` / `rows2` / `rows1` | `0` / `0` / `0` | `0.000000%` |
| `p0_eq_p1` / `jg1_eq_jg2` / `partial` / `oob` | `0` / `0` / `0` / `0` | No coincident rows or out-of-bounds accesses |
| `nominal` (`4 × span`) / `distinct` doubles | `157,671,391,024` / `157,671,391,024` | `22.42` doubles/section/row avg |
| **`redundant_rmw_doubles`** | **`0`** | **`0.000000%`** |
| `vec8_chunks` | `4,242,975,890` | `2.41` full `vec8` iters/section avg (`86.11%` of doubles) |
| `tail_sections` / `tail_doubles` per row | `1,398,987,344` / `5,474,040,636` | **`79.57%` of sections** (`3.91` doubles avg, `13.89%` of doubles) |

### Conclusion and next step

* **Reject** coefficient-folding / redundant-RMW elimination for C2: `g0..g3`
  never alias on C2 (`0` of `157,671,391,024` updated doubles overlap), and
  valid callers guarantee zero partial row overlap (`0 <= ig < ig + span <= nx`
  with `gb_m % nx == 0`). Because odd periodic grids can still trigger full-row
  aliasing, any no-alias fast path in `plane_col_entry<LP>` must keep a runtime
  `p0_off != p1_off && jg1 != jg2` check (alias contract).
* The next experiment tests whether a no-alias contract changes instruction
  scheduling without reducing the number of grid updates.

## C2-64 no-alias codegen test: `__restrict__` does not reorder updates

**Question**: Given proven `0%` overlap on C2, does telling `icpx 2026.2.0`
that `g0..g3` are non-aliasing (`noalias`) inside `plane_col_entry<3>` hoist the
four `vaddpd` grid loads ahead of the four `vmovupd` stores or alter masked-tail
update scheduling?

### Method and isolated build check

* **Baseline `A`**: Unmodified `grid_cpu_factorized.cpp` and
  `grid_cpu_factorized_kernels.hpp` rebuilt in scratch from `/tmp/chlo-fft-956738`
  with identical `compile_commands.json` / Ninja link flags (`-O3 -xHOST
  -fp-model=precise -std=gnu++20`), reproducing `contract/libcp2k.so.2026.2.1`
  SHA-256 `a0f2817acfea62eb6feaa945aa393db1d2d5ca8bf814314248c8eebc9b3dcea4`.
* **Variant `B` (`LP == 3 && !Integrate` only)**: Added runtime disjointness
  aborts (`nx <= 0` or `|gb_a - gb_b| < nx` per `j` iteration; `ig < 0` or
  `ig + span > nx` per X section) and passed `grid_inout + gb_m + ig` to an
  `[[gnu::always_inline]]` helper taking four `double *__restrict__` row
  parameters (`collocate_section_noalias`, arithmetic and masked tail unchanged;
  SHA-256 `743374c1541a67e33bc31e77064c5f89a6db7c3c455ee81a8dbe1127e2828f56`).
* **Auxiliary compiler checks (`.o` only)**: (1) local `double *__restrict__
  g0..g3` directly inside `plane_impl`; (2) `[[gnu::noinline]]`
  `collocate_section_noalias(double *__restrict__ g0..g3, ...)` to eliminate
  same-base pointer derivation.
* **Gate criterion**: Disassemble `plane_col_entry<3>` and `plane_col_entry<4>`
  on `comput26`; stop without running CP2K ABBA if RMW scheduling is equivalent.

### Disassembly observations

Comparing `objdump -d` outputs (`h-hybrid/ab_build/objdump.lp3.{A,B}.txt`):

* **Unchanged sibling kernels**: `plane_col_entry<4>` is unchanged (`500` lines,
  identical instructions modulo `.text` offset shift).
* **Local `__restrict__` inside `plane_impl`**: All `374` non-padding
  instructions of `plane_col_entry<3>` match `A` opcode-for-opcode at identical
  function offsets (`0x000`–`0x786`).
* **Variant `B` `vec8` X loop (`0x5c8a980`–`0x5c8aa3b`) and masked tail
  (`0x5c8aa8f`–`0x5c8abc2`)**: Both regions have the **exact same mnemonic
  sequence** as `A` (`30` instructions in `vec8`; `100%` mnemonic match across
  the `60`-line masked-tail block; extra lines in `B` `498` vs `A` `445` are
  only the runtime `abort` guards). Zero `vaddpd` loads hoist ahead of
  `vmovupd` stores:

```asm
# Variant B vec8 RMWs (noalias helper inlined into plane_col_entry<3>):
5c8a9fc: vaddpd  (%r11,%r8,1),%zmm21,%zmm21   # g0 load+add
5c8aa03: vmovupd %zmm21,(%r11,%r8,1)          # g0 store
5c8aa0a: vaddpd  (%r9,%r8,1),%zmm22,%zmm21    # g1 load+add (reuses %zmm21)
5c8aa11: vmovupd %zmm21,(%r9,%r8,1)           # g1 store
5c8aa18: vaddpd  (%rsi,%r8,1),%zmm23,%zmm21   # g2 load+add (reuses %zmm21)
5c8aa1f: vmovupd %zmm21,(%rsi,%r8,1)          # g2 store
5c8aa26: vaddpd  (%rax,%r8,1),%zmm20,%zmm20   # g3 load+add
5c8aa2d: vmovupd %zmm20,(%rax,%r8,1)          # g3 store
```

* **`[[gnu::noinline]]` `collocate_section_noalias` (`objdump.noinline.txt`)**:
  Even with top-level ABI `double *__restrict__` arguments, `icpx 2026.2.0`
  still emits four sequential `vaddpd + vmovupd` pairs in `vec8`
  (`0x165`–`0x197`, reusing `%zmm17` across `g0..g2`) and four sequential
  `vmovupd{%k1}{z} + vaddpd + vmovupd{%k1}` triples in the tail
  (`0x299`–`0x2e2`).
* **Observed vs. inferred**: Equivalent RMW ordering across `A`, `B` and the
  `noinline` ABI test is directly observed in disassembly; that LLVM's x86
  `MachineScheduler` preserves source-ordered load-add-store pairs to avoid
  extra live `zmm` pressure when `_mm512_loadu_pd` / `_mm512_storeu_pd` follow
  back-to-back is inferred (since Intel `icpx` rejects `-emit-llvm`).

### Conclusion and next step

* **Reject** adding `__restrict__` / `noalias` metadata alone to
  `plane_col_entry<3>`: `icpx 2026.2.0` (`-O3 -xHOST -fp-model=precise`)
  produces equivalent sequential RMW instruction schedules, so no CP2K ABBA run
  is warranted.
* The final scheduling experiment moves the loads explicitly in the source.

## C2-64 hoisted-load schedule test: explicit load hoisting does not speed up collocate

**Question**: When `objdump` confirms all four `vec8` grid `vaddpd` loads are
explicitly hoisted before all four `vmovupd` stores in `plane_col_entry<3>`
(preserving IEEE FP rounding and runtime mutual-exclusion guards), does
`grid_collocate_task_list` run faster on C2 `2 × 32`?

### Method and verified codegen

* **Baseline `A`**: Original grid object rebuilt against the `fefa3a3`
  contract build (`8906662` banner) into scratch
  `h-hybrid/hoist_build/A/lib/libcp2k.so.2026.2.1` (SHA-256
  `a0f2817acfea62eb6feaa945aa393db1d2d5ca8bf814314248c8eebc9b3dcea4`, exact match
  to `contract/libcp2k.so.2026.2.1`).
* **Variant `B` (`LP == 3 && !Integrate` only)**: Added `vec8_add` (`_mm512_add_pd`)
  and `collocate_section_hoisted` (loading `gv0..gv3 = vec8_load(g0..g3 + x)`
  before `vec8_store(g0..g3 + x, vec8_add(gv0..gv3, r0..r3))`, keeping FP
  order `grid + r`, arithmetic, masked tail, and sibling kernels untouched;
  SHA-256 `009e3518d6782fbb81abaeac94b30521b1c7406a15d85428fe172760ffa9c3f7`).
  Guarded unconditionally against aliasing by checking `nx > 0` and
  `|gb_a - gb_b| >= nx` per `j` iteration and `0 <= ig && ig + span <= nx` per
  section (`std::abort()` on violation, single path, no dual production copy).
* **`objdump -d` gate (`comput26`)**: `plane_col_entry<4>` remained identical
  (`500` lines). In `plane_col_entry<3>` (`538` vs `445` lines due to the guard),
  the masked tail (`0x5c8a8c0`–`0x5c8a9ea`) matched `A`, while all four `vec8`
  grid loads hoisted ahead of all four stores with distinct ZMM registers:

```asm
# Variant B vec8 RMWs (h-hybrid/hoist_build/objdump.lp3.B.txt):
5c8ab8c: vaddpd  (%rcx,%r11,1),%zmm14,%zmm9      # load+add g0
5c8ab93: vaddpd  0x0(%rbp,%r11,1),%zmm15,%zmm14  # load+add g1
5c8ab9b: vaddpd  (%rsi,%r11,1),%zmm8,%zmm8       # load+add g2
5c8aba2: vaddpd  (%rdi,%r11,1),%zmm13,%zmm13     # load+add g3
5c8aba9: vmovupd %zmm9,(%rcx,%r11,1)             # store g0
5c8abb0: vmovupd %zmm14,0x0(%rbp,%r11,1)         # store g1
5c8abb8: vmovupd %zmm8,(%rsi,%r11,1)             # store g2
5c8abbf: vmovupd %zmm13,(%rdi,%r11,1)            # store g3
```

* **ABBA benchmark**: One contiguous locked batch (`A1 → B1 → B2 → A2`, no `perf`)
  on `ileqm` (`comput[26,29]`, job `956744`, `32 × 1` pure MPI, `block:block`,
  `RS 8 8 1`, `ENERGY_FORCE`, fixed 30 OT steps, input SHA-256 `f88b96e6...`,
  scratch `tmp/phase2c/hybrid/asm-collocate/ab_abba_run.sh`).

### ABBA timings, noise attribution and numerical parity

All four runs executed identical workloads (`30` inner OT steps, `6` outer SCF
iterations, `62` `grid_collocate_task_list` calls, `603` force components, `34`
CDFT constraint values):

| Run | `grid_collocate_task_list` avg / max [s] | `CP2K` wall avg / max [s] | `ENERGY` [Hartree] | Abs. ΔE vs A1 [Ha] | Max abs. ΔF [Ha/bohr] | Max abs. ΔC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `A1` | `4.063` / `4.614` | `45.256` / `45.267` | `-1147.091367848348909` | ref | ref | ref |
| `B1` | `4.121` / `4.645` | `44.513` / `44.518` | `-1147.091367848349364` | `4.55e-13` | `1e-12` | `2e-12` |
| `B2` | `4.128` / `4.618` | `44.590` / `44.593` | `-1147.091367848348682` | `2.27e-13` | `1e-11` | `4e-12` |
| `A2` | `4.079` / `4.564` | `45.021` / `45.026` | `-1147.091367848348909` | `0` | `1e-11` | `3e-12` |

Differences use the printed decimal values. All 31 tables of 57 atomic
populations and spins matched A1 in each run.

* **Collocate comparison**: `A` mean was `4.0710 s` avg (spread `0.0160 s`,
  `0.39%`) / `4.5890 s` max (spread `0.0500 s`, `1.09%`); `B` mean was `4.1245 s`
  avg (spread `0.0070 s`, `0.17%`) / `4.6315 s` max (spread `0.0270 s`,
  `0.58%`). `B − A` is **`+0.0535 s` avg (`+1.31%`, slower)** and **`+0.0425 s`
  max (`+0.93%`, slower)**. Because `B` also adds the runtime disjointness guard
  (`rows_disjoint` per `j` iteration and `ig`/`span` bounds per X section),
  this regression cannot be attributed solely to load hoisting without
  isolating guard cost; either way, hoisting produced no speedup.
* **Total wall vs. system/MPI jitter**: `CP2K` total wall spread within `A` was
  `0.241 s` (`45.026`–`45.267 s`), and `B − A` total wall was `-0.591 s`
  (`44.556` vs `45.147 s` max). Other timers also shifted, including
  `mp_alltoall_z11v` (`-0.354 s`) and `integrate_v_rspace` (`-0.317 s`).
  The timers overlap. With two runs per arm and a slower target region,
  the wall-time difference cannot be credited to the changed loop.

### Conclusion

* **Reject** explicit four-load hoisting in `plane_col_entry<3>`: `objdump`
  verified all four `vaddpd` loads hoisted ahead of all four `vmovupd` stores
  with distinct ZMM registers, yet `grid_collocate_task_list` slowed by
  `+0.054 s` avg / `+0.043 s` max in ABBA (combined hoisting + runtime guard).
  Wait-on-store serialization in the `vec8` loop is not a worthwhile target
  under `icpx 2026.2.0` on Xeon Gold 6326.
* **Open** (`plane_col_entry<3>` overall): `79.57%` of X sections still fall in
  the masked tail (`22.35%` of `cycles:u` sampled period); this collocate RMW
  scheduling line stops here.

## C2-64 64B cache-line split test: causal replay and real C2 exposure

**Question**: Does shifting `grid` alignment by 1 double (`+8 B`, causing 64B
cache-line splits while holding code, FP inputs, spans, masks and `polx`
constant) carry a real performance penalty on `ileqm` (`Xeon Gold 6326`), and
how often do those splits occur in real C2 `plane_col_entry<3>`?

### Method: controlled paired single-core replay

* **Exact binary**: Linked baseline `A`'s unmodified `grid_cpu_factorized.o`
  (`SHA-256 878086a4...`, `a0f2817a...` build) directly into scratch harness
  `h-hybrid/split_replay/split_replay`, verified on `comput26` (`objdump -d`:
  all `355` instructions of `plane_col_entry<3>` match baseline `A`).
* **Confounding control (`comput26`, single pinned core `-N1 -n1 -c1`)**: Used
  `nx = 64` (`512 B`, exact 1/8 of a 4 KiB page), `ny = 64`, `plane_stride = 4096`
  (`32 KiB`), `p0_off = 8192`, `p1_off = 12288`, `jstart = -9` (`nj = 10` rows,
  `40` disjoint rows = `7.5 KiB` L1D-resident), `ig = 8` (`+64 B` aligned
  start), and two separate `2 MiB`-aligned `madvise(..., MADV_HUGEPAGE)`-hinted
  buffers (`gridA + 0` vs `gridB + shift_doubles`), avoiding 4 KiB page
  crossings inside `[64, 3840)` (`MADV_HUGEPAGE` is only an advisory request, so
  transparent hugepage backing and identical physical L2/L3 cache-set coloring
  were not independently verified via `/proc/self/smaps`). `polx`, `poly`, `cxy`,
  `mapx`, `mapy`, `secx` and `sb_lb` stayed fixed.
* **Bitwise check & PMU**: Pre-run `memcmp` across `32,768` doubles verified `0`
  bitwise mismatches in every case. Timed `20` interleaved `A-B-B-A` pairs per
  case (`40,000` calls/block for `span=24/22`; `80,000` calls/block for `span=4`)
  with `CLOCK_MONOTONIC_RAW` and in-process `perf_event_open` `:u` (`cycles:u`,
  `instructions:u`, Ice Lake `MEM_INST_RETIRED.SPLIT_LOADS` `0x41d0` and
  `SPLIT_STORES` `0x42d0`).

### Paired replay observations (synthetic L1D-resident)

| Case (`nj=10`, 4 rows/row) | `grid` shift | Effective mask 2-line doubles | `split_ld` / `split_st` per call (`A` → `B`) | `A` cyc med (IQR) | `B` cyc med (IQR) | `Δ(B−A)` cyc / ns (`%`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `vec8_only` (`span=24`, `3 vec8`) | `+8 B` | `960/960` (`100.00%`) | `90.00/0.00` → `210.00/120.00` (`+120/+120`) | `977.13` (`0.11`) | `1263.24` (`0.47`) | **`+286.12` / `+92.37 ns` (`+29.28%`)** |
| `mixed_c2` (`span=22`, `2 vec8 + rem 6`) | `+8 B` | `640/880` (`72.73%`) | `90.00/0.00` → `210.00/120.00` (`+120/+120`) | `988.91` (`0.33`) | `1279.83` (`0.26`) | **`+290.92` / `+93.89 ns` (`+29.42%`)** |
| `tail_only` (`span=4`, `rem=4`, `[8..39]`) | `+8 B` | `0/160` (`0.00%`) | `30.00/0.00` → `70.00/40.00` (`+40/+40`) | `563.99` (`0.70`) | `648.95` (`0.37`) | **`+84.97` / `+25.78 ns` (`+15.07%`)** |
| `tail_only` (`span=4`, `rem=4`, `[56..87]`) | `+56 B` | `160/160` (`100.00%`) | `30.00/0.00` → `70.00/40.00` (`+40/+40`) | `564.02` (`0.57`) | `640.13` (`0.01`) | **`+76.11` / `+23.08 ns` (`+13.49%`)** |

* **Instruction & value invariance**: Identical `instructions:u` per call between
  `A` and `B` (`3,096.0` on `span=24`, `3,336.0` on `span=22`, `2,266.0` on
  `span=4`), zero bitwise output mismatches.
* **Observed vs. inferred on masked 512-bit splits**: On `tail_only_span4_1d`
  (`+8 B`, `k1=0x0f`, active lanes `[8..39]` strictly inside one 64B line, `0%`
  effective 2-line crossing), `vmovupd (%reg),%zmm{%k1}{z}` and
  `vmovupd %zmm,(%reg){%k1}` still fired `+40.00` `SPLIT_LOADS` and `+40.00`
  `SPLIT_STORES` per call (`+84.97` cycles = `+15.07%`), matching `+56 B`
  (`[56..87]`, `+76.11` cycles = `+13.49%`). Similarly, baseline `A`'s unaligned
  `polx` loads contributed constant `90.00` / `30.00` `split_ld` across both `A`
  and `B`. On Xeon Gold 6326, unaligned `(addr & 63) != 0` 512-bit masked
  load/store operations pay a `~2.0`–`2.4` cycles/RMW-pair split penalty even when
  active mask lanes stay within one 64B line.

### Real C2 `2 × 32` 30 OT exposure calibration

Reuse-instrumented only `plane_col_entry<3>` (`h-hybrid/split_calib`, same C2
`32 × 1` `RS 8 8 1` 30 OT run, `ENERGY = -1147.091367848349137 Ha`, `|ΔE| =
2.274e-13 Ha`, `max |ΔF| = 1.000e-11` over `603`, `max |ΔC| = 1.023e-12` over
`34`, `grid_collocate_task_list` `4.486 s` avg / `5.029 s` max, `CP2K` `45.059 s`
max):

| C2 `plane_col_entry<3>` address metric (64-rank sum) | Measured count | Share |
| --- | ---: | ---: |
| `calls` / `sections` / `total_doubles` | `116,225,076` / `1,758,098,226` / `157,671,391,024` | `0` `<8B`-misaligned accesses |
| `vec8` splits (`addr % 64 != 0`, crosses 64B) | `14,985,924,024` / `16,971,903,560` ops | **`88.30%`** (`119.89B` doubles) |
| Tail effective-mask 2-line crossings (`mod64 + rem*8 > 64`) | `2,113,978,598` / `5,595,949,376` ops | **`37.78%`** (`10.50B` / `21.90B` tail doubles) |
| Tail unaligned 512-bit (`addr % 64 != 0`, HW trigger) | `4,972,831,830` / `5,595,949,376` ops | **`88.86%`** (`19.24B` / `21.90B` tail doubles) |
| Combined RMW ops: effective 2-line / unaligned 512-bit | `17.10B` / `19.96B` of `22.57B` ops | **`75.77%`** / **`88.44%`** (`82.69%` / `88.24%` doubles) |
| Row-start `mod 64B` lanes `h0..h7` (`sum = 7.032B`) | `h0..h5,h7 ≈ 782M–785M` (`11.1%` each); **`h6 = 1,549.7M`** | **`h0` (`+0 B`) = `11.12%`**; **`h6` (`+48 B`) = `22.04%`** |

### Scope limits, conclusion and next step

* **Accept causal effect (bounded scope)**: A 64B misalignment penalty is real
  (`+29.3%` on `span=22..24`, `+15.1%` on `span=4` in L1D-resident single-core
  replay), and real C2 exposes `88.44%` of `plane_col_entry<3>` grid RMW
  operations (`88.24%` of doubles) to unaligned `(addr & 63) != 0` 512-bit
  accesses. However, **synthetic replay ≠ application wall gain**: single-core
  L1D replay (`nx = 64`) does not model distributed/replicated C2 local X
  extents (`Planes = 85` on RS Grid 1 with `8` X groups and border `29`, `75` on
  RS Grid 2 with border `30`, and replicated `72`/`40`/`24` on RS Grids 3–5 per
  `cp2k.out`), single-core kernel percentages must **not** be extrapolated as an
  application wall ceiling, and `collocate` split behavior must **not** be
  extrapolated to `integrate` (`plane_int_entry`).
* **Next test**: Evaluate scratch **256-bit AVX-512VL masked grid RMWs on `rem = 1..4`**
  inside `plane_col_entry<3>`—first checking `objdump`, `mask=1..7` bitwise parity,
  and `SPLIT_LOADS/STORES` in single-core replay before any C2 `2 × 32` ABBA run.

## C2-64 256-bit low-half tail test: `rem = 1..4` AVX-512VL grid RMWs

**Question**: Leaving `polx`, FMA evaluation order, the `vec8` loop, `rem = 5..7`,
and row update order unchanged in `plane_col_entry<3>`, does narrowing only the
four `rem = 1..4` grid RMWs from 512-bit `%zmm{%k1}` to low 256-bit AVX-512VL
`%ymm{%k1}` reduce `SPLIT_LOADS`/`SPLIT_STORES` and speed up C2-calibrated replay
and `2 × 32` C2 `grid_collocate_task_list`?

### Codegen (`objdump -d`) and replay setup

* **Isolated variant `B` (`LP == 3 && !Integrate` only)**: Added
  `vec4_add_store_partial_low` (`_mm256_maskz_loadu_pd` + `_mm256_add_pd` +
  `_mm256_mask_storeu_pd` on `_mm512_castpd512_pd256(r)`) behind `if (rem <= 4)`
  in `h-hybrid/tail256_build/B/lib/libcp2k.so.2026.2.1` (`SHA-256 691a13db...`)
  vs unmodified baseline `A` (`SHA-256 a0f2817a...`, same `icpx 2026.2.0`
  `-O3 -xHOST -fp-model=precise` flags).
* **`objdump -d` verification (`comput26`)**: `plane_col_entry<4>` is untouched
  (`500` lines). `plane_col_entry<3>` (`436` vs `445` lines) keeps the shared
  `polx` + FMA tree intact (`5c8aa3f`–`5c8aaf4`), branches once (`cmp $0x5,%r13d;
  jge 5c8a7e0`), keeps `rem >= 5` on 512-bit `%zmm{%k1}` (`5c8a7e0`–`5c8a827`),
  and emits 256-bit AVX-512VL `%ymm{%k1}` ops for `rem <= 4` (`5c8ab08`–`5c8ab4b`):

```asm
5c8aafe: cmp     $0x5,%r13d
5c8ab02: jge     5c8a7e0                          # rem = 5..7 -> 512-bit %zmm{%k1}
5c8ab08: vmovupd (%r8),%ymm9{%k1}{z}              # g0 256-bit masked load
5c8ab0e: vaddpd  %ymm9,%ymm8,%ymm8
5c8ab13: vmovupd %ymm8,(%r8){%k1}                 # g0 256-bit masked store
# ... identical 3-insn pattern for g1 (%rdi), g2 (%rdx), g3 (%rax)
```

* **Paired single-core ABBA harness (`tail256_replay`, `comput26`)**: Loaded
  `A` and `B` `.o` code via `dlopen(..., RTLD_LOCAL)` into one pinned single-core
  process (`-N1 -n1 -c1`) sharing the same `gridW` buffer across `20` interleaved
  `A-B-B-A` blocks per case (`CLOCK_MONOTONIC_RAW` + `perf_event_open` `:u`
  `cycles`, `instructions`, `0x41d0`/`0x42d0`).
* **Synthetic C2 mix (`c2_mix_85_75_72`)**: **Synthetic** `140`-call sequence
  (`× 300` = `42,000` calls/block) mixing C2 local X pitches (`85`, `75`, `72`),
  `+48 B` base (`h6`) plus `ig = 0` wrap restarts (`11%`), targeting C2's
  remainder profile; realized `2,160` X sections (`1.54`/row), `1.38` `vec8`/sec,
  `12.96%` `rem=0`, `87.04%` tail (`43.52%` `rem=1..4`, `43.52%` `rem=5..7`,
  mean `rem|tail = 4.33`).

### Single-core ABBA replay observations (`A 512b` vs `B 256b rem=1..4`)

`BITWISE_VERIFY` across all `mask = 1..7` at `+0 B`, `+8 B` and `+56 B`:
`total_mismatch = 0`; `MIX_BITWISE_MISMATCH = 0`.

| Replay case (`ncalls`/block) | `A` cyc med (IQR) | `B` cyc med (IQR) | `Δ(B−A)` cyc (`%`) / ns | `Δ split_ld` / `Δ split_st` |
| --- | ---: | ---: | ---: | ---: |
| `rem2_8B` (`60,000`, `[8..23]`) | `703.62` (`0.32`) | `571.09` (`0.14`) | **`-132.52` (`-18.83%`)** / `-40.22 ns` | **`-40.00` / `-40.00`** |
| `rem4_8B` (`60,000`, `[8..39]`) | `722.94` (`0.37`) | `576.26` (`0.04`) | **`-146.68` (`-20.29%`)** / `-44.52 ns` | **`-40.00` / `-40.00`** |
| `rem4_32B` (`60,000`, `[32..63]`) | `732.67` (`0.61`) | `578.42` (`0.30`) | **`-154.25` (`-21.05%`)** / `-46.79 ns` | **`-40.00` / `-40.00`** |
| `rem4_56B` (`60,000`, `[56..87]`) | `731.30` (`0.67`) | `617.97` (`0.42`) | **`-113.33` (`-15.50%`)** / `-34.40 ns` | `+0.00` / `+0.00` |
| `rem6_8B` (`60,000`, `rem>=5` path) | `704.15` (`1.71`) | `671.50` (`0.18`) | **`-32.65` (`-4.64%`)** / `-9.95 ns` | `+0.00` / `+0.00` |
| `vec8_span24_8B` (`30,000`, `rem=0`) | `1283.24` (`0.85`) | `1282.97` (`0.38`) | `-0.27` (`-0.02%`) / `-0.14 ns` | `+0.00` / `+0.00` |
| **`c2_mix_85_75_72`** (`42,000`, synthetic) | `1542.30` (`0.52`) | `1477.52` (`0.42`) | **`-64.79` (`-4.20%`)** / `-20.93 ns` | **`-13.74` / `-13.74`** |

In `rem2_8B`, `rem4_8B` and `rem4_32B`, the variant eliminates all 40 grid
load splits and 40 grid store splits per call. At `+56 B`, B also saves 15.50%
even though both variants cross a line. Even the `rem6_8B` control, which still
uses 512-bit updates, changes by 4.64%. The mixed result includes the cost of
the new branch and changes in generated code layout; fewer split operations
alone do not explain it.

### Real C2 `2 × 32` 30 OT ABBA benchmark (`956744`)

Triggered by the `4.20%` replay gain, ran one locked `A1 → B1 → B2 → A2` batch
(no `perf`, `32 × 1` pure MPI, `block:block`, `RS 8 8 1`, `ENERGY_FORCE`, `30`
inner OT / `6` outer SCF / `62` collocate calls):

| Run | `grid_collocate_task_list` avg / max [s] | `CP2K` wall avg / max [s] | `ENERGY` [Hartree] | Abs. ΔE vs A1 [Ha] | Max abs. ΔF [Ha/bohr] | Max abs. ΔC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `A1` | `4.050` / `4.532` | `44.411` / `44.415` | `-1147.091367848349137` | ref | ref | ref |
| `B1` | `4.032` / `4.510` | `45.190` / `45.194` | `-1147.091367848349137` | `0.000e+00` | `1.000e-12` | `9.948e-13` |
| `B2` | `4.034` / `4.507` | `44.589` / `44.593` | `-1147.091367848348682` | `4.547e-13` | `1.000e-11` | `1.990e-12` |
| `A2` | `4.067` / `4.555` | `44.594` / `44.597` | `-1147.091367848349137` | `0.000e+00` | `1.000e-12` | `9.948e-13` |

* **Collocate comparison**: `A` mean `4.0585 s` avg (spread `0.0170 s`) /
  `4.5435 s` max (spread `0.0230 s`); `B` mean `4.0330 s` avg (spread `0.0020 s`) /
  `4.5085 s` max (spread `0.0030 s`). `B − A` is **`-0.0255 s` avg (`-0.63%`)**
  and **`-0.0350 s` max (`-0.77%`)**, with both `B` runs faster than both `A` runs.
* **Application wall vs. noise**: `CP2K` total wall spread was `0.182 s` in `A`
  and `0.601 s` in `B` (`B − A = +0.388 s`), dominated by cluster/MPI variance in
  `B1` (`mp_alltoall_z11v` `+0.719 s`, `calculate_dispersion_nonloc` `+0.743 s`),
  which is an order of magnitude larger than collocate's `26`–`35 ms` saving.

### Conclusion

* **Stop / do not land for C2 wall time alone**: Narrowing `rem = 1..4` grid RMWs
  to 256-bit AVX-512VL is bitwise exact and delivers a real, repeatable kernel
  gain (`-4.20%` in synthetic C2-mixed replay; `-25.5 ms` / `-0.63%` avg and
  `-35.0 ms` / `-0.77%` max in real C2 `grid_collocate_task_list`), but the
  whole-application effect (`~0.03 s` out of `~44.5 s`) is far below MPI/cluster
  run-to-run noise (`0.18`–`0.60 s`). No further `plane_col_entry<3>` tail/split
  follow-up is planned.
