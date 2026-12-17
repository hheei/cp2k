# Grid collocation: `plane_col_entry<3>`

**Reject redundant updates as the cause on C2.** None of the 1,758,098,226
sections had overlapping rows; 79.57% had a masked tail.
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
* **Open**: a proven no-alias contract could allow the compiler to schedule
  the loads earlier. It would not reduce the number of grid updates.
* **Next test**: Isolate only the `p0_off != p1_off && jg1 != jg2` `__restrict__`
  fast path in a scratch `libcp2k.so` on C2 `2 × 32` (32×1, `RS 8 8 1`, fixed 30
  OT steps) and compare `grid_collocate_task_list` wall time, PEBS (`cycles:pp`)
  distribution, and `|ΔE|` before touching `plane_impl`.
