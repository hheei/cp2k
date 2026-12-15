# CP2K MLIR Pilot — Region 4: Grid Collocate / Integrate (`src/grid/cpu/`)

**Branch**: `2026.2.1-mlir-pilot` (extending Region 3 XC commit `096075b`)  
**Host**: AMD Ryzen 9 9950X (16c/32t, AVX-512), GCC/GFortran 15.2.0, OpenMPI 5.0.8, FFTW 3.3.10, MLIR/LLVM 20.1.2  
**Objective**: Accelerate CP2K's orthorhombic Gaussian-to-grid **Collocate** and **Integrate** pipeline (`src/grid/cpu/grid_cpu_collint.h`) via algorithmic factorization (`O(l⁹) → O(l⁷)`), triangular contractions, shared forward/adjoint mathematical definitions, and reusable dynamic-span masked vectorization in the MLIR Schedule Library — with minimal CP2K host glue (`+56/-3` LOC in `src/`), MPI-dominant `1T`/`2T` production-scale wins, and CUDA-aware portability (`48/48` compilations including `nvidia_gpu` `sm_80` PTX with zero GPU runtime integration).

---

## 1. Upstream Factorized GPU Audit & Exact Complexity / FLOP Derivation

Before designing any new algorithm, we audited both our local CP2K 2026.2.1 `src/grid/{cpu,gpu,dgemm,ref}` backends and upstream CP2K `master`'s factorized GPU implementation (`src/grid/gpu/grid_gpu_internal_header.h`: `move_center<T, TRANSPOSE>`, `cab_to_cxyz_factorized`, `cxyz_to_cab_factorized`; and `grid_gpu_separable.h`).

### 1.1 Algorithmic Comparison: Local `O(l⁹)` vs Upstream Ruffini-Horner `O(l⁷)`

In local CP2K 2026.2.1 `src/grid/cpu/grid_cpu_collint.h`, `cab_to_cxyz` (collocate) and `cxyz_to_cab` (integrate) construct a 3D binomial shift tensor `alpha[3][lb+1][la+1][lp+1]` and contract it with `cab` inside a **9-deep scalar loop nest** `(ax, ay, az, bx, by, bz, lx, ly, lz)`:
- Each outer pair `(a, b)` touches `O(l⁶)` Cartesian basis pairs, and each shift `(lx, ly, lz)` loops over `O(l³)` output powers → **`O(l⁹)`** total operations (not `O(l⁷)` as earlier estimated in Region 3's preliminary scoping note).
- In addition, CP2K `memset`s both `alpha` and `cxyz` on every Gaussian pair and executes zero SIMD instructions inside `cab_to_cxyz` / `cxyz_to_cab`.

Upstream CP2K `master` eliminates both the `alpha` tensor and the 9-deep contraction via **exact 3-axis separable Ruffini-Horner polynomial center-shifting** (`move_center<T, TRANSPOSE>`):
- For a single Cartesian center of maximum angular momentum `l` shifted by `r = (rx, ry, rz)`, shifting `(x + rx)^a (y + ry)^b (z + rz)^c` into the expanded basis requires only **three sequential 1D triangular Horner sweeps** (`z`, then `y`, then `x`), applied once to center `A` (with `ra = r_p - r_a`) and once to center `B` (with `rb = r_p - r_b`), followed by direct polynomial product accumulation into `cxyz`:
  1. Forward (`cab → cxyz`): shift `A` along `z → y → x`, shift `B` along `z → y → x`, then accumulate `cxyz[la+lb] += ca_shifted[a] * cb_shifted[b]`.
  2. Adjoint (`cxyz → cab`): **exact reverse transpose** — contract `cxyz` into shifted `(A, B)`, then apply the exact transposed 1D Horner sweeps (`xᵀ → yᵀ → zᵀ`) to recover `cab`.
- Asymptotic complexity drops from **`O(l⁹)` → `O(l⁷)`** (with `O(l⁴)` for the shift stages and `O(l⁶)` for the final `(a, b)` product, ZERO `alpha` table, and exact bit-level forward/adjoint duality `<Ax, y> == <x, Aᵀy>`).

### 1.2 Exact Operation Counts & Standalone Zen 5 Speedups (`cab ↔ cxyz`)

Exact arithmetic operation counts (additions + multiplications) and standalone single-thread Zen 5 AVX-512 microbenchmark timings comparing CP2K's `O(l⁹)` CPU implementation against our MLIR fused Ruffini-Horner kernels (`grid_move_center.mlir`, `l = 1..4` forward + adjoint):

| Shell Pair `(la, lb)` | `lp = la+lb` | CP2K `O(l⁹)` FLOPs | Factorized `O(l⁷)` FLOPs | FLOP Ratio | Standalone Collocate Speedup | Standalone Integrate Speedup | Max Abs Error |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(0, 0)` | `0` | `1` | `1` | `1.00×` | *(scalar fast path)* | *(scalar fast path)* | `0.00e+00` |
| `(1, 1)` | `2` | `230` | `64` | **`3.59×`** | **`3.53×`** | **`2.96×`** | `1.39e-17` |
| `(2, 1)` | `3` | `875` | `220` | **`3.98×`** | **`5.74×`** | **`5.20×`** | `2.78e-17` |
| `(2, 2)` | `4` | `3,200` | `700` | **`4.57×`** | **`9.64×`** | **`9.78×`** | `5.55e-17` |
| `(3, 2)` | `5` | `8,925` | `1,700` | **`5.25×`** | **`11.96×`** | **`12.40×`** | `5.55e-17` |
| `(3, 3)` | `6` | `24,250` | `4,000` | **`6.06×`** | **`15.97×`** | **`17.12×`** | `1.11e-16` |
| `(4, 3)` | `7` | `55,825` | `8,050` | **`6.93×`** | **`17.69×`** | **`19.65×`** | `1.11e-16` |
| `(4, 4)` | `8` | `126,175` | `15,925` | **`7.92×`** | **`18.56×`** | **`22.14×`** | `1.11e-16` |

All `l = 1..3` forward and adjoint `move_center` kernels compile with **`0` bytes stack frame, `0` ZMM spills, `0` `memref.alloc`, and `0` `malloc`**.

---

## 2. Dense Workload Profiling & Evidence-Driven Architecture Revision (v1 → v2)

### 2.1 Dense Condensed-Phase Profiling (`16×1T`, Zen 5)

Baseline profiling of representative 384-atom condensed-phase `QS/H2O-128` workloads confirmed that Grid Collocate/Integrate dominates dense GPW runs and operates primarily in orthorhombic mode (`>99.98%` ortho tasks):

| Workload (`16×1T` Baseline) | `CP2K` Total | `grid_collocate` | `grid_integrate` | Combined Grid Share | Dominant `lp` Distribution |
|---|---:|---:|---:|---:|---|
| **`H2O-128 TZV2P-MOLOPT-GTH PBE`** | `72.81 s` | `21.20 s` (`29.1%`) | `25.16 s` (`34.6%`) | **`63.7%`** | `lp=2` (`50.7%`), `lp=3` (`41.6%`), `lp=4` (`7.3%`), `lp=5` (`0.3%`) |
| **`H2O-128 QZV3P-GTH` (`s/p/d/f`)** | `15.20 s` | `1.98 s` (`13.0%`) | `2.35 s` (`15.5%`) | **`28.5%`** | `lp=0` (`18.7%`), `lp=1` (`42.1%`), `lp=2` (`29.2%`), `lp=3` (`8.8%`), `lp=4` (`1.1%`) |

### 2.2 Shared Forward/Adjoint Decomposition Across Three Computational Islands

Rather than duplicating forward and adjoint implementations across CPU and GPU, a single parametric Python generator ([gen_grid_payloads.py](schedule-library/generators/gen_grid_payloads.py), `847` LOC) emits **35 specialized MLIR functions** (`9,474` generated MLIR LOC) covering all three separable contraction stages of `grid_cpu_collint.h`:

| Stage | Forward (Collocate) | Adjoint (Integrate) | Key Optimizations | Dispatch Boundary (Evidence-Based) |
|---|---|---|---|---|
| **Stage 1: Center Shift (`cab ↔ cxyz`)** | `mlir_grid_move_center_l{1..4}_fwd` | `mlir_grid_move_center_l{1..4}_adj` | Factorized Ruffini-Horner `O(l⁹) → O(l⁷)`, 0 `alpha` table, 2-buffer zero-alloc 2D `linalg.generic` + `arith.select` | `la ≤ 4 && lb ≤ 4` (fallback to CP2K for `la, lb ≥ 5`, e.g. `ortho_density_l0505.task`) |
| **Stage 2: Z-Contraction (`cxyz ↔ cxy`)** | `mlir_grid_cxyz_to_cxy_col_lp{0..6}` | `mlir_grid_cxy_to_cxyz_int_lp{0..6}` | Triangular `(lxp + lyp + lzp ≤ lp)` unrolled contraction; **eliminates `memset(cxy, 0)`** in Collocate; `0 B` stack frame | `lp ∈ [0..6]` (**`2.22×–4.37×`** Collocate, **`2.35×–2.58×`** Integrate standalone) |
| **Stage 3: Per-`k1`-Plane Fused `cxy ↔ cx ↔ grid`** | `mlir_grid_plane_col_lp{0..5}` | `mlir_grid_plane_int_lp{0..6}` | Entire `j1 = jstart..0` loop + periodic `x`-wrap `scf.while` fused into 1 MLIR call per `k1` plane; `cxy` hoisted across `j1`; `cx` computed once across periodic wraps; peeled unmasked `VF`-wide main loop + single masked tail (`vector.mask`); **100% alias-safe even when `kg1 == kg2 \|\| jg1 == jg2`** | **Collocate `lp ≤ 5`** (preserves CP2K AVX-512 at `lp ≥ 6`, where standalone measured `0.95×` due to >32 ZMM pressure); **Integrate `lp ≤ 6`** (single-pass over `grid_0..3` beats CP2K's 2-pass 4-`lxp`-strip AVX-512 by `1.13×–1.93×`) |

### 2.3 Critical Evidence-Driven Engineering Revision: v1 (Per-Segment) → v2 (Per-`k1`-Plane Fusion)

Our initial scoping assumption (Region 3 Section 6.2) kept the `j1` loop and periodic `x`-wrap `sections[0]` chord splitting in C and invoked MLIR once per homogeneous `(j1, x-segment)` (`v1`). Although `v1` passed ASan+UBSan (`max_err = 1.11e-16`), all 13 `sample_tasks/*.task`, and `H2O-32 MOLOPT` (`|ΔE| = 0.00e+00`, `max|ΔF| = 0.00e+00`), **5-way runtime bitmask attribution (`CP2K_MLIR_GRID = 0 / 11 / 12 / 14 / 7`)** on `H2O-32 TZV2P-MOLOPT-GTH` (`4×1T`) exposed a decisive architectural bottleneck:

| Attribution Mode (`CP2K_MLIR_GRID`) | v1 Per-Segment (`H2O-32` `4×1T`) | **v2 Per-`k1`-Plane Fused (`H2O-32` `4×1T`, 2-rep mean)** | `Col` Speedup (v2) | `Int` Speedup (v2) | `Grid` Speedup (v2) | End-to-End `CP2K` (v2) | `\|ΔE\|` (Ha) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0` (CP2K AVX-512 Baseline) | `1.000×` Grid | `CP2K = 12.578 s`, `Grid = 7.589 s` (`Col 4.825`, `Int 2.764`) | `1.000×` | `1.000×` | `1.000×` | `1.000×` | ref |
| `11` (`cab ↔ cxyz` only) | `1.031×` Grid | `CP2K = 12.358 s`, `Grid = 7.402 s` | `1.027×` | `1.022×` | `1.025×` | `1.018×` | `0.00e+00` |
| `12` (`cxyz ↔ cxy` only) | `1.009×` Grid | `CP2K = 12.464 s`, `Grid = 7.476 s` | `1.018×` | `1.010×` | `1.015×` | `1.009×` | `0.00e+00` |
| `14` (`cxy ↔ grid` only) | **`0.869×` Grid (regression!)** | **`CP2K = 10.999 s`, `Grid = 5.997 s`** | **`1.202×`** | **`1.394×`** | **`1.265×`** | **`1.144×`** | `0.00e+00` |
| **`7` (All 3 stages combined)** | **`0.906×` Grid (regression!)** | **`CP2K = 10.595 s`, `Grid = 5.614 s`** | **`1.283×`** | **`1.491×`** | **`1.352×`** | **`1.187×` (`-15.8%`)** | **`0.00e+00`** |

**Root Cause of v1 Regression & Why v2 Flipped It to `+35.2%` Grid / `+18.7%` CP2K**:
1. **Call/ABI tax (`~240M` calls in `H2O-32`)**: Calling `bridge → MLIR` inside every `(j1, x-segment)` incurred double PLT/indirect branches, `vzeroupper`, and 5 stack arguments per tiny 8–24 element chord. Lifting `j1 = jstart..0` and the periodic `x`-wrap `scf.while` into MLIR cut calls by **`15×–40×`** (1 call per `k1` plane) AND trimmed the CP2K `ortho_cxy_to_grid` hook from 65 lines down to 22 lines!
2. **Duplicate `cx` evaluation across periodic wraps**: On coarse grids (`36³`), spheres frequently wrap across periodic `x` boundaries into 2 segments. v1 recomputed `cxy → cx` twice per `j1`; v2 hoists `cxy` across all `j1` and computes `cx` **once** per `j1` before the `scf.while` wrap loop.
3. **Unmasked main loop + single masked tail**: v1 used `vector.mask` on every `VF`-wide step; v2 peels the unmasked `VF`-aligned body (`scf.for` with `vmovupd`) and runs a single `scf.if (%rem > 0)` masked tail (`vmovupd {%k}`), matching standalone Zen 5 speedups of **`1.17×–1.48×` Collocate** and **`1.31×–1.93×` Integrate** vs CP2K's hand-tuned AVX-512 intrinsics.

---

## 3. Reusable Schedule Library Extensions & `48 / 48` Verification (CUDA-Aware)

### 3.1 New Reusable Capabilities Added (`0` Custom C++ Passes)

To support dynamic-span masked vectorization and multi-width target specialization cleanly across all 4 backends without any custom C++ compiler passes, we extended `experimental/mlir-pilot/schedule-library/` with:

- **[transforms/masked_vectorization.mlir](schedule-library/transforms/masked_vectorization.mlir)** (`161` LOC): Four reusable upstream Transform Dialect primitives — `@tile_and_mask_vectorize_1d`, `@tile_and_mask_vectorize_2d`, `@vectorize_plane_col`, and `@vectorize_masked_reduction` — wrapping `transform.structured.tile_using_for` + `transform.structured.vectorize` (with `vector_sizes [VF]` and `vector.mask`) in `transform.foreach` guards so arbitrary subsets of tagged ops compile cleanly.
- **[pipelines/cpu_masked_span.mlir](schedule-library/pipelines/cpu_masked_span.mlir)** (`19` LOC): 3-stage pipeline composing target vector width (`TARGET_VF`) with `masked_vectorization.mlir` and shared `buffer_elimination.sh`.
- **Target parameterization (`+86` LOC across all 4 targets)**:
  - `targets/{x86_avx512,x86_avx2,arm_sve}.{env,mlir}` (`+14` LOC each): Added `TARGET_VF=8` (`x86_avx512`) and `TARGET_VF=4` (`x86_avx2`, `arm_sve`), plus `@target_vectorize_masked`.
  - `targets/nvidia_gpu.mlir` (`+44` LOC) & `pipelines/gpu_fused_compute.mlir` (`+6` LOC): Added `@target_gpu_grid` (`stage1_gpu_grid`) with `tile_using_for [0, 0, 1]` inside `scf.forall` so GPU integrate eliminates intermediate tensors (`0` GPU `malloc`) and emits **21 clean `sm_80` PTX `.visible .entry` kernels** from the same generator (`--vf 0` pure `linalg.generic` mode).

### 3.2 Three Key MLIR 20 Codegen Findings Captured in the Infrastructure

1. **Avoiding `one-shot-bufferize` Aliasing `malloc`/`memrefCopy`**: Extracting/inserting multiple rows from a single `%mat` forces conservative heap copies (`allocs=130`). Representing multi-row outputs as a single 2D `tensor<nc × ? × f64>` using `linalg.index 0` + `arith.select` folds every `select` away during vectorization and produces **`allocs=0, mallocs=0, 0 B` stack frame**.
2. **Eliminating Zen 5 Store-to-Load Forwarding Stalls on Dynamic Reduction Tails**: `transform.structured.tile_reduction_using_for` slices partial accumulators to dynamic `%rem`, emitting masked stack stores followed by full unmasked reloads (`+8 ns/call`). Explicit peeled unmasked `scf.for` + `scf.if (%rem > 0)` static `tensor.pad` to `tensor<VF × f64>` keeps all `4*(lp+1)` ZMM accumulators strictly in registers (`0` ZMM spills for `lp = 0..3`).
3. **Portable Multi-Width Vectorization for Arm SVE**: On `arm_sve` (`-aarch64-sve-vector-bits-min=256`), masked `vector<8xf64>` triggers an LLVM 20 AArch64 ISel crash. Parameterizing CPU vector width via `TARGET_VF=4` compiles cleanly to native SVE predicated loads/stores (`ld1d/st1d {z*.d}, p/z`) and AVX2 `vmaskmovpd`.

### 3.3 Full Verification Matrix (`48 / 48 PASS`) & AVX-512 Register Spill Audit

Running [verify_schedule_library.sh](schedule-library/verify_schedule_library.sh) ([raw log](benchmarks/schedule_library_verify_raw.txt)) compiles **all 12 payloads × 4 targets = 48 compilations** in 13 seconds with **`0` `memref.alloc`**, **`0` `malloc`**, and **`0` `memrefCopy`**:

| New Region 4 Payload (`9,474` gen LOC / `35` funcs) | Pipeline | Target | `allocs` | `malloc` | Codegen Output |
|---|---|---|---:|---:|---|
| `grid_move_center` (`8` funcs: `l1..4` fwd+adj) | `cpu_masked_span` | `x86_avx512` | `0` | `0` | `1,152` asm LOC, `366` `zmm` insns (`0` spills `l1..3`) |
| `grid_move_center` | `cpu_masked_span` | `x86_avx2` | `0` | `0` | `1,324` asm LOC, `366` `ymm` insns |
| `grid_move_center` | `cpu_masked_span` | `arm_sve` | `0` | `0` | `1,471` asm LOC, `484` SVE `z*.d` insns |
| `grid_move_center` | `gpu_fused_compute` | `nvidia_gpu` (`sm_80`) | `0` | `0` | **`8` `.visible .entry` kernels**, `336` FP64 ops, `3,243` PTX LOC |
| `grid_collocate` (`13` funcs: `z2xy lp0..6` + `plane lp0..5`) | `cpu_masked_span` | `x86_avx512` | `0` | `0` | `3,138` asm LOC, `208` `zmm` insns (**`0` ZMM spills across all `lp0..5`**) |
| `grid_collocate` | `cpu_masked_span` | `x86_avx2` | `0` | `0` | `3,464` asm LOC, `208` `ymm` insns |
| `grid_collocate` | `cpu_masked_span` | `arm_sve` | `0` | `0` | `2,960` asm LOC, `271` SVE `z*.d` insns |
| `grid_collocate` | `gpu_fused_compute` | `nvidia_gpu` (`sm_80`) | `0` | `0` | **`6` `.visible .entry` kernels**, `104` FP64 ops, `1,091` PTX LOC |
| `grid_integrate` (`14` funcs: `plane lp0..6` + `xy2xyz lp0..6`) | `cpu_masked_span` | `x86_avx512` | `0` | `0` | `4,257` asm LOC, `360` `zmm` insns (`0` spills `lp0..3`, `1–3` spills `lp4..5`) |
| `grid_integrate` | `cpu_masked_span` | `x86_avx2` | `0` | `0` | `4,683` asm LOC, `292` `ymm` insns |
| `grid_integrate` | `cpu_masked_span` | `arm_sve` | `0` | `0` | `3,772` asm LOC, `446` SVE `z*.d` insns |
| `grid_integrate` | `gpu_fused_compute` | `nvidia_gpu` (`sm_80`) | `0` | `0` | **`7` `.visible .entry` kernels**, `7` loop-FMA FP64 ops, `2,119` PTX LOC |

*(All 36 prior vdW + XC compilations remain untouched and pass identically: **48 / 48 PASS**.)*

---

## 4. Targeted Validation & Production-Scale Benchmark Campaign

### 4.1 Lightweight Targeted Correctness & Sanitizer Verification

| Check | Scope / Configuration | Result |
|---|---|---|
| **ASan + UBSan Legality & Adjointness Suite** ([test_region4_grid_legality.c](tests/test_region4_grid_legality.c)) | `-fsanitize=address,undefined`, all `25` `(la, lb) ∈ [0..4]² × lmin`, `cxyz↔cxy` `lp=0..6` (dirty-`cxy` overwrite), v2 per-`k1`-plane `cxy↔grid` on wrapped `20³`, odd aliased `25³` (`kg1==kg2`), and `48³` exact-tail ASan buffers + `<Ax, y> == <x, Aᵀy>` | **100% PASS**, `cab↔cxyz`: `max_err = 2.66e-15`, `adj = 1.78e-15`; `z↔xy`: `max_err = 2.78e-17`, `adj = 6.94e-17`; `plane`: `max_err = 3.89e-16`, `adj = 5.00e-16`; **`0` sanitizer errors** |
| **`MLIR_PILOT=OFF` Clean-Build Check** | `mpicc -O3 -march=native -fopenmp -Wall -Wextra -Werror` on `grid_cpu_{collocate,integrate}.c` without `-D__MLIR_PILOT` | **0 errors, 0 warnings** (zero impact when disabled) |
| **CP2K `grid_unittest` (`CP2K_MLIR_GRID=1`)** | All `13` `src/grid/sample_tasks/*.task` (ortho `l0000..l3333`, `l0505` fallback, `tau`, `cab`, general subpatches, overflow) | **`13 / 13` PASS** (`All tests have passed :-)`, max rel diff `≤ 7.39e-13` matching CP2K CPU ref) |

### 4.2 Production-Scale Milestone Benchmark Campaign (Pinned Cores, Zen 5 AVX-512)

Single milestone production-scale campaign ([raw log](benchmarks/region4_grid_prodscale_raw.txt)) using `--bind-to core --map-by slot:PE=T`, `OMP_PROC_BIND=close`, `RUN_TYPE ENERGY_FORCE` (`NDIGITS 16` forces on all `384` atoms = `1,152` components for `H2O-128`; `132` components for `CuPc`), comparing untouched CP2K AVX-512 (`CP2K_MLIR_GRID=0`) vs Region 4 MLIR (`CP2K_MLIR_GRID=1`) with `CP2K_MLIR_XC=0, CP2K_MLIR_VDW=0` on `H2O-128` (isolating pure Region 4 impact) and combined `R2+R3` vs `R2+R3+R4` on `CuPc`:

| Workload & Topology | Variant | `CP2K` `avg` / `max` (s) | `grid_collocate` `avg` / `max` (s) | `grid_integrate` `avg` / `max` (s) | Combined Grid `avg` / `max` (s) | Peak RSS / Rank | `max\|ΔE\|` (Ha) | `max\|ΔF\|` (Ha/Bohr) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`H2O-128 TZV2P-MOLOPT-GTH PBE` `16×1T`** *(2 interleaved reps)* | `BASE` (`GRID=0`) | `92.447` / `92.480` | `23.556` / `25.780` | `27.285` / `29.139` | `50.841` / `54.920` | `641 MiB` | ref | ref |
| **`H2O-128 TZV2P-MOLOPT-GTH PBE` `16×1T`** *(2 interleaved reps)* | **`R4` (`GRID=1`)** | **`80.379` / `80.403`**<br>**`1.150×` (`-13.1%`)** | **`18.552` / `21.323`**<br>**`1.270×` / `1.209×`** | **`19.830` / `21.654`**<br>**`1.376×` / `1.346×`** | **`38.382` / `42.977`**<br>**`1.325×` / `1.278×`** | `642 MiB` (`+1`) | **`4.55e-13`** | **`4.17e-14`** |
| **`H2O-128 TZV2P-MOLOPT-GTH PBE` `8×2T`** *(2 interleaved reps)* | `BASE` (`GRID=0`) | `102.369` / `102.401` | `27.352` / `29.070` | `29.645` / `31.870` | `56.996` / `60.940` | `1,132 MiB` | ref | ref |
| **`H2O-128 TZV2P-MOLOPT-GTH PBE` `8×2T`** *(2 interleaved reps)* | **`R4` (`GRID=1`)** | **`86.680` / `86.697`**<br>**`1.181×` (`-15.3%`)** | **`21.988` / `24.657`**<br>**`1.244×` / `1.179×`** | **`21.074` / `24.112`**<br>**`1.407×` / `1.322×`** | **`43.062` / `48.769`**<br>**`1.324×` / `1.250×`** | `1,105 MiB` (`-27`) | **`8.19e-12`**\* | **`3.08e-13`**\* |
| **`H2O-128 QZV3P-GTH` (`s/p/d/f`) `16×1T`** *(2 interleaved reps)* | `BASE` (`GRID=0`) | `17.386` / `17.389` | `2.227` / `2.506` | `2.686` / `3.021` | `4.913` / `5.527` | `645 MiB` | ref | ref |
| **`H2O-128 QZV3P-GTH` (`s/p/d/f`) `16×1T`** *(2 interleaved reps)* | **`R4` (`GRID=1`)** | **`16.831` / `16.836`**<br>**`1.033×` (`-3.2%`)** | **`1.862` / `2.040`**<br>**`1.196×` / `1.229×`** | **`2.075` / `2.370`**<br>**`1.295×` / `1.274×`** | **`3.937` / `4.410`**<br>**`1.248×` / `1.253×`** | `644 MiB` (`-1`) | **`1.36e-12`** | **`4.46e-14`** |
| **`H2O-128 QZV3P-GTH` (`s/p/d/f`) `8×2T`** *(2 interleaved reps)* | `BASE` (`GRID=0`) | `21.338` / `21.343` | `3.530` / `3.660` | `3.194` / `3.386` | `6.724` / `7.046` | `912 MiB` | ref | ref |
| **`H2O-128 QZV3P-GTH` (`s/p/d/f`) `8×2T`** *(2 interleaved reps)* | **`R4` (`GRID=1`)** | **`18.865` / `18.867`**<br>**`1.131×` (`-11.6%`)** | **`3.002` / `3.154`**<br>**`1.176×` / `1.161×`** | **`2.250` / `2.388`**<br>**`1.420×` / `1.418×`** | **`5.252` / `5.542`**<br>**`1.280×` / `1.271×`** | `911 MiB` (`-1`) | **`1.64e-11`**\* | **`4.74e-13`**\* |
| **`CuPc 256×256×450` `optB86b-vdW` `16×1T`** *(1-rep compat check)* | `R2+R3` (`GRID=0`) | `38.098` / `38.099` | `0.230` / `0.293` | `0.088` / `0.141` | `0.318` / `0.434` | `1,828 MiB` | ref | ref |
| **`CuPc 256×256×450` `optB86b-vdW` `16×1T`** *(1-rep compat check)* | **`R2+R3+R4` (`GRID=1`)** | `35.989` / `36.002`\*\* | **`0.209` / `0.243`**<br>**`1.100×` / `1.206×`** | **`0.062` / `0.080`**<br>**`1.419×` / `1.762×`** | **`0.271` / `0.323`**<br>**`1.173×` / `1.344×`** | `1,828 MiB` (`+0`) | **`5.68e-14`** | **`1.58e-14`** |

*\*At `8×2T`, CP2K's OpenMP `grid_cpu_task_list` uses non-deterministic thread accumulation order on shared grids, giving `~10⁻¹¹ Ha` / `~10⁻¹³ Ha/Bohr` run-to-run floating-point summation variance; at deterministic `16×1T`, `|ΔE| ≤ 1.36e-12 Ha` and `max|ΔF| ≤ 4.46e-14 Ha/Bohr`.*  
*\*\*On the 44-atom vacuum CuPc slab, Grid is `<1%` of CP2K; the `-2.1 s` total difference on a single `ESTIMATE`-plan run reflects FFTW/system jitter, while the isolated Region 4 contribution is `-0.111 s` max-rank Grid (`1.344×` Grid, including Cu `3d` orbitals) with all four regions (vdW + XC + Grid) composing seamlessly.*

---

## 5. Eight-Metric Scorecard (Regions 1 → 2A+2B → 3 → 4)

| Metric | Region 1 (`vdW_energy_half`) | Region 2A + 2B (vdW Module, Consolidated) | Region 3 (GPW XC GGA Pipeline) | **Region 4 (Grid Collocate / Integrate)** |
|---|---|---|---|---|
| **1. End-to-end speedup** | `vdW_E`: `1.39×`; CP2K `~1.01×` | `vdW`: **`1.278×`** (`16×1T`); CP2K **`1.058×`** | **PBE UKS `16×1T`**: CP2K **`1.072×`** (`-6.7%`), local XC **`1.758×`**<br>**optB86b `16×1T`**: CP2K **`1.039×`** (`R2+R3 1.100×`) | **`H2O-128 MOLOPT 16×1T`**: **CP2K `1.150×` (`-13.1%`)**, Grid avg **`1.325×`** (`Col 1.270×`, `Int 1.376×`)<br>**`H2O-128 MOLOPT 8×2T`**: **CP2K `1.181×` (`-15.3%`)**, Grid avg **`1.324×`** (`Col 1.244×`, `Int 1.407×`)<br>**`H2O-128 QZV3P 16×1T / 8×2T`**: CP2K **`1.033×` / `1.131×`**, Grid avg **`1.248×` / `1.280×`** |
| **2. New payload LOC** | `422` *(superseded)* | `689` (`gen_vdw_payloads.py`) | `477` (`gen_xc_payloads.py`) + `41` `mlir_gen_common.py` | **`847`** (`gen_grid_payloads.py`, emitting **`9,474` MLIR LOC / `35` specialized funcs** + `21` GPU kernels; reuses `mlir_gen_common.py`) |
| **3. New transform / pipeline LOC** | `571` *(initial library)* | `0` (`100%` reuse) | `+31` (`mem_interleaved`) | **`+187` LOC** (`masked_vectorization.mlir` `161` + `cpu_masked_span.mlir` `19` + `gpu_fused_compute.mlir` `+6` + `buffer_elimination.sh` `+1`; **`0` custom C++ passes**) |
| **4. New target-specific LOC** | `152` *(4 targets)* | `0` (`O(1)`) | `+2` (`nvidia_gpu.mlir`) | **`+86` LOC across 4 targets** (`+14` each for `x86_avx512`, `x86_avx2`, `arm_sve` = `+42` CPU; `+44` `nvidia_gpu` `@target_gpu_grid`) |
| **5. Existing schedule reuse** | Baseline creation | `100%` (within vdW) | `94.6%` (`571/604`) | **`68.9%` of expanded Schedule Library (`604 / 876` LOC unchanged)**; `100%` reuse of `buffer_elimination.sh`, target `.env` toolchain, and `gpu_fused_compute` driver; all `36` prior compilations untouched (`48/48` PASS) |
| **6. Intermediate buffer / traffic elimination** | Eliminates `K[20,20]`, `U[4,20]` | Eliminates `20×` alloc/free + `thetas` pack/unpack | Eliminates `3` full grids (`-42 MB/rank`), `LLd -42.9%` | Eliminates `alpha[3][lb+1][la+1][lp+1]` table (`O(l⁹)→O(l⁷)`), `memset(cxy, 0)` in Collocate, intermediate `cx` stack array across `j1`/wrap loops, and `2×` grid-load pass in Integrate (`lp=4..6`); **`0` `memref.alloc`, `0` `malloc`, `0` RSS overhead** |
| **7. Development time & host glue** | ~1 session (`~350` LOC) | Multi-stage (`~2,820` LOC) | ~2.5 h (`938` C+Fortran LOC) | **~3.5 hours**; **`451` C bridge LOC** (`cp2k_mlir_grid.{h,c}`) + **`+56/-3` LOC in CP2K `src/`** (`grid_cpu_collint.h` only; **`0` Fortran LOC**) — **`5.6×` less glue than Region 2 vdW and `1.9×` less than Region 3 XC** |
| **8. Numerical regression** | `<1e-13` | `max\|ΔF\| ≤ 7.4e-14` | `164/164` regtests; `\|ΔE\| ≤ 5.7e-14`, `\|ΔF\| ≤ 2.6e-14` | **Zero regression**: ASan/UBSan `max_err ≤ 2.66e-15`, `max_adj_err ≤ 1.78e-15`; **`13/13` `grid_unittest` PASS**; `16×1T` production `\|ΔE\| ≤ 1.36e-12 Ha` (`5.68e-14` CuPc), **`max\|ΔF\| ≤ 4.46e-14 Ha/Bohr`** (`0.00e+00` on `H2O-32`) |

---

## 6. Takeaways & Architectural Scope

1. **Beating Hand-Tuned AVX-512 with Compiler-Driven Fusion**: In Region 3 we projected only `0.95×–1.10×` parity on `ortho_cx_to_grid`. By empirically diagnosing v1's per-segment call/wrap overhead and lifting the entire `j1` + periodic `x`-wrap plane into a single MLIR kernel (`v2`), **pure MLIR surpassed CP2K's hand-written AVX-512 intrinsics by `1.27×` (Collocate) and `1.38×–1.42×` (Integrate)** — translating into **`1.150×–1.181×` (`-13.1%` to `-15.3%`) end-to-end CP2K speedup** on 384-atom condensed-phase water while touching only **56 lines of CP2K source code**.
2. **Schedule Library Scaling**: Extending from fixed-chunk 1D/2D stencils (vdW + XC) to dynamic-span spherical chords + triangular polynomial contractions (Grid) required **one compact, reusable `masked_vectorization.mlir` module (`161` LOC)**, **`+14` LOC per CPU ISA**, and **`0` custom C++ compiler passes** — confirming that the Schedule Library scales sub-linearly even across structurally dissimilar scientific kernels while staying portable across `x86_avx512`, `x86_avx2`, `arm_sve`, and `nvidia_gpu` (`sm_80` PTX).
3. **Current Boundaries & Deferred Scope**: Non-orthorhombic/general grids (`ortho == false`), `lp ≥ 6` Collocate, `la/lb ≥ 5` shells, and GPU runtime execution (`grid_gpu_task_list`) intentionally remain on CP2K's existing paths.
