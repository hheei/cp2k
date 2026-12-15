# CP2K Production-Scale Benchmark & Profiling Report

End-to-end wall-time, Peak RSS, scientific accuracy, and per-timer profiling comparison of stock CP2K (`CP2K_MLIR_*=0`) versus the integrated MLIR AOT + modern C++20 subsystems (`CP2K_MLIR_*=1`) on MPI-dominant single-node workloads.

## 1. Experimental Setup

- **Hardware**: AMD Ryzen 9 9950X (Zen 5, 16 physical cores / 32 threads, AVX-512), pinned to exclusive physical cores `0–15`.
- **Software stack**: GCC 14.2.0 / GFortran 13.3.0, OpenMPI 4.1.6, OpenBLAS 0.3.26, FFTW 3.3.10, LibXC 7.0.0, LIBXSMM, official MLIR/LLVM Python bindings `20.1.7` (`mlir/toolchain/pixi.{toml,lock}`).
- **Build & runtime**: `cp2k.psmp` (`Release`, `-O3 -march=native`, `-DCP2K_USE_MLIR=ON`), launched with:
  ```bash
  taskset -c 0-15 mpiexec -n <ranks> --map-by slot:PE=<threads> --bind-to core ...
  OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=close OMP_PLACES=cores
  ```
- **Protocol**: Symmetric interleaved execution of `OFF` (`CP2K_MLIR_*=0`) and `ON` (all subsystems enabled; median of 2 repetitions) on the same binary.
- **Raw data**: [baseline_prodscale_results.json](../benchmarks/baseline_prodscale_results.json) · [schedule_library_verify_raw.txt](../benchmarks/schedule_library_verify_raw.txt) · [scf_xc_core_prodscale_results.json](../benchmarks/scf_xc_core_prodscale_results.json).

---

## 2. End-to-End Wall Time, Peak RSS, & Numerical Equivalence

| Workload | Topology | `OFF` (s) | `ON` (s) | Speedup | Peak RSS `OFF → ON` (MiB) | `|ΔE|` vs. `OFF` (Ha) | `max|ΔF|` vs. `OFF` (Ha/bohr) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`h2o64_pbe_md5`** (64 H₂O, PBE NVE MD, 5 steps) | `16×1T` | 23.819 | **15.134** | **`1.574×`** | `304 → 344` | `3.87e-12` (step 0) / `1.67e-06`† | — (MD) |
| **`h2o64_pbe_md5`** | `8×2T` | 23.940 | **14.407** | **`1.662×`** | `419 → 496` | `1.50e-11` (step 0) / `1.67e-06`† | — (MD) |
| **`h2o64_molopt_pbe`** (64 H₂O, `TZV2P-MOLOPT`, 400 Ry) | `16×1T` | 34.176 | **26.716** | **`1.279×`** | `398 → 414` | `2.27e-13` | `0.00e+00` (576 comps) |
| **`h2o64_molopt_pbe`** | `8×2T` | 34.623 | **27.280** | **`1.269×`** | `580 → 649` | `4.55e-12` | `1.00e-11` (576 comps) |
| **`vdw_prod`** (32 H₂O, `optB86b-vdW` DRSLL, 600 Ry) | `16×1T` | 5.331 | **3.715** | **`1.435×`** | `337 → 356` | `1.14e-13` (`|ΔE_disp|=9.77e-15`) | — (`MEDIUM` print) |
| **`vdw_prod`** | `8×2T` | 5.262 | **3.636** | **`1.447×`** | `479 → 517` | `1.14e-13` (`|ΔE_disp|=9.77e-15`) | — (`MEDIUM` print) |
| **`h2o128_qzv3p`** (`benchmarks/QS/H2O-128.inp`, `QZV3P-GTH`, `AO=7296, MO=512`) | `16×1T` | 13.398 | **10.616** | **`1.262×`** | `605 → 830`‡ | `9.09e-12` | `1.00e-10` (1152 comps) |
| **`h2o128_qzv3p`** | `8×2T` | 14.151 | **10.875** | **`1.301×`** | `1015 → 1329`‡ | `5.00e-12` | `1.00e-11` (1152 comps) |

> † Under loose SCF convergence (`EPS_SCF = 1e-5`, orbital-gradient stopping criterion) with `PRECOND_SOLVER INVERSE_UPDATE`, step 0 agrees to `3.87e-12–1.50e-11 Ha`, while step 5 differs by `1.67e-6 Ha` across the 5-step NVE trajectory as dense unfiltered Hotelling and stock sparse filtered Hotelling yield slightly different loose-SCF stopping snapshots (see [scf-xc-core-optimization.md](scf-xc-core-optimization.md) §2.1). Preconditioner-independent convergence at `EPS_SCF = 1e-9` has been verified on `H2O-inverse_up.inp` ([ot-numerical-modernization.md](ot-numerical-modernization.md) §1); a dedicated tight-SCF NVE trajectory check for `h2o64_pbe_md5` has not yet been run.
> ‡ Force differences (`0` to `1e-10 Ha/bohr`) lie within 0–1 ULP of CP2K's 8-digit `FORCES|` output format. Peak RSS on `h2o128_qzv3p` predates caller-scoped `ImportScratch` and Hotelling temporary-lifetime release (which reduced isolated $N=2048$ peak allocation from `9–10` to `6.3` slabs).

---

## 3. Per-Subsystem CP2K Timer Breakdown (`16×1T` / `8×2T`)

| Workload & CP2K Timer | `OFF` `16×1T` / `8×2T` (s) | `ON` `16×1T` / `8×2T` (s) | Speedup `16×1T` / `8×2T` | Notes |
| --- | ---: | ---: | ---: | --- |
| `h2o64_pbe_md5` — `xc_vxc_pw_create` (62 calls) | `5.155 / 5.144` | **`1.202 / 1.314`** | **`4.29× / 3.91×`** | Ray-space Half-Z RKS XC + MLIR PBE |
| `h2o64_pbe_md5` — `pbe_lda_eval` (62 calls) | `0.882 / 0.893` | **`0.165 / 0.168`** | **`5.35× / 5.32×`** | Zero-libm FP64 MLIR PBE |
| `h2o64_pbe_md5` — `ot_scf_mini` (56 calls) | `3.204 / 3.215` | **`1.323 / 1.094`** | **`2.42× / 2.94×`** | 1D row-slab OT session |
| `h2o64_pbe_md5` — `build_core_ppl` / `ppl_forces` | `0.179 / 0.184` · `0.327 / 0.377` | **`0.140 / 0.146` · `0.204 / 0.236`** | **`1.28× / 1.26×` · `1.60× / 1.60×`** | Portable C++20 `Vec8` (`+9%–16%` vs. AVX-512 intrinsics) |
| `h2o64_molopt_pbe` — `build_core_ppl` | `1.791 / 1.586` | **`0.974 / 0.981`** | **`1.84× / 1.62×`** | Portable C++20 `Vec8` + flattened `OsTables` (`+12%–15%` vs. AVX-512 intrinsics) |
| `h2o64_molopt_pbe` — `build_core_ppl_forces` | `3.806 / 4.099` | **`1.633 / 1.833`** | **`2.33× / 2.24×`** | Exact force `mmax` bound (`+8%–10%` vs. AVX-512 intrinsics) |
| `h2o64_molopt_pbe` — `xc_vxc_pw_create` | `1.137 / 1.120` | **`0.328 / 0.326`** | **`3.47× / 3.44×`** | MLIR PBE + ray-space XC |
| `vdw_prod` — `calculate_dispersion_nonloc` | `1.528 / 1.527` | **`1.372 / 1.385`** | **`1.11× / 1.10×`** | Register-tiled MLIR `vdW_energy_half` + Half-Z ray FFT (`B=2`) |
| `vdw_prod` — `xc_vxc_pw_create` | `1.148 / 1.164` | **`0.475 / 0.470`** | **`2.42× / 2.48×`** | MLIR LibXC `optB86b` + `PW92` + ray-space XC |

---

## 4. Remaining Profiling Bottlenecks

Across all four workloads, remaining runtime concentrates in four areas (see [engineering-knowledge-handbook.md](../../docs/development/engineering-knowledge-handbook.md) §5 and [architecture-and-roadmap.md](architecture-and-roadmap.md) for detailed derivations):

1. **Realspace Grid collocate/integrate ($33\%$–$71\%$ of wall time)**: OpenMP per-thread full-grid replication causes a $+21.4\%$ collocate slowdown at `8×2T` on `h2o128_qzv3p`, and `kColFusedMaxLp = 5` leaves $(f, f)$ pairs on the scalar fallback. Disjoint Z-slab partitioning and an `lp=6` collocate kernel address both.
2. **Preconditioner construction & residual DBCSR multiplies ($10\%$–$18\%$ of wall time)**: `make_full_single_inverse` still round-trips through DBCSR and 2D BLACS FM before importing into 1D row slabs, and `qs_ot_scf.F` recomputes $SC_0$. Building the shifted operator directly in 1D row-slab C++ eliminates these transfers.
3. **Per-FFT host metadata overhead (`src/pw/pw_methods.F`)**: Re-allocating count/displacement arrays and re-hashing grid metadata on every `fft3d` call can be removed by caching `plan_h` and persistent pointers on `pw_grid_type`.
4. **High-$L$ Core PPL recurrence accuracy & scaling (`src/aobasis/core_ppl_integrals.cpp`)**: Switching from Coulomb-style Obara–Saika VRR to direct 3-center $Q$-centered Gaussian product moments eliminates $\zeta_c/q \to 1$ cancellation at high angular momentum and lowers complexity from $O(L^4)$ to $O(L^2)$.
