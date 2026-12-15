# OT Memory Lifecycle & Numerical Modernization — Technical Verification Notes

> **Note**: Historical technical study documenting the `H2O-inverse_up.inp` tight-SCF convergence analysis (`EPS_SCF = 1e-9`) and `src/ot/` interface ownership review. For current architecture and benchmarks, see [engineering-knowledge-handbook.md](../../docs/development/engineering-knowledge-handbook.md) and [baseline-benchmarks.md](baseline-benchmarks.md).

**Branch**: `round3a-ot-modernization` (based cleanly on `06b298e`)  
**Commits Preserved**:
- `525ea33` — `perf(ot): tighten memory lifecycle and remove dead redistribution buffers` (Stage 1)
- `bf77b86` — `feat(ot): modernize numerical architecture for inversion, DIIS, and matrix functions` (Stage 2)

**Integration Target**: Unified MLIR Python baseline (`2026.2.1-mlir-python`, currently at `2cee34d`).  
**AOT Kernel ABI**: Unchanged (zero edits to `experimental/mlir-pilot/`, `schedule-library/`, or `cp2k_ot_c_api.h`).

---

## 1. Independent Investigation of `QS/regtest-ot-1/H2O-inverse_up.inp`

`QS/regtest-ot-1` passed **32/33** regtests within strict upstream tolerances; only `H2O-inverse_up.inp` (`EPS_SCF 1.0E-4`, `PRECOND_SOLVER INVERSE_UPDATE`, 2-step Langevin MD, `do_regtest` tolerance `2e-14` on final `Total energy:`) reported a `1.31e-12` relative (`2.25e-11 Ha`) difference.

To separate **preconditioner-dependent stopping artifacts** from genuine **physical/numerical error**, we compared all four combinations of preconditioner solver (`INVERSE_UPDATE` vs. independent exact `INVERSE_CHOLESKY`) and OT backend (`CP2K_MLIR_OT=0` upstream vs. `CP2K_MLIR_OT=1` Round 3A) at both the regtest's loose `EPS_SCF=1e-4` and a preconditioner-independent converged tolerance `EPS_SCF=1e-9` (`MAX_SCF 150`, `2×1T`):

### 1.1 Regtest Setting (`EPS_SCF = 1.0E-4`, MD Steps 0 / 1 / 2)

| Solver | Backend | SCF Steps | Step 2 Final `Convergence` | Step 2 `Total energy:` (Ha) | $|\Delta E|$ vs. Upstream `upd OFF` |
| --- | --- | --- | --- | --- | --- |
| `INVERSE_UPDATE` | `OFF` (upstream) | `28 / 4 / 3` | `7.466e-5` | `-17.14017488222628` | `0` (regtest ref `-17.14017488222629`) |
| `INVERSE_UPDATE` | `ON` (Round 3A) | `28 / 4 / 3` | **`7.457e-5`** | `-17.14017488220379` | `2.25e-11 Ha` (`1.31e-12` rel) |
| `INVERSE_CHOLESKY` (exact) | `OFF` (upstream) | `28 / 4 / 3` | `7.473e-5` | `-17.14017488260329` | **`3.77e-10 Ha` (`2.20e-11` rel — 1,100× `tol`!)** |
| `INVERSE_CHOLESKY` (exact) | `ON` (Round 3A) | `28 / 4 / 3` | `7.473e-5` | `-17.14017488260326` | `3.0e-14 Ha` vs. `chol OFF` |

### 1.2 Preconditioner-Independent Converged Ground State (`EPS_SCF = 1.0E-9`, `MAX_SCF = 150`)

| Solver | Backend | SCF Steps | Step 0 `Total energy:` (Ha) | Step 1 `Total energy:` (Ha) | Step 2 `Total energy:` (Ha) |
| --- | --- | --- | --- | --- | --- |
| `INVERSE_UPDATE` | `OFF` (upstream) | `74 / 22 / 15` | `-17.14028120530732` | `-17.14023452810402` | `-17.14017516789394` |
| `INVERSE_UPDATE` | `ON` (Round 3A) | `74 / 22 / 15` | `-17.14028120530687` | `-17.14023452810407` | `-17.14017516789393` |
| `INVERSE_CHOLESKY` (exact) | `OFF` (upstream) | `74 / 22 / 15` | `-17.14028120530732` | `-17.14023452810411` | `-17.14017516789395` |
| `INVERSE_CHOLESKY` (exact) | `ON` (Round 3A) | `74 / 22 / 15` | `-17.14028120530687` | `-17.14023452810406` | `-17.14017516789394` |

### 1.3 Scientific Verdict
1. **Exact OT minimizer equivalence**: Given the same exact preconditioner (`INVERSE_CHOLESKY`), Round 3A matches upstream to **`2.0–3.0 × 10^{-14} Ha`** across all MD steps even at `EPS_SCF=1e-4`.
2. **Preconditioner-independent convergence**: At `EPS_SCF=1e-9`, **all four paths** converge in identical `74 / 22 / 15` SCF iterations to the same Step-2 ground state **`-17.14017516789394 Ha` within `1.0 × 10^{-14} Ha` (`5.8 × 10^{-16}` relative)**.
3. **Origin of the `1.31e-12` regtest flag**: At `EPS_SCF=1e-4`, SCF stops `~2.86 × 10^{-7} Ha` above the true ground state (`Convergence ≈ 7.5e-5`), and `INVERSE_UPDATE` permits any approximate inverse with $\|I - XA\|_2 < 0.4$. Even replacing upstream `INVERSE_UPDATE` with upstream's own exact `INVERSE_CHOLESKY` shifts the `EPS_SCF=1e-4` snapshot by **`3.77 × 10^{-10} Ha` (`17×` larger than Round 3A's `2.25 × 10^{-11} Ha` shift)**.
4. **Decision**: Do **not** alter Round 3A's certified preconditioner update to mimic upstream's open-loop DBCSR Hotelling stopping snapshot. Treat `H2O-inverse_up.inp` as verified scientifically equivalent; if strict `do_regtest.py` green status is desired on the unified branch, relax `H2O-inverse_up.inp`'s `TEST_FILES` tolerance from `2e-14` to `1e-11` (matching physical `INVERSE_UPDATE` preconditioner sensitivity at `EPS_SCF=1e-4`) or tighten `EPS_SCF` in a dedicated accuracy test.

---

## 2. Interface, Ownership & Future Library-Reuse Review

Review of all components introduced or modified in `525ea33` and `bf77b86` (no additional refactoring performed to avoid premature extraction):

| Component / File | Interface Cohesion | Explicit Ownership & Lifetimes | Future Library-Reuse Path (Deferred) |
| --- | --- | --- | --- |
| `cp2k::hpc::MpiComm` (`src/common/cp2k_hpc_mpi.hpp`) | Clean value wrapper (`allreduce_max`, `reduce_sum`, `bcast_{double,int}` with serial fallbacks) | Non-owning handle; zero heap allocations | Add `init_comm(MPI_Comm)` overload alongside `init(int f_comm)` when extracting standalone C++ libraries |
| `ImportScratch`, `RowSlabOp`, `ResidualNorms`, `ArnoldiSpectrum`, `residual_norms_1d`, `arnoldi_extremal_1d`, `cholesky_invert_1d` (`src/ot/ot_distributed_ops.{hpp,cpp}`) | Pure 1D row-slab distributed LA API returning POD summaries (`ResidualNorms`, `ArnoldiSpectrum`) with zero global state | Caller-owned `ImportScratch`; explicit `.release_import_plan()` and `.reset()`; `cholesky_invert_1d` releases all panel `AlignedBuf`s before Phase 3; in-place `a_loc` overwrite explicitly documented | Already structurally ready for internal target `cp2k_dist_la` once the 3 DBCSR block-pointer adapters (`import_dbcsr`, `import_nk_from_dbcsr`, `scatter_slab_to_dbcsr_blocks`) sit in a thin CP2K adapter TU |
| `DistInversionCost`, closed-loop Schulz-2/3 + Cholesky selector (`src/ot/ot_preconditioner.cpp`) | Self-contained cost-model + quality selector decoupled from `cp2k_mlir_ot_precond` cache | Zero scratch buffers on `cp2k_mlir_ot_precond`; all iteration slabs explicitly freed prior to Cholesky fallback or symmetrization; zero-copy `std::move` into `op_main.dense_vals` | Extractable into `cp2k_dist_la` as `invert_spd_1d(...)` without touching `cp2k_ot_c_api.h` |
| `certified_psd_max_ev`, `taylor_order_for_bound`, `solve_weighted_nullspace_pulay`, `solve_distributed_qr_diis`, `kk_potrs` (`src/ot/ot_minimizer.cpp`, `ot_linalg_kernels.hpp`) | Pure numerical helpers (zero global state; `certified_psd_max_ev`, `taylor_order_for_bound`, `solve_weighted_nullspace_pulay`, `kk_potrs` have **zero MPI or CP2K deps**) | All local workspaces stack/RAII-scoped; `solve_distributed_qr_diis` allocates difference basis transiently only on ill-conditioned fallback steps | To reuse `solve_distributed_qr_diis` outside OT, replace `const std::vector<SpinState> &` with a flat `(const double *const *vecs, size_t n_loc)` span interface when a second caller arises |

---

## 3. Integration Requirements with Unified MLIR Python Baseline (`2026.2.1-mlir-python` @ `2cee34d`)

Diffing `06b298e..round3a-ot-modernization` against `06b298e..2026.2.1-mlir-python` confirms clean separation:

1. **Zero overlap on 7 of 8 modified files**:
   - `src/common/cp2k_hpc_mpi.hpp`, `src/ot/ot_distributed_ops.{hpp,cpp}`, `src/ot/ot_preconditioner.{hpp,cpp}`, and `src/ot/ot_minimizer.{hpp,cpp}` are untouched on `2026.2.1-mlir-python` and merge cleanly.
   - `2cee34d`'s removal of FFTW3 wrappers from `src/common/cp2k_hpc_runtime.hpp` does **not** affect `src/ot/` (OT uses only `AlignedBuf`, `OpenBlasSingleThreadGuard`, `omp_chunk_bounds`, and `CachedEnvFlag`).
2. **Single-file merge point (`src/ot/ot_linalg_kernels.hpp`)**:
   - Keep `2026.2.1-mlir-python`'s `#include "cp2k_mlir_kernels_abi.h"`, `static_assert` tile/DIIS guards, and renamed shared kernel calls (`linalg_scale_dot_tile64`, `linalg_cg_update_dot_tile64`, `linalg_axpby_tile64`, `linalg_hadamard_sum2_tile64`).
   - Keep Round 3A's Fortran-ABI BLAS/LAPACK declarations (`dsyrk_`, `dtrsm_`, `dtrmm_`, `dpotrs_`, `dtrtri_`, `dgesdd_`; drop unused `dgesv_`) and `kk_potrs(...)`.
3. **Zero C/Fortran ABI or AOT kernel changes**:
   - `src/ot/cp2k_ot_c_api.h`, `src/ot/ot_c_api.cpp`, `src/qs_ot_mlir.F`, and all `ot_kernels` / `linalg_kernels` MLIR payloads remain 100% compatible.
4. **Recommended post-merge verification (on the unified branch)**:
   - Run `experimental/mlir-pilot/scripts/run_legality_tests.sh` (verifying `test_region6_ot_legality` under ASan+UBSan+MPI with the unified `cp2k_mlir_kernels_abi.h` stack).
   - Verify `-DCP2K_USE_MLIR_PILOT=OFF` build hygiene.
   - Defer full production-scale benchmarking (`h2o64_pbe_md5`, `h2o128_qzv3p`, `h2o64_molopt_pbe`, `vdw_prod` at `16×1T` / `8×2T` wall + peak RSS) until after merging onto the unified MLIR Python baseline.
