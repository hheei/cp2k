# CuPc+ice CPU hotspots

Two changes removed unnecessary copies without changing the grid layout or
FFT ownership. The measurements below are **separate** two-node C2 comparisons
(64 MPI ranks, 30 OT steps, mean of two maximum-rank times per build).

| Change | Control → modified library | CP2K wall time | Independent check |
| --- | --- | ---: | --- |
| [Pass packed halo buffers directly](intel-avx-rep-memcpy.md#formal-production-implementation-and-verification) (`2294a2e`) | `RES_OLD` → `RES_NEW` | 44.888 → 41.952 s (−6.54%) | Z1 completed 10 OT steps at 16 ranks × 2 threads per node with default worker stacks. |
| [Use FFTW alignment classes](vdw-plane-copies.md#c2-fixed-work-abba-without-instrumentation) (`fca5aaf`) | `RES_NEW` → `RES_CAND` | 42.341 → 41.633 s (−1.67%) | The 20-OT probe found no staged X transforms. The 30-OT vdW timer fell 0.185 s, less than the whole-job difference. |

`RES_OLD` includes the [certified OT bound](../cupc-fft-ownership.md#separating-ot-drift-from-the-vdw-change).
`RES_NEW` is a different run in each comparison. The percentages do not add.
These timings predate the subsequent C++ refactors. See the local
[PW microbenchmarks](pw-pack-3d-box.md#current-c-implementation-and-local-checks)
and [numerical comparisons](vdw-plane-copies.md#independent-x-fft-regression-and-local-cp2k-checks)
for the shared kernels.
For layout and convergence results see [two-node scaling](../cupc-ileqm-scaling.md)
and [hybrid MPI/OpenMP](../cupc-ileqm-hybrid.md).

## Findings by function

| Function | Question | Evidence and decision |
| --- | --- | --- |
| [`plane_col_entry<3>`](grid-plane-col-3.md) | Does narrowing unaligned short tails help? | [Misalignment costs cycles](grid-plane-col-3.md#c2-64-64b-cache-line-split-test-causal-replay-and-real-c2-exposure), but 256-bit updates saved only 0.63% of mean C2 collocate time. No demonstrated end-to-end gain; keep the original code. |
| [`plane_int_entry<3>`](grid-plane-int-3.md) | Do packed sums help? Are slow loads coming from DRAM? | Reject packed sums: no consistent speedup. Of 482 latency-selected grid samples, 471 reported L1, L2 or line-fill buffer hits; just one reported local RAM. |
| [`vdw_contract<4>`](vdw-contract-4.md) | Does the 20-channel contraction spill accumulators? | No stack traffic in the hot accumulation loop. |
| [vdW X-FFT chunks](vdw-plane-copies.md) | Is a 64-byte address match necessary? | No on ileqm. Match the provider's alignment class, staging only incompatible arrays. |
| [`vdW_energy_half`](vdw-energy-half.md) | Does uneven ray count explain the slow ranks? | No. C2 counts differ by 0.16%, but elapsed time per unit of work varies 2.02×. Spline index reuse correlates with time. |
| [`__intel_avx_rep_memcpy`](intel-avx-rep-memcpy.md) | Which copies were redundant? | Before `2294a2e`, Fortran halo argument temporaries accounted for 54.37% of this routine's sampled user cycles. |
| [`halo_pack_3d`](../cupc-ileqm-hybrid.md#z1-4-mib-thread-stack-failure) | Why did Z1 crash with two OpenMP threads per rank? | In the original Intel build, GDB located the fault in the temporary copy. The worker's 6.25 MiB frame exceeded its 4 MiB stack. |
| [Halo interface history](halo-pack-3d-history.md) | Was the slice passed to C upstream? | Upstream `v2026.2` and fork baseline `57da755` did the work in Fortran. `c088de5` introduced the slice argument for unpack-add; `18d5836` added it for pack and unpack-copy. |
| [Halo argument passing](halo-pack-3d-codegen.md) | Is the temporary required by the language, flags or CPU? | `ifx` 2026.2 copied the old slice at generic `-O2` and `-O3 -xHOST`; GNU Fortran 12.4 and 13.3 passed it directly. All tested builds passed the new form directly. |
| [Halo exchange volume](pw-pack-3d-box.md#judgement-on-eliminating-duplicate-data-movement) | Would sending directly to diagonal neighbors save bytes? | No for C2 `8 × 8 × 1`. The two axis sweeps already pack exactly one halo volume; direct exchange triples the box count and changes the order of additions. |
| [Halo pack by axis](pw-halo-pack-axis.md) | Do the short X copies dominate? | No. Y accounts for 78.17% of bytes and 67.48% of packing time, averaging 0.694 s per rank across both directions. |
| [Y halo exchange](pw-halo-y-exchange.md) | Replace explicit packing with `MPI_Type_vector`? | Reject. The PW→RS timer fell 0.188 s, but wall time varied more than the gain and peak RSS rose 14.66 MiB/rank. |
| [`MPI_Alltoallv`](mpi-alltoallv.md) | How much time is inside the collective after synchronizing arrivals? | The synchronized collective averages 7.831 s across C2 ranks. |

## Reading the C2-64 copy profile

[Capture C2-64](#capture-c2-64) predates both fixes. The [caller breakdown](intel-avx-rep-memcpy.md#denominators-and-lbr-methodology)
assigns each sample to one copy site. `ifx` copied the packed destination into
a temporary and back around a useful C++ pack. Both unpack wrappers copied
their inputs. Passing the first element of each packed slab removed these
four copy sites without changing the C++ kernels or MPI transfers.

In the [RES_NEW profile](memcpy-after-halo.md#where-the-remaining-copies-come-from),
`memcpy` accounted for 5.74% of sampled user cycles, down from 11.69%.
[PW box copies](pw-pack-3d-box.md) for halo cells accounted for 3.49% of
user cycles and RS↔PW redistribution for 0.42%. These samples exclude MPI's
own copy routine and inline loads/stores. They measure neither bytes nor wall time.

## Writing a result

The coordinator assigns a single writer to an existing note, or registers a new
`<subsystem>-<function>[-<specialization>].md` here. Workers **update the note
directly** before reporting back. Keep raw profiles, large disassemblies and
experimental builds in scratch. Use relative links to source and other notes.

1. Open with the function, source, current conclusion and its scope.
2. Add one section per experiment. State the question, build, input and method.
   Reference a shared capture below when applicable; describe any differences.
3. Record observations with units, sample denominators, aggregation and a short
   annotated instruction sequence or equivalent evidence. Separate inference
   from observation.
4. For a code change, include the baseline, test variant, repetitions, timing
   spread and numerical checks. Label synthetic replay, fixed work and converged
   runs separately. Give commands or enough detail to reproduce the comparison.
5. Conclude with **accept**, **reject** or **open** and the reason. Preserve
   negative results. Replace superseded plans with the measured decision and
   link the note in the handoff.

## Capture C2-64

The shared instruction profiles cover one fixed 30-step C2 run, **not** a
converged calculation. The 201-atom charged CuPc+ice Hirshfeld CDFT case used
350 Ry, automatic PW slabs and `DISTRIBUTION_LAYOUT 8 8 1`. Input SHA-256:
`d94ca0ed9b9c4f477d806af0c3d13f075eb3385a5af701c545db401c9cf2b4d7`.

* ileqm, two Xeon Gold 6326 nodes, 32 MPI ranks per node, one thread per
  rank, `block:block`, core binding, default Intel MPI collectives. See the
  [build and launch settings](../cupc-ileqm-scaling.md#reproduction-environment-and-launch).
* `fefa3a3` incremental build (`8906662` banner), `libcp2k.so.2026.2.1`
  SHA-256 `a0f2817acfea62eb6feaa945aa393db1d2d5ca8bf814314248c8eebc9b3dcea4`.
  Match the DSO's `PERF_RECORD_MMAP2` path and hash; the executable's build
  ID does not identify this library, which lacks a GNU build ID.
* Ranks 0, 31, 32 and 63 were sampled with `cycles:u` at 997 Hz and LBR call
  graphs. This capture is distinct from the earlier `perf1` sweep. Its files
  are `h-hybrid/perf/perf.C2.r<RANK>.data` relative to the ileqm run root.
  Retain the matching library and source revision for address resolution.

Use `perf record -e cycles:u -F 997 --call-graph lbr -o "$data" -- "$exe" -i case.inp -o cp2k.out`
inside the MPI launcher on sampled ranks only, with a unique `data` per rank.
For each profile:

```sh
sha256sum "$lib" case.inp
perf script -i "$data" --show-mmap-events | grep 'MMAP2.*libcp2k'
perf report -i "$data" --stdio --no-children --show-nr-samples --show-total-period
perf annotate -i "$data" --stdio --percent-type=local-period -s "$symbol"
objdump -d -Mintel --disassemble="$mangled_symbol" "$lib"
```

Sample **counts** and sums of sample **periods** are different quantities.
Percentages within a function are not percentages of application wall time.
These non-precise cycle samples can skid past the instruction responsible for
a delay. A hot instruction alone does not establish a cache miss or a stall.
