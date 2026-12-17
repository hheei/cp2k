# CuPc+ice CPU hotspots

Each note tracks **one function or template specialization** across experiments.
Start with the measured loop, then follow the evidence for or against a change.
For application timings see [two-node scaling](../cupc-ileqm-scaling.md) and
[hybrid MPI/OpenMP](../cupc-ileqm-hybrid.md).

| Function | Question | Evidence and decision |
| --- | --- | --- |
| [`plane_col_entry<3>`](grid-plane-col-3.md) | Does narrowing unaligned short tails help? | [Misalignment costs cycles](grid-plane-col-3.md#c2-64-64b-cache-line-split-test-causal-replay-and-real-c2-exposure), but 256-bit updates saved only 0.63% of mean C2 collocate time. No demonstrated end-to-end gain; keep the original code. |
| [`plane_int_entry<3>`](grid-plane-int-3.md) | Do packed sums help? Are slow loads coming from DRAM? | Reject packed sums: no consistent speedup. Of 482 latency-selected grid samples, 471 reported L1, L2 or line-fill buffer hits; just one reported local RAM. |
| [`vdw_contract<4>`](vdw-contract-4.md) | Does the 20-channel contraction spill accumulators? | No stack traffic in the hot accumulation loop. |
| [vdW X-FFT chunks](vdw-plane-copies.md) | Which copies does FFTW actually require? | The provider-aware check removed all X-FFT staging in the 20-OT C2 probe. In the separate 30-OT ABBA, mean wall time fell 1.67% and the vdW timer fell 0.185 s. |
| [`vdW_energy_half`](vdw-energy-half.md) | Do all ranks spend the same time contracting reciprocal rays? | The maximum timer exceeds the mean by about 41%. |
| [`__intel_avx_rep_memcpy`](intel-avx-rep-memcpy.md) | Which copies are redundant? | Halo temporaries account for 54.4% of `memcpy` self period (6.36% of four ranks' sampled user cycles). Removing them [cut fixed-work C2 wall time by 6.24%](intel-avx-rep-memcpy.md#c2-64-ab-eliminate-fortran-halo-buffer-slice-temporaries) in a separate ABBA test. |
| [`halo_pack_3d`](../cupc-ileqm-hybrid.md#z1-4-mib-thread-stack-failure) | Why did Z1 crash with two OpenMP threads per rank? | In the original Intel build, GDB located the fault in the temporary copy. The worker's 6.25 MiB frame exceeded its 4 MiB stack. |
| [Halo interface history](halo-pack-3d-history.md) | Was the slice passed to C upstream? | Upstream `v2026.2` and fork baseline `57da755` did the work in Fortran. `c088de5` introduced the slice argument for unpack-add; `18d5836` added it for pack and unpack-copy. |
| [Halo argument passing](halo-pack-3d-codegen.md) | Is the temporary required by the language, flags or CPU? | `ifx` 2026.2 copied the old slice at generic `-O2` and `-O3 -xHOST`; GNU Fortran 12.4 and 13.3 passed it directly. All tested builds passed the new form directly. |
| [Halo exchange volume](pw-pack-3d-box.md#judgement-on-eliminating-duplicate-data-movement) | Would sending directly to diagonal neighbors save bytes? | No for C2 `8 × 8 × 1`. The two axis sweeps already pack exactly one halo volume; direct exchange triples the box count and changes the order of additions. |
| [Halo pack by axis](pw-halo-pack-axis.md) | Do the short X copies dominate? | No. Y accounts for 78.17% of bytes and 67.48% of packing time, averaging 0.694 s per rank across both directions. |
| [`MPI_Alltoallv`](mpi-alltoallv.md) | How much time is inside the collective after synchronizing arrivals? | The synchronized collective averages 7.831 s across C2 ranks. |

The communication and load-balance notes also use earlier, separate runs
identified by name. The [OT spectral-bound investigation](../cupc-fft-ownership.md#separating-ot-drift-from-the-vdw-change)
documents the numerical contract used for subsequent comparisons.

## Reading the C2-64 copy profile

Start with the [post-fix breakdown](memcpy-after-halo.md#where-the-remaining-copies-come-from)
for the build after `2294a2e`, before the vdW alignment change. The three
wrapper copy sites disappeared; `memcpy` accounted for 5.74% of the four ranks' sampled
user cycles. Halo packing and restoration alone account for 3.49%, compared
with 0.42% for redistribution between RS and PW. The largest remaining
source is the exchange of boundary cells with neighbors.

The [mutually exclusive LBR attribution](intel-avx-rep-memcpy.md#denominators-and-lbr-methodology)
counts each sample once, at the caller that actually performed the copy. The
same halo operation can include both a useful pack and redundant staging.
Before the fix, one pack went through these three steps:

1. `ifx` copied the old contents of the packed destination into a temporary.
2. The C++ kernel packed rows from the original grid into that temporary.
3. `ifx` copied the temporary back to the packed destination.

Passing the first element of the packed slab lets step 2 write to the final
buffer. Both unpack wrappers also lose one temporary input copy each.
The C++ kernels and MPI transfer remain in place.

| Pre-fix copy origin | Share of `__intel_avx_rep_memcpy` self cycles | Share of sampled user cycles |
| --- | ---: | ---: |
| Fortran argument temporaries in the three halo wrappers | 54.37% | 6.36% |
| [PW box copies](pw-pack-3d-box.md) for neighboring halo cells | 26.87% | 3.14% |
| [PW box copies](pw-pack-3d-box.md) for RS↔PW redistribution | 3.16% | 0.37% |
| [vdW planes](vdw-plane-copies.md) packed for the current exchange layout | 8.95% | 1.05% |
| [vdW X-FFT chunks](vdw-plane-copies.md) staged for the modulo-64 alignment check | 4.14% | 0.48% |
| vdW integer metadata (one sample) | <0.01% | <0.01% |
| Other callers, including direct box copies, OT and runtime code | 2.50% | 0.29% |

The denominators are 65,927,013,664 and 563,912,025,814 sampled cycles,
respectively. These are neither byte counts nor a breakdown of all memory
traffic: inline loads/stores and MPI's own copy routine are outside this
symbol. The [post-fix timing](intel-avx-rep-memcpy.md#formal-production-implementation-and-verification)
is a separate experiment.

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
   negative results; explicitly correct superseded interpretations. Give at most
   one next test. In the handoff, link the note and summarize the new finding.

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
