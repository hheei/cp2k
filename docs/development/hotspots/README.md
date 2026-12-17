# CuPc+ice CPU hotspots

Each note tracks **one function or template specialization** across experiments.
Start with the measured loop, then follow the evidence for or against a change.
For application timings see [two-node scaling](../cupc-ileqm-scaling.md) and
[hybrid MPI/OpenMP](../cupc-ileqm-hybrid.md).

| Function | Question | Evidence and decision |
| --- | --- | --- |
| [`plane_col_entry<3>`](grid-plane-col-3.md) | Do overlapping rows or load/store ordering explain the four hot updates? | No overlap in 1,758,098,226 C2 sections. `__restrict__` left the schedule unchanged. Explicit load hoisting plus guards increased mean collocate time by 1.31%. |
| [`plane_int_entry<3>`](grid-plane-int-3.md) | Do packed sums help? Where do cache misses concentrate? | Reject packed sums: 211/211 bitwise matches but no consistent speedup. [PEBS and direct counts](grid-plane-int-3.md#beyond-l2-load-misses-pebs-l1l2l3_miss-vs-direct-counts-c2-64) show ~1.7× as many L2 misses per vector load in both tails as in the main loop. The main loop accounts for about half the misses. |
| [`vdw_contract<4>`](vdw-contract-4.md) | Does the 20-channel contraction spill accumulators? | No stack traffic in the hot accumulation loop. |
| [`vdW_energy_half`](vdw-energy-half.md) | Do all ranks spend the same time contracting reciprocal rays? | The maximum timer exceeds the mean by about 41%. |
| [`__intel_avx_rep_memcpy`](intel-avx-rep-memcpy.md) | Which CP2K callers account for copy samples? | The RS/PW transfer call chains contain halo and box copies. |
| [`MPI_Alltoallv`](mpi-alltoallv.md) | How much time is inside the collective after synchronizing arrivals? | The synchronized collective averages 7.831 s across C2 ranks. |

The last three notes use **earlier, separate runs**, not the instruction
capture below. The [OT spectral-bound investigation](../cupc-fft-ownership.md#separating-ot-drift-from-the-vdw-change)
documents the numerical contract used for subsequent comparisons.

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
