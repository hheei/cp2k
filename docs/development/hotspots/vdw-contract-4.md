# Half-Z vdW contraction: `vdw_contract<4>`

**Reject shrinking the tile to avoid spills.** The 20-channel
specialization of [`vdw_contract<4>`](../../../src/qs_dispersion_nonloc_kernels.hpp#L1080-L1089)
([`contract_tile<4>`](../../../src/qs_dispersion_nonloc_kernels.hpp#L78-L113),
called from [`qs_dispersion_nonloc_ops.cpp`](../../../src/qs_dispersion_nonloc_ops.cpp#L575-L578))
has zero stack memory operands in the hot `q1` accumulation loop. This finding
applies to the measured `fefa3a3` AVX-512 EVEX binary (`libcp2k.so.2026.2.1`
SHA-256 `a0f2817acfea62eb6feaa945aa393db1d2d5ca8bf814314248c8eebc9b3dcea4`), not
to every compiler or channel count.

## C2-64: check for spills in the accumulation loop

In [capture C2-64](README.md#capture-c2-64), all four sampled ranks recorded
`45K` `cycles:u` samples (`Total Lost Samples: 0`) under `-F 997`:

| Rank | Rank `cycles:u` total | Function samples (hits) | Rank `cycles:u` share (`Overhead`) | Call-chain share (`qs_ks_build_kohn_sham_matrix_`) |
| --- | ---: | ---: | ---: | ---: |
| Rank 0 | 142,378,627,334 | 816 | 1.84% | 1.78% |
| Rank 31 | 142,209,937,483 | 406 | 0.92% | 0.89% |
| Rank 32 | 139,447,828,319 | 473 | 1.02% | 0.99% |
| Rank 63 | 139,875,632,678 | 1,057 | 2.41% | 2.34% |

Pooled across the four sampled ranks, `vdw_contract<4>` recorded 2,752 hits;
its unweighted mean share of rank `cycles:u` was 1.55% (range 0.92%–2.41%).
The call chain enters through `qs_dispersion_nonloc_mp_vdw_energy_half_` and
`cp2k_hpc_vdw_energy_half`.

Because `cycles:u` at `-F 997` (`freq = 1`) adjusts `sample_period` per event,
three denominators must stay separate:

* **Sample counts (hits)** (`816`, `406`, `473`, `1,057`) count discrete PMU
  samples landing in `vdw_contract<4>`.
* **Function `Overhead`** (`1.84%`, `0.92%`, `1.02%`, `2.41%`) divides the
  function's cycle-period sum by that rank's total `cycles:u` event count, not
  by `45K` hits.
* **Instruction `local-period` percentages** (`perf annotate --percent-type=local-period`,
  available locally for ranks 0 and 32 only; `--show-total-period` was not
  exported) divide each instruction's cycle-period sum by **that function's
  total local cycle-period sum**, not by the hit count (`816` or `473`) shown
  in the annotate banner. On rank 32, single-step non-zero entries span
  `0.20%`, `0.21%`, and `0.22%` (rather than uniform `1/473 ≈ 0.2114%` steps),
  reflecting variable cycle periods across hits.

Symbol `_ZN4cp2k3vdw12vdw_contractILi4EEEdmPKdS3_S3_Pdddddd` spans
`0x5d17500..0x5d18ac0` (size `0x15c0`). Grouping instruction `local-period`
shares on ranks 0 and 32 (each column sums to `99.94%` due to two-decimal
per-instruction rounding):

| Region | Address range | Rank 0 (`local-period`) | Rank 32 (`local-period`) | Stack (`rsp`/`rbp`) & registers |
| --- | --- | ---: | ---: | --- |
| Prologue + accumulator zeroing | `0x5d17500..0x5d175cf` | 0.86% | 0.64% | `push rbp`, `sub rsp,0x580` frame setup; `cmp rdi,0x14; jne 5d17d80`; zeroes 20 `ymm` accumulators. |
| **Hot `q1` loop** (`row` build + FMAs + branch) | **`0x5d175d0..0x5d17725`** | **88.97%** | **82.80%** | **0 `[rsp]`/`[rbp]` memory operands** (0% spills/reloads); `row[0..19]` in `ymm24..ymm28`, `u[0..3][0..19]` in 20 EVEX `ymm` registers. |
| — `k`/`d2` `row[0..19]` interpolation | `0x5d175d0..0x5d17682` | 77.09% | 59.52% | Streaming `[rdx]` / `[rsi]` loads + `vmulpd`/`vfmadd231pd`/`vaddpd`. |
| — `u[0..3][0..19]` broadcasts + FMAs | `0x5d17688..0x5d17715` | 10.90% | 21.79% | Four `vbroadcastsd` (`[rcx+0..0x1e0]`) + 20 `vfmadd231pd`. |
| — Loop pointer increments + back edge | `0x5d1771b..0x5d17725` | 0.98% | 1.49% | `add rcx,0x8`, `add rax,0xa0`, `jne 5d175d0`. |
| Output scaled store | `0x5d1772b..0x5d1783b` | 0.36% | 1.71% | Zero stack operands (`vmovupd` to `[r8+...]`). |
| Post-loop `products` reduction + epilogue | `0x5d1783c..0x5d17d49` | 9.75% | 14.79% | One post-loop `[rsp+0x40]` spill/reload (`0x5d17914`, `0x5d17a9f`, both `0.00%` / 0 hits) + `lea rsp,[rbp-0x28]`. |
| Early return (`nqs == 0`) & `nqs != 20` fallback | `0x5d17d60..0x5d18ac0` | 0.00% | 0.00% | Untaken stack-scratch path (`[rsp+0x100..0x520]`, `__intel_avx_rep_memset`). |

```asm
; Intel syntax, selected hot-loop instructions; percentages are local periods on ranks 0 / 32
5d175d0: lea          rdx,[r12+rax*1+0x1900]              ; 0.98% / 4.01%
5d175d8: vmulpd       ymm24,ymm13,YMMWORD PTR [rdx]       ; 0.00% / 0.00%
5d175de: vfmadd231pd  ymm24,ymm21,YMMWORD PTR [rdx-0xc80] ; 4.66% / 2.08%
5d175fa: vaddpd       ymm24,ymm24,ymm25                   ; 4.91% / 1.70%
5d17600: vmulpd       ymm25,ymm13,YMMWORD PTR [rdx+0x20]  ; 2.06% / 5.09%
5d1762a: vaddpd       ymm25,ymm25,ymm26                   ; 4.41% / 0.84%
5d17630: vmulpd       ymm26,ymm22,YMMWORD PTR [rsi+0x40]  ; 1.23% / 4.86%
5d17688: vbroadcastsd ymm29,QWORD PTR [rcx]               ; 2.20% / 5.92%
5d176a0: vfmadd231pd  ymm16,ymm29,ymm27                   ; 0.86% / 2.10%
5d176ac: vbroadcastsd ymm29,QWORD PTR [rcx+0xa0]          ; 2.09% / 3.39%
5d1771b: add          rcx,0x8                             ; 0.12% / 0.85%
5d1771f: add          rax,0xa0                            ; 0.86% / 0.64%
5d17725: jne          5d175d0                             ; 0.00% / 0.00%
```

To reproduce the hot-loop spill check directly on `libcp2k.so.2026.2.1`
(`"$lib"`):

```sh
objdump -d -Mintel --disassemble=_ZN4cp2k3vdw12vdw_contractILi4EEEdmPKdS3_S3_Pdddddd "$lib" \
  | awk '/^[[:space:]]*5d175d0:/,/^[[:space:]]*5d17725:/ {
           if ($1 == "5d175d0:") first = 1
           if ($1 == "5d17725:") last = 1
           if (/\[r[sb]p/) { print; hits++ }
         }
         END {
           if (!first || !last) exit 1
           print "Stack operands:", hits + 0
         }'
```

On the measured binary this prints `Stack operands: 0`. The instruction
`sub rsp,0x580` reserves the frame **before** the `nqs` check, but the
`[rsp+0x100..0x520]` scratch traffic is in the untaken `nqs != 20` branch
(`0x5d17d80..0x5d18ac0`). The lone
`[rsp+0x40]` spill/reload sits after the loop in the scalar reduction (`0.00%`
hits). Those instructions do not justify changing the 20-channel tile.

*Observation vs inference:* Zero stack operands in the hot `q1` loop and the
`77.09%` / `59.52%` `local-period` share on `0x5d175d0..0x5d17682` are directly
observed in disassembly and `cycles:u` annotations; whether that concentration
reflects L1/L2 bandwidth, cache misses, or non-precise PMU skid is inferred and
not established by `cycles:u` alone.

**Next test (only if pursuing `vdw_contract<4>` further):** sample hardware
cache-miss events on the streaming `k`/`d2` `row` build (`0x5d175d0..0x5d17682`).
