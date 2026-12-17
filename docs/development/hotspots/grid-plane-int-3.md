# Grid integration: `plane_int_entry<3>`

**Open — horizontal reduction costs nearly as much as the main X loop.**
The [integrate specialization](../../../src/grid/cpu/grid_cpu_factorized_kernels.hpp#L519-L620)
uses 16 independent `vec8_hsum` reductions. It is reached through
`grid_integrate_task_list` and `grid_cpu_factorized_plane_int`.

## C2-64: test the main-loop hypothesis

[Capture C2-64](README.md#capture-c2-64) recorded 5,186 samples in this
function. Its pooled period sum was 15,501,599,781 out of 563,912,025,814
user cycles on the four sampled ranks (2.75%). Offsets are relative to
`0x5c8d080`; percentages below use the function's pooled period sum.

| Region | Offset | Share |
| --- | --- | ---: |
| Main X loop, including setup and exit | `+0x600..+0x7ff` | 32.82% |
| Horizontal sums | `+0x0c0..+0x24a` | 25.22% |
| `cxy_out` accumulation | `+0x24e..+0x367` | 6.69% |
| Masked tail, fewer than 8 elements | `+0x801..+0x915` | 16.77% |
| 8-element tail | `+0x4d7..+0x5f3` | 11.61% |
| Per-row initialization | `+0x36d..+0x4d2` | 6.51% |
| Entry and exit | | 0.39% |

The main loop **body alone** (`+0x670..+0x7be`) represents 30.24%, included
in the first row. The hottest load and extract are in different regions:

```asm
; Intel syntax, offsets from plane_int_entry<3>
+0x67d  vmovupd       zmm2, [rdx+r13]       ; 4.71%, main loop
+0x0f8  vextractf64x4 ymm0, zmm16, 0x1      ; 4.34%, horizontal sum
```

The samples do not establish memory latency as the cause. Test packing
independent sums while preserving the [original reduction tree](../../../src/grid/cpu/grid_cpu_factorized_kernels.hpp#L74-L99):
first pair lanes four apart, then two apart, then adjacent. Directly using
the existing `vec8_hsum4` would change the addition order.
