# Grid data movement: `__intel_avx_rep_memcpy`

**Open — identify redundant copies at the caller before changing a copy kernel.**
This is a runtime symbol. Its self time includes calls from multiple subsystems.

## Two-node `perf1`: attribute copy samples

The [C2 and Z1 call graphs](../cupc-ileqm-scaling.md#representative-rank-hardware-counters-and-lbr-callgraphs)
used `fefa3a3`, 64 ranks, one thread per rank, fixed 30 and 10 OT steps
respectively. `perf record -e cycles:u -F 997 --call-graph lbr` on ranks
0, 31, 32 and 63 attributed **11.25–12.03%** of C2 and **13.94–14.93%** of
Z1 sampled user cycles per rank to this symbol (self, not inclusive).

The `transfer_rs2pw_distributed` and `transfer_pw2rs_distributed` call chains
include `halo_pack_3d`, `halo_unpack_copy_3d`, `halo_unpack_add_3d`,
`pack_3d_box_dp` and `unpack_3d_box_dp`. The overall symbol percentage does
not measure the share of any one caller. The original `perf1` raw data was
removed after export; use the saved flat and call-graph reports for this run.

For a new capture, compare `perf report --stdio --no-children` with
`perf report --stdio --children -g caller` on the same profile. The next
test is to count calls and bytes by caller and grid level, separating
overwrite from additive halo updates. A copy that feeds an accumulation
cannot simply be dropped.
