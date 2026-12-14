// Transform Module 3: Register Tiling, Peeling, & Sibling q1-Loop Fusion (Upstream MLIR wrapper)
// Uses transform.alternatives scoped to func.func so BOTH non-divisible sizes (e.g. nqs=20 ->
// peel 0..16 + 16..20 tail) AND exact multiples of tile_q2 (e.g. nqs=16 -> skip peel, unroll by 2)
// are handled automatically by the exact same reusable transform!

module attributes {transform.with_named_sequence} {

  transform.named_sequence @peel_and_unroll_q2(
      %func: !transform.any_op {transform.consumed}
  ) {
    transform.alternatives %func : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      // Branch 1: non-divisible (e.g. 20 % 8 != 0) -> peel tail + unroll main loop by 2
      %loops = transform.structured.match ops{["scf.for"]} in %f : (!transform.any_op) -> !transform.op<"scf.for">
      %inner, %outer = transform.split_handle %loops {overflow_result = 1}
          : (!transform.op<"scf.for">) -> (!transform.op<"scf.for">, !transform.op<"scf.for">)
      %main, %rem = transform.loop.peel %outer {fail_if_already_divisible = true}
          : (!transform.op<"scf.for">) -> (!transform.op<"scf.for">, !transform.op<"scf.for">)
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.loop.unroll %main { factor = 2 } : !transform.op<"scf.for">
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
      transform.yield
    }, {
    ^bb0(%f: !transform.any_op):
      // Branch 2: already divisible by tile_q2 (e.g. 16 % 8 == 0) -> unroll outer loop by 2 directly
      %loops = transform.structured.match ops{["scf.for"]} in %f : (!transform.any_op) -> !transform.op<"scf.for">
      %inner, %outer = transform.split_handle %loops {overflow_result = 1}
          : (!transform.op<"scf.for">) -> (!transform.op<"scf.for">, !transform.op<"scf.for">)
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.loop.unroll %outer { factor = 2 } : !transform.op<"scf.for">
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
      transform.yield
    }
    transform.yield
  }

  // Fuse first two sibling q1 loops (q2=0..7 and q2=8..15) per contraction function (handles
  // 3-loop peeled shapes like 20x20, 3-loop 24x20, and 2-loop divisible shapes like 16x16 cleanly).
  transform.named_sequence @fuse_pair_q1_loops(
      %root: !transform.any_op {transform.readonly}
  ) {
    %f2 = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "contraction_2cons"} in %root : (!transform.any_op) -> !transform.any_op
    %f1 = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "contraction_1cons"} in %root : (!transform.any_op) -> !transform.any_op
    %funcs = transform.merge_handles %f2, %f1 : !transform.any_op
    transform.foreach %funcs : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      transform.alternatives %f : !transform.any_op {
      ^bb0(%cand: !transform.any_op):
        %loops = transform.structured.match ops{["scf.for"]} in %cand : (!transform.any_op) -> !transform.op<"scf.for">
        %l0, %l1, %l2 = transform.split_handle %loops
            : (!transform.op<"scf.for">) -> (!transform.op<"scf.for">, !transform.op<"scf.for">, !transform.op<"scf.for">)
        %fused = transform.loop.fuse_sibling %l1 into %l0
            : (!transform.op<"scf.for">, !transform.op<"scf.for">) -> !transform.op<"scf.for">
        transform.apply_patterns to %cand { transform.apply_patterns.canonicalization } : !transform.any_op
        transform.apply_cse to %cand : !transform.any_op
        transform.yield
      }, {
      ^bb0(%cand: !transform.any_op):
        %loops = transform.structured.match ops{["scf.for"]} in %cand : (!transform.any_op) -> !transform.op<"scf.for">
        %l0, %l1 = transform.split_handle %loops
            : (!transform.op<"scf.for">) -> (!transform.op<"scf.for">, !transform.op<"scf.for">)
        %fused = transform.loop.fuse_sibling %l1 into %l0
            : (!transform.op<"scf.for">, !transform.op<"scf.for">) -> !transform.op<"scf.for">
        transform.apply_patterns to %cand { transform.apply_patterns.canonicalization } : !transform.any_op
        transform.apply_cse to %cand : !transform.any_op
        transform.yield
      }, {
      ^bb0(%cand: !transform.any_op):
        // Fallback for driver/helper functions without 2+ sibling q1 loops
        transform.yield
      }
    }
    transform.yield
  }
}
