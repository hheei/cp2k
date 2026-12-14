// Transform Module 4: Small Contraction Composite Pattern (Upstream MLIR Transform Library)
// Orchestrates multi_consumer_fusion + producer_consumer_fusion (+ optional peeling)
// across ALL functions in ANY payload tagged `pilot.pattern = "contraction_2cons"` or `"contraction_1cons"`.

module attributes {transform.with_named_sequence} {
  transform.named_sequence @fuse_two_consumers_q2(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly}) -> !transform.op<"scf.for">
  transform.named_sequence @fuse_single_consumer_q2(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly}) -> !transform.op<"scf.for">
  transform.named_sequence @fuse_producer_into_contraction(!transform.any_op {transform.readonly}, !transform.op<"scf.for"> {transform.readonly})
  transform.named_sequence @peel_and_unroll_q2(!transform.any_op {transform.consumed})

  // Variant A: Uniform tiling (no peeling — e.g., AVX2 tile4 / ARM SVE tile4)
  transform.named_sequence @schedule_small_contraction_uniform(
      %root: !transform.any_op {transform.readonly},
      %tile_q2: !transform.param<i64> {transform.readonly}
  ) {
    %f2 = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "contraction_2cons"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %f2 : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %loop_q2 = transform.include @fuse_two_consumers_q2 failures(propagate) (%f, %tile_q2)
          : (!transform.any_op, !transform.param<i64>) -> !transform.op<"scf.for">
      transform.include @fuse_producer_into_contraction failures(propagate) (%f, %loop_q2)
          : (!transform.any_op, !transform.op<"scf.for">) -> ()
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
    }

    %f1 = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "contraction_1cons"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %f1 : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %loop_q2 = transform.include @fuse_single_consumer_q2 failures(propagate) (%f, %tile_q2)
          : (!transform.any_op, !transform.param<i64>) -> !transform.op<"scf.for">
      transform.include @fuse_producer_into_contraction failures(propagate) (%f, %loop_q2)
          : (!transform.any_op, !transform.op<"scf.for">) -> ()
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
    }
    transform.yield
  }

  // Variant B: Peeled + unrolled tiling (AVX-512 tile8 -> 0..16 + 16..20 tail)
  transform.named_sequence @schedule_small_contraction_peeled(
      %root: !transform.any_op {transform.readonly},
      %tile_q2: !transform.param<i64> {transform.readonly}
  ) {
    %f2 = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "contraction_2cons"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %f2 : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %loop_q2 = transform.include @fuse_two_consumers_q2 failures(propagate) (%f, %tile_q2)
          : (!transform.any_op, !transform.param<i64>) -> !transform.op<"scf.for">
      transform.include @fuse_producer_into_contraction failures(propagate) (%f, %loop_q2)
          : (!transform.any_op, !transform.op<"scf.for">) -> ()
      transform.include @peel_and_unroll_q2 failures(propagate) (%f)
          : (!transform.any_op) -> ()
    }

    %f1 = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "contraction_1cons"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %f1 : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %loop_q2 = transform.include @fuse_single_consumer_q2 failures(propagate) (%f, %tile_q2)
          : (!transform.any_op, !transform.param<i64>) -> !transform.op<"scf.for">
      transform.include @fuse_producer_into_contraction failures(propagate) (%f, %loop_q2)
          : (!transform.any_op, !transform.op<"scf.for">) -> ()
      transform.include @peel_and_unroll_q2 failures(propagate) (%f)
          : (!transform.any_op) -> ()
    }
    transform.yield
  }
}
