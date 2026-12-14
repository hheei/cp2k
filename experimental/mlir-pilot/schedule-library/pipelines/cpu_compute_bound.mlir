// Pipeline 1: CPU Compute-Bound Small Contraction (vdw_energy, weighted_contraction, ...)
// Composes target tile policy + vector_reduction + target post-hoist register tiling.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @target_tile_compute(!transform.any_op {transform.readonly})
  transform.named_sequence @vectorize_contraction_and_reduce(!transform.any_op {transform.readonly})
  transform.named_sequence @target_post_hoist(!transform.any_op {transform.readonly})

  transform.named_sequence @stage1_fuse_and_tile(%root: !transform.any_op {transform.readonly}) {
    transform.include @target_tile_compute failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }

  transform.named_sequence @stage2_vectorize(%root: !transform.any_op {transform.readonly}) {
    transform.include @vectorize_contraction_and_reduce failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }

  transform.named_sequence @stage3_post_hoist(%root: !transform.any_op {transform.readonly}) {
    transform.include @target_post_hoist failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }
}
