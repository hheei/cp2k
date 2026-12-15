// Pipeline 2: CPU Memory-Bound Elementwise Producer-Consumer (vdw_spline, xc_postprocess, ...)
// Composes target 1D vector tiling/fusion + elementwise vectorization.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @target_tile_memory(!transform.any_op {transform.readonly})
  transform.named_sequence @fuse_1d_interleaved_aos(!transform.any_op {transform.readonly})
  transform.named_sequence @vectorize_elementwise(!transform.any_op {transform.readonly})

  transform.named_sequence @stage1_fuse_and_tile(%root: !transform.any_op {transform.readonly}) {
    transform.include @target_tile_memory failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.include @fuse_1d_interleaved_aos failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }

  transform.named_sequence @stage2_vectorize(%root: !transform.any_op {transform.readonly}) {
    transform.include @vectorize_elementwise failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }

  transform.named_sequence @stage3_post_hoist(%root: !transform.any_op {transform.readonly}) {
    transform.yield
  }
}
