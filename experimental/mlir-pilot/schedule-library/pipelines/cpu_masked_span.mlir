// Pipeline 4: CPU Masked Dynamic-Span & Factorized Triangular Contractions
// (grid_move_center, grid_collocate, grid_integrate, and future dynamic-span kernels).
// Composes target vector width policy with masked_vectorization.mlir.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @target_vectorize_masked(!transform.any_op {transform.readonly})

  transform.named_sequence @stage1_fuse_and_tile(%root: !transform.any_op {transform.readonly}) {
    transform.yield
  }

  transform.named_sequence @stage2_vectorize(%root: !transform.any_op {transform.readonly}) {
    transform.include @target_vectorize_masked failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }

  transform.named_sequence @stage3_post_hoist(%root: !transform.any_op {transform.readonly}) {
    transform.yield
  }
}
