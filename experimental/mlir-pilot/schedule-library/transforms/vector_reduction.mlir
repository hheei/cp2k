// Transform Module 5: SIMD Vectorization & 2-Stage Reduction Lowering (Upstream MLIR wrapper)
// Stage A: outerproduct contraction + vertical `innerparallel` 2D channel reduction.
// Stage B: `innerreduction` 1D horizontal reduction -> vector.reduction <add> (SIMD tree!).

module attributes {transform.with_named_sequence} {

  transform.named_sequence @vectorize_contraction_and_reduce(
      %root: !transform.any_op {transform.readonly}
  ) {
    %all_funcs = transform.structured.match ops{["func.func"]} in %root : (!transform.any_op) -> !transform.any_op

    %non_red = transform.structured.match ops{["linalg.generic", "linalg.matmul", "linalg.fill"]} in %root : (!transform.any_op) -> !transform.any_op
    %dotcol  = transform.structured.match attributes{pilot.role = "consumer_dotcol"} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %non_red : !transform.any_op
    transform.structured.vectorize %dotcol : !transform.any_op

    transform.apply_patterns to %all_funcs {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.vector.lower_contraction lowering_strategy = "outerproduct"
      transform.apply_patterns.vector.lower_outerproduct
      transform.apply_patterns.vector.lower_multi_reduction lowering_strategy = "innerparallel"
      transform.apply_patterns.vector.lower_transpose lowering_strategy = "shuffle_16x16"
      transform.apply_patterns.vector.lower_broadcast
      transform.apply_patterns.vector.lower_shape_cast
      transform.apply_patterns.vector.cast_away_vector_leading_one_dim
      transform.apply_patterns.vector.transfer_permutation_patterns
    } : !transform.any_op

    %dotred = transform.structured.match interface{LinalgOp} in %root : (!transform.any_op) -> !transform.any_op
    transform.structured.vectorize %dotred : !transform.any_op
    transform.apply_patterns to %all_funcs {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.vector.lower_multi_reduction lowering_strategy = "innerreduction"
      transform.apply_patterns.vector.lower_broadcast
      transform.apply_patterns.vector.lower_shape_cast
      transform.apply_patterns.vector.cast_away_vector_leading_one_dim
      transform.apply_patterns.vector.transfer_permutation_patterns
    } : !transform.any_op
    transform.apply_cse to %all_funcs : !transform.any_op

    %hoisted = transform.structured.hoist_redundant_vector_transfers %all_funcs : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %hoisted {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.tensor.fold_tensor_subset_ops
      transform.apply_patterns.vector.transfer_permutation_patterns
    } : !transform.any_op
    transform.apply_cse to %hoisted : !transform.any_op
    transform.yield
  }

  transform.named_sequence @vectorize_elementwise(
      %root: !transform.any_op {transform.readonly}
  ) {
    %funcs = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "mem_producer_consumer"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %funcs : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %ops = transform.structured.match interface{LinalgOp} in %f : (!transform.any_op) -> !transform.any_op
      transform.structured.vectorize %ops : !transform.any_op
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.vector.lower_broadcast
        transform.apply_patterns.vector.transfer_permutation_patterns
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
    }
    transform.yield
  }
}
