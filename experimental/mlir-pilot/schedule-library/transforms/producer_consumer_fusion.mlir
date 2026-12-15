// Transform Module 2: Producer-Consumer Fusion (Upstream MLIR wrapper)
// Supports both:
//   (a) Elementwise producer -> contraction (q2 outer + q1=1 inner fusion)
//   (b) 1D memory-bound elementwise producer -> consumer fusion (vdw_spline, xc_postprocess)

module attributes {transform.with_named_sequence} {

  transform.named_sequence @fuse_producer_into_contraction(
      %func: !transform.any_op {transform.readonly},
      %loop_q2: !transform.op<"scf.for"> {transform.readonly}
  ) {
    %prod = transform.structured.match attributes{pilot.role = "producer"} in %func : (!transform.any_op) -> !transform.any_op
    %fill = transform.structured.match attributes{pilot.role = "fill_acc"} in %func : (!transform.any_op) -> !transform.any_op
    %mm   = transform.structured.match attributes{pilot.role = "contraction"} in %func : (!transform.any_op) -> !transform.any_op

    %mm_q2, %l1   = transform.structured.fuse_into_containing_op %mm into %loop_q2
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fill_q2, %l2 = transform.structured.fuse_into_containing_op %fill into %loop_q2
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %prod_q2, %l3 = transform.structured.fuse_into_containing_op %prod into %loop_q2
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)

    %mm_q1, %loop_q1 = transform.structured.tile_using_for %mm_q2 tile_sizes [0, 0, 1]
        : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %prod_q1, %l4 = transform.structured.fuse_into_containing_op %prod_q2 into %loop_q1
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    transform.yield
  }

  transform.named_sequence @fuse_1d_producer_consumer(
      %func: !transform.any_op {transform.readonly},
      %tile_vec: !transform.param<i64> {transform.readonly}
  ) {
    %prod = transform.structured.match attributes{pilot.role = "mem_producer"} in %func : (!transform.any_op) -> !transform.any_op
    %cons = transform.structured.match attributes{pilot.role = "mem_consumer"} in %func : (!transform.any_op) -> !transform.any_op

    %cons_t, %loop = transform.structured.tile_using_for %cons tile_sizes [%tile_vec]
        : (!transform.any_op, !transform.param<i64>) -> (!transform.any_op, !transform.op<"scf.for">)
    %prod_t, %l1 = transform.structured.fuse_into_containing_op %prod into %loop
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    transform.apply_patterns to %func {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.linalg.tiling_canonicalization
      transform.apply_patterns.tensor.fold_tensor_subset_ops
    } : !transform.any_op
    transform.apply_cse to %func : !transform.any_op
    transform.yield
  }

  // Interleaved fixed-stride AoS producer-consumer fusion (e.g. G-space g_hat[3*i+d], z[2*i]):
  // fuses producer into scalar tile_sizes [1] loop and leaves loop lowering to LLVM
  // InterleavedAccessPass (contiguous loads + permutes instead of slow vector.gather).
  transform.named_sequence @fuse_1d_interleaved_aos(
      %root: !transform.any_op {transform.readonly}
  ) {
    %funcs = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "mem_interleaved"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %funcs : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      %prod = transform.structured.match attributes{pilot.role = "mem_producer"} in %f : (!transform.any_op) -> !transform.any_op
      %cons = transform.structured.match attributes{pilot.role = "mem_consumer"} in %f : (!transform.any_op) -> !transform.any_op
      %cons_t, %loop = transform.structured.tile_using_for %cons tile_sizes [1]
          : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
      %prod_t, %l1 = transform.structured.fuse_into_containing_op %prod into %loop
          : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
      transform.apply_patterns to %f {
        transform.apply_patterns.canonicalization
        transform.apply_patterns.linalg.tiling_canonicalization
        transform.apply_patterns.tensor.fold_tensor_subset_ops
      } : !transform.any_op
      transform.apply_cse to %f : !transform.any_op
    }
    transform.yield
  }
}
