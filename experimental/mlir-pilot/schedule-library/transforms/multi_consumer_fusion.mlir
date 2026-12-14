// Transform Module 1: Multi-Consumer Sibling Loop Fusion (Upstream MLIR wrapper)
// Encapsulates tiling a reduction consumer (E = sum(U * T)) + elementwise consumer
// (Y = alpha * U) along the shared output axis q2, then fusing them into one loop.

module attributes {transform.with_named_sequence} {

  // Two-consumer variant: fuses scale consumer + dot-product reduction consumer
  transform.named_sequence @fuse_two_consumers_q2(
      %func: !transform.any_op {transform.readonly},
      %tile_q2: !transform.param<i64> {transform.readonly}
  ) -> !transform.op<"scf.for"> {
    %fp = transform.structured.match attributes{pilot.role = "fill_col"} in %func : (!transform.any_op) -> !transform.any_op
    %sc = transform.structured.match attributes{pilot.role = "consumer_scale"} in %func : (!transform.any_op) -> !transform.any_op
    %dm = transform.structured.match attributes{pilot.role = "consumer_dotmul"} in %func : (!transform.any_op) -> !transform.any_op
    %dc = transform.structured.match attributes{pilot.role = "consumer_dotcol"} in %func : (!transform.any_op) -> !transform.any_op
    %dr = transform.structured.match attributes{pilot.role = "consumer_dotred"} in %func : (!transform.any_op) -> !transform.any_op

    %dr_t, %loop_dr = transform.structured.tile_using_for %dr tile_sizes [%tile_q2]
        : (!transform.any_op, !transform.param<i64>) -> (!transform.any_op, !transform.op<"scf.for">)
    %dc_t, %l1 = transform.structured.fuse_into_containing_op %dc into %loop_dr
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fp_t, %l2 = transform.structured.fuse_into_containing_op %fp into %loop_dr
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %dm_t, %l3 = transform.structured.fuse_into_containing_op %dm into %loop_dr
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)

    %sc_t, %loop_sc = transform.structured.tile_using_for %sc tile_sizes [0, %tile_q2]
        : (!transform.any_op, !transform.param<i64>) -> (!transform.any_op, !transform.op<"scf.for">)
    transform.apply_cse to %func : !transform.any_op
    %loop_q2 = transform.loop.fuse_sibling %loop_sc into %loop_dr
        : (!transform.op<"scf.for">, !transform.op<"scf.for">) -> !transform.op<"scf.for">
    transform.apply_cse to %func : !transform.any_op
    transform.yield %loop_q2 : !transform.op<"scf.for">
  }

  // Single-consumer variant (energy-only): tiles & fuses dot-product reduction consumer
  transform.named_sequence @fuse_single_consumer_q2(
      %func: !transform.any_op {transform.readonly},
      %tile_q2: !transform.param<i64> {transform.readonly}
  ) -> !transform.op<"scf.for"> {
    %fp = transform.structured.match attributes{pilot.role = "fill_col"} in %func : (!transform.any_op) -> !transform.any_op
    %dm = transform.structured.match attributes{pilot.role = "consumer_dotmul"} in %func : (!transform.any_op) -> !transform.any_op
    %dc = transform.structured.match attributes{pilot.role = "consumer_dotcol"} in %func : (!transform.any_op) -> !transform.any_op
    %dr = transform.structured.match attributes{pilot.role = "consumer_dotred"} in %func : (!transform.any_op) -> !transform.any_op

    %dr_t, %loop_q2 = transform.structured.tile_using_for %dr tile_sizes [%tile_q2]
        : (!transform.any_op, !transform.param<i64>) -> (!transform.any_op, !transform.op<"scf.for">)
    %dc_t, %l1 = transform.structured.fuse_into_containing_op %dc into %loop_q2
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %fp_t, %l2 = transform.structured.fuse_into_containing_op %fp into %loop_q2
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    %dm_t, %l3 = transform.structured.fuse_into_containing_op %dm into %loop_q2
        : (!transform.any_op, !transform.op<"scf.for">) -> (!transform.any_op, !transform.any_op)
    transform.yield %loop_q2 : !transform.op<"scf.for">
  }
}
