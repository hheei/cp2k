// Target: x86-64 AVX-512 (512-bit = 8x f64, 32 ZMM registers — e.g. Zen 5, Ice Lake)
module attributes {transform.with_named_sequence} {
  transform.named_sequence @schedule_small_contraction_peeled(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @fuse_pair_q1_loops(!transform.any_op {transform.readonly})
  transform.named_sequence @fuse_1d_producer_consumer(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @tile_and_mask_vectorize_1d(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @tile_and_mask_vectorize_2d(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @vectorize_plane_col(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})
  transform.named_sequence @vectorize_masked_reduction(!transform.any_op {transform.readonly}, !transform.param<i64> {transform.readonly})

  transform.named_sequence @target_tile_compute(%root: !transform.any_op {transform.readonly}) {
    %ts = transform.param.constant 8 : i64 -> !transform.param<i64>
    transform.include @schedule_small_contraction_peeled failures(propagate) (%root, %ts)
        : (!transform.any_op, !transform.param<i64>) -> ()
    transform.yield
  }

  transform.named_sequence @target_post_hoist(%root: !transform.any_op {transform.readonly}) {
    transform.include @fuse_pair_q1_loops failures(propagate) (%root) : (!transform.any_op) -> ()
    transform.yield
  }

  transform.named_sequence @target_tile_memory(%root: !transform.any_op {transform.readonly}) {
    %ts = transform.param.constant 8 : i64 -> !transform.param<i64>
    %funcs = transform.structured.match ops{["func.func"]} attributes{pilot.pattern = "mem_producer_consumer"} in %root : (!transform.any_op) -> !transform.any_op
    transform.foreach %funcs : !transform.any_op {
    ^bb0(%f: !transform.any_op):
      transform.include @fuse_1d_producer_consumer failures(propagate) (%f, %ts)
          : (!transform.any_op, !transform.param<i64>) -> ()
    }
    transform.yield
  }

  transform.named_sequence @target_vectorize_masked(%root: !transform.any_op {transform.readonly}) {
    %vf = transform.param.constant 8 : i64 -> !transform.param<i64>
    transform.include @tile_and_mask_vectorize_1d failures(propagate) (%root, %vf) : (!transform.any_op, !transform.param<i64>) -> ()
    transform.include @tile_and_mask_vectorize_2d failures(propagate) (%root, %vf) : (!transform.any_op, !transform.param<i64>) -> ()
    transform.include @vectorize_plane_col failures(propagate) (%root, %vf) : (!transform.any_op, !transform.param<i64>) -> ()
    transform.include @vectorize_masked_reduction failures(propagate) (%root, %vf) : (!transform.any_op, !transform.param<i64>) -> ()
    transform.yield
  }
}
