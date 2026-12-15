"""Structured MLIR Transform Dialect schedules and target/pass specs via official MLIR Python bindings.

Consolidates all multi-target Transform schedules, target configs, and bufferization/lowering
PassManager pipelines using ONLY upstream `mlir.dialects.transform` APIs (zero custom C++ passes).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import mlir.ir as ir
from mlir.dialects import transform
from mlir.dialects.transform import loop as tloop, structured, tensor as ttensor, vector as tvec


@dataclass(frozen=True)
class TargetSpec:
    name: str
    kind: str  # "cpu" | "gpu"
    vf: int
    peel_contraction: bool
    enable_arm_sve: bool
    triple: str
    default_mcpu: str
    mattr: str
    extra_llc_flags: Tuple[str, ...]
    asm_ext: str
    verify_regex: str

    def opt_flags(self, mcpu: Optional[str] = None) -> Tuple[str, ...]:
        cpu = self.default_mcpu if mcpu is None else mcpu
        flags = ["-O3", f"-mtriple={self.triple}"]
        if cpu:
            flags.append(f"-mcpu={cpu}")
        if self.mattr:
            flags.append(f"-mattr={self.mattr}")
        return tuple(flags)

    def llc_flags(self, mcpu: Optional[str] = None, *, obj: bool = False) -> Tuple[str, ...]:
        flags = list(self.opt_flags(mcpu)) + ["-fp-contract=fast"]
        if self.kind == "cpu":
            flags.append("-relocation-model=pic")
        flags.extend(self.extra_llc_flags)
        if obj:
            flags.append("-filetype=obj")
        return tuple(flags)


TARGETS: Dict[str, TargetSpec] = {
    "x86_avx512": TargetSpec("x86_avx512", "cpu", 8, True, False, "x86_64-unknown-linux-gnu", "znver5", "", (), "s", r"vfmadd.*zmm|vmulpd.*zmm|vaddpd.*zmm"),
    "x86_avx2":   TargetSpec("x86_avx2",   "cpu", 4, False, False, "x86_64-unknown-linux-gnu", "znver2", "", (), "s", r"vfmadd.*ymm|vmulpd.*ymm|vaddpd.*ymm"),
    "arm_sve":    TargetSpec("arm_sve",    "cpu", 4, False, True, "aarch64-linux-gnu", "", "+sve", ("-aarch64-sve-vector-bits-min=256",), "s", r"(fmla|fmul|fadd|ld1d).*z[0-9]+\.d"),
    "nvidia_gpu": TargetSpec("nvidia_gpu", "gpu", 0, False, False, "nvptx64-nvidia-cuda", "sm_80", "", (), "ptx", r"\.visible \.entry"),
}

CPU_BUFFER_ELIM_PIPELINE = (
    "builtin.module(inline,canonicalize,cse,empty-tensor-to-alloc-tensor,"
    "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops=false},"
    "canonicalize,cse,drop-equivalent-buffer-results,"
    "func.func(promote-buffers-to-stack{max-rank-of-allocated-memref=3 max-alloc-size-in-bytes=4096}),"
    "buffer-deallocation-pipeline,convert-bufferization-to-memref,mem2reg,"
    "func.func(convert-linalg-to-loops),canonicalize,cse,loop-invariant-code-motion)"
)

GPU_OUTLINE_TO_NVVM_PIPELINE = (
    "builtin.module(canonicalize,cse,empty-tensor-to-alloc-tensor,"
    "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
    "canonicalize,cse,drop-equivalent-buffer-results,func.func(promote-buffers-to-stack),"
    "convert-bufferization-to-memref,canonicalize,cse,mem2reg,"
    "func.func(convert-linalg-to-loops,scf-forall-to-parallel,gpu-map-parallel-loops,convert-parallel-loops-to-gpu),"
    "gpu-kernel-outlining,"
    "gpu.module(strip-debuginfo,expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-gpu-to-nvvm,reconcile-unrealized-casts))"
)


def cpu_llvm_lowering_pipeline(target: TargetSpec) -> str:
    vec = "reassociate-fp-reductions=true" + (" enable-arm-sve=true" if target.enable_arm_sve else "")
    return (
        "builtin.module(func.func(convert-vector-to-scf{full-unroll=true}),"
        f"expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-vector-to-llvm{{{vec}}},"
        "convert-math-to-llvm,finalize-memref-to-llvm,convert-func-to-llvm{use-bare-ptr-memref-call-conv=1},"
        "convert-arith-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)"
    )


# ---------------------------------------------------------------------------
# Upstream Transform Dialect Combinators
# ---------------------------------------------------------------------------
def _any() -> ir.Type: return transform.AnyOpType.get()
def _for_t() -> ir.Type: return transform.OperationType.get("scf.for")


def _match(
    target: ir.Value, *, ops=None, role=None, pattern=None, extra_attrs=None, interface=None, rty=None
) -> ir.Value:
    attrs = {}
    if role:
        attrs["pilot.role"] = ir.StringAttr.get(role)
    if pattern:
        attrs["pilot.pattern"] = ir.StringAttr.get(pattern)
    if extra_attrs:
        attrs.update(extra_attrs)
    return structured.MatchOp(
        _any() if rty is None else rty, target,
        ops=list(ops) if ops else None, interface=interface,
        op_attrs=ir.DictAttr.get(attrs) if attrs else None,
    ).result


def _foreach(handles: ir.Value, fn: Callable[[ir.Value], None]) -> None:
    fe = transform.ForeachOp([], [handles])
    blk = fe.body.blocks.append(_any())
    with ir.InsertionPoint(blk):
        fn(blk.arguments[0])
        transform.YieldOp()


def _alts(scope: ir.Value, branches: Sequence[Callable[[ir.Value], None]]) -> None:
    op = transform.AlternativesOp([], len(branches), scope=scope)
    for reg, fn in zip(op.regions, branches):
        blk = reg.blocks.append(_any())
        with ir.InsertionPoint(blk):
            fn(blk.arguments[0])
            transform.YieldOp()


def _patterns(target: ir.Value, *fns: Callable[[], None], cse: bool = False) -> None:
    ap = transform.ApplyPatternsOp(target)
    with ir.InsertionPoint(ap.patterns):
        for fn in fns:
            fn()
    if cse:
        transform.ApplyCommonSubexpressionEliminationOp(target)


def _cleanup_tiling(target: ir.Value, *, cse: bool = True) -> None:
    _patterns(
        target,
        transform.ApplyCanonicalizationPatternsOp,
        structured.ApplyTilingCanonicalizationPatternsOp,
        ttensor.ApplyFoldTensorSubsetOpsPatternsOp,
        cse=cse,
    )


def _hoist_and_clean(target: ir.Value) -> None:
    h = structured.HoistRedundantVectorTransfersOp(_any(), target).result
    _patterns(
        h,
        transform.ApplyCanonicalizationPatternsOp,
        ttensor.ApplyFoldTensorSubsetOpsPatternsOp,
        tvec.ApplyTransferPermutationPatternsOp,
        cse=True,
    )


def _tile_for(op: ir.Value, sizes: Sequence[int]) -> Tuple[ir.Value, ir.Value]:
    r = structured.TileUsingForOp([_for_t()] * sum(s != 0 for s in sizes), op, sizes=list(sizes)).results
    return r[0], r[1]


def _fuse_into(prod: ir.Value, loop_h: ir.Value) -> Tuple[ir.Value, ir.Value]:
    r = structured.FuseIntoContainingOp(_any(), _any(), prod, loop_h).results
    return r[0], r[1]


def _tile_forall(op: ir.Value, sizes: Sequence[int]) -> Tuple[ir.Value, ir.Value]:
    r = structured.TileUsingForallOp(_any(), _any(), op, tile_sizes=list(sizes)).results
    return r[0], r[1]


# ---------------------------------------------------------------------------
# 1. CPU Compute-Bound Small Contraction
# ---------------------------------------------------------------------------
def _schedule_contraction(f: ir.Value, tile_q2: int, *, two_cons: bool, peel: bool) -> None:
    _, loop_dr = _tile_for(_match(f, role="consumer_dotred"), [tile_q2])
    for r in ("consumer_dotcol", "fill_col", "consumer_dotmul"):
        _fuse_into(_match(f, role=r), loop_dr)

    if two_cons:
        _, loop_sc = _tile_for(_match(f, role="consumer_scale"), [0, tile_q2])
        transform.ApplyCommonSubexpressionEliminationOp(f)
        loop_q2 = tloop.LoopFuseSiblingOp(_for_t(), loop_sc, loop_dr).result
        transform.ApplyCommonSubexpressionEliminationOp(f)
    else:
        loop_q2 = loop_dr

    mm_q2, _ = _fuse_into(_match(f, role="contraction"), loop_q2)
    _fuse_into(_match(f, role="fill_acc"), loop_q2)
    prod_q2, _ = _fuse_into(_match(f, role="producer"), loop_q2)
    _, loop_q1 = _tile_for(mm_q2, [0, 0, 1])
    _fuse_into(prod_q2, loop_q1)

    if not peel:
        _cleanup_tiling(f)
        return

    def _peel_branch(do_peel: bool) -> Callable[[ir.Value], None]:
        def _b(cand: ir.Value) -> None:
            loops = _match(cand, ops=["scf.for"], rty=_for_t())
            _, outer = transform.SplitHandleOp([_for_t(), _for_t()], loops, overflow_result=1).results
            tgt_l = tloop.LoopPeelOp(_for_t(), _for_t(), outer, fail_if_already_divisible=True).results[0] if do_peel else outer
            _cleanup_tiling(cand, cse=False)
            tloop.LoopUnrollOp(tgt_l, factor=2)
            _cleanup_tiling(cand, cse=True)
        return _b

    _alts(f, [_peel_branch(True), _peel_branch(False)])


def _stage1_cpu_compute(root: ir.Value, target: TargetSpec) -> None:
    for pat, two_cons in (("contraction_2cons", True), ("contraction_1cons", False)):
        _foreach(
            _match(root, ops=["func.func"], pattern=pat),
            lambda f, tc=two_cons: _schedule_contraction(f, target.vf, two_cons=tc, peel=target.peel_contraction),
        )


def _stage2_cpu_compute(root: ir.Value) -> None:
    all_funcs = _match(root, ops=["func.func"])
    structured.VectorizeOp(_match(root, ops=["linalg.generic", "linalg.matmul", "linalg.fill"]))
    structured.VectorizeOp(_match(root, role="consumer_dotcol"))
    _patterns(
        all_funcs,
        transform.ApplyCanonicalizationPatternsOp,
        lambda: tvec.ApplyLowerContractionPatternsOp(lowering_strategy=tvec.VectorContractLowering.OuterProduct),
        tvec.ApplyLowerOuterProductPatternsOp,
        lambda: tvec.ApplyLowerMultiReductionPatternsOp(lowering_strategy=tvec.VectorMultiReductionLowering.InnerParallel),
        lambda: tvec.ApplyLowerTransposePatternsOp(lowering_strategy=tvec.VectorTransposeLowering.Shuffle16x16),
        tvec.ApplyLowerBroadcastPatternsOp,
        tvec.ApplyLowerShapeCastPatternsOp,
        tvec.ApplyCastAwayVectorLeadingOneDimPatternsOp,
        tvec.ApplyTransferPermutationPatternsOp,
    )
    structured.VectorizeOp(_match(root, interface=structured.MatchInterfaceEnum.LinalgOp))
    _patterns(
        all_funcs,
        transform.ApplyCanonicalizationPatternsOp,
        lambda: tvec.ApplyLowerMultiReductionPatternsOp(lowering_strategy=tvec.VectorMultiReductionLowering.InnerReduction),
        tvec.ApplyLowerBroadcastPatternsOp,
        tvec.ApplyLowerShapeCastPatternsOp,
        tvec.ApplyCastAwayVectorLeadingOneDimPatternsOp,
        tvec.ApplyTransferPermutationPatternsOp,
        cse=True,
    )
    _hoist_and_clean(all_funcs)


def _stage3_cpu_compute(root: ir.Value, target: TargetSpec) -> None:
    if not target.peel_contraction:
        return
    funcs = transform.MergeHandlesOp([
        _match(root, ops=["func.func"], pattern="contraction_2cons"),
        _match(root, ops=["func.func"], pattern="contraction_1cons"),
    ]).result

    def _fuse_n(n: int) -> Callable[[ir.Value], None]:
        def _b(cand: ir.Value) -> None:
            parts = transform.SplitHandleOp([_for_t()] * n, _match(cand, ops=["scf.for"], rty=_for_t())).results
            tloop.LoopFuseSiblingOp(_for_t(), parts[1], parts[0])
            _patterns(cand, transform.ApplyCanonicalizationPatternsOp, cse=True)
        return _b

    _foreach(funcs, lambda f: _alts(f, [_fuse_n(3), _fuse_n(2), lambda _: None]))


# ---------------------------------------------------------------------------
# 2. CPU Memory-Bound & 3. CPU Masked Dynamic-Span
# ---------------------------------------------------------------------------
def _stage1_cpu_memory(root: ir.Value, target: TargetSpec) -> None:
    def _fuse_1d(f: ir.Value, ts: int) -> None:
        _, lp = _tile_for(_match(f, role="mem_consumer"), [ts])
        _fuse_into(_match(f, role="mem_producer"), lp)
        _cleanup_tiling(f)

    _foreach(_match(root, ops=["func.func"], pattern="mem_producer_consumer"), lambda f: _fuse_1d(f, target.vf))
    _foreach(_match(root, ops=["func.func"], pattern="mem_interleaved"), lambda f: _fuse_1d(f, 1))


def _stage2_cpu_memory(root: ir.Value) -> None:
    def _vec(f: ir.Value) -> None:
        structured.VectorizeOp(_match(f, interface=structured.MatchInterfaceEnum.LinalgOp))
        _patterns(
            f,
            transform.ApplyCanonicalizationPatternsOp,
            tvec.ApplyLowerBroadcastPatternsOp,
            tvec.ApplyTransferPermutationPatternsOp,
            ttensor.ApplyFoldTensorSubsetOpsPatternsOp,
            cse=True,
        )

    _foreach(_match(root, ops=["func.func"], pattern="mem_producer_consumer"), _vec)


def _stage2_cpu_masked_span(root: ir.Value, target: TargetSpec) -> None:
    vf, i64_ty = target.vf, ir.IntegerType.get_signless(64)

    def _masked_clean(f: ir.Value, *, transpose: bool = False) -> None:
        pats = [transform.ApplyCanonicalizationPatternsOp, tvec.ApplyLowerMaskedTransfersPatternsOp, tvec.ApplyLowerBroadcastPatternsOp]
        if transpose:
            pats.append(lambda: tvec.ApplyLowerTransposePatternsOp(lowering_strategy=tvec.VectorTransposeLowering.Shuffle16x16))
        pats.extend([tvec.ApplyTransferPermutationPatternsOp, ttensor.ApplyFoldTensorSubsetOpsPatternsOp])
        _patterns(f, *pats, cse=True)

    def _v1d(f: ir.Value) -> None:
        tiled, _ = _tile_for(_match(f, role="masked_1d_op"), [vf])
        structured.VectorizeOp(tiled, vector_sizes=[vf])
        _masked_clean(f)

    def _v2d(f: ir.Value) -> None:
        for nc in (4, 10, 20, 35):
            ops = _match(f, role="masked_2d_op", extra_attrs={"pilot.nc": ir.IntegerAttr.get(i64_ty, nc)})
            _foreach(ops, lambda o, n=nc: structured.VectorizeOp(_tile_for(o, [0, vf])[0], vector_sizes=[n, vf]))
        _masked_clean(f, transpose=True)

    def _vcol(f: ir.Value) -> None:
        _foreach(_match(f, role="tail_masked_op"), lambda t: structured.VectorizeOp(t, vector_sizes=[vf]))
        structured.VectorizeOp(_match(f, interface=structured.MatchInterfaceEnum.LinalgOp))
        _masked_clean(f)

    def _vred(f: ir.Value) -> None:
        _foreach(_match(f, ops=["tensor.pad"]), lambda p: structured.VectorizeOp(p, vector_sizes=[vf]))
        structured.VectorizeOp(_match(f, interface=structured.MatchInterfaceEnum.LinalgOp))
        _patterns(
            f,
            transform.ApplyCanonicalizationPatternsOp,
            tvec.ApplyLowerMaskedTransfersPatternsOp,
            lambda: tvec.ApplyLowerMultiReductionPatternsOp(lowering_strategy=tvec.VectorMultiReductionLowering.InnerReduction),
            tvec.ApplyLowerBroadcastPatternsOp,
            tvec.ApplyLowerShapeCastPatternsOp,
            tvec.ApplyCastAwayVectorLeadingOneDimPatternsOp,
            tvec.ApplyTransferPermutationPatternsOp,
            ttensor.ApplyFoldTensorSubsetOpsPatternsOp,
            cse=True,
        )
        _hoist_and_clean(f)

    for pat, fn in (("grid_masked_1d", _v1d), ("grid_masked_2d", _v2d), ("grid_plane_col", _vcol), ("grid_masked_red", _vred)):
        _foreach(_match(root, ops=["func.func"], pattern=pat), fn)


# ---------------------------------------------------------------------------
# 4. NVIDIA GPU scf.forall Fusion Schedules
# ---------------------------------------------------------------------------
def _stage1_gpu_compute(root: ir.Value) -> None:
    def _s(f: ir.Value) -> None:
        _, fa = _tile_forall(_match(f, role="consumer_scale"), [0, 1])
        mm_t, _ = _fuse_into(_match(f, role="contraction"), fa)
        _fuse_into(_match(f, role="fill_acc"), fa)
        prod_t, _ = _fuse_into(_match(f, role="producer"), fa)
        _, lq1 = _tile_for(mm_t, [0, 0, 1])
        _fuse_into(prod_t, lq1)
        _cleanup_tiling(f, cse=False)

    _foreach(_match(root, ops=["func.func"], pattern="contraction_2cons"), _s)


def _stage1_gpu_memory(root: ir.Value) -> None:
    fm = transform.MergeHandlesOp([
        _match(root, ops=["func.func"], pattern="mem_producer_consumer"),
        _match(root, ops=["func.func"], pattern="mem_interleaved"),
    ]).result

    def _s(f: ir.Value) -> None:
        _, fa = _tile_forall(_match(f, role="mem_consumer"), [1])
        _fuse_into(_match(f, role="mem_producer"), fa)
        _cleanup_tiling(f, cse=False)

    _foreach(fm, _s)


def _stage1_gpu_grid(root: ir.Value) -> None:
    for pat, role, sz in (("grid_masked_2d", "masked_2d_op", [0, 1]), ("grid_masked_1d", "masked_1d_op", [1])):
        _foreach(
            _match(root, ops=["func.func"], pattern=pat),
            lambda f, r=role, s=sz: (_tile_forall(_match(f, role=r), s), _cleanup_tiling(f, cse=False)),
        )

    def _s_int(f: ir.Value) -> None:
        t, fa = _tile_forall(_match(f, role="grid_int_contract"), [1, 1, 0])
        vp1, _ = _fuse_into(_match(f, role="grid_view_p"), fa)
        vg1, _ = _fuse_into(_match(f, role="grid_view_g"), fa)
        _, lk = _tile_for(t, [0, 0, 1])
        _fuse_into(vp1, lk)
        _fuse_into(vg1, lk)
        _cleanup_tiling(f, cse=False)

    _foreach(_match(root, ops=["func.func"], pattern="grid_gpu_int"), _s_int)


def build_schedule_module(pipeline: str, target: TargetSpec) -> Tuple[ir.Module, Dict[str, transform.NamedSequenceOp]]:
    """Construct a verified `transform.with_named_sequence` Module for `(pipeline, target)`."""
    mod = ir.Module.create()
    mod.operation.attributes["transform.with_named_sequence"] = ir.UnitAttr.get()
    seqs: Dict[str, transform.NamedSequenceOp] = {}

    def _add(name: str, fn: Callable[[ir.Value], None]) -> None:
        seq = transform.NamedSequenceOp(name, [_any()], [], arg_attrs=[{"transform.readonly": ir.UnitAttr.get()}])
        with ir.InsertionPoint(seq.body):
            fn(seq.bodyTarget)
            transform.YieldOp()
        seqs[name] = seq

    table = {
        "cpu_compute_bound": (
            ("stage1_fuse_and_tile", lambda r: _stage1_cpu_compute(r, target)),
            ("stage2_vectorize", _stage2_cpu_compute),
            ("stage3_post_hoist", lambda r: _stage3_cpu_compute(r, target)),
        ),
        "cpu_memory_bound": (
            ("stage1_fuse_and_tile", lambda r: _stage1_cpu_memory(r, target)),
            ("stage2_vectorize", _stage2_cpu_memory),
            ("stage3_post_hoist", lambda _r: None),
        ),
        "cpu_masked_span": (
            ("stage1_fuse_and_tile", lambda _r: None),
            ("stage2_vectorize", lambda r: _stage2_cpu_masked_span(r, target)),
            ("stage3_post_hoist", lambda _r: None),
        ),
        "gpu_compute": (("stage1_gpu", _stage1_gpu_compute),),
        "gpu_memory": (("stage1_gpu", _stage1_gpu_memory),),
        "gpu_grid": (("stage1_gpu", _stage1_gpu_grid),),
    }
    if pipeline not in table:
        raise ValueError(f"Unknown MLIR pipeline: {pipeline}")
    with ir.InsertionPoint(mod.body):
        for name, fn in table[pipeline]:
            _add(name, fn)
    assert mod.operation.verify(), f"Invalid schedule module for {pipeline}/{target.name}:\n{mod}"
    return mod, seqs
