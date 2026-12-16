"""Structured MLIR Transform Dialect schedules, target specs, and explicit pattern contracts.

Uses ONLY upstream `mlir.dialects.transform` APIs (`structured`, `loop`, `vector`, `tensor`)
and validates every payload function against its declared `PatternContract` before invoking
the Transform Dialect interpreter.
"""
from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Callable, Dict, FrozenSet, Optional, Sequence, Tuple

import mlir.ir as ir
from mlir.dialects import transform
from mlir.dialects.transform import loop as tloop, structured, tensor as ttensor, vector as tvec

from mlir_ir import ATTR_NC, ATTR_PATTERN, ATTR_ROLE


# ---------------------------------------------------------------------------
# Declarative Hardware Target Specifications
# ---------------------------------------------------------------------------
def _host_x86_triple() -> str:
    return "x86_64-apple-darwin" if sys.platform == "darwin" else "x86_64-unknown-linux-gnu"


def _host_aarch64_neon_triple() -> str:
    return "aarch64-apple-darwin" if sys.platform == "darwin" else "aarch64-linux-gnu"


@dataclass(frozen=True)
class TargetSpec:
    name: str
    kind: str  # "cpu" | "gpu"
    tile_w: int  # fixed-width logical tile / register-transpose width in f64 lanes (0 for GPU)
    unroll: int  # loop unroll factor
    peel_contraction: bool
    triple: str
    default_mcpu: str
    mattr: str
    asm_ext: str
    verify_regex: str
    scalable_vf: int = 0  # >0: VL-agnostic scalable elementwise tiling `[[scalable_vf]] x vscale` (SVE)
    forbid_regex: str = ""  # assembly patterns that must NOT appear (e.g. fixed-VL SVE predicates)
    gpu_dialect: str = ""  # "nvvm" | "rocdl" (GPU targets only)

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
        if obj:
            flags.append("-filetype=obj")
        return tuple(flags)


TARGETS: Dict[str, TargetSpec] = {
    "x86_avx512": TargetSpec(
        name="x86_avx512", kind="cpu", tile_w=8, unroll=2, peel_contraction=True,
        triple=_host_x86_triple(), default_mcpu="x86-64-v4", mattr="",
        asm_ext="s", verify_regex=r"vfmadd.*zmm|vmulpd.*zmm|vaddpd.*zmm",
    ),
    "x86_avx2": TargetSpec(
        name="x86_avx2", kind="cpu", tile_w=4, unroll=2, peel_contraction=False,
        triple=_host_x86_triple(), default_mcpu="x86-64-v3", mattr="",
        asm_ext="s", verify_regex=r"vfmadd.*ymm|vmulpd.*ymm|vaddpd.*ymm",
    ),
    "x86_generic": TargetSpec(
        name="x86_generic", kind="cpu", tile_w=4, unroll=2, peel_contraction=False,
        triple=_host_x86_triple(), default_mcpu="x86-64", mattr="",
        asm_ext="s", verify_regex=r"(mulpd|addpd|subpd|divpd|movapd|movupd).*xmm",
    ),
    # VL-agnostic SVE (VL128/256/512): elementwise linalg tiles are scalable (`cntd` + `whilelo`
    # predication); fixed-width transposes/contractions stay on 128-bit NEON `v.2d` registers.
    "arm_sve": TargetSpec(
        name="arm_sve", kind="cpu", tile_w=4, unroll=1, peel_contraction=False,
        triple="aarch64-linux-gnu", default_mcpu="", mattr="+sve",
        asm_ext="s", verify_regex=r"(fmla|fmad|fmul|fadd|fsub|fdiv|ld1d).*(z[0-9]+\.d|v[0-9]+\.2d)",
        scalable_vf=2, forbid_regex=r"ptrue\s+p[0-9]+\.d,\s*vl(?:[3-9]|[1-9][0-9]+)\b",
    ),
    "aarch64_neon": TargetSpec(
        name="aarch64_neon", kind="cpu", tile_w=4, unroll=2, peel_contraction=False,
        triple=_host_aarch64_neon_triple(), default_mcpu="", mattr="+neon",
        asm_ext="s", verify_regex=r"(fmla|fmul|fadd|fsub|fdiv).*v[0-9]+\.2d",
    ),
    "nvidia_gpu": TargetSpec(
        name="nvidia_gpu", kind="gpu", tile_w=0, unroll=1, peel_contraction=False,
        triple="nvptx64-nvidia-cuda", default_mcpu="sm_80", mattr="",
        asm_ext="ptx", verify_regex=r"\.visible \.entry", gpu_dialect="nvvm",
    ),
    # AMD Instinct (gfx90a/gfx942) and HYGON DCU share the `amdgcn` ROCm/HIP code-object ABI.
    "amd_gpu": TargetSpec(
        name="amd_gpu", kind="gpu", tile_w=0, unroll=1, peel_contraction=False,
        triple="amdgcn-amd-amdhsa", default_mcpu="gfx90a", mattr="",
        asm_ext="s", verify_regex=r"\.amdhsa_kernel", gpu_dialect="rocdl",
    ),
}


# ---------------------------------------------------------------------------
# Explicit Lightweight Schedule Contracts (Verified Pre-Transform)
# ---------------------------------------------------------------------------
SUPPORTED_MASKED_2D_NC: Tuple[int, ...] = (4, 10, 20, 35)


@dataclass(frozen=True)
class PatternContract:
    """Explicit contract coupling a payload's `cp2k.pattern` to its schedule's expected roles.

    `dispatch_roles` are mutually exclusive variant markers: at most one may occur per function,
    and the schedule selects its variant from the one present (none = default variant).
    """
    pipelines: FrozenSet[str]
    required_roles: FrozenSet[str]
    optional_roles: FrozenSet[str] = frozenset()
    dispatch_roles: FrozenSet[str] = frozenset()
    required_nc_on_role: Optional[str] = None
    allowed_nc_values: FrozenSet[int] = frozenset()


PATTERN_CONTRACTS: Dict[str, PatternContract] = {
    # Small dense contraction + dot epilogue; `consumer_scale` marks the full (scaled-update) variant.
    "contraction": PatternContract(
        pipelines=frozenset({"cpu_compute_bound", "gpu_compute"}),
        required_roles=frozenset({"producer", "fill_acc", "contraction", "consumer_dotmul", "consumer_dotcol", "consumer_dotred"}),
        optional_roles=frozenset({"fill_col", "fill_dotcol", "fill_red"}),
        dispatch_roles=frozenset({"consumer_scale"}),
    ),
    "mem_producer_consumer": PatternContract(
        pipelines=frozenset({"cpu_memory_bound", "gpu_memory"}),
        required_roles=frozenset({"mem_consumer"}),
        optional_roles=frozenset({"mem_producer"}),
    ),
    "mem_interleaved": PatternContract(
        pipelines=frozenset({"cpu_memory_bound", "gpu_memory"}),
        required_roles=frozenset({"mem_producer", "mem_consumer"}),
    ),
    "mem_staged": PatternContract(
        pipelines=frozenset({"cpu_memory_bound", "gpu_memory"}),
        required_roles=frozenset({"mem_stage", "mem_consumer"}),
    ),
    # Hand-structured kernels (explicit vector / static loops): no transform schedule applies.
    "direct": PatternContract(
        pipelines=frozenset({"cpu_memory_bound", "cpu_masked_span"}),
        required_roles=frozenset(),
    ),
    # Masked dynamic-span grid kernels; the role present selects 1D / 2D (nc-specialized) /
    # plane-column tiling, and no role selects the padded plane reduction.
    "grid_masked": PatternContract(
        pipelines=frozenset({"cpu_masked_span", "gpu_grid"}),
        required_roles=frozenset(),
        dispatch_roles=frozenset({"masked_1d_op", "masked_2d_op", "tail_masked_op"}),
        required_nc_on_role="masked_2d_op",
        allowed_nc_values=frozenset(SUPPORTED_MASKED_2D_NC),
    ),
    "grid_gpu_int": PatternContract(
        pipelines=frozenset({"gpu_grid"}),
        required_roles=frozenset({"grid_int_contract", "grid_view_p", "grid_view_g"}),
    ),
}


def validate_payload_contract(mod: ir.Module, pipeline: str) -> None:
    """Verify every tagged `func.func` in `mod` satisfies its `PatternContract` for `pipeline`."""
    tagged_funcs = 0
    for op in mod.body.operations:
        if op.operation.name != "func.func":
            continue
        if ATTR_PATTERN not in op.attributes:
            continue
        tagged_funcs += 1
        fn_name = ir.StringAttr(op.attributes["sym_name"]).value
        pat = ir.StringAttr(op.attributes[ATTR_PATTERN]).value
        if pat not in PATTERN_CONTRACTS:
            raise ValueError(
                f"Function @{fn_name} declares unknown {ATTR_PATTERN}='{pat}'. "
                f"Known patterns: {sorted(PATTERN_CONTRACTS)}"
            )
        contract = PATTERN_CONTRACTS[pat]
        if pipeline not in contract.pipelines:
            raise ValueError(
                f"Function @{fn_name} ({ATTR_PATTERN}='{pat}') is incompatible with "
                f"pipeline '{pipeline}' (supported: {sorted(contract.pipelines)})."
            )

        found_roles = set()
        errors = []

        def _visit(inner: ir.Operation) -> ir.WalkResult:
            if ATTR_ROLE in inner.operation.attributes:
                role = ir.StringAttr(inner.operation.attributes[ATTR_ROLE]).value
                found_roles.add(role)
                if role == contract.required_nc_on_role:
                    if ATTR_NC not in inner.operation.attributes:
                        errors.append(f"op with {ATTR_ROLE}='{role}' missing required {ATTR_NC}")
                    else:
                        nc = ir.IntegerAttr(inner.operation.attributes[ATTR_NC]).value
                        if nc not in contract.allowed_nc_values:
                            errors.append(
                                f"op with {ATTR_ROLE}='{role}' has unsupported {ATTR_NC}={nc} "
                                f"(supported: {sorted(contract.allowed_nc_values)})"
                            )
            return ir.WalkResult.ADVANCE

        op.operation.walk(_visit)
        missing = contract.required_roles - found_roles
        allowed = contract.required_roles | contract.optional_roles | contract.dispatch_roles
        unexpected = found_roles - allowed
        variants = found_roles & contract.dispatch_roles
        if missing:
            errors.append(f"missing required {ATTR_ROLE}(s): {sorted(missing)}")
        if unexpected:
            errors.append(f"unexpected {ATTR_ROLE}(s): {sorted(unexpected)} (allowed: {sorted(allowed)})")
        if len(variants) > 1:
            errors.append(f"mutually exclusive dispatch {ATTR_ROLE}s co-occur: {sorted(variants)}")
        if errors:
            raise ValueError(
                f"Schedule contract violation in @{fn_name} ({ATTR_PATTERN}='{pat}', pipeline='{pipeline}'): "
                + "; ".join(errors)
            )
    if tagged_funcs == 0:
        raise ValueError(
            f"Payload module has no func.func tagged with {ATTR_PATTERN} for pipeline '{pipeline}'."
        )


# ---------------------------------------------------------------------------
# Upstream PassManager Pipelines (In-Process Bufferization & Lowering)
# ---------------------------------------------------------------------------
CPU_BUFFER_ELIM_PIPELINE = (
    "builtin.module(inline,canonicalize,cse,empty-tensor-to-alloc-tensor,"
    "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map allow-return-allocs-from-loops=false allow-unknown-ops=true},"
    "canonicalize,cse,drop-equivalent-buffer-results,"
    "func.func(promote-buffers-to-stack{max-rank-of-allocated-memref=3 max-alloc-size-in-bytes=4096}),"
    "buffer-deallocation-pipeline,convert-bufferization-to-memref,mem2reg,"
    "func.func(convert-linalg-to-loops),canonicalize,cse,loop-invariant-code-motion)"
)


GPU_OUTLINE_PIPELINE = (
    "builtin.module(canonicalize,cse,empty-tensor-to-alloc-tensor,"
    "one-shot-bufferize{bufferize-function-boundaries function-boundary-type-conversion=identity-layout-map},"
    "canonicalize,cse,drop-equivalent-buffer-results,func.func(promote-buffers-to-stack),"
    "convert-bufferization-to-memref,canonicalize,cse,mem2reg,"
    "func.func(convert-linalg-to-loops,scf-forall-to-parallel,gpu-map-parallel-loops,convert-parallel-loops-to-gpu),"
    "gpu-kernel-outlining)"
)


def gpu_device_lowering_pipeline(target: TargetSpec) -> str:
    """Lower outlined `gpu.module` kernels to NVVM (NVIDIA) or ROCDL (AMD Instinct / HYGON DCU)."""
    if target.gpu_dialect == "nvvm":
        pre, dev_lower = "", "convert-gpu-to-nvvm"
    elif target.gpu_dialect == "rocdl":
        pre, dev_lower = "convert-math-to-rocdl,", "convert-gpu-to-rocdl{index-bitwidth=32 runtime=HIP}"
    else:
        raise ValueError(f"Target '{target.name}' has no GPU lowering dialect")
    return (
        f"builtin.module({pre}gpu.module(strip-debuginfo,expand-strided-metadata,lower-affine,"
        f"convert-scf-to-cf,{dev_lower},reconcile-unrealized-casts))"
    )


def cpu_llvm_lowering_pipeline(target: TargetSpec) -> str:
    scalable = target.scalable_vf > 0
    v2scf = "full-unroll=true" + (" lower-scalable=true" if scalable else "")
    vec = "reassociate-fp-reductions=true" + (" enable-arm-sve=true" if scalable else "")
    return (
        f"builtin.module(func.func(convert-vector-to-scf{{{v2scf}}}),"
        f"expand-strided-metadata,lower-affine,convert-scf-to-cf,convert-vector-to-llvm{{{vec}}},"
        "convert-math-to-llvm,finalize-memref-to-llvm,convert-func-to-llvm{use-bare-ptr-memref-call-conv=1},"
        "convert-arith-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)"
    )


# ---------------------------------------------------------------------------
# Upstream Transform Dialect Combinators
# ---------------------------------------------------------------------------
def _any() -> ir.Type:
    return transform.AnyOpType.get()


def _for_t() -> ir.Type:
    return transform.OperationType.get("scf.for")


def _match(
    target: ir.Value,
    *,
    ops: Optional[Sequence[str]] = None,
    role: Optional[str] = None,
    pattern: Optional[str] = None,
    extra_attrs: Optional[Dict[str, ir.Attribute]] = None,
    interface: Optional[structured.MatchInterfaceEnum] = None,
    rty: Optional[ir.Type] = None,
) -> ir.Value:
    attrs: Dict[str, ir.Attribute] = {}
    if role:
        attrs[ATTR_ROLE] = ir.StringAttr.get(role)
    if pattern:
        attrs[ATTR_PATTERN] = ir.StringAttr.get(pattern)
    if extra_attrs:
        attrs.update(extra_attrs)
    return structured.MatchOp(
        _any() if rty is None else rty,
        target,
        ops=list(ops) if ops else None,
        interface=interface,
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


def _dispatch_on_role(
    scope: ir.Value, variants: Sequence[Tuple[Optional[str], Callable[[ir.Value], None]]]
) -> None:
    """Apply the first variant whose guard `cp2k.role` occurs in `scope` (`None` = default).

    The guard split-handle fails silenceably on an empty match, so `transform.alternatives`
    rolls back and tries the next variant (PatternContract `dispatch_roles`).
    """
    def _guarded(role: Optional[str], fn: Callable[[ir.Value], None]) -> Callable[[ir.Value], None]:
        def _branch(f: ir.Value) -> None:
            if role is not None:
                transform.SplitHandleOp([_any()], _match(f, role=role), overflow_result=0, pass_through_empty_handle=False)
            fn(f)
        return _branch

    _alts(scope, [_guarded(r, fn) for r, fn in variants])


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
    hoisted = structured.HoistRedundantVectorTransfersOp(_any(), target).result
    _patterns(
        hoisted,
        transform.ApplyCanonicalizationPatternsOp,
        ttensor.ApplyFoldTensorSubsetOpsPatternsOp,
        tvec.ApplyTransferPermutationPatternsOp,
        cse=True,
    )


def _tile_for(op: ir.Value, sizes: Sequence[int]) -> Tuple[ir.Value, ir.Value]:
    n_loops = sum(1 for s in sizes if s != 0)
    res = structured.TileUsingForOp([_for_t()] * n_loops, op, sizes=list(sizes)).results
    return res[0], res[1]


def _fuse_into(prod: ir.Value, loop_h: ir.Value) -> Tuple[ir.Value, ir.Value]:
    res = structured.FuseIntoContainingOp(_any(), _any(), prod, loop_h).results
    return res[0], res[1]


def _tile_forall(op: ir.Value, sizes: Sequence[int]) -> Tuple[ir.Value, ir.Value]:
    res = structured.TileUsingForallOp(_any(), _any(), op, tile_sizes=list(sizes)).results
    return res[0], res[1]


# ---------------------------------------------------------------------------
# 1. CPU Compute-Bound Small Contraction
# ---------------------------------------------------------------------------
def _schedule_contraction(f: ir.Value, tile_q2: int, *, peel: bool, unroll: int = 2) -> None:
    _, loop_dr = _tile_for(_match(f, role="consumer_dotred"), [tile_q2])
    for role in ("consumer_dotcol", "fill_col", "consumer_dotmul"):
        _fuse_into(_match(f, role=role), loop_dr)

    # Full variant only (0 or 1 `consumer_scale`): tile the scaled update and sibling-fuse it
    # into the dot-reduction loop; then re-derive the q2 loop from the tiled reduction.
    def _fuse_scale(sc: ir.Value) -> None:
        _, loop_sc = _tile_for(sc, [0, tile_q2])
        transform.ApplyCommonSubexpressionEliminationOp(f)
        tloop.LoopFuseSiblingOp(_for_t(), loop_sc, loop_dr)
        transform.ApplyCommonSubexpressionEliminationOp(f)

    _foreach(_match(f, role="consumer_scale"), _fuse_scale)
    loop_q2 = transform.GetParentOp(_for_t(), _match(f, role="consumer_dotred"), op_name="scf.for").result

    mm_q2, _ = _fuse_into(_match(f, role="contraction"), loop_q2)
    _fuse_into(_match(f, role="fill_acc"), loop_q2)
    prod_q2, _ = _fuse_into(_match(f, role="producer"), loop_q2)
    _, loop_q1 = _tile_for(mm_q2, [0, 0, 1])
    _fuse_into(prod_q2, loop_q1)

    if not peel:
        _cleanup_tiling(f)
        return

    def _peel_branch(do_peel: bool) -> Callable[[ir.Value], None]:
        def _branch(cand: ir.Value) -> None:
            loops = _match(cand, ops=["scf.for"], rty=_for_t())
            _, outer = transform.SplitHandleOp([_for_t(), _for_t()], loops, overflow_result=1).results
            tgt_loop = (
                tloop.LoopPeelOp(_for_t(), _for_t(), outer, fail_if_already_divisible=True).results[0]
                if do_peel
                else outer
            )
            _cleanup_tiling(cand, cse=False)
            tloop.LoopUnrollOp(tgt_loop, factor=unroll)
            _cleanup_tiling(cand, cse=True)
        return _branch

    _alts(f, [_peel_branch(True), _peel_branch(False)])


def _stage1_cpu_compute(root: ir.Value, target: TargetSpec) -> None:
    _foreach(
        _match(root, ops=["func.func"], pattern="contraction"),
        lambda f: _schedule_contraction(f, target.tile_w, peel=target.peel_contraction, unroll=target.unroll),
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
    funcs = _match(root, ops=["func.func"], pattern="contraction")

    def _fuse_n(n_loops: int) -> Callable[[ir.Value], None]:
        def _branch(cand: ir.Value) -> None:
            loops = _match(cand, ops=["scf.for"], rty=_for_t())
            parts = transform.SplitHandleOp([_for_t()] * n_loops, loops).results
            tloop.LoopFuseSiblingOp(_for_t(), parts[1], parts[0])
            _patterns(cand, transform.ApplyCanonicalizationPatternsOp, cse=True)
        return _branch

    _foreach(funcs, lambda f: _alts(f, [_fuse_n(3), _fuse_n(2), lambda _: None]))


# ---------------------------------------------------------------------------
# 2. CPU Memory-Bound & 3. CPU Masked Dynamic-Span
# ---------------------------------------------------------------------------
def _elementwise_tile(target: TargetSpec) -> list:
    """1D elementwise tile: VL-agnostic scalable `[[vf]]` (x vscale) on SVE, fixed `[tile_w]` otherwise."""
    return [[target.scalable_vf]] if target.scalable_vf > 0 else [target.tile_w]


def _stage1_cpu_memory(root: ir.Value, target: TargetSpec) -> None:
    tile = _elementwise_tile(target)

    def _fuse_1d(f: ir.Value, sizes: list) -> None:
        _, lp = _tile_for(_match(f, role="mem_consumer"), sizes)
        _fuse_into(_match(f, role="mem_producer"), lp)
        _cleanup_tiling(f)

    def _tile_staged(f: ir.Value) -> None:
        _foreach(_match(f, role="mem_stage"), lambda op: _tile_for(op, tile))
        _tile_for(_match(f, role="mem_consumer"), tile)
        _cleanup_tiling(f)

    _foreach(_match(root, ops=["func.func"], pattern="mem_producer_consumer"), lambda f: _fuse_1d(f, tile))
    _foreach(_match(root, ops=["func.func"], pattern="mem_interleaved"), lambda f: _fuse_1d(f, [1]))
    _foreach(_match(root, ops=["func.func"], pattern="mem_staged"), _tile_staged)


def _stage2_cpu_memory(root: ir.Value, target: TargetSpec) -> None:
    vsizes = _elementwise_tile(target) if target.scalable_vf > 0 else None

    def _vec(f: ir.Value) -> None:
        linalg_ops = _match(f, interface=structured.MatchInterfaceEnum.LinalgOp)
        if vsizes is None:
            structured.VectorizeOp(linalg_ops)
            pats = [transform.ApplyCanonicalizationPatternsOp]
        else:
            _foreach(linalg_ops, lambda op: structured.VectorizeOp(op, vector_sizes=vsizes))
            pats = [transform.ApplyCanonicalizationPatternsOp, tvec.ApplyLowerMaskedTransfersPatternsOp]
        _patterns(
            f,
            *pats,
            tvec.ApplyLowerBroadcastPatternsOp,
            tvec.ApplyTransferPermutationPatternsOp,
            ttensor.ApplyFoldTensorSubsetOpsPatternsOp,
            cse=True,
        )

    _foreach(_match(root, ops=["func.func"], pattern="mem_producer_consumer"), _vec)
    _foreach(_match(root, ops=["func.func"], pattern="mem_staged"), _vec)


def _stage2_cpu_masked_span(root: ir.Value, target: TargetSpec) -> None:
    vf, i64_ty = target.tile_w, ir.IntegerType.get_signless(64)

    def _masked_clean(f: ir.Value, *, transpose: bool = False) -> None:
        pats = [
            transform.ApplyCanonicalizationPatternsOp,
            tvec.ApplyLowerMaskedTransfersPatternsOp,
            tvec.ApplyLowerBroadcastPatternsOp,
        ]
        if transpose:
            pats.append(
                lambda: tvec.ApplyLowerTransposePatternsOp(
                    lowering_strategy=tvec.VectorTransposeLowering.Shuffle16x16
                )
            )
        pats.extend([tvec.ApplyTransferPermutationPatternsOp, ttensor.ApplyFoldTensorSubsetOpsPatternsOp])
        _patterns(f, *pats, cse=True)

    def _vec_1d(f: ir.Value) -> None:
        tiled, _ = _tile_for(_match(f, role="masked_1d_op"), [vf])
        structured.VectorizeOp(tiled, vector_sizes=[vf])
        _masked_clean(f)

    def _vec_2d(f: ir.Value) -> None:
        for nc in SUPPORTED_MASKED_2D_NC:
            ops = _match(f, role="masked_2d_op", extra_attrs={ATTR_NC: ir.IntegerAttr.get(i64_ty, nc)})
            _foreach(ops, lambda o, n=nc: structured.VectorizeOp(_tile_for(o, [0, vf])[0], vector_sizes=[n, vf]))
        _masked_clean(f, transpose=True)

    def _vec_col(f: ir.Value) -> None:
        _foreach(_match(f, role="tail_masked_op"), lambda t: structured.VectorizeOp(t, vector_sizes=[vf]))
        structured.VectorizeOp(_match(f, interface=structured.MatchInterfaceEnum.LinalgOp))
        _masked_clean(f)

    def _vec_red(f: ir.Value) -> None:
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

    _foreach(
        _match(root, ops=["func.func"], pattern="grid_masked"),
        lambda f: _dispatch_on_role(
            f, [("masked_1d_op", _vec_1d), ("masked_2d_op", _vec_2d), ("tail_masked_op", _vec_col), (None, _vec_red)]
        ),
    )


# ---------------------------------------------------------------------------
# 4. NVIDIA GPU scf.forall Fusion Schedules
# ---------------------------------------------------------------------------
def _stage1_gpu_compute(root: ir.Value) -> None:
    def _sched(f: ir.Value, sc: ir.Value) -> None:
        _, fa = _tile_forall(sc, [0, 1])
        mm_t, _ = _fuse_into(_match(f, role="contraction"), fa)
        _fuse_into(_match(f, role="fill_acc"), fa)
        prod_t, _ = _fuse_into(_match(f, role="producer"), fa)
        _, lq1 = _tile_for(mm_t, [0, 0, 1])
        _fuse_into(prod_t, lq1)
        _cleanup_tiling(f, cse=False)

    # Only the full (scaled-update) variant is device-scheduled; energy-only cores stay host-side.
    _foreach(
        _match(root, ops=["func.func"], pattern="contraction"),
        lambda f: _foreach(_match(f, role="consumer_scale"), lambda sc: _sched(f, sc)),
    )


_GPU_MAX_STAGES = 4


def _stage1_gpu_memory(root: ir.Value) -> None:
    """One forall-per-point schedule for every elementwise memory pattern.

    The consumer is tiled into an ``scf.forall`` and the producer/stage ops are fused into it
    one at a time, last stage first.  Stages are only ever read through ``ins``, so every
    fusion takes the extract-slice path; a multi-result stage is cloned once per consumed
    result and the trailing CSE merges the clones.  The strict bottom-up order matters:
    ``fuse_into`` retires a producer from its worklist once it is down to one use, so fusing
    an earlier stage before all clones of a later one exist would strand host-side uses.
    """
    fm = transform.MergeHandlesOp([
        _match(root, ops=["func.func"], pattern=p) for p in ("mem_producer_consumer", "mem_interleaved", "mem_staged")
    ]).result

    def _sched(f: ir.Value) -> None:
        _, fa = _tile_forall(_match(f, role="mem_consumer"), [1])
        stages = transform.SplitHandleOp(
            [_any()] * _GPU_MAX_STAGES, _match(f, role="mem_stage"),
            pass_through_empty_handle=True, fail_on_payload_too_small=False,
        ).results
        for prod in [_match(f, role="mem_producer"), *reversed(list(stages))]:
            _, fa = _fuse_into(prod, fa)
        _cleanup_tiling(f, cse=True)

    _foreach(fm, _sched)


def _stage1_gpu_grid(root: ir.Value) -> None:
    def _simple(role: str, sizes: Sequence[int]) -> Callable[[ir.Value], None]:
        def _sched(f: ir.Value) -> None:
            _tile_forall(_match(f, role=role), sizes)
            _cleanup_tiling(f, cse=False)
        return _sched

    _foreach(
        _match(root, ops=["func.func"], pattern="grid_masked"),
        lambda f: _dispatch_on_role(
            f, [
                ("masked_2d_op", _simple("masked_2d_op", [0, 1])),
                ("masked_1d_op", _simple("masked_1d_op", [1])),
                (None, lambda _: None),
            ]
        ),
    )

    def _sched_int(f: ir.Value) -> None:
        t, fa = _tile_forall(_match(f, role="grid_int_contract"), [1, 1, 0])
        vp1, _ = _fuse_into(_match(f, role="grid_view_p"), fa)
        vg1, _ = _fuse_into(_match(f, role="grid_view_g"), fa)
        _, lk = _tile_for(t, [0, 0, 1])
        _fuse_into(vp1, lk)
        _fuse_into(vg1, lk)
        _cleanup_tiling(f, cse=False)

    _foreach(_match(root, ops=["func.func"], pattern="grid_gpu_int"), _sched_int)


def build_schedule_module(
    pipeline: str, target: TargetSpec
) -> Tuple[ir.Module, Dict[str, transform.NamedSequenceOp]]:
    """Construct a verified `transform.with_named_sequence` Module for `(pipeline, target)`."""
    mod = ir.Module.create()
    mod.operation.attributes["transform.with_named_sequence"] = ir.UnitAttr.get()
    seqs: Dict[str, transform.NamedSequenceOp] = {}

    def _add(name: str, fn: Callable[[ir.Value], None]) -> None:
        seq = transform.NamedSequenceOp(
            name, [_any()], [], arg_attrs=[{"transform.readonly": ir.UnitAttr.get()}]
        )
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
            ("stage2_vectorize", lambda r: _stage2_cpu_memory(r, target)),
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
