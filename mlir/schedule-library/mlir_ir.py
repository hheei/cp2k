"""Minimal generic MLIR IR construction helpers over official MLIR Python bindings.

Contains ONLY target-agnostic and domain-agnostic MLIR utilities (no CP2K kernel
tile sizes or ABI extents — those live in `registry.py`). Every helper constructs
real upstream `mlir.ir` / `mlir.dialects.*` operations and verifies modules via
`module.operation.verify()`.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import mlir.ir as ir
from mlir.dialects import arith, bufferization, func, linalg, llvm, memref, scf, tensor, vector

DYN = ir.ShapedType.get_dynamic_size()
CONTRACT = arith.FastMathFlags.contract

ATTR_PATTERN = "cp2k.pattern"
ATTR_ROLE = "cp2k.role"
ATTR_NC = "cp2k.nc"

DimSpec = Union[int, ir.Value]
ArgSpec = Union[ir.Type, Tuple[ir.Type, Dict[str, ir.Attribute]]]


# ---------------------------------------------------------------------------
# Type, Attribute, Map, and Scalar Constant Helpers
# ---------------------------------------------------------------------------
def f64() -> ir.Type:
    return ir.F64Type.get()


def i1() -> ir.Type:
    return ir.IntegerType.get_signless(1)


def i8() -> ir.Type:
    return ir.IntegerType.get_signless(8)


def i32() -> ir.Type:
    return ir.IntegerType.get_signless(32)


def i64() -> ir.Type:
    return ir.IntegerType.get_signless(64)


def index() -> ir.Type:
    return ir.IndexType.get()


def tensor_t(*shape: int, elem: Optional[ir.Type] = None) -> ir.RankedTensorType:
    return ir.RankedTensorType.get(list(shape), f64() if elem is None else elem)


def memref_t(*shape: int, elem: Optional[ir.Type] = None) -> ir.MemRefType:
    return ir.MemRefType.get(list(shape), f64() if elem is None else elem)


def vec_t(width: int, elem: Optional[ir.Type] = None) -> ir.VectorType:
    return ir.VectorType.get([width], f64() if elem is None else elem)


def vshuffle(a: ir.Value, b: ir.Value, mask: Sequence[int]) -> ir.Value:
    return vector.ShuffleOp(a, b, list(mask)).result


def emit_transpose_fp64_tile(rows: Sequence[ir.Value], tile_w: int) -> List[ir.Value]:
    """Target-aware butterfly in-register FP64 transpose (bypasses vector.transpose).

    - tile_w == 8 (8x vector<8xf64>, AVX-512): 3-stage 24-shuffle butterfly
      (vunpcklpd/vunpckhpd + vshuff64x2 0x44/0xee + vshuff64x2 0x88/0xdd).
    - tile_w == 4 (4x vector<4xf64>, AVX2/NEON/SSE2/SVE): 2-stage 8-shuffle 4x4 butterfly.
    """
    if tile_w == 8:
        assert len(rows) == 8
        lo = (0, 8, 2, 10, 4, 12, 6, 14)
        hi = (1, 9, 3, 11, 5, 13, 7, 15)
        t0, t1 = vshuffle(rows[0], rows[1], lo), vshuffle(rows[0], rows[1], hi)
        t2, t3 = vshuffle(rows[2], rows[3], lo), vshuffle(rows[2], rows[3], hi)
        t4, t5 = vshuffle(rows[4], rows[5], lo), vshuffle(rows[4], rows[5], hi)
        t6, t7 = vshuffle(rows[6], rows[7], lo), vshuffle(rows[6], rows[7], hi)

        m44 = (0, 1, 8, 9, 4, 5, 12, 13)
        mee = (2, 3, 10, 11, 6, 7, 14, 15)
        s0, s2 = vshuffle(t0, t2, m44), vshuffle(t0, t2, mee)
        s1, s3 = vshuffle(t1, t3, m44), vshuffle(t1, t3, mee)
        s4, s6 = vshuffle(t4, t6, m44), vshuffle(t4, t6, mee)
        s5, s7 = vshuffle(t5, t7, m44), vshuffle(t5, t7, mee)

        m88 = (0, 1, 2, 3, 8, 9, 10, 11)
        mdd = (4, 5, 6, 7, 12, 13, 14, 15)
        return [
            vshuffle(s0, s4, m88),
            vshuffle(s1, s5, m88),
            vshuffle(s2, s6, m88),
            vshuffle(s3, s7, m88),
            vshuffle(s0, s4, mdd),
            vshuffle(s1, s5, mdd),
            vshuffle(s2, s6, mdd),
            vshuffle(s3, s7, mdd),
        ]
    if tile_w == 4:
        assert len(rows) == 4
        lo = (0, 4, 2, 6)
        hi = (1, 5, 3, 7)
        t0, t1 = vshuffle(rows[0], rows[1], lo), vshuffle(rows[0], rows[1], hi)
        t2, t3 = vshuffle(rows[2], rows[3], lo), vshuffle(rows[2], rows[3], hi)
        m01 = (0, 1, 4, 5)
        m23 = (2, 3, 6, 7)
        return [
            vshuffle(t0, t2, m01),
            vshuffle(t1, t3, m01),
            vshuffle(t0, t2, m23),
            vshuffle(t1, t3, m23),
        ]
    raise ValueError(f"Unsupported FP64 transpose tile_w={tile_w} (expected 4 or 8)")


def load_small_table24(target: Any, tab_memref: ir.Value) -> Any:
    """Load a 24-element FP64 lookup table into target-appropriate storage.

    On `x86_avx512`, preloads three `vector<8xf64>` ZMM registers for
    in-register `vpermi2var` + `permvar` lookup. On all other targets, keeps
    the memref handle for portable indexed loads.
    """
    if getattr(target, "name", "") == "x86_avx512":
        v8 = vec_t(8, f64())
        return (
            vector.LoadOp(v8, tab_memref, [c_index(0)]).result,
            vector.LoadOp(v8, tab_memref, [c_index(8)]).result,
            vector.LoadOp(v8, tab_memref, [c_index(16)]).result,
        )
    return tab_memref


def _ensure_llvm_pure_intrinsic(name: str, arg_tys: Sequence[ir.Type], res_ty: ir.Type) -> None:
    """Declare a pure `llvm.func` intrinsic at module scope if not yet declared."""
    mod_op = ir.InsertionPoint.current.block.owner
    while mod_op.name != "builtin.module":
        mod_op = mod_op.parent
    body = mod_op.regions[0].blocks[0]
    for op in body.operations:
        if op.name == "llvm.func" and str(op.attributes["sym_name"]) == f'"{name}"':
            return
    with ir.InsertionPoint.at_block_begin(body):
        fn_ty = ir.Type.parse(f"!llvm.func<{res_ty} ({', '.join(str(t) for t in arg_tys)})>")
        op = llvm.LLVMFuncOp(name, ir.TypeAttr.get(fn_ty))
        op.attributes["memory_effects"] = ir.Attribute.parse(
            "#llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none>"
        )


def emit_small_table_lookup24(
    target: Any,
    tab_handle: Any,
    idx_vec: ir.Value,
    m_ge16: Optional[ir.Value] = None,
) -> ir.Value:
    """Target-aware 24-entry FP64 small-table lookup indexed by `vector<Wxi64>`.

    - `x86_avx512`: `llvm.x86.avx512.vpermi2var.pd.512` +
      `llvm.x86.avx512.permvar.df.512` + `arith.select` -> 3-insn lowering
      (`vpcmpgtq` + `vpermt2pd` + `vpermpd zmm{k}`).
    - Other CPU targets: portable elementwise `memref.load` into `vector<Wxf64>`.
    """
    if getattr(target, "name", "") == "x86_avx512":
        t0, t1, t2 = tab_handle
        v8f, v8i = vec_t(8, f64()), vec_t(8, i64())
        _ensure_llvm_pure_intrinsic("llvm.x86.avx512.vpermi2var.pd.512", [v8f, v8i, v8f], v8f)
        _ensure_llvm_pure_intrinsic("llvm.x86.avx512.permvar.df.512", [v8f, v8i], v8f)
        empty_bundles = ir.DenseI32ArrayAttr.get([])
        lo = llvm.CallOp(
            v8f, [t0, idx_vec, t1], [], empty_bundles,
            callee=ir.FlatSymbolRefAttr.get("llvm.x86.avx512.vpermi2var.pd.512"),
        ).result
        hi = llvm.CallOp(
            v8f, [t2, idx_vec], [], empty_bundles,
            callee=ir.FlatSymbolRefAttr.get("llvm.x86.avx512.permvar.df.512"),
        ).result
        if m_ge16 is None:
            v16 = vector.SplatOp(v8i, c_int(16, i64())).result
            m_ge16 = arith.CmpIOp(arith.CmpIPredicate.sge, idx_vec, v16).result
        return arith.SelectOp(m_ge16, hi, lo).result

    tw = int(getattr(target, "tile_w", 4))
    out = vector.SplatOp(vec_t(tw, f64()), c_f64(0.0)).result
    for lane in range(tw):
        k_i64 = vector.ExtractOp(idx_vec, [], [lane]).result
        k_idx = arith.IndexCastOp(index(), k_i64).result
        val = memref.LoadOp(tab_handle, [k_idx]).result
        out = vector.InsertOp(val, out, [], [lane]).result
    return out


def emit_transpose_c128_4x4(rows: Sequence[ir.Value]) -> List[ir.Value]:
    """2-stage 8-shuffle 4x4 complex<double> (128-bit lane) butterfly on 4x vector<8xf64>."""
    assert len(rows) == 4
    m44 = (0, 1, 8, 9, 4, 5, 12, 13)
    mee = (2, 3, 10, 11, 6, 7, 14, 15)
    t0, t1 = vshuffle(rows[0], rows[1], m44), vshuffle(rows[0], rows[1], mee)
    t2, t3 = vshuffle(rows[2], rows[3], m44), vshuffle(rows[2], rows[3], mee)
    m88 = (0, 1, 2, 3, 8, 9, 10, 11)
    mdd = (4, 5, 6, 7, 12, 13, 14, 15)
    return [
        vshuffle(t0, t2, m88),
        vshuffle(t1, t3, m88),
        vshuffle(t0, t2, mdd),
        vshuffle(t1, t3, mdd),
    ]


def noalias_attr() -> Dict[str, ir.Attribute]:
    return {"llvm.noalias": ir.UnitAttr.get()}


def writable_attr() -> Dict[str, ir.Attribute]:
    return {"bufferization.writable": ir.BoolAttr.get(True)}


def writable_noalias_attr() -> Dict[str, ir.Attribute]:
    return {
        "bufferization.writable": ir.BoolAttr.get(True),
        "llvm.noalias": ir.UnitAttr.get(),
    }


def map_id(rank: int) -> ir.AffineMap:
    return ir.AffineMap.get_identity(rank)


def map_proj(rank: int, dims: Sequence[int]) -> ir.AffineMap:
    return ir.AffineMap.get(rank, 0, [ir.AffineDimExpr.get(d) for d in dims])


def c_index(val: int) -> ir.Value:
    return arith.ConstantOp(index(), val).result


def c_f64(val: float) -> ir.Value:
    return arith.ConstantOp(f64(), ir.FloatAttr.get(f64(), float(val))).result


def c_int(val: int, ty: ir.Type) -> ir.Value:
    return arith.ConstantOp(ty, ir.IntegerAttr.get(ty, int(val))).result


class ConstPool:
    """Hoists and deduplicates scalar constants at the head of a block (e.g., func entry)."""

    def __init__(self, block: ir.Block) -> None:
        self._block = block
        self._cache: Dict[Tuple[str, object], ir.Value] = {}

    def _hoist(self, fn: Callable[[], ir.Value]) -> ir.Value:
        ip = (
            ir.InsertionPoint.at_block_begin(self._block)
            if len(self._block.operations) > 0
            else ir.InsertionPoint(self._block)
        )
        with ip:
            return fn()

    def f64(self, val: float) -> ir.Value:
        fv = float(val)
        key = ("f64", fv)
        if key not in self._cache:
            self._cache[key] = self._hoist(lambda: c_f64(fv))
        return self._cache[key]

    def int(self, val: int, ty_name: str = "i64") -> ir.Value:
        iv = int(val)
        key = (ty_name, iv)
        if key not in self._cache:
            ty_map = {"i8": i8, "i32": i32, "i64": i64, "index": index}
            if ty_name == "index":
                self._cache[key] = self._hoist(lambda: c_index(iv))
            else:
                ty = ty_map[ty_name]()
                self._cache[key] = self._hoist(lambda: c_int(iv, ty))
        return self._cache[key]

    def index(self, val: int) -> ir.Value:
        return self.int(val, "index")


# ---------------------------------------------------------------------------
# Module, Function, and Structured Linalg Helpers
# ---------------------------------------------------------------------------
def create_module_in_context(builder: Callable[[], None]) -> ir.Module:
    mod = ir.Module.create()
    with ir.InsertionPoint(mod.body):
        builder()
    assert mod.operation.verify(), f"Invalid MLIR module:\n{mod}"
    return mod


@contextmanager
def build_module():
    with ir.Context(), ir.Location.unknown():
        mod = ir.Module.create()
        with ir.InsertionPoint(mod.body):
            yield mod
        assert mod.operation.verify(), f"Invalid MLIR module:\n{mod}"


@contextmanager
def emit_func(
    name: str,
    args: Sequence[ArgSpec],
    results: Sequence[ir.Type],
    *,
    pattern: Optional[str] = None,
    private: bool = False,
):
    """Emit a `func.func`; `private=True` keeps internal staging kernels out of the C ABI."""
    arg_types: List[ir.Type] = []
    arg_attrs: List[ir.DictAttr] = []
    has_attrs = False
    for spec in args:
        if isinstance(spec, tuple):
            ty, attrs = spec
            arg_types.append(ty)
            arg_attrs.append(ir.DictAttr.get(attrs))
            has_attrs = has_attrs or bool(attrs)
        else:
            arg_types.append(spec)
            arg_attrs.append(ir.DictAttr.get({}))

    fn = func.FuncOp(name, (arg_types, list(results)))
    if has_attrs:
        fn.arg_attrs = ir.ArrayAttr.get(arg_attrs)
    if pattern is not None:
        fn.attributes[ATTR_PATTERN] = ir.StringAttr.get(pattern)
    if private:
        fn.attributes["sym_visibility"] = ir.StringAttr.get("private")
    entry = fn.add_entry_block()
    with ir.InsertionPoint(entry):
        yield entry, list(entry.arguments)


def emit_generic(
    ins: Sequence[ir.Value],
    outs: Sequence[ir.Value],
    indexing_maps: Sequence[ir.AffineMap],
    iterator_types: Sequence[str],
    body_fn: Callable[..., Union[ir.Value, Sequence[ir.Value]]],
    *,
    role: Optional[str] = None,
    extra_attrs: Optional[Dict[str, ir.Attribute]] = None,
) -> List[ir.Value]:
    elem_types = [ir.RankedTensorType(v.type).element_type for v in (*ins, *outs)]
    gen = linalg.GenericOp(
        [o.type for o in outs],
        list(ins),
        list(outs),
        ir.ArrayAttr.get([ir.AffineMapAttr.get(m) for m in indexing_maps]),
        ir.ArrayAttr.get(
            [ir.Attribute.parse(f"#linalg.iterator_type<{it}>") for it in iterator_types]
        ),
    )
    if role is not None:
        gen.attributes[ATTR_ROLE] = ir.StringAttr.get(role)
    if extra_attrs:
        for k, v in extra_attrs.items():
            gen.attributes[k] = v
    blk = gen.regions[0].blocks.append(*elem_types)
    with ir.InsertionPoint(blk):
        yielded = body_fn(*blk.arguments)
        linalg.YieldOp([yielded] if isinstance(yielded, ir.Value) else list(yielded))
    return list(gen.results)


def emit_generic_1d(
    ins: Sequence[ir.Value],
    outs: Sequence[ir.Value],
    body_fn: Callable[..., Union[ir.Value, Sequence[ir.Value]]],
    *,
    role: Optional[str] = None,
) -> List[ir.Value]:
    m1 = map_id(1)
    return emit_generic(
        ins, outs, [m1] * (len(ins) + len(outs)), ["parallel"], body_fn, role=role
    )


def emit_fill(val: ir.Value, out: ir.Value, *, role: Optional[str] = None) -> ir.Value:
    res = linalg.fill(val, outs=[out])
    if role is not None:
        res.owner.attributes[ATTR_ROLE] = ir.StringAttr.get(role)
    return res


def emit_matmul(
    lhs: ir.Value, rhs: ir.Value, out: ir.Value, *, role: Optional[str] = None
) -> ir.Value:
    maps = ir.ArrayAttr.get(
        [ir.AffineMapAttr.get(map_proj(3, dims)) for dims in ((0, 2), (2, 1), (0, 1))]
    )
    op = linalg.MatmulOp([out.type], [lhs, rhs], [out], indexing_maps=maps)
    linalg.fill_builtin_region(op.operation)
    if role is not None:
        op.operation.attributes[ATTR_ROLE] = ir.StringAttr.get(role)
    return op.result


def emit_reduce_add(
    inp: ir.Value, init: ir.Value, dims: Sequence[int], *, role: Optional[str] = None
) -> ir.Value:
    elem = ir.RankedTensorType(init.type).element_type
    red = linalg.ReduceOp([init.type], [inp], [init], list(dims))
    if role is not None:
        red.attributes[ATTR_ROLE] = ir.StringAttr.get(role)
    blk = red.regions[0].blocks.append(elem, elem)
    with ir.InsertionPoint(blk):
        linalg.YieldOp([arith.AddFOp(*blk.arguments).result])
    return red.results[0]


# ---------------------------------------------------------------------------
# Tensor Subset & SCF Control-Flow Helpers
# ---------------------------------------------------------------------------
def _split_dims(specs: Sequence[DimSpec]) -> Tuple[List[ir.Value], List[int]]:
    dyn: List[ir.Value] = []
    stat: List[int] = []
    for s in specs:
        if isinstance(s, int):
            stat.append(s)
        else:
            dyn.append(s)
            stat.append(DYN)
    return dyn, stat


def extract_slice(
    src: ir.Value,
    offsets: Sequence[DimSpec],
    sizes: Sequence[DimSpec],
    result_type: ir.RankedTensorType,
) -> ir.Value:
    d_off, s_off = _split_dims(offsets)
    d_sz, s_sz = _split_dims(sizes)
    return tensor.ExtractSliceOp(
        result_type, src, d_off, d_sz, [], s_off, s_sz, [1] * len(offsets)
    ).result


def insert_slice(
    src: ir.Value,
    dst: ir.Value,
    offsets: Sequence[DimSpec],
    sizes: Sequence[DimSpec],
) -> ir.Value:
    d_off, s_off = _split_dims(offsets)
    d_sz, s_sz = _split_dims(sizes)
    return tensor.InsertSliceOp(
        src, dst, d_off, d_sz, [], s_off, s_sz, [1] * len(offsets)
    ).result


def pad_1d(
    src: ir.Value, high: DimSpec, pad_val: ir.Value, result_type: ir.RankedTensorType
) -> ir.Value:
    d_hi, s_hi = _split_dims([high])
    op = tensor.PadOp(result_type, src, [], d_hi, [0], s_hi)
    with ir.InsertionPoint(op.regions[0].blocks.append(index())):
        tensor.YieldOp(pad_val)
    return op.result


def emit_for(
    lb: ir.Value,
    ub: ir.Value,
    step: ir.Value,
    iter_args: Sequence[ir.Value],
    body_fn: Callable,
) -> List[ir.Value]:
    op = scf.ForOp(lb, ub, step, list(iter_args))
    with ir.InsertionPoint(op.body):
        yielded = body_fn(op.induction_variable, *op.inner_iter_args)
        if not iter_args or yielded is None:
            scf.YieldOp([])
        else:
            scf.YieldOp([yielded] if isinstance(yielded, ir.Value) else list(yielded))
    return list(op.results)


def emit_1d_vec_loop(
    n: ir.Value,
    tw: int,
    vec_body: Callable[[ir.Value], None],
    scalar_body: Callable[[ir.Value], None],
) -> None:
    """Emit a dynamic-length 1D loop: `tw`-wide vector main loop + scalar tail."""
    c0, c1, ctw = c_index(0), c_index(1), c_index(tw)
    n_vec = arith.MulIOp(arith.DivSIOp(n, ctw).result, ctw).result
    emit_for(c0, n_vec, ctw, [], vec_body)
    emit_for(n_vec, n, c1, [], scalar_body)


class VecCtx:
    """Unified vector/scalar emitter for `direct` 1D kernels (width > 1 or 1)."""

    _INTER_4 = (0, 4, 1, 5, 2, 6, 3, 7)
    _DEINT_RE = (0, 2, 4, 6)
    _DEINT_IM = (1, 3, 5, 7)

    def __init__(self, width: int) -> None:
        self.width = width

    def load(self, buf: ir.Value, i: ir.Value) -> ir.Value:
        if self.width > 1:
            return vector.LoadOp(vec_t(self.width), buf, [i]).result
        return memref.LoadOp(buf, [i]).result

    def store(self, val: ir.Value, buf: ir.Value, i: ir.Value) -> None:
        if self.width > 1:
            vector.StoreOp(val, buf, [i])
        else:
            memref.StoreOp(val, buf, [i])

    def splat(self, scalar: ir.Value) -> ir.Value:
        return vector.SplatOp(vec_t(self.width), scalar).result if self.width > 1 else scalar

    def load_c2(self, buf: ir.Value, i: ir.Value) -> Tuple[ir.Value, ir.Value]:
        i2 = arith.MulIOp(i, c_index(2)).result
        if self.width == 4:
            z = vector.LoadOp(vec_t(8), buf, [i2]).result
            return vshuffle(z, z, self._DEINT_RE), vshuffle(z, z, self._DEINT_IM)
        assert self.width == 1
        return (
            memref.LoadOp(buf, [i2]).result,
            memref.LoadOp(buf, [arith.AddIOp(i2, c_index(1)).result]).result,
        )

    def store_c2(
        self, re: ir.Value, im: ir.Value, buf: ir.Value, i: ir.Value, *, accum: bool = False
    ) -> None:
        i2 = arith.MulIOp(i, c_index(2)).result
        if self.width == 4:
            z = vshuffle(re, im, self._INTER_4)
            if accum:
                z = arith.AddFOp(vector.LoadOp(vec_t(8), buf, [i2]).result, z).result
            vector.StoreOp(z, buf, [i2])
        else:
            assert self.width == 1
            i2p1 = arith.AddIOp(i2, c_index(1)).result
            if accum:
                re = arith.AddFOp(memref.LoadOp(buf, [i2]).result, re).result
                im = arith.AddFOp(memref.LoadOp(buf, [i2p1]).result, im).result
            memref.StoreOp(re, buf, [i2])
            memref.StoreOp(im, buf, [i2p1])


def emit_1d_vec_kernel(
    n: ir.Value, tw: int, body: Callable[[VecCtx, ir.Value], None]
) -> None:
    """Emit a 1D vector+scalar-tail kernel from a single unified `body(ctx, i)`."""
    emit_1d_vec_loop(n, tw, lambda i: body(VecCtx(tw), i), lambda i: body(VecCtx(1), i))


def emit_1d_vec_reduce(
    n: ir.Value, tw: int, body: Callable[[VecCtx, ir.Value], ir.Value]
) -> ir.Value:
    """Emit a 1D vector+scalar-tail sum-reduction kernel from a single `body(ctx, i)`."""
    c0, c1, ctw = c_index(0), c_index(1), c_index(tw)
    n_vec = arith.MulIOp(arith.DivSIOp(n, ctw).result, ctw).result
    vctx, sctx = VecCtx(tw), VecCtx(1)
    v_sum = emit_for(
        c0, n_vec, ctw, [vctx.splat(c_f64(0.0))],
        lambda i, acc: [arith.AddFOp(acc, body(vctx, i)).result],
    )[0]
    s0 = vector.ReductionOp(f64(), vector.CombiningKind.ADD, v_sum).result
    return emit_for(
        n_vec, n, c1, [s0],
        lambda i, acc: [arith.AddFOp(acc, body(sctx, i)).result],
    )[0]


def subview_1d(buf: ir.Value, offset: ir.Value, size: int, elem: Optional[ir.Type] = None) -> ir.Value:
    """Zero-copy 1D `memref.subview` of `[size]` elements at dynamic `offset`."""
    ety = f64() if elem is None else elem
    res_ty = ir.MemRefType.get([size], ety, ir.StridedLayoutAttr.get(DYN, [1]))
    return memref.SubViewOp(
        res_ty, buf, [offset], [], [], [DYN], [size], [1]
    ).result


def to_tensor_restrict(sv: ir.Value, *, writable: bool = False) -> ir.Value:
    """Wrap a 1D memref/subview as a `restrict` tensor for zero-alloc `tile64` calls."""
    mty = ir.MemRefType(sv.type)
    tty = ir.RankedTensorType.get(list(mty.shape), mty.element_type)
    return bufferization.ToTensorOp(tty, sv, restrict=True, writable=writable).result


def materialize_in_dest(t_val: ir.Value, dst_memref: ir.Value) -> None:
    """Write a tensor result back into a `writable` memref in-place (no duplicate `restrict`)."""
    bufferization.MaterializeInDestinationOp(None, t_val, dst_memref, writable=True)


def call_tile64(
    tile_fn: str,
    in_bufs: Sequence[ir.Value],
    extra_args: Sequence[ir.Value],
    out_bufs: Sequence[ir.Value],
    *,
    lead_args: Sequence[ir.Value] = (),
    mid_tensors: Sequence[ir.Value] = (),
) -> None:
    """Invoke a staged `tile64` tensor kernel in place on 1D memref buffers (0 heap/stack temporaries).

    Call operands: `lead_args, ins, mid_tensors, extra_args, outs`. `mid_tensors` are already
    tensor-valued inputs (e.g. results threaded from a previous tile call), passed through
    without a second `restrict` view of their backing buffers.
    """
    t_ins = [to_tensor_restrict(b, writable=False) for b in in_bufs] + list(mid_tensors)
    t_outs = [to_tensor_restrict(b, writable=True) for b in out_bufs]
    res_tys = [o.type for o in t_outs]
    res = func.CallOp(res_tys, tile_fn, list(lead_args) + t_ins + list(extra_args) + t_outs).results
    for r, dst in zip(res, out_bufs):
        materialize_in_dest(r, dst)


def emit_dyn_chunk_driver(
    n: ir.Value,
    tile: int,
    tile_body: Callable,
    *,
    iter_args: Sequence[ir.Value] = (),
    tail_block: Optional[Callable] = None,
    tail_scalar: Optional[Callable] = None,
) -> List[ir.Value]:
    """Emit a dynamic-length chunked driver: `step=tile` main loop + block/scalar tail."""
    c0, c1, ct = c_index(0), c_index(1), c_index(tile)
    n_vec = arith.MulIOp(arith.DivSIOp(n, ct).result, ct).result
    res = emit_for(c0, n_vec, ct, iter_args, tile_body)
    if tail_block is not None:
        rem = arith.SubIOp(n, n_vec).result
        has_rem = arith.CmpIOp(arith.CmpIPredicate.sgt, rem, c0).result
        if iter_args:
            res = emit_if(has_rem, [v.type for v in res], lambda: tail_block(n_vec, rem, *res), lambda: list(res))
        else:
            emit_if(has_rem, [], lambda: tail_block(n_vec, rem))
    elif tail_scalar is not None:
        res = emit_for(n_vec, n, c1, res, tail_scalar)
    return res


def emit_if(
    cond: ir.Value,
    res_types: Sequence[ir.Type],
    then_fn: Callable,
    else_fn: Optional[Callable] = None,
) -> List[ir.Value]:
    has_else = else_fn is not None
    op = scf.IfOp(cond, list(res_types), hasElse=has_else)
    with ir.InsertionPoint(op.then_block):
        val = then_fn()
        scf.YieldOp([] if (not res_types or val is None) else ([val] if isinstance(val, ir.Value) else list(val)))
    if has_else:
        assert else_fn is not None
        with ir.InsertionPoint(op.else_block):
            val = else_fn()
            scf.YieldOp([] if (not res_types or val is None) else ([val] if isinstance(val, ir.Value) else list(val)))
    return list(op.results)


def emit_while(
    inits: Sequence[ir.Value], before_fn: Callable, after_fn: Callable
) -> List[ir.Value]:
    tys = [v.type for v in inits]
    op = scf.WhileOp(tys, list(inits))
    b_blk = op.before.blocks.append(*tys)
    with ir.InsertionPoint(b_blk):
        cond, forwarded = before_fn(*b_blk.arguments)
        scf.ConditionOp(cond, list(forwarded))
    a_blk = op.after.blocks.append(*tys)
    with ir.InsertionPoint(a_blk):
        scf.YieldOp(list(after_fn(*a_blk.arguments)))
    return list(op.results)


def emit_interleave_2ch(
    re: ir.Value,
    im: ir.Value,
    dst: ir.Value,
    c0: ir.Value,
    *,
    accum: bool = False,
    role: str = "mem_consumer",
) -> ir.Value:
    """Interleave two 1D channels `(re, im)` into a 2D `tensor<Nx2xf64>` (overwrite or accum)."""
    def _body(vr: ir.Value, vi: ir.Value, cur: ir.Value) -> ir.Value:
        is0 = arith.CmpIOp(arith.CmpIPredicate.eq, linalg.IndexOp(1).result, c0).result
        val = arith.SelectOp(is0, vr, vi).result
        return arith.AddFOp(cur, val).result if accum else val

    return emit_generic(
        [re, im],
        [dst],
        [map_proj(2, [0]), map_proj(2, [0]), map_id(2)],
        ["parallel", "parallel"],
        _body,
        role=role,
    )[0]


def run_generator_cli(description: str, builders: Dict[str, Callable[[], None]]) -> None:
    """Standalone `.mlir` emitter CLI for inspecting individual payload modules."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--payload", default="all", choices=["all", *builders.keys()])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = list(builders.keys()) if args.payload == "all" else [args.payload]
    for name in names:
        with build_module() as mod:
            builders[name]()
        (args.out_dir / f"{name}.mlir").write_text(str(mod))
