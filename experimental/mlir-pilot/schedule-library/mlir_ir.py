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
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import mlir.ir as ir
from mlir.dialects import arith, func, linalg, scf, tensor

DYN = ir.ShapedType.get_dynamic_size()
CONTRACT = arith.FastMathFlags.contract

ATTR_PATTERN = "pilot.pattern"
ATTR_ROLE = "pilot.role"
ATTR_NC = "pilot.nc"

DimSpec = Union[int, ir.Value]
ArgSpec = Union[ir.Type, Tuple[ir.Type, Dict[str, ir.Attribute]]]


# ---------------------------------------------------------------------------
# Type, Attribute, Map, and Scalar Constant Helpers
# ---------------------------------------------------------------------------
def f64() -> ir.Type:
    return ir.F64Type.get()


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
):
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
        scf.YieldOp([yielded] if isinstance(yielded, ir.Value) else list(yielded))
    return list(op.results)


def emit_if(
    cond: ir.Value,
    res_types: Sequence[ir.Type],
    then_fn: Callable,
    else_fn: Callable,
) -> List[ir.Value]:
    op = scf.IfOp(cond, list(res_types), hasElse=True)
    for blk, fn in ((op.then_block, then_fn), (op.else_block, else_fn)):
        with ir.InsertionPoint(blk):
            val = fn()
            scf.YieldOp([val] if isinstance(val, ir.Value) else list(val))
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
