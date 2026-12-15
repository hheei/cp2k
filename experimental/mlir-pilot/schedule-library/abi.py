"""Internal C ABI header generation and zero-overhead LLVM IR alias helpers.

Derives C prototypes and LLVM alias declarations directly from verified MLIR IR
(`func.func` / `llvm.func`) and `registry.py`, avoiding duplicated manual ABI tables
or external schema files while preserving CP2K's `use-bare-ptr-memref-call-conv=1` ABI.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import mlir.ir as ir

from registry import CORE_PPL_BATCH, GRID_MC_STRIDE, OT_DIIS_MAX_M, PRODUCTION_PAYLOADS, TILE, VDW_NQS


def _scalar_c_type(ty: ir.Type) -> str:
    if ir.F64Type.isinstance(ty):
        return "double"
    if ir.F32Type.isinstance(ty):
        return "float"
    if ir.IndexType.isinstance(ty):
        return "int64_t"
    if ir.IntegerType.isinstance(ty):
        width = ir.IntegerType(ty).width
        if width in (8, 16, 32, 64):
            return f"int{width}_t"
    raise TypeError(f"Unsupported scalar C ABI type: {ty}")


_LLVM_TOK_TO_IR: Dict[str, str] = {
    "void": "void",
    "!llvm.void": "void",
    "ptr": "ptr",
    "!llvm.ptr": "ptr",
    "f64": "double",
    "f32": "float",
    "i1": "i1",
    "i8": "i8",
    "i16": "i16",
    "i32": "i32",
    "i64": "i64",
}


def _llvm_tok_to_ir_str(tok: str) -> str:
    if tok in _LLVM_TOK_TO_IR:
        return _LLVM_TOK_TO_IR[tok]
    raise TypeError(f"Unsupported LLVM dialect type token for alias emission: {tok!r}")


def _is_tensor_arg_mutable(fn_op: ir.Operation, arg_idx: int, arg_val: ir.Value) -> bool:
    """Determine if a `RankedTensorType` function argument is written in-place."""
    if "arg_attrs" in fn_op.attributes:
        arg_dict = ir.DictAttr(ir.ArrayAttr(fn_op.attributes["arg_attrs"])[arg_idx])
        if "bufferization.writable" in arg_dict:
            if ir.BoolAttr(arg_dict["bufferization.writable"]).value:
                return True

    # Trace SSA uses through scf.for/scf.while iter_args to detect DPS/insert destinations.
    worklist: List[ir.Value] = [arg_val]
    visited: set[ir.Value] = set()
    while worklist:
        val = worklist.pop()
        if val in visited:
            continue
        visited.add(val)
        for use in val.uses:
            owner = use.owner
            name = owner.name
            op_num = use.operand_number
            if name in ("tensor.insert", "tensor.insert_slice") and op_num == 1:
                return True
            if name.startswith("linalg.") and "operandSegmentSizes" in owner.attributes:
                seg = list(ir.DenseI32ArrayAttr(owner.attributes["operandSegmentSizes"]))
                if op_num >= seg[0]:
                    return True
            if name == "scf.for" and op_num >= 3:
                iter_idx = op_num - 3
                blk = owner.regions[0].blocks[0]
                worklist.append(blk.arguments[1 + iter_idx])
            elif name == "scf.while":
                b_blk = owner.regions[0].blocks[0]
                a_blk = owner.regions[1].blocks[0]
                worklist.append(b_blk.arguments[op_num])
                if op_num < len(a_blk.arguments):
                    worklist.append(a_blk.arguments[op_num])
    return False


def infer_c_abi_decls(
    mod: ir.Module, abi_aliases: Sequence[Tuple[str, str]] = ()
) -> List[str]:
    """Infer exact C ABI prototypes under `use-bare-ptr-memref-call-conv=1` from `func.func` ops."""
    decls: List[str] = []
    by_name: Dict[str, Tuple[str, str]] = {}

    for op in mod.body.operations:
        if op.operation.name != "func.func":
            continue
        fn_name = ir.StringAttr(op.attributes["sym_name"]).value
        fty = ir.FunctionType(ir.TypeAttr(op.attributes["function_type"]).value)
        entry = op.regions[0].blocks[0]

        scalar_results = [r for r in fty.results if not ir.RankedTensorType.isinstance(r)]
        if len(scalar_results) > 1:
            raise ValueError(f"Unsupported multi-scalar return in @{fn_name}: {scalar_results}")
        ret_c = _scalar_c_type(scalar_results[0]) if scalar_results else "void"

        params: List[str] = []
        for idx, (arg_ty, arg_val) in enumerate(zip(fty.inputs, entry.arguments)):
            if ir.RankedTensorType.isinstance(arg_ty):
                elem_c = _scalar_c_type(ir.RankedTensorType(arg_ty).element_type)
                is_mut = _is_tensor_arg_mutable(op.operation, idx, arg_val)
                params.append(f"{elem_c} *" if is_mut else f"const {elem_c} *")
            else:
                params.append(_scalar_c_type(arg_ty))

        param_str = ", ".join(params) if params else "void"
        by_name[fn_name] = (ret_c, param_str)
        decls.append(f"{ret_c} {fn_name}({param_str});")

    for alias_name, canonical_name in abi_aliases:
        if canonical_name not in by_name:
            raise KeyError(
                f"ABI alias '{alias_name}' references missing canonical function '{canonical_name}'."
            )
        ret_c, param_str = by_name[canonical_name]
        decls.append(
            f"{ret_c} {alias_name}({param_str}); /* compatibility alias -> {canonical_name} */"
        )

    return decls


def format_llvm_ir_aliases(
    llvm_mod: ir.Module, abi_aliases: Sequence[Tuple[str, str]]
) -> str:
    """Emit typed LLVM IR global function alias lines for `abi_aliases` from lowered `llvm.func` ops."""
    if not abi_aliases:
        return ""

    fn_sigs: Dict[str, str] = {}
    for op in llvm_mod.body.operations:
        if op.operation.name != "llvm.func" or len(op.regions[0].blocks) == 0:
            continue
        sym = ir.StringAttr(op.attributes["sym_name"]).value
        ft = ir.TypeAttr(op.attributes["function_type"]).value
        # Parse `!llvm.func<ret (a0, a1, ...)>` structurally via MLIR type string:
        s = str(ft)
        assert s.startswith("!llvm.func<") and s.endswith(">"), f"Unexpected llvm.func type: {s}"
        inner = s[len("!llvm.func<") : -1]
        lparen = inner.index("(")
        rparen = inner.rindex(")")
        ret_s = inner[:lparen].strip()
        args_s = inner[lparen + 1 : rparen].strip()
        ret_ll = _llvm_tok_to_ir_str(ret_s)
        arg_ll = (
            ", ".join(_llvm_tok_to_ir_str(tok.strip()) for tok in args_s.split(","))
            if args_s
            else ""
        )
        fn_sigs[sym] = f"{ret_ll} ({arg_ll})"

    lines: List[str] = ["", "; Zero-overhead external C ABI compatibility aliases"]
    for alias_name, canonical_name in abi_aliases:
        if canonical_name not in fn_sigs:
            raise KeyError(
                f"LLVM alias '{alias_name}' references missing lowered function '@{canonical_name}'."
            )
        lines.append(f"@{alias_name} = alias {fn_sigs[canonical_name]}, ptr @{canonical_name}")
    return "\n".join(lines) + "\n"


def generate_abi_header(target_name: str = "x86_avx512") -> str:
    """Generate the unified internal C ABI header for all production MLIR kernels."""
    from mlir_ir import create_module_in_context
    from schedules import TARGETS

    tgt = TARGETS[target_name]
    lines: List[str] = [
        "/* AUTO-GENERATED by schedule-library/compile_mlir.py abi-header -- DO NOT EDIT BY HAND. */",
        "/* Derived directly from registry.py + verified MLIR Python IR (use-bare-ptr-memref-call-conv=1). */",
        "#ifndef CP2K_MLIR_KERNELS_ABI_H",
        "#define CP2K_MLIR_KERNELS_ABI_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define CP2K_MLIR_TILE {TILE}",
        f"#define CP2K_MLIR_VDW_NQS {VDW_NQS}",
        f"#define CP2K_MLIR_GRID_MC_STRIDE {GRID_MC_STRIDE}",
        f"#define CP2K_MLIR_OT_DIIS_MAX_M {OT_DIIS_MAX_M}",
        f"#define CP2K_MLIR_CORE_PPL_BATCH {CORE_PPL_BATCH}",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
    ]

    with ir.Context(), ir.Location.unknown():
        for spec in PRODUCTION_PAYLOADS:
            mod = create_module_in_context(lambda s=spec: s.build(tgt))
            lines.append("")
            lines.append(f"/* --- {spec.name} ({spec.obj_name}) --- */")
            lines.extend(infer_c_abi_decls(mod, spec.abi_aliases))

    lines.extend([
        "",
        "#ifdef __cplusplus",
        "}",
        "#endif",
        "",
        "#endif /* CP2K_MLIR_KERNELS_ABI_H */",
        "",
    ])
    return "\n".join(lines)
