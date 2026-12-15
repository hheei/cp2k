#!/usr/bin/env python3
"""Unified MLIR Python AOT compiler, multi-target verifier, and CMake manifest CLI.

Runs in-process IR construction, explicit schedule-contract validation, Transform Dialect
scheduling, PassManager bufferization & LLVM/NVVM lowering, structural IR auditing
(0 `memref.alloc`), and coherent LLVM 20 backend codegen (`mlir-translate` -> `opt` -> `llc`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Dict, List, Optional

LIB_DIR = Path(__file__).resolve().parent
GEN_DIR = LIB_DIR / "generators"
PAYLOADS_DIR = LIB_DIR / "payloads"
for _p in (str(LIB_DIR), str(GEN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from registry import (
    ABI_HEADER_NAME,
    PAYLOAD_BY_NAME,
    PRODUCTION_PAYLOADS,
    VERIFY_PAYLOADS,
    cmake_manifest,
    verify_registry,
)
from toolchain import PORTABLE_TARGET_MCPU, Toolchain, discover_toolchain, resolve_target_and_mcpu


def count_ops(mod, op_name: str) -> int:
    import mlir.ir as ir

    count = 0

    def _visit(op: ir.Operation) -> ir.WalkResult:
        nonlocal count
        if op.operation.name == op_name:
            count += 1
        return ir.WalkResult.ADVANCE

    mod.operation.walk(_visit)
    return count


def extract_gpu_device_module(mod):
    """Structurally extract all `gpu.module` bodies into a verified LLVM-dialect module."""
    import mlir.ir as ir

    dev_mod = ir.Module.create()
    seen: set[str] = set()
    n_mods = 0
    with ir.InsertionPoint(dev_mod.body):
        for op in mod.body.operations:
            if op.operation.name != "gpu.module":
                continue
            n_mods += 1
            for inner in op.regions[0].blocks[0].operations:
                if inner.operation.name == "gpu.module_end":
                    continue
                if inner.operation.name == "llvm.func" and len(inner.regions[0].blocks) == 0:
                    sym = str(inner.attributes["sym_name"])
                    if sym in seen:
                        continue
                    seen.add(sym)
                inner.operation.clone()
    if n_mods == 0:
        raise RuntimeError("No gpu.module found after GPU outlining!")
    assert dev_mod.operation.verify(), f"Invalid extracted GPU device module:\n{dev_mod}"
    return dev_mod


def _run(cmd: List[str], env: Dict[str, str], *, verbose: bool = False) -> None:
    if verbose:
        print(f"  [cmd] {' '.join(cmd)}", file=sys.stderr, flush=True)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if verbose and res.stderr.strip():
        print(res.stderr.rstrip(), file=sys.stderr, flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr.strip()}")


@dataclass(frozen=True)
class CompileResult:
    payload: str
    pipeline: str
    target: str
    allocs: int
    mallocs: int
    asm_lines: int
    vec_hits: int
    gpu_entries: int = 0
    gpu_fp64_ops: int = 0


def compile_one(
    payload_name: str,
    target_name: str,
    out_dir: Path,
    *,
    mcpu: Optional[str] = None,
    emit_obj: bool = False,
    obj_dir: Optional[Path] = None,
    dump_ir: bool = True,
    verbose: bool = False,
) -> CompileResult:
    import mlir.ir as ir
    from mlir.dialects.transform import interpreter as tinterp
    from mlir.passmanager import PassManager
    from mlir_ir import create_module_in_context
    from schedules import (
        CPU_BUFFER_ELIM_PIPELINE,
        GPU_OUTLINE_TO_NVVM_PIPELINE,
        TARGETS,
        build_schedule_module,
        cpu_llvm_lowering_pipeline,
        validate_payload_contract,
    )

    spec = PAYLOAD_BY_NAME[payload_name]
    tgt = TARGETS[target_name]
    tc: Toolchain = discover_toolchain()
    env = tc.env()
    out_dir.mkdir(parents=True, exist_ok=True)
    active_pipeline = spec.cpu_pipeline if tgt.kind == "cpu" else spec.gpu_pipeline

    if verbose:
        print(
            f"[compile] {payload_name} | target={target_name} | pipeline={active_pipeline} | "
            f"toolchain={tc.prefix_label}",
            file=sys.stderr,
            flush=True,
        )

    with ir.Context(), ir.Location.unknown():
        if spec.is_programmatic:
            mod = create_module_in_context(lambda: spec.build(tgt))
        else:
            assert spec.fixture_path is not None
            mod = ir.Module.parse(spec.fixture_path.read_text())
        assert mod.operation.verify()
        validate_payload_contract(mod, active_pipeline)
        if dump_ir:
            (out_dir / "00_input.mlir").write_text(str(mod))

        if tgt.kind == "cpu":
            pipeline = spec.cpu_pipeline
            smod, seqs = build_schedule_module(pipeline, tgt)
            tinterp.apply_named_sequence(mod, seqs["stage1_fuse_and_tile"], smod)
            PassManager.parse("builtin.module(canonicalize,cse)").run(mod.operation)
            if dump_ir:
                (out_dir / "01_tiled.mlir").write_text(str(mod))

            tinterp.apply_named_sequence(mod, seqs["stage2_vectorize"], smod)
            PassManager.parse("builtin.module(loop-invariant-subset-hoisting,canonicalize,cse)").run(
                mod.operation
            )
            tinterp.apply_named_sequence(mod, seqs["stage3_post_hoist"], smod)
            PassManager.parse("builtin.module(canonicalize,cse)").run(mod.operation)
            if dump_ir:
                (out_dir / "02_vec.mlir").write_text(str(mod))

            PassManager.parse(CPU_BUFFER_ELIM_PIPELINE).run(mod.operation)
            if dump_ir:
                (out_dir / "03_buf.mlir").write_text(str(mod))
            allocs = count_ops(mod, "memref.alloc")
            if allocs != 0:
                raise RuntimeError(
                    f"Unexpected memref.alloc ({allocs}) in {payload_name}/{target_name}"
                )

            PassManager.parse(cpu_llvm_lowering_pipeline(tgt)).run(mod.operation)
            assert mod.operation.verify()
            llvm_mlir = out_dir / "04_llvm.mlir"
            llvm_mlir.write_text(str(mod))
        else:
            pipeline, allocs = "gpu_fused_compute", 0
            smod, seqs = build_schedule_module(spec.gpu_pipeline, tgt)
            tinterp.apply_named_sequence(mod, seqs["stage1_gpu"], smod)
            PassManager.parse(GPU_OUTLINE_TO_NVVM_PIPELINE).run(mod.operation)
            if dump_ir:
                (out_dir / "04_nvvm.mlir").write_text(str(mod))
            llvm_mlir = out_dir / "04_kernel_only.mlir"
            llvm_mlir.write_text(str(extract_gpu_device_module(mod)))

    raw_ll = out_dir / "05_raw.ll"
    opt_ll = out_dir / "05_opt.ll"
    asm_path = out_dir / ("06_native.s" if emit_obj else f"06_out.{tgt.asm_ext}")
    eff_mcpu = mcpu if mcpu else None
    _run([tc.mlir_translate, "--mlir-to-llvmir", str(llvm_mlir), "-o", str(raw_ll)], env, verbose=verbose)
    _run([tc.opt, *tgt.opt_flags(eff_mcpu), "-S", str(raw_ll), "-o", str(opt_ll)], env, verbose=verbose)
    _run([tc.llc, *tgt.llc_flags(eff_mcpu, obj=False), str(opt_ll), "-o", str(asm_path)], env, verbose=verbose)

    mallocs = len(re.findall(r"\bmalloc\b|\bmemrefCopy\b", opt_ll.read_text()))
    if tgt.kind == "cpu" and mallocs != 0:
        raise RuntimeError(f"Unexpected malloc/memrefCopy ({mallocs}) in {opt_ll}")
    if emit_obj:
        assert spec.obj_name is not None
        out_obj = (obj_dir or out_dir.parent) / spec.obj_name
        _run([tc.llc, *tgt.llc_flags(eff_mcpu, obj=True), str(opt_ll), "-o", str(out_obj)], env, verbose=verbose)

    asm_txt = asm_path.read_text()
    asm_lines = asm_txt.count("\n")
    if tgt.kind == "cpu":
        vec_hits = len(re.findall(tgt.verify_regex, asm_txt))
        if vec_hits == 0:
            raise RuntimeError(f"Zero target SIMD instructions matched in {asm_path}")
        return CompileResult(payload_name, pipeline, target_name, allocs, mallocs, asm_lines, vec_hits)

    entries = len(re.findall(r"\.visible \.entry", asm_txt))
    fp64_ops = len(re.findall(r"fma\.rn\.f64|add\.(?:rn\.)?f64|mul\.(?:rn\.)?f64", asm_txt))
    if entries == 0 or fp64_ops == 0:
        raise RuntimeError(f"Invalid PTX output in {asm_path}: entries={entries} fp64_ops={fp64_ops}")
    return CompileResult(payload_name, pipeline, target_name, 0, 0, asm_lines, entries, entries, fp64_ops)


def _worker(task: tuple) -> CompileResult:
    try:
        return compile_one(
            task[0],
            task[1],
            Path(task[2]),
            mcpu=task[3],
            emit_obj=task[4],
            obj_dir=Path(task[5]) if task[5] else None,
            dump_ir=task[6],
            verbose=task[7],
        )
    except (RuntimeError, ValueError, KeyError, FileNotFoundError, TypeError):
        raise
    except Exception as exc:  # Avoid unpicklable MLIRError across spawn workers
        raise RuntimeError(f"{task[0]}/{task[1]}: {type(exc).__name__}: {exc}") from None


def _run_tasks(tasks: List[tuple], jobs: int) -> List[CompileResult]:
    if jobs == 1:
        return [_worker(t) for t in tasks]
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(tasks)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        return list(pool.map(_worker, tasks))


def _print_toolchain_banner(tc: Toolchain) -> None:
    print(
        f"[toolchain] prefix={tc.prefix_label} ({tc.version_summary()})\n"
        f"  mlir-translate : {tc.mlir_translate}\n"
        f"  opt            : {tc.opt}\n"
        f"  llc            : {tc.llc}",
        file=sys.stderr,
        flush=True,
    )


def cmd_build(args: argparse.Namespace) -> None:
    verify_registry()
    tc = discover_toolchain()
    eff_target, eff_mcpu = resolve_target_and_mcpu(args.target, args.mcpu)
    if args.verbose:
        _print_toolchain_banner(tc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            p.name,
            eff_target,
            str(args.out_dir / p.name),
            eff_mcpu,
            True,
            str(args.out_dir),
            not args.no_dump_ir,
            args.verbose,
        )
        for p in PRODUCTION_PAYLOADS
    ]
    results = _run_tasks(tasks, args.jobs)
    from abi import generate_abi_header

    abi_header_path = args.out_dir / ABI_HEADER_NAME
    abi_header_path.write_text(generate_abi_header(eff_target))
    objs = ", ".join(p.obj_name for p in PRODUCTION_PAYLOADS if p.obj_name)
    mcpu_label = eff_mcpu or PORTABLE_TARGET_MCPU.get(eff_target) or "portable"
    target_label = f"{eff_target} (auto)" if args.target == "auto" else eff_target
    print(
        f"Built MLIR Python AOT objects in {args.out_dir} "
        f"(target={target_label}, mcpu={mcpu_label}, toolchain={tc.prefix_label}, "
        f"{len(results)} modules + {ABI_HEADER_NAME}, 0 allocs): {objs}"
    )


def cmd_verify(args: argparse.Namespace) -> None:
    verify_registry()
    tc = discover_toolchain()
    if args.verbose:
        _print_toolchain_banner(tc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (
            p.name,
            t,
            str(args.out_dir / f"{p.name}__{'gpu_fused_compute' if t == 'nvidia_gpu' else p.cpu_pipeline}__{t}"),
            None,
            False,
            None,
            True,
            args.verbose,
        )
        for p in VERIFY_PAYLOADS
        for t in ("x86_avx512", "x86_avx2", "arm_sve", "nvidia_gpu")
    ]
    print(
        f"=== Reusable MLIR Python Schedule Library Verification Matrix "
        f"({len(VERIFY_PAYLOADS)} Payloads x 4 Targets = {len(tasks)} Compilations, "
        f"toolchain={tc.prefix_label}) ==="
    )
    for r in _run_tasks(tasks, args.jobs):
        if r.target == "nvidia_gpu":
            print(
                f"[PASS] {r.payload:<22s} | {r.pipeline:<18s} | {r.target:<10s} | "
                f"entries={r.gpu_entries} | fp64_ops={r.gpu_fp64_ops:2d} | ptx={r.asm_lines:4d} LOC"
            )
        else:
            print(
                f"[PASS] {r.payload:<22s} | {r.pipeline:<18s} | {r.target:<10s} | "
                f"allocs={r.allocs} | malloc={r.mallocs} | asm={r.asm_lines:4d} LOC | "
                f"target_SIMD_insns={r.vec_hits}"
            )


def cmd_manifest(args: argparse.Namespace) -> None:
    verify_registry()
    objs, deps, abi_header = cmake_manifest(args.ir_dir)
    for p in objs:
        print(f"OBJ:{p}")
    for p in deps:
        print(f"DEP:{p}")
    print(f"HEADER:{abi_header}")


def cmd_abi_header(args: argparse.Namespace) -> None:
    verify_registry()
    from abi import generate_abi_header

    eff_target, _ = resolve_target_and_mcpu(args.target, None)
    content = generate_abi_header(eff_target)
    if args.out is None:
        print(content, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(content)


def main() -> None:
    ap = argparse.ArgumentParser(description="CP2K MLIR Python AOT compiler and verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)
    dj = min(8, os.cpu_count() or 1)
    default_verify_dir = LIB_DIR.parent.parent / "tmp" / "mlir-verify"

    pb = sub.add_parser("build", help="AOT compile all production CP2K MLIR object files")
    pb.add_argument("--out-dir", type=Path, required=True)
    pb.add_argument("--target", default="auto", choices=["auto", "x86_avx512", "x86_avx2", "arm_sve"])
    pb.add_argument(
        "--mcpu",
        default="",
        help="Optional LLVM -mcpu override (empty = portable target ISA: x86-64-v4/x86-64-v3/+sve; e.g. native, znver5, sapphirerapids)",
    )
    pb.add_argument("--jobs", "-j", type=int, default=dj)
    pb.add_argument("--no-dump-ir", action="store_true")
    pb.add_argument("--verbose", "-v", action="store_true", help="Print toolchain, commands, and LLVM diagnostics")
    pb.set_defaults(func=cmd_build)

    pv = sub.add_parser("verify", help="Run full multi-target verification matrix")
    pv.add_argument("--out-dir", type=Path, default=default_verify_dir)
    pv.add_argument("--jobs", "-j", type=int, default=dj)
    pv.add_argument("--verbose", "-v", action="store_true", help="Print toolchain, commands, and LLVM diagnostics")
    pv.set_defaults(func=cmd_verify)

    pm = sub.add_parser("manifest", help="Emit CMake OBJS, DEPS, and ABI HEADER derived from registry.py")
    pm.add_argument("--ir-dir", type=Path, required=True)
    pm.set_defaults(func=cmd_manifest)

    pa = sub.add_parser("abi-header", help="Generate internal C ABI header for all production MLIR kernels")
    pa.add_argument("--out", type=Path, default=None, help="Output header path (defaults to stdout)")
    pa.add_argument("--target", default="auto", choices=["auto", "x86_avx512", "x86_avx2", "arm_sve"])
    pa.set_defaults(func=cmd_abi_header)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
