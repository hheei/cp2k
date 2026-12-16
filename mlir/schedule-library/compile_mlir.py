#!/usr/bin/env python3
"""Unified MLIR Python AOT compiler, multi-target verifier, and CMake manifest CLI.

Runs in-process IR construction, explicit schedule-contract validation, Transform Dialect
scheduling, PassManager bufferization & LLVM/NVVM/ROCDL lowering, structural IR auditing
(0 `memref.alloc`), and coherent LLVM 20 backend codegen (`mlir-translate` -> `opt` -> `llc`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional

LIB_DIR = Path(__file__).resolve().parent
GEN_DIR = LIB_DIR / "generators"
for _p in (str(LIB_DIR), str(GEN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from registry import (
    ABI_HEADER_NAME,
    PAYLOAD_BY_NAME,
    PRODUCTION_PAYLOADS,
    VERIFY_PAYLOADS,
    cmake_manifest,
    cmake_per_payload_manifest,
    verify_registry,
)
from toolchain import (
    ALL_TARGETS, CPU_TARGETS, GPU_TARGETS, PORTABLE_TARGET_MCPU, Toolchain, discover_toolchain,
    resolve_target_and_mcpu,
)

AOT_CACHE_SCHEMA = "cp2k-mlir-aot-v3"
GPU_FP64_REGEX = {
    "nvvm": r"fma\.rn\.f64|add\.(?:rn\.)?f64|mul\.(?:rn\.)?f64",
    "rocdl": r"v_(?:fma|fmac|add|mul)_f64",
}


def _write_text_if_changed(path: Path, content: str) -> bool:
    """Write UTF-8 text atomically only if content differs; preserves mtime when unchanged."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        try:
            if path.read_text(encoding="utf-8") == content:
                return False
        except OSError:
            pass
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
    return True


def _resolve_cache_dir(explicit: Optional[Path]) -> Optional[Path]:
    raw = str(explicit) if explicit is not None else os.environ.get("CP2K_MLIR_CACHE_DIR", "")
    raw = raw.strip()
    if not raw or raw.lower() in ("0", "off", "false", "none"):
        return None
    return Path(raw).expanduser()


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _compute_aot_cache_key(
    *,
    tc: Toolchain,
    payload_name: str,
    target_name: str,
    eff_mcpu: Optional[str],
    pipeline: str,
    input_mlir: str,
    schedule_mlir: str,
    lower_pipeline: str,
    buf_pipeline: str,
    opt_flags: List[str],
    llc_flags: List[str],
) -> str:
    h = hashlib.sha256()
    for part in (
        AOT_CACHE_SCHEMA,
        tc.identity_fingerprint(),
        payload_name,
        target_name,
        eff_mcpu or "",
        pipeline,
        buf_pipeline,
        lower_pipeline,
        " ".join(opt_flags),
        " ".join(llc_flags),
        input_mlir,
        schedule_mlir,
    ):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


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


def hoist_static_allocas(mod) -> int:
    """Hoist every static-shape `memref.alloca` to the head of its function's entry block; return
    the number of dynamic-size allocas left inside loops.

    After `inline` + bufferization, private tile kernels' scratch tensors become allocas nested in
    the dynamic-`n` wrappers' tile loops. LLVM lowers any alloca outside the leading entry-block
    run (even one in the MLIR entry block after an `scf.if`, once CFG-lowered) to a dynamic `%rsp`
    bump with no stackrestore: unbounded stack growth inside loops. A fresh alloca per iteration
    and one reused entry-block buffer are equivalent here (scratch is never live across iterations).
    """
    import mlir.ir as ir

    loops = ("scf.for", "scf.while", "scf.parallel", "scf.forall")
    leftovers = 0
    for fn in mod.body.operations:
        if fn.operation.name != "func.func" or not fn.regions[0].blocks:
            continue
        head = fn.regions[0].blocks[0].operations[0]
        allocas: List[ir.Operation] = []

        def _visit(op: ir.Operation) -> ir.WalkResult:
            if op.operation.name == "memref.alloca":
                allocas.append(op.operation)
            return ir.WalkResult.ADVANCE

        fn.operation.walk(_visit)
        for o in allocas:
            if len(o.operands) == 0:
                if o != head:
                    o.move_before(head)
                continue
            p = o.parent
            while p is not None and p.name != "func.func":
                leftovers += int(p.name in loops)
                p = p.parent
    return leftovers


def count_device_captured_host_allocs(mod) -> int:
    """Count host `memref.alloc/alloca` buffers (through view ops) passed to `gpu.launch_func`.

    Staging buffers must live inside the outlined kernels (per-thread registers); a host stack or
    heap scratch buffer captured by device code is invalid on discrete NVIDIA/AMD GPUs.
    """
    import mlir.ir as ir

    views = ("memref.subview", "memref.cast", "memref.reinterpret_cast", "memref.expand_shape",
             "memref.collapse_shape")
    captured: set = set()

    def _visit(op: ir.Operation) -> ir.WalkResult:
        o = op.operation
        if o.name != "gpu.launch_func":
            return ir.WalkResult.ADVANCE
        for v in o.operands:
            while isinstance(v.owner, ir.Operation) or hasattr(v.owner, "operation"):
                owner = v.owner.operation if hasattr(v.owner, "operation") else v.owner
                if owner.name in ("memref.alloc", "memref.alloca"):
                    captured.add(owner)
                    break
                if owner.name not in views:
                    break
                v = owner.operands[0]
        return ir.WalkResult.ADVANCE

    mod.operation.walk(_visit)
    return len(captured)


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
    cache_hit: bool = False


def compile_one(
    payload_name: str,
    target_name: str,
    out_dir: Path,
    *,
    mcpu: Optional[str] = None,
    emit_obj: bool = False,
    obj_dir: Optional[Path] = None,
    dump_ir: bool = True,
    verify_asm: bool = True,
    cache_dir: Optional[Path] = None,
    verbose: bool = False,
    toolchain: Optional[Toolchain] = None,
) -> CompileResult:
    import mlir.ir as ir
    from mlir.dialects.transform import interpreter as tinterp
    from mlir.passmanager import PassManager
    from mlir_ir import create_module_in_context
    from schedules import (
        CPU_BUFFER_ELIM_PIPELINE,
        TARGETS,
        build_schedule_module,
        cpu_llvm_lowering_pipeline,
        GPU_OUTLINE_PIPELINE,
        gpu_device_lowering_pipeline,
        validate_payload_contract,
    )

    spec = PAYLOAD_BY_NAME[payload_name]
    tgt = TARGETS[target_name]
    tc: Toolchain = toolchain if toolchain is not None else discover_toolchain()
    env = tc.env()
    out_dir.mkdir(parents=True, exist_ok=True)
    active_pipeline = spec.cpu_pipeline if tgt.kind == "cpu" else spec.gpu_pipeline
    eff_mcpu = mcpu if mcpu else None
    cache_obj: Optional[Path] = None
    out_obj: Optional[Path] = None
    if emit_obj:
        out_obj = (obj_dir or out_dir.parent) / spec.obj_name

    if verbose:
        print(
            f"[compile] {payload_name} | target={target_name} | pipeline={active_pipeline} | "
            f"toolchain={tc.prefix_label}",
            file=sys.stderr,
            flush=True,
        )

    with ir.Context(), ir.Location.unknown():
        mod = create_module_in_context(lambda: spec.build(tgt))
        assert mod.operation.verify()
        validate_payload_contract(mod, active_pipeline)

        if tgt.kind == "cpu":
            pipeline = spec.cpu_pipeline
            smod, seqs = build_schedule_module(pipeline, tgt)
            lower_pipe = cpu_llvm_lowering_pipeline(tgt)

            # Never share cached AOT objects across hosts for `-mcpu=native`: the string
            # 'native' does not uniquely identify target CPU ISA features across machines.
            allow_cache = (
                emit_obj
                and cache_dir is not None
                and out_obj is not None
                and not verify_asm
                and eff_mcpu != "native"
            )
            if allow_cache:
                key = _compute_aot_cache_key(
                    tc=tc,
                    payload_name=payload_name,
                    target_name=target_name,
                    eff_mcpu=eff_mcpu,
                    pipeline=pipeline,
                    input_mlir=str(mod),
                    schedule_mlir=str(smod),
                    lower_pipeline=lower_pipe,
                    buf_pipeline=CPU_BUFFER_ELIM_PIPELINE,
                    opt_flags=list(tgt.opt_flags(eff_mcpu)),
                    llc_flags=list(tgt.llc_flags(eff_mcpu, obj=True)),
                )
                cache_obj = cache_dir / key[:2] / f"{payload_name}_{key}.o"
                if cache_obj.is_file() and cache_obj.stat().st_size > 0:
                    _copy_atomic(cache_obj, out_obj)
                    if verbose:
                        print(f"  [cache hit] {payload_name} -> {cache_obj}", file=sys.stderr, flush=True)
                    return CompileResult(
                        payload_name, pipeline, target_name, 0, 0, 0, 0, cache_hit=True
                    )

            if dump_ir:
                (out_dir / "00_input.mlir").write_text(str(mod))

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
            in_loop_allocas = hoist_static_allocas(mod)
            if in_loop_allocas != 0:
                raise RuntimeError(
                    f"Dynamic-size memref.alloca ({in_loop_allocas}) left inside loops in {payload_name}/{target_name}"
                )
            if dump_ir:
                (out_dir / "03_buf.mlir").write_text(str(mod))
            allocs = count_ops(mod, "memref.alloc")
            if allocs != 0:
                raise RuntimeError(
                    f"Unexpected memref.alloc ({allocs}) in {payload_name}/{target_name}"
                )

            PassManager.parse(lower_pipe).run(mod.operation)
            assert mod.operation.verify()
            llvm_mlir = out_dir / "04_llvm.mlir"
            llvm_mlir.write_text(str(mod))
        else:
            if dump_ir:
                (out_dir / "00_input.mlir").write_text(str(mod))
            pipeline = "gpu_fused_compute"
            smod, seqs = build_schedule_module(spec.gpu_pipeline, tgt)
            tinterp.apply_named_sequence(mod, seqs["stage1_gpu"], smod)
            PassManager.parse(GPU_OUTLINE_PIPELINE).run(mod.operation)
            if dump_ir:
                (out_dir / "03_outlined.mlir").write_text(str(mod))
            allocs = count_device_captured_host_allocs(mod)
            if allocs != 0:
                raise RuntimeError(f"Unexpected host-side memref.alloc/alloca ({allocs}) in {payload_name}/{target_name}")
            PassManager.parse(gpu_device_lowering_pipeline(tgt)).run(mod.operation)
            if dump_ir:
                (out_dir / f"04_{tgt.gpu_dialect}.mlir").write_text(str(mod))
            llvm_mlir = out_dir / "04_kernel_only.mlir"
            llvm_mlir.write_text(str(extract_gpu_device_module(mod)))

    raw_ll = out_dir / "05_raw.ll"
    opt_ll = out_dir / "05_opt.ll"
    asm_path = out_dir / ("06_native.s" if emit_obj else f"06_out.{tgt.asm_ext}")
    _run([tc.mlir_translate, "--mlir-to-llvmir", str(llvm_mlir), "-o", str(raw_ll)], env, verbose=verbose)
    _run([tc.opt, *tgt.opt_flags(eff_mcpu), "-S", str(raw_ll), "-o", str(opt_ll)], env, verbose=verbose)

    mallocs = len(re.findall(r"\bmalloc\b|\bmemrefCopy\b", opt_ll.read_text()))
    if mallocs != 0:
        raise RuntimeError(f"Unexpected malloc/memrefCopy ({mallocs}) in {opt_ll}")

    if emit_obj:
        assert out_obj is not None
        out_obj.parent.mkdir(parents=True, exist_ok=True)
        tmp_obj = out_obj.with_name(f".{out_obj.name}.tmp.{os.getpid()}")
        _run([tc.llc, *tgt.llc_flags(eff_mcpu, obj=True), str(opt_ll), "-o", str(tmp_obj)], env, verbose=verbose)
        os.replace(tmp_obj, out_obj)
        if cache_obj is not None:
            try:
                _copy_atomic(out_obj, cache_obj)
            except OSError:
                pass
        if not verify_asm:
            return CompileResult(payload_name, pipeline, target_name, allocs, mallocs, 0, 0)

    _run([tc.llc, *tgt.llc_flags(eff_mcpu, obj=False), str(opt_ll), "-o", str(asm_path)], env, verbose=verbose)
    asm_txt = asm_path.read_text()
    asm_lines = asm_txt.count("\n")
    if tgt.kind == "cpu":
        vec_hits = len(re.findall(tgt.verify_regex, asm_txt))
        if vec_hits == 0:
            raise RuntimeError(f"Zero target SIMD instructions matched in {asm_path}")
        if tgt.forbid_regex and re.search(tgt.forbid_regex, asm_txt):
            bad = re.search(tgt.forbid_regex, asm_txt)
            raise RuntimeError(f"Forbidden target pattern '{bad.group(0)}' found in {asm_path}")
        return CompileResult(payload_name, pipeline, target_name, allocs, mallocs, asm_lines, vec_hits)

    entries = len(re.findall(tgt.verify_regex, asm_txt))
    fp64_ops = len(re.findall(GPU_FP64_REGEX[tgt.gpu_dialect], asm_txt))
    if entries == 0 or fp64_ops == 0:
        raise RuntimeError(f"Invalid GPU output in {asm_path}: entries={entries} fp64_ops={fp64_ops}")
    return CompileResult(payload_name, pipeline, target_name, allocs, mallocs, asm_lines, entries, entries, fp64_ops)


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
            verify_asm=task[7],
            cache_dir=Path(task[8]) if task[8] else None,
            verbose=task[9],
            toolchain=task[10],
        )
    except (RuntimeError, ValueError, KeyError, FileNotFoundError, TypeError):
        raise
    except Exception as exc:  # Avoid unpicklable MLIRError across spawn workers
        raise RuntimeError(f"{task[0]}/{task[1]}: {type(exc).__name__}: {exc}") from None


def _run_tasks(tasks: List[tuple], jobs: int) -> List[CompileResult]:
    if jobs == 1 or len(tasks) <= 1:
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
    cache_dir = _resolve_cache_dir(args.cache_dir)
    if args.verbose:
        _print_toolchain_banner(tc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.payload:
        selected = []
        for pname in args.payload:
            if pname not in PAYLOAD_BY_NAME:
                valid = ", ".join(p.name for p in PRODUCTION_PAYLOADS)
                raise ValueError(f"Unknown production MLIR payload '{pname}' (valid: {valid})")
            selected.append(PAYLOAD_BY_NAME[pname])
    else:
        selected = list(PRODUCTION_PAYLOADS)

    tasks = [
        (
            p.name,
            eff_target,
            str(args.out_dir / p.name),
            eff_mcpu,
            True,
            str(args.out_dir),
            not args.no_dump_ir,
            not args.no_asm_verify,
            str(cache_dir) if cache_dir is not None else None,
            args.verbose,
            tc,
        )
        for p in selected
    ]
    results = _run_tasks(tasks, args.jobs)
    mcpu_label = eff_mcpu or PORTABLE_TARGET_MCPU.get(eff_target) or "portable"
    abi_suffix = ""
    if not args.skip_abi_header:
        from abi import generate_abi_header

        abi_header_path = args.out_dir / ABI_HEADER_NAME
        changed = _write_text_if_changed(abi_header_path, generate_abi_header(eff_target, mcpu_label))
        abi_suffix = f" + {ABI_HEADER_NAME} ({'updated' if changed else 'unchanged'})"
    objs = ", ".join(p.obj_name for p in selected)
    hits = sum(1 for r in results if r.cache_hit)
    cache_note = f", cache_hits={hits}/{len(results)}" if cache_dir is not None else ""
    target_label = f"{eff_target} (auto)" if args.target == "auto" else eff_target
    print(
        f"Built MLIR Python AOT objects in {args.out_dir} "
        f"(target={target_label}, mcpu={mcpu_label}, toolchain={tc.prefix_label}, "
        f"{len(results)} modules{abi_suffix}, 0 allocs{cache_note}): {objs}"
    )


def cmd_verify(args: argparse.Namespace) -> None:
    verify_registry()
    tc = discover_toolchain()
    if args.verbose:
        _print_toolchain_banner(tc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected_targets = tuple(args.target) if getattr(args, "target", None) else ALL_TARGETS
    if getattr(args, "payload", None):
        unknown = [n for n in args.payload if n not in PAYLOAD_BY_NAME]
        if unknown:
            raise ValueError(f"Unknown MLIR payload(s) for verify: {', '.join(unknown)}")
        wanted = set(args.payload)
        selected_payloads = tuple(p for p in VERIFY_PAYLOADS if p.name in wanted)
    else:
        selected_payloads = VERIFY_PAYLOADS
    tasks = [
        (
            p.name,
            t,
            str(args.out_dir / f"{p.name}__{'gpu_fused_compute' if t in GPU_TARGETS else p.cpu_pipeline}__{t}"),
            None,
            False,
            None,
            True,
            True,
            None,
            args.verbose,
            tc,
        )
        for p in selected_payloads
        for t in selected_targets
    ]
    print(
        f"=== Reusable MLIR Python Schedule Library Verification Matrix "
        f"({len(selected_payloads)} Payloads x {len(selected_targets)} Targets = {len(tasks)} Compilations, "
        f"toolchain={tc.prefix_label}) ==="
    )
    for r in _run_tasks(tasks, args.jobs):
        if r.target in GPU_TARGETS:
            print(
                f"[PASS] {r.payload:<22s} | {r.pipeline:<18s} | {r.target:<12s} | "
                f"allocs={r.allocs} | malloc={r.mallocs} | entries={r.gpu_entries} | "
                f"fp64_ops={r.gpu_fp64_ops:3d} | asm={r.asm_lines:5d} LOC"
            )
        else:
            print(
                f"[PASS] {r.payload:<22s} | {r.pipeline:<18s} | {r.target:<12s} | "
                f"allocs={r.allocs} | malloc={r.mallocs} | asm={r.asm_lines:4d} LOC | "
                f"target_SIMD_insns={r.vec_hits}"
            )


def cmd_manifest(args: argparse.Namespace) -> None:
    verify_registry()
    if args.per_payload:
        entries, abi_header, abi_stamp, abi_deps = cmake_per_payload_manifest(args.ir_dir)
        for name, obj, deps in entries:
            print(f"PAYLOAD:{name}|{obj}")
            for d in deps:
                print(f"PDEP:{name}|{d}")
        print(f"ABI_HEADER:{abi_header}|{abi_stamp}")
        for d in abi_deps:
            print(f"ADEP:{d}")
        return
    objs, deps, abi_header = cmake_manifest(args.ir_dir)
    for p in objs:
        print(f"OBJ:{p}")
    for p in deps:
        print(f"DEP:{p}")
    print(f"HEADER:{abi_header}")


def cmd_abi_header(args: argparse.Namespace) -> None:
    verify_registry()
    from abi import generate_abi_header

    eff_target, eff_mcpu = resolve_target_and_mcpu(args.target, args.mcpu)
    mcpu_label = eff_mcpu or PORTABLE_TARGET_MCPU.get(eff_target) or "portable"
    content = generate_abi_header(eff_target, mcpu_label)
    if args.out is None:
        print(content, end="")
    else:
        changed = _write_text_if_changed(args.out, content)
        if args.stamp is not None:
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            args.stamp.parent.mkdir(parents=True, exist_ok=True)
            args.stamp.write_text(
                f"target={eff_target}\nmcpu={mcpu_label}\nsha256={digest}\nchanged={int(changed)}\n",
                encoding="utf-8",
            )


def cmd_coverage(args: argparse.Namespace) -> None:
    verify_registry()
    tests_dir = LIB_DIR.parent / "tests"
    codegen_targets = ALL_TARGETS
    rows = []
    for p in VERIFY_PAYLOADS:
        rows.append(
            {
                "name": p.name,
                "obj_name": p.obj_name,
                "cpu_pipeline": p.cpu_pipeline,
                "gpu_pipeline": p.gpu_pipeline,
                "generator": p.generator,
                "codegen_targets": list(codegen_targets),
                "integrated_targets": list(p.integrated_targets),
                "integrated_path": p.integrated_path,
                "scientific_validation": p.scientific_validation,
                "validated_targets": list(p.validated_targets),
            }
        )
    test_files = sorted(f.name for f in tests_dir.glob("test_*") if f.is_file()) if tests_dir.is_dir() else []
    payload = {
        "summary": {
            "codegen_payloads": len(VERIFY_PAYLOADS),
            "codegen_targets": list(codegen_targets),
            "integrated_cpu_modules": sum(1 for p in VERIFY_PAYLOADS if "cpu" in p.integrated_targets),
            "integrated_gpu_modules": sum(1 for p in VERIFY_PAYLOADS if "gpu" in p.integrated_targets),
            "scientifically_validated_modules": sum(
                1 for p in VERIFY_PAYLOADS if p.scientific_validation == "standalone_and_cp2k_regtests"
            ),
        },
        "production_modules": len(PRODUCTION_PAYLOADS),
        "verify_payloads": len(VERIFY_PAYLOADS),
        "standalone_tests": test_files,
        "payloads": rows,
    }
    if args.format == "json":
        print(json.dumps(payload, indent=2))
        return
    print(
        "| Payload | Generated Kernel (`.o` / Pipelines) | Codegen Targets | "
        "Integrated Computational Path | Scientific Validation |"
    )
    print("| --- | --- | --- | --- | --- |")
    for r in rows:
        obj = f"`{r['obj_name']}`"
        pipes = f"{obj} (`{r['cpu_pipeline']}` / `{r['gpu_pipeline']}`)"
        cg = ", ".join(r["codegen_targets"])
        integ = f"CPU: `{r['integrated_path']}` (GPU: not integrated)"
        if r["validated_targets"]:
            sci = f"{r['scientific_validation']} ({', '.join(r['validated_targets'])}; cross-target codegen only)"
        else:
            sci = f"{r['scientific_validation']} (IR/ASM/PTX checks only)"
        print(f"| `{r['name']}` | {pipes} | {cg} | {integ} | {sci} |")


def main() -> None:
    ap = argparse.ArgumentParser(description="CP2K MLIR Python AOT compiler and verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)
    dj = min(8, os.cpu_count() or 1)
    default_verify_dir = LIB_DIR.parent.parent / "tmp" / "mlir-verify"

    pb = sub.add_parser("build", help="AOT compile production CP2K MLIR object files")
    pb.add_argument("--out-dir", type=Path, required=True)
    pb.add_argument(
        "--target",
        default="auto",
        choices=["auto", *CPU_TARGETS],
    )
    pb.add_argument(
        "--mcpu",
        default="",
        help="Optional LLVM -mcpu override (empty = portable target ISA: x86-64-v4/x86-64-v3/x86-64/+sve/+neon; e.g. native, znver5, sapphirerapids)",
    )
    pb.add_argument("--payload", action="append", default=[], help="Compile only named production payload(s) (repeatable)")
    pb.add_argument("--jobs", "-j", type=int, default=dj)
    pb.add_argument("--no-dump-ir", action="store_true")
    pb.add_argument("--no-asm-verify", action="store_true", help="Skip secondary text-assembly llc pass when emitting .o")
    pb.add_argument("--skip-abi-header", action="store_true", help="Do not generate cp2k_mlir_kernels_abi.h")
    pb.add_argument("--cache-dir", type=Path, default=None, help="Optional content-addressed AOT .o cache directory")
    pb.add_argument("--verbose", "-v", action="store_true", help="Print toolchain, commands, and LLVM diagnostics")
    pb.set_defaults(func=cmd_build)

    pv = sub.add_parser("verify", help="Run MLIR Schedule Library verification matrix (full or filtered)")
    pv.add_argument("--out-dir", type=Path, default=default_verify_dir)
    pv.add_argument(
        "--target",
        action="append",
        default=[],
        choices=list(ALL_TARGETS),
        help=f"Verify only named target(s) (repeatable; default: all {len(ALL_TARGETS)} targets)",
    )
    pv.add_argument(
        "--payload",
        action="append",
        default=[],
        help="Verify only named payload(s) (repeatable; default: all registered payloads)",
    )
    pv.add_argument("--jobs", "-j", type=int, default=dj)
    pv.add_argument("--verbose", "-v", action="store_true", help="Print toolchain, commands, and LLVM diagnostics")
    pv.set_defaults(func=cmd_verify)

    pm = sub.add_parser("manifest", help="Emit CMake OBJS, DEPS, and ABI HEADER derived from registry.py")
    pm.add_argument("--ir-dir", type=Path, required=True)
    pm.add_argument("--per-payload", action="store_true", help="Emit per-payload dependency manifest for incremental CMake builds")
    pm.set_defaults(func=cmd_manifest)

    pa = sub.add_parser("abi-header", help="Generate internal C ABI header for all production MLIR kernels")
    pa.add_argument("--out", type=Path, default=None, help="Output header path (defaults to stdout)")
    pa.add_argument("--stamp", type=Path, default=None, help="Optional stamp file always updated so Ninja restat prunes unchanged header rebuilds")
    pa.add_argument(
        "--target",
        default="auto",
        choices=["auto", *CPU_TARGETS],
    )
    pa.add_argument("--mcpu", default="", help="Optional LLVM -mcpu label embedded in header metadata")
    pa.set_defaults(func=cmd_abi_header)

    pc = sub.add_parser("coverage", help="Emit registry-derived MLIR payload and target coverage matrix")
    pc.add_argument("--format", choices=["markdown", "json"], default="markdown")
    pc.set_defaults(func=cmd_coverage)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
