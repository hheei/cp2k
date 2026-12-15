#!/usr/bin/env python3
"""Unified MLIR Python AOT compiler & multi-target verification driver for CP2K MLIR Pilot.

Runs in-process IR construction, Transform Dialect scheduling, PassManager bufferization
& LLVM/NVVM lowering, structural IR auditing (0 `memref.alloc`), and LLVM 20 backend
codegen (`mlir-translate` -> `opt` -> `llc`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Tuple

LIB_DIR = Path(__file__).resolve().parent
GEN_DIR = LIB_DIR / "generators"
PAYLOADS_DIR = LIB_DIR / "payloads"
for _p in (str(LIB_DIR), str(GEN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mlir.ir as ir
from mlir.dialects.transform import interpreter as tinterp
from mlir.passmanager import PassManager

import gen_grid_payloads, gen_pw_payloads, gen_vdw_payloads, gen_xc_payloads
from mlir_ir import create_module_in_context
from schedules import (
    CPU_BUFFER_ELIM_PIPELINE,
    GPU_OUTLINE_TO_NVVM_PIPELINE,
    TARGETS,
    build_schedule_module,
    cpu_llvm_lowering_pipeline,
)


@dataclass(frozen=True)
class PayloadSpec:
    name: str
    cpu_pipeline: str
    gpu_pipeline: str
    obj_name: Optional[str] = None
    builder: Optional[Callable[[int], None]] = None


PRODUCTION_PAYLOADS: Tuple[PayloadSpec, ...] = (
    PayloadSpec("vdw_energy_packed", "cpu_compute_bound", "gpu_compute", "vdw_energy_mlir.o", lambda _: gen_vdw_payloads.build_vdw_energy_packed()),
    PayloadSpec("vdw_q0_kernels",    "cpu_memory_bound",  "gpu_memory",  "vdw_q0_kernels_mlir.o", lambda _: gen_vdw_payloads.build_vdw_q0_kernels()),
    PayloadSpec("xc_gga_kernels",    "cpu_memory_bound",  "gpu_memory",  "xc_gga_kernels_mlir.o", lambda _: gen_xc_payloads.build_xc_gga_kernels()),
    PayloadSpec("xc_libxc_kernels",  "cpu_memory_bound",  "gpu_memory",  "xc_libxc_kernels_mlir.o", lambda _: gen_xc_payloads.build_xc_libxc_kernels()),
    PayloadSpec("grid_move_center",  "cpu_masked_span",   "gpu_grid",    "grid_move_center_mlir.o", lambda _: gen_grid_payloads.build_grid_move_center()),
    PayloadSpec("grid_collocate",    "cpu_masked_span",   "gpu_grid",    "grid_collocate_mlir.o", gen_grid_payloads.build_grid_collocate),
    PayloadSpec("grid_integrate",    "cpu_masked_span",   "gpu_grid",    "grid_integrate_mlir.o", gen_grid_payloads.build_grid_integrate),
    PayloadSpec("pw_kernels",        "cpu_memory_bound",  "gpu_memory",  "pw_kernels_mlir.o", lambda _: gen_pw_payloads.build_pw_kernels()),
)

VERIFY_PAYLOADS: Tuple[PayloadSpec, ...] = (
    PayloadSpec("vdw_energy", "cpu_compute_bound", "gpu_compute"),
    PayloadSpec("weighted_contraction", "cpu_compute_bound", "gpu_compute"),
    PRODUCTION_PAYLOADS[0],
    PayloadSpec("vdw_spline", "cpu_memory_bound", "gpu_memory"),
    PayloadSpec("xc_postprocess", "cpu_memory_bound", "gpu_memory"),
    PRODUCTION_PAYLOADS[1], PRODUCTION_PAYLOADS[2], PRODUCTION_PAYLOADS[3], PRODUCTION_PAYLOADS[7],
    PRODUCTION_PAYLOADS[4], PRODUCTION_PAYLOADS[5], PRODUCTION_PAYLOADS[6],
)
PAYLOAD_BY_NAME: Dict[str, PayloadSpec] = {p.name: p for p in VERIFY_PAYLOADS}


@dataclass(frozen=True)
class Toolchain:
    mlir_translate: str
    opt: str
    llc: str
    extra_ld_path: str = ""

    def env(self) -> Dict[str, str]:
        env = os.environ.copy()
        if self.extra_ld_path:
            cur = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{self.extra_ld_path}:{cur}" if cur else self.extra_ld_path
        return env


def discover_toolchain() -> Toolchain:
    py_bin = Path(sys.executable).resolve().parent
    mlir_root = Path(os.environ.get("MLIR_ROOT", "/home/chlo/.local/share/cp2k/dependencies/mlir-20/root"))
    local_llvm, sys_llvm = mlir_root / "usr/lib/llvm-20/bin", Path("/usr/lib/llvm-20/bin")

    def _find(env_key: str, names: Tuple[str, ...], dirs: Tuple[Path, ...]) -> str:
        if os.environ.get(env_key):
            return os.environ[env_key]
        for d in dirs:
            for n in names:
                c = d / n
                if c.is_file() and os.access(c, os.X_OK):
                    return str(c)
        for n in names:
            if found := shutil.which(n):
                return found
        raise FileNotFoundError(f"Could not locate {names[0]} (set {env_key} or MLIR_ROOT).")

    mlir_tr = _find("MLIR_TRANSLATE", ("mlir-translate", "mlir-translate-20"), (py_bin, sys_llvm, local_llvm))
    opt_bin = _find("LLVM_OPT", ("opt", "opt-20"), (sys_llvm, py_bin, local_llvm))
    llc_bin = _find("LLVM_LLC", ("llc", "llc-20"), (sys_llvm, py_bin, local_llvm))
    extra_ld = f"{mlir_root / 'usr/lib/llvm-20/lib'}:{mlir_root / 'usr/lib/x86_64-linux-gnu'}" if str(local_llvm) in mlir_tr else ""
    return Toolchain(mlir_tr, opt_bin, llc_bin, extra_ld)


def count_ops(mod: ir.Module, op_name: str) -> int:
    count = 0
    def _visit(op: ir.Operation) -> ir.WalkResult:
        nonlocal count
        if op.operation.name == op_name:
            count += 1
        return ir.WalkResult.ADVANCE
    mod.operation.walk(_visit)
    return count


def extract_gpu_device_module(mod: ir.Module) -> ir.Module:
    """Structurally extract all `gpu.module` bodies into a verified LLVM-dialect module."""
    dev_mod, seen = ir.Module.create(), set()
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


def _run(cmd: List[str], env: Dict[str, str]) -> None:
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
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
    payload_name: str, target_name: str, out_dir: Path, *,
    mcpu: Optional[str] = None, emit_obj: bool = False, obj_dir: Optional[Path] = None, dump_ir: bool = True,
) -> CompileResult:
    spec, tgt = PAYLOAD_BY_NAME[payload_name], TARGETS[target_name]
    tc = discover_toolchain()
    env = tc.env()
    out_dir.mkdir(parents=True, exist_ok=True)

    with ir.Context(), ir.Location.unknown():
        mod = (
            create_module_in_context(lambda: spec.builder(tgt.vf))
            if spec.builder is not None
            else ir.Module.parse((PAYLOADS_DIR / f"{spec.name}.mlir").read_text())
        )
        assert mod.operation.verify()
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
            PassManager.parse("builtin.module(loop-invariant-subset-hoisting,canonicalize,cse)").run(mod.operation)
            tinterp.apply_named_sequence(mod, seqs["stage3_post_hoist"], smod)
            PassManager.parse("builtin.module(canonicalize,cse)").run(mod.operation)
            if dump_ir:
                (out_dir / "02_vec.mlir").write_text(str(mod))

            PassManager.parse(CPU_BUFFER_ELIM_PIPELINE).run(mod.operation)
            if dump_ir:
                (out_dir / "03_buf.mlir").write_text(str(mod))
            allocs = count_ops(mod, "memref.alloc")
            if allocs != 0:
                raise RuntimeError(f"Unexpected memref.alloc ({allocs}) in {payload_name}/{target_name}")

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

    raw_ll, opt_ll = out_dir / "05_raw.ll", out_dir / "05_opt.ll"
    asm_path = out_dir / ("06_native.s" if emit_obj else f"06_out.{tgt.asm_ext}")
    eff_mcpu = None if (mcpu == "native" and tgt.name == "arm_sve") else mcpu
    _run([tc.mlir_translate, "--mlir-to-llvmir", str(llvm_mlir), "-o", str(raw_ll)], env)
    _run([tc.opt, *tgt.opt_flags(eff_mcpu), "-S", str(raw_ll), "-o", str(opt_ll)], env)
    _run([tc.llc, *tgt.llc_flags(eff_mcpu, obj=False), str(opt_ll), "-o", str(asm_path)], env)

    mallocs = len(re.findall(r"\bmalloc\b|\bmemrefCopy\b", opt_ll.read_text()))
    if tgt.kind == "cpu" and mallocs != 0:
        raise RuntimeError(f"Unexpected malloc/memrefCopy ({mallocs}) in {opt_ll}")
    if emit_obj:
        assert spec.obj_name is not None
        _run([tc.llc, *tgt.llc_flags(eff_mcpu, obj=True), str(opt_ll), "-o", str((obj_dir or out_dir.parent) / spec.obj_name)], env)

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


def _worker(t: tuple) -> CompileResult:
    return compile_one(t[0], t[1], Path(t[2]), mcpu=t[3], emit_obj=t[4], obj_dir=Path(t[5]) if t[5] else None, dump_ir=t[6])


def _run_tasks(tasks: List[tuple], jobs: int) -> List[CompileResult]:
    if jobs == 1:
        return [_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(jobs, len(tasks)), mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(_worker, tasks))


def cmd_build(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(p.name, args.target, str(args.out_dir / p.name), args.mcpu, True, str(args.out_dir), not args.no_dump_ir) for p in PRODUCTION_PAYLOADS]
    results = _run_tasks(tasks, args.jobs)
    objs = ", ".join(p.obj_name for p in PRODUCTION_PAYLOADS if p.obj_name)
    print(f"Built MLIR Python AOT objects in {args.out_dir} (target={args.target}, mcpu={args.mcpu}, {len(results)} modules, 0 allocs): {objs}")


def cmd_verify(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (p.name, t, str(args.out_dir / f"{p.name}__{'gpu_fused_compute' if t == 'nvidia_gpu' else p.cpu_pipeline}__{t}"), None, False, None, True)
        for p in VERIFY_PAYLOADS
        for t in ("x86_avx512", "x86_avx2", "arm_sve", "nvidia_gpu")
    ]
    print(f"=== Reusable MLIR Python Schedule Library Verification Matrix ({len(VERIFY_PAYLOADS)} Payloads x 4 Targets = {len(tasks)} Compilations) ===")
    for r in _run_tasks(tasks, args.jobs):
        if r.target == "nvidia_gpu":
            print(f"[PASS] {r.payload:<22s} | {r.pipeline:<18s} | {r.target:<10s} | entries={r.gpu_entries} | fp64_ops={r.gpu_fp64_ops:2d} | ptx={r.asm_lines:4d} LOC")
        else:
            print(f"[PASS] {r.payload:<22s} | {r.pipeline:<18s} | {r.target:<10s} | allocs={r.allocs} | malloc={r.mallocs} | asm={r.asm_lines:4d} LOC | target_SIMD_insns={r.vec_hits}")

    print("\n=== Exact LOC Accounting (MLIR Python Infrastructure) ===")
    for label, files in (("core/", sorted(LIB_DIR.glob("*.py"))), ("generators/", sorted(GEN_DIR.glob("*.py"))), ("payloads/", sorted(PAYLOADS_DIR.glob("*.mlir")))):
        print(f"--- {label} ---")
        tot = 0
        for f in files:
            n = f.read_text().count("\n")
            tot += n
            print(f"  {n:4d} {f.relative_to(LIB_DIR)}")
        print(f"  {tot:4d} total")


def main() -> None:
    ap = argparse.ArgumentParser(description="CP2K MLIR Python AOT compiler and verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)
    dj = min(8, os.cpu_count() or 1)
    pb = sub.add_parser("build", help="AOT compile all 8 production CP2K MLIR object files")
    pb.add_argument("--out-dir", type=Path, required=True)
    pb.add_argument("--target", default="x86_avx512", choices=["x86_avx512", "x86_avx2", "arm_sve"])
    pb.add_argument("--mcpu", default="native")
    pb.add_argument("--jobs", "-j", type=int, default=dj)
    pb.add_argument("--no-dump-ir", action="store_true")
    pb.set_defaults(func=cmd_build)

    pv = sub.add_parser("verify", help="Run full 12-payload x 4-target verification matrix")
    pv.add_argument("--out-dir", type=Path, default=Path("/tmp/mlir-sched-lib-verify"))
    pv.add_argument("--jobs", "-j", type=int, default=dj)
    pv.set_defaults(func=cmd_verify)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
