# SPDX-License-Identifier: GPL-2.0-or-later
"""Read-only, environment-manager-agnostic diagnostics for cp2k-dev doctor."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _run_probe(
    cmd: Sequence[str], *, env: Optional[Mapping[str, str]] = None, timeout: int = 8
) -> Tuple[int, str, str]:
    try:
        res = subprocess.run(
            list(cmd),
            env=dict(env) if env is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.returncode, res.stdout.strip(), res.stderr.strip()
    except (OSError, subprocess.TimeoutExpired):
        return 127, "", ""


def _which(name: str, env: Mapping[str, str]) -> Optional[str]:
    return shutil.which(name, path=env.get("PATH"))


def _parse_version_tuple(raw: Optional[str]) -> Tuple[int, ...]:
    if not raw:
        return ()
    return tuple(int(n) for n in re.findall(r"\d+", raw)[:3])


def detect_memory_gib() -> Optional[float]:
    """Return total physical RAM in GiB (stdlib only)."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return round(int(parts[1]) / (1024.0 * 1024.0), 1)
        except (OSError, ValueError):
            pass
    if platform.system() == "Darwin":
        rc, out, _ = _run_probe(["sysctl", "-n", "hw.memsize"])
        if rc == 0 and out.isdigit():
            return round(int(out) / (1024.0 ** 3), 1)
    return None


def _probe_compiler(
    env_var: str, fallbacks: Sequence[str], env: Mapping[str, str]
) -> Dict[str, Any]:
    explicit = env.get(env_var, "").strip()
    if explicit:
        source = f"env:{env_var}"
        path = explicit if os.path.isabs(explicit) and os.path.isfile(explicit) else _which(explicit, env)
        requested = explicit
    else:
        source = "PATH"
        path = None
        requested = fallbacks[0] if fallbacks else ""
        for cand in fallbacks:
            found = _which(cand, env)
            if found:
                path = found
                requested = cand
                break

    if not path:
        return {
            "found": False,
            "path": requested or None,
            "source": source,
            "vendor": None,
            "version": None,
            "major": None,
        }

    rc, out, err = _run_probe([path, "--version"], env=env)
    banner = out or err
    first_line = banner.splitlines()[0] if banner else ""
    low = banner.lower()
    vendor = "unknown"
    if "gcc" in low or "g++" in low or "gnu fortran" in low or "free software foundation" in low:
        vendor = "gnu"
    elif "clang" in low or "flang" in low:
        vendor = "llvm"
    elif "icx" in low or "ifx" in low or "intel" in low:
        vendor = "intel"
    elif "nvhpc" in low or "nvfortran" in low or "nvc" in low:
        vendor = "nvhpc"

    version = None
    major = None
    if vendor == "gnu":
        rc_d, dump, _ = _run_probe([path, "-dumpfullversion", "-dumpversion"], env=env)
        if rc_d == 0 and dump:
            version = dump.splitlines()[0].strip()
    if version is None:
        m = re.search(r"\b(\d+\.\d+(?:\.\d+)?)\b", first_line)
        if m:
            version = m.group(1)
    if version:
        m_maj = re.match(r"^(\d+)", version)
        if m_maj:
            major = int(m_maj.group(1))

    return {
        "found": rc == 0,
        "path": path,
        "source": source,
        "vendor": vendor,
        "version": version,
        "major": major,
    }


def collect_inherited_prefixes(
    repo: Optional[Path],
    *,
    env: Optional[Mapping[str, str]] = None,
) -> List[Dict[str, str]]:
    """Collect standard inherited CMAKE_PREFIX_PATH entries plus optional worktree ../deps."""
    env_map = env if env is not None else os.environ
    seen: set[Path] = set()
    prefixes: List[Dict[str, str]] = []

    def add(path_like: Any, source: str) -> None:
        if not path_like:
            return
        try:
            p = Path(path_like).expanduser().resolve()
        except OSError:
            return
        if not p.is_dir() or p in seen:
            return
        seen.add(p)
        prefixes.append({"path": str(p), "source": source})

    for raw in env_map.get("CMAKE_PREFIX_PATH", "").replace(";", os.pathsep).split(os.pathsep):
        if raw.strip():
            add(raw.strip(), "env:CMAKE_PREFIX_PATH")
    # Optional convenience only for multi-worktree layout (`.../worktree` + sibling `../deps`);
    # plain Git checkouts do not inspect or depend on `../deps`.
    if repo is not None:
        repo_res = repo.resolve()
        if repo_res.name == "worktree":
            add(repo_res.parent / "deps", "worktree:../deps")

    return prefixes


def probe_mlir_environment(
    repo: Optional[Path],
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Probe MLIR Python bindings using the exact precedence shared with CMake and shell scripts:

    1. Explicit `$MLIR_PYTHON` override (authoritative; reports a clear error if invalid, no fallback)
    2. Active `python3` on `PATH` with `import mlir.ir` (activated Pixi/Conda/Spack/venv/modules)
    3. Optional repo-provisioned `<ancestor>/dependencies/mlir-20-python/.pixi/envs/default/bin/python3`
    """
    env_map = env if env is not None else os.environ
    pixi_exe = _which("pixi", env_map)

    candidates: List[Tuple[Path, str]] = []
    seen: set[Path] = set()
    probe_error: Optional[str] = None
    explicit_override = env_map.get("MLIR_PYTHON", "").strip()

    def add_cand(path_like: Path, source: str) -> None:
        try:
            res = path_like.expanduser().resolve()
        except OSError:
            return
        if res.is_file() and res not in seen:
            seen.add(res)
            candidates.append((res, source))

    # 1. Explicit override (authoritative — never silently fall back if invalid)
    if explicit_override:
        explicit_path = Path(explicit_override).expanduser()
        if not explicit_path.is_file() or not os.access(str(explicit_path), os.X_OK):
            probe_error = (
                f"Explicit MLIR_PYTHON='{explicit_override}' does not exist or is not executable."
            )
        else:
            add_cand(explicit_path, "env:MLIR_PYTHON")
    else:
        # 2. Activated environment on PATH (Pixi, Conda, Spack, venv, or HPC module)
        active_py = _which("python3", env_map)
        if active_py:
            add_cand(Path(active_py), "PATH:python3")

        # 3. Optional repo-provisioned MLIR convenience environment outside git worktrees
        if repo is not None:
            cur = repo.resolve()
            while True:
                cand = (
                    cur
                    / "dependencies"
                    / "mlir-20-python"
                    / ".pixi"
                    / "envs"
                    / "default"
                    / "bin"
                    / "python3"
                )
                if cand.is_file():
                    add_cand(cand, "repo-convenience:dependencies/mlir-20-python")
                    break
                if cur.parent == cur:
                    break
                cur = cur.parent

    python_path: Optional[str] = explicit_override if explicit_override else None
    python_source: Optional[str] = "env:MLIR_PYTHON" if explicit_override else None
    bindings_ok = False
    llvm_summary: Optional[str] = None
    host_target: Optional[str] = None
    toolchain_prefix: Optional[str] = None

    sched_dir = (repo / "mlir" / "schedule-library") if repo is not None else None
    for cand, src in candidates:
        probe_code = (
            "import json, sys; "
            "import mlir.ir; "
            f"sys.path.insert(0, {str(sched_dir)!r}); "
            "import toolchain as tc; "
            "t = tc.discover_toolchain(); "
            "tgt = tc.detect_host_target(); "
            "print(json.dumps({'prefix': t.prefix_label, 'llvm': t.version_summary(), 'target': tgt}))"
            if (sched_dir is not None and (sched_dir / "toolchain.py").is_file())
            else "import mlir.ir; print('{}')"
        )
        rc, out, err = _run_probe([str(cand), "-c", probe_code], env=env_map, timeout=12)
        if rc == 0:
            python_path = str(cand)
            python_source = src
            bindings_ok = True
            try:
                meta = json.loads(out.splitlines()[-1])
                toolchain_prefix = meta.get("prefix")
                llvm_summary = meta.get("llvm")
                host_target = meta.get("target")
            except (ValueError, IndexError):
                pass
            break
        if src == "env:MLIR_PYTHON":
            detail = err.splitlines()[-1] if err else f"exit code {rc}"
            probe_error = f"Explicit MLIR_PYTHON='{cand}' failed 'import mlir.ir': {detail}"

    return {
        "ready": bindings_ok,
        "python": python_path,
        "python_source": python_source,
        "toolchain_prefix": toolchain_prefix,
        "llvm_version": llvm_summary,
        "host_target": host_target,
        "probe_error": probe_error,
        "pixi": pixi_exe,
        "manifest": str(repo / "mlir" / "toolchain" / "pixi.toml")
        if (repo is not None and (repo / "mlir" / "toolchain" / "pixi.toml").is_file())
        else None,
    }


_BLAS_THREAD_VARS: Tuple[str, ...] = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
_MIN_OMP_STACKSIZE_BYTES = 32 * 1024 * 1024
_ARCH_FLAG_RE = re.compile(r"(?:^|\s)(?:-march=|-mcpu=|-xHost\b|-x[A-Z]|-tp=|-hcpu=)")
_NON_GNU_COMPILER_RE = re.compile(
    r"(icx|icpx|ifx|ifort|nvc|nvfortran|pgf|clang|flang|armclang|armflang|crayftn|craycc|amdclang)",
    re.IGNORECASE,
)


def _env_int(env: Mapping[str, str], name: str) -> Optional[int]:
    raw = env.get(name, "").strip()
    if not raw:
        return None
    m = re.match(r"^\s*(\d+)", raw)  # OMP_NUM_THREADS may be a nested list ("4,2")
    return int(m.group(1)) if m else None


def parse_omp_stacksize_bytes(raw: Optional[str]) -> Optional[int]:
    """Parse OMP_STACKSIZE (number + optional B/K/M/G suffix; bare numbers are KiB)."""
    if not raw:
        return None
    m = re.match(r"^\s*(\d+)\s*([bBkKmMgG]?)\s*$", raw)
    if not m:
        return None
    scale = {"b": 1, "k": 1024, "": 1024, "m": 1024**2, "g": 1024**3}[m.group(2).lower()]
    return int(m.group(1)) * scale


def parse_cmake_cache_file(cache_path: Path) -> Dict[str, str]:
    """Minimal read-only CMakeCache.txt parser (KEY:TYPE=VALUE)."""
    data: Dict[str, str] = {}
    try:
        text = cache_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return data
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        lhs, val = line.split("=", 1)
        key = lhs.split(":", 1)[0].strip()
        if key:
            data[key] = val.strip()
    return data


def _cache_on(cache: Mapping[str, str], key: str) -> bool:
    return cache.get(key, "").strip().upper() in ("ON", "TRUE", "1", "YES", "Y")


def collect_runtime_advisories(
    env: Mapping[str, str], *, ranks: Optional[int] = None, threads: Optional[int] = None
) -> List[str]:
    """Advise on BLAS/OpenMP runtime settings that silently cost performance (never fatal)."""
    nthreads = threads if threads is not None else (_env_int(env, "OMP_NUM_THREADS") or 1)
    nranks = ranks if ranks is not None else 1
    advisories: List[str] = []
    if nranks > 1 or nthreads > 1:
        blas = {var: _env_int(env, var) for var in _BLAS_THREAD_VARS}
        if all(v is None for v in blas.values()):
            advisories.append(
                f"OPENBLAS_NUM_THREADS/MKL_NUM_THREADS unset with {nranks} rank(s) x {nthreads} "
                "thread(s): threaded BLAS may oversubscribe cores; export OPENBLAS_NUM_THREADS=1 "
                "(MKL_NUM_THREADS=1) for direct mpiexec launches (cp2k-dev run defaults to 1)."
            )
        for var, val in blas.items():
            if val is not None and val > 1:
                advisories.append(
                    f"{var}={val} with {nranks} rank(s) x {nthreads} thread(s) oversubscribes "
                    f"cores (CP2K parallelizes with MPI/OpenMP itself); set {var}=1."
                )
    if nthreads > 1:
        if not env.get("OMP_PROC_BIND", "").strip():
            advisories.append(
                f"OMP_PROC_BIND unset with {nthreads} OpenMP threads: threads may migrate; "
                "set OMP_PROC_BIND=close and OMP_PLACES=cores."
            )
        stack = parse_omp_stacksize_bytes(env.get("OMP_STACKSIZE"))
        if stack is None or stack < _MIN_OMP_STACKSIZE_BYTES:
            shown = env.get("OMP_STACKSIZE", "").strip() or "unset"
            advisories.append(
                f"OMP_STACKSIZE={shown} with {nthreads} OpenMP threads: small per-thread stacks "
                "can crash large threaded kernels; set OMP_STACKSIZE=64M."
            )
    return advisories


def collect_build_advisories(cache: Mapping[str, str]) -> List[str]:
    """Hint at mature performance libraries/flags left off in a configured build (never fatal)."""
    if not cache:
        return []
    advisories: List[str] = []
    if _cache_on(cache, "CP2K_USE_MPI") and not (
        _cache_on(cache, "CP2K_USE_ELPA") or _cache_on(cache, "CP2K_USE_DLAF")
    ):
        advisories.append(
            "ELPA/DLA-Future disabled in MPI build: dense eigensolvers fall back to ScaLAPACK; "
            "consider -DCP2K_USE_ELPA=ON or -DCP2K_USE_DLAF=ON."
        )
    if not _cache_on(cache, "CP2K_USE_LIBXSMM"):
        advisories.append(
            "LIBXSMM disabled: DBCSR/DBM small-matrix kernels lose JIT GEMMs; consider "
            "-DCP2K_USE_LIBXS=ON -DCP2K_USE_LIBXSMM=ON."
        )
    if not _cache_on(cache, "CP2K_USE_FFTW3"):
        advisories.append(
            "FFTW3 disabled: FFTs fall back to the slower built-in FFTSG; consider -DCP2K_USE_FFTW3=ON."
        )
    btype = cache.get("CMAKE_BUILD_TYPE", "").strip()
    if btype.upper() == "RELEASE":
        if not cache.get("CP2K_MLIR_MCPU", "").strip():
            advisories.append(
                "CP2K_MLIR_MCPU is empty (portable MLIR ISA baseline): for host-tuned AOT kernels "
                "configure with -DCP2K_MLIR_MCPU=native (or the target CPU name)."
            )
        for lang in ("C", "CXX", "Fortran"):
            comp = Path(cache.get(f"CMAKE_{lang}_COMPILER", "")).name
            if not comp or not _NON_GNU_COMPILER_RE.search(comp):
                continue  # GNU Release builds add -march=native automatically
            flags = " ".join(
                cache.get(key, "") for key in (f"CMAKE_{lang}_FLAGS", f"CMAKE_{lang}_FLAGS_RELEASE")
            )
            if not _ARCH_FLAG_RE.search(flags):
                advisories.append(
                    f"Release {lang} compiler {comp} has no -march/-mcpu in CMAKE_{lang}_FLAGS: "
                    "add a host ISA flag (e.g. -march=native) for vectorized kernels."
                )
    return advisories


def collect_doctor_report(
    repo: Optional[Path],
    build_dir: Optional[Path] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
    ranks: Optional[int] = None,
    threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Collect read-only host/environment diagnostics without managing external environments."""
    env_map = env if env is not None else os.environ
    cpus = os.cpu_count() or 1
    ram_gib = detect_memory_gib()

    compilers = {
        "cc": _probe_compiler("CC", ("cc", "gcc", "clang"), env_map),
        "cxx": _probe_compiler("CXX", ("c++", "g++", "clang++"), env_map),
        "fc": _probe_compiler("FC", ("gfortran", "flang", "ifx", "nvfortran"), env_map),
    }
    compiler_mismatch = (
        compilers["cc"]["found"]
        and compilers["fc"]["found"]
        and compilers["cc"]["vendor"] == compilers["fc"]["vendor"] == "gnu"
        and compilers["cc"]["major"] != compilers["fc"]["major"]
    )

    tools = {
        "cmake": _which("cmake", env_map),
        "ninja": _which("ninja", env_map),
        "make": _which("make", env_map),
        "ccache": _which("ccache", env_map),
        "sccache": _which("sccache", env_map),
        "mold": _which("mold", env_map),
        "lld": _which("ld.lld", env_map) or _which("lld", env_map),
        "mpiexec": _which("mpiexec", env_map) or _which("mpirun", env_map) or _which("srun", env_map),
        "pixi": _which("pixi", env_map),
    }
    cmake_ver = None
    if tools["cmake"]:
        rc, out, _ = _run_probe([tools["cmake"], "--version"], env=env_map)
        if rc == 0 and out:
            m = re.search(r"(\d+\.\d+(?:\.\d+)?)", out)
            if m:
                cmake_ver = m.group(1)

    prefixes = collect_inherited_prefixes(repo, env=env_map)
    mlir = probe_mlir_environment(repo, env=env_map)

    active_env = {
        "cmake_prefix_path": env_map.get("CMAKE_PREFIX_PATH") or None,
        "pkg_config_path": env_map.get("PKG_CONFIG_PATH") or None,
        "conda_prefix": env_map.get("CONDA_PREFIX") or None,
        "pixi_environment": env_map.get("PIXI_ENVIRONMENT_NAME") or None,
        "spack_env": env_map.get("SPACK_ENV") or None,
        "loaded_modules": [m for m in env_map.get("LOADEDMODULES", "").split(":") if m],
    }

    if ram_gib is not None:
        rec_build_jobs = max(1, min(cpus, int(ram_gib // 2.0) or 1, 16))
        rec_link_jobs = 1 if ram_gib < 16.0 else 2
    else:
        rec_build_jobs = min(cpus, 8)
        rec_link_jobs = 2

    errors: List[str] = []
    warnings: List[str] = []
    recommendations: List[str] = []

    for key, label in (("cc", "C compiler"), ("cxx", "C++ compiler"), ("fc", "Fortran compiler")):
        if not compilers[key]["found"]:
            errors.append(f"Missing {label} ({key.upper()}={compilers[key]['path'] or 'unset'}).")
    if not tools["cmake"]:
        errors.append("Missing required build tool: cmake (>= 3.24).")
    elif cmake_ver and _parse_version_tuple(cmake_ver) < (3, 24):
        errors.append(f"CMake {cmake_ver} is older than required minimum 3.24.")

    if compiler_mismatch:
        warnings.append(
            f"GNU compiler major version mismatch: CC={compilers['cc']['version']} vs "
            f"FC={compilers['fc']['version']} (set CC/CXX/FC or pass --cc/--cxx/--fc to align them)."
        )
    if not tools["ninja"]:
        warnings.append("Ninja not found on PATH; CMake will fall back to Makefiles.")
    if not (tools["mold"] or tools["lld"]):
        warnings.append("Neither mold nor lld found on PATH; system default linker will be used.")
    if not (tools["ccache"] or tools["sccache"]):
        warnings.append("Neither ccache nor sccache found on PATH; C/C++ builds will not be cached.")
    if mlir.get("probe_error"):
        errors.append(f"Mandatory MLIR AOT toolchain probe failed: {mlir['probe_error']}")
    elif not mlir["ready"]:
        errors.append(
            "Missing mandatory MLIR AOT toolchain (mlir-python-bindings + LLVM 20 mlir-translate/opt/llc)."
        )
        if mlir["pixi"] and mlir["manifest"]:
            recommendations.append(
                "Provision the mandatory MLIR AOT toolchain with: tools/cp2k-dev configure --setup-mlir"
            )
        else:
            recommendations.append(
                "Install pixi or provide an LLVM/MLIR 20 Python environment via MLIR_PYTHON / MLIR_TOOLCHAIN_BIN."
            )

    # Advisories hint at user-controlled flags/settings; they never change the doctor status.
    advisories = collect_runtime_advisories(env_map, ranks=ranks, threads=threads)
    if build_dir is not None:
        advisories.extend(collect_build_advisories(parse_cmake_cache_file(Path(build_dir) / "CMakeCache.txt")))

    status = "error" if errors else ("warn" if warnings else "ok")
    return {
        "status": status,
        "host": {
            "platform": platform.platform(),
            "arch": platform.machine(),
            "cpus": cpus,
            "ram_gib": ram_gib,
        },
        "compilers": compilers,
        "compiler_mismatch": compiler_mismatch,
        "tools": {**tools, "cmake_version": cmake_ver},
        "active_environment": active_env,
        "inherited_prefixes": prefixes,
        "mlir": mlir,
        "recommended_resources": {
            "build_jobs": rec_build_jobs,
            "link_jobs": rec_link_jobs,
        },
        "errors": errors,
        "warnings": warnings,
        "recommendations": recommendations,
        "advisories": advisories,
    }


def render_doctor_report(report: Mapping[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, indent=2, sort_keys=True)

    host = report["host"]
    tools = report["tools"]
    comps = report["compilers"]
    mlir = report["mlir"]
    rec = report["recommended_resources"]
    act = report["active_environment"]

    lines: List[str] = [
        f"=== cp2k-dev doctor (status: {report['status'].upper()}) ===",
        f"Host:        {host['arch']} | {host['cpus']} CPUs | "
        + (f"{host['ram_gib']} GiB RAM" if host["ram_gib"] is not None else "RAM unknown")
        + f" (recommended: -j {rec['build_jobs']}, CP2K_LINK_JOBS={rec['link_jobs']})",
    ]
    for key, label in (("cc", "C"), ("cxx", "C++"), ("fc", "Fortran")):
        c = comps[key]
        if c["found"]:
            lines.append(
                f"Compiler {label:7s}: {c['path']} ({c['vendor']} {c['version'] or '?'}, {c['source']})"
            )
        else:
            lines.append(f"Compiler {label:7s}: MISSING ({c['path'] or 'unset'}, {c['source']})")

    fast_ld = tools["mold"] or tools["lld"] or "default"
    ccache = tools["ccache"] or tools["sccache"] or "none"
    lines.append(
        f"Build tools: cmake={tools['cmake_version'] or 'MISSING'} | "
        f"generator={'Ninja' if tools['ninja'] else 'Make'} | "
        f"linker={fast_ld} | cache={ccache}"
    )
    lines.append(f"MPI exec:    {tools['mpiexec'] or 'not found'}")

    env_tags = []
    if act["loaded_modules"]:
        env_tags.append(f"modules={len(act['loaded_modules'])}")
    if act["spack_env"]:
        env_tags.append(f"spack={act['spack_env']}")
    if act["pixi_environment"]:
        env_tags.append(f"pixi={act['pixi_environment']}")
    if act["conda_prefix"]:
        env_tags.append(f"conda={act['conda_prefix']}")
    if env_tags:
        lines.append("Active env:  " + ", ".join(env_tags))

    if report["inherited_prefixes"]:
        lines.append("Search prefixes (CMake resolves packages natively):")
        for p in report["inherited_prefixes"]:
            lines.append(f"  - {p['path']} ({p['source']})")
    else:
        lines.append("Search prefixes: default system/environment paths (CMake resolves packages natively)")

    if mlir["ready"]:
        lines.append(
            f"MLIR AOT:    READY ({mlir['python']} [{mlir['python_source']}], "
            f"target={mlir['host_target'] or 'auto'}, llvm={mlir['llvm_version'] or '?'}, "
            f"prefix={mlir['toolchain_prefix'] or '?'})"
        )
    else:
        lines.append(
            f"MLIR AOT:    MISSING (mandatory; provision with `tools/cp2k-dev configure --setup-mlir`, "
            f"pixi={mlir['pixi'] or 'not found'})"
        )

    for e in report["errors"]:
        lines.append(f"  [ERROR] {e}")
    for w in report["warnings"]:
        lines.append(f"  [WARN]  {w}")
    for r in report["recommendations"]:
        lines.append(f"  -> {r}")
    for a in report.get("advisories", []):
        lines.append(f"  [ADVISE] {a}")
    return "\n".join(lines)
