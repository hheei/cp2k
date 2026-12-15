# SPDX-License-Identifier: GPL-2.0-or-later
"""Read-only environment, toolchain, dependency, and resource diagnostics for cp2k-dev."""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _run_probe(cmd: Sequence[str], *, env: Optional[Mapping[str, str]] = None, timeout: int = 8) -> Tuple[int, str, str]:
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


def detect_memory_gib() -> Optional[float]:
    """Return total physical RAM in GiB (host-neutral, stdlib only)."""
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


def _which(name: str, env: Mapping[str, str]) -> Optional[str]:
    return shutil.which(name, path=env.get("PATH"))


def _probe_compiler(exe: Optional[str], env: Mapping[str, str]) -> Dict[str, Any]:
    if not exe:
        return {"found": False, "path": None, "vendor": None, "version": None, "major": None}
    path = exe if os.path.isabs(exe) and os.path.isfile(exe) else _which(exe, env)
    if not path:
        return {"found": False, "path": exe, "vendor": None, "version": None, "major": None}
    rc, out, err = _run_probe([path, "--version"], env=env)
    first_line = (out or err).splitlines()[0] if (out or err) else ""
    low = first_line.lower()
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
        "resolved": str(Path(path).resolve()),
        "vendor": vendor,
        "version": version,
        "major": major,
        "banner": first_line,
    }


def find_coherent_compiler_triplet(
    compilers: Mapping[str, Dict[str, Any]], env: Mapping[str, str]
) -> Optional[Dict[str, str]]:
    """If default GNU C/C++ and Fortran majors differ, locate a matching versioned triplet."""
    cc, cxx, fc = compilers["cc"], compilers["cxx"], compilers["fc"]
    if not (cc["found"] and cxx["found"] and fc["found"]):
        return None
    if not (cc["vendor"] == cxx["vendor"] == fc["vendor"] == "gnu"):
        return None
    if cc["major"] == cxx["major"] == fc["major"]:
        return {"cc": cc["path"], "cxx": cxx["path"], "fc": fc["path"]}
    # Prefer matching the installed gfortran major first, then gcc major.
    for target_major in (fc["major"], cc["major"]):
        if target_major is None:
            continue
        c_cand = _which(f"gcc-{target_major}", env)
        x_cand = _which(f"g++-{target_major}", env)
        f_cand = _which(f"gfortran-{target_major}", env)
        if c_cand and x_cand and f_cand:
            return {"cc": c_cand, "cxx": x_cand, "fc": f_cand}
    return None


def _parse_version_tuple(raw: Optional[str]) -> Tuple[int, ...]:
    if not raw:
        return ()
    nums = re.findall(r"\d+", raw)
    return tuple(int(n) for n in nums[:3])


def _extract_cmake_pkg_version(cmake_dir: Path) -> Optional[str]:
    for name in sorted(cmake_dir.glob("*Version*.cmake")) + sorted(cmake_dir.glob("*version*.cmake")):
        try:
            txt = name.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        m = re.search(r'PACKAGE_VERSION\s+"?([0-9]+(?:\.[0-9]+)*)"?', txt)
        if m:
            return m.group(1)
    return None


def _pkg_config_probe(pkg: str, env: Mapping[str, str], extra_pc_dirs: Sequence[Path]) -> Optional[Dict[str, Any]]:
    if not _which("pkg-config", env):
        return None
    pc_env = dict(env)
    existing = pc_env.get("PKG_CONFIG_PATH", "")
    dirs = [str(d) for d in extra_pc_dirs if d.is_dir()]
    if existing:
        dirs.append(existing)
    if dirs:
        pc_env["PKG_CONFIG_PATH"] = os.pathsep.join(dirs)
    rc, ver, _ = _run_probe(["pkg-config", "--modversion", pkg], env=pc_env)
    if rc != 0:
        return None
    _, libs, _ = _run_probe(["pkg-config", "--libs", pkg], env=pc_env)
    _, prefix, _ = _run_probe(["pkg-config", "--variable=prefix", pkg], env=pc_env)
    return {"package": pkg, "version": ver.strip(), "prefix": prefix.strip() or None, "libs": libs.strip()}


def discover_dependency_prefixes(
    repo: Optional[Path],
    build_dir: Optional[Path] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> List[Dict[str, str]]:
    """Discover existing dependency prefixes across worktree, workspace, Spack, HPC modules, and env."""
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

    # 1. Explicit CMAKE_PREFIX_PATH from environment
    for raw in env_map.get("CMAKE_PREFIX_PATH", "").replace(";", os.pathsep).split(os.pathsep):
        if raw.strip():
            add(raw.strip(), "env:CMAKE_PREFIX_PATH")

    # 2. Active Spack view / shared deps / HPC environment variables
    spack_env = env_map.get("SPACK_ENV")
    if spack_env:
        add(Path(spack_env) / ".spack-env" / "view", "spack:SPACK_ENV")
    for var in (
        "CP2K_DEPS_DIR",
        "CP2K_SPACK_VIEW",
        "DBCSR_ROOT",
        "LIBXC_ROOT",
        "FFTW_ROOT",
        "FFTW3_ROOT",
        "OPENBLAS_ROOT",
        "MKLROOT",
        "SCALAPACK_ROOT",
        "ELPA_ROOT",
        "LIBXSMM_ROOT",
    ):
        if env_map.get(var):
            add(env_map[var], f"env:{var}")
    # EasyBuild module roots (EBROOT*)
    for k, v in sorted(env_map.items()):
        if k.startswith("EBROOT") and v:
            add(v, f"module:{k}")

    # 3. Worktree-local ../deps, workspace-shared deps, and make_cp2k.sh spack view
    if repo is not None:
        add(repo.parent / "deps", "worktree:../deps")
        if repo.name == "worktree" and repo.parent.parent.name == "source":
            add(repo.parent.parent.parent / "deps", "workspace:deps")
        spack_view = repo / "spack" / "spack-env" / "view"
        add(spack_view, "repo:spack-view")
    if build_dir is not None:
        add(build_dir.parent / "deps", "build:../deps")
        add(build_dir.parent.parent / "deps", "worktree:deps")

    # 4. Active Conda / Pixi prefix (secondary)
    if env_map.get("CONDA_PREFIX"):
        add(env_map["CONDA_PREFIX"], "env:CONDA_PREFIX")

    return prefixes


def _probe_libraries(
    prefixes: Sequence[Mapping[str, str]],
    env: Mapping[str, str],
) -> Dict[str, Dict[str, Any]]:
    """Probe core CP2K HPC libraries across discovered prefixes, pkg-config, and system lib dirs."""
    pc_dirs: List[Path] = []
    lib_dirs: List[Tuple[Path, str]] = []
    for entry in prefixes:
        root = Path(entry["path"])
        src = entry["source"]
        for sub in ("lib/pkgconfig", "lib64/pkgconfig", "share/pkgconfig"):
            if (root / sub).is_dir():
                pc_dirs.append(root / sub)
        for sub in ("lib", "lib64"):
            if (root / sub).is_dir():
                lib_dirs.append((root / sub, src))

    # System multiarch directories (via gcc -print-multiarch when available, host-neutral)
    sys_lib_dirs: List[Tuple[Path, str]] = []
    gcc_exe = _which("gcc", env)
    if gcc_exe:
        rc, ma, _ = _run_probe([gcc_exe, "-print-multiarch"], env=env)
        if rc == 0 and ma:
            cand = Path("/usr/lib") / ma.strip()
            if cand.is_dir():
                sys_lib_dirs.append((cand, "system"))
    for cand in (Path("/usr/lib64"), Path("/usr/lib"), Path("/usr/local/lib")):
        if cand.is_dir() and all(cand != d for d, _ in sys_lib_dirs):
            sys_lib_dirs.append((cand, "system"))

    all_lib_dirs = list(lib_dirs) + sys_lib_dirs

    def find_lib_file(patterns: Sequence[str]) -> Optional[Tuple[Path, str]]:
        for ldir, src in all_lib_dirs:
            for pat in patterns:
                matches = sorted(ldir.glob(pat))
                if matches:
                    return matches[0], src
        return None

    libs: Dict[str, Dict[str, Any]] = {}

    # DBCSR (>= 2.8 required, >= 2.9 for CONFIG)
    dbcsr_info: Dict[str, Any] = {"found": False, "compatible": False, "min_version": "2.8"}
    for entry in prefixes:
        root = Path(entry["path"])
        for sub in ("lib/cmake/dbcsr", "lib64/cmake/dbcsr"):
            cdir = root / sub
            if cdir.is_dir():
                ver = _extract_cmake_pkg_version(cdir)
                vt = _parse_version_tuple(ver)
                compat = (not vt) or (vt >= (2, 8))
                dbcsr_info = {
                    "found": True,
                    "compatible": compat,
                    "version": ver,
                    "cmake_dir": str(cdir),
                    "source": entry["source"],
                    "min_version": "2.8",
                }
                break
        if dbcsr_info["found"]:
            break
    if not dbcsr_info["found"]:
        for ldir, src in sys_lib_dirs:
            cdir = ldir / "cmake" / "dbcsr"
            if cdir.is_dir():
                ver = _extract_cmake_pkg_version(cdir)
                vt = _parse_version_tuple(ver)
                dbcsr_info = {
                    "found": True,
                    "compatible": (not vt) or (vt >= (2, 8)),
                    "version": ver,
                    "cmake_dir": str(cdir),
                    "source": src,
                    "min_version": "2.8",
                }
                break
    libs["dbcsr"] = dbcsr_info

    # Libxc (>= 7.0 required)
    libxc_info: Dict[str, Any] = {"found": False, "compatible": False, "min_version": "7.0"}
    for entry in prefixes:
        root = Path(entry["path"])
        for sub in ("lib/cmake/Libxc", "lib64/cmake/Libxc"):
            cdir = root / sub
            if cdir.is_dir():
                ver = _extract_cmake_pkg_version(cdir)
                vt = _parse_version_tuple(ver)
                libxc_info = {
                    "found": True,
                    "compatible": (not vt) or (vt >= (7, 0)),
                    "version": ver,
                    "cmake_dir": str(cdir),
                    "source": entry["source"],
                    "min_version": "7.0",
                }
                break
        if libxc_info["found"]:
            break
    if not libxc_info["found"]:
        pc = _pkg_config_probe("libxcf03", env, pc_dirs) or _pkg_config_probe("libxc", env, pc_dirs)
        if pc:
            vt = _parse_version_tuple(pc["version"])
            libxc_info = {
                "found": True,
                "compatible": (not vt) or (vt >= (7, 0)),
                "version": pc["version"],
                "prefix": pc["prefix"],
                "source": "pkg-config",
                "min_version": "7.0",
            }
    libs["libxc"] = libxc_info

    # FFTW3
    fftw_pc = _pkg_config_probe("fftw3", env, pc_dirs)
    fftw_lib = find_lib_file(("libfftw3.so", "libfftw3.a", "libfftw3.dylib"))
    fftw_omp = find_lib_file(("libfftw3_omp.so", "libfftw3_omp.a", "libfftw3_omp.dylib"))
    libs["fftw3"] = {
        "found": bool(fftw_pc or fftw_lib),
        "version": fftw_pc["version"] if fftw_pc else None,
        "library": str(fftw_lib[0]) if fftw_lib else None,
        "openmp_lib": str(fftw_omp[0]) if fftw_omp else None,
        "source": fftw_lib[1] if fftw_lib else ("pkg-config" if fftw_pc else None),
    }

    # BLAS / LAPACK
    mkl_lib = find_lib_file(("libmkl_rt.so", "libmkl_core.so"))
    openblas_lib = find_lib_file(("libopenblas.so", "libopenblas.dylib"))
    blas_pc = _pkg_config_probe("openblas", env, pc_dirs) or _pkg_config_probe("blas", env, pc_dirs)
    if mkl_lib:
        libs["blas_lapack"] = {
            "found": True,
            "vendor": "MKL",
            "library": str(mkl_lib[0]),
            "source": mkl_lib[1],
        }
    elif openblas_lib:
        libs["blas_lapack"] = {
            "found": True,
            "vendor": "OpenBLAS",
            "library": str(openblas_lib[0]),
            "version": blas_pc["version"] if blas_pc else None,
            "source": openblas_lib[1],
        }
    elif blas_pc:
        libs["blas_lapack"] = {
            "found": True,
            "vendor": blas_pc["package"],
            "version": blas_pc["version"],
            "source": "pkg-config",
        }
    else:
        libs["blas_lapack"] = {"found": False, "vendor": None, "library": None, "source": None}

    # ScaLAPACK
    scalapack_lib = find_lib_file(
        ("libscalapack-openmpi.so", "libscalapack.so", "libmkl_scalapack_lp64.so", "libscalapack.a")
    )
    scalapack_pc = _pkg_config_probe("scalapack-openmpi", env, pc_dirs) or _pkg_config_probe(
        "scalapack", env, pc_dirs
    )
    libs["scalapack"] = {
        "found": bool(scalapack_lib or scalapack_pc),
        "library": str(scalapack_lib[0]) if scalapack_lib else None,
        "version": scalapack_pc["version"] if scalapack_pc else None,
        "source": scalapack_lib[1] if scalapack_lib else ("pkg-config" if scalapack_pc else None),
    }

    # Optional LIBXS / LIBXSMM
    libxs_lib = find_lib_file(("libxs.so", "libxs.a"))
    libxsmm_lib = find_lib_file(("libxsmm.so", "libxsmm.a"))
    libs["libxs"] = {"found": bool(libxs_lib), "library": str(libxs_lib[0]) if libxs_lib else None}
    libs["libxsmm"] = {"found": bool(libxsmm_lib), "library": str(libxsmm_lib[0]) if libxsmm_lib else None}

    return libs


def probe_mlir_environment(
    repo: Optional[Path],
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Probe MLIR Python bindings, LLVM 20 backend tools, Pixi, and host target."""
    env_map = env if env is not None else os.environ
    pixi_exe = _which("pixi", env_map)

    candidates: List[Tuple[Path, str]] = []
    if env_map.get("MLIR_PYTHON"):
        candidates.append((Path(env_map["MLIR_PYTHON"]).expanduser(), "env:MLIR_PYTHON"))
    if env_map.get("CONDA_PREFIX"):
        candidates.append((Path(env_map["CONDA_PREFIX"]) / "bin" / "python3", "env:CONDA_PREFIX"))
    if env_map.get("PIXI_PROJECT_ROOT"):
        candidates.append(
            (Path(env_map["PIXI_PROJECT_ROOT"]) / ".pixi" / "envs" / "default" / "bin" / "python3", "env:PIXI_PROJECT_ROOT")
        )
    if repo is not None:
        cur = repo.resolve()
        while True:
            cand = cur / "dependencies" / "mlir-20-python" / ".pixi" / "envs" / "default" / "bin" / "python3"
            if cand.is_file():
                candidates.append((cand, "workspace:dependencies/mlir-20-python"))
                break
            if cur.parent == cur:
                break
            cur = cur.parent

    python_path: Optional[str] = None
    python_source: Optional[str] = None
    bindings_ok = False
    llvm_summary: Optional[str] = None
    host_target: Optional[str] = None
    toolchain_prefix: Optional[str] = None

    sched_dir = (repo / "mlir" / "schedule-library") if repo is not None else None
    for cand, src in candidates:
        if not cand.is_file():
            continue
        probe_code = (
            "import json, sys; "
            "import mlir.ir as ir; "
            f"sys.path.insert(0, {str(sched_dir)!r}); "
            "import toolchain as tc; "
            "t = tc.discover_toolchain(); "
            "tgt = tc.detect_host_target(); "
            "print(json.dumps({'prefix': t.prefix_label, 'llvm': t.version_summary(), 'target': tgt}))"
            if (sched_dir is not None and (sched_dir / "toolchain.py").is_file())
            else "import mlir.ir; print('{}')"
        )
        rc, out, _ = _run_probe([str(cand), "-c", probe_code], env=env_map, timeout=12)
        if rc == 0:
            python_path = str(cand.resolve())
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

    return {
        "ready": bindings_ok,
        "python": python_path,
        "python_source": python_source,
        "toolchain_prefix": toolchain_prefix,
        "llvm_version": llvm_summary,
        "host_target": host_target,
        "pixi": pixi_exe,
        "manifest": str(repo / "mlir" / "toolchain" / "pixi.toml")
        if (repo is not None and (repo / "mlir" / "toolchain" / "pixi.toml").is_file())
        else None,
    }


def collect_doctor_report(
    repo: Optional[Path],
    build_dir: Optional[Path] = None,
    *,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Collect read-only diagnostics covering compilers, build tools, deps, MLIR, HPC env, and RAM."""
    env_map = env if env is not None else os.environ
    cpus = os.cpu_count() or 1
    ram_gib = detect_memory_gib()

    cc_name = env_map.get("CC") or "gcc"
    cxx_name = env_map.get("CXX") or "g++"
    fc_name = env_map.get("FC") or "gfortran"
    compilers = {
        "cc": _probe_compiler(cc_name, env_map),
        "cxx": _probe_compiler(cxx_name, env_map),
        "fc": _probe_compiler(fc_name, env_map),
    }
    coherent = find_coherent_compiler_triplet(compilers, env_map)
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
        "spack": _which("spack", env_map),
        "pixi": _which("pixi", env_map),
    }
    cmake_ver = None
    if tools["cmake"]:
        rc, out, _ = _run_probe([tools["cmake"], "--version"], env=env_map)
        if rc == 0 and out:
            m = re.search(r"(\d+\.\d+(?:\.\d+)?)", out)
            if m:
                cmake_ver = m.group(1)

    prefixes = discover_dependency_prefixes(repo, build_dir, env=env_map)
    libraries = _probe_libraries(prefixes, env_map)
    mlir = probe_mlir_environment(repo, env=env_map)

    loaded_modules = [m for m in env_map.get("LOADEDMODULES", "").split(":") if m]
    hpc_env = {
        "loaded_modules": loaded_modules,
        "spack_env": env_map.get("SPACK_ENV") or None,
        "conda_prefix": env_map.get("CONDA_PREFIX") or None,
        "slurm_job_id": env_map.get("SLURM_JOB_ID") or None,
    }

    # Resource-aware parallelism recommendations
    if ram_gib is not None:
        rec_build_jobs = max(1, min(cpus, int(ram_gib // 2.0) or 1, 16))
        rec_link_jobs = 1 if ram_gib < 16.0 else 2
    else:
        rec_build_jobs = min(cpus, 8)
        rec_link_jobs = 2

    warnings: List[str] = []
    errors: List[str] = []
    recommendations: List[str] = []

    for key, label in (("cc", "C compiler"), ("cxx", "C++ compiler"), ("fc", "Fortran compiler")):
        if not compilers[key]["found"]:
            errors.append(f"Missing {label} ({key.upper()}={compilers[key]['path'] or 'unset'}).")
    if not tools["cmake"]:
        errors.append("Missing required build tool: cmake (>= 3.24).")
    elif cmake_ver and _parse_version_tuple(cmake_ver) < (3, 24):
        errors.append(f"CMake {cmake_ver} is older than required minimum 3.24.")

    if compiler_mismatch:
        msg = (
            f"GNU compiler major version mismatch: CC={compilers['cc']['version']} vs "
            f"FC={compilers['fc']['version']} (can cause libgomp/ASan runtime mismatches)."
        )
        warnings.append(msg)
        if coherent:
            recommendations.append(
                f"Use coherent compilers: --cc {coherent['cc']} --cxx {coherent['cxx']} --fc {coherent['fc']}"
            )

    if not tools["ninja"]:
        warnings.append("Ninja not found; falling back to Makefiles increases incremental rebuild latency.")
    if not (tools["mold"] or tools["lld"]):
        warnings.append("Neither mold nor lld found; GNU ld.bfd links libcp2k.so ~4x slower and uses ~500+ MiB RSS.")
    if not (tools["ccache"] or tools["sccache"]):
        warnings.append("Neither ccache nor sccache found; C/C++ rebuilds across profiles will not be cached.")

    if not libraries["dbcsr"]["found"]:
        warnings.append("DBCSR (>= 2.8) not found in discovered prefixes; supply -DDBCSR_DIR or build dependencies first.")
    elif not libraries["dbcsr"]["compatible"]:
        warnings.append(
            f"Discovered DBCSR {libraries['dbcsr'].get('version')} is older than required >= 2.8 "
            f"({libraries['dbcsr'].get('cmake_dir')}); build DBCSR >= 2.9 into ../deps or use Spack."
        )

    if libraries["libxc"]["found"] and not libraries["libxc"]["compatible"]:
        warnings.append(
            f"Discovered Libxc {libraries['libxc'].get('version')} is older than required >= 7.0; "
            "build Libxc 7+ into ../deps or disable with --no-libxc."
        )

    if not mlir["ready"]:
        if mlir["pixi"] and mlir["manifest"]:
            recommendations.append(
                "Provision locked MLIR Python bindings once: tools/cp2k-dev configure --setup-mlir --dry-run"
            )
        else:
            warnings.append(
                "MLIR Python bindings not discovered (optional; CP2K builds cleanly with -DCP2K_USE_MLIR=OFF)."
            )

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
        "coherent_triplet": coherent,
        "compiler_mismatch": compiler_mismatch,
        "tools": {**tools, "cmake_version": cmake_ver},
        "hpc_env": hpc_env,
        "dependency_prefixes": prefixes,
        "libraries": libraries,
        "mlir": mlir,
        "recommended_resources": {
            "build_jobs": rec_build_jobs,
            "link_jobs": rec_link_jobs,
        },
        "errors": errors,
        "warnings": warnings,
        "recommendations": recommendations,
    }


def render_doctor_report(report: Mapping[str, Any], *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(report, indent=2, sort_keys=True)

    host = report["host"]
    tools = report["tools"]
    comps = report["compilers"]
    libs = report["libraries"]
    mlir = report["mlir"]
    rec = report["recommended_resources"]

    lines: List[str] = [
        f"=== cp2k-dev doctor (status: {report['status'].upper()}) ===",
        f"Host:        {host['arch']} | {host['cpus']} CPUs | "
        + (f"{host['ram_gib']} GiB RAM" if host["ram_gib"] is not None else "RAM unknown")
        + f" (recommended: -j {rec['build_jobs']}, CP2K_LINK_JOBS={rec['link_jobs']})",
    ]
    for key, label in (("cc", "C"), ("cxx", "C++"), ("fc", "Fortran")):
        c = comps[key]
        if c["found"]:
            lines.append(f"Compiler {label:7s}: {c['path']} ({c['vendor']} {c['version'] or '?'})")
        else:
            lines.append(f"Compiler {label:7s}: MISSING ({c['path'] or 'unset'})")

    fast_ld = tools["mold"] or tools["lld"] or "default (ld.bfd)"
    ccache = tools["ccache"] or tools["sccache"] or "none"
    lines.append(
        f"Build tools: cmake={tools['cmake_version'] or 'MISSING'} | "
        f"generator={'Ninja' if tools['ninja'] else 'Make'} | "
        f"linker={fast_ld} | cache={ccache}"
    )
    lines.append(f"MPI exec:    {tools['mpiexec'] or 'not found'}")

    hpc = report["hpc_env"]
    env_tags = []
    if hpc["loaded_modules"]:
        env_tags.append(f"modules={len(hpc['loaded_modules'])}")
    if hpc["spack_env"]:
        env_tags.append(f"spack={hpc['spack_env']}")
    if hpc["conda_prefix"]:
        env_tags.append(f"conda={hpc['conda_prefix']}")
    if env_tags:
        lines.append("HPC / Envs:  " + ", ".join(env_tags))

    if report["dependency_prefixes"]:
        lines.append("Dependency prefixes:")
        for p in report["dependency_prefixes"]:
            lines.append(f"  - {p['path']} ({p['source']})")

    lines.append("Libraries:")
    for name in ("blas_lapack", "scalapack", "fftw3", "dbcsr", "libxc", "libxs", "libxsmm"):
        info = libs.get(name, {})
        if not info.get("found"):
            lines.append(f"  - {name:12s}: not found")
            continue
        ver = f" {info['version']}" if info.get("version") else ""
        compat = ""
        if "compatible" in info and not info["compatible"]:
            compat = f" [INCOMPATIBLE: requires >= {info.get('min_version')}]"
        loc = info.get("cmake_dir") or info.get("library") or info.get("prefix") or info.get("vendor") or ""
        src = f" ({info['source']})" if info.get("source") else ""
        lines.append(f"  - {name:12s}: OK{ver}{compat} -> {loc}{src}")

    if mlir["ready"]:
        lines.append(
            f"MLIR AOT:    READY ({mlir['python']}, target={mlir['host_target'] or 'auto'}, "
            f"llvm={mlir['llvm_version'] or '?'}, prefix={mlir['toolchain_prefix'] or '?'})"
        )
    else:
        lines.append(
            f"MLIR AOT:    not provisioned (pixi={mlir['pixi'] or 'not found'}; optional via -DCP2K_USE_MLIR=OFF)"
        )

    if report["errors"]:
        lines.append("Errors:")
        for e in report["errors"]:
            lines.append(f"  [ERROR] {e}")
    if report["warnings"]:
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"  [WARN]  {w}")
    if report["recommendations"]:
        lines.append("Recommendations:")
        for r in report["recommendations"]:
            lines.append(f"  -> {r}")
    return "\n".join(lines)


_FYPP_MARKER_RE = re.compile(r"(^|\n)[ \t]*(?:#:|\$:|@:|#!)|\$\{|@\{")


def detect_new_fypp_files(
    repo: Path, build_dir: Path, changed_files: Sequence[str]
) -> List[str]:
    """Detect modified src/*.F files that now contain fypp directives without a fypp Ninja rule."""
    ninja_file = build_dir / "build.ninja"
    if not ninja_file.is_file():
        return []
    candidates = [f for f in changed_files if f.startswith("src/") and f.endswith(".F")]
    if not candidates:
        return []
    try:
        ninja_txt = ninja_file.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    needs_reconf: List[str] = []
    for rel in candidates:
        fpath = repo / rel
        if not fpath.is_file():
            continue
        try:
            src_txt = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not _FYPP_MARKER_RE.search(src_txt):
            continue
        # When routed through fypp, build.ninja has a CUSTOM_COMMAND producing `src/<rel>`
        if f"build {rel} |" not in ninja_txt and f"build {rel}:" not in ninja_txt:
            needs_reconf.append(rel)
    return needs_reconf
