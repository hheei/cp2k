# SPDX-License-Identifier: GPL-2.0-or-later
"""Orthogonal CMake configure, Pixi MLIR bootstrap, install, and optional release bundling."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .env_doctor import collect_doctor_report


def _fmt_cmd(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(tok)) for tok in cmd)


def default_mlir_env_dir(repo: Path) -> Path:
    """Resolve the shared external MLIR Pixi environment path outside git worktrees."""
    # Multi-worktree layout: <workspace>/source/<variant>/worktree -> <workspace>/dependencies/mlir-20-python
    if repo.name == "worktree" and repo.parent.parent.name == "source":
        return (repo.parent.parent.parent / "dependencies" / "mlir-20-python").resolve()
    return (repo.parent / "dependencies" / "mlir-20-python").resolve()


def setup_mlir_pixi_env(
    repo: Path,
    *,
    env_dir: Optional[Path] = None,
    dry_run: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[int, Path, List[str]]:
    """Provision the locked MLIR 20 Python environment via upstream pixi outside git worktrees."""
    env_map = env if env is not None else os.environ
    src_dir = repo / "mlir" / "toolchain"
    toml_src = src_dir / "pixi.toml"
    lock_src = src_dir / "pixi.lock"
    if not toml_src.is_file() or not lock_src.is_file():
        raise RuntimeError(f"Missing MLIR pixi manifest/lockfile under {src_dir}")

    target_dir = (env_dir or default_mlir_env_dir(repo)).expanduser().resolve()
    pixi_exe = shutil.which("pixi", path=env_map.get("PATH"))
    if not pixi_exe and not dry_run:
        raise RuntimeError(
            "pixi executable not found on PATH. Install pixi (https://pixi.sh) or pass --mlir-python."
        )
    cmd = [
        pixi_exe or "pixi",
        "install",
        "--locked",
        "--manifest-path",
        str(target_dir / "pixi.toml"),
    ]
    if dry_run:
        return 0, target_dir / ".pixi" / "envs" / "default" / "bin" / "python3", cmd

    target_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in ((toml_src, target_dir / "pixi.toml"), (lock_src, target_dir / "pixi.lock")):
        if not dst.is_file() or dst.read_bytes() != src.read_bytes():
            shutil.copy2(src, dst)
    print(f"[cp2k-dev] Provisioning MLIR 20 Python environment -> {target_dir}", flush=True)
    print(f"[cp2k-dev] $ {_fmt_cmd(cmd)}", flush=True)
    res = subprocess.run(cmd, env=dict(env_map))
    return res.returncode, target_dir / ".pixi" / "envs" / "default" / "bin" / "python3", cmd


def build_configure_plan(
    repo: Path,
    *,
    build_dir: Path,
    install_prefix: Path,
    profile_spec: Optional[Any] = None,
    build_type: Optional[str] = None,
    enable_mlir: Optional[bool] = None,
    mlir_target: str = "auto",
    mlir_mcpu: str = "",
    mlir_python: Optional[str] = None,
    mlir_cache_dir: Optional[Path] = None,
    enable_mpi: Optional[bool] = None,
    enable_tric: Optional[bool] = None,
    enable_libxc: Optional[bool] = None,
    enable_fftw: Optional[bool] = None,
    cc: Optional[str] = None,
    cxx: Optional[str] = None,
    fc: Optional[str] = None,
    linker: str = "auto",
    compiler_cache: str = "auto",
    extra_prefix_paths: Sequence[str] = (),
    extra_cmake_args: Sequence[str] = (),
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Build an orthogonal CMake configure command reusing discovered dependencies & profiles."""
    env_map = env if env is not None else os.environ
    report = collect_doctor_report(repo, build_dir, env=env_map)
    tools = report["tools"]
    libs = report["libraries"]
    mlir_info = report["mlir"]

    generator = "Ninja" if tools["ninja"] else "Unix Makefiles"

    # Coherent compiler selection (respect explicit flags, else fix GCC/GFortran major mismatch automatically)
    coherent = report.get("coherent_triplet")
    auto_fixed_mismatch = bool(not (cc or cxx or fc) and report["compiler_mismatch"] and coherent)
    eff_cc = cc or (coherent["cc"] if auto_fixed_mismatch else report["compilers"]["cc"]["path"])
    eff_cxx = cxx or (coherent["cxx"] if auto_fixed_mismatch else report["compilers"]["cxx"]["path"])
    eff_fc = fc or (coherent["fc"] if auto_fixed_mismatch else report["compilers"]["fc"]["path"])

    # Build type & profile flags (orthogonal)
    eff_build_type = build_type or (profile_spec.cmake_build_type if profile_spec is not None else "Release")

    # Feature auto-detection with explicit overrides
    eff_mpi = enable_mpi if enable_mpi is not None else bool(tools["mpiexec"] and libs["scalapack"]["found"])
    eff_fftw = enable_fftw if enable_fftw is not None else bool(libs["fftw3"]["found"])
    eff_libxc = (
        enable_libxc
        if enable_libxc is not None
        else bool(libs["libxc"]["found"] and libs["libxc"].get("compatible", False))
    )
    eff_tric = (
        enable_tric
        if enable_tric is not None
        else (repo / "plugins" / "tric" / "CMakeLists.txt").is_file()
    )
    eff_mlir_py = mlir_python or mlir_info.get("python")
    eff_mlir = enable_mlir if enable_mlir is not None else bool(mlir_info["ready"] or mlir_python)

    prefix_paths: List[str] = []
    for raw in extra_prefix_paths:
        p = str(Path(raw).expanduser().resolve())
        if p not in prefix_paths:
            prefix_paths.append(p)
    for entry in report["dependency_prefixes"]:
        if entry["path"] not in prefix_paths:
            prefix_paths.append(entry["path"])

    cmd: List[str] = [
        "cmake",
        "-S",
        str(repo.resolve()),
        "-B",
        str(build_dir.resolve()),
        "-G",
        generator,
        f"-DCMAKE_BUILD_TYPE={eff_build_type}",
        f"-DCMAKE_INSTALL_PREFIX={install_prefix.resolve()}",
        "-DBUILD_SHARED_LIBS=ON",
        "-DCP2K_USE_EVERYTHING=OFF",
        f"-DCP2K_USE_MPI={'ON' if eff_mpi else 'OFF'}",
        f"-DCP2K_USE_FFTW3={'ON' if eff_fftw else 'OFF'}",
        f"-DCP2K_USE_LIBXC={'ON' if eff_libxc else 'OFF'}",
        f"-DCP2K_USE_TRIC={'ON' if eff_tric else 'OFF'}",
        f"-DCP2K_USE_MLIR={'ON' if eff_mlir else 'OFF'}",
        f"-DCP2K_LINKER={linker}",
        f"-DCP2K_COMPILER_CACHE={compiler_cache}",
    ]

    if eff_cc:
        cmd.append(f"-DCMAKE_C_COMPILER={eff_cc}")
    if eff_cxx:
        cmd.append(f"-DCMAKE_CXX_COMPILER={eff_cxx}")
    if eff_fc:
        cmd.append(f"-DCMAKE_Fortran_COMPILER={eff_fc}")
    if prefix_paths:
        cmd.append(f"-DCMAKE_PREFIX_PATH={';'.join(prefix_paths)}")

    # Reuse discovered compatible DBCSR & Libxc CMake configs directly
    if libs["dbcsr"]["found"] and libs["dbcsr"].get("compatible") and libs["dbcsr"].get("cmake_dir"):
        cmd.append("-DCP2K_USE_DBCSR_CONFIG=ON")
        cmd.append(f"-DDBCSR_DIR={libs['dbcsr']['cmake_dir']}")
    if eff_libxc and libs["libxc"].get("cmake_dir"):
        cmd.append(f"-DLibxc_DIR={libs['libxc']['cmake_dir']}")
    if eff_tric:
        cmd.append("-DTRIC_BUILD_TESTS=ON")

    # BLAS/LAPACK/ScaLAPACK reuse when concrete libraries are discovered
    blas = libs["blas_lapack"]
    if blas.get("vendor") == "OpenBLAS" and blas.get("library"):
        cmd.extend(
            [
                "-DCP2K_BLAS_VENDOR=CUSTOM",
                f"-DCP2K_BLAS_LINK_LIBRARIES={blas['library']}",
                f"-DCP2K_LAPACK_LINK_LIBRARIES={blas['library']}",
            ]
        )
    if eff_mpi and libs["scalapack"].get("library"):
        cmd.extend(
            [
                "-DCP2K_SCALAPACK_VENDOR=GENERIC",
                f"-DCP2K_SCALAPACK_LINK_LIBRARIES={libs['scalapack']['library']}",
            ]
        )

    if eff_mlir:
        cmd.append(f"-DCP2K_MLIR_TARGET={mlir_target}")
        if mlir_mcpu:
            cmd.append(f"-DCP2K_MLIR_MCPU={mlir_mcpu}")
        if eff_mlir_py:
            cmd.append(f"-DCP2K_MLIR_PYTHON={eff_mlir_py}")
        if mlir_cache_dir is not None:
            cmd.append(f"-DCP2K_MLIR_CACHE_DIR={mlir_cache_dir.resolve()}")

    # Install RPATH for relocatable/clean installed binaries
    rpath_parts = ["$ORIGIN/../lib"]
    for p in prefix_paths:
        lib_p = Path(p) / "lib"
        if lib_p.is_dir():
            rpath_parts.append(str(lib_p))
    cmd.append(f"-DCMAKE_INSTALL_RPATH={';'.join(rpath_parts)}")

    # Apply orthogonal profile flags when --profile is requested
    if profile_spec is not None:
        if profile_spec.c_flags:
            cmd.append(f"-DCMAKE_C_FLAGS={' '.join(profile_spec.c_flags)}")
        if profile_spec.cxx_flags:
            cmd.append(f"-DCMAKE_CXX_FLAGS={' '.join(profile_spec.cxx_flags)}")
        if profile_spec.fortran_flags:
            cmd.append(f"-DCMAKE_Fortran_FLAGS={' '.join(profile_spec.fortran_flags)}")
        if profile_spec.linker_flags:
            lf = " ".join(profile_spec.linker_flags)
            cmd.append(f"-DCMAKE_EXE_LINKER_FLAGS={lf}")
            cmd.append(f"-DCMAKE_SHARED_LINKER_FLAGS={lf}")
        cmd.extend(profile_spec.cmake_args)

    cmd.extend(extra_cmake_args)

    filtered_warnings = [
        w
        for w in report["warnings"]
        if not (auto_fixed_mismatch and w.startswith("GNU compiler major version mismatch:"))
    ]
    notes: List[str] = []
    if auto_fixed_mismatch:
        notes.append(
            f"Resolved default GNU compiler mismatch automatically: using {eff_cc}, {eff_cxx}, {eff_fc}"
        )

    return {
        "repo": str(repo.resolve()),
        "build_dir": str(build_dir.resolve()),
        "install_prefix": str(install_prefix.resolve()),
        "generator": generator,
        "build_type": eff_build_type,
        "profile": profile_spec.name if profile_spec is not None else None,
        "features": {
            "mpi": eff_mpi,
            "fftw3": eff_fftw,
            "libxc": eff_libxc,
            "tric": eff_tric,
            "mlir": eff_mlir,
            "mlir_target": mlir_target if eff_mlir else None,
            "mlir_mcpu": mlir_mcpu or ("portable" if eff_mlir else None),
        },
        "compilers": {"cc": eff_cc, "cxx": eff_cxx, "fc": eff_fc},
        "command": cmd,
        "notes": notes,
        "warnings": filtered_warnings,
        "errors": report["errors"],
    }


def run_configure(
    plan: Mapping[str, Any],
    *,
    reconfigure: bool = False,
    dry_run: bool = False,
    as_json: bool = False,
    lock_ctx_factory: Optional[Callable[[Path], Any]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> int:
    """Execute a CMake configure plan safely without silently clearing an existing cache."""
    bdir = Path(plan["build_dir"])
    already = (bdir / "CMakeCache.txt").is_file() and (
        (bdir / "build.ninja").is_file() or (bdir / "Makefile").is_file()
    )
    if as_json and dry_run:
        print(json.dumps({**plan, "already_configured": already}, indent=2, sort_keys=True))
        return 0

    print(f"=== cp2k-dev configure ({plan['build_type']} / {plan['generator']}) ===")
    print(f"Build dir:      {plan['build_dir']} ({'already configured' if already else 'new'})")
    print(f"Install prefix: {plan['install_prefix']}")
    feat = plan["features"]
    enabled = [k for k in ("mpi", "fftw3", "libxc", "tric", "mlir") if feat.get(k)]
    print(f"Features:       {', '.join(enabled) if enabled else 'minimal serial'}")
    print(f"Command:        {_fmt_cmd(plan['command'])}")
    for n in plan.get("notes", ()):
        print(f"  [INFO] {n}")
    for w in plan.get("warnings", ()):
        print(f"  [WARN] {w}")

    if dry_run:
        return 0
    if already and not reconfigure:
        print(
            f"[cp2k-dev] Build directory is already configured: {bdir}\n"
            "  Pass --reconfigure to update CMake options in place, or --build-dir <new-dir> for a fresh tree."
        )
        return 0

    bdir.mkdir(parents=True, exist_ok=True)
    run_env = dict(env if env is not None else os.environ)
    run_env["PYTHONDONTWRITEBYTECODE"] = "1"
    if lock_ctx_factory is not None:
        with lock_ctx_factory(bdir):
            res = subprocess.run(plan["command"], env=run_env)
            return res.returncode
    res = subprocess.run(plan["command"], env=run_env)
    return res.returncode


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def create_release_bundle(
    install_root: Path,
    archive_path: Path,
    *,
    metadata: Mapping[str, Any],
) -> Dict[str, Any]:
    """Package an installed CP2K prefix into a reproducible archive with manifest and SHA-256."""
    archive_path = archive_path.expanduser().resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    bundle_name = archive_path.name
    for suffix in (".tar.zst", ".tar.gz", ".tgz", ".tar.xz"):
        if bundle_name.endswith(suffix):
            bundle_name = bundle_name[: -len(suffix)]
            break

    manifest_path = install_root / "BUILD_MANIFEST.json"
    manifest = {
        "schema": "cp2k-release-bundle-v1",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arch": platform.machine(),
        "system": platform.system().lower(),
        **metadata,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compute SHA256SUMS for all regular files inside install_root
    sums: List[str] = []
    for p in sorted(install_root.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(install_root).as_posix()
            sums.append(f"{_sha256_file(p)}  {rel}")
    (install_root / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    if archive_path.name.endswith(".tar.zst"):
        zstd_exe = shutil.which("zstd")
        tar_exe = shutil.which("tar")
        if not zstd_exe or not tar_exe:
            raise RuntimeError("Creating .tar.zst bundle requires 'tar' and 'zstd' on PATH (or use .tar.gz).")
        with tempfile.TemporaryDirectory(prefix="cp2k-bundle-") as td:
            stage = Path(td) / bundle_name
            os.symlink(install_root.resolve(), stage)
            res = subprocess.run(
                [tar_exe, "-C", td, "-h", "--zstd", "-cf", str(archive_path), bundle_name],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"tar --zstd failed: {res.stderr.strip()}")
    else:
        mode = "w:xz" if archive_path.name.endswith(".tar.xz") else "w:gz"
        with tarfile.open(archive_path, mode) as tf:
            tf.add(install_root, arcname=bundle_name)

    return {
        "archive": str(archive_path),
        "size_bytes": archive_path.stat().st_size,
        "sha256": _sha256_file(archive_path),
        "files_hashed": len(sums),
        "manifest": manifest,
    }


def run_install(
    repo: Path,
    build_dir: Path,
    *,
    cp2k_ext: str,
    prefix: Path,
    jobs: int,
    skip_build: bool = False,
    all_targets: bool = False,
    verify: bool = True,
    bundle_path: Optional[Path] = None,
    dry_run: bool = False,
    as_json: bool = False,
    build_metadata: Optional[Mapping[str, Any]] = None,
    lock_ctx_factory: Optional[Callable[[Path], Any]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> int:
    """Build (optional), install via `cmake --install`, verify binary, and optionally bundle."""
    prefix = prefix.expanduser().resolve()
    build_targets = [] if all_targets else ["cp2k-bin"]
    build_cmd = ["cmake", "--build", str(build_dir), "--parallel", str(jobs)]
    if build_targets:
        build_cmd.extend(["--target", *build_targets])
    install_cmd = ["cmake", "--install", str(build_dir), "--prefix", str(prefix)]
    installed_bin = prefix / "bin" / f"cp2k.{cp2k_ext}"

    payload: Dict[str, Any] = {
        "build_dir": str(build_dir),
        "prefix": str(prefix),
        "installed_binary": str(installed_bin),
        "skip_build": skip_build,
        "build_command": None if skip_build else build_cmd,
        "install_command": install_cmd,
        "bundle": str(bundle_path.expanduser().resolve()) if bundle_path else None,
    }
    if dry_run:
        if as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"=== cp2k-dev install (dry-run) ===")
            if not skip_build:
                print(f"Build:   {_fmt_cmd(build_cmd)}")
            print(f"Install: {_fmt_cmd(install_cmd)}")
            if bundle_path:
                print(f"Bundle:  {bundle_path.expanduser().resolve()}")
        return 0

    run_env = dict(env if env is not None else os.environ)
    run_env["PYTHONDONTWRITEBYTECODE"] = "1"

    def _do_work() -> int:
        if not skip_build:
            print(f"[cp2k-dev] $ {_fmt_cmd(build_cmd)}", flush=True)
            rc_b = subprocess.run(build_cmd, env=run_env).returncode
            if rc_b != 0:
                return rc_b
        print(f"[cp2k-dev] $ {_fmt_cmd(install_cmd)}", flush=True)
        rc_i = subprocess.run(install_cmd, env=run_env).returncode
        if rc_i != 0:
            return rc_i
        return 0

    if lock_ctx_factory is not None:
        with lock_ctx_factory(build_dir):
            rc = _do_work()
    else:
        rc = _do_work()
    if rc != 0:
        return rc

    verified = False
    version_line = None
    if verify and installed_bin.is_file():
        v_env = dict(run_env)
        ld_extra = str(prefix / "lib")
        v_env["LD_LIBRARY_PATH"] = f"{ld_extra}:{v_env['LD_LIBRARY_PATH']}" if v_env.get("LD_LIBRARY_PATH") else ld_extra
        res_v = subprocess.run([str(installed_bin), "--version"], env=v_env, capture_output=True, text=True)
        verified = res_v.returncode == 0
        if res_v.stdout.strip():
            version_line = res_v.stdout.strip().splitlines()[0].strip()
        if not verified:
            print(f"[cp2k-dev] ERROR: installed binary verification failed: {installed_bin}", flush=True)
            return res_v.returncode or 1

    bundle_info = None
    if bundle_path is not None:
        meta = dict(build_metadata or {})
        if version_line:
            meta["cp2k_version_banner"] = version_line
        bundle_info = create_release_bundle(prefix, bundle_path, metadata=meta)

    payload.update({"verified": verified, "version_line": version_line, "bundle_info": bundle_info})
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"[cp2k-dev] Installed CP2K to {prefix} (binary={installed_bin}, verified={verified})")
        if bundle_info:
            print(
                f"[cp2k-dev] Bundle created: {bundle_info['archive']} "
                f"({bundle_info['size_bytes'] / (1024 * 1024):.1f} MiB, sha256={bundle_info['sha256'][:16]}...)"
            )
        print(
            f"  export PATH=\"{prefix / 'bin'}:$PATH\"\n"
            f"  export CP2K_DATA_DIR=\"{prefix / 'share' / 'cp2k' / 'data'}\""
        )
    return 0
