# SPDX-License-Identifier: GPL-2.0-or-later
"""Thin CMake configure orchestration, optional MLIR Pixi setup, and local install."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .env_doctor import collect_inherited_prefixes


def _fmt_cmd(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(tok)) for tok in cmd)


def default_mlir_env_dir(repo: Path) -> Path:
    """Resolve the default external MLIR Pixi environment path outside the git checkout.

    Reuses an existing ancestor `dependencies/` directory if present; otherwise defaults
    to `<repo>/../dependencies/mlir-20-python` (overridable via `--mlir-env-dir`).
    """
    cur = repo.resolve().parent
    while True:
        cand_parent = cur / "dependencies"
        if cand_parent.is_dir():
            return (cand_parent / "mlir-20-python").resolve()
        if cur.parent == cur:
            break
        cur = cur.parent
    return (repo.resolve().parent / "dependencies" / "mlir-20-python").resolve()


def setup_mlir_pixi_env(
    repo: Path,
    *,
    env_dir: Optional[Path] = None,
    dry_run: bool = False,
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[int, Path, List[str]]:
    """Provision the repository's locked mlir/toolchain/pixi.toml outside git worktrees."""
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
    py_path = target_dir / ".pixi" / "envs" / "default" / "bin" / "python3"
    if dry_run:
        return 0, py_path, cmd

    target_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in ((toml_src, target_dir / "pixi.toml"), (lock_src, target_dir / "pixi.lock")):
        if not dst.is_file() or dst.read_bytes() != src.read_bytes():
            shutil.copy2(src, dst)
    print(f"[cp2k-dev] Provisioning MLIR 20 Python environment -> {target_dir}", flush=True)
    print(f"[cp2k-dev] $ {_fmt_cmd(cmd)}", flush=True)
    res = subprocess.run(cmd, env=dict(env_map))
    return res.returncode, py_path, cmd


def build_configure_plan(
    repo: Path,
    *,
    build_dir: Path,
    install_prefix: Optional[Path] = None,
    install_prefix_explicit: bool = False,
    profile_spec: Optional[Any] = None,
    build_type: Optional[str] = None,
    enable_mlir: Optional[bool] = None,
    mlir_target: Optional[str] = None,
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
    linker: Optional[str] = None,
    compiler_cache: Optional[str] = None,
    extra_prefix_paths: Sequence[str] = (),
    extra_cmake_args: Sequence[str] = (),
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Assemble a thin CMake configure command, separating fresh configure from reconfigure.

    - Fresh build directory: sets sensible development defaults (Ninja if present,
      CMAKE_BUILD_TYPE, CMAKE_INSTALL_PREFIX, BUILD_SHARED_LIBS=ON, CP2K_USE_EVERYTHING=OFF).
    - Existing CMakeCache.txt (reconfigure): preserves cached generator, build type,
      shared/static mode, and install prefix unless explicitly overridden by the user.
    - Never passes redundant defaults already defined by CMake (e.g. CP2K_LINKER=auto).
    """
    env_map = env if env is not None else os.environ
    bdir_res = build_dir.resolve()
    already_configured = (bdir_res / "CMakeCache.txt").is_file()
    has_ninja = bool(shutil.which("ninja", path=env_map.get("PATH")))
    generator = "Ninja" if (has_ninja and not already_configured) else None
    eff_build_type = build_type or (
        profile_spec.cmake_build_type if profile_spec is not None else (None if already_configured else "Release")
    )

    cmd: List[str] = [
        "cmake",
        "-S",
        str(repo.resolve()),
        "-B",
        str(bdir_res),
    ]
    if generator:
        cmd.extend(["-G", generator])

    if not already_configured:
        cmd.extend(
            [
                "-DBUILD_SHARED_LIBS=ON",
                "-DCP2K_USE_EVERYTHING=OFF",
            ]
        )
    if eff_build_type:
        cmd.append(f"-DCMAKE_BUILD_TYPE={eff_build_type}")
    if install_prefix is not None and (not already_configured or install_prefix_explicit):
        cmd.append(f"-DCMAKE_INSTALL_PREFIX={install_prefix.resolve()}")

    # Forward linker/compiler-cache whenever explicitly specified (including `--linker auto`
    # on reconfigure to restore CMake's auto-selection); omit when None to preserve CMake/cache defaults.
    if linker is not None:
        cmd.append(f"-DCP2K_LINKER={linker}")
    if compiler_cache is not None:
        cmd.append(f"-DCP2K_COMPILER_CACHE={compiler_cache}")

    # Pass compilers only when explicitly overridden; otherwise let CMake use CC/CXX/FC and PATH.
    if cc:
        cmd.append(f"-DCMAKE_C_COMPILER={cc}")
    if cxx:
        cmd.append(f"-DCMAKE_CXX_COMPILER={cxx}")
    if fc:
        cmd.append(f"-DCMAKE_Fortran_COMPILER={fc}")

    # On fresh configure, preserve inherited CMAKE_PREFIX_PATH + explicit --prefix-path.
    # On reconfigure, only update CMAKE_PREFIX_PATH when explicit --prefix-path is passed.
    prefix_paths: List[str] = []
    for raw in extra_prefix_paths:
        p = str(Path(raw).expanduser().resolve())
        if p not in prefix_paths:
            prefix_paths.append(p)
    if not already_configured or extra_prefix_paths:
        for entry in collect_inherited_prefixes(repo, env=env_map):
            if entry["path"] not in prefix_paths:
                prefix_paths.append(entry["path"])
    if prefix_paths:
        cmd.append(f"-DCMAKE_PREFIX_PATH={';'.join(prefix_paths)}")

    # Forward explicit orthogonal feature toggles directly to CMake (never mix test flags here).
    feature_map = (
        ("mpi", "CP2K_USE_MPI", enable_mpi),
        ("fftw3", "CP2K_USE_FFTW3", enable_fftw),
        ("libxc", "CP2K_USE_LIBXC", enable_libxc),
        ("tric", "CP2K_USE_TRIC", enable_tric),
        ("mlir", "CP2K_USE_MLIR", enable_mlir),
    )
    features_out: Dict[str, Any] = {}
    for key, cmake_var, val in feature_map:
        features_out[key] = val
        if val is not None:
            cmd.append(f"-D{cmake_var}={'ON' if val else 'OFF'}")

    if enable_mlir is True:
        if mlir_target is not None:
            cmd.append(f"-DCP2K_MLIR_TARGET={mlir_target}")
        if mlir_mcpu:
            cmd.append(f"-DCP2K_MLIR_MCPU={mlir_mcpu}")
        if mlir_python:
            cmd.append(f"-DCP2K_MLIR_PYTHON={mlir_python}")
        if mlir_cache_dir is not None:
            cmd.append(f"-DCP2K_MLIR_CACHE_DIR={mlir_cache_dir.resolve()}")
        features_out["mlir_target"] = mlir_target or "auto"
        features_out["mlir_mcpu"] = mlir_mcpu or "portable"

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

    return {
        "repo": str(repo.resolve()),
        "build_dir": str(bdir_res),
        "install_prefix": str(install_prefix.resolve()) if install_prefix is not None else None,
        "already_configured": already_configured,
        "generator": generator or ("cached" if already_configured else "default"),
        "build_type": eff_build_type or "cached",
        "profile": profile_spec.name if profile_spec is not None else None,
        "features": features_out,
        "compilers": {"cc": cc, "cxx": cxx, "fc": fc},
        "prefix_paths": prefix_paths,
        "command": cmd,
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
    explicit_on = [k for k in ("mpi", "fftw3", "libxc", "tric", "mlir") if feat.get(k) is True]
    print(f"Features (ON):  {', '.join(explicit_on) if explicit_on else 'CMake defaults'}")
    print(f"Command:        {_fmt_cmd(plan['command'])}")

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
            return subprocess.run(plan["command"], env=run_env).returncode
    return subprocess.run(plan["command"], env=run_env).returncode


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
    dry_run: bool = False,
    as_json: bool = False,
    lock_ctx_factory: Optional[Callable[[Path], Any]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> int:
    """Build (optional), install via `cmake --install`, and verify installed binary."""
    del repo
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
    }
    if dry_run:
        if as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print("=== cp2k-dev install (dry-run) ===")
            if not skip_build:
                print(f"Build:   {_fmt_cmd(build_cmd)}")
            print(f"Install: {_fmt_cmd(install_cmd)}")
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
        return subprocess.run(install_cmd, env=run_env).returncode

    if lock_ctx_factory is not None:
        with lock_ctx_factory(build_dir):
            rc = _do_work()
    else:
        rc = _do_work()
    if rc != 0:
        return rc

    verified = False
    version_line = None
    if verify:
        if not installed_bin.is_file():
            print(
                f"[cp2k-dev] ERROR: install verification failed — expected binary not found: {installed_bin}",
                flush=True,
            )
            return 1
        v_env = dict(run_env)
        ld_extra = str(prefix / "lib")
        v_env["LD_LIBRARY_PATH"] = (
            f"{ld_extra}:{v_env['LD_LIBRARY_PATH']}" if v_env.get("LD_LIBRARY_PATH") else ld_extra
        )
        res_v = subprocess.run([str(installed_bin), "--version"], env=v_env, capture_output=True, text=True)
        verified = res_v.returncode == 0
        if res_v.stdout.strip():
            version_line = res_v.stdout.strip().splitlines()[0].strip()
        if not verified:
            print(f"[cp2k-dev] ERROR: installed binary verification failed: {installed_bin}", flush=True)
            return res_v.returncode or 1

    payload.update({"verified": verified, "version_line": version_line})
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"[cp2k-dev] Installed CP2K to {prefix} (binary={installed_bin}, verified={verified})")
        print(
            f"  export PATH=\"{prefix / 'bin'}:$PATH\"\n"
            f"  export CP2K_DATA_DIR=\"{prefix / 'share' / 'cp2k' / 'data'}\""
        )
    return 0
