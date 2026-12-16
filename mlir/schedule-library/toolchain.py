"""Host-neutral, prefix-coherent LLVM/MLIR 20 toolchain discovery for CP2K MLIR.

Selects the first complete coherent LLVM 20 toolchain `{mlir-translate, opt, llc}`:
  1. Explicit `MLIR_TOOLCHAIN_BIN` directory override (authoritative; fails if invalid/incomplete)
  2. Active MLIR Python environment's own `bin/` (matches `mlir-python-bindings` 20.1.x)
  3. Coherent tools on `PATH` (verifies LLVM major version across all three tools)

Individual overrides (`MLIR_TRANSLATE`, `LLVM_OPT`, `LLVM_LLC`) remain supported for
explicit cross-toolchain compatibility testing.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple


SUPPORTED_LLVM_MAJOR = 20

PORTABLE_TARGET_MCPU: Dict[str, str] = {
    "x86_avx512": "x86-64-v4",
    "x86_avx2": "x86-64-v3",
    "x86_generic": "x86-64",
    "arm_sve": "",
    "aarch64_neon": "",
    "nvidia_gpu": "sm_80",
}


def _read_cpuinfo_tokens(field_name: str) -> set[str]:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return set()
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith(field_name.lower()) and ":" in line:
                return set(line.split(":", 1)[1].strip().lower().split())
    except OSError:
        return set()
    return set()


def _detect_sve_vl_bytes() -> int:
    """Return active Linux AArch64 SVE vector length in bytes (0 if unavailable)."""
    if sys.platform != "linux":
        return 0
    try:
        libc = ctypes.CDLL(None)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        rc = libc.prctl(51, 0, 0, 0, 0)  # PR_SVE_GET_VL = 51
        if rc >= 0:
            return rc & 0xFFFF
    except (OSError, AttributeError):
        pass
    proc_vl = Path("/proc/sys/abi/sve_default_vector_length")
    if proc_vl.is_file():
        try:
            vl = int(proc_vl.read_text(encoding="utf-8", errors="ignore").strip())
            if vl > 0:
                return vl
        except (OSError, ValueError):
            pass
    return 0


def detect_host_target() -> str:
    """Detect the highest supported CP2K MLIR CPU target, falling back to portable ISA baselines.

    - x86_64: x86_avx512 -> x86_avx2 -> x86_generic (baseline x86-64 SSE2)
    - aarch64/arm64: arm_sve (Linux with >=256-bit SVE) -> aarch64_neon (macOS/Apple Silicon & Linux NEON/128-bit SVE)
    """
    arch = platform.machine().lower()
    if arch in ("x86_64", "amd64"):
        flags = _read_cpuinfo_tokens("flags")
        if {"avx512f", "avx512dq", "avx512bw", "avx512vl"} <= flags:
            return "x86_avx512"
        if {"avx2", "fma"} <= flags:
            return "x86_avx2"
        return "x86_generic"
    if arch in ("aarch64", "arm64"):
        if sys.platform == "darwin":
            return "aarch64_neon"
        features = _read_cpuinfo_tokens("features")
        if "sve" in features and _detect_sve_vl_bytes() >= 32:
            return "arm_sve"
        return "aarch64_neon"
    raise RuntimeError(
        f"Unsupported host architecture '{arch}' for TARGET=auto; "
        "set CP2K_MLIR_TARGET explicitly (x86_avx512, x86_avx2, x86_generic, arm_sve, aarch64_neon)."
    )


def resolve_target_and_mcpu(target: str, mcpu: Optional[str]) -> Tuple[str, Optional[str]]:
    """Resolve `auto`/explicit target and portable/explicit `-mcpu` cleanly."""
    eff_target = detect_host_target() if target == "auto" else target
    if eff_target not in PORTABLE_TARGET_MCPU:
        raise ValueError(f"Unknown MLIR target '{eff_target}'")

    raw_mcpu = (mcpu or "").strip()
    if raw_mcpu in ("", "auto", "portable", "default"):
        return eff_target, None

    if raw_mcpu == "native":
        arch = platform.machine().lower()
        is_x86 = arch in ("x86_64", "amd64")
        is_arm64 = arch in ("aarch64", "arm64")
        if (eff_target.startswith("x86_") and not is_x86) or (
            eff_target in ("arm_sve", "aarch64_neon") and not is_arm64
        ):
            raise ValueError(
                f"Cannot use --mcpu=native when cross-compiling for {eff_target} on {arch}; "
                "leave CP2K_MLIR_MCPU empty for portable ISA or specify an explicit target CPU."
            )
        if eff_target == "arm_sve" and sys.platform == "linux" and is_arm64:
            vl_bytes = _detect_sve_vl_bytes()
            if vl_bytes < 32:
                raise RuntimeError(
                    f"Target 'arm_sve' with --mcpu=native requires >=256-bit SVE (32 bytes), "
                    f"but host SVE vector length is {vl_bytes} bytes; use CP2K_MLIR_TARGET=aarch64_neon."
                )
        return eff_target, "native"

    return eff_target, raw_mcpu


def _tool_version_line(exe: str, env: Dict[str, str]) -> str:
    try:
        out = subprocess.run(
            [exe, "--version"], env=env, capture_output=True, text=True, check=False
        ).stdout
        for line in out.splitlines():
            if "LLVM version" in line:
                return line.strip()
    except OSError:
        pass
    return "unknown"


def _parse_major(summary: str) -> Optional[int]:
    for tok in summary.split():
        if tok and tok[0].isdigit() and "." in tok:
            try:
                return int(tok.split(".", 1)[0])
            except ValueError:
                return None
    return None


@dataclass(frozen=True)
class Toolchain:
    prefix_label: str
    mlir_translate: str
    opt: str
    llc: str
    mlir_translate_version: str = ""
    opt_version: str = ""
    llc_version: str = ""
    identity_fp: str = ""

    def env(self) -> Dict[str, str]:
        return os.environ.copy()

    def version_summary(self) -> str:
        return self.llc_version or _tool_version_line(self.llc, self.env())

    def identity_fingerprint(self) -> str:
        """Return precomputed coherent version + executable identity across all 3 LLVM tools and MLIR Python."""
        if self.identity_fp:
            return self.identity_fp
        env = self.env()
        return _build_identity_fingerprint(
            self.mlir_translate,
            self.mlir_translate_version or _tool_version_line(self.mlir_translate, env),
            self.opt,
            self.opt_version or _tool_version_line(self.opt, env),
            self.llc,
            self.llc_version or _tool_version_line(self.llc, env),
        )

    def major_version(self) -> Optional[int]:
        return _parse_major(self.version_summary())


def _build_identity_fingerprint(
    tr: str, tr_ver: str, opt: str, opt_ver: str, llc: str, llc_ver: str
) -> str:
    parts: List[str] = []
    for label, exe, ver in (
        ("mlir-translate", tr, tr_ver),
        ("opt", opt, opt_ver),
        ("llc", llc, llc_ver),
    ):
        try:
            st = Path(exe).resolve().stat()
            meta = f"{st.st_size}:{st.st_mtime_ns}"
        except OSError:
            meta = "unknown"
        parts.append(f"{label}={ver}[{meta}]")
    parts.append(f"python={Path(sys.executable).resolve()}")
    return "|".join(parts)


def _verified_toolchain(label: str, tr: str, opt: str, llc: str) -> Toolchain:
    """Verify LLVM major version across all 3 tools ONCE and cache their version metadata on Toolchain."""
    env = os.environ.copy()
    vers: Dict[str, str] = {}
    for name, exe in (("mlir-translate", tr), ("opt", opt), ("llc", llc)):
        summary = _tool_version_line(exe, env)
        found = _parse_major(summary)
        if found != SUPPORTED_LLVM_MAJOR:
            raise RuntimeError(
                f"LLVM/MLIR version mismatch for '{name}' at '{exe}': "
                f"discovered '{summary}', but CP2K MLIR requires LLVM {SUPPORTED_LLVM_MAJOR}.x. "
                "Set MLIR_TOOLCHAIN_BIN to a coherent LLVM 20 bin directory or provision mlir/toolchain/pixi.toml."
            )
        vers[name] = summary
    fp = _build_identity_fingerprint(
        tr, vers["mlir-translate"], opt, vers["opt"], llc, vers["llc"]
    )
    return Toolchain(
        prefix_label=label,
        mlir_translate=tr,
        opt=opt,
        llc=llc,
        mlir_translate_version=vers["mlir-translate"],
        opt_version=vers["opt"],
        llc_version=vers["llc"],
        identity_fp=fp,
    )


def _resolve_in_dir(bin_dir: Path, names: Tuple[str, ...]) -> Optional[str]:
    for name in names:
        cand = bin_dir / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _validate_explicit_tool(env_name: str) -> Optional[str]:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if not (p.is_file() and os.access(p, os.X_OK)):
        raise FileNotFoundError(
            f"Explicit {env_name}='{raw}' does not exist or is not executable."
        )
    return str(p.resolve())


def discover_toolchain() -> Toolchain:
    """Resolve a coherent `{mlir-translate, opt, llc}` LLVM 20 toolchain.

    Precedence:
      1. Explicit `MLIR_TOOLCHAIN_BIN` (authoritative; fails immediately if invalid/incomplete)
      2. Active MLIR Python environment's `bin/`
      3. Complete LLVM 20 toolchain on `PATH`
    """
    ov_tr = _validate_explicit_tool("MLIR_TRANSLATE")
    ov_opt = _validate_explicit_tool("LLVM_OPT")
    ov_llc = _validate_explicit_tool("LLVM_LLC")

    # 1. Explicit MLIR_TOOLCHAIN_BIN override (never silently fall back if broken/incomplete)
    explicit_bin = os.environ.get("MLIR_TOOLCHAIN_BIN", "").strip()
    if explicit_bin:
        bin_dir = Path(explicit_bin).expanduser()
        if not bin_dir.is_dir():
            raise FileNotFoundError(
                f"Explicit MLIR_TOOLCHAIN_BIN='{explicit_bin}' is not an existing directory."
            )
        tr = ov_tr or _resolve_in_dir(bin_dir, ("mlir-translate", f"mlir-translate-{SUPPORTED_LLVM_MAJOR}"))
        opt = ov_opt or _resolve_in_dir(bin_dir, ("opt", f"opt-{SUPPORTED_LLVM_MAJOR}"))
        llc = ov_llc or _resolve_in_dir(bin_dir, ("llc", f"llc-{SUPPORTED_LLVM_MAJOR}"))
        missing = [n for n, v in (("mlir-translate", tr), ("opt", opt), ("llc", llc)) if not v]
        if missing:
            raise FileNotFoundError(
                f"Explicit MLIR_TOOLCHAIN_BIN='{bin_dir}' is incomplete (missing: {', '.join(missing)})."
            )
        assert tr and opt and llc
        label = "env:MLIR_TOOLCHAIN_BIN+env-override" if (ov_tr or ov_opt or ov_llc) else "env:MLIR_TOOLCHAIN_BIN"
        return _verified_toolchain(label, tr, opt, llc)

    # 2. Active MLIR Python environment's own bin/
    py_bin = Path(sys.executable).resolve().parent
    if py_bin.is_dir():
        tr = ov_tr or _resolve_in_dir(py_bin, ("mlir-translate", f"mlir-translate-{SUPPORTED_LLVM_MAJOR}"))
        opt = ov_opt or _resolve_in_dir(py_bin, ("opt", f"opt-{SUPPORTED_LLVM_MAJOR}"))
        llc = ov_llc or _resolve_in_dir(py_bin, ("llc", f"llc-{SUPPORTED_LLVM_MAJOR}"))
        if tr and opt and llc:
            label = "mlir-python-env+env-override" if (ov_tr or ov_opt or ov_llc) else "mlir-python-env"
            return _verified_toolchain(label, tr, opt, llc)

    # 3. Complete LLVM 20 toolchain on PATH
    tr = ov_tr or shutil.which(f"mlir-translate-{SUPPORTED_LLVM_MAJOR}") or shutil.which("mlir-translate")
    opt = ov_opt or shutil.which(f"opt-{SUPPORTED_LLVM_MAJOR}") or shutil.which("opt")
    llc = ov_llc or shutil.which(f"llc-{SUPPORTED_LLVM_MAJOR}") or shutil.which("llc")
    if tr and opt and llc:
        label = "PATH+env-override" if (ov_tr or ov_opt or ov_llc) else "PATH"
        return _verified_toolchain(label, tr, opt, llc)

    missing = [
        name for name, val in (("mlir-translate", tr), ("opt", opt), ("llc", llc)) if not val
    ]
    raise FileNotFoundError(
        f"Incomplete LLVM {SUPPORTED_LLVM_MAJOR} toolchain (missing: {', '.join(missing)}). "
        "Provision mlir/toolchain/pixi.toml ('tools/cp2k-dev configure --mlir --setup-mlir') "
        "or set MLIR_TOOLCHAIN_BIN to a coherent LLVM 20 bin directory."
    )
