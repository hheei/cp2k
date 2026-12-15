"""Host-neutral, prefix-coherent LLVM/MLIR 20 toolchain discovery for CP2K MLIR.

Avoids hardcoded user paths and mismatched tool prefixes by selecting the first
complete coherent LLVM 20 bin directory containing `{mlir-translate, opt, llc}`:
  1. Explicit `MLIR_TOOLCHAIN_BIN` directory override (if set)
  2. Active MLIR Python environment's own `bin/` (matches `mlir-python-bindings` 20.1.x)
  3. System `/usr/lib/llvm-20/bin`
  4. Optional explicit `$MLIR_ROOT/usr/lib/llvm-20/bin`
  5. `PATH` fallback

Individual overrides (`MLIR_TRANSLATE`, `LLVM_OPT`, `LLVM_LLC`) remain supported for
explicit cross-toolchain compatibility testing.
"""
from __future__ import annotations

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
    "arm_sve": "",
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


def detect_host_target() -> str:
    """Detect the highest supported CP2K MLIR CPU target for the current host."""
    arch = platform.machine().lower()
    if arch in ("x86_64", "amd64"):
        flags = _read_cpuinfo_tokens("flags")
        if {"avx512f", "avx512dq", "avx512bw", "avx512vl"} <= flags:
            return "x86_avx512"
        if {"avx2", "fma"} <= flags:
            return "x86_avx2"
        if flags:
            seen = ", ".join(sorted(f for f in flags if f.startswith(("avx", "fma", "sse")))) or "none"
            raise RuntimeError(
                f"Host x86_64 CPU lacks AVX2+FMA required by CP2K MLIR targets (detected SIMD flags: {seen}). "
                "Set -DCP2K_MLIR_TARGET=x86_avx2|x86_avx512 explicitly for cross-builds, "
                "or configure with -DCP2K_USE_MLIR=OFF."
            )
        return "x86_avx2"
    if arch in ("aarch64", "arm64"):
        features = _read_cpuinfo_tokens("features")
        if "sve" in features or not features:
            return "arm_sve"
        raise RuntimeError(
            "Host aarch64 CPU lacks SVE required by arm_sve target. "
            "Set -DCP2K_MLIR_TARGET explicitly for cross-builds or configure with -DCP2K_USE_MLIR=OFF."
        )
    raise RuntimeError(
        f"Unsupported host architecture '{arch}' for TARGET=auto; "
        "set CP2K_MLIR_TARGET explicitly (x86_avx512, x86_avx2, arm_sve)."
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
            eff_target == "arm_sve" and not is_arm64
        ):
            raise ValueError(
                f"Cannot use --mcpu=native when cross-compiling for {eff_target} on {arch}; "
                "leave CP2K_MLIR_MCPU empty for portable ISA or specify an explicit target CPU."
            )
        return eff_target, "native"

    return eff_target, raw_mcpu


@dataclass(frozen=True)
class Toolchain:
    prefix_label: str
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

    def version_summary(self) -> str:
        try:
            out = subprocess.run(
                [self.llc, "--version"], env=self.env(), capture_output=True, text=True, check=False
            ).stdout
            for line in out.splitlines():
                if "LLVM version" in line:
                    return line.strip()
        except OSError:
            pass
        return "unknown"

    def major_version(self) -> Optional[int]:
        summary = self.version_summary()
        for tok in summary.split():
            if tok[0].isdigit() and "." in tok:
                try:
                    return int(tok.split(".", 1)[0])
                except ValueError:
                    return None
        return None

    def verify_major_version(self) -> None:
        found = self.major_version()
        if found is not None and found != SUPPORTED_LLVM_MAJOR:
            raise RuntimeError(
                f"LLVM/MLIR version mismatch: discovered LLVM {found} ({self.version_summary()}) "
                f"at '{self.llc}', but CP2K MLIR requires LLVM {SUPPORTED_LLVM_MAJOR}.x. "
                "Set MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin or provision mlir/toolchain/pixi.toml."
            )


def _resolve_in_dir(bin_dir: Path, names: Tuple[str, ...]) -> Optional[str]:
    for name in names:
        cand = bin_dir / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _candidate_prefixes() -> List[Tuple[str, Path, str]]:
    prefixes: List[Tuple[str, Path, str]] = []
    if tc_bin := os.environ.get("MLIR_TOOLCHAIN_BIN"):
        prefixes.append(("env:MLIR_TOOLCHAIN_BIN", Path(tc_bin), ""))

    # Coherent prefix bundled with the active MLIR Python environment
    py_bin = Path(sys.executable).resolve().parent
    prefixes.append(("mlir-python-env", py_bin, ""))

    # System LLVM 20 installation
    prefixes.append(("system-llvm-20", Path("/usr/lib/llvm-20/bin"), ""))

    # Optional self-contained extracted LLVM/MLIR 20 root (explicit override only)
    if mlir_root_env := os.environ.get("MLIR_ROOT"):
        root = Path(mlir_root_env)
        ld = f"{root / 'usr/lib/llvm-20/lib'}:{root / 'usr/lib/x86_64-linux-gnu'}"
        prefixes.append((f"local-mlir-root:{root}", root / "usr/lib/llvm-20/bin", ld))

    return prefixes


def discover_toolchain() -> Toolchain:
    """Resolve a coherent `{mlir-translate, opt, llc}` LLVM 20 toolchain."""
    ov_tr = os.environ.get("MLIR_TRANSLATE") or None
    ov_opt = os.environ.get("LLVM_OPT") or None
    ov_llc = os.environ.get("LLVM_LLC") or None

    # 1. Pick the first prefix that provides all non-overridden tools coherently.
    for label, bin_dir, extra_ld in _candidate_prefixes():
        if not bin_dir.is_dir():
            continue
        tr = ov_tr or _resolve_in_dir(bin_dir, ("mlir-translate", f"mlir-translate-{SUPPORTED_LLVM_MAJOR}"))
        opt = ov_opt or _resolve_in_dir(bin_dir, ("opt", f"opt-{SUPPORTED_LLVM_MAJOR}"))
        llc = ov_llc or _resolve_in_dir(bin_dir, ("llc", f"llc-{SUPPORTED_LLVM_MAJOR}"))
        if tr and opt and llc:
            eff_ld = extra_ld if (extra_ld and str(bin_dir) in tr) else ""
            if ov_tr or ov_opt or ov_llc:
                label = f"{label}+env-override"
            tc = Toolchain(label, tr, opt, llc, eff_ld)
            tc.verify_major_version()
            return tc

    # 2. PATH fallback
    tr = ov_tr or shutil.which(f"mlir-translate-{SUPPORTED_LLVM_MAJOR}") or shutil.which("mlir-translate")
    opt = ov_opt or shutil.which(f"opt-{SUPPORTED_LLVM_MAJOR}") or shutil.which("opt")
    llc = ov_llc or shutil.which(f"llc-{SUPPORTED_LLVM_MAJOR}") or shutil.which("llc")
    if tr and opt and llc:
        tc = Toolchain("PATH", tr, opt, llc)
        tc.verify_major_version()
        return tc

    missing = [
        name for name, val in (("mlir-translate", tr), ("opt", opt), ("llc", llc)) if not val
    ]
    raise FileNotFoundError(
        f"Incomplete LLVM {SUPPORTED_LLVM_MAJOR} toolchain (missing: {', '.join(missing)}). "
        "Provision mlir/toolchain/pixi.toml ('tools/cp2k-dev configure --mlir --setup-mlir') "
        "or set MLIR_TOOLCHAIN_BIN=/usr/lib/llvm-20/bin."
    )
