"""Host-neutral, prefix-coherent LLVM/MLIR 20 toolchain discovery for CP2K MLIR Pilot.

Avoids hardcoded user paths and mismatched tool prefixes by selecting the first
complete coherent LLVM 20 bin directory containing `{mlir-translate, opt, llc}`:
  1. Explicit `MLIR_TOOLCHAIN_BIN` directory override (if set)
  2. Active MLIR Python environment's own `bin/` (matches `mlir-python-bindings` 20.1.x)
  3. System `/usr/lib/llvm-20/bin`
  4. Optional `$MLIR_ROOT/usr/lib/llvm-20/bin` or `<workspace>/dependencies/mlir-20/root/...`
  5. `PATH` fallback

Individual overrides (`MLIR_TRANSLATE`, `LLVM_OPT`, `LLVM_LLC`) remain supported for
explicit cross-toolchain compatibility testing.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, List, Optional, Tuple


SUPPORTED_LLVM_MAJOR = 20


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


def find_workspace_root(start: Optional[Path] = None) -> Optional[Path]:
    """Walk up from `start` (default: this file) to locate `<cp2k-root>` containing `dependencies/`."""
    cur = (Path(__file__).resolve() if start is None else start.resolve())
    for parent in (cur, *cur.parents):
        if (parent / "dependencies").is_dir():
            return parent
    return None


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

    # Optional self-contained extracted LLVM/MLIR 20 root
    mlir_root_env = os.environ.get("MLIR_ROOT")
    mlir_roots: List[Path] = [Path(mlir_root_env)] if mlir_root_env else []
    ws_root = find_workspace_root()
    if ws_root is not None:
        ws_mlir = ws_root / "dependencies" / "mlir-20" / "root"
        if ws_mlir not in mlir_roots:
            mlir_roots.append(ws_mlir)
    for root in mlir_roots:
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
            return Toolchain(label, tr, opt, llc, eff_ld)

    # 2. PATH fallback
    tr = ov_tr or shutil.which(f"mlir-translate-{SUPPORTED_LLVM_MAJOR}") or shutil.which("mlir-translate")
    opt = ov_opt or shutil.which(f"opt-{SUPPORTED_LLVM_MAJOR}") or shutil.which("opt")
    llc = ov_llc or shutil.which(f"llc-{SUPPORTED_LLVM_MAJOR}") or shutil.which("llc")
    if tr and opt and llc:
        return Toolchain("PATH", tr, opt, llc)

    missing = [
        name for name, val in (("mlir-translate", tr), ("opt", opt), ("llc", llc)) if not val
    ]
    raise FileNotFoundError(
        f"Incomplete LLVM {SUPPORTED_LLVM_MAJOR} toolchain (missing: {', '.join(missing)}). "
        "Provision experimental/mlir-pilot/toolchain/pixi.toml or set MLIR_TOOLCHAIN_BIN."
    )
