# SPDX-License-Identifier: GPL-2.0-or-later
"""Scientific provenance, automatic benchmark comparability, effective config, and shell completions."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_KEY_ISA_FLAGS = (
    "avx2",
    "fma",
    "avx512f",
    "avx512dq",
    "avx512bw",
    "avx512vl",
    "avx512cd",
    "sve",
    "sve2",
)

_SET_DIRECTIVE_RE = re.compile(
    r"^\s*@SET\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^\s#!]+|\"[^\"]*\"|'[^']*')",
    re.IGNORECASE,
)

_EXT_INPUT_DIRECTIVE_RE = re.compile(
    r"^\s*(@INCLUDE|@INC|BASIS_SET_FILE_NAME|BASIS_SET_FILE|"
    r"POTENTIAL_FILE_NAME|POTENTIAL_FILE|MM_POTENTIAL_FILE_NAME|"
    r"COORD_FILE_NAME|COORD_FILE|CONN_FILE_NAME|TOPOLOGY_FILE_NAME|SUBSYS_FILE_NAME|"
    r"KERNEL_FILE_NAME|PARAMETER_FILE_NAME|DFTD3_PARAMETER_FILE_NAME|"
    r"RI_AUX_BASIS_SET_FILE_NAME|RESTART_FILE_NAME|WFN_RESTART_FILE_NAME|"
    r"EXTERNAL_FILE_NAME|TRAJ_FILE_NAME)\s+(\"[^\"]+\"|'[^']+'|[^\s#!]+)",
    re.IGNORECASE,
)

COMPARABILITY_DIM_ALIASES: Dict[str, str] = {
    "input": "input_and_geometry",
    "geometry": "input_and_geometry",
    "input_and_geometry": "input_and_geometry",
    "topology": "execution_topology",
    "mpi": "execution_topology",
    "omp": "execution_topology",
    "execution_topology": "execution_topology",
    "build": "build_configuration",
    "flags": "build_configuration",
    "compiler": "build_configuration",
    "compiler_flags": "build_configuration",
    "build_configuration": "build_configuration",
    "backend": "runtime_backend",
    "mlir": "runtime_backend",
    "runtime": "runtime_backend",
    "runtime_backend": "runtime_backend",
    "hardware": "hardware",
    "host": "hardware",
    "isa": "hardware",
    "protocol": "measurement_protocol",
    "measurement": "measurement_protocol",
    "measurement_protocol": "measurement_protocol",
}


def normalize_vary_dimensions(vary: Optional[Sequence[str]]) -> set[str]:
    """Normalize user-specified --vary comparison dimension names/aliases."""
    out: set[str] = set()
    if not vary:
        return out
    for raw in vary:
        for tok in str(raw).split(","):
            key = tok.strip().lower().replace("-", "_")
            if not key:
                continue
            canon = COMPARABILITY_DIM_ALIASES.get(key)
            if canon is None:
                valid = ", ".join(sorted(set(COMPARABILITY_DIM_ALIASES.values())))
                raise ValueError(
                    f"Unknown comparison dimension '{tok}' for --vary (supported: {valid}; "
                    "aliases: build, flags, compiler, backend, mlir, topology, hardware, protocol, input)."
                )
            out.add(canon)
    return out


def query_cp2k_binary_info(exe: Path) -> Dict[str, Any]:
    """Inspect compiled version, embedded git revision, compiler, and cp2kflags from `cp2k.<ext> --version`."""
    info: Dict[str, Any] = {
        "cp2k_version": None,
        "git_revision": None,
        "compiler": None,
        "cp2k_flags": None,
    }
    if not (exe.is_file() and os.access(str(exe), os.X_OK)):
        return info
    try:
        proc = subprocess.run(
            [str(exe), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return info
    if proc.returncode != 0:
        return info
    out = proc.stdout
    m_ver = re.search(r"CP2K\s+version\s+([^\r\n]+)", out)
    if m_ver:
        info["cp2k_version"] = m_ver.group(1).strip()
    m_rev = re.search(r"Source\s+code\s+revision\s+([^\r\n]+)", out)
    if m_rev:
        rev = m_rev.group(1).strip()
        if rev.startswith("git:"):
            rev = rev[4:].strip()
        info["git_revision"] = rev or None
    m_comp = re.search(r"^\s*compiler:\s*([^\r\n]+)", out, re.MULTILINE)
    if m_comp:
        info["compiler"] = m_comp.group(1).strip()
    m_flags = re.search(r"cp2kflags:(.*)", out)
    if m_flags:
        info["cp2k_flags"] = m_flags.group(1).split()
    return info


def binary_revisions_match(
    binary_rev: Optional[str], worktree_head: Optional[str]
) -> Optional[bool]:
    """Compare compiled binary revision against worktree HEAD (handles short/full git hash prefixes)."""
    if not binary_rev or not worktree_head:
        return None
    b = binary_rev.strip().lower()
    w = worktree_head.strip().lower()
    if b in ("unknown", "n/a") or w in ("unknown", "n/a"):
        return None
    if b.startswith("git:"):
        b = b[4:].strip()
    # Ignore trailing -dirty suffix only when comparing base hash? No: dirty mismatch matters,
    # so require exact equality or clean hex prefix match on >= 7 chars.
    if b == w:
        return True
    if re.fullmatch(r"[0-9a-f]{7,40}", b) and re.fullmatch(r"[0-9a-f]{7,40}", w):
        return b.startswith(w) or w.startswith(b)
    return False


def _sha256_file_safe(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def detect_cpu_isa_features() -> List[str]:
    """Read key SIMD/ISA flags from /proc/cpuinfo (empty list on non-Linux hosts)."""
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return []
    tokens: set[str] = set()
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            low = line.lower()
            if (low.startswith("flags") or low.startswith("features")) and ":" in line:
                tokens = set(line.split(":", 1)[1].strip().lower().split())
                break
    except OSError:
        return []
    return [f for f in _KEY_ISA_FLAGS if f in tokens]


def _compiler_version_line(compiler: Optional[str]) -> Optional[str]:
    if not compiler:
        return None
    try:
        proc = subprocess.run(
            [compiler, "--version"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                s = line.strip()
                if s:
                    return s
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def collect_runtime_backend_env(merged_env: Dict[str, str]) -> Dict[str, str]:
    """Capture explicit user-configured CP2K backend toggles without duplicating CP2K's internal defaults."""
    return {
        k: merged_env[k]
        for k in sorted(merged_env)
        if (k.startswith("CP2K_MLIR_") or k.startswith("CP2K_VDW_")) and merged_env[k] != ""
    }


def _expand_cp2k_vars(token: str, vars_map: Dict[str, str]) -> str:
    def _repl_braced(m: re.Match[str]) -> str:
        name = m.group(1)
        return vars_map.get(name, m.group(0))

    expanded = re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", _repl_braced, token)

    def _repl_bare(m: re.Match[str]) -> str:
        name = m.group(1)
        return vars_map.get(name, m.group(0))

    return re.sub(r"\$([A-Za-z_][A-Za-z0-9_]*)", _repl_bare, expanded)


def extract_external_input_dependencies(
    input_path: Path,
    repo: Path,
    *,
    data_dir: Optional[Path] = None,
    max_depth: int = 16,
) -> Tuple[Dict[str, str], List[str]]:
    """Best-effort external input inventory for a CP2K .inp (follows simple @INCLUDE/@SET and common file directives).

    This is intentionally a lightweight best-effort inventory rather than a full CP2K input parser.
    Returns `(hashes, unresolved)` where `hashes` maps normalized reference keys to SHA-256 hex digests
    and `unresolved` lists referenced files that could not be resolved on disk at collection time.
    """
    hashes: Dict[str, str] = {}
    unresolved: List[str] = []
    seen_unresolved: set[str] = set()
    visited_files: set[Path] = set()
    vars_map: Dict[str, str] = {}

    base_search_dirs: List[Path] = [input_path.parent.resolve()]
    if data_dir is not None and data_dir.is_dir():
        d_res = data_dir.resolve()
        if d_res not in base_search_dirs:
            base_search_dirs.append(d_res)
    repo_data = (repo / "data").resolve()
    if repo_data.is_dir() and repo_data not in base_search_dirs:
        base_search_dirs.append(repo_data)

    def _resolve_ref(raw_ref: str, cur_dir: Path) -> Optional[Path]:
        ref_path = Path(raw_ref)
        if ref_path.is_absolute():
            return ref_path.resolve() if ref_path.is_file() else None
        dirs = [cur_dir] + [d for d in base_search_dirs if d != cur_dir]
        for base in dirs:
            cand = (base / ref_path).resolve()
            if cand.is_file():
                return cand
        return None

    def _scan_file(path: Path, depth: int) -> None:
        resolved_self = path.resolve()
        if resolved_self in visited_files or depth > max_depth:
            return
        visited_files.add(resolved_self)
        try:
            text = resolved_self.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return
        cur_dir = resolved_self.parent
        for line in text.splitlines():
            m_set = _SET_DIRECTIVE_RE.match(line)
            if m_set:
                vname = m_set.group(1)
                vval = m_set.group(2).strip().strip("\"'")
                vars_map[vname] = _expand_cp2k_vars(vval, vars_map)
                continue
            m = _EXT_INPUT_DIRECTIVE_RE.match(line)
            if not m:
                continue
            directive = m.group(1).upper()
            raw_tok = m.group(2).strip().strip("\"'")
            raw_ref = _expand_cp2k_vars(raw_tok, vars_map)
            if not raw_ref or raw_ref.startswith("__"):
                continue
            resolved = _resolve_ref(raw_ref, cur_dir)
            if resolved is not None:
                digest = _sha256_file_safe(resolved)
                if digest:
                    key = raw_ref
                    if key in hashes and hashes[key] != digest:
                        try:
                            key = str(resolved.relative_to(input_path.parent.resolve()))
                        except ValueError:
                            key = str(resolved)
                    hashes[key] = digest
                if directive in ("@INCLUDE", "@INC"):
                    _scan_file(resolved, depth + 1)
            else:
                if raw_ref not in seen_unresolved:
                    seen_unresolved.add(raw_ref)
                    unresolved.append(raw_ref)

    _scan_file(input_path, 0)
    return hashes, sorted(unresolved)


def extract_external_input_hashes(
    input_path: Path,
    repo: Path,
    *,
    data_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Hash referenced external files (recursive @INCLUDE, restarts, basis/potential/coords/vdW kernel)."""
    hashes, _ = extract_external_input_dependencies(input_path, repo, data_dir=data_dir)
    return hashes


# Artifacts only a build with the (mandatory) MLIR AOT stack produces.
_MLIR_BUILD_ARTIFACTS: Tuple[str, ...] = (
    "mlir/ir/cp2k_mlir_kernels_abi.h",
    "lib/libcp2k_mlir.a",
    "lib64/libcp2k_mlir.a",
)
_CMAKE_FALSE = ("OFF", "FALSE", "0", "NO", "N", "IGNORE", "NOTFOUND")
_CMAKE_TRUE = ("ON", "TRUE", "1", "YES", "Y")


_MLIR_MANIFEST_NEEDLES: Tuple[str, ...] = (
    "_mlir.o",
    "libcp2k_mlir.a",
    "cp2k_mlir_kernels_abi.h",
)


def _mlir_linked_in_manifest(bdir: Path) -> Optional[bool]:
    """Inspect active CMake/Ninja/compile manifests to detect if MLIR is linked now.

    Returns True/False when at least one build manifest exists, else None.
    This ignores stale MLIR files left on disk after a legacy ON -> OFF reconfigure.
    """
    manifests: List[Path] = []
    for rel in (
        "build.ninja",
        "compile_commands.json",
        "CMakeFiles/cp2k-bin.dir/link.txt",
        "CMakeFiles/cp2k.dir/link.txt",
    ):
        cand = bdir / rel
        if cand.is_file():
            manifests.append(cand)
    if not manifests:
        return None
    for path in manifests:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if any(needle in text for needle in _MLIR_MANIFEST_NEEDLES):
            return True
    return False


def mlir_build_artifacts_present(build_dir: Optional[Path]) -> Optional[bool]:
    """Return True/False if MLIR AOT targets are linked in build_dir, None if unbuilt/unknown."""
    if build_dir is None:
        return None
    try:
        bdir = Path(build_dir)
        if not bdir.is_dir():
            return None
        linked = _mlir_linked_in_manifest(bdir)
        if linked is not None:
            return linked
        if any((bdir / rel).is_file() for rel in _MLIR_BUILD_ARTIFACTS):
            return True
        return None
    except OSError:
        return None


def detect_mlir_enabled(cache: Mapping[str, str], build_dir: Optional[Path] = None) -> bool:
    """Derive whether a build actually contains the MLIR AOT backends.

    Active link/build manifests (and fallback artifact checks when no manifest exists)
    win over CMakeCache keys, because both historical directions of reconfiguration leave
    stale state behind:
      * legacy optional MLIR reconfigured ON -> OFF keeps CP2K_MLIR_TARGET/OPT and possibly
        stale *_mlir.o / libcp2k_mlir.a files on disk, but the active build manifest does not
        link MLIR (not enabled);
      * modern mandatory MLIR configured over an old OFF cache keeps CP2K_USE_MLIR=OFF but
        links the AOT kernels (enabled).
    Without build-tree evidence, an explicit CP2K_USE_MLIR=OFF is authoritative (legacy build);
    otherwise any modern MLIR key (or an explicit ON) means mandatory MLIR.
    """
    present = mlir_build_artifacts_present(build_dir)
    if present is not None:
        return present
    raw_use_mlir = (cache.get("CP2K_USE_MLIR") or "").strip().upper()
    if raw_use_mlir in _CMAKE_FALSE or raw_use_mlir.endswith("-NOTFOUND"):
        return False
    if raw_use_mlir in _CMAKE_TRUE:
        return True
    return any(key.startswith("CP2K_MLIR_") for key in cache)


def enrich_provenance(
    base_prov: Dict[str, Any],
    build: Any,
    input_path: Path,
    repo: Path,
    *,
    ranks: Optional[int] = None,
    threads: Optional[int] = None,
    build_profile: Optional[str] = None,
    merged_env: Optional[Dict[str, str]] = None,
    data_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Augment cp2k-dev provenance dict with compiler flags, ISA, library versions, MLIR backends, and input hashes."""
    cache: Dict[str, str] = getattr(build, "cache", None) or {}
    btype_upper = (getattr(build, "build_type", "") or "").upper()
    env_map = merged_env if merged_env is not None else dict(os.environ)

    def _flag_pair(lang: str) -> str:
        base_f = cache.get(f"CMAKE_{lang}_FLAGS", "").strip()
        cfg_f = cache.get(f"CMAKE_{lang}_FLAGS_{btype_upper}", "").strip() if btype_upper else ""
        return " ".join(tok for tok in (base_f, cfg_f) if tok)

    cc = cache.get("CMAKE_C_COMPILER")
    cxx = cache.get("CMAKE_CXX_COMPILER")
    fc = cache.get("CMAKE_Fortran_COMPILER")

    mlir_enabled = detect_mlir_enabled(cache, getattr(build, "build_dir", None))

    libraries: Dict[str, Any] = {
        "mpi": cache.get("MPI_C_VERSION") or ("enabled" if getattr(build, "use_mpi", False) else "disabled"),
        "blas_vendor": cache.get("CP2K_BLAS_VENDOR"),
        "blas": cache.get("CP2K_BLAS_LINK_LIBRARIES"),
        "fftw": cache.get("CP2K_FFTW3_LINK_LIBRARIES") or cache.get("FFTW_LIBRARIES"),
        "dbcsr_dir": cache.get("DBCSR_DIR") or cache.get("dbcsr_DIR"),
        "libxc": cache.get("CP2K_LIBXC_LINK_LIBRARIES") or cache.get("Libxc_DIR"),
        "mlir_enabled": mlir_enabled,
        "mlir_target": cache.get("CP2K_MLIR_TARGET"),
        "mlir_mcpu": cache.get("CP2K_MLIR_MCPU") or "portable",
    }

    enriched = dict(base_prov)
    enriched["compiler_cxx"] = cxx
    enriched["compiler_versions"] = {
        "c": _compiler_version_line(cc),
        "cxx": _compiler_version_line(cxx),
        "fortran": _compiler_version_line(fc),
    }
    enriched["compiler_flags"] = {
        "c": _flag_pair("C"),
        "cxx": _flag_pair("CXX"),
        "fortran": _flag_pair("Fortran"),
    }
    enriched["build_profile"] = build_profile or (getattr(build, "source_mode", "") or getattr(build, "build_type", ""))
    enriched["cpu_isa"] = detect_cpu_isa_features()
    enriched["libraries"] = libraries
    enriched["runtime_backend_env"] = collect_runtime_backend_env(env_map)
    ext_hashes, ext_unresolved = extract_external_input_dependencies(
        input_path, repo, data_dir=data_dir
    )
    enriched["external_inputs"] = ext_hashes
    if ext_unresolved:
        enriched["unresolved_external_inputs"] = ext_unresolved
    if ranks is not None or threads is not None:
        enriched["execution"] = {
            "ranks": ranks,
            "threads": threads,
            "affinity_cpus": base_prov.get("affinity_cpus"),
        }
    return enriched


def write_run_provenance(
    workdir: Path,
    provenance: Dict[str, Any],
    run_summary: Dict[str, Any],
) -> Path:
    """Atomically write machine-readable provenance.json alongside a cp2k-dev run."""
    workdir.mkdir(parents=True, exist_ok=True)
    target = (workdir / "provenance.json").resolve()
    payload = {
        "schema": "cp2k-dev-run-provenance-v1",
        "provenance": provenance,
        "run": run_summary,
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-prov-", suffix=".json", dir=str(workdir))
    tmp_path = Path(tmp_name)
    try:
        try:
            os.write(fd, raw)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def evaluate_comparability(
    payload_a: Dict[str, Any],
    payload_b: Dict[str, Any],
    points: Sequence[Dict[str, Any]],
    *,
    energy_tol: float = 1e-8,
    vary: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, Dict[str, str]], List[str]]:
    """Evaluate 7 scientific comparability dimensions between two benchmark payloads.

    Dimensions declared in `vary` (e.g. `build_configuration`, `runtime_backend`) are
    marked `INTENTIONAL_DIFF` when they differ and do not emit comparability warnings,
    while any unintended difference in control variables is flagged as `DIFFERENT`.
    """
    pa = payload_a.get("provenance", {}) or {}
    pb = payload_b.get("provenance", {}) or {}
    varied_dims = normalize_vary_dimensions(vary)
    extra_warnings: List[str] = []
    dims: Dict[str, Dict[str, str]] = {}

    def _record_dim(
        name: str,
        diffs: List[str],
        dim_warnings: List[str],
        *,
        has_data: bool,
        match_detail: str,
        unknown_detail: str,
    ) -> None:
        if diffs:
            detail = ", ".join(diffs)
            if name in varied_dims:
                dims[name] = {"status": "INTENTIONAL_DIFF", "detail": detail}
            else:
                dims[name] = {"status": "DIFFERENT", "detail": detail}
                for w in dim_warnings:
                    if w not in extra_warnings:
                        extra_warnings.append(w)
        elif has_data:
            dims[name] = {"status": "MATCH", "detail": match_detail}
        else:
            dims[name] = {"status": "UNKNOWN", "detail": unknown_detail}

    # 1. Input and geometry (best-effort inventory; unresolved refs prevent claiming MATCH)
    in_diffs: List[str] = []
    in_warns: List[str] = []
    if (payload_a.get("profile"), payload_a.get("level")) != (
        payload_b.get("profile"),
        payload_b.get("level"),
    ):
        in_diffs.append("profile/level")
        in_warns.append(
            f"Profile/level differs: {payload_a.get('profile')}.{payload_a.get('level')} "
            f"vs {payload_b.get('profile')}.{payload_b.get('level')}"
        )
    if pa.get("input_sha256") and pb.get("input_sha256") and pa["input_sha256"] != pb["input_sha256"]:
        in_diffs.append("input_sha256")
        in_warns.append("Input file SHA-256 differs between A and B (not identical workload).")
    ext_a = pa.get("external_inputs")
    ext_b = pb.get("external_inputs")
    if isinstance(ext_a, dict) and isinstance(ext_b, dict) and ext_a != ext_b:
        in_diffs.append("external_inputs")
        in_warns.append("External input/data file hashes differ between A and B.")
    unres_a = pa.get("unresolved_external_inputs") or []
    unres_b = pb.get("unresolved_external_inputs") or []
    if unres_a != unres_b:
        in_diffs.append("unresolved_external_inputs")
        in_warns.append(
            f"Unresolved external input references differ: A={unres_a} vs B={unres_b}"
        )
    has_unresolved = bool(unres_a or unres_b)
    if in_diffs:
        _record_dim(
            "input_and_geometry",
            in_diffs,
            in_warns,
            has_data=True,
            match_detail="",
            unknown_detail="",
        )
    elif has_unresolved:
        dims["input_and_geometry"] = {
            "status": "UNKNOWN",
            "detail": f"unresolved external inputs: {', '.join(sorted(set(unres_a) | set(unres_b)))}",
        }
    elif pa.get("input_sha256") and pb.get("input_sha256"):
        dims["input_and_geometry"] = {
            "status": "MATCH",
            "detail": "input text & resolved external files match (best-effort inventory)",
        }
    else:
        dims["input_and_geometry"] = {"status": "UNKNOWN", "detail": "missing input_sha256"}

    # 2. Numerical accuracy (energy agreement only; never silently waived or claimed when points lack energy)
    max_de: Optional[float] = None
    missing_e = False
    for pt in points:
        de = pt.get("abs_delta_energy")
        if de is None:
            missing_e = True
        else:
            max_de = de if max_de is None else max(max_de, de)
    if not points:
        dims["numerical_accuracy"] = {"status": "UNKNOWN", "detail": "no overlapping points"}
    elif max_de is not None and max_de > energy_tol:
        dims["numerical_accuracy"] = {
            "status": "DIFFERENT",
            "detail": f"max |dE|={max_de:.3e} Ha > tol {energy_tol:.1e} Ha",
        }
    elif missing_e or max_de is None:
        dims["numerical_accuracy"] = {
            "status": "UNKNOWN",
            "detail": "total energy unavailable on one or more overlapping points",
        }
    else:
        dims["numerical_accuracy"] = {
            "status": "MATCH",
            "detail": f"energy agreement (max |dE|={max_de:.3e} Ha <= {energy_tol:.1e} Ha; forces/residuals not checked)",
        }

    # 3. Execution topology
    topo_diffs: List[str] = []
    topo_warns: List[str] = []
    if not points:
        topo_diffs.append("no matching (ranks, threads)")
        topo_warns.append("No matching (ranks, threads) configurations found between A and B.")
    if pa.get("mpiexec") and pb.get("mpiexec") and pa["mpiexec"] != pb["mpiexec"]:
        topo_diffs.append("mpiexec")
        topo_warns.append(f"MPI launcher differs: {pa['mpiexec']} vs {pb['mpiexec']}")
    if pa.get("affinity_cpus") and pb.get("affinity_cpus") and pa["affinity_cpus"] != pb["affinity_cpus"]:
        topo_diffs.append(f"affinity_cpus ({pa['affinity_cpus']} vs {pb['affinity_cpus']})")
        topo_warns.append(
            f"CPU affinity count differs: {pa['affinity_cpus']} vs {pb['affinity_cpus']}"
        )
    has_launcher = bool(pa.get("mpiexec") and pb.get("mpiexec"))
    has_affinity = bool(pa.get("affinity_cpus") and pb.get("affinity_cpus"))
    if topo_diffs:
        _record_dim(
            "execution_topology",
            topo_diffs,
            topo_warns,
            has_data=True,
            match_detail="",
            unknown_detail="",
        )
    elif points and has_launcher and has_affinity:
        dims["execution_topology"] = {
            "status": "MATCH",
            "detail": "same MPI/OpenMP topology, launcher & affinity",
        }
    elif points and has_launcher:
        dims["execution_topology"] = {
            "status": "MATCH",
            "detail": "same (ranks, threads) & launcher (affinity_cpus unrecorded)",
        }
    else:
        dims["execution_topology"] = {
            "status": "UNKNOWN",
            "detail": "missing launcher/affinity metadata",
        }

    # 4. Build configuration
    bld_diffs: List[str] = []
    bld_warns: List[str] = []
    if pa.get("build_type") and pb.get("build_type") and pa["build_type"] != pb["build_type"]:
        bld_diffs.append(f"build_type ({pa['build_type']} vs {pb['build_type']})")
        bld_warns.append(f"CMake build_type differs: {pa['build_type']} vs {pb['build_type']}")
    for k in ("compiler_c", "compiler_cxx", "compiler_fortran"):
        if pa.get(k) and pb.get(k) and pa[k] != pb[k]:
            bld_diffs.append(k)
            bld_warns.append(f"Build {k} differs: {pa[k]} vs {pb[k]}")
    fa, fb = pa.get("compiler_flags"), pb.get("compiler_flags")
    if isinstance(fa, dict) and isinstance(fb, dict) and fa != fb:
        bld_diffs.append("compiler_flags")
        bld_warns.append("Compiler optimization/build flags differ between A and B.")
    la, lb = pa.get("libraries"), pb.get("libraries")
    if isinstance(la, dict) and isinstance(lb, dict):
        if (la.get("mlir_target"), la.get("mlir_mcpu")) != (lb.get("mlir_target"), lb.get("mlir_mcpu")):
            bld_diffs.append("mlir_target/mcpu")
            bld_warns.append(
                f"MLIR target/mcpu differs: ({la.get('mlir_target')}, {la.get('mlir_mcpu')}) "
                f"vs ({lb.get('mlir_target')}, {lb.get('mlir_mcpu')})"
            )
    _record_dim(
        "build_configuration",
        bld_diffs,
        bld_warns,
        has_data=bool(pa.get("build_type") and pb.get("build_type")),
        match_detail="same build type, compilers & flags",
        unknown_detail="missing build metadata",
    )

    # 5. Runtime backend (compiled cp2k_flags + explicit CP2K_MLIR_*/CP2K_VDW_* env toggles)
    be_diffs: List[str] = []
    be_warns: List[str] = []
    has_be = False
    ea_be, eb_be = pa.get("runtime_backend_env"), pb.get("runtime_backend_env")
    if isinstance(ea_be, dict) and isinstance(eb_be, dict):
        has_be = True
        if ea_be != eb_be:
            changed = [
                f"{k} ({ea_be.get(k, '<unset>')} vs {eb_be.get(k, '<unset>')})"
                for k in sorted(set(ea_be.keys()) | set(eb_be.keys()))
                if ea_be.get(k) != eb_be.get(k)
            ]
            be_diffs.extend(changed)
            be_warns.append("Runtime backend environment toggles differ: " + ", ".join(changed))
    else:
        # Backward compatibility for saved baselines with legacy `active_mlir_backends`
        ba, bb = pa.get("active_mlir_backends"), pb.get("active_mlir_backends")
        if isinstance(ba, dict) and isinstance(bb, dict):
            has_be = True
            if ba != bb:
                changed = [
                    f"{k} ({ba.get(k)} vs {bb.get(k)})"
                    for k in sorted(set(ba.keys()) | set(bb.keys()))
                    if ba.get(k) != bb.get(k)
                ]
                be_diffs.extend(changed)
                be_warns.append("Runtime backend configuration differs: " + ", ".join(changed))
    fa_flags, fb_flags = pa.get("cp2k_flags"), pb.get("cp2k_flags")
    if isinstance(fa_flags, list) and isinstance(fb_flags, list):
        has_be = True
        if sorted(fa_flags) != sorted(fb_flags):
            only_a = sorted(set(fa_flags) - set(fb_flags))
            only_b = sorted(set(fb_flags) - set(fa_flags))
            be_diffs.append(f"cp2k_flags (-{only_a}/+{only_b})")
            be_warns.append(f"Compiled cp2k_flags differ: only in A={only_a}, only in B={only_b}")
    _record_dim(
        "runtime_backend",
        be_diffs,
        be_warns,
        has_data=has_be,
        match_detail="same compiled features & configured backend env toggles",
        unknown_detail="missing backend metadata",
    )

    # 6. Hardware
    hw_diffs: List[str] = []
    hw_warns: List[str] = []
    if pa.get("host") and pb.get("host") and pa["host"] != pb["host"]:
        hw_diffs.append("host")
        hw_warns.append(f"Host differs: {pa['host']} vs {pb['host']}")
    if pa.get("arch") and pb.get("arch") and pa["arch"] != pb["arch"]:
        hw_diffs.append("arch")
        hw_warns.append(f"Architecture differs: {pa['arch']} vs {pb['arch']}")
    if pa.get("cpu_model") and pb.get("cpu_model") and pa["cpu_model"] != pb["cpu_model"]:
        hw_diffs.append("cpu_model")
        hw_warns.append(f"CPU model differs: {pa['cpu_model']} vs {pb['cpu_model']}")
    if pa.get("cpu_isa") and pb.get("cpu_isa") and pa["cpu_isa"] != pb["cpu_isa"]:
        hw_diffs.append("cpu_isa")
        hw_warns.append("Host CPU ISA flags differ between A and B.")
    _record_dim(
        "hardware",
        hw_diffs,
        hw_warns,
        has_data=bool(pa.get("host") or pa.get("cpu_model")),
        match_detail="same host, CPU model & ISA",
        unknown_detail="missing hardware metadata",
    )

    # 7. Measurement protocol
    ma = payload_a.get("measurement")
    mb = payload_b.get("measurement")
    m_diffs: List[str] = []
    m_warns: List[str] = []
    if isinstance(ma, dict) and isinstance(mb, dict):
        m_diffs = [k for k in ("repeats", "warmup", "wisdom") if ma.get(k) != mb.get(k)]
        if m_diffs:
            m_warns.append(
                f"Measurement protocol differs ({', '.join(m_diffs)}): A={ma} vs B={mb}"
            )
    _record_dim(
        "measurement_protocol",
        m_diffs,
        m_warns,
        has_data=isinstance(ma, dict) and isinstance(mb, dict),
        match_detail=(
            f"repeats={ma.get('repeats')}, warmup={ma.get('warmup')}, wisdom={ma.get('wisdom')}"
            if isinstance(ma, dict)
            else ""
        ),
        unknown_detail="legacy benchmark JSON (no measurement block)",
    )

    return dims, extra_warnings


def render_comparability_block(comparability: Dict[str, Dict[str, str]]) -> List[str]:
    labels = (
        ("input_and_geometry", "Input and geometry"),
        ("numerical_accuracy", "Numerical tolerance"),
        ("execution_topology", "MPI / OpenMP topology"),
        ("build_configuration", "Build / compiler flags"),
        ("runtime_backend", "Runtime backend / MLIR"),
        ("hardware", "Hardware / ISA"),
        ("measurement_protocol", "Measurement protocol"),
    )
    lines = ["Comparability:"]
    varied: List[str] = []
    unexpected: List[str] = []
    for key, label in labels:
        info = comparability.get(key)
        if not info:
            continue
        status = info.get("status", "UNKNOWN")
        detail = info.get("detail", "")
        if status == "INTENTIONAL_DIFF":
            varied.append(key)
        elif status == "DIFFERENT":
            unexpected.append(key)
        suffix = f" ({detail})" if detail and status != "MATCH" else ""
        lines.append(f"  {label:<24s} {status}{suffix}")
    if varied and not unexpected:
        lines.append(f"  Control variables:       MATCH (intentional diff: {', '.join(varied)})")
    elif varied and unexpected:
        lines.append(
            f"  Control variables:       MISMATCH ({', '.join(unexpected)}; intentional diff: {', '.join(varied)})"
        )
    return lines


def generate_shell_completion(shell: str, commands: Sequence[str]) -> str:
    """Generate lightweight shell completion script for bash, zsh, or fish."""
    cmds = " ".join(commands)
    common_flags = (
        "--repo --worktree --build-dir --build-profile --config --local-config "
        "--no-local-config --ranks --threads --jobs --level --json --dry-run "
        "--no-cache --refresh-cache --wait-resource --help"
    )
    if shell == "bash":
        return (
            "# cp2k-dev bash completion (eval \"$(tools/cp2k-dev completion bash)\")\n"
            "_cp2k_dev_completions() {\n"
            "  local cur=\"${COMP_WORDS[COMP_CWORD]}\"\n"
            "  if [[ ${COMP_CWORD} -eq 1 ]]; then\n"
            f"    COMPREPLY=( $(compgen -W \"{cmds} {common_flags}\" -- \"$cur\") )\n"
            "  else\n"
            f"    COMPREPLY=( $(compgen -W \"{common_flags}\" -- \"$cur\") )\n"
            "  fi\n"
            "}\n"
            "complete -o default -F _cp2k_dev_completions cp2k-dev\n"
        )
    if shell == "zsh":
        return (
            "#compdef cp2k-dev\n"
            "# cp2k-dev zsh completion (eval \"$(tools/cp2k-dev completion zsh)\")\n"
            "_cp2k_dev() {\n"
            f"  local -a subcmds=({cmds})\n"
            f"  local -a flags=({common_flags})\n"
            "  if (( CURRENT == 2 )); then\n"
            "    _describe 'command' subcmds\n"
            "  else\n"
            "    _arguments '*:options:('\"$flags\"')' '*:file:_files'\n"
            "  fi\n"
            "}\n"
            "compdef _cp2k_dev cp2k-dev\n"
        )
    if shell == "fish":
        lines = [
            "# cp2k-dev fish completion (tools/cp2k-dev completion fish | source)",
            "complete -c cp2k-dev -f",
        ]
        for c in commands:
            lines.append(f"complete -c cp2k-dev -n '__fish_use_subcommand' -a '{c}'")
        for flag in ("json", "dry-run", "no-cache", "refresh-cache", "wait-resource", "help"):
            lines.append(f"complete -c cp2k-dev -l '{flag}'")
        return "\n".join(lines) + "\n"
    raise ValueError(f"Unsupported shell '{shell}' (expected bash, zsh, or fish)")


def collect_effective_config(
    repo: Path,
    build: Any,
    config: Any,
    budget: Dict[str, Any],
    *,
    shared_dir: Optional[Path],
    shared_dir_source: str,
    cache_dir: Path,
    cache_dir_source: str,
) -> Dict[str, Any]:
    """Assemble effective cp2k-dev configuration values alongside their exact provenance source."""
    return {
        "repo": str(repo.resolve()),
        "project_config": {
            "path": str(config.project_config_path) if config.project_config_path else None,
            "loaded": bool(config.project_config_loaded),
        },
        "local_config": {
            "path": str(config.local_config_path) if config.local_config_path else None,
            "loaded": bool(config.local_config_loaded),
        },
        "shared_dir": {"value": str(shared_dir) if shared_dir else None, "source": shared_dir_source},
        "build_dir": {"value": str(build.build_dir), "source": build.source_mode},
        "build_type": build.build_type,
        "mpiexec": {"value": build.mpiexec, "source": getattr(build, "mpiexec_source", "auto")},
        "cache_dir": {"value": str(cache_dir), "source": cache_dir_source},
        "resources": {
            "jobs": {"value": budget["jobs"], "source": budget["jobs_source"]},
            "ranks": {"value": budget["mpiranks"], "source": budget["ranks_source"]},
            "threads": {"value": budget["ompthreads"], "source": budget["threads_source"]},
            "maxtasks": {"value": budget["maxtasks"], "source": budget["maxtasks_source"]},
        },
        "build_profiles": sorted(config.build_profiles.keys()),
        "domains": sorted(config.domains.keys()),
    }


def render_effective_config(eff: Dict[str, Any]) -> str:
    res = eff["resources"]
    lines = [
        "=== cp2k-dev effective configuration ===",
        f"Repo:           {eff['repo']}",
        f"Project config: {eff['project_config']['path']} (loaded={eff['project_config']['loaded']})",
        f"Local config:   {eff['local_config']['path']} (loaded={eff['local_config']['loaded']})",
        f"Shared dir:     {eff['shared_dir']['value']} [{eff['shared_dir']['source']}]",
        f"Build dir:      {eff['build_dir']['value']} [{eff['build_dir']['source']}] ({eff['build_type']})",
        f"MPI launcher:   {eff['mpiexec']['value']} [{eff['mpiexec']['source']}]",
        f"Test cache:     {eff['cache_dir']['value']} [{eff['cache_dir']['source']}]",
        f"Build jobs:     {res['jobs']['value']} [{res['jobs']['source']}]",
        f"MPI ranks:      {res['ranks']['value']} [{res['ranks']['source']}]",
        f"OMP threads:    {res['threads']['value']} [{res['threads']['source']}]",
        f"Regtest tasks:  {res['maxtasks']['value']} [{res['maxtasks']['source']}]",
        f"Build profiles: {', '.join(eff['build_profiles'])}",
        f"Domains:        {', '.join(eff['domains'])}",
    ]
    return "\n".join(lines)
