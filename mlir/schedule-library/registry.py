"""Single source of truth for CP2K MLIR kernel ABI metadata and payload registration.

All downstream consumers derive their lists from `PAYLOADS`:
  - `PRODUCTION_PAYLOADS`: AOT `.o` artifacts compiled for CP2K (`obj_name is not None`)
  - `VERIFY_PAYLOADS`: full payload x 4-target verification matrix
  - `cmake_manifest(ir_dir)`: CMake `_mlir_objs` and `_mlir_deps` (no duplicated file lists)

Also holds CP2K-specific kernel specialization constants (`TILE`, `MAX_1D`, etc.)
separately from generic IR construction helpers in `mlir_ir.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple


LIB_DIR = Path(__file__).resolve().parent
PILOT_DIR = LIB_DIR.parent
GEN_DIR = LIB_DIR / "generators"
PAYLOADS_DIR = LIB_DIR / "payloads"


# ---------------------------------------------------------------------------
# CP2K Kernel Specialization & C ABI Constants
# ---------------------------------------------------------------------------
TILE = 64                   # 1D streaming tile width (matches *_tile64 C ABI & C++ bridges)
MAX_1D = 16777216           # Static upper bound for 1D pointer-backed grid polynomial/map tensors
GRID_MAX_1D = 1073741824    # Static upper bound for flattened 3D CP2K real-space grid buffers
VDW_NQS = 20                # Non-local vdW-DF spline q-point count
VDW_MAX_KTAB_PACKED = 65536 # Static upper bound for packed vdW kernel tables
GRID_MC_STRIDE = 64         # Leading batch stride for Ruffini-Horner grid_move_center matrices
OT_DIIS_MAX_M = 7           # Maximum fused OT-DIIS subspace history depth (m = 1..7)
CORE_PPL_BATCH = 8          # 8-wide primitive-Gaussian-pair SIMD batch width (Core PPL)
ABI_HEADER_NAME = "cp2k_mlir_kernels_abi.h"


# ---------------------------------------------------------------------------
# Canonical Payload Registry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PayloadSpec:
    name: str
    cpu_pipeline: str
    gpu_pipeline: str
    obj_name: Optional[str] = None
    generator: Optional[str] = None
    builder_fn: Optional[str] = None
    target_aware: bool = False
    uses_math_ops: bool = False
    extra_deps: Tuple[str, ...] = ()
    integrated_path: Optional[str] = None
    integrated_targets: Tuple[str, ...] = ()
    scientific_validation: str = "codegen_fixture_only"
    validated_targets: Tuple[str, ...] = ()

    @property
    def is_production(self) -> bool:
        return self.obj_name is not None

    @property
    def is_programmatic(self) -> bool:
        return self.generator is not None

    @property
    def fixture_path(self) -> Optional[Path]:
        return None if self.is_programmatic else (PAYLOADS_DIR / f"{self.name}.mlir")

    @property
    def generator_path(self) -> Optional[Path]:
        return (GEN_DIR / f"{self.generator}.py") if self.generator is not None else None

    def build(self, target: Any) -> None:
        if self.generator is None or self.builder_fn is None:
            raise RuntimeError(
                f"Payload '{self.name}' is a static .mlir fixture and has no Python builder."
            )
        gen_str = str(GEN_DIR)
        if gen_str not in sys.path:
            sys.path.insert(0, gen_str)
        mod = importlib.import_module(self.generator)
        fn = getattr(mod, self.builder_fn)
        if self.target_aware:
            fn(target)
        else:
            fn()


PAYLOADS: Tuple[PayloadSpec, ...] = (
    # --- Compute-bound small contractions (vdW & conceptual generalization) ---
    PayloadSpec("vdw_energy",           "cpu_compute_bound", "gpu_compute"),
    PayloadSpec("weighted_contraction", "cpu_compute_bound", "gpu_compute"),
    PayloadSpec(
        "vdw_energy_packed", "cpu_compute_bound", "gpu_compute",
        obj_name="vdw_energy_mlir.o",
        generator="gen_vdw_payloads", builder_fn="build_vdw_energy_packed",
        uses_math_ops=True,
        integrated_path="mlir/csrc/cp2k_mlir_vdw_bridge.cpp (CP2K_MLIR_VDW)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    # --- Memory-bound fused streaming & interleaved complex tiles (vdW, XC/PBE, PW) ---
    PayloadSpec("vdw_spline",           "cpu_memory_bound",  "gpu_memory"),
    PayloadSpec("xc_postprocess",       "cpu_memory_bound",  "gpu_memory"),
    PayloadSpec(
        "vdw_q0_kernels", "cpu_memory_bound", "gpu_memory",
        obj_name="vdw_q0_kernels_mlir.o",
        generator="gen_vdw_payloads", builder_fn="build_vdw_q0_kernels",
        target_aware=True,
        uses_math_ops=True,
        extra_deps=("generators/gen_pw_payloads.py",),
        integrated_path="mlir/csrc/cp2k_mlir_vdw_bridge.cpp (CP2K_MLIR_VDW)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    PayloadSpec(
        "xc_gga_kernels", "cpu_memory_bound", "gpu_memory",
        obj_name="xc_gga_kernels_mlir.o",
        generator="gen_xc_payloads", builder_fn="build_xc_gga_kernels",
        target_aware=True,
        uses_math_ops=True,
        extra_deps=("generators/gen_pw_payloads.py",),
        integrated_path="src/xc/xc_gga_ops.cpp (CP2K_MLIR_XC)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    PayloadSpec(
        "xc_libxc_kernels", "cpu_memory_bound", "gpu_memory",
        obj_name="xc_libxc_kernels_mlir.o",
        generator="gen_xc_payloads", builder_fn="build_xc_libxc_kernels",
        target_aware=True,
        uses_math_ops=True,
        integrated_path="src/xc/xc_gga_ops.cpp (CP2K_MLIR_XC)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    PayloadSpec(
        "xc_pbe_kernels", "cpu_memory_bound", "gpu_memory",
        obj_name="xc_pbe_kernels_mlir.o",
        generator="gen_pbe_payloads", builder_fn="build_xc_pbe_kernels",
        target_aware=True,
        uses_math_ops=True,
        extra_deps=("generators/gen_xc_payloads.py",),
        integrated_path="src/xc/xc_pbe_driver.cpp (CP2K_MLIR_XC)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    PayloadSpec(
        "pw_kernels", "cpu_memory_bound", "gpu_memory",
        obj_name="pw_kernels_mlir.o",
        generator="gen_pw_payloads", builder_fn="build_pw_kernels",
        target_aware=True,
        integrated_path="src/pw/pw_ops.cpp + pw_fft_exec.cpp + qs_dispersion_nonloc_kernels.c",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    # --- Reusable domain-neutral linear algebra & OT specialized kernels ---
    PayloadSpec(
        "linalg_kernels", "cpu_memory_bound", "gpu_memory",
        obj_name="linalg_kernels_mlir.o",
        generator="gen_linalg_payloads", builder_fn="build_linalg_kernels",
        target_aware=True,
        integrated_path="src/pw/pw_ops.cpp + src/ot/ (CP2K_MLIR_PW/OT)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    PayloadSpec(
        "ot_kernels", "cpu_memory_bound", "gpu_memory",
        obj_name="ot_kernels_mlir.o",
        generator="gen_ot_payloads", builder_fn="build_ot_kernels",
        uses_math_ops=True,
        integrated_path="src/ot/ot_minimizer.cpp + ot_preconditioner.cpp (CP2K_MLIR_OT)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    # --- Core pseudopotential auxiliary kernels ---
    PayloadSpec(
        "core_kernels", "cpu_memory_bound", "gpu_memory",
        obj_name="core_kernels_mlir.o",
        generator="gen_core_payloads", builder_fn="build_core_kernels",
        uses_math_ops=True,
        integrated_path="src/aobasis/core_ppl_integrals.cpp (CP2K_MLIR_CORE)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    # --- Masked dynamic-span & per-k1-plane realspace grid kernels ---
    PayloadSpec(
        "grid_move_center", "cpu_masked_span", "gpu_grid",
        obj_name="grid_move_center_mlir.o",
        generator="gen_grid_payloads", builder_fn="build_grid_move_center",
        target_aware=True,
        integrated_path="mlir/csrc/cp2k_mlir_grid_bridge.cpp (CP2K_MLIR_GRID)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    PayloadSpec(
        "grid_collocate", "cpu_masked_span", "gpu_grid",
        obj_name="grid_collocate_mlir.o",
        generator="gen_grid_payloads", builder_fn="build_grid_collocate",
        target_aware=True,
        integrated_path="mlir/csrc/cp2k_mlir_grid_bridge.cpp (CP2K_MLIR_GRID)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
    PayloadSpec(
        "grid_integrate", "cpu_masked_span", "gpu_grid",
        obj_name="grid_integrate_mlir.o",
        generator="gen_grid_payloads", builder_fn="build_grid_integrate",
        target_aware=True,
        integrated_path="mlir/csrc/cp2k_mlir_grid_bridge.cpp (CP2K_MLIR_GRID)",
        integrated_targets=("cpu",),
        scientific_validation="standalone_and_cp2k_regtests",
        validated_targets=("x86_64_cpu",),
    ),
)

PRODUCTION_PAYLOADS: Tuple[PayloadSpec, ...] = tuple(p for p in PAYLOADS if p.is_production)
VERIFY_PAYLOADS: Tuple[PayloadSpec, ...] = PAYLOADS
PAYLOAD_BY_NAME: Dict[str, PayloadSpec] = {p.name: p for p in PAYLOADS}


ABI_STAMP_NAME = "cp2k_mlir_kernels_abi.h.stamp"

_PAYLOAD_INFRA_DEPS: Tuple[Path, ...] = (
    LIB_DIR / "mlir_ir.py",
    LIB_DIR / "schedules.py",
    LIB_DIR / "toolchain.py",
    LIB_DIR / "registry.py",
    LIB_DIR / "compile_mlir.py",
)

_MATH_OPS_DEP: Path = LIB_DIR / "mlir_math_ops.py"

_CORE_INFRA_DEPS: Tuple[Path, ...] = (
    PILOT_DIR / "scripts" / "build_mlir_kernels.sh",
    LIB_DIR / "_find_mlir_python.sh",
    LIB_DIR / "abi.py",
    _MATH_OPS_DEP,
    *_PAYLOAD_INFRA_DEPS,
)


def payload_deps(spec: PayloadSpec) -> List[Path]:
    """Return minimal source dependencies required to build a single payload."""
    deps: List[Path] = list(_PAYLOAD_INFRA_DEPS)
    if spec.uses_math_ops:
        deps.append(_MATH_OPS_DEP)
    if spec.generator_path is not None:
        deps.append(spec.generator_path)
    elif spec.fixture_path is not None:
        deps.append(spec.fixture_path)
    for rel in spec.extra_deps:
        deps.append(LIB_DIR / rel)
    return deps


def abi_header_deps() -> List[Path]:
    """Return source dependencies required to generate the unified C ABI header."""
    gen_deps = sorted({p.generator_path for p in PRODUCTION_PAYLOADS if p.generator_path is not None})
    return [LIB_DIR / "abi.py", _MATH_OPS_DEP, *_PAYLOAD_INFRA_DEPS, *gen_deps]


def cmake_manifest(ir_dir: Path) -> Tuple[List[Path], List[Path], Path]:
    """Derive CMake AOT object outputs, source dependencies, and ABI header from `PRODUCTION_PAYLOADS`."""
    objs = [ir_dir / p.obj_name for p in PRODUCTION_PAYLOADS if p.obj_name is not None]
    gen_deps = sorted({p.generator_path for p in PRODUCTION_PAYLOADS if p.generator_path is not None})
    deps = list(_CORE_INFRA_DEPS) + gen_deps
    return objs, deps, ir_dir / ABI_HEADER_NAME


def cmake_per_payload_manifest(
    ir_dir: Path,
) -> Tuple[List[Tuple[str, Path, List[Path]]], Path, Path, List[Path]]:
    """Return per-payload (name, obj_path, deps) entries plus ABI header, stamp, and deps."""
    entries: List[Tuple[str, Path, List[Path]]] = []
    for p in PRODUCTION_PAYLOADS:
        if p.obj_name is not None:
            entries.append((p.name, ir_dir / p.obj_name, payload_deps(p)))
    return entries, ir_dir / ABI_HEADER_NAME, ir_dir / ABI_STAMP_NAME, abi_header_deps()


def verify_registry() -> None:
    """Validate registry invariants (unique names/objects, existing fixtures/generators)."""
    seen_names: set[str] = set()
    seen_objs: set[str] = set()
    for p in PAYLOADS:
        if p.name in seen_names:
            raise ValueError(f"Duplicate payload name in registry: {p.name}")
        seen_names.add(p.name)
        if p.obj_name is not None:
            if p.obj_name in seen_objs:
                raise ValueError(f"Duplicate obj_name in registry: {p.obj_name}")
            seen_objs.add(p.obj_name)
        if p.is_programmatic:
            assert p.generator_path is not None and p.builder_fn is not None
            if not p.generator_path.is_file():
                raise FileNotFoundError(f"Missing generator file for '{p.name}': {p.generator_path}")
        else:
            assert p.fixture_path is not None
            if not p.fixture_path.is_file():
                raise FileNotFoundError(f"Missing static fixture for '{p.name}': {p.fixture_path}")
