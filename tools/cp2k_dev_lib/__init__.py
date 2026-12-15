# SPDX-License-Identifier: GPL-2.0-or-later
"""Modular stdlib helpers for tools/cp2k-dev (diagnostics, configure, install)."""

from .configure_install import (
    build_configure_plan,
    run_configure,
    run_install,
)
from .env_doctor import (
    collect_doctor_report,
    detect_new_fypp_files,
    discover_dependency_prefixes,
    render_doctor_report,
)
from .provenance_compare import (
    collect_effective_config,
    enrich_provenance,
    evaluate_comparability,
    generate_shell_completion,
    render_comparability_block,
    render_effective_config,
    write_run_provenance,
)

__all__ = [
    "build_configure_plan",
    "collect_doctor_report",
    "collect_effective_config",
    "detect_new_fypp_files",
    "discover_dependency_prefixes",
    "enrich_provenance",
    "evaluate_comparability",
    "generate_shell_completion",
    "render_comparability_block",
    "render_doctor_report",
    "render_effective_config",
    "run_configure",
    "run_install",
    "write_run_provenance",
]
