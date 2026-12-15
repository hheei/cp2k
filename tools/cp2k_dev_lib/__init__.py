# SPDX-License-Identifier: GPL-2.0-or-later
"""Modular stdlib helpers for tools/cp2k-dev (diagnostics, configure, install, provenance)."""

from .configure_install import (
    build_configure_plan,
    run_configure,
    run_install,
)
from .env_doctor import (
    collect_doctor_report,
    collect_inherited_prefixes,
    render_doctor_report,
)
from .provenance_compare import (
    binary_revisions_match,
    collect_effective_config,
    enrich_provenance,
    evaluate_comparability,
    generate_shell_completion,
    normalize_vary_dimensions,
    query_cp2k_binary_info,
    render_comparability_block,
    render_effective_config,
    write_run_provenance,
)

__all__ = [
    "binary_revisions_match",
    "build_configure_plan",
    "collect_doctor_report",
    "collect_effective_config",
    "collect_inherited_prefixes",
    "enrich_provenance",
    "evaluate_comparability",
    "generate_shell_completion",
    "normalize_vary_dimensions",
    "query_cp2k_binary_info",
    "render_comparability_block",
    "render_doctor_report",
    "render_effective_config",
    "run_configure",
    "run_install",
    "write_run_provenance",
]
