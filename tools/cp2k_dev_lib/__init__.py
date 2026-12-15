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

__all__ = [
    "build_configure_plan",
    "collect_doctor_report",
    "detect_new_fypp_files",
    "discover_dependency_prefixes",
    "render_doctor_report",
    "run_configure",
    "run_install",
]
