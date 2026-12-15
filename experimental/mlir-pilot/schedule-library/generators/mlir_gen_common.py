#!/usr/bin/env python3
"""Shared parametric MLIR payload generation utilities for CP2K MLIR Pilot.

Reused across both non-local vdW (gen_vdw_payloads.py) and GPW XC GGA
(gen_xc_payloads.py). Zero external dependencies (Python 3 stdlib only).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict

TILE = 64
MAX_1D = 16777216


def maps(n: int, name: str = "#map_1d") -> str:
    """Return comma-separated indexing map references."""
    return ", ".join([name] * n)


def types(n: int, ty: str) -> str:
    """Return comma-separated MLIR tensor/scalar types."""
    return ", ".join([ty] * n)


def run_generator_cli(description: str, generators: Dict[str, Callable[[], str]]) -> None:
    """Standard CLI entry point for parametric MLIR payload generators."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for generated .mlir files",
    )
    ap.add_argument("--payload", default="all", choices=["all", *generators.keys()])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = list(generators.keys()) if args.payload == "all" else [args.payload]
    for name in names:
        (args.out_dir / f"{name}.mlir").write_text(generators[name]())
