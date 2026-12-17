#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Check the four MPI runs of vdw_layout.inp against the pre-refactor Ar dimer."""

import argparse
import math
import re
from pathlib import Path


def compare(path: Path, label: str, values: list[float], ref: list[float], tol: float) -> None:
    if len(values) != len(ref) or not all(map(math.isfinite, values)):
        raise ValueError(f"{path}: invalid {label}: {values}")
    error = max(abs(x - y) for x, y in zip(values, ref))
    if error > tol:
        raise ValueError(f"{path}: maximum {label} error {error:.3e} exceeds {tol:.3e}")


def check(path: Path, px: int, stress: bool) -> None:
    text = path.read_text()
    if "PROGRAM ENDED AT" not in text or not re.search(r"SCF run converged in\s+8 steps", text):
        raise ValueError(f"{path}: expected eight SCF steps and normal termination")
    grids = re.findall(r"Real space group dimensions\s+(\d+)\s+(\d+)", text)
    if grids != [(str(px), str(4 // px))]:
        raise ValueError(f"{path}: unexpected grid(s): {grids}")
    # Each SCF evaluation transforms 20 channels in pairs. Only the final
    # analytic stress evaluation needs explicit reciprocal vectors.
    calls = {name: int(n) for name, n in re.findall(r"^ +(\w+) +(\d+) +\d+\.\d+", text, re.M)}
    for name in ("vdw_r2c_fw_2ch", "vdw_r2c_bw_2ch"):
        if calls.get(name) != 10 * (9 - int(stress)):
            raise ValueError(f"{path}: unexpected {name} count: {calls.get(name)}")
    if calls.get("vdW_energy", 0) != int(stress):
        raise ValueError(f"{path}: unexpected explicit G-vector contraction count")
    energy = re.findall(r"ENERGY\| Total FORCE_EVAL .*?\[hartree\]\s+(\S+)", text)
    compare(path, "energy (Ha)", list(map(float, energy)), [-42.003382755238036], 1e-10)
    forces = [float(v) for line in text.splitlines() if re.match(r" FORCES\| +\d+ ", line)
              for v in line.split()[2:5]]
    compare(path, "force (Ha/bohr)", forces, [
        -2.67018102e-4, -1.38945922e-4, -8.98837130e-5,
        2.60616600e-4, 1.28454315e-4, 8.06702930e-5,
    ], 1e-9)
    if stress:
        tensor = [float(v) for line in text.split("STRESS| 1/3")[0].splitlines()
                  if re.match(r" STRESS\| +[xyz] +[-+0-9]", line) for v in line.split()[2:5]]
        compare(path, "stress (bar)", tensor, [
            3966.43568990, 1049.93234430, 85.9954423459,
            1049.93234430, 1375.28099093, 55.3881119575,
            85.9954423459, 55.3881119575, 1316.53423225,
        ], 1e-8)
    print(f"{path.name}: passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for x in (4, 2):
        for mode in ("NONE", "ANALYTICAL"):
            check(args.directory / f"{x}-{mode}.out", x, mode == "ANALYTICAL")
