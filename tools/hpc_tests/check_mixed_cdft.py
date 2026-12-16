#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Compare both HeH states after a QS/regtest-cdft-3 run with 2 or more ranks."""

import argparse
import math
from pathlib import Path


def read_forces(path: Path) -> list[float]:
    """Read the two Cartesian force vectors printed by the QS subcalculations."""
    forces = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 2 or fields[0] != "FORCES|" or not fields[1].isdigit():
            continue
        if int(fields[1]) != len(forces) // 3 + 1 or len(fields) != 6:
            raise ValueError(f"{path}: unexpected force row {line!r}")
        forces.extend(map(float, fields[2:5]))
    if len(forces) != 6 or not all(map(math.isfinite, forces)):
        raise ValueError(f"{path}: expected six finite components, got {forces}")
    return forces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Completed QS/regtest-cdft-3 directory")
    args = parser.parse_args()
    for state in (1, 2):
        # 9 builds serially, 4 builds on both groups and 5 also redistributes work.
        serial = read_forces(args.directory / f"HeH-mixed-cdft-9-r-{state}.out")
        for case in (4, 5):
            path = args.directory / f"HeH-mixed-cdft-{case}-r-{state}.out"
            parallel = read_forces(path)
            error = max(abs(a - b) for a, b in zip(serial, parallel))
            # These inputs print eight decimal places in scientific notation.
            if error > 1e-9:
                raise ValueError(f"{path}: maximum force difference {error:.3e} Ha/bohr")
            print(f"{path.name}  max |dF| = {error:.3e} Ha/bohr")


if __name__ == "__main__":
    main()
