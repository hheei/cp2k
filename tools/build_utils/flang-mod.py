#!/usr/bin/python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""CMake/Ninja compiler launcher for classic AOCC flang's V35 modules."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


STAMP = re.compile(rb"\d{2}/\d{2}/\d{4}  \d{2}:\d{2}:\d{2}\n")


def unchanged(old: Path, new: Path) -> bool:
    if not old.is_file() or old.stat().st_size != new.stat().st_size:
        return False
    # Keep all symbol records, including source locations. Only a timestamp
    # in the known header format is irrelevant to downstream compilers.
    with old.open('rb') as a, new.open('rb') as b:
        header = a.readline()
        if not header.startswith(b'V35 :') or header != b.readline() or a.readline() != b.readline():
            return False
        if not STAMP.fullmatch(a.readline()) or not STAMP.fullmatch(b.readline()):
            return False
        return a.read() == b.read()


def main(cmd: list[str]) -> int:
    if cmd[0].startswith('-march='):
        cmd.append(cmd.pop(0))
    if '-c' not in cmd or '-o' not in cmd:
        os.execvp(cmd[0], cmd)
    ddi = Path(cmd[cmd.index('-o') + 1] + '.ddi')
    if not ddi.is_file():
        os.execvp(cmd[0], cmd)
    rules = json.loads(ddi.read_bytes())['rules']
    modules = [Path(m['compiled-module-path']) for r in rules for m in r.get('provides', [])]
    if not modules or len({p.parent for p in modules}) != 1:
        os.execvp(cmd[0], cmd)

    directory = modules[0].parent
    # Ninja waits for the entire edge. Stage every module in a private -J
    # directory so a failed compile cannot replace any previous interface.
    with tempfile.TemporaryDirectory(dir=directory, prefix='.flang-') as tmp:
        for i, arg in enumerate(cmd):
            if arg.startswith('-J'):
                cmd[i:i + (2 if arg == '-J' else 1)] = [f'-I{directory}', f'-J{tmp}']
                break
        else:
            cmd.append(f'-J{tmp}')
        status = subprocess.call(cmd)
        if status:
            return status
        staged = Path(tmp)
        missing = [p.name for p in modules if not (staged / p.name).is_file()]
        if missing:
            sys.exit(f'flang did not produce expected modules: {missing}')
        for new in staged.iterdir():
            old = directory / new.name
            if old not in modules or not unchanged(old, new):
                new.replace(old)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
