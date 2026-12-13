#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Integration test: FC=/path/to/flang python3 test_flang_mod.py."""

from pathlib import Path
import subprocess
import tempfile


def test_restat():
    launcher = Path(__file__).resolve().with_name('flang-mod.py')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'CMakeLists.txt').write_text('''cmake_minimum_required(VERSION 3.22)
project(restat LANGUAGES Fortran)
set(CMAKE_Fortran_MODULE_DIRECTORY mod)
add_library(example STATIC provider.f90 user.f90 other.f90)
''')
        for name in ['user', 'other']:
            (root / f'{name}.f90').write_text(
                f'module {name}\nuse {name}_api\nend module\n')
        provider = root / 'provider.f90'

        def build(value, kind='integer', fail=False):
            provider.write_text(f'''module user_api
contains
{kind} function get()
get={value}
end function
end module
module other_api
integer, parameter :: code = 1
end module
''')
            if not (root / 'build.ninja').exists():
                subprocess.run(['cmake', '-G', 'Ninja', '.',
                                f'-DCMAKE_Fortran_COMPILER_LAUNCHER={launcher}'], cwd=root, check=True)
            rc = subprocess.run(['ninja', '-j4'], cwd=root, capture_output=True, text=True)
            assert (rc.returncode != 0) == fail, rc.stdout + rc.stderr
            return {p.name: p.stat().st_mtime_ns for p in root.rglob('*')
                    if p.suffix in ('.mod', '.o')}

        initial = build(1)
        body = build(2)
        assert {k for k in body if body[k] != initial[k]} == {'provider.f90.o'}
        broken = build('invalid syntax', fail=True)
        assert all(broken[k] == body[k] for k in body if k.endswith('.mod'))
        changed = build(2, 'real')
        assert changed['user.f90.o'] != body['user.f90.o']
        assert changed['other.f90.o'] == body['other.f90.o']
        assert not list(root.rglob('.flang-*'))


if __name__ == '__main__':
    test_restat()
