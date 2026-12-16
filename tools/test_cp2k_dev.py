#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Automated tests for tools/cp2k-dev (host-neutrality, routing, locking, failure propagation)."""

from __future__ import annotations

import fcntl
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest

TOOLS_DIR = Path(__file__).resolve().parent
CLI_PATH = TOOLS_DIR / "cp2k-dev"


def load_cli_module():
    loader = importlib.machinery.SourceFileLoader("cp2k_dev_cli", str(CLI_PATH))
    spec = importlib.util.spec_from_loader("cp2k_dev_cli", loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    loader.exec_module(mod)
    return mod


cp2k_dev = load_cli_module()


def _make_executable(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    os.chmod(path, path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _create_fake_repo(root: Path, init_git: bool = True) -> Path:
    repo = root / "worktree"
    (repo / "src" / "motion").mkdir(parents=True)
    (repo / "src" / "pw").mkdir(parents=True)
    (repo / "plugins" / "tric" / "src").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "data").mkdir(parents=True)
    (repo / "tools").mkdir(parents=True)
    (repo / "tests" / "QS" / "regtest-tric").mkdir(parents=True)
    (repo / "tests" / "QS" / "regtest-custom").mkdir(parents=True)

    (repo / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.22)\n", encoding="utf-8")
    (repo / "README.md").write_text("# Fake CP2K\n", encoding="utf-8")
    (repo / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    (repo / "plugins" / "tric" / "README.md").write_text("# TRIC\n", encoding="utf-8")
    (repo / "plugins" / "tric" / "src" / "api.c").write_text("int f(void){return 0;}\n", encoding="utf-8")
    (repo / "src" / "motion" / "tric_optimizer.F").write_text("! tric\n", encoding="utf-8")
    (repo / "src" / "motion" / "tric_unittest.F").write_text("! ut\n", encoding="utf-8")
    (repo / "src" / "qs_environment.F").write_text("! core\n", encoding="utf-8")
    (repo / "tests" / "QS" / "regtest-tric" / "cluster_list.inp").write_text("&GLOBAL\n", encoding="utf-8")
    (repo / "tests" / "QS" / "regtest-tric" / "cluster_ids.inp").write_text("&GLOBAL\n", encoding="utf-8")
    (repo / "tests" / "QS" / "regtest-tric" / "TEST_FILES.toml").write_text(
        '"cluster_list.inp" = []\n"cluster_ids.inp" = []\n',
        encoding="utf-8",
    )
    (repo / "tests" / "QS" / "regtest-custom" / "a.inp").write_text("&GLOBAL\n", encoding="utf-8")
    (repo / "tests" / "QS" / "regtest-custom" / "TEST_FILES.toml").write_text(
        '"a.inp" = []\n',
        encoding="utf-8",
    )

    (repo / "tests" / "UNIT_TESTS").write_text(
        "\n".join(
            [
                "memory_utilities_unittest",
                "parallel_rng_types_unittest",
                "realspace_grid_cube_unittest",
                "tric_unittest                                            tric",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (repo / "tests" / "TEST_DIRS").write_text(
        "\n".join(
            [
                "QS/regtest-tric                                          tric",
                "QS/regtest-custom",
                "QS/regtest-dft-vdw-corr-1",
                "QS/regtest-dft-vdw-corr-2                                libxc libint !ifx",
                "QS/regtest-dft-vdw-corr-3                                libxc",
                "QS/regtest-dft-vdw-corr-4                                libdftd4",
                "DFTB/regtest-vdw",
                "QS/regtest-ps-implicit-1-1                               fftw3",
                "QS/regtest-ps-implicit-1-2                               fftw3",
                "QS/regtest-ps-implicit-1-3                               fftw3",
                "QS/regtest-ps-implicit-2-1",
                "QS/regtest-ps-implicit-2-2",
                "QS/regtest-ps-implicit-2-3",
                "QS/regtest-cdft-1",
                "QS/regtest-cdft-2",
                "QS/regtest-cdft-3                                        parallel mpiranks%2==0",
                "QS/regtest-cdft-hirshfeld",
                "QS/regtest-cdft-hirshfeld-2                              parallel mpiranks>1",
                "QS/regtest-cdft-hirshfeld-3",
                "QS/regtest-hirshfeld",
                "QS/regtest-gpw-2-1",
                "QS/regtest-gpw-2-2",
                "QS/regtest-ot",
                "QS/regtest-ot-1",
                "QS/regtest-gcscf",
                "QS/regtest-dm-ls-scf-1",
                "Fist/regtest-opt",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _make_executable(
        repo / "tests" / "do_regtest.py",
        "#!/usr/bin/env python3\nimport os, sys\nsys.exit(int(os.environ.get('FAKE_REGTEST_RC', '0')))\n",
    )
    _make_executable(
        repo / "tools" / "test_cp2k_dev.py",
        "#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n",
    )

    if init_git:
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo, check=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)

    return repo


def _create_fake_build(
    build_dir: Path,
    repo: Path,
    *,
    use_mpi: bool = True,
    use_tric: bool = True,
    tric_tests: bool = True,
    build_type: str = "RelWithDebInfo",
    flags: str = "omp fftw3 libxc parallel scalapack tric",
    mpiexec_path: Path | None = None,
    create_binaries: bool = True,
    create_parent_lock: bool = False,
) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "build.ninja").write_text("# fake ninja\n", encoding="utf-8")

    ext = ("pdbg" if build_type == "Debug" else "psmp") if use_mpi else (
        "sdbg" if build_type == "Debug" else "ssmp"
    )

    cache_lines = [
        f"CMAKE_HOME_DIRECTORY:INTERNAL={repo}",
        "CMAKE_GENERATOR:INTERNAL=Ninja",
        f"CMAKE_BUILD_TYPE:STRING={build_type}",
        f"CP2K_USE_MPI:BOOL={'ON' if use_mpi else 'OFF'}",
        "CP2K_USE_ACCEL:STRING=NONE",
        f"CP2K_USE_TRIC:BOOL={'ON' if use_tric else 'OFF'}",
        f"TRIC_BUILD_TESTS:BOOL={'ON' if tric_tests else 'OFF'}",
        "CP2K_USE_FFTW3:BOOL=ON",
        "CP2K_USE_LIBXC:BOOL=ON",
        "CP2K_USE_LIBINT2:BOOL=OFF",
        "CP2K_USE_DFTD4:BOOL=OFF",
    ]
    if use_mpi and mpiexec_path is not None:
        cache_lines.append(f"MPIEXEC_EXECUTABLE:FILEPATH={mpiexec_path}")
        cache_lines.append("MPIEXEC_NUMPROC_FLAG:STRING=-n")
    (build_dir / "CMakeCache.txt").write_text("\n".join(cache_lines) + "\n", encoding="utf-8")

    if use_tric and tric_tests:
        tric_ctest_dir = build_dir / "plugins" / "tric"
        tric_ctest_dir.mkdir(parents=True, exist_ok=True)
        (tric_ctest_dir / "CTestTestfile.cmake").write_text(
            f'add_test([=[tric_unit]=] "{build_dir / "bin" / "test_tric_unit"}")\n'
            f'add_test([=[tric_golden]=] "{build_dir / "bin" / "test_tric_golden"}")\n',
            encoding="utf-8",
        )

    if create_binaries:
        bin_dir = build_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        _make_executable(
            bin_dir / f"cp2k.{ext}",
            f"#!/usr/bin/env python3\nprint(' CP2K version 0.0')\nprint(' cp2kflags: {flags}')\n",
        )
        _make_executable(
            bin_dir / f"tric_unittest.{ext}",
            "#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n",
        )
        _make_executable(
            bin_dir / "test_tric_unit",
            "#!/usr/bin/env python3\nimport os, sys\nsys.exit(int(os.environ.get('FAKE_CTEST_RC', '0')))\n",
        )
        _make_executable(
            bin_dir / "test_tric_golden",
            "#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n",
        )

    if create_parent_lock:
        (build_dir.parent / "local.lock").touch()

    return build_dir


class TestHostNeutrality(unittest.TestCase):
    def test_no_hardcoded_host_strings_in_cli(self):
        sources = [CLI_PATH] + sorted((TOOLS_DIR / "cp2k_dev_lib").glob("*.py"))
        source = "\n".join(p.read_text(encoding="utf-8") for p in sources)
        forbidden_patterns = [
            r"/home/",
            r"2026\.2\.1-(debug|cpu|amd-cuda|tric)",
            r"aocc-compiler",
            r"znver5",
            r"sm_120",
            r"/\.venv/",
            r"cuda-13",
            r"Path\.home\(",
            r"XDG_CACHE_HOME",
        ]
        for pat in forbidden_patterns:
            self.assertIsNone(
                re.search(pat, source),
                f"Host-specific pattern {pat!r} found in tools/cp2k-dev",
            )

    def test_build_dir_discovery_order_and_serial_build(self):
        with tempfile.TemporaryDirectory(prefix="cp2k_dev_disc_") as td:
            root = Path(td)
            repo = _create_fake_repo(root, init_git=False)
            # Sibling ../build/cp2k auto-discovery
            sibling_build = _create_fake_build(
                root / "build" / "cp2k",
                repo,
                use_mpi=False,
                use_tric=False,
                tric_tests=False,
                build_type="Release",
                flags="omp fftw3 libxc",
            )
            found, mode = cp2k_dev.discover_build_dir(repo, None, env={})
            self.assertEqual(found, sibling_build.resolve())
            self.assertIn("../build/cp2k", mode)

            # Env override beats auto-discovery
            alt = root / "custom-build"
            found_env, mode_env = cp2k_dev.discover_build_dir(
                repo, None, env={"CP2K_DEV_BUILD_DIR": str(alt)}
            )
            self.assertEqual(found_env, alt.resolve())
            self.assertEqual(mode_env, "CP2K_DEV_BUILD_DIR")

            # Serial build requires no MPI launcher and no CUDA
            info = cp2k_dev.inspect_build(repo, str(sibling_build), env={})
            self.assertFalse(info.use_mpi)
            self.assertEqual(info.cp2k_ext, "ssmp")
            self.assertIsNone(info.mpiexec)
            self.assertEqual(info.accel, "NONE")

    def test_mpi_launcher_from_cmake_cache_and_mismatch_warning(self):
        with tempfile.TemporaryDirectory(prefix="cp2k_dev_mpi_") as td:
            root = Path(td)
            repo = _create_fake_repo(root, init_git=False)
            mpi_a = root / "mpi_a" / "bin" / "mpiexec"
            mpi_b = root / "mpi_b" / "bin" / "mpiexec"
            _make_executable(mpi_a, "#!/bin/sh\necho 'mpiexec (OpenRTE) 4.1.8'\n")
            _make_executable(mpi_b, "#!/bin/sh\necho 'HYDRA MPICH'\n")

            bdir = _create_fake_build(root / "build" / "cp2k", repo, use_mpi=True, mpiexec_path=mpi_a)
            info = cp2k_dev.inspect_build(repo, str(bdir), env={})
            self.assertEqual(info.mpiexec, f"{mpi_a} -n {{N}} --bind-to none")
            self.assertIsNone(info.mpiexec_warning)

            # Overriding with a different MPI launcher produces a mismatch warning
            info_override = cp2k_dev.inspect_build(
                repo, str(bdir), explicit_mpiexec=str(mpi_b), env={}
            )
            self.assertEqual(info_override.mpiexec, str(mpi_b))
            self.assertIsNotNone(info_override.mpiexec_warning)


class TestRoutingAndPlans(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cp2k_dev_route_")
        self.root = Path(self._tmp.name)
        self.repo = _create_fake_repo(self.root, init_git=True)
        self.mpiexec = self.root / "bin" / "mpiexec"
        _make_executable(self.mpiexec, "#!/bin/sh\necho 'Open MPI 4.1'\n")
        self.bdir = _create_fake_build(
            self.root / "build" / "cp2k",
            self.repo,
            use_mpi=True,
            use_tric=True,
            tric_tests=True,
            mpiexec_path=self.mpiexec,
            create_binaries=True,
            create_parent_lock=True,
        )
        self.build = cp2k_dev.inspect_build(self.repo, str(self.bdir), env={})

    def tearDown(self):
        self._tmp.cleanup()

    def test_docs_only_skips_build_and_tests(self):
        plan = cp2k_dev.build_plan(
            self.repo,
            self.build,
            "check",
            ["docs/guide.md", "README.md", "AGENTS.md", "DEVELOP.md", "plugins/tric/README.md"],
        )
        self.assertEqual(plan.mode, "docs-only")
        self.assertEqual(plan.build_targets_to_run, [])
        self.assertEqual(plan.ctests_runnable, [])
        self.assertEqual(plan.regtest_batches_runnable, [])

    def test_cmakelists_is_not_docs_only(self):
        plan = cp2k_dev.build_plan(self.repo, self.build, "check", ["CMakeLists.txt"])
        self.assertEqual(plan.mode, "build-and-test")
        self.assertEqual(plan.domains, ["core"])

    def test_tric_tiers_c17_fortran_and_unittest(self):
        # C17-only quick: CTest only, no cp2k-bin rebuild
        p_c_quick = cp2k_dev.build_plan(
            self.repo, self.build, "quick", ["plugins/tric/src/api.c"]
        )
        self.assertEqual(p_c_quick.ctests_runnable, ["tric_unit", "tric_golden"])
        self.assertEqual(p_c_quick.regtest_batches_runnable, [])
        self.assertEqual(p_c_quick.build_targets_to_run, ["test_tric_unit", "test_tric_golden"])

        # Ordinary L1 checks avoid the multi-minute electronic rollback suite.
        p_f_check = cp2k_dev.build_plan(
            self.repo, self.build, "check", ["src/motion/tric_optimizer.F"]
        )
        self.assertEqual(p_f_check.ctests_runnable, ["tric_unit", "tric_golden"])
        self.assertEqual(p_f_check.regtest_batches_runnable, ["QS/regtest-tric"])
        self.assertEqual(
            p_f_check.build_targets_to_run,
            ["test_tric_unit", "test_tric_golden", "cp2k-bin"],
        )

        # tric_unittest.F quick runs UNIT/tric_unittest
        p_ut_quick = cp2k_dev.build_plan(
            self.repo, self.build, "quick", ["src/motion/tric_unittest.F"]
        )
        self.assertIn("UNIT/tric_unittest", p_ut_quick.regtest_batches_runnable)

        # verify expands to related domains
        p_verify = cp2k_dev.build_plan(
            self.repo, self.build, "verify", ["src/motion/tric_optimizer.F"]
        )
        self.assertIn("Fist/regtest-opt", p_verify.regtest_batches_runnable)
        self.assertIn("QS/regtest-cdft-hirshfeld", p_verify.regtest_batches_runnable)
        self.assertIn("UNIT/tric_unittest", p_verify.regtest_batches_runnable)

    def test_rollback_selection_and_timeout(self):
        for path, level in (("src/qs_tric_state.F", "check"), ("src/qs_scf.F", "verify")):
            for override, expected in ((None, "1200"), (700, "700")):
                plan = cp2k_dev.build_plan(self.repo, self.build, level, [path], timeout=override)
                self.assertIn("UNIT/tric_unittest", plan.regtest_batches_runnable)
                cmd = plan.commands[-1]
                self.assertEqual(cmd[cmd.index("--timeout") + 1], expected)

    def test_vdw_implicit_cdft_scf_and_skip_reasons(self):
        p_vdw = cp2k_dev.build_plan(
            self.repo, self.build, "verify", ["src/qs_dispersion_d3.F"]
        )
        self.assertEqual(p_vdw.domains, ["vdw"])
        self.assertIn("QS/regtest-dft-vdw-corr-1", p_vdw.regtest_batches_runnable)
        self.assertIn("QS/regtest-dft-vdw-corr-3", p_vdw.regtest_batches_runnable)
        skipped_names = {s.name: s.reason for s in p_vdw.skipped}
        self.assertIn("QS/regtest-dft-vdw-corr-2", skipped_names)
        self.assertIn("libint", skipped_names["QS/regtest-dft-vdw-corr-2"])
        self.assertIn("QS/regtest-dft-vdw-corr-4", skipped_names)
        self.assertIn("libdftd4", skipped_names["QS/regtest-dft-vdw-corr-4"])

        p_imp = cp2k_dev.build_plan(
            self.repo, self.build, "check", ["src/pw/ps_implicit_methods.F"]
        )
        self.assertEqual(p_imp.domains, ["implicit"])
        self.assertEqual(
            p_imp.regtest_batches_runnable,
            ["QS/regtest-ps-implicit-1-1", "QS/regtest-ps-implicit-2-1"],
        )

        # CDFT with mpiranks=1 skips mpiranks>1 and mpiranks%2==0 cleanly
        p_cdft = cp2k_dev.build_plan(
            self.repo, self.build, "verify", ["src/qs_cdft_methods.F"], mpiranks=1
        )
        self.assertEqual(p_cdft.domains, ["cdft"])
        cdft_skipped = {s.name: s.reason for s in p_cdft.skipped}
        self.assertIn("QS/regtest-cdft-3", cdft_skipped)
        self.assertIn("QS/regtest-cdft-hirshfeld-2", cdft_skipped)

        p_scf = cp2k_dev.build_plan(self.repo, self.build, "check", ["src/qs_scf.F"])
        self.assertEqual(p_scf.domains, ["scf"])
        self.assertIn("QS/regtest-ot", p_scf.regtest_batches_runnable)

    def test_tests_only_reuses_existing_binaries_or_builds_missing(self):
        # Binaries exist -> reuse
        p_reuse = cp2k_dev.build_plan(
            self.repo, self.build, "check", ["tests/QS/regtest-custom/a.inp"]
        )
        self.assertEqual(p_reuse.mode, "tests-only")
        self.assertEqual(p_reuse.regtest_batches_runnable, ["QS/regtest-custom"])
        self.assertEqual(p_reuse.build_targets_to_run, [])
        self.assertFalse(p_reuse.smoketest)

        # A smoke run of the first input could miss edits to subsequent cases.
        p_quick_dir = cp2k_dev.build_plan(
            self.repo, self.build, "quick", ["tests/QS/regtest-custom/a.inp"]
        )
        self.assertFalse(p_quick_dir.smoketest)

        # Remove cp2k.psmp -> builds only missing target
        (self.bdir / "bin" / "cp2k.psmp").unlink()
        p_missing = cp2k_dev.build_plan(
            self.repo, self.build, "check", ["tests/QS/regtest-custom/a.inp"]
        )
        self.assertEqual(p_missing.build_targets_to_run, ["cp2k-bin"])

    def test_unknown_core_change_conservatively_expands(self):
        p_core = cp2k_dev.build_plan(
            self.repo, self.build, "check", ["src/qs_environment.F"]
        )
        self.assertEqual(p_core.domains, ["core"])
        self.assertIn("UNIT/realspace_grid_cube_unittest", p_core.regtest_batches_runnable)
        self.assertIn("QS/regtest-tric", p_core.regtest_batches_runnable)
        self.assertIn("QS/regtest-gpw-2-1", p_core.regtest_batches_runnable)

    def test_git_staged_unstaged_untracked_and_base(self):
        # Committed change relative to base
        base_sha = subprocess.run(
            ["git", "-C", str(self.repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        (self.repo / "src" / "qs_scf.F").write_text("! scf\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.repo), "add", "src/qs_scf.F"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-q", "-m", "scf"], check=True)

        # Staged + unstaged + untracked
        (self.repo / "src" / "pw" / "ps_implicit_methods.F").write_text("! imp\n", encoding="utf-8")
        subprocess.run(
            ["git", "-C", str(self.repo), "add", "src/pw/ps_implicit_methods.F"], check=True
        )
        (self.repo / "docs" / "guide.md").write_text("# Updated\n", encoding="utf-8")
        (self.repo / "src" / "qs_cdft_methods.F").write_text("! cdft\n", encoding="utf-8")

        changes = cp2k_dev.collect_git_changes(self.repo, base=base_sha)
        self.assertIn("src/qs_scf.F", changes.base_diff)
        self.assertIn("src/pw/ps_implicit_methods.F", changes.staged)
        self.assertIn("docs/guide.md", changes.unstaged)
        self.assertIn("src/qs_cdft_methods.F", changes.untracked)
        self.assertEqual(
            set(changes.all_files),
            {"src/qs_scf.F", "src/pw/ps_implicit_methods.F", "docs/guide.md", "src/qs_cdft_methods.F"},
        )


class TestExecutionFailureAndLocking(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cp2k_dev_exec_")
        self.root = Path(self._tmp.name)
        self.repo = _create_fake_repo(self.root, init_git=True)
        self.mpiexec = self.root / "bin" / "mpiexec"
        _make_executable(self.mpiexec, "#!/bin/sh\necho 'Open MPI 4.1'\n")
        self.bdir = _create_fake_build(
            self.root / "build" / "cp2k",
            self.repo,
            use_mpi=True,
            use_tric=True,
            tric_tests=True,
            mpiexec_path=self.mpiexec,
            create_binaries=True,
            create_parent_lock=True,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _run_cli(self, *args: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, str(CLI_PATH), *args],
            capture_output=True,
            text=True,
            env=env,
        )

    def test_status_and_plan_are_readonly_and_support_global_flag_positions(self):
        # Remove lock file to verify read-only commands never create it
        lock_file = self.bdir.parent / "local.lock"
        lock_file.unlink()
        wdir = self.root / "regtest-work"

        r1 = self._run_cli("--repo", str(self.repo), "--build-dir", str(self.bdir), "status", "--json")
        self.assertEqual(r1.returncode, 0, r1.stderr)
        data = json.loads(r1.stdout)
        self.assertEqual(data["build"]["cp2k_ext"], "psmp")
        self.assertFalse(lock_file.exists())

        r2 = self._run_cli(
            "plan", "--repo", str(self.repo), "--build-dir", str(self.bdir),
            "--workbasedir", str(wdir), "--domain", "tric", "--json"
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertFalse(lock_file.exists())
        self.assertFalse(wdir.exists())

    def test_clean_tree_never_silently_passes(self):
        r = self._run_cli("check", "--repo", str(self.repo), "--build-dir", str(self.bdir))
        self.assertEqual(r.returncode, cp2k_dev.EXIT_NO_CHANGES)
        self.assertIn("No local changes found", r.stderr)

    def test_all_skipped_never_silently_passes(self):
        # Build without TRIC
        no_tric_dir = _create_fake_build(
            self.root / "build_no_tric",
            self.repo,
            use_mpi=False,
            use_tric=False,
            tric_tests=False,
            flags="omp fftw3 libxc",
        )
        r = self._run_cli(
            "test", "tric", "--no-build",
            "--repo", str(self.repo),
            "--build-dir", str(no_tric_dir),
        )
        self.assertEqual(r.returncode, cp2k_dev.EXIT_ALL_SKIPPED)
        self.assertIn("CP2K_USE_TRIC is OFF", r.stdout)
        self.assertIn("missing flag 'tric'", r.stdout)

    def test_do_regtest_failure_propagates(self):
        r = self._run_cli(
            "test", "QS/regtest-custom", "--no-build",
            "--repo", str(self.repo),
            "--build-dir", str(self.bdir),
            "--workbasedir", str(self.root / "wdir"),
            env_extra={"FAKE_REGTEST_RC": "7"},
        )
        self.assertEqual(r.returncode, 7)

    def test_local_lock_busy_blocks_concurrent_build(self):
        lock_file = self.bdir.parent / "local.lock"
        fd = os.open(str(lock_file), os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            # status reports busy read-only
            st = self._run_cli(
                "status", "--json", "--repo", str(self.repo), "--build-dir", str(self.bdir)
            )
            self.assertEqual(st.returncode, 0, st.stderr)
            self.assertEqual(json.loads(st.stdout)["build"]["lock_state"], "busy")

            # build fails fast with EXIT_LOCK_BUSY
            b = self._run_cli(
                "build", "--target", "cp2k-bin",
                "--repo", str(self.repo), "--build-dir", str(self.bdir),
            )
            self.assertEqual(b.returncode, cp2k_dev.EXIT_LOCK_BUSY)
            self.assertIn("Build lock is held", b.stderr)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def test_source_mismatch_blocks_build(self):
        other_repo = self.root / "other_worktree"
        other_repo.mkdir()
        mismatch_build = _create_fake_build(
            self.root / "mismatch_build", other_repo, create_binaries=False
        )
        r = self._run_cli(
            "build", "--target", "cp2k-bin",
            "--repo", str(self.repo), "--build-dir", str(mismatch_build),
        )
        self.assertEqual(r.returncode, cp2k_dev.EXIT_FAIL)
        self.assertIn("not", r.stderr)

    def test_source_mismatch_blocks_reuse(self):
        other = self.root / "other_worktree"
        other.mkdir()
        build = _create_fake_build(self.root / "other_build", other, create_binaries=True)
        for command in (["test", "QS/regtest-custom", "--no-build"], ["check"]):
            (self.repo / "tests/QS/regtest-custom/a.inp").write_text("changed")
            result = self._run_cli(*command, "--repo", str(self.repo), "--build-dir", str(build))
            self.assertEqual(result.returncode, cp2k_dev.EXIT_FAIL)
            self.assertIn("configured for", result.stderr)

    def test_docs_only_cli_execution_exits_zero(self):
        (self.repo / "docs" / "guide.md").write_text("# Edited\n", encoding="utf-8")
        r = self._run_cli("check", "--repo", str(self.repo), "--build-dir", str(self.bdir))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Docs-only changes", r.stdout)

    def test_invalid_base_fails(self):
        r = self._run_cli(
            "plan", "--base", "nonexistent-ref-xyz",
            "--repo", str(self.repo), "--build-dir", str(self.bdir),
        )
        self.assertEqual(r.returncode, cp2k_dev.EXIT_FAIL)
        self.assertIn("Invalid --base", r.stderr)



    def test_ctest_failure_propagates(self):
        import shutil
        if not shutil.which("ctest"):
            self.skipTest("ctest not installed")
        r = self._run_cli(
            "test", "tric", "--level", "quick", "--no-build",
            "--repo", str(self.repo),
            "--build-dir", str(self.bdir),
            "--workbasedir", str(self.root / "wdir_ctest"),
            env_extra={"FAKE_CTEST_RC": "1"},
        )
        self.assertNotEqual(r.returncode, 0)

    def test_no_build_fails_when_binary_missing(self):
        (self.bdir / "bin" / "cp2k.psmp").unlink()
        r = self._run_cli(
            "test", "QS/regtest-custom", "--no-build",
            "--repo", str(self.repo),
            "--build-dir", str(self.bdir),
            "--workbasedir", str(self.root / "wdir_missing"),
        )
        self.assertEqual(r.returncode, cp2k_dev.EXIT_FAIL)
        self.assertIn("missing", r.stderr)



    def test_multi_arg_target_and_domain_flags(self):
        parser = cp2k_dev.build_parser()
        ns_b = parser.parse_args(["build", "--target", "test_tric_unit", "test_tric_golden"])
        self.assertEqual(ns_b.targets, ["test_tric_unit", "test_tric_golden"])
        ns_b2 = parser.parse_args(["build", "--target", "a", "--target", "b"])
        self.assertEqual(ns_b2.targets, ["a", "b"])
        ns_p = parser.parse_args(["plan", "--domain", "tric", "vdw"])
        self.assertEqual(ns_p.domains, ["tric", "vdw"])



class TestCacheBehavior(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cp2k_dev_cache_")
        self.root = Path(self._tmp.name)
        self.repo = _create_fake_repo(self.root, init_git=True)
        # Replace fake do_regtest.py with one that logs invocations to a counter file
        self.count_file = self.root / "regtest_runs.log"
        _make_executable(
            self.repo / "tests" / "do_regtest.py",
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "log = os.environ.get('FAKE_RUN_LOG')\n"
            "if log:\n"
            "    with open(log, 'a', encoding='utf-8') as fh:\n"
            "        fh.write(' '.join(sys.argv[1:]) + '\\n')\n"
            "sys.exit(int(os.environ.get('FAKE_REGTEST_RC', '0')))\n",
        )
        subprocess.run(["git", "-C", str(self.repo), "add", "tests/do_regtest.py"], check=True)
        subprocess.run(
            ["git", "-C", str(self.repo), "commit", "-q", "-m", "instrument fake regtest"],
            check=True,
        )
        self.mpiexec = self.root / "bin" / "mpiexec"
        _make_executable(self.mpiexec, "#!/bin/sh\necho 'Open MPI 4.1'\n")
        self.bdir = _create_fake_build(
            self.root / "build" / "cp2k",
            self.repo,
            use_mpi=True,
            use_tric=True,
            tric_tests=True,
            mpiexec_path=self.mpiexec,
            create_binaries=True,
            create_parent_lock=True,
        )
        # Add a fake shared library inside build/src to test shared-lib invalidation
        (self.bdir / "src").mkdir(parents=True, exist_ok=True)
        (self.bdir / "src" / "libcp2k.so.0").write_bytes(b"fake-libcp2k-v1")
        self.cache_dir = self.root / "explicit-cache"
        self.wdir = self.root / "scratch"

    def tearDown(self):
        self._tmp.cleanup()

    def _run_cli(self, *args: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env["FAKE_RUN_LOG"] = str(self.count_file)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, str(CLI_PATH), *args],
            capture_output=True,
            text=True,
            env=env,
        )

    def _run_count(self) -> int:
        if not self.count_file.is_file():
            return 0
        return len(self.count_file.read_text(encoding="utf-8").splitlines())

    def test_default_cache_dir_never_uses_home_or_source_checkout(self):
        fake_home = self.root / "fake_home"
        fake_home.mkdir()
        env = {"HOME": str(fake_home), "XDG_CACHE_HOME": str(fake_home / ".cache")}

        # 1. Out-of-tree build with sibling ../cache -> ../cache/cp2k-dev/test-cache
        sibling_cache = self.root / "cache"
        sibling_cache.mkdir()
        cdir, src = cp2k_dev.discover_cache_dir(self.repo, self.bdir, env=env)
        self.assertEqual(cdir, (sibling_cache / "cp2k-dev" / "test-cache").resolve())
        self.assertIn("../cache", src)
        self.assertFalse(cp2k_dev._is_relative_to(cdir, fake_home))
        self.assertFalse(cp2k_dev._is_relative_to(cdir, self.repo))

        # 2. Out-of-tree build without sibling cache -> build_dir/.cp2k-dev-cache
        sibling_cache.rmdir()
        cdir2, src2 = cp2k_dev.discover_cache_dir(self.repo, self.bdir, env=env)
        self.assertEqual(cdir2, (self.bdir / ".cp2k-dev-cache").resolve())
        self.assertIn("build-dir", src2)
        self.assertFalse(cp2k_dev._is_relative_to(cdir2, fake_home))

        # 3. In-tree build (inside source checkout) -> tmpdir fallback, NEVER source or HOME
        in_tree_build = self.repo / "build"
        in_tree_build.mkdir()
        cdir3, src3 = cp2k_dev.discover_cache_dir(self.repo, in_tree_build, env=env)
        self.assertIn("tmpdir", src3)
        self.assertFalse(cp2k_dev._is_relative_to(cdir3, self.repo))
        self.assertFalse(cp2k_dev._is_relative_to(cdir3, fake_home))

        # 4. Env override CP2K_DEV_CACHE_DIR and explicit --cache-dir
        env_cache = self.root / "env_cache"
        cdir4, src4 = cp2k_dev.discover_cache_dir(
            self.repo, self.bdir, env={**env, "CP2K_DEV_CACHE_DIR": str(env_cache)}
        )
        self.assertEqual(cdir4, env_cache.resolve())
        self.assertEqual(src4, "CP2K_DEV_CACHE_DIR")

    def test_status_and_plan_never_create_cache_or_locks(self):
        nonexistent_cache = self.root / "never_created_cache"
        nonexistent_wdir = self.root / "never_created_scratch"
        lock_file = self.bdir.parent / "local.lock"
        lock_file.unlink()

        r_st = self._run_cli(
            "status", "--json",
            "--repo", str(self.repo),
            "--build-dir", str(self.bdir),
            "--cache-dir", str(nonexistent_cache),
            "--workbasedir", str(nonexistent_wdir),
        )
        self.assertEqual(r_st.returncode, 0, r_st.stderr)
        st_data = json.loads(r_st.stdout)
        self.assertEqual(st_data["cache"]["state"], "none")
        self.assertEqual(st_data["cache"]["entries"], 0)
        self.assertEqual(st_data["resources"]["locks"]["scratch"]["state"], "none")
        self.assertFalse(nonexistent_cache.exists())
        self.assertFalse(nonexistent_wdir.exists())
        self.assertFalse(lock_file.exists())

        r_pl = self._run_cli(
            "plan", "--domain", "QS/regtest-custom", "--no-build", "--json",
            "--repo", str(self.repo),
            "--build-dir", str(self.bdir),
            "--cache-dir", str(nonexistent_cache),
            "--workbasedir", str(nonexistent_wdir),
        )
        self.assertEqual(r_pl.returncode, 0, r_pl.stderr)
        pl_data = json.loads(r_pl.stdout)
        self.assertEqual(pl_data["cache"]["state"], "miss")
        self.assertTrue(pl_data["cache"]["eligible"])
        self.assertFalse(nonexistent_cache.exists())
        self.assertFalse(nonexistent_wdir.exists())
        self.assertFalse(lock_file.exists())

    def test_cache_miss_store_hit_and_flags(self):
        base_args = [
            "test", "QS/regtest-custom", "--no-build",
            "--repo", str(self.repo),
            "--build-dir", str(self.bdir),
            "--cache-dir", str(self.cache_dir),
            "--workbasedir", str(self.wdir),
        ]
        # 1. Miss -> executes and stores cache
        r1 = self._run_cli(*base_args)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertIn("Cache stored:", r1.stdout)
        self.assertEqual(self._run_count(), 1)

        # Read-only plan now sees HIT
        p_hit = self._run_cli(
            "plan", "--domain", "QS/regtest-custom", "--no-build", "--json",
            "--repo", str(self.repo),
            "--build-dir", str(self.bdir),
            "--cache-dir", str(self.cache_dir),
            "--workbasedir", str(self.wdir),
        )
        self.assertEqual(p_hit.returncode, 0, p_hit.stderr)
        self.assertEqual(json.loads(p_hit.stdout)["cache"]["state"], "hit")

        # 2. Second identical run -> CACHED hit, does NOT re-execute do_regtest.py
        r2 = self._run_cli(*base_args)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("CACHED", r2.stdout)
        self.assertIn("key=", r2.stdout)
        self.assertIn("reason=", r2.stdout)
        self.assertEqual(self._run_count(), 1)

        # 3. --no-cache -> bypasses hit and re-executes without writing
        r3 = self._run_cli(*base_args, "--no-cache")
        self.assertEqual(r3.returncode, 0, r3.stderr)
        self.assertNotIn("CACHED", r3.stdout)
        self.assertNotIn("Cache stored:", r3.stdout)
        self.assertEqual(self._run_count(), 2)

        # 4. --refresh-cache -> bypasses hit, re-executes, refreshes entry on success
        r4 = self._run_cli(*base_args, "--refresh-cache")
        self.assertEqual(r4.returncode, 0, r4.stderr)
        self.assertIn("Cache bypassed (--refresh-cache)", r4.stdout)
        self.assertIn("Cache stored:", r4.stdout)
        self.assertEqual(self._run_count(), 3)

    def test_failed_refresh_invalidates_previous_success(self):
        args = [
            "test", "QS/regtest-custom", "--no-build",
            "--repo", str(self.repo), "--build-dir", str(self.bdir),
            "--cache-dir", str(self.cache_dir), "--workbasedir", str(self.wdir),
        ]
        self.assertEqual(self._run_cli(*args).returncode, 0)
        failed = self._run_cli(*args, "--refresh-cache", env_extra={"FAKE_REGTEST_RC": "1"})
        self.assertEqual(failed.returncode, 1)
        retry = self._run_cli(*args)
        self.assertEqual(retry.returncode, 0, retry.stderr)
        self.assertNotIn("CACHED", retry.stdout)
        self.assertEqual(self._run_count(), 3)

    def test_source_edit_during_run_is_not_cached(self):
        _make_executable(
            self.repo / "tests/do_regtest.py",
            "from pathlib import Path\n"
            "Path(__file__).with_name('UNIT_TESTS').write_text('# updated\\n')\n",
        )
        result = self._run_cli(
            "test", "QS/regtest-custom", "--no-build", "--repo", str(self.repo),
            "--build-dir", str(self.bdir), "--cache-dir", str(self.cache_dir),
            "--workbasedir", str(self.wdir),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(list(self.cache_dir.rglob("*.json")))

    def test_regtest_data_directory_includes_ignored_files(self):
        (self.repo / ".git/info/exclude").write_text("data/private/\n")
        data = self.repo / "data/private/basis"
        data.parent.mkdir()
        data.write_text("original")
        build = cp2k_dev.inspect_build(self.repo, str(self.bdir))
        plan = cp2k_dev.build_plan(
            self.repo, build, "check", [], explicit_targets=["QS/regtest-custom"]
        )
        first = cp2k_dev.compute_test_cache_key(self.repo, build, plan)
        data.write_text("replacement")
        self.assertNotEqual(first.key, cp2k_dev.compute_test_cache_key(self.repo, build, plan).key)

    def test_failures_and_all_skipped_never_write_cache(self):
        fail_cache = self.root / "fail_cache"
        # Non-zero regtest exit (covers runtime failure & timeout)
        r_fail = self._run_cli(
            "test", "QS/regtest-custom", "--no-build",
            "--repo", str(self.repo),
            "--build-dir", str(self.bdir),
            "--cache-dir", str(fail_cache),
            "--workbasedir", str(self.wdir),
            env_extra={"FAKE_REGTEST_RC": "1"},
        )
        self.assertEqual(r_fail.returncode, 1)
        self.assertFalse(fail_cache.exists())

        # All skipped never writes cache
        no_tric = _create_fake_build(
            self.root / "build_no_tric",
            self.repo,
            use_mpi=False,
            use_tric=False,
            tric_tests=False,
            flags="omp fftw3 libxc",
        )
        r_skip = self._run_cli(
            "test", "tric", "--no-build",
            "--repo", str(self.repo),
            "--build-dir", str(no_tric),
            "--cache-dir", str(fail_cache),
        )
        self.assertEqual(r_skip.returncode, cp2k_dev.EXIT_ALL_SKIPPED)
        self.assertFalse(fail_cache.exists())

        # CTest failure never writes cache
        import shutil
        if shutil.which("ctest"):
            r_ct_fail = self._run_cli(
                "test", "tric", "--level", "quick", "--no-build",
                "--repo", str(self.repo),
                "--build-dir", str(self.bdir),
                "--cache-dir", str(fail_cache),
                "--workbasedir", str(self.wdir),
                env_extra={"FAKE_CTEST_RC": "1"},
            )
            self.assertNotEqual(r_ct_fail.returncode, 0)
            self.assertFalse(fail_cache.exists())

    def test_cache_key_invalidates_on_source_binary_lib_inputs_and_options(self):
        build = cp2k_dev.inspect_build(self.repo, str(self.bdir))

        def get_key(**kwargs) -> str:
            env = kwargs.pop("env", {})
            plan = cp2k_dev.build_plan(
                self.repo,
                build,
                level=kwargs.pop("level", "check"),
                changed_files=[],
                explicit_targets=["QS/regtest-custom"],
                mpiranks=kwargs.pop("mpiranks", 2),
                ompthreads=kwargs.pop("ompthreads", 1),
                maxtasks=kwargs.pop("maxtasks", 4),
                num_gpus=kwargs.pop("num_gpus", None),
                force_smoketest=kwargs.pop("smoketest", False),
                keepalive=kwargs.pop("keepalive", False),
                no_build=True,
                workbasedir=self.wdir,
            )
            kr = cp2k_dev.compute_test_cache_key(self.repo, build, plan, env=env)
            self.assertTrue(kr.eligible, kr.reason)
            assert kr.key is not None
            return kr.key

        k0 = get_key()

        # Option changes invalidate
        self.assertNotEqual(k0, get_key(level="verify"))
        self.assertNotEqual(k0, get_key(mpiranks=1))
        self.assertNotEqual(k0, get_key(ompthreads=2))
        self.assertNotEqual(k0, get_key(maxtasks=8))
        self.assertNotEqual(k0, get_key(num_gpus=1))
        self.assertNotEqual(k0, get_key(smoketest=True))
        self.assertNotEqual(k0, get_key(env={"CUDA_VISIBLE_DEVICES": "0"}))
        self.assertNotEqual(k0, get_key(env={"LD_LIBRARY_PATH": "/opt/alt"}))
        self.assertNotEqual(k0, get_key(env={"OMP_DYNAMIC": "TRUE"}))

        # Untracked file invalidates
        untracked = self.repo / "untracked_note.txt"
        untracked.write_text("hello\n", encoding="utf-8")
        k_untracked = get_key()
        self.assertNotEqual(k0, k_untracked)
        untracked.unlink()
        self.assertEqual(k0, get_key())

        hidden = self.repo / ".local-input"
        hidden.write_text("one")
        first = get_key()
        hidden.write_text("two")
        self.assertNotEqual(first, get_key())
        hidden.unlink()

        # Unstaged test input edit invalidates
        inp = self.repo / "tests" / "QS" / "regtest-custom" / "a.inp"
        orig_inp = inp.read_text(encoding="utf-8")
        inp.write_text("&GLOBAL\n  PRINT_LEVEL MEDIUM\n", encoding="utf-8")
        k_unstaged = get_key()
        self.assertNotEqual(k0, k_unstaged)

        # Staging changes index diff -> invalidates vs unstaged
        subprocess.run(["git", "-C", str(self.repo), "add", "tests/QS/regtest-custom/a.inp"], check=True)
        k_staged = get_key()
        self.assertNotEqual(k0, k_staged)
        self.assertNotEqual(k_unstaged, k_staged)

        # Committing changes git HEAD -> invalidates
        subprocess.run(["git", "-C", str(self.repo), "commit", "-q", "-m", "edit inp"], check=True)
        k_head = get_key()
        self.assertNotEqual(k0, k_head)
        self.assertNotEqual(k_staged, k_head)

        # Shared library modification invalidates
        lib = self.bdir / "src" / "libcp2k.so.0"
        lib.write_bytes(b"fake-libcp2k-v2-rebuilt")
        k_lib = get_key()
        self.assertNotEqual(k_head, k_lib)

        # Binary modification invalidates
        exe = self.bdir / "bin" / "cp2k.psmp"
        exe.write_text(exe.read_text(encoding="utf-8") + "# rebuilt\n", encoding="utf-8")
        k_bin = get_key()
        self.assertNotEqual(k_lib, k_bin)

        # TEST_FILES.toml edit invalidates
        toml_f = self.repo / "tests" / "QS" / "regtest-custom" / "TEST_FILES.toml"
        toml_f.write_text('"a.inp" = [{matcher="M001", tol=1e-6, ref=0.0}]\n', encoding="utf-8")
        k_toml = get_key()
        self.assertNotEqual(k_bin, k_toml)

        # TEST_DIRS and UNIT_TESTS edits invalidate
        tdirs = self.repo / "tests" / "TEST_DIRS"
        tdirs.write_text(tdirs.read_text(encoding="utf-8") + "# comment\n", encoding="utf-8")
        k_tdirs = get_key()
        self.assertNotEqual(k_toml, k_tdirs)

        utests = self.repo / "tests" / "UNIT_TESTS"
        utests.write_text(utests.read_text(encoding="utf-8") + "# comment\n", encoding="utf-8")
        k_utests = get_key()
        self.assertNotEqual(k_tdirs, k_utests)

        # MPI launcher change invalidates
        alt_mpi = self.root / "bin" / "mpiexec_alt"
        _make_executable(alt_mpi, "#!/bin/sh\necho 'MPICH 4.0'\n")
        build_alt_mpi = cp2k_dev.inspect_build(self.repo, str(self.bdir), explicit_mpiexec=str(alt_mpi))
        plan_alt_mpi = cp2k_dev.build_plan(
            self.repo,
            build_alt_mpi,
            level="check",
            changed_files=[],
            explicit_targets=["QS/regtest-custom"],
            mpiranks=2,
            ompthreads=1,
            maxtasks=4,
            no_build=True,
            workbasedir=self.wdir,
        )
        kr_alt = cp2k_dev.compute_test_cache_key(self.repo, build_alt_mpi, plan_alt_mpi, env={})
        self.assertTrue(kr_alt.eligible)
        self.assertNotEqual(k_utests, kr_alt.key)

    def test_benchmark_targets_never_cached(self):
        # Register a synthetic benchmark batch
        tdirs = self.repo / "tests" / "TEST_DIRS"
        tdirs.write_text(tdirs.read_text(encoding="utf-8") + "QS/benchmark-h2o\n", encoding="utf-8")
        (self.repo / "tests" / "QS" / "benchmark-h2o").mkdir(parents=True, exist_ok=True)
        build = cp2k_dev.inspect_build(self.repo, str(self.bdir))
        plan = cp2k_dev.build_plan(
            self.repo, build, "check", [], explicit_targets=["QS/benchmark-h2o"], no_build=True
        )
        kr = cp2k_dev.compute_test_cache_key(self.repo, build, plan)
        self.assertFalse(kr.eligible)
        self.assertIn("benchmark", kr.reason.lower())

    def test_atomic_cache_writes_and_corrupt_entry_recovery(self):
        build = cp2k_dev.inspect_build(self.repo, str(self.bdir))
        plan = cp2k_dev.build_plan(
            self.repo, build, "check", [], explicit_targets=["QS/regtest-custom"], no_build=True
        )
        lookup = cp2k_dev.lookup_test_cache_readonly(
            self.repo, build, plan, self.cache_dir, "--cache-dir"
        )
        self.assertEqual(lookup.state, "miss")

        # Concurrent writers to the same key must never leave partial JSON or .tmp files
        errors: list[Exception] = []

        def writer(idx: int) -> None:
            try:
                for j in range(10):
                    cp2k_dev.store_test_cache_atomic(
                        self.cache_dir, lookup, plan, build, duration_sec=0.1 * (idx + j)
                    )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

        assert lookup.key is not None
        ep = cp2k_dev.cache_entry_path(self.cache_dir, lookup.key)
        self.assertTrue(ep.is_file())
        tmp_leftovers = list(ep.parent.glob(".tmp-*"))
        self.assertEqual(tmp_leftovers, [])
        parsed = json.loads(ep.read_text(encoding="utf-8"))
        self.assertEqual(parsed["status"], "passed")
        self.assertEqual(parsed["key"], lookup.key)

        # Corrupt entry is safely treated as a miss (never crashes or false-hits)
        ep.write_text("{corrupt json", encoding="utf-8")
        lookup_corrupt = cp2k_dev.lookup_test_cache_readonly(
            self.repo, build, plan, self.cache_dir, "--cache-dir"
        )
        self.assertEqual(lookup_corrupt.state, "miss")


class TestKeepaliveGating(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cp2k_dev_ka_")
        self.root = Path(self._tmp.name)
        self.repo = _create_fake_repo(self.root, init_git=False)
        # Add an incompatible keepalive dir with >= 2 inputs
        incompat_dir = self.repo / "tests" / "QS" / "regtest-gpw-1"
        incompat_dir.mkdir(parents=True)
        (incompat_dir / "TEST_FILES.toml").write_text(
            '"a.inp" = []\n"b.inp" = []\n', encoding="utf-8"
        )
        tdirs = self.repo / "tests" / "TEST_DIRS"
        tdirs.write_text(tdirs.read_text(encoding="utf-8") + "QS/regtest-gpw-1\n", encoding="utf-8")
        self.bdir = _create_fake_build(self.root / "build" / "cp2k", self.repo)
        self.build = cp2k_dev.inspect_build(self.repo, str(self.bdir))

    def tearDown(self):
        self._tmp.cleanup()

    def test_keepalive_default_off_and_explicit_flags(self):
        parser = cp2k_dev.build_parser()
        ns_def = parser.parse_args(["test", "tric"])
        self.assertFalse(ns_def.keepalive)
        ns_on = parser.parse_args(["test", "tric", "--keepalive"])
        self.assertTrue(ns_on.keepalive)
        ns_off = parser.parse_args(["test", "tric", "--keepalive", "--no-keepalive"])
        self.assertFalse(ns_off.keepalive)

    def test_keepalive_only_enabled_for_compatible_multi_input_suites(self):
        # 1. Multi-input compatible suite (QS/regtest-tric has 2 inputs in fake repo)
        p_ok = cp2k_dev.build_plan(
            self.repo, self.build, "check", [], explicit_targets=["QS/regtest-tric"], keepalive=True
        )
        self.assertTrue(p_ok.keepalive_effective)
        self.assertIn("--keepalive", p_ok.commands[-1])

        # 2. Smoketest suppresses keepalive (only 1 input runs per dir)
        p_smoke = cp2k_dev.build_plan(
            self.repo,
            self.build,
            "quick",
            [],
            explicit_targets=["tric"],
            force_smoketest=True,
            keepalive=True,
        )
        self.assertFalse(p_smoke.keepalive_effective)
        self.assertNotIn("--keepalive", p_smoke.commands[-1])

        # 3. Single-input dir suppresses keepalive
        p_single = cp2k_dev.build_plan(
            self.repo, self.build, "check", [], explicit_targets=["QS/regtest-custom"], keepalive=True
        )
        self.assertFalse(p_single.keepalive_effective)
        self.assertNotIn("--keepalive", p_single.commands[-1])

        # 4. UNIT-only suppresses keepalive
        p_unit = cp2k_dev.build_plan(
            self.repo, self.build, "check", [], explicit_targets=["UNIT/tric_unittest"], keepalive=True
        )
        self.assertFalse(p_unit.keepalive_effective)
        self.assertNotIn("--keepalive", p_unit.commands[-1])

        # 5. Incompatible dir (QS/regtest-gpw-1) suppresses keepalive
        p_incompat = cp2k_dev.build_plan(
            self.repo, self.build, "check", [], explicit_targets=["QS/regtest-gpw-1"], keepalive=True
        )
        self.assertFalse(p_incompat.keepalive_effective)
        self.assertNotIn("--keepalive", p_incompat.commands[-1])


class TestResourceCoordination(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cp2k_dev_res_")
        self.root = Path(self._tmp.name)
        self.repo = _create_fake_repo(self.root, init_git=True)
        self.mpiexec = self.root / "bin" / "mpiexec"
        _make_executable(self.mpiexec, "#!/bin/sh\necho 'Open MPI 4.1'\n")
        self.bdir = _create_fake_build(
            self.root / "build" / "cp2k",
            self.repo,
            mpiexec_path=self.mpiexec,
            create_parent_lock=True,
        )
        self.wdir = self.root / "scratch"
        self.cache_dir = self.root / "cache"

    def tearDown(self):
        self._tmp.cleanup()

    def _run_cli(self, *args: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, str(CLI_PATH), *args],
            capture_output=True,
            text=True,
            env=env,
        )

    def test_scratch_lock_busy_failfast_and_wait_resource(self):
        self.wdir.mkdir(parents=True, exist_ok=True)
        scratch_lock = cp2k_dev.resolve_scratch_lock_path(self.wdir)
        fd = os.open(str(scratch_lock), os.O_CREAT | os.O_RDWR, 0o664)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(fd, json.dumps({"pid": 999999, "role": "scratch"}).encode("utf-8"))

            # status sees scratch lock busy read-only
            st = self._run_cli(
                "status", "--json",
                "--repo", str(self.repo),
                "--build-dir", str(self.bdir),
                "--workbasedir", str(self.wdir),
                "--cache-dir", str(self.cache_dir),
            )
            self.assertEqual(st.returncode, 0, st.stderr)
            st_json = json.loads(st.stdout)
            self.assertEqual(st_json["resources"]["locks"]["scratch"]["state"], "busy")
            self.assertEqual(st_json["resources"]["locks"]["scratch"]["holder"]["pid"], 999999)

            # Without --wait-resource, test fails fast with EXIT_LOCK_BUSY
            r_busy = self._run_cli(
                "test", "QS/regtest-custom", "--no-build", "--no-cache",
                "--repo", str(self.repo),
                "--build-dir", str(self.bdir),
                "--workbasedir", str(self.wdir),
            )
            self.assertEqual(r_busy.returncode, cp2k_dev.EXIT_LOCK_BUSY)
            self.assertIn("scratch", r_busy.stderr.lower())

            # With --wait-resource, test waits until lock is released and then succeeds
            def release_soon() -> None:
                time.sleep(0.25)
                fcntl.flock(fd, fcntl.LOCK_UN)

            t = threading.Thread(target=release_soon)
            t.start()
            r_wait = self._run_cli(
                "test", "QS/regtest-custom", "--no-build", "--no-cache", "--wait-resource",
                "--repo", str(self.repo),
                "--build-dir", str(self.bdir),
                "--workbasedir", str(self.wdir),
            )
            t.join()
            self.assertEqual(r_wait.returncode, 0, r_wait.stderr)
            self.assertIn("Waiting for scratch lock", r_wait.stdout)
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)

    def test_build_lock_blocks_test_on_same_build_but_allows_parallel_tests(self):
        lock_file = self.bdir.parent / "local.lock"
        fd = os.open(str(lock_file), os.O_RDWR)
        try:
            # 1. Exclusive build lock blocks tests on the same build (fail-fast)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            r_blocked = self._run_cli(
                "test", "QS/regtest-custom", "--no-build", "--no-cache",
                "--repo", str(self.repo),
                "--build-dir", str(self.bdir),
                "--workbasedir", str(self.wdir),
            )
            self.assertEqual(r_blocked.returncode, cp2k_dev.EXIT_LOCK_BUSY)

            # 1b. --wait-resource waits until build lock releases and succeeds
            def release_build() -> None:
                time.sleep(0.25)
                fcntl.flock(fd, fcntl.LOCK_UN)

            t = threading.Thread(target=release_build)
            t.start()
            r_waited = self._run_cli(
                "test", "QS/regtest-custom", "--no-build", "--no-cache", "--wait-resource",
                "--repo", str(self.repo),
                "--build-dir", str(self.bdir),
                "--workbasedir", str(self.wdir),
            )
            t.join()
            self.assertEqual(r_waited.returncode, 0, r_waited.stderr)
            self.assertIn("Waiting for build-shared lock", r_waited.stdout)

            # 2. Shared lock (simulating another test on same build) allows another test
            #    using a separate workbasedir to run in parallel without blocking!
            fcntl.flock(fd, fcntl.LOCK_SH)
            r_parallel = self._run_cli(
                "test", "QS/regtest-custom", "--no-build", "--no-cache",
                "--repo", str(self.repo),
                "--build-dir", str(self.bdir),
                "--workbasedir", str(self.root / "scratch_other"),
            )
            self.assertEqual(r_parallel.returncode, 0, r_parallel.stderr)

            # 3. Shared test lock blocks concurrent build (prevents clobbering binaries)
            r_build_blocked = self._run_cli(
                "build", "--target", "cp2k-bin",
                "--repo", str(self.repo),
                "--build-dir", str(self.bdir),
            )
            self.assertEqual(r_build_blocked.returncode, cp2k_dev.EXIT_LOCK_BUSY)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def test_distinct_worktrees_have_independent_default_scratch_and_locks(self):
        root_b = self.root / "worktree_b"
        repo_b = _create_fake_repo(root_b, init_git=True)
        bdir_b = _create_fake_build(
            root_b / "build" / "cp2k",
            repo_b,
            mpiexec_path=self.mpiexec,
            create_parent_lock=True,
        )
        wdir_a = cp2k_dev.default_workbasedir(self.bdir)
        wdir_b = cp2k_dev.default_workbasedir(bdir_b)
        self.assertNotEqual(wdir_a, wdir_b)

        # Holding build & scratch locks on worktree A must NOT block worktree B
        wdir_a.mkdir(parents=True, exist_ok=True)
        fd_a = os.open(str(cp2k_dev.resolve_scratch_lock_path(wdir_a)), os.O_CREAT | os.O_RDWR, 0o664)
        fd_b_lock = os.open(str(self.bdir.parent / "local.lock"), os.O_RDWR)
        try:
            fcntl.flock(fd_a, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd_b_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            r_b = self._run_cli(
                "test", "QS/regtest-custom", "--no-build", "--no-cache",
                "--repo", str(repo_b),
                "--build-dir", str(bdir_b),
            )
            self.assertEqual(r_b.returncode, 0, r_b.stderr)
        finally:
            fcntl.flock(fd_a, fcntl.LOCK_UN)
            fcntl.flock(fd_b_lock, fcntl.LOCK_UN)
            os.close(fd_a)
            os.close(fd_b_lock)

    def test_resource_budget_respects_env_and_user_options(self):
        self.assertEqual(cp2k_dev.default_jobs({"CMAKE_BUILD_PARALLEL_LEVEL": "7"}), 7)
        st = self._run_cli(
            "status", "--json",
            "--repo", str(self.repo),
            "--build-dir", str(self.bdir),
            "--maxtasks", "6",
            "--ranks", "2",
            "--threads", "2",
            env_extra={"CMAKE_BUILD_PARALLEL_LEVEL": "5"},
        )
        self.assertEqual(st.returncode, 0, st.stderr)
        res = json.loads(st.stdout)["resources"]
        self.assertEqual(res["jobs"], 5)
        self.assertEqual(res["maxtasks"], 6)
        self.assertEqual(res["mpiranks"], 2)
        self.assertEqual(res["ompthreads"], 2)


class TestDecoupledWorkspaceAndCacheV2(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="cp2k_dev_decoupled_")
        self.root = Path(self._tmp.name)
        self.shared_dir = self.root / "shared"
        (self.shared_dir / "benchmarks" / "inputs").mkdir(parents=True)
        (self.shared_dir / "baselines").mkdir(parents=True)
        (self.shared_dir / "datasets").mkdir(parents=True)

        self.variant_dir = self.root / "source" / "var-cpu"
        self.repo = _create_fake_repo(self.variant_dir, init_git=True)
        # Ensure branch is named 'main' for auto-base tests
        subprocess.run(["git", "-C", str(self.repo), "branch", "-M", "main"], check=True)
        # Exclude /tmp/ and create worktree-local tmp/
        (self.repo / ".git" / "info" / "exclude").write_text("/tmp/\n", encoding="utf-8")
        (self.repo / "tmp").mkdir()

        self.mpiexec = self.root / "bin" / "mpiexec"
        # Fake mpiexec that strips -n <N> and --bind-to none and executes the remaining command
        _make_executable(
            self.mpiexec,
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "if '--version' in sys.argv:\n"
            "    print('Open MPI 4.1.8')\n"
            "    sys.exit(0)\n"
            "args = sys.argv[1:]\n"
            "i = 0\n"
            "ranks = '1'\n"
            "while i < len(args):\n"
            "    if args[i] in ('-n', '-np') and i + 1 < len(args):\n"
            "        ranks = args[i + 1]\n"
            "        i += 2\n"
            "    elif args[i] == '--bind-to' and i + 1 < len(args):\n"
            "        i += 2\n"
            "    else:\n"
            "        break\n"
            "env = os.environ.copy()\n"
            "env['FAKE_MPI_RANKS'] = ranks\n"
            "os.execvpe(args[i], args[i:], env)\n",
        )
        self.bdir = _create_fake_build(
            self.variant_dir / "build" / "cp2k",
            self.repo,
            use_mpi=True,
            use_tric=True,
            tric_tests=True,
            mpiexec_path=self.mpiexec,
            create_binaries=True,
            create_parent_lock=True,
        )
        self.cache_dir = self.variant_dir / "cache" / "cp2k-dev" / "test-cache"

    def tearDown(self):
        self._tmp.cleanup()

    def _run_cli(
        self, *args: str, cwd: Path | None = None, env_extra: dict | None = None
    ) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.pop("CP2K_DEV_REPO", None)
        env.pop("CP2K_DEV_SHARED_DIR", None)
        env.pop("CP2K_DEV_BUILD_DIR", None)
        env.pop("CP2K_DEV_CONFIG", None)
        env.pop("CP2K_DEV_LOCAL_CONFIG", None)
        env.pop("CMAKE_BUILD_PARALLEL_LEVEL", None)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            [sys.executable, str(CLI_PATH), *args],
            cwd=str(cwd or self.repo),
            capture_output=True,
            text=True,
            env=env,
        )

    def test_cache_key_distinguishes_cp2k_runtime_env_vars(self):
        count_file = self.root / "regtest_runs.log"
        _make_executable(
            self.repo / "tests" / "do_regtest.py",
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "with open(os.environ['FAKE_RUN_LOG'], 'a', encoding='utf-8') as fh:\n"
            "    fh.write(os.environ.get('CP2K_VDW_BATCH', '<unset>') + '\\n')\n"
            "sys.exit(0)\n",
        )
        subprocess.run(["git", "-C", str(self.repo), "add", "tests/do_regtest.py"], check=True)
        subprocess.run(
            ["git", "-C", str(self.repo), "commit", "-q", "-m", "instrument regtest"],
            check=True,
        )

        build = cp2k_dev.inspect_build(self.repo, str(self.bdir))
        plan = cp2k_dev.build_plan(
            self.repo, build, "check", [], explicit_targets=["QS/regtest-custom"], no_build=True
        )
        k_unset = cp2k_dev.compute_test_cache_key(self.repo, build, plan, env={}).key
        k_zero = cp2k_dev.compute_test_cache_key(
            self.repo, build, plan, env={"CP2K_VDW_BATCH": "0"}
        ).key
        k_one = cp2k_dev.compute_test_cache_key(
            self.repo, build, plan, env={"CP2K_VDW_BATCH": "1"}
        ).key
        k_fm = cp2k_dev.compute_test_cache_key(
            self.repo, build, plan, env={"CP2K_FM_BLAS_THREADS": "1"}
        ).key
        k_dev_ignored = cp2k_dev.compute_test_cache_key(
            self.repo, build, plan, env={"CP2K_DEV_CACHE_DIR": "/tmp/other"}
        ).key

        self.assertNotEqual(k_unset, k_zero)
        self.assertNotEqual(k_unset, k_one)
        self.assertNotEqual(k_zero, k_one)
        self.assertNotEqual(k_unset, k_fm)
        self.assertEqual(k_unset, k_dev_ignored)

        # End-to-end CLI verification: CP2K_VDW_BATCH=0 cache must NEVER hit for CP2K_VDW_BATCH=1
        base_args = [
            "test", "QS/regtest-custom", "--no-build",
            "--cache-dir", str(self.cache_dir),
        ]
        r0 = self._run_cli(
            *base_args, env_extra={"FAKE_RUN_LOG": str(count_file), "CP2K_VDW_BATCH": "0"}
        )
        self.assertEqual(r0.returncode, 0, r0.stderr)
        self.assertIn("Cache stored:", r0.stdout)

        r0_hit = self._run_cli(
            *base_args, env_extra={"FAKE_RUN_LOG": str(count_file), "CP2K_VDW_BATCH": "0"}
        )
        self.assertEqual(r0_hit.returncode, 0, r0_hit.stderr)
        self.assertIn("CACHED", r0_hit.stdout)

        r1 = self._run_cli(
            *base_args, env_extra={"FAKE_RUN_LOG": str(count_file), "CP2K_VDW_BATCH": "1"}
        )
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertNotIn("CACHED", r1.stdout)
        self.assertIn("Cache stored:", r1.stdout)
        self.assertEqual(count_file.read_text(encoding="utf-8").splitlines(), ["0", "1"])

    def test_cwd_worktree_resolution_variant_shorthand_and_local_config(self):
        # Write worktree-local resource budget
        (self.variant_dir / "cp2k-dev.local.toml").write_text(
            "[resources]\n"
            "build_jobs = 6\n"
            "test_ranks = 2\n"
            "test_threads = 2\n"
            "test_maxtasks = 4\n"
            "\n"
            "[benchmark]\n"
            'default_level = "quick"\n'
            "threads = [1, 2]\n",
            encoding="utf-8",
        )

        # 1. CWD deep inside worktree resolves worktree, shared/, worktree tmp/, and local config
        r_sub = self._run_cli("status", "--json", cwd=self.repo / "src" / "motion")
        self.assertEqual(r_sub.returncode, 0, r_sub.stderr)
        st = json.loads(r_sub.stdout)
        self.assertEqual(Path(st["repo"]), self.repo.resolve())
        self.assertEqual(st["worktree"], "var-cpu")
        self.assertEqual(Path(st["shared"]["path"]), self.shared_dir.resolve())
        self.assertEqual(Path(st["resources"]["worktree_tmp"]), (self.repo / "tmp").resolve())
        self.assertEqual(st["resources"]["jobs"], 6)
        self.assertEqual(st["resources"]["jobs_source"], "local")
        self.assertEqual(st["resources"]["ompthreads"], 2)
        self.assertEqual(st["resources"]["maxtasks"], 4)

        # 2. CWD in variant parent directory (source/var-cpu/) resolves ./worktree
        r_parent = self._run_cli("status", "--json", cwd=self.variant_dir)
        self.assertEqual(r_parent.returncode, 0, r_parent.stderr)
        self.assertEqual(Path(json.loads(r_parent.stdout)["repo"]), self.repo.resolve())

        # 3. Variant shorthand (-w var-cpu) works from workspace root
        r_short = self._run_cli(
            "-w", "var-cpu", "--shared-dir", str(self.shared_dir), "status", "--json", cwd=self.root
        )
        self.assertEqual(r_short.returncode, 0, r_short.stderr)
        self.assertEqual(Path(json.loads(r_short.stdout)["repo"]), self.repo.resolve())

        # 4. CLI flags override local config; --no-local-config ignores it
        r_cli = self._run_cli("status", "--json", "-j", "3", "--threads", "1", "--maxtasks", "2")
        st_cli = json.loads(r_cli.stdout)["resources"]
        self.assertEqual(st_cli["jobs"], 3)
        self.assertEqual(st_cli["ompthreads"], 1)
        self.assertEqual(st_cli["maxtasks"], 2)

        r_noloc = self._run_cli("status", "--json", "--no-local-config")
        st_noloc = json.loads(r_noloc.stdout)
        self.assertFalse(st_noloc["config"]["local"]["loaded"])
        self.assertLessEqual(st_noloc["resources"]["jobs"], cp2k_dev.DEFAULT_MAX_AUTO_BUILD_JOBS)

    def test_auto_base_on_clean_topic_branch_and_new_domain_routing(self):
        # Create topic branch with XC C++ file + docs committed
        subprocess.run(["git", "-C", str(self.repo), "checkout", "-q", "-b", "feat/xc"], check=True)
        xc_dir = self.repo / "src" / "xc"
        xc_dir.mkdir(parents=True, exist_ok=True)
        (xc_dir / "xc_gga_ops.cpp").write_text("int xc_ok(void){return 1;}\n", encoding="utf-8")
        docs_dir = self.repo / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "README.md").write_text("# Docs\n", encoding="utf-8")
        subprocess.run(["git", "-C", str(self.repo), "add", "src/xc", "docs"], check=True)
        subprocess.run(["git", "-C", str(self.repo), "commit", "-q", "-m", "add xc C++ kernels"], check=True)

        # Default auto_base_mode="off" returns EXIT_NO_CHANGES on a clean topic branch
        r_clean_default = self._run_cli("check")
        self.assertEqual(r_clean_default.returncode, cp2k_dev.EXIT_NO_CHANGES)

        # Explicit --base main routes committed branch changes to 'xc' (NOT 'core'!)
        r_plan = self._run_cli("plan", "--base", "main", "--level", "check", "--json")
        self.assertEqual(r_plan.returncode, 0, r_plan.stderr)
        pl = json.loads(r_plan.stdout)
        self.assertEqual(pl["domains"], ["xc"])
        self.assertIn("QS/regtest-gpw-2-1", pl["regtest_batches_runnable"])
        self.assertNotIn("QS/regtest-tric", pl["regtest_batches_runnable"])

        # Explicit opt-in auto_base_mode="clean-only" still resolves 'main' when configured
        ch_auto = cp2k_dev.collect_git_changes(
            self.repo, base=None, auto_base_mode="clean-only", config=cp2k_dev.load_dev_config(self.repo)
        )
        self.assertEqual(ch_auto.base, "main")
        self.assertTrue(ch_auto.base_source.startswith("auto"))

        # --no-auto-base returns EXIT_NO_CHANGES on clean topic branch
        r_noauto = self._run_cli("check", "--no-auto-base")
        self.assertEqual(r_noauto.returncode, cp2k_dev.EXIT_NO_CHANGES)

        # Verify docs-only for markdown under docs/ and non-core routing for grid/fft/xc/fm
        build = cp2k_dev.inspect_build(self.repo, str(self.bdir))
        p_doc = cp2k_dev.build_plan(
            self.repo, build, "check", ["docs/README.md", "tmp/debug.log"]
        )
        self.assertEqual(p_doc.mode, "docs-only")

        p_grid = cp2k_dev.build_plan(self.repo, build, "quick", ["src/grid/cpu/grid_cpu_collocate.c"])
        self.assertEqual(p_grid.domains, ["grid"])
        p_fft = cp2k_dev.build_plan(self.repo, build, "quick", ["src/pw/fft/fftw3_lib.F"])
        self.assertEqual(p_fft.domains, ["fft"])
        p_pw_cpp = cp2k_dev.build_plan(self.repo, build, "quick", ["src/pw/pw_fft_exec.cpp"])
        self.assertEqual(p_pw_cpp.domains, ["fft"])
        p_ot_cpp = cp2k_dev.build_plan(self.repo, build, "quick", ["src/ot/ot_minimizer.cpp"])
        self.assertEqual(p_ot_cpp.domains, ["scf"])
        p_xc = cp2k_dev.build_plan(self.repo, build, "quick", ["src/xc/xc_libxc.F"])
        self.assertEqual(p_xc.domains, ["xc"])
        p_fm = cp2k_dev.build_plan(self.repo, build, "quick", ["src/fm/cp_blas_threads.c"])
        self.assertEqual(p_fm.domains, ["fm"])

    def test_run_bench_baseline_compare_and_profile(self):
        # Replace fake cp2k.psmp with an instrumented mock emitting real CP2K ENERGY| + T I M I N G output
        _make_executable(
            self.bdir / "bin" / "cp2k.psmp",
            "#!/usr/bin/env python3\n"
            "import os, pathlib, sys\n"
            "if '--version' in sys.argv:\n"
            "    print(' CP2K version 0.0')\n"
            "    print(' cp2kflags: omp fftw3 libxc parallel scalapack tric')\n"
            "    sys.exit(0)\n"
            "inp = None\n"
            "out = None\n"
            "for i, tok in enumerate(sys.argv[1:]):\n"
            "    if tok == '-i' and i + 2 <= len(sys.argv) - 1:\n"
            "        inp = sys.argv[i + 2]\n"
            "    elif tok == '-o' and i + 2 <= len(sys.argv) - 1:\n"
            "        out = sys.argv[i + 2]\n"
            "txt = pathlib.Path(inp).read_text(encoding='utf-8') if inp else ''\n"
            "if 'REQUIRE_SIBLING' in txt and not pathlib.Path('helper.inc').exists():\n"
            "    sys.stderr.write('missing staged sibling helper.inc\\n')\n"
            "    sys.exit(9)\n"
            "mode = os.environ.get('CP2K_VDW_BATCH', '2')\n"
            "vdw_t = 0.500 if mode == '1' else 1.000\n"
            "tot_t = 2.000 if mode == '1' else 3.000\n"
            "energy = -17.123456789012345 if mode != 'bad' else -17.000000000000000\n"
            "report = (\n"
            "    f'DATA_DIR={os.environ.get(\"CP2K_DATA_DIR\")}\\n'\n"
            "    f'SHARED_DIR={os.environ.get(\"CP2K_SHARED_DIR\")}\\n'\n"
            "    f'OMP={os.environ.get(\"OMP_NUM_THREADS\")}\\n'\n"
            "    f'RANKS={os.environ.get(\"FAKE_MPI_RANKS\")}\\n'\n"
            "    f'MODE={mode}\\n'\n"
            "    f'INPUT_BODY={txt.strip()}\\n'\n"
            "    f' ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]  {energy:.15f}\\n'\n"
            "    f' Dispersion energy:  -0.012345678901234\\n'\n"
            "    ' -------------------------------------------------------------------------------\\n'\n"
            "    ' -                                 T I M I N G                                 -\\n'\n"
            "    ' -------------------------------------------------------------------------------\\n'\n"
            "    ' SUBROUTINE                       CALLS  ASD         SELF TIME        TOTAL TIME\\n'\n"
            "    '                                MAXIMUM       AVERAGE  MAXIMUM  AVERAGE  MAXIMUM\\n'\n"
            "    f' CP2K                                 1  1.0    0.050    0.060    {tot_t:.3f}    {tot_t:.3f}\\n'\n"
            "    f' vdW_energy_half                      4  4.0    {vdw_t:.3f}    {vdw_t:.3f}    {vdw_t:.3f}    {vdw_t:.3f}\\n'\n"
            "    ' -------------------------------------------------------------------------------\\n'\n"
            ")\n"
            "if out:\n"
            "    pathlib.Path(out).write_text(report, encoding='utf-8')\n"
            "else:\n"
            "    sys.stdout.write(report)\n"
            "sys.exit(0)\n",
        )

        # Create shared benchmark input + sibling helper + benchmark profile TOML
        bench_inputs = self.shared_dir / "benchmarks" / "inputs"
        (bench_inputs / "helper.inc").write_text("! helper\n", encoding="utf-8")
        (bench_inputs / "sample.inp").write_text(
            "REQUIRE_SIBLING\nWISDOM=__WISDOM_PATH__\nDATA=__DATASETS_DIR__\n",
            encoding="utf-8",
        )
        (self.shared_dir / "benchmarks" / "vdw.toml").write_text(
            "[vdw]\n"
            'description = "Mock vdW benchmark"\n'
            'metrics = ["CP2K", "vdW_energy_half"]\n'
            'requires_flags = ["libxc", "fftw3"]\n'
            "\n"
            "[vdw.quick]\n"
            'input = "inputs/sample.inp"\n'
            "ranks = 2\n"
            "threads = 1\n"
            "repeats = 1\n"
            "wisdom = true\n"
            "\n"
            "[vdw.production]\n"
            'input = "inputs/sample.inp"\n'
            "ranks = 4\n"
            "threads = [1, 2]\n"
            "repeats = 2\n"
            "warmup = 1\n"
            "wisdom = true\n",
            encoding="utf-8",
        )

        # 1. `run` executes in worktree tmp/runs/, stages sibling helper.inc, injects env, parses energy
        out_log = self.repo / "tmp" / "custom.out"
        r_run = self._run_cli(
            "run", "inputs/sample.inp", "--ranks", "2", "--threads", "2",
            "--env", "CP2K_VDW_BATCH=1", "-o", str(out_log), "--json",
        )
        self.assertEqual(r_run.returncode, 0, r_run.stderr)
        run_data = json.loads(r_run.stdout)
        self.assertAlmostEqual(run_data["total_energy"], -17.123456789012345)
        self.assertTrue(cp2k_dev._is_relative_to(Path(run_data["workdir"]), self.repo / "tmp"))
        log_txt = out_log.read_text(encoding="utf-8")
        self.assertIn(f"DATA_DIR={(self.repo / 'data').resolve()}", log_txt)
        self.assertIn("OMP=2", log_txt)
        self.assertIn("RANKS=2", log_txt)
        self.assertIn("MODE=1", log_txt)
        self.assertIn(f"DATA={(self.shared_dir / 'datasets').resolve()}", log_txt)

        # 2. `bench --list` works outside any worktree (from workspace root)
        r_list = self._run_cli(
            "bench", "--list", "--shared-dir", str(self.shared_dir), "--json", cwd=self.root
        )
        self.assertEqual(r_list.returncode, 0, r_list.stderr)
        self.assertIn("vdw", json.loads(r_list.stdout)["profiles"])

        # 3. `bench vdw --save-baseline` saves clean baseline with full provenance to shared/baselines/
        r_base = self._run_cli("bench", "vdw", "--save-baseline", "cpu-vdw-quick", "--json")
        self.assertEqual(r_base.returncode, 0, r_base.stderr)
        base_data = json.loads(r_base.stdout)
        self.assertEqual(base_data["level"], "quick")
        self.assertEqual(base_data["provenance"]["worktree"], "var-cpu")
        self.assertFalse(base_data["provenance"]["git_dirty"])
        self.assertTrue((self.shared_dir / "baselines" / "cpu-vdw-quick.json").is_file())
        self.assertTrue(Path(base_data["result_json"]).is_file())

        # 4. `bench vdw --baseline cpu-vdw-quick --vary backend` compares MODE=1 run against saved baseline
        r_cmp_run = self._run_cli(
            "bench", "vdw", "--env", "CP2K_VDW_BATCH=1", "--baseline", "cpu-vdw-quick", "--vary", "backend", "--json"
        )
        self.assertEqual(r_cmp_run.returncode, 0, r_cmp_run.stderr)
        cmp_run = json.loads(r_cmp_run.stdout)
        bc = cmp_run["baseline_comparison"]
        self.assertTrue(bc["comparable"])
        self.assertEqual(bc["comparability"]["runtime_backend"]["status"], "INTENTIONAL_DIFF")
        self.assertEqual(bc["points"][0]["abs_delta_energy"], 0.0)
        self.assertAlmostEqual(bc["points"][0]["metrics"]["vdW_energy_half"]["speedup"], 2.0)

        # 5. Standalone `compare` works outside any worktree and catches energy mismatch
        r_bad = self._run_cli("bench", "vdw", "--env", "CP2K_VDW_BATCH=bad", "--json")
        bad_json = json.loads(r_bad.stdout)["result_json"]
        r_off = self._run_cli(
            "compare", "cpu-vdw-quick", bad_json,
            "--shared-dir", str(self.shared_dir), "--json",
            cwd=self.root,
        )
        self.assertEqual(r_off.returncode, 0, r_off.stderr)
        off_cmp = json.loads(r_off.stdout)
        self.assertFalse(off_cmp["comparable"])
        self.assertTrue(any("|dE_total|" in w for w in off_cmp["warnings"]))

        # 6. Interleaved `--compare CP2K_VDW_BATCH=2,1` and `--level production` sweep
        r_ab = self._run_cli(
            "bench", "vdw", "--compare", "CP2K_VDW_BATCH=2,1", "--repeats", "2", "--json"
        )
        self.assertEqual(r_ab.returncode, 0, r_ab.stderr)
        ab_data = json.loads(r_ab.stdout)
        self.assertAlmostEqual(
            ab_data["results"][0]["metrics"]["vdW_energy_half"]["speedup_median"], 2.0
        )
        self.assertEqual(ab_data["results"][0]["abs_delta_energy"], 0.0)

        r_prod = self._run_cli("bench", "vdw", "--level", "production", "--json")
        self.assertEqual(r_prod.returncode, 0, r_prod.stderr)
        prod_data = json.loads(r_prod.stdout)
        self.assertEqual([(p["ranks"], p["threads"]) for p in prod_data["results"]], [(4, 1), (4, 2)])

        # 7. Dirty worktree blocks --save-baseline without --allow-dirty
        (self.repo / "src" / "qs_environment.F").write_text("! dirty\n", encoding="utf-8")
        r_dirty = self._run_cli("bench", "vdw", "--save-baseline", "dirty-test")
        self.assertEqual(r_dirty.returncode, cp2k_dev.EXIT_FAIL)
        self.assertIn("dirty worktree", r_dirty.stderr)

        # 8. `profile --tool timings` ranks hotspots and `callgrind --dry-run` wraps binary inside mpiexec
        r_prof = self._run_cli("profile", "inputs/sample.inp", "--top", "5", "--json")
        self.assertEqual(r_prof.returncode, 0, r_prof.stderr)
        prof_data = json.loads(r_prof.stdout)
        self.assertEqual(prof_data["top"][0]["subroutine"], "vdW_energy_half")
        self.assertTrue(cp2k_dev._is_relative_to(Path(prof_data["workdir"]), self.repo / "tmp"))

        import shutil
        if shutil.which("valgrind"):
            r_cg = self._run_cli(
                "profile", "inputs/sample.inp", "--tool", "callgrind", "--ranks", "2", "--dry-run", "--json"
            )
            self.assertEqual(r_cg.returncode, 0, r_cg.stderr)
            cmd = json.loads(r_cg.stdout)["command"]
            self.assertEqual(cmd[0], str(self.mpiexec))
            self.assertIn("--tool=callgrind", cmd)
            self.assertGreater(cmd.index("--tool=callgrind"), cmd.index("-n"))

    def test_shared_benchmark_profiles_in_workspace_parse_cleanly(self):
        cli_dir = CLI_PATH.resolve().parent
        in_tools = cli_dir / "benchmarks"
        in_shared = cli_dir.parent / "benchmarks"
        if in_tools.is_dir() and any(in_tools.glob("*.toml")):
            bench_dir = in_tools
            profiles = cp2k_dev.discover_benchmark_profiles(cli_dir.parent)
        elif in_shared.is_dir() and any(in_shared.glob("*.toml")):
            bench_dir = in_shared
            profiles = cp2k_dev.discover_benchmark_profiles(None, shared_dir=cli_dir.parent)
        else:
            self.skipTest("no sibling tools/benchmarks or shared/benchmarks TOML profiles")
        self.assertIn("vdw", profiles)
        self.assertIn("scf", profiles)
        self.assertIn("quick", profiles["vdw"].levels)
        self.assertIn("production", profiles["vdw"].levels)
        for lvl_spec in profiles["vdw"].levels.values():
            inp = (bench_dir / lvl_spec.input_path).resolve()
            self.assertTrue(inp.is_file(), f"Missing vdW benchmark input: {inp}")

    def test_in_repo_script_discovers_workspace_shared_not_repo_benchmarks(self):
        (self.repo / "benchmarks").mkdir(exist_ok=True)
        in_repo_cli = self.repo / "tools" / "cp2k-dev"
        in_repo_cli.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        found, _ = cp2k_dev.discover_shared_dir(None, script_path=in_repo_cli, env={})
        self.assertEqual(found, self.shared_dir.resolve())

    def test_build_profiles_list_resolution_and_cmake_configure_inheritance(self):
        # 1. `build --list-profiles --json` lists release, debug, sanitize, profile read-only
        r_list = self._run_cli("build", "--list-profiles", "--json")
        self.assertEqual(r_list.returncode, 0, r_list.stderr)
        inv = json.loads(r_list.stdout)["build_profiles"]
        for name in ("release", "debug", "sanitize", "profile"):
            self.assertIn(name, inv)
        self.assertFalse((self.bdir.parent / "cp2k-sanitize").exists())

        # 2. Primary build dir is RelWithDebInfo, so 'sanitize' resolves to sibling cp2k-sanitize
        cfg = cp2k_dev.load_dev_config(self.repo)
        pdir, _, spec = cp2k_dev.resolve_profile_build_dir(
            self.repo, self.bdir, "sanitize", cfg
        )
        self.assertEqual(pdir, (self.bdir.parent / "cp2k-sanitize").resolve())
        self.assertIn("-fsanitize=address,undefined", spec.c_flags)
        self.assertIn("ASAN_OPTIONS", spec.runtime_env)

        # 3. CMake configure command inherits from CMakeCache.txt and appends sanitizer flags
        cmd_cache = cp2k_dev.build_cmake_configure_cmd(self.repo, self.bdir, pdir, spec)
        self.assertEqual(cmd_cache[:3], ["cmake", "-S", str(self.repo.resolve())])
        self.assertIn(f"-DCMAKE_BUILD_TYPE={spec.cmake_build_type}", cmd_cache)
        self.assertTrue(any("-fsanitize=address,undefined" in tok for tok in cmd_cache))
        self.assertTrue(any("-DCP2K_USE_MPI=ON" == tok for tok in cmd_cache))

        # 4. CMake configure command also inherits cleanly from local.args when present
        (self.bdir / "local.args").write_text(
            f"{self.repo} -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS=-march=native "
            "-DCMAKE_PREFIX_PATH=/opt/fake-deps -DCP2K_USE_MPI=ON\n",
            encoding="utf-8",
        )
        prof_dir, _, prof_spec = cp2k_dev.resolve_profile_build_dir(
            self.repo, self.bdir, "profile", cfg
        )
        cmd_local = cp2k_dev.build_cmake_configure_cmd(self.repo, self.bdir, prof_dir, prof_spec)
        self.assertIn("-DCMAKE_PREFIX_PATH=/opt/fake-deps", cmd_local)
        self.assertIn("-DCMAKE_BUILD_TYPE=RelWithDebInfo", cmd_local)
        self.assertTrue(
            any(
                tok.startswith("-DCMAKE_C_FLAGS=") and "-march=native" in tok and "-fno-omit-frame-pointer" in tok
                for tok in cmd_local
            )
        )

        # 5. ASAN_OPTIONS partitions test cache keys
        build = cp2k_dev.inspect_build(self.repo, str(self.bdir))
        plan = cp2k_dev.build_plan(
            self.repo, build, "check", [], explicit_targets=["QS/regtest-custom"], no_build=True
        )
        k_plain = cp2k_dev.compute_test_cache_key(self.repo, build, plan, env={}).key
        k_asan = cp2k_dev.compute_test_cache_key(
            self.repo, build, plan, env={"ASAN_OPTIONS": "detect_leaks=0"}
        ).key
        self.assertNotEqual(k_plain, k_asan)

        # 6. `profile --tool memcheck --dry-run` wraps cp2k inside mpiexec (when valgrind installed)
        import shutil
        if shutil.which("valgrind"):
            inp = self.repo / "tests" / "QS" / "regtest-custom" / "a.inp"
            r_mc = self._run_cli(
                "profile", str(inp), "--tool", "memcheck", "--ranks", "2", "--dry-run", "--json"
            )
            self.assertEqual(r_mc.returncode, 0, r_mc.stderr)
            cmd = json.loads(r_mc.stdout)["command"]
            self.assertIn("--tool=memcheck", cmd)
            self.assertGreater(cmd.index("--tool=memcheck"), cmd.index("-n"))

    def test_active_repo_config_and_selftest_precede_script_dir(self):
        other_dir = Path(self._tmp.name) / "other-branch" / "tools"
        other_dir.mkdir(parents=True, exist_ok=True)
        other_cli = other_dir / "cp2k-dev"
        other_cli.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        (other_dir / "cp2k-dev.toml").write_text(
            "[resources]\nmax_auto_build_jobs = 3\n", encoding="utf-8"
        )
        other_test = other_dir / "test_cp2k_dev.py"
        other_test.write_text("# other test\n", encoding="utf-8")

        repo_cfg = self.repo / "tools" / "cp2k-dev.toml"
        repo_cfg.write_text("[resources]\nmax_auto_build_jobs = 11\n", encoding="utf-8")
        repo_test = self.repo / "tools" / "test_cp2k_dev.py"
        repo_test.write_text("# active repo test\n", encoding="utf-8")

        cfg = cp2k_dev.load_dev_config(
            self.repo, no_local_config=True, script_path=other_cli, env={}
        )
        self.assertEqual(cfg.project_config_path, repo_cfg.resolve())
        self.assertEqual(cfg.max_auto_build_jobs, 11)
        self.assertEqual(
            cp2k_dev.discover_self_test_script(self.repo, script_path=other_cli),
            repo_test.resolve(),
        )

        # Fallback to script dir when active repo is a legacy checkout lacking tools/cp2k-dev.toml
        repo_cfg.unlink()
        repo_test.unlink()
        cfg_fb = cp2k_dev.load_dev_config(
            self.repo, no_local_config=True, script_path=other_cli, env={}
        )
        self.assertEqual(cfg_fb.project_config_path, (other_dir / "cp2k-dev.toml").resolve())
        self.assertEqual(cfg_fb.max_auto_build_jobs, 3)
        self.assertEqual(
            cp2k_dev.discover_self_test_script(self.repo, script_path=other_cli),
            other_test.resolve(),
        )

    def test_profile_inheritance_backfills_features_and_strips_conflicting_local_args(self):
        cfg = cp2k_dev.load_dev_config(self.repo)
        # Write a CMakeCache with FFTW3 + linker options enabled after local.args was generated
        cache_txt = (self.bdir / "CMakeCache.txt").read_text(encoding="utf-8")
        cache_txt += (
            "CP2K_USE_FFTW3:BOOL=ON\n"
            "CP2K_USE_LIBXC:BOOL=ON\n"
            "CP2K_LINKER:STRING=mold\n"
        )
        (self.bdir / "CMakeCache.txt").write_text(cache_txt, encoding="utf-8")
        (self.bdir / "local.args").write_text(
            f"{self.repo} -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo "
            "-DCMAKE_C_FLAGS_RELWITHDEBINFO=-O1\\ -g -DCMAKE_CXX_FLAGS_RELWITHDEBINFO=-O1\\ -g "
            "-DCMAKE_Fortran_FLAGS_RELWITHDEBINFO=-O1\\ -g -DCP2K_USE_MPI=ON\n",
            encoding="utf-8",
        )
        prof_dir, _, prof_spec = cp2k_dev.resolve_profile_build_dir(
            self.repo, self.bdir, "profile", cfg
        )
        cmd = cp2k_dev.build_cmake_configure_cmd(self.repo, self.bdir, prof_dir, prof_spec)
        self.assertIn("-DCP2K_USE_FFTW3=ON", cmd)
        self.assertIn("-DCP2K_USE_LIBXC=ON", cmd)
        self.assertIn("-DCP2K_LINKER=mold", cmd)
        self.assertFalse(any("MLIR" in tok for tok in cmd))
        # Conflicting -O1 -g RELWITHDEBINFO overrides must be stripped so profile's -O3 takes effect
        self.assertFalse(any(tok.startswith("-DCMAKE_C_FLAGS_RELWITHDEBINFO=") for tok in cmd))
        self.assertFalse(any(tok.startswith("-DCMAKE_CXX_FLAGS_RELWITHDEBINFO=") for tok in cmd))
        self.assertFalse(any(tok.startswith("-DCMAKE_Fortran_FLAGS_RELWITHDEBINFO=") for tok in cmd))
        self.assertTrue(any(tok.startswith("-DCMAKE_C_FLAGS=") and "-O3" in tok for tok in cmd))

    def test_doctor_configure_install_and_release_bundle(self):
        # 1. Read-only doctor JSON output (diagnostic only, no custom library path probing or MLIR checks)
        r_doc = self._run_cli("doctor", "--json")
        self.assertIn(r_doc.returncode, (0, 1), r_doc.stderr)
        doc = json.loads(r_doc.stdout)
        self.assertIn("compilers", doc)
        self.assertIn("active_environment", doc)
        self.assertIn("inherited_prefixes", doc)
        self.assertIn("recommended_resources", doc)
        self.assertNotIn("mlir", doc)
        self.assertFalse(any("MLIR" in e for e in doc["errors"]))

        # 2. Thin configure --dry-run --json defers compilers and dependency discovery to CMake
        r_cfg = self._run_cli(
            "configure",
            "--build-dir",
            str(Path(self._tmp.name) / "fresh-build"),
            "--build-type",
            "Generic",
            "--mpi",
            "--fftw",
            "--dry-run",
            "--json",
        )
        self.assertEqual(r_cfg.returncode, 0, r_cfg.stderr)
        plan = json.loads(r_cfg.stdout)
        self.assertEqual(plan["build_type"], "Generic")
        self.assertTrue(plan["features"]["mpi"])
        self.assertTrue(plan["features"]["fftw3"])
        self.assertNotIn("mlir", plan["features"])
        self.assertIn("-DCMAKE_BUILD_TYPE=Generic", plan["command"])
        self.assertIn("-DCP2K_USE_MPI=ON", plan["command"])
        self.assertIn("-DCP2K_USE_FFTW3=ON", plan["command"])
        self.assertFalse(any("MLIR" in tok for tok in plan["command"]))
        # Must NOT auto-switch compilers or inject host-specific library path overrides
        self.assertFalse(any(tok.startswith("-DCMAKE_C_COMPILER=") for tok in plan["command"]))
        self.assertFalse(any(tok.startswith("-DCP2K_BLAS_LINK_LIBRARIES=") for tok in plan["command"]))
        self.assertFalse(any(tok.startswith("-DDBCSR_DIR=") for tok in plan["command"]))
        self.assertFalse(plan["already_configured"])

        # 3. Install --dry-run --json
        r_inst = self._run_cli("install", "--dry-run", "--json")
        self.assertEqual(r_inst.returncode, 0, r_inst.stderr)
        inst_plan = json.loads(r_inst.stdout)
        self.assertIn("--install", inst_plan["install_command"])

        # 4. Inherited CMAKE_PREFIX_PATH is preserved without touching manager internal layouts
        import cp2k_dev_lib

        fake_env_prefix = Path(self._tmp.name) / "activated-env-prefix"
        fake_env_prefix.mkdir(parents=True)
        prefixes = cp2k_dev_lib.collect_inherited_prefixes(
            self.repo, env={"CMAKE_PREFIX_PATH": str(fake_env_prefix)}
        )
        self.assertTrue(any(p["path"] == str(fake_env_prefix.resolve()) for p in prefixes))

        # 5. tools/cp2k_dev_lib and .github route to tools (never triggering full core Fortran build)
        build = cp2k_dev.inspect_build(self.repo, str(self.bdir))
        cfg = cp2k_dev.load_dev_config(self.repo)
        p_tools = cp2k_dev.build_plan(
            self.repo, build, "quick", ["tools/cp2k_dev_lib/env_doctor.py", ".github/workflows/ci.yml"], config=cfg
        )
        self.assertEqual(p_tools.domains, ["tools"])
        self.assertTrue(p_tools.run_tools_tests)
        self.assertEqual(p_tools.build_targets_to_run, [])

        # tools/build_utils/ affects Fortran preprocessing/compilation and must route to core (not tools)
        p_btools = cp2k_dev.build_plan(
            self.repo, build, "quick", ["tools/build_utils/fypp"], config=cfg
        )
        self.assertEqual(p_btools.domains, ["core"])
        self.assertFalse(p_btools.run_tools_tests)

    def test_provenance_comparability_config_and_completions(self):
        # 1. `config --json` returns effective configuration values & provenance sources
        r_cfg = self._run_cli("config", "--json")
        self.assertEqual(r_cfg.returncode, 0, r_cfg.stderr)
        cfg_data = json.loads(r_cfg.stdout)
        self.assertIn("resources", cfg_data)
        self.assertIn("jobs", cfg_data["resources"])
        self.assertIn("source", cfg_data["resources"]["jobs"])

        # 2. `completion bash|zsh|fish` generates non-empty shell completions
        for sh in ("bash", "zsh", "fish"):
            r_sh = self._run_cli("completion", sh)
            self.assertEqual(r_sh.returncode, 0, r_sh.stderr)
            self.assertIn("cp2k-dev", r_sh.stdout)
            self.assertIn("compare", r_sh.stdout)

        # 3. `run` emits provenance.json with enriched build/backend/external_inputs metadata
        ext_basis = self.repo / "data" / "TEST_BASIS"
        ext_basis.write_text("H BASIS\n", encoding="utf-8")
        inp = self.repo / "tests" / "QS" / "regtest-custom" / "prov_test.inp"
        inp.write_text(
            "&FORCE_EVAL\n  &DFT\n    BASIS_SET_FILE_NAME TEST_BASIS\n  &END DFT\n&END FORCE_EVAL\n",
            encoding="utf-8",
        )
        r_run = self._run_cli("run", str(inp), "--ranks", "2", "--threads", "1", "--json")
        self.assertEqual(r_run.returncode, 0, r_run.stderr)
        run_data = json.loads(r_run.stdout)
        prov_path = Path(run_data["provenance_file"])
        self.assertTrue(prov_path.is_file())
        prov_doc = json.loads(prov_path.read_text(encoding="utf-8"))
        self.assertEqual(prov_doc["schema"], "cp2k-dev-run-provenance-v1")
        self.assertIn("TEST_BASIS", prov_doc["provenance"]["external_inputs"])
        self.assertEqual(prov_doc["provenance"]["execution"]["ranks"], 2)
        # Verify CMakeCache library/flag provenance extraction without obsolete MLIR metadata
        import types
        from cp2k_dev_lib.provenance_compare import enrich_provenance
        prov_lib = enrich_provenance(
            {},
            types.SimpleNamespace(
                cache={
                    "CP2K_BLAS_VENDOR": "OpenBLAS",
                    "CP2K_FFTW3_LINK_LIBRARIES": "/usr/lib/libfftw3.so",
                    "CMAKE_CXX_FLAGS": "-O3 -march=native",
                },
                build_type="Release",
                use_mpi=True,
            ),
            inp,
            self.repo,
            data_dir=self.repo / "data",
        )
        self.assertEqual(prov_lib["libraries"]["blas_vendor"], "OpenBLAS")
        self.assertEqual(prov_lib["libraries"]["fftw"], "/usr/lib/libfftw3.so")
        self.assertEqual(prov_lib["compiler_flags"]["cxx"], "-O3 -march=native")
        self.assertNotIn("mlir_enabled", prov_lib["libraries"])
        self.assertNotIn("mlir_target", prov_lib["libraries"])

        # 4. 6-dimension comparability catches compiler_flags & measurement differences
        base_a = {
            "profile": "vdw",
            "level": "quick",
            "measurement": {"repeats": 3, "warmup": 1, "wisdom": True},
            "provenance": {
                "input_sha256": "abc123",
                "external_inputs": {"TEST_BASIS": "deadbeef"},
                "build_type": "Release",
                "compiler_c": "/usr/bin/gcc",
                "compiler_flags": {"c": "-O3 -march=native", "cxx": "-O3", "fortran": "-O3"},
                "host": "node01",
                "arch": "x86_64",
                "cpu_model": "Ryzen 9 9950X",
                "cpu_isa": ["avx2", "avx512f"],
                "mpiexec": "/usr/bin/mpiexec",
                "affinity_cpus": 16,
            },
            "results": [{"ranks": 8, "threads": 2, "walltime": {"median": 15.0}, "total_energy": -100.0}],
        }
        base_b = json.loads(json.dumps(base_a))
        base_b["provenance"]["compiler_flags"]["c"] = "-O2"
        base_b["measurement"]["repeats"] = 1
        base_b["results"][0]["walltime"]["median"] = 12.5
        cmp_res = cp2k_dev.compare_benchmark_payloads(base_a, base_b, label_a="A", label_b="B")
        self.assertFalse(cmp_res["comparable"])
        self.assertEqual(cmp_res["comparability"]["input_and_geometry"]["status"], "MATCH")
        self.assertEqual(cmp_res["comparability"]["numerical_accuracy"]["status"], "MATCH")
        self.assertEqual(cmp_res["comparability"]["build_configuration"]["status"], "DIFFERENT")
        self.assertEqual(cmp_res["comparability"]["measurement_protocol"]["status"], "DIFFERENT")
        txt = cp2k_dev.render_benchmark_comparison(cmp_res)
        self.assertIn("Build / compiler flags   DIFFERENT", txt)
        self.assertIn("Input and geometry       MATCH", txt)

        # 5. Intentional comparison dimensions (--vary) waive declared dims while keeping control vars strict
        base_b_same_proto = json.loads(json.dumps(base_a))
        base_b_same_proto["provenance"]["compiler_flags"]["c"] = "-O2"
        base_b_same_proto["provenance"]["runtime_backend_env"] = {"CP2K_OT_MODE": "0"}
        base_a["provenance"]["runtime_backend_env"] = {"CP2K_OT_MODE": "1"}
        base_b_same_proto["results"][0]["walltime"]["median"] = 12.5

        cmp_strict = cp2k_dev.compare_benchmark_payloads(base_a, base_b_same_proto)
        self.assertFalse(cmp_strict["comparable"])
        self.assertEqual(cmp_strict["comparability"]["build_configuration"]["status"], "DIFFERENT")
        self.assertEqual(cmp_strict["comparability"]["runtime_backend"]["status"], "DIFFERENT")

        cmp_vary_build_only = cp2k_dev.compare_benchmark_payloads(
            base_a, base_b_same_proto, vary=["flags"]
        )
        self.assertFalse(cmp_vary_build_only["comparable"])
        self.assertEqual(cmp_vary_build_only["comparability"]["build_configuration"]["status"], "INTENTIONAL_DIFF")
        self.assertEqual(cmp_vary_build_only["comparability"]["runtime_backend"]["status"], "DIFFERENT")

        cmp_vary_both = cp2k_dev.compare_benchmark_payloads(
            base_a, base_b_same_proto, vary=["build", "backend"]
        )
        self.assertTrue(cmp_vary_both["comparable"])
        self.assertEqual(cmp_vary_both["comparability"]["build_configuration"]["status"], "INTENTIONAL_DIFF")
        self.assertEqual(cmp_vary_both["comparability"]["runtime_backend"]["status"], "INTENTIONAL_DIFF")
        self.assertIn("Control variables:       MATCH", cp2k_dev.render_benchmark_comparison(cmp_vary_both))

        # Numerical accuracy mismatch is never silently waived by --vary
        base_bad_e = json.loads(json.dumps(base_b_same_proto))
        base_bad_e["results"][0]["total_energy"] = -99.5
        cmp_bad_e = cp2k_dev.compare_benchmark_payloads(
            base_a, base_bad_e, vary=["build", "backend"]
        )
        self.assertFalse(cmp_bad_e["comparable"])
        self.assertEqual(cmp_bad_e["comparability"]["numerical_accuracy"]["status"], "DIFFERENT")

    def test_recursive_external_input_hashing_and_binary_revision_provenance(self):
        from cp2k_dev_lib.provenance_compare import (
            binary_revisions_match,
            extract_external_input_dependencies,
        )

        # 1. Recursive @INCLUDE + @SET + restart/parameter/topology directives + unresolved refs
        inc_dir = self.repo / "tests" / "QS" / "regtest-custom" / "inc"
        inc_dir.mkdir(parents=True, exist_ok=True)
        nested_inc = inc_dir / "nested.inc"
        nested_inc.write_text(
            "RESTART_FILE_NAME prev.restart\n"
            "PARAMETER_FILE_NAME dftd3.dat\n"
            "WFN_RESTART_FILE_NAME missing-RESTART.wfn\n",
            encoding="utf-8",
        )
        (inc_dir / "prev.restart").write_text("RESTART_DATA_V1\n", encoding="utf-8")
        (self.repo / "data" / "dftd3.dat").write_text("DFTD3_PARAMS\n", encoding="utf-8")
        top_inc = inc_dir / "sub.inc"
        top_inc.write_text("@INCLUDE nested.inc\n@INCLUDE sub.inc\n", encoding="utf-8")  # self-cycle guarded
        top_inp = self.repo / "tests" / "QS" / "regtest-custom" / "recursive_test.inp"
        top_inp.write_text(
            "@SET INCDIR inc\n"
            "@INCLUDE ${INCDIR}/sub.inc\n",
            encoding="utf-8",
        )
        hashes, unresolved = extract_external_input_dependencies(top_inp, self.repo)
        self.assertIn("inc/sub.inc", hashes)
        self.assertIn("nested.inc", hashes)
        self.assertIn("prev.restart", hashes)
        self.assertIn("dftd3.dat", hashes)
        self.assertEqual(unresolved, ["missing-RESTART.wfn"])

        # 2. Binary revision vs worktree HEAD mismatch detection
        self.assertTrue(binary_revisions_match("git:abc1234", "abc1234def"))
        self.assertFalse(binary_revisions_match("ada5df0", "29dd721"))
        self.assertIsNone(binary_revisions_match(None, "29dd721"))

        stale_a = {
            "profile": "vdw",
            "level": "quick",
            "provenance": {
                "git_head": "29dd721",
                "worktree_git_head": "29dd721",
                "binary_git_revision": "ada5df0",
                "binary_matches_worktree_head": False,
                "input_sha256": "abc",
            },
            "results": [{"ranks": 1, "threads": 1, "walltime": {"median": 1.0}, "total_energy": -1.0}],
        }
        stale_b = json.loads(json.dumps(stale_a))
        stale_b["provenance"]["binary_git_revision"] = "29dd721"
        stale_b["provenance"]["binary_matches_worktree_head"] = True
        cmp_stale = cp2k_dev.compare_benchmark_payloads(stale_a, stale_b, label_a="A", label_b="B")
        self.assertFalse(cmp_stale["comparable"])
        self.assertTrue(any("executed binary revision (ada5df0)" in w for w in cmp_stale["warnings"]))
        self.assertIn("binary=ada5df0, worktree=29dd721", cp2k_dev.render_benchmark_comparison(cmp_stale))
        with self.assertRaises(RuntimeError):
            cp2k_dev.save_benchmark_baseline(stale_a, "stale-test", self.shared_dir, allow_dirty=False)

    def test_inherited_prefixes_and_removed_mlir_flags(self):
        from cp2k_dev_lib.env_doctor import collect_inherited_prefixes

        # 1. ../deps is optional convenience for worktree layout only; plain git checkout ignores it
        plain_root = self.repo.parent.parent / "plain_checkout"
        plain_repo = plain_root / "cp2k"
        plain_repo.mkdir(parents=True, exist_ok=True)
        (plain_root / "deps").mkdir(parents=True, exist_ok=True)
        self.assertEqual(collect_inherited_prefixes(plain_repo, env={"PATH": "/usr/bin"}), [])

        wt_deps = self.repo.parent / "deps"
        wt_deps.mkdir(parents=True, exist_ok=True)
        wt_prefixes = collect_inherited_prefixes(self.repo, env={"PATH": "/usr/bin"})
        self.assertEqual([p["source"] for p in wt_prefixes], ["worktree:../deps"])

        # 2. Obsolete --setup-mlir / --mlir-target flags are rejected cleanly
        for bad_flag in ("--setup-mlir", "--mlir-target=x86_avx512"):
            r_bad = self._run_cli("configure", bad_flag, "--dry-run")
            self.assertNotEqual(r_bad.returncode, 0)

    def test_subtractive_correctness_guards(self):
        from cp2k_dev_lib.configure_install import build_configure_plan, run_install

        # 1. Fresh configure omits redundant CMake 'auto' defaults and never forces TRIC_BUILD_TESTS
        fresh_dir = Path(self._tmp.name) / "fresh-subtractive"
        fresh_plan = build_configure_plan(
            self.repo, build_dir=fresh_dir, install_prefix=Path(self._tmp.name) / "inst", enable_tric=True
        )
        self.assertFalse(fresh_plan["already_configured"])
        self.assertNotIn("-DCP2K_LINKER=auto", fresh_plan["command"])
        self.assertNotIn("-DCP2K_COMPILER_CACHE=auto", fresh_plan["command"])
        self.assertNotIn("-DTRIC_BUILD_TESTS=ON", fresh_plan["command"])

        # 2. Reconfigure on existing cache preserves generator, BUILD_SHARED_LIBS, and build type unless overridden
        reconf_plan = build_configure_plan(
            self.repo, build_dir=self.bdir, install_prefix=Path(self._tmp.name) / "inst", enable_mpi=True
        )
        self.assertTrue(reconf_plan["already_configured"])
        self.assertNotIn("-G", reconf_plan["command"])
        self.assertNotIn("-DBUILD_SHARED_LIBS=ON", reconf_plan["command"])
        self.assertFalse(any(tok.startswith("-DCMAKE_BUILD_TYPE=") for tok in reconf_plan["command"]))
        self.assertFalse(any(tok.startswith("-DCMAKE_INSTALL_PREFIX=") for tok in reconf_plan["command"]))
        self.assertIn("-DCP2K_USE_MPI=ON", reconf_plan["command"])

        # 3. run_install(verify=True) fails when expected installed binary is missing
        missing_prefix = Path(self._tmp.name) / "empty-prefix"
        missing_prefix.mkdir(parents=True, exist_ok=True)
        fake_cmake_dir = Path(self._tmp.name) / "fake-cmake-bin"
        fake_cmake_dir.mkdir(parents=True, exist_ok=True)
        _make_executable(fake_cmake_dir / "cmake", "#!/bin/sh\nexit 0\n")
        rc_inst = run_install(
            self.repo,
            self.bdir,
            cp2k_ext="psmp",
            prefix=missing_prefix,
            jobs=1,
            skip_build=True,
            verify=True,
            env={"PATH": f"{fake_cmake_dir}:/usr/bin:/bin"},
        )
        self.assertNotEqual(rc_inst, 0)

        # 4. discover_build_dir never falls back to a build tree belonging to a different source repo
        other_root = Path(self._tmp.name) / "mismatched_source_test"
        repo_a = _create_fake_repo(other_root / "a", init_git=False)
        repo_b = _create_fake_repo(other_root / "b", init_git=False)
        _create_fake_build(other_root / "a" / "build", repo_b)  # configured for repo_b, placed in a/build!
        # Wait: place mismatched build at repo_a's sibling ../build/cp2k
        _create_fake_build(repo_a.parent / "build" / "cp2k", repo_b)
        disc_dir, disc_mode = cp2k_dev.discover_build_dir(repo_a, None, env={})
        self.assertNotEqual(disc_dir, (repo_a.parent / "build" / "cp2k").resolve())
        self.assertIn("default", disc_mode)

        # 5. Comparability reports UNKNOWN (never MATCH) on unresolved external inputs or missing point energy
        pa = {
            "profile": "vdw",
            "level": "quick",
            "provenance": {
                "input_sha256": "abc",
                "external_inputs": {"BASIS": "111"},
                "unresolved_external_inputs": ["missing.wfn"],
            },
            "results": [
                {"ranks": 1, "threads": 1, "walltime": {"median": 1.0}, "total_energy": -10.0},
                {"ranks": 2, "threads": 1, "walltime": {"median": 0.6}, "total_energy": None},
            ],
        }
        pb = json.loads(json.dumps(pa))
        cmp_u = cp2k_dev.compare_benchmark_payloads(pa, pb)
        self.assertEqual(cmp_u["comparability"]["input_and_geometry"]["status"], "UNKNOWN")
        self.assertEqual(cmp_u["comparability"]["numerical_accuracy"]["status"], "UNKNOWN")

        # 6. check_quality.py fails cleanly on invalid --base ref instead of silently passing
        real_qa = Path(__file__).resolve().parent / "check_quality.py"
        if real_qa.is_file():
            p_qa = subprocess.run(
                [sys.executable, str(real_qa), "--repo", str(self.repo), "--base", "nonexistent-ref-xyz"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(p_qa.returncode, 0)

        # 7. Explicit `--linker auto` on reconfigure passes -DCP2K_LINKER=auto (distinguished from omitted None)
        reconf_reset = build_configure_plan(
            self.repo, build_dir=self.bdir, linker="auto", compiler_cache="auto"
        )
        self.assertIn("-DCP2K_LINKER=auto", reconf_reset["command"])
        self.assertIn("-DCP2K_COMPILER_CACHE=auto", reconf_reset["command"])

        # 8. execution_topology reports UNKNOWN (not MATCH) when launcher/affinity metadata are missing
        cmp_missing_topo = cp2k_dev.compare_benchmark_payloads(pa, pb)
        self.assertEqual(cmp_missing_topo["comparability"]["execution_topology"]["status"], "UNKNOWN")

        # 9. Single-source TOML: deleting a rule from project TOML removes it (no ghost Python table)
        custom_toml = Path(self._tmp.name) / "minimal-cp2k-dev.toml"
        custom_toml.write_text(
            '[routing]\npath_rules = [["only_this/**", "custom"]]\n'
            '[domains.custom]\ndescription = "custom"\n',
            encoding="utf-8",
        )
        cfg_min = cp2k_dev.load_dev_config(
            self.repo, explicit_config=str(custom_toml), no_local_config=True
        )
        self.assertEqual(cfg_min.path_domain_rules, (("only_this/**", "custom"),))
        self.assertEqual(list(cfg_min.domains.keys()), ["custom"])

        # 10. Pre-run provenance captures initial restart hash BEFORE CP2K mutates restart file
        pre_restart = self.repo / "tests" / "QS" / "regtest-custom" / "live.restart"
        pre_restart.write_text("INITIAL_STATE\n", encoding="utf-8")
        pre_inp = self.repo / "tests" / "QS" / "regtest-custom" / "mutates_restart.inp"
        pre_inp.write_text("RESTART_FILE_NAME live.restart\n", encoding="utf-8")
        orig_exe = (self.bdir / "bin" / "cp2k.psmp").read_text(encoding="utf-8")
        try:
            _make_executable(
                self.bdir / "bin" / "cp2k.psmp",
                "#!/usr/bin/env python3\n"
                "import pathlib, sys\n"
                "if '--version' in sys.argv:\n"
                "    print(' CP2K version 2026.2.1')\n"
                "    print(' cp2kflags: omp')\n"
                "    sys.exit(0)\n"
                f"pathlib.Path({str(pre_restart)!r}).write_text('MUTATED_AFTER_RUN\\n', encoding='utf-8')\n"
                "print(' ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]: -1.0')\n",
            )
            import hashlib
            expected_initial = hashlib.sha256(b"INITIAL_STATE\n").hexdigest()
            r_pre = self._run_cli("run", str(pre_inp), "--ranks", "1", "--threads", "1", "--json")
            self.assertEqual(r_pre.returncode, 0, r_pre.stderr)
            pre_data = json.loads(r_pre.stdout)
            self.assertEqual(pre_data["provenance"]["external_inputs"]["live.restart"], expected_initial)
            self.assertEqual(pre_restart.read_text(encoding="utf-8"), "MUTATED_AFTER_RUN\n")
        finally:
            _make_executable(self.bdir / "bin" / "cp2k.psmp", orig_exe)


class TestProvenanceAndAdvisories(unittest.TestCase):
    """Provenance metadata validation + user-flag advisory diagnostics."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_comparability_reports_compiler_and_backend_diffs(self):
        from cp2k_dev_lib.provenance_compare import evaluate_comparability

        pa = {
            "profile": "vdw",
            "level": "quick",
            "measurement": {"repeats": 1, "warmup": 0, "wisdom": False},
            "provenance": {
                "input_sha256": "abc",
                "build_type": "Release",
                "compiler_cxx": "/usr/bin/g++",
                "compiler_flags": {"c": "-O3", "cxx": "-O3", "fortran": "-O3"},
                "cp2k_flags": ["fftw3", "libxc"],
                "runtime_backend_env": {"CP2K_VDW_BATCH": "2"},
                "host": "n1",
                "cpu_model": "EPYC",
                "mpiexec": "mpirun",
            },
        }
        pb = json.loads(json.dumps(pa))
        pb["provenance"]["compiler_flags"]["cxx"] = "-O2"
        pb["provenance"]["runtime_backend_env"]["CP2K_VDW_BATCH"] = "1"
        pts = [{"abs_delta_energy": 0.0}]
        dims, warns = evaluate_comparability(pa, pb, pts)
        self.assertEqual(dims["build_configuration"]["status"], "DIFFERENT")
        self.assertEqual(dims["runtime_backend"]["status"], "DIFFERENT")
        self.assertTrue(any("Compiler optimization" in w for w in warns))

    def test_collect_runtime_backend_env_allowlist(self):
        from cp2k_dev_lib.provenance_compare import collect_runtime_backend_env

        got = collect_runtime_backend_env(
            {
                "CP2K_VDW_BATCH": "2",
                "CP2K_VDW_PERSIST_WS": "1",
                "CP2K_FM_BLAS_THREADS": "1",
                "CP2K_IMPLICIT_VACUUM": "0",
                "CP2K_OMP_TRACE": "0",
                "CP2K_DATA_DIR": "/opt/cp2k/data",
                "CP2K_ROOT": "/opt/cp2k",
                "CP2K_BUILD_DIR": "/tmp/build",
                "CP2K_DEV_CACHE_DIR": "/tmp/cache",
                "CP2K_GRID_MODE": "1",
                "CP2K_PW_MODE": "1",
                "CP2K_XC_MODE": "1",
                "CP2K_OT_MODE": "1",
                "CP2K_HPC_CDFT_BECKE": "1",
                "CP2K_HPC_DIAG": "",
            }
        )
        self.assertEqual(
            got,
            {
                "CP2K_FM_BLAS_THREADS": "1",
                "CP2K_HPC_CDFT_BECKE": "1",
                "CP2K_IMPLICIT_VACUUM": "0",
                "CP2K_OMP_TRACE": "0",
                "CP2K_VDW_BATCH": "2",
                "CP2K_VDW_PERSIST_WS": "1",
            },
        )

    def test_collect_runtime_backend_env_hashes_skala_model_paths(self):
        import hashlib
        from cp2k_dev_lib.provenance_compare import (
            collect_runtime_backend_env,
            evaluate_comparability,
            render_comparability_block,
        )

        dir_a = self.root / "models_alpha"
        dir_b = self.root / "models_beta"
        dir_a.mkdir()
        dir_b.mkdir()
        model_a = dir_a / "skala_weights_a.pt"
        model_b = dir_b / "renamed_copy_b.pt"
        model_diff = dir_b / "skala_weights_v2.pt"
        model_missing = self.root / "nonexistent_dir" / "missing_skala.pt"

        payload_v1 = b"skala-functional-weights-v1\x00\x01\x02"
        payload_v2 = b"skala-functional-weights-v2\x00\x01\x03"
        model_a.write_bytes(payload_v1)
        model_b.write_bytes(payload_v1)
        model_diff.write_bytes(payload_v2)
        digest_v1 = hashlib.sha256(payload_v1).hexdigest()
        digest_v2 = hashlib.sha256(payload_v2).hexdigest()

        env_a = collect_runtime_backend_env(
            {
                "GAUXC_SKALA_MODEL": str(model_a),
                "GAUXC_SKALA_CUDA_MODEL": str(model_missing),
            }
        )
        env_b = collect_runtime_backend_env(
            {
                "GAUXC_SKALA_MODEL": str(model_b),
                "GAUXC_SKALA_CUDA_MODEL": str(model_missing),
            }
        )
        env_dir = collect_runtime_backend_env({"GAUXC_SKALA_MODEL": str(dir_a)})
        env_diff = collect_runtime_backend_env(
            {
                "GAUXC_SKALA_MODEL": str(model_diff),
                "GAUXC_SKALA_CUDA_MODEL": str(model_missing),
            }
        )

        self.assertEqual(env_a["GAUXC_SKALA_MODEL"], f"sha256:{digest_v1}")
        self.assertEqual(env_a["GAUXC_SKALA_CUDA_MODEL"], "<missing>")
        self.assertEqual(env_b, env_a)
        self.assertEqual(env_dir["GAUXC_SKALA_MODEL"], "<unreadable>")
        self.assertEqual(env_diff["GAUXC_SKALA_MODEL"], f"sha256:{digest_v2}")

        for forbidden in (str(dir_a), str(dir_b), "skala_weights", "missing_skala"):
            for record in (env_a, env_b, env_dir, env_diff):
                self.assertNotIn(forbidden, json.dumps(record))

        base_a = {
            "profile": "xc",
            "level": "quick",
            "measurement": {"repeats": 1, "warmup": 0, "wisdom": False},
            "provenance": {
                "input_sha256": "abc",
                "build_type": "Release",
                "compiler_cxx": "/usr/bin/g++",
                "compiler_flags": {"c": "-O3", "cxx": "-O3", "fortran": "-O3"},
                "cp2k_flags": ["fftw3", "gauxc", "libxc"],
                "runtime_backend_env": env_a,
                "host": "n1",
                "cpu_model": "EPYC",
                "mpiexec": "mpirun",
            },
        }
        base_b = json.loads(json.dumps(base_a))
        base_b["provenance"]["runtime_backend_env"] = env_b
        dims_same, warns_same = evaluate_comparability(base_a, base_b, [{"abs_delta_energy": 0.0}])
        self.assertEqual(dims_same["runtime_backend"]["status"], "MATCH")
        self.assertEqual(warns_same, [])

        base_diff = json.loads(json.dumps(base_a))
        base_diff["provenance"]["runtime_backend_env"] = env_diff
        dims_diff, warns_diff = evaluate_comparability(base_a, base_diff, [{"abs_delta_energy": 0.0}])
        self.assertEqual(dims_diff["runtime_backend"]["status"], "DIFFERENT")
        rendered_diff = "\n".join(render_comparability_block(dims_diff))
        combined = rendered_diff + "\n" + "\n".join(warns_diff)
        self.assertIn(f"sha256:{digest_v1}", combined)
        self.assertIn(f"sha256:{digest_v2}", combined)
        for forbidden in (str(dir_a), str(dir_b), "skala_weights_a", "skala_weights_v2"):
            self.assertNotIn(forbidden, combined)

    def test_runtime_thread_advisories(self):
        from cp2k_dev_lib.env_doctor import collect_runtime_advisories, parse_omp_stacksize_bytes

        self.assertEqual(parse_omp_stacksize_bytes("64M"), 64 * 1024**2)
        self.assertEqual(parse_omp_stacksize_bytes("512"), 512 * 1024)
        self.assertEqual(parse_omp_stacksize_bytes("2g"), 2 * 1024**3)
        self.assertIsNone(parse_omp_stacksize_bytes("huge"))

        good = {
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_PROC_BIND": "close",
            "OMP_STACKSIZE": "64M",
        }
        self.assertEqual(collect_runtime_advisories(good, ranks=8), [])
        # Serial single-thread runs never warn
        self.assertEqual(collect_runtime_advisories({}, ranks=1, threads=1), [])

        over = collect_runtime_advisories({**good, "OPENBLAS_NUM_THREADS": "4"}, ranks=2)
        self.assertTrue(any("OPENBLAS_NUM_THREADS=4" in a and "oversubscribes" in a for a in over))
        mkl = collect_runtime_advisories({**good, "MKL_NUM_THREADS": "8"}, ranks=2)
        self.assertTrue(any("MKL_NUM_THREADS=8" in a for a in mkl))
        unset = dict(good)
        del unset["OPENBLAS_NUM_THREADS"]
        unset_adv = collect_runtime_advisories(unset, ranks=4, threads=1)
        self.assertTrue(any("unset" in a and "OPENBLAS_NUM_THREADS=1" in a for a in unset_adv))

        nobind = dict(good)
        del nobind["OMP_PROC_BIND"]
        self.assertTrue(any("OMP_PROC_BIND unset" in a for a in collect_runtime_advisories(nobind)))
        small = collect_runtime_advisories({**good, "OMP_STACKSIZE": "4M"})
        self.assertTrue(any("OMP_STACKSIZE=4M" in a for a in small))
        # Explicit thread count overrides OMP_NUM_THREADS
        self.assertEqual(collect_runtime_advisories({**good, "OMP_PROC_BIND": ""}, threads=1), [])

    def test_build_advisories_and_doctor_report(self):
        from cp2k_dev_lib.env_doctor import (
            collect_build_advisories,
            collect_doctor_report,
            render_doctor_report,
        )

        tuned = {
            "CMAKE_BUILD_TYPE": "Release",
            "CP2K_USE_MPI": "ON",
            "CP2K_USE_ELPA": "ON",
            "CP2K_USE_LIBXSMM": "ON",
            "CP2K_USE_FFTW3": "ON",
            "CMAKE_C_COMPILER": "/usr/bin/gcc",
            "CMAKE_CXX_COMPILER": "/usr/bin/g++",
            "CMAKE_Fortran_COMPILER": "/usr/bin/gfortran",
        }
        self.assertEqual(collect_build_advisories(tuned), [])
        self.assertEqual(collect_build_advisories({}), [])
        # Serial builds and DLA-Future builds must not request ELPA.
        self.assertEqual(
            collect_build_advisories({**tuned, "CP2K_USE_MPI": "OFF", "CP2K_USE_ELPA": "OFF"}),
            [],
        )
        self.assertEqual(
            collect_build_advisories({**tuned, "CP2K_USE_ELPA": "OFF", "CP2K_USE_DLAF": "ON"}),
            [],
        )

        weak = {
            **tuned,
            "CP2K_USE_ELPA": "OFF",
            "CP2K_USE_DLAF": "OFF",
            "CP2K_USE_LIBXSMM": "OFF",
            "CP2K_USE_FFTW3": "OFF",
            "CMAKE_CXX_COMPILER": "/opt/intel/bin/icpx",
            "CMAKE_CXX_FLAGS": "-O2",
        }
        adv = collect_build_advisories(weak)
        for needle in ("CP2K_USE_ELPA=ON", "CP2K_USE_DLAF=ON", "CP2K_USE_LIBXSMM=ON",
                       "CP2K_USE_FFTW3=ON", "icpx"):
            self.assertTrue(any(needle in a for a in adv), needle)
        # GNU Release builds get -march=native from CP2K itself; non-GNU with -march is fine
        self.assertFalse(any("gcc" in a or "gfortran" in a for a in adv))
        self.assertEqual(
            [a for a in collect_build_advisories({**tuned, "CMAKE_CXX_COMPILER": "icpx",
                                                  "CMAKE_CXX_FLAGS": "-march=native"})],
            [],
        )
        # Debug builds skip ISA hints
        self.assertFalse(
            any("icpx" in a for a in collect_build_advisories({**weak, "CMAKE_BUILD_TYPE": "Debug"}))
        )

        bdir = self.root / "doctor_build"
        bdir.mkdir()
        (bdir / "CMakeCache.txt").write_text(
            "CMAKE_BUILD_TYPE:STRING=Release\nCP2K_USE_MPI:BOOL=ON\n"
            "CP2K_USE_ELPA:BOOL=OFF\nCP2K_USE_FFTW3:BOOL=ON\n",
            encoding="utf-8",
        )
        env = {"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
        report = collect_doctor_report(None, bdir, env=env, ranks=2, threads=2)
        self.assertTrue(any("ELPA" in a for a in report["advisories"]))
        self.assertTrue(any("OPENBLAS_NUM_THREADS=2" in a for a in report["advisories"]))
        self.assertIn("[ADVISE]", render_doctor_report(report))
        # Advisories never escalate the doctor status on their own
        self.assertEqual(report["status"] == "warn", bool(report["warnings"]) and not report["errors"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
