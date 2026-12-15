#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Lightweight, deterministic changed-files static quality checker for CP2K development.

Default checks are deterministic regardless of optional linters installed:
  - Markdown relative link & heading anchor verification
  - CP2K file property conventions (tools/precommit/check_file_properties.py)
  - Python syntax check (`py_compile`)
  - Shell syntax check (`bash -n`)

Optional linters are opt-in:
  - `--lint`: additionally run `ruff` / `shellcheck` when installed
  - `--clang-tidy`: inspect `compile_commands.json` and run `clang-tidy` on modified C/C++
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence


def _discover_repo_docs(repo: Path) -> List[Path]:
    """Discover active documentation files by directory scope instead of a hardcoded list."""
    docs: List[Path] = []
    for top in ("README.md", "INSTALL.md", "AGENTS.md", "DEVELOP.md"):
        p = repo / top
        if p.is_file():
            docs.append(p)
    for pattern in (
        "docs/development/*.md",
        "mlir/*.md",
        "mlir/toolchain/*.md",
        "tools/benchmarks/*.md",
    ):
        for p in sorted(repo.glob(pattern)):
            if p.is_file() and p not in docs:
                docs.append(p)
    return docs


def _git_changed_files(repo: Path, base: Optional[str]) -> List[Path]:
    files: set[str] = set()
    cmds = [
        ["git", "-C", str(repo), "diff", "--name-only", "--diff-filter=ACMR"],
        ["git", "-C", str(repo), "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
        ["git", "-C", str(repo), "ls-files", "--others", "--exclude-standard"],
    ]
    if base:
        cmds.append(
            ["git", "-C", str(repo), "diff", "--name-only", "--diff-filter=ACMR", f"{base}...HEAD"]
        )
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
            raise RuntimeError(f"Git command failed ({' '.join(cmd)}): {err}")
        for line in proc.stdout.splitlines():
            s = line.strip()
            if s:
                files.add(s)
    return sorted(repo / f for f in files if (repo / f).is_file())


def _github_slug(heading: str) -> str:
    s = heading.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s", "-", s)
    return s


def _extract_anchors(path: Path) -> set[str]:
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8", errors="ignore"), flags=re.S)
    anchors: set[str] = set()
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.+)$", line)
        if m:
            anchors.add(_github_slug(m.group(1)))
    return anchors


def check_markdown_links(repo: Path, md_files: Sequence[Path]) -> Dict[str, Any]:
    link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    broken: List[str] = []
    for doc in md_files:
        if not doc.is_file():
            continue
        text = re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8", errors="ignore"), flags=re.S)
        for m in link_re.finditer(text):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "mailto:", "file://")):
                continue
            path_part, anchor = (href.split("#", 1) if "#" in href else (href, ""))
            if anchor.startswith("CP2K_INPUT."):
                continue
            # Skip Sphinx MyST doc cross-references (extensionless targets like `error-handling`)
            if path_part and not path_part.endswith("/") and "." not in Path(path_part).name:
                if not (doc.parent / path_part).exists():
                    continue
            target = doc if not path_part else (doc.parent / path_part).resolve()
            if not target.exists():
                broken.append(f"{doc.relative_to(repo)}: broken link '{href}'")
                continue
            if anchor and target.is_file() and target.suffix == ".md":
                if anchor not in _extract_anchors(target):
                    broken.append(f"{doc.relative_to(repo)}: missing anchor '{href}'")
    return {
        "check": "markdown_links",
        "status": "fail" if broken else "pass",
        "files_checked": len(md_files),
        "errors": broken,
    }


def check_python_files(repo: Path, py_files: Sequence[Path], *, run_lint: bool = False) -> Dict[str, Any]:
    if not py_files:
        return {"check": "python", "status": "skip", "reason": "no modified Python files"}
    errors: List[str] = []
    for pf in py_files:
        try:
            py_compile.compile(str(pf), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(str(exc))
    note = "py_compile"
    if run_lint and not errors:
        ruff = shutil.which("ruff")
        if ruff:
            note = "py_compile + ruff"
            proc = subprocess.run(
                [ruff, "check", *(str(p) for p in py_files)],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                errors.extend(line for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip())
        else:
            note = "py_compile (ruff not installed)"
    return {
        "check": "python",
        "status": "fail" if errors else "pass",
        "files_checked": len(py_files),
        "tool": note,
        "errors": errors,
    }


def check_shell_files(repo: Path, sh_files: Sequence[Path], *, run_lint: bool = False) -> Dict[str, Any]:
    if not sh_files:
        return {"check": "shell", "status": "skip", "reason": "no modified shell scripts"}
    errors: List[str] = []
    for sf in sh_files:
        proc = subprocess.run(["bash", "-n", str(sf)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            errors.append(f"{sf.relative_to(repo)}: {proc.stderr.strip()}")
    note = "bash -n"
    if run_lint and not errors:
        sc = shutil.which("shellcheck")
        if sc:
            note = "bash -n + shellcheck"
            proc = subprocess.run(
                [sc, "-x", "-S", "warning", *(str(p) for p in sh_files)],
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                errors.extend(line for line in proc.stdout.splitlines() if line.strip())
        else:
            note = "bash -n (shellcheck not installed)"
    return {
        "check": "shell",
        "status": "fail" if errors else "pass",
        "files_checked": len(sh_files),
        "tool": note,
        "errors": errors,
    }


def check_cp2k_properties(repo: Path, src_files: Sequence[Path]) -> Dict[str, Any]:
    script = repo / "tools" / "precommit" / "check_file_properties.py"
    if not src_files:
        return {"check": "cp2k_file_properties", "status": "skip", "reason": "no modified src/ files"}
    if not script.is_file():
        return {
            "check": "cp2k_file_properties",
            "status": "skip",
            "reason": "tools/precommit/check_file_properties.py not found",
        }
    proc = subprocess.run(
        [sys.executable, str(script), *(str(p.relative_to(repo)) for p in src_files)],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
    )
    errors = []
    if proc.returncode != 0:
        errors = [l for l in (proc.stdout + "\n" + proc.stderr).splitlines() if l.strip()]
    return {
        "check": "cp2k_file_properties",
        "status": "fail" if errors else "pass",
        "files_checked": len(src_files),
        "errors": errors,
    }


def check_compile_commands_and_tidy(
    repo: Path, build_dir: Optional[Path], cpp_files: Sequence[Path], *, run_tidy: bool
) -> Dict[str, Any]:
    cc_db: Optional[Path] = None
    candidates = [build_dir / "compile_commands.json"] if build_dir else []
    candidates.extend(
        [
            repo.parent / "build" / "cp2k" / "compile_commands.json",
            repo / "build" / "compile_commands.json",
            repo / "compile_commands.json",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            cc_db = cand
            break
    if cc_db is None:
        return {
            "check": "compile_commands",
            "status": "skip",
            "reason": "compile_commands.json not found (configure CMake with default BuildPerformance.cmake)",
        }
    try:
        entries = json.loads(cc_db.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not entries:
            return {"check": "compile_commands", "status": "fail", "errors": [f"Empty or invalid {cc_db}"]}
    except (OSError, json.JSONDecodeError) as exc:
        return {"check": "compile_commands", "status": "fail", "errors": [f"Failed to parse {cc_db}: {exc}"]}

    result: Dict[str, Any] = {
        "check": "compile_commands",
        "status": "pass",
        "path": str(cc_db),
        "entries": len(entries),
        "errors": [],
    }
    if run_tidy and cpp_files:
        tidy = shutil.which("clang-tidy")
        if tidy:
            indexed = {str(Path(e["file"]).resolve()) for e in entries if isinstance(e, dict) and "file" in e}
            targets = [p for p in cpp_files if str(p.resolve()) in indexed]
            if targets:
                proc = subprocess.run(
                    [tidy, "-p", str(cc_db.parent), "--quiet", *(str(p) for p in targets)],
                    cwd=str(repo),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                result["clang_tidy_files"] = len(targets)
                if proc.returncode != 0:
                    result["status"] = "fail"
                    result["errors"] = [l for l in proc.stdout.splitlines() if l.strip()][:40]
        else:
            result["clang_tidy_note"] = "clang-tidy not installed"
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Lightweight changed-files static quality checker for CP2K.")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--base", help="Include files changed since <base>...HEAD")
    ap.add_argument("--build-dir", type=Path, help="Optional build directory containing compile_commands.json")
    ap.add_argument("--all-docs", action="store_true", help="Check all active documentation links & anchors")
    ap.add_argument("--lint", action="store_true", help="Opt-in: run ruff/shellcheck when installed")
    ap.add_argument("--clang-tidy", action="store_true", help="Opt-in: check compile_commands.json and run clang-tidy on modified C/C++")
    ap.add_argument("--json", action="store_true", help="Output machine-readable JSON")
    ap.add_argument("files", nargs="*", help="Explicit file paths (defaults to git-changed files)")
    args = ap.parse_args(argv)

    repo = args.repo.resolve()
    if args.files:
        paths = [((repo / f) if not Path(f).is_absolute() else Path(f)).resolve() for f in args.files]
        paths = [p for p in paths if p.is_file()]
    else:
        try:
            paths = _git_changed_files(repo, args.base)
        except RuntimeError as exc:
            if args.json:
                print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
            else:
                print(f"[FAIL] git_changed_files: {exc}", file=sys.stderr)
            return 2

    md_files = [p for p in paths if p.suffix == ".md"]
    if args.all_docs:
        for p in _discover_repo_docs(repo):
            if p not in md_files:
                md_files.append(p)
    py_files = [p for p in paths if p.suffix == ".py" or p.name == "cp2k-dev"]
    sh_files = [p for p in paths if p.suffix == ".sh"]
    src_files = [
        p
        for p in paths
        if "src" in p.relative_to(repo).parts[:1]
        and p.suffix in (".F", ".f90", ".c", ".h", ".cpp", ".hpp")
    ]
    cpp_files = [p for p in paths if p.suffix in (".c", ".cpp")]

    checks = [
        check_markdown_links(repo, md_files),
        check_python_files(repo, py_files, run_lint=args.lint),
        check_shell_files(repo, sh_files, run_lint=args.lint),
        check_cp2k_properties(repo, src_files),
    ]
    if args.clang_tidy:
        checks.append(
            check_compile_commands_and_tidy(repo, args.build_dir, cpp_files, run_tidy=True)
        )
    failed = any(c["status"] == "fail" for c in checks)

    if args.json:
        print(json.dumps({"ok": not failed, "checks": checks}, indent=2))
    else:
        for c in checks:
            st = c["status"].upper()
            extra = ""
            if "files_checked" in c:
                extra += f" ({c['files_checked']} files"
                if "tool" in c:
                    extra += f", {c['tool']}"
                extra += ")"
            elif "entries" in c:
                extra += f" ({c['entries']} entries in {c['path']}"
                if "clang_tidy_files" in c:
                    extra += f", clang-tidy: {c['clang_tidy_files']} files"
                elif "clang_tidy_note" in c:
                    extra += f", clang-tidy skipped: {c['clang_tidy_note']}"
                extra += ")"
            elif "reason" in c:
                extra += f" ({c['reason']})"
            print(f"[{st:4s}] {c['check']}{extra}")
            for err in c.get("errors", []):
                print(f"       {err}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
