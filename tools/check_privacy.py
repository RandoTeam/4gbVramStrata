#!/usr/bin/env python3
"""Fail when the public tree carries personal paths, credentials, or private agent workflow.

This fork publishes a source tree that anyone can clone. Local workstation paths, agent
scratch directories, credentials, and internal workflow names must not reach it:

    python tools/check_privacy.py --check    # report violations, change nothing
    python tools/check_privacy.py            # same check

The check walks `git ls-files` and reads every tracked text file. It ignores the upstream
community result archives (bench/results/2026-09-*, -10-*, -11-*), which are historical
donor records rather than this fork's own evidence, and skips binary files.

Exit status is 1 with `file:line` diagnostics on any violation, 0 otherwise.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SELF = "tools/check_privacy.py"

# Upstream community records kept as history; they are not this fork's own text.
UPSTREAM = re.compile(r"^bench/results/2026-(09|10|11)-")

# Paths that must never be tracked (the local copies may still exist on disk).
ROOT_FILE_RULES = (
    ("local-only file is tracked", re.compile(r"^(?:AGENTS\.md|CLAUDE\.md)$")),
    ("local-only directory is tracked", re.compile(r"^(?:skills|\.local|\.opencode|\.gemini)/")),
    ("local run config is tracked", re.compile(r"^strata-[^/]*\.json$")),
    ("local run script is tracked", re.compile(r"^run-[^/]*\.sh$")),
)

# Personal paths, private workflow names, and credentials, searched in file contents.
CONTENT_RULES = (
    ("personal path", re.compile(r"/home/ilia")),
    ("personal path", re.compile(r"C:\\Users\\ilia")),           # C:\Users\ilia
    ("personal path", re.compile(r"C:\\\\Users\\\\ilia")),       # C:\\Users\\ilia in JSON
    ("personal path", re.compile(r"Документы/OpenCode")),
    ("personal path", re.compile(r"\\u0414\\u043e\\u043a\\u0443\\u043c\\u0435\\u043d\\u0442\\u044b/OpenCode")),
    ("agent scratch path", re.compile(r"\.gemini/antigravity")),
    ("agent scratch path", re.compile(r"antigravity")),
    ("internal workflow name", re.compile(r"opencode-go/")),
    ("internal workflow name", re.compile(r"deepseek-v4\.1-flash")),
    ("internal workflow name", re.compile(r"gpt-6-luna")),
    ("internal workflow name", re.compile(r"oh-my-opencode")),
    ("internal workflow name", re.compile(r"plannotator")),
    ("internal workflow name", re.compile(r"\.local/ROADMAP")),
    ("internal workflow name", re.compile(r"\.opencode/")),
    ("credential", re.compile(r"ghp_[A-Za-z0-9]{20,}")),
    ("credential", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("credential", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("credential", re.compile(r"sk-[A-Za-z0-9_-]{24,}")),
    ("credential", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("credential", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("credential", re.compile(r"AKIA[0-9A-Z]{16}")),
)


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def path_violation(path: str) -> str | None:
    if path == SELF:
        return None
    for reason, pattern in ROOT_FILE_RULES:
        if pattern.match(path):
            return reason
    if path.endswith(".log") and not path.startswith("bench/results/2026-"):
        return "log file is tracked"
    return None


def read_text(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if b"\0" in raw:
        return None  # binary
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None  # binary or unknown encoding


def content_violations(path: str, text: str) -> list[str]:
    if not any(pattern.search(text) for _, pattern in CONTENT_RULES):
        return []
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        for reason, pattern in CONTENT_RULES:
            if pattern.search(line):
                hits.append(f"{path}:{number}: {reason}: {line.strip()[:160]}")
    return hits


def main() -> int:
    violations = []
    scanned = 0
    for path in tracked_files():
        if path == SELF:
            continue
        if UPSTREAM.match(path):
            continue
        reason = path_violation(path)
        if reason is not None:
            violations.append(f"{path}: {reason}")
            continue
        text = read_text(ROOT / path)
        if text is None:
            continue
        scanned += 1
        violations.extend(content_violations(path, text))

    if violations:
        print("privacy check failed:")
        for item in violations:
            print(f"  {item}")
        return 1
    print(f"privacy check clean ({scanned} files scanned)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
