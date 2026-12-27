#!/usr/bin/env python3
"""Run Sonara's canonical standard Python API suite on every platform."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
STANDARD_TESTS = (
    "test_api",
    "test_batch_errors",
    "test_camelot",
    "test_beatgrid",
    "test_structure",
    "test_bar_levels",
    "test_similarity",
    "test_psychoacoustics",
    "test_fingerprint",
    "test_loudness",
    "test_native_dynamics",
    "test_misc_features",
    "test_augment",
    "test_bindings",
    "test_toolbox_arguments",
)
# Needs the real tracks of scripts/tracks.json and librosa: run by hand.
HAND_RUN = {"test_toolbox"}
CONTRACT_FILES = ("CONTRIBUTING.md",)
RUNNER_PATH = "scripts/run_python_tests.py"


def check_contract() -> None:
    discovered = {
        path.stem for path in (ROOT / "tests" / "python").glob("test_*.py")
    }
    expected = set(STANDARD_TESTS) | HAND_RUN
    if discovered != expected:
        raise AssertionError(
            "standard Python suite drift: "
            f"missing={sorted(discovered - expected)}, "
            f"stale={sorted(expected - discovered)}"
        )
    for relative in CONTRACT_FILES:
        text = (ROOT / relative).read_text(encoding="utf-8")
        if RUNNER_PATH not in text:
            raise AssertionError(f"{relative} does not use {RUNNER_PATH!r}")

    # Local agent rules may not exist in a clean clone. A CLAUDE.md that
    # imports AGENTS.md (`@AGENTS.md`) inherits its runner rule instead of
    # repeating it.
    for relative in ("AGENTS.md", "CLAUDE.md"):
        path = ROOT / relative
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        if relative == "CLAUDE.md" and "@AGENTS.md" in text.split():
            continue
        if RUNNER_PATH not in text:
            raise AssertionError(f"{relative} does not use {RUNNER_PATH!r}")


def run_suite() -> None:
    env = os.environ.copy()
    # Windows hosted runners otherwise inherit a CP1252 console and can crash
    # while reporting perfectly valid Unicode test labels.
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    for name in STANDARD_TESTS:
        path = ROOT / "tests" / "python" / f"{name}.py"
        print(f"=== {name} ===", flush=True)
        code = subprocess.run([sys.executable, str(path)], cwd=ROOT, env=env).returncode
        if code:  # no traceback of our own: it would bury the one of the script
            sys.exit(code)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="print the test names")
    parser.add_argument(
        "--check-contract",
        action="store_true",
        help="validate suite discovery and workflow consumers without running tests",
    )
    args = parser.parse_args()
    if args.list:
        print("\n".join(STANDARD_TESTS))
        return 0
    check_contract()
    if not args.check_contract:
        run_suite()
    return 0


if __name__ == "__main__":
    sys.exit(main())
