"""One command for the delivery gate: every mandatory check, one verdict.

    .\\.venv\\Scripts\\python.exe scripts/run_gate.py

Runs, from the repo root and with the interpreter that launched it: clippy,
the core tests, the bindings build, the Python suites and, where it exists,
the local check of real tracks, whose report it prints. Prints one
line per step and a verdict; on the first failure it prints the tail of that
step's output and exits 1.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Not in git: it needs the owner's music
TRACKS = ROOT / "scripts" / "check_tracks.py"


def steps():
    python = sys.executable
    return [
        ("clippy", [python, "scripts/check_clippy.py"]),
        ("core tests", ["cargo", "test", "-p", "sonara"]),
        ("bindings build", [python, "scripts/build_bindings.py"]),
        ("python suites", [python, "scripts/run_python_tests.py"]),
        *([("real tracks", [python, str(TRACKS)])] if TRACKS.exists() else []),
    ]


def main():
    started = time.monotonic()
    for name, command in steps():
        t = time.monotonic()
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(f"{'ok  ' if run.returncode == 0 else 'FAIL'}  {name}  ({time.monotonic() - t:.0f} s)", flush=True)
        if run.returncode != 0:
            # stderr of cargo is compiler warnings, unless it did not compile or a test program crashed
            out, err = run.stdout.splitlines(), run.stderr.splitlines()
            print("\n".join(out[-40:] + err[-5:] if out else err[-40:]))
            print(f"GATE FAILED at: {name}")
            return 1
        if name == "real tracks":
            print(run.stdout, end="")
    print(f"GATE PASSED  ({time.monotonic() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
