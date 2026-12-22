"""One command for the delivery gate: every mandatory check, one verdict.

    .\\.venv\\Scripts\\python.exe scripts/run_gate.py

Runs, from the repo root and with the interpreter that launched it: clippy,
the core tests, the bindings build and the Python suites. Prints one
line per step and a verdict; on the first failure it prints the tail of that
step's output and exits 1.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(sys.executable).parent


def steps():
    python = sys.executable
    return [
        ("clippy", [python, "scripts/check_clippy.py"]),
        ("core tests", ["cargo", "test", "-p", "sonara"]),
        ("bindings build", [str(SCRIPTS / "maturin"), "develop", "--release", "--locked"]),
        ("python suites", [python, "scripts/run_python_tests.py"]),
    ]


def main():
    started = time.monotonic()
    for name, command in steps():
        t = time.monotonic()
        run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(f"{'ok  ' if run.returncode == 0 else 'FAIL'}  {name}  ({time.monotonic() - t:.0f} s)", flush=True)
        if run.returncode != 0:
            print("\n".join((run.stdout + run.stderr).splitlines()[-40:]))
            print(f"GATE FAILED at: {name}")
            return 1
        if name == "bindings build":
            # maturin leaves the debug symbols beside the module; they are not part of the package
            (ROOT / "python" / "sonara" / "sonara.pdb").unlink(missing_ok=True)
    print(f"GATE PASSED  ({time.monotonic() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
