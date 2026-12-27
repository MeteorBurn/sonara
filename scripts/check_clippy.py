"""Clippy on the core crate and the bindings: fails on a warning that is not in the known list.

    .\\.venv\\Scripts\\python.exe scripts/check_clippy.py            check
    .\\.venv\\Scripts\\python.exe scripts/check_clippy.py --update   rewrite the list

`clippy_known.txt` holds the warnings each crate had when it came under the check,
counted per lint and file. Take entries out as they are fixed; do not add any.
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KNOWN = Path(__file__).with_name("clippy_known.txt")


def warnings():
    run = subprocess.run(
        ["cargo", "clippy", "-p", "sonara", "-p", "sonara-python", "--all-targets", "--message-format=json"],
        check=False, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    found = {}
    for line in run.stdout.splitlines():
        entry = json.loads(line) if line.startswith("{") else {}
        message = entry.get("message")
        if entry.get("reason") != "compiler-message":
            continue
        if message["level"] == "error":
            sys.exit(message["rendered"])
        if not message["code"]:
            continue
        span = next(s for s in message["spans"] if s["is_primary"])
        file = span["file_name"].replace("\\", "/")
        if file.startswith(("sonara/", "sonara-python/")):  # not the vendored crates
            # the library and its test build report the same place twice
            found[message["code"]["code"], file, span["line_start"], span["column_start"]] = message["rendered"]
    if run.returncode != 0:
        sys.exit(run.stderr[-3000:])
    return found


def main():
    found = warnings()
    counts = Counter((lint, file) for lint, file, _, _ in found)
    if "--update" in sys.argv:
        KNOWN.write_text("".join(f"{n} {lint} {file}\n" for (lint, file), n in sorted(counts.items())), encoding="utf-8", newline="\n")
        return 0
    known = Counter()
    for line in KNOWN.read_text(encoding="utf-8").splitlines():
        n, lint, file = line.split()
        known[lint, file] = int(n)
    new = counts - known
    for place, rendered in found.items():
        if place[:2] in new:
            print(rendered)
    print(f"clippy: {sum(new.values())} new, {sum(counts.values())} in all")
    return 1 if new else 0


if __name__ == "__main__":
    sys.exit(main())
