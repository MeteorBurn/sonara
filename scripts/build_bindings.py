"""Build the Python bindings, unless the installed ones already come from this code.

    .\\.venv\\Scripts\\python.exe scripts/build_bindings.py

Cargo rebuilds when a file's date changes, as after a checkout. This compares the content of the
sources, so one round of edits is built once, whoever asks: the gate, the check of real tracks or
a person.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# What the last build was made from and what it produced
BUILT = ROOT / "target" / "bindings_built.json"
SOURCES = ("Cargo.toml", "Cargo.lock", "pyproject.toml", "sonara/Cargo.toml", "sonara/src", "sonara/models",
           "sonara-python/Cargo.toml", "sonara-python/src", "vendor")


def state():
    digest = hashlib.sha256(subprocess.run(["rustc", "-V"], check=True, cwd=ROOT, capture_output=True).stdout)
    for source in SOURCES:
        path = ROOT / source
        for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if file.is_file():
                digest.update(f"{file.relative_to(ROOT).as_posix()}\0".encode())
                digest.update(hashlib.sha256(file.read_bytes()).digest())
    modules = {file.name: [file.stat().st_size, file.stat().st_mtime_ns]
               for file in sorted((ROOT / "python" / "sonara").glob("_sonara*"))}
    return {"sources": digest.hexdigest(), "modules": modules}


def main():
    now = state()
    # a new environment has no package, whatever was built before
    installed = now["modules"] and importlib.util.find_spec("sonara")
    if installed and BUILT.exists() and json.loads(BUILT.read_text(encoding="utf-8")) == now:
        print("bindings are up to date")
        return 0
    maturin = [str(Path(sys.executable).parent / "maturin"), "develop", "--release", "--locked"]
    if subprocess.run(maturin, check=False, cwd=ROOT).returncode != 0:
        return 1
    # maturin leaves the debug symbols beside the module; they are not part of the package
    (ROOT / "python" / "sonara" / "sonara.pdb").unlink(missing_ok=True)
    # the sources as they were before the build: an edit made during it must be built again
    BUILT.parent.mkdir(exist_ok=True)
    BUILT.write_text(json.dumps({**state(), "sources": now["sources"]}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
