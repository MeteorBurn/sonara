# Contributing to Sonara

This guide is for people who build Sonara from source or change it. How the code is organized is
described in [docs/architecture.md](docs/architecture.md). Coding agents follow [AGENTS.md](AGENTS.md).

This repository is a hard fork of `kkollsga/sonara` and develops on its own. Send changes for this code
here; a change does not have to fit the original project's layout.

## Prerequisites

- **Rust**, a current stable toolchain with `cargo` and `clippy`. The manifests declare no minimum
  version. Of the locked dependencies, the library's declare up to Rust 1.85, and the benchmark library
  used by the test and benchmark builds declares 1.86.
- **Python 3.11 or later** for the scripts in this repository. The built package supports 3.10 and later.
- **maturin** (1.9 or later, below 2.0) and **NumPy** (1.23 or later, below 3) in a virtual environment.

`hound`, the WAV reader, is a patched copy in `vendor/hound-3.5.1`. It is part of the repository, and the
root `Cargo.toml` selects it, so there is nothing to install. Do not replace it with the crates.io
release.

## Building

Run all commands from the repository root. The scripts look for `maturin` next to the Python interpreter
that runs them, so keep both in one virtual environment named `.venv`.

Windows, PowerShell:

```powershell
git clone https://github.com/MeteorBurn/sonara
cd sonara
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "maturin>=1.9,<2" "numpy>=1.23,<3"
maturin develop --release --locked
```

Linux and macOS:

```bash
git clone https://github.com/MeteorBurn/sonara
cd sonara
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "maturin>=1.9,<2" "numpy>=1.23,<3"
maturin develop --release --locked
```

`maturin develop` installs the package into the environment. The Python files are used in place. After a
change in Rust, build again; otherwise `import sonara` still runs the old code. The release build uses
full link-time optimization and takes much longer than `cargo check`.

Work on the core crate needs neither Python nor maturin:

```text
cargo check -p sonara
```

## Checks

The commands below assume that the virtual environment is active. There is no hosted CI in the
repository, so run the checks yourself and give their result in the pull request.

| When | Command |
|---|---|
| While editing Rust | `cargo check -p sonara` |
| A piece of logic is complete | `cargo test -p sonara --lib <filter>` |
| Edits touched code that runs in `sonara/` | `cargo test -p sonara --test same_values` |
| Fields, functions or signatures changed | the three commands below |
| The Python API or the bindings changed | build the bindings, then `python tests/python/test_<name>.py` |
| The change is ready | `python scripts/run_gate.py` |
| Documentation only | none |

A changed signature can break targets that the other checks do not compile:

```text
cargo check --workspace --all-targets
cargo check -p sonara --all-targets --features bench-internals
cargo check --manifest-path dev-docs/bench/scripts/bpm-grid/runner/Cargo.toml
```

### The gate

`scripts/run_gate.py` runs every mandatory check in this order and stops at the first failure:

1. `scripts/check_clippy.py`
2. `cargo test -p sonara`, which includes `same_values`
3. `maturin develop --release --locked`
4. `scripts/run_python_tests.py`

It prints one line per step and `GATE PASSED` or `GATE FAILED`. Run it once, after the last edit.

### Clippy

`scripts/check_clippy.py` runs Clippy on the core crate and fails on warnings that are not in
`scripts/clippy_known.txt`. That file counts older warnings per lint and file. Do not add entries. If you
fix a listed warning, remove it from the list. A newer Clippy can report lints that the list does not
know; if a warning is in code you did not touch, say so in the pull request.

### Python tests

The files in `tests/python/` are plain scripts, not pytest modules. `scripts/run_python_tests.py` runs
them all against the installed bindings; `--list` prints their names. To run one:

```text
python tests/python/test_similarity.py
```

A function named `test_...` runs only if the script calls it. Check that a new test is executed. A new
file must also be added to `STANDARD_TESTS` in the runner, which otherwise refuses to start.

### Unchanged values

`same_values` analyzes one synthetic signal in all three modes and compares every field with
`tests/reference_data/same_values.txt`. It allows for the rounding differences between processors and
nothing more. It does not know whether a value is right, only that it changed.

The reference was written on one machine. Run the test once before you edit anything. If it fails on an
unchanged checkout, report that with its output; do not commit a rewritten reference.

A refactoring must pass without touching the reference. If you meant to change values:

1. Run the test and read which fields differ. Only the intended ones may.
2. Rewrite the reference by running the test with `SONARA_BLESS` set.
3. Commit the reference with the change and explain it.

```powershell
$env:SONARA_BLESS = 1
cargo test -p sonara --test same_values
Remove-Item Env:SONARA_BLESS
```

```bash
SONARA_BLESS=1 cargo test -p sonara --test same_values
```

Any value of the variable turns rewriting on, `0` included. Unset it afterwards: while it is set the test
always passes. Do not use `--release`, whose last digits differ from the default test build.

## Rules for changes

### Formulas and parameters

Every formula, threshold and constant needs a published source: a standard, a paper on the method, or an
established implementation. Name it in a comment next to the code. If you port code, add its license to
[THIRD-PARTY.md](THIRD-PARTY.md).

Do not tune a method to a dataset or to your own music. Data may confirm a choice; it may not produce it.
State which data you used and for what. If a method performs worse than hoped, report that instead of
adjusting constants until the numbers improve.

If a value cannot be determined on a track, store `None` and keep the confidence. Do not return a guess.

### BPM, key and chords

A change to tempo, key or chord detection needs numbers from before and after, on labeled data. Give:

- the dataset, its size and where the labels come from;
- for tempo, the share of octave errors (double or half the true tempo) and the median error;
- for key, the share of correct keys, and preferably the relative, parallel and fifth errors;
- what got worse, not only what improved.

This example program reports tempo and key accuracy for a CSV file with the columns
`path,bpm_ref[,key_ref]`:

```text
cargo run --release -p sonara --example accuracy_eval -- labels.csv
```

### Result fields

A field that is added, renamed or removed has to be changed in all of these places:

| Where | What |
|---|---|
| `sonara/src/analyze/registry.rs` | the feature's row, the evidence and embedding lists, the names expected in tests |
| `sonara/src/analyze/track_analysis.rs` | the field and its description |
| `sonara/src/analyze/pipeline.rs` | computing and assigning the value |
| `sonara/src/analyze/augment.rs` | copying or recomputing it on a stored record |
| `sonara/src/analyze/config.rs` | the list of features in the documentation comment |
| `sonara-python/src/record_dict.rs` | writing the key and reading it back |
| `python/sonara/__init__.py`, `__init__.pyi`, `_result.py` | documentation, type stubs, printed summary |
| `sonara/tests`, `sonara/benches`, `sonara/examples`, `tests/python` | code that uses the field |
| `dev-docs/bench/scripts/bpm-grid/` | code that uses the field |
| `docs/` | [the field reference](docs/result-fields.md), the method page, the feature table in [the Python API](docs/python-api.md#modes), and the [consumer contract](docs/consumer-contract.md) |
| `docs/architecture.md` | the module map if a file was added, moved or removed; the diagram of what depends on the beats |
| `README.md`, `CHANGELOG.md` | where they mention the field; an entry for the change |

A feature that needs a spectrum joins the existing frame pass. Expensive features are opt-in: they run in
`full` mode or on request, never in `compact` or `playlist`. Before you change the meaning of a stored
field, read the [consumer contract](docs/consumer-contract.md).

### Dependencies

PyO3 and NumPy stay out of the `sonara` crate, and machine-learning runtimes stay out of its default
features. Symphonia is pinned to an exact version; do not loosen the pin as a side effect
of another change.

## Pull requests

- Keep one logical change per pull request.
- Say what changed and why, and which checks you ran.
- Update the test that covers the behavior you change. Do not weaken or delete a test to make it pass.
- Update the documentation in the same change. It describes the library as it is, not its history.
- Add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for a change that users can notice.
- Do not change version numbers: neither the package version nor the schema, similarity and fingerprint
  versions.
- Do not commit audio files or generated benchmark output.

Decisions that are expensive to reverse are recorded in [dev-docs/decisions](dev-docs/decisions/README.md). Read
the relevant record before you propose a change to one of them.
