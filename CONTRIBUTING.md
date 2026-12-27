# Contributing to Sonara

This guide is for people who build Sonara from source or change it. Coding agents follow [AGENTS.md](AGENTS.md).

This repository is a hard fork of `kkollsga/sonara` and develops on its own. Send changes for this code
here; a change does not have to fit the original project's layout.

## Prerequisites

- **Rust**, a current stable toolchain with `cargo` and `clippy`. The manifests declare no minimum
  version. Of the locked dependencies, the library's declare up to Rust 1.87.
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
| Edits touched code that computes values | compare real tracks before and after: [Values on real music](#values-on-real-music) |
| Edits touched tempo, beats or the grid | `cargo test -p sonara --test bpm_accuracy -- --ignored` |
| Fields, functions or signatures changed | the three commands below |
| The Python API or the bindings changed | build the bindings, then `python tests/python/test_<name>.py` |
| The change is ready | `python scripts/run_gate.py` |
| Documentation only | none |

A changed signature can break targets that the other checks do not compile:

```text
cargo check --workspace --all-targets
cargo check -p sonara --all-targets --features bench-internals
cargo check --manifest-path bench/bpm-grid/runner/Cargo.toml
```

### The gate

`scripts/run_gate.py` runs every mandatory check in this order and stops at the first failure:

1. `scripts/check_clippy.py`
2. `cargo test -p sonara`
3. `scripts/build_bindings.py`, which runs `maturin develop --release --locked` only if the sources changed since the last build
4. `scripts/run_python_tests.py`
5. `scripts/check_tracks.py`, where this local script exists: it compares real tracks with a stored snapshot

It prints one line per step and `GATE PASSED` or `GATE FAILED`. Run it once, after the last edit.

### Clippy

`scripts/check_clippy.py` runs Clippy on the core crate and the bindings and fails on warnings that are not in
`scripts/clippy_known.txt`. That file counts, per lint and file, the warnings each crate had when it came under the check. Do not add entries. If you
fix a listed warning, remove it from the list. A newer Clippy can report lints that the list does not
know; if a warning is in code you did not touch, say so in the pull request.

Do not apply Clippy's proposals to numeric code without comparing [values on real music](#values-on-real-music):
some of them change a result, for example for `NaN`.

### Python tests

The files in `tests/python/` are plain scripts, not pytest modules. `scripts/run_python_tests.py` runs
them against the installed bindings, except those named in its `HAND_RUN`; `--list` prints their names.
To run one:

```text
python tests/python/test_similarity.py
```

A function named `test_...` runs only if the script calls it. Check that a new test is executed. A new
file must also be added to `STANDARD_TESTS` in the runner, which otherwise refuses to start.
`test_bindings.py` fails when no script names a public function; add a line to its table for a new one.

Two tests show whether the toolbox functions work on real tracks. They judge no value and are run by hand, because the
tracks and librosa are not in git: `tests/python/test_toolbox.py`, and `sonara/tests/toolbox.rs` for the Rust functions
without a Python binding.

### Values on real music

The tests use synthetic signals, except the two toolbox tests above and `bpm_accuracy`, which holds the onset
envelopes of 13 real tracks. Synthetic signals show that the code works, not that a value is right, and a result on them is no
reason to change an algorithm.

If you touch code that computes values, analyze some real tracks before and after the change, in `full`
mode, and compare every field. A refactoring moves nothing. For an intended change, list in the pull
request which fields moved, on how many tracks and by how much.

## Rules for changes

### Formulas and parameters

Every formula, threshold and constant needs a published source: a standard, a paper on the method, or an
established implementation. Name it in a comment next to the code. If you port code, add its license to
[THIRD-PARTY.md](THIRD-PARTY.md).

Do not tune a method to a dataset or to your own music. Data may confirm a choice; it may not produce it.
State which data you used and for what. If a method performs worse than hoped, report that instead of
adjusting constants until the numbers improve.

One exception: a formula may be derived from a trained model when all of this holds:

- no published formula exists;
- the result is a short, readable formula with fixed constants, not a hidden model;
- it was derived on varied music, not on one library;
- it passed a bar written down beforehand, on human ratings and on tracks unseen during derivation;
- the model's license permits it;
- the field's description names its origin.

If a value cannot be determined on a track, store `None` and keep the confidence. Do not return a guess.

### BPM, key and chords

A change to tempo, key or chord detection needs numbers from before and after, on real tracks whose tempo, key or chords you
are sure of. Synthetic signals do not count. Give:

- the tracks, how many, and where the right values come from;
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
| `bench/bpm-grid/` | code that uses the field |
| `README.md`, `CHANGELOG.md` | where they mention the field; an entry for the change |

A feature that needs a spectrum joins the existing frame pass. Expensive features are opt-in: they run in
`full` mode or on request, never in `compact` or `playlist`.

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
