# Sonara project instructions

Sonara is the MeteorBurn fork of `kkollsga/sonara`: a Rust MIR library with a fused track analyzer (`sonara/`) and PyO3/Maturin bindings (`sonara-python/`, `python/sonara/`, `import sonara`). It is a hard fork; upstream layout and merges do not constrain it.

This is the only root instruction file (read by Claude Code, Codex, and other agents). Never create `CLAUDE.md` or nested instruction files. Keep the `## graphify` section verbatim at the end of this file. Paths marked *(local)* are outside git and exist only on the owner's machine; if one you need is missing, name the gap and leave the dependent conclusion unverified.

## Boundaries

- **Git:** branches, commits, pushes, and PRs only on explicit request, even when a skill's steps include them. An owner-approved multi-step task may get one local commit per step; pushing always requires its own request. Never force-push `origin` or push to `upstream`.
- **Publishing:** never publish this fork to crates.io or PyPI.
- **Versions:** change package version only during a release (`sonara/Cargo.toml`, `sonara-python/Cargo.toml`, `pyproject.toml` together). Leave schema, embedding, and similarity version constants untouched and do not propose changing them.
- **Never commit** audio, generated benchmark output, sealed labels, `docs/`, `openspec/`, or local scripts under `bench/`. Never add local `bench/` scripts to `.gitignore` (local exclusions live in `.git/info/exclude`). Never create `locals/`.
- **Cancelled work:** never restore commits `fdbe9e5`, `79ae2ba`, `9f8c904`, or `e820632`.

## Start of a task

1. Run `git status --short` and preserve unrelated work.
2. For codebase questions, query `graphify` before searching or reading raw files (see [Code navigation](#code-navigation) and [graphify](#graphify)).
3. Before editing code, load `andrej-karpathy-skills:karpathy-guidelines`; for `.rs` files also load `rust-skills` (both lead and sub-agents).
4. Consult `GLOSSARY.md`, `docs/adr/README.md` *(local)*, and `docs/technical/INDEX.md` *(local)* **on demand** when the task touches domain naming, formulas/contracts, or code that looks unusual. A newer decision wins over an older one.

If UTF-8 text looks corrupted in the console, check its codepoints before editing it.

## Where things live

| Need | Location |
| --- | --- |
| Build & install setup | `README.md` (during dev, rebuild bindings with `scripts/build_bindings.py`, not raw `maturin`) |
| Lasting architectural decisions | `docs/adr/README.md` *(local)* |
| Project terminology | `GLOSSARY.md` |
| Active plans & current specs | `openspec/changes/`, `openspec/specs/` *(local)* |
| Technical reference (formulas, decisions, invariants, questions) | `docs/technical/INDEX.md` *(local)* — pull on demand |
| New descriptor, `Result fields` checklist, research & skill adapters | `docs/workflows/` *(local)* (`descriptor.md`, `research.md`, `issue-tracker.md`, `domain.md`) |
| Python user documentation | `docs/user/README.md` *(local)* (rules in `docs/user/CONVENTIONS.md`) |
| Ideas, research, experiments | `docs/IDEAS.md`, `docs/research/`, `bench/<topic>/` *(local)* |
| Historical archive | `docs/archive/` *(local)* — **read-only history; never treat as active rules** |

Search ignored local trees (`docs/`, `openspec/`) with `rg --no-ignore`.

## Checks

**Name the edit that could change the outcome before every build or test run.** Finish a group of edits, then check once. Never run the full gate or `check_tracks.py` when Track analysis and Toolbox function values could not have changed.

| Change class | Required check | Gate / `check_tracks.py`? |
| --- | --- | --- |
| Docs, instructions, `openspec/`, `docs/` | None (run the 4 checks in `docs/technical/CONVENTIONS.md` only if you edited `docs/technical/`) | **No** |
| Comment-only / doc-comment edits in `.rs` | `cargo check -p sonara` | **No** |
| Tests, scripts, examples, benches, or Python-only edits that cannot change Track analysis / Toolbox values | Affected test(s) (`cargo test ...` or `.\.venv\Scripts\python.exe tests/python/test_<name>.py`) + `scripts/check_clippy.py` (if `.rs`). Optional fast gate: `.\.venv\Scripts\python.exe scripts/run_gate.py --no-tracks` | **No** |
| Executable code that can change Track analysis or Toolbox values (`sonara/src/`, `sonara-python/src/`, `Cargo.toml`, `Cargo.lock`) | While editing: `cargo check -p sonara` and targeted `cargo test -p sonara --lib <filter>`. Once per finished group: `.\.venv\Scripts\python.exe scripts/check_tracks.py` *(local)*. Once when the whole task is ready: `.\.venv\Scripts\python.exe scripts/run_gate.py` | **Yes (once at the end)** |
| Tempo, beats, beat grid, or onset envelopes changed | Also, once per group: `cargo test -p sonara --test bpm_accuracy -- --ignored --nocapture` | Yes (with above) |
| Fields, public API, or signatures changed | Also: `cargo check --workspace --all-targets`, `cargo check -p sonara --all-targets --features bench-internals`, `cargo check --manifest-path bench/bpm-grid/runner/Cargo.toml` | Yes (with above) |

- **Bindings:** rebuild with `.\.venv\Scripts\python.exe scripts/build_bindings.py` (skips build when Rust sources are unchanged; do not call `maturin` directly).
- **`check_tracks.py`:** compares 20 real tracks, 3 modes, and similarity against `scripts/tracks.json`. A refactor moves nothing. Otherwise report which fields moved, on how many tracks, and by how much; run `--save` only after owner approval.
- **`bench/tracks-1000/check.py` *(local)*:** on-demand, non-gating Track analysis check on 1000 real tracks (`full`, `compact`, `playlist`, similarity, and 1-run speed with a `±5%` band) against `bench/tracks-1000/snapshot.jsonl.gz`. Informational only (never blocks commits/pushes; not part of the gate); run `--save` / `--save-speed` only after owner approval.
- **Tests & Clippy:** Rust unit tests sit at the bottom of their module. Files in `tests/python/` are plain scripts (not pytest); register new files in `scripts/run_python_tests.py` (`STANDARD_TESTS`) and new public functions in `tests/python/test_bindings.py`. Never add warnings to `scripts/clippy_known.txt`; remove ones you fix.
- **Speed & independent references:** benchmark with `bench/refactor-tools/speed/compare.ps1` *(local)*. Local references: `audio-python` (`C:\Utils\tools\audio`), Essentia (`essentia_streaming_extractor_music`), `ffmpeg`/`ffprobe`, and `audio-python bench/native-dynamics/verify.py {ebu|itu|tracks}`.

## Before a commit

- **Docs, instructions, or comment-only `.rs` edits:** verify `git status --short` has no unexpected tracked changes. No `ponytail-review`, `build_bindings.py`, or `check_tracks.py` required.
- **Executable code edits:**
  1. Run `ponytail:ponytail-review` on the diff after the last edit and resolve findings.
  2. For `.rs` files, run `.\.venv\Scripts\python.exe scripts/check_clippy.py` (covered if the gate just passed).
  3. For value-affecting Rust edits (`sonara/src/`, `sonara-python/src/` outside `#[cfg(test)]`), run `.\.venv\Scripts\python.exe scripts/check_tracks.py` after the last edit and report any moved fields.
  4. Verify `git status --short` for unexpected tracked changes.

In Claude Code, `.claude/hooks/commit_guard.py` enforces these exact rules on `git commit` (skipping comment-only edits, requiring `rust-skills` + `ponytail-review` for test/example `.rs` edits, and additionally requiring `check_tracks.py` only for value-affecting Rust edits). Codex has no hook: follow the steps manually.

In your final report, summarize passed checks in one line; name a check explicitly only if it failed or was skipped, and why.

## Descriptors and engineering contracts

- **Formulas and parameters:** published source (standard, paper, or established implementation) by default. Fitting to data (including the owner's tracks) is allowed when no published solution exists, it misses the bar, or the owner asks, under 4 rules (see `docs/adr/0002-formulas-derived-from-models.md`): (1) bar written before first measurement, (2) never fitted silently or during refactoring, (3) fit/check split covering unseen tracks/genres and variant count reported, (4) origin recorded in code and report.
- **Abstention & removed descriptors:** `None` with confidence = undecidable (keep confidence); `None` without confidence = not requested or undefined. Removed descriptors are listed in `sonara/src/analyze/registry.rs` — never leave always-`None` placeholders.
- **Real tracks vs synthetic signals:** synthetic signals prove only that code executes, never DSP correctness (except standard reference test signals for loudness, sharpness, roughness). Judge DSP, tempo, key, and chords on real tracks (`check_tracks.py`, not GiantSteps/RWC). Avoid static ACF score-ratio tempo rules (regress House/Techno).
- **Adding/changing a descriptor or result field:** follow `docs/workflows/descriptor.md` *(local)* (includes the full `Result fields` checklist).
- **Core contracts:** `Float = f32` with explicit sample rate; reuse fused `analyze/frame_pass.rs`; keep PyO3/NumPy out of `sonara` and ML runtimes out of default features; opt-in families (`beatgrid`, `hpss`, etc.) run only in `full` or explicit `features=[...]` with no leaked dependencies; `augment_analysis` uses `feature_dependencies()` and refuses other schema versions; wheels target abi3 `cp310`, tooling needs Python ≥ 3.11; `symphonia =0.6.1`, native WAV reader (`native-wav` default feature); update `BUILD-METADATA.md` only on release.

## Lead and sub-agents

- Main session orchestrates: plans, delegates multi-file research/implementation/tests/measurements to sub-agents with non-overlapping file ownership, verifies the full diff and checks itself, and runs `ponytail:ponytail-review` before commit. Sub-agents never delegate further, never commit, never run the gate, and never build/import `sonara` while the lead rebuilds bindings.
- Every code-editing brief names owned/forbidden files, acceptance criteria, `andrej-karpathy-skills:karpathy-guidelines` (plus `rust-skills` for `.rs`), and the `graphify` rule. Research completes and is verified at its sources before implementation starts.

## Skills and workflow

Mandatory project stack: `openspec`, `mattpocock-skills`, `karpathy-guidelines`, `rust-skills`, `ponytail`, `graphify`. Use the planned flow for non-trivial changes; make small clear edits directly.

| Step | Skill | Output |
| --- | --- | --- |
| Settle idea & terms | `/grill-with-docs` (owner) | `GLOSSARY.md`, `docs/adr/` *(local)* |
| Plan | `openspec-propose` | `openspec/changes/<name>/` (rules in `openspec/config.yaml`) |
| Implement (on request) | `openspec-apply-change` | code, checked tasks in `tasks.md` |
| Spec review | `mattpocock-skills:code-review` (with change folder as spec) | findings resolved |
| Archive (on request) | `openspec-archive-change` | `openspec/specs/` |

- **Issue tracker:** OpenSpec changes are the tracker. Before a Matt Pocock skill publishes, fetches, or closes a spec/ticket, read `docs/workflows/issue-tracker.md` *(local)*.
- **Domain docs:** single context. Before writing a term or ADR, read `docs/workflows/domain.md` *(local)*.
- **Research & user docs:** follow `docs/workflows/research.md` *(local)* for research briefs and `docs/user/CONVENTIONS.md` *(local)* when editing `docs/user/`.
- **Technical docs:** `docs/technical/` *(local)* is a pull-on-demand reference (`INDEX.md`, `CHANGE_SAFETY.md` for value/formula changes). Update a technical doc only when a change alters behavior, formulas, contracts, or invariants — not on comments, tests, or value-preserving refactors.

## Code navigation

Keep `## graphify` verbatim at the very end of this file (its installer refreshes it in place). Local notes:

- **Call:** `graphify <command>` from repo root (`C:\Utils\tools\graphify\bin` on PATH). If missing, search sources directly.
- **Not in graph:** `tests/`, `sonara/tests/`, `bench/`, `docs/`. Search directly and skip `graphify tests`.
- **Ambiguous name:** exit code 3 lists candidates; rerun as `FILE:NAME`.
- **Do not** install/upgrade graphify or run `/graphify .` (code-only graph; use `graphify update .` after code edits).

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

When the user types `/graphify`, use the installed graphify skill or instructions before doing anything else.

Rules:
- When graphify-out/graph.json exists, use the graph before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. For a precise structural lookup, run a terse `file:line` command — `graphify def NAME`, `graphify callers NAME` / `graphify callees NAME` (add `--depth 3` for callers of callers), `graphify chain FROM TO`, `graphify importers FILE`, `graphify tests NAME`, or `graphify outline FILE`; `callers` already cross-checks with rg, so do not grep again to confirm. Use `graphify query "<question>"` for a broad question about how a feature spans files. Read raw files only for the lines these commands point to. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- Dirty graphify-out/ files are expected after hooks or incremental updates; dirty graph files are not a reason to skip graphify. Only skip graphify if the task is about stale or incorrect graph output, or the user explicitly says not to use it.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
