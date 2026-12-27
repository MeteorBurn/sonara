# Sonara project instructions

Sonara is the MeteorBurn fork of `kkollsga/sonara`: a Rust MIR library with a fused track analyzer (`sonara/`) and PyO3/Maturin bindings (`sonara-python/`, `python/sonara/`, `import sonara`). It is a hard fork: upstream layout and merges do not constrain it.

This file serves every agent: Claude Code and Codex both read it directly. It is the only instruction file: do not create a `CLAUDE.md`, because Claude Code would then read that instead, and no skill or installer may add nested instruction files. The one exception is the `## graphify` section below, which graphify's installer writes. Paths marked *(local)* are not in git and exist only on the owner's machines. If one you need is missing, name the gap and leave the conclusion that depends on it unverified.

## Start of a task

1. Run `git status --short` and read the relevant diff. Preserve work that is not yours.
2. Before changing code, read `GLOSSARY.md`, the ADRs in `docs/adr/` *(local)* that touch the area, and `docs/agents/technical/INDEX.md` *(local)* and take the route of the task: see [Technical documentation](#technical-documentation). New plans and decisions go where [Agent skills](#agent-skills) says, and a newer decision wins over an older one.
3. For a code question, use graphify before searching the sources: see [Code navigation](#code-navigation) and [graphify](#graphify).
4. Before any code edit, load `andrej-karpathy-skills:karpathy-guidelines`; for `.rs` files also `rust-skills`. This holds for the lead and for every sub-agent.

If UTF-8 text looks corrupted in the console, check its codepoints before editing it.

## Boundaries

- **Git:** branches, commits, pushes and PRs only on explicit request, even when a skill's steps include them. A task the owner approved as a series of steps may get one local commit per step; pushing always needs its own request. Never force-push `origin` or push to `upstream`.
- **Publishing:** never publish this fork to crates.io or PyPI.
- **Versions:** the package version changes only during a release, in `sonara/Cargo.toml`, `sonara-python/Cargo.toml` and `pyproject.toml` together. Leave the schema, embedding and similarity version constants as they are, and do not propose changing them.
- **Never commit** audio, generated benchmark output, sealed labels, or the untracked scripts under `bench/`. Those scripts stay untracked; do not add them to `.gitignore`.
- **Cancelled work:** never restore commits `fdbe9e5`, `79ae2ba`, `9f8c904` or `e820632`.

## Descriptors

- **Formulas and parameters:** by default they come from a published source (a standard, a paper on the method, an established implementation) when one exists and meets the bar. Fitting to data, the owner's tracks included, is allowed when no published solution exists, when it misses the bar, or when the owner asks for it. A fit keeps these conditions:
  1. The bar is written down before the first measurement.
  2. No constant is fitted silently: not inside a refactoring and not without the owner's consent.
  3. The data is split into a part for fitting and a part for checking; the checking part covers tracks and genres the fit did not see, and the report names how many variants were tried.
  4. The code and the report say where each number comes from: the literature, or a fit, on which data and checked on what.
- **Removed descriptors** are listed in `sonara/src/analyze/registry.rs` under "Removed, waiting for a verified formula". One returns only with a verified formula or the owner's own labels. Do not leave always-`None` fields for them.
- **`None` next to a confidence means the measurement was undecidable** on this track: on abstention keep the confidence and store `None`. `None` without a confidence means the feature was not requested or the property is undefined on the track.
- **Synthetic signals show only that code works.** They never show that DSP is right, and a result on them is no reason to change an algorithm. Correctness and every change of a value are judged on real tracks, toolbox functions included. The one exception is a signal that a standard itself defines as its reference: loudness against the test signals of its standard, sharpness and roughness against the sounds that define 1 acum and 1 asper.
- **BPM, key and chords:** a change needs before/after numbers on real tracks (`check_tracks.py`), not on GiantSteps or RWC. For tempo, avoid static ACF score-ratio rules: they regress House and Techno.
- **New descriptor:** follow `docs/agents/descriptor-workflow.md` *(local)*.

### Result fields

A field that is added, renamed or removed changes in every row below. Then run `check_tracks.py`, which must list exactly the fields you changed, and record the outcome in the plan of the change. The change is complete when each row is updated or does not apply.

| Where | What |
| --- | --- |
| `sonara/src/analyze/registry.rs` | the feature's row, the evidence and embedding lists, the names expected in tests |
| `sonara/src/analyze/track_analysis.rs` | the field and its description |
| `sonara/src/analyze/pipeline.rs` | computing and assigning the value |
| `sonara/src/analyze/augment.rs` | copying or recomputing it on a stored record |
| `sonara/src/analyze/config.rs` | the list of features in the documentation comment |
| `sonara-python/src/record_dict.rs` | writing the key and reading it back |
| `python/sonara/__init__.py`, `__init__.pyi`, `_result.py` | documentation, type stubs, printed summary |
| `sonara/tests`, `sonara/benches`, `sonara/examples`, `tests/python`, `bench/bpm-grid/` | code that uses the field |
| `README.md`, `CHANGELOG.md` | where they mention the field; an entry for the change |

## Engineering contracts

- **DSP in `sonara/`:** use `Float = f32` and pass the sample rate explicitly. A feature that needs a spectrum reuses the fused frame pass (`analyze/frame_pass.rs`, called from `analyze_signal_inner`).
- **Crate boundary:** PyO3 and NumPy stay out of the core crate, ML runtimes out of its default features.
- **Modes:** opt-in families such as `beatgrid` and `hpss` run in `full` mode or through `features=[...]`. `compact` and `playlist` never enable them. A result holds what was requested, without leaked dependencies.
- **Stored results:** additive fields use per-feature freshness: `feature_dependencies()` says what a missing feature needs, and `augment_analysis` adds it to a stored record but refuses a record from another schema version.
- **Packaging:** wheels target abi3 `cp310`; repo tooling needs Python ≥ 3.11. Symphonia is pinned to `=0.6.1`, Hound is a patched vendored copy. Update `BUILD-METADATA.md` only for a published fork release.
- **Where files go:** the library description in `README.md`, shipped changes in `CHANGELOG.md`. Unsettled ideas and backlog go to `docs/IDEAS.md`, plans and decisions where [Agent skills](#agent-skills) says, research to `docs/research/`. `docs/` and `openspec/` are not in git and are never committed: a normal search skips them, use `rg --no-ignore`. Measurement scripts go to `bench/<topic>/`. Never create `locals/`.

### User documentation

The user documentation is in `docs/agents/user/` *(local)*, entry point `README.md`. It covers the Python package. Add pages only when the owner asks for them.

English only. It describes the library as it is now, without history or plans, and changes together with the behavior it describes. Each kind of fact has one main page; the others link to it.

Take every statement from the code and run the Python examples you change. Headings are link targets: search for links before renaming one. No speed or accuracy figures without a source in git, no local paths, no names of projects that use Sonara, no advice on which grid mode suits which music.


## Checks

**Name the edit that could change the outcome before every build or test run.** If there is none, reuse the last result or the bindings already built. Finish a group of edits, then check the group once.

| When | Check |
| --- | --- |
| Docs and instructions | No build and no tests |
| Only comments in `.rs` files | `cargo check -p sonara` |
| Rust, while editing | `cargo check -p sonara`; when a piece of logic is complete, `cargo test -p sonara --lib <filter>` |
| Finished edits that can change a value, in any file | Once per group: `.\.venv\Scripts\python.exe scripts/check_tracks.py` *(local)*. It builds the bindings if the code changed and compares every descriptor of 20 real tracks, the three modes and the similarity distances with `scripts/tracks.json` |
| Finished edits that touch tempo, beats, the grid or the onset envelopes | Also, once per group: `cargo test -p sonara --test bpm_accuracy -- --ignored --nocapture`, the BPM of 13 real tracks against other programs. Neither the gate nor the commit hook runs it |
| Fields, API or signatures changed | Also `cargo check --workspace --all-targets`, `cargo check -p sonara --all-targets --features bench-internals`, and `cargo check --manifest-path bench/bpm-grid/runner/Cargo.toml`: the gate does not compile the last two |
| Python API or bindings, while iterating | The affected file in `tests/python/`, run as a plain script |
| Python must run changed Rust before the gate | `.\.venv\Scripts\python.exe scripts/build_bindings.py`, once for the finished group of edits. It does nothing while the sources are those of the last build, and the gate and `check_tracks.py` reuse that build. Do not call `maturin` directly |
| **The whole task is ready** | **The gate, once:** `.\.venv\Scripts\python.exe scripts/run_gate.py`. It runs clippy, the core tests, the bindings build, the Python suites and `check_tracks.py` |

- **One gate per task.** Run it after the last edit of a task that changes computed values, the API, bindings, dependencies or code structure, or when the owner asks for it. Between the steps of a series, check each step with its diff, `cargo check`, the targeted tests and `check_tracks.py`; a step commit does not need the gate.
- **`check_tracks.py`** only reports a moved value. It fails, and the gate with it, when the bindings do not build, the snapshot is missing or a track cannot be analyzed. A refactor moves nothing. After any other edit tell the owner which fields moved, on how many tracks and by how much; `--save` makes the new values the snapshot and runs only after the owner accepts them. The script and `tracks.json` stay out of git: the snapshot names the owner's tracks.
- **Tests:** unit tests sit at the bottom of their module. Files in `tests/python/` run as plain scripts: a pytest-style function without a driver silently runs nothing. `scripts/run_python_tests.py` runs that set alone: add a new file to its `STANDARD_TESTS`, and a new public function to the table of `test_bindings.py`.
- **Clippy:** `scripts/clippy_known.txt` counts the warnings each crate had when it came under the check. Add no entry; remove one you fixed.
- **Analysis speed:** benchmark the Rust runner on real files with `bench/refactor-tools/speed/compare.ps1` *(local)*.
- **Independent references** on the owner's machine: `audio-python` from `C:\Utils\tools\audio` (librosa, pyloudnorm), the Essentia executables (mainly `essentia_streaming_extractor_music`), `ffmpeg` and `ffprobe` on PATH. For native dynamics run `audio-python bench/native-dynamics/verify.py ebu` with bindings built; `itu` covers BS.2217, `tracks` regenerates the 30-track report.

## Before a commit

1. Run the `ponytail:ponytail-review` skill on the diff, after the last edit, and resolve its findings. The size of the change does not matter.
2. For `.rs` files run `.\.venv\Scripts\python.exe scripts/check_clippy.py`: no new warnings. A gate that has just passed covers it.
3. Check for unexpected tracked changes.

In Claude Code the hook `.claude/hooks/commit_guard.py` refuses a commit of Rust code without `rust-skills`, the review and a run of `check_tracks.py`, the last two after the last `.rs` edit. It reads the working tree, not the commit: any changed or new `.rs` file outside the untracked `bench/` scripts asks for all three, a comment-only edit included, and it sees that the review and the check ran, not what they found. Codex has no such hook: follow the steps yourself.

In the report, give passed mandatory checks in one line; name a check only when it failed or was skipped, and say why.

## Lead and sub-agents

- The main session is the lead, an orchestrator: it plans, hands the work to sub-agents with the context and the skills they need, verifies the result and answers for it. A sub-agent carries out its own brief and never delegates further.
- The lead makes a small clear edit itself; it hands over work that spans several files or needs its own reading.
- Delegate research, implementation, tests and measurements. Parallel agents work within one task on files that do not overlap; steps that share files run one after another.
- Order: research, the lead's check of the report against its sources, written definition and acceptance rules, implementation. Implementation never starts while its research is running.
- A brief states the goal, context, files it owns and must not touch, the rules from this file that apply, the skills to load (for code edits `andrej-karpathy-skills:karpathy-guidelines`, for `.rs` files also `rust-skills`), the done criterion and a time limit. It forbids commits, background jobs and the gate. While the lead rebuilds the bindings, no sub-agent builds or imports `sonara`.
- A report is a claim. Read the whole diff, check key facts at the source and run the required checks yourself. Send findings back to the sub-agent. Before calling the work ready to commit, the lead runs `ponytail:ponytail-review` itself. For a large change also get a review from a fresh sub-agent that receives the code and the specification, not your conclusions.

## Code navigation

The last section, `## graphify`, is graphify's own text. Keep it verbatim and always at the end of this file: its installer finds it by the heading and refreshes it in place. Local notes belong here:

- **How to call it:** run `graphify <command>` from the repo root. The program is shared by several projects and lives in `C:\Utils\tools\graphify`, its `bin` is on PATH. If the program or the graph is missing, search the sources directly.
- **Not in the graph:** `tests/`, `sonara/tests/`, `bench/`, `docs/` and `vendor/`. Search them directly and skip `graphify tests`: it always reports none here.
- **Ambiguous name:** exit code 3 lists the candidates; repeat it as `FILE:NAME`.
- **Installation:** do not install or upgrade graphify, and skip the skill's interpreter detection. Do not run the skill's full build (`/graphify .`): the graph is code-only, and that build may call a model.

## Technical documentation

`docs/agents/technical/` *(local)* holds what the code does not show: the meaning, formula and sources of every descriptor, the recorded reason for each construct that looks wrong, the invariants, the open questions, and what must change together with no call between the places. What a function does and who calls it comes from the source and from graphify. Entry point: `INDEX.md`.

- **Before changing code:** read `INDEX.md`, take the route of the task, then follow `CHANGE_SAFETY.md`. Search `decisions/`, `invariants/` and `questions/` for the name of code that seems wrong, redundant or unusual first: it stays as it is until its behavior, its reason and everything that depends on it are established.
- **The source decides.** Each document names the commit it was checked at, and `tools/check_anchors.py` lists the documents whose source files changed since. The documents were written without running anything: confirm a predicted test outcome by running the test.
- **A change updates the meaning of its documents in the same task:** the descriptor document, the component note, and the decision, invariant and question entries whose statement is no longer true, each with its `Checked:` line; then the four checks of `CONVENTIONS.md`, "Checks". Cite code as `` `path::symbol` ``, by the name of the function. Record a suspected defect that you leave alone as an entry in `questions/`.

## Research

1. Read the research base `docs/research/` *(local)* before searching the web.
2. Find sources with Perplexity, sparingly: search to find them, ask for a quick cited answer, reason for trade-offs, the slow research mode only for a deep multi-source question. Never repeat a query that already answered.
3. Read and check the sources with the Firecrawl research tools for papers and scrape for a known URL.
4. Record the result in the descriptor's one folder: the reports as delivered, an index of sources that says how far each was read, and the saved texts. Dataset and tool findings go to `datasets-and-tools.md` there.

Put these rules into every research brief. Finished plans and old handoffs are history in `docs/archive/` *(local)*; start with its `README.md`.

## Agent skills

OpenSpec keeps the plans. The Matt Pocock skills supply the interview, the vocabulary and the review. Use this path for work that needs a plan; make a small clear edit directly.

| Step | Skill | Where the result goes |
| --- | --- | --- |
| Settle the idea | `/grill-with-docs`, typed by the owner | terms in `GLOSSARY.md`, lasting decisions in `docs/adr/` *(local)* |
| Plan | `openspec-propose`, in the same session | `openspec/changes/<name>/`; decisions of this change in its `design.md` |
| Build, on the owner's request | `openspec-apply-change` | code, ticked boxes in `tasks.md` |
| Review | `mattpocock-skills:code-review`, with the change folder as the spec | findings resolved |
| Finish, on the owner's request | `openspec-archive-change` | current behavior in `openspec/specs/` |

The rules for each step are in `openspec/config.yaml` *(local)*.

### Issue tracker

OpenSpec changes are the tracker. Before a Matt Pocock skill publishes, fetches or closes a spec or ticket, read `docs/agents/issue-tracker.md` *(local)*.

### Domain docs

Single context. Before writing a term or an ADR, read `docs/agents/domain.md` *(local)*.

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
