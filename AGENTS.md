# Sonara project instructions

Sonara is the MeteorBurn fork of `kkollsga/sonara`, a Rust MIR library with a fused track analyzer and PyO3/Maturin bindings (`import sonara`). Apply the standing rules below to every task. Elsewhere, a rule is required when its stated condition holds. Defaults describe the usual starting point.

## Standing rules

- Keep project instructions in this root file. If a root `CLAUDE.md` is used, its only content is `@AGENTS.md`. Never add nested instruction files or let a skill resync the two files.
- Before editing, inspect `git status --short` and the relevant diff. Preserve unrelated work. If UTF-8 text looks corrupted in the console, check its codepoints before editing it.
- Create branches, commit, push or open PRs only on explicit request, even when a skill's steps include them. Never force-push `origin`, push to `upstream`, or publish this fork to crates.io or PyPI.
- Never commit audio, generated benchmark output or sealed labels. At delivery, check for unexpected tracked changes and report what ran, what was skipped and why. Report passed mandatory checks in one line; name a check only when it failed or was skipped.
- Never fit a descriptor's method, constants or code paths to the user's tracks or to a verification dataset to make a check pass. Parameter values must come from the method's literature or an established implementation; data may confirm a choice, never produce it. For every parameter, report its source, the data that picked it and the data that only confirmed it. When a result falls short, report the shortfall; never tune it away.
- Before editing `.rs` files, load the `rust-skills` skill. Before committing code, run `ponytail:ponytail-review` on the diff and resolve its findings; for `.rs` files also run `scripts/check_clippy.py`, which must report no new warnings. The size of the change does not matter. The local hook `.claude/hooks/commit_guard.py` refuses a commit of Rust code when the skill or the review was not run.

## Rework in progress

- The fork is being reworked in stages. Before changing code, read the local decision record `dev-docs/plans/REWORK_DECISIONS_2026-11-29.md` and follow its rules and stage order. If the file is missing, stop and ask the owner.
- For this rework the owner has authorized one branch cut from `dev-mir` and one local commit per step. Pushing still needs an explicit request.
- `dev-docs/archive/plans/MODULE_SPLIT_PLAN_2026-11-29.md` and `dev-docs/archive/plans/FUSED_PASS_SPLIT_PLAN_2026-11-29.md` describe a cancelled attempt. Never follow their file layout, and never restore commits `fdbe9e5`, `79ae2ba`, `9f8c904` or `e820632`.

## Lead and sub-agents

- The main session is the technical lead: it plans, delegates, verifies and answers for the result. A sub-agent carries out its own brief and never delegates further.
- Delegate large research, implementation, tests and measurements. Make small edits yourself. Run agents in parallel only within one task and only on files that do not overlap.
- Order: research, the lead's check of the report against its sources, written definition and acceptance rules, implementation. Never start implementation while its research is running.
- Every brief states the goal, context, files it owns and must not touch, relevant rules from this file, required skills, done criterion and time limit. Forbid background jobs. While the lead rebuilds the bindings, no sub-agent builds or imports `sonara`.
- A sub-agent's report is a claim. Read the whole diff, check key facts at the source and run the required checks yourself. For a large change, also get a review from a fresh sub-agent that receives the code and specification, not your conclusions.
- For a new descriptor, follow the local [descriptor workflow](dev-docs/agent-guides/descriptor-workflow.md) if available.

## graphify

- For a codebase question, when the local graph and CLI exist, run a graphify lookup (`& .\.tools\graphify\Scripts\graphify.exe <command>`) from the repo root in PowerShell before the first source search or read: a `file:line` lookup for a known symbol, `query "<question>"` for how a feature spans files. Include this rule in any delegated code exploration. Here `graphify` means `.tools/graphify/Scripts/graphify.exe` (`graphifyy==0.9.130`). Never run the skill's interpreter detection or installation steps, or install Graphify globally.
- The `file:line` lookups are `def NAME`, `callers NAME` (`--depth 2` adds callers of callers), `callees NAME`, `chain FROM TO`, `importers FILE` and `outline FILE`. Name an ambiguous symbol as `FILE:NAME`; exit code 3 lists the candidates. `callers` ends with an rg cross-check that lists call sites the graph lacks, tests and benches included, so do not grep again to confirm. Skip `tests`: the graph links no tests here, so it always reports none.
- Follow graph results or earlier reads to source lines. Use `path` for relationships, `explain` for concepts and `section` for indexed Markdown headings. Search unindexed files directly. For broad navigation, use `graphify-out/wiki/index.md` if present. Read `GRAPH_REPORT.md` only for broad architecture work or when focused queries are insufficient.
- Skip graph navigation if the tools are absent, the task concerns incorrect or stale graph output, or the user opts out. Dirty graph files alone do not qualify. After code changes, run `graphify update .` when available. A tracked `graph.json` is rewritten in full on rebuild; preserve the rebuild and its hooks.
- On an explicit `/graphify` request, consult the installed [Graphify skill](.claude/skills/graphify/SKILL.md) or the local [Graphify guide](dev-docs/agent-guides/graphify.md) first.

## Project documentation

- For metric work, if available, read the relevant rows in the local [metric tracker](dev-docs/plans/SONARA_METRICS.html) before starting. After a change, check or owner decision, update only affected rows of the embedded JSON block `id="registry"` if present. Re-read before editing to preserve concurrent changes. Keep one row per top-level Full analysis field, with proposals separate (empty `mode`). Set `status`, `note` in Russian, `source` (relative evidence path or check result) and `date` (YYYY-MM-DD). Use `review` for pending verification, `work` for active work, `partial` for incomplete checks, `done` only with passing evidence and no open acceptance issue, and `hold`, `idea` or `out` for deferred, proposed or excluded work. Respect owner decisions. A tracker entry never authorizes work. After edits run `python dev-docs/tools/check_metrics.py` if available.

- For setup, read the relevant [README](README.md) section. For numeric behavior or reference data, read [CONTRIBUTING.md](CONTRIBUTING.md). For stored fields, schema or similarity layout, read the [consumer contract](docs/consumer-contract.md). Local plans live under `dev-docs/plans/`; finished plans and old handoffs are history in `dev-docs/archive/` (start with its `README.md`). If required evidence or guidance is unavailable, identify the gap and leave the dependent conclusion unverified.

## Research

- When the user asks for research, or a task needs it (literature, algorithm definitions, reference implementations, datasets), start with Perplexity and use it sparingly: `perplexity_search` to find sources, `perplexity_ask` for a quick cited answer, `perplexity_reason` for comparisons and trade-offs. Use `perplexity_research` only for a deep multi-source question, because it is slow and costly, and never repeat a query that already answered. Then read and check the sources with the Firecrawl tools: `firecrawl_research_search_papers`, `firecrawl_research_read_paper`, `firecrawl_research_related_papers` and `firecrawl_research_inspect_paper` for papers, `firecrawl_scrape` for a known URL. Use `firecrawl_agent` only for a question that spans several sites and that Perplexity did not cover. Include this rule in any delegated research.
- Record research per descriptor in the local research base `dev-docs/research/` (git-ignored): one folder per descriptor, holding the reports as delivered, an index of sources that says how far each was read, and the saved source texts. Later research on the same descriptor goes into that folder's existing files, never into a parallel set. Dataset and tool findings go to `dev-docs/research/datasets-and-tools.md`. Read the base before searching the web again.

## Engineering contracts

| When working on | Required behavior |
| --- | --- |
| DSP in `sonara/` | Use `Float = f32` and pass sample rate explicitly. When a new feature needs a spectrum, reuse the fused frame pass (`analyze/frame_pass.rs`, called from `analyze_signal_inner`). Keep PyO3/NumPy out of the core crate and ML runtimes out of its default features. Any proposed boundary change requires prior downstream notification. |
| Feature selection | Opt-in families such as `beatgrid` and `hpss` are computed by `full` mode or through `features=[...]`. `compact` and `playlist` must never enable them. |
| Stored results | Additive fields use per-feature freshness. On abstention, keep confidence and store `None`; a stored `None` score means the measurement was undecidable. |
| Packaging or release | Change versions only during release, together in `sonara/Cargo.toml`, `sonara-python/Cargo.toml` and `pyproject.toml`. Wheels target abi3 `cp310`; repo tooling needs Python ≥ 3.11. The fork pins Symphonia to `=0.6.1` and uses a patched vendored Hound. Update `BUILD-METADATA.md` only for a published fork release. |
| Adding files | Keep the library description in `README.md`, user documentation in `docs/` and `docs/ru/`, and shipped changes in `CHANGELOG.md`. Put fork development materials in `dev-docs/`, including plans and benchmark harnesses with their datasets. Never introduce `locals/` or a root `benchmarks/`. |

## Choosing checks

**Before every build or test run, name the edit that could change its outcome.** If there is none, skip the run and reuse the last result or the bindings already built. Group the edits and check the finished group. Checks are due at three moments: the code of a change is complete, a commit that needs the gate is next, or the owner asks.

**Scope:** Start with the smallest relevant check. Widen coverage for shared APIs, binding changes, packaging or release risk, or an observed failure.

| Condition | Check |
| --- | --- |
| Documentation, instructions, the tracker, `dev-docs/` files | No build and no tests of the library. For comments in `.rs` files, `cargo check -p sonara`. |
| Rust core, while editing | `cargo check -p sonara`. When a piece of logic is complete, its targeted `cargo test -p sonara --lib <filter>`. Place unit tests at the bottom of their module. |
| Finished edits under `sonara/` that touch executed code | Once for the whole group, and only if the gate is not next, since the gate includes it: `cargo test -p sonara --test same_values`: one synthetic signal through compact, playlist and full, compared field by field with `tests/reference_data/same_values.txt`. A refactor must pass unchanged. For an intended value change, confirm that only the intended fields moved, then rewrite the reference with `SONARA_BLESS=1`. |
| Before a commit that changes computed values, the API, bindings or dependencies, or restructures code; or on the owner's request | Once, after the last edit: `.\.venv\Scripts\python.exe scripts/run_gate.py` from the repo root. It runs clippy, the core tests (the synthetic test included), the bindings build and the Python suites, one verdict. Any other code commit needs `cargo check` and the targeted test. |
| Python must run changed Rust code before the gate (a measurement on tracks, a new field) | Build the bindings once for the finished group of edits. |
| The finished change touches code that real tracks pass through: decoding, the signal path, a descriptor's calculation, or their dependencies | Once, after the gate: run `.\.venv\Scripts\python.exe dev-docs/bench/scripts/native-dynamics/snapshot.py compare` from the repo root with bindings built. It analyzes the 30 real files of `manifest.json` (every format and sample rate) and compares every field with `baseline.json`. Skip it for every other change. |
| Python API or bindings | While iterating, run the affected suite file. The gate covers the full set; to run that set alone on Windows, use `.\.venv\Scripts\python.exe scripts/run_python_tests.py` from the repo root using the project environment. Suite files run as plain scripts: a bare pytest-style function without a driver silently runs zero tests. |
| BPM, key or chord behavior | Require before/after numbers on labeled data. For tempo, avoid static ACF score-ratio rules that regress House/Techno controls. |
| Analysis timing | Benchmark the Rust runner on real files: `dev-docs/bench/scripts/refactor-tools/speed/compare.ps1` alternates two builds over the 15 tracks of `native-dynamics/timing/paths15.txt`. |
| Independent feature checks on the maintainer's Windows machine | Use the shared `audio-python` from `C:\Utils\tools\audio` for independent comparisons with librosa and pyloudnorm. Both Essentia executables, `ffmpeg` and `ffprobe` are on PATH. For native dynamics, run `audio-python dev-docs/bench/scripts/native-dynamics/verify.py ebu` from the repo root with bindings built. Use `itu` for BS.2217 or `tracks` to regenerate the 30-track report. |
