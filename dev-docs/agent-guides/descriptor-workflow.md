# Descriptor workflow

How a new descriptor goes from an idea to a commit. For the lead session; `AGENTS.md`
holds the standing rules and wins on any conflict. Collected on 2026-12-22 from the
November handoffs (`dev-docs/archive/handoffs/SESSION_HANDOFF_2026-11-27_full.md`,
section "Как делается дескриптор") and updated to the current code layout.

## Steps

1. **Research.** Read `dev-docs/research/` first. Check in the DJTS code whether it already
   computes the same thing and tell the owner in one line. Then run parallel studies, each
   writing its own files in `dev-docs/research/<descriptor>/reports/`: literature (old, plus a
   separate pass for 2018 and later, with citation lists), tool source code, datasets and
   models, Sonara code. Sample reports: `dev-docs/research/harmonic-change/reports/`.
   Read key papers and tool sources in full; "found but not read" is not a result.
   Search order and tools: the Research section of `AGENTS.md` (Perplexity first, then
   Firecrawl to read the sources); put it in every research brief.
2. **Lead checks the reports.** Read them in full. Compare key formulas and numbers with the
   original source, fetch the citation lists of the main papers yourself, rerun the check
   scripts. Send gaps back to the same sub-agent, which still has the context.
3. **Advise the owner: add or drop.** One question in plain words: what the field gives, and
   whether the method answers the question the owner really asks. The owner decides.
4. **Write the definition and acceptance rules** into the current handoff before any
   calculation on tracks: fields, source of each parameter, edge cases (silence, mono, short
   file), thresholds, decision rule.
5. **No complete source for the definition? Test it before Rust.** A sub-agent writes a
   librosa/NumPy script from the definition alone, without reading Sonara code. The lead runs
   it on control signals and on data with known answers. If it fails, report it and leave the
   parameters alone.
6. **Implement with up to three sub-agents in parallel.** Fix field and feature names in the
   briefs first. Files must not overlap:

   | Part | Files | May build |
   | --- | --- | --- |
   | Core | `sonara/src/feature/<name>.rs` or the existing file of the family; `sonara/src/analyze/` (`registry.rs`, `track_analysis.rs`, `augment.rs`, and `config.rs`, `input.rs`, `frame_pass.rs`, `pipeline.rs` as needed); unit tests | `cargo check` and `cargo test -p sonara --lib <filter>` |
   | Bindings and docs | `sonara-python/src/record_dict.rs`, `python/sonara/__init__.pyi`, `python/sonara/__init__.py`, the suite file in `tests/python/`, `README.md` if it names the field, `docs/result-fields.md`, its page in `docs/methods/`, `docs/python-api.md`, `CHANGELOG.md` | nothing |
   | Acceptance | `dev-docs/bench/scripts/<descriptor>/`, independent NumPy calculation | nothing |

7. **Lead verifies.** Read the whole diff. Run the checks that `AGENTS.md` ("Checks")
   requires, then the acceptance script: control signals, real files, a third-party tool.
   Check rank correlation with the existing scalars, to see whether the field repeats one
   (sample: `redundancy` mode in `dev-docs/bench/scripts/stereo-field/verify.py`).
8. **Record the outcome**, negative results included, in
   `dev-docs/research/<descriptor>/findings.md`: claim, evidence, who checked it, caveats,
   decision.
9. **Review, then commit** when the owner asks. Afterwards update the descriptor's row in
   `dev-docs/plans/REWORK_DECISIONS_2026-11-29.md` (sections 7 and 9) and in `dev-docs/plans/SONARA_TASKS.md`.

## Lessons

Research
- The lead's reading list narrows the search. Call it "from memory, verify and extend".
- Google Scholar blocks automated search; do not try to get around it. Citation lists come
  from Semantic Scholar in Alexandria: `papers/match_paper` (`title`), then
  `papers/get_citations`.
- Firecrawl quote extraction on a long PDF answers from its beginning. Ask for the exact place
  and set `pdfOptions.maxPages`. `firecrawl_agent` summaries can be wrong.
- Tools compute different quantities under one name. Read the source, not the documentation.
- A published curve or event detector does not validate a single number per track.
- A number in a plan may have no source. Either call it a project choice or close the item.

Method
- Rhythm features with fixed frequencies in Hz stop matching the same rhythm when the tempo
  shifts; tie them to the tempo.
- Data may choose a parameter only between published values, and only when confidence intervals
  on a large set and the sign on a second set agree.
- Decibel growth ignores level: a faint sound on a quiet background rises as much as a loud hit.
- Zero-padded frames spread energy over all frequencies at both ends of the signal.
- Subtracting large sums leaves a rounding residue even in `f64`. Test "zero variance" relative
  to the power.

Checks
- Control signals must catch false positives: drums only, hi-hat only, noise, one held chord.
- Test signals with a constant component: offset, constant, silence with an offset.
- When a mode starts to include a feature, test 22050, 44100 and 48000 Hz, signal and file
  input, and corrupted input.
- Explore on tens of items per class; keep the full run for final acceptance.
- Numbers in public documentation come from public datasets, never from the owner's tracks.
