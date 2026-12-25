# Architecture decision records

Each record states one decision that is expensive to reverse: its context, what was decided, which
alternatives were turned down, and what follows from it. Read them before proposing a change that
touches the same ground.

| Record | Decision | Status |
|---|---|---|
| [ADR-001](ADR-001-hard-fork.md) | Develop as a hard fork | Accepted |
| [ADR-002](ADR-002-signal-processing-only.md) | Compute descriptors with signal processing, not trained models | Accepted |
| [ADR-003](ADR-003-sourced-descriptors.md) | Every descriptor needs a published formula | Accepted |
| [ADR-004](ADR-004-fused-frame-pass.md) | One fused frame pass | Accepted |
| [ADR-005](ADR-005-grid-presets.md) | Offer other beat grids as presets; keep Sonara's own as the default | Accepted |
| [ADR-006](ADR-006-stored-result-versions.md) | Track the freshness of stored results per feature | Accepted |

The records were written on 2026-12-25 from the commit history, the source and the maintainer's
working notes. The date in a record is the date of the decision, not of the text. Where the notes give
no reason for turning an alternative down, the record says only what was done.

## Adding a record

Copy the headings of an existing record, take the next number and name the file
`ADR-NNN-short-title.md`. Do not rewrite an accepted record when the decision changes: add a new one
and mark the old one "Superseded by ADR-NNN".
