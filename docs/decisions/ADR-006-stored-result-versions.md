# ADR-006: Track the freshness of stored results per feature

## Status

Accepted

## Date

2026-08-17

## Context

Applications store analysis records and later ask whether a record is still current. A single version
number for the whole record forces a full re-analysis of a library whenever any field is added.

## Decision

- `ANALYSIS_SCHEMA_VERSION` marks a change in the meaning or units of existing fields, or in the
  heuristics behind them. A record with another schema version is analyzed again.
- Additive fields do not move it. A consumer checks for them by the presence of the key and by
  `feature_dependencies()`, which says what a feature needs.
- `augment_analysis` adds a missing feature to a stored record, without decoding the audio when the
  record already holds the evidence.
- The similarity vector and the fingerprint carry their own versions, because they are compared
  between records.

## Alternatives considered

### Bump the record version for every added field

Not done. It would also mark records as stale whose existing values are still correct.

## Consequences

- A consumer has to check two things: the schema version for the record, and presence for each feature
  it needs.
- `augment_analysis` refuses a record from another schema, so one record never mixes values from two.
- The full policy, with the exceptions, is in the
  [consumer contract](../consumer-contract.md#per-feature-freshness).
