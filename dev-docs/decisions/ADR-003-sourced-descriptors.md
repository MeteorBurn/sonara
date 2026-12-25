# ADR-003: Every descriptor needs a published formula

## Status

Accepted

## Date

2026-12-25

## Context

Several descriptors were weighted sums whose weights and constants had no source. They had plausible
names (`energy`, `danceability`, `valence`, the moods, `acousticness`, `vocalness`) and returned a
number for every track, but the numbers did not hold up as measurements of what the names promised. Two
findings recorded in `sonara/src/analyze/registry.rs`:

- making a track 3 dB quieter moved `energy_level` on 88 % of 60 tracks;
- `vocalness` was exactly 1.0 on 49 % of 8056 tracks.

A user cannot tell such a value from a sound one.

## Decision

A descriptor enters the library only if its formula and parameters come from a standard, the literature
of the method or an established implementation. Data may confirm a choice; it may not produce one.
Descriptors without such a source were removed rather than returned as empty fields. The aggression
components that remain, `aggression_harshness` and `aggression_tension`, were re-based on DIN 45692 and
ECMA-418-2.

## Alternatives considered

### Keep the fields and document them as heuristics

Rejected: the values would still be stored, compared and searched on as if they measured something.

### Tune the weights on a collection of tracks

Rejected: the result would describe that collection. Sonara is a general library.

### Replace them with better formulas

A review of published work found trained models for these judgments, but no verified formula. The
descriptors can return when one exists; `registry.rs` lists what each would need.

## Consequences

- The library answers fewer questions, and the answers it gives can be checked against a source.
- Places 37, 46 and 47 of the similarity vector no longer carry information. The vector keeps its 48
  places so that the others keep their positions; the three hold 0.5 and have weight 0.
- The rule is not yet met by every constant of the descriptors that stayed. Thresholds in the choice of
  the tempo level, in the silence measurement and in the fallback segmentation, and the weights of the
  similarity vector, are choices of this project. The method pages name them:
  [rhythm](../../docs/methods/rhythm.md#limits),
  [loudness, structure and similarity](../../docs/methods/loudness-structure-similarity.md#sources).
- A pull request that adds a descriptor has to name its source. See
  [CONTRIBUTING.md](../../CONTRIBUTING.md).
