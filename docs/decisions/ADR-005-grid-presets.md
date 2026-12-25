# ADR-005: Offer other beat grids as presets; keep Sonara's own as the default

## Status

Accepted

## Date

2026-12-23

## Context

Tempo level and bar start are ambiguous in much music, and beat trackers disagree on them. Users who
work alongside DJ software need beats that agree with the grid that software draws. Rekordbox is one
such program, and the unofficial MIT-licensed project
[recordbox](https://github.com/adamsardo/recordbox) reproduces its grids.

## Decision

`grid_mode` selects the algorithm behind `bpm`, `beats` and the values counted on them. The default,
`"sonara"`, is the library's own tracker. The other presets are a port of recordbox. The high precision
presets use the downbeat network of madmom, which is embedded in the crate; this is the one exception
to [ADR-002](ADR-002-signal-processing-only.md).

## Alternatives considered

### Replace the default tracker

Not done. In trial comparisons no algorithm was right on every track, and a switch leaves the values
of existing callers unchanged.

### Load the network from an installed copy of Rekordbox

The prototype did this. Embedding the weights published by madmom's authors means no other program has
to be installed.

## Consequences

- Results with the default preset did not change.
- The network's weights are under CC BY-NC-SA 4.0, so the package as a whole is
  `MIT AND CC-BY-NC-SA-4.0` and cannot be used commercially as it stands. `THIRD-PARTY.md` has the
  details.
- The presets measure a different grid, not a more correct one. Agreement with other software is not
  evidence that a beat is right.
- Records made with different presets are not directly comparable in the fields counted on beats.
