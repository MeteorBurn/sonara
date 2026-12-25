# ADR-004: One fused frame pass

## Status

Accepted

## Date

2026-04-13, the first commit; 2026-11-29 in its present form

## Context

Most descriptors of a track start from the same short-time spectrum. Calling one function per
descriptor repeats the transform each time, and storing the whole spectrogram for later steps costs
memory: an earlier version kept a 32 MB power spectrum and read it again in three later loops.

## Decision

The track analysis computes one FFT per frame and takes every requested per-frame value from it, in
parallel and in bounded chunks. Results are accumulated in frame order. A new feature that needs a
spectrum joins this pass (`sonara/src/analyze/frame_pass.rs`) instead of opening its own. The formula
itself lives in the file of its feature, and the pass calls it.

## Alternatives considered

### Compose the analysis from the standalone functions

Simpler to read, but each function computes its own spectrum. The standalone functions remain for
callers who need one value or other parameters.

### One spectrogram in memory, then a loop per feature

This is what the 32 MB matrix was. It was replaced because the later loops had to read it back from
memory.

## Consequences

- Asking for more features on the same track costs less than separate calls.
- The frame parameters of the pass are shared. A method that needs others stays outside it and pays for
  its own transform: the meter, the fingerprint, the aggression components and the grid presets do.
- A value from the analysis and one from the standalone function of the same name can differ where the
  two use different parameters. The [method pages](../../docs/README.md) say where.
- Values are independent of the number of threads because they are added in frame order.
