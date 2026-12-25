# Proposal

## Why

Sonara cannot tell whether a track contains a live or acoustic instrument. No descriptor it has
measures that. The owner has labelled tracks for this question, so a small trained network may answer it
from the audio alone.

## What Changes

- New feature `instrumentalness`: the confidence, from 0 to 1, that a track contains a live or
  acoustic instrument part, or a short isolated cut of one.
- The value comes from a small network embedded in the library. At analysis time it needs only the
  track's audio: no embeddings from other models, no other program and no network access.
- The feature is opt-in. `full` mode computes it; `compact` and `playlist` do not unless it is requested.
- A version key identifies the network that produced a stored value.
- ADR-002 ("signal processing, not trained models") gets a second documented exception.
- Nothing in the library changes unless the network passes an acceptance test on tracks it has never
  seen.

Out of scope:

- Which instrument plays, and where in the track.
- Genre, mood and energy.
- Training inside Sonara, or loading a user's own model.

## Capabilities

### New Capabilities

- `instrumentalness`: whether a track contains a live or acoustic instrument, how the value is
  requested, what it means, and when it is absent or undecidable.

### Modified Capabilities

None. The project has no specs yet.

## Impact

- **Analyzer:** a new feature in `sonara/src/analyze/`, the network's forward pass and its weights.
- **Bindings and types:** `sonara-python/`, `python/sonara/`.
- **Documentation:** result fields, a methods page, the Python API, architecture, the consumer
  contract, ADR-002, `THIRD-PARTY.md` and the changelog.
- **Cost:** a larger package and a longer `full` analysis. Both are measured before acceptance.
- **Existing results:** no existing field changes. The similarity embedding does not read the new value.
- **Dependencies:** none added to the library. Training tools stay outside the package.
- **Licence:** the package already contains non-commercial weights (`sonara/models/madmom`). The terms
  of the teacher models are recorded before the new weights are published.
