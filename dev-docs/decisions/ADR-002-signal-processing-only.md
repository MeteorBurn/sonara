# ADR-002: Compute descriptors with signal processing, not trained models

## Status

Accepted. [ADR-005](ADR-005-grid-presets.md) makes one exception.

## Date

2026-11-29

## Context

The library used to bundle a vocal-presence model and an aggression model, and had a socket for a
user-supplied genre model. Between them they brought model artifacts, loaders, training code, extra
dependencies, result fields and model identities in the provenance.

## Decision

Sonara computes its descriptors from the signal with fixed, readable formulas. The bundled models, the
genre socket and their training code were removed. Classifiers and learned embeddings belong in the
application that uses Sonara.

## Alternatives considered

### Keep the models as an optional Cargo feature

The aggression model already was one (`aggression`). It still needed its own dependencies, artifacts
and result fields, so the option was removed together with the model.

### Keep only the genre socket

It carried no model of its own, but it came with a model-file parser, a Python trainer and two result
fields. An application can run its own classifier on the stored `embedding` instead.

## Consequences

- A value can be traced to a formula in one source file.
- Judgments that need training data, such as genre, mood or the presence of a voice, are not provided.
- The core crate has no machine-learning runtime among its dependencies.
