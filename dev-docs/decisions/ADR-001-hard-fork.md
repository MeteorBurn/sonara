# ADR-001: Develop as a hard fork

## Status

Accepted

## Date

2026-11-29

## Context

This repository began as a fork of [kkollsga/sonara](https://github.com/kkollsga/sonara) and absorbed
upstream releases up to 0.3.6. The work planned here (removing the bundled models, splitting the large
analysis module, revising descriptors) changes both the file layout and the API.

## Decision

Treat the repository as a hard fork. Upstream layout, naming and merges no longer constrain it. The
MIT license text of the original stays in place.

## Alternatives considered

### Keep the fork mergeable

Not done. Upstream's main branch had not moved since 0.3.6 (see
[BUILD-METADATA.md](../../BUILD-METADATA.md)), so there was nothing to merge.

## Consequences

- The Rust and Python interfaces may change without a compatibility layer.
- An upstream fix has to be ported by hand.
- The fork shares its name and version scheme with upstream. It is not published to PyPI or crates.io,
  so a package called `sonara` from there is not this code.
