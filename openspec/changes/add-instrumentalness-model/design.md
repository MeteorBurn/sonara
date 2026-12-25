# Design

## Context

See `proposal.md` for the motivation and `specs/instrumentalness/spec.md` for the behavior.

- The owner has 643 labelled tracks: 313 with a live instrument, 322 without, 8 uncertain. A label
  covers a whole track and does not say where the instrument plays.
- A classifier on MERT-v2 and CLAP embeddings already answers the question (F1 86.3 % on held-out
  labelled tracks). Its MERT-v2 vectors were computed before an upstream fix, so they are recomputed and
  the classifier is retrained.
- An older classifier, on more embedding sources, scored the owner's whole library in October 2026. It
  finds live instruments in about 7 % of it. Its scores serve only to choose tracks.
- Sonara already ships one network, madmom's downbeat network: weights as `.bin` files in
  `sonara/models/`, embedded with `include_bytes!`, and a forward pass written in plain Rust
  (`sonara/src/rekordbox/high_precision/network.rs`).
- ADR-002 and the owner's decision 3 keep the author's own trained models out of the library. That rule
  stands until the owner changes it.

## Goals / Non-Goals

**Goals:**
- Decide with evidence whether a small network can replace the embedding-based classifier.
- Keep the library unchanged until that is decided.
- Reuse the existing way of shipping a network.

**Non-Goals:**
- A general socket for classifiers. One network does not need one.
- Matching the teacher's answers. The measure is the owner's labels.

## Decisions

### 1. Teacher and student

The classifier on MERT-v2 and CLAP is the teacher. It labels a larger set of tracks with probabilities,
and a small network, the student, learns from the owner's labels and those probabilities. The teacher is
used only for training.

Alternatives:
- *Train on the owner's labels only.* Simpler, and trained as a comparison. If it does as well, the
  teacher's labels are dropped. 643 tracks are probably too few for a network that starts from nothing.
- *Classify Sonara's own 48-value embedding.* It holds averages over the track and measures no
  instrument directly. It serves as the lower baseline that the student has to beat.
- *Ship the teacher.* Rejected: it needs large models at analysis time.

### 2. Input: a mel spectrogram over time

The student reads a mel spectrogram, not Sonara's descriptors, because a short instrument part
disappears in values averaged over the track. The sample rate, window, mel bands, architecture and
pooling all come from published work, each with its source recorded. None is tuned to the owner's tracks.

Labels cover whole tracks, so the network scores short windows and pools them into one value. The
pooling method must come from the literature on weakly labelled audio.

If the published input matches the matrix of the shared frame pass, the student reuses it. Otherwise it
computes its own spectrogram, as the downbeat network does. The network's input must not change what the
shared pass computes for other features.

### 3. The larger training set is balanced

5000 further tracks are chosen with the older classifier's stored scores: 2000 likely to contain a live
instrument (score of at least 0.5), 1000 uncertain (0.3 to 0.5) and 2000 unlikely (below 0.3). The
retrained teacher gives the training labels; the older scores only choose the tracks.

5000 is a starting size. Training on half and on all of it shows whether more data would help.

### 4. A quick check, then an exam, both kept out of training

The quick check needs no listening: 100 tracks where the older classifier is confident that an instrument
is present (score of at least 0.9) and 100 where it is confident that there is none (below 0.1). A student
that fails on such easy tracks is corrected before the owner listens to anything. Passing proves little:
the tracks are easy, and the older classifier can be wrong too. Only the exam decides.

The exam has two parts:

- **150 random tracks** measure behavior on ordinary music. At about 7 % they hold only around ten
  positives, too few to judge how many instruments the network finds.
- **100 tracks reserved by the older classifier's stored scores** fill that gap: 50 likely positives and
  50 uncertain ones.

The quick check and both exam parts are fixed before training. Their tracks are never used for training,
not even after a failed exam. Other tracks by the same artists are left out of the training set where the
artist is known. The owner labels the exam once, after training, without seeing any model's answer. The
two parts are reported separately, because the second does not represent the library.

If the exam fails, similar tracks from outside the exam are added to training. Every repeated use of the
same exam is reported, since each one makes its result less independent.

### 5. Acceptance is agreed before training

The owner approves the acceptance rule before the student is trained. It covers precision and recall
against the owner's labels, the gap to the teacher, the analysis time and the package size. A shortfall is
reported, not tuned away.

### 6. Integration only after the exam

If the student passes and the owner allows a trained model in the library, the weights go to
`sonara/models/` and the forward pass is written in plain Rust, as for the downbeat network. No
machine-learning runtime is added.

`instrumentalness` becomes an opt-in registry row that needs the audio. `instrumentalness_version`
follows the example of `embedding_version`. The schema, embedding and similarity versions stay as they
are: the field is additive.

### 7. Public and local material

This folder is public. Audio, track lists, labels and embeddings stay local, as do the training scripts.
Research and measurements go to `dev-docs/research/instrumentalness/`. Figures in the user
documentation come only from public datasets.

## Risks / Trade-offs

- [The student repeats the teacher's mistakes] → It is judged on the owner's labels, never on agreement
  with the teacher.
- [The network learns a genre instead of an instrument] → The training set includes electronic tracks
  with an instrument and acoustic-sounding tracks without one; errors are reviewed by type.
- [A high-quality sample sounds like a recording] → The label definition already counts isolated cuts.
  Remaining doubtful tracks are labelled uncertain and reported separately.
- [The teacher is not accurate enough] → If the recomputed vectors do worse than the old ones on one split,
  work stops for more labels before 5000 tracks are labelled.
- [Listening is expensive] → One session, on a page that jumps through a track.
- [Teacher weights have non-commercial terms] → The package already carries such terms because of
  madmom. The terms of MERT-v2 and CLAP are checked at the source and recorded; the owner decides on
  publication.
- [Slower `full` analysis] → Time and size are part of acceptance.

## Migration Plan

The field is additive. A stored result without it can be completed by analyzing the audio again for this
feature. Before the integration, stopping costs nothing in the library. After it, removing the registry
row, the field and the weights restores the earlier state.
