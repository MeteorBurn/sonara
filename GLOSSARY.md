# Sonara

A music analysis library in Rust with its own course of development, in the same category as librosa and
Essentia. It measures tracks and compares them; choosing and ordering tracks is left to the program built on it.

## Language

### Two layers

**Track analysis**:
The measurement of one whole track in a single run, from audio to record.
_Avoid_: scan, processing

**Toolbox function**:
A public function that is used on its own, outside track analysis.
_Avoid_: helper, legacy function

### Asking for an analysis

**Feature**:
A named part of track analysis that a caller can request; it brings one or more fields of the record.
_Avoid_: descriptor (for the name in a request), field

**Core feature**:
A feature measured in every track analysis, whatever was requested.
_Avoid_: required feature, default feature

**Mode**:
A ready-made choice of features. An explicit list of features replaces it.
_Avoid_: preset, level

**Analysis rate**:
The sample rate at which the mono mix of a track is analyzed; it can differ from the file's own rate.
_Avoid_: sample rate (without saying which)

### What analysis gives

**Record**:
The result of one track analysis: the track's descriptors and the settings they were measured with.
_Avoid_: card, report

**Descriptor**:
One measured property of a track's sound, such as tempo, key or loudness.
_Avoid_: metric, tag

**Derived formula**:
A descriptor's formula obtained by studying a trained model instead of taken from a publication.
_Avoid_: distilled model, learned descriptor

**Provenance**:
The part of a record that says how it was made: the settings and the version of the analysis.
_Avoid_: metadata, tags

**Augment**:
To add missing features to a stored record without repeating the whole analysis.
_Avoid_: update, migrate

**Abstention**:
A measurement that ran but could not decide: the value is empty and its confidence is kept.
_Avoid_: failure, error

**Stand-in value**:
An ordinary-looking value stored where the property is undefined on the track, such as 120 BPM for silence.
_Avoid_: fallback (for a value), placeholder, default

### Rhythm and form

**Tempo level**:
Which of the pulses in the music is counted as the beat, as with 87 or 174 BPM for the same track.
_Avoid_: metrical level, octave

**Tempo range**:
The limits into which the reported tempo is doubled or halved after it is measured.
_Avoid_: fold range, BPM range

**Grid mode**:
The choice of the algorithm that places the beats and gives the tempo.
_Avoid_: grid preset

**Segment**:
A stretch of a track between two changes in its sound: Sonara's estimate of a section of the music, with no label such as verse or drop.
_Avoid_: part, phrase

### Comparing tracks

**Similarity**:
How alike two different tracks sound, from 0 to 1.
_Avoid_: match

**Fingerprint**:
A compact trace of a recording that identifies copies of that same recording.
_Avoid_: embedding, hash

**Embedding**:
A fixed-length list of numbers calculated from a record, by which similarity compares tracks. It is designed by hand, not learned.
_Avoid_: similarity vector, fingerprint

**Similarity profile**:
A choice of how much each part of the embedding counts in a comparison.
_Avoid_: mode, preset
