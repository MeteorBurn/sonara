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

### Comparing tracks

**Similarity**:
How alike two different tracks sound, from 0 to 1.
_Avoid_: match

**Fingerprint**:
A compact trace of a recording that identifies copies of that same recording.
_Avoid_: embedding, hash
