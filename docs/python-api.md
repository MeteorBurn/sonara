# Python API

`import sonara` gives two layers. The analyzer (`analyze_file`, `analyze_signal`, `analyze_batch`)
returns one dictionary of descriptors per track. The [low-level functions](#function-reference) compute
spectra, pitch, onsets and unit conversions one at a time.

This page covers calls, parameters and errors. The keys of a result are in
[Result fields](result-fields.md), the calculations in the methods pages:
[rhythm](methods/rhythm.md), [tonal and spectral](methods/tonal-spectral.md),
[loudness, structure and similarity](methods/loudness-structure-similarity.md).

The examples expect an audio file `track.wav` and run in order: later ones reuse the names of earlier ones.

```python
import json

import numpy as np
import sonara

result = sonara.analyze_file("track.wav", mode="playlist")
print(result["bpm"], result["key"])
result.print()
```

## Analyzing audio

```text
analyze_file(path, *, sr=22050, mode="compact", features=None,
             bpm_min=None, bpm_max=None, grid_mode="sonara")

analyze_signal(y, *, sr=22050, target_sr=None, mode="compact", features=None,
               bpm_min=None, bpm_max=None, grid_mode="sonara")

analyze_batch(paths, *, sr=22050, mode="compact", features=None,
              bpm_min=None, bpm_max=None, grid_mode="sonara", progress=None)
```

`analyze_file` and `analyze_signal` return a [`TrackAnalysis`](#the-result-object). `analyze_batch`
returns a list of them, see [Batch analysis](#batch-analysis).

| Parameter | Type | Meaning |
|---|---|---|
| `path` | str or path-like | Audio file to decode, see [Audio files](#audio-files) |
| `paths` | sequence of str or path-like | Files to decode. A single string or a generator raises `TypeError` |
| `y` | array or nested sequence of floats | Audio in memory, see [Audio in memory](#audio-in-memory) |
| `sr` | int, Hz | **Not the same in all functions.** For files: the analysis rate, `0` keeps the rate of the file. In `analyze_signal`: the rate of `y`, which must be above 0 |
| `target_sr` | int or `None` | `analyze_signal` only: the analysis rate. `None` or `0` analyzes at `sr` |
| `mode` | str, any case | Which features to compute, see [Modes](#modes) |
| `features` | list or tuple of str, or `None` | Explicit choice that replaces `mode`, see [Selecting features](#selecting-features) |
| `bpm_min`, `bpm_max` | float or `None` | [Tempo range](#tempo-range); give both or neither |
| `grid_mode` | str, lower case | [Grid preset](#grid-presets) |
| `progress` | callable or `None` | `analyze_batch` only: called as `progress(done, total)` |

The settings are checked before any audio is read. Exceptions are listed under [Errors](#errors).

### Audio files

WAV, AIFF, CAF, FLAC, MP3, AAC, ALAC and Ogg Vorbis can be read, also inside MP4 and Matroska or WebM
containers. Opus, WMA and WavPack cannot. Nothing else needs to be installed.

### Audio in memory

`y` is either 1-D (mono) or 2-D with the shape `(channels, samples)`. Samples are floating-point numbers
in `[-1, 1]`; every float type is accepted and converted to `float32`.

| Input | Outcome |
|---|---|
| Integer samples | `TypeError`. Scale them first: 16-bit PCM is `y / 32768.0` |
| 0-D, 3-D or more | `TypeError` |
| 2-D with more channels than samples | `ValueError`: the array is `(samples, channels)`, pass `y.T` |
| Empty array, NaN or infinity | `ValueError` |

Values outside `[-1, 1]` are not rejected. There is no minimum length either: a very short signal gives a
result in which many values are fallbacks, such as 120 BPM with no beats.

```python
sr = 44100
t = np.arange(10 * sr) / sr
left = 0.3 * np.sin(2 * np.pi * 220.0 * t)
right = 0.2 * np.sin(2 * np.pi * 330.0 * t)

stereo = np.stack([left, right])  # (2, samples)
r = sonara.analyze_signal(stereo, sr=sr, target_sr=22050, features=["stereo_field"])
print(r["native_channels"], r["native_sample_rate"], r["provenance"]["sample_rate"])
# 2 44100 22050
```

### Native rate and analysis rate

An input has a native rate and native channels: those of the file, or `sr` and the rows of `y`. Some
values are measured there. The rest is computed on the mono mix (the mean of the channels), resampled to
the analysis rate.

| Measured on | What |
|---|---|
| Native channels at the native rate | `loudness_lufs` (from 7 channels up, the mono mix) and the features `loudness`, `native_dynamics`, `amplitude_envelope`, `stereo_field`; the beat grid of every [grid preset](#grid-presets) except `"sonara"` |
| Mono mix at the native rate | `aggression` |
| Mono mix at the analysis rate | Everything else |

So pass a signal at its own rate and let `target_sr` lower it. Many spectral values depend on the analysis
rate: compare tracks only when they were analyzed at the same one. It is stored in
`provenance["sample_rate"]`.

## Modes

`mode` selects a set of features. In every mode the result also holds the
[27 keys that are always present](result-fields.md#always-present).

| `mode` | Computes |
|---|---|
| `"compact"` (default) | The always present keys: tempo, beats, onsets, RMS, dynamic range, centroid, zero crossings, integrated loudness, duration, provenance |
| `"playlist"` | The same, plus the spectral and tonal features and `rhythm_levels` |
| `"full"` | Every feature |

The names below are the ones `features=[...]` accepts. Each links to the keys it returns.

| Feature | `compact` | `playlist` | `full` |
|---|---|---|---|
| [`bpm`](result-fields.md#bpm) | always | always | always |
| [`beats`](result-fields.md#beats) | always | always | always |
| [`onsets`](result-fields.md#onsets) | always | always | always |
| [`rms`](result-fields.md#rms) | always | always | always |
| [`dynamic_range`](result-fields.md#dynamic_range) | always | always | always |
| [`centroid`](result-fields.md#centroid) | always | always | always |
| [`zcr`](result-fields.md#zcr) | always | always | always |
| [`onset_density`](result-fields.md#onset_density) | always | always | always |
| [`bandwidth`](result-fields.md#bandwidth) | - | yes | yes |
| [`rolloff`](result-fields.md#rolloff) | - | yes | yes |
| [`flatness`](result-fields.md#flatness) | - | yes | yes |
| [`contrast`](result-fields.md#contrast) | - | yes | yes |
| [`mfcc`](result-fields.md#mfcc) | - | yes | yes |
| [`chroma`](result-fields.md#chroma) | - | yes | yes |
| [`spectral_shape`](result-fields.md#spectral_shape) | - | yes | yes |
| [`spectral_texture`](result-fields.md#spectral_texture) | - | yes | yes |
| [`mel_bands`](result-fields.md#mel_bands) | - | yes | yes |
| [`tuning`](result-fields.md#tuning) | - | yes | yes |
| [`chords`](result-fields.md#chords) | - | yes | yes |
| [`dissonance`](result-fields.md#dissonance) | - | yes | yes |
| [`key`](result-fields.md#key) | - | yes | yes |
| [`tempo_curve`](result-fields.md#tempo_curve) | - | - | yes |
| [`time_signature`](result-fields.md#time_signature) | - | - | yes |
| [`beatgrid`](result-fields.md#beatgrid) | - | - | yes |
| [`hpss`](result-fields.md#hpss) | - | - | yes |
| [`rhythm_levels`](result-fields.md#rhythm_levels) | - | yes | yes |
| [`structure`](result-fields.md#structure) | - | - | yes |
| [`embedding`](result-fields.md#embedding) | - | - | yes |
| [`aggression`](result-fields.md#aggression) | - | - | yes |
| [`fingerprint`](result-fields.md#fingerprint) | - | - | yes |
| [`loudness`](result-fields.md#loudness) | - | - | yes |
| [`native_dynamics`](result-fields.md#native_dynamics) | - | - | yes |
| [`amplitude_envelope`](result-fields.md#amplitude_envelope) | - | - | yes |
| [`stereo_field`](result-fields.md#stereo_field) | - | - | yes |
| [`silence`](result-fields.md#silence) | - | - | yes |
| [`key_candidates`](result-fields.md#key_candidates) | - | - | yes |
| [`tags`](result-fields.md#tags) | - | - | files only |

`tags` needs a file: `analyze_signal` accepts the name and leaves the key out. WAV files never carry the
key either, because the WAV reader does not read tags.

## Selecting features

`features=[...]` replaces the mode; it does not add to it. The result holds the always present keys and
the groups you name. What a feature needs internally is computed but not returned: `key` is derived from
chroma, yet `features=["key"]` returns no chroma keys.

```python
r = sonara.analyze_file("track.wav", mode="full", features=["Key", "silence"])
print("key" in r, "leading_silence_sec" in r, "chroma_mean" in r, "segments" in r)
# True True False False
print(r["provenance"]["requested_features"])
# ['key', 'silence']
```

- `embedding` is the one exception. It also returns the groups it is built from: `bandwidth`, `rolloff`,
  `flatness`, `contrast`, `mfcc`, `chroma`, `chords`, `dissonance` and `key`.
- Names are accepted in any case. Repeated names count once. An unknown name raises `ValueError`, and the
  message lists the valid ones.
- `features` takes a list or tuple. A plain string or a set raises `TypeError`.
- Naming an always present feature changes nothing in the result, and neither does an empty list: both
  give the keys of `"compact"`.
- A requested group can still lack a key when the value is undefined for the track.
  [How to read this reference](result-fields.md#how-to-read-this-reference) explains absent keys and `None`.

To extend a mode, build its list from the feature map:

```python
playlist = [
    row["name"]
    for row in sonara.feature_dependencies()
    if not row["opt_in_only"] and not row["full_only"]
]
r = sonara.analyze_file("track.wav", features=playlist + ["beatgrid"])
```

## Tempo range

A tempo and its double or half often fit the same music. `bpm_min` and `bpm_max` say which octave you
want: the tempo that was found is doubled or halved until it fits the range.

```python
r = sonara.analyze_file("track.wav", bpm_min=79.0, bpm_max=192.0)
print(r["bpm"], r["bpm_raw"])
```

The range is checked before the analysis. `ValueError` is raised unless all of this holds:

- both ends are given (or neither), finite, and `0 < bpm_min < bpm_max`;
- the range spans about an octave: `bpm_max + 1 >= 2 * bpm_min`. So 68 to 135 is accepted, 68 to 134 is not.

What the range changes:

- `bpm`, `beats` and what is counted on the beats follow the folded tempo. With twice the tempo there are
  about twice as many beats.
- `bpm_raw` keeps the tempo before folding, and `bpm_candidates` are not folded.
- The range takes no part in finding the tempo. It cannot repair an estimate that is wrong by another
  ratio than 2.
- Sonara's own tracker reports 30 to 320 BPM. With a range outside these limits it returns the nearest
  limit, which is neither in the range nor an octave of `bpm_raw`.
- In a range of just one octave, `bpm` can end up slightly below `bpm_min`, because the octave above it
  would exceed `bpm_max`.

The range used is stored in `provenance` as `bpm_min` and `bpm_max`. Analyze a library with one range: the
[similarity vector](#similarity) is built from the folded tempo. The algorithm and the behavior at the
edges are in [Tempo](methods/rhythm.md#tempo).

## Grid presets

`grid_mode` selects the algorithm that finds the tempo and the beats. It is independent of `mode`: it adds
no keys, it changes the values of `bpm`, `beats` and everything counted on them.

| `grid_mode` | Algorithm | Tempo |
|---|---|---|
| `"sonara"` (default) | Sonara's own beat tracker | one value for the track |
| `"normal"` | band envelopes and drum patterns | one for the track |
| `"dynamic"` | the same | follows a tempo that changes |
| `"high_precision"` | with a downbeat neural network | one for the track |
| `"high_precision_dynamic"` | with the network | follows a tempo that changes |
| `"high_precision_auto"` | with the network | picks one of the two above |

`sonara.GRID_MODES` is the tuple of these names, the default first. Names are case-sensitive.

- **License.** The three `high_precision` presets run the madmom network, whose weights may not be used
  commercially. The weights are compiled into every build, so the limit applies to the library whichever
  preset you use. See [THIRD-PARTY.md](../THIRD-PARTY.md).
- **Input.** All presets except `"sonara"` read the native channels at the native rate. A rate they cannot
  convert raises `ValueError`: they take multiples of 50 Hz from 8 to 200 kHz, so 11025 Hz fails.
- **Default range.** Without `bpm_min` and `bpm_max` these presets fold the tempo into 70 to 180 BPM. The
  exception is a high precision analysis that follows a changing tempo: it keeps its octave. The default is
  not written to `provenance`.
- **No beats found.** `beats` is empty and `bpm` is the estimate of Sonara's own tracker.
- `bpm_candidates` come from Sonara's own tracker in every preset.

Values from different presets are not interchangeable. `provenance["grid_mode"]` records which one was
used. The algorithms are described in [Grid presets](methods/rhythm.md#grid-presets).

## The result object

A `TrackAnalysis` is a `dict` with two additions:

- `result.print()` writes a readable summary of the fields that are present. It is a selection, not every
  key.
- `result.failed` is `True` for a file that failed in `analyze_batch`.

The values are plain Python objects: `float`, `int`, `str`, `list`, `tuple`, `dict` and `None`. No NumPy
types are inside, so the standard `json` module can write a result.

```python
result = sonara.analyze_file("track.wav", mode="full")
text = json.dumps(result)
restored = sonara.TrackAnalysis(json.loads(text))
print(restored["bpm"] == result["bpm"], restored.failed)
# True False
```

After a round trip through JSON:

- `json.loads` returns a plain `dict`. Wrap it in `TrackAnalysis` if you need `print()` or `failed`. The
  functions that take a record accept either.
- Pairs and triples in `bpm_candidates` and `key_candidates` come back as lists. `restored == result` is
  therefore `False`, although every value is the same.

`result.copy()` also returns a plain `dict`; `copy.copy(result)` keeps the type.

Before you reuse stored records, compare `provenance["schema_version"]` with
`sonara.ANALYSIS_SCHEMA_VERSION`. See
[Versions of stored results](architecture.md#versions-of-stored-results).

## Batch analysis

`analyze_batch` analyzes files in parallel. It returns one `TrackAnalysis` per path, in the order of
`paths`, and adds the input path to each as `path` (a `str`).

```python
def show(done, total):
    print(f"{done}/{total}")

results = sonara.analyze_batch(["track.wav", "missing.flac"], progress=show)
for r in results:
    if r.failed:
        print(r["error_kind"], r["path"])
    else:
        print(r["path"], r["bpm"])
```

A file that cannot be analyzed does not stop the batch. Its entry holds only `path`, `error` (text for
people) and `error_kind`:

| `error_kind` | Meaning | `analyze_file` raises |
|---|---|---|
| `"io"` | The file could not be opened or read, or it ended unexpectedly | `OSError` |
| `"decode"` | The audio data could not be decoded | `OSError` |
| `"unsupported_format"` | No reader for this container or codec | `NotImplementedError` |
| `"invalid_audio"` | The signal or a setting does not fit this file: empty audio, a sample that is not finite, a rate a grid preset cannot convert | `ValueError` |
| `"insufficient_data"` | Too little audio for a calculation | `ValueError` |
| `"compute"` | A calculation failed inside the analyzer | `RuntimeError` |

Branch on `error_kind`, not on the text of `error`: it contains messages of the operating system. A damaged
file is not always `"decode"`. A file whose container is not recognized is usually `"unsupported_format"`,
but `"io"` when the reader runs into its end while looking for a header. A broken `.wav` is usually
`"decode"`.

A partly damaged compressed file can also succeed without a sign of it: packets that cannot be decoded are
skipped, the audio after them moves forward, and `duration_sec` is shorter than the file.

A wrong setting (`mode`, `grid_mode`, a feature name, the tempo range) applies to all files. It raises
`ValueError` before any file is read.

`progress(done, total)` is called after every file, failed or not. `done` counts finished files, not
positions in `paths`. The calls come from worker threads. An exception raised in the callback is discarded,
`KeyboardInterrupt` included, so a callback cannot cancel the batch. A value that is not callable raises
`TypeError`.

All three analysis functions release the GIL while they work; `analyze_batch` takes it back only to call
`progress`.

## Augmenting a stored record

`augment_analysis` adds features to a stored record without repeating the whole analysis.

```text
augment_analysis(cached, features=None, *, audio_path=None, bpm_min=None, bpm_max=None)
can_augment(cached, feature)
augment_blocker(cached, feature)
feature_dependencies()
```

`cached` is a `TrackAnalysis` or a `dict` of the same form, for example from JSON. It is not modified; the
function returns a new `TrackAnalysis`.

```python
stored = json.loads(json.dumps(sonara.analyze_file("track.wav", mode="playlist")))

# Computed from the stored chroma, no audio needed.
r = sonara.augment_analysis(stored, ["key_candidates"])

# Needs the audio again.
print(sonara.augment_blocker(stored, "silence"))
# needs audio (frame_curves-class feature)
r = sonara.augment_analysis(r, ["silence"], audio_path="track.wav")
```

Whether the audio is needed depends on the feature and on what the record holds. `can_augment` returns
`True` when the record is enough. `augment_blocker` returns `None` in that case and otherwise the reason:

| Reason | Meaning |
|---|---|
| `unknown feature` | No such name |
| `needs audio (...-class feature)` | The feature cannot be computed from stored values |
| `missing evidence: ...` | It can, but this record lacks the listed fields |
| `schema version mismatch (record X, current Y)` | The record was written under another schema: analyze the audio again |
| `embedding version mismatch (record X, current Y)` | The same for the stored vector |

`feature_dependencies()` returns one dict per feature with `name`, `class`, `required_evidence` (the result
keys a calculation without audio reads) and the flags `needs_extended`, `opt_in_only` and `full_only`.

| `class` | Features | Without audio |
|---|---|---|
| `"scalars"` | `onset_density`, `key`, `key_candidates` | if the evidence is stored |
| `"embedding"` | `embedding` | if the evidence is stored, as in a `"playlist"` record |
| `"frame_curves"` | Those built from values per frame, which are not stored | never |
| `"audio"` | `zcr`, `aggression`, `fingerprint`, `loudness`, `native_dynamics`, `amplitude_envelope`, `stereo_field`, `tags` | never |

The class says what a recalculation needs. It does not say at which rate a value was measured; see
[Native rate and analysis rate](#native-rate-and-analysis-rate).

How the record changes:

- The audio is analyzed at the record's own analysis rate, tempo range and grid preset. `bpm_min` and
  `bpm_max` of the call apply only if the record stores no range. If you pass them, name `bpm` too.
  Otherwise the new values follow the range while `bpm` and `provenance` keep the old state.
- Only the keys of the named features are replaced. Naming `bpm` alone can leave a new tempo next to old
  beats: name `bpm`, `beats` and the features counted on them together.
- Name `embedding` as well when `bpm`, `beats` or another of its sources changes. If you do not, the old
  vector stays.
- `loudness` also replaces `loudness_lufs`, and the features measured on the input channels also replace
  `native_sample_rate` and `native_channels`. `bpm` also replaces the range in `provenance`.
- `embedding` adds only its own two keys here, not the groups it is built from.
- `provenance["requested_features"]` becomes the earlier list plus the names you gave. A record
  made by `mode` has no list: `"playlist"` and `"full"` count as their features, `"compact"` as none.
- **Keys that are not result keys are dropped**, including the `path` that `analyze_batch` adds. Copy your
  own keys over afterwards.

The function does not check that `audio_path` is the recording the record came from. Nor does it
notice that a basic value such as `bpm`, `beats` or `loudness_lufs` is missing: it reads 0 or an empty list
instead, and `can_augment` still returns `True`. Store all the
[always present keys](result-fields.md#always-present) with every record.

These cases raise `ValueError`: an unknown feature, a feature that needs audio without `audio_path` (the
message names each one and why), a record without `provenance["schema_version"]`, another schema version, a
value of the wrong type, an `embedding` request on a record with another embedding version, another
fingerprint version. Errors while reading `audio_path` are those of `analyze_file`.

What a store must track to know which records are current is in the
[consumer contract](consumer-contract.md).

## Similarity

```text
similarity(a, b, *, profile="default")
embedding_distance(a, b, *, profile="default")
```

Both compare two similarity vectors, which the [`embedding`](result-fields.md#embedding) feature returns.

| Function | Returns | Accepts |
|---|---|---|
| `similarity` | Score in `[0, 1]`, higher is closer; `1.0` for identical vectors | Results with an `embedding`, or the vectors |
| `embedding_distance` | Distance in `[0, 1]`, `0.0` for identical vectors | Only the vectors (list or 1-D array) |

```python
a = sonara.analyze_file("track.wav", features=["embedding"])
b = sonara.analyze_signal(stereo, sr=sr, target_sr=22050, features=["embedding"])
print(sonara.similarity(a, b))
print(sonara.similarity(a, b, profile="timbre"))
print(sonara.embedding_distance(a["embedding"], b["embedding"]))
```

`profile` selects the weights of the comparison: `"default"` balances timbre, harmony and rhythm,
`"timbre"` favors the sound over tempo and key. The stored vector is the same for both. Under one profile
both functions rank tracks in the same order, except that `similarity` is `0.0` for everything beyond a
certain distance.

Two vectors are comparable only if they come from the same embedding version, analysis rate, tempo range
and grid preset. `similarity` checks the version when both arguments are results. Nothing checks the rest.

`ValueError` is raised for an unknown profile, a result without `embedding`, different embedding versions,
vectors of different lengths, and NaN or infinity.

| Constant | Meaning |
|---|---|
| `SIMILARITY_VERSION` | Version of the vector, stored as `embedding_version` |
| `EMBEDDING_DIM` | Length of the vector, 48 |
| `SIMILARITY_PROFILES` | Dict from profile name to the version of its weights |

What the vector contains and how to read a score:
[Similarity](methods/loudness-structure-similarity.md#similarity).

## Duplicate detection

`fingerprint_match(a, b)` compares two acoustic fingerprints and returns a score in `[0, 1]`. It is meant
to recognize the same recording in different encodings, bitrates and levels, not covers, and not versions
with changed speed or pitch.

```python
a = sonara.analyze_file("track.wav", features=["fingerprint"])
b = sonara.analyze_file("track.wav", features=["fingerprint"], sr=44100)
if sonara.fingerprint_match(a, b) > 0.30:
    print("same recording")
```

Each argument is a result with a `fingerprint`, or the base64 string itself. `ValueError` is raised for
anything else, for an invalid string, and for a result whose `fingerprint_version` is not
`sonara.FINGERPRINT_VERSION`. A bare string carries no version, so store the version next to it.

- The threshold of about 0.30 is the one suggested in the source of the matcher
  ([fingerprint.rs](../sonara/src/fingerprint.rs)). The library does not apply it: check it on your own
  files.
- The matcher shifts one fingerprint against the other by at most 3 seconds. Copies with a longer
  difference at the start are not aligned.
- A signal too short for a fingerprint gives no `fingerprint` key, even when the feature was requested.
  Below about 0.7 s a fingerprint exists but is too short to match: the score is 0 even for identical audio.

Design and limits: [Fingerprint](methods/loudness-structure-similarity.md#fingerprint).

## Function reference

Functions that are not part of the analyzer. All of them are available as `sonara.name`, except the three
under [Rhythm functions](#rhythm-functions) that exist only in `sonara.feature`.

Conventions:

- Parameters after `*` are keyword-only.
- Array parameters take NumPy arrays or sequences of any numeric type and convert them to `float32`
  (`complex64` for complex spectra). Returned arrays have these types too. Unlike `analyze_signal`, these
  functions do not reject integer audio: scale it yourself.
- `y` is mono, 1-D. A spectrum has the shape `(bins, frames)`.
- Where a default is written `22050`, `sr` must be an `int`. Where it is written `22050.0`, a float is
  accepted.
- "List" below means a Python list. Single values are taken and returned as Python numbers: conversions
  such as `hz_to_midi` do not accept arrays.
- With `center=True` a signal of `n` samples has `1 + n // hop_length` frames.

The same functions are grouped in the submodules `sonara.core`, `sonara.effects` and `sonara.feature`
(`from sonara.core import stft` works). Beat, onset, chord, `mel` and analyzer functions exist only at the
top level. `sonara.util` is empty.

The Rust crate has more functions than the Python package. Harmonic-percussive separation, time stretching,
pitch shifting, dynamic time warping and tempograms, for example, are only in the
[Rust API](rust-api.md#low-level-modules).

### Audio files and signals

| Function | Purpose | Returns |
|---|---|---|
| `load(path, *, sr=22050, mono=True, offset=0.0, duration=0.0)` | Decode a file and resample it to `sr` (`0` keeps the file's rate). `offset` and `duration` are seconds; duration `0` reads to the end. The file is always decoded whole. `mono=False` raises `ValueError` for a file with several channels | `(y, sr)` |
| `stream_with_resample(path, *, block_length=64, frame_length=2048, hop_length=512, target_sr=22050, mono=True)` | Cut a file into blocks of `block_length * hop_length + frame_length` samples that start `block_length * hop_length` apart, so neighbors overlap. It decodes the whole file first and does not save memory. `mono` as in `load` | List of 1-D arrays; the last ones are shorter |
| `get_duration(path)` | Length in seconds. Formats other than WAV are decoded in full. Raises `OSError` for some compressed WAV files that `load` can read | float |
| `get_samplerate(path)` | Sample rate of the file. Formats other than WAV are decoded in full. The same `OSError` as in `get_duration` | int |
| `to_mono(y)` | Mean of the channels of a `(channels, samples)` array | `(samples,)` |
| `resample(y, *, orig_sr, target_sr)` | Change the sample rate | 1-D array |
| `tone(frequency, *, sr=22050, length=22050)` | Sine wave; `length` in samples | `(length,)` |
| `chirp(*, fmin, fmax, sr=22050, length=22050)` | Sine wave with a linear sweep | `(length,)` |
| `clicks(*, times, sr=22050, length=22050, click_freq=1000.0, click_duration=0.1)` | Short sine bursts at the given times in seconds | `(length,)` |
| `autocorrelate(y, *, max_size=None)` | Autocorrelation for lags below `max_size`: the lagged sums divided by the FFT size, `2 * len(y)` rounded up to a power of two | 1-D array |
| `lpc(y, *, order)` | Linear prediction coefficients (Levinson-Durbin on the autocorrelation); the first is 1 | `(order + 1,)` |
| `zero_crossings(y, *, threshold=0.0)` | Mark samples where the sign changes. Values up to `threshold` count as zero | bool, `(samples,)` |
| `mu_compress(x, *, mu=255.0)` | Mu-law compression, without quantization | 1-D array |
| `mu_expand(y, *, mu=255.0)` | The inverse | 1-D array |

### Spectrum functions

`hop_length=None` is a quarter of the FFT size, `win_length=None` the FFT size. Windows: `"hann"`,
`"hamming"`, `"blackman"`, `"bartlett"`, `"boxcar"`, `"kaiser"`, `"tukey"`, `"gaussian"`. Padding modes:
`"constant"`, `"edge"`, `"reflect"`, `"symmetric"`, `"linear_ramp"`.

| Function | Purpose | Returns |
|---|---|---|
| `stft(y, *, n_fft=2048, hop_length=None, win_length=None, window="hann", center=True, pad_mode="constant")` | Short-time Fourier transform | Complex, `(1 + n_fft // 2, frames)` |
| `istft(stft_matrix, *, hop_length=None, win_length=None, window="hann", center=True, length=None)` | Inverse. Give `length` to get exactly that many samples | 1-D array |
| `magphase(d, *, power=1.0)` | Split into `abs(d) ** power` and unit phase | `(magnitude, phase)`, shape of `d` |
| `phase_vocoder(d, *, rate, hop_length=None)` | Change the number of frames; `rate` above 1 is faster | Complex, `(bins, frames)` |
| `griffinlim(s_mag, *, n_iter=32, hop_length=None, win_length=None, window="hann")` | Signal from a magnitude spectrum, phase estimated | 1-D array |
| `pcen(s, *, sr=22050.0, hop_length=512, gain=0.98, bias=2.0, power=0.5, time_constant=0.06, eps=1e-06)` | Per-channel energy normalization | Shape of `s` |
| `salience(s, freqs, *, harmonics, weights=None, fill_value=0.0)` | Weighted sum of the bins nearest to the harmonics of each bin. `harmonics` are integers. A harmonic above the last bin reads the last bin; `fill_value` has no effect | Shape of `s` |
| `interp_harmonics(s, freqs, *, harmonics, fill_value=0.0)` | Spectrum read at multiples of each bin's frequency, one block of rows per harmonic | `(len(harmonics) * bins, frames)` |
| `f0_harmonics(s, freqs, f0, *, harmonics, fill_value=0.0)` | Spectrum read at the harmonics of a pitch curve; `f0` has one value per frame. Frames without pitch hold `fill_value` | `(len(harmonics), frames)` |

### Decibels and weighting

| Function | Purpose | Returns |
|---|---|---|
| `power_to_db(s, *, ref_power=1.0, amin=1e-10, top_db=80.0)` | Power to dB. Values more than `top_db` below the maximum are raised to that floor; `top_db=0` turns this off | Shape of `s` (2-D) |
| `amplitude_to_db(s, *, ref_amplitude=1.0, amin=1e-05, top_db=80.0)` | Amplitude to dB, same floor | Shape of `s` (2-D) |
| `db_to_power(s_db, *, ref_power=1.0)` | dB to power | Shape of `s_db` (2-D) |
| `db_to_amplitude(s_db, *, ref_amplitude=1.0)` | dB to amplitude | Shape of `s_db` (2-D) |
| `perceptual_weighting(s, frequencies, *, kind="A")` | Add the weighting curve to each frame. The curve is in dB, so `s` must be in dB as well: apply `power_to_db` first | Shape of `s` (2-D) |
| `A_weighting(frequencies)` | A curve in dB for a 1-D array of Hz | 1-D array |
| `B_weighting(frequencies)` | B curve | 1-D array |
| `C_weighting(frequencies)` | C curve | 1-D array |
| `D_weighting(frequencies)` | D curve | 1-D array |
| `Z_weighting(frequencies)` | Flat: zeros | 1-D array |
| `frequency_weighting(frequencies, *, kind="A")` | Curve by letter: A, B, C, D or Z | 1-D array |
| `multi_frequency_weighting(frequencies, kinds)` | Several curves, one per row | `(len(kinds), len(frequencies))` |

### Constant-Q functions

`fmin=None` is 32.7032 Hz (C1). Between octaves the signal is thinned to half the rate without a low-pass
filter, so strong high frequencies can alias into the lower octaves.

| Function | Purpose | Returns |
|---|---|---|
| `cqt(y, *, sr=22050, hop_length=512, fmin=None, n_bins=84, bins_per_octave=12, filter_scale=1.0)` | Constant-Q transform | Complex, `(n_bins, frames)` |
| `vqt(y, *, sr=22050, hop_length=512, fmin=None, n_bins=84, bins_per_octave=12, filter_scale=1.0, gamma=0.0)` | Variable-Q transform; `gamma` above 0 widens the low bands | Complex, `(n_bins, frames)` |
| `hybrid_cqt(y, *, sr=22050, hop_length=512, fmin=None, n_bins=84, bins_per_octave=12, filter_scale=1.0)` | The same calculation as `cqt` | Complex, `(n_bins, frames)` |
| `pseudo_cqt(y, *, sr=22050, hop_length=512, fmin=None, n_bins=84, bins_per_octave=12, filter_scale=1.0)` | Magnitude of `cqt` | `(n_bins, frames)` |
| `icqt(cq, *, sr=22050, hop_length=512, fmin=None, bins_per_octave=12, filter_scale=1.0)` | Approximate inverse. The level of the original is not restored | 1-D array |
| `griffinlim_cqt(cq_mag, *, sr=22050, hop_length=512, fmin=None, bins_per_octave=12, n_iter=32)` | Signal from a constant-Q magnitude, built on `icqt` | 1-D array |

### Spectral features

These functions take either the signal `y` or a spectrum `S`. If both are given, `S` is used; with neither
they raise `ValueError`. **The kind of spectrum differs**, and `n_fft` must match the one `S` was made with.

| Function | `S` is | Returns |
|---|---|---|
| `melspectrogram(*, y=None, S=None, sr=22050.0, n_fft=2048, hop_length=512, n_mels=128, fmin=0.0, fmax=0.0, power=2.0)` | power spectrum (`power` is then ignored) | `(n_mels, frames)` |
| `mfcc(*, y=None, S=None, sr=22050.0, n_mfcc=20, n_fft=2048, hop_length=512, n_mels=128, fmin=0.0, fmax=0.0)` | mel power spectrum, not in dB: the function takes the logarithm itself | `(n_mfcc, frames)`, at most `n_mels` rows |
| `chroma_stft(*, y=None, S=None, sr=22050.0, n_fft=2048, hop_length=512, n_chroma=12, tuning=0.0)` | power spectrum | `(n_chroma, frames)`, the maximum of each frame is 1 |
| `spectral_centroid(*, y=None, S=None, sr=22050.0, n_fft=2048, hop_length=512)` | magnitude spectrum | Hz, `(1, frames)` |
| `rms(*, y=None, S=None, frame_length=2048, hop_length=512)` | power spectrum; the result is the root of the mean over the bins and does not equal the RMS of the signal | `(1, frames)` |

`mel(*, sr=22050.0, n_fft=2048, n_mels=128, fmin=0.0, fmax=0.0, htk=False, norm="slaney")` returns the mel
filter bank, `(n_mels, 1 + n_fft // 2)`. Any `norm` other than `"slaney"` leaves the triangles at height 1.
In all these functions `fmax=0.0` means half the sample rate.

```python
y, sr = sonara.load("track.wav")
power = np.abs(sonara.stft(y)) ** 2
mel_power = sonara.melspectrogram(S=power, sr=sr)
coefficients = sonara.mfcc(S=mel_power, sr=sr, n_mfcc=13)
mel_db = sonara.power_to_db(mel_power)
```

### Rhythm functions

`y` or `onset_envelope` is required; the envelope is used if both are given.

| Function | Purpose | Returns |
|---|---|---|
| `onset_strength(y, *, sr=22050, hop_length=512)` | Onset envelope: rise of the mel spectrum in dB | 1-D array |
| `onset_strength_method(y, *, sr=22050, hop_length=512, method="spectral_flux")` | Envelope by `"spectral_flux"` (same as above), `"energy"`, `"phase"` or `"complex"`. The last three usually place an onset two frames later at the default hop (one to three) | 1-D array |
| `onset_detect(*, y=None, onset_envelope=None, sr=22050, hop_length=512, backtrack=False, delta=0.07, wait=0)` | Onsets as peaks of the envelope. `wait` is the least distance in frames, `0` picks about 30 ms. `backtrack` moves each one back to the preceding minimum | List of frames |
| `beat_track(*, y=None, onset_envelope=None, sr=22050, hop_length=512, start_bpm=120.0, tightness=100.0, trim=True, bpm_min=None, bpm_max=None)` | Tempo and beats, with the [tempo range](#tempo-range) of the analyzer. The analyzer tracks beats on another envelope, so its beats can differ | `(bpm, list of frames)` |
| `tempo_curve(beat_frames, *, sr=22050, hop_length=512, smooth=None)` | Tempo between neighboring beats; `smooth` is the window of a median filter. Limited to whole frames, unlike the `tempo_curve` of a result | List, one value fewer than beats |
| `tempo_variability(tempo_curve)` | Standard deviation divided by the mean | float |

Only in `sonara.feature`:

| Function | Purpose | Returns |
|---|---|---|
| `tempo(*, y=None, onset_envelope=None, sr=22050, hop_length=512, start_bpm=120.0, max_tempo=320.0)` | Rough tempo from an autocorrelation at whole-frame lags. `beat_track` and the analyzer are finer | float, BPM |
| `metrogram(*, y=None, onset_envelope=None, sr=22050, hop_length=512, win_length=384)` | Strength of 2 to 7 beats per bar over time. An envelope shorter than `win_length` raises `ValueError` | `(6, frames)` |
| `detect_time_signature(metrogram)` | Strongest row of a metrogram. Not the method behind the `time_signature` of a result | `(label, confidence)` |

### Tonal functions

`power_spec` is a power spectrum `(bins, frames)`, `freqs` the frequency of each bin. Chord labels are
`"C"`, `"C#m"` and so on: major and minor triads only, and `"N"` for a segment without any peak.

| Function | Purpose | Returns |
|---|---|---|
| `hpcp(power_spec, freqs, *, n_harmonics=4, min_freq=40.0, max_freq=5000.0, peak_threshold=0.0, max_peaks=50)` | Pitch class profile from spectral peaks | `(12, frames)`, each frame sums to 1, or to 0 without a peak |
| `chords_from_beats(hpcp, beats)` | One chord per segment between beat frames, including the parts before the first and after the last beat | List of labels |
| `chords_from_frames(hpcp, *, segment_frames=10)` | One chord per block of frames. Digital silence is labeled `"N"` | List of labels |
| `chord_descriptors(chords, duration_sec)` | Summary of a chord list | Dict: `predominant_chord`, `chord_change_rate` (per second), `n_unique` |
| `dissonance(power_spec, freqs, *, peak_threshold=0.0, max_peaks=50)` | Mean sensory dissonance of the frames | float, 0 to 1 |
| `dissonance_from_peaks(peaks_freq, peaks_mag)` | The same for one set of peaks; both lists have the same length | float, 0 to 1 |

```python
freqs = sonara.fft_frequencies(sr=sr, n_fft=2048)
profile = sonara.hpcp(power, freqs)
bpm, beats = sonara.beat_track(y=y, sr=sr)
chords = sonara.chords_from_beats(profile, beats)
```

### Pitch functions

`hop_length=None` is a quarter of `frame_length` or `n_fft`.

| Function | Purpose | Returns |
|---|---|---|
| `yin(y, *, fmin, fmax, sr=22050, frame_length=2048, hop_length=None, trough_threshold=0.1)` | Fundamental frequency per frame (YIN), frames not padded. NaN marks frames with no candidate, such as silence; noise still gets a value. `frame_length` must exceed `sr / fmin` | Hz, `(frames,)` |
| `pyin(y, *, fmin, fmax, sr=22050, frame_length=2048, hop_length=None)` | Pitch with voicing (probabilistic YIN), frames centered. `f0` lies on a grid of 10 steps per semitone and is NaN in unvoiced frames | `(f0, voiced, probability)`, each `(frames,)` |
| `piptrack(y, *, sr=22050, n_fft=2048, hop_length=None)` | Interpolated peaks of the spectrum; bins without a peak hold 0 | `(pitches, magnitudes)`, each `(bins, frames)` |
| `estimate_tuning(*, y=None, sr=22050, n_fft=None, resolution=None, bins_per_octave=None)` | Commonest deviation of the clear spectral peaks between 150 and 4000 Hz from the A4 = 440 Hz scale; the [`tuning`](result-fields.md#tuning) feature is another method. Without `y`: 0.0 | float |
| `pitch_tuning(pitches, *, resolution=None, bins_per_octave=None)` | The same for a list of frequencies | float |

The last two return a fraction of a bin from -0.5 up to 0.5, in steps of `resolution` (default 0.01). With the
default 12 `bins_per_octave` a bin is a semitone. `resolution` must be between 0 and 1.

### Effects

| Function | Purpose | Returns |
|---|---|---|
| `trim(y, *, top_db=60.0, frame_length=2048, hop_length=512)` | Remove silence at both ends. Silence is more than `top_db` below the loudest frame; the cut falls on frame positions. A silent signal gives an empty array | `(trimmed, (start, end))`, samples |
| `split(y, *, top_db=60.0, frame_length=2048, hop_length=512)` | Parts that are not silent | List of `(start, end)`, samples |
| `split_with_constraints(y, *, sr=22050, top_db=60.0, frame_length=2048, hop_length=512, min_silence_duration=None, min_signal_duration=None)` | `split`, then join parts divided by a shorter silence and drop shorter parts. Durations in seconds | List of `(start, end)`, samples |
| `melody_separate(y, *, sr=22050, fmin=65.0, fmax=2100.0, n_harmonics=10, n_fft=2048, hop_length=512)` | Split into melody and the rest by a mask on the harmonics of the `pyin` pitch. A wrong pitch puts the melody into the rest | `(melody, rest)`, length of `y` |

### Time, frames and samples

Lists in, lists out. Indices are whole and not negative.

| Function | Purpose | Returns |
|---|---|---|
| `frames_to_samples(frames, *, hop_length=512)` | Frame to sample index | List of int |
| `frames_to_time(frames, *, sr=22050.0, hop_length=512)` | Frame index to seconds | List of float |
| `samples_to_frames(samples, *, hop_length=512)` | Sample to frame index, rounded down | List of int |
| `samples_to_time(samples, *, sr=22050.0)` | Sample index to seconds | List of float |
| `time_to_frames(times, *, sr=22050.0, hop_length=512)` | Seconds to frame, rounded down. A time from `frames_to_time` can come back one frame lower | List of int |
| `time_to_samples(times, *, sr=22050.0)` | Seconds to sample index, rounded to the nearest | List of int |
| `blocks_to_frames(blocks, *, block_length, hop_length=512)` | Block to frame index. In the three block functions `block_length` is in samples, in `stream_with_resample` in frames | List of int |
| `blocks_to_samples(blocks, *, block_length)` | Block to sample index | List of int |
| `blocks_to_time(blocks, *, block_length, sr=22050.0)` | Block index to seconds | List of float |
| `samples_like(n_frames, *, hop_length=512)` | Sample index of each of `n_frames` frames | Integer array, `(n_frames,)` |
| `times_like(n_frames, *, sr=22050.0, hop_length=512)` | Time of each frame in seconds | `(n_frames,)` |

For a result, use its own rate and hop:

```python
result = sonara.analyze_file("track.wav")
p = result["provenance"]
beat_times = sonara.frames_to_time(result["beats"], sr=p["sample_rate"], hop_length=p["hop_length"])
```

### Frequency tables

| Function | Purpose | Returns |
|---|---|---|
| `fft_frequencies(*, sr=22050.0, n_fft=2048)` | Center frequency of each FFT bin | `(1 + n_fft // 2,)`, Hz |
| `mel_frequencies(*, n_mels=128, fmin=0.0, fmax=11025.0, htk=False)` | Frequencies evenly spaced in mel | `(n_mels,)`, Hz |
| `cqt_frequencies(n_bins, *, fmin=32.7032, bins_per_octave=12)` | Frequencies of constant-Q bins | `(n_bins,)`, Hz |
| `tempo_frequencies(n_bins, *, hop_length=512, sr=22050.0)` | Tempo of each autocorrelation lag; lag 0 gives 0 | `(n_bins,)`, BPM |
| `fourier_tempo_frequencies(*, sr=22050.0, win_length=384, hop_length=512)` | Tempo of each bin of a Fourier tempogram | `(1 + win_length // 2,)`, BPM |

### Pitch conversion

`a4=None` means 440 Hz. Note names need an octave: `"A4"`, `"C#3"`, `"Bb3"`. MIDI note 60 is `"C4"`.
Names are written with sharps.

| Function | Purpose | Returns |
|---|---|---|
| `hz_to_mel(freq, *, htk=False)` | Hz to mel, on the Slaney scale or the HTK one | float |
| `mel_to_hz(mel, *, htk=False)` | The inverse | float |
| `hz_to_midi(freq, *, a4=None)` | Hz to fractional MIDI number; NaN for 0 and below | float |
| `midi_to_hz(midi, *, a4=None)` | MIDI number to Hz | float |
| `note_to_hz(note, *, a4=None)` | Note name to Hz | float |
| `note_to_midi(note)` | Note name to MIDI number | float |
| `midi_to_note(midi)` | Nearest note name. The octave is wrong for negative numbers | str |
| `hz_to_note(freq, *, a4=None)` | Nearest note name; empty for 0 and below | str |
| `hz_to_octs(freq, *, tuning=0.0, bins_per_octave=12, a4=None)` | Octaves above A0; A4 is 4.0 | float |
| `octs_to_hz(octs, *, tuning=0.0, bins_per_octave=12, a4=None)` | The inverse | float |
| `A4_to_tuning(a4, *, bins_per_octave=12)` | Concert pitch in Hz to an offset in bins | float |
| `tuning_to_A4(tuning, *, bins_per_octave=12)` | The inverse | float |

### Notation and intervals

Svara functions name the pitch class relative to `sa`. `_h` gives Hindustani names, `_c` Carnatic ones.
`abbr` has no effect. Carnatic names come from a fixed table with one name per semitone, so a degree with
two possible names always gets the same one.

| Function | Purpose | Returns |
|---|---|---|
| `key_to_notes(key)` | Notes of a scale. The form is `"C:maj"` or `"A:min"` (natural minor), not the `"C major"` of a result. Black keys are all sharps or all flats, not spelled by the key | List of 7 str |
| `key_to_degrees(key)` | Semitones of the scale above its root | List of 7 int |
| `mela_to_degrees(mela)` | Semitones of melakarta 1 to 72 | List of 7 int |
| `mela_to_svara(mela)` | Carnatic svara names of a melakarta | List of 7 str |
| `list_mela()` | Names of the 72 melakartas, in order | List of str |
| `thaat_to_degrees(thaat)` | Semitones of a thaat, by name | List of 7 int |
| `list_thaat()` | Names of the 10 thaats | List of str |
| `hz_to_svara_h(freq, *, sa=261.63, abbr=True)` | Svara of a frequency; `sa` in Hz | str |
| `hz_to_svara_c(freq, *, sa=261.63, abbr=True)` | As above, Carnatic | str |
| `midi_to_svara_h(midi, *, sa=60.0, abbr=True)` | Svara of a MIDI number; `sa` as a MIDI number | str |
| `midi_to_svara_c(midi, *, sa=60.0, abbr=True)` | As above, Carnatic | str |
| `note_to_svara_h(note, *, sa="C4", abbr=True)` | Svara of a note name | str |
| `note_to_svara_c(note, *, sa="C4", abbr=True)` | As above, Carnatic | str |
| `fifths_to_note(fifths)` | Note after that many fifths up from C, written with sharps: -2 is `"A#"` | str |
| `hz_to_fjs(freq, *, ref_freq=261.63)` | Interval above `ref_freq`, folded into an octave, by name: `"P5"`, `"m3"`. An interval outside its table of 12 is returned as the ratio in digits. Not full FJS notation | str |
| `interval_to_fjs(interval)` | The same for a ratio, with a table of 7 names and no minor intervals | str |
| `interval_frequencies(n_bins, *, fmin=32.7, intervals, bins_per_octave=12)` | Frequencies from a list of ratios, repeated in each octave. Set `bins_per_octave` to the number of ratios: missing steps are filled with the ratio 1 | `(n_bins,)`, Hz |
| `pythagorean_intervals(*, bins_per_octave=12)` | Ratios from stacked fifths, sorted | `(bins_per_octave,)` |
| `plimit_intervals(*, p=5, bins_per_octave=12)` | The smallest ratios above 1 built from primes up to `p`. For `p` of 5 and above they crowd just above 1 and do not form a scale over the octave; primes above 5 are not used | At most `(bins_per_octave,)` |

### Constants

| Name | Meaning |
|---|---|
| `ANALYSIS_SCHEMA_VERSION` | Schema of the records this build writes, see `provenance["schema_version"]` |
| `FINGERPRINT_VERSION` | Fingerprint format, see [Duplicate detection](#duplicate-detection) |
| `GRID_MODES` | Names of the [grid presets](#grid-presets) |
| `SIMILARITY_VERSION`, `EMBEDDING_DIM`, `SIMILARITY_PROFILES` | See [Similarity](#similarity) |
| `__version__` | Version of the package, written the Cargo way: a development build ends in `-dev1`, not `.dev1` |

## Display

`sonara.display` draws with matplotlib, which is not installed with Sonara. The module loads on first use.
Without matplotlib it still imports, but its functions raise `ImportError`.

| Function | Purpose | Returns |
|---|---|---|
| `specshow(data, *, x_coords=None, y_coords=None, x_axis=None, y_axis=None, sr=22050, hop_length=512, n_fft=None, fmin=None, fmax=None, ax=None, **kwargs)` | Draw a 2-D array. `kwargs` go to `Axes.pcolormesh` | `QuadMesh` |
| `waveshow(y, *, sr=22050, ax=None, **kwargs)` | Draw a 1-D signal over time. `kwargs` go to `Axes.plot` | List of `Line2D` |
| `cmap(data=None, robust=True, cmap_seq="magma", cmap_div="coolwarm")` | Pick a colormap: `cmap_div` if the data has both signs, else `cmap_seq`. `robust` has no effect | `Colormap` |

- `x_axis`: `"time"` or `"s"`, `"ms"`, `"frames"`, `None`. `"ms"` scales the axis without a label.
- `y_axis`: `"linear"` or `"hz"`, `"log"`, `"mel"`, `"chroma"`, `"tonnetz"`, `None`.
- The frequency axis is in Hz only for `"linear"`, `"hz"` and `"log"` and only if `n_fft` is given.
  Otherwise it counts bins, although the label says Hz. `"mel"` always counts bands.
- `fmin` and `fmax` have no effect. Pass `x_coords` and `y_coords` for other axes; they hold the edges of
  the cells, one more than there are columns or rows.

With matplotlib installed there are also four axis formatters: `TimeFormatter`, `NoteFormatter`,
`ChromaFormatter` and `TonnetzFormatter`. `HAS_MATPLOTLIB` tells whether it was found.

```python
if sonara.display.HAS_MATPLOTLIB:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    sonara.display.specshow(mel_db, x_axis="time", y_axis="mel", sr=sr, ax=ax)
    fig.savefig("mel.png")
```

## Errors

| Exception | Raised for |
|---|---|
| `ValueError` | An invalid setting, name or range; audio that is empty or not finite; arrays that do not fit together; too little data; a record or vector that cannot be used |
| `TypeError` | An argument of the wrong type; integer audio in the analyzer; an array with the wrong number of dimensions |
| `OSError` | A file that cannot be opened, read or decoded |
| `NotImplementedError` | A container or codec without a reader |
| `RuntimeError` | A calculation that failed |
| `OverflowError` | A negative number where a count or rate is expected |
| `ImportError` | `sonara.display` without matplotlib |

`analyze_batch` reports the errors of single files as entries, see [Batch analysis](#batch-analysis).

The low-level functions do not check every argument. A zero `hop_length` or arrays of mismatched size can
raise `pyo3_runtime.PanicException`. It derives from `BaseException`, so `except Exception` does not catch
it. The analyzer turns such failures into `RuntimeError`.
