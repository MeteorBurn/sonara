# Architecture

This page is for people who read or change the code: what the parts are, how audio becomes a result,
and which file does what. Decisions and their reasons are recorded separately in
[docs/decisions](decisions/README.md).

## Workspace

| Part | Path | Content |
|---|---|---|
| `sonara` crate | `sonara/` | all signal processing, decoding and the track analysis; usable from Rust alone |
| `sonara-python` crate | `sonara-python/` | PyO3 bindings, built as the extension module `sonara._sonara` |
| Python package | `python/sonara/` | the public `import sonara`: wrappers with defaults, the `TrackAnalysis` dictionary class, type stubs, plotting |
| Vendored `hound` | `vendor/hound-3.5.1/` | the WAV reader with one fix, used through `[patch.crates-io]` |

Maturin builds the bindings and the Python package into one wheel. The extension uses Python's stable
ABI for CPython 3.10 and later (`abi3-py310`).

### Boundaries

- PyO3 and NumPy stay in `sonara-python`. The core crate must not depend on them, directly or through
  another crate. Rust applications use the core without Python.
- The default features of the core crate contain no machine-learning runtime. The one trained model, the
  madmom network behind the high-precision grid presets, is evaluated by code in this repository
  (`rekordbox/high_precision/network.rs`) with its weights compiled in.
- The core works in `f32` (`sonara::Float`) and passes the sample rate explicitly.

The first two are commitments to users of the crate; see
[Standing boundaries](consumer-contract.md#standing-boundaries--what-sonara-undertakes-to-hold).

## Path of the signal

Every input takes the same path. A file is decoded to its channels; an array already is channels; a mono
signal is one channel. The code is in `sonara/src/analyze/`.

```mermaid
flowchart TD
    file["Audio file"] --> decode["Decode"]
    decode --> channels["Channels at the native rate"]
    array["Array of samples"] --> channels
    channels --> measure["Measures on the channels"]
    channels --> mono["Mono mix"]
    mono --> resample["Resample to the analysis rate"]
    resample --> frames["Fused frame pass"]
    frames --> track["Track-level values"]
    resample --> track
    measure --> track
    track --> result["TrackAnalysis"]
    decode -. "tags" .-> result
    result -. "stored record" .-> augment["Augment"]
    augment --> result
    augment -. "not enough stored" .-> decode
```

1. **Decode** (`core/audio/decode.rs`). A `.wav` file goes to `hound` first and to Symphonia if `hound`
   rejects it. Every other format goes to Symphonia. File tags are read here, and only on request.
2. **Measure the channels** (`measure_channels` in `input.rs`). Loudness, dynamics, the amplitude
   envelope, the stereo field, aggression and the beat grid of a preset other than `sonara` are taken
   from the input at its own rate, before the common mix and resampling. The integrated loudness is always
   measured; the rest only when requested.
3. **Mix and resample** (`input.rs`, `core/audio/resample.rs`). The channels are averaged to mono and
   resampled to the analysis rate if it differs. Everything below reads this one signal.
4. **Frame pass** (`frame_pass.rs`). The signal is padded and cut into frames of 2048 samples with a hop
   of 512. One FFT per frame gives every per-frame value that was requested. Frames are computed in
   parallel, in bounded chunks, and accumulated in frame order.
5. **Track-level values** (`analyze_signal_inner` in `pipeline.rs`). From the per-frame series: onset
   envelopes, tempo, beats and onsets; means and other statistics; key, chords, meter, bars and
   sections. The fingerprint and the meter also read the signal itself. When a grid preset is chosen, its
   grid from step 2 replaces the tracked beats and tempo here, before anything is counted on them.
6. **Assemble**. The values go into `TrackAnalysis` with the provenance. The similarity vector is built
   last, from the finished fields. Values computed only as a dependency of another feature are removed.

**Augment** (`augment.rs`) starts from a stored result. It computes a feature from the stored fields when
they are enough, with the same functions as the pipeline. Otherwise it runs the whole path again on the
file, for the missing features only, and copies their fields into the record.

The frame pass is shared because separate functions would each repeat the FFT. A new feature that needs
a spectrum joins this pass instead of making its own. The formula stays in the file of its feature. For
this reason a feature can exist twice: once in the pass, and once as a standalone function with its own
parameters (`feature/spectral.rs`), which the analysis does not call.

## Module map

Paths are relative to `sonara/src/`.

**Track analysis**

| Path | Content |
|---|---|
| `lib.rs` | the crate's modules and root re-exports |
| `analyze.rs` | module overview and the public names of `sonara::analyze` |
| `analyze/registry.rs` | modes, feature names, and what each feature needs |
| `analyze/config.rs` | `AnalysisConfig`, `GridMode`, the ready-made configurations |
| `analyze/input.rs` | `analyze_file`, `analyze_channels`, `analyze_signal`, `analyze_batch`; measures on the channels |
| `analyze/tables.rs` | cache of filter banks and other tables, kept between calls |
| `analyze/frame_pass.rs` | the loop over frames |
| `analyze/pipeline.rs` | track-level values and assembly of the result |
| `analyze/track_analysis.rs` | `TrackAnalysis`, `AnalysisProvenance`, the schema version |
| `analyze/augment.rs` | adding features to a stored record |
| `analyze/pipeline_tests.rs`, `analyze/test_support.rs` | tests and their helpers |

**Descriptors**

| Path | Content |
|---|---|
| `onset.rs` | onset envelopes and onset detection |
| `beat.rs` | tempo estimate, beat tracking, tempo curve |
| `beatgrid.rs` | bars, 4-bar blocks, grid offset and stability |
| `rekordbox.rs`, `rekordbox/` | the grid presets other than `sonara`; private |
| `tonal.rs` | harmonic pitch-class profile, chords, dissonance |
| `perceptual.rs` | key, key candidates, Camelot codes |
| `structure.rs` | sections, intro and outro |
| `native_dynamics.rs` | EBU R128 loudness, peaks, crest factors, amplitude envelope |
| `loudness_ext.rs` | true peak and ReplayGain-style gain |
| `similarity.rs` | the similarity vector and its distances |
| `fingerprint.rs` | the fingerprint and its matching |
| `feature/frame_basics.rs` | power, centroid, RMS, bandwidth, rolloff and flatness of one frame |
| `feature/frame_stats.rs` | spread, change and quantiles of a per-frame series; dynamic range |
| `feature/chroma.rs`, `feature/contrast.rs`, `feature/mfcc.rs`, `feature/mel_bands.rs` | the features of the same names |
| `feature/spectral_shape.rs`, `feature/spectral_texture.rs`, `feature/tuning.rs` | the features of the same names |
| `feature/hpss.rs` | the percussive share of the spectrum |
| `feature/rhythm.rs` | the meter of the analysis; standalone tempograms and metrogram |
| `feature/rhythm_levels.rs` | strength of the eighth-note and one-and-a-half levels |
| `feature/silence.rs`, `feature/zero_crossing.rs` | silence at both ends; zero crossings and the check for bad samples |
| `feature/stereo_field.rs` | side share and channel correlation |
| `feature/aggression.rs`, `feature/sharpness.rs`, `feature/roughness.rs` | the aggression components and the two psychoacoustic measures behind them |
| `feature/spectral.rs`, `feature/inverse.rs` | standalone spectral features; reconstruction from mel and MFCC |

**Building blocks**

| Path | Content |
|---|---|
| `core/audio.rs`, `core/audio/` | decoding, tags, resampling, streaming, time-domain helpers |
| `core/fft.rs`, `core/spectrum.rs`, `core/constantq.rs` | FFT, STFT and constant-Q transforms |
| `core/pitch.rs`, `core/harmonic.rs` | pitch estimation, harmonics |
| `core/convert.rs`, `core/notation.rs`, `core/intervals.rs` | units, scales and intervals |
| `dsp/` | windows, IIR filters, local extrema |
| `filters.rs` | mel, chroma and other filter banks |
| `effects.rs`, `decompose.rs` | separation, stretching, trimming; matrix decomposition |
| `segment.rs`, `sequence.rs` | recurrence matrices; DTW and Viterbi |
| `util/` | framing, normalization, peak picking, matching |
| `types.rs`, `error.rs` | shared types; `SonaraError` |

**Bindings and package**

| Path | Content |
|---|---|
| `sonara-python/src/lib.rs` | registration of the module's functions |
| `sonara-python/src/analyze.rs` | the analysis, batch and augment functions |
| `sonara-python/src/record_dict.rs` | `TrackAnalysis` to a dictionary and back; decides which keys exist |
| `sonara-python/src/error.rs` | `SonaraError` to Python exceptions and `error_kind` |
| `sonara-python/src/array.rs` | array arguments of any NumPy type |
| other files in `sonara-python/src/` | bindings of the core module with the same name |
| `python/sonara/__init__.py`, `__init__.pyi` | public functions with defaults; type stubs |
| `python/sonara/_result.py` | the Python `TrackAnalysis` class |
| `python/sonara/display.py` | plotting, needs matplotlib |

**Outside the library**

| Path | Content |
|---|---|
| `sonara/models/madmom/` | network weights and their license |
| `sonara/tests/`, `tests/python/` | Rust integration tests; Python test scripts |
| `tests/fixtures/`, `tests/reference_data/` | small input files; stored reference values |
| `sonara/benches/`, `sonara/examples/`, `examples/` | benchmarks and example programs |
| `scripts/` | the checks described in [CONTRIBUTING.md](../CONTRIBUTING.md), and the converter of the network weights |

## Feature registry

`FEATURE_REGISTRY` in `analyze/registry.rs` has one row per feature. Name checks, modes, provenance and
augmenting all read this table, and Python resolves names through it too. A row holds:

| Column | Use |
|---|---|
| `name` | the name accepted in `features` |
| `needs_extended` | the feature needs the extended frame pass, which adds chroma, contrast, pitch-class profiles and more to each frame |
| `opt_in_only` | left out of `compact` and `playlist`; computed in `full` or on request |
| `full_only` | left out of `playlist`, although not marked opt-in |
| `class` | what the value can be recomputed from |
| `required_evidence` | the stored fields that a recomputation reads |

Selection works in two steps. `AnalysisConfig::wants` says whether a feature is computed for its own
sake: with an explicit list only the listed features count, otherwise the mode decides. In `compact` it
is false for every feature, whatever the flags of the row: that mode returns only the values that every
run computes. `needs_extended` says whether the request needs the extended pass.

An explicit list returns the listed features and the values that every run reports. What was computed
only to serve them is dropped: `key` needs the chroma, but the result has no `chroma_mean` unless
`chroma` was named. The one exception is `embedding`, which also returns the groups listed in
`EMBEDDING_COMPONENTS`.

The registry does not describe dependencies between features during a fresh run. Those are in
`pipeline.rs`: `structure`, for example, makes it find the bars and the meter, without returning them.

This is what a change to the tempo or the beats reaches:

```mermaid
flowchart TD
    mel["Mel spectrogram"] --> envelopes["Onset envelopes"]
    envelopes --> beats["bpm, beats"]
    preset["Grid preset"] -. "replaces" .-> beats
    beats --> curve["tempo_curve"]
    beats --> levels["rhythm_levels"]
    envelopes --> levels
    signal["Mono signal"] --> meter["Meter: time_signature"]
    beats --> meter
    beats --> chords["chords"]
    hpcp["Pitch-class profile"] --> chords
    beats --> bars["Bar starts: beatgrid"]
    meter --> bars
    mel --> bars
    chroma["Chroma"] --> bars
    bars --> structure["structure"]
    mel --> structure
```

The similarity vector is left out: it reads `bpm`, `beats`, the rate of chord changes and most of the
spectral and tonal values. `grid_stability` always describes the beats of Sonara's own tracker, also under
another preset.

The dependency columns answer another question, whether a stored record is enough:

| Class | Recomputed from |
|---|---|
| `Audio` | the samples or the file |
| `FrameCurves` | per-frame values, which are dropped after the analysis; needs the audio |
| `Scalars` | the stored fields in `required_evidence` |
| `Embedding` | the stored fields in `required_evidence`, with a check of the embedding version |

`feature_dependencies()` gives this table to callers.

## Versions of stored results

Three constants tell whether stored values can be used with the current build:

| Constant | Defined in | Identifies | Stored as |
|---|---|---|---|
| `ANALYSIS_SCHEMA_VERSION` | `analyze/track_analysis.rs` | the meaning and units of the fields | `provenance.schema_version` |
| `SIMILARITY_VERSION` | `similarity.rs` | layout, normalization and default weights of the similarity vector | `embedding_version` |
| `FINGERPRINT_VERSION` | `fingerprint.rs` | the format of the fingerprint | `fingerprint_version` in Python; in Rust the caller stores the constant |

They are separate because the vector and the fingerprint are compared between records, while the schema
version concerns one record. The timbre weights of the similarity have a version of their own,
`SIMILARITY_PROFILE_TIMBRE_VERSION`. They are applied when two vectors are compared, so a stored vector
does not depend on them.

An added field does not change the schema version. A record can therefore have the current schema
and still lack a feature; [Per-feature freshness](consumer-contract.md#per-feature-freshness) says
how to tell. `augment_analysis` refuses a record with another schema version. The full rules are in
the [consumer contract](consumer-contract.md#versioning).
