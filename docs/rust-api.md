# Rust API

The `sonara` crate decodes audio, analyzes it and returns a typed `TrackAnalysis`. It has no Python
dependency. This page covers the Rust side only. The meaning, unit and range of each value are in the
[result reference](result-fields.md); its key names match the field names of `TrackAnalysis`, with a
few differences listed under [Reading the result](#reading-the-result).

## Adding the crate

The crate is not published from this repository on crates.io. Depend on it by path or by Git commit.

With a checkout next to your project:

```toml
[dependencies]
sonara = { path = "../sonara/sonara" }
ndarray = "0.17"

[patch.crates-io]
hound = { path = "../sonara/vendor/hound-3.5.1" }
```

With a Git dependency, pin a commit so that a stored result can be traced to the code that made it:

```toml
[dependencies]
sonara = { git = "https://github.com/MeteorBurn/sonara", rev = "<commit>" }
ndarray = "0.17"

[patch.crates-io]
hound = { git = "https://github.com/MeteorBurn/sonara", rev = "<commit>" }
```

Public signatures use `ndarray` array types, and the crate does not re-export `ndarray`. Your own
`ndarray` must therefore be a compatible version, 0.17.

### The patched `hound`

`hound` reads WAV files. The copy in `vendor/hound-3.5.1` skips the pad byte after a RIFF chunk of
odd length that it does not know; the crates.io release of the same version does not. Cargo reads
`[patch]` only from the root of the workspace being built, so the patch in this repository has no
effect in yours. Repeat it, as above, in your workspace root.

Without the patch, `hound` can fail on a WAV file that has such a chunk before its audio data. Then:

- `analyze_file`, `analyze_batch` and `core::audio::load` try the file again with Symphonia, so it can
  still be decoded.
- `core::audio::get_duration` and `core::audio::get_samplerate` have no second decoder for `.wav` files
  and return the error.

The release profile of this repository (fat LTO, one codegen unit) does not carry over either. Set
your own.

### License

The crate is licensed `MIT AND CC-BY-NC-SA-4.0`. The second part covers the madmom network weights,
which are compiled into every build and may not be used commercially without permission. See
[THIRD-PARTY.md](../THIRD-PARTY.md).

## Analyzing audio

The functions are in `sonara::analyze`:

```rust
pub fn analyze_file(path: &Path, sr: u32, config: &AnalysisConfig) -> Result<TrackAnalysis>;

pub fn analyze_channels(
    channels: ArrayView2<Float>,
    channels_sr: u32,
    sr: u32,
    config: &AnalysisConfig,
) -> Result<TrackAnalysis>;

pub fn analyze_signal(
    y: ArrayView1<Float>,
    sr: u32,
    config: &AnalysisConfig,
) -> Result<TrackAnalysis>;

pub fn analyze_batch(
    paths: &[&Path],
    sr: u32,
    config: &AnalysisConfig,
) -> Vec<Result<TrackAnalysis>>;

pub fn analyze_batch_with<F>(
    paths: &[&Path],
    sr: u32,
    config: &AnalysisConfig,
    on_done: F,
) -> Vec<Result<TrackAnalysis>>
where
    F: Fn(usize, usize) + Sync;
```

`Float` is `f32`, and `Result` is `sonara::Result`.

| Function | Input | `sr` |
|---|---|---|
| `analyze_file` | an audio file | analysis rate; `0` keeps the file's own rate |
| `analyze_channels` | an array of shape `(channels, samples)` at `channels_sr` | analysis rate; `0` keeps `channels_sr` |
| `analyze_signal` | one channel | rate of `y`, which is also the analysis rate; `0` is an error |
| `analyze_batch`, `analyze_batch_with` | files, analyzed in parallel | as in `analyze_file` |

There is no default rate in Rust. The Python functions default to 22050 Hz; pass `22050` to get the
same results.

Analyze a file:

```rust
use std::path::Path;

use sonara::analyze::{analyze_file, playlist};

fn main() -> sonara::Result<()> {
    let track = analyze_file(Path::new("track.wav"), 22050, &playlist())?;
    println!("{:.2} BPM, confidence {:.2}", track.bpm, track.bpm_confidence);
    if let Some(key) = &track.key {
        println!("{key}");
    }
    Ok(())
}
```

Some values are measured on the input as it arrives, at its own rate: loudness, dynamics, the stereo
field, aggression and the grid presets other than `Sonara`. If your audio is already in memory, pass all
its channels to `analyze_channels` unchanged. Resampling it first can change all of these values, and
mixing it to mono most of them.

```rust
use ndarray::Array2;
use sonara::analyze::{analyze_channels, full};

fn main() -> sonara::Result<()> {
    let rate = 44100;
    // Two channels, five seconds: 220 Hz on the left, 330 Hz on the right.
    let stereo = Array2::from_shape_fn((2, rate as usize * 5), |(channel, i)| {
        let hz = [220.0_f32, 330.0][channel];
        0.3 * (2.0 * std::f32::consts::PI * hz * i as f32 / rate as f32).sin()
    });

    let track = analyze_channels(stereo.view(), rate, 22050, &full())?;
    println!("{:.1} LUFS", track.loudness_lufs);
    println!("side ratio {:?}", track.stereo_side_ratio);
    Ok(())
}
```

A batch returns one entry per path, in the order of the paths. A file that fails is an `Err` in its own
place and does not stop the others. `on_done(done, total)` runs on worker threads after each file, in
the order of completion, so keep it short.

```rust
use std::path::{Path, PathBuf};

use sonara::analyze::{analyze_batch_with, compact};

fn main() -> sonara::Result<()> {
    let files: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let paths: Vec<&Path> = files.iter().map(PathBuf::as_path).collect();

    let config = compact();
    config.validate()?;
    let results = analyze_batch_with(&paths, 22050, &config, |done, total| {
        eprintln!("{done}/{total}");
    });

    for (path, result) in paths.iter().zip(results) {
        match result {
            Ok(track) => println!("{}: {:.2} BPM", path.display(), track.bpm),
            Err(error) => println!("{}: {error}", path.display()),
        }
    }
    Ok(())
}
```

`validate()` checks the feature names and the tempo range. Every analysis function calls it, so a bad
setting in a batch otherwise appears once per file.

## Configuration

`AnalysisConfig` has five public fields and implements `Default`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `mode` | `AnalysisMode` | `Compact` | which features to return: `Compact`, `Playlist` or `Full` |
| `features` | `Option<HashSet<String>>` | `None` | an explicit list of features; overrides `mode` |
| `bpm_min`, `bpm_max` | `Option<Float>` | `None` | range into which `bpm` is folded by octaves; set both or neither |
| `grid_mode` | `GridMode` | `Sonara` | the algorithm behind `bpm`, `beats` and the values counted on them |

`compact()`, `playlist()` and `full()` return a configuration with that mode and the other defaults.
`analysis_feature_names()` lists the accepted feature names, which are not case-sensitive. An unknown
name is an error. For what each mode contains, see [Modes](python-api.md#modes); for the features, see
the [result reference](result-fields.md).

A tempo range needs finite values with `0 < bpm_min < bpm_max` and `bpm_max + 1 >= 2 * bpm_min`.

`GridMode` has the variants `Sonara`, `Normal`, `Dynamic`, `HighPrecision`, `HighPrecisionDynamic` and
`HighPrecisionAuto`. `GridMode::ALL` lists them, `as_str()` gives the name used in stored results, and
the type parses from that name. It is `#[non_exhaustive]`, so a `match` on it needs a wildcard arm. The
presets other than `Sonara` accept channel rates that are multiples of 50 Hz from 8 to 200 kHz, and fold
into 70-180 BPM when no range is set. See [Grid presets](methods/rhythm.md#grid-presets).

```rust
use std::collections::HashSet;
use std::path::Path;

use sonara::analyze::{analyze_file, AnalysisConfig, GridMode};

fn main() -> sonara::Result<()> {
    let config = AnalysisConfig {
        features: Some(HashSet::from(["beatgrid".to_string(), "key".to_string()])),
        bpm_min: Some(70.0),
        bpm_max: Some(180.0),
        grid_mode: GridMode::Normal,
        ..Default::default()
    };
    let track = analyze_file(Path::new("track.wav"), 22050, &config)?;
    println!("{:.2} BPM, {:?}", track.bpm, track.key);
    println!("{} beats", track.beats.len());
    Ok(())
}
```

## Reading the result

`TrackAnalysis` is a plain struct with public fields. Values that every analysis computes, such as
`duration_sec`, `bpm`, `beats`, `rms_mean` and `loudness_lufs`, are not wrapped in `Option`, except the
frame statistics that travel with them (`rms_std`, `spectral_centroid_iqr` and similar) and the native
rate and channel count. Everything else is an `Option`.

In Rust `None` has two meanings: the feature was not requested, or its value is undefined or
undecidable on this track. The Python dictionary separates the two only for the four keys that can be
`None`; every other undefined value is a missing key there too. In Rust, look at `provenance`, or at the confidence that belongs to the value: `tuning_confidence` and
`rhythm_level_confidence` are `Some` whenever their feature ran.

These fields differ from the keys of the Python dictionary:

| Rust | Difference |
|---|---|
| `provenance` | the fields of `AnalysisProvenance` are always there; `requested_features`, `bpm_min` and `bpm_max` are `None` when not set, where Python leaves the key out. `mode` and `grid_mode` are enums |
| `fingerprint` | `Option<Vec<u32>>`, not a base64 string |
| number of beats | not a field (`n_beats` in Python); use `beats.len()` |
| fingerprint version | not a field; it is the constant `sonara::fingerprint::FINGERPRINT_VERSION` |
| `segments`, `chord_events`, `tags` | `SegmentEvent`, `ChordEvent` and `TrackTags` values |

### Provenance and time

`AnalysisProvenance` records how the result was made:

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | `u32` | `ANALYSIS_SCHEMA_VERSION` of the build that made the result |
| `sample_rate` | `u32` | analysis rate in Hz |
| `hop_length` | `usize` | samples between two frames |
| `mode` | `AnalysisMode` | the configured mode, even when a feature list overrode it |
| `requested_features` | `Option<Vec<String>>` | the explicit feature list, sorted; `None` for a mode run |
| `bpm_min`, `bpm_max` | `Option<Float>` | the configured tempo range |
| `grid_mode` | `GridMode` | the algorithm behind the beats |

`beats`, `onset_frames`, `downbeats` and `four_bar_starts` are frame indices. Four methods convert them
with the rate and hop in `provenance`:

| Method | Returns |
|---|---|
| `frame_to_sec(frame)` | `Float` |
| `beats_sec()` | `Vec<Float>` |
| `onsets_sec()` | `Vec<Float>` |
| `downbeats_sec()` | `Option<Vec<Float>>`; `None` without the `beatgrid` feature |

These times are rounded to whole frames, about 23 ms apart at 22050 Hz. For beat times before that
rounding, request `beatgrid` and read `beat_times_sec`, an `Option<Vec<f64>>`.

```rust
use std::collections::HashSet;
use std::path::Path;

use sonara::analyze::{analyze_file, AnalysisConfig};

fn main() -> sonara::Result<()> {
    let config = AnalysisConfig {
        features: Some(HashSet::from(["beatgrid".to_string(), "structure".to_string()])),
        ..Default::default()
    };
    let track = analyze_file(Path::new("track.wav"), 22050, &config)?;

    if let Some(times) = &track.beat_times_sec {
        println!("first beats: {:?}", times.iter().take(4).collect::<Vec<_>>());
    }
    if let Some(bars) = track.downbeats_sec() {
        println!("{} bars", bars.len());
    }
    for section in track.segments.iter().flatten() {
        println!("{:.1}-{:.1} s, strength {:?}", section.start_sec, section.end_sec, section.strength);
    }
    Ok(())
}
```

The crate does not serialize results. If you store them, keep `provenance` with the values and read the
[consumer contract](consumer-contract.md) for when a stored record is stale.

## Augmenting a stored record

`augment_analysis` adds features to an existing `TrackAnalysis` and returns a changed copy.

```rust
pub fn augment_analysis(
    cached: &TrackAnalysis,
    features: &[&str],
    audio: Option<&Path>,
    config: &AnalysisConfig,
) -> Result<TrackAnalysis>;

pub fn can_augment(cached: &TrackAnalysis, feature: &str) -> bool;

pub fn augment_blocker(cached: &TrackAnalysis, feature: &str) -> Option<AugmentBlocker>;

pub fn feature_dependencies() -> impl Iterator<Item = FeatureDependency>;

pub fn feature_dependency(name: &str) -> Option<FeatureDependency>;
```

`onset_density`, `key`, `key_candidates` and `embedding` can be computed from a record alone when it
holds the fields they read. `can_augment` answers that for one record, and `augment_blocker` gives the
reason when it cannot be done:

| `AugmentBlocker` | Reason |
|---|---|
| `UnknownFeature` | no such feature |
| `NeedsAudio(DependencyClass)` | the feature is measured on the audio or on per-frame values, which a record does not keep |
| `SchemaVersionMismatch { record, current }` | the record comes from another analysis schema |
| `EmbeddingVersionMismatch { record, current }` | the record holds an embedding of another layout |
| `MissingEvidence(Vec<&'static str>)` | the record lacks these fields |

For features that need the audio, pass the file in `audio`. It is analyzed once, at the rate in the
record's provenance, and only the requested features are copied. Without a path the call fails and names
each feature that stopped it. A version mismatch is an error with or without audio.

The tempo range and the grid mode come from the record, not from `config`, so that the new values agree
with the old ones. The range in `config` is used only when the record has none.

```rust
use std::path::Path;

use sonara::analyze::{analyze_file, augment_analysis, can_augment, playlist};

fn main() -> sonara::Result<()> {
    let path = Path::new("track.wav");
    let config = playlist();
    let record = analyze_file(path, 22050, &config)?;

    // A playlist record holds all that the embedding reads: no audio needed.
    assert!(can_augment(&record, "embedding"));
    let record = augment_analysis(&record, &["embedding"], None, &config)?;

    // Loudness is measured on the audio.
    assert!(!can_augment(&record, "loudness"));
    let record = augment_analysis(&record, &["loudness"], Some(path), &config)?;

    println!("{:?} dBTP", record.true_peak_db);
    println!("{:?}", record.provenance.requested_features);
    Ok(())
}
```

`feature_dependencies()` lists every feature with its `DependencyClass` and the fields it can be
recomputed from. Use it to plan which stored records need the audio again.

## Similarity and fingerprints

The two answer different questions. `sonara::similarity` compares how tracks sound;
`sonara::fingerprint` tells whether two files hold the same recording. How both work, and where they
fail, is described in the [method page](methods/loudness-structure-similarity.md#similarity).

```rust
// sonara::similarity
pub fn embed(a: &TrackAnalysis) -> Vec<Float>;
pub fn distance(a: &[Float], b: &[Float]) -> Float;
pub fn similarity(a: &[Float], b: &[Float]) -> Float;
pub fn distance_with_profile(a: &[Float], b: &[Float], profile: SimilarityProfile) -> Float;
pub fn similarity_with_profile(a: &[Float], b: &[Float], profile: SimilarityProfile) -> Float;

// sonara::fingerprint
pub fn compute(y: ArrayView1<Float>, sr: u32) -> Vec<u32>;
pub fn match_score(a: &[u32], b: &[u32]) -> f32;
pub fn encode_base64(fp: &[u32]) -> String;
pub fn decode_base64(s: &str) -> Option<Vec<u32>>;
```

Request the `embedding` and `fingerprint` features rather than calling `embed` and `compute`: `embed`
puts neutral values in place of missing fields without reporting it. `distance` is 0 for identical
vectors and at most 1. `similarity` is 1 for identical vectors and at least 0; sorting by either gives
the same order, except that all pairs beyond a fixed distance share the similarity 0.
`SimilarityProfile` is `Default` or `Timbre` and parses with `SimilarityProfile::from_name`.

```rust
use std::collections::HashSet;
use std::path::Path;

use sonara::analyze::{analyze_file, AnalysisConfig};
use sonara::fingerprint::match_score;
use sonara::similarity::{similarity_with_profile, SimilarityProfile};

fn main() -> sonara::Result<()> {
    let config = AnalysisConfig {
        features: Some(HashSet::from(["embedding".to_string(), "fingerprint".to_string()])),
        ..Default::default()
    };
    // Compared with itself here; use a second file in practice.
    let a = analyze_file(Path::new("track.wav"), 22050, &config)?;
    let b = a.clone();

    if let (Some(x), Some(y)) = (&a.embedding, &b.embedding) {
        println!("similarity {:.2}", similarity_with_profile(x, y, SimilarityProfile::Timbre));
    }
    if let (Some(x), Some(y)) = (&a.fingerprint, &b.fingerprint) {
        println!("same recording: {:.2}", match_score(x, y));
    }
    Ok(())
}
```

These functions take bare slices and cannot check versions. Store `embedding_version` with a vector and
`FINGERPRINT_VERSION` with a fingerprint, and compare only equal versions. Compare embeddings only
between tracks analyzed at the same rate, with the same tempo range and the same grid mode.

## Low-level modules

The modules below can be used without the track analysis. The last column names functions and types that
have no Python binding. The analysis has its own per-frame code, so a value from a standalone function
can differ from the field with a similar name.

| Module | For | Also in Python | Rust only |
|---|---|---|---|
| `core::audio` | decoding, resampling, test signals | `load`, `to_mono`, `resample`, `get_duration`, `get_samplerate`, `stream_with_resample`, `autocorrelate`, `lpc`, `zero_crossings`, `clicks`, `tone`, `chirp`, `mu_compress`, `mu_expand` | `load_with_tags`, `stream`, `StreamResampler` |
| `core::spectrum` | STFT and level conversion | `stft`, `istft`, `magphase`, `power_to_db`, `db_to_power`, `amplitude_to_db`, `db_to_amplitude`, `perceptual_weighting`, `phase_vocoder`, `griffinlim`, `pcen` | `stft_power`, `spectrogram`, `iirt`, `fmt`, `reassigned_spectrogram` |
| `core::fft` | real FFT with cached plans | - | `rfft`, `irfft`, `rfft_alloc`, `irfft_alloc`, `max_columns_in_block` |
| `core::constantq` | constant-Q and variable-Q transforms | `cqt`, `vqt`, `hybrid_cqt`, `pseudo_cqt`, `icqt`, `griffinlim_cqt` | - |
| `core::pitch` | pitch and tuning of a signal | `yin`, `pyin`, `piptrack`, `estimate_tuning`, `pitch_tuning` | - |
| `core::harmonic` | energy at harmonics | `salience`, `interp_harmonics`, `f0_harmonics` | - |
| `core::convert` | units of frequency, time and pitch; frequency weighting | `hz_to_mel`, `frames_to_time`, `note_to_hz`, `mel_frequencies` and the rest of the module | - |
| `core::notation`, `core::intervals` | scales, svara, interval sets | `key_to_notes`, `mela_to_svara`, `interval_frequencies` and the rest | - |
| `dsp::windows` | window functions | - | `get_window`, `hann`, `hamming`, `blackman`, `bartlett`, `boxcar`, `kaiser`, `tukey`, `gaussian` |
| `dsp::iir`, `dsp::extrema` | IIR filtering, local extrema | - | `lfilter`, `filtfilt`, `sosfiltfilt`, `argrelmax`, `argrelmin` |
| `filters` | filter banks | `mel` | `chroma`, `constant_q_lengths`, `cq_to_chroma`, `semitone_filterbank`, `diagonal_filter`, `get_window`, `window_bandwidth`, `window_sumsquare` |
| `feature::spectral` | spectral features per frame | `melspectrogram`, `mfcc`, `chroma_stft`, `spectral_centroid`, `rms` | `spectral_bandwidth`, `spectral_rolloff`, `spectral_flatness`, `spectral_contrast`, `zero_crossing_rate`, `tonnetz`, `poly_features` |
| `feature::rhythm` | tempograms and meter | `tempo`, `metrogram`, `detect_time_signature` (all in `sonara.feature`) | `tempogram`, `fourier_tempogram`, `tempogram_ratio`, `meter_from_beats` |
| `feature::inverse` | audio from mel or MFCC | - | `mel_to_stft`, `mel_to_audio`, `mfcc_to_mel`, `mfcc_to_audio` |
| `onset` | onset envelope and detection | `onset_strength`, `onset_strength_method`, `onset_detect` | `onset_strength_multi`, `onset_backtrack` |
| `beat` | beat tracking | `beat_track`, `tempo_curve`, `tempo_variability` | `beat_track_detailed`, `beat_track_detailed_with_dp_envelope`, `plp`; `beat_track_with_bpm_range` is `beat_track` with a tempo range in Python |
| `beatgrid` | grid offset, bars and stability from beats | - | `analyze_grid`, `analyze_grid_low_mid`, `detect_downbeats`, `detect_downbeats_low_mid`, `detect_downbeats_phrase`, `beat_numbers`, `grid_offset`, `grid_stability` |
| `tonal` | pitch-class profile, chords, dissonance | `hpcp`, `chords_from_beats`, `chords_from_frames`, `chord_descriptors`, `dissonance`, `dissonance_from_peaks` | `hpcp_and_dissonance` |
| `perceptual` | key from a mean chroma vector | - | `detect_key`, `detect_key_candidates`, `format_key`, `camelot`, `key_camelot` |
| `native_dynamics`, `loudness_ext` | loudness and dynamics of a signal | - | `ebur128`, `native_dynamics`, `true_peak_db`, `replaygain_db` |
| `similarity` | the similarity vector | `similarity`, `distance` (`embedding_distance`), both with a profile argument | `embed`, `SimilarityProfile` |
| `fingerprint` | duplicate detection | `match_score` (`fingerprint_match`) | `compute`, `encode_base64`, `decode_base64` |
| `structure` | sections from the arrays of the analysis | - | `analyze_structure` |
| `effects` | editing and separation of a signal | `trim`, `split`, `split_with_constraints`, `melody_separate` | `hpss`, `harmonic`, `percussive`, `time_stretch`, `pitch_shift`, `remix`, `preemphasis`, `deemphasis` |
| `decompose` | separation of a spectrogram | - | `hpss`, `decompose_nmf`, `nn_filter` |
| `segment` | recurrence matrices | - | `recurrence_matrix`, `cross_similarity`, `recurrence_to_lag`, `lag_to_recurrence`, `path_enhance`, `subsegment` |
| `sequence` | alignment and decoding | - | `dtw`, `dtw_backtracking`, `rqa`, `viterbi`, `viterbi_discriminative`, `viterbi_binary`, `transition_uniform`, `transition_loop`, `transition_cycle`, `transition_local` |
| `util::utils`, `util::matching` | framing, normalization, peaks, matching | - | `frame`, `normalize`, `peak_pick`, `softmask`, `sync`, `match_events`, `match_intervals` and others |

Two functions do less than their names suggest. `reassigned_spectrogram` returns the ordinary power
spectrogram, without reassignment. `subsegment` ignores its data argument and divides each segment into
equal parts.

The Python names and defaults are in the [function reference](python-api.md#function-reference).

```rust
use std::path::Path;

use sonara::core::audio;
use sonara::effects;

fn main() -> sonara::Result<()> {
    // Mono, at 22050 Hz, from the start (0.0) to the end (duration 0.0).
    let (y, sr) = audio::load(Path::new("track.wav"), 22050, true, 0.0, 0.0)?;
    let (harmonic, percussive) = effects::hpss(y.view(), 31, 1.0)?;
    println!("{} and {} samples at {sr} Hz", harmonic.len(), percussive.len());
    Ok(())
}
```

`load` returns mono only: `mono = false` is an error for a file with more than one channel. A signal
loaded this way has lost its channels, so use `analyze_file` for the analysis of a file.

## Errors

All functions that can fail return `sonara::Result<T>`, an alias for `Result<T, sonara::SonaraError>`.

| Variant | Raised for |
|---|---|
| `AudioFile(String)` | a file that cannot be opened or read |
| `UnsupportedFormat(String)` | a container or codec without a decoder |
| `Decode(String)` | a file that is recognized but cannot be decoded |
| `InvalidParameter { param, reason }` | a bad argument: a feature name, a tempo range, a zero rate, a record that cannot be augmented |
| `ShapeMismatch { expected, got }` | arrays whose sizes do not fit together |
| `InvalidAudio(String)` | an empty signal, or one with NaN or infinite samples |
| `InsufficientData { needed, got }` | a signal too short for the operation |
| `Fft(String)` | a failure in the FFT or the resampler |
| `Numerical(String)` | a failure inside a computation, including a panic caught during an analysis |
| `ConvergenceFailed { iterations }`, `NoPitchDetected` | defined, but not returned by any function at present |

The `analyze_*` functions catch a panic inside the analysis and return it as `Numerical`, so one file
cannot stop a batch. This needs unwinding: with `panic = "abort"` in your profile the process ends.

## Cargo features

No feature is enabled by default. All decoders and the madmom network are always built in.

| Feature | Effect |
|---|---|
| `accelerate` | `ndarray` matrix products use BLAS from Apple's Accelerate framework; for macOS |
| `bench-internals` | exposes internals for this repository's benchmark tools; not a public interface |
