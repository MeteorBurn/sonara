//! Fused audio analysis pipeline.
//!
//! Computes all common audio features in a single optimized pass,
//! eliminating redundant STFT computation.
//!
//! ## Modes
//!
//! - **Compact** (default): core signal features — tempo, beats, onsets, RMS,
//!   centroid, ZCR, dynamic range. ~3ms per 10s track.
//! - **Playlist**: everything needed for playlist generation — adds spectral
//!   features, MFCCs, chroma, plus perceptual features (energy, danceability,
//!   key, valence, acousticness). ~11ms per 10s track.
//! - **Full**: every registered feature — Playlist plus `tempo_curve`,
//!   `time_signature` and all opt-in families (see `FEATURE_REGISTRY`). `tags`
//!   is file-only: it is read by `analyze_file` / `analyze_batch`.
//!
//! ## Inputs
//!
//! A file and a signal take one path, [`analyze_channels`]: loudness, dynamics
//! and the stereo field are measured on the channels at their own rate, then
//! the channels are mixed to mono and resampled to the analysis rate for
//! everything else.
//!
//! ## Algorithms
//!
//! All features use their most accurate algorithms by default:
//! - **Chroma**: proper chroma filterbank (sparse projection)
//! - **Spectral contrast**: log-spaced frequency bands with partial sort
//! - **HPCP / chords**: spectral peak detection with harmonic weighting (Gomez 2006)
//! - **Dissonance**: Sethares (1998) Plomp-Levelt model
//! - All features are fused into a single FFT pass to minimize cache pressure.
//!
//! ## Where things live
//!
//! - `registry`: the feature names, the modes and what each feature depends on
//!   (`FEATURE_REGISTRY`).
//! - `config`: the request, `AnalysisConfig`, and the presets.
//! - `track_analysis`: the result, `TrackAnalysis`, its provenance and the schema version.
//! - `input`: the entry points and what is measured on the input's own channels.
//! - `tables`: the cache of the filterbanks and other tables the pass reuses between calls;
//!   the feature files build them.
//! - `frame_pass`: the per-frame loop.
//! - `pipeline`: `analyze_signal_inner`, the track-level values and the assembly of the result.
//! - `augment`: recomputing features onto a stored record.
//!
//! The formulas are not here: they are in `crate::feature`, `crate::onset`, `crate::beat`,
//! `crate::beatgrid`, `crate::tonal`, `crate::perceptual`, `crate::mood`, `crate::vocal`,
//! `crate::native_dynamics`, `crate::loudness_ext`, `crate::structure`, `crate::fingerprint`
//! and `crate::similarity`.

pub(crate) mod augment;
pub(crate) mod config;
pub(crate) mod frame_pass;
pub(crate) mod input;
pub(crate) mod pipeline;
pub(crate) mod registry;
pub(crate) mod tables;
#[cfg(test)]
pub(crate) mod test_support;
pub(crate) mod track_analysis;

pub use crate::core::audio::TrackTags;
pub use crate::structure::SegmentEvent;
pub use crate::tonal::ChordEvent;

pub use self::augment::{augment_analysis, augment_blocker, can_augment, AugmentBlocker};
pub use self::config::{compact, full, playlist, AnalysisConfig, GridMode};
#[cfg(feature = "bench-internals")]
pub use self::input::analyze_file_with_rhythm_envelopes;
pub use self::input::{
    analyze_batch, analyze_batch_with, analyze_channels, analyze_file, analyze_signal,
};
pub use self::registry::{
    analysis_feature_names, canonical_feature_name, feature_dependencies, feature_dependency,
    AnalysisMode, DependencyClass, FeatureDependency,
};
pub use self::track_analysis::{AnalysisProvenance, TrackAnalysis, ANALYSIS_SCHEMA_VERSION};
