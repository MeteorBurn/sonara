//! Augment: recompute named features onto a cached record, without the audio when the
//! record holds enough, and move a feature's fields from a fresh result into it.

use std::collections::HashSet;
use std::path::Path;

use super::config::AnalysisConfig;
use super::input::{analyze_file, catch_analysis_panic};
use super::registry::{
    analysis_feature_names, canonical_feature_name, feature_spec, DependencyClass,
    EMBEDDING_EVIDENCE,
};
use super::track_analysis::{TrackAnalysis, ANALYSIS_SCHEMA_VERSION};
use crate::error::{Result, SonaraError};
use crate::perceptual;
use crate::types::Float;

// ============================================================
// Augment: recompute named features onto a cached record
// ============================================================

/// Why a feature cannot be recomputed decode-free from a given cached
/// [`TrackAnalysis`] — the machine-readable reason behind a `false` from
/// [`can_augment`]. See [`augment_blocker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AugmentBlocker {
    /// The name is not in the public feature registry (see
    /// [`analysis_feature_names`]).
    UnknownFeature,
    /// The feature's [`DependencyClass`] is `Audio` or `FrameCurves`: its
    /// inputs are not persisted on any record, so recomputation needs the
    /// decoded audio again (the [`augment_analysis`] audio fallback).
    NeedsAudio(DependencyClass),
    /// The record was produced under a different result schema; its stored
    /// fields may not mean what a recompute expects. Re-analyze instead of
    /// augmenting.
    SchemaVersionMismatch { record: u32, current: u32 },
    /// The record carries an embedding of a different layout version than
    /// this build's [`crate::similarity::SIMILARITY_VERSION`];
    /// embedding-consuming recomputation refuses to silently mix eras.
    EmbeddingVersionMismatch { record: u32, current: u32 },
    /// Decode-free evidence fields absent/empty on this record. Evidence is
    /// per-record, not per-feature: emission suppression means two records of
    /// the same schema version can differ in what they carry.
    MissingEvidence(Vec<&'static str>),
}

impl AugmentBlocker {
    /// Human-readable reason, prefixed with the feature name (used by
    /// [`augment_analysis`]'s no-audio error).
    fn describe(&self, feature: &str) -> String {
        match self {
            Self::UnknownFeature => format!("{feature}: unknown feature"),
            Self::NeedsAudio(class) => {
                format!("{feature}: {class:?}-class feature needs the decoded audio")
            }
            Self::SchemaVersionMismatch { record, current } => {
                format!("{feature}: record schema_version {record} != current {current}")
            }
            Self::EmbeddingVersionMismatch { record, current } => {
                format!("{feature}: record embedding_version {record} != current {current}")
            }
            Self::MissingEvidence(fields) => {
                format!("{feature}: missing evidence field(s) {}", fields.join(", "))
            }
        }
    }
}

/// Is a declared evidence field actually present on this record?
///
/// `Option` fields must be `Some`; `Option<Vec<_>>` fields must additionally
/// be non-empty (a `Some(vec![])` carries no evidence). Always-computed core
/// fields (`bpm`, `beats`, `onset_frames`, the scalar means) count as present
/// — an empty `beats`/`onset_frames` is legitimate data (e.g. a drone), not
/// absence. Unknown names fail closed (`false`); the registry tripwire test
/// pins every declared evidence name to a real field.
fn evidence_present(record: &TrackAnalysis, field: &str) -> bool {
    match field {
        // Always-computed core fields.
        "duration_sec"
        | "bpm"
        | "beats"
        | "onset_frames"
        | "onset_density"
        | "dynamic_range_db"
        | "loudness_lufs"
        | "spectral_centroid_mean" => true,
        "spectral_bandwidth_mean" => record.spectral_bandwidth_mean.is_some(),
        "spectral_rolloff_mean" => record.spectral_rolloff_mean.is_some(),
        "spectral_flatness_mean" => record.spectral_flatness_mean.is_some(),
        "spectral_contrast_mean" => record
            .spectral_contrast_mean
            .as_ref()
            .is_some_and(|v| !v.is_empty()),
        "mfcc_mean" => record.mfcc_mean.as_ref().is_some_and(|v| !v.is_empty()),
        "chroma_mean" => record.chroma_mean.as_ref().is_some_and(|v| !v.is_empty()),
        "dissonance" => record.dissonance.is_some(),
        "chord_change_rate" => record.chord_change_rate.is_some(),
        "key" => record.key.is_some(),
        _ => false,
    }
}

/// Blocker for assembling the similarity embedding from this record — the
/// evidence + version check of the `embedding` feature.
fn embedding_evidence_blocker(record: &TrackAnalysis) -> Option<AugmentBlocker> {
    if let Some(version) = record.embedding_version {
        if version != crate::similarity::SIMILARITY_VERSION {
            return Some(AugmentBlocker::EmbeddingVersionMismatch {
                record: version,
                current: crate::similarity::SIMILARITY_VERSION,
            });
        }
    }
    let missing: Vec<&'static str> = EMBEDDING_EVIDENCE
        .iter()
        .copied()
        .filter(|field| !evidence_present(record, field))
        .collect();
    if missing.is_empty() {
        None
    } else {
        Some(AugmentBlocker::MissingEvidence(missing))
    }
}

/// Why `feature` cannot be recomputed decode-free from `cached`, or `None`
/// when [`augment_analysis`] can do it without audio.
///
/// The check is double: class and evidence are validated
/// against this record AND the record's versions are validated against this
/// build (`schema_version` vs [`ANALYSIS_SCHEMA_VERSION`]; a recorded
/// `embedding_version` vs [`crate::similarity::SIMILARITY_VERSION`] for the
/// embedding class).
pub fn augment_blocker(cached: &TrackAnalysis, feature: &str) -> Option<AugmentBlocker> {
    let Some(spec) = feature_spec(feature) else {
        return Some(AugmentBlocker::UnknownFeature);
    };
    if cached.provenance.schema_version != ANALYSIS_SCHEMA_VERSION {
        return Some(AugmentBlocker::SchemaVersionMismatch {
            record: cached.provenance.schema_version,
            current: ANALYSIS_SCHEMA_VERSION,
        });
    }
    match spec.class {
        DependencyClass::Audio | DependencyClass::FrameCurves => {
            Some(AugmentBlocker::NeedsAudio(spec.class))
        }
        DependencyClass::Embedding => embedding_evidence_blocker(cached),
        DependencyClass::Scalars => {
            let missing: Vec<&'static str> = spec
                .required_evidence
                .iter()
                .copied()
                .filter(|field| !evidence_present(cached, field))
                .collect();
            if missing.is_empty() {
                None
            } else {
                Some(AugmentBlocker::MissingEvidence(missing))
            }
        }
    }
}

/// Can `feature` be recomputed decode-free from this cached record?
///
/// `true` iff the feature's [`DependencyClass`] is `Scalars`/`Embedding`,
/// every [`FeatureDependency::required_evidence`](crate::analyze::FeatureDependency::required_evidence) field is actually present
/// on **this** record (evidence is per-record: emission suppression means two
/// same-version records can differ), and the record's versions match this
/// build. `false` for unknown names. [`augment_blocker`] returns the reason.
pub fn can_augment(cached: &TrackAnalysis, feature: &str) -> bool {
    augment_blocker(cached, feature).is_none()
}

/// Decode-free recompute of one feature onto `out` (evidence pre-checked by
/// the caller). Calls the same pure functions the fused pipeline calls, on
/// the cached fields, at the record's own rate — so results are bit-identical
/// to a direct pipeline run over the same audio.
fn recompute_decode_free(out: &mut TrackAnalysis, name: &str) {
    match name {
        "onset_density" => {
            out.onset_density = out.onset_frames.len() as Float / out.duration_sec;
        }
        "key" => {
            let chroma = out.chroma_mean.as_ref().expect("evidence checked");
            let kr = perceptual::detect_key(chroma);
            let (key, confidence, camelot) = perceptual::key_fields(&kr);
            out.key = Some(key);
            out.key_confidence = Some(confidence);
            out.key_camelot = camelot;
        }
        "key_candidates" => {
            let chroma = out.chroma_mean.as_ref().expect("evidence checked");
            out.key_candidates = Some(
                perceptual::detect_key_candidates(chroma)
                    .into_iter()
                    .map(|kc| (kc.key, kc.camelot.to_string(), kc.score))
                    .collect(),
            );
        }
        "embedding" => {
            let emb = crate::similarity::embed(out);
            out.embedding = Some(emb);
            out.embedding_version = Some(crate::similarity::SIMILARITY_VERSION);
        }
        other => unreachable!("decode-free recompute for non-Scalars/Embedding feature {other}"),
    }
}

/// Copy the fields a feature emits from a fresh fallback analysis into the
/// augmented clone. Only the named feature's fields move — everything else on
/// `out` is preserved.
pub(crate) fn merge_feature_fields(out: &mut TrackAnalysis, fresh: &TrackAnalysis, name: &str) {
    // A group measured on the channels brings the rate and channel count it
    // was measured at.
    if matches!(
        name,
        "loudness" | "native_dynamics" | "amplitude_envelope" | "stereo_field"
    ) {
        out.native_sample_rate = fresh.native_sample_rate;
        out.native_channels = fresh.native_channels;
    }
    match name {
        "bpm" => {
            out.bpm = fresh.bpm;
            out.bpm_raw = fresh.bpm_raw;
            out.bpm_confidence = fresh.bpm_confidence;
            out.bpm_candidates = fresh.bpm_candidates.clone();
            // The recomputed bpm was folded with the fallback's effective
            // range; keep the provenance describing the value it carries.
            out.provenance.bpm_min = fresh.provenance.bpm_min;
            out.provenance.bpm_max = fresh.provenance.bpm_max;
        }
        "beats" => out.beats = fresh.beats.clone(),
        "onsets" => out.onset_frames = fresh.onset_frames.clone(),
        "rms" => {
            out.rms_mean = fresh.rms_mean;
            out.rms_max = fresh.rms_max;
            out.rms_std = fresh.rms_std;
            out.rms_delta_mean = fresh.rms_delta_mean;
            out.rms_iqr = fresh.rms_iqr;
            out.rms_p10 = fresh.rms_p10;
            out.rms_p90 = fresh.rms_p90;
        }
        "dynamic_range" => out.dynamic_range_db = fresh.dynamic_range_db,
        "centroid" => {
            out.spectral_centroid_mean = fresh.spectral_centroid_mean;
            out.spectral_centroid_std = fresh.spectral_centroid_std;
            out.spectral_centroid_delta_mean = fresh.spectral_centroid_delta_mean;
            out.spectral_centroid_iqr = fresh.spectral_centroid_iqr;
        }
        "zcr" => {
            out.zero_crossing_rate = fresh.zero_crossing_rate;
            out.zero_crossing_rate_std = fresh.zero_crossing_rate_std;
        }
        "onset_density" => out.onset_density = fresh.onset_density,
        "bandwidth" => {
            out.spectral_bandwidth_mean = fresh.spectral_bandwidth_mean;
            out.spectral_bandwidth_std = fresh.spectral_bandwidth_std;
            out.spectral_bandwidth_delta_mean = fresh.spectral_bandwidth_delta_mean;
        }
        "rolloff" => {
            out.spectral_rolloff_mean = fresh.spectral_rolloff_mean;
            out.spectral_rolloff_std = fresh.spectral_rolloff_std;
            out.spectral_rolloff_p10 = fresh.spectral_rolloff_p10;
            out.spectral_rolloff_p90 = fresh.spectral_rolloff_p90;
        }
        "flatness" => {
            out.spectral_flatness_mean = fresh.spectral_flatness_mean;
            out.spectral_flatness_std = fresh.spectral_flatness_std;
            out.spectral_flatness_iqr = fresh.spectral_flatness_iqr;
            out.spectral_flatness_p10 = fresh.spectral_flatness_p10;
            out.spectral_flatness_p90 = fresh.spectral_flatness_p90;
        }
        "contrast" => {
            out.spectral_contrast_mean = fresh.spectral_contrast_mean.clone();
            out.spectral_contrast_std = fresh.spectral_contrast_std.clone();
        }
        "mfcc" => {
            out.mfcc_mean = fresh.mfcc_mean.clone();
            out.mfcc_std = fresh.mfcc_std.clone();
            out.mfcc_delta_mean = fresh.mfcc_delta_mean.clone();
        }
        "chroma" => {
            out.chroma_mean = fresh.chroma_mean.clone();
            out.chroma_std = fresh.chroma_std.clone();
            out.chroma_delta_mean = fresh.chroma_delta_mean.clone();
        }
        "spectral_shape" => {
            out.spectral_skewness_mean = fresh.spectral_skewness_mean;
            out.spectral_kurtosis_excess_mean = fresh.spectral_kurtosis_excess_mean;
            out.spectral_slope_db_per_octave_mean = fresh.spectral_slope_db_per_octave_mean;
            out.spectral_decrease_mean = fresh.spectral_decrease_mean;
        }
        "spectral_texture" => {
            out.spectral_flux_mean = fresh.spectral_flux_mean;
            out.spectral_flux_std = fresh.spectral_flux_std;
            out.spectral_crest_mean = fresh.spectral_crest_mean;
            out.spectral_entropy_mean = fresh.spectral_entropy_mean;
            out.spectral_irregularity_mean = fresh.spectral_irregularity_mean;
        }
        "mel_bands" => {
            out.mel_bands_mean = fresh.mel_bands_mean.clone();
            out.mel_bands_std = fresh.mel_bands_std.clone();
            out.mel_bands_floor_db = fresh.mel_bands_floor_db;
        }
        "tuning" => {
            out.tuning_offset_cents = fresh.tuning_offset_cents;
            out.tuning_confidence = fresh.tuning_confidence;
        }
        "chords" => {
            out.chord_sequence = fresh.chord_sequence.clone();
            out.chord_events = fresh.chord_events.clone();
            out.chord_change_rate = fresh.chord_change_rate;
            out.predominant_chord = fresh.predominant_chord.clone();
        }
        "dissonance" => out.dissonance = fresh.dissonance,
        "key" => {
            out.key = fresh.key.clone();
            out.key_confidence = fresh.key_confidence;
            out.key_camelot = fresh.key_camelot.clone();
        }
        "tempo_curve" => {
            out.tempo_curve = fresh.tempo_curve.clone();
            out.tempo_variability = fresh.tempo_variability;
        }
        "time_signature" => {
            out.time_signature = fresh.time_signature.clone();
            out.time_signature_confidence = fresh.time_signature_confidence;
        }
        "beatgrid" => {
            out.beat_times_sec = fresh.beat_times_sec.clone();
            out.grid_offset_sec = fresh.grid_offset_sec;
            out.downbeats = fresh.downbeats.clone();
            out.four_bar_starts = fresh.four_bar_starts.clone();
            out.grid_stability = fresh.grid_stability;
        }
        "hpss" => out.hpss_percussive_ratio = fresh.hpss_percussive_ratio,
        "rhythm_levels" => {
            out.rhythm_level_double_ratio = fresh.rhythm_level_double_ratio;
            out.rhythm_level_one_and_half_ratio = fresh.rhythm_level_one_and_half_ratio;
            out.rhythm_level_confidence = fresh.rhythm_level_confidence;
        }
        "structure" => {
            out.segments = fresh.segments.clone();
            out.intro_end_sec = fresh.intro_end_sec;
            out.outro_start_sec = fresh.outro_start_sec;
        }
        "bar_levels" => {
            out.bar_low_db = fresh.bar_low_db.clone();
            out.bar_mid_db = fresh.bar_mid_db.clone();
            out.bar_high_db = fresh.bar_high_db.clone();
            out.bar_percussive_db = fresh.bar_percussive_db.clone();
        }
        "embedding" => {
            out.embedding = fresh.embedding.clone();
            out.embedding_version = fresh.embedding_version;
        }
        "psychoacoustics" => {
            out.sharpness = fresh.sharpness;
            out.roughness = fresh.roughness;
        }
        "fingerprint" => out.fingerprint = fresh.fingerprint.clone(),
        "loudness" => {
            // One measurement: the always-on level travels with its group, so
            // `replaygain_db` stays `-18 - loudness_lufs`.
            out.loudness_lufs = fresh.loudness_lufs;
            out.true_peak_db = fresh.true_peak_db;
            out.replaygain_db = fresh.replaygain_db;
            out.loudness_curve = fresh.loudness_curve.clone();
            out.loudness_momentary_max_db = fresh.loudness_momentary_max_db;
            out.loudness_short_term_max_db = fresh.loudness_short_term_max_db;
            out.loudness_range_lu = fresh.loudness_range_lu;
        }
        "native_dynamics" => {
            out.sample_peak_dbfs = fresh.sample_peak_dbfs;
            out.crest_factor_db = fresh.crest_factor_db;
            out.crest_factor_frame_mean_db = fresh.crest_factor_frame_mean_db;
        }
        "amplitude_envelope" => {
            out.amplitude_envelope = fresh.amplitude_envelope.clone();
            out.amplitude_envelope_hop_sec = fresh.amplitude_envelope_hop_sec;
            out.amplitude_envelope_frame_sec = fresh.amplitude_envelope_frame_sec;
        }
        "stereo_field" => {
            out.stereo_side_ratio = fresh.stereo_side_ratio;
            out.stereo_side_ratio_low = fresh.stereo_side_ratio_low;
            out.stereo_correlation_mean = fresh.stereo_correlation_mean;
            out.stereo_correlation_p05 = fresh.stereo_correlation_p05;
        }
        "silence" => {
            out.leading_silence_sec = fresh.leading_silence_sec;
            out.trailing_silence_sec = fresh.trailing_silence_sec;
        }
        "key_candidates" => out.key_candidates = fresh.key_candidates.clone(),
        "tags" => out.tags = fresh.tags.clone(),
        other => unreachable!("merge for unregistered feature {other}"),
    }
}

/// Recompute the named features onto a clone of `cached` — decode-free where
/// the record's evidence allows, and via one full audio re-analysis fallback
/// otherwise.
///
/// Semantics (the contract the Python lane binds against):
/// - **Names** resolve case-insensitively through the registry; any unknown
///   name is a hard error (no silent fallback).
/// - **Decode-free recompute** (`Scalars`/`Embedding` class with all
///   [`FeatureDependency::required_evidence`](crate::analyze::FeatureDependency::required_evidence) present — see [`can_augment`])
///   calls the same pure functions the fused pipeline calls, on the cached
///   fields, at the record's own `sample_rate`/`hop_length`, reproducing the
///   *standalone* meaning of the feature. Features are processed in canonical
///   registry order against the progressively augmented clone, so one call
///   can both recompute `key` and build the `embedding` that reads it. The
///   fields an audio fallback of the same call brings count as well.
/// - **Audio fallback**: requested features of `Audio`/`FrameCurves` class,
///   or whose evidence is missing on this record, need the audio again. With
///   `audio: Some(path)`, one `analyze_file` run at the **record's**
///   `provenance.sample_rate` (never a caller default — frame-domain fields
///   must stay in the record's rate) computes exactly those features, and
///   only the requested fields are merged into the clone. The fallback
///   takes the record's `bpm_min`/`bpm_max`, `None` meaning no range;
///   `config`'s range is validated and otherwise not used.
///   With `audio: None` the call
///   fails, naming each blocked feature and why.
/// - **Version gates**: a `schema_version` mismatch is a hard error for the
///   whole call — patching a stale-schema record would mix field eras;
///   re-analyze instead. A recorded `embedding_version` differing from this
///   build's [`crate::similarity::SIMILARITY_VERSION`] is a hard error for
///   embedding-consuming requests.
/// - **Result**: a clone of `cached` with the recomputed/new fields set;
///   fields the caller did not ask about are never cleared. When any feature
///   was requested, `provenance.requested_features` becomes the sorted union
///   of the record's recorded request and the augmented names (a mode-driven
///   `None` is first expanded to the mode's default feature set, which
///   describes the same emitted fields — an explicit list overrides the mode,
///   so the expansion preserves meaning).
/// - **Internal failure**: a panic inside the call is returned as
///   [`SonaraError::Numerical`].
pub fn augment_analysis(
    cached: &TrackAnalysis,
    features: &[&str],
    audio: Option<&Path>,
    config: &AnalysisConfig,
) -> Result<TrackAnalysis> {
    catch_analysis_panic(|| augment_analysis_unguarded(cached, features, audio, config))
}

fn augment_analysis_unguarded(
    cached: &TrackAnalysis,
    features: &[&str],
    audio: Option<&Path>,
    config: &AnalysisConfig,
) -> Result<TrackAnalysis> {
    // Unknown names are hard errors, mirroring AnalysisConfig::validate_features.
    let mut invalid: Vec<&str> = features
        .iter()
        .copied()
        .filter(|name| canonical_feature_name(name).is_none())
        .collect();
    if !invalid.is_empty() {
        invalid.sort_unstable();
        invalid.dedup();
        return Err(SonaraError::InvalidParameter {
            param: "features",
            reason: format!(
                "unknown feature(s): {}; valid features: {}",
                invalid.join(", "),
                analysis_feature_names().collect::<Vec<_>>().join(", ")
            ),
        });
    }
    // Canonical request set, in registry order (deduplicated by construction).
    let requested: Vec<&'static str> = analysis_feature_names()
        .filter(|canonical| {
            features
                .iter()
                .any(|name| name.eq_ignore_ascii_case(canonical))
        })
        .collect();

    // Fail fast on a bad tempo range, exactly like the pipeline.
    config.validate()?;
    if cached.provenance.schema_version != ANALYSIS_SCHEMA_VERSION {
        return Err(SonaraError::InvalidParameter {
            param: "cached",
            reason: format!(
                "record schema_version {} does not match this build's ANALYSIS_SCHEMA_VERSION {}; \
                 augmenting would mix field eras — re-analyze the audio instead",
                cached.provenance.schema_version, ANALYSIS_SCHEMA_VERSION
            ),
        });
    }

    let mut out = cached.clone();
    let mut fallback: Vec<(&'static str, AugmentBlocker)> = Vec::new();
    let mut decode_free: Vec<&'static str> = Vec::new();

    for name in &requested {
        match augment_blocker(&out, name) {
            None => {
                recompute_decode_free(&mut out, name);
                decode_free.push(name);
            }
            Some(AugmentBlocker::EmbeddingVersionMismatch { record, current }) => {
                return Err(SonaraError::InvalidParameter {
                    param: "cached",
                    reason: format!(
                        "{name}: record embedding_version {record} does not match this build's \
                         SIMILARITY_VERSION {current}; re-analyze the audio instead"
                    ),
                });
            }
            Some(blocker) => fallback.push((name, blocker)),
        }
    }

    if !fallback.is_empty() {
        let Some(path) = audio else {
            let reasons: Vec<String> = fallback
                .iter()
                .map(|(name, blocker)| blocker.describe(name))
                .collect();
            return Err(SonaraError::InvalidParameter {
                param: "audio",
                reason: format!(
                    "cannot recompute decode-free ({}); pass the audio path to enable the \
                     re-analysis fallback",
                    reasons.join("; ")
                ),
            });
        };
        let fallback_names: HashSet<String> = fallback
            .iter()
            .map(|(name, _)| (*name).to_string())
            .collect();
        let fallback_config = AnalysisConfig {
            mode: config.mode,
            features: Some(fallback_names),
            // The record's tempo range, not the caller's: another one would put
            // the new fields at another tempo than the record's. Every record of
            // this schema names its range, `None` being an analysis without one.
            bpm_min: cached.provenance.bpm_min,
            bpm_max: cached.provenance.bpm_max,
            // The record's other beat fields were counted on this grid.
            grid_mode: cached.provenance.grid_mode,
        };
        // The record's sample rate, NOT a caller default: frame-index fields
        // and frame-derived values must stay in the record's rate domain.
        let fresh = analyze_file(path, cached.provenance.sample_rate, &fallback_config)?;
        for (name, _) in &fallback {
            merge_feature_fields(&mut out, &fresh, name);
        }
        // The merge may have replaced what these read.
        for name in &decode_free {
            recompute_decode_free(&mut out, name);
        }
    }

    // Provenance: record the union of what this record now carries. A call
    // with an empty `features` changes no feature set, so the recorded
    // request stays untouched.
    if !requested.is_empty() {
        let mut names: Vec<String> = match &cached.provenance.requested_features {
            // A name this build no longer registers describes no field of the record.
            Some(list) => list
                .iter()
                .filter_map(|name| canonical_feature_name(name))
                .map(str::to_owned)
                .collect(),
            None => {
                // Mode-driven record: expand to the mode's default feature
                // set, which describes the same emitted fields (an explicit
                // list overrides the mode, so the expansion preserves
                // meaning).
                let probe = AnalysisConfig {
                    mode: cached.provenance.mode,
                    ..Default::default()
                };
                // `tags` are file-only: only a record that carries them holds
                // the group.
                analysis_feature_names()
                    .filter(|name| probe.emits(name) && (*name != "tags" || cached.tags.is_some()))
                    .map(str::to_owned)
                    .collect()
            }
        };
        names.extend(requested.iter().map(|name| (*name).to_string()));
        names.sort_unstable();
        names.dedup();
        out.provenance.requested_features = Some(names);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::test_support::*;
    use crate::analyze::*;
    use ndarray::Array1;
    use std::f32::consts::PI;

    // ---- augment (decode-free recompute onto cached records) ----

    /// Tonal + rhythmic deterministic signal: the C-major progression under a
    /// 120-BPM exponential amplitude pulse, so chroma/key/chords AND
    /// beats/onsets all carry real structure.
    fn augment_rich_signal() -> Array1<Float> {
        let base = c_major_progression(SR, 2);
        Array1::from_shape_fn(base.len(), |i| {
            let t = i as Float / SR as Float;
            let beat_phase = (t * 2.0).fract();
            base[i] * (0.35 + 0.65 * (-8.0 * beat_phase).exp())
        })
    }

    /// A feature request whose record carries every evidence field any
    /// decode-free feature (incl. the embedding) reads.
    fn evidence_complete_config() -> AnalysisConfig {
        feature_config(&[
            "bpm",
            "beats",
            "onsets",
            "rms",
            "dynamic_range",
            "centroid",
            "onset_density",
            "bandwidth",
            "rolloff",
            "flatness",
            "contrast",
            "mfcc",
            "chroma",
            "chords",
            "dissonance",
            "key",
        ])
    }

    /// THE headline P2 test: for every decode-free feature, augmenting a rich
    /// cached record must reproduce, bit-for-bit, the field a direct pipeline
    /// run over the same audio produces. Failures are collected per feature so
    /// one red run exposes every broken recompute path at once.
    #[test]
    fn test_augment_decode_free_features_match_direct_runs() {
        let y = augment_rich_signal();
        let rich = analyze_signal(y.view(), SR, &evidence_complete_config()).unwrap();
        let cfg = AnalysisConfig::default();

        // (feature, direct-run request reproducing its standalone meaning)
        let cases: &[(&str, &[&str])] = &[
            ("onset_density", &["onset_density"]),
            ("key", &["key"]),
            ("key_candidates", &["key_candidates"]),
            ("embedding", &["embedding"]),
        ];
        let mut mismatches: Vec<String> = Vec::new();
        for (feature, direct_features) in cases {
            assert!(can_augment(&rich, feature), "{feature} must be augmentable");
            let aug = augment_analysis(&rich, &[feature], None, &cfg).unwrap();
            let direct = analyze_signal(y.view(), SR, &feature_config(direct_features)).unwrap();
            let mut check = |field: &str, equal: bool| {
                if !equal {
                    mismatches.push(format!("{feature}.{field}"));
                }
            };
            match *feature {
                "onset_density" => {
                    check("onset_density", aug.onset_density == direct.onset_density)
                }
                "key" => {
                    check("key", aug.key == direct.key);
                    check(
                        "key_confidence",
                        aug.key_confidence == direct.key_confidence,
                    );
                    check("key_camelot", aug.key_camelot == direct.key_camelot);
                }
                "key_candidates" => check(
                    "key_candidates",
                    aug.key_candidates == direct.key_candidates,
                ),
                "embedding" => {
                    check("embedding", aug.embedding == direct.embedding);
                    check(
                        "embedding_version",
                        aug.embedding_version == direct.embedding_version,
                    );
                }
                other => panic!("unhandled case {other}"),
            }
            // Untouched fields must be preserved from the cached record.
            check("bpm-preserved", aug.bpm == rich.bpm);
            check("chroma-preserved", aug.chroma_mean == rich.chroma_mean);
        }
        assert!(
            mismatches.is_empty(),
            "augment != direct run for: {mismatches:?}"
        );
    }

    #[test]
    fn test_augment_key_writes_every_key_field_like_a_direct_run() {
        // The record holds the evidence (chroma) but no key to start from.
        let y = augment_rich_signal();
        let record = analyze_signal(y.view(), SR, &feature_config(&["chroma"])).unwrap();
        assert!(record.key.is_none() && can_augment(&record, "key"));
        let aug = augment_analysis(&record, &["key"], None, &AnalysisConfig::default()).unwrap();
        let direct = analyze_signal(y.view(), SR, &feature_config(&["key"])).unwrap();
        assert!(direct.key.is_some());
        assert_eq!(aug.key, direct.key);
        assert_eq!(aug.key_confidence, direct.key_confidence);
        assert_eq!(aug.key_camelot, direct.key_camelot);
    }

    #[test]
    fn test_augment_evidence_missing_blocks_and_errors_without_audio() {
        let y = sine(440.0, SR, 2.0);
        let compact_record = analyze_signal(y.view(), SR, &compact()).unwrap();
        // Compact records carry no chroma → key is not decode-free on THIS record.
        assert!(!can_augment(&compact_record, "key"));
        assert!(matches!(
            augment_blocker(&compact_record, "key"),
            Some(AugmentBlocker::MissingEvidence(fields)) if fields == vec!["chroma_mean"]
        ));
        // Audio/FrameCurves classes are never decode-free, on any record.
        assert!(!can_augment(&compact_record, "chroma"));
        assert!(!can_augment(&compact_record, "zcr"));
        assert!(can_augment(&compact_record, "onset_density"));
        // The same feature on an evidence-complete record IS augmentable —
        // augmentability is per-record, not per-feature.
        let rich = analyze_signal(y.view(), SR, &evidence_complete_config()).unwrap();
        assert!(can_augment(&rich, "key"));

        // Without audio, augment must fail naming the feature and the reason.
        let err = augment_analysis(&compact_record, &["key"], None, &AnalysisConfig::default())
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("key"), "{msg}");
        assert!(msg.contains("chroma_mean"), "{msg}");
        let err = augment_analysis(
            &compact_record,
            &["chroma"],
            None,
            &AnalysisConfig::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("chroma"), "{err}");
    }

    #[test]
    fn test_augment_schema_version_mismatch_fails_fast() {
        let y = sine(440.0, SR, 2.0);
        let mut stale = analyze_signal(y.view(), SR, &evidence_complete_config()).unwrap();
        assert!(can_augment(&stale, "key"));
        stale.provenance.schema_version = ANALYSIS_SCHEMA_VERSION - 1;
        assert!(!can_augment(&stale, "key"));
        let err =
            augment_analysis(&stale, &["key"], None, &AnalysisConfig::default()).unwrap_err();
        assert!(err.to_string().contains("schema_version"), "{err}");
    }

    #[test]
    fn test_augment_embedding_version_mismatch_fails_fast() {
        let y = sine(440.0, SR, 2.0);
        let mut record = analyze_signal(y.view(), SR, &evidence_complete_config()).unwrap();
        record.embedding_version = Some(crate::similarity::SIMILARITY_VERSION + 1);
        assert!(!can_augment(&record, "embedding"));
        // Non-embedding features are unaffected by the stale embedding marker.
        assert!(can_augment(&record, "key"));
        let err = augment_analysis(&record, &["embedding"], None, &AnalysisConfig::default())
            .unwrap_err();
        assert!(err.to_string().contains("embedding_version"), "{err}");
    }

    #[test]
    fn test_augment_unknown_feature_is_hard_error() {
        let y = sine(440.0, SR, 2.0);
        let record = analyze_signal(y.view(), SR, &compact()).unwrap();
        match augment_analysis(&record, &["keyy"], None, &AnalysisConfig::default()) {
            Err(SonaraError::InvalidParameter { param, reason }) => {
                assert_eq!(param, "features");
                assert!(reason.contains("unknown feature(s): keyy"), "{reason}");
            }
            other => panic!("expected InvalidParameter, got {other:?}"),
        }
    }

    #[test]
    fn test_augment_panic_on_a_damaged_record_is_an_error() {
        let y = sine(440.0, SR, 2.0);
        let mut record = analyze_signal(y.view(), SR, &feature_config(&["chroma"])).unwrap();
        // Overflows the key correlation to NaN, which the ranking cannot order: any panic will do here.
        record.chroma_mean = Some(vec![3e38; 12]);
        let result =
            augment_analysis(&record, &["key_candidates"], None, &AnalysisConfig::default());
        assert!(
            matches!(&result, Err(SonaraError::Numerical(reason)) if reason.starts_with("analysis panicked")),
            "{result:?}"
        );
    }

    #[test]
    fn test_augment_embedding_reflects_recorded_bpm_range() {
        // 80-BPM click train; a (130, 260) fold range doubles the reported bpm
        // to ~160. Both lie inside the window the embedding's tempo place folds
        // to, so that place tells them apart — this test bites if augment fed
        // anything but the record's folded bpm.
        let n = (12.0 * SR as Float) as usize;
        let interval = (60.0 / 80.0 * SR as Float) as usize;
        let mut y = Array1::<Float>::zeros(n);
        let mut pos = 0;
        while pos < n {
            for i in 0..100.min(n - pos) {
                y[pos + i] = (2.0 * PI * 1000.0 * i as Float / SR as Float).sin();
            }
            pos += interval;
        }
        let ranged = AnalysisConfig {
            bpm_min: Some(130.0),
            bpm_max: Some(260.0),
            ..evidence_complete_config()
        };
        let record = analyze_signal(y.view(), SR, &ranged).unwrap();
        assert!(
            record.bpm >= 130.0 && record.bpm <= 260.0,
            "fold range not applied: {}",
            record.bpm
        );
        assert!(
            (record.bpm - record.bpm_raw).abs() > 1.0,
            "fold must actually trigger for this test to bite: bpm {} raw {}",
            record.bpm,
            record.bpm_raw
        );

        // The augment config carries NO range — the record's is inherited.
        let aug =
            augment_analysis(&record, &["embedding"], None, &AnalysisConfig::default()).unwrap();
        let direct = analyze_signal(
            y.view(),
            SR,
            &AnalysisConfig {
                features: Some(HashSet::from(["embedding".to_string()])),
                bpm_min: Some(130.0),
                bpm_max: Some(260.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(aug.embedding, direct.embedding);
        let unranged = analyze_signal(y.view(), SR, &feature_config(&["embedding"])).unwrap();
        assert_ne!(aug.embedding.unwrap()[35], unranged.embedding.unwrap()[35]);
        // The recorded fold range survives augmentation.
        assert_eq!(aug.provenance.bpm_min, Some(130.0));
        assert_eq!(aug.provenance.bpm_max, Some(260.0));
    }

    #[test]
    fn test_augment_audio_fallback_runs_at_recorded_rate_and_range() {
        let path = std::env::temp_dir().join(format!(
            "sonara-augment-fallback-{}.wav",
            std::process::id()
        ));
        write_augment_wav(&path);
        // Record analyzed at 22050 (not the file's native 44100), with a fold
        // range the augment config below does NOT carry.
        let ranged = AnalysisConfig {
            bpm_min: Some(130.0),
            bpm_max: Some(260.0),
            ..Default::default()
        };
        let record = analyze_file(&path, 22050, &ranged).unwrap();
        assert_eq!(record.provenance.sample_rate, 22050);

        // chroma is FrameCurves: decode-free impossible, audio fallback required.
        // So is tempo_curve: it reads beat positions a record does not keep.
        assert!(!can_augment(&record, "chroma"));
        assert!(!can_augment(&record, "tempo_curve"));
        let aug = augment_analysis(
            &record,
            &["chroma", "bpm", "tempo_curve"],
            Some(&path),
            &AnalysisConfig::default(),
        )
        .unwrap();
        // The fallback must have run at the RECORD's sample rate with the
        // RECORD's fold range — i.e. match a direct file run configured so.
        let direct = analyze_file(
            &path,
            22050,
            &AnalysisConfig {
                features: Some(HashSet::from([
                    "chroma".to_string(),
                    "bpm".to_string(),
                    "tempo_curve".to_string(),
                ])),
                bpm_min: Some(130.0),
                bpm_max: Some(260.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(aug.chroma_mean, direct.chroma_mean);
        // One value per interval of the beats the same run reports.
        assert!(direct.beats.len() > 1);
        assert_eq!(
            direct.tempo_curve.as_ref().map(Vec::len),
            Some(direct.beats.len() - 1)
        );
        assert_eq!(aug.tempo_curve, direct.tempo_curve);
        assert_eq!(aug.tempo_variability, direct.tempo_variability);
        assert_eq!(aug.bpm, direct.bpm);
        assert_eq!(aug.bpm_raw, direct.bpm_raw);
        assert_eq!(aug.bpm_candidates, direct.bpm_candidates);
        // Frame-domain provenance unchanged; untouched cached fields preserved.
        assert_eq!(aug.provenance.sample_rate, 22050);
        assert_eq!(aug.rms_mean, record.rms_mean);
        assert_eq!(aug.duration_sec, record.duration_sec);

        // A decode-free feature reads what the same call re-measured, not the
        // values the record held before. The record was analyzed without a range,
        // and the range of the call changes nothing.
        let mut record = analyze_file(&path, 22050, &evidence_complete_config()).unwrap();
        record.bpm *= 1.3;
        assert!(can_augment(&record, "embedding"));
        let aug = augment_analysis(
            &record,
            &["bpm", "beats", "chords", "embedding"],
            Some(&path),
            &ranged,
        )
        .unwrap();
        let direct = analyze_file(&path, 22050, &feature_config(&["embedding"])).unwrap();
        assert_ne!(record.bpm, direct.bpm);
        assert_eq!(aug.bpm, direct.bpm);
        assert_eq!(aug.beats, direct.beats);
        assert_eq!(aug.embedding, direct.embedding);
        assert_eq!(aug.provenance.bpm_min, None);

        // So does the grid mode.
        let normal = AnalysisConfig { grid_mode: GridMode::Normal, ..Default::default() };
        let record = analyze_file(&path, 22050, &normal).unwrap();
        let aug = augment_analysis(&record, &["beatgrid"], Some(&path), &AnalysisConfig::default());
        let with_grid = AnalysisConfig { features: Some(HashSet::from(["beatgrid".into()])), ..normal };
        let direct = analyze_file(&path, 22050, &with_grid).unwrap();
        assert_eq!(aug.unwrap().beat_times_sec, direct.beat_times_sec);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn test_augment_adds_bar_levels_from_the_audio_only() {
        let path = std::env::temp_dir().join(format!(
            "sonara-augment-bar-levels-{}.wav",
            std::process::id()
        ));
        write_augment_wav(&path);
        let ranged = AnalysisConfig {
            bpm_min: Some(70.0),
            bpm_max: Some(180.0),
            ..Default::default()
        };
        let record = analyze_file(&path, 22050, &ranged).unwrap();
        let augment = |audio| {
            augment_analysis(&record, &["bar_levels"], audio, &AnalysisConfig::default())
        };
        let error = augment(None).unwrap_err().to_string();
        assert!(error.contains("pass the audio path"), "{error}");

        let aug = augment(Some(path.as_path())).unwrap();
        let with_levels = AnalysisConfig {
            features: Some(HashSet::from(["bar_levels".to_string()])),
            ..ranged
        };
        let direct = analyze_file(&path, 22050, &with_levels).unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(direct.bar_low_db.as_ref().is_some_and(|bars| !bars.is_empty()));
        assert_eq!(aug.bar_low_db, direct.bar_low_db);
        assert_eq!(aug.bar_mid_db, direct.bar_mid_db);
        assert_eq!(aug.bar_high_db, direct.bar_high_db);
        assert_eq!(aug.bar_percussive_db, direct.bar_percussive_db);
    }

    #[test]
    fn test_augment_empty_feature_list_keeps_recorded_request() {
        let y = augment_rich_signal();
        let rich = analyze_signal(y.view(), SR, &evidence_complete_config()).unwrap();

        let aug = augment_analysis(&rich, &[], None, &AnalysisConfig::default()).unwrap();
        // An empty feature list changes no recorded request.
        assert_eq!(
            aug.provenance.requested_features,
            rich.provenance.requested_features
        );
    }

    #[test]
    fn test_augment_updates_requested_features_provenance() {
        let y = sine(440.0, SR, 2.0);
        // Explicit-list record: union with the augmented names.
        let record = analyze_signal(y.view(), SR, &feature_config(&["chroma", "key"])).unwrap();
        let aug = augment_analysis(
            &record,
            &["onset_density", "key"],
            None,
            &AnalysisConfig::default(),
        )
        .unwrap();
        assert_eq!(
            aug.provenance.requested_features.as_deref(),
            Some(
                &[
                    "chroma".to_string(),
                    "key".to_string(),
                    "onset_density".to_string()
                ][..]
            )
        );
        // A stored name in another spelling is the same feature.
        let mut respelled = record.clone();
        respelled.provenance.requested_features = Some(vec!["KeY".into(), "chroma".into()]);
        let aug = augment_analysis(&respelled, &["key"], None, &AnalysisConfig::default()).unwrap();
        assert_eq!(aug.provenance.requested_features, record.provenance.requested_features);
        // Mode-driven record (None): expanded to the mode's default feature
        // set (empty for Compact) plus the augmented names.
        let compact_record = analyze_signal(y.view(), SR, &compact()).unwrap();
        let aug = augment_analysis(
            &compact_record,
            &["onset_density"],
            None,
            &AnalysisConfig::default(),
        )
        .unwrap();
        assert_eq!(
            aug.provenance.requested_features.as_deref(),
            Some(&["onset_density".to_string()][..])
        );
        // A Full record from a signal expands to every feature it could hold:
        // the opt-in ones, but not the file-only tags it never read.
        let full_record = analyze_signal(y.view(), SR, &full()).unwrap();
        let aug = augment_analysis(
            &full_record,
            &["onset_density"],
            None,
            &AnalysisConfig::default(),
        )
        .unwrap();
        let names = aug.provenance.requested_features.unwrap();
        assert!(names.contains(&"hpss".to_string()));
        assert!(names.contains(&"stereo_field".to_string()));
        assert!(!names.contains(&"tags".to_string()));
    }

    #[test]
    fn test_augment_psychoacoustics_through_audio_fallback() {
        let path = std::env::temp_dir().join(format!(
            "sonara-augment-psychoacoustics-{}.wav",
            std::process::id()
        ));
        write_augment_wav(&path);
        let record = analyze_file(&path, 22050, &compact()).unwrap();
        assert!(
            !can_augment(&record, "psychoacoustics"),
            "psychoacoustics is Audio-class"
        );
        // No audio → error naming the feature.
        let err = augment_analysis(&record, &["psychoacoustics"], None, &AnalysisConfig::default())
            .unwrap_err();
        assert!(err.to_string().contains("psychoacoustics"), "{err}");
        // With audio, the fallback measures it on the file.
        let aug = augment_analysis(
            &record,
            &["psychoacoustics"],
            Some(&path),
            &AnalysisConfig::default(),
        )
        .unwrap();
        let direct = analyze_file(
            &path,
            22050,
            &AnalysisConfig {
                features: Some(HashSet::from(["psychoacoustics".to_string()])),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(direct.sharpness.is_some() && direct.roughness.is_some());
        assert_eq!(aug.sharpness, direct.sharpness);
        assert_eq!(aug.roughness, direct.roughness);
        // Cached generic fields stay in the caller-rate domain, untouched.
        assert_eq!(aug.bpm, record.bpm);
        assert_eq!(aug.rms_mean, record.rms_mean);
        std::fs::remove_file(path).unwrap();
    }
}
