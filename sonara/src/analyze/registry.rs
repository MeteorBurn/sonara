//! The feature registry: the analysis modes, every feature name and what each feature depends on.

// ============================================================
// Analysis mode & feature selection
// ============================================================

/// Analysis depth — controls which features are computed.
///
/// Use `AnalysisMode::Compact` for fast scanning, `Playlist` for music discovery
/// and playlist generation, or `Full` for comprehensive analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[derive(Default)]
pub enum AnalysisMode {
    /// Core signal features only: tempo, beats, onsets, RMS, centroid, ZCR,
    /// dynamic range. (~3ms per 10s track)
    #[default]
    Compact,
    /// All features for playlist generation: adds spectral bandwidth/rolloff/
    /// flatness/contrast, MFCCs, chroma and key. (~11ms per 10s track)
    Playlist,
    /// Every feature: Playlist plus the expensive rhythm analysis
    /// (tempo_curve, time_signature) and all opt-in features.
    /// The file-only `tags` need `analyze_file` / `analyze_batch`.
    Full,
}

impl AnalysisMode {
    /// Parse mode from string (case-insensitive).
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "compact" => Some(Self::Compact),
            "playlist" => Some(Self::Playlist),
            "full" => Some(Self::Full),
            _ => None,
        }
    }

    /// Canonical lowercase name (the inverse of [`AnalysisMode::from_str`]).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Playlist => "playlist",
            Self::Full => "full",
        }
    }
}


/// How a feature's value could be reproduced without re-running a full
/// analysis — the coarse dependency classification behind
/// [`feature_dependencies`].
///
/// This classifies *evidence requirements*, not pass routing: the registry's
/// routing flags (extended pass, opt-in, full-only) are an orthogonal concern
/// and unaffected by this enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DependencyClass {
    /// Requires the decoded audio signal itself (sample-domain computation:
    /// zero crossings, true-peak oversampling, fingerprinting, container
    /// metadata). Never recomputable from a cached [`TrackAnalysis`](crate::analyze::TrackAnalysis).
    Audio,
    /// Derived from per-frame intermediate curves (STFT frames, per-frame
    /// RMS/chroma/onset envelope, …) that analysis aggregates and then
    /// **drops** — the persisted record keeps only summaries. NOT decode-free:
    /// reproducing the value means re-decoding and re-running the frame pass.
    FrameCurves,
    /// Decode-free: recomputable purely from the cached [`TrackAnalysis`](crate::analyze::TrackAnalysis)
    /// fields listed in [`FeatureDependency::required_evidence`].
    Scalars,
    /// The similarity embedding: assembled purely from other [`TrackAnalysis`](crate::analyze::TrackAnalysis)
    /// fields (see `required_evidence`), decode-free when those are present.
    Embedding,
}

// Shorthand aliases keeping the registry table readable.
use DependencyClass::Audio as A;
use DependencyClass::Embedding as E;
use DependencyClass::FrameCurves as C;
use DependencyClass::Scalars as S;

/// [`TrackAnalysis`](crate::analyze::TrackAnalysis) fields read by [`crate::similarity::embed`] when
/// assembling the similarity vector (absent optional fields fall back to
/// documented neutral values, but meaningful similarity needs all of them).
pub(crate) const EMBEDDING_EVIDENCE: &[&str] = &[
    "mfcc_mean",
    "chroma_mean",
    "spectral_contrast_mean",
    "spectral_centroid_mean",
    "spectral_bandwidth_mean",
    "spectral_rolloff_mean",
    "spectral_flatness_mean",
    "bpm",
    "onset_density",
    "beats",
    "loudness_lufs",
    "dynamic_range_db",
    "dissonance",
    "chord_change_rate",
    "key",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FeatureSpec {
    pub(crate) name: &'static str,
    pub(crate) needs_extended: bool,
    pub(crate) opt_in_only: bool,
    pub(crate) full_only: bool,
    /// Evidence classification for decode-free recomputation — see
    /// [`DependencyClass`]. Orthogonal to the routing booleans above.
    pub(crate) class: DependencyClass,
    /// [`TrackAnalysis`](crate::analyze::TrackAnalysis) field names a decode-free recompute reads. Non-empty
    /// exactly for the `Scalars`/`Embedding` classes.
    pub(crate) required_evidence: &'static [&'static str],
}

const fn feature(
    name: &'static str,
    needs_extended: bool,
    opt_in_only: bool,
    full_only: bool,
    class: DependencyClass,
    required_evidence: &'static [&'static str],
) -> FeatureSpec {
    FeatureSpec {
        name,
        needs_extended,
        opt_in_only,
        full_only,
        class,
        required_evidence,
    }
}

/// Canonical public feature registry. Validation, mode routing, provenance,
/// and Python configuration all resolve names through this table.
const FEATURE_REGISTRY: &[FeatureSpec] = &[
    feature("bpm", false, false, false, C, &[]),
    feature("beats", false, false, false, C, &[]),
    feature("onsets", false, false, false, C, &[]),
    feature("rms", false, false, false, C, &[]),
    feature("dynamic_range", false, false, false, C, &[]),
    feature("centroid", false, false, false, C, &[]),
    feature("zcr", false, false, false, A, &[]),
    feature(
        "onset_density",
        false,
        false,
        false,
        S,
        &["onset_frames", "duration_sec"],
    ),
    feature("bandwidth", true, false, false, C, &[]),
    feature("rolloff", true, false, false, C, &[]),
    feature("flatness", true, false, false, C, &[]),
    feature("contrast", true, false, false, C, &[]),
    feature("mfcc", true, false, false, C, &[]),
    feature("chroma", true, false, false, C, &[]),
    feature("spectral_shape", true, false, false, C, &[]),
    feature("spectral_texture", true, false, false, C, &[]),
    // Reads the log-mel matrix every pass builds, so it needs no extended pass.
    feature("mel_bands", false, false, false, C, &[]),
    // Reads the magnitude column every pass computes, so no extended pass.
    feature("tuning", false, false, false, C, &[]),
    feature("chords", true, false, false, C, &[]),
    feature("dissonance", true, false, false, C, &[]),
    feature("key", true, false, false, S, &["chroma_mean"]),
    // Reads the beats' sub-frame positions, which a record does not keep.
    feature("tempo_curve", true, false, true, C, &[]),
    feature("time_signature", true, false, true, C, &[]),
    // Downbeats read the chroma of the extended pass.
    feature("beatgrid", true, true, false, C, &[]),
    // Reads the magnitude column every pass computes, so no extended pass.
    feature("hpss", false, true, false, C, &[]),
    // Pooled REPET-SIM (>= 200 Hz) reads the same main-pass magnitude column.
    feature("repet_foreground", false, true, false, C, &[]),
    // Reads the onset envelope and the tempo every pass computes.
    feature("rhythm_levels", false, false, false, C, &[]),
    feature("structure", true, true, false, C, &[]),
    // One value per downbeat, and the downbeats read the chroma of the extended pass.
    feature("bar_levels", true, true, false, C, &[]),
    feature("embedding", true, true, false, E, EMBEDDING_EVIDENCE),
    // Measured on the input's own channels, like `loudness`.
    feature("psychoacoustics", false, true, false, A, &[]),
    feature("fingerprint", false, true, false, A, &[]),
    // Measured on the input's own channels and sample rate, before the mono
    // mix: see `measure_channels`.
    feature("loudness", false, true, false, A, &[]),
    feature("native_dynamics", false, true, false, A, &[]),
    feature("amplitude_envelope", false, true, false, A, &[]),
    feature("stereo_field", false, true, false, A, &[]),
    feature("silence", false, true, false, C, &[]),
    feature("key_candidates", true, true, false, S, &["chroma_mean"]),
    feature("tags", false, true, false, A, &[]),
];

// Removed, waiting for a verified formula
//
// The old code is in commit 2c2efc9. A descriptor returns as a registry row only
// with a formula from a standard or a publication, or with the owner's own labels.
//
// - energy, energy_level, energy_curve, energy_curve_hop_sec, segments[].energy:
//   how intense the track or its part feels. RMS, centroid, onset density, bandwidth
//   through a sigmoid. 3 dB quieter moved energy_level on 88 % of 60 tracks; the curve
//   agreed with a third-party energy rating no better than plain loudness (0.443
//   against 0.431, inside a track). Needs the owner's ratings. Was embedding place 46.
// - danceability: how much the track makes one dance. From beat regularity,
//   closeness to 120 BPM and onset density. Published work found that similar
//   signal features explain about 5 % of the wish to dance. Was embedding place 37.
// - valence, mood_happy, mood_sad: musical positivity or sadness. From mode, tempo
//   and brightness (the moods also from danceability or energy). The mode alone
//   explained 72-92 % of their spread. valence was embedding place 47.
// - mood_aggressive, mood_relaxed: how aggressive or relaxed the track feels.
//   Weighted sums built on energy, which has no verified formula itself.
// - acousticness: acoustic rather than electronic sound. From flatness, rolloff,
//   centroid and onset density. No verified formula found.
// - vocalness, instrumentalness (1 - vocalness): presence of voice. From mid-band
//   spectral contrast. Exactly 1.0 on 49 % of 8056 tracks.
// - aggression_forcefulness: punch and pressure. From crest factor, onset density
//   and onset strength, equal weights without a source; quality never tested.
// - aggression_rhythm: rhythmic drive. From onset density, danceability and grid
//   regularity, equal weights without a source; quality never tested.

pub(crate) fn feature_spec(name: &str) -> Option<&'static FeatureSpec> {
    FEATURE_REGISTRY
        .iter()
        .find(|feature| feature.name.eq_ignore_ascii_case(name))
}

/// Resolve a public feature name to its canonical lowercase spelling.
pub fn canonical_feature_name(name: &str) -> Option<&'static str> {
    feature_spec(name).map(|feature| feature.name)
}

/// Iterate over every supported public feature name in canonical order.
pub fn analysis_feature_names() -> impl Iterator<Item = &'static str> {
    FEATURE_REGISTRY.iter().map(|feature| feature.name)
}

/// One row of the declared feature-dependency map — see
/// [`feature_dependencies`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureDependency {
    /// Canonical feature name (as accepted by `AnalysisConfig::features`).
    pub name: &'static str,
    /// Evidence classification — see [`DependencyClass`].
    pub class: DependencyClass,
    /// [`TrackAnalysis`](crate::analyze::TrackAnalysis) field names a decode-free recomputation of this
    /// feature reads. Non-empty exactly when `class` is
    /// [`DependencyClass::Scalars`] or [`DependencyClass::Embedding`]; empty
    /// for `Audio`/`FrameCurves`, whose recomputation needs the audio itself.
    pub required_evidence: &'static [&'static str],
    /// Routing: computing this feature fresh requires the extended analysis
    /// pass (beyond compact). Orthogonal to the evidence classification —
    /// a consumer planning a *fresh* run reads this; a consumer planning a
    /// decode-free recompute reads `class`/`required_evidence`.
    pub needs_extended: bool,
    /// Routing: left out of the `Compact` and `Playlist` defaults
    /// (performance-first policy); computed by `Full` mode or an explicit
    /// `features=[...]` request.
    pub opt_in_only: bool,
    /// Routing: among mode-driven defaults, computed by `Full` mode only
    /// (skipped by `Playlist`).
    pub full_only: bool,
}

/// The declared feature-dependency map: for every public feature, its
/// [`DependencyClass`] and the [`TrackAnalysis`](crate::analyze::TrackAnalysis) evidence fields a
/// decode-free recompute would read. Iterates in canonical registry order
/// (the same order as [`analysis_feature_names`]).
///
/// Consumers persisting analysis results can plan cache freshness on this
/// map: a `Scalars`/`Embedding` feature is recomputable from a stored record
/// that carries every field in
/// [`required_evidence`](FeatureDependency::required_evidence) (at a matching
/// [`AnalysisProvenance::schema_version`](crate::analyze::AnalysisProvenance::schema_version)), while `Audio`/`FrameCurves`
/// features always need the audio again.
///
/// Caveats consumers should know:
/// - [`AnalysisProvenance`](crate::analyze::AnalysisProvenance) is implicitly required evidence for every class:
///   `sample_rate`/`hop_length` define the frame→seconds mapping for
///   frame-index evidence such as `beats`, and `schema_version` gates whether
///   stored fields still mean what the recompute expects.
/// - The routing flags (`needs_extended`, `opt_in_only`, `full_only`) are
///   pass-routing concerns for planning a *fresh* run; they say nothing about
///   evidence requirements, which are `class`/`required_evidence`'s domain.
pub fn feature_dependencies() -> impl Iterator<Item = FeatureDependency> {
    FEATURE_REGISTRY.iter().map(FeatureDependency::from_spec)
}

/// Look up a single feature's dependency-map row by (case-insensitive) name.
/// `None` for unknown names. See [`feature_dependencies`].
pub fn feature_dependency(name: &str) -> Option<FeatureDependency> {
    feature_spec(name).map(FeatureDependency::from_spec)
}

impl FeatureDependency {
    fn from_spec(feature: &'static FeatureSpec) -> Self {
        FeatureDependency {
            name: feature.name,
            class: feature.class,
            required_evidence: feature.required_evidence,
            needs_extended: feature.needs_extended,
            opt_in_only: feature.opt_in_only,
            full_only: feature.full_only,
        }
    }
}

// --- similarity ---
/// Optional result groups physically represented in the similarity vector.
/// An explicit embedding request continues to surface these for backward
/// compatibility.
pub(crate) const EMBEDDING_COMPONENTS: &[&str] = &[
    "bandwidth",
    "rolloff",
    "flatness",
    "contrast",
    "mfcc",
    "chroma",
    "key",
    "dissonance",
    "chords",
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::*;
    use crate::error::SonaraError;
    use crate::types::Float;
    use ndarray::Array1;
    use std::collections::HashSet;

    #[test]
    fn test_feature_registry_validates_routes_and_canonicalizes() {
        let expected = vec![
            "bpm",
            "beats",
            "onsets",
            "rms",
            "dynamic_range",
            "centroid",
            "zcr",
            "onset_density",
            "bandwidth",
            "rolloff",
            "flatness",
            "contrast",
            "mfcc",
            "chroma",
            "spectral_shape",
            "spectral_texture",
            "mel_bands",
            "tuning",
            "chords",
            "dissonance",
            "key",
            "tempo_curve",
            "time_signature",
            "beatgrid",
            "hpss",
            "repet_foreground",
            "rhythm_levels",
            "structure",
            "bar_levels",
            "embedding",
            "psychoacoustics",
            "fingerprint",
            "loudness",
            "native_dynamics",
            "amplitude_envelope",
            "stereo_field",
            "silence",
            "key_candidates",
            "tags",
        ];
        assert_eq!(analysis_feature_names().collect::<Vec<_>>(), expected);
        let unique: HashSet<_> = analysis_feature_names().collect();
        assert_eq!(unique.len(), expected.len());

        let config = AnalysisConfig {
            features: Some(expected.iter().map(|name| name.to_string()).collect()),
            ..Default::default()
        };
        config.validate_features().unwrap();
        for &name in &expected {
            assert!(config.wants(name), "feature did not route: {name}");
        }
        assert_eq!(config.requested_feature_names().unwrap(), {
            let mut names: Vec<String> = expected.iter().map(|name| name.to_string()).collect();
            names.sort_unstable();
            names
        });

        let mixed = AnalysisConfig {
            features: Some(
                ["KeY", "ChRoMa"]
                    .iter()
                    .map(|name| name.to_string())
                    .collect(),
            ),
            ..Default::default()
        };
        mixed.validate_features().unwrap();
        assert!(mixed.wants("key"));
        assert!(mixed.wants("chroma"));
        assert_eq!(
            mixed.requested_feature_names().as_deref(),
            Some(&["chroma".to_string(), "key".to_string()][..])
        );

        // The dependency map is the same registry viewed through another lens:
        // it must cover exactly the feature names, in canonical order, and its
        // lookup must canonicalize case like the rest of the registry.
        assert_eq!(
            feature_dependencies().map(|d| d.name).collect::<Vec<_>>(),
            expected
        );
        let key_dep = feature_dependency("KeY").expect("case-insensitive lookup");
        assert_eq!(key_dep.name, "key");
        assert!(feature_dependency("keyy").is_none());
    }

    #[test]
    fn test_feature_dependency_map_classes_and_evidence() {
        // Representative features of each class (the full table is encoded in
        // the registry; these pin one of each so a class flip cannot pass).
        let class_of = |name: &str| feature_dependency(name).unwrap().class;
        assert_eq!(class_of("zcr"), DependencyClass::Audio);
        assert_eq!(class_of("fingerprint"), DependencyClass::Audio);
        assert_eq!(class_of("loudness"), DependencyClass::Audio);
        assert_eq!(class_of("native_dynamics"), DependencyClass::Audio);
        assert_eq!(class_of("amplitude_envelope"), DependencyClass::Audio);
        assert_eq!(class_of("stereo_field"), DependencyClass::Audio);
        assert_eq!(class_of("tags"), DependencyClass::Audio);
        assert_eq!(class_of("bpm"), DependencyClass::FrameCurves);
        assert_eq!(class_of("chroma"), DependencyClass::FrameCurves);
        assert_eq!(class_of("silence"), DependencyClass::FrameCurves);
        assert_eq!(class_of("structure"), DependencyClass::FrameCurves);
        assert_eq!(class_of("key"), DependencyClass::Scalars);
        assert_eq!(class_of("onset_density"), DependencyClass::Scalars);
        assert_eq!(class_of("key_candidates"), DependencyClass::Scalars);
        assert_eq!(class_of("embedding"), DependencyClass::Embedding);
        assert_eq!(class_of("psychoacoustics"), DependencyClass::Audio);

        // The routing flags surface the registry's booleans verbatim; pin one
        // representative of each flag so a registry flip cannot pass silently.
        let dep_of = |name: &str| feature_dependency(name).unwrap();
        assert!(dep_of("key").needs_extended);
        assert!(!dep_of("bpm").needs_extended);
        assert!(dep_of("beatgrid").opt_in_only && dep_of("beatgrid").needs_extended);
        assert!(dep_of("hpss").opt_in_only && !dep_of("hpss").needs_extended);
        assert!(
            dep_of("repet_foreground").opt_in_only && !dep_of("repet_foreground").needs_extended
        );
        assert!(
            !dep_of("rhythm_levels").opt_in_only
                && !dep_of("rhythm_levels").needs_extended
                && !dep_of("rhythm_levels").full_only
        );
        assert!(!dep_of("key").opt_in_only);
        assert!(dep_of("tempo_curve").full_only);
        assert!(!dep_of("key").full_only);
        assert!(dep_of("embedding").needs_extended && dep_of("embedding").opt_in_only);

        // Spot-pin two evidence lists the plan's consumers key on.
        assert_eq!(
            feature_dependency("key").unwrap().required_evidence,
            &["chroma_mean"]
        );
        assert_eq!(
            feature_dependency("onset_density").unwrap().required_evidence,
            &["onset_frames", "duration_sec"]
        );

        // Evidence lists are non-empty exactly for the decode-free classes,
        // and every listed name is a real TrackAnalysis field (typo tripwire).
        let known_fields: HashSet<&str> = [
            "duration_sec",
            "bpm",
            "beats",
            "onset_frames",
            "onset_density",
            "dynamic_range_db",
            "loudness_lufs",
            "spectral_centroid_mean",
            "spectral_bandwidth_mean",
            "spectral_rolloff_mean",
            "spectral_flatness_mean",
            "spectral_contrast_mean",
            "mfcc_mean",
            "chroma_mean",
            "dissonance",
            "chord_change_rate",
            "key",
        ]
        .into_iter()
        .collect();
        for dep in feature_dependencies() {
            let decode_free = matches!(
                dep.class,
                DependencyClass::Scalars | DependencyClass::Embedding
            );
            assert_eq!(
                !dep.required_evidence.is_empty(),
                decode_free,
                "evidence must be non-empty exactly for Scalars/Embedding: {}",
                dep.name
            );
            for field in dep.required_evidence {
                assert!(
                    known_fields.contains(field),
                    "unknown evidence field {field} on {}",
                    dep.name
                );
            }
        }
    }

    #[test]
    fn test_unknown_feature_reports_canonical_allowed_list() {
        let config = AnalysisConfig {
            features: Some(["keyy".to_string()].into_iter().collect()),
            ..Default::default()
        };
        let y = Array1::<Float>::zeros(2048);
        match analyze_signal(y.view(), 22050, &config) {
            Err(SonaraError::InvalidParameter { param, reason }) => {
                assert_eq!(param, "features");
                assert!(reason.contains("unknown feature(s): keyy"), "{reason}");
                assert!(reason.contains("valid features: bpm, beats"), "{reason}");
            }
            Err(other) => panic!("expected invalid feature error, got {other}"),
            Ok(_) => panic!("expected invalid feature error, got Ok"),
        }
    }
}
