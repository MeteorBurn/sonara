//! The analysis request: which features to compute, the BPM range and the ready-made presets.

use std::collections::HashSet;

use super::registry::{analysis_feature_names, canonical_feature_name, feature_spec, AnalysisMode};
use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Configuration for a single analysis run.
#[derive(Debug, Clone)]
pub struct AnalysisConfig {
    /// Analysis depth — which feature groups to compute.
    pub mode: AnalysisMode,
    /// Optional: override which features to include, regardless of mode.
    /// When `Some`, only the listed feature groups are returned (plus the core
    /// signal scalars every run reports); groups computed internally for a
    /// requested feature, such as the spectral summaries behind `energy`, are not.
    /// One exception: `valence` also returns the key it is derived from
    /// (`key`, `key_confidence`, `key_camelot`), and so does augmenting it.
    /// Valid feature names (case-insensitive; `FEATURE_REGISTRY` is the
    /// authoritative list):
    ///
    /// **Core signal:**
    /// `bpm`, `beats`, `onsets`, `rms`, `dynamic_range`, `centroid`, `zcr`, `onset_density`
    ///
    /// **Spectral:**
    /// `bandwidth`, `rolloff`, `flatness`, `contrast`, `mfcc`, `chroma`,
    /// `spectral_shape`, `spectral_texture`, `mel_bands`
    ///
    /// **Tonal:**
    /// `chords`, `dissonance`, `tuning`
    ///
    /// **Perceptual:**
    /// `energy`, `danceability`, `key`, `valence`, `acousticness`
    ///
    /// **Rhythm levels (Playlist and Full):**
    /// `rhythm_levels`
    ///
    /// **Rhythm analysis (Full mode or explicit request):**
    /// `tempo_curve`, `time_signature`
    ///
    /// **Opt-in (Full mode or explicit request):**
    /// `beatgrid` (grid offset, downbeats, grid stability),
    /// `hpss` (percussive share of the energy),
    /// `structure` (energy curve, segments, intro/outro, energy level),
    /// `embedding` (similarity vector; auto-pulls the features it is built from),
    /// `aggression` (forcefulness, harshness, tension and rhythm components),
    /// `fingerprint` (duplicate-detection fingerprint),
    /// `loudness` (true peak, ReplayGain, loudness curve, momentary and
    /// short-term max, LRA), `native_dynamics` (sample peak and crest factors),
    /// `amplitude_envelope`, `stereo_field` (Side share and L/R correlation),
    /// `silence` (leading/trailing silence offsets),
    /// `key_candidates` (top-3 keys), `vocalness` and `instrumentalness`
    /// (vocal presence and its inverse), `mood` (four mood affinities)
    ///
    /// **Opt-in, files only (`analyze_file` / `analyze_batch`):**
    /// `tags` (file metadata)
    ///
    /// Note: `duration` is always included. Some features depend on others
    /// (e.g., `key` requires `chroma`, `valence` requires `key`); dependencies
    /// are resolved automatically.
    pub features: Option<HashSet<String>>,
    /// Optional lower bound for octave-folding tempo normalization.
    ///
    /// When both `bpm_min` and `bpm_max` are set, BPM values outside the range
    /// are doubled or halved by octaves until they fit the requested range.
    pub bpm_min: Option<Float>,
    /// Optional upper bound for octave-folding tempo normalization.
    pub bpm_max: Option<Float>,
}

impl Default for AnalysisConfig {
    fn default() -> Self {
        Self {
            mode: AnalysisMode::Compact,
            features: None,
            bpm_min: None,
            bpm_max: None,
        }
    }
}

impl AnalysisConfig {
    /// Check the settings that apply to every input, without reading audio:
    /// feature names and the tempo range. Every analysis entry point runs it
    /// first; call it once before [`analyze_batch`] to get one error instead
    /// of one per file.
    pub fn validate(&self) -> Result<()> {
        self.validate_features()?;
        // Only the range check is wanted here; the tempo is a placeholder.
        crate::beat::align_tempo_to_bpm_range(120.0, self.bpm_min, self.bpm_max)?;
        Ok(())
    }

    pub(crate) fn validate_features(&self) -> Result<()> {
        let Some(features) = self.features.as_ref() else {
            return Ok(());
        };
        let mut invalid: Vec<&str> = features
            .iter()
            .map(String::as_str)
            .filter(|name| canonical_feature_name(name).is_none())
            .collect();
        if invalid.is_empty() {
            return Ok(());
        }
        invalid.sort_unstable();
        Err(SonaraError::InvalidParameter {
            param: "features",
            reason: format!(
                "unknown feature(s): {}; valid features: {}",
                invalid.join(", "),
                analysis_feature_names().collect::<Vec<_>>().join(", ")
            ),
        })
    }

    fn feature_requested(&self, name: &str) -> bool {
        self.features.as_ref().is_some_and(|features| {
            features
                .iter()
                .any(|feature| feature.eq_ignore_ascii_case(name))
        })
    }

    pub(crate) fn requested_feature_names(&self) -> Option<Vec<String>> {
        self.features.as_ref().map(|features| {
            let mut names: Vec<String> = features
                .iter()
                .filter_map(|name| canonical_feature_name(name))
                .map(str::to_owned)
                .collect();
            names.sort_unstable();
            names.dedup();
            names
        })
    }

    /// Check if a feature should be computed.
    pub(crate) fn wants(&self, name: &str) -> bool {
        let spec = feature_spec(name).expect("internal feature name must be registered");
        if self.needs_aggression() && AGGRESSION_DEPS.contains(&name) {
            return true;
        }
        // mood_aggressive weighs dissonance; computing it whenever mood is wanted
        // keeps the score independent of whether dissonance was also requested.
        if name == "dissonance" && self.wants("mood") {
            return true;
        }
        if self.features.is_some() {
            self.emits(name)
        } else {
            // Opt-in features stay out of Compact and Playlist (performance-
            // first policy); Full computes every feature.
            if spec.opt_in_only {
                return self.mode == AnalysisMode::Full;
            }
            // Mode-based defaults
            match self.mode {
                AnalysisMode::Compact => false,
                // `tempo_curve` and `time_signature` are Full-only.
                AnalysisMode::Playlist => !spec.full_only,
                AnalysisMode::Full => true,
            }
        }
    }

    /// Check whether a computed feature belongs in the public result. Internal
    /// dependencies are deliberately excluded so they cannot leak merely
    /// because another feature needed them.
    pub(crate) fn emits(&self, name: &str) -> bool {
        let spec = feature_spec(name).expect("internal feature name must be registered");
        if self.features.is_some() {
            return self.feature_requested(name)
                || (self.feature_requested("embedding") && EMBEDDING_COMPONENTS.contains(&name));
        }
        if spec.opt_in_only {
            return self.mode == AnalysisMode::Full;
        }
        match self.mode {
            AnalysisMode::Compact => false,
            AnalysisMode::Playlist => !spec.full_only,
            AnalysisMode::Full => true,
        }
    }

    pub(crate) fn needs_aggression(&self) -> bool {
        self.emits("aggression")
    }

    /// Check if extended features (anything beyond compact) are needed.
    pub(crate) fn needs_extended(&self) -> bool {
        if self.needs_aggression() {
            return true;
        }
        if let Some(ref features) = self.features {
            features.iter().any(|name| {
                feature_spec(name)
                    .map(|feature| feature.needs_extended)
                    .unwrap_or(false)
            })
        } else {
            self.mode != AnalysisMode::Compact
        }
    }
}

// --- similarity ---
/// Optional result groups physically represented in the similarity vector.
/// An explicit embedding request continues to surface these for backward
/// compatibility.
const EMBEDDING_COMPONENTS: &[&str] = &[
    "bandwidth",
    "rolloff",
    "flatness",
    "contrast",
    "mfcc",
    "chroma",
    "energy",
    "danceability",
    "key",
    "valence",
    "dissonance",
    "chords",
];

const AGGRESSION_DEPS: &[&str] = &["danceability", "dissonance"];

// ============================================================
// Convenience constructors
// ============================================================

/// Shorthand for compact mode analysis.
pub fn compact() -> AnalysisConfig {
    AnalysisConfig {
        mode: AnalysisMode::Compact,
        ..Default::default()
    }
}

/// Shorthand for playlist mode analysis.
pub fn playlist() -> AnalysisConfig {
    AnalysisConfig {
        mode: AnalysisMode::Playlist,
        ..Default::default()
    }
}

/// Shorthand for full mode analysis.
pub fn full() -> AnalysisConfig {
    AnalysisConfig {
        mode: AnalysisMode::Full,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::test_support::*;
    use crate::analyze::*;

    #[test]
    fn test_mixed_case_features_emit_finite_results() {
        let y = sine(440.0, 22050, 2.0);
        let config = AnalysisConfig {
            features: Some(
                ["KeY", "EnErGy"]
                    .iter()
                    .map(|name| name.to_string())
                    .collect(),
            ),
            ..Default::default()
        };
        let result = analyze_signal(y.view(), 22050, &config).unwrap();
        assert!(result.energy.is_some_and(Float::is_finite));
        assert!(result.key.is_some());
        assert!(result.duration_sec.is_finite());
        assert!(result.bpm.is_finite());
        assert!(result.rms_mean.is_finite());
        assert_eq!(
            result.provenance.requested_features.as_deref(),
            Some(&["energy".to_string(), "key".to_string()][..])
        );
    }

    #[test]
    fn test_analyze_config_accepts_runtime_bpm_range() {
        let config = AnalysisConfig {
            mode: AnalysisMode::Compact,
            features: None,
            bpm_min: Some(79.0),
            bpm_max: Some(192.0),
        };
        assert_eq!(config.bpm_min, Some(79.0));
        assert_eq!(config.bpm_max, Some(192.0));
    }
}
