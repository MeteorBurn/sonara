//! Entry points of the analysis: a file, channels, a mono signal or a batch of files;
//! what is measured on the input's own channels, and the separate 22 050 Hz lane of the
//! aggression's forcefulness and rhythm.

use std::path::Path;

#[cfg(feature = "bench-internals")]
use ndarray::Array1;
use ndarray::ArrayView2;
use rayon::prelude::*;

use super::config::AnalysisConfig;
use super::registry::analysis_feature_names;
use super::track_analysis::TrackAnalysis;
#[cfg(feature = "bench-internals")]
use super::pipeline::RHYTHM_CAPTURE;
use super::pipeline::{analyze_signal_inner, FRAME_CHUNK};
use crate::core::audio;
use crate::error::{Result, SonaraError};
use crate::feature::aggression as aggression_dsp;
use crate::feature::stereo_field::{stereo_field, StereoField};
use crate::feature::zero_crossing::validated_zero_crossing_rate;
use crate::types::Float;

// ============================================================
// Public API
// ============================================================

/// Run one analysis and report a panic inside it as that call's error, so a
/// single input cannot abort a batch or reach a binding as a panic.
// The closure only reads its inputs, and the thread-local caches hold no
// borrow and no half-written entry after an unwind, so resuming is sound.
pub(crate) fn catch_analysis_panic<T>(run: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).unwrap_or_else(|payload| {
        let reason = payload
            .downcast_ref::<&str>()
            .map(|message| message.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "no message".to_owned());
        Err(SonaraError::Numerical(format!("analysis panicked: {reason}")))
    })
}

/// What is measured on the input's own channels at their own rate, before the
/// mono mix.
pub(crate) struct ChannelMeasures {
    pub(crate) channels: usize,
    pub(crate) sample_rate: u32,
    pub(crate) loudness: crate::native_dynamics::Ebur128,
    pub(crate) dynamics: Option<crate::native_dynamics::NativeDynamics>,
    pub(crate) stereo: Option<StereoField>,
    /// The aggression's harshness (acum) and tension (asper).
    pub(crate) sharpness_roughness: Option<(Float, Float)>,
    /// The beat grid of a [`GridMode`](super::config::GridMode) other than SONARA's own.
    pub(crate) grid: Option<crate::rekordbox::Grid>,
}

/// Validate `channels` (n_channels, n_samples) at `sr` and measure what the
/// configuration asks of them. The integrated loudness is always measured.
pub(crate) fn measure_channels(
    channels: ArrayView2<Float>,
    sr: u32,
    config: &AnalysisConfig,
) -> Result<ChannelMeasures> {
    if sr == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "sr",
            reason: "sample rate must be greater than zero".into(),
        });
    }
    if channels.is_empty() {
        return Err(SonaraError::InvalidAudio(
            "signal must contain at least one sample".into(),
        ));
    }
    // One pass over the buffer; the per-channel check only names the bad sample.
    let finite = match channels.as_slice_memory_order() {
        Some(samples) => samples.iter().all(|sample| sample.is_finite()),
        None => channels.iter().all(|sample| sample.is_finite()),
    };
    if !finite {
        for row in channels.outer_iter() {
            validated_zero_crossing_rate(row)?;
        }
    }
    // Independent measures that only read the channels: running them side by
    // side changes no value.
    let (loudness, (dynamics, (stereo, sharpness_roughness))) = rayon::join(
        // The true peak is the costly part: only the `loudness` group reads it.
        || crate::native_dynamics::ebur128_with(channels, sr, config.wants("loudness")),
        || {
            rayon::join(
                || {
                    (config.wants("native_dynamics") || config.wants("amplitude_envelope"))
                        .then(|| crate::native_dynamics::native_dynamics(channels, sr))
                },
                || {
                    rayon::join(
                        || {
                            config
                                .wants("stereo_field")
                                .then(|| stereo_field(channels, sr))
                        },
                        || {
                            config
                                .needs_aggression()
                                .then(|| aggression_dsp::aggression_sharpness_roughness(channels, sr))
                                .transpose()
                        },
                    )
                },
            )
        },
    );
    Ok(ChannelMeasures {
        channels: channels.nrows(),
        sample_rate: sr,
        loudness,
        dynamics,
        stereo,
        sharpness_roughness: sharpness_roughness?,
        grid: crate::rekordbox::beat_grid(channels, sr, config.grid_mode, config.bpm_range())?,
    })
}

/// Analyze a track from a file path with the given configuration: the decoded
/// channels take the path of [`analyze_channels`], plus the file's tags.
pub fn analyze_file(path: &Path, sr: u32, config: &AnalysisConfig) -> Result<TrackAnalysis> {
    catch_analysis_panic(|| analyze_file_unguarded(path, sr, config))
}

fn analyze_file_unguarded(path: &Path, sr: u32, config: &AnalysisConfig) -> Result<TrackAnalysis> {
    config.validate()?;
    // Tags are file-only metadata (see `TrackTags`): read during the decode
    // when requested, at no cost otherwise.
    let (samples, native_sr, n_channels, tags) =
        audio::decode_interleaved(path, config.wants("tags"))?;
    // The decoder's interleaved frames, seen as (n_channels, n_samples): the
    // channels are measured in place and then mixed down inside the same
    // buffer, so the file is held once; another grid mode holds a second copy for a
    // while when the file is not stereo at 44.1 or 48 kHz.
    let frames = (samples.len() / n_channels, n_channels);
    let measured = measure_channels(
        ArrayView2::from_shape(frames, &samples[..frames.0 * frames.1])
            .expect("the slice holds whole frames")
            .reversed_axes(),
        native_sr,
        config,
    )?;
    let native = audio::downmix_interleaved(samples, n_channels);
    let mut result = analyze_native_mono(native.into(), native_sr, sr, config, measured)?;
    result.tags = tags;
    Ok(result)
}

/// Analyze a signal given as channels: `channels` is (n_channels, n_samples)
/// at the rate `channels_sr`, `sr` is the analysis rate (0 = `channels_sr`).
///
/// The one path every input takes. Loudness, dynamics, the stereo field and the
/// aggression's harshness and tension are measured on the channels at
/// `channels_sr`; the channels are then mixed to mono (arithmetic mean) and
/// resampled to the analysis rate for everything else. A single channel at the
/// analysis rate is analyzed without a copy.
pub fn analyze_channels(
    channels: ArrayView2<Float>,
    channels_sr: u32,
    sr: u32,
    config: &AnalysisConfig,
) -> Result<TrackAnalysis> {
    catch_analysis_panic(|| {
        config.validate()?;
        let measured = measure_channels(channels, channels_sr, config)?;
        let native = if channels.nrows() == 1 {
            ndarray::CowArray::from(channels.row(0))
        } else {
            audio::to_mono(channels).into()
        };
        analyze_native_mono(native, channels_sr, sr, config, measured)
    })
}

/// Analyze the mono mix of an input at its own rate `native_sr`; `sr` is the
/// caller's rate (0 = native). `measured` comes from the channels of the mix.
fn analyze_native_mono(
    native: ndarray::CowArray<'_, Float, ndarray::Ix1>,
    native_sr: u32,
    sr: u32,
    config: &AnalysisConfig,
    measured: ChannelMeasures,
) -> Result<TrackAnalysis> {
    // The resampler panics on non-finite samples: reject them before it runs.
    let native_zcr = validated_zero_crossing_rate(native.view())?;
    let caller_sr = if sr == 0 { native_sr } else { sr };
    // At the aggression lane's own rate one lane serves both: the plain path
    // below, which also frees the native copy once it is resampled.
    if config.needs_aggression() && caller_sr != aggression_dsp::AGGRESSION_SAMPLE_RATE {
        // Derive the caller and aggression lanes independently from the source
        // rate. This prevents a lossy caller-rate roundtrip, preserves generic
        // field semantics, and avoids a second file decode.
        let caller = (caller_sr != native_sr)
            .then(|| audio::resample(native.view(), native_sr, caller_sr))
            .transpose()?;
        let caller_view = caller
            .as_ref()
            .map(|audio| audio.view())
            .unwrap_or_else(|| native.view());
        let canonical = (native_sr != aggression_dsp::AGGRESSION_SAMPLE_RATE)
            .then(|| {
                audio::resample(
                    native.view(),
                    native_sr,
                    aggression_dsp::AGGRESSION_SAMPLE_RATE,
                )
            })
            .transpose()?;
        let canonical_view = canonical
            .as_ref()
            .map(|audio| audio.view())
            .unwrap_or_else(|| native.view());
        return analyze_signal_with_precomputed_aggression(
            caller_view,
            caller_sr,
            canonical_view,
            aggression_dsp::AGGRESSION_SAMPLE_RATE,
            config,
            measured,
        );
    }
    let (y, zero_crossing_rate) = if caller_sr != native_sr {
        let resampled = audio::resample(native.view(), native_sr, caller_sr)?;
        // The analysis reads only the resampled copy: free the native one first.
        drop(native);
        let zero_crossing_rate = validated_zero_crossing_rate(resampled.view())?;
        (resampled.into(), zero_crossing_rate)
    } else {
        (native, native_zcr)
    };
    analyze_signal_inner(
        y.view(),
        caller_sr,
        config.needs_extended(),
        zero_crossing_rate,
        config,
        FRAME_CHUNK,
        measured,
    )
}

/// [`analyze_file`] that also returns the rhythm envelopes of its fused pass by
/// name (`onset`, `beat`, `low`, `mid`; frame grid of the pass, hop
/// [`HOP_LENGTH`](super::pipeline::HOP_LENGTH)). Bench tooling only: `None` when no fused pass ran.
#[doc(hidden)]
#[cfg(feature = "bench-internals")]
#[allow(clippy::type_complexity)]
pub fn analyze_file_with_rhythm_envelopes(
    path: &Path,
    sr: u32,
    config: &AnalysisConfig,
) -> Result<(TrackAnalysis, Option<Vec<(&'static str, Array1<Float>)>>)> {
    RHYTHM_CAPTURE.with(|slot| *slot.borrow_mut() = Some(None));
    let result = analyze_file(path, sr, config);
    let captured = RHYTHM_CAPTURE.with(|slot| slot.borrow_mut().take()).flatten();
    result.map(|analysis| (analysis, captured.map(|envelopes| envelopes.named())))
}

/// Analyze a pre-loaded mono signal with the given configuration: the
/// one-channel case of [`analyze_channels`], analyzed at its own rate `sr`.
pub fn analyze_signal(
    y: ndarray::ArrayView1<Float>,
    sr: u32,
    config: &AnalysisConfig,
) -> Result<TrackAnalysis> {
    analyze_channels(y.insert_axis(ndarray::Axis(0)), sr, sr, config)
}

#[inline(never)]
fn analyze_signal_with_precomputed_aggression(
    y: ndarray::ArrayView1<Float>,
    sr: u32,
    canonical: ndarray::ArrayView1<Float>,
    canonical_sr: u32,
    config: &AnalysisConfig,
    measured: ChannelMeasures,
) -> Result<TrackAnalysis> {
    if canonical_sr != aggression_dsp::AGGRESSION_SAMPLE_RATE {
        return Err(SonaraError::InvalidParameter {
            param: "canonical_sr",
            reason: format!(
                "aggression lane requires {} Hz audio, got {canonical_sr} Hz",
                aggression_dsp::AGGRESSION_SAMPLE_RATE
            ),
        });
    }
    // Preserve every generic field in the caller's sample-rate domain. Merely
    // remove the opt-in aggression request so its DSP dependencies do
    // not force an unnecessary native-rate extended pass.
    let mut native_config = config.clone();
    match native_config.features.as_mut() {
        Some(features) => features.retain(|feature| !feature.eq_ignore_ascii_case("aggression")),
        // No list means Full mode turned aggression on: Full emits every
        // feature, so the same run without aggression is the full list minus it.
        None => {
            native_config.features = Some(
                analysis_feature_names()
                    .filter(|name| *name != "aggression")
                    .map(str::to_owned)
                    .collect(),
            )
        }
    }
    let native_zcr = validated_zero_crossing_rate(y)?;
    let mut result = analyze_signal_inner(
        y,
        sr,
        native_config.needs_extended(),
        native_zcr,
        &native_config,
        FRAME_CHUNK,
        measured,
    )?;

    let aggression = analyze_canonical_aggression(canonical)?;
    result.aggression_forcefulness = Some(aggression.forcefulness);
    result.aggression_rhythm = Some(aggression.rhythm);
    result.provenance.requested_features = config.requested_feature_names();
    Ok(result)
}

pub(crate) fn analyze_canonical_aggression(
    canonical: ndarray::ArrayView1<Float>,
) -> Result<aggression_dsp::AggressionAnalysis> {
    if canonical.is_empty() {
        return Err(SonaraError::InvalidAudio(
            "signal must contain at least one sample".into(),
        ));
    }
    validated_zero_crossing_rate(canonical)?;
    aggression_dsp::aggression_canonical_lane(canonical)
}

/// Analyze multiple files in parallel.
///
/// Failures are isolated per file: the returned vector has exactly one entry
/// per input path, in the same order as `paths`, and a decode/IO failure on one
/// file yields an `Err` for that entry only — it never aborts or poisons the
/// rest of the batch. This is the robustness contract the Python `analyze_batch`
/// binding relies on when analyzing large libraries.
pub fn analyze_batch(
    paths: &[&Path],
    sr: u32,
    config: &AnalysisConfig,
) -> Vec<Result<TrackAnalysis>> {
    analyze_batch_with(paths, sr, config, |_, _| {})
}

/// Like [`analyze_batch`], invoking `on_done(done, total)` after each file
/// completes (success or failure). `done` counts completions in completion
/// order — not input order; the returned Vec is input-ordered. The callback
/// runs on rayon worker threads: keep it cheap and non-blocking.
pub fn analyze_batch_with<F>(
    paths: &[&Path],
    sr: u32,
    config: &AnalysisConfig,
    on_done: F,
) -> Vec<Result<TrackAnalysis>>
where
    F: Fn(usize, usize) + Sync,
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    let total = paths.len();
    let done = AtomicUsize::new(0);
    paths
        .par_iter()
        .map(|path| {
            let r = analyze_file(path, sr, config);
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            on_done(n, total);
            r
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::augment::merge_feature_fields;
    use crate::analyze::test_support::*;
    use crate::analyze::*;
    use ndarray::Array1;
    use std::collections::HashSet;
    use std::f32::consts::PI;

    /// A file's channels as (n_channels, n_samples), de-interleaved one sample
    /// at a time: built apart from the view `analyze_file` measures on.
    fn decoded_channels(
        path: &Path,
        want_tags: bool,
    ) -> (ndarray::Array2<Float>, u32, Option<audio::TrackTags>) {
        let (samples, sr, n, tags) = audio::decode_interleaved(path, want_tags).unwrap();
        let channels =
            ndarray::Array2::from_shape_fn((n, samples.len() / n), |(ch, i)| samples[i * n + ch]);
        (channels, sr, tags)
    }

    #[test]
    fn test_analyze_compact() {
        let y = sine(440.0, 22050, 2.0);
        let result = analyze_signal(y.view(), 22050, &compact()).unwrap();
        assert!(result.duration_sec > 1.9 && result.duration_sec < 2.1);
        assert!(result.bpm > 30.0 && result.bpm < 320.0);
        assert!(result.rms_mean > 0.0);
        assert!(result.spectral_centroid_mean > 0.0);
        // Compact: no extended features
        assert!(result.spectral_bandwidth_mean.is_none());
        assert!(result.mfcc_mean.is_none());
        assert!(result.energy.is_none());
    }

    #[test]
    fn test_public_signal_validation_rejects_invalid_audio_in_every_mode() {
        for mode in [AnalysisMode::Compact, AnalysisMode::Full] {
            let config = AnalysisConfig {
                mode,
                ..Default::default()
            };
            let empty = Array1::<Float>::zeros(0);
            assert!(matches!(
                analyze_signal(empty.view(), 22050, &config),
                Err(SonaraError::InvalidAudio(_))
            ));

            let valid = Array1::<Float>::zeros(2048);
            assert!(matches!(
                analyze_signal(valid.view(), 0, &config),
                Err(SonaraError::InvalidParameter { param: "sr", .. })
            ));

            for invalid in [Float::NAN, Float::INFINITY, Float::NEG_INFINITY] {
                let mut signal = valid.clone();
                signal[17] = invalid;
                assert!(matches!(
                    analyze_signal(signal.view(), 22050, &config),
                    Err(SonaraError::InvalidAudio(_))
                ));
            }
        }
    }

    #[test]
    fn test_analyze_signal_strided_view_matches_contiguous_copy() {
        // NumPy `analyze_signal(y[::2])` panicked inside Rust instead of analysing.
        let (y, sr) = crate::core::audio::load(&fixture("tagged.flac"), 0, true, 0.0, 0.0).unwrap();
        let config = AnalysisConfig::default();
        for view in [y.slice(ndarray::s![..;2]), y.slice(ndarray::s![..;-1])] {
            let copy = ndarray::Array1::from(view.to_vec());
            assert_eq!(
                analyze_signal(view, sr, &config).unwrap(),
                analyze_signal(copy.view(), sr, &config).unwrap()
            );
        }
    }

    #[test]
    fn test_analyze_file_tags_populated() {
        let config = AnalysisConfig {
            mode: AnalysisMode::Compact,
            features: Some(["tags"].iter().map(|s| s.to_string()).collect()),
            ..Default::default()
        };
        let result = analyze_file(&fixture("tagged.flac"), 22050, &config).unwrap();
        let t = result.tags.expect("tags requested → Some");
        assert_eq!(t.title.as_deref(), Some("Test Title"));
        assert_eq!(t.artist.as_deref(), Some("Test Artist"));
        assert_eq!(t.album.as_deref(), Some("Test Album"));
        assert_eq!(t.genre.as_deref(), Some("Electronic"));
        assert_eq!(t.year, Some(2024));
        assert_eq!(t.track_no, Some(3));
        // tags must NOT trigger the extended DSP pass.
        assert!(
            result.mfcc_mean.is_none(),
            "tags must not enable extended features"
        );
        assert!(result.energy.is_none());
        assert!(result.chroma_mean.is_none());
    }

    #[test]
    fn test_analyze_file_default_no_tags() {
        let result = analyze_file(&fixture("tagged.flac"), 22050, &compact()).unwrap();
        assert!(result.tags.is_none(), "tags not requested → None");
        // Full reads them.
        let result = analyze_file(&fixture("tagged.flac"), 22050, &full()).unwrap();
        assert_eq!(result.tags.unwrap().title.as_deref(), Some("Test Title"));
    }

    #[test]
    fn test_aggression_ignores_the_bpm_range_fold() {
        // The in-pass lane (22050 Hz) must not read the range-folded tempo and the
        // beats retracked at it: the canonical lane tracks without a range, so a
        // folding range would move the rhythm component at 22050 Hz only.
        let (y, sr) = audio::load(&fixture("corrupt.mp3"), 22050, true, 0.0, 0.0).unwrap();
        let free = analyze_signal(y.view(), sr, &feature_config(&["aggression"])).unwrap();
        let mut folding = feature_config(&["aggression"]);
        folding.bpm_min = Some(60.0);
        folding.bpm_max = Some(119.0);
        let folded = analyze_signal(y.view(), sr, &folding).unwrap();
        // The fixture tracks at ~35 BPM; 60-119 doubles it and retracks the beats.
        assert!(folded.bpm != free.bpm, "the range must fold the tempo");
        assert!(
            folded.beats != free.beats,
            "the folded tempo must retrack the beats"
        );
        assert_eq!(folded.aggression_rhythm, free.aggression_rhythm);
        assert_eq!(folded.aggression_forcefulness, free.aggression_forcefulness);
        assert_eq!(folded.aggression_harshness, free.aggression_harshness);
        assert_eq!(folded.aggression_tension, free.aggression_tension);
    }

    #[test]
    fn test_aggression_uses_fused_evidence_without_dependency_leakage() {
        let y = sine(440.0, 22050, 2.0);
        let aggression_only = AnalysisConfig {
            features: Some(HashSet::from(["aggression".to_owned()])),
            ..Default::default()
        };
        assert!(aggression_only.needs_extended());
        let result = analyze_signal(y.view(), 22050, &aggression_only).unwrap();
        let components = [
            result.aggression_forcefulness,
            result.aggression_harshness,
            result.aggression_tension,
            result.aggression_rhythm,
        ]
        .map(|value| value.expect("aggression requested"));
        let [forcefulness, sharpness, roughness, rhythm] = components;
        assert!((0.0..=1.0).contains(&forcefulness) && (0.0..=1.0).contains(&rhythm));
        // Acum and asper have no upper limit.
        assert!(sharpness > 0.0 && sharpness.is_finite());
        assert!(roughness >= 0.0 && roughness.is_finite());
        assert!(result.embedding.is_none());
        assert!(result.embedding_version.is_none());
        assert!(result.mfcc_mean.is_none());
        assert!(result.chroma_mean.is_none());
        assert!(result.spectral_contrast_mean.is_none());
        assert!(result.energy.is_none());
        assert!(result.danceability.is_none());
        assert!(result.key.is_none());
        assert!(result.valence.is_none());
        assert!(result.dissonance.is_none());
        assert!(result.chord_sequence.is_none());

        let with_embedding = AnalysisConfig {
            features: Some(HashSet::from([
                "aggression".to_owned(),
                "embedding".to_owned(),
            ])),
            ..Default::default()
        };
        let both = analyze_signal(y.view(), 22050, &with_embedding).unwrap();
        assert_eq!(
            components.map(Float::to_bits),
            [
                both.aggression_forcefulness,
                both.aggression_harshness,
                both.aggression_tension,
                both.aggression_rhythm,
            ]
            .map(|value| value.expect("aggression requested").to_bits())
        );
        assert_eq!(
            both.embedding_version,
            Some(crate::similarity::SIMILARITY_VERSION)
        );
    }

    fn same_lane_file_config() -> AnalysisConfig {
        AnalysisConfig {
            mode: AnalysisMode::Playlist,
            features: Some(HashSet::from([
                "aggression".to_owned(),
                "embedding".to_owned(),
                "key".to_owned(),
                "key_candidates".to_owned(),
                "loudness".to_owned(),
                "structure".to_owned(),
                "tags".to_owned(),
                "vocalness".to_owned(),
            ])),
            ..Default::default()
        }
    }

    fn legacy_same_lane_file(path: &Path, config: &AnalysisConfig) -> TrackAnalysis {
        let (channels, native_sr, tags) = decoded_channels(path, true);
        let measured = measure_channels(channels.view(), native_sr, config).unwrap();
        let native = audio::to_mono(channels.view());
        let canonical = (native_sr != aggression_dsp::AGGRESSION_SAMPLE_RATE)
            .then(|| {
                audio::resample(
                    native.view(),
                    native_sr,
                    aggression_dsp::AGGRESSION_SAMPLE_RATE,
                )
            })
            .transpose()
            .unwrap();
        let canonical_view = canonical
            .as_ref()
            .map(|audio| audio.view())
            .unwrap_or_else(|| native.view());
        let mut result = analyze_signal_with_precomputed_aggression(
            canonical_view,
            aggression_dsp::AGGRESSION_SAMPLE_RATE,
            canonical_view,
            aggression_dsp::AGGRESSION_SAMPLE_RATE,
            config,
            measured,
        )
        .unwrap();
        result.tags = tags;
        result
    }

    #[test]
    fn test_aggression_file_same_lane_is_bit_identical_to_two_pass_route() {
        let config = same_lane_file_config();
        let native_canonical = fixture("tagged.flac");
        assert_eq!(
            analyze_file(&native_canonical, 0, &config).unwrap(),
            legacy_same_lane_file(&native_canonical, &config),
        );

        let noncanonical = std::env::temp_dir().join(format!(
            "sonara-aggression-same-lane-{}.wav",
            std::process::id()
        ));
        let specification = hound::WavSpec {
            channels: 1,
            sample_rate: 44_100,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&noncanonical, specification).unwrap();
        for index in 0..44_100 * 2 {
            let time = index as Float / 44_100.0;
            let sample =
                0.4 * (2.0 * PI * 220.0 * time).sin() + 0.2 * (2.0 * PI * 2_317.0 * time).sin();
            writer
                .write_sample((sample * i16::MAX as Float) as i16)
                .unwrap();
        }
        writer.finalize().unwrap();
        assert_eq!(
            analyze_file(
                &noncanonical,
                aggression_dsp::AGGRESSION_SAMPLE_RATE,
                &config,
            )
            .unwrap(),
            legacy_same_lane_file(&noncanonical, &config),
        );
        std::fs::remove_file(noncanonical).unwrap();
    }

    #[test]
    fn test_analyze_signal_never_has_tags() {
        let y = sine(440.0, 22050, 2.0);
        // Even when "tags" is (meaninglessly) requested for a bare signal.
        let config = AnalysisConfig {
            mode: AnalysisMode::Compact,
            features: Some(["tags"].iter().map(|s| s.to_string()).collect()),
            ..Default::default()
        };
        let result = analyze_signal(y.view(), 22050, &config).unwrap();
        assert!(
            result.tags.is_none(),
            "analyze_signal has no file → tags None"
        );
    }

    #[test]
    fn test_analyze_batch_with_progress() {
        use std::sync::Mutex;
        // Mix a real fixture (Ok) with nonexistent paths (Err). Errors still
        // count as completions, so the callback must fire for every input.
        let real = fixture("tagged.flac");
        let paths: Vec<&Path> = vec![
            real.as_path(),
            Path::new("/nonexistent/one.flac"),
            Path::new("/nonexistent/two.flac"),
        ];
        let len = paths.len();
        // Fn + Sync: record (done, total) pairs from the worker threads.
        let calls: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
        let results = analyze_batch_with(&paths, 22050, &compact(), |done, total| {
            calls.lock().unwrap().push((done, total));
        });

        // One result per input, in input order.
        assert_eq!(results.len(), len);
        assert!(results[0].is_ok(), "real fixture should analyze");
        assert!(results[1].is_err(), "nonexistent path should error");
        assert!(results[2].is_err(), "nonexistent path should error");

        // Callback fired exactly once per input; total constant == len.
        let mut recorded = calls.into_inner().unwrap();
        assert_eq!(recorded.len(), len, "callback fires once per file");
        assert!(
            recorded.iter().all(|&(_, total)| total == len),
            "total is constant == len"
        );

        // `done` values are a permutation of 1..=len (completion order varies).
        let mut dones: Vec<usize> = recorded.drain(..).map(|(d, _)| d).collect();
        dones.sort_unstable();
        assert_eq!(
            dones,
            (1..=len).collect::<Vec<_>>(),
            "done values are 1..=len"
        );
    }

    #[test]
    fn test_non_finite_audio_is_an_error_before_resampling() {
        let mut y = sine(440.0, 48000, 1.0);
        y[1000] = Float::NAN;
        // Full computes aggression in a separate 22.05 kHz lane off its rate.
        assert!(matches!(
            analyze_signal(y.view(), 48000, &full()),
            Err(SonaraError::InvalidAudio(_))
        ));
        // A file decoded at 48 kHz and analyzed at the default rate.
        assert!(matches!(
            analyze_channels(y.view().insert_axis(ndarray::Axis(0)), 48000, 22050, &playlist()),
            Err(SonaraError::InvalidAudio(_))
        ));
    }

    /// 1 s float WAV at 48 kHz; `nan_at` plants one non-finite sample.
    fn write_float_wav(path: &Path, nan_at: Option<usize>) {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        let mut writer = hound::WavWriter::create(path, spec).unwrap();
        for (index, &sample) in sine(440.0, 48000, 1.0).iter().enumerate() {
            let sample = if Some(index) == nan_at { Float::NAN } else { sample };
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();
    }

    // A file the analysis cannot process is that file's error: the rest of the
    // batch keeps its results, in input order.
    #[test]
    fn test_batch_isolates_a_file_with_non_finite_samples() {
        let dir = std::env::temp_dir();
        let good = dir.join(format!("sonara-batch-good-{}.wav", std::process::id()));
        let bad = dir.join(format!("sonara-batch-nan-{}.wav", std::process::id()));
        write_float_wav(&good, None);
        write_float_wav(&bad, Some(1000));
        let paths: Vec<&Path> = vec![good.as_path(), bad.as_path(), good.as_path()];
        let results = analyze_batch(&paths, 22050, &playlist());
        let _ = std::fs::remove_file(&good);
        let _ = std::fs::remove_file(&bad);
        assert_eq!(results.len(), 3);
        assert!(results[0].is_ok() && results[2].is_ok());
        let err = results[1].as_ref().unwrap_err();
        assert!(matches!(err, SonaraError::InvalidAudio(_)), "{err}");
    }

    #[test]
    fn test_panic_inside_analysis_is_reported_as_an_error() {
        let err = catch_analysis_panic(|| -> Result<()> { panic!("boom") }).unwrap_err();
        assert!(
            matches!(&err, SonaraError::Numerical(reason) if reason.contains("boom")),
            "{err}"
        );
        // A formatted panic carries a `String` payload, not a `&str`.
        let frame = std::hint::black_box(3);
        let err =
            catch_analysis_panic(|| -> Result<()> { panic!("boom at frame {frame}") }).unwrap_err();
        assert!(
            matches!(&err, SonaraError::Numerical(reason) if reason.contains("frame 3")),
            "{err}"
        );
    }

    // A decoded file and the same channels passed as a signal take one path:
    // the records are equal at the file's rate and resampled, mono and stereo.
    #[test]
    fn test_file_and_its_channels_give_the_same_record() {
        let dir = std::env::temp_dir();
        let at_44k = dir.join(format!("sonara-route-44k-{}.wav", std::process::id()));
        let at_48k = dir.join(format!("sonara-route-48k-{}.wav", std::process::id()));
        write_augment_wav(&at_44k);
        write_float_wav(&at_48k, None);
        let stereo = write_stereo_field_wav("route");
        for path in [&at_44k, &at_48k, &stereo] {
            let (channels, native_sr, _) = decoded_channels(path, false);
            for sr in [0, 22050] {
                let from_channels =
                    analyze_channels(channels.view(), native_sr, sr, &full()).unwrap();
                let from_file = analyze_file(path, sr, &full()).unwrap();
                assert!(from_file == from_channels, "{} sr={sr}", path.display());
            }
            let _ = std::fs::remove_file(path);
        }
    }

    #[test]
    fn test_empty_signal_is_an_error_not_a_panic() {
        let empty = Array1::<Float>::zeros(0);
        assert!(matches!(
            validated_zero_crossing_rate(empty.view()),
            Err(SonaraError::InvalidAudio(_))
        ));
    }

    // --- loudness / native_dynamics / amplitude_envelope / stereo_field ---

    const NATIVE_FEATURES: [&str; 4] = [
        "loudness",
        "native_dynamics",
        "amplitude_envelope",
        "stereo_field",
    ];

    /// Stereo 16-bit 48 kHz WAV: 1 kHz sine at `peak_dbfs` (silence if `None`),
    /// in phase on both channels.
    fn write_native_dynamics_wav(
        tag: &str,
        peak_dbfs: Option<f64>,
        secs: usize,
    ) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "sonara-native-dynamics-{tag}-{}.wav",
            std::process::id()
        ));
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let amp = peak_dbfs.map_or(0.0, |db| 10f64.powf(db / 20.0));
        let mut writer = hound::WavWriter::create(&path, spec).unwrap();
        for i in 0..48_000 * secs {
            let phase = 2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 48_000.0;
            let sample = (amp * phase.sin() * 32768.0).round() as i16;
            writer.write_sample(sample).unwrap();
            writer.write_sample(sample).unwrap();
        }
        writer.finalize().unwrap();
        path
    }

    fn loudness_fields(r: &TrackAnalysis) -> (Option<Vec<Float>>, [Option<Float>; 5]) {
        (
            r.loudness_curve.clone(),
            [
                r.true_peak_db,
                r.replaygain_db,
                r.loudness_momentary_max_db,
                r.loudness_short_term_max_db,
                r.loudness_range_lu,
            ],
        )
    }

    fn native_dynamics_fields(r: &TrackAnalysis) -> [Option<Float>; 3] {
        [
            r.sample_peak_dbfs,
            r.crest_factor_db,
            r.crest_factor_frame_mean_db,
        ]
    }

    fn amplitude_envelope_fields(r: &TrackAnalysis) -> (Option<Vec<Float>>, [Option<Float>; 2]) {
        (
            r.amplitude_envelope.clone(),
            [r.amplitude_envelope_hop_sec, r.amplitude_envelope_frame_sec],
        )
    }

    /// `r` with the 16 fields of the channel groups and the recorded request cleared.
    fn without_native_fields(mut r: TrackAnalysis) -> TrackAnalysis {
        let blank = analyze_signal(sine(440.0, 22050, 0.5).view(), 22050, &compact()).unwrap();
        for name in NATIVE_FEATURES {
            merge_feature_fields(&mut r, &blank, name);
        }
        r.provenance.requested_features = None;
        r
    }

    #[test]
    fn test_native_dynamics_reference_tone() {
        let path = write_native_dynamics_wav("tone", Some(-23.0), 5);
        let r = analyze_file(&path, 22050, &feature_config(&NATIVE_FEATURES)).unwrap();
        std::fs::remove_file(&path).unwrap();

        // EBU Tech 3341 case: a -23 dBFS 1 kHz stereo sine reads -23.0 LUFS.
        let lufs = r.loudness_lufs;
        assert!((lufs + 23.0).abs() < 0.1, "{lufs}");
        let (curve, levels) = loudness_fields(&r);
        for v in levels {
            assert!(v.is_some_and(Float::is_finite), "{v:?}");
        }
        assert_eq!(r.replaygain_db, Some(-18.0 - lufs));
        // 3 s windows at a 1 s hop over 5 s.
        assert_eq!(curve.map(|c| c.len()), Some(3));
        assert_eq!(r.native_sample_rate, Some(48_000));
        assert_eq!(r.native_channels, Some(2));
        let peak = r.sample_peak_dbfs.unwrap();
        assert!((peak + 23.0).abs() < 0.05, "{peak}");
        let crest = r.crest_factor_db.unwrap();
        assert!((crest - 3.01).abs() < 0.05, "{crest}");
        let frame_crest = r.crest_factor_frame_mean_db.unwrap();
        assert!((frame_crest - 3.01).abs() < 0.1, "{frame_crest}");

        let n = 48_000 * 5;
        let envelope = r.amplitude_envelope.as_ref().unwrap();
        assert_eq!(envelope.len(), 1 + (n * 22050) / (512 * 48_000));
        let amp = 10f32.powf(-23.0 / 20.0);
        assert!(envelope.iter().all(|&v| (v - amp).abs() < 1e-3));
        let hop = crate::native_dynamics::ENVELOPE_HOP_SEC as Float;
        let frame = crate::native_dynamics::ENVELOPE_FRAME_SEC as Float;
        assert_eq!(r.amplitude_envelope_hop_sec, Some(hop));
        assert_eq!(r.amplitude_envelope_frame_sec, Some(frame));
        assert!((hop - 0.02322).abs() < 1e-5 && (frame - 0.09288).abs() < 1e-5);
    }

    #[test]
    fn test_native_dynamics_presence_follows_requests() {
        let path = write_native_dynamics_wav("presence", Some(-23.0), 5);
        let run = |names: &[&str]| analyze_file(&path, 22050, &feature_config(names)).unwrap();
        let none = run(&["rms"]);
        let all = run(&NATIVE_FEATURES);
        // Each feature fills its own group only.
        let groups = |r: &TrackAnalysis| {
            [
                loudness_fields(r) != loudness_fields(&none),
                native_dynamics_fields(r) != native_dynamics_fields(&none),
                amplitude_envelope_fields(r) != amplitude_envelope_fields(&none),
                stereo_field_fields(r) != stereo_field_fields(&none),
            ]
        };
        assert_eq!(loudness_fields(&none), (None, [None; 5]));
        assert_eq!(native_dynamics_fields(&none), [None; 3]);
        // Every analysis records what its channel features were measured on.
        assert_eq!(none.native_sample_rate, Some(48_000));
        assert_eq!(none.native_channels, Some(2));
        assert_eq!(amplitude_envelope_fields(&none), (None, [None; 2]));
        assert_eq!(stereo_field_fields(&none), [None; 4]);
        assert_eq!(groups(&all), [true; 4]);
        for (i, name) in NATIVE_FEATURES.iter().enumerate() {
            let one = run(&[*name]);
            let mut expected = [false; 4];
            expected[i] = true;
            assert_eq!(groups(&one), expected, "{name}");
            // The envelope run shares the dynamics pass but emits the same values.
            assert_eq!(
                [
                    loudness_fields(&one) == loudness_fields(&all),
                    native_dynamics_fields(&one) == native_dynamics_fields(&all),
                    amplitude_envelope_fields(&one) == amplitude_envelope_fields(&all),
                    stereo_field_fields(&one) == stereo_field_fields(&all),
                ],
                expected,
                "{name}"
            );
        }

        // A signal takes the same path: one channel at its own rate.
        let y = sine(440.0, 22050, 2.0);
        let signal = analyze_signal(y.view(), 22050, &feature_config(&NATIVE_FEATURES)).unwrap();
        assert_eq!(groups(&signal), [true; 4]);
        assert_eq!(signal.native_sample_rate, Some(22050));
        assert_eq!(signal.native_channels, Some(1));
        std::fs::remove_file(&path).unwrap();

        // Digital silence: levels are undefined, the envelope is all zeros.
        let silent = write_native_dynamics_wav("silence", None, 1);
        let z = analyze_file(&silent, 22050, &feature_config(&NATIVE_FEATURES)).unwrap();
        std::fs::remove_file(&silent).unwrap();
        assert_eq!(loudness_fields(&z), (Some(Vec::new()), [None; 5]));
        assert_eq!(z.loudness_lufs, -70.0);
        assert_eq!(native_dynamics_fields(&z), [None; 3]);
        assert_eq!(stereo_field_fields(&z), [None; 4]);
        assert!(z
            .amplitude_envelope
            .is_some_and(|e| !e.is_empty() && e.iter().all(|&v| v == 0.0)));
    }

    #[test]
    fn test_native_dynamics_leave_other_fields_bit_identical() {
        let wav = write_native_dynamics_wav("identical", Some(-6.0), 3);
        let bases = [vec!["rms"], vec!["rms", "tags"], vec!["rms", "aggression"]];
        for path in [wav.clone(), fixture("tagged.flac")] {
            for base in &bases {
                // 0 = native rate; 22050 and 16000 resample (and split the
                // aggression lanes).
                for sr in [0, 22050, 16000] {
                    let mut names = base.clone();
                    names.extend(NATIVE_FEATURES);
                    let with = analyze_file(&path, sr, &feature_config(&names)).unwrap();
                    let plain = analyze_file(&path, sr, &feature_config(base)).unwrap();
                    assert!(
                        without_native_fields(with) == without_native_fields(plain),
                        "{} sr={sr} {base:?}",
                        path.display()
                    );
                }
            }
        }
        std::fs::remove_file(&wav).unwrap();
    }

    #[test]
    fn test_native_dynamics_augment_merge_moves_fields() {
        let path = write_native_dynamics_wav("merge", Some(-23.0), 5);
        let fresh = analyze_file(&path, 22050, &feature_config(&NATIVE_FEATURES)).unwrap();
        let cached = analyze_file(&path, 22050, &feature_config(&["rms"])).unwrap();

        let mut out = cached.clone();
        // A record measured on other channels: the group brings its own level.
        out.loudness_lufs = -1.0;
        merge_feature_fields(&mut out, &fresh, "loudness");
        assert_eq!(out.loudness_lufs, fresh.loudness_lufs);
        assert_eq!(loudness_fields(&out), loudness_fields(&fresh));
        assert_eq!(native_dynamics_fields(&out), [None; 3]);
        assert_eq!(out.native_sample_rate, Some(48_000));
        merge_feature_fields(&mut out, &fresh, "native_dynamics");
        assert_eq!(native_dynamics_fields(&out), native_dynamics_fields(&fresh));
        assert_eq!(amplitude_envelope_fields(&out), (None, [None; 2]));
        merge_feature_fields(&mut out, &fresh, "amplitude_envelope");
        assert_eq!(
            amplitude_envelope_fields(&out),
            amplitude_envelope_fields(&fresh)
        );
        assert_eq!(stereo_field_fields(&out), [None; 4]);
        merge_feature_fields(&mut out, &fresh, "stereo_field");
        assert_eq!(stereo_field_fields(&out), stereo_field_fields(&fresh));

        // End to end: the audio fallback of augment fills the same values.
        let augmented =
            augment_analysis(&cached, &NATIVE_FEATURES, Some(&path), &compact()).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(without_native_fields(augmented.clone()) == without_native_fields(cached));
        assert_eq!(loudness_fields(&augmented), loudness_fields(&fresh));
        assert_eq!(
            native_dynamics_fields(&augmented),
            native_dynamics_fields(&fresh)
        );
        assert_eq!(
            amplitude_envelope_fields(&augmented),
            amplitude_envelope_fields(&fresh)
        );
        assert_eq!(stereo_field_fields(&augmented), stereo_field_fields(&fresh));
    }
}
