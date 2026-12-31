//! The analysis result: every field of `TrackAnalysis`, how it was produced and the schema version.

use super::registry::AnalysisMode;
use crate::core::audio::TrackTags;
use crate::structure::SegmentEvent;
use crate::tonal::ChordEvent;
use crate::types::Float;

/// Version of the `TrackAnalysis` result schema. Bump whenever the meaning,
/// unit, or time base of an existing field changes (e.g. a different
/// `HOP_LENGTH`, a re-derived curve, renamed/retyped fields) — additions of
/// new fields do NOT require a bump. Consumers persisting analysis results
/// compare this against `AnalysisProvenance::schema_version` to detect stale
/// records.
///
/// v2 (2026-07-17): chroma filterbank gained librosa-parity octave-domain
/// Gaussian weighting, changing all chroma-derived fields (chroma, key,
/// tonal features) at every sample rate — most visibly at sr > 22050.
///
/// v3 (2026-07-17): `vocalness`/`instrumentalness` re-derived from mid-band
/// spectral contrast (heuristic v2) instead of the mel-based v1 heuristic —
/// different semantics and values, and they now require the extended pass.
/// Also recalibrated the absolute scales of `acousticness` (added a brightness
/// term; electronic < 0.3, acoustic > 0.6 on real music) and `danceability`
/// (monotonic logistic remap spreading the output across `[0, 1]`) — values
/// change, orderings are largely preserved. Consumers with 0.2.2/0.2.3-era
/// cutoffs on these fields must re-derive.
///
/// v4 (2026-07-20): tied `predominant_chord` counts now resolve to the
/// lexicographically smallest label instead of depending on randomized map
/// iteration. Persisted analyses must be refreshed because an old tied result
/// may contain any of the equally frequent chord labels.
///
/// v5 (2026-07-22): `aggression_score` is now a fused physical/perceptual rank
/// with independent support and diagnostics, not the legacy similarity-vector
/// probability. Stored aggression values require an audio rescan.
///
/// v6 (2026-07-24): bundled aggression values are evaluated at the model's
/// canonical 22.05 kHz sample rate. Main-pass fields and frame provenance stay
/// in the caller-requested sample-rate domain.
///
/// v7 (2026-10-02): `bpm` and `bpm_raw` are the period of the tracked beats
/// (a hierarchical consensus of beat pairs) instead of the fractional ACF
/// peak, which remains the fallback; a steady track whose beats fit the
/// nearest integer tempo reports that integer. The beats are tracked on the
/// onset envelope of the mel bins below 3.2 kHz; the tempo estimate and
/// `bpm_candidates` still come from the broadband envelope. The tempo level is
/// re-checked against up to five other ACF levels by tracking each again at
/// its own tempo, whatever the caller's range. Same meaning and
/// units; stored `bpm`, `bpm_raw` and `beats`, and what derives from them,
/// differ.
///
/// v8 (2026-11-26): the chord HPCP weights a peak just below C like a peak
/// just below any other note, so stored `chord_sequence`, `chord_events`,
/// `chord_change_rate` and `predominant_chord` differ, and with the change
/// rate dimension 42 of `embedding`. `downbeats` use a 3-beat bar where the
/// meter reads "3/4", requested or not, and a 4-beat bar otherwise. `segments`
/// are cut on those bars, and `intro_end_sec` / `outro_start_sec` are edges of
/// segments. `loudness_lufs` no longer reads long signals as
/// quieter (the mean square is summed in f64): stored values are low by a few
/// hundredths of a dB on a track and by about a dB on an hour-long mix, and
/// `replaygain_db` and dimension 39 of `embedding` follow. `spectral_flatness_*`
/// and `spectral_contrast_*` cover only the sounding frames, so on a track
/// with silence, a fade or a quiet tail they differ, and with them
/// `acousticness`, the heuristic `vocalness`/`instrumentalness` and dimensions
/// 25-30 and 34 of `embedding`. `tempo_curve`, `tempo_variability` and
/// `grid_stability` are measured between the beats' sub-frame positions
/// instead of whole frames, so all three differ; `tempo_curve` is no longer
/// recomputed
/// from a record without the audio. `time_signature` comes from the
/// recurrence of beat descriptors and reads only "4/4" (duple or quadruple),
/// "3/4" (triple) or "N/A" (undecided); a stored value may read "2/4", "5/4",
/// "6/4" or "7/4". The scores in `bpm_candidates` no longer carry a factor
/// that depends on the length of the track (1/4 to 1/2, halving at every
/// power of two of the frame count), so they and `bpm_confidence` differ; a
/// track whose strongest candidate
/// lies at 90-95 BPM with a score near 4.0 can get another tempo and other
/// beats. `dissonance` follows the formula of Hutchinson and Knopoff over the
/// sounding frames, so every stored value differs, and with it dimension 41 of
/// `embedding`. The key is found with profiles for electronic music, so
/// `key`, `key_confidence`, `key_camelot`, `key_candidates` and dimensions
/// 43-45 of `embedding` can differ. The other fields keep their meaning and
/// units.
pub const ANALYSIS_SCHEMA_VERSION: u32 = 8;

/// Provenance metadata: how an analysis result was produced.
///
/// Makes a persisted [`TrackAnalysis`] self-describing — a consumer can
/// convert frame indices to seconds (`frame * hop_length / sample_rate`) and
/// detect stale stored records by comparing `schema_version` against
/// [`ANALYSIS_SCHEMA_VERSION`] without out-of-band knowledge.
///
/// `sample_rate`/`hop_length` describe the main analysis pass only; the
/// `fingerprint` field lives in its own fixed internal sample-rate space and
/// carries its own version (see [`crate::fingerprint`]), as does `embedding`
/// (`embedding_version`).
// `Eq` was dropped (0.3.x) when the float-typed `bpm_min`/`bpm_max` fields
// were added — floats are only `PartialEq`. No consumer relied on `Eq`.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalysisProvenance {
    /// Value of [`ANALYSIS_SCHEMA_VERSION`] at analysis time.
    pub schema_version: u32,
    /// Effective sample rate (Hz) the analyzed signal was at — after any
    /// resampling by `analyze_file`. Frame indices are valid against this
    /// rate only.
    pub sample_rate: u32,
    /// STFT hop length (samples) of the main pass.
    pub hop_length: usize,
    /// The configured [`AnalysisMode`]. Ignored by feature selection when
    /// `requested_features` is `Some` (an explicit list overrides the mode).
    pub mode: AnalysisMode,
    /// The explicit `features=[...]` request (sorted), if one was given.
    pub requested_features: Option<Vec<String>>,
    /// The octave-folding lower tempo bound (`AnalysisConfig::bpm_min`) in
    /// effect at analysis time; `None` when the config left it unset. Recorded
    /// because the configured range changes the reported `bpm` (out-of-range
    /// raw tempos are folded by octaves into it) — without it, two results for
    /// the same audio can silently diverge with no visible cause. Cache
    /// consumers should treat a change in the configured range as invalidating
    /// stored `bpm` (though `bpm_raw` stays comparable).
    pub bpm_min: Option<Float>,
    /// The octave-folding upper tempo bound (`AnalysisConfig::bpm_max`) in
    /// effect at analysis time; see [`bpm_min`](Self::bpm_min).
    pub bpm_max: Option<Float>,
}

/// Complete analysis result for a single track.
///
/// Core fields are always populated. Extended fields are `Some`
/// only when the selected mode or feature list includes them.
///
/// `Clone` is part of the public API: [`augment_analysis`](crate::analyze::augment_analysis) returns a patched
/// clone of a cached record, and consumers caching analyses may clone freely.
#[derive(Clone, Debug)]
#[cfg_attr(test, derive(PartialEq))]
pub struct TrackAnalysis {
    // -- Basic (always computed) --
    /// How this result was produced (schema version, effective sample rate,
    /// hop length, mode/features) — see [`AnalysisProvenance`].
    pub provenance: AnalysisProvenance,
    pub duration_sec: Float,
    pub bpm: Float,
    /// Selected tempo before optional `bpm_min`/`bpm_max` range alignment.
    pub bpm_raw: Float,
    /// How firmly the tempo estimate is anchored in the audio ([0,1]): combines
    /// the strength of the dominant autocorrelation tempo peak, agreement
    /// between that tempo and the tracked beat rate, and rhythmic onset density.
    /// High (>0.7) on steady percussive music; low (<0.45) on ambient, rubato,
    /// or sparse-onset material where the reported BPM should be treated with
    /// suspicion. A trust signal, not a probability.
    pub bpm_confidence: Float,
    /// Strongest tempo candidates as `(bpm, score)` pairs, sorted by score
    /// descending (up to the top 5). A score is the mean lagged product of the
    /// onset envelope times a constant and the tempo prior: it does not depend
    /// on the length of the track.
    pub bpm_candidates: Vec<(Float, Float)>,
    /// Beat positions as main-pass frame indices; seconds =
    /// `frame * provenance.hop_length / provenance.sample_rate`
    /// (or use [`TrackAnalysis::beats_sec`]). At a constant integer tempo they are
    /// the points of one grid at `bpm`, from the start of the signal to the end of
    /// the sound.
    pub beats: Vec<usize>,
    /// Onset positions as main-pass frame indices (see `beats` for the
    /// frame→seconds convention, or [`TrackAnalysis::onsets_sec`]).
    pub onset_frames: Vec<usize>,
    pub rms_mean: Float,
    pub rms_max: Float,
    // --- measured on the channels ---
    // Loudness, dynamics and the stereo field are measured on the input's own
    // channels at its own sample rate, before the mono mix and the resampling
    // (see `measure_channels` and `crate::native_dynamics`).
    /// Integrated (programme) loudness in LUFS, ITU-R BS.1770-5 / EBU Tech
    /// 3341 with absolute (-70 LUFS) and relative (-10 LU) gating. Channels in
    /// WAV order (L R C LFE Ls Rs, LFE excluded); past six channels the layout
    /// is unknown and the mono mix is measured as one channel. -70 when the
    /// standard gives no value: digital silence or a signal under 400 ms.
    pub loudness_lufs: Float,
    pub dynamic_range_db: Float,

    // --- loudness ---
    // The rest of the loudness measurement, opt-in via `features=["loudness"]`
    // or Full mode. `None` when the group was not requested or the value is
    // undefined (digital silence, signal shorter than the window).
    /// True peak in dBTP (4x oversampled, BS.1770-5 Annex 2), the maximum over
    /// the channels. ~0 dBTP is full scale; > 0 dBTP means inter-sample overs
    /// that can clip on playback. Accurate to the EBU Tech 3341 tolerance
    /// (+0.2 / -0.4 dB): it can read up to 0.4 dB low.
    pub true_peak_db: Option<Float>,
    /// ReplayGain-style track gain in dB to reach the -18 LUFS reference:
    /// `-18 - loudness_lufs`. `None` when the integrated loudness is undefined.
    pub replaygain_db: Option<Float>,
    /// Short-term loudness curve: one LUFS value per 3 s window at a 1 s hop,
    /// the first window at sample 0 (EBU Tech 3341 short-term). A window below
    /// the absolute gate reads -70. Empty for signals under one window.
    pub loudness_curve: Option<Vec<Float>>,
    /// Maximum momentary (400 ms) loudness in LUFS, EBU Tech 3341.
    pub loudness_momentary_max_db: Option<Float>,
    /// Maximum short-term (3 s) loudness in LUFS, EBU Tech 3341.
    pub loudness_short_term_max_db: Option<Float>,
    /// Loudness range (LRA) in LU, EBU Tech 3342. The standardized counterpart
    /// to the approximate `dynamic_range_db` (which is a raw p95-p5 of RMS).
    pub loudness_range_lu: Option<Float>,
    // --- end loudness ---
    /// Sample rate in Hz the channel features were measured at: the file's own
    /// rate, or the rate of the signal passed in.
    pub native_sample_rate: Option<u32>,
    /// Number of channels the channel features were measured on. With
    /// `native_sample_rate` it is set by every analysis, so a missing level
    /// means "undefined", not "never measured".
    pub native_channels: Option<usize>,
    // --- native_dynamics / amplitude_envelope ---
    // Opt-in via `features=[...]` or Full mode. `None` when the feature was
    // not requested or the value is undefined (digital silence).
    /// `native_dynamics`: sample peak in dBFS, max |x| over the channels (not
    /// the mono mix).
    pub sample_peak_dbfs: Option<Float>,
    /// `native_dynamics`: crest factor in dB, track peak over the RMS of all
    /// samples of all channels.
    pub crest_factor_db: Option<Float>,
    /// `native_dynamics`: mean of the per-frame crest factor in dB over frames
    /// whose RMS is above -70 dBFS (frames of `amplitude_envelope`).
    pub crest_factor_frame_mean_db: Option<Float>,
    /// `amplitude_envelope`: peak envelope, max |x| over the channels in each
    /// frame. The grid is in seconds, not samples: frame 2048/22050 s, hop
    /// 512/22050 s, frame `k` centred at `k * amplitude_envelope_hop_sec`.
    pub amplitude_envelope: Option<Vec<Float>>,
    /// `amplitude_envelope`: hop between envelope frames in seconds.
    pub amplitude_envelope_hop_sec: Option<Float>,
    /// `amplitude_envelope`: envelope frame length in seconds.
    pub amplitude_envelope_frame_sec: Option<Float>,
    // --- stereo_field ---
    // Opt-in like the group above, measured on the left and right channels.
    // One channel reads as L = R (shares 0, correlation +1). `None` when not
    // requested, with more than two channels (unknown layout), and where noted
    // below.
    /// `stereo_field`: share of the Side signal in the energy of the whole
    /// signal, `E_S / (E_M + E_S)` with `M = (L + R) / 2`, `S = (L - R) / 2` and
    /// each channel's mean removed, in `[0, 1]`: 0 for identical channels, 0.5
    /// for unrelated ones, 1 for an inverted channel (Tardieu et al. 2011,
    /// eq. 3, in bounded form). `None` when the mean variance of the channels
    /// is below -70 dB.
    pub stereo_side_ratio: Option<Float>,
    /// `stereo_field`: the same share below 150 Hz, after a Butterworth
    /// low-pass of order 4 on both channels (means removed first). `None`
    /// when the filtered channels are below -70 dB or the Nyquist frequency
    /// is at most 150 Hz.
    pub stereo_side_ratio_low: Option<Float>,
    /// `stereo_field`: mean of the Pearson correlation of the left and right
    /// channels over frames of 2048/22050 s without overlap (Ziemer 2023), in
    /// `[-1, 1]`. A frame with the variance of both channels below -70 dB is
    /// left out; a frame with a channel of no variance counts as 0. `None`
    /// when no frame is left.
    pub stereo_correlation_mean: Option<Float>,
    /// `stereo_field`: 5th percentile of the same frame correlations (linear
    /// interpolation, as the `_p10` fields), `None` under the same condition.
    pub stereo_correlation_p05: Option<Float>,
    pub spectral_centroid_mean: Float,
    pub zero_crossing_rate: Float,
    pub onset_density: Float,

    // -- Extended (extended or full) --
    pub spectral_bandwidth_mean: Option<Float>,
    pub spectral_rolloff_mean: Option<Float>,
    /// Mean over the sounding frames only: a frame counts when its RMS is
    /// above zero and within 60 dB of the track's loudest frame. 0.0 when no
    /// frame counts.
    pub spectral_flatness_mean: Option<Float>,
    /// 7 values, over the same sounding frames as `spectral_flatness_mean`.
    pub spectral_contrast_mean: Option<Vec<Float>>,
    pub mfcc_mean: Option<Vec<Float>>,
    pub chroma_mean: Option<Vec<Float>>,

    // --- frame statistics ---
    // Spread, frame-to-frame change and quantiles of the per-frame values behind
    // the `_mean` fields, over the same frames as that `_mean` (all main-pass
    // frames, silence included; for flatness and contrast the sounding frames
    // only). Each is computed with its base feature: `Some` exactly when
    // that feature is (`rms`, `centroid`, `zcr` in every mode; the rest with
    // their playlist/full feature). `_std` is the population standard
    // deviation; `_delta_mean` the mean absolute difference between consecutive
    // frames, in the base unit per hop; quantiles interpolate linearly between
    // order statistics and `_iqr` is p75 - p25. Vectors are per coefficient /
    // pitch class / contrast band, in the order of their `_mean`.
    pub rms_std: Option<Float>,
    pub rms_delta_mean: Option<Float>,
    pub rms_iqr: Option<Float>,
    pub rms_p10: Option<Float>,
    pub rms_p90: Option<Float>,
    /// Standard deviation of the per-frame zero-crossing rate (2048-sample
    /// frames on the main hop). `zero_crossing_rate` itself is whole-signal.
    pub zero_crossing_rate_std: Option<Float>,
    pub spectral_centroid_std: Option<Float>,
    pub spectral_centroid_delta_mean: Option<Float>,
    pub spectral_centroid_iqr: Option<Float>,
    pub spectral_bandwidth_std: Option<Float>,
    pub spectral_bandwidth_delta_mean: Option<Float>,
    pub spectral_rolloff_std: Option<Float>,
    pub spectral_rolloff_p10: Option<Float>,
    pub spectral_rolloff_p90: Option<Float>,
    pub spectral_flatness_std: Option<Float>,
    pub spectral_flatness_iqr: Option<Float>,
    pub spectral_flatness_p10: Option<Float>,
    pub spectral_flatness_p90: Option<Float>,
    /// 7 values, aligned with `spectral_contrast_mean`.
    pub spectral_contrast_std: Option<Vec<Float>>,
    /// 13 values each, aligned with `mfcc_mean`.
    pub mfcc_std: Option<Vec<Float>>,
    pub mfcc_delta_mean: Option<Vec<Float>>,
    /// 12 values each, aligned with `chroma_mean` (per-frame L-inf normalized chroma).
    pub chroma_std: Option<Vec<Float>>,
    pub chroma_delta_mean: Option<Vec<Float>>,
    // --- end frame statistics ---

    // --- spectral shape ---
    // Track means of per-frame spectral-shape descriptors (MIR_FEATURES group
    // 3.1), computed with `spectral_shape` (playlist/full, or
    // `features=["spectral_shape"]`). Each is the mean over only the frames
    // where that descriptor is defined: all-zero frames (and, for the moments,
    // zero-bandwidth frames) are skipped, by a rule of their own; with
    // no defined frame the value is 0.0. Frames are the main pass's
    // (|X_k| magnitudes, f_k = k·sr/n_fft over every bin, DC included).
    /// Dimensionless. Magnitude-weighted third standardized moment about the
    /// spectral centroid c: Σ|X_k|(f_k−c)³ / Σ|X_k| / bw³, with bw the
    /// per-frame spectral bandwidth.
    pub spectral_skewness_mean: Option<Float>,
    /// Dimensionless. Magnitude-weighted excess kurtosis:
    /// Σ|X_k|(f_k−c)⁴ / Σ|X_k| / bw⁴ − 3.
    pub spectral_kurtosis_excess_mean: Option<Float>,
    /// dB per octave. Least-squares slope of the octave-band power level
    /// 10·log10(mean |X_k|²) against log2 of the band centre, over 8 octave
    /// bands centred at 62.5·2^b Hz (b = 0..7, edges centre/√2..centre·√2,
    /// clipped at Nyquist; empty bands skipped, at least 2 needed). Pink
    /// noise reads ≈ −3 dB/oct, white noise ≈ 0; mixed music with bass about
    /// −3 to −7. Every band counts, so near-empty low octaves (a tonal sound
    /// whose fundamental is above ~90 Hz, no bass) read their noise floor and
    /// window leakage and push the slope up, to positive values.
    pub spectral_slope_db_per_octave_mean: Option<Float>,
    /// Dimensionless. Spectral decrease (Peeters, Timbre Toolbox) on the
    /// magnitude spectrum with the DC bin as reference:
    /// Σ_{k≥1} (|X_k| − |X_0|)/k / Σ_{k≥1} |X_k|. The DC bin is ≈0 for
    /// zero-mean music, so in practice this measures 1/k-weighted
    /// low-frequency emphasis. At most 1, usually positive; negative when the
    /// DC bin is strong (a DC offset in the signal, or the lowest bass leaking
    /// into it through the window).
    pub spectral_decrease_mean: Option<Float>,
    // --- end spectral shape ---

    // --- spectral texture ---
    // Per-frame spectral-texture descriptors (MIR_FEATURES group 3.2),
    // computed with `spectral_texture` (playlist/full, or
    // `features=["spectral_texture"]`) on the main pass's magnitudes |X_k|
    // (every bin, DC and Nyquist included). Each averages only the frames
    // where it is defined (silent frames skipped; 0.0 when none is).
    /// Mean of the per-frame spectral flux: the half-wave rectified L2
    /// distance sqrt(Σ max(0, p_t[k] − p_{t−1}[k])²) between consecutive
    /// L1-normalized magnitude spectra p = |X| / Σ|X| (Essentia
    /// Flux(halfRectify, L2) on a sum-normalized spectrum). Range 0..1,
    /// loudness-invariant; defined for frame pairs where neither is silent.
    pub spectral_flux_mean: Option<Float>,
    /// Population standard deviation (ddof 0) over the same flux values.
    pub spectral_flux_std: Option<Float>,
    /// Spectral crest on magnitude: max|X_k| / mean|X_k|, ≥ 1.
    pub spectral_crest_mean: Option<Float>,
    /// Spectral entropy of p = |X| / Σ|X|: −Σ p_k ln p_k / ln(n_bins), 0..1
    /// (MIRtoolbox mirentropy normalization).
    pub spectral_entropy_mean: Option<Float>,
    /// Jensen irregularity Σ(a_{i+1} − a_i)² / Σa_i² over the fused pass's
    /// spectral peaks (local maxima in 40–5000 Hz, parabolic interpolation,
    /// top 50 by magnitude) sorted by frequency; depends on that peak
    /// picking. Defined for frames with ≥ 2 peaks.
    pub spectral_irregularity_mean: Option<Float>,
    // --- end spectral texture ---

    // --- mel bands ---
    // Track summary of the main pass's log-mel spectrogram (MIR_FEATURES group
    // 4.1), computed with `mel_bands` (playlist/full, or
    // `features=["mel_bands"]`). It is the matrix the MFCCs and the onset
    // envelopes are taken from: 128 Slaney mel bands over 0..sr/2
    // (area-normalized triangles on |X_k|²), 10·log10 with a 1e-10 power
    // floor, then floored at the track's loudest cell − 80 dB. Statistics run
    // over every main-pass frame, silence included.
    /// dB, 128 values, low band first (centres `mel_frequencies(130, 0,
    /// sr/2)[1..129]`). Per-band mean of the dB values, not the dB of the mean
    /// power. `mfcc_mean` is the first 13 coefficients of this vector's
    /// orthonormal DCT-II.
    pub mel_bands_mean: Option<Vec<Float>>,
    /// dB, 128 values. Per-band population standard deviation (ddof 0) over
    /// the same frames. A gain change shifts every mean and the floor by the
    /// same dB and leaves this unchanged (while the floor is above −100 dB).
    pub mel_bands_std: Option<Vec<Float>>,
    /// dB. The lowest value a cell can take: the loudest cell − 80 dB, or
    /// −100 dB (the 1e-10 power floor) when that is higher, as on silence. A
    /// band whose mean is within about 1 dB of it holds nothing above the
    /// floor; exact equality is rare, edge frames lift the mean slightly.
    pub mel_bands_floor_db: Option<Float>,
    // --- end mel bands ---

    // --- tuning ---
    // Tuning deviation of the recording from A4 = 440 Hz, computed with
    // `tuning` (playlist/full, or `features=["tuning"]`) on the main pass's
    // magnitudes |X_k| (Dressler & Streich, ISMIR 2007). In each frame the 10
    // strongest spectral peaks (strict local maxima with bin centre in
    // 150–5000 Hz and more than −80 dB of the frame's strongest bin,
    // frequency refined by a parabola on ln|X|) vote with their
    // deviation from the nearest equal-tempered semitone; the votes of all
    // frames are averaged on the circle, weighted by sqrt|X|. Both fields are
    // `None` when the feature was not requested.
    /// Cents, in `[-50, 50)`, positive = sharp of A4 = 440 Hz. Circular mean,
    /// weighted by sqrt magnitude, of the deviation from the nearest
    /// equal-tempered semitone of the 10 strongest spectral peaks per frame in
    /// 150–5000 Hz, over all frames (Dressler & Streich, ISMIR 2007). `None`
    /// with a present `tuning_confidence` means the measure abstained:
    /// measured, could not tell — noise, silence or unpitched material. It
    /// abstains when the confidence is below 0.08, or below 1.5/√n when only
    /// n < 352 frames (about 8 s) carry a peak, where noise alone would clear
    /// 0.08. The value wraps: a track near ±50 lies between two
    /// semitones and can read as either sign. Chroma, HPCP, key and chords
    /// still assume 440 Hz and are not corrected by it.
    pub tuning_offset_cents: Option<Float>,
    /// Dimensionless, `[0, 1]`. Mean resultant length of the same votes:
    /// 0 = no agreement, 1 = every peak on the same grid; about 0.01–0.03 on
    /// noise of 5 s or more (noise reads about 0.4/√frames, so more on
    /// shorter signals), 0.05–0.6 on mixed music, 0.99 on clean tones.
    /// Reported whenever the feature ran, also when the offset abstained.
    pub tuning_confidence: Option<Float>,
    // --- end tuning ---

    // --- hpss ---
    // Opt-in (Full mode or features=["hpss"]); `None` otherwise. Median
    // filter harmonic/percussive separation of the main pass's magnitudes |X|
    // over all bins and frames, as `librosa.decompose.hpss(S, kernel_size=
    // hpss_kernel(sr, n_fft, hop), power=2.0, margin=1.0)`:
    // the harmonic estimate of a cell is the median of |X| over that many
    // frames within its bin, the percussive estimate the median over that
    // many bins within its frame, both windows mirrored at the edges
    // (`scipy.ndimage` `reflect`). The kernel is 0.72 s by 334 Hz: librosa's
    // default 31 frames by 31 bins at 22050 Hz, scaled with the sample rate.
    /// Dimensionless, `[0, 1]`: Σp² / (Σh² + Σp²) over every cell, the share
    /// of the spectrogram's energy in the percussive component, where
    /// h = |X|·H²/(H² + P²) and p = |X|·P²/(H² + P²) for the harmonic and
    /// percussive estimates H and P (a cell with H = P = 0 is split evenly).
    /// About 0 on sustained tones, 1 on isolated clicks. `0.0` on digital
    /// silence: there is no abstention.
    pub hpss_percussive_ratio: Option<Float>,
    // --- end hpss ---

    // --- repet_foreground ---
    // Opt-in (Full mode or features=["repet_foreground"]); `None` otherwise.
    // REPET-SIM (Rafii & Pardo 2012/2013) with Wiener soft masking (power = 2,
    // margin = 1; Fitzgerald 2012) on the main-pass STFT magnitudes above 200 Hz,
    // pooled into ~0.232 s columns with ±2.0 s self-exclusion and k = 10 nearest
    // cosine neighbors aggregated by median.
    /// Dimensionless, `[0, 1]`: share of non-repeating foreground spectral energy
    /// above 200 Hz. Near `0.0` on exact repeated loops, digital silence, constant
    /// DC, and stationary broadband noise; rises with vocals, solos, and non-repeating
    /// leads. `None` when the audio is too short to form the neighborhood pool (~6.5 s).
    pub repet_foreground_ratio: Option<Float>,
    // --- end repet_foreground ---

    // -- Rhythm (extended or full) --
    /// Local BPM per inter-beat interval (median-smoothed): value `i` covers
    /// the span between `beats[i]` and `beats[i+1]`
    /// (length = `beats.len() - 1`). The intervals are measured between the
    /// beats' sub-frame positions, not between the whole frames in `beats`,
    /// so the curve is not `60 / (beats[i+1] - beats[i])`.
    pub tempo_curve: Option<Vec<Float>>,
    /// Coefficient of variation (std / mean) of `tempo_curve`. About 0
    /// when the beats lie on one grid (a constant integer tempo).
    pub tempo_variability: Option<Float>,
    /// "4/4", "3/4" or "N/A": whether the beats group in twos or in threes
    /// (`feature::rhythm::meter_from_beats`). "4/4" stands for every duple and
    /// quadruple metre (2/4 included), "3/4" for every triple one (6/8
    /// included); metres of five or seven beats get one of the two.
    /// "N/A" when the grouping is no clearer than noise would make it, or
    /// when it cannot be measured: fewer than 18 beats are usable (at least
    /// 20 tracked beats).
    pub time_signature: Option<String>,
    /// How far the duple and the triple readings are apart: |mean M| capped
    /// at 1, where M is the beat-lag autocorrelation of the beat descriptors
    /// at lags 2, 4, 8 minus that at lags 3, 6. Near 0 = undecided; a high
    /// value is not a proof (a bare metronome can read 0.3). `None` when
    /// there were too few beats to measure it.
    pub time_signature_confidence: Option<Float>,

    // -- Tonal (extended or full) --
    /// One chord label per beat-aligned window (`tonal::chord_boundaries`);
    /// "N" = no chord. For explicit time spans use `chord_events`.
    pub chord_sequence: Option<Vec<String>>,
    /// Time-spanned chord events (merged runs of `chord_sequence`); `Some`
    /// exactly when `chord_sequence` is. See [`ChordEvent`].
    pub chord_events: Option<Vec<ChordEvent>>,
    pub chord_change_rate: Option<Float>,
    pub predominant_chord: Option<String>,
    /// How rough the strongest tones sound together, 0 to 1: the roughness of
    /// Hutchinson & Knopoff (1978) between the spectral peaks of 40-5000 Hz,
    /// averaged over the sounding frames (see `spectral_flatness_mean`). It does
    /// not depend on the level; its scale depends on the frame length. 0 on silence.
    pub dissonance: Option<Float>,

    // -- Key (extended or full) --
    pub key: Option<String>,
    /// Correlation of `chroma_mean` with the profile of `key`, clamped to `[0, 1]`; equals the
    /// score of the first of `key_candidates`. Low: no key fits well. High proves neither the
    /// key nor that the track is tonal.
    pub key_confidence: Option<Float>,
    /// Camelot wheel code for the detected key (e.g. "8A" for A minor), for DJ harmonic mixing.
    pub key_camelot: Option<String>,

    // -- Similarity embedding --
    /// Hand-crafted similarity vector ([`crate::similarity::EMBEDDING_DIM`]
    /// values in `[0, 1]`, not a learned embedding); see [`crate::similarity`].
    /// Opt-in via `features=["embedding"]` or Full mode.
    pub embedding: Option<Vec<Float>>,

    // -- Psychoacoustic measures: opt-in via `features=["psychoacoustics"]` or Full mode; both
    //    populate together --
    /// Sharpness in acum (DIN 45692, stationary method) of the mono mix, played at 73 dB
    /// SPL whatever its own loudness. 1 acum is a narrow noise at 1 kHz; higher is sharper, with no
    /// upper limit. 0 for silence and for less than 400 ms.
    pub sharpness: Option<Float>,
    /// Roughness in asper (ECMA-418-2:2025, clause 7) of the mono mix at the same level.
    /// 1 asper is a 1 kHz tone at 60 dB modulated at 70 Hz; no upper limit. 0 for silence
    /// and for less than 400 ms.
    pub roughness: Option<Float>,

    // --- beat grid ---
    // Opt-in (Full mode or features=["beatgrid"]); `None` in the compact
    // and playlist modes.
    /// The times of `beats` in seconds, one each, before rounding to frames.
    pub beat_times_sec: Option<Vec<f64>>,
    /// Time (seconds) of the first beat — the grid anchor.
    pub grid_offset_sec: Option<Float>,
    /// Frame indices of bar-starting beats (subset of `beats`).
    pub downbeats: Option<Vec<usize>>,
    /// Frame indices of the downbeats that start a 4-bar block (subset of
    /// `downbeats`); `None` when the track has too few beats to tell.
    pub four_bar_starts: Option<Vec<usize>>,
    /// How rigidly beats fit a constant-tempo grid, in `[0, 1]`:
    /// `1 - MAD / median` of the intervals between the beats' sub-frame
    /// positions. A sequenced track reads about 0.99, not exactly 1.
    pub grid_stability: Option<Float>,

    // --- rhythm levels ---
    // Playlist, Full or features=["rhythm_levels"]; all three `None`
    // otherwise. The onset envelope the tempo is estimated from is cut into
    // frames of 8 s every 0.5 s (Peeters 2011); each frame has its mean
    // removed and is autocorrelated (biased, rectangular window), the result
    // divided by its value at lag 0, read at a fractional lag by linear
    // interpolation and set to zero where negative. With T the beat period of
    // `bpm`, the ratios divide the mean over frames at T/2 and at 2T/3 by the
    // mean at T. Both ratios are `None` with a present confidence when the
    // measure abstained: no tempo, less than 8 s, no variation in any frame,
    // or no repetition at the beat period at all.
    /// Dimensionless, `>= 0`: strength of the eighth-note level (lag T/2)
    /// relative to the beat. 0 = nothing repeats at half a beat.
    pub rhythm_level_double_ratio: Option<Float>,
    /// Dimensionless, `>= 0`: strength of the one-and-a-half level (lag 2T/3:
    /// triplets, shuffle, three against two) relative to the beat.
    pub rhythm_level_one_and_half_ratio: Option<Float>,
    /// Dimensionless, `[0, 1]`: mean normalized autocorrelation of the onset
    /// envelope at the beat period. Reported whenever the feature ran, `0.0`
    /// when nothing could be measured.
    pub rhythm_level_confidence: Option<Float>,
    // --- structure ---
    /// The large sections of a club track, in order and without gaps, from 0 to the
    /// duration; two neighbours never share a name. One section without a name when the
    /// track is silent, constant or shorter than 16 bars. See [`SegmentEvent`].
    pub segments: Option<Vec<SegmentEvent>>,
    /// The end of the `intro` segment in seconds from the start of the file; 0 without one.
    pub intro_end_sec: Option<Float>,
    /// The start of the `outro` segment in seconds; the duration without one.
    pub outro_start_sec: Option<Float>,

    // --- bar levels ---
    // Opt-in (Full mode or features=["bar_levels"]); all four `None` otherwise and on a
    // track without downbeats. One value per entry of the `downbeats` that `beatgrid`
    // reports for the same audio and settings, in the same order: the mean power of the
    // mono mix from that downbeat to the next, in dB relative to a mean square of 1 (a
    // full-scale sine reads -3.01), without normalisation to the track. The last bar has
    // the usual bar length or ends with the audio. The floor is -100 dB; a silent bar
    // beside a loud one can read above it, because frames reach over the bar line.
    /// dB, one value per downbeat: the level from 20 Hz to 180 Hz.
    pub bar_low_db: Option<Vec<Float>>,
    /// dB, one value per downbeat: the level from 180 Hz to 3000 Hz.
    pub bar_mid_db: Option<Vec<Float>>,
    /// dB, one value per downbeat: the level from 3000 Hz to half the analysis rate.
    pub bar_high_db: Option<Vec<Float>>,
    /// dB, one value per downbeat: the level over all frequencies of the percussive part
    /// that `hpss` separates. A level, not a share, and not a drum or kick level: part of
    /// a kick's low end counts as harmonic, and other short sounds count as percussive.
    pub bar_percussive_db: Option<Vec<Float>>,

    // --- silence ---
    /// Leading silence duration in seconds — audio below the silence threshold
    /// (-60 dBFS relative to full scale) at the very start. Opt-in via
    /// `features=["silence"]` or Full mode; `None` otherwise.
    pub leading_silence_sec: Option<Float>,
    /// Trailing silence duration in seconds — audio below the silence threshold
    /// at the very end. Opt-in via `features=["silence"]` or Full mode; `None` otherwise.
    pub trailing_silence_sec: Option<Float>,

    // --- key candidates ---
    /// Top-3 ranked key candidates as `(key string, Camelot code, score)`.
    /// Opt-in via `features=["key_candidates"]` or Full mode. The first entry
    /// equals `key`.
    pub key_candidates: Option<Vec<(String, String, Float)>>,

    // --- fingerprint ---
    /// Acoustic fingerprint (raw sub-fingerprint sequence, ~8 `u32`/sec) for
    /// duplicate detection. Opt-in: `Some` when the `"fingerprint"` feature is
    /// requested or in Full mode; `None` otherwise, and for audio too short to
    /// yield a fingerprint. See
    /// [`crate::fingerprint`]. Compare two with [`crate::fingerprint::match_score`].
    pub fingerprint: Option<Vec<u32>>,
    // --- similarity ---
    /// Version of the `embedding` layout + normalization (see
    /// `crate::similarity::SIMILARITY_VERSION`). `Some` iff `embedding` is `Some`.
    /// Present when the `"embedding"` feature is requested or in Full mode.
    pub embedding_version: Option<u32>,
    // --- tags ---
    /// Container/stream metadata tags (title, artist, album, genre, year,
    /// track number) read from the file. `Some` only when the `"tags"` feature
    /// is requested, or Full mode is used, via `analyze_file`/`analyze_batch`;
    /// always `None` for `analyze_signal` (no container) and when not
    /// requested. WAV inputs yield `None`: the WAV path reads no tags. See
    /// [`TrackTags`].
    pub tags: Option<TrackTags>,
}

impl TrackAnalysis {
    /// Convert a main-pass frame index (as in `beats`, `onset_frames`,
    /// `downbeats`) to seconds using the carried provenance:
    /// `frame * hop_length / sample_rate`.
    pub fn frame_to_sec(&self, frame: usize) -> Float {
        frame as Float * self.provenance.hop_length as Float / self.provenance.sample_rate as Float
    }

    /// Beat times in seconds (see [`Self::frame_to_sec`]).
    pub fn beats_sec(&self) -> Vec<Float> {
        self.beats.iter().map(|&f| self.frame_to_sec(f)).collect()
    }

    /// Onset times in seconds (see [`Self::frame_to_sec`]).
    pub fn onsets_sec(&self) -> Vec<Float> {
        self.onset_frames
            .iter()
            .map(|&f| self.frame_to_sec(f))
            .collect()
    }

    /// Downbeat times in seconds; `None` unless `features=["beatgrid"]`.
    pub fn downbeats_sec(&self) -> Option<Vec<Float>> {
        self.downbeats
            .as_ref()
            .map(|d| d.iter().map(|&f| self.frame_to_sec(f)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::pipeline::HOP_LENGTH;
    use crate::analyze::test_support::*;
    use crate::analyze::*;

    #[test]
    fn test_analysis_schema_version_pinned() {
        // Bump deliberately (with a changelog note), never accidentally.
        assert_eq!(ANALYSIS_SCHEMA_VERSION, 8);
    }

    #[test]
    fn test_provenance_populated() {
        let y = sine(440.0, 22050, 2.0);
        let result = analyze_signal(y.view(), 22050, &compact()).unwrap();
        let p = &result.provenance;
        assert_eq!(p.schema_version, ANALYSIS_SCHEMA_VERSION);
        assert_eq!(p.sample_rate, 22050);
        assert_eq!(p.hop_length, HOP_LENGTH);
        assert_eq!(p.mode, AnalysisMode::Compact);
        assert!(p.requested_features.is_none());
        // Frame→seconds via provenance must agree with the beatgrid convention.
        if let Some(&f) = result.beats.first() {
            let via_prov = f as Float * p.hop_length as Float / p.sample_rate as Float;
            let via_grid = crate::beatgrid::grid_offset(&result.beats, 22050, HOP_LENGTH);
            assert!((via_prov - via_grid).abs() < 1e-9);
        }
    }

    #[test]
    fn test_provenance_records_feature_override() {
        let y = sine(440.0, 22050, 2.0);
        let config = AnalysisConfig {
            mode: AnalysisMode::Playlist,
            features: Some(
                ["key", "onset_density", "chroma"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
            ),
            ..Default::default()
        };
        let result = analyze_signal(y.view(), 22050, &config).unwrap();
        let p = &result.provenance;
        assert_eq!(p.mode, AnalysisMode::Playlist);
        // Sorted, so the recorded list is deterministic across runs.
        assert_eq!(
            p.requested_features.as_deref(),
            Some(
                &[
                    "chroma".to_string(),
                    "key".to_string(),
                    "onset_density".to_string()
                ][..]
            )
        );
    }

    #[test]
    fn test_frame_to_sec_helpers_match_beatgrid() {
        let y = sine(440.0, 22050, 2.0);
        let result = analyze_signal(y.view(), 22050, &compact()).unwrap();
        let beats_sec = result.beats_sec();
        assert_eq!(beats_sec.len(), result.beats.len());
        if !result.beats.is_empty() {
            let via_grid = crate::beatgrid::grid_offset(&result.beats, 22050, HOP_LENGTH);
            assert!((beats_sec[0] - via_grid).abs() < 1e-9);
        }
        for (sec, &frame) in result.onsets_sec().iter().zip(&result.onset_frames) {
            assert!((sec - result.frame_to_sec(frame)).abs() < 1e-9);
            assert!(*sec >= 0.0 && *sec <= result.duration_sec + 0.1);
        }
        assert!(result.downbeats_sec().is_none(), "beatgrid not requested");
    }

    #[test]
    fn test_provenance_records_configured_bpm_range() {
        let y = sine(440.0, 22050, 2.0);

        // Default config: no range configured, provenance says so.
        let unbounded = analyze_signal(y.view(), 22050, &compact()).unwrap();
        assert_eq!(unbounded.provenance.bpm_min, None);
        assert_eq!(unbounded.provenance.bpm_max, None);

        // Configured range round-trips through a real analysis run, so a
        // persisted record can no longer silently diverge on folding bounds.
        let config = AnalysisConfig {
            bpm_min: Some(79.0),
            bpm_max: Some(192.0),
            ..Default::default()
        };
        let bounded = analyze_signal(y.view(), 22050, &config).unwrap();
        assert_eq!(bounded.provenance.bpm_min, Some(79.0));
        assert_eq!(bounded.provenance.bpm_max, Some(192.0));
        // And the recorded range is honored by the folded tempo itself.
        assert!(
            bounded.bpm >= 79.0 && bounded.bpm <= 192.0,
            "bpm {} outside recorded fold range",
            bounded.bpm
        );
    }
}
