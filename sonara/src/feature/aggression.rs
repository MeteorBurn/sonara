//! The aggression components and the canonical-rate DSP that measures them.
//!
//! Two routes fill the same five per-frame series ([`AggressionFrames`]) and hand them to
//! the same track-level function. At an analysis rate of 22 050 Hz the fused frame pass
//! (`analyze/frame_pass.rs`) fills them; at any other rate `aggression_canonical_lane`
//! below runs its own frame loop on the signal resampled to 22 050 Hz (the routing is in
//! `analyze/input.rs`), computing only what the components read.
//!
//! Where the pieces are. Per frame, shared by both routes: `aggression_frame_crest_db`
//! here; the peaks in `tonal::fused_spectral_peaks` and the dissonance over them in
//! `tonal::fused_frame_dissonance`. Per frame, written twice: the high-band energy ratio,
//! the high-band flatness and the peak ratio — the fused pass measures them inside
//! `frame_bandwidth_rolloff_flatness` (`feature/frame_basics.rs`: they share its loop over
//! the bins with the flatness), the lane in its own loop over the bins; the two must stay
//! the same arithmetic. Per track, shared: `aggression_from_frames` here, then
//! `AggressionEvidence::components`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use ndarray::{s, Array1, Array2, ArrayView1};
use rayon::prelude::*;

use crate::analyze::pipeline::{HOP_LENGTH, N_BINS, N_FFT, N_MELS, PARALLEL_THRESHOLD};
use crate::core::{convert, fft, spectrum};
use crate::dsp::windows;
use crate::error::{Result, SonaraError};
use crate::filters;
use crate::perceptual;
use crate::types::{Float, WindowSpec};
use crate::util::utils;

/// Sample rate at which the aggression components are measured.
pub(crate) const AGGRESSION_SAMPLE_RATE: u32 = 22_050;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AggressionAnalysis {
    pub forcefulness: Float,
    pub harshness: Float,
    pub tension: Float,
    pub rhythm: Float,
}

/// Fused measurements assembled by [`aggression_from_frames`] without a second
/// decode, FFT, onset, or embedding pass.
struct AggressionEvidence {
    pub crest_p50: Float,
    pub dissonance_p90: Float,
    pub onset_density_embedding: Float,
    pub danceability: Float,
    pub grid_regularity: Float,
    pub high_energy_p50: Float,
    pub high_flatness_p50: Float,
    pub onset_density: Float,
    pub onset_strength_p50: Float,
    pub spectral_peak_ratio: Float,
}

impl AggressionEvidence {
    fn components(&self) -> (Float, Float, Float, Float) {
        let crest = unit(self.crest_p50, 20.0);
        let onset_density = unit(self.onset_density, 15.0);
        let onset_strength = unit(self.onset_strength_p50, 2.0);
        let force = ((1.0 - crest) + onset_density + onset_strength) / 3.0;
        let high_energy = unit(self.high_energy_p50, 0.35);
        let high_flatness = unit(self.high_flatness_p50, 1.0);
        let peak_ratio = unit(self.spectral_peak_ratio, 1.0);
        let harshness = (high_energy + high_flatness + (1.0 - peak_ratio)) / 3.0;
        let tension = unit(self.dissonance_p90, 0.15);
        let rhythm = (unit(self.onset_density_embedding, 12.0)
            + self.danceability.clamp(0.0, 1.0)
            + self.grid_regularity.clamp(0.0, 1.0))
            / 3.0;
        (force, harshness, tension, rhythm)
    }
}

#[inline]
fn unit(value: Float, high: Float) -> Float {
    (value / high).clamp(0.0, 1.0)
}

fn components_from_evidence(
    evidence: &AggressionEvidence,
) -> Result<AggressionAnalysis> {
    let (forcefulness, harshness, tension, rhythm) = evidence.components();
    if [forcefulness, harshness, tension, rhythm]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(SonaraError::Numerical(
            "aggression evidence contains non-finite values".into(),
        ));
    }
    Ok(AggressionAnalysis {
        forcefulness,
        harshness,
        tension,
        rhythm,
    })
}

struct AggressionCache {
    sparse_mel: Vec<(usize, Vec<Float>)>,
    freqs: Array1<Float>,
    win_padded: Array1<Float>,
}

static AGGRESSION_CACHE: OnceLock<AggressionCache> = OnceLock::new();
static ACTIVE_ANALYSES: AtomicUsize = AtomicUsize::new(0);

struct ActiveAnalysis;

impl ActiveAnalysis {
    fn enter() -> (Self, bool) {
        let was_idle = ACTIVE_ANALYSES.fetch_add(1, Ordering::AcqRel) == 0;
        (Self, was_idle)
    }
}

impl Drop for ActiveAnalysis {
    fn drop(&mut self) {
        ACTIVE_ANALYSES.fetch_sub(1, Ordering::AcqRel);
    }
}

struct AggressionScratch {
    fft_input: Vec<Float>,
    fft_output: Vec<num_complex::Complex<Float>>,
    power: Vec<Float>,
    magnitude: Vec<Float>,
}

impl AggressionScratch {
    fn new() -> Self {
        Self {
            fft_input: vec![0.0; N_FFT],
            fft_output: vec![num_complex::Complex::new(0.0, 0.0); N_BINS],
            power: vec![0.0; N_BINS],
            magnitude: vec![0.0; N_BINS],
        }
    }
}

thread_local! {
    static AGGRESSION_SCRATCH: RefCell<AggressionScratch> = RefCell::new(AggressionScratch::new());
}

struct AggressionFrame {
    mel: [Float; N_MELS],
    dissonance: Float,
    crest_db: Float,
    high_energy_ratio: Float,
    high_flatness: Float,
    peak_ratio: Float,
}

/// The five per-frame series the aggression components are assembled from, one value per
/// frame each.
pub(crate) struct AggressionFrames {
    pub(crate) crest_db: Vec<Float>,
    pub(crate) dissonance: Vec<Float>,
    pub(crate) high_energy_ratio: Vec<Float>,
    pub(crate) high_flatness: Vec<Float>,
    pub(crate) peak_ratio: Vec<Float>,
}

impl AggressionFrames {
    pub(crate) fn zeros(n_frames: usize) -> Self {
        Self {
            crest_db: vec![0.0; n_frames],
            dissonance: vec![0.0; n_frames],
            high_energy_ratio: vec![0.0; n_frames],
            high_flatness: vec![0.0; n_frames],
            peak_ratio: vec![0.0; n_frames],
        }
    }
}

/// The beats, tempo, onset density and danceability the rhythm component reads.
pub(crate) struct AggressionRhythm<'a> {
    /// The caller's beats, read when `range_free_beats` is `None`.
    pub(crate) beats: &'a [usize],
    /// Beats tracked without a BPM range, when the caller's were tracked with one.
    pub(crate) range_free_beats: Option<&'a [usize]>,
    /// Tempo before the BPM-range fold; read only with `range_free_beats`.
    pub(crate) bpm_raw: Float,
    pub(crate) onset_density: Float,
    /// The caller's danceability, read when `range_free_beats` is `None`.
    pub(crate) danceability: Option<Float>,
}

fn cache() -> &'static AggressionCache {
    AGGRESSION_CACHE.get_or_init(|| {
        let sample_rate = AGGRESSION_SAMPLE_RATE as Float;
        let mel = filters::mel(
            sample_rate,
            N_FFT,
            N_MELS,
            0.0,
            sample_rate / 2.0,
            false,
            "slaney",
        );
        let sparse_mel = filters::sparse_rows(mel.view());
        let freqs = convert::fft_frequencies(sample_rate, N_FFT);
        let window = windows::get_window(&WindowSpec::Named("hann".into()), N_FFT, true)
            .expect("hann window");
        let win_padded = utils::pad_center(window.view(), N_FFT).expect("pad_center");

        AggressionCache {
            sparse_mel,
            freqs,
            win_padded,
        }
    })
}

/// The aggression components of a mono signal at [`AGGRESSION_SAMPLE_RATE`]: the route for
/// analyses at any other rate. Its frame loop computes only the mel spectrum and the five
/// series of [`AggressionFrames`]; the beats and onsets are tracked without a BPM range.
pub(crate) fn aggression_canonical_lane(y: ArrayView1<'_, Float>) -> Result<AggressionAnalysis> {
    let (_active, may_parallelize) = ActiveAnalysis::enter();
    let cache = cache();
    let sample_rate = AGGRESSION_SAMPLE_RATE;
    let sample_rate_float = sample_rate as Float;
    let duration_sec = y.len() as Float / sample_rate_float;

    let pad = N_FFT / 2;
    let mut padded = Array1::<Float>::zeros(y.len() + 2 * pad);
    padded.slice_mut(s![pad..pad + y.len()]).assign(&y);
    if padded.len() < N_FFT {
        return Err(SonaraError::InsufficientData {
            needed: N_FFT,
            got: padded.len(),
        });
    }
    let samples = padded.as_slice().unwrap();
    let window = cache.win_padded.as_slice().unwrap();
    let frequencies = cache.freqs.as_slice().unwrap();
    let frame_count = 1 + (padded.len() - N_FFT) / HOP_LENGTH;

    let compute_frame = |frame_index: usize, scratch: &mut AggressionScratch| {
        let start = frame_index * HOP_LENGTH;
        for index in 0..N_FFT {
            scratch.fft_input[index] = samples[start + index] * window[index];
        }
        fft::rfft(&mut scratch.fft_input, &mut scratch.fft_output).expect("FFT failed");

        for index in 0..N_BINS {
            let bin_power = scratch.fft_output[index].norm_sqr();
            let bin_magnitude = bin_power.sqrt();
            scratch.power[index] = bin_power;
            scratch.magnitude[index] = bin_magnitude;
        }

        let mut sum_squared = 0.0;
        for index in 0..N_FFT {
            sum_squared += samples[start + index] * samples[start + index];
        }
        let rms = (sum_squared / N_FFT as Float).sqrt();
        let crest_db = aggression_frame_crest_db(samples, start, N_FFT, rms);

        const EPSILON: Float = 1.0e-12;
        let minimum_power: Float = 1.0e-10;
        let mut total = 0.0;
        let mut high_total = 0.0;
        let mut high_log_sum = 0.0;
        let mut high_arithmetic_sum = 0.0;
        let mut high_count = 0_usize;
        let mut strongest = [0.0; 8];
        for index in 0..N_BINS {
            let value = scratch.power[index].max(minimum_power);
            let log_value = value.ln();
            let bin_power = scratch.power[index];
            total += bin_power;
            if frequencies[index] >= 4_000.0 {
                high_total += bin_power;
                high_log_sum += log_value;
                high_arithmetic_sum += value;
                high_count += 1;
            }
            if bin_power > strongest[0] {
                strongest[0] = bin_power;
                strongest.sort_by(Float::total_cmp);
            }
        }
        let high_mean = high_arithmetic_sum / high_count.max(1) as Float;
        let high_energy_ratio = high_total / (total + EPSILON);
        let high_flatness = if high_mean > 0.0 {
            (high_log_sum / high_count.max(1) as Float).exp() / high_mean
        } else {
            0.0
        };
        let peak_ratio = strongest.iter().sum::<Float>() / (total + EPSILON);

        let mel = std::array::from_fn(|mel_index| {
            let (start_bin, weights) = &cache.sparse_mel[mel_index];
            let mut sum = 0.0;
            for (offset, &weight) in weights.iter().enumerate() {
                sum += weight * scratch.power[start_bin + offset];
            }
            sum
        });

        let (peaks_freq, peaks_mag, n_peaks) =
            crate::tonal::fused_spectral_peaks(&scratch.magnitude, frequencies, N_BINS);
        let dissonance = crate::tonal::fused_frame_dissonance(n_peaks, &peaks_freq, &peaks_mag);

        AggressionFrame {
            mel,
            dissonance,
            crest_db,
            high_energy_ratio,
            high_flatness,
            peak_ratio,
        }
    };

    let frames = if may_parallelize && frame_count >= PARALLEL_THRESHOLD {
        (0..frame_count)
            .into_par_iter()
            .map(|frame_index| {
                AGGRESSION_SCRATCH
                    .with(|scratch| compute_frame(frame_index, &mut scratch.borrow_mut()))
            })
            .collect::<Vec<_>>()
    } else {
        (0..frame_count)
            .map(|frame_index| {
                AGGRESSION_SCRATCH
                    .with(|scratch| compute_frame(frame_index, &mut scratch.borrow_mut()))
            })
            .collect::<Vec<_>>()
    };

    let mut mel_spectrogram = Array2::<Float>::zeros((N_MELS, frame_count));
    let mut series = AggressionFrames::zeros(frame_count);
    for (frame_index, frame) in frames.into_iter().enumerate() {
        series.dissonance[frame_index] = frame.dissonance;
        series.crest_db[frame_index] = frame.crest_db;
        series.high_energy_ratio[frame_index] = frame.high_energy_ratio;
        series.high_flatness[frame_index] = frame.high_flatness;
        series.peak_ratio[frame_index] = frame.peak_ratio;
        for (mel_index, value) in frame.mel.into_iter().enumerate() {
            mel_spectrogram[(mel_index, frame_index)] = value;
        }
    }

    let spectrogram_db = spectrum::power_to_db(mel_spectrogram.view(), 1.0, 1.0e-10, Some(80.0));
    // The main pass's envelopes: tempo on the broadband flux, beats on the mel
    // bins below 3.2 kHz.
    let rhythm = crate::onset::rhythm_envelopes_from_log_mel(
        spectrogram_db.view(),
        mel_spectrogram.mapv(Float::ln_1p).view(),
        sample_rate,
        N_FFT,
        HOP_LENGTH,
    );
    let (padded_onset, padded_beat_onset) = (rhythm.onset, rhythm.beat);

    let (tempo, beats, _, _) = crate::beat::beat_track_with_range_free_beats(
        None,
        Some(padded_onset.view()),
        sample_rate,
        HOP_LENGTH,
        120.0,
        100.0,
        true,
        None,
        None,
        Some(padded_beat_onset.view()),
        Some(rhythm.low.view()),
        false,
    )?;
    let bpm = tempo.tempo;
    let onset_frames = crate::onset::onset_detect(
        None,
        Some(padded_onset.view()),
        sample_rate,
        HOP_LENGTH,
        false,
        0.07,
        0,
    )?;

    let onset_density = onset_frames.len() as Float / duration_sec;
    let danceability = perceptual::danceability_heuristic(bpm, &beats, onset_density);

    aggression_from_frames(
        &series,
        &padded_onset,
        duration_sec,
        &AggressionRhythm {
            beats: &beats,
            range_free_beats: None,
            bpm_raw: tempo.tempo_raw,
            onset_density,
            danceability: Some(danceability),
        },
    )
}

fn aggression_quantile(values: &[Float], fraction: Float) -> Float {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(Float::total_cmp);
    let position = fraction.clamp(0.0, 1.0) * (sorted.len() - 1) as Float;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(sorted.len() - 1);
    let weight = position - lower as Float;
    sorted[lower] * (1.0 - weight) + sorted[upper] * weight
}

fn aggression_sorted(values: &[Float]) -> Vec<Float> {
    let mut sorted = values.to_vec();
    sorted.sort_by(Float::total_cmp);
    sorted
}

fn aggression_quantile_sorted(sorted: &[Float], fraction: Float) -> Float {
    if sorted.is_empty() {
        return 0.0;
    }
    let position = fraction.clamp(0.0, 1.0) * (sorted.len() - 1) as Float;
    let lower = position.floor() as usize;
    let upper = (lower + 1).min(sorted.len() - 1);
    let weight = position - lower as Float;
    sorted[lower] * (1.0 - weight) + sorted[upper] * weight
}

fn aggression_evenly_sample(values: &[Float], limit: usize) -> Vec<Float> {
    if values.len() <= limit {
        return values.to_vec();
    }
    let last = values.len() - 1;
    (0..limit)
        .map(|index| {
            let position = index * last;
            values[(position + (limit - 1) / 2) / (limit - 1)]
        })
        .collect()
}

fn aggression_grid_regularity(beats: &[usize]) -> Float {
    if beats.len() < 3 {
        return 0.0;
    }
    let intervals = beats
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) as Float)
        .collect::<Vec<_>>();
    let mean = intervals.iter().sum::<Float>() / intervals.len() as Float;
    if mean <= 0.0 {
        return 0.0;
    }
    let variance = intervals
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<Float>()
        / intervals.len() as Float;
    (1.0 - variance.sqrt() / mean).clamp(0.0, 1.0)
}

/// The aggression components from the per-frame series, the onset envelope `oenv_padded`
/// and the rhythm inputs of one track. Both routes end here.
pub(crate) fn aggression_from_frames(
    frames: &AggressionFrames,
    oenv_padded: &Array1<Float>,
    duration_sec: Float,
    rhythm: &AggressionRhythm<'_>,
) -> Result<AggressionAnalysis> {
    let onset_p90 = aggression_quantile(oenv_padded.as_slice().unwrap(), 0.90);
    let onset_norm = oenv_padded
        .iter()
        .map(|value| (value / onset_p90.max(1.0e-12)).clamp(0.0, 4.0))
        .collect::<Vec<_>>();
    let onset_sorted = aggression_sorted(&onset_norm);
    let onset_p50 = aggression_quantile_sorted(&onset_sorted, 0.50);
    let onset_threshold = (onset_p50 + 0.25).max(0.30);
    let aggression_onsets = onset_norm
        .iter()
        .enumerate()
        .filter_map(|(index, value)| (*value >= onset_threshold).then_some(index))
        .collect::<Vec<_>>();
    let aggression_onset_density = aggression_onsets.len() as Float / duration_sec;
    let peak_sorted = aggression_sorted(&frames.peak_ratio);
    let peak_p50 = aggression_quantile_sorted(&peak_sorted, 0.50);
    let high_flatness_sorted = aggression_sorted(&frames.high_flatness);
    let high_flatness_p50 = aggression_quantile_sorted(&high_flatness_sorted, 0.50);
    // With range-free beats, read them and the tempo that call reports; without them the
    // beats and the danceability are the caller's own (the canonical lane tracks without
    // a range, so its own are range-free already).
    let (aggression_beats, aggression_danceability) = match rhythm.range_free_beats {
        Some(free) => {
            let free_bpm = rhythm.bpm_raw.clamp(30.0, 320.0);
            let dance = perceptual::danceability_heuristic(free_bpm, free, rhythm.onset_density);
            (free, dance)
        }
        None => (rhythm.beats, rhythm.danceability.unwrap_or(0.5)),
    };
    let crest_sorted = aggression_sorted(&frames.crest_db);
    let diss_sorted = aggression_sorted(&aggression_evenly_sample(&frames.dissonance, 48));
    let high_energy_sorted = aggression_sorted(&frames.high_energy_ratio);
    components_from_evidence(&AggressionEvidence {
        crest_p50: aggression_quantile_sorted(&crest_sorted, 0.50),
        dissonance_p90: aggression_quantile_sorted(&diss_sorted, 0.90),
        onset_density_embedding: rhythm.onset_density,
        danceability: aggression_danceability,
        grid_regularity: aggression_grid_regularity(aggression_beats),
        high_energy_p50: aggression_quantile_sorted(&high_energy_sorted, 0.50),
        high_flatness_p50,
        onset_density: aggression_onset_density,
        onset_strength_p50: onset_p50,
        spectral_peak_ratio: peak_p50,
    })
}

/// Crest factor of one frame in dB, measured only for the aggression components.
pub(crate) fn aggression_frame_crest_db(
    y_raw: &[Float],
    start: usize,
    n_fft: usize,
    rms: Float,
) -> Float {
    const EPS: Float = 1.0e-12;
    let peak = y_raw[start..start + n_fft]
        .iter()
        .copied()
        .map(Float::abs)
        .fold(0.0, Float::max);
    20.0 * ((peak + EPS) / (rms + EPS)).log10()
}

#[cfg(test)]
mod tests {
    use crate::analyze::input::analyze_canonical_aggression;
    use crate::analyze::AnalysisConfig;
    use super::*;
    use std::collections::HashSet;

    fn aggression_fixture(sample_rate: u32) -> Array1<Float> {
        let duration = 10 * sample_rate as usize;
        Array1::from_iter((0..duration).map(|index| {
            let time = index as Float / sample_rate as Float;
            let carrier = (2.0 * std::f32::consts::PI * 180.0 * time).sin();
            let edge = (2.0 * std::f32::consts::PI * 2_900.0 * time).sin().signum();
            let pulse = if (time * 5.0).fract() < 0.12 {
                (2.0 * std::f32::consts::PI * 900.0 * time).sin()
            } else {
                0.0
            };
            0.28 * carrier + 0.08 * edge + 0.22 * pulse
        }))
    }

    /// The canonical lane on a signal at any rate: resampled to 22.05 kHz first.
    fn canonical_lane(signal: ArrayView1<'_, Float>, sample_rate: u32) -> AggressionAnalysis {
        let canonical = (sample_rate != AGGRESSION_SAMPLE_RATE)
            .then(|| crate::core::audio::resample(signal, sample_rate, AGGRESSION_SAMPLE_RATE))
            .transpose()
            .unwrap();
        let signal = canonical
            .as_ref()
            .map(|audio| audio.view())
            .unwrap_or(signal);
        analyze_canonical_aggression(signal).unwrap()
    }

    #[test]
    fn narrow_canonical_extractor_is_bit_identical_across_signal_shapes_and_rates() {
        let config = AnalysisConfig {
            features: Some(HashSet::from(["aggression".to_owned()])),
            ..AnalysisConfig::default()
        };
        for sample_rate in [22_050, 32_000, 44_100, 48_000] {
            let length = sample_rate as usize * 2;
            let dense = Array1::from_shape_fn(length, |index| {
                let time = index as Float / sample_rate as Float;
                0.28 * (2.0 * std::f32::consts::PI * 83.0 * time).sin()
                    + 0.19 * (2.0 * std::f32::consts::PI * 761.0 * time).sin()
                    + 0.11 * (2.0 * std::f32::consts::PI * 3_887.0 * time).sin()
            });
            let sparse = Array1::from_shape_fn(length, |index| {
                let time = index as Float / sample_rate as Float;
                if (time * 2.0).fract() < 0.03 {
                    0.7 * (2.0 * std::f32::consts::PI * 220.0 * time).sin()
                } else {
                    0.0
                }
            });
            let short = dense
                .slice(ndarray::s![..sample_rate as usize / 5])
                .to_owned();
            let silence = Array1::zeros(length);

            for signal in [&dense, &sparse, &short, &silence] {
                let canonical = (sample_rate != AGGRESSION_SAMPLE_RATE)
                    .then(|| {
                        crate::core::audio::resample(
                            signal.view(),
                            sample_rate,
                            AGGRESSION_SAMPLE_RATE,
                        )
                    })
                    .transpose()
                    .unwrap();
                let canonical = canonical
                    .as_ref()
                    .map(|audio| audio.view())
                    .unwrap_or_else(|| signal.view());
                let narrow = analyze_canonical_aggression(canonical).unwrap();
                let generic =
                    crate::analyze::analyze_signal(canonical, AGGRESSION_SAMPLE_RATE, &config)
                        .unwrap();
                assert_eq!(
                    narrow.forcefulness,
                    generic.aggression_forcefulness.unwrap()
                );
                assert_eq!(narrow.harshness, generic.aggression_harshness.unwrap());
                assert_eq!(narrow.tension, generic.aggression_tension.unwrap());
                assert_eq!(narrow.rhythm, generic.aggression_rhythm.unwrap());
            }
        }
    }

    #[test]
    fn concurrent_canonical_extractors_are_bit_identical() {
        let signal = aggression_fixture(AGGRESSION_SAMPLE_RATE);
        let expected = analyze_canonical_aggression(signal.view()).unwrap();
        std::thread::scope(|scope| {
            let handles = (0..10)
                .map(|_| scope.spawn(|| analyze_canonical_aggression(signal.view()).unwrap()))
                .collect::<Vec<_>>();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }

    #[test]
    fn canonical_lane_is_sample_rate_robust() {
        let canonical_signal = aggression_fixture(22_050);
        let reference = canonical_lane(canonical_signal.view(), 22_050);
        // The physical component transforms may differ by a few ULPs across
        // platform math libraries. Rhythm was re-frozen for schema 7 because
        // the lane's BPM is now the beat-period consensus, and again because
        // the lane's beats follow the onset envelope below 3.2 kHz, and again
        // because the tempo-level re-check switches this fixture to another
        // level, and again because the onset envelope is padded one frame
        // less, and again because the beat period is measured on sub-frame
        // beat positions, and again because the beat envelope reads log1p
        // of the mel power instead of dB.
        for (name, actual, expected) in [
            ("forcefulness", reference.forcefulness, 0x3f04_a29b),
            ("harshness", reference.harshness, 0x3d0e_c9bd),
            ("tension", reference.tension, 0x3d4a_50db),
            ("rhythm", reference.rhythm, 0x3f22_ebf9),
        ] {
            assert!(
                actual.to_bits().abs_diff(expected) <= 8,
                "{name} changed beyond eight ULPs: actual={actual:?}"
            );
        }
        for sample_rate in [32_000, 44_100, 48_000] {
            let signal =
                crate::core::audio::resample(canonical_signal.view(), 22_050, sample_rate).unwrap();
            let result = canonical_lane(signal.view(), sample_rate);
            for (name, actual, expected) in [
                ("forcefulness", result.forcefulness, reference.forcefulness),
                ("harshness", result.harshness, reference.harshness),
                ("tension", result.tension, reference.tension),
                ("rhythm", result.rhythm, reference.rhythm),
            ] {
                assert!(
                    (actual - expected).abs() <= 0.03,
                    "{name} drifted at {sample_rate} Hz: reference={expected}, actual={actual}"
                );
            }
        }
    }

    #[test]
    fn canonical_lane_preserves_native_generic_fields_and_provenance() {
        let sample_rate = 48_000;
        let signal = aggression_fixture(sample_rate);
        let generic_config = AnalysisConfig {
            features: Some(HashSet::from(["rms".to_owned()])),
            ..AnalysisConfig::default()
        };
        let aggression_config = AnalysisConfig {
            features: Some(HashSet::from(["rms".to_owned(), "aggression".to_owned()])),
            ..AnalysisConfig::default()
        };
        let generic =
            crate::analyze::analyze_signal(signal.view(), sample_rate, &generic_config).unwrap();
        let with_aggression =
            crate::analyze::analyze_signal(signal.view(), sample_rate, &aggression_config).unwrap();

        assert_eq!(with_aggression.bpm.to_bits(), generic.bpm.to_bits());
        assert_eq!(with_aggression.beats, generic.beats);
        assert_eq!(
            with_aggression.rms_mean.to_bits(),
            generic.rms_mean.to_bits()
        );
        assert_eq!(
            with_aggression.spectral_centroid_mean.to_bits(),
            generic.spectral_centroid_mean.to_bits()
        );
        assert_eq!(with_aggression.provenance.sample_rate, sample_rate);
        assert_eq!(
            with_aggression.provenance.requested_features.as_deref(),
            Some(["aggression".to_owned(), "rms".to_owned()].as_slice())
        );
    }
}
