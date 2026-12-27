//! Tonal analysis — HPCP, chord detection, dissonance.
//!
//! Harmonic Pitch Class Profile (HPCP) provides a more robust pitch class
//! representation than energy-based chroma, using spectral peak detection
//! and harmonic weighting (Gomez 2006).
//!
//! Chord detection matches HPCP frames against chord templates via
//! correlation. Dissonance measures perceived roughness using the
//! model of Hutchinson and Knopoff (1978).
//!
//! Two sets of functions live here. `hpcp`, `dissonance`, `dissonance_from_peaks` and
//! `hpcp_and_dissonance` are standalone (the Python bindings call some of them). The analysis
//! computes HPCP, chords and dissonance in its fused pass with `fused_spectral_peaks`,
//! `fused_hpcp_add` and `chords_from_fused_hpcp`; the two sets are separate code, except that
//! both take the dissonance of a frame from `dissonance_from_peaks`.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::feature::frame_stats::sounding_frames;
use crate::types::Float;

// ============================================================
// Constants
// ============================================================

/// Reference frequency for pitch class 0 (C) at A4 = 440 Hz.
const C_REF: Float = 261.6256; // C4

// Parncutt's fit of the Plomp-Levelt curve, `(y / a * exp(1 - y / a))^2`, as given with its
// cutoff by Mashinter (2006): the distance in critical bandwidths where two tones sound
// roughest, and the one from which they are smooth.
const CBW_ROUGHEST: Float = 0.25;
const CBW_CUTOFF: Float = 1.2;

/// Note names for chord labels.
const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

// ============================================================
// Spectral peak detection
// ============================================================

/// A spectral peak with interpolated frequency and magnitude.
#[derive(Clone, Copy)]
struct SpectralPeak {
    freq: Float,
    mag: Float,
}

/// Tightest `[lo, hi]` interior bin range containing all bins `i in 1..n-1`
/// with `min_freq <= freqs[i] <= max_freq`.
fn peak_bin_bounds(
    n_bins: usize,
    freqs: &[Float],
    min_freq: Float,
    max_freq: Float,
) -> Option<(usize, usize)> {
    if n_bins < 3 {
        return None;
    }
    let mut lo = None;
    let mut hi = 0usize;
    for (i, &f) in freqs[1..n_bins - 1].iter().enumerate() {
        let bin = i + 1;
        if f >= min_freq && f <= max_freq {
            if lo.is_none() {
                lo = Some(bin);
            }
            hi = bin;
        }
    }
    lo.map(|l| (l, hi))
}

/// Detect spectral peaks in a single frame column into `peaks`, taking `sqrt`
/// only for bins `(lo - 1)..=(hi + 1)` via `mag_buf`.
///
/// Output peaks are sorted by magnitude descending and truncated to `max_peaks`.
#[allow(clippy::too_many_arguments)]
fn detect_spectral_peaks_col(
    power_spec: ArrayView2<Float>,
    frame: usize,
    freqs: &[Float],
    bounds: (usize, usize),
    threshold: Float,
    max_peaks: usize,
    min_freq: Float,
    max_freq: Float,
    mag_buf: &mut Vec<Float>,
    peaks: &mut Vec<SpectralPeak>,
) {
    peaks.clear();
    if max_peaks == 0 {
        return;
    }
    let n = power_spec.nrows();
    let (lo, hi) = bounds;
    let base = lo - 1;
    let span = hi - lo + 3;
    mag_buf.clear();
    mag_buf.reserve(span.saturating_sub(mag_buf.capacity()));
    for bin in base..=hi + 1 {
        mag_buf.push(power_spec[(bin, frame)].sqrt());
    }

    for i in lo..=hi {
        let k = i - base;
        let alpha = mag_buf[k - 1];
        let beta = mag_buf[k];
        let gamma = mag_buf[k + 1];
        if beta <= alpha || beta <= gamma || beta < threshold {
            continue;
        }
        if freqs[i] < min_freq || freqs[i] > max_freq {
            continue;
        }

        // Parabolic interpolation for sub-bin accuracy
        let denom = alpha - 2.0 * beta + gamma;
        let (interp_freq, interp_mag) = if denom.abs() > 1e-10 {
            let p = 0.5 * (alpha - gamma) / denom;
            let bin_frac = i as Float + p;
            let freq = if bin_frac >= 0.0 && (bin_frac as usize) < n - 1 {
                let lo_b = bin_frac as usize;
                let hi_b = lo_b + 1;
                let frac = bin_frac - lo_b as Float;
                freqs[lo_b] * (1.0 - frac) + freqs[hi_b] * frac
            } else {
                freqs[i]
            };
            let mag_interp = beta - 0.25 * (alpha - gamma) * p;
            (freq, mag_interp)
        } else {
            (freqs[i], beta)
        };

        peaks.push(SpectralPeak {
            freq: interp_freq,
            mag: interp_mag,
        });
    }

    if peaks.len() > max_peaks {
        peaks.select_nth_unstable_by(max_peaks, |a, b| b.mag.partial_cmp(&a.mag).unwrap());
        peaks.truncate(max_peaks);
    }
    peaks.sort_unstable_by(|a, b| b.mag.partial_cmp(&a.mag).unwrap());
}

/// Accumulate normalized HPCP column for one frame from detected peaks.
fn hpcp_col_from_peaks(peaks: &[SpectralPeak], harmonic_weights: &[Float]) -> [Float; 12] {
    let mut col = [0.0_f32; 12];
    for peak in peaks {
        let mag_sq = peak.mag * peak.mag;
        for (h, &weight) in harmonic_weights.iter().enumerate() {
            let freq = peak.freq / (h as Float + 1.0);
            if freq < 20.0 {
                continue;
            }
            let semitones = 12.0 * (freq / C_REF).log2();
            let pitch_class = ((semitones % 12.0) + 12.0) % 12.0;
            // Distance to the rounded value, not to the wrapped bin:
            // 11.9 is 0.1 from C, not 11.9.
            let nearest = pitch_class.round();
            let center = nearest as usize % 12;
            let dist = (pitch_class - nearest).abs();
            // Cosine window: full contribution at center, zero at 0.5 semitone away
            let w = if dist < 0.5 {
                (std::f32::consts::PI * dist).cos()
            } else {
                0.0
            };
            col[center] += weight * mag_sq * w;
        }
    }
    let sum: Float = col.iter().sum();
    if sum > 0.0 {
        for v in &mut col {
            *v /= sum;
        }
    }
    col
}

// ============================================================
// HPCP — Harmonic Pitch Class Profile
// ============================================================

/// Compute Harmonic Pitch Class Profile from a power spectrogram.
///
/// HPCP is a more robust pitch class representation than energy-based chroma.
/// It uses spectral peak detection, frequency-to-pitch-class mapping with
/// cosine weighting, and optional harmonic contribution.
///
/// - `power_spec`: Power spectrogram (n_bins, n_frames)
/// - `freqs`: Frequency of each bin (n_bins,)
/// - `n_harmonics`: Number of harmonics to consider (default: 4)
/// - `min_freq`: Minimum frequency for peak detection (default: 40 Hz)
/// - `max_freq`: Maximum frequency for peak detection (default: 5000 Hz)
/// - `peak_threshold`: Minimum magnitude for peaks (default: 0.0)
/// - `max_peaks`: Max peaks per frame (default: 50)
///
/// Returns: Array2<Float> shape (12, n_frames), L1-normalized per frame.
///
/// # Panics
///
/// May panic when `power_spec` holds a negative or non-finite value, or `freqs` has fewer values
/// than it has rows.
pub fn hpcp(
    power_spec: ArrayView2<Float>,
    freqs: ArrayView1<Float>,
    n_harmonics: usize,
    min_freq: Float,
    max_freq: Float,
    peak_threshold: Float,
    max_peaks: usize,
) -> Array2<Float> {
    let n_frames = power_spec.ncols();
    let n_bins = power_spec.nrows();
    let mut result = Array2::<Float>::zeros((12, n_frames));
    if n_frames == 0 {
        return result;
    }

    let freqs = freqs.as_standard_layout();
    let freqs_slice = freqs.as_slice().unwrap();
    let Some(bounds) = peak_bin_bounds(n_bins, freqs_slice, min_freq, max_freq) else {
        return result;
    };

    // Harmonic weights: 1.0 for fundamental, decreasing for higher harmonics
    let harmonic_weights: Vec<Float> = (0..n_harmonics).map(|h| 1.0 / (h as Float + 1.0)).collect();
    let span = bounds.1 - bounds.0 + 3;

    let cols: Vec<[Float; 12]> = if n_frames >= 32 {
        (0..n_frames)
            .into_par_iter()
            .map_init(
                || (Vec::with_capacity(span), Vec::with_capacity(max_peaks + 16)),
                |(mag_buf, peaks), t| {
                    detect_spectral_peaks_col(
                        power_spec,
                        t,
                        freqs_slice,
                        bounds,
                        peak_threshold,
                        max_peaks,
                        min_freq,
                        max_freq,
                        mag_buf,
                        peaks,
                    );
                    hpcp_col_from_peaks(peaks, &harmonic_weights)
                },
            )
            .collect()
    } else {
        let mut mag_buf = Vec::with_capacity(span);
        let mut peaks = Vec::with_capacity(max_peaks + 16);
        (0..n_frames)
            .map(|t| {
                detect_spectral_peaks_col(
                    power_spec,
                    t,
                    freqs_slice,
                    bounds,
                    peak_threshold,
                    max_peaks,
                    min_freq,
                    max_freq,
                    &mut mag_buf,
                    &mut peaks,
                );
                hpcp_col_from_peaks(&peaks, &harmonic_weights)
            })
            .collect()
    };

    let dst = result
        .as_slice_mut()
        .expect("freshly allocated HPCP is contiguous");
    for c in 0..12 {
        let row = &mut dst[c * n_frames..(c + 1) * n_frames];
        for (slot, col) in row.iter_mut().zip(cols.iter()) {
            *slot = col[c];
        }
    }

    result
}

// ============================================================
// Chord detection
// ============================================================

/// Major and minor chord templates (pitch class profiles).
///
/// Each template is a 12-element array with 1.0 for chord tones and 0.0 for others.
/// Templates are rotated for all 12 root notes.
fn chord_templates() -> Vec<([Float; 12], &'static str, usize)> {
    // (template, quality, root_index)
    // Major triad: root, major third (+4), fifth (+7)
    let major = [
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0_f32,
    ];
    // Minor triad: root, minor third (+3), fifth (+7)
    let minor = [
        1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0_f32,
    ];

    let mut templates = Vec::with_capacity(24);

    for root in 0..12 {
        let mut maj_rot = [0.0_f32; 12];
        let mut min_rot = [0.0_f32; 12];
        for i in 0..12 {
            maj_rot[(i + root) % 12] = major[i];
            min_rot[(i + root) % 12] = minor[i];
        }
        templates.push((maj_rot, "maj", root));
        templates.push((min_rot, "min", root));
    }

    templates
}

/// Correlate an HPCP vector with all chord templates, return best match.
///
/// Returns (quality, root, correlation), or `None` for an empty profile (silence).
fn match_chord(hpcp_frame: &[Float]) -> Option<(&'static str, usize, Float)> {
    let templates = chord_templates();
    let mut best_corr = -1.0_f32;
    let mut best_quality = "maj";
    let mut best_root = 0;

    // Normalize hpcp for correlation
    let hpcp_norm: Float = hpcp_frame.iter().map(|v| v * v).sum::<Float>().sqrt();
    if hpcp_norm < 1e-10 {
        return None;
    }

    for (template, quality, root) in &templates {
        let t_norm: Float = template.iter().map(|v| v * v).sum::<Float>().sqrt();
        if t_norm < 1e-10 {
            continue;
        }
        let dot: Float = hpcp_frame
            .iter()
            .zip(template.iter())
            .map(|(a, b)| a * b)
            .sum();
        let corr = dot / (hpcp_norm * t_norm);
        if corr > best_corr {
            best_corr = corr;
            best_quality = quality;
            best_root = *root;
        }
    }

    Some((best_quality, best_root, best_corr))
}

/// Label of the chord that matches a segment's mean profile; "N" when it is empty.
fn segment_chord(avg: &[Float; 12]) -> String {
    match_chord(avg).map_or_else(
        || "N".to_string(),
        |(quality, root, _corr)| format_chord(root, quality),
    )
}

/// Format a chord label from root index and quality.
fn format_chord(root: usize, quality: &str) -> String {
    let note = NOTE_NAMES[root % 12];
    if quality == "min" {
        format!("{note}m")
    } else {
        note.to_string()
    }
}

/// Detect chords from an HPCP, aligned to beat boundaries.
///
/// Averages HPCP within each beat interval, then matches against
/// major/minor chord templates via correlation.
///
/// - `hpcp`: Harmonic Pitch Class Profile (12, n_frames)
/// - `beats`: Beat frame indices from beat tracker
///
/// Returns chord label per beat segment.
/// Frame boundaries of the per-beat chord segments: `[0?] + beats + [n_frames?]`.
/// `chords_from_beats` labels the windows between consecutive boundaries, so
/// `boundaries.len() == labels.len() + 1`. Shared with the typed
/// `chord_events` derivation in `analyze` — the two must never diverge.
pub(crate) fn chord_boundaries(beats: &[usize], n_frames: usize) -> Vec<usize> {
    let mut boundaries: Vec<usize> = Vec::with_capacity(beats.len() + 2);
    if beats[0] > 0 {
        boundaries.push(0);
    }
    boundaries.extend_from_slice(beats);
    if *beats.last().unwrap() < n_frames {
        boundaries.push(n_frames);
    }
    boundaries
}

/// Detect one chord per stretch between beats. `hpcp` needs 12 rows.
pub fn chords_from_beats(hpcp: ArrayView2<Float>, beats: &[usize]) -> Vec<String> {
    let n_frames = hpcp.ncols();

    if beats.is_empty() || n_frames == 0 {
        return Vec::new();
    }

    // Create segment boundaries from beats
    let boundaries = chord_boundaries(beats, n_frames);

    let mut chords = Vec::with_capacity(boundaries.len() - 1);

    for seg in boundaries.windows(2) {
        let start = seg[0].min(n_frames);
        let end = seg[1].min(n_frames);
        if start >= end {
            chords.push("N".to_string()); // no chord
            continue;
        }

        // Average HPCP over segment
        let mut avg = [0.0_f32; 12];
        for t in start..end {
            for c in 0..12 {
                avg[c] += hpcp[(c, t)];
            }
        }
        let n = (end - start) as Float;
        for v in avg.iter_mut() {
            *v /= n;
        }

        chords.push(segment_chord(&avg));
    }

    chords
}

/// Detect chords from an HPCP using fixed-length segments.
///
/// Falls back to this when beat information is unavailable.
/// Uses segments of `segment_frames` frames (default ~0.5s). `hpcp` needs 12 rows.
pub fn chords_from_frames(hpcp: ArrayView2<Float>, segment_frames: usize) -> Vec<String> {
    let n_frames = hpcp.ncols();
    if n_frames == 0 {
        return Vec::new();
    }

    let seg_len = segment_frames.max(1);
    let n_segments = n_frames.div_ceil(seg_len);
    let mut chords = Vec::with_capacity(n_segments);

    for s in 0..n_segments {
        let start = s * seg_len;
        let end = ((s + 1) * seg_len).min(n_frames);

        let mut avg = [0.0_f32; 12];
        for t in start..end {
            for c in 0..12 {
                avg[c] += hpcp[(c, t)];
            }
        }
        let n = (end - start) as Float;
        for v in avg.iter_mut() {
            *v /= n;
        }

        chords.push(segment_chord(&avg));
    }

    chords
}

// ============================================================
// Chord descriptors
// ============================================================

/// Summary statistics for a chord sequence.
pub struct ChordDescriptors {
    /// Most frequent chord in the sequence.
    pub predominant_chord: String,
    /// Chord changes per second.
    pub change_rate: Float,
    /// Number of distinct chords.
    pub n_unique: usize,
}

/// Compute chord descriptors from a chord sequence.
///
/// - `chords`: Chord labels (one per segment)
/// - `duration_sec`: Total duration in seconds
///
/// When multiple chords have the same highest count, the lexicographically
/// smallest label is selected. "N" is predominant only when there is no chord.
pub fn chord_descriptors(chords: &[String], duration_sec: Float) -> ChordDescriptors {
    if chords.is_empty() {
        return ChordDescriptors {
            predominant_chord: "N".to_string(),
            change_rate: 0.0,
            n_unique: 0,
        };
    }

    // Count occurrences
    let mut counts = std::collections::HashMap::<&str, usize>::new();
    for chord in chords {
        *counts.entry(chord.as_str()).or_insert(0) += 1;
    }

    let predominant_chord = counts
        .iter()
        .filter(|(name, _)| **name != "N")
        .min_by(|(name_a, count_a), (name_b, count_b)| {
            count_b.cmp(count_a).then_with(|| name_a.cmp(name_b))
        })
        .map(|(name, _)| name.to_string())
        .unwrap_or_else(|| "N".to_string());

    // Count transitions (adjacent chords that differ)
    let changes = chords.windows(2).filter(|w| w[0] != w[1]).count();
    let change_rate = if duration_sec > 0.0 {
        changes as Float / duration_sec
    } else {
        0.0
    };

    let n_unique = counts.len();

    ChordDescriptors {
        predominant_chord,
        change_rate,
        n_unique,
    }
}

// ============================================================
// Dissonance — Hutchinson & Knopoff model
// ============================================================

/// Sensory dissonance (roughness) of one set of tones, Hutchinson & Knopoff (1978):
///
/// ```text
/// D = sum over pairs of a_i a_j g(y_ij) / sum of a_i^2
/// y = |f_i - f_j| / (1.72 * mean(f_i, f_j)^0.65)     distance in critical bandwidths
/// g = (y / 0.25 * exp(1 - y / 0.25))^2 below y = 1.2, else 0
/// ```
///
/// Dividing by the energy makes the level cancel out and lets a faint tone count little.
/// Dividing by the sum of the pair weights instead would score a pair by its distance alone,
/// however faint one of its tones is.
///
/// Two equal tones reach 0.5 at most; dense clusters and noise exceed 1. 0 for fewer than
/// two peaks. The two lists must have the same length.
pub fn dissonance_from_peaks(peaks_freq: &[Float], peaks_mag: &[Float]) -> Float {
    let mut reach = Vec::with_capacity(peaks_freq.len());
    dissonance_from_peaks_with_scratch(peaks_freq, peaks_mag, &mut reach)
}

/// [`dissonance_from_peaks`] reusing `reach` as scratch across frames.
pub(crate) fn dissonance_from_peaks_with_scratch(
    peaks_freq: &[Float],
    peaks_mag: &[Float],
    reach: &mut Vec<Float>,
) -> Float {
    let n = peaks_freq.len();
    let energy: Float = peaks_mag.iter().map(|m| m * m).sum();
    if energy <= 0.0 {
        return 0.0;
    }

    // The mean frequency of a pair is at most its higher one, so its reach is too.
    reach.clear();
    reach.extend(
        peaks_freq
            .iter()
            .map(|&f| CBW_CUTOFF * critical_bandwidth(f)),
    );
    let mut pair_sum = 0.0_f32;
    for i in 0..n {
        for j in (i + 1)..n {
            let f_diff = (peaks_freq[i] - peaks_freq[j]).abs();
            if f_diff >= reach[i].max(reach[j]) {
                continue;
            }
            let y = f_diff / critical_bandwidth(0.5 * (peaks_freq[i] + peaks_freq[j]));
            if y < CBW_CUTOFF {
                let ratio = y / CBW_ROUGHEST;
                let g = ratio * (1.0 - ratio).exp();
                pair_sum += peaks_mag[i] * peaks_mag[j] * g * g;
            }
        }
    }
    pair_sum / energy
}

/// Critical bandwidth in Hz around `freq`, as fitted by Hutchinson & Knopoff.
fn critical_bandwidth(freq: Float) -> Float {
    1.72 * freq.powf(0.65)
}

/// Dissonance of a track: the mean over its sounding frames, limited to 1; 0 when no frame
/// sounds. The formula ignores the level, so a noise floor in a pause would read as very
/// rough. The limit is for the mean only: single frames of music exceed it.
pub(crate) fn mean_dissonance(frames: &[Float], sounding: &[usize]) -> Float {
    // Not `sum()`: over no frame it is -0.0.
    let sum = sounding.iter().fold(0.0, |sum, &t| sum + frames[t]);
    (sum / sounding.len().max(1) as Float).min(1.0)
}

/// Dissonance of a power spectrogram: the mean of [`dissonance_from_peaks`] over the sounding
/// frames, those within 60 dB of the loudest one, limited to 1.
///
/// - `power_spec`: Power spectrogram (n_bins, n_frames)
/// - `freqs`: Frequency of each bin
/// - `peak_threshold`: Minimum magnitude for peak detection
/// - `max_peaks`: Maximum number of peaks per frame
///
/// Returns a value in [0, 1], higher is rougher.
///
/// # Panics
///
/// May panic for the same arguments as [`hpcp`].
pub fn dissonance(
    power_spec: ArrayView2<Float>,
    freqs: ArrayView1<Float>,
    peak_threshold: Float,
    max_peaks: usize,
) -> Float {
    let n_frames = power_spec.ncols();
    let n_bins = power_spec.nrows();
    if n_frames == 0 {
        return 0.0;
    }

    let freqs = freqs.as_standard_layout();
    let freqs_slice = freqs.as_slice().unwrap();
    let Some(bounds) = peak_bin_bounds(n_bins, freqs_slice, 40.0, 5000.0) else {
        return 0.0;
    };
    let span = bounds.1 - bounds.0 + 3;

    let frames: Vec<Float> = if n_frames >= 32 {
        (0..n_frames)
            .into_par_iter()
            .map_init(
                || {
                    (
                        Vec::with_capacity(span),
                        Vec::with_capacity(max_peaks + 16),
                        Vec::with_capacity(max_peaks),
                        Vec::with_capacity(max_peaks),
                        Vec::with_capacity(max_peaks),
                    )
                },
                |(mag_buf, peaks, pf, pm, reach), t| {
                    detect_spectral_peaks_col(
                        power_spec,
                        t,
                        freqs_slice,
                        bounds,
                        peak_threshold,
                        max_peaks,
                        40.0,
                        5000.0,
                        mag_buf,
                        peaks,
                    );
                    if peaks.len() >= 2 {
                        pf.clear();
                        pm.clear();
                        for p in peaks.iter() {
                            pf.push(p.freq);
                            pm.push(p.mag);
                        }
                        dissonance_from_peaks_with_scratch(pf, pm, reach)
                    } else {
                        0.0
                    }
                },
            )
            .collect()
    } else {
        let mut mag_buf = Vec::with_capacity(span);
        let mut peaks = Vec::with_capacity(max_peaks + 16);
        let mut pf = Vec::with_capacity(max_peaks);
        let mut pm = Vec::with_capacity(max_peaks);
        let mut reach = Vec::with_capacity(max_peaks);
        (0..n_frames)
            .map(|t| {
                detect_spectral_peaks_col(
                    power_spec,
                    t,
                    freqs_slice,
                    bounds,
                    peak_threshold,
                    max_peaks,
                    40.0,
                    5000.0,
                    &mut mag_buf,
                    &mut peaks,
                );
                if peaks.len() >= 2 {
                    pf.clear();
                    pm.clear();
                    for p in peaks.iter() {
                        pf.push(p.freq);
                        pm.push(p.mag);
                    }
                    dissonance_from_peaks_with_scratch(&pf, &pm, &mut reach)
                } else {
                    0.0
                }
            })
            .collect()
    };

    mean_dissonance(&frames, &sounding_columns(power_spec))
}

/// The sounding frames of a power spectrogram; the root of a column's power stands for the RMS.
fn sounding_columns(power_spec: ArrayView2<Float>) -> Vec<usize> {
    let n_frames = power_spec.ncols();
    let levels = if let Some(raw) = power_spec.as_slice() {
        let n_bins = power_spec.nrows();
        let mut sums = vec![0.0_f32; n_frames];
        for b in 0..n_bins {
            let row = &raw[b * n_frames..(b + 1) * n_frames];
            for (s, &v) in sums.iter_mut().zip(row.iter()) {
                *s += v;
            }
        }
        for s in &mut sums {
            *s = s.sqrt();
        }
        Array1::from_vec(sums)
    } else {
        power_spec
            .columns()
            .into_iter()
            .map(|column| column.sum().sqrt())
            .collect()
    };
    sounding_frames(&levels, levels.len())
}

/// Compute HPCP and dissonance from a power spectrogram in a single pass,
/// sharing peak detection between both algorithms.
///
/// Returns (hpcp, dissonance), the second as [`dissonance`] does.
pub fn hpcp_and_dissonance(
    power_spec: ArrayView2<Float>,
    freqs: ArrayView1<Float>,
    n_harmonics: usize,
    min_freq: Float,
    max_freq: Float,
    peak_threshold: Float,
    max_peaks: usize,
) -> (Array2<Float>, Float) {
    let n_frames = power_spec.ncols();
    let n_bins = power_spec.nrows();
    let mut hpcp_result = Array2::<Float>::zeros((12, n_frames));
    if n_frames == 0 {
        return (hpcp_result, 0.0);
    }

    let freqs = freqs.as_standard_layout();
    let freqs_slice = freqs.as_slice().unwrap();
    let Some(bounds) = peak_bin_bounds(n_bins, freqs_slice, min_freq, max_freq) else {
        return (hpcp_result, 0.0);
    };

    let harmonic_weights: Vec<Float> = (0..n_harmonics).map(|h| 1.0 / (h as Float + 1.0)).collect();
    let span = bounds.1 - bounds.0 + 3;

    let per_frame: Vec<([Float; 12], Float)> = if n_frames >= 32 {
        (0..n_frames)
            .into_par_iter()
            .map_init(
                || {
                    (
                        Vec::with_capacity(span),
                        Vec::with_capacity(max_peaks + 16),
                        Vec::with_capacity(max_peaks),
                        Vec::with_capacity(max_peaks),
                        Vec::with_capacity(max_peaks),
                    )
                },
                |(mag_buf, peaks, pf, pm, reach), t| {
                    detect_spectral_peaks_col(
                        power_spec,
                        t,
                        freqs_slice,
                        bounds,
                        peak_threshold,
                        max_peaks,
                        min_freq,
                        max_freq,
                        mag_buf,
                        peaks,
                    );
                    let col = hpcp_col_from_peaks(peaks, &harmonic_weights);
                    let diss = if peaks.len() >= 2 {
                        pf.clear();
                        pm.clear();
                        for p in peaks.iter() {
                            pf.push(p.freq);
                            pm.push(p.mag);
                        }
                        dissonance_from_peaks_with_scratch(pf, pm, reach)
                    } else {
                        0.0
                    };
                    (col, diss)
                },
            )
            .collect()
    } else {
        let mut mag_buf = Vec::with_capacity(span);
        let mut peaks = Vec::with_capacity(max_peaks + 16);
        let mut pf = Vec::with_capacity(max_peaks);
        let mut pm = Vec::with_capacity(max_peaks);
        let mut reach = Vec::with_capacity(max_peaks);
        (0..n_frames)
            .map(|t| {
                detect_spectral_peaks_col(
                    power_spec,
                    t,
                    freqs_slice,
                    bounds,
                    peak_threshold,
                    max_peaks,
                    min_freq,
                    max_freq,
                    &mut mag_buf,
                    &mut peaks,
                );
                let col = hpcp_col_from_peaks(&peaks, &harmonic_weights);
                let diss = if peaks.len() >= 2 {
                    pf.clear();
                    pm.clear();
                    for p in peaks.iter() {
                        pf.push(p.freq);
                        pm.push(p.mag);
                    }
                    dissonance_from_peaks_with_scratch(&pf, &pm, &mut reach)
                } else {
                    0.0
                };
                (col, diss)
            })
            .collect()
    };

    let dst = hpcp_result
        .as_slice_mut()
        .expect("freshly allocated HPCP is contiguous");
    for c in 0..12 {
        let row = &mut dst[c * n_frames..(c + 1) * n_frames];
        for (slot, (col, _)) in row.iter_mut().zip(per_frame.iter()) {
            *slot = col[c];
        }
    }
    let frames: Vec<Float> = per_frame.into_iter().map(|(_, d)| d).collect();

    let dissonance = mean_dissonance(&frames, &sounding_columns(power_spec));
    (hpcp_result, dissonance)
}

/// A chord with its time span, in seconds.
///
/// Derived from the same beat-aligned windows as `chord_sequence`, with runs
/// of consecutive identical labels merged into one event. Events are
/// contiguous and cover the track: the first starts at 0.0 and the last ends
/// at `duration_sec`. `label` uses the `chord_sequence` vocabulary (e.g.
/// "C", "Am"; "N" = no chord detected in that span).
#[derive(Debug, Clone, PartialEq)]
pub struct ChordEvent {
    pub label: String,
    pub start_sec: Float,
    pub end_sec: Float,
}

/// Build merged [`ChordEvent`]s from per-window labels. Windows are the
/// `tonal::chord_boundaries` spans that produced `chords` (so the two stay
/// aligned by construction); runs of identical labels merge, the first event
/// starts at 0.0 and the last ends at `duration_sec` (the STFT tail past the
/// final frame belongs to the last chord).
pub(crate) fn chord_events_from_labels(
    chords: &[String],
    beats: &[usize],
    n_frames: usize,
    sr_f: Float,
    hop_length: usize,
    duration_sec: Float,
) -> Vec<ChordEvent> {
    if chords.is_empty() || beats.is_empty() {
        return Vec::new();
    }
    let boundaries = crate::tonal::chord_boundaries(beats, n_frames);
    debug_assert_eq!(boundaries.len(), chords.len() + 1);
    let to_sec = |frame: usize| frame as Float * hop_length as Float / sr_f;

    let mut events: Vec<ChordEvent> = Vec::new();
    for (i, label) in chords.iter().enumerate() {
        let start_sec = if i == 0 { 0.0 } else { to_sec(boundaries[i]) };
        let end_sec = to_sec(boundaries[i + 1]);
        match events.last_mut() {
            Some(last) if last.label == *label => last.end_sec = end_sec,
            _ => events.push(ChordEvent {
                label: label.clone(),
                start_sec,
                end_sec,
            }),
        }
    }
    if let Some(last) = events.last_mut() {
        last.end_sec = duration_sec;
    }
    events
}

/// The chords of a track as `chords_from_fused_hpcp` returns them.
pub(crate) struct ChordSummary {
    pub(crate) sequence: Vec<String>,
    pub(crate) events: Vec<ChordEvent>,
    pub(crate) change_rate: Float,
    pub(crate) predominant_chord: String,
}

/// Chords of a track from the fused pass's per-frame HPCP, which is L1-normalized in
/// place first.
pub(crate) fn chords_from_fused_hpcp(
    n_frames: usize,
    hpcp_raw: &mut Array2<Float>,
    beats: &[usize],
    duration_sec: Float,
    sr_f: Float,
    hop_length: usize,
) -> ChordSummary {
    // L1-normalize HPCP per frame (in-place on hpcp_raw)
    for t in 0..n_frames {
        let sum: Float = (0..12).map(|c| hpcp_raw[(c, t)]).sum();
        if sum > 0.0 {
            for c in 0..12 {
                hpcp_raw[(c, t)] /= sum;
            }
        }
    }

    let chords = crate::tonal::chords_from_beats(hpcp_raw.view(), beats);
    let desc = crate::tonal::chord_descriptors(&chords, duration_sec);
    let events = chord_events_from_labels(&chords, beats, n_frames, sr_f, hop_length, duration_sec);
    ChordSummary {
        sequence: chords,
        events,
        change_rate: desc.change_rate,
        predominant_chord: desc.predominant_chord,
    }
}

/// Spectral peak detection with parabolic interpolation, as the frame pass runs it.
/// Scratch buffers reused across frames by [`fused_spectral_peaks_into`].
#[derive(Default)]
pub(crate) struct FusedPeakScratch {
    pub(crate) all_freq: Vec<Float>,
    pub(crate) all_mag: Vec<Float>,
    pub(crate) indices: Vec<usize>,
    pub(crate) peaks_freq: Vec<Float>,
    pub(crate) peaks_mag: Vec<Float>,
}

/// Collect ALL peaks, then keep top MAX_PEAKS by magnitude
/// (matches standalone tonal::detect_spectral_peaks behavior), writing into
/// `scratch.peaks_freq` and `scratch.peaks_mag`.
pub(crate) fn fused_spectral_peaks_into(
    mag_col: &[Float],
    freqs_raw: &[Float],
    n_bins: usize,
    scratch: &mut FusedPeakScratch,
) -> usize {
    scratch.all_freq.clear();
    scratch.all_mag.clear();

    for i in 1..n_bins - 1 {
        if mag_col[i] <= mag_col[i - 1] || mag_col[i] <= mag_col[i + 1] {
            continue;
        }
        if freqs_raw[i] < 40.0 || freqs_raw[i] > 5000.0 {
            continue;
        }

        // Parabolic interpolation
        let alpha = mag_col[i - 1];
        let beta = mag_col[i];
        let gamma = mag_col[i + 1];
        let denom = alpha - 2.0 * beta + gamma;
        let (freq, mag) = if denom.abs() > 1e-10 {
            let p = 0.5 * (alpha - gamma) / denom;
            let bin_frac = i as Float + p;
            let f = if bin_frac >= 0.0 && (bin_frac as usize) < n_bins - 1 {
                let lo = bin_frac as usize;
                let frac = bin_frac - lo as Float;
                freqs_raw[lo] * (1.0 - frac) + freqs_raw[lo + 1] * frac
            } else {
                freqs_raw[i]
            };
            (f, beta - 0.25 * (alpha - gamma) * p)
        } else {
            (freqs_raw[i], beta)
        };

        scratch.all_freq.push(freq);
        scratch.all_mag.push(mag);
    }

    // Sort by magnitude descending, keep top MAX_PEAKS
    scratch.indices.clear();
    scratch.indices.extend(0..scratch.all_freq.len());
    let all_mag = &scratch.all_mag;
    scratch
        .indices
        .sort_unstable_by(|&a, &b| all_mag[b].total_cmp(&all_mag[a]));
    scratch.indices.truncate(MAX_PEAKS);
    let n_peaks = scratch.indices.len();

    scratch.peaks_freq.clear();
    scratch.peaks_mag.clear();
    for &i in &scratch.indices {
        scratch.peaks_freq.push(scratch.all_freq[i]);
        scratch.peaks_mag.push(scratch.all_mag[i]);
    }
    n_peaks
}

/// HPCP of one frame from its peaks, added to `hpcp_col`.
pub(crate) fn fused_hpcp_add(
    hpcp_col: &mut [Float; 12],
    n_peaks: usize,
    peaks_freq: &[Float],
    peaks_mag: &[Float],
    harmonic_weights: [Float; N_HPCP_HARMONICS],
) {
    for p in 0..n_peaks {
        let pmag_sq = peaks_mag[p] * peaks_mag[p];
        for h in 0..N_HPCP_HARMONICS {
            let freq = peaks_freq[p] / (h as Float + 1.0);
            if freq < 20.0 {
                continue;
            }
            let semitones = 12.0 * (freq / C_REF).log2();
            let pitch_class = ((semitones % 12.0) + 12.0) % 12.0;
            // Distance to the rounded value, not to the wrapped bin:
            // 11.9 is 0.1 from C, not 11.9.
            let nearest = pitch_class.round();
            let center = nearest as usize % 12;
            let dist = (pitch_class - nearest).abs();
            if dist < 0.5 {
                let w = (std::f32::consts::PI * dist).cos();
                hpcp_col[center] += harmonic_weights[h] * pmag_sq * w;
            }
        }
    }
}

/// Number of HPCP harmonics.
pub(crate) const N_HPCP_HARMONICS: usize = 4;
/// Max spectral peaks for HPCP/dissonance.
const MAX_PEAKS: usize = 50;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::test_support::*;
    use crate::analyze::*;
    use ndarray::Array1;

    fn make_tone_spectrum(
        freqs: &[Float],
        tone_freqs: &[Float],
        sr: Float,
        n_fft: usize,
    ) -> Array1<Float> {
        let n_bins = n_fft / 2 + 1;
        let _bin_freqs = Array1::from_shape_fn(n_bins, |i| i as Float * sr / n_fft as Float);
        let mut power = Array1::<Float>::zeros(n_bins);
        for &tf in tone_freqs {
            // Place energy at nearest bin
            let bin = ((tf / sr * n_fft as Float).round() as usize).min(n_bins - 1);
            power[bin] = 1.0;
        }
        let _ = freqs; // freqs used for clarity in call site
        power
    }

    #[test]
    fn test_hpcp_c_major_chord() {
        // C major = C4 (261.63), E4 (329.63), G4 (392.00)
        let sr = 22050.0;
        let n_fft = 4096;
        let n_bins = n_fft / 2 + 1;
        let freqs = Array1::from_shape_fn(n_bins, |i| i as Float * sr / n_fft as Float);
        let tone_freqs = [261.63, 329.63, 392.00];

        let power = make_tone_spectrum(freqs.as_slice().unwrap(), &tone_freqs, sr, n_fft);
        let power_2d = power.to_shape((n_bins, 1)).unwrap().to_owned();

        let result = hpcp(power_2d.view(), freqs.view(), 1, 40.0, 5000.0, 0.0, 50);

        // C=0, E=4, G=7 should be the dominant pitch classes
        let frame: Vec<Float> = (0..12).map(|c| result[(c, 0)]).collect();
        let max_val = frame.iter().copied().fold(0.0_f32, Float::max);
        assert!(max_val > 0.0, "HPCP should have non-zero values");

        // C, E, G should collectively dominate
        let chord_energy = frame[0] + frame[4] + frame[7];
        let total: Float = frame.iter().sum();
        assert!(
            chord_energy / total > 0.5,
            "C, E, G should dominate: chord_energy={chord_energy}, total={total}"
        );
    }

    #[test]
    fn test_chord_detection_major() {
        // Pure C major HPCP profile
        let mut hpcp_frame = [0.0_f32; 12];
        hpcp_frame[0] = 0.4; // C
        hpcp_frame[4] = 0.3; // E
        hpcp_frame[7] = 0.3; // G

        let (quality, root, corr) = match_chord(&hpcp_frame).unwrap();
        assert_eq!(root, 0, "Should detect root C");
        assert_eq!(quality, "maj", "Should detect major");
        assert!(corr > 0.9, "Correlation should be high: {corr}");
    }

    #[test]
    fn test_chord_detection_a_minor() {
        let mut hpcp_frame = [0.0_f32; 12];
        hpcp_frame[9] = 0.4; // A
        hpcp_frame[0] = 0.3; // C
        hpcp_frame[4] = 0.3; // E

        let (quality, root, corr) = match_chord(&hpcp_frame).unwrap();
        assert_eq!(root, 9, "Should detect root A");
        assert_eq!(quality, "min", "Should detect minor");
        assert!(corr > 0.9, "Correlation should be high: {corr}");
    }

    #[test]
    fn test_silent_segment_has_no_chord() {
        // Frames 0-3 A minor, 4-9 empty, as digital silence gives.
        let mut hpcp = Array2::<Float>::zeros((12, 10));
        for t in 0..4 {
            hpcp[(9, t)] = 0.4;
            hpcp[(0, t)] = 0.3;
            hpcp[(4, t)] = 0.3;
        }
        assert_eq!(chords_from_beats(hpcp.view(), &[4, 7]), ["Am", "N", "N"]);
        let labels = chords_from_frames(hpcp.view(), 2);
        assert_eq!(labels, ["Am", "Am", "N", "N", "N"]);
        assert_eq!(chord_descriptors(&labels, 1.0).predominant_chord, "Am");
    }

    #[test]
    fn test_dissonance_consonant() {
        // Octave: should be very consonant
        let freqs = [440.0, 880.0];
        let mags = [1.0, 1.0];
        let d = dissonance_from_peaks(&freqs, &mags);
        assert!(d < 0.1, "Octave should be consonant: {d}");
    }

    #[test]
    fn test_dissonance_dissonant() {
        // Minor second: should be dissonant
        let freqs = [440.0, 466.16]; // A4 and A#4
        let mags = [1.0, 1.0];
        let d = dissonance_from_peaks(&freqs, &mags);
        assert!(d > 0.1, "Minor second should be dissonant: {d}");

        // Should be more dissonant than an octave
        let d_octave = dissonance_from_peaks(&[440.0, 880.0], &[1.0, 1.0]);
        assert!(
            d > d_octave * 10.0,
            "Minor second ({d}) should be much more dissonant than octave ({d_octave})"
        );
    }

    #[test]
    fn dissonance_of_a_peak_list_follows_hutchinson_knopoff() {
        // Two equal tones: a1 a2 g / (a1^2 + a2^2) = g / 2, with g = 0.9818 a semitone above A4.
        let equal = dissonance_from_peaks(&[440.0, 466.16], &[1.0, 1.0]);
        assert!((equal - 0.4909).abs() < 1e-3, "{equal}");
        // The level does not matter, the balance of the two tones does.
        let quiet = dissonance_from_peaks(&[440.0, 466.16], &[0.01, 0.01]);
        assert!((quiet - equal).abs() < 1e-5, "{quiet} vs {equal}");
        let faint = dissonance_from_peaks(&[440.0, 466.16], &[1.0, 0.001]);
        assert!(faint < 0.01 * equal, "{faint}");
    }

    #[test]
    fn dissonance_of_a_spectrogram_is_the_limited_mean_of_its_sounding_frames() {
        let freqs = Array1::from_shape_fn(2049, |i| i as Float * 22050.0 / 4096.0);
        let spectrum = |bins: &[usize], power: Float| {
            let mut column = Array1::<Float>::zeros(2049);
            for &b in bins {
                column[b] = power;
            }
            column
        };
        // Smooth loud frames, then rough ones 70 dB below them.
        let mut power = Array2::<Float>::zeros((2049, 6));
        for t in 0..6 {
            let column = if t < 3 {
                spectrum(&[82, 164], 1.0)
            } else {
                spectrum(&[82, 87], 1e-7)
            };
            power.column_mut(t).assign(&column);
        }
        assert_eq!(dissonance(power.view(), freqs.view(), 0.0, 50), 0.0);

        // Fifty equal peaks three bins apart exceed 1 before the limit.
        let bins: Vec<usize> = (0..50).map(|k| 100 + 3 * k).collect();
        let dense = spectrum(&bins, 1.0).insert_axis(ndarray::Axis(1));
        assert_eq!(dissonance(dense.view(), freqs.view(), 0.0, 50), 1.0);
    }

    #[test]
    fn test_dissonance_single_peak() {
        let d = dissonance_from_peaks(&[440.0], &[1.0]);
        assert_eq!(d, 0.0, "Single peak has no dissonance");
    }

    #[test]
    fn test_chord_descriptors() {
        let chords = vec![
            "C".to_string(),
            "C".to_string(),
            "Am".to_string(),
            "F".to_string(),
            "G".to_string(),
            "C".to_string(),
        ];
        let desc = chord_descriptors(&chords, 10.0);
        assert_eq!(desc.predominant_chord, "C");
        assert_eq!(desc.n_unique, 4);
        assert!((desc.change_rate - 0.4).abs() < 0.01); // 4 changes in 10s
    }

    #[test]
    fn test_chord_descriptors_tie_is_independent_of_sequence_order() {
        let permutations = [
            ["Gm", "A", "G#m", "Gm", "A", "G#m"],
            ["G#m", "Gm", "A", "G#m", "Gm", "A"],
            ["A", "G#m", "Gm", "A", "G#m", "Gm"],
        ];

        for sequence in permutations {
            let chords = sequence.into_iter().map(String::from).collect::<Vec<_>>();
            let desc = chord_descriptors(&chords, 6.0);
            assert_eq!(desc.predominant_chord, "A", "sequence: {sequence:?}");
        }
    }

    #[test]
    fn test_chord_descriptors_empty() {
        let desc = chord_descriptors(&[], 10.0);
        assert_eq!(desc.predominant_chord, "N");
        assert_eq!(desc.change_rate, 0.0);
        assert_eq!(desc.n_unique, 0);
    }

    #[test]
    fn test_chords_from_frames() {
        let n_bins = 12;
        let n_frames = 20;
        let mut hpcp_data = Array2::<Float>::zeros((n_bins, n_frames));
        // Set C major profile for all frames
        for t in 0..n_frames {
            hpcp_data[(0, t)] = 0.4;
            hpcp_data[(4, t)] = 0.3;
            hpcp_data[(7, t)] = 0.3;
        }
        let chords = chords_from_frames(hpcp_data.view(), 5);
        assert_eq!(chords.len(), 4); // 20 frames / 5 = 4 segments
        for chord in &chords {
            assert_eq!(chord, "C");
        }
    }

    #[test]
    fn test_hpcp_and_dissonance_combined() {
        // Verify that the combined function produces the same results
        let sr = 22050.0;
        let n_fft = 4096;
        let n_bins = n_fft / 2 + 1;
        let freqs = Array1::from_shape_fn(n_bins, |i| i as Float * sr / n_fft as Float);

        // Simple spectrum with a few peaks
        let mut power = Array2::<Float>::zeros((n_bins, 3));
        let c_bin = (261.63 / sr * n_fft as Float).round() as usize;
        let e_bin = (329.63 / sr * n_fft as Float).round() as usize;
        let g_bin = (392.00 / sr * n_fft as Float).round() as usize;
        for t in 0..3 {
            power[(c_bin, t)] = 1.0;
            power[(e_bin, t)] = 0.8;
            power[(g_bin, t)] = 0.6;
        }

        let (hpcp_result, diss) =
            hpcp_and_dissonance(power.view(), freqs.view(), 4, 40.0, 5000.0, 0.0, 50);

        assert_eq!(hpcp_result.shape(), &[12, 3]);
        // C major chord components should be relatively consonant
        assert!(
            diss < 0.5,
            "C major chord should not be highly dissonant: {diss}"
        );
    }

    #[test]
    fn test_chord_events_merge_and_cover() {
        let chords: Vec<String> = ["Am", "Am", "C", "C", "C", "G"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        // beats[0] > 0 and last beat < n_frames → boundaries = [0] + beats + [n_frames]
        let beats = vec![10, 20, 30, 40, 50];
        let n_frames = 60;
        let (sr_f, hop) = (22050.0, 512);
        let dur = 2.0;
        let events = chord_events_from_labels(&chords, &beats, n_frames, sr_f, hop, dur);
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].label, "Am");
        assert_eq!(events[1].label, "C");
        assert_eq!(events[2].label, "G");
        // Contiguous, covering [0, dur]
        assert_eq!(events[0].start_sec, 0.0);
        assert_eq!(events[2].end_sec, dur);
        for w in events.windows(2) {
            assert!(
                (w[0].end_sec - w[1].start_sec).abs() < 1e-9,
                "not contiguous"
            );
        }
        // Merge boundary: Am ends where C starts = boundary frame 20
        let expect = 20.0 * hop as Float / sr_f;
        assert!((events[0].end_sec - expect).abs() < 1e-9);
    }

    #[test]
    fn test_chord_events_populated_with_sequence() {
        let y = sine(440.0, 22050, 2.0);
        let config = AnalysisConfig {
            mode: AnalysisMode::Compact,
            features: Some(["chords"].iter().map(|s| s.to_string()).collect()),
            ..Default::default()
        };
        let result = analyze_signal(y.view(), 22050, &config).unwrap();
        let seq = result.chord_sequence.expect("chord_sequence requested");
        let events = result
            .chord_events
            .expect("chord_events mirror chord_sequence");
        if seq.is_empty() {
            assert!(events.is_empty());
            return;
        }
        // Events are the run-length merge of the sequence.
        let mut merged: Vec<&String> = Vec::new();
        for label in &seq {
            if merged.last() != Some(&label) {
                merged.push(label);
            }
        }
        let labels: Vec<&String> = events.iter().map(|e| &e.label).collect();
        assert_eq!(labels, merged);
        // Spans are monotone, contiguous, and cover [0, duration].
        assert_eq!(events[0].start_sec, 0.0);
        assert!((events.last().unwrap().end_sec - result.duration_sec).abs() < 1e-6);
        for e in &events {
            assert!(e.end_sec > e.start_sec, "empty span {:?}", e);
        }
        for w in events.windows(2) {
            assert!((w[0].end_sec - w[1].start_sec).abs() < 1e-9);
        }
    }
}
