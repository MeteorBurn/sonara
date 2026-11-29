//! The fused pass: one FFT pass over the mono signal computes the per-frame values of every
//! requested feature, then the track-level values are aggregated and `TrackAnalysis` is
//! assembled.

use std::cell::RefCell;

use ndarray::{s, Array1, Array2};
use rayon::prelude::*;

use super::config::AnalysisConfig;
use super::input::ChannelMeasures;
use super::track_analysis::{AnalysisProvenance, TrackAnalysis, ANALYSIS_SCHEMA_VERSION};
use crate::core::{convert, fft, spectrum};
use crate::dsp::windows;
use crate::error::{Result, SonaraError};
use crate::feature::aggression::{
    self as aggression_dsp, aggression_evenly_sample, aggression_grid_regularity,
    aggression_quantile, aggression_quantile_sorted, aggression_sorted,
};
use crate::feature::frame_stats::{
    series_delta_mean, series_std, sorted_iqr, sorted_quantile, sorted_series,
};
use crate::feature::hpss::{hpss_kernel, hpss_median, HpssStream};
use crate::feature::rhythm_levels::rhythm_levels;
use crate::feature::silence::silence_offsets;
use crate::feature::spectral_shape::{
    spectral_shape_decrease, spectral_shape_moments, spectral_shape_octave_bands,
    spectral_shape_slope,
};
use crate::feature::spectral_texture::{
    spectral_texture_flux, spectral_texture_frame, spectral_texture_irregularity,
};
use crate::feature::tuning::{tuning_frame, TUNING_MIN_CONFIDENCE, TUNING_SHORT_BAR};
use crate::feature::zero_crossing::frame_zero_crossing_rates;
use crate::filters;
use crate::perceptual;
use crate::tonal::chord_events_from_labels;
use crate::types::*;
use crate::util::utils;
use crate::vocal::vocalness_heuristic_v2;

/// Minimum number of frames to justify rayon thread overhead.
pub(crate) const PARALLEL_THRESHOLD: usize = 32;

/// Frames computed (in parallel) and scattered per batch in the fused pass;
/// bounds the per-frame results, incl. `spectral_texture`'s normalized
/// spectra, held at once.
pub(crate) const FRAME_CHUNK: usize = 512;

/// STFT hop length (samples) used by the main analysis pass. All frame-index
/// fields on [`TrackAnalysis`] (`beats`, `onset_frames`, `downbeats`) convert
/// to time as `frame * HOP_LENGTH / sample_rate`.
pub(crate) const HOP_LENGTH: usize = 512;

/// Number of spectral contrast bands.
pub(crate) const N_CONTRAST_BANDS: usize = 6;
/// Number of MFCC coefficients.
pub(crate) const N_MFCC: usize = 13;
/// Dynamic range kept in the log-mel matrix below its loudest cell, in dB.
const MEL_TOP_DB: Float = 80.0;
/// Number of HPCP harmonics.
const N_HPCP_HARMONICS: usize = 4;
/// Max spectral peaks for HPCP/dissonance.
const MAX_PEAKS: usize = 50;

/// Cached mel filterbank, sparse chroma, DCT matrix, and analysis constants.
struct AnalysisCache {
    key: (u32, usize, usize), // (sr, n_fft, n_mels)
    sparse_mel: Vec<(usize, Vec<Float>)>,
    sparse_chroma: Vec<(usize, Vec<Float>)>,
    freqs: Array1<Float>,
    win_padded: Array1<Float>,
    /// Pre-computed DCT-II matrix (n_mfcc, n_mels) for fast MFCC.
    dct_matrix: Array2<Float>,
    /// Spectral contrast band boundaries (bin indices).
    contrast_bands: Vec<(usize, usize)>,
    /// HPCP harmonic weights: 1/(h+1).
    harmonic_weights: [Float; N_HPCP_HARMONICS],
}

thread_local! {
    static ANALYSIS_CACHE: RefCell<Option<AnalysisCache>> = const { RefCell::new(None) };
}

thread_local! {
    // A canonical aggression pass commonly alternates between the caller's
    // rate and 22.05 kHz. Keep the established primary-cache hot path and one
    // secondary entry so neither table is rebuilt per track.
    static SECONDARY_ANALYSIS_CACHE: RefCell<Option<AnalysisCache>> = const { RefCell::new(None) };
}

#[cfg(feature = "bench-internals")]
thread_local! {
    // Armed by `analyze_file_with_rhythm_envelopes`: the fused pass on this
    // thread leaves its rhythm envelopes here for the bench runner.
    pub(crate) static RHYTHM_CAPTURE: RefCell<Option<Option<crate::onset::RhythmEnvelopes>>> =
        const { RefCell::new(None) };
}

#[cfg(feature = "bench-internals")]
fn capture_rhythm_envelopes(envelopes: &crate::onset::RhythmEnvelopes) {
    RHYTHM_CAPTURE.with(|slot| {
        if let Some(captured) = slot.borrow_mut().as_mut() {
            *captured = Some(envelopes.clone());
        }
    });
}

/// Per-frame results from the fused FFT pass.
struct FrameResult {
    mel_col: Vec<Float>,
    centroid: Float,
    rms: Float,
    bandwidth: Float,
    rolloff: Float,
    flatness: Float,
    chroma_col: [Float; 12],
    // Fused tonal + contrast (only populated when extended)
    contrast_bands: [Float; N_CONTRAST_BANDS + 1],
    hpcp_col: [Float; 12],
    dissonance: Float,
    /// Skewness, excess kurtosis, slope, decrease; `None` where undefined.
    spectral_shape: [Option<f64>; 4],
    /// Crest, entropy, irregularity; `None` where undefined.
    spectral_texture: [Option<f64>; 3],
    /// Normalized spectrum for the flux; `None` when silent or unwanted.
    texture_norm: Option<Vec<Float>>,
    /// Tuning vote `[re, im, wsum]`; zeros when unwanted.
    tuning: [f64; 3],
    /// `(|X|, its median over frequency)` for `hpss`; `None` when unwanted.
    hpss: Option<(Vec<Float>, Vec<Float>)>,
    aggression_crest_db: Float,
    aggression_high_energy_ratio: Float,
    aggression_high_flatness: Float,
    aggression_peak_ratio: Float,
}

// ============================================================
// Core implementation
// ============================================================

pub(crate) fn analyze_signal_inner(
    y: ndarray::ArrayView1<Float>,
    sr: u32,
    extended: bool,
    zero_crossing_rate: Float,
    config: &AnalysisConfig,
    frame_chunk: usize,
    measured: ChannelMeasures,
) -> Result<TrackAnalysis> {
    let wants_aggression = config.needs_aggression();

    let sr_f = sr as Float;
    let n_fft = 2048;
    let hop_length = HOP_LENGTH;
    let n_mels = 128;
    let n_bins = n_fft / 2 + 1;

    let duration_sec = y.len() as Float / sr_f;

    // ================================================================
    // SETUP: mel filterbank, window, padding (cached across calls)
    // ================================================================

    let cache_key = (sr, n_fft, n_mels);

    let cache_data = ANALYSIS_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(ref c) = *cache {
            if c.key == cache_key {
                return (
                    c.sparse_mel.clone(),
                    c.sparse_chroma.clone(),
                    c.freqs.clone(),
                    c.win_padded.clone(),
                    c.dct_matrix.clone(),
                    c.contrast_bands.clone(),
                    c.harmonic_weights,
                );
            }
        }
        if let Some(data) = SECONDARY_ANALYSIS_CACHE.with(|secondary| {
            let secondary = secondary.borrow();
            secondary.as_ref().filter(|c| c.key == cache_key).map(|c| {
                (
                    c.sparse_mel.clone(),
                    c.sparse_chroma.clone(),
                    c.freqs.clone(),
                    c.win_padded.clone(),
                    c.dct_matrix.clone(),
                    c.contrast_bands.clone(),
                    c.harmonic_weights,
                )
            })
        }) {
            return data;
        }
        let mel_fb = filters::mel(sr_f, n_fft, n_mels, 0.0, sr_f / 2.0, false, "slaney");
        let sparse_mel: Vec<(usize, Vec<Float>)> = (0..n_mels)
            .map(|m| {
                let row = mel_fb.row(m);
                let first = row.iter().position(|&v| v > 0.0).unwrap_or(0);
                let last = row.iter().rposition(|&v| v > 0.0).unwrap_or(0);
                if first > last {
                    (0, vec![])
                } else {
                    (first, row.slice(s![first..=last]).to_vec())
                }
            })
            .collect();
        let f = convert::fft_frequencies(sr_f, n_fft);
        let win = windows::get_window(&WindowSpec::Named("hann".into()), n_fft, true)
            .expect("hann window");
        let wp = utils::pad_center(win.view(), n_fft).expect("pad_center");

        // Sparse chroma filterbank
        let cfb = filters::chroma(sr_f, n_fft, 12, 0.0);
        let sparse_chroma: Vec<(usize, Vec<Float>)> = (0..12)
            .map(|c| {
                let row = cfb.row(c);
                let first = row.iter().position(|&v| v > 0.0).unwrap_or(0);
                let last = row.iter().rposition(|&v| v > 0.0).unwrap_or(0);
                if first > last {
                    (0, vec![])
                } else {
                    (first, row.slice(s![first..=last]).to_vec())
                }
            })
            .collect();

        // Pre-computed DCT-II matrix (n_mfcc × n_mels)
        let dct_matrix = Array2::from_shape_fn((N_MFCC, n_mels), |(k, m)| {
            let norm = if k == 0 {
                (1.0 / n_mels as Float).sqrt()
            } else {
                (2.0 / n_mels as Float).sqrt()
            };
            norm * (std::f32::consts::PI * k as Float * (2 * m + 1) as Float
                / (2.0 * n_mels as Float))
                .cos()
        });

        // Spectral contrast band bin boundaries
        let fmin: Float = 200.0;
        let fmax = sr_f / 2.0;
        let freqs_slice = f.as_slice().unwrap();
        let mut band_edges = vec![fmin];
        for i in 1..=N_CONTRAST_BANDS {
            band_edges.push(fmin * (fmax / fmin).powf(i as Float / N_CONTRAST_BANDS as Float));
        }
        let contrast_bands: Vec<(usize, usize)> = (0..N_CONTRAST_BANDS)
            .map(|b| {
                let lo = band_edges[b];
                let hi = band_edges[b + 1];
                let start = freqs_slice.iter().position(|&freq| freq >= lo).unwrap_or(0);
                let end = freqs_slice
                    .iter()
                    .position(|&freq| freq >= hi)
                    .unwrap_or(n_bins);
                (start, end)
            })
            .collect();

        let harmonic_weights: [Float; N_HPCP_HARMONICS] =
            std::array::from_fn(|h| 1.0 / (h as Float + 1.0));

        let entry = AnalysisCache {
            key: cache_key,
            sparse_mel: sparse_mel.clone(),
            sparse_chroma: sparse_chroma.clone(),
            freqs: f.clone(),
            win_padded: wp.clone(),
            dct_matrix: dct_matrix.clone(),
            contrast_bands: contrast_bands.clone(),
            harmonic_weights,
        };
        if cache.is_some() {
            SECONDARY_ANALYSIS_CACHE.with(|secondary| {
                *secondary.borrow_mut() = Some(entry);
            });
        } else {
            *cache = Some(entry);
        }

        (
            sparse_mel,
            sparse_chroma,
            f,
            wp,
            dct_matrix,
            contrast_bands,
            harmonic_weights,
        )
    });
    let (
        sparse_mel,
        sparse_chroma,
        freqs,
        win_padded,
        dct_matrix,
        contrast_bands,
        harmonic_weights,
    ) = cache_data;

    let pad = n_fft / 2;
    let mut y_padded = Array1::<Float>::zeros(y.len() + 2 * pad);
    y_padded.slice_mut(s![pad..pad + y.len()]).assign(&y);
    let n = y_padded.len();
    if n < n_fft {
        return Err(SonaraError::InsufficientData {
            needed: n_fft,
            got: n,
        });
    }
    let y_raw = y_padded.as_slice().unwrap();
    let win_raw = win_padded.as_slice().unwrap();

    // ================================================================
    // SINGLE PASS: FFT → mel + centroid + rms + (extended features)
    // Also computes chroma via proper filterbank and stores power spectrum
    // All extended features are fused into this single FFT pass.
    // ================================================================

    let n_frames = 1 + (n - n_fft) / hop_length;
    let mut mel_spec = Array2::<Float>::zeros((n_mels, n_frames));
    let mut centroids = Array1::<Float>::zeros(n_frames);
    let mut rms_frames = Array1::<Float>::zeros(n_frames);
    let mut bandwidths = if extended {
        Array1::<Float>::zeros(n_frames)
    } else {
        Array1::zeros(0)
    };
    let mut rolloffs = if extended {
        Array1::<Float>::zeros(n_frames)
    } else {
        Array1::zeros(0)
    };
    let mut flatnesses = if extended {
        Array1::<Float>::zeros(n_frames)
    } else {
        Array1::zeros(0)
    };
    let mut chroma_raw = if extended {
        Array2::<Float>::zeros((12, n_frames))
    } else {
        Array2::zeros((0, 0))
    };
    // Per-frame contrast, for `spectral_contrast_mean` and `spectral_contrast_std`.
    let mut contrast_frames = if extended {
        Array2::<Float>::zeros((N_CONTRAST_BANDS + 1, n_frames))
    } else {
        Array2::zeros((0, 0))
    };
    // Fused HPCP (accumulated per-frame, normalized+averaged post-loop)
    let mut hpcp_raw = if extended {
        Array2::<Float>::zeros((12, n_frames))
    } else {
        Array2::zeros((0, 0))
    };
    // Fused contrast + dissonance accumulators
    let mut aggression_crest_db = wants_aggression.then(|| vec![0.0; n_frames]);
    let mut aggression_dissonance = wants_aggression.then(|| vec![0.0; n_frames]);
    let mut aggression_high_energy_ratio = wants_aggression.then(|| vec![0.0; n_frames]);
    let mut aggression_high_flatness = wants_aggression.then(|| vec![0.0; n_frames]);
    let mut aggression_peak_ratio = wants_aggression.then(|| vec![0.0; n_frames]);

    let wants_spectral_shape = extended && config.wants("spectral_shape");
    let shape_bands = if wants_spectral_shape {
        spectral_shape_octave_bands(sr, n_fft, n_bins)
    } else {
        Vec::new()
    };
    let mut shape_sum = [0.0_f64; 4];
    let mut shape_count = [0_usize; 4];

    let wants_spectral_texture = extended && config.wants("spectral_texture");
    // Flux, crest, entropy, irregularity: sum and count of defined frames.
    let mut texture_sum = [0.0_f64; 4];
    let mut texture_count = [0_usize; 4];
    let mut flux_sq_sum = 0.0_f64;
    // Previous frame's normalized spectrum, carried across chunks.
    let mut texture_prev: Option<Vec<Float>> = None;

    // Not gated on `extended`: it only reads the magnitude column.
    let wants_tuning = config.wants("tuning");
    // Σ re, Σ im, Σ weight of the frame votes, and how many frames voted.
    let mut tuning_sum = [0.0_f64; 3];
    let mut tuning_frames = 0_usize;

    // Opt-in and not gated on `extended`: it reads the magnitude column.
    let wants_hpss = config.wants("hpss");
    let (hpss_frames, hpss_bins) = hpss_kernel(sr, n_fft, hop_length);
    let mut hpss_stream = wants_hpss.then(|| HpssStream::new(n_bins, n_frames, hpss_frames));

    let freqs_raw = freqs.as_slice().unwrap();
    let roll_percent: Float = 0.85;
    let contrast_quantile: Float = 0.02;
    let c_ref: Float = 261.6256; // C4 reference for HPCP

    // Sethares (1998) dissonance model constants
    let diss_b1: Float = 3.5144;
    let diss_b2: Float = 5.7564;
    let diss_d_max: Float = 0.24;
    let diss_s1: Float = 0.0207;
    let diss_s2: Float = 18.96;

    let compute_frame = |t: usize| -> FrameResult {
        let start = t * hop_length;
        let mut fft_in = vec![0.0_f32; n_fft];
        for i in 0..n_fft {
            fft_in[i] = y_raw[start + i] * win_raw[i];
        }
        let mut fft_out = vec![num_complex::Complex::new(0.0, 0.0); n_bins];
        fft::rfft(&mut fft_in, &mut fft_out).expect("FFT failed");

        // Compute power and magnitude ONCE
        let mut power_col = vec![0.0_f32; n_bins];
        let mut mag_col = vec![0.0_f32; n_bins];
        let mut cent_num = 0.0_f32;
        let mut cent_den = 0.0_f32;

        for i in 0..n_bins {
            let pwr = fft_out[i].norm_sqr();
            let mag = pwr.sqrt();
            power_col[i] = pwr;
            mag_col[i] = mag;
            cent_num += freqs_raw[i] * mag;
            cent_den += mag;
        }

        let centroid = if cent_den > 0.0 {
            cent_num / cent_den
        } else {
            0.0
        };

        // RMS from time-domain
        let mut sum_sq = 0.0_f32;
        for i in 0..n_fft {
            sum_sq += y_raw[start + i] * y_raw[start + i];
        }
        let rms = (sum_sq / n_fft as Float).sqrt();

        let aggression_crest_db = if wants_aggression {
            const EPS: Float = 1.0e-12;
            let peak = y_raw[start..start + n_fft]
                .iter()
                .copied()
                .map(Float::abs)
                .fold(0.0, Float::max);
            20.0 * ((peak + EPS) / (rms + EPS)).log10()
        } else {
            0.0
        };
        let mut aggression_high_energy_ratio = 0.0;
        let mut aggression_high_flatness = 0.0;
        let mut aggression_peak_ratio = 0.0;

        let (bandwidth, rolloff, flatness) = if extended {
            // Bandwidth — reuse mag_col
            let bw = if cent_den > 0.0 {
                let mut bw_num = 0.0_f32;
                for i in 0..n_bins {
                    let dev = freqs_raw[i] - centroid;
                    bw_num += mag_col[i] * dev * dev;
                }
                (bw_num / cent_den).sqrt()
            } else {
                0.0
            };

            // Rolloff — reuse mag_col
            let threshold = roll_percent * cent_den; // cent_den == sum of mag
            let mut cumsum = 0.0_f32;
            let mut ro = 0.0_f32;
            for i in 0..n_bins {
                cumsum += mag_col[i];
                if cumsum >= threshold {
                    ro = freqs_raw[i];
                    break;
                }
            }

            // Flatness — on power_col directly
            let amin: Float = 1e-10;
            let mut log_sum = 0.0_f32;
            let mut arith_sum = 0.0_f32;
            let mut aggression_total = 0.0_f32;
            let mut aggression_high_total = 0.0_f32;
            let mut aggression_high_log_sum = 0.0_f32;
            let mut aggression_high_arith_sum = 0.0_f32;
            let mut aggression_high_count = 0_usize;
            let mut aggression_strongest = [0.0_f32; 8];
            if wants_aggression {
                for i in 0..n_bins {
                    let v = power_col[i].max(amin);
                    let log_v = v.ln();
                    log_sum += log_v;
                    arith_sum += v;
                    let power = power_col[i];
                    aggression_total += power;
                    if freqs_raw[i] >= 4_000.0 {
                        aggression_high_total += power;
                        aggression_high_log_sum += log_v;
                        aggression_high_arith_sum += v;
                        aggression_high_count += 1;
                    }
                    if power > aggression_strongest[0] {
                        aggression_strongest[0] = power;
                        aggression_strongest.sort_by(Float::total_cmp);
                    }
                }
            }
            if !wants_aggression {
                for &power in power_col.iter().take(n_bins) {
                    let v = power.max(amin);
                    log_sum += v.ln();
                    arith_sum += v;
                }
            }
            let geo_mean = (log_sum / n_bins as Float).exp();
            let arith_mean = arith_sum / n_bins as Float;
            let fl = if arith_mean > 0.0 {
                geo_mean / arith_mean
            } else {
                0.0
            };
            if wants_aggression {
                const EPS: Float = 1.0e-12;
                let high_mean = aggression_high_arith_sum / aggression_high_count.max(1) as Float;
                aggression_high_energy_ratio = aggression_high_total / (aggression_total + EPS);
                aggression_high_flatness = if high_mean > 0.0 {
                    (aggression_high_log_sum / aggression_high_count.max(1) as Float).exp()
                        / high_mean
                } else {
                    0.0
                };
                aggression_peak_ratio =
                    aggression_strongest.iter().sum::<Float>() / (aggression_total + EPS);
            }

            (bw, ro, fl)
        } else {
            (0.0, 0.0, 0.0)
        };

        let spectral_shape = if wants_spectral_shape {
            let (skewness, kurtosis) =
                spectral_shape_moments(&mag_col, freqs_raw, centroid, cent_den, bandwidth).unzip();
            [
                skewness,
                kurtosis,
                spectral_shape_slope(&power_col, &shape_bands),
                spectral_shape_decrease(&mag_col),
            ]
        } else {
            [None; 4]
        };

        let mut spectral_texture = [None; 3];
        let texture_norm = if wants_spectral_texture {
            spectral_texture_frame(&mag_col, cent_den).map(|f| {
                spectral_texture[0] = Some(f.crest);
                spectral_texture[1] = Some(f.entropy);
                f.p
            })
        } else {
            None
        };

        let tuning = if wants_tuning {
            tuning_frame(&mag_col, sr, n_fft)
        } else {
            [0.0; 3]
        };

        // Sparse mel projection
        let mel_col: Vec<Float> = sparse_mel
            .iter()
            .map(|(start_bin, weights)| {
                let mut sum = 0.0;
                for (k, &w) in weights.iter().enumerate() {
                    sum += w * power_col[start_bin + k];
                }
                sum
            })
            .collect();

        // Sparse chroma projection
        let mut chroma_col = [0.0_f32; 12];
        if extended {
            for (c, (sb, weights)) in sparse_chroma.iter().enumerate() {
                let mut sum = 0.0;
                for (k, &w) in weights.iter().enumerate() {
                    sum += w * power_col[sb + k];
                }
                chroma_col[c] = sum;
            }
        }

        // --- Fused spectral contrast (inline, using mag_col) ---
        let mut contrast_bands_out = [0.0_f32; N_CONTRAST_BANDS + 1];
        if extended {
            for (b, &(sb, eb)) in contrast_bands.iter().enumerate() {
                if sb >= eb {
                    continue;
                }
                let bn = eb - sb;
                // Collect magnitudes for this band into a small buffer
                let mut band_vals: Vec<Float> = (sb..eb).map(|f| mag_col[f].max(1e-10)).collect();
                // Partial sort: O(n) instead of O(n log n)
                let q_idx = ((bn as Float * contrast_quantile) as usize).min(bn - 1);
                band_vals.select_nth_unstable_by(q_idx, Float::total_cmp);
                let valley = band_vals[q_idx];
                let peak_idx = (bn - 1).saturating_sub(q_idx);
                band_vals.select_nth_unstable_by(peak_idx, Float::total_cmp);
                let peak = band_vals[peak_idx];
                contrast_bands_out[b] = peak.log10() - valley.log10();
            }
            let mean_mag = cent_den / n_bins as Float; // cent_den = sum of mag
            contrast_bands_out[N_CONTRAST_BANDS] = mean_mag.max(1e-10).log10();
        }

        // --- Fused HPCP + dissonance (inline, sharing peak detection) ---
        let mut hpcp_col = [0.0_f32; 12];
        let mut frame_diss = 0.0_f32;
        if extended {
            // Spectral peak detection with parabolic interpolation.
            // Collect ALL peaks, then keep top MAX_PEAKS by magnitude
            // (matches standalone tonal::detect_spectral_peaks behavior).
            let mut all_peaks_freq = Vec::new();
            let mut all_peaks_mag = Vec::new();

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

                all_peaks_freq.push(freq);
                all_peaks_mag.push(mag);
            }

            // Sort by magnitude descending, keep top MAX_PEAKS
            let mut indices: Vec<usize> = (0..all_peaks_freq.len()).collect();
            indices.sort_unstable_by(|&a, &b| all_peaks_mag[b].total_cmp(&all_peaks_mag[a]));
            indices.truncate(MAX_PEAKS);
            let n_peaks = indices.len();

            let peaks_freq: Vec<Float> = indices.iter().map(|&i| all_peaks_freq[i]).collect();
            let peaks_mag: Vec<Float> = indices.iter().map(|&i| all_peaks_mag[i]).collect();

            if wants_spectral_texture {
                spectral_texture[2] = spectral_texture_irregularity(&peaks_freq, &peaks_mag);
            }

            // HPCP from peaks
            for p in 0..n_peaks {
                let pmag_sq = peaks_mag[p] * peaks_mag[p];
                for h in 0..N_HPCP_HARMONICS {
                    let freq = peaks_freq[p] / (h as Float + 1.0);
                    if freq < 20.0 {
                        continue;
                    }
                    let semitones = 12.0 * (freq / c_ref).log2();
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

            // Dissonance from same peaks (Sethares 1998)
            if n_peaks >= 2 {
                let mut diss_sum = 0.0_f32;
                let mut weight_sum = 0.0_f32;
                for i in 0..n_peaks {
                    for j in (i + 1)..n_peaks {
                        let f_min = peaks_freq[i].min(peaks_freq[j]);
                        let f_diff = (peaks_freq[i] - peaks_freq[j]).abs();
                        let s = diss_d_max / (diss_s1 * f_min + diss_s2);
                        let d = (-diss_b1 * s * f_diff).exp() - (-diss_b2 * s * f_diff).exp();
                        let d = d.max(0.0);
                        let w = peaks_mag[i] * peaks_mag[j];
                        diss_sum += w * d;
                        weight_sum += w;
                    }
                }
                if weight_sum > 0.0 {
                    frame_diss = (diss_sum / weight_sum).clamp(0.0, 1.0);
                }
            }
        }

        FrameResult {
            mel_col,
            centroid,
            rms,
            bandwidth,
            rolloff,
            flatness,
            chroma_col,
            contrast_bands: contrast_bands_out,
            hpcp_col,
            dissonance: frame_diss,
            spectral_shape,
            spectral_texture,
            texture_norm,
            tuning,
            // The median over frequency needs only this frame, so it runs here.
            hpss: wants_hpss.then(|| {
                let percussive = hpss_median(&mag_col, hpss_bins);
                (mag_col, percussive)
            }),
            aggression_crest_db,
            aggression_high_energy_ratio,
            aggression_high_flatness,
            aggression_peak_ratio,
        }
    };

    // Scatter frame results into arrays, in frame order. Accumulators run
    // across chunks so every sum adds in the same order as one pass.
    let mut dissonance_acc = 0.0_f32;
    let mut scatter_results = |base: usize,
                               frame_results: Vec<FrameResult>,
                               fluxes: Vec<Option<f64>>| {
        let d_acc = &mut dissonance_acc;

        for (i, fr) in frame_results.into_iter().enumerate() {
            let t = base + i;
            centroids[t] = fr.centroid;
            rms_frames[t] = fr.rms;
            if extended {
                bandwidths[t] = fr.bandwidth;
                rolloffs[t] = fr.rolloff;
                flatnesses[t] = fr.flatness;
                for c in 0..12 {
                    chroma_raw[(c, t)] = fr.chroma_col[c];
                }
                for b in 0..N_CONTRAST_BANDS + 1 {
                    contrast_frames[(b, t)] = fr.contrast_bands[b];
                }
                for c in 0..12 {
                    hpcp_raw[(c, t)] = fr.hpcp_col[c];
                }
                *d_acc += fr.dissonance;
            }
            for (i, v) in fr.spectral_shape.into_iter().enumerate() {
                if let Some(v) = v {
                    shape_sum[i] += v;
                    shape_count[i] += 1;
                }
            }
            if wants_spectral_texture {
                if let Some(flux) = fluxes[i] {
                    texture_sum[0] += flux;
                    flux_sq_sum += flux * flux;
                    texture_count[0] += 1;
                }
                for (i, v) in fr.spectral_texture.into_iter().enumerate() {
                    if let Some(v) = v {
                        texture_sum[i + 1] += v;
                        texture_count[i + 1] += 1;
                    }
                }
            }
            tuning_frames += (fr.tuning[2] > 0.0) as usize;
            for (sum, v) in tuning_sum.iter_mut().zip(fr.tuning) {
                *sum += v;
            }
            if wants_aggression {
                aggression_crest_db.as_mut().unwrap()[t] = fr.aggression_crest_db;
                aggression_dissonance.as_mut().unwrap()[t] = fr.dissonance;
                aggression_high_energy_ratio.as_mut().unwrap()[t] = fr.aggression_high_energy_ratio;
                aggression_high_flatness.as_mut().unwrap()[t] = fr.aggression_high_flatness;
                aggression_peak_ratio.as_mut().unwrap()[t] = fr.aggression_peak_ratio;
            }
            for (m, val) in fr.mel_col.into_iter().enumerate() {
                mel_spec[(m, t)] = val;
            }
        }
    };

    // Bounded chunks keep at most `frame_chunk` frame results (and their
    // normalized spectra) alive at once.
    let frame_chunk = frame_chunk.max(1);
    let mut base = 0;
    while base < n_frames {
        let end = base.saturating_add(frame_chunk).min(n_frames);
        let mut frame_results: Vec<FrameResult> = if n_frames >= PARALLEL_THRESHOLD {
            (base..end)
                .into_par_iter()
                .map(&compute_frame)
                .collect()
        } else {
            (base..end).map(&compute_frame).collect()
        };
        // The median over time looks ahead: the stream holds each frame back
        // until its window is complete, across chunks and at the track's end.
        if let Some(stream) = hpss_stream.as_mut() {
            let columns = frame_results.iter_mut().filter_map(|f| f.hpss.take());
            stream.push(columns, n_frames >= PARALLEL_THRESHOLD);
        }
        // Flux pairs each frame with its predecessor (the previous chunk's last
        // frame for the first one); computed in parallel, summed in frame order.
        let fluxes: Vec<Option<f64>> = if wants_spectral_texture {
            let flux_at = |i: usize| {
                let prev = match i {
                    0 => texture_prev.as_deref(),
                    _ => frame_results[i - 1].texture_norm.as_deref(),
                };
                Some(spectral_texture_flux(
                    prev?,
                    frame_results[i].texture_norm.as_deref()?,
                ))
            };
            let fluxes = if n_frames >= PARALLEL_THRESHOLD {
                (0..frame_results.len())
                    .into_par_iter()
                    .map(flux_at)
                    .collect()
            } else {
                (0..frame_results.len()).map(flux_at).collect()
            };
            texture_prev = frame_results.last().and_then(|f| f.texture_norm.clone());
            fluxes
        } else {
            Vec::new()
        };
        scatter_results(base, frame_results, fluxes);
        base = end;
    }
    let hpss_percussive_ratio = hpss_stream.map(|stream| stream.ratio());

    // ================================================================
    // ONSET STRENGTH from mel spectrogram (no additional FFT)
    // ================================================================

    let s_db = spectrum::power_to_db(mel_spec.view(), 1.0, 1e-10, Some(MEL_TOP_DB));
    // Everything below reads the dB copy: free the power one.
    drop(mel_spec);

    // Mel bands (group 4.1): per-band mean / std of the dB matrix over all
    // frames, plus the lowest value a cell can take: the `power_to_db` clamp
    // (loudest cell − top_db), or its −100 dB power floor when that is higher.
    let (mel_bands_mean, mel_bands_std, mel_bands_floor_db) = if config.wants("mel_bands") {
        let mean: Vec<Float> = s_db
            .rows()
            .into_iter()
            .map(|row| (row.iter().map(|&v| v as f64).sum::<f64>() / n_frames as f64) as Float)
            .collect();
        let std: Vec<Float> = s_db
            .rows()
            .into_iter()
            .map(|row| series_std(row.as_slice().unwrap()))
            .collect();
        let peak = s_db.iter().copied().fold(Float::NEG_INFINITY, Float::max);
        (Some(mean), Some(std), Some((peak - MEL_TOP_DB).max(-100.0)))
    } else {
        (None, None, None)
    };

    // Tempo and its candidates follow the broadband envelope, the beat tracker
    // the mel bins below 3.2 kHz, and downbeats weigh the kick (below 200 Hz)
    // against the snare body (200-800 Hz): one loop feeds all four.
    let rhythm = crate::onset::rhythm_envelopes_from_log_mel(s_db.view(), sr, n_fft, hop_length);
    #[cfg(feature = "bench-internals")]
    capture_rhythm_envelopes(&rhythm);
    let crate::onset::RhythmEnvelopes {
        onset: oenv_padded,
        beat: beat_env_padded,
        low: low_env_padded,
        mid: mid_env_padded,
    } = rhythm;

    // ================================================================
    // BEAT TRACKING + ONSET DETECTION
    // ================================================================

    // The aggression components must not see the caller's range fold (the canonical
    // lane tracks without one), so with a range they also get the range-free beats.
    let want_range_free_beats = wants_aggression && config.bpm_min.is_some();
    // `beat_positions`: the beats at sub-frame precision, for the tempo curve
    // and the grid stability (whole frames quantize both).
    let (tempo_estimate, beats, range_free_beats, beat_positions) =
        crate::beat::beat_track_with_range_free_beats(
            None,
            Some(oenv_padded.view()),
            sr,
            hop_length,
            120.0,
            100.0,
            true,
            config.bpm_min,
            config.bpm_max,
            Some(beat_env_padded.view()),
            want_range_free_beats,
        )?;
    let bpm = tempo_estimate.tempo;
    let bpm_raw = tempo_estimate.tempo_raw;
    let bpm_candidates = tempo_estimate.candidates;

    let onset_frames = crate::onset::onset_detect(
        None,
        Some(oenv_padded.view()),
        sr,
        hop_length,
        false,
        0.07,
        0,
    )?;

    // ================================================================
    // Zero crossings (trivial, time-domain)
    // ================================================================

    let zcr = zero_crossing_rate;

    // ================================================================
    // Loudness (ITU-R BS.1770 / EBU R128), measured on the channels
    // ================================================================

    let ebu = measured.loudness;
    // The absolute gate where the standard gives no value: digital silence or
    // a signal shorter than one 400 ms block.
    let loudness_lufs = ebu
        .integrated_lufs
        .unwrap_or(crate::native_dynamics::ABS_GATE_LUFS as Float);

    // --- loudness ---
    // The rest of the measurement is opt-in (Full mode or `features=["loudness"]`).
    let wants_loudness = config.wants("loudness");
    let loudness_curve = wants_loudness.then_some(ebu.short_term_curve);
    let ebu_opt = |value: Option<Float>| value.filter(|_| wants_loudness);
    // --- end loudness ---

    // `native_dynamics` and `amplitude_envelope` share one pass over the channels.
    let (sample_peak_dbfs, crest_factor_db, crest_factor_frame_mean_db) = match &measured.dynamics {
        Some(d) if config.wants("native_dynamics") => (
            d.sample_peak_dbfs,
            d.crest_factor_db,
            d.crest_factor_frame_mean_db,
        ),
        _ => (None, None, None),
    };
    let wants_envelope = config.wants("amplitude_envelope");
    let amplitude_envelope = measured
        .dynamics
        .filter(|_| wants_envelope)
        .map(|d| d.envelope);
    let stereo = measured.stereo.unwrap_or_default();

    // ================================================================
    // EXTENDED: MFCCs via pre-computed DCT matrix (no per-frame cos())
    // ================================================================

    // Per-coefficient MFCC series (N_MFCC x n_frames) for the frame statistics.
    let mut mfcc_frames: Vec<Vec<Float>> = Vec::new();
    let mfcc_mean = if extended {
        // dct_matrix is (N_MFCC, n_mels), s_db is (n_mels, n_frames)
        // Compute MFCC mean = mean over frames of (dct_matrix @ s_db[:, t])
        let mut mfcc_avg = vec![0.0_f32; N_MFCC];
        mfcc_frames = (0..N_MFCC)
            .map(|_| Vec::with_capacity(n_frames))
            .collect();
        let dct_raw = dct_matrix.as_slice().unwrap();
        for t in 0..n_frames {
            for k in 0..N_MFCC {
                let mut sum = 0.0_f32;
                let row_start = k * n_mels;
                for m in 0..n_mels {
                    sum += dct_raw[row_start + m] * s_db[(m, t)];
                }
                mfcc_avg[k] += sum;
                mfcc_frames[k].push(sum);
            }
        }
        for v in mfcc_avg.iter_mut() {
            *v /= n_frames.max(1) as Float;
        }
        Some(mfcc_avg)
    } else {
        None
    };

    // ================================================================
    // CHROMA: proper filterbank (always, computed in the fused loop)
    // L-inf normalize per frame, then average across frames.
    // ================================================================

    // Per-class normalized chroma series (12 x n_frames) for the frame statistics.
    let mut chroma_frames: Vec<Vec<Float>> = Vec::new();
    let chroma_mean = if extended && n_frames > 0 {
        let mut chroma_avg = vec![0.0_f32; 12];
        chroma_frames = (0..12).map(|_| Vec::with_capacity(n_frames)).collect();
        for t in 0..n_frames {
            let mut frame_chroma = [0.0_f32; 12];
            for c in 0..12 {
                frame_chroma[c] = chroma_raw[(c, t)];
            }
            // L-inf normalize per frame
            let max_val = frame_chroma.iter().copied().fold(0.0_f32, Float::max);
            if max_val > 0.0 {
                for v in frame_chroma.iter_mut() {
                    *v /= max_val;
                }
            }
            for (i, &v) in frame_chroma.iter().enumerate() {
                chroma_avg[i] += v;
                chroma_frames[i].push(v);
            }
        }
        for v in chroma_avg.iter_mut() {
            *v /= n_frames as Float;
        }
        Some(chroma_avg)
    } else {
        None
    };

    // Frames that count for the flatness and contrast statistics: RMS above
    // zero and within 60 dB of the loudest frame (the non-silent rule of
    // `effects::split`, librosa's default `top_db`). Flatness and contrast are
    // undefined on silence (the floors make them 1.0 and 0.0 there) and read
    // the noise floor on near-silence.
    let sounding: Vec<usize> = if extended {
        let floor = rms_frames.iter().copied().fold(0.0_f32, Float::max) * 1e-3;
        (0..n_frames)
            .filter(|&t| rms_frames[t] > 0.0 && rms_frames[t] >= floor)
            .collect()
    } else {
        Vec::new()
    };

    // ================================================================
    // SPECTRAL CONTRAST: aggregated from fused frame loop
    // ================================================================

    let spectral_contrast_mean = if extended && n_frames > 0 {
        Some(
            contrast_frames
                .rows()
                .into_iter()
                .map(|row| {
                    sounding.iter().fold(0.0_f32, |sum, &t| sum + row[t])
                        / sounding.len().max(1) as Float
                })
                .collect::<Vec<Float>>(),
        )
    } else {
        None
    };

    // ================================================================
    // Aggregate results
    // ================================================================

    let rms_mean = rms_frames.iter().sum::<Float>() / rms_frames.len() as Float;
    let rms_max = rms_frames.iter().copied().fold(0.0_f32, Float::max);

    let rms_nonzero: Vec<Float> = rms_frames.iter().copied().filter(|&v| v > 1e-10).collect();
    let dynamic_range_db = if rms_nonzero.len() > 10 {
        let mut sorted = rms_nonzero.clone();
        sorted.sort_by(Float::total_cmp);
        let p5 = sorted[sorted.len() * 5 / 100];
        let p95 = sorted[sorted.len() * 95 / 100];
        if p5 > 0.0 {
            20.0 * (p95 / p5).log10()
        } else {
            0.0
        }
    } else {
        0.0
    };

    let centroid_mean = centroids.iter().sum::<Float>() / centroids.len().max(1) as Float;
    let onset_density = onset_frames.len() as Float / duration_sec;

    // BPM confidence: a trust signal for the range-aligned `bpm` (not a
    // probability). Combines the dominant autocorrelation peak strength, the
    // agreement between `bpm` and the tracked beat rate (folded by one octave),
    // and rhythmic onset density.
    let bpm_confidence = {
        let s1 = bpm_candidates.first().map(|c| c.1).unwrap_or(0.0);
        let strength = s1 / (s1 + 1.2);
        let bpm_beats = if duration_sec > 0.0 {
            60.0 * beats.len() as Float / duration_sec
        } else {
            0.0
        };
        let agree = if bpm > 0.0 && bpm_beats > 0.0 {
            let mut d = (bpm / bpm_beats).log2().abs();
            d = d.min((d - 1.0).abs()); // fold one octave
            (-d / 0.10).exp()
        } else {
            0.0
        };
        let density = (onset_density / 4.0).clamp(0.0, 1.0);
        (0.50 * strength + 0.35 * agree + 0.15 * density).clamp(0.0, 1.0)
    };

    let spectral_bandwidth_mean = if extended {
        Some(bandwidths.iter().sum::<Float>() / bandwidths.len().max(1) as Float)
    } else {
        None
    };

    let spectral_rolloff_mean = if extended {
        Some(rolloffs.iter().sum::<Float>() / rolloffs.len().max(1) as Float)
    } else {
        None
    };

    let flatness_sounding: Vec<Float> = sounding.iter().map(|&t| flatnesses[t]).collect();
    let spectral_flatness_mean = if extended {
        Some(if flatness_sounding.is_empty() {
            0.0
        } else {
            flatness_sounding.iter().sum::<Float>() / flatness_sounding.len() as Float
        })
    } else {
        None
    };

    // Spectral shape (group 3.1): mean over the frames where each is defined.
    // Order: skewness, excess kurtosis, slope, decrease.
    let shape_means: [Option<Float>; 4] = std::array::from_fn(|i| {
        wants_spectral_shape.then(|| {
            if shape_count[i] > 0 {
                (shape_sum[i] / shape_count[i] as f64) as Float
            } else {
                0.0
            }
        })
    });

    // Spectral texture (group 3.2): flux mean, crest, entropy, irregularity
    // means over defined frames, plus the population std of the flux.
    let texture_means: [Option<Float>; 4] = std::array::from_fn(|i| {
        wants_spectral_texture.then(|| {
            if texture_count[i] > 0 {
                (texture_sum[i] / texture_count[i] as f64) as Float
            } else {
                0.0
            }
        })
    });
    let spectral_flux_std = wants_spectral_texture.then(|| {
        let n = texture_count[0] as f64;
        if n > 0.0 {
            let mean = texture_sum[0] / n;
            (flux_sq_sum / n - mean * mean).max(0.0).sqrt() as Float
        } else {
            0.0
        }
    });

    // Tuning: circular mean of the frame votes. The confidence is reported
    // whenever the feature ran; the offset abstains below the threshold.
    let tuning_confidence = wants_tuning.then(|| {
        let [re, im, wsum] = tuning_sum;
        if wsum > 0.0 {
            ((re * re + im * im).sqrt() / wsum) as Float
        } else {
            0.0
        }
    });
    // No voting frame gives an infinite bar: nothing to report.
    let tuning_bar =
        TUNING_MIN_CONFIDENCE.max((TUNING_SHORT_BAR / (tuning_frames as f64).sqrt()) as Float);
    let tuning_offset_cents = tuning_confidence
        .filter(|&confidence| confidence >= tuning_bar)
        .map(|_| {
            let [re, im, _] = tuning_sum;
            let cents = (100.0 * im.atan2(re) / std::f64::consts::TAU) as Float;
            // +50 (atan2 = π, or an f32 round-up) is the same grid as −50.
            if cents >= 50.0 {
                -50.0
            } else {
                cents
            }
        });

    // ================================================================
    // FRAME STATISTICS (MIR_FEATURES group 1.2): std / delta / quantiles
    // over the same frames as the `_mean` fields. Which statistic each
    // feature gets follows the spec, not a uniform set.
    // ================================================================

    let rms_slice = rms_frames.as_slice().unwrap();
    let rms_sorted = sorted_series(rms_slice);
    let rms_std = Some(series_std(rms_slice));
    let rms_delta_mean = Some(series_delta_mean(rms_slice));
    let rms_iqr = Some(sorted_iqr(&rms_sorted));
    let rms_p10 = Some(sorted_quantile(&rms_sorted, 0.10));
    let rms_p90 = Some(sorted_quantile(&rms_sorted, 0.90));

    let centroid_slice = centroids.as_slice().unwrap();
    let spectral_centroid_std = Some(series_std(centroid_slice));
    let spectral_centroid_delta_mean = Some(series_delta_mean(centroid_slice));
    let spectral_centroid_iqr = Some(sorted_iqr(&sorted_series(centroid_slice)));

    let zero_crossing_rate_std = Some(series_std(&frame_zero_crossing_rates(
        y_raw, n_fft, hop_length, n_frames,
    )));

    let bandwidth_slice = bandwidths.as_slice().unwrap();
    let spectral_bandwidth_std = extended.then(|| series_std(bandwidth_slice));
    let spectral_bandwidth_delta_mean = extended.then(|| series_delta_mean(bandwidth_slice));

    let rolloff_slice = rolloffs.as_slice().unwrap();
    let rolloff_sorted = sorted_series(rolloff_slice);
    let spectral_rolloff_std = extended.then(|| series_std(rolloff_slice));
    let spectral_rolloff_p10 = extended.then(|| sorted_quantile(&rolloff_sorted, 0.10));
    let spectral_rolloff_p90 = extended.then(|| sorted_quantile(&rolloff_sorted, 0.90));

    let flatness_slice = flatness_sounding.as_slice();
    let flatness_sorted = sorted_series(flatness_slice);
    let spectral_flatness_std = extended.then(|| series_std(flatness_slice));
    let spectral_flatness_iqr = extended.then(|| sorted_iqr(&flatness_sorted));
    let spectral_flatness_p10 = extended.then(|| sorted_quantile(&flatness_sorted, 0.10));
    let spectral_flatness_p90 = extended.then(|| sorted_quantile(&flatness_sorted, 0.90));

    // Vector features follow their `_mean` (`None` exactly when it is).
    let spectral_contrast_std = spectral_contrast_mean.as_ref().map(|_| {
        contrast_frames
            .rows()
            .into_iter()
            .map(|row| series_std(&sounding.iter().map(|&t| row[t]).collect::<Vec<Float>>()))
            .collect::<Vec<Float>>()
    });
    let mfcc_std = mfcc_mean.as_ref().map(|_| {
        mfcc_frames
            .iter()
            .map(|s| series_std(s))
            .collect::<Vec<Float>>()
    });
    let mfcc_delta_mean = mfcc_mean.as_ref().map(|_| {
        mfcc_frames
            .iter()
            .map(|s| series_delta_mean(s))
            .collect::<Vec<Float>>()
    });
    let chroma_std = chroma_mean.as_ref().map(|_| {
        chroma_frames
            .iter()
            .map(|s| series_std(s))
            .collect::<Vec<Float>>()
    });
    let chroma_delta_mean = chroma_mean.as_ref().map(|_| {
        chroma_frames
            .iter()
            .map(|s| series_delta_mean(s))
            .collect::<Vec<Float>>()
    });

    // ================================================================
    // RHYTHM: Tempo curve & time signature
    // ================================================================

    let (tempo_curve, tempo_variability) = if extended && config.wants("tempo_curve") {
        let tc = crate::beat::tempo_curve_at(&beat_positions, sr, hop_length, Some(5));
        let tv = crate::beat::tempo_variability(&tc);
        (Some(tc), Some(tv))
    } else {
        (None, None)
    };

    let (time_signature, time_signature_confidence) = if extended && config.wants("time_signature")
    {
        let beat_times: Vec<f64> = beats
            .iter()
            .map(|&frame| frame as f64 * hop_length as f64 / sr as f64)
            .collect();
        let undecided = || Some(String::from("N/A"));
        match crate::feature::rhythm::meter_from_beats(y, sr, &beat_times) {
            Some((Some(n), confidence)) => (Some(format!("{n}/4")), Some(confidence)),
            Some((None, confidence)) => (undecided(), Some(confidence)),
            None => (undecided(), None),
        }
    } else {
        (None, None)
    };

    // ================================================================
    // BEAT GRID: offset, downbeats, stability (opt-in via features)
    // Reuses the already-computed beats + onset envelope (O(n_beats)).
    // Runs in Full mode or when requested via features=["beatgrid"].
    // ================================================================

    // Bars are always 4 beats: `time_signature` does not set the bar length.
    // shortcut: 3/4 material gets a 4/4 grid; take the bar length from
    // `time_signature` once its detector is validated.
    let beats_per_bar = crate::beatgrid::DEFAULT_BEATS_PER_BAR;

    let (grid_offset_sec, downbeats, grid_stability) = if config.wants("beatgrid") {
        let grid = crate::beatgrid::analyze_grid_low_mid(
            &beats,
            low_env_padded.view(),
            mid_env_padded.view(),
            sr,
            hop_length,
            beats_per_bar,
        );
        (
            Some(grid.grid_offset_sec),
            Some(grid.downbeats),
            Some(crate::beatgrid::grid_stability_at(&beat_positions)),
        )
    } else {
        (None, None, None)
    };

    // ================================================================
    // RHYTHM LEVELS: strength of the eighth-note and one-and-a-half
    // levels relative to the beat (Playlist, Full or a request). Reuses the onset
    // envelope the tempo was estimated from and the reported tempo.
    // ================================================================

    let (rhythm_level_double_ratio, rhythm_level_one_and_half_ratio, rhythm_level_confidence) =
        if config.wants("rhythm_levels") {
            let oenv = oenv_padded
                .as_slice()
                .expect("owned envelope is contiguous");
            let (double, one_and_half, confidence) = rhythm_levels(oenv, bpm, sr, hop_length);
            (double, one_and_half, Some(confidence))
        } else {
            (None, None, None)
        };

    // ================================================================
    // TONAL: chords from fused HPCP, dissonance from fused accumulator
    // ================================================================

    let wants_chords = extended && config.wants("chords");
    let wants_diss = extended && config.wants("dissonance");

    let (chord_sequence, chord_events, chord_change_rate, predominant_chord, dissonance_val) =
        if (wants_chords || wants_diss) && n_frames > 0 {
            // L1-normalize HPCP per frame (in-place on hpcp_raw)
            for t in 0..n_frames {
                let sum: Float = (0..12).map(|c| hpcp_raw[(c, t)]).sum();
                if sum > 0.0 {
                    for c in 0..12 {
                        hpcp_raw[(c, t)] /= sum;
                    }
                }
            }

            let (cs, ce, ccr, pc) = if wants_chords {
                let chords = crate::tonal::chords_from_beats(hpcp_raw.view(), &beats);
                let desc = crate::tonal::chord_descriptors(&chords, duration_sec);
                let events = chord_events_from_labels(
                    &chords,
                    &beats,
                    n_frames,
                    sr_f,
                    hop_length,
                    duration_sec,
                );
                (
                    Some(chords),
                    Some(events),
                    Some(desc.change_rate),
                    Some(desc.predominant_chord),
                )
            } else {
                (None, None, None, None)
            };

            let dv = if wants_diss {
                Some(dissonance_acc / n_frames as Float)
            } else {
                None
            };

            (cs, ce, ccr, pc, dv)
        } else {
            (None, None, None, None, None)
        };

    // ================================================================
    // PERCEPTUAL FEATURES (from already-computed scalars, ~0 extra cost)
    // ================================================================

    let bw_mean = spectral_bandwidth_mean.unwrap_or(0.0);
    let fl_mean = spectral_flatness_mean.unwrap_or(0.0);
    let ro_mean = spectral_rolloff_mean.unwrap_or(0.0);

    let wants_energy = extended && config.wants("energy");
    let wants_dance = extended && config.wants("danceability");
    let wants_key = extended && config.wants("key");
    let wants_valence = extended && (config.wants("valence") || config.wants("key"));
    let wants_acoustic = extended && config.wants("acousticness");
    // mood (heuristic v1) is extended-gated (needs chroma/key).
    let wants_mood = extended && config.wants("mood");

    let energy = if wants_energy {
        Some(perceptual::energy(
            rms_mean,
            centroid_mean,
            onset_density,
            bw_mean,
        ))
    } else {
        None
    };

    let danceability = if wants_dance {
        Some(perceptual::danceability_heuristic(
            bpm,
            &beats,
            onset_density,
        ))
    } else {
        None
    };

    // Key detection requires chroma (resolved as dependency). mood also needs it.
    let key_result = if wants_key || wants_valence || wants_mood {
        chroma_mean.as_ref().map(|c| perceptual::detect_key(c))
    } else {
        None
    };

    let valence = if config.wants("valence") {
        key_result
            .as_ref()
            .map(|kr| perceptual::valence(kr, bpm, centroid_mean))
    } else {
        None
    };

    let acousticness = if wants_acoustic {
        Some(perceptual::acousticness(
            fl_mean,
            ro_mean,
            centroid_mean,
            onset_density,
        ))
    } else {
        None
    };

    // --- mood (heuristic v1) ---
    // Extended-gated; recomputes energy/danceability internally so it does not
    // depend on whether those fields were also requested. Only the four mood_*
    // fields are emitted — `key`/`valence` stay `None` unless individually wanted.
    let mood = if wants_mood {
        Some(perceptual::mood_scores(
            key_result.as_ref(),
            bpm,
            rms_mean,
            centroid_mean,
            onset_density,
            bw_mean,
            &beats,
            dissonance_val,
            dynamic_range_db,
        ))
    } else {
        None
    };

    let aggression_analysis = if wants_aggression {
        let crest = aggression_crest_db.as_deref().unwrap();
        let diss = aggression_dissonance.as_deref().unwrap();
        let high_energy = aggression_high_energy_ratio.as_deref().unwrap();
        let high_flatness = aggression_high_flatness.as_deref().unwrap();
        let peak_ratio = aggression_peak_ratio.as_deref().unwrap();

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
        let peak_sorted = aggression_sorted(peak_ratio);
        let peak_p50 = aggression_quantile_sorted(&peak_sorted, 0.50);
        let high_flatness_sorted = aggression_sorted(high_flatness);
        let high_flatness_p50 = aggression_quantile_sorted(&high_flatness_sorted, 0.50);
        // With a range, read the tempo and beats a range-free call reports, as the
        // canonical lane does; without one they are the pipeline's own.
        let (aggression_beats, aggression_danceability) = match range_free_beats.as_deref() {
            Some(free) => {
                let free_bpm = bpm_raw.clamp(30.0, 320.0);
                let dance = perceptual::danceability_heuristic(free_bpm, free, onset_density);
                (free, dance)
            }
            None => (beats.as_slice(), danceability.unwrap_or(0.5)),
        };
        let crest_sorted = aggression_sorted(crest);
        let diss_sorted = aggression_sorted(&aggression_evenly_sample(diss, 48));
        let high_energy_sorted = aggression_sorted(high_energy);
        Some(aggression_dsp::components_from_evidence(
            &aggression_dsp::AggressionEvidence {
                crest_p50: aggression_quantile_sorted(&crest_sorted, 0.50),
                dissonance_p90: aggression_quantile_sorted(&diss_sorted, 0.90),
                onset_density_embedding: onset_density,
                danceability: aggression_danceability,
                grid_regularity: aggression_grid_regularity(aggression_beats),
                high_energy_p50: aggression_quantile_sorted(&high_energy_sorted, 0.50),
                high_flatness_p50,
                onset_density: aggression_onset_density,
                onset_strength_p50: onset_p50,
                spectral_peak_ratio: peak_p50,
            },
        )?)
    } else {
        None
    };

    // --- fingerprint ---
    // Opt-in (see FEATURE_REGISTRY): runs only in Full mode or when the caller
    // requested the "fingerprint" feature, so Compact and Playlist
    // pay exactly zero cost. Operates on its own downsampled mono copy of `y`.
    let fingerprint = if config.wants("fingerprint") {
        let fp = crate::fingerprint::compute(y, sr);
        if fp.is_empty() {
            None
        } else {
            Some(fp)
        }
    } else {
        None
    };

    // key_result may also have been computed solely to feed mood; only surface
    // the key fields when key/valence was actually requested (no mood leakage).
    let emit_key = wants_key || wants_valence;
    let key = if emit_key {
        key_result.as_ref().map(perceptual::format_key)
    } else {
        None
    };
    let key_confidence = if emit_key {
        key_result.as_ref().map(|kr| kr.confidence)
    } else {
        None
    };
    let key_camelot = if emit_key {
        key_result
            .as_ref()
            .and_then(|kr| perceptual::camelot(kr.key, kr.mode))
            .map(|c| c.to_string())
    } else {
        None
    };

    // ================================================================
    // STRUCTURE (opt-in): energy curve + novelty segmentation
    // Reuses per-frame RMS/centroid/bandwidth and the mel dB spectrogram
    // already computed above — no extra decode or FFT pass.
    // ================================================================
    // --- structure ---
    let structure = if extended && config.wants("structure") && n_frames > 0 {
        let fps = sr_f / hop_length as Float;
        Some(crate::structure::analyze_structure(
            rms_frames.as_slice().unwrap(),
            centroids.as_slice().unwrap(),
            bandwidths.as_slice().unwrap_or(&[]),
            s_db.view(),
            dct_matrix.view(),
            &onset_frames,
            fps,
            duration_sec,
        ))
    } else {
        None
    };

    // ================================================================
    // OPT-IN FEATURES (computed by Full mode or an explicit `features=[...]`
    // request; never by Compact or Playlist — performance-first policy)
    // ================================================================

    // --- silence ---
    // Nearly free: pure arithmetic over the RMS frames already computed above.
    // Kept opt-in per the performance-first policy so Compact and Playlist are unchanged.
    let (leading_silence_sec, trailing_silence_sec) = if config.wants("silence") {
        let rms_slice = rms_frames.as_slice().unwrap();
        let (lead, trail) = silence_offsets(rms_slice, sr, hop_length, -60.0);
        (Some(lead), Some(trail))
    } else {
        (None, None)
    };

    // --- key candidates ---
    // Requires chroma (resolved as an extended-pass dependency).
    let key_candidates = if config.wants("key_candidates") {
        chroma_mean.as_ref().map(|c| {
            perceptual::detect_key_candidates(c)
                .into_iter()
                .map(|kc| (kc.key, kc.camelot.to_string(), kc.score))
                .collect::<Vec<_>>()
        })
    } else {
        None
    };

    // --- vocalness / instrumentalness (heuristic v2, 0.2.4) ---
    // Mid-band spectral contrast, from the extended pass. Voice and (especially)
    // screamed/broadband vocals fill the ~0.8-5.6 kHz spectral valleys → LOW
    // peak-to-valley contrast → HIGH vocalness; clean solo pitched instruments
    // leave deep valleys → HIGH contrast → LOW vocalness. A lift-only flatness
    // term nudges harsh/broadband material further up. instrumentalness (still
    // the inverse) shares the value; we compute it whenever either is wanted and
    // split the emission. Requires spectral_contrast_mean + spectral_flatness_mean
    // (extended pass) — hence both are extended in FEATURE_REGISTRY. See `crate::vocal`
    // for the superseded v1 mel-based heuristic.
    let vocalness_val = if config.wants("vocalness") || config.wants("instrumentalness") {
        vocalness_heuristic_v2(
            spectral_contrast_mean.as_deref(),
            spectral_flatness_mean,
            rms_mean,
        )
    } else {
        None
    };
    let vocalness = if config.wants("vocalness") {
        vocalness_val
    } else {
        None
    };
    let instrumentalness = if config.wants("instrumentalness") {
        vocalness_val.map(|v| (1.0 - v).clamp(0.0, 1.0))
    } else {
        None
    };

    let mut result = TrackAnalysis {
        provenance: AnalysisProvenance {
            schema_version: ANALYSIS_SCHEMA_VERSION,
            sample_rate: sr,
            hop_length,
            mode: config.mode,
            requested_features: config.requested_feature_names(),
            bpm_min: config.bpm_min,
            bpm_max: config.bpm_max,
        },
        duration_sec,
        bpm,
        bpm_raw,
        bpm_confidence,
        bpm_candidates,
        beats,
        onset_frames,
        rms_mean,
        rms_max,
        loudness_lufs,
        dynamic_range_db,
        // --- loudness ---
        true_peak_db: ebu_opt(ebu.true_peak_dbtp),
        replaygain_db: ebu_opt(ebu.integrated_lufs).map(crate::loudness_ext::replaygain_db),
        loudness_curve,
        loudness_momentary_max_db: ebu_opt(ebu.momentary_max_lufs),
        loudness_short_term_max_db: ebu_opt(ebu.short_term_max_lufs),
        loudness_range_lu: ebu_opt(ebu.range_lu),
        // --- end loudness ---
        native_sample_rate: Some(measured.sample_rate),
        native_channels: Some(measured.channels),
        sample_peak_dbfs,
        crest_factor_db,
        crest_factor_frame_mean_db,
        amplitude_envelope,
        amplitude_envelope_hop_sec: wants_envelope
            .then_some(crate::native_dynamics::ENVELOPE_HOP_SEC as Float),
        amplitude_envelope_frame_sec: wants_envelope
            .then_some(crate::native_dynamics::ENVELOPE_FRAME_SEC as Float),
        stereo_side_ratio: stereo.side_ratio,
        stereo_side_ratio_low: stereo.side_ratio_low,
        stereo_correlation_mean: stereo.correlation_mean,
        stereo_correlation_p05: stereo.correlation_p05,
        spectral_centroid_mean: centroid_mean,
        zero_crossing_rate: zcr,
        onset_density,
        spectral_bandwidth_mean,
        spectral_rolloff_mean,
        spectral_flatness_mean,
        spectral_contrast_mean,
        mfcc_mean,
        chroma_mean,
        rms_std,
        rms_delta_mean,
        rms_iqr,
        rms_p10,
        rms_p90,
        zero_crossing_rate_std,
        spectral_centroid_std,
        spectral_centroid_delta_mean,
        spectral_centroid_iqr,
        spectral_bandwidth_std,
        spectral_bandwidth_delta_mean,
        spectral_rolloff_std,
        spectral_rolloff_p10,
        spectral_rolloff_p90,
        spectral_flatness_std,
        spectral_flatness_iqr,
        spectral_flatness_p10,
        spectral_flatness_p90,
        spectral_contrast_std,
        mfcc_std,
        mfcc_delta_mean,
        chroma_std,
        chroma_delta_mean,
        spectral_skewness_mean: shape_means[0],
        spectral_kurtosis_excess_mean: shape_means[1],
        spectral_slope_db_per_octave_mean: shape_means[2],
        spectral_decrease_mean: shape_means[3],
        spectral_flux_mean: texture_means[0],
        spectral_flux_std,
        spectral_crest_mean: texture_means[1],
        spectral_entropy_mean: texture_means[2],
        spectral_irregularity_mean: texture_means[3],
        mel_bands_mean,
        mel_bands_std,
        mel_bands_floor_db,
        tuning_offset_cents,
        tuning_confidence,
        hpss_percussive_ratio,
        tempo_curve,
        tempo_variability,
        time_signature,
        time_signature_confidence,
        chord_sequence,
        chord_events,
        chord_change_rate,
        predominant_chord,
        dissonance: dissonance_val,
        energy,
        danceability,
        key,
        key_confidence,
        key_camelot,
        valence,
        acousticness,
        // Filled below when the similarity embedding is wanted.
        embedding: None,
        aggression_forcefulness: aggression_analysis
            .as_ref()
            .map(|analysis| analysis.forcefulness),
        aggression_harshness: aggression_analysis
            .as_ref()
            .map(|analysis| analysis.harshness),
        aggression_tension: aggression_analysis
            .as_ref()
            .map(|analysis| analysis.tension),
        aggression_rhythm: aggression_analysis.as_ref().map(|analysis| analysis.rhythm),
        // Mood + instrumentalness: heuristic v1 (opt-in), None unless computed.
        mood_happy: mood.as_ref().map(|m| m.happy),
        mood_aggressive: mood.as_ref().map(|m| m.aggressive),
        mood_relaxed: mood.as_ref().map(|m| m.relaxed),
        mood_sad: mood.as_ref().map(|m| m.sad),
        instrumentalness,

        // --- beat grid ---
        grid_offset_sec,
        downbeats,
        grid_stability,
        // --- rhythm levels ---
        rhythm_level_double_ratio,
        rhythm_level_one_and_half_ratio,
        rhythm_level_confidence,
        // --- structure ---
        energy_curve: structure.as_ref().map(|s| s.energy_curve.clone()),
        energy_curve_hop_sec: structure.as_ref().map(|s| s.energy_curve_hop_sec),
        segments: structure.as_ref().map(|s| s.segments.clone()),
        intro_end_sec: structure.as_ref().map(|s| s.intro_end_sec),
        outro_start_sec: structure.as_ref().map(|s| s.outro_start_sec),
        energy_level: structure.as_ref().map(|s| s.energy_level),
        // --- silence ---
        leading_silence_sec,
        trailing_silence_sec,
        // --- key candidates ---
        key_candidates,
        // --- vocalness ---
        vocalness,
        // --- fingerprint ---
        fingerprint,
        // --- similarity ---
        embedding_version: None,
        // --- tags ---
        // Populated by analyze_file when requested; analyze_signal has no file.
        tags: None,
    };

    // --- similarity ---
    // Populate the hand-crafted similarity vector only when opted in (Full mode
    // or `features=["embedding"]`). This keeps compact/playlist unchanged
    // and adds near-zero cost (the vector is assembled from features already
    // computed above). A future ML embedding can replace `embed` behind the same
    // version field.
    if config.wants("embedding") {
        let emb = crate::similarity::embed(&result);
        result.embedding = Some(emb);
        result.embedding_version = Some(crate::similarity::SIMILARITY_VERSION);
    }

    // Aggression reuses computed components, but only explicitly requested
    // groups belong in the returned TrackAnalysis.
    if config.needs_aggression() {
        suppress_internal_embedding_components(&mut result, config);
    } else if config.features.is_some() {
        suppress_unrequested_spectral_summaries(&mut result, config);
        // Computed for mood even when not requested (see `AnalysisConfig::wants`).
        if !config.emits("dissonance") {
            result.dissonance = None;
        }
    }

    Ok(result)
}

/// Drop the spectral summaries the extended pass computed but nobody requested.
///
/// The pass computes all six for its own features (`energy`, `key`,
/// `vocalness`, ...); only the groups the caller named belong in the result.
fn suppress_unrequested_spectral_summaries(result: &mut TrackAnalysis, config: &AnalysisConfig) {
    if !config.emits("bandwidth") {
        result.spectral_bandwidth_mean = None;
        result.spectral_bandwidth_std = None;
        result.spectral_bandwidth_delta_mean = None;
    }
    if !config.emits("rolloff") {
        result.spectral_rolloff_mean = None;
        result.spectral_rolloff_std = None;
        result.spectral_rolloff_p10 = None;
        result.spectral_rolloff_p90 = None;
    }
    if !config.emits("flatness") {
        result.spectral_flatness_mean = None;
        result.spectral_flatness_std = None;
        result.spectral_flatness_iqr = None;
        result.spectral_flatness_p10 = None;
        result.spectral_flatness_p90 = None;
    }
    if !config.emits("contrast") {
        result.spectral_contrast_mean = None;
        result.spectral_contrast_std = None;
    }
    if !config.emits("mfcc") {
        result.mfcc_mean = None;
        result.mfcc_std = None;
        result.mfcc_delta_mean = None;
    }
    if !config.emits("chroma") {
        result.chroma_mean = None;
        result.chroma_std = None;
        result.chroma_delta_mean = None;
    }
    if !config.emits("spectral_shape") {
        result.spectral_skewness_mean = None;
        result.spectral_kurtosis_excess_mean = None;
        result.spectral_slope_db_per_octave_mean = None;
        result.spectral_decrease_mean = None;
    }
    if !config.emits("spectral_texture") {
        result.spectral_flux_mean = None;
        result.spectral_flux_std = None;
        result.spectral_crest_mean = None;
        result.spectral_entropy_mean = None;
        result.spectral_irregularity_mean = None;
    }
    if !config.emits("mel_bands") {
        result.mel_bands_mean = None;
        result.mel_bands_std = None;
        result.mel_bands_floor_db = None;
    }
    if !config.emits("tuning") {
        result.tuning_offset_cents = None;
        result.tuning_confidence = None;
    }
}

fn suppress_internal_embedding_components(result: &mut TrackAnalysis, config: &AnalysisConfig) {
    suppress_unrequested_spectral_summaries(result, config);
    if !config.emits("chords") {
        result.chord_sequence = None;
        result.chord_events = None;
        result.chord_change_rate = None;
        result.predominant_chord = None;
    }
    if !config.emits("dissonance") {
        result.dissonance = None;
    }
    if !config.emits("energy") {
        result.energy = None;
    }
    if !config.emits("danceability") {
        result.danceability = None;
    }
    if !config.emits("key") && !config.emits("valence") {
        result.key = None;
        result.key_confidence = None;
        result.key_camelot = None;
    }
    if !config.emits("valence") {
        result.valence = None;
    }
}

#[cfg(test)]
#[path = "pipeline_tests.rs"]
mod tests;
