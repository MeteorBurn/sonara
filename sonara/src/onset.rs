//! Onset detection.
//!
//! Onset detection via spectral flux, energy, phase, and complex-domain methods.
//! Includes onset_detect, onset_strength, onset_strength_multi, and onset_backtrack.

use std::f32::consts::{PI, TAU};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use num_complex::Complex;
use rayon::prelude::*;

use crate::core::spectrum;
use crate::error::{Result, SonaraError};
use crate::feature::spectral as feat;
use crate::types::*;
use crate::util::utils;

/// Upper frequency of the beat-tracking envelope: the beat tracker follows the
/// flux of the mel bins centred below it (kick, bass and snare body), not the
/// off-beat hats above it.
pub(crate) const BEAT_ENVELOPE_MAX_HZ: Float = 3200.0;

/// Leading zero frames that align a spectral-flux onset envelope with the
/// analysis frames: `lag + n_fft / (2 * hop_length) - 1`.
///
/// This is one frame less than librosa's `lag + n_fft / (2 * hop_length)`,
/// which places the onsets and the beats tracked on them one hop after the
/// audible onset. Every flux envelope of the analysis path (fused pass,
/// `onset_strength`) pads through this function so they stay on one frame grid.
pub(crate) fn onset_envelope_pad_frames(lag: usize, n_fft: usize, hop_length: usize) -> usize {
    (lag + n_fft / (2 * hop_length)).saturating_sub(1)
}

/// Number of mel bins whose filter centre lies below `max_hz`, for a slaney
/// mel filterbank spanning `0..sr / 2`. Centres ascend, so these are the
/// leading bins; the count ends at the first centre at or above `max_hz`.
fn mel_bins_below(sr: u32, n_mels: usize, max_hz: Float) -> usize {
    let nyquist = sr as Float / 2.0;
    let mel_points = crate::core::convert::mel_frequencies(n_mels + 2, 0.0, nyquist, false);
    mel_points
        .slice(ndarray::s![1..n_mels + 1])
        .iter()
        .position(|&frequency| frequency >= max_hz)
        .unwrap_or(n_mels)
}

/// Number of leading mel bins read by the beat envelope (below [`BEAT_ENVELOPE_MAX_HZ`]).
pub(crate) fn beat_envelope_mel_bins(sr: u32, n_mels: usize) -> usize {
    mel_bins_below(sr, n_mels, BEAT_ENVELOPE_MAX_HZ).max(1)
}

/// Upper frequency of the low (kick) rhythm envelope.
const LOW_ENVELOPE_MAX_HZ: Float = 200.0;

/// Upper frequency of the mid (snare body) rhythm envelope.
const MID_ENVELOPE_MAX_HZ: Float = 800.0;

/// Spectral-flux envelopes of the analysis pass, one per rhythm role, all on
/// the frame grid of [`onset_envelope_pad_frames`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RhythmEnvelopes {
    /// All mel bins: the tempo and its candidates.
    pub(crate) onset: Array1<Float>,
    /// Mel bins below [`BEAT_ENVELOPE_MAX_HZ`]: the beat tracker.
    pub(crate) beat: Array1<Float>,
    /// Mel bins below 200 Hz: the kick, for downbeats.
    pub(crate) low: Array1<Float>,
    /// Mel bins from 200 to 800 Hz: the snare body, for downbeats.
    pub(crate) mid: Array1<Float>,
}

impl RhythmEnvelopes {
    /// The envelopes by name, in field order (bench tooling).
    #[cfg(feature = "bench-internals")]
    pub(crate) fn named(&self) -> Vec<(&'static str, Array1<Float>)> {
        vec![
            ("onset", self.onset.clone()),
            ("beat", self.beat.clone()),
            ("low", self.low.clone()),
            ("mid", self.mid.clone()),
        ]
    }
}

/// [`RhythmEnvelopes`] of a log-mel spectrogram `(n_mels, n_frames)`: the
/// positive lag-1 difference of every mel bin, averaged over the bins of each
/// role and left-padded with [`onset_envelope_pad_frames`] zeros. The onset,
/// low and mid envelopes read the dB copy `s_db`; the beat envelope reads
/// `s_log1p`, `ln(1 + P)` of the leading `>= n_beat_mels` mel bins.
pub(crate) fn rhythm_envelopes_from_log_mel(
    s_db: ArrayView2<Float>,
    s_log1p: ArrayView2<Float>,
    sr: u32,
    n_fft: usize,
    hop_length: usize,
) -> RhythmEnvelopes {
    let lag = 1usize;
    let (n_mels, n_frames) = s_db.dim();
    let n_beat_mels = beat_envelope_mel_bins(sr, n_mels);
    let n_low_mels = mel_bins_below(sr, n_mels, LOW_ENVELOPE_MAX_HZ).max(1);
    let n_mid_end = mel_bins_below(sr, n_mels, MID_ENVELOPE_MAX_HZ).max(n_low_mels + 1);
    assert!(
        s_log1p.nrows() >= n_beat_mels && s_log1p.ncols() == n_frames,
        "log1p mel shape incompatible with dB mel"
    );

    let out_frames = n_frames.saturating_sub(lag);
    let pad_left = onset_envelope_pad_frames(lag, n_fft, hop_length);
    let mut envelopes = RhythmEnvelopes {
        onset: Array1::zeros(out_frames + pad_left),
        beat: Array1::zeros(out_frames + pad_left),
        low: Array1::zeros(out_frames + pad_left),
        mid: Array1::zeros(out_frames + pad_left),
    };
    if out_frames == 0 {
        return envelopes;
    }

    // Iterate mel bins in the outer loop (row-major sequential reads) and tile
    // frames in chunks of 256 so each frame still accumulates bins in exact
    // `m = 0..n_mels` order while keeping the accumulator rows in L1 cache.
    const FRAME_TILE: usize = 256;
    let onset_out = &mut envelopes.onset.as_slice_mut().unwrap()[pad_left..];
    let beat_out = &mut envelopes.beat.as_slice_mut().unwrap()[pad_left..];
    let low_out = &mut envelopes.low.as_slice_mut().unwrap()[pad_left..];
    let mid_out = &mut envelopes.mid.as_slice_mut().unwrap()[pad_left..];

    let inv_mels = n_mels as Float;
    let inv_beat = n_beat_mels as Float;
    let inv_low = n_low_mels as Float;
    let inv_mid = (n_mid_end - n_low_mels) as Float;

    let mut t0 = 0;
    while t0 < out_frames {
        let len = (out_frames - t0).min(FRAME_TILE);
        let t1 = t0 + len;
        let onset_tile = &mut onset_out[t0..t1];
        let beat_tile = &mut beat_out[t0..t1];
        let low_tile = &mut low_out[t0..t1];
        let mid_tile = &mut mid_out[t0..t1];

        for m in 0..n_mels {
            let db_row = s_db.row(m);
            if let Some(row) = db_row.as_slice() {
                let cur = &row[t0..t1];
                let nxt = &row[t0 + lag..t1 + lag];
                if m < n_low_mels {
                    for (((o, l), &a), &b) in onset_tile
                        .iter_mut()
                        .zip(low_tile.iter_mut())
                        .zip(cur)
                        .zip(nxt)
                    {
                        let flux = (b - a).max(0.0);
                        *o += flux;
                        *l += flux;
                    }
                } else if m < n_mid_end {
                    for (((o, md), &a), &b) in onset_tile
                        .iter_mut()
                        .zip(mid_tile.iter_mut())
                        .zip(cur)
                        .zip(nxt)
                    {
                        let flux = (b - a).max(0.0);
                        *o += flux;
                        *md += flux;
                    }
                } else {
                    for ((o, &a), &b) in onset_tile.iter_mut().zip(cur).zip(nxt) {
                        *o += (b - a).max(0.0);
                    }
                }
            } else {
                for dt in 0..len {
                    let flux = (db_row[t0 + dt + lag] - db_row[t0 + dt]).max(0.0);
                    onset_tile[dt] += flux;
                    if m < n_low_mels {
                        low_tile[dt] += flux;
                    } else if m < n_mid_end {
                        mid_tile[dt] += flux;
                    }
                }
            }

            if m < n_beat_mels {
                // ln(1 + P) flux as madmom's LogarithmicSpectrogram (Böck et al. 2012, 4.1).
                let log_row = s_log1p.row(m);
                if let Some(row) = log_row.as_slice() {
                    let cur = &row[t0..t1];
                    let nxt = &row[t0 + lag..t1 + lag];
                    for ((bt, &a), &b) in beat_tile.iter_mut().zip(cur).zip(nxt) {
                        *bt += (b - a).max(0.0);
                    }
                } else {
                    for dt in 0..len {
                        beat_tile[dt] += (log_row[t0 + dt + lag] - log_row[t0 + dt]).max(0.0);
                    }
                }
            }
        }

        for v in onset_tile.iter_mut() {
            *v /= inv_mels;
        }
        for v in beat_tile.iter_mut() {
            *v /= inv_beat;
        }
        for v in low_tile.iter_mut() {
            *v /= inv_low;
        }
        for v in mid_tile.iter_mut() {
            *v /= inv_mid;
        }
        t0 = t1;
    }
    envelopes
}

/// Detect onset events from an audio signal.
///
/// Returns frame indices where onsets occur.
pub fn onset_detect(
    y: Option<ArrayView1<Float>>,
    onset_envelope: Option<ArrayView1<Float>>,
    sr: u32,
    hop_length: usize,
    backtrack: bool,
    delta: Float,
    wait: usize,
) -> Result<Vec<usize>> {
    let oenv = match onset_envelope {
        Some(env) => env.to_owned(),
        None => {
            let y = y.ok_or(SonaraError::InvalidParameter {
                param: "y",
                reason: "either y or onset_envelope must be provided".into(),
            })?;
            onset_strength(y, sr, hop_length)?
        }
    };

    if oenv.is_empty() {
        return Ok(vec![]);
    }

    // Normalize to [0, 1]
    let max_val = oenv.iter().copied().fold(0.0_f32, Float::max);
    let oenv_norm = if max_val > 0.0 {
        oenv.mapv(|v| v / max_val)
    } else {
        return Ok(vec![]);
    };

    // Peak picking with standard defaults
    let sr_f = sr as Float;
    let pre_max = ((0.03 * sr_f / hop_length as Float) as usize).max(1);
    let post_max = 1;
    let pre_avg = ((0.10 * sr_f / hop_length as Float) as usize).max(1);
    let post_avg = ((0.10 * sr_f / hop_length as Float) as usize + 1).max(1);
    let wait_frames = if wait > 0 {
        wait
    } else {
        ((0.03 * sr_f / hop_length as Float) as usize).max(1)
    };

    let peaks = utils::peak_pick(
        oenv_norm.view(),
        pre_max,
        post_max,
        pre_avg,
        post_avg,
        delta,
        wait_frames,
    );

    if backtrack && !peaks.is_empty() {
        Ok(onset_backtrack(&peaks, oenv.view()))
    } else {
        Ok(peaks)
    }
}

/// Compute onset strength envelope with default options (`lag = 1`, `max_size = 1`, `detrend = false`).
///
/// Wrapper for [`onset_strength_with_options`] that returns a single-channel envelope.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sr == 0` or `hop_length == 0`.
pub fn onset_strength(y: ArrayView1<Float>, sr: u32, hop_length: usize) -> Result<Array1<Float>> {
    onset_strength_with_options(y, sr, hop_length, 1, 1, false)
}

/// Compute single-channel onset strength envelope with SuperFlux-style frequency max-filtering
/// (`max_size >= 1`, inspired by Böck & Widmer, DAFx 2013) and optional DC high-pass `detrend`
/// (`b = [1, -1]`, `a = [1, -0.99]`, Ellis 2007 sec. 3.1 / `librosa`).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sr == 0`, `hop_length == 0`, `lag == 0`, or
/// `max_size == 0`.
pub fn onset_strength_with_options(
    y: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    lag: usize,
    max_size: usize,
    detrend: bool,
) -> Result<Array1<Float>> {
    let multi = onset_strength_multi_with_options(y, sr, hop_length, lag, max_size, detrend)?;
    Ok(multi.row(0).to_owned())
}

/// Compute multi-band onset strength envelope (`detrend = false`).
///
/// Algorithm: mel spectrogram → log power → spectral flux (positive first-order difference),
/// with optional frequency-axis maximum filter `max_size` (`Some(1)` or `None` disables it).
///
/// Returns shape `(1, n_frames)`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sr == 0`, `hop_length == 0`, `lag == 0`, or
/// `max_size == Some(0)`.
pub fn onset_strength_multi(
    y: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    lag: usize,
    max_size: Option<usize>,
) -> Result<Array2<Float>> {
    let ms = match max_size {
        Some(0) => {
            return Err(SonaraError::InvalidParameter {
                param: "max_size",
                reason: "must be >= 1, got 0".into(),
            });
        }
        Some(v) => v,
        None => 1,
    };
    onset_strength_multi_with_options(y, sr, hop_length, lag, ms, false)
}

/// Compute onset strength envelope with explicit `lag`, SuperFlux-style frequency max-filter
/// width `max_size`, and optional DC high-pass `detrend` (`y[n] = x[n] - x[n-1] + 0.99 * y[n-1]`).
///
/// Note: 128-mel at ~43 fps uses a wider low-frequency bin step than Böck & Widmer (DAFx 2013)'s
/// quarter-tone filterbank at 200 fps; this implements the SuperFlux-style maximum filter of
/// `librosa.onset.onset_strength`.
///
/// Returns shape `(1, n_frames)`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sr == 0`, `hop_length == 0`, `lag == 0`, or
/// `max_size == 0`.
pub fn onset_strength_multi_with_options(
    y: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    lag: usize,
    max_size: usize,
    detrend: bool,
) -> Result<Array2<Float>> {
    if sr == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "sr",
            reason: "must be > 0".into(),
        });
    }
    if hop_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }
    if lag == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "lag",
            reason: "must be > 0".into(),
        });
    }
    if max_size == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "max_size",
            reason: "must be >= 1, got 0".into(),
        });
    }

    let sr_f = sr as Float;
    let n_fft = 2048;

    // Compute mel spectrogram in dB
    let mel = feat::melspectrogram(
        Some(y),
        None,
        sr_f,
        n_fft,
        hop_length,
        128,
        0.0,
        sr_f / 2.0,
        2.0,
    )?;
    let s_db = spectrum::power_to_db(mel.view(), 1.0, 1e-10, Some(80.0));

    let n_mels = s_db.nrows();
    let n_frames = s_db.ncols();

    if n_frames <= lag {
        return Ok(Array2::zeros((1, n_frames)));
    }

    // Reference spectrum (local max filter along frequency axis: [m - s/2, m + s - s/2)).
    let ref_spec = if max_size > 1 {
        let half_left = max_size / 2;
        let half_right = max_size - half_left;
        let mut filtered = Array2::<Float>::zeros((n_mels, n_frames));
        for t in 0..n_frames {
            for m in 0..n_mels {
                let lo = m.saturating_sub(half_left);
                let hi = (m + half_right).min(n_mels);
                let max_val = (lo..hi)
                    .map(|k| s_db[(k, t)])
                    .fold(Float::NEG_INFINITY, Float::max);
                filtered[(m, t)] = max_val;
            }
        }
        filtered
    } else {
        s_db.clone()
    };

    // Spectral flux: positive first-order difference
    let out_frames = n_frames - lag;
    let mut onset_env = Array2::<Float>::zeros((1, out_frames));

    for t in 0..out_frames {
        let mut sum = 0.0;
        for m in 0..n_mels {
            let diff = s_db[(m, t + lag)] - ref_spec[(m, t)];
            sum += diff.max(0.0); // half-wave rectification
        }
        onset_env[(0, t)] = sum / n_mels as Float;
    }

    // Pad to align with STFT centering
    let pad_left = onset_envelope_pad_frames(lag, n_fft, hop_length);
    let total_frames = out_frames + pad_left;
    let mut padded = Array2::<Float>::zeros((1, total_frames));
    for t in 0..out_frames {
        padded[(0, pad_left + t)] = onset_env[(0, t)];
    }

    // Optional Ellis 2007 / librosa first-order high-pass DC detrend:
    // y[n] = x[n] - x[n - 1] + 0.99 * y[n - 1], zero initial state.
    if detrend {
        let mut prev_x = 0.0_f64;
        let mut prev_y = 0.0_f64;
        for t in 0..total_frames {
            let x = f64::from(padded[(0, t)]);
            let y_val = x - prev_x + 0.99 * prev_y;
            padded[(0, t)] = y_val as Float;
            prev_x = x;
            prev_y = y_val;
        }
    }

    Ok(padded)
}

// ============================================================
// Advanced onset detection methods
// ============================================================

/// Onset detection method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnsetMethod {
    /// Spectral flux on mel spectrogram (default).
    SpectralFlux,
    /// Energy-based: half-wave rectified power spectrum difference.
    Energy,
    /// Phase deviation weighted by magnitude (good for tonal onsets).
    Phase,
    /// Complex-domain: deviation from predicted complex spectrum.
    Complex,
}

impl OnsetMethod {
    /// Parse from string (case-insensitive).
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "spectral_flux" | "spectralflux" | "flux" => Some(Self::SpectralFlux),
            "energy" | "rms" => Some(Self::Energy),
            "phase" => Some(Self::Phase),
            "complex" => Some(Self::Complex),
            _ => None,
        }
    }
}

/// Compute onset strength envelope using a specified method.
///
/// Unlike [`onset_strength`] (which always uses spectral flux on mel),
/// this supports alternative methods: energy, phase deviation, and
/// complex-domain detection.
pub fn onset_strength_method(
    y: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    method: OnsetMethod,
) -> Result<Array1<Float>> {
    match method {
        OnsetMethod::SpectralFlux => onset_strength(y, sr, hop_length),
        OnsetMethod::Energy => onset_strength_energy(y, hop_length),
        OnsetMethod::Phase => onset_strength_phase(y, hop_length),
        OnsetMethod::Complex => onset_strength_complex(y, hop_length),
    }
}

/// Shared STFT setup for the non-flux onset strength methods (`n_fft = 2048`, Hann window).
fn onset_stft(y: ArrayView1<Float>, hop_length: usize) -> Result<Array2<ComplexFloat>> {
    let window = WindowSpec::Named("hann".into());
    spectrum::stft(
        y,
        2048,
        Some(hop_length),
        None,
        &window,
        true,
        PadMode::Constant,
    )
}

/// Energy-based onset strength: half-wave rectified power difference.
fn onset_strength_energy(y: ArrayView1<Float>, hop_length: usize) -> Result<Array1<Float>> {
    let n_fft = 2048;
    let stft = onset_stft(y, hop_length)?;
    let n_frames = stft.ncols();
    let n_bins = stft.nrows();

    if n_frames < 2 {
        return Ok(Array1::zeros(n_frames));
    }

    // Pad to align with STFT centering
    let pad_left = 1 + n_fft / (2 * hop_length);
    let n_out = n_frames - 1;
    let out_len = n_out + pad_left;
    let mut env = Array1::<Float>::zeros(out_len);
    let stft_raw = stft
        .as_slice()
        .expect("freshly computed STFT is contiguous");

    // Row-major reduction: each bin row is contiguous across time, and each
    // bin's norm_sqr is computed once rather than twice.
    let chunk_bins = 64usize;
    let sums = (0..n_bins)
        .into_par_iter()
        .step_by(chunk_bins)
        .fold(
            || vec![0.0_f64; n_out],
            |mut acc, b0| {
                let b1 = (b0 + chunk_bins).min(n_bins);
                for b in b0..b1 {
                    let row = &stft_raw[b * n_frames..(b + 1) * n_frames];
                    let mut pow_prev = row[0].norm_sqr();
                    for (slot, c) in acc.iter_mut().zip(&row[1..]) {
                        let pow_cur = c.norm_sqr();
                        let diff = pow_cur - pow_prev;
                        if diff > 0.0 {
                            *slot += diff as f64;
                        }
                        pow_prev = pow_cur;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![0.0_f64; n_out],
            |mut a, b| {
                for (dst, src) in a.iter_mut().zip(b.iter()) {
                    *dst += *src;
                }
                a
            },
        );

    let inv_bins = 1.0 / n_bins as f64;
    let env_slice = env
        .as_slice_mut()
        .expect("freshly allocated env is contiguous");
    for (dst, &sum) in env_slice[pad_left..].iter_mut().zip(sums.iter()) {
        *dst = (sum * inv_bins) as Float;
    }

    Ok(env)
}

/// The same angle within half a turn of zero.
fn wrap_phase(phase: Float) -> Float {
    (phase + PI).rem_euclid(TAU) - PI
}

/// Phase-based onset strength: phase deviation weighted by magnitude.
fn onset_strength_phase(y: ArrayView1<Float>, hop_length: usize) -> Result<Array1<Float>> {
    let n_fft = 2048;
    let stft = onset_stft(y, hop_length)?;
    let n_frames = stft.ncols();
    let n_bins = stft.nrows();

    if n_frames < 3 {
        return Ok(Array1::zeros(n_frames));
    }

    let pad_left = 2 + n_fft / (2 * hop_length);
    let n_out = n_frames - 2;
    let out_len = n_out + pad_left;
    let mut env = Array1::<Float>::zeros(out_len);
    let stft_raw = stft
        .as_slice()
        .expect("freshly computed STFT is contiguous");

    // Row-major reduction: computes arg() once per (bin, frame) instead of 3x.
    // phase[t] - 2*phase[t-1] + phase[t-2], weighted by |S[t]|
    let chunk_bins = 64usize;
    let sums = (0..n_bins)
        .into_par_iter()
        .step_by(chunk_bins)
        .fold(
            || vec![0.0_f64; n_out],
            |mut acc, b0| {
                let b1 = (b0 + chunk_bins).min(n_bins);
                for b in b0..b1 {
                    let row = &stft_raw[b * n_frames..(b + 1) * n_frames];
                    let mut p0 = row[0].arg();
                    let mut p1 = row[1].arg();
                    for (slot, c2) in acc.iter_mut().zip(&row[2..]) {
                        let p2 = c2.arg();
                        let mag = c2.norm();
                        // Second-order phase deviation (Dixon 2006, sections 2.2 and 2.4)
                        *slot += (mag * wrap_phase(p2 - 2.0 * p1 + p0).abs()) as f64;
                        p0 = p1;
                        p1 = p2;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![0.0_f64; n_out],
            |mut a, b| {
                for (dst, src) in a.iter_mut().zip(b.iter()) {
                    *dst += *src;
                }
                a
            },
        );

    let inv_bins = 1.0 / n_bins as f64;
    let env_slice = env
        .as_slice_mut()
        .expect("freshly allocated env is contiguous");
    for (dst, &sum) in env_slice[pad_left..].iter_mut().zip(sums.iter()) {
        *dst = (sum * inv_bins) as Float;
    }

    Ok(env)
}

/// Complex-domain onset strength.
fn onset_strength_complex(y: ArrayView1<Float>, hop_length: usize) -> Result<Array1<Float>> {
    let n_fft = 2048;
    let stft = onset_stft(y, hop_length)?;
    let n_frames = stft.ncols();
    let n_bins = stft.nrows();

    if n_frames < 3 {
        return Ok(Array1::zeros(n_frames));
    }

    let pad_left = 2 + n_fft / (2 * hop_length);
    let n_out = n_frames - 2;
    let out_len = n_out + pad_left;
    let mut env = Array1::<Float>::zeros(out_len);
    let stft_raw = stft
        .as_slice()
        .expect("freshly computed STFT is contiguous");

    // Predicted spectrum: |S[t-1]| * exp(j * (2*phase[t-1] - phase[t-2]))
    // Equivalently S[t-1] * u[t-1] * conj(u[t-2]) where u = S / |S| (unit phasor),
    // eliminating all atan2/sin/cos calls while traversing each bin row contiguously.
    #[inline]
    fn unit_phasor(z: Complex<Float>) -> Complex<Float> {
        let m = z.norm();
        if m > 0.0 {
            Complex::new(z.re / m, z.im / m)
        } else {
            Complex::new(1.0, 0.0)
        }
    }

    let chunk_bins = 64usize;
    let sums = (0..n_bins)
        .into_par_iter()
        .step_by(chunk_bins)
        .fold(
            || vec![0.0_f64; n_out],
            |mut acc, b0| {
                let b1 = (b0 + chunk_bins).min(n_bins);
                for b in b0..b1 {
                    let row = &stft_raw[b * n_frames..(b + 1) * n_frames];
                    let mut u0 = unit_phasor(row[0]);
                    let mut z1 = row[1];
                    let mut u1 = unit_phasor(z1);
                    for (slot, &z2) in acc.iter_mut().zip(&row[2..]) {
                        let predicted = z1 * u1 * u0.conj();
                        *slot += (z2 - predicted).norm() as f64;
                        u0 = u1;
                        z1 = z2;
                        u1 = unit_phasor(z2);
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![0.0_f64; n_out],
            |mut a, b| {
                for (dst, src) in a.iter_mut().zip(b.iter()) {
                    *dst += *src;
                }
                a
            },
        );

    let inv_bins = 1.0 / n_bins as f64;
    let env_slice = env
        .as_slice_mut()
        .expect("freshly allocated env is contiguous");
    for (dst, &sum) in env_slice[pad_left..].iter_mut().zip(sums.iter()) {
        *dst = (sum * inv_bins) as Float;
    }

    Ok(env)
}

/// Move each onset to the last local minimum of `energy` at or before it, the rule of
/// `librosa.onset.onset_backtrack`. An onset without such a minimum stays in place, where
/// librosa moves it to frame 0.
pub fn onset_backtrack(events: &[usize], energy: ArrayView1<Float>) -> Vec<usize> {
    let is_minimum = |i: usize| energy[i] <= energy[i - 1] && energy[i] < energy[i + 1];
    let last_inner = energy.len().saturating_sub(2);
    events
        .iter()
        .map(|&event| {
            (1..=event.min(last_inner))
                .rev()
                .find(|&i| is_minimum(i))
                .unwrap_or(event)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn sine(freq: Float, sr: u32, dur: Float) -> Array1<Float> {
        let n = (sr as Float * dur) as usize;
        Array1::from_shape_fn(n, |i| (2.0 * PI * freq * i as Float / sr as Float).sin())
    }

    fn click_train(sr: u32, dur: Float, bpm: Float) -> Array1<Float> {
        let n = (sr as Float * dur) as usize;
        let interval = (60.0 / bpm * sr as Float) as usize;
        let mut y = Array1::<Float>::zeros(n);
        let mut pos = 0;
        while pos < n {
            // Short click: 100 samples of 1kHz sine
            for i in 0..100.min(n - pos) {
                y[pos + i] = (2.0 * PI * 1000.0 * i as Float / sr as Float).sin();
            }
            pos += interval;
        }
        y
    }

    #[test]
    fn test_onset_strength_shape() {
        let y = sine(440.0, 22050, 1.0);
        let env = onset_strength(y.view(), 22050, 512).unwrap();
        assert!(!env.is_empty());
    }

    #[test]
    fn test_onset_detect_clicks() {
        let y = click_train(22050, 2.0, 120.0);
        let onsets = onset_detect(Some(y.view()), None, 22050, 512, false, 0.05, 0).unwrap();
        // 120 BPM for 2s → ~4 beats → ~4 onsets
        assert!(
            onsets.len() >= 2,
            "expected >=2 onsets, got {}",
            onsets.len()
        );
    }

    #[test]
    fn test_onset_detect_silence() {
        let y = Array1::<Float>::zeros(22050);
        let onsets = onset_detect(Some(y.view()), None, 22050, 512, false, 0.07, 0).unwrap();
        assert!(onsets.is_empty(), "silence should have no onsets");
    }

    #[test]
    fn test_onset_backtrack() {
        let energy = Array1::from_vec(vec![0.5, 0.1, 0.3, 0.8, 0.2, 0.9, 0.1]);
        assert_eq!(onset_backtrack(&[3, 5], energy.view()), [1, 4]);
    }

    #[test]
    fn onset_backtrack_stops_at_the_nearest_minimum() {
        // the minimum at 3 is nearer, the one at 1 lower
        let energy = Array1::from_vec(vec![0.5, 0.05, 0.3, 0.1, 0.8, 0.9]);
        assert_eq!(onset_backtrack(&[5], energy.view()), [3]);
        // no minimum before the onset: it stays
        let rising = Array1::from_vec(vec![0.1, 0.2, 0.3, 0.1]);
        assert_eq!(onset_backtrack(&[0, 2, 3], rising.view()), [0, 2, 3]);
    }

    #[test]
    fn phase_deviation_lies_within_half_a_turn() {
        for (phase, wrapped) in [(-4.0, TAU - 4.0), (3.5, 3.5 - TAU), (-9.0, TAU - 9.0), (0.5, 0.5)] {
            assert!((wrap_phase(phase) - wrapped).abs() < 1e-5, "{phase}");
        }
    }

    #[test]
    fn test_onset_strength_multi() {
        let y = click_train(22050, 1.0, 120.0);
        let env = onset_strength_multi(y.view(), 22050, 512, 1, None).unwrap();
        assert_eq!(env.nrows(), 1);
        assert!(env.ncols() > 0);
    }

    #[test]
    fn beat_envelope_spans_the_mel_bins_below_3200_hz() {
        // 22050 Hz, 128 slaney mels: 7 bins below 200 Hz, 24 from 200 to
        // 800 Hz and 51 from 800 to 3200 Hz.
        assert_eq!(mel_bins_below(22050, 128, BEAT_ENVELOPE_MAX_HZ), 82);
    }

    #[test]
    fn test_onset_strength_methods() {
        let y = click_train(22050, 2.0, 120.0);
        for method in [
            OnsetMethod::SpectralFlux,
            OnsetMethod::Energy,
            OnsetMethod::Phase,
            OnsetMethod::Complex,
        ] {
            let env = onset_strength_method(y.view(), 22050, 512, method).unwrap();
            assert!(!env.is_empty(), "method {:?} produced empty envelope", method);
            // Each method should produce non-zero values for a click train
            let max = env.iter().copied().fold(0.0_f32, Float::max);
            assert!(max > 0.0, "method {:?} max={max}, expected >0", method);
        }
    }

    #[test]
    fn test_onset_strength_superflux_vibrato_detrend_and_validation() {
        let sr = 22050_u32;
        let n = sr as usize * 2;
        // Frequency-modulated (vibrato) tone around 880 Hz (±25 Hz @ 6 Hz) after initial attack.
        let mut phase = 0.0_f64;
        let mut y = Array1::<Float>::zeros(n);
        for i in 0..n {
            let t = i as f64 / sr as f64;
            let f = 880.0 + 25.0 * (2.0 * std::f64::consts::PI * 6.0 * t).sin();
            phase += 2.0 * std::f64::consts::PI * f / sr as f64;
            y[i] = 0.5 * phase.sin() as Float;
        }
        let plain = onset_strength_with_options(y.view(), sr, 512, 1, 1, false).unwrap();
        let plain_default = onset_strength(y.view(), sr, 512).unwrap();
        assert_eq!(plain, plain_default);

        let sf3 = onset_strength_with_options(y.view(), sr, 512, 1, 3, false).unwrap();
        let sf2 = onset_strength_with_options(y.view(), sr, 512, 1, 2, false).unwrap();
        // Sustained vibrato region (skip first 15 frames of onset transient).
        let plain_sustained: Float = plain.slice(ndarray::s![15..]).iter().sum();
        let sf3_sustained: Float = sf3.slice(ndarray::s![15..]).iter().sum();
        let sf2_sustained: Float = sf2.slice(ndarray::s![15..]).iter().sum();
        assert!(
            sf3_sustained < plain_sustained,
            "max_size=3 ({sf3_sustained}) should reduce vibrato flux vs max_size=1 ({plain_sustained})"
        );
        // Even max_size=2 (2-bin window) must sit between max_size=1 and max_size=3.
        assert!(
            sf3_sustained <= sf2_sustained && sf2_sustained <= plain_sustained,
            "expected sf3 ({sf3_sustained}) <= sf2 ({sf2_sustained}) <= plain ({plain_sustained})"
        );

        // Detrend lowers mean toward 0 on a click train.
        let clicks = click_train(sr, 3.0, 120.0);
        let raw = onset_strength_with_options(clicks.view(), sr, 512, 1, 1, false).unwrap();
        let det = onset_strength_with_options(clicks.view(), sr, 512, 1, 1, true).unwrap();
        let raw_mean = raw.mean().unwrap().abs();
        let det_mean = det.mean().unwrap().abs();
        assert!(det_mean < raw_mean, "detrend mean {det_mean} >= raw mean {raw_mean}");

        // Validation
        assert!(onset_strength_with_options(y.view(), 0, 512, 1, 1, false).is_err());
        assert!(onset_strength_with_options(y.view(), sr, 0, 1, 1, false).is_err());
        assert!(onset_strength_with_options(y.view(), sr, 512, 0, 1, false).is_err());
        assert!(onset_strength_with_options(y.view(), sr, 512, 1, 0, false).is_err());
        assert!(onset_strength_multi(y.view(), sr, 512, 1, Some(0)).is_err());
    }
}
