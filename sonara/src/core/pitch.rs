//! Pitch estimation algorithms.
//!
//! YIN, pYIN (probabilistic with Viterbi HMM), piptrack, and tuning estimation.

use std::f32::consts::PI;
use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView1};
use num_complex::Complex;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::core::{convert, spectrum};
use crate::error::{Result, SonaraError};
use crate::types::*;

/// Reusable `f64` real-FFT autocorrelation workspace for O(N log N) CMNDF.
struct CmndfPlan {
    fft_len: usize,
    fwd: Arc<dyn RealToComplex<f64>>,
    inv: Arc<dyn ComplexToReal<f64>>,
}

impl CmndfPlan {
    fn new(frame_length: usize, tau_max: usize) -> Self {
        let fft_len = (frame_length + tau_max).next_power_of_two().max(2);
        let mut planner = RealFftPlanner::<f64>::new();
        let fwd = planner.plan_fft_forward(fft_len);
        let inv = planner.plan_fft_inverse(fft_len);
        Self { fft_len, fwd, inv }
    }

    fn make_scratch(&self, frame_length: usize, tau_max: usize) -> CmndfScratch {
        CmndfScratch {
            buf: vec![0.0_f64; self.fft_len],
            spec: self.fwd.make_output_vec(),
            fwd_scratch: self.fwd.make_scratch_vec(),
            inv_scratch: self.inv.make_scratch_vec(),
            prefix_sq: vec![0.0_f64; frame_length + 1],
            cmndf: vec![0.0 as Float; tau_max + 1],
        }
    }
}

struct CmndfScratch {
    buf: Vec<f64>,
    spec: Vec<Complex<f64>>,
    fwd_scratch: Vec<Complex<f64>>,
    inv_scratch: Vec<Complex<f64>>,
    prefix_sq: Vec<f64>,
    cmndf: Vec<Float>,
}

/// Validate direct frame slicing parameters matching `utils::frame`.
fn validate_frame_params(sig_len: usize, frame_length: usize, hop: usize) -> Result<usize> {
    if frame_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "frame_length",
            reason: "must be > 0".into(),
        });
    }
    if hop == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }
    if sig_len < frame_length {
        return Err(SonaraError::InsufficientData {
            needed: frame_length,
            got: sig_len,
        });
    }
    Ok(1 + (sig_len - frame_length) / hop)
}

/// Compute CMNDF into `scratch.cmndf` (`0..=tau_max`) via `f64` FFT autocorrelation
/// and `f64` cumulative energy prefix sums (`O(N log N)`):
/// `d[tau] = E_total + (E_total - prefix_sq[tau]) - 2 * acf[tau]`.
/// Matches the zero-padded-past-frame definition (librosa) with `< 1e-6` rounding.
fn compute_cmndf_fft(
    frame: &[Float],
    tau_max: usize,
    plan: &CmndfPlan,
    scratch: &mut CmndfScratch,
) {
    let n = frame.len();
    let w = tau_max + 1;

    // 1. Prefix sum of squares in f64 and zero-padded copy into FFT input buffer.
    let mut acc = 0.0_f64;
    scratch.prefix_sq[0] = 0.0;
    for (i, &v) in frame.iter().enumerate() {
        let x = v as f64;
        scratch.buf[i] = x;
        acc += x * x;
        scratch.prefix_sq[i + 1] = acc;
    }
    scratch.buf[n..plan.fft_len].fill(0.0);
    let e_total = acc;

    if e_total == 0.0 {
        scratch.cmndf[..w].fill(1.0);
        return;
    }

    // 2. Linear autocorrelation via power spectrum + inverse real FFT.
    plan.fwd
        .process_with_scratch(&mut scratch.buf, &mut scratch.spec, &mut scratch.fwd_scratch)
        .expect("cmndf forward fft");
    for c in &mut scratch.spec {
        *c = Complex::new(c.norm_sqr(), 0.0);
    }
    plan.inv
        .process_with_scratch(&mut scratch.spec, &mut scratch.buf, &mut scratch.inv_scratch)
        .expect("cmndf inverse fft");

    // 3. Difference function + cumulative mean normalization.
    let inv_len = 1.0 / plan.fft_len as f64;
    scratch.cmndf[0] = 1.0;
    let mut running_sum = 0.0_f64;
    for tau in 1..w {
        let acf = scratch.buf[tau] * inv_len;
        let d_tau = (e_total + (e_total - scratch.prefix_sq[tau]) - 2.0 * acf).max(0.0);
        running_sum += d_tau;
        scratch.cmndf[tau] = if running_sum > 0.0 {
            (d_tau * tau as f64 / running_sum) as Float
        } else {
            1.0
        };
    }
}

// ============================================================
// YIN pitch estimation
// ============================================================

/// YIN fundamental frequency estimator.
///
/// Returns f0 estimates (Hz) for each frame. Unvoiced frames are NaN.
///
/// - `y`: Audio signal
/// - `fmin`: Minimum frequency (Hz)
/// - `fmax`: Maximum frequency (Hz)
/// - `sr`: Sample rate
/// - `frame_length`: Analysis window length
/// - `hop_length`: Hop between frames
/// - `trough_threshold`: Threshold for peak picking on the CMNDF (default 0.3)
pub fn yin(
    y: ArrayView1<Float>,
    fmin: Float,
    fmax: Float,
    sr: u32,
    frame_length: usize,
    hop_length: Option<usize>,
    trough_threshold: Float,
) -> Result<Array1<Float>> {
    let hop = hop_length.unwrap_or(frame_length / 4);
    let sr_f = sr as Float;

    let tau_min = (sr_f / fmax).floor() as usize;
    let tau_max = (sr_f / fmin).ceil() as usize;

    if tau_max >= frame_length {
        return Err(SonaraError::InvalidParameter {
            param: "fmin",
            reason: format!(
                "fmin={fmin}Hz requires frame_length >= {}, got {frame_length}",
                tau_max + 1
            ),
        });
    }

    // Direct zero-copy contiguous slicing (no strided `utils::frame` matrix copy).
    let y_cow = y.as_standard_layout();
    let y_slice = y_cow.as_slice().expect("standard layout is contiguous");
    let n_frames = validate_frame_params(y_slice.len(), frame_length, hop)?;

    let plan = CmndfPlan::new(frame_length, tau_max);
    let max_tau = tau_max.min(tau_max.saturating_sub(1));

    let f0_vec: Vec<Float> = (0..n_frames)
        .into_par_iter()
        .map_init(
            || plan.make_scratch(frame_length, tau_max),
            |scratch, t| {
                let frame = &y_slice[t * hop..t * hop + frame_length];
                compute_cmndf_fft(frame, tau_max, &plan, scratch);
                let cmndf = &scratch.cmndf;

                let mut best_tau = 0usize;
                let mut best_val = Float::INFINITY;
                let mut est = Float::NAN;

                for tau in tau_min..=max_tau {
                    if cmndf[tau] < cmndf[tau.saturating_sub(1)]
                        && cmndf[tau] <= cmndf[tau + 1]
                        && cmndf[tau] < trough_threshold
                    {
                        let (refined_tau, _) = parabolic_interpolation(cmndf, tau);
                        est = if refined_tau > 0.0 {
                            sr_f / refined_tau
                        } else {
                            sr_f / tau as Float
                        };
                        best_tau = tau;
                        break;
                    }
                    if cmndf[tau] < best_val {
                        best_val = cmndf[tau];
                        best_tau = tau;
                    }
                }

                if est.is_nan() && best_tau >= tau_min && best_val < 1.0 {
                    est = sr_f / best_tau as Float;
                }
                est
            },
        )
        .collect();

    Ok(Array1::from_vec(f0_vec))
}

/// Probabilistic YIN (pYIN) pitch estimator.
///
/// Full pYIN implementation: generates f0 candidates at multiple thresholds
/// with a beta distribution prior, applies Boltzmann weighting over trough
/// positions, quantizes to pitch bins, then uses Viterbi decoding over a
/// 2N-state HMM (N voiced + N unvoiced states) for temporal smoothing.
///
/// Returns `(f0, voiced_flag, voiced_probabilities)`.
pub fn pyin(
    y: ArrayView1<Float>,
    fmin: Float,
    fmax: Float,
    sr: u32,
    frame_length: usize,
    hop_length: Option<usize>,
) -> Result<(Array1<Float>, Array1<bool>, Array1<Float>)> {
    let hop = hop_length.unwrap_or(frame_length / 4);
    let sr_f = sr as Float;

    // Above half the sample rate there is no pitch to find.
    if !(0.0 < fmin && fmin < fmax && fmax <= sr_f / 2.0 && (fmax / fmin).is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "fmin, fmax",
            reason: format!(
                "need 0 < fmin < fmax <= sr / 2, got fmin={fmin}, fmax={fmax}, sr={sr}"
            ),
        });
    }

    // pYIN parameters
    let n_thresholds: usize = 100;
    let beta_a: Float = 2.0;
    let beta_b: Float = 18.0;
    let boltzmann_param: Float = 2.0;
    let resolution: Float = 0.1;
    let max_transition_rate: Float = 35.92;
    let switch_prob: Float = 0.01;
    let no_trough_prob: Float = 0.01;

    let min_period = (sr_f / fmax).floor() as usize;
    let max_period = ((sr_f / fmin).ceil() as usize).min(frame_length - 1);

    if max_period >= frame_length {
        return Err(SonaraError::InvalidParameter {
            param: "fmin",
            reason: format!("fmin={fmin}Hz requires frame_length >= {}", max_period + 1),
        });
    }

    // Pitch bins: resolution=0.1 → 10 bins per semitone
    let n_bins_per_semitone = (1.0 / resolution).ceil() as usize;
    let n_pitch_bins =
        (12.0 * n_bins_per_semitone as Float * (fmax / fmin).log2()).floor() as usize + 1;

    // Pre-compute beta CDF for threshold prior
    let thresholds: Vec<Float> = (0..=n_thresholds)
        .map(|i| i as Float / n_thresholds as Float)
        .collect();
    let beta_cdf: Vec<Float> = thresholds
        .iter()
        .map(|&t| beta_inc(t, beta_a, beta_b))
        .collect();
    let beta_probs: Vec<Float> = beta_cdf.windows(2).map(|w| w[1] - w[0]).collect();

    // Direct center-padded contiguous buffer (no strided `utils::frame` matrix copy).
    let pad = frame_length / 2;
    let mut y_padded = vec![0.0 as Float; y.len() + 2 * pad];
    if let Some(ys) = y.as_slice() {
        y_padded[pad..pad + y.len()].copy_from_slice(ys);
    } else {
        for (dst, &v) in y_padded[pad..pad + y.len()].iter_mut().zip(y.iter()) {
            *dst = v;
        }
    }
    let n_frames = validate_frame_params(y_padded.len(), frame_length, hop)?;

    // Precompute Boltzmann exponential weights and prefix denominators once.
    let max_troughs = max_period.saturating_sub(min_period) + 2;
    let boltz_exp: Vec<Float> = (0..max_troughs)
        .map(|j| (-boltzmann_param * j as Float).exp())
        .collect();
    let mut boltz_denom = vec![0.0 as Float; max_troughs + 1];
    for m in 1..=max_troughs {
        boltz_denom[m] = boltz_denom[m - 1] + boltz_exp[m - 1];
    }
    let mut beta_prefix = vec![0.0 as Float; n_thresholds + 1];
    for k in 0..n_thresholds {
        beta_prefix[k + 1] = beta_prefix[k] + beta_probs[k];
    }

    // Parallel per-frame CMNDF + Boltzmann trough probabilities (frame-major sparse voiced bins).
    let plan = CmndfPlan::new(frame_length, max_period);
    struct PyinFrameScratch {
        cmndf: CmndfScratch,
        trough_idx: Vec<usize>,
        trough_heights: Vec<Float>,
        trough_probs: Vec<Float>,
        below: Vec<usize>,
    }

    // Each frame yields `(voiced_prob, sparse_voiced_obs: Vec<(pitch_bin, prob)>)`.
    let frame_obs: Vec<(Float, Vec<(usize, Float)>)> = (0..n_frames)
        .into_par_iter()
        .map_init(
            || PyinFrameScratch {
                cmndf: plan.make_scratch(frame_length, max_period),
                trough_idx: Vec::new(),
                trough_heights: Vec::new(),
                trough_probs: Vec::new(),
                below: Vec::new(),
            },
            |scratch, t| {
                let frame = &y_padded[t * hop..t * hop + frame_length];
                compute_cmndf_fft(frame, max_period, &plan, &mut scratch.cmndf);
                let cmndf = scratch.cmndf.cmndf.get(min_period..).unwrap_or_default();
                let n_tau = cmndf.len();

                scratch.trough_idx.clear();
                scratch.trough_heights.clear();
                if n_tau > 1 && cmndf[0] < cmndf[1] {
                    scratch.trough_idx.push(0);
                    scratch.trough_heights.push(cmndf[0]);
                }
                for tau in 1..n_tau.saturating_sub(1) {
                    if cmndf[tau] < cmndf[tau - 1] && cmndf[tau] <= cmndf[tau + 1] {
                        scratch.trough_idx.push(tau);
                        scratch.trough_heights.push(cmndf[tau]);
                    }
                }
                let n_troughs = scratch.trough_idx.len();
                if n_troughs == 0 {
                    return (0.0, Vec::new());
                }

                scratch.trough_probs.clear();
                scratch.trough_probs.resize(n_troughs, 0.0_f32);

                for k in 0..n_thresholds {
                    let thresh = thresholds[k + 1];
                    scratch.below.clear();
                    for ti in 0..n_troughs {
                        if scratch.trough_heights[ti] < thresh {
                            scratch.below.push(ti);
                        }
                    }
                    let n_below = scratch.below.len();
                    if n_below == 0 {
                        continue;
                    }
                    let bp = beta_probs[k];
                    if n_below == 1 {
                        scratch.trough_probs[scratch.below[0]] += bp;
                    } else {
                        let inv_denom = 1.0 / boltz_denom[n_below].max(1e-30);
                        for (pos, &ti) in scratch.below.iter().enumerate() {
                            scratch.trough_probs[ti] += boltz_exp[pos] * inv_denom * bp;
                        }
                    }
                }

                // Add no_trough_prob to global minimum
                let mut gmin = 0usize;
                let mut gmin_val = scratch.trough_heights[0];
                for (i, &h) in scratch.trough_heights.iter().enumerate().skip(1) {
                    if h < gmin_val {
                        gmin_val = h;
                        gmin = i;
                    }
                }
                let n_below_min = thresholds[1..]
                    .iter()
                    .filter(|&&th| gmin_val >= th)
                    .count();
                scratch.trough_probs[gmin] += no_trough_prob * beta_prefix[n_below_min];

                // Map troughs to pitch bins
                let mut bins: Vec<(usize, Float)> = Vec::new();
                for (ti, &tau_raw) in scratch.trough_idx.iter().enumerate() {
                    let tp = scratch.trough_probs[ti];
                    if tp <= 0.0 {
                        continue;
                    }
                    let refined = if tau_raw > 0 && tau_raw + 1 < n_tau {
                        parabolic_interpolation(cmndf, tau_raw).0
                    } else {
                        tau_raw as Float
                    };
                    let period = min_period as Float + refined;
                    if period <= 0.0 {
                        continue;
                    }
                    let f0_cand = sr_f / period;
                    if f0_cand < fmin || f0_cand > fmax {
                        continue;
                    }
                    let bin =
                        (12.0 * n_bins_per_semitone as Float * (f0_cand / fmin).log2()).round();
                    let bin = (bin as i64).clamp(0, n_pitch_bins as i64 - 1) as usize;
                    if let Some(entry) = bins.iter_mut().find(|(b, _)| *b == bin) {
                        entry.1 += tp;
                    } else {
                        bins.push((bin, tp));
                    }
                }
                let vp: Float = bins.iter().map(|(_, p)| *p).sum::<Float>().clamp(0.0, 1.0);
                (vp, bins)
            },
        )
        .collect();

    let voiced_prob = Array1::from_iter(frame_obs.iter().map(|(vp, _)| *vp));

    // Banded Viterbi over Kronecker(switch_trans, pitch_trans) without allocating
    // a dense `(2 * n_pitch_bins)^2` transition matrix.
    let max_semitones = (max_transition_rate * 12.0 * hop as Float / sr_f).round() as usize;
    let tw = max_semitones * n_bins_per_semitone + 1;
    let half = tw / 2;
    let tiny = Float::MIN_POSITIVE;
    let log_tiny = tiny.ln();
    let ns = 2 * n_pitch_bins;

    // Precompute row normalization sums of `transition_local(n_pitch_bins, tw)` and
    // transposed in-band log transitions for each destination pitch bin `pj`.
    // For each source `pi`, `row_sum[pi] = sum_{|pj - pi| <= half} (half + 1 - |pi - pj|)`.
    let row_inv_sum: Vec<Float> = (0..n_pitch_bins)
        .map(|pi| {
            let lo = pi.saturating_sub(half);
            let hi = (pi + half + 1).min(n_pitch_bins);
            let sum: usize = (lo..hi).map(|pj| half + 1 - pi.abs_diff(pj)).sum();
            1.0 / sum as Float
        })
        .collect();
    let log_stay = (1.0 - switch_prob).max(tiny).ln();
    let log_switch = switch_prob.max(tiny).ln();

    // Per destination pitch bin `pj`: `(pi_lo, pi_hi)` and `log_pitch[offset]` for `pi in pi_lo..pi_hi`.
    let band_width = 2 * half + 1;
    let mut log_pitch_t = vec![log_tiny; n_pitch_bins * band_width];
    for pj in 0..n_pitch_bins {
        let lo = pj.saturating_sub(half);
        let hi = (pj + half + 1).min(n_pitch_bins);
        let base = pj * band_width;
        for pi in lo..hi {
            let weight = (half + 1 - pi.abs_diff(pj)) as Float * row_inv_sum[pi];
            log_pitch_t[base + (pi - lo)] = weight.max(tiny).ln();
        }
    }

    let log_init_val = (1.0 / ns as Float).ln();
    let mut prev_col = vec![Float::NEG_INFINITY; ns];
    let mut curr_col = vec![Float::NEG_INFINITY; ns];
    let mut backptr = vec![0_u32; n_frames * ns];

    // Helper to fill observation log-probs for frame `t` into a scratch slice of length `ns`.
    let mut log_obs_frame = vec![log_tiny; ns];
    let fill_log_obs = |t: usize, dst: &mut [Float]| {
        let (vp, ref bins) = frame_obs[t];
        dst[..n_pitch_bins].fill(log_tiny);
        for &(bin, p) in bins {
            dst[bin] = p.max(tiny).ln();
        }
        let uv_prob = (1.0 - vp) / n_pitch_bins.max(1) as Float;
        dst[n_pitch_bins..].fill(uv_prob.max(tiny).ln());
    };

    fill_log_obs(0, &mut log_obs_frame);
    for s in 0..ns {
        prev_col[s] = log_init_val + log_obs_frame[s];
    }

    for t in 1..n_frames {
        fill_log_obs(t, &mut log_obs_frame);
        let bp_row = &mut backptr[t * ns..(t + 1) * ns];

        // Global best previous state accounts for all out-of-band transitions
        // (which all share constant `log_tiny` transition score) in O(1).
        let mut global_best_val = Float::NEG_INFINITY;
        let mut global_best_idx = 0usize;
        for (i, &v) in prev_col.iter().enumerate() {
            if v > global_best_val {
                global_best_val = v;
                global_best_idx = i;
            }
        }
        let out_of_band_val = global_best_val + log_tiny;

        for sj in 0..2 {
            let (log_sw0, log_sw1) = if sj == 0 {
                (log_stay, log_switch)
            } else {
                (log_switch, log_stay)
            };
            let dst_off = sj * n_pitch_bins;
            for pj in 0..n_pitch_bins {
                let lo = pj.saturating_sub(half);
                let hi = (pj + half + 1).min(n_pitch_bins);
                let band_log = &log_pitch_t[pj * band_width..pj * band_width + (hi - lo)];

                let mut best_val = out_of_band_val;
                let mut best_state = global_best_idx;

                // Source si = 0 (voiced states `lo..hi`)
                for (offset, &lp) in band_log.iter().enumerate() {
                    let i = lo + offset;
                    let val = prev_col[i] + (log_sw0 + lp).max(log_tiny);
                    if val > best_val || (val == best_val && i < best_state) {
                        best_val = val;
                        best_state = i;
                    }
                }
                // Source si = 1 (unvoiced states `n_pitch_bins + lo .. n_pitch_bins + hi`)
                for (offset, &lp) in band_log.iter().enumerate() {
                    let i = n_pitch_bins + lo + offset;
                    let val = prev_col[i] + (log_sw1 + lp).max(log_tiny);
                    if val > best_val || (val == best_val && i < best_state) {
                        best_val = val;
                        best_state = i;
                    }
                }

                let j = dst_off + pj;
                curr_col[j] = best_val + log_obs_frame[j];
                bp_row[j] = best_state as u32;
            }
        }
        std::mem::swap(&mut prev_col, &mut curr_col);
    }

    // Backtrack optimal state sequence.
    let mut states = vec![0usize; n_frames];
    let mut best_final = 0usize;
    let mut best_val = Float::NEG_INFINITY;
    for (s, &v) in prev_col.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_final = s;
        }
    }
    states[n_frames - 1] = best_final;
    for t in (0..n_frames - 1).rev() {
        states[t] = backptr[(t + 1) * ns + states[t + 1]] as usize;
    }

    // Decode states to f0
    let freqs: Vec<Float> = (0..n_pitch_bins)
        .map(|i| fmin * 2.0_f32.powf(i as Float / (12.0 * n_bins_per_semitone as Float)))
        .collect();

    let mut f0 = Array1::<Float>::from_elem(n_frames, Float::NAN);
    let mut voiced_flag = Array1::<bool>::from_elem(n_frames, false);

    for t in 0..n_frames {
        let s = states[t];
        if s < n_pitch_bins {
            f0[t] = freqs[s];
            voiced_flag[t] = true;
        }
    }

    Ok((f0, voiced_flag, voiced_prob))
}

/// Regularized incomplete beta function I_x(a, b) via continued fractions.
fn beta_inc(x: Float, a: Float, b: Float) -> Float {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if x > (a + 1.0) / (a + b + 2.0) {
        return 1.0 - beta_inc(1.0 - x, b, a);
    }
    let lbeta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    let front = (x.ln() * a + (1.0 - x).ln() * b - lbeta).exp() / a;

    let mut c = 1.0_f32;
    let mut d = 1.0 - (a + b) * x / (a + 1.0);
    if d.abs() < 1e-30 {
        d = 1e-30;
    }
    d = 1.0 / d;
    let mut f = d;
    for m in 1..200 {
        let mf = m as Float;
        let num = mf * (b - mf) * x / ((a + 2.0 * mf - 1.0) * (a + 2.0 * mf));
        d = 1.0 + num * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + num / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        f *= c * d;
        let num = -(a + mf) * (a + b + mf) * x / ((a + 2.0 * mf) * (a + 2.0 * mf + 1.0));
        d = 1.0 + num * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + num / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-12 {
            break;
        }
    }
    front * f
}

/// Log-gamma via Lanczos approximation.
fn ln_gamma(x: Float) -> Float {
    if x <= 0.0 {
        return Float::INFINITY;
    }
    let g = 7.0;
    let c = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if x < 0.5 {
        let s = c[1..]
            .iter()
            .enumerate()
            .fold(c[0], |a, (i, &cv)| a + cv / ((1.0 - x) + i as Float + 1.0));
        let t = (1.0 - x) + g + 0.5;
        PI.ln() - (PI * x).sin().ln() - s.ln() - t.ln() * ((1.0 - x) + 0.5) + t
    } else {
        let xx = x - 1.0;
        let s = c[1..]
            .iter()
            .enumerate()
            .fold(c[0], |a, (i, &cv)| a + cv / (xx + i as Float + 1.0));
        let t = xx + g + 0.5;
        0.5 * (2.0 * PI).ln() + t.ln() * (xx + 0.5) - t + s.ln()
    }
}

/// Compute cumulative mean normalized difference function (direct reference, used in tests).
#[cfg(test)]
fn cumulative_mean_normalized_difference(frame: ArrayView1<Float>, tau_max: usize) -> Vec<Float> {
    let n = frame.len();
    let w = tau_max + 1;

    // Difference function: d[tau] = sum_j (x[j] - x[j+tau])^2, with zeros past
    // the frame as in librosa. Without `tail` long lags sum fewer terms and
    // noise reads as a low pitch.
    let mut d = vec![0.0; w];
    let mut tail = 0.0;

    for tau in 1..w {
        let mut sum = 0.0;
        for j in 0..n - tau {
            let diff = frame[j] - frame[j + tau];
            sum += diff * diff;
        }
        tail += frame[n - tau] * frame[n - tau];
        d[tau] = sum + tail;
    }

    // Cumulative mean normalization
    let mut cmndf = vec![0.0; w];
    cmndf[0] = 1.0;
    let mut running_sum = 0.0;

    for tau in 1..w {
        running_sum += d[tau];
        if running_sum > 0.0 {
            cmndf[tau] = d[tau] * tau as Float / running_sum;
        } else {
            cmndf[tau] = 1.0;
        }
    }

    cmndf
}

/// Parabolic interpolation around a minimum for sub-sample accuracy.
fn parabolic_interpolation(data: &[Float], idx: usize) -> (Float, Float) {
    if idx == 0 || idx >= data.len() - 1 {
        return (idx as Float, data[idx]);
    }

    let a = data[idx - 1];
    let b = data[idx];
    let c = data[idx + 1];

    let denom = 2.0 * (a + c - 2.0 * b);
    if denom.abs() < 1e-15 {
        return (idx as Float, b);
    }

    let delta = (a - c) / denom;
    let refined_idx = idx as Float + delta;
    let refined_val = b - 0.25 * (a - c) * delta;

    (refined_idx, refined_val)
}

// ============================================================
// Tuning estimation
// ============================================================

/// Estimate the tuning of a signal in fractional bins.
///
/// Takes the clear peaks of the spectrum as librosa does: 150-4000 Hz, above a
/// tenth of the loudest peak of the frame, and not below the median of those.
///
/// Returns tuning deviation from A440 in fractions of a bin.
pub fn estimate_tuning(
    y: Option<ArrayView1<Float>>,
    sr: u32,
    n_fft: Option<usize>,
    resolution: Option<Float>,
    bins_per_octave: Option<usize>,
) -> Result<Float> {
    let Some(y) = y else {
        return Ok(0.0);
    };
    let (pitches, mags) = piptrack(y, sr, n_fft.unwrap_or(2048), None)?;

    let mut peaks: Vec<(Float, Float)> = Vec::new();
    for (pitches, mags) in pitches.columns().into_iter().zip(mags.columns()) {
        let floor = 0.1 * mags.iter().copied().fold(0.0, Float::max);
        peaks.extend(
            pitches
                .iter()
                .copied()
                .zip(mags.iter().copied())
                .filter(|&(pitch, mag)| (150.0..4000.0).contains(&pitch) && mag > floor),
        );
    }

    peaks.sort_by(|a, b| a.1.total_cmp(&b.1));
    let pitches: Vec<Float> = peaks[peaks.len() / 2..].iter().map(|p| p.0).collect();

    pitch_tuning(&pitches, resolution, bins_per_octave)
}

/// Estimate tuning from a collection of pitch values.
///
/// Returns the commonest deviation from A440 in fractions of a bin, from -0.5
/// up to 0.5, in steps of `resolution` (default 0.01).
pub fn pitch_tuning(
    pitches: &[Float],
    resolution: Option<Float>,
    bins_per_octave: Option<usize>,
) -> Result<Float> {
    let bpo = bins_per_octave.unwrap_or(12) as Float;
    let resolution = resolution.unwrap_or(0.01);
    if !(resolution > 0.0 && resolution < 1.0) {
        return Err(SonaraError::InvalidParameter {
            param: "resolution",
            reason: format!("must be between 0 and 1, got {resolution}"),
        });
    }
    let n_steps = (1.0 / resolution).ceil();

    // Histogram step of each deviation, counted from -0.5
    let mut steps: Vec<Float> = pitches
        .iter()
        .filter(|&&p| p > 0.0 && p.is_finite())
        .map(|&p| {
            let bin = bpo * (p / 440.0).log2();
            ((bin + 0.5).rem_euclid(1.0) * n_steps).floor()
        })
        .collect();
    steps.sort_by(Float::total_cmp);

    // The fullest step; the lowest one on a tie
    let (step, _) = steps
        .chunk_by(|a, b| a == b)
        .fold((0.5 * n_steps, 0), |best, run| {
            if run.len() > best.1 {
                (run[0], run.len())
            } else {
                best
            }
        });
    Ok(step / n_steps - 0.5)
}
/// Pitch tracking via parabolic interpolation of STFT peaks.
///
/// Returns `(pitches, magnitudes)` each of shape `(n_bins, n_frames)`.
pub fn piptrack(
    y: ArrayView1<Float>,
    sr: u32,
    n_fft: usize,
    hop_length: Option<usize>,
) -> Result<(Array2<Float>, Array2<Float>)> {
    let window = WindowSpec::Named("hann".into());
    let s = spectrum::stft(y, n_fft, hop_length, None, &window, true, PadMode::Constant)?;

    let n_bins = s.nrows();
    let n_frames = s.ncols();
    let sr_f = sr as Float;

    let mag = s.mapv(|c| c.norm());
    let fft_freqs = convert::fft_frequencies(sr_f, n_fft);

    let mut pitches = Array2::<Float>::zeros((n_bins, n_frames));
    let mut magnitudes = Array2::<Float>::zeros((n_bins, n_frames));

    for t in 0..n_frames {
        for i in 1..n_bins - 1 {
            // Is this a local maximum?
            if mag[(i, t)] > mag[(i - 1, t)] && mag[(i, t)] > mag[(i + 1, t)] {
                // Parabolic interpolation
                let alpha = mag[(i - 1, t)].ln();
                let beta = mag[(i, t)].ln();
                let gamma = mag[(i + 1, t)].ln();

                let denom = 2.0 * (alpha + gamma - 2.0 * beta);
                if denom.abs() > 1e-10 {
                    let delta = (alpha - gamma) / denom;
                    let freq = fft_freqs[i] + delta * sr_f / n_fft as Float;
                    if freq > 0.0 {
                        pitches[(i, t)] = freq;
                        magnitudes[(i, t)] = mag[(i, t)];
                    }
                }
            }
        }
    }

    Ok((pitches, magnitudes))
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn sine_signal(freq: Float, sr: u32, duration_secs: Float) -> Array1<Float> {
        let n = (sr as Float * duration_secs) as usize;
        Array1::from_shape_fn(n, |i| (2.0 * PI * freq * i as Float / sr as Float).sin())
    }

    #[test]
    fn test_yin_pure_tone() {
        let y = sine_signal(440.0, 22050, 2.0);
        // Use a large frame to capture multiple periods of 440 Hz
        let f0 = yin(y.view(), 80.0, 2000.0, 22050, 4096, None, 0.5).unwrap();
        assert!(!f0.is_empty());

        // Find frames where we got a valid estimate
        let valid: Vec<Float> = f0
            .iter()
            .copied()
            .filter(|v| !v.is_nan() && *v > 0.0)
            .collect();

        assert!(
            !valid.is_empty(),
            "YIN should detect at least some f0 values"
        );

        // Median should be near 440 Hz
        let mut sorted = valid.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = sorted[sorted.len() / 2];
        assert!(
            (median - 440.0).abs() < 20.0,
            "median f0 expected ~440 Hz, got {median} Hz"
        );
    }

    #[test]
    fn test_yin_silence() {
        let y = Array1::<Float>::zeros(22050);
        let f0 = yin(y.view(), 80.0, 2000.0, 22050, 2048, None, 0.3).unwrap();
        // All frames should have the same f0 (silence has no clear pitch)
        // The important thing is it doesn't crash
        assert!(!f0.is_empty());
    }

    #[test]
    fn test_pyin_pure_tone() {
        let y = sine_signal(440.0, 22050, 2.0);
        let (f0, voiced, voiced_prob) = pyin(y.view(), 80.0, 2000.0, 22050, 4096, None).unwrap();

        assert_eq!(f0.len(), voiced.len());
        assert_eq!(f0.len(), voiced_prob.len());

        // pYIN should return arrays of the correct length
        assert!(!f0.is_empty());
        // Voiced probability should have some non-zero values for a pure tone
        let max_prob = voiced_prob.iter().copied().fold(0.0_f32, Float::max);
        assert!(
            max_prob > 0.0,
            "some voiced probability should be non-zero for a pure tone"
        );

        // Voiced f0 values should be near 440
        let valid_f0: Vec<Float> = f0
            .iter()
            .zip(voiced.iter())
            .filter(|(_, &v)| v)
            .map(|(&f, _)| f)
            .filter(|f| !f.is_nan())
            .collect();

        let close_to_440 = valid_f0.iter().filter(|&&f| (f - 440.0).abs() < 5.0).count();
        assert!(
            close_to_440 * 10 > f0.len() * 9,
            "{close_to_440} of {} frames near 440 Hz",
            f0.len()
        );
    }

    #[test]
    fn test_pyin_silence_is_unvoiced_and_keeps_the_pitch_around_it() {
        let tone = sine_signal(660.0, 22050, 0.4) * 0.3;
        let gap = Array1::<Float>::zeros(2600);
        let y = ndarray::concatenate![ndarray::Axis(0), tone, gap, tone];
        let (f0, voiced, _) = pyin(y.view(), 300.0, 1000.0, 22050, 2048, None).unwrap();

        // Hop 512: frame 20 lies wholly in the gap.
        assert!(!voiced[20] && f0[20].is_nan());
        let near = f0.iter().filter(|&&f| (f - 660.0).abs() < 10.0).count();
        let n_voiced = voiced.iter().filter(|&&v| v).count();
        assert_eq!(near, n_voiced, "every voiced frame reads 660 Hz: {f0}");
        assert!(n_voiced + 4 > f0.len(), "{n_voiced} of {} voiced", f0.len());

        let silence = Array1::<Float>::zeros(4096);
        let (f0, voiced, prob) = pyin(silence.view(), 300.0, 1000.0, 22050, 2048, None).unwrap();
        assert!(voiced.iter().all(|&v| !v));
        assert!(f0.iter().all(|f| f.is_nan()));
        assert!(prob.iter().all(|&p| p == 0.0));
    }

    #[test]
    fn test_pyin_voiced_probability() {
        let y = sine_signal(440.0, 22050, 1.0);
        let (_, _, voiced_prob) = pyin(y.view(), 80.0, 2000.0, 22050, 2048, None).unwrap();

        // Voiced probability should be high for a clean sine
        let mid = voiced_prob.len() / 2;
        assert!(
            voiced_prob[mid] > 0.3,
            "voiced prob at center: {}",
            voiced_prob[mid]
        );
    }

    #[test]
    fn test_estimate_tuning_of_a_detuned_a4() {
        for expected in [0.0, 0.27, -0.35] {
            let y = sine_signal(440.0 * 2.0_f32.powf(expected / 12.0), 22050, 2.0);
            let tuning = estimate_tuning(Some(y.view()), 22050, None, None, None).unwrap();
            assert_abs_diff_eq!(tuning, expected, epsilon = 0.02);
        }
    }

    #[test]
    fn test_estimate_tuning_ignores_bass_and_weak_peaks() {
        let note = |semitones: Float, gain: Float| {
            sine_signal(440.0 * 2.0_f32.powf(semitones / 12.0), 22050, 2.0) * gain
        };
        let loud_bass = note(0.27, 0.2) + sine_signal(60.0, 22050, 2.0) * 0.4;
        let weak_notes = note(0.27, 0.3)
            + note(4.27, 0.3)
            + note(8.8, 0.08)
            + note(13.8, 0.08)
            + note(18.8, 0.08);
        for y in [loud_bass, weak_notes] {
            let tuning = estimate_tuning(Some(y.view()), 22050, None, None, None).unwrap();
            assert_abs_diff_eq!(tuning, 0.27, epsilon = 0.02);
        }
    }

    #[test]
    fn test_pitch_tuning_is_the_commonest_fraction_of_a_bin() {
        let sharp = 440.0 * 2.0_f32.powf(0.203 / 12.0);
        let pitches = [sharp, sharp * 2.0, 300.0, 310.0, 320.0];
        // The left edge of the histogram bin
        assert_abs_diff_eq!(
            pitch_tuning(&pitches, None, None).unwrap(),
            0.2,
            epsilon = 0.011
        );
        assert_abs_diff_eq!(
            pitch_tuning(&pitches, None, Some(24)).unwrap(),
            0.4,
            epsilon = 0.011
        );
        assert_abs_diff_eq!(
            pitch_tuning(&pitches, Some(0.25), None).unwrap(),
            0.0,
            epsilon = 1e-5
        );
        assert!(pitch_tuning(&pitches, Some(0.0), None).is_err());
        assert_eq!(pitch_tuning(&[Float::INFINITY], None, None).unwrap(), 0.0);
    }

    #[test]
    fn test_pitch_tuning_empty() {
        let tuning = pitch_tuning(&[], None, None).unwrap();
        assert_abs_diff_eq!(tuning, 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_piptrack_shape() {
        let y = sine_signal(440.0, 22050, 0.5);
        let (pitches, mags) = piptrack(y.view(), 22050, 2048, None).unwrap();
        assert_eq!(pitches.shape(), mags.shape());
        assert_eq!(pitches.nrows(), 1025); // 1 + n_fft/2
    }

    #[test]
    fn test_piptrack_finds_440() {
        let y = sine_signal(440.0, 22050, 1.0);
        let (pitches, mags) = piptrack(y.view(), 22050, 2048, None).unwrap();

        // Find the frame with strongest magnitude
        let mid_frame = pitches.ncols() / 2;
        let mut best_bin = 0;
        let mut best_mag = 0.0;
        for i in 0..pitches.nrows() {
            if mags[(i, mid_frame)] > best_mag {
                best_mag = mags[(i, mid_frame)];
                best_bin = i;
            }
        }

        let detected = pitches[(best_bin, mid_frame)];
        assert!(
            (detected - 440.0).abs() < 0.5,
            "expected ~440 Hz, got {detected} Hz"
        );
    }

    #[test]
    fn test_cmndf_basic() {
        // A constant signal differs only from the zeros past the frame.
        let frame = Array1::from_elem(256, 1.0);
        let cmndf = cumulative_mean_normalized_difference(frame.view(), 128);
        assert_abs_diff_eq!(cmndf[0], 1.0, epsilon = 1e-5);
        // All values should be finite
        for tau in 1..cmndf.len() {
            assert!(cmndf[tau].is_finite());
        }
    }

    #[test]
    fn test_cmndf_fft_matches_direct_within_tolerance() {
        // Compare FFT-based CMNDF against direct O(N * tau_max) reference across
        // periodic, multi-harmonic, constant, and near-silent signals.
        let n = 2048;
        let tau_max = 600;
        let plan = CmndfPlan::new(n, tau_max);
        let mut scratch = plan.make_scratch(n, tau_max);

        let signals: [Vec<Float>; 4] = [
            // Pure 440 Hz tone
            (0..n)
                .map(|i| (2.0 * PI * 440.0 * i as Float / 22050.0).sin())
                .collect(),
            // Rich harmonic signal + noise-like deterministic term
            (0..n)
                .map(|i| {
                    let t = i as Float / 22050.0;
                    0.5 * (2.0 * PI * 196.0 * t).sin()
                        + 0.3 * (2.0 * PI * 392.0 * t + 0.7).sin()
                        + 0.05 * ((i * 7919) % 101) as Float / 100.0
                })
                .collect(),
            // Constant DC signal
            vec![0.25 as Float; n],
            // Very quiet signal (tests cancellation clamping)
            (0..n)
                .map(|i| 1e-5 * (2.0 * PI * 330.0 * i as Float / 22050.0).sin())
                .collect(),
        ];

        for (case_idx, sig) in signals.iter().enumerate() {
            let direct = cumulative_mean_normalized_difference(ArrayView1::from(sig), tau_max);
            compute_cmndf_fft(sig, tau_max, &plan, &mut scratch);
            for tau in 0..=tau_max {
                let diff = (scratch.cmndf[tau] - direct[tau]).abs();
                let scale = direct[tau].abs().max(1.0);
                assert!(
                    diff <= 1e-5 * scale,
                    "case {case_idx} tau={tau}: fft={} direct={} diff={diff}",
                    scratch.cmndf[tau],
                    direct[tau]
                );
            }
        }
    }
}
