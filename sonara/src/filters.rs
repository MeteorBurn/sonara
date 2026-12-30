//! Filter bank design for spectral analysis.
//!
//! Mel, chroma, constant-Q, wavelet, and other filter banks for
//! spectral analysis. Includes get_window, window_sumsquare,
//! window_bandwidth, and cq_to_chroma.

use ndarray::{s, Array1, Array2, ArrayView2};

use crate::core::convert;
use crate::dsp::windows;
use crate::error::{Result, SonaraError};
use crate::types::{FilterBank, Float, WindowSpec};

/// Create a Mel filter bank.
///
/// Returns a matrix of shape `(n_mels, 1 + n_fft/2)` where each row is a
/// triangular mel-scale filter.
///
/// - `sr`: Sample rate of the audio
/// - `n_fft`: FFT window size
/// - `n_mels`: Number of mel bands
/// - `fmin`: Minimum frequency (Hz)
/// - `fmax`: Maximum frequency (Hz). 0 means sr/2.
/// - `htk`: Use HTK formula (default false = Slaney)
/// - `norm`: "slaney" for area normalization, "" for none
pub fn mel(
    sr: Float,
    n_fft: usize,
    n_mels: usize,
    fmin: Float,
    fmax: Float,
    htk: bool,
    norm: &str,
) -> FilterBank {
    let fmax = if fmax <= 0.0 { sr / 2.0 } else { fmax };
    let n_bins = 1 + n_fft / 2;

    // Compute mel points: n_mels + 2 points (includes edges)
    let mel_min = convert::hz_to_mel(fmin, htk);
    let mel_max = convert::hz_to_mel(fmax, htk);

    let n_points = n_mels + 2;
    let mel_points: Vec<Float> = (0..n_points)
        .map(|i| mel_min + (mel_max - mel_min) * i as Float / (n_points - 1) as Float)
        .collect();

    // Convert mel points to Hz
    let hz_points: Vec<Float> = mel_points
        .iter()
        .map(|&m| convert::mel_to_hz(m, htk))
        .collect();

    // FFT frequencies
    let fft_freqs = convert::fft_frequencies(sr, n_fft);

    let mut fb = FilterBank::zeros((n_mels, n_bins));

    for i in 0..n_mels {
        let f_left = hz_points[i];
        let f_center = hz_points[i + 1];
        let f_right = hz_points[i + 2];

        for j in 0..n_bins {
            let f = fft_freqs[j];

            if f >= f_left && f <= f_center && f_center > f_left {
                fb[(i, j)] = (f - f_left) / (f_center - f_left);
            } else if f > f_center && f <= f_right && f_right > f_center {
                fb[(i, j)] = (f_right - f) / (f_right - f_center);
            }
        }

        // Slaney normalization: divide by bandwidth (area = 1)
        if norm == "slaney" {
            let bandwidth = hz_points[i + 2] - hz_points[i];
            if bandwidth > 0.0 {
                let enorm = 2.0 / bandwidth;
                fb.row_mut(i).mapv_inplace(|v| v * enorm);
            }
        }
    }

    fb
}

/// Create a chroma filter bank.
///
/// Maps DFT bins to chroma (pitch class) bins.
/// Returns shape `(n_chroma, 1 + n_fft/2)`. Each column is divided by its sum, where
/// `librosa.filters.chroma` divides by the root of its squares.
pub fn chroma(sr: Float, n_fft: usize, n_chroma: usize, tuning: Float) -> FilterBank {
    let n_bins = 1 + n_fft / 2;
    let fft_freqs = convert::fft_frequencies(sr, n_fft);

    let mut fb = FilterBank::zeros((n_chroma, n_bins));

    // librosa `filters.chroma` soft assignment (librosa 0.10). Each FFT bin's
    // energy is spread over pitch classes with a Gaussian over the wrapped
    // chroma-bin distance, scaled by the bin's WIDTH in chroma units — a bass
    // bin at 44.1k/n_fft=2048 spans ~2.7 semitones and must feed every class it
    // covers, not just its two nearest (which biased bass-heavy real music).
    //
    // `frqbins[k]` = position of FFT bin k in chroma-bin units (octaves*n_chroma)
    // relative to A. We need one bin past Nyquist (index n_bins = n_fft/2 + 1)
    // so the last kept column has a forward difference for its bin width.
    let ncf = n_chroma as Float;
    // C-based row offset: librosa computes A-based weights then rolls rows by
    // -3*(n_chroma/12) so row 0 = C. Fold that shift into the class index here
    // (sonara's rows are C-based: A440 -> row 9, C261.63 -> row 0).
    let roll = 3.0 * (n_chroma / 12) as Float;
    let n_chroma2 = (ncf / 2.0).round();
    let frqbins: Vec<Float> = (0..=n_bins)
        .map(|k| {
            let freq = k as Float * sr / n_fft as Float;
            if freq <= 0.0 {
                0.0 // DC placeholder; column 0 is left at zero below
            } else {
                ncf * convert::hz_to_octs(freq, tuning, n_chroma, None)
            }
        })
        .collect();

    for j in 1..n_bins {
        // Skip DC (column 0 stays zero, matching sonara's convention).
        // Bin width in chroma units, clamped to >= 1 like librosa.
        let binwidth = (frqbins[j + 1] - frqbins[j]).max(1.0);
        for c in 0..n_chroma {
            // Distance of bin j to class c (C-based) in chroma units, wrapped
            // to (-n_chroma/2, +n_chroma/2].
            let mut d = frqbins[j] - (c as Float + roll);
            d = (d + n_chroma2 + 10.0 * ncf).rem_euclid(ncf) - n_chroma2;
            // Gaussian bump; the factor of 2 narrows it (librosa parity).
            fb[(c, j)] = (-0.5 * (2.0 * d / binwidth).powi(2)).exp();
        }
    }

    // Normalize each column
    for j in 0..n_bins {
        let col_sum: Float = fb.column(j).sum();
        if col_sum > 0.0 {
            fb.column_mut(j).mapv_inplace(|v| v / col_sum);
        }
    }

    // Octave-domain weighting (librosa parity): Gaussian over octaves centred at
    // ctroct=5.0 (~880 Hz) with octwidth=2.0, suppressing the sr-dependent high
    // band that otherwise floods chroma with broadband energy at sr > 22050.
    // Without this, every FFT bin up to sr/2 contributes fully and real-music
    // chroma collapses toward a single class at 44.1k/48k.
    let ctroct: Float = 5.0;
    let octwidth: Float = 2.0;
    for j in 1..n_bins {
        let freq = fft_freqs[j];
        if freq <= 0.0 {
            continue;
        }
        let octs = convert::hz_to_octs(freq, tuning, n_chroma, None);
        let w = (-0.5 * ((octs - ctroct) / octwidth).powi(2)).exp();
        fb.column_mut(j).mapv_inplace(|v| v * w);
    }

    fb
}

/// The rows of a filterbank in sparse form, in row order: the index of the first positive
/// weight and the weights from it up to the last positive one.
pub(crate) fn sparse_rows(filterbank: ArrayView2<Float>) -> Vec<(usize, Vec<Float>)> {
    (0..filterbank.nrows())
        .map(|m| {
            let row = filterbank.row(m);
            let first = row.iter().position(|&v| v > 0.0).unwrap_or(0);
            let last = row.iter().rposition(|&v| v > 0.0).unwrap_or(0);
            if first > last {
                (0, vec![])
            } else {
                (first, row.slice(s![first..=last]).to_vec())
            }
        })
        .collect()
}

/// Compute constant-Q filter lengths for given frequencies.
///
/// Returns the filter lengths (in samples) for each CQ frequency.
pub fn constant_q_lengths(
    sr: Float,
    fmin: Float,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: Float,
    window: &str,
) -> Result<Array1<Float>> {
    let q = filter_scale / (2.0_f32.powf(1.0 / bins_per_octave as Float) - 1.0);
    let freqs = convert::cqt_frequencies(n_bins, fmin, bins_per_octave);

    let bw = window_bandwidth_by_name(window);

    Ok(freqs.mapv(|f| q * sr / (f * bw)))
}

/// Get a window function by specification.
///
/// Wraps `dsp::windows::get_window` with a convenient interface.
pub fn get_window(window: &WindowSpec, n: usize, fftbins: bool) -> Result<Array1<Float>> {
    windows::get_window(window, n, fftbins)
}

/// Compute the bandwidth of a window function in bins.
fn window_bandwidth_by_name(window: &str) -> Float {
    match window.to_lowercase().as_str() {
        "hann" | "hanning" => 1.5018,
        "hamming" => 1.3629,
        "blackman" => 1.7268,
        "blackmanharris" => 2.0044,
        "bartlett" | "triangular" => 1.3333,
        "kaiser" => 1.7029, // default beta
        "flattop" => 3.7702,
        "boxcar" | "rectangular" | "ones" => 1.0,
        _ => 1.5018, // default to Hann
    }
}

/// Return the bandwidth of a window function.
pub fn window_bandwidth(window: &str, n: usize) -> Float {
    let _ = n;
    window_bandwidth_by_name(window)
}

/// Compute the sum-of-squares envelope of a window function.
///
/// Used to verify the Constant Overlap-Add (COLA) condition for ISTFT.
///
/// Returns an array of length `n_fft` representing the normalized
/// sum-of-squared window values across all frames.
pub fn window_sumsquare(
    window: &WindowSpec,
    n_frames: usize,
    hop_length: usize,
    win_length: usize,
    n_fft: usize,
) -> Result<Array1<Float>> {
    let win = get_window(window, win_length, true)?;

    // Pad window to n_fft
    let win_padded = crate::util::utils::pad_center(win.view(), n_fft)?;
    let win_sq = win_padded.mapv(|v| v * v);

    let output_len = n_fft + hop_length * (n_frames - 1);
    let mut wss = Array1::<Float>::zeros(output_len);

    for t in 0..n_frames {
        let offset = t * hop_length;
        for i in 0..n_fft {
            if offset + i < output_len {
                wss[offset + i] += win_sq[i];
            }
        }
    }

    Ok(wss)
}

/// Nominal C1 frequency in Hz (`440 * 2^((24 - 69) / 12)`).
pub(crate) const C1_HZ_F64: f64 = 32.703_195_662_574_83;

/// Map pitch or constant-Q bins onto chroma pitch classes.
///
/// Builds a binary `(n_chroma, n_input)` matrix folding bins spaced at
/// `bins_per_octave` into `n_chroma` pitch classes (`m = bins_per_octave / n_chroma`),
/// centred on the nearest semitone (Bello & Pickens 2005; Harte 2010; Müller & Ewert 2011):
///
/// - `o = floor((midi(fmin) - base) * bins_per_octave / 12 + 0.5)` in `f64`
/// - `class(k) = floor((o + k + floor(m / 2)) / m) mod n_chroma`
///
/// `fmin` MUST be the nominal (untuned) lowest frequency; tuning shifts only
/// the CQT/VQT frequency grid, never the chroma mapping. `base` is the pitch
/// class of row 0 in `0..12` (`0` = C, `9` = A).
///
/// # Errors
/// Returns [`SonaraError::InvalidParameter`] if `n_input == 0`,
/// `bins_per_octave == 0`, `n_chroma == 0`, `bins_per_octave` is not an
/// integer multiple of `n_chroma`, `base >= 12`, or `fmin` is not finite and > 0.
pub fn pitch_to_chroma(
    n_input: usize,
    bins_per_octave: usize,
    n_chroma: usize,
    fmin: Option<Float>,
    base: usize,
) -> Result<FilterBank> {
    if n_input == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_input",
            reason: "must be > 0".into(),
        });
    }
    if bins_per_octave == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "bins_per_octave",
            reason: "must be > 0".into(),
        });
    }
    if n_chroma == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_chroma",
            reason: "must be > 0".into(),
        });
    }
    if !bins_per_octave.is_multiple_of(n_chroma) {
        return Err(SonaraError::InvalidParameter {
            param: "bins_per_octave",
            reason: format!(
                "must be an integer multiple of n_chroma ({n_chroma}), got {bins_per_octave}"
            ),
        });
    }
    if base >= 12 {
        return Err(SonaraError::InvalidParameter {
            param: "base",
            reason: format!("must be in 0..12, got {base}"),
        });
    }
    let fmin_f64 = fmin.map(f64::from).unwrap_or(C1_HZ_F64);
    if !fmin_f64.is_finite() || fmin_f64 <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "fmin",
            reason: format!("must be a finite frequency > 0, got {fmin_f64}"),
        });
    }

    let midi_fmin = 69.0 + 12.0 * (fmin_f64 / 440.0).log2();
    let offset = ((midi_fmin - base as f64) * (bins_per_octave as f64) / 12.0 + 0.5).floor() as i64;
    let m = (bins_per_octave / n_chroma) as i64;
    let half_m = m / 2;
    let n_i64 = n_chroma as i64;

    let mut fb = FilterBank::zeros((n_chroma, n_input));
    for k in 0..n_input {
        let class = (offset + k as i64 + half_m)
            .div_euclid(m)
            .rem_euclid(n_i64) as usize;
        fb[(class, k)] = 1.0;
    }

    Ok(fb)
}

/// Map CQT bins to chroma (base C).
///
/// Delegates to [`pitch_to_chroma`] with `base = 0` (C).
///
/// # Errors
/// Returns [`SonaraError::InvalidParameter`] under the same conditions as
/// [`pitch_to_chroma`].
pub fn cq_to_chroma(
    n_input: usize,
    bins_per_octave: usize,
    n_chroma: usize,
    fmin: Option<Float>,
) -> Result<FilterBank> {
    pitch_to_chroma(n_input, bins_per_octave, n_chroma, fmin, 0)
}

/// Create a checkerboard kernel for structural novelty detection (Foote 2000; FMP 4.4.1).
///
/// Builds an `n × n` matrix `K(k, l) = sgn(k) * sgn(l) * w(k) * w(l)` where `k, l` are
/// measured from `(n - 1) / 2`. When `var` is `Some(v)`, `w(k) = exp(-k^2 / (2 * s^2))`
/// with `s = v * (n - 1) / 2` (default `Some(0.5)`); when `var` is `None`, `w(k) = 1`
/// (boxcar). When `normalize` is true, divides by `sum |K|` (for `n == 1`, returns `[[0]]`).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `n == 0` or `var` is `Some(v)` with
/// `!v.is_finite() || v <= 0.0`.
pub fn checkerboard_kernel(n: usize, var: Option<Float>, normalize: bool) -> Result<Array2<Float>> {
    if n == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n",
            reason: "must be > 0".into(),
        });
    }
    if let Some(v) = var {
        if !v.is_finite() || v <= 0.0 {
            return Err(SonaraError::InvalidParameter {
                param: "var",
                reason: format!("must be finite and > 0, got {v}"),
            });
        }
    }
    if n == 1 {
        return Ok(Array2::zeros((1, 1)));
    }

    let half = (n - 1) as f64 * 0.5;
    let sigma = var.map(|v| f64::from(v) * half);
    let mut vec = Vec::with_capacity(n);
    for i in 0..n {
        let x = i as f64 - half;
        let sgn = if x < 0.0 {
            -1.0
        } else if x > 0.0 {
            1.0
        } else {
            0.0
        };
        let w = match sigma {
            Some(s) => (-(x * x) / (2.0 * s * s)).exp(),
            None => 1.0,
        };
        vec.push(sgn * w);
    }

    let mut k_f64 = Array2::<f64>::zeros((n, n));
    let mut abs_sum = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let val = vec[i] * vec[j];
            k_f64[(i, j)] = val;
            abs_sum += val.abs();
        }
    }

    if normalize && abs_sum > 0.0 {
        let inv = 1.0 / abs_sum;
        k_f64.mapv_inplace(|v| v * inv);
    }

    Ok(k_f64.mapv(|v| v as Float))
}

/// Quintic B-spline basis function `b5(x)` with support `(-3, 3)`.
#[inline]
fn quintic_bspline(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 {
        let a2 = a * a;
        let a4 = a2 * a2;
        (66.0 - 60.0 * a2 + 30.0 * a4 - 10.0 * a4 * a) / 120.0
    } else if a < 2.0 {
        let a2 = a * a;
        let a3 = a2 * a;
        let a4 = a2 * a2;
        let a5 = a4 * a;
        (51.0 + 75.0 * a - 210.0 * a2 + 150.0 * a3 - 45.0 * a4 + 5.0 * a5) / 120.0
    } else if a < 3.0 {
        let d = 3.0 - a;
        let d2 = d * d;
        (d2 * d2 * d) / 120.0
    } else {
        0.0
    }
}

/// Mirror index `q` into `0..n` without repeating the edge (period `2 * (n - 1)`).
#[inline]
fn mirror_index(q: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = (2 * (n - 1)) as isize;
    let r = q.rem_euclid(period) as usize;
    if r >= n {
        2 * (n - 1) - r
    } else {
        r
    }
}

/// Build an exact closed-form rotated diagonal filter kernel (`Q-039` item 10 repair).
///
/// Places a symmetric window of length `n` on the main diagonal and evaluates its exact
/// quintic B-spline rotation (`scipy.ndimage.rotate(order=5, prefilter=False)` closed form)
/// at `slope` (rows per column, default `1.0`) or `angle` (radians, overrides `slope`),
/// clips negative values, normalizes to unit sum, and optionally subtracts the mean
/// (`zero_mean`).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `n == 0`, `slope <= 0` or non-finite (when
/// `angle` is `None`), `angle` is non-finite, the window is invalid, or the window sums to
/// zero (e.g., Hann with `n == 2`).
pub fn diagonal_filter(
    window: &WindowSpec,
    n: usize,
    slope: Float,
    angle: Option<Float>,
    zero_mean: bool,
) -> Result<Array2<Float>> {
    if n == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n",
            reason: "must be > 0".into(),
        });
    }
    let theta = match angle {
        Some(a) => {
            if !a.is_finite() {
                return Err(SonaraError::InvalidParameter {
                    param: "angle",
                    reason: format!("must be finite, got {a}"),
                });
            }
            std::f64::consts::FRAC_PI_4 - f64::from(a)
        }
        None => {
            if !slope.is_finite() || slope <= 0.0 {
                return Err(SonaraError::InvalidParameter {
                    param: "slope",
                    reason: format!("must be finite and > 0, got {slope}"),
                });
            }
            std::f64::consts::FRAC_PI_4 - f64::from(slope).atan()
        }
    };

    let win = windows::get_window(window, n, false)?;
    let w: Vec<f64> = win.iter().map(|&v| f64::from(v)).collect();
    let w_sum: f64 = w.iter().sum();
    if !w_sum.is_finite() || w_sum <= 1e-12 {
        return Err(SonaraError::InvalidParameter {
            param: "window",
            reason: format!("window of length {n} has non-positive sum ({w_sum})"),
        });
    }

    let mut k_f64 = if theta.abs() < 1.1e-5 {
        let mut mat = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            mat[(i, i)] = w[i];
        }
        mat
    } else {
        let c = theta.cos();
        let s = theta.sin();
        let m = (n as f64 * (c.abs() + s.abs()) + 0.5).floor() as usize;
        let mh = (m - 1) as f64 * 0.5;
        let h = (n - 1) as f64 * 0.5;
        let max_coord = (n - 1) as f64;
        let mut mat = Array2::<f64>::zeros((m, m));

        for yi in 0..m {
            let y = yi as f64 - mh;
            for xi in 0..m {
                let x = xi as f64 - mh;
                let u = c * y + s * x + h;
                let v = -s * y + c * x + h;
                if u < 0.0 || u > max_coord || v < 0.0 || v > max_coord {
                    continue;
                }
                // `quintic_bspline(z - q)` is non-zero only for `|z - q| < 3` (at most 6 q).
                let u0 = u.floor() as isize - 2;
                let v0 = v.floor() as isize - 2;
                let mut u_taps = [(0usize, 0.0_f64); 6];
                let mut v_taps = [(0usize, 0.0_f64); 6];
                for step in 0..6 {
                    let qu = u0 + step as isize;
                    let qv = v0 + step as isize;
                    u_taps[step] = (mirror_index(qu, n), quintic_bspline(u - qu as f64));
                    v_taps[step] = (mirror_index(qv, n), quintic_bspline(v - qv as f64));
                }
                let mut val = 0.0_f64;
                for &(ku, bu) in &u_taps {
                    if bu == 0.0 {
                        continue;
                    }
                    let wbu = w[ku] * bu;
                    for &(kv, bv) in &v_taps {
                        if kv == ku {
                            val += wbu * bv;
                        }
                    }
                }
                mat[(yi, xi)] = val;
            }
        }
        mat
    };

    let mut total = 0.0_f64;
    for v in k_f64.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
        total += *v;
    }
    if total <= 0.0 || !total.is_finite() {
        return Err(SonaraError::InvalidParameter {
            param: "window",
            reason: "rotated diagonal filter summed to zero".into(),
        });
    }
    let inv = 1.0 / total;
    k_f64.mapv_inplace(|v| v * inv);
    if zero_mean {
        let mean = 1.0 / (k_f64.len() as f64);
        k_f64.mapv_inplace(|v| v - mean);
    }

    Ok(k_f64.mapv(|v| v as Float))
}

/// Create a semitone filter bank.
pub fn semitone_filterbank(
    sr: Float,
    n_fft: usize,
    n_bands: usize,
    fmin: Float,
) -> Result<FilterBank> {
    let freqs = convert::cqt_frequencies(n_bands, fmin, 12);
    let n_bins = 1 + n_fft / 2;
    let fft_freqs = convert::fft_frequencies(sr, n_fft);

    let mut fb = FilterBank::zeros((n_bands, n_bins));

    for i in 0..n_bands {
        let f_center = freqs[i];
        let f_lower = f_center / 2.0_f32.powf(1.0 / 24.0);
        let f_upper = f_center * 2.0_f32.powf(1.0 / 24.0);

        for j in 0..n_bins {
            let f = fft_freqs[j];
            if f >= f_lower && f < f_center {
                fb[(i, j)] = (f - f_lower) / (f_center - f_lower);
            } else if f >= f_center && f <= f_upper {
                fb[(i, j)] = (f_upper - f) / (f_upper - f_center);
            }
        }
    }

    Ok(fb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_mel_filterbank_shape() {
        let fb = mel(22050.0, 2048, 128, 0.0, 0.0, false, "slaney");
        assert_eq!(fb.shape(), &[128, 1025]);
    }

    #[test]
    fn test_mel_filterbank_nonnegative() {
        let fb = mel(22050.0, 2048, 128, 0.0, 0.0, false, "slaney");
        for &v in fb.iter() {
            assert!(v >= 0.0, "mel filterbank values must be non-negative");
        }
    }

    #[test]
    fn test_mel_filterbank_triangular() {
        let fb = mel(22050.0, 2048, 40, 0.0, 0.0, false, "");
        // Each row should rise then fall (triangular shape)
        for i in 0..40 {
            let row = fb.row(i);
            let nonzero: Vec<Float> = row.iter().copied().filter(|&v| v > 0.0).collect();
            if nonzero.len() >= 3 {
                // Find peak
                let max_val = nonzero.iter().copied().fold(0.0_f32, Float::max);
                let peak_idx = nonzero.iter().position(|&v| v == max_val).unwrap();
                // Values before peak should be ascending
                for j in 1..peak_idx {
                    assert!(nonzero[j] >= nonzero[j - 1] - 1e-10);
                }
                // Values after peak should be descending
                for j in (peak_idx + 1)..nonzero.len() {
                    assert!(nonzero[j] <= nonzero[j - 1] + 1e-10);
                }
            }
        }
    }

    #[test]
    fn test_mel_filterbank_slaney_normalization() {
        let fb = mel(22050.0, 2048, 40, 0.0, 0.0, false, "slaney");
        // With Slaney normalization, rows should have approximately equal area
        // (though not exactly equal because of discrete binning)
        let areas: Vec<Float> = (0..40).map(|i| fb.row(i).sum()).collect();
        for &area in &areas {
            assert!(area > 0.0, "each mel band should have positive area");
        }
    }

    #[test]
    fn test_mel_different_n_mels() {
        for n_mels in [20, 64, 128, 256] {
            let fb = mel(22050.0, 2048, n_mels, 0.0, 0.0, false, "slaney");
            assert_eq!(fb.nrows(), n_mels);
            assert_eq!(fb.ncols(), 1025);
        }
    }

    #[test]
    fn test_chroma_shape() {
        let fb = chroma(22050.0, 2048, 12, 0.0);
        assert_eq!(fb.shape(), &[12, 1025]);
    }

    #[test]
    fn test_chroma_class_mapping_pins() {
        // Pin the C-based pitch-class mapping across octaves BEFORE trusting the
        // soft assignment: the argmax row for a pure tone at a note frequency
        // must equal that note's chroma class (C=0 .. B=11). Uses a high n_fft
        // so each tone resolves cleanly into one bin/class.
        let sr = 44100.0;
        let n_fft = 16384;
        let fb = chroma(sr, n_fft, 12, 0.0);
        let fft_freqs = convert::fft_frequencies(sr, n_fft);
        // (freq, expected class): A across octaves -> 9; C -> 0; plus a spread.
        let cases = [
            (110.0_f32, 9), // A2
            (220.0, 9),     // A3
            (440.0, 9),     // A4
            (880.0, 9),     // A5
            (261.63, 0),    // C4
            (523.25, 0),    // C5
            (329.63, 4),    // E4
            (392.00, 7),    // G4
            (493.88, 11),   // B4
            (277.18, 1),    // C#4
        ];
        for (freq, expected) in cases {
            // nearest FFT bin to the tone
            let j = (freq * n_fft as Float / sr).round() as usize;
            // sanity: bin frequency within a few Hz of the target
            assert!((fft_freqs[j] - freq).abs() < sr / n_fft as Float);
            let col = fb.column(j);
            let argmax = col
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .unwrap()
                .0;
            assert_eq!(
                argmax, expected,
                "freq {freq} Hz should map to class {expected}, got {argmax}"
            );
        }
    }

    #[test]
    fn test_chroma_column_sums() {
        // After column-normalization the filterbank multiplies each column by the
        // librosa octave-domain Gaussian weight, so a column no longer sums to 1
        // but to exactly that weight (in (0, 1]) — the low/mid band near ctroct
        // stays ~1 while the sr/2 broadband band is suppressed toward 0.
        let sr = 22050.0;
        let n_fft = 2048;
        let n_chroma = 12;
        let fb = chroma(sr, n_fft, n_chroma, 0.0);
        let fft_freqs = convert::fft_frequencies(sr, n_fft);
        let ctroct: Float = 5.0;
        let octwidth: Float = 2.0;
        for j in 1..fb.ncols() {
            let col_sum: Float = fb.column(j).sum();
            if col_sum > 0.0 {
                let octs = convert::hz_to_octs(fft_freqs[j], 0.0, n_chroma, None);
                let w = (-0.5 * ((octs - ctroct) / octwidth).powi(2)).exp();
                assert_abs_diff_eq!(col_sum, w, epsilon = 1e-5);
                assert!(col_sum <= 1.0 + 1e-6);
            }
        }
    }

    #[test]
    fn test_constant_q_lengths() {
        let lengths = constant_q_lengths(22050.0, 32.7, 84, 12, 1.0, "hann").unwrap();
        assert_eq!(lengths.len(), 84);
        // Lower frequencies should have longer filters
        assert!(lengths[0] > lengths[83]);
    }

    #[test]
    fn test_get_window_delegates() {
        let w = get_window(&WindowSpec::Named("hann".into()), 512, true).unwrap();
        assert_eq!(w.len(), 512);
    }

    #[test]
    fn test_window_sumsquare_cola() {
        // Hann window with hop = n_fft/4 satisfies COLA
        let n_fft = 1024;
        let hop = n_fft / 4;
        let n_frames = 20;
        let wss = window_sumsquare(
            &WindowSpec::Named("hann".into()),
            n_frames,
            hop,
            n_fft,
            n_fft,
        )
        .unwrap();

        // In the middle region (away from edges), the sum-square should be constant
        let start = n_fft;
        let end = wss.len() - n_fft;
        let mid_val = wss[start + hop]; // reference value
        for i in start..end {
            assert_abs_diff_eq!(wss[i], mid_val, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_diagonal_filter() {
        let hann = WindowSpec::Named("hann".into());
        // Slope 1.0 -> exact diagonal Hann window normalized to unit sum.
        let filt = diagonal_filter(&hann, 5, 1.0, None, false).unwrap();
        assert_eq!(filt.shape(), &[5, 5]);
        assert_abs_diff_eq!(filt.sum(), 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(filt[(2, 2)], 0.5, epsilon = 1e-6);
        assert_abs_diff_eq!(filt[(1, 1)], 0.25, epsilon = 1e-6);
        assert_eq!(filt[(2, 1)], 0.0);

        // Slope 2.0 with n=51 -> shape (65, 65), unit sum, zero-mean option.
        let f2 = diagonal_filter(&hann, 51, 2.0, None, false).unwrap();
        assert_eq!(f2.shape(), &[65, 65]);
        assert_abs_diff_eq!(f2.sum(), 1.0, epsilon = 1e-5);
        let f2_zm = diagonal_filter(&hann, 51, 2.0, None, true).unwrap();
        assert_abs_diff_eq!(f2_zm.sum(), 0.0, epsilon = 1e-5);

        // Invalid args: n=0, slope<=0, Hann n=2 (zero-sum window).
        assert!(diagonal_filter(&hann, 0, 1.0, None, false).is_err());
        assert!(diagonal_filter(&hann, 5, 0.0, None, false).is_err());
        assert!(diagonal_filter(&hann, 2, 1.0, None, false).is_err());
    }

    #[test]
    fn test_checkerboard_kernel() {
        // n=1 -> [[0.0]] without NaN.
        let k1 = checkerboard_kernel(1, Some(0.5), true).unwrap();
        assert_eq!(k1.shape(), &[1, 1]);
        assert_eq!(k1[(0, 0)], 0.0);

        // n=2 boxcar -> [[0.25, -0.25], [-0.25, 0.25]].
        let k2 = checkerboard_kernel(2, None, true).unwrap();
        assert_abs_diff_eq!(k2[(0, 0)], 0.25, epsilon = 1e-6);
        assert_abs_diff_eq!(k2[(0, 1)], -0.25, epsilon = 1e-6);
        assert_abs_diff_eq!(k2[(1, 0)], -0.25, epsilon = 1e-6);
        assert_abs_diff_eq!(k2[(1, 1)], 0.25, epsilon = 1e-6);

        // Odd n=33 Gaussian -> L1 norm 1, center row/col 0, zero sum.
        let k33 = checkerboard_kernel(33, Some(0.5), true).unwrap();
        assert_eq!(k33.shape(), &[33, 33]);
        assert_abs_diff_eq!(
            k33.iter().map(|&v| f64::from(v.abs())).sum::<f64>(),
            1.0,
            epsilon = 1e-6
        );
        assert_abs_diff_eq!(k33.sum(), 0.0, epsilon = 1e-6);
        for i in 0..33 {
            assert_eq!(k33[(16, i)], 0.0);
            assert_eq!(k33[(i, 16)], 0.0);
        }

        // Invalid args
        assert!(checkerboard_kernel(0, Some(0.5), true).is_err());
        assert!(checkerboard_kernel(5, Some(0.0), true).is_err());
        assert!(checkerboard_kernel(5, Some(-1.0), true).is_err());
        assert!(checkerboard_kernel(5, Some(Float::NAN), true).is_err());
    }

    #[test]
    fn test_cq_to_chroma_shape() {
        let fb = cq_to_chroma(84, 12, 12, None).unwrap();
        assert_eq!(fb.shape(), &[12, 84]);
    }

    #[test]
    fn test_pitch_to_chroma_alignment_and_base() {
        // 36 bins/octave at C1 -> 12 classes: bin 0 is C (0), bin 1 is C (0), bin 2 is C# (1),
        // bin 35 is C (0) (the bin 1/3 semitone below C2).
        let fb = pitch_to_chroma(252, 36, 12, None, 0).unwrap();
        assert_eq!(fb.shape(), &[12, 252]);
        let argmax = |m: &FilterBank, k: usize| {
            (0..m.nrows())
                .find(|&r| m[(r, k)] == 1.0)
                .expect("exactly one class per bin")
        };
        assert_eq!(argmax(&fb, 0), 0); // C1
        assert_eq!(argmax(&fb, 1), 0); // C1 + 1/3 st
        assert_eq!(argmax(&fb, 2), 1); // C#1 - 1/3 st
        assert_eq!(argmax(&fb, 3), 1); // C#1
        assert_eq!(argmax(&fb, 35), 0); // C2 - 1/3 st
        assert_eq!(argmax(&fb, 36), 0); // C2

        // Non-C fmin: A1 = 55 Hz -> bin 0 maps to class 9 (A) with base C,
        // and class 0 with base A (9).
        let fb_a1 = pitch_to_chroma(36, 36, 12, Some(55.0), 0).unwrap();
        assert_eq!(argmax(&fb_a1, 0), 9);
        assert_eq!(argmax(&fb_a1, 9), 0); // C2 is 3 semitones = 9 bins above A1
        let fb_a1_base_a = pitch_to_chroma(36, 36, 12, Some(55.0), 9).unwrap();
        assert_eq!(argmax(&fb_a1_base_a, 0), 0);

        // F#2 = 92.4986 Hz -> pitch class 6 (F#)
        let fsharp2 = (440.0 * 2.0_f64.powf((42.0 - 69.0) / 12.0)) as Float;
        let fb_fs2 = pitch_to_chroma(48, 48, 12, Some(fsharp2), 0).unwrap();
        assert_eq!(argmax(&fb_fs2, 0), 6);

        // Even m = B / n = 2 (B=24, n=12): midpoint bin goes to upper class.
        let fb_24 = pitch_to_chroma(24, 24, 12, None, 0).unwrap();
        assert_eq!(argmax(&fb_24, 0), 0); // C1
        assert_eq!(argmax(&fb_24, 1), 1); // C1 + 0.5 st -> upper class C#
        assert_eq!(argmax(&fb_24, 2), 1); // C#1

        // Fractional semitone fmin: C1 + 1/3 st and +2/3 st at B=36.
        let c1_plus_third = (C1_HZ_F64 * 2.0_f64.powf(1.0 / 36.0)) as Float;
        let fb_third = pitch_to_chroma(6, 36, 12, Some(c1_plus_third), 0).unwrap();
        let classes_third: Vec<usize> = (0..6).map(|k| argmax(&fb_third, k)).collect();
        assert_eq!(classes_third, vec![0, 1, 1, 1, 2, 2]);

        let c1_plus_two_thirds = (C1_HZ_F64 * 2.0_f64.powf(2.0 / 36.0)) as Float;
        let fb_two_thirds = pitch_to_chroma(6, 36, 12, Some(c1_plus_two_thirds), 0).unwrap();
        let classes_two_thirds: Vec<usize> = (0..6).map(|k| argmax(&fb_two_thirds, k)).collect();
        assert_eq!(classes_two_thirds, vec![1, 1, 1, 2, 2, 2]);

        // cq_to_chroma delegates identically to pitch_to_chroma(..., base=0).
        let cq = cq_to_chroma(36, 36, 12, Some(55.0)).unwrap();
        assert_eq!(cq, fb_a1);
    }

    #[test]
    fn test_pitch_to_chroma_invalid_args() {
        assert!(pitch_to_chroma(0, 12, 12, None, 0).is_err());
        assert!(pitch_to_chroma(84, 0, 12, None, 0).is_err());
        assert!(pitch_to_chroma(84, 12, 0, None, 0).is_err());
        assert!(pitch_to_chroma(84, 15, 12, None, 0).is_err());
        assert!(pitch_to_chroma(84, 12, 12, None, 12).is_err());
        assert!(pitch_to_chroma(84, 12, 12, Some(0.0), 0).is_err());
        assert!(pitch_to_chroma(84, 12, 12, Some(-10.0), 0).is_err());
        assert!(pitch_to_chroma(84, 12, 12, Some(Float::NAN), 0).is_err());
        assert!(pitch_to_chroma(84, 12, 12, Some(Float::INFINITY), 0).is_err());
    }

    #[test]
    fn test_window_bandwidth_known() {
        assert_abs_diff_eq!(window_bandwidth("hann", 1024), 1.5018, epsilon = 1e-4);
        assert_abs_diff_eq!(window_bandwidth("boxcar", 1024), 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_semitone_filterbank_shape() {
        let fb = semitone_filterbank(22050.0, 2048, 84, 32.7).unwrap();
        assert_eq!(fb.shape(), &[84, 1025]);
    }
}
