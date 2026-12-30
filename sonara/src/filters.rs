//! Filter bank design for spectral analysis.
//!
//! Mel, chroma, constant-Q, wavelet, and other filter banks for
//! spectral analysis. Includes get_window, window_sumsquare,
//! window_bandwidth, and cq_to_chroma.

use ndarray::{s, Array1, Array2, ArrayView2};

use crate::core::constantq::VqtIntervals;
use crate::core::{convert, intervals};
use crate::dsp::windows;
use crate::error::{Result, SonaraError};
use crate::types::{FilterBank, Float, WindowSpec};
use crate::util::utils::check_size;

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
/// integer multiple of `n_chroma`, `base >= 12`, `fmin` is not finite and > 0, or the matrix
/// would be absurdly large.
pub fn pitch_to_chroma(
    n_input: usize,
    bins_per_octave: usize,
    n_chroma: usize,
    fmin: Option<Float>,
    base: usize,
) -> Result<FilterBank> {
    let classes = pitch_to_chroma_classes(n_input, bins_per_octave, n_chroma, fmin, base)?;
    check_size(&[("n_input", n_input), ("n_chroma", n_chroma)])?;
    let mut fb = FilterBank::zeros((n_chroma, n_input));
    for (k, class) in classes.enumerate() {
        fb[(class, k)] = 1.0;
    }
    Ok(fb)
}

/// The pitch class of each input bin, `class(k)` of [`pitch_to_chroma`], with its checks except for
/// the size of the matrix.
pub(crate) fn pitch_to_chroma_classes(
    n_input: usize,
    bins_per_octave: usize,
    n_chroma: usize,
    fmin: Option<Float>,
    base: usize,
) -> Result<impl Iterator<Item = usize>> {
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

    check_size(&[("bins_per_octave", bins_per_octave)])?;

    let midi_fmin = 69.0 + 12.0 * (fmin_f64 / 440.0).log2();
    let offset = ((midi_fmin - base as f64) * (bins_per_octave as f64) / 12.0 + 0.5).floor() as i64;
    let m = (bins_per_octave / n_chroma) as i64;
    let half_m = m / 2;
    let n_i64 = n_chroma as i64;

    Ok((0..n_input).map(move |k| {
        (offset + k as i64 + half_m)
            .div_euclid(m)
            .rem_euclid(n_i64) as usize
    }))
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
/// Returns [`SonaraError::InvalidParameter`] if `n == 0`, `var` is `Some(v)` with
/// `!v.is_finite() || v <= 0.0`, or the kernel would be absurdly large.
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
    check_size(&[("n", n); 2])?;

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
pub(crate) fn mirror_index(q: isize, n: usize) -> usize {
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
/// `angle` is `None`), `angle` is non-finite, the window is invalid, the window sums to
/// zero (e.g., Hann with `n == 2`), or the kernel would be absurdly large.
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

    let straight = theta.abs() < 1.1e-5;
    let c = theta.cos();
    let s = theta.sin();
    let m = if straight {
        n
    } else {
        (n as f64 * (c.abs() + s.abs()) + 0.5).floor() as usize
    };
    check_size(&[("n", m); 2])?;

    let win = windows::get_window(window, n, false)?;
    let w: Vec<f64> = win.iter().map(|&v| f64::from(v)).collect();
    let w_sum: f64 = w.iter().sum();
    if !w_sum.is_finite() || w_sum <= 1e-12 {
        return Err(SonaraError::InvalidParameter {
            param: "window",
            reason: format!("window of length {n} has non-positive sum ({w_sum})"),
        });
    }

    let mut k_f64 = if straight {
        let mut mat = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            mat[(i, i)] = w[i];
        }
        mat
    } else {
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

/// Coordinate scale for [`frequency_filterbank`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterScale {
    /// Linear frequency axis in Hz.
    Linear,
    /// Base-2 logarithmic frequency axis (`log2(f)`).
    Log,
}

impl FilterScale {
    /// Parse a scale name (`"linear"` or `"log"`).
    ///
    /// # Errors
    ///
    /// Returns [`SonaraError::InvalidParameter`] for any other string.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "log" => Ok(Self::Log),
            _ => Err(SonaraError::InvalidParameter {
                param: "scale",
                reason: format!("must be 'linear' or 'log', got {name:?}"),
            }),
        }
    }
}

/// Filter band window shape for [`frequency_filterbank`], [`logfrequency`],
/// [`pitch_filterbank`], and [`pitch_basis`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterBankWindow {
    /// Rectangular indicator (`boxcar` / `ones` / `rect` / `rectangular`).
    Boxcar,
    /// Linearly tapered triangular window (`triangle` / `triang`).
    Triangle,
    /// Raised-cosine Hann bell (`hann` / `hanning`).
    Hann,
    /// Half-cycle sine/cosine lobe (`cosine` / `cos` / `sine`).
    Cosine,
    /// Uncut Gaussian bump (`gaussian`).
    Gaussian,
}

impl FilterBankWindow {
    /// Parse a window name.
    ///
    /// # Errors
    ///
    /// Returns [`SonaraError::InvalidParameter`] for an unsupported name.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "boxcar" | "ones" | "rect" | "rectangular" => Ok(Self::Boxcar),
            "triangle" | "triang" => Ok(Self::Triangle),
            "hann" | "hanning" => Ok(Self::Hann),
            "cosine" | "cos" | "sine" => Ok(Self::Cosine),
            "gaussian" => Ok(Self::Gaussian),
            _ => Err(SonaraError::InvalidParameter {
                param: "window",
                reason: format!(
                    "unsupported window {name:?}; expected 'boxcar', 'triangle', 'hann', 'cosine', or 'gaussian'"
                ),
            }),
        }
    }
}

/// Row normalization for [`frequency_filterbank`], [`logfrequency`], and [`pitch_filterbank`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FilterBankNorm {
    /// No normalization (energy summation).
    None,
    /// Slaney bandwidth scaling (`2 / width_hz`, or `1 / width_hz` for rectangular windows).
    Slaney,
    /// Divide each non-zero row by its `Lp` norm (`p > 0` or `f64::INFINITY`).
    Lp(f64),
}

/// MIDI 0 center frequency in Hz (`440 * 2^(-69/12)`).
pub(crate) const MIDI0_HZ_F64: f64 = 8.175_798_915_643_707;

/// Compute exact FFT bin frequencies in `f64`.
pub(crate) fn fft_frequencies_f64(sr: f64, n_fft: usize) -> Vec<f64> {
    let n_bins = 1 + n_fft / 2;
    let step = sr / n_fft as f64;
    (0..n_bins).map(|k| k as f64 * step).collect()
}

/// Build a general frequency filter bank in `f64` and cast to `Float`.
///
/// Mirrors `librosa.filters.frequency_filterbank` (1.1.0) in `f64` to avoid `f32` grid
/// rounding on narrow log-frequency triangles.
pub(crate) fn frequency_filterbank_f64(
    f_in: &[f64],
    f_out: &[f64],
    bandwidths: Option<&[f64]>,
    window: FilterBankWindow,
    scale: FilterScale,
    norm: FilterBankNorm,
) -> Result<FilterBank> {
    if f_in.is_empty() {
        return Err(SonaraError::InvalidParameter {
            param: "freq_in",
            reason: "must not be empty".into(),
        });
    }
    if f_out.is_empty() {
        return Err(SonaraError::InvalidParameter {
            param: "freq_out",
            reason: "must not be empty".into(),
        });
    }
    for (j, &f) in f_in.iter().enumerate() {
        if !f.is_finite() {
            return Err(SonaraError::InvalidParameter {
                param: "freq_in",
                reason: format!("freq_in[{j}] must be finite, got {f}"),
            });
        }
        if scale == FilterScale::Log && f < 0.0 {
            return Err(SonaraError::InvalidParameter {
                param: "freq_in",
                reason: format!("freq_in[{j}] must be >= 0 on log scale, got {f}"),
            });
        }
        if j > 0 && f < f_in[j - 1] {
            return Err(SonaraError::InvalidParameter {
                param: "freq_in",
                reason: "must be monotonically non-decreasing".into(),
            });
        }
    }
    for (k, &f) in f_out.iter().enumerate() {
        if !f.is_finite() {
            return Err(SonaraError::InvalidParameter {
                param: "freq_out",
                reason: format!("freq_out[{k}] must be finite, got {f}"),
            });
        }
        if scale == FilterScale::Log && f <= 0.0 {
            return Err(SonaraError::InvalidParameter {
                param: "freq_out",
                reason: format!("must be strictly positive when scale='log', got {f}"),
            });
        }
        if k > 0 && f <= f_out[k - 1] {
            return Err(SonaraError::InvalidParameter {
                param: "freq_out",
                reason: "must be strictly increasing".into(),
            });
        }
    }
    if let FilterBankNorm::Lp(p) = norm {
        if !(p == f64::INFINITY || (p.is_finite() && p > 0.0)) {
            return Err(SonaraError::InvalidParameter {
                param: "norm",
                reason: format!("Lp norm order must be > 0 or +inf, got {p}"),
            });
        }
    }

    let n_in = f_in.len();
    let n_out = f_out.len();

    let u_in: Vec<f64> = match scale {
        FilterScale::Linear => f_in.to_vec(),
        FilterScale::Log => f_in
            .iter()
            .map(|&f| if f > 0.0 { f.log2() } else { f64::NEG_INFINITY })
            .collect(),
    };
    let u_out: Vec<f64> = match scale {
        FilterScale::Linear => f_out.to_vec(),
        FilterScale::Log => f_out.iter().map(|&f| f.log2()).collect(),
    };

    let mut left_overlap = Vec::with_capacity(n_out);
    let mut right_overlap = Vec::with_capacity(n_out);
    let mut left_mid = Vec::with_capacity(n_out);
    let mut right_mid = Vec::with_capacity(n_out);

    match bandwidths {
        None => {
            if n_out == 1 {
                return Err(SonaraError::InvalidParameter {
                    param: "bandwidths",
                    reason: "must be specified when len(freq_out) == 1".into(),
                });
            }
            let c_prev = u_out[0] - (u_out[1] - u_out[0]);
            let c_next = u_out[n_out - 1] + (u_out[n_out - 1] - u_out[n_out - 2]);
            for k in 0..n_out {
                let prev = if k == 0 { c_prev } else { u_out[k - 1] };
                let next = if k + 1 == n_out { c_next } else { u_out[k + 1] };
                left_overlap.push(prev);
                right_overlap.push(next);
                left_mid.push(0.5 * (prev + u_out[k]));
                right_mid.push(0.5 * (u_out[k] + next));
            }
        }
        Some(bw) => {
            if bw.len() != 1 && bw.len() != n_out {
                return Err(SonaraError::InvalidParameter {
                    param: "bandwidths",
                    reason: format!(
                        "length ({}) must be 1 or match len(freq_out) ({n_out})",
                        bw.len()
                    ),
                });
            }
            for (k, &u) in u_out.iter().enumerate() {
                let b = if bw.len() == 1 { bw[0] } else { bw[k] };
                if !b.is_finite() || b <= 0.0 {
                    return Err(SonaraError::InvalidParameter {
                        param: "bandwidths",
                        reason: format!("must be finite and strictly positive, got {b}"),
                    });
                }
                let h = 0.5 * b;
                left_overlap.push(u - h);
                right_overlap.push(u + h);
                left_mid.push(u - h);
                right_mid.push(u + h);
            }
        }
    }

    let mut fb = FilterBank::zeros((n_out, n_in));
    let mut row_f64 = vec![0.0_f64; n_in];
    let fwhm_denom = 2.0 * (2.0 * std::f64::consts::LN_2).sqrt();

    for k in 0..n_out {
        let u_k = u_out[k];
        let l_ov = left_overlap[k];
        let r_ov = right_overlap[k];
        let l_m = left_mid[k];
        let r_m = right_mid[k];
        let is_last = k + 1 == n_out;

        match window {
            FilterBankWindow::Triangle => {
                let inv_lo = 1.0 / (u_k - l_ov);
                let inv_hi = 1.0 / (r_ov - u_k);
                for (dst, &u) in row_f64.iter_mut().zip(&u_in) {
                    if u.is_finite() {
                        let lower = (u - l_ov) * inv_lo;
                        let upper = (r_ov - u) * inv_hi;
                        *dst = lower.min(upper).max(0.0);
                    } else {
                        *dst = 0.0;
                    }
                }
            }
            FilterBankWindow::Boxcar => {
                for (dst, &u) in row_f64.iter_mut().zip(&u_in) {
                    let in_band =
                        (u >= l_m && u < r_m) || (is_last && u == r_m);
                    *dst = if in_band { 1.0 } else { 0.0 };
                }
            }
            FilterBankWindow::Hann => {
                let inv_lo = 1.0 / (u_k - l_ov);
                let inv_hi = 1.0 / (r_ov - u_k);
                for (dst, &u) in row_f64.iter_mut().zip(&u_in) {
                    if u >= l_ov && u <= u_k {
                        let s = (0.5 * std::f64::consts::PI * (u - l_ov) * inv_lo).sin();
                        *dst = s * s;
                    } else if u > u_k && u <= r_ov {
                        let c = (0.5 * std::f64::consts::PI * (u - u_k) * inv_hi).cos();
                        *dst = c * c;
                    } else {
                        *dst = 0.0;
                    }
                }
            }
            FilterBankWindow::Cosine => {
                let inv_span = 1.0 / (r_ov - l_ov);
                for (dst, &u) in row_f64.iter_mut().zip(&u_in) {
                    if u >= l_ov && u <= r_ov {
                        *dst = (std::f64::consts::PI * (u - l_ov) * inv_span).sin();
                    } else {
                        *dst = 0.0;
                    }
                }
            }
            FilterBankWindow::Gaussian => {
                let sigma = (r_ov - l_ov) / fwhm_denom;
                let inv_sigma = 1.0 / sigma;
                for (dst, &u) in row_f64.iter_mut().zip(&u_in) {
                    if u.is_finite() {
                        let x = (u - u_k) * inv_sigma;
                        *dst = (-0.5 * x * x).exp();
                    } else {
                        *dst = 0.0;
                    }
                }
            }
        }

        match norm {
            FilterBankNorm::None => {}
            FilterBankNorm::Slaney => {
                let width_hz = match scale {
                    FilterScale::Log => r_ov.exp2() - l_ov.exp2(),
                    FilterScale::Linear => r_ov - l_ov,
                };
                // Matches librosa 1.1: boxcar uses 1 / (2^R - 2^L) (half its midpoint area),
                // other windows use 2 / (2^R - 2^L).
                let scale_factor = if window == FilterBankWindow::Boxcar {
                    1.0
                } else {
                    2.0
                };
                if width_hz > 0.0 {
                    let enorm = scale_factor / width_hz;
                    for v in &mut row_f64 {
                        *v *= enorm;
                    }
                }
            }
            FilterBankNorm::Lp(p) => {
                let row_norm = if p == f64::INFINITY {
                    row_f64.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                } else if (p - 1.0).abs() < 1e-12 {
                    row_f64.iter().map(|v| v.abs()).sum::<f64>()
                } else if (p - 2.0).abs() < 1e-12 {
                    row_f64.iter().map(|v| v * v).sum::<f64>().sqrt()
                } else {
                    row_f64
                        .iter()
                        .map(|v| v.abs().powf(p))
                        .sum::<f64>()
                        .powf(1.0 / p)
                };
                if row_norm > 0.0 {
                    // Not `* (1 / norm)`: the reciprocal of a subnormal norm is infinite.
                    for v in &mut row_f64 {
                        *v /= row_norm;
                    }
                }
            }
        }

        let mut out_row = fb.row_mut(k);
        for (dst, &src) in out_row.iter_mut().zip(&row_f64) {
            *dst = src as Float;
        }
    }

    Ok(fb)
}

/// Create a general frequency filter bank mapping `freq_in` bins onto `freq_out` band centers.
///
/// Edges and weights are computed in `f64` and cast to `Float` (`f32`).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `freq_in` is empty/non-finite/non-monotonic,
/// `freq_out` is empty/non-finite/not strictly increasing (or `<= 0` on `FilterScale::Log`),
/// `bandwidths` is `None` with `freq_out.len() == 1` or has invalid length/non-positive values,
/// or `norm` has an invalid `Lp` order.
pub fn frequency_filterbank(
    freq_in: &[Float],
    freq_out: &[Float],
    bandwidths: Option<&[Float]>,
    window: FilterBankWindow,
    scale: FilterScale,
    norm: FilterBankNorm,
) -> Result<FilterBank> {
    let f_in: Vec<f64> = freq_in.iter().map(|&v| f64::from(v)).collect();
    let f_out: Vec<f64> = freq_out.iter().map(|&v| f64::from(v)).collect();
    let bw_f64: Option<Vec<f64>> =
        bandwidths.map(|b| b.iter().map(|&v| f64::from(v)).collect());
    frequency_filterbank_f64(&f_in, &f_out, bw_f64.as_deref(), window, scale, norm)
}

/// Create a logarithmic-frequency filter bank spanning geometrically spaced bands.
///
/// Defaults match `librosa.filters.logfrequency` (1.1.0): `bins_per_octave = 12`,
/// `fmin = C1` (`~32.703 Hz`), `tuning = 0.0`, `window = Triangle`, `norm = Slaney`.
/// Empty low bands narrower than FFT spacing remain zero rows.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sr <= 0` or non-finite, `n_fft < 2`,
/// `bins_per_octave == 0`, `n_bins == Some(0)`, `fmin <= 0` or `>= sr / 2` (after tuning),
/// `tuning` is non-finite, `norm` is invalid, or the bank would be absurdly large.
#[allow(clippy::too_many_arguments)]
pub fn logfrequency(
    sr: Float,
    n_fft: usize,
    n_bins: Option<usize>,
    bins_per_octave: usize,
    fmin: Option<Float>,
    tuning: Float,
    window: FilterBankWindow,
    norm: FilterBankNorm,
) -> Result<FilterBank> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "sr",
            reason: format!("must be finite and > 0, got {sr}"),
        });
    }
    if n_fft < 2 {
        return Err(SonaraError::InvalidParameter {
            param: "n_fft",
            reason: format!("must be >= 2, got {n_fft}"),
        });
    }
    if bins_per_octave == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "bins_per_octave",
            reason: "must be > 0".into(),
        });
    }
    if !tuning.is_finite() {
        return Err(SonaraError::InvalidParameter {
            param: "tuning",
            reason: format!("must be finite, got {tuning}"),
        });
    }

    let fmin_raw = match fmin {
        Some(v) => {
            if !v.is_finite() || v <= 0.0 {
                return Err(SonaraError::InvalidParameter {
                    param: "fmin",
                    reason: format!("must be finite and > 0, got {v}"),
                });
            }
            f64::from(v)
        }
        None => C1_HZ_F64,
    };

    let bpo = bins_per_octave as f64;
    let f_min = fmin_raw * (f64::from(tuning) / bpo).exp2();
    let f_top = f64::from(sr) * 0.5;
    if !f_min.is_finite() || f_min <= 0.0 || f_min >= f_top {
        return Err(SonaraError::InvalidParameter {
            param: if fmin_raw < f_top { "tuning" } else { "fmin" },
            reason: format!("tuned fmin ({f_min}) must be > 0 and < Nyquist ({f_top})"),
        });
    }

    let columns = ("n_fft", 1 + n_fft / 2);
    let f_out: Vec<f64> = match n_bins {
        None => {
            let n_octaves = (f_top / f_min).log2();
            let count = ((n_octaves * bpo).floor() as usize).saturating_add(1);
            check_size(&[("bins_per_octave", count), columns])?;
            (0..count)
                .map(|k| f_min * (k as f64 / bpo).exp2())
                .filter(|&f| f <= f_top)
                .collect()
        }
        Some(0) => {
            return Err(SonaraError::InvalidParameter {
                param: "n_bins",
                reason: "must be > 0".into(),
            });
        }
        Some(n) => {
            check_size(&[("n_bins", n), columns])?;
            (0..n).map(|k| f_min * (k as f64 / bpo).exp2()).collect()
        }
    };

    let f_in = fft_frequencies_f64(f64::from(sr), n_fft);
    frequency_filterbank_f64(&f_in, &f_out, None, window, FilterScale::Log, norm)
}

/// Create a musical pitch-anchored filter bank (Müller FMP C3S1 `pool_pitch` / `librosa.filters.pitch_filterbank`).
///
/// Defaults: `n_pitches = 128`, `intervals = Equal`, `bins_per_octave = 12`, `tuning = 0.0`,
/// `window = Boxcar`, `norm = None`. When `fmin` is `None`, uses MIDI 0 (`~8.176 Hz`) for
/// `(Equal, n_pitches == 128, bins_per_octave == 12)` and `C1` (`~32.703 Hz`) otherwise.
/// Empty low bands remain zero rows (matching FMP C3S1 and `librosa`).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sr <= 0` or non-finite, `n_fft < 2`,
/// `n_pitches == 0`, `bins_per_octave == 0`, `fmin <= 0` or non-finite, `tuning` is non-finite,
/// custom interval ratios are invalid, `norm` is invalid, or the bank would be absurdly large.
#[allow(clippy::too_many_arguments)]
pub fn pitch_filterbank(
    sr: Float,
    n_fft: usize,
    n_pitches: usize,
    fmin: Option<Float>,
    intervals: VqtIntervals<'_>,
    bins_per_octave: usize,
    tuning: Float,
    window: FilterBankWindow,
    norm: FilterBankNorm,
) -> Result<FilterBank> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "sr",
            reason: format!("must be finite and > 0, got {sr}"),
        });
    }
    if n_fft < 2 {
        return Err(SonaraError::InvalidParameter {
            param: "n_fft",
            reason: format!("must be >= 2, got {n_fft}"),
        });
    }
    if n_pitches == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_pitches",
            reason: "must be > 0".into(),
        });
    }
    check_size(&[("n_pitches", n_pitches), ("n_fft", 1 + n_fft / 2)])?;

    let fmin_f64 = match fmin {
        Some(v) => {
            if !v.is_finite() || v <= 0.0 {
                return Err(SonaraError::InvalidParameter {
                    param: "fmin",
                    reason: format!("must be finite and > 0, got {v}"),
                });
            }
            f64::from(v)
        }
        None => {
            if matches!(intervals, VqtIntervals::Equal)
                && n_pitches == 128
                && bins_per_octave == 12
            {
                MIDI0_HZ_F64
            } else {
                C1_HZ_F64
            }
        }
    };

    let f_out = intervals::interval_frequencies_f64(
        n_pitches,
        fmin_f64,
        intervals,
        bins_per_octave,
        f64::from(tuning),
    )?;
    let f_in = fft_frequencies_f64(f64::from(sr), n_fft);
    frequency_filterbank_f64(&f_in, &f_out, None, window, FilterScale::Log, norm)
}

/// Normalize each non-zero column of an `f64` matrix by its `Lp` norm.
fn normalize_columns_lp_f64(mat: &mut Array2<f64>, p: f64) {
    let n_rows = mat.nrows();
    let n_cols = mat.ncols();
    for j in 0..n_cols {
        let col_norm = if p == f64::INFINITY {
            (0..n_rows).fold(0.0_f64, |acc, i| acc.max(mat[(i, j)].abs()))
        } else if (p - 1.0).abs() < 1e-12 {
            (0..n_rows).map(|i| mat[(i, j)].abs()).sum::<f64>()
        } else if (p - 2.0).abs() < 1e-12 {
            (0..n_rows)
                .map(|i| {
                    let v = mat[(i, j)];
                    v * v
                })
                .sum::<f64>()
                .sqrt()
        } else {
            (0..n_rows)
                .map(|i| mat[(i, j)].abs().powf(p))
                .sum::<f64>()
                .powf(1.0 / p)
        };
        if col_norm > 0.0 {
            for i in 0..n_rows {
                mat[(i, j)] /= col_norm;
            }
        }
    }
}

/// Construct non-negative sample-shifted DCT broadband residual templates in `f64`
/// (matching `librosa.filters._dct_residual_basis` 1.1.0).
fn dct_residual_basis_f64(n_features: usize, n_residual: usize, norm: Option<f64>) -> Array2<f64> {
    if n_residual == 0 {
        return Array2::zeros((n_features, 0));
    }
    let mut res = Array2::<f64>::zeros((n_features, n_residual));
    for i in 0..n_features {
        res[(i, 0)] = 1.0;
    }

    let mut col = 1;
    let mut k = 1_usize;
    let inv_n = std::f64::consts::PI / n_features as f64;
    let mut basis = vec![0.0_f64; n_features];

    while col < n_residual {
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for (n, slot) in basis.iter_mut().enumerate() {
            let val = ((n as f64 + 0.5) * (k as f64 * inv_n)).cos();
            *slot = val;
            if val < min_v {
                min_v = val;
            }
            if val > max_v {
                max_v = val;
            }
        }
        for (i, &val) in basis.iter().enumerate() {
            res[(i, col)] = val - min_v;
        }
        col += 1;
        if col < n_residual {
            for (i, &val) in basis.iter().enumerate() {
                res[(i, col)] = max_v - val;
            }
            col += 1;
        }
        k += 1;
    }

    if let Some(p) = norm {
        normalize_columns_lp_f64(&mut res, p);
    }
    res
}

/// Most steps, harmonics of all pitches times FFT bins, `pitch_basis` takes for its default
/// harmonics: about 15 s. The number is ours; 252 pitches from C1, 36 per octave, at 96 kHz with an
/// FFT of 131072 need under a third of it, measured 4.5 s.
const MAX_HARMONIC_STEPS: f64 = 17_179_869_184.0;

/// Build a pitch-informed NMF spectral template basis `(1 + n_fft/2, n_pitches + n_residual)`.
///
/// Combines additive harmonic comb templates (`w_m = 1 / m` over strict half-bin width
/// `d < f_m * (2^(1/(2B)) - 1)`, falling back to the nearest bin when no bin lies in the band)
/// with sample-shifted non-negative DCT broadband residual templates, additive `offset`
/// (default `1e-4`), and column `Lp` normalization (default L2). Matches
/// `librosa.filters.pitch_basis` (1.1.0) in `f64`, cast to `Float`.
///
/// Use `offset = 0.0` to keep zeros fixed under multiplicative updates (Müller FMP C8S3).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sr <= 0` or non-finite, `n_fft < 2`,
/// `n_pitches == 0`, `bins_per_octave == 0`, `fmin <= 0` or non-finite, `tuning` is non-finite,
/// `harmonics` / `harmonic_weights` have mismatched or invalid values, `residual` has wrong
/// row count or negative/non-finite entries, `offset < 0` or non-finite, `norm` is invalid, the
/// matrix would be absurdly large, or the lowest pitch lies so low that its harmonics never end.
#[allow(clippy::too_many_arguments)]
pub fn pitch_basis(
    sr: Float,
    n_fft: usize,
    n_pitches: usize,
    fmin: Option<Float>,
    bins_per_octave: usize,
    tuning: Float,
    harmonics: Option<&[Float]>,
    harmonic_weights: Option<&[Float]>,
    window: FilterBankWindow,
    n_residual: usize,
    residual: Option<ArrayView2<Float>>,
    offset: Float,
    norm: Option<f64>,
) -> Result<Array2<Float>> {
    if !sr.is_finite() || sr <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "sr",
            reason: format!("must be finite and > 0, got {sr}"),
        });
    }
    if n_fft < 2 {
        return Err(SonaraError::InvalidParameter {
            param: "n_fft",
            reason: format!("must be >= 2, got {n_fft}"),
        });
    }
    if n_pitches == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_pitches",
            reason: "must be > 0".into(),
        });
    }
    if bins_per_octave == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "bins_per_octave",
            reason: "must be > 0".into(),
        });
    }
    if !tuning.is_finite() {
        return Err(SonaraError::InvalidParameter {
            param: "tuning",
            reason: format!("must be finite, got {tuning}"),
        });
    }
    if !offset.is_finite() || offset < 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "offset",
            reason: format!("must be finite and >= 0, got {offset}"),
        });
    }
    if let Some(p) = norm {
        if !(p == f64::INFINITY || (p.is_finite() && p > 0.0)) {
            return Err(SonaraError::InvalidParameter {
                param: "norm",
                reason: format!("Lp norm order must be > 0 or +inf, got {p}"),
            });
        }
    }

    let fmin_f64 = match fmin {
        Some(v) => {
            if !v.is_finite() || v <= 0.0 {
                return Err(SonaraError::InvalidParameter {
                    param: "fmin",
                    reason: format!("must be finite and > 0, got {v}"),
                });
            }
            f64::from(v)
        }
        None => C1_HZ_F64,
    };

    let custom_harmonics: Option<Vec<(f64, f64)>> = match (harmonics, harmonic_weights) {
        (None, Some(_)) => {
            return Err(SonaraError::InvalidParameter {
                param: "harmonic_weights",
                reason: "cannot be specified without harmonics".into(),
            });
        }
        (None, None) => None,
        (Some(h_slice), w_opt) => {
            if h_slice.is_empty() {
                return Err(SonaraError::InvalidParameter {
                    param: "harmonics",
                    reason: "must not be empty".into(),
                });
            }
            if let Some(w_slice) = w_opt {
                if w_slice.len() != h_slice.len() {
                    return Err(SonaraError::InvalidParameter {
                        param: "harmonic_weights",
                        reason: format!(
                            "length ({}) must match harmonics length ({})",
                            w_slice.len(),
                            h_slice.len()
                        ),
                    });
                }
            }
            let mut pairs = Vec::with_capacity(h_slice.len());
            for (idx, &m_raw) in h_slice.iter().enumerate() {
                let m = f64::from(m_raw);
                if !m.is_finite() || m <= 0.0 {
                    return Err(SonaraError::InvalidParameter {
                        param: "harmonics",
                        reason: format!("harmonics[{idx}] must be finite and > 0, got {m}"),
                    });
                }
                let w = match w_opt {
                    Some(w_slice) => {
                        let wv = f64::from(w_slice[idx]);
                        if !wv.is_finite() || wv < 0.0 {
                            return Err(SonaraError::InvalidParameter {
                                param: "harmonic_weights",
                                reason: format!(
                                    "harmonic_weights[{idx}] must be finite and >= 0, got {wv}"
                                ),
                            });
                        }
                        wv
                    }
                    None => 1.0 / m,
                };
                pairs.push((m, w));
            }
            Some(pairs)
        }
    };

    let (columns, n_columns) = if n_residual > n_pitches {
        ("n_residual", n_residual)
    } else {
        ("n_pitches", n_pitches)
    };
    check_size(&[("n_fft", n_fft), (columns, n_columns)])?;
    let f_in = fft_frequencies_f64(f64::from(sr), n_fft);
    let n_freq = f_in.len();
    let f_top = f_in[n_freq - 1];

    let bpo = bins_per_octave as f64;
    let tol = (1.0 / (2.0 * bpo)).exp2() - 1.0;
    let fundamental = |j: usize| fmin_f64 * ((j as f64 + f64::from(tuning)) / bpo).exp2();
    let n_harmonics = |f0: f64| (f_top / ((1.0 - tol) * f0)).floor().max(1.0);

    if custom_harmonics.is_none() {
        let total: f64 = (0..n_pitches).map(|j| n_harmonics(fundamental(j))).sum();
        // At least 256 per harmonic, for the memory of the list of harmonics.
        if total * n_freq.max(256) as f64 > MAX_HARMONIC_STEPS {
            let (param, _) = [
                ("fmin", f_top / fmin_f64),
                ("tuning", (-f64::from(tuning) / bpo).exp2()),
                ("n_fft", n_freq as f64),
            ]
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("not empty");
            return Err(SonaraError::InvalidParameter {
                param,
                reason: format!(
                    "the harmonics from {:e} to {f_top} Hz at {n_freq} FFT bins would take too long",
                    fundamental(0)
                ),
            });
        }
    }

    let res_f64: Array2<f64> = match residual {
        Some(r_mat) => {
            if r_mat.nrows() != n_freq {
                return Err(SonaraError::InvalidParameter {
                    param: "residual",
                    reason: format!(
                        "row count ({}) must match n_freq ({n_freq})",
                        r_mat.nrows()
                    ),
                });
            }
            for &v in r_mat.iter() {
                if !v.is_finite() || v < 0.0 {
                    return Err(SonaraError::InvalidParameter {
                        param: "residual",
                        reason: "must contain only finite non-negative values".into(),
                    });
                }
            }
            r_mat.mapv(f64::from)
        }
        None => dct_residual_basis_f64(n_freq, n_residual, norm),
    };

    let n_res_cols = res_f64.ncols();
    let total_cols = n_pitches + n_res_cols;
    let mut w_full = Array2::<f64>::zeros((n_freq, total_cols));

    for j in 0..n_pitches {
        let f0 = fundamental(j);
        let default_pairs: Vec<(f64, f64)>;
        let pairs: &[(f64, f64)] = match &custom_harmonics {
            Some(p) => p.as_slice(),
            None => {
                let max_h = n_harmonics(f0) as usize;
                default_pairs = (1..=max_h)
                    .map(|m| (m as f64, 1.0 / m as f64))
                    .collect();
                &default_pairs
            }
        };

        for &(m, weight) in pairs {
            let fm = m * f0;
            if fm > f_top + 1e-6 {
                continue;
            }
            let bw = fm * tol;
            let mut any_in_band = false;
            let mut closest_idx = 0_usize;
            let mut closest_dist = f64::INFINITY;

            for (i, &fi) in f_in.iter().enumerate() {
                let d = (fi - fm).abs();
                if d < closest_dist {
                    closest_dist = d;
                    closest_idx = i;
                }
                if d < bw {
                    any_in_band = true;
                    let x = d / bw;
                    let g = match window {
                        FilterBankWindow::Boxcar => 1.0,
                        FilterBankWindow::Triangle => 1.0 - x,
                        FilterBankWindow::Hann => 0.5 + 0.5 * (std::f64::consts::PI * x).cos(),
                        FilterBankWindow::Cosine => (0.5 * std::f64::consts::PI * x).cos(),
                        FilterBankWindow::Gaussian => (-2.0 * x * x).exp(),
                    };
                    w_full[(i, j)] += weight * g;
                }
            }

            if !any_in_band {
                w_full[(closest_idx, j)] += weight;
            }
        }
    }

    for j in 0..n_res_cols {
        for i in 0..n_freq {
            w_full[(i, n_pitches + j)] = res_f64[(i, j)];
        }
    }

    let off = f64::from(offset);
    if off > 0.0 {
        w_full.mapv_inplace(|v| v + off);
    }

    if let Some(p) = norm {
        normalize_columns_lp_f64(&mut w_full, p);
    }

    Ok(w_full.mapv(|v| v as Float))
}

/// Multi-rate SOS filter bank: per-band `f64` second-order sections paired with per-band sample rates (Hz).
pub type SosFilterBank = (Vec<Vec<[f64; 6]>>, Vec<u32>);

/// Design a multi-rate elliptic SOS semitone filter bank (Müller & Ewert 2011;
/// `librosa.filters.semitone_filterbank(..., flayout="sos")` 1.1.0).
///
/// Returns `(filterbank_sos, sample_rates)` where `filterbank_sos[i]` contains the 4 or 5
/// second-order sections `[b0, b1, b2, 1.0, a1, a2]` in `f64` for semitone band `i`, and
/// `sample_rates[i]` is its working sample rate (`882`, `4410`, or `22050` Hz).
///
/// Rate tiers are bound to nominal (untuned) pitch:
/// - Default (`fmin = None`, `n_bands = 85`): MIDI 24..59 at `882 Hz`, 60..93 at `4410 Hz`,
///   94..108 at `22050 Hz` (matching `librosa.filters.mr_frequencies`).
/// - Custom `fmin`: `882 Hz` below `254.2 Hz` (MIDI 59.5), `4410 Hz` below `1811.6 Hz`
///   (MIDI 93.5), else `22050 Hz`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `n_bands == 0`, `fmin <= 0` or non-finite,
/// `tuning` is non-finite, or any band's upper stopband edge `1.04 * fc` reaches or exceeds
/// its tier Nyquist (`fs / 2`).
pub fn semitone_filterbank(
    fmin: Option<Float>,
    n_bands: usize,
    tuning: Float,
) -> Result<SosFilterBank> {
    if n_bands == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_bands",
            reason: "must be > 0".into(),
        });
    }
    if !tuning.is_finite() {
        return Err(SonaraError::InvalidParameter {
            param: "tuning",
            reason: format!("must be finite, got {tuning}"),
        });
    }

    let (base_fmin, default_midi_grid) = match fmin {
        Some(v) => {
            if !v.is_finite() || v <= 0.0 {
                return Err(SonaraError::InvalidParameter {
                    param: "fmin",
                    reason: format!("must be finite and > 0, got {v}"),
                });
            }
            (f64::from(v), false)
        }
        None => (C1_HZ_F64, true),
    };

    let tune_scale = (f64::from(tuning) / 12.0).exp2();
    // Not `with_capacity(n_bands)`: too many bands end at the Nyquist check of the design.
    let mut bank = Vec::new();
    let mut rates = Vec::new();

    for k in 0..n_bands {
        let fc_nom = base_fmin * (k as f64 / 12.0).exp2();
        let fs: u32 = if default_midi_grid {
            if k < 36 {
                882
            } else if k < 70 {
                4410
            } else {
                22050
            }
        } else if fc_nom < 254.2 {
            882
        } else if fc_nom < 1811.6 {
            4410
        } else {
            22050
        };
        let fc = fc_nom * tune_scale;
        let sos = crate::dsp::iir::design_semitone_elliptic_sos(fc, f64::from(fs))?;
        bank.push(sos);
        rates.push(fs);
    }

    Ok((bank, rates))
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
        assert!(pitch_to_chroma(1 << 62, 12, 12, None, 0).is_err());
    }

    #[test]
    fn test_window_bandwidth_known() {
        assert_abs_diff_eq!(window_bandwidth("hann", 1024), 1.5018, epsilon = 1e-4);
        assert_abs_diff_eq!(window_bandwidth("boxcar", 1024), 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_semitone_filterbank_shape() {
        let (fb, rates) = semitone_filterbank(None, 85, 0.0).unwrap();
        assert_eq!(fb.len(), 85);
        assert_eq!(rates.len(), 85);
        assert!(rates[..36].iter().all(|&r| r == 882));
        assert!(rates[36..70].iter().all(|&r| r == 4410));
        assert!(rates[70..].iter().all(|&r| r == 22050));
        assert!(fb.iter().all(|s| s.len() == 4));

        // Tuning +0.5 promotes MIDI 93 (index 69) to order 5 while keeping rate tiers fixed.
        let (fb_p, rates_p) = semitone_filterbank(None, 85, 0.5).unwrap();
        assert_eq!(rates_p, rates);
        assert_eq!(fb_p[69].len(), 5);

        // Tuning -0.5 preserves rate tiers for MIDI 60 (index 36) and MIDI 94 (index 70).
        let (_, rates_m) = semitone_filterbank(None, 85, -0.5).unwrap();
        assert_eq!(rates_m[36], 4410);
        assert_eq!(rates_m[70], 22050);

        assert!(semitone_filterbank(None, 1 << 60, 0.0).is_err());
    }

    #[test]
    fn test_frequency_filterbank_windows_and_scales() {
        let f_in: Vec<Float> = (0..=100).map(|k| k as Float * 10.0).collect();
        let f_out = [100.0, 200.0, 400.0, 800.0];

        for win in [
            FilterBankWindow::Boxcar,
            FilterBankWindow::Triangle,
            FilterBankWindow::Hann,
            FilterBankWindow::Cosine,
            FilterBankWindow::Gaussian,
        ] {
            let fb = frequency_filterbank(
                &f_in,
                &f_out,
                None,
                win,
                FilterScale::Log,
                FilterBankNorm::None,
            )
            .unwrap();
            assert_eq!(fb.shape(), &[4, 101]);
            assert!(fb.iter().all(|v| v.is_finite() && *v >= 0.0));
            // Peak of row 1 (200 Hz) sits at bin 20 (200 Hz).
            assert_abs_diff_eq!(fb[(1, 20)], 1.0, epsilon = 1e-6);
        }

        // Single center requires explicit bandwidths.
        assert!(frequency_filterbank(
            &f_in,
            &[200.0],
            None,
            FilterBankWindow::Triangle,
            FilterScale::Linear,
            FilterBankNorm::None,
        )
        .is_err());
        let single = frequency_filterbank(
            &f_in,
            &[200.0],
            Some(&[100.0]),
            FilterBankWindow::Triangle,
            FilterScale::Linear,
            FilterBankNorm::Lp(1.0),
        )
        .unwrap();
        assert_eq!(single.shape(), &[1, 101]);
        assert_abs_diff_eq!(single.row(0).sum(), 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_logfrequency_24bpo_and_empty_low_bands() {
        let fb = logfrequency(
            22050.0,
            2048,
            None,
            24,
            None,
            0.0,
            FilterBankWindow::Triangle,
            FilterBankNorm::Slaney,
        )
        .unwrap();
        assert_eq!(fb.shape(), &[202, 1025]);
        assert!(fb.iter().all(|v| v.is_finite() && *v >= 0.0));
        // DC bin (0 Hz) must receive zero weight on log scale.
        assert!(fb.column(0).iter().all(|&v| v == 0.0));
        // Narrow low bands remain zero rows (findings.md: 32 zero rows for 24-bpo at 22050/2048).
        let zero_rows = fb
            .rows()
            .into_iter()
            .filter(|r| r.iter().all(|&v| v == 0.0))
            .count();
        assert_eq!(zero_rows, 32);
    }

    #[test]
    fn test_gaussian_filterbank_with_lp_norm_is_finite() {
        // Row 112 lies so far from every FFT bin that its norm is subnormal.
        for p in [1.0, 2.0, f64::INFINITY] {
            let fb = logfrequency(
                22050.0,
                2048,
                Some(200),
                12,
                Some(110.0),
                0.0,
                FilterBankWindow::Gaussian,
                FilterBankNorm::Lp(p),
            )
            .unwrap();
            assert!(fb.iter().all(|v| v.is_finite()), "p = {p}");
        }
    }

    #[test]
    fn test_pitch_filterbank_midi_and_ji5() {
        let fb = pitch_filterbank(
            22050.0,
            2048,
            128,
            None,
            VqtIntervals::Equal,
            12,
            0.0,
            FilterBankWindow::Boxcar,
            FilterBankNorm::None,
        )
        .unwrap();
        assert_eq!(fb.shape(), &[128, 1025]);
        // findings.md: 40 of 128 rows are empty at 22050/2048 (narrow low bands + 126, 127 above Nyquist).
        let zero_rows = fb
            .rows()
            .into_iter()
            .filter(|r| r.iter().all(|&v| v == 0.0))
            .count();
        assert_eq!(zero_rows, 40);
        // 440 Hz is bin 41 (~441.43 Hz) -> belongs strictly to MIDI 69.
        assert_eq!(fb[(69, 41)], 1.0);
        assert_eq!(fb.column(41).sum(), 1.0);

        let fb_ji5 = pitch_filterbank(
            22050.0,
            2048,
            84,
            None,
            VqtIntervals::Ji5,
            12,
            0.0,
            FilterBankWindow::Triangle,
            FilterBankNorm::Slaney,
        )
        .unwrap();
        assert_eq!(fb_ji5.shape(), &[84, 1025]);
        assert!(fb_ji5.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn test_filterbank_invalid_args() {
        for (fmin, tuning, named) in [(None, -20000.0, "tuning"), (Some(12000.0), 0.0, "fmin")] {
            let (window, norm) = (FilterBankWindow::Triangle, FilterBankNorm::Slaney);
            let result = logfrequency(22050.0, 2048, None, 12, fmin, tuning, window, norm);
            assert!(matches!(result, Err(SonaraError::InvalidParameter { param, .. }) if param == named));
        }
        assert!(logfrequency(
            0.0,
            2048,
            None,
            12,
            None,
            0.0,
            FilterBankWindow::Triangle,
            FilterBankNorm::Slaney,
        )
        .is_err());
        assert!(logfrequency(
            22050.0,
            2048,
            None,
            12,
            Some(12000.0),
            0.0,
            FilterBankWindow::Triangle,
            FilterBankNorm::Slaney,
        )
        .is_err());
        assert!(pitch_filterbank(
            22050.0,
            2048,
            0,
            None,
            VqtIntervals::Equal,
            12,
            0.0,
            FilterBankWindow::Boxcar,
            FilterBankNorm::None,
        )
        .is_err());
        assert!(frequency_filterbank(
            &[100.0, 50.0],
            &[50.0, 100.0],
            None,
            FilterBankWindow::Triangle,
            FilterScale::Linear,
            FilterBankNorm::None,
        )
        .is_err());
        assert!(frequency_filterbank(
            &[0.0, 100.0],
            &[100.0, 100.0],
            None,
            FilterBankWindow::Triangle,
            FilterScale::Linear,
            FilterBankNorm::None,
        )
        .is_err());
    }

    #[test]
    fn test_pitch_basis_shape_norm_and_fallback() {
        let w = pitch_basis(
            22050.0,
            2048,
            84,
            None,
            12,
            0.0,
            None,
            None,
            FilterBankWindow::Triangle,
            5,
            None,
            1e-4,
            Some(2.0),
        )
        .unwrap();
        assert_eq!(w.shape(), &[1025, 89]);
        assert!(w.iter().all(|v| v.is_finite() && *v >= 0.0));
        // Every column has unit L2 norm.
        for j in 0..w.ncols() {
            let l2: f64 = w.column(j).iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
            assert_abs_diff_eq!(l2, 1.0, epsilon = 1e-5);
        }

        // Pure fundamental with offset=0 uses nearest-bin fallback even for C1 (32.7 Hz, bw=0.96 Hz).
        let w_low = pitch_basis(
            22050.0,
            2048,
            12,
            None,
            12,
            0.0,
            Some(&[1.0]),
            None,
            FilterBankWindow::Triangle,
            0,
            None,
            0.0,
            None,
        )
        .unwrap();
        assert_eq!(w_low.shape(), &[1025, 12]);
        for j in 0..12 {
            assert!(w_low.column(j).sum() > 0.0, "column {j} must not be empty");
        }

        // Residual columns match sample-shifted cosine construction.
        let res = dct_residual_basis_f64(1025, 5, None);
        assert_eq!(res.shape(), &[1025, 5]);
        assert!(res.column(0).iter().all(|&v| (v - 1.0).abs() < 1e-15));
        for col in 1..5 {
            let min_v = res.column(col).iter().copied().fold(f64::INFINITY, f64::min);
            assert!(min_v.abs() < 1e-15, "residual col {col} min should be 0, got {min_v}");
        }

        // Invalid arguments.
        assert!(pitch_basis(
            0.0,
            2048,
            84,
            None,
            12,
            0.0,
            None,
            None,
            FilterBankWindow::Triangle,
            5,
            None,
            1e-4,
            Some(2.0),
        )
        .is_err());
        assert!(pitch_basis(
            22050.0,
            2048,
            84,
            None,
            12,
            0.0,
            Some(&[1.0, 2.0]),
            Some(&[1.0]),
            FilterBankWindow::Triangle,
            5,
            None,
            1e-4,
            Some(2.0),
        )
        .is_err());
        assert!(pitch_basis(
            22050.0,
            2048,
            84,
            None,
            12,
            0.0,
            None,
            None,
            FilterBankWindow::Triangle,
            5,
            None,
            -1e-4,
            Some(2.0),
        )
        .is_err());

        // Pitches so low that their harmonics would take forever; C1 with a short FFT is none.
        let low = |n_fft, fmin, tuning| {
            let window = FilterBankWindow::Triangle;
            pitch_basis(
                22050.0, n_fft, 84, fmin, 12, tuning, None, None, window, 5, None, 1e-4, Some(2.0),
            )
        };
        assert!(low(256, None, 0.0).is_ok());
        for (fmin, tuning, name) in [
            (Some(1e-3), 0.0, "fmin"),
            (Some(1e-30), 0.0, "fmin"),
            (None, -600.0, "tuning"),
        ] {
            let error = low(2048, fmin, tuning).unwrap_err();
            assert!(
                matches!(error, SonaraError::InvalidParameter { param, .. } if param == name),
                "{error}"
            );
        }
    }
}
