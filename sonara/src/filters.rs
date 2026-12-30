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

/// Create a diagonal filter matrix.
///
/// Returns an identity-like sparse filter of shape `(n, n)` with bandwidth `width`.
pub fn diagonal_filter(n: usize, width: usize) -> Array2<Float> {
    let mut filt = Array2::<Float>::zeros((n, n));
    let half = width / 2;

    for i in 0..n {
        for j in i.saturating_sub(half)..=(i + half).min(n - 1) {
            filt[(i, j)] = 1.0 / width as Float;
        }
    }

    filt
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
        let filt = diagonal_filter(5, 3);
        assert_eq!(filt.shape(), &[5, 5]);
        // Center diagonal should have value 1/3
        assert_abs_diff_eq!(filt[(2, 2)], 1.0 / 3.0, epsilon = 1e-5);
        // Neighbors should also have value
        assert_abs_diff_eq!(filt[(2, 1)], 1.0 / 3.0, epsilon = 1e-5);
        assert_abs_diff_eq!(filt[(2, 3)], 1.0 / 3.0, epsilon = 1e-5);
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
