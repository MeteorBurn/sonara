//! Harmonic analysis — salience, interp_harmonics, f0_harmonics.
//!
//! Salience, interp_harmonics, and f0_harmonics.

use crate::error::{Result, SonaraError};
use crate::types::Float;
#[cfg(test)]
use ndarray::Array1;
use ndarray::{s, Array2, ArrayView1, ArrayView2};

/// Compute harmonic salience.
///
/// Sums spectrogram energy at harmonics of each frequency bin,
/// producing a pitch salience function.
///
/// - `s`: Magnitude spectrogram (n_bins, n_frames)
/// - `freqs`: Frequency array for each bin
/// - `harmonics`: Which harmonics to sum (e.g., [1, 2, 3, 4, 5])
/// - `weights`: Weight for each harmonic (None = uniform)
/// - `_fill_value`: Has no effect
///
/// A harmonic outside the frequencies adds nothing. The sum is not divided by the weights.
pub fn salience(
    s: ArrayView2<Float>,
    freqs: ArrayView1<Float>,
    harmonics: &[usize],
    weights: Option<&[Float]>,
    _fill_value: Float,
) -> Result<Array2<Float>> {
    let n_bins = s.nrows();
    let n_frames = s.ncols();

    let default_weights: Vec<Float> = vec![1.0; harmonics.len()];
    let w = weights.unwrap_or(&default_weights);

    let mut sal = Array2::<Float>::zeros((n_bins, n_frames));

    for t in 0..n_frames {
        for i in 0..n_bins {
            if freqs[i] <= 0.0 {
                continue;
            }
            let mut sum = 0.0;
            for (hi, &h) in harmonics.iter().enumerate() {
                let target_freq = freqs[i] * h as Float;
                if !(freqs[0]..=freqs[n_bins - 1]).contains(&target_freq) {
                    continue;
                }
                // Find nearest bin
                let bin = freqs
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        ((**a) - target_freq)
                            .abs()
                            .partial_cmp(&((**b) - target_freq).abs())
                            .unwrap()
                    })
                    .map(|(idx, _)| idx);

                if let Some(bin_idx) = bin {
                    let weight = if hi < w.len() { w[hi] } else { 1.0 };
                    sum += weight * s[(bin_idx, t)];
                }
            }
            sal[(i, t)] = sum;
        }
    }

    Ok(sal)
}

/// The bins below and above `target` for a linear interpolation, and the share of the upper one.
/// `None` outside the frequencies; on a bin, the last one too, it is that bin alone.
fn bins_around(freqs: ArrayView1<Float>, target: Float) -> Option<(usize, usize, Float)> {
    let last = freqs.len().checked_sub(1)?;
    let lo = freqs.iter().rposition(|&f| f <= target)?;
    if freqs[lo] == target {
        return Some((lo, lo, 0.0));
    }
    (lo < last).then(|| {
        (
            lo,
            lo + 1,
            (target - freqs[lo]) / (freqs[lo + 1] - freqs[lo]),
        )
    })
}

/// Interpolate energy at harmonics of given frequencies.
/// A harmonic outside the frequencies gets `fill_value`.
///
/// - `s`: Spectrogram (n_bins, n_frames)
/// - `freqs`: Frequency for each bin
/// - `harmonics`: Harmonic numbers to extract
///
/// Returns shape (n_harmonics, n_bins, n_frames) flattened to (n_harmonics * n_bins, n_frames)
/// for simplicity. Use reshape as needed.
pub fn interp_harmonics(
    s: ArrayView2<Float>,
    freqs: ArrayView1<Float>,
    harmonics: &[Float],
    fill_value: Float,
) -> Result<Array2<Float>> {
    let n_bins = s.nrows();
    let n_frames = s.ncols();
    let n_harm = harmonics.len();

    let mut result = Array2::from_elem((n_harm * n_bins, n_frames), fill_value);

    for (hi, &h) in harmonics.iter().enumerate() {
        for i in 0..n_bins {
            if let Some((lo, hi_bin, frac)) = bins_around(freqs.slice(s![..n_bins]), freqs[i] * h) {
                for t in 0..n_frames {
                    result[(hi * n_bins + i, t)] =
                        (1.0 - frac) * s[(lo, t)] + frac * s[(hi_bin, t)];
                }
            }
        }
    }

    Ok(result)
}

/// Extract energy at harmonics of a time-varying f0.
/// A harmonic outside the frequencies gets `fill_value`.
///
/// - `s`: Spectrogram (n_bins, n_frames)
/// - `freqs`: Frequency for each bin
/// - `f0`: Fundamental frequency per frame (n_frames,)
/// - `harmonics`: Which harmonics to extract
///
/// Returns shape (n_harmonics, n_frames).
pub fn f0_harmonics(
    s: ArrayView2<Float>,
    freqs: ArrayView1<Float>,
    f0: ArrayView1<Float>,
    harmonics: &[Float],
    fill_value: Float,
) -> Result<Array2<Float>> {
    let n_bins = s.nrows();
    let n_frames = s.ncols();
    let n_harm = harmonics.len();

    if f0.len() != n_frames {
        return Err(SonaraError::ShapeMismatch {
            expected: format!("{n_frames}"),
            got: format!("{}", f0.len()),
        });
    }

    let mut result = Array2::from_elem((n_harm, n_frames), fill_value);

    for t in 0..n_frames {
        if f0[t].is_nan() || f0[t] <= 0.0 {
            continue;
        }
        for (hi, &h) in harmonics.iter().enumerate() {
            if let Some((lo, hi_bin, frac)) = bins_around(freqs.slice(s![..n_bins]), f0[t] * h) {
                result[(hi, t)] = (1.0 - frac) * s[(lo, t)] + frac * s[(hi_bin, t)];
            }
        }
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bins at 0, 100, 200 and 300 Hz with the values 1, 2, 3 and 4.
    fn ramp() -> (Array2<Float>, Array1<Float>) {
        let s = Array2::from_shape_fn((4, 1), |(i, _)| i as Float + 1.0);
        (s, Array1::from_shape_fn(4, |i| 100.0 * i as Float))
    }

    #[test]
    fn harmonics_above_the_last_bin_are_not_read_from_it() {
        let (s, freqs) = ramp();
        // Row 100 Hz: 100 + 200 + 300 Hz; row 200 Hz: only itself; row 300 Hz: only itself.
        let sal = salience(s.view(), freqs.view(), &[1, 2, 3], None, 0.0).unwrap();
        assert_eq!(sal.column(0).to_vec(), [0.0, 2.0 + 3.0 + 4.0, 3.0, 4.0]);

        // Twice 0, 100, 200 and 300 Hz; once and a half, where 1.5 * 200 Hz lies on the last bin.
        let twice = interp_harmonics(s.view(), freqs.view(), &[2.0, 1.5], -1.0).unwrap();
        assert_eq!(
            twice.column(0).to_vec(),
            [1.0, 3.0, -1.0, -1.0, 1.0, 2.5, 4.0, -1.0]
        );

        let f0 = ndarray::arr1(&[150.0]);
        let row = f0_harmonics(s.view(), freqs.view(), f0.view(), &[1.0, 2.0, 3.0], -1.0).unwrap();
        assert_eq!(row.column(0).to_vec(), [2.5, 4.0, -1.0]);
    }

    #[test]
    fn test_salience_shape() {
        let s = Array2::from_shape_fn((128, 20), |(i, j)| (i + j) as Float * 0.01);
        let freqs = Array1::from_shape_fn(128, |i| i as Float * 100.0);
        let sal = salience(s.view(), freqs.view(), &[1, 2, 3], None, 0.0).unwrap();
        assert_eq!(sal.shape(), &[128, 20]);
    }

    #[test]
    fn test_interp_harmonics_shape() {
        let s = Array2::from_shape_fn((64, 10), |(i, j)| (i + j) as Float * 0.01);
        let freqs = Array1::from_shape_fn(64, |i| i as Float * 50.0 + 50.0);
        let result = interp_harmonics(s.view(), freqs.view(), &[1.0, 2.0, 3.0], 0.0).unwrap();
        assert_eq!(result.nrows(), 3 * 64);
        assert_eq!(result.ncols(), 10);
    }

    #[test]
    fn test_f0_harmonics_shape() {
        let s = Array2::from_shape_fn((64, 10), |(i, j)| (i + j) as Float * 0.01);
        let freqs = Array1::from_shape_fn(64, |i| i as Float * 50.0 + 50.0);
        let f0 = Array1::from_elem(10, 440.0);
        let result =
            f0_harmonics(s.view(), freqs.view(), f0.view(), &[1.0, 2.0, 3.0], 0.0).unwrap();
        assert_eq!(result.shape(), &[3, 10]);
    }
}
