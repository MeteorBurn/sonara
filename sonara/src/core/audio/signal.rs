//! Time-domain utilities: autocorrelation, LPC, zero crossings, test signals and mu-law companding.

use std::f32::consts::PI;

use ndarray::{Array1, ArrayView1};

use crate::error::{Result, SonaraError};
use crate::types::Float;

// ============================================================
// Time-domain processing
// ============================================================

/// Compute the autocorrelation of a 1-D signal.
///
/// Uses the FFT method: autocorrelation = ifft(|fft(x)|²).
pub fn autocorrelate(y: ArrayView1<Float>, max_size: Option<usize>) -> Result<Array1<Float>> {
    let n = y.len();
    let fft_size = (2 * n).next_power_of_two();

    // Zero-pad to fft_size
    let mut padded = vec![0.0; fft_size];
    for i in 0..n {
        padded[i] = y[i];
    }

    // FFT
    let mut spectrum = crate::core::fft::rfft_alloc(&mut padded)?;

    // |X|² (power spectrum)
    for c in spectrum.iter_mut() {
        *c = num_complex::Complex::new(c.norm_sqr(), 0.0);
    }

    // IFFT
    let autocorr = crate::core::fft::irfft_alloc(&mut spectrum, fft_size)?;

    // Trim and normalize
    let max_lag = max_size.unwrap_or(n).min(n);
    let mut result = Array1::<Float>::zeros(max_lag);
    let scale = 1.0 / fft_size as Float;
    for i in 0..max_lag {
        result[i] = autocorr[i] * scale;
    }

    Ok(result)
}

/// Linear Prediction Coefficients via the Burg method.
///
/// Returns `order + 1` coefficients where the first is always 1.0.
pub fn lpc(y: ArrayView1<Float>, order: usize) -> Result<Array1<Float>> {
    let n = y.len();
    if n <= order {
        return Err(SonaraError::InsufficientData {
            needed: order + 1,
            got: n,
        });
    }

    // Levinson-Durbin recursion on autocorrelation
    let acf = autocorrelate(y, Some(order + 1))?;

    if acf[0].abs() < 1e-30 {
        // Signal is essentially zero
        let mut coeffs = Array1::<Float>::zeros(order + 1);
        coeffs[0] = 1.0;
        return Ok(coeffs);
    }

    let mut a = vec![0.0; order + 1];
    let mut a_prev = vec![0.0; order + 1];
    a[0] = 1.0;
    a_prev[0] = 1.0;

    let mut error = acf[0];

    for i in 1..=order {
        // Compute reflection coefficient
        let mut lambda = 0.0;
        for j in 0..i {
            lambda -= a_prev[j] * acf[i - j];
        }
        lambda /= error;

        // Update coefficients
        for j in 0..=i {
            a[j] = a_prev[j] + lambda * a_prev[i - j];
        }

        // Update error
        error *= 1.0 - lambda * lambda;

        if error.abs() < 1e-30 {
            break;
        }

        // Copy for next iteration
        a_prev[..=i].copy_from_slice(&a[..=i]);
    }

    Ok(Array1::from_vec(a))
}

/// Count zero crossings in a signal.
///
/// Returns a boolean array where `true` indicates a zero crossing.
pub fn zero_crossings(y: ArrayView1<Float>, threshold: Float) -> Array1<bool> {
    let n = y.len();
    if n < 2 {
        return Array1::from_elem(n, false);
    }

    Array1::from_shape_fn(n, |i| {
        if i == 0 {
            false
        } else {
            let a = if y[i - 1].abs() <= threshold {
                0.0
            } else {
                y[i - 1]
            };
            let b = if y[i].abs() <= threshold { 0.0 } else { y[i] };
            (a > 0.0 && b <= 0.0) || (a <= 0.0 && b > 0.0)
        }
    })
}

// ============================================================
// Signal generation
// ============================================================

/// Generate click (impulse) signals at specified times.
pub fn clicks(
    times: &[Float],
    sr: u32,
    length: usize,
    click_freq: Float,
    click_duration: Float,
) -> Array1<Float> {
    let mut y = Array1::<Float>::zeros(length);
    let click_samples = (click_duration * sr as Float).ceil() as usize;

    for &t in times {
        let start = (t * sr as Float).round() as usize;
        for i in 0..click_samples {
            let idx = start + i;
            if idx < length {
                y[idx] += (2.0 * PI * click_freq * i as Float / sr as Float).sin();
            }
        }
    }

    y
}

/// Generate a pure tone (sine wave).
pub fn tone(frequency: Float, sr: u32, length: usize) -> Array1<Float> {
    Array1::from_shape_fn(length, |i| {
        (2.0 * PI * frequency * i as Float / sr as Float).sin()
    })
}

/// Generate a chirp (swept-frequency sine wave).
///
/// Linear sweep from `fmin` to `fmax` over `length` samples.
pub fn chirp(fmin: Float, fmax: Float, sr: u32, length: usize) -> Array1<Float> {
    let duration = length as Float / sr as Float;
    Array1::from_shape_fn(length, |i| {
        let t = i as Float / sr as Float;
        let phase = 2.0 * PI * (fmin * t + (fmax - fmin) * t * t / (2.0 * duration));
        phase.sin()
    })
}

// ============================================================
// Companding
// ============================================================

/// Mu-law compression.
///
/// `y = sign(x) * ln(1 + mu*|x|) / ln(1 + mu)`
pub fn mu_compress(x: ArrayView1<Float>, mu: Float) -> Array1<Float> {
    let log_mu = (1.0 + mu).ln();
    x.mapv(|v| v.signum() * (1.0 + mu * v.abs()).ln() / log_mu)
}

/// Mu-law expansion (inverse of mu_compress).
///
/// `x = sign(y) * (1/mu) * ((1 + mu)^|y| - 1)`
pub fn mu_expand(y: ArrayView1<Float>, mu: Float) -> Array1<Float> {
    y.mapv(|v| v.signum() * ((1.0 + mu).powf(v.abs()) - 1.0) / mu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::{array, s};

    #[test]
    fn test_tone_440hz() {
        let y = tone(440.0, 22050, 22050);
        assert_eq!(y.len(), 22050);
        // Check it starts at zero
        assert_abs_diff_eq!(y[0], 0.0, epsilon = 1e-5);
        // Check energy is reasonable (RMS of sine = 1/sqrt(2))
        let rms = (y.mapv(|v| v * v).sum() / y.len() as Float).sqrt();
        assert_abs_diff_eq!(rms, 1.0 / 2.0_f32.sqrt(), epsilon = 0.01);
    }

    #[test]
    fn test_chirp_basic() {
        let y = chirp(100.0, 1000.0, 22050, 22050);
        assert_eq!(y.len(), 22050);
        // Values should be in [-1, 1]
        for &v in y.iter() {
            assert!((-1.01..=1.01).contains(&v));
        }
    }

    #[test]
    fn test_mu_compress_expand_roundtrip() {
        let x = array![-0.8, -0.3, 0.0, 0.5, 1.0];
        let mu = 255.0;
        let compressed = mu_compress(x.view(), mu);
        let expanded = mu_expand(compressed.view(), mu);
        for i in 0..x.len() {
            assert_abs_diff_eq!(x[i], expanded[i], epsilon = 1e-5);
        }
    }

    #[test]
    fn test_mu_compress_zero() {
        let x = array![0.0];
        let compressed = mu_compress(x.view(), 255.0);
        assert_abs_diff_eq!(compressed[0], 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_zero_crossings_sine() {
        let n = 1000;
        let y = Array1::from_shape_fn(n, |i| (2.0 * PI * 10.0 * i as Float / n as Float).sin());
        let zc = zero_crossings(y.view(), 0.0);
        let count: usize = zc.iter().filter(|&&v| v).count();
        // 10 cycles → ~20 zero crossings
        assert!((18..=22).contains(&count), "got {count} crossings");
    }

    #[test]
    fn test_zero_crossings_threshold() {
        let y = array![0.0, 0.01, -0.01, 0.0];
        // With high threshold, small values are treated as zero → fewer crossings
        let zc = zero_crossings(y.view(), 0.1);
        let count: usize = zc.iter().filter(|&&v| v).count();
        assert_eq!(count, 0);
    }

    #[test]
    fn test_autocorrelate_sine() {
        let n = 2048;
        let freq = 100.0;
        let sr = 22050.0;
        let y = Array1::from_shape_fn(n, |i| (2.0 * PI * freq * i as Float / sr).sin());
        let acf = autocorrelate(y.view(), Some(n)).unwrap();
        // Autocorrelation of sine peaks at 0 and at period
        assert!(acf[0] > 0.0); // Peak at lag 0
        let period_samples = (sr / freq).round() as usize;
        // Should have a peak near the period
        let peak_region = &acf.as_slice().unwrap()[period_samples - 5..period_samples + 5];
        let local_max = peak_region
            .iter()
            .copied()
            .fold(Float::NEG_INFINITY, Float::max);
        assert!(
            local_max > acf[0] * 0.5,
            "autocorrelation should peak near period"
        );
    }

    #[test]
    fn test_lpc_basic() {
        let y = Array1::from_shape_fn(256, |i| (i as Float * 0.1).sin());
        let coeffs = lpc(y.view(), 4).unwrap();
        assert_eq!(coeffs.len(), 5); // order + 1
        assert_abs_diff_eq!(coeffs[0], 1.0, epsilon = 1e-5); // first coeff is always 1
    }

    #[test]
    fn test_lpc_insufficient_data() {
        let y = array![1.0, 2.0];
        assert!(lpc(y.view(), 5).is_err());
    }

    #[test]
    fn test_clicks_basic() {
        let y = clicks(&[0.0, 0.5], 22050, 22050, 1000.0, 0.01);
        assert_eq!(y.len(), 22050);
        // Should have energy near the click times
        assert!(y.slice(s![0..220]).iter().any(|&v| v.abs() > 0.01));
        let mid = 22050 / 2;
        assert!(y.slice(s![mid..mid + 220]).iter().any(|&v| v.abs() > 0.01));
    }
}
