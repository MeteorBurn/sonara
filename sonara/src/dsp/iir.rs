//! IIR (Infinite Impulse Response) digital filter implementations.
//!
//! Replaces scipy.signal.lfilter, filtfilt, sosfiltfilt, and elliptic bandpass SOS design.
//! Used for preemphasis, deemphasis, and iirt.

use ndarray::{Array1, ArrayView1};
use num_complex::Complex64;

use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Apply an IIR/FIR filter using Direct Form II Transposed.
///
/// Implements `y = lfilter(b, a, x)` matching scipy.signal.lfilter.
///
/// - `b`: Numerator coefficients (feedforward)
/// - `a`: Denominator coefficients (feedback). `a[0]` must be non-zero.
/// - `x`: Input signal
///
/// Returns the filtered signal.
pub fn lfilter(
    b: ArrayView1<Float>,
    a: ArrayView1<Float>,
    x: ArrayView1<Float>,
) -> Result<Array1<Float>> {
    if a.is_empty() || b.is_empty() {
        return Err(SonaraError::InvalidParameter {
            param: "b/a",
            reason: "filter coefficients must not be empty".into(),
        });
    }
    if a[0] == 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "a",
            reason: "a[0] must be non-zero".into(),
        });
    }

    let n = x.len();
    let order = b.len().max(a.len());

    // Normalize by a[0]
    let a0 = a[0];
    let b_norm: Vec<Float> = b.iter().map(|&v| v / a0).collect();
    let a_norm: Vec<Float> = a.iter().map(|&v| v / a0).collect();

    let mut y = Array1::<Float>::zeros(n);
    let mut state = vec![0.0_f32; order];

    for i in 0..n {
        // Output: y[i] = b[0]*x[i] + state[0]
        y[i] = b_norm[0] * x[i] + state[0];

        // Update state (Direct Form II Transposed)
        for j in 0..order - 1 {
            let b_j = if j + 1 < b_norm.len() {
                b_norm[j + 1]
            } else {
                0.0
            };
            let a_j = if j + 1 < a_norm.len() {
                a_norm[j + 1]
            } else {
                0.0
            };
            state[j] = b_j * x[i] - a_j * y[i] + state[j + 1];
        }
        state[order - 1] = 0.0;
    }

    Ok(y)
}

/// Compute steady-state initial conditions for Direct Form II Transposed `lfilter`
/// given unit-step input (matching `scipy.signal.lfilter_zi`).
fn lfilter_zi_f64(b_norm: &[f64], a_norm: &[f64]) -> Vec<f64> {
    let order = b_norm.len().max(a_norm.len());
    if order <= 1 {
        return Vec::new();
    }
    let n_state = order - 1;
    let sum_a: f64 = a_norm.iter().sum();
    if sum_a.abs() <= 1e-15 {
        return vec![0.0; n_state];
    }
    let h: f64 = b_norm.iter().sum::<f64>() / sum_a;
    let mut zi = vec![0.0_f64; n_state];
    let mut next_z = 0.0_f64;
    for j in (0..n_state).rev() {
        let b_next = b_norm.get(j + 1).copied().unwrap_or(0.0);
        let a_next = a_norm.get(j + 1).copied().unwrap_or(0.0);
        let z = b_next - h * a_next + next_z;
        zi[j] = z;
        next_z = z;
    }
    zi
}

/// Apply Direct Form II Transposed IIR filter in `f64` with initial state `zi * x0`.
fn lfilter_f64_with_zi(b_norm: &[f64], a_norm: &[f64], x: &[f64], zi: &[f64], x0: f64) -> Vec<f64> {
    let order = b_norm.len().max(a_norm.len());
    let n_state = order.saturating_sub(1);
    let mut state: Vec<f64> = zi.iter().map(|&z| z * x0).collect();
    state.resize(n_state, 0.0);
    let b0 = b_norm[0];

    let mut y = Vec::with_capacity(x.len());
    for &xi in x {
        let yi = b0 * xi + state.first().copied().unwrap_or(0.0);
        y.push(yi);
        for j in 0..n_state {
            let b_next = b_norm.get(j + 1).copied().unwrap_or(0.0);
            let a_next = a_norm.get(j + 1).copied().unwrap_or(0.0);
            let s_next = state.get(j + 1).copied().unwrap_or(0.0);
            state[j] = b_next * xi - a_next * yi + s_next;
        }
    }
    y
}

/// Odd-reflection edge extension of length `pad_len` on both ends (matching SciPy `_validate_pad`).
fn odd_ext_f64(x: &[f64], pad_len: usize) -> Vec<f64> {
    let n = x.len();
    let mut ext = Vec::with_capacity(n + 2 * pad_len);
    let x0 = x[0];
    for i in (1..=pad_len).rev() {
        ext.push(2.0 * x0 - x[i]);
    }
    ext.extend_from_slice(x);
    let x_last = x[n - 1];
    for i in 1..=pad_len {
        ext.push(2.0 * x_last - x[n - 1 - i]);
    }
    ext
}

/// Apply an IIR filter forward and backward for zero-phase filtering.
///
/// Equivalent to `scipy.signal.filtfilt` with odd-reflection padding (`3 * max(len(a), len(b))`)
/// and steady-state `lfilter_zi` initial conditions (`f64` internal state).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `b` or `a` is empty, non-finite, or `a[0] == 0`,
/// or `x` contains non-finite samples; returns [`SonaraError::InsufficientData`] if
/// `x.len() <= 3 * max(len(a), len(b))`.
pub fn filtfilt(
    b: ArrayView1<Float>,
    a: ArrayView1<Float>,
    x: ArrayView1<Float>,
) -> Result<Array1<Float>> {
    if a.is_empty() || b.is_empty() {
        return Err(SonaraError::InvalidParameter {
            param: "b/a",
            reason: "filter coefficients must not be empty".into(),
        });
    }
    if b.iter().any(|v| !v.is_finite()) || a.iter().any(|v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "b/a",
            reason: "filter coefficients must be finite".into(),
        });
    }
    if a[0] == 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "a",
            reason: "a[0] must be non-zero".into(),
        });
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "x",
            reason: "input signal must be finite".into(),
        });
    }

    let pad_len = 3 * a.len().max(b.len());
    let n = x.len();
    if n <= pad_len {
        return Err(SonaraError::InsufficientData {
            needed: pad_len + 1,
            got: n,
        });
    }

    let a0 = f64::from(a[0]);
    let b_norm: Vec<f64> = b.iter().map(|&v| f64::from(v) / a0).collect();
    let a_norm: Vec<f64> = a.iter().map(|&v| f64::from(v) / a0).collect();
    let zi = lfilter_zi_f64(&b_norm, &a_norm);

    let x_f64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let ext = odd_ext_f64(&x_f64, pad_len);

    let mut fwd = lfilter_f64_with_zi(&b_norm, &a_norm, &ext, &zi, ext[0]);
    fwd.reverse();
    let mut bwd = lfilter_f64_with_zi(&b_norm, &a_norm, &fwd, &zi, fwd[0]);
    bwd.reverse();

    Ok(Array1::from_iter(
        bwd[pad_len..pad_len + n].iter().map(|&v| v as Float),
    ))
}

/// Compute steady-state `sosfilt_zi` for normalized second-order sections in `f64`
/// (matching `scipy.signal.sosfilt_zi`).
fn sosfilt_zi_f64(sos_norm: &[[f64; 6]]) -> Vec<[f64; 2]> {
    let mut zi = Vec::with_capacity(sos_norm.len());
    let mut scale = 1.0_f64;
    for s in sos_norm {
        let [b0, b1, b2, _, a1, a2] = *s;
        let denom = 1.0 + a1 + a2;
        let h = if denom.abs() > 1e-15 {
            (b0 + b1 + b2) / denom
        } else {
            0.0
        };
        let z2 = b2 - h * a2;
        let z1 = b1 - h * a1 + z2;
        zi.push([z1 * scale, z2 * scale]);
        scale *= h;
    }
    zi
}

/// Apply an entire SOS cascade in Direct Form II Transposed (`f64`) in place, in the order of the
/// iterator, with initial state `zi * x0`.
fn sosfilt_f64_in_place<'a>(
    sos_norm: &[[f64; 6]],
    samples: impl Iterator<Item = &'a mut f64>,
    zi: &[[f64; 2]],
    x0: f64,
) {
    let mut state: Vec<[f64; 2]> = zi.iter().map(|&[z0, z1]| [z0 * x0, z1 * x0]).collect();

    for sample in samples {
        let mut v = *sample;
        for (sec, st) in sos_norm.iter().zip(state.iter_mut()) {
            let [b0, b1, b2, _, a1, a2] = *sec;
            let y = b0 * v + st[0];
            st[0] = b1 * v - a1 * y + st[1];
            st[1] = b2 * v - a2 * y;
            v = y;
        }
        *sample = v;
    }
}

/// Second-order sections (biquad cascade) forward-backward zero-phase filter in `f64`.
///
/// Matches `scipy.signal.sosfiltfilt` exactly: odd-reflection padding of length
/// `3 * (2 * L + 1 - min(#(b2 == 0), #(a2 == 0)))`, steady-state `sosfilt_zi` initial conditions,
/// and whole-cascade forward then backward filtering.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sos` is empty, has non-finite coefficients or
/// `a0 == 0`, or `x` contains non-finite samples; returns [`SonaraError::InsufficientData`] if
/// `x.len() <= padlen`.
pub fn sosfiltfilt_f64(sos: &[[f64; 6]], x: &[f64]) -> Result<Vec<f64>> {
    if sos.is_empty() {
        return Err(SonaraError::InvalidParameter {
            param: "sos",
            reason: "must contain at least one section".into(),
        });
    }
    let mut sos_norm = Vec::with_capacity(sos.len());
    for (idx, sec) in sos.iter().enumerate() {
        if sec.iter().any(|v| !v.is_finite()) {
            return Err(SonaraError::InvalidParameter {
                param: "sos",
                reason: format!("section {idx} contains non-finite coefficient"),
            });
        }
        let a0 = sec[3];
        if a0 == 0.0 {
            return Err(SonaraError::InvalidParameter {
                param: "sos",
                reason: format!("section {idx} has a0 == 0"),
            });
        }
        sos_norm.push([
            sec[0] / a0,
            sec[1] / a0,
            sec[2] / a0,
            1.0,
            sec[4] / a0,
            sec[5] / a0,
        ]);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "x",
            reason: "input signal must be finite".into(),
        });
    }

    let n_zero_b2 = sos_norm.iter().filter(|s| s[2] == 0.0).count();
    let n_zero_a2 = sos_norm.iter().filter(|s| s[5] == 0.0).count();
    let ntaps = 2 * sos_norm.len() + 1 - n_zero_b2.min(n_zero_a2);
    let pad_len = 3 * ntaps;

    let n = x.len();
    if n <= pad_len {
        return Err(SonaraError::InsufficientData {
            needed: pad_len + 1,
            got: n,
        });
    }

    // One buffer for both passes: `iirt` runs many bands of a long signal at once.
    let mut buf = odd_ext_f64(x, pad_len);
    let zi = sosfilt_zi_f64(&sos_norm);

    let first = buf[0];
    sosfilt_f64_in_place(&sos_norm, buf.iter_mut(), &zi, first);
    let last = buf[buf.len() - 1];
    sosfilt_f64_in_place(&sos_norm, buf.iter_mut().rev(), &zi, last);

    buf.truncate(pad_len + n);
    buf.drain(..pad_len);
    Ok(buf)
}

/// Second-order sections (biquad cascade) filter — forward and backward (`f32` wrapper).
///
/// Equivalent to `scipy.signal.sosfiltfilt`, running the whole cascade in `f64` with
/// steady-state `sosfilt_zi` initial conditions and SciPy's odd-reflection pad length.
///
/// # Errors
///
/// Propagates validation and insufficient-length errors from [`sosfiltfilt_f64`].
pub fn sosfiltfilt(sos: &[&[Float; 6]], x: ArrayView1<Float>) -> Result<Array1<Float>> {
    let sos_f64: Vec<[f64; 6]> = sos
        .iter()
        .map(|s| {
            [
                f64::from(s[0]),
                f64::from(s[1]),
                f64::from(s[2]),
                f64::from(s[3]),
                f64::from(s[4]),
                f64::from(s[5]),
            ]
        })
        .collect();
    let x_f64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let y_f64 = sosfiltfilt_f64(&sos_f64, &x_f64)?;
    Ok(Array1::from_iter(y_f64.into_iter().map(|v| v as Float)))
}

// Elliptic low-pass analog prototypes for passband ripple 1 dB, stopband attenuation 50 dB
// (Orfanidis 2006, verified against `scipy.signal.ellipap(N, 1, 50)` to 3e-15).
const ELLIP_K4: f64 = 0.524_058_436_103_692_3;
const ELLIP_Z4: [f64; 2] = [2.042_553_412_668_934, 4.664_439_710_622_709];
const ELLIP_P4: [(f64, f64); 2] = [
    (-0.119_489_332_367_127_87, 0.989_767_327_270_062_3),
    (-0.352_871_561_755_719_04, 0.446_676_005_987_971_47),
];
const ELLIP_G4: f64 = 0.003_162_277_660_168_380_3;

const ELLIP_Z5: [f64; 2] = [1.457_934_443_123_508_6, 2.152_300_631_080_973_6];
const ELLIP_P5: [(f64, f64); 2] = [
    (-0.062_612_649_680_538_7, 0.996_012_856_918_067_5),
    (-0.227_138_582_640_301_93, 0.694_939_274_684_208_1),
];
const ELLIP_P5_REAL: f64 = -0.347_859_716_716_660_6;
const ELLIP_G5: f64 = 0.018_807_850_797_134_082;

/// Design a pure-Rust digital elliptic bandpass filter in second-order sections (`f64`) for
/// Chroma Toolbox / `librosa.filters.semitone_filterbank` (`Q = 25`, passband `±2%`,
/// stopband `±4%`, 1 dB passband ripple, 50 dB stopband attenuation).
///
/// Uses exact order selection (`N = 4` or `N = 5`), Orfanidis (2006) low-pass to band-pass
/// transformation, and bilinear transform (`s = (z - 1) / (z + 1)`).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `fc` or `fs` is non-finite or non-positive, or
/// if the stopband upper edge `1.04 * fc` reaches or exceeds Nyquist `fs / 2`.
pub fn design_semitone_elliptic_sos(fc: f64, fs: f64) -> Result<Vec<[f64; 6]>> {
    if !fc.is_finite() || fc <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "fc",
            reason: format!("must be finite and > 0, got {fc}"),
        });
    }
    if !fs.is_finite() || fs <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "fs",
            reason: format!("must be finite and > 0, got {fs}"),
        });
    }
    let nyq = 0.5 * fs;
    if 1.04 * fc >= nyq {
        return Err(SonaraError::InvalidParameter {
            param: "fc",
            reason: format!(
                "upper stopband edge (1.04 * {fc} = {:.2} Hz) must be < Nyquist ({nyq} Hz)",
                1.04 * fc
            ),
        });
    }

    let prewarp = |f: f64| (std::f64::consts::PI * f / fs).tan();
    let p1 = prewarp(0.98 * fc);
    let p2 = prewarp(1.02 * fc);
    let s1 = prewarp(0.96 * fc);
    let s2 = prewarp(1.04 * fc);
    let bw = p2 - p1;
    let w2 = p1 * p2;

    let nat = ((s1 * s1 - w2) / (s1 * bw))
        .abs()
        .min(((s2 * s2 - w2) / (s2 * bw)).abs());

    let (order, z_im, p_pairs, p_real, mut gain) = if nat * ELLIP_K4 >= 1.0 {
        (4_usize, ELLIP_Z4, ELLIP_P4, None, ELLIP_G4)
    } else {
        (5_usize, ELLIP_Z5, ELLIP_P5, Some(ELLIP_P5_REAL), ELLIP_G5)
    };

    let upper_roots = |r: Complex64| -> [Complex64; 2] {
        let h = r * (0.5 * bw);
        let d = (h * h - Complex64::new(w2, 0.0)).sqrt();
        let mut a = h + d;
        let mut b = h - d;
        if a.im < 0.0 {
            a = a.conj();
        }
        if b.im < 0.0 {
            b = b.conj();
        }
        if a.im <= b.im {
            [a, b]
        } else {
            [b, a]
        }
    };

    let one = Complex64::new(1.0, 0.0);
    let bilinear = |s: Complex64| (one + s) / (one - s);

    let mut sections = Vec::with_capacity(order);
    for (&zi, &(pr, pi)) in z_im.iter().zip(&p_pairs) {
        let zs = upper_roots(Complex64::new(0.0, zi));
        let ps = upper_roots(Complex64::new(pr, pi));
        for (sz, sp) in zs.into_iter().zip(ps) {
            gain *= (one - sz).norm_sqr() / (one - sp).norm_sqr();
            let zd = bilinear(sz);
            let pd = bilinear(sp);
            sections.push([
                1.0,
                -2.0 * zd.re,
                zd.norm_sqr(),
                1.0,
                -2.0 * pd.re,
                pd.norm_sqr(),
            ]);
        }
    }

    if let Some(pr) = p_real {
        let sp = upper_roots(Complex64::new(pr, 0.0))[0];
        gain *= bw / (one - sp).norm_sqr();
        let pd = bilinear(sp);
        sections.push([1.0, 0.0, -1.0, 1.0, -2.0 * pd.re, pd.norm_sqr()]);
    }

    // Place poles nearest the unit circle last (matching SciPy zpk2sos convention).
    sections.sort_by(|a, b| a[5].total_cmp(&b[5]));

    let per_sec_gain = gain.abs().powf(1.0 / order as f64);
    for sec in &mut sections {
        sec[0] *= per_sec_gain;
        sec[1] *= per_sec_gain;
        sec[2] *= per_sec_gain;
    }

    Ok(sections)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;

    #[test]
    fn test_lfilter_identity() {
        // Passthrough: b=[1], a=[1]
        let b = array![1.0];
        let a = array![1.0];
        let x = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let y = lfilter(b.view(), a.view(), x.view()).unwrap();
        for i in 0..x.len() {
            assert_abs_diff_eq!(y[i], x[i], epsilon = 1e-5);
        }
    }

    #[test]
    fn test_lfilter_fir() {
        // Simple FIR: moving average of 2 samples
        // b=[0.5, 0.5], a=[1]
        let b = array![0.5, 0.5];
        let a = array![1.0];
        let x = array![1.0, 3.0, 5.0, 7.0];
        let y = lfilter(b.view(), a.view(), x.view()).unwrap();
        assert_abs_diff_eq!(y[0], 0.5, epsilon = 1e-5); // 0.5*1 + 0.5*0
        assert_abs_diff_eq!(y[1], 2.0, epsilon = 1e-5); // 0.5*3 + 0.5*1
        assert_abs_diff_eq!(y[2], 4.0, epsilon = 1e-5); // 0.5*5 + 0.5*3
        assert_abs_diff_eq!(y[3], 6.0, epsilon = 1e-5); // 0.5*7 + 0.5*5
    }

    #[test]
    fn test_lfilter_first_order_iir() {
        // First-order IIR: y[n] = x[n] + 0.5*y[n-1]
        // b=[1], a=[1, -0.5]
        let b = array![1.0];
        let a = array![1.0, -0.5];
        let x = array![1.0, 0.0, 0.0, 0.0, 0.0];
        let y = lfilter(b.view(), a.view(), x.view()).unwrap();
        // Impulse response: 1, 0.5, 0.25, 0.125, 0.0625
        assert_abs_diff_eq!(y[0], 1.0, epsilon = 1e-5);
        assert_abs_diff_eq!(y[1], 0.5, epsilon = 1e-5);
        assert_abs_diff_eq!(y[2], 0.25, epsilon = 1e-5);
        assert_abs_diff_eq!(y[3], 0.125, epsilon = 1e-5);
        assert_abs_diff_eq!(y[4], 0.0625, epsilon = 1e-5);
    }

    #[test]
    fn test_lfilter_empty_error() {
        let b = Array1::<Float>::zeros(0);
        let a = array![1.0];
        let x = array![1.0];
        assert!(lfilter(b.view(), a.view(), x.view()).is_err());
    }

    #[test]
    fn test_filtfilt_zero_phase() {
        // filtfilt of a sine signal should preserve phase (no group delay shift)
        let b = array![0.2, 0.6, 0.2]; // low-pass FIR
        let a = array![1.0];
        let n = 200;
        let x = Array1::from_shape_fn(n, |i| {
            (2.0 * std::f32::consts::PI * 5.0 * i as Float / n as Float).sin()
        });
        let y = filtfilt(b.view(), a.view(), x.view()).unwrap();

        // Zero-phase: peaks of output should align with peaks of input
        // Find peak of input in the middle region
        let mid = n / 2;
        let input_peak = (mid - 10..mid + 10)
            .max_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap())
            .unwrap();
        let output_peak = (mid - 10..mid + 10)
            .max_by(|&a, &b| y[a].partial_cmp(&y[b]).unwrap())
            .unwrap();
        // Peaks should be within 1 sample of each other (zero phase)
        assert!(
            (input_peak as i64 - output_peak as i64).unsigned_abs() <= 1,
            "filtfilt should be zero-phase: input peak at {input_peak}, output at {output_peak}"
        );
    }

    #[test]
    fn test_filtfilt_vs_double_lfilter() {
        // filtfilt should produce a smoother result than single lfilter
        let b = array![0.1, 0.2, 0.4, 0.2, 0.1];
        let a = array![1.0];
        let x = Array1::from_shape_fn(200, |i| (i as Float * 0.3).sin() + (i as Float * 1.7).sin());

        let single = lfilter(b.view(), a.view(), x.view()).unwrap();
        let double = filtfilt(b.view(), a.view(), x.view()).unwrap();

        // Double filtering has same length
        assert_eq!(double.len(), x.len());

        // Double filtering attenuates high frequencies more
        let diff_single: Float = single
            .windows(2)
            .into_iter()
            .map(|w| (w[1] - w[0]).abs())
            .sum::<Float>();
        let diff_double: Float = double
            .windows(2)
            .into_iter()
            .map(|w| (w[1] - w[0]).abs())
            .sum::<Float>();
        assert!(diff_double < diff_single, "filtfilt should be smoother");
    }

    #[test]
    fn test_design_semitone_elliptic_midi_69_vector_and_order_5() {
        // Test vector from findings.md (440 Hz at 4410 Hz, 4 sections, [g, b1, g, 1, a1, a2]).
        let sos = design_semitone_elliptic_sos(440.0, 4410.0).unwrap();
        assert_eq!(sos.len(), 4);
        let g = 0.236_667_242_695_199_12_f64;
        let expected = [
            (-0.365_792_713_940_093, -1.606_052_708_790_736_4, 0.991_122_444_897_197_9),
            (-0.398_317_192_072_261_74, -1.619_245_395_567_106_4, 0.991_258_103_439_485_3),
            (-0.375_998_070_138_467_9, -1.602_583_983_571_660_9, 0.996_957_326_640_957_2),
            (-0.390_222_923_208_289_55, -1.631_742_028_140_566_1, 0.997_059_677_814_025),
        ];
        for (sec, (b1, a1, a2)) in sos.iter().zip(expected) {
            assert_abs_diff_eq!(sec[0], g, epsilon = 1e-12);
            assert_abs_diff_eq!(sec[1], b1, epsilon = 1e-12);
            assert_abs_diff_eq!(sec[2], g, epsilon = 1e-12);
            assert_abs_diff_eq!(sec[3], 1.0, epsilon = 1e-15);
            assert_abs_diff_eq!(sec[4], a1, epsilon = 1e-12);
            assert_abs_diff_eq!(sec[5], a2, epsilon = 1e-12);
        }

        // Order-5 case: MIDI 93 at tuning +0.5 (4410 Hz).
        let fc_93_plus = 440.0 * ((93.5 - 69.0) / 12.0_f64).exp2();
        let sos5 = design_semitone_elliptic_sos(fc_93_plus, 4410.0).unwrap();
        assert_eq!(sos5.len(), 5);

        // Nyquist overflow must error.
        assert!(design_semitone_elliptic_sos(11000.0, 22050.0).is_err());
    }

    #[test]
    fn test_sosfiltfilt_f64_constant_and_passband_attenuation() {
        let sos = design_semitone_elliptic_sos(440.0, 4410.0).unwrap();
        // Pure 440 Hz tone at 4410 Hz (3 s so edge ring-down > 1 s): -2 dB after two passes.
        let n = 4410 * 3;
        let x: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 4410.0).sin())
            .collect();
        let y = sosfiltfilt_f64(&sos, &x).unwrap();
        let rms_in: f64 = (x[4410..8820].iter().map(|v| v * v).sum::<f64>() / 4410.0).sqrt();
        let rms_out: f64 = (y[4410..8820].iter().map(|v| v * v).sum::<f64>() / 4410.0).sqrt();
        let gain_db = 20.0 * (rms_out / rms_in).log10();
        assert!(
            (gain_db - (-2.0)).abs() < 0.05,
            "expected ~-2.0 dB at band center, got {gain_db:.4} dB"
        );

        // Out-of-band 500 Hz tone (>2 semitones away) is attenuated by >95 dB.
        let x_oob: Vec<f64> = (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * 500.0 * i as f64 / 4410.0).sin())
            .collect();
        let y_oob = sosfiltfilt_f64(&sos, &x_oob).unwrap();
        let rms_oob: f64 = (y_oob[4410..8820].iter().map(|v| v * v).sum::<f64>() / 4410.0).sqrt();
        let oob_db = 20.0 * (rms_oob / rms_in).log10();
        assert!(oob_db < -95.0, "expected <-95 dB out of band, got {oob_db:.2} dB");

        // Too-short signal (<= 27 samples for L=4) must error.
        assert!(sosfiltfilt_f64(&sos, &vec![0.0; 27]).is_err());
        assert!(sosfiltfilt_f64(&[], &x).is_err());
    }
}
