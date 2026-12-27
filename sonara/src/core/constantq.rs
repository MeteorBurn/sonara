//! Constant-Q and Variable-Q Transform.
//!
//! CQT, VQT, hybrid CQT, pseudo CQT, inverse CQT, and Griffin-Lim CQT.
//!
//! The CQT provides logarithmically-spaced frequency resolution, making it
//! ideal for music analysis where pitch is perceived logarithmically.
//! The VQT generalizes CQT with a variable Q-factor (gamma parameter).
//!
//! Architecture: cqt → vqt(gamma=0); hybrid_cqt is cqt, pseudo_cqt its magnitude.
//! VQT uses recursive octave-wise downsampling with per-octave filterbanks.

use std::f32::consts::PI;

#[cfg(test)]
use ndarray::Axis;
use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1};
use num_complex::Complex;
use rayon::prelude::*;

use crate::core::audio::resample_rubato;
use crate::core::{convert, fft, spectrum};
use crate::error::{Result, SonaraError};
use crate::types::*;

// ============================================================
// Public API
// ============================================================

/// Constant-Q Transform.
///
/// Computes the CQT of a signal using logarithmically-spaced frequency bins.
/// Delegates to `vqt` with `gamma=0` for true constant-Q behavior.
///
/// Returns complex CQT matrix of shape `(n_bins, n_frames)`.
pub fn cqt(
    y: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    fmin: Option<Float>,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: Float,
) -> Result<Array2<ComplexFloat>> {
    vqt(
        y,
        sr,
        hop_length,
        fmin,
        n_bins,
        bins_per_octave,
        filter_scale,
        0.0,
    )
}

/// Variable-Q Transform.
///
/// Generalization of CQT where `gamma` controls how the Q-factor varies.
/// - `gamma=0`: constant-Q (standard CQT)
/// - `gamma>0`: variable-Q (lower frequencies get wider bandwidth)
///
/// Each value is the sum of the samples around the frame's centre, multiplied by a Hann window and
/// a complex exponential that is 1 at the centre, and divided by the length of the window (Brown
/// 1991; Schörkhuber and Klapuri 2010). A sine of amplitude `a` on a row therefore gives `a / 4`
/// in every octave.
///
/// Uses octave-wise recursive downsampling: processes one octave at a time,
/// low-passing the signal and halving its rate between octaves for efficiency.
pub fn vqt(
    y: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    fmin: Option<Float>,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: Float,
    gamma: Float,
) -> Result<Array2<ComplexFloat>> {
    let sr_f = sr as Float;
    let fmin = fmin.unwrap_or(32.7032); // C1

    check_rows(n_bins, fmin, bins_per_octave)?;
    if hop_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }
    // Validate signal before any pre-downsampling so non-finite or empty audio
    // never reaches rubato (which expects finite input).
    crate::util::utils::valid_audio(y)?;
    let input_frames = 1 + y.len() / hop_length;

    // Generate target frequencies
    let freqs = convert::cqt_frequencies(n_bins, fmin, bins_per_octave);

    // Number of octaves to process
    let n_octaves = (n_bins as Float / bins_per_octave as Float).ceil() as usize;

    // Determine Q-factor from filter_scale and spacing
    let alpha = 2.0_f32.powf(1.0 / bins_per_octave as Float) - 1.0;

    // Process signal — start with the full signal and current sample rate
    let mut y_current = y.to_owned();
    let mut sr_current = sr_f;
    let mut hop_current = hop_length;

    // Pre-downsample before the top octave when even the highest requested bin sits
    // below 3/8 of the halved rate (same Schörkhuber & Klapuri condition as between octaves).
    // Eliminates the 36-bin anomaly where low-frequency CQT ran at full sample rate.
    while hop_current.is_multiple_of(2)
        && y_current.len() >= 2 * hop_current
        && freqs[n_bins - 1] <= 0.375 * (sr_current / 2.0)
    {
        y_current = resample_rubato(y_current.view(), 2, 1)?;
        sr_current /= 2.0;
        hop_current /= 2;
    }

    let mut octave_results: Vec<(Array2<ComplexFloat>, usize)> = Vec::new();

    for oct in 0..n_octaves {
        // Which bins belong to this octave? (top octave first)
        let oct_from_top = n_octaves - 1 - oct;
        let bin_start = oct_from_top * bins_per_octave;
        let bin_end = (bin_start + bins_per_octave).min(n_bins);

        if bin_start >= n_bins {
            continue;
        }

        let _n_oct_bins = bin_end - bin_start;
        let oct_freqs = freqs.slice(s![bin_start..bin_end]).to_owned();

        // Build filterbank for this octave
        let oct_result = cqt_response(
            y_current.view(),
            sr_current,
            oct_freqs.view(),
            hop_current,
            filter_scale,
            gamma,
            alpha,
        )?;

        let n_frames = oct_result.ncols();
        octave_results.push((oct_result, n_frames));

        // Halve the rate for the next octave. Its rows must stay below 3/8 of the new rate, where
        // the low-pass is flat (Schörkhuber and Klapuri 2010, footnote 4); else the rate is kept.
        if oct + 1 < n_octaves
            && hop_current.is_multiple_of(2)
            && freqs[bin_start - 1] <= 0.375 * (sr_current / 2.0)
        {
            // Not `resample`: its short 2:1 filter lets about -50 dB of the high sound fold down.
            y_current = resample_rubato(y_current.view(), 2, 1)?;
            sr_current /= 2.0;
            hop_current /= 2;
        }
    }

    // Reverse octave_results (we processed top-to-bottom, output is bottom-to-top)
    octave_results.reverse();

    // Find the minimum frame count across all octaves, capped at the input-rate
    // frame count so pre-downsampling ceil(len/2) cannot add a trailing frame.
    let min_frames = octave_results
        .iter()
        .map(|(_, nf)| *nf)
        .min()
        .unwrap_or(0)
        .min(input_frames);

    if min_frames == 0 {
        return Err(SonaraError::InsufficientData { needed: 1, got: 0 });
    }

    // Stack octaves into output matrix
    let mut output = Array2::<ComplexFloat>::zeros((n_bins, min_frames));
    let mut row = 0;
    for (oct_data, _) in &octave_results {
        let n_rows = oct_data.nrows();
        for i in 0..n_rows {
            if row < n_bins {
                for j in 0..min_frames {
                    output[(row, j)] = oct_data[(i, j.min(oct_data.ncols() - 1))];
                }
                row += 1;
            }
        }
    }

    Ok(output)
}

/// Pseudo Constant-Q Transform.
///
/// Returns the magnitude (real-valued) of `cqt`, at the same cost.
pub fn pseudo_cqt(
    y: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    fmin: Option<Float>,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: Float,
) -> Result<Spectrogram> {
    let cq = cqt(
        y,
        sr,
        hop_length,
        fmin,
        n_bins,
        bins_per_octave,
        filter_scale,
    )?;
    Ok(cq.mapv(|c| c.norm()))
}

/// Hybrid Constant-Q Transform.
///
/// The same as `cqt`.
pub fn hybrid_cqt(
    y: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    fmin: Option<Float>,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: Float,
) -> Result<Array2<ComplexFloat>> {
    cqt(
        y,
        sr,
        hop_length,
        fmin,
        n_bins,
        bins_per_octave,
        filter_scale,
    )
}

/// Most steps of the conjugate gradients in `icqt`. A bound is needed: with values that no signal
/// has, such as random phases, the gradient stalls above the precision of `f32` and never ends.
/// The number is ours, no source gives one: on music a few steps bring nearly all of the signal
/// back, later ones add little.
const ICQT_STEPS: usize = 10;

/// Inverse Constant-Q Transform.
///
/// Returns the signal whose CQT comes closest to `cq` in the sense of least squares, and of several
/// such signals the one with the least energy. Conjugate gradients find it, because rows whose
/// filter is shorter than the hop have no closed inverse (Schörkhuber et al. 2014, section 5).
/// Between the frames of such rows the sound was never measured and does not come back.
///
/// The result has `hop_length * (n_frames - 1)` samples.
pub fn icqt(
    cq: ArrayView2<ComplexFloat>,
    sr: u32,
    hop_length: usize,
    fmin: Option<Float>,
    bins_per_octave: usize,
    filter_scale: Float,
) -> Result<AudioBuffer> {
    let (n_bins, n_frames) = cq.dim();
    if cq.is_empty() {
        return Err(SonaraError::InvalidParameter {
            param: "cq",
            reason: format!("must not be empty, got shape {:?}", cq.dim()),
        });
    }
    if hop_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }
    let fmin = fmin.unwrap_or(32.7032);
    let sr_f = sr as Float;
    check_rows(n_bins, fmin, bins_per_octave)?;

    let freqs = convert::cqt_frequencies(n_bins, fmin, bins_per_octave);
    let alpha = 2.0_f32.powf(1.0 / bins_per_octave as Float) - 1.0;
    let atoms: Vec<Array2<Float>> = filter_lengths(freqs.view(), sr_f, filter_scale, 0.0, alpha)
        .iter()
        .zip(&freqs)
        .map(|(&length, &freq)| cq_filter(freq, length, sr_f))
        .collect();

    // The last frame also saw up to one hop of sound behind it.
    let mut y = Array1::<Float>::zeros(hop_length * n_frames);
    let mut residual = cq.to_owned();
    let mut gradient = correlate_back(residual.view(), &atoms, hop_length);
    let mut direction = gradient.clone();
    let mut power = energy(gradient.iter());
    if !power.is_finite() {
        return Err(SonaraError::InvalidParameter {
            param: "cq",
            reason: "must hold only finite numbers".into(),
        });
    }
    let enough = f64::from(Float::EPSILON) * power;
    for _ in 0..ICQT_STEPS {
        if power <= enough {
            break;
        }
        let change = correlate(direction.view(), &atoms, hop_length);
        let step = (power / energy(change.iter().flat_map(|c| [&c.re, &c.im]))) as Float;
        y.scaled_add(step, &direction);
        residual.zip_mut_with(&change, |r, &c| *r -= c * step);
        gradient = correlate_back(residual.view(), &atoms, hop_length);
        let last = std::mem::replace(&mut power, energy(gradient.iter()));
        let beta = (power / last) as Float;
        direction.zip_mut_with(&gradient, |d, &g| *d = g + *d * beta);
    }

    y.slice_collapse(s![..hop_length * (n_frames - 1)]);
    Ok(y)
}

/// Griffin-Lim for CQT magnitude reconstruction.
pub fn griffinlim_cqt(
    cq_mag: ArrayView2<Float>,
    sr: u32,
    hop_length: usize,
    fmin: Option<Float>,
    bins_per_octave: usize,
    n_iter: usize,
) -> Result<AudioBuffer> {
    // Initialize with random phase
    let mut rng: u64 = 42;
    let mut cq_est =
        Array2::<ComplexFloat>::from_shape_fn((cq_mag.nrows(), cq_mag.ncols()), |(i, j)| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let angle = (rng as Float / u64::MAX as Float) * 2.0 * PI;
            Complex::new(cq_mag[(i, j)] * angle.cos(), cq_mag[(i, j)] * angle.sin())
        });

    for _ in 0..n_iter {
        // ICQT → time domain
        let y = icqt(cq_est.view(), sr, hop_length, fmin, bins_per_octave, 1.0)?;

        // CQT → frequency domain
        let rebuilt = cqt(
            y.view(),
            sr,
            hop_length,
            fmin,
            cq_mag.nrows(),
            bins_per_octave,
            1.0,
        )?;

        // Replace magnitude, keep phase
        let cols = rebuilt.ncols().min(cq_mag.ncols());
        cq_est = Array2::<ComplexFloat>::zeros((cq_mag.nrows(), cols));
        for i in 0..cq_mag.nrows() {
            for j in 0..cols {
                let norm = rebuilt[(i, j)].norm();
                let phase = if norm > 0.0 {
                    rebuilt[(i, j)] / norm
                } else {
                    Complex::new(1.0, 0.0)
                };
                cq_est[(i, j)] = cq_mag[(i, j.min(cq_mag.ncols() - 1))] * phase;
            }
        }
    }

    icqt(cq_est.view(), sr, hop_length, fmin, bins_per_octave, 1.0)
}

// ============================================================
// Internal: filterbank and convolution
// ============================================================

/// Compute CQT response for a single octave.
///
/// Builds a frequency-domain filterbank and applies it to the STFT of the signal.
fn cqt_response(
    y: ArrayView1<Float>,
    sr: Float,
    freqs: ArrayView1<Float>,
    hop_length: usize,
    filter_scale: Float,
    gamma: Float,
    alpha: Float,
) -> Result<Array2<ComplexFloat>> {
    let n_bins = freqs.len();
    let lengths = filter_lengths(freqs, sr, filter_scale, gamma, alpha);

    // FFT size: power of 2, at least max(longest_filter, 2 * hop_length)
    let max_len = lengths.iter().copied().fold(0.0_f32, Float::max).ceil() as usize;
    let n_fft = max_len.max(2 * hop_length).next_power_of_two();

    // Build frequency-domain filterbank
    let basis = build_cq_filterbank(freqs, &lengths, sr, n_fft)?;

    // Compute STFT of the signal
    let window = WindowSpec::Named("ones".into()); // rectangular — CQ filters handle windowing
    let stft_matrix = spectrum::stft(
        y,
        n_fft,
        Some(hop_length),
        Some(n_fft),
        &window,
        true,
        PadMode::Constant,
    )?;

    let n_frames = stft_matrix.ncols();
    let n_fft_bins = n_fft / 2 + 1;
    let stft_raw = stft_matrix.as_slice().expect("stft output is contiguous");
    let basis_raw = basis.as_slice().expect("filterbank is contiguous");
    let inv_n_fft = 1.0 / n_fft as Float;

    // Parseval: output = conj(basis) @ stft_matrix / n_fft (Brown and Puckette 1992, eq. 5).
    // Each CQ filter row is narrow-band in frequency: restrict to its active non-zero bin span
    // (> -120 dB of peak) and compute rows in parallel with contiguous STFT row reads.
    let mut output = Array2::<ComplexFloat>::zeros((n_bins, n_frames));
    let out_raw = output.as_slice_mut().expect("contiguous");

    out_raw
        .par_chunks_mut(n_frames)
        .enumerate()
        .for_each(|(i, out_row)| {
            let b_row = &basis_raw[i * n_fft_bins..(i + 1) * n_fft_bins];
            let max_sq = b_row.iter().map(|c| c.norm_sqr()).fold(0.0_f32, Float::max);
            if max_sq == 0.0 {
                return;
            }
            let thresh = max_sq * 1e-12;
            let lo = b_row
                .iter()
                .position(|c| c.norm_sqr() > thresh)
                .unwrap_or(0);
            let hi = b_row
                .iter()
                .rposition(|c| c.norm_sqr() > thresh)
                .map_or(lo, |p| p + 1);
            for (f, &bf) in b_row[lo..hi].iter().enumerate() {
                let w = bf.conj();
                let stft_row = &stft_raw[(lo + f) * n_frames..(lo + f + 1) * n_frames];
                for (dst, &s) in out_row.iter_mut().zip(stft_row) {
                    *dst += w * s;
                }
            }
            for dst in out_row.iter_mut() {
                *dst *= inv_n_fft;
            }
        });

    Ok(output)
}

/// Refuse rows that have no frequencies: without a first one, or without a step between them.
fn check_rows(n_bins: usize, fmin: Float, bins_per_octave: usize) -> Result<()> {
    let (param, reason) = if n_bins == 0 {
        ("n_bins", "must be > 0".into())
    } else if bins_per_octave == 0 {
        ("bins_per_octave", "must be > 0".into())
    } else if !fmin.is_finite() || fmin <= 0.0 {
        ("fmin", format!("must be a frequency > 0, got {fmin}"))
    } else {
        return Ok(());
    };
    Err(SonaraError::InvalidParameter { param, reason })
}

/// Length of each filter in samples at the rate `sr`, not rounded.
fn filter_lengths(
    freqs: ArrayView1<Float>,
    sr: Float,
    filter_scale: Float,
    gamma: Float,
    alpha: Float,
) -> Vec<Float> {
    let q = filter_scale / alpha;
    freqs
        .iter()
        .map(|&f| {
            if gamma > 0.0 {
                q * sr / (f + gamma / alpha)
            } else {
                q * sr / f
            }
        })
        .collect()
}

/// One filter in time: a Hann window times a complex exponential, divided by the window's length.
/// Row 0 holds the real parts, row 1 the imaginary parts. Without a length it is a single zero.
///
/// Window and phase are taken from the centre, the middle column, so that the filter means the
/// same at every rate. The window is zero half a length away.
fn cq_filter(freq: Float, length: Float, sr: Float) -> Array2<Float> {
    if length.is_nan() || length <= 0.0 {
        return Array2::zeros((2, 1));
    }
    let reach = (length / 2.0).ceil() as usize - 1;
    Array2::from_shape_fn((2, 2 * reach + 1), |(part, j)| {
        let m = j as Float - reach as Float;
        let win = 0.5 + 0.5 * (2.0 * PI * m / length).cos();
        let phase = 2.0 * PI * freq * m / sr;
        win / length * if part == 0 { phase.cos() } else { phase.sin() }
    })
}

/// The CQT by its definition: every frame of `y` times the conjugate of every filter.
fn correlate(y: ArrayView1<Float>, filters: &[Array2<Float>], hop: usize) -> Array2<ComplexFloat> {
    let n_frames = y.len() / hop;
    let mut out = vec![Complex::new(0.0, 0.0); filters.len() * n_frames];
    out.par_chunks_mut(n_frames)
        .zip(filters)
        .for_each(|(row, filter)| {
            let reach = filter.ncols() / 2;
            for (t, value) in row.iter_mut().enumerate() {
                let (from, to) = (
                    (t * hop).saturating_sub(reach),
                    (t * hop + reach + 1).min(y.len()),
                );
                let seen = y.slice(s![from..to]);
                let part = filter.slice(s![.., from + reach - t * hop..to + reach - t * hop]);
                *value = Complex::new(part.row(0).dot(&seen), -part.row(1).dot(&seen));
            }
        });
    Array2::from_shape_vec((filters.len(), n_frames), out).expect("one row per filter")
}

/// The transpose of `correlate`: adds up every filter, weighted with its value, at its frame.
fn correlate_back(
    cq: ArrayView2<ComplexFloat>,
    filters: &[Array2<Float>],
    hop: usize,
) -> Array1<Float> {
    const BLOCK: usize = 1 << 14;
    let mut y = vec![0.0; cq.ncols() * hop];
    // By blocks of time and not by rows: the order of the sums, and so the result, stays the same.
    y.par_chunks_mut(BLOCK).enumerate().for_each(|(b, block)| {
        let mut block = ArrayViewMut1::from(block);
        let (start, end) = (b * BLOCK, b * BLOCK + block.len());
        for (row, filter) in cq.rows().into_iter().zip(filters) {
            let reach = filter.ncols() / 2;
            let first = start.saturating_sub(reach).div_ceil(hop);
            let last = ((end + reach).div_ceil(hop)).min(row.len());
            for t in first..last {
                let (from, to) = (
                    (t * hop).saturating_sub(reach).max(start),
                    (t * hop + reach + 1).min(end),
                );
                let part = filter.slice(s![.., from + reach - t * hop..to + reach - t * hop]);
                let mut seen = block.slice_mut(s![from - start..to - start]);
                seen.scaled_add(row[t].re, &part.row(0));
                seen.scaled_add(-row[t].im, &part.row(1));
            }
        }
    });
    Array1::from_vec(y)
}

fn energy<'a>(values: impl Iterator<Item = &'a Float>) -> f64 {
    values.map(|&v| f64::from(v).powi(2)).sum()
}

/// Build a CQ filterbank in the frequency domain.
///
/// Each row is a windowed complex exponential at the target frequency,
/// centred in the FFT buffer and transformed to the frequency domain.
fn build_cq_filterbank(
    freqs: ArrayView1<Float>,
    lengths: &[Float],
    sr: Float,
    n_fft: usize,
) -> Result<Array2<ComplexFloat>> {
    let n_bins = freqs.len();
    let n_fft_bins = n_fft / 2 + 1;

    let mut basis = Array2::<ComplexFloat>::zeros((n_bins, n_fft_bins));

    for i in 0..n_bins {
        // Center the filter in the FFT buffer
        let filter = cq_filter(freqs[i], lengths[i], sr);
        let start = n_fft / 2 - filter.ncols() / 2;
        let mut re_part = vec![0.0; n_fft];
        let mut im_part = vec![0.0; n_fft];
        for (j, part) in filter.columns().into_iter().enumerate() {
            re_part[start + j] = part[0];
            im_part[start + j] = part[1];
        }

        // FFT of the filter using rfft (fast) on the real and imaginary parts separately
        // Since our filter is complex: F(filter) = F(real) + j*F(imag)
        let re_fft =
            fft::rfft_alloc(&mut re_part).map_err(|_| SonaraError::Fft("filter rfft re".into()))?;
        let im_fft =
            fft::rfft_alloc(&mut im_part).map_err(|_| SonaraError::Fft("filter rfft im".into()))?;

        for k in 0..n_fft_bins {
            // F(complex_filter) = F(re) + j * F(im)
            basis[(i, k)] = Complex::new(re_fft[k].re - im_fft[k].im, re_fft[k].im + im_fft[k].re);
        }
    }

    Ok(basis)
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sine_signal(freq: Float, sr: u32, duration: Float) -> Array1<Float> {
        let n = (sr as Float * duration) as usize;
        // In f64: the phase of a high sine soon outgrows f32, which adds noise to every row.
        let step = 2.0 * std::f64::consts::PI * f64::from(freq) / f64::from(sr);
        Array1::from_shape_fn(n, |i| (step * i as f64).sin() as Float)
    }

    #[test]
    fn test_cqt_shape() {
        let y = sine_signal(440.0, 22050, 1.0);
        let c = cqt(y.view(), 22050, 512, None, 84, 12, 1.0).unwrap();
        assert_eq!(c.nrows(), 84);
        assert!(c.ncols() > 0);
    }

    #[test]
    fn test_cqt_sine_energy() {
        let y = sine_signal(440.0, 22050, 2.0);
        let c = cqt(y.view(), 22050, 512, Some(32.7), 84, 12, 1.0).unwrap();

        // Find the bin with maximum energy
        let mag = c.mapv(|v| v.norm());
        let avg_mag: Array1<Float> = mag.mean_axis(Axis(1)).unwrap();
        let max_bin = avg_mag
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;

        // A4 = 440 Hz, with fmin=32.7 (C1) and 12 bins/octave,
        // bin for 440 Hz ≈ 12 * log2(440/32.7) ≈ 44.8
        let expected_bin = (12.0 * (440.0 / 32.7_f32).log2()).round() as usize;
        assert!(
            (max_bin as i64 - expected_bin as i64).unsigned_abs() <= 3,
            "expected bin ~{expected_bin}, got {max_bin}"
        );
    }

    /// Level of a sine of amplitude 1 on every `step`-th row, read on that row: 1 / 4 by definition.
    fn assert_level_of_sines(sr: u32, hop: usize, n_bins: usize, step: usize) {
        for row in (0..n_bins).step_by(step) {
            let y = sine_signal(32.7032 * 2.0_f32.powf(row as Float / 12.0), sr, 1.0);
            let c = cqt(y.view(), sr, hop, None, n_bins, 12, 1.0).unwrap();
            let level = c[(row, c.ncols() / 2)].norm();
            assert!(
                (level - 0.25).abs() < 0.0025,
                "hop {hop}, row {row}: {level}"
            );
        }
    }

    #[test]
    fn every_octave_has_the_level_of_the_definition() {
        assert_level_of_sines(22050, 512, 84, 6);
    }

    /// Rows close to half the sample rate, and hops that cannot be halved in every octave.
    #[test]
    fn the_level_holds_at_the_edges_of_the_halving() {
        assert_level_of_sines(22050, 512, 100, 33);
        assert_level_of_sines(22050, 511, 84, 41);
        assert_level_of_sines(22050, 500, 84, 41);
    }

    #[test]
    fn high_sound_does_not_fold_into_low_rows() {
        for freq in [5000.0, 7000.0, 10000.0] {
            let y = sine_signal(freq, 22050, 1.0);
            let c = cqt(y.view(), 22050, 512, None, 60, 12, 1.0).unwrap();
            let loudest = c
                .column(c.ncols() / 2)
                .iter()
                .map(|v| v.norm())
                .fold(0.0, Float::max);
            assert!(loudest < 0.25e-4, "{freq} Hz reads {loudest} below 1 kHz");
        }
    }

    #[test]
    fn test_cqt_n_bins() {
        let y = sine_signal(440.0, 22050, 0.5);
        for n_bins in [36, 60, 84] {
            let c = cqt(y.view(), 22050, 512, None, n_bins, 12, 1.0).unwrap();
            assert_eq!(c.nrows(), n_bins);
        }
    }

    #[test]
    fn test_pseudo_cqt_real() {
        let y = sine_signal(440.0, 22050, 0.5);
        let pc = pseudo_cqt(y.view(), 22050, 512, None, 84, 12, 1.0).unwrap();
        assert_eq!(pc.nrows(), 84);
        // Should be all non-negative (magnitudes)
        for &v in pc.iter() {
            assert!(v >= 0.0);
        }
    }

    #[test]
    fn test_hybrid_cqt_shape() {
        let y = sine_signal(440.0, 22050, 0.5);
        let hc = hybrid_cqt(y.view(), 22050, 512, None, 84, 12, 1.0).unwrap();
        assert_eq!(hc.nrows(), 84);
    }

    #[test]
    fn test_vqt_gamma() {
        let y = sine_signal(440.0, 22050, 1.0);
        let c0 = vqt(y.view(), 22050, 512, None, 36, 12, 1.0, 0.0).unwrap();
        let c1 = vqt(y.view(), 22050, 512, None, 36, 12, 1.0, 5.0).unwrap();
        // Different gamma should produce different results
        let diff: Float = (&c0 - &c1).mapv(|c| c.norm()).sum();
        assert!(
            diff > 0.0,
            "different gamma should produce different output"
        );
    }

    #[test]
    fn test_icqt_roundtrip() {
        let y = sine_signal(440.0, 22050, 1.0);
        // Use fewer bins and higher fmin to keep filter lengths manageable
        let c = cqt(y.view(), 22050, 512, Some(220.0), 24, 12, 1.0).unwrap();
        let y_rec = icqt(c.view(), 22050, 512, Some(220.0), 12, 1.0).unwrap();
        let y = y.slice(s![..y_rec.len()]);
        let level = (y_rec.dot(&y_rec) / y.dot(&y)).sqrt();
        let likeness = y_rec.dot(&y) / (y_rec.dot(&y_rec) * y.dot(&y)).sqrt();
        assert!(
            likeness > 0.95 && (level - 1.0).abs() < 0.1,
            "correlation {likeness}, level {level}"
        );
    }

    #[test]
    fn icqt_ends_on_values_no_signal_has() {
        let noise = Array2::from_shape_fn((36, 40), |(i, j)| {
            let angle = (i * 7919 + j * j * 104_729) as Float;
            Complex::new(angle.cos(), angle.sin())
        });
        let y = icqt(noise.view(), 22050, 512, None, 12, 1.0).unwrap();
        assert!(y.len() == 512 * 39 && y.iter().all(|v| v.is_finite()));
    }
}
