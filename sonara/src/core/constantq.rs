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
use crate::core::{convert, fft, intervals::interval_ratios, spectrum};
use crate::error::{Result, SonaraError};
use crate::types::*;
use crate::util::utils::{check_size, MAX_TABLE_VALUES};

// ============================================================
// Public API
// ============================================================

/// Interval tuning system for variable-Q transforms and VQT chromagrams.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VqtIntervals<'a> {
    /// Equal temperament (`2^(k / bins_per_octave)`).
    Equal,
    /// Pythagorean (3-limit circle-of-fifths) intervals.
    Pythagorean,
    /// 3-limit Tenney crystal-growth just intonation intervals.
    Ji3,
    /// 5-limit Tenney crystal-growth just intonation intervals.
    Ji5,
    /// 7-limit Tenney crystal-growth just intonation intervals.
    Ji7,
    /// Explicit strictly ascending octave ratios in `[1.0, 2.0)`.
    Custom(&'a [Float]),
}

/// Default minimum frequency for CQT/VQT (C1 in Hz, matching existing CQT/VQT calls).
pub(crate) const DEFAULT_CQT_FMIN: Float = 32.7032;

/// Constant-Q Transform.
///
/// Computes the CQT of a signal using logarithmically-spaced frequency bins.
/// Delegates to [`vqt`] with `gamma=0` for true constant-Q behavior.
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
/// low-passing the signal and halving its rate between octaves for efficiency, as long as the
/// bands of the remaining rows fit the new rate.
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
    vqt_with_intervals(
        y,
        sr,
        hop_length,
        fmin,
        n_bins,
        bins_per_octave,
        filter_scale,
        gamma,
        0.0,
        VqtIntervals::Equal,
    )
}

/// Variable-Q Transform with explicit tuning offset and interval system.
///
/// - `tuning`: tuning offset in fractions of a bin (default `0.0`), shifting every grid
///   uniformly by `2^(tuning / bins_per_octave)`.
/// - `intervals`: [`VqtIntervals::Equal`] keeps the bit-identical equal-temperament path;
///   non-equal grids use periodic-over-octave relative bandwidths
///   `alpha_k = 2^(1 / b_k) - 1` where `1 / b_k = (log2(f_{k+1}) - log2(f_{k-1})) / 2`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sr == 0`, `n_bins == 0`,
/// `bins_per_octave == 0`, `hop_length == 0`, `fmin <= 0` or non-finite,
/// `filter_scale <= 0` or non-finite, `gamma < 0` or non-finite, `tuning` is non-finite,
/// custom interval ratios are empty / wrong length / non-finite / outside `[1, 2)` /
/// not strictly ascending, or if any frequency band exceeds Nyquist
/// (`f_k * (1 + 0.75 * alpha_k / filter_scale) + 0.5 * gamma > sr / 2`), or if the grid, the hop
/// or a filter would be absurdly long.
#[allow(clippy::too_many_arguments)]
pub fn vqt_with_intervals(
    y: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    fmin: Option<Float>,
    n_bins: usize,
    bins_per_octave: usize,
    filter_scale: Float,
    gamma: Float,
    tuning: Float,
    intervals: VqtIntervals<'_>,
) -> Result<Array2<ComplexFloat>> {
    if sr == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "sr",
            reason: "must be > 0".into(),
        });
    }
    let sr_f = sr as Float;
    let fmin = fmin.unwrap_or(DEFAULT_CQT_FMIN);

    check_rows(n_bins, fmin, bins_per_octave)?;
    if hop_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }
    if !filter_scale.is_finite() || filter_scale <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "filter_scale",
            reason: format!("must be finite and > 0, got {filter_scale}"),
        });
    }
    if !gamma.is_finite() || gamma < 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "gamma",
            reason: format!("must be finite and >= 0, got {gamma}"),
        });
    }
    if !tuning.is_finite() {
        return Err(SonaraError::InvalidParameter {
            param: "tuning",
            reason: format!("must be finite, got {tuning}"),
        });
    }

    // An octave of filters is a table of rows times the longest filter or hop.
    let octave_rows = if bins_per_octave < n_bins {
        ("bins_per_octave", bins_per_octave)
    } else {
        ("n_bins", n_bins)
    };
    check_size(&[("n_bins", n_bins)])?;
    check_size(&[("hop_length", hop_length), octave_rows])?;

    // Generate target frequencies and per-bin relative bandwidths, and check Nyquist.
    let (freqs, alphas) = build_vqt_grid(n_bins, fmin, bins_per_octave, tuning, intervals)?;
    check_nyquist(&freqs, &alphas, sr, filter_scale, gamma)?;

    // Validate signal before any pre-downsampling so non-finite or empty audio
    // never reaches rubato (which expects finite input).
    crate::util::utils::valid_audio(y)?;
    let input_frames = 1 + y.len() / hop_length;

    // Number of octaves to process
    let n_octaves = (n_bins as Float / bins_per_octave as Float).ceil() as usize;

    let longest_by = longest_by(fmin, filter_scale, tuning, bins_per_octave);
    let check_filters = |freqs: ArrayView1<Float>, alphas: &[Float], sr, len: usize, hop: usize| {
        let longest = filter_lengths(freqs, sr, filter_scale, gamma, alphas)
            .into_iter()
            .fold(0.0, Float::max) as usize;
        check_size(&[(longest_by, longest), octave_rows])?;
        check_spectra(longest_by, longest, len, hop, sr)
    };
    // At the lowest rate the hop allows, so that a hopeless call ends before the first octave.
    let halvings = hop_length.trailing_zeros();
    check_filters(
        freqs.view(),
        &alphas,
        sr_f / (1_u64 << halvings) as Float,
        y.len() >> halvings,
        hop_length >> halvings,
    )?;

    // Process signal — start with the full signal and current sample rate
    let mut y_current = y.to_owned();
    let mut sr_current = sr_f;
    let mut hop_current = hop_length;

    // Pre-downsample before the top octave when all requested bins fit the halved rate
    // (same condition as between octaves).
    // Eliminates the 36-bin anomaly where low-frequency CQT ran at full sample rate.
    while hop_current.is_multiple_of(2)
        && y_current.len() >= 2 * hop_current
        && rows_fit_rate(freqs.view(), &alphas, sr_current / 2.0, filter_scale, gamma)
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

        let oct_freqs = freqs.slice(s![bin_start..bin_end]).to_owned();
        let oct_alphas = &alphas[bin_start..bin_end];

        check_filters(
            oct_freqs.view(),
            oct_alphas,
            sr_current,
            y_current.len(),
            hop_current,
        )?;

        // Build filterbank for this octave
        let oct_result = cqt_response(
            y_current.view(),
            sr_current,
            oct_freqs.view(),
            hop_current,
            filter_scale,
            gamma,
            oct_alphas,
        )?;

        let n_frames = oct_result.ncols();
        octave_results.push((oct_result, n_frames));

        // Halve the rate for the next octave if all rows still to come fit it; else it is kept.
        if oct + 1 < n_octaves
            && hop_current.is_multiple_of(2)
            && rows_fit_rate(
                freqs.slice(s![..bin_start]),
                &alphas[..bin_start],
                sr_current / 2.0,
                filter_scale,
                gamma,
            )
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
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `cq` is empty or holds non-finite numbers,
/// `hop_length == 0`, `bins_per_octave == 0`, `fmin <= 0` or non-finite, or if the hop or the
/// filters would be absurdly long.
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
    // With a hop of up to a second only a long recording makes a long signal, and that is fine.
    if hop_length > sr as usize {
        check_size(&[("hop_length", hop_length), ("cq", n_frames)])?;
    }

    let freqs = convert::cqt_frequencies(n_bins, fmin, bins_per_octave);
    let alpha = 2.0_f32.powf(1.0 / bins_per_octave as Float) - 1.0;
    let alphas = vec![alpha; n_bins];
    let lengths = filter_lengths(freqs.view(), sr_f, filter_scale, 0.0, &alphas);
    let longest_by = longest_by(fmin, filter_scale, 0.0, bins_per_octave);
    check_size(&[(longest_by, lengths.iter().sum::<Float>() as usize)])?;
    let atoms: Vec<Array2<Float>> = lengths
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
        let change = correlate(direction.view(), &atoms, hop_length, n_frames);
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
/// Builds a frequency-domain filterbank and applies it to the STFT of the signal, except for rows
/// whose band reaches below 0 Hz.
fn cqt_response(
    y: ArrayView1<Float>,
    sr: Float,
    freqs: ArrayView1<Float>,
    hop_length: usize,
    filter_scale: Float,
    gamma: Float,
    alphas: &[Float],
) -> Result<Array2<ComplexFloat>> {
    let n_bins = freqs.len();
    let n_frames = 1 + y.len() / hop_length;
    let mut output = Array2::<ComplexFloat>::zeros((n_bins, n_frames));
    let mut lengths = filter_lengths(freqs, sr, filter_scale, gamma, alphas);

    // The spectrum below ends at 0 Hz. A row whose band reaches further down is summed in time; its
    // filter is short. Without a length it then has no part in the spectrum.
    for i in 0..n_bins {
        if freqs[i] < half_lobe(freqs[i], alphas[i], filter_scale, gamma) {
            let filter = cq_filter(freqs[i], std::mem::take(&mut lengths[i]), sr);
            output
                .slice_mut(s![i..=i, ..])
                .assign(&correlate(y, &[filter], hop_length, n_frames));
        }
    }
    if lengths.iter().all(|&length| length == 0.0) {
        return Ok(output);
    }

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

    let n_fft_bins = n_fft / 2 + 1;
    let stft_raw = stft_matrix.as_slice().expect("stft output is contiguous");
    let basis_raw = basis.as_slice().expect("filterbank is contiguous");
    let inv_n_fft = 1.0 / n_fft as Float;

    // Parseval: output = conj(basis) @ stft_matrix / n_fft (Brown and Puckette 1992, eq. 5).
    // Each CQ filter row is narrow-band in frequency: restrict to its active non-zero bin span
    // (> -120 dB of peak) and compute rows in parallel with contiguous STFT row reads.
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

/// Refuse filters longer than the signal or than ten seconds whose spectra, one of the filter's
/// length per frame, would exceed `4 * MAX_TABLE_VALUES`. No musical row needs ten seconds, C1 with
/// 120 rows per octave has 5.3 s, so the length of the audio never limits normal arguments. A real
/// clip of 1 s at hop 1 with 36 rows per octave needs 0.77e9 values and about 11 GB, which is left
/// to the user; cents passed as `tuning` on a track need more.
fn check_spectra(
    longest_by: &'static str,
    longest: usize,
    len: usize,
    hop: usize,
    sr: Float,
) -> Result<()> {
    let frames = len / hop;
    if longest > len.min((10.0 * sr) as usize)
        && longest.saturating_mul(frames) > 4 * MAX_TABLE_VALUES
    {
        return Err(SonaraError::InvalidParameter {
            param: longest_by,
            reason: format!("asks for {frames} spectra of {longest} values, too many"),
        });
    }
    Ok(())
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

/// Build center frequencies and per-bin relative bandwidths `alpha_k` for a VQT grid.
fn build_vqt_grid(
    n_bins: usize,
    fmin: Float,
    bins_per_octave: usize,
    tuning: Float,
    intervals: VqtIntervals<'_>,
) -> Result<(Array1<Float>, Vec<Float>)> {
    if let VqtIntervals::Equal = intervals {
        let alpha = 2.0_f32.powf(1.0 / bins_per_octave as Float) - 1.0;
        let freqs = if tuning == 0.0 {
            // Preserve bit-identical frequencies on the default equal-temperament path.
            convert::cqt_frequencies(n_bins, fmin, bins_per_octave)
        } else {
            let b = bins_per_octave as f64;
            let f0 = f64::from(fmin);
            let t = f64::from(tuning);
            Array1::from_shape_fn(n_bins, |k| (f0 * ((k as f64 + t) / b).exp2()) as Float)
        };
        return Ok((freqs, vec![alpha; n_bins]));
    }

    let ratios = interval_ratios(intervals, bins_per_octave, |r| f64::from(r as Float))?;

    // Periodic-over-octave relative bandwidth:
    // 1/b_j = (log2(r_{j+1}) - log2(r_{j-1})) / 2, with r_{-1} = r_{B-1}/2 and r_B = 2*r_0.
    let b = ratios.len();
    let log_r: Vec<f64> = ratios.iter().map(|r| r.log2()).collect();
    let mut alpha_oct = Vec::with_capacity(b);
    for j in 0..b {
        let log_prev = if j == 0 {
            log_r[b - 1] - 1.0
        } else {
            log_r[j - 1]
        };
        let log_next = if j + 1 == b {
            log_r[0] + 1.0
        } else {
            log_r[j + 1]
        };
        let inv_b = 0.5 * (log_next - log_prev);
        alpha_oct.push((inv_b.exp2() - 1.0) as Float);
    }

    let base = f64::from(fmin) * (f64::from(tuning) / b as f64).exp2();
    let freqs = Array1::from_shape_fn(n_bins, |k| {
        let oct = (k / b) as i32;
        let deg = k % b;
        (base * 2.0_f64.powi(oct) * ratios[deg]) as Float
    });
    let alphas: Vec<Float> = (0..n_bins).map(|k| alpha_oct[k % b]).collect();

    Ok((freqs, alphas))
}

/// Refuse grids whose highest passband exceeds Nyquist:
/// `f_k * (1 + 0.75 * alpha_k / filter_scale) + 0.5 * gamma <= sr / 2`
/// (`0.75` = half the Hann equivalent noise bandwidth `1.5`).
fn check_nyquist(
    freqs: &Array1<Float>,
    alphas: &[Float],
    sr: u32,
    filter_scale: Float,
    gamma: Float,
) -> Result<()> {
    let nyquist = f64::from(sr) * 0.5;
    let fs = f64::from(filter_scale);
    let g = f64::from(gamma);
    for (&freq, &alpha) in freqs.iter().zip(alphas) {
        let upper = f64::from(freq) * (1.0 + 0.75 * f64::from(alpha) / fs) + 0.5 * g;
        if !upper.is_finite() || upper > nyquist {
            return Err(SonaraError::InvalidParameter {
                param: "n_bins",
                reason: format!(
                    "frequency band upper edge ({upper:.2} Hz) exceeds Nyquist ({nyquist:.2} Hz) for sr={sr}"
                ),
            });
        }
    }
    Ok(())
}

/// Whether every row can be computed at the rate `sr`. Its frequency must stay below 3/8 of the
/// rate, where the low-pass is flat (Schörkhuber and Klapuri 2010, footnote 4), and its band below
/// half of it. All rows are asked: on an unequal grid a lower one can reach higher than the top one.
fn rows_fit_rate(
    freqs: ArrayView1<Float>,
    alphas: &[Float],
    sr: Float,
    filter_scale: Float,
    gamma: Float,
) -> bool {
    freqs.iter().zip(alphas).all(|(&f, &alpha)| {
        f <= 0.375 * sr && f + half_lobe(f, alpha, filter_scale, gamma) <= sr / 2.0
    })
}

/// How far the band of a row reaches to each side, in Hz: half the main lobe of a Hann window of
/// length `N = filter_scale * sr / (alpha * freq + gamma)`, `2 * sr / N`, the same at every rate.
fn half_lobe(freq: Float, alpha: Float, filter_scale: Float, gamma: Float) -> Float {
    2.0 * (alpha * freq + gamma) / filter_scale
}

/// The argument that lengthens the filters most against its usual value, for the error when they are
/// too long.
fn longest_by(
    fmin: Float,
    filter_scale: Float,
    tuning: Float,
    bins_per_octave: usize,
) -> &'static str {
    [
        ("fmin", f64::from(DEFAULT_CQT_FMIN / fmin)),
        ("filter_scale", f64::from(filter_scale)),
        ("tuning", (-f64::from(tuning) / bins_per_octave as f64).exp2()),
        ("bins_per_octave", bins_per_octave as f64 / 12.0),
    ]
    .into_iter()
    .max_by(|a, b| a.1.total_cmp(&b.1))
    .expect("not empty")
    .0
}

/// Length of each filter in samples at the rate `sr`, not rounded.
fn filter_lengths(
    freqs: ArrayView1<Float>,
    sr: Float,
    filter_scale: Float,
    gamma: Float,
    alphas: &[Float],
) -> Vec<Float> {
    freqs
        .iter()
        .zip(alphas)
        .map(|(&f, &alpha)| {
            let q = filter_scale / alpha;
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
fn correlate(
    y: ArrayView1<Float>,
    filters: &[Array2<Float>],
    hop: usize,
    n_frames: usize,
) -> Array2<ComplexFloat> {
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

    /// Magnitude of `row` for a sine of `tone` Hz, against the definition summed at the input rate.
    fn assert_definition(
        fmin: Float,
        ratios: &[Float],
        n_bins: usize,
        gamma: Float,
        row: usize,
        alpha: f64,
        tone: Float,
    ) {
        let (sr, hop, b) = (22050, 512, ratios.len());
        let y = sine_signal(tone, sr, 2.0);
        let intervals = VqtIntervals::Custom(ratios);
        let c = vqt_with_intervals(
            y.view(),
            sr,
            hop,
            Some(fmin),
            n_bins,
            b,
            1.0,
            gamma,
            0.0,
            intervals,
        )
        .unwrap();
        let frame = c.ncols() / 2;
        let level = f64::from(c[(row, frame)].norm());

        let octave = 2.0_f64.powi((row / b) as i32);
        let freq = f64::from(fmin) * octave * f64::from(ratios[row % b]);
        let length = f64::from(sr) / (alpha * freq + f64::from(gamma));
        let mut direct = Complex::new(0.0, 0.0);
        for (i, &v) in y.iter().enumerate() {
            let m = i as f64 - (frame * hop) as f64;
            if m.abs() < length / 2.0 {
                let turn = 2.0 * std::f64::consts::PI * m;
                let win = 0.5 + 0.5 * (turn / length).cos();
                let phase = -turn * freq / f64::from(sr);
                direct += Complex::from_polar(f64::from(v) * win / length, phase);
            }
        }
        let direct = direct.norm();
        assert!(
            (level / direct - 1.0).abs() < 0.02,
            "gamma {gamma}, {n_bins} rows, {tone} Hz on row {row}: {level}, by definition {direct}"
        );
    }

    /// 24 rows are halved before the top octave, 84 rows between the octaves.
    #[test]
    fn halving_keeps_the_level_with_a_large_gamma() {
        let ratios: Vec<Float> = (0..12).map(|k| 2.0_f32.powf(k as Float / 12.0)).collect();
        let alpha = (1.0_f64 / 12.0).exp2() - 1.0;
        for gamma in [100.0, 200.0, 400.0] {
            for n_bins in [24, 84] {
                for (row, tone) in [(0, 32.7032), (12, 65.4064)] {
                    assert_definition(32.7032, &ratios, n_bins, gamma, row, alpha, tone);
                }
            }
        }
    }

    #[test]
    fn halving_leaves_room_for_wide_rows() {
        // One note per octave.
        assert_definition(60.0, &[1.0], 1, 0.0, 0, 1.0, 1.8 * 60.0);
        // The middle row reaches higher than the top one: its neighbours are far apart.
        let alpha = (0.5 * 1.9_f64.log2()).exp2() - 1.0;
        assert_definition(65.0, &[1.0, 1.8, 1.9], 3, 0.0, 1, alpha, 180.0);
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

    #[test]
    fn test_cqt_vqt_nyquist_guard() {
        let y = sine_signal(440.0, 8000, 0.5);
        // 84 bins from C1 at 12 bpo has top bin ~3951 Hz, upper edge ~4127 Hz > 4000 Hz.
        assert!(cqt(y.view(), 8000, 512, None, 84, 12, 1.0).is_err());
        assert!(vqt(y.view(), 8000, 512, None, 84, 12, 1.0, 0.0).is_err());
        // 72 bins from C1 at 8000 Hz has top bin ~1976 Hz, upper edge ~2064 Hz <= 4000 Hz.
        assert!(cqt(y.view(), 8000, 512, None, 72, 12, 1.0).is_ok());
    }

    #[test]
    fn long_filters_are_refused_only_when_absurd() {
        // Short clips at hop 1 with 36 rows per octave from C1; the first transform takes 11 GB.
        let alphas = [2.0_f32.powf(1.0 / 36.0) - 1.0];
        let c1 = Array1::from_elem(1, DEFAULT_CQT_FMIN);
        for (sr, len) in [(22050.0, 22050), (48000.0, 12000)] {
            let longest = filter_lengths(c1.view(), sr, 1.0, 0.0, &alphas)[0] as usize;
            assert!(longest > len);
            assert!(check_spectra("fmin", longest, len, 1, sr).is_ok(), "{len} samples at {sr} Hz");
        }

        // Cents passed as `tuning`, on a second and on whole tracks. At hop 441 the filters are
        // shorter than the track.
        for (seconds, hop, tuning) in [
            (1, 512, -300.0),
            (1, 512, -1000.0),
            (300, 512, -150.0),
            (300, 512, -300.0),
            (300, 512, -1000.0),
            (600, 512, -150.0),
            (600, 512, -300.0),
            (600, 512, -1000.0),
            (300, 441, -60.0),
            (300, 441, -100.0),
        ] {
            let y = Array1::<Float>::zeros(22050 * seconds);
            let result =
                vqt_with_intervals(y.view(), 22050, hop, None, 12, 12, 1.0, 0.0, tuning, VqtIntervals::Equal);
            assert!(
                matches!(result, Err(SonaraError::InvalidParameter { param: "tuning", .. })),
                "tuning {tuning} on {seconds} s at hop {hop}"
            );
        }
    }

    #[test]
    fn test_vqt_tuning_and_intervals() {
        // Equal temperament with tuning=0 matches vqt bit-for-bit.
        let y = sine_signal(440.0, 22050, 1.0);
        let a = vqt(y.view(), 22050, 512, None, 60, 12, 1.0, 0.0).unwrap();
        let b = vqt_with_intervals(
            y.view(),
            22050,
            512,
            None,
            60,
            12,
            1.0,
            0.0,
            0.0,
            VqtIntervals::Equal,
        )
        .unwrap();
        assert_eq!(a, b);

        // Tuning by +0.5 bin at B=12 shifts 440 Hz peak to align with 440 * 2^(0.5/12) Hz.
        let f_detuned = 440.0 * 2.0_f32.powf(0.5 / 12.0);
        let y_detuned = sine_signal(f_detuned, 22050, 1.0);
        let c_tuned = vqt_with_intervals(
            y_detuned.view(),
            22050,
            512,
            None,
            60,
            12,
            1.0,
            0.0,
            0.5,
            VqtIntervals::Equal,
        )
        .unwrap();
        let level_a4 = c_tuned[(45, c_tuned.ncols() / 2)].norm();
        assert!(
            (level_a4 - 0.25).abs() < 0.0025,
            "tuned A4+50c level: {level_a4}"
        );

        // 5-limit just intonation: sine at 1.5 * fmin (just fifth) peaks on row 7 at 0.25 ± 1%.
        let fmin = 55.0_f32;
        let y_fifth = sine_signal(1.5 * fmin, 22050, 1.5);
        let v_ji5 = vqt_with_intervals(
            y_fifth.view(),
            22050,
            512,
            Some(fmin),
            24,
            12,
            1.0,
            0.0,
            0.0,
            VqtIntervals::Ji5,
        )
        .unwrap();
        let mid = v_ji5.ncols() / 2;
        let col_mag: Vec<Float> = v_ji5.column(mid).iter().map(|c| c.norm()).collect();
        let peak_row = col_mag
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        assert_eq!(peak_row, 7);
        assert!(
            (col_mag[7] - 0.25).abs() < 0.0025,
            "ji5 just-fifth peak: {}",
            col_mag[7]
        );

        // Custom 12-TET ratios agree with Equal within 1e-4 relative.
        let equal_ratios: Vec<Float> = (0..12)
            .map(|k| (k as f64 / 12.0).exp2() as Float)
            .collect();
        let v_custom = vqt_with_intervals(
            y.view(),
            22050,
            512,
            None,
            60,
            12,
            1.0,
            0.0,
            0.0,
            VqtIntervals::Custom(&equal_ratios),
        )
        .unwrap();
        let max_diff = a
            .iter()
            .zip(v_custom.iter())
            .map(|(x, y)| (x - y).norm())
            .fold(0.0_f32, Float::max);
        let max_val = a.iter().map(|x| x.norm()).fold(0.0_f32, Float::max);
        assert!(
            max_diff / max_val < 1e-4,
            "custom equal ratios rel diff: {}",
            max_diff / max_val
        );
    }

    #[test]
    fn test_vqt_invalid_params() {
        let y = sine_signal(440.0, 22050, 0.5);
        assert!(vqt(y.view(), 0, 512, None, 24, 12, 1.0, 0.0).is_err());
        assert!(vqt(y.view(), 22050, 512, None, 24, 12, 0.0, 0.0).is_err());
        assert!(vqt(y.view(), 22050, 512, None, 24, 12, -1.0, 0.0).is_err());
        assert!(vqt(y.view(), 22050, 512, None, 24, 12, Float::NAN, 0.0).is_err());
        assert!(vqt(y.view(), 22050, 512, None, 24, 12, 1.0, -1.0).is_err());
        assert!(vqt(y.view(), 22050, 512, None, 24, 12, 1.0, Float::NAN).is_err());
        assert!(vqt_with_intervals(
            y.view(),
            22050,
            512,
            None,
            24,
            12,
            1.0,
            0.0,
            Float::NAN,
            VqtIntervals::Equal,
        )
        .is_err());
        // Sizes no memory holds, each named by its argument. The last filter is summed in time.
        for (name, hop, fmin, n_bins, bpo, scale, tuning) in [
            ("n_bins", 512, 32.7, 1 << 40, 12, 1.0, 0.0),
            ("hop_length", 1 << 62, 32.7, 84, 12, 1.0, 0.0),
            ("filter_scale", 512, 32.7, 84, 12, 1e9, 0.0),
            ("tuning", 512, 32.7, 84, 12, 1.0, -300.0),
            ("tuning", 512, 32.7, 84, 12, 1.0, -1000.0),
            ("fmin", 512, 1e-30, 84, 12, 1.0, 0.0),
            ("fmin", 512, 1e-30, 7, 1, 1.0, 0.0),
        ] {
            let intervals = VqtIntervals::Equal;
            let error = vqt_with_intervals(
                y.view(),
                22050,
                hop,
                Some(fmin),
                n_bins,
                bpo,
                scale,
                0.0,
                tuning,
                intervals,
            )
            .unwrap_err();
            assert!(
                matches!(error, SonaraError::InvalidParameter { param, .. } if param == name),
                "{name}: {error}"
            );
        }
        // Empty, out-of-range, non-finite, and non-ascending custom ratios
        assert!(vqt_with_intervals(
            y.view(),
            22050,
            512,
            None,
            12,
            12,
            1.0,
            0.0,
            0.0,
            VqtIntervals::Custom(&[]),
        )
        .is_err());
        assert!(vqt_with_intervals(
            y.view(),
            22050,
            512,
            None,
            6,
            3,
            1.0,
            0.0,
            0.0,
            VqtIntervals::Custom(&[1.0, 1.5, 2.0]),
        )
        .is_err());
        assert!(vqt_with_intervals(
            y.view(),
            22050,
            512,
            None,
            6,
            3,
            1.0,
            0.0,
            0.0,
            VqtIntervals::Custom(&[0.9, 1.2, 1.5]),
        )
        .is_err());
        assert!(vqt_with_intervals(
            y.view(),
            22050,
            512,
            None,
            6,
            3,
            1.0,
            0.0,
            0.0,
            VqtIntervals::Custom(&[1.0, 1.5, 1.5]),
        )
        .is_err());
        assert!(vqt_with_intervals(
            y.view(),
            22050,
            512,
            None,
            6,
            3,
            1.0,
            0.0,
            0.0,
            VqtIntervals::Custom(&[1.0, Float::NAN, 1.5]),
        )
        .is_err());
    }
}
