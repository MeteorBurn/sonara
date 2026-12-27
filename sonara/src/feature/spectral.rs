//! Spectral feature extraction.
//!
//! Mel spectrogram, MFCC, chroma, tonnetz, spectral centroid/bandwidth/
//! contrast/rolloff/flatness, RMS, and zero-crossing rate.
//!
//! Optimization: fused STFT→magnitude→power→mel projection avoids
//! intermediate allocations. Spectral moments (centroid, bandwidth)
//! computed in a single pass over frequency bins per frame.
//!
//! These are the standalone functions (the Python bindings call some of them).
//! `sonara::analyze` does not call them: its fused pass computes the same quantities in
//! `feature/frame_basics.rs`, `feature/contrast.rs`, `feature/mfcc.rs` and
//! `feature/chroma.rs`. A change here does not change `TrackAnalysis`.

use std::f32::consts::PI;

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

use crate::core::{convert, spectrum};
use crate::error::{Result, SonaraError};
use crate::filters;
use crate::types::*;
use crate::util::utils;

// ============================================================
// Mel Spectrogram + MFCC
// ============================================================

/// Compute a mel-scaled spectrogram.
///
/// If `y` is provided, uses a fused pipeline: STFT → |.|² → sparse mel projection,
/// eliminating the full power spectrogram intermediate and exploiting the ~97% sparsity
/// of triangular mel filterbanks.
///
/// If `s_power` is provided, applies mel filterbank via BLAS dot product.
///
/// Returns shape `(n_mels, n_frames)`.
pub fn melspectrogram(
    y: Option<ArrayView1<Float>>,
    s_power: Option<ArrayView2<Float>>,
    sr: Float,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    fmin: Float,
    fmax: Float,
    power: Float,
) -> Result<Spectrogram> {
    let mel_fb = filters::mel(sr, n_fft, n_mels, fmin, fmax, false, "slaney");

    match (y, s_power) {
        (_, Some(s)) => {
            // Pre-computed spectrogram: use BLAS dot product
            let mel_spec = mel_fb.dot(&s);
            Ok(mel_spec)
        }
        (Some(y), None) => {
            // Fused pipeline: STFT → power → sparse mel projection
            // No intermediate power spectrogram matrix allocated.
            melspectrogram_fused(y, &mel_fb, n_fft, hop_length, n_mels, power)
        }
        (None, None) => Err(SonaraError::InvalidParameter {
            param: "y/S",
            reason: "either y or S must be provided".into(),
        }),
    }
}

/// Fused melspectrogram: STFT → |FFT|^power → sparse mel projection per frame.
///
/// Key optimizations over the naive approach:
/// 1. No intermediate `(n_bins × n_frames)` power spectrogram allocation
/// 2. Sparse mel: each triangular filter spans ~30 bins, not 1025 → 97% fewer multiplies
/// 3. For power=2: uses norm_sqr() (no sqrt/pow)
fn melspectrogram_fused(
    y: ArrayView1<Float>,
    mel_fb: &crate::types::FilterBank,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    power: Float,
) -> Result<Spectrogram> {
    let win_length = n_fft;
    let n_bins = 1 + n_fft / 2;

    let fft_window =
        crate::dsp::windows::get_window(&WindowSpec::Named("hann".into()), win_length, true)?;
    let fft_window = utils::pad_center(fft_window.view(), n_fft)?;

    // Center-pad signal
    let pad = n_fft / 2;
    let mut y_padded = Array1::<Float>::zeros(y.len() + 2 * pad);
    y_padded.slice_mut(s![pad..pad + y.len()]).assign(&y);

    let n = y_padded.len();
    if n < n_fft {
        return Err(SonaraError::InsufficientData {
            needed: n_fft,
            got: n,
        });
    }

    let n_frames = 1 + (n - n_fft) / hop_length;
    let y_raw = y_padded.as_slice().unwrap();
    let win_raw = fft_window.as_slice().unwrap();

    // Pre-compute sparse mel filterbank: for each mel band, store (start_bin, weights[])
    // Triangular filters are ~97% zero — this cuts mel projection from 131K to ~4K muls/frame
    let sparse_mel = filters::sparse_rows(mel_fb.view());

    // Power function dispatch
    let use_norm_sqr = (power - 2.0).abs() < 1e-12;
    let use_norm = (power - 1.0).abs() < 1e-12;

    let mut mel_spec = Spectrogram::zeros((n_mels, n_frames));
    if n_mels == 0 || n_frames == 0 {
        return Ok(mel_spec);
    }

    let plan = crate::core::fft::plan_forward(n_fft);
    let scratch_len = plan.get_scratch_len();
    let mut frame_major = vec![0.0_f32; n_frames * n_mels];

    let process_frame = |col: usize,
                         mel_out: &mut [Float],
                         fft_in: &mut [Float],
                         fft_out: &mut [num_complex::Complex<Float>],
                         fft_scratch: &mut [num_complex::Complex<Float>],
                         power_col: &mut [Float]|
     -> Result<()> {
        let start = col * hop_length;
        for (dst, (&sample, &w)) in fft_in
            .iter_mut()
            .zip(y_raw[start..start + n_fft].iter().zip(win_raw.iter()))
        {
            *dst = sample * w;
        }
        plan.process_with_scratch(fft_in, fft_out, fft_scratch)
            .map_err(|e| SonaraError::InvalidParameter {
                param: "fft",
                reason: e.to_string(),
            })?;

        if use_norm_sqr {
            for (p, c) in power_col.iter_mut().zip(fft_out.iter()) {
                *p = c.norm_sqr();
            }
        } else if use_norm {
            for (p, c) in power_col.iter_mut().zip(fft_out.iter()) {
                *p = c.norm();
            }
        } else {
            for (p, c) in power_col.iter_mut().zip(fft_out.iter()) {
                *p = c.norm().powf(power);
            }
        }

        for (out_m, (start_bin, weights)) in mel_out.iter_mut().zip(sparse_mel.iter()) {
            let mut sum = 0.0;
            for (w, &p) in weights.iter().zip(&power_col[*start_bin..]) {
                sum += *w * p;
            }
            *out_m = sum;
        }
        Ok(())
    };

    if n_frames >= 32 {
        frame_major
            .par_chunks_mut(n_mels)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        vec![0.0_f32; n_fft],
                        vec![num_complex::Complex::new(0.0, 0.0); n_bins],
                        vec![num_complex::Complex::new(0.0, 0.0); scratch_len],
                        vec![0.0_f32; n_bins],
                    )
                },
                |(fft_in, fft_out, fft_scratch, power_col), (col, mel_out)| {
                    process_frame(col, mel_out, fft_in, fft_out, fft_scratch, power_col)
                },
            )?;
    } else {
        let mut fft_in = vec![0.0_f32; n_fft];
        let mut fft_out = vec![num_complex::Complex::new(0.0, 0.0); n_bins];
        let mut fft_scratch = vec![num_complex::Complex::new(0.0, 0.0); scratch_len];
        let mut power_col = vec![0.0_f32; n_bins];
        for (col, mel_out) in frame_major.chunks_mut(n_mels).enumerate() {
            process_frame(
                col,
                mel_out,
                &mut fft_in,
                &mut fft_out,
                &mut fft_scratch,
                &mut power_col,
            )?;
        }
    }

    // Cache-tiled transpose from (n_frames, n_mels) to (n_mels, n_frames).
    const TILE: usize = 32;
    let dst = mel_spec
        .as_slice_mut()
        .expect("freshly allocated mel_spec is contiguous");
    for m0 in (0..n_mels).step_by(TILE) {
        let m1 = (m0 + TILE).min(n_mels);
        for t0 in (0..n_frames).step_by(TILE) {
            let t1 = (t0 + TILE).min(n_frames);
            for m in m0..m1 {
                let dst_row = &mut dst[m * n_frames + t0..m * n_frames + t1];
                for (j, slot) in dst_row.iter_mut().enumerate() {
                    *slot = frame_major[(t0 + j) * n_mels + m];
                }
            }
        }
    }

    Ok(mel_spec)
}

/// Mel-frequency cepstral coefficients (MFCCs).
///
/// Computes DCT of log-mel spectrogram.
///
/// Returns shape `(n_mfcc, n_frames)`.
pub fn mfcc(
    y: Option<ArrayView1<Float>>,
    s_mel: Option<ArrayView2<Float>>,
    sr: Float,
    n_mfcc: usize,
    n_fft: usize,
    hop_length: usize,
    n_mels: usize,
    fmin: Float,
    fmax: Float,
) -> Result<Spectrogram> {
    // Get or compute mel spectrogram
    let mel_spec = match s_mel {
        Some(s) => s.to_owned(),
        None => melspectrogram(y, None, sr, n_fft, hop_length, n_mels, fmin, fmax, 2.0)?,
    };

    // Log-mel (power_to_db)
    let log_mel = spectrum::power_to_db(mel_spec.view(), 1.0, 1e-10, Some(80.0));

    // Pre-compute DCT-II matrix (orthonormal): shape (n_mfcc, n_mel)
    // DCT-II: D[k,n] = cos(pi * k * (2n+1) / (2N)) * norm_factor
    let n_mel = log_mel.nrows();
    let dct_matrix = Array2::from_shape_fn((n_mfcc.min(n_mel), n_mel), |(k, n)| {
        let cos_val = (PI * k as Float * (2.0 * n as Float + 1.0) / (2.0 * n_mel as Float)).cos();
        if k == 0 {
            cos_val * (1.0 / n_mel as Float).sqrt()
        } else {
            cos_val * (2.0 / n_mel as Float).sqrt()
        }
    });

    // Matrix multiply: dct_matrix @ log_mel → (n_mfcc, n_frames)
    let mfccs = dct_matrix.dot(&log_mel);

    Ok(mfccs)
}

// ============================================================
// Chroma
// ============================================================

/// Chromagram from STFT.
///
/// Returns shape `(n_chroma, n_frames)` — typically (12, n_frames).
pub fn chroma_stft(
    y: Option<ArrayView1<Float>>,
    s_power: Option<ArrayView2<Float>>,
    sr: Float,
    n_fft: usize,
    hop_length: usize,
    n_chroma: usize,
    tuning: Float,
) -> Result<Spectrogram> {
    let owned_spec;
    let spec: ArrayView2<Float> = match (y, s_power) {
        (_, Some(s)) => s,
        (Some(y), None) => {
            let (spec, _) = spectrum::spectrogram(
                Some(y),
                None,
                n_fft,
                hop_length,
                2.0,
                &WindowSpec::Named("hann".into()),
                true,
                PadMode::Constant,
            )?;
            owned_spec = spec;
            owned_spec.view()
        }
        _ => {
            return Err(SonaraError::InvalidParameter {
                param: "y/S",
                reason: "provide y or S".into(),
            })
        }
    };

    let chroma_fb = filters::chroma(sr, n_fft, n_chroma, tuning);

    // chroma_fb @ spec via BLAS/sgemm (Gaussian chroma weights are dense across bins).
    let n_frames = spec.ncols();
    let k = spec.nrows().min(chroma_fb.ncols());
    let mut chroma = if k == 0 || n_frames == 0 || n_chroma == 0 {
        Spectrogram::zeros((n_chroma, n_frames))
    } else {
        chroma_fb.slice(s![.., ..k]).dot(&spec.slice(s![..k, ..]))
    };

    // Row-major L-inf normalization per frame (sequential cache access).
    if n_chroma > 0 && n_frames > 0 {
        let mut max_vals = vec![0.0_f32; n_frames];
        for c in 0..n_chroma {
            let row = chroma.row(c);
            for (m, &v) in max_vals.iter_mut().zip(row.iter()) {
                if v > *m {
                    *m = v;
                }
            }
        }
        for c in 0..n_chroma {
            let mut row = chroma.row_mut(c);
            for (v, &m) in row.iter_mut().zip(max_vals.iter()) {
                if m > 0.0 {
                    *v /= m;
                }
            }
        }
    }

    Ok(chroma)
}

/// Tonnetz (tonal centroid features).
///
/// Projects chromagram onto 6D tonal centroid space.
/// Returns shape `(6, n_frames)`.
pub fn tonnetz(
    y: Option<ArrayView1<Float>>,
    sr: Float,
    n_fft: usize,
    hop_length: usize,
) -> Result<Spectrogram> {
    let chroma = chroma_stft(y, None, sr, n_fft, hop_length, 12, 0.0)?;
    let n_frames = chroma.ncols();

    // 6D tonal centroid: [fifth_x, fifth_y, minor_third_x, minor_third_y, major_third_x, major_third_y]
    let mut ton = Spectrogram::zeros((6, n_frames));

    for t in 0..n_frames {
        // Normalize chroma column to sum to 1
        let sum: Float = chroma.column(t).sum();
        if sum <= 0.0 {
            continue;
        }

        for c in 0..12 {
            let w = chroma[(c, t)] / sum;
            let angle_fifth = 2.0 * PI * 7.0 * c as Float / 12.0;
            let angle_minor = 2.0 * PI * 3.0 * c as Float / 12.0;
            let angle_major = 2.0 * PI * 4.0 * c as Float / 12.0;

            ton[(0, t)] += w * angle_fifth.sin();
            ton[(1, t)] += w * angle_fifth.cos();
            ton[(2, t)] += w * angle_minor.sin();
            ton[(3, t)] += w * angle_minor.cos();
            ton[(4, t)] += w * angle_major.sin();
            ton[(5, t)] += w * angle_major.cos();
        }
    }

    Ok(ton)
}

// ============================================================
// Spectral shape features (single-pass optimization)
// ============================================================

/// Spectral centroid — center of mass of the spectrum.
///
/// Returns shape `(1, n_frames)`.
pub fn spectral_centroid(
    y: Option<ArrayView1<Float>>,
    s_mag: Option<ArrayView2<Float>>,
    sr: Float,
    n_fft: usize,
    hop_length: usize,
) -> Result<Spectrogram> {
    let spec = get_magnitude_spec(y, s_mag, n_fft, hop_length)?;
    let freqs = convert::fft_frequencies(sr, n_fft);
    let n_frames = spec.ncols();
    let n_bins = spec.nrows();

    let mut centroid = Spectrogram::zeros((1, n_frames));

    for t in 0..n_frames {
        let mut num = 0.0;
        let mut den = 0.0;
        for f in 0..n_bins.min(freqs.len()) {
            num += freqs[f] * spec[(f, t)];
            den += spec[(f, t)];
        }
        centroid[(0, t)] = if den > 0.0 { num / den } else { 0.0 };
    }

    Ok(centroid)
}

/// Spectral bandwidth — weighted standard deviation around centroid.
///
/// Returns shape `(1, n_frames)`.
pub fn spectral_bandwidth(
    y: Option<ArrayView1<Float>>,
    s_mag: Option<ArrayView2<Float>>,
    sr: Float,
    n_fft: usize,
    hop_length: usize,
    p: Float,
) -> Result<Spectrogram> {
    let spec = get_magnitude_spec(y, s_mag, n_fft, hop_length)?;
    let freqs = convert::fft_frequencies(sr, n_fft);
    let n_frames = spec.ncols();
    let n_bins = spec.nrows();

    let cent = spectral_centroid(None, Some(spec.view()), sr, n_fft, hop_length)?;

    let mut bw = Spectrogram::zeros((1, n_frames));

    for t in 0..n_frames {
        let c = cent[(0, t)];
        let mut num = 0.0;
        let mut den = 0.0;
        for f in 0..n_bins.min(freqs.len()) {
            let dev = (freqs[f] - c).abs();
            num += spec[(f, t)] * dev.powf(p);
            den += spec[(f, t)];
        }
        bw[(0, t)] = if den > 0.0 {
            (num / den).powf(1.0 / p)
        } else {
            0.0
        };
    }

    Ok(bw)
}

/// Spectral rolloff — frequency below which `roll_percent` of energy is contained.
///
/// Returns shape `(1, n_frames)`.
pub fn spectral_rolloff(
    y: Option<ArrayView1<Float>>,
    s_mag: Option<ArrayView2<Float>>,
    sr: Float,
    n_fft: usize,
    hop_length: usize,
    roll_percent: Float,
) -> Result<Spectrogram> {
    let spec = get_magnitude_spec(y, s_mag, n_fft, hop_length)?;
    let freqs = convert::fft_frequencies(sr, n_fft);
    let n_frames = spec.ncols();
    let n_bins = spec.nrows();

    let mut rolloff = Spectrogram::zeros((1, n_frames));

    for t in 0..n_frames {
        let total: Float = spec.column(t).sum();
        let threshold = roll_percent * total;
        let mut cumsum = 0.0;
        for f in 0..n_bins.min(freqs.len()) {
            cumsum += spec[(f, t)];
            if cumsum >= threshold {
                rolloff[(0, t)] = freqs[f];
                break;
            }
        }
    }

    Ok(rolloff)
}

/// Spectral flatness — ratio of geometric mean to arithmetic mean.
///
/// Values near 1.0 indicate noise-like signal; near 0.0 indicates tonal.
/// Returns shape `(1, n_frames)`.
pub fn spectral_flatness(
    y: Option<ArrayView1<Float>>,
    s_power: Option<ArrayView2<Float>>,
    n_fft: usize,
    hop_length: usize,
    amin: Float,
    power: Float,
) -> Result<Spectrogram> {
    let spec = match (y, s_power) {
        (_, Some(s)) => s.to_owned(),
        (Some(y), None) => {
            let (s, _) = spectrum::spectrogram(
                Some(y),
                None,
                n_fft,
                hop_length,
                power,
                &WindowSpec::Named("hann".into()),
                true,
                PadMode::Constant,
            )?;
            s
        }
        _ => {
            return Err(SonaraError::InvalidParameter {
                param: "y/S",
                reason: "provide y or S".into(),
            })
        }
    };

    let n_frames = spec.ncols();
    let n_bins = spec.nrows();
    let mut flatness = Spectrogram::zeros((1, n_frames));

    for t in 0..n_frames {
        let mut log_sum = 0.0;
        let mut arith_sum = 0.0;
        for f in 0..n_bins {
            let v = spec[(f, t)].max(amin);
            log_sum += v.ln();
            arith_sum += v;
        }
        let geo_mean = (log_sum / n_bins as Float).exp();
        let arith_mean = arith_sum / n_bins as Float;
        flatness[(0, t)] = if arith_mean > 0.0 {
            geo_mean / arith_mean
        } else {
            0.0
        };
    }

    Ok(flatness)
}

/// Spectral contrast — difference between peaks and valleys per sub-band.
///
/// Returns shape `(n_bands + 1, n_frames)`.
pub fn spectral_contrast(
    y: Option<ArrayView1<Float>>,
    s_mag: Option<ArrayView2<Float>>,
    sr: Float,
    n_fft: usize,
    hop_length: usize,
    n_bands: usize,
    fmin: Float,
    quantile: Float,
) -> Result<Spectrogram> {
    let spec = get_magnitude_spec(y, s_mag, n_fft, hop_length)?;
    let freqs = convert::fft_frequencies(sr, n_fft);
    let n_frames = spec.ncols();
    let n_bins = spec.nrows();

    // Band edges: logarithmically spaced from fmin to sr/2
    let fmax = sr / 2.0;
    let mut band_edges = vec![fmin];
    for i in 1..=n_bands {
        let f = fmin * (fmax / fmin).powf(i as Float / n_bands as Float);
        band_edges.push(f);
    }

    let mut contrast = Spectrogram::zeros((n_bands + 1, n_frames));
    if n_frames == 0 {
        return Ok(contrast);
    }

    // Precompute contiguous bin ranges once (fft_frequencies is non-decreasing).
    let freq_limit = n_bins.min(freqs.len());
    let freqs_slice = freqs.as_slice().expect("fft_frequencies is contiguous");
    let freqs_used = &freqs_slice[..freq_limit];
    let band_ranges: Vec<(usize, usize)> = (0..n_bands)
        .map(|b| {
            let lo = band_edges[b];
            let hi = band_edges[b + 1];
            let start = freqs_used.partition_point(|&f| f < lo);
            let end = freqs_used.partition_point(|&f| f < hi).max(start);
            (start, end)
        })
        .collect();
    let max_band_len = band_ranges
        .iter()
        .map(|&(s, e)| e - s)
        .max()
        .unwrap_or(0);

    let spec_std = spec.as_standard_layout();
    let spec_raw = spec_std
        .as_slice()
        .expect("standard-layout spectrogram is contiguous");
    let n_rows_out = n_bands + 1;

    // Process frames in tiles along time so reads from row-major `spec` are sequential,
    // and use O(n) selection instead of full sort per band.
    const TILE: usize = 64;
    let n_tiles = n_frames.div_ceil(TILE);
    let tile_results: Vec<Vec<Float>> = (0..n_tiles)
        .into_par_iter()
        .map_init(
            || (vec![0.0_f32; max_band_len], vec![0.0_f32; TILE]),
            |(band_vals, col_sums), tile_idx| {
                let t0 = tile_idx * TILE;
                let t1 = (t0 + TILE).min(n_frames);
                let tile_w = t1 - t0;
                let mut out = vec![0.0_f32; n_rows_out * tile_w];

                // Last row: overall mean magnitude per frame (sequential row sweep).
                if n_bins > 0 {
                    let sums = &mut col_sums[..tile_w];
                    sums.fill(0.0);
                    for f in 0..n_bins {
                        let row = &spec_raw[f * n_frames + t0..f * n_frames + t1];
                        for (s, &v) in sums.iter_mut().zip(row.iter()) {
                            *s += v;
                        }
                    }
                    let inv_bins = 1.0 / n_bins as Float;
                    let last_row = &mut out[n_bands * tile_w..(n_bands + 1) * tile_w];
                    for (slot, &s) in last_row.iter_mut().zip(sums.iter()) {
                        *slot = (s * inv_bins).max(1e-10).log10();
                    }
                }

                // Band contrasts via O(n) quantile selection.
                for (b, &(start, end)) in band_ranges.iter().enumerate() {
                    let len = end - start;
                    if len == 0 {
                        continue;
                    }
                    let q_idx = ((len as Float * quantile) as usize).min(len - 1);
                    let p_idx = len - 1 - q_idx;
                    let out_row = &mut out[b * tile_w..(b + 1) * tile_w];
                    for (j, slot) in out_row.iter_mut().enumerate() {
                        let t = t0 + j;
                        band_vals.clear();
                        for f in start..end {
                            band_vals.push(spec_raw[f * n_frames + t]);
                        }
                        let (_, v_ref, _) =
                            band_vals.select_nth_unstable_by(q_idx, Float::total_cmp);
                        let valley = (*v_ref).max(1e-10);
                        let peak = if p_idx == q_idx {
                            valley
                        } else if p_idx > q_idx {
                            let (_, p_ref, _) = band_vals[q_idx + 1..]
                                .select_nth_unstable_by(p_idx - q_idx - 1, Float::total_cmp);
                            (*p_ref).max(1e-10)
                        } else {
                            let (_, p_ref, _) = band_vals[..q_idx]
                                .select_nth_unstable_by(p_idx, Float::total_cmp);
                            (*p_ref).max(1e-10)
                        };
                        *slot = peak.log10() - valley.log10();
                    }
                }

                out
            },
        )
        .collect();

    let contrast_raw = contrast
        .as_slice_mut()
        .expect("freshly allocated contrast is contiguous");
    for (tile_idx, tile_out) in tile_results.iter().enumerate() {
        let t0 = tile_idx * TILE;
        let tile_w = (t0 + TILE).min(n_frames) - t0;
        for r in 0..n_rows_out {
            contrast_raw[r * n_frames + t0..r * n_frames + t0 + tile_w]
                .copy_from_slice(&tile_out[r * tile_w..(r + 1) * tile_w]);
        }
    }

    Ok(contrast)
}

/// Root-mean-square energy.
///
/// Returns shape `(1, n_frames)`.
pub fn rms(
    y: Option<ArrayView1<Float>>,
    s_power: Option<ArrayView2<Float>>,
    frame_length: usize,
    hop_length: usize,
) -> Result<Spectrogram> {
    match (y, s_power) {
        (_, Some(s)) => {
            // From power spectrogram: sqrt(mean(S, axis=0))
            let n_frames = s.ncols();
            let mut result = Spectrogram::zeros((1, n_frames));
            for t in 0..n_frames {
                let mean: Float = s.column(t).sum() / s.nrows() as Float;
                result[(0, t)] = mean.max(0.0).sqrt();
            }
            Ok(result)
        }
        (Some(y), None) => {
            // Compute RMS directly with center-padding logic, no intermediate frame array.
            // This avoids allocating a full padded signal + frame matrix.
            let pad = frame_length / 2;
            let n = y.len();
            let padded_len = n + 2 * pad;
            let n_frames = 1 + (padded_len - frame_length) / hop_length;
            let mut result = Spectrogram::zeros((1, n_frames));
            // A strided view has no slice: copy it once rather than index an empty one.
            let y = y.as_standard_layout();
            let y_raw = y.as_slice().unwrap();

            for t in 0..n_frames {
                let frame_start = t * hop_length; // in padded coordinates
                let mut sum_sq = 0.0;
                for i in 0..frame_length {
                    let padded_idx = frame_start + i;
                    // Map padded index back to original signal (0s outside)
                    let val = if padded_idx >= pad && padded_idx < pad + n {
                        y_raw[padded_idx - pad]
                    } else {
                        0.0
                    };
                    sum_sq += val * val;
                }
                result[(0, t)] = (sum_sq / frame_length as Float).sqrt();
            }
            Ok(result)
        }
        _ => Err(SonaraError::InvalidParameter {
            param: "y/S",
            reason: "provide y or S".into(),
        }),
    }
}

/// Zero-crossing rate per frame.
///
/// Returns shape `(1, n_frames)`.
pub fn zero_crossing_rate(
    y: ArrayView1<Float>,
    frame_length: usize,
    hop_length: usize,
) -> Result<Spectrogram> {
    if hop_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }
    if frame_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "frame_length",
            reason: "must be > 0".into(),
        });
    }
    let n = y.len();
    if n < frame_length {
        return Err(SonaraError::InsufficientData {
            needed: frame_length,
            got: n,
        });
    }

    let n_frames = 1 + (n - frame_length) / hop_length;
    let y_std = y.as_standard_layout();
    let y_raw = y_std
        .as_slice()
        .expect("standard-layout signal is contiguous");
    let mut zcr = Spectrogram::zeros((1, n_frames));
    let out = zcr
        .as_slice_mut()
        .expect("freshly allocated zcr is contiguous");
    let denom = frame_length as Float;

    #[inline]
    fn is_crossing(prev: Float, cur: Float) -> usize {
        usize::from((cur > 0.0 && prev <= 0.0) || (cur <= 0.0 && prev > 0.0))
    }

    // When frame_length is a multiple of hop_length (e.g. 2048 / 512), count
    // intra-block and boundary crossings in a single linear pass over y_raw.
    if frame_length.is_multiple_of(hop_length) {
        let blocks_per_frame = frame_length / hop_length;
        let n_blocks = n_frames + blocks_per_frame - 1;
        let mut block_zc = Vec::with_capacity(n_blocks);
        let mut boundary_zc = Vec::with_capacity(n_blocks.saturating_sub(1));
        for b in 0..n_blocks {
            let start = b * hop_length;
            let slice = &y_raw[start..start + hop_length];
            let mut count = 0_usize;
            for pair in slice.windows(2) {
                count += is_crossing(pair[0], pair[1]);
            }
            block_zc.push(count);
            if b + 1 < n_blocks {
                boundary_zc.push(is_crossing(slice[hop_length - 1], y_raw[start + hop_length]));
            }
        }
        for (t, slot) in out.iter_mut().enumerate() {
            let mut crossings = 0_usize;
            for k in 0..blocks_per_frame {
                crossings += block_zc[t + k];
            }
            for k in 0..blocks_per_frame - 1 {
                crossings += boundary_zc[t + k];
            }
            *slot = crossings as Float / denom;
        }
    } else {
        for (t, slot) in out.iter_mut().enumerate() {
            let start = t * hop_length;
            let mut crossings = 0_usize;
            for pair in y_raw[start..start + frame_length].windows(2) {
                crossings += is_crossing(pair[0], pair[1]);
            }
            *slot = crossings as Float / denom;
        }
    }

    Ok(zcr)
}

/// Highest order `poly_features` fits. Above it even f64 loses the digits an f32 result has: against
/// numpy the coefficients differ by 3e-7 at order 7, by 8e-6 at 8 and by a fifth at 11.
const POLY_MAX_ORDER: usize = 7;

/// Polynomial features: the least-squares polynomial of each frame's spectrum over the frequency.
///
/// Returns the coefficients per Hz, shape `(order + 1, n_frames)`, the highest power in row 0 and
/// the constant in the last row.
pub fn poly_features(
    s_mag: ArrayView2<Float>,
    sr: Float,
    n_fft: usize,
    order: usize,
) -> Result<Spectrogram> {
    let n_bins = n_fft / 2 + 1;
    if s_mag.nrows() != n_bins {
        return Err(SonaraError::ShapeMismatch {
            expected: format!("{n_bins} rows for n_fft {n_fft}"),
            got: format!("{}", s_mag.nrows()),
        });
    }
    if order >= n_bins || order > POLY_MAX_ORDER {
        return Err(SonaraError::InvalidParameter {
            param: "order",
            reason: format!("must be at most {POLY_MAX_ORDER} and below the number of bins, {n_bins}"),
        });
    }

    // In f64 and with the frequency from 0 to 1: powers of Hz are out of reach of f32.
    let x = |bin: usize| bin as f64 / (n_bins - 1).max(1) as f64;
    let power = |row: usize| (order - row) as i32;

    // Normal equations (V'V) C = V'S, solved for V' once: every frame has the same V.
    let mut system = Array2::<f64>::from_shape_fn((order + 1, order + 1 + n_bins), |(i, j)| {
        if j <= order {
            (0..n_bins).map(|b| x(b).powi(power(i) + power(j))).sum()
        } else {
            x(j - order - 1).powi(power(i))
        }
    });
    for i in 0..=order {
        let pivot = &system.row(i) / system[(i, i)];
        for k in 0..=order {
            let factor = system[(k, i)];
            system.row_mut(k).scaled_add(-factor, &pivot);
        }
        system.row_mut(i).assign(&pivot);
    }

    let top = (n_bins - 1).max(1) as f64 * f64::from(sr) / n_fft as f64;
    let mut fit = system
        .slice(s![.., order + 1..])
        .dot(&s_mag.mapv(f64::from));
    for (i, mut row) in fit.rows_mut().into_iter().enumerate() {
        row /= top.powi(power(i));
    }
    Ok(fit.mapv(|c| c as Float))
}

// ============================================================
// Helpers
// ============================================================

/// Get magnitude spectrogram from y or pre-computed S.
fn get_magnitude_spec(
    y: Option<ArrayView1<Float>>,
    s_mag: Option<ArrayView2<Float>>,
    n_fft: usize,
    hop_length: usize,
) -> Result<Spectrogram> {
    match (y, s_mag) {
        (_, Some(s)) => Ok(s.to_owned()),
        (Some(y), None) => {
            let (spec, _) = spectrum::spectrogram(
                Some(y),
                None,
                n_fft,
                hop_length,
                1.0,
                &WindowSpec::Named("hann".into()),
                true,
                PadMode::Constant,
            )?;
            Ok(spec)
        }
        _ => Err(SonaraError::InvalidParameter {
            param: "y/S",
            reason: "provide y or S".into(),
        }),
    }
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poly_features_returns_the_coefficients_of_the_fit() {
        // 2e-7 f^2 - 0.001 f + 3 over 1025 bins to 11 025 Hz
        let freqs = convert::fft_frequencies(22050.0, 2048);
        let s = Array2::from_shape_fn((1025, 1), |(b, _)| {
            (2e-7 * freqs[b] - 0.001) * freqs[b] + 3.0
        });
        let c = poly_features(s.view(), 22050.0, 2048, 2).unwrap();
        for (got, expected) in c.iter().zip([2e-7, -0.001, 3.0]) {
            assert!((got / expected - 1.0).abs() < 1e-3, "{c}");
        }
        assert!(poly_features(s.view(), 22050.0, 1024, 1).is_err());
        assert!(poly_features(s.view(), 22050.0, 2048, POLY_MAX_ORDER + 1).is_err());
    }

    fn sine(freq: Float, sr: Float, dur: Float) -> Array1<Float> {
        let n = (sr * dur) as usize;
        Array1::from_shape_fn(n, |i| (2.0 * PI * freq * i as Float / sr).sin())
    }

    #[test]
    fn test_rms_strided_view_matches_contiguous_copy() {
        // A strided view used to read as an empty slice and panic out of bounds.
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.flac"
        ));
        let (y, _sr) = crate::core::audio::load(path, 0, true, 0.0, 0.0).unwrap();
        for view in [y.slice(s![..;2]), y.slice(s![..;-1])] {
            let copy = Array1::from(view.to_vec());
            assert_eq!(
                rms(Some(view), None, 2048, 512).unwrap(),
                rms(Some(copy.view()), None, 2048, 512).unwrap()
            );
        }
    }

    #[test]
    fn test_melspectrogram_shape() {
        let y = sine(440.0, 22050.0, 1.0);
        let mel =
            melspectrogram(Some(y.view()), None, 22050.0, 2048, 512, 128, 0.0, 0.0, 2.0).unwrap();
        assert_eq!(mel.nrows(), 128);
        assert!(mel.ncols() > 0);
    }

    #[test]
    fn test_melspectrogram_nonneg() {
        let y = sine(440.0, 22050.0, 0.5);
        let mel =
            melspectrogram(Some(y.view()), None, 22050.0, 2048, 512, 40, 0.0, 0.0, 2.0).unwrap();
        for &v in mel.iter() {
            assert!(v >= 0.0, "mel spectrogram must be non-negative");
        }
    }

    #[test]
    fn test_mfcc_shape() {
        let y = sine(440.0, 22050.0, 1.0);
        let m = mfcc(Some(y.view()), None, 22050.0, 13, 2048, 512, 128, 0.0, 0.0).unwrap();
        assert_eq!(m.nrows(), 13);
        assert!(m.ncols() > 0);
    }

    #[test]
    fn test_mfcc_different_n() {
        let y = sine(440.0, 22050.0, 0.5);
        for n in [13, 20, 40] {
            let m = mfcc(Some(y.view()), None, 22050.0, n, 2048, 512, 128, 0.0, 0.0).unwrap();
            assert_eq!(m.nrows(), n);
        }
    }

    #[test]
    fn test_chroma_stft_shape() {
        let y = sine(440.0, 22050.0, 0.5);
        let ch = chroma_stft(Some(y.view()), None, 22050.0, 2048, 512, 12, 0.0).unwrap();
        assert_eq!(ch.nrows(), 12);
    }

    #[test]
    fn test_chroma_bounded() {
        let y = sine(440.0, 22050.0, 0.5);
        let ch = chroma_stft(Some(y.view()), None, 22050.0, 2048, 512, 12, 0.0).unwrap();
        for &v in ch.iter() {
            assert!(
                (0.0..=1.0 + 1e-10).contains(&v),
                "chroma should be in [0, 1], got {v}"
            );
        }
    }

    #[test]
    fn test_tonnetz_shape() {
        let y = sine(440.0, 22050.0, 0.5);
        let t = tonnetz(Some(y.view()), 22050.0, 2048, 512).unwrap();
        assert_eq!(t.nrows(), 6);
    }

    #[test]
    fn test_spectral_centroid_sine() {
        let y = sine(440.0, 22050.0, 1.0);
        let cent = spectral_centroid(Some(y.view()), None, 22050.0, 2048, 512).unwrap();
        assert_eq!(cent.nrows(), 1);
        // Centroid of a pure sine should be near 440 Hz
        let mid = cent.ncols() / 2;
        assert!(
            (cent[(0, mid)] - 440.0).abs() < 100.0,
            "centroid expected ~440 Hz, got {}",
            cent[(0, mid)]
        );
    }

    #[test]
    fn test_spectral_bandwidth_shape() {
        let y = sine(440.0, 22050.0, 0.5);
        let bw = spectral_bandwidth(Some(y.view()), None, 22050.0, 2048, 512, 2.0).unwrap();
        assert_eq!(bw.nrows(), 1);
    }

    #[test]
    fn test_spectral_rolloff_shape() {
        let y = sine(440.0, 22050.0, 0.5);
        let ro = spectral_rolloff(Some(y.view()), None, 22050.0, 2048, 512, 0.85).unwrap();
        assert_eq!(ro.nrows(), 1);
    }

    #[test]
    fn test_spectral_flatness_sine_vs_noise() {
        // Sine should have low flatness
        let y_sine = sine(440.0, 22050.0, 0.5);
        let flat_sine =
            spectral_flatness(Some(y_sine.view()), None, 2048, 512, 1e-10, 2.0).unwrap();

        // White noise should have high flatness
        let y_noise = Array1::from_shape_fn(11025, |i| {
            // Simple deterministic "noise"
            ((i as Float * 1.7).sin() + (i as Float * std::f64::consts::E as Float).cos()) * 0.5
        });
        let flat_noise =
            spectral_flatness(Some(y_noise.view()), None, 2048, 512, 1e-10, 2.0).unwrap();

        let mid = flat_sine.ncols() / 2;
        let mid2 = flat_noise.ncols() / 2;
        assert!(
            flat_sine[(0, mid)] < flat_noise[(0, mid2)],
            "sine flatness {} should be < noise flatness {}",
            flat_sine[(0, mid)],
            flat_noise[(0, mid2)]
        );
    }

    #[test]
    fn test_rms_sine() {
        let y = sine(440.0, 22050.0, 1.0);
        let r = rms(Some(y.view()), None, 2048, 512).unwrap();
        assert_eq!(r.nrows(), 1);
        // RMS of sine = 1/sqrt(2) ≈ 0.707
        let mid = r.ncols() / 2;
        assert!(
            (r[(0, mid)] - 1.0 / 2.0_f32.sqrt()).abs() < 0.05,
            "RMS expected ~0.707, got {}",
            r[(0, mid)]
        );
    }

    #[test]
    fn test_zero_crossing_rate_shape() {
        let y = sine(440.0, 22050.0, 0.5);
        let zcr = zero_crossing_rate(y.view(), 2048, 512).unwrap();
        assert_eq!(zcr.nrows(), 1);
    }

    #[test]
    fn test_zero_crossing_rate_sine() {
        let y = sine(440.0, 22050.0, 1.0);
        let zcr = zero_crossing_rate(y.view(), 2048, 512).unwrap();
        // ZCR of 440 Hz sine ≈ 2 * 440 / 22050 ≈ 0.04
        let mid = zcr.ncols() / 2;
        let expected = 2.0 * 440.0 / 22050.0;
        assert!(
            (zcr[(0, mid)] - expected).abs() < 0.01,
            "ZCR expected ~{expected}, got {}",
            zcr[(0, mid)]
        );
    }

    #[test]
    fn test_spectral_contrast_shape() {
        let y = sine(440.0, 22050.0, 0.5);
        let sc =
            spectral_contrast(Some(y.view()), None, 22050.0, 2048, 512, 6, 200.0, 0.02).unwrap();
        assert_eq!(sc.nrows(), 7); // n_bands + 1
    }
}
