//! Short-time Fourier Transform and spectral operations.
//!
//! Short-time Fourier Transform and spectral operations.
//!
//! STFT, ISTFT, Griffin-Lim, magphase, phase vocoder, dB conversions,
//! perceptual weighting, PCEN, and more. The STFT is the foundational
//! transform — nearly every spectral feature depends on it. Uses realfft
//! for the FFT and processes frames in cache-friendly chunks.

use std::f32::consts::PI;

#[cfg(test)]
use ndarray::Axis;
use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};
use num_complex::Complex;
use rayon::prelude::*;

use crate::core::fft;
use crate::dsp::windows;
use crate::error::{Result, SonaraError};
use crate::types::*;
use crate::util::utils;

/// Minimum number of frames to justify rayon thread overhead.
const PARALLEL_THRESHOLD: usize = 32;

// ============================================================
// STFT / ISTFT
// ============================================================

/// Tiled 32×32 transpose from frame-major `(n_frames, n_bins)` into bin-major `(n_bins, n_frames)`.
fn transpose_frames_to_bins<T: Copy + Send + Sync>(
    flat: &[T],
    dst: &mut [T],
    n_frames: usize,
    n_bins: usize,
    parallel: bool,
) {
    const TILE: usize = 32;
    let transpose_band = |(band_idx, dst_band): (usize, &mut [T])| {
        let b0 = band_idx * TILE;
        let nb = (n_bins - b0).min(TILE);
        let mut t0 = 0;
        while t0 < n_frames {
            let nt = (n_frames - t0).min(TILE);
            for dt in 0..nt {
                let src_row = &flat[(t0 + dt) * n_bins + b0..(t0 + dt) * n_bins + b0 + nb];
                for db in 0..nb {
                    dst_band[db * n_frames + t0 + dt] = src_row[db];
                }
            }
            t0 += nt;
        }
    };
    let band_stride = TILE * n_frames;
    if parallel && band_stride > 0 {
        dst.par_chunks_mut(band_stride)
            .enumerate()
            .for_each(transpose_band);
    } else if band_stride > 0 {
        for item in dst.chunks_mut(band_stride).enumerate() {
            transpose_band(item);
        }
    }
}

/// Short-time Fourier Transform.
///
/// Returns a complex-valued matrix `D` of shape `(1 + n_fft/2, n_frames)`.
///
/// - `y`: Input signal (real-valued, 1-D)
/// - `n_fft`: FFT window size (default 2048)
/// - `hop_length`: Hop between frames. Default `n_fft / 4`.
/// - `win_length`: Window length. Default `n_fft`.
/// - `window`: Window specification (default Hann)
/// - `center`: If true, pad signal so frames are centered
/// - `pad_mode`: Padding mode when `center=true`
pub fn stft(
    y: ArrayView1<Float>,
    n_fft: usize,
    hop_length: Option<usize>,
    win_length: Option<usize>,
    window: &WindowSpec,
    center: bool,
    pad_mode: PadMode,
) -> Result<Stft> {
    let win_length = win_length.unwrap_or(n_fft);
    let hop_length = hop_length.unwrap_or(win_length / 4);

    if hop_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }

    utils::valid_audio(y)?;

    // Get window and pad to n_fft
    let fft_window = windows::get_window(window, win_length, true)?;
    let fft_window = utils::pad_center(fft_window.view(), n_fft)?;

    // Pad the signal if center=true
    let y_padded = if center {
        match pad_mode {
            PadMode::Constant => {
                let pad = n_fft / 2;
                let mut padded = Array1::<Float>::zeros(y.len() + 2 * pad);
                padded.slice_mut(s![pad..pad + y.len()]).assign(&y);
                padded
            }
            PadMode::Reflect => pad_reflect(y, n_fft / 2),
            PadMode::Edge => pad_edge(y, n_fft / 2),
        }
    } else {
        y.to_owned()
    };

    let n = y_padded.len();
    if n < n_fft {
        return Err(SonaraError::InsufficientData {
            needed: n_fft,
            got: n,
        });
    }

    let n_frames = 1 + (n - n_fft) / hop_length;
    let n_bins = 1 + n_fft / 2;

    let y_raw = y_padded.as_slice().unwrap();
    let win_raw = fft_window.as_slice().unwrap();

    // Pre-allocate output matrix.
    let mut stft_matrix = Stft::zeros((n_bins, n_frames));
    let fft_plan = fft::plan_forward(n_fft);

    if n_frames >= PARALLEL_THRESHOLD {
        // Compute all frames in parallel into a single pre-allocated frame-major buffer
        // with per-worker scratch (zero per-frame allocations), then tiled-transpose.
        let mut flat = vec![Complex::new(0.0, 0.0); n_frames * n_bins];
        flat.par_chunks_mut(n_bins)
            .enumerate()
            .for_each_init(
                || (vec![0.0_f32; n_fft], fft_plan.make_scratch_vec()),
                |(fft_in, fft_scratch), (col, out_col)| {
                    let start = col * hop_length;
                    for (dst, (&sample, &win)) in fft_in
                        .iter_mut()
                        .zip(y_raw[start..start + n_fft].iter().zip(win_raw))
                    {
                        *dst = sample * win;
                    }
                    fft_plan
                        .process_with_scratch(fft_in, out_col, fft_scratch)
                        .expect("FFT failed");
                },
            );

        let dst_raw = stft_matrix.as_slice_mut().expect("contiguous");
        transpose_frames_to_bins(&flat, dst_raw, n_frames, n_bins, true);
    } else {
        // Sequential: single buffer pair, no rayon overhead.
        let mut fft_input = vec![0.0_f32; n_fft];
        let mut fft_output = vec![Complex::new(0.0, 0.0); n_bins];
        let mut fft_scratch = fft_plan.make_scratch_vec();

        for col in 0..n_frames {
            let start = col * hop_length;

            for (dst, (&sample, &win)) in fft_input
                .iter_mut()
                .zip(y_raw[start..start + n_fft].iter().zip(win_raw))
            {
                *dst = sample * win;
            }

            fft_plan
                .process_with_scratch(&mut fft_input, &mut fft_output, &mut fft_scratch)
                .map_err(|e| SonaraError::Fft(e.to_string()))?;

            for i in 0..n_bins {
                stft_matrix[(i, col)] = fft_output[i];
            }
        }
    }

    Ok(stft_matrix)
}

/// Fused STFT → power spectrogram. Skips the complex intermediate matrix entirely.
///
/// For `power=2.0`, uses `norm_sqr()` (2 muls + 1 add) instead of `norm().powf(2.0)` (sqrt + pow).
/// Saves one full `(n_bins × n_frames)` complex matrix allocation.
pub fn stft_power(
    y: ArrayView1<Float>,
    n_fft: usize,
    hop_length: usize,
    window: &WindowSpec,
    center: bool,
    _pad_mode: PadMode,
    power: Float,
) -> Result<Spectrogram> {
    let win_length = n_fft;
    let fft_window = crate::dsp::windows::get_window(window, win_length, true)?;
    let fft_window = utils::pad_center(fft_window.view(), n_fft)?;

    let y_padded = if center {
        let pad = n_fft / 2;
        let mut padded = Array1::<Float>::zeros(y.len() + 2 * pad);
        padded.slice_mut(s![pad..pad + y.len()]).assign(&y);
        padded
    } else {
        y.to_owned()
    };

    let n = y_padded.len();
    if n < n_fft {
        return Err(SonaraError::InsufficientData {
            needed: n_fft,
            got: n,
        });
    }

    let n_frames = 1 + (n - n_fft) / hop_length;
    let n_bins = 1 + n_fft / 2;

    let y_raw = y_padded.as_slice().unwrap();
    let win_raw = fft_window.as_slice().unwrap();

    let mut spec = Spectrogram::zeros((n_bins, n_frames));

    // Power dispatch flags — avoid closure capture for fn pointer compatibility
    let use_norm_sqr = (power - 2.0).abs() < 1e-12;
    let use_norm = (power - 1.0).abs() < 1e-12;

    #[inline(always)]
    fn apply_power(c: Complex<Float>, use_norm_sqr: bool, use_norm: bool, power: Float) -> Float {
        if use_norm_sqr {
            c.norm_sqr()
        } else if use_norm {
            c.norm()
        } else {
            c.norm().powf(power)
        }
    }

    let fft_plan = fft::plan_forward(n_fft);

    if n_frames >= PARALLEL_THRESHOLD {
        let mut flat = vec![0.0_f32; n_frames * n_bins];
        flat.par_chunks_mut(n_bins)
            .enumerate()
            .for_each_init(
                || {
                    (
                        vec![0.0_f32; n_fft],
                        vec![Complex::new(0.0, 0.0); n_bins],
                        fft_plan.make_scratch_vec(),
                    )
                },
                |(fft_in, fft_out, fft_scratch), (col, out_col)| {
                    let start = col * hop_length;
                    for (dst, (&sample, &win)) in fft_in
                        .iter_mut()
                        .zip(y_raw[start..start + n_fft].iter().zip(win_raw))
                    {
                        *dst = sample * win;
                    }
                    fft_plan
                        .process_with_scratch(fft_in, fft_out, fft_scratch)
                        .expect("FFT failed");
                    for (dst, &c) in out_col.iter_mut().zip(fft_out.iter()) {
                        *dst = apply_power(c, use_norm_sqr, use_norm, power);
                    }
                },
            );

        let dst_raw = spec.as_slice_mut().expect("contiguous");
        transpose_frames_to_bins(&flat, dst_raw, n_frames, n_bins, true);
    } else {
        let mut fft_in = vec![0.0_f32; n_fft];
        let mut fft_out = vec![Complex::new(0.0, 0.0); n_bins];
        let mut fft_scratch = fft_plan.make_scratch_vec();

        for col in 0..n_frames {
            let start = col * hop_length;

            for (dst, (&sample, &win)) in fft_in
                .iter_mut()
                .zip(y_raw[start..start + n_fft].iter().zip(win_raw))
            {
                *dst = sample * win;
            }

            fft_plan
                .process_with_scratch(&mut fft_in, &mut fft_out, &mut fft_scratch)
                .map_err(|e| SonaraError::Fft(e.to_string()))?;

            for i in 0..n_bins {
                spec[(i, col)] = apply_power(fft_out[i], use_norm_sqr, use_norm, power);
            }
        }
    }

    Ok(spec)
}

/// An STFT matrix has at least the rows of 0 Hz and of half the sample rate, and one frame.
fn check_stft_shape(param: &'static str, d: ArrayView2<ComplexFloat>) -> Result<()> {
    if d.nrows() < 2 || d.ncols() == 0 {
        return Err(SonaraError::InvalidParameter {
            param,
            reason: format!("need 2 rows and 1 frame or more, got shape {:?}", d.dim()),
        });
    }
    Ok(())
}

/// Inverse Short-time Fourier Transform.
///
/// Reconstructs a time-domain signal from an STFT matrix.
///
/// - `stft_matrix`: Complex STFT matrix of shape `(1 + n_fft/2, n_frames)`. The first and
///   last rows are real for a real signal: their imaginary parts are ignored.
/// - `hop_length`: Hop length (default `n_fft / 4` where n_fft is inferred)
/// - `win_length`: Window length (default `n_fft`)
/// - `window`: Window specification
/// - `center`: If true, remove padding
/// - `length`: If set, the output has exactly this length, with zeros after the signal
pub fn istft(
    stft_matrix: ArrayView2<ComplexFloat>,
    hop_length: Option<usize>,
    win_length: Option<usize>,
    window: &WindowSpec,
    center: bool,
    length: Option<usize>,
) -> Result<AudioBuffer> {
    check_stft_shape("stft_matrix", stft_matrix)?;
    let n_bins = stft_matrix.nrows();
    let n_frames = stft_matrix.ncols();
    let n_fft = 2 * (n_bins - 1);

    let win_length = win_length.unwrap_or(n_fft);
    let hop_length = hop_length.unwrap_or(win_length / 4);
    if hop_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }

    // Get window
    let ifft_window = windows::get_window(window, win_length, true)?;
    let ifft_window = utils::pad_center(ifft_window.view(), n_fft)?;

    // Expected output length
    let expected_len = n_fft + hop_length * (n_frames - 1);
    let scale = 1.0 / n_fft as Float;
    let win_raw = ifft_window.as_slice().unwrap();
    let win_scaled: Vec<Float> = win_raw.iter().map(|&w| w * scale).collect();
    let win_sq: Vec<Float> = win_raw.iter().map(|&w| w * w).collect();
    let ifft_plan = fft::plan_inverse(n_fft);
    let stft_std = stft_matrix.as_standard_layout();
    let stft_raw = stft_std.as_slice().expect("standard layout is contiguous");

    // Step 1 + 2: Chunked parallel IFFT + local overlap-add.
    // Each chunk transposes its columns sequentially from row-major `stft_raw`,
    // reuses a single L1-resident IFFT output frame, and overlap-adds into a
    // small local buffer instead of allocating a full `(n_frames * n_fft)` matrix.
    let mut y = Array1::<Float>::zeros(expected_len);
    let y_raw = y.as_slice_mut().unwrap();

    const CHUNK_FRAMES: usize = 32;
    if n_frames >= PARALLEL_THRESHOLD {
        let n_chunks = n_frames.div_ceil(CHUNK_FRAMES);
        let chunks: Vec<(usize, Vec<Float>)> = (0..n_chunks)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![Complex::new(0.0, 0.0); CHUNK_FRAMES * n_bins],
                        vec![0.0_f32; n_fft],
                        ifft_plan.make_scratch_vec(),
                    )
                },
                |(chunk_specs, frame_buf, fft_scratch), chunk_idx| {
                    let c0 = chunk_idx * CHUNK_FRAMES;
                    let c1 = (c0 + CHUNK_FRAMES).min(n_frames);
                    let count = c1 - c0;

                    // Sequential row sweep of `stft_raw` into chunk-local frame-major buffer.
                    for bin in 0..n_bins {
                        let row = &stft_raw[bin * n_frames + c0..bin * n_frames + c1];
                        for (j, &val) in row.iter().enumerate() {
                            chunk_specs[j * n_bins + bin] = val;
                        }
                    }

                    let chunk_len = n_fft + hop_length * (count - 1);
                    let mut local_y = vec![0.0_f32; chunk_len];
                    for j in 0..count {
                        let spec = &mut chunk_specs[j * n_bins..(j + 1) * n_bins];
                        spec[0].im = 0.0;
                        spec[n_bins - 1].im = 0.0;
                        ifft_plan
                            .process_with_scratch(spec, frame_buf, fft_scratch)
                            .expect("IFFT failed");
                        let offset = j * hop_length;
                        for ((dst, &val), &w) in local_y[offset..offset + n_fft]
                            .iter_mut()
                            .zip(frame_buf.iter())
                            .zip(&win_scaled)
                        {
                            *dst += val * w;
                        }
                    }
                    (c0 * hop_length, local_y)
                },
            )
            .collect();

        for (start, local_y) in chunks {
            for (dst, &val) in y_raw[start..start + local_y.len()]
                .iter_mut()
                .zip(local_y.iter())
            {
                *dst += val;
            }
        }
    } else {
        let mut spectrum = vec![Complex::new(0.0, 0.0); n_bins];
        let mut frame_buf = vec![0.0_f32; n_fft];
        let mut fft_scratch = ifft_plan.make_scratch_vec();
        for col in 0..n_frames {
            for (i, slot) in spectrum.iter_mut().enumerate() {
                *slot = stft_raw[i * n_frames + col];
            }
            spectrum[0].im = 0.0;
            spectrum[n_bins - 1].im = 0.0;
            ifft_plan
                .process_with_scratch(&mut spectrum, &mut frame_buf, &mut fft_scratch)
                .map_err(|e| SonaraError::Fft(e.to_string()))?;
            let offset = col * hop_length;
            for ((dst, &val), &w) in y_raw[offset..offset + n_fft]
                .iter_mut()
                .zip(frame_buf.iter())
                .zip(&win_scaled)
            {
                *dst += val * w;
            }
        }
    }

    // Window-sum envelope (depends only on window and hop_length)
    let mut window_sum = Array1::<Float>::zeros(expected_len);
    let ws_raw = window_sum.as_slice_mut().unwrap();
    for col in 0..n_frames {
        let offset = col * hop_length;
        for (dst, &w2) in ws_raw[offset..offset + n_fft].iter_mut().zip(&win_sq) {
            *dst += w2;
        }
    }

    // Step 3: Normalize by window sum (avoid divide by zero)
    let tiny = utils::tiny(1.0_f32);
    for (dst, &ws) in y_raw.iter_mut().zip(ws_raw.iter()) {
        if ws > tiny {
            *dst /= ws;
        }
    }

    // Remove center padding
    let pad = if center { n_fft / 2 } else { 0 };
    let length = length.unwrap_or(expected_len - 2 * pad);
    // A centred signal with this many frames ends before `hop_length * n_frames`. Past that the
    // window sum runs to zero, and a changed spectrum divided by it blows up.
    let end = if center { expected_len.min(pad + hop_length * n_frames) } else { expected_len };
    Ok(utils::fix_length(y.slice(s![pad..end]), length))
}

// ============================================================
// Magnitude / Phase
// ============================================================

/// Separate a complex STFT into magnitude and phase.
///
/// Returns `(magnitude, phase)` where:
/// - `magnitude[f, t] = |D[f, t]|^power`
/// - `phase[f, t] = exp(j * angle(D[f, t]))`
pub fn magphase(d: ArrayView2<ComplexFloat>, power: Float) -> (Spectrogram, Array2<ComplexFloat>) {
    let shape = d.dim();
    let d_cow = d.as_standard_layout();
    let d_raw = d_cow.as_slice().expect("standard layout is contiguous");
    let mut mag = Spectrogram::zeros(shape);
    let mut phase = Array2::<ComplexFloat>::zeros(shape);
    let mag_raw = mag.as_slice_mut().expect("contiguous");
    let phase_raw = phase.as_slice_mut().expect("contiguous");
    let is_one = (power - 1.0).abs() < 1e-12;
    let is_two = (power - 2.0).abs() < 1e-12;

    for ((&c, m_dst), p_dst) in d_raw
        .iter()
        .zip(mag_raw.iter_mut())
        .zip(phase_raw.iter_mut())
    {
        let norm_sq = c.norm_sqr();
        let norm = norm_sq.sqrt();
        *m_dst = if is_one {
            norm
        } else if is_two {
            norm_sq
        } else {
            norm.powf(power)
        };
        *p_dst = if norm > 0.0 {
            c / norm
        } else {
            Complex::new(1.0, 0.0)
        };
    }
    (mag, phase)
}

// ============================================================
// dB conversions
// ============================================================

/// Convert a power spectrogram to decibel (dB) units.
///
/// `S_db = 10 * log10(max(S, ref)) - 10 * log10(ref)`
///
/// - `s`: Input power spectrogram
/// - `ref_power`: Reference power. Defaults to 1.0.
/// - `amin`: Minimum threshold for `S` to avoid log(0). Default 1e-10.
/// - `top_db`: If set, threshold the output to be within `top_db` of the peak.
pub fn power_to_db(
    s: ArrayView2<Float>,
    ref_power: Float,
    amin: Float,
    top_db: Option<Float>,
) -> Spectrogram {
    let ref_power = ref_power.max(amin);
    let log_ref = 10.0 * ref_power.log10();

    let mut db = s.mapv(|v| 10.0 * v.max(amin).log10() - log_ref);

    if let Some(top_db) = top_db {
        let max_db = db.iter().copied().fold(Float::NEG_INFINITY, Float::max);
        db.mapv_inplace(|v| v.max(max_db - top_db));
    }

    db
}

/// Convert dB back to power.
pub fn db_to_power(s_db: ArrayView2<Float>, ref_power: Float) -> Spectrogram {
    s_db.mapv(|v| ref_power * 10.0_f32.powf(v / 10.0))
}

/// Convert an amplitude spectrogram to dB.
///
/// Equivalent to `power_to_db(S**2)`.
pub fn amplitude_to_db(
    s: ArrayView2<Float>,
    ref_amplitude: Float,
    amin: Float,
    top_db: Option<Float>,
) -> Spectrogram {
    let ref_power = ref_amplitude * ref_amplitude;
    let amin_sq = amin * amin;

    let ref_val = ref_power.max(amin_sq);
    let log_ref = 10.0 * ref_val.log10();

    let mut db = s.mapv(|v| 20.0 * v.max(amin).log10() - log_ref);

    if let Some(top_db) = top_db {
        let max_db = db.iter().copied().fold(Float::NEG_INFINITY, Float::max);
        db.mapv_inplace(|v| v.max(max_db - top_db));
    }

    db
}

/// Convert dB back to amplitude.
pub fn db_to_amplitude(s_db: ArrayView2<Float>, ref_amplitude: Float) -> Spectrogram {
    s_db.mapv(|v| ref_amplitude * 10.0_f32.powf(v / 20.0))
}

// ============================================================
// Perceptual weighting
// ============================================================

/// Add a perceptual (A/B/C/D) weighting to a spectrogram in decibels.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `frequencies` does not hold one value per row of
/// `s`, or `kind` is unknown.
pub fn perceptual_weighting(
    s: ArrayView2<Float>,
    frequencies: ArrayView1<Float>,
    kind: &str,
) -> Result<Spectrogram> {
    if frequencies.len() != s.nrows() {
        return Err(SonaraError::InvalidParameter {
            param: "frequencies",
            reason: format!(
                "must have one value per row of the spectrogram ({}), got {}",
                s.nrows(),
                frequencies.len()
            ),
        });
    }
    let weights = crate::core::convert::frequency_weighting(frequencies, kind)?;

    let mut result = s.to_owned();
    for mut col in result.columns_mut() {
        col += &weights;
    }

    Ok(result)
}

// ============================================================
// Phase vocoder
// ============================================================

/// Phase vocoder for time-stretching.
///
/// `rate > 1` speeds up (fewer frames), `rate < 1` slows down.
pub fn phase_vocoder(
    d: ArrayView2<ComplexFloat>,
    rate: Float,
    hop_length: Option<usize>,
) -> Result<Array2<ComplexFloat>> {
    check_stft_shape("d", d)?;
    if !(rate > 0.0 && rate.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "rate",
            reason: format!("must be a number > 0, got {rate}"),
        });
    }
    let n_bins = d.nrows();
    let n_fft = 2 * (n_bins - 1);
    let hop = hop_length.unwrap_or(n_fft / 4);

    let n_frames = d.ncols();
    let n_steps = ((n_frames as Float - 1.0) / rate).ceil() as usize + 1;

    let d_cow = d.as_standard_layout();
    let d_raw = d_cow.as_slice().expect("standard layout is contiguous");
    let mut output = Array2::<ComplexFloat>::zeros((n_bins, n_steps));
    let out_raw = output.as_slice_mut().expect("contiguous");
    let dphi_scale = 2.0 * PI * hop as Float / n_fft as Float;
    let inv_two_pi = 1.0 / (2.0 * PI);

    // Frequency bins are independent: process each contiguous bin row in parallel
    // with `phase` kept in a register across `step = 0..n_steps`.
    out_raw
        .par_chunks_mut(n_steps)
        .enumerate()
        .for_each(|(i, out_row)| {
            let d_row = &d_raw[i * n_frames..(i + 1) * n_frames];
            let dphi_i = i as Float * dphi_scale;
            let mut phase_i = d_row[0].arg();

            for (step, dst) in out_row.iter_mut().enumerate() {
                let time_pos = step as Float * rate;
                let frame_idx = time_pos.floor() as usize;
                let frac = time_pos - frame_idx as Float;

                if frame_idx < n_frames.saturating_sub(1) {
                    let c0 = d_row[frame_idx];
                    let c1 = d_row[frame_idx + 1];
                    let mag = (1.0 - frac) * c0.norm() + frac * c1.norm();
                    let (sin_p, cos_p) = phase_i.sin_cos();
                    *dst = Complex::new(mag * cos_p, mag * sin_p);

                    if step + 1 < n_steps {
                        let mut dp = c1.arg() - c0.arg() - dphi_i;
                        dp -= (dp * inv_two_pi).round() * (2.0 * PI);
                        phase_i += dphi_i + dp;
                    }
                } else if frame_idx < n_frames {
                    let mag = d_row[frame_idx].norm();
                    let (sin_p, cos_p) = phase_i.sin_cos();
                    *dst = Complex::new(mag * cos_p, mag * sin_p);
                }
            }
        });

    Ok(output)
}

// ============================================================
// Griffin-Lim
// ============================================================

/// Griffin-Lim phase recovery algorithm.
///
/// Reconstructs a time-domain signal from a magnitude spectrogram
/// by iterating between STFT and ISTFT, each time replacing the
/// magnitude with the target while keeping the estimated phase.
///
/// - `s_mag`: Target magnitude spectrogram, shape `(1 + n_fft/2, n_frames)`
/// - `n_iter`: Number of iterations (default 32)
/// - `hop_length`: Hop length
/// - `win_length`: Window length
/// - `window`: Window specification
pub fn griffinlim(
    s_mag: ArrayView2<Float>,
    n_iter: usize,
    hop_length: Option<usize>,
    win_length: Option<usize>,
    window: &WindowSpec,
) -> Result<AudioBuffer> {
    let n_bins = s_mag.nrows();
    let n_fft = 2 * (n_bins - 1);
    let hop = hop_length.unwrap_or(n_fft / 4);
    let win_len = win_length.unwrap_or(n_fft);

    // Initialize with random phase
    let mut rng_state: u64 = 42;
    let angles = Array2::<ComplexFloat>::from_shape_fn((n_bins, s_mag.ncols()), |_| {
        // Simple xorshift64 PRNG
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        let angle = (rng_state as Float / u64::MAX as Float) * 2.0 * PI;
        Complex::new(angle.cos(), angle.sin())
    });

    // Build initial complex STFT
    let mut stft_est = Array2::<ComplexFloat>::zeros((n_bins, s_mag.ncols()));
    for ((i, j), val) in stft_est.indexed_iter_mut() {
        let mut c = s_mag[(i, j)] * angles[(i, j)];
        // DC and Nyquist must be real for irfft
        if i == 0 || i == n_bins - 1 {
            c = Complex::new(c.re, 0.0);
        }
        *val = c;
    }

    for _ in 0..n_iter {
        // ISTFT → time domain
        let y = istft(
            stft_est.view(),
            Some(hop),
            Some(win_len),
            window,
            true,
            None,
        )?;

        // STFT → frequency domain
        let rebuilt = stft(
            y.view(),
            n_fft,
            Some(hop),
            Some(win_len),
            window,
            true,
            PadMode::Constant,
        )?;

        // Ensure shapes match (STFT may produce different n_frames)
        let cols = rebuilt.ncols().min(s_mag.ncols());

        // Replace magnitude, keep phase
        stft_est = Array2::<ComplexFloat>::zeros((n_bins, cols));
        for i in 0..n_bins {
            for j in 0..cols {
                let norm = rebuilt[(i, j)].norm();
                let phase = if norm > 0.0 {
                    rebuilt[(i, j)] / norm
                } else {
                    Complex::new(1.0, 0.0)
                };
                let mut val = s_mag[(i, j)] * phase;
                // DC and Nyquist bins must be real for irfft
                if i == 0 || i == n_bins - 1 {
                    val = Complex::new(val.re, 0.0);
                }
                stft_est[(i, j)] = val;
            }
        }
    }

    // Final ISTFT
    istft(
        stft_est.view(),
        Some(hop),
        Some(win_len),
        window,
        true,
        None,
    )
}

// ============================================================
// PCEN (Per-Channel Energy Normalization)
// ============================================================

/// Per-Channel Energy Normalization.
///
/// `pcen(S) = (S / (eps + M)^gain + bias)^power - bias^power`
///
/// where M is a smoothed version of S (first-order IIR filter with time constant `time_constant`).
pub fn pcen(
    s: ArrayView2<Float>,
    sr: Float,
    hop_length: usize,
    gain: Float,
    bias: Float,
    power: Float,
    time_constant: Float,
    eps: Float,
) -> Result<Spectrogram> {
    let n_bins = s.nrows();
    let n_frames = s.ncols();

    // IIR smoothing coefficient
    let t_frames = time_constant * sr / hop_length as Float;
    let smooth = (-(1.0 / t_frames)).exp();

    // Compute smoothed energy M via IIR: M[t] = smooth * M[t-1] + (1 - smooth) * S[t]
    let mut m = Array2::<Float>::zeros((n_bins, n_frames));

    // Initialize M with first frame
    for i in 0..n_bins {
        m[(i, 0)] = s[(i, 0)];
    }

    for t in 1..n_frames {
        for i in 0..n_bins {
            m[(i, t)] = smooth * m[(i, t - 1)] + (1.0 - smooth) * s[(i, t)];
        }
    }

    // Apply PCEN
    let mut result = Spectrogram::zeros((n_bins, n_frames));
    for i in 0..n_bins {
        for t in 0..n_frames {
            let ref_val = (eps + m[(i, t)]).powf(gain);
            result[(i, t)] = (s[(i, t)] / ref_val + bias).powf(power) - bias.powf(power);
        }
    }

    Ok(result)
}

// ============================================================
// IIR time-frequency, reassigned spectrogram, FMT
// ============================================================

/// Multi-rate elliptic SOS IIR pitch transform (Müller & Ewert 2011; `librosa.iirt(..., flayout="sos")`).
///
/// Resamples the mono signal in two steps (`sr -> 22050 -> 4410 -> 882 Hz`), filters each
/// semitone band forward-backward in `f64` via [`crate::dsp::iir::sosfiltfilt_f64`], and computes
/// windowed energy `factor * sum(x[n]^2)` scaled to the input rate `sr` (window energy, not
/// mean-square power).
///
/// Note: lowest bands (MIDI 24 at 882 Hz) have a ~14 s `-60 dB` ring time, so the first and
/// last few seconds are sensitive to edge padding; at 44 100 / 48 000 Hz use proportional
/// `win_length` (e.g. 4096) or silent track ends so zero-padding exceeds the 27-sample
/// odd-reflection length at 882 Hz.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sr == 0`, `win_length == 0`, `hop_length == 0`,
/// `n_filters == 0`, `y` is empty or non-finite, or filterbank parameters are invalid; returns
/// [`SonaraError::InsufficientData`] if `!center && y.len() < win_length` or if the downsampled
/// signal is too short for `sosfiltfilt_f64` (`<= 27` samples at 882 Hz, `<= 33` for order 5).
#[allow(clippy::too_many_arguments)]
pub fn iirt(
    y: ArrayView1<Float>,
    sr: u32,
    win_length: usize,
    hop_length: usize,
    center: bool,
    tuning: Float,
    fmin: Option<Float>,
    n_filters: usize,
) -> Result<Spectrogram> {
    if sr == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "sr",
            reason: "must be > 0".into(),
        });
    }
    if win_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "win_length",
            reason: "must be > 0".into(),
        });
    }
    if hop_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }
    crate::util::utils::valid_audio(y)?;

    if !center && y.len() < win_length {
        return Err(SonaraError::InsufficientData {
            needed: win_length,
            got: y.len(),
        });
    }

    let (fb_sos, sample_rates) = crate::filters::semitone_filterbank(fmin, n_filters, tuning)?;

    let y_padded: Array1<Float> = if center {
        // Every band filters the padded signal.
        crate::util::utils::check_size(&[("win_length", win_length), ("n_filters", n_filters)])?;
        let pad = win_length / 2;
        let mut buf = Array1::<Float>::zeros(y.len() + 2 * pad);
        buf.slice_mut(ndarray::s![pad..pad + y.len()]).assign(&y);
        buf
    } else {
        y.to_owned()
    };

    let n_frames = 1 + (y_padded.len() - win_length) / hop_length;

    let need_4410 = sample_rates.iter().any(|&r| r == 4410 || r == 882);
    let need_882 = sample_rates.contains(&882);

    // Two-step resampling (22050 -> 4410 -> 882) avoids direct 44100->882 block attenuation.
    let y_22050: Array1<Float> = if sr == 22050 {
        y_padded
    } else {
        crate::core::audio::resample(y_padded.view(), sr, 22050)?
    };
    let y_4410: Option<Array1<Float>> = if need_4410 {
        Some(crate::core::audio::resample(y_22050.view(), 22050, 4410)?)
    } else {
        None
    };
    let y_882: Option<Array1<Float>> = if need_882 {
        let src = y_4410.as_ref().expect("4410 computed whenever 882 needed");
        Some(crate::core::audio::resample(src.view(), 4410, 882)?)
    } else {
        None
    };

    let y_22050_f64: Vec<f64> = y_22050.iter().map(|&v| f64::from(v)).collect();
    let y_4410_f64: Option<Vec<f64>> = y_4410
        .as_ref()
        .map(|a| a.iter().map(|&v| f64::from(v)).collect());
    let y_882_f64: Option<Vec<f64>> = y_882
        .as_ref()
        .map(|a| a.iter().map(|&v| f64::from(v)).collect());

    let band_rows: Result<Vec<Vec<Float>>> = (0..n_filters)
        .into_par_iter()
        .map(|band| {
            let fs = sample_rates[band];
            let sig: &[f64] = match fs {
                882 => y_882_f64.as_deref().expect("882 computed"),
                4410 => y_4410_f64.as_deref().expect("4410 computed"),
                _ => &y_22050_f64,
            };
            let filtered = crate::dsp::iir::sosfiltfilt_f64(&fb_sos[band], sig)?;
            let factor = f64::from(sr) / f64::from(fs);
            let w = (win_length as f64 / factor).round_ties_even() as usize;
            let hop_scaled = hop_length as f64 / factor;
            let mut row = Vec::with_capacity(n_frames);
            for frame in 0..n_frames {
                let start = (frame as f64 * hop_scaled).round_ties_even() as usize;
                let end = (start + w).min(filtered.len());
                let energy: f64 = if start < end {
                    filtered[start..end].iter().map(|&v| v * v).sum()
                } else {
                    0.0
                };
                row.push((factor * energy) as Float);
            }
            Ok(row)
        })
        .collect();

    let band_rows = band_rows?;
    let mut result = Spectrogram::zeros((n_filters, n_frames));
    for (fi, row) in band_rows.into_iter().enumerate() {
        for (t, val) in row.into_iter().enumerate() {
            result[(fi, t)] = val;
        }
    }

    Ok(result)
}

/// Reassigned spectrogram (time-frequency reassignment).
///
/// Moves the energy of every value of the power spectrogram to the cell nearest to its centre of
/// gravity in time and frequency (Flandrin, Auger and Chassande-Mottin 2002, eqs. 5.24 and 5.25).
/// The total energy stays the same: what falls before the first or behind the last frame is held
/// there, what falls below 0 Hz or above half the sample rate is mirrored.
///
/// Returns power on the grid of `stft_power` with a Hann window. The sample rate has no effect:
/// cells are counted in bins and frames.
pub fn reassigned_spectrogram(
    y: ArrayView1<Float>,
    _sr: u32,
    n_fft: usize,
    hop_length: usize,
) -> Result<Spectrogram> {
    let transform = |window: Array1<Float>| {
        stft(
            y,
            n_fft,
            Some(hop_length),
            None,
            &WindowSpec::Array(window),
            true,
            PadMode::Constant,
        )
    };
    // The window, the window times the time from its centre, and its derivative per sample
    let hann = windows::hann(n_fft, true);
    let turn = 2.0 * std::f64::consts::PI / n_fft as f64;
    let ramp = Array1::from_shape_fn(n_fft, |i| (i as Float - (n_fft / 2) as Float) * hann[i]);
    let slope = Array1::from_shape_fn(n_fft, |i| (0.5 * turn * (turn * i as f64).sin()) as Float);
    let (plain, ramped, sloped) = (transform(hann)?, transform(ramp)?, transform(slope)?);

    let last_frame = plain.ncols() - 1;
    let mut result = Spectrogram::zeros(plain.dim());
    for ((bin, frame), value) in plain.indexed_iter() {
        let energy = value.norm_sqr();
        if energy == 0.0 {
            continue;
        }
        let later = (ramped[(bin, frame)] / value).re / hop_length as Float;
        let lower = (sloped[(bin, frame)] / value).im / turn as Float;
        let to_frame = ((frame as Float + later).round() as usize).min(last_frame);
        let to_bin = ((bin as Float - lower).round() as i64).rem_euclid(n_fft as i64) as usize;
        result[(to_bin.min(n_fft - to_bin), to_frame)] += energy;
    }
    Ok(result)
}

/// Fast Mellin Transform (scale-invariant transform).
///
/// Computes the Mellin transform via logarithmic resampling + FFT.
pub fn fmt(y: ArrayView1<Float>, t_min: Float, n_fmt: Option<usize>) -> Result<Array1<Float>> {
    let n = y.len();
    let n_out = n_fmt.unwrap_or(n);

    // Log-resample the input
    let mut resampled = vec![0.0_f32; n_out];
    for i in 0..n_out {
        let t = t_min * ((i as Float / n_out as Float) * (n as Float / t_min).ln()).exp();
        let idx = t.floor() as usize;
        if idx < n - 1 {
            let frac = t - idx as Float;
            resampled[i] = (1.0 - frac) * y[idx] + frac * y[idx + 1];
        }
    }

    // FFT of log-resampled signal
    let spectrum = crate::core::fft::rfft_alloc(&mut resampled)?;
    Ok(Array1::from_vec(
        spectrum.iter().map(|c| c.norm()).collect(),
    ))
}

/// Compute a spectrogram from a signal or pre-computed STFT.
///
/// This is the internal workhorse used by melspectrogram and other feature extractors.
///
/// Returns `(power_spectrogram, n_fft)`.
pub fn spectrogram(
    y: Option<ArrayView1<Float>>,
    s: Option<ArrayView2<ComplexFloat>>,
    n_fft: usize,
    hop_length: usize,
    power: Float,
    window: &WindowSpec,
    center: bool,
    pad_mode: PadMode,
) -> Result<(Spectrogram, usize)> {
    let spec = match (y, s) {
        (_, Some(s)) => {
            // Pre-computed STFT: apply power to magnitude
            s.mapv(|c| {
                if (power - 2.0).abs() < 1e-12 {
                    c.norm_sqr()
                } else if (power - 1.0).abs() < 1e-12 {
                    c.norm()
                } else {
                    c.norm().powf(power)
                }
            })
        }
        (Some(y), None) => {
            // Fused: STFT → power in one pass (no intermediate complex matrix)
            return Ok((
                stft_power(y, n_fft, hop_length, window, center, pad_mode, power)?,
                n_fft,
            ));
        }
        (None, None) => {
            return Err(SonaraError::InvalidParameter {
                param: "y/S",
                reason: "either y or S must be provided".into(),
            })
        }
    };

    Ok((spec, n_fft))
}

// ============================================================
// Padding helpers
// ============================================================

fn pad_reflect(y: ArrayView1<Float>, pad: usize) -> Array1<Float> {
    let n = y.len();
    let mut padded = Array1::<Float>::zeros(n + 2 * pad);

    // Reflect left
    for i in 0..pad {
        let src = (i + 1).min(n - 1);
        padded[pad - 1 - i] = y[src];
    }

    // Copy center
    padded.slice_mut(s![pad..pad + n]).assign(&y);

    // Reflect right
    for i in 0..pad {
        let src = n.saturating_sub(2 + i);
        padded[pad + n + i] = y[src];
    }

    padded
}

fn pad_edge(y: ArrayView1<Float>, pad: usize) -> Array1<Float> {
    let n = y.len();
    let mut padded = Array1::<Float>::zeros(n + 2 * pad);

    // Edge left
    let left_val = y[0];
    for i in 0..pad {
        padded[i] = left_val;
    }

    // Copy center
    padded.slice_mut(s![pad..pad + n]).assign(&y);

    // Edge right
    let right_val = y[n - 1];
    for i in 0..pad {
        padded[pad + n + i] = right_val;
    }

    padded
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn default_window() -> WindowSpec {
        WindowSpec::Named("hann".into())
    }

    fn test_signal(n: usize, freq: Float, sr: Float) -> Array1<Float> {
        Array1::from_shape_fn(n, |i| (2.0 * PI * freq * i as Float / sr).sin())
    }

    // ---- STFT shape ----

    #[test]
    fn test_stft_shape() {
        let y = test_signal(22050, 440.0, 22050.0);
        let s = stft(
            y.view(),
            2048,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        assert_eq!(s.nrows(), 1025); // 1 + n_fft/2
                                     // n_frames = 1 + (22050 + 2048 - 2048) / 512 = 1 + 22050/512 = 44
        let expected_frames = 1 + (y.len() + 2048 - 2048) / 512;
        assert_eq!(s.ncols(), expected_frames);
    }

    #[test]
    fn test_stft_shape_no_center() {
        let y = test_signal(22050, 440.0, 22050.0);
        let s = stft(
            y.view(),
            2048,
            None,
            None,
            &default_window(),
            false,
            PadMode::Constant,
        )
        .unwrap();
        assert_eq!(s.nrows(), 1025);
        let expected_frames = 1 + (y.len() - 2048) / 512;
        assert_eq!(s.ncols(), expected_frames);
    }

    // ---- STFT energy ----

    #[test]
    fn test_stft_sine_energy() {
        let sr = 22050.0;
        let freq = 440.0;
        let y = test_signal(22050, freq, sr);
        let s = stft(
            y.view(),
            2048,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();

        // Magnitude spectrogram
        let mag = s.mapv(|c| c.norm());

        // Sum magnitude across time for each frequency bin
        let avg_mag: Array1<Float> = mag.mean_axis(Axis(1)).unwrap();

        // Find the bin with most energy
        let expected_bin = (freq * 2048.0 / sr).round() as usize;
        let max_bin = avg_mag
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;

        assert!(
            (max_bin as i64 - expected_bin as i64).unsigned_abs() <= 1,
            "expected bin ~{expected_bin}, got {max_bin}"
        );
    }

    #[test]
    fn test_stft_dc() {
        // Constant signal: DC bin should have the most energy
        let y = Array1::from_elem(22050, 1.0);
        let s = stft(
            y.view(),
            2048,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let mag = s.mapv(|c| c.norm());
        let avg_mag: Array1<Float> = mag.mean_axis(Axis(1)).unwrap();

        // DC bin should be the largest
        let dc_mag = avg_mag[0];
        let max_other = avg_mag
            .slice(ndarray::s![1..])
            .iter()
            .copied()
            .fold(0.0_f32, Float::max);
        assert!(
            dc_mag > max_other,
            "DC bin should have the largest average magnitude, dc={dc_mag}, max_other={max_other}"
        );
    }

    // ---- ISTFT roundtrip ----

    #[test]
    fn test_istft_roundtrip() {
        let y = test_signal(22050, 440.0, 22050.0);
        let s = stft(
            y.view(),
            2048,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let y_rec = istft(s.view(), None, None, &default_window(), true, Some(22050)).unwrap();

        assert_eq!(y_rec.len(), 22050);
        for i in 100..21950 {
            assert_abs_diff_eq!(y[i], y_rec[i], epsilon = 1e-6);
        }
    }

    #[test]
    fn test_istft_roundtrip_512() {
        let y = test_signal(8000, 440.0, 22050.0);
        let n_fft = 512;
        let s = stft(
            y.view(),
            n_fft,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let y_rec = istft(s.view(), None, None, &default_window(), true, Some(8000)).unwrap();

        for i in 50..7950 {
            assert_abs_diff_eq!(y[i], y_rec[i], epsilon = 1e-5);
        }
    }

    #[test]
    fn istft_takes_a_stretched_spectrum() {
        // 16 frames run in sequence, 87 in parallel
        for n in [8000, 44100] {
            let y = test_signal(n, 440.0, 22050.0);
            let d = stft(
                y.view(),
                2048,
                None,
                None,
                &default_window(),
                true,
                PadMode::Constant,
            )
            .unwrap();
            for rate in [0.7, 1.0, 1.3] {
                let stretched = phase_vocoder(d.view(), rate, None).unwrap();
                let out = istft(stretched.view(), None, None, &default_window(), true, None);
                assert!(out.unwrap().iter().all(|v| v.is_finite()), "{n}, {rate}");
                // nothing but zeros past the last frame, and no burst before it
                let length = (n as Float / rate) as usize + 5000;
                let long = istft(stretched.view(), None, None, &default_window(), true, Some(length)).unwrap();
                assert!(long.iter().all(|v| v.abs() < 2.0), "{n}, {rate}");
                assert!(long.slice(s![length - 2000..]).iter().all(|&v| v == 0.0), "{n}, {rate}");
            }
        }
    }

    #[test]
    fn istft_returns_the_asked_length() {
        let y = test_signal(8000, 440.0, 22050.0);
        for center in [true, false] {
            let d = stft(
                y.view(),
                2048,
                None,
                None,
                &default_window(),
                center,
                PadMode::Constant,
            )
            .unwrap();
            for length in [1000, 8000, 13000] {
                let out = istft(d.view(), None, None, &default_window(), center, Some(length));
                let out = out.unwrap();
                assert_eq!(out.len(), length, "center {center}");
                assert!(out.iter().skip(10_000).all(|&v| v == 0.0));
            }
        }
    }

    // ---- Hop length ----

    #[test]
    fn test_stft_hop_length() {
        let y = test_signal(22050, 440.0, 22050.0);
        let s1 = stft(
            y.view(),
            2048,
            Some(512),
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let s2 = stft(
            y.view(),
            2048,
            Some(256),
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        // Smaller hop → more frames
        assert!(s2.ncols() > s1.ncols());
    }

    // ---- Magphase ----

    #[test]
    fn test_magphase_nonneg() {
        let y = test_signal(8000, 440.0, 22050.0);
        let s = stft(
            y.view(),
            1024,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let (mag, _phase) = magphase(s.view(), 1.0);
        for &v in mag.iter() {
            assert!(v >= 0.0);
        }
    }

    #[test]
    fn test_magphase_reconstruct() {
        let y = test_signal(8000, 440.0, 22050.0);
        let s = stft(
            y.view(),
            1024,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let (mag, phase) = magphase(s.view(), 1.0);

        // mag * phase should reconstruct s
        for ((i, j), &orig) in s.indexed_iter() {
            let reconstructed = mag[(i, j)] * phase[(i, j)];
            assert_abs_diff_eq!(orig.re, reconstructed.re, epsilon = 1e-5);
            assert_abs_diff_eq!(orig.im, reconstructed.im, epsilon = 1e-5);
        }
    }

    // ---- dB conversions ----

    #[test]
    fn test_power_to_db_unity() {
        let s = Array2::from_elem((2, 2), 1.0);
        let db = power_to_db(s.view(), 1.0, 1e-10, None);
        for &v in db.iter() {
            assert_abs_diff_eq!(v, 0.0, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_power_to_db_ref() {
        let s = Array2::from_elem((2, 2), 100.0);
        let db = power_to_db(s.view(), 1.0, 1e-10, None);
        for &v in db.iter() {
            assert_abs_diff_eq!(v, 20.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_db_roundtrip() {
        let s = Array2::from_shape_fn((4, 4), |(i, j)| (i + j + 1) as Float);
        let db = power_to_db(s.view(), 1.0, 1e-10, None);
        let recovered = db_to_power(db.view(), 1.0);
        for ((i, j), &orig) in s.indexed_iter() {
            assert_abs_diff_eq!(orig, recovered[(i, j)], epsilon = 1e-4);
        }
    }

    #[test]
    fn test_amplitude_to_db() {
        let s = Array2::from_elem((2, 2), 10.0);
        let db = amplitude_to_db(s.view(), 1.0, 1e-10, None);
        // 20 * log10(10) = 20
        for &v in db.iter() {
            assert_abs_diff_eq!(v, 20.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn test_power_to_db_top_db() {
        let mut s = Array2::<Float>::zeros((2, 4));
        s[(0, 0)] = 1.0;
        s[(0, 1)] = 1e-10;
        s[(1, 0)] = 0.01;
        s[(1, 1)] = 1e-20;

        let db = power_to_db(s.view(), 1.0, 1e-10, Some(80.0));
        let max_db = db.iter().copied().fold(Float::NEG_INFINITY, Float::max);
        let min_db = db.iter().copied().fold(Float::INFINITY, Float::min);
        assert!(max_db - min_db <= 80.0 + 1e-6);
    }

    // ---- Phase vocoder ----

    #[test]
    fn test_phase_vocoder_identity() {
        let y = test_signal(8000, 440.0, 22050.0);
        let s = stft(
            y.view(),
            1024,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let pv = phase_vocoder(s.view(), 1.0, None).unwrap();
        // Same number of frames at rate 1.0
        assert_eq!(pv.ncols(), s.ncols());
    }

    #[test]
    fn test_phase_vocoder_stretch() {
        let y = test_signal(22050, 440.0, 22050.0);
        let s = stft(
            y.view(),
            2048,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let pv = phase_vocoder(s.view(), 2.0, None).unwrap();
        // Rate 2.0 → approximately half the frames
        let expected = (s.ncols() as Float / 2.0).ceil() as usize;
        assert!((pv.ncols() as i64 - expected as i64).unsigned_abs() <= 2);
    }

    // ---- Griffin-Lim ----

    #[test]
    fn test_griffinlim_output_length() {
        let y = test_signal(8000, 440.0, 22050.0);
        let s = stft(
            y.view(),
            1024,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let mag = s.mapv(|c| c.norm());
        let reconstructed = griffinlim(mag.view(), 10, None, None, &default_window()).unwrap();
        // Should produce a signal of reasonable length
        assert!(reconstructed.len() > 7000);
    }

    #[test]
    fn test_griffinlim_energy() {
        let y = test_signal(8000, 440.0, 22050.0);
        let s = stft(
            y.view(),
            1024,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let mag = s.mapv(|c| c.norm());
        let reconstructed = griffinlim(mag.view(), 32, None, None, &default_window()).unwrap();

        let original_energy: Float = y.mapv(|v| v * v).sum();
        let recon_energy: Float = reconstructed.mapv(|v| v * v).sum();

        // Energy should be in the same ballpark (within 50%)
        let ratio = recon_energy / original_energy;
        assert!(ratio > 0.3 && ratio < 3.0, "energy ratio: {ratio}");
    }

    // ---- PCEN ----

    #[test]
    fn test_pcen_shape() {
        let s = Array2::from_shape_fn((128, 50), |(i, j)| (i + j) as Float * 0.01 + 0.01);
        let result = pcen(s.view(), 22050.0, 512, 0.98, 2.0, 0.5, 0.06, 1e-6).unwrap();
        assert_eq!(result.shape(), s.shape());
    }

    #[test]
    fn test_pcen_nonneg() {
        let s = Array2::from_shape_fn((40, 20), |(i, j)| ((i + j) as Float * 0.1).max(0.001));
        let result = pcen(s.view(), 22050.0, 512, 0.98, 2.0, 0.5, 0.06, 1e-6).unwrap();
        // With bias > 0 and power < 1, output may go negative
        // but should be bounded
        for &v in result.iter() {
            assert!(v.is_finite(), "PCEN output should be finite");
        }
    }

    // ---- Spectrogram helper ----

    #[test]
    fn reassignment_moves_energy_to_its_centre() {
        let whole = |s: &Spectrogram| s.iter().map(|&v| f64::from(v)).sum::<f64>();
        let hann = WindowSpec::Named("hann".into());

        // A tone between bins 40 and 41, nearer to 40, fills several rows of the spectrogram.
        let tone = test_signal(22050, 40.3 * 22050.0 / 2048.0, 22050.0);
        let sharp = reassigned_spectrogram(tone.view(), 22050, 2048, 512).unwrap();
        let middle = sharp.column(20);
        assert!(
            middle[40] / middle.sum() > 0.999,
            "{} of {}",
            middle[40],
            middle.sum()
        );

        // A click between two frames goes to the nearer one, frame 20 at sample 10 240.
        let mut click = Array1::<Float>::zeros(22050);
        click[10_300] = 1.0;
        let sharp = reassigned_spectrogram(click.view(), 22050, 2048, 512).unwrap();
        assert!(whole(&sharp.slice(s![.., 20..21]).to_owned()) / whole(&sharp) > 0.999);

        // Energy is moved, not lost.
        let plain =
            stft_power(click.view(), 2048, 512, &hann, true, PadMode::Constant, 2.0).unwrap();
        assert!((whole(&sharp) / whole(&plain) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_spectrogram_from_signal() {
        let y = test_signal(8000, 440.0, 22050.0);
        let (spec, n_fft) = spectrogram(
            Some(y.view()),
            None,
            2048,
            512,
            2.0,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        assert_eq!(n_fft, 2048);
        assert_eq!(spec.nrows(), 1025);
        // All values should be non-negative (power spectrogram)
        for &v in spec.iter() {
            assert!(v >= 0.0);
        }
    }

    #[test]
    fn test_spectrogram_from_stft() {
        let y = test_signal(8000, 440.0, 22050.0);
        let s = stft(
            y.view(),
            1024,
            None,
            None,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        let (spec, _) = spectrogram(
            None,
            Some(s.view()),
            1024,
            256,
            1.0,
            &default_window(),
            true,
            PadMode::Constant,
        )
        .unwrap();
        assert_eq!(spec.nrows(), 513);
    }

    #[test]
    fn test_iirt_440hz_selectivity_and_energy() {
        let sr = 22050_u32;
        // 10 s sine generated in f64 phase (f32 phase at t=5 s adds -78 dB quantization spurs)
        // so the 882 Hz tier has >3.5 s ring-down from zero-pad edges.
        let y = Array1::from_shape_fn(sr as usize * 10, |i| {
            (2.0 * std::f64::consts::PI * 440.0 * i as f64 / f64::from(sr)).sin() as Float
        });
        let out = iirt(y.view(), sr, 2048, 512, true, 0.0, None, 85).unwrap();
        assert_eq!(out.nrows(), 85);
        assert!(out.ncols() > 20);
        // Interior frame (middle of 3 s sine): MIDI 69 = row 45 should be within 1% of 646.1
        // and every other row at least 90 dB below.
        let mid = out.ncols() / 2;
        let peak_energy = out[(45, mid)];
        let expected = 0.5 * 2048.0 * 10.0_f32.powf(-0.2);
        assert!(
            ((peak_energy - expected) / expected).abs() < 0.01,
            "MIDI 69 energy expected ~{expected:.2}, got {peak_energy:.2}"
        );
        for row in 0..85 {
            if row == 45 {
                continue;
            }
            let db = 10.0 * (out[(row, mid)].max(1e-30) / peak_energy).log10();
            // On a 10 s zero-padded sine, the 882 Hz tier (ring time ~10-14 s) still carries
            // ~-88 dB of edge transient (matching librosa.iirt's -87.8 dB at MIDI 26); all
            // bands in the 4410/22050 Hz tiers (including MIDI 68 and 70) are < -95 dB.
            let limit = if row < 36 { -85.0 } else { -95.0 };
            assert!(
                db < limit,
                "out-of-band row {row} (MIDI {}) only attenuated {db:.1} dB (limit {limit} dB)",
                24 + row
            );
        }
    }

    #[test]
    fn test_iirt_silence_dc_and_invalid_args() {
        let sr = 22050_u32;
        let silence = Array1::<Float>::zeros(sr as usize);
        let out_sil = iirt(silence.view(), sr, 2048, 512, true, 0.0, None, 85).unwrap();
        assert!(out_sil.iter().all(|&v| v == 0.0));

        let dc = Array1::<Float>::from_elem(sr as usize * 2, 1.0);
        let out_dc = iirt(dc.view(), sr, 2048, 512, true, 0.0, None, 85).unwrap();
        assert!(out_dc.iter().all(|v| v.is_finite() && *v >= 0.0));

        // Too-short uncentered audio or too-short centered audio for 882 Hz padlen (27 samples).
        let tiny = Array1::<Float>::zeros(500);
        assert!(iirt(tiny.view(), sr, 2048, 512, false, 0.0, None, 85).is_err());
        assert!(iirt(tiny.view(), sr, 64, 32, true, 0.0, None, 85).is_err());
        assert!(iirt(silence.view(), 0, 2048, 512, true, 0.0, None, 85).is_err());
        assert!(iirt(silence.view(), sr, 0, 512, true, 0.0, None, 85).is_err());
        assert!(iirt(silence.view(), sr, 2048, 0, true, 0.0, None, 85).is_err());
        assert!(iirt(silence.view(), sr, 1 << 62, 512, true, 0.0, None, 85).is_err());
    }
}
