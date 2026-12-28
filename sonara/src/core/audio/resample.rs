//! Sample-rate conversion and the mono mix.

use std::cell::RefCell;
use std::sync::OnceLock;

use ndarray::{Array1, ArrayView1, Axis};
use rayon::prelude::*;

use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Convert a multi-channel signal to mono by averaging channels.
pub fn to_mono(y: ndarray::ArrayView2<Float>) -> Array1<Float> {
    y.mean_axis(Axis(0)).unwrap()
}

/// Convert planar channel views to mono by averaging channels in exact channel
/// order starting from `0.0`, matching [`to_mono`] bit-for-bit (`I-AUDIO-01`).
pub(crate) fn to_mono_views(channels: &[ArrayView1<'_, Float>]) -> Array1<Float> {
    match channels {
        [] => Array1::from_vec(Vec::new()),
        [only] => Array1::from_vec(only.iter().map(|&v| 0.0 as Float + v).collect()),
        [left, right] => {
            if let (Some(l), Some(r)) = (left.as_slice(), right.as_slice()) {
                let mut out = Vec::with_capacity(l.len());
                out.extend(
                    l.iter()
                        .zip(r)
                        .map(|(&a, &b)| ((0.0 as Float + a) + b) / 2.0 as Float),
                );
                return Array1::from_vec(out);
            }
            let mut out = Vec::with_capacity(left.len());
            out.extend(
                left.iter()
                    .zip(right.iter())
                    .map(|(&a, &b)| ((0.0 as Float + a) + b) / 2.0 as Float),
            );
            Array1::from_vec(out)
        }
        chs => {
            let n = chs[0].len();
            let mut out = vec![0.0 as Float; n];
            for ch in chs {
                if let Some(slice) = ch.as_slice() {
                    for (dst, &v) in out.iter_mut().zip(slice) {
                        *dst += v;
                    }
                } else {
                    for (dst, &v) in out.iter_mut().zip(ch.iter()) {
                        *dst += v;
                    }
                }
            }
            let denom = chs.len() as Float;
            for v in &mut out {
                *v /= denom;
            }
            Array1::from_vec(out)
        }
    }
}

/// Resample a signal from `orig_sr` to `target_sr`.
///
/// Fast path for exact 2:1 decimation (e.g., 44100→22050) using a half-band
/// FIR filter — ~20x faster than full sinc resampling for this common case.
/// Falls back to rubato sinc interpolation for all other ratios.
pub fn resample(y: ArrayView1<Float>, orig_sr: u32, target_sr: u32) -> Result<Array1<Float>> {
    if orig_sr == target_sr {
        // `to_owned` keeps a reversed view's negative stride; callers slice the result.
        return Ok(y.as_standard_layout().into_owned());
    }

    // Fast path: exact 2:1 decimation (e.g., 44100 → 22050)
    if orig_sr == 2 * target_sr {
        return Ok(decimate_half(y));
    }

    // General path: rubato sinc interpolation
    resample_rubato(y, orig_sr, target_sr)
}

/// Number of symmetric non-zero tap pairs in [`decimate_half`].
const HALF_BAND_TAPS: usize = 8;
/// Output length above which [`decimate_half`] processes interior chunks in parallel.
const DECIMATE_PAR_THRESHOLD: usize = 65_536;
const DECIMATE_CHUNK_OUT: usize = 16_384;

/// Cached `(center, coeffs)` for the 31-tap Hamming-windowed half-band FIR.
fn half_band_coeffs() -> (Float, [Float; HALF_BAND_TAPS]) {
    static COEFFS: OnceLock<(Float, [Float; HALF_BAND_TAPS])> = OnceLock::new();
    *COEFFS.get_or_init(|| {
        const CENTER_COEFF: Float = 0.5;
        let pi = std::f32::consts::PI;
        let raw_coeffs: [Float; HALF_BAND_TAPS] = [
            0.5 * (pi * 0.5).recip() * (0.54 - 0.46 * (2.0 * pi * 14.0 / 30.0).cos()), // k=1
            0.5 * -(pi * 1.5).recip() * (0.54 - 0.46 * (2.0 * pi * 12.0 / 30.0).cos()), // k=3
            0.5 * (pi * 2.5).recip() * (0.54 - 0.46 * (2.0 * pi * 10.0 / 30.0).cos()), // k=5
            0.5 * -(pi * 3.5).recip() * (0.54 - 0.46 * (2.0 * pi * 8.0 / 30.0).cos()), // k=7
            0.5 * (pi * 4.5).recip() * (0.54 - 0.46 * (2.0 * pi * 6.0 / 30.0).cos()),  // k=9
            0.5 * -(pi * 5.5).recip() * (0.54 - 0.46 * (2.0 * pi * 4.0 / 30.0).cos()), // k=11
            0.5 * (pi * 6.5).recip() * (0.54 - 0.46 * (2.0 * pi * 2.0 / 30.0).cos()),  // k=13
            0.5 * -(pi * 7.5).recip() * (0.54 - 0.46 * (2.0 * pi * 0.0 / 30.0).cos()), // k=15
        ];
        let raw_sum = CENTER_COEFF + 2.0 * raw_coeffs.iter().sum::<Float>();
        let scale = 1.0 / raw_sum;
        let center = CENTER_COEFF * scale;
        let coeffs: [Float; HALF_BAND_TAPS] = std::array::from_fn(|j| raw_coeffs[j] * scale);
        (center, coeffs)
    })
}

#[inline]
fn decimate_half_interior_chunk(
    raw: &[Float],
    base_out: usize,
    out_chunk: &mut [Float],
    center: Float,
    coeffs: [Float; HALF_BAND_TAPS],
) {
    if out_chunk.is_empty() {
        return;
    }
    let [c0, c1, c2, c3, c4, c5, c6, c7] = coeffs;
    let in_start = 2 * base_out - 15;
    let in_end = 2 * (base_out + out_chunk.len() - 1) + 16;
    let chunk_in = &raw[in_start..in_end];
    for (local_i, dst) in out_chunk.iter_mut().enumerate() {
        let w: &[Float; 31] = (&chunk_in[2 * local_i..2 * local_i + 31])
            .try_into()
            .expect("interior half-band window is in bounds");
        let mut sum = center * w[15];
        sum += c0 * (w[14] + w[16]);
        sum += c1 * (w[12] + w[18]);
        sum += c2 * (w[10] + w[20]);
        sum += c3 * (w[8] + w[22]);
        sum += c4 * (w[6] + w[24]);
        sum += c5 * (w[4] + w[26]);
        sum += c6 * (w[2] + w[28]);
        sum += c7 * (w[0] + w[30]);
        *dst = sum;
    }
}

/// 2:1 decimation using a 31-tap half-band FIR low-pass filter.
///
/// Half-band filters have the property that every other coefficient (at even
/// offsets from center) is zero, so only ~8 multiply-accumulate operations
/// per output sample. This is dramatically faster than general sinc resampling.
///
/// Filter: Hamming-windowed sinc, normalized to unity DC gain.
/// Cutoff at Fs/4 (the new Nyquist after 2:1 decimation).
fn decimate_half(y: ArrayView1<Float>) -> Array1<Float> {
    let (center, coeffs) = half_band_coeffs();

    let n = y.len();
    let n_out = n / 2;
    let mut out = Array1::<Float>::zeros(n_out);
    let out_slice = out.as_slice_mut().expect("fresh Array1 is contiguous");
    // A strided view has no slice: copy it once.
    let y = y.as_standard_layout();
    let raw = y.as_slice().unwrap();

    // Interior samples (no boundary checks needed)
    let safe_start = (HALF_BAND_TAPS * 2) / 2 + 1; // first output where all taps are in-bounds
    let safe_end = n_out.saturating_sub(HALF_BAND_TAPS); // last safe output

    // Boundary samples (with bounds checking)
    for (i, dst) in out_slice[..safe_start.min(n_out)].iter_mut().enumerate() {
        let c = i * 2;
        let mut sum = center * raw[c];
        for (j, &coeff) in coeffs.iter().enumerate() {
            let k = (2 * j + 1) as isize;
            let il = c as isize - k;
            let ir = c as isize + k;
            let left = if il >= 0 { raw[il as usize] } else { 0.0 };
            let right = if (ir as usize) < n {
                raw[ir as usize]
            } else {
                0.0
            };
            sum += coeff * (left + right);
        }
        *dst = sum;
    }

    // Interior samples (hot loop, unrolled fixed window with no per-tap bounds checks)
    if safe_start < safe_end {
        let interior = &mut out_slice[safe_start..safe_end];
        if interior.len() >= DECIMATE_PAR_THRESHOLD {
            interior
                .par_chunks_mut(DECIMATE_CHUNK_OUT)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    decimate_half_interior_chunk(
                        raw,
                        safe_start + chunk_idx * DECIMATE_CHUNK_OUT,
                        chunk,
                        center,
                        coeffs,
                    );
                });
        } else {
            decimate_half_interior_chunk(raw, safe_start, interior, center, coeffs);
        }
    }

    // Trailing boundary samples
    let trail_start = safe_end.max(safe_start).min(n_out);
    for (offset, dst) in out_slice[trail_start..n_out].iter_mut().enumerate() {
        let i = trail_start + offset;
        let c = i * 2;
        let mut sum = center * raw[c];
        for (j, &coeff) in coeffs.iter().enumerate() {
            let k = (2 * j + 1) as isize;
            let il = c as isize - k;
            let ir = c as isize + k;
            let left = if il >= 0 { raw[il as usize] } else { 0.0 };
            let right = if (ir as usize) < n {
                raw[ir as usize]
            } else {
                0.0
            };
            sum += coeff * (left + right);
        }
        *dst = sum;
    }

    out
}

/// The resampler of `resample_rubato` and `StreamResampler`: one filter for both.
pub(super) fn rubato_resampler(orig_sr: u32, target_sr: u32, chunk_size: usize) -> Result<rubato::Fft<f32>> {
    rubato::Fft::new_custom(
        orig_sr as usize,
        target_sr as usize,
        chunk_size,
        1, // sub_chunks
        1, // mono
        rubato::WindowFunction::BlackmanHarris2,
        rubato::FixedSync::Input,
    )
    .map_err(|e| SonaraError::Fft(format!("resampler init: {e}")))
}

const RUBATO_CACHE_CAP: usize = 8;
type RubatoCacheKey = (u32, u32, usize);
type RubatoCacheEntry = (RubatoCacheKey, rubato::Fft<f32>);

thread_local! {
    /// Per-thread cache of reset `rubato::Fft` plans keyed by `(orig_sr, target_sr, chunk_size)`.
    /// Entries are taken out before processing and pushed back only after `reset()`,
    /// so no `RefCell` borrow is ever held during resampling and a panic never leaves
    /// a dirty or borrowed entry behind.
    static RUBATO_CACHE: RefCell<Vec<RubatoCacheEntry>> =
        const { RefCell::new(Vec::new()) };
}

fn take_cached_resampler(orig_sr: u32, target_sr: u32, chunk_size: usize) -> Result<rubato::Fft<f32>> {
    let key = (orig_sr, target_sr, chunk_size);
    let cached = RUBATO_CACHE.with(|cache| {
        let mut entries = cache.borrow_mut();
        entries
            .iter()
            .position(|(k, _)| *k == key)
            .map(|idx| entries.swap_remove(idx).1)
    });
    match cached {
        Some(resampler) => Ok(resampler),
        None => rubato_resampler(orig_sr, target_sr, chunk_size),
    }
}

fn return_cached_resampler(
    orig_sr: u32,
    target_sr: u32,
    chunk_size: usize,
    mut resampler: rubato::Fft<f32>,
) {
    use rubato::Resampler;
    resampler.reset();
    let key = (orig_sr, target_sr, chunk_size);
    RUBATO_CACHE.with(|cache| {
        let mut entries = cache.borrow_mut();
        if entries.len() >= RUBATO_CACHE_CAP {
            entries.remove(0);
        }
        entries.push((key, resampler));
    });
}

/// General resampling using rubato sinc interpolation.
pub(crate) fn resample_rubato(
    y: ArrayView1<Float>,
    orig_sr: u32,
    target_sr: u32,
) -> Result<Array1<Float>> {
    use rubato::audioadapter_buffers::direct::SequentialSlice;
    use rubato::Resampler;

    const CHUNK_SIZE: usize = 1024;
    let mut resampler = take_cached_resampler(orig_sr, target_sr, CHUNK_SIZE)?;

    let input_len = y.len();
    let input_cow = y.as_standard_layout();
    let input_slice = input_cow
        .as_slice()
        .expect("standard layout input is contiguous");
    let input = SequentialSlice::new(input_slice, 1, input_len)
        .map_err(|e| SonaraError::Fft(format!("resampler input buffer: {e}")))?;

    let output_len = resampler.process_all_needed_output_len(input_len);
    let mut output_vec = vec![0.0f32; output_len];
    let mut output = SequentialSlice::new_mut(&mut output_vec, 1, output_len)
        .map_err(|e| SonaraError::Fft(format!("resampler output buffer: {e}")))?;

    let (_nbr_in, nbr_out) = resampler
        .process_all_into_buffer(&input, &mut output, input_len, None)
        .map_err(|e| SonaraError::Fft(format!("resample: {e}")))?;

    return_cached_resampler(orig_sr, target_sr, CHUNK_SIZE, resampler);

    output_vec.truncate(nbr_out);
    Ok(Array1::from_vec(output_vec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::audio::load;
    use approx::assert_abs_diff_eq;
    use ndarray::Array2;
    use std::f32::consts::PI;

    #[test]
    fn test_resample_strided_view_matches_contiguous_copy() {
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tests/fixtures/tagged.flac"
        ));
        let (y, sr) = load(path, 0, true, 0.0, 0.0).unwrap();
        for view in [y.slice(ndarray::s![..;2]), y.slice(ndarray::s![..;-1])] {
            let copy = Array1::from(view.to_vec());
            // 2:1 decimation sliced the view; the same-rate copy must come back standard.
            let half = resample(view, sr, sr / 2).unwrap();
            assert_eq!(half, resample(copy.view(), sr, sr / 2).unwrap());
            let same = resample(view, sr, sr).unwrap();
            assert!(same.as_slice().is_some());
            assert_eq!(same, copy);
        }
    }

    /// rubato before 5.0.1 left its delay in signals of up to two of its blocks.
    #[test]
    fn a_short_signal_keeps_its_time() {
        for (n, from, to) in [
            (300, 48000, 22050),
            (2048, 48000, 22050),
            (2048, 44100, 48000),
        ] {
            let tone = |rate: u32, i: usize| (2.0 * PI * 1000.0 * i as Float / rate as Float).sin();
            let y = Array1::from_shape_fn(n, |i| tone(from, i));
            let z = resample(y.view(), from, to).unwrap();
            for i in z.len() / 4..3 * z.len() / 4 {
                assert_abs_diff_eq!(z[i], tone(to, i), epsilon = 0.1);
            }
        }
    }

    /// rubato before 5.0.1 left one sample behind when it removed the delay from a block of odd length:
    /// number 514 here.
    #[test]
    fn no_sample_stands_out_after_the_delay_is_removed() {
        let y = Array1::from_shape_fn(20_000, |i| (0.02 * i as Float).sin());
        let z = resample(y.view(), 48000, 44100).unwrap();
        for i in 100..1000 {
            assert_abs_diff_eq!(z[i], (z[i - 1] + z[i + 1]) / 2.0, epsilon = 0.001);
        }
    }

    #[test]
    fn test_to_mono_stereo() {
        let stereo =
            Array2::from_shape_vec((2, 4), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let mono = to_mono(stereo.view());
        assert_eq!(mono.len(), 4);
        assert_abs_diff_eq!(mono[0], 3.0, epsilon = 1e-5); // (1+5)/2
        assert_abs_diff_eq!(mono[1], 4.0, epsilon = 1e-5); // (2+6)/2
    }

    #[test]
    fn test_resample_identity() {
        let y = Array1::from_shape_fn(1024, |i| (i as Float * 0.1).sin());
        let resampled = resample(y.view(), 22050, 22050).unwrap();
        assert_eq!(resampled.len(), y.len());
        for i in 0..y.len() {
            assert_abs_diff_eq!(y[i], resampled[i], epsilon = 1e-5);
        }
    }

    #[test]
    fn test_decimate_half_length() {
        // 2:1 decimation should halve the length
        let y = Array1::from_shape_fn(44100, |i| (i as Float * 0.1).sin());
        let decimated = resample(y.view(), 44100, 22050).unwrap();
        assert_eq!(decimated.len(), 22050);
    }

    #[test]
    fn test_decimate_half_low_freq_preserved() {
        // A low-frequency sine (well below Nyquist) should be preserved
        let sr = 44100u32;
        let freq = 440.0;
        let n = sr as usize; // 1 second
        let y = Array1::from_shape_fn(n, |i| (2.0 * PI * freq * i as Float / sr as Float).sin());
        let decimated = resample(y.view(), sr, sr / 2).unwrap();
        // Check RMS is preserved (energy should be similar)
        let rms_orig = (y.mapv(|v| v * v).sum() / y.len() as Float).sqrt();
        let rms_dec = (decimated.mapv(|v| v * v).sum() / decimated.len() as Float).sqrt();
        assert_abs_diff_eq!(rms_orig, rms_dec, epsilon = 0.05);
    }

    #[test]
    fn test_resample_rubato_cache_is_bit_identical() {
        let y1 = Array1::from_shape_fn(8192, |i| (0.03 * i as Float).sin());
        let y2 = Array1::from_shape_fn(12345, |i| (0.07 * i as Float).cos());
        let first = resample_rubato(y1.view(), 48000, 22050).unwrap();
        let _other = resample_rubato(y2.view(), 48000, 22050).unwrap();
        let cached = resample_rubato(y1.view(), 48000, 22050).unwrap();
        assert_eq!(first.len(), cached.len());
        for (&a, &b) in first.iter().zip(cached.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn test_decimate_half_parallel_matches_scalar_reference() {
        // Exceeds DECIMATE_PAR_THRESHOLD (65_536 output samples -> 131_072+ input samples).
        let n = 150_003;
        let y = Array1::from_shape_fn(n, |i| {
            let t = i as Float * 0.017;
            t.sin() + 0.3 * (3.1 * t).cos()
        });
        let got = decimate_half(y.view());
        let (center, coeffs) = half_band_coeffs();
        let raw = y.as_slice().unwrap();
        assert_eq!(got.len(), n / 2);
        for i in 0..got.len() {
            let c = i * 2;
            let mut sum = center * raw[c];
            for (j, &coeff) in coeffs.iter().enumerate() {
                let k = (2 * j + 1) as isize;
                let il = c as isize - k;
                let ir = c as isize + k;
                let left = if il >= 0 { raw[il as usize] } else { 0.0 };
                let right = if (ir as usize) < n { raw[ir as usize] } else { 0.0 };
                sum += coeff * (left + right);
            }
            assert_eq!(got[i].to_bits(), sum.to_bits(), "mismatch at output {i}");
        }
    }

    #[test]
    fn test_to_mono_views_matches_to_mono_bit_for_bit() {
        for n_ch in [1usize, 2, 3, 6, 8] {
            let n_frames = 131;
            let contig = Array2::from_shape_fn((n_ch, n_frames), |(c, i)| {
                if i == 0 {
                    -0.0
                } else {
                    (((i + 1) * (c + 3)) as Float * 0.17).sin() * 0.5
                }
            });
            let mut interleaved = Vec::with_capacity(n_ch * n_frames);
            for i in 0..n_frames {
                for c in 0..n_ch {
                    interleaved.push(contig[[c, i]]);
                }
            }
            let strided = ndarray::ArrayView2::from_shape((n_frames, n_ch), &interleaved)
                .unwrap()
                .reversed_axes();
            let views: Vec<_> = (0..n_ch).map(|c| contig.row(c)).collect();
            let strided_views: Vec<_> = (0..n_ch).map(|c| strided.row(c)).collect();

            let from_views = to_mono_views(&views);
            let from_strided_views = to_mono_views(&strided_views);
            let from_contig = to_mono(contig.view());

            for i in 0..n_frames {
                assert_eq!(from_views[i].to_bits(), from_contig[i].to_bits());
                assert_eq!(from_strided_views[i].to_bits(), from_contig[i].to_bits());
            }
        }
    }
}
