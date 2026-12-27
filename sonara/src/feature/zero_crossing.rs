//! Zero crossings: `zero_crossing_rate` of the whole signal and the per-frame rates behind
//! `zero_crossing_rate_std`. `validated_zero_crossing_rate` is also the input check of the
//! analysis: an empty or non-finite signal is rejected here.

use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Zero-crossing rate of every main-pass frame: crossings among the frame's
/// `frame_length` samples of the centered (zero-padded) signal, divided by
/// `frame_length`. Same sign rule as [`validated_zero_crossing_rate`].
pub(crate) fn frame_zero_crossing_rates(
    padded: &[Float],
    frame_length: usize,
    hop_length: usize,
    n_frames: usize,
) -> Vec<Float> {
    if n_frames == 0 {
        return Vec::new();
    }
    // Common case (e.g. frame_length = 2048, hop_length = 512 -> 4 blocks/frame):
    // count intra-block and boundary crossings in a single linear pass over `padded`
    // (4x fewer memory reads, exact integer arithmetic).
    if hop_length > 0 && frame_length > 0 && frame_length.is_multiple_of(hop_length) {
        let blocks_per_frame = frame_length / hop_length;
        let n_blocks = n_frames + blocks_per_frame - 1;
        let mut block_zc = Vec::with_capacity(n_blocks);
        let mut boundary_zc = Vec::with_capacity(n_blocks.saturating_sub(1));
        for b in 0..n_blocks {
            let start = b * hop_length;
            let slice = &padded[start..start + hop_length];
            let mut count = 0_usize;
            for pair in slice.windows(2) {
                count += usize::from((pair[0] > 0.0) != (pair[1] > 0.0));
            }
            block_zc.push(count);
            if b + 1 < n_blocks {
                let a = slice[hop_length - 1];
                let c = padded[start + hop_length];
                boundary_zc.push(usize::from((a > 0.0) != (c > 0.0)));
            }
        }
        let inv_frame = frame_length as Float;
        return (0..n_frames)
            .map(|t| {
                let mut crossings = 0_usize;
                for k in 0..blocks_per_frame {
                    crossings += block_zc[t + k];
                }
                for k in 0..blocks_per_frame - 1 {
                    crossings += boundary_zc[t + k];
                }
                crossings as Float / inv_frame
            })
            .collect();
    }
    (0..n_frames)
        .map(|t| {
            let start = t * hop_length;
            let crossings = padded[start..start + frame_length]
                .windows(2)
                .filter(|p| (p[0] > 0.0) != (p[1] > 0.0))
                .count();
            crossings as Float / frame_length as Float
        })
        .collect()
}

#[inline]
pub(crate) fn validated_zero_crossing_rate(y: ndarray::ArrayView1<Float>) -> Result<Float> {
    if y.is_empty() {
        return Err(SonaraError::InvalidAudio(
            "signal must contain at least one sample".into(),
        ));
    }
    let mut non_finite = false;
    let mut crossings = 0_usize;
    if let Some(samples) = y.as_slice() {
        for pair in samples.windows(2) {
            non_finite |= !pair[0].is_finite();
            crossings += usize::from((pair[0] > 0.0) != (pair[1] > 0.0));
        }
        non_finite |= !samples[samples.len() - 1].is_finite();
    } else {
        let mut samples = y.iter().copied();
        let mut previous = samples
            .next()
            .expect("public signal validation rejects empty input");
        non_finite |= !previous.is_finite();
        for sample in samples {
            non_finite |= !sample.is_finite();
            crossings += usize::from((previous > 0.0) != (sample > 0.0));
            previous = sample;
        }
    }
    if non_finite {
        let index = y
            .iter()
            .position(|sample| !sample.is_finite())
            .expect("non-finite reduction must identify a sample");
        return Err(SonaraError::InvalidAudio(format!(
            "signal sample at index {index} is not finite"
        )));
    }
    Ok(crossings as Float / y.len() as Float)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::audio;
    use ndarray::Array1;

    #[test]
    fn test_validated_zero_crossing_rate_preserves_existing_semantics() {
        let signals = [
            vec![0.0],
            vec![-1.0, 0.0, 1.0, 0.0, -1.0],
            vec![1.0, -1.0, 1.0, -1.0],
            vec![0.0, 0.0, 0.0, 0.0],
        ];
        for samples in signals {
            let signal = Array1::from_vec(samples);
            let expected = audio::zero_crossings(signal.view(), 0.0)
                .iter()
                .filter(|&&crossing| crossing)
                .count() as Float
                / signal.len() as Float;
            assert_eq!(
                validated_zero_crossing_rate(signal.view()).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn test_frame_zero_crossing_rates() {
        // Alternating sign: every adjacent pair crosses; 3 pairs in a 4-sample frame.
        let alt = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        assert_eq!(frame_zero_crossing_rates(&alt, 4, 2, 3), vec![0.75; 3]);
        assert_eq!(frame_zero_crossing_rates(&[0.5; 8], 4, 2, 3), vec![0.0; 3]);
        // Crossings are counted per frame, not shared across frames.
        let one = [1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0];
        assert_eq!(
            frame_zero_crossing_rates(&one, 4, 2, 3),
            vec![0.0, 0.25, 0.25]
        );
    }
}
