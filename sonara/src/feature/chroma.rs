//! Chroma of the fused pass: the projection of one frame onto the chroma filterbank, the
//! per-frame normalization, the per-class series and its mean (the `chroma` feature).

use ndarray::Array2;

use crate::types::Float;

/// Raw chroma of one frame: the power spectrum projected onto the sparse chroma filterbank
/// (`filters::sparse_rows` of `filters::chroma`), or onto the same weights stored bin by bin
/// where `chroma_by_bin` has them. Both add the bins of a class in ascending order.
pub(crate) fn frame_chroma(
    chroma_by_bin: Option<&(usize, Vec<[Float; 12]>)>,
    sparse_chroma: &[(usize, Vec<Float>)],
    power_col: &[Float],
) -> [Float; 12] {
    let mut chroma_col = [0.0_f32; 12];
    if let Some((sb, bins)) = chroma_by_bin {
        for (weights, &p) in bins.iter().zip(&power_col[*sb..sb + bins.len()]) {
            for (sum, &w) in chroma_col.iter_mut().zip(weights) {
                *sum += w * p;
            }
        }
        return chroma_col;
    }
    for (c, (sb, weights)) in sparse_chroma.iter().enumerate() {
        let mut sum = 0.0;
        for (k, &w) in weights.iter().enumerate() {
            sum += w * power_col[sb + k];
        }
        chroma_col[c] = sum;
    }
    chroma_col
}

/// Chroma per frame, L-inf normalized: the per-class series (12 x n_frames, read by the frame
/// statistics) and its mean over the frames. `chroma_raw` holds [`frame_chroma`] of every
/// frame; `n_frames` is at least one.
pub(crate) fn chroma_series_mean(
    n_frames: usize,
    chroma_raw: &Array2<Float>,
) -> (Vec<Vec<Float>>, Vec<Float>) {
    let mut chroma_avg = vec![0.0_f32; 12];
    let mut chroma_frames: Vec<Vec<Float>> =
        (0..12).map(|_| Vec::with_capacity(n_frames)).collect();
    for t in 0..n_frames {
        let mut frame_chroma = [0.0_f32; 12];
        for c in 0..12 {
            frame_chroma[c] = chroma_raw[(c, t)];
        }
        // L-inf normalize per frame
        let max_val = frame_chroma.iter().copied().fold(0.0_f32, Float::max);
        if max_val > 0.0 {
            for v in frame_chroma.iter_mut() {
                *v /= max_val;
            }
        }
        for (i, &v) in frame_chroma.iter().enumerate() {
            chroma_avg[i] += v;
            chroma_frames[i].push(v);
        }
    }
    for v in chroma_avg.iter_mut() {
        *v /= n_frames as Float;
    }
    (chroma_frames, chroma_avg)
}
