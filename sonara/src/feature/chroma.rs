//! Chroma of the fused pass: per-frame normalization, the per-class series and its mean
//! (the `chroma` feature).

use ndarray::Array2;

use crate::types::Float;

/// Chroma per frame, L-inf normalized: the per-class series (12 x n_frames, read by the frame
/// statistics) and its mean over the frames. Empty and `None` unless `extended` and there is
/// at least one frame. The raw chroma of a frame is the projection onto the sparse chroma
/// filterbank in `analyze/frame_pass.rs`.
pub(crate) fn chroma_series_mean(
    extended: bool,
    n_frames: usize,
    chroma_raw: &Array2<Float>,
) -> (Vec<Vec<Float>>, Option<Vec<Float>>) {
    let mut chroma_frames: Vec<Vec<Float>> = Vec::new();
    let chroma_mean = if extended && n_frames > 0 {
        let mut chroma_avg = vec![0.0_f32; 12];
        chroma_frames = (0..12).map(|_| Vec::with_capacity(n_frames)).collect();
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
        Some(chroma_avg)
    } else {
        None
    };
    (chroma_frames, chroma_mean)
}
