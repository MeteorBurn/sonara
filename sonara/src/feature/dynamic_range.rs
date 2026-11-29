//! Dynamic range of the per-frame RMS, in dB (the `dynamic_range` feature).

use ndarray::Array1;

use crate::types::Float;

pub(crate) fn dynamic_range_db(rms_frames: &Array1<Float>) -> Float {
    let rms_nonzero: Vec<Float> = rms_frames.iter().copied().filter(|&v| v > 1e-10).collect();
    if rms_nonzero.len() > 10 {
        let mut sorted = rms_nonzero.clone();
        sorted.sort_by(Float::total_cmp);
        let p5 = sorted[sorted.len() * 5 / 100];
        let p95 = sorted[sorted.len() * 95 / 100];
        if p5 > 0.0 {
            20.0 * (p95 / p5).log10()
        } else {
            0.0
        }
    } else {
        0.0
    }
}
