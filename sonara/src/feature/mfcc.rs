//! MFCC of the fused pass: the DCT matrix, the per-coefficient series and its mean
//! (the `mfcc` feature).

use ndarray::Array2;

use crate::types::Float;

/// Number of MFCC coefficients.
pub(crate) const N_MFCC: usize = 13;

/// The orthonormal DCT-II matrix (N_MFCC, n_mels) that turns a log-mel column into its MFCC.
pub(crate) fn mfcc_dct_matrix(n_mels: usize) -> Array2<Float> {
    Array2::from_shape_fn((N_MFCC, n_mels), |(k, m)| {
        let norm = if k == 0 {
            (1.0 / n_mels as Float).sqrt()
        } else {
            (2.0 / n_mels as Float).sqrt()
        };
        norm * (std::f32::consts::PI * k as Float * (2 * m + 1) as Float
            / (2.0 * n_mels as Float))
            .cos()
    })
}

/// The MFCC of every frame through the DCT matrix of [`mfcc_dct_matrix`]: the per-coefficient
/// series (N_MFCC x n_frames, read by the frame statistics) and its mean over the frames.
pub(crate) fn mfcc_series_mean(
    n_frames: usize,
    n_mels: usize,
    dct_matrix: &Array2<Float>,
    s_db: &Array2<Float>,
) -> (Vec<Vec<Float>>, Vec<Float>) {
    // dct_matrix is (N_MFCC, n_mels), s_db is (n_mels, n_frames)
    // Compute MFCC mean = mean over frames of (dct_matrix @ s_db[:, t])
    let mut mfcc_avg = vec![0.0_f32; N_MFCC];
    let mut mfcc_frames: Vec<Vec<Float>> = (0..N_MFCC)
        .map(|_| Vec::with_capacity(n_frames))
        .collect();
    let dct_raw = dct_matrix.as_slice().unwrap();
    for t in 0..n_frames {
        for k in 0..N_MFCC {
            let mut sum = 0.0_f32;
            let row_start = k * n_mels;
            for m in 0..n_mels {
                sum += dct_raw[row_start + m] * s_db[(m, t)];
            }
            mfcc_avg[k] += sum;
            mfcc_frames[k].push(sum);
        }
    }
    for v in mfcc_avg.iter_mut() {
        *v /= n_frames.max(1) as Float;
    }
    (mfcc_frames, mfcc_avg)
}
