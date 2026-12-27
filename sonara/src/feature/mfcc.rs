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
    // dct_matrix is (N_MFCC, n_mels), s_db is (n_mels, n_frames).
    // Tile 64 frames at a time into a small column-major L1 buffer so each
    // DCT dot product reads contiguous mel columns in exact `m = 0..n_mels` order
    // and accumulates `mfcc_avg` in exact `t = 0..n_frames` order.
    const FRAME_TILE: usize = 64;
    let mut mfcc_avg = vec![0.0_f32; N_MFCC];
    let mut mfcc_frames: Vec<Vec<Float>> = (0..N_MFCC)
        .map(|_| Vec::with_capacity(n_frames))
        .collect();
    let dct_raw = dct_matrix.as_slice().expect("dct_matrix is contiguous");
    let s_db_raw = s_db.as_slice();
    let mut col_buf = vec![0.0_f32; FRAME_TILE * n_mels];

    let mut t0 = 0;
    while t0 < n_frames {
        let tile_len = (n_frames - t0).min(FRAME_TILE);
        if let Some(raw) = s_db_raw {
            for m in 0..n_mels {
                let row = &raw[m * n_frames + t0..m * n_frames + t0 + tile_len];
                for (dt, &v) in row.iter().enumerate() {
                    col_buf[dt * n_mels + m] = v;
                }
            }
        } else {
            for m in 0..n_mels {
                for dt in 0..tile_len {
                    col_buf[dt * n_mels + m] = s_db[(m, t0 + dt)];
                }
            }
        }
        for dt in 0..tile_len {
            let col = &col_buf[dt * n_mels..(dt + 1) * n_mels];
            for k in 0..N_MFCC {
                let dct_row = &dct_raw[k * n_mels..(k + 1) * n_mels];
                let mut sum = 0.0_f32;
                for (&w, &v) in dct_row.iter().zip(col) {
                    sum += w * v;
                }
                mfcc_avg[k] += sum;
                mfcc_frames[k].push(sum);
            }
        }
        t0 += tile_len;
    }
    for v in mfcc_avg.iter_mut() {
        *v /= n_frames.max(1) as Float;
    }
    (mfcc_frames, mfcc_avg)
}
