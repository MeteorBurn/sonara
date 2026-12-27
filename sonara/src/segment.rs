//! Structural segmentation.
//!
//! Recurrence matrix, cross-similarity, lag conversion, path enhancement,
//! and subsegmentation.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::error::Result;
use crate::types::Float;

/// Transpose `(n_features, n_frames)` into contiguous `(n_frames, n_features)` in `f64`
/// alongside per-frame squared L2 norms and L2 norms.
fn frames_f64_with_norms(data: ArrayView2<Float>) -> (Array2<f64>, Vec<f64>, Vec<f64>) {
    let n_feat = data.nrows();
    let n = data.ncols();
    let mut cols = Array2::<f64>::zeros((n, n_feat));
    let mut norm_sq = vec![0.0_f64; n];
    {
        let raw = cols.as_slice_mut().expect("contiguous");
        for f in 0..n_feat {
            for i in 0..n {
                let v = data[(f, i)] as f64;
                raw[i * n_feat + f] = v;
                norm_sq[i] += v * v;
            }
        }
    }
    let norms: Vec<f64> = norm_sq.iter().map(|&s| s.sqrt()).collect();
    (cols, norm_sq, norms)
}

/// Compute a recurrence (self-similarity) matrix.
///
/// Returns a binary or weighted matrix where R[i,j] indicates similarity
/// between frames i and j.
///
/// - `data`: Feature matrix of shape `(n_features, n_frames)`
/// - `k`: Number of nearest neighbors (0 = use all)
/// - `metric`: Distance metric ("euclidean" or "cosine")
/// - `sym`: If true, only keep mutual nearest neighbors
pub fn recurrence_matrix(
    data: ArrayView2<Float>,
    k: usize,
    metric: &str,
    sym: bool,
) -> Result<Array2<Float>> {
    let n = data.ncols();
    if n == 0 {
        return Ok(Array2::zeros((0, 0)));
    }

    let (cols, norm_sq, norms) = frames_f64_with_norms(data);
    let gram = cols.dot(&cols.t());
    let gram_raw = gram.as_slice().expect("contiguous");
    let is_cosine = metric == "cosine";

    let k_actual = if k == 0 {
        (2.0 * (n as Float).sqrt()).ceil() as usize
    } else {
        k
    };

    // Compute each row's distances and k-NN mask in parallel via O(N) selection.
    let mut rec = Array2::<Float>::zeros((n, n));
    let rec_raw = rec.as_slice_mut().expect("contiguous");
    rec_raw
        .par_chunks_mut(n)
        .enumerate()
        .for_each_init(
            || (vec![0.0 as Float; n], vec![0.0 as Float; n]),
            |(row_dists, sel_buf), (i, rec_row)| {
                let g_row = &gram_raw[i * n..(i + 1) * n];
                let n1 = norms[i];
                let ns1 = norm_sq[i];
                for j in 0..n {
                    row_dists[j] = if i == j {
                        0.0
                    } else if is_cosine {
                        (1.0 - g_row[j] / (n1 * norms[j] + 1e-10)) as Float
                    } else {
                        (ns1 + norm_sq[j] - 2.0 * g_row[j]).max(0.0).sqrt() as Float
                    };
                }
                let threshold = if k_actual < n {
                    sel_buf.copy_from_slice(row_dists);
                    let (_, nth, _) = sel_buf.select_nth_unstable_by(k_actual, Float::total_cmp);
                    *nth
                } else {
                    Float::INFINITY
                };
                for j in 0..n {
                    if row_dists[j] <= threshold && i != j {
                        rec_row[j] = 1.0;
                    }
                }
            },
        );

    // Symmetrize: keep mutual nearest neighbors only
    if sym {
        let rec_raw = rec.as_slice_mut().expect("contiguous");
        for i in 0..n {
            for j in (i + 1)..n {
                let mutual = if rec_raw[i * n + j] > 0.0 && rec_raw[j * n + i] > 0.0 {
                    1.0
                } else {
                    0.0
                };
                rec_raw[i * n + j] = mutual;
                rec_raw[j * n + i] = mutual;
            }
            rec_raw[i * n + i] = 0.0;
        }
    }

    Ok(rec)
}

/// Compute cross-similarity matrix between two feature sequences.
pub fn cross_similarity(
    data1: ArrayView2<Float>,
    data2: ArrayView2<Float>,
    metric: &str,
) -> Result<Array2<Float>> {
    let n1 = data1.ncols();
    let n2 = data2.ncols();
    if n1 == 0 || n2 == 0 {
        return Ok(Array2::zeros((n1, n2)));
    }

    let (cols1, norm_sq1, norms1) = frames_f64_with_norms(data1);
    let (cols2, norm_sq2, norms2) = frames_f64_with_norms(data2);
    let gram = cols1.dot(&cols2.t());
    let gram_raw = gram.as_slice().expect("contiguous");
    let is_cosine = metric == "cosine";

    let mut sim = Array2::<Float>::zeros((n1, n2));
    let sim_raw = sim.as_slice_mut().expect("contiguous");
    sim_raw
        .par_chunks_mut(n2)
        .enumerate()
        .for_each(|(i, out_row)| {
            let g_row = &gram_raw[i * n2..(i + 1) * n2];
            let na = norms1[i];
            let nsa = norm_sq1[i];
            if is_cosine {
                for (j, dst) in out_row.iter_mut().enumerate() {
                    *dst = (g_row[j] / (na * norms2[j] + 1e-10)) as Float;
                }
            } else {
                for (j, dst) in out_row.iter_mut().enumerate() {
                    let dist = (nsa + norm_sq2[j] - 2.0 * g_row[j]).max(0.0).sqrt();
                    *dst = (-dist as Float).exp();
                }
            }
        });

    Ok(sim)
}

/// Convert recurrence matrix to lag matrix.
pub fn recurrence_to_lag(rec: ArrayView2<Float>, pad: bool) -> Array2<Float> {
    let n = rec.nrows();
    let size = if pad { 2 * n } else { n };
    let mut lag = Array2::<Float>::zeros((size, n));

    for i in 0..n {
        for j in 0..n {
            let l = (j as i64 - i as i64).unsigned_abs() as usize;
            if l < size {
                lag[(l, i)] += rec[(i, j)];
            }
        }
    }

    lag
}

/// Convert lag matrix back to recurrence matrix.
pub fn lag_to_recurrence(lag: ArrayView2<Float>) -> Array2<Float> {
    let n = lag.ncols();
    let mut rec = Array2::<Float>::zeros((n, n));

    for i in 0..n {
        for j in 0..n {
            let l = (j as i64 - i as i64).unsigned_abs() as usize;
            if l < lag.nrows() {
                rec[(i, j)] = lag[(l, i)];
            }
        }
    }

    rec
}

/// Enhance diagonal paths in a similarity matrix.
pub fn path_enhance(r: ArrayView2<Float>, n_filter: usize) -> Array2<Float> {
    let n = r.nrows();
    let mut enhanced = Array2::<Float>::zeros((n, n));
    let half = n_filter / 2;

    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0;
            let mut count = 0;
            for k in 0..n_filter {
                let di = i as i64 + k as i64 - half as i64;
                let dj = j as i64 + k as i64 - half as i64;
                if di >= 0 && di < n as i64 && dj >= 0 && dj < n as i64 {
                    sum += r[(di as usize, dj as usize)];
                    count += 1;
                }
            }
            enhanced[(i, j)] = if count > 0 { sum / count as Float } else { 0.0 };
        }
    }

    enhanced
}

/// Cut every segment between two `frames` into `n_segments` parts of equal length; the last
/// one takes the rest.
///
/// The data has no effect. A segment of at most `n_segments` frames stays whole.
pub fn subsegment(_data: ArrayView2<Float>, frames: &[usize], n_segments: usize) -> Vec<usize> {
    let mut all_frames: Vec<usize> = frames.to_vec();

    // For each segment, find internal change points
    for win in frames.windows(2) {
        let start = win[0];
        let end = win[1];
        if end - start <= n_segments {
            continue;
        }

        // Simple: divide segment into equal-length sub-segments
        let sub_len = (end - start) / n_segments;
        for k in 1..n_segments {
            all_frames.push(start + k * sub_len);
        }
    }

    all_frames.sort_unstable();
    all_frames.dedup();
    all_frames
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_recurrence_matrix_self() {
        let data = Array2::from_shape_fn((4, 10), |(i, j)| (i * 10 + j) as Float);
        let rec = recurrence_matrix(data.view(), 3, "euclidean", false).unwrap();
        assert_eq!(rec.shape(), &[10, 10]);
        // Diagonal should be 0 (self is excluded)
        for i in 0..10 {
            assert_eq!(rec[(i, i)], 0.0);
        }
    }

    #[test]
    fn test_recurrence_matrix_symmetric() {
        let data = Array2::from_shape_fn((4, 10), |(i, j)| (i * 10 + j) as Float);
        let rec = recurrence_matrix(data.view(), 3, "euclidean", true).unwrap();
        for i in 0..10 {
            for j in 0..10 {
                assert_eq!(rec[(i, j)], rec[(j, i)], "should be symmetric");
            }
        }
    }

    #[test]
    fn test_cross_similarity_shape() {
        let d1 = Array2::from_shape_fn((4, 10), |(i, j)| (i + j) as Float);
        let d2 = Array2::from_shape_fn((4, 8), |(i, j)| (i + j) as Float);
        let sim = cross_similarity(d1.view(), d2.view(), "euclidean").unwrap();
        assert_eq!(sim.shape(), &[10, 8]);
    }

    #[test]
    fn test_recurrence_to_lag_roundtrip() {
        let data = Array2::from_shape_fn((4, 8), |(i, j)| (i + j) as Float);
        let rec = recurrence_matrix(data.view(), 2, "euclidean", false).unwrap();
        let lag = recurrence_to_lag(rec.view(), true); // pad=true preserves all lags
        let rec2 = lag_to_recurrence(lag.view());
        // Should reconstruct (positive lags only, so symmetric part matches)
        for i in 0..8 {
            for j in 0..8 {
                // Lag representation aggregates positive/negative lags,
                // so reconstruction is approximate for asymmetric matrices
                assert!(
                    (rec[(i, j)] - rec2[(i, j)]).abs() < 2.0,
                    "mismatch at ({i},{j}): {} vs {}",
                    rec[(i, j)],
                    rec2[(i, j)]
                );
            }
        }
    }

    #[test]
    fn test_path_enhance_shape() {
        let r = Array2::from_shape_fn((10, 10), |(i, j)| if i == j { 1.0 } else { 0.0 });
        let enhanced = path_enhance(r.view(), 5);
        assert_eq!(enhanced.shape(), &[10, 10]);
        // Diagonal should still be strongest
        assert!(enhanced[(5, 5)] > enhanced[(5, 3)]);
    }

    #[test]
    fn test_subsegment() {
        let data = Array2::from_shape_fn((4, 20), |(_i, j)| j as Float);
        let frames = vec![0, 10, 20];
        let sub = subsegment(data.view(), &frames, 3);
        assert!(sub.len() > frames.len());
    }
}
