//! Source separation and matrix decomposition.
//!
//! HPSS, NMF decomposition, and nearest-neighbor filtering.

use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::error::Result;
use crate::feature::hpss::hpss_median_31_padded;
use crate::types::*;

/// Harmonic-Percussive Source Separation on a spectrogram.
///
/// Applies median filtering along time (harmonic) and frequency (percussive) axes,
/// then uses soft masking to separate the two components.
///
/// `margin` is the separation factor of Driedger, Müller and Disch (ISMIR 2014, section 2) in
/// the soft form of `librosa.decompose.hpss`: each estimate has to exceed the other one times
/// `margin`. At 1 the two parts add up to `s`, above 1 a remainder is left in neither.
///
/// Returns `(harmonic, percussive)` spectrograms.
pub fn hpss(
    s: ArrayView2<Float>,
    kernel_size: usize,
    margin: Float,
    power: Float,
) -> Result<(Array2<Float>, Array2<Float>)> {
    let n_bins = s.nrows();
    let n_frames = s.ncols();

    // Median filter along time (harmonic) and frequency (percussive) axes concurrently.
    let (harmonic_med, percussive_med) = rayon::join(
        || median_filter_2d(s, 1, kernel_size),
        || median_filter_2d(s, kernel_size, 1),
    );

    // Soft masking
    let margin_pow = margin.powf(power);
    let mut harmonic = Array2::<Float>::zeros((n_bins, n_frames));
    let mut percussive = Array2::<Float>::zeros((n_bins, n_frames));
    let s_cow = s.as_standard_layout();
    let s_raw = s_cow.as_slice().expect("standard layout is contiguous");
    let hm_raw = harmonic_med.as_slice().expect("contiguous");
    let pm_raw = percussive_med.as_slice().expect("contiguous");
    let h_raw = harmonic.as_slice_mut().expect("contiguous");
    let p_raw = percussive.as_slice_mut().expect("contiguous");

    if power == 2.0 {
        for ((((&sv, &hm), &pm), h_dst), p_dst) in s_raw
            .iter()
            .zip(hm_raw)
            .zip(pm_raw)
            .zip(h_raw.iter_mut())
            .zip(p_raw.iter_mut())
        {
            let h = hm * hm;
            let p = pm * pm;
            if h > 0.0 {
                *h_dst = sv * h / (h + margin_pow * p);
            }
            if p > 0.0 {
                *p_dst = sv * p / (p + margin_pow * h);
            }
        }
    } else {
        for ((((&sv, &hm), &pm), h_dst), p_dst) in s_raw
            .iter()
            .zip(hm_raw)
            .zip(pm_raw)
            .zip(h_raw.iter_mut())
            .zip(p_raw.iter_mut())
        {
            let h = hm.powf(power);
            let p = pm.powf(power);
            if h > 0.0 {
                *h_dst = sv * h / (h + margin_pow * p);
            }
            if p > 0.0 {
                *p_dst = sv * p / (p + margin_pow * h);
            }
        }
    }

    Ok((harmonic, percussive))
}

/// Non-negative Matrix Factorization.
///
/// Factorizes `V ≈ W @ H` where W ≥ 0, H ≥ 0 using multiplicative updates.
/// Returns `(W, H)` with shapes `(n_bins, n_components)` and `(n_components, n_frames)`.
pub fn decompose_nmf(
    v: ArrayView2<Float>,
    n_components: usize,
    n_iter: usize,
) -> Result<(Array2<Float>, Array2<Float>)> {
    let n_bins = v.nrows();
    let n_frames = v.ncols();

    // Initialize with random values
    let mut rng: u64 = 42;
    let mut next_rand = || -> Float {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as Float / u64::MAX as Float) * 0.1 + 0.01
    };

    let mut w = Array2::from_shape_fn((n_bins, n_components), |_| next_rand());
    let mut h = Array2::from_shape_fn((n_components, n_frames), |_| next_rand());

    let eps = 1e-10;

    for _ in 0..n_iter {
        // Update H: H *= (W^T @ V) / (W^T @ W @ H + eps)
        let wt_v = w.t().dot(&v);
        let wt_w_h = w.t().dot(&w).dot(&h);
        for ((hv, &num), &den) in h
            .as_slice_mut()
            .expect("contiguous")
            .iter_mut()
            .zip(wt_v.as_slice().expect("contiguous"))
            .zip(wt_w_h.as_slice().expect("contiguous"))
        {
            *hv *= num / (den + eps);
        }

        // Update W: W *= (V @ H^T) / (W @ (H @ H^T) + eps)
        // Parenthesizing `H @ H^T` first computes a (K, K) Gram matrix instead of
        // materializing a full (n_bins, n_frames) product.
        let v_ht = v.dot(&h.t());
        let h_ht = h.dot(&h.t());
        let w_h_ht = w.dot(&h_ht);
        for ((wv, &num), &den) in w
            .as_slice_mut()
            .expect("contiguous")
            .iter_mut()
            .zip(v_ht.as_slice().expect("contiguous"))
            .zip(w_h_ht.as_slice().expect("contiguous"))
        {
            *wv *= num / (den + eps);
        }
    }

    Ok((w, h))
}

/// Nearest-neighbor filtering.
///
/// Smooths a spectrogram by replacing each point with the average of its k nearest neighbors.
pub fn nn_filter(s: ArrayView2<Float>, k: usize, metric: &str) -> Result<Array2<Float>> {
    let n_bins = s.nrows();
    let n_frames = s.ncols();
    if n_bins == 0 || n_frames == 0 {
        return Ok(Array2::zeros((n_bins, n_frames)));
    }

    // Transpose into contiguous (n_frames, n_bins) in f64 so Gram matrix `X @ X^T`
    // uses BLAS-like dgemm with full precision for squared-distance cancellation.
    let mut cols_f64 = Array2::<f64>::zeros((n_frames, n_bins));
    let mut norm_sq = vec![0.0_f64; n_frames];
    let mut norms = vec![0.0_f64; n_frames];
    {
        let c_raw = cols_f64.as_slice_mut().expect("contiguous");
        for i in 0..n_bins {
            for t in 0..n_frames {
                let v = s[(i, t)] as f64;
                c_raw[t * n_bins + i] = v;
                norm_sq[t] += v * v;
            }
        }
        for t in 0..n_frames {
            norms[t] = norm_sq[t].sqrt();
        }
    }

    let gram = cols_f64.dot(&cols_f64.t());
    let gram_raw = gram.as_slice().expect("contiguous");
    let is_cosine = metric == "cosine";
    let k_actual = k.min(n_frames.saturating_sub(1));

    // Find k nearest neighbors for every frame in parallel using O(T) selection.
    let neighbor_lists: Vec<Vec<usize>> = (0..n_frames)
        .into_par_iter()
        .map_init(
            || Vec::<(usize, Float)>::with_capacity(n_frames.saturating_sub(1)),
            |distances, t| {
                distances.clear();
                let row = &gram_raw[t * n_frames..(t + 1) * n_frames];
                let n1 = norms[t];
                let ns1 = norm_sq[t];
                for t2 in 0..n_frames {
                    if t2 == t {
                        continue;
                    }
                    let dist = if is_cosine {
                        (1.0 - row[t2] / (n1 * norms[t2] + 1e-10)) as Float
                    } else {
                        (ns1 + norm_sq[t2] - 2.0 * row[t2]).max(0.0).sqrt() as Float
                    };
                    distances.push((t2, dist));
                }
                if k_actual > 0 && k_actual < distances.len() {
                    distances.select_nth_unstable_by(k_actual, |a, b| a.1.total_cmp(&b.1));
                }
                distances[..k_actual].iter().map(|&(idx, _)| idx).collect()
            },
        )
        .collect();

    // Average each frame with its k nearest neighbors (contiguous row-major output).
    let s_cow = s.as_standard_layout();
    let s_raw = s_cow.as_slice().expect("contiguous");
    let mut result = Array2::<Float>::zeros((n_bins, n_frames));
    let res_raw = result.as_slice_mut().expect("contiguous");
    let denom = (k_actual + 1) as Float;

    res_raw
        .par_chunks_mut(n_frames)
        .enumerate()
        .for_each(|(i, out_row)| {
            let s_row = &s_raw[i * n_frames..(i + 1) * n_frames];
            for (t, dst) in out_row.iter_mut().enumerate() {
                let mut sum = s_row[t];
                for &nn in &neighbor_lists[t] {
                    sum += s_row[nn];
                }
                *dst = sum / denom;
            }
        });

    Ok(result)
}

#[inline]
fn sorted_insert(win: &mut Vec<Float>, val: Float) {
    let pos = win.partition_point(|w| w.total_cmp(&val).is_lt());
    win.insert(pos, val);
}

#[inline]
fn sorted_remove(win: &mut Vec<Float>, val: Float) {
    let pos = win.partition_point(|w| w.total_cmp(&val).is_lt());
    debug_assert!(win[pos].to_bits() == val.to_bits());
    win.remove(pos);
}

#[inline]
fn sorted_replace(win: &mut [Float], old: Float, new: Float) {
    let from = win.partition_point(|w| w.total_cmp(&old).is_lt());
    debug_assert!(win[from].to_bits() == old.to_bits());
    let to = win.partition_point(|w| w.total_cmp(&new).is_lt());
    if to > from {
        win.copy_within(from + 1..to, from);
        win[to - 1] = new;
    } else {
        win.copy_within(to..from, to + 1);
        win[to] = new;
    }
}

/// 1D median filter with truncated boundary windows (`[max(0, j-half) .. min(n, j+half+1)]`,
/// picking `sorted[len / 2]`). Uses the branch-free `HPSS_MIDDLE` sorting network over the
/// interior when `size == 31` and all values are ordered non-negative floats.
fn median_filter_1d_truncated(
    src: &[Float],
    size: usize,
    dst: &mut [Float],
    win: &mut Vec<Float>,
    split0: &mut Vec<Float>,
    split1: &mut Vec<Float>,
) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let half = size / 2;
    if size == 31
        && n >= 31
        && src
            .iter()
            .all(|v| v.to_bits() <= Float::INFINITY.to_bits())
    {
        // Left boundary: j in 0..15 (growing truncated window).
        win.clear();
        win.extend_from_slice(&src[..half + 1]);
        win.sort_unstable_by(Float::total_cmp);
        dst[0] = win[win.len() / 2];
        for j in 1..half {
            sorted_insert(win, src[j + half]);
            dst[j] = win[win.len() / 2];
        }
        // Interior: j in 15..n-15 has exact full 31-element window `src[j-15..=j+15]`.
        hpss_median_31_padded(src, &mut dst[half..n - half], split0, split1);
        // Right boundary: j in n-15..n (shrinking truncated window).
        let r_start = n - half;
        win.clear();
        win.extend_from_slice(&src[r_start - half..n]);
        win.sort_unstable_by(Float::total_cmp);
        dst[r_start] = win[win.len() / 2];
        for j in (r_start + 1)..n {
            sorted_remove(win, src[j - half - 1]);
            dst[j] = win[win.len() / 2];
        }
        return;
    }

    // Generic sliding sorted window (O(N * size) instead of O(N * size log size), zero allocs).
    let init_hi = (half + 1).min(n);
    win.clear();
    win.extend_from_slice(&src[..init_hi]);
    win.sort_unstable_by(Float::total_cmp);
    dst[0] = win[win.len() / 2];
    let mut lo = 0usize;
    let mut hi = init_hi;
    for (j, slot) in dst.iter_mut().enumerate().skip(1) {
        let new_lo = j.saturating_sub(half);
        let new_hi = (j + half + 1).min(n);
        if new_lo > lo && new_hi > hi {
            sorted_replace(win, src[lo], src[hi]);
        } else if new_lo > lo {
            sorted_remove(win, src[lo]);
        } else if new_hi > hi {
            sorted_insert(win, src[hi]);
        }
        lo = new_lo;
        hi = new_hi;
        *slot = win[win.len() / 2];
    }
}

/// 2D median filter (separable: row-wise then column-wise, or single-axis).
fn median_filter_2d(s: ArrayView2<Float>, row_size: usize, col_size: usize) -> Array2<Float> {
    let n_rows = s.nrows();
    let n_cols = s.ncols();
    let mut result = s.as_standard_layout().into_owned();

    // Filter along columns (time axis) if col_size > 1
    if col_size > 1 && n_cols > 0 {
        let src_raw = result.as_slice().expect("contiguous");
        let mut temp = Array2::<Float>::zeros((n_rows, n_cols));
        let dst_raw = temp.as_slice_mut().expect("contiguous");
        dst_raw
            .par_chunks_mut(n_cols)
            .enumerate()
            .for_each_init(
                || (Vec::with_capacity(col_size), Vec::new(), Vec::new()),
                |(win, s0, s1), (i, out_row)| {
                    let in_row = &src_raw[i * n_cols..(i + 1) * n_cols];
                    median_filter_1d_truncated(in_row, col_size, out_row, win, s0, s1);
                },
            );
        result = temp;
    }

    // Filter along rows (frequency axis) if row_size > 1
    if row_size > 1 && n_rows > 0 {
        const COL_TILE: usize = 16;
        let src_raw = result.as_slice().expect("contiguous");
        let n_tiles = n_cols.div_ceil(COL_TILE);

        // Compute tiles of 16 columns in parallel (contiguous 64-byte cache-line reads).
        let tile_outputs: Vec<Vec<Float>> = (0..n_tiles)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![[0.0 as Float; COL_TILE]; n_rows],
                        vec![0.0 as Float; n_rows],
                        vec![0.0 as Float; n_rows],
                        Vec::with_capacity(row_size),
                        Vec::new(),
                        Vec::new(),
                    )
                },
                |(tile_in, col_in, col_out, win, s0, s1), tile_idx| {
                    let j0 = tile_idx * COL_TILE;
                    let nj = (n_cols - j0).min(COL_TILE);
                    for i in 0..n_rows {
                        tile_in[i][..nj].copy_from_slice(&src_raw[i * n_cols + j0..i * n_cols + j0 + nj]);
                    }
                    let mut out_block = vec![0.0 as Float; n_rows * nj];
                    for dj in 0..nj {
                        for i in 0..n_rows {
                            col_in[i] = tile_in[i][dj];
                        }
                        median_filter_1d_truncated(col_in, row_size, col_out, win, s0, s1);
                        for i in 0..n_rows {
                            out_block[i * nj + dj] = col_out[i];
                        }
                    }
                    out_block
                },
            )
            .collect();

        let mut temp = Array2::<Float>::zeros((n_rows, n_cols));
        let dst_raw = temp.as_slice_mut().expect("contiguous");
        for (tile_idx, block) in tile_outputs.iter().enumerate() {
            let j0 = tile_idx * COL_TILE;
            let nj = (n_cols - j0).min(COL_TILE);
            for i in 0..n_rows {
                dst_raw[i * n_cols + j0..i * n_cols + j0 + nj]
                    .copy_from_slice(&block[i * nj..(i + 1) * nj]);
            }
        }
        result = temp;
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hpss_shape() {
        let s = Array2::from_shape_fn((128, 50), |(i, j)| (i + j) as Float * 0.01);
        let (h, p) = hpss(s.view(), 31, 1.0, 2.0).unwrap();
        assert_eq!(h.shape(), s.shape());
        assert_eq!(p.shape(), s.shape());
    }

    #[test]
    fn test_hpss_energy_conservation() {
        let s = Array2::from_shape_fn((64, 30), |(i, j)| {
            ((i * j) as Float * 0.1).sin().abs() + 0.01
        });
        let (h, p) = hpss(s.view(), 11, 1.0, 2.0).unwrap();
        // h + p should approximately equal s
        for i in 0..s.nrows() {
            for j in 0..s.ncols() {
                let sum = h[(i, j)] + p[(i, j)];
                assert!(
                    (sum - s[(i, j)]).abs() < s[(i, j)] * 0.5 + 0.01,
                    "h+p should be close to s at ({i},{j})"
                );
            }
        }
    }

    #[test]
    fn a_larger_margin_leaves_a_remainder() {
        let s = Array2::from_shape_fn((40, 60), |(i, j)| ((i * 7 + j * 13) % 17) as Float + 1.0);
        let sums = [1.0, 8.0].map(|margin| {
            let (h, p) = hpss(s.view(), 5, margin, 2.0).unwrap();
            (h.sum(), p.sum())
        });
        assert!((sums[0].0 + sums[0].1 - s.sum()).abs() < 1e-3 * s.sum());
        assert!(sums[1].0 < sums[0].0 && sums[1].1 < sums[0].1, "{sums:?}");
    }

    #[test]
    fn test_decompose_nmf_nonneg() {
        let v = Array2::from_shape_fn((20, 10), |(i, j)| (i + j + 1) as Float * 0.1);
        let (w, h) = decompose_nmf(v.view(), 4, 50).unwrap();
        assert_eq!(w.shape(), &[20, 4]);
        assert_eq!(h.shape(), &[4, 10]);
        for &val in w.iter() {
            assert!(val >= 0.0);
        }
        for &val in h.iter() {
            assert!(val >= 0.0);
        }
    }

    #[test]
    fn test_decompose_nmf_reconstruction() {
        let v = Array2::from_shape_fn((20, 10), |(i, j)| (i + j + 1) as Float * 0.1);
        let (w, h) = decompose_nmf(v.view(), 4, 100).unwrap();
        let recon = w.dot(&h);
        let error: Float = (&v - &recon).mapv(|x| x.powi(2)).sum();
        let energy: Float = v.mapv(|x| x.powi(2)).sum();
        assert!(
            error / energy < 0.5,
            "reconstruction error too high: {}",
            error / energy
        );
    }

    #[test]
    fn test_nn_filter_shape() {
        let s = Array2::from_shape_fn((32, 20), |(i, j)| (i + j) as Float * 0.01);
        let filtered = nn_filter(s.view(), 3, "euclidean").unwrap();
        assert_eq!(filtered.shape(), s.shape());
    }
}
