//! Structural segmentation and self-similarity matrix analysis.
//!
//! Checkerboard diagonal convolution and Foote novelty, greedy temporally constrained
//! 1-D Ward agglomerative clustering and data-driven subsegmentation, recurrence and
//! cross-similarity matrices with self-tuning affinity bandwidths, exact time-lag
//! conversion and filtering, and multi-angle path enhancement.
//!
//! Standalone toolbox functions; not called by `sonara::analyze`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use ndarray::linalg::general_mat_mul;
use ndarray::{s, Array1, Array2, ArrayView2};
use rayon::prelude::*;

use crate::error::{Result, SonaraError};
use crate::filters;
use crate::types::{Float, WindowSpec};
use crate::util::utils;

// ============================================================
// Public configuration enums
// ============================================================

/// Convolution output sizing mode for [`diagonal_convolve`] and [`recurrence_novelty`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvolveMode {
    /// Full 2-D convolution diagonal (`n + m - 1`).
    Full,
    /// Valid overlap only (empty if kernel exceeds matrix along either axis).
    Valid,
    /// Same size as the input matrix diagonal (centered with shift `(m - 1) / 2`).
    Same,
}

/// Boundary extension mode for [`diagonal_convolve`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryMode {
    /// Pad outside entries with a constant value (default `0.0`).
    Fill(Float),
    /// Mirror with edge sample repeated (`scipy.signal.convolve2d(boundary='symm')`).
    Symm,
    /// Periodic wrap-around (`scipy.signal.convolve2d(boundary='wrap')`).
    Wrap,
}

/// Pairwise frame distance metric for [`recurrence_matrix`] and [`cross_similarity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceMetric {
    /// Euclidean (L2) distance.
    Euclidean,
    /// Squared Euclidean distance (yields exact Zelnik-Manor & Perona 2004 with [`BandwidthMode::GMeanK`]).
    SqEuclidean,
    /// Cosine distance `1 - cos(u, v)` clamped to `[0, 2]`. A zero vector has distance `1.0` to any
    /// other and `0.0` to another zero vector.
    Cosine,
}

/// Output representation of [`recurrence_matrix`] and [`cross_similarity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecurrenceMode {
    /// Binary `0.0` / `1.0` link matrix.
    Connectivity,
    /// Distance value at linked cells, `0.0` elsewhere (note: dense `0.0` cannot distinguish
    /// unlinked cells from zero-distance links).
    Distance,
    /// Exponential affinity `exp(-d / B)` at linked cells (`1.0` for linked `d == 0.0`), `0.0` elsewhere.
    Affinity,
}

/// Adaptive or fixed bandwidth rule for [`RecurrenceMode::Affinity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BandwidthMode {
    /// Fixed positive bandwidth scalar.
    Scalar(Float),
    /// Global median of k-th neighbor distances `s_i` across frames with links (default).
    MedKScalar,
    /// Pairwise arithmetic mean `(s_i + s_j) / 2`.
    MeanK,
    /// Pairwise geometric mean `sqrt(s_i * s_j)` (exact Zelnik-Manor & Perona with `SqEuclidean`).
    GMeanK,
    /// Pairwise arithmetic mean of mean k-NN distances `(a_i + a_j) / 2`.
    MeanKAvg,
    /// Pairwise geometric mean of mean k-NN distances `sqrt(a_i * a_j)`.
    GMeanKAvg,
    /// `(a_i + a_j + d(i, j)) / 3`.
    MeanKAvgAndPair,
}

// ============================================================
// Checkerboard diagonal convolution & Foote novelty
// ============================================================

/// Mirror index `idx` into `0..len` WITH edge sample repeated (`symm` / `ndimage.reflect`).
#[inline]
fn symm_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * len) as isize;
    let r = idx.rem_euclid(period) as usize;
    if r < len {
        r
    } else {
        2 * len - 1 - r
    }
}

/// Evaluate 2-D convolution strictly along diagonal `k` without allocating an `N × N` output
/// (Foote 2000; FMP 4.4.1; librosa `segment.diagonal_convolve`).
///
/// Computes `(x * kernel)` along diagonal `k` (`k == 0` main diagonal, `k > 0` superdiagonal,
/// `k < 0` subdiagonal) using `f64` accumulation. Under [`ConvolveMode::Valid`], if `kernel`
/// is larger than `x` along either axis, returns an empty 1-D array rather than swapping inputs.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `x` or `kernel` is empty or `BoundaryMode::Fill`
/// carries a non-finite fill value.
pub fn diagonal_convolve(
    x: ArrayView2<Float>,
    kernel: ArrayView2<Float>,
    k: isize,
    mode: ConvolveMode,
    boundary: BoundaryMode,
) -> Result<Array1<Float>> {
    let (nr, nc) = x.dim();
    let (kr, kc) = kernel.dim();
    if nr == 0 || nc == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "x",
            reason: format!("must not be empty, got shape {:?}", x.dim()),
        });
    }
    if kr == 0 || kc == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "kernel",
            reason: format!("must not be empty, got shape {:?}", kernel.dim()),
        });
    }
    if let BoundaryMode::Fill(v) = boundary {
        if !v.is_finite() {
            return Err(SonaraError::InvalidParameter {
                param: "fillvalue",
                reason: format!("must be finite, got {v}"),
            });
        }
    }

    let (out_r, out_c, off_r, off_c) = match mode {
        ConvolveMode::Full => (nr + kr - 1, nc + kc - 1, 0isize, 0isize),
        ConvolveMode::Same => (nr, nc, ((kr - 1) / 2) as isize, ((kc - 1) / 2) as isize),
        ConvolveMode::Valid => {
            if kr > nr || kc > nc {
                return Ok(Array1::zeros(0));
            }
            (nr - kr + 1, nc - kc + 1, (kr - 1) as isize, (kc - 1) as isize)
        }
    };

    let (r_start, c_start, diag_len) = if k >= 0 {
        let cs = k as usize;
        if cs >= out_c {
            (0, cs, 0)
        } else {
            (0, cs, out_r.min(out_c - cs))
        }
    } else {
        let rs = (-k) as usize;
        if rs >= out_r {
            (rs, 0, 0)
        } else {
            (rs, 0, (out_r - rs).min(out_c))
        }
    };

    if diag_len == 0 {
        return Ok(Array1::zeros(0));
    }

    // Collect non-zero kernel taps once to skip zeros (e.g., odd checkerboard center row/col).
    let mut taps: Vec<(isize, isize, f64)> = Vec::new();
    for a in 0..kr {
        for b in 0..kc {
            let w = f64::from(kernel[(a, b)]);
            if w != 0.0 {
                taps.push((a as isize, b as isize, w));
            }
        }
    }

    let nr_i = nr as isize;
    let nc_i = nc as isize;
    let mut out = vec![0.0_f32; diag_len];

    out.par_iter_mut().enumerate().for_each(|(idx, slot)| {
        let full_r = (r_start + idx) as isize + off_r;
        let full_c = (c_start + idx) as isize + off_c;
        let mut acc = 0.0_f64;
        for &(a, b, w) in &taps {
            let sr = full_r - a;
            let sc = full_c - b;
            let val = if sr >= 0 && sr < nr_i && sc >= 0 && sc < nc_i {
                f64::from(x[(sr as usize, sc as usize)])
            } else {
                match boundary {
                    BoundaryMode::Fill(fv) => f64::from(fv),
                    BoundaryMode::Symm => f64::from(x[(symm_index(sr, nr), symm_index(sc, nc))]),
                    BoundaryMode::Wrap => {
                        let wr = sr.rem_euclid(nr_i) as usize;
                        let wc = sc.rem_euclid(nc_i) as usize;
                        f64::from(x[(wr, wc)])
                    }
                }
            };
            acc += w * val;
        }
        *slot = acc as Float;
    });

    Ok(Array1::from_vec(out))
}

/// Compute a 1-D Foote structural novelty curve from a self-similarity matrix
/// (Foote 2000; Müller FMP 4.4.1; librosa `segment.recurrence_novelty`).
///
/// Convolves `rec` along diagonal 0 with an L1-normalized checkerboard kernel of size
/// `kernel_size` (default 33) and Gaussian width `var` (default `Some(0.5)`; `None` = boxcar),
/// with optional half-wave rectification (`clip`) and edge exclusion (`exclude`: zeros the
/// first and last `kernel_size / 2` samples under [`ConvolveMode::Same`]).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `rec` is empty, `kernel_size == 0`, or `var`
/// is invalid.
pub fn recurrence_novelty(
    rec: ArrayView2<Float>,
    kernel_size: usize,
    var: Option<Float>,
    mode: ConvolveMode,
    clip: bool,
    exclude: bool,
) -> Result<Array1<Float>> {
    let kernel = filters::checkerboard_kernel(kernel_size, var, true)?;
    let mut curve = diagonal_convolve(rec, kernel.view(), 0, mode, BoundaryMode::Fill(0.0))?;

    if clip {
        for v in curve.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }
    if exclude && matches!(mode, ConvolveMode::Same) {
        let half = (kernel_size / 2).min(curve.len());
        let len = curve.len();
        for i in 0..half {
            curve[i] = 0.0;
            curve[len - 1 - i] = 0.0;
        }
    }

    Ok(curve)
}

// ============================================================
// Greedy 1-D temporally constrained Ward clustering & subsegment
// ============================================================

#[derive(Debug, Clone, Copy)]
struct WardMerge {
    cost: f64,
    max_id: usize,
    min_id: usize,
    left_seg: usize,
    right_seg: usize,
}

impl PartialEq for WardMerge {
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits()
            && self.max_id == other.max_id
            && self.min_id == other.min_id
    }
}

impl Eq for WardMerge {}

impl PartialOrd for WardMerge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WardMerge {
    /// Min-heap ordering matching `scikit-learn`'s `ward_tree`:
    /// lowest `cost`, then lowest `max_id`, then lowest `min_id`.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.max_id.cmp(&self.max_id))
            .then_with(|| other.min_id.cmp(&self.min_id))
    }
}

#[inline]
fn ward_merge_cost(sa: &[f64], na: usize, sb: &[f64], nb: usize) -> f64 {
    let na_f = na as f64;
    let nb_f = nb as f64;
    let factor = (na_f * nb_f) / (na_f + nb_f);
    let mut sq = 0.0_f64;
    for (&a, &b) in sa.iter().zip(sb.iter()) {
        let diff = a / na_f - b / nb_f;
        sq += diff * diff;
    }
    factor * sq
}

/// Greedy temporally constrained 1-D Ward agglomerative clustering
/// (Ward 1963; McFee & Ellis ICASSP 2014 sec. 2.2; Randriamihamison et al. 2021).
///
/// Partitions a `(n_features, n_frames)` sequence into `k` contiguous segments in
/// `O(T d + T log T)` time using `f64` segment sums and `scikit-learn`'s deterministic
/// tie-breaking key `(cost, max_node_id, min_node_id)`. Returns `k` ascending left boundary
/// indices starting at `0`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `data` is empty or contains non-finite values,
/// `k == 0`, or `k > data.ncols()`.
pub fn agglomerative(data: ArrayView2<Float>, k: usize) -> Result<Vec<usize>> {
    let (n_feat, n_frames) = data.dim();
    if n_feat == 0 || n_frames == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "data",
            reason: format!("must not be empty, got shape {:?}", data.dim()),
        });
    }
    if data.iter().any(|&v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "data",
            reason: "must contain only finite values".into(),
        });
    }
    if k == 0 || k > n_frames {
        return Err(SonaraError::InvalidParameter {
            param: "k",
            reason: format!("must be in 1..={n_frames}, got {k}"),
        });
    }
    if k == n_frames {
        return Ok((0..n_frames).collect());
    }

    let n_merges = n_frames - k;
    let max_nodes = n_frames + n_merges;

    // Flat segment sums: node `id` occupies `sums[id * n_feat .. (id + 1) * n_feat]`.
    let mut sums = vec![0.0_f64; max_nodes * n_feat];
    for t in 0..n_frames {
        let dst = &mut sums[t * n_feat..(t + 1) * n_feat];
        for f in 0..n_feat {
            dst[f] = f64::from(data[(f, t)]);
        }
    }

    let mut start = Vec::with_capacity(max_nodes);
    let mut len = Vec::with_capacity(max_nodes);
    let mut left: Vec<Option<usize>> = Vec::with_capacity(max_nodes);
    let mut right: Vec<Option<usize>> = Vec::with_capacity(max_nodes);
    let mut alive = Vec::with_capacity(max_nodes);

    for t in 0..n_frames {
        start.push(t);
        len.push(1usize);
        left.push(t.checked_sub(1));
        right.push(if t + 1 < n_frames { Some(t + 1) } else { None });
        alive.push(true);
    }

    let mut heap = BinaryHeap::with_capacity(n_frames + 2 * n_merges);
    for t in 0..(n_frames - 1) {
        let sa = &sums[t * n_feat..(t + 1) * n_feat];
        let sb = &sums[(t + 1) * n_feat..(t + 2) * n_feat];
        let cost = ward_merge_cost(sa, 1, sb, 1);
        heap.push(WardMerge {
            cost,
            max_id: t + 1,
            min_id: t,
            left_seg: t,
            right_seg: t + 1,
        });
    }

    let mut merged = 0usize;
    while merged < n_merges {
        let cand = match heap.pop() {
            Some(c) => c,
            None => break,
        };
        if !alive[cand.left_seg]
            || !alive[cand.right_seg]
            || right[cand.left_seg] != Some(cand.right_seg)
        {
            continue;
        }

        let l_seg = cand.left_seg;
        let r_seg = cand.right_seg;
        alive[l_seg] = false;
        alive[r_seg] = false;

        let new_id = start.len();
        let new_len = len[l_seg] + len[r_seg];
        let prev_l = left[l_seg];
        let next_r = right[r_seg];

        for f in 0..n_feat {
            sums[new_id * n_feat + f] = sums[l_seg * n_feat + f] + sums[r_seg * n_feat + f];
        }

        start.push(start[l_seg]);
        len.push(new_len);
        left.push(prev_l);
        right.push(next_r);
        alive.push(true);

        if let Some(pl) = prev_l {
            right[pl] = Some(new_id);
            let sa = &sums[pl * n_feat..(pl + 1) * n_feat];
            let sb = &sums[new_id * n_feat..(new_id + 1) * n_feat];
            let cost = ward_merge_cost(sa, len[pl], sb, new_len);
            heap.push(WardMerge {
                cost,
                max_id: pl.max(new_id),
                min_id: pl.min(new_id),
                left_seg: pl,
                right_seg: new_id,
            });
        }
        if let Some(nr) = next_r {
            left[nr] = Some(new_id);
            let sa = &sums[new_id * n_feat..(new_id + 1) * n_feat];
            let sb = &sums[nr * n_feat..(nr + 1) * n_feat];
            let cost = ward_merge_cost(sa, new_len, sb, len[nr]);
            heap.push(WardMerge {
                cost,
                max_id: new_id.max(nr),
                min_id: new_id.min(nr),
                left_seg: new_id,
                right_seg: nr,
            });
        }

        merged += 1;
    }

    let mut boundaries: Vec<usize> = alive
        .iter()
        .enumerate()
        .filter_map(|(id, &is_alive)| is_alive.then_some(start[id]))
        .collect();
    boundaries.sort_unstable();
    Ok(boundaries)
}

/// Sub-divide each interval defined by `frames` into at most `n_segments` contiguous
/// sub-segments using [`agglomerative`] on `data` (`ADR 0001` repair).
///
/// Forms clamped unique boundaries `b = sorted_unique({0, T} ∪ clamp(frames, 0, T))`
/// and runs [`agglomerative`] on each interval `[b_i, b_{i+1})`. Returns ascending left
/// borders only (`T` excluded). Unlike librosa/sklearn, 1-frame intervals succeed cleanly
/// by returning their single border.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `data` is empty or contains non-finite values,
/// or if `n_segments == 0`.
pub fn subsegment(
    data: ArrayView2<Float>,
    frames: &[usize],
    n_segments: usize,
) -> Result<Vec<usize>> {
    let (n_feat, n_frames) = data.dim();
    if n_feat == 0 || n_frames == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "data",
            reason: format!("must not be empty, got shape {:?}", data.dim()),
        });
    }
    if data.iter().any(|&v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "data",
            reason: "must contain only finite values".into(),
        });
    }
    if n_segments == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_segments",
            reason: "must be >= 1".into(),
        });
    }

    let mut bounds = Vec::with_capacity(frames.len() + 2);
    bounds.push(0usize);
    bounds.push(n_frames);
    for &f in frames {
        bounds.push(f.min(n_frames));
    }
    bounds.sort_unstable();
    bounds.dedup();

    let mut out = Vec::new();
    for win in bounds.windows(2) {
        let seg_start = win[0];
        let seg_end = win[1];
        let seg_len = seg_end - seg_start;
        if seg_len == 0 {
            continue;
        }
        if seg_len == 1 || n_segments == 1 {
            out.push(seg_start);
            continue;
        }
        let k = seg_len.min(n_segments);
        let sub = data.slice(s![.., seg_start..seg_end]);
        let rel = agglomerative(sub, k)?;
        for r in rel {
            out.push(seg_start + r);
        }
    }

    Ok(out)
}

// ============================================================
// Recurrence & cross-similarity matrices
// ============================================================

/// Transpose `(n_features, n_frames)` into contiguous `(n_frames, n_features)` in `f64`
/// alongside per-frame squared L2 norms and L2 norms.
fn frames_f64_with_norms(data: ArrayView2<Float>) -> (Array2<f64>, Vec<f64>, Vec<f64>) {
    let n_feat = data.nrows();
    let n = data.ncols();
    let mut cols = Array2::<f64>::zeros((n, n_feat));
    let mut norm_sq = vec![0.0_f64; n];
    {
        let raw = cols.as_slice_mut().expect("fresh Array2 is contiguous");
        for f in 0..n_feat {
            for i in 0..n {
                let v = f64::from(data[(f, i)]);
                raw[i * n_feat + f] = v;
                norm_sq[i] += v * v;
            }
        }
    }
    let norms: Vec<f64> = norm_sq.iter().map(|&s| s.sqrt()).collect();
    (cols, norm_sq, norms)
}

/// Distance between two frames from their Gram product; exactly `0.0` for equal frames.
#[inline]
fn pairwise_distance(
    (a, b): (&[f64], &[f64]),
    dot: f64,
    ns_a: f64,
    ns_b: f64,
    na: f64,
    nb: f64,
    metric: DistanceMetric,
) -> f64 {
    if metric == DistanceMetric::Cosine && (na == 0.0 || nb == 0.0) {
        // Two silent frames are identical; silence and sound have no angle between them.
        return if na == nb { 0.0 } else { 1.0 };
    }
    let (d, scale) = match metric {
        DistanceMetric::Cosine => ((1.0 - dot / (na * nb)).clamp(0.0, 2.0), 1.0),
        _ => ((ns_a + ns_b - 2.0 * dot).max(0.0), ns_a + ns_b),
    };
    // An n-term dot product is off by at most n * eps/2 relative to the norms, so dot and norms
    // together give n * eps; + 4 covers the few final operations.
    if d > 0.0 && d <= (a.len() + 4) as f64 * f64::EPSILON * scale && a == b {
        return 0.0;
    }
    if metric == DistanceMetric::Euclidean {
        d.sqrt()
    } else {
        d
    }
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

#[inline]
fn bandwidth_value(
    mode: BandwidthMode,
    med_k: f64,
    s_i: f64,
    s_j: f64,
    a_i: f64,
    a_j: f64,
    d: f64,
) -> f64 {
    match mode {
        BandwidthMode::Scalar(v) => f64::from(v),
        BandwidthMode::MedKScalar => med_k,
        BandwidthMode::MeanK => 0.5 * (s_i + s_j),
        BandwidthMode::GMeanK => (s_i * s_j).max(0.0).sqrt(),
        BandwidthMode::MeanKAvg => 0.5 * (a_i + a_j),
        BandwidthMode::GMeanKAvg => (a_i * a_j).max(0.0).sqrt(),
        BandwidthMode::MeanKAvgAndPair => (a_i + a_j + d) / 3.0,
    }
}

/// Nearest frames of one column: `(frame, distance)` in order of distance, with the `k`-th and
/// mean distance (`0.0` when there is no candidate).
struct NearestLinks {
    neighbors: Vec<(usize, f64)>,
    kth_dist: f64,
    mean_dist: f64,
}

/// Take the `k` nearest of the `(distance, frame)` candidates; ties go to the smaller index.
fn nearest_links(candidates: &mut Vec<(f64, usize)>, k: usize) -> NearestLinks {
    let k = k.min(candidates.len());
    if k == 0 {
        return NearestLinks { neighbors: Vec::new(), kth_dist: 0.0, mean_dist: 0.0 };
    }
    let order = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1));
    if k < candidates.len() {
        candidates.select_nth_unstable_by(k - 1, order);
        candidates.truncate(k);
    }
    candidates.sort_by(order);
    NearestLinks {
        neighbors: candidates.iter().map(|&(d, i)| (i, d)).collect(),
        kth_dist: candidates[k - 1].0,
        mean_dist: candidates.iter().map(|&(d, _)| d).sum::<f64>() / k as f64,
    }
}

/// Matrix value of a link of distance `d`; `bandwidth` is evaluated for affinities only.
#[inline]
fn link_value(mode: RecurrenceMode, d: f64, bandwidth: impl FnOnce() -> f64) -> Float {
    match mode {
        RecurrenceMode::Connectivity => 1.0,
        RecurrenceMode::Distance => d as Float,
        RecurrenceMode::Affinity if d == 0.0 => 1.0,
        RecurrenceMode::Affinity => {
            let b = bandwidth();
            if b > 0.0 {
                (-d / b).exp() as Float
            } else {
                0.0
            }
        }
    }
}

/// Columns whose Gram products are computed together in [`recurrence_matrix`].
const GRAM_BLOCK: usize = 32;

/// Compute a recurrence (self-similarity) matrix
/// (Serrà et al. 2009 eq. 2, 2012 eq. 2; Zelnik-Manor & Perona 2004 eq. 1–2).
///
/// Column-oriented (matching librosa): `rec[(i, j)]` holds the link from column `j` to its
/// neighbor `i` (`|i - j| >= width`), with exact `k` nearest neighbors chosen by smallest
/// distance then smallest index. Bandwidth statistics `s_j` (k-th neighbor distance) and
/// `a_j` (mean k-NN distance) are computed before `sym` (`mutual`) symmetrization.
///
/// In [`RecurrenceMode::Affinity`], linked identical frames (`d == 0.0`) always receive
/// affinity `1.0` (`exp(0) = 1`), avoiding librosa's zeroing of loops and silence.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `data` is empty or contains non-finite values,
/// `width == 0 || width >= n_frames`, `k == Some(0)`, or `BandwidthMode::Scalar` is non-positive
/// or non-finite.
#[allow(clippy::too_many_arguments)]
pub fn recurrence_matrix(
    data: ArrayView2<Float>,
    k: Option<usize>,
    width: usize,
    metric: DistanceMetric,
    sym: bool,
    mode: RecurrenceMode,
    bandwidth: BandwidthMode,
    include_self: bool,
) -> Result<Array2<Float>> {
    let (n_feat, n) = data.dim();
    if n_feat == 0 || n == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "data",
            reason: format!("must not be empty, got shape {:?}", data.dim()),
        });
    }
    if data.iter().any(|&v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "data",
            reason: "must contain only finite values".into(),
        });
    }
    if width == 0 || width >= n {
        return Err(SonaraError::InvalidParameter {
            param: "width",
            reason: format!("must be in 1..{n}, got {width}"),
        });
    }
    if let Some(kv) = k {
        if kv == 0 {
            return Err(SonaraError::InvalidParameter {
                param: "k",
                reason: "must be >= 1".into(),
            });
        }
    }
    if let BandwidthMode::Scalar(b) = bandwidth {
        if !b.is_finite() || b <= 0.0 {
            return Err(SonaraError::InvalidParameter {
                param: "bandwidth",
                reason: format!("scalar bandwidth must be finite and > 0, got {b}"),
            });
        }
    }

    let k_req = k.unwrap_or_else(|| {
        let span = n.saturating_sub(2 * width).saturating_add(1).max(1) as f64;
        2 * (span.sqrt().ceil() as usize)
    });

    let (cols, norm_sq, norms) = frames_f64_with_norms(data);
    let cols_raw = cols.as_slice().expect("fresh Array2 is contiguous");
    let frame = |i: usize| &cols_raw[i * n_feat..(i + 1) * n_feat];

    // For each column j (frame j), find its k nearest neighbors i with |i - j| >= width.
    // The Gram matrix is computed in blocks of columns: whole, it is twice the size of the result.
    let blocks: Vec<Vec<NearestLinks>> = (0..n.div_ceil(GRAM_BLOCK))
        .into_par_iter()
        .map_init(
            || {
                let gram = Array2::<f64>::zeros((GRAM_BLOCK.min(n), n));
                (gram, Vec::<(f64, usize)>::with_capacity(n))
            },
            |(gram, buf), block| {
                let start = block * GRAM_BLOCK;
                let end = (start + GRAM_BLOCK).min(n);
                let mut gram = gram.slice_mut(s![..end - start, ..]);
                general_mat_mul(1.0, &cols.slice(s![start..end, ..]), &cols.t(), 0.0, &mut gram);
                (start..end)
                    .zip(gram.rows())
                    .map(|(j, dots)| {
                        buf.clear();
                        for (i, &dot) in dots.iter().enumerate() {
                            if i.abs_diff(j) < width {
                                continue;
                            }
                            let d = pairwise_distance(
                                (frame(j), frame(i)), dot, norm_sq[j], norm_sq[i], norms[j], norms[i],
                                metric,
                            );
                            buf.push((d, i));
                        }
                        let mut links = nearest_links(buf, k_req);
                        if sym {
                            // By index, for the search of the reverse link below.
                            links.neighbors.sort_unstable_by_key(|&(i, _)| i);
                        }
                        links
                    })
                    .collect()
            },
        )
        .collect();
    let col_links: Vec<NearestLinks> = blocks.into_iter().flatten().collect();

    let mut valid_s: Vec<f64> = col_links
        .iter()
        .filter(|col| !col.neighbors.is_empty())
        .map(|col| col.kth_dist)
        .collect();
    let med_k = if matches!(bandwidth, BandwidthMode::MedKScalar) {
        median_f64(&mut valid_s)
    } else {
        0.0
    };

    let mut out = Array2::<Float>::zeros((n, n));
    for (j, col) in col_links.iter().enumerate() {
        for &(i, d) in &col.neighbors {
            let row = &col_links[i];
            if sym && row.neighbors.binary_search_by_key(&j, |&(f, _)| f).is_err() {
                continue;
            }
            out[(i, j)] = link_value(mode, d, || {
                bandwidth_value(
                    bandwidth, med_k, row.kth_dist, col.kth_dist, row.mean_dist, col.mean_dist, d,
                )
            });
        }
    }

    if include_self {
        let diag_val = match mode {
            RecurrenceMode::Connectivity | RecurrenceMode::Affinity => 1.0,
            RecurrenceMode::Distance => 0.0,
        };
        for i in 0..n {
            out[(i, i)] = diag_val;
        }
    }

    Ok(out)
}

/// Compute a k-NN cross-similarity matrix between `data` and `data_ref` (`ADR 0003` replacement).
///
/// `data` has shape `(n_features, n)` and `data_ref` has shape `(n_features, n_ref)`.
/// Output has shape `(n_ref, n)`: column `j` holds the `k` nearest frames of `data[:, j]`
/// inside `data_ref`. In [`RecurrenceMode::Affinity`], linked identical frames (`d == 0.0`)
/// receive affinity `1.0`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if either matrix is empty or non-finite, their
/// feature row counts disagree, `k == Some(0)`, or `BandwidthMode::Scalar` is invalid.
pub fn cross_similarity(
    data: ArrayView2<Float>,
    data_ref: ArrayView2<Float>,
    k: Option<usize>,
    metric: DistanceMetric,
    mode: RecurrenceMode,
    bandwidth: BandwidthMode,
) -> Result<Array2<Float>> {
    let (f1, n) = data.dim();
    let (f2, n_ref) = data_ref.dim();
    if f1 == 0 || n == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "data",
            reason: format!("must not be empty, got shape {:?}", data.dim()),
        });
    }
    if f2 == 0 || n_ref == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "data_ref",
            reason: format!("must not be empty, got shape {:?}", data_ref.dim()),
        });
    }
    if f1 != f2 {
        return Err(SonaraError::InvalidParameter {
            param: "data_ref",
            reason: format!("feature row count mismatch: data has {f1}, data_ref has {f2}"),
        });
    }
    if data.iter().any(|&v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "data",
            reason: "must contain only finite values".into(),
        });
    }
    if data_ref.iter().any(|&v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "data_ref",
            reason: "must contain only finite values".into(),
        });
    }
    if let Some(kv) = k {
        if kv == 0 {
            return Err(SonaraError::InvalidParameter {
                param: "k",
                reason: "must be >= 1".into(),
            });
        }
    }
    if let BandwidthMode::Scalar(b) = bandwidth {
        if !b.is_finite() || b <= 0.0 {
            return Err(SonaraError::InvalidParameter {
                param: "bandwidth",
                reason: format!("scalar bandwidth must be finite and > 0, got {b}"),
            });
        }
    }

    let k_data = k
        .unwrap_or_else(|| 2 * ((n_ref as f64).sqrt().ceil() as usize))
        .min(n_ref);

    let (cols_d, ns_d, n_d) = frames_f64_with_norms(data);
    let (cols_r, ns_r, n_r) = frames_f64_with_norms(data_ref);
    // gram[i * n + j] = dot(data_ref[:, i], data[:, j])
    let gram = cols_r.dot(&cols_d.t());
    // With one feature the product comes column-major.
    let gram = gram.as_standard_layout();
    let gram_raw = gram.as_slice().expect("standard layout is contiguous");
    let raw_d = cols_d.as_slice().expect("fresh Array2 is contiguous");
    let raw_r = cols_r.as_slice().expect("fresh Array2 is contiguous");
    // Feature columns of (data_ref[:, i], data[:, j]).
    let pair = |i: usize, j: usize| (&raw_r[i * f1..(i + 1) * f1], &raw_d[j * f1..(j + 1) * f1]);

    // Forward links: for each j in 0..n (data), find k_data nearest i in 0..n_ref (data_ref).
    let col_links: Vec<NearestLinks> = (0..n)
        .into_par_iter()
        .map_init(
            || Vec::<(f64, usize)>::with_capacity(n_ref),
            |buf, j| {
                buf.clear();
                let ns_j = ns_d[j];
                let norm_j = n_d[j];
                for i in 0..n_ref {
                    let dot = gram_raw[i * n + j];
                    let d =
                        pairwise_distance(pair(i, j), dot, ns_r[i], ns_j, n_r[i], norm_j, metric);
                    buf.push((d, i));
                }
                nearest_links(buf, k_data)
            },
        )
        .collect();

    // For pairwise bandwidth modes, also compute s_ref[i] / a_ref[i] from neighbors of data_ref in data.
    let needs_ref_stats = matches!(
        mode,
        RecurrenceMode::Affinity
    ) && matches!(
        bandwidth,
        BandwidthMode::MeanK
            | BandwidthMode::GMeanK
            | BandwidthMode::MeanKAvg
            | BandwidthMode::GMeanKAvg
            | BandwidthMode::MeanKAvgAndPair
    );
    let (s_ref, a_ref) = if needs_ref_stats {
        let k_ref = k
            .unwrap_or_else(|| 2 * ((n as f64).sqrt().ceil() as usize))
            .min(n);
        let stats: Vec<(f64, f64)> = (0..n_ref)
            .into_par_iter()
            .map_init(
                || Vec::<f64>::with_capacity(n),
                |buf, i| {
                    buf.clear();
                    let g_row = &gram_raw[i * n..(i + 1) * n];
                    for j in 0..n {
                        buf.push(pairwise_distance(
                            pair(i, j), g_row[j], ns_r[i], ns_d[j], n_r[i], n_d[j], metric,
                        ));
                    }
                    if k_ref < buf.len() {
                        buf.select_nth_unstable_by(k_ref - 1, f64::total_cmp);
                        buf.truncate(k_ref);
                    }
                    buf.sort_by(f64::total_cmp);
                    let kth = buf[k_ref - 1];
                    let mean_d = buf.iter().sum::<f64>() / k_ref as f64;
                    (kth, mean_d)
                },
            )
            .collect();
        let sr: Vec<f64> = stats.iter().map(|&(s, _)| s).collect();
        let ar: Vec<f64> = stats.iter().map(|&(_, a)| a).collect();
        (sr, ar)
    } else {
        (vec![0.0_f64; n_ref], vec![0.0_f64; n_ref])
    };

    let mut s_data = vec![0.0_f64; n];
    let mut a_data = vec![0.0_f64; n];
    for (j, col) in col_links.iter().enumerate() {
        s_data[j] = col.kth_dist;
        a_data[j] = col.mean_dist;
    }

    let med_k = if matches!(mode, RecurrenceMode::Affinity)
        && matches!(bandwidth, BandwidthMode::MedKScalar)
    {
        let mut copy = s_data.clone();
        median_f64(&mut copy)
    } else {
        0.0
    };

    let mut out = Array2::<Float>::zeros((n_ref, n));
    for (j, col) in col_links.into_iter().enumerate() {
        for (i, d) in col.neighbors {
            out[(i, j)] = link_value(mode, d, || {
                bandwidth_value(bandwidth, med_k, s_ref[i], s_data[j], a_ref[i], a_data[j], d)
            });
        }
    }

    Ok(out)
}

// ============================================================
// Exact time-lag conversion & timelag_filter (`Q-058` item 2 repair)
// ============================================================

/// Convert a square recurrence matrix to time-lag representation (FMP 4.4.2 eq. 1–2; librosa).
///
/// For `axis == 1`: `lag[(l, j)] = rec[((j + l) mod R, j)]` where `R = 2t` if `pad` is true
/// (zero-padded in rows `t..2t` before shearing by `-1`), else `R = t`. Negative lag `-l`
/// lives at row `R - l`. Exact inverse of [`lag_to_recurrence`].
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `rec` is empty, not square, or `axis > 1`.
pub fn recurrence_to_lag(rec: ArrayView2<Float>, pad: bool, axis: usize) -> Result<Array2<Float>> {
    let (nr, nc) = rec.dim();
    if nr == 0 || nc == 0 || nr != nc {
        return Err(SonaraError::InvalidParameter {
            param: "rec",
            reason: format!("must be a non-empty square matrix, got shape {:?}", rec.dim()),
        });
    }
    if axis > 1 {
        return Err(SonaraError::InvalidParameter {
            param: "axis",
            reason: format!("must be 0 or 1, got {axis}"),
        });
    }
    if pad {
        let mut padded = if axis == 1 {
            Array2::<Float>::zeros((2 * nr, nc))
        } else {
            Array2::<Float>::zeros((nr, 2 * nc))
        };
        padded.slice_mut(s![..nr, ..nc]).assign(&rec);
        utils::shear(padded.view(), -1, axis)
    } else {
        utils::shear(rec, -1, axis)
    }
}

/// Convert a time-lag matrix back to a square recurrence matrix (exact inverse of [`recurrence_to_lag`]).
///
/// Accepts shapes `(t, t)` or `(2t, t)` for `axis == 1`, and `(t, t)` or `(t, 2t)` for `axis == 0`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `lag` is empty, `axis > 1`, or the shape does
/// not match `(t, t)` or `(2t, t)` (respectively `(t, 2t)` for `axis == 0`).
pub fn lag_to_recurrence(lag: ArrayView2<Float>, axis: usize) -> Result<Array2<Float>> {
    let (nr, nc) = lag.dim();
    if nr == 0 || nc == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "lag",
            reason: format!("must not be empty, got shape {:?}", lag.dim()),
        });
    }
    if axis > 1 {
        return Err(SonaraError::InvalidParameter {
            param: "axis",
            reason: format!("must be 0 or 1, got {axis}"),
        });
    }
    let valid = if axis == 1 {
        nr == nc || nr == 2 * nc
    } else {
        nc == nr || nc == 2 * nr
    };
    if !valid {
        return Err(SonaraError::InvalidParameter {
            param: "lag",
            reason: format!(
                "shape {:?} is not (t, t) or padded (2t, t) for axis={axis}",
                lag.dim()
            ),
        });
    }
    let sheared = utils::shear(lag, 1, axis)?;
    let t = nr.min(nc);
    Ok(sheared.slice(s![..t, ..t]).to_owned())
}

/// Apply a 2-D filter in time-lag coordinates and convert back to recurrence coordinates.
///
/// # Errors
///
/// Propagates any error from [`recurrence_to_lag`], `filter`, or [`lag_to_recurrence`].
pub fn timelag_filter<F>(rec: ArrayView2<Float>, pad: bool, filter: F) -> Result<Array2<Float>>
where
    F: FnOnce(ArrayView2<Float>) -> Result<Array2<Float>>,
{
    let lag = recurrence_to_lag(rec, pad, 1)?;
    let filtered = filter(lag.view())?;
    lag_to_recurrence(filtered.view(), 1)
}

// ============================================================
// Multi-angle path enhancement
// ============================================================

/// Enhance diagonal paths across multiple tempo ratios in a similarity matrix
/// (idea: Müller & Kurth 2006 / FMP 4.2.2.2; exact rotated kernels & padding: librosa).
///
/// Builds `n_filters` log-spaced rotated diagonal filters via [`filters::diagonal_filter`] over
/// `[min_ratio, max_ratio]` (default `min_ratio = 1 / max_ratio`), convolves each with anchor
/// `m / 2` and `reflect` (edge-repeated mirror) boundary handling, takes the element-wise
/// maximum across filters, and optionally clips negative values (`clip`).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `r` is empty or contains non-finite values,
/// `n == 0`, `n_filters == 0`, `max_ratio <= 0` or non-finite, `min_ratio <= 0` or `> max_ratio`,
/// `diagonal_filter` rejects the window (e.g., Hann with `n == 2`), or the kernels would be
/// absurdly many or large.
#[allow(clippy::too_many_arguments)]
pub fn path_enhance(
    r: ArrayView2<Float>,
    n: usize,
    window: &WindowSpec,
    max_ratio: Float,
    min_ratio: Option<Float>,
    n_filters: usize,
    zero_mean: bool,
    clip: bool,
) -> Result<Array2<Float>> {
    let (nr, nc) = r.dim();
    if nr == 0 || nc == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "R",
            reason: format!("must not be empty, got shape {:?}", r.dim()),
        });
    }
    if r.iter().any(|&v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "R",
            reason: "must contain only finite values".into(),
        });
    }
    if n == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n",
            reason: "must be >= 1".into(),
        });
    }
    if n_filters == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_filters",
            reason: "must be >= 1".into(),
        });
    }
    if !max_ratio.is_finite() || max_ratio <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "max_ratio",
            reason: format!("must be finite and > 0, got {max_ratio}"),
        });
    }
    let min_r = min_ratio.unwrap_or(1.0 / max_ratio);
    if !min_r.is_finite() || min_r <= 0.0 || min_r > max_ratio {
        return Err(SonaraError::InvalidParameter {
            param: "min_ratio",
            reason: format!("must be finite, > 0, and <= max_ratio ({max_ratio}), got {min_r}"),
        });
    }

    // A kernel keeps about 12 taps per frame of its window, each of three numbers.
    crate::util::utils::check_size(&[("n_filters", n_filters), ("n", n.saturating_mul(36))])?;

    let ratios: Vec<Float> = if n_filters == 1 {
        vec![min_r]
    } else {
        let log_min = f64::from(min_r).log2();
        let log_max = f64::from(max_ratio).log2();
        let denom = (n_filters - 1) as f64;
        (0..n_filters)
            .map(|i| (log_min + (log_max - log_min) * (i as f64 / denom)).exp2() as Float)
            .collect()
    };

    // The mean is left out of the kernels, so `taps` stays sparse; it is subtracted as a box sum.
    let mut kernels = Vec::with_capacity(ratios.len());
    for ratio in ratios {
        let kernel = filters::diagonal_filter(window, n, ratio, None, false)?;
        let taps: Vec<(usize, usize, f64)> = kernel
            .indexed_iter()
            .filter(|&(_, &w)| w != 0.0)
            .map(|((a, b), &w)| (a, b, f64::from(w)))
            .collect();
        kernels.push((kernel.nrows(), taps));
    }

    // Reflect the columns once; rows need only one index per tap and are mapped on the fly.
    let pad = kernels.iter().map(|&(m, _)| m / 2).max().unwrap_or(0);
    let cols: Vec<usize> = (0..nc + 2 * pad)
        .map(|j| symm_index(j as isize - pad as isize, nc))
        .collect();
    let mut padded = Vec::<Float>::with_capacity(nr * cols.len());
    for row in r.rows() {
        padded.extend(cols.iter().map(|&j| row[j]));
    }
    let source_row = |i: usize, anchor: usize, a: usize| {
        let sr = symm_index((i + anchor) as isize - a as isize, nr);
        &padded[sr * cols.len()..][..cols.len()]
    };

    let mut best = Array2::<Float>::from_elem((nr, nc), Float::NEG_INFINITY);
    let best_raw = best.as_slice_mut().expect("fresh Array2 is contiguous");
    best_raw.par_chunks_mut(nc).enumerate().for_each_init(
        || (vec![0.0_f64; nc], vec![0.0_f64; cols.len()]),
        |(acc, col_sums), (i, best_row)| {
            for (m, taps) in &kernels {
                let anchor = m / 2;
                acc.fill(0.0);
                if zero_mean {
                    col_sums.fill(0.0);
                    for a in 0..*m {
                        for (sum, &v) in col_sums.iter_mut().zip(source_row(i, anchor, a)) {
                            *sum += f64::from(v);
                        }
                    }
                    let mean = 1.0 / (m * m) as f64;
                    let first = pad + anchor + 1 - m;
                    let mut box_sum: f64 = col_sums[first..first + m].iter().sum();
                    for (j, slot) in acc.iter_mut().enumerate() {
                        if j > 0 {
                            box_sum += col_sums[first + j + m - 1] - col_sums[first + j - 1];
                        }
                        *slot = -mean * box_sum;
                    }
                }
                for &(a, b, w) in taps {
                    let src = &source_row(i, anchor, a)[pad + anchor - b..][..nc];
                    for (slot, &v) in acc.iter_mut().zip(src) {
                        *slot += w * f64::from(v);
                    }
                }
                for (dst, &sum) in best_row.iter_mut().zip(acc.iter()) {
                    let val = sum as Float;
                    if val > *dst {
                        *dst = val;
                    }
                }
            }
        },
    );

    if clip {
        for v in best.iter_mut() {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
    }

    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_recurrence_novelty_two_blocks_even_and_odd() {
        // 64x64 two-block SSM with change at 32.
        let ssm = Array2::from_shape_fn((64, 64), |(i, j)| {
            if (i < 32) == (j < 32) {
                1.0
            } else {
                0.0
            }
        });
        // Even n=32 -> unique peak at 32.
        let nov32 = recurrence_novelty(ssm.view(), 32, Some(0.5), ConvolveMode::Same, true, true)
            .unwrap();
        assert_eq!(nov32.len(), 64);
        let argmax32 = nov32
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(argmax32, 32);

        // Odd n=33 -> frames 31 and 32 are equal maxima.
        let nov33 = recurrence_novelty(ssm.view(), 33, Some(0.5), ConvolveMode::Same, true, true)
            .unwrap();
        assert_abs_diff_eq!(nov33[31], nov33[32], epsilon = 1e-6);
        assert!(nov33[31] > nov33[30]);
        assert!(nov33[32] > nov33[33]);
        // Edge exclusion zeros first/last 16 frames.
        for i in 0..16 {
            assert_eq!(nov33[i], 0.0);
            assert_eq!(nov33[63 - i], 0.0);
        }

        // All-zero matrix -> all-zero curve.
        let zeros = Array2::<Float>::zeros((32, 32));
        let nov_z = recurrence_novelty(zeros.view(), 9, Some(0.5), ConvolveMode::Same, true, true)
            .unwrap();
        assert!(nov_z.iter().all(|&v| v == 0.0));

        // Valid mode with kernel larger than matrix -> empty.
        let small = Array2::<Float>::ones((4, 4));
        let big_k = filters::checkerboard_kernel(7, None, true).unwrap();
        let empty =
            diagonal_convolve(small.view(), big_k.view(), 0, ConvolveMode::Valid, BoundaryMode::Fill(0.0))
                .unwrap();
        assert!(empty.is_empty());
    }

    #[test]
    fn test_agglomerative_and_subsegment() {
        // 3 constant 30-frame blocks -> exact [0, 30, 60].
        let data = Array2::from_shape_fn((4, 90), |(f, t)| {
            let block = (t / 30) as Float;
            block * 10.0 + f as Float
        });
        assert_eq!(agglomerative(data.view(), 3).unwrap(), vec![0, 30, 60]);

        // Deterministic tie-breaking on 10 equal frames (matches sklearn [0, 4, 6, 8]).
        let eq = Array2::<Float>::ones((3, 10));
        assert_eq!(agglomerative(eq.view(), 4).unwrap(), vec![0, 4, 6, 8]);

        // subsegment detects off-center change at frame 5 inside [0, 20).
        let off_center = Array2::from_shape_fn((4, 20), |(_, t)| if t < 5 { 0.0 } else { 10.0 });
        assert_eq!(subsegment(off_center.view(), &[0, 20], 2).unwrap(), vec![0, 5]);

        // 1-frame interval succeeds cleanly (unlike librosa/sklearn).
        assert_eq!(
            subsegment(off_center.view(), &[0, 1, 20], 2).unwrap(),
            vec![0, 1, 5]
        );

        // Invalid args
        assert!(agglomerative(data.view(), 0).is_err());
        assert!(agglomerative(data.view(), 91).is_err());
        assert!(subsegment(data.view(), &[0, 20], 0).is_err());
    }

    #[test]
    fn test_recurrence_matrix_modes_identical_and_zelnik_manor() {
        let data = Array2::from_shape_fn((4, 20), |(f, t)| (t as Float) * 0.5 + f as Float);

        // Width suppression removes |i - j| < 5.
        let rec = recurrence_matrix(
            data.view(),
            Some(3),
            5,
            DistanceMetric::Euclidean,
            false,
            RecurrenceMode::Connectivity,
            BandwidthMode::MedKScalar,
            false,
        )
        .unwrap();
        assert_eq!(rec.shape(), &[20, 20]);
        for i in 0usize..20 {
            for j in 0usize..20 {
                if i.abs_diff(j) < 5 {
                    assert_eq!(rec[(i, j)], 0.0);
                }
            }
        }
        // Column-oriented: each column j with >= 3 candidates has sum == 3.
        for j in 0..20 {
            let col_sum: Float = rec.column(j).sum();
            assert_abs_diff_eq!(col_sum, 3.0, epsilon = 1e-6);
        }

        // Mutual k-NN is symmetric.
        let sym_rec = recurrence_matrix(
            data.view(),
            Some(4),
            1,
            DistanceMetric::Euclidean,
            true,
            RecurrenceMode::Connectivity,
            BandwidthMode::MedKScalar,
            false,
        )
        .unwrap();
        let one_way = recurrence_matrix(
            data.view(),
            Some(4),
            1,
            DistanceMetric::Euclidean,
            false,
            RecurrenceMode::Connectivity,
            BandwidthMode::MedKScalar,
            false,
        )
        .unwrap();
        let mutual = &one_way * &one_way.t();
        assert_ne!(one_way, mutual, "the data must have one-sided links");
        assert_eq!(sym_rec, mutual);

        // Identical frames in affinity mode get 1.0 (not 0.0 as in librosa).
        let const_data = Array2::<Float>::ones((3, 10));
        let aff = recurrence_matrix(
            const_data.view(),
            Some(3),
            1,
            DistanceMetric::Euclidean,
            false,
            RecurrenceMode::Affinity,
            BandwidthMode::GMeanK,
            false,
        )
        .unwrap();
        for j in 0..10 {
            let linked_ones = aff.column(j).iter().filter(|&&v| v == 1.0).count();
            assert_eq!(linked_ones, 3);
        }
    }

    #[test]
    fn test_similarity_of_single_feature_data() {
        let (one, mode) = (ndarray::array![[0.0, 3.0, 4.0]], RecurrenceMode::Distance);
        let (metric, bandwidth) = (DistanceMetric::Euclidean, BandwidthMode::MedKScalar);
        let expected = ndarray::array![[0.0, 3.0, 4.0], [3.0, 0.0, 1.0], [4.0, 1.0, 0.0]];
        let rec = recurrence_matrix(one.view(), Some(2), 1, metric, false, mode, bandwidth, false);
        assert_eq!(rec.unwrap(), expected);
        let cross = cross_similarity(one.view(), one.view(), Some(3), metric, mode, bandwidth);
        assert_eq!(cross.unwrap(), expected);
    }

    #[test]
    fn test_identical_frames_get_exact_zero_distance() {
        let metrics = [
            DistanceMetric::Euclidean,
            DistanceMetric::SqEuclidean,
            DistanceMetric::Cosine,
        ];
        let (affinity, bandwidth) = (RecurrenceMode::Affinity, BandwidthMode::MedKScalar);
        let mut failures = Vec::new();
        for n_feat in [12, 1025] {
            // 16-frame pseudo-random loop repeated 8 times.
            let mut state = 1_u32;
            let pattern = Array2::from_shape_simple_fn((n_feat, 16), || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as Float / 16_777_216.0
            });
            let data = Array2::from_shape_fn((n_feat, 128), |(f, t)| pattern[(f, t % 16)]);
            let mut nudged = pattern.clone();
            nudged.row_mut(0).mapv_inplace(|v| v + 1e-3);

            for metric in metrics {
                let rec = recurrence_matrix(
                    data.view(), Some(5), 1, metric, false, affinity, bandwidth, false,
                )
                .unwrap();
                let cross = cross_similarity(
                    data.view(), data.view(), Some(5), metric, affinity, bandwidth,
                )
                .unwrap();
                for (name, m) in [("recurrence", &rec), ("cross", &cross)] {
                    let ones = m.iter().filter(|&&v| v == 1.0).count();
                    let bad_cols = (0..128)
                        .filter(|&j| {
                            let links = m.column(j).iter().filter(|&&v| v == 1.0).count();
                            links != 5 || m.column(j).sum() != 5.0
                        })
                        .count();
                    if bad_cols > 0 {
                        failures.push(format!(
                            "{name} {metric:?} n_feat={n_feat}: {bad_cols}/128 bad columns, {ones}/640 ones"
                        ));
                    }
                }

                // A slightly different frame keeps a positive distance.
                let dist = cross_similarity(
                    pattern.view(), nudged.view(), Some(16), metric, RecurrenceMode::Distance, bandwidth,
                )
                .unwrap();
                assert!(dist.iter().all(|&d| d > 0.0), "{metric:?} n_feat={n_feat}");
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");

        // A rounding-sized distance between different frames is returned unchanged.
        let (a, b) = ([1.0, 0.0], [1.0, 1e-9]);
        for metric in metrics {
            let dot = 1.0 - f64::EPSILON;
            assert!(pairwise_distance((&a, &b), dot, 1.0, 1.0, 1.0, 1.0, metric) > 0.0);
            assert_eq!(pairwise_distance((&a, &a), dot, 1.0, 1.0, 1.0, 1.0, metric), 0.0);
        }
    }

    #[test]
    fn silent_frames_are_identical_with_cosine() {
        let (metric, bandwidth) = (DistanceMetric::Cosine, BandwidthMode::MedKScalar);
        let silence = Array2::<Float>::zeros((12, 20));
        let affinity = RecurrenceMode::Affinity;
        let rec = recurrence_matrix(
            silence.view(), Some(5), 1, metric, false, affinity, bandwidth, false,
        )
        .unwrap();
        let cross = cross_similarity(
            silence.view(), silence.view(), Some(5), metric, affinity, bandwidth,
        )
        .unwrap();
        for m in [rec, cross] {
            for column in m.columns() {
                assert_eq!(column.iter().filter(|&&v| v == 1.0).count(), 5);
                assert_eq!(column.sum(), 5.0);
            }
        }

        let sound = Array2::<Float>::ones((12, 20));
        let dist = cross_similarity(
            silence.view(), sound.view(), Some(5), metric, RecurrenceMode::Distance, bandwidth,
        )
        .unwrap();
        assert_eq!(dist.iter().filter(|&&v| v == 1.0).count(), 100);
    }

    #[test]
    fn test_cross_similarity_and_lag_roundtrip() {
        let d1 = Array2::from_shape_fn((4, 12), |(f, t)| (t as Float) + f as Float * 0.1);
        let d2 = Array2::from_shape_fn((4, 8), |(f, t)| (t as Float) * 1.2 + f as Float * 0.1);
        let cs = cross_similarity(
            d1.view(),
            d2.view(),
            Some(3),
            DistanceMetric::Euclidean,
            RecurrenceMode::Affinity,
            BandwidthMode::GMeanK,
        )
        .unwrap();
        assert_eq!(cs.shape(), &[8, 12]);
        assert!(cs.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

        // Asymmetric matrix exact lag round-trip (pad=true and pad=false).
        let asym = Array2::from_shape_fn((8, 8), |(i, j)| (i * 10 + j) as Float);
        for pad in [true, false] {
            let lag = recurrence_to_lag(asym.view(), pad, 1).unwrap();
            let back = lag_to_recurrence(lag.view(), 1).unwrap();
            assert_eq!(asym, back);
        }
        // timelag_filter identity.
        let id = timelag_filter(asym.view(), true, |l| Ok(l.to_owned())).unwrap();
        assert_eq!(asym, id);
    }

    #[test]
    fn test_path_enhance_multi_angle() {
        let n = 60;
        let mut r = Array2::<Float>::zeros((n, n));
        for i in 0..n {
            let j = i / 2;
            r[(i, j)] = 1.0;
        }
        let hann = WindowSpec::Named("hann".into());
        let multi = path_enhance(r.view(), 21, &hann, 2.0, None, 7, false, true).unwrap();
        let single = path_enhance(r.view(), 21, &hann, 1.0, Some(1.0), 1, false, true).unwrap();
        assert_eq!(multi.shape(), &[n, n]);
        // Slope-2.0 line retains much higher energy with multi-angle filtering than slope-1.0.
        let mut multi_on = 0.0_f32;
        let mut single_on = 0.0_f32;
        for i in 16..44 {
            let j = i / 2;
            multi_on += multi[(i, j)];
            single_on += single[(i, j)];
        }
        assert!(multi_on > single_on * 1.5, "multi {multi_on} <= 1.5 * single {single_on}");
    }

    #[test]
    fn test_path_enhance_matches_direct_sum_at_borders() {
        // Kernels of 10 and 13 cells (even and odd), larger than one side of each matrix.
        let hann = WindowSpec::Named("hann".into());
        for (nr, nc) in [(4, 23), (23, 4)] {
            let r = Array2::from_shape_fn((nr, nc), |(i, j)| ((i * 37 + j * 61) % 17) as Float / 16.0);
            for zero_mean in [false, true] {
                let out = path_enhance(r.view(), 10, &hann, 2.0, None, 3, zero_mean, false).unwrap();
                let kernels = [0.5, 1.0, 2.0]
                    .map(|q| filters::diagonal_filter(&hann, 10, q, None, zero_mean).unwrap());
                assert_eq!(kernels.each_ref().map(|k| k.nrows()), [13, 10, 13]);
                for ((i, j), &got) in out.indexed_iter() {
                    let want = kernels.iter().map(|kernel| {
                        let anchor = (kernel.nrows() / 2) as isize;
                        kernel
                            .indexed_iter()
                            .map(|((a, b), &w)| {
                                let sr = symm_index(i as isize + anchor - a as isize, nr);
                                let sc = symm_index(j as isize + anchor - b as isize, nc);
                                f64::from(w) * f64::from(r[(sr, sc)])
                            })
                            .sum::<f64>()
                    });
                    let want = want.fold(f64::NEG_INFINITY, f64::max);
                    assert_abs_diff_eq!(f64::from(got), want, epsilon = 1e-6);
                }
            }
        }
    }
}
