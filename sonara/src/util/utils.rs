//! Core utility functions used pervasively across sonara.
//!
//! Frame, pad_center, normalize, peak_pick, and other core utilities.

use std::collections::VecDeque;

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2, Axis};
use num_complex::Complex;
use num_traits::Float as NumFloat;

use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Slice a signal into overlapping frames.
///
/// Returns a 2-D array of shape `(frame_length, n_frames)` where column `t` is
/// `y[t * hop_length .. t * hop_length + frame_length]`.
pub fn frame(
    y: ArrayView1<Float>,
    frame_length: usize,
    hop_length: usize,
) -> Result<Array2<Float>> {
    if hop_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "hop_length",
            reason: "must be > 0".into(),
        });
    }
    if frame_length == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "frame_length",
            reason: "must be > 0".into(),
        });
    }
    let n = y.len();
    if n < frame_length {
        return Err(SonaraError::InsufficientData {
            needed: frame_length,
            got: n,
        });
    }

    let n_frames = 1 + (n - frame_length) / hop_length;
    let mut frames = Array2::<Float>::zeros((frame_length, n_frames));

    for t in 0..n_frames {
        let start = t * hop_length;
        frames
            .column_mut(t)
            .assign(&y.slice(s![start..start + frame_length]));
    }

    Ok(frames)
}

/// Validate that `y` is a valid audio buffer (finite, real-valued, non-empty).
pub fn valid_audio(y: ArrayView1<Float>) -> Result<bool> {
    if y.is_empty() {
        return Err(SonaraError::InvalidAudio("audio buffer is empty".into()));
    }
    for (i, &v) in y.iter().enumerate() {
        if !v.is_finite() {
            return Err(SonaraError::InvalidAudio(format!(
                "non-finite value at index {i}: {v}"
            )));
        }
    }
    Ok(true)
}

/// Most values one working table may hold when its size follows from an argument and not from the
/// length of the data. The number is ours, no source gives one: 1 GiB of `f32`, far above any use.
pub(crate) const MAX_TABLE_VALUES: usize = 1 << 28;

/// The product of `factors`, the size of a table, or an error that names the largest of them when
/// it exceeds [`MAX_TABLE_VALUES`] or `usize`.
pub(crate) fn check_size(factors: &[(&'static str, usize)]) -> Result<usize> {
    let size = factors
        .iter()
        .try_fold(1_usize, |size, &(_, factor)| size.checked_mul(factor));
    match size {
        Some(size) if size <= MAX_TABLE_VALUES => Ok(size),
        _ => {
            let (param, _) = factors.iter().max_by_key(|f| f.1).expect("has factors");
            let sizes: Vec<String> = factors.iter().map(|f| f.1.to_string()).collect();
            Err(SonaraError::InvalidParameter {
                param,
                reason: format!(
                    "asks for a table of {} values, more than {MAX_TABLE_VALUES}",
                    sizes.join(" x ")
                ),
            })
        }
    }
}

/// Check that `x` is a valid positive integer.
pub fn is_positive_int(x: f32) -> bool {
    x > 0.0 && x == x.floor() && x.is_finite()
}

/// Validate that intervals are well-formed: shape (n, 2) with each start <= end.
pub fn valid_intervals(intervals: &Array2<Float>) -> Result<bool> {
    if intervals.ncols() != 2 {
        return Err(SonaraError::InvalidParameter {
            param: "intervals",
            reason: format!("expected 2 columns, got {}", intervals.ncols()),
        });
    }
    for row in intervals.rows() {
        if row[0] > row[1] {
            return Err(SonaraError::InvalidParameter {
                param: "intervals",
                reason: format!("invalid interval: [{}, {}]", row[0], row[1]),
            });
        }
    }
    Ok(true)
}

/// Pad an array to length `size`, centering the original data.
/// Pads with zeros on both sides.
pub fn pad_center(data: ArrayView1<Float>, size: usize) -> Result<Array1<Float>> {
    let n = data.len();
    if size < n {
        return Err(SonaraError::InvalidParameter {
            param: "size",
            reason: format!("target size {size} < input length {n}"),
        });
    }
    let mut result = Array1::<Float>::zeros(size);
    let pad_left = (size - n) / 2;
    result.slice_mut(s![pad_left..pad_left + n]).assign(&data);
    Ok(result)
}

/// Broadcast an array to `ndim` dimensions by inserting size-1 axes.
///
/// Given `x` with shape (n,) and `ndim=3, axes=-2`, produces shape (1, n, 1).
/// The `axes` parameter specifies which axis of the output should hold the data.
pub fn expand_to(
    x: ArrayView1<Float>,
    ndim: usize,
    axes: i32,
) -> Result<crate::types::ArrayDynFloat> {
    use ndarray::IxDyn;

    if ndim == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "ndim",
            reason: "must be > 0".into(),
        });
    }

    // Resolve negative axis
    let axis = if axes < 0 {
        (ndim as i32 + axes) as usize
    } else {
        axes as usize
    };

    if axis >= ndim {
        return Err(SonaraError::InvalidParameter {
            param: "axes",
            reason: format!("axis {axes} out of range for ndim {ndim}"),
        });
    }

    let mut shape = vec![1usize; ndim];
    shape[axis] = x.len();

    let result =
        crate::types::ArrayDynFloat::from_shape_vec(IxDyn(&shape), x.to_vec()).map_err(|e| {
            SonaraError::ShapeMismatch {
                expected: format!("{shape:?}"),
                got: e.to_string(),
            }
        })?;

    Ok(result)
}

/// Fix the length of an array to exactly `size`, by truncating or zero-padding.
pub fn fix_length(data: ArrayView1<Float>, size: usize) -> Array1<Float> {
    let n = data.len();
    if n >= size {
        data.slice(s![..size]).to_owned()
    } else {
        let mut result = Array1::<Float>::zeros(size);
        result.slice_mut(s![..n]).assign(&data);
        result
    }
}

/// Fix frame indices to be valid: ensure sorted, positive, bounded, and include boundaries.
pub fn fix_frames(frames: &[usize], x_min: usize, x_max: usize) -> Vec<usize> {
    let mut result: Vec<usize> = frames.iter().copied().filter(|&f| f < x_max).collect();

    // Ensure boundaries are included
    if result.is_empty() || result[0] != x_min {
        result.insert(0, x_min);
    }

    result.sort_unstable();
    result.dedup();
    result
}

/// Normalize an array along an axis.
///
/// - `norm`: "l1", "l2", "max", or "inf"
/// - `threshold`: small value to avoid divide-by-zero (default: tiny)
pub fn normalize(
    data: ArrayView1<Float>,
    norm: &str,
    threshold: Option<Float>,
) -> Result<Array1<Float>> {
    let thresh = threshold.unwrap_or_else(|| tiny(1.0f32));

    let scale = match norm {
        "l1" => {
            let s: Float = data.iter().map(|x| x.abs()).sum();
            s.max(thresh)
        }
        "l2" => {
            let s: Float = data.iter().map(|x| x * x).sum();
            s.sqrt().max(thresh)
        }
        "max" | "inf" => {
            let s: Float = data.iter().map(|x| x.abs()).fold(0.0, Float::max);
            s.max(thresh)
        }
        _ => {
            return Err(SonaraError::InvalidParameter {
                param: "norm",
                reason: format!("unsupported norm type: '{norm}'"),
            })
        }
    };

    Ok(data.mapv(|x| x / scale))
}

/// Find local maxima in a 1-D array.
/// Returns a boolean array where `true` indicates `x[i] > x[i-1]` and `x[i] > x[i+1]`.
pub fn localmax(x: ArrayView1<Float>) -> Array1<bool> {
    let n = x.len();
    if n < 3 {
        return Array1::from_elem(n, false);
    }
    Array1::from_shape_fn(n, |i| {
        if i == 0 || i == n - 1 {
            false
        } else {
            x[i] > x[i - 1] && x[i] > x[i + 1]
        }
    })
}

/// Find local minima in a 1-D array.
pub fn localmin(x: ArrayView1<Float>) -> Array1<bool> {
    let n = x.len();
    if n < 3 {
        return Array1::from_elem(n, false);
    }
    Array1::from_shape_fn(n, |i| {
        if i == 0 || i == n - 1 {
            false
        } else {
            x[i] < x[i - 1] && x[i] < x[i + 1]
        }
    })
}

/// Peak picking from an onset strength envelope.
///
/// A sample `n` is a peak if:
/// - `x[n] == max(x[n - pre_max : n + post_max])`
/// - `x[n] >= mean(x[n - pre_avg : n + post_avg]) + delta`
/// - `n - previous_peak >= wait`
pub fn peak_pick(
    x: ArrayView1<Float>,
    pre_max: usize,
    post_max: usize,
    pre_avg: usize,
    post_avg: usize,
    delta: Float,
    wait: usize,
) -> Vec<usize> {
    let n = x.len();
    let mut peaks = Vec::new();

    for i in 0..n {
        // Check local max condition
        let max_start = i.saturating_sub(pre_max);
        let max_end = (i + post_max + 1).min(n);
        let local_max = x
            .slice(s![max_start..max_end])
            .iter()
            .copied()
            .fold(Float::NEG_INFINITY, Float::max);

        if (x[i] - local_max).abs() > 1e-15 {
            continue;
        }

        // Check average threshold condition
        let avg_start = i.saturating_sub(pre_avg);
        let avg_end = (i + post_avg + 1).min(n);
        let avg_slice = x.slice(s![avg_start..avg_end]);
        let local_avg: Float = avg_slice.iter().sum::<Float>() / avg_slice.len() as Float;

        if x[i] < local_avg + delta {
            continue;
        }

        // Check wait condition
        if let Some(&last) = peaks.last() {
            if i - last < wait {
                continue;
            }
        }

        peaks.push(i);
    }

    peaks
}

/// Peak selection strategy for [`peak_pick_with_method`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeakPickMethod {
    /// Greedy left-to-right selection (Böck, Krebs & Schedl 2012), bit-identical to [`peak_pick`].
    Greedy,
    /// Dynamic programming maximizing peak count (`librosa` `#2125`).
    DpCount,
    /// Dynamic programming maximizing summed peak value (`librosa` `#1927`).
    DpValue,
}

/// Select peaks using greedy or dynamic-programming (`dp_count`, `dp_value`) optimization.
///
/// Uses Sonara's unified inclusive windows `[n - pre_max, n + post_max]` and
/// `[n - pre_avg, n + post_avg]` with minimum spacing `max(wait, 1)` across all methods
/// (matching Böck, Krebs & Schedl 2012 and `madmom`; equivalent to `librosa.util.peak_pick`
/// called with `(post_max + 1, post_avg + 1, max(wait, 1) - 1)`).
///
/// DP modes accumulate window means, DP scores, and `delta` comparisons in `f64` to prevent
/// `f32` running-sum drift on long signals, and break ties strictly in favor of later peaks.
/// `PeakPickMethod::Greedy` delegates directly to [`peak_pick`] so track-analysis outputs
/// remain bit-identical.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `delta` is negative or non-finite, or if `x`
/// contains non-finite values (`NaN`/`±inf`) in `DpCount`/`DpValue` mode.
#[allow(clippy::too_many_arguments)]
pub fn peak_pick_with_method(
    x: ArrayView1<Float>,
    pre_max: usize,
    post_max: usize,
    pre_avg: usize,
    post_avg: usize,
    delta: f64,
    wait: usize,
    method: PeakPickMethod,
) -> Result<Vec<usize>> {
    if !delta.is_finite() || delta < 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "delta",
            reason: format!("must be finite and >= 0, got {delta}"),
        });
    }

    match method {
        PeakPickMethod::Greedy => Ok(peak_pick(
            x,
            pre_max,
            post_max,
            pre_avg,
            post_avg,
            delta as Float,
            wait,
        )),
        PeakPickMethod::DpCount | PeakPickMethod::DpValue => {
            if x.iter().any(|&v| !v.is_finite()) {
                return Err(SonaraError::InvalidParameter {
                    param: "x",
                    reason: "must contain only finite values for DP peak picking".into(),
                });
            }
            let n = x.len();
            if n == 0 {
                return Ok(Vec::new());
            }

            // Sequential f64 cumulative sum for drift-free window averages.
            let mut prefix = Vec::with_capacity(n + 1);
            prefix.push(0.0_f64);
            let mut running = 0.0_f64;
            for &v in x.iter() {
                running += f64::from(v);
                prefix.push(running);
            }

            // O(N) sliding-window maximum over [i - pre_max, min(n, i + post_max + 1)).
            let mut win_max = vec![Float::NEG_INFINITY; n];
            let mut deque: VecDeque<usize> = VecDeque::new();
            let mut right = 0usize;
            for (i, slot) in win_max.iter_mut().enumerate() {
                let lo = i.saturating_sub(pre_max);
                let hi = i.saturating_add(post_max).saturating_add(1).min(n);
                while right < hi {
                    let val = x[right];
                    while let Some(&back) = deque.back() {
                        if x[back] <= val {
                            deque.pop_back();
                        } else {
                            break;
                        }
                    }
                    deque.push_back(right);
                    right += 1;
                }
                while let Some(&front) = deque.front() {
                    if front < lo {
                        deque.pop_front();
                    } else {
                        break;
                    }
                }
                if let Some(&front) = deque.front() {
                    *slot = x[front];
                }
            }

            // Backwards DP from n - 1 down to 0 in f64; strict `>` favors later peaks on ties.
            let step = wait.max(1);
            let mut dp = vec![0.0_f64; n + 1];
            let mut take = vec![false; n];
            for i in (0..n).rev() {
                let xi = x[i];
                let xi_f64 = f64::from(xi);
                let eligible = if xi >= win_max[i] {
                    let avg_lo = i.saturating_sub(pre_avg);
                    let avg_hi = i.saturating_add(post_avg).saturating_add(1).min(n);
                    let avg = (prefix[avg_hi] - prefix[avg_lo]) / ((avg_hi - avg_lo) as f64);
                    xi_f64 >= avg + delta
                } else {
                    false
                };
                if eligible {
                    let reward = match method {
                        PeakPickMethod::DpCount => 1.0_f64,
                        PeakPickMethod::DpValue => xi_f64,
                        PeakPickMethod::Greedy => unreachable!(),
                    };
                    let next = i.saturating_add(step).min(n);
                    let cand = reward + dp[next];
                    if cand > dp[i + 1] {
                        dp[i] = cand;
                        take[i] = true;
                        continue;
                    }
                }
                dp[i] = dp[i + 1];
            }

            let mut peaks = Vec::new();
            let mut i = 0usize;
            while i < n {
                if take[i] {
                    peaks.push(i);
                    i = i.saturating_add(step);
                } else {
                    i += 1;
                }
            }
            Ok(peaks)
        }
    }
}

/// Compute a soft mask for signal separation.
///
/// `softmask(X, ref, power) = X^power / (X^power + ref^power)`
///
/// Result is bounded in [0, 1].
pub fn softmask(
    x: ArrayView1<Float>,
    reference: ArrayView1<Float>,
    power: Float,
) -> Result<Array1<Float>> {
    if x.len() != reference.len() {
        return Err(SonaraError::ShapeMismatch {
            expected: format!("{}", x.len()),
            got: format!("{}", reference.len()),
        });
    }

    let eps = tiny(1.0f32);
    Ok(Array1::from_shape_fn(x.len(), |i| {
        let xp = x[i].abs().powf(power).max(eps);
        let rp = reference[i].abs().powf(power).max(eps);
        xp / (xp + rp)
    }))
}

/// Return the smallest positive usable value for a float type.
/// Equivalent to `np.finfo(x).tiny`.
pub fn tiny<T: NumFloat>(x: T) -> T {
    let _ = x; // Use the type, not the value
    T::min_positive_value()
}

/// Compute |x|^2 for complex values: re^2 + im^2.
pub fn abs2_complex(x: Complex<Float>) -> Float {
    x.norm_sqr()
}

/// Compute |x|^2 element-wise for a real array.
pub fn abs2(x: ArrayView1<Float>) -> Array1<Float> {
    x.mapv(|v| v * v)
}

/// Compute unit phasors: exp(j * angles).
pub fn phasor(angles: ArrayView1<Float>) -> Array1<Complex<Float>> {
    angles.mapv(|a| Complex::new(a.cos(), a.sin()))
}

/// Synchronize (aggregate) a data matrix `data` at specified frame boundaries.
///
/// For each segment defined by consecutive `frames` indices, aggregate along `axis`
/// using the specified function (mean, median, min, max).
pub fn sync(data: &Array2<Float>, frames: &[usize], aggregate: &str) -> Result<Array2<Float>> {
    if frames.is_empty() {
        return Err(SonaraError::InvalidParameter {
            param: "frames",
            reason: "frames must not be empty".into(),
        });
    }

    let n_cols = data.ncols();
    let n_segments = frames.len() + 1;
    let mut result = Array2::<Float>::zeros((data.nrows(), n_segments));

    // Build segment boundaries: [0, frames[0], frames[1], ..., n_cols]
    let mut boundaries = vec![0usize];
    boundaries.extend_from_slice(frames);
    if *boundaries.last().unwrap() != n_cols {
        boundaries.push(n_cols);
    }

    for (seg_idx, window) in boundaries.windows(2).enumerate() {
        let start = window[0];
        let end = window[1];
        if start >= end || end > n_cols {
            continue;
        }

        let segment = data.slice(s![.., start..end]);

        let agg = match aggregate {
            "mean" => segment.mean_axis(Axis(1)).unwrap(),
            "max" => Array1::from_shape_fn(data.nrows(), |r| {
                segment
                    .row(r)
                    .iter()
                    .copied()
                    .fold(Float::NEG_INFINITY, Float::max)
            }),
            "min" => Array1::from_shape_fn(data.nrows(), |r| {
                segment
                    .row(r)
                    .iter()
                    .copied()
                    .fold(Float::INFINITY, Float::min)
            }),
            _ => {
                return Err(SonaraError::InvalidParameter {
                    param: "aggregate",
                    reason: format!("unsupported aggregate: '{aggregate}'"),
                })
            }
        };

        result.column_mut(seg_idx).assign(&agg);
    }

    Ok(result)
}

/// Shear a 2-D matrix cyclically along one axis (FMP 4.4.2; librosa `util.shear`).
///
/// - `axis == 1`: column `c` is rolled down by `factor * c` (modulo `nrows`).
/// - `axis == 0`: row `r` is rolled right by `factor * r` (modulo `ncols`).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `axis > 1`.
pub fn shear(x: ArrayView2<Float>, factor: isize, axis: usize) -> Result<Array2<Float>> {
    if axis > 1 {
        return Err(SonaraError::InvalidParameter {
            param: "axis",
            reason: format!("must be 0 or 1, got {axis}"),
        });
    }
    let (nrows, ncols) = x.dim();
    let mut out = Array2::<Float>::zeros((nrows, ncols));
    if nrows == 0 || ncols == 0 {
        return Ok(out);
    }
    if axis == 1 {
        let nr = nrows as isize;
        for c in 0..ncols {
            let shift = (factor * c as isize).rem_euclid(nr) as usize;
            for r in 0..nrows {
                let dst_r = (r + shift) % nrows;
                out[(dst_r, c)] = x[(r, c)];
            }
        }
    } else {
        let nc = ncols as isize;
        for r in 0..nrows {
            let shift = (factor * r as isize).rem_euclid(nc) as usize;
            for c in 0..ncols {
                let dst_c = (c + shift) % ncols;
                out[(r, dst_c)] = x[(r, c)];
            }
        }
    }
    Ok(out)
}

/// Fill entries outside an inclusive Sakoe–Chiba diagonal band (Sakoe & Chiba 1978 eq. 8).
///
/// With `r = round_ties_even(radius * min(N, M))`:
/// - When `N <= M`, keeps `-r <= j - i <= r + (M - N)`.
/// - When `N > M`, keeps `-r - (N - M) <= j - i <= r`.
///
/// Entries outside the band are replaced by `value` (typically `Float::INFINITY`).
/// The main diagonal and `(N - 1, M - 1)` are always kept for any `radius >= 0`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `radius` is `NaN` or `< 0.0`.
pub fn fill_off_diagonal(
    x: ArrayView2<Float>,
    radius: Float,
    value: Float,
) -> Result<Array2<Float>> {
    if radius.is_nan() || radius < 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "radius",
            reason: format!("must be >= 0 and not NaN, got {radius}"),
        });
    }
    let (n, m) = x.dim();
    let mut out = x.to_owned();
    if n == 0 || m == 0 || radius >= 1.0 {
        return Ok(out);
    }
    let min_dim = n.min(m) as Float;
    let r = (radius * min_dim).round_ties_even() as isize;
    let (lo, hi) = if n <= m {
        (-r, r + (m - n) as isize)
    } else {
        (-r - (n - m) as isize, r)
    };
    for i in 0..n {
        let ii = i as isize;
        for j in 0..m {
            let diff = j as isize - ii;
            if diff < lo || diff > hi {
                out[(i, j)] = value;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use ndarray::array;
    use std::f32::consts::PI;

    #[test]
    fn test_frame_basic() {
        let y = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let frames = frame(y.view(), 3, 2).unwrap();
        assert_eq!(frames.shape(), &[3, 2]);
        assert_eq!(frames.column(0).to_vec(), vec![1.0, 2.0, 3.0]);
        assert_eq!(frames.column(1).to_vec(), vec![3.0, 4.0, 5.0]);
    }

    #[test]
    fn test_frame_hop_1() {
        let y = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let frames = frame(y.view(), 3, 1).unwrap();
        assert_eq!(frames.shape(), &[3, 2]);
        assert_eq!(frames.column(0).to_vec(), vec![1.0, 2.0, 3.0]);
        assert_eq!(frames.column(1).to_vec(), vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn test_frame_insufficient_data() {
        let y = Array1::from_vec(vec![1.0, 2.0]);
        assert!(frame(y.view(), 3, 1).is_err());
    }

    #[test]
    fn test_frame_zero_hop() {
        let y = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        assert!(frame(y.view(), 2, 0).is_err());
    }

    #[test]
    fn test_valid_audio_good() {
        let y = Array1::from_vec(vec![0.1, -0.5, 0.9]);
        assert!(valid_audio(y.view()).is_ok());
    }

    #[test]
    fn test_valid_audio_nan() {
        let y = Array1::from_vec(vec![0.1, Float::NAN, 0.9]);
        assert!(valid_audio(y.view()).is_err());
    }

    #[test]
    fn test_valid_audio_inf() {
        let y = Array1::from_vec(vec![0.1, Float::INFINITY, 0.9]);
        assert!(valid_audio(y.view()).is_err());
    }

    #[test]
    fn test_valid_audio_empty() {
        let y = Array1::<Float>::zeros(0);
        assert!(valid_audio(y.view()).is_err());
    }

    #[test]
    fn test_is_positive_int() {
        assert!(is_positive_int(1.0));
        assert!(is_positive_int(512.0));
        assert!(!is_positive_int(0.0));
        assert!(!is_positive_int(-1.0));
        assert!(!is_positive_int(1.5));
        assert!(!is_positive_int(Float::NAN));
    }

    #[test]
    fn check_size_names_the_largest_factor() {
        assert_eq!(check_size(&[("a", 1 << 20), ("b", 1 << 8)]).unwrap(), 1 << 28);
        for (a, b) in [(1 << 20, (1 << 8) + 1), (1 << 40, 1 << 30)] {
            let error = check_size(&[("b", b), ("a", a)]).unwrap_err();
            assert!(matches!(error, SonaraError::InvalidParameter { param: "a", .. }));
        }
    }

    #[test]
    fn test_pad_center() {
        let data = array![1.0, 2.0, 3.0];
        let padded = pad_center(data.view(), 7).unwrap();
        assert_eq!(padded.to_vec(), vec![0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0]);
    }

    #[test]
    fn test_pad_center_no_padding() {
        let data = array![1.0, 2.0, 3.0];
        let padded = pad_center(data.view(), 3).unwrap();
        assert_eq!(padded.to_vec(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_pad_center_too_small() {
        let data = array![1.0, 2.0, 3.0];
        assert!(pad_center(data.view(), 2).is_err());
    }

    #[test]
    fn test_fix_length_truncate() {
        let data = array![1.0, 2.0, 3.0, 4.0, 5.0];
        let fixed = fix_length(data.view(), 3);
        assert_eq!(fixed.to_vec(), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_fix_length_pad() {
        let data = array![1.0, 2.0];
        let fixed = fix_length(data.view(), 5);
        assert_eq!(fixed.to_vec(), vec![1.0, 2.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_normalize_l2() {
        let data = array![3.0, 4.0];
        let normed = normalize(data.view(), "l2", None).unwrap();
        assert_abs_diff_eq!(normed[0], 0.6, epsilon = 1e-5);
        assert_abs_diff_eq!(normed[1], 0.8, epsilon = 1e-5);
    }

    #[test]
    fn test_normalize_max() {
        let data = array![1.0, -3.0, 2.0];
        let normed = normalize(data.view(), "max", None).unwrap();
        assert_abs_diff_eq!(normed[1], -1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_normalize_l1() {
        let data = array![1.0, 2.0, 3.0];
        let normed = normalize(data.view(), "l1", None).unwrap();
        let sum: Float = normed.iter().map(|x| x.abs()).sum();
        assert_abs_diff_eq!(sum, 1.0, epsilon = 1e-5);
    }

    #[test]
    fn test_localmax() {
        let x = array![1.0, 3.0, 2.0, 4.0, 1.0];
        let result = localmax(x.view());
        assert_eq!(result.to_vec(), vec![false, true, false, true, false]);
    }

    #[test]
    fn test_localmin() {
        let x = array![3.0, 1.0, 2.0, 0.0, 4.0];
        let result = localmin(x.view());
        assert_eq!(result.to_vec(), vec![false, true, false, true, false]);
    }

    #[test]
    fn test_localmax_short() {
        let x = array![1.0, 2.0];
        let result = localmax(x.view());
        assert_eq!(result.to_vec(), vec![false, false]);
    }

    #[test]
    fn test_peak_pick_basic() {
        // Simple envelope with clear peaks
        let x = array![0.0, 1.0, 0.5, 2.0, 0.3, 0.0];
        let peaks = peak_pick(x.view(), 1, 1, 1, 1, 0.0, 1);
        assert!(peaks.contains(&1));
        assert!(peaks.contains(&3));
    }

    #[test]
    fn test_softmask_bounds() {
        let x = array![1.0, 2.0, 3.0];
        let r = array![3.0, 2.0, 1.0];
        let mask = softmask(x.view(), r.view(), 1.0).unwrap();
        for &v in mask.iter() {
            assert!((0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn test_softmask_equal() {
        let x = array![1.0, 2.0, 3.0];
        let mask = softmask(x.view(), x.view(), 1.0).unwrap();
        for &v in mask.iter() {
            assert_abs_diff_eq!(v, 0.5, epsilon = 1e-5);
        }
    }

    #[test]
    fn test_tiny() {
        let t: f32 = tiny(1.0f32);
        assert!(t > 0.0);
        assert!(t < 1e-37);
    }

    #[test]
    fn test_abs2() {
        let x = array![3.0, -4.0, 0.0];
        let result = abs2(x.view());
        assert_eq!(result.to_vec(), vec![9.0, 16.0, 0.0]);
    }

    #[test]
    fn test_abs2_complex() {
        let c = Complex::new(3.0, 4.0);
        assert_abs_diff_eq!(abs2_complex(c), 25.0, epsilon = 1e-5);
    }

    #[test]
    fn test_phasor() {
        let angles = array![0.0, PI / 2.0, PI];
        let result = phasor(angles.view());
        assert_abs_diff_eq!(result[0].re, 1.0, epsilon = 1e-5);
        assert_abs_diff_eq!(result[0].im, 0.0, epsilon = 1e-5);
        assert_abs_diff_eq!(result[1].re, 0.0, epsilon = 1e-5);
        assert_abs_diff_eq!(result[1].im, 1.0, epsilon = 1e-5);
        assert_abs_diff_eq!(result[2].re, -1.0, epsilon = 1e-5);
        assert_abs_diff_eq!(result[2].im, 0.0, epsilon = 1e-5);
    }

    #[test]
    fn test_fix_frames() {
        let frames = fix_frames(&[5, 3, 10, 1], 0, 20);
        assert_eq!(frames[0], 0); // boundary included
        assert!(frames.windows(2).all(|w| w[0] < w[1])); // sorted, deduped
    }

    #[test]
    fn test_fix_frames_clips_max() {
        let frames = fix_frames(&[5, 30], 0, 20);
        assert!(!frames.contains(&30));
    }

    #[test]
    fn test_valid_intervals_good() {
        let intervals = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, 1.0, 2.0]).unwrap();
        assert!(valid_intervals(&intervals).is_ok());
    }

    #[test]
    fn test_valid_intervals_bad() {
        let intervals = Array2::from_shape_vec((1, 2), vec![2.0, 1.0]).unwrap();
        assert!(valid_intervals(&intervals).is_err());
    }

    #[test]
    fn test_expand_to() {
        let x = array![1.0, 2.0, 3.0];
        let result = expand_to(x.view(), 3, -2).unwrap();
        assert_eq!(result.shape(), &[1, 3, 1]);
    }

    #[test]
    fn test_shear_roundtrip() {
        let x = Array2::from_shape_fn((6, 4), |(r, c)| (r * 10 + c) as Float);
        let s = shear(x.view(), -1, 1).unwrap();
        let back = shear(s.view(), 1, 1).unwrap();
        assert_eq!(x, back);

        let s0 = shear(x.view(), 2, 0).unwrap();
        let back0 = shear(s0.view(), -2, 0).unwrap();
        assert_eq!(x, back0);
        assert!(shear(x.view(), 1, 2).is_err());
    }

    #[test]
    fn test_fill_off_diagonal_inclusive_band() {
        let x = Array2::ones((10, 10));
        let b0 = fill_off_diagonal(x.view(), 0.05, 0.0).unwrap();
        for i in 0..10 {
            assert_eq!(b0[(i, i)], 1.0);
            if i + 1 < 10 {
                assert_eq!(b0[(i, i + 1)], 0.0);
            }
        }
        let rect = Array2::ones((8, 12));
        let br = fill_off_diagonal(rect.view(), 0.25, 0.0).unwrap();
        assert_eq!(br[(0, 6)], 1.0);
        assert_eq!(br[(0, 7)], 0.0);
        assert_eq!(br[(2, 0)], 1.0);
        assert_eq!(br[(3, 0)], 0.0);
        assert!(fill_off_diagonal(x.view(), -0.1, 0.0).is_err());
        assert!(fill_off_diagonal(x.view(), Float::NAN, 0.0).is_err());
    }

    #[test]
    fn test_peak_pick_dp_modes_and_validation() {
        // Weak peak at 10 (0.3) followed by strong peak at 12 (1.0), post_max=1, wait=5:
        // greedy takes 10 (skipping 12); dp_value takes 12.
        let mut sig = Array1::<Float>::zeros(20);
        sig[10] = 0.3;
        sig[12] = 1.0;
        let g = peak_pick_with_method(sig.view(), 1, 1, 1, 1, 0.1, 5, PeakPickMethod::Greedy)
            .unwrap();
        let dv = peak_pick_with_method(sig.view(), 1, 1, 1, 1, 0.1, 5, PeakPickMethod::DpValue)
            .unwrap();
        let dc = peak_pick_with_method(sig.view(), 1, 1, 1, 1, 0.1, 5, PeakPickMethod::DpCount)
            .unwrap();
        assert_eq!(g, vec![10]);
        assert_eq!(dv, vec![12]);
        assert_eq!(dc, vec![12]);

        // post_max = 0 and post_avg = 0 are valid (causal / real-time window).
        let p0 = peak_pick_with_method(sig.view(), 1, 0, 1, 0, 0.1, 5, PeakPickMethod::DpValue)
            .unwrap();
        assert_eq!(p0, vec![12]);

        // Non-positive signal with delta = 0: dp_value returns empty, dp_count still picks.
        let zeros = Array1::<Float>::zeros(6);
        assert!(
            peak_pick_with_method(zeros.view(), 1, 0, 1, 0, 0.0, 2, PeakPickMethod::DpValue)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            peak_pick_with_method(zeros.view(), 1, 0, 1, 0, 0.0, 2, PeakPickMethod::DpCount)
                .unwrap(),
            vec![1, 3, 5]
        );

        // Constant 0.1 equals its window mean everywhere; f32 prefix sums drift and lose peaks.
        let flat = Array1::from_elem(2000, 0.1_f32);
        let pf = peak_pick_with_method(flat.view(), 2, 2, 4, 4, 0.0, 1, PeakPickMethod::DpCount)
            .unwrap();
        assert_eq!(pf.len(), 2000);

        // NaN rejected in DP modes; negative delta rejected everywhere.
        let bad = array![0.0, Float::NAN, 1.0];
        assert!(
            peak_pick_with_method(bad.view(), 1, 1, 1, 1, 0.1, 1, PeakPickMethod::DpValue).is_err()
        );
        assert!(
            peak_pick_with_method(bad.view(), 1, 1, 1, 1, 0.1, 1, PeakPickMethod::DpCount).is_err()
        );
        assert!(
            peak_pick_with_method(sig.view(), 1, 1, 1, 1, -0.1, 1, PeakPickMethod::Greedy).is_err()
        );
    }
}
