//! Temporal feature utilities: Savitzky–Golay `delta` and time-delay `stack_memory`.
//!
//! Standalone toolbox functions; not called by `sonara::analyze`.

use ndarray::{Array2, ArrayView2};

use crate::error::{Result, SonaraError};
use crate::types::Float;

/// Boundary mode for Savitzky–Golay temporal differentiation ([`delta`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaMode {
    /// Fit a polynomial to the first/last `width` frames and evaluate its derivative at each edge
    /// frame (Gorry 1990 / SciPy / librosa default). Note: edge derivatives can exhibit ringing
    /// on noisy signals (Schmid et al. 2022, sec. 2.6).
    Interp,
    /// Repeat the edge value beyond the ends and apply the center kernel.
    Nearest,
    /// Reflect beyond the ends without repeating the edge sample (`numpy.pad(..., mode="reflect")`).
    Mirror,
    /// Pad with zeros beyond the ends and apply the center kernel.
    Constant,
    /// Wrap periodically beyond the ends and apply the center kernel.
    Wrap,
}

/// Boundary padding mode for time-delay embedding ([`stack_memory`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StackPadMode {
    /// Pad out-of-range time steps with a constant value (default `0.0`).
    Constant(Float),
    /// Repeat the first or last column.
    Edge,
    /// Reflect without repeating the edge sample (period `2 * (t - 1)`).
    Reflect,
}

/// Compute `width` Savitzky–Golay differentiation coefficients in `f64` for polynomial degree
/// `polyorder`, derivative `order`, evaluated at window index `pos` (`0..width`).
///
/// Solves `(V^T V) x = order! * e_order` where `V[i, j] = (i - pos)^j`, then returns
/// `c = V x` (equivalently `order! * row order of pinv(V)`).
fn savgol_coeffs_f64(width: usize, polyorder: usize, order: usize, pos: usize) -> Result<Vec<f64>> {
    let p = polyorder + 1;
    let mut v = vec![0.0_f64; width * p];
    for i in 0..width {
        let dx = i as f64 - pos as f64;
        let mut pow = 1.0_f64;
        for j in 0..p {
            v[i * p + j] = pow;
            pow *= dx;
        }
    }

    // Normal equations: A = V^T V (p × p), rhs = order! * e_order.
    let mut a = vec![0.0_f64; p * p];
    for r in 0..p {
        for c in r..p {
            let mut sum = 0.0_f64;
            for i in 0..width {
                sum += v[i * p + r] * v[i * p + c];
            }
            a[r * p + c] = sum;
            a[c * p + r] = sum;
        }
    }

    let mut fact = 1.0_f64;
    for k in 2..=order {
        fact *= k as f64;
    }
    let mut rhs = vec![0.0_f64; p];
    rhs[order] = fact;

    // Gaussian elimination with partial pivoting.
    for col in 0..p {
        let mut pivot_row = col;
        let mut pivot_val = a[col * p + col].abs();
        for r in (col + 1)..p {
            let val = a[r * p + col].abs();
            if val > pivot_val {
                pivot_val = val;
                pivot_row = r;
            }
        }
        if !pivot_val.is_finite() || pivot_val == 0.0 {
            return Err(SonaraError::InvalidParameter {
                param: "polyorder",
                reason: "singular Vandermonde system for Savitzky-Golay filter".into(),
            });
        }
        if pivot_row != col {
            for k in col..p {
                a.swap(col * p + k, pivot_row * p + k);
            }
            rhs.swap(col, pivot_row);
        }
        let piv = a[col * p + col];
        for r in (col + 1)..p {
            let factor = a[r * p + col] / piv;
            if factor == 0.0 {
                continue;
            }
            a[r * p + col] = 0.0;
            for k in (col + 1)..p {
                a[r * p + k] -= factor * a[col * p + k];
            }
            rhs[r] -= factor * rhs[col];
        }
    }

    let mut x = vec![0.0_f64; p];
    for r in (0..p).rev() {
        let mut sum = rhs[r];
        for k in (r + 1)..p {
            sum -= a[r * p + k] * x[k];
        }
        x[r] = sum / a[r * p + r];
    }

    let mut coeffs = vec![0.0_f64; width];
    for i in 0..width {
        let mut sum = 0.0_f64;
        for j in 0..p {
            sum += v[i * p + j] * x[j];
        }
        coeffs[i] = sum;
    }
    Ok(coeffs)
}

#[inline]
fn mirror_frame(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * (len - 1)) as isize;
    let r = idx.rem_euclid(period) as usize;
    if r >= len {
        2 * (len - 1) - r
    } else {
        r
    }
}

/// Compute local temporal derivatives via Savitzky–Golay polynomial differentiation
/// (Savitzky & Golay 1964; Gorry 1990 / Schmid et al. 2022 sec. 2.6).
///
/// Operates along the time axis (axis 1) of a `(n_features, n_frames)` matrix.
/// Coefficients and inner products are computed in `f64` and cast to `Float`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `data` is empty or contains non-finite values,
/// `width < 3` or `width` is even, `order == 0`, `polyorder < order`, `polyorder >= width`,
/// or `mode == DeltaMode::Interp` with `width > data.ncols()`.
pub fn delta(
    data: ArrayView2<Float>,
    width: usize,
    order: usize,
    polyorder: Option<usize>,
    mode: DeltaMode,
) -> Result<Array2<Float>> {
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
    if width < 3 || width.is_multiple_of(2) {
        return Err(SonaraError::InvalidParameter {
            param: "width",
            reason: format!("must be an odd integer >= 3, got {width}"),
        });
    }
    if order == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "order",
            reason: "must be >= 1".into(),
        });
    }
    let poly = polyorder.unwrap_or(order);
    if poly < order {
        return Err(SonaraError::InvalidParameter {
            param: "polyorder",
            reason: format!("must be >= order ({order}), got {poly}"),
        });
    }
    if poly >= width {
        let param = if polyorder.is_none() {
            "width"
        } else {
            "polyorder"
        };
        return Err(SonaraError::InvalidParameter {
            param,
            reason: format!("polyorder ({poly}) must be strictly less than width ({width})"),
        });
    }
    if matches!(mode, DeltaMode::Interp) && width > n_frames {
        return Err(SonaraError::InvalidParameter {
            param: "width",
            reason: format!("when mode='interp', width ({width}) cannot exceed n_frames ({n_frames})"),
        });
    }

    let half = width / 2;
    let center_coeffs = savgol_coeffs_f64(width, poly, order, half)?;
    let left_coeffs: Vec<Vec<f64>> = if matches!(mode, DeltaMode::Interp) {
        (0..half)
            .map(|pos| savgol_coeffs_f64(width, poly, order, pos))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    let right_coeffs: Vec<Vec<f64>> = if matches!(mode, DeltaMode::Interp) {
        (half + 1..width)
            .map(|pos| savgol_coeffs_f64(width, poly, order, pos))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };

    let mut out = Array2::<Float>::zeros((n_feat, n_frames));
    let half_i = half as isize;
    let n_i = n_frames as isize;

    for r in 0..n_feat {
        let row = data.row(r);
        let mut out_row = out.row_mut(r);
        for t in 0..n_frames {
            let val = match mode {
                DeltaMode::Interp => {
                    if t < half {
                        let c = &left_coeffs[t];
                        let mut acc = 0.0_f64;
                        for (k, &ck) in c.iter().enumerate() {
                            acc += ck * f64::from(row[k]);
                        }
                        acc
                    } else if t + half >= n_frames {
                        let pos_idx = t + width - n_frames - (half + 1);
                        let c = &right_coeffs[pos_idx];
                        let start = n_frames - width;
                        let mut acc = 0.0_f64;
                        for (k, &ck) in c.iter().enumerate() {
                            acc += ck * f64::from(row[start + k]);
                        }
                        acc
                    } else {
                        let start = t - half;
                        let mut acc = 0.0_f64;
                        for (k, &ck) in center_coeffs.iter().enumerate() {
                            acc += ck * f64::from(row[start + k]);
                        }
                        acc
                    }
                }
                DeltaMode::Nearest => {
                    let mut acc = 0.0_f64;
                    for (k, &ck) in center_coeffs.iter().enumerate() {
                        let idx = (t as isize + k as isize - half_i).clamp(0, n_i - 1) as usize;
                        acc += ck * f64::from(row[idx]);
                    }
                    acc
                }
                DeltaMode::Mirror => {
                    let mut acc = 0.0_f64;
                    for (k, &ck) in center_coeffs.iter().enumerate() {
                        let idx = mirror_frame(t as isize + k as isize - half_i, n_frames);
                        acc += ck * f64::from(row[idx]);
                    }
                    acc
                }
                DeltaMode::Constant => {
                    let mut acc = 0.0_f64;
                    for (k, &ck) in center_coeffs.iter().enumerate() {
                        let idx = t as isize + k as isize - half_i;
                        if idx >= 0 && idx < n_i {
                            acc += ck * f64::from(row[idx as usize]);
                        }
                    }
                    acc
                }
                DeltaMode::Wrap => {
                    let mut acc = 0.0_f64;
                    for (k, &ck) in center_coeffs.iter().enumerate() {
                        let idx = (t as isize + k as isize - half_i).rem_euclid(n_i) as usize;
                        acc += ck * f64::from(row[idx]);
                    }
                    acc
                }
            };
            out_row[t] = val as Float;
        }
    }

    Ok(out)
}

/// Concatenate time-delayed copies of a `(n_features, n_frames)` matrix (Serrà et al. 2012 eq. 1).
///
/// Output has shape `(n_steps * n_features, n_frames)` where
/// `out[k * n_features + r, t] = data[r, t - k * delay]` for `k = 0..n_steps`.
/// Negative `delay` looks forward in time.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `data` is empty, `n_steps == 0`, `delay == 0`,
/// or `mode` is `StackPadMode::Constant(v)` with non-finite `v`.
pub fn stack_memory(
    data: ArrayView2<Float>,
    n_steps: usize,
    delay: isize,
    mode: StackPadMode,
) -> Result<Array2<Float>> {
    let (n_feat, n_frames) = data.dim();
    if n_feat == 0 || n_frames == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "data",
            reason: format!("must not be empty, got shape {:?}", data.dim()),
        });
    }
    if n_steps == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_steps",
            reason: "must be >= 1".into(),
        });
    }
    if delay == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "delay",
            reason: "must be != 0".into(),
        });
    }
    if let StackPadMode::Constant(v) = mode {
        if !v.is_finite() {
            return Err(SonaraError::InvalidParameter {
                param: "constant_value",
                reason: format!("must be finite, got {v}"),
            });
        }
    }

    let out_rows = n_steps
        .checked_mul(n_feat)
        .ok_or(SonaraError::InvalidParameter {
            param: "n_steps",
            reason: "n_steps * n_features overflows".into(),
        })?;
    let mut out = Array2::<Float>::zeros((out_rows, n_frames));
    let n_i = n_frames as isize;

    for step in 0..n_steps {
        let shift = (step as isize) * delay;
        let row_offset = step * n_feat;
        for t in 0..n_frames {
            let src_i = t as isize - shift;
            if src_i >= 0 && src_i < n_i {
                let src_u = src_i as usize;
                for r in 0..n_feat {
                    out[(row_offset + r, t)] = data[(r, src_u)];
                }
            } else {
                match mode {
                    StackPadMode::Constant(v) => {
                        for r in 0..n_feat {
                            out[(row_offset + r, t)] = v;
                        }
                    }
                    StackPadMode::Edge => {
                        let clamped = src_i.clamp(0, n_i - 1) as usize;
                        for r in 0..n_feat {
                            out[(row_offset + r, t)] = data[(r, clamped)];
                        }
                    }
                    StackPadMode::Reflect => {
                        let idx = mirror_frame(src_i, n_frames);
                        for r in 0..n_feat {
                            out[(row_offset + r, t)] = data[(r, idx)];
                        }
                    }
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_delta_ramp_quadratic_and_constant() {
        // Linear ramp 3*t + 7 -> interp gives exactly 3.0 on EVERY frame (edges included).
        let ramp = Array2::from_shape_fn((2, 20), |(r, t)| (r as Float + 1.0) * (3.0 * t as Float + 7.0));
        let d1 = delta(ramp.view(), 9, 1, None, DeltaMode::Interp).unwrap();
        for t in 0..20 {
            assert_abs_diff_eq!(d1[(0, t)], 3.0, epsilon = 1e-5);
            assert_abs_diff_eq!(d1[(1, t)], 6.0, epsilon = 1e-5);
        }
        // Nearest mode starts at 1.5, 2.0, 2.45, 2.8, 3.0 on row 0.
        let d1_near = delta(ramp.view(), 9, 1, None, DeltaMode::Nearest).unwrap();
        for (t, expected) in [1.5_f32, 2.0, 2.45, 2.8, 3.0].into_iter().enumerate() {
            assert_abs_diff_eq!(d1_near[(0, t)], expected, epsilon = 1e-5);
        }

        // Quadratic 2*t^2 - 5*t + 1 -> order 2 gives constant 4.0 everywhere in interp.
        let quad = Array2::from_shape_fn((1, 20), |(_, t)| {
            let tf = t as Float;
            2.0 * tf * tf - 5.0 * tf + 1.0
        });
        let d2 = delta(quad.view(), 9, 2, None, DeltaMode::Interp).unwrap();
        for t in 0..20 {
            assert_abs_diff_eq!(d2[(0, t)], 4.0, epsilon = 1e-4);
        }

        // Constant signal -> 0.0 in every mode.
        let c = Array2::from_elem((3, 15), 42.0);
        for mode in [
            DeltaMode::Interp,
            DeltaMode::Nearest,
            DeltaMode::Mirror,
            DeltaMode::Constant,
            DeltaMode::Wrap,
        ] {
            let dc = delta(c.view(), 5, 1, None, mode).unwrap();
            let check_range = if matches!(mode, DeltaMode::Constant) {
                2..13
            } else {
                0..15
            };
            for t in check_range {
                assert_abs_diff_eq!(dc[(0, t)], 0.0, epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_delta_invalid_args() {
        let x = Array2::from_elem((2, 10), 1.0);
        assert!(delta(x.view(), 4, 1, None, DeltaMode::Interp).is_err()); // even width
        assert!(delta(x.view(), 1, 1, None, DeltaMode::Interp).is_err()); // width < 3
        assert!(delta(x.view(), 5, 0, None, DeltaMode::Interp).is_err()); // order 0
        assert!(delta(x.view(), 3, 3, None, DeltaMode::Interp).is_err()); // order >= width
        assert!(delta(x.view(), 9, 2, Some(1), DeltaMode::Interp).is_err()); // polyorder < order
        assert!(delta(x.view(), 11, 1, None, DeltaMode::Interp).is_err()); // width > t in interp
        assert!(delta(x.view(), 11, 1, None, DeltaMode::Nearest).is_ok()); // allowed in nearest
        let mut nan_x = x.clone();
        nan_x[(0, 0)] = Float::NAN;
        assert!(delta(nan_x.view(), 5, 1, None, DeltaMode::Interp).is_err());
    }

    #[test]
    fn test_stack_memory_modes_and_edges() {
        let x = Array2::from_shape_fn((2, 5), |(r, t)| (r * 10 + t) as Float);
        // Positive delay = 2, n_steps = 3, constant 0.
        let s = stack_memory(x.view(), 3, 2, StackPadMode::Constant(0.0)).unwrap();
        assert_eq!(s.shape(), &[6, 5]);
        assert_eq!(s[(0, 4)], 4.0);
        assert_eq!(s[(2, 4)], 2.0);
        assert_eq!(s[(4, 4)], 0.0);
        assert_eq!(s[(2, 1)], 0.0); // t=1 - 2 = -1 -> pad 0

        // Negative delay = -1 (future).
        let sf = stack_memory(x.view(), 2, -1, StackPadMode::Edge).unwrap();
        assert_eq!(sf[(2, 0)], 1.0);
        assert_eq!(sf[(2, 4)], 4.0); // edge clamp

        // Reflect on t=1 repeats the single column.
        let one = Array2::from_elem((1, 1), 5.0);
        let sr1 = stack_memory(one.view(), 3, 1, StackPadMode::Reflect).unwrap();
        assert_eq!(sr1.as_slice().unwrap(), &[5.0, 5.0, 5.0]);

        // Reflect with reach longer than signal (t=3, values [0, 1, 2], n_steps=3, delay=1):
        // step 0: [0, 1, 2], step 1: [1, 0, 1], step 2: [2, 1, 0].
        let three = Array2::from_shape_vec((1, 3), vec![0.0, 1.0, 2.0]).unwrap();
        let sr3 = stack_memory(three.view(), 3, 1, StackPadMode::Reflect).unwrap();
        assert_eq!(sr3.row(0).to_vec(), vec![0.0, 1.0, 2.0]);
        assert_eq!(sr3.row(1).to_vec(), vec![1.0, 0.0, 1.0]);
        assert_eq!(sr3.row(2).to_vec(), vec![2.0, 1.0, 0.0]);

        // Invalid args
        assert!(stack_memory(x.view(), 0, 1, StackPadMode::Constant(0.0)).is_err());
        assert!(stack_memory(x.view(), 2, 0, StackPadMode::Constant(0.0)).is_err());
        assert!(stack_memory(Array2::zeros((0, 5)).view(), 2, 1, StackPadMode::Constant(0.0)).is_err());
    }
}
