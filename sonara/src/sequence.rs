//! Sequence alignment and dynamic programming algorithms.
//!
//! Dynamic Time Warping (DTW, subsequence DTW, Sakoe–Chiba band, weighted steps,
//! `path_to_steps`), Recurrence Quantification Analysis (L / S / Q modes with
//! backtracking per Serrà, Serra & Andrzejak 2009), Viterbi decoding, and
//! transition matrix construction.
//!
//! Standalone toolbox functions; not called by `sonara::analyze` (except `viterbi`
//! called by standalone `core::pitch::pyin`).

use std::collections::BTreeMap;

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::{Result, SonaraError};
use crate::types::Float;
use crate::util::utils;

// ============================================================
// Dynamic Time Warping
// ============================================================

/// Matrix and warping/alignment path returned by [`dtw`], [`dtw_with_options`], and [`rqa`].
pub type AlignmentResult = (Array2<Float>, Vec<(usize, usize)>);

/// Configuration for [`dtw_with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DtwOptions<'a> {
    /// Allowed `(di, dj)` step sizes; `None` uses `[(1, 1), (0, 1), (1, 0)]`.
    pub step_sizes: Option<&'a [(usize, usize)]>,
    /// Additive weights per step (length must match `step_sizes`); `None` uses `0.0`.
    pub weights_add: Option<&'a [Float]>,
    /// Multiplicative weights per step (length must match `step_sizes`); `None` uses `1.0`.
    pub weights_mul: Option<&'a [Float]>,
    /// Subsequence alignment: fixed free start `D[0, j] = C[0, j]` (FMP 7.2.3),
    /// backtracks from last-row minimum to row 0 without transposing tall matrices.
    pub subseq: bool,
    /// Restrict alignment to the inclusive Sakoe–Chiba band via [`utils::fill_off_diagonal`].
    /// Cannot be combined with `subseq = true`.
    pub global_constraints: bool,
    /// Sakoe–Chiba band radius fraction in `[0, ∞)` (used when `global_constraints == true`).
    pub band_rad: Float,
}

impl Default for DtwOptions<'_> {
    fn default() -> Self {
        Self {
            step_sizes: None,
            weights_add: None,
            weights_mul: None,
            subseq: false,
            global_constraints: false,
            band_rad: 0.25,
        }
    }
}

const DEFAULT_DTW_STEPS: [(usize, usize); 3] = [(1, 1), (0, 1), (1, 0)];

/// Dynamic Time Warping with default options (and optional custom step sizes).
///
/// Delegates to [`dtw_with_options`]. Returns `(accumulated_cost_matrix, optimal_path)`
/// with the path ordered start-to-end.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] under the same conditions as [`dtw_with_options`].
pub fn dtw(
    c: ArrayView2<Float>,
    step_sizes_sigma: Option<&[(usize, usize)]>,
) -> Result<AlignmentResult> {
    dtw_with_options(
        c,
        DtwOptions {
            step_sizes: step_sizes_sigma,
            ..DtwOptions::default()
        },
    )
}

/// Dynamic Time Warping with full options (subsequence alignment, Sakoe–Chiba band,
/// additive/multiplicative step weights, and stored-step backtracking; FMP 3.2.2 & 7.2.3).
///
/// Returns `(accumulated_cost_matrix, optimal_path)` with the path ordered start-to-end.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `c` is empty or contains `NaN` / `-inf`,
/// `subseq && global_constraints`, `step_sizes` is empty or contains `(0, 0)`, weights have
/// mismatched lengths or contain `NaN` / `-inf`, `band_rad < 0` or `NaN`, or no finite path
/// reaches the end.
pub fn dtw_with_options(
    c: ArrayView2<Float>,
    options: DtwOptions<'_>,
) -> Result<AlignmentResult> {
    let (n, m) = c.dim();
    if n == 0 || m == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "C",
            reason: format!("cost matrix must be non-empty, got shape {:?}", c.dim()),
        });
    }
    if c.iter().any(|&v| v.is_nan() || v == Float::NEG_INFINITY) {
        return Err(SonaraError::InvalidParameter {
            param: "C",
            reason: "cost matrix must not contain NaN or -inf".into(),
        });
    }
    if options.subseq && options.global_constraints {
        return Err(SonaraError::InvalidParameter {
            param: "global_constraints",
            reason: "global_constraints (band_rad) cannot be combined with subseq".into(),
        });
    }

    let steps: &[(usize, usize)] = match options.step_sizes {
        Some(s) => {
            if s.is_empty() {
                return Err(SonaraError::InvalidParameter {
                    param: "step_sizes",
                    reason: "must not be empty".into(),
                });
            }
            if s.iter().any(|&(di, dj)| di == 0 && dj == 0) {
                return Err(SonaraError::InvalidParameter {
                    param: "step_sizes",
                    reason: "step (0, 0) is not allowed".into(),
                });
            }
            s
        }
        None => &DEFAULT_DTW_STEPS,
    };

    let w_add: Vec<Float> = match options.weights_add {
        Some(w) => {
            if w.len() != steps.len() {
                return Err(SonaraError::InvalidParameter {
                    param: "weights_add",
                    reason: format!("length {} must match step_sizes length {}", w.len(), steps.len()),
                });
            }
            if w.iter().any(|&v| v.is_nan() || v == Float::NEG_INFINITY) {
                return Err(SonaraError::InvalidParameter {
                    param: "weights_add",
                    reason: "must not contain NaN or -inf".into(),
                });
            }
            w.to_vec()
        }
        None => vec![0.0; steps.len()],
    };
    let w_mul: Vec<Float> = match options.weights_mul {
        Some(w) => {
            if w.len() != steps.len() {
                return Err(SonaraError::InvalidParameter {
                    param: "weights_mul",
                    reason: format!("length {} must match step_sizes length {}", w.len(), steps.len()),
                });
            }
            if w.iter().any(|&v| v.is_nan() || v == Float::NEG_INFINITY) {
                return Err(SonaraError::InvalidParameter {
                    param: "weights_mul",
                    reason: "must not contain NaN or -inf".into(),
                });
            }
            w.to_vec()
        }
        None => vec![1.0; steps.len()],
    };

    let banded_owned;
    let c_eff: ArrayView2<Float> = if options.global_constraints {
        banded_owned = utils::fill_off_diagonal(c, options.band_rad, Float::INFINITY)?;
        banded_owned.view()
    } else {
        c
    };

    let c_cow = c_eff.as_standard_layout();
    let c_raw = c_cow.as_slice().expect("standard layout is contiguous");

    let mut d = Array2::<Float>::from_elem((n, m), Float::INFINITY);
    let d_raw = d.as_slice_mut().expect("fresh Array2 is contiguous");
    let mut backptr = vec![-1_i32; n * m];

    let start_row = if options.subseq {
        // Fixed row 0 per FMP 7.2.3: no horizontal steps allowed inside row 0.
        d_raw[..m].copy_from_slice(&c_raw[..m]);
        1usize
    } else {
        d_raw[0] = c_raw[0];
        0usize
    };

    let is_default_unweighted = options.step_sizes.is_none()
        && options.weights_add.is_none()
        && options.weights_mul.is_none();

    if is_default_unweighted {
        if !options.subseq {
            for j in 1..m {
                let prev = d_raw[j - 1];
                if prev.is_finite() {
                    d_raw[j] = prev + c_raw[j];
                    backptr[j] = 1; // (0, 1)
                }
            }
        }
        for i in 1..n {
            let row_off = i * m;
            let prev_off = (i - 1) * m;
            let up0 = d_raw[prev_off];
            if up0.is_finite() {
                d_raw[row_off] = up0 + c_raw[row_off];
                backptr[row_off] = 2; // (1, 0)
            }
            for j in 1..m {
                let diag = d_raw[prev_off + j - 1];
                let left = d_raw[row_off + j - 1];
                let up = d_raw[prev_off + j];
                // Step tie order: 0=(1,1), 1=(0,1), 2=(1,0).
                let mut best = diag;
                let mut best_k = 0_i32;
                if left < best {
                    best = left;
                    best_k = 1;
                }
                if up < best {
                    best = up;
                    best_k = 2;
                }
                if best.is_finite() {
                    d_raw[row_off + j] = best + c_raw[row_off + j];
                    backptr[row_off + j] = best_k;
                }
            }
        }
    } else {
        for i in start_row..n {
            let row_off = i * m;
            for j in 0..m {
                if !options.subseq && i == 0 && j == 0 {
                    continue;
                }
                let cij = c_raw[row_off + j];
                if !cij.is_finite() {
                    continue;
                }
                let mut best = Float::INFINITY;
                let mut best_k = -1_i32;
                for (k, &(di, dj)) in steps.iter().enumerate() {
                    if i >= di && j >= dj {
                        let prev = d_raw[(i - di) * m + (j - dj)];
                        if !prev.is_finite() {
                            continue;
                        }
                        let cand = prev + w_mul[k] * cij + w_add[k];
                        if cand < best {
                            best = cand;
                            best_k = k as i32;
                        }
                    }
                }
                if best_k >= 0 {
                    d_raw[row_off + j] = best;
                    backptr[row_off + j] = best_k;
                }
            }
        }
    }

    // Choose end cell and verify reachability.
    let (mut ci, mut cj) = if options.subseq {
        let last_row = &d_raw[(n - 1) * m..n * m];
        let mut best_j = 0usize;
        let mut best_val = Float::INFINITY;
        for (j, &v) in last_row.iter().enumerate() {
            if v < best_val {
                best_val = v;
                best_j = j;
            }
        }
        (n - 1, best_j)
    } else {
        (n - 1, m - 1)
    };

    if !d_raw[ci * m + cj].is_finite() {
        return Err(SonaraError::InvalidParameter {
            param: "C",
            reason: "no finite warping path reaches the end".into(),
        });
    }

    let mut path = Vec::with_capacity(n.max(m));
    path.push((ci, cj));
    while ci > 0 || (!options.subseq && cj > 0) {
        let k = backptr[ci * m + cj];
        if k < 0 {
            return Err(SonaraError::InvalidParameter {
                param: "C",
                reason: "no finite warping path reaches the start".into(),
            });
        }
        let (di, dj) = steps[k as usize];
        ci -= di;
        cj -= dj;
        path.push((ci, cj));
    }
    path.reverse();

    Ok((d, path))
}

/// Backtrack through an accumulated cost matrix `d` using unweighted step sizes.
///
/// Note: for weighted DTW steps, use the path returned directly by [`dtw_with_options`],
/// which backtracks via stored per-cell step indices.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `d` is empty, `step_sizes` is empty or contains
/// `(0, 0)`, or no finite predecessor exists along the path.
pub fn dtw_backtracking(
    d: ArrayView2<Float>,
    step_sizes: &[(usize, usize)],
) -> Result<Vec<(usize, usize)>> {
    let (n, m) = d.dim();
    if n == 0 || m == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "D",
            reason: format!("must not be empty, got shape {:?}", d.dim()),
        });
    }
    if step_sizes.is_empty() || step_sizes.iter().any(|&(di, dj)| di == 0 && dj == 0) {
        return Err(SonaraError::InvalidParameter {
            param: "step_sizes",
            reason: "must be non-empty and must not contain (0, 0)".into(),
        });
    }
    if !d[(n - 1, m - 1)].is_finite() {
        return Err(SonaraError::InvalidParameter {
            param: "D",
            reason: "terminal cell is not finite".into(),
        });
    }

    let mut path = Vec::with_capacity(n.max(m));
    let mut i = n - 1;
    let mut j = m - 1;
    path.push((i, j));

    while i > 0 || j > 0 {
        let mut best_cost = Float::INFINITY;
        let mut best_step: Option<(usize, usize)> = None;

        for &(di, dj) in step_sizes {
            if i >= di && j >= dj {
                let cost = d[(i - di, j - dj)];
                if cost < best_cost {
                    best_cost = cost;
                    best_step = Some((di, dj));
                }
            }
        }

        let Some((di, dj)) = best_step else {
            return Err(SonaraError::InvalidParameter {
                param: "D",
                reason: format!("no valid predecessor from ({i}, {j})"),
            });
        };
        i -= di;
        j -= dj;
        path.push((i, j));
    }

    path.reverse();
    Ok(path)
}

/// Convert a DTW warping path into fractional alignment steps (librosa `sequence.path_to_steps`).
///
/// Maps each target coordinate `m` from `m_min..=m_max` to the **smallest** paired source
/// coordinate `n` (invariant to path order), linearly interpolating skipped target indices.
/// When `inverse` is true, swaps the roles of source (`p.0`) and target (`p.1`).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `path` is empty.
pub fn path_to_steps(path: &[(usize, usize)], inverse: bool) -> Result<Array1<Float>> {
    if path.is_empty() {
        return Err(SonaraError::InvalidParameter {
            param: "path",
            reason: "must not be empty".into(),
        });
    }
    let mut min_for_target: BTreeMap<usize, usize> = BTreeMap::new();
    for &(r, c) in path {
        let (src, dst) = if inverse { (c, r) } else { (r, c) };
        min_for_target
            .entry(dst)
            .and_modify(|cur| {
                if src < *cur {
                    *cur = src;
                }
            })
            .or_insert(src);
    }

    let xs: Vec<usize> = min_for_target.keys().copied().collect();
    let ys: Vec<f64> = min_for_target.values().map(|&v| v as f64).collect();
    let x_start = xs[0];
    let x_end = *xs.last().expect("non-empty path has last key");
    let out_len = x_end - x_start + 1;
    let mut out = Array1::<Float>::zeros(out_len);

    let mut seg = 0usize;
    for offset in 0..out_len {
        let x = x_start + offset;
        while seg + 1 < xs.len() && xs[seg + 1] < x {
            seg += 1;
        }
        if x == xs[seg] {
            out[offset] = ys[seg] as Float;
        } else if seg + 1 < xs.len() && x == xs[seg + 1] {
            out[offset] = ys[seg + 1] as Float;
        } else {
            let x0 = xs[seg] as f64;
            let x1 = xs[seg + 1] as f64;
            let y0 = ys[seg];
            let y1 = ys[seg + 1];
            let frac = (x as f64 - x0) / (x1 - x0);
            out[offset] = (y0 + frac * (y1 - y0)) as Float;
        }
    }

    Ok(out)
}

// ============================================================
// Recurrence Quantification Analysis (L / S / Q modes)
// ============================================================

const RQA_PTR_NONE: u8 = 0;
const RQA_PTR_START: u8 = 1;
const RQA_PTR_DIAG: u8 = 2;
const RQA_PTR_KNIGHT_LEFT: u8 = 3; // (-1, -2)
const RQA_PTR_KNIGHT_UP: u8 = 4; // (-2, -1)

/// Recurrence Quantification Analysis in L, S, and Q modes
/// (Serrà, Serra & Andrzejak, NJP 2009 eq. 3–6).
///
/// - `gap_onset`, `gap_extend`: gap penalties (`+inf` disables gaps, recovering L/S modes;
///   defaults `1.0, 1.0`; Serrà et al. 2009 sec. 4.1 optimal cover-song values: `5.0, 0.5`).
/// - `knight_moves`: when `false`, only diagonal step `(-1, -1)` (L-mode / gapped L-mode);
///   when `true`, adds knight moves `(-1, -2)` and `(-2, -1)` (S/Q modes).
/// - `backtrack`: when `true`, returns the optimal start-to-end alignment path from the
///   first maximum in row-major order (empty if max score is 0).
///
/// Cells outside the matrix are treated as `(score = 0, R = 0)` so eq. (3)–(6) apply
/// uniformly across all cells. Gap penalty selection branches on predecessor match state
/// (safe with a single `+inf` penalty) and stores explicit predecessor codes (avoiding
/// librosa's column-1 backtracking defect).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `sim` is empty or contains negative/`NaN`
/// values, or if `gap_onset` or `gap_extend` is negative or `NaN`.
pub fn rqa(
    sim: ArrayView2<Float>,
    gap_onset: Float,
    gap_extend: Float,
    knight_moves: bool,
    backtrack: bool,
) -> Result<AlignmentResult> {
    let (n, m) = sim.dim();
    if n == 0 || m == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "sim",
            reason: format!("must not be empty, got shape {:?}", sim.dim()),
        });
    }
    if sim.iter().any(|&v| v.is_nan() || v < 0.0) {
        return Err(SonaraError::InvalidParameter {
            param: "sim",
            reason: "must contain only non-negative non-NaN values".into(),
        });
    }
    if gap_onset.is_nan() || gap_onset < 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "gap_onset",
            reason: format!("must be >= 0 and not NaN, got {gap_onset}"),
        });
    }
    if gap_extend.is_nan() || gap_extend < 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "gap_extend",
            reason: format!("must be >= 0 and not NaN, got {gap_extend}"),
        });
    }

    let onset_f = f64::from(gap_onset);
    let extend_f = f64::from(gap_extend);

    let preds: &[(usize, usize, u8)] = if knight_moves {
        &[
            (1, 1, RQA_PTR_DIAG),
            (1, 2, RQA_PTR_KNIGHT_LEFT),
            (2, 1, RQA_PTR_KNIGHT_UP),
        ]
    } else {
        &[(1, 1, RQA_PTR_DIAG)]
    };

    let mut score_f64 = vec![0.0_f64; n * m];
    let mut ptr = if backtrack {
        vec![RQA_PTR_NONE; n * m]
    } else {
        Vec::new()
    };

    let mut max_score = 0.0_f64;
    let mut max_i = 0usize;
    let mut max_j = 0usize;

    for i in 0..n {
        let row_off = i * m;
        for j in 0..m {
            let s = f64::from(sim[(i, j)]);
            let (cell_val, cell_ptr) = if s > 0.0 {
                let mut best_prev = 0.0_f64;
                let mut best_p = RQA_PTR_START;
                for &(di, dj, code) in preds {
                    if i >= di && j >= dj {
                        let prev = score_f64[(i - di) * m + (j - dj)];
                        if prev > best_prev {
                            best_prev = prev;
                            best_p = code;
                        }
                    }
                }
                (best_prev + s, best_p)
            } else {
                let mut best_val = 0.0_f64;
                let mut best_p = RQA_PTR_NONE;
                for &(di, dj, code) in preds {
                    if i >= di && j >= dj {
                        let pi = i - di;
                        let pj = j - dj;
                        let prev = score_f64[pi * m + pj];
                        if prev <= 0.0 {
                            continue;
                        }
                        let pen = if sim[(pi, pj)] > 0.0 {
                            onset_f
                        } else {
                            extend_f
                        };
                        if pen.is_infinite() {
                            continue;
                        }
                        let cand = prev - pen;
                        if cand > best_val {
                            best_val = cand;
                            best_p = code;
                        }
                    }
                }
                (best_val, best_p)
            };

            score_f64[row_off + j] = cell_val;
            if backtrack {
                ptr[row_off + j] = cell_ptr;
            }
            if cell_val > max_score {
                max_score = cell_val;
                max_i = i;
                max_j = j;
            }
        }
    }

    let mut path = Vec::new();
    if backtrack && max_score > 0.0 {
        let mut ci = max_i;
        let mut cj = max_j;
        loop {
            let code = ptr[ci * m + cj];
            if code == RQA_PTR_NONE {
                break;
            }
            path.push((ci, cj));
            match code {
                RQA_PTR_START => break,
                RQA_PTR_DIAG => {
                    ci -= 1;
                    cj -= 1;
                }
                RQA_PTR_KNIGHT_LEFT => {
                    ci -= 1;
                    cj -= 2;
                }
                RQA_PTR_KNIGHT_UP => {
                    ci -= 2;
                    cj -= 1;
                }
                _ => break,
            }
        }
        path.reverse();
    }

    let score = Array2::from_shape_vec(
        (n, m),
        score_f64.into_iter().map(|v| v as Float).collect(),
    )
    .expect("shape matches n * m");
    Ok((score, path))
}

// ============================================================
// Viterbi algorithm
// ============================================================

/// 8-lane SIMD-friendly `argmax_i (prev[i] + trans_col[i])` with exact
/// lowest-index tie-breaking identical to a sequential `0..n` scan.
#[inline]
fn argmax_sum(prev: &[Float], trans_col: &[Float]) -> (Float, usize) {
    const LANES: usize = 8;
    if prev.len() < 2 * LANES {
        let mut best_val = Float::NEG_INFINITY;
        let mut best_state = 0usize;
        for (i, (&p, &tr)) in prev.iter().zip(trans_col).enumerate() {
            let v = p + tr;
            if v > best_val {
                best_val = v;
                best_state = i;
            }
        }
        return (best_val, best_state);
    }
    let mut best_vals = [Float::NEG_INFINITY; LANES];
    let mut best_idxs = [0usize; LANES];
    let (p_chunks, p_rem) = prev.as_chunks::<LANES>();
    let (t_chunks, t_rem) = trans_col.as_chunks::<LANES>();
    for (ci, (pc, tc)) in p_chunks.iter().zip(t_chunks).enumerate() {
        let base = ci * LANES;
        for lane in 0..LANES {
            let v = pc[lane] + tc[lane];
            if v > best_vals[lane] {
                best_vals[lane] = v;
                best_idxs[lane] = base + lane;
            }
        }
    }
    let mut best_val = Float::NEG_INFINITY;
    let mut best_state = 0usize;
    for lane in 0..LANES {
        let v = best_vals[lane];
        let idx = best_idxs[lane];
        if v > best_val || (v == best_val && idx < best_state) {
            best_val = v;
            best_state = idx;
        }
    }
    let rem_base = p_chunks.len() * LANES;
    for (offset, (&p, &tr)) in p_rem.iter().zip(t_rem).enumerate() {
        let v = p + tr;
        if v > best_val {
            best_val = v;
            best_state = rem_base + offset;
        }
    }
    (best_val, best_state)
}

/// Viterbi decoding for Hidden Markov Models.
///
/// Finds the most likely state sequence given observations.
///
/// - `log_prob`: Log observation probabilities, shape `(n_states, n_frames)`.
///   `log_prob[(s, t)]` = log P(observation_t | state_s)
/// - `log_trans`: Log transition matrix, shape `(n_states, n_states)`.
///   `log_trans[(i, j)]` = log P(state_j | state_i)
/// - `log_init`: Log initial state distribution, shape `(n_states,)`.
///
/// Returns the most likely state sequence of length `n_frames`.
pub fn viterbi(
    log_prob: ArrayView2<Float>,
    log_trans: ArrayView2<Float>,
    log_init: Option<ArrayView1<Float>>,
) -> Result<Array1<usize>> {
    let n_states = log_prob.nrows();
    let n_frames = log_prob.ncols();

    if n_states == 0 || n_frames == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "log_prob",
            reason: "must be non-empty".into(),
        });
    }
    if log_trans.nrows() != n_states || log_trans.ncols() != n_states {
        return Err(SonaraError::ShapeMismatch {
            expected: format!("({n_states}, {n_states})"),
            got: format!("({}, {})", log_trans.nrows(), log_trans.ncols()),
        });
    }
    if let Some(init) = log_init.filter(|init| init.len() != n_states) {
        return Err(SonaraError::ShapeMismatch {
            expected: format!("log_init of length {n_states}"),
            got: format!("{}", init.len()),
        });
    }

    let mut log_trans_t = vec![Float::NEG_INFINITY; n_states * n_states];
    for i in 0..n_states {
        for j in 0..n_states {
            log_trans_t[j * n_states + i] = log_trans[(i, j)];
        }
    }

    let uniform_init = -(n_states as Float).ln();
    let mut prev_col = vec![Float::NEG_INFINITY; n_states];
    let mut curr_col = vec![Float::NEG_INFINITY; n_states];
    for s in 0..n_states {
        let init = match &log_init {
            Some(p) => p[s],
            None => uniform_init,
        };
        prev_col[s] = init + log_prob[(s, 0)];
    }

    let mut states = Array1::<usize>::zeros(n_frames);
    if n_states <= u32::MAX as usize {
        let mut backptr = vec![0_u32; n_frames * n_states];
        for t in 1..n_frames {
            let bp_row = &mut backptr[t * n_states..(t + 1) * n_states];
            for j in 0..n_states {
                let trans_col = &log_trans_t[j * n_states..(j + 1) * n_states];
                let (best_val, best_state) = argmax_sum(&prev_col, trans_col);
                curr_col[j] = best_val + log_prob[(j, t)];
                bp_row[j] = best_state as u32;
            }
            std::mem::swap(&mut prev_col, &mut curr_col);
        }

        let mut best_final = 0usize;
        let mut best_val = Float::NEG_INFINITY;
        for (s, &v) in prev_col.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_final = s;
            }
        }
        states[n_frames - 1] = best_final;
        for t in (0..n_frames - 1).rev() {
            states[t] = backptr[(t + 1) * n_states + states[t + 1]] as usize;
        }
    } else {
        let mut backptr = vec![0usize; n_frames * n_states];
        for t in 1..n_frames {
            let bp_row = &mut backptr[t * n_states..(t + 1) * n_states];
            for j in 0..n_states {
                let trans_col = &log_trans_t[j * n_states..(j + 1) * n_states];
                let (best_val, best_state) = argmax_sum(&prev_col, trans_col);
                curr_col[j] = best_val + log_prob[(j, t)];
                bp_row[j] = best_state;
            }
            std::mem::swap(&mut prev_col, &mut curr_col);
        }

        let mut best_final = 0usize;
        let mut best_val = Float::NEG_INFINITY;
        for (s, &v) in prev_col.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_final = s;
            }
        }
        states[n_frames - 1] = best_final;
        for t in (0..n_frames - 1).rev() {
            states[t] = backptr[(t + 1) * n_states + states[t + 1]];
        }
    }

    Ok(states)
}

/// Viterbi decoding with discriminative (per-frame) transition probabilities.
pub fn viterbi_discriminative(
    log_prob: ArrayView2<Float>,
    log_trans: ArrayView2<Float>,
    log_init: Option<ArrayView1<Float>>,
) -> Result<Array1<usize>> {
    viterbi(log_prob, log_trans, log_init)
}

/// Binary-state Viterbi for onset/offset detection.
pub fn viterbi_binary(
    log_prob: ArrayView2<Float>,
    log_trans: ArrayView2<Float>,
) -> Result<Array1<bool>> {
    if log_prob.nrows() != 2 {
        return Err(SonaraError::InvalidParameter {
            param: "log_prob",
            reason: "binary Viterbi requires exactly 2 states".into(),
        });
    }

    let states = viterbi(log_prob, log_trans, None)?;
    Ok(states.mapv(|s| s == 1))
}

// ============================================================
// Transition matrices
// ============================================================

/// Uniform transition matrix: all transitions equally likely.
pub fn transition_uniform(n_states: usize) -> Array2<Float> {
    Array2::from_elem((n_states, n_states), 1.0 / n_states as Float)
}

/// Self-loop transition matrix.
pub fn transition_loop(n_states: usize, prob: Float) -> Array2<Float> {
    let mut trans = Array2::<Float>::zeros((n_states, n_states));

    for i in 0..n_states {
        trans[(i, i)] = prob;
        if i + 1 < n_states {
            trans[(i, i + 1)] = 1.0 - prob;
        } else {
            trans[(i, i)] = 1.0;
        }
    }

    trans
}

/// Cyclic transition matrix.
pub fn transition_cycle(n_states: usize, prob: Float) -> Array2<Float> {
    let mut trans = Array2::<Float>::zeros((n_states, n_states));

    for i in 0..n_states {
        trans[(i, i)] = prob;
        trans[(i, (i + 1) % n_states)] += 1.0 - prob;
    }

    trans
}

/// Local (banded) transition matrix.
pub fn transition_local(n_states: usize, width: usize) -> Array2<Float> {
    let half = width / 2;
    let mut trans = Array2::from_shape_fn((n_states, n_states), |(i, j)| {
        (half + 1).saturating_sub(i.abs_diff(j)) as Float
    });

    for mut row in trans.rows_mut() {
        let sum = row.sum();
        row /= sum;
    }

    trans
}

// ============================================================
// Tests
// ============================================================

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn test_dtw_identity() {
        let c = Array2::from_shape_fn((5, 5), |(i, j)| if i == j { 0.0 } else { 1.0 });
        let (d, path) = dtw(c.view(), None).unwrap();
        assert_abs_diff_eq!(d[(4, 4)], 0.0, epsilon = 1e-5);
        for (i, j) in &path {
            assert_eq!(i, j);
        }
    }

    #[test]
    fn test_dtw_known() {
        let c = Array2::from_shape_vec(
            (3, 4),
            vec![1.0, 1.0, 2.0, 3.0, 1.0, 0.0, 1.0, 2.0, 2.0, 1.0, 0.0, 1.0],
        )
        .unwrap();
        let (d, path) = dtw(c.view(), None).unwrap();
        assert_eq!(path[0], (0, 0));
        assert_eq!(*path.last().unwrap(), (2, 3));
        assert!(d[(2, 3)] < 10.0);
    }

    #[test]
    fn test_dtw_subseq_band_weights_and_validation() {
        // Embedded 30-frame query at columns 50..80 inside 150-frame target.
        let c = Array2::from_shape_fn((30, 150), |(i, j)| {
            if (50..80).contains(&j) && j - 50 == i {
                0.0
            } else {
                1.0
            }
        });
        let (d, path) = dtw_with_options(
            c.view(),
            DtwOptions {
                subseq: true,
                ..DtwOptions::default()
            },
        )
        .unwrap();
        assert_eq!(path.len(), 30);
        assert_eq!(path[0], (0, 50));
        assert_eq!(*path.last().unwrap(), (29, 79));
        assert_abs_diff_eq!(d[(29, 79)], 0.0, epsilon = 1e-6);

        // Tall C (7x4) with subseq never swaps columns.
        let tall = Array2::from_shape_fn((7, 4), |(i, j)| ((i as Float) - (j as Float)).abs());
        let (_dt, pt) = dtw_with_options(
            tall.view(),
            DtwOptions {
                subseq: true,
                ..DtwOptions::default()
            },
        )
        .unwrap();
        assert_eq!(pt[0].0, 0);
        assert_eq!(pt.last().unwrap().0, 6);
        assert!(pt.iter().all(|&(r, col)| r < 7 && col < 4));

        // Band with band_rad=0.05 on 10x10 keeps diagonal (unlike librosa).
        let id = Array2::from_shape_fn((10, 10), |(i, j)| if i == j { 0.0 } else { 1.0 });
        let (db, pb) = dtw_with_options(
            id.view(),
            DtwOptions {
                global_constraints: true,
                band_rad: 0.05,
                ..DtwOptions::default()
            },
        )
        .unwrap();
        assert_abs_diff_eq!(db[(9, 9)], 0.0, epsilon = 1e-6);
        assert_eq!(pb.len(), 10);

        // Weighted DTW first cell unweighted (mul=2, add=1 -> D[0,0] = C[0,0]).
        let small = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let (dw, _) = dtw_with_options(
            small.view(),
            DtwOptions {
                weights_add: Some(&[1.0, 1.0, 1.0]),
                weights_mul: Some(&[2.0, 2.0, 2.0]),
                ..DtwOptions::default()
            },
        )
        .unwrap();
        assert_abs_diff_eq!(dw[(0, 0)], 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(dw[(0, 1)], 6.0, epsilon = 1e-6);
        assert_abs_diff_eq!(dw[(1, 0)], 8.0, epsilon = 1e-6);
        assert_abs_diff_eq!(dw[(1, 1)], 10.0, epsilon = 1e-6);

        // Invalid: band + subseq, NaN in C, (0, 0) step, empty C.
        assert!(dtw_with_options(
            id.view(),
            DtwOptions {
                subseq: true,
                global_constraints: true,
                ..DtwOptions::default()
            }
        )
        .is_err());
        let mut nan_c = id.clone();
        nan_c[(2, 2)] = Float::NAN;
        assert!(dtw(nan_c.view(), None).is_err());
        assert!(dtw(id.view(), Some(&[(0, 0), (1, 1)])).is_err());
    }

    #[test]
    fn test_path_to_steps() {
        let path = vec![(0, 0), (1, 0), (2, 0), (3, 1), (4, 3), (4, 4)];
        let steps = path_to_steps(&path, false).unwrap();
        // Smallest n for m=0 is 0; m=1 -> 3; m=2 interpolated -> 3.5; m=3 -> 4; m=4 -> 4.
        assert_eq!(steps.to_vec(), vec![0.0, 3.0, 3.5, 4.0, 4.0]);
        // Reversed path produces the exact same steps!
        let mut rev = path.clone();
        rev.reverse();
        assert_eq!(path_to_steps(&rev, false).unwrap(), steps);
        assert!(path_to_steps(&[], false).is_err());
    }

    #[test]
    fn test_rqa_l_s_q_and_librosa_bug_cases() {
        // Identity 5x5 -> L-mode diagonal counts 1..=5.
        let id = Array2::from_shape_fn((5, 5), |(i, j)| if i == j { 1.0 } else { 0.0 });
        let (score, path) = rqa(id.view(), Float::INFINITY, Float::INFINITY, false, true).unwrap();
        for i in 0..5 {
            assert_abs_diff_eq!(score[(i, i)], (i + 1) as Float, epsilon = 1e-5);
        }
        assert_eq!(path, vec![(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]);

        // 20-frame diagonal missing cell 10 with gap_onset=5, gap_extend=0.5 -> end score 14.0.
        let mut d20 = Array2::from_shape_fn((20, 20), |(i, j)| if i == j { 1.0 } else { 0.0 });
        d20[(10, 10)] = 0.0;
        let (s1, p1) = rqa(d20.view(), 5.0, 0.5, true, true).unwrap();
        assert_abs_diff_eq!(s1[(19, 19)], 14.0, epsilon = 1e-5);
        assert_eq!(p1.len(), 20);

        // 3-frame dropout [10, 11, 12]: knight moves bridge in 2 gap cells -> 11.5 (not 11.0).
        d20[(11, 11)] = 0.0;
        d20[(12, 12)] = 0.0;
        let (s3, _) = rqa(d20.view(), 5.0, 0.5, true, true).unwrap();
        assert_abs_diff_eq!(s3[(19, 19)], 11.5, epsilon = 1e-5);

        // Librosa col-1 bug regression: 3x3 with ones at (0,0) and (2,1) -> [(0,0), (2,1)].
        let mut col1 = Array2::<Float>::zeros((3, 3));
        col1[(0, 0)] = 1.0;
        col1[(2, 1)] = 1.0;
        let (sc, pc) = rqa(col1.view(), 1.0, 1.0, true, true).unwrap();
        assert_abs_diff_eq!(sc[(2, 1)], 2.0, epsilon = 1e-5);
        assert_eq!(pc, vec![(0, 0), (2, 1)]);

        // Librosa single-inf bug regression: gap_onset=1, gap_extend=inf on run of 4 + miss -> 3.0.
        let mut single_inf = Array2::from_shape_fn((6, 6), |(i, j)| if i == j { 1.0 } else { 0.0 });
        single_inf[(4, 4)] = 0.0;
        let (si, _) = rqa(single_inf.view(), 1.0, Float::INFINITY, false, true).unwrap();
        assert_abs_diff_eq!(si[(4, 4)], 3.0, epsilon = 1e-5);
        assert_abs_diff_eq!(si[(5, 5)], 4.0, epsilon = 1e-5);

        // Invalid inputs
        assert!(rqa(id.view(), -1.0, 1.0, true, true).is_err());
        assert!(rqa(id.view(), 1.0, Float::NAN, true, true).is_err());
        let mut neg = id.clone();
        neg[(0, 0)] = -0.5;
        assert!(rqa(neg.view(), 1.0, 1.0, true, true).is_err());
    }

    #[test]
    fn test_viterbi_known_hmm() {
        let log_prob = Array2::from_shape_vec(
            (2, 5),
            vec![
                0.0_f32.ln_1p(),
                -5.0,
                0.0_f32.ln_1p(),
                -5.0,
                0.0_f32.ln_1p(),
                -5.0,
                0.0_f32.ln_1p(),
                -5.0,
                0.0_f32.ln_1p(),
                -5.0,
            ],
        )
        .unwrap();
        let log_trans = Array2::from_shape_vec(
            (2, 2),
            vec![
                (-0.1_f32).ln_1p(),
                -2.0_f32,
                -2.0_f32,
                (-0.1_f32).ln_1p(),
            ],
        )
        .unwrap();
        let states = viterbi(log_prob.view(), log_trans.view(), None).unwrap();
        assert_eq!(states.len(), 5);
        assert_eq!(states[0], 0);
        for wrong in [1, 3] {
            let init = Array1::zeros(wrong);
            assert!(viterbi(log_prob.view(), log_trans.view(), Some(init.view())).is_err());
        }
    }

    #[test]
    fn test_viterbi_single_state() {
        let log_prob = Array2::from_elem((1, 10), 0.0);
        let log_trans = Array2::from_elem((1, 1), 0.0);
        let states = viterbi(log_prob.view(), log_trans.view(), None).unwrap();
        for &s in states.iter() {
            assert_eq!(s, 0);
        }
    }

    #[test]
    fn test_viterbi_binary() {
        let log_prob = Array2::from_shape_vec(
            (2, 6),
            vec![
                0.0, 0.0, -10.0, -10.0, 0.0, 0.0, -10.0, -10.0, 0.0, 0.0, -10.0, -10.0,
            ],
        )
        .unwrap();
        let log_trans = Array2::from_shape_vec((2, 2), vec![-0.1, -3.0, -3.0, -0.1]).unwrap();
        let states = viterbi_binary(log_prob.view(), log_trans.view()).unwrap();
        assert_eq!(states.len(), 6);
        assert!(states[2]);
        assert!(states[3]);
        assert!(!states[0]);
        assert!(!states[5]);
    }

    #[test]
    fn test_transition_local_bandwidth() {
        for mat in [
            transition_uniform(5),
            transition_loop(5, 0.9),
            transition_cycle(5, 0.7),
            transition_local(5, 3),
        ] {
            for row in mat.rows() {
                assert_abs_diff_eq!(row.sum(), 1.0, epsilon = 1e-5);
            }
        }
        assert_eq!(transition_cycle(1, 0.9)[(0, 0)], 1.0);
        let t = transition_local(10, 3);
        assert_abs_diff_eq!(t[(5, 4)], 0.25, epsilon = 1e-5);
        assert_abs_diff_eq!(t[(5, 5)], 0.5, epsilon = 1e-5);
        assert_abs_diff_eq!(t[(0, 0)], 2.0 / 3.0, epsilon = 1e-5);
    }

    #[test]
    fn test_dtw_larger() {
        let n = 100;
        let c = Array2::from_shape_fn((n, n), |(i, j)| ((i as Float) - (j as Float)).abs());
        let (_d, path) = dtw(c.view(), None).unwrap();
        assert!(path.len() >= n);
        assert_eq!(path[0], (0, 0));
        assert_eq!(*path.last().unwrap(), (n - 1, n - 1));
    }
}
