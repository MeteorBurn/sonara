//! Source separation and matrix decomposition.
//!
//! HPSS, NMF decomposition, and nearest-neighbor filtering.

use ndarray::{Array2, ArrayView2, Axis, Zip};
use rayon::prelude::*;

use crate::error::{Result, SonaraError};
use crate::feature::hpss::hpss_median_31_padded;
use crate::segment::{self, BandwidthMode, DistanceMetric, RecurrenceMode};
use crate::types::*;

/// Aggregation mode for [`nn_filter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NnAggregate {
    /// Unweighted arithmetic mean across non-zero neighbors in column `t`.
    Mean,
    /// Per-frequency median across non-zero neighbors in column `t` (REPET-SIM, Rafii & Pardo 2012).
    /// Even-length neighborhoods average the two middle values.
    Median,
    /// Affinity-weighted average across non-zero neighbors in column `t` (Non-Local Means, Buades et al. 2005).
    Average,
}

impl NnAggregate {
    /// Parse an aggregation mode name (`"mean"`, `"median"`, or `"average"`).
    ///
    /// # Errors
    ///
    /// Returns [`SonaraError::InvalidParameter`] for any other name.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mean" => Ok(Self::Mean),
            "median" => Ok(Self::Median),
            "average" => Ok(Self::Average),
            _ => Err(SonaraError::InvalidParameter {
                param: "aggregate",
                reason: format!(
                    "unknown aggregate {name:?}; expected 'mean', 'median', or 'average'"
                ),
            }),
        }
    }
}

/// Beta-divergence loss for [`pitch_nmf`] (Févotte & Idier, Neural Computation 2011).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BetaLoss {
    /// Squared Euclidean / Frobenius distance (`beta = 2`, `gamma = 1`).
    Frobenius,
    /// Generalized Kullback–Leibler divergence (`beta = 1`, `gamma = 1`).
    KullbackLeibler,
    /// Itakura–Saito divergence (`beta = 0`, MM exponent `gamma = 1/2`).
    ItakuraSaito,
}

impl BetaLoss {
    /// Parse a divergence name (`"frobenius"`, `"kullback-leibler"`, `"itakura-saito"`, or numeric alias).
    ///
    /// # Errors
    ///
    /// Returns [`SonaraError::InvalidParameter`] for any other name.
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "frobenius" | "2" | "2.0" => Ok(Self::Frobenius),
            "kullback-leibler" | "kl" | "1" | "1.0" => Ok(Self::KullbackLeibler),
            "itakura-saito" | "is" | "0" | "0.0" => Ok(Self::ItakuraSaito),
            _ => Err(SonaraError::InvalidParameter {
                param: "beta_loss",
                reason: format!(
                    "unknown beta_loss {name:?}; expected 'frobenius', 'kullback-leibler', or 'itakura-saito'"
                ),
            }),
        }
    }
}

fn validate_nonneg_2d(mat: ArrayView2<Float>, param: &'static str) -> Result<()> {
    if mat.nrows() == 0 || mat.ncols() == 0 {
        return Err(SonaraError::InvalidParameter {
            param,
            reason: format!("must not be empty, got shape {:?}", mat.dim()),
        });
    }
    if mat.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(SonaraError::InvalidParameter {
            param,
            reason: "must contain only finite non-negative values".into(),
        });
    }
    Ok(())
}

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
    validate_nonneg_2d(s, "S")?;
    if kernel_size == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "kernel_size",
            reason: "must be > 0".into(),
        });
    }
    if !margin.is_finite() || margin < 1.0 {
        return Err(SonaraError::InvalidParameter {
            param: "margin",
            reason: format!("must be finite and >= 1.0, got {margin}"),
        });
    }
    if !power.is_finite() || power <= 0.0 {
        return Err(SonaraError::InvalidParameter {
            param: "power",
            reason: format!("must be finite and > 0.0, got {power}"),
        });
    }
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
/// The level of `V` only scales `H`: the updates run on `V` divided by its maximum.
pub fn decompose_nmf(
    v: ArrayView2<Float>,
    n_components: usize,
    n_iter: usize,
) -> Result<(Array2<Float>, Array2<Float>)> {
    validate_nonneg_2d(v, "V")?;
    if n_components == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_components",
            reason: "must be > 0".into(),
        });
    }
    // `W^T W` below is a square table of the components.
    crate::util::utils::check_size(&[("n_components", n_components); 2])?;
    if n_iter == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "n_iter",
            reason: "must be > 0".into(),
        });
    }
    let n_bins = v.nrows();
    let n_frames = v.ncols();

    // The initial values and `eps` below are absolute, so they need data of a known level.
    let peak = v.iter().copied().fold(0.0, Float::max);
    let scale = if peak > 0.0 { peak } else { 1.0 };
    let v = v.mapv(|x| x / scale);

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
        Zip::from(&mut h)
            .and(&wt_v)
            .and(&wt_w_h)
            .for_each(|hv, &num, &den| {
                *hv *= num / (den + eps);
            });

        // Update W: W *= (V @ H^T) / (W @ (H @ H^T) + eps)
        // Parenthesizing `H @ H^T` first computes a (K, K) Gram matrix instead of
        // materializing a full (n_bins, n_frames) product.
        let v_ht = v.dot(&h.t());
        let h_ht = h.dot(&h.t());
        let w_h_ht = w.dot(&h_ht);
        Zip::from(&mut w)
            .and(&v_ht)
            .and(&w_h_ht)
            .for_each(|wv, &num, &den| {
                *wv *= num / (den + eps);
            });
    }

    Ok((w, h * scale))
}

/// Shift constant for zero-safe beta-divergence NMF (Marmin, Goulart & Févotte 2021, §4.1.3).
const NMF_KAPPA: f64 = 1e-10;
const NMF_DEN_FLOOR: f64 = 1e-300;

/// Compute the beta-divergence `D_beta(V | X)` in `f64` (Févotte & Idier 2011, eq. 5).
#[cfg(test)]
fn beta_divergence_f64(v: &Array2<f64>, x: &Array2<f64>, beta_loss: BetaLoss) -> f64 {
    let mut sum = 0.0_f64;
    match beta_loss {
        BetaLoss::Frobenius => {
            Zip::from(v).and(x).for_each(|&vi, &xi| {
                let d = vi - xi;
                sum += 0.5 * d * d;
            });
        }
        BetaLoss::KullbackLeibler => {
            Zip::from(v).and(x).for_each(|&vi, &xi| {
                sum += vi * (vi / xi).ln() - vi + xi;
            });
        }
        BetaLoss::ItakuraSaito => {
            Zip::from(v).and(x).for_each(|&vi, &xi| {
                let r = vi / xi;
                sum += r - r.ln() - 1.0;
            });
        }
    }
    sum
}

/// Pitch-informed Non-negative Matrix Factorization (`S ≈ W @ H`) using Févotte & Idier (2011)
/// multiplicative updates in `f64` with Marmin, Goulart & Févotte (2021) shift `kappa = 1e-10`.
///
/// - `s`: non-negative spectrogram of shape `(n_freq, n_frames)`.
/// - `w_init`: non-negative initial basis of shape `(n_freq, n_components)` (e.g. from
///   [`crate::filters::pitch_basis`]).
/// - `beta_loss`: [`BetaLoss::Frobenius`], [`BetaLoss::KullbackLeibler`], or
///   [`BetaLoss::ItakuraSaito`] (uses the guaranteed-monotonic MM exponent `gamma = 1/2`).
/// - `fit`: if `false`, keeps `W` fixed and solves only for activations `H`; if `true`, updates
///   `H` then `W` on each iteration.
/// - `max_iter`: exact number of multiplicative update iterations (default `200`).
///
/// For an all-zero spectrogram `s`, returns `(w_init, zeros)` without collapsing `W`.
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `s` or `w_init` is empty or contains negative or
/// non-finite values, `w_init.nrows() != s.nrows()`, or `max_iter == 0`.
pub fn pitch_nmf(
    s: ArrayView2<Float>,
    w_init: ArrayView2<Float>,
    beta_loss: BetaLoss,
    fit: bool,
    max_iter: usize,
) -> Result<(Array2<Float>, Array2<Float>)> {
    validate_nonneg_2d(s, "S")?;
    validate_nonneg_2d(w_init, "W")?;
    if w_init.nrows() != s.nrows() {
        return Err(SonaraError::InvalidParameter {
            param: "W",
            reason: format!(
                "row count ({}) must match S row count ({})",
                w_init.nrows(),
                s.nrows()
            ),
        });
    }
    if max_iter == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "max_iter",
            reason: "must be > 0".into(),
        });
    }

    let n_freq = s.nrows();
    let n_frames = s.ncols();
    let n_comp = w_init.ncols();

    // Preserve initial basis on all-zero input instead of collapsing W to zero when fit=true.
    if s.iter().all(|&v| v == 0.0) {
        return Ok((w_init.to_owned(), Array2::zeros((n_comp, n_frames))));
    }

    let v = s.mapv(f64::from);
    let mut w = w_init.mapv(f64::from);
    let mean_v = v.sum() / (n_freq * n_frames) as f64;
    let h0 = (mean_v / n_comp as f64).sqrt();
    let mut h = Array2::<f64>::from_elem((n_comp, n_frames), h0);

    let v_p = v.mapv(|val| val + NMF_KAPPA);

    // With `W` fixed, `W^T V` and `W^T W` are constant and every frame converges on its own:
    // `W^T (W H + kappa) = (W^T W) H + kappa * colsum(W)`.
    if beta_loss == BetaLoss::Frobenius && !fit {
        const FRAME_BLOCK: usize = 256;
        let gram = w.t().dot(&w);
        let shift = (w.sum_axis(Axis(0)) * NMF_KAPPA).insert_axis(Axis(1));
        h.axis_chunks_iter_mut(Axis(1), FRAME_BLOCK)
            .zip(v_p.axis_chunks_iter(Axis(1), FRAME_BLOCK))
            .par_bridge()
            .for_each(|(mut h_block, v_block)| {
                let num = w.t().dot(&v_block);
                for _ in 0..max_iter {
                    let den = gram.dot(&h_block) + &shift;
                    Zip::from(&mut h_block)
                        .and(&num)
                        .and(&den)
                        .for_each(|hv, &nv, &dv| *hv *= nv / dv.max(NMF_DEN_FLOOR));
                }
            });
        return Ok((w_init.to_owned(), h.mapv(|v| v as Float)));
    }

    // Reusable work buffers for KL and IS elementwise ratios.
    let mut buf_a = Array2::<f64>::zeros((n_freq, n_frames));
    let mut buf_b = Array2::<f64>::zeros((n_freq, n_frames));

    for _ in 0..max_iter {
        // --- Update H ---
        let x = w.dot(&h) + NMF_KAPPA;
        match beta_loss {
            BetaLoss::Frobenius => {
                let num = w.t().dot(&v_p);
                let den = w.t().dot(&x);
                Zip::from(&mut h).and(&num).and(&den).for_each(|hv, &nv, &dv| {
                    *hv *= nv / dv.max(NMF_DEN_FLOOR);
                });
            }
            BetaLoss::KullbackLeibler => {
                Zip::from(&mut buf_a)
                    .and(&v_p)
                    .and(&x)
                    .for_each(|dst, &vp, &xv| {
                        *dst = vp / xv;
                    });
                let num = w.t().dot(&buf_a);
                let col_sums: Vec<f64> = (0..n_comp)
                    .map(|r| w.column(r).sum().max(NMF_DEN_FLOOR))
                    .collect();
                for r in 0..n_comp {
                    let inv_den = 1.0 / col_sums[r];
                    for t in 0..n_frames {
                        h[(r, t)] *= num[(r, t)] * inv_den;
                    }
                }
            }
            BetaLoss::ItakuraSaito => {
                Zip::from(&mut buf_a)
                    .and(&mut buf_b)
                    .and(&v_p)
                    .and(&x)
                    .for_each(|dst_a, dst_b, &vp, &xv| {
                        let inv_x = 1.0 / xv;
                        *dst_a = vp * inv_x * inv_x;
                        *dst_b = inv_x;
                    });
                let num = w.t().dot(&buf_a);
                let den = w.t().dot(&buf_b);
                Zip::from(&mut h).and(&num).and(&den).for_each(|hv, &nv, &dv| {
                    *hv *= (nv / dv.max(NMF_DEN_FLOOR)).sqrt();
                });
            }
        }

        // --- Optionally update W ---
        if fit {
            let x = w.dot(&h) + NMF_KAPPA;
            match beta_loss {
                BetaLoss::Frobenius => {
                    let num = v_p.dot(&h.t());
                    let den = x.dot(&h.t());
                    Zip::from(&mut w).and(&num).and(&den).for_each(|wv, &nv, &dv| {
                        *wv *= nv / dv.max(NMF_DEN_FLOOR);
                    });
                }
                BetaLoss::KullbackLeibler => {
                    Zip::from(&mut buf_a)
                        .and(&v_p)
                        .and(&x)
                        .for_each(|dst, &vp, &xv| {
                            *dst = vp / xv;
                        });
                    let num = buf_a.dot(&h.t());
                    let row_sums: Vec<f64> = (0..n_comp)
                        .map(|r| h.row(r).sum().max(NMF_DEN_FLOOR))
                        .collect();
                    for k in 0..n_freq {
                        for r in 0..n_comp {
                            w[(k, r)] *= num[(k, r)] / row_sums[r];
                        }
                    }
                }
                BetaLoss::ItakuraSaito => {
                    Zip::from(&mut buf_a)
                        .and(&mut buf_b)
                        .and(&v_p)
                        .and(&x)
                        .for_each(|dst_a, dst_b, &vp, &xv| {
                            let inv_x = 1.0 / xv;
                            *dst_a = vp * inv_x * inv_x;
                            *dst_b = inv_x;
                        });
                    let num = buf_a.dot(&h.t());
                    let den = buf_b.dot(&h.t());
                    Zip::from(&mut w).and(&num).and(&den).for_each(|wv, &nv, &dv| {
                        *wv *= (nv / dv.max(NMF_DEN_FLOOR)).sqrt();
                    });
                }
            }
        }
    }

    Ok((w.mapv(|v| v as Float), h.mapv(|v| v as Float)))
}

/// Nearest-neighbor spectrogram filtering (REPET-SIM & Non-Local Means).
///
/// Replaces each frame `t` by aggregating its neighbor frames `N(t) = { j : rec[(j, t)] != 0 }`
/// read down column `t` of a column-oriented recurrence or affinity matrix `rec`
/// (matching `librosa.decompose.nn_filter` and [`segment::recurrence_matrix`]).
///
/// - Frame `t` itself is included **only** if `rec[(t, t)] != 0` (when `rec` is `None`, the
///   internal recurrence matrix uses `include_self = false`, excluding frame `t`).
/// - If column `t` has no non-zero entries, `s[:, t]` is copied unchanged.
/// - [`NnAggregate::Median`] implements step (2) of REPET-SIM (Rafii & Pardo, ISMIR 2012) with
///   exact even-length median averaging; [`NnAggregate::Average`] implements Non-Local Means
///   (Buades, Coll & Morel, CVPR 2005).
///
/// # Errors
///
/// Returns [`SonaraError::InvalidParameter`] if `s` is empty or contains non-finite values,
/// `rec` has shape other than `(n_frames, n_frames)` or contains negative or non-finite values,
/// or internal `recurrence_matrix` parameters (`k`, `width`) are invalid.
pub fn nn_filter(
    s: ArrayView2<Float>,
    rec: Option<ArrayView2<Float>>,
    aggregate: NnAggregate,
    k: Option<usize>,
    width: usize,
    metric: DistanceMetric,
) -> Result<Array2<Float>> {
    let n_bins = s.nrows();
    let n_frames = s.ncols();
    if n_bins == 0 || n_frames == 0 {
        return Err(SonaraError::InvalidParameter {
            param: "S",
            reason: format!("must not be empty, got shape {:?}", s.dim()),
        });
    }
    if s.iter().any(|&v| !v.is_finite()) {
        return Err(SonaraError::InvalidParameter {
            param: "S",
            reason: "must contain only finite values".into(),
        });
    }

    let owned_rec: Array2<Float>;
    let r: ArrayView2<Float> = match rec {
        Some(r_mat) => {
            if r_mat.nrows() != n_frames || r_mat.ncols() != n_frames {
                return Err(SonaraError::InvalidParameter {
                    param: "rec",
                    reason: format!(
                        "shape {:?} must match (n_frames, n_frames) = ({n_frames}, {n_frames})",
                        r_mat.dim()
                    ),
                });
            }
            if r_mat.iter().any(|&v| !v.is_finite() || v < 0.0) {
                return Err(SonaraError::InvalidParameter {
                    param: "rec",
                    reason: "must contain only finite non-negative values".into(),
                });
            }
            r_mat
        }
        None => {
            owned_rec = segment::recurrence_matrix(
                s,
                k,
                width,
                metric,
                false,
                RecurrenceMode::Connectivity,
                BandwidthMode::MedKScalar,
                false,
            )?;
            owned_rec.view()
        }
    };

    // Collect non-zero (row_index, weight) entries down each column t.
    let neighbor_lists: Vec<Vec<(usize, f64)>> = (0..n_frames)
        .map(|t| {
            let mut cols = Vec::new();
            for j in 0..n_frames {
                let w = f64::from(r[(j, t)]);
                if w != 0.0 {
                    cols.push((j, w));
                }
            }
            cols
        })
        .collect();

    let s_cow = s.as_standard_layout();
    let s_raw = s_cow.as_slice().expect("standard layout is contiguous");
    let mut result = Array2::<Float>::zeros((n_bins, n_frames));
    let res_raw = result.as_slice_mut().expect("contiguous");

    res_raw
        .par_chunks_mut(n_frames)
        .enumerate()
        .for_each_init(Vec::<f64>::new, |scratch, (i, out_row)| {
            let s_row = &s_raw[i * n_frames..(i + 1) * n_frames];
            for (t, dst) in out_row.iter_mut().enumerate() {
                let nbs = &neighbor_lists[t];
                if nbs.is_empty() {
                    *dst = s_row[t];
                    continue;
                }
                match aggregate {
                    NnAggregate::Mean => {
                        let sum: f64 = nbs.iter().map(|&(j, _)| f64::from(s_row[j])).sum();
                        *dst = (sum / nbs.len() as f64) as Float;
                    }
                    NnAggregate::Median => {
                        scratch.clear();
                        scratch.extend(nbs.iter().map(|&(j, _)| f64::from(s_row[j])));
                        scratch.sort_unstable_by(f64::total_cmp);
                        let mid = scratch.len() / 2;
                        let med = if scratch.len().is_multiple_of(2) {
                            0.5 * (scratch[mid - 1] + scratch[mid])
                        } else {
                            scratch[mid]
                        };
                        *dst = med as Float;
                    }
                    NnAggregate::Average => {
                        let mut w_sum = 0.0_f64;
                        let mut v_sum = 0.0_f64;
                        for &(j, w) in nbs {
                            v_sum += w * f64::from(s_row[j]);
                            w_sum += w;
                        }
                        *dst = (v_sum / w_sum) as Float;
                    }
                }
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
                || (Vec::with_capacity(col_size.min(n_cols)), Vec::new(), Vec::new()),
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
                        Vec::with_capacity(row_size.min(n_rows)),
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
        // A kernel beyond both axes sees all of them, however long it is.
        let whole = hpss(s.view(), 257, 1.0, 2.0).unwrap();
        assert_eq!(hpss(s.view(), usize::MAX, 1.0, 2.0).unwrap(), whole);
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
    fn decompose_nmf_does_not_depend_on_the_level() {
        // Rank 2, maximum exactly 1 at (0, 0).
        let base = Array2::from_shape_fn((12, 16), |(i, j)| {
            let (a, b) = (1.0 / (i + 1) as Float, (i % 3) as Float * 0.25);
            a / (j % 4 + 1) as Float + b * (j % 5) as Float * 0.1
        });
        let run = |level: Float| {
            let v = &base * level;
            let (w, h) = decompose_nmf(v.view(), 2, 50).unwrap();
            // In f64: squares of 1e-42 vanish in f32.
            let (mut err, mut energy) = (0.0_f64, 0.0_f64);
            Zip::from(&v)
                .and(&w.mapv(f64::from).dot(&h.mapv(f64::from)))
                .for_each(|&x, &y| {
                    err += (f64::from(x) - y).powi(2);
                    energy += f64::from(x).powi(2);
                });
            (w, h, (err / energy).sqrt())
        };
        let (w1, _, err1) = run(1.0);
        for level in [1e-4, 1e-8] {
            let (w, _, err) = run(level);
            assert!((err - err1).abs() < 1e-4, "level {level}: error {err}, at 1 {err1}");
            for (&got, &want) in w.iter().zip(&w1) {
                assert!((got - want).abs() < 1e-3, "level {level}: W {got}, at 1 {want}");
            }
        }
        // Denormal input and silence stay finite.
        for level in [1e-42, 0.0] {
            let (w, h, _) = run(level);
            assert!(w.iter().chain(&h).all(|x| x.is_finite()), "level {level}");
        }
    }

    #[test]
    fn test_nn_filter_shape() {
        let s = Array2::from_shape_fn((32, 20), |(i, j)| (i + j) as Float * 0.01);
        let filtered = nn_filter(
            s.view(),
            None,
            NnAggregate::Mean,
            Some(3),
            1,
            DistanceMetric::Euclidean,
        )
        .unwrap();
        assert_eq!(filtered.shape(), s.shape());
    }

    #[test]
    fn test_nn_filter_repet_sim_nlm_and_edges() {
        // Repeating 4-frame background (5 cycles = 20 frames) plus a single-frame burst at frame 6.
        let mut s = Array2::from_shape_fn((8, 20), |(i, t)| {
            let phase = (t % 4) as Float;
            1.0 + 0.2 * i as Float + 0.5 * phase
        });
        for i in 0..8 {
            s[(i, 6)] += 50.0;
        }
        // Build a recurrence matrix linking each frame t to all frames sharing t % 4 (self excluded).
        let mut rec = Array2::<Float>::zeros((20, 20));
        for t in 0..20 {
            for j in 0..20 {
                if j != t && j % 4 == t % 4 {
                    rec[(j, t)] = 1.0;
                }
            }
        }
        let bg = nn_filter(
            s.view(),
            Some(rec.view()),
            NnAggregate::Median,
            None,
            1,
            DistanceMetric::Euclidean,
        )
        .unwrap();
        // Burst at frame 6 is suppressed back to the repeating background level.
        for i in 0..8 {
            let expected = 1.0 + 0.2 * i as Float + 0.5 * 2.0;
            assert!(
                (bg[(i, 6)] - expected).abs() < 1e-5,
                "row {i}: expected {expected}, got {}",
                bg[(i, 6)]
            );
        }

        // Exact even-length median, weighted NLM average, and empty column passthrough.
        let s2 = ndarray::array![[1.0_f32, 3.0, 9.0, 100.0]];
        let mut rec2 = Array2::<Float>::zeros((4, 4));
        // Column 0: neighbors 1 (w=1) and 2 (w=3) -> mean=6, median=6, average=(3+27)/4=7.5.
        rec2[(1, 0)] = 1.0;
        rec2[(2, 0)] = 3.0;
        // Column 3: empty -> returns S[:, 3] = 100.0 unchanged.
        let m_mean = nn_filter(s2.view(), Some(rec2.view()), NnAggregate::Mean, None, 1, DistanceMetric::Euclidean).unwrap();
        let m_med = nn_filter(s2.view(), Some(rec2.view()), NnAggregate::Median, None, 1, DistanceMetric::Euclidean).unwrap();
        let m_avg = nn_filter(s2.view(), Some(rec2.view()), NnAggregate::Average, None, 1, DistanceMetric::Euclidean).unwrap();
        assert!((m_mean[(0, 0)] - 6.0).abs() < 1e-6);
        assert!((m_med[(0, 0)] - 6.0).abs() < 1e-6);
        assert!((m_avg[(0, 0)] - 7.5).abs() < 1e-6);
        assert_eq!(m_mean[(0, 3)], 100.0);
        assert_eq!(m_med[(0, 3)], 100.0);
        assert_eq!(m_avg[(0, 3)], 100.0);

        // Invalid arguments: shape mismatch, negative rec, NaN in S or rec.
        let bad_shape = Array2::<Float>::zeros((3, 3));
        assert!(nn_filter(s2.view(), Some(bad_shape.view()), NnAggregate::Mean, None, 1, DistanceMetric::Euclidean).is_err());
        let mut neg_rec = rec2.clone();
        neg_rec[(0, 1)] = -0.5;
        assert!(nn_filter(s2.view(), Some(neg_rec.view()), NnAggregate::Average, None, 1, DistanceMetric::Euclidean).is_err());
        let mut nan_s = s2.clone();
        nan_s[(0, 1)] = Float::NAN;
        assert!(nn_filter(nan_s.view(), Some(rec2.view()), NnAggregate::Median, None, 1, DistanceMetric::Euclidean).is_err());
    }

    #[test]
    fn test_pitch_nmf_harmonic_a4_and_monotonicity() {
        // Synthesize a 440 Hz harmonic tone (8 harmonics) with leading digital silence.
        let sr = 22050.0_f32;
        let n_fft = 2048;
        let n_silence = 4096;
        let n_tone = 16384;
        let mut y = vec![0.0_f32; n_silence + n_tone];
        for (i, slot) in y[n_silence..].iter_mut().enumerate() {
            let t = i as f32 / sr;
            let mut val = 0.0_f32;
            for m in 1..=8 {
                val += (2.0 * std::f32::consts::PI * 440.0 * m as f32 * t).sin() / m as f32;
            }
            *slot = val * 0.3;
        }
        let y_arr = ndarray::Array1::from_vec(y);
        let (spec, _) = crate::core::spectrum::spectrogram(
            Some(y_arr.view()),
            None,
            n_fft,
            1024,
            1.0,
            &WindowSpec::Named("hann".into()),
            true,
            PadMode::Constant,
        )
        .unwrap();

        let basis = crate::filters::pitch_basis(
            sr,
            n_fft,
            84,
            None,
            12,
            0.0,
            None,
            None,
            crate::filters::FilterBankWindow::Triangle,
            5,
            None,
            1e-4,
            Some(2.0),
        )
        .unwrap();

        let v_p = spec.mapv(|val| f64::from(val) + NMF_KAPPA);
        for beta in [
            BetaLoss::Frobenius,
            BetaLoss::KullbackLeibler,
            BetaLoss::ItakuraSaito,
        ] {
            // Fixed basis: check dominant A4 activation (MIDI 69 -> index 69 - 24 = 45).
            let (w_fixed, h_fixed) = pitch_nmf(spec.view(), basis.view(), beta, false, 60).unwrap();
            assert_eq!(w_fixed, basis);
            assert!(h_fixed.iter().all(|v| v.is_finite() && *v >= 0.0));
            let active_cols = h_fixed.slice(ndarray::s![0..84, 8..]);
            let pitch_energy: Vec<f32> = (0..84)
                .map(|r| active_cols.row(r).sum())
                .collect();
            let best_pitch = (0..84)
                .max_by(|&a, &b| pitch_energy[a].total_cmp(&pitch_energy[b]))
                .unwrap();
            assert_eq!(best_pitch, 45, "beta {beta:?} peaked at pitch {best_pitch}");

            // Monotonic decrease check over 1, 5, 20 iterations with fit=true (including silence cols).
            let mut prev_loss = f64::INFINITY;
            for iters in [1, 5, 20] {
                let (w_it, h_it) = pitch_nmf(spec.view(), basis.view(), beta, true, iters).unwrap();
                assert!(w_it.iter().all(|v| v.is_finite() && *v >= 0.0));
                assert!(h_it.iter().all(|v| v.is_finite() && *v >= 0.0));
                let x = w_it.mapv(f64::from).dot(&h_it.mapv(f64::from)) + NMF_KAPPA;
                let loss = beta_divergence_f64(&v_p, &x, beta);
                assert!(
                    loss <= prev_loss * (1.0 + 1e-6),
                    "beta {beta:?} loss rose from {prev_loss} to {loss} at iter {iters}"
                );
                prev_loss = loss;
            }
        }
    }

    #[test]
    fn pitch_nmf_with_a_fixed_basis_matches_the_plain_update() {
        // 300 frames span two blocks, the level is near kappa, frames 0..5 are silent and
        // component 3 of W is empty.
        let s = Array2::from_shape_fn((40, 300), |(k, t)| {
            if t < 5 { 0.0 } else { ((k * 7 + t * 13) % 17) as Float * 1e-9 }
        });
        let w = Array2::from_shape_fn((40, 6), |(k, r)| {
            if r == 3 { 0.0 } else { ((k * 5 + r * 11) % 13) as Float * 0.1 }
        });
        let (w_out, h_out) = pitch_nmf(s.view(), w.view(), BetaLoss::Frobenius, false, 50).unwrap();
        assert_eq!(w_out, w);

        let (v, w) = (s.mapv(f64::from), w.mapv(f64::from));
        let mut h = Array2::from_elem((6, 300), (v.sum() / (40.0 * 300.0) / 6.0).sqrt());
        for _ in 0..50 {
            let num = w.t().dot(&(&v + NMF_KAPPA));
            let den = w.t().dot(&(w.dot(&h) + NMF_KAPPA)).mapv(|d| d.max(NMF_DEN_FLOOR));
            h = h * num / den;
        }
        let peak = h.iter().copied().fold(0.0, f64::max);
        for (&got, &want) in h_out.iter().zip(&h) {
            assert!((f64::from(got) - want).abs() <= 1e-6 * peak, "{got} vs {want}");
        }
    }

    #[test]
    fn test_pitch_nmf_silence_and_invalid_args() {
        let basis = crate::filters::pitch_basis(
            22050.0,
            2048,
            24,
            None,
            12,
            0.0,
            None,
            None,
            crate::filters::FilterBankWindow::Triangle,
            3,
            None,
            1e-4,
            Some(2.0),
        )
        .unwrap();
        let zeros = Array2::<Float>::zeros((1025, 8));
        for fit in [false, true] {
            let (w, h) = pitch_nmf(zeros.view(), basis.view(), BetaLoss::ItakuraSaito, fit, 10).unwrap();
            assert_eq!(w, basis);
            assert!(h.iter().all(|&v| v == 0.0));
        }

        // Invalid args.
        assert!(pitch_nmf(zeros.view(), basis.view(), BetaLoss::Frobenius, false, 0).is_err());
        let neg = Array2::<Float>::from_elem((1025, 4), -1.0);
        assert!(pitch_nmf(neg.view(), basis.view(), BetaLoss::Frobenius, false, 5).is_err());
        let wrong_rows = Array2::<Float>::zeros((100, 4));
        assert!(pitch_nmf(wrong_rows.view(), basis.view(), BetaLoss::Frobenius, false, 5).is_err());
        assert!(decompose_nmf(zeros.view(), 0, 10).is_err());
        assert!(decompose_nmf(zeros.view(), 4, 0).is_err());
        assert!(hpss(zeros.view(), 0, 1.0, 2.0).is_err());
        assert!(hpss(zeros.view(), 5, 0.5, 2.0).is_err());
    }
}
