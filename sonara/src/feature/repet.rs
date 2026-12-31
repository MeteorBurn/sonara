//! REPET-SIM non-repeating foreground energy share (`repet_foreground_ratio`).
//!
//! Estimates the share of non-repeating foreground spectral energy above 200 Hz
//! using the REpeating Pattern Extraction Technique with Similarity matrix
//! (Rafii & Pardo, ISMIR 2012 / IEEE TASLP 2013) and Wiener soft masking
//! (`power = 2`, `margin = 1`; Fitzgerald, DAFx 2012).
//!
//! Reads the main-pass STFT magnitude column (`|X|`) without an extra FFT or
//! extended pass. Consecutive STFT frames are pooled into `~0.232 s` columns
//! so similarity search runs in a few milliseconds with bounded memory.

use ndarray::{s, ArrayView2};
use rayon::prelude::*;

use crate::types::Float;

/// Columns processed per SGEMM similarity block (bounds peak temporary memory).
const SIM_BLOCK: usize = 64;

/// High-pass cutoff (Hz): excludes repeating kick/sub-bass energy (Faraldo et al. 2017).
const HIGH_PASS_HZ: f64 = 200.0;
/// Reference pooling duration (seconds): `10 * 512 / 22050 ~= 0.2322 s`.
const POOL_SEC: f64 = 10.0 * 512.0 / 22050.0;
/// Self-exclusion half-width (seconds): `±2.0 s` (librosa REPET-SIM default).
const EXCLUSION_SEC: f64 = 2.0;
/// Number of nearest cosine neighbors aggregated by median (Rafii & Pardo 2012; Fitzgerald 2012).
const K_NN: usize = 10;
/// Minimum L2 norm of the loudest pooled column below which input is treated as silence.
const SILENCE_NORM_FLOOR: f64 = 1e-9;
/// Wiener denominator floor matching `feature::hpss`.
const WIENER_FLOOR: f64 = 1e-12;

/// First STFT bin index with frequency `>= 200 Hz`.
pub(crate) fn repet_first_bin(sr: u32, n_fft: usize, n_bins: usize) -> usize {
    let bin = (HIGH_PASS_HZ * n_fft as f64 / sr as f64).ceil() as usize;
    bin.min(n_bins)
}

/// Number of STFT frames averaged into one pooled column and self-exclusion half-width
/// in pooled columns, scaled to physical time for any `(sr, hop)`.
pub(crate) fn repet_pool_and_width(sr: u32, hop: usize) -> (usize, usize) {
    let fps = sr as f64 / hop.max(1) as f64;
    let pool = (POOL_SEC * fps).round().max(1.0) as usize;
    let width = (EXCLUSION_SEC * fps / pool as f64).round().max(1.0) as usize;
    (pool, width)
}

/// Streaming accumulator that pools `>= 200 Hz` STFT magnitude columns during the
/// main analysis pass and computes `repet_foreground_ratio` on [`Self::finish`].
pub(crate) struct RepetStream {
    first_bin: usize,
    n_hp: usize,
    pool: usize,
    width: usize,
    /// Flattened `(n_pool, n_hp)` row-major pooled magnitude spectrogram.
    pooled: Vec<Float>,
    /// Running sum for the current incomplete pool of frames.
    acc: Vec<f64>,
    dc_acc: f64,
    dc_pooled: Vec<Float>,
    acc_count: usize,
}

impl RepetStream {
    /// Prepare a stream for `n_frames` STFT frames of `n_bins` frequency bins.
    pub(crate) fn new(sr: u32, n_fft: usize, hop: usize, n_bins: usize, n_frames: usize) -> Self {
        let first_bin = repet_first_bin(sr, n_fft, n_bins);
        let n_hp = n_bins.saturating_sub(first_bin);
        let (pool, width) = repet_pool_and_width(sr, hop);
        let cap_pools = n_frames / pool;
        Self {
            first_bin,
            n_hp,
            pool,
            width,
            pooled: Vec::with_capacity(cap_pools.saturating_mul(n_hp)),
            acc: vec![0.0; n_hp],
            dc_acc: 0.0,
            dc_pooled: Vec::with_capacity(cap_pools),
            acc_count: 0,
        }
    }

    /// Feed one frame's full STFT magnitude column (`|X|`, length `n_bins`).
    pub(crate) fn push_frame(&mut self, mag_col: &[Float]) {
        if self.n_hp == 0 || mag_col.len() < self.first_bin + self.n_hp {
            return;
        }
        self.dc_acc += f64::from(mag_col[0]);
        for (a, &v) in self.acc.iter_mut().zip(&mag_col[self.first_bin..self.first_bin + self.n_hp])
        {
            *a += f64::from(v);
        }
        self.acc_count += 1;
        if self.acc_count == self.pool {
            let inv = 1.0 / self.pool as f64;
            self.dc_pooled.push((self.dc_acc * inv) as Float);
            self.dc_acc = 0.0;
            for a in &mut self.acc {
                self.pooled.push((*a * inv) as Float);
                *a = 0.0;
            }
            self.acc_count = 0;
        }
    }

    /// Compute `repet_foreground_ratio` from all completed pooled columns.
    ///
    /// Returns `None` when the audio is too short to form the self-exclusion
    /// corridor and `K_NN` neighbor pool, `Some(0.0)` on silence or constant DC,
    /// and a value in `[0.0, 1.0]` otherwise.
    pub(crate) fn finish(self) -> Option<Float> {
        if self.n_hp == 0 {
            return Some(0.0);
        }
        let n_pool = self.pooled.len() / self.n_hp;
        if n_pool < 2 * self.width + K_NN + 2 {
            return None;
        }

        // L2-normalize each pooled column for cosine similarity; detect silence/DC.
        // Zero-padded STFT edges leak step energy on a constant DC signal into columns
        // 0 and n_pool - 1 only, and f32 FFT leaves ~1e-5 rounding residue in interior
        // bins relative to DC; checking interior AC norm against both floor and DC catches
        // constant signals of any amplitude with exact loudness invariance.
        let mut normed = vec![0.0 as Float; self.pooled.len()];
        let mut max_interior_norm = 0.0_f64;
        let mut max_interior_dc = 0.0_f64;
        for (col_idx, (src, dst)) in self
            .pooled
            .chunks_exact(self.n_hp)
            .zip(normed.chunks_exact_mut(self.n_hp))
            .enumerate()
        {
            let sq: f64 = src.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let norm = sq.sqrt();
            if col_idx > 0 && col_idx + 1 < n_pool {
                if norm > max_interior_norm {
                    max_interior_norm = norm;
                }
                let dc = f64::from(self.dc_pooled[col_idx]);
                if dc > max_interior_dc {
                    max_interior_dc = dc;
                }
            }
            if norm > WIENER_FLOOR {
                let inv = (1.0 / norm) as Float;
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = s * inv;
                }
            }
        }
        if !max_interior_norm.is_finite()
            || max_interior_norm <= SILENCE_NORM_FLOOR
            || max_interior_norm <= 1e-4 * max_interior_dc
        {
            return Some(0.0);
        }

        let n_hp = self.n_hp;
        let width = self.width;
        let pooled = &self.pooled;
        let normed_mat = ArrayView2::from_shape((n_pool, n_hp), &normed)
            .expect("normed shape matches n_pool * n_hp");
        let normed_t = normed_mat.t();

        // Process columns in SIMD-accelerated SGEMM blocks of SIM_BLOCK, then extract
        // top-K neighbors and Wiener energies per column. Results are collected in
        // deterministic block/column order so floating-point sums are scheduling-independent.
        let n_blocks = n_pool.div_ceil(SIM_BLOCK);
        let block_energies: Vec<(f64, f64)> = (0..n_blocks)
            .into_par_iter()
            .map(|blk| {
                let first = blk * SIM_BLOCK;
                let last = (first + SIM_BLOCK).min(n_pool);
                let sims = normed_mat.slice(s![first..last, ..]).dot(&normed_t);
                let mut blk_ef = 0.0_f64;
                let mut blk_eb = 0.0_f64;
                let mut buf = [0.0 as Float; K_NN];
                for (row_idx, sim_row) in sims.rows().into_iter().enumerate() {
                    let i = first + row_idx;
                    let nn = top_k_from_row(sim_row.as_slice().unwrap(), i, n_pool, width);
                    let si = &pooled[i * n_hp..(i + 1) * n_hp];
                    for (f, &s_val) in si.iter().enumerate() {
                        for (slot, &j) in buf.iter_mut().zip(&nn) {
                            *slot = pooled[j * n_hp + f];
                        }
                        buf.sort_unstable_by(Float::total_cmp);
                        let med = 0.5 * (f64::from(buf[K_NN / 2 - 1]) + f64::from(buf[K_NN / 2]));
                        let s = f64::from(s_val);
                        let b0 = s.min(med);
                        let f0 = s - b0;
                        let b2 = b0 * b0;
                        let f2 = f0 * f0;
                        let denom = b2 + f2;
                        let mask_f = if denom > WIENER_FLOOR { f2 / denom } else { 0.0 };
                        let fw = mask_f * s;
                        let bw = (1.0 - mask_f) * s;
                        blk_ef += fw * fw;
                        blk_eb += bw * bw;
                    }
                }
                (blk_ef, blk_eb)
            })
            .collect();

        let (total_f, total_b) = block_energies
            .into_iter()
            .fold((0.0_f64, 0.0_f64), |(af, ab), (ef, eb)| (af + ef, ab + eb));
        let total = total_f + total_b;
        if total <= 0.0 || !total.is_finite() {
            Some(0.0)
        } else {
            Some((total_f / total).clamp(0.0, 1.0) as Float)
        }
    }
}

/// Find the `K_NN` column indices `j` outside `[i - width, i + width]` with the
/// largest cosine similarity in `sim_row`. Uses an inline stack array (zero heap alloc).
fn top_k_from_row(sim_row: &[Float], i: usize, n_pool: usize, width: usize) -> [usize; K_NN] {
    let mut best_sim = [f32::NEG_INFINITY; K_NN];
    let mut best_idx = [0usize; K_NN];
    let mut min_pos = 0usize;
    let mut min_val = f32::NEG_INFINITY;

    let excl_lo = i.saturating_sub(width);
    let excl_hi = (i + width).min(n_pool - 1);

    for (j, &dot) in sim_row.iter().enumerate() {
        if j >= excl_lo && j <= excl_hi {
            continue;
        }
        if dot > min_val {
            best_sim[min_pos] = dot;
            best_idx[min_pos] = j;
            let mut mp = 0;
            let mut mv = best_sim[0];
            for (k, &v) in best_sim.iter().enumerate().skip(1) {
                if v < mv {
                    mv = v;
                    mp = k;
                }
            }
            min_pos = mp;
            min_val = mv;
        }
    }
    best_idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::spectrum::stft;
    use crate::types::{PadMode, WindowSpec};
    use ndarray::Array1;

    fn repet_from_signal(samples: &[Float], sr: u32) -> Option<Float> {
        let n_fft = 2048;
        let hop = 512;
        let y = Array1::from_vec(samples.to_vec());
        let spec = stft(
            y.view(),
            n_fft,
            Some(hop),
            None,
            &WindowSpec::Named("hann".into()),
            true,
            PadMode::Constant,
        )
        .expect("stft");
        let (n_bins, n_frames) = spec.dim();
        let mut stream = RepetStream::new(sr, n_fft, hop, n_bins, n_frames);
        let mut col = vec![0.0 as Float; n_bins];
        for t in 0..n_frames {
            for (dst, f) in col.iter_mut().zip(0..n_bins) {
                *dst = spec[(f, t)].norm();
            }
            stream.push_frame(&col);
        }
        stream.finish()
    }

    fn make_loop_and_lead(sr: u32, secs: usize) -> (Vec<Float>, Vec<Float>) {
        let loop_len = sr as usize * 4; // 4-second repeating loop
        let mut one_loop = vec![0.0 as Float; loop_len];
        for (i, sample) in one_loop.iter_mut().enumerate() {
            let t = i as f64 / sr as f64;
            *sample = (0.3 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()
                + 0.2 * (2.0 * std::f64::consts::PI * 329.63 * t).sin()
                + 0.15 * (2.0 * std::f64::consts::PI * 440.0 * t).sin())
                as Float;
        }
        let n = sr as usize * secs;
        let mut y_loop = Vec::with_capacity(n);
        for i in 0..n {
            y_loop.push(one_loop[i % loop_len]);
        }

        let freqs = [
            523.25, 587.33, 659.25, 698.46, 783.99, 880.0, 987.77, 1046.5, 1174.7, 1318.5, 1396.9,
            1568.0,
        ];
        let mut lead = vec![0.0 as Float; n];
        for sec in 0..secs {
            let f = freqs[(sec * 7 + sec / 3) % freqs.len()] * (1.0 + 0.03 * (sec % 5) as f64);
            let s0 = sec * sr as usize;
            let s1 = (s0 + sr as usize).min(n);
            for (i, slot) in lead[s0..s1].iter_mut().enumerate() {
                let t = (s0 + i) as f64 / sr as f64;
                *slot = (2.0 * std::f64::consts::PI * f * t).sin() as Float;
            }
        }
        let rms_loop = (y_loop.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
            / n as f64)
            .sqrt();
        let rms_lead =
            (lead.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / n as f64).sqrt();
        let scale = (rms_loop / rms_lead.max(1e-9)) as Float;
        for v in &mut lead {
            *v *= scale;
        }
        (y_loop, lead)
    }

    #[test]
    fn repeated_loop_is_near_zero() {
        let (y_loop, _) = make_loop_and_lead(22050, 40);
        let r = repet_from_signal(&y_loop, 22050).expect("long enough");
        assert!(r <= 0.05, "expected <= 0.05 on pure loop, got {r}");
    }

    #[test]
    fn lead_over_loop_increases_monotonically() {
        let (y_loop, lead) = make_loop_and_lead(22050, 40);
        let mut prev = -1.0 as Float;
        for gain in [0.0 as Float, 0.25, 0.5, 1.0, 2.0] {
            let mix: Vec<Float> = y_loop
                .iter()
                .zip(&lead)
                .map(|(&a, &b)| a + gain * b)
                .collect();
            let val = repet_from_signal(&mix, 22050).expect("defined");
            assert!(
                val > prev,
                "expected strict monotonic increase at gain {gain}: prev={prev}, val={val}"
            );
            prev = val;
        }
    }

    #[test]
    fn loudness_invariant_within_12_db() {
        let (y_loop, lead) = make_loop_and_lead(22050, 40);
        let base: Vec<Float> = y_loop.iter().zip(&lead).map(|(&a, &b)| a + b).collect();
        let hi: Vec<Float> = base.iter().map(|&v| v * 4.0).collect();
        let lo: Vec<Float> = base.iter().map(|&v| v * 0.25).collect();
        let r0 = repet_from_signal(&base, 22050).unwrap();
        let r_hi = repet_from_signal(&hi, 22050).unwrap();
        let r_lo = repet_from_signal(&lo, 22050).unwrap();
        assert!((r0 - r_hi).abs() < 1e-4, "r0={r0} r_hi={r_hi}");
        assert!((r0 - r_lo).abs() < 1e-4, "r0={r0} r_lo={r_lo}");
    }

    #[test]
    fn silence_dc_and_short_edge_cases() {
        let sr = 22050;
        let sil = vec![0.0 as Float; sr as usize * 20];
        assert_eq!(repet_from_signal(&sil, sr), Some(0.0));

        let dc = vec![0.5 as Float; sr as usize * 20];
        assert_eq!(repet_from_signal(&dc, sr), Some(0.0));

        let short = vec![0.1 as Float; sr as usize * 3];
        assert_eq!(repet_from_signal(&short, sr), None);
    }

    #[test]
    fn scales_across_sample_rates() {
        for sr in [22050_u32, 44100, 48000] {
            let (y_loop, lead) = make_loop_and_lead(sr, 32);
            let r_loop = repet_from_signal(&y_loop, sr).expect("defined");
            let mix: Vec<Float> = y_loop.iter().zip(&lead).map(|(&a, &b)| a + b).collect();
            let r_mix = repet_from_signal(&mix, sr).expect("defined");
            assert!(r_loop <= 0.05, "sr={sr} loop={r_loop}");
            assert!(r_mix >= 0.20, "sr={sr} mix={r_mix}");
        }
    }
}
