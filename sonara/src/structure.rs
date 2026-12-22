//! Structural segmentation and energy curve.
//!
//! Turns a track from "one number per feature" into "where things happen":
//! a time-resolved energy curve, section boundaries on bar starts, an
//! intro/outro estimate, and a coarse 1-10 energy level.
//!
//! Everything here is derived from arrays that the fused analysis pass already
//! computed (per-frame RMS, spectral centroid, spectral bandwidth, and the mel
//! spectrogram) and from the bar starts of the beat grid. No second decode or
//! FFT pass is required.
//!
//! This module is **opt-in**: it runs when the caller requests
//! `features=["structure"]` or uses the full mode. The compact and playlist
//! modes never compute it, so it adds zero cost to the default pipelines.
//!
//! ## Energy curve
//!
//! The track is chopped into overlapping windows (`WIN_SEC` = 1.0 s long,
//! `HOP_SEC` = 0.5 s apart). For each window we average the per-frame RMS,
//! centroid, and bandwidth and count the onsets that fall inside it, then feed
//! those into the same `perceptual::energy` 0-1 model used for the whole-track
//! energy scalar. The result is `energy_curve` (a `Vec` of 0-1 values), with
//! `energy_curve_hop_sec` = 0.5 so consumers can map index → time
//! (`t = i * energy_curve_hop_sec`).
//!
//! ## Segment boundaries (correlation block matching)
//!
//! The CBM segmentation of A. Marmoret, J. E. Cohen and F. Bimbot, "Barwise
//! Music Structure Analysis with the Correlation Block-Matching Segmentation
//! Algorithm" (TISMIR, 2023; their code `as_seg` 0.1.12, BSD-3). The constants are
//! the authors', except the half bar in step 1 and `MIN_BARS`, which are ours:
//!
//! 1. **Bars** — the downbeats of the beat grid, the same ones `downbeats`
//!    reports. The audio before the first and after the last downbeat counts as
//!    a bar when it lasts at least half a median bar.
//! 2. **Descriptor** — `ln(1 + P)` of the mel power at `BAR_SAMPLES` = 96
//!    equally spaced moments of the bar, L2-normalised as one vector.
//! 3. **Similarity** — `exp(-d² / (2·std))` of two bars, `d` the distance
//!    between their vectors and `std` the standard deviation of `d` over all
//!    pairs of bars.
//! 4. **Segment score** — the similarities of the segment's bars at most
//!    `KERNEL_BANDS` = 7 bars apart, summed and divided by its length, minus
//!    `PENALTY_WEIGHT` = 0.04 times a length penalty (0 for 8 bars, 1/4 for
//!    other multiples of 4, 1/2 for other even lengths, 1 for odd ones) in units
//!    of the best 8-bar score per bar.
//! 5. **Segmentation** — dynamic programming finds the segments of at most
//!    `MAX_SEGMENT_BARS` = 32 bars with the largest total score. On a tie the
//!    longest segment wins.
//! 6. **Boundary strength** — the segmentation cuts a uniform stretch as well as a
//!    real change, so each boundary carries the checkerboard novelty (Foote 2000)
//!    of the similarities of step 3 over the `NOVELTY_HALF_BARS` = 4 bars on either
//!    side (the 8-bar kernel of Zehren, Alunno & Bientinesi 2020), divided by the
//!    track's largest. It moves no boundary.
//!
//! The input differs from the paper, which takes an 80-band log mel at hop 32:
//! here it is the 128-band mel of the pass at its own hop.
//!
//! ## Fallback boundaries (Foote novelty)
//!
//! With fewer than `MIN_BARS` = 16 bars the boundaries come from classical
//! self-similarity novelty segmentation (J. Foote, 2000), which needs no bars:
//!
//! 1. **Descriptor** — per window, a 13-dim timbral descriptor: the mean MFCC
//!    over the window's frames (MFCC = DCT of the mel dB spectrum). Timbre is a
//!    good cue for section changes (e.g. a breakdown vs a drop).
//! 2. **Self-similarity matrix (SSM)** — descriptors are mean-centred per
//!    dimension and L2-normalised, then `S[i,j]` = cosine similarity of windows
//!    `i` and `j`.
//! 3. **Checkerboard novelty** — a Gaussian-tapered checkerboard kernel
//!    (half-width `KERNEL_SEC` ≈ 4 s) is slid down the SSM diagonal. It responds
//!    strongly where within-block similarity is high but cross-block similarity
//!    is low — i.e. a boundary between two homogeneous sections.
//! 4. **Peak-pick** — the novelty curve is normalised, thresholded at
//!    `mean + NOVELTY_THRESH_STD·std` (floored at `NOVELTY_THRESH_FLOOR`),
//!    and peaks are greedily selected in
//!    novelty-descending order subject to a `MIN_SEGMENT_SEC` (8 s) minimum
//!    spacing, capped at `MAX_BOUNDARIES` interior boundaries. This keeps the
//!    count sane (typically 4-12 segments for a 5-minute track).
//!
//! `segments` is a list of [`SegmentEvent`]s, contiguous and
//! covering the whole track (first starts at 0, last ends at the duration).
//! A constant or silent track yields a single whole-track segment, whichever
//! method would apply.
//!
//! ## Intro / outro
//!
//! The intro ends where the main part enters with kick and bass in full; the
//! outro starts where it ends. Only boundaries with a strength of at least
//! `STRONG_BOUNDARY` = 0.3 count, which joins the sections between them into large
//! parts. A part is a main part when its mean power below `LOW_BAND_MAX_HZ` =
//! 150 Hz (Peeters & Papadopoulos 2011) is above the track's mean: the core
//! rule of Automix (the code of Zehren et al., `CoreFinder`), in the band of the
//! kick and the bass.
//!
//! `intro_end_sec` is the first strong boundary with a main part after it that has
//! more low power than the part before. `outro_start_sec` is the last one after it
//! with a main part before it that has more low power than the part after.
//! Without such a boundary, as with fewer than `MIN_BARS` bars, there is no intro
//! (0) or no outro (the duration). Silence in the file counts as part of them.
//!
//! ## Energy level (1-10)
//!
//! `energy_level` maps the mean of the energy curve onto an integer 1-10. The
//! 0-1 `perceptual::energy` model runs through a sigmoid, so real-world music
//! clusters in a narrow band: measured over a 9,400-track commercial library
//! (pop/hip-hop/dance), mean track energy spans ~0.25 (quiet ballads) to ~0.62
//! (peak-time dance), median 0.45. Linearly mapping the raw 0-1 value would
//! bunch everything around 4-5; instead the observed 0.25-0.60 band is
//! stretched across the full 1-10 range so tracks actually spread out. The
//! mapping is monotonic: a louder/brighter track never gets a lower level.

use ndarray::{s, ArrayView2, Axis};
use rayon::prelude::*;

use crate::feature::mfcc::N_MFCC;
use crate::perceptual;
use crate::types::Float;

// ---- Windowing ----
/// Energy/descriptor window length (seconds).
const WIN_SEC: Float = 1.0;
/// Energy/descriptor hop (seconds). Also `energy_curve_hop_sec`.
const HOP_SEC: Float = 0.5;

// ---- Segmentation: correlation block matching on bars ----
/// Fewest bars the block matching runs on.
const MIN_BARS: usize = 16;
/// Moments sampled in every bar.
const BAR_SAMPLES: usize = 96;
/// Bars further apart than this do not add to a segment's score.
const KERNEL_BANDS: usize = 7;
/// Longest segment (bars).
const MAX_SEGMENT_BARS: usize = 32;
/// Weight of the segment length penalty.
const PENALTY_WEIGHT: f64 = 0.04;
/// Bars on either side of a boundary that its strength compares.
const NOVELTY_HALF_BARS: usize = 4;
/// Bars per block of the distance matrix; bounds the memory of one thread.
const DISTANCE_BLOCK: usize = 64;

// ---- Intro / outro ----
/// Smallest strength of a boundary between large parts: the peak threshold of
/// Automix (the code of Zehren et al.), a share of the track's largest novelty.
const STRONG_BOUNDARY: Float = 0.3;
/// Upper edge of the kick and bass band (Peeters & Papadopoulos 2011).
pub(crate) const LOW_BAND_MAX_HZ: Float = 150.0;

// ---- Segmentation: novelty fallback ----
/// Checkerboard kernel half-width (seconds) — the novelty "look-around".
const KERNEL_SEC: Float = 4.0;
/// Minimum spacing between novelty boundaries / minimum segment length (seconds).
const MIN_SEGMENT_SEC: Float = 8.0;
/// Maximum number of interior novelty boundaries (→ at most this + 1 segments).
const MAX_BOUNDARIES: usize = 11;
/// Novelty peak threshold: `mean + this·std` of the normalised novelty curve.
/// Calibrated on a real commercial library (60-track random sample): at 0.5
/// the MAX_BOUNDARIES cap bound on most 3-4 minute pop tracks (median 12
/// segments, cap binding >50%); at 2.0 the distribution centres on ~8 segments
/// (p25=6, p75=9) with the cap binding <10% and no degenerate
/// under-segmentation, while the synthetic known-structure tests still recover
/// their boundaries. Tuning for boundary *accuracy* (vs. plausibility) needs
/// annotated structure data and is future work.
const NOVELTY_THRESH_STD: Float = 2.0;
/// Absolute floor for the normalised novelty threshold.
const NOVELTY_THRESH_FLOOR: Float = 0.25;

/// A structural section with its time span, in seconds.
///
/// Segments are contiguous, ordered, and cover the whole track: the first
/// starts at 0.0 and the last ends at the track duration.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentEvent {
    pub start_sec: Float,
    pub end_sec: Float,
    /// Mean perceptual energy (0-1) over the span.
    pub energy: Float,
    /// How much the music changes where the section starts, from 0 to 1, the
    /// track's largest change. `None` at the start of the track, within 4 bars of
    /// its ends, and with fewer than 16 bars.
    pub strength: Option<Float>,
}

/// Result of structural analysis.
pub struct StructureResult {
    /// Time-resolved perceptual energy (0-1), one value per window.
    pub energy_curve: Vec<Float>,
    /// Seconds between successive `energy_curve` samples.
    pub energy_curve_hop_sec: Float,
    /// Contiguous sections covering the track. See [`SegmentEvent`].
    pub segments: Vec<SegmentEvent>,
    /// Where the main part enters, kick and bass in full (seconds); 0 without an
    /// intro.
    pub intro_end_sec: Float,
    /// Where the main part ends for good (seconds); the duration without an outro.
    pub outro_start_sec: Float,
    /// Coarse 1-10 energy level derived from mean energy.
    pub energy_level: u8,
}

/// Map a 0-1 perceptual energy value to an integer 1-10 level.
///
/// See the module docs: the 0.25-0.60 band of the sigmoid-shaped energy model
/// (measured over a large real-music library) is stretched across 1-10 so real
/// music spreads out instead of clustering. Monotonic non-decreasing in `e`.
pub fn energy_level_from_energy(e: Float) -> u8 {
    let t = ((e - 0.25) / (0.60 - 0.25)).clamp(0.0, 1.0);
    1 + (t * 9.0).round() as u8
}

/// Compute structural features from per-frame pipeline arrays.
///
/// `rms_frames`, `centroids`, `bandwidths` are per-frame (length `n_frames`);
/// `bandwidths` may be empty if not available (treated as 0). `s_db` is the mel
/// dB spectrogram `(n_mels, n_frames)`; `dct_matrix` is `(N_MFCC, n_mels)`.
/// `log_mel` is `ln(1 + P)` of the mel power, shaped like `s_db`, and
/// `downbeats` are the bar starts in frame units, ascending. The first `low_bands`
/// mel bands are those below 150 Hz.
/// `onset_frames` are onset positions in frame units. `fps` is frames/second
/// (`sr / hop_length`).
#[allow(clippy::too_many_arguments)]
pub fn analyze_structure(
    rms_frames: &[Float],
    centroids: &[Float],
    bandwidths: &[Float],
    s_db: ArrayView2<Float>,
    dct_matrix: ArrayView2<Float>,
    log_mel: ArrayView2<Float>,
    low_bands: usize,
    downbeats: &[usize],
    onset_frames: &[usize],
    fps: Float,
    duration_sec: Float,
) -> StructureResult {
    let n_frames = rms_frames.len();
    let n_mels = s_db.shape()[0];
    let have_bw = bandwidths.len() == n_frames;

    let win_frames = ((WIN_SEC * fps).round() as usize).max(1);
    let hop_frames = ((HOP_SEC * fps).round() as usize).max(1);
    // Actual seconds between window starts (frame-quantized, ≈ HOP_SEC). This is
    // the true index→time factor: `win_start_sec[i] == i * hop_sec`.
    let hop_sec = hop_frames as Float / fps;

    // ---- Build per-window energy curve + timbral descriptors ----
    let mut energy_curve: Vec<Float> = Vec::new();
    let mut win_start_sec: Vec<Float> = Vec::new();
    let mut descriptors: Vec<[Float; N_MFCC]> = Vec::new();

    let mut start_frame = 0usize;
    while start_frame < n_frames.max(1) {
        let end_frame = (start_frame + win_frames).min(n_frames);
        let nf = end_frame.saturating_sub(start_frame).max(1);

        // Aggregate scalar features over the window.
        let mut sum_rms = 0.0;
        let mut sum_cent = 0.0;
        let mut sum_bw = 0.0;
        for t in start_frame..end_frame {
            sum_rms += rms_frames[t];
            sum_cent += centroids[t];
            if have_bw {
                sum_bw += bandwidths[t];
            }
        }
        let mean_rms = sum_rms / nf as Float;
        let mean_cent = sum_cent / nf as Float;
        let mean_bw = if have_bw { sum_bw / nf as Float } else { 0.0 };

        // Onsets landing in this window → local onset density (onsets/sec).
        let win_sec = nf as Float / fps;
        let n_onsets = onset_frames
            .iter()
            .filter(|&&f| f >= start_frame && f < end_frame)
            .count();
        let onset_density = n_onsets as Float / win_sec.max(1e-6);

        let e = perceptual::energy(mean_rms, mean_cent, onset_density, mean_bw);
        energy_curve.push(e);
        win_start_sec.push(start_frame as Float / fps);

        // Timbral descriptor: mean MFCC over the window.
        // MFCC[k] = sum_m dct[k,m] * s_db[m,t]; mean over frames == DCT of the
        // per-mel mean, so accumulate the mel sum once then apply the DCT.
        let mut mel_sum = vec![0.0_f32; n_mels];
        for t in start_frame..end_frame {
            for m in 0..n_mels {
                mel_sum[m] += s_db[(m, t)];
            }
        }
        let mut desc = [0.0_f32; N_MFCC];
        for k in 0..N_MFCC {
            let mut acc = 0.0;
            for m in 0..n_mels {
                acc += dct_matrix[(k, m)] * mel_sum[m];
            }
            desc[k] = acc / nf as Float;
        }
        descriptors.push(desc);

        if end_frame >= n_frames {
            break;
        }
        start_frame += hop_frames;
    }

    let n_win = energy_curve.len();
    let mean_energy = if n_win > 0 {
        energy_curve.iter().sum::<Float>() / n_win as Float
    } else {
        0.0
    };
    let energy_level = energy_level_from_energy(mean_energy);

    // ---- Segment boundaries: block matching on bars, else Foote novelty ----
    let boundaries: Vec<(Float, Option<Float>)> = if !has_variation(&descriptors) {
        Vec::new()
    } else if let Some(bar_starts) = bar_boundaries(log_mel, downbeats, fps, duration_sec) {
        bar_starts
    } else {
        let kernel_half = ((KERNEL_SEC / HOP_SEC).round() as usize).max(2);
        let min_gap = ((MIN_SEGMENT_SEC / HOP_SEC).round() as usize).max(1);
        let mut picked = if n_win >= 4 * kernel_half {
            let novelty = checkerboard_novelty(&normalised_descriptors(&descriptors), kernel_half);
            pick_boundaries(&novelty, &win_start_sec, min_gap)
        } else {
            Vec::new()
        };
        picked.retain(|&b| b > MIN_SEGMENT_SEC * 0.5 && b < duration_sec - MIN_SEGMENT_SEC * 0.5);
        picked.into_iter().map(|b| (b, None)).collect()
    };

    // ---- Assemble contiguous segments ----
    let mut cuts: Vec<(Float, Option<Float>)> = Vec::with_capacity(boundaries.len() + 2);
    cuts.push((0.0, None));
    cuts.extend(boundaries);
    cuts.push((duration_sec, None));
    cuts.sort_by(|a, b| a.0.total_cmp(&b.0));
    cuts.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-3);

    let mut segments: Vec<SegmentEvent> = Vec::new();
    for w in cuts.windows(2) {
        let ((start, strength), (end, _)) = (w[0], w[1]);
        if end - start < 1e-3 {
            continue;
        }
        let me = segment_mean_energy(&energy_curve, &win_start_sec, start, end, mean_energy);
        segments.push(SegmentEvent {
            start_sec: start,
            end_sec: end,
            energy: me,
            strength,
        });
    }
    if segments.is_empty() {
        segments.push(SegmentEvent {
            start_sec: 0.0,
            end_sec: duration_sec.max(0.0),
            energy: mean_energy,
            strength: None,
        });
    }

    let low_power: Vec<f64> = log_mel
        .slice(s![..low_bands, ..])
        .axis_iter(Axis(1))
        .map(|bands| bands.iter().map(|&v| f64::from(v).exp_m1()).sum())
        .collect();
    let (intro_end_sec, outro_start_sec) = intro_outro(&segments, &low_power, fps, duration_sec);

    StructureResult {
        energy_curve,
        energy_curve_hop_sec: hop_sec,
        segments,
        intro_end_sec,
        outro_start_sec,
        energy_level,
    }
}

/// Interior section boundaries (seconds, strength) from the block matching on
/// bars, each of them a bar start. `None` with fewer than `MIN_BARS` bars or when every
/// pair of bars is equally far apart.
fn bar_boundaries(
    log_mel: ArrayView2<Float>,
    downbeats: &[usize],
    fps: Float,
    duration_sec: Float,
) -> Option<Vec<(Float, Option<Float>)>> {
    let edges = bar_edges(downbeats, fps as f64, duration_sec as f64);
    if edges.len() <= MIN_BARS {
        return None;
    }
    let similarity = bar_similarity(log_mel, &edges, fps as f64)?;
    let starts = block_matching(&similarity);
    let strength = boundary_strength(&similarity);
    // The first section starts with the track, not with its first bar.
    Some(starts[1..].iter().map(|&bar| (edges[bar] as Float, strength[bar])).collect())
}

/// Checkerboard novelty at the start of every bar over the track's largest,
/// clamped to 0 from below. `None` where the kernel of [`NOVELTY_HALF_BARS`] bars
/// on either side leaves the track, and everywhere without any novelty.
/// `similarity` is that of [`bar_similarity`].
fn boundary_strength(similarity: &[[f64; KERNEL_BANDS]]) -> Vec<Option<Float>> {
    const WIDTH: usize = 2 * NOVELTY_HALF_BARS;
    // The kernel reaches WIDTH - 1 bars from the diagonal.
    const { assert!(WIDTH - 1 <= KERNEL_BANDS) };
    // Gaussian taper of σ = half the half-width, as in the code of Vande Veire &
    // De Bie 2018 (`gaussian(2*N, std=N/2)`), negative before the boundary.
    let taper: [f64; WIDTH] = std::array::from_fn(|k| {
        let x = k as f64 + 0.5 - NOVELTY_HALF_BARS as f64;
        x.signum() * (-0.5 * (x / (NOVELTY_HALF_BARS as f64 / 2.0)).powi(2)).exp()
    });
    let novelty: Vec<Option<f64>> = (0..similarity.len())
        .map(|bar| {
            let first = bar.checked_sub(NOVELTY_HALF_BARS)?;
            let rows = similarity.get(first..first + WIDTH)?;
            // A bar's similarity to itself is 1; every other pair counts twice.
            Some(rows.iter().enumerate().map(|(a, row)| {
                let after: f64 = taper[a + 1..].iter().zip(row).map(|(t, s)| t * s).sum();
                taper[a] * (taper[a] + 2.0 * after)
            }).sum())
        })
        .collect();
    let largest = novelty.iter().flatten().copied().fold(0.0, f64::max);
    novelty
        .into_iter()
        .map(|v| v.filter(|_| largest > 0.0).map(|v| (v / largest).max(0.0) as Float))
        .collect()
}

/// Edges of the bars in seconds: bar `i` runs from edge `i` to edge `i + 1`.
fn bar_edges(downbeats: &[usize], fps: f64, duration_sec: f64) -> Vec<f64> {
    let lengths: Vec<Float> = downbeats
        .windows(2)
        .map(|w| (w[1] - w[0]) as Float)
        .collect();
    if lengths.is_empty() {
        return Vec::new();
    }
    let half_bar = 0.5 * crate::beatgrid::median(&lengths) as f64 / fps;

    let mut edges: Vec<f64> = downbeats
        .iter()
        .map(|&frame| frame as f64 / fps)
        .filter(|&t| t < duration_sec)
        .collect();
    if edges.last().is_some_and(|&t| duration_sec - t >= half_bar) {
        edges.push(duration_sec);
    }
    if edges.first().is_some_and(|&t| t >= half_bar) {
        edges.insert(0, 0.0);
    }
    edges
}

/// Similarity of every bar to the next `KERNEL_BANDS` bars: entry `[i][k]` is
/// that of bars `i` and `i + k + 1`, 0 past the last bar.
///
/// The scale needs the spread of the distances over all pairs, so the whole
/// matrix is computed, but in blocks, and only the near bands are kept.
/// `None` when the distances have no spread.
fn bar_similarity(
    log_mel: ArrayView2<Float>,
    edges: &[f64],
    fps: f64,
) -> Option<Vec<[f64; KERNEL_BANDS]>> {
    let n = edges.len() - 1;
    let (n_mels, n_frames) = log_mel.dim();
    let dim = n_mels * BAR_SAMPLES;

    let mut vectors = vec![0.0_f32; n * dim];
    vectors
        .par_chunks_mut(dim)
        .zip(edges.par_windows(2))
        .for_each(|(vector, edge)| {
            let frames: [usize; BAR_SAMPLES] = std::array::from_fn(|k| {
                let t = edge[0] + (edge[1] - edge[0]) * k as f64 / BAR_SAMPLES as f64;
                ((t * fps).round_ties_even() as usize).min(n_frames - 1)
            });
            for (band, row) in vector.chunks_exact_mut(BAR_SAMPLES).zip(log_mel.rows()) {
                for (v, &f) in band.iter_mut().zip(&frames) {
                    *v = row[f];
                }
            }
            let energy: f64 = vector.iter().map(|&v| v as f64 * v as f64).sum();
            let norm = (energy.sqrt() as Float).max(1e-10);
            vector.iter_mut().for_each(|v| *v /= norm);
        });
    let vectors = ArrayView2::from_shape((n, dim), &vectors).expect("one vector per bar");

    // Squared distances of the near bands, and the sums over all pairs. The
    // blocks are added up in order: the result does not depend on the threads.
    let mut near = vec![[0.0_f64; KERNEL_BANDS]; n];
    let sums: Vec<(f64, f64)> = near
        .par_chunks_mut(DISTANCE_BLOCK)
        .enumerate()
        .map(|(block, near)| {
            let first = block * DISTANCE_BLOCK;
            let products = vectors
                .slice(s![first..first + near.len(), ..])
                .dot(&vectors.slice(s![first.., ..]).t());
            let (mut sum, mut sum_sq) = (0.0, 0.0);
            for (i, row) in products.rows().into_iter().enumerate() {
                for (k, &dot) in row.iter().skip(i + 1).enumerate() {
                    let d2 = (2.0 - 2.0 * dot as f64).max(0.0);
                    sum += d2.sqrt();
                    sum_sq += d2;
                    if k < KERNEL_BANDS {
                        near[i][k] = d2;
                    }
                }
            }
            (sum, sum_sq)
        })
        .collect();
    let pairs = (n * (n - 1) / 2) as f64;
    let mean = sums.iter().map(|s| s.0).sum::<f64>() / pairs;
    let variance = sums.iter().map(|s| s.1).sum::<f64>() / pairs - mean * mean;
    if variance <= 0.0 {
        return None;
    }
    let std = variance.sqrt();

    for (i, row) in near.iter_mut().enumerate() {
        for (k, v) in row.iter_mut().enumerate() {
            *v = if i + k + 1 < n {
                (-*v / (2.0 * std)).exp()
            } else {
                0.0
            };
        }
    }
    Some(near)
}

/// Length penalty of a segment, "modulo 8" in the paper.
fn length_penalty(bars: usize) -> f64 {
    if bars == 8 {
        0.0
    } else if bars.is_multiple_of(4) {
        0.25
    } else if bars.is_multiple_of(2) {
        0.5
    } else {
        1.0
    }
}

/// First bar of every segment of the best segmentation, from the similarities
/// of [`bar_similarity`].
fn block_matching(similarity: &[[f64; KERNEL_BANDS]]) -> Vec<usize> {
    let n = similarity.len();
    // scores[a][p - 1]: bars a..a + p, divided by p. Lengths past the end stay 0
    // and are never read.
    let scores: Vec<[f64; MAX_SEGMENT_BARS]> = (0..n)
        .map(|a| {
            let mut row = [0.0; MAX_SEGMENT_BARS];
            let mut sum = 0.0;
            for p in 1..=MAX_SEGMENT_BARS.min(n - a) {
                let last = a + p - 1;
                for k in 0..KERNEL_BANDS.min(p - 1) {
                    sum += 2.0 * similarity[last - k - 1][k];
                }
                row[p - 1] = sum / p as f64;
            }
            row
        })
        .collect();
    // The unit of the penalty: the best 8-bar segment, per bar.
    let unit = scores
        .iter()
        .take((n + 1).saturating_sub(8))
        .map(|row| row[7])
        .fold(0.0, f64::max)
        / 8.0;

    // best[e], start[e]: the best segmentation of the first e bars and where its
    // last segment starts.
    let mut best = vec![0.0_f64; n + 1];
    let mut start = vec![0usize; n + 1];
    for e in 1..=n {
        best[e] = f64::NEG_INFINITY;
        // Longest first with a strict comparison: a tie keeps the longest segment.
        for p in (1..=MAX_SEGMENT_BARS.min(e)).rev() {
            let a = e - p;
            let total = best[a] + scores[a][p - 1] - PENALTY_WEIGHT * length_penalty(p) * unit;
            if total > best[e] {
                best[e] = total;
                start[e] = a;
            }
        }
    }

    let mut starts = Vec::new();
    let mut e = n;
    while e > 0 {
        e = start[e];
        starts.push(e);
    }
    starts.reverse();
    starts
}

/// Mean descriptor across all windows (per dimension).
fn descriptor_mean(descriptors: &[[Float; N_MFCC]]) -> [Float; N_MFCC] {
    let mut mean = [0.0_f32; N_MFCC];
    for d in descriptors {
        for k in 0..N_MFCC {
            mean[k] += d[k];
        }
    }
    let n = descriptors.len().max(1) as Float;
    for k in 0..N_MFCC {
        mean[k] /= n;
    }
    mean
}

/// Whether the descriptors carry meaningful timbral variation.
///
/// A constant or silent track has descriptors that are all essentially equal;
/// the only differences are floating-point residuals (e.g. from trailing
/// partial windows). Running the SSM/novelty pipeline on those would fabricate
/// boundaries out of numerical noise, so we bail out when the largest deviation
/// from the mean is negligible relative to the descriptor scale.
fn has_variation(descriptors: &[[Float; N_MFCC]]) -> bool {
    if descriptors.len() < 2 {
        return false;
    }
    let mean = descriptor_mean(descriptors);
    let mut max_dev = 0.0_f32;
    let mut scale = 0.0_f32;
    for d in descriptors {
        let mut dev = 0.0;
        let mut raw = 0.0;
        for k in 0..N_MFCC {
            dev += (d[k] - mean[k]).powi(2);
            raw += d[k] * d[k];
        }
        max_dev = max_dev.max(dev.sqrt());
        scale = scale.max(raw.sqrt());
    }
    // Relative floor rejects FP-noise-only variation; absolute floor guards the
    // all-zero-descriptor (true silence) case.
    max_dev > 1e-2 * scale.max(1e-6) && max_dev > 1e-3
}

/// Prepare the per-window descriptors for the cosine self-similarity matrix.
///
/// Descriptors are mean-centred per dimension (removes the constant timbral
/// offset so the SSM reflects *relative* change) then L2-normalised per window,
/// so `S[i,j]`, the dot product of rows `i` and `j`, is a cosine similarity in
/// roughly [-1, 1].
fn normalised_descriptors(descriptors: &[[Float; N_MFCC]]) -> Vec<[Float; N_MFCC]> {
    let n = descriptors.len();
    let mean = descriptor_mean(descriptors);
    // Centre + L2 normalise.
    let mut norm: Vec<[Float; N_MFCC]> = Vec::with_capacity(n);
    for d in descriptors {
        let mut v = [0.0_f32; N_MFCC];
        let mut mag = 0.0;
        for k in 0..N_MFCC {
            v[k] = d[k] - mean[k];
            mag += v[k] * v[k];
        }
        let mag = mag.sqrt();
        if mag > 1e-9 {
            for k in 0..N_MFCC {
                v[k] /= mag;
            }
        }
        norm.push(v);
    }
    norm
}

/// Slide a Gaussian-tapered checkerboard kernel down the SSM diagonal.
///
/// The kernel reads the matrix only within `2 * l` windows of the diagonal, so
/// each `S[i,j]` it needs is computed on the spot from the normalised
/// descriptors: the full matrix, quadratic in the track length, is never built.
fn checkerboard_novelty(norm: &[[Float; N_MFCC]], l: usize) -> Vec<Float> {
    let n = norm.len();
    let size = 2 * l;
    let sigma = l as Float / 2.0;
    let two_sig2 = 2.0 * sigma * sigma;

    // Kernel[a,b] = sign(da·db) · Gaussian(da,db), da/db centred on the corner.
    let mut kernel = vec![0.0_f32; size * size];
    for a in 0..size {
        for b in 0..size {
            let da = a as Float - l as Float + 0.5;
            let db = b as Float - l as Float + 0.5;
            let g = (-(da * da + db * db) / two_sig2).exp();
            let sign = (da * db).signum();
            kernel[a * size + b] = sign * g;
        }
    }

    let mut novelty = vec![0.0_f32; n];
    for i in 0..n {
        // Need indices i-l .. i+l-1 in range.
        if i < l || i + l > n {
            continue;
        }
        let mut acc = 0.0;
        for a in 0..size {
            let row = &norm[i + a - l];
            let krow = &kernel[a * size..a * size + size];
            for b in 0..size {
                let other = &norm[i + b - l];
                let mut dot = 0.0;
                for k in 0..N_MFCC {
                    dot += row[k] * other[k];
                }
                acc += krow[b] * dot;
            }
        }
        novelty[i] = acc;
    }
    novelty
}

/// Normalise novelty, threshold adaptively, and greedily pick peaks.
fn pick_boundaries(novelty: &[Float], win_start_sec: &[Float], min_gap: usize) -> Vec<Float> {
    let n = novelty.len();
    let max_nov = novelty.iter().copied().fold(0.0_f32, Float::max);
    if max_nov <= 1e-6 {
        return Vec::new();
    }
    // Normalise positive part to [0, 1].
    let norm: Vec<Float> = novelty.iter().map(|&v| (v / max_nov).max(0.0)).collect();

    // Adaptive threshold over the region where the kernel is defined (nonzero).
    let valid: Vec<Float> = norm.iter().copied().filter(|&v| v > 0.0).collect();
    let thresh = if valid.is_empty() {
        return Vec::new();
    } else {
        let mean = valid.iter().sum::<Float>() / valid.len() as Float;
        let var = valid.iter().map(|&v| (v - mean).powi(2)).sum::<Float>() / valid.len() as Float;
        (mean + NOVELTY_THRESH_STD * var.sqrt()).max(NOVELTY_THRESH_FLOOR)
    };

    // Candidate = strict local maximum above threshold.
    let mut candidates: Vec<usize> = Vec::new();
    for i in 1..n.saturating_sub(1) {
        if norm[i] >= thresh && norm[i] > norm[i - 1] && norm[i] >= norm[i + 1] {
            candidates.push(i);
        }
    }
    // Greedy selection in novelty-descending order with min-gap spacing.
    candidates.sort_by(|&a, &b| norm[b].partial_cmp(&norm[a]).unwrap());
    let mut chosen: Vec<usize> = Vec::new();
    for &c in &candidates {
        if chosen.len() >= MAX_BOUNDARIES {
            break;
        }
        if chosen
            .iter()
            .all(|&s| (s as isize - c as isize).unsigned_abs() >= min_gap)
        {
            chosen.push(c);
        }
    }
    chosen.sort_unstable();
    chosen.iter().map(|&i| win_start_sec[i]).collect()
}

/// Mean energy over windows whose start falls in `[start, end)`.
fn segment_mean_energy(
    energy_curve: &[Float],
    win_start_sec: &[Float],
    start: Float,
    end: Float,
    fallback: Float,
) -> Float {
    let mut sum = 0.0;
    let mut count = 0usize;
    for (w, &t) in win_start_sec.iter().enumerate() {
        if t >= start && t < end {
            sum += energy_curve[w];
            count += 1;
        }
    }
    if count > 0 {
        sum / count as Float
    } else {
        fallback
    }
}

/// Where the main part enters and where it ends (seconds): see "Intro / outro" in
/// the module docs. `low_power` is the power below [`LOW_BAND_MAX_HZ`] per frame.
fn intro_outro(
    segments: &[SegmentEvent],
    low_power: &[f64],
    fps: Float,
    duration_sec: Float,
) -> (Float, Float) {
    let strong = |seg: &&SegmentEvent| seg.strength.is_some_and(|v| v >= STRONG_BOUNDARY);
    let boundaries: Vec<Float> = segments.iter().filter(strong).map(|seg| seg.start_sec).collect();

    let mean = |power: &[f64]| power.iter().sum::<f64>() / power.len().max(1) as f64;
    let frame = |sec: Float| ((sec * fps).round() as usize).min(low_power.len());
    let mut edges = vec![0];
    edges.extend(boundaries.iter().map(|&sec| frame(sec)));
    edges.push(low_power.len());
    let parts: Vec<f64> = edges.windows(2).map(|w| mean(&low_power[w[0]..w[1]])).collect();
    let track = mean(low_power);

    // Boundary `i` lies between parts `i` and `i + 1`.
    let enters = |i: usize| parts[i + 1] > track && parts[i + 1] > parts[i];
    let ends = |i: usize| parts[i] > track && parts[i] > parts[i + 1];
    let intro = (0..boundaries.len()).find(|&i| enters(i));
    let after_intro = intro.map_or(0, |i| i + 1);
    let outro = (after_intro..boundaries.len()).rev().find(|&i| ends(i));
    (
        intro.map_or(0.0, |i| boundaries[i]),
        outro.map_or(duration_sec, |i| boundaries[i]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    // Build synthetic per-frame arrays with a known low/high/low structure.
    // Returns (rms, centroid, bandwidth, s_db, dct, onset_frames, fps, duration).
    struct Synth {
        rms: Vec<Float>,
        cent: Vec<Float>,
        bw: Vec<Float>,
        s_db: Array2<Float>,
        dct: Array2<Float>,
        onsets: Vec<usize>,
        fps: Float,
        dur: Float,
    }

    fn synth_low_high_low() -> Synth {
        // 30s quiet -> 60s loud/broadband -> 30s quiet, at ~43 fps.
        let fps = 43.0;
        let n_mels = 16;
        let secs = [(30.0, false), (60.0, true), (30.0, false)];
        let mut rms = Vec::new();
        let mut cent = Vec::new();
        let mut bw = Vec::new();
        let mut onsets = Vec::new();
        let mut mel_cols: Vec<Vec<Float>> = Vec::new();
        let mut frame = 0usize;
        for &(dur, loud) in &secs {
            let nf = (dur * fps) as usize;
            for _ in 0..nf {
                if loud {
                    rms.push(0.35);
                    cent.push(3000.0);
                    bw.push(2500.0);
                    // broadband spectrum
                    mel_cols.push((0..n_mels).map(|m| -10.0 - m as Float).collect());
                    if frame.is_multiple_of(10) {
                        onsets.push(frame);
                    }
                } else {
                    rms.push(0.03);
                    cent.push(500.0);
                    bw.push(400.0);
                    // low-frequency, narrowband spectrum
                    mel_cols.push(
                        (0..n_mels)
                            .map(|m| if m < 2 { -20.0 } else { -70.0 })
                            .collect(),
                    );
                    if frame.is_multiple_of(40) {
                        onsets.push(frame);
                    }
                }
                frame += 1;
            }
        }
        let n_frames = mel_cols.len();
        let mut s_db = Array2::<Float>::zeros((n_mels, n_frames));
        for (t, col) in mel_cols.iter().enumerate() {
            for m in 0..n_mels {
                s_db[(m, t)] = col[m];
            }
        }
        // Simple DCT-II matrix (13 x n_mels).
        let dct = Array2::from_shape_fn((N_MFCC, n_mels), |(k, m)| {
            let norm = if k == 0 {
                (1.0 / n_mels as Float).sqrt()
            } else {
                (2.0 / n_mels as Float).sqrt()
            };
            norm * (std::f32::consts::PI * k as Float * (2 * m + 1) as Float
                / (2.0 * n_mels as Float))
                .cos()
        });
        let dur = n_frames as Float / fps;
        Synth {
            rms,
            cent,
            bw,
            s_db,
            dct,
            onsets,
            fps,
            dur,
        }
    }

    fn run(s: &Synth) -> StructureResult {
        analyze_structure(
            &s.rms,
            &s.cent,
            &s.bw,
            s.s_db.view(),
            s.dct.view(),
            s.s_db.view(),
            2,
            &[],
            &s.onsets,
            s.fps,
            s.dur,
        )
    }

    // Contrasting blocks come back as they are. (A uniform block of 12 or 16 bars
    // does not: with the 7-band kernel 8 + 4 and 8 + 8 score higher, a property
    // of the method.)
    #[test]
    fn test_block_matching_returns_contrasting_blocks() {
        let label = |bar: usize| [8, 14, 22].iter().filter(|&&end| bar >= end).count();
        let similarity: Vec<[f64; KERNEL_BANDS]> = (0..22)
            .map(|i| std::array::from_fn(|k| f64::from(u8::from(label(i) == label(i + k + 1)))))
            .collect();
        assert_eq!(block_matching(&similarity), [0, 8, 14]);
        // Without any similarity every segmentation scores 0: the tie goes to the
        // longest segment, counted from the end.
        assert_eq!(block_matching(&[[0.0; KERNEL_BANDS]; 40]), [0, 8]);
    }

    // A uniform stretch of 16 bars is cut in the middle, but only the change after
    // it is strong.
    #[test]
    fn test_strength_tells_a_change_from_a_cut_in_a_uniform_stretch() {
        let label = |bar: usize| usize::from(bar >= 16);
        let similarity: Vec<[f64; KERNEL_BANDS]> = (0..32)
            .map(|i| {
                std::array::from_fn(|k| {
                    let j = i + k + 1;
                    if j < 32 && label(i) == label(j) { 1.0 } else { 0.0 }
                })
            })
            .collect();
        assert_eq!(block_matching(&similarity), [0, 8, 16, 24]);
        let strength = boundary_strength(&similarity);
        assert_eq!(strength[16], Some(1.0));
        assert!(strength[8].unwrap() < 1e-6 && strength[24].unwrap() < 1e-6);
        // The kernel needs 4 bars on either side.
        assert!(strength[3].is_none() && strength[4].is_some());
        assert!(strength[28].is_some() && strength[29].is_none());
    }

    // Sections of 8, 6 and 8 bars with the first downbeat late enough for a bar
    // of its own before it: the boundaries are downbeats, although the last one
    // is too close to its neighbour for the novelty fallback's spacing.
    #[test]
    fn test_boundaries_are_bar_starts() {
        let fps = 43.0;
        let (n_mels, bar, lead) = (16, 43, 30);
        let sections = [8, 6, 8];
        let n_frames = lead + 22 * bar + 10;
        let downbeats: Vec<usize> = (0..=22).map(|b| lead + b * bar).collect();
        let section = |t: usize| match t.saturating_sub(lead) / bar {
            b if b < sections[0] => 0,
            b if b < sections[0] + sections[1] => 1,
            _ => 2,
        };
        // Each section fills its own five mel bands.
        let power = Array2::from_shape_fn((n_mels, n_frames), |(m, t)| {
            if m / 5 == section(t) {
                100.0
            } else {
                0.01
            }
        });
        let s_db = power.mapv(|p: Float| 10.0 * p.log10());
        let log_mel = power.mapv(Float::ln_1p);
        let dct = synth_low_high_low().dct;
        let dur = n_frames as Float / fps;
        let r = analyze_structure(
            &vec![0.2; n_frames],
            &vec![1500.0; n_frames],
            &[],
            s_db.view(),
            dct.view(),
            log_mel.view(),
            2,
            &downbeats,
            &[],
            fps,
            dur,
        );
        let starts: Vec<Float> = r.segments.iter().map(|seg| seg.start_sec).collect();
        let sec = |b: usize| downbeats[b] as Float / fps;
        assert_eq!(starts.len(), 3, "{starts:?}");
        assert_eq!(starts[0], 0.0);
        assert!((starts[1] - sec(8)).abs() < 1e-5 && (starts[2] - sec(14)).abs() < 1e-5);
        assert_eq!(r.segments[2].end_sec, dur);
        assert!(r.segments[0].strength.is_none());
        assert!(r.segments[1..].iter().all(|seg| seg.strength.is_some_and(|v| v > 0.5)));
        for w in r.segments.windows(2) {
            assert_eq!(w[0].end_sec, w[1].start_sec);
        }
    }

    #[test]
    fn test_boundaries_near_truth() {
        let s = synth_low_high_low();
        let r = run(&s);
        // Expect a boundary near 30s and near 90s.
        let interior: Vec<Float> = r.segments.iter().skip(1).map(|seg| seg.start_sec).collect();
        let near = |target: Float| interior.iter().any(|&b| (b - target).abs() < 6.0);
        assert!(near(30.0), "expected boundary near 30s, got {:?}", interior);
        assert!(near(90.0), "expected boundary near 90s, got {:?}", interior);
        // Sane count.
        assert!(
            r.segments.len() >= 3 && r.segments.len() <= 12,
            "segment count {} out of range",
            r.segments.len()
        );
    }

    #[test]
    fn test_energy_curve_shape_and_length() {
        let s = synth_low_high_low();
        let r = run(&s);
        // Length ≈ duration / hop.
        let expected = (s.dur / r.energy_curve_hop_sec).round() as usize;
        assert!(
            (r.energy_curve.len() as isize - expected as isize).abs() <= 2,
            "curve len {} vs expected {}",
            r.energy_curve.len(),
            expected
        );
        // Low-high-low shape: middle window much higher than the ends.
        let n = r.energy_curve.len();
        let early = r.energy_curve[n / 10];
        let mid = r.energy_curve[n / 2];
        let late = r.energy_curve[n - n / 10 - 1];
        assert!(
            mid > early + 0.2,
            "mid {} should exceed early {}",
            mid,
            early
        );
        assert!(mid > late + 0.2, "mid {} should exceed late {}", mid, late);
    }

    // Parts of 30 s; the boundaries at 30 s and 120 s are weak.
    #[test]
    fn test_intro_and_outro_are_strong_boundaries_of_the_main_part() {
        let part = |low: &[f64]| -> (Float, Float) {
            let strength = [None, Some(0.1), Some(0.5), Some(1.0), Some(0.2), Some(0.3)];
            let segments: Vec<SegmentEvent> = (0..6)
                .map(|i| SegmentEvent {
                    start_sec: i as Float * 30.0,
                    end_sec: (i + 1) as Float * 30.0,
                    energy: 0.5,
                    strength: strength[i],
                })
                .collect();
            let low_power: Vec<f64> = low.iter().flat_map(|&v| std::iter::repeat_n(v, 300)).collect();
            intro_outro(&segments, &low_power, 10.0, 180.0)
        };
        // The kick alone, then the main part with a break in it, then the kick.
        assert_eq!(part(&[1.0, 1.0, 9.0, 9.0, 9.0, 1.0]), (60.0, 150.0));
        // The low end rises at a weak boundary: the next strong one counts.
        assert_eq!(part(&[0.0, 9.0, 9.0, 9.0, 9.0, 1.0]), (60.0, 150.0));
        // Main part from the first second to the last.
        assert_eq!(part(&[5.0; 6]), (0.0, 180.0));
        // An end before the entry is not the outro.
        assert_eq!(part(&[9.0, 9.0, 1.0, 9.0, 9.0, 9.0]), (90.0, 180.0));
        assert_eq!(intro_outro(&[], &[], 10.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn test_segments_cover_and_order() {
        let s = synth_low_high_low();
        let r = run(&s);
        assert!(
            r.segments.first().unwrap().start_sec.abs() < 1e-3,
            "first must start at 0"
        );
        assert!(
            (r.segments.last().unwrap().end_sec - s.dur).abs() < 1e-2,
            "last must end at duration"
        );
        for w in r.segments.windows(2) {
            assert!(
                (w[0].end_sec - w[1].start_sec).abs() < 1e-3,
                "segments must be contiguous"
            );
            assert!(w[0].end_sec > w[0].start_sec, "segments must be ordered");
        }
    }

    #[test]
    fn test_energy_level_monotonic() {
        // Level never decreases as energy rises.
        let mut prev = 0u8;
        let mut e = 0.0;
        while e <= 1.0 {
            let lvl = energy_level_from_energy(e);
            assert!(lvl >= prev, "level dropped at e={}", e);
            assert!((1..=10).contains(&lvl), "level {} out of range", lvl);
            prev = lvl;
            e += 0.01;
        }
        assert_eq!(energy_level_from_energy(0.0), 1);
        assert_eq!(energy_level_from_energy(1.0), 10);
    }

    #[test]
    fn test_energy_level_louder_brighter_not_lower() {
        // Louder + brighter feeds a higher perceptual energy → level must not drop.
        let quiet = perceptual::energy(0.05, 600.0, 1.0, 500.0);
        let loud = perceptual::energy(0.35, 3000.0, 5.0, 2500.0);
        assert!(
            energy_level_from_energy(loud) >= energy_level_from_energy(quiet),
            "louder/brighter level {} < quieter level {}",
            energy_level_from_energy(loud),
            energy_level_from_energy(quiet)
        );
    }

    #[test]
    fn test_constant_signal_no_spurious_boundaries() {
        // Flat features → no interior boundaries (0 or 1 segment).
        let fps = 43.0;
        let n_mels = 16;
        let n_frames = (120.0 * fps) as usize;
        let rms = vec![0.2_f32; n_frames];
        let cent = vec![1500.0_f32; n_frames];
        let bw = vec![1200.0_f32; n_frames];
        let s_db = Array2::<Float>::from_elem((n_mels, n_frames), -20.0);
        let dct = Array2::from_shape_fn((N_MFCC, n_mels), |(k, m)| {
            let norm = if k == 0 {
                (1.0 / n_mels as Float).sqrt()
            } else {
                (2.0 / n_mels as Float).sqrt()
            };
            norm * (std::f32::consts::PI * k as Float * (2 * m + 1) as Float
                / (2.0 * n_mels as Float))
                .cos()
        });
        let dur = n_frames as Float / fps;
        let downbeats: Vec<usize> = (0..n_frames).step_by(86).collect();
        let r = analyze_structure(
            &rms,
            &cent,
            &bw,
            s_db.view(),
            dct.view(),
            s_db.view(),
            2,
            &downbeats,
            &[],
            fps,
            dur,
        );
        assert!(
            r.segments.len() <= 1,
            "constant signal should not be split, got {} segments",
            r.segments.len()
        );
    }

    #[test]
    fn test_short_track() {
        // < 10s track: should not panic, single segment, curve non-empty.
        let fps = 43.0;
        let n_mels = 16;
        let n_frames = (5.0 * fps) as usize;
        let rms = vec![0.1_f32; n_frames];
        let cent = vec![1000.0_f32; n_frames];
        let bw = vec![800.0_f32; n_frames];
        let s_db = Array2::<Float>::from_elem((n_mels, n_frames), -30.0);
        let dct = Array2::from_shape_fn((N_MFCC, n_mels), |(k, m)| 0.1 * (k + m) as Float);
        let dur = n_frames as Float / fps;
        let r = analyze_structure(
            &rms,
            &cent,
            &bw,
            s_db.view(),
            dct.view(),
            s_db.view(),
            2,
            &[],
            &[],
            fps,
            dur,
        );
        assert!(!r.energy_curve.is_empty());
        assert_eq!(r.segments.len(), 1);
        assert!(r.energy_level >= 1 && r.energy_level <= 10);
    }

    #[test]
    fn test_silence() {
        let fps = 43.0;
        let n_mels = 16;
        let n_frames = (60.0 * fps) as usize;
        let rms = vec![0.0_f32; n_frames];
        let cent = vec![0.0_f32; n_frames];
        let bw = vec![0.0_f32; n_frames];
        let s_db = Array2::<Float>::from_elem((n_mels, n_frames), -80.0);
        let dct = Array2::from_shape_fn((N_MFCC, n_mels), |(k, m)| 0.1 * (k + m) as Float);
        let dur = n_frames as Float / fps;
        let r = analyze_structure(
            &rms,
            &cent,
            &bw,
            s_db.view(),
            dct.view(),
            s_db.view(),
            2,
            &[],
            &[],
            fps,
            dur,
        );
        assert!(r.segments.len() <= 1);
        assert_eq!(r.energy_level, 1, "silence should be level 1");
        assert!(r.intro_end_sec < r.outro_start_sec);
    }
}
