//! Beat grid and downbeat detection.
//!
//! Turns a raw list of tracked beat positions into a *grid*: where the first
//! beat falls in time, which beats are bar-starting downbeats, and how rigidly
//! the beats fit a constant-tempo lattice. This is the information DJ software
//! needs to warp, loop, and align tracks.
//!
//! The analysis is intentionally cheap — it consumes the beats and onset
//! envelope that the pipeline has already computed and adds only O(n_beats)
//! work. It never re-runs tempo estimation; the grid is purely additive.
//!
//! # Concepts
//!
//! - **grid offset**: the time (in seconds) of the first tracked beat. Together
//!   with the tempo this anchors the metric grid.
//! - **downbeats**: the subset of beats that begin a bar. Assuming a meter of
//!   `beats_per_bar` (4 by default), there are `beats_per_bar` possible phase
//!   alignments. The analysis pipeline picks one where the music's sections
//!   change, from the novelty of beat-synchronous spectra
//!   ([`detect_downbeats_phrase`]); on tracks too short for that it falls back
//!   to the kick, from the low and low-mid onset envelopes
//!   ([`detect_downbeats_low_mid`]). [`detect_downbeats`] picks the phase with
//!   the most broadband accent energy.
//! - **grid stability**: a 0..1 score describing how close the inter-beat
//!   intervals are to a single constant value (a rigid grid).

use ndarray::{s, ArrayView1, ArrayView2};

use crate::core::convert::mel_frequencies;
use crate::types::Float;

/// Default meter assumption when no time signature is supplied.
pub const DEFAULT_BEATS_PER_BAR: usize = 4;

/// Half-width (in frames) of the neighbourhood searched for accent energy
/// around each candidate downbeat. Beat frames from the DP tracker can sit a
/// frame or two away from the true onset peak, so a small window makes phase
/// scoring robust without smearing across neighbouring beats.
const ACCENT_WINDOW: usize = 2;

/// Result of beat-grid analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct BeatGrid {
    /// Time (seconds) of the first tracked beat — the grid anchor.
    /// `0.0` when there are no beats.
    pub grid_offset_sec: Float,
    /// Frame indices of bar-starting beats. Always a subset of the input beats.
    pub downbeats: Vec<usize>,
    /// How rigidly the beats fit a constant-tempo grid, in `[0, 1]`.
    /// `1.0` is a perfectly regular grid; lower values indicate jitter.
    /// `0.0` when there are too few beats to judge.
    pub grid_stability: Float,
    /// Meter used for downbeat detection (beats per bar).
    pub beats_per_bar: usize,
}

/// Median of a slice of `Float`s. Returns `0.0` for an empty slice.
pub(crate) fn median(values: &[Float]) -> Float {
    if values.is_empty() {
        return 0.0;
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Time (seconds) of the first beat, i.e. the grid anchor.
///
/// Beat frame indices share the pipeline's frame convention, so the time of a
/// beat is simply `frame * hop_length / sr`.
pub fn grid_offset(beats: &[usize], sr: u32, hop_length: usize) -> Float {
    match beats.first() {
        Some(&f) => f as Float * hop_length as Float / sr as Float,
        None => 0.0,
    }
}

/// Grid stability in `[0, 1]`.
///
/// # Formula
///
/// Let `ibi_i = beats[i+1] - beats[i]` be the inter-beat intervals (in frames),
/// `m = median(ibi)`, and `MAD = median(|ibi_i - m|)` the median absolute
/// deviation. Then
///
/// ```text
/// stability = clamp(1 - MAD / m, 0, 1)
/// ```
///
/// A perfectly regular grid has `MAD = 0`, giving `stability = 1`. Jitter grows
/// `MAD`, monotonically lowering the score. The median/MAD pair is used (rather
/// than mean/std) so a few outlier intervals — e.g. a dropped or doubled beat —
/// do not dominate the estimate.
///
/// Returns `0.0` when there are fewer than two intervals (i.e. fewer than three
/// beats), or when the median interval is non-positive.
///
/// The analysis result's `grid_stability` is measured between sub-frame beat
/// positions, so calling this on the result's `beats` (or reading
/// [`BeatGrid::grid_stability`]) does not reproduce it.
pub fn grid_stability(beats: &[usize]) -> Float {
    let positions: Vec<f64> = beats.iter().map(|&b| b as f64).collect();
    grid_stability_at(&positions)
}

/// [`grid_stability`] from beat positions in fractional frames: the analysis
/// pipeline passes the beats' sub-frame positions, because whole-frame
/// intervals make the score move in steps of about one frame per beat.
pub(crate) fn grid_stability_at(positions: &[f64]) -> Float {
    if positions.len() < 3 {
        return 0.0;
    }
    let ibis: Vec<Float> = positions
        .windows(2)
        .map(|w| (w[1] - w[0]) as Float)
        .collect();
    let m = median(&ibis);
    if m <= 0.0 {
        return 0.0;
    }
    let devs: Vec<Float> = ibis.iter().map(|&x| (x - m).abs()).collect();
    let mad = median(&devs);
    (1.0 - mad / m).clamp(0.0, 1.0)
}

/// Peak accent energy in a small window around a beat frame.
fn accent_at(onset_env: ArrayView1<Float>, frame: usize) -> Float {
    let n = onset_env.len();
    if n == 0 {
        return 0.0;
    }
    let lo = frame.saturating_sub(ACCENT_WINDOW);
    let hi = (frame + ACCENT_WINDOW + 1).min(n);
    if lo >= hi {
        // Frame lies past the end of the envelope.
        return 0.0;
    }
    onset_env
        .slice(ndarray::s![lo..hi])
        .iter()
        .copied()
        .fold(0.0_f32, Float::max)
}

/// Detect downbeats by scoring each metric phase against onset accent energy.
///
/// For a meter of `beats_per_bar`, beat `p` starts the first bar for phase
/// `p in 0..beats_per_bar`; the bar-starting beats for that phase are
/// `beats[p], beats[p + beats_per_bar], beats[p + 2*beats_per_bar], ...`. The
/// phase whose downbeats carry the highest *mean* accent energy (onset strength
/// near the beat) is chosen — kicks and other bar-anchoring accents typically
/// land on beat one.
///
/// Returns the frame indices of the winning phase's downbeats (a subset of
/// `beats`). Empty when `beats` is empty.
pub fn detect_downbeats(
    beats: &[usize],
    onset_env: ArrayView1<Float>,
    beats_per_bar: usize,
) -> Vec<usize> {
    if beats.is_empty() {
        return vec![];
    }
    let bpb = beats_per_bar.max(1);
    if bpb == 1 {
        return beats.to_vec();
    }

    let n_phases = bpb.min(beats.len());
    let mut best_phase = 0usize;
    let mut best_score = Float::NEG_INFINITY;

    for phase in 0..n_phases {
        let mut sum = 0.0_f32;
        let mut count = 0usize;
        let mut idx = phase;
        while idx < beats.len() {
            sum += accent_at(onset_env, beats[idx]);
            count += 1;
            idx += bpb;
        }
        // Mean accent: phases can differ in count by one, so normalising keeps
        // the comparison fair.
        let score = if count > 0 {
            sum / count as Float
        } else {
            Float::NEG_INFINITY
        };
        if score > best_score {
            best_score = score;
            best_phase = phase;
        }
    }

    let mut downbeats = Vec::new();
    let mut idx = best_phase;
    while idx < beats.len() {
        downbeats.push(beats[idx]);
        idx += bpb;
    }
    downbeats
}

/// Mean accent of `env` over the beats of each phase `0..beats_per_bar`.
fn phase_means(beats: &[usize], env: ArrayView1<Float>, beats_per_bar: usize) -> Vec<Float> {
    (0..beats_per_bar)
        .map(|phase| {
            let accents: Vec<Float> = beats
                .iter()
                .skip(phase)
                .step_by(beats_per_bar)
                .map(|&frame| accent_at(env, frame))
                .collect();
            if accents.is_empty() {
                Float::NEG_INFINITY
            } else {
                accents.iter().sum::<Float>() / accents.len() as Float
            }
        })
        .collect()
}

/// Detect downbeats from the low (kick) and low-mid (snare body) onset
/// envelopes.
///
/// The loudest broadband accent of a bar is often the snare on beats two and
/// four, so [`detect_downbeats`] tends to pick a back beat. Here the kick
/// decides, in two stages:
/// 1. among the phase pairs `{p, p + bpb/2}` (an even meter), the pair whose
///    beats carry the largest mean `low - mid` accent: kicks, not snares;
/// 2. of that pair, the phase with the larger mean `low` accent.
///
/// An odd meter takes the phase with the largest mean `low - mid` directly.
/// `low` and `mid` are onset envelopes of the mel bins below 200 Hz and from
/// 200 to 800 Hz, in the frame space of `beats`; accents are their peaks within
/// [`ACCENT_WINDOW`] frames of each beat. Returns a subset of `beats`.
pub fn detect_downbeats_low_mid(
    beats: &[usize],
    low: ArrayView1<Float>,
    mid: ArrayView1<Float>,
    beats_per_bar: usize,
) -> Vec<usize> {
    if beats.is_empty() {
        return vec![];
    }
    let bpb = beats_per_bar.max(1);
    if bpb == 1 {
        return beats.to_vec();
    }
    let bpb = bpb.min(beats.len());
    let low_means = phase_means(beats, low, bpb);
    let mid_means = phase_means(beats, mid, bpb);
    let kick: Vec<Float> = low_means.iter().zip(&mid_means).map(|(l, m)| l - m).collect();
    let argmax = |values: &[Float]| {
        values
            .iter()
            .enumerate()
            .fold((0usize, Float::NEG_INFINITY), |best, (i, &v)| if v > best.1 { (i, v) } else { best })
            .0
    };
    let phase = if bpb.is_multiple_of(2) {
        let half = bpb / 2;
        let pairs: Vec<Float> = (0..half).map(|p| kick[p] + kick[p + half]).collect();
        let p = argmax(&pairs);
        if low_means[p + half] > low_means[p] { p + half } else { p }
    } else {
        argmax(&kick)
    };
    beats.iter().skip(phase).step_by(bpb).copied().collect()
}

/// Bars in one half of the novelty kernel and in one phrase period: an 8-bar
/// kernel and a 4-bar period, as in Zehren, Alunno & Bientinesi (2020).
const PHRASE_BARS: usize = 4;

/// Upper band-centre frequency of the low (drum) block. Chosen by this project
/// as a stand-in for Automix's neural kick feature; not from the literature.
const PHRASE_LOW_MAX_HZ: Float = 200.0;

/// Lower band-centre frequency of the high (drum) block. Chosen by this project
/// as a stand-in for Automix's neural hi-hat feature; not from the literature.
const PHRASE_HIGH_MIN_HZ: Float = 5000.0;

/// Smallest agreement with one constant grid, 0 to 1, at which [`beat_numbers`]
/// counts on that grid: the mean cosine of the beats' phases to the phase of the
/// whole track. Chosen by this project, not from the literature.
const STEADY_GRID_MIN_AGREEMENT: f64 = 0.5;

/// Number every beat on one constant grid of `frames_per_beat`, from 0.
///
/// The tracker can lose or add a beat in a breakdown; counted in order, every
/// bar after it would start on the wrong beat. On the grid the lost beat leaves a
/// gap in the numbers instead. Every quarter of the track has to hold the grid:
/// with a live tempo, or one that changes part of the way through, the beats are
/// numbered in order, and so are beats on another tempo level than the grid. The
/// beats of a track at a constant integer tempo already lie on one grid. Beats that
/// do not ascend are numbered in order too.
pub fn beat_numbers(beats: &[usize], frames_per_beat: f64) -> Vec<usize> {
    let in_order = || (0..beats.len()).collect();
    let [first, .., last] = beats else {
        return in_order();
    };
    if !beats.is_sorted() {
        return in_order();
    }
    let mean_interval = (last - first) as f64 / (beats.len() - 1) as f64 / frames_per_beat;
    if !(0.5..1.5).contains(&mean_interval) {
        return in_order();
    }
    let turn = 2.0 * std::f64::consts::PI;
    let quarters: Vec<(f64, f64, f64)> = beats
        .chunks(beats.len().div_ceil(4))
        .map(|quarter| {
            quarter.iter().fold((0.0, 0.0, quarter.len() as f64), |(re, im, n), &b| {
                let (sin, cos) = (turn * b as f64 / frames_per_beat).sin_cos();
                (re + cos, im + sin, n)
            })
        })
        .collect();
    let (re, im) = quarters.iter().fold((0.0, 0.0), |(re, im), q| (re + q.0, im + q.1));
    let length = re.hypot(im);
    let holds = |q: &(f64, f64, f64)| {
        (q.0 * re + q.1 * im) / (length * q.2) >= STEADY_GRID_MIN_AGREEMENT
    };
    if !quarters.iter().all(holds) {
        return in_order();
    }
    let phase = im.atan2(re) / turn;
    let number = |b: usize| (b as f64 / frames_per_beat - phase).round() as usize;
    beats.iter().map(|&b| number(b) - number(*first)).collect()
}

/// Where the bars and the 4-bar blocks of a track start, as beat frames.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BarStarts {
    /// Beats that start a bar.
    pub downbeats: Vec<usize>,
    /// The downbeats that start a 4-bar block; `None` when the kick chose the
    /// bars, which says nothing about blocks.
    pub four_bar_starts: Option<Vec<usize>>,
}

impl BarStarts {
    /// Count the bars and blocks on over the beats after the last start. `beats`
    /// have to lie on one grid, without a gap.
    pub(crate) fn carry_over(&mut self, beats: &[usize], beats_per_bar: usize) {
        let carry = |starts: &mut Vec<usize>, step: usize| {
            let last = starts.last().and_then(|start| beats.binary_search(start).ok());
            if let Some(last) = last {
                starts.extend(beats[last..].iter().step_by(step).skip(1));
            }
        };
        carry(&mut self.downbeats, beats_per_bar);
        if let Some(blocks) = &mut self.four_bar_starts {
            carry(blocks, PHRASE_BARS * beats_per_bar);
        }
    }
}

/// Detect downbeats where the music's sections change.
///
/// In club music a new section starts on the downbeat of a 4-bar period
/// (Zehren, Alunno & Bientinesi 2020), so the bar phase is taken from where
/// the beat-synchronous features change most. Four feature blocks each vote:
/// the full `log_mel`, `chroma`, the `log_mel` bands centred below 200 Hz and
/// those centred above 5 kHz. For each block:
/// 1. the mean of every frame column between consecutive beats, z-scored per
///    row over the track;
/// 2. the cosine self-similarity of these beat segments and its Foote
///    checkerboard novelty with a half-width of 4 bars (an 8-bar kernel,
///    Zehren et al. 2020) and a Gaussian taper of σ = half-width / 2 (as in
///    Foote 2000 and `structure.rs`; the literature source of σ is not
///    verified);
/// 3. for each offset `o` in one 4-bar period of `4 * beats_per_bar` beats,
///    the RMS of the novelty at the beats numbered `o, o + period, ...`; the
///    block votes for the largest.
///
/// The offset with most votes wins, ties going to the larger summed score
/// (Automix, the code of Zehren et al., `Periodicity.getPhase`
/// "quantitative"), then to the lower offset; the bar phase is that offset
/// modulo `beats_per_bar`, and the 4-bar blocks start at the offset itself.
///
/// `log_mel` is `ln(1 + mel power)` `(n_mels, n_frames)` of the analysis pass
/// with Slaney mel bands from 0 Hz to `sr / 2`; `chroma` is `(12, n_frames)`;
/// both share the frame space of `beats`. `numbers` counts the beats: their
/// order, or their place on one grid ([`beat_numbers`]), which never decreases.
/// Returns `None` when no block has two phrase periods of beats (or no rows);
/// otherwise the starts of the bars and of the blocks.
pub fn detect_downbeats_phrase(
    beats: &[usize],
    numbers: &[usize],
    log_mel: ArrayView2<Float>,
    chroma: ArrayView2<Float>,
    sr: u32,
    beats_per_bar: usize,
) -> Option<BarStarts> {
    phrase_starts(beats, numbers, log_mel, chroma, sr, beats_per_bar, None)
}

/// The beats numbered 1.
pub(crate) fn first_beats(beats: &[usize], numbers: &[u8]) -> Vec<usize> {
    beats.iter().zip(numbers).filter(|(_, &n)| n == 1).map(|(&b, _)| b).collect()
}

/// The bars of `beats` that already carry their place in a bar of four, and the 4-bar blocks
/// [`detect_downbeats_phrase`] finds on those bars; no blocks where the count of four breaks.
/// `numbers` can run on past `beats`, over beats that are not heard.
pub(crate) fn four_bar_blocks(
    beats: &[usize],
    numbers: &[u8],
    log_mel: ArrayView2<Float>,
    chroma: ArrayView2<Float>,
    sr: u32,
) -> BarStarts {
    let steady = numbers.windows(2).all(|pair| pair[1] == pair[0] % 4 + 1);
    let phase = numbers.iter().position(|&n| n == 1).filter(|_| steady);
    let order: Vec<usize> = (0..beats.len()).collect();
    let starts = phase
        .and_then(|_| phrase_starts(beats, &order, log_mel, chroma, sr, DEFAULT_BEATS_PER_BAR, phase));
    BarStarts {
        downbeats: first_beats(beats, numbers),
        four_bar_starts: starts.and_then(|starts| starts.four_bar_starts),
    }
}

/// [`detect_downbeats_phrase`] over the offsets whose bars start at the beats numbered
/// `bar_phase` modulo a bar; over every offset without one.
fn phrase_starts(
    beats: &[usize],
    numbers: &[usize],
    log_mel: ArrayView2<Float>,
    chroma: ArrayView2<Float>,
    sr: u32,
    beats_per_bar: usize,
    bar_phase: Option<usize>,
) -> Option<BarStarts> {
    let bpb = beats_per_bar.max(1);
    let period = PHRASE_BARS * bpb;
    let n_mels = log_mel.nrows();
    let centres = mel_frequencies(n_mels + 2, 0.0, sr as Float / 2.0, false);
    let centres = centres.slice(s![1..n_mels + 1]);
    let n_low = centres.iter().filter(|&&hz| hz < PHRASE_LOW_MAX_HZ).count();
    let high_start = centres
        .iter()
        .position(|&hz| hz > PHRASE_HIGH_MIN_HZ)
        .unwrap_or(n_mels);
    let blocks = [
        log_mel,
        chroma,
        log_mel.slice_move(s![..n_low, ..]),
        log_mel.slice_move(s![high_start.., ..]),
    ];
    // A block with no novelty at all (e.g. nothing above 5 kHz) does not vote:
    // its argmax would be offset 0 by default, not a change in the music.
    let scores: Vec<Vec<f64>> = blocks
        .iter()
        .filter_map(|block| phrase_offset_scores(*block, beats, numbers, period))
        .map(|mut score| {
            if let Some(phase) = bar_phase {
                let other_bars = score.iter_mut().enumerate().filter(|(o, _)| o % bpb != phase % bpb);
                other_bars.for_each(|(_, v)| *v = 0.0);
            }
            score
        })
        .filter(|score| score.iter().any(|&v| v > 0.0))
        .collect();
    if scores.is_empty() {
        return None;
    }
    let mut votes = vec![0usize; period];
    let mut total = vec![0.0_f64; period];
    for score in &scores {
        let pick = score
            .iter()
            .enumerate()
            .fold(0, |best, (o, &v)| if v > score[best] { o } else { best });
        votes[pick] += 1;
        total.iter_mut().zip(score).for_each(|(t, &v)| *t += v);
    }
    let most = *votes.iter().max()?;
    let winner = (0..period)
        .filter(|&o| votes[o] == most)
        .fold(None, |best: Option<usize>, o| match best {
            Some(b) if total[b] >= total[o] => Some(b),
            _ => Some(o),
        })?;
    let mut downbeats: Vec<(usize, usize)> = numbers
        .iter()
        .zip(beats)
        .filter(|(&n, _)| n % bpb == winner % bpb)
        .map(|(&n, &b)| (n, b))
        .collect();
    // An extra beat shares its number with a neighbour: one bar start each.
    downbeats.dedup_by_key(|&mut (n, _)| n);
    let blocks = downbeats.iter().filter(|&&(n, _)| n % period == winner);
    Some(BarStarts {
        four_bar_starts: Some(blocks.map(|&(_, b)| b).collect()),
        downbeats: downbeats.into_iter().map(|(_, b)| b).collect(),
    })
}

/// One block's score per offset in `0..period` (see [`detect_downbeats_phrase`]),
/// or `None` when the block has no rows or fewer than `2 * period` beat segments.
fn phrase_offset_scores(
    block: ArrayView2<Float>,
    beats: &[usize],
    numbers: &[usize],
    period: usize,
) -> Option<Vec<f64>> {
    let (dims, n_frames) = block.dim();
    if dims == 0 {
        return None;
    }
    // Beat-synchronous means; a beat past the last frame closes no segment.
    let mut segs: Vec<Vec<f64>> = beats
        .windows(2)
        .filter_map(|w| {
            let (a, b) = (w[0], w[1].min(n_frames));
            (b > a).then(|| {
                block
                    .slice(s![.., a..b])
                    .rows()
                    .into_iter()
                    .map(|row| row.iter().map(|&v| v as f64).sum::<f64>() / (b - a) as f64)
                    .collect()
            })
        })
        .collect();
    let n = segs.len();
    if n < 2 * period {
        return None;
    }
    // z-score each row over the segments, then unit-normalise each segment.
    for r in 0..dims {
        let mean = segs.iter().map(|seg| seg[r]).sum::<f64>() / n as f64;
        let var = segs.iter().map(|seg| (seg[r] - mean).powi(2)).sum::<f64>() / n as f64;
        let std = var.sqrt() + 1e-9;
        segs.iter_mut().for_each(|seg| seg[r] = (seg[r] - mean) / std);
    }
    for seg in &mut segs {
        let norm = seg.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-9;
        seg.iter_mut().for_each(|v| *v /= norm);
    }
    // Only |p - q| < 2 * half of the self-similarity is read: keep that band.
    let half = period;
    let width = 2 * half;
    let mut band = vec![0.0_f64; n * width];
    for p in 0..n {
        for d in 0..width.min(n - p) {
            band[p * width + d] = segs[p].iter().zip(&segs[p + d]).map(|(x, y)| x * y).sum();
        }
    }
    let sim = |p: isize, q: isize| -> f64 {
        if p < 0 || q < 0 || p >= n as isize || q >= n as isize {
            return 0.0;
        }
        let (lo, hi) = (p.min(q) as usize, p.max(q) as usize);
        band[lo * width + (hi - lo)]
    };
    // Foote checkerboard kernel, Gaussian taper σ = half / 2.
    let taper: Vec<f64> = (0..width)
        .map(|k| {
            let x = k as f64 - half as f64 + 0.5;
            let g = (-0.5 * (x / (half as f64 / 2.0)).powi(2)).exp();
            if x < 0.0 { -g } else { g }
        })
        .collect();
    let novelty: Vec<f64> = (0..n as isize)
        .map(|i| {
            let start = i - half as isize;
            taper
                .iter()
                .enumerate()
                .map(|(a, &ta)| {
                    let row: f64 = taper
                        .iter()
                        .enumerate()
                        .map(|(b, &tb)| tb * sim(start + a as isize, start + b as isize))
                        .sum();
                    ta * row
                })
                .sum()
        })
        .collect();
    Some(
        (0..period)
            .map(|o| {
                let picks: Vec<f64> = novelty
                    .iter()
                    .zip(numbers)
                    .filter(|(_, &n)| n % period == o)
                    .map(|(&v, _)| v)
                    .collect();
                (picks.iter().map(|v| v * v).sum::<f64>() / picks.len().max(1) as f64).sqrt()
            })
            .collect(),
    )
}

/// Beat-grid analysis like [`analyze_grid`], with downbeats chosen by
/// [`detect_downbeats_low_mid`] from the low and low-mid onset envelopes. The
/// analysis pipeline instead chooses them with [`detect_downbeats_phrase`].
pub fn analyze_grid_low_mid(
    beats: &[usize],
    low: ArrayView1<Float>,
    mid: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    beats_per_bar: usize,
) -> BeatGrid {
    let bpb = beats_per_bar.max(1);
    BeatGrid {
        grid_offset_sec: grid_offset(beats, sr, hop_length),
        downbeats: detect_downbeats_low_mid(beats, low, mid, bpb),
        grid_stability: grid_stability(beats),
        beats_per_bar: bpb,
    }
}

/// Full beat-grid analysis: offset, downbeats, and stability in one call.
///
/// `beats` are frame indices (as returned by beat tracking), `onset_env` is the
/// onset-strength envelope in the same frame space, and `beats_per_bar` is the
/// meter numerator (pass 4 for 4/4). This is a standalone entry point with
/// broadband downbeats; the analysis pipeline uses [`detect_downbeats_phrase`].
pub fn analyze_grid(
    beats: &[usize],
    onset_env: ArrayView1<Float>,
    sr: u32,
    hop_length: usize,
    beats_per_bar: usize,
) -> BeatGrid {
    let bpb = beats_per_bar.max(1);
    BeatGrid {
        grid_offset_sec: grid_offset(beats, sr, hop_length),
        downbeats: detect_downbeats(beats, onset_env, bpb),
        grid_stability: grid_stability(beats),
        beats_per_bar: bpb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    const SR: u32 = 22050;
    const HOP: usize = 512;

    /// Frames per beat for a given BPM in the pipeline's frame space.
    fn frames_per_beat(bpm: Float) -> usize {
        (60.0 * SR as Float / HOP as Float / bpm).round() as usize
    }

    /// Build a synthetic kick-accented 4/4 onset envelope plus its beat list.
    ///
    /// `offset_frames` frames of silence are prepended (the known grid offset).
    /// The kick (strong accent) lands on every 4th beat starting at the offset;
    /// the other three beats get a weaker hat/click accent.
    fn synth_4_4(bpm: Float, n_bars: usize, offset_frames: usize) -> (Vec<usize>, Array1<Float>) {
        let fpb = frames_per_beat(bpm);
        let n_beats = n_bars * 4;
        let total = offset_frames + n_beats * fpb + fpb;
        let mut env = Array1::<Float>::zeros(total);
        let mut beats = Vec::with_capacity(n_beats);
        for b in 0..n_beats {
            let frame = offset_frames + b * fpb;
            beats.push(frame);
            // Kick on beat 1 of each bar (phase 0), weaker accent elsewhere.
            env[frame] = if b % 4 == 0 { 1.0 } else { 0.3 };
        }
        (beats, env)
    }

    #[test]
    fn grid_offset_matches_prepended_silence() {
        let offset_frames = 100usize;
        let (beats, env) = synth_4_4(120.0, 4, offset_frames);
        let grid = analyze_grid(&beats, env.view(), SR, HOP, 4);
        let expected = offset_frames as Float * HOP as Float / SR as Float;
        assert!(
            (grid.grid_offset_sec - expected).abs() < 1e-4,
            "grid_offset {} should match prepended silence {}",
            grid.grid_offset_sec,
            expected
        );
        assert!(grid.grid_offset_sec >= 0.0);
    }

    #[test]
    fn downbeats_land_on_kicks() {
        let offset_frames = 100usize;
        let (beats, env) = synth_4_4(120.0, 4, offset_frames);
        let fpb = frames_per_beat(120.0);
        let grid = analyze_grid(&beats, env.view(), SR, HOP, 4);

        // Every downbeat should be a kick frame (phase 0).
        let expected: Vec<usize> = (0..4).map(|bar| offset_frames + bar * 4 * fpb).collect();
        assert_eq!(
            grid.downbeats, expected,
            "downbeats should be the kick beats"
        );

        // Downbeats are a subset of beats and about one per bar.
        assert!(grid.downbeats.iter().all(|d| beats.contains(d)));
        assert_eq!(grid.downbeats.len(), beats.len() / 4);
    }

    #[test]
    fn downbeats_recover_shifted_phase() {
        // Put the kick on phase 2 instead of phase 0 and confirm detection.
        let fpb = frames_per_beat(120.0);
        let offset_frames = 50usize;
        let n_beats = 16usize;
        let total = offset_frames + n_beats * fpb + fpb;
        let mut env = Array1::<Float>::zeros(total);
        let mut beats = Vec::new();
        for b in 0..n_beats {
            let frame = offset_frames + b * fpb;
            beats.push(frame);
            env[frame] = if b % 4 == 2 { 1.0 } else { 0.3 };
        }
        let grid = analyze_grid(&beats, env.view(), SR, HOP, 4);
        let expected: Vec<usize> = (0..4).map(|k| offset_frames + (2 + k * 4) * fpb).collect();
        assert_eq!(grid.downbeats, expected, "should recover phase-2 downbeats");
    }

    #[test]
    fn perfectly_regular_grid_is_stable() {
        let fpb = frames_per_beat(128.0);
        let beats: Vec<usize> = (0..32).map(|i| 10 + i * fpb).collect();
        let s = grid_stability(&beats);
        assert!(s > 0.99, "regular grid stability {} should be ~1.0", s);
    }

    #[test]
    fn jitter_lowers_stability_monotonically() {
        let fpb = frames_per_beat(128.0) as i64;
        // Deterministic pseudo-random jitter in [-1, 1], scaled per level.
        let base: Vec<i64> = (0..40).collect();
        let jitter_unit = |i: usize| -> f32 {
            // Simple deterministic hash → [-1, 1].
            let x = ((i as u64).wrapping_mul(2654435761) >> 8) & 0xffff;
            (x as f32 / 32768.0) - 1.0
        };
        let make = |amp: f32| -> Vec<usize> {
            let mut pos = 10i64;
            let mut out = Vec::new();
            for (k, _) in base.iter().enumerate() {
                let j = (jitter_unit(k) * amp).round() as i64;
                let interval = (fpb + j).max(1);
                out.push(pos as usize);
                pos += interval;
            }
            out
        };
        let s0 = grid_stability(&make(0.0));
        let s_small = grid_stability(&make(fpb as f32 * 0.1));
        let s_large = grid_stability(&make(fpb as f32 * 0.4));
        assert!(s0 >= s_small - 1e-6, "s0 {} >= s_small {}", s0, s_small);
        assert!(
            s_small >= s_large - 1e-6,
            "s_small {} >= s_large {}",
            s_small,
            s_large
        );
        assert!(
            s0 > s_large,
            "more jitter must reduce stability: {} vs {}",
            s0,
            s_large
        );
    }

    #[test]
    fn empty_beats() {
        let env = Array1::<Float>::zeros(100);
        let grid = analyze_grid(&[], env.view(), SR, HOP, 4);
        assert_eq!(grid.grid_offset_sec, 0.0);
        assert!(grid.downbeats.is_empty());
        assert_eq!(grid.grid_stability, 0.0);
    }

    #[test]
    fn single_beat() {
        let mut env = Array1::<Float>::zeros(200);
        env[64] = 1.0;
        let grid = analyze_grid(&[64], env.view(), SR, HOP, 4);
        assert!((grid.grid_offset_sec - 64.0 * HOP as Float / SR as Float).abs() < 1e-4);
        assert_eq!(grid.downbeats, vec![64]);
        assert_eq!(grid.grid_stability, 0.0, "single beat cannot form a grid");
    }

    #[test]
    fn two_beats_no_crash() {
        let fpb = frames_per_beat(120.0);
        let env = Array1::<Float>::zeros(3 * fpb);
        let grid = analyze_grid(&[10, 10 + fpb], env.view(), SR, HOP, 4);
        // Fewer than 3 beats → stability undefined, reported as 0.0.
        assert_eq!(grid.grid_stability, 0.0);
        assert!(!grid.downbeats.is_empty());
    }

    #[test]
    fn silence_flat_envelope() {
        // Beats present but a flat (silent) envelope: no accent to distinguish
        // phases; must still return a valid grid and pick phase 0 by tie-break.
        let fpb = frames_per_beat(120.0);
        let beats: Vec<usize> = (0..16).map(|i| i * fpb).collect();
        let env = Array1::<Float>::zeros(17 * fpb);
        let grid = analyze_grid(&beats, env.view(), SR, HOP, 4);
        assert_eq!(grid.downbeats.first(), Some(&0));
        assert_eq!(grid.downbeats.len(), 4);
        // Perfectly regular spacing → high stability even without accents.
        assert!(grid.grid_stability > 0.99);
    }

    #[test]
    fn meter_three_four() {
        // Waltz: kick every 3rd beat.
        let fpb = frames_per_beat(120.0);
        let n_beats = 12usize;
        let mut env = Array1::<Float>::zeros((n_beats + 1) * fpb);
        let mut beats = Vec::new();
        for b in 0..n_beats {
            let frame = b * fpb;
            beats.push(frame);
            env[frame] = if b % 3 == 0 { 1.0 } else { 0.3 };
        }
        let grid = analyze_grid(&beats, env.view(), SR, HOP, 3);
        assert_eq!(grid.beats_per_bar, 3);
        assert_eq!(grid.downbeats.len(), 4);
        assert_eq!(grid.downbeats[0], 0);
    }

    #[test]
    fn bars_and_blocks_are_counted_on_over_the_carried_beats() {
        let beats: Vec<usize> = (0..40).map(|i| 5 + 20 * i).collect();
        let every = |first: usize, step: usize, end: usize| -> Vec<usize> {
            (first..end).step_by(step).map(|i| beats[i]).collect()
        };
        for bpb in [3, 4] {
            // Chosen on the first 20 beats: bars from beat 1, blocks from beat 1.
            let mut starts = BarStarts {
                downbeats: every(1, bpb, 20),
                four_bar_starts: Some(every(1, 4 * bpb, 20)),
            };
            starts.carry_over(&beats, bpb);
            assert_eq!(starts.downbeats, every(1, bpb, 40));
            assert_eq!(starts.four_bar_starts, Some(every(1, 4 * bpb, 40)));
        }
    }

    #[test]
    fn phrase_downbeats_follow_section_changes() {
        // Every feature changes every 16 beats starting at beat 2, so the bar
        // starts on beat 2 (phase 2), whatever the beat accents say.
        let (fpb, n_beats, start) = (20usize, 80usize, 2usize);
        let n_frames = n_beats * fpb;
        let beats: Vec<usize> = (0..n_beats).map(|i| i * fpb).collect();
        let order: Vec<usize> = (0..n_beats).collect();
        let value = |row: usize, frame: usize| {
            let section = (frame / fpb + 16 - start) / 16;
            ((row as u64 * 31 + section as u64 * 17).wrapping_mul(2654435761) >> 7) as Float % 100.0
        };
        let log_mel = ndarray::Array2::from_shape_fn((128, n_frames), |(r, f)| value(r, f));
        let chroma = ndarray::Array2::from_shape_fn((12, n_frames), |(r, f)| value(r + 128, f));
        let BarStarts { downbeats, four_bar_starts } =
            detect_downbeats_phrase(&beats, &order, log_mel.view(), chroma.view(), SR, 4).unwrap();
        assert_eq!(downbeats, beats.iter().skip(start).step_by(4).copied().collect::<Vec<_>>());
        // The features change every four bars, on the first beat of a block.
        assert_eq!(four_bar_starts, Some([2, 18, 34, 50, 66].map(|beat| beat * fpb).to_vec()));

        // Fewer than two 4-bar periods of beats: no phrase phase.
        let (few, log_mel, chroma) = (&beats[..20], log_mel.view(), chroma.view());
        assert!(detect_downbeats_phrase(few, &order[..20], log_mel, chroma, SR, 4).is_none());

        // The tracker lost beat 41: counted on the grid, every later bar still
        // starts on the same beats.
        let lost: Vec<usize> = beats.iter().copied().filter(|&b| b != 41 * fpb).collect();
        let numbers = beat_numbers(&lost, fpb as f64);
        let found = detect_downbeats_phrase(&lost, &numbers, log_mel, chroma, SR, 4).unwrap();
        assert_eq!(found.downbeats, downbeats);
        assert_eq!(found.four_bar_starts, four_bar_starts);
        // Losing the start of a bar leaves that bar without one.
        let lost: Vec<usize> = beats.iter().copied().filter(|&b| b != 42 * fpb).collect();
        let numbers = beat_numbers(&lost, fpb as f64);
        let found = detect_downbeats_phrase(&lost, &numbers, log_mel, chroma, SR, 4).unwrap();
        let rest: Vec<usize> = downbeats.iter().copied().filter(|&b| b != 42 * fpb).collect();
        assert_eq!(found.downbeats, rest);
    }

    #[test]
    fn beats_are_numbered_on_one_grid_only_when_they_hold_it() {
        let grid = |lost: usize| (0..100).filter(move |&i| i != lost).map(|i| 7 + i * 20).collect::<Vec<_>>();
        let want: Vec<usize> = (0..100).filter(|&i| i != 50).collect();
        assert_eq!(beat_numbers(&grid(50), 20.0), want);
        let in_order = |n: usize| (0..n).collect::<Vec<_>>();
        // A tempo that drifts from 20 to 30 frames a beat holds no single grid.
        let drifting: Vec<usize> = (0..100).map(|i| i * 20 + i * i / 20).collect();
        assert_eq!(beat_numbers(&drifting, 25.0), in_order(100));
        // 1000 beats at 128 BPM, then 280 at 130: no beat is lost or added.
        let frames = |bpm: f64| 60.0 * SR as f64 / HOP as f64 / bpm;
        let changing: Vec<usize> = (0..1280_usize)
            .map(|i| i.min(1000) as f64 * frames(128.0) + i.saturating_sub(1000) as f64 * frames(130.0))
            .map(|frame| frame.round() as usize)
            .collect();
        assert_eq!(beat_numbers(&changing, frames(128.0)), in_order(1280));
        // A breakdown puts the beats half a period off for more than a quarter of
        // the track and loses one of them.
        let breakdown: Vec<usize> = (0..400)
            .filter(|&i| i != 150)
            .map(|i| if (100..220).contains(&i) { i * 20 + 9 } else { i * 20 })
            .collect();
        assert_eq!(beat_numbers(&breakdown, 20.0), in_order(399));
        // Half the tempo level, and input that is no grid at all.
        assert_eq!(beat_numbers(&grid(100), 10.0), in_order(100));
        for frames_per_beat in [0.0, -20.0, f64::NAN, f64::INFINITY, 1e-310] {
            assert_eq!(beat_numbers(&[3, 9, 15], frames_per_beat), [0, 1, 2]);
        }
        assert!(beat_numbers(&[], 20.0).is_empty());
        assert_eq!(beat_numbers(&[3], 20.0), [0]);
        // two beats swapped
        assert_eq!(beat_numbers(&[0, 20, 60, 40, 80, 100], 20.0), in_order(6));
    }
}
