//! The large sections of a club track: `intro`, `drop`, `breakdown`, `outro`.
//!
//! Everything here is derived from the mel spectrogram and the frame powers that the
//! fused analysis pass already computed and from the bar starts of the beat grid. No
//! second decode or FFT pass is required.
//!
//! This module is **opt-in**: it runs when the caller requests
//! `features=["structure"]` or uses the full mode. The compact and playlist
//! modes never compute it, so it adds zero cost to the default pipelines.
//!
//! ## Cuts (correlation block matching)
//!
//! The CBM segmentation of A. Marmoret, J. E. Cohen and F. Bimbot, "Barwise
//! Music Structure Analysis with the Correlation Block-Matching Segmentation
//! Algorithm" (TISMIR, 2023; their code `as_seg` 0.1.12, BSD-3). The constants are
//! the authors', except the half bar, `CUT_LEVEL_LUFS` and `MIN_BARS`, which are ours:
//!
//! 1. **Bars** — the downbeats of the beat grid that lie on heard beats, without
//!    those `downbeats` carries on over an ending. The audio before the first and
//!    after the last of them counts as a bar when it lasts at least half a median
//!    bar.
//! 2. **Descriptor** — `ln(1 + P)` of the mel power at `BAR_SAMPLES` = 96
//!    equally spaced moments of the bar, L2-normalised as one vector. One gain first
//!    brings the mono mix to `CUT_LEVEL_LUFS` = -18 LUFS ([`level_for_cuts`]).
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
//! 6. **Cut strength** — the segmentation cuts a uniform stretch as well as a
//!    real change, so each cut carries the checkerboard novelty (Foote 2000)
//!    of the similarities of step 3 over the `NOVELTY_HALF_BARS` = 4 bars on either
//!    side (the 8-bar kernel of Zehren, Alunno & Bientinesi 2020), divided by the
//!    track's largest. It moves no cut.
//!
//! The input differs from the paper, which takes an 80-band log mel at hop 32:
//! here it is the 128-band mel of the pass at its own hop.
//!
//! ## Names
//!
//! A project rule: no published one gives these names without training. It reads the bars
//! that `downbeats` reports, those of an ending included, and the power of every frame
//! from 20 Hz to 180 Hz (*low*), from 180 Hz to 3000 Hz (*mid*) and of the percussive
//! sound, the series behind `bar_levels`.
//!
//! 1. **Parts** — the track between the cuts with a strength of at least
//!    `STRONG_BOUNDARY` = 0.3.
//! 2. **Reference** — of the parts of at least `REFERENCE_BARS` = 8 bars, the one with the
//!    largest mean low power.
//! 3. **Force** — a part is *full* when its low and its percussive power are both at least
//!    `FULL_SHARE` = 1/2 of the reference, *empty* when neither is, else *mixed*.
//! 4. **Runs** — neighbours of the same force are joined, and a run shorter than
//!    `SECTION_BARS` = 4 bars between two of the same force takes theirs.
//! 5. **Names** — a full run is a `drop`, an empty one between two full ones or after
//!    another sound at the start a `breakdown`. What comes before the first of them is the
//!    `intro`, and so is a full run that opens the track when another follows. What comes
//!    after the last full run is the `outro`. A mixed run elsewhere and a section shorter
//!    than 4 bars have no name.
//! 6. **Edges** — an intro or outro with a full beat differs from the drop in what sounds
//!    between the hits: the *steadiness* of a bar, the geometric over the arithmetic mean of
//!    its mid power. The strong cut that best divides a last `drop` into steadier bars and
//!    barer ones starts the `outro`, and the reverse one inside the first section ends the
//!    `intro`, when Vargha and Delaney's A is at least `LARGE_EFFECT` = 0.71.
//!
//! `segments` is a list of [`SegmentEvent`]s, contiguous and covering the whole track
//! (first starts at 0, last ends at the duration); two neighbours never share a name. The
//! track is one section without a name when it is constant or silent, has fewer than
//! `MIN_BARS` bars, or has no reference. `intro_end_sec` and `outro_start_sec` are edges
//! of the same list.

use std::ops::Range;

use ndarray::{s, Array2, ArrayView2};
use rayon::prelude::*;

use crate::feature::bar_levels::{bar_frames, POWER_FLOOR, POWER_SCALE};
use crate::feature::mfcc::N_MFCC;
use crate::types::Float;

// ---- Windowing ----
/// Descriptor window length (seconds).
const WIN_SEC: Float = 1.0;
/// Descriptor hop (seconds).
const HOP_SEC: Float = 0.5;

// ---- Segmentation: correlation block matching on bars ----
/// Fewest bars the block matching runs on and the names are given on: a project choice.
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

/// Loudness of the mono mix at which the cuts read every track, in LUFS. `ln(1 + P)` is not
/// scale-free: at its own level a quieter copy of a track would be cut elsewhere. The number
/// is ReplayGain's reference, its use on the mono mix a project choice.
const CUT_LEVEL_LUFS: f64 = -18.0;

// ---- Names ----
/// Smallest strength of a cut between parts: the peak threshold of Automix (the code of
/// Zehren et al.), a share of the track's largest novelty.
const STRONG_BOUNDARY: Float = 0.3;
/// Shortest reference part (bars): the phrase of Vande Veire & De Bie 2018.
const REFERENCE_BARS: usize = 8;
/// Shortest named section (bars): the four-bar period of Zehren et al. 2020.
const SECTION_BARS: usize = 4;
/// Share of the reference power at which a part is in full force: a project choice.
const FULL_SHARE: f64 = 0.5;
/// Vargha and Delaney's A of a large effect (Vargha & Delaney 2000).
const LARGE_EFFECT: f64 = 0.71;
/// Smallest mean square of a frame in the steadiness, which takes its logarithm: a project
/// choice.
const STEADINESS_FLOOR: f64 = 1e-12;

/// What a large section of a club track is called.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectionName {
    /// The start, until the full beat or all instruments enter or the first breakdown begins.
    Intro,
    /// Low end and percussive sound both in full force.
    Drop,
    /// Low end and percussive sound both clearly fallen.
    Breakdown,
    /// The end, after the last full beat or from where only the bare beat is left.
    Outro,
}

impl SectionName {
    /// The name in the Python API and in stored results.
    pub fn as_str(self) -> &'static str {
        match self {
            SectionName::Intro => "intro",
            SectionName::Drop => "drop",
            SectionName::Breakdown => "breakdown",
            SectionName::Outro => "outro",
        }
    }
}

/// A large section with its time span, in seconds.
///
/// Segments are contiguous, ordered, and cover the whole track: the first
/// starts at 0.0 and the last ends at the track duration.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentEvent {
    pub start_sec: Float,
    pub end_sec: Float,
    /// `None` means undecided: only one of the low end and the percussive sound has
    /// fallen, the section is shorter than 4 bars, or the track gives nothing to compare with.
    pub name: Option<SectionName>,
}

/// Result of structural analysis.
pub struct StructureResult {
    /// Contiguous sections covering the track. See [`SegmentEvent`].
    pub segments: Vec<SegmentEvent>,
    /// The end of the `intro` (seconds); 0 without one.
    pub intro_end_sec: Float,
    /// The start of the `outro` (seconds); the duration without one.
    pub outro_start_sec: Float,
}

/// Compute structural features from per-frame pipeline arrays.
///
/// `s_db` is the mel dB spectrogram `(n_mels, n_frames)`; `dct_matrix` is
/// `(N_MFCC, n_mels)`.
/// `log_mel` is `ln(1 + P)` of the mel power at [`CUT_LEVEL_LUFS`], shaped like `s_db`. `downbeats` are the bar
/// starts in frame units, ascending, and `heard_downbeats` the leading ones on heard beats,
/// which choose the cuts. `band_power` holds Σ|X|² of the low, mid and high band and
/// `percussive_power` that of the percussive part, per frame.
/// `fps` is frames/second (`sr / hop_length`).
#[allow(clippy::too_many_arguments)]
pub fn analyze_structure(
    s_db: ArrayView2<Float>,
    dct_matrix: ArrayView2<Float>,
    log_mel: ArrayView2<Float>,
    heard_downbeats: &[usize],
    downbeats: &[usize],
    band_power: &[[f64; 3]],
    percussive_power: &[f64],
    fps: Float,
    duration_sec: Float,
) -> StructureResult {
    let (n_mels, n_frames) = s_db.dim();

    let win_frames = ((WIN_SEC * fps).round() as usize).max(1);
    let hop_frames = ((HOP_SEC * fps).round() as usize).max(1);

    // ---- Build per-window timbral descriptors ----
    let mut descriptors: Vec<[Float; N_MFCC]> = Vec::new();

    let mut start_frame = 0usize;
    while start_frame < n_frames.max(1) {
        let end_frame = (start_frame + win_frames).min(n_frames);
        let nf = end_frame.saturating_sub(start_frame).max(1);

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

    // ---- Sections on the reported bars ----
    let bars = bar_frames(downbeats, band_power.len(), 0.0);
    // Without cuts there is nothing to compare: the track stays undivided.
    let boundaries = has_variation(&descriptors)
        .then(|| bar_boundaries(log_mel, heard_downbeats, fps, duration_sec))
        .flatten();
    let sections = if let Some(boundaries) = boundaries {
        // The time of a cut is a bar start; without bars there is none.
        let bar_at = |sec: Float| {
            let frame = f64::from(sec) * f64::from(fps);
            let distance = |&bar: &usize| (downbeats[bar] as f64 - frame).abs();
            (0..downbeats.len()).min_by(|a, b| distance(a).total_cmp(&distance(b)))
        };
        let mut cuts: Vec<usize> = boundaries
            .into_iter()
            .filter(|(_, strength)| strength.is_some_and(|v| v >= STRONG_BOUNDARY))
            .filter_map(|(sec, _)| bar_at(sec))
            .collect();
        cuts.dedup();
        named_sections(band_power, percussive_power, &bars, &cuts)
    } else {
        vec![(0..bars.len(), None)]
    };

    // The first section starts with the track, not with its first bar.
    let mut start_sec = 0.0;
    let segments: Vec<SegmentEvent> = sections
        .iter()
        .enumerate()
        .map(|(i, (section, name))| {
            let end_sec = if i + 1 == sections.len() {
                duration_sec
            } else {
                (downbeats[section.end] as f64 / f64::from(fps)) as Float
            };
            let start = std::mem::replace(&mut start_sec, end_sec);
            SegmentEvent { start_sec: start, end_sec, name: *name }
        })
        .collect();

    let intro = segments.first().filter(|s| s.name == Some(SectionName::Intro));
    let intro_end_sec = intro.map_or(0.0, |s| s.end_sec);
    let outro = segments.last().filter(|s| s.name == Some(SectionName::Outro));
    let outro_start_sec = outro.map_or(duration_sec, |s| s.start_sec);
    StructureResult {
        segments,
        intro_end_sec,
        outro_start_sec,
    }
}

/// Brings `log_mel`, the `ln(1 + P)` of the mel power, to [`CUT_LEVEL_LUFS`] with one gain for
/// the whole track. `lufs` is the loudness of the mono mix; without one nothing changes.
pub(crate) fn level_for_cuts(log_mel: &mut Array2<Float>, lufs: Option<Float>) {
    let Some(lufs) = lufs else { return };
    let gain = 10.0_f64.powf((CUT_LEVEL_LUFS - f64::from(lufs)) / 10.0);
    log_mel
        .as_slice_memory_order_mut()
        .expect("owned matrix is contiguous")
        .par_iter_mut()
        .for_each(|v| *v = (f64::from(*v).exp_m1() * gain).ln_1p() as Float);
}

/// How a part compares with the reference: see "Names" in the module docs.
#[derive(Clone, Copy, PartialEq)]
enum Force {
    Full,
    Mixed,
    Empty,
}

/// Bars and what they have in common.
type Run<T> = (Range<usize>, T);

/// Joins neighbours that have the same in common.
fn merge<T: PartialEq>(runs: &mut Vec<Run<T>>) {
    runs.dedup_by(|next, kept| {
        let same = next.1 == kept.1;
        if same {
            kept.0.end = next.0.end;
        }
        same
    });
}

/// The sections of the track in bars, in order and without gaps: "Names" in the module
/// docs. `bars` are the frames of every bar and `cuts` the bars at which a strong cut lies,
/// ascending.
fn named_sections(
    band_power: &[[f64; 3]],
    percussive_power: &[f64],
    bars: &[Range<usize>],
    cuts: &[usize],
) -> Vec<Run<Option<SectionName>>> {
    let n = bars.len();
    let undivided = vec![(0..n, None)];
    if n < MIN_BARS {
        return undivided;
    }
    // Low and percussive mean square over the frames of a stretch of bars.
    let power = |part: &Range<usize>| -> [f64; 2] {
        let frames = bars[part.start].start..bars[part.end - 1].end;
        let scale = POWER_SCALE / frames.len().max(1) as f64;
        let low: f64 = band_power[frames.clone()].iter().map(|bands| bands[0]).sum();
        let percussive: f64 = percussive_power[frames].iter().sum();
        [scale * low, scale * percussive]
    };

    let mut edges = vec![0];
    edges.extend(cuts.iter().copied().filter(|cut| (1..n).contains(cut)));
    edges.push(n);
    let parts: Vec<Run<[f64; 2]>> = edges
        .windows(2)
        .map(|w| (w[0]..w[1], power(&(w[0]..w[1]))))
        .collect();
    // `max_by` keeps the last of equals; reversed, the first.
    let reference = parts
        .iter()
        .rev()
        .filter(|(part, _)| part.len() >= REFERENCE_BARS)
        .map(|&(_, power)| power)
        .max_by(|a, b| a[0].total_cmp(&b[0]));
    let Some(reference) = reference.filter(|r| r.iter().all(|&p| p > POWER_FLOOR)) else {
        return undivided;
    };
    let force = |power: [f64; 2]| {
        let [low, percussive] = [0, 1].map(|k| power[k] >= FULL_SHARE * reference[k]);
        match (low, percussive) {
            (true, true) => Force::Full,
            (false, false) => Force::Empty,
            _ => Force::Mixed,
        }
    };

    let runs = parts.into_iter().map(|(part, power)| (part, force(power))).collect();
    let mut sections = name_runs(runs);
    let steadiness: Vec<f64> = bars.iter().map(|bar| steadiness(&band_power[bar.clone()])).collect();
    split_edges(&mut sections, &steadiness, cuts, |rest| force(power(rest)) == Force::Full);
    sections
}

/// Steps 4 and 5 of "Names" in the module docs. `runs` hold a full one of at least
/// [`SECTION_BARS`] bars, the reference part.
fn name_runs(mut runs: Vec<Run<Force>>) -> Vec<Run<Option<SectionName>>> {
    merge(&mut runs);
    let is_long = |run: &Run<Force>| run.0.len() >= SECTION_BARS;
    // The shortest first, the first of equals.
    while let Some(i) = (1..runs.len() - 1)
        .filter(|&i| !is_long(&runs[i]) && runs[i - 1].1 == runs[i + 1].1)
        .min_by_key(|&i| runs[i].0.len())
    {
        runs[i].1 = runs[i - 1].1;
        merge(&mut runs);
    }
    // Short runs at the very start join the run after them.
    let lead = runs.iter().take_while(|run| !is_long(run)).count();
    runs.drain(..lead);
    runs[0].0.start = 0;

    let is_full = |run: &Run<Force>| run.1 == Force::Full;
    let entry = runs.iter().take_while(|run| !is_full(run)).count();
    let last_full = runs.iter().rposition(is_full).unwrap_or(entry);
    let intro_runs = if entry == 0 {
        // An opening in full force is an intro when the full beat returns.
        usize::from(last_full > 0)
    } else {
        let is_break = |&i: &usize| runs[i].1 == Force::Empty && is_long(&runs[i]);
        (1..entry).find(is_break).unwrap_or(entry)
    };
    let mut sections: Vec<Run<Option<SectionName>>> = runs
        .into_iter()
        .enumerate()
        .map(|(i, (bars, force))| {
            let name = match force {
                _ if i < intro_runs => Some(SectionName::Intro),
                _ if i > last_full => Some(SectionName::Outro),
                Force::Full => Some(SectionName::Drop),
                Force::Empty => Some(SectionName::Breakdown),
                Force::Mixed => None,
            };
            (bars, name)
        })
        .collect();
    // Joined before the short ones lose their name: an intro or outro is one stretch.
    merge(&mut sections);
    for (bars, name) in &mut sections {
        if bars.len() < SECTION_BARS {
            *name = None;
        }
    }
    merge(&mut sections);
    sections
}

/// Geometric over arithmetic mean of the mid power in the frames of one bar, the spectral
/// flatness taken over time: 1 for a steady sound or no frame, near 0 for bare hits.
fn steadiness(frames: &[[f64; 3]]) -> f64 {
    let n = frames.len() as f64;
    let (sum, log_sum) = frames.iter().fold((0.0, 0.0), |(sum, log_sum), &[_, mid, _]| {
        let power = (POWER_SCALE * mid).max(STEADINESS_FLOOR);
        (sum + power, log_sum + power.ln())
    });
    if frames.is_empty() { 1.0 } else { (log_sum / n).exp() / (sum / n) }
}

/// Step 6 of "Names" in the module docs. `is_full` tells whether a stretch of bars is in
/// full force: without its full beat the rest of the first section is no `drop`.
fn split_edges(
    sections: &mut Vec<Run<Option<SectionName>>>,
    steadiness: &[f64],
    cuts: &[usize],
    is_full: impl Fn(&Range<usize>) -> bool,
) {
    let (intro, drop, outro) = (SectionName::Intro, SectionName::Drop, SectionName::Outro);
    if !sections.iter().any(|(_, name)| *name == Some(drop)) {
        return;
    }
    let last = sections.len() - 1;
    let (bars, name) = sections[last].clone();
    if name == Some(drop) {
        if let Some(cut) = edge_cut(steadiness, cuts, &bars, false) {
            sections[last].0.end = cut;
            sections.push((cut..bars.end, Some(outro)));
        }
    }
    let (bars, name) = sections[0].clone();
    if name == Some(intro) || name == Some(drop) {
        let cut = edge_cut(steadiness, cuts, &bars, true);
        if let Some(cut) = cut.filter(|&cut| is_full(&(cut..bars.end))) {
            sections[0] = (cut..bars.end, Some(drop));
            sections.insert(0, (0..cut, Some(intro)));
        }
    }
    merge(sections);
}

/// The strong cut inside `section`, at least [`SECTION_BARS`] from its ends, that best
/// divides barer bars from steadier ones after them (`rising`) or before them; `None`
/// below [`LARGE_EFFECT`]. The first of equals.
fn edge_cut(
    steadiness: &[f64],
    cuts: &[usize],
    section: &Range<usize>,
    rising: bool,
) -> Option<usize> {
    let mut best: Option<(f64, usize)> = None;
    let inside = |cut: usize| section.start + SECTION_BARS <= cut && cut + SECTION_BARS <= section.end;
    for cut in cuts.iter().copied().filter(|&cut| inside(cut)) {
        let (before, after) = (&steadiness[section.start..cut], &steadiness[cut..section.end]);
        let effect = if rising { superiority(after, before) } else { superiority(before, after) };
        if effect >= LARGE_EFFECT && best.is_none_or(|(largest, _)| effect > largest) {
            best = Some((effect, cut));
        }
    }
    best.map(|(_, cut)| cut)
}

/// Vargha and Delaney's A: how often a value of `high` exceeds one of `low`, a tie counting
/// half.
fn superiority(high: &[f64], low: &[f64]) -> f64 {
    let wins: f64 = high
        .iter()
        .flat_map(|h| low.iter().map(move |l| if h > l { 1.0 } else if h == l { 0.5 } else { 0.0 }))
        .sum();
    wins / (high.len() * low.len()) as f64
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
/// partial windows). Block matching on those would fabricate
/// cuts out of numerical noise, so we bail out when the largest deviation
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

#[cfg(test)]
mod tests {
    use super::*;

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

    // A copy 12 dB quieter reaches the cuts at the same level; without a loudness the level
    // stays.
    #[test]
    fn test_the_cuts_read_every_level_alike() {
        let powers = [0.0, 1e-3, 0.4, 7.0, 2e4];
        let at = |level_db: f64, lufs: Option<Float>| {
            let gain = 10.0_f64.powf(level_db / 10.0);
            let mut log_mel = Array2::from_shape_fn((1, powers.len()), |(_, i)| (powers[i] * gain).ln_1p() as Float);
            level_for_cuts(&mut log_mel, lufs);
            log_mel
        };
        let (loud, quiet) = (at(0.0, Some(-10.0)), at(-12.0, Some(-22.0)));
        let expected = powers.map(|p| (p * 10.0_f64.powf(-0.8)).ln_1p() as Float);
        for i in 0..powers.len() {
            assert!((loud[(0, i)] - expected[i]).abs() <= 1e-5 * expected[i].max(1e-3), "{i}");
            assert!((quiet[(0, i)] - expected[i]).abs() <= 1e-5 * expected[i].max(1e-3), "{i}");
        }
        assert_eq!(at(0.0, None)[(0, 3)], 7.0_f64.ln_1p() as Float);
    }

    /// Low and percussive mean square of a bar, and whether its mid sound is steady.
    fn level(kind: &str, bar: usize) -> ([f64; 2], bool) {
        match kind {
            "F" => ([1.0, 1.0], true),
            "E" => ([0.01, 0.01], true),
            "K" => ([0.01, 1.0], true),
            "B" => ([1.0, 0.01], true),
            "S" => ([0.0, 0.0], true),
            // Bare hits: in full force, with every other bar or every fourth one bare, and
            // without a bass.
            "D" => ([1.0, 1.0], false),
            "H" => ([1.0, 1.0], !bar.is_multiple_of(2)),
            "Q" => ([1.0, 1.0], !bar.is_multiple_of(4)),
            "k" => ([0.01, 1.0], false),
            _ => unreachable!("{kind}"),
        }
    }

    /// The sections of a made-up track, ten frames to a bar: "F16 E8" is 16 bars at level F,
    /// a strong cut and 8 bars at level E.
    fn sections_of(pattern: &str) -> Vec<Run<Option<SectionName>>> {
        let (mut bands, mut percussive, mut cuts) = (Vec::new(), Vec::new(), Vec::new());
        for part in pattern.split(' ') {
            let (kind, bars) = part.split_at(1);
            cuts.push(bands.len() / 10);
            for bar in 0..bars.parse::<usize>().unwrap() {
                let ([low, perc], steady) = level(kind, bar);
                for frame in 0..10 {
                    let mid = if steady || frame == 0 { 1.0 } else { 1e-4 };
                    bands.push([low, mid, 0.0].map(|p| p / POWER_SCALE));
                    percussive.push(perc / POWER_SCALE);
                }
            }
        }
        let downbeats: Vec<usize> = (0..bands.len()).step_by(10).collect();
        let bars = bar_frames(&downbeats, bands.len(), 0.0);
        let sections = named_sections(&bands, &percussive, &bars, &cuts);
        assert_eq!(sections[0].0.start, 0, "{pattern}");
        assert_eq!(sections[sections.len() - 1].0.end, bars.len(), "{pattern}");
        for pair in sections.windows(2) {
            assert_eq!(pair[0].0.end, pair[1].0.start, "{pattern}");
            assert_ne!(pair[0].1, pair[1].1, "{pattern}");
        }
        sections
    }

    fn names(pattern: &str) -> String {
        let names: Vec<&str> = sections_of(pattern)
            .iter()
            .map(|(_, name)| name.map_or("None", SectionName::as_str))
            .collect();
        names.join(" ")
    }

    #[test]
    fn test_sections_are_named_by_the_low_end_and_the_percussive_sound() {
        for (title, pattern, expected) in [
            ("steady track", "F64", "drop"),
            ("full, empty, full", "F16 E16 F16", "intro breakdown drop"),
            ("mixed, empty, full", "K16 E16 F16", "intro breakdown drop"),
            ("two quiet bars before a full opening", "E2 F16 E16 F16", "intro breakdown drop"),
            ("full, quiet", "F32 E8", "drop outro"),
            ("quiet at both ends", "E8 F16 E16 F16 E8", "intro drop breakdown drop outro"),
            ("mixed middle", "E8 F16 B16 F16", "intro drop None drop"),
            ("short fill inside a drop", "F16 E2 F16", "drop"),
            ("fill split by a cut", "F16 E2 E1 F16", "drop"),
            ("full, mixed, full from the start", "F32 B16 F32", "intro None drop"),
            ("no part of 8 bars, so no full part", "F6 E6 F6 E6", "None"),
            ("small changes inside a drop", "E8 F16 F16 F8 E8", "intro drop outro"),
            ("breakdown between two drops", "E8 F32 E16 F32 E8", "intro drop breakdown drop outro"),
            ("drop straight after the intro", "E16 F32", "intro drop"),
            ("rise before a drop", "E8 F16 E8 E8 F16", "intro drop breakdown drop"),
            ("bass without a kick", "E8 F32 B16 F32", "intro drop None drop"),
            ("full beat from the first second", "F64 E16 F32", "intro breakdown drop"),
            ("breakdown before the first drop", "K32 E16 F32", "intro breakdown drop"),
            ("full beat with a quiet ending only", "F64 E16", "drop outro"),
            ("steady track with cuts", "F16 F16 F32", "drop"),
            ("track cut off in full force", "E16 F32 E16 F32", "intro drop breakdown drop"),
            ("silence", "S64", "None"),
            ("short file", "F15", "None"),
            // The last full beat is too short for a name, so no drop is left and the
            // opening is not divided.
            ("short return of the beat", "D16 F16 E8 F2", "intro breakdown None"),
        ] {
            assert_eq!(names(pattern), expected, "{title} ({pattern})");
        }
    }

    #[test]
    fn test_edges_lie_where_the_sound_between_the_hits_changes() {
        use SectionName::{Drop, Intro, Outro};
        assert_eq!(sections_of("D32 F32"), [(0..32, Some(Intro)), (32..64, Some(Drop))]);
        assert_eq!(sections_of("F32 D32"), [(0..32, Some(Drop)), (32..64, Some(Outro))]);
        // Both cuts divide equally well (A = 0.875): the first one counts.
        assert_eq!(sections_of("D16 H16 F16"), [(0..16, Some(Intro)), (16..48, Some(Drop))]);
        for (title, pattern, expected) in [
            ("both edges", "D16 F32 D16", "intro drop outro"),
            ("inside an opening in full force", "D16 F16 E16 F32", "intro drop breakdown drop"),
            ("a large effect, A = 0.75", "F32 H32", "drop outro"),
            ("no large effect, A = 0.625", "F32 Q32", "drop"),
            ("no change between the hits", "F32 F32", "drop"),
            ("too close to the start", "D3 F32", "drop"),
            ("too close to the end", "F32 D3", "drop"),
            ("only the last drop has an outro", "F32 D16 E16 F32", "intro breakdown drop"),
        ] {
            assert_eq!(names(pattern), expected, "{title} ({pattern})");
        }
        // The rest of the intro has no bass, so it is no drop.
        assert_eq!(sections_of("k16 K16 F32"), [(0..32, Some(Intro)), (32..64, Some(Drop))]);
    }

    const FPS: Float = 43.0;
    /// Frames before the first downbeat, and in a bar.
    const LEAD: usize = 30;
    const BAR: usize = 43;

    /// Sections of (bars, in full force), each with its own five mel bands, in `reported`
    /// bars of which the first `heard` choose the cuts.
    fn run(sections: [(usize, bool); 3], reported: usize, heard: usize) -> StructureResult {
        let n_frames = LEAD + reported * BAR;
        let section = |t: usize| {
            let bar = t.saturating_sub(LEAD) / BAR;
            usize::from(bar >= sections[0].0) + usize::from(bar >= sections[0].0 + sections[1].0)
        };
        let power = Array2::from_shape_fn((16, n_frames), |(m, t)| {
            if m / 5 == section(t) { 100.0 } else { 0.01 }
        });
        let level = |t: usize| if sections[section(t)].1 { 1e5 } else { 1.0 };
        let downbeats: Vec<usize> = (0..reported).map(|bar| LEAD + bar * BAR).collect();
        analyze_structure(
            power.mapv(|p: Float| 10.0 * p.log10()).view(),
            Array2::from_shape_fn((N_MFCC, 16), |(k, m)| {
                (std::f32::consts::PI * k as Float * (2 * m + 1) as Float / 32.0).cos()
            })
            .view(),
            power.mapv(Float::ln_1p).view(),
            &downbeats[..heard],
            &downbeats,
            &(0..n_frames).map(|t| [level(t); 3]).collect::<Vec<_>>(),
            &(0..n_frames).map(level).collect::<Vec<_>>(),
            FPS,
            n_frames as Float / FPS,
        )
    }

    // The first downbeat is late enough for a bar of its own before it, and the last bars
    // are only reported.
    #[test]
    fn test_segments_cover_the_track_and_meet_on_downbeats() {
        let r = run([(8, false), (12, true), (8, false)], 28, 25);
        let at = |bar: usize| (LEAD + bar * BAR) as Float / FPS;
        let end = at(28);
        let segment = |start_sec, end_sec, name| SegmentEvent { start_sec, end_sec, name: Some(name) };
        assert_eq!(
            r.segments,
            [
                segment(0.0, at(8), SectionName::Intro),
                segment(at(8), at(20), SectionName::Drop),
                segment(at(20), end, SectionName::Outro),
            ]
        );
        assert_eq!((r.intro_end_sec, r.outro_start_sec), (at(8), at(20)));

        // Without an intro and an outro their times are the ends of the track.
        let r = run([(8, true), (12, true), (8, true)], 28, 28);
        assert_eq!(r.segments, [segment(0.0, end, SectionName::Drop)]);
        assert_eq!((r.intro_end_sec, r.outro_start_sec), (0.0, end));
    }

    #[test]
    fn test_short_track_is_one_section_without_a_name() {
        for reported in [0, 1, 15] {
            let r = run([(4, false), (8, true), (3, false)], reported, reported);
            let end = (LEAD + reported * BAR) as Float / FPS;
            assert_eq!(r.segments, [SegmentEvent { start_sec: 0.0, end_sec: end, name: None }]);
            assert_eq!((r.intro_end_sec, r.outro_start_sec), (0.0, end));
        }
        // Enough bars are reported, but too few of them are heard to choose any cut.
        let r = run([(8, false), (12, true), (8, false)], 28, 12);
        assert_eq!(r.segments.len(), 1);
        assert_eq!(r.segments[0].name, None);
    }

    #[test]
    fn test_silence_and_a_constant_signal_are_one_section_without_a_name() {
        let n_frames = 28 * BAR;
        let downbeats: Vec<usize> = (0..n_frames).step_by(BAR).collect();
        let dct = Array2::from_shape_fn((N_MFCC, 16), |(k, m)| 0.1 * (k + m) as Float);
        for (db, power) in [(-80.0, 0.0), (-20.0, 1e5)] {
            let s_db = Array2::<Float>::from_elem((16, n_frames), db);
            let r = analyze_structure(
                s_db.view(),
                dct.view(),
                s_db.mapv(|db| Float::powf(10.0, db / 10.0).ln_1p()).view(),
                &downbeats,
                &downbeats,
                &vec![[power; 3]; n_frames],
                &vec![power; n_frames],
                FPS,
                28.0,
            );
            assert_eq!(r.segments, [SegmentEvent { start_sec: 0.0, end_sec: 28.0, name: None }]);
            assert_eq!((r.intro_end_sec, r.outro_start_sec), (0.0, 28.0));
        }
    }

    // A downbeat can lie past the last frame, so the last bar can be empty.
    #[test]
    fn test_steadiness_of_a_bar_without_a_frame_stays_in_range() {
        assert_eq!(steadiness(&[]), 1.0);
    }
}
