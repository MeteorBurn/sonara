//! Final phase and downbeat check of the Normal mode.
//!
//! The first beat detector can follow the snare rather than the kick.
//! Compare repeated snare spacings against the low-frequency attacks in
//! the first 210 seconds. A steady drum pattern can move every beat half
//! a beat, or the first strong attack can set a different subdivision.
//! The separate bar decision only changes the numbers on those beats.
use super::filters::{prewarp, square_sum8, sum8, Decimator, Filter};
use super::rhythm::{
    beats_samples, rhythm_pattern, snare_filter, sorted_bars, RhythmState, SortedBar,
};
use super::{bar_number, reader_sample, BeatList, ListedBeat};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Origin {
    ms: i32,
    rule: Rule,
    keep_bar: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Original,
    Offbeat,
    Attack,
    OnBeat,
}

struct Analysis<'a> {
    x: &'a [f64],
    sr: f64,
    bpm: f64,
    ms: i32,
    per: f64,
    tick: i32,
}

/// A snare candidate with no repeat two beats away is background noise.
/// Preserve chronological order: rejecting one can affect a later match.
fn repeats(hits: &mut [i32], spacing: i32, tolerance: i32) {
    for i in 0..hits.len() {
        let t = hits[i];
        if !hits
            .iter()
            .any(|&p| p != 0 && ((t - p).abs() - spacing).abs() <= tolerance)
        {
            hits[i] = 0;
        }
    }
}

impl Analysis<'_> {
    /// The beat and bar searches deliberately use different thresholds.
    /// For beat timing the exclusion test is local to the ranked peaks
    /// in this bar. For bar numbering it spans all accepted positions.
    fn snares(&self, bars: &[SortedBar], beats: &[i32], rhythm: Option<&[u8]>) -> Vec<i32> {
        let is_bar = rhythm.is_some();
        let factor = if is_bar { 0.99884937 } else { 0.9886 };
        let limit = bars.len() * if is_bar { 16 } else { 8 };
        let mut hits = Vec::with_capacity(limit);
        let gap = self.tick - 20;
        for (k, b) in bars.iter().enumerate() {
            let pos = beats[4 * k];
            let mut accepted = 0;
            for j in 0..b.val.len().saturating_sub(1) {
                if hits.len() == limit {
                    break;
                }
                let offset = b.idx[j];
                if if is_bar {
                    hits.iter().any(|&t: &i32| (offset + pos - t).abs() <= gap)
                } else {
                    b.idx[..accepted].iter().any(|&i| (offset - i).abs() <= gap)
                } {
                    continue;
                }
                if b.val[j] * factor > b.val[j + 1] {
                    hits.push(pos - 1 + offset);
                    accepted += 1;
                } else if j + 2 >= b.val.len() || b.val[j + 1] * factor <= b.val[j + 2] {
                    break;
                }
            }
        }
        hits.sort_unstable();
        let first = (self.sr * 0.001).mul_add(self.ms as f64, 0.5) as i32;
        let spacing = (self.per * 2. + 0.5) as i32;
        let tolerance = (self.per * if is_bar { 0.125 } else { 0.03125 } + 0.5) as i32;
        if let Some(pattern) = rhythm {
            for k in 0..hits.len() {
                let next = hits[k];
                let paired = hits
                    .iter()
                    .any(|&t| t != 0 && ((next - t).abs() - spacing).abs() <= tolerance);
                let p = (next - first) / self.tick;
                let plausible = if p < 6 || p + 5 >= pattern.len() as i32 {
                    true
                } else {
                    let p = p as usize;
                    pattern[p] != 1
                        && ((pattern[p - 4] == 1 && (pattern[p + 2] == 1 || pattern[p + 4] == 1))
                            || (pattern[p - 6] == 1 && pattern[p + 5] == 1))
                };
                if !paired || !plausible {
                    hits[k] = 0;
                }
            }
        } else {
            repeats(&mut hits, spacing, tolerance);
        }
        hits.retain(|&p| p != 0);
        for t in &mut hits {
            *t -= first;
        }
        hits
    }

    /// Look for a kick on beat one and the second offbeat. The longest
    /// recognisable pattern has priority. Count a repeated snare once,
    /// even when several pattern starts precede it.
    fn syncopated(&self, pattern: &[u8], nbeats: usize, hits: &[i32]) -> bool {
        let mut full = vec![];
        let mut sparse = vec![];
        let mut short = vec![];
        let (mut strong, mut shifted) = (0, 0);
        for i in 0..(nbeats / 8) * 16 {
            let p = &pattern[i..];
            if p[0] != 1 || p[1] != 0 {
                continue;
            }
            if (p[3] == 1 || p[7] == 1) && (p[6] == 1 || p[10] == 1) {
                strong += 1;
                if i % 4 == 2 {
                    shifted += 1;
                }
            }
            if p[2..6].iter().any(|&v| v != 0) || p[6] != 1 {
                continue;
            }
            if p[7..16].iter().all(|&v| v == 0) {
                sparse.push(i);
            }
            if p[8] == 0 && p[9] == 0 {
                short.push(i);
            }
            if p[7] == 0
                && p[8] == 1
                && p[9..16].iter().all(|&v| v == 0)
                && p[16] == 1
                && p[17] == 0
                && p[18] == 1
                && p[19..22].iter().all(|&v| v == 0)
                && p[22] == 1
                && p[23] == 0
            {
                full.push(i);
            }
        }
        let (start, ratio) = if full.len() >= 5 {
            (full[0], 0.2)
        } else if sparse.len() >= 5 {
            (sparse[0], 0.4)
        } else {
            let threshold = match strong {
                0..=25 => 0.65_f32,
                26..=60 => 0.41,
                _ => 0.30,
            };
            if strong >= 17 && (shifted as f64 / strong as f64) > threshold as f64 {
                return true;
            }
            if short.len() < 5 {
                return false;
            }
            (short[0], 0.45)
        };
        let width = 60. / self.bpm * self.sr;
        let q = width * 0.25;
        let mut count = 0;
        let mut off = 0;
        for &s in hits {
            if s as f64 > start as f64 * q {
                let phase = (s % (width + 0.5) as i32) as f64;
                count += 1;
                if phase > q && phase < width * 0.75 {
                    off += 1;
                }
            }
        }
        count > 0 && off as f64 / count as f64 > ratio
    }

    /// Sixteenth-note energies. Beat phase uses a rounded, fixed hop.
    /// Bar phase uses each beat's rounded position, so the hop can vary.
    fn power(&self, hz: f64, first_ms: i32, beats: Option<&[i32]>) -> Vec<f64> {
        let mut filter = Filter::default();
        let w = prewarp(std::f64::consts::TAU * hz, self.sr);
        filter.make2(
            0.,
            0.,
            w * w,
            1.,
            w * std::f64::consts::SQRT_2,
            w * w,
            self.sr,
        );
        filter.clear();
        let mut y = self.x.to_vec();
        filter.filter2_inplace(&mut y);
        let hop = (self.per + 0.5) as usize;
        let first = (first_ms as f64 * 0.001).mul_add(self.sr, 0.5) as usize;
        let count = beats.map_or_else(|| y.len().saturating_sub(first) / hop, <[i32]>::len);
        let mut out = Vec::with_capacity(count * 4);
        let step = self.tick as usize;
        for i in 0..count {
            let (mut a, end) = if let Some(positions) = beats {
                let a = positions[i] as usize - 1;
                (
                    a,
                    positions
                        .get(i + 1)
                        .map_or(a + hop - 1, |&x| x as usize - 1),
                )
            } else {
                let a = first + i * hop;
                (a, a + hop)
            };
            for part in 0..4 {
                let b = if part == 3 { end } else { a + step };
                out.push(4. * square_sum8(y.get(a..b).unwrap_or_default()));
                a = b;
            }
        }
        out
    }

    fn beat_phase(&self, rhythm: &[u8], nbeats: usize, hits: &[i32]) -> Origin {
        let original = Origin {
            ms: self.ms,
            rule: Rule::Original,
            keep_bar: false,
        };
        if nbeats < 16 || rhythm.len() < 64 || rhythm.len() < (nbeats / 8) * 16 + 23 {
            return original;
        }
        let period = 60.0 / self.bpm;
        let quarter = (period * 250.) as i32;
        let start = if self.ms == 0 {
            0
        } else {
            (self.ms - 1) % quarter + 1
        };
        let mid = self.power(400., start, None);
        let limit = mid.iter().copied().fold(0., f64::max) * 0.48;
        let attack = (0..mid.len())
            .find(|&i| mid[i] > limit && (i == 0 || (mid[i - 1] - mid[i]).abs() > mid[i] * 0.6))
            .unwrap_or(0);
        let bass = self.power(100., self.ms, None);
        let (regular, off) = regular_kick(&bass);
        if mid.get(attack).is_some_and(|&v| v > 70.)
            && (attack <= 3 || mid[..attack].iter().all(|&v| v == 0.))
        {
            let ms = start + attack as i32 * quarter;
            let rule = if ms == self.ms {
                Rule::OnBeat
            } else {
                Rule::Attack
            };
            return Origin {
                ms,
                rule,
                keep_bar: regular && ms == self.ms,
            };
        }
        if off || self.syncopated(rhythm, nbeats, hits) {
            let mut ms = self.ms - (period * 500. + 0.5) as i32;
            if ms < 0 {
                ms += (period * 1000. + 0.5) as i32;
            }
            return Origin {
                ms,
                rule: Rule::Offbeat,
                keep_bar: false,
            };
        }
        Origin {
            keep_bar: regular,
            ..original
        }
    }

    fn bar_phase(&self, origin: Origin, hits: &[i32], bar: i32) -> i32 {
        if origin.keep_bar || hits.is_empty() {
            return bar;
        }
        let offset = (self.sr * 0.001) * (self.ms - origin.ms) as f64;
        let beat = (self.per + 0.5) as i32;
        let q = (beat as f64 * 0.25 + 0.5) as i32;
        let (mut near, mut total) = (0, 0);
        for &hit in hits {
            let phase = ((hit as f64 + offset + 0.5) as i32) % (2 * beat);
            if phase <= q || phase > 2 * beat - q {
                near += 1;
                total += 1;
            } else if (beat - q..=beat + q).contains(&phase) {
                total += 1;
            }
        }
        let odd = if total <= 6 {
            (bar - 1) % 2
        } else {
            // Only positions contribute to this vote. Both amplitude
            // columns in the bar test are zero.
            i32::from(near as f64 / total as f64 > 0.886)
        };
        if origin.rule != Rule::Offbeat && odd == (bar - 1) % 2 {
            return if origin.rule == Rule::Original {
                bar
            } else {
                1
            };
        }
        let times = beats_samples(self.x.len(), self.sr, self.bpm, origin.ms);
        let energy = self.power(100., origin.ms, Some(&times));
        let peak = energy.iter().copied().fold(0., f64::max);
        let level = peak * 0.4 + sum8(&energy) * 0.6 / energy.len().max(1) as f64;
        let mut half = 0;
        for i in 0..energy.len().saturating_sub(4) {
            if energy[i + 4 * odd as usize] <= level {
                continue;
            }
            match i % 16 {
                0..=2 | 13..=15 => break,
                5..=8 => {
                    half = 2;
                    break;
                }
                _ => {}
            }
        }
        1 + odd + half
    }
}

fn regular_kick(energy: &[f64]) -> (bool, bool) {
    let max = energy.iter().copied().fold(0., f64::max);
    let Some(start) = energy.iter().position(|&v| v > max * 0.5) else {
        return (false, false);
    };
    let mut run = 0;
    let strong = |v: f64| v > max * 0.605;
    for &v in energy[start..].iter().step_by(4) {
        run = if strong(v) { run + 1 } else { 0 };
        if run >= 16 {
            return (true, start % 4 == 2);
        }
    }
    let mut groups = 0;
    for group in energy[start..].chunks(64) {
        let mut reached = false;
        for &v in group.iter().step_by(4) {
            run = if strong(v) { run + 1 } else { 0 };
            if run >= 12 {
                reached = true;
                break;
            }
        }
        run = 0;
        groups = if reached { groups + 1 } else { 0 };
        if groups == 3 {
            return (true, start % 4 == 2);
        }
    }
    (false, false)
}

/// Return the corrected whole millisecond and first downbeat index (1..4).
pub(crate) fn adjust(x: &[f64], sr: f64, bpm: f64, ms: i32, bar: i32) -> Option<(i32, i32)> {
    if !(1.0..=999.99).contains(&bpm)
        || !(sr == 5512.5 || sr == 6000.)
        || ms < 0
        || !(1..=4).contains(&bar)
    {
        return None;
    }
    let x = &x[..x.len().min((210. * sr) as usize)];
    let beats = beats_samples(x.len(), sr, bpm, ms);
    if beats.len() < 8 {
        return None;
    }
    let per = sr * 60. / bpm;
    let a = Analysis {
        x,
        sr,
        bpm,
        ms,
        per,
        tick: per.mul_add(0.25, 0.5) as i32,
    };
    let mut state = RhythmState::default();
    state.init(0., 0, 0.0001, sr);
    let rhythm = rhythm_pattern(&mut state, x, bpm, ms, 1, sr, 1)?;
    let env = snare_filter(x, sr);
    let bars = sorted_bars(&env, &beats)?;
    let regular = a.snares(&bars, &beats, None);
    let for_bar = a.snares(&bars, &beats, Some(&rhythm));
    let origin = a.beat_phase(&rhythm, beats.len(), &regular);
    let new_bar = a.bar_phase(origin, &for_bar, bar);
    Some((origin.ms, new_bar))
}

/// Rekordbox's last step on a fresh Normal grid: move the beats by whole milliseconds and
/// recount the bars where the drums of the first 210 seconds say so.
pub(super) fn correct(found: &mut BeatList, samples: &[f32], sr: u32) {
    if found.beats.len() < 8 {
        return;
    }
    let Some((bpm100, ms, bar)) = grid_start(&found.beats[0], found.bpm100) else {
        return;
    };
    // At least eight beats and at most two hours.
    let (frames, rate) = ((samples.len() / 2) as f64, f64::from(sr));
    let beats = f64::from(bpm100)
        * 0.00016666666666666666
        * (frames + -32.0 + f64::from(ms) * (-0.001 * rate))
        / rate;
    if (beats as i32) < 8 || (frames / rate) as i64 > 7200 {
        return;
    }
    let decimated = decimate(samples, sr);
    let bpm = f64::from(bpm100) * 0.01;
    let Some((start, downbeat)) = adjust(&decimated, rate / 8.0, bpm, ms, bar) else {
        return;
    };
    let shift = i64::from(start - ms) * 1000;
    if found.beats[0].us + shift < 0 {
        return;
    }
    let first = (bar != downbeat).then(|| downbeat_index(downbeat as u8) as u8);
    for (i, beat) in found.beats.iter_mut().enumerate() {
        beat.us += shift;
        if let Some(first) = first {
            beat.number = bar_number(first, i);
        }
    }
}

/// From the number of a beat in its bar to the index of the first downbeat after it, and back.
fn downbeat_index(number: u8) -> i32 {
    match number {
        2 => 4,
        3 => 3,
        4 => 2,
        _ => 1,
    }
}

/// Tempo × 100, the first beat in whole milliseconds and the index of the first downbeat.
fn grid_start(first: &ListedBeat, bpm100: i32) -> Option<(i32, i32, i32)> {
    let mut ms = i32::try_from(first.us / 1000).ok()?;
    let mut bar = downbeat_index(first.number);
    let period = 6_000_000.0 / f64::from(bpm100);
    if bpm100 != first.bpm100 && period < f64::from(ms) && period + period > f64::from(ms) {
        ms -= period as i32;
        bar = if bar == 1 { 4 } else { bar - 1 };
    }
    (ms >= 0 && period >= f64::from(ms)).then_some((bpm100, ms, bar))
}

/// The first 210 seconds, almost all left channel, low-passed and at an eighth of the rate.
fn decimate(samples: &[f32], sr: u32) -> Vec<f64> {
    const LEFT: f64 = f64::from_bits(0x3EFFAE147AE147AE);
    const RIGHT: f64 = f64::from_bits(0x3E947AE147AE147B);
    let rate = f64::from(sr);
    let mut decimator = Decimator::low_pass(rate * 0.125 * 0.4, rate, 8);
    let n = (samples.len() / 2).min(210 * sr as usize);
    let mut out = Vec::with_capacity(n / 8);
    let mut mono = Vec::new();
    for block in samples[..2 * n].chunks(2 * (rate * 1.7066666666666668 + 0.5) as usize) {
        mono.clear();
        mono.extend(block.as_chunks::<2>().0.iter().map(|s| {
            let (l, r) = (
                f64::from(reader_sample(s[0])),
                f64::from(reader_sample(s[1])),
            );
            r.mul_add(RIGHT, l * LEFT)
        }));
        decimator.append(&mono, &mut out);
    }
    out
}
