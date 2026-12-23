//! Beat grids as Rekordbox 7 lays them: its Normal and Dynamic analysis, and the high
//! precision analysis with madmom's downbeat network.
//!
//! A port of the unofficial [recordbox](https://github.com/adamsardo/recordbox) (Adam Sardo,
//! MIT, commit `0a739b6`), which follows Rekordbox 7.2.19 step by step. The arithmetic of the
//! ported stages (order of the sums, fused multiply-adds, `f32` against `f64`) is kept: it
//! decides which side of a threshold a beat falls on. Names such as `v2319` are the
//! source's; each file says what its stage does. The network ([`high_precision`]) is written
//! for this crate.
//!
//! The analysis hears the input's own channels at 44.1 or 48 kHz as interleaved stereo.
//! Tempo is counted in hundredths of a BPM and time in whole microseconds, as Rekordbox
//! stores them.

// Transcribed control flow and constants: indices, casts and long literals stay as they are.
#![allow(
    clippy::assign_op_pattern,
    clippy::cast_abs_to_unsigned,
    clippy::excessive_precision,
    clippy::explicit_counter_loop,
    clippy::if_same_then_else,
    clippy::int_plus_one,
    clippy::manual_clamp,
    clippy::manual_range_contains,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::nonminimal_bool,
    clippy::ptr_arg,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

/// Evaluates an expression with the AVX2 and FMA instructions where the CPU has them.
///
/// The filters are full of fused multiply-adds, which the baseline x86-64 build computes in
/// software. The value is the same either way. Only what is inlined into the expression
/// gains, so what it calls is `#[inline(always)]`. A macro and not a function: the compiler
/// inlines a closure that has one caller.
macro_rules! accelerated {
    ($work:expr) => {{
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the CPU has both features, as just checked.
            unsafe { $crate::rekordbox::with_avx2_fma(|| $work) }
        } else {
            $work
        }
        #[cfg(not(target_arch = "x86_64"))]
        $work
    }};
}

mod adjust;
mod envelope;
mod filters;
mod high_precision;
mod info;
mod normal;
mod phase;
mod rate;
mod rhythm;
mod sensor;

use std::borrow::Cow;

use ndarray::{ArrayView2, Axis};

use crate::analyze::GridMode;
use crate::error::{Result, SonaraError};
use crate::types::Float;

/// The BPM range a grid is folded into when the caller gives none: Rekordbox's 70-180.
const DEFAULT_RANGE: (Float, Float) = (70.0, 180.0);

/// A beat grid over a whole track; without beats when the analysis finds none.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Grid {
    /// Tempo in BPM, after and before folding into the BPM range.
    pub bpm: Float,
    pub bpm_raw: Float,
    pub beats: Vec<GridBeat>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GridBeat {
    /// Seconds from the first sample.
    pub time: f64,
    /// Place in a bar of four, from 1.
    pub number: u8,
}

/// The grid of `channels` (n_channels, n_samples) at `sr`; `None` in [`GridMode::Sonara`].
///
/// One channel is heard as both sides; more than two are averaged first.
///
/// # Errors
///
/// `InvalidParameter` for a sample rate the converter does not take (it takes multiples of
/// 50 Hz from 8 to 200 kHz), `InvalidAudio` above 2^31 frames (over 12 hours), `Numerical`
/// where the ported analysis leaves its beat list or loses its order.
pub(crate) fn beat_grid(
    channels: ArrayView2<Float>,
    sr: u32,
    mode: GridMode,
    range: Option<(Float, Float)>,
) -> Result<Option<Grid>> {
    if mode == GridMode::Sonara {
        return Ok(None);
    }
    let mut samples = interleaved_stereo(channels);
    let rate = rate::analysis_rate(sr);
    if rate != sr {
        let converter = rate::converter(sr, rate).ok_or_else(|| SonaraError::InvalidParameter {
            param: "sr",
            reason: format!(
                "grid_mode '{}' cannot convert audio at {sr} Hz",
                mode.as_str()
            ),
        })?;
        samples = converter.run(&samples).into();
    }
    if samples.len() / 2 > i32::MAX as usize {
        return Err(SonaraError::InvalidAudio(format!(
            "grid_mode '{}' takes at most {} frames at {rate} Hz",
            mode.as_str(),
            i32::MAX
        )));
    }
    // Every analyser stops one frame before the end; only the network reads that frame.
    let heard = &samples[..samples.len().saturating_sub(2)];
    // As in Rekordbox, the high precision beats of a changing tempo are left at their octave,
    // unless the caller gives a range.
    let (mut found, default_range) = match mode {
        GridMode::Sonara => return Ok(None),
        GridMode::Normal => (normal::analyze(heard, rate, false), true),
        GridMode::Dynamic => (normal::analyze(heard, rate, true), true),
        GridMode::HighPrecision | GridMode::HighPrecisionDynamic | GridMode::HighPrecisionAuto => {
            let (found, varied) = high_precision::analyze(&samples, heard, rate, mode)?;
            (found, !varied)
        }
    };
    let raw = found.bpm100;
    if let Some((min, max)) = range.or(default_range.then_some(DEFAULT_RANGE)) {
        let end = 1_000_000 * (heard.len() / 2) as i64 / i64::from(rate);
        found.fold(
            (min * 100.0).round() as i32,
            (max * 100.0).round() as i32,
            end,
        );
    }
    if mode == GridMode::Normal {
        phase::correct(&mut found, heard, rate);
    }
    let ordered = found.beats.windows(2).all(|pair| pair[0].us < pair[1].us);
    if !ordered || found.beats.first().is_some_and(|beat| beat.us < 0) {
        let reason = format!("grid_mode '{}': the beats are out of order", mode.as_str());
        return Err(SonaraError::Numerical(reason));
    }
    Ok(Some(Grid {
        bpm: found.bpm100 as Float / 100.0,
        bpm_raw: raw as Float / 100.0,
        beats: found
            .beats
            .iter()
            .map(|b| GridBeat {
                time: b.us as f64 / 1e6,
                number: b.number,
            })
            .collect(),
    }))
}

/// Interleaved left and right, borrowed when `channels` is a view of exactly that.
fn interleaved_stereo(channels: ArrayView2<'_, Float>) -> Cow<'_, [Float]> {
    let frames = channels.reversed_axes();
    match frames.ncols() {
        2 => match frames.to_slice() {
            Some(samples) => samples.into(),
            None => frames.iter().copied().collect::<Vec<_>>().into(),
        },
        1 => frames
            .iter()
            .flat_map(|&x| [x, x])
            .collect::<Vec<_>>()
            .into(),
        n => frames
            .axis_iter(Axis(0))
            .flat_map(|frame| [frame.sum() / n as Float; 2])
            .collect::<Vec<_>>()
            .into(),
    }
}

/// See [`accelerated`]; calling it is only allowed on a CPU with both features.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn with_avx2_fma<R>(work: impl FnOnce() -> R) -> R {
    work()
}

/// A sample as Rekordbox's reader hands it on: a 16-bit value, truncated towards zero.
#[inline(always)]
fn reader_sample(x: f32) -> i16 {
    (x * 32768.0) as i16
}

/// `peakss::BeatInfo`: one beat (candidate) of the list the stages of the Normal and
/// Dynamic analysis pass on.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct BeatInfo {
    /// Sample position.
    pos: i32,
    f1: f32,
    /// Beat interval in ms.
    iv: f32,
    /// In the sensor list: the update counter; after the tempo stage: the beat number 1..4.
    stat: i32,
    /// In the sensor list: the band; later a segment marker.
    band: i32,
    flag: u8,
}

/// The beats of a finished analysis and its tempo in hundredths of a BPM.
#[derive(Debug, Default)]
struct BeatList {
    bpm100: i32,
    beats: Vec<ListedBeat>,
}

#[derive(Clone, Copy, Debug)]
struct ListedBeat {
    us: i64,
    bpm100: i32,
    number: u8,
}

impl BeatList {
    /// Double or halve the tempo and the beats until the tempo lies in `min..=max` (hundredths
    /// of a BPM); a tempo without an octave in the range stays below it. `end` is the end of
    /// the track in microseconds.
    fn fold(&mut self, min: i32, max: i32, end: i64) {
        if self.beats.is_empty() || self.bpm100 <= 0 {
            return;
        }
        while self.bpm100 < min && 2 * self.bpm100 <= max {
            self.rescale(true, end);
            self.bpm100 *= 2;
        }
        while self.bpm100 > max {
            self.rescale(false, end);
            self.bpm100 /= 2;
        }
    }

    /// Add a beat halfway to each next one, or keep every other beat; then add one beat at
    /// either end where there is room, and count the bars anew from the first beat's number.
    fn rescale(&mut self, double: bool, end: i64) {
        let list = &self.beats;
        let mut first: u8 = match (double, list[0].number) {
            (true, 2 | 4) => 3,
            (false, 2 | 3) => 4,
            _ => 1,
        };
        let mut points: Vec<(i64, i32)> = Vec::with_capacity(2 * list.len() + 2);
        for i in (0..list.len()).step_by(if double { 1 } else { 2 }) {
            let ListedBeat { us, bpm100, .. } = list[i];
            if !double {
                points.push((us, bpm100 / 2));
                continue;
            }
            let gap = if i + 1 < list.len() {
                list[i + 1].us - us
            } else if i > 0 {
                us - list[i - 1].us
            } else {
                end - us
            };
            points.push((us, bpm100 * 2));
            // A single last beat at the very end has no room for a second point.
            if gap >= 2 {
                points.push((us + gap / 2, bpm100 * 2));
            }
        }
        while points.last().is_some_and(|&(us, _)| us > end) {
            points.pop();
        }
        if let [head, second, ..] = points[..] {
            let before = 2 * head.0 - second.0;
            let (tail, previous) = (points[points.len() - 1], points[points.len() - 2]);
            let after = 2 * tail.0 - previous.0;
            if (0..head.0).contains(&before) {
                points.insert(0, (before, head.1));
                first = (first + 2) % 4 + 1;
            }
            if after > tail.0 && after <= end {
                points.push((after, tail.1));
            }
        }
        self.beats = points
            .into_iter()
            .enumerate()
            .map(|(i, (us, bpm100))| ListedBeat {
                us,
                bpm100,
                number: bar_number(first, i),
            })
            .collect();
    }
}

/// The place in a bar of four of the beat `i` beats after one numbered `first`.
fn bar_number(first: u8, i: usize) -> u8 {
    ((first as usize - 1 + i) % 4 + 1) as u8
}

/// A sample position in whole microseconds.
fn microseconds(pos: i32, sr: u32) -> i64 {
    1_000_000 * i64::from(pos) / i64::from(sr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    const FIRST_BEAT: f64 = 0.25;
    /// Seconds between beats at 124 BPM.
    const PERIOD: f64 = 60.0 / 124.0;

    /// Kick on every beat, noise snare on two and four, a bass note on one, at 124 BPM: from
    /// 0.25 s on, but a tenth as loud up to `loud_from` seconds.
    fn four_on_the_floor(sr: u32, channels: usize, loud_from: f64, seconds: f64) -> Array2<Float> {
        let rate = f64::from(sr);
        let n = (seconds * rate) as usize;
        let mut noise = 0x9E37_79B9_u32;
        let mono: Vec<Float> = (0..n)
            .map(|i| {
                noise ^= noise << 13;
                noise ^= noise >> 17;
                noise ^= noise << 5;
                let position = (i as f64 / rate - FIRST_BEAT) / PERIOD;
                if position < 0.0 {
                    return 0.0;
                }
                let (beat, since) = (position as usize % 4, position.fract() * PERIOD);
                let tone = |hz: f64| (std::f64::consts::TAU * hz * since).sin();
                let kick = 0.6 * (-since * 30.0).exp() * tone(55.0);
                let bass = if beat == 0 {
                    0.25 * (-since * 6.0).exp() * tone(82.0)
                } else {
                    0.0
                };
                let hiss = f64::from(noise) / f64::from(u32::MAX) - 0.5;
                let snare = if beat % 2 == 1 {
                    0.4 * (-since * 40.0).exp() * hiss
                } else {
                    0.0
                };
                let level = if i as f64 / rate < loud_from {
                    0.1
                } else {
                    1.0
                };
                (level * (kick + bass + snare)) as Float
            })
            .collect();
        Array2::from_shape_fn((channels, n), |(_, i)| mono[i])
    }

    /// The largest distance in seconds from a beat of the grid to a kick.
    fn worst_miss(grid: &Grid) -> f64 {
        let miss = |beat: &GridBeat| {
            let position = (beat.time - FIRST_BEAT) / PERIOD;
            ((position - position.round()) * PERIOD).abs()
        };
        grid.beats.iter().map(miss).fold(0.0, f64::max)
    }

    // The kick says that the beats are right; the exact values pin the ported arithmetic.
    // The network's own beats (a changing tempo) lie on its frames of about 10 ms.
    #[test]
    fn every_mode_lays_the_beats_on_the_kick() {
        for (mode, sr, channels, bpm, first, last) in [
            (GridMode::Normal, 44100, 2, 124.04, 0.257596, 23.959546),
            (GridMode::Normal, 22050, 1, 124.06, 0.261859, 23.959909),
            (GridMode::Normal, 96000, 3, 123.99, 0.249583, 23.960666),
            (GridMode::Dynamic, 48000, 2, 124.0, 0.2475, 23.940416),
            (
                GridMode::HighPrecision,
                44100,
                2,
                123.99,
                0.248979,
                23.960634,
            ),
            (GridMode::HighPrecisionDynamic, 44100, 2, 125.0, 0.24, 23.95),
            (GridMode::HighPrecisionAuto, 48000, 1, 123.2, 0.239, 23.961),
        ] {
            let audio = four_on_the_floor(sr, channels, 0.0, 24.0);
            let grid = beat_grid(audio.view(), sr, mode, None).unwrap().unwrap();
            let what = format!("{mode:?} at {sr} Hz");
            assert!(
                worst_miss(&grid) < 0.02,
                "{what}: {:.3} s",
                worst_miss(&grid)
            );
            assert_eq!((grid.bpm, grid.beats.len()), (bpm, 50), "{what}");
            let ends = [grid.beats[0].time, grid.beats[49].time];
            assert!(
                (ends[0] - first).abs() < 1e-5,
                "{what}: starts at {}",
                ends[0]
            );
            assert!((ends[1] - last).abs() < 1e-5, "{what}: ends at {}", ends[1]);
        }
    }

    #[test]
    fn a_short_track_with_a_long_intro_keeps_the_beat() {
        // The network's minute has to start before the first loud beat, or it would run
        // past the end of the track.
        let audio = four_on_the_floor(44100, 2, 20.3, 66.0);
        let grid = beat_grid(audio.view(), 44100, GridMode::HighPrecision, None);
        let miss = worst_miss(&grid.unwrap().unwrap());
        assert!(miss < 0.02, "{miss:.3} s off the kick");
    }

    #[test]
    fn silence_has_no_beats() {
        let silence = Array2::<Float>::zeros((2, 44100 * 12));
        for mode in [
            GridMode::Normal,
            GridMode::HighPrecision,
            GridMode::HighPrecisionDynamic,
        ] {
            let grid = beat_grid(silence.view(), 44100, mode, None)
                .unwrap()
                .unwrap();
            assert!(grid.beats.is_empty(), "{mode:?}");
        }
    }

    #[test]
    fn a_rate_the_converter_refuses_is_an_error() {
        let audio = Array2::<Float>::zeros((1, 4000));
        let result = beat_grid(audio.view(), 4000, GridMode::Normal, None);
        assert!(matches!(
            result,
            Err(SonaraError::InvalidParameter { param: "sr", .. })
        ));
    }

    fn list(bpm100: i32, beats: &[(i64, u8)]) -> BeatList {
        let beats = beats
            .iter()
            .map(|&(us, number)| ListedBeat { us, bpm100, number })
            .collect();
        BeatList { bpm100, beats }
    }

    fn places(list: &BeatList) -> Vec<(i64, u8)> {
        list.beats.iter().map(|b| (b.us, b.number)).collect()
    }

    #[test]
    fn folding_doubles_and_halves_the_beats_with_the_tempo() {
        // 60 BPM into 100-200: a beat halfway, and one more on the free second at the end.
        let mut slow = list(6000, &[(500_000, 1), (1_500_000, 2), (2_500_000, 3)]);
        slow.fold(10_000, 20_000, 3_500_000);
        assert_eq!(slow.bpm100, 12_000);
        assert_eq!(
            places(&slow),
            [
                (0, 4),
                (500_000, 1),
                (1_000_000, 2),
                (1_500_000, 3),
                (2_000_000, 4)
            ]
            .into_iter()
            .chain([(2_500_000, 1), (3_000_000, 2), (3_500_000, 3)])
            .collect::<Vec<_>>()
        );
        // 200 BPM into 70-180: every other beat stays.
        let mut fast = list(20_000, &[(0, 1), (300_000, 2), (600_000, 3), (900_000, 4)]);
        fast.fold(7_000, 18_000, 1_000_000);
        assert_eq!(
            (fast.bpm100, places(&fast)),
            (10_000, vec![(0, 1), (600_000, 2)])
        );
    }
}
