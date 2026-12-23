//! Rekordbox's high precision analysis: madmom's downbeat network on top of the older analyser.
//!
//! 1. [`tempo`] finds a tempo, its beats, and whether the tempo changes.
//! 2. The [`network`] hears one minute from where the track gets loud, or the whole track in
//!    pieces where the tempo changes ([`pieces`]); [`dbn`] turns it into beats and bars of
//!    four between 70 and 180 BPM.
//! 3. [`focus`] lays a grid at the older analyser's tempo through those beats and over the
//!    whole track, [`refine`] fits it to the attacks and [`vote`] chooses beat one. Where the
//!    tempo changes, [`varied`] repairs the network's beats instead.

mod dbn;
mod focus;
mod network;
mod pieces;
mod refine;
mod tempo;
mod varied;
mod varied_class;
mod vote;

use dbn::Dbn;
use network::Network;
use refine::Envelopes;

use super::{microseconds, BeatInfo, BeatList, ListedBeat};
use crate::analyze::GridMode;
use crate::error::{Result, SonaraError};

/// Why the analysis ends without a grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stop {
    /// Too few beats to work from.
    NoBeats,
    /// The original reads outside its beat list here.
    OutOfRange,
}

/// The beats of `samples`, interleaved stereo at 44.1 or 48 kHz. `heard` is what every stage
/// but the network gets: the same without the last frame. Also returns whether the grid
/// follows a tempo that changes.
pub(super) fn analyze(
    samples: &[f32],
    heard: &[f32],
    sr: u32,
    mode: GridMode,
) -> Result<(BeatList, bool)> {
    let rate = sr as i32;
    let envelopes = Envelopes::new(rate, heard);
    let always_varied = mode == GridMode::HighPrecisionDynamic;
    let low = (!always_varied).then_some(envelopes.low.as_slice());
    let Some(older) = tempo::analyze(heard, sr, low) else {
        return Ok((BeatList::default(), always_varied));
    };
    let varied = always_varied || (mode == GridMode::HighPrecisionAuto && older.varied);
    let offset = loud_start(&envelopes, rate, &older);
    let (beats, offset) = network_beats(samples, sr, offset, varied);
    let input = focus::FocusInput {
        sr: rate,
        total: (heard.len() / 2) as i32,
        offset,
        varied,
        older_bpm100: older.bpm.mul_add(100.0, 0.5) as i32,
        network: &beats,
        network_bpm100: dbn::median_bpm100(&beats),
    };
    let list = match focus::analyze(&envelopes, &input) {
        Ok(found) => BeatList {
            bpm100: found.bpm100,
            beats: found
                .beats
                .iter()
                .map(|b| ListedBeat {
                    us: microseconds(b.pos, sr),
                    bpm100: super::normal::interval_bpm100(b.interval),
                    number: b.num.clamp(1, 4) as u8,
                })
                .collect(),
        },
        Err(Stop::NoBeats) => BeatList::default(),
        Err(Stop::OutOfRange) => {
            let reason = "high precision grid: the beat list ran out".into();
            return Err(SonaraError::Numerical(reason));
        }
    };
    Ok((list, varied))
}

/// The network's beats and the frame they count from: of one minute from `offset`, or from
/// earlier where the track ends before the minute does; of the whole track where the tempo
/// changes.
///
/// The port counts them from `offset` even where the minute starts earlier, which puts the
/// grid of a short track with a long quiet intro off the beat.
fn network_beats(samples: &[f32], sr: u32, offset: i32, varied: bool) -> (Vec<dbn::ListBeat>, i32) {
    let last = (samples.len() / 2).saturating_sub(1);
    let dbn = Dbn::shared();
    let (mut beats, start, len) = if varied {
        (
            pieces::network_beats(Network::varied_tempo(), dbn, samples, sr, last),
            0,
            last,
        )
    } else {
        let len = last.min(60 * sr as usize);
        let start = (offset as usize).min(last - len);
        let activations = Network::constant_tempo().activations(&mono(samples, start, len));
        (dbn.track(&activations), start, len)
    };
    scale_times(&mut beats, sr as i32);
    if varied {
        pieces::seam_repair(&mut beats, len as i64, sr as i32);
    }
    let list = dbn::get_beat_list(&beats, len as i64, sr as i32, 4);
    (list, start as i32)
}

/// The mean of both channels over `len` frames from `start`.
fn mono(samples: &[f32], start: usize, len: usize) -> Vec<f32> {
    samples[2 * start..2 * (start + len)]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|s| (s[1] + s[0]) * 0.5)
        .collect()
}

/// Where the 60 s window of the network starts.
///
/// Integrates the low band over half a beat at every beat of the older analysis, normalises,
/// and finds the first loud section (thresholds 0.2 / 0.4 / 0.15 on the integrals and their
/// differences); the offset is 4 beats before it, at `sr * 60 * (index - 4) / bpm` samples.
fn loud_start(env: &Envelopes, sr: i32, older: &tempo::Older) -> i32 {
    let n = older.beats.len();
    if n == 0 {
        return 0;
    }
    let bpm = older.bpm;
    let mut v19 = vec![0f64; n];
    let mut v20 = vec![0f64; n];
    let v21 = n - 1;
    let mut v22 = 0f64;
    if n >= 2 {
        for i in 0..v21 {
            let mut x = env.calc_low_integ(bpm, older.beats[i].pos);
            if i != 0 && x < 0.0 {
                x = v19[i - 1];
            }
            v19[i] = x;
        }
        for &x in &v19[..v21] {
            v22 = v22.max(x);
        }
    }
    let mut v42: i64 = -1;
    let mut v68: i64;
    'done: {
        if v22.abs() > 2.22044605e-16 {
            if n <= 1 {
                v20[0] = 0.0;
                v68 = v42;
                break 'done;
            }
            let inv = 1.0 / v22;
            for x in v19[..v21].iter_mut() {
                *x *= inv;
            }
        }
        v20[0] = 0.0;
        if n < 3 {
            v68 = -1;
            break 'done;
        }
        for k in 1..v21 {
            v20[k] = v19[k] - v19[k - 1];
        }
        let g = |v: &Vec<f64>, k: usize| v.get(k).copied().unwrap_or(0.0);
        let mut v64 = false;
        let mut v65 = 0i64;
        let mut v66 = 0i64;
        v68 = -1;
        let mut v63 = 0usize;
        loop {
            let i = v63;
            // labels of the original: 39 (quiet: reset), 40 (next), 52 (loud), 64, 65, 69
            enum Next {
                L39,
                L40,
                L52,
                L64,
                L65,
                L69,
                L76,
            }
            let mut next;
            if v63 != 0 {
                let v69 = g(&v19, i);
                if !v64 {
                    if v69 <= 0.2 {
                        v64 = false;
                        next = Next::L64;
                    } else if g(&v20, i) <= 0.15 {
                        v64 = false;
                        next = if g(&v19, i) >= 0.2 {
                            Next::L69
                        } else {
                            Next::L65
                        };
                    } else {
                        if v65 > 32 || v68 < 0 {
                            v42 = v63 as i64;
                        }
                        v65 = 0;
                        v68 = v63 as i64;
                        next = if v66 > 11 { Next::L76 } else { Next::L52 };
                    }
                } else if v69 <= 0.4
                    && (v69 <= 0.2 || g(&v19, i + 1) <= 0.2 || g(&v19, i + 2) <= 0.2)
                {
                    v64 = true;
                    next = if g(&v19, i) >= 0.2 {
                        Next::L69
                    } else {
                        Next::L65
                    };
                } else {
                    next = if v66 > 11 { Next::L76 } else { Next::L52 };
                }
            } else if g(&v19, 0) <= 0.4 {
                next = Next::L64;
            } else {
                v68 = 0;
                v42 = 0;
                next = if v66 > 11 { Next::L76 } else { Next::L52 };
            }
            loop {
                match next {
                    Next::L64 => {
                        next = if g(&v19, i) >= 0.2 {
                            Next::L69
                        } else {
                            Next::L65
                        }
                    }
                    Next::L52 => {
                        v66 += 1;
                        v64 = true;
                        next = if g(&v19, i) < 0.2 {
                            Next::L65
                        } else {
                            Next::L69
                        };
                    }
                    Next::L65 => {
                        next = if g(&v19, i + 1) < 0.2 && g(&v19, i + 2) < 0.2 {
                            Next::L39
                        } else {
                            Next::L69
                        }
                    }
                    Next::L69 => {
                        next = if g(&v20, i) < -0.4 && g(&v20, i + 1) < 0.2 && g(&v20, i + 2) < 0.2
                        {
                            Next::L39
                        } else {
                            Next::L40
                        }
                    }
                    Next::L39 => {
                        v66 = 0;
                        v64 = false;
                        v65 += 1;
                        next = Next::L40;
                    }
                    Next::L40 | Next::L76 => break,
                }
            }
            if matches!(next, Next::L76) {
                break 'done;
            }
            v63 += 1;
            if n - 2 == v63 {
                break;
            }
        }
        if v66 <= 12 {
            v68 = v42;
        }
    }
    let v71 = v68.max(0);
    let v72 = (sr as f64 * 60.0 * (v71 - 4) as f64 / bpm as f64) as i32;
    v72.max(0)
}

/// Times of the network's beats at other rates than 44.1 kHz: rekordbox scales them by
/// 44100 / sr, the vectorised part as `t * (44100 / sr)`, the last 1-4 values as
/// `(t * 44100) * (1 / sr)`.
fn scale_times(beats: &mut [(f32, i32)], sr: i32) {
    if sr == 44100 || beats.is_empty() {
        return;
    }
    let n = beats.len();
    let v80 = sr as f32;
    let tail = if n > 4 {
        let r = n & 3;
        if r == 0 {
            4
        } else {
            r
        }
    } else {
        n
    };
    let k = 44100.0f32 / v80;
    let inv = 1.0f32 / v80;
    for (i, b) in beats.iter_mut().enumerate() {
        if i < n - tail {
            b.0 *= k;
        } else {
            b.0 = (b.0 * 44100.0) * inv;
        }
    }
}
