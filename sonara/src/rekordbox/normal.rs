//! Rekordbox's own beat analyser (`BeatAnalyzer_1_0`), without a network: the Analysis Modes
//! Normal and Dynamic, and the front end the high precision analysis starts from.
//!
//! 1. [`sensor`](super::sensor): band filters, envelopes, peak picking, raw beat candidates.
//! 2. [`info`](super::info): tempo and the coarse grid from the candidates.
//! 3. [`envelope`](super::envelope): the grid's position and bar phase on a 344 Hz envelope.
//! 4. [`adjust`](super::adjust): fine tempo and position (constant tempo only).

use super::adjust::Uba;
use super::envelope::Uem;
use super::info::Bia;
use super::sensor::Sensor;
use super::{microseconds, reader_sample, BeatInfo, BeatList, ListedBeat};

/// The beats of interleaved stereo at 44.1 or 48 kHz; `varied` follows a tempo that changes.
pub(super) fn analyze(samples: &[f32], sr: u32, varied: bool) -> BeatList {
    let mut adjust = (!varied).then(|| Uba::new(sr as i32, (samples.len() / 2) as i32));
    let mut front = Front::new(samples, sr, |pcm| {
        if let Some(adjust) = &mut adjust {
            adjust.put(pcm);
        }
    });
    let mut beats = vec![];
    let mut bpm =
        Bia { sr: sr as i32 }.analyze(&mut front.list, &mut beats, front.total, varied, None);
    front.envelope.analyze(bpm, &mut beats, varied);
    if let Some(adjust) = &mut adjust {
        adjust.analyze(&mut bpm, &mut beats);
    }
    let Some(first) = beats.first() else {
        return BeatList::default();
    };
    let bpm100 = match bpm.mul_add(100.0, 0.5) as i32 {
        0 => interval_bpm100(first.iv),
        listed => listed,
    };
    let listed = |b: &BeatInfo| ListedBeat {
        us: microseconds(b.pos, sr),
        bpm100: match interval_bpm100(b.iv) {
            0 => bpm100,
            tempo => tempo,
        },
        number: b.stat.clamp(1, 4) as u8,
    };
    BeatList {
        bpm100,
        beats: beats.iter().map(listed).collect(),
    }
}

/// Tempo × 100 of a beat interval in ms.
pub(super) fn interval_bpm100(interval: f32) -> i32 {
    (6_000_000.0_f32 / interval + 0.5) as i32
}

/// The beat candidates of a track and its low-band envelope: the stages every analysis shares.
pub(super) struct Front {
    pub list: Vec<BeatInfo>,
    pub envelope: Uem,
    /// Frames of the track.
    pub total: i32,
}

impl Front {
    /// Feeds the track in blocks of 1/75 s; `also` gets every block as interleaved 16-bit stereo.
    pub fn new(samples: &[f32], sr: u32, mut also: impl FnMut(&[i16])) -> Front {
        let total = (samples.len() / 2) as i32;
        let mut sensor = Sensor::new(sr as i32, total);
        let mut envelope = Uem::new(sr as i32, total);
        let mut pcm = Vec::new();
        let mut mono = Vec::new();
        for block in samples.chunks(2 * (sr / 75) as usize) {
            pcm.clear();
            pcm.extend(block.iter().map(|&x| reader_sample(x)));
            mono.clear();
            mono.extend(
                pcm.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|s| (f32::from(s[1]) + f32::from(s[0])) * (1.0 / 65536.0)),
            );
            sensor.put(&mono);
            envelope.put(&pcm);
            also(&pcm);
        }
        Front {
            list: sensor.list,
            envelope,
            total,
        }
    }
}
