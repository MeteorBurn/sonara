//! Mean power of three frequency bands and of the percussive sound in every bar of the grid
//! (the `bar_levels` feature).

use std::ops::Range;

use crate::analyze::pipeline::N_FFT;
use crate::beatgrid::median;
use crate::types::Float;

/// Hz, where the low band starts: Essentia's low `EnergyBand`.
const LOW_MIN_HZ: Float = 20.0;
/// Hz, low from mid: Kim, Yang & Nam (NIME 2021; DAFx 2022, 4.1), Xone:96 mixer manual.
const LOW_MID_HZ: Float = 180.0;
/// Hz, mid from high: the same sources.
const MID_HIGH_HZ: Float = 3000.0;
/// Σ|X|² of a one-sided spectrum to mean square: Parseval, with Σw² = 3N/8 of the Hann window.
pub(crate) const POWER_SCALE: f64 = 16.0 / (3.0 * (N_FFT * N_FFT) as f64);
/// Mean square of the -100 dB floor: a project choice, no source sets one for a band level.
/// The same number guards the logarithm in librosa (`amin`) and Essentia (silence cutoff).
pub(crate) const POWER_FLOOR: f64 = 1e-10;

/// The bins of the low, mid and high band by centre frequency; the high band runs to the
/// last bin.
pub(crate) fn band_bins(freqs: &[Float]) -> [Range<usize>; 3] {
    let from = |hz: Float| freqs.partition_point(|&f| f < hz);
    let (low, mid, high) = (from(LOW_MIN_HZ), from(LOW_MID_HZ), from(MID_HIGH_HZ));
    [low..mid, mid..high, high..freqs.len()]
}

/// Σ|X|² of each band in one frame.
pub(crate) fn frame_band_power(power: &[Float], bins: &[Range<usize>; 3]) -> [f64; 3] {
    bins.clone()
        .map(|band| power[band].iter().map(|&p| f64::from(p)).sum())
}

/// The frames of the bars that start at `downbeats`, cut at the end of the track. The last bar
/// has the median length of the others, a project choice, or `single_bar_frames` when it is the
/// only one.
pub(crate) fn bar_frames(
    downbeats: &[usize],
    n_frames: usize,
    single_bar_frames: f64,
) -> Vec<Range<usize>> {
    let lengths: Vec<Float> = downbeats
        .windows(2)
        .map(|bar| (bar[1] - bar[0]) as Float)
        .collect();
    let usual = if lengths.is_empty() {
        single_bar_frames
    } else {
        f64::from(median(&lengths))
    };
    downbeats
        .iter()
        .enumerate()
        .map(|(i, &start)| {
            let end = start.saturating_add(usual.round() as usize);
            let next = downbeats.get(i + 1).copied().unwrap_or(end);
            // A downbeat can lie past the last frame.
            start.min(n_frames)..next.min(n_frames)
        })
        .collect()
}

/// Low, mid, high and percussive level in dB of the bars of [`bar_frames`], from the
/// Σ|X|² of every frame. Power is averaged before the one logarithm: ITU-R BS.1770-4,
/// Annex 1; Elowsson & Friberg 2017, 2.2. `None` without a downbeat.
pub(crate) fn bar_levels(
    band_power: &[[f64; 3]],
    percussive_power: &[f64],
    downbeats: &[usize],
    single_bar_frames: f64,
) -> Option<[Vec<Float>; 4]> {
    if downbeats.is_empty() {
        return None;
    }
    let mut levels: [Vec<Float>; 4] = Default::default();
    for bar in bar_frames(downbeats, band_power.len(), single_bar_frames) {
        let mut sums = [0.0_f64; 4];
        for (&[low, mid, high], &percussive) in
            band_power[bar.clone()].iter().zip(&percussive_power[bar.clone()])
        {
            for (sum, p) in sums.iter_mut().zip([low, mid, high, percussive]) {
                *sum += p;
            }
        }
        let frames = bar.len().max(1) as f64;
        for (level, sum) in levels.iter_mut().zip(sums) {
            let mean_square = POWER_SCALE * sum / frames;
            level.push((10.0 * mean_square.max(POWER_FLOOR).log10()) as Float);
        }
    }
    Some(levels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::frame_pass::frame_pass;
    use crate::analyze::pipeline::{FRAME_CHUNK, HOP_LENGTH, N_BINS, N_MELS};
    use crate::analyze::tables::analysis_tables;
    use crate::analyze::test_support::{feature_config, wave, SR};

    /// Σ|X|² of a mean square of 1 (0 dB) in one frame of 2048 samples.
    const FULL: f64 = 786_432.0;

    /// Ten seconds of `x(t)`.
    fn signal(x: impl Fn(f64) -> f64) -> Vec<Float> {
        (0..10 * SR as usize)
            .map(|i| x(i as f64 / f64::from(SR)) as Float)
            .collect()
    }

    /// The levels of three bars of 86 frames (two seconds), away from the ends of `y`.
    fn levels(y: &[Float]) -> [Vec<Float>; 4] {
        let pad = vec![0.0; N_FFT / 2];
        let padded = [&pad[..], y, &pad[..]].concat();
        let tables = analysis_tables(SR, SR as Float, N_FFT, N_MELS, N_BINS);
        let config = feature_config(&["bar_levels"]);
        let pass = frame_pass(&padded, SR, &tables, &config, false, FRAME_CHUNK);
        assert_eq!(pass.band_power.len(), pass.n_frames);
        assert_eq!(pass.percussive_power.len(), pass.n_frames);
        bar_levels(&pass.band_power, &pass.percussive_power, &[86, 172, 258], 0.0).unwrap()
    }

    #[test]
    fn band_edges_are_half_open_on_the_bin_centres() {
        let freqs = |sr: Float| (0..N_BINS).map(|k| k as Float * sr / 2048.0).collect::<Vec<_>>();
        assert_eq!(band_bins(&freqs(22050.0)), [2..17, 17..279, 279..1025]);
        // Bin 128 lies at 3000 Hz exactly.
        assert_eq!(band_bins(&freqs(48000.0)), [1..8, 8..128, 128..1025]);
    }

    #[test]
    fn a_held_tone_reads_its_mean_square_in_its_own_band() {
        for (band, freq) in [100.0, 1000.0, 5000.0].into_iter().enumerate() {
            let full = levels(&signal(|t| wave(freq, t)));
            let half = levels(&signal(|t| 0.5 * wave(freq, t)));
            for bar in 0..3 {
                let own = full[band][bar];
                assert!((own + 3.01).abs() < 0.1, "{freq} Hz: {own}");
                for other in (0..3).filter(|&other| other != band) {
                    assert!(full[other][bar] <= own - 40.0, "{freq} Hz, band {other}");
                }
                assert!(full[3][bar] <= own - 20.0, "{freq} Hz: {}", full[3][bar]);
                for (f, h) in full.iter().zip(&half).filter(|(_, h)| h[bar] > -100.0) {
                    let fall = f[bar] - h[bar];
                    assert!((fall - 6.02).abs() < 0.01, "{freq} Hz: {fall}");
                }
            }
        }
    }

    #[test]
    fn clicks_are_percussive_and_silence_is_the_floor() {
        let mut y = signal(|_| 0.0);
        assert_eq!(levels(&y), [[-100.0; 3]; 4].map(Vec::from));
        // At 22050 Hz a constant offset stays below the low band.
        assert_eq!(levels(&signal(|_| 0.5)), [[-100.0; 3]; 4].map(Vec::from));

        // Every half second, so a bar of 86 frames holds four.
        for click in (SR as usize / 4..y.len()).step_by(SR as usize / 2) {
            y[click] = 1.0;
        }
        let whole = 10.0 * (4.0 / (86.0 * HOP_LENGTH as Float)).log10();
        for level in &levels(&y)[3] {
            assert!((level - whole).abs() < 1.0, "{level} against {whole}");
        }
    }

    #[test]
    fn every_downbeat_gets_the_frames_of_its_own_bar() {
        // `loud` frames at 0 dB in every series, then frames 60 dB louder.
        let run = |loud: usize, n_frames: usize, downbeats: &[usize], single: f64| {
            let power = |t: usize| if t < loud { FULL } else { 1e6 * FULL };
            let bands: Vec<[f64; 3]> = (0..n_frames).map(|t| [power(t); 3]).collect();
            let percussive: Vec<f64> = bands.iter().map(|b| b[0]).collect();
            let levels = bar_levels(&bands, &percussive, downbeats, single)?;
            assert!(levels.iter().all(|level| level == &levels[0]));
            Some(levels[0].clone())
        };
        // The last bar has the median length, 10 of 10, 12 and 10, or ends with the audio.
        let bars = [0, 10, 22, 32];
        assert_eq!(run(42, 100, &bars, 0.0), Some(vec![0.0; 4]));
        assert!(run(41, 100, &bars, 0.0).unwrap()[3] > 40.0);
        assert_eq!(run(35, 35, &bars, 0.0), Some(vec![0.0; 4]));
        // A single bar takes the length it is given.
        assert_eq!(run(25, 100, &[5], 19.6), Some(vec![0.0]));
        assert!(run(24, 100, &[5], 19.6).unwrap()[0] > 40.0);
        // No frames, no sound; no downbeat, no level.
        assert_eq!(run(10, 10, &[0, 10], 0.0), Some(vec![0.0, -100.0]));
        assert_eq!(run(10, 10, &[0, 10, 21], 0.0), Some(vec![0.0, -100.0, -100.0]));
        assert_eq!(run(10, 10, &[], 10.0), None);

        // Power is averaged, not decibels: sound over half the bar is 3 dB down.
        let bands: Vec<[f64; 3]> = (0..10).map(|t| [if t < 5 { 0.0 } else { FULL }; 3]).collect();
        let half = bar_levels(&bands, &[0.0; 10], &[0], 10.0).unwrap();
        assert!((half[0][0] + 3.01).abs() < 0.01, "{}", half[0][0]);
    }
}
