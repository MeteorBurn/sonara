//! Tuning: one frame's vote on the deviation from A4 = 440 Hz (the `tuning` feature).

use crate::types::Float;

// ---- Tuning (deviation from A4 = 440 Hz), per-frame math in f64 ----

/// Mean resultant length below which `tuning_offset_cents` abstains.
///
/// Fitted, not from the literature: Dressler & Streich give the confidence and no bar for it.
/// Picked from 0.03, 0.05, 0.08, 0.10 and 0.12 on 60 whole tracks of the owner's collection by how
/// far the offsets of a track's two halves agree: at 0.08, 47 tracks keep an offset and the halves
/// differ by 1.3 cents in the median, 8.1 at most; at 0.05 the worst case is 13.8, at 0.03 it is 32.9.
/// Checked afterwards on 20 other tracks of the collection and 15 FMA clips of other genres.
const TUNING_MIN_CONFIDENCE: Float = 0.08;
/// With few voting frames the bar is `TUNING_SHORT_BAR / √frames` instead:
/// noise reads about 0.4/√frames, so under ~3 s it would clear the fixed bar
/// (20 % of 1 s clips, none of 300 at this factor). Above 352 frames (~8 s)
/// the fixed bar is the higher one.
const TUNING_SHORT_BAR: f64 = 1.5;
/// Strongest spectral peaks per frame that vote on the tuning.
const TUNING_PEAKS: usize = 10;
/// Peaks at or below this fraction of the frame's strongest bin (−80 dB) are
/// FFT round-off, not partials: a signal with nothing in the band must abstain.
const TUNING_REL_FLOOR: Float = 1e-4;

/// Precomputed bin range `[lo_bin, hi_bin)` within `1..n_bins-1` whose bin
/// centre `i * sr / n_fft` falls in `150.0..=5000.0` Hz.
pub(crate) fn tuning_bin_range(sr: u32, n_fft: usize, n_bins: usize) -> (usize, usize) {
    let bin_hz = sr as f64 / n_fft as f64;
    let limit = n_bins.saturating_sub(1);
    let mut lo = limit;
    let mut hi = 1;
    for i in 1..limit {
        if (150.0..=5000.0).contains(&(i as f64 * bin_hz)) {
            if lo == limit {
                lo = i;
            }
            hi = i + 1;
        }
    }
    if lo < hi {
        (lo, hi)
    } else {
        (1, 1)
    }
}

/// One frame's tuning vote `[re, im, wsum]` (Dressler & Streich, ISMIR 2007):
/// the 10 strongest strict local maxima of `mag` with bin centre in
/// 150–5000 Hz (on a tie the lower bin; peaks at or below −80 dB of the
/// frame's strongest bin are skipped), each refined by a parabola on ln|X|
/// and added as the unit vector at angle 2π·frac(12·log2(f/440)) with weight
/// sqrt|X_i|. Deliberately separate from the linear-magnitude peak
/// interpolation HPCP, dissonance and irregularity share.
pub(crate) fn tuning_frame(
    mag: &[Float],
    sr: u32,
    n_fft: usize,
    bin_range: (usize, usize),
    peaks: &mut Vec<usize>,
) -> [f64; 3] {
    const TINY: f64 = 1e-30;
    let bin_hz = sr as f64 / n_fft as f64;
    let floor = mag.iter().copied().fold(0.0, Float::max) * TUNING_REL_FLOOR;
    let (lo_bin, hi_bin) = bin_range;
    peaks.clear();
    for i in lo_bin..hi_bin {
        let m = mag[i];
        if m > floor && m > mag[i - 1] && m > mag[i + 1] {
            peaks.push(i);
        }
    }
    // Strongest first, the lower bin on a tie: a total order, so selecting the
    // top 10 before sorting them gives the same peaks in the same order.
    let strongest = |a: &usize, b: &usize| mag[*b].total_cmp(&mag[*a]).then(a.cmp(b));
    if peaks.len() > TUNING_PEAKS {
        peaks.select_nth_unstable_by(TUNING_PEAKS - 1, strongest);
        peaks.truncate(TUNING_PEAKS);
    }
    peaks.sort_unstable_by(strongest);
    let mut sums = [0.0_f64; 3];
    for &i in peaks.iter() {
        let la = (mag[i - 1] as f64).max(TINY).ln();
        let lb = (mag[i] as f64).ln();
        let lg = (mag[i + 1] as f64).max(TINY).ln();
        let den = la - 2.0 * lb + lg;
        // Negative at a strict maximum; only a peak below TINY (both
        // neighbours clamped) fails that, and it keeps its bin centre.
        let p = if den < 0.0 {
            0.5 * (la - lg) / den
        } else {
            0.0
        };
        let semitones = 12.0 * ((i as f64 + p) * bin_hz / 440.0).log2();
        let theta = std::f64::consts::TAU * (semitones - semitones.floor());
        let w = (mag[i] as f64).sqrt();
        sums[0] += w * theta.cos();
        sums[1] += w * theta.sin();
        sums[2] += w;
    }
    sums
}

/// Tuning: circular mean of the frame votes. The confidence is reported
/// whenever the feature ran; the offset abstains below the threshold.
pub(crate) fn tuning_summary(
    wants_tuning: bool,
    tuning_sum: [f64; 3],
    tuning_frames: usize,
) -> (Option<Float>, Option<Float>) {
    let tuning_confidence = wants_tuning.then(|| {
        let [re, im, wsum] = tuning_sum;
        if wsum > 0.0 {
            ((re * re + im * im).sqrt() / wsum) as Float
        } else {
            0.0
        }
    });
    // No voting frame gives an infinite bar: nothing to report.
    let tuning_bar =
        TUNING_MIN_CONFIDENCE.max((TUNING_SHORT_BAR / (tuning_frames as f64).sqrt()) as Float);
    let tuning_offset_cents = tuning_confidence
        .filter(|&confidence| confidence >= tuning_bar)
        .map(|_| {
            let [re, im, _] = tuning_sum;
            let cents = (100.0 * im.atan2(re) / std::f64::consts::TAU) as Float;
            // +50 (atan2 = π, or an f32 round-up) is the same grid as −50.
            if cents >= 50.0 {
                -50.0
            } else {
                cents
            }
        });
    (tuning_confidence, tuning_offset_cents)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analyze::augment::merge_feature_fields;
    use crate::analyze::test_support::*;
    use crate::analyze::*;
    use ndarray::{s, Array1};

    // --- tuning ---

    /// 4 s of sustained harmonic triads (8 harmonics at 1/k per note, MIDI
    /// 52..72), one per second, tuned to A4 = 440·2^(cents/1200).
    fn tuning_chords(cents: f64) -> Array1<Float> {
        const CHORDS: [[i32; 3]; 4] = [[57, 61, 64], [52, 59, 68], [62, 65, 69], [55, 62, 71]];
        let a4 = 440.0 * 2f64.powf(cents / 1200.0);
        Array1::from_shape_fn(22050 * 4, |i| {
            let t = i as f64 / 22050.0;
            let mut v = 0.0;
            for note in CHORDS[(t as usize).min(3)] {
                let f0 = a4 * 2f64.powf((note - 69) as f64 / 12.0);
                for k in 1..=8 {
                    v += (std::f64::consts::TAU * f0 * k as f64 * t).sin() / k as f64;
                }
            }
            (0.1 * v) as Float
        })
    }

    fn tuning_fields(y: &Array1<Float>, config: &AnalysisConfig) -> (Option<Float>, Option<Float>) {
        let r = analyze_signal(y.view(), 22050, config).unwrap();
        (r.tuning_offset_cents, r.tuning_confidence)
    }

    #[test]
    fn test_tuning_presence_follows_requests() {
        let y = tuning_chords(0.0);
        assert_eq!(tuning_fields(&y, &compact()), (None, None));
        let p = tuning_fields(&y, &playlist());
        assert!(p.1.is_some_and(Float::is_finite), "{p:?}");
        assert_eq!(tuning_fields(&y, &feature_config(&["mfcc"])), (None, None));
        // On its own it needs no extended pass and reads the same magnitudes.
        let only = feature_config(&["tuning"]);
        assert!(!only.needs_extended());
        assert_eq!(tuning_fields(&y, &only), p);
    }

    #[test]
    fn test_tuning_recovers_known_detuning() {
        for cents in [20.0, -45.0, 0.0] {
            let (offset, confidence) =
                tuning_fields(&tuning_chords(cents), &feature_config(&["tuning"]));
            let (offset, confidence) = (offset.unwrap(), confidence.unwrap());
            assert!((offset as f64 - cents).abs() < 1.0, "{cents}: {offset}");
            assert!((-50.0..50.0).contains(&offset));
            assert!(confidence > 0.9, "{cents}: {confidence}");
        }
    }

    #[test]
    fn test_tuning_single_sine() {
        let y = sine(440.0 * 2f32.powf(-30.0 / 1200.0), 22050, 3.0);
        let (offset, confidence) = tuning_fields(&y, &feature_config(&["tuning"]));
        assert!((offset.unwrap() + 30.0).abs() < 1.5, "{offset:?}");
        assert!(confidence.unwrap() > 0.9, "{confidence:?}");
    }

    #[test]
    fn test_tuning_abstains_on_noise_and_silence() {
        // Deterministic white noise from a 32-bit LCG.
        let mut state = 12345_u32;
        let noise = Array1::from_shape_fn(22050 * 5, |_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as Float / 8_388_608.0 - 1.0
        });
        let (offset, confidence) = tuning_fields(&noise, &feature_config(&["tuning"]));
        assert!(
            confidence.unwrap() < TUNING_MIN_CONFIDENCE,
            "{confidence:?}"
        );
        assert_eq!(offset, None);

        // A tone below the band leaves only FFT round-off there: no vote, no offset.
        // f64 phase: the f32 phase ramp of `sine` adds −80 dB noise of its own.
        let low = Array1::from_shape_fn(22050 * 3, |i| {
            (std::f64::consts::TAU * 110.0 * i as f64 / 22050.0).sin() as Float
        });
        let (offset, confidence) = tuning_fields(&low, &feature_config(&["tuning"]));
        assert_eq!(offset, None, "{confidence:?}");
        assert!(confidence.unwrap() < TUNING_MIN_CONFIDENCE);

        let z = Array1::<Float>::zeros(22050 * 2);
        assert_eq!(tuning_fields(&z, &playlist()), (None, Some(0.0)));
    }

    #[test]
    fn test_tuning_bar_rises_for_short_signals() {
        // Half a second (22 frames) of noise often reads above the fixed 0.08
        // bar; the 1.5/√frames bar keeps every draw from reporting an offset.
        let config = feature_config(&["tuning"]);
        let mut above_fixed_bar = 0;
        for seed in 1..=12_u32 {
            let mut state = seed.wrapping_mul(2_654_435_761);
            let noise = Array1::from_shape_fn(22050 / 2, |_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as Float / 8_388_608.0 - 1.0
            });
            let (offset, confidence) = tuning_fields(&noise, &config);
            assert_eq!(offset, None, "seed {seed}: {confidence:?}");
            above_fixed_bar += (confidence.unwrap() >= TUNING_MIN_CONFIDENCE) as usize;
        }
        assert!(
            above_fixed_bar > 0,
            "no draw exercised the short-signal bar"
        );
        // A clean chord of the same length still clears it.
        let short = tuning_chords(20.0).slice(s![..22050 / 2]).to_owned();
        let (offset, confidence) = tuning_fields(&short, &config);
        assert!(
            (offset.unwrap() - 20.0).abs() < 1.5,
            "{offset:?} {confidence:?}"
        );
    }

    #[test]
    fn test_tuning_augment_merge_moves_fields() {
        let y = tuning_chords(20.0);
        let mut out = analyze_signal(y.view(), 22050, &compact()).unwrap();
        let fresh = analyze_signal(y.view(), 22050, &playlist()).unwrap();
        merge_feature_fields(&mut out, &fresh, "tuning");
        assert!(out.tuning_offset_cents.is_some() && out.tuning_confidence.is_some());
        assert_eq!(out.tuning_offset_cents, fresh.tuning_offset_cents);
        assert_eq!(out.tuning_confidence, fresh.tuning_confidence);
    }
}
