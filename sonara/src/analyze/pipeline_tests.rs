//! Tests of the fused pass as a whole: modes, requests and the values computed inside it.

use std::collections::HashSet;
use std::f32::consts::PI;

use super::*;
use crate::analyze::augment::merge_feature_fields;
use crate::analyze::test_support::*;
use crate::analyze::*;

/// Four-on-the-floor kick with offbeat hats at a fixed tempo — a straight
/// pattern whose kick and hat land in different frequency ranges.
fn four_on_the_floor(sr: u32, bpm: Float, bars: usize) -> Array1<Float> {
    let sr_f = sr as Float;
    let beat_sec = 60.0 / bpm;
    let total = ((bars * 4) as Float * beat_sec * sr_f) as usize + sr as usize / 4;
    let mut y = Array1::<Float>::zeros(total);
    let mut lcg = 0x2545_f491_u32;
    for beat in 0..bars * 4 {
        let onset = (beat as Float * beat_sec * sr_f) as usize;
        for k in 0..(0.12 * sr_f) as usize {
            if onset + k >= total {
                break;
            }
            let t = k as Float / sr_f;
            y[onset + k] += (2.0 * PI * 55.0 * t).sin() * (-t / 0.045).exp();
        }
        let offbeat = onset + (0.5 * beat_sec * sr_f) as usize;
        for k in 0..(0.03 * sr_f) as usize {
            if offbeat + k >= total {
                break;
            }
            // Deterministic broadband burst: a fixed LCG, never `rand`.
            lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let t = k as Float / sr_f;
            let sample = (lcg >> 16) as Float / 32_768.0 - 1.0;
            y[offbeat + k] += 0.25 * sample * (-t / 0.006).exp();
        }
    }
    y
}

// Bars are computed in 4/4 whether or not `time_signature` runs in the same
// pass (it always does in Full): the meter detector does not set the bar
// length.
#[test]
fn beat_grid_does_not_follow_the_detected_meter() {
    // An accent on every third beat, so the detector answers "3/4" and a
    // grid that followed it would differ from the 4-beat one.
    let mut y = four_on_the_floor(22050, 128.0, 16);
    let beat = (60.0 / 128.0 * 22050.0) as usize;
    for onset in (0..y.len() - beat).step_by(3 * beat) {
        for k in 0..beat / 4 {
            let t = k as Float / 22050.0;
            y[onset + k] += (2.0 * PI * 110.0 * t).sin() * (-t / 0.045).exp();
        }
    }
    let alone = analyze_signal(y.view(), 22050, &feature_config(&["beatgrid"])).unwrap();
    assert!(alone.downbeats.as_ref().is_some_and(|d| d.len() >= 2));
    for with_meter in [feature_config(&["beatgrid", "time_signature"]), full()] {
        let r = analyze_signal(y.view(), 22050, &with_meter).unwrap();
        assert_eq!(r.time_signature.as_deref(), Some("3/4"));
        assert_eq!(r.downbeats, alone.downbeats);
    }
}

#[test]
fn test_analyze_playlist() {
    let y = sine(440.0, 22050, 2.0);
    let result = analyze_signal(y.view(), 22050, &playlist()).unwrap();
    assert!(result.spectral_bandwidth_mean.unwrap() > 0.0);
    assert!(result.mfcc_mean.unwrap().len() == 13);
    assert!(result.chroma_mean.unwrap().len() == 12);
    assert!(result.energy.unwrap() >= 0.0);
    assert!(result.danceability.unwrap() >= 0.0);
    assert!(result.key.is_some());
    assert!(result.valence.unwrap() >= 0.0);
    assert!(result.acousticness.unwrap() >= 0.0);
}

#[test]
fn test_analyze_accurate_chroma() {
    let y = sine(440.0, 22050, 2.0);
    let result = analyze_signal(y.view(), 22050, &playlist()).unwrap();
    // Chroma should map A440 to bin 9
    let chroma = result.chroma_mean.unwrap();
    assert_eq!(chroma.len(), 12);
    let max_bin = chroma
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    assert_eq!(
        max_bin, 9,
        "A440 should map to chroma bin 9 (A), got {}",
        max_bin
    );
}

/// THE regression test for the chroma sr-bias bug: without the librosa
/// octave-domain weighting in `filters::chroma`, the >11 kHz broadband band
/// floods chroma at 44.1k/48k and real-music tonality collapses (e.g. every
/// track reads as F major). A C-major progression must yield chroma top-3
/// {C,E,G} == bins {0,4,7} and key "C major" at every sample rate.
#[test]
fn test_chroma_key_multirate_c_major() {
    for &sr in &[22050u32, 44100, 48000] {
        let y = c_major_progression(sr, 3);
        let r = analyze_signal(y.view(), sr, &feature_config(&["key", "chroma"])).unwrap();

        let chroma = r.chroma_mean.clone().expect("chroma_mean populated");
        let mut idx: Vec<usize> = (0..12).collect();
        idx.sort_by(|&a, &b| chroma[b].partial_cmp(&chroma[a]).unwrap());
        let top3: HashSet<usize> = idx[..3].iter().copied().collect();
        let expected: HashSet<usize> = [0usize, 4, 7].into_iter().collect();
        assert_eq!(
            top3, expected,
            "sr={sr}: chroma top-3 should be C/E/G bins {{0,4,7}}, got {top3:?} (chroma={chroma:?})"
        );

        assert_eq!(
            r.key.clone().unwrap(),
            "C major",
            "sr={sr}: key should be C major, got {:?}",
            r.key
        );
    }
}

/// Single-sine invariance: a 440 Hz tone maps to chroma bin 9 (A) at every
/// supported sample rate — the octave weighting must not shift a pure tone.
#[test]
fn test_chroma_single_sine_invariance_multirate() {
    for &sr in &[22050u32, 44100, 48000] {
        let y = sine(440.0, sr, 2.0);
        let r = analyze_signal(y.view(), sr, &feature_config(&["chroma"])).unwrap();
        let chroma = r.chroma_mean.expect("chroma_mean populated");
        let max_bin = chroma
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(
            max_bin, 9,
            "sr={sr}: A440 should map to bin 9 (A), got {max_bin}"
        );
    }
}

#[test]
fn test_analyze_custom_features() {
    let y = sine(440.0, 22050, 2.0);
    let config = AnalysisConfig {
        mode: AnalysisMode::Compact,
        features: Some(
            ["energy", "key", "chroma"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        ),
        ..Default::default()
    };
    let result = analyze_signal(y.view(), 22050, &config).unwrap();
    // Requested features should be present
    assert!(result.energy.is_some());
    assert!(result.key.is_some());
    assert!(result.chroma_mean.is_some());
    // Non-requested extended features should be absent
    assert!(result.danceability.is_none());
    assert!(result.acousticness.is_none());
}

#[test]
fn test_analyze_exposes_bpm_candidates() {
    let sr = 22050u32;
    let n = (4.0 * sr as Float) as usize;
    let interval = (60.0 / 120.0 * sr as Float) as usize;
    let mut y = Array1::<Float>::zeros(n);
    let mut pos = 0;
    while pos < n {
        for i in 0..100.min(n - pos) {
            y[pos + i] = (2.0 * PI * 1000.0 * i as Float / sr as Float).sin();
        }
        pos += interval;
    }
    let result = analyze_signal(y.view(), sr, &compact()).unwrap();
    assert!(
        !result.bpm_candidates.is_empty(),
        "expected tempo candidates"
    );
    assert!(result.bpm_candidates.len() <= 5);
    // Candidates are sorted by score descending.
    for w in result.bpm_candidates.windows(2) {
        assert!(
            w[0].1 >= w[1].1,
            "candidates must be sorted by score descending"
        );
    }
    assert!(result.bpm_raw > 30.0 && result.bpm_raw < 320.0);
    // Without a bpm range, the final bpm equals the raw selection.
    assert!((result.bpm - result.bpm_raw).abs() < 1e-6);
}

#[test]
fn test_analyze_click_train() {
    let sr = 22050u32;
    let n = (4.0 * sr as Float) as usize;
    let interval = (60.0 / 120.0 * sr as Float) as usize;
    let mut y = Array1::<Float>::zeros(n);
    let mut pos = 0;
    while pos < n {
        for i in 0..100.min(n - pos) {
            y[pos + i] = (2.0 * PI * 1000.0 * i as Float / sr as Float).sin();
        }
        pos += interval;
    }
    let result = analyze_signal(y.view(), sr, &compact()).unwrap();
    assert!(result.bpm > 50.0 && result.bpm < 250.0);
    assert!(result.onset_frames.len() >= 3);
}

#[test]
fn test_bpm_confidence_present_and_click_vs_drone() {
    let sr = 22050u32;
    // Steady 120-BPM click train: strong, agreeing tempo + dense onsets.
    let n = (4.0 * sr as Float) as usize;
    let interval = (60.0 / 120.0 * sr as Float) as usize;
    let mut clicks = Array1::<Float>::zeros(n);
    let mut pos = 0;
    while pos < n {
        for i in 0..100.min(n - pos) {
            clicks[pos + i] = (2.0 * PI * 1000.0 * i as Float / sr as Float).sin();
        }
        pos += interval;
    }
    let r_click = analyze_signal(clicks.view(), sr, &compact()).unwrap();
    // Always present + bounded.
    assert!(
        (0.0..=1.0).contains(&r_click.bpm_confidence),
        "bpm_confidence out of [0,1]: {}",
        r_click.bpm_confidence
    );
    // Steady percussive material should read as reasonably anchored.
    assert!(
        r_click.bpm_confidence > 0.5,
        "click train bpm_confidence should be > 0.5, got {}",
        r_click.bpm_confidence
    );

    // Slow sustained sine drone: sparse onsets, weak tempo evidence.
    let drone = sine(220.0, sr, 4.0);
    let r_drone = analyze_signal(drone.view(), sr, &compact()).unwrap();
    assert!(
        (0.0..=1.0).contains(&r_drone.bpm_confidence),
        "drone bpm_confidence out of [0,1]: {}",
        r_drone.bpm_confidence
    );
    // Comparative: sparse-onset drone is less anchored than the click train.
    assert!(
        r_drone.bpm_confidence < r_click.bpm_confidence,
        "drone ({}) should be less anchored than click train ({})",
        r_drone.bpm_confidence,
        r_click.bpm_confidence
    );
}

#[test]
fn test_analyze_features_reasonable() {
    let y = Array1::from_shape_fn(44100, |i| {
        (2.0 * PI * 440.0 * i as Float / 22050.0).sin() * 0.5
    });
    let result = analyze_signal(y.view(), 22050, &compact()).unwrap();
    assert!(
        result.rms_mean > 0.1 && result.rms_mean < 0.6,
        "RMS {} unexpected",
        result.rms_mean
    );
    assert!(
        result.spectral_centroid_mean > 300.0 && result.spectral_centroid_mean < 600.0,
        "Centroid {} unexpected",
        result.spectral_centroid_mean
    );
}

#[test]
fn test_analyze_playlist_sine_vs_noise() {
    let sine_sig = sine(440.0, 22050, 2.0);
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let noise = Array1::from_shape_fn(44100, |i| {
        let mut h = DefaultHasher::new();
        (i as u64 ^ 0xDEADBEEF).hash(&mut h);
        (h.finish() as Float / u64::MAX as Float) * 2.0 - 1.0
    });

    let cfg = playlist();
    let r_sine = analyze_signal(sine_sig.view(), 22050, &cfg).unwrap();
    let r_noise = analyze_signal(noise.view(), 22050, &cfg).unwrap();

    assert!(r_sine.spectral_flatness_mean.unwrap() < r_noise.spectral_flatness_mean.unwrap());
    assert!(r_sine.spectral_bandwidth_mean.unwrap() < r_noise.spectral_bandwidth_mean.unwrap());
}

// ---- structure (opt-in) ----

fn structure_config() -> AnalysisConfig {
    AnalysisConfig {
        mode: AnalysisMode::Playlist,
        features: Some(["structure"].iter().map(|s| s.to_string()).collect()),
        ..AnalysisConfig::default()
    }
}

// ---- opt-in features: silence, key candidates, vocalness ----

#[test]
fn test_full_mode_computes_every_feature() {
    let y = sine(440.0, SR, 15.0);
    let r = analyze_signal(y.view(), SR, &full()).unwrap();
    assert!(r.leading_silence_sec.is_some(), "silence");
    assert!(r.key_candidates.is_some(), "key_candidates");
    assert!(r.vocalness.is_some(), "vocalness");
    assert!(r.instrumentalness.is_some(), "instrumentalness");
    assert!(r.mood_happy.is_some(), "mood");
    assert!(r.energy_curve.is_some(), "structure");
    assert!(r.embedding.is_some(), "embedding");
    assert!(r.fingerprint.is_some(), "fingerprint");
    assert!(r.true_peak_db.is_some(), "loudness");
    assert!(r.hpss_percussive_ratio.is_some(), "hpss");
    assert!(r.rhythm_level_confidence.is_some(), "rhythm_levels");
    // A mode-driven run records no feature list.
    assert!(r.provenance.requested_features.is_none());

    // Playlist gains rhythm_levels; the opt-in features stay out of it.
    let p = analyze_signal(y.view(), SR, &playlist()).unwrap();
    assert!(p.rhythm_level_confidence.is_some());
    assert!(p.hpss_percussive_ratio.is_none());
    assert!(analyze_signal(y.view(), SR, &compact())
        .unwrap()
        .rhythm_level_confidence
        .is_none());
}

// Full turns aggression on without a feature list: in the fused pass at
// 22.05 kHz, through the separate 22.05 kHz lane off it.
#[test]
fn test_full_mode_computes_aggression_at_any_rate() {
    for sr in [SR, 44100] {
        let y = sine(440.0, sr, 15.0);
        let r = analyze_signal(y.view(), sr, &full()).unwrap();
        assert!(r.aggression_forcefulness.is_some(), "{sr}");
        assert!(r.aggression_harshness.is_some(), "{sr}");
        assert!(r.aggression_tension.is_some(), "{sr}");
        assert!(r.aggression_rhythm.is_some(), "{sr}");
        assert!(r.provenance.requested_features.is_none(), "{sr}");
        assert!(r.tempo_curve.is_some(), "full-only kept");
        assert!(r.embedding.is_some(), "opt-in kept");
    }
}

#[test]
fn test_optin_absent_by_default() {
    let y = sine(440.0, SR, 3.0);
    for cfg in [compact(), playlist()] {
        let r = analyze_signal(y.view(), SR, &cfg).unwrap();
        assert!(r.leading_silence_sec.is_none(), "silence must be opt-in");
        assert!(r.trailing_silence_sec.is_none());
        assert!(r.key_candidates.is_none(), "key_candidates must be opt-in");
        assert!(r.vocalness.is_none(), "vocalness must be opt-in");
        assert!(r.mood_happy.is_none(), "mood must be opt-in");
        assert!(r.mood_aggressive.is_none());
        assert!(r.mood_relaxed.is_none());
        assert!(r.mood_sad.is_none());
        assert!(
            r.instrumentalness.is_none(),
            "instrumentalness must be opt-in"
        );
    }
}

#[test]
fn test_mood_pipeline_optin_and_no_leak() {
    let y = sine(440.0, SR, 3.0);
    let r = analyze_signal(y.view(), SR, &feature_config(&["mood"])).unwrap();
    for v in [r.mood_happy, r.mood_aggressive, r.mood_relaxed, r.mood_sad] {
        let v = v.expect("mood_* must be Some when mood requested");
        assert!(
            (0.0..=1.0).contains(&v) && v.is_finite(),
            "mood out of range {}",
            v
        );
    }
    // Requesting mood must NOT leak the key / valence / dissonance fields.
    assert!(r.key.is_none(), "mood must not leak key");
    assert!(r.valence.is_none(), "mood must not leak valence");
    assert!(r.dissonance.is_none(), "mood must not leak dissonance");
}

#[test]
fn test_structure_is_opt_in() {
    let y = sine(440.0, 22050, 15.0);
    // Playlist mode must NOT compute structure (Full computes everything).
    let r = analyze_signal(y.view(), 22050, &playlist()).unwrap();
    assert!(
        r.energy_curve.is_none(),
        "structure must be absent by default"
    );
    assert!(r.segments.is_none());
    assert!(r.energy_level.is_none());
    // Compact obviously not.
    let rc = analyze_signal(y.view(), 22050, &compact()).unwrap();
    assert!(rc.energy_curve.is_none());
    // Opt-in via features=["structure"] turns it on.
    let rs = analyze_signal(y.view(), 22050, &structure_config()).unwrap();
    assert!(!rs.energy_curve.as_ref().unwrap().is_empty());
    assert!(rs.segments.is_some());
    assert!(rs.energy_curve_hop_sec.unwrap() > 0.0);
    let lvl = rs.energy_level.unwrap();
    assert!((1..=10).contains(&lvl));
}

#[test]
fn test_structure_pipeline_known_shape() {
    // Synthetic audio with known structure:
    // 30s quiet 200 Hz sine -> 60s loud broadband -> 30s quiet sine.
    let sr = 22050u32;
    let seg = |dur: Float, loud: bool| -> Vec<Float> {
        let n = (dur * sr as Float) as usize;
        (0..n)
            .map(|i| {
                if loud {
                    // Broadband: sum of several partials, high amplitude.
                    let t = i as Float / sr as Float;
                    0.5 * ((2.0 * PI * 200.0 * t).sin()
                        + (2.0 * PI * 1500.0 * t).sin()
                        + (2.0 * PI * 4000.0 * t).sin())
                        / 3.0
                        * 3.0
                } else {
                    0.04 * (2.0 * PI * 200.0 * i as Float / sr as Float).sin()
                }
            })
            .collect()
    };
    let mut samples = seg(30.0, false);
    samples.extend(seg(60.0, true));
    samples.extend(seg(30.0, false));
    let y = Array1::from(samples);

    let r = analyze_signal(y.view(), sr, &structure_config()).unwrap();
    let segs = r.segments.as_ref().unwrap();
    // Covering + ordered + non-overlapping.
    assert!(
        segs.first().unwrap().start_sec.abs() < 1e-2,
        "first segment must start at 0"
    );
    assert!(
        (segs.last().unwrap().end_sec - r.duration_sec).abs() < 0.5,
        "last must end at duration"
    );
    for w in segs.windows(2) {
        assert!(
            (w[0].end_sec - w[1].start_sec).abs() < 1e-2,
            "segments must be contiguous"
        );
    }
    // Boundaries near 30s and 90s.
    let interior: Vec<Float> = segs.iter().skip(1).map(|s| s.start_sec).collect();
    let near = |target: Float| interior.iter().any(|&b| (b - target).abs() < 8.0);
    assert!(
        near(30.0),
        "expected boundary near 30s, interior={:?}",
        interior
    );
    assert!(
        near(90.0),
        "expected boundary near 90s, interior={:?}",
        interior
    );
    // Intro/outro land in the quiet regions.
    assert!(r.intro_end_sec.unwrap() < 45.0);
    assert!(r.outro_start_sec.unwrap() > 80.0);
    // Middle (loud) segment has clearly higher mean energy than the ends.
    let mid = segs
        .iter()
        .find(|s| s.start_sec < 60.0 && s.end_sec > 60.0)
        .map(|s| s.energy)
        .unwrap_or(0.0);
    assert!(
        mid > segs.first().unwrap().energy + 0.15,
        "loud section should be more energetic"
    );
}

#[test]
fn test_key_candidates_pipeline_a_minor() {
    // Synthesized A-minor triad: A(220), C(~261.6), E(~329.6).
    let sr = SR;
    let n = (4.0 * sr as Float) as usize;
    let y = Array1::from_shape_fn(n, |i| {
        let t = i as Float / sr as Float;
        0.5 * (2.0 * PI * 220.0 * t).sin()
            + 0.4 * (2.0 * PI * 261.63 * t).sin()
            + 0.35 * (2.0 * PI * 329.63 * t).sin()
    });
    let r = analyze_signal(y.view(), sr, &feature_config(&["key_candidates"])).unwrap();
    let cands = r.key_candidates.unwrap();
    assert_eq!(cands.len(), 3, "exactly 3 candidates");
    // Scores descending, finite, in [0,1].
    for (_, _, s) in &cands {
        assert!(*s >= 0.0 && *s <= 1.0 && s.is_finite());
    }
    assert!(cands[0].2 >= cands[1].2 && cands[1].2 >= cands[2].2);
    // Camelot codes valid.
    let valid: HashSet<&str> = [
        "1A", "2A", "3A", "4A", "5A", "6A", "7A", "8A", "9A", "10A", "11A", "12A", "1B", "2B",
        "3B", "4B", "5B", "6B", "7B", "8B", "9B", "10B", "11B", "12B",
    ]
    .into_iter()
    .collect();
    for (_, cam, _) in &cands {
        assert!(valid.contains(cam.as_str()), "invalid camelot {}", cam);
    }
    // First candidate is A minor and matches the separately requested `key`.
    assert_eq!(cands[0].0, "A minor", "got {}", cands[0].0);
    let r2 = analyze_signal(y.view(), sr, &feature_config(&["key", "key_candidates"])).unwrap();
    assert_eq!(r2.key_candidates.unwrap()[0].0, r2.key.unwrap());
}

// --- mel bands ---

/// Two tones with a loud second half: bands that move and bands at the floor.
fn mel_bands_signal() -> Array1<Float> {
    let sr = 22050.0;
    Array1::from_shape_fn(22050 * 3, |i| {
        let t = i as Float / sr;
        let gain = if t < 1.5 { 0.05 } else { 0.8 };
        gain * ((2.0 * PI * 220.0 * t).sin() + 0.5 * (2.0 * PI * 3000.0 * t).sin())
    })
}

#[test]
fn test_mel_bands_presence_follows_requests() {
    let y = mel_bands_signal();
    let c = analyze_signal(y.view(), 22050, &compact()).unwrap();
    assert!(c.mel_bands_mean.is_none() && c.mel_bands_std.is_none());
    assert!(c.mel_bands_floor_db.is_none());
    let p = analyze_signal(y.view(), 22050, &playlist()).unwrap();
    let (mean, std) = (
        p.mel_bands_mean.as_ref().unwrap(),
        p.mel_bands_std.as_ref().unwrap(),
    );
    assert_eq!((mean.len(), std.len()), (128, 128));
    let floor = p.mel_bands_floor_db.unwrap();
    assert!(mean.iter().all(|&v| v.is_finite() && v >= floor));
    assert!(std.iter().all(|&v| v.is_finite() && v >= 0.0));
    let m = analyze_signal(y.view(), 22050, &feature_config(&["mfcc"])).unwrap();
    assert!(m.mel_bands_mean.is_none() && m.mel_bands_floor_db.is_none());
    // On its own it needs no extended pass and reads the same matrix.
    let only = feature_config(&["mel_bands"]);
    assert!(!only.needs_extended());
    let s = analyze_signal(y.view(), 22050, &only).unwrap();
    assert_eq!(s.mel_bands_mean, p.mel_bands_mean);
    assert_eq!(s.mel_bands_std, p.mel_bands_std);
    assert_eq!(s.mel_bands_floor_db, p.mel_bands_floor_db);
    assert!(s.mfcc_mean.is_none());
}

#[test]
fn test_mel_bands_mean_is_the_pre_dct_mfcc_mean() {
    let r = analyze_signal(mel_bands_signal().view(), 22050, &playlist()).unwrap();
    let mean = r.mel_bands_mean.unwrap();
    let n = mean.len() as f64;
    // Orthonormal DCT-II of the band means reproduces mfcc_mean.
    for (k, &mfcc) in r.mfcc_mean.unwrap().iter().enumerate() {
        let scale = if k == 0 {
            (1.0 / n).sqrt()
        } else {
            (2.0 / n).sqrt()
        };
        let c: f64 = mean
            .iter()
            .enumerate()
            .map(|(m, &v)| {
                let angle =
                    std::f64::consts::PI * k as f64 * (2.0 * m as f64 + 1.0) / (2.0 * n);
                v as f64 * angle.cos()
            })
            .sum::<f64>()
            * scale;
        assert!((c - mfcc as f64).abs() < 0.02, "mfcc[{k}]: {c} vs {mfcc}");
    }
    // 13 of 128 orthonormal coefficients cannot hold more variance than the bands.
    let energy = |v: &[Float]| v.iter().map(|&s| (s as f64).powi(2)).sum::<f64>();
    let (mfcc_var, mel_var) = (
        energy(&r.mfcc_std.unwrap()),
        energy(&r.mel_bands_std.unwrap()),
    );
    assert!(
        mfcc_var > 0.0 && mfcc_var <= mel_var * 1.0001,
        "{mfcc_var} vs {mel_var}"
    );
}

#[test]
fn test_mel_bands_gain_shifts_mean_and_floor_not_std() {
    let y = mel_bands_signal();
    let half = y.mapv(|v| 0.5 * v);
    let config = feature_config(&["mel_bands"]);
    let a = analyze_signal(y.view(), 22050, &config).unwrap();
    let b = analyze_signal(half.view(), 22050, &config).unwrap();
    let shift = 20.0 * 0.5_f32.log10(); // -6.02 dB
    let floor_shift = b.mel_bands_floor_db.unwrap() - a.mel_bands_floor_db.unwrap();
    assert!((floor_shift - shift).abs() < 1e-3, "{floor_shift}");
    let (am, bm) = (a.mel_bands_mean.unwrap(), b.mel_bands_mean.unwrap());
    let (asd, bsd) = (a.mel_bands_std.unwrap(), b.mel_bands_std.unwrap());
    for m in 0..128 {
        assert!((bm[m] - am[m] - shift).abs() < 1e-3, "mean[{m}]");
        assert!((bsd[m] - asd[m]).abs() < 1e-3, "std[{m}]");
    }
    // The level step moves the tone bands; bands with no content sit at the floor.
    assert!(asd.iter().any(|&s| s > 5.0));
    let floor = a.mel_bands_floor_db.unwrap();
    assert!(am.iter().zip(&asd).any(|(&m, &s)| m == floor && s == 0.0));
}

#[test]
fn test_mel_bands_silence_and_augment_merge() {
    // Silence: every cell is the 1e-10 power floor (-100 dB); the reported floor is
    // that value, not the lower -180 dB clamp, so empty bands still sit on it.
    let z = Array1::<Float>::zeros(22050 * 2);
    let r = analyze_signal(z.view(), 22050, &playlist()).unwrap();
    assert_eq!(r.mel_bands_mean, Some(vec![-100.0; 128]));
    assert_eq!(r.mel_bands_std, Some(vec![0.0; 128]));
    assert_eq!(r.mel_bands_floor_db, Some(-100.0));

    let y = mel_bands_signal();
    let mut out = analyze_signal(y.view(), 22050, &compact()).unwrap();
    let fresh = analyze_signal(y.view(), 22050, &playlist()).unwrap();
    merge_feature_fields(&mut out, &fresh, "mel_bands");
    assert!(out.mel_bands_mean.is_some());
    assert_eq!(out.mel_bands_mean, fresh.mel_bands_mean);
    assert_eq!(out.mel_bands_std, fresh.mel_bands_std);
    assert_eq!(out.mel_bands_floor_db, fresh.mel_bands_floor_db);
}
