//! Tests of the fused pass as a whole: modes, requests and the values computed inside it.

use std::collections::HashSet;
use std::f32::consts::PI;

use super::*;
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

// A triple meter gives bars of three beats whether or not `time_signature` is
// requested in the same pass (it always is in Full).
#[test]
fn beat_grid_follows_the_detected_meter() {
    // An accent on every third beat, so the detector answers "3/4".
    let mut y = four_on_the_floor(22050, 128.0, 16);
    let beat = (60.0 / 128.0 * 22050.0) as usize;
    for onset in (0..y.len() - beat).step_by(3 * beat) {
        for k in 0..beat / 4 {
            let t = k as Float / 22050.0;
            y[onset + k] += (2.0 * PI * 110.0 * t).sin() * (-t / 0.045).exp();
        }
    }
    let alone = analyze_signal(y.view(), 22050, &feature_config(&["beatgrid"])).unwrap();
    let bars = alone.downbeats.as_ref().unwrap();
    assert!(bars.len() >= 2);
    for bar in bars.windows(2) {
        assert_eq!(alone.beats.iter().filter(|b| (bar[0]..bar[1]).contains(*b)).count(), 3);
    }
    for with_meter in [feature_config(&["beatgrid", "time_signature"]), full()] {
        let r = analyze_signal(y.view(), 22050, &with_meter).unwrap();
        assert_eq!(r.time_signature.as_deref(), Some("3/4"));
        assert_eq!(r.downbeats, alone.downbeats);
    }
    // The other grids count in fours, but not against a triple meter.
    let config = AnalysisConfig { grid_mode: GridMode::Normal, ..feature_config(&["beatgrid"]) };
    let other = analyze_signal(y.view(), 22050, &config).unwrap();
    let bars = other.downbeats.as_ref().unwrap();
    assert!(bars.len() >= 2);
    for bar in bars.windows(2) {
        assert_eq!(other.beats.iter().filter(|b| (bar[0]..bar[1]).contains(*b)).count(), 3);
    }
}

#[test]
fn another_grid_replaces_the_beats_but_not_the_psychoacoustics() {
    let y = four_on_the_floor(22050, 128.0, 16);
    let features = feature_config(&["beatgrid", "psychoacoustics"]);
    let own = analyze_signal(y.view(), 22050, &features).unwrap();
    let config = AnalysisConfig { grid_mode: GridMode::Normal, ..features };
    let r = analyze_signal(y.view(), 22050, &config).unwrap();
    assert_eq!(r.provenance.grid_mode, GridMode::Normal);
    let times = r.beat_times_sec.as_ref().unwrap();
    assert_ne!(Some(times), own.beat_times_sec.as_ref());
    let frames: Vec<usize> = times.iter().map(|t| (t * 22050.0 / 512.0).round() as usize).collect();
    assert_eq!(frames, r.beats);
    // Every fourth beat starts a bar.
    let place = |b: &usize| r.beats.binary_search(b).unwrap();
    let bars: Vec<usize> = r.downbeats.as_ref().unwrap().iter().map(place).collect();
    assert!(bars.len() >= 8 && bars.windows(2).all(|pair| pair[1] - pair[0] == 4));
    assert!(r.sharpness.is_some() && r.roughness.is_some());
    assert_eq!(r.sharpness, own.sharpness);
    assert_eq!(r.roughness, own.roughness);
}

#[test]
fn a_grid_without_beats_is_not_replaced_by_tracked_ones() {
    // Two seconds of a click train: enough for the tracker, not for the other analysis.
    let y = four_on_the_floor(22050, 128.0, 1);
    let config = AnalysisConfig { grid_mode: GridMode::HighPrecision, ..feature_config(&["beatgrid"]) };
    let own = analyze_signal(y.view(), 22050, &feature_config(&["beatgrid"])).unwrap();
    let r = analyze_signal(y.view(), 22050, &config).unwrap();
    assert!(!own.beats.is_empty() && r.beats.is_empty());
    assert_eq!(r.beat_times_sec.as_deref(), Some(&[][..]));
    assert_eq!(r.downbeats.as_deref(), Some(&[][..]));
    assert_eq!(r.bpm, own.bpm);
}

fn bar_level_fields(r: &TrackAnalysis) -> [Option<Vec<Float>>; 4] {
    [&r.bar_low_db, &r.bar_mid_db, &r.bar_high_db, &r.bar_percussive_db].map(Clone::clone)
}

/// Drums under a tone that goes on alone for 15 s; over enough bars the grid is steady and
/// is carried past the drums.
fn drums_then_tone(bars: usize) -> Array1<Float> {
    let drums = four_on_the_floor(SR, 128.0, bars);
    let mut y = sine(330.0, SR, drums.len() as Float / SR as Float + 15.0).mapv(|v| 0.1 * v);
    let mut start = y.slice_mut(s![..drums.len()]);
    start += &drums;
    y
}

#[test]
fn bar_levels_line_up_with_the_reported_downbeats() {
    for &grid_mode in GridMode::ALL {
        let own_grid = grid_mode == GridMode::Sonara;
        let y = if own_grid { drums_then_tone(48) } else { four_on_the_floor(SR, 128.0, 8) };
        let run = |names: &[&str]| {
            let config = AnalysisConfig { grid_mode, ..feature_config(names) };
            analyze_signal(y.view(), SR, &config).unwrap()
        };
        let with_grid = run(&["beatgrid", "bar_levels"]);
        let bars = with_grid.downbeats.as_ref().unwrap();
        // The bars carried past the 48 of the drums are reported, so they have levels too.
        assert!(bars.len() >= if own_grid { 52 } else { 4 }, "{grid_mode:?}: {bars:?}");
        let levels = bar_level_fields(&with_grid);
        for level in &levels {
            assert_eq!(level.as_ref().unwrap().len(), bars.len(), "{grid_mode:?}");
        }
        // The other modes take the path of `Normal` from here on, and a run of them is slow.
        if !matches!(grid_mode, GridMode::Sonara | GridMode::Normal) {
            continue;
        }
        let alone = run(&["bar_levels"]);
        assert_eq!(bar_level_fields(&alone), levels, "{grid_mode:?}");
        assert!(alone.downbeats.is_none() && alone.four_bar_starts.is_none());
        assert!(alone.beat_times_sec.is_none() && alone.hpss_percussive_ratio.is_none());
    }
}

#[test]
fn bar_levels_are_opt_in_and_absent_without_downbeats() {
    let y = four_on_the_floor(SR, 128.0, 4);
    for config in [compact(), playlist()] {
        let r = analyze_signal(y.view(), SR, &config).unwrap();
        assert_eq!(bar_level_fields(&r), [None, None, None, None]);
    }
    let r = analyze_signal(y.view(), SR, &full()).unwrap();
    assert!(bar_level_fields(&r).iter().all(Option::is_some));

    let silence = Array1::<Float>::zeros(3 * SR as usize);
    let config = feature_config(&["beatgrid", "bar_levels"]);
    let r = analyze_signal(silence.view(), SR, &config).unwrap();
    assert_eq!(r.downbeats.as_deref(), Some(&[][..]));
    assert_eq!(bar_level_fields(&r), [None, None, None, None]);
}

#[test]
fn bar_levels_leave_other_fields_untouched_whatever_the_chunks() {
    let y = drums_then_tone(48);
    let requests: [&[&str]; 3] = [&["bpm"], &["structure"], &["structure", "beatgrid", "hpss", "key"]];
    for names in requests {
        let without = analyze_signal(y.view(), SR, &feature_config(names)).unwrap();
        let config = feature_config(&[names, &["bar_levels"]].concat());
        let mut with = analyze_signal(y.view(), SR, &config).unwrap();
        assert!(bar_level_fields(&with).iter().all(Option::is_some));
        // Chunks longer and shorter than the look-ahead of the separation.
        for chunk in [usize::MAX, 7] {
            let zcr = with.zero_crossing_rate;
            let measured = measured(&y, SR, &config);
            let r = analyze_signal_inner(y.view(), SR, true, zcr, &config, chunk, measured).unwrap();
            assert_eq!(r, with, "{names:?}, chunk {chunk}");
        }
        with.bar_low_db = None;
        with.bar_mid_db = None;
        with.bar_high_db = None;
        with.bar_percussive_db = None;
        with.provenance.requested_features = without.provenance.requested_features.clone();
        assert_eq!(with, without, "{names:?}");
    }
}

#[test]
fn test_analyze_playlist() {
    let y = sine(440.0, 22050, 2.0);
    let result = analyze_signal(y.view(), 22050, &playlist()).unwrap();
    assert!(result.spectral_bandwidth_mean.unwrap() > 0.0);
    assert!(result.mfcc_mean.unwrap().len() == 13);
    assert!(result.chroma_mean.unwrap().len() == 12);
    assert!(result.key.is_some());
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
            ["key_candidates", "key", "chroma"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        ),
        ..Default::default()
    };
    let result = analyze_signal(y.view(), 22050, &config).unwrap();
    // Requested features should be present
    assert!(result.key_candidates.is_some());
    assert!(result.key.is_some());
    assert!(result.chroma_mean.is_some());
    // Non-requested extended features should be absent
    assert!(result.dissonance.is_none());
    assert!(result.mfcc_mean.is_none());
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

// ---- opt-in features ----

#[test]
fn test_full_mode_computes_every_feature() {
    let y = sine(440.0, SR, 15.0);
    let r = analyze_signal(y.view(), SR, &full()).unwrap();
    assert!(r.leading_silence_sec.is_some(), "silence");
    assert!(r.key_candidates.is_some(), "key_candidates");
    assert!(r.segments.is_some(), "structure");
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

// Full turns psychoacoustics on without a feature list.
#[test]
fn test_full_mode_computes_psychoacoustics_at_any_rate() {
    for sr in [SR, 44100] {
        let y = sine(440.0, sr, 15.0);
        let r = analyze_signal(y.view(), sr, &full()).unwrap();
        assert!(r.sharpness.is_some(), "{sr}");
        assert!(r.roughness.is_some(), "{sr}");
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
    }
}

#[test]
fn test_optin_triggers_extended_pass_without_leaking_dependencies() {
    let cfg = feature_config(&["key_candidates"]);
    assert!(cfg.needs_extended());
    let y = sine(440.0, SR, 3.0);
    let r = analyze_signal(y.view(), SR, &cfg).unwrap();
    assert!(r.key_candidates.is_some());
    assert!(r.key.is_none() && r.dissonance.is_none());
    // The spectral summaries the pass computed are not part of the request.
    assert!(r.spectral_flatness_mean.is_none() && r.spectral_contrast_mean.is_none());
    assert!(r.mfcc_mean.is_none() && r.chroma_mean.is_none());
    assert!(r.spectral_bandwidth_mean.is_none() && r.spectral_rolloff_mean.is_none());

    // A requested summary is still returned next to the feature it feeds.
    let r = analyze_signal(y.view(), SR, &feature_config(&["key_candidates", "chroma"])).unwrap();
    assert!(r.chroma_mean.is_some() && r.spectral_contrast_mean.is_none());
}

#[test]
fn dissonance_covers_the_sounding_frames_only() {
    let cfg = feature_config(&["dissonance"]);
    let rough = sine(2000.0, SR, 4.0) + sine(2120.0, SR, 4.0);
    let mut padded = rough.to_vec();
    padded.resize(3 * rough.len(), 0.0);
    let alone = analyze_signal(rough.view(), SR, &cfg).unwrap().dissonance.unwrap();
    let padded = analyze_signal(Array1::from(padded).view(), SR, &cfg).unwrap().dissonance.unwrap();
    // Only the few frames at the joint differ.
    assert!(alone > 0.1 && (padded / alone - 1.0).abs() < 0.02, "{padded} vs {alone}");
    let silent = analyze_signal(Array1::zeros(SR as usize).view(), SR, &cfg).unwrap();
    assert_eq!(silent.dissonance.map(Float::to_bits), Some(0), "0, not -0.0");
}

#[test]
fn test_structure_is_opt_in() {
    let y = sine(440.0, 22050, 15.0);
    // Playlist mode must NOT compute structure (Full computes everything).
    let r = analyze_signal(y.view(), 22050, &playlist()).unwrap();
    assert!(r.segments.is_none(), "structure must be absent by default");
    // Compact obviously not.
    let rc = analyze_signal(y.view(), 22050, &compact()).unwrap();
    assert!(rc.segments.is_none());
    // Opt-in via features=["structure"] turns it on.
    let rs = analyze_signal(y.view(), 22050, &structure_config()).unwrap();
    assert!(rs.segments.is_some());
    assert!(rs.intro_end_sec.is_some() && rs.outro_start_sec.is_some());
}

/// Bars and whether kick and bass play in them; one bar lasts 1.875 s.
const CLUB_TRACK: [(usize, bool); 5] = [(8, false), (16, true), (8, false), (16, true), (8, false)];

/// A tick on every beat at 128 BPM all through, in the band the beats are tracked on, so that the ending is
/// heard; in full force a kick and a chord, otherwise another chord.
fn club_track() -> Array1<Float> {
    let sr = SR as Float;
    let beat = 60.0 / 128.0;
    let bars = CLUB_TRACK.iter().flat_map(|&(bars, full)| std::iter::repeat_n(full, bars));
    let full: Vec<bool> = bars.collect();
    Array1::from_shape_fn((full.len() as Float * 4.0 * beat * sr) as usize, |i| {
        let t = i as Float / sr;
        let tone = |hz: Float| (2.0 * PI * (hz * t).fract()).sin();
        let since_beat = t % beat;
        let tick = 0.15 * tone(2000.0) * (-since_beat / 0.01).exp();
        if full[((t / (4.0 * beat)) as usize).min(full.len() - 1)] {
            let kick = (2.0 * PI * 55.0 * since_beat).sin() * (-since_beat / 0.045).exp();
            tick + 0.7 * kick + 0.05 * (tone(440.0) + tone(554.0) + tone(659.0))
        } else {
            tick + 0.05 * (tone(294.0) + tone(1175.0))
        }
    })
}

// `segments` sit on the bars of the grid whatever else is requested, and asking for the
// structure alone reports nothing it reads.
#[test]
fn segments_follow_the_bar_grid_whatever_is_requested() {
    let y = club_track();
    let structure = |r: &TrackAnalysis| (r.segments.clone(), r.intro_end_sec, r.outro_start_sec);
    let alone = analyze_signal(y.view(), SR, &structure_config()).unwrap();
    assert!(alone.downbeats.is_none() && alone.four_bar_starts.is_none());
    assert!(alone.grid_offset_sec.is_none() && alone.grid_stability.is_none());
    assert!(alone.beat_times_sec.is_none() && alone.time_signature.is_none());
    assert_eq!(bar_level_fields(&alone), [None, None, None, None]);
    assert!(alone.hpss_percussive_ratio.is_none());

    for names in [&["structure", "time_signature"][..], &["structure", "bar_levels", "hpss"]] {
        let r = analyze_signal(y.view(), SR, &feature_config(names)).unwrap();
        assert_eq!(structure(&alone), structure(&r), "{names:?}");
    }
    let all = analyze_signal(y.view(), SR, &full()).unwrap();
    assert_eq!(structure(&alone), structure(&all));

    // A grid with its own bar numbers takes another path to the bars.
    let normal = |names: &[&str]| {
        let config = AnalysisConfig { grid_mode: GridMode::Normal, ..feature_config(names) };
        analyze_signal(y.view(), SR, &config).unwrap()
    };
    let normal_grid = normal(&["structure", "beatgrid"]);
    assert_eq!(structure(&normal(&["structure"])), structure(&normal_grid));

    for r in [all, normal_grid] {
        let (segments, bars) = (r.segments.unwrap(), r.downbeats.unwrap());
        assert!(segments.len() >= 3, "{segments:?}");
        let fps = SR as Float / HOP_LENGTH as Float;
        for seg in &segments[1..] {
            assert!(
                bars.contains(&((seg.start_sec * fps).round() as usize)),
                "{seg:?} does not start on a bar of {bars:?}"
            );
        }
    }
}

#[test]
fn test_structure_pipeline_known_shape() {
    let r = analyze_signal(club_track().view(), SR, &structure_config()).unwrap();
    let segments = r.segments.unwrap();
    let names: Vec<_> = segments.iter().map(|s| s.name.map_or("None", |n| n.as_str())).collect();
    assert_eq!(names, ["intro", "drop", "breakdown", "drop", "outro"], "{segments:?}");
    assert_eq!(segments[0].start_sec, 0.0);
    assert_eq!(segments[4].end_sec, r.duration_sec);
    let mut bars = 0;
    for (pair, (length, _)) in segments.windows(2).zip(CLUB_TRACK) {
        bars += length;
        let truth = bars as Float * 1.875;
        assert_eq!(pair[0].end_sec, pair[1].start_sec);
        assert!((pair[0].end_sec - truth).abs() < 0.1, "{truth}: {segments:?}");
    }
    assert_eq!(r.intro_end_sec, Some(segments[0].end_sec));
    assert_eq!(r.outro_start_sec, Some(segments[4].start_sec));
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
